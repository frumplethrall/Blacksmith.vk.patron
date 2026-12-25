/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_sched.c
 * Layer-2a deep module: Render-Graph DAG pass parser, wavefront scheduler,
 * disjoint shadow-atlas depth-rect-copy analyzer, fullscreen copy verifier,
 * and trailing dead-copy fusion lookahead.
 */
#include "p_vk_pass_sched.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_abi_maps.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"
#include "bs_nibbler.h"

#include <math.h>
#include <stddef.h>

#define VK_DAG_MAX_PASSES 24u
#define VK_DAG_MAX_WR     16u
#define VK_DAG_MAX_RD     128u

struct p_vk_pass_sched {
    p_vk_pass_sched_deps_t  deps;
    bs_mem_t               *mem;
    uint8_t                *dag_scratch;
    uint32_t                dag_scratch_cap;
    uint8_t                *hsr_scratch;
    uint32_t                hsr_scratch_cap;
    p_vk_pass_sched_stats_t stats;
};

typedef struct vk_dag_pass {
    uint32_t start_off;
    uint32_t draw_pass_start;
    uint32_t end_off;        /* exclusive, including trailing image-only barriers */
    uint32_t pass_end_off;   /* offset of END_PASS / END_RP_HOST */
    uint32_t pass_close_off; /* exclusive end of END_PASS / END_RP_HOST (before trailing barriers) */
    uint64_t area;
    uint32_t c0_root;
    uint32_t d_only_root;    /* non-zero for depth-only non-clear pass on canonical depth root */
    uint8_t  c0_is_clear;
    uint8_t  has_trailing_bar;
    uint8_t  extra_cnt;
    uint8_t  has_rect;       /* 1 = every draw inside pass bounded by wr_rect [x0,y0,x1,y1) */
    uint8_t  is_dcopy;       /* 1 = proven Opt #1 1:1 depth-rect-copy pass */
    uint32_t dcopy_src_root;
    int32_t  wr_x0, wr_y0, wr_x1, wr_y1;
    int32_t  rd_x0, rd_y0, rd_x1, rd_y1;
    uint32_t wr[VK_DAG_MAX_WR];
    uint32_t wr_cnt;
    uint32_t rd[VK_DAG_MAX_RD];
    uint32_t rd_cnt;
} vk_dag_pass_t;

p_vk_pass_sched_t *p_vk_pass_sched_create(const p_vk_pass_sched_deps_t *deps) {
    if (!deps) return NULL;
    p_vk_pass_sched_t *an = (p_vk_pass_sched_t *)bs_mem_host_calloc(NULL, 1u, sizeof(p_vk_pass_sched_t));
    if (!an) return NULL;
    an->mem  = NULL;
    an->deps = *deps;
    return an;
}

void p_vk_pass_sched_destroy(p_vk_pass_sched_t *an) {
    if (!an) return;
    bs_mem_host_free(NULL, an->dag_scratch);
    bs_mem_host_free(NULL, an->hsr_scratch);
    bs_mem_host_free(NULL, an);
}

static int an_ensure_scratch(p_vk_pass_sched_t *an, uint32_t need) {
    if (need <= an->dag_scratch_cap) return 1;
    uint8_t *nb = (uint8_t *)bs_mem_host_realloc(an->mem, an->dag_scratch, need, 16u);
    if (!nb) return 0;
    an->dag_scratch     = nb;
    an->dag_scratch_cap = need;
    return 1;
}

static uint32_t an_resolved_phys(const p_vk_pass_sched_t *an, uint32_t vtex_id) {
    return p_vk_images_peek_phys_rg(an->deps.tex, an->deps.rg, vtex_id);
}

static int an_pt_in_tri2d(float px, float py, float x0, float y0, float x1, float y1, float x2, float y2) {
    float d0 = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0);
    float d1 = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1);
    float d2 = (x0 - x2) * (py - y2) - (y0 - y2) * (px - x2);
    const float eps = 1e-4f;
    int has_neg = (d0 < -eps) || (d1 < -eps) || (d2 < -eps);
    int has_pos = (d0 >  eps) || (d1 >  eps) || (d2 >  eps);
    return !(has_neg && has_pos);
}

uint8_t p_vk_pass_sched_is_fullscreen_tri_bytes(const void *ptr, uint32_t byte_size) {
    if (!ptr || byte_size < 24u || byte_size > 256u || (byte_size % 3u) != 0u) return 0u;
    uint32_t stride = byte_size / 3u;
    if (stride < 8u || (stride & 3u) != 0u) return 0u;
    const uint8_t *b = (const uint8_t *)ptr;
    float p[3][2];
    for (uint32_t i = 0u; i < 3u; i++) {
        bs_mem_copy(NULL, &p[i][0], sizeof(p[i][0]), b + (size_t)i * stride,      4u);
        bs_mem_copy(NULL, &p[i][1], sizeof(p[i][1]), b + (size_t)i * stride + 4u, 4u);
        if (!isfinite(p[i][0]) || !isfinite(p[i][1])) return 0u;
    }
    float area2 = fabsf((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) -
                        (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]));
    if (area2 < 3.9f) return 0u;
    static constexpr float corners[4][2] = { {-1.0f,-1.0f}, {1.0f,-1.0f}, {1.0f,1.0f}, {-1.0f,1.0f} };
    for (int ci = 0; ci < 4; ci++) {
        if (!an_pt_in_tri2d(corners[ci][0], corners[ci][1],
                            p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1])) {
            return 0u;
        }
    }
    return 1u;
}

int p_vk_pass_sched_rects_overlap(int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1,
                                  int32_t bx0, int32_t by0, int32_t bx1, int32_t by1) {
    if (ax0 >= ax1 || ay0 >= ay1 || bx0 >= bx1 || by0 >= by1) return 0;
    return (ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1) ? 1 : 0;
}

static int an_clip_and_union_rect(int32_t rx0, int32_t ry0, int32_t rx1, int32_t ry1,
                                  int has_clip, int32_t cx0, int32_t cy0, uint32_t cw, uint32_t ch,
                                  int32_t *u_x0, int32_t *u_y0, int32_t *u_x1, int32_t *u_y1) {
    if (has_clip && cw > 0u && ch > 0u) {
        if (rx0 < cx0) rx0 = cx0;
        if (ry0 < cy0) ry0 = cy0;
        int32_t cx1 = cx0 + (int32_t)cw, cy1 = cy0 + (int32_t)ch;
        if (rx1 > cx1) rx1 = cx1;
        if (ry1 > cy1) ry1 = cy1;
    }
    if (rx0 >= rx1 || ry0 >= ry1) return 0;
    if (rx0 < *u_x0) *u_x0 = rx0;
    if (ry0 < *u_y0) *u_y0 = ry0;
    if (rx1 > *u_x1) *u_x1 = rx1;
    if (ry1 > *u_y1) *u_y1 = ry1;
    return 1;
}

static void an_mat4_mul_vec4(const float m[16], const float v[4], float out[4]) {
    for (int r = 0; r < 4; r++) {
        out[r] = m[0 * 4 + r] * v[0] + m[1 * 4 + r] * v[1] + m[2 * 4 + r] * v[2] + m[3 * 4 + r] * v[3];
    }
}

int p_vk_pass_sched_verify_fullscreen_copy(const p_vk_pass_sched_t *an, const vk_fscopy_query_t *q) {
    if (!an || !an->deps.mm || !q || !q->hg || q->vw == 0u || q->vh == 0u) return 0;
    const vk_gpso_info_t *hg = q->hg;
    if (hg->cc_fs_kind == 0u || hg->cc_vs_kind == 0u) return 0;
    if (q->draw_cnt != 3u && q->draw_cnt != 6u) return 0;
    if (q->vb0_vbuf == 0u || hg->cc_vtx_stride < 16u) return 0;

    float mats[2][16];
    uint32_t mat_cnt = 0u;
    if (hg->cc_vs_kind == 2u) {
        if (hg->cc_vs_ubo_set >= 4u || hg->cc_vs_mat_cnt == 0u || hg->cc_vs_mat_cnt > 2u) return 0;
        uint32_t ubo_vbuf = 0u;
        uint64_t ubo_base = 0ull;
        if (!p_vk_descriptors_resolve_ubo(an->deps.desc, q->ds_ids, 4u, hg->cc_vs_ubo_set, hg->cc_vs_ubo_bnd,
                                     q->dyn_offs, q->dyn_cnt, &ubo_vbuf, &ubo_base)) {
            return 0;
        }
        mat_cnt = hg->cc_vs_mat_cnt;
        for (uint32_t mi = 0u; mi < mat_cnt; mi++) {
            uint64_t uoff = ubo_base + (uint64_t)hg->cc_vs_mat_off[mi];
            const void *mp = p_vk_kit_buffer_vbuf_cpu_ptr(an->deps.mm, ubo_vbuf, uoff, 64ull);
            if (!mp) return 0;
            bs_mem_copy(an->mem, mats[mi], sizeof(mats[mi]), mp, 64u);
        }
    }

    uint32_t vidxs[6];
    if (q->is_idx) {
        if (q->ib_vbuf == 0u) return 0;
        uint32_t isz = q->ib_u32 ? 4u : 2u;
        const uint8_t *ip = (const uint8_t *)p_vk_kit_buffer_vbuf_cpu_ptr(
            an->deps.mm, q->ib_vbuf,
            (uint64_t)q->ib_off + (uint64_t)q->first_idx * isz,
            (uint64_t)q->draw_cnt * isz);
        if (!ip) return 0;
        for (uint32_t k = 0u; k < q->draw_cnt; k++) {
            uint32_t raw_i = 0u;
            if (q->ib_u32) { bs_mem_copy(an->mem, &raw_i, sizeof(raw_i), ip + k * 4u, 4u); }
            else           { uint16_t h16 = 0u; bs_mem_copy(an->mem, &h16, sizeof(h16), ip + k * 2u, 2u); raw_i = (uint32_t)h16; }
            int64_t vi = (int64_t)raw_i + (int64_t)q->vtx_off;
            if (vi < 0 || vi > 0x7FFFFFFFll) return 0;
            vidxs[k] = (uint32_t)vi;
        }
    } else {
        for (uint32_t k = 0u; k < q->draw_cnt; k++) vidxs[k] = q->first_vtx + k;
    }

    float ndc[6][2];
    for (uint32_t k = 0u; k < q->draw_cnt; k++) {
        uint64_t voff = (uint64_t)q->vb0_off + (uint64_t)vidxs[k] * (uint64_t)hg->cc_vtx_stride;
        const uint8_t *vp = (const uint8_t *)p_vk_kit_buffer_vbuf_cpu_ptr(an->deps.mm, q->vb0_vbuf, voff, (uint64_t)hg->cc_vtx_stride);
        if (!vp) return 0;
        float pos[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        uint32_t pbytes = (uint32_t)hg->cc_pos_fmt * 4u;
        if ((uint32_t)hg->cc_pos_off + pbytes > hg->cc_vtx_stride) return 0;
        bs_mem_copy(an->mem, pos, sizeof(pos), vp + hg->cc_pos_off, pbytes);
        if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(pos[2]) || !isfinite(pos[3])) return 0;

        float clip[4];
        bs_mem_copy(an->mem, clip, sizeof(clip), pos, 16u);
        for (uint32_t mi = 0u; mi < mat_cnt; mi++) {
            float tmp[4];
            an_mat4_mul_vec4(mats[mi], clip, tmp);
            bs_mem_copy(an->mem, clip, sizeof(clip), tmp, 16u);
        }
        if (!isfinite(clip[0]) || !isfinite(clip[1]) || !isfinite(clip[2]) || !isfinite(clip[3]) || clip[3] <= 1e-6f) {
            return 0;
        }
        float nx = clip[0] / clip[3];
        float ny = clip[1] / clip[3];
        float nz = clip[2] / clip[3];
        if (nz < -1e-3f || nz > 1.001f) return 0;
        ndc[k][0] = nx;
        ndc[k][1] = ny;

        if ((uint32_t)hg->cc_uv_off + 8u > hg->cc_vtx_stride) return 0;
        float uv[2];
        bs_mem_copy(an->mem, uv, sizeof(uv), vp + hg->cc_uv_off, 8u);
        float exp_u = (q->vp_x + (nx + 1.0f) * 0.5f * q->vp_w) / (float)q->vw;
        float exp_v = (q->vp_y + (ny + 1.0f) * 0.5f * q->vp_h) / (float)q->vh;
        if (!isfinite(uv[0]) || !isfinite(uv[1]) ||
            fabsf(uv[0] - exp_u) > 1e-3f || fabsf(uv[1] - exp_v) > 1e-3f) {
            return 0;
        }

        if (hg->cc_fs_kind == 2u) {
            if (hg->cc_col_fmt == 1u) {
                if ((uint32_t)hg->cc_col_off + 4u > hg->cc_vtx_stride) return 0;
                uint32_t rgba = 0u;
                bs_mem_copy(an->mem, &rgba, sizeof(rgba), vp + hg->cc_col_off, 4u);
                if (rgba != 0xFFFFFFFFu) return 0;
            } else if (hg->cc_col_fmt == 4u) {
                if ((uint32_t)hg->cc_col_off + 16u > hg->cc_vtx_stride) return 0;
                float cf[4];
                bs_mem_copy(an->mem, cf, sizeof(cf), vp + hg->cc_col_off, 16u);
                if (fabsf(cf[0] - 1.0f) > 1e-3f || fabsf(cf[1] - 1.0f) > 1e-3f ||
                    fabsf(cf[2] - 1.0f) > 1e-3f || fabsf(cf[3] - 1.0f) > 1e-3f) {
                    return 0;
                }
            } else {
                return 0;
            }
        }
    }

    static constexpr float corners[4][2] = { {-1.0f,-1.0f}, {1.0f,-1.0f}, {1.0f,1.0f}, {-1.0f,1.0f} };
    if (q->draw_cnt == 3u) {
        float area2 = fabsf((ndc[1][0] - ndc[0][0]) * (ndc[2][1] - ndc[0][1]) -
                            (ndc[1][1] - ndc[0][1]) * (ndc[2][0] - ndc[0][0]));
        if (area2 < 3.9f) return 0;
        for (int ci = 0; ci < 4; ci++) {
            if (!an_pt_in_tri2d(corners[ci][0], corners[ci][1],
                                ndc[0][0], ndc[0][1], ndc[1][0], ndc[1][1], ndc[2][0], ndc[2][1])) {
                return 0;
            }
        }
        return 1;
    }
    float a0 = fabsf((ndc[1][0] - ndc[0][0]) * (ndc[2][1] - ndc[0][1]) -
                     (ndc[1][1] - ndc[0][1]) * (ndc[2][0] - ndc[0][0]));
    float a1 = fabsf((ndc[4][0] - ndc[3][0]) * (ndc[5][1] - ndc[3][1]) -
                     (ndc[4][1] - ndc[3][1]) * (ndc[5][0] - ndc[3][0]));
    if (a0 < 3.95f || a1 < 3.95f) return 0;
    for (int ci = 0; ci < 4; ci++) {
        int in0 = an_pt_in_tri2d(corners[ci][0], corners[ci][1],
                                 ndc[0][0], ndc[0][1], ndc[1][0], ndc[1][1], ndc[2][0], ndc[2][1]);
        int in1 = an_pt_in_tri2d(corners[ci][0], corners[ci][1],
                                 ndc[3][0], ndc[3][1], ndc[4][0], ndc[4][1], ndc[5][0], ndc[5][1]);
        if (!in0 && !in1) return 0;
    }
    return 1;
}

int p_vk_pass_sched_resolve_dcopy_rects(const p_vk_pass_sched_t *an,
                                        const vk_dcopy_query_t *q,
                                        vk_dcopy_rects_t *out) {
    if (!an || !an->deps.mm || !an->deps.tex || !an->deps.desc || !q) return 0;
    if (!p_vk_descriptors_ds_is_valid(an->deps.desc, q->ds0)) return 0;
    vk_tex_info_t dti;
    if (!p_vk_images_get_info(an->deps.tex, q->depth_slot, &dti)) return 0;
    if (q->vp_w <= 0.0f || q->vp_h <= 0.0f || q->sc_w == 0u || q->sc_h == 0u) return 0;
    uint32_t ubo_vbuf = 0u, ubo_boff = 0u, tex_slot = 0u, tex_gen = 1u;
    int ubo_is_dyn = 0;
    vk_tex_info_t sti;
    if (!p_vk_descriptors_ds_find_ubo(an->deps.desc, q->ds0, 0u, &ubo_vbuf, &ubo_boff, &ubo_is_dyn) ||
        !p_vk_descriptors_ds_find_tex(an->deps.desc, q->ds0, 1u, &tex_slot, &tex_gen) ||
        !p_vk_images_get_info(an->deps.tex, tex_slot, &sti)) {
        return 0;
    }
    uint32_t dyn_add = (ubo_is_dyn && q->has_dyn0) ? q->dyn0 : 0u;
    uint64_t uoff = (uint64_t)ubo_boff + (uint64_t)dyn_add;
    const uint8_t *uptr = (const uint8_t *)p_vk_kit_buffer_vbuf_cpu_ptr(an->deps.mm, ubo_vbuf, uoff, 16ull);
    if (!uptr) return 0;
    float ox_f = 0.0f, oy_f = 0.0f;
    bs_mem_copy(an->mem, &ox_f, sizeof(ox_f), uptr,      4u);
    bs_mem_copy(an->mem, &oy_f, sizeof(oy_f), uptr + 4u, 4u);
    if (!isfinite(ox_f) || !isfinite(oy_f) ||
        fabsf(ox_f - (float)(int32_t)ox_f) >= 1e-3f ||
        fabsf(oy_f - (float)(int32_t)oy_f) >= 1e-3f) {
        return 0;
    }
    int32_t vx0 = (int32_t)q->vp_x, vy0 = (int32_t)q->vp_y;
    int32_t vx1 = vx0 + (int32_t)q->vp_w, vy1 = vy0 + (int32_t)q->vp_h;
    int32_t sx0 = q->sc_x, sy0 = q->sc_y;
    int32_t sx1 = sx0 + (int32_t)q->sc_w, sy1 = sy0 + (int32_t)q->sc_h;
    int32_t dx0 = (vx0 > sx0) ? vx0 : sx0;
    int32_t dy0 = (vy0 > sy0) ? vy0 : sy0;
    int32_t dx1 = (vx1 < sx1) ? vx1 : sx1;
    int32_t dy1 = (vy1 < sy1) ? vy1 : sy1;
    int32_t dw  = dx1 - dx0, dh = dy1 - dy0;
    int32_t ox  = (int32_t)ox_f, oy = (int32_t)oy_f;
    int32_t rx0 = dx0 + ox, ry0 = dy0 + oy;
    if (dw <= 0 || dh <= 0 ||
        dx0 < 0 || dy0 < 0 || rx0 < 0 || ry0 < 0 ||
        (uint32_t)(dx0 + dw) > dti.width || (uint32_t)(dy0 + dh) > dti.height ||
        (uint32_t)(rx0 + dw) > sti.width || (uint32_t)(ry0 + dh) > sti.height ||
        (uint32_t)rx0 > 65535u || (uint32_t)ry0 > 65535u ||
        (uint32_t)dx0 > 65535u || (uint32_t)dy0 > 65535u ||
        sti.pixel_format != dti.pixel_format ||
        sti.sample_count > 1u || dti.sample_count > 1u) {
        return 0;
    }
    uint32_t s_root = p_vk_images_root_image(an->deps.tex, tex_slot);
    uint32_t d_root = p_vk_images_root_image(an->deps.tex, q->depth_slot);
    if (s_root == d_root &&
        p_vk_pass_sched_rects_overlap(rx0, ry0, rx0 + dw, ry0 + dh, dx0, dy0, dx0 + dw, dy0 + dh)) {
        return 0;
    }
    if (out) {
        out->src_vtex = tex_slot;
        out->src_gen  = tex_gen;
        out->rx0      = rx0;
        out->ry0      = ry0;
        out->dx0      = dx0;
        out->dy0      = dy0;
        out->dw       = dw;
        out->dh       = dh;
    }
    return 1;
}

static int an_add_id(uint32_t *arr, uint32_t *cnt, uint32_t cap, uint32_t id) {
    if (id == 0u) return 1;
    for (uint32_t i = 0u; i < *cnt; i++) {
        if (arr[i] == id) return 1;
    }
    if (*cnt >= cap) return 0;
    arr[(*cnt)++] = id;
    return 1;
}

static int an_sets_intersect(const uint32_t *a, uint32_t na, const uint32_t *b, uint32_t nb) {
    for (uint32_t i = 0u; i < na; i++) {
        for (uint32_t j = 0u; j < nb; j++) {
            if (a[i] == b[j]) return 1;
        }
    }
    return 0;
}

int p_vk_pass_sched_is_img_render_barrier(const vk_cmd_hdr_t *ch) {
    if (!ch || ch->op != VK_CMD_BARRIER || ch->size < (uint16_t)sizeof(vk_cmd_barrier_t)) return 0;
    const vk_cmd_barrier_t *bc = (const vk_cmd_barrier_t *)ch;
    if (bc->mem_cnt != 0u || bc->buf_cnt != 0u || bc->img_cnt == 0u) return 0;
    if (bc->flags & (VK_WIRE_BARRIER_IMG_OVERFLOW | VK_WIRE_BARRIER_WAIT_EVENT_BIT)) return 0;
    const uint64_t kNonGfxMask = 0x00000800ull /* COMPUTE */ | 0x00001000ull /* TRANSFER */ |
                                 0x00004000ull /* HOST */;
    if ((bc->src_stage_mask & kNonGfxMask) || (bc->dst_stage_mask & kNonGfxMask)) return 0;
    if ((bc->src_stage_mask & 0x00010000ull) || (bc->dst_stage_mask & 0x00010000ull)) {
        const uint64_t kGfxImgAcc = 0x0010ull /* INPUT_ATT_READ */ | 0x0020ull /* SHADER_READ */ |
                                    0x0080ull /* COLOR_ATT_READ */ | 0x0100ull /* COLOR_ATT_WRITE */ |
                                    0x0200ull /* DS_ATT_READ */    | 0x0400ull /* DS_ATT_WRITE */;
        uint64_t all_acc = bc->src_access_mask | bc->dst_access_mask;
        if (all_acc == 0ull || (all_acc & ~kGfxImgAcc) != 0ull) return 0;
    }
    return 1;
}

static int an_formats_copy_fuse_compat(uint32_t fmt_a, uint32_t fmt_b) {
    if (fmt_a == 0u || fmt_b == 0u) return 0;
    if (fmt_a == fmt_b) return 1;
    if ((fmt_a == BS_CORE_FMT_RGBA8_UNORM && fmt_b == BS_CORE_FMT_BGRA8_UNORM) ||
        (fmt_a == BS_CORE_FMT_BGRA8_UNORM && fmt_b == BS_CORE_FMT_RGBA8_UNORM)) return 1;
    if ((fmt_a == 71u /* RGBA8Unorm_sRGB */ && fmt_b == 81u /* BGRA8Unorm_sRGB */) ||
        (fmt_a == 81u /* BGRA8Unorm_sRGB */ && fmt_b == 71u /* RGBA8Unorm_sRGB */)) return 1;
    return 0;
}

uint32_t p_vk_pass_sched_vtex_mtl_fmt(const p_vk_pass_sched_t *an, uint32_t vtex, uint32_t bp_fmt) {
    if (bp_fmt != 0u && bp_fmt != 0xFFFFFFFFu) return bp_fmt;
    if (!an) return 0u;
    if (p_vk_images_is_swapchain(an->deps.tex, vtex)) {
        return an->deps.get_swap_fmt ? an->deps.get_swap_fmt(an->deps.cb_ctx) : BS_CORE_FMT_BGRA8_UNORM;
    }
    vk_tex_info_t ti;
    if (p_vk_images_get_info(an->deps.tex, vtex, &ti)) return ti.pixel_format;
    return 0u;
}

typedef struct an_dag_ds_ctx {
    const p_vk_pass_sched_t *an;
    vk_dag_pass_t           *out_p;
} an_dag_ds_ctx_t;

static int an_dag_parse_ds_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    an_dag_ds_ctx_t *dc = (an_dag_ds_ctx_t *)user_ctx;
    uint32_t dt = b->desc_type;
    if (dt == VK_DT_STORAGE_IMAGE || dt == VK_DT_STORAGE_TEXEL_BUFFER) return 1;
    if (b->slot != 0u &&
        (vk_dt_is_sampled_image(dt) || dt == VK_DT_INPUT_ATTACHMENT)) {
        uint32_t rimg = p_vk_images_root_image(dc->an->deps.tex, b->slot);
        if (!an_add_id(dc->out_p->rd, &dc->out_p->rd_cnt, VK_DAG_MAX_RD, rimg)) return 1;
    }
    return 0;
}

typedef struct an_dag_scan_st {
    int            has_pipe, has_ib, has_vp, has_sc, saw_draw, has_depth_wr, has_depth_bias;
    int            has_cur_hg, last_has_dyn0, all_draws_have_rect;
    uint32_t       vb_bound_mask, ds_bound_mask, draw_cnt, last_ds0, last_dyn0;
    float          cur_vp_x, cur_vp_y, cur_vp_w, cur_vp_h;
    int32_t        cur_sc_x, cur_sc_y;
    uint32_t       cur_sc_w, cur_sc_h;
    int32_t        u_x0, u_y0, u_x1, u_y1;
    int            rp_is_sub;
    int32_t        rp_area_x, rp_area_y;
    uint32_t       rp_area_w, rp_area_h;
    vk_gpso_info_t cur_hg;
} an_dag_scan_st_t;

static int an_dag_depth_bias_ready(const an_dag_scan_st_t *st) {
    if (!(st->cur_hg.depth_bias_en || (st->cur_hg.dyn_state_mask & VK_WIRE_DYN_DEPTH_BIAS_ENABLE))) return 1;
    return (st->cur_hg.has_static_depth_bias || st->has_depth_bias) ? 1 : 0;
}

static int an_dag_parse_pass_cmd(const p_vk_pass_sched_t *an, const vk_cmd_hdr_t *ch,
                                 an_dag_scan_st_t *st, vk_dag_pass_t *out_p) {
    switch (ch->op) {
        case VK_CMD_NOP:
        case VK_CMD_PUSH_CONST:
            return 1;
        case VK_CMD_BIND_PIPE: {
            const vk_cmd_bind_pipe_t *pc = (const vk_cmd_bind_pipe_t *)ch;
            if (pc->is_compute || !p_vk_gfx_pipes_get_gpso_info(an->deps.pso, pc->pso_slot, &st->cur_hg)) return 0;
            if (st->cur_hg.has_side_effects || st->cur_hg.is_tess || st->cur_hg.is_mesh || st->cur_hg.raster_discard || st->cur_hg.vp_count > 1u || st->cur_hg.sc_count > 1u) return 0;
            st->has_cur_hg = 1;
            st->has_pipe   = 1;
            if (st->cur_hg.has_static_vp) {
                st->has_vp   = 1;
                st->cur_vp_x = st->cur_hg.vps[0].x;
                st->cur_vp_w = st->cur_hg.vps[0].w;
                vk_normalize_viewport_y(st->cur_hg.vps[0].y, st->cur_hg.vps[0].h,
                                        &st->cur_vp_y, &st->cur_vp_h, NULL);
            }
            if (st->cur_hg.has_static_sc) {
                st->has_sc   = 1;
                st->cur_sc_x = (int32_t)st->cur_hg.scs[0].x; st->cur_sc_y = (int32_t)st->cur_hg.scs[0].y;
                st->cur_sc_w = st->cur_hg.scs[0].w;          st->cur_sc_h = st->cur_hg.scs[0].h;
            }
            return 1;
        }
        case VK_CMD_BIND_DS_HOST: {
            const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
            uint32_t sid_tmp = 0u, sc = 0u, dc_n = 0u;
            const uint32_t *sids = NULL, *doffs = NULL;
            p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, &doffs, &dc_n);
            if (dh->set_idx + sc > 8u) return 0;
            for (uint32_t si = 0u; si < sc; si++) {
                uint32_t did = sids[si];
                if (!p_vk_descriptors_ds_is_valid(an->deps.desc, did) ||
                    p_vk_descriptors_ds_is_bindless(an->deps.desc, did)) return 0;
                uint32_t sidx = (uint32_t)dh->set_idx + si;
                st->ds_bound_mask |= (1u << sidx);
                if (sidx == 0u) {
                    st->last_ds0      = did;
                    st->last_has_dyn0 = (dc_n > 0u && doffs != NULL) ? 1 : 0;
                    st->last_dyn0     = st->last_has_dyn0 ? doffs[0] : 0u;
                }
                an_dag_ds_ctx_t dc_ctx = { an, out_p };
                if (p_vk_descriptors_ds_for_each_binding(an->deps.desc, did, an_dag_parse_ds_cb, &dc_ctx)) return 0;
            }
            return 1;
        }
        case VK_CMD_SET_RASTER_STATE:
            if (((const vk_cmd_set_raster_state_t *)ch)->mask & BS_CORE_RASTER_DEPTH_BIAS_BIT) st->has_depth_bias = 1;
            return 1;
        case VK_CMD_SET_DYN_STATE:
            st->has_depth_wr = 1;
            return 1;
        case VK_CMD_CLEAR_ATT: {
            const vk_cmd_clear_att_t *ca = (const vk_cmd_clear_att_t *)ch;
            if (ca->rect_w == 0u || ca->rect_h == 0u || ca->rect_x < 0 || ca->rect_y < 0) return 0;
            an_clip_and_union_rect(ca->rect_x, ca->rect_y,
                                   ca->rect_x + (int32_t)ca->rect_w, ca->rect_y + (int32_t)ca->rect_h,
                                   st->rp_is_sub, st->rp_area_x, st->rp_area_y, st->rp_area_w, st->rp_area_h,
                                   &st->u_x0, &st->u_y0, &st->u_x1, &st->u_y1);
            if (ca->aspect_mask & 6u) st->has_depth_wr = 1;
            st->saw_draw  = 1;
            st->draw_cnt += 2u;
            return 1;
        }
        case VK_CMD_BIND_VB: {
            const vk_cmd_bind_vb_t *vbc = (const vk_cmd_bind_vb_t *)ch;
            if (vbc->binding < 32u) st->vb_bound_mask |= (1u << vbc->binding);
            return 1;
        }
        case VK_CMD_BIND_IB:
            st->has_ib = 1;
            return 1;
        case VK_CMD_SET_VIEWPORT: {
            const vk_cmd_viewport_t *vc = (const vk_cmd_viewport_t *)ch;
            st->has_vp   = 1;
            st->cur_vp_x = vc->x; st->cur_vp_w = vc->w;
            vk_normalize_viewport_y(vc->y, vc->h_vp, &st->cur_vp_y, &st->cur_vp_h, NULL);
            if (vc->sc_w > 0u && vc->sc_h > 0u) {
                st->has_sc   = 1;
                st->cur_sc_x = (int32_t)vc->sc_x; st->cur_sc_y = (int32_t)vc->sc_y;
                st->cur_sc_w = vc->sc_w;          st->cur_sc_h = vc->sc_h;
            }
            return 1;
        }
        case VK_CMD_SET_SCISSOR: {
            const vk_cmd_scissor_t *sc_c = (const vk_cmd_scissor_t *)ch;
            st->has_sc   = 1;
            st->cur_sc_x = sc_c->x; st->cur_sc_y = sc_c->y;
            st->cur_sc_w = sc_c->w; st->cur_sc_h = sc_c->h_sc;
            return 1;
        }
        case VK_CMD_DRAW:
        case VK_CMD_DRAW_INDEXED: {
            if (!st->has_pipe || !st->has_cur_hg || !st->has_vp || !st->has_sc) return 0;
            if (!an_dag_depth_bias_ready(st)) return 0;
            for (uint32_t ai = 0u; ai < st->cur_hg.vtx_attr_count && ai < 16u; ai++) {
                uint32_t b = st->cur_hg.vtx_attr_bindings[ai];
                if (b >= 32u || !(st->vb_bound_mask & (1u << b))) return 0;
            }
            if (ch->op == VK_CMD_DRAW_INDEXED && !st->has_ib) return 0;
            if ((st->ds_bound_mask & (uint32_t)st->cur_hg.used_set_mask) != (uint32_t)st->cur_hg.used_set_mask) return 0;
            if (st->cur_hg.depth_write ||
                (st->cur_hg.has_stencil &&
                 (st->cur_hg.stencil_ds_desc.front.write_mask != 0u ||
                  st->cur_hg.stencil_ds_desc.back.write_mask != 0u))) {
                st->has_depth_wr = 1;
            }
            if (st->cur_vp_w > 0.0f && st->cur_vp_h > 0.0f && st->cur_sc_w > 0u && st->cur_sc_h > 0u) {
                int32_t vx0 = (int32_t)st->cur_vp_x, vy0 = (int32_t)st->cur_vp_y;
                int32_t vx1 = vx0 + (int32_t)st->cur_vp_w, vy1 = vy0 + (int32_t)st->cur_vp_h;
                int32_t sx0 = st->cur_sc_x, sy0 = st->cur_sc_y;
                int32_t sx1 = sx0 + (int32_t)st->cur_sc_w, sy1 = sy0 + (int32_t)st->cur_sc_h;
                int32_t rx0 = (vx0 > sx0) ? vx0 : sx0, ry0 = (vy0 > sy0) ? vy0 : sy0;
                int32_t rx1 = (vx1 < sx1) ? vx1 : sx1, ry1 = (vy1 < sy1) ? vy1 : sy1;
                if (!an_clip_and_union_rect(rx0, ry0, rx1, ry1,
                                            st->rp_is_sub, st->rp_area_x, st->rp_area_y, st->rp_area_w, st->rp_area_h,
                                            &st->u_x0, &st->u_y0, &st->u_x1, &st->u_y1)) {
                    st->all_draws_have_rect = 0;
                }
            } else {
                st->all_draws_have_rect = 0;
            }
            st->saw_draw = 1;
            st->draw_cnt++;
            return 1;
        }
        default:
            return 0;
    }
}

static int an_dag_finalize_pass_rw(const p_vk_pass_sched_t *an, const vk_cmd_begin_pass_t *bp,
                                   int glued_clr, const an_dag_scan_st_t *st, vk_dag_pass_t *out_p) {
    vk_pass_ops_decoded_t ops;
    vk_cmd_decode_pass_ops(bp, &ops);
    if (bp->color_slot != 0u) {
        uint32_t c0r = p_vk_images_root_image(an->deps.tex, bp->color_slot);
        out_p->c0_root     = c0r;
        out_p->c0_is_clear = (glued_clr || ops.color_clears) ? 1u : 0u;
        out_p->extra_cnt   = (uint8_t)bp->extra_color_count;
        if (!an_add_id(out_p->wr, &out_p->wr_cnt, VK_DAG_MAX_WR, c0r)) return 0;
    }
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].tex_slot != 0u) {
            if (!an_add_id(out_p->wr, &out_p->wr_cnt, VK_DAG_MAX_WR,
                           p_vk_images_root_image(an->deps.tex, bp->extra_colors[ei].tex_slot))) return 0;
        }
    }
    if (bp->depth_slot != 0u) {
        uint32_t dr = p_vk_images_root_image(an->deps.tex, bp->depth_slot);
        if (st->has_depth_wr || ops.depth_clears || ops.stencil_clears) {
            if (!an_add_id(out_p->wr, &out_p->wr_cnt, VK_DAG_MAX_WR, dr)) return 0;
        } else {
            if (!an_add_id(out_p->rd, &out_p->rd_cnt, VK_DAG_MAX_RD, dr)) return 0;
        }
        if (bp->color_slot == 0u && bp->extra_color_count == 0u && !ops.depth_clears && !ops.stencil_clears &&
            bp->mip_slice_flags == 0u && dr != 0u && st->all_draws_have_rect &&
            st->u_x0 < st->u_x1 && st->u_y0 < st->u_y1) {
            out_p->d_only_root = dr;
            out_p->has_rect    = 1u;
            out_p->wr_x0 = st->u_x0; out_p->wr_y0 = st->u_y0;
            out_p->wr_x1 = st->u_x1; out_p->wr_y1 = st->u_y1;
            if (st->draw_cnt == 1u && st->has_cur_hg && st->cur_hg.is_depth_rect_copy && st->last_ds0 != 0u) {
                vk_dcopy_query_t dq = {
                    bp->depth_slot, st->last_ds0, st->last_has_dyn0, st->last_dyn0,
                    st->cur_vp_x, st->cur_vp_y, st->cur_vp_w, st->cur_vp_h,
                    st->cur_sc_x, st->cur_sc_y, st->cur_sc_w, st->cur_sc_h
                };
                vk_dcopy_rects_t dr_out;
                if (p_vk_pass_sched_resolve_dcopy_rects(an, &dq, &dr_out)) {
                    out_p->is_dcopy       = 1u;
                    out_p->dcopy_src_root = p_vk_images_root_image(an->deps.tex, dr_out.src_vtex);
                    out_p->rd_x0 = dr_out.rx0;             out_p->rd_y0 = dr_out.ry0;
                    out_p->rd_x1 = dr_out.rx0 + dr_out.dw; out_p->rd_y1 = dr_out.ry0 + dr_out.dh;
                    out_p->wr_x0 = dr_out.dx0;             out_p->wr_y0 = dr_out.dy0;
                    out_p->wr_x1 = dr_out.dx0 + dr_out.dw; out_p->wr_y1 = dr_out.dy0 + dr_out.dh;
                }
            }
        }
    }
    return 1;
}

static uint32_t an_skip_img_barriers(const uint8_t *base, uint32_t cur, uint32_t byte_len) {
    const vk_cmd_hdr_t *nh;
    while ((nh = vk_cmd_stream_peek_at(base, cur, byte_len)) != NULL) {
        if (!p_vk_pass_sched_is_img_render_barrier(nh)) break;
        cur += nh->size;
    }
    return cur;
}

static int an_dag_parse_pass(const p_vk_pass_sched_t *an, const uint8_t *base, uint32_t byte_len,
                             uint32_t start_off, vk_dag_pass_t *out_p) {
    uint32_t orig_start = start_off, glued_clr_root = 0u;
    int glued_clr = 0;
    uint32_t disp_w = 800u, disp_h = 600u;
    if (an->deps.get_display_dim) an->deps.get_display_dim(an->deps.cb_ctx, &disp_w, &disp_h);

    for (int attempt = 0; attempt < 2; attempt++) {
        const vk_cmd_hdr_t *bh = vk_cmd_stream_peek_at(base, start_off, byte_len);
        if (!bh) return 0;
        if (bh->op != VK_CMD_BEGIN_PASS && bh->op != VK_CMD_BEGIN_RP_HOST && bh->op != VK_CMD_BEGIN_RENDERING_HOST) return 0;

        vk_cmd_begin_pass_t bp_tmp;
        an_dag_scan_st_t st;
        bs_mem_zero(an->mem, &st, sizeof(st));
        st.all_draws_have_rect = 1;
        st.u_x0 = 0x7FFFFFFF; st.u_y0 = 0x7FFFFFFF;
        st.u_x1 = -0x7FFFFFFF; st.u_y1 = -0x7FFFFFFF;
        uint32_t rp_post_clr = 0u;
        const vk_cmd_begin_pass_t *bp = (bh->op == VK_CMD_BEGIN_PASS)
            ? (const vk_cmd_begin_pass_t *)bh
            : (p_vk_renderpass_resolve_hdr_ex(an->deps.rp, bh, &bp_tmp, &st.rp_is_sub, &rp_post_clr,
                                        &st.rp_area_x, &st.rp_area_y, &st.rp_area_w, &st.rp_area_h) ? &bp_tmp : NULL);
        if (!bp || bp->resolve_slot != 0u || (bp->color_slot == 0u && bp->depth_slot == 0u)) return 0;
        if (p_vk_images_is_swapchain(an->deps.tex, bp->color_slot) ||
            p_vk_images_is_swapchain(an->deps.tex, bp->depth_slot)) return 0;
        for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            if (bp->extra_colors[ei].resolve_tex_slot != 0u ||
                p_vk_images_is_swapchain(an->deps.tex, bp->extra_colors[ei].tex_slot)) return 0;
        }
        if (bh->op == VK_CMD_BEGIN_RP_HOST && bh->size >= sizeof(vk_cmd_begin_rp_host_t) &&
            !p_vk_renderpass_is_simple_single_subpass(an->deps.rp, ((const vk_cmd_begin_rp_host_t *)bh)->rp_id)) return 0;
        if (glued_clr && (bp->color_slot == 0u || p_vk_images_root_image(an->deps.tex, bp->color_slot) != glued_clr_root)) return 0;

        bs_mem_zero(an->mem, out_p, sizeof(*out_p));
        out_p->start_off       = orig_start;
        out_p->draw_pass_start = start_off;
        out_p->area = (uint64_t)(bp->width ? bp->width : disp_w) * (uint64_t)(bp->height ? bp->height : disp_h);
        if (st.rp_is_sub && st.rp_area_w > 0u && st.rp_area_h > 0u && st.rp_area_x >= 0 && st.rp_area_y >= 0) {
            st.has_sc   = 1;
            st.cur_sc_x = st.rp_area_x; st.cur_sc_y = st.rp_area_y;
            st.cur_sc_w = st.rp_area_w; st.cur_sc_h = st.rp_area_h;
            if (rp_post_clr & 6u) {
                st.has_depth_wr = 1; st.saw_draw = 1; st.draw_cnt += 2u;
                st.u_x0 = st.rp_area_x; st.u_y0 = st.rp_area_y;
                st.u_x1 = st.rp_area_x + (int32_t)st.rp_area_w;
                st.u_y1 = st.rp_area_y + (int32_t)st.rp_area_h;
            }
        }

        vk_cmd_iter_t it;
        vk_cmd_iter_init(&it, base, start_off + bh->size, byte_len);
        uint32_t cur = start_off + bh->size;
        int saw_end = 0;
        const vk_cmd_hdr_t *ch = NULL;
        while ((ch = vk_cmd_iter_next(&it, &cur)) != NULL) {
            if (ch->op == VK_CMD_END_PASS || ch->op == VK_CMD_END_RP_HOST) {
                out_p->pass_end_off   = cur;
                out_p->pass_close_off = it.off;
                cur     = it.off;
                saw_end = 1;
                break;
            }
            if (!an_dag_parse_pass_cmd(an, ch, &st, out_p)) return 0;
        }
        if (!saw_end) return 0;
        if (!st.saw_draw) {
            if (!glued_clr && bp->color_slot != 0u && bp->extra_color_count == 0u && bp->depth_slot == 0u &&
                (bp->color_load == BS_CORE_LOAD_CLEAR || (bp->color_load == 0xFFu && bp->clear_color)) &&
                out_p->pass_end_off == start_off + bh->size) {
                glued_clr      = 1;
                glued_clr_root = p_vk_images_root_image(an->deps.tex, bp->color_slot);
                start_off      = an_skip_img_barriers(base, cur, byte_len);
                continue;
            }
            return 0;
        }
        if (!an_dag_finalize_pass_rw(an, bp, glued_clr, &st, out_p)) return 0;
        uint32_t bar_end = an_skip_img_barriers(base, cur, byte_len);
        out_p->has_trailing_bar = (bar_end > cur) ? 1u : 0u;
        out_p->end_off = bar_end;
        return 1;
    }
    return 0;
}

typedef struct an_dead_copy_ds_ctx {
    const p_vk_pass_sched_t *an;
    uint32_t                 src_root;
    uint32_t                *chain_reads;
    uint32_t                *chain_read_cnt;
} an_dead_copy_ds_ctx_t;

static int an_dead_copy_ds_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    an_dead_copy_ds_ctx_t *dc = (an_dead_copy_ds_ctx_t *)user_ctx;
    uint32_t dt = b->desc_type;
    if (vk_dt_is_storage_write(dt)) {
        return 1;
    }
    if (b->slot != 0u &&
        (vk_dt_is_sampled_image(dt) || dt == VK_DT_INPUT_ATTACHMENT)) {
        uint32_t rr = p_vk_images_root_image(dc->an->deps.tex, b->slot);
        if (rr == dc->src_root) return 1;
        if (!an_add_id(dc->chain_reads, dc->chain_read_cnt, 64u, rr)) return 1;
    }
    return 0;
}

typedef struct an_dc_pass_scan {
    uint32_t end_off, next_off, draws, vgpso;
    uint32_t ds_cur[4], dyn_cur[8], dyn_cnt;
    uint32_t vb0, vb0_off, ib, ib_off, ib_u32;
    int      draw_is_idx, uses_depth;
    uint32_t draw_cnt, first_idx, first_vtx;
    int32_t  vtx_off;
    float    vp_x, vp_y, vp_w, vp_h;
    int32_t  sc_x, sc_y;
    uint32_t sc_w, sc_h;
} an_dc_pass_scan_t;

static int an_dead_copy_scan_pass(const p_vk_pass_sched_t *an, const vk_dead_copy_query_t *q,
                                  uint32_t body_off, int same_as_src, uint32_t src_root,
                                  uint32_t *chain_reads, uint32_t *chain_read_cnt,
                                  an_dc_pass_scan_t *ps) {
    bs_mem_zero(an->mem, ps, sizeof(*ps));
    ps->vp_w = (float)q->vw; ps->vp_h = (float)q->vh;
    ps->sc_w = q->vw;        ps->sc_h = q->vh;

    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, q->base, body_off, q->byte_len);
    uint32_t icur = body_off;
    const vk_cmd_hdr_t *ch = NULL;
    while ((ch = vk_cmd_iter_next(&it, &icur)) != NULL) {
        if (ch->op == VK_CMD_END_PASS || ch->op == VK_CMD_END_RP_HOST) {
            ps->end_off  = icur;
            ps->next_off = it.off;
            return (ps->draws > 0u && ps->vgpso != 0u) ? 1 : 0;
        }
        switch (ch->op) {
            case VK_CMD_BIND_PIPE: {
                const vk_cmd_bind_pipe_t *pc = (const vk_cmd_bind_pipe_t *)ch;
                vk_gpso_info_t hg;
                if (pc->is_compute || !p_vk_gfx_pipes_get_gpso_info(an->deps.pso, pc->pso_slot, &hg)) return 0;
                if (hg.has_side_effects || hg.is_tess || hg.is_mesh || hg.raster_discard ||
                    hg.vp_count > 1u || hg.sc_count > 1u) return 0;
                ps->vgpso = pc->pso_slot;
                if (hg.has_static_vp) { ps->vp_x = hg.vps[0].x; ps->vp_y = hg.vps[0].y; ps->vp_w = hg.vps[0].w; ps->vp_h = hg.vps[0].h; }
                if (hg.has_static_sc) { ps->sc_x = (int32_t)hg.scs[0].x; ps->sc_y = (int32_t)hg.scs[0].y; ps->sc_w = hg.scs[0].w; ps->sc_h = hg.scs[0].h; }
                if (hg.depth_test || hg.depth_write || hg.has_stencil) ps->uses_depth = 1;
                break;
            }
            case VK_CMD_BIND_DS_HOST: {
                const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
                uint32_t sid_tmp = 0u, sc = 0u, dc = 0u;
                const uint32_t *sids = NULL, *doffs = NULL;
                p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, &doffs, &dc);
                if (dh->set_idx + sc > 4u) return 0;
                if (dc > 0u && doffs) {
                    ps->dyn_cnt = (dc <= 8u) ? dc : 8u;
                    bs_mem_copy(an->mem, ps->dyn_cur, sizeof(ps->dyn_cur), doffs, (uint64_t)ps->dyn_cnt * sizeof(uint32_t));
                }
                for (uint32_t si = 0u; si < sc; si++) {
                    uint32_t did = sids[si];
                    if (!p_vk_descriptors_ds_is_valid(an->deps.desc, did) ||
                        p_vk_descriptors_ds_is_bindless(an->deps.desc, did)) return 0;
                    ps->ds_cur[dh->set_idx + si] = did;
                    if (same_as_src) {
                        an_dead_copy_ds_ctx_t dctx = { an, src_root, chain_reads, chain_read_cnt };
                        if (p_vk_descriptors_ds_for_each_binding(an->deps.desc, did, an_dead_copy_ds_cb, &dctx)) return 0;
                    }
                }
                break;
            }
            case VK_CMD_BIND_VB: {
                const vk_cmd_bind_vb_t *vbc = (const vk_cmd_bind_vb_t *)ch;
                if (vbc->binding == 0u) { ps->vb0 = vbc->slot; ps->vb0_off = vbc->byte_offset; }
                break;
            }
            case VK_CMD_BIND_IB: {
                const vk_cmd_bind_ib_t *ibc = (const vk_cmd_bind_ib_t *)ch;
                ps->ib = ibc->slot; ps->ib_off = ibc->byte_offset;
                ps->ib_u32 = (ibc->index_type == 1u) ? 1u : 0u;
                break;
            }
            case VK_CMD_SET_VIEWPORT: {
                const vk_cmd_viewport_t *vc = (const vk_cmd_viewport_t *)ch;
                ps->vp_x = vc->x; ps->vp_y = vc->y; ps->vp_w = vc->w; ps->vp_h = vc->h_vp;
                if (vc->sc_w > 0u && vc->sc_h > 0u) {
                    ps->sc_x = (int32_t)vc->sc_x; ps->sc_y = (int32_t)vc->sc_y;
                    ps->sc_w = vc->sc_w;          ps->sc_h = vc->sc_h;
                }
                break;
            }
            case VK_CMD_SET_SCISSOR: {
                const vk_cmd_scissor_t *sc = (const vk_cmd_scissor_t *)ch;
                ps->sc_x = (int32_t)sc->x; ps->sc_y = (int32_t)sc->y;
                ps->sc_w = sc->w;          ps->sc_h = sc->h_sc;
                break;
            }
            case VK_CMD_DRAW: {
                const vk_cmd_draw_t *dc = (const vk_cmd_draw_t *)ch;
                if (++ps->draws == 1u && dc->instance_count == 1u) {
                    ps->draw_is_idx = 0; ps->draw_cnt = dc->vertex_count; ps->first_vtx = dc->first_vertex;
                }
                break;
            }
            case VK_CMD_DRAW_INDEXED: {
                const vk_cmd_draw_indexed_t *dc = (const vk_cmd_draw_indexed_t *)ch;
                if (++ps->draws == 1u && dc->instance_count == 1u) {
                    ps->draw_is_idx = 1; ps->draw_cnt = dc->index_count;
                    ps->first_idx = dc->first_index; ps->vtx_off = dc->vertex_offset;
                }
                break;
            }
            default:
                return 0;
        }
    }
    return 0;
}

static int an_dead_copy_verify_target(const p_vk_pass_sched_t *an, const vk_dead_copy_query_t *q,
                                      const vk_cmd_begin_pass_t *bp, const an_dc_pass_scan_t *ps,
                                      const uint32_t *chain_reads, uint32_t chain_read_cnt,
                                      uint32_t copy_off, vk_dead_copy_result_t *out) {
    if (ps->draws != 1u) return 0;
    if (bp->depth_slot != 0u) {
        vk_pass_ops_decoded_t ops;
        vk_cmd_decode_pass_ops(bp, &ops);
        if (ps->uses_depth || ops.depth_clears || ops.stencil_clears) return 0;
    }
    vk_gpso_info_t chg;
    if (!p_vk_gfx_pipes_get_gpso_info(an->deps.pso, ps->vgpso, &chg)) return 0;
    if (chg.cc_fs_kind == 0u || chg.cc_vs_kind == 0u) return 0;
    if ((ps->draw_is_idx && ps->draw_cnt != 3u && ps->draw_cnt != 6u) ||
        (!ps->draw_is_idx && ps->draw_cnt != 3u && ps->draw_cnt != 4u && ps->draw_cnt != 6u)) return 0;
    if (!vk_viewport_covers_extent(ps->vp_x, ps->vp_y, ps->vp_w, ps->vp_h, q->vw, q->vh)) return 0;
    if (!(ps->sc_x <= 0 && ps->sc_y <= 0 && ps->sc_w >= q->vw && ps->sc_h >= q->vh)) return 0;

    uint32_t t_dsid = (chg.cc_fs_set < 4u) ? ps->ds_cur[chg.cc_fs_set] : 0u;
    uint32_t copy_src_vtex = 0u;
    if (!p_vk_descriptors_ds_find_tex(an->deps.desc, t_dsid, chg.cc_fs_bnd, &copy_src_vtex, NULL)) return 0;
    if (!p_vk_images_same_image(an->deps.tex, copy_src_vtex, q->src_vtex)) return 0;

    uint32_t dst_vtex = bp->color_slot;
    int dst_is_swap   = p_vk_images_is_swapchain(an->deps.tex, dst_vtex);
    uint32_t fmt_b    = p_vk_pass_sched_vtex_mtl_fmt(an, dst_vtex, bp->color_fmt);
    if (!an_formats_copy_fuse_compat(q->fmt_a, fmt_b)) return 0;
    if (!dst_is_swap && q->fmt_a == fmt_b) return 0;
    if (!dst_is_swap) {
        vk_tex_info_t dti;
        if (!p_vk_images_get_info(an->deps.tex, dst_vtex, &dti)) return 0;
        if (dti.is_3d || dti.is_cube || dti.mip_levels != 1u || dti.array_layers != 1u ||
            dti.sample_count > 1u || dti.width != q->vw || dti.height != q->vh) return 0;
        uint32_t dst_root = p_vk_images_root_image(an->deps.tex, dst_vtex);
        if (an_sets_intersect(&dst_root, 1u, chain_reads, chain_read_cnt)) return 0;
        uint32_t dst_ps = an_resolved_phys(an, dst_vtex);
        if (vk_pass_hazards_mask_test(q->p0_read_mask, dst_ps)) return 0;
    }
    vk_fscopy_query_t fq = {
        &chg, q->vw, q->vh, ps->vp_x, ps->vp_y, ps->vp_w, ps->vp_h,
        ps->vb0, ps->vb0_off, ps->draw_is_idx, ps->ib, ps->ib_off, ps->ib_u32,
        ps->draw_cnt, ps->first_idx, ps->first_vtx, ps->vtx_off, ps->ds_cur, ps->dyn_cur, ps->dyn_cnt
    };
    if (!p_vk_pass_sched_verify_fullscreen_copy(an, &fq)) return 0;
    const vk_cmd_hdr_t *eh = (const vk_cmd_hdr_t *)(q->base + ps->end_off);
    if (vk_cmd_liveness_used_later(an->deps.liveness, q->base, ps->end_off + eh->size, q->byte_len,
                                   q->src_vtex, q->bound_ds, q->bound_comp_ds)) return 0;

    out->dst_vtex = dst_vtex;
    out->dst_gen  = bp->color_gen;
    out->dst_fmt  = fmt_b;
    out->copy_off = copy_off;
    return 1;
}

int p_vk_pass_sched_find_trailing_dead_copy(const p_vk_pass_sched_t *an,
                                            const vk_dead_copy_query_t *q,
                                            vk_dead_copy_result_t *out) {
    if (!an || !an->deps.mm || !an->deps.tex || !an->deps.desc || !an->deps.pso || !q || !out) return 0;
    if (q->p0_reads_unknown || q->fmt_a == 0u || q->src_vtex == 0u) return 0;
    uint32_t src_root = p_vk_images_root_image(an->deps.tex, q->src_vtex);
    if (src_root == 0u) return 0;

    uint32_t disp_w = 800u, disp_h = 600u;
    if (an->deps.get_display_dim) an->deps.get_display_dim(an->deps.cb_ctx, &disp_w, &disp_h);

    uint32_t chain_reads[64];
    uint32_t chain_read_cnt = 0u;
    uint32_t cur = q->after_p0_off;
    for (uint32_t step = 0u; step < 5u; step++) {
        cur = an_skip_img_barriers(q->base, cur, q->byte_len);
        const vk_cmd_hdr_t *ph = vk_cmd_stream_peek_at(q->base, cur, q->byte_len);
        if (!ph) return 0;
        if (ph->op != VK_CMD_BEGIN_PASS && ph->op != VK_CMD_BEGIN_RP_HOST && ph->op != VK_CMD_BEGIN_RENDERING_HOST) return 0;
        vk_cmd_begin_pass_t bp_tmp;
        const vk_cmd_begin_pass_t *bp = p_vk_renderpass_decode_begin_pass(an->deps.rp, ph, &bp_tmp);
        if (!bp || bp->color_slot == 0u || bp->extra_color_count != 0u ||
            bp->resolve_slot != 0u || bp->mip_slice_flags != 0u) return 0;
        uint32_t pw = bp->width ? bp->width : disp_w;
        uint32_t ph_h = bp->height ? bp->height : disp_h;
        if (pw != q->vw || ph_h != q->vh) return 0;

        int same_as_src = p_vk_images_same_image(an->deps.tex, bp->color_slot, q->src_vtex);
        an_dc_pass_scan_t ps;
        if (!an_dead_copy_scan_pass(an, q, cur + ph->size, same_as_src, src_root,
                                    chain_reads, &chain_read_cnt, &ps)) return 0;
        if (same_as_src) {
            if (bp->depth_slot != 0u || step >= 3u) return 0;
            cur = ps.next_off;
            continue;
        }
        return an_dead_copy_verify_target(an, q, bp, &ps, chain_reads, chain_read_cnt, cur, out);
    }
    return 0;
}

static int an_dag_passes_conflict(const vk_dag_pass_t *a, const vk_dag_pass_t *b) {
    if (a->d_only_root != 0u && a->d_only_root == b->d_only_root && a->has_rect && b->has_rect) {
        uint32_t dr = a->d_only_root;
        int other_haz = 0;
        for (uint32_t i = 0u; i < a->wr_cnt && !other_haz; i++) {
            if (a->wr[i] == dr) continue;
            if (an_sets_intersect(&a->wr[i], 1u, b->rd, b->rd_cnt) ||
                an_sets_intersect(&a->wr[i], 1u, b->wr, b->wr_cnt)) other_haz = 1;
        }
        for (uint32_t i = 0u; i < a->rd_cnt && !other_haz; i++) {
            if (a->rd[i] == dr) continue;
            if (an_sets_intersect(&a->rd[i], 1u, b->wr, b->wr_cnt)) other_haz = 1;
        }
        if (!other_haz) {
            int a_reads_dr = (a->is_dcopy && a->dcopy_src_root == dr) ? 1 : 0;
            int b_reads_dr = (b->is_dcopy && b->dcopy_src_root == dr) ? 1 : 0;
            if (!a->is_dcopy && an_sets_intersect(&dr, 1u, a->rd, a->rd_cnt)) return 1;
            if (!b->is_dcopy && an_sets_intersect(&dr, 1u, b->rd, b->rd_cnt)) return 1;
            if (p_vk_pass_sched_rects_overlap(a->wr_x0, a->wr_y0, a->wr_x1, a->wr_y1,
                                              b->wr_x0, b->wr_y0, b->wr_x1, b->wr_y1)) return 1;
            if (b_reads_dr && p_vk_pass_sched_rects_overlap(a->wr_x0, a->wr_y0, a->wr_x1, a->wr_y1,
                                                            b->rd_x0, b->rd_y0, b->rd_x1, b->rd_y1)) return 1;
            if (a_reads_dr && p_vk_pass_sched_rects_overlap(a->rd_x0, a->rd_y0, a->rd_x1, a->rd_y1,
                                                            b->wr_x0, b->wr_y0, b->wr_x1, b->wr_y1)) return 1;
            return 0;
        }
    }
    return (an_sets_intersect(a->wr, a->wr_cnt, b->rd, b->rd_cnt) ||
            an_sets_intersect(a->rd, a->rd_cnt, b->wr, b->wr_cnt) ||
            an_sets_intersect(a->wr, a->wr_cnt, b->wr, b->wr_cnt)) ? 1 : 0;
}

static int an_dag_compute_order(const vk_dag_pass_t *win, uint32_t n, uint32_t order[VK_DAG_MAX_PASSES]) {
    uint32_t lvl[VK_DAG_MAX_PASSES];
    uint32_t max_lvl = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t l = 0u;
        for (uint32_t j = 0u; j < i; j++) {
            if (an_dag_passes_conflict(&win[j], &win[i]) && lvl[j] + 1u > l) l = lvl[j] + 1u;
        }
        lvl[i] = l;
        if (l > max_lvl) max_lvl = l;
    }
    int has_inversion = 0;
    for (uint32_t i = 1u; i < n; i++) {
        if (lvl[i] < lvl[i - 1u] || (lvl[i] == 0u && win[i].is_dcopy && !win[i - 1u].is_dcopy)) {
            has_inversion = 1;
            break;
        }
    }
    if (!has_inversion || max_lvl + 1u >= n) return 0;
    for (uint32_t i = 0u; i < n; i++) order[i] = i;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u) {
            uint32_t prev = order[j - 1u];
            int less = 0;
            if (lvl[key] != lvl[prev]) {
                less = (lvl[key] < lvl[prev]);
            } else if (win[key].is_dcopy != win[prev].is_dcopy) {
                less = (lvl[key] == 0u) ? (win[key].is_dcopy > win[prev].is_dcopy)
                                        : (win[key].is_dcopy < win[prev].is_dcopy);
            } else {
                less = (win[key].area > win[prev].area);
            }
            if (!less) break;
            order[j] = prev;
            j--;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (order[i] != i) return 1;
    }
    return 0;
}

static int an_dag_emit_window(p_vk_pass_sched_t *an, const uint8_t *base, uint32_t byte_len,
                              const vk_dag_pass_t *win, uint32_t n, const uint32_t *order,
                              uint32_t copied_up_to, uint32_t *dst_len) {
    if (!an_ensure_scratch(an, byte_len + 2048u)) return 0;
    uint32_t win_start = win[0].start_off;
    if (win_start > copied_up_to) {
        uint32_t plen = win_start - copied_up_to;
        bs_mem_copy(an->mem, an->dag_scratch + *dst_len, an->dag_scratch_cap - *dst_len, base + copied_up_to, plen);
        *dst_len += plen;
    }
    uint32_t def_bar_k[VK_DAG_MAX_PASSES];
    uint32_t def_bar_cnt = 0u;
    for (uint32_t k = 0u; k < n; k++) {
        const vk_dag_pass_t *p   = &win[order[k]];
        const vk_dag_pass_t *nxt = (k + 1u < n) ? &win[order[k + 1u]] : NULL;
        int defer_bar = (p->has_trailing_bar && p->pass_close_off > p->start_off &&
                         p->pass_close_off < p->end_off && p->d_only_root != 0u && !p->is_dcopy &&
                         nxt != NULL && nxt->d_only_root == p->d_only_root && !nxt->is_dcopy);
        uint32_t emit_end = defer_bar ? p->pass_close_off : p->end_off;
        uint32_t slen = emit_end - p->start_off;
        if (*dst_len + slen > an->dag_scratch_cap &&
            !an_ensure_scratch(an, an->dag_scratch_cap * 2u + slen)) return 0;
        bs_mem_copy(an->mem, an->dag_scratch + *dst_len, an->dag_scratch_cap - *dst_len, base + p->start_off, slen);
        *dst_len += slen;
        if (defer_bar) {
            def_bar_k[def_bar_cnt++] = order[k];
        } else if (def_bar_cnt > 0u) {
            for (uint32_t bi = 0u; bi < def_bar_cnt; bi++) {
                const vk_dag_pass_t *bp_d = &win[def_bar_k[bi]];
                uint32_t blen = bp_d->end_off - bp_d->pass_close_off;
                if (*dst_len + blen > an->dag_scratch_cap &&
                    !an_ensure_scratch(an, an->dag_scratch_cap * 2u + blen)) return 0;
                bs_mem_copy(an->mem, an->dag_scratch + *dst_len, an->dag_scratch_cap - *dst_len, base + bp_d->pass_close_off, blen);
                *dst_len += blen;
            }
            def_bar_cnt = 0u;
        }
    }
    if (order[n - 1u] != n - 1u) {
        const vk_dag_pass_t *lp  = &win[n - 1u];
        const vk_cmd_hdr_t  *lbh = (const vk_cmd_hdr_t *)(base + lp->draw_pass_start);
        vk_cmd_iter_t sit;
        vk_cmd_iter_init(&sit, base, lp->draw_pass_start + lbh->size, lp->pass_end_off);
        const vk_cmd_hdr_t *sh = NULL;
        while ((sh = vk_cmd_iter_next(&sit, NULL)) != NULL) {
            if (sh->op == VK_CMD_BIND_PIPE || sh->op == VK_CMD_BIND_DS_HOST ||
                sh->op == VK_CMD_BIND_VB || sh->op == VK_CMD_BIND_IB ||
                sh->op == VK_CMD_SET_VIEWPORT || sh->op == VK_CMD_SET_SCISSOR ||
                sh->op == VK_CMD_PUSH_CONST || sh->op == VK_CMD_SET_DYN_STATE ||
                sh->op == VK_CMD_SET_RASTER_STATE) {
                if (*dst_len + sh->size > an->dag_scratch_cap &&
                    !an_ensure_scratch(an, an->dag_scratch_cap * 2u + sh->size)) return 0;
                bs_mem_copy(an->mem, an->dag_scratch + *dst_len, an->dag_scratch_cap - *dst_len, sh, sh->size);
                *dst_len += sh->size;
            }
        }
    }
    return 1;
}

static const uint8_t *an_dag_schedule(p_vk_pass_sched_t *an, const uint8_t *base,
                                      uint32_t byte_len, uint32_t *out_len) {
    if (!an || !base || byte_len < 128u || !out_len) return NULL;
    uint32_t off = 0u, dst_len = 0u, copied_up_to = 0u;
    int any_reordered = 0;

    const vk_cmd_hdr_t *h;
    while ((h = vk_cmd_stream_peek_at(base, off, byte_len)) != NULL) {
        if (h->op == VK_CMD_BEGIN_PASS || h->op == VK_CMD_BEGIN_RP_HOST || h->op == VK_CMD_BEGIN_RENDERING_HOST) {
            vk_dag_pass_t win[VK_DAG_MAX_PASSES];
            uint32_t n = 0u, wcur = off;
            while (n < VK_DAG_MAX_PASSES && an_dag_parse_pass(an, base, byte_len, wcur, &win[n])) {
                wcur = win[n].end_off;
                if (n > 0u && !win[n - 1u].has_trailing_bar &&
                    win[n - 1u].c0_root != 0u && win[n - 1u].c0_root == win[n].c0_root &&
                    !win[n].c0_is_clear && win[n - 1u].extra_cnt == win[n].extra_cnt &&
                    !an_sets_intersect(&win[n - 1u].c0_root, 1u, win[n].rd, win[n].rd_cnt)) {
                    vk_dag_pass_t *prev = &win[n - 1u];
                    int merged_ok = 1;
                    for (uint32_t k = 0u; k < win[n].wr_cnt && merged_ok; k++)
                        merged_ok = an_add_id(prev->wr, &prev->wr_cnt, VK_DAG_MAX_WR, win[n].wr[k]);
                    for (uint32_t k = 0u; k < win[n].rd_cnt && merged_ok; k++)
                        merged_ok = an_add_id(prev->rd, &prev->rd_cnt, VK_DAG_MAX_RD, win[n].rd[k]);
                    if (merged_ok) {
                        prev->draw_pass_start  = win[n].draw_pass_start;
                        prev->pass_end_off     = win[n].pass_end_off;
                        prev->end_off          = win[n].end_off;
                        prev->has_trailing_bar = win[n].has_trailing_bar;
                        continue;
                    }
                }
                n++;
            }
            if (n > an->stats.dag_max_window_passes) an->stats.dag_max_window_passes = n;
            if (n == VK_DAG_MAX_PASSES) {
                const vk_cmd_hdr_t *nh = vk_cmd_stream_peek_at(base, wcur, byte_len);
                if (nh && (nh->op == VK_CMD_BEGIN_PASS || nh->op == VK_CMD_BEGIN_RP_HOST ||
                           nh->op == VK_CMD_BEGIN_RENDERING_HOST)) {
                    an->stats.dag_windows_capped++;
                }
            }
            uint32_t order[VK_DAG_MAX_PASSES];
            if (n >= 3u && an_dag_compute_order(win, n, order)) {
                if (!an_dag_emit_window(an, base, byte_len, win, n, order, copied_up_to, &dst_len)) return NULL;
                copied_up_to  = wcur;
                any_reordered = 1;
                off = wcur;
                continue;
            }
            if (n > 0u) { off = wcur; continue; }
        }
        off += h->size;
    }

    if (!any_reordered) return NULL;
    if (copied_up_to < byte_len) {
        uint32_t tail = byte_len - copied_up_to;
        if (!an_ensure_scratch(an, dst_len + tail)) return NULL;
        bs_mem_copy(an->mem, an->dag_scratch + dst_len, an->dag_scratch_cap - dst_len, base + copied_up_to, tail);
        dst_len += tail;
    }
    *out_len = dst_len;
    return an->dag_scratch;
}

#define VK_HSR_MAX_DRAWS 256u

typedef struct an_hsr_pkt {
    uint32_t off;
    uint16_t size;
    uint16_t pad_;
} an_hsr_pkt_t;

typedef struct an_hsr_state {
    an_hsr_pkt_t pipe;
    an_hsr_pkt_t ds[8];
    an_hsr_pkt_t vb[8];
    an_hsr_pkt_t ib;
    an_hsr_pkt_t vp;
    an_hsr_pkt_t sc;
    an_hsr_pkt_t push;
} an_hsr_state_t;

typedef struct an_hsr_item {
    uint32_t       setup_start;
    uint32_t       draw_off;
    uint32_t       draw_end;
    uint16_t       draw_size;
    uint16_t       pad_;
    an_hsr_state_t state;
} an_hsr_item_t;

static int an_hsr_ensure_scratch(p_vk_pass_sched_t *an, uint32_t need) {
    if (need <= an->hsr_scratch_cap) return 1;
    uint8_t *nb = (uint8_t *)bs_mem_host_realloc(an->mem, an->hsr_scratch, need, 16u);
    if (!nb) return 0;
    an->hsr_scratch     = nb;
    an->hsr_scratch_cap = need;
    return 1;
}

static int an_hsr_append(p_vk_pass_sched_t *an, const uint8_t *src, uint32_t len, uint32_t *io_len) {
    if (len == 0u) return 1;
    if (!an_hsr_ensure_scratch(an, *io_len + len)) return 0;
    bs_mem_copy(an->mem, an->hsr_scratch + *io_len, an->hsr_scratch_cap - *io_len, src, len);
    *io_len += len;
    return 1;
}

static int an_hsr_emit_pkt_if_diff(p_vk_pass_sched_t *an, const uint8_t *base,
                                   const an_hsr_pkt_t *cur, const an_hsr_pkt_t *want, uint32_t *io_len) {
    if (want->size == 0u || (cur->off == want->off && cur->size == want->size)) return 1;
    return an_hsr_append(an, base + want->off, want->size, io_len);
}

static int an_hsr_emit_state_diff(p_vk_pass_sched_t *an, const uint8_t *base,
                                  const an_hsr_state_t *cur, const an_hsr_state_t *want, uint32_t *io_len) {
    if (!an_hsr_emit_pkt_if_diff(an, base, &cur->pipe, &want->pipe, io_len)) return 0;
    for (uint32_t i = 0u; i < 8u; i++) {
        if (!an_hsr_emit_pkt_if_diff(an, base, &cur->ds[i], &want->ds[i], io_len)) return 0;
        if (!an_hsr_emit_pkt_if_diff(an, base, &cur->vb[i], &want->vb[i], io_len)) return 0;
    }
    if (!an_hsr_emit_pkt_if_diff(an, base, &cur->ib,   &want->ib,   io_len)) return 0;
    if (!an_hsr_emit_pkt_if_diff(an, base, &cur->vp,   &want->vp,   io_len)) return 0;
    if (!an_hsr_emit_pkt_if_diff(an, base, &cur->sc,   &want->sc,   io_len)) return 0;
    if (!an_hsr_emit_pkt_if_diff(an, base, &cur->push, &want->push, io_len)) return 0;
    return 1;
}

static void an_hsr_fill_draw_desc(const vk_gpso_info_t *hg, int has_hg, int pass_has_depth,
                                  int pinned, uint8_t *io_epoch_dir, bs_anvil_hsr_draw_t *out) {
    bs_mem_zero(NULL, out, sizeof(*out));
    out->lane_override = BS_PSO_TBDR_LANE_SPECIAL;
    if (!has_hg || pinned) {
        out->flags = BS_ANVIL_HSR_DRAW_PINNED;
        *io_epoch_dir = 0u;
        return;
    }
    const uint64_t kDynBreak = VK_WIRE_DYN_DEPTH_TEST_ENABLE | VK_WIRE_DYN_DEPTH_WRITE_ENABLE |
                               VK_WIRE_DYN_DEPTH_COMPARE_OP | VK_WIRE_DYN_STENCIL_TEST_ENABLE |
                               VK_WIRE_DYN_STENCIL_OP | VK_WIRE_DYN_RASTER_DISCARD |
                               VK_WIRE_DYN_DEPTH_BIAS_ENABLE;
    if (hg->raster_discard || hg->is_tess || hg->is_mesh || (hg->dyn_state_mask & kDynBreak) != 0ull) {
        out->flags = BS_ANVIL_HSR_DRAW_PINNED;
        *io_epoch_dir = 0u;
        return;
    }
    out->lane_override = !hg->opaque_all_atts ? BS_PSO_TBDR_LANE_BLENDED
                       : hg->fs_has_discard   ? BS_PSO_TBDR_LANE_DISCARD
                                              : BS_PSO_TBDR_LANE_OPAQUE;
    uint32_t f = 0u;
    uint8_t dir = 0u;
    if (pass_has_depth && hg->depth_test && hg->depth_write) {
        if (hg->depth_op == 1u || hg->depth_op == 3u) dir = 1u;      /* LESS / LEQUAL */
        else if (hg->depth_op == 4u || hg->depth_op == 6u) dir = 2u; /* GREATER / GEQUAL */
    }
    if (dir != 0u) {
        if (*io_epoch_dir != 0u && *io_epoch_dir != dir) f |= BS_ANVIL_HSR_DRAW_PINNED;
        else { f |= BS_ANVIL_HSR_DRAW_DEPTH_ORDERED; *io_epoch_dir = dir; }
    } else {
        *io_epoch_dir = 0u;
    }
    if (hg->has_side_effects) f |= BS_ANVIL_HSR_DRAW_SIDE_EFFECT;
    if (hg->has_stencil)      f |= BS_ANVIL_HSR_DRAW_STENCIL_WR;
    if (hg->depth_bias_en)    f |= BS_ANVIL_HSR_DRAW_DEPTH_BIAS;
    if (out->lane_override != BS_PSO_TBDR_LANE_OPAQUE && out->lane_override != BS_PSO_TBDR_LANE_DISCARD) {
        *io_epoch_dir = 0u;
    }
    out->flags = f;
}

static int an_hsr_track_state_cmd(const p_vk_pass_sched_t *an, const vk_cmd_hdr_t *ch, uint32_t off,
                                  an_hsr_state_t *st, vk_gpso_info_t *hg, int *has_hg) {
    an_hsr_pkt_t p = { off, ch->size, 0u };
    if (ch->op == VK_CMD_NOP) return 1;
    if (ch->op == VK_CMD_BIND_PIPE && ch->size >= sizeof(vk_cmd_bind_pipe_t)) {
        const vk_cmd_bind_pipe_t *pc = (const vk_cmd_bind_pipe_t *)ch;
        if (pc->is_compute) return 0;
        st->pipe = p;
        *has_hg  = p_vk_gfx_pipes_get_gpso_info(an->deps.pso, pc->pso_slot, hg);
        return 1;
    }
    if (ch->op == VK_CMD_BIND_DS_HOST && ch->size >= sizeof(vk_cmd_bind_ds_host_t)) {
        const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
        if (((dh->flags >> 8) & 0xFu) != 0u || (dh->flags & (1u << 13)) != 0u || dh->set_idx >= 8u) return 0;
        st->ds[dh->set_idx] = p;
        return 1;
    }
    if (ch->op == VK_CMD_BIND_VB && ch->size >= sizeof(vk_cmd_bind_vb_t)) {
        const vk_cmd_bind_vb_t *vb = (const vk_cmd_bind_vb_t *)ch;
        if (vb->binding >= 8u) return 0;
        st->vb[vb->binding] = p;
        return 1;
    }
    if (ch->op == VK_CMD_BIND_IB)       { st->ib = p; return 1; }
    if (ch->op == VK_CMD_SET_VIEWPORT)  { st->vp = p; return 1; }
    if (ch->op == VK_CMD_SET_SCISSOR)   { st->sc = p; return 1; }
    if (ch->op == VK_CMD_PUSH_CONST && ch->size >= sizeof(vk_cmd_push_const_t)) {
        if (((const vk_cmd_push_const_t *)ch)->offset != 0u) return 0;
        st->push = p;
        return 1;
    }
    return 0;
}

static int an_hsr_rewrite_pass(p_vk_pass_sched_t *an, const uint8_t *base, uint32_t byte_len,
                               uint32_t pass_off, uint32_t *out_next_off,
                               uint32_t *io_copied, uint32_t *io_dst_len, uint32_t *io_hoisted) {
    const vk_cmd_hdr_t *bh = vk_cmd_stream_peek_at(base, pass_off, byte_len);
    if (!bh) return 0;
    vk_cmd_begin_pass_t bp_tmp;
    int pass_has_depth = (p_vk_renderpass_resolve_hdr(an->deps.rp, bh, &bp_tmp) && bp_tmp.depth_slot != 0u) ? 1 : 0;

    an_hsr_item_t items[VK_HSR_MAX_DRAWS];
    bs_anvil_hsr_draw_t hdraws[VK_HSR_MAX_DRAWS];
    uint32_t order[VK_HSR_MAX_DRAWS];
    an_hsr_state_t cur_st;
    vk_gpso_info_t cur_hg;
    bs_mem_zero(NULL, &cur_st, sizeof(cur_st));
    bs_mem_zero(NULL, &cur_hg, sizeof(cur_hg));
    int has_hg = 0, pin_next = 0;
    uint8_t epoch_dir = 0u;
    uint32_t n_draws = 0u, cur = pass_off + bh->size, setup_start = cur, end_off = cur;
    const vk_cmd_hdr_t *ch;
    while ((ch = vk_cmd_stream_peek_at(base, cur, byte_len)) != NULL) {
        if (ch->op == VK_CMD_END_PASS || ch->op == VK_CMD_END_RP_HOST) { end_off = cur + ch->size; break; }
        if (ch->op == VK_CMD_NEXT_SUBPASS_HOST || ch->op == VK_CMD_EXEC_SECONDARY) { end_off = cur; break; }
        if (ch->op == VK_CMD_DRAW || ch->op == VK_CMD_DRAW_INDEXED) {
            if (n_draws >= VK_HSR_MAX_DRAWS) { end_off = cur; break; }
            items[n_draws].setup_start = setup_start;
            items[n_draws].draw_off    = cur;
            items[n_draws].draw_size   = ch->size;
            items[n_draws].draw_end    = cur + ch->size;
            items[n_draws].state       = cur_st;
            an_hsr_fill_draw_desc(&cur_hg, has_hg, pass_has_depth, pin_next, &epoch_dir, &hdraws[n_draws]);
            n_draws++;
            pin_next    = 0;
            setup_start = cur + ch->size;
        } else if (!an_hsr_track_state_cmd(an, ch, cur, &cur_st, &cur_hg, &has_hg)) {
            pin_next  = 1;
            epoch_dir = 0u;
        }
        cur += ch->size;
        end_off = cur;
    }
    *out_next_off = end_off;
    if (n_draws < 2u || !an->deps.hsr_def || !an->deps.hsr_def->plan_hsr_order) return 0;

    bs_anvil_hsr_plan_t hplan;
    if (an->deps.hsr_def->plan_hsr_order(an->deps.rg, hdraws, n_draws, order, &hplan) != BS_ANVIL_OK ||
        !hplan.reordered) return 0;

    if (!an_hsr_append(an, base + *io_copied, (pass_off + bh->size) - *io_copied, io_dst_len)) return -1;
    uint32_t i = 0u;
    while (i < n_draws) {
        if (order[i] == i) {
            if (!an_hsr_append(an, base + items[i].setup_start,
                               items[i].draw_end - items[i].setup_start, io_dst_len)) return -1;
            i++;
            continue;
        }
        uint32_t e0 = i, max_idx = order[i];
        while (i < n_draws && (order[i] != i || i <= max_idx)) {
            if (order[i] > max_idx) max_idx = order[i];
            i++;
        }
        uint32_t e1 = i;
        an_hsr_state_t emitted;
        if (e0 > 0u) emitted = items[e0 - 1u].state;
        else bs_mem_zero(NULL, &emitted, sizeof(emitted));
        for (uint32_t k = e0; k < e1; k++) {
            uint32_t d = order[k];
            if (!an_hsr_emit_state_diff(an, base, &emitted, &items[d].state, io_dst_len)) return -1;
            if (!an_hsr_append(an, base + items[d].draw_off, items[d].draw_size, io_dst_len)) return -1;
            emitted = items[d].state;
        }
        if (!an_hsr_emit_state_diff(an, base, &emitted, &items[e1 - 1u].state, io_dst_len)) return -1;
    }
    uint32_t tail_start = items[n_draws - 1u].draw_end;
    if (end_off > tail_start && !an_hsr_append(an, base + tail_start, end_off - tail_start, io_dst_len)) return -1;
    *io_copied  = end_off;
    *io_hoisted += hplan.opaque_hoisted;
    return 1;
}

static const uint8_t *an_hsr_schedule(p_vk_pass_sched_t *an, const uint8_t *base,
                                      uint32_t byte_len, uint32_t *out_len) {
    if (!an || !base || byte_len < 64u || !out_len || !an->deps.hsr_def) return NULL;
    if (!p_vk_gfx_pipes_has_any_discard(an->deps.pso)) return NULL;
    uint32_t off = 0u, copied = 0u, dst_len = 0u, hoisted = 0u;
    int any = 0;
    const vk_cmd_hdr_t *h;
    while ((h = vk_cmd_stream_peek_at(base, off, byte_len)) != NULL) {
        if (h->op == VK_CMD_BEGIN_PASS || h->op == VK_CMD_BEGIN_RP_HOST || h->op == VK_CMD_BEGIN_RENDERING_HOST) {
            uint32_t next_off = off + h->size;
            int rc = an_hsr_rewrite_pass(an, base, byte_len, off, &next_off, &copied, &dst_len, &hoisted);
            if (rc < 0) return NULL;
            if (rc > 0) any = 1;
            off = next_off;
            continue;
        }
        off += h->size;
    }
    if (!any) return NULL;
    if (copied < byte_len && !an_hsr_append(an, base + copied, byte_len - copied, &dst_len)) return NULL;
    an->stats.hsr_reordered++;
    an->stats.hsr_opaque_hoisted += hoisted;
    bs_nibbler_add_counter(an->deps.nibbler, "subsys.vk", "hsr_reord", 1ull);
    if (hoisted > 0u) bs_nibbler_add_counter(an->deps.nibbler, "subsys.vk", "hsr_hoist", (uint64_t)hoisted);
    *out_len = dst_len;
    return an->hsr_scratch;
}

int p_vk_pass_sched_schedule_prefix(p_vk_pass_sched_t *an, const uint8_t *base,
                                    uint32_t dag_prefix, uint32_t byte_len,
                                    const uint8_t **out_base, uint32_t *out_len) {
    if (!an || !base || !out_base || !out_len) return 0;
    an->stats.dag_calls++;
    if (dag_prefix < 64u || dag_prefix > byte_len) {
        an->stats.dag_bail_short++;
        return 0;
    }
    uint32_t dag_len = 0u;
    const uint8_t *dag_buf = (dag_prefix >= 128u) ? an_dag_schedule(an, base, dag_prefix, &dag_len) : NULL;
    if (dag_buf && dag_len < dag_prefix) {
        an->stats.dag_bail_len_mismatch++;
        dag_buf = NULL;
    }
    const uint8_t *cur_buf = dag_buf ? dag_buf : base;
    uint32_t       cur_len = dag_buf ? dag_len : dag_prefix;
    uint32_t       hsr_len = 0u;
    const uint8_t *hsr_buf = an_hsr_schedule(an, cur_buf, cur_len, &hsr_len);
    if (!dag_buf && !hsr_buf) {
        an->stats.dag_bail_no_gain++;
        bs_nibbler_add_counter(an->deps.nibbler, "subsys.vk", "dag_nogain", 1ull);
        return 0;
    }
    if (dag_buf) {
        an->stats.dag_reordered++;
        bs_nibbler_add_counter(an->deps.nibbler, "subsys.vk", "dag_reord", 1ull);
    }
    const uint8_t *fin_buf = hsr_buf ? hsr_buf : dag_buf;
    uint32_t       fin_len = hsr_buf ? hsr_len : dag_len;
    if (dag_prefix < byte_len) {
        uint32_t tail = byte_len - dag_prefix;
        if (hsr_buf) {
            if (!an_hsr_append(an, base + dag_prefix, tail, &fin_len)) return 0;
            fin_buf = an->hsr_scratch;
        } else {
            if (!an_ensure_scratch(an, fin_len + tail)) return 0;
            bs_mem_copy(an->mem, an->dag_scratch + fin_len, an->dag_scratch_cap - fin_len, base + dag_prefix, tail);
            fin_len += tail;
            fin_buf  = an->dag_scratch;
        }
    }
    *out_base = fin_buf;
    *out_len  = fin_len;
    return 1;
}

void p_vk_pass_sched_get_stats(const p_vk_pass_sched_t *an, p_vk_pass_sched_stats_t *out) {
    if (!out) return;
    if (!an) { bs_mem_zero(NULL, out, sizeof(*out)); return; }
    *out = an->stats;
}
