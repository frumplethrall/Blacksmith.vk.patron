/*
 * Blacksmith/patrons/patron_vk/src/p_vk_postfx_takeover.c
 * Layer-2b deep module: Observe-Once Post-FX Pyramid / Motion-Blur pattern
 * matcher, CRC32 persistent disk cache, and "forge.polish.v1" + Anvil takeover executor.
 * Talks strictly to p_vk_kit_spirv compile-time filter tags, "forge.polish.v1", and Anvil [A1].
 */
#include "p_vk_postfx_takeover.h"

#include "bs_forge_runtime_contract.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_nibbler.h"
#include "bs_abi_polish_types.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_resource_contract.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"

#include <math.h>
#include <stdio.h>

#define VK_PFX_MAX_PATTERNS 64u
#define VK_PFX_MAX_SPANS    16u
#define VK_PFX_MAX_PASSES   128u
#define VK_PFX_CACHE_MAGIC  0x58465042u /* "BPFX" */
#define VK_PFX_CACHE_VER    2u

typedef struct vk_pfx_cache_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t count;
    uint32_t crc32;
} vk_pfx_cache_hdr_t;

typedef struct vk_pfx_pattern_entry {
    uint64_t down_spv_hash;
    uint64_t blur_spv_hash;
    uint32_t kind; /* enum bs_polish_pfx_takeover_kind (BLOOM_BLUR, REDUCE, MBLUR) */
    uint32_t mip_count;
    uint32_t tap_count;
    uint32_t reserved;
    float    weights[BS_POLISH_PFX_PYR_MAX_TAPS];
    float    offsets[BS_POLISH_PFX_PYR_MAX_TAPS];
} vk_pfx_pattern_entry_t;

typedef struct vk_pfx_takeover_span {
    uint32_t                      start_off;
    uint32_t                      end_off;
    uint32_t                      pass_count;
    uint32_t                      src_vtex;
    uint32_t                      encode_vtex;
    uint32_t                      dst_vtex;
    bs_polish_pfx_takeover_desc_t takeover;
} vk_pfx_takeover_span_t;

typedef struct vk_pfx_pass_rec {
    uint32_t start_off;
    uint32_t end_off;
    uint32_t c0_vtex;
    uint32_t c0_fmt;
    uint32_t w;
    uint32_t h;
    uint32_t vgpso;
    uint32_t draw_cnt;
    uint32_t tex0_vtex;
    uint32_t tex1_vtex;
    uint32_t tex2_vtex;
    float    ubo_scale;
    uint8_t  filter_kind;
    uint8_t  has_depth;
    uint8_t  extra_colors;
    uint8_t  has_blend;
} vk_pfx_pass_rec_t;

struct vk_postfx_takeover {
    const bs_forge_frame_contract_v1_t   *frame;
    const bs_forge_resource_service_v1_t *res_svc;
    const p_vk_kit_buffer_t              *mm;
    bs_nibbler_t                         *nibbler;
    bs_mem_t                             *host_mem;
    bs_anvil_t                          *rg;
    bs_anvil_stream_t                   *anvil_stream;
    const bs_forge_polish_service_v1_t  *polish;
    p_vk_images_t                        *tex;
    const p_vk_descriptors_t                 *desc;
    const p_vk_renderpass_t                   *rp;
    const p_vk_gfx_pipes_t                  *pso;
    const vk_cmd_liveness_t             *liveness;

    struct bs_core_cmd_enc            *(*get_enc)(void *cb_ctx);
    uint64_t                           (*get_frame_n)(void *cb_ctx);
    void                               (*quiesce)(void *cb_ctx, uint32_t flags);
    void                                *cb_ctx;

    uint32_t                             out_w;
    uint32_t                out_h;
    uint32_t                out_fmt;
    uint32_t                out_gen;
    int                     auto_pyramid;
    int                     strict_sync;
    char                    cache_path[512];

    vk_pfx_pattern_entry_t  patterns[VK_PFX_MAX_PATTERNS];
    uint32_t                pattern_cnt;
    vk_pfx_takeover_span_t  spans[VK_PFX_MAX_SPANS];
    uint32_t                span_cnt;
    uint32_t                span_cursor;

    uint64_t                    passes_elided;
    uint64_t                    cache_hits;
    uint64_t                    learned_cnt;
    vk_postfx_takeover_stats_t  stats;
};

/* ============================================================================
 * Persistent Observe-Once Disk Cache (CRC32 via Layer-0 bs_hash)
 * ============================================================================ */

static void pfx_cache_load(vk_postfx_takeover_t *pt) {
    if (!pt || !pt->cache_path[0]) return;
    bs_os_file_t *f = bs_os_file_open(pt->cache_path, BS_OS_FILE_READ);
    if (!f) return;
    vk_pfx_cache_hdr_t hdr;
    if (bs_os_file_read(f, &hdr, sizeof(hdr)) == sizeof(hdr) &&
        hdr.magic == VK_PFX_CACHE_MAGIC && hdr.version == VK_PFX_CACHE_VER &&
        hdr.count > 0u && hdr.count <= VK_PFX_MAX_PATTERNS) {
        vk_pfx_pattern_entry_t tmp[VK_PFX_MAX_PATTERNS];
        size_t need = (size_t)hdr.count * sizeof(vk_pfx_pattern_entry_t);
        if (bs_os_file_read(f, tmp, need) == need) {
            uint32_t got = bs_hash_crc32_bytes(BS_HASH_CRC32_SEED, tmp, need);
            if (got == hdr.crc32) {
                bs_mem_copy(pt->host_mem, pt->patterns, sizeof(pt->patterns), tmp, need);
                pt->pattern_cnt = hdr.count;
            }
        }
    }
    (void)bs_os_file_close(f);
}

static void pfx_cache_save(const vk_postfx_takeover_t *pt) {
    if (!pt || !pt->cache_path[0] || pt->pattern_cnt == 0u) return;
    size_t body_len = (size_t)pt->pattern_cnt * sizeof(vk_pfx_pattern_entry_t);
    size_t tot_len  = sizeof(vk_pfx_cache_hdr_t) + body_len;
    uint8_t *buf    = (uint8_t *)bs_mem_host_alloc(pt->host_mem, (uint64_t)tot_len, 16u);
    if (!buf) return;
    vk_pfx_cache_hdr_t hdr;
    hdr.magic   = VK_PFX_CACHE_MAGIC;
    hdr.version = VK_PFX_CACHE_VER;
    hdr.count   = pt->pattern_cnt;
    hdr.crc32   = bs_hash_crc32_bytes(BS_HASH_CRC32_SEED, pt->patterns, body_len);
    (void)bs_mem_copy(pt->host_mem, buf, tot_len, &hdr, sizeof(hdr));
    (void)bs_mem_copy(pt->host_mem, buf + sizeof(hdr), body_len, pt->patterns, body_len);
    (void)bs_os_write_file_atomic(pt->cache_path, buf, tot_len);
    bs_mem_host_free(pt->host_mem, buf);
}

/* ============================================================================
 * Small Helpers
 * ============================================================================ */

static int pfx_find_pattern(const vk_postfx_takeover_t *pt, uint64_t down_h, uint64_t blur_h,
                            uint32_t kind, uint32_t mip_count) {
    for (uint32_t i = 0u; i < pt->pattern_cnt; i++) {
        const vk_pfx_pattern_entry_t *e = &pt->patterns[i];
        if (e->kind == kind && e->mip_count == mip_count &&
            e->down_spv_hash == down_h && e->blur_spv_hash == blur_h) {
            return (int)i;
        }
    }
    return -1;
}

static uint32_t pfx_ds_find_tex(const vk_postfx_takeover_t *pt, const uint32_t ds_ids[8],
                                uint8_t set_i, uint8_t bind_i) {
    if (!pt || !pt->desc || set_i >= 8u) return 0u;
    uint32_t slot = 0u;
    return p_vk_descriptors_ds_find_tex(pt->desc, ds_ids[set_i], bind_i, &slot, NULL) ? slot : 0u;
}

static float pfx_read_ubo_scale(const vk_postfx_takeover_t *pt, const p_vk_kit_spirv_filter_meta_t *fm,
                                const uint32_t ds_ids[8], const uint32_t dyn_offs[16], uint32_t dyn_cnt) {
    if (!pt || !pt->mm || !pt->desc || !fm || !fm->has_ubo_scale || fm->scale_ubo_set >= 8u) {
        return 1.0f;
    }
    uint32_t ubo_vbuf = 0u;
    uint64_t ubo_base = 0ull;
    if (!p_vk_descriptors_resolve_ubo(pt->desc, ds_ids, 8u, fm->scale_ubo_set, fm->scale_ubo_bind,
                                 dyn_offs, dyn_cnt, &ubo_vbuf, &ubo_base)) {
        return 1.0f;
    }
    uint64_t uoff = ubo_base + (uint64_t)fm->scale_ubo_byte_off + (uint64_t)fm->scale_ubo_comp * 4ull;
    const void *fp = p_vk_kit_buffer_vbuf_cpu_ptr(pt->mm, ubo_vbuf, uoff, 4ull);
    if (!fp) return 1.0f;
    float val = 1.0f;
    bs_mem_copy(pt->host_mem, &val, sizeof(val), fp, 4u);
    if (!isfinite(val) || val < 0.0f || val > 64.0f) return 1.0f;
    return val;
}

static int pfx_dim_half(uint32_t prev_d, uint32_t cur_d) {
    uint32_t exp_d = (prev_d > 1u) ? (prev_d / 2u) : 1u;
    if (cur_d == exp_d) return 1;
    if (prev_d > 2u && (cur_d == exp_d + 1u || (exp_d > 1u && cur_d + 1u == exp_d))) return 1;
    return 0;
}

static int pfx_same_img(const vk_postfx_takeover_t *pt, uint32_t a, uint32_t b) {
    if (a == 0u || b == 0u) return 0;
    if (a == b) return 1;
    uint32_t ra = p_vk_images_root_image(pt->tex, a);
    uint32_t rb = p_vk_images_root_image(pt->tex, b);
    return (ra != 0u && ra == rb) ? 1 : 0;
}

static void pfx_resolve_tex(vk_postfx_takeover_t *pt, uint32_t slot,
                            uint32_t *out_slot, uint32_t *out_gen) {
    if (slot != 0u) (void)p_vk_images_demote_memoryless(pt->tex, slot);
    uint64_t fn = pt->get_frame_n ? pt->get_frame_n(pt->cb_ctx) : 0ull;
    p_vk_images_resolve_rg(pt->tex, pt->rg, slot, 1u, fn, out_slot, out_gen);
}

/* ============================================================================
 * Pass Collection & Pattern Matchers
 * ============================================================================ */

static uint32_t pfx_collect_passes(const vk_postfx_takeover_t *pt, const uint8_t *base,
                                   uint32_t byte_len, vk_pfx_pass_rec_t *recs, uint32_t max_recs,
                                   uint32_t *out_total_seen) {
    uint32_t rcnt = 0u;
    uint32_t total_seen = 0u;
    uint32_t cur_vgpso = 0u;
    uint32_t cur_ds[8] = { 0 };
    uint32_t cur_dyn_offs[16] = { 0 };
    uint32_t cur_dyn_cnt = 0u;
    int      in_rp = 0;
    vk_pfx_pass_rec_t cur;
    bs_mem_zero(pt->host_mem, &cur, sizeof(cur));

    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, base, 0u, byte_len);
    const vk_cmd_hdr_t *ch = NULL;
    uint32_t p = 0u;
    while ((ch = vk_cmd_iter_next(&it, &p)) != NULL) {
        switch (ch->op) {
            case VK_CMD_BIND_PIPE: {
                const vk_cmd_bind_pipe_t *bp = (const vk_cmd_bind_pipe_t *)ch;
                if (!bp->is_compute) cur_vgpso = bp->pso_slot;
                break;
            }
            case VK_CMD_BIND_DS_HOST: {
                const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
                uint32_t sid_tmp = 0u, sc = 0u, dc = 0u;
                const uint32_t *sids = NULL, *doffs = NULL;
                p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, &doffs, &dc);
                for (uint32_t si = 0u; si < sc; si++) {
                    uint32_t dst_set = dh->set_idx + si;
                    if (dst_set < 8u) cur_ds[dst_set] = sids[si];
                }
                if (dc > 16u) dc = 16u;
                cur_dyn_cnt = dc;
                for (uint32_t di = 0u; di < dc; di++) cur_dyn_offs[di] = doffs[di];
                break;
            }
            case VK_CMD_BEGIN_PASS:
            case VK_CMD_BEGIN_RP_HOST:
            case VK_CMD_BEGIN_RENDERING_HOST: {
                vk_cmd_begin_pass_t bp_tmp;
                const vk_cmd_begin_pass_t *bp = p_vk_renderpass_decode_begin_pass(pt->rp, ch, &bp_tmp);
                bs_mem_zero(pt->host_mem, &cur, sizeof(cur));
                cur.start_off = p;
                if (bp) {
                    cur.c0_vtex      = bp->color_slot;
                    cur.c0_fmt       = bp->color_fmt ? bp->color_fmt : 0u;
                    cur.w            = bp->width;
                    cur.h            = bp->height;
                    cur.has_depth    = (bp->depth_slot != 0u) ? 1u : 0u;
                    cur.extra_colors = (uint8_t)bp->extra_color_count;
                    vk_tex_info_t cti;
                    if (p_vk_images_get_info(pt->tex, cur.c0_vtex, &cti)) {
                        if (cur.w == 0u) cur.w = cti.width;
                        if (cur.h == 0u) cur.h = cti.height;
                        cur.c0_fmt = cti.pixel_format;
                    }
                }
                in_rp = 1;
                break;
            }
            case VK_CMD_DRAW:
            case VK_CMD_DRAW_INDEXED: {
                if (in_rp) {
                    cur.draw_cnt++;
                    vk_gpso_info_t hg;
                    if (cur.draw_cnt == 1u && p_vk_gfx_pipes_get_gpso_info(pt->pso, cur_vgpso, &hg)) {
                        cur.vgpso       = cur_vgpso;
                        cur.filter_kind = hg.pfx_filter.kind;
                        cur.has_blend   = hg.opaque_full ? 0u : 1u;
                        if (cur.filter_kind != P_VK_KIT_SPIRV_FILTER_NONE) {
                            cur.tex0_vtex = pfx_ds_find_tex(pt, cur_ds, hg.pfx_filter.tex0_set, hg.pfx_filter.tex0_bind);
                            if (hg.pfx_filter.has_accum_tex || cur.filter_kind == P_VK_KIT_SPIRV_FILTER_MBLUR_GATHER) {
                                cur.tex1_vtex = pfx_ds_find_tex(pt, cur_ds, hg.pfx_filter.tex1_set, hg.pfx_filter.tex1_bind);
                            }
                            if (cur.filter_kind == P_VK_KIT_SPIRV_FILTER_MBLUR_GATHER) {
                                cur.tex2_vtex = pfx_ds_find_tex(pt, cur_ds, hg.pfx_filter.tex2_set, hg.pfx_filter.tex2_bind);
                            }
                            cur.ubo_scale = pfx_read_ubo_scale(pt, &hg.pfx_filter, cur_ds, cur_dyn_offs, cur_dyn_cnt);
                        }
                    }
                }
                break;
            }
            case VK_CMD_END_PASS:
            case VK_CMD_END_RP_HOST: {
                if (in_rp) {
                    cur.end_off = p + ch->size;
                    total_seen++;
                    if (rcnt < max_recs) recs[rcnt++] = cur;
                    in_rp = 0;
                }
                break;
            }
            default:
                break;
        }
    }
    if (out_total_seen) *out_total_seen = total_seen;
    return rcnt;
}

/* Pattern C: Shot 125 Motion Blur 4-Pass Chain (TileMax-H -> TileMax-V -> NeighborMax -> Gather) */
static int pfx_try_match_mblur(vk_postfx_takeover_t *pt, const vk_pfx_pass_rec_t *recs,
                               uint32_t rcnt, uint32_t i, int bypassed) {
    if (i + 3u >= rcnt) return 0;
    const vk_pfx_pass_rec_t *r_th = &recs[i + 0u];
    const vk_pfx_pass_rec_t *r_tv = &recs[i + 1u];
    const vk_pfx_pass_rec_t *r_nm = &recs[i + 2u];
    const vk_pfx_pass_rec_t *r_ga = &recs[i + 3u];
    vk_tex_info_t t0i;
    if (r_th->draw_cnt != 1u || r_th->has_depth || r_th->extra_colors || r_th->has_blend ||
        r_th->filter_kind != P_VK_KIT_SPIRV_FILTER_MBLUR_TILEMAX ||
        r_th->c0_vtex == 0u || r_th->tex0_vtex == 0u ||
        !p_vk_images_get_info(pt->tex, r_th->tex0_vtex, &t0i)) {
        return 0;
    }
    uint32_t enc_w = t0i.width;
    uint32_t enc_h = t0i.height;
    int mb_ok = (r_tv->draw_cnt == 1u && !r_tv->has_depth && !r_tv->extra_colors && !r_tv->has_blend &&
                 r_tv->filter_kind == P_VK_KIT_SPIRV_FILTER_MBLUR_TILEMAX &&
                 pfx_same_img(pt, r_tv->tex0_vtex, r_th->c0_vtex) &&
                 r_tv->w == r_th->w && r_tv->h < r_th->h &&
                 r_tv->w >= 2u && r_tv->w <= 128u && r_tv->h >= 2u && r_tv->h <= 128u &&
                 r_nm->draw_cnt == 1u && !r_nm->has_depth && !r_nm->extra_colors && !r_nm->has_blend &&
                 r_nm->filter_kind == P_VK_KIT_SPIRV_FILTER_MBLUR_NEIGHBORMAX &&
                 pfx_same_img(pt, r_nm->tex0_vtex, r_tv->c0_vtex) &&
                 r_nm->w == r_tv->w && r_nm->h == r_tv->h &&
                 r_ga->draw_cnt == 1u && !r_ga->has_depth && !r_ga->extra_colors && !r_ga->has_blend &&
                 r_ga->filter_kind == P_VK_KIT_SPIRV_FILTER_MBLUR_GATHER &&
                 r_ga->w == enc_w && r_ga->h == enc_h &&
                 r_ga->c0_vtex != 0u && r_ga->tex0_vtex != 0u &&
                 pfx_same_img(pt, r_ga->tex1_vtex, r_th->tex0_vtex) &&
                 pfx_same_img(pt, r_ga->tex2_vtex, r_nm->c0_vtex));
    if (!mb_ok) return 0;

    uint32_t end_off = r_ga->end_off;
    if (!vk_cmd_liveness_vtex_dead_after(pt->liveness, r_th->c0_vtex, end_off) ||
        !vk_cmd_liveness_vtex_dead_after(pt->liveness, r_tv->c0_vtex, end_off) ||
        !vk_cmd_liveness_vtex_dead_after(pt->liveness, r_nm->c0_vtex, end_off)) {
        pt->stats.mblur_liveness_rej++;
        return 0;
    }

    vk_gpso_info_t ghg, thhg, nmhg;
    if (p_vk_gfx_pipes_get_gpso_info(pt->pso, r_ga->vgpso, &ghg) &&
        p_vk_gfx_pipes_get_gpso_info(pt->pso, r_th->vgpso, &thhg) &&
        p_vk_gfx_pipes_get_gpso_info(pt->pso, r_nm->vgpso, &nmhg)) {
        uint64_t tile_h = bs_hash_combine64(thhg.fs_spv_hash, nmhg.fs_spv_hash);
        uint64_t gath_h = ghg.fs_spv_hash;
        uint32_t pairs  = ghg.pfx_filter.tap_count;
        int pidx = pfx_find_pattern(pt, tile_h, gath_h, BS_POLISH_PFX_TAKEOVER_MBLUR, pairs);
        if (pidx < 0) {
            if (pt->pattern_cnt < VK_PFX_MAX_PATTERNS) {
                vk_pfx_pattern_entry_t *pe = &pt->patterns[pt->pattern_cnt++];
                bs_mem_zero(pt->host_mem, pe, sizeof(*pe));
                pe->down_spv_hash = tile_h;
                pe->blur_spv_hash = gath_h;
                pe->kind          = BS_POLISH_PFX_TAKEOVER_MBLUR;
                pe->mip_count     = pairs;
                pe->tap_count     = pairs;
                pe->weights[0]    = ghg.pfx_filter.weights[0]; /* half_bias */
                pe->weights[1]    = ghg.pfx_filter.weights[1]; /* speed_scale */
                pe->weights[2]    = ghg.pfx_filter.weights[2]; /* step_scale */
                pt->learned_cnt++;
                pt->stats.patterns_learned++;
                pfx_cache_save(pt);
            }
        } else if (!bypassed) {
            const vk_pfx_pattern_entry_t *pe = &pt->patterns[pidx];
            vk_pfx_takeover_span_t *sp = &pt->spans[pt->span_cnt++];
            bs_mem_zero(pt->host_mem, sp, sizeof(*sp));
            sp->start_off                    = r_th->start_off;
            sp->end_off                      = end_off;
            sp->pass_count                   = 4u;
            sp->src_vtex                     = r_ga->tex0_vtex;
            sp->encode_vtex                  = r_th->tex0_vtex;
            sp->dst_vtex                     = r_ga->c0_vtex;
            sp->takeover.kind                = BS_POLISH_PFX_TAKEOVER_MBLUR;
            sp->takeover.u.mblur.width       = enc_w;
            sp->takeover.u.mblur.height      = enc_h;
            sp->takeover.u.mblur.tile_cols   = r_tv->w;
            sp->takeover.u.mblur.tile_rows   = r_tv->h;
            sp->takeover.u.mblur.dst_mtl_fmt = r_ga->c0_fmt ? r_ga->c0_fmt : 70u;
            sp->takeover.u.mblur.pair_count  = pe->tap_count;
            sp->takeover.u.mblur.half_bias   = pe->weights[0];
            sp->takeover.u.mblur.speed_scale = pe->weights[1];
            sp->takeover.u.mblur.step_scale  = pe->weights[2];
            sp->takeover.u.mblur.uv_min_x    = 0.0f;
            sp->takeover.u.mblur.uv_min_y    = 0.0f;
            sp->takeover.u.mblur.uv_max_x    = 1.0f;
            sp->takeover.u.mblur.uv_max_y    = 1.0f;
            pt->cache_hits++;
            pt->stats.spans_matched++;
        }
    }
    return 1;
}

/* Pattern A: BLOOM_BLUR (d_cnt in 2..5 followed by 2*(d_cnt+1) SEPARABLE_BLUR H/V passes) */
static int pfx_try_match_bloom(vk_postfx_takeover_t *pt, const vk_pfx_pass_rec_t *recs,
                               uint32_t rcnt, uint32_t i, uint32_t d_cnt,
                               const uint32_t mip_vtex[], const uint32_t mip_w[],
                               const uint32_t mip_h[], uint32_t root_fmt,
                               uint64_t down_hash, int bypassed, uint32_t *out_consumed) {
    uint32_t mip_count = d_cnt + 1u;
    uint32_t blur_need = 2u * mip_count;
    if (d_cnt < 2u || mip_count > BS_POLISH_PFX_PYR_MAX_MIPS || i + d_cnt + blur_need > rcnt) {
        return 0;
    }

    uint32_t htmp_vtex[BS_POLISH_PFX_PYR_MAX_MIPS];
    uint8_t  seen_h[BS_POLISH_PFX_PYR_MAX_MIPS];
    uint8_t  seen_v[BS_POLISH_PFX_PYR_MAX_MIPS];
    float    scale_h[BS_POLISH_PFX_PYR_MAX_MIPS];
    float    scale_v[BS_POLISH_PFX_PYR_MAX_MIPS];
    bs_mem_zero(pt->host_mem, htmp_vtex, sizeof(htmp_vtex));
    bs_mem_zero(pt->host_mem, seen_h, sizeof(seen_h));
    bs_mem_zero(pt->host_mem, seen_v, sizeof(seen_v));
    for (uint32_t m = 0u; m < BS_POLISH_PFX_PYR_MAX_MIPS; m++) {
        scale_h[m] = 1.0f;
        scale_v[m] = 1.0f;
    }

    uint32_t blur_vgpso = 0u;
    vk_gpso_info_t blur_hg;
    bs_mem_zero(pt->host_mem, &blur_hg, sizeof(blur_hg));
    int blur_ok = 1;
    for (uint32_t b = 0u; b < blur_need; b++) {
        const vk_pfx_pass_rec_t *rb = &recs[i + d_cnt + b];
        if (rb->draw_cnt != 1u || rb->has_depth || rb->extra_colors || rb->has_blend ||
            rb->filter_kind != P_VK_KIT_SPIRV_FILTER_SEPARABLE_BLUR) {
            blur_ok = 0; break;
        }
        vk_gpso_info_t rbhg;
        if (!p_vk_gfx_pipes_get_gpso_info(pt->pso, rb->vgpso, &rbhg)) {
            blur_ok = 0; break;
        }
        if (blur_vgpso == 0u) {
            blur_vgpso = rb->vgpso;
            (void)bs_mem_copy(pt->host_mem, &blur_hg, sizeof(blur_hg), &rbhg, sizeof(rbhg));
        } else if (rbhg.fs_spv_hash != blur_hg.fs_spv_hash) {
            blur_ok = 0; break;
        }
        int assigned = 0;
        for (uint32_t m = 0u; m < mip_count; m++) {
            if (rb->w == mip_w[m] && rb->h == mip_h[m]) {
                if (!seen_h[m] && rb->tex0_vtex == mip_vtex[m] && rb->c0_vtex != mip_vtex[m]) {
                    seen_h[m]    = 1u;
                    htmp_vtex[m] = rb->c0_vtex;
                    scale_h[m]   = rb->ubo_scale;
                    assigned     = 1;
                    break;
                } else if (seen_h[m] && !seen_v[m] &&
                           rb->tex0_vtex == htmp_vtex[m] && rb->c0_vtex == mip_vtex[m]) {
                    if (m + 1u < mip_count && rb->tex1_vtex != mip_vtex[m + 1u]) {
                        blur_ok = 0; break;
                    }
                    seen_v[m]  = 1u;
                    scale_v[m] = rb->ubo_scale;
                    assigned   = 1;
                    break;
                }
            }
        }
        if (!assigned || !blur_ok) { blur_ok = 0; break; }
    }
    for (uint32_t m = 0u; blur_ok && m < mip_count; m++) {
        if (!seen_h[m] || !seen_v[m]) blur_ok = 0;
    }
    if (!blur_ok || blur_vgpso == 0u) return 0;

    uint32_t end_off = recs[i + d_cnt + blur_need - 1u].end_off;
    for (uint32_t m = 1u; m < mip_count; m++) {
        if (!vk_cmd_liveness_vtex_dead_after(pt->liveness, mip_vtex[m], end_off)) {
            pt->stats.bloom_liveness_rej++;
            return 0;
        }
    }
    for (uint32_t m = 0u; m < mip_count; m++) {
        if (!vk_cmd_liveness_vtex_dead_after(pt->liveness, htmp_vtex[m], end_off)) {
            pt->stats.bloom_liveness_rej++;
            return 0;
        }
    }

    uint64_t blur_hash = blur_hg.fs_spv_hash;
    int pidx = pfx_find_pattern(pt, down_hash, blur_hash, BS_POLISH_PFX_TAKEOVER_BLOOM_BLUR, mip_count);
    if (pidx < 0) {
        if (pt->pattern_cnt < VK_PFX_MAX_PATTERNS) {
            vk_pfx_pattern_entry_t *pe = &pt->patterns[pt->pattern_cnt++];
            bs_mem_zero(pt->host_mem, pe, sizeof(*pe));
            pe->down_spv_hash = down_hash;
            pe->blur_spv_hash = blur_hash;
            pe->kind          = BS_POLISH_PFX_TAKEOVER_BLOOM_BLUR;
            pe->mip_count     = mip_count;
            pe->tap_count     = blur_hg.pfx_filter.tap_count;
            bs_mem_copy(pt->host_mem, pe->weights, sizeof(pe->weights), blur_hg.pfx_filter.weights, sizeof(pe->weights));
            bs_mem_copy(pt->host_mem, pe->offsets, sizeof(pe->offsets), blur_hg.pfx_filter.offsets, sizeof(pe->offsets));
            pt->learned_cnt++;
            pt->stats.patterns_learned++;
            pfx_cache_save(pt);
        }
    } else if (!bypassed) {
        const vk_pfx_pattern_entry_t *pe = &pt->patterns[pidx];
        vk_pfx_takeover_span_t *sp = &pt->spans[pt->span_cnt++];
        bs_mem_zero(pt->host_mem, sp, sizeof(*sp));
        sp->start_off                 = recs[i].start_off;
        sp->end_off                   = end_off;
        sp->pass_count                = d_cnt + blur_need;
        sp->src_vtex                  = mip_vtex[0];
        sp->dst_vtex                  = mip_vtex[0];
        sp->takeover.kind             = BS_POLISH_PFX_TAKEOVER_BLOOM_BLUR;
        sp->takeover.u.pyr.src_width  = mip_w[0];
        sp->takeover.u.pyr.src_height = mip_h[0];
        sp->takeover.u.pyr.dst_width  = mip_w[0];
        sp->takeover.u.pyr.dst_height = mip_h[0];
        sp->takeover.u.pyr.mtl_fmt    = root_fmt;
        sp->takeover.u.pyr.mip_count  = pe->mip_count;
        sp->takeover.u.pyr.tap_count  = pe->tap_count;
        bs_mem_copy(pt->host_mem, sp->takeover.u.pyr.weights, sizeof(sp->takeover.u.pyr.weights), pe->weights, sizeof(pe->weights));
        bs_mem_copy(pt->host_mem, sp->takeover.u.pyr.offsets, sizeof(sp->takeover.u.pyr.offsets), pe->offsets, sizeof(pe->offsets));
        bs_mem_copy(pt->host_mem, sp->takeover.u.pyr.scale_h, sizeof(sp->takeover.u.pyr.scale_h), scale_h, sizeof(scale_h));
        bs_mem_copy(pt->host_mem, sp->takeover.u.pyr.scale_v, sizeof(sp->takeover.u.pyr.scale_v), scale_v, sizeof(scale_v));
        pt->cache_hits++;
        pt->stats.spans_matched++;
    }
    *out_consumed = d_cnt + blur_need;
    return 1;
}

/* Pattern B: Pure Halving Scalar/Box Reduction Pyramid (d_cnt >= 3, e.g. 128x128 -> 2x2) */
static int pfx_try_match_reduce(vk_postfx_takeover_t *pt, const vk_pfx_pass_rec_t *recs,
                                uint32_t i, uint32_t d_cnt,
                                const uint32_t mip_vtex[], const uint32_t mip_w[],
                                const uint32_t mip_h[], uint32_t root_fmt,
                                uint64_t down_hash, int bypassed) {
    if (d_cnt < 3u) return 0;
    uint32_t end_off  = recs[i + d_cnt - 1u].end_off;
    uint32_t dst_vtex = mip_vtex[d_cnt];
    uint32_t dst_w    = mip_w[d_cnt];
    uint32_t dst_h    = mip_h[d_cnt];
    if (dst_w == 0u || dst_h == 0u || dst_w > 16u || dst_h > 16u) return 0;
    for (uint32_t m = 1u; m < d_cnt; m++) {
        if (!vk_cmd_liveness_vtex_dead_after(pt->liveness, mip_vtex[m], end_off)) {
            pt->stats.reduce_liveness_rej++;
            return 0;
        }
    }

    int pidx = pfx_find_pattern(pt, down_hash, 0ull, BS_POLISH_PFX_TAKEOVER_REDUCE, d_cnt);
    if (pidx < 0) {
        if (pt->pattern_cnt < VK_PFX_MAX_PATTERNS) {
            vk_pfx_pattern_entry_t *pe = &pt->patterns[pt->pattern_cnt++];
            bs_mem_zero(pt->host_mem, pe, sizeof(*pe));
            pe->down_spv_hash = down_hash;
            pe->blur_spv_hash = 0ull;
            pe->kind          = BS_POLISH_PFX_TAKEOVER_REDUCE;
            pe->mip_count     = d_cnt;
            pt->learned_cnt++;
            pt->stats.patterns_learned++;
            pfx_cache_save(pt);
        }
    } else if (!bypassed) {
        vk_pfx_takeover_span_t *sp = &pt->spans[pt->span_cnt++];
        bs_mem_zero(pt->host_mem, sp, sizeof(*sp));
        sp->start_off                 = recs[i].start_off;
        sp->end_off                   = end_off;
        sp->pass_count                = d_cnt;
        sp->src_vtex                  = mip_vtex[0];
        sp->dst_vtex                  = dst_vtex;
        sp->takeover.kind             = BS_POLISH_PFX_TAKEOVER_REDUCE;
        sp->takeover.u.pyr.src_width  = mip_w[0];
        sp->takeover.u.pyr.src_height = mip_h[0];
        sp->takeover.u.pyr.dst_width  = dst_w;
        sp->takeover.u.pyr.dst_height = dst_h;
        sp->takeover.u.pyr.mtl_fmt    = root_fmt;
        sp->takeover.u.pyr.mip_count  = d_cnt;
        pt->cache_hits++;
        pt->stats.spans_matched++;
    }
    return 1;
}

static int pfx_exec_span(vk_postfx_takeover_t *pt, const vk_pfx_takeover_span_t *sp) {
    if (!pt || !sp || !pt->tex || !pt->rg) return BS_FORGE_ERR_INVALID;
    struct bs_core_cmd_enc *enc = pt->get_enc ? pt->get_enc(pt->cb_ctx) : NULL;
    if (!enc) return BS_FORGE_ERR_INVALID;
    struct bs_core_cmd_enc *ce = enc;
    if (!ce) return BS_FORGE_ERR_INVALID;
    if (pt->quiesce) {
        pt->quiesce(pt->cb_ctx, VK_PASS_QUIESCE_ALL);
    } else if (pt->frame->stream_has_pending_clears(pt->anvil_stream)) {
        pt->frame->stream_flush_clears(pt->anvil_stream, ce);
    }

    bs_anvil_polish_takeover_ids_t tids;
    bs_mem_zero(pt->host_mem, &tids, sizeof(tids));
    if (sp->takeover.kind == BS_POLISH_PFX_TAKEOVER_MBLUR) {
        uint32_t col_ps = 0u, col_pg = 0u, enc_ps = 0u, enc_pg = 0u, dst_ps = 0u, dst_pg = 0u;
        pfx_resolve_tex(pt, sp->src_vtex,    &col_ps, &col_pg);
        pfx_resolve_tex(pt, sp->encode_vtex, &enc_ps, &enc_pg);
        pfx_resolve_tex(pt, sp->dst_vtex,    &dst_ps, &dst_pg);
        if (col_ps == 0u || enc_ps == 0u || dst_ps == 0u) return BS_FORGE_ERR_INVALID;
        tids.src_id    = p_vk_images_resolve_id(pt->tex, col_ps, col_pg ? col_pg : 1u);
        tids.encode_id = p_vk_images_resolve_id(pt->tex, enc_ps, enc_pg ? enc_pg : 1u);
        tids.dst_id    = p_vk_images_resolve_id(pt->tex, dst_ps, dst_pg ? dst_pg : 1u);
        pt->frame->emit_stage_barrier(pt->rg, ce,
                                    BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
    } else {
        uint32_t src_ps = 0u, src_pg = 0u, dst_ps = 0u, dst_pg = 0u;
        pfx_resolve_tex(pt, sp->src_vtex, &src_ps, &src_pg);
        pfx_resolve_tex(pt, sp->dst_vtex, &dst_ps, &dst_pg);
        if (src_ps == 0u || dst_ps == 0u) return BS_FORGE_ERR_INVALID;
        tids.src_id = p_vk_images_resolve_id(pt->tex, src_ps, src_pg ? src_pg : 1u);
        tids.dst_id = p_vk_images_resolve_id(pt->tex, dst_ps, dst_pg ? dst_pg : 1u);
    }

    int rc = (pt->frame->emit_polish_takeover(pt->rg, ce, &tids, &sp->takeover) == BS_ANVIL_OK)
                 ? BS_FORGE_OK : BS_FORGE_ERR_INVALID;
    if (rc == BS_FORGE_OK) {
        pt->frame->emit_stage_barrier(pt->rg, ce,
                                    BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_DISPATCH_BIT,
                                    BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
        pt->passes_elided += (uint64_t)sp->pass_count;
    }
    return rc;
}

/* ============================================================================
 * Public API
 * ============================================================================ */

vk_postfx_takeover_t *vk_postfx_takeover_create(const vk_postfx_takeover_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *host_mem = NULL;
    vk_postfx_takeover_t *pt = (vk_postfx_takeover_t *)bs_mem_host_calloc(host_mem, 1u, sizeof(*pt));
    if (!pt) return NULL;
    pt->frame          = deps->frame;
    pt->res_svc        = deps->res_svc;
    pt->mm             = deps->mm;
    pt->host_mem       = host_mem;
    pt->rg             = deps->rg;
    pt->anvil_stream   = deps->anvil_stream;
    pt->polish         = deps->polish;
    pt->nibbler        = deps->nibbler;
    pt->tex            = deps->tex;
    pt->desc           = deps->desc;
    pt->rp             = deps->rp;
    pt->pso            = deps->pso;
    pt->liveness       = deps->liveness;
    pt->get_enc        = deps->get_enc;
    pt->get_frame_n    = deps->get_frame_n;
    pt->quiesce        = deps->quiesce;
    pt->cb_ctx         = deps->cb_ctx;
    pt->auto_pyramid   = deps->auto_pyramid;
    pt->strict_sync    = deps->strict_sync;
    if (deps->cache_path && deps->cache_path[0]) {
        snprintf(pt->cache_path, sizeof(pt->cache_path), "%s", deps->cache_path);
        pfx_cache_load(pt);
    }
    return pt;
}

void vk_postfx_takeover_destroy(vk_postfx_takeover_t *pt) {
    if (!pt) return;
    bs_mem_t *host_mem = pt->host_mem;
    if (pt->out_gen != 0u && pt->tex) {
        p_vk_images_destroy_ext_tex_id(pt->tex, VK_INT_POSTFX_OUT_TEX, pt->out_gen, 0ull);
        pt->out_gen = 0u;
    }
    if (pt->learned_cnt > 0ull || pt->cache_hits > 0ull || pt->passes_elided > 0ull) {
        bs_nibbler_fault(pt->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "pfx_takeover_summary",
                         __func__, pt->pattern_cnt, (uint32_t)pt->cache_hits,
                         BS_NIB_FMT_U32, "elided", (uint32_t)pt->passes_elided);
    }
    bs_mem_host_free(host_mem, pt);
}

void vk_postfx_takeover_get_stats(const vk_postfx_takeover_t *pt, vk_postfx_takeover_stats_t *out) {
    if (!out) return;
    if (!pt) { bs_mem_zero(NULL, out, sizeof(*out)); return; }
    *out = pt->stats;
}

void vk_postfx_takeover_reset_spans(vk_postfx_takeover_t *pt) {
    if (!pt) return;
    pt->span_cnt    = 0u;
    pt->span_cursor = 0u;
}

void vk_postfx_takeover_scan(vk_postfx_takeover_t *pt, const uint8_t *base, uint32_t byte_len) {
    if (!pt) return;
    pt->span_cnt    = 0u;
    pt->span_cursor = 0u;
    pt->stats.scans_total++;
    if (!pt->auto_pyramid || pt->strict_sync) {
        pt->stats.bail_disabled++;
        return;
    }
    if (!vk_cmd_liveness_is_active(pt->liveness)) {
        pt->stats.bail_no_liveness++;
        return;
    }
    if (!pt->pso || !base || byte_len < 128u) {
        return;
    }
    if (!pt->polish || !pt->polish->vt || !pt->polish->vt->pfx_get_stats || !pt->rg) {
        pt->stats.bail_no_service++;
        return;
    }
    uint64_t t0 = bs_nibbler_station_begin(pt->nibbler);

    bs_polish_pfx_stats_t pst;
    bs_mem_zero(pt->host_mem, &pst, sizeof(pst));
    pt->polish->vt->pfx_get_stats(pt->polish->polish, &pst);
    int bypassed = (pst.user_bypassed != 0u);

    vk_pfx_pass_rec_t recs[VK_PFX_MAX_PASSES];
    uint32_t total_seen = 0u;
    uint32_t rcnt = pfx_collect_passes(pt, base, byte_len, recs, VK_PFX_MAX_PASSES, &total_seen);
    if (total_seen > pt->stats.max_passes_seen) pt->stats.max_passes_seen = total_seen;
    if (total_seen > VK_PFX_MAX_PASSES) pt->stats.passes_truncated++;

    uint32_t i = 0u;
    while (i < rcnt && pt->span_cnt < VK_PFX_MAX_SPANS) {
        if (pfx_try_match_mblur(pt, recs, rcnt, i, bypassed)) {
            i += 4u;
            continue;
        }

        const vk_pfx_pass_rec_t *r0 = &recs[i];
        int is_down_cand = (r0->draw_cnt == 1u && !r0->has_depth && !r0->extra_colors && !r0->has_blend &&
                            r0->c0_vtex != 0u && r0->tex0_vtex != 0u && r0->c0_vtex != r0->tex0_vtex &&
                            (r0->filter_kind == P_VK_KIT_SPIRV_FILTER_DOWNSAMPLE_BOX ||
                             r0->filter_kind == P_VK_KIT_SPIRV_FILTER_REDUCE_SCALAR));
        vk_tex_info_t rti;
        if (!is_down_cand || !p_vk_images_get_info(pt->tex, r0->tex0_vtex, &rti) ||
            !pfx_dim_half(rti.width, r0->w) || !pfx_dim_half(rti.height, r0->h)) {
            i++;
            continue;
        }

        uint32_t mip_vtex[BS_POLISH_PFX_PYR_MAX_MIPS + 2u];
        uint32_t mip_w[BS_POLISH_PFX_PYR_MAX_MIPS + 2u];
        uint32_t mip_h[BS_POLISH_PFX_PYR_MAX_MIPS + 2u];
        mip_vtex[0] = r0->tex0_vtex;
        mip_w[0]    = rti.width;
        mip_h[0]    = rti.height;

        uint32_t d_cnt = 0u;
        vk_gpso_info_t r0_hg;
        uint64_t down_hash = p_vk_gfx_pipes_get_gpso_info(pt->pso, r0->vgpso, &r0_hg) ? r0_hg.fs_spv_hash : 0ull;
        while (i + d_cnt < rcnt && d_cnt < 7u) {
            const vk_pfx_pass_rec_t *rk = &recs[i + d_cnt];
            if (rk->draw_cnt != 1u || rk->has_depth || rk->extra_colors || rk->has_blend ||
                (rk->filter_kind != P_VK_KIT_SPIRV_FILTER_DOWNSAMPLE_BOX &&
                 rk->filter_kind != P_VK_KIT_SPIRV_FILTER_REDUCE_SCALAR)) {
                break;
            }
            if (rk->tex0_vtex != mip_vtex[d_cnt]) break;
            if (!pfx_dim_half(mip_w[d_cnt], rk->w) || !pfx_dim_half(mip_h[d_cnt], rk->h)) break;
            mip_vtex[d_cnt + 1u] = rk->c0_vtex;
            mip_w[d_cnt + 1u]    = rk->w;
            mip_h[d_cnt + 1u]    = rk->h;
            d_cnt++;
        }

        uint32_t consumed = 0u;
        if (pfx_try_match_bloom(pt, recs, rcnt, i, d_cnt, mip_vtex, mip_w, mip_h,
                                rti.pixel_format, down_hash, bypassed, &consumed)) {
            i += consumed;
            continue;
        }
        if (pfx_try_match_reduce(pt, recs, i, d_cnt, mip_vtex, mip_w, mip_h,
                                 rti.pixel_format, down_hash, bypassed)) {
            i += d_cnt;
            continue;
        }
        i++;
    }
    if (i < rcnt && pt->span_cnt >= VK_PFX_MAX_SPANS) {
        pt->stats.spans_capped++;
    }
    bs_nibbler_station_end(pt->nibbler, "subsys.vk", "vk_takeover_scan", 2000u, t0, byte_len, pt->span_cnt, __func__);
}

uint32_t vk_postfx_takeover_first_span_start(const vk_postfx_takeover_t *pt, uint32_t fallback_off) {
    if (!pt || pt->span_cnt == 0u) return fallback_off;
    return pt->spans[0].start_off;
}

void vk_postfx_takeover_shift_spans(vk_postfx_takeover_t *pt, uint32_t from_off, uint32_t delta) {
    if (!pt || delta == 0u) return;
    for (uint32_t i = 0u; i < pt->span_cnt; i++) {
        if (pt->spans[i].start_off >= from_off) {
            pt->spans[i].start_off += delta;
            pt->spans[i].end_off   += delta;
        }
    }
}

int vk_postfx_takeover_try_exec_at(vk_postfx_takeover_t *pt, uint32_t off, uint32_t *out_end_off) {
    if (!pt || pt->span_cursor >= pt->span_cnt || off != pt->spans[pt->span_cursor].start_off) {
        return 0;
    }
    const vk_pfx_takeover_span_t *sp = &pt->spans[pt->span_cursor++];
    if (pfx_exec_span(pt, sp) == BS_FORGE_OK) {
        pt->stats.exec_ok++;
        if (out_end_off) *out_end_off = sp->end_off;
        return 1;
    }
    pt->stats.exec_fail++;
    return 0;
}

void vk_postfx_takeover_pre_present(vk_postfx_takeover_t *pt,
                                    uint32_t width, uint32_t height,
                                    uint32_t swap_mtl_fmt, uint32_t swap_color_space,
                                    uint64_t frame_n,
                                    uint32_t *io_pres_slot, uint32_t *io_pres_gen) {
    if (!pt || !pt->tex || !pt->rg || !pt->polish || !pt->polish->vt ||
        !pt->polish->vt->pfx_get_stats || !io_pres_slot || !io_pres_gen ||
        *io_pres_slot == 0u || width == 0u || height == 0u) {
        return;
    }
    bs_polish_pfx_stats_t pst;
    bs_mem_zero(pt->host_mem, &pst, sizeof(pst));
    pt->polish->vt->pfx_get_stats(pt->polish->polish, &pst);
    int is_hdr10_pq = (swap_color_space == 1000104008u);
    int is_scrgb    = (swap_color_space == 1000104002u || swap_mtl_fmt == 115u);
    if (!is_hdr10_pq && !(pst.active_stages > 0u && !pst.user_bypassed)) return;

    uint32_t src_fmt = swap_mtl_fmt ? swap_mtl_fmt : BS_CORE_FMT_BGRA8_UNORM;
    uint32_t dst_fmt = (is_hdr10_pq || is_scrgb || pst.wants_edr) ? 115u : src_fmt;
    if (dst_fmt == 81u) dst_fmt = 80u;
    else if (dst_fmt == 71u) dst_fmt = 70u;

    if (pt->out_w != width || pt->out_h != height || pt->out_fmt != dst_fmt || pt->out_gen == 0u) {
        bs_core_texture_desc_t ptd;
        bs_mem_zero(pt->host_mem, &ptd, sizeof(ptd));
        ptd.slot         = VK_INT_POSTFX_OUT_TEX;
        ptd.gen          = pt->out_gen + 1u;
        ptd.width        = width;
        ptd.height       = height;
        ptd.pixel_format = dst_fmt;
        ptd.mip_levels   = 1u;
        ptd.sample_count = 1u;
        ptd.usage_flags  = 1u | 2u | 4u;
        if (pt->res_svc && pt->res_svc->vt && pt->res_svc->vt->create_tex) {
            bs_tex_id out_tid = pt->res_svc->vt->create_tex(pt->res_svc->res, &ptd);
            if (BS_TEX_ID_IS_VALID(out_tid)) {
                p_vk_images_set_ext_tex_id(pt->tex, VK_INT_POSTFX_OUT_TEX, ptd.gen, out_tid, frame_n + 2ull);
                pt->out_w   = width;
                pt->out_h   = height;
                pt->out_fmt = dst_fmt;
                pt->out_gen = ptd.gen;
            }
        }
    }
    if (pt->out_gen == 0u) return;
    struct bs_core_cmd_enc *enc = pt->get_enc ? pt->get_enc(pt->cb_ctx) : NULL;
    struct bs_core_cmd_enc *ce = enc;
    if (!ce) return;

    bs_anvil_polish_pfx_ids_t pids;
    bs_mem_zero(pt->host_mem, &pids, sizeof(pids));
    pids.src_color_id = p_vk_images_resolve_id(
        pt->tex, *io_pres_slot, (*io_pres_gen) ? (*io_pres_gen) : 1u);
    pids.dst_color_id = p_vk_images_resolve_id(pt->tex, VK_INT_POSTFX_OUT_TEX, pt->out_gen);

    bs_polish_pfx_frame_desc_t pfd;
    bs_mem_zero(pt->host_mem, &pfd, sizeof(pfd));
    pfd.width              = width;
    pfd.height             = height;
    pfd.src_mtl_fmt        = src_fmt;
    pfd.dst_mtl_fmt        = dst_fmt;
    int src_hw_srgb = (src_fmt == 81u || src_fmt == 71u);
    pfd.input_color_space  = is_hdr10_pq ? BS_POLISH_PFX_SPACE_HDR10_PQ
                           : ((is_scrgb || src_hw_srgb) ? BS_POLISH_PFX_SPACE_LINEAR_DISPLAY
                                                        : BS_POLISH_PFX_SPACE_SRGB_PERCEPTUAL);
    pfd.output_color_space = (dst_fmt == 115u) ? BS_POLISH_PFX_SPACE_LINEAR_DISPLAY
                                               : BS_POLISH_PFX_SPACE_SRGB_PERCEPTUAL;
    pfd.frame_index        = (uint32_t)frame_n;
    if (pt->frame->emit_polish_postfx(pt->rg, ce, BS_POLISH_PFX_PHASE_COMBINED, &pids, &pfd) == BS_ANVIL_OK) {
        *io_pres_slot = VK_INT_POSTFX_OUT_TEX;
        *io_pres_gen  = pt->out_gen;
    }
}
