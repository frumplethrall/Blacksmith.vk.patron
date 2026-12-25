/*
 * Blacksmith/patrons/patron_vk/src/p_vk_renderpass.c
 * Layer-1b opaque deep module owning Vulkan RenderPass, Framebuffer, DynamicRendering
 * attachment resolution, subrect clear conversion, stencil-view redirection, and active RP state.
 */
#include "p_vk_renderpass.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_abi_maps.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"
#include "bs_forge_frame_contract.h"
#include "bs_bellows_mem_ops.h"

#include <stddef.h>

typedef struct vk_host_rp {
    uint8_t                  valid;
    uint32_t                 att_count;
    vk_wire_rp_att_t        *atts;
    uint32_t                 sub_count;
    vk_wire_rp_sub_t        *subs;
    uint32_t                 dep_count;
    vk_wire_rp_dep_t        *deps;
    bs_anvil_deferred_plan_t def_plan;
} vk_host_rp_t;

typedef struct vk_host_fb {
    uint8_t           valid;
    uint32_t          width;
    uint32_t          height;
    uint32_t          layers;
    uint32_t          att_count;
    vk_wire_fb_att_t *atts;
} vk_host_fb_t;

struct p_vk_renderpass {
    p_vk_renderpass_deps_t     deps;
    vk_host_rp_t        *host_rps;
    vk_id_pool_t        *rp_pool;
    vk_host_fb_t        *host_fbs;
    vk_id_pool_t        *fb_pool;
    uint32_t             active_rp_id;
    uint32_t             active_fb_id;
    uint32_t             active_rp_subpass;
    uint32_t             active_rp_x;
    uint32_t             active_rp_y;
    uint32_t             active_rp_w;
    uint32_t             active_rp_h;
    vk_wire_clear_val_t *active_rp_clears;
    uint32_t             active_rp_clear_cnt;
    uint32_t             active_rp_clear_cap;
    vk_wire_fb_att_t    *active_rp_ov_atts;
    uint32_t             active_rp_ov_cnt;
    uint32_t             active_rp_ov_cap;
    uint8_t              active_rp_fused;
    uint32_t             active_rp_fused_in_vtex[BS_CORE_MAX_COLOR_ATTS];
    uint32_t             active_rp_fused_in_cnt;
};

static inline void rp_get_swap_info(const p_vk_renderpass_t *m, uint32_t *w, uint32_t *h, uint32_t *fmt) {
    uint32_t sw = 800u, sh = 600u, sf = BS_CORE_FMT_BGRA8_UNORM;
    if (m && m->deps.get_swap_info) {
        m->deps.get_swap_info(m->deps.cb_ctx, &sw, &sh, &sf);
    }
    if (w) *w = sw;
    if (h) *h = sh;
    if (fmt) *fmt = sf;
}

p_vk_renderpass_t *p_vk_renderpass_create(const p_vk_renderpass_deps_t *deps) {
    if (!deps) return NULL;
    p_vk_renderpass_t *m = (p_vk_renderpass_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*m));
    if (!m) return NULL;
    m->deps = *deps;
    m->host_rps = (vk_host_rp_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_RP, sizeof(vk_host_rp_t));
    m->host_fbs = (vk_host_fb_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_FB, sizeof(vk_host_fb_t));
    vk_id_pool_cfg_t rpcfg = { 1u, VK_MAX_HOST_RP, VK_MAX_HOST_RP, 0u, 0u };
    vk_id_pool_cfg_t fbcfg = { 1u, VK_MAX_HOST_FB, VK_MAX_HOST_FB, 0u, 0u };
    m->rp_pool = vk_id_pool_create(&rpcfg);
    m->fb_pool = vk_id_pool_create(&fbcfg);
    if (!m->host_rps || !m->host_fbs || !m->rp_pool || !m->fb_pool) {
        p_vk_renderpass_destroy(m);
        return NULL;
    }
    return m;
}

void p_vk_renderpass_destroy(p_vk_renderpass_t *m) {
    if (!m) return;
    if (m->host_rps) {
        for (uint32_t i = 0u; i < VK_MAX_HOST_RP; i++) {
            bs_mem_host_free(NULL, m->host_rps[i].atts);
            bs_mem_host_free(NULL, m->host_rps[i].subs);
            bs_mem_host_free(NULL, m->host_rps[i].deps);
        }
        bs_mem_host_free(NULL, m->host_rps);
    }
    if (m->host_fbs) {
        for (uint32_t i = 0u; i < VK_MAX_HOST_FB; i++) {
            bs_mem_host_free(NULL, m->host_fbs[i].atts);
        }
        bs_mem_host_free(NULL, m->host_fbs);
    }
    vk_id_pool_destroy(m->rp_pool);
    vk_id_pool_destroy(m->fb_pool);
    bs_mem_host_free(NULL, m->active_rp_clears);
    bs_mem_host_free(NULL, m->active_rp_ov_atts);
    bs_mem_host_free(NULL, m);
}

void vk_rp_encode_clear_color_mtl(uint32_t mf, const uint32_t raw[4], float out_rgba[4]) {
    (void)mf;
    /* Preserve bit-exact raw 32-bit lanes; bs_core_enc_pass decodes UINT/SINT losslessly via double. */
    bs_mem_copy(NULL, out_rgba, 16u, raw, 16u);
}

static uint32_t rp_map_vk_resolve_mode(uint32_t vk_mode) {
    if (vk_mode == 0u) return BS_CORE_DS_RESOLVE_NONE;
    if (vk_mode == 4u) return BS_CORE_DS_RESOLVE_MIN; /* VK_RESOLVE_MODE_MIN_BIT */
    if (vk_mode == 8u) return BS_CORE_DS_RESOLVE_MAX; /* VK_RESOLVE_MODE_MAX_BIT */
    return BS_CORE_DS_RESOLVE_SAMPLE0;                /* VK_RESOLVE_MODE_SAMPLE_ZERO_BIT */
}

static void rp_redirect_stencil_view(const p_vk_renderpass_t *m,
                                     uint32_t *tex_slot, uint32_t *tex_gen,
                                     uint16_t *base_mip, uint16_t *base_layer) {
    vk_tex_info_t ti, pti;
    if (p_vk_images_get_info(m->deps.tex, *tex_slot, &ti) &&
        ti.is_view && ti.pixel_format == 261u /* MTLPixelFormatX32_Stencil8 */ &&
        p_vk_images_get_info(m->deps.tex, ti.parent_vtex, &pti)) {
        /* Apple Metal X32_Stencil8 texture views are shader-read-only; render passes must attach the parent DS texture. */
        *tex_slot = ti.parent_vtex;
        *tex_gen  = 0u;
        if (base_mip && *base_mip == 0u)     *base_mip   = ti.view_base_mip;
        if (base_layer && *base_layer == 0u) *base_layer = ti.view_base_layer;
    }
}

uint32_t p_vk_renderpass_alloc_rp_id(p_vk_renderpass_t *m) {
    if (!m || !m->host_rps || !m->rp_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(m->rp_pool, NULL, NULL);
    if (id > 0u && id < VK_MAX_HOST_RP) {
        bs_mem_zero(NULL, &m->host_rps[id], sizeof(m->host_rps[id]));
        m->host_rps[id].valid = 1u;
    }
    return id;
}

uint32_t p_vk_renderpass_alloc_fb_id(p_vk_renderpass_t *m) {
    if (!m || !m->host_fbs || !m->fb_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(m->fb_pool, NULL, NULL);
    if (id > 0u && id < VK_MAX_HOST_FB) {
        bs_mem_zero(NULL, &m->host_fbs[id], sizeof(m->host_fbs[id]));
        m->host_fbs[id].valid = 1u;
    }
    return id;
}

static void rp_plan_deferred_fusion(const p_vk_renderpass_t *m, vk_host_rp_t *rp) {
    if (!m || !rp || !m->deps.rg || !m->deps.hsr_def || !m->deps.hsr_def->plan_deferred_fusion ||
        !rp->atts || !rp->subs || rp->att_count == 0u || rp->att_count > 32u ||
        rp->sub_count < 2u || rp->sub_count > BS_ANVIL_DEF_MAX_SUBPASSES) {
        return;
    }
    bs_anvil_rp_att_desc_t an_atts[32];
    bs_anvil_subpass_desc_t an_subs[BS_ANVIL_DEF_MAX_SUBPASSES];
    bs_mem_zero(NULL, an_atts, sizeof(an_atts));
    bs_mem_zero(NULL, an_subs, sizeof(an_subs));
    for (uint32_t ai = 0u; ai < rp->att_count; ai++) {
        an_atts[ai].mtl_fmt      = (uint16_t)rp->atts[ai].mtl_fmt;
        an_atts[ai].sample_count = (uint8_t)(rp->atts[ai].samples ? rp->atts[ai].samples : 1u);
        an_atts[ai].load_op      = (uint8_t)rp->atts[ai].load_op;
        an_atts[ai].store_op     = (uint8_t)rp->atts[ai].store_op;
        an_atts[ai].ext_use      = (rp->atts[ai].store_op == BS_CORE_STORE_STORE) ? 1u : 0u;
    }
    for (uint32_t si = 0u; si < rp->sub_count; si++) {
        const vk_wire_rp_sub_t *s = &rp->subs[si];
        if (s->depth_resolve_att >= 0) return;
        bs_anvil_subpass_desc_t *d = &an_subs[si];
        d->color_count = (uint8_t)((s->color_count <= BS_ABI_MAX_COLOR_ATTS) ? s->color_count : BS_ABI_MAX_COLOR_ATTS);
        d->input_count = (uint8_t)((s->input_count <= BS_ABI_MAX_COLOR_ATTS) ? s->input_count : BS_ABI_MAX_COLOR_ATTS);
        d->flags       = (s->view_mask != 0u) ? BS_ANVIL_DEF_SUB_MULTIVIEW : 0u;
        d->depth_att   = (s->depth_att >= 0 && (uint32_t)s->depth_att < rp->att_count) ? (int8_t)s->depth_att : -1;
        for (uint32_t k = 0u; k < BS_ABI_MAX_COLOR_ATTS; k++) {
            int32_t ca = (k < d->color_count) ? s->color_atts[k] : -1;
            int32_t ia = (k < d->input_count) ? s->input_atts[k] : -1;
            d->color_atts[k] = (ca >= 0 && (uint32_t)ca < rp->att_count) ? (int8_t)ca : -1;
            d->input_atts[k] = (ia >= 0 && (uint32_t)ia < rp->att_count) ? (int8_t)ia : -1;
            if (k < d->color_count && (s->resolve_atts[k] >= 0 || (k == 0u && s->resolve_att >= 0))) {
                d->resolve_mask |= (uint8_t)(1u << k);
            }
        }
    }
    (void)m->deps.hsr_def->plan_deferred_fusion(m->deps.rg, an_atts, rp->att_count, an_subs, rp->sub_count, &rp->def_plan);
}

void p_vk_renderpass_handle_ctrl(p_vk_renderpass_t *m, const vk_rp_ctrl_pkt_t *p,
                           const uint8_t *raw, uint32_t raw_len) {
    if (!m || !p || !m->host_rps || !m->host_fbs) return;
    switch (p->op) {
        case VK_RP_CTRL_CREATE_RP: {
            if (p->id0 == 0u || p->id0 >= VK_MAX_HOST_RP) break;
            (void)vk_id_pool_claim(m->rp_pool, p->id0);
            vk_host_rp_t *rp = &m->host_rps[p->id0];
            bs_mem_host_free(NULL, rp->atts);
            bs_mem_host_free(NULL, rp->subs);
            bs_mem_host_free(NULL, rp->deps);
            bs_mem_zero(NULL, rp, sizeof(*rp));
            rp->valid = 1u;
            size_t att_bytes = (size_t)p->aux0 * sizeof(vk_wire_rp_att_t);
            size_t sub_bytes = (size_t)p->aux1 * sizeof(vk_wire_rp_sub_t);
            size_t dep_bytes = (size_t)p->aux2 * sizeof(vk_wire_rp_dep_t);
            if (raw && p->total_bytes > 0u && att_bytes + sub_bytes + dep_bytes <= raw_len) {
                if (p->aux0 > 0u) {
                    rp->atts = (vk_wire_rp_att_t *)bs_mem_host_alloc(NULL, att_bytes, 16u);
                    if (rp->atts) {
                        bs_mem_copy(NULL, rp->atts, att_bytes, raw, att_bytes);
                        rp->att_count = p->aux0;
                        for (uint32_t ai = 0u; ai < rp->att_count; ai++) {
                            if (rp->atts[ai].mtl_fmt) rp->atts[ai].mtl_fmt = vk_map_vk_fmt_to_mtl(rp->atts[ai].mtl_fmt);
                            rp->atts[ai].load_op          = vk_map_load_op_to_core(rp->atts[ai].load_op);
                            rp->atts[ai].store_op         = vk_map_store_op_to_core(rp->atts[ai].store_op);
                            rp->atts[ai].stencil_load_op  = vk_map_load_op_to_core(rp->atts[ai].stencil_load_op);
                            rp->atts[ai].stencil_store_op = vk_map_store_op_to_core(rp->atts[ai].stencil_store_op);
                        }
                    }
                }
                if (p->aux1 > 0u) {
                    rp->subs = (vk_wire_rp_sub_t *)bs_mem_host_alloc(NULL, sub_bytes, 16u);
                    if (rp->subs) {
                        bs_mem_copy(NULL, rp->subs, sub_bytes, raw + att_bytes, sub_bytes);
                        rp->sub_count = p->aux1;
                    }
                }
                if (p->aux2 > 0u) {
                    rp->deps = (vk_wire_rp_dep_t *)bs_mem_host_alloc(NULL, dep_bytes, 16u);
                    if (rp->deps) {
                        bs_mem_copy(NULL, rp->deps, dep_bytes, raw + att_bytes + sub_bytes, dep_bytes);
                        rp->dep_count = p->aux2;
                    }
                }
                rp_plan_deferred_fusion(m, rp);
            }
            break;
        }
        case VK_RP_CTRL_DESTROY_RP: {
            if (p->id0 > 0u && p->id0 < VK_MAX_HOST_RP) {
                vk_host_rp_t *rp = &m->host_rps[p->id0];
                int was_valid = rp->valid ? 1 : 0;
                bs_mem_host_free(NULL, rp->atts);
                bs_mem_host_free(NULL, rp->subs);
                bs_mem_host_free(NULL, rp->deps);
                bs_mem_zero(NULL, rp, sizeof(*rp));
                if (was_valid) vk_id_pool_free(m->rp_pool, p->id0);
            }
            break;
        }
        case VK_RP_CTRL_CREATE_FB: {
            if (p->id0 == 0u || p->id0 >= VK_MAX_HOST_FB) break;
            (void)vk_id_pool_claim(m->fb_pool, p->id0);
            vk_host_fb_t *fb = &m->host_fbs[p->id0];
            bs_mem_host_free(NULL, fb->atts);
            bs_mem_zero(NULL, fb, sizeof(*fb));
            fb->valid  = 1u;
            fb->width  = p->aux2;
            fb->height = p->aux3;
            fb->layers = (p->aux1 > 0u) ? p->aux1 : 1u;
            size_t att_bytes = (size_t)p->aux0 * sizeof(vk_wire_fb_att_t);
            if (raw && p->total_bytes > 0u && p->aux0 > 0u && att_bytes <= raw_len) {
                uint32_t sw = 0u, sh = 0u, sfmt = 0u;
                rp_get_swap_info(m, &sw, &sh, &sfmt);
                fb->atts = (vk_wire_fb_att_t *)bs_mem_host_alloc(NULL, att_bytes, 16u);
                if (fb->atts) {
                    bs_mem_copy(NULL, fb->atts, att_bytes, raw, att_bytes);
                    fb->att_count = p->aux0;
                    for (uint32_t ai = 0u; ai < fb->att_count; ai++) {
                        if (fb->atts[ai].mtl_fmt) fb->atts[ai].mtl_fmt = vk_map_vk_fmt_to_mtl(fb->atts[ai].mtl_fmt);
                        uint32_t vid = fb->atts[ai].tex_slot;
                        vk_tex_info_t ti;
                        if (p_vk_images_get_info(m->deps.tex, vid, &ti)) {
                            if (ti.is_swapchain) fb->atts[ai].flags |= 1u;
                            fb->atts[ai].width        = (uint16_t)(ti.width  > 65535u ? 65535u : ti.width);
                            fb->atts[ai].height       = (uint16_t)(ti.height > 65535u ? 65535u : ti.height);
                            fb->atts[ai].sample_count = (uint16_t)ti.sample_count;
                            if (!fb->atts[ai].mtl_fmt) fb->atts[ai].mtl_fmt = ti.pixel_format;
                        } else if (p_vk_images_is_swapchain(m->deps.tex, vid)) {
                            fb->atts[ai].flags |= 1u;
                            fb->atts[ai].width        = (uint16_t)(sw > 65535u ? 65535u : sw);
                            fb->atts[ai].height       = (uint16_t)(sh > 65535u ? 65535u : sh);
                            fb->atts[ai].sample_count = 1u;
                            if (!fb->atts[ai].mtl_fmt) fb->atts[ai].mtl_fmt = sfmt;
                        }
                        rp_redirect_stencil_view(m, &fb->atts[ai].tex_slot, &fb->atts[ai].tex_gen,
                                                 &fb->atts[ai].base_mip, &fb->atts[ai].base_layer);
                    }
                }
            }
            break;
        }
        case VK_RP_CTRL_DESTROY_FB: {
            if (p->id0 > 0u && p->id0 < VK_MAX_HOST_FB) {
                vk_host_fb_t *fb = &m->host_fbs[p->id0];
                int was_valid = fb->valid ? 1 : 0;
                bs_mem_host_free(NULL, fb->atts);
                bs_mem_zero(NULL, fb, sizeof(*fb));
                if (was_valid) vk_id_pool_free(m->fb_pool, p->id0);
            }
            break;
        }
        default:
            break;
    }
}

int p_vk_renderpass_get_subpass_color_formats(const p_vk_renderpass_t *m, uint32_t rp_id, uint32_t subpass,
                                        uint32_t *out_c0_fmt,
                                        uint32_t out_extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1],
                                        uint32_t *out_extra_cnt) {
    if (!m || !m->host_rps || rp_id == 0u || rp_id >= VK_MAX_HOST_RP || !m->host_rps[rp_id].valid) {
        return 0;
    }
    const vk_host_rp_t *hrp = &m->host_rps[rp_id];
    if (subpass >= hrp->sub_count || !hrp->subs) return 1;
    if (!hrp->atts || hrp->att_count == 0u) {
        if (out_c0_fmt)    *out_c0_fmt    = 0xFFFFFFFFu;
        if (out_extra_cnt) *out_extra_cnt = 0u;
        return 1;
    }
    const vk_wire_rp_sub_t *sub = &hrp->subs[subpass];
    int32_t ca = (sub->color_count > 0u) ? sub->color_atts[0] : -1;
    if (ca >= 0 && (uint32_t)ca < hrp->att_count) {
        uint32_t mf = hrp->atts[ca].mtl_fmt;
        if (out_c0_fmt) *out_c0_fmt = mf ? mf : BS_CORE_FMT_BGRA8_UNORM;
    } else {
        if (out_c0_fmt) *out_c0_fmt = 0xFFFFFFFFu;
    }
    uint32_t ec = 0u;
    if (sub->color_count > 1u) {
        ec = sub->color_count - 1u;
        if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
        for (uint32_t ei = 0u; ei < ec; ei++) {
            int32_t eca = sub->color_atts[ei + 1u];
            if (out_extra_fmts) {
                out_extra_fmts[ei] = (eca >= 0 && (uint32_t)eca < hrp->att_count)
                                       ? hrp->atts[eca].mtl_fmt : 0u;
            }
        }
    }
    if (out_extra_cnt) *out_extra_cnt = ec;
    return 1;
}

int p_vk_renderpass_get_subpass_fusion(const p_vk_renderpass_t *m, uint32_t rp_id, uint32_t subpass,
                                       uint32_t *out_c0_fmt,
                                       uint32_t out_extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1],
                                       uint32_t *out_extra_cnt,
                                       int8_t out_color_out_slot[BS_CORE_MAX_COLOR_ATTS],
                                       int8_t out_color_in_slot[BS_CORE_MAX_COLOR_ATTS]) {
    if (!m || !m->host_rps || rp_id == 0u || rp_id >= VK_MAX_HOST_RP || !m->host_rps[rp_id].valid) return 0;
    const vk_host_rp_t *hrp = &m->host_rps[rp_id];
    const bs_anvil_deferred_plan_t *dp = &hrp->def_plan;
    if (!dp->fused || dp->union_color_cnt == 0u || subpass > dp->group_end_subpass ||
        subpass >= BS_ANVIL_DEF_MAX_SUBPASSES || !hrp->atts) {
        return 0;
    }
    int8_t a0 = dp->union_atts[0];
    if (out_c0_fmt) {
        uint32_t mf = (a0 >= 0 && (uint32_t)a0 < hrp->att_count) ? hrp->atts[a0].mtl_fmt : 0u;
        *out_c0_fmt = mf ? mf : BS_CORE_FMT_BGRA8_UNORM;
    }
    uint32_t ec = (dp->union_color_cnt > 1u) ? (uint32_t)(dp->union_color_cnt - 1u) : 0u;
    if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
    for (uint32_t ei = 0u; ei < ec; ei++) {
        int8_t ae = dp->union_atts[ei + 1u];
        if (out_extra_fmts) {
            out_extra_fmts[ei] = (ae >= 0 && (uint32_t)ae < hrp->att_count) ? hrp->atts[ae].mtl_fmt : 0u;
        }
    }
    if (out_extra_cnt) *out_extra_cnt = ec;
    if (out_color_out_slot) {
        bs_mem_copy(NULL, out_color_out_slot, BS_CORE_MAX_COLOR_ATTS, dp->out_slot[subpass], BS_ABI_MAX_COLOR_ATTS);
    }
    if (out_color_in_slot) {
        bs_mem_copy(NULL, out_color_in_slot, BS_CORE_MAX_COLOR_ATTS, dp->in_slot[subpass], BS_ABI_MAX_COLOR_ATTS);
    }
    return 1;
}

int p_vk_renderpass_try_fused_next_subpass(p_vk_renderpass_t *m) {
    if (!m || !m->active_rp_fused || !m->host_rps ||
        m->active_rp_id == 0u || m->active_rp_id >= VK_MAX_HOST_RP) {
        return 0;
    }
    const vk_host_rp_t *rp = &m->host_rps[m->active_rp_id];
    if (!rp->valid || !rp->def_plan.fused) return 0;
    if (m->active_rp_subpass < rp->def_plan.group_end_subpass) {
        m->active_rp_subpass++;
        return 1;
    }
    m->active_rp_fused        = 0u;
    m->active_rp_fused_in_cnt = 0u;
    return 0;
}

int p_vk_renderpass_is_active_fused(const p_vk_renderpass_t *m) {
    return (m && m->active_rp_fused) ? 1 : 0;
}

uint32_t p_vk_renderpass_active_fused_span(const p_vk_renderpass_t *m) {
    if (!m || !m->active_rp_fused || !m->host_rps ||
        m->active_rp_id == 0u || m->active_rp_id >= VK_MAX_HOST_RP) {
        return 0u;
    }
    const vk_host_rp_t *rp = &m->host_rps[m->active_rp_id];
    return (rp->valid && rp->def_plan.fused) ? (uint32_t)rp->def_plan.group_end_subpass : 0u;
}

uint32_t p_vk_renderpass_get_active_fused_inputs(const p_vk_renderpass_t *m,
                                                 uint32_t out_vtex[BS_CORE_MAX_COLOR_ATTS]) {
    if (!m || !m->active_rp_fused || m->active_rp_fused_in_cnt == 0u) return 0u;
    uint32_t n = (m->active_rp_fused_in_cnt <= BS_CORE_MAX_COLOR_ATTS)
                     ? m->active_rp_fused_in_cnt : BS_CORE_MAX_COLOR_ATTS;
    if (out_vtex) bs_mem_copy(NULL, out_vtex, n * sizeof(uint32_t), m->active_rp_fused_in_vtex, n * sizeof(uint32_t));
    return n;
}

uint32_t p_vk_renderpass_get_subpass_view_mask(const p_vk_renderpass_t *m, uint32_t rp_id, uint32_t subpass) {
    if (!m || !m->host_rps || rp_id == 0u || rp_id >= VK_MAX_HOST_RP || !m->host_rps[rp_id].valid) return 0u;
    const vk_host_rp_t *hrp = &m->host_rps[rp_id];
    return (hrp->subs && subpass < hrp->sub_count) ? hrp->subs[subpass].view_mask : 0u;
}

uint32_t p_vk_renderpass_peek_cmd_view_mask(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch) {
    if (!m || !ch) return 0u;
    if (ch->op == VK_CMD_BEGIN_RP_HOST && ch->size >= (uint32_t)sizeof(vk_cmd_begin_rp_host_t)) {
        return p_vk_renderpass_get_subpass_view_mask(m, ((const vk_cmd_begin_rp_host_t *)ch)->rp_id, 0u);
    }
    if (ch->op == VK_CMD_NEXT_SUBPASS_HOST) {
        return p_vk_renderpass_get_subpass_view_mask(m, m->active_rp_id, m->active_rp_subpass + 1u);
    }
    if (ch->op == VK_CMD_BEGIN_RENDERING_HOST && ch->size >= (uint32_t)sizeof(vk_cmd_begin_rendering_host_t)) {
        return ((const vk_cmd_begin_rendering_host_t *)ch)->view_mask;
    }
    return 0u;
}

static int rp_sub_uses_att(const vk_wire_rp_sub_t *sub, int32_t att) {
    if (sub->depth_att == att || sub->resolve_att == att || sub->depth_resolve_att == att) return 1;
    for (uint32_t k = 0u; k < sub->color_count && k < BS_CORE_MAX_COLOR_ATTS; k++) {
        if (sub->color_atts[k] == att || sub->resolve_atts[k] == att) return 1;
    }
    for (uint32_t k = 0u; k < sub->input_count && k < BS_CORE_MAX_COLOR_ATTS; k++) {
        if (sub->input_atts[k] == att) return 1;
    }
    return 0;
}

static int rp_att_used_in_range(const vk_host_rp_t *rp, uint32_t lo, uint32_t hi, int32_t att, uint32_t view_bit) {
    if (!rp || !rp->subs || att < 0) return 0;
    for (uint32_t i = lo; i < hi && i < rp->sub_count; i++) {
        if (view_bit != 0u && (rp->subs[i].view_mask & view_bit) == 0u) continue;
        if (rp_sub_uses_att(&rp->subs[i], att)) return 1;
    }
    return 0;
}

static void rp_init_clear_pkt(vk_cmd_clear_att_t *ca, uint32_t aspect_mask, uint32_t color_att,
                              uint32_t layer_cnt, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    ca->h.op             = VK_CMD_CLEAR_ATT;
    ca->h.size           = (uint16_t)((sizeof(*ca) + 7u) & ~7u);
    ca->aspect_mask      = aspect_mask;
    ca->color_attachment = color_att;
    ca->base_layer       = 0u;
    ca->layer_count      = layer_cnt ? layer_cnt : 1u;
    ca->rect_x           = (int32_t)x;
    ca->rect_y           = (int32_t)y;
    ca->rect_w           = w;
    ca->rect_h           = h;
}

static void rp_convert_subrect_clear(vk_cmd_begin_pass_t *c,
                                     int has_color, int has_depth, int has_stencil,
                                     const uint32_t *const raw_clears[BS_CORE_MAX_COLOR_ATTS],
                                     uint32_t stencil_clear_val,
                                     uint32_t area_x, uint32_t area_y,
                                     uint32_t area_w, uint32_t area_h,
                                     int *out_is_subrect,
                                     uint32_t *out_sub_clr_mask,
                                     vk_cmd_clear_att_t *out_sub_clrs,
                                     uint32_t *out_sub_clr_cnt) {
    int is_subrect = (area_w > 0u && area_h > 0u &&
                      (area_x > 0u || area_y > 0u ||
                       area_w < c->width || area_h < c->height));
    if (out_is_subrect)   *out_is_subrect   = is_subrect;
    if (out_sub_clr_mask) *out_sub_clr_mask = 0u;
    if (out_sub_clr_cnt)  *out_sub_clr_cnt  = 0u;
    if (!is_subrect) return;

    uint32_t sub_clr_mask = 0u, clr_cnt = 0u;
    uint32_t lcnt = c->layer_count ? c->layer_count : 1u;
    vk_cmd_clear_att_t ca0;
    bs_mem_zero(NULL, &ca0, sizeof(ca0));
    uint32_t ca0_mask = 0u;
    if (c->color_load == BS_CORE_LOAD_CLEAR && has_color) {
        c->color_load  = BS_CORE_LOAD_LOAD;
        c->clear_color = 0u;
        ca0_mask      |= 1u;
        const void *src0 = (raw_clears && raw_clears[0]) ? (const void *)raw_clears[0] : (const void *)c->rgba;
        bs_mem_copy(NULL, ca0.rgba, sizeof(ca0.rgba), src0, 16u);
    } else if (c->color_load == BS_CORE_LOAD_DONT_CARE) {
        c->color_load  = BS_CORE_LOAD_LOAD;
    }
    if (c->depth_load == BS_CORE_LOAD_CLEAR && has_depth) {
        c->depth_load  = BS_CORE_LOAD_LOAD;
        c->clear_depth = 0u;
        ca0_mask      |= 2u;
        ca0.depth      = c->depth;
    } else if (c->depth_load == BS_CORE_LOAD_DONT_CARE) {
        c->depth_load  = BS_CORE_LOAD_LOAD;
    }
    if (c->stencil_pack & 0x100u) {
        uint32_t sload = (c->stencil_pack >> 4) & 3u;
        if (sload == BS_CORE_LOAD_CLEAR && has_stencil) {
            c->stencil_pack = (c->stencil_pack & ~(3u << 4)) | ((BS_CORE_LOAD_LOAD & 3u) << 4);
            ca0_mask       |= 4u;
            ca0.stencil     = stencil_clear_val;
        } else if (sload == BS_CORE_LOAD_DONT_CARE) {
            c->stencil_pack = (c->stencil_pack & ~(3u << 4)) | ((BS_CORE_LOAD_LOAD & 3u) << 4);
        }
    }
    if (ca0_mask != 0u) {
        sub_clr_mask |= ca0_mask;
        if (out_sub_clrs) {
            rp_init_clear_pkt(&ca0, ca0_mask, 0u, lcnt, area_x, area_y, area_w, area_h);
            out_sub_clrs[clr_cnt++] = ca0;
        }
    }
    for (uint32_t ei = 0u; ei < c->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (c->extra_colors[ei].tex_slot != 0u && c->extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR) {
            c->extra_colors[ei].load_action = BS_CORE_LOAD_LOAD;
            sub_clr_mask |= (1u << (8u + ei));
            if (out_sub_clrs && clr_cnt < BS_CORE_MAX_COLOR_ATTS) {
                vk_cmd_clear_att_t eca;
                bs_mem_zero(NULL, &eca, sizeof(eca));
                rp_init_clear_pkt(&eca, 1u, ei + 1u, lcnt, area_x, area_y, area_w, area_h);
                const void *esrc = (raw_clears && raw_clears[ei + 1u])
                    ? (const void *)raw_clears[ei + 1u] : (const void *)c->extra_colors[ei].clear_rgba;
                bs_mem_copy(NULL, eca.rgba, sizeof(eca.rgba), esrc, 16u);
                out_sub_clrs[clr_cnt++] = eca;
            }
        } else if (c->extra_colors[ei].tex_slot != 0u && c->extra_colors[ei].load_action == BS_CORE_LOAD_DONT_CARE) {
            c->extra_colors[ei].load_action = BS_CORE_LOAD_LOAD;
        }
    }
    if (out_sub_clr_mask) *out_sub_clr_mask = sub_clr_mask;
    if (out_sub_clr_cnt)  *out_sub_clr_cnt  = clr_cnt;
}

static uint32_t rp_encode_resolve_mip_slice(const p_vk_renderpass_t *m, uint32_t slot,
                                            uint16_t base_mip, uint16_t base_layer,
                                            uint32_t view_offset) {
    uint32_t ra_lay = (uint32_t)base_layer + view_offset;
    vk_tex_info_t rti;
    if (p_vk_images_get_info(m->deps.tex, slot, &rti) && rti.is_view && rti.is_3d) {
        ra_lay += rti.view_base_layer;
    }
    return 0x80000000u | ((uint32_t)base_mip & 0xFu) | ((ra_lay & 0xFFFu) << 4);
}

static void rp_fill_color_resolve(const p_vk_renderpass_t *m, const vk_wire_fb_att_t *rfa,
                                  uint32_t view_offset, vk_cmd_begin_pass_t *c) {
    c->resolve_slot      = rfa->tex_slot;
    c->resolve_gen       = rfa->tex_gen;
    c->resolve_mip_slice = rp_encode_resolve_mip_slice(m, rfa->tex_slot, rfa->base_mip,
                                                       rfa->base_layer, view_offset);
}

static void rp_fill_extra_resolve(const p_vk_renderpass_t *m, uint32_t rslot, uint32_t rgen,
                                  uint16_t base_mip, uint16_t base_layer, uint32_t view_offset,
                                  bs_core_extra_color_att_t *ea) {
    ea->resolve_tex_slot  = rslot;
    ea->resolve_tex_gen   = rgen;
    ea->resolve_mip_slice = rp_encode_resolve_mip_slice(m, rslot, base_mip, base_layer, view_offset);
}

static void rp_fill_sub_extra_colors(const p_vk_renderpass_t *m, const vk_host_rp_t *rp,
                                     const vk_wire_rp_sub_t *sub, const vk_wire_fb_att_t *fatts,
                                     uint32_t fatt_cnt, int is_ov,
                                     const vk_wire_clear_val_t *clears, uint32_t clear_cnt,
                                     uint32_t sub_idx, uint32_t view_offset, uint32_t vbit,
                                     vk_cmd_begin_pass_t *c,
                                     const uint32_t *raw_clears[BS_CORE_MAX_COLOR_ATTS]) {
    if (sub->color_count <= 1u) return;
    uint32_t ec = sub->color_count - 1u;
    if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
    c->extra_color_count = ec;
    for (uint32_t ei = 0u; ei < ec; ei++) {
        int32_t eca = sub->color_atts[ei + 1u];
        if (eca < 0 || (uint32_t)eca >= fatt_cnt || (uint32_t)eca >= rp->att_count ||
            (fatts[eca].tex_slot == 0u && !(fatts[eca].flags & 1u))) continue;
        const vk_wire_fb_att_t *efa = &fatts[eca];
        int prior_e = (sub_idx > 0u) && rp_att_used_in_range(rp, 0u, sub_idx, eca, vbit);
        int next_e  = (sub_idx + 1u < rp->sub_count) && rp_att_used_in_range(rp, sub_idx + 1u, rp->sub_count, eca, 0u);
        uint32_t e_lay = efa->base_layer + view_offset;
        uint32_t esc = efa->sample_count ? (uint32_t)efa->sample_count : rp->atts[eca].samples;
        vk_tex_info_t eti;
        if (p_vk_images_get_info(m->deps.tex, efa->tex_slot, &eti)) {
            esc = eti.sample_count;
            if (eti.is_view && eti.is_3d) e_lay += eti.view_base_layer;
        }
        c->extra_colors[ei].tex_slot     = efa->tex_slot;
        c->extra_colors[ei].tex_gen      = efa->tex_gen;
        c->extra_colors[ei].load_action  = prior_e ? BS_CORE_LOAD_LOAD : (uint32_t)rp->atts[eca].load_op;
        c->extra_colors[ei].store_action = 0x10u | (next_e ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[eca].store_op);
        c->extra_colors[ei].level        = efa->base_mip;
        c->extra_colors[ei].slice        = (uint16_t)e_lay;
        int32_t era = sub->resolve_atts[ei + 1u];
        if (era >= 0 && (uint32_t)era < fatt_cnt &&
            (fatts[era].tex_slot != 0u || (fatts[era].flags & 1u))) {
            rp_fill_extra_resolve(m, fatts[era].tex_slot, fatts[era].tex_gen,
                                  fatts[era].base_mip, fatts[era].base_layer,
                                  view_offset, &c->extra_colors[ei]);
        }
        if (c->sample_count == 0u || esc > c->sample_count) c->sample_count = esc;
        if ((uint32_t)eca < clear_cnt && clears) {
            if (raw_clears) raw_clears[ei + 1u] = clears[eca].u;
            uint32_t efa_mf = efa->mtl_fmt ? (is_ov ? vk_map_vk_fmt_to_mtl(efa->mtl_fmt) : efa->mtl_fmt) : 0u;
            vk_rp_encode_clear_color_mtl(efa_mf ? efa_mf : rp->atts[eca].mtl_fmt, clears[eca].u, c->extra_colors[ei].clear_rgba);
        }
    }
}

static void rp_fill_sub_ds(const p_vk_renderpass_t *m, const vk_host_rp_t *rp,
                           const vk_wire_rp_sub_t *sub, const vk_wire_fb_att_t *fatts,
                           uint32_t fatt_cnt, int is_ov,
                           const vk_wire_clear_val_t *clears, uint32_t clear_cnt,
                           uint32_t sub_idx, uint32_t view_offset, uint32_t vbit,
                           vk_cmd_begin_pass_t *c) {
    int32_t da = sub->depth_att;
    if (da < 0 || (uint32_t)da >= fatt_cnt || (uint32_t)da >= rp->att_count ||
        (fatts[da].tex_slot == 0u && !(fatts[da].flags & 1u))) return;
    const vk_wire_fb_att_t *dfa = &fatts[da];
    uint32_t d_slot = dfa->tex_slot, d_gen = dfa->tex_gen;
    uint16_t d_mip = dfa->base_mip, d_lay = dfa->base_layer;
    if (is_ov) rp_redirect_stencil_view(m, &d_slot, &d_gen, &d_mip, &d_lay);
    d_lay = (uint16_t)(d_lay + view_offset);
    uint32_t d_sc = dfa->sample_count ? (uint32_t)dfa->sample_count : 1u;
    vk_tex_info_t dti;
    if (p_vk_images_get_info(m->deps.tex, d_slot, &dti)) d_sc = dti.sample_count;
    int32_t dra = sub->depth_resolve_att;
    int has_dres = (dra >= 0 && (uint32_t)dra < fatt_cnt && fatts[dra].tex_slot != 0u && d_sc > 1u &&
                    (sub->depth_resolve_mode != 0u || sub->stencil_resolve_mode != 0u));
    int prior_d = (sub_idx > 0u) && rp_att_used_in_range(rp, 0u, sub_idx, da, vbit);
    int next_d  = (sub_idx + 1u < rp->sub_count) && rp_att_used_in_range(rp, sub_idx + 1u, rp->sub_count, da, 0u);
    uint32_t dload  = prior_d ? BS_CORE_LOAD_LOAD : (uint32_t)rp->atts[da].load_op;
    uint32_t dstore = next_d  ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[da].store_op;
    uint32_t sload  = prior_d ? BS_CORE_LOAD_LOAD : (uint32_t)rp->atts[da].stencil_load_op;
    uint32_t sstore = next_d  ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[da].stencil_store_op;
    c->depth_slot = d_slot; c->depth_gen = d_gen;
    if (c->sample_count == 0u || d_sc > c->sample_count) c->sample_count = d_sc;
    c->mip_slice_flags |= (((uint32_t)d_mip & 0xFu) << 16) | (((uint32_t)d_lay & 0xFFFu) << 20);
    c->depth_load  = dload;  c->depth_store = 0x10u | dstore;
    uint32_t sclr  = ((uint32_t)da < clear_cnt && clears) ? (clears[da].u[1] & 0xFFu) : 0u;
    c->stencil_pack = 0x100u | (sstore & 3u) | ((sload & 3u) << 4) | (sclr << 16);
    if (has_dres) {
        uint32_t dr_slot = fatts[dra].tex_slot, dr_gen = fatts[dra].tex_gen;
        uint16_t dr_mip = fatts[dra].base_mip, dr_lay = fatts[dra].base_layer;
        if (is_ov) rp_redirect_stencil_view(m, &dr_slot, &dr_gen, &dr_mip, &dr_lay);
        dr_lay = (uint16_t)(dr_lay + view_offset);
        c->depth_resolve_slot    = dr_slot; c->depth_resolve_gen = dr_gen;
        c->depth_resolve_mode    = rp_map_vk_resolve_mode(sub->depth_resolve_mode);
        c->stencil_resolve_mode  = rp_map_vk_resolve_mode(sub->stencil_resolve_mode);
        c->depth_resolve_mip_slc = ((uint32_t)dr_mip & 0xFu) | (((uint32_t)dr_lay & 0xFFFu) << 4);
    }
    if ((uint32_t)da < clear_cnt && clears) {
        bs_mem_copy(NULL, &c->depth, sizeof(c->depth), &clears[da].u[0], 4u);
        if (!prior_d && rp->atts[da].load_op == BS_CORE_LOAD_CLEAR) c->clear_depth = 1u;
    }
}

static void rp_build_fused_union_pass(const p_vk_renderpass_t *m, const vk_host_rp_t *rp,
                                      const vk_wire_fb_att_t *fatts, uint32_t fatt_cnt, int is_ov,
                                      const vk_wire_clear_val_t *clears, uint32_t clear_cnt,
                                      uint32_t view_offset, vk_cmd_begin_pass_t *c,
                                      const uint32_t *raw_clears[BS_CORE_MAX_COLOR_ATTS]) {
    const bs_anvil_deferred_plan_t *dp = &rp->def_plan;
    uint32_t uc = dp->union_color_cnt;
    if (uc > BS_CORE_MAX_COLOR_ATTS) uc = BS_CORE_MAX_COLOR_ATTS;
    uint32_t tail_sub = (uint32_t)dp->group_end_subpass + 1u;
    if (uc > 0u) {
        int32_t ca = dp->union_atts[0];
        if (ca >= 0 && (uint32_t)ca < fatt_cnt && (uint32_t)ca < rp->att_count &&
            (fatts[ca].tex_slot != 0u || (fatts[ca].flags & 1u))) {
            const vk_wire_fb_att_t *fa = &fatts[ca];
            int memless = ((dp->internal_memless_mask & 1u) != 0u);
            int next_c  = (tail_sub < rp->sub_count) && rp_att_used_in_range(rp, tail_sub, rp->sub_count, ca, 0u);
            uint32_t cstore = memless ? BS_CORE_STORE_DONT_CARE : (next_c ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[ca].store_op);
            uint32_t fa_mf  = fa->mtl_fmt ? (is_ov ? vk_map_vk_fmt_to_mtl(fa->mtl_fmt) : fa->mtl_fmt) : 0u;
            uint32_t fa_sc  = fa->sample_count ? (uint32_t)fa->sample_count : 1u;
            uint32_t fa_lay = fa->base_layer + view_offset;
            vk_tex_info_t fti;
            if (p_vk_images_get_info(m->deps.tex, fa->tex_slot, &fti)) {
                fa_sc = fti.sample_count;
                if (!fa_mf) fa_mf = fti.pixel_format;
                if (fti.is_view && fti.is_3d) fa_lay += fti.view_base_layer;
            }
            c->color_slot   = fa->tex_slot;
            c->color_gen    = fa->tex_gen;
            c->color_fmt    = fa_mf ? fa_mf : rp->atts[ca].mtl_fmt;
            c->sample_count = fa_sc;
            c->mip_slice_flags |= ((uint32_t)fa->base_mip & 0xFu) | ((fa_lay & 0xFFFu) << 4);
            c->color_load  = (uint32_t)rp->atts[ca].load_op;
            c->color_store = 0x10u | cstore;
            if ((uint32_t)ca < clear_cnt && clears) {
                raw_clears[0] = clears[ca].u;
                vk_rp_encode_clear_color_mtl(c->color_fmt, clears[ca].u, c->rgba);
                if (rp->atts[ca].load_op == BS_CORE_LOAD_CLEAR) c->clear_color = 1u;
            }
        }
    }
    if (uc > 1u) {
        c->extra_color_count = uc - 1u;
        for (uint32_t ei = 0u; ei < c->extra_color_count; ei++) {
            int32_t eca = dp->union_atts[ei + 1u];
            if (eca < 0 || (uint32_t)eca >= fatt_cnt || (uint32_t)eca >= rp->att_count ||
                (fatts[eca].tex_slot == 0u && !(fatts[eca].flags & 1u))) continue;
            const vk_wire_fb_att_t *efa = &fatts[eca];
            int memless = ((dp->internal_memless_mask & (1u << (ei + 1u))) != 0u);
            int next_e  = (tail_sub < rp->sub_count) && rp_att_used_in_range(rp, tail_sub, rp->sub_count, eca, 0u);
            uint32_t estore = memless ? BS_CORE_STORE_DONT_CARE : (next_e ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[eca].store_op);
            uint32_t e_lay  = efa->base_layer + view_offset;
            uint32_t esc    = efa->sample_count ? (uint32_t)efa->sample_count : rp->atts[eca].samples;
            vk_tex_info_t eti;
            if (p_vk_images_get_info(m->deps.tex, efa->tex_slot, &eti)) {
                esc = eti.sample_count;
                if (eti.is_view && eti.is_3d) e_lay += eti.view_base_layer;
            }
            c->extra_colors[ei].tex_slot     = efa->tex_slot;
            c->extra_colors[ei].tex_gen      = efa->tex_gen;
            c->extra_colors[ei].load_action  = (uint32_t)rp->atts[eca].load_op;
            c->extra_colors[ei].store_action = 0x10u | estore;
            c->extra_colors[ei].level        = efa->base_mip;
            c->extra_colors[ei].slice        = (uint16_t)e_lay;
            if (c->sample_count == 0u || esc > c->sample_count) c->sample_count = esc;
            if ((uint32_t)eca < clear_cnt && clears) {
                raw_clears[ei + 1u] = clears[eca].u;
                uint32_t efa_mf = efa->mtl_fmt ? (is_ov ? vk_map_vk_fmt_to_mtl(efa->mtl_fmt) : efa->mtl_fmt) : 0u;
                vk_rp_encode_clear_color_mtl(efa_mf ? efa_mf : rp->atts[eca].mtl_fmt, clears[eca].u, c->extra_colors[ei].clear_rgba);
            }
        }
    }
    for (uint32_t s = 0u; s <= dp->group_end_subpass && s < rp->sub_count; s++) {
        if (rp->subs[s].depth_att >= 0) {
            rp_fill_sub_ds(m, rp, &rp->subs[s], fatts, fatt_cnt, is_ov, clears, clear_cnt,
                           0u, view_offset, 0u, c);
            int32_t da = rp->subs[s].depth_att;
            int next_d = (tail_sub < rp->sub_count) && rp_att_used_in_range(rp, tail_sub, rp->sub_count, da, 0u);
            uint32_t dstore = next_d ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[da].store_op;
            uint32_t sstore = next_d ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[da].stencil_store_op;
            c->depth_store  = 0x10u | dstore;
            c->stencil_pack = (c->stencil_pack & ~3u) | (sstore & 3u);
            break;
        }
    }
}

static void rp_build_begin_pass(const p_vk_renderpass_t *m,
                                uint32_t rp_id, uint32_t fb_id,
                                const vk_wire_fb_att_t *ov_atts, uint32_t ov_cnt,
                                const vk_wire_clear_val_t *clears, uint32_t clear_cnt,
                                uint32_t area_x, uint32_t area_y,
                                uint32_t area_w, uint32_t area_h,
                                uint32_t sub_idx, uint32_t view_offset, uint32_t view_mask,
                                vk_cmd_begin_pass_t *c,
                                int *out_is_subrect,
                                uint32_t *out_sub_clr_mask,
                                vk_cmd_clear_att_t *out_sub_clrs,
                                uint32_t *out_sub_clr_cnt) {
    bs_mem_zero(NULL, c, sizeof(*c));
    c->h.op       = VK_CMD_BEGIN_PASS;
    c->h.size     = (uint16_t)((sizeof(*c) + 7u) & ~7u);
    const vk_host_rp_t *rp = (rp_id > 0u && rp_id < VK_MAX_HOST_RP && m->host_rps && m->host_rps[rp_id].valid)
                             ? &m->host_rps[rp_id] : NULL;
    const vk_host_fb_t *fb = (fb_id > 0u && fb_id < VK_MAX_HOST_FB && m->host_fbs && m->host_fbs[fb_id].valid)
                             ? &m->host_fbs[fb_id] : NULL;
    int is_ov = (ov_cnt > 0u && ov_atts != NULL);
    const vk_wire_fb_att_t *fatts = is_ov ? ov_atts : (fb ? fb->atts : NULL);
    uint32_t fatt_cnt             = is_ov ? ov_cnt  : (fb ? fb->att_count : 0u);
    uint32_t vbit = (view_mask != 0u) ? (1u << (view_offset & 31u)) : 0u;

    uint32_t sw = 0u, sh = 0u;
    rp_get_swap_info(m, &sw, &sh, NULL);
    uint32_t vw = (fb && fb->width)  ? fb->width  : (area_w ? area_w : sw);
    uint32_t vh = (fb && fb->height) ? fb->height : (area_h ? area_h : sh);
    c->width       = vw;
    c->height      = vh;
    c->layer_count = (view_mask != 0u) ? 1u : ((fb && fb->layers > 1u) ? fb->layers : 1u);
    c->depth       = 1.0f;
    c->color_load = 0xFFu;
    c->depth_load = 0xFFu;
    const uint32_t *raw_clears[BS_CORE_MAX_COLOR_ATTS] = { NULL };

    if (rp && fatts && sub_idx < rp->sub_count && rp->subs && rp->atts) {
        if (rp->def_plan.fused && sub_idx == 0u && view_mask == 0u) {
            rp_build_fused_union_pass(m, rp, fatts, fatt_cnt, is_ov, clears, clear_cnt, view_offset, c, raw_clears);
        } else {
        const vk_wire_rp_sub_t *sub = &rp->subs[sub_idx];
        int32_t ca = (sub->color_count > 0u) ? sub->color_atts[0] : -1;
        int32_t ra = sub->resolve_att;
        if (ca >= 0 && (uint32_t)ca < fatt_cnt && (uint32_t)ca < rp->att_count &&
            (fatts[ca].tex_slot != 0u || (fatts[ca].flags & 1u))) {
            const vk_wire_fb_att_t *fa = &fatts[ca];
            int has_res = (ra >= 0 && (uint32_t)ra < fatt_cnt && (fatts[ra].tex_slot != 0u || (fatts[ra].flags & 1u)));
            int prior_c = (sub_idx > 0u) && rp_att_used_in_range(rp, 0u, sub_idx, ca, vbit);
            int next_c  = (sub_idx + 1u < rp->sub_count) && rp_att_used_in_range(rp, sub_idx + 1u, rp->sub_count, ca, 0u);
            uint32_t cload  = prior_c ? BS_CORE_LOAD_LOAD : (uint32_t)rp->atts[ca].load_op;
            uint32_t cstore = next_c  ? BS_CORE_STORE_STORE : (uint32_t)rp->atts[ca].store_op;
            uint32_t fa_mf  = fa->mtl_fmt ? (is_ov ? vk_map_vk_fmt_to_mtl(fa->mtl_fmt) : fa->mtl_fmt) : 0u;
            uint32_t fa_sc  = fa->sample_count ? (uint32_t)fa->sample_count : 1u;
            uint32_t fa_lay = fa->base_layer + view_offset;
            vk_tex_info_t fti;
            if (p_vk_images_get_info(m->deps.tex, fa->tex_slot, &fti)) {
                fa_sc = fti.sample_count;
                if (!fa_mf) fa_mf = fti.pixel_format;
                if (fti.is_view && fti.is_3d) fa_lay += fti.view_base_layer;
            }
            c->color_slot   = fa->tex_slot;
            c->color_gen    = fa->tex_gen;
            c->color_fmt    = fa_mf ? fa_mf : rp->atts[ca].mtl_fmt;
            c->sample_count = fa_sc;
            c->mip_slice_flags |= ((uint32_t)fa->base_mip & 0xFu) | ((fa_lay & 0xFFFu) << 4);
            c->color_load  = cload;
            c->color_store = 0x10u | cstore;
            if (has_res) rp_fill_color_resolve(m, &fatts[ra], view_offset, c);
            if ((uint32_t)ca < clear_cnt && clears) {
                raw_clears[0] = clears[ca].u;
                vk_rp_encode_clear_color_mtl(c->color_fmt, clears[ca].u, c->rgba);
                if (!prior_c && rp->atts[ca].load_op == BS_CORE_LOAD_CLEAR) c->clear_color = 1u;
            }
        }
        rp_fill_sub_extra_colors(m, rp, sub, fatts, fatt_cnt, is_ov, clears, clear_cnt,
                                 sub_idx, view_offset, vbit, c, raw_clears);
        rp_fill_sub_ds(m, rp, sub, fatts, fatt_cnt, is_ov, clears, clear_cnt,
                       sub_idx, view_offset, vbit, c);
        }
    } else if (!rp && clears) {
        if (clear_cnt >= 1u) { c->clear_color = 1u; bs_mem_copy(NULL, c->rgba, sizeof(c->rgba), clears[0].u, 16u); }
        if (clear_cnt >= 2u) { c->clear_depth = 1u; bs_mem_copy(NULL, &c->depth, sizeof(c->depth), &clears[1].u[0], 4u); }
    }
    rp_convert_subrect_clear(c, c->color_slot != 0u, c->depth_slot != 0u, c->depth_slot != 0u,
                             raw_clears, (c->stencil_pack >> 16) & 0xFFu,
                             area_x, area_y, area_w, area_h, out_is_subrect, out_sub_clr_mask,
                             out_sub_clrs, out_sub_clr_cnt);
}

static int rp_host_payload_valid(const vk_cmd_begin_rp_host_t *rh, uint32_t pkt_size) {
    if (!rh || pkt_size < (uint32_t)sizeof(*rh)) return 0;
    size_t avail = (size_t)pkt_size - sizeof(*rh);
    size_t ccnt  = (size_t)rh->clear_count;
    size_t ocnt  = (size_t)rh->override_att_count;
    if (ccnt > avail / sizeof(vk_wire_clear_val_t)) return 0;
    avail -= ccnt * sizeof(vk_wire_clear_val_t);
    if (ocnt > avail / sizeof(vk_wire_fb_att_t)) return 0;
    return 1;
}

static int rp_dyn_payload_valid(const vk_cmd_begin_rendering_host_t *dr, uint32_t pkt_size) {
    if (!dr || pkt_size < (uint32_t)sizeof(*dr)) return 0;
    size_t avail = (size_t)pkt_size - sizeof(*dr);
    uint64_t need = (uint64_t)dr->color_count + (dr->has_depth ? 1ull : 0ull) + (dr->has_stencil ? 1ull : 0ull);
    return (need <= (uint64_t)(avail / sizeof(vk_wire_dyn_att_t))) ? 1 : 0;
}

static void rp_dyn_fill_colors(const p_vk_renderpass_t *m, const vk_wire_dyn_att_t *atts, uint32_t cc,
                               int is_suspending, int is_resuming, uint32_t view_offset,
                               uint32_t sw, uint32_t sh, uint32_t sfmt,
                               vk_cmd_begin_pass_t *c, uint32_t *io_w, uint32_t *io_h) {
    if (cc == 0u) return;
    const vk_wire_dyn_att_t *a0 = &atts[0];
    if (a0->tex_slot != 0u || a0->width > 0u) {
        uint32_t ld = is_resuming   ? BS_CORE_LOAD_LOAD   : vk_map_load_op_to_core(a0->load_op);
        uint32_t st = is_suspending ? BS_CORE_STORE_STORE : vk_map_store_op_to_core(a0->store_op);
        uint32_t a0_mf = a0->mtl_fmt ? vk_map_vk_fmt_to_mtl(a0->mtl_fmt) : 0u;
        uint32_t a0_w = a0->width, a0_h = a0->height, a0_sc = a0->sample_count ? (uint32_t)a0->sample_count : 1u;
        uint32_t a0_lay = a0->base_layer + view_offset;
        vk_tex_info_t ati;
        if (p_vk_images_get_info(m->deps.tex, a0->tex_slot, &ati)) {
            a0_w = ati.width; a0_h = ati.height; a0_sc = ati.sample_count;
            if (!a0_mf) a0_mf = ati.pixel_format;
            if (ati.is_view && ati.is_3d) a0_lay += ati.view_base_layer;
        } else if (p_vk_images_is_swapchain(m->deps.tex, a0->tex_slot)) {
            a0_w = sw; a0_h = sh; a0_sc = 1u;
            if (!a0_mf) a0_mf = sfmt;
        }
        c->color_slot   = a0->tex_slot; c->color_gen = a0->tex_gen;
        c->color_fmt    = a0_mf;        c->sample_count = a0_sc;
        c->mip_slice_flags |= ((uint32_t)a0->base_mip & 0xFu) | ((a0_lay & 0xFFFu) << 4);
        if (!is_suspending && a0->resolve_slot != 0u && a0->resolve_mode != 0u) {
            c->resolve_slot      = a0->resolve_slot;
            c->resolve_gen       = a0->resolve_gen;
            c->resolve_mip_slice = rp_encode_resolve_mip_slice(m, a0->resolve_slot, a0->base_mip,
                                                               a0->base_layer, view_offset);
        }
        c->color_load = ld; c->color_store = 0x10u | st;
        vk_rp_encode_clear_color_mtl(a0_mf, a0->clear_u, c->rgba);
        if (ld == BS_CORE_LOAD_CLEAR) c->clear_color = 1u;
        *io_w = a0_w; *io_h = a0_h;
    }
    if (cc <= 1u) return;
    uint32_t max_ec = 0u;
    for (uint32_t ei = 0u; ei < cc - 1u; ei++) {
        const vk_wire_dyn_att_t *ae = &atts[ei + 1u];
        if (ae->tex_slot == 0u && ae->width == 0u) continue;
        max_ec = ei + 1u;
        uint32_t eld = is_resuming   ? BS_CORE_LOAD_LOAD   : vk_map_load_op_to_core(ae->load_op);
        uint32_t est = is_suspending ? BS_CORE_STORE_STORE : vk_map_store_op_to_core(ae->store_op);
        c->extra_colors[ei].tex_slot     = ae->tex_slot; c->extra_colors[ei].tex_gen = ae->tex_gen;
        c->extra_colors[ei].load_action  = eld;          c->extra_colors[ei].store_action = 0x10u | est;
        c->extra_colors[ei].level        = ae->base_mip; c->extra_colors[ei].slice = (uint16_t)(ae->base_layer + view_offset);
        if (!is_suspending && ae->resolve_slot != 0u && ae->resolve_mode != 0u) {
            rp_fill_extra_resolve(m, ae->resolve_slot, ae->resolve_gen, ae->base_mip,
                                  ae->base_layer, view_offset, &c->extra_colors[ei]);
        }
        uint32_t ae_mf = ae->mtl_fmt ? vk_map_vk_fmt_to_mtl(ae->mtl_fmt) : 0u;
        vk_rp_encode_clear_color_mtl(ae_mf, ae->clear_u, c->extra_colors[ei].clear_rgba);
        vk_tex_info_t eti;
        if (p_vk_images_get_info(m->deps.tex, ae->tex_slot, &eti)) {
            if (*io_w == 0u) { *io_w = eti.width; *io_h = eti.height; }
            if (eti.is_view && eti.is_3d) c->extra_colors[ei].slice = (uint16_t)(c->extra_colors[ei].slice + eti.view_base_layer);
            if (c->sample_count == 0u || eti.sample_count > c->sample_count) c->sample_count = eti.sample_count;
        } else if (ae->sample_count > 0u && (c->sample_count == 0u || (uint32_t)ae->sample_count > c->sample_count)) {
            c->sample_count = (uint32_t)ae->sample_count;
        }
        if (*io_w == 0u) { *io_w = ae->width; *io_h = ae->height; }
    }
    c->extra_color_count = max_ec;
}

static void rp_dyn_fill_ds(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                           const vk_wire_dyn_att_t *atts, int is_suspending, int is_resuming,
                           uint32_t view_offset, vk_cmd_begin_pass_t *c, uint32_t *io_w, uint32_t *io_h,
                           const vk_wire_dyn_att_t **out_da, const vk_wire_dyn_att_t **out_sa) {
    uint32_t idx = dr->color_count;
    const vk_wire_dyn_att_t *da = NULL, *sa = NULL;
    if (dr->has_depth) {
        da = &atts[idx++];
        if (da->tex_slot != 0u || da->width > 0u) {
            uint32_t dld = is_resuming   ? BS_CORE_LOAD_LOAD   : vk_map_load_op_to_core(da->load_op);
            uint32_t dst = is_suspending ? BS_CORE_STORE_STORE : vk_map_store_op_to_core(da->store_op);
            uint32_t d_slot = da->tex_slot, d_gen = da->tex_gen;
            uint16_t d_mip = da->base_mip, d_lay = da->base_layer;
            rp_redirect_stencil_view(m, &d_slot, &d_gen, &d_mip, &d_lay);
            d_lay = (uint16_t)(d_lay + view_offset);
            c->depth_slot = d_slot; c->depth_gen = d_gen;
            vk_tex_info_t dti;
            if (p_vk_images_get_info(m->deps.tex, d_slot, &dti)) {
                if (*io_w == 0u) { *io_w = dti.width; *io_h = dti.height; }
                if (c->sample_count == 0u || dti.sample_count > c->sample_count) c->sample_count = dti.sample_count;
            } else if (da->sample_count > 1u && (c->sample_count == 0u || (uint32_t)da->sample_count > c->sample_count)) {
                c->sample_count = (uint32_t)da->sample_count;
            }
            c->mip_slice_flags |= (((uint32_t)d_mip & 0xFu) << 16) | (((uint32_t)d_lay & 0xFFFu) << 20);
            c->depth_load = dld; c->depth_store = 0x10u | dst;
            bs_mem_copy(NULL, &c->depth, sizeof(c->depth), &da->clear_u[0], 4u);
            if (dld == BS_CORE_LOAD_CLEAR) c->clear_depth = 1u;
            if (!is_suspending && da->resolve_slot != 0u && da->resolve_mode != 0u) {
                uint32_t dr_slot = da->resolve_slot, dr_gen = da->resolve_gen;
                uint16_t dr_mip = da->base_mip, dr_lay = da->base_layer;
                rp_redirect_stencil_view(m, &dr_slot, &dr_gen, &dr_mip, &dr_lay);
                dr_lay = (uint16_t)(dr_lay + view_offset);
                c->depth_resolve_slot    = dr_slot; c->depth_resolve_gen = dr_gen;
                c->depth_resolve_mode    = rp_map_vk_resolve_mode(da->resolve_mode);
                c->depth_resolve_mip_slc = ((uint32_t)dr_mip & 0xFu) | (((uint32_t)dr_lay & 0xFFFu) << 4);
            }
            if (*io_w == 0u) { *io_w = da->width; *io_h = da->height; }
        }
    }
    if (dr->has_stencil) {
        sa = &atts[idx++];
        if (sa->tex_slot != 0u || sa->width > 0u) {
            uint32_t sld = is_resuming   ? BS_CORE_LOAD_LOAD   : vk_map_load_op_to_core(sa->load_op);
            uint32_t sst = is_suspending ? BS_CORE_STORE_STORE : vk_map_store_op_to_core(sa->store_op);
            if (c->depth_slot == 0u) {
                uint32_t s_slot = sa->tex_slot, s_gen = sa->tex_gen;
                uint16_t s_mip = sa->base_mip, s_lay = sa->base_layer;
                rp_redirect_stencil_view(m, &s_slot, &s_gen, &s_mip, &s_lay);
                s_lay = (uint16_t)(s_lay + view_offset);
                c->depth_slot = s_slot; c->depth_gen = s_gen;
                vk_tex_info_t sti;
                if (p_vk_images_get_info(m->deps.tex, s_slot, &sti)) {
                    if (*io_w == 0u) { *io_w = sti.width; *io_h = sti.height; }
                    if (c->sample_count == 0u || sti.sample_count > c->sample_count) c->sample_count = sti.sample_count;
                } else if (sa->sample_count > 1u && (c->sample_count == 0u || (uint32_t)sa->sample_count > c->sample_count)) {
                    c->sample_count = (uint32_t)sa->sample_count;
                }
                c->mip_slice_flags |= (((uint32_t)s_mip & 0xFu) << 16) | (((uint32_t)s_lay & 0xFFFu) << 20);
                c->depth_load = BS_CORE_LOAD_DONT_CARE; c->depth_store = 0x10u | BS_CORE_STORE_DONT_CARE;
                if (*io_w == 0u) { *io_w = sa->width; *io_h = sa->height; }
            }
            c->stencil_pack = 0x100u | (sst & 3u) | ((sld & 3u) << 4) | ((sa->clear_u[1] & 0xFFu) << 16);
            if (!is_suspending && sa->resolve_slot != 0u && sa->resolve_mode != 0u) {
                if (c->depth_resolve_slot == 0u) {
                    uint32_t sr_slot = sa->resolve_slot, sr_gen = sa->resolve_gen;
                    uint16_t sr_mip = sa->base_mip, sr_lay = sa->base_layer;
                    rp_redirect_stencil_view(m, &sr_slot, &sr_gen, &sr_mip, &sr_lay);
                    sr_lay = (uint16_t)(sr_lay + view_offset);
                    c->depth_resolve_slot = sr_slot; c->depth_resolve_gen = sr_gen;
                    c->depth_resolve_mip_slc = ((uint32_t)sr_mip & 0xFu) | (((uint32_t)sr_lay & 0xFFFu) << 4);
                }
                c->stencil_resolve_mode = rp_map_vk_resolve_mode(sa->resolve_mode);
            }
        }
    }
    if (c->depth_slot != 0u) {
        int has_d_att = (da != NULL && (da->tex_slot != 0u || da->width > 0u));
        int has_s_att = (sa != NULL && (sa->tex_slot != 0u || sa->width > 0u));
        if (!has_d_att) c->stencil_pack |= BS_CORE_DS_LOAD_NO_DEPTH;
        if (!has_s_att) c->stencil_pack |= BS_CORE_DS_LOAD_NO_STENCIL;
    }
    *out_da = da; *out_sa = sa;
}

int p_vk_renderpass_begin_dyn_view_ex(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                                uint32_t view_offset, int preserve_stitch_ops,
                                vk_cmd_begin_pass_t *c,
                                int *out_is_subrect, uint32_t *out_sub_clr_mask,
                                vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt) {
    bs_mem_zero(NULL, c, sizeof(*c));
    c->h.op = VK_CMD_BEGIN_PASS; c->h.size = (uint16_t)((sizeof(*c) + 7u) & ~7u);
    c->depth = 1.0f; c->color_load = 0xFFu; c->depth_load = 0xFFu;
    if (out_is_subrect)   *out_is_subrect   = 0;
    if (out_sub_clr_mask) *out_sub_clr_mask = 0u;
    if (out_sub_clr_cnt)  *out_sub_clr_cnt  = 0u;
    if (!m || !dr || (dr->h.size != 0u && !rp_dyn_payload_valid(dr, dr->h.size))) return 0;

    uint32_t sw = 0u, sh = 0u, sfmt = 0u;
    rp_get_swap_info(m, &sw, &sh, &sfmt);
    const vk_wire_dyn_att_t *atts = (const vk_wire_dyn_att_t *)(dr + 1);
    uint32_t cc = (dr->color_count <= BS_CORE_MAX_COLOR_ATTS) ? dr->color_count : BS_CORE_MAX_COLOR_ATTS;
    int is_suspending = (!preserve_stitch_ops && (dr->reserved & 2u) != 0u);
    int is_resuming   = (!preserve_stitch_ops && (dr->reserved & 4u) != 0u);
    uint32_t att_w = 0u, att_h = 0u;
    const vk_wire_dyn_att_t *da = NULL, *sa = NULL;
    rp_dyn_fill_colors(m, atts, cc, is_suspending, is_resuming, view_offset, sw, sh, sfmt, c, &att_w, &att_h);
    rp_dyn_fill_ds(m, dr, atts, is_suspending, is_resuming, view_offset, c, &att_w, &att_h, &da, &sa);
    c->width       = att_w ? att_w : (dr->area_w ? dr->area_w : sw);
    c->height      = att_h ? att_h : (dr->area_h ? dr->area_h : sh);
    c->layer_count = (dr->view_mask != 0u) ? 1u : ((dr->layer_count > 1u) ? dr->layer_count : 1u);
    const uint32_t *raw_clears[BS_CORE_MAX_COLOR_ATTS] = { NULL };
    for (uint32_t ci = 0u; ci < cc; ci++) raw_clears[ci] = atts[ci].clear_u;
    rp_convert_subrect_clear(c, c->color_slot != 0u,
                             c->depth_slot != 0u && !(c->stencil_pack & BS_CORE_DS_LOAD_NO_DEPTH),
                             c->depth_slot != 0u && !(c->stencil_pack & BS_CORE_DS_LOAD_NO_STENCIL),
                             raw_clears, sa ? (sa->clear_u[1] & 0xFFu) : 0u,
                             dr->area_x, dr->area_y, dr->area_w, dr->area_h,
                             out_is_subrect, out_sub_clr_mask, out_sub_clrs, out_sub_clr_cnt);
    if (preserve_stitch_ops && (dr->reserved & 4u) != 0u) {
        if (out_sub_clr_mask) *out_sub_clr_mask = 0u;
        if (out_sub_clr_cnt)  *out_sub_clr_cnt  = 0u;
    }
    return 1;
}

int p_vk_renderpass_begin_dyn_view(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                             uint32_t view_offset, vk_cmd_begin_pass_t *c,
                             int *out_is_subrect, uint32_t *out_sub_clr_mask,
                             vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt) {
    return p_vk_renderpass_begin_dyn_view_ex(m, dr, view_offset, 0, c, out_is_subrect,
                                             out_sub_clr_mask, out_sub_clrs, out_sub_clr_cnt);
}

int p_vk_renderpass_begin_dyn(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                        vk_cmd_begin_pass_t *c,
                        int *out_is_subrect, uint32_t *out_sub_clr_mask,
                        vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt) {
    return p_vk_renderpass_begin_dyn_view(m, dr, 0u, c, out_is_subrect, out_sub_clr_mask,
                                          out_sub_clrs, out_sub_clr_cnt);
}

int p_vk_renderpass_resolve_hdr_ex(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch,
                             vk_cmd_begin_pass_t *out_bp,
                             int *out_is_subrect, uint32_t *out_post_clr_mask,
                             int32_t *out_area_x, int32_t *out_area_y,
                             uint32_t *out_area_w, uint32_t *out_area_h) {
    if (out_is_subrect)    *out_is_subrect    = 0;
    if (out_post_clr_mask) *out_post_clr_mask = 0u;
    if (out_area_x)        *out_area_x        = 0;
    if (out_area_y)        *out_area_y        = 0;
    if (out_area_w)        *out_area_w        = 0u;
    if (out_area_h)        *out_area_h        = 0u;
    if (!m || !ch || !out_bp) return 0;
    if (ch->op == VK_CMD_BEGIN_RP_HOST && ch->size >= sizeof(vk_cmd_begin_rp_host_t)) {
        const vk_cmd_begin_rp_host_t *rh = (const vk_cmd_begin_rp_host_t *)ch;
        if (!rp_host_payload_valid(rh, ch->size)) return 0;
        const vk_wire_clear_val_t *clears = (const vk_wire_clear_val_t *)(rh + 1);
        const vk_wire_fb_att_t *ov_atts   = (const vk_wire_fb_att_t *)(clears + rh->clear_count);
        rp_build_begin_pass(m, rh->rp_id, rh->fb_id,
                            rh->override_att_count ? ov_atts : NULL, rh->override_att_count,
                            rh->clear_count ? clears : NULL, rh->clear_count,
                            rh->area_x, rh->area_y, rh->area_w, rh->area_h, 0u, 0u, 0u, out_bp,
                            out_is_subrect, out_post_clr_mask, NULL, NULL);
        if (out_area_x) *out_area_x = (int32_t)rh->area_x;
        if (out_area_y) *out_area_y = (int32_t)rh->area_y;
        if (out_area_w) *out_area_w = rh->area_w;
        if (out_area_h) *out_area_h = rh->area_h;
        return 1;
    }
    if (ch->op == VK_CMD_BEGIN_RENDERING_HOST && ch->size >= sizeof(vk_cmd_begin_rendering_host_t)) {
        const vk_cmd_begin_rendering_host_t *dr = (const vk_cmd_begin_rendering_host_t *)ch;
        if (!rp_dyn_payload_valid(dr, ch->size)) return 0;
        p_vk_renderpass_begin_dyn(m, dr, out_bp, out_is_subrect, out_post_clr_mask, NULL, NULL);
        if (out_area_x) *out_area_x = (int32_t)dr->area_x;
        if (out_area_y) *out_area_y = (int32_t)dr->area_y;
        if (out_area_w) *out_area_w = dr->area_w;
        if (out_area_h) *out_area_h = dr->area_h;
        return 1;
    }
    return 0;
}

int p_vk_renderpass_resolve_hdr(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch,
                          vk_cmd_begin_pass_t *out_bp) {
    return p_vk_renderpass_resolve_hdr_ex(m, ch, out_bp, NULL, NULL, NULL, NULL, NULL, NULL);
}

const vk_cmd_begin_pass_t *p_vk_renderpass_decode_begin_pass(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch,
                                                       vk_cmd_begin_pass_t *out_tmp) {
    if (!ch) return NULL;
    if (ch->op == VK_CMD_BEGIN_PASS) {
        return (ch->size >= (uint32_t)sizeof(vk_cmd_begin_pass_t))
                   ? (const vk_cmd_begin_pass_t *)ch : NULL;
    }
    return (m && out_tmp && p_vk_renderpass_resolve_hdr(m, ch, out_tmp)) ? out_tmp : NULL;
}

int p_vk_renderpass_begin_rp_view(p_vk_renderpass_t *m, const vk_cmd_begin_rp_host_t *rh,
                            uint32_t view_offset, uint32_t view_mask, int is_first_view,
                            vk_cmd_begin_pass_t *out_bp,
                            int *out_is_subrect, uint32_t *out_sub_clr_mask,
                            vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt) {
    if (!m || !rh || !out_bp) return 0;
    if (rh->h.size != 0u && !rp_host_payload_valid(rh, rh->h.size)) return 0;
    if (is_first_view) {
        uint32_t clear_cnt = rh->clear_count;
        uint32_t ov_cnt    = rh->override_att_count;
        const vk_wire_clear_val_t *clears = (const vk_wire_clear_val_t *)(rh + 1);
        const vk_wire_fb_att_t *ov_atts   = (const vk_wire_fb_att_t *)(clears + clear_cnt);
        m->active_rp_id        = rh->rp_id;
        m->active_fb_id        = rh->fb_id;
        m->active_rp_subpass   = 0u;
        m->active_rp_x         = rh->area_x;
        m->active_rp_y         = rh->area_y;
        m->active_rp_w         = rh->area_w;
        m->active_rp_h         = rh->area_h;
        m->active_rp_clear_cnt = 0u;
        if (clear_cnt > 0u) {
            if (clear_cnt > m->active_rp_clear_cap) {
                vk_wire_clear_val_t *nc = (vk_wire_clear_val_t *)bs_mem_host_realloc(
                    NULL, m->active_rp_clears, (uint64_t)clear_cnt * sizeof(*nc), 16u);
                if (nc) { m->active_rp_clears = nc; m->active_rp_clear_cap = clear_cnt; }
            }
            if (m->active_rp_clears && clear_cnt <= m->active_rp_clear_cap) {
                bs_mem_copy(NULL, m->active_rp_clears, (uint64_t)m->active_rp_clear_cap * sizeof(*clears),
                            clears, (uint64_t)clear_cnt * sizeof(*clears));
                m->active_rp_clear_cnt = clear_cnt;
            }
        }
        m->active_rp_ov_cnt = 0u;
        if (ov_cnt > 0u) {
            if (ov_cnt > m->active_rp_ov_cap) {
                vk_wire_fb_att_t *no = (vk_wire_fb_att_t *)bs_mem_host_realloc(
                    NULL, m->active_rp_ov_atts, (uint64_t)ov_cnt * sizeof(*no), 16u);
                if (no) { m->active_rp_ov_atts = no; m->active_rp_ov_cap = ov_cnt; }
            }
            if (m->active_rp_ov_atts && ov_cnt <= m->active_rp_ov_cap) {
                bs_mem_copy(NULL, m->active_rp_ov_atts, (uint64_t)m->active_rp_ov_cap * sizeof(*ov_atts),
                            ov_atts, (uint64_t)ov_cnt * sizeof(*ov_atts));
                m->active_rp_ov_cnt = ov_cnt;
            }
        }
        m->active_rp_fused        = 0u;
        m->active_rp_fused_in_cnt = 0u;
        if (view_mask == 0u && rh->rp_id > 0u && rh->rp_id < VK_MAX_HOST_RP &&
            m->host_rps && m->host_rps[rh->rp_id].valid && m->host_rps[rh->rp_id].def_plan.fused) {
            const vk_host_rp_t *rp = &m->host_rps[rh->rp_id];
            const vk_host_fb_t *fb = (rh->fb_id > 0u && rh->fb_id < VK_MAX_HOST_FB && m->host_fbs && m->host_fbs[rh->fb_id].valid)
                                     ? &m->host_fbs[rh->fb_id] : NULL;
            const vk_wire_fb_att_t *fa = (m->active_rp_ov_cnt > 0u) ? m->active_rp_ov_atts : (fb ? fb->atts : NULL);
            uint32_t fcnt              = (m->active_rp_ov_cnt > 0u) ? m->active_rp_ov_cnt  : (fb ? fb->att_count : 0u);
            m->active_rp_fused = 1u;
            for (uint32_t s = 0u; fa && s <= rp->def_plan.group_end_subpass && s < rp->sub_count; s++) {
                for (uint32_t k = 0u; k < rp->subs[s].input_count && k < VK_WIRE_MAX_COLOR_ATTS; k++) {
                    int32_t ia = rp->subs[s].input_atts[k];
                    if (ia < 0 || (uint32_t)ia >= fcnt || fa[ia].tex_slot == 0u) continue;
                    uint32_t vt = fa[ia].tex_slot;
                    int dup = 0;
                    for (uint32_t j = 0u; j < m->active_rp_fused_in_cnt; j++) {
                        if (m->active_rp_fused_in_vtex[j] == vt) { dup = 1; break; }
                    }
                    if (!dup && m->active_rp_fused_in_cnt < BS_CORE_MAX_COLOR_ATTS) {
                        m->active_rp_fused_in_vtex[m->active_rp_fused_in_cnt++] = vt;
                    }
                }
            }
        }
    }
    rp_build_begin_pass(m, rh->rp_id, rh->fb_id,
                        m->active_rp_ov_cnt ? m->active_rp_ov_atts : NULL, m->active_rp_ov_cnt,
                        m->active_rp_clear_cnt ? m->active_rp_clears : NULL, m->active_rp_clear_cnt,
                        rh->area_x, rh->area_y, rh->area_w, rh->area_h, 0u, view_offset, view_mask, out_bp,
                        out_is_subrect, out_sub_clr_mask, out_sub_clrs, out_sub_clr_cnt);
    return 1;
}

int p_vk_renderpass_begin_rp(p_vk_renderpass_t *m, const vk_cmd_begin_rp_host_t *rh,
                       vk_cmd_begin_pass_t *out_bp,
                       int *out_is_subrect, uint32_t *out_sub_clr_mask,
                       vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt) {
    return p_vk_renderpass_begin_rp_view(m, rh, 0u, 0u, 1, out_bp, out_is_subrect, out_sub_clr_mask,
                                         out_sub_clrs, out_sub_clr_cnt);
}

void p_vk_renderpass_next_subpass_view(p_vk_renderpass_t *m, uint32_t view_offset, uint32_t view_mask,
                                 int advance_subpass, vk_cmd_begin_pass_t *out_bp,
                                 int *out_is_subrect, uint32_t *out_sub_clr_mask,
                                 vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt) {
    if (!m || !out_bp) return;
    if (advance_subpass) m->active_rp_subpass++;
    rp_build_begin_pass(m, m->active_rp_id, m->active_fb_id,
                        m->active_rp_ov_cnt ? m->active_rp_ov_atts : NULL, m->active_rp_ov_cnt,
                        m->active_rp_clear_cnt ? m->active_rp_clears : NULL, m->active_rp_clear_cnt,
                        m->active_rp_x, m->active_rp_y, m->active_rp_w, m->active_rp_h, m->active_rp_subpass,
                        view_offset, view_mask, out_bp, out_is_subrect, out_sub_clr_mask,
                        out_sub_clrs, out_sub_clr_cnt);
}

void p_vk_renderpass_get_active_area(const p_vk_renderpass_t *m, uint32_t *out_x, uint32_t *out_y,
                                     uint32_t *out_w, uint32_t *out_h) {
    if (out_x) *out_x = m ? m->active_rp_x : 0u;
    if (out_y) *out_y = m ? m->active_rp_y : 0u;
    if (out_w) *out_w = m ? m->active_rp_w : 0u;
    if (out_h) *out_h = m ? m->active_rp_h : 0u;
}

void p_vk_renderpass_next_subpass(p_vk_renderpass_t *m, vk_cmd_begin_pass_t *out_bp) {
    p_vk_renderpass_next_subpass_view(m, 0u, 0u, 1, out_bp, NULL, NULL, NULL, NULL);
}

void p_vk_renderpass_end_rp(p_vk_renderpass_t *m) {
    if (!m) return;
    m->active_rp_id           = 0u;
    m->active_fb_id           = 0u;
    m->active_rp_fused        = 0u;
    m->active_rp_fused_in_cnt = 0u;
}

int p_vk_renderpass_is_simple_single_subpass(const p_vk_renderpass_t *m, uint32_t rp_id) {
    if (!m || !m->host_rps || rp_id == 0u || rp_id >= VK_MAX_HOST_RP || !m->host_rps[rp_id].valid) {
        return 1;
    }
    const vk_host_rp_t *hrp = &m->host_rps[rp_id];
    return (hrp->sub_count == 1u && hrp->subs && hrp->subs[0].depth_resolve_att < 0 && hrp->subs[0].view_mask == 0u) ? 1 : 0;
}
