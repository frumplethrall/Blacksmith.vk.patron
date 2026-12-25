/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_coalesce.c
 * Layer-2b leaf module: TBDR Render-Pass coalescing, load/store/depth elision,
 * memoryless attachment demotion, out-of-pass barrier arbitration, and quiescing.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_pass_coalesce.h"

#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_abi_maps.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_pass_prescan.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"
#include "bs_nibbler.h"

#include <stddef.h>

struct vk_pass_coalesce {
    vk_pass_coalesce_deps_t d;
    bs_mem_t               *mem;

    uint32_t deferred_open;
    uint8_t  last_pass_uses_occ;
    uint32_t last_pass_had_draws;
    uint32_t last_pass_had_side_effects;
    uint32_t last_pass_extra_cnt;
    uint32_t last_pass_color_phys;
    uint32_t last_pass_depth_phys;
    uint32_t last_pass_color_vtex;
    uint32_t last_pass_depth_vtex;
    uint32_t last_pass_extra_phys[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t last_pass_extra_vtex[BS_CORE_MAX_COLOR_ATTS - 1u];

    struct {
        uint8_t             valid;
        uint8_t             has_ext;
        bs_core_pass_desc_t bp;
        bs_core_pass_ext_t  ext;
        bs_anvil_pass_ids_t ids;
        bs_pass_sig_t       sig;
    } open_pass;

    struct {
        uint32_t            valid;
        uint32_t            pending_end_pass;
        uint32_t            active_in_subset;
        uint32_t            color_log_slot;
        uint32_t            depth_log_slot;
        uint32_t            w, h;
        uint32_t            extra_cnt;
        uint8_t             has_ext;
        uint8_t             map_non_identity;
        uint8_t             standin_allowed;
        uint32_t            extra_log_slots[BS_CORE_MAX_COLOR_ATTS - 1u];
        bs_core_pass_desc_t bp;
        bs_core_pass_ext_t  ext;
        bs_anvil_pass_ids_t ids;
        bs_pass_sig_t       sig;
    } mrt_sup;

    struct {
        uint32_t orig_vtex, orig_phys, orig_gen;
        uint32_t st_slot, st_gen;
        uint32_t w, h, mip, base_z, layers;
        uint8_t  want_store;
    } stage3d[BS_CORE_MAX_COLOR_ATTS];
    uint32_t stage3d_cnt;

    struct {
        uint32_t orig_vtex, orig_phys, orig_gen;
        uint32_t st_slot, st_gen;
        uint32_t rx, ry, rw, rh;
        uint32_t est_kb;
        uint32_t full_kb;
        uint8_t  has_rect;
        uint8_t  want_store;
    } att_fb[BS_CORE_MAX_COLOR_ATTS + 1u];
    uint32_t att_fb_cnt;

    vk_pass_coalesce_stats_t stats;
    vk_pass_coalesce_stats_t nib_prev_stats;
};

/* ============================================================================
 * Internal DI & Texture Helpers
 * ============================================================================ */

static struct bs_core_cmd_enc *coal_enc(const vk_pass_coalesce_t *coal) {
    return (coal && coal->d.get_enc) ? coal->d.get_enc(coal->d.cb_ctx) : NULL;
}

static uint64_t coal_frame_n(const vk_pass_coalesce_t *coal) {
    return (coal && coal->d.get_frame_n) ? coal->d.get_frame_n(coal->d.cb_ctx) : 0ull;
}

static void coal_end_pass(vk_pass_coalesce_t *coal) {
    if (coal && coal->d.end_pass) coal->d.end_pass(coal->d.pass_ctx);
}

static uint32_t coal_tex_rg_slot(const vk_pass_coalesce_t *coal, uint32_t vtex, uint32_t gen,
                                 uint32_t *out_gen) {
    return p_vk_images_rg_slot(coal->d.tex, vtex, gen, coal_frame_n(coal), out_gen);
}

static void coal_resolve_tex(const vk_pass_coalesce_t *coal, uint32_t slot, uint32_t gen,
                             uint32_t *out_slot, uint32_t *out_gen) {
    p_vk_images_resolve_rg(coal->d.tex, coal->d.rg, slot, gen, coal_frame_n(coal), out_slot, out_gen);
}

static void coal_clear_deferred_state(vk_pass_coalesce_t *coal) {
    coal->deferred_open              = 0u;
    coal->open_pass.valid            = 0u;
    coal->open_pass.has_ext          = 0u;
    coal->last_pass_had_draws        = 0u;
    coal->last_pass_had_side_effects = 0u;
    coal->last_pass_extra_cnt        = 0u;
    coal->last_pass_color_phys       = 0u;
    coal->last_pass_depth_phys       = 0u;
    coal->last_pass_color_vtex       = 0u;
    coal->last_pass_depth_vtex       = 0u;
    bs_mem_zero(coal->mem, coal->last_pass_extra_vtex, sizeof(coal->last_pass_extra_vtex));
}

/* ============================================================================
 * Lifecycle & Narrow Queries
 * ============================================================================ */

vk_pass_coalesce_t *vk_pass_coalesce_create(const vk_pass_coalesce_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = deps->mem;
    vk_pass_coalesce_t *coal = (vk_pass_coalesce_t *)bs_mem_host_calloc(mem, 1u, sizeof(*coal));
    if (!coal) return NULL;
    coal->mem      = mem;
    coal->d        = *deps;
    return coal;
}

void vk_pass_coalesce_destroy(vk_pass_coalesce_t *coal) {
    if (!coal) return;
    bs_mem_host_free(coal->mem, coal);
}

int vk_pass_coalesce_is_deferred_open(const vk_pass_coalesce_t *coal) {
    return (coal && coal->deferred_open) ? 1 : 0;
}

int vk_pass_coalesce_is_mrt_sup_valid(const vk_pass_coalesce_t *coal) {
    return (coal && coal->mrt_sup.valid) ? 1 : 0;
}

void vk_pass_coalesce_get_stats(const vk_pass_coalesce_t *coal,
                                vk_pass_coalesce_stats_t *out) {
    if (!out) return;
    if (!coal) { bs_mem_zero(NULL, out, sizeof(*out)); return; }
    *out = coal->stats;
}

/* ============================================================================
 * Quiesce, Flush & Lifecycle Transitions
 * ============================================================================ */

void vk_pass_coalesce_quiesce(vk_pass_coalesce_t *coal, uint32_t flags) {
    if (!coal || flags == 0u) return;
    if ((flags & VK_PASS_QUIESCE_MRT) != 0u && coal->mrt_sup.valid) {
        vk_pass_coalesce_flush_mrt_sup(coal);
    }
    if ((flags & VK_PASS_QUIESCE_DEFERRED) != 0u && coal->deferred_open) {
        coal->stats.deferred_break_quiesce++;
        vk_pass_coalesce_break_deferred(coal);
    }
    if ((flags & VK_PASS_QUIESCE_CLEARS) != 0u &&
        coal->d.anvil_stream && coal->d.frame->stream_has_pending_clears(coal->d.anvil_stream)) {
        struct bs_core_cmd_enc *enc = coal_enc(coal);
        if (enc) coal->d.frame->stream_flush_clears(coal->d.anvil_stream, enc);
    }
}

static void coal_reset_live_color_map(vk_pass_coalesce_t *coal) {
    if (!coal || !coal->mrt_sup.map_non_identity) return;
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (enc && coal->d.rg && coal->d.pass_fusion && coal->d.pass_fusion->emit_color_attachment_map) {
        (void)coal->d.pass_fusion->emit_color_attachment_map(coal->d.rg, enc, 0u, NULL);
        coal->mrt_sup.map_non_identity = 0u;
    } else if (coal->deferred_open) {
        coal_end_pass(coal);
        coal_clear_deferred_state(coal);
        coal->mrt_sup.map_non_identity = 0u;
    }
}

void vk_pass_coalesce_flush_mrt_sup(vk_pass_coalesce_t *coal) {
    if (!coal) return;
    if (coal->mrt_sup.pending_end_pass) {
        coal_end_pass(coal);
        coal->mrt_sup.pending_end_pass = 0u;
        coal->mrt_sup.map_non_identity = 0u;
        coal_clear_deferred_state(coal);
    } else if (coal->deferred_open) {
        coal_reset_live_color_map(coal);
    }
    coal->mrt_sup.valid            = 0u;
    coal->mrt_sup.active_in_subset = 0u;
    coal->mrt_sup.standin_allowed  = 0u;
    coal->mrt_sup.map_non_identity = 0u;
}

void vk_pass_coalesce_break_deferred(vk_pass_coalesce_t *coal) {
    if (!coal) return;
    if (coal->deferred_open) {
        coal_end_pass(coal);
        coal_clear_deferred_state(coal);
        coal->mrt_sup.map_non_identity = 0u;
    }
}

void vk_pass_coalesce_clear_deferred(vk_pass_coalesce_t *coal) {
    if (!coal) return;
    coal_clear_deferred_state(coal);
}

static void coal_flush_nibbler_stats(vk_pass_coalesce_t *coal) {
    if (!coal || !coal->d.nibbler || bs_nibbler_get_mode(coal->d.nibbler) != BS_NIBBLER_CAPTURE) return;
    static const struct { const char *name; size_t off; } kCoalCnts[5] = {
        { "pass_coal_ok",     offsetof(vk_pass_coalesce_stats_t, deferred_coalesced) },
        { "pass_brk_unsafe",  offsetof(vk_pass_coalesce_stats_t, deferred_break_unsafe) },
        { "pass_brk_bar",     offsetof(vk_pass_coalesce_stats_t, deferred_break_barrier) },
        { "pass_brk_quiesce", offsetof(vk_pass_coalesce_stats_t, deferred_break_quiesce) },
        { "pass_mrt_ok",      offsetof(vk_pass_coalesce_stats_t, mrt_subset_coalesced) }
    };
    const uint8_t *cb = (const uint8_t *)&coal->stats;
    uint8_t *pb       = (uint8_t *)&coal->nib_prev_stats;
    for (uint32_t i = 0u; i < 5u; i++) {
        uint64_t cv = 0ull, pv = 0ull;
        (void)bs_mem_copy(NULL, &cv, sizeof(cv), cb + kCoalCnts[i].off, sizeof(cv));
        (void)bs_mem_copy(NULL, &pv, sizeof(pv), pb + kCoalCnts[i].off, sizeof(pv));
        if (cv > pv) {
            bs_nibbler_add_counter(coal->d.nibbler, "subsys.vk", kCoalCnts[i].name, cv - pv);
            (void)bs_mem_copy(NULL, pb + kCoalCnts[i].off, sizeof(cv), &cv, sizeof(cv));
        }
    }
}

void vk_pass_coalesce_on_end_frame(vk_pass_coalesce_t *coal) {
    if (!coal) return;
    coal_flush_nibbler_stats(coal);
    coal_clear_deferred_state(coal);
    coal->mrt_sup.valid            = 0u;
    coal->mrt_sup.pending_end_pass = 0u;
    coal->mrt_sup.active_in_subset = 0u;
    coal->mrt_sup.map_non_identity = 0u;
    coal->mrt_sup.standin_allowed  = 0u;
    uint64_t fn = coal_frame_n(coal);
    for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
        p_vk_images_release_transient_slot(coal->d.tex, coal->att_fb[i].st_slot, fn);
    }
    for (uint32_t i = 0u; i < coal->stage3d_cnt; i++) {
        p_vk_images_release_transient_slot(coal->d.tex, coal->stage3d[i].st_slot, fn);
    }
    coal->stage3d_cnt              = 0u;
    coal->att_fb_cnt               = 0u;
}

/* ============================================================================
 * MRT-Superset / Subset / Permutation Fusion via Anvil Pass Fusion Doorway
 * ============================================================================ */

static uint32_t coal_resolve_color_fmt(const vk_pass_coalesce_t *coal, uint32_t vtex, uint32_t hint_fmt) {
    if (hint_fmt != 0u && hint_fmt != 0xFFFFFFFFu) return hint_fmt;
    vk_tex_info_t ti;
    if (vtex != 0u && p_vk_images_get_info(coal->d.tex, vtex, &ti) && ti.pixel_format != 0u) {
        return ti.pixel_format;
    }
    return p_vk_images_swapchain_mtl_fmt(coal->d.tex);
}

static void coal_fill_depth_sig(const vk_pass_coalesce_t *coal, uint32_t vtex, uint32_t phys_slot,
                                uint32_t depth_load_action, bs_pass_sig_t *sig) {
    if (phys_slot == 0u) return;
    uint32_t mf = 252u;
    vk_tex_info_t dti;
    if (vtex != 0u && p_vk_images_get_info(coal->d.tex, vtex, &dti) && dti.pixel_format != 0u) {
        mf = dti.pixel_format;
    }
    int no_d = (depth_load_action & BS_CORE_DS_LOAD_NO_DEPTH) != 0u;
    int no_s = (depth_load_action & BS_CORE_DS_LOAD_NO_STENCIL) != 0u;
    sig->depth_fmt   = (!no_d && mf != 253u) ? (uint16_t)mf : 0u;
    sig->stencil_fmt = (!no_s && (mf == 253u || mf == 255u || mf == 260u)) ? (uint16_t)mf : 0u;
}

static void coal_fill_pass_ids(const vk_pass_coalesce_t *coal, const bs_core_pass_desc_t *bp,
                               bs_anvil_pass_ids_t *ids) {
    (void)bs_mem_zero(coal->mem, ids, sizeof(*ids));
    if (bp->color_tex_slot == 0u) {
        ids->color_is_drawable = 1u;
        ids->color_requested   = 1u;
    } else if (bp->color_tex_slot != 0xFFFFFFFFu) {
        ids->color_id        = p_vk_images_resolve_id(coal->d.tex, bp->color_tex_slot, bp->color_tex_gen);
        ids->color_requested = 1u;
    }
    if (bp->resolve_tex_slot != 0u) {
        ids->resolve_id        = p_vk_images_resolve_id(coal->d.tex, bp->resolve_tex_slot, bp->resolve_tex_gen);
        ids->resolve_requested = 1u;
    }
    if (bp->depth_tex_slot != 0u) {
        ids->depth_id        = p_vk_images_resolve_id(coal->d.tex, bp->depth_tex_slot, bp->depth_tex_gen);
        ids->depth_requested = 1u;
    }
    uint32_t ec = (bp->extra_color_count < BS_CORE_MAX_COLOR_ATTS)
                      ? bp->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    for (uint32_t ei = 0u; ei < ec; ei++) {
        if (bp->extra_colors[ei].tex_slot != 0u) {
            ids->extra_ids[ei]       = p_vk_images_resolve_id(coal->d.tex, bp->extra_colors[ei].tex_slot,
                                                              bp->extra_colors[ei].tex_gen);
            ids->extra_requested[ei] = 1u;
        }
        if (bp->extra_colors[ei].resolve_tex_slot != 0u) {
            ids->extra_resolve_ids[ei]       = p_vk_images_resolve_id(coal->d.tex,
                                                                      bp->extra_colors[ei].resolve_tex_slot,
                                                                      bp->extra_colors[ei].resolve_tex_gen);
            ids->extra_resolve_requested[ei] = 1u;
        }
    }
}

static int coal_build_cand_spec(const vk_pass_coalesce_t *coal, const vk_cmd_begin_pass_t *c,
                                const vk_pass_ops_decoded_t *ops, uint32_t ec,
                                bs_core_pass_desc_t *nd, bs_anvil_pass_ids_t *nids,
                                bs_pass_sig_t *nsig, vk_pass_coalesce_mrt_out_t *out) {
    (void)bs_mem_zero(coal->mem, nd, sizeof(*nd));
    (void)bs_mem_zero(coal->mem, nsig, sizeof(*nsig));
    (void)bs_mem_zero(coal->mem, out, sizeof(*out));
    nd->flags = c->mip_slice_flags;
    uint32_t sc = c->sample_count;
    if (c->color_slot != 0u) {
        uint32_t cs = 0u, cg = 0u;
        coal_resolve_tex(coal, c->color_slot, c->color_gen, &cs, &cg);
        nd->color_tex_slot = cs;
        nd->color_tex_gen  = cg;
        nd->load_action    = ops->color_load;
        nd->store_action   = ops->color_store;
        uint32_t fmt0      = coal_resolve_color_fmt(coal, c->color_slot, c->color_fmt);
        nsig->color_fmts[0] = (uint16_t)fmt0;
        out->color_fmt      = fmt0;
        if (sc == 0u) sc = p_vk_images_sample_count(coal->d.tex, c->color_slot);
    } else {
        nd->color_tex_slot = 0xFFFFFFFFu;
        out->color_fmt     = 0xFFFFFFFFu;
    }
    nd->extra_color_count = ec;
    out->extra_cnt        = ec;
    for (uint32_t ei = 0u; ei < ec; ei++) {
        uint32_t ev = c->extra_colors[ei].tex_slot;
        if (ev == 0u) continue;
        if (c->extra_colors[ei].resolve_tex_slot != 0u ||
            (c->extra_colors[ei].load_action & 3u) == BS_CORE_LOAD_CLEAR) {
            return 0;
        }
        uint32_t ps = 0u, pg = 0u;
        coal_resolve_tex(coal, ev, c->extra_colors[ei].tex_gen, &ps, &pg);
        nd->extra_colors[ei]          = c->extra_colors[ei];
        nd->extra_colors[ei].tex_slot = ps;
        nd->extra_colors[ei].tex_gen  = pg;
        uint32_t sa                   = c->extra_colors[ei].store_action;
        nd->extra_colors[ei].store_action =
            (sa & 0x10u) ? (sa & 0xFu) : ((sa == 0u) ? BS_CORE_STORE_STORE : (sa & 3u));
        uint32_t ef                  = coal_resolve_color_fmt(coal, ev, 0u);
        nsig->color_fmts[ei + 1u]    = (uint16_t)ef;
        out->extra_fmts[ei]          = ef;
        if (sc == 0u) sc = p_vk_images_sample_count(coal->d.tex, ev);
    }
    if (c->depth_slot != 0u) {
        uint32_t ds = 0u, dg = 0u;
        coal_resolve_tex(coal, c->depth_slot, c->depth_gen, &ds, &dg);
        nd->depth_tex_slot     = ds;
        nd->depth_tex_gen      = dg;
        nd->depth_load_action  = ops->depth_load |
                                 (c->stencil_pack & (BS_CORE_DS_LOAD_NO_STENCIL | BS_CORE_DS_LOAD_NO_DEPTH));
        nd->depth_store_action = ops->depth_store;
        if (ops->stencil_valid) {
            nd->depth_load_action  |= BS_CORE_DS_LOAD_STENCIL_VALID | (ops->stencil_load << 4);
            nd->depth_store_action |= BS_CORE_DS_LOAD_STENCIL_VALID | (ops->stencil_store << 4);
        }
        coal_fill_depth_sig(coal, c->depth_slot, ds, nd->depth_load_action, nsig);
        if (sc == 0u) sc = p_vk_images_sample_count(coal->d.tex, c->depth_slot);
    }
    if (sc == 0u) sc = 1u;
    nsig->valid        = 1u;
    nsig->sample_count = (uint8_t)sc;
    out->sample_count  = sc;
    coal_fill_pass_ids(coal, nd, nids);
    return 1;
}

int vk_pass_coalesce_try_mrt_subset(vk_pass_coalesce_t *coal,
                                    const vk_pass_coalesce_mrt_query_t *q,
                                    vk_pass_coalesce_mrt_out_t *out) {
    if (!coal || !q || !q->c || !q->psr || !out || !coal->mrt_sup.valid ||
        (!coal->deferred_open && !coal->mrt_sup.pending_end_pass) ||
        !coal->d.pass_fusion || !coal->d.pass_fusion->plan_pass_fusion ||
        !coal->d.pass_fusion->emit_color_attachment_map) {
        return 0;
    }
    const vk_cmd_begin_pass_t *c = q->c;
    vk_pass_ops_decoded_t ops;
    vk_cmd_decode_pass_ops(c, &ops);
    uint32_t ec = (c->extra_color_count < BS_CORE_MAX_COLOR_ATTS)
                      ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    while (ec > 0u && c->extra_colors[ec - 1u].tex_slot == 0u) ec--;
    int pend_clrs = (coal->d.anvil_stream && coal->d.frame &&
                     coal->d.frame->stream_has_pending_clears &&
                     coal->d.frame->stream_has_pending_clears(coal->d.anvil_stream)) ? 1 : 0;
    if (pend_clrs || q->post_clr_mask != 0u || q->psr->pass_has_u8_widen || q->psr->pass_has_prescan_comp ||
        q->psr->pass_frag_barrier_cnt > 0u || q->psr->pass_has_set_locs || q->psr->pass_has_sample_locs ||
        q->psr->pass_uses_occ_query || (c->color_slot == 0u && ec == 0u) ||
        c->resolve_slot != 0u || c->depth_resolve_slot != 0u || c->layer_count > 1u ||
        ops.any_clears || q->vw != coal->mrt_sup.w || q->vh != coal->mrt_sup.h) {
        coal->stats.mrt_subset_reject_shape++;
        return 0;
    }
    bs_core_pass_desc_t nd;
    bs_anvil_pass_ids_t nids;
    bs_pass_sig_t nsig;
    if (!coal_build_cand_spec(coal, c, &ops, ec, &nd, &nids, &nsig, out)) {
        coal->stats.mrt_subset_reject_shape++;
        return 0;
    }
    bs_anvil_pass_spec_t open_sp = {
        &coal->mrt_sup.sig, &coal->mrt_sup.bp,
        coal->mrt_sup.has_ext ? &coal->mrt_sup.ext : NULL, &coal->mrt_sup.ids
    };
    bs_anvil_pass_spec_t next_sp = { &nsig, &nd, NULL, &nids };
    bs_anvil_fusion_plan_t plan;
    int fkind = coal->d.pass_fusion->plan_pass_fusion(coal->d.rg, &open_sp, &next_sp,
                                                      BS_ANVIL_FUSE_LIVE_ENCODER, &plan);
    if (fkind != BS_ANVIL_FUSE_SUBSET && fkind != BS_ANVIL_FUSE_EXACT) {
        coal->stats.mrt_subset_reject_shape++;
        return 0;
    }
    uint32_t sup[BS_CORE_MAX_COLOR_ATTS + 1u];
    uint32_t cnt = 0u;
    sup[cnt++] = coal->mrt_sup.color_log_slot;
    sup[cnt++] = coal->mrt_sup.depth_log_slot;
    for (uint32_t ei = 0u; ei < coal->mrt_sup.extra_cnt && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        sup[cnt++] = coal->mrt_sup.extra_log_slots[ei];
    }
    if (!vk_cmd_liveness_can_coalesce_mrt_subset(coal->d.liveness, q->base,
                                                 q->after_off, q->byte_len,
                                                 coal->d.strict_sync, sup, cnt)) {
        coal->stats.mrt_subset_reject_live++;
        return 0;
    }
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (!enc) {
        coal->stats.mrt_subset_reject_shape++;
        return 0;
    }
    if (plan.needs_color_map) {
        (void)coal->d.pass_fusion->emit_color_attachment_map(coal->d.rg, enc,
                                                             plan.map_count, plan.logical_to_physical);
        coal->mrt_sup.map_non_identity = 1u;
    } else if (coal->mrt_sup.map_non_identity) {
        (void)coal->d.pass_fusion->emit_color_attachment_map(coal->d.rg, enc, 0u, NULL);
        coal->mrt_sup.map_non_identity = 0u;
    }
    out->flex_map_active = plan.needs_color_map ? 1u : 0u;
    out->map_count       = plan.map_count;
    (void)bs_mem_copy(coal->mem, out->l2p, sizeof(out->l2p),
                      plan.logical_to_physical, sizeof(plan.logical_to_physical));
    coal->mrt_sup.pending_end_pass = 0u;
    coal->mrt_sup.active_in_subset = plan.needs_color_map ? 1u : 0u;
    coal->stats.mrt_subset_coalesced++;
    return 1;
}

void vk_pass_coalesce_record_mrt_sup(vk_pass_coalesce_t *coal,
                                     const vk_pass_coalesce_mrt_rec_t *r) {
    if (!coal || !r || !r->c || !r->bp || !r->ext || !r->ext->support_color_attachment_map ||
        !r->extra_vtex_slots || !r->extra_log_slots || !r->extra_fmts) {
        return;
    }
    const bs_core_pass_desc_t *bp = r->bp;
    if (bp->extra_color_count == 0u || bp->color_tex_slot == 0xFFFFFFFFu ||
        bp->resolve_tex_slot != 0u || r->dyn_extra_res_cnt > 0u) return;
    bs_pass_sig_t sig;
    (void)bs_mem_zero(coal->mem, &sig, sizeof(sig));
    sig.valid        = 1u;
    sig.sample_count = (uint8_t)(r->pass_sample_count ? r->pass_sample_count : 1u);
    sig.color_fmts[0] = (uint16_t)coal_resolve_color_fmt(coal, r->c->color_slot, r->color_fmt);
    coal_fill_depth_sig(coal, r->c->depth_slot, bp->depth_tex_slot, bp->depth_load_action, &sig);
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].resolve_tex_slot != 0u) return;
        uint32_t les_rg = r->extra_log_slots[ei];
        if (!p_vk_images_slot_is_rg_managed(les_rg)) return;
        uint32_t ef = r->extra_fmts[ei];
        if (ef == 0u) {
            bs_anvil_tex_info_t lti = {0};
            coal->d.frame->get_tex_info(coal->d.rg, les_rg, &lti);
            ef = lti.fmt;
        }
        if (ef == 0u) return;
        coal->mrt_sup.extra_log_slots[ei] = r->extra_vtex_slots[ei];
        sig.color_fmts[ei + 1u]           = (uint16_t)ef;
    }
    coal->mrt_sup.valid            = 1u;
    coal->mrt_sup.pending_end_pass = 0u;
    coal->mrt_sup.active_in_subset = 0u;
    coal->mrt_sup.map_non_identity = 0u;
    coal->mrt_sup.has_ext          = 1u;
    coal->mrt_sup.color_log_slot   = r->c->color_slot;
    coal->mrt_sup.depth_log_slot   = r->c->depth_slot;
    coal->mrt_sup.w                = r->vw;
    coal->mrt_sup.h                = r->vh;
    coal->mrt_sup.extra_cnt        = bp->extra_color_count;
    coal->mrt_sup.standin_allowed  = r->standin_allowed ? 1u : 0u;
    coal->mrt_sup.bp               = *bp;
    coal->mrt_sup.ext              = *r->ext;
    coal->mrt_sup.sig              = sig;
    coal_fill_pass_ids(coal, bp, &coal->mrt_sup.ids);
}

uint8_t vk_pass_coalesce_mrt_sup_standin_allowed(const vk_pass_coalesce_t *coal) {
    return (coal && coal->mrt_sup.valid && coal->mrt_sup.standin_allowed) ? 1u : 0u;
}

typedef struct coal_standin_att {
    uint32_t vtex;
    uint8_t  escapes;
    uint8_t  rebuilt;
} coal_standin_att_t;

static void coal_standin_push(coal_standin_att_t *arr, uint32_t *cnt, uint32_t cap,
                              uint32_t vtex, int escapes, int rebuilt) {
    if (vtex == 0u || *cnt >= cap) return;
    arr[(*cnt)++] = (coal_standin_att_t){ vtex, escapes ? 1u : 0u, rebuilt ? 1u : 0u };
}

static int coal_store_escapes(uint32_t st) { return (st == BS_CORE_STORE_STORE || st == 3u) ? 1 : 0; }
static int coal_load_rebuilds(uint32_t ld) { return (ld == BS_CORE_LOAD_CLEAR || ld == BS_CORE_LOAD_DONT_CARE) ? 1 : 0; }

uint8_t vk_pass_coalesce_eval_standin_safe(vk_pass_coalesce_t *coal,
                                           const vk_pass_coalesce_standin_ctx_t *sc) {
    if (!coal || !sc || !sc->c || !sc->bp || !sc->psr || !coal->d.tex) return 0u;
    const vk_cmd_begin_pass_t *c  = sc->c;
    const bs_core_pass_desc_t *bp = sc->bp;
    vk_pass_ops_decoded_t ops;
    vk_cmd_decode_pass_ops(c, &ops);

    coal_standin_att_t atts[BS_CORE_MAX_COLOR_ATTS * 2u + 4u];
    uint32_t n = 0u, cap = (uint32_t)(sizeof(atts) / sizeof(atts[0]));
    if (bp->color_tex_slot != 0xFFFFFFFFu) {
        uint32_t cv = c->color_slot ? c->color_slot : bp->color_tex_slot;
        int creb = coal_load_rebuilds(bp->load_action & 3u) || ((sc->clr_mask & 1u) != 0u) ||
                   (c->color_slot != 0u && (ops.color_clears || ops.color_load == BS_CORE_LOAD_DONT_CARE));
        coal_standin_push(atts, &n, cap, cv, coal_store_escapes(bp->store_action), creb);
    }
    coal_standin_push(atts, &n, cap, c->resolve_slot, 1, 1);

    uint32_t ec = (bp->extra_color_count < BS_CORE_MAX_COLOR_ATTS)
                      ? bp->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    for (uint32_t ei = 0u; ei < ec; ei++) {
        if (bp->extra_colors[ei].tex_slot != 0u) {
            uint32_t ev = (sc->extra_vtex_slots && sc->extra_vtex_slots[ei])
                              ? sc->extra_vtex_slots[ei] : c->extra_colors[ei].tex_slot;
            int ereb = coal_load_rebuilds(bp->extra_colors[ei].load_action & 3u) ||
                       coal_load_rebuilds(c->extra_colors[ei].load_action & 3u) ||
                       ((sc->clr_mask & (1u << (ei + 1u))) != 0u);
            coal_standin_push(atts, &n, cap, ev, coal_store_escapes(bp->extra_colors[ei].store_action), ereb);
        }
        coal_standin_push(atts, &n, cap, c->extra_colors[ei].resolve_tex_slot, 1, 1);
    }
    if (bp->depth_tex_slot != 0u) {
        uint32_t dv = c->depth_slot ? c->depth_slot : bp->depth_tex_slot;
        int d_esc = coal_store_escapes(bp->depth_store_action & 3u) ||
                    (((bp->depth_store_action & BS_CORE_DS_LOAD_STENCIL_VALID) != 0u) &&
                     coal_store_escapes((bp->depth_store_action >> 4) & 3u));
        int d_reb = coal_load_rebuilds(bp->depth_load_action & 3u) ||
                    (c->depth_slot != 0u && (ops.depth_clears || ops.depth_load == BS_CORE_LOAD_DONT_CARE));
        int s_reb = (((bp->depth_load_action & BS_CORE_DS_LOAD_STENCIL_VALID) != 0u) &&
                     coal_load_rebuilds((bp->depth_load_action >> 4) & 3u)) ||
                    (c->depth_slot != 0u && ops.stencil_valid &&
                     (ops.stencil_clears || ops.stencil_load == BS_CORE_LOAD_DONT_CARE));
        int no_d  = (bp->depth_load_action & BS_CORE_DS_LOAD_NO_DEPTH) != 0u;
        coal_standin_push(atts, &n, cap, dv, d_esc, no_d ? s_reb : d_reb);
    }
    coal_standin_push(atts, &n, cap, c->depth_resolve_slot, 1, 1);

    uint8_t allow = (!sc->is_attachmentless && !sc->psr->pass_has_side_effects &&
                     !sc->psr->pass_uses_occ_query) ? 1u : 0u;
    uint32_t has_escape = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (!atts[i].escapes) continue;
        has_escape = 1u;
        if (allow && !p_vk_images_is_recurring_rt(coal->d.tex, atts[i].vtex, sc->flip_seq)) allow = 0u;
    }
    if (!has_escape) allow = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (atts[i].rebuilt) p_vk_images_note_rt_pass(coal->d.tex, atts[i].vtex, sc->flip_seq, 1);
    }
    return allow;
}

/* ============================================================================
 * TBDR Load/Store/Depth Elision & Memoryless Attachment Demotion
 * ============================================================================ */

static void coal_demote_tex_ref(vk_pass_coalesce_t *coal, uint32_t vslot, uint32_t vgen,
                                uint32_t *io_pslot, uint32_t *io_pgen,
                                uint32_t *io_rg, uint32_t *io_rg_gen) {
    if (!p_vk_images_demote_memoryless(coal->d.tex, vslot)) return;
    if (io_rg) {
        uint32_t rgen = vgen;
        *io_rg = coal_tex_rg_slot(coal, vslot, vgen, io_rg_gen ? io_rg_gen : &rgen);
    }
    coal_resolve_tex(coal, vslot, vgen, io_pslot, io_pgen);
}

static void coal_update_att_memless(vk_pass_coalesce_t *coal, uint32_t vslot, uint32_t vgen,
                                    uint32_t *io_pslot, uint32_t *io_pgen,
                                    uint32_t *io_rg, uint32_t *io_rg_gen, int needs_vram) {
    int is_ml = (io_rg && p_vk_images_slot_is_rg_managed(*io_rg) &&
                 coal->d.frame->tex_is_memoryless(coal->d.rg, *io_rg)) ? 1 : 0;
    if (needs_vram) {
        if (is_ml) coal_demote_tex_ref(coal, vslot, vgen, io_pslot, io_pgen, io_rg, io_rg_gen);
        else       p_vk_images_note_pass_use(coal->d.tex, vslot, 0);
        return;
    }
    if (!is_ml && p_vk_images_try_promote_memless(coal->d.tex, vslot)) {
        if (io_rg) {
            uint32_t rgen = vgen;
            *io_rg = coal_tex_rg_slot(coal, vslot, vgen, io_rg_gen ? io_rg_gen : &rgen);
        }
        coal_resolve_tex(coal, vslot, vgen, io_pslot, io_pgen);
    }
    p_vk_images_note_pass_use(coal->d.tex, vslot, 1);
}

static void coal_demote_memoryless_bp(vk_pass_coalesce_t *coal, vk_pass_coalesce_tbdr_ctx_t *tctx,
                                      int force_store, int c0_used, int d_dead, int c0_dead,
                                      uint32_t extra_dead_mask) {
    const vk_cmd_begin_pass_t *c = tctx->c;
    bs_core_pass_desc_t *bp = tctx->bp;
    if (c->resolve_slot != 0u && bp->resolve_tex_slot != 0u) {
        coal_demote_tex_ref(coal, c->resolve_slot, c->resolve_gen,
                            &bp->resolve_tex_slot, &bp->resolve_tex_gen, NULL, NULL);
    }
    if (c->depth_resolve_slot != 0u && tctx->pend_ext &&
        tctx->pend_ext->depth_resolve_tex_slot != 0u &&
        tctx->pend_ext->depth_resolve_tex_slot != VK_INT_RESOLVE_TMP_TEX) {
        coal_demote_tex_ref(coal, c->depth_resolve_slot, c->depth_resolve_gen,
                            &tctx->pend_ext->depth_resolve_tex_slot,
                            &tctx->pend_ext->depth_resolve_tex_gen, NULL, NULL);
    }
    if (c->color_slot != 0u && bp->color_tex_slot != 0xFFFFFFFFu) {
        int live_c0 = ((bp->store_action & 3u) == BS_CORE_STORE_STORE && !c0_dead &&
                       !(bp->resolve_tex_slot != 0u && !c0_used));
        int need_vram = (force_store || (bp->load_action & 3u) == BS_CORE_LOAD_LOAD || live_c0) ? 1 : 0;
        coal_update_att_memless(coal, c->color_slot, c->color_gen,
                                &bp->color_tex_slot, &bp->color_tex_gen,
                                tctx->io_c0_rg, tctx->io_c0_rg_gen, need_vram);
    }
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (c->extra_colors[ei].resolve_tex_slot != 0u && bp->extra_colors[ei].resolve_tex_slot != 0u) {
            coal_demote_tex_ref(coal, c->extra_colors[ei].resolve_tex_slot,
                                c->extra_colors[ei].resolve_tex_gen,
                                &bp->extra_colors[ei].resolve_tex_slot,
                                &bp->extra_colors[ei].resolve_tex_gen, NULL, NULL);
        }
        uint32_t es = tctx->extra_vtex_slots[ei];
        if (es == 0u) continue;
        int live_e = ((bp->extra_colors[ei].store_action & 3u) == BS_CORE_STORE_STORE &&
                      !(extra_dead_mask & (1u << ei)));
        int need_vram = (force_store || (bp->extra_colors[ei].load_action & 3u) == BS_CORE_LOAD_LOAD || live_e) ? 1 : 0;
        coal_update_att_memless(coal, es, c->extra_colors[ei].tex_gen,
                                &bp->extra_colors[ei].tex_slot, &bp->extra_colors[ei].tex_gen,
                                &tctx->io_extra_log_slots[ei], NULL, need_vram);
    }
    if (c->depth_slot != 0u && bp->depth_tex_slot != 0u) {
        int sld = ((bp->depth_load_action & 0x100u) != 0u && (((bp->depth_load_action >> 4) & 3u) == BS_CORE_LOAD_LOAD));
        int sst = ((bp->depth_store_action & 0x100u) != 0u && (((bp->depth_store_action >> 4) & 3u) == BS_CORE_STORE_STORE));
        int live_d = (((bp->depth_store_action & 3u) == BS_CORE_STORE_STORE || sst) && !d_dead);
        int need_vram = (force_store || (bp->depth_load_action & 3u) == BS_CORE_LOAD_LOAD || sld || live_d) ? 1 : 0;
        coal_update_att_memless(coal, c->depth_slot, c->depth_gen,
                                &bp->depth_tex_slot, &bp->depth_tex_gen,
                                tctx->io_d_rg, tctx->io_d_rg_gen, need_vram);
    }
}

int vk_pass_coalesce_prepare_ds_resolve(vk_pass_coalesce_t *coal,
                                        const vk_cmd_begin_pass_t *c,
                                        bs_core_pass_ext_t *pend_ext,
                                        uint32_t *out_tmp_slot, uint32_t *out_tmp_gen) {
    if (!coal || !c || !pend_ext || c->depth_resolve_slot == 0u) return 0;
    vk_tex_info_t dti, rti;
    int has_d = (c->depth_slot != 0u) && p_vk_images_get_info(coal->d.tex, c->depth_slot, &dti);
    int has_r = p_vk_images_get_info(coal->d.tex, c->depth_resolve_slot, &rti);
    if (has_d && has_r && dti.pixel_format == 260u &&
        (rti.pixel_format == 252u || rti.pixel_format == 253u)) {
        if (coal->deferred_open) vk_pass_coalesce_break_deferred(coal);
        p_vk_images_demote_memoryless(coal->d.tex, c->depth_resolve_slot);
        uint32_t rmip = c->depth_resolve_mip_slc & 0xFu;
        uint32_t rw = (rti.width  >> rmip) ? (rti.width  >> rmip) : 1u;
        uint32_t rh = (rti.height >> rmip) ? (rti.height >> rmip) : 1u;
        uint32_t ts = 0u, tg = 0u;
        if (p_vk_images_ensure_resolve_tmp(coal->d.tex, rw, rh, 260u, coal_frame_n(coal), &ts, &tg)) {
            pend_ext->depth_resolve_tex_slot = ts;
            pend_ext->depth_resolve_tex_gen  = tg;
            pend_ext->depth_resolve_mode     = c->depth_resolve_mode;
            pend_ext->stencil_resolve_mode   = c->stencil_resolve_mode;
            pend_ext->depth_resolve_level    = 0u;
            pend_ext->depth_resolve_slice    = 0u;
            if (out_tmp_slot) *out_tmp_slot = ts;
            if (out_tmp_gen)  *out_tmp_gen  = tg;
            return 1;
        }
    }
    uint32_t dr_ps = 0u, dr_pg = 0u;
    coal_resolve_tex(coal, c->depth_resolve_slot, c->depth_resolve_gen, &dr_ps, &dr_pg);
    if (dr_ps != 0u) {
        pend_ext->depth_resolve_tex_slot = dr_ps;
        pend_ext->depth_resolve_tex_gen  = dr_pg;
        pend_ext->depth_resolve_mode     = c->depth_resolve_mode;
        pend_ext->stencil_resolve_mode   = c->stencil_resolve_mode;
        pend_ext->depth_resolve_level    = c->depth_resolve_mip_slc & 0xFu;
        pend_ext->depth_resolve_slice    = (c->depth_resolve_mip_slc >> 4) & 0xFFFu;
    }
    return 0;
}

int vk_pass_coalesce_has_stage(const vk_pass_coalesce_t *coal) {
    return (coal && (coal->stage3d_cnt > 0u || coal->att_fb_cnt > 0u)) ? 1 : 0;
}

void vk_pass_coalesce_remap_fb_slot(const vk_pass_coalesce_t *coal,
                                    uint32_t *io_pslot, uint32_t *io_pgen) {
    if (!coal || !io_pslot || !io_pgen || *io_pslot == 0u) return;
    for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
        if (coal->att_fb[i].orig_phys == *io_pslot) {
            *io_pslot = coal->att_fb[i].st_slot;
            *io_pgen  = coal->att_fb[i].st_gen;
            return;
        }
    }
}

static void coal_emit_fb_t2t(vk_pass_coalesce_t *coal,
                             uint32_t src_slot, uint32_t src_gen,
                             uint32_t dst_slot, uint32_t dst_gen,
                             uint8_t has_rect, uint32_t rx, uint32_t ry,
                             uint32_t rw, uint32_t rh, uint32_t est_kb) {
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (!enc || !coal->d.rg || !coal->d.frame) return;
    uint64_t t0 = bs_nibbler_station_begin(coal->d.nibbler);
    int use_rect = (has_rect && rw > 0u && rh > 0u) ? 1 : 0;
    bs_core_blit_copy_t cp = {
        .copy_kind  = 3u,
        .src_slot   = src_slot,
        .src_gen    = src_gen,
        .dst_slot   = dst_slot,
        .dst_gen    = dst_gen,
        .src_offset = use_rect ? ((ry << 16) | (rx & 0xFFFFu)) : 0u,
        .dst_offset = use_rect ? ((ry << 16) | (rx & 0xFFFFu)) : 0u,
        .width      = use_rect ? rw : 0u,
        .height     = use_rect ? rh : 0u,
        .reserved   = use_rect ? BS_CORE_T2T_PACK(0u, 0u, 0u, 0u) : 0u,
    };
    (void)vk_mtl_emit_blit(coal->d.frame, coal->d.rg, p_vk_images_resolve_id_cb, coal->d.tex,
                           enc, &cp, (bs_buf_id){ 0ull }, (bs_buf_id){ 0ull });
    bs_nibbler_add_counter(coal->d.nibbler, "subsys.vk", "fb_bounces", 1ull);
    if (est_kb > 0u) bs_nibbler_add_counter(coal->d.nibbler, "subsys.vk", "fb_bounce_kb", (uint64_t)est_kb);
    bs_nibbler_station_end(coal->d.nibbler, "subsys.vk", "vk_fb_bounce", 2000u, t0, src_slot, est_kb, __func__);
}

static int coal_is_stage3d_slot(const vk_pass_coalesce_t *coal, uint32_t ps) {
    for (uint32_t i = 0u; i < coal->stage3d_cnt; i++) {
        if (coal->stage3d[i].st_slot == ps) return 1;
    }
    return 0;
}

static int coal_fb_is_sampled(const vk_pass_coalesce_t *coal, const vk_pass_scan_result_t *psr,
                              uint32_t vtex, uint32_t orig_ps) {
    if (!coal || !psr || vtex == 0u || orig_ps == 0u || orig_ps == 0xFFFFFFFFu ||
        orig_ps == VK_INT_RT_OFFSCREEN || orig_ps == VK_INT_DEPTH_OFFSCREEN ||
        coal_is_stage3d_slot(coal, orig_ps)) {
        return 0;
    }
    if (vk_pass_hazards_mask_test(&psr->pass_read_tex, orig_ps)) return 1;
    uint32_t root_vt = p_vk_images_root_image(coal->d.tex, vtex);
    uint32_t root_ps = (root_vt != 0u) ? p_vk_images_peek_phys_rg(coal->d.tex, coal->d.rg, root_vt) : 0u;
    return (root_ps != 0u && vk_pass_hazards_mask_test(&psr->pass_read_tex, root_ps)) ? 1 : 0;
}

static int coal_fb_tex_type_layers(const vk_pass_coalesce_t *coal, uint32_t cv,
                                   const vk_tex_info_t *ti, uint32_t *out_type, uint32_t *out_layers) {
    static const uint8_t kTkToType[11] = {
        [BS_CORE_TK_NONE]        = 0xFFu,
        [BS_CORE_TK_1D]          = 0xFEu,
        [BS_CORE_TK_1D_ARRAY]    = 0xFEu,
        [BS_CORE_TK_2D]          = 0u,
        [BS_CORE_TK_2D_ARRAY]    = 1u,
        [BS_CORE_TK_2D_MS]       = 0u,
        [BS_CORE_TK_CUBE]        = 2u,
        [BS_CORE_TK_CUBE_ARRAY]  = 2u,
        [BS_CORE_TK_3D]          = 3u,
        [BS_CORE_TK_2D_MS_ARRAY] = 1u,
        [BS_CORE_TK_BUF]         = 0xFEu,
    };
    uint8_t tk = p_vk_images_tex_kind(coal->d.tex, cv, 0u);
    uint8_t tt = (tk < 11u) ? kTkToType[tk] : 0xFEu;
    if (tt == 0xFEu) return 0;
    if (tt == 0xFFu) {
        uint32_t ly = ti->array_layers ? (uint32_t)ti->array_layers : 1u;
        if (ti->is_3d) { *out_type = 3u; *out_layers = ti->depth ? (uint32_t)ti->depth : 1u; return 1; }
        *out_type = (ti->sample_count > 1u) ? ((ly > 1u) ? 1u : 0u)
                  : ti->is_cube ? 2u : ((ly > 1u) ? 1u : 0u);
        *out_layers = ly;
        return 1;
    }
    *out_type = tt;
    if (tk == BS_CORE_TK_2D || tk == BS_CORE_TK_2D_MS) *out_layers = 1u;
    else if (tk == BS_CORE_TK_CUBE) *out_layers = 6u;
    else if (tk == BS_CORE_TK_CUBE_ARRAY) *out_layers = (ti->array_layers >= 6u) ? (uint32_t)ti->array_layers : 6u;
    else if (tk == BS_CORE_TK_3D) *out_layers = ti->depth ? (uint32_t)ti->depth : 1u;
    else *out_layers = ti->array_layers ? (uint32_t)ti->array_layers : 1u;
    return 1;
}

typedef struct coal_fb_cand {
    uint32_t  vtex, vgen;
    uint32_t  orig_ps, orig_pg;
    uint32_t *io_pslot, *io_pgen;
    uint32_t *io_load;
    uint32_t  mip_slice_flags;
    float     clear_rgba[4];
    uint8_t   is_depth;
    uint8_t   is_clr;
    uint8_t   need_load;
    uint8_t   want_store;
} coal_fb_cand_t;

static void coal_fb_clear_att_orig(vk_pass_coalesce_t *coal, const bs_core_pass_desc_t *bp,
                                   const coal_fb_cand_t *cd, uint32_t layer_cnt) {
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (!enc || !coal->d.rg || !coal->d.frame) return;
    bs_core_pass_desc_t cbp;
    bs_mem_zero(coal->mem, &cbp, sizeof(cbp));
    if (cd->is_depth) {
        cbp.color_tex_slot     = 0xFFFFFFFFu;
        cbp.depth_tex_slot     = cd->orig_ps;
        cbp.depth_tex_gen      = cd->orig_pg;
        cbp.depth_load_action  = bp->depth_load_action;
        cbp.depth_store_action = (bp->depth_store_action & BS_CORE_DS_LOAD_STENCIL_VALID)
            ? (BS_CORE_DS_LOAD_STENCIL_VALID | (BS_CORE_STORE_STORE << 4) | BS_CORE_STORE_STORE)
            : BS_CORE_STORE_STORE;
        cbp.clear_depth        = bp->clear_depth;
        cbp.flags              = cd->mip_slice_flags;
    } else {
        cbp.color_tex_slot     = cd->orig_ps;
        cbp.color_tex_gen      = cd->orig_pg;
        cbp.load_action        = BS_CORE_LOAD_CLEAR;
        cbp.store_action       = BS_CORE_STORE_STORE;
        cbp.flags              = cd->mip_slice_flags;
        bs_mem_copy(coal->mem, cbp.clear_rgba, sizeof(cbp.clear_rgba), cd->clear_rgba, sizeof(cd->clear_rgba));
    }
    bs_core_pass_ext_t cext;
    bs_mem_zero(coal->mem, &cext, sizeof(cext));
    cext.render_target_array_length = (layer_cnt > 1u) ? layer_cnt : 0u;
    if (vk_mtl_emit_pass(coal->d.frame, coal->d.rg, p_vk_images_resolve_id_cb, coal->d.tex,
                         enc, &cbp, (layer_cnt > 1u) ? &cext : NULL,
                         (bs_buf_id){ 0ull }, (bs_rate_map_id){ 0ull })) {
        coal->d.frame->emit_end_pass(coal->d.rg, enc);
    }
}

static uint32_t coal_fb_collect_cands(const vk_pass_coalesce_t *coal, const vk_cmd_begin_pass_t *c,
                                      const vk_pass_scan_result_t *psr, bs_core_pass_desc_t *bp,
                                      const uint32_t extra_vtex_slots[BS_CORE_MAX_COLOR_ATTS - 1u],
                                      coal_fb_cand_t out[BS_CORE_MAX_COLOR_ATTS + 1u]) {
    uint32_t n = 0u;
    if (coal_fb_is_sampled(coal, psr, c->color_slot, bp->color_tex_slot)) {
        uint32_t ld = bp->load_action & 3u;
        coal_fb_cand_t *cd = &out[n++];
        bs_mem_zero(coal->mem, cd, sizeof(*cd));
        cd->vtex = c->color_slot; cd->vgen = c->color_gen;
        cd->orig_ps = bp->color_tex_slot; cd->orig_pg = bp->color_tex_gen;
        cd->io_pslot = &bp->color_tex_slot; cd->io_pgen = &bp->color_tex_gen;
        cd->io_load = &bp->load_action; cd->mip_slice_flags = bp->flags & 0xFFFFu;
        bs_mem_copy(coal->mem, cd->clear_rgba, sizeof(cd->clear_rgba), bp->clear_rgba, sizeof(cd->clear_rgba));
        cd->is_clr = (ld == BS_CORE_LOAD_CLEAR) ? 1u : 0u;
        cd->need_load = (ld == BS_CORE_LOAD_LOAD) ? 1u : 0u;
        cd->want_store = ((bp->store_action & 3u) == BS_CORE_STORE_STORE) ? 1u : 0u;
    }
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        uint32_t ev = extra_vtex_slots ? extra_vtex_slots[ei] : 0u;
        if (!coal_fb_is_sampled(coal, psr, ev, bp->extra_colors[ei].tex_slot)) continue;
        uint32_t ld = bp->extra_colors[ei].load_action & 3u;
        coal_fb_cand_t *cd = &out[n++];
        bs_mem_zero(coal->mem, cd, sizeof(*cd));
        cd->vtex = ev; cd->vgen = c->extra_colors[ei].tex_gen;
        cd->orig_ps = bp->extra_colors[ei].tex_slot; cd->orig_pg = bp->extra_colors[ei].tex_gen;
        cd->io_pslot = &bp->extra_colors[ei].tex_slot; cd->io_pgen = &bp->extra_colors[ei].tex_gen;
        cd->io_load = &bp->extra_colors[ei].load_action;
        cd->mip_slice_flags = (bp->extra_colors[ei].level & 0xFu) | ((bp->extra_colors[ei].slice & 0xFFFu) << 4);
        bs_mem_copy(coal->mem, cd->clear_rgba, sizeof(cd->clear_rgba),
                    bp->extra_colors[ei].clear_rgba, sizeof(cd->clear_rgba));
        cd->is_clr = (ld == BS_CORE_LOAD_CLEAR) ? 1u : 0u;
        cd->need_load = (ld == BS_CORE_LOAD_LOAD) ? 1u : 0u;
        cd->want_store = ((bp->extra_colors[ei].store_action & 3u) == BS_CORE_STORE_STORE) ? 1u : 0u;
    }
    if (coal_fb_is_sampled(coal, psr, c->depth_slot, bp->depth_tex_slot)) {
        uint32_t d_ld = bp->depth_load_action & 3u;
        int      s_ok = (bp->depth_load_action & BS_CORE_DS_LOAD_STENCIL_VALID) ? 1 : 0;
        uint32_t s_ld = s_ok ? ((bp->depth_load_action >> 4) & 3u) : d_ld;
        int      is_c = (d_ld == BS_CORE_LOAD_CLEAR || s_ld == BS_CORE_LOAD_CLEAR);
        if (psr->pass_writes_depth || is_c || psr->pass_has_clear_att) {
            uint32_t d_st = bp->depth_store_action & 3u;
            uint32_t s_st = (bp->depth_store_action & BS_CORE_DS_LOAD_STENCIL_VALID)
                                ? ((bp->depth_store_action >> 4) & 3u) : d_st;
            coal_fb_cand_t *cd = &out[n++];
            bs_mem_zero(coal->mem, cd, sizeof(*cd));
            cd->vtex = c->depth_slot; cd->vgen = c->depth_gen;
            cd->orig_ps = bp->depth_tex_slot; cd->orig_pg = bp->depth_tex_gen;
            cd->io_pslot = &bp->depth_tex_slot; cd->io_pgen = &bp->depth_tex_gen;
            cd->io_load = &bp->depth_load_action; cd->mip_slice_flags = bp->flags & 0xFFFF0000u;
            cd->is_depth = 1u;
            cd->is_clr = is_c ? 1u : 0u;
            cd->need_load = (d_ld == BS_CORE_LOAD_LOAD || s_ld == BS_CORE_LOAD_LOAD) ? 1u : 0u;
            cd->want_store = (d_st == BS_CORE_STORE_STORE || s_st == BS_CORE_STORE_STORE) ? 1u : 0u;
        }
    }
    return n;
}

static void coal_fb_convert_clear_to_load(coal_fb_cand_t *cd) {
    if (!cd->is_depth) {
        *cd->io_load = (*cd->io_load & ~3u) | BS_CORE_LOAD_LOAD;
        return;
    }
    if ((*cd->io_load & 3u) == BS_CORE_LOAD_CLEAR) {
        *cd->io_load = (*cd->io_load & ~3u) | BS_CORE_LOAD_LOAD;
    }
    if ((*cd->io_load & BS_CORE_DS_LOAD_STENCIL_VALID) && (((*cd->io_load >> 4) & 3u) == BS_CORE_LOAD_CLEAR)) {
        *cd->io_load = (*cd->io_load & ~(3u << 4)) | (BS_CORE_LOAD_LOAD << 4);
    }
}

static int coal_fb_find_staged(const vk_pass_coalesce_t *coal, uint32_t orig_ps) {
    for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
        if (coal->att_fb[i].orig_phys == orig_ps) return (int)i;
    }
    return -1;
}

void vk_pass_coalesce_stage_fb_begin(vk_pass_coalesce_t *coal,
                                     const vk_cmd_begin_pass_t *c,
                                     const vk_pass_scan_result_t *psr,
                                     bs_core_pass_desc_t *bp,
                                     const uint32_t extra_vtex_slots[BS_CORE_MAX_COLOR_ATTS - 1u]) {
    if (!coal || !c || !psr || !bp) return;
    coal->att_fb_cnt = 0u;
    if (!psr->saw_any_draw) return;
    coal_fb_cand_t cands[BS_CORE_MAX_COLOR_ATTS + 1u];
    uint32_t cand_cnt = coal_fb_collect_cands(coal, c, psr, bp, extra_vtex_slots, cands);
    if (cand_cnt == 0u) return;

    if (coal->deferred_open) vk_pass_coalesce_break_deferred(coal);
    uint8_t valid[BS_CORE_MAX_COLOR_ATTS + 1u];
    bs_mem_zero(coal->mem, valid, sizeof(valid));
    for (uint32_t i = 0u; i < cand_cnt; i++) {
        p_vk_images_demote_memoryless(coal->d.tex, cands[i].vtex);
        coal_resolve_tex(coal, cands[i].vtex, cands[i].vgen, &cands[i].orig_ps, &cands[i].orig_pg);
        if (cands[i].orig_ps == 0u) continue;
        valid[i] = 1u;
        if (cands[i].is_clr) {
            coal_fb_clear_att_orig(coal, bp, &cands[i], c->layer_count);
            coal_fb_convert_clear_to_load(&cands[i]);
            cands[i].need_load = 1u;
        }
    }
    uint8_t load_fb[BS_CORE_MAX_COLOR_ATTS + 1u];
    bs_mem_zero(coal->mem, load_fb, sizeof(load_fb));
    int any_load = 0;
    for (uint32_t i = 0u; i < cand_cnt; i++) {
        if (!valid[i]) continue;
        int ex = coal_fb_find_staged(coal, cands[i].orig_ps);
        if (ex >= 0) {
            *cands[i].io_pslot = coal->att_fb[ex].st_slot;
            *cands[i].io_pgen  = coal->att_fb[ex].st_gen;
            coal->att_fb[ex].want_store |= cands[i].want_store;
            if (cands[i].is_clr) {
                coal->att_fb[ex].has_rect = 0u;
                coal->att_fb[ex].est_kb   = coal->att_fb[ex].full_kb;
            }
            if (cands[i].need_load) { load_fb[ex] = 1u; any_load = 1; }
            continue;
        }
        uint32_t cv = p_vk_images_canonical(coal->d.tex, cands[i].vtex);
        vk_tex_info_t ti;
        uint32_t tex_type = 0u, layers = 1u;
        if (!p_vk_images_get_info(coal->d.tex, cv, &ti) ||
            ti.width == 0u || ti.height == 0u || ti.pixel_format == 0u ||
            !coal_fb_tex_type_layers(coal, cv, &ti, &tex_type, &layers)) {
            continue;
        }
        uint32_t fi = coal->att_fb_cnt;
        uint32_t excl_slots[BS_CORE_MAX_COLOR_ATTS + 1u];
        for (uint32_t ei = 0u; ei < fi; ei++) excl_slots[ei] = coal->att_fb[ei].st_slot;
        uint32_t st_slot = 0u, st_gen = 0u;
        if (!p_vk_images_ensure_fb_stage(coal->d.tex, excl_slots, fi, ti.width, ti.height, ti.mip_levels, layers,
                                         ti.pixel_format, ti.sample_count, tex_type,
                                         coal_frame_n(coal), &st_slot, &st_gen)) {
            continue;
        }
        *cands[i].io_pslot         = st_slot;
        *cands[i].io_pgen          = st_gen;
        coal->att_fb[fi].orig_vtex = cands[i].vtex;
        coal->att_fb[fi].orig_phys = cands[i].orig_ps;
        coal->att_fb[fi].orig_gen  = cands[i].orig_pg;
        coal->att_fb[fi].st_slot   = st_slot;
        coal->att_fb[fi].st_gen    = st_gen;
        uint32_t bpp = coal->d.frame->fmt_bpp ? coal->d.frame->fmt_bpp(ti.pixel_format) : 4u;
        uint32_t eff_bpp = bpp ? bpp : 4u;
        uint64_t full_bytes = (uint64_t)ti.width * (uint64_t)ti.height * (uint64_t)eff_bpp *
                              (uint64_t)(layers ? layers : 1u);
        uint32_t full_kb = (uint32_t)((full_bytes + 1023ull) >> 10);
        int can_rect = (psr->fb_rect_valid && psr->fb_rect_any &&
                        !cands[i].is_clr && !psr->pass_has_clear_att &&
                        ti.mip_levels == 1u && layers == 1u &&
                        ti.sample_count <= 1u && c->layer_count <= 1u &&
                        psr->fb_rect_x0 < psr->fb_rect_x1 && psr->fb_rect_y0 < psr->fb_rect_y1 &&
                        psr->fb_rect_x1 <= ti.width && psr->fb_rect_y1 <= ti.height &&
                        psr->fb_rect_x0 <= 0xFFFFu && psr->fb_rect_y0 <= 0xFFFFu &&
                        ((psr->fb_rect_x1 - psr->fb_rect_x0) < ti.width ||
                         (psr->fb_rect_y1 - psr->fb_rect_y0) < ti.height));
        coal->att_fb[fi].full_kb = full_kb;
        if (can_rect) {
            uint32_t rw = psr->fb_rect_x1 - psr->fb_rect_x0;
            uint32_t rh = psr->fb_rect_y1 - psr->fb_rect_y0;
            uint64_t rect_bytes = (uint64_t)rw * (uint64_t)rh * (uint64_t)eff_bpp;
            coal->att_fb[fi].has_rect = 1u;
            coal->att_fb[fi].rx       = psr->fb_rect_x0;
            coal->att_fb[fi].ry       = psr->fb_rect_y0;
            coal->att_fb[fi].rw       = rw;
            coal->att_fb[fi].rh       = rh;
            coal->att_fb[fi].est_kb   = (uint32_t)((rect_bytes + 1023ull) >> 10);
        } else {
            coal->att_fb[fi].has_rect = 0u;
            coal->att_fb[fi].rx = coal->att_fb[fi].ry = coal->att_fb[fi].rw = coal->att_fb[fi].rh = 0u;
            coal->att_fb[fi].est_kb   = full_kb;
        }
        coal->att_fb[fi].want_store = cands[i].want_store;
        if (cands[i].need_load || ti.mip_levels > 1u || layers > 1u) { load_fb[fi] = 1u; any_load = 1; }
        coal->att_fb_cnt++;
    }
    if (any_load && coal->d.rg && coal->d.frame) {
        struct bs_core_cmd_enc *enc = coal_enc(coal);
        coal->d.frame->emit_stage_barrier(coal->d.rg, enc,
                                          BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                          BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT |
                                          BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                          BS_CORE_STAGE_BLIT_BIT);
        for (uint32_t fi = 0u; fi < coal->att_fb_cnt; fi++) {
            if (load_fb[fi]) {
                coal_emit_fb_t2t(coal, coal->att_fb[fi].orig_phys, coal->att_fb[fi].orig_gen,
                                 coal->att_fb[fi].st_slot, coal->att_fb[fi].st_gen,
                                 coal->att_fb[fi].has_rect, coal->att_fb[fi].rx, coal->att_fb[fi].ry,
                                 coal->att_fb[fi].rw, coal->att_fb[fi].rh, coal->att_fb[fi].est_kb);
            }
        }
        coal->d.frame->emit_stage_barrier(coal->d.rg, enc, BS_CORE_STAGE_BLIT_BIT,
                                          BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                          BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT);
    }
}

int vk_pass_coalesce_stage_fb_sync(vk_pass_coalesce_t *coal, uint32_t dst_core) {
    if (!coal || coal->att_fb_cnt == 0u || !coal->d.rg || !coal->d.frame) return 0;
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (!enc) return 0;
    coal->d.frame->emit_stage_barrier(coal->d.rg, enc,
                                      BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                      BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT,
                                      BS_CORE_STAGE_BLIT_BIT | dst_core);
    for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
        coal_emit_fb_t2t(coal, coal->att_fb[i].st_slot, coal->att_fb[i].st_gen,
                         coal->att_fb[i].orig_phys, coal->att_fb[i].orig_gen,
                         coal->att_fb[i].has_rect, coal->att_fb[i].rx, coal->att_fb[i].ry,
                         coal->att_fb[i].rw, coal->att_fb[i].rh, coal->att_fb[i].est_kb);
    }
    coal->d.frame->emit_stage_barrier(coal->d.rg, enc, BS_CORE_STAGE_BLIT_BIT, dst_core);
    return 1;
}

static void coal_emit_3d_stage_blits(vk_pass_coalesce_t *coal,
                                     uint32_t src_slot, uint32_t src_gen, uint32_t src_mip, uint32_t src_z0,
                                     uint32_t dst_slot, uint32_t dst_gen, uint32_t dst_mip, uint32_t dst_z0,
                                     uint32_t w, uint32_t h, uint32_t layers) {
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (!enc || !coal->d.rg || !coal->d.frame) return;
    for (uint32_t li = 0u; li < layers; li++) {
        bs_core_blit_copy_t cp = {
            .copy_kind = 3u,
            .src_slot  = src_slot,
            .src_gen   = src_gen,
            .dst_slot  = dst_slot,
            .dst_gen   = dst_gen,
            .width     = w,
            .height    = h,
            .reserved  = BS_CORE_T2T_PACK(src_mip, src_z0 + li, dst_mip, dst_z0 + li),
        };
        (void)vk_mtl_emit_blit(coal->d.frame, coal->d.rg, p_vk_images_resolve_id_cb, coal->d.tex,
                               enc, &cp, (bs_buf_id){ 0ull }, (bs_buf_id){ 0ull });
    }
}

static int coal_stage3d_att(vk_pass_coalesce_t *coal, uint32_t idx, uint32_t vtex, uint32_t vgen,
                            uint32_t mip, uint32_t base_z, uint32_t req_layers,
                            uint32_t *io_pslot, uint32_t *io_pgen,
                            uint32_t load_action, uint32_t *io_store, int *io_did_load_blit) {
    if (vtex == 0u || base_z == 0u || req_layers <= 1u || coal->stage3d_cnt >= BS_CORE_MAX_COLOR_ATTS) return 0;
    vk_tex_info_t ti;
    if (!p_vk_images_get_info(coal->d.tex, vtex, &ti) || !ti.is_3d) return 0;
    uint32_t mw = (ti.width  >> mip) ? (ti.width  >> mip) : 1u;
    uint32_t mh = (ti.height >> mip) ? (ti.height >> mip) : 1u;
    uint32_t md = (ti.depth  >> mip) ? (ti.depth  >> mip) : 1u;
    if (base_z >= md) return 0;
    uint32_t layers = req_layers;
    if (base_z + layers > md) layers = md - base_z;
    if (layers <= 1u) return 0;

    if (coal->deferred_open) vk_pass_coalesce_break_deferred(coal);
    p_vk_images_demote_memoryless(coal->d.tex, vtex);
    uint32_t orig_ps = *io_pslot, orig_pg = *io_pgen;
    coal_resolve_tex(coal, vtex, vgen, &orig_ps, &orig_pg);
    uint32_t st_slot = 0u, st_gen = 0u;
    if (!p_vk_images_ensure_3d_stage(coal->d.tex, idx, mw, mh, layers, ti.pixel_format, ti.sample_count,
                                     coal_frame_n(coal), &st_slot, &st_gen)) {
        return 0;
    }
    if ((load_action & 3u) == BS_CORE_LOAD_LOAD) {
        coal_emit_3d_stage_blits(coal, orig_ps, orig_pg, mip, base_z, st_slot, st_gen, 0u, 0u, mw, mh, layers);
        *io_did_load_blit = 1;
    }
    uint8_t want_store = (((*io_store) & 3u) == BS_CORE_STORE_STORE) ? 1u : 0u;
    if (want_store) *io_store = BS_CORE_STORE_STORE;
    *io_pslot = st_slot;
    *io_pgen  = st_gen;
    uint32_t si = coal->stage3d_cnt++;
    coal->stage3d[si].orig_vtex  = vtex;
    coal->stage3d[si].orig_phys  = orig_ps;
    coal->stage3d[si].orig_gen   = orig_pg;
    coal->stage3d[si].st_slot    = st_slot;
    coal->stage3d[si].st_gen     = st_gen;
    coal->stage3d[si].w          = mw;
    coal->stage3d[si].h          = mh;
    coal->stage3d[si].mip        = mip;
    coal->stage3d[si].base_z     = base_z;
    coal->stage3d[si].layers     = layers;
    coal->stage3d[si].want_store = want_store;
    return 1;
}

void vk_pass_coalesce_stage_3d_begin(vk_pass_coalesce_t *coal,
                                     const vk_cmd_begin_pass_t *c,
                                     bs_core_pass_desc_t *bp,
                                     const uint32_t extra_vtex_slots[BS_CORE_MAX_COLOR_ATTS - 1u]) {
    if (!coal || !c || !bp) return;
    coal->stage3d_cnt = 0u;
    if (c->layer_count <= 1u) return;
    int did_load_blit = 0;
    if (bp->color_tex_slot != 0xFFFFFFFFu && c->color_slot != 0u) {
        uint32_t mip = bp->flags & 0xFu;
        uint32_t bz  = (bp->flags >> 4) & 0xFFFu;
        if (coal_stage3d_att(coal, 0u, c->color_slot, c->color_gen, mip, bz, c->layer_count,
                             &bp->color_tex_slot, &bp->color_tex_gen, bp->load_action,
                             &bp->store_action, &did_load_blit)) {
            bp->flags &= ~0xFFFFu;
        }
    }
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        uint32_t ev = extra_vtex_slots ? extra_vtex_slots[ei] : 0u;
        if (ev == 0u || bp->extra_colors[ei].tex_slot == 0u) continue;
        if (coal_stage3d_att(coal, ei + 1u, ev, c->extra_colors[ei].tex_gen,
                             bp->extra_colors[ei].level, bp->extra_colors[ei].slice, c->layer_count,
                             &bp->extra_colors[ei].tex_slot, &bp->extra_colors[ei].tex_gen,
                             bp->extra_colors[ei].load_action, &bp->extra_colors[ei].store_action,
                             &did_load_blit)) {
            bp->extra_colors[ei].level = 0u;
            bp->extra_colors[ei].slice = 0u;
        }
    }
    if (did_load_blit && coal->d.rg && coal->d.frame) {
        coal->d.frame->emit_stage_barrier(coal->d.rg, coal_enc(coal), BS_CORE_STAGE_BLIT_BIT,
                                          BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                          BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT);
    }
}

void vk_pass_coalesce_stage_end(vk_pass_coalesce_t *coal) {
    if (!coal || (coal->stage3d_cnt == 0u && coal->att_fb_cnt == 0u)) return;
    struct bs_core_cmd_enc *enc = coal_enc(coal);
    if (coal->att_fb_cnt > 0u) {
        int did_fb = 0;
        for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
            if (coal->att_fb[i].want_store) { did_fb = 1; break; }
        }
        if (did_fb && enc && coal->d.rg && coal->d.frame) {
            coal->d.frame->emit_stage_barrier(coal->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_BLIT_BIT);
            for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
                if (!coal->att_fb[i].want_store) continue;
                coal_emit_fb_t2t(coal, coal->att_fb[i].st_slot, coal->att_fb[i].st_gen,
                                 coal->att_fb[i].orig_phys, coal->att_fb[i].orig_gen,
                                 coal->att_fb[i].has_rect, coal->att_fb[i].rx, coal->att_fb[i].ry,
                                 coal->att_fb[i].rw, coal->att_fb[i].rh, coal->att_fb[i].est_kb);
                if (coal->d.hazards) {
                    vk_pass_hazards_mark_vtex_dirty(coal->d.hazards, coal->att_fb[i].orig_vtex,
                                                    coal->att_fb[i].orig_phys);
                }
            }
            coal->d.frame->emit_stage_barrier(coal->d.rg, enc, BS_CORE_STAGE_BLIT_BIT,
                                              BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                              BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT |
                                              BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
        }
        for (uint32_t i = 0u; i < coal->att_fb_cnt; i++) {
            p_vk_images_release_transient_slot(coal->d.tex, coal->att_fb[i].st_slot, coal_frame_n(coal));
        }
        coal->att_fb_cnt = 0u;
    }
    if (coal->stage3d_cnt == 0u) return;
    int did_store = 0;
    for (uint32_t i = 0u; i < coal->stage3d_cnt; i++) {
        if (coal->stage3d[i].want_store) { did_store = 1; break; }
    }
    if (did_store && enc && coal->d.rg && coal->d.frame) {
        coal->d.frame->emit_stage_barrier(coal->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_BLIT_BIT);
        for (uint32_t i = 0u; i < coal->stage3d_cnt; i++) {
            if (!coal->stage3d[i].want_store) continue;
            coal_emit_3d_stage_blits(coal, coal->stage3d[i].st_slot, coal->stage3d[i].st_gen, 0u, 0u,
                                     coal->stage3d[i].orig_phys, coal->stage3d[i].orig_gen,
                                     coal->stage3d[i].mip, coal->stage3d[i].base_z,
                                     coal->stage3d[i].w, coal->stage3d[i].h, coal->stage3d[i].layers);
            if (coal->d.hazards) {
                vk_pass_hazards_mark_vtex_dirty(coal->d.hazards, coal->stage3d[i].orig_vtex,
                                                coal->stage3d[i].orig_phys);
            }
        }
        coal->d.frame->emit_stage_barrier(coal->d.rg, enc, BS_CORE_STAGE_BLIT_BIT,
                                          BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                          BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT |
                                          BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
    }
    for (uint32_t i = 0u; i < coal->stage3d_cnt; i++) {
        p_vk_images_release_transient_slot(coal->d.tex, coal->stage3d[i].st_slot, coal_frame_n(coal));
    }
    coal->stage3d_cnt = 0u;
}

void vk_pass_coalesce_optimize_tbdr(vk_pass_coalesce_t *coal,
                                    vk_pass_coalesce_tbdr_ctx_t *tctx) {
    if (!coal || !tctx || !tctx->c || !tctx->psr || !tctx->bp) return;
    if (tctx->force_split_store || !coal->d.tbdr_opt) {
        coal_demote_memoryless_bp(coal, tctx, tctx->force_split_store, 1, 0, 0, 0u);
        return;
    }
    const vk_cmd_begin_pass_t *c = tctx->c;
    const vk_pass_scan_result_t *psr = tctx->psr;
    bs_core_pass_desc_t *bp = tctx->bp;
    int c0_fb = coal_fb_is_sampled(coal, psr, c->color_slot, bp->color_tex_slot);
    if (bp->color_tex_slot != 0xFFFFFFFFu &&
        (((c->color_load == BS_CORE_LOAD_DONT_CARE && psr->first_draw_opaque_full) &&
          bp->load_action == BS_CORE_LOAD_LOAD) ||
         (psr->first_draw_proven_fs_load &&
          (bp->load_action == BS_CORE_LOAD_LOAD || (!c0_fb && bp->load_action == BS_CORE_LOAD_CLEAR))))) {
        bp->load_action = BS_CORE_LOAD_DONT_CARE;
    }
    if (psr->first_draw_proven_fs_load && psr->first_draw_opaque_all) {
        for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            uint32_t ev = tctx->extra_vtex_slots ? tctx->extra_vtex_slots[ei] : 0u;
            int e_fb = coal_fb_is_sampled(coal, psr, ev, bp->extra_colors[ei].tex_slot);
            if (bp->extra_colors[ei].load_action == BS_CORE_LOAD_LOAD ||
                (!e_fb && bp->extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR)) {
                bp->extra_colors[ei].load_action = BS_CORE_LOAD_DONT_CARE;
            }
        }
    }
    if (!coal->d.strict_sync &&
        bp->depth_tex_slot != 0u && bp->color_tex_slot != 0xFFFFFFFFu && c->depth_resolve_slot == 0u &&
        psr->pass_saw_end && !psr->pass_uses_depth_test && !psr->pass_writes_depth && !psr->pass_uses_occ_query &&
        (bp->depth_load_action & 3u) != BS_CORE_LOAD_CLEAR &&
        !((bp->depth_load_action & 0x100u) && (((bp->depth_load_action >> 4) & 3u) == BS_CORE_LOAD_CLEAR)) &&
        !(coal->deferred_open && bp->extra_color_count == 0u && coal->last_pass_extra_cnt == 0u &&
          bp->color_tex_slot == coal->last_pass_color_phys && bp->depth_tex_slot == coal->last_pass_depth_phys)) {
        bp->depth_tex_slot = 0u; bp->depth_tex_gen = 0u;
        bp->depth_load_action = 0u; bp->depth_store_action = 0u;
        *tctx->io_d_rg = 0u;
    }
    uint32_t c0_rg = *tctx->io_c0_rg;
    vk_tex_info_t c0_ti;
    int c0_expl_trans = (c->color_slot != 0u && p_vk_images_get_info(coal->d.tex, c->color_slot, &c0_ti) &&
                         c0_ti.explicit_transient != 0u) ? 1 : 0;
    int c0_dead_res = (bp->resolve_tex_slot != 0u && bp->store_action == BS_CORE_STORE_STORE &&
                       c->color_slot != 0u &&
                       (c0_expl_trans ||
                        (p_vk_images_slot_is_rg_managed(c0_rg) &&
                         vk_cmd_liveness_overwritten_before_read(coal->d.liveness, tctx->base, tctx->after_off,
                                                                 tctx->byte_len, c->color_slot,
                                                                 tctx->bound_ds, tctx->bound_comp_ds))));
    int c0_used = c0_dead_res ? 0 : 1;
    int d_dead  = (bp->depth_tex_slot != 0u && (bp->depth_store_action & 3u) == BS_CORE_STORE_STORE && c->depth_slot != 0u)
        ? vk_cmd_liveness_overwritten_before_read(coal->d.liveness, tctx->base, tctx->after_off, tctx->byte_len, c->depth_slot,
                                                  tctx->bound_ds, tctx->bound_comp_ds) : 0;
    int c0_dead = (bp->color_tex_slot != 0xFFFFFFFFu && bp->resolve_tex_slot == 0u &&
                   (tctx->extra_res_src_mask & 1u) == 0u &&
                   bp->store_action == BS_CORE_STORE_STORE && p_vk_images_slot_is_rg_managed(c0_rg))
        ? vk_cmd_liveness_overwritten_before_read(coal->d.liveness, tctx->base, tctx->after_off, tctx->byte_len, c->color_slot,
                                                  tctx->bound_ds, tctx->bound_comp_ds) : 0;
    uint32_t extra_dead_mask = 0u;
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].store_action == BS_CORE_STORE_STORE &&
            (tctx->extra_res_src_mask & (1u << (ei + 1u))) == 0u &&
            p_vk_images_slot_is_rg_managed(tctx->io_extra_log_slots[ei]) &&
            vk_cmd_liveness_overwritten_before_read(coal->d.liveness, tctx->base, tctx->after_off, tctx->byte_len,
                                                    tctx->extra_vtex_slots[ei], tctx->bound_ds, tctx->bound_comp_ds)) {
            extra_dead_mask |= (1u << ei);
        }
    }
    coal_demote_memoryless_bp(coal, tctx, 0, c0_used, d_dead, c0_dead, extra_dead_mask);
    coal->d.frame->optimize_pass_ops(coal->d.rg, bp, *tctx->io_c0_rg, *tctx->io_d_rg, tctx->io_extra_log_slots,
                               c0_used, d_dead, c0_dead, extra_dead_mask);
}

/* ============================================================================
 * Deferred Render-Pass Coalescing & Out-of-Pass Barrier Arbitration
 * ============================================================================ */

static void coal_build_open_sig_ids(const vk_pass_coalesce_t *coal,
                                    const vk_cmd_begin_pass_t *c,
                                    const bs_core_pass_desc_t *bp,
                                    uint32_t color_fmt, uint32_t sample_count,
                                    const uint32_t *extra_fmts,
                                    bs_anvil_pass_ids_t *out_ids,
                                    bs_pass_sig_t *out_sig) {
    (void)bs_mem_zero(coal->mem, out_sig, sizeof(*out_sig));
    out_sig->valid        = 1u;
    out_sig->sample_count = (uint8_t)(sample_count ? sample_count : 1u);
    if (bp->color_tex_slot != 0xFFFFFFFFu) {
        out_sig->color_fmts[0] = (uint16_t)coal_resolve_color_fmt(coal, c ? c->color_slot : 0u, color_fmt);
    }
    uint32_t ec = (bp->extra_color_count < BS_CORE_MAX_COLOR_ATTS)
                      ? bp->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    for (uint32_t ei = 0u; ei < ec; ei++) {
        if (bp->extra_colors[ei].tex_slot == 0u) continue;
        uint32_t ef = (extra_fmts && extra_fmts[ei] != 0u)
                          ? extra_fmts[ei]
                          : coal_resolve_color_fmt(coal, c ? c->extra_colors[ei].tex_slot : 0u, 0u);
        out_sig->color_fmts[ei + 1u] = (uint16_t)ef;
    }
    coal_fill_depth_sig(coal, c ? c->depth_slot : 0u, bp->depth_tex_slot, bp->depth_load_action, out_sig);
    coal_fill_pass_ids(coal, bp, out_ids);
}

void vk_pass_coalesce_prepare_open(vk_pass_coalesce_t *coal,
                                   const vk_pass_coalesce_open_chk_t *chk,
                                   uint8_t *io_want_occ) {
    if (!coal || !chk || !chk->c || !chk->bp || !chk->psr || !io_want_occ || !coal->deferred_open) return;
    const bs_core_pass_desc_t *bp = chk->bp;
    uint8_t want_occ = *io_want_occ;
    int occ_compat = (want_occ == coal->last_pass_uses_occ) ||
                     (coal->last_pass_uses_occ != 0u && want_occ == 0u);
    int anvil_exact = 0;
    if (coal->open_pass.valid && occ_compat &&
        coal->d.pass_fusion && coal->d.pass_fusion->plan_pass_fusion) {
        bs_anvil_pass_ids_t nids;
        bs_pass_sig_t nsig;
        coal_build_open_sig_ids(coal, chk->c, bp, chk->color_fmt, chk->sample_count,
                                chk->extra_fmts, &nids, &nsig);
        bs_core_pass_ext_t oext, next;
        const bs_core_pass_ext_t *oext_p = NULL, *next_p = NULL;
        if (coal->open_pass.has_ext) {
            oext = coal->open_pass.ext;
            oext.visibility_buf_slot = 0u; oext.visibility_type = 0u;
            oext_p = &oext;
        }
        if (chk->ext) {
            next = *chk->ext;
            next.visibility_buf_slot = 0u; next.visibility_type = 0u;
            next_p = &next;
        }
        bs_anvil_pass_spec_t open_sp = { &coal->open_pass.sig, &coal->open_pass.bp, oext_p, &coal->open_pass.ids };
        bs_anvil_pass_spec_t next_sp = { &nsig, bp, next_p, &nids };
        bs_anvil_fusion_plan_t plan;
        int fkind = coal->d.pass_fusion->plan_pass_fusion(coal->d.rg, &open_sp, &next_sp,
                                                          BS_ANVIL_FUSE_LIVE_ENCODER, &plan);
        anvil_exact = (fkind == BS_ANVIL_FUSE_EXACT) ? 1 : 0;
    }
    int safe_to_coalesce =
        (!coal->d.strict_sync && !chk->psr->pass_has_u8_widen && !chk->psr->pass_has_prescan_comp &&
         chk->c->depth_resolve_slot == 0u && chk->dyn_extra_res_cnt == 0u &&
         anvil_exact && occ_compat && !chk->depth_is_clr &&
         (!coal->last_pass_had_draws ||
          (!chk->pass_samples_tex_hazard && !chk->psr->pass_has_side_effects &&
           !coal->last_pass_had_side_effects)));
    if (!safe_to_coalesce) {
        coal->stats.deferred_break_unsafe++;
        vk_pass_coalesce_break_deferred(coal);
    } else {
        coal_reset_live_color_map(coal);
        if (coal->last_pass_uses_occ != 0u && want_occ == 0u) *io_want_occ = 1u;
        coal->stats.deferred_coalesced++;
    }
}

void vk_pass_coalesce_record_open(vk_pass_coalesce_t *coal,
                                  const vk_pass_coalesce_open_rec_t *rec) {
    if (!coal || !rec || !rec->c || !rec->bp || !rec->psr) return;
    const bs_core_pass_desc_t *bp = rec->bp;
    coal->deferred_open              = 0u;
    coal->last_pass_uses_occ         = rec->uses_occ;
    coal->last_pass_had_draws        = (uint32_t)rec->psr->saw_any_draw;
    coal->last_pass_had_side_effects = (uint32_t)rec->psr->pass_has_side_effects;
    coal->last_pass_extra_cnt        = bp->extra_color_count;
    coal->last_pass_color_phys       = bp->color_tex_slot;
    coal->last_pass_depth_phys       = bp->depth_tex_slot;
    coal->last_pass_color_vtex       = rec->c->color_slot;
    coal->last_pass_depth_vtex       = rec->c->depth_slot;
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        coal->last_pass_extra_phys[ei] = bp->extra_colors[ei].tex_slot;
        coal->last_pass_extra_vtex[ei] = rec->extra_vtex_slots ? rec->extra_vtex_slots[ei] : 0u;
    }
    coal->open_pass.valid   = 1u;
    coal->open_pass.bp      = *bp;
    coal->open_pass.has_ext = rec->ext ? 1u : 0u;
    if (rec->ext) coal->open_pass.ext = *rec->ext;
    else          (void)bs_mem_zero(coal->mem, &coal->open_pass.ext, sizeof(coal->open_pass.ext));
    coal_build_open_sig_ids(coal, rec->c, bp, rec->color_fmt, rec->sample_count,
                            rec->extra_fmts, &coal->open_pass.ids, &coal->open_pass.sig);
}

void vk_pass_coalesce_sync_open_desc(vk_pass_coalesce_t *coal,
                                     const bs_core_pass_desc_t *bp) {
    if (!coal || !bp) return;
    coal->last_pass_extra_cnt  = bp->extra_color_count;
    coal->last_pass_color_phys = bp->color_tex_slot;
    coal->last_pass_depth_phys = bp->depth_tex_slot;
    for (uint32_t ei = 0u; ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        coal->last_pass_extra_phys[ei] = bp->extra_colors[ei].tex_slot;
    }
    if (coal->open_pass.valid) {
        coal->open_pass.bp = *bp;
        coal_fill_pass_ids(coal, bp, &coal->open_pass.ids);
    }
}

void vk_pass_coalesce_on_end_pass(vk_pass_coalesce_t *coal,
                                  int was_in_pass, int force_close) {
    if (!coal) return;
    if (coal->d.strict_sync || force_close) {
        coal_end_pass(coal);
        coal_clear_deferred_state(coal);
        coal->mrt_sup.valid            = 0u;
        coal->mrt_sup.pending_end_pass = 0u;
        coal->mrt_sup.map_non_identity = 0u;
    } else if (was_in_pass) {
        coal->deferred_open = 1u;
    }
    coal->mrt_sup.active_in_subset = 0u;
}

static int coal_barrier_is_att_only(const vk_cmd_barrier_t *bc, uint64_t src_stg,
                                    uint64_t dst_stg, uint32_t bflags) {
    /* Pure color/depth-stencil attachment-to-attachment barriers (no shader/transfer/compute
     * stages or accesses, no buffer barriers, no overflow/event) are natively coherent in
     * Apple Silicon TBDR tile memory within an open render pass. */
    const uint64_t kAttStages    = 0x00000700ull; /* EARLY_FRAG | LATE_FRAG | COLOR_ATT_OUT */
    const uint64_t kAttSrcStages = kAttStages | 0x00000001ull; /* + TOP_OF_PIPE */
    const uint64_t kAttDstStages = kAttStages | 0x00002000ull; /* + BOTTOM_OF_PIPE */
    const uint64_t kAttAccess    = 0x00000780ull; /* COLOR_ATT_{R,W} | DEPTH_STENCIL_ATT_{R,W} */
    if (!bc || bc->buf_cnt != 0u) return 0;
    if ((bflags & (VK_WIRE_BARRIER_IMG_OVERFLOW | VK_WIRE_BARRIER_WAIT_EVENT_BIT)) != 0u) return 0;
    if (src_stg == 0ull || (src_stg & ~kAttSrcStages) != 0ull) return 0;
    if (dst_stg == 0ull || (dst_stg & ~kAttDstStages) != 0ull) return 0;
    if ((bc->src_access_mask & ~kAttAccess) != 0ull) return 0;
    if ((bc->dst_access_mask & ~kAttAccess) != 0ull) return 0;
    return 1;
}

static int coal_barrier_vslot_touches_open(const vk_pass_coalesce_t *coal, uint32_t vslot) {
    if (vslot == 0u || vslot == VK_WIRE_SWAPCHAIN_TEX_ID) return 1;
    uint32_t ps = p_vk_images_peek_phys_rg(coal->d.tex, coal->d.rg, vslot);
    uint32_t pslot = ps ? ps : p_vk_images_canonical(coal->d.tex, vslot);
    if ((coal->last_pass_color_phys != 0u && pslot == coal->last_pass_color_phys) ||
        (coal->last_pass_depth_phys != 0u && pslot == coal->last_pass_depth_phys) ||
        (coal->last_pass_color_vtex != 0u && p_vk_images_same_image(coal->d.tex, vslot, coal->last_pass_color_vtex)) ||
        (coal->last_pass_depth_vtex != 0u && p_vk_images_same_image(coal->d.tex, vslot, coal->last_pass_depth_vtex))) {
        return 1;
    }
    for (uint32_t ei = 0u; ei < coal->last_pass_extra_cnt && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        uint32_t ep = coal->last_pass_extra_phys[ei];
        uint32_t ev = coal->last_pass_extra_vtex[ei];
        if ((ep != 0u && pslot == ep) ||
            (ev != 0u && p_vk_images_same_image(coal->d.tex, vslot, ev))) {
            return 1;
        }
    }
    return 0;
}

uint64_t vk_pass_coalesce_on_barrier(vk_pass_coalesce_t *coal,
                                     const vk_cmd_hdr_t *h, const vk_cmd_barrier_t *bc,
                                     uint64_t src_stg, uint64_t dst_stg,
                                     uint32_t mem_cnt, uint32_t img_cnt,
                                     uint32_t bflags, uint32_t dst_core) {
    if (!coal || !h) return 0ull;
    uint64_t act = 0ull;
    int att_only = coal_barrier_is_att_only(bc, src_stg, dst_stg, bflags);
    int frag_to_preraster = ((src_stg & VK_STAGE_MASK_FRAG_PRODUCER) != 0ull &&
                             (dst_stg & VK_STAGE_MASK_PRE_RASTER) != 0ull);
    if (coal->mrt_sup.valid) {
        if (!att_only) {
            if (frag_to_preraster || (dst_stg & VK_STAGE_MASK_NON_GFX_DST) != 0ull) {
                vk_pass_coalesce_quiesce(coal, VK_PASS_QUIESCE_MRT);
                act |= VK_BAR_ACT_MRT_QUIESCE;
            } else {
                coal->mrt_sup.pending_end_pass = 1u;
                return act | VK_BAR_ACT_MRT_DEFER;
            }
        } else {
            return act | VK_BAR_ACT_ELIDE_ATT;
        }
    }
    const uint64_t kVkStageCompute     = 0x00000800ull; /* VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT */
    const uint64_t kVkStageAllCommands = 0x00010000ull; /* VK_PIPELINE_STAGE_ALL_COMMANDS_BIT */
    if (coal->deferred_open) {
        if (att_only) return act | VK_BAR_ACT_ELIDE_ATT;
        int touches_open = (coal->d.strict_sync ||
                            mem_cnt > 0u || img_cnt == 0u ||
                            (bc && bc->buf_cnt > 0u) ||
                            frag_to_preraster ||
                            (dst_stg & VK_STAGE_MASK_NON_GFX_DST) != 0ull ||
                            (bflags & (VK_WIRE_BARRIER_IMG_OVERFLOW | VK_WIRE_BARRIER_WAIT_EVENT_BIT)) != 0u ||
                            (coal->last_pass_color_phys == 0u && coal->last_pass_depth_phys == 0u));
        if (!touches_open && bc) {
            uint32_t n_img = 0u;
            const uint32_t *islots = vk_cmd_barrier_img_slots(h, &n_img);
            for (uint32_t ii = 0u; ii < n_img; ii++) {
                if (coal_barrier_vslot_touches_open(coal, islots[ii])) {
                    touches_open = 1;
                    break;
                }
            }
        }
        if (touches_open) {
            coal->stats.deferred_break_barrier++;
            vk_pass_coalesce_break_deferred(coal);
            act |= VK_BAR_ACT_BREAK_DEF;
        }
    }
    if (!coal->deferred_open && coal->d.rg &&
        (src_stg & (VK_STAGE_MASK_GFX_PRODUCER | VK_STAGE_MASK_TRANSFER_ALL)) != 0ull) {
        uint32_t xdst = 0u;
        if (dst_stg & VK_STAGE_MASK_PRE_RASTER)                            xdst |= dst_core;
        if (dst_stg & (kVkStageCompute | kVkStageAllCommands | 0x12200000ull)) xdst |= BS_CORE_STAGE_DISPATCH_BIT;
        if (dst_stg & (0x12000000ull | kVkStageAllCommands))                 xdst |= BS_CORE_STAGE_ACCEL_STRUCT_BIT;
        if (dst_stg & (VK_STAGE_MASK_TRANSFER_ALL | kVkStageAllCommands))  xdst |= BS_CORE_STAGE_BLIT_BIT;
        if (xdst != 0u) {
            uint32_t xsrc = BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                            BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT;
            if (src_stg & (VK_STAGE_MASK_TRANSFER_ALL | kVkStageAllCommands)) xsrc |= BS_CORE_STAGE_BLIT_BIT;
            coal->d.frame->emit_stage_barrier(coal->d.rg, coal_enc(coal), xsrc, xdst);
            act |= VK_BAR_PACK(VK_BAR_ACT_EMIT_STAGE, xsrc, xdst);
        }
    }
    return act;
}
