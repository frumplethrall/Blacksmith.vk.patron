/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_exec.c
 * Layer-2b deep module: TBDR Render-Pass execution engine.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_pass_exec.h"

#include "bs_bellows_mem_ops.h"
#include "bs_smelter.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_cast_vol.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_diag_capture.h"
#include "p_vk_internal.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "p_vk_pass_coalesce.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_pass_opt.h"
#include "p_vk_pass_prescan.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_kit_sync.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

typedef struct pe_dyn_extra_res {
    uint32_t src_slot, src_gen, dst_slot, dst_gen, mtl_fmt;
    uint16_t base_mip, base_layer, dst_mip, dst_layer, layer_count;
    uint8_t  is_int;
} pe_dyn_extra_res_t;

struct vk_pass_exec {
    vk_pass_exec_deps_t d;

    uint32_t in_pass;
    uint32_t pass_bound_pipe;
    bs_pso_id active_pso_id;
    uint8_t  pass_pso_pending;
    uint8_t  split_reopen_pending;
    uint8_t  active_pass_user_sp;
    uint8_t  pass_has_dyn_sp;
    uint8_t  active_sp_cnt;
    bs_core_sample_pos_t active_sp[8];
    uint8_t  pass_has_occ_clear;
    uint8_t  pass_is_attachmentless, pass_standin_allowed;
    uint32_t pass_depth_fmt;
    uint32_t pass_w, pass_h;
    uint32_t pass_color_fmt;
    uint32_t pass_sample_count;
    uint32_t pass_extra_color_count;
    uint32_t pass_extra_color_fmts[BS_CORE_MAX_COLOR_ATTS - 1u];

    bs_core_pass_desc_t active_pass_bp;
    bs_core_pass_ext_t  active_pass_ext;
    uint8_t             active_pass_valid;
    uint8_t             active_pass_ext_valid;
    uint32_t            pass_rem_frag_barriers;
    bs_core_pass_desc_t active_pass_final_bp;
    bs_core_pass_ext_t  active_pass_final_ext;
    uint8_t             active_pass_final_ext_valid;

    uint8_t                        pend_pass_uses_occ;
    bs_buf_id                      pend_pass_occ_vis_buf;
    bs_core_pass_ext_t             pend_pass_ext;
    uint8_t                        pend_pass_ext_valid;
    uint32_t                       pend_vtx_amp_count;
    bs_core_vtx_amp_view_mapping_t pend_vtx_amp_maps[8];

    vk_pass_opt_t                 *opt;
    vk_pass_coalesce_t            *coal;

    uint32_t           dyn_extra_res_cnt;
    pe_dyn_extra_res_t dyn_extra_res[BS_CORE_MAX_COLOR_ATTS + 1u];

    uint8_t  dyn_ren_active;
    uint8_t  dyn_locs_remapped;
    uint8_t  dyn_flex_map_active;
    uint8_t  dyn_phys_reordered;
    uint8_t  dyn_map_cnt;
    uint8_t  mrt_flex_map_active;
    uint8_t  mrt_map_cnt;
    uint8_t  mrt_l2p[BS_CORE_MAX_COLOR_ATTS];
    uint32_t dyn_att_cnt;
    uint32_t dyn_locs[BS_CORE_MAX_COLOR_ATTS];
    uint8_t  dyn_l2p[BS_CORE_MAX_COLOR_ATTS];
    struct {
        uint32_t vtex_slot, tex_gen, mtl_fmt;
        uint32_t resolve_slot, resolve_gen, store_action;
        uint16_t base_mip, base_layer;
    } dyn_atts[BS_CORE_MAX_COLOR_ATTS];

    uint32_t            active_view_mask;
    uint32_t            par_stitch_opts;
    bs_core_pass_ext_t  mv_saved_ext;
    uint8_t             mv_saved_ext_valid;

    uint64_t passes_begun;
    uint64_t barrier_splits_in_pass;
};

typedef struct pe_begin_ctx {
    const vk_cmd_begin_pass_t *c;
    const uint8_t             *base;
    uint32_t                   off;
    uint32_t                   hdr_size;
    uint32_t                   byte_len;
    uint32_t                   view_offset;
    uint32_t                   view_mask;
    int                        is_first_view;
    uint32_t                   vw, vh;
    int                        post_scissor;
    uint32_t                   post_sc_x, post_sc_y, post_sc_w, post_sc_h;
    uint32_t                   post_clr_mask;
    uint32_t                   post_clr_cnt;
    vk_cmd_clear_att_t         post_clr_atts[BS_CORE_MAX_COLOR_ATTS];
    uint32_t                   c0_rg, c0_rg_gen;
    uint32_t                   d_rg, d_rg_gen;
    vk_pass_scan_result_t      psr;
    vk_gpso_info_t             dcopy_hg;
    int                        has_dcopy_hg;
    int                        skip_opt1b;
    uint32_t                   extra_vtex_slots[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t                   extra_log_slots[BS_CORE_MAX_COLOR_ATTS - 1u];
} pe_begin_ctx_t;

/* ============================================================================
 * Low-level HAL & Texture Helpers
 * ============================================================================ */

static struct bs_core_cmd_enc *pe_enc(const vk_pass_exec_t *pe) { return (pe && pe->d.get_enc) ? pe->d.get_enc(pe->d.cb_ctx) : NULL; }
static uint64_t pe_frame_n(const vk_pass_exec_t *pe)            { return (pe && pe->d.get_frame_n) ? pe->d.get_frame_n(pe->d.cb_ctx) : 0ull; }
static void pe_display_dim(const vk_pass_exec_t *pe, uint32_t *ow, uint32_t *oh) {
    uint32_t w = 800u, h = 600u;
    if (pe && pe->d.get_display_dim) pe->d.get_display_dim(pe->d.cb_ctx, &w, &h);
    if (ow) *ow = w;
    if (oh) *oh = h;
}

void vk_pass_exec_set_pso(vk_pass_exec_t *pe, const bs_core_set_pso_t *p) {
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (!enc || !p || !pe->d.pipes || !pe->d.frame || !pe->d.frame->enc_set_pso) return;
    bs_core_set_pso_t eff = *p;
    if (!pe->pass_standin_allowed) { eff.stand_in_pso_slot = 0u; eff.stand_in_pso_gen = 0u; }
    bs_core_cmd_set_pso_ids_t ids;
    p_vk_kit_pipe_resolve_pso_ids(pe->d.pipes, &eff, &ids);
    pe->active_pso_id = BS_PSO_ID_IS_VALID(ids.pso_id) ? ids.pso_id : ids.standin_id;
    pe->d.frame->enc_set_pso(enc, &ids);
}

void vk_pass_exec_note_draw(vk_pass_exec_t *pe, uint32_t prim_weight) {
    if (!pe || !BS_PSO_ID_IS_VALID(pe->active_pso_id) ||
        !pe->d.anvil_stream || !pe->d.frame || !pe->d.frame->stream_note_pso_draw) return;
    pe->d.frame->stream_note_pso_draw(pe->d.anvil_stream, pe->active_pso_id, prim_weight);
}

static void pe_set_ds(const vk_pass_exec_t *pe, const bs_core_set_ds_t *d) {
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (!enc || !d || !pe->d.pipes || !pe->d.frame || !pe->d.frame->enc_set_ds) return;
    bs_core_cmd_set_ds_ids_t ids;
    p_vk_kit_pipe_resolve_ds_ids(pe->d.pipes, d, &ids);
    pe->d.frame->enc_set_ds(enc, &ids);
}

static void pe_set_buf_arg(const vk_pass_exec_t *pe, uint32_t binding_index, bs_buf_id bid,
                           uint32_t byte_offset, uint32_t diag_slot, uint32_t diag_gen) {
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (!enc || !pe->d.frame || !pe->d.frame->enc_set_arg) return;
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_BUFFER, binding_index, byte_offset, diag_slot, diag_gen, 0u, bid.raw };
    pe->d.frame->enc_set_arg(enc, &a);
}

static void pe_inline_bytes(const vk_pass_exec_t *pe, uint32_t binding, const void *data, uint32_t len) {
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (enc && data && len > 0u && pe->d.frame && pe->d.frame->enc_set_inline_bytes) {
        pe->d.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

static uint32_t pe_tex_rg_slot(const vk_pass_exec_t *pe, uint32_t vtex, uint32_t gen, uint32_t *out_gen) { return p_vk_images_rg_slot(pe->d.tex, vtex, gen, pe_frame_n(pe), out_gen); }
static void pe_resolve_tex(const vk_pass_exec_t *pe, uint32_t slot, uint32_t gen, uint32_t *out_slot, uint32_t *out_gen) { p_vk_images_resolve_rg(pe->d.tex, pe->d.rg, slot, gen, pe_frame_n(pe), out_slot, out_gen); }

static void pe_fill_pass_fmt(const vk_pass_exec_t *pe, uint8_t vp_neg, vk_pso_pass_fmt_t *pf) {
    pf->color_fmt      = pe->pass_color_fmt;
    pf->sample_count   = pe->pass_sample_count;
    pf->vp_neg         = vp_neg ? 1u : 0u;
    pf->flex_color_map = (pe->active_pass_ext_valid && pe->active_pass_ext.support_color_attachment_map &&
                          (pe->dyn_flex_map_active || pe->mrt_flex_map_active)) ? 1u : 0u;
    pf->allow_standin  = pe->pass_standin_allowed;
    pf->extra_cnt      = pe->pass_extra_color_count;
    bs_mem_zero(NULL, pf->extra_fmts, sizeof(pf->extra_fmts));
    if (pf->extra_cnt > 0u) {
        uint32_t ec = (pf->extra_cnt < BS_CORE_MAX_COLOR_ATTS) ? pf->extra_cnt : (BS_CORE_MAX_COLOR_ATTS - 1u);
        bs_mem_copy(NULL, pf->extra_fmts, sizeof(pf->extra_fmts),
                    pe->pass_extra_color_fmts, (uint64_t)ec * sizeof(uint32_t));
    }
}

/* ============================================================================
 * Lifecycle & Narrow Queries
 * ============================================================================ */

static void pe_prepare_direct_blit_cb(void *pass_ctx) { vk_pass_exec_quiesce((vk_pass_exec_t *)pass_ctx, VK_PASS_QUIESCE_ALL); }
static void pe_end_pass_cb(void *pass_ctx)            { vk_pass_exec_hal_end_pass((vk_pass_exec_t *)pass_ctx); }

vk_pass_exec_t *vk_pass_exec_create(const vk_pass_exec_deps_t *deps) {
    if (!deps) return NULL;
    vk_pass_exec_t *pe = (vk_pass_exec_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*pe));
    if (!pe) return NULL;
    pe->d                 = *deps;
    pe->pass_color_fmt    = BS_CORE_FMT_BGRA8_UNORM;
    pe->pass_sample_count = 1u;
    vk_pass_opt_deps_t od = {
        .frame = deps->frame, .shader_vt = deps->shader_vt, .mm = deps->mm, .rg = deps->rg, .anvil_stream = deps->anvil_stream,
        .tex = deps->tex, .rp = deps->rp, .desc = deps->desc,
        .liveness = deps->liveness, .analysis = deps->analysis, .hazards = deps->hazards,
        .pso = deps->pso, .strict_sync = deps->strict_sync, .tbdr_opt = deps->tbdr_opt,
        .get_enc = deps->get_enc, .get_frame_n = deps->get_frame_n, .cb_ctx = deps->cb_ctx,
        .prepare_direct_blit = pe_prepare_direct_blit_cb, .pass_ctx = pe,
    };
    pe->opt = vk_pass_opt_create(&od);
    vk_pass_coalesce_deps_t cd = {
        .frame = deps->frame, .pass_fusion = deps->pass_fusion, .mem = NULL, .rg = deps->rg, .anvil_stream = deps->anvil_stream,
        .tex = deps->tex, .hazards = deps->hazards, .liveness = deps->liveness, .nibbler = deps->nibbler,
        .strict_sync = deps->strict_sync, .tbdr_opt = deps->tbdr_opt,
        .get_enc = deps->get_enc, .get_frame_n = deps->get_frame_n, .cb_ctx = deps->cb_ctx,
        .end_pass = pe_end_pass_cb, .pass_ctx = pe,
    };
    pe->coal = pe->opt ? vk_pass_coalesce_create(&cd) : NULL;
    if (!pe->opt || !pe->coal) {
        vk_pass_coalesce_destroy(pe->coal);
        vk_pass_opt_destroy(pe->opt);
        bs_mem_host_free(NULL, pe);
        return NULL;
    }
    return pe;
}

void vk_pass_exec_destroy(vk_pass_exec_t *pe) {
    if (!pe) return;
    vk_pass_coalesce_destroy(pe->coal);
    vk_pass_opt_destroy(pe->opt);
    bs_mem_host_free(NULL, pe);
}

uint32_t vk_pass_exec_peek_view_mask(const vk_pass_exec_t *pe, const vk_cmd_hdr_t *h) {
    return (pe && pe->d.rp && h) ? p_vk_renderpass_peek_cmd_view_mask(pe->d.rp, h) : 0u;
}
int vk_pass_exec_is_in_pass(const vk_pass_exec_t *pe)         { return (pe && pe->in_pass) ? 1 : 0; }
int vk_pass_exec_is_logical_in_pass(const vk_pass_exec_t *pe) { return (pe && (pe->in_pass || pe->split_reopen_pending)) ? 1 : 0; }
int vk_pass_exec_is_pso_pending(const vk_pass_exec_t *pe)     { return (pe && pe->pass_pso_pending) ? 1 : 0; }
int vk_pass_exec_needs_prepare_draw(const vk_pass_exec_t *pe) {
    return (pe && (pe->split_reopen_pending || pe->pass_pso_pending || pe->pass_has_dyn_sp ||
                   pe->pass_is_attachmentless || p_vk_kit_sync_occ_is_suspended(pe->d.sync))) ? 1 : 0;
}
int vk_pass_exec_is_deferred_open(const vk_pass_exec_t *pe)   { return pe ? vk_pass_coalesce_is_deferred_open(pe->coal) : 0; }
int vk_pass_exec_is_mrt_sup_valid(const vk_pass_exec_t *pe){ return pe ? vk_pass_coalesce_is_mrt_sup_valid(pe->coal) : 0; }
uint32_t vk_pass_exec_depth_fmt(const vk_pass_exec_t *pe)  { return (pe && (pe->in_pass || pe->split_reopen_pending)) ? pe->pass_depth_fmt : 0u; }
int vk_pass_exec_has_depth_att(const vk_pass_exec_t *pe)   { return vk_pass_exec_depth_fmt(pe) != 0u ? 1 : 0; }

static uint32_t pe_depth_slot_fmt(const vk_pass_exec_t *pe, uint32_t vtex_slot,
                                  uint32_t phys_slot, uint32_t stencil_pack) {
    if (phys_slot == 0u || (stencil_pack & BS_CORE_DS_LOAD_NO_DEPTH) != 0u) return 0u;
    vk_tex_info_t dti;
    if (vtex_slot != 0u && p_vk_images_get_info(pe->d.tex, vtex_slot, &dti))
        return (dti.pixel_format == 253u) ? 0u : (dti.vk_format ? dti.vk_format : dti.pixel_format);
    return 252u;
}

void vk_pass_exec_get_pass_dims(const vk_pass_exec_t *pe, uint32_t *out_w, uint32_t *out_h) {
    if (out_w) *out_w = pe ? pe->pass_w : 0u;
    if (out_h) *out_h = pe ? pe->pass_h : 0u;
}

/* ============================================================================
 * Low-level Pass Boundaries & State Emitters
 * ============================================================================ */

void vk_pass_exec_hal_begin_pass(vk_pass_exec_t *pe, const bs_core_pass_desc_t *desc) {
    if (!pe || !desc || !pe->d.rg) return;
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (!enc) return;
    uint8_t pend_occ = pe->pend_pass_uses_occ;
    bs_buf_id hint_vis = pe->pend_pass_occ_vis_buf;
    pe->pend_pass_uses_occ = 0u; pe->pend_pass_occ_vis_buf.raw = 0ull;
    bs_core_pass_ext_t ext;
    if (pe->pend_pass_ext_valid) ext = pe->pend_pass_ext;
    else bs_mem_zero(NULL, &ext, sizeof(ext));
    bs_buf_id vis_id = { 0ull };
    int occ_attached = p_vk_kit_sync_occ_prepare_pass_ext(pe->d.sync, (int)pend_occ, hint_vis, &ext, &vis_id);
    if (occ_attached || pe->pend_pass_ext_valid) {
        bs_rate_map_id rm_id = (ext.rate_map_slot > 0u && pe->d.resolve_rate_map)
                                   ? pe->d.resolve_rate_map(pe->d.cb_ctx, ext.rate_map_slot, ext.rate_map_gen)
                                   : (bs_rate_map_id){ 0ull };
        (void)vk_mtl_emit_pass(pe->d.frame, pe->d.rg, p_vk_images_resolve_id_cb, pe->d.tex, enc, desc, &ext, vis_id, rm_id);
        pe->active_pass_ext       = ext;
        pe->active_pass_ext_valid = 1u;
        if (pe->pend_pass_ext_valid && pe->pend_vtx_amp_count > 1u &&
            pe->d.frame && pe->d.frame->enc_set_vertex_amplification) {
            pe->d.frame->enc_set_vertex_amplification(enc, pe->pend_vtx_amp_count, pe->pend_vtx_amp_maps);
        }
        pe->pend_pass_ext_valid = 0u;
        pe->pend_vtx_amp_count  = 0u;
    } else {
        (void)vk_mtl_emit_pass(pe->d.frame, pe->d.rg, p_vk_images_resolve_id_cb, pe->d.tex, enc, desc, NULL, (bs_buf_id){ 0ull }, (bs_rate_map_id){ 0ull });
        pe->active_pass_ext_valid = 0u;
    }
    p_vk_kit_sync_occ_on_begin_pass(pe->d.sync, enc, vis_id, pe_frame_n(pe));
    (void)bs_mem_copy(NULL, &pe->active_pass_bp, sizeof(pe->active_pass_bp), desc, sizeof(*desc));
    pe->active_pass_valid = 1u;
    pe->active_pso_id     = (bs_pso_id){ 0ull };
}

void vk_pass_exec_hal_end_pass(vk_pass_exec_t *pe) {
    if (!pe) return;
    p_vk_kit_sync_occ_on_end_pass(pe->d.sync);
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (enc && pe->d.rg) (void)pe->d.frame->emit_end_pass(pe->d.rg, enc);
}

void vk_pass_exec_hal_begin_internal_pass(vk_pass_exec_t *pe, const bs_core_pass_desc_t *desc) {
    struct bs_core_cmd_enc *enc = (pe && desc && pe->d.rg) ? pe_enc(pe) : NULL;
    if (enc) (void)vk_mtl_emit_pass(pe->d.frame, pe->d.rg, p_vk_images_resolve_id_cb, pe->d.tex, enc, desc, NULL, (bs_buf_id){ 0ull }, (bs_rate_map_id){ 0ull });
}
void vk_pass_exec_hal_end_internal_pass(vk_pass_exec_t *pe) {
    struct bs_core_cmd_enc *enc = (pe && pe->d.rg) ? pe_enc(pe) : NULL;
    if (enc) (void)pe->d.frame->emit_end_pass(pe->d.rg, enc);
}

static int pe_clip_scissor_slot(const vk_gfx_state_t *st, uint32_t idx,
                                uint32_t pw, uint32_t ph, bs_core_scissor_t *out) {
    if (!st->sc_set || !(st->sc_valid_mask & (1u << idx))) {
        *out = (bs_core_scissor_t){ 0u, 0u, pw, ph };
        return (pw > 0u && ph > 0u) ? 1 : 0;
    }
    const bs_core_scissor_t *s = &st->scs[idx];
    if (pw == 0u || ph == 0u || s->w == 0u || s->h == 0u || s->x >= pw || s->y >= ph) {
        *out = (bs_core_scissor_t){ 0u, 0u, 0u, 0u };
        return 0;
    }
    out->x = s->x;
    out->y = s->y;
    out->w = (s->w > pw - s->x) ? (pw - s->x) : s->w;
    out->h = (s->h > ph - s->y) ? (ph - s->y) : s->h;
    return 1;
}

void vk_pass_exec_set_viewports(const vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                const vk_cmd_viewport_t *c, uint32_t pkt_size,
                                uint8_t *out_vp_neg_changed) {
    if (out_vp_neg_changed) *out_vp_neg_changed = 0u;
    if (!st || !c || pkt_size < (uint32_t)sizeof(*c)) return;
    int exact = (c->first_vp & VK_WIRE_VP_EXACT_COUNT_BIT) != 0u;
    uint32_t first = c->first_vp & ~VK_WIRE_VP_EXACT_COUNT_BIT;
    uint32_t cnt   = c->vp_count ? c->vp_count : 1u;
    uint32_t tail  = (pkt_size - (uint32_t)sizeof(*c)) / (6u * (uint32_t)sizeof(float));
    if (cnt > 1u + tail) cnt = 1u + tail;
    const float *ev = (const float *)(c + 1);
    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t idx = first + i;
        if (idx >= BS_CORE_MAX_VIEWPORTS) break;
        float x  = (i == 0u) ? c->x     : ev[(i - 1u) * 6u + 0u];
        float y  = (i == 0u) ? c->y     : ev[(i - 1u) * 6u + 1u];
        float w  = (i == 0u) ? c->w     : ev[(i - 1u) * 6u + 2u];
        float h  = (i == 0u) ? c->h_vp  : ev[(i - 1u) * 6u + 3u];
        float zn = (i == 0u) ? c->min_z : ev[(i - 1u) * 6u + 4u];
        float zf = (i == 0u) ? c->max_z : ev[(i - 1u) * 6u + 5u];
        float ny = 0.0f, nh = 0.0f;
        uint32_t vp_neg = 0u;
        vk_normalize_viewport_y(y, h, &ny, &nh, &vp_neg);
        st->vps[idx] = (bs_core_viewport_t){ x, ny, w, nh, zn, zf };
        st->vp_valid_mask |= (uint16_t)(1u << idx);
        if (idx == 0u) {
            if (out_vp_neg_changed && st->cur_vp_neg != (uint8_t)vp_neg) *out_vp_neg_changed = 1u;
            st->cur_vp_neg = (uint8_t)vp_neg;
        }
    }
    uint32_t end_i = (first + cnt > BS_CORE_MAX_VIEWPORTS) ? BS_CORE_MAX_VIEWPORTS : (first + cnt);
    if (exact) st->vp_count = (uint8_t)(end_i ? end_i : 1u);
    else if (end_i > st->vp_count) st->vp_count = (uint8_t)end_i;
    st->vp_set = 1u;
    if (c->sc_w > 0u && c->sc_h > 0u) {
        st->scs[0] = (bs_core_scissor_t){ c->sc_x, c->sc_y, c->sc_w, c->sc_h };
        st->sc_valid_mask |= 1u;
        if (st->sc_count < 1u) st->sc_count = 1u;
        st->sc_set = 1u;
    }
    if (pe && pe->in_pass) vk_pass_exec_emit_vp_sc(pe, st);
}

void vk_pass_exec_set_scissors(const vk_pass_exec_t *pe, vk_gfx_state_t *st,
                               const vk_cmd_scissor_t *c, uint32_t pkt_size) {
    if (!st || !c || pkt_size < (uint32_t)sizeof(*c)) return;
    int exact = (c->first_sc & VK_WIRE_VP_EXACT_COUNT_BIT) != 0u;
    uint32_t first = c->first_sc & ~VK_WIRE_VP_EXACT_COUNT_BIT;
    uint32_t cnt   = c->sc_count ? c->sc_count : 1u;
    uint32_t tail  = (pkt_size - (uint32_t)sizeof(*c)) / 16u;
    if (cnt > 1u + tail) cnt = 1u + tail;
    const uint32_t *es = (const uint32_t *)(c + 1);
    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t idx = first + i;
        if (idx >= BS_CORE_MAX_VIEWPORTS) break;
        int32_t  sx = (i == 0u) ? c->x    : (int32_t)es[(i - 1u) * 4u + 0u];
        int32_t  sy = (i == 0u) ? c->y    : (int32_t)es[(i - 1u) * 4u + 1u];
        uint32_t sw = (i == 0u) ? c->w    : es[(i - 1u) * 4u + 2u];
        uint32_t sh = (i == 0u) ? c->h_sc : es[(i - 1u) * 4u + 3u];
        vk_clip_signed_scissor(sx, sy, sw, sh,
                               &st->scs[idx].x, &st->scs[idx].y, &st->scs[idx].w, &st->scs[idx].h);
        st->sc_valid_mask |= (uint16_t)(1u << idx);
    }
    uint32_t end_i = (first + cnt > BS_CORE_MAX_VIEWPORTS) ? BS_CORE_MAX_VIEWPORTS : (first + cnt);
    if (exact) st->sc_count = (uint8_t)(end_i ? end_i : 1u);
    else if (end_i > st->sc_count) st->sc_count = (uint8_t)end_i;
    st->sc_set = 1u;
    if (pe && pe->in_pass) vk_pass_exec_emit_vp_sc(pe, st);
}

void vk_pass_exec_emit_vp_sc(const vk_pass_exec_t *pe, vk_gfx_state_t *st) {
    if (!pe || !st) return;
    uint32_t dw = 800u, dh = 600u;
    pe_display_dim(pe, &dw, &dh);
    uint32_t pw = pe->pass_w ? pe->pass_w : dw;
    uint32_t ph = pe->pass_h ? pe->pass_h : dh;
    uint32_t vn = st->vp_count ? (uint32_t)st->vp_count : 1u;
    uint32_t sn = st->sc_count ? (uint32_t)st->sc_count : 1u;
    uint32_t n  = (vn > sn) ? vn : sn;
    if (n > BS_CORE_MAX_VIEWPORTS) n = BS_CORE_MAX_VIEWPORTS;
    uint32_t mtl_cull = (st->cur_cull_mode > 2u || st->cur_wide_line) ? BS_CORE_CULL_NONE : st->cur_cull_mode;
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (n <= 1u) {
        bs_core_scissor_t s0;
        int ok = pe_clip_scissor_slot(st, 0u, pw, ph, &s0);
        st->sc_empty = (st->sc_set && !ok) ? 1u : 0u;
        bs_core_viewport_scissor_t vp = {
            st->vps[0].x, st->vps[0].y, st->vps[0].w, st->vps[0].h, st->vps[0].znear, st->vps[0].zfar,
            s0.x, s0.y, s0.w, s0.h, mtl_cull, st->cur_front_face
        };
        if (enc && pe->d.frame && pe->d.frame->enc_set_viewport_scissor) {
            pe->d.frame->enc_set_viewport_scissor(enc, &vp);
        }
        return;
    }
    bs_core_viewports_scissors_t mvs;
    bs_mem_zero(NULL, &mvs, sizeof(mvs));
    mvs.vp_count  = n;
    mvs.sc_count  = n;
    mvs.cull_mode = mtl_cull;
    mvs.winding   = st->cur_front_face;
    int any_sc_ok = 0;
    for (uint32_t i = 0u; i < n; i++) {
        if (st->vp_set && (st->vp_valid_mask & (1u << i))) {
            mvs.vps[i] = st->vps[i];
        } else {
            mvs.vps[i] = (bs_core_viewport_t){ 0.0f, 0.0f, (float)pw, (float)ph, 0.0f, 1.0f };
        }
        if (pe_clip_scissor_slot(st, i, pw, ph, &mvs.scs[i])) any_sc_ok = 1;
    }
    st->sc_empty = (st->sc_set && !any_sc_ok) ? 1u : 0u;
    if (enc && pe->d.frame && pe->d.frame->enc_set_viewports_scissors) {
        pe->d.frame->enc_set_viewports_scissors(enc, &mvs);
    }
}

void vk_pass_exec_emit_raster_state(const vk_pass_exec_t *pe, const vk_gfx_state_t *st, uint32_t mask) {
    if (!pe || !st) return;
    bs_core_raster_state_t rs;
    bs_mem_zero(NULL, &rs, sizeof(rs));
    rs.mask = mask;
    rs.depth_bias = st->cur_depth_bias_en ? st->cur_depth_bias : 0.0f;
    rs.slope_scale = st->cur_depth_bias_en ? st->cur_slope_scale : 0.0f;
    rs.bias_clamp = st->cur_depth_bias_en ? st->cur_bias_clamp : 0.0f;
    rs.depth_clip_clamp = st->cur_depth_clip_clamp; rs.fill_mode_lines = st->cur_wide_line ? 0u : st->cur_fill_mode_lines;
    bs_mem_copy(NULL, rs.blend_rgba, sizeof(rs.blend_rgba), st->cur_blend_rgba, sizeof(rs.blend_rgba));
    if (st->cur_depth_bounds_en && !st->cur_depth_bounds_empty && vk_pass_exec_has_depth_att(pe)) {
        float mn = st->cur_depth_bounds_min < 0.0f ? 0.0f : st->cur_depth_bounds_min;
        float mx = st->cur_depth_bounds_max > 1.0f ? 1.0f : st->cur_depth_bounds_max;
        rs.depth_bounds_min = mn; rs.depth_bounds_max = (mx >= mn) ? mx : mn;
    } else { rs.depth_bounds_min = 0.0f; rs.depth_bounds_max = 1.0f; }
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (enc && pe->d.frame && pe->d.frame->enc_set_raster_state) pe->d.frame->enc_set_raster_state(enc, &rs);
}

int vk_pass_exec_pso_matches_pass(const vk_pass_exec_t *pe, uint32_t base_slot, uint8_t vp_neg) {
    if (!pe || !pe->in_pass) return 1;
    vk_pso_pass_fmt_t pf;
    pe_fill_pass_fmt(pe, vp_neg, &pf);
    return p_vk_gfx_pipes_matches_pass(pe->d.pso, base_slot, &pf);
}

int vk_pass_exec_resolve_compat_pso(const vk_pass_exec_t *pe, uint32_t base_slot, uint32_t base_gen,
                                    uint8_t vp_neg, uint32_t *out_slot, uint32_t *out_gen,
                                    uint32_t *out_standin) {
    if (!pe || !pe->in_pass) { *out_slot = base_slot; *out_gen = base_gen; if (out_standin) *out_standin = 0u; return 1; }
    vk_pso_pass_fmt_t pf;
    pe_fill_pass_fmt(pe, vp_neg, &pf);
    bs_core_set_pso_t pso;
    int rc = p_vk_gfx_pipes_resolve_pass_compat(pe->d.pso, base_slot, base_gen, &pf, &pso);
    *out_slot = pso.pso_slot;
    *out_gen  = pso.pso_gen;
    if (out_standin) *out_standin = pso.stand_in_pso_slot;
    return rc;
}

void vk_pass_exec_flush_pending_pso(vk_pass_exec_t *pe, const vk_gfx_state_t *st) {
    if (!pe || !st || !pe->pass_pso_pending) return;
    pe->pass_pso_pending = 0u;
    if (!pe->in_pass || st->cur_pso_slot == 0u) return;
    uint32_t ps = st->cur_pso_slot, pg = st->cur_pso_gen, si = 0u;
    vk_pass_exec_resolve_compat_pso(pe, ps, pg, st->cur_vp_neg, &ps, &pg, &si);
    bs_core_set_pso_t pso = { ps, pg, si, si ? 1u : 0u };
    vk_pass_exec_set_pso(pe, &pso);
}

void vk_pass_exec_note_pipe_bound(vk_pass_exec_t *pe) { if (pe) { pe->pass_bound_pipe = 1u; pe->pass_pso_pending = 0u; } }
void vk_pass_exec_quiesce(vk_pass_exec_t *pe, uint32_t flags) { if (pe) vk_pass_coalesce_quiesce(pe->coal, flags); }
void vk_pass_exec_flush_mrt_sup(vk_pass_exec_t *pe)           { if (pe) vk_pass_coalesce_flush_mrt_sup(pe->coal); }
void vk_pass_exec_break_deferred_pass(vk_pass_exec_t *pe)     { if (pe) vk_pass_coalesce_break_deferred(pe->coal); }
void vk_pass_exec_clear_deferred_flags(vk_pass_exec_t *pe)    { if (pe) vk_pass_coalesce_clear_deferred(pe->coal); }

static void pe_reset_pass_flags(vk_pass_exec_t *pe) {
    pe->in_pass = 0u; pe->pass_pso_pending = 0u; pe->active_pass_valid = 0u;
    pe->active_pso_id = (bs_pso_id){ 0ull };
    pe->active_pass_user_sp = 0u; pe->pass_has_dyn_sp = 0u; pe->active_sp_cnt = 0u;
    pe->pass_has_occ_clear = 0u; pe->pass_is_attachmentless = 0u; pe->pass_standin_allowed = 0u; pe->pass_depth_fmt = 0u;
    pe->pass_rem_frag_barriers = 0u; pe->dyn_ren_active = 0u; pe->dyn_locs_remapped = 0u;
    pe->dyn_flex_map_active = 0u; pe->dyn_phys_reordered = 0u;
    pe->dyn_map_cnt = 0u; pe->mrt_flex_map_active = 0u; pe->mrt_map_cnt = 0u;
    pe->dyn_att_cnt = 0u; pe->active_view_mask = 0u;
}

void vk_pass_exec_reset_cmdbuf_fuse(vk_pass_exec_t *pe) {
    if (!pe) return;
    vk_pass_opt_reset_cmdbuf_fuse(pe->opt);
    if (!pe->in_pass) { pe->pend_pass_ext_valid = 0u; pe->pend_vtx_amp_count = 0u; }
}

void vk_pass_exec_on_end_frame(vk_pass_exec_t *pe) {
    if (!pe) return;
    uint64_t fn = pe_frame_n(pe);
    for (uint32_t ri = 0u; ri < pe->dyn_extra_res_cnt; ri++) {
        if (pe->dyn_extra_res[ri].is_int == 2u) {
            p_vk_images_release_transient_slot(pe->d.tex, pe->dyn_extra_res[ri].src_slot, fn);
        }
    }
    pe->dyn_extra_res_cnt = 0u;
    vk_pass_coalesce_on_end_frame(pe->coal);
    pe_reset_pass_flags(pe);
    pe->pend_pass_ext_valid = 0u; pe->pend_vtx_amp_count = 0u;
    pe->split_reopen_pending = 0u; pe->mv_saved_ext_valid = 0u;
}

int vk_pass_exec_close_for_ring_flush(vk_pass_exec_t *pe) {
    if (!pe) return 0;
    int was_in_pass = (pe->in_pass && pe->active_pass_valid) ? 1 : 0;
    if (pe->in_pass) vk_pass_exec_hal_end_pass(pe);
    else vk_pass_exec_quiesce(pe, VK_PASS_QUIESCE_ALL);
    return was_in_pass;
}

static void pe_strip_for_split(bs_core_pass_desc_t *bp, bs_core_pass_ext_t *ext, int has_ext) {
    if (bp->color_tex_slot != 0xFFFFFFFFu) bp->store_action = BS_CORE_STORE_STORE;
    bp->resolve_tex_slot = 0u; bp->resolve_tex_gen = 0u;
    if (bp->depth_tex_slot != 0u) {
        bp->depth_store_action = (bp->depth_store_action & 0x100u)
            ? (0x100u | (BS_CORE_STORE_STORE << 4) | BS_CORE_STORE_STORE) : BS_CORE_STORE_STORE;
    }
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].tex_slot != 0u) bp->extra_colors[ei].store_action = BS_CORE_STORE_STORE;
        bp->extra_colors[ei].resolve_tex_slot = 0u; bp->extra_colors[ei].resolve_tex_gen = 0u;
    }
    if (has_ext && ext) ext->depth_resolve_tex_slot = 0u;
}

static void pe_restore_depth_stencil_state(vk_pass_exec_t *pe, const vk_gfx_state_t *st) {
    if (st->cur_ds_slot != 0u) {
        bs_core_set_ds_t ds = { st->cur_ds_slot, st->cur_ds_gen ? st->cur_ds_gen : 1u, st->cur_stencil_ref, 0u };
        pe_set_ds(pe, &ds);
    } else {
        uint32_t dslot = (st->cur_depth_test || st->cur_depth_write)
            ? (VK_INT_DS_BASE + (st->cur_depth_test ? (st->cur_depth_op & 7u) : 7u) * 2u +
               (st->cur_depth_write ? 1u : 0u))
            : VK_INT_DS_OFF;
        bs_core_set_ds_t ds = { dslot, 1u, st->cur_stencil_ref, 0u };
        pe_set_ds(pe, &ds);
    }
}

static void pe_rebind_gfx_state(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                int eager_compat_pso, int rebind_push_and_vbs) {
    if (st->cur_pso_slot != 0u) {
        if (eager_compat_pso) {
            uint32_t ps = st->cur_pso_slot, pg = st->cur_pso_gen, si = 0u;
            vk_pass_exec_resolve_compat_pso(pe, ps, pg, st->cur_vp_neg, &ps, &pg, &si);
            bs_core_set_pso_t pso = { ps, pg, si, si ? 1u : 0u };
            vk_pass_exec_set_pso(pe, &pso);
        } else if (vk_pass_exec_pso_matches_pass(pe, st->cur_pso_slot, st->cur_vp_neg)) {
            pe->pass_pso_pending = 0u;
            uint32_t sg = 0u, si = pe->pass_standin_allowed ? p_vk_gfx_pipes_standin_for(pe->d.pso, st->cur_pso_slot, &sg) : 0u;
            bs_core_set_pso_t pso = { st->cur_pso_slot, st->cur_pso_gen, si, sg };
            vk_pass_exec_set_pso(pe, &pso);
        } else {
            pe->pass_pso_pending = 1u;
        }
        p_vk_gfx_pipes_emit_gfx_spec_ubo(pe->d.pso, st->cur_vgpso_id, st->cur_pso_slot);
    } else if (!eager_compat_pso) {
        pe->pass_pso_pending = 0u;
    }
    if (eager_compat_pso || st->cur_pso_slot != 0u) {
        pe_restore_depth_stencil_state(pe, st);
    }
    vk_pass_exec_emit_vp_sc(pe, st);
    if (st->cur_raster_dirty) {
        vk_pass_exec_emit_raster_state(pe, st, BS_CORE_RASTER_DEPTH_BIAS_BIT | BS_CORE_RASTER_DEPTH_CLIP_BIT |
                                               BS_CORE_RASTER_BLEND_COLOR_BIT | BS_CORE_RASTER_FILL_MODE_BIT |
                                               BS_CORE_RASTER_DEPTH_BOUNDS_BIT);
    }
    if (st->cur_view_active) {
        pe_inline_bytes(pe, P_VK_BIND_VIEW_IDX_BUF_IDX, &st->cur_view_index, 4u);
    }
    if (!rebind_push_and_vbs) return;
    if (st->push_len > 0u) {
        p_vk_shader_sched_emit_push_const(pe->d.comp, pe->d.frame, pe_enc(pe), st->push_buf, st->push_len);
    }
    for (uint32_t bi = 0u; bi < P_VK_BIND_MAX_PULL_BINDS; bi++) {
        if (st->cur_vb_valid[bi]) {
            pe_set_buf_arg(pe, p_vk_kit_spirv_vtx_buf_idx(bi),
                           st->cur_vb_buf[bi], st->cur_vb_off[bi],
                           st->cur_vb_slot[bi], st->cur_vb_gen[bi]);
        }
    }
}

static void pe_prepare_split_desc(vk_pass_exec_t *pe, int is_final, bs_core_pass_desc_t *out_rbp) {
    (void)bs_mem_copy(NULL, out_rbp, sizeof(*out_rbp), &pe->active_pass_final_bp, sizeof(*out_rbp));
    out_rbp->load_action = BS_CORE_LOAD_LOAD;
    if (out_rbp->depth_tex_slot != 0u) {
        uint32_t omit = out_rbp->depth_load_action & (BS_CORE_DS_LOAD_NO_STENCIL | BS_CORE_DS_LOAD_NO_DEPTH);
        out_rbp->depth_load_action = ((out_rbp->depth_load_action & BS_CORE_DS_LOAD_STENCIL_VALID)
            ? (BS_CORE_DS_LOAD_STENCIL_VALID | (BS_CORE_LOAD_LOAD << 4) | BS_CORE_LOAD_LOAD) : BS_CORE_LOAD_LOAD) | omit;
    }
    for (uint32_t ei = 0u; ei < out_rbp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (out_rbp->extra_colors[ei].tex_slot != 0u) out_rbp->extra_colors[ei].load_action = BS_CORE_LOAD_LOAD;
    }
    if (pe->active_pass_final_ext_valid) { pe->pend_pass_ext = pe->active_pass_final_ext; pe->pend_pass_ext_valid = 1u; }
    if (!is_final) pe_strip_for_split(out_rbp, &pe->pend_pass_ext, pe->pend_pass_ext_valid);
}

static void pe_copy_sp(bs_core_sample_pos_t dst[8], const bs_core_sample_pos_t *src, uint32_t n) {
    if (n > 0u) bs_mem_copy(NULL, dst, 8u * sizeof(bs_core_sample_pos_t), src, (uint64_t)n * sizeof(bs_core_sample_pos_t));
}

static void pe_apply_sp_to_ext(vk_pass_exec_t *pe, uint8_t cnt, const bs_core_sample_pos_t *pos) {
    if (cnt > 0u) {
        if (!pe->pend_pass_ext_valid) bs_mem_zero(NULL, &pe->pend_pass_ext, sizeof(pe->pend_pass_ext));
        pe->pend_pass_ext.sample_pos_count = cnt;
        pe_copy_sp(pe->pend_pass_ext.sample_positions, pos, cnt);
        pe->pend_pass_ext_valid = 1u;
    } else if (pe->pend_pass_ext_valid) {
        pe->pend_pass_ext.sample_pos_count = 0u;
    }
}

static uint8_t pe_resolve_want_sp(const vk_pass_exec_t *pe, const vk_gfx_state_t *st, bs_core_sample_pos_t out_pos[8]) {
    uint32_t psc = pe->pass_sample_count;
    int sc_ok = (psc == 2u || psc == 4u || psc == 8u);
    if (st->cur_sl_enable) {
        uint8_t n = st->cur_sl_dynamic ? st->cur_sl_dyn_cnt : st->cur_sl_static_cnt;
        if (!sc_ok || n != psc) return 0u;
        pe_copy_sp(out_pos, st->cur_sl_dynamic ? st->cur_sl_dyn : st->cur_sl_static, n);
        return n;
    }
    if (pe->active_pass_user_sp) { pe_copy_sp(out_pos, pe->active_sp, pe->active_sp_cnt); return pe->active_sp_cnt; }
    if (sc_ok && st->cur_line_raster_mode == 2u) {
        for (uint32_t i = 0u; i < psc; i++) out_pos[i] = (bs_core_sample_pos_t){ 0.5f, 0.5f };
        return (uint8_t)psc;
    }
    return 0u;
}

static void pe_prepare_sp_pass_open(vk_pass_exec_t *pe, const vk_pass_scan_result_t *psr) {
    pe->active_pass_user_sp = (pe->pend_pass_ext_valid && pe->pend_pass_ext.sample_pos_count > 0u) ? 1u : 0u;
    pe->active_sp_cnt = 0u;
    if (pe->active_pass_user_sp) {
        uint32_t n = (pe->pend_pass_ext.sample_pos_count <= 8u) ? pe->pend_pass_ext.sample_pos_count : 8u;
        pe->active_sp_cnt = (uint8_t)n;
        pe_copy_sp(pe->active_sp, pe->pend_pass_ext.sample_positions, n);
    }
    uint32_t psc = pe->pass_sample_count;
    int sc_ok = (psc == 2u || psc == 4u || psc == 8u);
    pe->pass_has_dyn_sp = (sc_ok && (psr->pass_has_sample_locs || psr->pass_bres_mask == 3u)) ? 1u : 0u;
    if (!pe->active_pass_user_sp && !pe->pass_has_dyn_sp && sc_ok && psr->pass_bres_mask == 1u) {
        pe->active_sp_cnt = (uint8_t)psc;
        for (uint32_t i = 0u; i < psc; i++) pe->active_sp[i] = (bs_core_sample_pos_t){ 0.5f, 0.5f };
        pe_apply_sp_to_ext(pe, pe->active_sp_cnt, pe->active_sp);
    }
}

static void pe_open_pass_with_split(vk_pass_exec_t *pe, const bs_core_pass_desc_t *bp,
                                    const vk_pass_scan_result_t *psr, uint8_t want_occ) {
    pe->pend_pass_uses_occ     = want_occ; pe->pend_pass_occ_vis_buf = psr->pass_occ_vis_buf;
    pe->pass_has_occ_clear     = ((want_occ && psr->pass_has_clear_att) || psr->pass_has_occ_switch) ? 1u : 0u;
    pe->pass_rem_frag_barriers = psr->pass_frag_barrier_cnt;
    pe_prepare_sp_pass_open(pe, psr);
    (void)bs_mem_copy(NULL, &pe->active_pass_final_bp, sizeof(pe->active_pass_final_bp), bp, sizeof(*bp));
    pe->active_pass_final_ext       = pe->pend_pass_ext;
    pe->active_pass_final_ext_valid = pe->pend_pass_ext_valid;
    bs_core_pass_desc_t open_bp;
    const bs_core_pass_desc_t *use_bp = bp;
    if (pe->pass_rem_frag_barriers > 0u || psr->pass_has_set_locs || pe->pass_has_dyn_sp || pe->pass_has_occ_clear) {
        (void)bs_mem_copy(NULL, &open_bp, sizeof(open_bp), bp, sizeof(*bp));
        pe_strip_for_split(&open_bp, &pe->pend_pass_ext, pe->pend_pass_ext_valid);
        use_bp = &open_bp;
    }
    vk_pass_exec_hal_begin_pass(pe, use_bp);
    if (pe->active_pass_ext_valid && pe->active_pass_ext.visibility_buf_slot != 0u) {
        bs_core_pass_ext_t *fe = &pe->active_pass_final_ext;
        if (!pe->active_pass_final_ext_valid) bs_mem_zero(NULL, fe, sizeof(*fe));
        fe->visibility_buf_slot = pe->active_pass_ext.visibility_buf_slot; fe->visibility_buf_gen = pe->active_pass_ext.visibility_buf_gen;
        fe->visibility_type = pe->active_pass_ext.visibility_type; pe->active_pass_final_ext_valid = 1u;
    }
}

static void pe_mark_pass_written_hazards(vk_pass_exec_t *pe, const pe_begin_ctx_t *ctx,
                                         const bs_core_pass_desc_t *bp, int depth_ro_pass) {
    const vk_cmd_begin_pass_t *c = ctx->c;
    int has_ycbcr = p_vk_images_has_ycbcr_views(pe->d.tex);
    if (bp->color_tex_slot != 0xFFFFFFFFu && bp->store_action != BS_CORE_STORE_DONT_CARE) {
        vk_pass_hazards_mark_vtex_dirty(pe->d.hazards, c->color_slot, bp->color_tex_slot);
        if (has_ycbcr && c->color_slot != 0u) p_vk_images_mark_written(pe->d.tex, c->color_slot);
    }
    if (bp->resolve_tex_slot != 0u) {
        vk_pass_hazards_mark_vtex_dirty(pe->d.hazards, c->resolve_slot, bp->resolve_tex_slot);
        if (has_ycbcr && c->resolve_slot != 0u) p_vk_images_mark_written(pe->d.tex, c->resolve_slot);
    }
    if (pe->active_pass_ext_valid && pe->active_pass_ext.depth_resolve_tex_slot != 0u) {
        vk_pass_hazards_mark_vtex_dirty(pe->d.hazards, c->depth_resolve_slot,
                                        pe->active_pass_ext.depth_resolve_tex_slot);
    }
    if (bp->depth_tex_slot != 0u) {
        if (depth_ro_pass) {
            vk_pass_hazards_mark_tex_read(pe->d.hazards, bp->depth_tex_slot, c->depth_slot);
        } else if ((bp->depth_store_action & 3u) != BS_CORE_STORE_DONT_CARE ||
                   ((bp->depth_store_action & 0x100u) && (((bp->depth_store_action >> 4) & 3u) != BS_CORE_STORE_DONT_CARE))) {
            vk_pass_hazards_mark_vtex_dirty(pe->d.hazards, c->depth_slot, bp->depth_tex_slot);
        }
    }
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].tex_slot != 0u && bp->extra_colors[ei].store_action != BS_CORE_STORE_DONT_CARE) {
            vk_pass_hazards_mark_vtex_dirty(pe->d.hazards, ctx->extra_vtex_slots[ei], bp->extra_colors[ei].tex_slot);
            if (has_ycbcr && ctx->extra_vtex_slots[ei] != 0u) p_vk_images_mark_written(pe->d.tex, ctx->extra_vtex_slots[ei]);
        }
        if (bp->extra_colors[ei].resolve_tex_slot != 0u) {
            uint32_t rv = c->extra_colors[ei].resolve_tex_slot;
            vk_pass_hazards_mark_vtex_dirty(pe->d.hazards, rv, bp->extra_colors[ei].resolve_tex_slot);
            if (has_ycbcr && rv != 0u) p_vk_images_mark_written(pe->d.tex, rv);
        }
    }
    if (has_ycbcr && ctx->psr.pass_has_side_effects) p_vk_images_bump_all_ycbcr_epochs(pe->d.tex);
}

static void pe_emit_color_map(const vk_pass_exec_t *pe, uint32_t count, const uint8_t *l2p) {
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (!enc) return;
    if (pe->d.rg && pe->d.pass_fusion && pe->d.pass_fusion->emit_color_attachment_map) {
        (void)pe->d.pass_fusion->emit_color_attachment_map(pe->d.rg, enc, count, l2p);
    } else if (pe->d.frame && pe->d.frame->enc_set_color_attachment_map) {
        pe->d.frame->enc_set_color_attachment_map(enc, count, l2p);
    }
}

static void pe_reopen_split_pass(vk_pass_exec_t *pe, vk_gfx_state_t *st, int is_final) {
    if (!pe || !st) return;
    bs_core_pass_desc_t rbp;
    pe_prepare_split_desc(pe, is_final, &rbp);
    pe_apply_sp_to_ext(pe, pe->active_sp_cnt, pe->active_sp);
    vk_pass_exec_hal_begin_pass(pe, &rbp);
    if (pe->dyn_flex_map_active && pe->dyn_map_cnt > 0u) {
        pe_emit_color_map(pe, pe->dyn_map_cnt, pe->dyn_l2p);
    } else if (pe->mrt_flex_map_active && pe->mrt_map_cnt > 0u) {
        pe_emit_color_map(pe, pe->mrt_map_cnt, pe->mrt_l2p);
    }
    pe_rebind_gfx_state(pe, st, 1, 1);
}

void vk_pass_exec_prepare_draw(vk_pass_exec_t *pe, vk_gfx_state_t *st) {
    if (!pe || !st) return;
    if (pe->pass_has_dyn_sp) {
        bs_core_sample_pos_t wpos[8];
        uint8_t wcnt = pe_resolve_want_sp(pe, st, wpos);
        if (wcnt != pe->active_sp_cnt ||
            (wcnt > 0u && bs_mem_cmp(wpos, pe->active_sp, (uint64_t)wcnt * sizeof(bs_core_sample_pos_t)) != 0)) {
            if (pe->in_pass) { vk_pass_exec_hal_end_pass(pe); pe->in_pass = 0u; }
            pe->active_sp_cnt = wcnt;
            pe_copy_sp(pe->active_sp, wpos, wcnt);
            pe->split_reopen_pending = 1u;
        }
    }
    if (pe->pass_is_attachmentless && st->cur_pso_sample_count > 0u &&
        (uint32_t)st->cur_pso_sample_count != pe->pass_sample_count) {
        if (pe->in_pass) {
            vk_pass_exec_hal_end_pass(pe);
            pe->in_pass = 0u;
        }
        pe->pass_sample_count = (uint32_t)st->cur_pso_sample_count;
        pe->active_pass_final_ext.default_raster_sample_count = pe->pass_sample_count;
        pe->active_pass_final_ext_valid = 1u;
        pe->split_reopen_pending = 1u;
    }
    if (pe->in_pass && p_vk_kit_sync_occ_is_suspended(pe->d.sync)) {
        vk_pass_exec_hal_end_pass(pe);
        pe->in_pass              = 0u;
        pe->split_reopen_pending = 1u;
    }
    if (pe->split_reopen_pending) {
        pe->split_reopen_pending = 0u;
        pe->pass_pso_pending     = 0u;
        pe->in_pass              = 1u;
        pe_reopen_split_pass(pe, st, pe->pass_rem_frag_barriers == 0u && !pe->pass_has_dyn_sp && !pe->pass_has_occ_clear);
        return;
    }
    if (pe->pass_pso_pending) {
        vk_pass_exec_flush_pending_pso(pe, st);
    }
}

void vk_pass_exec_reopen_after_ring_flush(vk_pass_exec_t *pe, vk_gfx_state_t *st) {
    if (!pe || !st) return;
    pe_reopen_split_pass(pe, st, pe->pass_rem_frag_barriers == 0u);
}

/* ============================================================================
 * CLEAR_ATT & SET_PASS_EXT
 * ============================================================================ */

static void pe_emit_clear_raster_reset(const vk_pass_exec_t *pe) {
    bs_core_raster_state_t rs = {
        .mask = BS_CORE_RASTER_FILL_MODE_BIT | BS_CORE_RASTER_DEPTH_BOUNDS_BIT,
        .depth_bounds_max = 1.0f,
    };
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (enc && pe->d.frame && pe->d.frame->enc_set_raster_state) pe->d.frame->enc_set_raster_state(enc, &rs);
}

static void pe_fill_clear_pso_desc(const vk_pass_exec_t *pe, uint32_t depth_only,
                                   uint32_t target_att, uint32_t base_lay, uint32_t layer_cnt,
                                   vk_clear_pso_desc_t *cdesc) {
    bs_mem_zero(NULL, cdesc, sizeof(*cdesc));
    cdesc->sample_count = pe->pass_sample_count;
    cdesc->flags        = (depth_only ? VK_CLEAR_PSO_FLAG_DEPTH_ONLY : 0u) |
                          ((layer_cnt > 1u || base_lay > 0u) ? VK_CLEAR_PSO_FLAG_LAYERED : 0u);
    cdesc->target_att   = target_att;
    if (pe->dyn_flex_map_active && pe->dyn_att_cnt > 0u) {
        uint32_t n = (pe->dyn_att_cnt <= BS_CORE_MAX_COLOR_ATTS) ? pe->dyn_att_cnt : BS_CORE_MAX_COLOR_ATTS;
        cdesc->color_fmt = pe->dyn_atts[0].mtl_fmt;
        cdesc->extra_cnt = (n > 1u) ? (n - 1u) : 0u;
        for (uint32_t ei = 0u; ei < cdesc->extra_cnt; ei++) cdesc->extra_fmts[ei] = pe->dyn_atts[ei + 1u].mtl_fmt;
    } else {
        cdesc->color_fmt = pe->pass_color_fmt;
        cdesc->extra_cnt = (pe->pass_extra_color_count <= BS_CORE_MAX_COLOR_ATTS - 1u)
                             ? pe->pass_extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
        if (cdesc->extra_cnt > 0u) {
            bs_mem_copy(NULL, cdesc->extra_fmts, sizeof(cdesc->extra_fmts),
                        pe->pass_extra_color_fmts, (uint64_t)cdesc->extra_cnt * sizeof(uint32_t));
        }
    }
}

void vk_pass_exec_clear_att(vk_pass_exec_t *pe, vk_gfx_state_t *st, const vk_cmd_clear_att_t *c) {
    if (!pe || !st || !c || (!pe->in_pass && !pe->split_reopen_pending)) return;
    uint32_t depth_only = ((c->aspect_mask & 1u) == 0u) ? 1u : 0u;
    uint32_t target_att = depth_only ? 0u : c->color_attachment;
    if (!depth_only && pe->dyn_ren_active && pe->dyn_locs_remapped && !pe->dyn_flex_map_active) {
        if (target_att >= pe->dyn_att_cnt || pe->dyn_locs[target_att] >= BS_CORE_MAX_COLOR_ATTS) {
            if ((c->aspect_mask & 6u) == 0u) return;
            depth_only = 1u; target_att = 0u;
        } else {
            target_att = pe->dyn_locs[target_att];
        }
    }
    if (!depth_only) {
        if (target_att >= BS_CORE_MAX_COLOR_ATTS) return;
        int att_valid = pe->dyn_flex_map_active
            ? (target_att < pe->dyn_att_cnt && pe->dyn_atts[target_att].vtex_slot != 0u)
            : ((target_att == 0u) ? (pe->pass_color_fmt != 0xFFFFFFFFu)
               : ((target_att - 1u) < pe->pass_extra_color_count && pe->pass_extra_color_fmts[target_att - 1u] != 0u));
        if (!att_valid) {
            if ((c->aspect_mask & 6u) == 0u) return;
            depth_only = 1u; target_att = 0u;
        }
    }
    uint32_t base_lay  = st->cur_view_active ? 0u : c->base_layer;
    uint32_t layer_cnt = st->cur_view_active ? 1u : (c->layer_count ? c->layer_count : 1u);
    vk_clear_pso_desc_t cdesc;
    pe_fill_clear_pso_desc(pe, depth_only, target_att, base_lay, layer_cnt, &cdesc);
    uint32_t clear_gen = 1u;
    uint32_t clear_pso = p_vk_gfx_pipes_get_clear_pso(pe->d.pso, &cdesc, &clear_gen);
    uint32_t clr_ds = VK_INT_DS_OFF;
    if ((c->aspect_mask & 6u) == 6u)      clr_ds = VK_INT_DS_CLR_DS;
    else if (c->aspect_mask & 4u)         clr_ds = VK_INT_DS_CLR_S;
    else if (c->aspect_mask & 2u)         clr_ds = VK_INT_DS_BASE + 7u * 2u + 1u;
    uint32_t dw = 800u, dh = 600u;
    pe_display_dim(pe, &dw, &dh);
    uint32_t pw = pe->pass_w ? pe->pass_w : dw;
    uint32_t ph = pe->pass_h ? pe->pass_h : dh;
    uint32_t rx = 0u, ry = 0u, rw = 0u, rh = 0u;
    vk_clip_signed_scissor(c->rect_x, c->rect_y,
                           c->rect_w ? c->rect_w : pw,
                           c->rect_h ? c->rect_h : ph,
                           &rx, &ry, &rw, &rh);
    if (rx >= pw || ry >= ph) return;
    if (rw > pw - rx) rw = pw - rx;
    if (rh > ph - ry) rh = ph - ry;
    if (rw == 0u || rh == 0u) return;
    if (pe->split_reopen_pending) vk_pass_exec_prepare_draw(pe, st);

    bs_pso_id prev_pso = pe->active_pso_id;
    bs_core_set_pso_t pso = { clear_pso, clear_gen, 0u, 0u };
    vk_pass_exec_set_pso(pe, &pso);
    bs_core_set_ds_t ds = { clr_ds, 1u, (c->aspect_mask & 4u) ? (c->stencil & 0xFFu) : 0u, 0u };
    pe_set_ds(pe, &ds);
    bs_core_viewport_scissor_t vp = {
        (float)rx, (float)ry, (float)rw, (float)rh, 0.0f, 1.0f,
        rx, ry, rw, rh, BS_CORE_CULL_NONE, BS_CORE_WINDING_CW
    };
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    if (enc && pe->d.frame && pe->d.frame->enc_set_viewport_scissor) {
        pe->d.frame->enc_set_viewport_scissor(enc, &vp);
    }
    float pc[8] = { c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3], c->depth, 0.0f, 0.0f, 0.0f };
    bs_mem_copy(NULL, &pc[5], sizeof(pc[5]), &base_lay, 4u);
    pe_inline_bytes(pe, P_VK_BIND_PUSH_BUF_IDX, pc, (uint32_t)sizeof(pc));
    if (st->cur_depth_bounds_en || st->cur_fill_mode_lines) pe_emit_clear_raster_reset(pe);
    bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, layer_cnt, 0u, 0u };
    p_vk_kit_sync_occ_suspend(pe->d.sync, enc);
    if (enc && pe->d.frame && pe->d.frame->enc_draw) pe->d.frame->enc_draw(enc, &dr);

    if (st->push_len > 0u) {
        p_vk_shader_sched_emit_push_const(pe->d.comp, pe->d.frame, pe_enc(pe), st->push_buf, st->push_len);
    }
    if (st->cur_pso_slot != 0u && !pe->pass_pso_pending) {
        uint32_t ps = st->cur_pso_slot, pg = st->cur_pso_gen, si = 0u;
        vk_pass_exec_resolve_compat_pso(pe, ps, pg, st->cur_vp_neg, &ps, &pg, &si);
        bs_core_set_pso_t rpso = { ps, pg, si, si ? 1u : 0u };
        vk_pass_exec_set_pso(pe, &rpso);
    } else {
        pe->active_pso_id = prev_pso;
    }
    pe_restore_depth_stencil_state(pe, st);
    vk_pass_exec_emit_vp_sc(pe, st);
    if (st->cur_depth_bounds_en || st->cur_fill_mode_lines) {
        vk_pass_exec_emit_raster_state(pe, st, BS_CORE_RASTER_FILL_MODE_BIT | BS_CORE_RASTER_DEPTH_BOUNDS_BIT);
    }
}

void vk_pass_exec_set_pass_ext(vk_pass_exec_t *pe, const vk_cmd_set_pass_ext_t *c) {
    if (!pe || !c) return;
    bs_mem_zero(NULL, &pe->pend_pass_ext, sizeof(pe->pend_pass_ext));
    pe->pend_pass_ext.rate_map_slot              = c->rate_map_slot;
    pe->pend_pass_ext.rate_map_gen               = c->rate_map_gen ? c->rate_map_gen : 1u;
    pe->pend_pass_ext.render_target_array_length = c->rt_array_len;
    uint32_t spc = (c->sample_pos_count <= 8u) ? c->sample_pos_count : 8u;
    pe->pend_pass_ext.sample_pos_count = spc;
    for (uint32_t i = 0u; i < spc; i++) pe->pend_pass_ext.sample_positions[i] = c->sample_positions[i];
    uint32_t vac = (c->vtx_amp_count <= 8u) ? c->vtx_amp_count : 8u;
    pe->pend_vtx_amp_count = vac;
    for (uint32_t i = 0u; i < vac; i++) pe->pend_vtx_amp_maps[i] = c->vtx_amp_mappings[i];
    pe->pend_pass_ext_valid = 1u;
}

void vk_pass_exec_set_parallel_stitch(vk_pass_exec_t *pe, uint32_t enc_opts) {
    if (pe) pe->par_stitch_opts = enc_opts;
}

static int pe_try_flex_color_map(vk_pass_exec_t *pe, const vk_gfx_state_t *st,
                                 const uint32_t *nl, uint32_t n) {
    int has_flex = pe->in_pass
        ? (pe->active_pass_ext_valid && pe->active_pass_ext.support_color_attachment_map)
        : (pe->split_reopen_pending && pe->active_pass_final_ext_valid &&
           pe->active_pass_final_ext.support_color_attachment_map);
    int has_emit = ((pe->d.rg && pe->d.pass_fusion && pe->d.pass_fusion->emit_color_attachment_map) ||
                    (pe->d.frame && pe->d.frame->enc_set_color_attachment_map));
    if (!has_flex || pe->dyn_phys_reordered || !has_emit ||
        n == 0u || n > BS_CORE_MAX_COLOR_ATTS) return 0;
    uint8_t l2p[BS_CORE_MAX_COLOR_ATTS];
    for (uint32_t i = 0u; i < BS_CORE_MAX_COLOR_ATTS; i++) l2p[i] = BS_CORE_COLOR_MAP_UNUSED;
    uint32_t seen = 0u, max_cnt = 0u, mapped_phys = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (nl[i] == 0xFFFFFFFFu) continue;
        if (pe->dyn_atts[i].vtex_slot == 0u || nl[i] >= BS_CORE_MAX_COLOR_ATTS) return 0;
        uint32_t bit = 1u << nl[i];
        if (seen & bit) return 0;
        seen |= bit;
        l2p[nl[i]] = (uint8_t)i;
        mapped_phys++;
        if (nl[i] + 1u > max_cnt) max_cnt = nl[i] + 1u;
    }
    int is_id = (mapped_phys == n && max_cnt == n) ? 1 : 0;
    for (uint32_t i = 0u; is_id && i < n; i++) {
        if (l2p[i] != (uint8_t)i) is_id = 0;
    }
    if (pe->in_pass) {
        if (!pe_enc(pe)) return 0;
        pe_emit_color_map(pe, is_id ? 0u : max_cnt, is_id ? NULL : l2p);
    }
    pe->dyn_flex_map_active = is_id ? 0u : 1u;
    pe->dyn_map_cnt         = (uint8_t)max_cnt;
    for (uint32_t i = 0u; i < BS_CORE_MAX_COLOR_ATTS; i++) pe->dyn_l2p[i] = l2p[i];
    pe->pass_color_fmt = (max_cnt > 0u && l2p[0] < n) ? pe->dyn_atts[l2p[0]].mtl_fmt : 0xFFFFFFFFu;
    pe->pass_extra_color_count = (max_cnt > 1u) ? (max_cnt - 1u) : 0u;
    bs_mem_zero(NULL, pe->pass_extra_color_fmts, sizeof(pe->pass_extra_color_fmts));
    for (uint32_t loc = 1u; loc < max_cnt; loc++) {
        pe->pass_extra_color_fmts[loc - 1u] = (l2p[loc] < n) ? pe->dyn_atts[l2p[loc]].mtl_fmt : 0u;
    }
    if (st->cur_pso_slot != 0u) pe->pass_pso_pending = 1u;
    return 1;
}

void vk_pass_exec_set_rendering_locs(vk_pass_exec_t *pe, vk_gfx_state_t *st, const vk_cmd_set_rendering_locs_t *c) {
    if (!pe || !st || !c || (!pe->in_pass && !pe->split_reopen_pending) || !pe->dyn_ren_active ||
        c->is_input_indices != 0u || pe->dyn_att_cnt == 0u) return;
    uint32_t n = pe->dyn_att_cnt;
    if (n > BS_CORE_MAX_COLOR_ATTS) n = BS_CORE_MAX_COLOR_ATTS;
    uint32_t nl[BS_CORE_MAX_COLOR_ATTS];
    int changed = 0;
    for (uint32_t i = 0u; i < n; i++) {
        nl[i] = (c->count == 0u) ? i : ((i < c->count) ? c->locs[i] : 0xFFFFFFFFu);
        if (nl[i] != pe->dyn_locs[i]) changed = 1;
    }
    if (!changed) return;
    for (uint32_t i = 0u; i < n; i++) pe->dyn_locs[i] = nl[i];
    pe->dyn_locs_remapped = 1u;
    if (pe_try_flex_color_map(pe, st, nl, n)) return;
    pe->dyn_flex_map_active = 0u;
    pe->dyn_phys_reordered  = 1u;

    if (pe->in_pass) {
        vk_pass_exec_hal_end_pass(pe);
        if (pe->d.rg) pe->d.frame->emit_stage_barrier(pe->d.rg, pe_enc(pe), BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_FRAGMENT_BIT);
        pe->in_pass = 0u;
    }

    int max_loc = -1;
    for (uint32_t i = 0u; i < n; i++) {
        if (nl[i] < BS_CORE_MAX_COLOR_ATTS && pe->dyn_atts[i].vtex_slot != 0u && (int)nl[i] > max_loc) max_loc = (int)nl[i];
    }
    bs_core_pass_desc_t *fbp = &pe->active_pass_final_bp;
    fbp->color_tex_slot = 0xFFFFFFFFu; fbp->color_tex_gen = 0u;
    fbp->resolve_tex_slot = 0u;        fbp->resolve_tex_gen = 0u;
    fbp->resolve_mip_slice = 0u;
    fbp->load_action = BS_CORE_LOAD_DONT_CARE; fbp->store_action = BS_CORE_STORE_DONT_CARE;
    fbp->flags &= ~0xFFFFu;
    fbp->extra_color_count = (max_loc > 0) ? (uint32_t)max_loc : 0u;
    bs_mem_zero(NULL, fbp->extra_colors, sizeof(fbp->extra_colors));
    pe->pass_color_fmt = 0xFFFFFFFFu;
    pe->pass_extra_color_count = fbp->extra_color_count;
    bs_mem_zero(NULL, pe->pass_extra_color_fmts, sizeof(pe->pass_extra_color_fmts));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t loc = nl[i];
        if (loc >= BS_CORE_MAX_COLOR_ATTS || pe->dyn_atts[i].vtex_slot == 0u) continue;
        uint32_t ps = 0u, pg = 0u;
        pe_resolve_tex(pe, pe->dyn_atts[i].vtex_slot, pe->dyn_atts[i].tex_gen, &ps, &pg);
        vk_pass_coalesce_remap_fb_slot(pe->coal, &ps, &pg);
        uint32_t rm = 0x80000000u | ((uint32_t)pe->dyn_atts[i].base_mip & 0xFu) |
                      (((uint32_t)pe->dyn_atts[i].base_layer & 0xFFFu) << 4);
        int want_r = (pe->dyn_atts[i].resolve_slot != 0u && !vk_mtl_fmt_is_integer(pe->dyn_atts[i].mtl_fmt));
        if (loc == 0u) {
            fbp->color_tex_slot = ps; fbp->color_tex_gen = pg;
            fbp->load_action = BS_CORE_LOAD_LOAD; fbp->store_action = BS_CORE_STORE_STORE;
            fbp->flags |= rm & 0xFFFFu;
            if (want_r) {
                pe_resolve_tex(pe, pe->dyn_atts[i].resolve_slot, pe->dyn_atts[i].resolve_gen,
                               &fbp->resolve_tex_slot, &fbp->resolve_tex_gen);
                fbp->resolve_mip_slice = rm;
            }
            pe->pass_color_fmt = pe->dyn_atts[i].mtl_fmt;
        } else {
            uint32_t ei = loc - 1u;
            fbp->extra_colors[ei].tex_slot = ps; fbp->extra_colors[ei].tex_gen = pg;
            fbp->extra_colors[ei].load_action = BS_CORE_LOAD_LOAD; fbp->extra_colors[ei].store_action = BS_CORE_STORE_STORE;
            fbp->extra_colors[ei].level = pe->dyn_atts[i].base_mip;
            fbp->extra_colors[ei].slice = pe->dyn_atts[i].base_layer;
            if (want_r) {
                pe_resolve_tex(pe, pe->dyn_atts[i].resolve_slot, pe->dyn_atts[i].resolve_gen,
                               &fbp->extra_colors[ei].resolve_tex_slot, &fbp->extra_colors[ei].resolve_tex_gen);
                fbp->extra_colors[ei].resolve_mip_slice = rm;
            }
            pe->pass_extra_color_fmts[ei] = pe->dyn_atts[i].mtl_fmt;
        }
    }
    if (max_loc < 0) {
        if (pe->active_pass_final_ext_valid) pe->active_pass_final_ext.support_color_attachment_map = 0u;
        if (fbp->depth_tex_slot == 0u) {
            if (!pe->active_pass_final_ext_valid) { bs_mem_zero(NULL, &pe->active_pass_final_ext, sizeof(pe->active_pass_final_ext)); pe->active_pass_final_ext_valid = 1u; }
            pe->active_pass_final_ext.render_target_width         = pe->pass_w ? pe->pass_w : 64u;
            pe->active_pass_final_ext.render_target_height        = pe->pass_h ? pe->pass_h : 64u;
            pe->active_pass_final_ext.default_raster_sample_count = pe->pass_sample_count ? pe->pass_sample_count : 1u;
        }
    }
    vk_pass_coalesce_sync_open_desc(pe->coal, fbp);
    pe->split_reopen_pending = 1u;
}

/* ============================================================================
 * BEGIN_PASS Phase Helpers (each <= 90 lines, single level of abstraction)
 * ============================================================================ */

static void pe_flush_extra_resolves(vk_pass_exec_t *pe);

static void pe_set_post_scissor(pe_begin_ctx_t *ctx, int is_sub, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (is_sub) { ctx->post_scissor = 1; ctx->post_sc_x = x; ctx->post_sc_y = y; ctx->post_sc_w = w; ctx->post_sc_h = h; }
}

static const vk_cmd_begin_pass_t *pe_resolve_begin_hdr(vk_pass_exec_t *pe, const vk_cmd_hdr_t *h,
                                                       vk_cmd_begin_pass_t *bp_synth,
                                                       pe_begin_ctx_t *ctx) {
    pe->dyn_ren_active = 0u; pe->dyn_locs_remapped = 0u;
    pe->dyn_flex_map_active = 0u; pe->dyn_phys_reordered = 0u; pe->dyn_att_cnt = 0u;
    if (h->op == VK_CMD_BEGIN_PASS) {
        pe->dyn_extra_res_cnt = 0u;
        return (h->size >= (uint32_t)sizeof(vk_cmd_begin_pass_t)) ? (const vk_cmd_begin_pass_t *)h : NULL;
    }
    if (h->op == VK_CMD_BEGIN_RP_HOST) {
        pe->dyn_extra_res_cnt = 0u;
        const vk_cmd_begin_rp_host_t *rh = (const vk_cmd_begin_rp_host_t *)h;
        int is_sub = 0;
        if (h->size < (uint32_t)sizeof(*rh) ||
            !p_vk_renderpass_begin_rp_view(pe->d.rp, rh, ctx->view_offset, ctx->view_mask, ctx->is_first_view,
                                     bp_synth, &is_sub, &ctx->post_clr_mask,
                                     ctx->post_clr_atts, &ctx->post_clr_cnt)) {
            return NULL;
        }
        pe_set_post_scissor(ctx, is_sub, rh->area_x, rh->area_y, rh->area_w, rh->area_h);
        return bp_synth;
    }
    if (h->op == VK_CMD_NEXT_SUBPASS_HOST) {
        if (pe->in_pass || vk_pass_coalesce_is_deferred_open(pe->coal)) {
            vk_pass_exec_hal_end_pass(pe);
            vk_pass_exec_clear_deferred_flags(pe);
        }
        if (pe->active_view_mask != 0u && ctx->view_mask == 0u) {
            pe_set_buf_arg(pe, P_VK_BIND_VIEW_IDX_BUF_IDX, (bs_buf_id){ 0ull }, 0u, 0u, 0u);
        }
        pe->in_pass = 0u; pe->pass_bound_pipe = 0u; pe->active_view_mask = 0u;
        vk_pass_coalesce_flush_mrt_sup(pe->coal);
        vk_pass_coalesce_stage_end(pe->coal);
        pe_flush_extra_resolves(pe);
        if (ctx->is_first_view && pe->d.rg) {
            pe->d.frame->emit_stage_barrier(pe->d.rg, pe_enc(pe),
                                        BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT,
                                        BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                                        BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
        }
        int is_sub = 0;
        uint32_t ax = 0u, ay = 0u, aw = 0u, ah = 0u;
        p_vk_renderpass_next_subpass_view(pe->d.rp, ctx->view_offset, ctx->view_mask, ctx->is_first_view,
                                          bp_synth, &is_sub, &ctx->post_clr_mask,
                                          ctx->post_clr_atts, &ctx->post_clr_cnt);
        p_vk_renderpass_get_active_area(pe->d.rp, &ax, &ay, &aw, &ah);
        pe_set_post_scissor(ctx, is_sub, ax, ay, aw, ah);
        return bp_synth;
    }
    const vk_cmd_begin_rendering_host_t *dr = (const vk_cmd_begin_rendering_host_t *)h;
    int is_sub = 0;
    if (h->size < (uint32_t)sizeof(*dr) ||
        !p_vk_renderpass_begin_dyn_view_ex(pe->d.rp, dr, ctx->view_offset,
                                           pe->par_stitch_opts != 0u ? 1 : 0, bp_synth,
                                           &is_sub, &ctx->post_clr_mask,
                                           ctx->post_clr_atts, &ctx->post_clr_cnt)) {
        return NULL;
    }
    pe->dyn_extra_res_cnt = 0u;
    const vk_wire_dyn_att_t *datts = (const vk_wire_dyn_att_t *)(dr + 1);
    uint32_t dcc = (dr->color_count <= BS_CORE_MAX_COLOR_ATTS) ? dr->color_count : BS_CORE_MAX_COLOR_ATTS;
    pe->dyn_ren_active = 1u; pe->dyn_att_cnt = dcc;
    for (uint32_t di = 0u; di < dcc; di++) {
        pe->dyn_locs[di] = di;
        pe->dyn_atts[di].vtex_slot    = datts[di].tex_slot;
        pe->dyn_atts[di].tex_gen      = datts[di].tex_gen;
        pe->dyn_atts[di].resolve_slot = datts[di].resolve_slot;
        pe->dyn_atts[di].resolve_gen  = datts[di].resolve_gen;
        pe->dyn_atts[di].base_mip     = datts[di].base_mip;
        pe->dyn_atts[di].base_layer   = (uint16_t)(datts[di].base_layer + ctx->view_offset);
        pe->dyn_atts[di].store_action = vk_map_store_op_to_core(datts[di].store_op);
        uint32_t dmf = datts[di].mtl_fmt ? vk_map_vk_fmt_to_mtl(datts[di].mtl_fmt) : 0u;
        vk_tex_info_t dti;
        if (!dmf && datts[di].tex_slot && p_vk_images_get_info(pe->d.tex, datts[di].tex_slot, &dti)) dmf = dti.pixel_format;
        pe->dyn_atts[di].mtl_fmt = datts[di].tex_slot ? (dmf ? dmf : p_vk_images_swapchain_mtl_fmt(pe->d.tex)) : 0u;
    }
    pe_set_post_scissor(ctx, is_sub, dr->area_x, dr->area_y, dr->area_w, dr->area_h);
    return bp_synth;
}

static void pe_run_prescan(vk_pass_exec_t *pe, vk_gfx_state_t *st, pe_begin_ctx_t *ctx) {
    p_vk_descriptors_pass_cache_begin(pe->d.desc);
    vk_pass_prescan_in_t pin = {
        .c = ctx->c, .base = ctx->base, .start_off = ctx->off + ctx->hdr_size, .byte_len = ctx->byte_len,
        .vw = ctx->vw, .vh = ctx->vh, .post_clr_mask = ctx->post_clr_mask,
        .mrt_sup_valid = vk_pass_coalesce_is_mrt_sup_valid(pe->coal), .gfx = st,
    };
    vk_pass_prescan_run(pe->d.prescan, &pin, &ctx->psr);
}

static void pe_fill_opt_ctx(const vk_pass_exec_t *pe, const pe_begin_ctx_t *ctx,
                            vk_pass_opt_ctx_t *octx) {
    *octx = (vk_pass_opt_ctx_t){
        .c = ctx->c, .base = ctx->base, .off = ctx->off, .hdr_size = ctx->hdr_size, .byte_len = ctx->byte_len,
        .vw = ctx->vw, .vh = ctx->vh, .post_scissor = ctx->post_scissor, .post_clr_mask = ctx->post_clr_mask,
        .dyn_extra_res_cnt = pe->dyn_extra_res_cnt,
        .mrt_sup_valid = (uint32_t)vk_pass_coalesce_is_mrt_sup_valid(pe->coal),
        .c0_rg = ctx->c0_rg, .c0_rg_gen = ctx->c0_rg_gen, .d_rg = ctx->d_rg, .d_rg_gen = ctx->d_rg_gen,
        .skip_opt1b = ctx->skip_opt1b, .psr = &ctx->psr, .dcopy_hg = &ctx->dcopy_hg, .has_dcopy_hg = ctx->has_dcopy_hg,
        .flip_seq = pe->d.get_flip_seq ? pe->d.get_flip_seq(pe->d.cb_ctx) : 0u,
    };
}

static void pe_restore_pass_bindings(vk_pass_exec_t *pe, vk_gfx_state_t *st, const pe_begin_ctx_t *ctx) {
    pe->pass_w = ctx->vw; pe->pass_h = ctx->vh;
    if (!st->vp_set) {
        st->vps[0] = (bs_core_viewport_t){ 0.0f, 0.0f, (float)ctx->vw, (float)ctx->vh, 0.0f, 1.0f };
        st->vp_count = 1u; st->vp_valid_mask = 1u; st->cur_vp_neg = 0u;
    }
    if (!st->sc_set) {
        st->scs[0] = (bs_core_scissor_t){ 0u, 0u, ctx->vw, ctx->vh };
        st->sc_count = 1u; st->sc_valid_mask = 1u;
    }
    if (ctx->post_scissor) {
        st->scs[0] = (bs_core_scissor_t){ ctx->post_sc_x, ctx->post_sc_y, ctx->post_sc_w, ctx->post_sc_h };
        st->sc_count = 1u; st->sc_valid_mask = 1u; st->sc_set = 1u;
    }
    pe_rebind_gfx_state(pe, st, 0, (ctx->view_mask != 0u && !ctx->is_first_view) ? 1 : 0);
}

static int pe_has_any_extra_color(const vk_cmd_begin_pass_t *c) {
    uint32_t ec = (c->extra_color_count <= BS_CORE_MAX_COLOR_ATTS - 1u) ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    for (uint32_t ei = 0u; ei < ec; ei++) if (c->extra_colors[ei].tex_slot != 0u) return 1;
    return 0;
}

static uint32_t pe_resolve_pass_sample_count(const vk_pass_exec_t *pe, const vk_cmd_begin_pass_t *c) {
    if (!pe || !c) return 1u;
    uint32_t ec = (c->extra_color_count <= BS_CORE_MAX_COLOR_ATTS - 1u) ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    uint32_t slots[BS_CORE_MAX_COLOR_ATTS + 1u] = { c->color_slot, c->depth_slot };
    for (uint32_t ei = 0u; ei < ec; ei++) slots[2u + ei] = c->extra_colors[ei].tex_slot;
    uint32_t found = 0u;
    vk_tex_info_t ti;
    for (uint32_t i = 0u; i < 2u + ec; i++) {
        if (slots[i] != 0u && p_vk_images_get_info(pe->d.tex, slots[i], &ti)) {
            if (ti.sample_count > 1u) return ti.sample_count;
            found = 1u;
        }
    }
    return found ? 1u : ((c->sample_count > 1u) ? c->sample_count : 1u);
}

static void pe_ensure_pend_ext(vk_pass_exec_t *pe) {
    if (!pe->pend_pass_ext_valid) { bs_mem_zero(NULL, &pe->pend_pass_ext, sizeof(pe->pend_pass_ext)); pe->pend_pass_ext_valid = 1u; }
}

static void pe_bind_color_resolve(vk_pass_exec_t *pe, uint32_t src_slot, uint32_t src_gen,
                                  uint32_t rv_slot, uint32_t rv_gen, uint32_t fmt_hint,
                                  uint16_t sm, uint16_t sl, uint32_t rm, uint32_t layer_cnt,
                                  uint32_t *io_src_phys, uint32_t *io_src_gen,
                                  uint32_t *io_store, uint32_t *out_res_phys, uint32_t *out_res_gen) {
    if (rv_slot == 0u) return;
    uint32_t rfmt = fmt_hint;
    vk_tex_info_t rti;
    if (!vk_mtl_fmt_is_integer(rfmt) && p_vk_images_get_info(pe->d.tex, rv_slot, &rti)) rfmt = rti.pixel_format;
    if (!vk_mtl_fmt_is_integer(rfmt) && src_slot != 0u && p_vk_images_get_info(pe->d.tex, src_slot, &rti)) rfmt = rti.pixel_format;
    if (vk_mtl_fmt_is_integer(rfmt) && src_slot != 0u && pe->dyn_extra_res_cnt < BS_CORE_MAX_COLOR_ATTS) {
        uint32_t ri = pe->dyn_extra_res_cnt++;
        pe->dyn_extra_res[ri] = (pe_dyn_extra_res_t){
            src_slot, src_gen, rv_slot, rv_gen, rfmt, sm, sl,
            (rm & 0x80000000u) ? (uint16_t)(rm & 0xFu) : sm,
            (rm & 0x80000000u) ? (uint16_t)((rm >> 4) & 0xFFFu) : sl,
            layer_cnt ? (uint16_t)layer_cnt : 1u, 1u,
        };
        *io_store     = BS_CORE_STORE_STORE;
        *out_res_phys = 0u;
        *out_res_gen  = 0u;
        p_vk_images_demote_memoryless(pe->d.tex, src_slot);
        p_vk_images_demote_memoryless(pe->d.tex, rv_slot);
        pe_resolve_tex(pe, src_slot, src_gen, io_src_phys, io_src_gen);
    } else {
        pe_resolve_tex(pe, rv_slot, rv_gen, out_res_phys, out_res_gen);
    }
}

static void pe_build_pass_resolves(vk_pass_exec_t *pe, const vk_cmd_begin_pass_t *c,
                                   bs_core_pass_desc_t *bp) {
    bp->resolve_mip_slice = c->resolve_mip_slice;
    pe_bind_color_resolve(pe, c->color_slot, c->color_gen, c->resolve_slot, c->resolve_gen, c->color_fmt,
                          (uint16_t)(c->mip_slice_flags & 0xFu), (uint16_t)((c->mip_slice_flags >> 4) & 0xFFFu),
                          c->resolve_mip_slice, c->layer_count,
                          &bp->color_tex_slot, &bp->color_tex_gen, &bp->store_action,
                          &bp->resolve_tex_slot, &bp->resolve_tex_gen);
    if (c->layer_count > 1u) {
        pe_ensure_pend_ext(pe);
        if (pe->pend_pass_ext.render_target_array_length == 0u) {
            pe->pend_pass_ext.render_target_array_length = c->layer_count;
        }
    }
    if (c->depth_resolve_slot != 0u &&
        (c->depth_resolve_mode != BS_CORE_DS_RESOLVE_NONE || c->stencil_resolve_mode != BS_CORE_DS_RESOLVE_NONE)) {
        uint32_t ts = 0u, tg = 0u;
        pe_ensure_pend_ext(pe);
        if (vk_pass_coalesce_prepare_ds_resolve(pe->coal, c, &pe->pend_pass_ext, &ts, &tg) &&
            pe->dyn_extra_res_cnt < BS_CORE_MAX_COLOR_ATTS + 1u) {
            uint32_t ri = pe->dyn_extra_res_cnt++;
            pe->dyn_extra_res[ri] = (pe_dyn_extra_res_t){
                ts, tg, c->depth_resolve_slot, c->depth_resolve_gen, 0u, 0u, 0u,
                (uint16_t)(c->depth_resolve_mip_slc & 0xFu),
                (uint16_t)((c->depth_resolve_mip_slc >> 4) & 0xFFFu), 0u, 2u,
            };
        }
    }
}

static void pe_build_primary_pass_desc(vk_pass_exec_t *pe, const pe_begin_ctx_t *ctx,
                                       bs_core_pass_desc_t *bp) {
    const vk_cmd_begin_pass_t *c = ctx->c;
    bs_mem_zero(NULL, bp, sizeof(*bp));
    if (c->color_slot != 0u || c->depth_slot != 0u || pe_has_any_extra_color(c)) {
        vk_pass_ops_decoded_t ops;
        vk_cmd_decode_pass_ops(c, &ops);
        if (c->color_slot != 0u) {
            pe_resolve_tex(pe, c->color_slot, c->color_gen, &bp->color_tex_slot, &bp->color_tex_gen);
            int c0_memless = (p_vk_images_slot_is_rg_managed(ctx->c0_rg) &&
                              pe->d.frame->tex_is_memoryless(pe->d.rg, ctx->c0_rg));
            bp->load_action = ops.color_clears ? BS_CORE_LOAD_CLEAR
                            : ((ops.color_load == BS_CORE_LOAD_DONT_CARE && c0_memless)
                                   ? BS_CORE_LOAD_DONT_CARE : BS_CORE_LOAD_LOAD);
            bp->store_action = ops.color_store;
        } else {
            bp->color_tex_slot = 0xFFFFFFFFu; bp->color_tex_gen = 0u;
            bp->load_action = BS_CORE_LOAD_DONT_CARE; bp->store_action = BS_CORE_STORE_DONT_CARE;
        }
        if (c->depth_slot != 0u) pe_resolve_tex(pe, c->depth_slot, c->depth_gen, &bp->depth_tex_slot, &bp->depth_tex_gen);
        if (bp->depth_tex_slot != 0u) {
            int d_memless = (p_vk_images_slot_is_rg_managed(ctx->d_rg) &&
                             pe->d.frame->tex_is_memoryless(pe->d.rg, ctx->d_rg));
            bp->depth_load_action  = ops.depth_clears ? BS_CORE_LOAD_CLEAR
                                   : ((ops.depth_load == BS_CORE_LOAD_DONT_CARE && d_memless)
                                          ? BS_CORE_LOAD_DONT_CARE : BS_CORE_LOAD_LOAD);
            bp->depth_store_action = ops.depth_store;
            if ((bp->depth_load_action & 3u) == BS_CORE_LOAD_LOAD &&
                bp->depth_store_action == BS_CORE_STORE_DONT_CARE && !d_memless) {
                bp->depth_store_action = BS_CORE_STORE_STORE;
            }
            if (ops.stencil_valid) {
                uint32_t sload  = ops.stencil_load;
                uint32_t sstore = ops.stencil_store;
                uint32_t sclr   = ops.stencil_clear_val;
                if (sload == BS_CORE_LOAD_DONT_CARE && !d_memless) sload = BS_CORE_LOAD_LOAD;
                if (sload == BS_CORE_LOAD_LOAD && sstore == BS_CORE_STORE_DONT_CARE && !d_memless) sstore = BS_CORE_STORE_STORE;
                bp->depth_load_action  |= BS_CORE_DS_LOAD_STENCIL_VALID | (sload << 4) | (sclr << 16);
                bp->depth_store_action |= BS_CORE_DS_LOAD_STENCIL_VALID | (sstore << 4);
            }
            bp->depth_load_action |= c->stencil_pack & (BS_CORE_DS_LOAD_NO_STENCIL | BS_CORE_DS_LOAD_NO_DEPTH);
        }
    } else if (c->color_load == 0xFFu && c->depth_load == 0xFFu &&
               c->clear_color == 0u && c->clear_depth == 0u) {
        bp->color_tex_slot = 0xFFFFFFFFu; bp->depth_tex_slot = 0u; bp->depth_tex_gen = 0u;
        bp->load_action = BS_CORE_LOAD_DONT_CARE; bp->store_action = BS_CORE_STORE_DONT_CARE;
        bp->depth_load_action = BS_CORE_LOAD_DONT_CARE; bp->depth_store_action = BS_CORE_STORE_DONT_CARE;
        pe_ensure_pend_ext(pe);
        pe->pend_pass_ext.render_target_width         = ctx->vw ? ctx->vw : 64u;
        pe->pend_pass_ext.render_target_height        = ctx->vh ? ctx->vh : 64u;
        pe->pend_pass_ext.default_raster_sample_count = pe_resolve_pass_sample_count(pe, c);
        pe->pass_is_attachmentless                    = 1u;
    } else {
        uint32_t rt_s = 0u, rt_g = 0u, d_s = 0u, d_g = 0u;
        if (pe->d.get_default_targets) pe->d.get_default_targets(pe->d.cb_ctx, &rt_s, &rt_g, &d_s, &d_g);
        bp->color_tex_slot = rt_s; bp->color_tex_gen = rt_g;
        bp->depth_tex_slot = d_s;  bp->depth_tex_gen = d_g;
        bp->load_action  = c->clear_color ? BS_CORE_LOAD_CLEAR : BS_CORE_LOAD_LOAD;
        bp->store_action = BS_CORE_STORE_STORE;
        if (d_s != 0u) {
            bp->depth_load_action  = c->clear_depth ? BS_CORE_LOAD_CLEAR : BS_CORE_LOAD_LOAD;
            bp->depth_store_action = BS_CORE_STORE_DONT_CARE;
        }
    }
    bs_mem_copy(NULL, bp->clear_rgba, sizeof(bp->clear_rgba), c->rgba, sizeof(bp->clear_rgba));
    bp->clear_depth = c->depth;
    bp->flags       = c->mip_slice_flags;
    pe_build_pass_resolves(pe, c, bp);
}

static uint32_t pe_populate_clears_and_mrt(vk_pass_exec_t *pe, pe_begin_ctx_t *ctx, bs_core_pass_desc_t *bp) {
    const vk_cmd_begin_pass_t *c = ctx->c;
    pe->pass_color_fmt = (bp->color_tex_slot == 0xFFFFFFFFu) ? 0xFFFFFFFFu
                       : (c->color_fmt ? c->color_fmt : p_vk_images_swapchain_mtl_fmt(pe->d.tex));
    pe->pass_sample_count = pe_resolve_pass_sample_count(pe, c);
    pe->pass_extra_color_count = 0u;
    bs_mem_zero(NULL, pe->pass_extra_color_fmts, sizeof(pe->pass_extra_color_fmts));
    if (pe->d.frame->stream_pending_color_count(pe->d.anvil_stream) > 0u && ctx->c0_rg != 0u &&
        bp->load_action != BS_CORE_LOAD_CLEAR &&
        pe->d.frame->stream_consume_clear(pe->d.anvil_stream, ctx->c0_rg, bp->clear_rgba)) {
        bp->load_action = BS_CORE_LOAD_CLEAR;
    }
    uint32_t clr_mask = (bp->load_action == BS_CORE_LOAD_CLEAR) ? 1u : 0u;
    int pend_dkind = pe->d.frame->stream_pending_depth_info(pe->d.anvil_stream, NULL);
    if (pend_dkind != 0 && ctx->d_rg != 0u && bp->depth_tex_slot != 0u &&
        (pend_dkind == 2 || (bp->depth_load_action & 3u) != BS_CORE_LOAD_CLEAR)) {
        float dval = 1.0f; uint32_t dsp = 0u;
        int dkind = pe->d.frame->stream_consume_depth_clear(pe->d.anvil_stream, ctx->d_rg, &dval, &dsp);
        if (dkind == 1) { bp->clear_depth = dval; bp->depth_load_action = (bp->depth_load_action & ~3u) | BS_CORE_LOAD_CLEAR; }
        if (dkind > 0 && (dsp & 0x100u) && (((dsp >> 4) & 3u) == BS_CORE_LOAD_CLEAR)) {
            uint32_t sstore = dsp & 3u, sclr = (dsp >> 16) & 0xFFu;
            bp->depth_load_action  = (bp->depth_load_action & ~(0xFFu << 16) & ~(3u << 4)) | 0x100u | (BS_CORE_LOAD_CLEAR << 4) | (sclr << 16);
            bp->depth_store_action |= 0x100u | (sstore << 4);
        }
    }
    if (c->extra_color_count == 0u) return clr_mask;
    uint32_t ec = (c->extra_color_count <= BS_CORE_MAX_COLOR_ATTS - 1u) ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    while (ec > 0u && c->extra_colors[ec - 1u].tex_slot == 0u) ec--;
    if (ec == 0u) return clr_mask;
    bp->extra_color_count      = ec;
    pe->pass_extra_color_count = ec;
    for (uint32_t ei = 0u; ei < ec; ei++) {
        bp->extra_colors[ei] = c->extra_colors[ei];
        uint32_t vtex_es   = bp->extra_colors[ei].tex_slot;
        if (vtex_es == 0u) { bs_mem_zero(NULL, &bp->extra_colors[ei], sizeof(bp->extra_colors[ei])); ctx->extra_vtex_slots[ei] = 0u; ctx->extra_log_slots[ei] = 0u; continue; }
        uint32_t es_rg_gen = bp->extra_colors[ei].tex_gen;
        uint32_t es_rg     = vtex_es ? pe_tex_rg_slot(pe, vtex_es, es_rg_gen, &es_rg_gen) : 0u;
        ctx->extra_vtex_slots[ei] = vtex_es;
        ctx->extra_log_slots[ei]  = es_rg;
        vk_tex_info_t eti_t;
        if (p_vk_images_get_info(pe->d.tex, vtex_es, &eti_t)) {
            pe->pass_extra_color_fmts[ei] = eti_t.pixel_format;
        } else if (p_vk_images_slot_is_rg_managed(es_rg)) {
            bs_anvil_tex_info_t eti = {0};
            pe->d.frame->get_tex_info(pe->d.rg, es_rg, &eti);
            if (eti.fmt != 0u) pe->pass_extra_color_fmts[ei] = eti.fmt;
        }
        pe_resolve_tex(pe, vtex_es, bp->extra_colors[ei].tex_gen,
                       &bp->extra_colors[ei].tex_slot, &bp->extra_colors[ei].tex_gen);
        int es_memless = (p_vk_images_slot_is_rg_managed(es_rg) &&
                          pe->d.frame->tex_is_memoryless(pe->d.rg, es_rg));
        if (bp->extra_colors[ei].load_action == BS_CORE_LOAD_DONT_CARE && !es_memless) bp->extra_colors[ei].load_action = BS_CORE_LOAD_LOAD;
        if (bp->extra_colors[ei].store_action & 0x10u) bp->extra_colors[ei].store_action &= 0xFu;
        else if (bp->extra_colors[ei].store_action == 0u) bp->extra_colors[ei].store_action = BS_CORE_STORE_STORE;
        pe_bind_color_resolve(pe, c->extra_colors[ei].tex_slot, c->extra_colors[ei].tex_gen,
                              c->extra_colors[ei].resolve_tex_slot, c->extra_colors[ei].resolve_tex_gen,
                              pe->pass_extra_color_fmts[ei], c->extra_colors[ei].level,
                              c->extra_colors[ei].slice, c->extra_colors[ei].resolve_mip_slice, c->layer_count,
                              &bp->extra_colors[ei].tex_slot, &bp->extra_colors[ei].tex_gen,
                              &bp->extra_colors[ei].store_action, &bp->extra_colors[ei].resolve_tex_slot,
                              &bp->extra_colors[ei].resolve_tex_gen);
        if (pe->d.frame->stream_pending_color_count(pe->d.anvil_stream) > 0u && es_rg != 0u &&
            bp->extra_colors[ei].load_action != BS_CORE_LOAD_CLEAR &&
            pe->d.frame->stream_consume_clear(pe->d.anvil_stream, es_rg, bp->extra_colors[ei].clear_rgba)) {
            bp->extra_colors[ei].load_action = BS_CORE_LOAD_CLEAR;
        }
        if (bp->extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR) clr_mask |= (1u << (ei + 1u));
    }
    return clr_mask;
}

static void pe_mark_cleared_atts(vk_pass_exec_t *pe, const pe_begin_ctx_t *ctx,
                                 uint32_t extra_cnt, uint32_t clr_mask) {
    if ((clr_mask & 1u) && p_vk_images_slot_is_rg_managed(ctx->c0_rg)) pe->d.frame->mark_tex_cleared(pe->d.rg, ctx->c0_rg);
    for (uint32_t ei = 0u; ei < extra_cnt && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++)
        if ((clr_mask & (1u << (ei + 1u))) && p_vk_images_slot_is_rg_managed(ctx->extra_log_slots[ei]))
            pe->d.frame->mark_tex_cleared(pe->d.rg, ctx->extra_log_slots[ei]);
}

static uint32_t pe_extra_res_src_mask(const vk_pass_exec_t *pe, const pe_begin_ctx_t *ctx,
                                      uint32_t extra_cnt) {
    uint32_t mask = 0u;
    for (uint32_t ri = 0u; ri < pe->dyn_extra_res_cnt; ri++) {
        uint32_t sv = pe->dyn_extra_res[ri].src_slot;
        if (sv == 0u) continue;
        if (sv == ctx->c->color_slot) mask |= 1u;
        for (uint32_t ei = 0u; ei < extra_cnt && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            if (sv == ctx->extra_vtex_slots[ei]) mask |= (1u << (ei + 1u));
        }
    }
    return mask;
}

static int pe_att_haz(const vk_pass_exec_t *pe, uint32_t phys, uint32_t vtex) {
    return vk_pass_hazards_phys_is_dirty_or_read(pe->d.hazards, phys) ||
           vk_pass_hazards_vtex_is_dirty_or_read(pe->d.hazards, vtex);
}

static void pe_mark_inherited_ds_reads(const vk_pass_exec_t *pe, const vk_gfx_state_t *st,
                                       vk_pass_scan_result_t *psr) {
    if (!psr->saw_any_draw) return;
    for (uint32_t si = 0u; si < 8u; si++) {
        if ((psr->pass_used_set_mask & (1u << si)) == 0u ||
            (psr->sim_ds_override_mask & (1u << si)) != 0u || st->cur_bound_ds[si] == 0u) continue;
        vk_pass_hazards_mark_ds_reads(pe->d.hazards, &psr->pass_read_tex, st->cur_bound_ds[si]);
        if (!psr->pass_has_tex_hazard && vk_pass_hazards_ds_has_dirty_tex(pe->d.hazards, st->cur_bound_ds[si])) {
            psr->pass_has_tex_hazard = 1;
        }
    }
}

static void pe_apply_hazards_and_open(vk_pass_exec_t *pe,
                                      const vk_cmd_hdr_t *h, pe_begin_ctx_t *ctx,
                                      bs_core_pass_desc_t *bp) {
    vk_pass_scan_result_t *psr = &ctx->psr;
    const vk_cmd_begin_pass_t *c = ctx->c;
    vk_pass_coalesce_stage_fb_begin(pe->coal, c, psr, bp, ctx->extra_vtex_slots);
    int pass_samples_tex_hazard = psr->pass_has_tex_hazard;
    int depth_is_clr = ((bp->depth_load_action & 3u) == BS_CORE_LOAD_CLEAR) ||
                       ((bp->depth_load_action & 0x100u) && (((bp->depth_load_action >> 4) & 3u) == BS_CORE_LOAD_CLEAR));
    int depth_ro_pass = (bp->depth_tex_slot != 0u && psr->pass_saw_end && !psr->pass_writes_depth && !depth_is_clr);
    if (!psr->pass_has_tex_hazard) {
        int depth_haz = (bp->depth_tex_slot == 0u) ? 0
            : (depth_ro_pass
                ? (vk_pass_hazards_phys_is_dirty(pe->d.hazards, bp->depth_tex_slot) ||
                   vk_pass_hazards_vtex_is_dirty(pe->d.hazards, c->depth_slot))
                : pe_att_haz(pe, bp->depth_tex_slot, c->depth_slot));
        if ((bp->color_tex_slot != 0xFFFFFFFFu && pe_att_haz(pe, bp->color_tex_slot, c->color_slot)) ||
            depth_haz ||
            (bp->resolve_tex_slot != 0u && pe_att_haz(pe, bp->resolve_tex_slot, c->resolve_slot)) ||
            (pe->pend_pass_ext_valid && pe->pend_pass_ext.depth_resolve_tex_slot != 0u &&
             pe_att_haz(pe, pe->pend_pass_ext.depth_resolve_tex_slot, c->depth_resolve_slot))) {
            psr->pass_has_tex_hazard = 1;
        }
        for (uint32_t ei = 0u; !psr->pass_has_tex_hazard && ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            if ((bp->extra_colors[ei].tex_slot != 0u && pe_att_haz(pe, bp->extra_colors[ei].tex_slot, ctx->extra_vtex_slots[ei])) ||
                (bp->extra_colors[ei].resolve_tex_slot != 0u &&
                 pe_att_haz(pe, bp->extra_colors[ei].resolve_tex_slot, c->extra_colors[ei].resolve_tex_slot))) {
                psr->pass_has_tex_hazard = 1;
            }
        }
    }
    vk_pass_hazards_apply_pass_entry(pe->d.hazards, psr->pass_has_tex_hazard, psr->pass_has_side_effects,
                                     (psr->pass_ind_total > psr->pass_ind_prepassed),
                                     psr->pass_has_prescan_comp,
                                     &psr->pass_read_tex, &bp->load_action);
    uint8_t want_occ = (uint8_t)p_vk_kit_sync_occ_prepare_pass_ext(pe->d.sync, psr->pass_uses_occ_query, psr->pass_occ_vis_buf, NULL, NULL);
    vk_pass_coalesce_open_chk_t ochk = {
        .c = c, .bp = bp, .ext = pe->pend_pass_ext_valid ? &pe->pend_pass_ext : NULL, .psr = psr,
        .color_fmt = pe->pass_color_fmt, .sample_count = pe->pass_sample_count,
        .extra_fmts = pe->pass_extra_color_fmts,
        .dyn_extra_res_cnt = pe->dyn_extra_res_cnt,
        .depth_is_clr = depth_is_clr,
        .pass_samples_tex_hazard = pass_samples_tex_hazard,
    };
    vk_pass_coalesce_prepare_open(pe->coal, &ochk, &want_occ);
    if (pe->d.vol && pe->d.vol_vt) {
        pe->d.vol_vt->sync_to_parent_all(pe->d.vol, pe_enc(pe));
        pe->d.vol_vt->sync_to_shadow_all(pe->d.vol, pe_enc(pe));
    }
    pe_open_pass_with_split(pe, bp, psr, want_occ);
    if (__builtin_expect(vk_diag_capture_is_active(pe->d.diag), 0)) {
        vk_diag_pass_info_t dpi = {
            pe->d.get_flip_seq ? pe->d.get_flip_seq(pe->d.cb_ctx) : 0u, h->op, c, bp, ctx->vw, ctx->vh, pe->pass_color_fmt,
            ctx->post_clr_mask, (ctx->post_clr_cnt > 0u) ? &ctx->post_clr_atts[0] : NULL, ctx->post_scissor, ctx->post_sc_x, ctx->post_sc_y, ctx->post_sc_w, ctx->post_sc_h,
            pe->active_pass_ext_valid ? pe->active_pass_ext.visibility_buf_slot : 0u, pe->active_pass_ext_valid ? (uint8_t)pe->active_pass_ext.visibility_type : 0u, want_occ, (uint8_t)(psr->pass_uses_occ_query ? 1u : 0u)
        };
        vk_diag_capture_on_begin_pass(pe->d.diag, &dpi);
    }

    vk_pass_coalesce_open_rec_t orec = {
        .c = c, .bp = bp, .ext = pe->active_pass_ext_valid ? &pe->active_pass_ext : NULL, .psr = psr,
        .color_fmt = pe->pass_color_fmt, .sample_count = pe->pass_sample_count,
        .extra_fmts = pe->pass_extra_color_fmts,
        .extra_vtex_slots = ctx->extra_vtex_slots,
        .uses_occ = want_occ,
    };
    vk_pass_coalesce_record_open(pe->coal, &orec);
    pe_mark_pass_written_hazards(pe, ctx, bp, depth_ro_pass);
}

/* ============================================================================
 * Public Render-Pass Execution Commands
 * ============================================================================ */

static int pe_try_skip_pass_opts(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                 pe_begin_ctx_t *ctx, vk_pass_opt_ctx_t *octx,
                                 vk_cmd_begin_pass_t *bp_fuse_redir,
                                 uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    if (vk_pass_opt_try_copy_fuse(pe->opt, st, octx, bp_fuse_redir, io_off, io_hdr)) return 1;
    ctx->c          = octx->c;
    ctx->c0_rg      = octx->c0_rg;
    ctx->c0_rg_gen  = octx->c0_rg_gen;
    ctx->skip_opt1b = octx->skip_opt1b;
    ctx->has_dcopy_hg = (ctx->psr.dcopy_draws == 1u && ctx->psr.dcopy_draw_ok && ctx->psr.dcopy_end_off > ctx->off)
                        ? p_vk_gfx_pipes_get_gpso_info(pe->d.pso, ctx->psr.dcopy_vgpso, &ctx->dcopy_hg) : 0;
    octx->has_dcopy_hg = ctx->has_dcopy_hg;
    if (vk_pass_opt_try_dcopy_blit(pe->opt, st, octx, io_off, io_hdr))   return 1;
    if (vk_pass_opt_try_fscopy_elide(pe->opt, st, octx, io_off, io_hdr)) return 1;
    if (vk_pass_opt_try_defer_clear(pe->opt, octx, io_off, io_hdr))      return 1;
    return 0;
}

static int pe_bp_has_color_resolve(const bs_core_pass_desc_t *bp) {
    if (!bp) return 0;
    if (bp->resolve_tex_slot != 0u) return 1;
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].resolve_tex_slot != 0u) return 1;
    }
    return 0;
}

static void pe_maybe_enable_flex_color_map(vk_pass_exec_t *pe, const pe_begin_ctx_t *ctx,
                                           const bs_core_pass_desc_t *bp) {
    int want_dyn = (pe->dyn_ren_active && ctx->psr.pass_has_set_locs) ? 1 : 0;
    int want_mrt = (!pe->d.strict_sync && pe->d.tbdr_opt && ctx->view_mask == 0u &&
                    bp->extra_color_count > 0u && bp->color_tex_slot != 0xFFFFFFFFu &&
                    !vk_pass_coalesce_has_stage(pe->coal) && !pe_bp_has_color_resolve(bp) &&
                    pe->dyn_extra_res_cnt == 0u && !ctx->psr.pass_has_sample_locs) ? 1 : 0;
    if ((!want_dyn && !want_mrt) ||
        (bp->color_tex_slot == 0xFFFFFFFFu && !pe_has_any_extra_color(ctx->c))) return;
    bs_pass_sig_t sig;
    bs_mem_zero(NULL, &sig, sizeof(sig));
    sig.valid        = 1u;
    sig.sample_count = (uint8_t)(pe->pass_sample_count ? pe->pass_sample_count : 1u);
    if (pe->pass_color_fmt != 0xFFFFFFFFu) sig.color_fmts[0] = (uint16_t)pe->pass_color_fmt;
    for (uint32_t ei = 0u; ei < pe->pass_extra_color_count && ei < BS_ABI_MAX_COLOR_ATTS - 1u; ei++) {
        sig.color_fmts[ei + 1u] = (uint16_t)pe->pass_extra_color_fmts[ei];
    }
    if (pe->d.frame && pe->d.frame->tile_budget_fits_for &&
        pe->d.frame->tile_budget_fits_for(pe->d.rg, &sig, 0u, NULL)) {
        pe_ensure_pend_ext(pe);
        pe->pend_pass_ext.support_color_attachment_map = 1u;
    }
}

void vk_pass_exec_begin_pass_view(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                  const vk_cmd_hdr_t *h,
                                  uint32_t view_offset, uint32_t view_mask, int is_first_view,
                                  const uint8_t *base, uint32_t off, uint32_t byte_len,
                                  uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    if (!pe || !st || !h || !base || !io_off || !io_hdr) return;
    if (h->op == VK_CMD_NEXT_SUBPASS_HOST && view_mask == 0u &&
        (pe->in_pass || pe->split_reopen_pending) &&
        p_vk_renderpass_try_fused_next_subpass(pe->d.rp)) {
        pe->pass_bound_pipe = 0u;
        return;
    }
    p_vk_descriptors_flush_bindless(pe->d.desc);
    vk_cmd_begin_pass_t bp_synth, bp_fuse_redir;
    pe_begin_ctx_t ctx;
    bs_mem_zero(NULL, &ctx, sizeof(ctx));
    ctx.base = base; ctx.off = off; ctx.hdr_size = h->size; ctx.byte_len = byte_len;
    ctx.view_offset = view_offset; ctx.view_mask = view_mask; ctx.is_first_view = is_first_view;
    if (view_mask != 0u) {
        if (is_first_view) {
            pe->mv_saved_ext_valid = pe->pend_pass_ext_valid;
            if (pe->pend_pass_ext_valid) pe->mv_saved_ext = pe->pend_pass_ext;
        } else if (pe->mv_saved_ext_valid) {
            pe->pend_pass_ext = pe->mv_saved_ext; pe->pend_pass_ext_valid = 1u;
        }
    }
    ctx.c = pe_resolve_begin_hdr(pe, h, &bp_synth, &ctx);
    if (!ctx.c) return;
    uint32_t fused_vtex[BS_CORE_MAX_COLOR_ATTS];
    uint32_t fused_cnt = (h->op == VK_CMD_BEGIN_RP_HOST && view_mask == 0u)
                             ? p_vk_renderpass_get_active_fused_inputs(pe->d.rp, fused_vtex) : 0u;
    int is_fused_rp = (h->op == VK_CMD_BEGIN_RP_HOST && view_mask == 0u &&
                       p_vk_renderpass_is_active_fused(pe->d.rp)) ? 1 : 0;
    vk_pass_hazards_set_fused_inputs(pe->d.hazards, fused_vtex, fused_cnt);
    if (p_vk_images_has_ycbcr_views(pe->d.tex) && pe->d.sync_ycbcr) pe->d.sync_ycbcr(pe->d.cb_ctx);
    uint32_t dw = 800u, dh = 600u;
    pe_display_dim(pe, &dw, &dh);
    ctx.vw = ctx.c->width  ? ctx.c->width  : dw;
    ctx.vh = ctx.c->height ? ctx.c->height : dh;
    pe_run_prescan(pe, st, &ctx);
    ctx.c0_rg_gen = ctx.c->color_gen; ctx.d_rg_gen = ctx.c->depth_gen;
    ctx.c0_rg     = ctx.c->color_slot ? pe_tex_rg_slot(pe, ctx.c->color_slot, ctx.c->color_gen, &ctx.c0_rg_gen) : 0u;
    ctx.d_rg      = ctx.c->depth_slot ? pe_tex_rg_slot(pe, ctx.c->depth_slot, ctx.c->depth_gen, &ctx.d_rg_gen) : 0u;
    vk_pass_opt_ctx_t octx;
    pe_fill_opt_ctx(pe, &ctx, &octx);
    int is_par_stitch = (pe->par_stitch_opts != 0u && h->op == VK_CMD_BEGIN_RENDERING_HOST &&
                         view_mask == 0u) ? 1 : 0;
    if (!is_par_stitch && !is_fused_rp && view_mask == 0u && pe_try_skip_pass_opts(pe, st, &ctx, &octx, &bp_fuse_redir, io_off, io_hdr)) return;
    vk_pass_opt_flush_unattached_clears(pe->opt, &octx);
    if (p_vk_descriptors_ovf_needs_flush(pe->d.desc)) p_vk_descriptors_flush_ovf(pe->d.desc);
    pe->passes_begun++;
    if (!is_par_stitch && !is_fused_rp && view_mask == 0u && !ctx.psr.pass_has_set_locs && !ctx.psr.pass_has_sample_locs && !pe->dyn_locs_remapped) {
        vk_pass_coalesce_mrt_query_t mq = {
            .c = ctx.c, .base = ctx.base, .after_off = ctx.off + ctx.hdr_size, .byte_len = ctx.byte_len,
            .vw = ctx.vw, .vh = ctx.vh, .post_clr_mask = ctx.post_clr_mask, .psr = &ctx.psr,
        };
        vk_pass_coalesce_mrt_out_t mout;
        if (vk_pass_coalesce_try_mrt_subset(pe->coal, &mq, &mout)) {
            pe->in_pass = 1u; pe->active_pass_valid = 1u; pe->pass_bound_pipe = 0u;
            pe->pass_color_fmt         = mout.color_fmt;
            pe->pass_sample_count      = mout.sample_count;
            pe->pass_extra_color_count = mout.extra_cnt;
            bs_mem_copy(NULL, pe->pass_extra_color_fmts, sizeof(pe->pass_extra_color_fmts),
                        mout.extra_fmts, sizeof(pe->pass_extra_color_fmts));
            pe->mrt_flex_map_active    = mout.flex_map_active;
            pe->mrt_map_cnt            = mout.map_count;
            bs_mem_copy(NULL, pe->mrt_l2p, sizeof(pe->mrt_l2p), mout.l2p, sizeof(pe->mrt_l2p));
            pe->pass_standin_allowed = (vk_pass_coalesce_mrt_sup_standin_allowed(pe->coal) &&
                                        !ctx.psr.pass_has_side_effects && !ctx.psr.pass_uses_occ_query) ? 1u : 0u;
            pe->pass_depth_fmt = pe_depth_slot_fmt(pe, ctx.c->depth_slot, ctx.c->depth_slot, ctx.c->stencil_pack);
            pe_restore_pass_bindings(pe, st, &ctx);
            return;
        }
    }
    pe->mrt_flex_map_active = 0u; pe->mrt_map_cnt = 0u;
    vk_pass_exec_quiesce(pe, VK_PASS_QUIESCE_MRT);
    pe->in_pass = 1u; pe->pass_bound_pipe = 0u; pe->active_view_mask = view_mask;
    st->vb_strides_dirty = (st->cur_vb_dyn_stride || st->cur_robust_vtx) ? 1u : 0u;
    bs_core_pass_desc_t bp;
    pe_build_primary_pass_desc(pe, &ctx, &bp);
    pe->pass_depth_fmt = pe_depth_slot_fmt(pe, ctx.c->depth_slot, bp.depth_tex_slot, ctx.c->stencil_pack);
    uint32_t clr_mask = pe_populate_clears_and_mrt(pe, &ctx, &bp);
    pe_mark_inherited_ds_reads(pe, st, &ctx.psr);
    vk_pass_coalesce_tbdr_ctx_t tctx = {
        .c = ctx.c, .psr = &ctx.psr, .base = ctx.base, .after_off = ctx.off + ctx.hdr_size, .byte_len = ctx.byte_len,
        .bound_ds = st->cur_bound_ds, .bound_comp_ds = st->cur_bound_comp_ds, .bp = &bp,
        .pend_ext = pe->pend_pass_ext_valid ? &pe->pend_pass_ext : NULL,
        .io_c0_rg = &ctx.c0_rg, .io_c0_rg_gen = &ctx.c0_rg_gen, .io_d_rg = &ctx.d_rg, .io_d_rg_gen = &ctx.d_rg_gen,
        .extra_vtex_slots = ctx.extra_vtex_slots, .io_extra_log_slots = ctx.extra_log_slots,
        .extra_res_src_mask = pe_extra_res_src_mask(pe, &ctx, bp.extra_color_count),
        .force_split_store = (ctx.psr.pass_frag_barrier_cnt > 0u || ctx.psr.pass_has_set_locs ||
                              ctx.psr.pass_has_sample_locs || ctx.psr.pass_bres_mask == 3u || ctx.psr.pass_has_occ_switch ||
                              (ctx.psr.pass_has_clear_att &&
                               p_vk_kit_sync_occ_prepare_pass_ext(pe->d.sync, ctx.psr.pass_uses_occ_query, ctx.psr.pass_occ_vis_buf, NULL, NULL))),
    };
    if (!is_par_stitch) {
        vk_pass_coalesce_optimize_tbdr(pe->coal, &tctx);
    }
    vk_pass_coalesce_stage_3d_begin(pe->coal, ctx.c, &bp, ctx.extra_vtex_slots);
    vk_pass_coalesce_standin_ctx_t sctx = {
        ctx.c, &bp, &ctx.psr, ctx.extra_vtex_slots, clr_mask, octx.flip_seq, pe->pass_is_attachmentless
    };
    pe->pass_standin_allowed = vk_pass_coalesce_eval_standin_safe(pe->coal, &sctx);
    if (clr_mask != 0u) pe_mark_cleared_atts(pe, &ctx, bp.extra_color_count, clr_mask);
    if (!is_par_stitch) {
        pe_maybe_enable_flex_color_map(pe, &ctx, &bp);
    } else {
        pe_ensure_pend_ext(pe);
        pe->pend_pass_ext.render_encoder_options = pe->par_stitch_opts;
    }
    pe_apply_hazards_and_open(pe, h, &ctx, &bp);
    if (!is_par_stitch && !is_fused_rp && view_mask == 0u && !vk_pass_coalesce_has_stage(pe->coal) &&
        !ctx.psr.pass_has_set_locs && !ctx.psr.pass_has_sample_locs) {
        vk_pass_coalesce_mrt_rec_t mrec = {
            .c = ctx.c, .bp = &bp, .ext = pe->active_pass_ext_valid ? &pe->active_pass_ext : NULL,
            .vw = ctx.vw, .vh = ctx.vh, .color_fmt = pe->pass_color_fmt,
            .pass_sample_count = pe->pass_sample_count,
            .dyn_extra_res_cnt = pe->dyn_extra_res_cnt, .standin_allowed = pe->pass_standin_allowed,
            .extra_vtex_slots = ctx.extra_vtex_slots, .extra_log_slots = ctx.extra_log_slots,
            .extra_fmts = pe->pass_extra_color_fmts,
        };
        vk_pass_coalesce_record_mrt_sup(pe->coal, &mrec);
    }
    pe_restore_pass_bindings(pe, st, &ctx);
    for (uint32_t ci = 0u; ci < ctx.post_clr_cnt; ci++) vk_pass_exec_clear_att(pe, st, &ctx.post_clr_atts[ci]);
}

void vk_pass_exec_begin_pass(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                             const vk_cmd_hdr_t *h, const uint8_t *base,
                             uint32_t off, uint32_t byte_len,
                             uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    vk_pass_exec_begin_pass_view(pe, st, h, 0u, 0u, 1, base, off, byte_len, io_off, io_hdr);
}

static void pe_end_pass_common(vk_pass_exec_t *pe, int has_extra_resolves) {
    int was_in_pass = (pe->in_pass != 0u);
    int need_res = 0;
    int open_stripped_res = pe->in_pass && pe->active_pass_valid &&
        ((pe_bp_has_color_resolve(&pe->active_pass_final_bp) && !pe_bp_has_color_resolve(&pe->active_pass_bp)) ||
         (pe->active_pass_final_ext_valid && pe->active_pass_final_ext.depth_resolve_tex_slot != 0u &&
          (!pe->active_pass_ext_valid || pe->active_pass_ext.depth_resolve_tex_slot == 0u)));
    if (open_stripped_res) {
        vk_pass_exec_hal_end_pass(pe);
        pe->in_pass = 0u;
        pe->split_reopen_pending = 1u;
    }
    if (pe->split_reopen_pending) {
        pe->split_reopen_pending = 0u;
        need_res = pe_bp_has_color_resolve(&pe->active_pass_final_bp) ||
                   (pe->active_pass_final_ext_valid && pe->active_pass_final_ext.depth_resolve_tex_slot != 0u);
        if (need_res) {
            bs_core_pass_desc_t rbp;
            pe_prepare_split_desc(pe, 1, &rbp);
            if (pe->pend_pass_ext_valid) pe->pend_pass_ext.sample_pos_count = 0u;
            vk_pass_exec_hal_begin_pass(pe, &rbp);
            was_in_pass = 1;
        }
    }
    uint8_t  was_sp    = pe->pass_has_dyn_sp | (pe->active_sp_cnt > 0u ? 1u : 0u);
    uint8_t  was_flex  = pe->dyn_flex_map_active;
    uint32_t was_vmask = pe->active_view_mask;
    pe_reset_pass_flags(pe);
    int force_close = has_extra_resolves || need_res || was_sp || was_flex || (was_vmask != 0u) ||
                      vk_pass_coalesce_has_stage(pe->coal) || vk_diag_capture_is_pass_probing(pe->d.diag) ||
                      (pe->active_pass_valid && pe_bp_has_color_resolve(&pe->active_pass_bp)) ||
                      (pe->active_pass_ext_valid && (pe->active_pass_ext.depth_resolve_tex_slot != 0u ||
                                                     pe->active_pass_ext.visibility_buf_slot != 0u ||
                                                     pe->active_pass_ext.render_encoder_options != 0u));
    vk_pass_coalesce_on_end_pass(pe->coal, was_in_pass, force_close);
    pe->pass_bound_pipe        = 0u;
    p_vk_descriptors_pass_cache_end(pe->d.desc);
    vk_pass_coalesce_stage_end(pe->coal);
    pe_flush_extra_resolves(pe);
    if (__builtin_expect(vk_diag_capture_is_active(pe->d.diag), 0)) vk_diag_capture_on_end_pass(pe->d.diag);
}

static void pe_flush_extra_resolves(vk_pass_exec_t *pe) {
    if (!pe || pe->dyn_extra_res_cnt == 0u) return;
    struct bs_core_cmd_enc *enc = pe_enc(pe);
    for (uint32_t ri = 0u; ri < pe->dyn_extra_res_cnt; ri++) {
        p_vk_images_demote_memoryless(pe->d.tex, pe->dyn_extra_res[ri].dst_slot);
        if (pe->dyn_extra_res[ri].is_int && pe->d.resolve_int_msaa) {
            vk_int_resolve_desc_t rd = {
                .src_vtex = pe->dyn_extra_res[ri].src_slot, .src_gen = pe->dyn_extra_res[ri].src_gen,
                .dst_vtex = pe->dyn_extra_res[ri].dst_slot, .dst_gen = pe->dyn_extra_res[ri].dst_gen,
                .dst_mtl_fmt = pe->dyn_extra_res[ri].mtl_fmt,
                .src_mip = pe->dyn_extra_res[ri].base_mip, .src_layer = pe->dyn_extra_res[ri].base_layer,
                .dst_mip = pe->dyn_extra_res[ri].dst_mip,  .dst_layer = pe->dyn_extra_res[ri].dst_layer,
                .layer_count = pe->dyn_extra_res[ri].layer_count,
                .is_ds_compat = (pe->dyn_extra_res[ri].is_int == 2u) ? 1u : 0u,
            };
            pe->d.resolve_int_msaa(pe->d.cb_ctx, &rd);
        }
        if (pe->dyn_extra_res[ri].is_int == 2u) {
            p_vk_images_release_transient_slot(pe->d.tex, pe->dyn_extra_res[ri].src_slot, pe_frame_n(pe));
        }
    }
    pe->d.frame->emit_stage_barrier(pe->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT,
                                BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
    pe->dyn_extra_res_cnt = 0u;
    vk_pass_hazards_on_end_pass_extra_resolve(pe->d.hazards);
}

void vk_pass_exec_end_view_slice(vk_pass_exec_t *pe) { if (pe) pe_end_pass_common(pe, 1); }
void vk_pass_exec_end_pass(vk_pass_exec_t *pe) {
    if (!pe) return;
    uint32_t had_mv = pe->active_view_mask;
    pe->mv_saved_ext_valid = 0u;
    pe_end_pass_common(pe, pe->dyn_extra_res_cnt > 0u);
    if (had_mv != 0u) pe_set_buf_arg(pe, P_VK_BIND_VIEW_IDX_BUF_IDX, (bs_buf_id){ 0ull }, 0u, 0u, 0u);
}
static void pe_split_pass_with_barrier(vk_pass_exec_t *pe, uint32_t dst_core) {
    int was_in_pass = (pe->in_pass != 0u);
    if (pe->in_pass) { pe->barrier_splits_in_pass++; vk_pass_exec_hal_end_pass(pe); pe->in_pass = 0u; }
    if (!(was_in_pass && vk_pass_coalesce_stage_fb_sync(pe->coal, dst_core)) && pe->d.rg) {
        pe->d.frame->emit_stage_barrier(pe->d.rg, pe_enc(pe),
                                        BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                            BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT,
                                        dst_core);
    }
    pe->split_reopen_pending = 1u;
}
void vk_pass_exec_end_rp_host(vk_pass_exec_t *pe) { if (!pe) return; vk_pass_exec_end_pass(pe); p_vk_renderpass_end_rp(pe->d.rp); vk_pass_hazards_set_fused_inputs(pe->d.hazards, NULL, 0u); }
void vk_pass_exec_split_for_compute(vk_pass_exec_t *pe) { if (pe && pe->in_pass) pe_split_pass_with_barrier(pe, BS_CORE_STAGE_DISPATCH_BIT); }

uint64_t vk_pass_exec_on_barrier(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                 const vk_cmd_hdr_t *h, const vk_cmd_barrier_t *bc,
                                 uint64_t src_stg, uint64_t dst_stg,
                                 uint32_t mem_cnt, uint32_t img_cnt, uint32_t bflags) {
    if (!pe || !h) return 0ull;
    int is_ind_dst = (!bc || (dst_stg & 0x2ull) != 0ull);
    uint32_t pre = BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_MESH_BIT;
    uint32_t dst_core = BS_CORE_STAGE_FRAGMENT_BIT | ((!bc || (dst_stg & VK_STAGE_MASK_PRE_RASTER) != 0ull || is_ind_dst) ? pre : 0u) | (is_ind_dst ? BS_CORE_STAGE_DISPATCH_BIT : 0u);
    if (pe->in_pass || pe->split_reopen_pending) {
        if ((!bc || (src_stg & VK_STAGE_MASK_FRAG_PRODUCER) != 0ull || is_ind_dst) && pe->active_pass_valid && st) {
            if (pe->pass_rem_frag_barriers > 0u) pe->pass_rem_frag_barriers--;
            pe_split_pass_with_barrier(pe, dst_core);
            return VK_BAR_PACK(VK_BAR_ACT_SPLIT_PASS | VK_BAR_ACT_EMIT_STAGE, BS_CORE_STAGE_FRAGMENT_BIT | pre, dst_core);
        } else if (pe->d.rg) {
            if (pe->in_pass) { pe->d.frame->emit_intrapass_barrier(pe->d.rg, pe_enc(pe), pre, dst_core, BS_CORE_VIS_OPT_DEVICE); return VK_BAR_PACK(VK_BAR_ACT_INTRAPASS, pre, dst_core); }
            pe->d.frame->emit_stage_barrier(pe->d.rg, pe_enc(pe), pre, dst_core);
            return VK_BAR_PACK(VK_BAR_ACT_EMIT_STAGE, pre, dst_core);
        }
        return 0ull;
    }
    return vk_pass_coalesce_on_barrier(pe->coal, h, bc, src_stg, dst_stg, mem_cnt, img_cnt, bflags, dst_core);
}

void vk_pass_exec_get_stats(const vk_pass_exec_t *pe, vk_pass_exec_stats_t *out) {
    if (!out) return;
    if (!pe) { bs_mem_zero(NULL, out, sizeof(*out)); return; }
    vk_pass_coalesce_stats_t cs;
    vk_pass_coalesce_get_stats(pe->coal, &cs);
    *out = (vk_pass_exec_stats_t){
        pe->passes_begun, cs.deferred_coalesced, cs.deferred_break_unsafe,
        cs.deferred_break_barrier, cs.deferred_break_quiesce, cs.mrt_subset_coalesced,
        cs.mrt_subset_reject_shape, cs.mrt_subset_reject_live, pe->barrier_splits_in_pass,
    };
}
