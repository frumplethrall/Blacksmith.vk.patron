/*
 * Blacksmith/patrons/patron_vk/src/p_vk_cmd_exec.c
 * Layer-2c deep module: Vulkan command-buffer playback engine.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_cmd_exec.h"

#include "bs_bellows_mem_ops.h"
#include "bs_smelter.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_cast_vol.h"
#include "p_vk_pass_sched.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_diag_capture.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_mesh_shader.h"
#include "p_vk_abi_maps.h"
#include "bs_nibbler.h"
#include "p_vk_pass_exec.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_pass_prescan.h"
#include "p_vk_postfx_takeover.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_rt_pipes.h"
#include "p_vk_xfb.h"
#include "p_vk_kit_sync.h"
#include "p_vk_images.h"
#include "p_vk_transfer_exec.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

struct vk_cmd_exec {
    vk_cmd_exec_deps_t d;

    vk_gfx_state_t     gfx;
    uint32_t           cur_comp_slot;
    uint32_t           cur_comp_gen;
    uint32_t           cur_vcpso_id;
    uint32_t           cur_comp_mod_id;
    uint32_t           comp_dirty;
    uint32_t           sec_exec_depth;
    uint32_t           flip_draw_cnt;
    uint64_t           cmd_epoch;
    uint64_t           vb_emit_epoch;
    uint64_t           ib_cache_epoch;
    uint64_t           vb_bound_epoch[P_VK_BIND_MAX_PULL_BINDS];
    uint32_t           vb_rel_off[P_VK_BIND_MAX_PULL_BINDS];
    uint64_t           vb_req_size[P_VK_BIND_MAX_PULL_BINDS];
};

/* ============================================================================
 * Low-level HAL & Resource Helpers
 * ============================================================================ */

static struct bs_core_cmd_enc *ce_enc(const vk_cmd_exec_t *ce) {
    return (ce && ce->d.get_enc) ? ce->d.get_enc(ce->d.cb_ctx) : NULL;
}

static uint64_t ce_frame_n(const vk_cmd_exec_t *ce) {
    return (ce && ce->d.get_frame_n) ? ce->d.get_frame_n(ce->d.cb_ctx) : 0ull;
}

static const void *ce_uma_ptr(const vk_cmd_exec_t *ce, const bs_vk_bulk_ref_t *ref) {
    return (ce && ce->d.uma_ptr) ? ce->d.uma_ptr(ce->d.cb_ctx, ref) : NULL;
}

static void ce_set_pso(const vk_cmd_exec_t *ce, const bs_core_set_pso_t *p) {
    if (ce && ce->d.pass_exec) vk_pass_exec_set_pso(ce->d.pass_exec, p);
}

static uint32_t ce_mul_sat_u32(uint32_t a, uint32_t b) {
    uint64_t p = (uint64_t)a * (uint64_t)b;
    return (p > UINT32_MAX) ? UINT32_MAX : (uint32_t)p;
}

static void ce_note_pstat(const vk_cmd_exec_t *ce, uint64_t verts, uint64_t prims, int rdisc) {
    uint64_t patches = (ce->gfx.cur_stage_mask & 4u) ? prims : 0ull;
    vk_pstat_draw_t pd = { verts, prims, patches, ce->gfx.cur_stage_mask & 15u,
                           (uint8_t)(rdisc != 0), (uint8_t)((ce->gfx.cur_stage_mask & 16u) != 0u) };
    p_vk_kit_sync_pstat_note_draw(ce->d.sync, &pd);
}
static void ce_note_draw(vk_cmd_exec_t *ce, uint32_t prim_weight, uint64_t verts) {
    p_vk_kit_sync_occ_note_draw(ce->d.sync);
    ce_note_pstat(ce, verts, prim_weight, (ce->gfx.cur_raster_discard || ce->gfx.cur_static_raster_discard) ? 1 : 0);
    vk_pass_exec_note_draw(ce->d.pass_exec, prim_weight ? prim_weight : 1u);
}

static void ce_set_ds(const vk_cmd_exec_t *ce, const bs_core_set_ds_t *p) {
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (!enc || !p || !ce->d.pipes || !ce->d.frame || !ce->d.frame->enc_set_ds) return;
    bs_core_cmd_set_ds_ids_t ids;
    p_vk_kit_pipe_resolve_ds_ids(ce->d.pipes, p, &ids);
    ce->d.frame->enc_set_ds(enc, &ids);
}

static void ce_set_buf_arg(const vk_cmd_exec_t *ce, uint32_t binding_index,
                           bs_buf_id bid, uint32_t byte_offset,
                           uint32_t diag_slot, uint32_t diag_gen) {
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_set_arg) {
        bs_core_cmd_arg_ids_t a = {
            BS_CORE_ARG_BUFFER, binding_index, byte_offset,
            diag_slot, diag_gen, 0u, bid.raw
        };
        ce->d.frame->enc_set_arg(enc, &a);
    }
}

static void ce_inline_bytes(const vk_cmd_exec_t *ce, uint32_t binding, const void *data, uint32_t len) {
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && data && len > 0u && ce->d.frame && ce->d.frame->enc_set_inline_bytes) {
        ce->d.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

static void ce_resolve_tex(const vk_cmd_exec_t *ce, uint32_t slot, uint32_t gen,
                           uint32_t *out_slot, uint32_t *out_gen) {
    p_vk_images_resolve_rg(ce->d.tex, ce->d.rg, slot, gen, ce_frame_n(ce), out_slot, out_gen);
}

static void ce_liveness_build(vk_cmd_exec_t *ce, const uint8_t *base, uint32_t byte_len) {
    if (!ce || !ce->d.liveness) return;
    if (ce->sec_exec_depth > 0u) {
        vk_cmd_liveness_set_active(ce->d.liveness, 0);
        return;
    }
    vk_cmd_liveness_build(ce->d.liveness, base, byte_len);
}

static void ce_activate_gfx_descriptors(vk_cmd_exec_t *ce) {
    if (p_vk_descriptors_activate_bp(ce->d.desc, VK_DESC_BP_GFX)) {
        for (uint32_t bi = 0u; bi < P_VK_BIND_MAX_PULL_BINDS; bi++) {
            if (ce->gfx.cur_vb_valid[bi]) {
                ce_set_buf_arg(ce, p_vk_kit_spirv_vtx_buf_idx(bi),
                               ce->gfx.cur_vb_buf[bi], ce->gfx.cur_vb_off[bi],
                               ce->gfx.cur_vb_slot[bi], ce->gfx.cur_vb_gen[bi]);
            }
        }
        if (ce->gfx.cur_vb_dyn_stride || ce->gfx.cur_robust_vtx) ce->gfx.vb_strides_dirty = 1u;
        if (ce->gfx.cur_pso_slot != 0u) {
            p_vk_gfx_pipes_emit_gfx_spec_ubo(ce->d.pso, ce->gfx.cur_vgpso_id, ce->gfx.cur_pso_slot);
        }
        if (ce->gfx.push_len > 0u) {
            p_vk_shader_sched_emit_push_const(ce->d.comp, ce->d.frame, ce_enc(ce),
                                              ce->gfx.push_buf, ce->gfx.push_len);
        }
    }
}

static void ce_flush_dyn_vb_strides(vk_cmd_exec_t *ce, int invalidate_ovf) {
    ce_activate_gfx_descriptors(ce);
    if ((ce->gfx.cur_vb_dyn_stride || ce->gfx.cur_robust_vtx) && ce->gfx.vb_strides_dirty) {
        uint32_t vb_meta[VK_MAX_PULL_BINDS * 2u];
        bs_mem_copy(NULL, vb_meta, sizeof(ce->gfx.cur_vb_strides),
                    ce->gfx.cur_vb_strides, sizeof(ce->gfx.cur_vb_strides));
        bs_mem_copy(NULL, vb_meta + VK_MAX_PULL_BINDS, sizeof(ce->gfx.cur_vb_sizes),
                    ce->gfx.cur_vb_sizes, sizeof(ce->gfx.cur_vb_sizes));
        ce_inline_bytes(ce, 28u, vb_meta, (uint32_t)sizeof(vb_meta));
        ce->gfx.vb_strides_dirty = 0u;
        if (invalidate_ovf) p_vk_descriptors_invalidate_ovf_bound(ce->d.desc);
    }
}

/* ============================================================================
 * Lifecycle & State Transitions
 * ============================================================================ */

vk_cmd_exec_t *vk_cmd_exec_create(const vk_cmd_exec_deps_t *deps) {
    if (!deps) return NULL;
    vk_cmd_exec_t *ce = (vk_cmd_exec_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*ce));
    if (!ce) return NULL;
    (void)bs_mem_copy(NULL, &ce->d, sizeof(ce->d), deps, sizeof(*deps));
    ce->gfx.cur_cull_mode     = BS_CORE_CULL_NONE;
    ce->gfx.cur_front_face    = BS_CORE_WINDING_CW;
    ce->gfx.cur_stencil_cmp_f = 0xFFu;
    ce->gfx.cur_stencil_cmp_b = 0xFFu;
    ce->gfx.cur_stencil_wr_f  = 0xFFu;
    ce->gfx.cur_stencil_wr_b  = 0xFFu;
    ce->gfx.cur_prim_type            = BS_CORE_PRIM_TRIANGLE;
    ce->gfx.cur_vk_topo              = 3u;
    ce->gfx.cur_depth_bounds_min     = 0.0f;
    ce->gfx.cur_depth_bounds_max     = 1.0f;
    ce->gfx.cur_line_width           = 1.0f;
    ce->gfx.cur_line_stipple_factor  = 1u;
    ce->gfx.cur_line_stipple_pattern = 0xFFFFu;
    ce->gfx.vps[0] = (bs_core_viewport_t){ 0.0f, 0.0f, 800.0f, 600.0f, 0.0f, 1.0f };
    ce->gfx.scs[0] = (bs_core_scissor_t){ 0u, 0u, 800u, 600u };
    ce->gfx.vp_count = 1u; ce->gfx.sc_count = 1u;
    ce->gfx.vp_valid_mask = 1u; ce->gfx.sc_valid_mask = 1u;
    return ce;
}

void vk_cmd_exec_destroy(vk_cmd_exec_t *ce) {
    if (!ce) return;
    bs_mem_host_free(NULL, ce);
}

void vk_cmd_exec_reset_cmdbuf_state(vk_cmd_exec_t *ce) {
    if (!ce) return;
    ce->gfx.vp_set = 0u; ce->gfx.sc_set = 0u; ce->gfx.sc_empty = 0u; ce->gfx.cur_vp_neg = 0u;
    ce->gfx.vp_count = 0u; ce->gfx.sc_count = 0u; ce->gfx.vp_valid_mask = 0u; ce->gfx.sc_valid_mask = 0u;
    ce->gfx.cur_pso_slot = 0u; ce->gfx.cur_vgpso_id = 0u; ce->gfx.cur_vb_stride_set_mask = 0u;
    ce->gfx.ib_buf = (bs_buf_id){ 0ull }; ce->gfx.ib_slot = 0u; ce->gfx.ib_gen = 0u; ce->gfx.push_len = 0u;
    bs_mem_zero(NULL, ce->gfx.cur_vb_valid, sizeof(ce->gfx.cur_vb_valid));
    bs_mem_zero(NULL, ce->gfx.cur_bound_ds, sizeof(ce->gfx.cur_bound_ds));
    bs_mem_zero(NULL, ce->gfx.cur_bound_comp_ds, sizeof(ce->gfx.cur_bound_comp_ds));
    p_vk_descriptors_reset_cmdbuf_state(ce->d.desc);
    p_vk_rt_pipes_reset_cmdbuf_state(ce->d.rt_mgr);
    p_vk_xfb_reset_cmdbuf(ce->d.xfb);
    if (ce->comp_dirty) {
        ce->d.frame->emit_stage_barrier(ce->d.rg, ce_enc(ce), BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_DISPATCH_BIT);
        ce->comp_dirty = 0u;
    }
}

void vk_cmd_exec_reset_handoff_state(vk_cmd_exec_t *ce) {
    if (!ce) return;
    ce->gfx.vp_set = 0u; ce->gfx.sc_set = 0u; ce->gfx.sc_empty = 0u; ce->gfx.cur_vp_neg = 0u;
    ce->gfx.vp_count = 0u; ce->gfx.sc_count = 0u; ce->gfx.vp_valid_mask = 0u; ce->gfx.sc_valid_mask = 0u;
    p_vk_descriptors_reset_cmdbuf_state(ce->d.desc);
}

void vk_cmd_exec_quiesce(vk_cmd_exec_t *ce) {
    if (ce) vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_ALL);
}

void vk_cmd_exec_set_parallel_stitch(vk_cmd_exec_t *ce, uint32_t enc_opts) {
    if (ce) vk_pass_exec_set_parallel_stitch(ce->d.pass_exec, enc_opts);
}

void vk_cmd_exec_on_end_frame(vk_cmd_exec_t *ce) {
    if (!ce) return;
    ce->comp_dirty = 0u;
    bs_mem_zero(NULL, ce->gfx.cur_bound_ds, sizeof(ce->gfx.cur_bound_ds));
    bs_mem_zero(NULL, ce->gfx.cur_bound_comp_ds, sizeof(ce->gfx.cur_bound_comp_ds));
    vk_pass_exec_on_end_frame(ce->d.pass_exec);
    p_vk_xfb_on_end_frame(ce->d.xfb);
}

void vk_cmd_exec_mark_comp_dirty(vk_cmd_exec_t *ce) {
    if (!ce) return;
    ce->comp_dirty = 1u;
    p_vk_descriptors_invalidate_active_bp(ce->d.desc);
}

void vk_cmd_exec_restore_push_const(vk_cmd_exec_t *ce) {
    if (!ce || ce->gfx.push_len == 0u) return;
    p_vk_shader_sched_emit_push_const(ce->d.comp, ce->d.frame, ce_enc(ce),
                                ce->gfx.push_buf, ce->gfx.push_len);
}

void vk_cmd_exec_reopen_pass_after_ring_flush(vk_cmd_exec_t *ce) {
    if (ce) vk_pass_exec_reopen_after_ring_flush(ce->d.pass_exec, &ce->gfx);
}

uint32_t vk_cmd_exec_take_flip_draws(vk_cmd_exec_t *ce) {
    if (!ce) return 0u;
    uint32_t n = ce->flip_draw_cnt;
    ce->flip_draw_cnt = 0u;
    return n;
}

/* ============================================================================
 * Draw Commands (Direct, Indexed, Tessellation, Indirect, Mesh)
 * ============================================================================ */

static int ce_cull_discards(const vk_cmd_exec_t *ce) {
    if (ce->gfx.cur_cull_mode != 3u) return 0;
    if (ce->gfx.cur_is_tess == 1u) return 0;
    if (ce->gfx.cur_is_tess >= 2u || ce->gfx.cur_is_mesh) {
        if (ce->gfx.cur_gs_out_topo != 0u || ce->gfx.cur_wide_line == 1u) return 0;
        return (p_vk_gfx_pipes_phys_flags(ce->d.pso, ce->gfx.cur_pso_slot) & VK_PSO_PHYS_FLAG_HAS_SIDE_EFFECTS) ? 0 : 1;
    }
    return (ce->gfx.cur_prim_type == BS_CORE_PRIM_TRIANGLE ||
            ce->gfx.cur_prim_type == BS_CORE_PRIM_TRIANGLE_STRIP ||
            ce->gfx.cur_prim_type == VK_PRIM_TRIANGLE_FAN) ? 1 : 0;
}

static uint32_t ce_depth_bounds_is_empty(float mn, float mx) {
    return (!(mn <= mx) || mx < 0.0f || mn > 1.0f) ? 1u : 0u;
}

static int ce_depth_bounds_discards(const vk_cmd_exec_t *ce) {
    return (ce->gfx.cur_depth_bounds_en && ce->gfx.cur_depth_bounds_empty &&
            vk_pass_exec_has_depth_att(ce->d.pass_exec)) ? 1 : 0;
}

static int ce_skip_raster_discard(const vk_cmd_exec_t *ce) {
    return ((ce->gfx.cur_raster_discard && !ce->gfx.cur_is_tess && !ce->gfx.cur_static_raster_discard) ||
            ce_depth_bounds_discards(ce)) ? 1 : 0;
}
static int ce_draw_is_discarded(const vk_cmd_exec_t *ce) {
    if (ce->gfx.cur_is_tess && p_vk_xfb_is_active(ce->d.xfb)) return 0;
    return (ce_skip_raster_discard(ce) || (ce->gfx.sc_empty && !ce->gfx.cur_static_raster_discard) || ce_cull_discards(ce)) ? 1 : 0;
}
static uint32_t ce_synth_aux_bits(const vk_cmd_exec_t *ce) {
    if (ce->gfx.cur_wide_line) {
        uint32_t dw = 800u, dh = 600u;
        if (!ce->gfx.vp_set && ce->d.get_display_dim) ce->d.get_display_dim(ce->d.cb_ctx, &dw, &dh);
        return vk_pack_wide_line_half_ndc(ce->gfx.cur_line_width, ce->gfx.vp_set ? ce->gfx.vps[0].w : (float)dw,
                                          ce->gfx.vp_set ? ce->gfx.vps[0].h : (float)dh);
    }
    float dz = ce->gfx.vp_set ? (ce->gfx.vps[0].zfar - ce->gfx.vps[0].znear) : 1.0f;
    return (ce->gfx.cur_depth_bias_en && ce->gfx.cur_gs_out_topo == 2u)
        ? vk_calc_point_depth_bias_bits(vk_pass_exec_depth_fmt(ce->d.pass_exec), ce->gfx.cur_depth_bias, ce->gfx.cur_bias_clamp, dz) : 0u;
}

static void ce_emit_fan_direct_draw(vk_cmd_exec_t *ce, uint32_t fan_ib_off, uint32_t in_cnt,
                                    uint32_t inst_cnt, int32_t base_vtx, uint32_t first_inst) {
    uint32_t prim_cnt = vk_prim_count_for_topo(ce->gfx.cur_vk_topo, in_cnt, 1u);
    if (fan_ib_off == 0xFFFFFFFFu || prim_cnt == 0u) return;
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) {
        vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    }
    ce_flush_dyn_vb_strides(ce, 1);
    bs_buf_id sbuf = p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
    bs_core_draw_indexed_t dr = {
        vk_topo_expand_core_prim(ce->gfx.cur_vk_topo),
        prim_cnt * vk_topo_expand_out_verts(ce->gfx.cur_vk_topo), BS_CORE_INDEX_U32,
        VK_INT_IND_SCRATCH_BUF, 1u, fan_ib_off,
        inst_cnt ? inst_cnt : 1u, base_vtx, first_inst, 0u
    };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_indexed) ce->d.frame->enc_draw_indexed(enc, sbuf, &dr);
    ce->flip_draw_cnt++;
    uint32_t ic = inst_cnt ? inst_cnt : 1u;
    ce_note_draw(ce, ce_mul_sat_u32(prim_cnt, ic), (uint64_t)in_cnt * (uint64_t)ic);
}
static void ce_emit_fan_indirect_draw(vk_cmd_exec_t *ce, uint32_t fan_ib_off, uint32_t fan_ind_off,
                                      uint32_t draw_count) {
    if (fan_ib_off == 0xFFFFFFFFu || fan_ind_off == 0xFFFFFFFFu || draw_count == 0u || ce_draw_is_discarded(ce)) return;
    ce_flush_dyn_vb_strides(ce, 0);
    bs_buf_id sbuf = p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
    bs_core_draw_indirect_t dr = {
        vk_topo_expand_core_prim(ce->gfx.cur_vk_topo), BS_CORE_INDEX_U32,
        VK_INT_IND_SCRATCH_BUF, 1u, fan_ib_off, VK_INT_IND_SCRATCH_BUF, 1u, fan_ind_off, draw_count, 20u, 0u, 0u, { 0ull }
    };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_indirect) ce->d.frame->enc_draw_indirect(enc, sbuf, sbuf, &dr);
    ce_note_draw(ce, draw_count, draw_count);
}

static void ce_emit_obj_mesh_draw(vk_cmd_exec_t *ce, int is_idx, uint32_t vtx_cnt, uint32_t inst_cnt,
                                  uint32_t first_v_or_i, int32_t vtx_off, uint32_t first_inst,
                                  bs_buf_id ib_buf, uint32_t ib_slot, uint32_t ib_gen, uint32_t ib_off,
                                  uint32_t ib_u32, uint32_t xfb_flags, uint64_t xfb_ctrl_addr) {
    uint32_t cp       = ce->gfx.cur_patch_cp ? (uint32_t)ce->gfx.cur_patch_cp : 3u;
    uint32_t eff_topo = (ce->gfx.cur_is_tess == 2u) ? (uint32_t)ce->gfx.cur_vk_topo : 10u;
    uint32_t prims    = vk_prim_count_for_topo(eff_topo, vtx_cnt, cp);
    uint32_t inst     = inst_cnt ? inst_cnt : 1u;
    if (prims == 0u || (is_idx && ib_slot == 0u)) return;
    uint32_t dummy_ib = 0u;
    if (is_idx) ce_set_buf_arg(ce, 21u, ib_buf, ib_off, ib_slot, ib_gen);
    else        ce_inline_bytes(ce, 21u, &dummy_ib, (uint32_t)sizeof(dummy_ib));
    uint32_t front_cw  = (ce->gfx.cur_front_face == BS_CORE_WINDING_CW) ? 1u : 0u;
    uint32_t cull_bits = ((ce->gfx.cur_cull_mode & 3u) << 1) | (front_cw << 3);
    uint32_t flg       = (ce->gfx.cur_vp_neg ? 1u : 0u) | cull_bits | ((eff_topo & 15u) << 4) | (prims << 8);
    uint32_t db_bits   = ce_synth_aux_bits(ce);
    uint32_t tdp[12] = {
        is_idx ? 0u : first_v_or_i, first_inst, is_idx ? (uint32_t)vtx_off : 0u, cp,
        (is_idx ? 1u : 0u) | (db_bits ? 2u : 0u), is_idx ? ib_u32 : 0u, is_idx ? first_v_or_i : 0u, flg, db_bits,
        xfb_flags, (uint32_t)(xfb_ctrl_addr & 0xFFFFFFFFull), (uint32_t)(xfb_ctrl_addr >> 32)
    };
    ce_inline_bytes(ce, 20u, tdp, (uint32_t)sizeof(tdp));
    uint32_t otpg = ce->gfx.cur_tess_obj_tpg ? (uint32_t)ce->gfx.cur_tess_obj_tpg : cp;
    uint32_t mtpg = (ce->gfx.cur_is_tess >= 2u) ? 1u : 32u;
    uint32_t gz   = (ce->gfx.cur_is_tess == 3u && ce->gfx.cur_tess_obj_z) ? (uint32_t)ce->gfx.cur_tess_obj_z : 1u;
    bs_core_draw_mesh_t dm = { prims, inst, gz, otpg, 1u, 1u, mtpg, 1u, 1u, 0u };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_mesh) ce->d.frame->enc_draw_mesh(enc, &dm);
    ce->flip_draw_cnt++;
    ce_note_draw(ce, ce_mul_sat_u32(prims, inst), (uint64_t)vtx_cnt * (uint64_t)inst);
}

static int ce_pop_ib_widen(vk_cmd_exec_t *ce, int is_idx, uint32_t *out_off, uint32_t *out_kind) {
    *out_off = 0xFFFFFFFFu;
    uint32_t k = is_idx ? vk_ib_widen_kind(ce->gfx.ib_is_u8, ce->gfx.ib_is_u32, ce->gfx.cur_is_tess,
                                           ce->gfx.cur_vk_topo, ce->gfx.cur_prim_restart) : 0u;
    *out_kind = k;
    return (k != 0u && ce->gfx.ib_slot != 0u &&
            vk_pass_prescan_next_u8_off(ce->d.prescan, out_off) && *out_off != 0xFFFFFFFFu) ? 1 : 0;
}

static void ce_exec_draw_indexed(vk_cmd_exec_t *ce, const vk_cmd_draw_indexed_t *c) {
    if (!ce->gfx.cur_is_tess && vk_topo_needs_ib_expand(ce->gfx.cur_vk_topo)) {
        uint32_t fan_ib_off = 0xFFFFFFFFu;
        (void)vk_pass_prescan_next_fan_draw(ce->d.prescan, &fan_ib_off, NULL);
        if (ce_draw_is_discarded(ce)) return;
        ce_emit_fan_direct_draw(ce, fan_ib_off, c->index_count, c->instance_count, c->vertex_offset, c->first_instance);
        return;
    }
    uint32_t u8_off = 0xFFFFFFFFu, wkind = 0u;
    int use_u8 = ce_pop_ib_widen(ce, 1, &u8_off, &wkind);
    if (ce_draw_is_discarded(ce)) {
        if (ce_skip_raster_discard(ce)) {
            uint32_t ic = c->instance_count ? c->instance_count : 1u;
            ce_note_pstat(ce, (uint64_t)c->index_count * ic, (uint64_t)vk_prim_count_for_topo(ce->gfx.cur_vk_topo, c->index_count, 1u) * ic, 1);
        }
        return;
    }
    if (wkind == 1u && !use_u8) return;
    uint32_t xfb_fl = 0u; uint64_t xfb_ca = 0ull;
    if (__builtin_expect(ce->gfx.cur_is_tess != 0u, 0) && c->index_count > 0u) {
        p_vk_xfb_prepare_draw(ce->d.xfb, (ce->gfx.cur_raster_discard || ce->gfx.cur_static_raster_discard) ? 1 : 0, &xfb_fl, &xfb_ca);
    }
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    ce_flush_dyn_vb_strides(ce, 1);
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    bs_buf_id ib_buf = use_u8 ? p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u) : ce->gfx.ib_buf;
    uint32_t ib_slot = use_u8 ? VK_INT_IND_SCRATCH_BUF : ce->gfx.ib_slot;
    uint32_t ib_gen  = use_u8 ? 1u : ce->gfx.ib_gen;
    if (__builtin_expect(ce->gfx.cur_is_tess != 0u, 0)) {
        ce_emit_obj_mesh_draw(ce, 1, c->index_count, c->instance_count, use_u8 ? 0u : c->first_index,
                              c->vertex_offset, c->first_instance, ib_buf, ib_slot, ib_gen,
                              use_u8 ? u8_off : ce->gfx.ib_byte_offset, (!use_u8 && ce->gfx.ib_is_u32) ? 1u : 0u,
                              xfb_fl, xfb_ca);
        return;
    }
    uint32_t idx_bytes = ce->gfx.ib_is_u32 ? 4u : 2u;
    uint32_t draw_ic   = c->index_count;
    if (wkind != 1u && ce->gfx.ib_avail_bytes != UINT64_MAX) {
        uint64_t max_idx = ce->gfx.ib_avail_bytes / (uint64_t)idx_bytes;
        if ((uint64_t)c->first_index >= max_idx) return;
        uint64_t rem_idx = max_idx - (uint64_t)c->first_index;
        if ((uint64_t)draw_ic > rem_idx) draw_ic = (uint32_t)rem_idx;
        if (draw_ic == 0u) return;
    }
    int eff_u32 = use_u8 ? (wkind == 2u) : (ce->gfx.ib_is_u32 != 0u);
    bs_core_draw_indexed_t dr = {
        ce->gfx.cur_prim_type, draw_ic, eff_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16,
        ib_slot, ib_gen, use_u8 ? u8_off : (ce->gfx.ib_byte_offset + c->first_index * idx_bytes),
        c->instance_count ? c->instance_count : 1u, c->vertex_offset, c->first_instance, 0u
    };
    if (enc && ce->d.frame && ce->d.frame->enc_draw_indexed) ce->d.frame->enc_draw_indexed(enc, ib_buf, &dr);
    ce->flip_draw_cnt++;
    uint32_t ic = c->instance_count ? c->instance_count : 1u;
    ce_note_draw(ce, ce_mul_sat_u32(vk_prim_count_for_topo(ce->gfx.cur_vk_topo, draw_ic, 1u), ic), (uint64_t)draw_ic * ic);
}
static void ce_exec_draw(vk_cmd_exec_t *ce, const vk_cmd_draw_t *c) {
    if (!ce->gfx.cur_is_tess && vk_topo_needs_ib_expand(ce->gfx.cur_vk_topo)) {
        uint32_t fan_ib_off = 0xFFFFFFFFu;
        (void)vk_pass_prescan_next_fan_draw(ce->d.prescan, &fan_ib_off, NULL);
        if (ce_draw_is_discarded(ce)) return;
        ce_emit_fan_direct_draw(ce, fan_ib_off, c->vertex_count, c->instance_count, 0, c->first_instance);
        return;
    }
    if (ce_draw_is_discarded(ce)) {
        if (ce_skip_raster_discard(ce)) {
            uint32_t ic = c->instance_count ? c->instance_count : 1u;
            ce_note_pstat(ce, (uint64_t)c->vertex_count * ic, (uint64_t)vk_prim_count_for_topo(ce->gfx.cur_vk_topo, c->vertex_count, 1u) * ic, 1);
        }
        return;
    }
    uint32_t xfb_fl = 0u; uint64_t xfb_ca = 0ull;
    if (ce->gfx.cur_is_tess && c->vertex_count > 0u) {
        p_vk_xfb_prepare_draw(ce->d.xfb, (ce->gfx.cur_raster_discard || ce->gfx.cur_static_raster_discard) ? 1 : 0, &xfb_fl, &xfb_ca);
    }
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    ce_flush_dyn_vb_strides(ce, 1);
    if (ce->gfx.cur_is_tess) {
        ce_emit_obj_mesh_draw(ce, 0, c->vertex_count, c->instance_count, c->first_vertex,
                              0, c->first_instance, (bs_buf_id){ 0ull }, 0u, 0u, 0u, 0u, xfb_fl, xfb_ca);
        return;
    }
    ce->flip_draw_cnt++;
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    uint32_t ic = c->instance_count ? c->instance_count : 1u;
    bs_core_draw_t dr = { ce->gfx.cur_prim_type, c->first_vertex, c->vertex_count, ic, c->first_instance, 0u };
    if (enc && ce->d.frame && ce->d.frame->enc_draw) ce->d.frame->enc_draw(enc, &dr);
    ce_note_draw(ce, ce_mul_sat_u32(vk_prim_count_for_topo(ce->gfx.cur_vk_topo, c->vertex_count, 1u), ic), (uint64_t)c->vertex_count * ic);
}

static uint32_t ce_prepare_tess_ind_off(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *sh, int force_now) {
    uint32_t toff = force_now ? VK_PS_TESS_IND_DEFERRED : vk_pass_prescan_next_tess_ind_off(ce->d.prescan);
    int rdisc = (ce->gfx.cur_raster_discard || ce->gfx.cur_static_raster_discard) ? 1 : 0;
    if (toff == VK_PS_TESS_IND_DEFERRED || p_vk_xfb_is_active(ce->d.xfb) || rdisc || ce->gfx.cur_wide_line) {
        uint32_t xfb_fl = 0u; uint64_t xfb_ca = 0ull;
        p_vk_xfb_prepare_draw(ce->d.xfb, rdisc, &xfb_fl, &xfb_ca);
        vk_pass_exec_split_for_compute(ce->d.pass_exec);
        toff = vk_pass_prescan_dispatch_tess_ind_now(ce->d.prescan, &ce->gfx, sh, ce_synth_aux_bits(ce), xfb_fl, xfb_ca);
        if (toff != 0xFFFFFFFFu && ce->d.rg) {
            ce->d.frame->emit_stage_barrier(ce->d.rg, ce_enc(ce), BS_CORE_STAGE_DISPATCH_BIT,
                                            BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                                            BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
        }
        p_vk_descriptors_invalidate_active_bp(ce->d.desc);
    }
    return toff;
}

static void ce_exec_tess_indirect_draws(vk_cmd_exec_t *ce, uint32_t toff, uint32_t draw_count,
                                        int is_idx, int use_u8, uint32_t u8_off) {
    if (ce_draw_is_discarded(ce) || toff == 0xFFFFFFFFu ||
        (is_idx && ce->gfx.ib_slot == 0u) || (is_idx && ce->gfx.ib_is_u8 && !use_u8)) {
        return;
    }
    ce_flush_dyn_vb_strides(ce, 0);
    bs_buf_id tbuf = p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_TESS_IND_BUF, 1u);
    bs_buf_id ib_buf = is_idx
        ? (use_u8 ? p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u) : ce->gfx.ib_buf)
        : tbuf;
    ce_set_buf_arg(ce, 21u, ib_buf,
                   is_idx ? (use_u8 ? u8_off : ce->gfx.ib_byte_offset) : 0u,
                   is_idx ? (use_u8 ? VK_INT_IND_SCRATCH_BUF : ce->gfx.ib_slot) : VK_INT_TESS_IND_BUF,
                   is_idx ? (use_u8 ? 1u : ce->gfx.ib_gen) : 1u);
    uint32_t otpg = ce->gfx.cur_tess_obj_tpg ? (uint32_t)ce->gfx.cur_tess_obj_tpg : (ce->gfx.cur_patch_cp ? (uint32_t)ce->gfx.cur_patch_cp : 3u);
    uint32_t mtpg = (ce->gfx.cur_is_tess >= 2u) ? 1u : 32u;
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    for (uint32_t di = 0u; di < draw_count; di++) {
        ce_set_buf_arg(ce, 20u, tbuf, toff + di * 64u + 16u, VK_INT_TESS_IND_BUF, 1u);
        bs_core_draw_mesh_indirect_t dmi = {
            VK_INT_TESS_IND_BUF, 1u, toff + di * 64u, 1u, 64u, otpg, 1u, 1u, mtpg, 1u, 1u, di
        };
        if (enc && ce->d.frame && ce->d.frame->enc_draw_mesh_indirect) ce->d.frame->enc_draw_mesh_indirect(enc, tbuf, &dmi);
    }
    ce->flip_draw_cnt++;
    ce_note_draw(ce, draw_count, draw_count);
}

static void ce_exec_draw_indirect(vk_cmd_exec_t *ce, const vk_cmd_draw_indexed_indirect_t *c, int is_idx) {
    if (!ce->gfx.cur_is_tess && vk_topo_needs_ib_expand(ce->gfx.cur_vk_topo)) {
        uint32_t fan_ib_off = 0xFFFFFFFFu, fan_ind_off = 0xFFFFFFFFu;
        (void)vk_pass_prescan_next_fan_draw(ce->d.prescan, &fan_ib_off, &fan_ind_off);
        if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
        ce_emit_fan_indirect_draw(ce, fan_ib_off, fan_ind_off, c->draw_count);
        return;
    }
    uint32_t u8_off = 0xFFFFFFFFu, wkind = 0u;
    int use_u8 = ce_pop_ib_widen(ce, is_idx, &u8_off, &wkind);
    uint32_t toff = ce->gfx.cur_is_tess ? ce_prepare_tess_ind_off(ce, (const vk_cmd_hdr_t *)c, 0) : 0xFFFFFFFFu;
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    if (ce->gfx.cur_is_tess) { ce_exec_tess_indirect_draws(ce, toff, c->draw_count, is_idx, use_u8, u8_off); return; }
    if (ce_draw_is_discarded(ce) || (wkind == 1u && !use_u8)) return;
    ce_flush_dyn_vb_strides(ce, 0);
    uint32_t boff = 0u;
    bs_buf_id ind_buf = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->buf_slot, c->buf_gen, &boff);
    bs_buf_id ib_buf  = is_idx
        ? (use_u8 ? p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u) : ce->gfx.ib_buf)
        : (bs_buf_id){ 0ull };
    int eff_u32 = use_u8 ? (wkind == 2u) : (ce->gfx.ib_is_u32 != 0u);
    bs_core_draw_indirect_t dr = {
        ce->gfx.cur_prim_type, is_idx ? (eff_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16) : 0u,
        is_idx ? (use_u8 ? VK_INT_IND_SCRATCH_BUF : ce->gfx.ib_slot) : 0u,
        is_idx ? (use_u8 ? 1u : ce->gfx.ib_gen) : 0u,
        is_idx ? (use_u8 ? u8_off : ce->gfx.ib_byte_offset) : 0u,
        c->buf_slot, c->buf_gen, c->byte_offset + boff, c->draw_count,
        is_idx ? c->stride : (c->stride ? c->stride : 16u), 0u, 0u, { 0ull }
    };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_indirect) ce->d.frame->enc_draw_indirect(enc, ind_buf, ib_buf, &dr);
    ce_note_draw(ce, c->draw_count, c->draw_count);
}

static void ce_exec_draw_indirect_count(vk_cmd_exec_t *ce, const vk_cmd_draw_indirect_count_t *c, int is_idx) {
    if (!ce->gfx.cur_is_tess && vk_topo_needs_ib_expand(ce->gfx.cur_vk_topo)) {
        uint32_t fan_ib_off = 0xFFFFFFFFu, fan_ind_off = 0xFFFFFFFFu;
        (void)vk_pass_prescan_next_fan_draw(ce->d.prescan, &fan_ib_off, &fan_ind_off);
        if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
        ce_emit_fan_indirect_draw(ce, fan_ib_off, fan_ind_off, c->max_draw_count);
        return;
    }
    uint32_t u8_off = 0xFFFFFFFFu, wkind = 0u;
    int use_u8 = ce_pop_ib_widen(ce, is_idx, &u8_off, &wkind);
    uint32_t toff = ce->gfx.cur_is_tess ? ce_prepare_tess_ind_off(ce, (const vk_cmd_hdr_t *)c, 0) : 0xFFFFFFFFu;
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    if (ce->gfx.cur_is_tess) { ce_exec_tess_indirect_draws(ce, toff, c->max_draw_count, is_idx, use_u8, u8_off); return; }
    uint32_t stride = c->stride ? c->stride : (is_idx ? 20u : 16u);
    uint32_t draw_slot = c->buf_slot, draw_gen = c->buf_gen, draw_boff = 0u;
    bs_buf_id draw_buf = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->buf_slot, c->buf_gen, &draw_boff);
    uint32_t draw_off = c->byte_offset + draw_boff, po = 0xFFFFFFFFu;
    if (vk_pass_prescan_next_ind_off(ce->d.prescan, &po) && po != 0xFFFFFFFFu) {
        draw_buf = p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
        draw_slot = VK_INT_IND_SCRATCH_BUF; draw_gen = 1u; draw_off = po;
    }
    if (ce_draw_is_discarded(ce) || (wkind == 1u && !use_u8)) return;
    ce_flush_dyn_vb_strides(ce, 0);
    bs_buf_id ib_buf = is_idx
        ? (use_u8 ? p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u) : ce->gfx.ib_buf)
        : (bs_buf_id){ 0ull };
    int eff_u32 = use_u8 ? (wkind == 2u) : (ce->gfx.ib_is_u32 != 0u);
    bs_core_draw_indirect_t dr = {
        ce->gfx.cur_prim_type, is_idx ? (eff_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16) : 0u,
        is_idx ? (use_u8 ? VK_INT_IND_SCRATCH_BUF : ce->gfx.ib_slot) : 0u,
        is_idx ? (use_u8 ? 1u : ce->gfx.ib_gen) : 0u,
        is_idx ? (use_u8 ? u8_off : ce->gfx.ib_byte_offset) : 0u,
        draw_slot, draw_gen, draw_off, c->max_draw_count, stride, 0u, 0u, { 0ull }
    };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_indirect) ce->d.frame->enc_draw_indirect(enc, draw_buf, ib_buf, &dr);
    ce_note_draw(ce, c->max_draw_count, c->max_draw_count);
}

static void ce_exec_draw_indirect_byte_count(vk_cmd_exec_t *ce, const vk_cmd_draw_ind_byte_cnt_t *c) {
    if (ce_draw_is_discarded(ce) || c->instance_count == 0u || c->vertex_stride == 0u) return;
    bs_buf_id sbuf = { 0ull };
    uint32_t sslot = 0u, soff = 0u;
    if (!p_vk_xfb_prep_draw_indirect_byte_count(ce->d.xfb, c, &sbuf, &sslot, &soff)) return;
    if (ce->gfx.cur_is_tess) {
        vk_cmd_draw_indexed_indirect_t fk = { { VK_CMD_DRAW_INDIRECT, (uint16_t)sizeof(fk) }, sslot, 1u, soff, 1u, 16u, 0u };
        uint32_t toff = ce_prepare_tess_ind_off(ce, &fk.h, 1);
        if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
        ce_exec_tess_indirect_draws(ce, toff, 1u, 0, 0, 0u);
        return;
    }
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    ce_flush_dyn_vb_strides(ce, 0);
    bs_core_draw_indirect_t dr = { ce->gfx.cur_prim_type, 0u, 0u, 0u, 0u, sslot, 1u, soff, 1u, 16u, 0u, 0u, { 0ull } };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_indirect) ce->d.frame->enc_draw_indirect(enc, sbuf, (bs_buf_id){ 0ull }, &dr);
    ce->flip_draw_cnt++;
    ce_note_draw(ce, 1u, 1u);
}

static void ce_prep_mesh_draw(vk_cmd_exec_t *ce) {
    ce_activate_gfx_descriptors(ce);
    if (__builtin_expect(p_vk_shader_sched_has_mesh_ovf(ce->d.comp), 0)) {
        bs_buf_id ovf = p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_MESH_OVF_BUF, 1u);
        if (!BS_BUF_ID_IS_VALID(ovf)) {
            ovf = p_vk_kit_buffer_buf_create_internal(ce->d.mm, VK_INT_MESH_OVF_BUF, 1u, VK_INT_MESH_OVF_BYTES, NULL, 0u, ce_frame_n(ce));
        }
        if (BS_BUF_ID_IS_VALID(ovf)) ce_set_buf_arg(ce, P_VK_BIND_MESH_OVF_BUF_IDX, ovf, 0u, VK_INT_MESH_OVF_BUF, 1u);
    }
}

static void ce_exec_draw_mesh(vk_cmd_exec_t *ce, const vk_cmd_draw_mesh_tasks_t *c) {
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    if (ce_draw_is_discarded(ce) || !ce->gfx.cur_is_mesh) return;
    if (c->gx == 0u || c->gy == 0u || c->gz == 0u) return;
    ce_prep_mesh_draw(ce);
    bs_core_draw_mesh_t dm;
    p_vk_mesh_shader_build_draw_pkt(c->gx, c->gy, c->gz, ce->gfx.cur_mesh_obj_tpg, ce->gfx.cur_mesh_mesh_tpg, &dm);
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_mesh) ce->d.frame->enc_draw_mesh(enc, &dm);
    ce_note_draw(ce, ce_mul_sat_u32(ce_mul_sat_u32(c->gx, c->gy), c->gz), 0ull);
}
static void ce_exec_draw_mesh_indirect(vk_cmd_exec_t *ce, const vk_cmd_draw_indexed_indirect_t *c) {
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    if (ce_draw_is_discarded(ce) || !ce->gfx.cur_is_mesh || c->draw_count == 0u) return;
    ce_prep_mesh_draw(ce);
    uint32_t boff = 0u;
    bs_buf_id ind_buf = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->buf_slot, c->buf_gen, &boff);
    bs_core_draw_mesh_indirect_t dmi;
    p_vk_mesh_shader_build_draw_indirect_pkt(c->buf_slot, c->buf_gen, c->byte_offset + boff, c->draw_count, c->stride,
                                    ce->gfx.cur_mesh_obj_tpg, ce->gfx.cur_mesh_mesh_tpg, &dmi);
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_mesh_indirect) ce->d.frame->enc_draw_mesh_indirect(enc, ind_buf, &dmi);
    ce_note_draw(ce, c->draw_count, 0ull);
}
static void ce_exec_draw_mesh_indirect_count(vk_cmd_exec_t *ce, const vk_cmd_draw_indirect_count_t *c) {
    if (__builtin_expect(vk_pass_exec_needs_prepare_draw(ce->d.pass_exec), 0)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
    uint32_t draw_slot = c->buf_slot, draw_gen = c->buf_gen, draw_boff = 0u;
    bs_buf_id draw_buf = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->buf_slot, c->buf_gen, &draw_boff);
    uint32_t draw_off = c->byte_offset + draw_boff, po = 0xFFFFFFFFu;
    if (vk_pass_prescan_next_ind_off(ce->d.prescan, &po) && po != 0xFFFFFFFFu) {
        draw_buf = p_vk_kit_buffer_buf_resolve_internal(ce->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
        draw_slot = VK_INT_IND_SCRATCH_BUF; draw_gen = 1u; draw_off = po;
    }
    if (ce_draw_is_discarded(ce) || !ce->gfx.cur_is_mesh || c->max_draw_count == 0u) return;
    ce_prep_mesh_draw(ce);
    bs_core_draw_mesh_indirect_t dmi;
    p_vk_mesh_shader_build_draw_indirect_pkt(draw_slot, draw_gen, draw_off, c->max_draw_count, c->stride,
                                    ce->gfx.cur_mesh_obj_tpg, ce->gfx.cur_mesh_mesh_tpg, &dmi);
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.frame && ce->d.frame->enc_draw_mesh_indirect) ce->d.frame->enc_draw_mesh_indirect(enc, draw_buf, &dmi);
    ce_note_draw(ce, c->max_draw_count, 0ull);
}

/* ============================================================================
 * Pipeline, Dynamic State, Raster, Viewport/Scissor & Binding Commands
 * ============================================================================ */

static void ce_apply_dyn_stencil_masks(vk_cmd_exec_t *ce) {
    vk_create_ds_stencil_pkt_t base_desc;
    int has_base = p_vk_gfx_pipes_get_static_stencil_desc(ce->d.pso, ce->gfx.cur_ds_base_slot, &base_desc);
    int base_has_stencil = (has_base && base_desc.stencil_enable != 0u);
    int want_stencil = ce->gfx.cur_stencil_en_dyn ? (ce->gfx.cur_stencil_en != 0u) : base_has_stencil;
    if (!want_stencil) {
        ce->gfx.cur_ds_slot = ce->gfx.cur_depth_test
            ? (VK_INT_DS_BASE + (ce->gfx.cur_depth_op & 7u) * 2u + (ce->gfx.cur_depth_write ? 1u : 0u))
            : VK_INT_DS_OFF;
        ce->gfx.cur_ds_gen = 1u;
        return;
    }
    bs_core_ds_stencil_desc_t ds;
    if (has_base) {
        ds = base_desc;
    } else {
        bs_mem_zero(NULL, &ds, sizeof(ds));
        ds.front.compare_func = 7u;
        ds.front.read_mask    = 0xFFu;
        ds.front.write_mask   = 0xFFu;
        ds.back               = ds.front;
    }
    ds.stencil_enable     = 1u;
    ds.depth_compare_func = ce->gfx.cur_depth_test ? (ce->gfx.cur_depth_op & 7u) : 7u;
    ds.depth_write_enable = (ce->gfx.cur_depth_test && ce->gfx.cur_depth_write) ? 1u : 0u;
    if (ce->gfx.cur_stencil_dyn_mask & 1u) {
        ds.front.read_mask = ce->gfx.cur_stencil_cmp_f;
        ds.back.read_mask  = ce->gfx.cur_stencil_cmp_b;
    }
    if (ce->gfx.cur_stencil_dyn_mask & 2u) {
        ds.front.write_mask = ce->gfx.cur_stencil_wr_f;
        ds.back.write_mask  = ce->gfx.cur_stencil_wr_b;
    }
    if (ce->gfx.cur_stencil_op_dyn_f) {
        ds.front.fail_op       = ce->gfx.cur_stencil_f.fail_op;
        ds.front.pass_op       = ce->gfx.cur_stencil_f.pass_op;
        ds.front.depth_fail_op = ce->gfx.cur_stencil_f.depth_fail_op;
        ds.front.compare_func  = ce->gfx.cur_stencil_f.compare_func;
    }
    if (ce->gfx.cur_stencil_op_dyn_b) {
        ds.back.fail_op       = ce->gfx.cur_stencil_b.fail_op;
        ds.back.pass_op       = ce->gfx.cur_stencil_b.pass_op;
        ds.back.depth_fail_op = ce->gfx.cur_stencil_b.depth_fail_op;
        ds.back.compare_func  = ce->gfx.cur_stencil_b.compare_func;
    }
    uint32_t dslot = 0u, dgen = 0u;
    p_vk_gfx_pipes_alloc_static_stencil_ds(ce->d.pso, &ds, ce->gfx.cur_ds_base_slot, ce->gfx.cur_ds_slot, &dslot, &dgen);
    ce->gfx.cur_ds_slot = dslot;
    ce->gfx.cur_ds_gen  = dgen;
}

static constexpr uint64_t kCeWiredPipeDynMask =
    VK_WIRE_DYN_VIEWPORT | VK_WIRE_DYN_SCISSOR | VK_WIRE_DYN_DEPTH_BIAS |
    VK_WIRE_DYN_BLEND_CONSTANTS | VK_WIRE_DYN_STENCIL_CMP_MASK | VK_WIRE_DYN_STENCIL_WR_MASK |
    VK_WIRE_DYN_STENCIL_REF | VK_WIRE_DYN_VTX_INPUT_STRIDE | VK_WIRE_DYN_CULL_MODE |
    VK_WIRE_DYN_FRONT_FACE | VK_WIRE_DYN_PRIMITIVE_TOPOLOGY | VK_WIRE_DYN_DEPTH_TEST_ENABLE |
    VK_WIRE_DYN_DEPTH_WRITE_ENABLE | VK_WIRE_DYN_DEPTH_COMPARE_OP | VK_WIRE_DYN_DEPTH_BOUNDS |
    VK_WIRE_DYN_DEPTH_BOUNDS_ENABLE | VK_WIRE_DYN_STENCIL_TEST_ENABLE | VK_WIRE_DYN_STENCIL_OP |
    VK_WIRE_DYN_RASTER_DISCARD | VK_WIRE_DYN_DEPTH_BIAS_ENABLE | VK_WIRE_DYN_PRIM_RESTART_ENABLE |
    VK_WIRE_DYN_LINE_WIDTH | VK_WIRE_DYN_LINE_STIPPLE | VK_WIRE_DYN_VP_WITH_COUNT |
    VK_WIRE_DYN_SC_WITH_COUNT | VK_WIRE_DYN_SAMPLE_LOCATIONS;

static constexpr uint32_t kCeWiredCmdDynMask =
    VK_DYN_CULL_BIT | VK_DYN_FRONT_FACE_BIT | VK_DYN_PRIM_TYPE_BIT |
    VK_DYN_DEPTH_TEST_BIT | VK_DYN_DEPTH_WRITE_BIT | VK_DYN_DEPTH_OP_BIT |
    VK_DYN_STENCIL_REF_BIT | VK_DYN_RASTER_DISCARD_BIT | VK_DYN_VB_STRIDE_BIT |
    VK_DYN_STENCIL_CMP_MASK_BIT | VK_DYN_STENCIL_WR_MASK_BIT | VK_DYN_STENCIL_ENABLE_BIT |
    VK_DYN_STENCIL_OP_BIT | VK_DYN_LINE_WIDTH_BIT | VK_DYN_DEPTH_BOUNDS_BIT |
    VK_DYN_DEPTH_BOUNDS_EN_BIT | VK_DYN_PRIM_RESTART_BIT | VK_DYN_LINE_STIPPLE_BIT |
    VK_DYN_RT_STACK_SIZE_BIT;

static uint32_t ce_bind_pipe_apply_ds(vk_cmd_exec_t *ce, uint32_t pso_id, const vk_gpso_bind_info_t *hg,
                                      uint32_t *out_ds_gen) {
    uint64_t dyn = hg->dyn_state_mask;
    if (__builtin_expect((dyn & ~kCeWiredPipeDynMask) != 0ull, 0)) {
        bs_nibbler_fault(ce->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "unwired_dyn_state", __func__,
                         pso_id, 0u, BS_NIB_FMT_HEX, "pipe_unwired_dyn_mask",
                         (uint32_t)((dyn & ~kCeWiredPipeDynMask) & 0x7FFFFFFFull));
    }
    uint32_t ds_slot = VK_INT_DS_OFF, ds_gen = 1u;
    ce->gfx.cur_ds_base_slot     = 0u;
    ce->gfx.cur_stencil_dyn_mask = hg->stencil_dyn_mask;
    if (!(dyn & VK_WIRE_DYN_STENCIL_TEST_ENABLE)) ce->gfx.cur_stencil_en_dyn = 0u;
    if (!(dyn & VK_WIRE_DYN_STENCIL_OP)) {
        ce->gfx.cur_stencil_op_dyn_f = 0u;
        ce->gfx.cur_stencil_op_dyn_b = 0u;
    }
    if (!(dyn & VK_WIRE_DYN_DEPTH_TEST_ENABLE))  ce->gfx.cur_depth_test  = hg->depth_test;
    if (!(dyn & VK_WIRE_DYN_DEPTH_WRITE_ENABLE)) ce->gfx.cur_depth_write = hg->depth_write;
    if (!(dyn & VK_WIRE_DYN_DEPTH_COMPARE_OP))   ce->gfx.cur_depth_op    = hg->depth_op;

    if (hg->stencil_ds_slot != 0u) {
        p_vk_gfx_pipes_refresh_gpso_stencil_ds(ce->d.pso, pso_id, ce->gfx.cur_ds_base_slot,
                                           ce->gfx.cur_ds_slot, &ds_slot, &ds_gen);
        ce->gfx.cur_ds_base_slot = ds_slot;
    }
    int has_dyn_ds = ((dyn & (VK_WIRE_DYN_DEPTH_TEST_ENABLE | VK_WIRE_DYN_DEPTH_WRITE_ENABLE |
                              VK_WIRE_DYN_DEPTH_COMPARE_OP | VK_WIRE_DYN_STENCIL_TEST_ENABLE |
                              VK_WIRE_DYN_STENCIL_OP | VK_WIRE_DYN_STENCIL_CMP_MASK |
                              VK_WIRE_DYN_STENCIL_WR_MASK)) != 0ull) ? 1 : 0;
    if (has_dyn_ds || (p_vk_gfx_pipes_is_static_stencil_slot(ce->gfx.cur_ds_base_slot) && ce->gfx.cur_stencil_dyn_mask != 0u)) {
        ce_apply_dyn_stencil_masks(ce);
        ds_slot = ce->gfx.cur_ds_slot;
        ds_gen  = ce->gfx.cur_ds_gen;
    } else if (ce->gfx.cur_ds_base_slot != 0u) {
        ce->gfx.cur_ds_slot = ds_slot;
        ce->gfx.cur_ds_gen  = ds_gen;
    } else {
        if (ce->gfx.cur_depth_test) {
            ds_slot = VK_INT_DS_BASE + (ce->gfx.cur_depth_op & 7u) * 2u + (ce->gfx.cur_depth_write ? 1u : 0u);
        }
        ce->gfx.cur_ds_slot = ds_slot;
        ce->gfx.cur_ds_gen  = ds_gen;
    }
    *out_ds_gen = ds_gen;
    return ds_slot;
}

static uint32_t ce_bind_pipe_apply_raster_vp(vk_cmd_exec_t *ce, const vk_gpso_bind_info_t *hg) {
    uint64_t dyn = hg->dyn_state_mask;
    if (hg->has_static_stencil_ref) {
        ce->gfx.cur_stencil_ref = 0x10000u | (uint32_t)(hg->stencil_ref_front & 0xFFu) |
                                  ((uint32_t)(hg->stencil_ref_back & 0xFFu) << 8);
    }
    uint32_t want_clip = hg->depth_clip_clamp;
    uint32_t want_fill = hg->fill_mode_lines;
    uint32_t want_bias = (dyn & VK_WIRE_DYN_DEPTH_BIAS_ENABLE) ? ce->gfx.cur_depth_bias_en : hg->depth_bias_en;
    uint32_t want_db   = (dyn & VK_WIRE_DYN_DEPTH_BOUNDS_ENABLE) ? ce->gfx.cur_depth_bounds_en : hg->depth_bounds_en;
    ce->gfx.cur_static_raster_discard = hg->raster_discard;
    if (!(dyn & VK_WIRE_DYN_RASTER_DISCARD))      ce->gfx.cur_raster_discard = hg->raster_discard;
    if (!(dyn & VK_WIRE_DYN_PRIM_RESTART_ENABLE)) ce->gfx.cur_prim_restart   = hg->prim_restart_enable;
    if (!(dyn & VK_WIRE_DYN_LINE_WIDTH))          ce->gfx.cur_line_width     = hg->line_width;
    ce->gfx.cur_line_raster_mode = hg->line_raster_mode;
    ce->gfx.cur_pso_sample_count = hg->sample_count ? hg->sample_count : 1u;
    ce->gfx.cur_sl_enable        = hg->sample_locs_enable;
    ce->gfx.cur_sl_dynamic       = (dyn & VK_WIRE_DYN_SAMPLE_LOCATIONS) ? 1u : 0u;
    ce->gfx.cur_sl_static_cnt    = hg->sample_locs_count;
    if (hg->sample_locs_count > 0u && hg->sample_locs) {
        bs_mem_copy(NULL, ce->gfx.cur_sl_static, sizeof(ce->gfx.cur_sl_static),
                    hg->sample_locs, (uint64_t)hg->sample_locs_count * sizeof(bs_core_sample_pos_t));
    }
    ce->gfx.cur_vb_dyn_stride = hg->vb_dyn_stride;
    ce->gfx.cur_robust_vtx    = hg->robust_vtx;
    if (!ce->gfx.cur_vb_dyn_stride) {
        ce->gfx.cur_vb_stride_set_mask = 0u;
        if (ce->gfx.cur_robust_vtx && hg->vb_strides) {
            bs_mem_copy(NULL, ce->gfx.cur_vb_strides, sizeof(ce->gfx.cur_vb_strides),
                        hg->vb_strides, sizeof(ce->gfx.cur_vb_strides));
            ce->gfx.vb_strides_dirty = 1u;
        }
    } else if (hg->vb_strides) {
        for (uint32_t b = 0u; b < P_VK_BIND_MAX_PULL_BINDS; b++) {
            if (!(ce->gfx.cur_vb_stride_set_mask & (1u << b)) && hg->vb_strides[b] != 0u) ce->gfx.cur_vb_strides[b] = hg->vb_strides[b];
        }
        ce->gfx.vb_strides_dirty = 1u;
    }
    uint32_t rmask = 0u;
    if (want_clip != ce->gfx.cur_depth_clip_clamp) { ce->gfx.cur_depth_clip_clamp = want_clip; rmask |= BS_CORE_RASTER_DEPTH_CLIP_BIT; }
    if (want_fill != ce->gfx.cur_fill_mode_lines)  { ce->gfx.cur_fill_mode_lines  = want_fill; rmask |= BS_CORE_RASTER_FILL_MODE_BIT; }
    if (want_bias != ce->gfx.cur_depth_bias_en)    { ce->gfx.cur_depth_bias_en    = want_bias; rmask |= BS_CORE_RASTER_DEPTH_BIAS_BIT; }
    if (want_db != ce->gfx.cur_depth_bounds_en) {
        ce->gfx.cur_depth_bounds_en = want_db;
        rmask |= BS_CORE_RASTER_DEPTH_BOUNDS_BIT;
    }
    if (hg->has_static_depth_bounds) {
        ce->gfx.cur_depth_bounds_min   = hg->depth_bounds_min;
        ce->gfx.cur_depth_bounds_max   = hg->depth_bounds_max;
        ce->gfx.cur_depth_bounds_empty = ce_depth_bounds_is_empty(hg->depth_bounds_min, hg->depth_bounds_max);
        if (ce->gfx.cur_depth_bounds_en) rmask |= BS_CORE_RASTER_DEPTH_BOUNDS_BIT;
    } else if (rmask & BS_CORE_RASTER_DEPTH_BOUNDS_BIT) {
        ce->gfx.cur_depth_bounds_empty = ce_depth_bounds_is_empty(ce->gfx.cur_depth_bounds_min, ce->gfx.cur_depth_bounds_max);
    }
    if (hg->has_static_depth_bias) {
        ce->gfx.cur_depth_bias  = hg->depth_bias_const;
        ce->gfx.cur_slope_scale = hg->depth_bias_slope;
        ce->gfx.cur_bias_clamp  = hg->depth_bias_clamp;
        rmask |= BS_CORE_RASTER_DEPTH_BIAS_BIT;
    }
    if (hg->has_static_blend_const && hg->blend_const) {
        bs_mem_copy(NULL, ce->gfx.cur_blend_rgba, sizeof(ce->gfx.cur_blend_rgba),
                    hg->blend_const, sizeof(ce->gfx.cur_blend_rgba));
        rmask |= BS_CORE_RASTER_BLEND_COLOR_BIT;
    }
    if (rmask != 0u) ce->gfx.cur_raster_dirty = 1u;
    if (hg->has_static_vp && hg->vps) {
        uint32_t vc = hg->vp_count ? (uint32_t)hg->vp_count : 1u;
        if (vc > BS_CORE_MAX_VIEWPORTS) vc = BS_CORE_MAX_VIEWPORTS;
        ce->gfx.vp_valid_mask = 0u;
        for (uint32_t i = 0u; i < vc; i++) {
            float vy = 0.0f, vh = 0.0f;
            uint32_t vp_neg = 0u;
            vk_normalize_viewport_y(hg->vps[i].y, hg->vps[i].h, &vy, &vh, &vp_neg);
            ce->gfx.vps[i] = (bs_core_viewport_t){ hg->vps[i].x, vy, hg->vps[i].w, vh, hg->vps[i].znear, hg->vps[i].zfar };
            ce->gfx.vp_valid_mask |= (uint16_t)(1u << i);
            if (i == 0u) { ce->gfx.cur_vp_neg = (uint8_t)vp_neg; p_vk_gfx_pipes_note_viewport_sign(ce->d.pso, ce->gfx.cur_vp_neg); }
        }
        ce->gfx.vp_count = (uint8_t)vc;
        ce->gfx.vp_set   = 1u;
    } else if (hg->vp_count > 0u) {
        ce->gfx.vp_count = hg->vp_count;
    }
    if (hg->has_static_sc && hg->scs) {
        uint32_t sc = hg->sc_count ? (uint32_t)hg->sc_count : 1u;
        if (sc > BS_CORE_MAX_VIEWPORTS) sc = BS_CORE_MAX_VIEWPORTS;
        ce->gfx.sc_valid_mask = 0u;
        for (uint32_t i = 0u; i < sc; i++) {
            ce->gfx.scs[i] = hg->scs[i];
            ce->gfx.sc_valid_mask |= (uint16_t)(1u << i);
        }
        ce->gfx.sc_count = (uint8_t)sc;
        ce->gfx.sc_set   = 1u;
    } else if (hg->sc_count > 0u) {
        ce->gfx.sc_count = hg->sc_count;
    }
    return rmask;
}

static void ce_exec_bind_pipe(vk_cmd_exec_t *ce, const vk_cmd_bind_pipe_t *c) {
    if (c->is_compute == 2u || c->bind_point == VK_WIRE_BP_RT) {
        p_vk_rt_pipes_bind_pipe(ce->d.rt_mgr, c->pso_slot);
        return;
    }
    if (c->is_compute) {
        uint32_t ps = 0u, pg = 0u, mid = 0u;
        p_vk_gfx_pipes_ensure_cpso(ce->d.pso, c->pso_slot, &ps, &pg, &mid);
        ce->cur_vcpso_id    = c->pso_slot;
        ce->cur_comp_slot   = ps;
        ce->cur_comp_gen    = pg;
        ce->cur_comp_mod_id = mid;
        return;
    }
    vk_gpso_bind_info_t hg;
    if (!p_vk_gfx_pipes_get_bind_info(ce->d.pso, c->pso_slot, &hg)) {
        if (ce->d.pipes && BS_PSO_ID_IS_VALID(p_vk_kit_pipe_resolve_pso(ce->d.pipes, c->pso_slot, 0u))) {
            ce->gfx.cur_vgpso_id  = 0u;
            ce->gfx.cur_pso_slot  = c->pso_slot;
            ce->gfx.cur_pso_gen   = 0u;
            ce->gfx.cur_prim_type = BS_CORE_PRIM_TRIANGLE;
            vk_pass_exec_note_pipe_bound(ce->d.pass_exec);
            if (vk_pass_exec_is_in_pass(ce->d.pass_exec)) {
                bs_core_set_pso_t pso = { c->pso_slot, 0u, 0u, 0u };
                ce_set_pso(ce, &pso);
            }
        }
        return;
    }
    uint32_t prev_pso_slot = ce->gfx.cur_pso_slot;
    uint32_t prev_cull     = ce->gfx.cur_cull_mode;
    uint32_t prev_front    = ce->gfx.cur_front_face;
    uint32_t prev_ds_slot  = ce->gfx.cur_ds_slot;
    uint32_t prev_ds_gen   = ce->gfx.cur_ds_gen;
    uint32_t prev_sref     = ce->gfx.cur_stencil_ref;
    uint8_t  prev_wl       = ce->gfx.cur_wide_line;
    uint8_t  prev_vpc      = ce->gfx.vp_count;
    uint8_t  prev_scc      = ce->gfx.sc_count;

    uint32_t phys_pso = 0u, eff_pso_gen = 0u;
    p_vk_gfx_pipes_ensure_gpso(ce->d.pso, c->pso_slot, &phys_pso, &eff_pso_gen);
    ce->gfx.cur_vgpso_id = c->pso_slot;
    ce->gfx.cur_pso_slot = phys_pso;
    ce->gfx.cur_pso_gen  = eff_pso_gen;
    vk_pass_exec_note_pipe_bound(ce->d.pass_exec);

    uint64_t dyn = hg.dyn_state_mask;
    if (!(dyn & VK_WIRE_DYN_CULL_MODE))          ce->gfx.cur_cull_mode  = hg.cull_mode;
    if (!(dyn & VK_WIRE_DYN_FRONT_FACE))         ce->gfx.cur_front_face = hg.front_face;
    if (!(dyn & VK_WIRE_DYN_PRIMITIVE_TOPOLOGY)) {
        ce->gfx.cur_prim_type = hg.prim_type;
        ce->gfx.cur_vk_topo   = hg.vk_topo;
    }
    ce->gfx.cur_is_tess = hg.is_tess; ce->gfx.cur_patch_cp = hg.patch_cp; ce->gfx.cur_tess_obj_tpg = hg.tess_obj_tpg;
    ce->gfx.cur_tess_obj_z = hg.tess_obj_z; ce->gfx.cur_gs_out_topo = hg.gs_out_topo; ce->gfx.cur_is_mesh = hg.is_mesh;
    ce->gfx.cur_wide_line = hg.wide_line;
    ce->gfx.cur_stage_mask = hg.stage_mask;
    if (__builtin_expect(hg.is_mesh && hg.mesh_obj_tpg && hg.mesh_mesh_tpg, 0)) {
        bs_mem_copy(NULL, ce->gfx.cur_mesh_obj_tpg,  sizeof(ce->gfx.cur_mesh_obj_tpg), hg.mesh_obj_tpg,  sizeof(ce->gfx.cur_mesh_obj_tpg));
        bs_mem_copy(NULL, ce->gfx.cur_mesh_mesh_tpg, sizeof(ce->gfx.cur_mesh_mesh_tpg), hg.mesh_mesh_tpg, sizeof(ce->gfx.cur_mesh_mesh_tpg));
    }

    uint32_t ds_gen = 1u;
    uint32_t ds_slot = ce_bind_pipe_apply_ds(ce, c->pso_slot, &hg, &ds_gen);
    if (__builtin_expect(vk_diag_capture_is_active(ce->d.diag), 0)) {
        vk_gpso_info_t full_hg;
        if (p_vk_gfx_pipes_get_gpso_info(ce->d.pso, c->pso_slot, &full_hg)) {
            vk_diag_pipe_info_t pi = {
                c->pso_slot, phys_pso, &full_hg,
                ce->gfx.cur_depth_test, ce->gfx.cur_depth_write, ce->gfx.cur_depth_op,
                ce->gfx.cur_cull_mode, ce->gfx.cur_front_face,
                ce->gfx.cur_stencil_en, ce->gfx.cur_stencil_en_dyn, ce->gfx.cur_stencil_ref,
                ds_slot, ds_gen
            };
            vk_diag_capture_on_bind_pipe(ce->d.diag, &pi);
        }
    }
    uint32_t rmask = ce_bind_pipe_apply_raster_vp(ce, &hg) | ((prev_wl != ce->gfx.cur_wide_line) ? BS_CORE_RASTER_FILL_MODE_BIT : 0u);
    if (vk_pass_exec_is_in_pass(ce->d.pass_exec)) {
        bs_core_set_pso_t pso;
        vk_pass_exec_resolve_compat_pso(ce->d.pass_exec, phys_pso, eff_pso_gen, ce->gfx.cur_vp_neg, &pso);
        ce_set_pso(ce, &pso);
        if (prev_pso_slot == 0u || ds_slot != prev_ds_slot || ds_gen != prev_ds_gen ||
            ce->gfx.cur_stencil_ref != prev_sref) {
            bs_core_set_ds_t ds = { ds_slot, ds_gen, ce->gfx.cur_stencil_ref, 0u };
            ce_set_ds(ce, &ds);
        }
        p_vk_gfx_pipes_emit_gfx_spec_ubo(ce->d.pso, ce->gfx.cur_vgpso_id, phys_pso);
        if (prev_cull != ce->gfx.cur_cull_mode || prev_front != ce->gfx.cur_front_face ||
            prev_wl != ce->gfx.cur_wide_line || hg.has_static_vp || hg.has_static_sc ||
            prev_vpc != ce->gfx.vp_count || prev_scc != ce->gfx.sc_count) {
            vk_pass_exec_emit_vp_sc(ce->d.pass_exec, &ce->gfx);
        }
        if (rmask != 0u) vk_pass_exec_emit_raster_state(ce->d.pass_exec, &ce->gfx, rmask);
    }
}

static void ce_exec_set_raster_state(vk_cmd_exec_t *ce, const vk_cmd_set_raster_state_t *c) {
    uint32_t rmask = 0u;
    if (c->mask & BS_CORE_RASTER_DEPTH_BIAS_BIT) {
        ce->gfx.cur_depth_bias  = c->depth_bias;
        ce->gfx.cur_slope_scale = c->slope_scale;
        ce->gfx.cur_bias_clamp  = c->bias_clamp;
        rmask |= BS_CORE_RASTER_DEPTH_BIAS_BIT;
    }
    if (c->mask & (1u << 4)) {
        ce->gfx.cur_depth_bias_en = c->depth_bias_enable ? 1u : 0u;
        rmask |= BS_CORE_RASTER_DEPTH_BIAS_BIT;
    }
    if (c->mask & BS_CORE_RASTER_DEPTH_CLIP_BIT) {
        ce->gfx.cur_depth_clip_clamp = c->depth_clip_clamp ? 1u : 0u;
        rmask |= BS_CORE_RASTER_DEPTH_CLIP_BIT;
    }
    if (c->mask & BS_CORE_RASTER_BLEND_COLOR_BIT) {
        bs_mem_copy(NULL, ce->gfx.cur_blend_rgba, sizeof(ce->gfx.cur_blend_rgba),
                    c->blend_rgba, sizeof(ce->gfx.cur_blend_rgba));
        rmask |= BS_CORE_RASTER_BLEND_COLOR_BIT;
    }
    if (c->mask & BS_CORE_RASTER_FILL_MODE_BIT) {
        ce->gfx.cur_fill_mode_lines = c->fill_mode_lines ? 1u : 0u;
        rmask |= BS_CORE_RASTER_FILL_MODE_BIT;
    }
    if (rmask != 0u) {
        ce->gfx.cur_raster_dirty = 1u;
        if (vk_pass_exec_is_in_pass(ce->d.pass_exec)) {
            vk_pass_exec_emit_raster_state(ce->d.pass_exec, &ce->gfx, rmask);
        }
    }
}

static void ce_apply_dyn_stencil_cmds(vk_cmd_exec_t *ce, const vk_cmd_set_dyn_state_t *c) {
    if (c->mask & VK_DYN_STENCIL_REF_BIT) {
        uint32_t fm = (c->stencil_ref >> 24) & 3u;
        uint32_t rf = ce->gfx.cur_stencil_ref & 0xFFu;
        uint32_t rb = (ce->gfx.cur_stencil_ref & 0x10000u) ? ((ce->gfx.cur_stencil_ref >> 8) & 0xFFu) : rf;
        uint32_t nv = c->stencil_ref & 0xFFu;
        if (fm == 1u)      rf = nv;
        else if (fm == 2u) rb = nv;
        else { rf = nv; rb = nv; }
        ce->gfx.cur_stencil_ref = 0x10000u | rf | (rb << 8);
    }
    if (c->mask & VK_DYN_STENCIL_CMP_MASK_BIT) {
        uint32_t fm = (c->stencil_ref >> 24) & 3u, nv = c->stencil_ref & 0xFFu;
        if (fm == 1u)      ce->gfx.cur_stencil_cmp_f = nv;
        else if (fm == 2u) ce->gfx.cur_stencil_cmp_b = nv;
        else { ce->gfx.cur_stencil_cmp_f = nv; ce->gfx.cur_stencil_cmp_b = nv; }
        ce->gfx.cur_stencil_dyn_mask |= 1u;
        ce_apply_dyn_stencil_masks(ce);
    }
    if (c->mask & VK_DYN_STENCIL_WR_MASK_BIT) {
        uint32_t fm = (c->stencil_ref >> 24) & 3u, nv = c->stencil_ref & 0xFFu;
        if (fm == 1u)      ce->gfx.cur_stencil_wr_f = nv;
        else if (fm == 2u) ce->gfx.cur_stencil_wr_b = nv;
        else { ce->gfx.cur_stencil_wr_f = nv; ce->gfx.cur_stencil_wr_b = nv; }
        ce->gfx.cur_stencil_dyn_mask |= 2u;
        ce_apply_dyn_stencil_masks(ce);
    }
    if (c->mask & VK_DYN_STENCIL_ENABLE_BIT) {
        ce->gfx.cur_stencil_en_dyn = 1u;
        ce->gfx.cur_stencil_en     = c->stencil_enable ? 1u : 0u;
        ce_apply_dyn_stencil_masks(ce);
    }
    if (c->mask & VK_DYN_STENCIL_OP_BIT) {
        uint32_t fm   = c->stencil_op_pack & 3u;
        uint32_t fail = (c->stencil_op_pack >> 2) & 7u;
        uint32_t pass = (c->stencil_op_pack >> 5) & 7u;
        uint32_t df   = (c->stencil_op_pack >> 8) & 7u;
        uint32_t cmp  = (c->stencil_op_pack >> 11) & 7u;
        if (fm == 1u || fm == 3u) {
            ce->gfx.cur_stencil_op_dyn_f        = 1u;
            ce->gfx.cur_stencil_f.fail_op       = fail;
            ce->gfx.cur_stencil_f.pass_op       = pass;
            ce->gfx.cur_stencil_f.depth_fail_op = df;
            ce->gfx.cur_stencil_f.compare_func  = cmp;
        }
        if (fm == 2u || fm == 3u) {
            ce->gfx.cur_stencil_op_dyn_b        = 1u;
            ce->gfx.cur_stencil_b.fail_op       = fail;
            ce->gfx.cur_stencil_b.pass_op       = pass;
            ce->gfx.cur_stencil_b.depth_fail_op = df;
            ce->gfx.cur_stencil_b.compare_func  = cmp;
        }
        ce_apply_dyn_stencil_masks(ce);
    }
}

static void ce_apply_dyn_depth_bounds_line(vk_cmd_exec_t *ce, const vk_cmd_set_dyn_state_t *c) {
    if (c->mask & VK_DYN_LINE_WIDTH_BIT) {
        ce->gfx.cur_line_width = c->line_width;
    }
    if (c->mask & VK_DYN_LINE_STIPPLE_BIT) {
        ce->gfx.cur_line_stipple_factor  = c->line_stipple_factor;
        ce->gfx.cur_line_stipple_pattern = c->line_stipple_pattern;
    }
    int db_changed = 0;
    if (c->mask & VK_DYN_DEPTH_BOUNDS_BIT) {
        ce->gfx.cur_depth_bounds_min   = c->depth_bounds_min;
        ce->gfx.cur_depth_bounds_max   = c->depth_bounds_max;
        ce->gfx.cur_depth_bounds_empty = ce_depth_bounds_is_empty(c->depth_bounds_min, c->depth_bounds_max);
        db_changed = 1;
    }
    if (c->mask & VK_DYN_DEPTH_BOUNDS_EN_BIT) {
        ce->gfx.cur_depth_bounds_en    = c->depth_bounds_enable ? 1u : 0u;
        ce->gfx.cur_depth_bounds_empty = ce_depth_bounds_is_empty(ce->gfx.cur_depth_bounds_min, ce->gfx.cur_depth_bounds_max);
        db_changed = 1;
    }
    if (db_changed) {
        ce->gfx.cur_raster_dirty = 1u;
        if (vk_pass_exec_is_in_pass(ce->d.pass_exec)) {
            vk_pass_exec_emit_raster_state(ce->d.pass_exec, &ce->gfx, BS_CORE_RASTER_DEPTH_BOUNDS_BIT);
        }
    }
}

static void ce_exec_set_dyn_state(vk_cmd_exec_t *ce, const vk_cmd_set_dyn_state_t *c) {
    if (__builtin_expect((c->mask & ~kCeWiredCmdDynMask) != 0u, 0)) {
        bs_nibbler_fault(ce->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "unwired_dyn_state", __func__,
                         ce->gfx.cur_vgpso_id, 0u, BS_NIB_FMT_HEX, "cmd_unwired_dyn_mask",
                         c->mask & ~kCeWiredCmdDynMask);
    }
    if (c->mask & VK_DYN_CULL_BIT)        ce->gfx.cur_cull_mode   = vk_map_cull_to_core(c->cull_mode);
    if (c->mask & VK_DYN_FRONT_FACE_BIT)  ce->gfx.cur_front_face  = (c->front_face == 0u) ? BS_CORE_WINDING_CCW : BS_CORE_WINDING_CW;
    if (c->mask & VK_DYN_PRIM_TYPE_BIT) {
        uint32_t pt = vk_map_topology_to_core(c->prim_type);
        if (__builtin_expect(pt == 0xFFFFFFFFu, 0)) {
            bs_nibbler_fault(ce->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "unsupported_prim_topo", __func__,
                             ce->gfx.cur_vgpso_id, 0u, BS_NIB_FMT_U32, "vk_topo", c->prim_type);
        } else {
            ce->gfx.cur_prim_type = pt;
            ce->gfx.cur_vk_topo   = (uint8_t)(c->prim_type & 0xFFu);
        }
    }
    if (c->mask & VK_DYN_DEPTH_TEST_BIT)  ce->gfx.cur_depth_test  = c->depth_test ? 1u : 0u;
    if (c->mask & VK_DYN_DEPTH_WRITE_BIT) ce->gfx.cur_depth_write = c->depth_write ? 1u : 0u;
    if (c->mask & VK_DYN_DEPTH_OP_BIT)    ce->gfx.cur_depth_op    = c->depth_op & 7u;
    ce_apply_dyn_stencil_cmds(ce, c);
    ce_apply_dyn_depth_bounds_line(ce, c);
    if (c->mask & VK_DYN_RASTER_DISCARD_BIT) ce->gfx.cur_raster_discard = c->raster_discard ? 1u : 0u;
    if (c->mask & VK_DYN_PRIM_RESTART_BIT)   ce->gfx.cur_prim_restart   = c->prim_restart_enable ? 1u : 0u;
    if (c->mask & VK_DYN_RT_STACK_SIZE_BIT)  p_vk_rt_pipes_set_stack_size(ce->d.rt_mgr, c->rt_stack_size);
    if (c->mask & VK_DYN_VB_STRIDE_BIT) {
        const uint32_t vb_mask_all = (1u << P_VK_BIND_MAX_PULL_BINDS) - 1u;
        if (__builtin_expect((c->vb_stride_mask & ~vb_mask_all) != 0u, 0)) {
            bs_nibbler_fault(ce->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "vb_stride_cap", __func__,
                             ce->gfx.cur_vgpso_id, 0u, BS_NIB_FMT_HEX, "dropped_vb_mask",
                             c->vb_stride_mask & ~vb_mask_all);
        }
        for (uint32_t b = 0u; b < P_VK_BIND_MAX_PULL_BINDS; b++) {
            if (c->vb_stride_mask & (1u << b)) {
                ce->gfx.cur_vb_strides[b] = c->vb_strides[b];
                ce->gfx.cur_vb_stride_set_mask |= (1u << b);
            }
        }
        ce->gfx.vb_strides_dirty = 1u;
    }
    if (c->mask & (VK_DYN_DEPTH_TEST_BIT | VK_DYN_DEPTH_WRITE_BIT | VK_DYN_DEPTH_OP_BIT)) {
        if (p_vk_gfx_pipes_is_static_stencil_slot(ce->gfx.cur_ds_base_slot) ||
            (ce->gfx.cur_stencil_en_dyn && ce->gfx.cur_stencil_en)) {
            ce_apply_dyn_stencil_masks(ce);
        } else {
            ce->gfx.cur_ds_slot = ce->gfx.cur_depth_test
                ? (VK_INT_DS_BASE + (ce->gfx.cur_depth_op & 7u) * 2u + (ce->gfx.cur_depth_write ? 1u : 0u))
                : VK_INT_DS_OFF;
            ce->gfx.cur_ds_gen = 1u;
        }
    }
    if (c->mask & (VK_DYN_DEPTH_TEST_BIT | VK_DYN_DEPTH_WRITE_BIT | VK_DYN_DEPTH_OP_BIT |
                   VK_DYN_STENCIL_REF_BIT | VK_DYN_STENCIL_CMP_MASK_BIT | VK_DYN_STENCIL_WR_MASK_BIT |
                   VK_DYN_STENCIL_ENABLE_BIT | VK_DYN_STENCIL_OP_BIT)) {
        if (vk_pass_exec_is_in_pass(ce->d.pass_exec)) {
            bs_core_set_ds_t ds = {
                ce->gfx.cur_ds_slot ? ce->gfx.cur_ds_slot : VK_INT_DS_OFF,
                ce->gfx.cur_ds_gen ? ce->gfx.cur_ds_gen : 1u,
                ce->gfx.cur_stencil_ref, 0u
            };
            ce_set_ds(ce, &ds);
        }
    }
    if (vk_pass_exec_is_in_pass(ce->d.pass_exec) &&
        (c->mask & (VK_DYN_CULL_BIT | VK_DYN_FRONT_FACE_BIT | VK_DYN_PRIM_TYPE_BIT))) {
        vk_pass_exec_emit_vp_sc(ce->d.pass_exec, &ce->gfx);
    }
}

static void ce_exec_set_viewport(vk_cmd_exec_t *ce, const vk_cmd_viewport_t *c, uint32_t pkt_size) {
    uint8_t vp_neg_chg = 0u;
    vk_pass_exec_set_viewports(ce->d.pass_exec, &ce->gfx, c, pkt_size, &vp_neg_chg);
    p_vk_gfx_pipes_note_viewport_sign(ce->d.pso, ce->gfx.cur_vp_neg);
    if (ce->gfx.cur_vgpso_id != 0u && vp_neg_chg) {
        p_vk_gfx_pipes_ensure_gpso(ce->d.pso, ce->gfx.cur_vgpso_id, &ce->gfx.cur_pso_slot, &ce->gfx.cur_pso_gen);
        if (vk_pass_exec_is_in_pass(ce->d.pass_exec) && !vk_pass_exec_is_pso_pending(ce->d.pass_exec)) {
            bs_core_set_pso_t pso;
            vk_pass_exec_resolve_compat_pso(ce->d.pass_exec, ce->gfx.cur_pso_slot, ce->gfx.cur_pso_gen, ce->gfx.cur_vp_neg, &pso);
            ce_set_pso(ce, &pso);
        }
    }
}

static void ce_exec_bind_vb(vk_cmd_exec_t *ce, const vk_cmd_bind_vb_t *c) {
    uint32_t bidx = c->binding;
    if (bidx >= P_VK_BIND_MAX_PULL_BINDS) return;
    int in_pass = vk_pass_exec_is_in_pass(ce->d.pass_exec);
    if (in_pass && ce->gfx.cur_vb_valid[bidx] &&
        ce->vb_bound_epoch[bidx] != 0ull && ce->vb_bound_epoch[bidx] == ce->vb_emit_epoch &&
        ce->gfx.cur_vb_slot[bidx] == c->slot && ce->gfx.cur_vb_gen[bidx] == c->gen &&
        ce->vb_rel_off[bidx] == c->byte_offset && ce->vb_req_size[bidx] == c->byte_size) {
        return;
    }
    uint32_t msl_b = p_vk_kit_spirv_vtx_buf_idx(bidx);
    uint32_t boff = 0u;
    bs_buf_id bbuf = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->slot, c->gen, &boff);
    ce->gfx.cur_vb_valid[bidx] = 1u;
    ce->gfx.cur_vb_buf[bidx]   = bbuf;
    ce->gfx.cur_vb_slot[bidx]  = c->slot;
    ce->gfx.cur_vb_gen[bidx]   = c->gen;
    ce->gfx.cur_vb_off[bidx]   = c->byte_offset + boff;
    ce->vb_rel_off[bidx]       = c->byte_offset;
    ce->vb_req_size[bidx]      = c->byte_size;
    ce->vb_bound_epoch[bidx]   = in_pass ? ce->vb_emit_epoch : 0ull;
    uint32_t vb_sz = 0u;
    vk_mem_vbuf_info_t vbi;
    if (c->slot != 0u && p_vk_kit_buffer_vbuf_get_info(ce->d.mm, c->slot, &vbi) && vbi.valid) {
        uint64_t rem = ((uint64_t)vbi.byte_size > (uint64_t)c->byte_offset)
                       ? ((uint64_t)vbi.byte_size - (uint64_t)c->byte_offset) : 0ull;
        if (c->byte_size == (UINT64_MAX - 1ull)) rem = 0ull;
        else if (c->byte_size > 0ull && c->byte_size != UINT64_MAX && c->byte_size < rem) rem = c->byte_size;
        vb_sz = (rem > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)rem;
    } else if (c->slot != 0u) {
        vb_sz = (c->byte_size > 0ull && c->byte_size < (UINT64_MAX - 1ull))
                ? ((c->byte_size > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)c->byte_size) : 0xFFFFFFFFu;
    }
    if (ce->gfx.cur_vb_sizes[bidx] != vb_sz) {
        ce->gfx.cur_vb_sizes[bidx] = vb_sz;
        ce->gfx.vb_strides_dirty   = 1u;
    }
    if (bidx == 0u) {
        ce->gfx.cur_vb0_vbuf = c->slot;
        ce->gfx.cur_vb0_voff = c->byte_offset;
    }
    ce_set_buf_arg(ce, msl_b, bbuf, c->byte_offset + boff, c->slot, c->gen);
}

static void ce_exec_bind_ib(vk_cmd_exec_t *ce, const vk_cmd_bind_ib_t *c) {
    if (ce->ib_cache_epoch != 0ull && ce->ib_cache_epoch == ce->cmd_epoch &&
        ce->gfx.ib_slot == c->slot && ce->gfx.ib_gen == c->gen &&
        ce->gfx.ib_rel_off == c->byte_offset && ce->gfx.ib_byte_size == c->byte_size &&
        BS_BUF_ID_IS_VALID(ce->gfx.ib_buf)) {
        ce->gfx.ib_is_u32 = (c->index_type == 1u) ? 1u : 0u;
        ce->gfx.ib_is_u8  = (c->index_type == 1000265000u) ? 1u : 0u;
        return;
    }
    uint32_t boff = 0u;
    ce->gfx.ib_buf         = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->slot, c->gen, &boff);
    ce->gfx.ib_slot        = c->slot;
    ce->gfx.ib_gen         = c->gen;
    ce->gfx.ib_byte_offset = c->byte_offset + boff;
    ce->gfx.ib_is_u32      = (c->index_type == 1u) ? 1u : 0u;
    ce->gfx.ib_vbuf        = c->slot;
    ce->gfx.ib_rel_off     = c->byte_offset;
    ce->gfx.ib_byte_size   = c->byte_size;
    ce->gfx.ib_avail_bytes = p_vk_kit_buffer_avail_bytes(ce->d.mm, c->slot, c->byte_offset, c->byte_size);
    ce->gfx.ib_is_u8       = (c->index_type == 1000265000u) ? 1u : 0u;
    ce->ib_cache_epoch     = ce->cmd_epoch;
}

static void ce_exec_bind_ds_host(vk_cmd_exec_t *ce, const vk_cmd_bind_ds_host_t *dh, uint32_t cmd_size) {
    uint32_t bp = (dh->flags >> 8) & 0xFu;
    uint32_t sid_tmp = 0u, sc = 0u;
    const uint32_t *sids = NULL;
    p_vk_descriptors_unpack_bind_ds(dh, cmd_size, &sid_tmp, &sids, &sc, NULL, NULL);
    if (bp < 2u) {
        uint32_t *dst_arr = (bp == 1u) ? ce->gfx.cur_bound_comp_ds : ce->gfx.cur_bound_ds;
        for (uint32_t si = 0u; si < sc; si++) {
            uint32_t sidx = (uint32_t)dh->set_idx + si;
            if (sidx < 8u) {
                dst_arr[sidx] = p_vk_descriptors_ds_is_bindless(ce->d.desc, sids[si]) ? 0xFFFFFFFFu : sids[si];
            }
        }
    }
    p_vk_descriptors_bind(ce->d.desc, dh, cmd_size);
}

static void ce_exec_push_desc_host(vk_cmd_exec_t *ce, const vk_cmd_push_desc_host_t *pc, uint32_t cmd_size) {
    if (pc->set_idx < 8u && pc->bind_point < 2u) {
        if (pc->bind_point == 1u) ce->gfx.cur_bound_comp_ds[pc->set_idx] = 0xFFFFFFFFu;
        else                      ce->gfx.cur_bound_ds[pc->set_idx]      = 0xFFFFFFFFu;
    }
    p_vk_descriptors_push_desc(ce->d.desc, pc, cmd_size);
}

static void ce_exec_bind_arg(vk_cmd_exec_t *ce, const vk_cmd_bind_arg_t *c) {
    uint32_t bidx = 0u;
    if (p_vk_shader_sched_use_spvc(ce->d.comp)) {
        if (c->set_idx == 0xFFFFFFFFu) {
            bidx = c->binding;
        } else {
            if (__builtin_expect(c->set_idx >= 6u, 0)) {
                bs_nibbler_fault(ce->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "desc_set_alias", __func__,
                                 c->slot, c->gen, BS_NIB_FMT_U32, "set_idx", c->set_idx);
                return;
            }
            uint32_t set = c->set_idx;
            uint32_t bnd = c->binding;
            if (c->arg_kind == BS_CORE_ARG_BUFFER ||
                c->arg_kind == BS_CORE_ARG_VIS_FUNC_TABLE ||
                c->arg_kind == BS_CORE_ARG_ACCEL_STRUCT ||
                c->arg_kind == BS_CORE_ARG_ISECT_FUNC_TABLE ||
                c->arg_kind == BS_CORE_ARG_TENSOR)         bidx = p_vk_kit_spirv_buf_idx(set, bnd);
            else if (c->arg_kind == BS_CORE_ARG_TEXTURE)   bidx = p_vk_kit_spirv_tex_idx(set, bnd);
            else                                           bidx = p_vk_kit_spirv_smp_idx(set, bnd);
        }
    } else {
        bidx = (c->arg_kind == BS_CORE_ARG_BUFFER) ? 2u : 0u;
    }
    uint32_t slot = c->slot, gen = c->gen, buf_boff = 0u;
    if (c->arg_kind == BS_CORE_ARG_SAMPLER) {
        struct bs_core_cmd_enc *enc = ce_enc(ce);
        if (enc && ce->d.frame && ce->d.frame->enc_set_arg) {
            bs_smp_id sid = p_vk_images_smp_resolve(ce->d.tex, slot, gen);
            bs_core_cmd_arg_ids_t a = {
                BS_CORE_ARG_SAMPLER, bidx, 0u, slot ? slot : VK_INT_SMP_DEFAULT, gen ? gen : 1u, 0u, sid.raw
            };
            ce->d.frame->enc_set_arg(enc, &a);
        }
        return;
    } else if (c->arg_kind == BS_CORE_ARG_ACCEL_STRUCT) {
        struct bs_core_cmd_enc *enc = ce_enc(ce);
        if (enc && ce->d.frame && ce->d.frame->enc_set_arg) {
            bs_as_id aid = (slot != 0u && ce->d.rt_mgr) ? p_vk_rt_pipes_resolve_as(ce->d.rt_mgr, slot, gen) : (bs_as_id){ 0ull };
            bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_ACCEL_STRUCT, bidx, 0u, slot, gen ? gen : 1u, 0u, aid.raw };
            ce->d.frame->enc_set_arg(enc, &a);
        }
        return;
    } else if (c->arg_kind == BS_CORE_ARG_TEXTURE) {
        if (slot != 0u) (void)p_vk_images_demote_memoryless(ce->d.tex, slot);
        vk_pass_hazards_on_compute_bind_tex(ce->d.hazards, slot);
        if (c->byte_offset & 1u) p_vk_images_promote_usage(ce->d.tex, slot, 4u);
        ce_resolve_tex(ce, slot, gen, &slot, &gen);
        struct bs_core_cmd_enc *enc = ce_enc(ce);
        if (enc && ce->d.frame && ce->d.frame->enc_set_arg) {
            bs_tex_id tid = p_vk_images_resolve_id(ce->d.tex, slot, gen);
            bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_TEXTURE, bidx, 0u, slot, gen, 0u, tid.raw };
            ce->d.frame->enc_set_arg(enc, &a);
        }
        return;
    } else if (c->arg_kind == BS_CORE_ARG_BUFFER) {
        bs_buf_id bid = (slot != 0u) ? p_vk_kit_buffer_resolve_buf(ce->d.mm, slot, gen, &buf_boff) : (bs_buf_id){ 0ull };
        uint32_t eff_off = (slot != 0u) ? (c->byte_offset + buf_boff) : 0u;
        if (bidx >= 32u && bidx < 160u) {
            p_vk_descriptors_set_ovf_entry(ce->d.desc, bidx, bid, eff_off);
            return;
        }
        if (bidx == 28u) p_vk_descriptors_invalidate_ovf_bound(ce->d.desc);
        ce_set_buf_arg(ce, bidx, bid, eff_off, slot, gen);
        return;
    } else if (c->arg_kind == BS_CORE_ARG_TENSOR) {
        struct bs_core_cmd_enc *enc = ce_enc(ce);
        if (enc && ce->d.frame && ce->d.frame->enc_set_arg) {
            bs_tensor_id tid = (slot != 0u && ce->d.resolve_tensor)
                                   ? ce->d.resolve_tensor(ce->d.cb_ctx, slot, gen) : (bs_tensor_id){ 0ull };
            bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_TENSOR, bidx, 0u, slot, gen ? gen : 1u, 0u, tid.raw };
            ce->d.frame->enc_set_arg(enc, &a);
        }
        return;
    }
    if (c->arg_kind == BS_CORE_ARG_VIS_FUNC_TABLE || c->arg_kind == BS_CORE_ARG_ISECT_FUNC_TABLE) {
        struct bs_core_cmd_enc *enc = ce_enc(ce);
        if (enc && ce->d.pipes && ce->d.frame && ce->d.frame->enc_set_arg) {
            uint64_t hraw = (c->arg_kind == BS_CORE_ARG_VIS_FUNC_TABLE)
                                ? p_vk_kit_pipe_resolve_vft(ce->d.pipes, slot, gen).raw
                                : p_vk_kit_pipe_resolve_ift(ce->d.pipes, slot, gen).raw;
            bs_core_cmd_arg_ids_t a = { c->arg_kind, bidx, 0u, slot, gen ? gen : 1u, 0u, hraw };
            ce->d.frame->enc_set_arg(enc, &a);
        }
    }
}

static void ce_exec_push_const(vk_cmd_exec_t *ce, const vk_cmd_push_const_t *c, uint32_t cmd_size) {
    (void)p_vk_shader_sched_apply_push_const(ce->d.comp, ce->d.frame, ce_enc(ce),
                                       c, cmd_size, ce->gfx.push_buf, &ce->gfx.push_len);
}

/* ============================================================================
 * Queries, Ray Tracing, MetalFX, ML, Compute & Barriers
 * ============================================================================ */

static void ce_exec_query_op(vk_cmd_exec_t *ce, const vk_cmd_query_op_t *c) {
    uint64_t fn = ce_frame_n(ce);
    uint32_t q_idx = c->first + (ce->gfx.cur_view_active ? ce->gfx.cur_view_iter : 0u);
    if (c->op == VK_QOP_RESET) {
        vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_ALL);
        if (p_vk_kit_sync_query_cmd_reset(ce->d.sync, ce_enc(ce), c->qp_id, c->first, c->count, fn))
            vk_pass_hazards_mark_global_dirty(ce->d.hazards);
    } else if (c->op == VK_QOP_BEGIN) {
        if (vk_pass_exec_is_logical_in_pass(ce->d.pass_exec)) {
            p_vk_kit_sync_occ_prepare_query(ce->d.sync, c->qp_id, q_idx);
            if (vk_pass_exec_needs_prepare_draw(ce->d.pass_exec)) vk_pass_exec_prepare_draw(ce->d.pass_exec, &ce->gfx);
        }
        p_vk_kit_sync_query_begin_indexed(ce->d.sync, vk_pass_exec_is_in_pass(ce->d.pass_exec) ? ce_enc(ce) : NULL, c->qp_id, q_idx, c->stream_index, fn);
    } else if (c->op == VK_QOP_END) {
        p_vk_kit_sync_query_end_indexed(ce->d.sync, vk_pass_exec_is_in_pass(ce->d.pass_exec) ? ce_enc(ce) : NULL, c->qp_id, q_idx, c->stream_index, fn);
    } else if (c->op == VK_QOP_WRITE_TIMESTAMP) {
        p_vk_kit_sync_query_write_timestamp(ce->d.sync, c->qp_id, q_idx);
    } else if (c->op == VK_QOP_COPY_RESULTS) {
        vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_ALL);
        uint32_t d_boff = 0u;
        bs_buf_id dbid = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->dst_buf_slot, c->dst_buf_gen, &d_boff);
        if (p_vk_kit_sync_query_cmd_copy_hw(ce->d.sync, ce_enc(ce), c, dbid, (uint32_t)c->dst_offset + d_boff)) {
            p_vk_descriptors_invalidate_active_bp(ce->d.desc); ce->comp_dirty = 1u;
            vk_pass_hazards_mark_global_dirty(ce->d.hazards);
        } else {
            uint8_t *uma = (c->copy_bytes > 0u) ? (uint8_t *)ce_uma_ptr(ce, &c->scratch_ref) : NULL;
            if (uma && c->copy_bytes > 0u) {
                if (p_vk_kit_sync_query_pack_copy(ce->d.sync, c->qp_id, c->first, c->count, c->flags, c->stride, fn, uma, c->copy_bytes)) {
                    p_vk_descriptors_invalidate_active_bp(ce->d.desc); ce->comp_dirty = 1u;
                }
                if (ce->d.frame->emit_upload_buf(ce->d.rg, ce_enc(ce), dbid, (uint32_t)c->dst_offset + d_boff, uma, c->copy_bytes) == BS_ANVIL_OK)
                    vk_pass_hazards_mark_global_dirty(ce->d.hazards);
            }
        }
    }
}

static void ce_exec_rt_op(vk_cmd_exec_t *ce, const vk_cmd_rt_op_t *c) {
    p_vk_rt_pipes_exec_as_op(ce->d.rt_mgr, c);
    p_vk_descriptors_invalidate_active_bp(ce->d.desc);
}

static bs_tex_id ce_resolve_fx_tex(const vk_cmd_exec_t *ce, uint32_t *slot, uint32_t *gen) {
    if (*slot == 0u) return (bs_tex_id){ 0ull };
    (void)p_vk_images_demote_memoryless(ce->d.tex, *slot);
    ce_resolve_tex(ce, *slot, *gen ? *gen : 1u, slot, gen);
    return p_vk_images_resolve_id(ce->d.tex, *slot, *gen ? *gen : 1u);
}

static void ce_exec_fx_encode(vk_cmd_exec_t *ce, const vk_cmd_fx_encode_t *c) {
    if (!ce->d.rg) return;
    vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_ALL);
    bs_core_fx_encode_t ep = c->params;
    bs_fx_id fx_id = { 0ull };
    if ((ep.fx_slot & BS_POLISH_FX_ID_TAG) != 0u) {
        fx_id.raw = ((uint64_t)ep.fx_gen << 32) | (uint64_t)(ep.fx_slot & ~BS_POLISH_FX_ID_TAG);
    } else if (ce->d.resolve_fx) {
        fx_id = ce->d.resolve_fx(ce->d.cb_ctx, ep.fx_slot, ep.fx_gen);
    }
    if (!BS_FX_ID_IS_VALID(fx_id)) return;
    if (ep.output_slot != 0u) p_vk_images_promote_usage(ce->d.tex, ep.output_slot, 4u);
    bs_anvil_polish_fx_ids_t tids;
    bs_mem_zero(NULL, &tids, sizeof(tids));
    tids.color_id           = ce_resolve_fx_tex(ce, &ep.color_slot,           &ep.color_gen);
    tids.output_id          = ce_resolve_fx_tex(ce, &ep.output_slot,          &ep.output_gen);
    tids.prev_color_id      = ce_resolve_fx_tex(ce, &ep.prev_color_slot,      &ep.prev_color_gen);
    tids.depth_id           = ce_resolve_fx_tex(ce, &ep.depth_slot,           &ep.depth_gen);
    tids.motion_id          = ce_resolve_fx_tex(ce, &ep.motion_slot,          &ep.motion_gen);
    tids.diffuse_albedo_id  = ce_resolve_fx_tex(ce, &ep.diffuse_albedo_slot,  &ep.diffuse_albedo_gen);
    tids.specular_albedo_id = ce_resolve_fx_tex(ce, &ep.specular_albedo_slot, &ep.specular_albedo_gen);
    tids.normal_id          = ce_resolve_fx_tex(ce, &ep.normal_slot,          &ep.normal_gen);
    tids.roughness_id       = ce_resolve_fx_tex(ce, &ep.roughness_slot,       &ep.roughness_gen);
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    struct bs_core_cmd_enc *cenc = enc;
    if (!cenc) return;
    ce->d.frame->emit_stage_barrier(ce->d.rg, cenc, BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT,
                                BS_CORE_STAGE_DISPATCH_BIT);
    (void)ce->d.frame->emit_polish_fx(ce->d.rg, cenc, fx_id, &tids, &ep);
    ce->d.frame->emit_stage_barrier(ce->d.rg, cenc, BS_CORE_STAGE_DISPATCH_BIT,
                                BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
}

static void ce_exec_dispatch_ml(vk_cmd_exec_t *ce, const vk_cmd_dispatch_ml_t *c) {
    if (!ce->d.pipes || !ce->d.frame || !ce->d.frame->enc_dispatch_ml) return;
    vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_ALL);
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (!enc) return;
    const bs_core_ml_dispatch_t *src = &c->dispatch;
    if (src->binding_count > 16u) return;
    bs_core_cmd_ml_dispatch_t md;
    bs_mem_zero(NULL, &md, sizeof(md));
    md.ml_pso_id = p_vk_kit_pipe_resolve_ml_pso(ce->d.pipes, src->ml_pso_slot,
                                                src->ml_pso_gen ? src->ml_pso_gen : 1u);
    md.intermediates_heap = (src->intermediates_heap_slot != 0u && ce->d.resolve_heap)
                                ? ce->d.resolve_heap(ce->d.cb_ctx, src->intermediates_heap_slot,
                                                     src->intermediates_heap_gen)
                                : (bs_heap_id){ 0ull };
    md.binding_count = src->binding_count;
    md.diag_pso_slot = src->ml_pso_slot;
    for (uint32_t i = 0u; i < src->binding_count; i++) {
        md.buf_indices[i] = src->buf_indices[i];
        md.tensor_ids[i]  = (src->tensor_slots[i] != 0u && ce->d.resolve_tensor)
                                ? ce->d.resolve_tensor(ce->d.cb_ctx, src->tensor_slots[i], src->tensor_gens[i])
                                : (bs_tensor_id){ 0ull };
    }
    (void)ce->d.frame->enc_dispatch_ml(enc, &md);
    if (ce->d.rg) {
        ce->d.frame->emit_stage_barrier(ce->d.rg, enc, BS_CORE_STAGE_ML_BIT,
                                    BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_ML_BIT);
    }
}

static int ce_prepare_compute_dispatch(vk_cmd_exec_t *ce, uint32_t *out_ps,
                                       uint32_t *out_tx, uint32_t *out_ty, uint32_t *out_tz_enc) {
    vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_ALL);
    if (p_vk_images_has_ycbcr_views(ce->d.tex)) {
        vk_transfer_exec_sync_ycbcr_views(ce->d.transfer);
        p_vk_descriptors_invalidate_active_bp(ce->d.desc);
    }
    if (p_vk_descriptors_activate_bp(ce->d.desc, VK_DESC_BP_COMP) && ce->gfx.push_len > 0u) {
        vk_cmd_exec_restore_push_const(ce);
    }
    if (p_vk_descriptors_ovf_needs_flush(ce->d.desc)) p_vk_descriptors_flush_ovf(ce->d.desc);
    p_vk_descriptors_flush_bindless(ce->d.desc);
    p_vk_descriptors_vol_sync_for_compute(ce->d.desc);
    ce->flip_draw_cnt++;
    uint32_t ps = ce->cur_comp_slot;
    if (ps == 0u || ps >= P_VK_SLOT_CPSO_CAP) return 0;
    p_vk_gfx_pipes_emit_comp_spec_ubo(ce->d.pso, ce->cur_vcpso_id, ps);
    uint32_t wg[3] = { 0u, 0u, 0u };
    if (!p_vk_gfx_pipes_get_cpso_wg(ce->d.pso, ce->cur_vcpso_id, wg)) {
        p_vk_shader_sched_get_cs_wg(ce->d.comp, ps, wg);
    }
    int no_render_bar = vk_pass_hazards_try_overlap_compute(ce->d.hazards, ce->gfx.cur_bound_comp_ds);
    *out_ps     = ps;
    *out_tx     = wg[0] ? wg[0] : 8u;
    *out_ty     = wg[1] ? wg[1] : 8u;
    *out_tz_enc = (wg[2] ? wg[2] : 1u) | (no_render_bar ? BS_CORE_DISPATCH_NO_RENDER_BARRIER : 0u);
    return 1;
}

static void ce_finish_compute_dispatch(vk_cmd_exec_t *ce) {
    p_vk_descriptors_vol_mark_written(ce->d.desc);
    if (p_vk_images_has_ycbcr_views(ce->d.tex)) p_vk_images_bump_all_ycbcr_epochs(ce->d.tex);
    ce->comp_dirty = 1u;
    vk_pass_hazards_mark_global_dirty(ce->d.hazards);
}

static void ce_emit_dispatch_base_if_needed(vk_cmd_exec_t *ce, struct bs_core_cmd_enc *enc,
                                            uint32_t bx, uint32_t by, uint32_t bz) {
    if (!enc || !ce->d.frame || !ce->d.frame->enc_set_inline_bytes) return;
    if (!p_vk_gfx_pipes_cpso_has_dispatch_base(ce->d.pso, ce->cur_vcpso_id)) return;
    const uint32_t base[4] = { bx, by, bz, 0u };
    ce->d.frame->enc_set_inline_bytes(enc, P_VK_BIND_DISPATCH_BASE_BUF_IDX, base, (uint32_t)sizeof(base));
}

static void ce_exec_dispatch(vk_cmd_exec_t *ce, const vk_cmd_dispatch_t *c) {
    if (c->gx == 0u || c->gy == 0u || c->gz == 0u) return;
    uint32_t ps = 0u, tx = 0u, ty = 0u, tz_enc = 0u;
    if (!ce_prepare_compute_dispatch(ce, &ps, &tx, &ty, &tz_enc)) return;
    bs_core_dispatch_t dp = { ps, ce->cur_comp_gen, c->gx, c->gy, c->gz, tx, ty, tz_enc };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.pipes && ce->d.frame && ce->d.frame->enc_dispatch) {
        ce_emit_dispatch_base_if_needed(ce, enc, c->base_x, c->base_y, c->base_z);
        uint32_t oob = 0u;
        bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(ce->d.pipes, &dp, &oob);
        ce->d.frame->enc_dispatch(enc, cid, oob, &dp);
    }
    p_vk_kit_sync_pstat_note_dispatch(ce->d.sync, (uint64_t)c->gx * c->gy * c->gz * tx * ty * (tz_enc & 0xFFFFu));
    ce_finish_compute_dispatch(ce);
}
static void ce_exec_dispatch_indirect(vk_cmd_exec_t *ce, const vk_cmd_dispatch_indirect_t *c) {
    uint32_t ps = 0u, tx = 0u, ty = 0u, tz_enc = 0u;
    if (!ce_prepare_compute_dispatch(ce, &ps, &tx, &ty, &tz_enc)) return;
    uint32_t boff = 0u;
    bs_buf_id ind_buf = p_vk_kit_buffer_resolve_buf(ce->d.mm, c->buf_slot, c->buf_gen, &boff);
    bs_core_dispatch_indirect_t dp = { ps, ce->cur_comp_gen, c->buf_slot, c->buf_gen, c->byte_offset + boff, tx, ty, tz_enc };
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (enc && ce->d.pipes && ce->d.frame && ce->d.frame->enc_dispatch_indirect) {
        ce_emit_dispatch_base_if_needed(ce, enc, 0u, 0u, 0u);
        bs_cpso_id cid = p_vk_kit_pipe_wait_resolve_cpso(ce->d.pipes, ps, ce->cur_comp_gen);
        ce->d.frame->enc_dispatch_indirect(enc, cid, ind_buf, 0u, &dp);
    }
    p_vk_kit_sync_pstat_note_dispatch(ce->d.sync, (uint64_t)tx * ty * (tz_enc & 0xFFFFu));
    ce_finish_compute_dispatch(ce);
}

static void ce_exec_barrier(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h) {
    struct bs_core_cmd_enc *enc = ce_enc(ce);
    if (ce->d.vol && ce->d.vol_vt) ce->d.vol_vt->sync_to_parent_all(ce->d.vol, enc);
    const vk_cmd_barrier_t *bc = (h->size >= (uint16_t)sizeof(vk_cmd_barrier_t))
                                 ? (const vk_cmd_barrier_t *)h : NULL;
    const uint64_t kVkStageCompute     = 0x00000800ull;
    const uint64_t kVkStageAllCommands = 0x00010000ull;
    uint64_t src_stg = bc ? bc->src_stage_mask : kVkStageAllCommands;
    uint64_t dst_stg = bc ? bc->dst_stage_mask : kVkStageAllCommands;
    uint32_t bflags  = bc ? bc->flags : 0u;
    uint32_t mem_cnt = bc ? (uint32_t)bc->mem_cnt : 1u;
    uint32_t img_cnt = bc ? (uint32_t)bc->img_cnt : 0u;
    int is_compute_only = (!ce->d.strict_sync && !vk_pass_exec_is_logical_in_pass(ce->d.pass_exec) &&
                           (bflags & VK_WIRE_BARRIER_WAIT_EVENT_BIT) == 0u && img_cnt == 0u &&
                           src_stg == kVkStageCompute && dst_stg == kVkStageCompute);

    uint64_t act = 0ull;
    if (ce->comp_dirty || ce->d.strict_sync) {
        ce->d.frame->emit_stage_barrier(ce->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_DISPATCH_BIT);
        ce->comp_dirty = 0u;
        act |= VK_BAR_PACK(VK_BAR_ACT_COMP_SYNC | VK_BAR_ACT_EMIT_STAGE, BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_DISPATCH_BIT);
    }
    act |= vk_pass_hazards_on_barrier(ce->d.hazards, enc, h, bc, src_stg, dst_stg, mem_cnt, img_cnt, bflags);
    if (is_compute_only) act |= VK_BAR_ACT_ELIDE_COMP;
    else act |= vk_pass_exec_on_barrier(ce->d.pass_exec, &ce->gfx, h, bc, src_stg, dst_stg, mem_cnt, img_cnt, bflags);
    if (__builtin_expect(vk_diag_capture_is_active(ce->d.diag), 0)) vk_diag_capture_on_barrier_result(ce->d.diag, act);
}

static void ce_exec_secondary(vk_cmd_exec_t *ce, const vk_cmd_exec_secondary_t *c) {
    const uint8_t *sec_data = NULL;
    uint32_t sec_size = 0u;
    if (ce->sec_exec_depth < 4u && p_vk_kit_sync_cmdbuf_get_bytes(ce->d.sync, c->cb_id, &sec_data, &sec_size)) {
        ce->sec_exec_depth++;
        vk_cmd_exec_run(ce, sec_data, sec_size);
        ce->sec_exec_depth--;
    }
}

/* ============================================================================
 * Top-Level Command-Stream Dispatcher (O(1) Direct-Indexed Function Table)
 * ============================================================================ */

typedef struct ce_stream_ctx {
    const uint8_t       *base;
    uint32_t             byte_len;
    uint32_t            *io_off;
    const vk_cmd_hdr_t **io_hdr;
} ce_stream_ctx_t;

typedef void (*ce_cmd_fn_t)(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc);

static void ce_cmd_draw(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw(ce, (const vk_cmd_draw_t *)h); }
static void ce_cmd_draw_indexed(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_indexed(ce, (const vk_cmd_draw_indexed_t *)h); }
static void ce_cmd_draw_ind(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_indirect(ce, (const vk_cmd_draw_indexed_indirect_t *)h, 0); }
static void ce_cmd_draw_idx_ind(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_indirect(ce, (const vk_cmd_draw_indexed_indirect_t *)h, 1); }
static void ce_cmd_draw_ind_cnt(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_indirect_count(ce, (const vk_cmd_draw_indirect_count_t *)h, 0); }
static void ce_cmd_draw_idx_ind_cnt(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_indirect_count(ce, (const vk_cmd_draw_indirect_count_t *)h, 1); }
static void ce_cmd_draw_mesh(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_mesh(ce, (const vk_cmd_draw_mesh_tasks_t *)h); }
static void ce_cmd_draw_mesh_ind(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_mesh_indirect(ce, (const vk_cmd_draw_indexed_indirect_t *)h); }
static void ce_cmd_draw_mesh_ind_cnt(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_mesh_indirect_count(ce, (const vk_cmd_draw_indirect_count_t *)h); }
static void ce_dispatch_cmd(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc);

static void ce_run_multiview_subpass(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h,
                                     ce_stream_ctx_t *sc, uint32_t vmask) {
    uint32_t start_off = *sc->io_off, body_start = start_off + h->size, sub_end = sc->byte_len, noff = 0u;
    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, sc->base, body_start, sc->byte_len);
    const vk_cmd_hdr_t *nh;
    while ((nh = vk_cmd_iter_next(&it, &noff)) != NULL) {
        if (nh->op == VK_CMD_NEXT_SUBPASS_HOST || nh->op == VK_CMD_END_RP_HOST || nh->op == VK_CMD_END_PASS) { sub_end = noff; break; }
    }
    vk_gfx_state_t saved_gfx;
    (void)bs_mem_copy(NULL, &saved_gfx, sizeof(saved_gfx), &ce->gfx, sizeof(ce->gfx));
    uint32_t saved_dyn[32], saved_dyn_len = p_vk_descriptors_save_dyn_offsets(ce->d.desc, saved_dyn);
    for (uint32_t rem = vmask, vi = 0u; rem != 0u; vi++) {
        uint32_t v = (uint32_t)__builtin_ctz(rem);
        rem &= rem - 1u;
        if (vi > 0u) {
            (void)bs_mem_copy(NULL, &ce->gfx, sizeof(ce->gfx), &saved_gfx, sizeof(saved_gfx));
            p_vk_descriptors_restore_dyn_offsets(ce->d.desc, saved_dyn, saved_dyn_len, 1);
            for (uint32_t si = 0u; si < 8u; si++) {
                uint32_t sid = saved_gfx.cur_bound_ds[si];
                if (sid != 0u && sid != 0xFFFFFFFFu && !p_vk_descriptors_ds_has_dyn_bufs(ce->d.desc, sid)) {
                    vk_cmd_bind_ds_host_t bds = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(bds) }, (uint16_t)si, 0u, sid, 0u, 0u };
                    p_vk_descriptors_bind(ce->d.desc, &bds, (uint32_t)sizeof(bds));
                }
            }
        }
        ce->gfx.cur_view_active = 1u; ce->gfx.cur_view_index = v; ce->gfx.cur_view_iter = vi;
        uint32_t tmp_off = start_off, roff = body_start;
        const vk_cmd_hdr_t *tmp_hdr = h, *rh;
        vk_pass_exec_begin_pass_view(ce->d.pass_exec, &ce->gfx, h, v, vmask, vi == 0u,
                                     sc->base, start_off, sub_end, &tmp_off, &tmp_hdr);
        ce_stream_ctx_t rsc = { sc->base, sub_end, &roff, &rh };
        while ((rh = vk_cmd_stream_peek_at(sc->base, roff, sub_end)) != NULL) {
            if (rh->op == VK_CMD_DRAW_INDEXED) ce_exec_draw_indexed(ce, (const vk_cmd_draw_indexed_t *)rh);
            else ce_dispatch_cmd(ce, rh, &rsc);
            roff += rh->size;
        }
        if (rem != 0u) vk_pass_exec_end_view_slice(ce->d.pass_exec);
    }
    ce->gfx.cur_view_active = 0u; ce->gfx.cur_view_index = 0u; ce->gfx.cur_view_iter = 0u;
    *sc->io_off = sub_end - h->size;
}

static void ce_cmd_begin_pass(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) {
    ce->vb_emit_epoch++;
    uint32_t vmask = ce->gfx.cur_view_active ? 0u : vk_pass_exec_peek_view_mask(ce->d.pass_exec, h);
    if (vmask != 0u) { ce_run_multiview_subpass(ce, h, sc, vmask); return; }
    vk_pass_exec_begin_pass(ce->d.pass_exec, &ce->gfx, h, sc->base, *sc->io_off, sc->byte_len, sc->io_off, sc->io_hdr);
}
static void ce_cmd_end_pass(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)h; (void)sc; ce->vb_emit_epoch++; vk_pass_exec_end_pass(ce->d.pass_exec); }
static void ce_cmd_end_rp_host(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)h; (void)sc; ce->vb_emit_epoch++; vk_pass_exec_end_rp_host(ce->d.pass_exec); }
static void ce_cmd_bind_pipe(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_bind_pipe(ce, (const vk_cmd_bind_pipe_t *)h); }
static void ce_cmd_set_raster(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_set_raster_state(ce, (const vk_cmd_set_raster_state_t *)h); }
static void ce_cmd_set_dyn(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_set_dyn_state(ce, (const vk_cmd_set_dyn_state_t *)h); }
static void ce_cmd_set_viewport(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_set_viewport(ce, (const vk_cmd_viewport_t *)h, h->size); }
static void ce_cmd_set_scissor(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_pass_exec_set_scissors(ce->d.pass_exec, &ce->gfx, (const vk_cmd_scissor_t *)h, h->size); }
static void ce_cmd_bind_vb(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_bind_vb(ce, (const vk_cmd_bind_vb_t *)h); }
static void ce_cmd_bind_ib(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_bind_ib(ce, (const vk_cmd_bind_ib_t *)h); }
static void ce_cmd_bind_ds(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_bind_ds_host(ce, (const vk_cmd_bind_ds_host_t *)h, h->size); }
static void ce_cmd_push_desc(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_push_desc_host(ce, (const vk_cmd_push_desc_host_t *)h, h->size); }
static void ce_cmd_set_rend_locs(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_pass_exec_set_rendering_locs(ce->d.pass_exec, &ce->gfx, (const vk_cmd_set_rendering_locs_t *)h); }
static void ce_cmd_bind_arg(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce->vb_emit_epoch++; ce_exec_bind_arg(ce, (const vk_cmd_bind_arg_t *)h); }
static void ce_cmd_push_const(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_push_const(ce, (const vk_cmd_push_const_t *)h, h->size); }
static void ce_cmd_copy_buf(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_transfer_exec_copy_buf(ce->d.transfer, (const vk_cmd_copy_buf_t *)h); }
static void ce_cmd_update_buf(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_transfer_exec_update_buf(ce->d.transfer, (const vk_cmd_update_buf_t *)h); }
static void ce_cmd_query_op(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_query_op(ce, (const vk_cmd_query_op_t *)h); }
static void ce_cmd_event_op(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; p_vk_kit_sync_event_cmd(ce->d.sync, ((const vk_cmd_event_op_t *)h)->ev_id, ((const vk_cmd_event_op_t *)h)->set_val ? 1 : 0); }
static void ce_cmd_set_pass_ext(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) {
    (void)sc;
    const vk_cmd_set_pass_ext_t *c = (const vk_cmd_set_pass_ext_t *)h;
    if ((c->reserved & VK_PASS_EXT_FLAG_SAMPLE_LOCS_ONLY) != 0u) {
        uint32_t cnt = (c->sample_pos_count <= 8u) ? c->sample_pos_count : 8u;
        ce->gfx.cur_sl_dyn_cnt = (uint8_t)cnt;
        if (cnt > 0u) {
            bs_mem_copy(NULL, ce->gfx.cur_sl_dyn, sizeof(ce->gfx.cur_sl_dyn),
                        c->sample_positions, (uint64_t)cnt * sizeof(bs_core_sample_pos_t));
        }
        return;
    }
    vk_pass_exec_set_pass_ext(ce->d.pass_exec, c);
}
static void ce_cmd_rt_op(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_rt_op(ce, (const vk_cmd_rt_op_t *)h); }
static void ce_cmd_trace_rays(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; if (p_vk_images_has_ycbcr_views(ce->d.tex)) vk_transfer_exec_sync_ycbcr_views(ce->d.transfer); p_vk_rt_pipes_trace_rays(ce->d.rt_mgr, (const vk_cmd_trace_rays_t *)h, ce->gfx.push_buf); if (p_vk_images_has_ycbcr_views(ce->d.tex)) p_vk_images_bump_all_ycbcr_epochs(ce->d.tex); p_vk_descriptors_invalidate_active_bp(ce->d.desc); }
static void ce_cmd_trace_rays_ind(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; if (p_vk_images_has_ycbcr_views(ce->d.tex)) vk_transfer_exec_sync_ycbcr_views(ce->d.transfer); p_vk_rt_pipes_trace_rays_indirect(ce->d.rt_mgr, (const vk_cmd_trace_rays_ind_t *)h, ce->gfx.push_buf); if (p_vk_images_has_ycbcr_views(ce->d.tex)) p_vk_images_bump_all_ycbcr_epochs(ce->d.tex); p_vk_descriptors_invalidate_active_bp(ce->d.desc); }
static void ce_cmd_fx_encode(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_fx_encode(ce, (const vk_cmd_fx_encode_t *)h); }
static void ce_cmd_dispatch_ml(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_dispatch_ml(ce, (const vk_cmd_dispatch_ml_t *)h); }
static void ce_cmd_exec_secondary(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce->vb_emit_epoch++; ce_exec_secondary(ce, (const vk_cmd_exec_secondary_t *)h); }
static void ce_cmd_copy_buf_to_img(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_transfer_exec_copy_buf_to_img(ce->d.transfer, (const vk_cmd_copy_buf_to_img_t *)h); }
static void ce_cmd_copy_img(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { vk_transfer_exec_copy_img(ce->d.transfer, (const vk_cmd_copy_img_t *)h, sc->base, *sc->io_off + h->size, sc->byte_len, ce->gfx.cur_bound_ds, ce->gfx.cur_bound_comp_ds); }
static void ce_cmd_fill_buf(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_transfer_exec_fill_buf(ce->d.transfer, (const vk_cmd_fill_buf_t *)h); p_vk_descriptors_invalidate_active_bp(ce->d.desc); }
static void ce_cmd_clear_img(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_transfer_exec_clear_img(ce->d.transfer, (const vk_cmd_clear_img_t *)h); p_vk_descriptors_invalidate_active_bp(ce->d.desc); }
static void ce_cmd_resolve_img(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { vk_transfer_exec_resolve_img(ce->d.transfer, (const vk_cmd_resolve_img_t *)h, sc->base, *sc->io_off + h->size, sc->byte_len, ce->gfx.cur_bound_ds, ce->gfx.cur_bound_comp_ds); p_vk_descriptors_invalidate_active_bp(ce->d.desc); }
static void ce_cmd_copy_img_to_buf(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; vk_transfer_exec_copy_img_to_buf(ce->d.transfer, (const vk_cmd_copy_img_to_buf_t *)h); }
static void ce_cmd_blit_img(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { vk_transfer_exec_blit_img(ce->d.transfer, (const vk_cmd_blit_img_t *)h, sc->base, *sc->io_off + h->size, sc->byte_len, ce->gfx.cur_bound_ds, ce->gfx.cur_bound_comp_ds); p_vk_descriptors_invalidate_active_bp(ce->d.desc); }
static void ce_cmd_clear_att(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce->vb_emit_epoch++; vk_pass_exec_clear_att(ce->d.pass_exec, &ce->gfx, (const vk_cmd_clear_att_t *)h); }
static void ce_cmd_dispatch_ind(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce->vb_emit_epoch++; ce_exec_dispatch_indirect(ce, (const vk_cmd_dispatch_indirect_t *)h); }
static void ce_cmd_dispatch(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce->vb_emit_epoch++; ce_exec_dispatch(ce, (const vk_cmd_dispatch_t *)h); }
static void ce_cmd_barrier(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce->vb_emit_epoch++; ce_exec_barrier(ce, h); }
static void ce_cmd_bind_xfb_bufs(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; p_vk_xfb_bind_buffers(ce->d.xfb, (const vk_cmd_bind_xfb_bufs_t *)h); }
static void ce_cmd_begin_xfb(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; p_vk_xfb_begin(ce->d.xfb, (const vk_cmd_xfb_state_t *)h); }
static void ce_cmd_end_xfb(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; p_vk_xfb_end(ce->d.xfb, (const vk_cmd_xfb_state_t *)h); }
static void ce_cmd_draw_ind_byte_cnt(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) { (void)sc; ce_exec_draw_indirect_byte_count(ce, (const vk_cmd_draw_ind_byte_cnt_t *)h); }

static const ce_cmd_fn_t kCeCmdTable[VK_CMD_DRAW_INDIRECT_BYTE_COUNT + 1u] = {
    [VK_CMD_BEGIN_PASS] = ce_cmd_begin_pass, [VK_CMD_END_PASS] = ce_cmd_end_pass,
    [VK_CMD_BIND_PIPE] = ce_cmd_bind_pipe, [VK_CMD_SET_VIEWPORT] = ce_cmd_set_viewport,
    [VK_CMD_BIND_VB] = ce_cmd_bind_vb, [VK_CMD_BIND_IB] = ce_cmd_bind_ib,
    [VK_CMD_PUSH_CONST] = ce_cmd_push_const, [VK_CMD_DRAW] = ce_cmd_draw,
    [VK_CMD_DRAW_INDEXED] = ce_cmd_draw_indexed, [VK_CMD_SET_SCISSOR] = ce_cmd_set_scissor,
    [VK_CMD_BIND_ARG] = ce_cmd_bind_arg, [VK_CMD_COPY_BUF] = ce_cmd_copy_buf,
    [VK_CMD_COPY_BUF_TO_IMG] = ce_cmd_copy_buf_to_img, [VK_CMD_DISPATCH] = ce_cmd_dispatch,
    [VK_CMD_BARRIER] = ce_cmd_barrier, [VK_CMD_DRAW_INDEXED_INDIRECT] = ce_cmd_draw_idx_ind,
    [VK_CMD_COPY_IMG] = ce_cmd_copy_img, [VK_CMD_SET_DYN_STATE] = ce_cmd_set_dyn,
    [VK_CMD_SET_RASTER_STATE] = ce_cmd_set_raster, [VK_CMD_COPY_IMG_TO_BUF] = ce_cmd_copy_img_to_buf,
    [VK_CMD_DRAW_INDIRECT] = ce_cmd_draw_ind, [VK_CMD_DISPATCH_INDIRECT] = ce_cmd_dispatch_ind,
    [VK_CMD_BLIT_IMG] = ce_cmd_blit_img, [VK_CMD_CLEAR_ATT] = ce_cmd_clear_att,
    [VK_CMD_UPDATE_BUF] = ce_cmd_update_buf, [VK_CMD_DRAW_INDIRECT_COUNT] = ce_cmd_draw_ind_cnt,
    [VK_CMD_DRAW_INDEXED_INDIRECT_COUNT] = ce_cmd_draw_idx_ind_cnt, [VK_CMD_FILL_BUF] = ce_cmd_fill_buf,
    [VK_CMD_CLEAR_IMG] = ce_cmd_clear_img, [VK_CMD_RESOLVE_IMG] = ce_cmd_resolve_img,
    [VK_CMD_BIND_DS_HOST] = ce_cmd_bind_ds, [VK_CMD_BEGIN_RP_HOST] = ce_cmd_begin_pass,
    [VK_CMD_NEXT_SUBPASS_HOST] = ce_cmd_begin_pass, [VK_CMD_END_RP_HOST] = ce_cmd_end_rp_host,
    [VK_CMD_BEGIN_RENDERING_HOST] = ce_cmd_begin_pass, [VK_CMD_PUSH_DESC_HOST] = ce_cmd_push_desc,
    [VK_CMD_SET_RENDERING_LOCS] = ce_cmd_set_rend_locs, [VK_CMD_QUERY_OP] = ce_cmd_query_op,
    [VK_CMD_EVENT_OP] = ce_cmd_event_op, [VK_CMD_EXEC_SECONDARY] = ce_cmd_exec_secondary,
    [VK_CMD_DRAW_MESH_TASKS] = ce_cmd_draw_mesh, [VK_CMD_DRAW_MESH_TASKS_INDIRECT] = ce_cmd_draw_mesh_ind,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT] = ce_cmd_draw_mesh_ind_cnt, [VK_CMD_SET_PASS_EXT] = ce_cmd_set_pass_ext,
    [VK_CMD_RT_OP] = ce_cmd_rt_op, [VK_CMD_FX_ENCODE] = ce_cmd_fx_encode,
    [VK_CMD_DISPATCH_ML] = ce_cmd_dispatch_ml, [VK_CMD_TRACE_RAYS] = ce_cmd_trace_rays,
    [VK_CMD_TRACE_RAYS_INDIRECT] = ce_cmd_trace_rays_ind,
    [VK_CMD_BIND_XFB_BUFS] = ce_cmd_bind_xfb_bufs, [VK_CMD_BEGIN_XFB] = ce_cmd_begin_xfb,
    [VK_CMD_END_XFB] = ce_cmd_end_xfb, [VK_CMD_DRAW_INDIRECT_BYTE_COUNT] = ce_cmd_draw_ind_byte_cnt,
};

static constexpr uint32_t kCeCmdTableCap =
    (uint32_t)(sizeof(kCeCmdTable) / sizeof(kCeCmdTable[0]));

static void ce_dispatch_cmd(vk_cmd_exec_t *ce, const vk_cmd_hdr_t *h, ce_stream_ctx_t *sc) {
    if (__builtin_expect(h->op < kCeCmdTableCap, 1)) {
        ce_cmd_fn_t fn = kCeCmdTable[h->op];
        if (fn) {
            fn(ce, h, sc);
            return;
        }
    }
    bs_nibbler_fault(ce->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "silent_cmd_drop", __func__,
                     h->op, 0u, BS_NIB_FMT_U32, "cmd_size", h->size);
}

void vk_cmd_exec_run(vk_cmd_exec_t *ce, const uint8_t *base, uint32_t byte_len) {
    if (!ce || !base) return;
    ce->cmd_epoch++;
    ce->vb_emit_epoch++;
    uint64_t exec_t0 = (ce->sec_exec_depth == 0u) ? bs_nibbler_station_begin(ce->d.nibbler) : 0ull;
    if (ce->d.on_cmdbuf_active) ce->d.on_cmdbuf_active(ce->d.cb_ctx);
    p_vk_descriptors_prepare_cmdbuf(ce->d.desc, base, byte_len);
    vk_pass_exec_reset_cmdbuf_fuse(ce->d.pass_exec);
    int prev_live_active = vk_cmd_liveness_is_active(ce->d.liveness);
    if (ce->sec_exec_depth == 0u) {
        ce_liveness_build(ce, base, byte_len);
        vk_postfx_takeover_scan(ce->d.pfx_takeover, base, byte_len);
    } else {
        (void)vk_cmd_liveness_set_active(ce->d.liveness, 0);
    }
    if (ce->sec_exec_depth == 0u && !ce->d.strict_sync && ce->d.tbdr_opt &&
        !vk_pass_exec_is_logical_in_pass(ce->d.pass_exec) &&
        !vk_pass_exec_is_mrt_sup_valid(ce->d.pass_exec) && byte_len >= 128u) {
        uint32_t dag_prefix = vk_postfx_takeover_first_span_start(ce->d.pfx_takeover, byte_len);
        const uint8_t *sched_base = NULL;
        uint32_t sched_len = 0u;
        uint64_t dag_t0 = bs_nibbler_station_begin(ce->d.nibbler);
        int dag_ok = p_vk_pass_sched_schedule_prefix(ce->d.analysis, base, dag_prefix, byte_len, &sched_base, &sched_len);
        bs_nibbler_station_end(ce->d.nibbler, "subsys.vk", "vk_dag_sched", 2000u, dag_t0,
                               byte_len, dag_prefix, "p_vk_pass_sched_schedule_prefix");
        if (dag_ok) {
            uint32_t delta = (sched_len >= byte_len) ? (sched_len - byte_len) : 0u;
            base     = sched_base;
            byte_len = sched_len;
            if (ce->sec_exec_depth == 0u) {
                ce_liveness_build(ce, base, byte_len);
                if (delta > 0u) vk_postfx_takeover_shift_spans(ce->d.pfx_takeover, dag_prefix, delta);
            }
        }
    }
    uint32_t off = 0u;
    const vk_cmd_hdr_t *h;
    ce_stream_ctx_t sc = { base, byte_len, &off, &h };
    while ((h = vk_cmd_stream_peek_at(base, off, byte_len)) != NULL) {
        uint32_t pfx_end = 0u;
        if (__builtin_expect(ce->sec_exec_depth == 0u &&
                             vk_postfx_takeover_try_exec_at(ce->d.pfx_takeover, off, &pfx_end), 0)) {
            off = pfx_end;
            continue;
        }
        if (__builtin_expect(vk_diag_capture_is_active(ce->d.diag), 0)) {
            uint32_t dw = 800u, dh = 600u;
            if (ce->d.get_display_dim) ce->d.get_display_dim(ce->d.cb_ctx, &dw, &dh);
            vk_diag_cmd_state_t dst = {
                dw, dh, ce->cur_comp_slot, ce->cur_vcpso_id,
                ce->cur_comp_mod_id,
                (uint32_t)vk_pass_exec_is_in_pass(ce->d.pass_exec),
                (uint32_t)vk_pass_exec_is_deferred_open(ce->d.pass_exec)
            };
            vk_diag_capture_on_cmd(ce->d.diag, h, &dst);
        }
        if (__builtin_expect(h->op == VK_CMD_DRAW_INDEXED, 1)) {
            ce_exec_draw_indexed(ce, (const vk_cmd_draw_indexed_t *)h);
        } else {
            ce_dispatch_cmd(ce, h, &sc);
            if (__builtin_expect(vk_diag_capture_is_active(ce->d.diag) && (h->op == VK_CMD_DISPATCH || h->op == VK_CMD_DISPATCH_INDIRECT), 0))
                vk_diag_capture_on_dispatch_done(ce->d.diag, ce->cur_comp_mod_id, ce->gfx.cur_bound_comp_ds);
        }
        off += h->size;
    }
    (void)vk_cmd_liveness_set_active(ce->d.liveness, prev_live_active);
    if (ce->sec_exec_depth == 0u) {
        vk_pass_exec_reset_cmdbuf_fuse(ce->d.pass_exec);
        vk_pass_exec_quiesce(ce->d.pass_exec, VK_PASS_QUIESCE_MRT | VK_PASS_QUIESCE_CLEARS);
        bs_nibbler_station_end(ce->d.nibbler, "subsys.vk", "vk_cmd_exec", 4000u, exec_t0, byte_len, 0u, __func__);
    }
}
