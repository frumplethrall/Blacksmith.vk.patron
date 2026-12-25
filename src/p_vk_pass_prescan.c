/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_prescan.c
 * Layer-2b deep module: Pre-pass command-stream lookahead scanner & GPU-ICB /
 * tessellation indirect compaction pre-pass dispatcher.
 */
#include "p_vk_pass_prescan.h"

#include "bs_bellows_mem_ops.h"
#include "bs_smelter.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_nibbler.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_kit_sync.h"

#include <stddef.h>

#define VK_PS_INIT_IND_OFFS         128u
#define VK_PS_MAX_IND_OFFS          2048u
#define VK_PS_INIT_PRE_BINDS        64u
#define VK_PS_MAX_PRE_BINDS         4096u
#define VK_PS_CLOBBER_VB_FIRST      11u
#define VK_PS_CLOBBER_VB_LAST       14u
#define VK_PS_CLOBBER_VB_COUNT      4u
#define VK_PS_CLOBBER_VB11          (1u << 11) /* buffer(19) */
#define VK_PS_CLOBBER_VB12          (1u << 12) /* buffer(20) */
#define VK_PS_CLOBBER_VB13          (1u << 13) /* buffer(21) */
#define VK_PS_CLOBBER_VB14          (1u << 14) /* buffer(22) */
#define VK_PS_CLOBBER_ALL_VBS       (VK_PS_CLOBBER_VB11 | VK_PS_CLOBBER_VB12 | \
                                     VK_PS_CLOBBER_VB13 | VK_PS_CLOBBER_VB14)

typedef struct ps_fan_entry {
    uint32_t ib_off;
    uint32_t ind_off;
} ps_fan_entry_t;

struct vk_pass_prescan {
    vk_pass_prescan_deps_t d;

    uint32_t  ind_clamp_booted;
    uint32_t  ind_scratch_off;
    uint32_t  pass_ind_cnt;
    uint32_t  pass_ind_cur;
    uint32_t  pass_ind_cap;
    uint32_t *pass_ind_offs;

    const vk_cmd_hdr_t **pre_binds;
    uint32_t             pre_bind_cap;

    uint32_t tess_ind_booted;
    uint32_t tess_ind_scratch_off;
    uint32_t pass_tess_ind_cnt;
    uint32_t pass_tess_ind_cur;
    uint32_t pass_tess_ind_offs[64];

    uint32_t u8_ib_booted;
    uint32_t pass_u8_cnt;
    uint32_t pass_u8_cur;
    uint32_t pass_u8_offs[512];

    uint32_t        fan_ib_booted;
    uint32_t        pass_fan_cnt;
    uint32_t        pass_fan_cur;
    uint32_t        pass_fan_cap;
    ps_fan_entry_t *pass_fan_draws;
};

typedef struct ps_replay_ctx {
    uint32_t            pre_bind_cnt;
    uint32_t            pre_bind_flushed;
    int                 did_replay;
    uint32_t            touched_vb;
    uint32_t            touched_ds;
    int                 touched_push;
    int                 touched_dyn;
    int                 touched_spec;
    uint8_t             saved_push_buf[256];
    uint32_t            saved_push_len;
    uint32_t            saved_dyn_offs[32];
    uint32_t            saved_dyn_len;
    uint8_t             replayed_vb_valid[VK_PS_CLOBBER_VB_COUNT];
    bs_buf_id           replayed_vb_buf[VK_PS_CLOBBER_VB_COUNT];
    uint32_t            replayed_vb_slot[VK_PS_CLOBBER_VB_COUNT];
    uint32_t            replayed_vb_gen[VK_PS_CLOBBER_VB_COUNT];
    uint32_t            replayed_vb_off[VK_PS_CLOBBER_VB_COUNT];
} ps_replay_ctx_t;

typedef struct ps_sim_state {
    uint32_t  pso;
    uint32_t  vgpso;
    uint32_t  pso_flags;
    uint32_t  ib_base_off;
    uint32_t  prim_type;
    uint8_t   vk_topo;
    uint8_t   is_tess;
    uint8_t   patch_cp;
    uint8_t   tess_obj_z;
    uint8_t   vp_neg;
    bs_buf_id ib_buf;
    uint32_t  ib_slot;
    uint32_t  ib_gen;
    uint32_t ib_off;
    uint32_t ib_u32;
    uint32_t ib_vbuf;
    uint32_t ib_rel_off;
    uint64_t ib_byte_size;
    uint8_t  ib_is_u8;
    uint8_t  prim_restart;
    uint8_t  line_raster_mode;
    uint8_t  sample_locs_enable;
    uint32_t dtest;
    uint32_t dwrite;
    uint32_t dop;
    uint32_t dbounds;
    uint32_t stencil;
    uint8_t  vb0_fs;
    uint8_t  saw_ind_barrier;
    uint8_t  saw_user_draw;
    int      vp_full;
    int      sc_full;
    int32_t  cur_sc_x;
    int32_t  cur_sc_y;
    uint32_t cur_sc_w;
    uint32_t cur_sc_h;
    uint8_t             cur_sc_valid;
    uint8_t             has_cur_hg;
    uint32_t            fused_next_rem;
    vk_gpso_scan_info_t cur_hg;
} ps_sim_state_t;

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static struct bs_core_cmd_enc *ps_enc(const vk_pass_prescan_t *ps) {
    return (ps && ps->d.get_enc) ? ps->d.get_enc(ps->d.cb_ctx) : NULL;
}

static void ps_set_buf_arg(const vk_pass_prescan_t *ps, uint32_t binding_index,
                           bs_buf_id bid, uint32_t byte_offset,
                           uint32_t diag_slot, uint32_t diag_gen) {
    struct bs_core_cmd_enc *enc = ps_enc(ps);
    if (enc && ps->d.frame && ps->d.frame->enc_set_arg) {
        bs_core_cmd_arg_ids_t a = {
            BS_CORE_ARG_BUFFER, binding_index, byte_offset,
            diag_slot, diag_gen, 0u, bid.raw
        };
        ps->d.frame->enc_set_arg(enc, &a);
    }
}

static void ps_inline_bytes(const vk_pass_prescan_t *ps, uint32_t binding,
                            const void *data, uint32_t len) {
    struct bs_core_cmd_enc *enc = ps_enc(ps);
    if (enc && data && len > 0u && ps->d.frame && ps->d.frame->enc_set_inline_bytes) {
        ps->d.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

static void ps_dispatch(const vk_pass_prescan_t *ps, const bs_core_dispatch_t *dp) {
    if (ps && ps->d.quiesce) ps->d.quiesce(ps->d.cb_ctx, VK_PASS_QUIESCE_MRT | VK_PASS_QUIESCE_DEFERRED);
    struct bs_core_cmd_enc *enc = ps_enc(ps);
    if (enc && dp && ps->d.pipes && ps->d.frame && ps->d.frame->enc_dispatch) {
        uint32_t oob = 0u;
        bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(ps->d.pipes, dp, &oob);
        ps->d.frame->enc_dispatch(enc, cid, oob, dp);
    }
}

static void ps_draw_indirect(const vk_pass_prescan_t *ps, bs_buf_id ind_buf,
                             bs_buf_id ib_buf, const bs_core_draw_indirect_t *dr) {
    struct bs_core_cmd_enc *enc = ps_enc(ps);
    if (enc && dr && ps->d.frame && ps->d.frame->enc_draw_indirect) {
        ps->d.frame->enc_draw_indirect(enc, ind_buf, ib_buf, dr);
    }
}

static bs_buf_id ps_resolve_buf(const vk_pass_prescan_t *ps, uint32_t slot, uint32_t gen,
                                uint32_t *out_base_off) {
    return p_vk_kit_buffer_resolve_buf(ps ? ps->d.mm : NULL, slot, gen, out_base_off);
}

static int ps_push_ind_off(vk_pass_prescan_t *ps, uint32_t off_val) {
    if (!ps || ps->pass_ind_cnt >= VK_PS_MAX_IND_OFFS) return 0;
    if (ps->pass_ind_cnt >= ps->pass_ind_cap) {
        uint32_t ncap = ps->pass_ind_cap ? (ps->pass_ind_cap * 2u) : VK_PS_INIT_IND_OFFS;
        if (ncap > VK_PS_MAX_IND_OFFS) ncap = VK_PS_MAX_IND_OFFS;
        uint32_t *nb = (uint32_t *)bs_mem_host_realloc(NULL, ps->pass_ind_offs, (uint64_t)ncap * sizeof(uint32_t), 16u);
        if (!nb) return 0;
        ps->pass_ind_offs = nb;
        ps->pass_ind_cap  = ncap;
    }
    ps->pass_ind_offs[ps->pass_ind_cnt++] = off_val;
    return 1;
}

static int ps_push_pre_bind(vk_pass_prescan_t *ps, ps_replay_ctx_t *rc, const vk_cmd_hdr_t *sh) {
    if (!ps || !rc || !sh || rc->pre_bind_cnt >= VK_PS_MAX_PRE_BINDS) return 0;
    if (rc->pre_bind_cnt >= ps->pre_bind_cap) {
        uint32_t ncap = ps->pre_bind_cap ? (ps->pre_bind_cap * 2u) : VK_PS_INIT_PRE_BINDS;
        if (ncap > VK_PS_MAX_PRE_BINDS) ncap = VK_PS_MAX_PRE_BINDS;
        const vk_cmd_hdr_t **nb = (const vk_cmd_hdr_t **)bs_mem_host_realloc(
            NULL, (void *)ps->pre_binds, (uint64_t)ncap * sizeof(const vk_cmd_hdr_t *), 16u);
        if (!nb) return 0;
        ps->pre_binds    = nb;
        ps->pre_bind_cap = ncap;
    }
    ps->pre_binds[rc->pre_bind_cnt++] = sh;
    return 1;
}

static void ps_replay_binds(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                            ps_replay_ctx_t *rc, int allow_discrete_ds) {
    if (!rc->did_replay) (void)p_vk_descriptors_activate_bp(ps->d.desc, VK_DESC_BP_GFX);
    if (rc->pre_bind_flushed >= rc->pre_bind_cnt || !ps->pre_binds) return;
    if (!rc->did_replay) {
        rc->saved_push_len = in->gfx->push_len;
        if (rc->saved_push_len > 0u) bs_mem_copy(NULL, rc->saved_push_buf, sizeof(rc->saved_push_buf), in->gfx->push_buf, rc->saved_push_len);
        rc->saved_dyn_len = p_vk_descriptors_save_dyn_offsets(ps->d.desc, rc->saved_dyn_offs);
        rc->did_replay = 1;
    }
    while (rc->pre_bind_flushed < rc->pre_bind_cnt) {
        const vk_cmd_hdr_t *sh = ps->pre_binds[rc->pre_bind_flushed++];
        if (!sh) continue;
        switch (sh->op) {
            case VK_CMD_BIND_VB: {
                const vk_cmd_bind_vb_t *c = (const vk_cmd_bind_vb_t *)sh;
                uint32_t bidx = c->binding;
                if (bidx >= P_VK_BIND_MAX_PULL_BINDS) break;
                uint32_t msl_b = p_vk_kit_spirv_vtx_buf_idx(bidx);
                uint32_t boff = 0u;
                bs_buf_id bbuf = ps_resolve_buf(ps, c->slot, c->gen, &boff);
                ps_set_buf_arg(ps, msl_b, bbuf, c->byte_offset + boff, c->slot, c->gen);
                rc->touched_vb |= (1u << bidx);
                if (bidx >= VK_PS_CLOBBER_VB_FIRST && bidx <= VK_PS_CLOBBER_VB_LAST) {
                    uint32_t ci = bidx - VK_PS_CLOBBER_VB_FIRST;
                    rc->replayed_vb_valid[ci] = 1u;
                    rc->replayed_vb_buf[ci]   = bbuf;
                    rc->replayed_vb_slot[ci]  = c->slot;
                    rc->replayed_vb_gen[ci]   = c->gen;
                    rc->replayed_vb_off[ci]   = c->byte_offset + boff;
                }
                break;
            }
            case VK_CMD_BIND_DS_HOST: {
                const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)sh;
                uint32_t sid_tmp = 0u, sc = 0u;
                const uint32_t *sids = NULL;
                p_vk_descriptors_unpack_bind_ds(dh, sh->size, &sid_tmp, &sids, &sc, NULL, NULL);
                int any_bind = 0;
                for (uint32_t si = 0u; si < sc; si++) {
                    uint32_t did  = sids[si];
                    uint32_t sidx = (uint32_t)dh->set_idx + si;
                    if (p_vk_descriptors_ds_is_valid(ps->d.desc, did)) {
                        int is_ab = (p_vk_descriptors_ds_is_argbuf(ps->d.desc, did) && sidx < 8u);
                        if (is_ab || allow_discrete_ds) {
                            any_bind = 1;
                            if (sidx < 8u && is_ab) rc->touched_ds |= (1u << sidx);
                            if (p_vk_descriptors_ds_has_dyn_bufs(ps->d.desc, did)) rc->touched_dyn = 1;
                        }
                    }
                }
                if (any_bind) p_vk_descriptors_bind_prescan(ps->d.desc, dh, sh->size);
                break;
            }
            case VK_CMD_PUSH_CONST: {
                const vk_cmd_push_const_t *c = (const vk_cmd_push_const_t *)sh;
                if (p_vk_shader_sched_apply_push_const(ps->d.comp, ps->d.frame, ps_enc(ps),
                                                 c, sh->size, in->gfx->push_buf, &in->gfx->push_len)) {
                    rc->touched_push = 1;
                }
                break;
            }
            case VK_CMD_BIND_PIPE: {
                const vk_cmd_bind_pipe_t *bp_cmd = (const vk_cmd_bind_pipe_t *)sh;
                uint32_t phys = !bp_cmd->is_compute ? p_vk_gfx_pipes_get_phys_slot(ps->d.pso, bp_cmd->pso_slot) : 0u;
                if (phys > 0u && (p_vk_gfx_pipes_phys_flags(ps->d.pso, phys) & VK_PSO_PHYS_FLAG_HAS_SPEC_UBO)) {
                    p_vk_gfx_pipes_emit_gfx_spec_ubo(ps->d.pso, bp_cmd->pso_slot, phys);
                    rc->touched_spec = 1;
                }
                break;
            }
            default:
                break;
        }
    }
}

static void ps_restore_replayed_binds(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                      const ps_replay_ctx_t *rc) {
    if (!rc->did_replay) return;
    vk_gfx_state_t *g = in->gfx;
    g->push_len = rc->saved_push_len;
    if (rc->saved_push_len > 0u) {
        bs_mem_copy(NULL, g->push_buf, 256u, rc->saved_push_buf, rc->saved_push_len);
        if (rc->touched_push) {
            p_vk_shader_sched_emit_push_const(ps->d.comp, ps->d.frame, ps_enc(ps), g->push_buf, g->push_len);
        }
    }
    p_vk_descriptors_restore_dyn_offsets(ps->d.desc, rc->saved_dyn_offs, rc->saved_dyn_len, rc->touched_dyn);
    for (uint32_t bi = 0u; bi < P_VK_BIND_MAX_PULL_BINDS; bi++) {
        if ((rc->touched_vb & (1u << bi)) && g->cur_vb_valid[bi]) {
            ps_set_buf_arg(ps, p_vk_kit_spirv_vtx_buf_idx(bi),
                           g->cur_vb_buf[bi], g->cur_vb_off[bi],
                           g->cur_vb_slot[bi], g->cur_vb_gen[bi]);
        }
    }
    if (rc->touched_ds != 0u) {
        p_vk_descriptors_rebind_cached_argbufs(ps->d.desc, rc->touched_ds);
    }
    if (rc->touched_spec && g->cur_pso_slot < P_VK_SLOT_RPSO_CAP) {
        p_vk_gfx_pipes_emit_gfx_spec_ubo(ps->d.pso, g->cur_vgpso_id, g->cur_pso_slot);
    }
    p_vk_descriptors_invalidate_active_bp(ps->d.desc);
}

static uint32_t ps_draw_id_hint(int has_hg, const vk_gpso_scan_info_t *hg, uint32_t sim_pso, uint32_t sim_pflags) {
    if (has_hg) {
        return hg->uses_draw_id ? BS_CORE_DRAW_IND_DRAW_ID_BIT : BS_CORE_DRAW_IND_NO_DRAW_ID_BIT;
    }
    if (sim_pso > 0u && sim_pso < P_VK_SLOT_RPSO_CAP) {
        return (sim_pflags & VK_PSO_PHYS_FLAG_USES_DRAW_ID)
            ? BS_CORE_DRAW_IND_DRAW_ID_BIT : BS_CORE_DRAW_IND_NO_DRAW_ID_BIT;
    }
    return 0u;
}

static void ps_restore_clobbered_vbs(vk_pass_prescan_t *ps, const vk_gfx_state_t *gfx,
                                     const ps_replay_ctx_t *rc, uint32_t vb_mask) {
    if (!gfx) return;
    for (uint32_t bi = VK_PS_CLOBBER_VB_FIRST; bi <= VK_PS_CLOBBER_VB_LAST; bi++) {
        if ((vb_mask & (1u << bi)) == 0u || bi >= P_VK_BIND_MAX_PULL_BINDS) continue;
        uint32_t ci = bi - VK_PS_CLOBBER_VB_FIRST;
        if (rc && rc->replayed_vb_valid[ci]) {
            ps_set_buf_arg(ps, p_vk_kit_spirv_vtx_buf_idx(bi),
                           rc->replayed_vb_buf[ci], rc->replayed_vb_off[ci],
                           rc->replayed_vb_slot[ci], rc->replayed_vb_gen[ci]);
        } else if (gfx->cur_vb_valid[bi]) {
            ps_set_buf_arg(ps, p_vk_kit_spirv_vtx_buf_idx(bi),
                           gfx->cur_vb_buf[bi], gfx->cur_vb_off[bi],
                           gfx->cur_vb_slot[bi], gfx->cur_vb_gen[bi]);
        } else {
            ps_set_buf_arg(ps, p_vk_kit_spirv_vtx_buf_idx(bi),
                           (bs_buf_id){ 0ull }, 0u, 0u, 0u);
        }
    }
}

static uint32_t ps_emit_tess_ind_compute(vk_pass_prescan_t *ps, const vk_gfx_state_t *gfx,
                                         const vk_cmd_hdr_t *sh, uint8_t is_tess,
                                         uint8_t patch_cp, uint8_t vk_topo,
                                         uint8_t tess_obj_z, uint32_t ib_u32,
                                         uint8_t vp_neg, uint32_t db_bits,
                                         uint32_t xfb_flags, uint64_t xfb_ctrl_addr,
                                         const ps_replay_ctx_t *rc) {
    int is_cnt = (sh->op == VK_CMD_DRAW_INDIRECT_COUNT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT);
    int is_idx = (sh->op == VK_CMD_DRAW_INDEXED_INDIRECT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT);
    uint32_t dcnt = 0u, dstride = 0u, bslot_r = 0u, bgen_r = 0u, boff_r = 0u;
    uint32_t cslot_r = 0u, cgen_r = 0u, coff_r = 0u;
    if (is_cnt) {
        const vk_cmd_draw_indirect_count_t *ic = (const vk_cmd_draw_indirect_count_t *)sh;
        dcnt    = ic->max_draw_count;
        dstride = ic->stride ? ic->stride : (is_idx ? 20u : 16u);
        bslot_r = ic->buf_slot; bgen_r = ic->buf_gen; boff_r = ic->byte_offset;
        cslot_r = ic->cnt_slot; cgen_r = ic->cnt_gen; coff_r = ic->cnt_offset;
    } else {
        const vk_cmd_draw_indexed_indirect_t *ic = (const vk_cmd_draw_indexed_indirect_t *)sh;
        dcnt    = ic->draw_count;
        dstride = ic->stride ? ic->stride : (is_idx ? 20u : 16u);
        bslot_r = ic->buf_slot; bgen_r = ic->buf_gen; boff_r = ic->byte_offset;
    }
    uint64_t need_bytes = (uint64_t)dcnt * 64ull;
    if (dcnt == 0u || need_bytes > (uint64_t)VK_INT_TESS_IND_BYTES) return 0xFFFFFFFFu;
    if (!ps->tess_ind_booted) {
        ps->tess_ind_booted = 1u;
        uint32_t dummy = 0u;
        if (ps->d.submit_async) ps->d.submit_async(ps->d.cb_ctx, ps->d.job_boot_tess_ind, &dummy, 4u);
    }
    uint32_t b_boff = 0u, c_boff = 0u;
    bs_buf_id bbuf = ps_resolve_buf(ps, bslot_r, bgen_r, &b_boff);
    bs_buf_id cbuf = is_cnt ? ps_resolve_buf(ps, cslot_r, cgen_r, &c_boff) : (bs_buf_id){ 0ull };
    bs_buf_id tbuf = p_vk_kit_buffer_buf_resolve_internal(ps->d.mm, VK_INT_TESS_IND_BUF, 1u);
    uint32_t dst_off = (ps->tess_ind_scratch_off + 15u) & ~15u;
    if ((uint64_t)dst_off + need_bytes > (uint64_t)VK_INT_TESS_IND_BYTES) dst_off = 0u;
    ps->tess_ind_scratch_off = dst_off + (uint32_t)need_bytes;

    ps_set_buf_arg(ps, 19u, bbuf, boff_r + b_boff, bslot_r, bgen_r);
    ps_set_buf_arg(ps, 20u, cbuf, is_cnt ? (coff_r + c_boff) : 0u, is_cnt ? cslot_r : 0u, is_cnt ? cgen_r : 0u);
    ps_set_buf_arg(ps, 21u, tbuf, dst_off, VK_INT_TESS_IND_BUF, 1u);
    uint32_t cp_v     = patch_cp ? (uint32_t)patch_cp : 3u;
    uint32_t eff_topo = (is_tess == 2u) ? (uint32_t)vk_topo : 10u;
    uint32_t obj_z    = (is_tess == 3u && tess_obj_z) ? (uint32_t)tess_obj_z : 1u;
    uint32_t flags_v  = (is_idx ? 1u : 0u) | (ib_u32 ? 2u : 0u) |
                        (is_cnt ? 4u : 0u) | (vp_neg ? 8u : 0u) |
                        ((eff_topo & 15u) << 4) | (((obj_z - 1u) & 63u) << 8);
    uint32_t pc[8] = {
        dcnt, dstride >> 2, cp_v, flags_v, db_bits, xfb_flags,
        (uint32_t)(xfb_ctrl_addr & 0xFFFFFFFFull), (uint32_t)(xfb_ctrl_addr >> 32)
    };
    ps_inline_bytes(ps, 22u, pc, (uint32_t)sizeof(pc));
    bs_core_dispatch_t dp = { VK_INT_TESS_IND_CPSO, 1u, (dcnt + 31u) / 32u, 1u, 1u, 32u, 1u, 1u };
    ps_dispatch(ps, &dp);
    ps_restore_clobbered_vbs(ps, gfx, rc, VK_PS_CLOBBER_ALL_VBS);
    return dst_off;
}

static void ps_dispatch_tess_indirect(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                      const vk_cmd_hdr_t *sh, const ps_sim_state_t *sim,
                                      const ps_replay_ctx_t *rc, vk_pass_scan_result_t *out) {
    if (sim->saw_ind_barrier) {
        ps->pass_tess_ind_offs[ps->pass_tess_ind_cnt++] = VK_PS_TESS_IND_DEFERRED;
        if (out->pass_frag_barrier_cnt == 0u) out->pass_frag_barrier_cnt = 1u;
        return;
    }
    uint32_t dst_off = ps_emit_tess_ind_compute(ps, in->gfx, sh, sim->is_tess, sim->patch_cp,
                                                sim->vk_topo, sim->tess_obj_z, sim->ib_u32,
                                                sim->vp_neg, 0u, 0u, 0ull, rc);
    ps->pass_tess_ind_offs[ps->pass_tess_ind_cnt++] = dst_off;
    if (dst_off != 0xFFFFFFFFu) {
        out->pass_has_prescan_comp = 1;
        out->pass_has_tex_hazard   = 1;
    }
}

static void ps_dispatch_indirect_count(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                       const vk_cmd_hdr_t *sh, const ps_sim_state_t *sim,
                                       int has_hg, const vk_gpso_scan_info_t *hg, uint32_t sim_pflags,
                                       int saw_non_ind_draw, ps_replay_ctx_t *rc,
                                       vk_pass_scan_result_t *out) {
    const vk_cmd_draw_indirect_count_t *ic = (const vk_cmd_draw_indirect_count_t *)sh;
    int is_mesh_ic = (sh->op == VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT);
    int is_idx     = (sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT);
    uint32_t stride  = ic->stride ? ic->stride : (is_mesh_ic ? 12u : (is_idx ? 20u : 16u));
    uint64_t bytes64 = (uint64_t)ic->max_draw_count * (uint64_t)stride;
    uint32_t b_boff = 0u, c_boff = 0u;
    bs_buf_id bbuf = ps_resolve_buf(ps, ic->buf_slot, ic->buf_gen, &b_boff);
    bs_buf_id cbuf = ps_resolve_buf(ps, ic->cnt_slot, ic->cnt_gen, &c_boff);
    uint32_t widen = vk_ib_widen_kind(sim->ib_is_u8, sim->ib_u32, sim->is_tess, sim->vk_topo, sim->prim_restart);
    int want_icb_prepass = (!is_mesh_ic && !(is_idx && widen != 0u) &&
                            ic->max_draw_count >= 16u && (!is_idx || sim->ib_slot != 0u));
    if (want_icb_prepass && bytes64 > 262144ull) {
        ps_replay_binds(ps, in, rc, !saw_non_ind_draw);
        if (!ps_push_ind_off(ps, 0xFFFFFFFFu)) {
            bs_nibbler_fault(ps->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "ind_off_cap",
                             __func__, ps->pass_ind_cnt, ic->max_draw_count, BS_NIB_FMT_U32, "cap", VK_PS_MAX_IND_OFFS);
            return;
        }
        uint32_t did_hint = ps_draw_id_hint(has_hg, hg, sim->pso, sim_pflags);
        uint32_t did_slot = (did_hint == BS_CORE_DRAW_IND_DRAW_ID_BIT) ? VK_MTL_DRAW_ID_BUF_IDX : 0u;
        bs_core_draw_indirect_t pre_dr = {
            (sim->prim_type & 7u) | BS_CORE_DRAW_IND_PREPASS_BIT | BS_CORE_DRAW_IND_HAS_COUNT_BIT | did_hint,
            is_idx ? (sim->ib_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16) : 0u,
            is_idx ? sim->ib_slot : 0u, is_idx ? sim->ib_gen : 0u, is_idx ? sim->ib_off : 0u,
            ic->buf_slot, ic->buf_gen, ic->byte_offset + b_boff, ic->max_draw_count, stride,
            ic->cnt_offset + c_boff, did_slot, cbuf
        };
        ps_draw_indirect(ps, bbuf, is_idx ? sim->ib_buf : (bs_buf_id){ 0ull }, &pre_dr);
        out->pass_ind_prepassed++;
        return;
    }
    if (bytes64 == 0ull || bytes64 > (uint64_t)VK_INT_IND_SCRATCH_BYTES) {
        if (bytes64 > (uint64_t)VK_INT_IND_SCRATCH_BYTES) {
            uint32_t b32 = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)bytes64;
            bs_nibbler_fault(ps->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "ind_scratch_overflow",
                             __func__, ic->buf_slot, ic->max_draw_count, BS_NIB_FMT_U32, "bytes", b32);
        }
        return;
    }

    uint32_t bytes = (uint32_t)bytes64;
    if (!ps->ind_clamp_booted) {
        ps->ind_clamp_booted = 1u;
        uint32_t dummy = 0u;
        if (ps->d.submit_async) ps->d.submit_async(ps->d.cb_ctx, ps->d.job_boot_ind_clamp, &dummy, 4u);
    }
    bs_buf_id sbuf = p_vk_kit_buffer_buf_resolve_internal(ps->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t dst_off = (ps->ind_scratch_off + 15u) & ~15u;
    if (dst_off + bytes > VK_INT_IND_SCRATCH_BYTES) {
        bs_nibbler_fault(ps->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "ind_scratch_wrap",
                         __func__, ic->buf_slot, bytes, BS_NIB_FMT_U32, "off", dst_off);
        dst_off = 0u;
    }
    if (!ps_push_ind_off(ps, dst_off)) {
        bs_nibbler_fault(ps->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "ind_off_cap",
                         __func__, ps->pass_ind_cnt, ic->max_draw_count, BS_NIB_FMT_U32, "cap", VK_PS_MAX_IND_OFFS);
        return;
    }
    ps->ind_scratch_off = dst_off + bytes;

    ps_set_buf_arg(ps, 19u, bbuf, ic->byte_offset + b_boff, ic->buf_slot, ic->buf_gen);
    ps_set_buf_arg(ps, 20u, cbuf, ic->cnt_offset + c_boff, ic->cnt_slot, ic->cnt_gen);
    ps_set_buf_arg(ps, 21u, sbuf, dst_off, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t pc[4] = { ic->max_draw_count, stride >> 2, 0u, 0u };
    ps_inline_bytes(ps, 22u, pc, sizeof(pc));
    bs_core_dispatch_t dp = {
        VK_INT_IND_CLAMP_CPSO, 1u, (ic->max_draw_count + 31u) / 32u, 1u, 1u, 32u, 1u, 1u
    };
    ps_dispatch(ps, &dp);
    out->pass_has_prescan_comp = 1;
    out->pass_has_tex_hazard   = 1;
    /* Restore VB11..14 BEFORE replaying in-pass binds & snapshotting did_icb so buffer(19/21/22) are clean. */
    ps_restore_clobbered_vbs(ps, in->gfx, rc, VK_PS_CLOBBER_ALL_VBS);
    if (want_icb_prepass) {
        ps_replay_binds(ps, in, rc, !saw_non_ind_draw);
        uint32_t did_hint = ps_draw_id_hint(has_hg, hg, sim->pso, sim_pflags);
        uint32_t did_slot = (did_hint == BS_CORE_DRAW_IND_DRAW_ID_BIT) ? VK_MTL_DRAW_ID_BUF_IDX : 0u;
        bs_core_draw_indirect_t pre_dr = {
            (sim->prim_type & 7u) | BS_CORE_DRAW_IND_PREPASS_BIT | BS_CORE_DRAW_IND_HAS_COUNT_BIT | did_hint,
            is_idx ? (sim->ib_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16) : 0u,
            is_idx ? sim->ib_slot : 0u, is_idx ? sim->ib_gen : 0u, is_idx ? sim->ib_off : 0u,
            VK_INT_IND_SCRATCH_BUF, 1u, dst_off, ic->max_draw_count, stride,
            ic->cnt_offset + c_boff, did_slot, cbuf
        };
        ps_draw_indirect(ps, sbuf, is_idx ? sim->ib_buf : (bs_buf_id){ 0ull }, &pre_dr);
        out->pass_ind_prepassed++;
    }
}

static void ps_dispatch_indirect_raw(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                     const vk_cmd_hdr_t *sh, const ps_sim_state_t *sim,
                                     int has_hg, const vk_gpso_scan_info_t *hg, uint32_t sim_pflags,
                                     int saw_non_ind_draw, ps_replay_ctx_t *rc,
                                     uint32_t *io_prepassed) {
    const vk_cmd_draw_indexed_indirect_t *ic = (const vk_cmd_draw_indexed_indirect_t *)sh;
    int is_idx = (sh->op == VK_CMD_DRAW_INDEXED_INDIRECT);
    uint32_t widen = vk_ib_widen_kind(sim->ib_is_u8, sim->ib_u32, sim->is_tess, sim->vk_topo, sim->prim_restart);
    if (ic->draw_count < 16u || (is_idx && (sim->ib_slot == 0u || widen != 0u))) return;
    ps_replay_binds(ps, in, rc, !saw_non_ind_draw);
    uint32_t b_boff = 0u;
    bs_buf_id bbuf = ps_resolve_buf(ps, ic->buf_slot, ic->buf_gen, &b_boff);
    uint32_t stride   = ic->stride ? ic->stride : (is_idx ? 20u : 16u);
    uint32_t did_hint = ps_draw_id_hint(has_hg, hg, sim->pso, sim_pflags);
    uint32_t did_slot = (did_hint == BS_CORE_DRAW_IND_DRAW_ID_BIT) ? VK_MTL_DRAW_ID_BUF_IDX : 0u;
    bs_core_draw_indirect_t pre_dr = {
        (sim->prim_type & 7u) | BS_CORE_DRAW_IND_PREPASS_BIT | did_hint,
        is_idx ? (sim->ib_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16) : 0u,
        is_idx ? sim->ib_slot : 0u, is_idx ? sim->ib_gen : 0u, is_idx ? sim->ib_off : 0u,
        ic->buf_slot, ic->buf_gen, ic->byte_offset + b_boff, ic->draw_count, stride,
        0u, did_slot, { 0ull }
    };
    ps_draw_indirect(ps, bbuf, is_idx ? sim->ib_buf : (bs_buf_id){ 0ull }, &pre_dr);
    (*io_prepassed)++;
}

static void ps_dispatch_u8_ib_widen(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                    const vk_cmd_hdr_t *sh, const ps_sim_state_t *sim,
                                    uint32_t widen_kind, const ps_replay_ctx_t *rc,
                                    vk_pass_scan_result_t *out) {
    uint32_t in_elem  = (widen_kind == 2u) ? 2u : 1u;
    uint32_t out_elem = (widen_kind == 2u) ? 4u : 2u;
    uint32_t idx_cnt = 0u;
    uint32_t src_off = sim->ib_off;
    if (sh->op == VK_CMD_DRAW_INDEXED) {
        const vk_cmd_draw_indexed_t *dc = (const vk_cmd_draw_indexed_t *)sh;
        idx_cnt = dc->index_count;
        src_off = sim->ib_off + dc->first_index * in_elem;
        if (sim->ib_byte_size > 0ull && sim->ib_byte_size != UINT64_MAX) {
            uint64_t max_i = sim->ib_byte_size / (uint64_t)in_elem;
            if ((uint64_t)dc->first_index >= max_i) idx_cnt = 0u;
            else if ((uint64_t)idx_cnt > max_i - (uint64_t)dc->first_index) idx_cnt = (uint32_t)(max_i - (uint64_t)dc->first_index);
        }
    } else {
        uint64_t rem = 0ull;
        if (sim->ib_byte_size > 0ull && sim->ib_byte_size != UINT64_MAX) {
            rem = sim->ib_byte_size;
        } else if (ps->d.mm && sim->ib_vbuf != 0u) {
            vk_mem_vbuf_info_t vbi;
            if (p_vk_kit_buffer_vbuf_get_info(ps->d.mm, sim->ib_vbuf, &vbi) && vbi.byte_size > sim->ib_rel_off) {
                rem = (uint64_t)(vbi.byte_size - sim->ib_rel_off);
            }
        }
        uint64_t rem_idx = rem / (uint64_t)in_elem;
        uint64_t max_idx = (uint64_t)(VK_INT_IND_SCRATCH_BYTES / out_elem);
        if (rem_idx > max_idx) rem_idx = max_idx;
        idx_cnt = (uint32_t)rem_idx;
    }
    uint64_t dst_bytes64 = (uint64_t)idx_cnt * (uint64_t)out_elem;
    if (idx_cnt == 0u || dst_bytes64 > (uint64_t)VK_INT_IND_SCRATCH_BYTES) {
        ps->pass_u8_offs[ps->pass_u8_cnt++] = 0xFFFFFFFFu;
        return;
    }
    if (!ps->u8_ib_booted) {
        ps->u8_ib_booted = 1u;
        uint32_t dummy = 0u;
        if (ps->d.submit_async) ps->d.submit_async(ps->d.cb_ctx, ps->d.job_boot_u8_ib, &dummy, 4u);
    }
    uint32_t dst_bytes = (uint32_t)((dst_bytes64 + 3ull) & ~3ull);
    uint32_t dst_off   = (ps->ind_scratch_off + 15u) & ~15u;
    if ((uint64_t)dst_off + (uint64_t)dst_bytes > (uint64_t)VK_INT_IND_SCRATCH_BYTES) dst_off = 0u;
    ps->ind_scratch_off = dst_off + dst_bytes;
    ps->pass_u8_offs[ps->pass_u8_cnt++] = dst_off;

    bs_buf_id sbuf = p_vk_kit_buffer_buf_resolve_internal(ps->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t src_aligned = src_off & ~15u;
    uint32_t src_rem     = src_off & 15u;
    ps_set_buf_arg(ps, 19u, sim->ib_buf, src_aligned, sim->ib_slot, sim->ib_gen);
    ps_set_buf_arg(ps, 21u, sbuf, dst_off, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t mode = (widen_kind == 2u) ? 2u : (sim->prim_restart ? 1u : 0u);
    uint32_t pc[4] = { idx_cnt, mode, src_rem, 0u };
    ps_inline_bytes(ps, 22u, pc, (uint32_t)sizeof(pc));
    bs_core_dispatch_t dp = {
        VK_INT_U8_IB_CPSO, 1u, (idx_cnt + 63u) / 64u, 1u, 1u, 64u, 1u, 1u
    };
    ps_dispatch(ps, &dp);
    out->pass_has_u8_widen     = 1;
    out->pass_has_prescan_comp = 1;
    out->pass_has_tex_hazard   = 1;
    ps_restore_clobbered_vbs(ps, in->gfx, rc, VK_PS_CLOBBER_VB11 | VK_PS_CLOBBER_VB13 | VK_PS_CLOBBER_VB14);
}

static int ps_push_fan_draw(vk_pass_prescan_t *ps, uint32_t ib_off, uint32_t ind_off) {
    if (!ps || ps->pass_fan_cnt >= VK_PS_MAX_IND_OFFS) return 0;
    if (ps->pass_fan_cnt >= ps->pass_fan_cap) {
        uint32_t ncap = ps->pass_fan_cap ? (ps->pass_fan_cap * 2u) : VK_PS_INIT_IND_OFFS;
        if (ncap > VK_PS_MAX_IND_OFFS) ncap = VK_PS_MAX_IND_OFFS;
        ps_fan_entry_t *nb = (ps_fan_entry_t *)bs_mem_host_realloc(
            NULL, ps->pass_fan_draws, (uint64_t)ncap * sizeof(ps_fan_entry_t), 16u);
        if (!nb) return 0;
        ps->pass_fan_draws = nb;
        ps->pass_fan_cap   = ncap;
    }
    ps->pass_fan_draws[ps->pass_fan_cnt++] = (ps_fan_entry_t){ ib_off, ind_off };
    return 1;
}

static void ps_ensure_fan_ib_booted(vk_pass_prescan_t *ps) {
    if (!ps || ps->fan_ib_booted) return;
    ps->fan_ib_booted = 1u;
    uint32_t dummy = 0u;
    if (ps->d.submit_async) ps->d.submit_async(ps->d.cb_ctx, ps->d.job_boot_fan_ib, &dummy, 4u);
}

static uint32_t ps_fan_idx_kind(const ps_sim_state_t *sim, int is_idx) {
    if (!is_idx) return 0u;
    if (sim->ib_is_u8) return 1u;
    return sim->ib_u32 ? 3u : 2u;
}

static void ps_dispatch_fan_direct(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                   const vk_cmd_hdr_t *sh, const ps_sim_state_t *sim,
                                   const ps_replay_ctx_t *rc, vk_pass_scan_result_t *out) {
    int is_idx = (sh->op == VK_CMD_DRAW_INDEXED);
    uint32_t in_cnt = 0u, sub_off = 0u, src_slot = VK_INT_IND_SCRATCH_BUF, src_gen = 1u, src_aligned = 0u;
    uint32_t idx_kind = ps_fan_idx_kind(sim, is_idx);
    if (is_idx) {
        const vk_cmd_draw_indexed_t *dc = (const vk_cmd_draw_indexed_t *)sh;
        in_cnt = dc->index_count;
        if (vk_prim_count_for_topo(sim->vk_topo, in_cnt, 1u) == 0u || sim->ib_slot == 0u) { (void)ps_push_fan_draw(ps, 0xFFFFFFFFu, 0xFFFFFFFFu); return; }
        uint32_t eb = (idx_kind == 1u) ? 1u : ((idx_kind == 2u) ? 2u : 4u);
        uint32_t s_off = sim->ib_off + dc->first_index * eb;
        src_slot = sim->ib_slot; src_gen = sim->ib_gen;
        src_aligned = s_off & ~15u; sub_off = s_off & 15u;
    } else {
        const vk_cmd_draw_t *dc = (const vk_cmd_draw_t *)sh;
        in_cnt = dc->vertex_count;
        if (vk_prim_count_for_topo(sim->vk_topo, in_cnt, 1u) == 0u) { (void)ps_push_fan_draw(ps, 0xFFFFFFFFu, 0xFFFFFFFFu); return; }
        sub_off = dc->first_vertex;
    }
    uint32_t prim_cnt = vk_prim_count_for_topo(sim->vk_topo, in_cnt, 1u);
    uint32_t out_v = vk_topo_expand_out_verts(sim->vk_topo);
    uint64_t dst_bytes64 = (uint64_t)prim_cnt * (uint64_t)out_v * 4ull;
    if (dst_bytes64 == 0ull || dst_bytes64 > (uint64_t)VK_INT_IND_SCRATCH_BYTES) {
        (void)ps_push_fan_draw(ps, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return;
    }
    ps_ensure_fan_ib_booted(ps);
    uint32_t dst_bytes = (uint32_t)((dst_bytes64 + 15ull) & ~15ull);
    uint32_t dst_off   = (ps->ind_scratch_off + 15u) & ~15u;
    if ((uint64_t)dst_off + (uint64_t)dst_bytes > (uint64_t)VK_INT_IND_SCRATCH_BYTES) dst_off = 0u;
    ps->ind_scratch_off = dst_off + dst_bytes;
    if (!ps_push_fan_draw(ps, dst_off, 0xFFFFFFFFu)) return;

    bs_buf_id sbuf    = p_vk_kit_buffer_buf_resolve_internal(ps->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
    bs_buf_id src_buf = is_idx ? sim->ib_buf : sbuf;
    ps_set_buf_arg(ps, 19u, src_buf, src_aligned, src_slot, src_gen);
    ps_set_buf_arg(ps, 21u, sbuf, dst_off, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t rst_topo = (sim->vk_topo == 5u || sim->vk_topo == 7u || sim->vk_topo == 9u) ? 1u : 0u;
    uint32_t use_rst = (is_idx && sim->prim_restart && rst_topo) ? 1u : 0u;
    uint32_t pc[4] = { in_cnt, idx_kind, sub_off, use_rst | (((uint32_t)sim->vk_topo & 15u) << 4) };
    ps_inline_bytes(ps, 22u, pc, (uint32_t)sizeof(pc));
    bs_core_dispatch_t dp = {
        VK_INT_FAN_IB_CPSO, 1u, use_rst ? 1u : ((prim_cnt + 63u) / 64u), 1u, 1u,
        use_rst ? 1u : 64u, 1u, 1u
    };
    ps_dispatch(ps, &dp);
    out->pass_has_prescan_comp = 1;
    out->pass_has_tex_hazard   = 1;
    ps_restore_clobbered_vbs(ps, in->gfx, rc, VK_PS_CLOBBER_VB11 | VK_PS_CLOBBER_VB13 | VK_PS_CLOBBER_VB14);
}

static uint32_t ps_fan_ind_max_tris(const vk_pass_prescan_t *ps, const ps_sim_state_t *sim,
                                    int is_idx, uint32_t idx_kind, uint32_t dcnt, uint32_t overhead_bytes) {
    if (dcnt == 0u || overhead_bytes >= VK_INT_IND_SCRATCH_BYTES) return 0u;
    uint64_t cap_bytes = (uint64_t)(VK_INT_IND_SCRATCH_BYTES - overhead_bytes);
    if (cap_bytes > (4ull * 1024ull * 1024ull)) cap_bytes = 4ull * 1024ull * 1024ull;
    uint64_t out_b = (uint64_t)vk_topo_expand_out_verts(sim->vk_topo) * 4ull;
    uint64_t max_tris_budget = cap_bytes / ((uint64_t)dcnt * out_b);
    if (max_tris_budget == 0ull) return 0u;
    uint64_t max_in = 65536ull;
    if (is_idx) {
        uint64_t rem = 0ull;
        if (sim->ib_byte_size > 0ull && sim->ib_byte_size != UINT64_MAX) {
            rem = sim->ib_byte_size;
        } else if (ps->d.mm && sim->ib_vbuf != 0u) {
            vk_mem_vbuf_info_t vbi;
            if (p_vk_kit_buffer_vbuf_get_info(ps->d.mm, sim->ib_vbuf, &vbi) && vbi.byte_size > sim->ib_rel_off) {
                rem = (uint64_t)(vbi.byte_size - sim->ib_rel_off);
            }
        }
        uint64_t eb = (idx_kind == 1u) ? 1ull : ((idx_kind == 2u) ? 2ull : 4ull);
        if (rem >= eb * 3ull) max_in = rem / eb;
    }
    uint64_t max_tris = (max_in >= 3ull) ? (max_in - 2ull) : 1ull;
    if (max_tris > max_tris_budget) max_tris = max_tris_budget;
    return (max_tris > 0x00FFFFFFull) ? 0x00FFFFFFu : (uint32_t)max_tris;
}

static void ps_dispatch_fan_indirect(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                     const vk_cmd_hdr_t *sh, const ps_sim_state_t *sim,
                                     const ps_replay_ctx_t *rc, vk_pass_scan_result_t *out) {
    int is_cnt = (sh->op == VK_CMD_DRAW_INDIRECT_COUNT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT);
    int is_idx = (sh->op == VK_CMD_DRAW_INDEXED_INDIRECT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT);
    uint32_t dcnt = 0u, stride = 0u, bslot_r = 0u, bgen_r = 0u, boff_r = 0u;
    uint32_t cslot_r = 0u, cgen_r = 0u, coff_r = 0u;
    if (is_cnt) {
        const vk_cmd_draw_indirect_count_t *ic = (const vk_cmd_draw_indirect_count_t *)sh;
        dcnt = ic->max_draw_count; stride = ic->stride ? ic->stride : (is_idx ? 20u : 16u);
        bslot_r = ic->buf_slot; bgen_r = ic->buf_gen; boff_r = ic->byte_offset;
        cslot_r = ic->cnt_slot; cgen_r = ic->cnt_gen; coff_r = ic->cnt_offset;
    } else {
        const vk_cmd_draw_indexed_indirect_t *ic = (const vk_cmd_draw_indexed_indirect_t *)sh;
        dcnt = ic->draw_count; stride = ic->stride ? ic->stride : (is_idx ? 20u : 16u);
        bslot_r = ic->buf_slot; bgen_r = ic->buf_gen; boff_r = ic->byte_offset;
    }
    if (dcnt == 0u || (is_idx && sim->ib_slot == 0u)) {
        (void)ps_push_fan_draw(ps, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return;
    }
    uint32_t idx_kind = ps_fan_idx_kind(sim, is_idx);
    uint64_t clamp_bytes64 = is_cnt ? (((uint64_t)dcnt * (uint64_t)stride + 15ull) & ~15ull) : 0ull;
    uint64_t dind_bytes64  = ((uint64_t)dcnt * 20ull + 15ull) & ~15ull;
    if (clamp_bytes64 + dind_bytes64 >= (uint64_t)VK_INT_IND_SCRATCH_BYTES) {
        (void)ps_push_fan_draw(ps, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return;
    }
    uint32_t max_tris = ps_fan_ind_max_tris(ps, sim, is_idx, idx_kind, dcnt,
                                            (uint32_t)(clamp_bytes64 + dind_bytes64));
    uint64_t out_b = (uint64_t)vk_topo_expand_out_verts(sim->vk_topo) * 4ull;
    uint64_t total_bytes64 = clamp_bytes64 + dind_bytes64 + (uint64_t)dcnt * (uint64_t)max_tris * out_b;
    if (max_tris == 0u || total_bytes64 > (uint64_t)VK_INT_IND_SCRATCH_BYTES) {
        (void)ps_push_fan_draw(ps, 0xFFFFFFFFu, 0xFFFFFFFFu);
        return;
    }
    ps_ensure_fan_ib_booted(ps);
    uint32_t alloc_bytes = (uint32_t)((total_bytes64 + 15ull) & ~15ull);
    uint32_t base_off    = (ps->ind_scratch_off + 15u) & ~15u;
    if ((uint64_t)base_off + (uint64_t)alloc_bytes > (uint64_t)VK_INT_IND_SCRATCH_BYTES) base_off = 0u;
    ps->ind_scratch_off = base_off + alloc_bytes;

    bs_buf_id sbuf = p_vk_kit_buffer_buf_resolve_internal(ps->d.mm, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t ind_slot = bslot_r, ind_gen = bgen_r, ind_boff = 0u;
    bs_buf_id ind_buf = ps_resolve_buf(ps, bslot_r, bgen_r, &ind_boff);
    uint32_t ind_off = boff_r + ind_boff;
    if (is_cnt) {
        if (!ps->ind_clamp_booted) {
            ps->ind_clamp_booted = 1u;
            uint32_t dummy = 0u;
            if (ps->d.submit_async) ps->d.submit_async(ps->d.cb_ctx, ps->d.job_boot_ind_clamp, &dummy, 4u);
        }
        uint32_t cboff = 0u;
        bs_buf_id cbuf = ps_resolve_buf(ps, cslot_r, cgen_r, &cboff);
        ps_set_buf_arg(ps, 19u, ind_buf, ind_off, ind_slot, ind_gen);
        ps_set_buf_arg(ps, 20u, cbuf, coff_r + cboff, cslot_r, cgen_r);
        ps_set_buf_arg(ps, 21u, sbuf, base_off, VK_INT_IND_SCRATCH_BUF, 1u);
        uint32_t cpc[4] = { dcnt, stride >> 2, 0u, 0u };
        ps_inline_bytes(ps, 22u, cpc, (uint32_t)sizeof(cpc));
        bs_core_dispatch_t cdp = { VK_INT_IND_CLAMP_CPSO, 1u, (dcnt + 31u) / 32u, 1u, 1u, 32u, 1u, 1u };
        ps_dispatch(ps, &cdp);
        if (ps->d.rg) ps->d.frame->emit_stage_barrier(ps->d.rg, ps_enc(ps), BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_DISPATCH_BIT);
        ind_buf = sbuf; ind_slot = VK_INT_IND_SCRATCH_BUF; ind_gen = 1u; ind_off = base_off;
    }
    uint32_t dst_ind_off = base_off + (uint32_t)clamp_bytes64;
    uint32_t dst_ib_off  = dst_ind_off + (uint32_t)dind_bytes64;
    if (!ps_push_fan_draw(ps, dst_ib_off, dst_ind_off)) return;

    bs_buf_id ib_buf  = is_idx ? sim->ib_buf  : sbuf;
    uint32_t  ib_slot = is_idx ? sim->ib_slot : VK_INT_IND_SCRATCH_BUF;
    uint32_t  ib_gen  = is_idx ? sim->ib_gen  : 1u;
    uint32_t  ib_aln  = is_idx ? (sim->ib_off & ~15u) : 0u;
    uint32_t  ib_sub  = is_idx ? (sim->ib_off & 15u)  : 0u;
    uint32_t  ind_aln = ind_off & ~15u;
    uint32_t  ind_sub = ind_off & 15u;
    ps_set_buf_arg(ps, 19u, ib_buf, ib_aln, ib_slot, ib_gen);
    ps_set_buf_arg(ps, 20u, ind_buf, ind_aln, ind_slot, ind_gen);
    ps_set_buf_arg(ps, 21u, sbuf, dst_ind_off, VK_INT_IND_SCRATCH_BUF, 1u);
    uint32_t pc[8] = {
        dcnt, stride, idx_kind, ib_sub, max_tris,
        ((is_idx && sim->prim_restart) ? 1u : 0u) | (((uint32_t)sim->vk_topo & 15u) << 4),
        (uint32_t)(dind_bytes64 >> 2), ind_sub
    };
    ps_inline_bytes(ps, 22u, pc, (uint32_t)sizeof(pc));
    bs_core_dispatch_t dp = { VK_INT_FAN_IND_CPSO, 1u, (dcnt + 31u) / 32u, 1u, 1u, 32u, 1u, 1u };
    ps_dispatch(ps, &dp);
    out->pass_has_prescan_comp = 1;
    out->pass_has_tex_hazard   = 1;
    ps_restore_clobbered_vbs(ps, in->gfx, rc, VK_PS_CLOBBER_ALL_VBS);
}

/* ============================================================================
 * Public API
 * ============================================================================ */

vk_pass_prescan_t *vk_pass_prescan_create(const vk_pass_prescan_deps_t *deps) {
    if (!deps) return NULL;
    vk_pass_prescan_t *ps = (vk_pass_prescan_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*ps));
    if (!ps) return NULL;
    ps->d = *deps;
    return ps;
}

void vk_pass_prescan_destroy(vk_pass_prescan_t *ps) {
    if (!ps) return;
    bs_mem_host_free(NULL, ps->pass_ind_offs);
    bs_mem_host_free(NULL, ps->pass_fan_draws);
    bs_mem_host_free(NULL, (void *)ps->pre_binds);
    bs_mem_host_free(NULL, ps);
}

int vk_pass_prescan_next_ind_off(vk_pass_prescan_t *ps, uint32_t *out_off) {
    if (!ps || !ps->pass_ind_offs || ps->pass_ind_cur >= ps->pass_ind_cnt) return 0;
    uint32_t v = ps->pass_ind_offs[ps->pass_ind_cur++];
    if (out_off) *out_off = v;
    return 1;
}

int vk_pass_prescan_next_u8_off(vk_pass_prescan_t *ps, uint32_t *out_off) {
    if (!ps || ps->pass_u8_cur >= ps->pass_u8_cnt) return 0;
    uint32_t v = ps->pass_u8_offs[ps->pass_u8_cur++];
    if (out_off) *out_off = v;
    return 1;
}

int vk_pass_prescan_next_fan_draw(vk_pass_prescan_t *ps, uint32_t *out_ib_off, uint32_t *out_ind_off) {
    if (!ps || !ps->pass_fan_draws || ps->pass_fan_cur >= ps->pass_fan_cnt) return 0;
    ps_fan_entry_t e = ps->pass_fan_draws[ps->pass_fan_cur++];
    if (out_ib_off)  *out_ib_off  = e.ib_off;
    if (out_ind_off) *out_ind_off = e.ind_off;
    return 1;
}

uint32_t vk_pass_prescan_next_tess_ind_off(vk_pass_prescan_t *ps) {
    if (!ps || ps->pass_tess_ind_cur >= ps->pass_tess_ind_cnt) return 0xFFFFFFFFu;
    return ps->pass_tess_ind_offs[ps->pass_tess_ind_cur++];
}

uint32_t vk_pass_prescan_dispatch_tess_ind_now(vk_pass_prescan_t *ps,
                                               const vk_gfx_state_t *gfx,
                                               const vk_cmd_hdr_t *sh,
                                               uint32_t db_bits,
                                               uint32_t xfb_flags,
                                               uint64_t xfb_ctrl_addr) {
    if (!ps || !gfx || !sh) return 0xFFFFFFFFu;
    return ps_emit_tess_ind_compute(ps, gfx, sh, gfx->cur_is_tess, gfx->cur_patch_cp,
                                    gfx->cur_vk_topo, gfx->cur_tess_obj_z, gfx->ib_is_u32,
                                    gfx->cur_vp_neg, db_bits, xfb_flags, xfb_ctrl_addr, NULL);
}

static void ps_init_scan_state(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                               vk_pass_scan_result_t *out, ps_sim_state_t *sim) {
    const vk_gfx_state_t *g = in->gfx;
    uint32_t vw = in->vw, vh = in->vh;
    out->pass_uses_depth_test = (in->post_clr_mask & 6u) ? 1 : 0;
    out->pass_writes_depth    = (in->post_clr_mask & 6u) ? 1 : 0;
    out->pass_has_tex_hazard  = vk_pass_hazards_is_global_dirty(ps->d.hazards);
    out->saw_any_draw         = (in->post_clr_mask != 0u) ? 1 : 0;
    out->fb_rect_valid        = (in->post_clr_mask == 0u) ? 1u : 0u;
    out->fb_rect_any          = 0u;

    out->dcopy_vgpso = g->cur_vgpso_id;
    out->dcopy_ds0   = g->cur_bound_ds[0];
    uint32_t init_dyn[32];
    uint32_t init_dyn_len = p_vk_descriptors_save_dyn_offsets(ps->d.desc, init_dyn);
    out->dcopy_dyn0     = (init_dyn_len > 0u) ? init_dyn[0] : 0u;
    out->dcopy_has_dyn0 = (init_dyn_len > 0u) ? 1 : 0;
    for (uint32_t si = 0u; si < 4u; si++) out->cc_ds[si] = g->cur_bound_ds[si];
    out->cc_dyn_cnt = (init_dyn_len <= 8u) ? init_dyn_len : 8u;
    if (out->cc_dyn_cnt > 0u) bs_mem_copy(NULL, out->cc_dyn, sizeof(out->cc_dyn), init_dyn, (uint64_t)out->cc_dyn_cnt * sizeof(uint32_t));
    out->cc_vb0_vbuf = g->cur_vb_valid[0] ? g->cur_vb0_vbuf : 0u;
    out->cc_vb0_off  = g->cur_vb_valid[0] ? g->cur_vb0_voff : 0u;
    out->cc_ib_vbuf  = g->ib_vbuf;
    out->cc_ib_off   = g->ib_rel_off;
    out->cc_ib_u32   = g->ib_is_u32;
    out->dcopy_vp_x  = g->vp_set ? g->vps[0].x : 0.0f;
    out->dcopy_vp_y  = g->vp_set ? (g->cur_vp_neg ? (g->vps[0].y + g->vps[0].h) : g->vps[0].y) : 0.0f;
    out->dcopy_vp_w  = g->vp_set ? g->vps[0].w : (float)vw;
    out->dcopy_vp_h  = g->vp_set ? (g->cur_vp_neg ? -g->vps[0].h : g->vps[0].h) : (float)vh;
    out->dcopy_sc_x  = g->sc_set ? (int32_t)g->scs[0].x : 0;
    out->dcopy_sc_y  = g->sc_set ? (int32_t)g->scs[0].y : 0;
    out->dcopy_sc_w  = g->sc_set ? g->scs[0].w : vw;
    out->dcopy_sc_h  = g->sc_set ? g->scs[0].h : vh;

    sim->pso       = g->cur_pso_slot;
    sim->vgpso     = g->cur_vgpso_id;
    sim->pso_flags = p_vk_gfx_pipes_phys_flags(ps->d.pso, sim->pso);
    sim->ib_base_off = (BS_BUF_ID_IS_VALID(g->ib_buf) && g->ib_byte_offset >= g->ib_rel_off)
        ? (g->ib_byte_offset - g->ib_rel_off) : 0u;
    sim->has_cur_hg = (sim->vgpso != 0u)
        ? (uint8_t)p_vk_gfx_pipes_get_scan_info(ps->d.pso, sim->vgpso, &sim->cur_hg) : 0u;
    sim->prim_type = g->cur_prim_type;
    sim->vk_topo   = g->cur_vk_topo;
    sim->is_tess    = g->cur_is_tess;
    sim->patch_cp   = g->cur_patch_cp;
    sim->tess_obj_z = g->cur_tess_obj_z;
    sim->vp_neg     = g->cur_vp_neg;
    sim->ib_buf       = g->ib_buf;
    sim->ib_slot      = g->ib_slot;
    sim->ib_gen       = g->ib_gen;
    sim->ib_off       = g->ib_byte_offset;
    sim->ib_u32       = g->ib_is_u32;
    sim->ib_vbuf      = g->ib_vbuf;
    sim->ib_rel_off   = g->ib_rel_off;
    sim->ib_byte_size = g->ib_byte_size;
    sim->ib_is_u8     = g->ib_is_u8;
    sim->prim_restart       = g->cur_prim_restart;
    sim->line_raster_mode   = g->cur_line_raster_mode;
    sim->sample_locs_enable = g->cur_sl_enable;
    sim->dtest     = g->cur_depth_test;
    sim->dwrite    = g->cur_depth_write;
    sim->dop       = g->cur_depth_op;
    sim->dbounds   = g->cur_depth_bounds_en;
    sim->stencil   = (g->cur_ds_base_slot != 0u) ? 1u : 0u;
    sim->vb0_fs    = 0u;
    sim->saw_ind_barrier = 0u;
    sim->saw_user_draw   = 0u;
    sim->fused_next_rem  = p_vk_renderpass_active_fused_span(ps->d.rp);
    if (g->cur_vb_valid[0] && ps->d.mm && g->cur_vb0_voff == 0u && g->cur_vb0_vbuf != 0u) {
        vk_mem_vbuf_info_t vbi;
        if (p_vk_kit_buffer_vbuf_get_info(ps->d.mm, g->cur_vb0_vbuf, &vbi) &&
            (vbi.flags & VK_MEM_VBUF_FLAG_FULLSCREEN_TRI) != 0u) {
            sim->vb0_fs = 1u;
        }
    }
    sim->vp_full = (!g->vp_set) || (g->vp_count <= 1u &&
                                    vk_viewport_covers_extent(g->vps[0].x, g->vps[0].y, g->vps[0].w, g->vps[0].h, vw, vh));
    sim->sc_full = (!g->sc_set) || (g->sc_count <= 1u && g->scs[0].x == 0u && g->scs[0].y == 0u &&
                                    g->scs[0].w >= vw && g->scs[0].h >= vh);
    if (g->sc_set && g->sc_count <= 1u) {
        sim->cur_sc_valid = 1u;
        sim->cur_sc_x     = (int32_t)g->scs[0].x;
        sim->cur_sc_y     = (int32_t)g->scs[0].y;
        sim->cur_sc_w     = g->scs[0].w;
        sim->cur_sc_h     = g->scs[0].h;
    } else {
        sim->cur_sc_valid = 0u;
        sim->cur_sc_x     = 0;
        sim->cur_sc_y     = 0;
        sim->cur_sc_w     = 0u;
        sim->cur_sc_h     = 0u;
    }
}

static void ps_union_draw_scissor(const ps_sim_state_t *sim, uint32_t vw, uint32_t vh,
                                  vk_pass_scan_result_t *out) {
    if (!out->fb_rect_valid) return;
    if (!sim->cur_sc_valid || vw == 0u || vh == 0u) {
        out->fb_rect_valid = 0u;
        return;
    }
    int64_t x0 = (int64_t)sim->cur_sc_x;
    int64_t y0 = (int64_t)sim->cur_sc_y;
    int64_t x1 = x0 + (int64_t)sim->cur_sc_w;
    int64_t y1 = y0 + (int64_t)sim->cur_sc_h;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int64_t)vw) x1 = (int64_t)vw;
    if (y1 > (int64_t)vh) y1 = (int64_t)vh;
    if (x1 <= x0 || y1 <= y0) return;
    uint32_t ux0 = (uint32_t)x0, uy0 = (uint32_t)y0;
    uint32_t ux1 = (uint32_t)x1, uy1 = (uint32_t)y1;
    if (!out->fb_rect_any) {
        out->fb_rect_x0  = ux0;
        out->fb_rect_y0  = uy0;
        out->fb_rect_x1  = ux1;
        out->fb_rect_y1  = uy1;
        out->fb_rect_any = 1u;
    } else {
        if (ux0 < out->fb_rect_x0) out->fb_rect_x0 = ux0;
        if (uy0 < out->fb_rect_y0) out->fb_rect_y0 = uy0;
        if (ux1 > out->fb_rect_x1) out->fb_rect_x1 = ux1;
        if (uy1 > out->fb_rect_y1) out->fb_rect_y1 = uy1;
    }
}

static void ps_record_pre_bind(vk_pass_prescan_t *ps, const vk_cmd_hdr_t *sh,
                               ps_replay_ctx_t *rc) {
    if (sh->op == VK_CMD_BIND_VB || sh->op == VK_CMD_BIND_DS_HOST || sh->op == VK_CMD_PUSH_CONST) {
        (void)ps_push_pre_bind(ps, rc, sh);
    } else if (sh->op == VK_CMD_BIND_PIPE) {
        const vk_cmd_bind_pipe_t *bp_cmd = (const vk_cmd_bind_pipe_t *)sh;
        uint32_t phys = !bp_cmd->is_compute ? p_vk_gfx_pipes_get_phys_slot(ps->d.pso, bp_cmd->pso_slot) : 0u;
        if (phys > 0u && (p_vk_gfx_pipes_phys_flags(ps->d.pso, phys) & VK_PSO_PHYS_FLAG_HAS_SPEC_UBO)) {
            (void)ps_push_pre_bind(ps, rc, sh);
        }
    }
}

static void ps_apply_bind_ds(const vk_pass_prescan_t *ps, const vk_cmd_bind_ds_host_t *dh,
                             uint32_t cmd_size, int in_first_pass,
                             const ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    uint32_t sid_tmp = 0u, sc = 0u, dc_tmp = 0u;
    const uint32_t *sids = NULL, *doffs = NULL;
    p_vk_descriptors_unpack_bind_ds(dh, cmd_size, &sid_tmp, &sids, &sc, &doffs, &dc_tmp);
    if (!in_first_pass) return;
    if (!out->saw_any_draw) {
        for (uint32_t si = 0u; si < sc; si++) {
            uint32_t sidx = (uint32_t)dh->set_idx + si;
            if (sidx == 0u) out->dcopy_ds0 = sids[si];
            if (sidx < 4u)  out->cc_ds[sidx] = sids[si];
        }
        if (dc_tmp > 0u && doffs) {
            out->dcopy_dyn0     = doffs[0];
            out->dcopy_has_dyn0 = 1;
            out->cc_dyn_cnt     = (dc_tmp <= 8u) ? dc_tmp : 8u;
            bs_mem_copy(NULL, out->cc_dyn, sizeof(out->cc_dyn), doffs, (uint64_t)out->cc_dyn_cnt * sizeof(uint32_t));
        }
    }
    for (uint32_t si = 0u; si < sc; si++) {
        uint32_t sidx = (uint32_t)dh->set_idx + si;
        uint32_t did  = sids[si];
        if (sidx < 8u && !sim->saw_user_draw) out->sim_ds_override_mask |= (1u << sidx);
        vk_pass_hazards_mark_ds_reads(ps->d.hazards, &out->pass_read_tex, did);
        int is_bl = p_vk_descriptors_ds_is_bindless(ps->d.desc, did);
        if (is_bl) out->pass_reads_unknown_tex = 1;
        if (!out->pass_has_tex_hazard &&
            (is_bl || vk_pass_hazards_ds_has_dirty_tex(ps->d.hazards, did))) {
            out->pass_has_tex_hazard = 1;
        }
    }
}

static void ps_apply_bind_pipe(const vk_pass_prescan_t *ps, const vk_cmd_bind_pipe_t *bp_cmd,
                               int in_first_pass, int in_sub_pass, uint32_t vw, uint32_t vh,
                               ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    if (bp_cmd->is_compute) return;
    vk_gpso_scan_info_t hg;
    if (in_sub_pass && sim->has_cur_hg && bp_cmd->pso_slot == sim->vgpso) {
        hg = sim->cur_hg;
    } else if (!p_vk_gfx_pipes_get_scan_info(ps->d.pso, bp_cmd->pso_slot, &hg)) {
        if (in_sub_pass) {
            sim->dtest = 1u; sim->dwrite = 1u; sim->dbounds = 1u; sim->cur_sc_valid = 0u;
            sim->vgpso = bp_cmd->pso_slot; sim->has_cur_hg = 0u;
        }
        return;
    }
    uint32_t new_pso = hg.phys_slot ? hg.phys_slot : 0xFFFFu;
    if (new_pso != sim->pso) {
        sim->pso       = new_pso;
        sim->pso_flags = p_vk_gfx_pipes_phys_flags(ps->d.pso, new_pso);
    }
    if (!(hg.dyn_state_mask & VK_WIRE_DYN_PRIMITIVE_TOPOLOGY)) {
        sim->prim_type = hg.prim_type;
        sim->vk_topo   = hg.vk_topo;
    }
    sim->is_tess    = hg.is_tess;
    sim->patch_cp   = hg.patch_cp;
    sim->tess_obj_z = hg.tess_obj_z;
    if (!(hg.dyn_state_mask & VK_WIRE_DYN_STENCIL_TEST_ENABLE)) sim->stencil = hg.has_stencil ? 1u : 0u;
    if (!(hg.dyn_state_mask & VK_WIRE_DYN_DEPTH_TEST_ENABLE))   sim->dtest   = hg.depth_test;
    if (!(hg.dyn_state_mask & VK_WIRE_DYN_DEPTH_WRITE_ENABLE))  sim->dwrite  = hg.depth_write;
    if (!(hg.dyn_state_mask & VK_WIRE_DYN_DEPTH_BOUNDS_ENABLE)) sim->dbounds = hg.depth_bounds_en;
    if (!(hg.dyn_state_mask & VK_WIRE_DYN_PRIM_RESTART_ENABLE)) {
        sim->prim_restart = hg.prim_restart_enable;
    }
    sim->line_raster_mode   = hg.line_raster_mode;
    sim->sample_locs_enable = hg.sample_locs_enable;
    if (in_sub_pass) {
        sim->vgpso      = bp_cmd->pso_slot;
        sim->cur_hg     = hg;
        sim->has_cur_hg = 1u;
        if (!(hg.dyn_state_mask & VK_WIRE_DYN_DEPTH_COMPARE_OP)) sim->dop = hg.depth_op;
        if (in_first_pass && !out->saw_any_draw) out->dcopy_vgpso = bp_cmd->pso_slot;
    }
    if (hg.has_static_vp) {
        uint32_t vp_neg = 0u;
        vk_normalize_viewport_y(hg.vp0.y, hg.vp0.h, NULL, NULL, &vp_neg);
        sim->vp_neg  = (uint8_t)vp_neg;
        sim->vp_full = (hg.vp_count <= 1u) &&
                       vk_viewport_covers_extent(hg.vp0.x, hg.vp0.y, hg.vp0.w, hg.vp0.h, vw, vh);
        if (in_sub_pass && in_first_pass && !out->saw_any_draw) {
            out->dcopy_vp_x = hg.vp0.x; out->dcopy_vp_y = hg.vp0.y;
            out->dcopy_vp_w = hg.vp0.w; out->dcopy_vp_h = hg.vp0.h;
        }
    } else if (hg.vp_count > 1u) {
        sim->vp_full = 0;
    }
    if (hg.has_static_sc) {
        sim->sc_full = (hg.sc_count <= 1u && hg.sc0.x == 0u && hg.sc0.y == 0u &&
                        hg.sc0.w >= vw && hg.sc0.h >= vh);
        if (hg.sc_count <= 1u) {
            sim->cur_sc_valid = 1u;
            sim->cur_sc_x     = (int32_t)hg.sc0.x;
            sim->cur_sc_y     = (int32_t)hg.sc0.y;
            sim->cur_sc_w     = hg.sc0.w;
            sim->cur_sc_h     = hg.sc0.h;
        } else {
            sim->cur_sc_valid = 0u;
        }
        if (in_sub_pass && in_first_pass && !out->saw_any_draw) {
            out->dcopy_sc_x = (int32_t)hg.sc0.x; out->dcopy_sc_y = (int32_t)hg.sc0.y;
            out->dcopy_sc_w = hg.sc0.w; out->dcopy_sc_h = hg.sc0.h;
        }
    } else if (hg.sc_count > 1u) {
        sim->sc_full      = 0;
        sim->cur_sc_valid = 0u;
    }
}

static void ps_apply_dyn_state(const vk_cmd_set_dyn_state_t *ds_cmd, int in_sub_pass,
                               ps_sim_state_t *sim) {
    if (ds_cmd->mask & VK_DYN_DEPTH_TEST_BIT)      sim->dtest   = ds_cmd->depth_test ? 1u : 0u;
    if (ds_cmd->mask & VK_DYN_DEPTH_WRITE_BIT)     sim->dwrite  = ds_cmd->depth_write ? 1u : 0u;
    if (in_sub_pass && (ds_cmd->mask & VK_DYN_DEPTH_OP_BIT)) sim->dop = ds_cmd->depth_op;
    if (ds_cmd->mask & VK_DYN_DEPTH_BOUNDS_EN_BIT) sim->dbounds = ds_cmd->depth_bounds_enable ? 1u : 0u;
    if (ds_cmd->mask & VK_DYN_STENCIL_ENABLE_BIT)  sim->stencil = ds_cmd->stencil_enable ? 1u : 0u;
    if (ds_cmd->mask & (VK_DYN_STENCIL_CMP_MASK_BIT | VK_DYN_STENCIL_WR_MASK_BIT)) sim->stencil = 1u;
    if (ds_cmd->mask & VK_DYN_PRIM_TYPE_BIT) {
        uint32_t pt = vk_map_topology_to_core(ds_cmd->prim_type);
        if (pt != 0xFFFFFFFFu) {
            sim->prim_type = pt;
            sim->vk_topo   = (uint8_t)(ds_cmd->prim_type & 0xFFu);
        }
    }
    if (ds_cmd->mask & VK_DYN_PRIM_RESTART_BIT) sim->prim_restart = ds_cmd->prim_restart_enable ? 1u : 0u;
}

static void ps_apply_bind_ib(const vk_pass_prescan_t *ps, const vk_cmd_bind_ib_t *ibc,
                             int in_first_pass, ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    uint32_t ib_boff = sim->ib_base_off;
    if (ibc->slot != sim->ib_slot || ibc->gen != sim->ib_gen || !BS_BUF_ID_IS_VALID(sim->ib_buf)) {
        ib_boff = 0u;
        sim->ib_buf      = ps_resolve_buf(ps, ibc->slot, ibc->gen, &ib_boff);
        sim->ib_slot     = ibc->slot;
        sim->ib_gen      = ibc->gen;
        sim->ib_base_off = ib_boff;
    }
    sim->ib_off       = ibc->byte_offset + ib_boff;
    sim->ib_u32       = (ibc->index_type == 1u) ? 1u : 0u;
    sim->ib_vbuf      = ibc->slot;
    sim->ib_rel_off   = ibc->byte_offset;
    sim->ib_byte_size = ibc->byte_size;
    sim->ib_is_u8     = (ibc->index_type == 1000265000u) ? 1u : 0u;
    if (in_first_pass && !out->saw_any_draw) {
        out->cc_ib_vbuf = ibc->slot;
        out->cc_ib_off  = ibc->byte_offset;
        out->cc_ib_u32  = sim->ib_u32;
    }
}

static void ps_apply_viewport(const vk_cmd_viewport_t *vp_cmd, int in_first_pass,
                              uint32_t vw, uint32_t vh,
                              ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    uint32_t first = vp_cmd->first_vp & ~VK_WIRE_VP_EXACT_COUNT_BIT;
    if (first != 0u || vp_cmd->vp_count > 1u) {
        sim->vp_full      = 0;
        sim->cur_sc_valid = 0u;
        if (in_first_pass) out->dcopy_draws = 99u;
        return;
    }
    uint32_t vp_neg = 0u;
    vk_normalize_viewport_y(vp_cmd->y, vp_cmd->h_vp, NULL, NULL, &vp_neg);
    sim->vp_neg  = (uint8_t)vp_neg;
    sim->vp_full = vk_viewport_covers_extent(vp_cmd->x, vp_cmd->y, vp_cmd->w, vp_cmd->h_vp, vw, vh);
    if (in_first_pass && !out->saw_any_draw) {
        out->dcopy_vp_x = vp_cmd->x; out->dcopy_vp_y = vp_cmd->y;
        out->dcopy_vp_w = vp_cmd->w; out->dcopy_vp_h = vp_cmd->h_vp;
    }
    if (vp_cmd->sc_w > 0u && vp_cmd->sc_h > 0u) {
        sim->sc_full      = (vp_cmd->sc_x == 0u && vp_cmd->sc_y == 0u &&
                             vp_cmd->sc_w >= vw && vp_cmd->sc_h >= vh);
        sim->cur_sc_valid = 1u;
        sim->cur_sc_x     = (int32_t)vp_cmd->sc_x;
        sim->cur_sc_y     = (int32_t)vp_cmd->sc_y;
        sim->cur_sc_w     = vp_cmd->sc_w;
        sim->cur_sc_h     = vp_cmd->sc_h;
        if (in_first_pass && !out->saw_any_draw) {
            out->dcopy_sc_x = (int32_t)vp_cmd->sc_x; out->dcopy_sc_y = (int32_t)vp_cmd->sc_y;
            out->dcopy_sc_w = vp_cmd->sc_w; out->dcopy_sc_h = vp_cmd->sc_h;
        }
    }
}

static void ps_apply_scissor(const vk_cmd_scissor_t *sc_cmd, int in_first_pass,
                             uint32_t vw, uint32_t vh,
                             ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    uint32_t first = sc_cmd->first_sc & ~VK_WIRE_VP_EXACT_COUNT_BIT;
    if (first != 0u || sc_cmd->sc_count > 1u) {
        sim->sc_full      = 0;
        sim->cur_sc_valid = 0u;
        if (in_first_pass) out->dcopy_draws = 99u;
        return;
    }
    sim->sc_full      = (sc_cmd->x == 0 && sc_cmd->y == 0 && sc_cmd->w >= vw && sc_cmd->h_sc >= vh);
    sim->cur_sc_valid = 1u;
    sim->cur_sc_x     = (int32_t)sc_cmd->x;
    sim->cur_sc_y     = (int32_t)sc_cmd->y;
    sim->cur_sc_w     = sc_cmd->w;
    sim->cur_sc_h     = sc_cmd->h_sc;
    if (in_first_pass && !out->saw_any_draw) {
        out->dcopy_sc_x = (int32_t)sc_cmd->x; out->dcopy_sc_y = (int32_t)sc_cmd->y;
        out->dcopy_sc_w = sc_cmd->w; out->dcopy_sc_h = sc_cmd->h_sc;
    }
}

static void ps_check_first_draw_fullscreen(const vk_pass_prescan_in_t *in, const vk_cmd_hdr_t *sh,
                                           const ps_sim_state_t *sim, int has_hg,
                                           const vk_gpso_scan_info_t *hg, uint32_t pflags,
                                           vk_pass_scan_result_t *out) {
    int stencil_cannot_reject = (in->c->depth_slot == 0u || !sim->stencil);
    if (!stencil_cannot_reject || !sim->vp_full || !sim->sc_full) return;
    int depth_cannot_reject = (in->c->depth_slot == 0u || ((!sim->dtest || sim->dop == 7u) && !sim->dbounds));
    int is_op_full = has_hg ? (hg->opaque_full != 0u)
                            : ((pflags & VK_PSO_PHYS_FLAG_OPAQUE_FULL) != 0u);
    int fs_disc = has_hg ? (hg->fs_has_discard != 0u) : 0;
    if (!depth_cannot_reject || !is_op_full || fs_disc || sim->is_tess || vk_topo_needs_ib_expand(sim->vk_topo)) return;
    uint32_t vcnt = 0u;
    if (sh->op == VK_CMD_DRAW) {
        vcnt = ((const vk_cmd_draw_t *)sh)->vertex_count;
        if (vcnt == 3u || vcnt == 4u || vcnt == 6u) out->first_draw_opaque_full = 1;
    } else if (sh->op == VK_CMD_DRAW_INDEXED) {
        vcnt = ((const vk_cmd_draw_indexed_t *)sh)->index_count;
        if (vcnt == 3u || vcnt == 6u) out->first_draw_opaque_full = 1;
    }
    if (vcnt == 3u && sim->vb0_fs && has_hg && hg->vs_ndc_passthrough) {
        out->first_draw_proven_fs_load = 1;
        out->first_draw_opaque_all     = (hg->opaque_all_atts != 0u) ? 1 : 0;
    }
}

static void ps_apply_draw_cmd(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                              const vk_cmd_hdr_t *sh, int in_first_pass,
                              ps_sim_state_t *sim, ps_replay_ctx_t *rc,
                              int *saw_non_ind_draw, vk_pass_scan_result_t *out) {
    if (in_first_pass) {
        out->dcopy_draws++;
        if (out->dcopy_draws == 1u && !sim->is_tess && !vk_topo_needs_ib_expand(sim->vk_topo)) {
            if (sh->op == VK_CMD_DRAW) {
                const vk_cmd_draw_t *dc = (const vk_cmd_draw_t *)sh;
                if ((dc->vertex_count == 3u || dc->vertex_count == 4u || dc->vertex_count == 6u) &&
                    dc->instance_count == 1u) {
                    out->dcopy_draw_ok = 1; out->cc_draw_is_idx = 0;
                    out->cc_draw_cnt = dc->vertex_count; out->cc_first_vtx = dc->first_vertex;
                }
            } else if (sh->op == VK_CMD_DRAW_INDEXED &&
                       vk_ib_widen_kind(sim->ib_is_u8, sim->ib_u32, sim->is_tess, sim->vk_topo, sim->prim_restart) == 0u) {
                const vk_cmd_draw_indexed_t *dc = (const vk_cmd_draw_indexed_t *)sh;
                if ((dc->index_count == 3u || dc->index_count == 6u) && dc->instance_count == 1u) {
                    out->dcopy_draw_ok = 1; out->cc_draw_is_idx = 1;
                    out->cc_draw_cnt = dc->index_count; out->cc_first_idx = dc->first_index;
                    out->cc_vtx_off = dc->vertex_offset;
                }
            }
        }
    }

    int has_hg_cur = (int)sim->has_cur_hg;
    const vk_gpso_scan_info_t *hg_cur_ptr = &sim->cur_hg;
    uint32_t sim_pflags = sim->pso_flags;
    if (in_first_pass && !out->saw_any_draw) {
        ps_check_first_draw_fullscreen(in, sh, sim, has_hg_cur, hg_cur_ptr, sim_pflags, out);
    }
    if (in_first_pass) {
        out->saw_any_draw = 1;
        sim->saw_user_draw = 1u;
        ps_union_draw_scissor(sim, in->vw, in->vh, out);
        out->pass_bres_mask |= (sim->line_raster_mode == 2u) ? 1u : 2u;
        if (sim->sample_locs_enable) out->pass_has_sample_locs = 1u;
        out->pass_used_set_mask = has_hg_cur
            ? (out->pass_used_set_mask | (uint32_t)hg_cur_ptr->used_set_mask) : 0xFFu;
        if (sh->op == VK_CMD_DRAW || sh->op == VK_CMD_DRAW_INDEXED) {
            *saw_non_ind_draw = 1;
        } else {
            out->pass_has_tex_hazard = 1;
        }
        if (sim_pflags & VK_PSO_PHYS_FLAG_HAS_SIDE_EFFECTS) {
            out->pass_has_tex_hazard   = 1;
            out->pass_has_side_effects = 1;
        }
    }
    if (sim->dtest || sim->stencil || sim->dbounds) out->pass_uses_depth_test = 1;
    if (sim->dwrite || sim->stencil) out->pass_writes_depth    = 1;

    if (!in_first_pass) return;
    int is_fan = (!sim->is_tess && vk_topo_needs_ib_expand(sim->vk_topo));
    if (is_fan && (sh->op == VK_CMD_DRAW || sh->op == VK_CMD_DRAW_INDEXED)) {
        ps_dispatch_fan_direct(ps, in, sh, sim, rc, out);
        return;
    }
    uint32_t widen = vk_ib_widen_kind(sim->ib_is_u8, sim->ib_u32, sim->is_tess, sim->vk_topo, sim->prim_restart);
    if (widen != 0u && sim->ib_slot != 0u && !is_fan &&
        (sh->op == VK_CMD_DRAW_INDEXED ||
         sh->op == VK_CMD_DRAW_INDEXED_INDIRECT ||
         sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT) &&
        ps->pass_u8_cnt < 512u) {
        ps_dispatch_u8_ib_widen(ps, in, sh, sim, widen, rc, out);
    }
    int is_ind_any = (sh->op == VK_CMD_DRAW_INDIRECT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT ||
                      sh->op == VK_CMD_DRAW_INDIRECT_COUNT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT ||
                      sh->op == VK_CMD_DRAW_MESH_TASKS_INDIRECT || sh->op == VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT);
    if (is_ind_any) out->pass_ind_total++;
    if (is_fan &&
        (sh->op == VK_CMD_DRAW_INDIRECT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT ||
         sh->op == VK_CMD_DRAW_INDIRECT_COUNT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT)) {
        ps_dispatch_fan_indirect(ps, in, sh, sim, rc, out);
    } else if (sim->is_tess &&
        (sh->op == VK_CMD_DRAW_INDIRECT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT ||
         sh->op == VK_CMD_DRAW_INDIRECT_COUNT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT) &&
        ps->pass_tess_ind_cnt < 64u) {
        ps_dispatch_tess_indirect(ps, in, sh, sim, rc, out);
    } else if ((sh->op == VK_CMD_DRAW_INDIRECT_COUNT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT ||
                sh->op == VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT) &&
               ps->pass_ind_cnt < VK_PS_MAX_IND_OFFS) {
        ps_dispatch_indirect_count(ps, in, sh, sim, has_hg_cur, hg_cur_ptr, sim_pflags,
                                   *saw_non_ind_draw, rc, out);
    } else if (!in->mrt_sup_valid && !sim->saw_ind_barrier &&
               (sh->op == VK_CMD_DRAW_INDIRECT || sh->op == VK_CMD_DRAW_INDEXED_INDIRECT)) {
        ps_dispatch_indirect_raw(ps, in, sh, sim, has_hg_cur, hg_cur_ptr, sim_pflags,
                                 *saw_non_ind_draw, rc, &out->pass_ind_prepassed);
    }
}

static int ps_scan_in_pass_cmd(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                               const vk_cmd_hdr_t *sh, uint32_t scan, int in_first_pass,
                               ps_sim_state_t *sim, ps_replay_ctx_t *rc,
                               int *saw_non_ind_draw, vk_pass_scan_result_t *out, uint32_t depth);

static void ps_apply_bind_vb(const vk_pass_prescan_t *ps, const vk_cmd_bind_vb_t *vbc,
                             int in_first_pass, ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    if (!in_first_pass || out->saw_any_draw || vbc->binding != 0u) return;
    out->cc_vb0_vbuf = vbc->slot;
    out->cc_vb0_off  = vbc->byte_offset;
    vk_mem_vbuf_info_t vbi;
    sim->vb0_fs = (ps->d.mm && vbc->byte_offset == 0u &&
                   p_vk_kit_buffer_vbuf_get_info(ps->d.mm, vbc->slot, &vbi) &&
                   (vbi.flags & VK_MEM_VBUF_FLAG_FULLSCREEN_TRI) != 0u) ? 1u : 0u;
}

static void ps_mark_unknown_secondary_cb(const vk_pass_prescan_t *ps, int in_first_pass,
                                         ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    out->saw_any_draw           = 1;
    out->pass_has_tex_hazard    = 1;
    out->pass_reads_unknown_tex = 1;
    out->pass_has_side_effects  = 1;
    out->pass_uses_depth_test   = 1;
    out->pass_writes_depth      = 1;
    out->fb_rect_valid          = 0u;
    if (in_first_pass) {
        sim->saw_user_draw        = 1u;
        out->pass_used_set_mask   = 0xFFu;
        out->pass_has_set_locs    = 1;
        out->pass_has_sample_locs = 1u;
    }
    if (p_vk_kit_sync_occ_hw_ready(ps->d.sync)) { out->pass_uses_occ_query = 1; out->pass_has_occ_switch = 1u; }
}

static void ps_scan_secondary_cb(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                 const vk_cmd_hdr_t *sh, int in_first_pass,
                                 ps_sim_state_t *sim, ps_replay_ctx_t *rc,
                                 int *saw_non_ind_draw, vk_pass_scan_result_t *out, uint32_t depth) {
    if (in_first_pass) out->dcopy_draws = 99u;
    if (depth >= 4u || sh->size < (uint16_t)sizeof(vk_cmd_exec_secondary_t) || !ps->d.sync) {
        ps_mark_unknown_secondary_cb(ps, in_first_pass, sim, out);
        return;
    }
    const vk_cmd_exec_secondary_t *es = (const vk_cmd_exec_secondary_t *)sh;
    const uint8_t *sec_data = NULL;
    uint32_t sec_size = 0u;
    if (!p_vk_kit_sync_cmdbuf_get_bytes(ps->d.sync, es->cb_id, &sec_data, &sec_size) || !sec_data || sec_size == 0u) {
        ps_mark_unknown_secondary_cb(ps, in_first_pass, sim, out);
        return;
    }
    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, sec_data, 0u, sec_size);
    const vk_cmd_hdr_t *ssh = NULL;
    uint32_t soff = 0u;
    while ((ssh = vk_cmd_iter_next(&it, &soff)) != NULL) {
        if (ps_scan_in_pass_cmd(ps, in, ssh, 0u, in_first_pass, sim, rc, saw_non_ind_draw, out, depth + 1u) != 0) {
            break;
        }
    }
}

static void ps_apply_barrier_cmd(const vk_cmd_hdr_t *sh, int in_first_pass,
                                 ps_sim_state_t *sim, vk_pass_scan_result_t *out) {
    if (!in_first_pass) return;
    const vk_cmd_barrier_t *bc = (sh->size >= (uint16_t)sizeof(vk_cmd_barrier_t))
                                 ? (const vk_cmd_barrier_t *)sh : NULL;
    if (!bc || (bc->src_stage_mask & VK_STAGE_MASK_FRAG_PRODUCER) != 0ull ||
        (bc->dst_stage_mask & 0x2ull) != 0ull) {
        out->pass_frag_barrier_cnt++;
    }
    if (!bc || (bc->dst_stage_mask & (0x2ull | 0x00008000ull | 0x00010000ull)) != 0ull) {
        sim->saw_ind_barrier = 1u;
    }
}

typedef struct ps_in_pass_ctx {
    vk_pass_prescan_t        *ps;
    const vk_pass_prescan_in_t *in;
    int                       in_first_pass;
    ps_sim_state_t           *sim;
    ps_replay_ctx_t          *rc;
    int                      *saw_non_ind_draw;
    vk_pass_scan_result_t    *out;
    uint32_t                  depth;
} ps_in_pass_ctx_t;

typedef void (*ps_in_pass_fn_t)(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh);

static void ps_ip_bind_ds(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_bind_ds(c->ps, (const vk_cmd_bind_ds_host_t *)sh, sh->size, c->in_first_pass, c->sim, c->out);
}
static void ps_ip_bind_arg(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    const vk_cmd_bind_arg_t *ba = (const vk_cmd_bind_arg_t *)sh;
    if (c->in_first_pass && ba->arg_kind == BS_CORE_ARG_TEXTURE) {
        vk_pass_hazards_mark_vtex_read_mask(c->ps->d.hazards, &c->out->pass_read_tex, ba->slot);
        if (!c->out->pass_has_tex_hazard && vk_pass_hazards_vtex_is_dirty(c->ps->d.hazards, ba->slot)) {
            c->out->pass_has_tex_hazard = 1;
        }
    }
}
static void ps_ip_push_desc(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    if (!c->in_first_pass) return;
    c->out->pass_has_tex_hazard    = 1;
    c->out->pass_reads_unknown_tex = 1;
    if (sh->size < (uint16_t)sizeof(vk_cmd_push_desc_host_t) || !c->ps->d.hazards) return;
    const vk_cmd_push_desc_host_t *pd = (const vk_cmd_push_desc_host_t *)sh;
    size_t ent_bytes = (size_t)pd->write_count * sizeof(vk_ds_write_ent_t);
    if (sizeof(*pd) + ent_bytes > (size_t)sh->size) return;
    const vk_ds_write_ent_t *ents = (const vk_ds_write_ent_t *)(pd + 1);
    for (uint32_t i = 0u; i < pd->write_count; i++) {
        if (ents[i].desc_type == VK_DT_INPUT_ATTACHMENT &&
            vk_pass_hazards_is_fused_input(c->ps->d.hazards, ents[i].slot)) {
            continue;
        }
        if (ents[i].slot != 0u &&
            (vk_dt_is_sampled_image(ents[i].desc_type) ||
             ents[i].desc_type == VK_DT_INPUT_ATTACHMENT ||
             ents[i].desc_type == VK_DT_STORAGE_IMAGE)) {
            vk_pass_hazards_mark_vtex_read_mask(c->ps->d.hazards, &c->out->pass_read_tex, ents[i].slot);
        }
    }
}
static void ps_ip_barrier(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_barrier_cmd(sh, c->in_first_pass, c->sim, c->out);
}
static void ps_ip_rend_locs(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    if (c->in_first_pass && ((const vk_cmd_set_rendering_locs_t *)sh)->is_input_indices == 0u) {
        c->out->pass_has_set_locs = 1;
    }
}
static void ps_ip_query_op(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    if (p_vk_kit_sync_occ_hw_ready(c->ps->d.sync)) {
        const vk_cmd_query_op_t *qo = (const vk_cmd_query_op_t *)sh;
        if (qo->op == VK_QOP_BEGIN && p_vk_kit_sync_qpool_uses_hw_vis(c->ps->d.sync, qo->qp_id)) {
            c->out->pass_uses_occ_query = 1;
            bs_buf_id vb = p_vk_kit_sync_qpool_vis_buf(c->ps->d.sync, qo->qp_id, qo->first);
            if (BS_BUF_ID_IS_VALID(vb)) {
                if (!BS_BUF_ID_IS_VALID(c->out->pass_occ_vis_buf)) c->out->pass_occ_vis_buf = vb;
                else if (c->out->pass_occ_vis_buf.raw != vb.raw)   c->out->pass_has_occ_switch = 1u;
            }
        }
    }
}
static void ps_ip_exec_sec(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_scan_secondary_cb(c->ps, c->in, sh, c->in_first_pass, c->sim, c->rc, c->saw_non_ind_draw, c->out, c->depth);
}
static void ps_ip_bind_pipe(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_bind_pipe(c->ps, (const vk_cmd_bind_pipe_t *)sh, c->in_first_pass, 1, c->in->vw, c->in->vh, c->sim, c->out);
}
static void ps_ip_bind_vb(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_bind_vb(c->ps, (const vk_cmd_bind_vb_t *)sh, c->in_first_pass, c->sim, c->out);
}
static void ps_ip_dyn_state(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_dyn_state((const vk_cmd_set_dyn_state_t *)sh, 1, c->sim);
}
static void ps_ip_bind_ib(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_bind_ib(c->ps, (const vk_cmd_bind_ib_t *)sh, c->in_first_pass, c->sim, c->out);
}
static void ps_ip_viewport(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_viewport((const vk_cmd_viewport_t *)sh, c->in_first_pass, c->in->vw, c->in->vh, c->sim, c->out);
}
static void ps_ip_scissor(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_scissor((const vk_cmd_scissor_t *)sh, c->in_first_pass, c->in->vw, c->in->vh, c->sim, c->out);
}
static void ps_ip_clear_att(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    const vk_cmd_clear_att_t *ca_cmd = (const vk_cmd_clear_att_t *)sh;
    c->out->pass_has_clear_att = 1;
    c->out->fb_rect_valid      = 0u;
    if (c->in_first_pass) { c->out->saw_any_draw = 1; c->out->dcopy_draws = 99u; }
    if (ca_cmd->aspect_mask & 6u) { c->out->pass_uses_depth_test = 1; c->out->pass_writes_depth = 1; }
}
static void ps_ip_xfb_state(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    (void)sh;
    if (!c->in_first_pass) return;
    c->out->pass_has_side_effects = 1;
    c->out->pass_has_tex_hazard   = 1;
    c->out->dcopy_draws           = 99u;
    c->out->pass_frag_barrier_cnt++;
    c->sim->saw_ind_barrier       = 1u;
}
static void ps_ip_draw_ind_byte_cnt(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_ip_xfb_state(c, sh);
    if (c->in_first_pass) {
        c->out->saw_any_draw       = 1;
        c->sim->saw_user_draw      = 1u;
        c->out->pass_used_set_mask = 0xFFu;
        ps_union_draw_scissor(c->sim, c->in->vw, c->in->vh, c->out);
    }
    if (c->sim->dtest || c->sim->stencil || c->sim->dbounds) c->out->pass_uses_depth_test = 1;
    if (c->sim->dwrite || c->sim->stencil) c->out->pass_writes_depth = 1;
}
static void ps_ip_draw(ps_in_pass_ctx_t *c, const vk_cmd_hdr_t *sh) {
    ps_apply_draw_cmd(c->ps, c->in, sh, c->in_first_pass, c->sim, c->rc, c->saw_non_ind_draw, c->out);
}

static const ps_in_pass_fn_t kPsInPassOps[VK_CMD_DRAW_INDIRECT_BYTE_COUNT + 1u] = {
    [VK_CMD_BIND_DS_HOST]                  = ps_ip_bind_ds,
    [VK_CMD_BIND_ARG]                      = ps_ip_bind_arg,
    [VK_CMD_PUSH_DESC_HOST]                = ps_ip_push_desc,
    [VK_CMD_BARRIER]                       = ps_ip_barrier,
    [VK_CMD_SET_RENDERING_LOCS]            = ps_ip_rend_locs,
    [VK_CMD_QUERY_OP]                      = ps_ip_query_op,
    [VK_CMD_EXEC_SECONDARY]                = ps_ip_exec_sec,
    [VK_CMD_BIND_PIPE]                     = ps_ip_bind_pipe,
    [VK_CMD_BIND_VB]                       = ps_ip_bind_vb,
    [VK_CMD_SET_DYN_STATE]                 = ps_ip_dyn_state,
    [VK_CMD_BIND_IB]                       = ps_ip_bind_ib,
    [VK_CMD_SET_VIEWPORT]                  = ps_ip_viewport,
    [VK_CMD_SET_SCISSOR]                   = ps_ip_scissor,
    [VK_CMD_CLEAR_ATT]                     = ps_ip_clear_att,
    [VK_CMD_BEGIN_XFB]                     = ps_ip_xfb_state,
    [VK_CMD_END_XFB]                       = ps_ip_xfb_state,
    [VK_CMD_DRAW_INDIRECT_BYTE_COUNT]      = ps_ip_draw_ind_byte_cnt,
    [VK_CMD_DRAW]                          = ps_ip_draw,
    [VK_CMD_DRAW_INDEXED]                  = ps_ip_draw,
    [VK_CMD_DRAW_INDIRECT]                 = ps_ip_draw,
    [VK_CMD_DRAW_INDEXED_INDIRECT]         = ps_ip_draw,
    [VK_CMD_DRAW_INDIRECT_COUNT]           = ps_ip_draw,
    [VK_CMD_DRAW_INDEXED_INDIRECT_COUNT]   = ps_ip_draw,
    [VK_CMD_DRAW_MESH_TASKS]               = ps_ip_draw,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT]      = ps_ip_draw,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT]= ps_ip_draw,
};

/* Returns 0=continue, 1=stop scan, 2=pass ended */
static int ps_scan_in_pass_cmd(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                               const vk_cmd_hdr_t *sh, uint32_t scan, int in_first_pass,
                               ps_sim_state_t *sim, ps_replay_ctx_t *rc,
                               int *saw_non_ind_draw, vk_pass_scan_result_t *out, uint32_t depth) {
    if (sh->op == VK_CMD_END_PASS || sh->op == VK_CMD_END_RP_HOST) {
        if (depth > 0u) return 1;
        if (in_first_pass) {
            out->dcopy_end_off = scan;
            out->pass_saw_end  = 1;
        }
        return 2;
    }
    if (sh->op == VK_CMD_NEXT_SUBPASS_HOST) {
        if (in_first_pass && sim->fused_next_rem > 0u) {
            sim->fused_next_rem--;
            out->dcopy_draws = 99u;
            return 0;
        }
        return 1;
    }
    if (sh->op == VK_CMD_BEGIN_PASS || sh->op == VK_CMD_BEGIN_RP_HOST ||
        sh->op == VK_CMD_BEGIN_RENDERING_HOST) {
        return 1;
    }
    if (sh->op == VK_CMD_SET_PASS_EXT) {
        if (in_first_pass) out->pass_has_sample_locs = 1u;
        return 0;
    }
    if (in_first_pass) ps_record_pre_bind(ps, sh, rc);
    if (sh->op < (uint32_t)(sizeof(kPsInPassOps) / sizeof(kPsInPassOps[0])) && kPsInPassOps[sh->op]) {
        ps_in_pass_ctx_t ctx = { ps, in, in_first_pass, sim, rc, saw_non_ind_draw, out, depth };
        kPsInPassOps[sh->op](&ctx, sh);
    }
    return 0;
}

enum {
    PS_BTW_STOP = 0u, /* Fail-closed default for unlisted/unknown/future opcodes */
    PS_BTW_CONT = 1u,
    PS_BTW_PASS = 2u,
    PS_BTW_PIPE = 3u,
    PS_BTW_DYN  = 4u,
    PS_BTW_IB   = 5u
};

/* Fail-closed: zero-filled entries map to PS_BTW_STOP; only proven-safe state ops continue. */
static const uint8_t kPsBetweenOp[VK_CMD_DRAW_INDIRECT_BYTE_COUNT + 1u] = {
    [VK_CMD_NOP]                  = PS_BTW_CONT,
    [VK_CMD_BEGIN_PASS]           = PS_BTW_PASS,
    [VK_CMD_BIND_PIPE]            = PS_BTW_PIPE,
    [VK_CMD_SET_VIEWPORT]         = PS_BTW_CONT,
    [VK_CMD_BIND_VB]              = PS_BTW_CONT,
    [VK_CMD_BIND_IB]              = PS_BTW_IB,
    [VK_CMD_PUSH_CONST]           = PS_BTW_CONT,
    [VK_CMD_SET_SCISSOR]          = PS_BTW_CONT,
    [VK_CMD_BIND_ARG]             = PS_BTW_CONT,
    [VK_CMD_SET_DYN_STATE]        = PS_BTW_DYN,
    [VK_CMD_SET_RASTER_STATE]     = PS_BTW_CONT,
    [VK_CMD_BIND_DS_HOST]         = PS_BTW_CONT,
    [VK_CMD_BEGIN_RP_HOST]        = PS_BTW_PASS,
    [VK_CMD_BEGIN_RENDERING_HOST] = PS_BTW_PASS,
    [VK_CMD_PUSH_DESC_HOST]       = PS_BTW_CONT,
    [VK_CMD_SET_RENDERING_LOCS]   = PS_BTW_CONT,
    [VK_CMD_QUERY_OP]             = PS_BTW_CONT,
    [VK_CMD_EVENT_OP]             = PS_BTW_CONT,
    [VK_CMD_SET_PASS_EXT]         = PS_BTW_CONT,
    [VK_CMD_BIND_XFB_BUFS]        = PS_BTW_CONT,
};

/* Returns 0=continue, 1=stop scan, 2=enter coalesced sub-pass */
static int ps_scan_between_pass_cmd(const vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                                    const vk_cmd_hdr_t *sh, ps_sim_state_t *sim,
                                    vk_pass_scan_result_t *out) {
    uint8_t cls = (sh->op <= VK_CMD_DRAW_INDIRECT_BYTE_COUNT) ? kPsBetweenOp[sh->op] : PS_BTW_STOP;
    switch (cls) {
        case PS_BTW_PIPE:
            ps_apply_bind_pipe(ps, (const vk_cmd_bind_pipe_t *)sh, 0, 0, in->vw, in->vh, sim, out);
            return 0;
        case PS_BTW_DYN:
            ps_apply_dyn_state((const vk_cmd_set_dyn_state_t *)sh, 0, sim);
            return 0;
        case PS_BTW_IB:
            ps_apply_bind_ib(ps, (const vk_cmd_bind_ib_t *)sh, 0, sim, out);
            return 0;
        case PS_BTW_PASS: {
            vk_cmd_begin_pass_t nb_buf;
            const vk_cmd_begin_pass_t *nb = p_vk_renderpass_decode_begin_pass(ps->d.rp, sh, &nb_buf);
            if (!nb) return 1;
            const vk_cmd_begin_pass_t *c = in->c;
            vk_pass_ops_decoded_t nb_ops;
            vk_cmd_decode_pass_ops(nb, &nb_ops);
            int same_atts = (!nb_ops.any_clears &&
                             nb->color_slot == c->color_slot && nb->depth_slot == c->depth_slot &&
                             nb->mip_slice_flags == c->mip_slice_flags && nb->resolve_slot == c->resolve_slot &&
                             (nb->extra_color_count == c->extra_color_count ||
                              (c->extra_color_count > 0u && nb->extra_color_count == 0u)));
            for (uint32_t ei = 0u; same_atts && ei < c->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
                if (c->extra_colors[ei].resolve_tex_slot != 0u ||
                    (ei < nb->extra_color_count && nb->extra_colors[ei].resolve_tex_slot != 0u)) {
                    same_atts = 0;
                }
            }
            return same_atts ? 2 : 1;
        }
        case PS_BTW_CONT:
            return 0;
        default:
            return 1;
    }
}

void vk_pass_prescan_run(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                         vk_pass_scan_result_t *out) {
    if (!ps || !in || !in->gfx || !out) return;
    bs_mem_zero(NULL, out, sizeof(*out));
    ps->pass_ind_cnt      = 0u;
    ps->pass_ind_cur      = 0u;
    ps->pass_tess_ind_cnt = 0u;
    ps->pass_tess_ind_cur = 0u;
    ps->pass_u8_cnt       = 0u;
    ps->pass_u8_cur       = 0u;
    ps->pass_fan_cnt      = 0u;
    ps->pass_fan_cur      = 0u;

    ps_replay_ctx_t rc;
    bs_mem_zero(NULL, &rc, sizeof(rc));
    ps_sim_state_t sim;
    ps_init_scan_state(ps, in, out, &sim);

    int in_first_pass    = 1;
    int in_sub_pass      = 1;
    int saw_non_ind_draw = 0;

    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, in->base, in->start_off, in->byte_len);
    const vk_cmd_hdr_t *sh = NULL;
    uint32_t scan = 0u;
    while ((sh = vk_cmd_iter_next(&it, &scan)) != NULL) {
        if (in_sub_pass) {
            int act = ps_scan_in_pass_cmd(ps, in, sh, scan, in_first_pass,
                                          &sim, &rc, &saw_non_ind_draw, out, 0u);
            if (act == 1) break;
            if (act == 2) { in_sub_pass = 0; in_first_pass = 0; }
        } else {
            int act = ps_scan_between_pass_cmd(ps, in, sh, &sim, out);
            if (act == 1) break;
            if (act == 2) in_sub_pass = 1;
        }
    }
    ps_restore_replayed_binds(ps, in, &rc);
}
