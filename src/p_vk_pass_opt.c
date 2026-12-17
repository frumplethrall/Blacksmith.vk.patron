/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_opt.c
 * Layer-2a/2b leaf module: Render-pass elision (Opt #1c copy-fusion, Opt #1
 * depth-rect blit, Opt #1b fullscreen color-copy elision, Opt #4 zero-draw
 * deferred clear folding) and unattached deferred-clear flushing.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_pass_opt.h"

#include "bs_bellows_mem_ops.h"
#include "bs_smelter.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "p_vk_pass_sched.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_abi_maps.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_pass_prescan.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

struct vk_pass_opt {
    vk_pass_opt_deps_t d;
    struct {
        uint32_t active;
        uint32_t src_vtex;
        uint32_t dst_vtex;
        uint32_t dst_gen;
        uint32_t dst_fmt;
        uint32_t copy_pass_off;
    } copy_fuse;
};

static struct bs_core_cmd_enc *opt_enc(const vk_pass_opt_t *opt) {
    return (opt && opt->d.get_enc) ? opt->d.get_enc(opt->d.cb_ctx) : NULL;
}

static uint64_t opt_frame_n(const vk_pass_opt_t *opt) {
    return (opt && opt->d.get_frame_n) ? opt->d.get_frame_n(opt->d.cb_ctx) : 0ull;
}

static uint32_t opt_tex_rg_slot(const vk_pass_opt_t *opt, uint32_t vtex, uint32_t gen, uint32_t *out_gen) {
    return p_vk_images_rg_slot(opt->d.tex, vtex, gen, opt_frame_n(opt), out_gen);
}

static void opt_resolve_tex(const vk_pass_opt_t *opt, uint32_t slot, uint32_t gen,
                            uint32_t *out_slot, uint32_t *out_gen) {
    p_vk_images_resolve_rg(opt->d.tex, opt->d.rg, slot, gen, opt_frame_n(opt), out_slot, out_gen);
}

static uint32_t opt_rg_resolved_phys(const vk_pass_opt_t *opt, uint32_t vtex) {
    return p_vk_images_peek_phys_rg(opt->d.tex, opt->d.rg, vtex);
}

/* Shared helper: keep persistent Vulkan dynamic state consistent after eliding a 1-draw copy pass. */
static void opt_finish_elided_pass(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                                   const vk_pass_opt_ctx_t *ctx, int full_cc_sync,
                                   uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    const vk_pass_scan_result_t *psr = ctx->psr;
    if (full_cc_sync) {
        if (psr->dcopy_vgpso != 0u) st->cur_vgpso_id = psr->dcopy_vgpso;
        for (uint32_t si = 0u; si < 4u; si++) {
            if (psr->cc_ds[si] != 0u) st->cur_bound_ds[si] = psr->cc_ds[si];
        }
        if (psr->cc_vb0_vbuf != 0u) {
            uint32_t vb_boff = 0u;
            bs_buf_id vb_buf = p_vk_kit_buffer_resolve_buf(opt->d.mm, psr->cc_vb0_vbuf, 1u, &vb_boff);
            st->cur_vb_buf[0]   = vb_buf;
            st->cur_vb_slot[0]  = psr->cc_vb0_vbuf;
            st->cur_vb_gen[0]   = 1u;
            st->cur_vb_off[0]   = psr->cc_vb0_off + vb_boff;
            st->cur_vb_valid[0] = 1u;
            st->cur_vb0_vbuf    = psr->cc_vb0_vbuf;
            st->cur_vb0_voff    = psr->cc_vb0_off;
            uint64_t vb_av = p_vk_kit_buffer_avail_bytes(opt->d.mm, psr->cc_vb0_vbuf, psr->cc_vb0_off, 0ull);
            st->cur_vb_sizes[0] = (vb_av == UINT64_MAX || vb_av > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)vb_av;
            st->vb_strides_dirty = 1u;
            struct bs_core_cmd_enc *enc = opt_enc(opt);
            if (enc && opt->d.frame && opt->d.frame->enc_set_arg) {
                bs_core_cmd_arg_ids_t vb = {
                    BS_CORE_ARG_BUFFER, p_vk_kit_spirv_vtx_buf_idx(0u),
                    st->cur_vb_off[0], st->cur_vb_slot[0], st->cur_vb_gen[0], 0u, vb_buf.raw
                };
                opt->d.frame->enc_set_arg(enc, &vb);
            }
        }
        if (psr->cc_ib_vbuf != 0u) {
            uint32_t ib_boff = 0u;
            st->ib_buf         = p_vk_kit_buffer_resolve_buf(opt->d.mm, psr->cc_ib_vbuf, 1u, &ib_boff);
            st->ib_slot        = psr->cc_ib_vbuf;
            st->ib_gen         = 1u;
            st->ib_byte_offset = psr->cc_ib_off + ib_boff;
            st->ib_is_u32      = psr->cc_ib_u32;
            st->ib_vbuf        = psr->cc_ib_vbuf;
            st->ib_rel_off     = psr->cc_ib_off;
            st->ib_byte_size   = 0ull;
            st->ib_avail_bytes = p_vk_kit_buffer_avail_bytes(opt->d.mm, psr->cc_ib_vbuf, psr->cc_ib_off, 0ull);
            st->ib_is_u8       = 0u;
        }
    } else {
        st->cur_vgpso_id    = psr->dcopy_vgpso;
        st->cur_bound_ds[0] = psr->dcopy_ds0;
    }
    if (ctx->has_dcopy_hg && ctx->dcopy_hg) {
        st->cur_prim_type = ctx->dcopy_hg->prim_type;
    }
    uint32_t vp_neg = 0u;
    vk_normalize_viewport_y(psr->dcopy_vp_y, psr->dcopy_vp_h, &st->vps[0].y, &st->vps[0].h, &vp_neg);
    st->cur_vp_neg    = (uint8_t)vp_neg;
    st->vps[0].x      = psr->dcopy_vp_x;
    st->vps[0].w      = psr->dcopy_vp_w;
    st->vp_count      = 1u;
    st->vp_valid_mask = 1u;
    st->vp_set        = 1u;
    if (opt->d.pso) {
        p_vk_gfx_pipes_note_viewport_sign(opt->d.pso, st->cur_vp_neg);
        if (st->cur_vgpso_id != 0u) {
            p_vk_gfx_pipes_ensure_gpso(opt->d.pso, st->cur_vgpso_id,
                                   &st->cur_pso_slot, &st->cur_pso_gen);
        }
    }
    vk_clip_signed_scissor(psr->dcopy_sc_x, psr->dcopy_sc_y, psr->dcopy_sc_w, psr->dcopy_sc_h,
                           &st->scs[0].x, &st->scs[0].y, &st->scs[0].w, &st->scs[0].h);
    st->sc_count      = 1u;
    st->sc_valid_mask = 1u;
    st->sc_set        = 1u;
    const vk_cmd_hdr_t *eh = (const vk_cmd_hdr_t *)(ctx->base + psr->dcopy_end_off);
    if (eh->op == VK_CMD_END_RP_HOST) p_vk_renderpass_end_rp(opt->d.rp);
    p_vk_descriptors_pass_cache_end(opt->d.desc);
    /* Replay persistent descriptor-set binds from the elided pass onto Metal's argument table. */
    if (opt->d.desc && ctx->base && psr->dcopy_end_off > ctx->off + ctx->hdr_size) {
        vk_cmd_iter_t it;
        vk_cmd_iter_init(&it, ctx->base, ctx->off + ctx->hdr_size, psr->dcopy_end_off);
        const vk_cmd_hdr_t *sh = NULL;
        while ((sh = vk_cmd_iter_next(&it, NULL)) != NULL) {
            if (sh->op == VK_CMD_BIND_DS_HOST && sh->size >= sizeof(vk_cmd_bind_ds_host_t)) {
                p_vk_descriptors_bind(opt->d.desc, (const vk_cmd_bind_ds_host_t *)sh, sh->size);
            }
        }
    }
    *io_off = psr->dcopy_end_off;
    *io_hdr = eh;
}

vk_pass_opt_t *vk_pass_opt_create(const vk_pass_opt_deps_t *deps) {
    if (!deps) return NULL;
    vk_pass_opt_t *opt = (vk_pass_opt_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*opt));
    if (!opt) return NULL;
    opt->d = *deps;
    return opt;
}

void vk_pass_opt_destroy(vk_pass_opt_t *opt) {
    if (!opt) return;
    bs_mem_host_free(NULL, opt);
}

void vk_pass_opt_reset_cmdbuf_fuse(vk_pass_opt_t *opt) {
    if (opt) opt->copy_fuse.active = 0u;
}

/* Opt #1c: Offscreen-to-Swapchain / RGBA8<->BGRA8 Dead-Copy Pass Fusion. Returns 1 if pass elided. */
int vk_pass_opt_try_copy_fuse(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                              vk_pass_opt_ctx_t *ctx,
                              vk_cmd_begin_pass_t *bp_fuse_redir,
                              uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    if (!opt || !st || !ctx || !ctx->c || !ctx->psr) return 0;
    const vk_cmd_begin_pass_t *c = ctx->c;
    const vk_pass_scan_result_t *psr = ctx->psr;
    if (opt->copy_fuse.active) {
        if (ctx->off == opt->copy_fuse.copy_pass_off && psr->dcopy_end_off > ctx->off) {
            opt->copy_fuse.active = 0u;
            opt_finish_elided_pass(opt, st, ctx, 1, io_off, io_hdr);
            return 1;
        }
        if (ctx->off < opt->copy_fuse.copy_pass_off &&
            p_vk_images_same_image(opt->d.tex, c->color_slot, opt->copy_fuse.src_vtex)) {
            (void)bs_mem_copy(NULL, bp_fuse_redir, sizeof(*bp_fuse_redir), c, sizeof(*c));
            bp_fuse_redir->color_slot = opt->copy_fuse.dst_vtex;
            bp_fuse_redir->color_gen  = opt->copy_fuse.dst_gen;
            bp_fuse_redir->color_fmt  = opt->copy_fuse.dst_fmt;
            ctx->c                    = bp_fuse_redir;
            ctx->c0_rg_gen            = ctx->c->color_gen;
            ctx->c0_rg                = opt_tex_rg_slot(opt, ctx->c->color_slot, ctx->c->color_gen, &ctx->c0_rg_gen);
            ctx->skip_opt1b           = 1;
        } else {
            opt->copy_fuse.active = 0u;
        }
        return 0;
    }
    if (opt->d.strict_sync || !opt->d.tbdr_opt || ctx->mrt_sup_valid ||
        c->color_slot == 0u || c->depth_slot != 0u || c->extra_color_count != 0u ||
        c->resolve_slot != 0u || c->mip_slice_flags != 0u ||
        ctx->post_scissor || ctx->post_clr_mask != 0u || ctx->dyn_extra_res_cnt != 0u ||
        psr->pass_has_side_effects || psr->pass_uses_occ_query || psr->pass_has_u8_widen || psr->pass_has_prescan_comp ||
        !psr->saw_any_draw || psr->dcopy_end_off <= ctx->off ||
        p_vk_images_is_swapchain(opt->d.tex, c->color_slot)) {
        return 0;
    }
    int p0_overwrites = (c->color_load == BS_CORE_LOAD_CLEAR ||
                         (c->color_load == 0xFFu && c->clear_color) ||
                         (c->color_load == BS_CORE_LOAD_DONT_CARE && psr->first_draw_opaque_full) ||
                         psr->first_draw_proven_fs_load);
    uint32_t c0_ps_chk = opt_rg_resolved_phys(opt, c->color_slot);
    int p0_reads_self  = psr->pass_reads_unknown_tex ||
                         vk_pass_hazards_mask_test(&psr->pass_read_tex, c0_ps_chk);
    uint32_t fmt_a = p_vk_pass_sched_vtex_mtl_fmt(opt->d.analysis, c->color_slot, c->color_fmt);
    if (!p0_overwrites || p0_reads_self || fmt_a == 0u) return 0;

    const vk_cmd_hdr_t *p0_eh = (const vk_cmd_hdr_t *)(ctx->base + psr->dcopy_end_off);
    vk_dead_copy_query_t dcq = {
        ctx->base, ctx->byte_len, psr->dcopy_end_off + p0_eh->size,
        c->color_slot, ctx->vw, ctx->vh, fmt_a,
        &psr->pass_read_tex, psr->pass_reads_unknown_tex,
        st->cur_bound_ds, st->cur_bound_comp_ds
    };
    vk_dead_copy_result_t dcr;
    if (!p_vk_pass_sched_find_trailing_dead_copy(opt->d.analysis, &dcq, &dcr)) return 0;
    opt->copy_fuse.active        = 1u;
    opt->copy_fuse.src_vtex      = c->color_slot;
    opt->copy_fuse.dst_vtex      = dcr.dst_vtex;
    opt->copy_fuse.dst_gen       = dcr.dst_gen;
    opt->copy_fuse.dst_fmt       = dcr.dst_fmt;
    opt->copy_fuse.copy_pass_off = dcr.copy_off;
    (void)bs_mem_copy(NULL, bp_fuse_redir, sizeof(*bp_fuse_redir), c, sizeof(*c));
    bp_fuse_redir->color_slot    = dcr.dst_vtex;
    bp_fuse_redir->color_gen     = dcr.dst_gen;
    bp_fuse_redir->color_fmt     = dcr.dst_fmt;
    ctx->c                       = bp_fuse_redir;
    ctx->c0_rg_gen               = ctx->c->color_gen;
    ctx->c0_rg                   = opt_tex_rg_slot(opt, ctx->c->color_slot, ctx->c->color_gen, &ctx->c0_rg_gen);
    ctx->skip_opt1b              = 1;
    return 0;
}

/* Opt #1: Single-draw 1:1 depth-atlas rect copy -> direct Anvil blit copy. */
int vk_pass_opt_try_dcopy_blit(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                               const vk_pass_opt_ctx_t *ctx,
                               uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    if (!opt || !st || !ctx || !ctx->c || !ctx->psr) return 0;
    const vk_cmd_begin_pass_t *c = ctx->c;
    const vk_pass_scan_result_t *psr = ctx->psr;
    if (opt->d.strict_sync || !opt->d.tbdr_opt || !ctx->has_dcopy_hg || !ctx->dcopy_hg ||
        !ctx->dcopy_hg->is_depth_rect_copy ||
        c->color_slot != 0u || c->depth_slot == 0u || c->extra_color_count != 0u || c->depth_resolve_slot != 0u ||
        c->depth_load == BS_CORE_LOAD_CLEAR || c->mip_slice_flags != 0u ||
        ctx->post_scissor || ctx->post_clr_mask != 0u || ctx->dyn_extra_res_cnt != 0u) {
        return 0;
    }
    vk_dcopy_query_t dq = {
        c->depth_slot, psr->dcopy_ds0, psr->dcopy_has_dyn0, psr->dcopy_dyn0,
        psr->dcopy_vp_x, psr->dcopy_vp_y, psr->dcopy_vp_w, psr->dcopy_vp_h,
        psr->dcopy_sc_x, psr->dcopy_sc_y, psr->dcopy_sc_w, psr->dcopy_sc_h
    };
    vk_dcopy_rects_t dr_out;
    if (!p_vk_pass_sched_resolve_dcopy_rects(opt->d.analysis, &dq, &dr_out)) return 0;

    (void)p_vk_images_demote_memoryless(opt->d.tex, dr_out.src_vtex);
    (void)p_vk_images_demote_memoryless(opt->d.tex, c->depth_slot);
    uint32_t s_ps = 0u, s_pg = 0u, d_ps = 0u, d_pg = 0u;
    opt_resolve_tex(opt, dr_out.src_vtex, dr_out.src_gen, &s_ps, &s_pg);
    opt_resolve_tex(opt, c->depth_slot, c->depth_gen, &d_ps, &d_pg);
    if (s_ps == 0u || d_ps == 0u ||
        (s_ps == d_ps && p_vk_pass_sched_rects_overlap(dr_out.rx0, dr_out.ry0, dr_out.rx0 + dr_out.dw, dr_out.ry0 + dr_out.dh,
                                                       dr_out.dx0, dr_out.dy0, dr_out.dx0 + dr_out.dw, dr_out.dy0 + dr_out.dh))) {
        return 0;
    }
    if (opt->d.prepare_direct_blit) opt->d.prepare_direct_blit(opt->d.pass_ctx);

    bs_core_blit_copy_t bl;
    bs_mem_zero(NULL, &bl, sizeof(bl));
    bl.copy_kind  = 3u;
    bl.src_slot   = s_ps; bl.src_gen = s_pg;
    bl.dst_slot   = d_ps; bl.dst_gen = d_pg;
    bl.src_offset = ((uint32_t)dr_out.ry0 << 16) | (uint32_t)dr_out.rx0;
    bl.dst_offset = ((uint32_t)dr_out.dy0 << 16) | (uint32_t)dr_out.dx0;
    bl.width      = (uint32_t)dr_out.dw;
    bl.height     = (uint32_t)dr_out.dh;
    (void)vk_mtl_emit_blit(opt->d.frame, opt->d.rg, p_vk_images_resolve_id_cb, opt->d.tex, opt_enc(opt), &bl,
                           (bs_buf_id){ 0ull }, (bs_buf_id){ 0ull });
    vk_pass_hazards_note_dcopy_blit(opt->d.hazards);
    vk_pass_hazards_mark_vtex_dirty(opt->d.hazards, c->depth_slot, d_ps);
    opt_finish_elided_pass(opt, st, ctx, 0, io_off, io_hdr);
    return 1;
}

/* Opt #1b: Zero-copy 1:1 fullscreen color-copy pass elision (Anvil P3b swap / HW blit). */
int vk_pass_opt_try_fscopy_elide(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                                 const vk_pass_opt_ctx_t *ctx,
                                 uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    if (!opt || !st || !ctx || !ctx->c || !ctx->psr) return 0;
    const vk_cmd_begin_pass_t *c = ctx->c;
    const vk_pass_scan_result_t *psr = ctx->psr;
    if (ctx->skip_opt1b || opt->d.strict_sync || !opt->d.tbdr_opt ||
        c->color_slot == 0u || c->depth_slot != 0u || c->extra_color_count != 0u ||
        c->resolve_slot != 0u || c->mip_slice_flags != 0u ||
        ctx->post_scissor || ctx->post_clr_mask != 0u || ctx->dyn_extra_res_cnt != 0u ||
        psr->pass_has_side_effects || psr->pass_uses_occ_query || psr->pass_has_u8_widen || psr->pass_has_prescan_comp ||
        !ctx->has_dcopy_hg || !ctx->dcopy_hg ||
        ctx->dcopy_hg->cc_fs_kind == 0u || ctx->dcopy_hg->cc_vs_kind == 0u ||
        !opt->d.mm || !opt->d.tex || !opt->d.desc || !p_vk_images_slot_is_rg_managed(ctx->c0_rg)) {
        return 0;
    }
    const vk_gpso_info_t *chg = ctx->dcopy_hg;
    if (!vk_viewport_covers_extent(psr->dcopy_vp_x, psr->dcopy_vp_y, psr->dcopy_vp_w, psr->dcopy_vp_h,
                                   ctx->vw, ctx->vh)) return 0;
    if (!(psr->dcopy_sc_x <= 0 && psr->dcopy_sc_y <= 0 &&
          psr->dcopy_sc_w >= ctx->vw && psr->dcopy_sc_h >= ctx->vh)) return 0;

    uint32_t t_dsid = (chg->cc_fs_set < 4u) ? psr->cc_ds[chg->cc_fs_set] : 0u;
    uint32_t src_vtex = 0u, src_vgen = 1u;
    if (!p_vk_descriptors_ds_find_tex(opt->d.desc, t_dsid, chg->cc_fs_bnd, &src_vtex, &src_vgen)) return 0;
    vk_tex_info_t sti, dti;
    if (!p_vk_images_get_info(opt->d.tex, src_vtex, &sti) ||
        !p_vk_images_get_info(opt->d.tex, c->color_slot, &dti)) return 0;
    uint32_t s_rg_gen = src_vgen;
    uint32_t s_rg = opt_tex_rg_slot(opt, src_vtex, src_vgen, &s_rg_gen);
    if (!p_vk_images_slot_is_rg_managed(s_rg) || s_rg == ctx->c0_rg ||
        sti.is_swapchain || dti.is_swapchain || sti.is_3d || dti.is_3d || sti.is_cube || dti.is_cube ||
        sti.mip_levels != 1u || dti.mip_levels != 1u || sti.array_layers != 1u || dti.array_layers != 1u ||
        sti.sample_count > 1u || dti.sample_count > 1u ||
        sti.width != dti.width || sti.height != dti.height ||
        sti.width != ctx->vw || sti.height != ctx->vh || sti.pixel_format != dti.pixel_format) {
        return 0;
    }
    vk_fscopy_query_t fq = {
        chg, ctx->vw, ctx->vh, psr->dcopy_vp_x, psr->dcopy_vp_y, psr->dcopy_vp_w, psr->dcopy_vp_h,
        psr->cc_vb0_vbuf, psr->cc_vb0_off, psr->cc_draw_is_idx, psr->cc_ib_vbuf, psr->cc_ib_off, psr->cc_ib_u32,
        psr->cc_draw_cnt, psr->cc_first_idx, psr->cc_first_vtx, psr->cc_vtx_off,
        psr->cc_ds, psr->cc_dyn, psr->cc_dyn_cnt
    };
    if (!p_vk_pass_sched_verify_fullscreen_copy(opt->d.analysis, &fq)) return 0;

    const vk_cmd_hdr_t *eh = (const vk_cmd_hdr_t *)(ctx->base + psr->dcopy_end_off);
    int src_used = vk_cmd_liveness_used_later(opt->d.liveness, ctx->base, psr->dcopy_end_off + eh->size,
                                              ctx->byte_len, src_vtex, st->cur_bound_ds, st->cur_bound_comp_ds);
    if (opt->d.prepare_direct_blit) opt->d.prepare_direct_blit(opt->d.pass_ctx);

    (void)p_vk_images_demote_memoryless(opt->d.tex, src_vtex);
    (void)p_vk_images_demote_memoryless(opt->d.tex, c->color_slot);
    uint32_t old_dst_ps = 0u, old_dst_pg = 0u, new_dst_ps = 0u, new_dst_pg = 0u;
    opt_resolve_tex(opt, c->color_slot, c->color_gen, &old_dst_ps, &old_dst_pg);
    s_rg = opt_tex_rg_slot(opt, src_vtex, src_vgen, &s_rg_gen);
    uint32_t c0_rg_gen = ctx->c0_rg_gen;
    uint32_t c0_rg_now = opt_tex_rg_slot(opt, c->color_slot, c->color_gen, &c0_rg_gen);
    opt->d.frame->copy_tex(opt->d.rg, opt_enc(opt), s_rg, s_rg_gen, 0u,
                      c0_rg_now, c0_rg_gen, 0u, ctx->vw, ctx->vh, 0u, src_used);
    opt_resolve_tex(opt, c->color_slot, c->color_gen, &new_dst_ps, &new_dst_pg);
    if (new_dst_ps == old_dst_ps) vk_pass_hazards_mark_vtex_dirty(opt->d.hazards, c->color_slot, new_dst_ps);
    p_vk_images_note_rt_pass(opt->d.tex, c->color_slot, ctx->flip_seq, 1);
    opt_finish_elided_pass(opt, st, ctx, 1, io_off, io_hdr);
    return 1;
}

/* Opt #4: Zero-draw color/MRT/depth/stencil clear folding into next pass via Anvil. */
int vk_pass_opt_try_defer_clear(vk_pass_opt_t *opt,
                                const vk_pass_opt_ctx_t *ctx,
                                uint32_t *io_off, const vk_cmd_hdr_t **io_hdr) {
    if (!opt || !ctx || !ctx->c || !ctx->psr) return 0;
    const vk_cmd_begin_pass_t *c = ctx->c;
    if (ctx->post_scissor || ctx->post_clr_mask != 0u ||
        ctx->psr->pass_frag_barrier_cnt > 0u || ctx->psr->pass_has_set_locs || ctx->psr->pass_has_sample_locs ||
        c->mip_slice_flags != 0u || c->resolve_slot != 0u || c->depth_resolve_slot != 0u ||
        c->layer_count > 1u || ctx->dyn_extra_res_cnt != 0u) {
        return 0;
    }
    const vk_cmd_hdr_t *nh = vk_cmd_stream_peek_at(ctx->base, ctx->off + ctx->hdr_size, ctx->byte_len);
    if (!nh || (nh->op != VK_CMD_END_PASS && nh->op != VK_CMD_END_RP_HOST)) {
        return 0;
    }
    vk_pass_ops_decoded_t ops;
    vk_cmd_decode_pass_ops(c, &ops);
    int want_c0 = (ctx->c0_rg != 0u && c->color_load == BS_CORE_LOAD_CLEAR);
    int want_d  = (ctx->d_rg != 0u && c->depth_load == BS_CORE_LOAD_CLEAR);
    int st_only = (ctx->d_rg != 0u && c->depth_load != BS_CORE_LOAD_CLEAR && ops.stencil_clears);
    if ((want_c0 && opt->d.frame->tex_is_memoryless(opt->d.rg, ctx->c0_rg)) ||
        ((want_d || st_only) && opt->d.frame->tex_is_memoryless(opt->d.rg, ctx->d_rg))) {
        return 0;
    }
    uint32_t ec   = (c->extra_color_count <= BS_CORE_MAX_COLOR_ATTS - 1u)
                    ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    uint32_t n_cc = (uint32_t)want_c0;
    for (uint32_t ei = 0u; ei < ec; ei++) {
        if (c->extra_colors[ei].resolve_tex_slot != 0u) return 0;
        if (c->extra_colors[ei].tex_slot != 0u && c->extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR) {
            uint32_t egen = c->extra_colors[ei].tex_gen;
            uint32_t es = opt_tex_rg_slot(opt, c->extra_colors[ei].tex_slot, egen, &egen);
            if (es != 0u && opt->d.frame->tex_is_memoryless(opt->d.rg, es)) return 0;
            n_cc++;
        }
    }
    int want_ds = (want_d || st_only);
    if (n_cc == 0u && !want_ds) {
        if (nh->op == VK_CMD_END_RP_HOST) p_vk_renderpass_end_rp(opt->d.rp);
        p_vk_descriptors_pass_cache_end(opt->d.desc);
        *io_off = ctx->off + ctx->hdr_size;
        *io_hdr = nh;
        return 1;
    }
    if (!opt->d.frame->stream_can_defer_clear(opt->d.anvil_stream, n_cc, want_ds, ctx->d_rg)) return 0;

    struct bs_core_cmd_enc *ce = opt_enc(opt);
    if (want_c0) {
        opt->d.frame->stream_defer_clear(opt->d.anvil_stream, ce, ctx->c0_rg, ctx->c0_rg_gen,
                                    p_vk_images_resolve_id(opt->d.tex, ctx->c0_rg, ctx->c0_rg_gen), c->rgba);
        p_vk_images_note_rt_pass(opt->d.tex, c->color_slot ? c->color_slot : ctx->c0_rg, ctx->flip_seq, 1);
    }
    for (uint32_t ei = 0u; ei < ec; ei++) {
        if (c->extra_colors[ei].tex_slot != 0u && c->extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR) {
            uint32_t egen = c->extra_colors[ei].tex_gen;
            uint32_t es   = opt_tex_rg_slot(opt, c->extra_colors[ei].tex_slot, egen, &egen);
            if (es != 0u) {
                opt->d.frame->stream_defer_clear(opt->d.anvil_stream, ce, es, egen,
                                            p_vk_images_resolve_id(opt->d.tex, es, egen),
                                            c->extra_colors[ei].clear_rgba);
                p_vk_images_note_rt_pass(opt->d.tex, c->extra_colors[ei].tex_slot, ctx->flip_seq, 1);
            }
        }
    }
    if (want_d) {
        opt->d.frame->stream_defer_depth_clear(opt->d.anvil_stream, ce, ctx->d_rg, ctx->d_rg_gen,
                                          p_vk_images_resolve_id(opt->d.tex, ctx->d_rg, ctx->d_rg_gen),
                                          c->depth, c->stencil_pack);
        p_vk_images_note_rt_pass(opt->d.tex, c->depth_slot ? c->depth_slot : ctx->d_rg, ctx->flip_seq, 1);
    } else if (st_only) {
        opt->d.frame->stream_defer_stencil_clear(opt->d.anvil_stream, ce, ctx->d_rg, ctx->d_rg_gen,
                                            p_vk_images_resolve_id(opt->d.tex, ctx->d_rg, ctx->d_rg_gen),
                                            c->stencil_pack);
        vk_pass_hazards_note_st_clear_folded(opt->d.hazards);
    }
    if (nh->op == VK_CMD_END_RP_HOST) p_vk_renderpass_end_rp(opt->d.rp);
    p_vk_descriptors_pass_cache_end(opt->d.desc);
    *io_off = ctx->off + ctx->hdr_size;
    *io_hdr = nh;
    return 1;
}

void vk_pass_opt_flush_unattached_clears(vk_pass_opt_t *opt,
                                         const vk_pass_opt_ctx_t *ctx) {
    if (!opt || !ctx || !ctx->c || !ctx->psr || !opt->d.frame->stream_has_pending_clears(opt->d.anvil_stream)) return;
    int need_flush = 0;
    uint32_t pend_dslot = 0u;
    if (opt->d.frame->stream_pending_depth_info(opt->d.anvil_stream, &pend_dslot) != 0 && pend_dslot != ctx->d_rg) {
        need_flush = 1;
    }
    int is_depth_only = (ctx->c0_rg == 0u && ctx->c->extra_color_count == 0u);
    uint32_t pend_cc  = opt->d.frame->stream_pending_color_count(opt->d.anvil_stream);
    for (uint32_t pi = 0u; !need_flush && pi < pend_cc; pi++) {
        uint32_t ps = opt->d.frame->stream_pending_color_slot(opt->d.anvil_stream, pi);
        int attached = (ps == ctx->c0_rg);
        for (uint32_t ei = 0u; !attached && ei < ctx->c->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            if (p_vk_images_peek_phys(opt->d.tex, ctx->c->extra_colors[ei].tex_slot) == ps) attached = 1;
        }
        if (!attached) {
            uint32_t rps = ps, rgen = 1u;
            if (opt->d.rg && p_vk_images_slot_is_rg_managed(ps)) {
                opt->d.frame->resolve_tex(opt->d.rg, ps, 1u, &rps, &rgen, NULL);
            }
            int sampled = ctx->psr->pass_reads_unknown_tex ||
                          vk_pass_hazards_mask_test(&ctx->psr->pass_read_tex, rps);
            if (!is_depth_only || sampled) need_flush = 1;
        }
    }
    if (need_flush) opt->d.frame->stream_flush_clears(opt->d.anvil_stream, opt_enc(opt));
}
