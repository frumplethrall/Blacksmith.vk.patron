/*
 * Blacksmith/patrons/patron_vk/src/p_vk_transfer_exec.c
 * Layer-2b deep module: Out-of-pass buffer/image transfers, clears, resolves, and blits.
 */
#include "p_vk_transfer_exec.h"

#include "bs_forge_runtime_contract.h"
#include "bs_bellows_mem_ops.h"
#include "bs_smelter.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_cast_vol.h"
#include "p_vk_pass_sched.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_shader_sched.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "bs_nibbler.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_diag_capture.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_image_layout.h"
#include "p_vk_images.h"

#include <stddef.h>

typedef struct vk_blit_exec {
    uint32_t src_slot;
    uint32_t src_gen;
    uint32_t dst_slot;
    uint32_t dst_gen;
    uint32_t dst_mtl_fmt;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t src_mip;
    uint32_t dst_mip_slice; /* Color: (slice<<4)|mip; Depth-resolve: (slice<<20)|(mip<<16) */
    uint32_t mode;          /* 0 = nearest, 1 = linear, 2 = MSAA depth resolve */
    uint32_t is_3d;         /* 1 = 3D source texture */
    uint32_t src_slice;     /* Array/cube face slice for 2DArray/Cube source */
    uint32_t src_w_dim;     /* Source mip width  for exact read_tex_generic */
    uint32_t src_h_dim;     /* Source mip height for exact read_tex_generic */
    uint32_t src_d_dim;     /* Source mip depth  for 3D read_tex_generic */
    uint32_t dst_x, dst_y, dst_rw, dst_rh;
    float    uv_min_x, uv_min_y, uv_max_x, uv_max_y;
    float    src_w;         /* Normalized Z coordinate for 3D source texture */
} vk_blit_exec_t;

typedef struct tx_blit_pc {
    float    uv_min_x, uv_min_y, uv_max_x, uv_max_y;
    float    src_mip_f, src_w_f;
    uint32_t src_mip_u, src_slice_u;
    float    dst_x, dst_y, dst_rw, dst_rh;
    uint32_t src_w_dim, src_h_dim, src_d_dim, pad0;
} tx_blit_pc_t;
static_assert(sizeof(tx_blit_pc_t) == 64u);

typedef struct vk_img_buf_layout {
    uint32_t w;
    uint32_t h_px;
    uint32_t bpr;
    uint32_t layer_stride;
    uint32_t r_aspect;
    uint32_t base_slice;
    uint32_t slice_cnt;
    uint8_t  is_packed_422;
} vk_img_buf_layout_t;

struct vk_transfer_exec {
    vk_transfer_exec_deps_t d;
    bs_mem_t               *mem;
    uint32_t                fill_buf_booted;
    uint32_t                ycbcr_cpso_booted;
    uint32_t                repack_cpso_booted;
    uint32_t                hic_rb_gen;
    uint32_t                hic_rb_bytes;
    uint32_t                clr_buf_gen;
    uint32_t                clr_buf_bytes;
};

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static struct bs_core_cmd_enc *tx_enc(const vk_transfer_exec_t *tx) {
    return (tx && tx->d.get_enc) ? tx->d.get_enc(tx->d.cb_ctx) : NULL;
}

static uint64_t tx_frame_n(const vk_transfer_exec_t *tx) {
    return (tx && tx->d.get_frame_n) ? tx->d.get_frame_n(tx->d.cb_ctx) : 0ull;
}

static uint32_t tx_flip_seq(const vk_transfer_exec_t *tx) {
    return (tx && tx->d.get_flip_seq) ? tx->d.get_flip_seq(tx->d.cb_ctx) : 0u;
}

static void tx_swap_info(const vk_transfer_exec_t *tx, uint32_t *w, uint32_t *h, uint32_t *rt_gen) {
    uint32_t sw = 800u, sh = 600u, rg = 1u;
    if (tx && tx->d.get_swap_info) tx->d.get_swap_info(tx->d.cb_ctx, &sw, &sh, &rg);
    if (w)      *w      = sw;
    if (h)      *h      = sh;
    if (rt_gen) *rt_gen = rg;
}

static void tx_quiesce(const vk_transfer_exec_t *tx, uint32_t flags) {
    if (!tx || flags == 0u) return;
    if (tx->d.quiesce) {
        tx->d.quiesce(tx->d.cb_ctx, flags);
    } else if ((flags & VK_PASS_QUIESCE_CLEARS) != 0u &&
               tx->d.anvil_stream && tx->d.frame->stream_has_pending_clears(tx->d.anvil_stream)) {
        struct bs_core_cmd_enc *enc = tx_enc(tx);
        if (enc) tx->d.frame->stream_flush_clears(tx->d.anvil_stream, enc);
    }
}

static bs_buf_id tx_resolve_buf(const vk_transfer_exec_t *tx, uint32_t slot, uint32_t gen,
                                uint32_t *out_base_off) {
    return p_vk_kit_buffer_resolve_buf(tx ? tx->d.mm : NULL, slot, gen, out_base_off);
}

static void tx_resolve_tex(const vk_transfer_exec_t *tx, uint32_t slot, uint32_t gen,
                           uint32_t *out_slot, uint32_t *out_gen) {
    p_vk_images_resolve_rg(tx->d.tex, tx->d.rg, slot, gen, tx_frame_n(tx), out_slot, out_gen);
}

static void tx_blit_copy(const vk_transfer_exec_t *tx, const bs_core_blit_copy_t *bl,
                         bs_buf_id src_buf, bs_buf_id dst_buf) {
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (enc && bl && tx->d.rg) {
        (void)vk_mtl_emit_blit(tx->d.frame, tx->d.rg, p_vk_images_resolve_id_cb, tx->d.tex, enc, bl, src_buf, dst_buf);
    }
}

static void tx_set_tex_arg(const vk_transfer_exec_t *tx, uint32_t bidx, uint32_t ps, uint32_t pg) {
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (!enc || !tx->d.frame || !tx->d.frame->enc_set_arg) return;
    bs_tex_id tid = p_vk_images_resolve_id(tx->d.tex, ps, pg);
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_TEXTURE, bidx, 0u, ps, pg, 0u, tid.raw };
    tx->d.frame->enc_set_arg(enc, &a);
}

static void tx_set_buf_arg(const vk_transfer_exec_t *tx, uint32_t bidx, bs_buf_id bid,
                           uint32_t byte_off, uint32_t dslot, uint32_t dgen) {
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (!enc || !tx->d.frame || !tx->d.frame->enc_set_arg) return;
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_BUFFER, bidx, byte_off, dslot, dgen, 0u, bid.raw };
    tx->d.frame->enc_set_arg(enc, &a);
}

static void tx_inline_bytes(const vk_transfer_exec_t *tx, uint32_t binding,
                            const void *data, uint32_t len) {
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (enc && data && len > 0u && tx->d.frame && tx->d.frame->enc_set_inline_bytes) {
        tx->d.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

static void tx_set_pso(const vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc, const bs_core_set_pso_t *p) {
    if (!enc || !p || !tx->d.pipes || !tx->d.frame || !tx->d.frame->enc_set_pso) return;
    bs_core_cmd_set_pso_ids_t ids;
    p_vk_kit_pipe_resolve_pso_ids(tx->d.pipes, p, &ids);
    tx->d.frame->enc_set_pso(enc, &ids);
}

static void tx_set_ds(const vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc, const bs_core_set_ds_t *d) {
    if (!enc || !d || !tx->d.pipes || !tx->d.frame || !tx->d.frame->enc_set_ds) return;
    bs_core_cmd_set_ds_ids_t ids;
    p_vk_kit_pipe_resolve_ds_ids(tx->d.pipes, d, &ids);
    tx->d.frame->enc_set_ds(enc, &ids);
}

static void tx_dispatch(const vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc, const bs_core_dispatch_t *dp) {
    if (!enc || !dp || !tx->d.pipes || !tx->d.frame || !tx->d.frame->enc_dispatch) return;
    uint32_t oob = 0u;
    bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(tx->d.pipes, dp, &oob);
    tx->d.frame->enc_dispatch(enc, cid, oob, dp);
}

static void tx_calc_img_buf_layout(const vk_transfer_exec_t *tx, uint32_t tex_slot,
                                   uint32_t aspect_mask, uint32_t ext_w, uint32_t ext_h, uint32_t ext_d,
                                   uint32_t buf_row_length, uint32_t buf_img_height,
                                   int32_t off_z, uint32_t base_layer, uint32_t layer_count,
                                   vk_img_buf_layout_t *out) {
    vk_tex_info_t ti;
    int has_ti = p_vk_images_get_info(tx->d.tex, tex_slot, &ti);
    uint32_t sw = 800u, sh = 600u;
    tx_swap_info(tx, &sw, &sh, NULL);
    uint32_t swap_fmt   = p_vk_images_swapchain_mtl_fmt(tx->d.tex);
    int      is_swap    = p_vk_images_is_swapchain(tx->d.tex, tex_slot);
    uint32_t mtl_fmt    = (has_ti && ti.pixel_format) ? ti.pixel_format
                        : (is_swap ? swap_fmt : BS_CORE_FMT_RGBA8_UNORM);
    uint32_t img_w      = is_swap ? sw : (has_ti && ti.width  ? ti.width  : 1u);
    uint32_t img_h      = is_swap ? sh : (has_ti && ti.height ? ti.height : 1u);
    uint32_t img_layers = (has_ti && ti.array_layers) ? (uint32_t)ti.array_layers : 1u;
    int      is_3d      = (has_ti && ti.is_3d) ? 1 : 0;
    int      is_pk422   = (has_ti && ti.is_packed_422) ? 1 : 0;
    if (is_pk422) {
        img_w = (img_w + 1u) >> 1; if (img_w == 0u) img_w = 1u;
        if (ext_w > 0u)          { ext_w          = (ext_w          + 1u) >> 1; if (ext_w          == 0u) ext_w          = 1u; }
        if (buf_row_length > 0u) { buf_row_length = (buf_row_length + 1u) >> 1; if (buf_row_length == 0u) buf_row_length = 1u; }
    }

    vk_tex_copy_stride_t cs;
    p_vk_image_layout_calc_copy_stride(tx->d.frame, mtl_fmt, img_w, img_h, img_layers, is_3d, aspect_mask,
                                   ext_w, ext_h, ext_d, buf_row_length, buf_img_height,
                                   off_z, base_layer, layer_count, &cs);
    out->w             = cs.w;
    out->h_px          = cs.h;
    out->bpr           = cs.bytes_per_row;
    out->layer_stride  = cs.layer_stride;
    out->r_aspect      = cs.r_aspect;
    out->base_slice    = cs.base_slice;
    out->slice_cnt     = cs.slice_count;
    out->is_packed_422 = (uint8_t)is_pk422;
}

static void tx_exec_drez_draw(vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc,
                              const bs_forge_frame_contract_v1_t *hal, const vk_blit_exec_t *c) {
    /* VK_KHR_depth_stencil_resolve: MSAA depth2d_ms<float> -> single-sample depthAttachment (sample 0) */
    p_vk_images_ensure_usage(tx->d.tex, c->src_slot, 1u);
    uint32_t drez_gen = 1u;
    uint32_t drez_pso = p_vk_gfx_pipes_get_blit_pso(tx->d.pso, VK_BLIT_PSO_DREZ, 0u, &drez_gen);
    uint32_t sslot = 0u, sgen = 0u, dslot = 0u, dgen = 0u;
    tx_resolve_tex(tx, c->src_slot, c->src_gen, &sslot, &sgen);
    tx_resolve_tex(tx, c->dst_slot, c->dst_gen, &dslot, &dgen);
    bs_core_pass_desc_t bp;
    bs_mem_zero(tx->mem, &bp, sizeof(bp));
    bp.color_tex_slot     = BS_CORE_NO_COLOR_SLOT;
    bp.depth_tex_slot     = dslot;
    bp.depth_tex_gen      = dgen;
    bp.depth_load_action  = BS_CORE_LOAD_DONT_CARE;
    bp.depth_store_action = BS_CORE_STORE_STORE;
    bp.flags              = c->dst_mip_slice;
    tx->d.begin_pass(tx->d.cb_ctx, &bp);
    bs_core_set_pso_t pso = { drez_pso, drez_gen, 0u, 0u };
    tx_set_pso(tx, enc, &pso);
    bs_core_set_ds_t ds = { VK_INT_DS_BASE + 7u * 2u + 1u, 1u, 0u, 0u }; /* Always + depthWrite=YES */
    tx_set_ds(tx, enc, &ds);
    bs_core_viewport_scissor_t vp = {
        0.0f, 0.0f, (float)c->dst_w, (float)c->dst_h, 0.0f, 1.0f,
        0u, 0u, c->dst_w, c->dst_h, BS_CORE_CULL_NONE, BS_CORE_WINDING_CW
    };
    if (hal->enc_set_viewport_scissor) hal->enc_set_viewport_scissor(enc, &vp);
    tx_set_tex_arg(tx, 0u, sslot, sgen);
    bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
    if (hal->enc_draw) hal->enc_draw(enc, &dr);
    tx->d.end_pass(tx->d.cb_ctx);
}

static void tx_exec_blit_draw(vk_transfer_exec_t *tx, const vk_blit_exec_t *c) {
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    p_vk_images_demote_memoryless(tx->d.tex, c->src_slot);
    p_vk_images_demote_memoryless(tx->d.tex, c->dst_slot);

    struct bs_core_cmd_enc *enc = tx_enc(tx);
    const bs_forge_frame_contract_v1_t *hal = tx->d.frame;
    if (!enc || !hal) return;
    if (c->mode == 2u) { tx_exec_drez_draw(tx, enc, hal, c); return; }

    p_vk_images_ensure_usage(tx->d.tex, c->dst_slot, 2u);
    uint8_t src_tk = BS_CORE_TK_2D;
    bs_tex_id src_tid = p_vk_images_resolve_blit_src(tx->d.tex, c->src_slot, c->src_gen, tx_frame_n(tx), &src_tk);
    uint32_t dslot = 0u, dgen = 0u;
    tx_resolve_tex(tx, c->dst_slot, c->dst_gen, &dslot, &dgen);
    int use_read = (c->mode == 0u || vk_mtl_fmt_is_integer(c->dst_mtl_fmt)) ? 1 : 0;
    vk_blit_pso_kind_t bkind = (src_tk == BS_CORE_TK_3D)
                                 ? (use_read ? VK_BLIT_PSO_3D_NEAR : VK_BLIT_PSO_3D)
                                 : ((src_tk == BS_CORE_TK_2D_ARRAY)
                                      ? (use_read ? VK_BLIT_PSO_2D_ARRAY_NEAR : VK_BLIT_PSO_2D_ARRAY)
                                      : (use_read ? VK_BLIT_PSO_2D_NEAR : VK_BLIT_PSO_2D));
    uint32_t blit_gen = 1u;
    uint32_t blit_pso = p_vk_gfx_pipes_get_blit_pso(tx->d.pso, bkind, c->dst_mtl_fmt, &blit_gen);
    int full_rect = (c->dst_x == 0u && c->dst_y == 0u && c->dst_rw >= c->dst_w && c->dst_rh >= c->dst_h);
    bs_core_pass_desc_t bp;
    bs_mem_zero(tx->mem, &bp, sizeof(bp));
    bp.color_tex_slot = dslot;
    bp.color_tex_gen  = dgen;
    bp.load_action    = full_rect ? BS_CORE_LOAD_DONT_CARE : BS_CORE_LOAD_LOAD;
    bp.store_action   = BS_CORE_STORE_STORE;
    bp.flags          = c->dst_mip_slice;
    tx->d.begin_pass(tx->d.cb_ctx, &bp);

    bs_core_set_pso_t pso = { blit_pso, blit_gen, 0u, 0u };
    tx_set_pso(tx, enc, &pso);
    bs_core_set_ds_t ds = { VK_INT_DS_OFF, 1u, 0u, 0u };
    tx_set_ds(tx, enc, &ds);
    bs_core_viewport_scissor_t vp = {
        (float)c->dst_x, (float)c->dst_y, (float)c->dst_rw, (float)c->dst_rh, 0.0f, 1.0f,
        c->dst_x, c->dst_y, c->dst_rw, c->dst_rh, BS_CORE_CULL_NONE, BS_CORE_WINDING_CW
    };
    if (hal->enc_set_viewport_scissor) hal->enc_set_viewport_scissor(enc, &vp);
    if (hal->enc_set_arg) {
        bs_core_cmd_arg_ids_t arg_t = { BS_CORE_ARG_TEXTURE, 0u, 0u, c->src_slot, c->src_gen, 0u, src_tid.raw };
        hal->enc_set_arg(enc, &arg_t);
        if (!use_read) {
            bs_smp_id sid = p_vk_images_smp_resolve(tx->d.tex, VK_INT_SMP_LINEAR_CLAMP, 1u);
            bs_core_cmd_arg_ids_t arg_s = { BS_CORE_ARG_SAMPLER, 0u, 0u, VK_INT_SMP_LINEAR_CLAMP, 1u, 0u, sid.raw };
            hal->enc_set_arg(enc, &arg_s);
        }
    }
    tx_blit_pc_t pc = {
        .uv_min_x = c->uv_min_x, .uv_min_y = c->uv_min_y, .uv_max_x = c->uv_max_x, .uv_max_y = c->uv_max_y,
        .src_mip_f = (float)c->src_mip, .src_w_f = c->src_w,
        .src_mip_u = c->src_mip, .src_slice_u = c->src_slice,
        .dst_x = (float)c->dst_x, .dst_y = (float)c->dst_y, .dst_rw = (float)c->dst_rw, .dst_rh = (float)c->dst_rh,
        .src_w_dim = c->src_w_dim ? c->src_w_dim : 1u, .src_h_dim = c->src_h_dim ? c->src_h_dim : 1u,
        .src_d_dim = c->src_d_dim ? c->src_d_dim : 1u, .pad0 = 0u,
    };
    tx_inline_bytes(tx, P_VK_BIND_PUSH_BUF_IDX, &pc, (uint32_t)sizeof(pc));
    bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
    if (hal->enc_draw) hal->enc_draw(enc, &dr);
    tx->d.end_pass(tx->d.cb_ctx);
}

/* ============================================================================
 * Public API
 * ============================================================================ */

vk_transfer_exec_t *vk_transfer_exec_create(const vk_transfer_exec_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = NULL;
    vk_transfer_exec_t *tx = (vk_transfer_exec_t *)bs_mem_host_calloc(mem, 1u, sizeof(*tx));
    if (!tx) return NULL;
    tx->mem = mem;
    tx->d   = *deps;
    return tx;
}

void vk_transfer_exec_destroy(vk_transfer_exec_t *tx) {
    if (!tx) return;
    bs_mem_t *mem = tx->mem;
    if (tx->hic_rb_gen != 0u && tx->d.mm) {
        p_vk_kit_buffer_buf_destroy_internal(tx->d.mm, VK_INT_HIC_READBACK_BUF, tx->hic_rb_gen, 0ull);
        tx->hic_rb_gen   = 0u;
        tx->hic_rb_bytes = 0u;
    }
    if (tx->clr_buf_gen != 0u && tx->d.mm) {
        p_vk_kit_buffer_buf_destroy_internal(tx->d.mm, VK_INT_CLR_SCRATCH_BUF, tx->clr_buf_gen, 0ull);
        tx->clr_buf_gen   = 0u;
        tx->clr_buf_bytes = 0u;
    }
    bs_mem_host_free(mem, tx);
}

void vk_transfer_exec_copy_buf(vk_transfer_exec_t *tx, const vk_cmd_copy_buf_t *c) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_MRT | VK_PASS_QUIESCE_DEFERRED);
    bs_core_blit_copy_t bl;
    bs_mem_zero(tx->mem, &bl, sizeof(bl));
    bl.copy_kind = 0u;
    uint32_t s_boff = 0u, d_boff = 0u;
    bs_buf_id sbid = tx_resolve_buf(tx, c->src_slot, c->src_gen, &s_boff);
    bs_buf_id dbid = tx_resolve_buf(tx, c->dst_slot, c->dst_gen, &d_boff);
    bl.src_slot   = c->src_slot;
    bl.src_gen    = c->src_gen;
    bl.dst_slot   = c->dst_slot;
    bl.dst_gen    = c->dst_gen;
    bl.src_offset = c->src_offset + s_boff;
    bl.dst_offset = c->dst_offset + d_boff;
    bl.byte_size  = c->byte_size;
    if (tx->d.mm) {
        int is_fs_tri = 0;
        if (c->dst_offset == 0u && c->byte_size >= 24u && c->byte_size <= 256u) {
            const void *sptr = p_vk_kit_buffer_vbuf_cpu_ptr(tx->d.mm, c->src_slot, c->src_offset, c->byte_size);
            if (sptr) is_fs_tri = p_vk_pass_sched_is_fullscreen_tri_bytes(sptr, c->byte_size) ? 1 : 0;
        }
        p_vk_kit_buffer_vbuf_set_flag(tx->d.mm, c->dst_slot, VK_MEM_VBUF_FLAG_FULLSCREEN_TRI, is_fs_tri);
    }
    tx_blit_copy(tx, &bl, sbid, dbid);
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
    vk_pass_hazards_mark_buf_write(tx->d.hazards);
}

void vk_transfer_exec_update_buf(vk_transfer_exec_t *tx, const vk_cmd_update_buf_t *c) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_MRT | VK_PASS_QUIESCE_DEFERRED);
    vk_pass_hazards_mark_buf_write(tx->d.hazards);
    const void *up_ptr = tx->d.uma_ptr ? tx->d.uma_ptr(tx->d.cb_ctx, &c->data_ref) : NULL;
    if (up_ptr && c->byte_size > 0u) {
        if (tx->d.mm) {
            int is_fs = (c->dst_offset == 0u &&
                         p_vk_pass_sched_is_fullscreen_tri_bytes(up_ptr, c->byte_size)) ? 1 : 0;
            p_vk_kit_buffer_vbuf_set_flag(tx->d.mm, c->dst_slot, VK_MEM_VBUF_FLAG_FULLSCREEN_TRI, is_fs);
        }
        uint32_t d_boff = 0u;
        bs_buf_id dbid = tx_resolve_buf(tx, c->dst_slot, c->dst_gen, &d_boff);
        if (tx->d.frame->emit_upload_buf(tx->d.rg, tx_enc(tx), dbid,
                                     c->dst_offset + d_boff, up_ptr, c->byte_size) == BS_ANVIL_OK) {
            vk_pass_hazards_mark_global_dirty(tx->d.hazards);
        }
    }
}

static void tx_dispatch_fill_buf_words(vk_transfer_exec_t *tx, bs_buf_id bid,
                                       uint32_t dslot, uint32_t dgen,
                                       uint32_t byte_off, uint32_t word_cnt, uint32_t fill_u32) {
    if (!tx || word_cnt == 0u) return;
    if (!tx->fill_buf_booted) {
        tx->fill_buf_booted = 1u;
        uint32_t dummy = 0u;
        if (tx->d.submit_async) tx->d.submit_async(tx->d.cb_ctx, tx->d.job_boot_fill_buf, &dummy, 4u);
    }
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    const uint32_t kMaxWordsPerDispatch = 65535u * 256u;
    uint32_t done_words = 0u;
    while (done_words < word_cnt) {
        uint32_t n = word_cnt - done_words;
        if (n > kMaxWordsPerDispatch) n = kMaxWordsPerDispatch;
        tx_set_buf_arg(tx, 19u, bid, byte_off + done_words * 4u, dslot, dgen);
        uint32_t pc[4] = { n, fill_u32, 0u, 0u };
        tx_inline_bytes(tx, 22u, pc, sizeof(pc));
        bs_core_dispatch_t dp = {
            VK_INT_FILL_CPSO, 1u, (n + 255u) / 256u, 1u, 1u, 256u, 1u, 1u
        };
        tx_dispatch(tx, enc, &dp);
        done_words += n;
    }
}

void vk_transfer_exec_fill_buf(vk_transfer_exec_t *tx, const vk_cmd_fill_buf_t *c) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    vk_pass_hazards_mark_buf_write(tx->d.hazards);
    uint64_t buf_sz = 0ull;
    vk_mem_vbuf_info_t dbi;
    if (tx->d.mm && p_vk_kit_buffer_vbuf_get_info(tx->d.mm, c->dst_slot, &dbi)) {
        buf_sz = (uint64_t)dbi.byte_size;
    }
    uint64_t fill_bytes = c->byte_size;
    if (buf_sz > 0ull) {
        if (c->dst_offset >= buf_sz) return;
        uint64_t avail = buf_sz - c->dst_offset;
        if (fill_bytes == UINT64_MAX || fill_bytes > avail) fill_bytes = avail;
    } else if (fill_bytes == UINT64_MAX) {
        return;
    }
    fill_bytes &= ~3ull;
    uint32_t word_cnt = (uint32_t)(fill_bytes >> 2);
    if (word_cnt == 0u) return;
    uint32_t boff = 0u;
    bs_buf_id bid = tx_resolve_buf(tx, c->dst_slot, c->dst_gen, &boff);
    tx_dispatch_fill_buf_words(tx, bid, c->dst_slot, c->dst_gen, (uint32_t)c->dst_offset + boff, word_cnt, c->fill_u32);
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
    if (tx->d.on_comp_dirty) tx->d.on_comp_dirty(tx->d.cb_ctx);
}

void vk_transfer_exec_copy_buf_to_img(vk_transfer_exec_t *tx, const vk_cmd_copy_buf_to_img_t *c) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    uint32_t dst_vid = p_vk_images_resolve_plane(tx->d.tex, c->dst_slot, c->aspect_mask);
    (void)p_vk_images_demote_memoryless(tx->d.tex, dst_vid);
    p_vk_images_mark_written(tx->d.tex, dst_vid);

    vk_img_buf_layout_t lay_info;
    tx_calc_img_buf_layout(tx, dst_vid, c->aspect_mask, c->ext_w, c->ext_h, c->ext_d,
                           c->buf_row_length, c->buf_img_height, c->off_z, c->base_layer, c->layer_count,
                           &lay_info);
    uint32_t dx = (c->off_x > 0) ? (uint32_t)c->off_x : 0u;
    if (lay_info.is_packed_422) dx >>= 1;
    uint32_t dy = (c->off_y > 0) ? (uint32_t)c->off_y : 0u;
    uint32_t dst_xy = ((dy & 0xFFFFu) << 16) | (dx & 0xFFFFu);

    bs_buf_id sbid = { 0ull };
    uint32_t s_slot = c->src_slot, s_gen = c->src_gen, s_boff = 0u;
    if (c->src_slot == 0xFFFFFFFFu) {
        s_gen = 0u;
    } else {
        sbid = tx_resolve_buf(tx, c->src_slot, c->src_gen, &s_boff);
    }
    uint32_t d_slot = 0u, d_gen = 0u;
    tx_resolve_tex(tx, dst_vid, c->dst_gen, &d_slot, &d_gen);
    if (p_vk_images_note_upload(tx->d.tex, dst_vid, 0)) {
        tx_resolve_tex(tx, dst_vid, c->dst_gen, &d_slot, &d_gen);
    }

    for (uint32_t lay = 0u; lay < lay_info.slice_cnt; lay++) {
        bs_core_blit_copy_t bl;
        bs_mem_zero(tx->mem, &bl, sizeof(bl));
        bl.copy_kind     = 2u;
        bl.src_slot      = s_slot;
        bl.src_gen       = s_gen;
        bl.dst_slot      = d_slot;
        bl.dst_gen       = d_gen;
        bl.src_offset    = (uint32_t)(c->buf_offset + (uint64_t)lay * (uint64_t)lay_info.layer_stride) + s_boff;
        bl.dst_offset    = dst_xy;
        bl.width         = lay_info.w;
        bl.height        = lay_info.h_px;
        bl.bytes_per_row = lay_info.bpr;
        bl.byte_size     = lay_info.r_aspect;
        bl.reserved      = (c->mip_level & 0xFFFFu) | (((lay_info.base_slice + lay) & 0xFFFFu) << 16);
        tx_blit_copy(tx, &bl, sbid, (bs_buf_id){ 0ull });
    }
    if (tx->d.vol && tx->d.vol_vt && __builtin_expect(tx->d.vol_vt->has_volumes(tx->d.vol) && d_slot != 0u, 0)) {
        uint64_t ptag = ((uint64_t)d_slot << 32) | (uint64_t)d_gen;
        tx->d.vol_vt->mark_parent_written(tx->d.vol, ptag, c->mip_level, 1u);
    }
    const vk_linear_buf_copy_desc_t lin_cp = {
        .src_buf = sbid, .src_slot = s_slot, .src_gen = s_gen,
        .src_base_off = c->buf_offset + (uint64_t)s_boff,
        .aspect_mask = c->aspect_mask, .mip = c->mip_level, .dx = dx, .dy = dy,
        .w = lay_info.w, .h = lay_info.h_px, .src_bpr = lay_info.bpr,
        .src_layer_stride = lay_info.layer_stride, .base_slice = lay_info.base_slice,
        .slice_cnt = lay_info.slice_cnt,
    };
    if (!p_vk_images_copy_buf_to_linear_slab(tx->d.tex, dst_vid, &lin_cp)) {
        p_vk_images_sync_linear_img(tx->d.tex, dst_vid, 1, tx_frame_n(tx));
    }
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
}

static void tx_check_slice_trunc(vk_transfer_exec_t *tx, uint32_t base_sl, uint32_t base_dl,
                                 uint32_t lc, uint32_t dst_slot, const char *op) {
    uint32_t src_hi = (lc > 0u) ? (base_sl + lc - 1u) : base_sl;
    uint32_t dst_hi = (lc > 0u) ? (base_dl + lc - 1u) : base_dl;
    if (__builtin_expect(src_hi > 4095u || dst_hi > 4095u, 0)) {
        uint32_t det = (src_hi & 0xFFFFu) | ((dst_hi & 0xFFFFu) << 16);
        bs_nibbler_fault(tx->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "slice_truncation", op,
                         dst_slot, lc, BS_NIB_FMT_U16_PAIR, "dst_src_hi", det);
    }
}

static void tx_note_copy_tex_result(vk_transfer_exec_t *tx, uint32_t src_vid, uint32_t dst_vid,
                                    uint32_t ss, uint32_t ds, int swapped, int used_later) {
    if (!tx) return;
    if (__builtin_expect(tx->d.diag != NULL, 0)) {
        vk_diag_capture_on_copy_img(tx->d.diag, src_vid, dst_vid, ss, ds, swapped, used_later);
    }
    if (!swapped) return;
    vk_tex_info_t si, di;
    uint32_t sv = p_vk_images_get_info(tx->d.tex, src_vid, &si) ? si.view_ref_cnt : 0u;
    uint32_t dv = p_vk_images_get_info(tx->d.tex, dst_vid, &di) ? di.view_ref_cnt : 0u;
    if (sv != 0u || dv != 0u) {
        bs_nibbler_fault(tx->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "p3b_swap_with_views",
                         __func__, src_vid, dst_vid, BS_NIB_FMT_U16_PAIR, "s_d_views",
                         ((sv & 0xFFFFu) << 16) | (dv & 0xFFFFu));
    }
}

static void tx_copy_img_plane(vk_transfer_exec_t *tx, const vk_cmd_copy_img_t *c,
                              uint32_t src_vid, uint32_t dst_vid, uint32_t div_x, uint32_t div_y,
                              uint64_t fn, const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                              const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    p_vk_images_sync_linear_img(tx->d.tex, src_vid, 0, fn);
    p_vk_images_demote_memoryless(tx->d.tex, src_vid);
    p_vk_images_demote_memoryless(tx->d.tex, dst_vid);

    vk_tex_info_t sti, dti;
    int has_s = p_vk_images_get_info(tx->d.tex, src_vid, &sti);
    int has_d = p_vk_images_get_info(tx->d.tex, dst_vid, &dti);
    int s_3d = (has_s && sti.is_3d) ? 1 : 0;
    int d_3d = (has_d && dti.is_3d) ? 1 : 0;
    uint32_t src_layers = (has_s && sti.array_layers) ? (uint32_t)sti.array_layers : 1u;
    uint32_t base_sl = s_3d ? ((c->src_z > 0) ? (uint32_t)c->src_z : 0u) : c->src_base_layer;
    uint32_t base_dl = d_3d ? ((c->dst_z > 0) ? (uint32_t)c->dst_z : 0u) : c->dst_base_layer;
    uint32_t lc      = (s_3d || d_3d) ? (c->ext_d ? c->ext_d : 1u)
                                      : (c->src_layer_count ? c->src_layer_count : 1u);
    if (!(s_3d || d_3d) && lc == 0xFFFFFFFFu) lc = (src_layers > base_sl) ? (src_layers - base_sl) : 1u;
    if (lc == 0u) lc = 1u;

    uint32_t sx = (c->src_x > 0) ? ((uint32_t)c->src_x / div_x) : 0u;
    uint32_t sy = (c->src_y > 0) ? ((uint32_t)c->src_y / div_y) : 0u;
    uint32_t dx = (c->dst_x > 0) ? ((uint32_t)c->dst_x / div_x) : 0u;
    uint32_t dy = (c->dst_y > 0) ? ((uint32_t)c->dst_y / div_y) : 0u;
    uint32_t ew = c->ext_w ? ((c->ext_w + div_x - 1u) / div_x) : 0u;
    uint32_t eh = c->ext_h ? ((c->ext_h + div_y - 1u) / div_y) : 0u;
    if (has_s && sti.is_packed_422) {
        sx >>= 1;
        if (ew > 0u) { ew = (ew + 1u) >> 1; if (ew == 0u) ew = 1u; }
    }
    if (has_d && dti.is_packed_422) dx >>= 1;

    uint32_t src_xy = ((sy & 0xFFFFu) << 16) | (sx & 0xFFFFu);
    uint32_t dst_xy = ((dy & 0xFFFFu) << 16) | (dx & 0xFFFFu);
    uint32_t sg = c->src_gen, dg = c->dst_gen;
    uint32_t ss = p_vk_images_rg_slot(tx->d.tex, src_vid, sg, fn, &sg);
    uint32_t ds = p_vk_images_rg_slot(tx->d.tex, dst_vid, dg, fn, &dg);
    int used_later = base ? vk_cmd_liveness_used_later(tx->d.liveness, base, after_off, byte_len,
                                                       c->src_slot, bound_ds, bound_comp_ds) : 1;
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (!enc) return;
    tx_check_slice_trunc(tx, base_sl, base_dl, lc, dst_vid, __func__);
    for (uint32_t lay = 0u; lay < lc; lay++) {
        uint32_t msp = BS_CORE_T2T_PACK(c->src_mip, base_sl + lay, c->dst_mip, base_dl + lay);
        int swapped = tx->d.frame->copy_tex(tx->d.rg, enc, ss, sg, src_xy, ds, dg, dst_xy,
                          ew, eh, msp, used_later || (lay + 1u < lc));
        tx_note_copy_tex_result(tx, src_vid, dst_vid, ss, ds, swapped, used_later);
    }
    p_vk_images_mark_written(tx->d.tex, dst_vid);
    p_vk_images_sync_linear_img(tx->d.tex, dst_vid, 1, fn);
}

void vk_transfer_exec_copy_img(vk_transfer_exec_t *tx, const vk_cmd_copy_img_t *c,
                               const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    uint64_t fn = tx_frame_n(tx);
    vk_tex_info_t sti, dti;
    int has_s = p_vk_images_get_info(tx->d.tex, c->src_slot, &sti);
    int has_d = p_vk_images_get_info(tx->d.tex, c->dst_slot, &dti);
    int whole_mp = (has_s && has_d && sti.plane_count >= 2u && dti.plane_count == sti.plane_count &&
                    vk_mtl_ycbcr_plane_idx(c->src_aspect) < 0 && vk_mtl_ycbcr_plane_idx(c->dst_aspect) < 0);
    if (whole_mp) {
        vk_ycbcr_fmt_info_t yi;
        uint32_t cx = vk_mtl_ycbcr_fmt_info(sti.vk_format, &yi) ? (uint32_t)yi.chroma_div_x : 1u;
        uint32_t cy = vk_mtl_ycbcr_fmt_info(sti.vk_format, &yi) ? (uint32_t)yi.chroma_div_y : 1u;
        for (uint32_t p = 0u; p < (uint32_t)sti.plane_count && p < 3u; p++) {
            uint32_t pasp = VK_WIRE_ASPECT_PLANE_0 << p;
            uint32_t sv = p_vk_images_resolve_plane(tx->d.tex, c->src_slot, pasp);
            uint32_t dv = p_vk_images_resolve_plane(tx->d.tex, c->dst_slot, pasp);
            tx_copy_img_plane(tx, c, sv, dv, p ? cx : 1u, p ? cy : 1u,
                              fn, base, after_off, byte_len, bound_ds, bound_comp_ds);
        }
    } else {
        uint32_t sv = p_vk_images_resolve_plane(tx->d.tex, c->src_slot, c->src_aspect);
        uint32_t dv = p_vk_images_resolve_plane(tx->d.tex, c->dst_slot, c->dst_aspect);
        tx_copy_img_plane(tx, c, sv, dv, 1u, 1u, fn, base, after_off, byte_len, bound_ds, bound_comp_ds);
    }
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
}

void vk_transfer_exec_copy_img_to_buf(vk_transfer_exec_t *tx, const vk_cmd_copy_img_to_buf_t *c) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    uint32_t src_vid = p_vk_images_resolve_plane(tx->d.tex, c->src_slot, c->aspect_mask);
    p_vk_images_sync_linear_img(tx->d.tex, src_vid, 0, tx_frame_n(tx));
    vk_pass_hazards_mark_buf_write(tx->d.hazards);
    p_vk_images_demote_memoryless(tx->d.tex, src_vid);

    vk_img_buf_layout_t lay_info;
    tx_calc_img_buf_layout(tx, src_vid, c->aspect_mask, c->ext_w, c->ext_h, c->ext_d,
                           c->buf_row_length, c->buf_img_height, c->off_z, c->base_layer, c->layer_count,
                           &lay_info);
    uint32_t sx     = (c->off_x > 0) ? (uint32_t)c->off_x : 0u;
    if (lay_info.is_packed_422) sx >>= 1;
    uint32_t sy     = (c->off_y > 0) ? (uint32_t)c->off_y : 0u;
    uint32_t src_xy = ((sy & 0xFFFFu) << 16) | (sx & 0xFFFFu);

    uint32_t s_slot = 0u, s_gen = 0u, d_boff = 0u;
    tx_resolve_tex(tx, src_vid, c->src_gen, &s_slot, &s_gen);
    bs_buf_id dbid = tx_resolve_buf(tx, c->dst_slot, c->dst_gen, &d_boff);

    for (uint32_t lay = 0u; lay < lay_info.slice_cnt; lay++) {
        bs_core_blit_copy_t bl;
        bs_mem_zero(tx->mem, &bl, sizeof(bl));
        bl.copy_kind     = 1u;
        bl.src_slot      = s_slot;
        bl.src_gen       = s_gen;
        bl.dst_slot      = c->dst_slot;
        bl.dst_gen       = c->dst_gen;
        bl.src_offset    = src_xy;
        bl.dst_offset    = (uint32_t)(c->buf_offset + (uint64_t)lay * (uint64_t)lay_info.layer_stride) + d_boff;
        bl.width         = lay_info.w;
        bl.height        = lay_info.h_px;
        bl.bytes_per_row = lay_info.bpr;
        bl.byte_size     = lay_info.r_aspect;
        bl.reserved      = (c->mip_level & 0xFFFFu) | (((lay_info.base_slice + lay) & 0xFFFFu) << 16);
        tx_blit_copy(tx, &bl, (bs_buf_id){ 0ull }, dbid);
    }
}

static int tx_ensure_internal_scratch_buf(vk_transfer_exec_t *tx, uint32_t slot,
                                          uint32_t *io_gen, uint32_t *io_bytes, uint32_t need_bytes) {
    const uint32_t kMinBytes = 64u * 1024u;
    if (!tx || !tx->d.mm || !io_gen || !io_bytes || need_bytes == 0u) return 0;
    if (*io_gen != 0u && *io_bytes >= need_bytes) return 1;
    if (*io_gen != 0u) {
        p_vk_kit_buffer_buf_destroy_internal(tx->d.mm, slot, *io_gen, tx_frame_n(tx) + 1ull);
    }
    uint32_t cap = (need_bytes < kMinBytes) ? kMinBytes : ((need_bytes + 4095u) & ~4095u);
    uint32_t next_gen = *io_gen + 1u;
    if (next_gen == 0u) next_gen = 1u;
    bs_buf_id bid = p_vk_kit_buffer_buf_create_internal(tx->d.mm, slot, next_gen, cap, NULL, 0u, 0ull);
    if (!BS_BUF_ID_IS_VALID(bid)) {
        *io_gen   = 0u;
        *io_bytes = 0u;
        return 0;
    }
    *io_gen   = next_gen;
    *io_bytes = cap;
    return 1;
}

static int tx_ensure_hic_readback_buf(vk_transfer_exec_t *tx, uint32_t need_bytes) {
    return tx_ensure_internal_scratch_buf(tx, VK_INT_HIC_READBACK_BUF,
                                          &tx->hic_rb_gen, &tx->hic_rb_bytes, need_bytes);
}

static uint32_t tx_encode_rgb9e5(float r_in, float g_in, float b_in) {
    const float kMax = 65408.0f;
    float r = !(r_in > 0.0f) ? 0.0f : (r_in > kMax ? kMax : r_in);
    float g = !(g_in > 0.0f) ? 0.0f : (g_in > kMax ? kMax : g_in);
    float b = !(b_in > 0.0f) ? 0.0f : (b_in > kMax ? kMax : b_in);
    float mc = (r > g) ? r : g;
    if (b > mc) mc = b;
    if (mc <= 0.0f) return 0u;
    int exp_p = 0;
    if (mc >= (1.0f / 65536.0f)) {
        uint32_t mbits = 0u;
        bs_mem_copy(NULL, &mbits, 4u, &mc, 4u);
        exp_p = (int)((mbits >> 23) & 0xFFu) - 127 + 16;
        if (exp_p < 0)  exp_p = 0;
        if (exp_p > 31) exp_p = 31;
    }
    uint32_t inv_bits = (uint32_t)(151 - exp_p) << 23;
    float inv_denom = 0.0f;
    bs_mem_copy(NULL, &inv_denom, 4u, &inv_bits, 4u);
    if ((uint32_t)(mc * inv_denom + 0.5f) == 512u && exp_p < 31) {
        exp_p++;
        inv_denom *= 0.5f;
    }
    uint32_t rm = (uint32_t)(r * inv_denom + 0.5f); if (rm > 511u) rm = 511u;
    uint32_t gm = (uint32_t)(g * inv_denom + 0.5f); if (gm > 511u) gm = 511u;
    uint32_t bm = (uint32_t)(b * inv_denom + 0.5f); if (bm > 511u) bm = 511u;
    return rm | (gm << 9) | (bm << 18) | ((uint32_t)exp_p << 27);
}

static uint32_t tx_pack_non_rt_clear_u32(uint32_t clr_mf, uint32_t vk_fmt, const float rgba[4]) {
    if (clr_mf == 1u) { /* MTLPixelFormatA8Unorm */
        float a = !(rgba[3] > 0.0f) ? 0.0f : (rgba[3] > 1.0f ? 1.0f : rgba[3]);
        uint32_t a8 = (uint32_t)(a * 255.0f + 0.5f);
        if (a8 > 255u) a8 = 255u;
        return a8 * 0x01010101u;
    }
    if (vk_fmt == 3u) { /* VK_FORMAT_B4G4R4A4_UNORM_PACK16 (SWIZZLE_BGRA over ABGR4Unorm) */
        uint32_t ch[4];
        for (int i = 0; i < 4; i++) {
            float v = !(rgba[i] > 0.0f) ? 0.0f : (rgba[i] > 1.0f ? 1.0f : rgba[i]);
            ch[i] = (uint32_t)(v * 15.0f + 0.5f);
            if (ch[i] > 15u) ch[i] = 15u;
        }
        uint32_t p16 = (ch[2] << 12) | (ch[1] << 8) | (ch[0] << 4) | ch[3];
        return p16 | (p16 << 16);
    }
    if (clr_mf == 93u) { /* MTLPixelFormatRGB9E5Float */
        return tx_encode_rgb9e5(rgba[0], rgba[1], rgba[2]);
    }
    return 0u;
}

static void tx_clear_non_rt_color_img(vk_transfer_exec_t *tx, const vk_cmd_clear_img_t *c,
                                      const vk_tex_info_t *cti, uint32_t clr_mf,
                                      uint32_t pslot, uint32_t pgen, uint32_t mc, uint32_t lc) {
    const uint32_t kMaxClrBufBytes = 4u * 1024u * 1024u;
    uint32_t bpp = vk_mtl_fmt_bpp(tx->d.frame, clr_mf);
    if (bpp == 0u || bpp > 4u) return;
    uint32_t base_w = (cti->width  >> c->base_mip) ? (cti->width  >> c->base_mip) : 1u;
    uint32_t base_h = (cti->height >> c->base_mip) ? (cti->height >> c->base_mip) : 1u;
    uint32_t base_bpr = (base_w * bpp + 3u) & ~3u;
    uint32_t max_band_h = (base_bpr > 0u) ? (kMaxClrBufBytes / base_bpr) : 1u;
    if (max_band_h == 0u) max_band_h = 1u;
    uint32_t fill_h = (base_h < max_band_h) ? base_h : max_band_h;
    uint32_t fill_bytes = (base_bpr * fill_h + 3u) & ~3u;
    if (fill_bytes == 0u ||
        !tx_ensure_internal_scratch_buf(tx, VK_INT_CLR_SCRATCH_BUF,
                                        &tx->clr_buf_gen, &tx->clr_buf_bytes, fill_bytes)) {
        return;
    }
    bs_buf_id clr_bid = p_vk_kit_buffer_buf_resolve_internal(tx->d.mm, VK_INT_CLR_SCRATCH_BUF, tx->clr_buf_gen);
    uint32_t fill_u32 = tx_pack_non_rt_clear_u32(clr_mf, cti->vk_format, c->rgba);
    tx_dispatch_fill_buf_words(tx, clr_bid, VK_INT_CLR_SCRATCH_BUF, tx->clr_buf_gen, 0u, fill_bytes >> 2, fill_u32);
    if (tx->d.on_comp_dirty) tx->d.on_comp_dirty(tx->d.cb_ctx);

    int c_is_3d = cti->is_3d ? 1 : 0;
    uint32_t c_depth = (c_is_3d && cti->depth) ? (uint32_t)cti->depth : 1u;
    for (uint32_t m = 0u; m < mc; m++) {
        uint32_t mip = c->base_mip + m;
        uint32_t mw  = (cti->width  >> mip) ? (cti->width  >> mip) : 1u;
        uint32_t mh  = (cti->height >> mip) ? (cti->height >> mip) : 1u;
        uint32_t bpr = (mw * bpp + 3u) & ~3u;
        uint32_t bh  = (bpr > 0u) ? (fill_bytes / bpr) : 1u;
        if (bh == 0u) bh = 1u;
        uint32_t eff_lc = c_is_3d ? ((c_depth >> mip) ? (c_depth >> mip) : 1u) : lc;
        uint32_t eff_bl = c_is_3d ? 0u : c->base_layer;
        for (uint32_t l = 0u; l < eff_lc; l++) {
            uint32_t lay = eff_bl + l;
            for (uint32_t y = 0u; y < mh; y += bh) {
                uint32_t rows = (y + bh <= mh) ? bh : (mh - y);
                bs_core_blit_copy_t bl;
                bs_mem_zero(tx->mem, &bl, sizeof(bl));
                bl.copy_kind     = 2u;
                bl.src_slot      = VK_INT_CLR_SCRATCH_BUF;
                bl.src_gen       = tx->clr_buf_gen;
                bl.dst_slot      = pslot;
                bl.dst_gen       = pgen;
                bl.src_offset    = 0u;
                bl.dst_offset    = (y & 0xFFFFu) << 16;
                bl.width         = mw;
                bl.height        = rows;
                bl.bytes_per_row = bpr;
                bl.reserved      = (mip & 0xFFFFu) | ((lay & 0xFFFFu) << 16);
                tx_blit_copy(tx, &bl, clr_bid, (bs_buf_id){ 0ull });
            }
        }
    }
}

int vk_transfer_exec_host_read_image(vk_transfer_exec_t *tx, const vk_ask_host_img_read_in_t *in,
                                     void *dst_uma, uint32_t out_cap, uint32_t *out_bytes) {
    if (out_bytes) *out_bytes = 0u;
    if (!tx || !in || !dst_uma || out_cap == 0u || in->src_slot == 0u ||
        !tx->d.mm || !tx->d.commit_and_wait) return 0;

    uint32_t src_vid = p_vk_images_resolve_plane(tx->d.tex, in->src_slot, in->aspect_mask);
    vk_img_buf_layout_t lay;
    tx_calc_img_buf_layout(tx, src_vid, in->aspect_mask, in->ext_w, in->ext_h, in->ext_d,
                           in->buf_row_length, in->buf_img_height, in->off_z, in->base_layer,
                           in->layer_count, &lay);
    uint64_t blit_bytes = (uint64_t)lay.layer_stride * (uint64_t)lay.slice_cnt;
    uint32_t copy_bytes = (in->byte_size > 0u && in->byte_size < out_cap) ? in->byte_size : out_cap;
    uint64_t need64     = (blit_bytes > (uint64_t)copy_bytes) ? blit_bytes : (uint64_t)copy_bytes;
    if (need64 == 0ull || need64 > 0x7FFFFFFFull) return 0;
    if (!tx_ensure_hic_readback_buf(tx, (uint32_t)need64)) return 0;

    p_vk_images_sync_linear_img(tx->d.tex, src_vid, 0, tx_frame_n(tx));
    vk_cmd_copy_img_to_buf_t cmd;
    bs_mem_zero(tx->mem, &cmd, sizeof(cmd));
    cmd.src_slot       = in->src_slot;
    cmd.src_gen        = in->src_gen ? in->src_gen : 1u;
    cmd.dst_slot       = VK_INT_HIC_READBACK_BUF;
    cmd.dst_gen        = tx->hic_rb_gen;
    cmd.buf_row_length = in->buf_row_length;
    cmd.buf_offset     = 0ull;
    cmd.buf_img_height = in->buf_img_height;
    cmd.aspect_mask    = in->aspect_mask;
    cmd.mip_level      = in->mip_level;
    cmd.base_layer     = in->base_layer;
    cmd.layer_count    = in->layer_count;
    cmd.off_x          = in->off_x;
    cmd.off_y          = in->off_y;
    cmd.off_z          = in->off_z;
    cmd.ext_w          = in->ext_w;
    cmd.ext_h          = in->ext_h;
    cmd.ext_d          = in->ext_d;
    vk_transfer_exec_copy_img_to_buf(tx, &cmd);
    tx->d.commit_and_wait(tx->d.cb_ctx);

    uint64_t buf_sz = 0ull;
    const void *cpu = p_vk_kit_buffer_int_buf_cpu_ptr(tx->d.mm, VK_INT_HIC_READBACK_BUF, tx->hic_rb_gen, &buf_sz);
    if (!cpu || buf_sz < (uint64_t)copy_bytes) return 0;
    bs_mem_copy(tx->mem, dst_uma, out_cap, cpu, copy_bytes);
    if (out_bytes) *out_bytes = copy_bytes;
    return 1;
}

void vk_transfer_exec_clear_img(vk_transfer_exec_t *tx, const vk_cmd_clear_img_t *c) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    p_vk_images_demote_memoryless(tx->d.tex, c->img_slot);
    int is_swap = p_vk_images_is_swapchain(tx->d.tex, c->img_slot);
    vk_tex_info_t cti;
    int has_c = p_vk_images_get_info(tx->d.tex, c->img_slot, &cti);
    uint32_t swap_fmt = p_vk_images_swapchain_mtl_fmt(tx->d.tex);
    uint32_t clr_mf0 = c->color_fmt
        ? vk_map_vk_fmt_to_mtl(c->color_fmt)
        : ((has_c && cti.pixel_format) ? cti.pixel_format
                                       : (is_swap ? swap_fmt : BS_CORE_FMT_RGBA8_UNORM));
    int non_rt_color = (!c->is_depth && !is_swap && has_c &&
                        (!vk_mtl_fmt_supports_render_target(tx->d.frame, clr_mf0) || cti.vk_format == 3u)) ? 1 : 0;
    if (!c->is_depth && !is_swap && !non_rt_color) {
        p_vk_images_ensure_usage(tx->d.tex, c->img_slot, 2u);
        has_c = p_vk_images_get_info(tx->d.tex, c->img_slot, &cti);
    }
    int c_is_3d = (!c->is_depth && has_c && cti.is_3d) ? 1 : 0;
    uint32_t c_depth = (c_is_3d && cti.depth) ? (uint32_t)cti.depth : 1u;
    uint32_t tm = (has_c && cti.mip_levels)   ? cti.mip_levels   : 1u;
    uint32_t tl = (has_c && cti.array_layers) ? (uint32_t)cti.array_layers : 1u;
    uint32_t pslot = 0u, pgen = 0u;
    tx_resolve_tex(tx, c->img_slot, c->img_gen, &pslot, &pgen);
    uint32_t rt_gen = 1u;
    tx_swap_info(tx, NULL, NULL, &rt_gen);
    if (is_swap) pgen = rt_gen;

    uint32_t mc = c->mip_count;
    if (mc == 0xFFFFFFFFu || mc == 0u || (uint64_t)c->base_mip + (uint64_t)mc > (uint64_t)tm) {
        mc = (tm > c->base_mip) ? (tm - c->base_mip) : 1u;
    }
    uint32_t lc = c->layer_count;
    if (lc == 0xFFFFFFFFu || lc == 0u || (uint64_t)c->base_layer + (uint64_t)lc > (uint64_t)tl) {
        lc = (tl > c->base_layer) ? (tl - c->base_layer) : 1u;
    }
    if (non_rt_color) {
        tx_clear_non_rt_color_img(tx, c, &cti, clr_mf0, pslot, pgen, mc, lc);
        p_vk_images_note_rt_pass(tx->d.tex, c->img_slot, tx_flip_seq(tx), 1);
        p_vk_images_mark_written(tx->d.tex, c->img_slot);
        p_vk_images_sync_linear_img(tx->d.tex, c->img_slot, 1, tx_frame_n(tx));
        vk_pass_hazards_mark_global_dirty(tx->d.hazards);
        return;
    }
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    for (uint32_t m = 0u; m < mc; m++) {
        uint32_t mip = c->base_mip + m;
        uint32_t eff_lc = c_is_3d ? ((c_depth >> mip) ? (c_depth >> mip) : 1u) : lc;
        uint32_t eff_bl = c_is_3d ? 0u : c->base_layer;
        for (uint32_t l = 0u; l < eff_lc; l++) {
            uint32_t lay = eff_bl + l;
            bs_core_pass_desc_t bp;
            bs_mem_zero(tx->mem, &bp, sizeof(bp));
            if (!c->is_depth) {
                uint32_t raw_c[4];
                bs_mem_copy(tx->mem, raw_c, sizeof(raw_c), c->rgba, 16u);
                uint32_t clr_mf = c->color_fmt
                    ? vk_map_vk_fmt_to_mtl(c->color_fmt)
                    : ((has_c && cti.pixel_format) ? cti.pixel_format
                                                   : (is_swap ? swap_fmt : BS_CORE_FMT_RGBA8_UNORM));
                bp.color_tex_slot     = pslot;
                bp.color_tex_gen      = pgen;
                bp.load_action        = BS_CORE_LOAD_CLEAR;
                bp.store_action       = BS_CORE_STORE_STORE;
                vk_rp_encode_clear_color_mtl(clr_mf, raw_c, bp.clear_rgba);
                bp.depth_load_action  = BS_CORE_LOAD_DONT_CARE;
                bp.depth_store_action = BS_CORE_STORE_DONT_CARE;
                bp.flags              = (mip & 0xFu) | ((lay & 0xFFFu) << 4);
            } else {
                int clr_d = (c->aspect_mask & 2u) != 0u;
                int clr_s = (c->aspect_mask & 4u) != 0u;
                uint32_t sload = clr_s ? BS_CORE_LOAD_CLEAR : BS_CORE_LOAD_LOAD;
                bp.color_tex_slot     = BS_CORE_NO_COLOR_SLOT;
                bp.color_tex_gen      = 0u;
                bp.depth_tex_slot     = pslot;
                bp.depth_tex_gen      = pgen;
                bp.load_action        = BS_CORE_LOAD_DONT_CARE;
                bp.store_action       = BS_CORE_STORE_DONT_CARE;
                bp.depth_load_action  = (clr_d ? BS_CORE_LOAD_CLEAR : BS_CORE_LOAD_LOAD) |
                                        0x100u | (sload << 4) | ((c->stencil & 0xFFu) << 16);
                bp.depth_store_action = BS_CORE_STORE_STORE | 0x100u | (BS_CORE_STORE_STORE << 4);
                bp.clear_depth        = c->depth;
                bp.flags              = ((mip & 0xFu) << 16) | ((lay & 0xFFFu) << 20);
            }
            if (tx->d.vol && tx->d.vol_vt) tx->d.vol_vt->sync_to_parent_all(tx->d.vol, enc);
            tx->d.begin_pass(tx->d.cb_ctx, &bp);
            tx->d.end_pass(tx->d.cb_ctx);
        }
    }
    p_vk_images_note_rt_pass(tx->d.tex, c->img_slot, tx_flip_seq(tx), 1);
    p_vk_images_mark_written(tx->d.tex, c->img_slot);
    p_vk_images_sync_linear_img(tx->d.tex, c->img_slot, 1, tx_frame_n(tx));
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
}

typedef struct tx_int_resolve_plan {
    uint32_t sslot;
    uint32_t sgen;
    uint32_t dslot;
    uint32_t dgen;
    uint32_t pso_slot;
    uint32_t pso_gen;
    uint32_t dmip;
    uint32_t dx, dy, rw, rh;
    int32_t  ox, oy;
    uint32_t lc;
    uint32_t src_layer;
    uint32_t dst_layer;
    int      full_cov;
} tx_int_resolve_plan_t;

static int tx_resolve_int_prepare(vk_transfer_exec_t *tx, const vk_int_resolve_desc_t *rd,
                                  tx_int_resolve_plan_t *out) {
    p_vk_images_demote_memoryless(tx->d.tex, rd->src_vtex);
    p_vk_images_demote_memoryless(tx->d.tex, rd->dst_vtex);
    p_vk_images_ensure_usage(tx->d.tex, rd->src_vtex, 1u);
    p_vk_images_ensure_usage(tx->d.tex, rd->dst_vtex, 2u);
    vk_tex_info_t sti, dti;
    int has_s = p_vk_images_get_info(tx->d.tex, rd->src_vtex, &sti);
    int has_d = p_vk_images_get_info(tx->d.tex, rd->dst_vtex, &dti);
    uint32_t fmt = vk_mtl_fmt_is_integer(rd->dst_mtl_fmt) ? rd->dst_mtl_fmt
                 : ((has_d && vk_mtl_fmt_is_integer(dti.pixel_format)) ? dti.pixel_format
                    : (has_s ? sti.pixel_format : 0u));
    if (!vk_mtl_fmt_is_integer(fmt)) return 0;
    tx_resolve_tex(tx, rd->src_vtex, rd->src_gen, &out->sslot, &out->sgen);
    tx_resolve_tex(tx, rd->dst_vtex, rd->dst_gen, &out->dslot, &out->dgen);
    if (out->sslot == 0u || out->dslot == 0u) return 0;
    uint32_t dmip = (has_d && dti.mip_levels > 0u && rd->dst_mip >= dti.mip_levels) ? 0u : (uint32_t)rd->dst_mip;
    uint32_t dmw  = (has_d && dti.width)  ? (dti.width  >> dmip) : (has_s ? sti.width  : 1u);
    uint32_t dmh  = (has_d && dti.height) ? (dti.height >> dmip) : (has_s ? sti.height : 1u);
    if (dmw == 0u) dmw = 1u;
    if (dmh == 0u) dmh = 1u;
    uint32_t dx = rd->dst_x, dy = rd->dst_y;
    uint32_t rw = rd->width ? rd->width : dmw, rh = rd->height ? rd->height : dmh;
    if (dx >= dmw || dy >= dmh) return 0;
    if (dx + rw > dmw) rw = dmw - dx;
    if (dy + rh > dmh) rh = dmh - dy;
    if (rw == 0u || rh == 0u) return 0;
    vk_blit_pso_kind_t kind = p_vk_images_is_msaa_array(tx->d.tex, rd->src_vtex)
                                ? VK_BLIT_PSO_IREZ_2D_ARRAY : VK_BLIT_PSO_IREZ_2D;
    out->pso_slot  = p_vk_gfx_pipes_get_blit_pso(tx->d.pso, kind, fmt, &out->pso_gen);
    out->dmip      = dmip;
    out->dx        = dx; out->dy = dy; out->rw = rw; out->rh = rh;
    out->ox        = rd->src_x - (int32_t)dx;
    out->oy        = rd->src_y - (int32_t)dy;
    out->lc        = rd->layer_count ? (uint32_t)rd->layer_count : 1u;
    out->src_layer = (uint32_t)rd->src_layer;
    out->dst_layer = (uint32_t)rd->dst_layer;
    out->full_cov  = (!rd->is_subrect && dx == 0u && dy == 0u && rw >= dmw && rh >= dmh) ? 1 : 0;
    return 1;
}

static void tx_resolve_int_encode_pass(vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc,
                                       const tx_int_resolve_plan_t *p, uint32_t lay) {
    const bs_forge_frame_contract_v1_t *hal = tx->d.frame;
    bs_core_pass_desc_t rbp;
    bs_mem_zero(tx->mem, &rbp, sizeof(rbp));
    rbp.color_tex_slot     = p->dslot;
    rbp.color_tex_gen      = p->dgen;
    rbp.load_action        = p->full_cov ? BS_CORE_LOAD_DONT_CARE : BS_CORE_LOAD_LOAD;
    rbp.store_action       = BS_CORE_STORE_STORE;
    rbp.depth_load_action  = BS_CORE_LOAD_DONT_CARE;
    rbp.depth_store_action = BS_CORE_STORE_DONT_CARE;
    rbp.flags              = (p->dmip & 0xFu) | (((p->dst_layer + lay) & 0xFFFu) << 4);
    tx->d.begin_pass(tx->d.cb_ctx, &rbp);
    bs_core_set_pso_t pso = { p->pso_slot, p->pso_gen, 0u, 0u };
    tx_set_pso(tx, enc, &pso);
    bs_core_set_ds_t ds = { VK_INT_DS_OFF, 1u, 0u, 0u };
    tx_set_ds(tx, enc, &ds);
    bs_core_viewport_scissor_t vp = {
        (float)p->dx, (float)p->dy, (float)p->rw, (float)p->rh, 0.0f, 1.0f,
        p->dx, p->dy, p->rw, p->rh, BS_CORE_CULL_NONE, BS_CORE_WINDING_CW
    };
    if (hal->enc_set_viewport_scissor) hal->enc_set_viewport_scissor(enc, &vp);
    tx_set_tex_arg(tx, 0u, p->sslot, p->sgen);
    int32_t pc[4] = { (int32_t)(p->src_layer + lay), p->ox, p->oy, 0 };
    tx_inline_bytes(tx, P_VK_BIND_PUSH_BUF_IDX, pc, (uint32_t)sizeof(pc));
    bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
    if (hal->enc_draw) hal->enc_draw(enc, &dr);
    tx->d.end_pass(tx->d.cb_ctx);
}

static void tx_resolve_ds_compat_copy(vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc,
                                      const vk_int_resolve_desc_t *rd) {
    uint32_t dslot = 0u, dgen = 0u;
    tx_resolve_tex(tx, rd->dst_vtex, rd->dst_gen, &dslot, &dgen);
    if (dslot == 0u || rd->src_vtex == 0u) return;
    vk_tex_info_t dti;
    uint32_t w = 1u, h = 1u;
    if (p_vk_images_get_info(tx->d.tex, rd->dst_vtex, &dti)) {
        w = (dti.width  >> rd->dst_mip) ? (dti.width  >> rd->dst_mip) : 1u;
        h = (dti.height >> rd->dst_mip) ? (dti.height >> rd->dst_mip) : 1u;
    }
    tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_BLIT_BIT);
    bs_core_blit_copy_t cp;
    bs_mem_zero(tx->mem, &cp, sizeof(cp));
    cp.copy_kind = 3u;
    cp.src_slot  = rd->src_vtex;
    cp.src_gen   = rd->src_gen;
    cp.dst_slot  = dslot;
    cp.dst_gen   = dgen;
    cp.width     = w;
    cp.height    = h;
    cp.reserved  = BS_CORE_T2T_PACK(0u, 0u, rd->dst_mip, rd->dst_layer);
    tx_blit_copy(tx, &cp, (bs_buf_id){ 0ull }, (bs_buf_id){ 0ull });
    tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT);
    vk_pass_hazards_mark_vtex_dirty(tx->d.hazards, rd->dst_vtex, dslot);
}

void vk_transfer_exec_resolve_int_msaa(vk_transfer_exec_t *tx, const vk_int_resolve_desc_t *rd) {
    if (!tx || !rd || rd->src_vtex == 0u || rd->dst_vtex == 0u) return;
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (!enc || !tx->d.frame) return;
    if (rd->is_ds_compat) {
        tx_resolve_ds_compat_copy(tx, enc, rd);
        return;
    }
    tx_int_resolve_plan_t plan;
    bs_mem_zero(tx->mem, &plan, sizeof(plan));
    if (!tx_resolve_int_prepare(tx, rd, &plan)) return;
    if (tx->d.vol && tx->d.vol_vt) tx->d.vol_vt->sync_to_parent_all(tx->d.vol, enc);
    tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_FRAGMENT_BIT);
    for (uint32_t lay = 0u; lay < plan.lc; lay++) {
        tx_resolve_int_encode_pass(tx, enc, &plan, lay);
    }
    if (tx->d.restore_push) tx->d.restore_push(tx->d.cb_ctx);
    vk_pass_hazards_mark_vtex_dirty(tx->d.hazards, rd->dst_vtex, plan.dslot);
}

static void tx_resolve_msaa_color(vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc,
                                  const vk_cmd_resolve_img_t *c, const vk_tex_info_t *sti,
                                  const vk_tex_info_t *dti, int has_s, int has_d,
                                  uint32_t base_sl, uint32_t base_dl, uint32_t lc) {
    uint32_t sslot = 0u, sgen = 0u, dslot = 0u, dgen = 0u, rt_gen = 1u;
    tx_resolve_tex(tx, c->src_slot, c->src_gen, &sslot, &sgen);
    tx_resolve_tex(tx, c->dst_slot, c->dst_gen, &dslot, &dgen);
    tx_swap_info(tx, NULL, NULL, &rt_gen);
    if (p_vk_images_is_swapchain(tx->d.tex, c->dst_slot)) dgen = rt_gen;
    uint32_t smw = (has_s && sti->width)  ? (sti->width  >> c->src_mip) : 1u; if (!smw) smw = 1u;
    uint32_t smh = (has_s && sti->height) ? (sti->height >> c->src_mip) : 1u; if (!smh) smh = 1u;
    uint32_t dmw = (has_d && dti->width)  ? (dti->width  >> c->dst_mip) : smw; if (!dmw) dmw = 1u;
    uint32_t dmh = (has_d && dti->height) ? (dti->height >> c->dst_mip) : smh; if (!dmh) dmh = 1u;
    uint32_t sx = (c->src_x > 0) ? (uint32_t)c->src_x : 0u, sy = (c->src_y > 0) ? (uint32_t)c->src_y : 0u;
    uint32_t dx = (c->dst_x > 0) ? (uint32_t)c->dst_x : 0u, dy = (c->dst_y > 0) ? (uint32_t)c->dst_y : 0u;
    uint32_t rw = c->ext_w ? c->ext_w : smw, rh = c->ext_h ? c->ext_h : smh;
    int need_sub = (sx != 0u || sy != 0u || dx != 0u || dy != 0u || rw < smw || rh < smh || smw != dmw || smh != dmh);
    if ((has_s && vk_mtl_fmt_is_integer(sti->pixel_format)) || (has_d && vk_mtl_fmt_is_integer(dti->pixel_format))) {
        vk_int_resolve_desc_t rd = {
            .src_vtex = c->src_slot, .src_gen = c->src_gen, .dst_vtex = c->dst_slot, .dst_gen = c->dst_gen,
            .dst_mtl_fmt = (has_d && vk_mtl_fmt_is_integer(dti->pixel_format)) ? dti->pixel_format : (has_s ? sti->pixel_format : 0u),
            .src_mip = (uint16_t)c->src_mip, .src_layer = (uint16_t)base_sl, .dst_mip = (uint16_t)c->dst_mip,
            .dst_layer = (uint16_t)base_dl, .layer_count = (uint16_t)lc, .is_subrect = (uint16_t)(need_sub ? 1u : 0u),
            .src_x = (int32_t)sx, .src_y = (int32_t)sy, .dst_x = dx, .dst_y = dy, .width = rw, .height = rh,
        };
        vk_transfer_exec_resolve_int_msaa(tx, &rd);
        tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
        vk_pass_hazards_mark_global_dirty(tx->d.hazards);
        return;
    }
    uint32_t res_slot = dslot, res_gen = dgen;
    if (need_sub && has_s) {
        (void)p_vk_images_ensure_resolve_tmp(tx->d.tex, smw, smh, sti->pixel_format, tx_frame_n(tx), &res_slot, &res_gen);
    }
    int use_tmp = (need_sub && res_slot == VK_INT_RESOLVE_TMP_TEX);
    for (uint32_t lay = 0u; lay < lc; lay++) {
        bs_core_pass_desc_t bp;
        bs_mem_zero(tx->mem, &bp, sizeof(bp));
        bp.color_tex_slot = sslot; bp.color_tex_gen = sgen;
        bp.resolve_tex_slot = res_slot; bp.resolve_tex_gen = res_gen;
        bp.load_action = BS_CORE_LOAD_LOAD; bp.store_action = BS_CORE_STORE_DONT_CARE;
        bp.depth_load_action = BS_CORE_LOAD_DONT_CARE; bp.depth_store_action = BS_CORE_STORE_DONT_CARE;
        bp.flags = (c->src_mip & 0xFu) | (((base_sl + lay) & 0xFFFu) << 4);
        if (!use_tmp) bp.resolve_mip_slice = 0x80000000u | (c->dst_mip & 0xFu) | (((base_dl + lay) & 0xFFFu) << 4);
        if (tx->d.vol && tx->d.vol_vt) tx->d.vol_vt->sync_to_parent_all(tx->d.vol, enc);
        tx->d.begin_pass(tx->d.cb_ctx, &bp);
        tx->d.end_pass(tx->d.cb_ctx);
        if (use_tmp) {
            tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_BLIT_BIT);
            bs_core_blit_copy_t cp;
            bs_mem_zero(tx->mem, &cp, sizeof(cp));
            cp.copy_kind = 3u; cp.src_slot = res_slot; cp.src_gen = res_gen; cp.dst_slot = dslot; cp.dst_gen = dgen;
            cp.src_offset = ((sy & 0xFFFFu) << 16) | (sx & 0xFFFFu);
            cp.dst_offset = ((dy & 0xFFFFu) << 16) | (dx & 0xFFFFu);
            cp.width = rw; cp.height = rh; cp.reserved = BS_CORE_T2T_PACK(0u, 0u, c->dst_mip, base_dl + lay);
            (void)vk_mtl_emit_blit(tx->d.frame, tx->d.rg, p_vk_images_resolve_id_cb, tx->d.tex, enc, &cp,
                                   (bs_buf_id){ 0ull }, (bs_buf_id){ 0ull });
        }
    }
    tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_BLIT_BIT,
                                BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
    if (use_tmp) p_vk_images_release_transient_slot(tx->d.tex, res_slot, tx_frame_n(tx));
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
}

void vk_transfer_exec_resolve_img(vk_transfer_exec_t *tx, const vk_cmd_resolve_img_t *c,
                                  const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                                  const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    uint64_t fn = tx_frame_n(tx);
    p_vk_images_sync_linear_img(tx->d.tex, c->src_slot, 0, fn);
    p_vk_images_demote_memoryless(tx->d.tex, c->src_slot);
    p_vk_images_demote_memoryless(tx->d.tex, c->dst_slot);

    vk_tex_info_t sti, dti;
    int has_s = p_vk_images_get_info(tx->d.tex, c->src_slot, &sti);
    int has_d = p_vk_images_get_info(tx->d.tex, c->dst_slot, &dti);
    uint32_t sample_cnt = (has_s && sti.sample_count > 1u) ? sti.sample_count : 1u;
    int s_3d = (has_s && sti.is_3d) ? 1 : 0, d_3d = (has_d && dti.is_3d) ? 1 : 0;
    uint32_t src_layers = (has_s && sti.array_layers) ? (uint32_t)sti.array_layers : 1u;
    uint32_t base_sl = s_3d ? ((c->src_z > 0) ? (uint32_t)c->src_z : 0u) : c->src_base_layer;
    uint32_t base_dl = d_3d ? ((c->dst_z > 0) ? (uint32_t)c->dst_z : 0u) : c->dst_base_layer;
    uint32_t lc      = (s_3d || d_3d) ? (c->ext_d ? c->ext_d : 1u)
                                      : (c->src_layer_count ? c->src_layer_count : 1u);
    if (!(s_3d || d_3d) && lc == 0xFFFFFFFFu) lc = (src_layers > base_sl) ? (src_layers - base_sl) : 1u;
    if (lc == 0u) lc = 1u;

    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (sample_cnt > 1u) {
        tx_resolve_msaa_color(tx, enc, c, &sti, &dti, has_s, has_d, base_sl, base_dl, lc);
    } else {
        uint32_t sx = (c->src_x > 0) ? (uint32_t)c->src_x : 0u, sy = (c->src_y > 0) ? (uint32_t)c->src_y : 0u;
        uint32_t dx = (c->dst_x > 0) ? (uint32_t)c->dst_x : 0u, dy = (c->dst_y > 0) ? (uint32_t)c->dst_y : 0u;
        uint32_t src_xy = ((sy & 0xFFFFu) << 16) | (sx & 0xFFFFu), dst_xy = ((dy & 0xFFFFu) << 16) | (dx & 0xFFFFu);
        uint32_t sg = c->src_gen, dg = c->dst_gen;
        uint32_t ss = p_vk_images_rg_slot(tx->d.tex, c->src_slot, sg, fn, &sg);
        uint32_t ds = p_vk_images_rg_slot(tx->d.tex, c->dst_slot, dg, fn, &dg);
        int used_later = vk_cmd_liveness_used_later(tx->d.liveness, base, after_off, byte_len,
                                                    c->src_slot, bound_ds, bound_comp_ds);
        tx_check_slice_trunc(tx, base_sl, base_dl, lc, c->dst_slot, __func__);
        for (uint32_t lay = 0u; lay < lc; lay++) {
            uint32_t msp = BS_CORE_T2T_PACK(c->src_mip, base_sl + lay, c->dst_mip, base_dl + lay);
            int swapped = tx->d.frame->copy_tex(tx->d.rg, enc, ss, sg, src_xy, ds, dg, dst_xy,
                              c->ext_w, c->ext_h, msp, used_later || (lay + 1u < lc));
            tx_note_copy_tex_result(tx, c->src_slot, c->dst_slot, ss, ds, swapped, used_later);
        }
    }
    p_vk_images_mark_written(tx->d.tex, c->dst_slot);
    p_vk_images_sync_linear_img(tx->d.tex, c->dst_slot, 1, fn);
}

static void tx_blit_exec_copy_1to1(vk_transfer_exec_t *tx, const vk_cmd_blit_img_t *c,
                                   uint32_t sx, uint32_t sy, uint32_t dx, uint32_t dy,
                                   uint32_t rw, uint32_t rh, uint32_t smip, uint32_t dmip,
                                   uint32_t base_sl, uint32_t base_dl, uint32_t lc, uint64_t fn,
                                   const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                                   const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    p_vk_images_demote_memoryless(tx->d.tex, c->src_slot);
    p_vk_images_demote_memoryless(tx->d.tex, c->dst_slot);
    uint32_t sg = c->src_gen, dg = c->dst_gen;
    uint32_t ss = p_vk_images_rg_slot(tx->d.tex, c->src_slot, sg, fn, &sg);
    uint32_t ds = p_vk_images_rg_slot(tx->d.tex, c->dst_slot, dg, fn, &dg);
    uint32_t src_xy = ((sy & 0xFFFFu) << 16) | (sx & 0xFFFFu);
    uint32_t dst_xy = ((dy & 0xFFFFu) << 16) | (dx & 0xFFFFu);
    int used_later  = vk_cmd_liveness_used_later(tx->d.liveness, base, after_off, byte_len,
                                                 c->src_slot, bound_ds, bound_comp_ds);
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    tx_check_slice_trunc(tx, base_sl, base_dl, lc, c->dst_slot, __func__);
    for (uint32_t lay = 0u; lay < lc; lay++) {
        uint32_t msp = BS_CORE_T2T_PACK(smip, base_sl + lay, dmip, base_dl + lay);
        int swapped = tx->d.frame->copy_tex(tx->d.rg, enc, ss, sg, src_xy, ds, dg, dst_xy,
                              rw, rh, msp, used_later || (lay + 1u < lc));
        tx_note_copy_tex_result(tx, c->src_slot, c->dst_slot, ss, ds, swapped, used_later);
    }
}

static void tx_blit_exec_shader_layers(vk_transfer_exec_t *tx, const vk_blit_exec_t *tmpl,
                                       uint32_t dmip, uint32_t base_sl, uint32_t base_dl, uint32_t lc,
                                       int32_t sz0, int32_t sz1, uint32_t smd) {
    for (uint32_t lay = 0u; lay < lc; lay++) {
        vk_blit_exec_t ex = *tmpl;
        ex.dst_mip_slice = (dmip & 0xFu) | (((base_dl + lay) & 0xFFFu) << 4);
        ex.src_slice     = ex.is_3d ? 0u : (base_sl + lay);
        ex.src_w         = ex.is_3d
                             ? (((float)sz0 + ((float)lay + 0.5f) * (float)(sz1 - sz0) / (float)lc) / (float)smd)
                             : 0.0f;
        tx_exec_blit_draw(tx, &ex);
    }
    if (tx->d.restore_push) tx->d.restore_push(tx->d.cb_ctx);
}

void vk_transfer_exec_blit_img(vk_transfer_exec_t *tx, const vk_cmd_blit_img_t *c,
                               const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    if (!tx || !c) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    uint64_t fn = tx_frame_n(tx);
    p_vk_images_sync_linear_img(tx->d.tex, c->src_slot, 0, fn);

    vk_tex_info_t sti, dti;
    int has_s = p_vk_images_get_info(tx->d.tex, c->src_slot, &sti);
    int has_d = p_vk_images_get_info(tx->d.tex, c->dst_slot, &dti);
    uint32_t sw = 800u, sh = 600u;
    tx_swap_info(tx, &sw, &sh, NULL);
    uint32_t swap_fmt = p_vk_images_swapchain_mtl_fmt(tx->d.tex);

    int s_swap = p_vk_images_is_swapchain(tx->d.tex, c->src_slot);
    int d_swap = p_vk_images_is_swapchain(tx->d.tex, c->dst_slot);
    uint32_t s_mf = (has_s && sti.pixel_format) ? sti.pixel_format : (s_swap ? swap_fmt : 0u);
    uint32_t d_mf = (has_d && dti.pixel_format) ? dti.pixel_format : (d_swap ? swap_fmt : 0u);
    uint32_t s_w  = s_swap ? sw : (has_s && sti.width  ? sti.width  : 1u);
    uint32_t s_h  = s_swap ? sh : (has_s && sti.height ? sti.height : 1u);
    uint32_t d_w  = d_swap ? sw : (has_d && dti.width  ? dti.width  : 1u);
    uint32_t d_h  = d_swap ? sh : (has_d && dti.height ? dti.height : 1u);

    uint32_t smip = c->src_mip, dmip = c->dst_mip;
    uint32_t smw  = s_w >> smip; if (smw == 0u) smw = 1u;
    uint32_t smh  = s_h >> smip; if (smh == 0u) smh = 1u;
    uint32_t dmw  = d_w >> dmip; if (dmw == 0u) dmw = 1u;
    uint32_t dmh  = d_h >> dmip; if (dmh == 0u) dmh = 1u;

    int32_t sx0 = c->src_x0, sy0 = c->src_y0, sx1 = c->src_x1, sy1 = c->src_y1;
    int32_t dx0 = c->dst_x0, dy0 = c->dst_y0, dx1 = c->dst_x1, dy1 = c->dst_y1;
    float u0 = (float)sx0 / (float)smw, u1 = (float)sx1 / (float)smw;
    float v0 = (float)sy0 / (float)smh, v1 = (float)sy1 / (float)smh;
    if (dx1 < dx0) { int32_t t = dx0; dx0 = dx1; dx1 = t; float ft = u0; u0 = u1; u1 = ft; }
    if (dy1 < dy0) { int32_t t = dy0; dy0 = dy1; dy1 = t; float ft = v0; v0 = v1; v1 = ft; }
    if (dx1 <= dx0 || dy1 <= dy0) return;

    uint32_t dst_x  = (dx0 > 0) ? (uint32_t)dx0 : 0u;
    uint32_t dst_y  = (dy0 > 0) ? (uint32_t)dy0 : 0u;
    uint32_t dst_rw = (uint32_t)(dx1 - dx0);
    uint32_t dst_rh = (uint32_t)(dy1 - dy0);
    int s_3d = (has_s && sti.is_3d) ? 1 : 0;
    int d_3d = (has_d && dti.is_3d) ? 1 : 0;
    int32_t sz0 = c->src_z0, sz1 = c->src_z1, dz0 = c->dst_z0, dz1 = c->dst_z1;
    if (dz1 < dz0) { int32_t t = dz0; dz0 = dz1; dz1 = t; t = sz0; sz0 = sz1; sz1 = t; }
    uint32_t base_sl = s_3d ? ((sz0 > 0) ? (uint32_t)sz0 : 0u) : c->src_base_layer;
    uint32_t base_dl = d_3d ? ((dz0 > 0) ? (uint32_t)dz0 : 0u) : c->dst_base_layer;
    uint32_t src_layers = (has_s && sti.array_layers) ? (uint32_t)sti.array_layers : 1u;
    uint32_t lc = (s_3d || d_3d) ? ((dz1 > dz0) ? (uint32_t)(dz1 - dz0) : 1u) : c->src_layer_count;
    if (!(s_3d || d_3d) && lc == 0xFFFFFFFFu) {
        lc = (src_layers > c->src_base_layer) ? (src_layers - c->src_base_layer) : 1u;
    }
    if (lc == 0u) lc = 1u;

    int32_t rw_s = sx1 - sx0;
    int32_t rh_s = sy1 - sy0;
    int z_1to1   = (!(s_3d || d_3d)) || (sz0 >= 0 && sz1 > sz0 && (uint32_t)(sz1 - sz0) == lc);
    int same_swz = ((has_s && sti.vk_format == 3u) == (has_d && dti.vk_format == 3u));
    if (s_mf != 0u && s_mf == d_mf && same_swz && z_1to1 &&
        rw_s > 0 && rh_s > 0 && (uint32_t)rw_s == dst_rw && (uint32_t)rh_s == dst_rh &&
        sx0 >= 0 && sy0 >= 0 && u0 <= u1 && v0 <= v1) {
        tx_blit_exec_copy_1to1(tx, c, (uint32_t)sx0, (uint32_t)sy0, dst_x, dst_y,
                               (uint32_t)rw_s, (uint32_t)rh_s, smip, dmip, base_sl, base_dl, lc, fn,
                               base, after_off, byte_len, bound_ds, bound_comp_ds);
    } else {
        uint32_t smd = (has_s && (sti.depth >> smip)) ? (uint32_t)(sti.depth >> smip) : 1u;
        vk_blit_exec_t ex;
        bs_mem_zero(tx->mem, &ex, sizeof(ex));
        ex.src_slot    = c->src_slot; ex.src_gen = c->src_gen;
        ex.dst_slot    = c->dst_slot; ex.dst_gen = c->dst_gen;
        ex.dst_mtl_fmt = d_mf;        ex.dst_w   = dmw;       ex.dst_h   = dmh;
        ex.src_mip     = smip;        ex.is_3d   = (uint32_t)s_3d;
        ex.src_w_dim   = smw;         ex.src_h_dim = smh;         ex.src_d_dim = smd;
        ex.mode        = (c->filter == 1u /* VK_FILTER_LINEAR */) ? 1u : 0u;
        ex.dst_x       = dst_x;       ex.dst_y   = dst_y;     ex.dst_rw  = dst_rw; ex.dst_rh = dst_rh;
        ex.uv_min_x    = u0;          ex.uv_min_y = v0;       ex.uv_max_x = u1;    ex.uv_max_y = v1;
        tx_blit_exec_shader_layers(tx, &ex, dmip, base_sl, base_dl, lc, sz0, sz1, smd);
    }
    p_vk_images_mark_written(tx->d.tex, c->dst_slot);
    p_vk_images_sync_linear_img(tx->d.tex, c->dst_slot, 1, fn);
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
}

/* ============================================================================
 * Sampler YCbCr Conversion Compute Sync (BS_SMELTER_UTIL_YCBCR)
 * ============================================================================ */

typedef struct tx_ycbcr_pc {
    uint32_t dst_w, dst_h, dst_layers, src_base_layer;
    uint32_t src_mip, dst_mip, layout_kind, flags;
    uint32_t chroma_w, chroma_h, conv_swizzle, view_swizzle;
    float    row0[4];
    float    row1[4];
    float    row2[4];
} tx_ycbcr_pc_t;
static_assert(sizeof(tx_ycbcr_pc_t) == 96u);

typedef struct tx_ycbcr_cpso_spec {
    uint32_t    util_kind;
    uint32_t    cpso_slot;
    const char *entry;
} tx_ycbcr_cpso_spec_t;

static const tx_ycbcr_cpso_spec_t kTxYcbcrCpsos[4] = {
    { BS_SMELTER_UTIL_YCBCR, VK_INT_YCBCR_2D_2D_CPSO,   "cs_ycbcr_2d_2d"   },
    { 0u,                    VK_INT_YCBCR_2DA_2D_CPSO,  "cs_ycbcr_2da_2d"  },
    { 0u,                    VK_INT_YCBCR_2D_2DA_CPSO,  "cs_ycbcr_2d_2da"  },
    { 0u,                    VK_INT_YCBCR_2DA_2DA_CPSO, "cs_ycbcr_2da_2da" },
};

/* Model coeffs [Kr_cr, Kg_cb, Kg_cr, Kb_cb] indexed by (model - 2): 709, 601, 2020 */
static constexpr float kTxYcbcrModelCoeffs[3][4] = {
    { 1.5748f, 0.13397432f / 0.7152f, 0.33480248f / 0.7152f, 1.8556f }, /* ITU-R BT.709  */
    { 1.4020f, 0.20200800f / 0.5870f, 0.41919800f / 0.5870f, 1.7720f }, /* ITU-R BT.601  */
    { 1.4746f, 0.11156702f / 0.6780f, 0.38737742f / 0.6780f, 1.8814f }, /* ITU-R BT.2020 */
};

static int tx_ycbcr_boot_cpsos(vk_transfer_exec_t *tx) {
    if (tx->ycbcr_cpso_booted) return 1;
    if (!tx->d.comp) return 0;
    for (uint32_t i = 0u; i < 4u; i++) {
        if (p_vk_shader_sched_boot_util_cpso(tx->d.comp, kTxYcbcrCpsos[i].util_kind, VK_INT_YCBCR_LIB_SLOT,
                                       kTxYcbcrCpsos[i].cpso_slot, kTxYcbcrCpsos[i].entry, 1) != BS_FORGE_OK) {
            return 0;
        }
    }
    tx->ycbcr_cpso_booted = 1u;
    return 1;
}

static void tx_ycbcr_build_matrix(uint32_t vk_fmt, const vk_wire_ycbcr_cfg_t *cfg,
                                  float row0[4], float row1[4], float row2[4]) {
    if (cfg->model == 0u) { /* VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY */
        row0[0] = 1.0f; row0[1] = 0.0f; row0[2] = 0.0f; row0[3] = 0.0f;
        row1[0] = 0.0f; row1[1] = 1.0f; row1[2] = 0.0f; row1[3] = 0.0f;
        row2[0] = 0.0f; row2[1] = 0.0f; row2[2] = 1.0f; row2[3] = 0.0f;
        return;
    }
    uint8_t raw_b[3] = { 8u, 8u, 8u };
    vk_mtl_unorm_channel_bits(vk_fmt, raw_b);
    uint32_t b[3];
    for (uint32_t c = 0u; c < 3u; c++) {
        uint32_t sw = (cfg->conv_swizzle >> (c * 4u)) & 0xFu;
        uint32_t sc = (sw >= 3u && sw <= 5u) ? (sw - 3u) : c;
        b[c] = (raw_b[sc] > 0u) ? (uint32_t)raw_b[sc] : 8u;
    }
    float sr = 1.0f, sg = 1.0f, sb = 1.0f, br = 0.0f, bg = 0.0f, bb = 0.0f;
    if (cfg->range == 1u) { /* VK_SAMPLER_YCBCR_RANGE_ITU_NARROW */
        uint32_t b0 = (b[0] >= 8u) ? b[0] : 8u, b1 = (b[1] >= 8u) ? b[1] : 8u, b2 = (b[2] >= 8u) ? b[2] : 8u;
        sr = (float)((1u << b0) - 1u) / (224.0f * (float)(1u << (b0 - 8u))); br = -128.0f / 224.0f;
        sg = (float)((1u << b1) - 1u) / (219.0f * (float)(1u << (b1 - 8u))); bg =  -16.0f / 219.0f;
        sb = (float)((1u << b2) - 1u) / (224.0f * (float)(1u << (b2 - 8u))); bb = -128.0f / 224.0f;
    } else { /* VK_SAMPLER_YCBCR_RANGE_ITU_FULL */
        br = -(float)(1u << (b[0] - 1u)) / (float)((1u << b[0]) - 1u);
        bb = -(float)(1u << (b[2] - 1u)) / (float)((1u << b[2]) - 1u);
    }
    if (cfg->model == 1u || cfg->model > 4u) { /* YCBCR_IDENTITY */
        row0[0] = sr;   row0[1] = 0.0f; row0[2] = 0.0f; row0[3] = br;
        row1[0] = 0.0f; row1[1] = sg;   row1[2] = 0.0f; row1[3] = bg;
        row2[0] = 0.0f; row2[1] = 0.0f; row2[2] = sb;   row2[3] = bb;
        return;
    }
    const float *k = kTxYcbcrModelCoeffs[cfg->model - 2u];
    row0[0] =  k[0] * sr; row0[1] = sg; row0[2] =  0.0f;      row0[3] = bg + k[0] * br;
    row1[0] = -k[2] * sr; row1[1] = sg; row1[2] = -k[1] * sb; row1[3] = bg - k[1] * bb - k[2] * br;
    row2[0] =  0.0f;      row2[1] = sg; row2[2] =  k[3] * sb; row2[3] = bg + k[3] * bb;
}

static void tx_ycbcr_dispatch_item(vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc,
                                   const vk_ycbcr_sync_item_t *it) {
    uint32_t cpso = VK_INT_YCBCR_2D_2D_CPSO + (it->src_is_array ? 1u : 0u) + (it->dst_is_array ? 2u : 0u);
    uint32_t flags = ((it->chroma_div_x > 1u) ? 1u : 0u) | ((it->chroma_div_y > 1u) ? 2u : 0u) |
                     ((it->cfg.x_chroma == 1u) ? 4u : 0u) | ((it->cfg.y_chroma == 1u) ? 8u : 0u) |
                     ((it->cfg.chroma_filter == 1u) ? 16u : 0u);
    for (uint32_t k = 0u; k < 3u; k++) {
        tx_set_tex_arg(tx, k, it->src_phys_slot[k], it->src_phys_gen[k]);
    }
    tx_set_tex_arg(tx, 3u, it->dst_phys_slot, it->dst_phys_gen);
    tx_ycbcr_pc_t pc;
    bs_mem_zero(tx->mem, &pc, sizeof(pc));
    pc.dst_layers     = it->dst_layers;
    pc.src_base_layer = it->src_base_layer;
    pc.layout_kind    = it->layout_kind;
    pc.flags          = flags;
    pc.conv_swizzle   = it->cfg.conv_swizzle;
    pc.view_swizzle   = it->view_swizzle;
    tx_ycbcr_build_matrix(it->parent_vk_fmt, &it->cfg, pc.row0, pc.row1, pc.row2);
    for (uint32_t m = 0u; m < it->dst_mips; m++) {
        uint32_t mw = it->dst_w >> m; if (mw == 0u) mw = 1u;
        uint32_t mh = it->dst_h >> m; if (mh == 0u) mh = 1u;
        uint32_t cw = (it->chroma_div_x > 1u) ? ((mw >= it->chroma_div_x) ? (mw / it->chroma_div_x) : 1u) : mw;
        uint32_t ch = (it->chroma_div_y > 1u) ? ((mh >= it->chroma_div_y) ? (mh / it->chroma_div_y) : 1u) : mh;
        pc.dst_w = mw; pc.dst_h = mh; pc.src_mip = it->src_base_mip + m; pc.dst_mip = m;
        pc.chroma_w = cw; pc.chroma_h = ch;
        tx_inline_bytes(tx, 22u, &pc, (uint32_t)sizeof(pc));
        bs_core_dispatch_t dp = { cpso, 1u, (mw + 7u) >> 3, (mh + 7u) >> 3, it->dst_layers, 8u, 8u, 1u };
        tx_dispatch(tx, enc, &dp);
    }
    p_vk_images_mark_ycbcr_synced(tx->d.tex, it->view_vtex, it->parent_epoch);
}

typedef struct tx_repack_pc {
    uint32_t dw, dh, dd, base_l;
    uint32_t src_mip, dst_mip, pad0, pad1;
} tx_repack_pc_t;
static_assert(sizeof(tx_repack_pc_t) == 32u);

static const tx_ycbcr_cpso_spec_t kTxRepackCpsos[6] = {
    { BS_SMELTER_UTIL_REPACK_TEX, VK_INT_REPACK_F_2D_CPSO,   "cs_repack_f_2d"        },
    { 0u,                         VK_INT_REPACK_F_2DA_CPSO,  "cs_repack_f_2da"       },
    { 0u,                         VK_INT_REPACK_F_3D_CPSO,   "cs_repack_f_3d"        },
    { 0u,                         VK_INT_REPACK_B5_2D_CPSO,  "cs_repack_bgr5a1_2d"   },
    { 0u,                         VK_INT_REPACK_B5_2DA_CPSO, "cs_repack_bgr5a1_2da"  },
    { 0u,                         VK_INT_REPACK_B5_3D_CPSO,  "cs_repack_bgr5a1_3d"   },
};

static int tx_repack_boot_cpsos(vk_transfer_exec_t *tx) {
    if (tx->repack_cpso_booted) return 1;
    if (!tx->d.comp) return 0;
    for (uint32_t i = 0u; i < 6u; i++) {
        if (p_vk_shader_sched_boot_util_cpso(tx->d.comp, kTxRepackCpsos[i].util_kind, VK_INT_REPACK_TEX_LIB_SLOT,
                                             kTxRepackCpsos[i].cpso_slot, kTxRepackCpsos[i].entry, 1) != BS_FORGE_OK) {
            return 0;
        }
    }
    tx->repack_cpso_booted = 1u;
    return 1;
}

static void tx_repack_dispatch_item(vk_transfer_exec_t *tx, struct bs_core_cmd_enc *enc,
                                    const vk_ycbcr_sync_item_t *it) {
    uint32_t dim  = (it->src_dim < 3u) ? (uint32_t)it->src_dim : 0u;
    uint32_t base = (it->shadow_kind == VK_TEX_SHADOW_BORDER_BGR5A1) ? VK_INT_REPACK_B5_2D_CPSO : VK_INT_REPACK_F_2D_CPSO;
    uint32_t cpso = base + dim;
    tx_set_tex_arg(tx, 0u, it->src_phys_slot[0], it->src_phys_gen[0]);
    tx_set_tex_arg(tx, 1u, it->dst_phys_slot, it->dst_phys_gen);
    tx_repack_pc_t pc;
    bs_mem_zero(tx->mem, &pc, sizeof(pc));
    pc.base_l = (dim == 1u) ? it->src_base_layer : 0u;
    for (uint32_t m = 0u; m < it->dst_mips; m++) {
        uint32_t mw = it->dst_w >> m; if (mw == 0u) mw = 1u;
        uint32_t mh = it->dst_h >> m; if (mh == 0u) mh = 1u;
        uint32_t md = (dim == 2u) ? (it->dst_d >> m) : ((dim == 1u) ? it->dst_layers : 1u);
        if (md == 0u) md = 1u;
        pc.dw = mw; pc.dh = mh; pc.dd = md;
        pc.src_mip = it->src_base_mip + m;
        pc.dst_mip = m;
        tx_inline_bytes(tx, 22u, &pc, (uint32_t)sizeof(pc));
        bs_core_dispatch_t dp = { cpso, 1u, (mw + 7u) >> 3, (mh + 7u) >> 3, md, 8u, 8u, 1u };
        tx_dispatch(tx, enc, &dp);
    }
    p_vk_images_mark_ycbcr_synced(tx->d.tex, it->view_vtex, it->parent_epoch);
}

void vk_transfer_exec_sync_ycbcr_views(vk_transfer_exec_t *tx) {
    if (!tx || !p_vk_images_has_ycbcr_views(tx->d.tex) || !tx->d.pipes || !tx->d.frame || !tx->d.frame->enc_dispatch) return;
    vk_ycbcr_sync_item_t items[64];
    uint64_t fn = tx_frame_n(tx);
    uint32_t cnt = p_vk_images_collect_dirty_ycbcr(tx->d.tex, fn, items, 64u);
    if (cnt == 0u) return;
    tx_quiesce(tx, VK_PASS_QUIESCE_ALL);
    struct bs_core_cmd_enc *enc = tx_enc(tx);
    if (!enc) return;
    if (tx->d.rg) {
        tx->d.frame->emit_stage_barrier(tx->d.rg, enc,
                                    BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_DISPATCH_BIT);
    }
    while (cnt > 0u) {
        for (uint32_t i = 0u; i < cnt; i++) {
            if (items[i].shadow_kind >= VK_TEX_SHADOW_BORDER_RGBA8) {
                if (!tx_repack_boot_cpsos(tx)) {
                    p_vk_images_mark_ycbcr_synced(tx->d.tex, items[i].view_vtex, items[i].parent_epoch);
                    continue;
                }
                tx_repack_dispatch_item(tx, enc, &items[i]);
            } else {
                if (!tx_ycbcr_boot_cpsos(tx)) {
                    p_vk_images_mark_ycbcr_synced(tx->d.tex, items[i].view_vtex, items[i].parent_epoch);
                    continue;
                }
                tx_ycbcr_dispatch_item(tx, enc, &items[i]);
            }
        }
        cnt = p_vk_images_collect_dirty_ycbcr(tx->d.tex, fn, items, 64u);
    }
    if (tx->d.rg) {
        tx->d.frame->emit_stage_barrier(tx->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT,
                                    BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                                    BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
    }
    vk_pass_hazards_mark_global_dirty(tx->d.hazards);
    if (tx->d.on_comp_dirty) tx->d.on_comp_dirty(tx->d.cb_ctx);
}
