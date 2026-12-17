/*
 * Blacksmith/patrons/patron_vk/src/p_vk_xfb.c
 * Layer-2b opaque deep module owning Vulkan VK_EXT_transform_feedback runtime state.
 * Pure C23, compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_xfb.h"

#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_kit_spirv.h"
#include "p_vk_kit_sync.h"
#include "p_vk_pass_exec.h"

#include <stddef.h>

#define XFB_STATE_HDR_BYTES  64u
#define XFB_RING_FRAMES      4u
#define XFB_RING_SLICE_BYTES (64u * 1024u)

typedef struct xfb_bound_buf {
    uint32_t slot;
    uint32_t gen;
    uint64_t offset;
    uint64_t size;
} xfb_bound_buf_t;

struct p_vk_xfb {
    p_vk_xfb_deps_t   d;
    vk_mem_gpu_ring_t ring;
    uint8_t           ring_ready;
    uint8_t           active;
    uint32_t          draws_in_xfb;
    uint32_t          frame_idx;
    xfb_bound_buf_t   bound[VK_XFB_MAX_BINDINGS];
};

static struct bs_core_cmd_enc *xfb_enc(const p_vk_xfb_t *xfb) {
    return (xfb && xfb->d.get_enc) ? xfb->d.get_enc(xfb->d.cb_ctx) : NULL;
}

static int xfb_ensure_ready(p_vk_xfb_t *xfb) {
    if (!xfb || !xfb->d.mm || !xfb->d.frame || !xfb->d.pipes) return 0;
    if (!xfb->ring_ready) {
        if (p_vk_kit_buffer_ring_init(xfb->d.mm, &xfb->ring, VK_INT_XFB_STATE_BUF, 1u,
                                      XFB_RING_FRAMES, XFB_RING_SLICE_BYTES,
                                      XFB_STATE_HDR_BYTES, 0ull) != BS_CORE_OK) {
            return 0;
        }
        void *p = p_vk_kit_buffer_buf_cpu_ptr(xfb->d.mm, xfb->ring.buf_id, NULL);
        if (p) (void)bs_mem_zero(NULL, p, XFB_STATE_HDR_BYTES);
        (void)p_vk_kit_buffer_ring_reset_frame(&xfb->ring, xfb->frame_idx);
        xfb->ring_ready = 1u;
    }
    if (!xfb->d.ensure_xfb_cpsos || !xfb->d.ensure_xfb_cpsos(xfb->d.cb_ctx)) return 0;
    return BS_BUF_ID_IS_VALID(xfb->ring.buf_id) ? 1 : 0;
}

static void xfb_split_for_compute(p_vk_xfb_t *xfb, uint32_t fallback_src_stages) {
    struct bs_core_cmd_enc *enc = xfb_enc(xfb);
    if (vk_pass_exec_is_in_pass(xfb->d.pass_exec)) {
        vk_pass_exec_split_for_compute(xfb->d.pass_exec);
    } else if (fallback_src_stages != 0u && xfb->d.rg && enc) {
        xfb->d.frame->emit_stage_barrier(xfb->d.rg, enc, fallback_src_stages, BS_CORE_STAGE_DISPATCH_BIT);
    }
}

static void xfb_set_buf_arg(const p_vk_xfb_t *xfb, struct bs_core_cmd_enc *enc,
                            uint32_t bidx, bs_buf_id bid, uint32_t byte_off,
                            uint32_t diag_slot, uint32_t diag_gen) {
    if (!enc || !xfb->d.frame || !xfb->d.frame->enc_set_arg) return;
    bs_core_cmd_arg_ids_t a = {
        BS_CORE_ARG_BUFFER, bidx, byte_off, diag_slot, diag_gen ? diag_gen : 1u, 0u, bid.raw
    };
    xfb->d.frame->enc_set_arg(enc, &a);
}

static void xfb_dispatch_u32_op(const p_vk_xfb_t *xfb,
                                bs_buf_id src_buf, uint32_t src_byte_off, uint32_t src_slot, uint32_t src_gen,
                                bs_buf_id dst_buf, uint32_t dst_byte_off, uint32_t dst_slot, uint32_t dst_gen,
                                uint32_t op, uint32_t count, uint32_t src_off_u32, uint32_t dst_off_u32) {
    struct bs_core_cmd_enc *enc = xfb_enc(xfb);
    if (!enc || !xfb->d.frame || !xfb->d.frame->enc_dispatch || count == 0u) return;
    xfb_set_buf_arg(xfb, enc, 19u, src_buf, src_byte_off, src_slot, src_gen);
    xfb_set_buf_arg(xfb, enc, 21u, dst_buf, dst_byte_off, dst_slot, dst_gen);
    uint32_t pc[4] = { op, count, src_off_u32, dst_off_u32 };
    if (xfb->d.frame->enc_set_inline_bytes) {
        xfb->d.frame->enc_set_inline_bytes(enc, 22u, pc, (uint32_t)sizeof(pc));
    }
    bs_core_dispatch_t dp = { VK_INT_XFB_CTR_CPSO, 1u, 1u, 1u, 1u, count, 1u, 1u };
    uint32_t oob = 0u;
    bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(xfb->d.pipes, &dp, &oob);
    xfb->d.frame->enc_dispatch(enc, cid, oob, &dp);
}

static void xfb_barrier_after_compute(const p_vk_xfb_t *xfb, uint32_t extra_src, uint32_t dst_stages) {
    struct bs_core_cmd_enc *enc = xfb_enc(xfb);
    if (xfb->d.rg && enc) {
        xfb->d.frame->emit_stage_barrier(xfb->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT | extra_src, dst_stages);
    }
    p_vk_descriptors_invalidate_active_bp(xfb->d.desc);
}

/* ============================================================================
 * Public API
 * ============================================================================ */

p_vk_xfb_t *p_vk_xfb_create(const p_vk_xfb_deps_t *deps) {
    if (!deps) return NULL;
    p_vk_xfb_t *xfb = (p_vk_xfb_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*xfb));
    if (!xfb) return NULL;
    xfb->d = *deps;
    return xfb;
}

void p_vk_xfb_destroy(p_vk_xfb_t *xfb) {
    if (!xfb) return;
    if (xfb->ring_ready && xfb->d.mm) {
        p_vk_kit_buffer_ring_destroy(xfb->d.mm, &xfb->ring, 0ull);
        xfb->ring_ready = 0u;
    }
    bs_mem_host_free(NULL, xfb);
}

void p_vk_xfb_reset_cmdbuf(p_vk_xfb_t *xfb) {
    if (!xfb) return;
    xfb->active       = 0u;
    xfb->draws_in_xfb = 0u;
    (void)bs_mem_zero(NULL, xfb->bound, sizeof(xfb->bound));
}

void p_vk_xfb_on_end_frame(p_vk_xfb_t *xfb) {
    if (!xfb) return;
    xfb->active       = 0u;
    xfb->draws_in_xfb = 0u;
    xfb->frame_idx++;
    if (xfb->ring_ready) (void)p_vk_kit_buffer_ring_reset_frame(&xfb->ring, xfb->frame_idx);
}

int p_vk_xfb_is_active(const p_vk_xfb_t *xfb) {
    return (xfb && xfb->active) ? 1 : 0;
}

void p_vk_xfb_bind_buffers(p_vk_xfb_t *xfb, const vk_cmd_bind_xfb_bufs_t *c) {
    if (!xfb || !c) return;
    uint32_t cnt = (c->binding_count <= VK_XFB_MAX_BINDINGS) ? c->binding_count : VK_XFB_MAX_BINDINGS;
    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t bi = c->first_binding + i;
        if (bi >= VK_XFB_MAX_BINDINGS) break;
        xfb->bound[bi].slot   = c->buf_slot[i];
        xfb->bound[bi].gen    = c->buf_gen[i];
        xfb->bound[bi].offset = c->offset[i];
        xfb->bound[bi].size   = c->size[i];
    }
}

void p_vk_xfb_begin(p_vk_xfb_t *xfb, const vk_cmd_xfb_state_t *c) {
    if (!xfb || !c || !xfb_ensure_ready(xfb)) return;
    uint32_t src_stg = BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_OBJECT_BIT |
                       BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT;
    xfb_split_for_compute(xfb, src_stg);
    bs_buf_id sbuf = xfb->ring.buf_id;
    /* Zero live_ctr[0..3] (u32[0..3]) and base_ctr[0..3] (u32[4..7]). */
    xfb_dispatch_u32_op(xfb, sbuf, 0u, VK_INT_XFB_STATE_BUF, 1u,
                        sbuf, 0u, VK_INT_XFB_STATE_BUF, 1u, 0u, 8u, 0u, 0u);
    uint32_t cnt = (c->counter_count <= VK_XFB_MAX_BINDINGS) ? c->counter_count : VK_XFB_MAX_BINDINGS;
    int any_ctr = 0;
    for (uint32_t i = 0u; i < cnt; i++) {
        if ((c->first_counter + i) < VK_XFB_MAX_BINDINGS && c->cnt_slot[i] != 0u) { any_ctr = 1; break; }
    }
    if (any_ctr) {
        struct bs_core_cmd_enc *enc = xfb_enc(xfb);
        if (xfb->d.rg && enc) {
            xfb->d.frame->emit_stage_barrier(xfb->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_DISPATCH_BIT);
        }
        for (uint32_t i = 0u; i < cnt; i++) {
            uint32_t bi = c->first_counter + i;
            if (bi >= VK_XFB_MAX_BINDINGS || c->cnt_slot[i] == 0u) continue;
            uint32_t boff = 0u;
            bs_buf_id cbuf = p_vk_kit_buffer_resolve_buf(xfb->d.mm, c->cnt_slot[i], c->cnt_gen[i], &boff);
            if (!BS_BUF_ID_IS_VALID(cbuf)) continue;
            /* op=2 copies src[0] -> live_ctr[bi] AND base_ctr[bi] (bi + 4). */
            xfb_dispatch_u32_op(xfb, cbuf, boff + (uint32_t)c->cnt_offset[i], c->cnt_slot[i], c->cnt_gen[i],
                                sbuf, 0u, VK_INT_XFB_STATE_BUF, 1u, 2u, 1u, 0u, bi);
        }
    }
    xfb_barrier_after_compute(xfb, 0u,
                              BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                              BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                              BS_CORE_STAGE_DISPATCH_BIT);
    xfb->active       = 1u;
    xfb->draws_in_xfb = 0u;
}

void p_vk_xfb_end(p_vk_xfb_t *xfb, const vk_cmd_xfb_state_t *c) {
    if (!xfb || !c || !xfb->active) return;
    int had_draws = (xfb->draws_in_xfb > 0u) ? 1 : 0;
    xfb->active       = 0u;
    xfb->draws_in_xfb = 0u;

    uint32_t cnt = (c->counter_count <= VK_XFB_MAX_BINDINGS) ? c->counter_count : VK_XFB_MAX_BINDINGS;
    int any_ctr = 0;
    for (uint32_t i = 0u; i < cnt; i++) {
        if ((c->first_counter + i) < VK_XFB_MAX_BINDINGS && c->cnt_slot[i] != 0u) { any_ctr = 1; break; }
    }
    if (!any_ctr || !xfb_ensure_ready(xfb)) return;

    xfb_split_for_compute(xfb, had_draws ? (BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_OBJECT_BIT) : 0u);
    bs_buf_id sbuf = xfb->ring.buf_id;
    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t bi = c->first_counter + i;
        if (bi >= VK_XFB_MAX_BINDINGS || c->cnt_slot[i] == 0u) continue;
        uint32_t boff = 0u;
        bs_buf_id cbuf = p_vk_kit_buffer_resolve_buf(xfb->d.mm, c->cnt_slot[i], c->cnt_gen[i], &boff);
        if (!BS_BUF_ID_IS_VALID(cbuf)) continue;
        xfb_dispatch_u32_op(xfb, sbuf, 0u, VK_INT_XFB_STATE_BUF, 1u,
                            cbuf, boff + (uint32_t)c->cnt_offset[i], c->cnt_slot[i], c->cnt_gen[i],
                            1u, 1u, bi, 0u);
    }
    xfb_barrier_after_compute(xfb, BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_OBJECT_BIT,
                              BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                              BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                              BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
}

void p_vk_xfb_prepare_draw(p_vk_xfb_t *xfb, int is_raster_discard,
                           uint32_t *out_flags, uint64_t *out_ctrl_addr) {
    uint32_t fl = is_raster_discard ? P_VK_XFB_CTRL_FLAG_RASTER_DISCARD : 0u;
    if (out_flags)     *out_flags     = fl;
    if (out_ctrl_addr) *out_ctrl_addr = 0ull;
    if (!xfb || !xfb->active || !xfb_ensure_ready(xfb)) return;

    bs_buf_id sbuf = xfb->ring.buf_id;
    if (xfb->draws_in_xfb > 0u) {
        xfb_split_for_compute(xfb, BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_OBJECT_BIT);
        /* Advance base_ctr[0..3] = live_ctr[0..3] before the next draw in this XFB span. */
        xfb_dispatch_u32_op(xfb, sbuf, 0u, VK_INT_XFB_STATE_BUF, 1u,
                            sbuf, 0u, VK_INT_XFB_STATE_BUF, 1u, 1u, 4u, 0u, 4u);
        xfb_barrier_after_compute(xfb, 0u,
                                  BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                                  BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                                  BS_CORE_STAGE_DISPATCH_BIT);
    }

    uint32_t ctrl_off = 0u;
    if (p_vk_kit_buffer_ring_alloc(&xfb->ring, (uint32_t)sizeof(p_vk_kit_spirv_xfb_ctrl_t),
                                   16u, &ctrl_off) != BS_CORE_OK) {
        return;
    }
    uint64_t state_gpu = (uint64_t)p_vk_kit_buffer_buf_gpu_addr(xfb->d.mm, sbuf);
    uint8_t *state_cpu = (uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(xfb->d.mm, sbuf, NULL);
    if (state_gpu == 0ull || !state_cpu) return;

    p_vk_kit_spirv_xfb_ctrl_t ctrl;
    (void)bs_mem_zero(NULL, &ctrl, sizeof(ctrl));
    for (uint32_t bi = 0u; bi < VK_XFB_MAX_BINDINGS; bi++) {
        ctrl.ctr_addr[bi]  = state_gpu + (uint64_t)bi * 4ull;
        ctrl.base_addr[bi] = state_gpu + 16ull + (uint64_t)bi * 4ull;
        if (xfb->bound[bi].slot == 0u || xfb->bound[bi].size == 0ull) continue;
        uint32_t boff = 0u;
        bs_buf_id bid = p_vk_kit_buffer_resolve_buf(xfb->d.mm, xfb->bound[bi].slot, xfb->bound[bi].gen, &boff);
        if (!BS_BUF_ID_IS_VALID(bid)) continue;
        uint64_t gaddr = (uint64_t)p_vk_kit_buffer_buf_gpu_addr(xfb->d.mm, bid);
        uint64_t avail = p_vk_kit_buffer_avail_bytes(xfb->d.mm, xfb->bound[bi].slot,
                                                     (uint32_t)xfb->bound[bi].offset, xfb->bound[bi].size);
        if (gaddr != 0ull && avail > 0ull) {
            ctrl.dst_addr[bi]  = gaddr + (uint64_t)boff + xfb->bound[bi].offset;
            ctrl.max_bytes[bi] = (avail > UINT32_MAX) ? UINT32_MAX : (uint32_t)avail;
        }
    }
    for (uint32_t s = 0u; s < VK_XFB_MAX_STREAMS; s++) {
        (void)p_vk_kit_sync_xfb_stream_addrs(xfb->d.sync, s, &ctrl.q_written_addr[s], &ctrl.q_needed_addr[s]);
    }
    (void)bs_mem_copy(NULL, state_cpu + ctrl_off, sizeof(ctrl), &ctrl, sizeof(ctrl));
    xfb->draws_in_xfb++;
    if (out_flags)     *out_flags     = fl | P_VK_XFB_CTRL_FLAG_ACTIVE;
    if (out_ctrl_addr) *out_ctrl_addr = state_gpu + (uint64_t)ctrl_off;
}

int p_vk_xfb_prep_draw_indirect_byte_count(p_vk_xfb_t *xfb,
                                           const vk_cmd_draw_ind_byte_cnt_t *c,
                                           bs_buf_id *out_buf, uint32_t *out_slot,
                                           uint32_t *out_off) {
    if (out_buf)  *out_buf  = (bs_buf_id){ 0ull };
    if (out_slot) *out_slot = 0u;
    if (out_off)  *out_off  = 0u;
    if (!xfb || !c || c->cnt_slot == 0u || !xfb_ensure_ready(xfb)) return 0;

    uint32_t boff = 0u;
    bs_buf_id cbuf = p_vk_kit_buffer_resolve_buf(xfb->d.mm, c->cnt_slot, c->cnt_gen, &boff);
    if (!BS_BUF_ID_IS_VALID(cbuf)) return 0;
    uint32_t dst_off = 0u;
    if (p_vk_kit_buffer_ring_alloc(&xfb->ring, 16u, 16u, &dst_off) != BS_CORE_OK) return 0;

    xfb_split_for_compute(xfb, BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_OBJECT_BIT |
                               BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
    struct bs_core_cmd_enc *enc = xfb_enc(xfb);
    if (!enc || !xfb->d.frame || !xfb->d.frame->enc_dispatch) return 0;
    xfb_set_buf_arg(xfb, enc, 19u, cbuf, boff + (uint32_t)c->cnt_buf_offset, c->cnt_slot, c->cnt_gen);
    xfb_set_buf_arg(xfb, enc, 21u, xfb->ring.buf_id, dst_off, VK_INT_XFB_STATE_BUF, 1u);
    uint32_t pc[4] = { c->counter_offset, c->vertex_stride, c->instance_count, c->first_instance };
    if (xfb->d.frame->enc_set_inline_bytes) {
        xfb->d.frame->enc_set_inline_bytes(enc, 22u, pc, (uint32_t)sizeof(pc));
    }
    bs_core_dispatch_t dp = { VK_INT_XFB_IND_CPSO, 1u, 1u, 1u, 1u, 1u, 1u, 1u };
    uint32_t oob = 0u;
    bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(xfb->d.pipes, &dp, &oob);
    xfb->d.frame->enc_dispatch(enc, cid, oob, &dp);
    xfb_barrier_after_compute(xfb, 0u,
                              BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                              BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                              BS_CORE_STAGE_DISPATCH_BIT);
    if (out_buf)  *out_buf  = xfb->ring.buf_id;
    if (out_slot) *out_slot = VK_INT_XFB_STATE_BUF;
    if (out_off)  *out_off  = dst_off;
    return 1;
}
