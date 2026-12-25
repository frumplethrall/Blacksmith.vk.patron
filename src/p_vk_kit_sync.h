/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_sync.h
 * Layer-0 opaque deep module owning Vulkan QueryPools (hardware occlusion visibility
 * & monotonic timestamps), Events, Timeline Semaphores, Fences, CommandPools, and
 * Forge-side recorded CommandBuffer storage.
 *
 * Pure C11 — ZERO struct bodies, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_KIT_SYNC_H
#define P_VK_KIT_SYNC_H

#include "bs_core_abi.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd_enc;
struct bs_nibbler;
typedef struct bs_anvil                    bs_anvil_t;
typedef struct bs_forge_sync_service_v1    bs_forge_sync_service_v1_t;
typedef struct bs_forge_display_service_v1 bs_forge_display_service_v1_t;
typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct p_vk_kit_buffer             p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe               p_vk_kit_pipe_t;
typedef struct p_vk_kit_sync               p_vk_kit_sync_t;
typedef struct vk_sync_query_trace         vk_sync_query_trace_t;

typedef struct p_vk_kit_sync_deps {
    p_vk_kit_pipe_t                     *pipes;
    const bs_forge_sync_service_v1_t    *sync_svc;
    const bs_forge_display_service_v1_t *disp_svc;
    const bs_forge_frame_contract_v1_t  *frame;
    p_vk_kit_buffer_t                        *mm;
    bs_anvil_t             *rg;
    uint32_t                core_caps_flags;
    uint32_t                max_vis_query_bytes;
    uint64_t              (*flush_frame)(void *cb_ctx);
    int                   (*ensure_qcopy_cpso)(void *cb_ctx);
    struct bs_core_cmd_enc *(*prepare_gpu_reset)(void *cb_ctx, uint64_t *out_host_frame_n);
    int                   (*diag_is_active)(void *cb_ctx);
    void                  (*diag_on_query)(void *cb_ctx, const vk_sync_query_trace_t *tr);
    void                   *cb_ctx;
    struct bs_nibbler      *nibbler;
} p_vk_kit_sync_deps_t;

p_vk_kit_sync_t *p_vk_kit_sync_create(const p_vk_kit_sync_deps_t *deps);
void               p_vk_kit_sync_destroy(p_vk_kit_sync_t *sq);

/* QueryPool & hardware occlusion visibility */
uint32_t p_vk_kit_sync_qpool_alloc_id(p_vk_kit_sync_t *sq);
void p_vk_kit_sync_query_ctrl(p_vk_kit_sync_t *sq, const vk_query_ctrl_pkt_t *p);
void p_vk_kit_sync_query_results(p_vk_kit_sync_t *sq, const vk_ask_query_results_in_t *in,
                           uint64_t host_frame_n, uint8_t *out_dst, uint64_t out_cap,
                           uint32_t *out_bytes, int *out_all_ready);
int       p_vk_kit_sync_occ_hw_ready(const p_vk_kit_sync_t *sq);
bs_buf_id p_vk_kit_sync_qpool_vis_buf(const p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t query_idx);
void      p_vk_kit_sync_occ_prepare_query(p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t query_idx);
int  p_vk_kit_sync_occ_prepare_pass_ext(const p_vk_kit_sync_t *sq, int pass_uses_occ,
                                  bs_buf_id hint_vis_buf, bs_core_pass_ext_t *io_ext,
                                  bs_buf_id *out_vis_buf);
void p_vk_kit_sync_occ_on_begin_pass(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                     bs_buf_id open_vis_buf, uint64_t host_frame_n);
int  p_vk_kit_sync_qpool_uses_hw_vis(const p_vk_kit_sync_t *sq, uint32_t qp_id);
typedef struct vk_pstat_draw {
    uint64_t verts;
    uint64_t prims;
    uint64_t patches;
    uint32_t stage_mask; /* bit0=FS, bit1=GS, bit2=TESS, bit3=MESH */
    uint8_t  raster_discard;
    uint8_t  has_tess_eval;
} vk_pstat_draw_t;

void p_vk_kit_sync_occ_note_draw(p_vk_kit_sync_t *sq);
void p_vk_kit_sync_pstat_note_draw(p_vk_kit_sync_t *sq, const vk_pstat_draw_t *d);
void p_vk_kit_sync_pstat_note_dispatch(p_vk_kit_sync_t *sq, uint64_t invocations);
void p_vk_kit_sync_occ_on_end_pass(p_vk_kit_sync_t *sq);
void p_vk_kit_sync_occ_suspend(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc);
int  p_vk_kit_sync_occ_is_suspended(const p_vk_kit_sync_t *sq);
void p_vk_kit_sync_query_reset(p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t first, uint32_t count);
int  p_vk_kit_sync_query_cmd_reset(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                             uint32_t qp_id, uint32_t first, uint32_t count,
                             uint64_t host_frame_n);
int  p_vk_kit_sync_query_cmd_copy_hw(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                               const vk_cmd_query_op_t *c,
                               bs_buf_id dst_buf, uint32_t dst_byte_off);
void p_vk_kit_sync_query_begin(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                         uint32_t qp_id, uint32_t first, uint64_t host_frame_n);
void p_vk_kit_sync_query_end(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                       uint32_t qp_id, uint32_t first, uint64_t host_frame_n);
void p_vk_kit_sync_query_begin_indexed(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                       uint32_t qp_id, uint32_t first, uint32_t stream_idx,
                                       uint64_t host_frame_n);
void p_vk_kit_sync_query_end_indexed(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                     uint32_t qp_id, uint32_t first, uint32_t stream_idx,
                                     uint64_t host_frame_n);
int  p_vk_kit_sync_xfb_stream_addrs(const p_vk_kit_sync_t *sq, uint32_t stream_idx,
                                    uint64_t *out_written_addr, uint64_t *out_needed_addr);
void p_vk_kit_sync_query_write_timestamp(p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t first);
void p_vk_kit_sync_query_write_rt_compacted_size(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                           uint32_t qp_id, uint32_t query_idx,
                                           bs_as_id as_id, uint64_t host_frame_n);
void p_vk_kit_sync_query_write_value(p_vk_kit_sync_t *sq, uint32_t qp_id,
                                     uint32_t query_idx, uint64_t val);
int  p_vk_kit_sync_query_pack_copy(p_vk_kit_sync_t *sq, uint32_t qp_id,
                             uint32_t first, uint32_t count, uint32_t flags,
                             uint64_t stride, uint64_t host_frame_n,
                             uint8_t *out_dst, uint32_t copy_bytes);

/* Events */
uint32_t p_vk_kit_sync_event_alloc_id(p_vk_kit_sync_t *sq);
void p_vk_kit_sync_event_ctrl(p_vk_kit_sync_t *sq, const vk_event_ctrl_pkt_t *p);
void p_vk_kit_sync_event_cmd(p_vk_kit_sync_t *sq, uint32_t ev_id, int set_val);
int  p_vk_kit_sync_event_is_set(const p_vk_kit_sync_t *sq, uint32_t ev_id);

/* Timeline semaphores (Option A bs_event_id via forge_sync + forge_display) */
void        p_vk_kit_sync_sem_ctrl(p_vk_kit_sync_t *sq, const vk_sem_ctrl_pkt_t *p, uint64_t host_frame_n);
uint64_t    p_vk_kit_sync_sem_value(const p_vk_kit_sync_t *sq, uint32_t sem_id, uint32_t sem_gen);
bs_event_id p_vk_kit_sync_sem_resolve(const p_vk_kit_sync_t *sq, uint32_t sem_id, uint32_t sem_gen);

/* Fences */
uint32_t p_vk_kit_sync_fence_create(p_vk_kit_sync_t *sq, uint32_t flags);
void     p_vk_kit_sync_fence_ctrl(p_vk_kit_sync_t *sq, const vk_fence_ctrl_pkt_t *p,
                            uint64_t host_frame_n, int has_pending_work);
int      p_vk_kit_sync_fence_needs_commit(const p_vk_kit_sync_t *sq, uint32_t fid, uint64_t host_frame_n);
int      p_vk_kit_sync_fence_status(p_vk_kit_sync_t *sq, uint32_t fid, uint64_t completed_fn,
                              uint64_t *out_wait_fn);

/* CommandPools & recorded CommandBuffers */
uint32_t p_vk_kit_sync_cmdpool_create(p_vk_kit_sync_t *sq);
void     p_vk_kit_sync_cmdpool_ctrl(p_vk_kit_sync_t *sq, const vk_cmdpool_ctrl_pkt_t *p);
uint32_t p_vk_kit_sync_cmdbuf_alloc(p_vk_kit_sync_t *sq, uint32_t pool_id);
void     p_vk_kit_sync_cmdbuf_ctrl(p_vk_kit_sync_t *sq, const vk_cmdbuf_ctrl_pkt_t *p,
                             const uint8_t *chunk_src);
int      p_vk_kit_sync_cmdbuf_get_bytes(const p_vk_kit_sync_t *sq, uint32_t cb_id,
                                  const uint8_t **out_ptr, uint32_t *out_size);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_SYNC_H */
