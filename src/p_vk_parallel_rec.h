/*
 * Blacksmith/patrons/patron_vk/src/p_vk_parallel_rec.h
 * Layer-2c deep module: Per-thread parallel command-buffer recorder & dedicated
 * ARM64 async FIFO encode worker — owns p_vk_rec_ctx_t, pending parallel encoder
 * batching, UMA payload snapshotting, and zero-stall async present pipelining.
 *
 * Pure C11 — opaque vk_parallel_rec_t & p_vk_rec_ctx_t, ZERO peer .h includes,
 * ZERO header inlines, mutexes/condvars strictly in .c, explicit DI.
 */
#ifndef VK_PARALLEL_REC_H
#define VK_PARALLEL_REC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd;
struct bs_core_cmd_enc;
typedef struct bs_forge_display_service_v1    bs_forge_display_service_v1_t;
typedef struct bs_forge_frame_contract_v1     bs_forge_frame_contract_v1_t;
typedef struct bs_forge_frame_stream_stitch_v1 bs_forge_frame_stream_stitch_v1_t;
typedef struct bs_forge_shader_contract_v1    bs_forge_shader_contract_v1_t;
typedef struct p_vk_kit_buffer             p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe               p_vk_kit_pipe_t;
typedef struct bs_anvil         bs_anvil_t;
typedef struct bs_nibbler       bs_nibbler_t;
typedef struct p_vk_images       p_vk_images_t;
typedef struct p_vk_shader_sched      p_vk_shader_sched_t;
typedef struct p_vk_descriptors      p_vk_descriptors_t;
typedef struct vk_cmd_exec      vk_cmd_exec_t;
typedef struct p_vk_rec_ctx    p_vk_rec_ctx_t;

typedef struct vk_parallel_rec  vk_parallel_rec_t;

typedef struct vk_parallel_rec_deps {
    struct bs_core_cmd                  *core_cmd;
    const bs_forge_display_service_v1_t    *disp_svc;
    const bs_forge_frame_contract_v1_t     *frame;
    const bs_forge_frame_stream_stitch_v1_t *stream_stitch;
    const bs_forge_shader_contract_v1_t    *shader_vt;
    const p_vk_kit_buffer_t             *mm;
    p_vk_kit_pipe_t                     *pipes;
    bs_anvil_t             *rg;
    p_vk_images_t           *tex;
    p_vk_shader_sched_t          *comp;
    p_vk_descriptors_t          *desc;
    vk_cmd_exec_t          *cmd_exec;
    bs_nibbler_t           *nibbler;
    int                     async_enabled;

    void               (*lock_state)(void *cb_ctx);
    void               (*unlock_state)(void *cb_ctx);
    uint64_t           (*get_frame_n)(void *cb_ctx);
    uint64_t           (*advance_frame_n)(void *cb_ctx, uint64_t explicit_fn);
    void               (*get_rt_target)(void *cb_ctx, uint32_t *out_slot, uint32_t *out_gen);
    int                (*has_primary_enc_begun)(void *cb_ctx);
    int                (*has_uncommitted_work)(void *cb_ctx);
    struct bs_core_cmd_enc *(*take_primary_enc_if_begun)(void *cb_ctx);
    void                    (*mark_submits_pending)(void *cb_ctx);
    struct bs_core_cmd_enc *(*swap_active_enc)(void *cb_ctx, struct bs_core_cmd_enc *new_enc);
    void               (*set_async_uma_override)(void *cb_ctx, const uint8_t *ptr, uint32_t off, uint32_t len);
    int                (*on_record)(void *cb_ctx, uint32_t vk_kind, const void *body, uint32_t body_len);
    uint64_t           (*commit_frame)(void *cb_ctx, uint32_t flags, uint64_t explicit_fn);
    uint64_t           (*record_present_wait_fn)(void *cb_ctx, uint64_t fn, uint32_t inflight);
    void              *cb_ctx;
} vk_parallel_rec_deps_t;

vk_parallel_rec_t *vk_parallel_rec_create(const vk_parallel_rec_deps_t *deps);
void               vk_parallel_rec_destroy(vk_parallel_rec_t *pr);

/* Async FIFO worker controls */
void     vk_parallel_rec_drain_async(vk_parallel_rec_t *pr);
int      vk_parallel_rec_try_exec_op_async(vk_parallel_rec_t *pr, uint32_t vk_kind,
                                           const void *in_body, uint32_t in_len,
                                           void *out_reply, uint32_t out_cap, uint32_t *out_len);
int      vk_parallel_rec_begin_sync_op(vk_parallel_rec_t *pr);
void     vk_parallel_rec_end_sync_op(vk_parallel_rec_t *pr, int sync_token,
                                     uint64_t synced_fn, int has_work);

/* Parallel encoder batching & texture resolution */
uint32_t vk_parallel_rec_drain_pending_locked(vk_parallel_rec_t *pr, struct bs_core_cmd_enc **out_encs,
                                              uint32_t max_n, uint8_t *out_ring_mask);
void     vk_parallel_rec_discard_pending(vk_parallel_rec_t *pr);
uint32_t vk_parallel_rec_resolve_tex(vk_parallel_rec_t *pr, uint32_t vtex_id, uint32_t *out_gen);

/* Per-thread parallel recorder API (backed by p_vk_service_v1_t) */
p_vk_rec_ctx_t *vk_parallel_rec_ctx_create(vk_parallel_rec_t *pr);
void             vk_parallel_rec_ctx_destroy(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *rec);
int              vk_parallel_rec_exec_cmdbuf(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *rec,
                                             const uint8_t *cmd_bytes, uint32_t byte_len);
int              vk_parallel_rec_commit(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *const *recs,
                                        uint32_t rec_count, uint64_t frame_n);

#ifdef __cplusplus
}
#endif

#endif /* VK_PARALLEL_REC_H */
