/*
 * Blacksmith/patrons/patron_vk/src/p_vk_cmd_exec.h
 * Layer-2c deep module: Vulkan command-buffer playback engine — owns graphics &
 * compute pipeline binding state, dynamic raster/depth-stencil/viewport/scissor
 * state, draw/tessellation/mesh/indirect/compute/RT/MetalFX/ML dispatch, secondary
 * command-buffer recursion, and top-level command-stream decoding.
 *
 * Pure C11 — opaque vk_cmd_exec_t, ZERO peer .h includes, ZERO header inlines,
 * explicit DI via vk_cmd_exec_deps_t.
 */
#ifndef VK_CMD_EXEC_H
#define VK_CMD_EXEC_H

#include "bs_abi_handles.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct bs_forge_shader_contract_v1 bs_forge_shader_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct bs_nibbler           bs_nibbler_t;
typedef struct bs_vk_bulk_ref       bs_vk_bulk_ref_t;
typedef struct bs_anvil             bs_anvil_t;
typedef struct bs_cast_vol            bs_cast_vol_t;
typedef struct bs_cast_vol_service_v1 bs_cast_vol_service_v1_t;
typedef struct p_vk_kit_buffer      p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe        p_vk_kit_pipe_t;
typedef struct p_vk_images           p_vk_images_t;
typedef struct p_vk_descriptors          p_vk_descriptors_t;
typedef struct p_vk_gfx_pipes           p_vk_gfx_pipes_t;
typedef struct p_vk_shader_sched          p_vk_shader_sched_t;
typedef struct p_vk_kit_sync      p_vk_kit_sync_t;
typedef struct vk_cmd_liveness      vk_cmd_liveness_t;
typedef struct p_vk_pass_sched      p_vk_pass_sched_t;
typedef struct vk_postfx_takeover   vk_postfx_takeover_t;
typedef struct vk_pass_hazards      vk_pass_hazards_t;
typedef struct vk_pass_prescan      vk_pass_prescan_t;
typedef struct vk_pass_exec         vk_pass_exec_t;
typedef struct vk_transfer_exec     vk_transfer_exec_t;
typedef struct p_vk_rt_pipes       p_vk_rt_pipes_t;
typedef struct p_vk_xfb            p_vk_xfb_t;
typedef struct vk_diag_capture     vk_diag_capture_t;

typedef struct vk_cmd_exec vk_cmd_exec_t;

typedef struct vk_cmd_exec_deps {
    p_vk_kit_pipe_t                    *pipes;
    const bs_forge_frame_contract_v1_t  *frame;
    const bs_forge_shader_contract_v1_t *shader_vt;
    p_vk_kit_buffer_t                       *mm;
    bs_nibbler_t           *nibbler;
    bs_anvil_t             *rg;
    bs_cast_vol_t                  *vol;
    const bs_cast_vol_service_v1_t *vol_vt;
    p_vk_images_t           *tex;
    p_vk_descriptors_t          *desc;
    p_vk_gfx_pipes_t           *pso;
    const p_vk_shader_sched_t    *comp;
    p_vk_kit_sync_t      *sync;
    vk_cmd_liveness_t      *liveness;
    p_vk_pass_sched_t      *analysis;
    vk_postfx_takeover_t   *pfx_takeover;
    vk_pass_hazards_t      *hazards;
    vk_pass_prescan_t      *prescan;
    vk_pass_exec_t         *pass_exec;
    vk_transfer_exec_t     *transfer;
    p_vk_rt_pipes_t        *rt_mgr;
    p_vk_xfb_t             *xfb;
    vk_diag_capture_t      *diag;

    int                     strict_sync;
    int                     tbdr_opt;

    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t           (*get_frame_n)(void *cb_ctx);
    void               (*get_display_dim)(void *cb_ctx, uint32_t *out_w, uint32_t *out_h);
    const void        *(*uma_ptr)(void *cb_ctx, const bs_vk_bulk_ref_t *ref);
    void               (*on_cmdbuf_active)(void *cb_ctx);
    bs_fx_id           (*resolve_fx)(void *cb_ctx, uint32_t fx_slot, uint32_t fx_gen);
    bs_tensor_id       (*resolve_tensor)(void *cb_ctx, uint32_t slot, uint32_t gen);
    bs_heap_id         (*resolve_heap)(void *cb_ctx, uint32_t slot, uint32_t gen);
    void              *cb_ctx;
} vk_cmd_exec_deps_t;

vk_cmd_exec_t *vk_cmd_exec_create(const vk_cmd_exec_deps_t *deps);
void           vk_cmd_exec_destroy(vk_cmd_exec_t *ce);

/* Primary & secondary command-stream playback */
void     vk_cmd_exec_run(vk_cmd_exec_t *ce, const uint8_t *base, uint32_t byte_len);

/* State transitions (Tell, Don't Ask) */
void     vk_cmd_exec_reset_cmdbuf_state(vk_cmd_exec_t *ce);
void     vk_cmd_exec_reset_handoff_state(vk_cmd_exec_t *ce);
void     vk_cmd_exec_quiesce(vk_cmd_exec_t *ce);
void     vk_cmd_exec_set_parallel_stitch(vk_cmd_exec_t *ce, uint32_t enc_opts);
void     vk_cmd_exec_on_end_frame(vk_cmd_exec_t *ce);
void     vk_cmd_exec_mark_comp_dirty(vk_cmd_exec_t *ce);
void     vk_cmd_exec_restore_push_const(vk_cmd_exec_t *ce);
void     vk_cmd_exec_reopen_pass_after_ring_flush(vk_cmd_exec_t *ce);
uint32_t vk_cmd_exec_take_flip_draws(vk_cmd_exec_t *ce);

#ifdef __cplusplus
}
#endif

#endif /* VK_CMD_EXEC_H */
