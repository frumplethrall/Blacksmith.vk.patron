/*
 * Blacksmith/patrons/patron_vk/src/p_vk_transfer_exec.h
 * Layer-2b deep module: Out-of-pass transfer, buffer copy/update/fill, image copy/clear/
 * resolve/blit, and MSAA depth-stencil resolve execution engine.
 * Pure C11 — opaque vk_transfer_exec_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef VK_TRANSFER_EXEC_H
#define VK_TRANSFER_EXEC_H

#include "bs_core_abi.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_kit_pipe                p_vk_kit_pipe_t;
typedef struct bs_forge_frame_contract_v1   bs_forge_frame_contract_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
struct bs_core_cmd_enc;
typedef struct bs_nibbler        bs_nibbler_t;
typedef struct bs_anvil          bs_anvil_t;
typedef struct bs_anvil_stream   bs_anvil_stream_t;
typedef struct bs_cast_vol            bs_cast_vol_t;
typedef struct bs_cast_vol_service_v1 bs_cast_vol_service_v1_t;
typedef struct p_vk_kit_buffer        p_vk_kit_buffer_t;
typedef struct p_vk_images        p_vk_images_t;
typedef struct p_vk_renderpass         p_vk_renderpass_t;
typedef struct p_vk_gfx_pipes        p_vk_gfx_pipes_t;
typedef struct p_vk_shader_sched       p_vk_shader_sched_t;
typedef struct vk_cmd_liveness   vk_cmd_liveness_t;
typedef struct vk_pass_hazards     vk_pass_hazards_t;
typedef struct vk_diag_capture     vk_diag_capture_t;
typedef struct vk_int_resolve_desc vk_int_resolve_desc_t;

typedef struct vk_transfer_exec vk_transfer_exec_t;

typedef struct vk_transfer_exec_deps {
    p_vk_kit_pipe_t                      *pipes;
    const bs_forge_frame_contract_v1_t   *frame;
    const bs_forge_resource_service_v1_t *res_svc;
    p_vk_kit_buffer_t            *mm;
    bs_nibbler_t            *nibbler;
    bs_anvil_t              *rg;
    bs_anvil_stream_t       *anvil_stream;
    bs_cast_vol_t                  *vol;
    const bs_cast_vol_service_v1_t *vol_vt;
    p_vk_images_t            *tex;
    const p_vk_renderpass_t       *rp;
    p_vk_gfx_pipes_t            *pso;
    p_vk_shader_sched_t           *comp;
    const vk_cmd_liveness_t *liveness;
    vk_pass_hazards_t       *hazards;
    vk_diag_capture_t       *diag;
    uint32_t                 job_boot_fill_buf;

    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t           (*get_frame_n)(void *cb_ctx);
    uint32_t           (*get_flip_seq)(void *cb_ctx);
    void               (*get_swap_info)(void *cb_ctx, uint32_t *w, uint32_t *h, uint32_t *rt_gen);
    const void        *(*uma_ptr)(void *cb_ctx, const bs_vk_bulk_ref_t *ref);
    void               (*quiesce)(void *cb_ctx, uint32_t flags);
    void               (*on_comp_dirty)(void *cb_ctx);
    void               (*begin_pass)(void *cb_ctx, const bs_core_pass_desc_t *bp);
    void               (*end_pass)(void *cb_ctx);
    void               (*restore_push)(void *cb_ctx);
    int                (*submit_async)(void *cb_ctx, uint32_t job_kind, const void *data, uint32_t len);
    void               (*commit_and_wait)(void *cb_ctx);
    void              *cb_ctx;
} vk_transfer_exec_deps_t;

vk_transfer_exec_t *vk_transfer_exec_create(const vk_transfer_exec_deps_t *deps);
void                vk_transfer_exec_destroy(vk_transfer_exec_t *tx);

void vk_transfer_exec_copy_buf(vk_transfer_exec_t *tx, const vk_cmd_copy_buf_t *c);
void vk_transfer_exec_update_buf(vk_transfer_exec_t *tx, const vk_cmd_update_buf_t *c);
void vk_transfer_exec_fill_buf(vk_transfer_exec_t *tx, const vk_cmd_fill_buf_t *c);
void vk_transfer_exec_copy_buf_to_img(vk_transfer_exec_t *tx, const vk_cmd_copy_buf_to_img_t *c);
void vk_transfer_exec_copy_img(vk_transfer_exec_t *tx, const vk_cmd_copy_img_t *c,
                               const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]);
void vk_transfer_exec_copy_img_to_buf(vk_transfer_exec_t *tx, const vk_cmd_copy_img_to_buf_t *c);
int  vk_transfer_exec_host_read_image(vk_transfer_exec_t *tx, const vk_ask_host_img_read_in_t *in,
                                      void *dst_uma, uint32_t out_cap, uint32_t *out_bytes);
void vk_transfer_exec_clear_img(vk_transfer_exec_t *tx, const vk_cmd_clear_img_t *c);
void vk_transfer_exec_resolve_int_msaa(vk_transfer_exec_t *tx, const vk_int_resolve_desc_t *rd);
void vk_transfer_exec_resolve_img(vk_transfer_exec_t *tx, const vk_cmd_resolve_img_t *c,
                                  const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                                  const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]);
void vk_transfer_exec_blit_img(vk_transfer_exec_t *tx, const vk_cmd_blit_img_t *c,
                               const uint8_t *base, uint32_t after_off, uint32_t byte_len,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]);
void vk_transfer_exec_sync_ycbcr_views(vk_transfer_exec_t *tx);

#ifdef __cplusplus
}
#endif

#endif /* VK_TRANSFER_EXEC_H */
