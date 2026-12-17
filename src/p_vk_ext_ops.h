/*
 * Blacksmith/patrons/patron_vk/src/p_vk_ext_ops.h
 * Layer-2b deep module: Metal 4 HAL v2 & modern Vulkan extension control packet
 * engine — owns Sparse Heaps/Resources, VRS Rate Maps, Graphics Pipeline Libraries
 * (GPL/VFT), Ray Tracing AS/Instances/Isect Tables, MetalFX Upscale/Denoise/FG,
 * Apple M5 Neural Accelerators (MTLTensor/ML PSO), Direct Async Storage I/O, and
 * Queue-Targeted Async Compute Submit.
 *
 * Pure C11 — opaque p_vk_ext_ops_t, ZERO peer .h includes, ZERO header inlines,
 * explicit DI via p_vk_ext_ops_deps_t.
 */
#ifndef P_VK_EXT_OPS_H
#define P_VK_EXT_OPS_H

#include "bs_abi_handles.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd;
struct bs_core_cmd_enc;
typedef struct bs_forge_frame_contract_v1   bs_forge_frame_contract_v1_t;
typedef struct p_vk_kit_pipe                p_vk_kit_pipe_t;
typedef struct bs_forge_sync_service_v1     bs_forge_sync_service_v1_t;
typedef struct bs_forge_display_service_v1  bs_forge_display_service_v1_t;
typedef struct bs_forge_polish_service_v1   bs_forge_polish_service_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct bs_vk_bulk_ref              bs_vk_bulk_ref_t;
typedef struct bs_anvil                    bs_anvil_t;
typedef struct p_vk_kit_buffer                  p_vk_kit_buffer_t;
typedef struct p_vk_images                  p_vk_images_t;
typedef struct p_vk_rt_pipes              p_vk_rt_pipes_t;

typedef struct p_vk_ext_ops      p_vk_ext_ops_t;

typedef struct p_vk_ext_ops_deps {
    struct bs_core_cmd                   *core_cmd;
    const bs_forge_frame_contract_v1_t   *frame;
    p_vk_kit_pipe_t                      *pipes;
    const bs_forge_sync_service_v1_t     *sync_svc;
    const bs_forge_display_service_v1_t  *disp_svc;
    const bs_forge_polish_service_v1_t   *polish_svc;
    const bs_forge_resource_service_v1_t *res_svc;
    p_vk_kit_buffer_t                         *mm;
    bs_anvil_t                          *rg;
    p_vk_images_t                        *tex;
    p_vk_rt_pipes_t                    *rt_mgr;
    uint32_t                             core_caps_flags;

    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t                (*get_frame_n)(void *cb_ctx);
    uint64_t                (*next_frame_n)(void *cb_ctx);
    const void             *(*uma_ptr)(void *cb_ctx, const bs_vk_bulk_ref_t *ref);
    void                    (*run_on_temp_enc)(void *cb_ctx, struct bs_core_cmd_enc *qenc,
                                               const uint8_t *cb_bytes, uint32_t cb_len);
    bs_event_id        (*resolve_sem)(void *cb_ctx, uint32_t sem_id, uint32_t sem_gen);
    void              *cb_ctx;
} p_vk_ext_ops_deps_t;

p_vk_ext_ops_t *p_vk_ext_ops_create(const p_vk_ext_ops_deps_t *deps);
void           p_vk_ext_ops_destroy(p_vk_ext_ops_t *ec);

/* Returns 1 if `kind` was an extension control packet and was handled, 0 otherwise. */
int            p_vk_ext_ops_handle(p_vk_ext_ops_t *ec, uint32_t kind, const void *body, uint32_t body_len);
bs_fx_id       p_vk_ext_ops_resolve_fx(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen);
bs_rate_map_id p_vk_ext_ops_resolve_rate_map(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen);
bs_tensor_id   p_vk_ext_ops_resolve_tensor(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen);
bs_heap_id     p_vk_ext_ops_resolve_heap(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_EXT_OPS_H */
