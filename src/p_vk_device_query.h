/*
 * Blacksmith/patrons/patron_vk/src/p_vk_device_query.h
 * Layer-2b deep module: Vulkan physical-device properties, limits, extensions,
 * surface capabilities, format feature queries, pNext patch generation, and
 * synchronous VK_KIND_ASK dispatcher.
 * Pure C11 — opaque vk_device_query_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef VK_DEVICE_QUERY_H
#define VK_DEVICE_QUERY_H

#include "bs_core_abi.h"
#include "bs_abi_handles.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1   bs_forge_frame_contract_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct bs_forge_temper_service_v1   bs_forge_temper_service_v1_t;
typedef struct bs_display_metrics bs_display_metrics_t;
typedef struct p_vk_kit_buffer         p_vk_kit_buffer_t;
typedef struct p_vk_disk_cache      p_vk_disk_cache_t;
typedef struct p_vk_kit_sync    p_vk_kit_sync_t;
typedef struct p_vk_images         p_vk_images_t;
typedef struct p_vk_shader_sched        p_vk_shader_sched_t;
typedef struct p_vk_renderpass          p_vk_renderpass_t;
typedef struct p_vk_descriptors        p_vk_descriptors_t;
typedef struct p_vk_gfx_pipes          p_vk_gfx_pipes_t;
typedef struct p_vk_rt_pipes     p_vk_rt_pipes_t;

typedef struct vk_device_query vk_device_query_t;

typedef struct vk_device_query_deps {
    const bs_forge_frame_contract_v1_t   *frame;
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_temper_service_v1_t   *temper_svc;
    p_vk_kit_buffer_t           *mm;
    p_vk_disk_cache_t        *pcache;
    p_vk_kit_sync_t      *sync;
    p_vk_images_t           *tex;
    p_vk_shader_sched_t          *comp;
    p_vk_renderpass_t            *rp;
    p_vk_descriptors_t          *desc;
    p_vk_gfx_pipes_t            *pso;
    p_vk_rt_pipes_t       *rt_mgr;
    uint32_t                core_caps_flags;
    uint64_t                uma_total_bytes;
    uint8_t                 fake_nv;

    const bs_display_metrics_t *(*get_display_metrics)(void *cb_ctx);
    const void                 *(*uma_ptr)(void *cb_ctx, const bs_vk_bulk_ref_t *ref);
    int                         (*emit_return)(void *cb_ctx, const void *data, uint32_t len);
    uint64_t                    (*get_frame_n)(void *cb_ctx);
    uint64_t                    (*commit_frame)(void *cb_ctx, uint32_t flags, uint64_t explicit_fn);
    void                        (*handle_sync_commit)(void *cb_ctx, uint32_t mode, uint32_t arg1,
                                                      uint64_t aux_u64, uint64_t *out_committed_fn,
                                                      uint64_t *out_wait_fn);
    int                         (*host_read_image)(void *cb_ctx, const vk_ask_host_img_read_in_t *in,
                                                   void *dst_uma, uint32_t out_cap, uint32_t *out_bytes);
    bs_rate_map_id              (*resolve_rate_map)(void *cb_ctx, uint32_t slot, uint32_t gen);
    void                       *cb_ctx;
} vk_device_query_deps_t;

vk_device_query_t *vk_device_query_create(const vk_device_query_deps_t *deps);
void               vk_device_query_destroy(vk_device_query_t *dq);

/* Handles a VK_KIND_ASK packet and emits the response via deps.emit_return. */
int vk_device_query_handle_ask(vk_device_query_t *dq, const void *body, uint32_t body_len);

#ifdef __cplusplus
}
#endif

#endif /* VK_DEVICE_QUERY_H */
