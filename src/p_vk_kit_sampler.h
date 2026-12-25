/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_sampler.h
 * Layer-1a opaque leaf module: Virtual VkSampler deduplication, built-in
 * internal sampler ownership, and Option A bs_smp_id resolution via forge_resource.
 *
 * Pure C23 — opaque p_vk_kit_sampler_t, ZERO peer .h includes, ZERO header inlines.
 */
#ifndef P_VK_KIT_SAMPLER_H
#define P_VK_KIT_SAMPLER_H

#include "bs_abi_handles.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct vk_create_sampler_pkt        vk_create_sampler_pkt_t;

typedef struct p_vk_kit_sampler p_vk_kit_sampler_t;

typedef struct p_vk_kit_sampler_deps {
    const bs_forge_resource_service_v1_t *res_svc;
} p_vk_kit_sampler_deps_t;

typedef struct vk_smp_info {
    uint64_t smp_id_raw;
    uint32_t linear;
    uint32_t clamp;
    float    lod_bias;
    float    lod_min;
    float    lod_max;
    uint8_t  valid;
    uint8_t  is_builtin;
} vk_smp_info_t;

p_vk_kit_sampler_t *p_vk_kit_sampler_create(const p_vk_kit_sampler_deps_t *deps);
void          p_vk_kit_sampler_destroy(p_vk_kit_sampler_t *sm);

uint32_t  p_vk_kit_sampler_alloc_id(p_vk_kit_sampler_t *sm, uint32_t *out_gen);
void      p_vk_kit_sampler_retire_up_to(p_vk_kit_sampler_t *sm, uint64_t done_frame);
int       p_vk_kit_sampler_create_smp(p_vk_kit_sampler_t *sm, const vk_create_sampler_pkt_t *p, uint64_t host_frame_n);
void      p_vk_kit_sampler_destroy_smp(p_vk_kit_sampler_t *sm, uint32_t vsmp, uint32_t vgen,
                                 uint64_t retire_after_frame, uint64_t host_frame_n);
bs_smp_id p_vk_kit_sampler_resolve(const p_vk_kit_sampler_t *sm, uint32_t vsmp, uint32_t vgen);
int       p_vk_kit_sampler_get_info(const p_vk_kit_sampler_t *sm, uint32_t vsmp, vk_smp_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_SAMPLER_H */
