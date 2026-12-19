/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_image.h
 * Layer-0/1a opaque deep module owning physical Metal texture slot allocation,
 * Tier-1/Tier-2 free-slot scanning, frame-paced deferred retirement, and
 * Tier-2 LRU eviction policy (injected via narrow DI callbacks).
 *
 * Pure C23 — ZERO struct bodies, ZERO peer .h includes, ZERO header inlines.
 */
#ifndef P_VK_KIT_IMAGE_H
#define P_VK_KIT_IMAGE_H

#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_sync_service_v1     bs_forge_sync_service_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;

typedef struct p_vk_kit_image p_vk_kit_image_t;

/* Narrow DI callbacks decoupling physical slot eviction from virtual texture internals. */
typedef int      (*vk_tex_phys_evict_probe_fn)(void *cb_ctx, uint32_t owner_vtex, uint64_t host_frame_n,
                                               int *out_is_cold, int *out_is_bound, uint64_t *out_lru_tick);
typedef uint64_t (*vk_tex_phys_evict_commit_fn)(void *cb_ctx, uint32_t owner_vtex, uint32_t victim_ps);

typedef struct p_vk_kit_image_deps {
    const bs_forge_sync_service_v1_t     *sync_svc;
    const bs_forge_resource_service_v1_t *res_svc;
    vk_tex_phys_evict_probe_fn            evict_probe_fn;
    vk_tex_phys_evict_commit_fn           evict_commit_fn;
    void                                 *cb_ctx;
} p_vk_kit_image_deps_t;

typedef struct p_vk_kit_image_stats {
    uint32_t t2_used;
    uint32_t t2_live;
    uint32_t t2_evictions;
    uint32_t t2_alloc_fails;
} p_vk_kit_image_stats_t;

p_vk_kit_image_t *p_vk_kit_image_create(const p_vk_kit_image_deps_t *deps);
void                p_vk_kit_image_destroy(p_vk_kit_image_t *pool);

[[gnu::const]] int p_vk_kit_image_valid(uint32_t ps);
uint32_t           p_vk_kit_image_alloc(p_vk_kit_image_t *pool, int tier1, uint32_t owner_vtex,
                                          uint64_t host_frame_n, uint32_t *out_gen);
uint32_t           p_vk_kit_image_next_gen(p_vk_kit_image_t *pool, uint32_t ps);
void               p_vk_kit_image_retire(p_vk_kit_image_t *pool, uint32_t owner_vtex,
                                           uint32_t ps, uint64_t retire_frame);
void               p_vk_kit_image_release_unused(p_vk_kit_image_t *pool, uint32_t ps);
void               p_vk_kit_image_retire_up_to(p_vk_kit_image_t *pool, uint64_t done_frame);
uint32_t           p_vk_kit_image_owner(const p_vk_kit_image_t *pool, uint32_t ps);
void               p_vk_kit_image_set_id(p_vk_kit_image_t *pool, uint32_t ps, uint32_t gen,
                                           bs_tex_id tid, uint64_t retire_serial);
void               p_vk_kit_image_destroy_id(p_vk_kit_image_t *pool, uint32_t ps, uint32_t gen,
                                               uint64_t retire_serial);
bs_tex_id          p_vk_kit_image_resolve_id(const p_vk_kit_image_t *pool, uint32_t ps, uint32_t gen);
uint8_t            p_vk_kit_image_tex_kind(const p_vk_kit_image_t *pool, uint32_t ps, uint32_t gen);
bs_tex_id          p_vk_kit_image_get_blit_2da_view(p_vk_kit_image_t *pool, uint32_t ps, uint32_t gen,
                                                    uint32_t mtl_fmt, uint32_t mips, uint32_t layers);
int                p_vk_kit_image_ensure_resolve_tmp(p_vk_kit_image_t *pool, uint32_t slot,
                                                     uint32_t w, uint32_t h, uint32_t mtl_fmt,
                                                     uint64_t retire_serial, uint32_t *out_gen);
int                p_vk_kit_image_ensure_3d_stage(p_vk_kit_image_t *pool, uint32_t idx,
                                                  uint32_t w, uint32_t h, uint32_t layers,
                                                  uint32_t mtl_fmt, uint32_t samples,
                                                  uint64_t retire_serial,
                                                  uint32_t *out_slot, uint32_t *out_gen);
int                p_vk_kit_image_ensure_fb_stage(p_vk_kit_image_t *pool,
                                                  const uint32_t *excl_slots, uint32_t excl_cnt,
                                                  uint32_t w, uint32_t h,
                                                  uint32_t mips, uint32_t layers, uint32_t mtl_fmt,
                                                  uint32_t samples, uint32_t tex_type,
                                                  uint64_t retire_serial,
                                                  uint32_t *out_slot, uint32_t *out_gen);
void               p_vk_kit_image_get_stats(const p_vk_kit_image_t *pool,
                                              p_vk_kit_image_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_IMAGE_H */
