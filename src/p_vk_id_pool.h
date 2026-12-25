/*
 * Blacksmith/patrons/patron_vk/src/p_vk_id_pool.h
 * Layer-0 opaque deep module owning reusable virtual object ID pools with
 * double-free-safe occupancy bitmaps, reserved-range skipping, and rollback-safe
 * dynamic capacity growth.
 *
 * Pure C11 — opaque vk_id_pool_t (ZERO struct bodies, ZERO mutexes, ZERO peer
 * .h includes, ZERO header static inline, ZERO mutable globals).
 */
#ifndef VK_ID_POOL_H
#define VK_ID_POOL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vk_id_pool vk_id_pool_t;

typedef struct vk_id_pool_cfg {
    uint32_t min_id;    /* first allocatable ID (typically 1 or 64) */
    uint32_t init_cap;  /* initial exclusive array bound */
    uint32_t max_cap;   /* maximum exclusive array bound (>= init_cap; equal = fixed) */
    uint32_t skip_lo;   /* optional reserved hole [skip_lo, skip_hi) to skip (0,0 = none) */
    uint32_t skip_hi;
} vk_id_pool_cfg_t;

/* Grow hook called BEFORE the pool commits new_cap. Must return 1 on success,
 * or 0 on OOM without mutating existing caller arrays. */
typedef int (*vk_id_pool_grow_fn)(uint32_t old_cap, uint32_t new_cap, void *ctx);

vk_id_pool_t *vk_id_pool_create(const vk_id_pool_cfg_t *cfg);
vk_id_pool_t *vk_id_pool_create_gen(const vk_id_pool_cfg_t *cfg);
void          vk_id_pool_destroy(vk_id_pool_t *pool);

uint32_t vk_id_pool_alloc(vk_id_pool_t *pool, vk_id_pool_grow_fn on_grow, void *grow_ctx);
uint32_t vk_id_pool_alloc_gen(vk_id_pool_t *pool, vk_id_pool_grow_fn on_grow, void *grow_ctx, uint32_t *out_gen);
uint32_t vk_id_pool_alloc_top_gen(vk_id_pool_t *pool, uint32_t *out_gen);
void     vk_id_pool_free(vk_id_pool_t *pool, uint32_t id);
void     vk_id_pool_free_gen(vk_id_pool_t *pool, uint32_t id, uint32_t expected_gen);
int      vk_id_pool_claim(vk_id_pool_t *pool, uint32_t id);
int      vk_id_pool_claim_exclusive_gen(vk_id_pool_t *pool, uint32_t id, uint32_t *out_gen);
int      vk_id_pool_is_used(const vk_id_pool_t *pool, uint32_t id);
uint32_t vk_id_pool_high_water(const vk_id_pool_t *pool);

#ifdef __cplusplus
}
#endif

#endif /* VK_ID_POOL_H */
