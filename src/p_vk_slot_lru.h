/*
 * Blacksmith/patrons/patron_vk/src/p_vk_slot_lru.h
 * Layer-0 opaque deep module owning 3-tier LRU + content-addressed physical
 * pipeline slot sharing (Graphics & Compute PSOs).
 *
 * Pure C11 — opaque p_vk_slot_lru_t (ZERO struct bodies, ZERO mutexes, ZERO peer
 * .h includes, ZERO header static inline, ZERO mutable globals).
 */
#ifndef P_VK_SLOT_LRU_H
#define P_VK_SLOT_LRU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_slot_lru p_vk_slot_lru_t;

typedef void (*p_vk_slot_lru_evict_fn)(uint32_t evicted_slot, void *ctx);
typedef void (*p_vk_slot_lru_visit_fn)(uint32_t slot, uint32_t gen, void *ctx);

p_vk_slot_lru_t *p_vk_slot_lru_create(uint32_t base_slot, uint32_t max_slot);
void           p_vk_slot_lru_destroy(p_vk_slot_lru_t *lru);

int      p_vk_slot_lru_has_headroom(const p_vk_slot_lru_t *lru);
uint32_t p_vk_slot_lru_live_count(const p_vk_slot_lru_t *lru);
uint32_t p_vk_slot_lru_owner(const p_vk_slot_lru_t *lru, uint32_t slot);
uint32_t p_vk_slot_lru_gen(const p_vk_slot_lru_t *lru, uint32_t slot);
void     p_vk_slot_lru_for_each_allocated(const p_vk_slot_lru_t *lru, p_vk_slot_lru_visit_fn fn, void *ctx);

int      p_vk_slot_lru_try_share(p_vk_slot_lru_t *lru, uint64_t klo, uint64_t khi,
                               uint32_t owner_id, uint64_t frame_n,
                               uint32_t *out_slot, uint32_t *out_gen, uint64_t *out_tick);

int      p_vk_slot_lru_alloc_or_evict(p_vk_slot_lru_t *lru, uint32_t owner_id,
                                    int has_key, uint64_t klo, uint64_t khi, uint64_t frame_n,
                                    p_vk_slot_lru_evict_fn on_evict, void *evict_ctx,
                                    uint32_t *out_slot, uint32_t *out_gen, uint64_t *out_tick);

uint64_t p_vk_slot_lru_touch(p_vk_slot_lru_t *lru, uint32_t slot, uint32_t owner_id, uint64_t frame_n);
void     p_vk_slot_lru_release(p_vk_slot_lru_t *lru, uint32_t slot, uint32_t owner_id);
void     p_vk_slot_lru_invalidate_key(p_vk_slot_lru_t *lru, uint32_t slot);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_SLOT_LRU_H */
