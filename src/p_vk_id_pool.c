/*
 * Blacksmith/patrons/patron_vk/src/p_vk_id_pool.c
 * Layer-0 opaque virtual ID allocator with LIFO free-list, double-free-safe
 * occupancy bitmap, reserved-hole skipping, and atomic OOM rollback on growth.
 *
 * Pure C11, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO globals.
 */
#include "p_vk_id_pool.h"
#include "bs_bellows_mem_ops.h"

#include <stdlib.h>
#include <string.h>

struct vk_id_pool {
    uint32_t  min_id;
    uint32_t  cap;
    uint32_t  max_cap;
    uint32_t  skip_lo;
    uint32_t  skip_hi;
    uint32_t  next_id;
    uint32_t  high_water;
    uint32_t *free_stack;
    uint32_t  free_cnt;
    uint64_t *used_bits;
    uint32_t  used_words;
};

static int pool_in_skip(const vk_id_pool_t *p, uint32_t id) {
    return (p->skip_hi > p->skip_lo && id >= p->skip_lo && id < p->skip_hi) ? 1 : 0;
}

static int pool_bit_get(const vk_id_pool_t *p, uint32_t id) {
    uint32_t w = id >> 6u;
    if (w >= p->used_words) return 0;
    return (p->used_bits[w] & (1ull << (id & 63u))) != 0ull ? 1 : 0;
}

static void pool_bit_set(vk_id_pool_t *p, uint32_t id) {
    uint32_t w = id >> 6u;
    if (w < p->used_words) p->used_bits[w] |= (1ull << (id & 63u));
}

static void pool_bit_clr(vk_id_pool_t *p, uint32_t id) {
    uint32_t w = id >> 6u;
    if (w < p->used_words) p->used_bits[w] &= ~(1ull << (id & 63u));
}

static int pool_try_grow(vk_id_pool_t *p, vk_id_pool_grow_fn on_grow, void *grow_ctx) {
    if (p->cap >= p->max_cap) return 0;
    uint32_t old_cap = p->cap;
    uint32_t new_cap = (old_cap <= (p->max_cap / 2u)) ? (old_cap * 2u) : p->max_cap;
    if (new_cap <= old_cap) return 0;

    uint32_t new_words = (new_cap + 63u) >> 6u;
    uint32_t *nf = (uint32_t *)bs_mem_host_alloc(NULL, (uint64_t)new_cap * sizeof(uint32_t), 16u);
    uint64_t *nb = (uint64_t *)bs_mem_host_calloc(NULL, new_words, sizeof(uint64_t));
    if (!nf || !nb) {
        bs_mem_host_free(NULL, nf);
        bs_mem_host_free(NULL, nb);
        return 0;
    }
    if (on_grow && !on_grow(old_cap, new_cap, grow_ctx)) {
        bs_mem_host_free(NULL, nf);
        bs_mem_host_free(NULL, nb);
        return 0;
    }
    if (p->free_cnt > 0u && p->free_stack) {
        (void)bs_mem_copy(NULL, nf, (uint64_t)new_cap * sizeof(uint32_t),
                          p->free_stack, (uint64_t)p->free_cnt * sizeof(uint32_t));
    }
    if (p->used_words > 0u && p->used_bits) {
        (void)bs_mem_copy(NULL, nb, (uint64_t)new_words * sizeof(uint64_t),
                          p->used_bits, (uint64_t)p->used_words * sizeof(uint64_t));
    }
    bs_mem_host_free(NULL, p->free_stack);
    bs_mem_host_free(NULL, p->used_bits);
    p->free_stack = nf;
    p->used_bits  = nb;
    p->used_words = new_words;
    p->cap        = new_cap;
    return 1;
}

vk_id_pool_t *vk_id_pool_create(const vk_id_pool_cfg_t *cfg) {
    if (!cfg || cfg->init_cap == 0u || cfg->max_cap < cfg->init_cap || cfg->min_id >= cfg->init_cap) {
        return NULL;
    }
    vk_id_pool_t *p = (vk_id_pool_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*p));
    if (!p) return NULL;
    uint32_t words = (cfg->init_cap + 63u) >> 6u;
    p->free_stack = (uint32_t *)bs_mem_host_calloc(NULL, cfg->init_cap, sizeof(uint32_t));
    p->used_bits  = (uint64_t *)bs_mem_host_calloc(NULL, words, sizeof(uint64_t));
    if (!p->free_stack || !p->used_bits) {
        bs_mem_host_free(NULL, p->free_stack);
        bs_mem_host_free(NULL, p->used_bits);
        bs_mem_host_free(NULL, p);
        return NULL;
    }
    p->min_id     = cfg->min_id;
    p->cap        = cfg->init_cap;
    p->max_cap    = cfg->max_cap;
    p->skip_lo    = cfg->skip_lo;
    p->skip_hi    = cfg->skip_hi;
    p->next_id    = cfg->min_id;
    p->high_water = cfg->min_id;
    p->used_words = words;
    return p;
}

void vk_id_pool_destroy(vk_id_pool_t *pool) {
    if (!pool) return;
    bs_mem_host_free(NULL, pool->free_stack);
    bs_mem_host_free(NULL, pool->used_bits);
    bs_mem_host_free(NULL, pool);
}

uint32_t vk_id_pool_alloc(vk_id_pool_t *pool, vk_id_pool_grow_fn on_grow, void *grow_ctx) {
    if (!pool) return 0u;
    while (pool->free_cnt > 0u) {
        uint32_t cand = pool->free_stack[--pool->free_cnt];
        if (cand >= pool->min_id && cand < pool->cap && !pool_in_skip(pool, cand) && !pool_bit_get(pool, cand)) {
            pool_bit_set(pool, cand);
            if (cand + 1u > pool->high_water) pool->high_water = cand + 1u;
            return cand;
        }
    }
    for (;;) {
        while (pool->next_id < pool->cap) {
            if (pool_in_skip(pool, pool->next_id)) {
                pool->next_id = pool->skip_hi;
                continue;
            }
            uint32_t cand = pool->next_id++;
            if (!pool_bit_get(pool, cand)) {
                pool_bit_set(pool, cand);
                if (cand + 1u > pool->high_water) pool->high_water = cand + 1u;
                return cand;
            }
        }
        if (!pool_try_grow(pool, on_grow, grow_ctx)) return 0u;
    }
}

void vk_id_pool_free(vk_id_pool_t *pool, uint32_t id) {
    if (!pool || id < pool->min_id || id >= pool->cap || pool_in_skip(pool, id)) return;
    if (!pool_bit_get(pool, id)) return;
    pool_bit_clr(pool, id);
    if (pool->free_cnt < pool->cap) {
        pool->free_stack[pool->free_cnt++] = id;
    }
}

int vk_id_pool_claim(vk_id_pool_t *pool, uint32_t id) {
    if (!pool || id < pool->min_id || id >= pool->cap || pool_in_skip(pool, id)) return 0;
    pool_bit_set(pool, id);
    if (id + 1u > pool->high_water) pool->high_water = id + 1u;
    return 1;
}

int vk_id_pool_is_used(const vk_id_pool_t *pool, uint32_t id) {
    if (!pool || id < pool->min_id || id >= pool->cap) return 0;
    return pool_bit_get(pool, id);
}

uint32_t vk_id_pool_high_water(const vk_id_pool_t *pool) {
    return pool ? pool->high_water : 0u;
}
