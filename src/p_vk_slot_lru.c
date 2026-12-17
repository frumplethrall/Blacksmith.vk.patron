/*
 * Blacksmith/patrons/patron_vk/src/p_vk_slot_lru.c
 * Layer-0 opaque 3-tier physical slot LRU + O(1) content-addressed sharing owner
 * with lazy 2x dynamic growth and O(1) FIFO reuse of unreferenced slots.
 *
 * Pure C23, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO globals.
 */
#include "p_vk_slot_lru.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_mem_ops.h"

#include <stddef.h>

#define LRU_INIT_CAP    256u
#define LRU_UNR_NONE    UINT32_MAX
#define LRU_HASH_EMPTY  0u
#define LRU_HASH_TOMB   UINT32_MAX

typedef struct vk_phys_slot_meta {
    uint32_t owner;
    uint32_t gen;
    uint32_t refs;
    uint32_t unr_prev;
    uint32_t unr_next;
    uint8_t  in_unr;
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t lru_frame;
    uint64_t lru_tick;
} vk_phys_slot_meta_t;

struct p_vk_slot_lru {
    uint32_t             base_slot;
    uint32_t             max_slot;
    uint32_t             max_count;
    uint32_t             cap;
    uint32_t             allocated;
    uint32_t             live;
    uint32_t             unr_head;
    uint32_t             unr_tail;
    uint64_t             clock;
    vk_phys_slot_meta_t *slots;
    uint32_t            *hash_slots; /* 0 = empty, UINT32_MAX = tomb, else (idx + 1) */
    uint32_t             hash_cap;
    uint32_t             hash_used;
    uint32_t             hash_live;
};

static vk_phys_slot_meta_t *lru_at(const p_vk_slot_lru_t *lru, uint32_t slot) {
    if (!lru || !lru->slots || slot < lru->base_slot || slot > lru->max_slot) return NULL;
    uint32_t idx = slot - lru->base_slot;
    if (idx >= lru->allocated) return NULL;
    return &lru->slots[idx];
}

static uint32_t lru_hash_bucket(uint64_t klo, uint64_t khi, uint32_t cap) {
    return (uint32_t)(bs_hash_combine64(klo, khi) & (uint64_t)(cap - 1u));
}

static void lru_unr_push_tail(p_vk_slot_lru_t *lru, uint32_t idx) {
    vk_phys_slot_meta_t *s = &lru->slots[idx];
    if (s->in_unr) return;
    s->in_unr   = 1u;
    s->unr_prev = lru->unr_tail;
    s->unr_next = LRU_UNR_NONE;
    if (lru->unr_tail != LRU_UNR_NONE) {
        lru->slots[lru->unr_tail].unr_next = idx;
    } else {
        lru->unr_head = idx;
    }
    lru->unr_tail = idx;
}

static void lru_unr_unlink(p_vk_slot_lru_t *lru, uint32_t idx) {
    vk_phys_slot_meta_t *s = &lru->slots[idx];
    if (!s->in_unr) return;
    if (s->unr_prev != LRU_UNR_NONE) {
        lru->slots[s->unr_prev].unr_next = s->unr_next;
    } else {
        lru->unr_head = s->unr_next;
    }
    if (s->unr_next != LRU_UNR_NONE) {
        lru->slots[s->unr_next].unr_prev = s->unr_prev;
    } else {
        lru->unr_tail = s->unr_prev;
    }
    s->unr_prev = LRU_UNR_NONE;
    s->unr_next = LRU_UNR_NONE;
    s->in_unr   = 0u;
}

static int lru_hash_rehash(p_vk_slot_lru_t *lru, uint32_t new_cap) {
    uint32_t *nt = (uint32_t *)bs_mem_host_calloc(NULL, new_cap, sizeof(uint32_t));
    if (!nt) return 0;
    uint32_t mask = new_cap - 1u;
    uint32_t live = 0u;
    for (uint32_t i = 0u; i < lru->allocated; i++) {
        const vk_phys_slot_meta_t *s = &lru->slots[i];
        if (s->gen == 0u || (s->key_lo == 0ull && s->key_hi == 0ull)) continue;
        uint32_t pos = lru_hash_bucket(s->key_lo, s->key_hi, new_cap);
        while (nt[pos] != LRU_HASH_EMPTY) pos = (pos + 1u) & mask;
        nt[pos] = i + 1u;
        live++;
    }
    bs_mem_host_free(NULL, lru->hash_slots);
    lru->hash_slots = nt;
    lru->hash_cap   = new_cap;
    lru->hash_used  = live;
    lru->hash_live  = live;
    return 1;
}

static uint32_t lru_hash_find(const p_vk_slot_lru_t *lru, uint64_t klo, uint64_t khi) {
    if (!lru->hash_slots || lru->hash_cap == 0u) return LRU_UNR_NONE;
    uint32_t mask = lru->hash_cap - 1u;
    uint32_t pos  = lru_hash_bucket(klo, khi, lru->hash_cap);
    for (uint32_t n = 0u; n < lru->hash_cap; n++) {
        uint32_t v = lru->hash_slots[pos];
        if (v == LRU_HASH_EMPTY) return LRU_UNR_NONE;
        if (v != LRU_HASH_TOMB) {
            uint32_t idx = v - 1u;
            const vk_phys_slot_meta_t *s = &lru->slots[idx];
            if (s->gen != 0u && s->key_lo == klo && s->key_hi == khi) return idx;
        }
        pos = (pos + 1u) & mask;
    }
    return LRU_UNR_NONE;
}

static void lru_hash_remove(p_vk_slot_lru_t *lru, uint32_t idx, uint64_t klo, uint64_t khi) {
    if (!lru->hash_slots || lru->hash_cap == 0u || (klo == 0ull && khi == 0ull)) return;
    uint32_t mask = lru->hash_cap - 1u;
    uint32_t pos  = lru_hash_bucket(klo, khi, lru->hash_cap);
    uint32_t want = idx + 1u;
    for (uint32_t n = 0u; n < lru->hash_cap; n++) {
        uint32_t v = lru->hash_slots[pos];
        if (v == LRU_HASH_EMPTY) return;
        if (v == want) {
            lru->hash_slots[pos] = LRU_HASH_TOMB;
            if (lru->hash_live > 0u) lru->hash_live--;
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

static void lru_hash_insert(p_vk_slot_lru_t *lru, uint32_t idx, uint64_t klo, uint64_t khi) {
    if (!lru->hash_slots || lru->hash_cap == 0u || (klo == 0ull && khi == 0ull)) return;
    if ((uint64_t)(lru->hash_used + 1u) * 10ull >= (uint64_t)lru->hash_cap * 7ull) {
        uint32_t next_cap = ((uint64_t)(lru->hash_live + 1u) * 4ull >= (uint64_t)lru->hash_cap)
            ? (lru->hash_cap << 1u)
            : lru->hash_cap;
        if (next_cap > lru->hash_cap || lru->hash_used != lru->hash_live) {
            (void)lru_hash_rehash(lru, next_cap ? next_cap : lru->hash_cap);
        }
    }
    if (lru->hash_used >= lru->hash_cap) return;
    uint32_t mask       = lru->hash_cap - 1u;
    uint32_t pos        = lru_hash_bucket(klo, khi, lru->hash_cap);
    uint32_t first_tomb = LRU_UNR_NONE;
    for (uint32_t n = 0u; n < lru->hash_cap; n++) {
        uint32_t v = lru->hash_slots[pos];
        if (v == LRU_HASH_EMPTY) {
            if (first_tomb != LRU_UNR_NONE) {
                lru->hash_slots[first_tomb] = idx + 1u;
            } else {
                lru->hash_slots[pos] = idx + 1u;
                lru->hash_used++;
            }
            lru->hash_live++;
            return;
        }
        if (v == LRU_HASH_TOMB && first_tomb == LRU_UNR_NONE) first_tomb = pos;
        pos = (pos + 1u) & mask;
    }
    if (first_tomb != LRU_UNR_NONE) {
        lru->hash_slots[first_tomb] = idx + 1u;
        lru->hash_live++;
    }
}

static int lru_grow_slots(p_vk_slot_lru_t *lru) {
    if (lru->cap >= lru->max_count) return 0;
    uint32_t new_cap = (lru->cap <= (lru->max_count >> 1u)) ? (lru->cap << 1u) : lru->max_count;
    if (new_cap <= lru->cap) new_cap = lru->max_count;
    vk_phys_slot_meta_t *ns = (vk_phys_slot_meta_t *)bs_mem_host_calloc(NULL, new_cap, sizeof(*ns));
    if (!ns) return 0;
    if (lru->allocated > 0u) {
        (void)bs_mem_copy(NULL, ns, (size_t)new_cap * sizeof(*ns),
                          lru->slots, (size_t)lru->allocated * sizeof(*ns));
    }
    bs_mem_host_free(NULL, lru->slots);
    lru->slots = ns;
    lru->cap   = new_cap;
    return 1;
}

p_vk_slot_lru_t *p_vk_slot_lru_create(uint32_t base_slot, uint32_t max_slot) {
    if (max_slot < base_slot) return NULL;
    uint32_t max_count = max_slot - base_slot + 1u;
    uint32_t init_cap  = (max_count < LRU_INIT_CAP) ? max_count : LRU_INIT_CAP;
    uint32_t init_hcap = 64u;
    while (init_hcap < init_cap * 2u) init_hcap <<= 1u;

    p_vk_slot_lru_t *lru = (p_vk_slot_lru_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*lru));
    if (!lru) return NULL;
    lru->slots      = (vk_phys_slot_meta_t *)bs_mem_host_calloc(NULL, init_cap, sizeof(*lru->slots));
    lru->hash_slots = (uint32_t *)bs_mem_host_calloc(NULL, init_hcap, sizeof(uint32_t));
    if (!lru->slots || !lru->hash_slots) {
        bs_mem_host_free(NULL, lru->hash_slots);
        bs_mem_host_free(NULL, lru->slots);
        bs_mem_host_free(NULL, lru);
        return NULL;
    }
    lru->base_slot = base_slot;
    lru->max_slot  = max_slot;
    lru->max_count = max_count;
    lru->cap       = init_cap;
    lru->hash_cap  = init_hcap;
    lru->unr_head  = LRU_UNR_NONE;
    lru->unr_tail  = LRU_UNR_NONE;
    return lru;
}

void p_vk_slot_lru_destroy(p_vk_slot_lru_t *lru) {
    if (!lru) return;
    bs_mem_host_free(NULL, lru->hash_slots);
    bs_mem_host_free(NULL, lru->slots);
    bs_mem_host_free(NULL, lru);
}

int p_vk_slot_lru_has_headroom(const p_vk_slot_lru_t *lru) {
    return (lru && lru->live < lru->max_count) ? 1 : 0;
}

uint32_t p_vk_slot_lru_live_count(const p_vk_slot_lru_t *lru) {
    return lru ? lru->live : 0u;
}

uint32_t p_vk_slot_lru_owner(const p_vk_slot_lru_t *lru, uint32_t slot) {
    const vk_phys_slot_meta_t *s = lru_at(lru, slot);
    return s ? s->owner : 0u;
}

uint32_t p_vk_slot_lru_gen(const p_vk_slot_lru_t *lru, uint32_t slot) {
    const vk_phys_slot_meta_t *s = lru_at(lru, slot);
    return s ? s->gen : 0u;
}

void p_vk_slot_lru_for_each_allocated(const p_vk_slot_lru_t *lru, p_vk_slot_lru_visit_fn fn, void *ctx) {
    if (!lru || !lru->slots || !fn) return;
    for (uint32_t i = 0u; i < lru->allocated; i++) {
        if (lru->slots[i].gen != 0u) {
            fn(lru->base_slot + i, lru->slots[i].gen, ctx);
        }
    }
}

int p_vk_slot_lru_try_share(p_vk_slot_lru_t *lru, uint64_t klo, uint64_t khi,
                          uint32_t owner_id, uint64_t frame_n,
                          uint32_t *out_slot, uint32_t *out_gen, uint64_t *out_tick) {
    if (!lru || !lru->slots || (klo == 0ull && khi == 0ull)) return 0;
    uint32_t idx = lru_hash_find(lru, klo, khi);
    if (idx == LRU_UNR_NONE) return 0;
    vk_phys_slot_meta_t *s = &lru->slots[idx];
    if (s->refs == 0u) {
        lru_unr_unlink(lru, idx);
        lru->live++;
    }
    s->refs++;
    if (s->owner == 0u) s->owner = owner_id;
    s->lru_frame = frame_n;
    s->lru_tick  = ++lru->clock;
    if (out_slot) *out_slot = lru->base_slot + idx;
    if (out_gen)  *out_gen  = s->gen;
    if (out_tick) *out_tick = s->lru_tick;
    return 1;
}

static uint32_t lru_pick_evict_idx(p_vk_slot_lru_t *lru, uint64_t frame_n,
                                   p_vk_slot_lru_evict_fn on_evict, void *evict_ctx) {
    uint32_t best_cold = LRU_UNR_NONE, best_any = 0u;
    uint64_t best_cold_t = UINT64_MAX, best_any_t = UINT64_MAX;
    for (uint32_t i = 0u; i < lru->allocated; i++) {
        const vk_phys_slot_meta_t *s = &lru->slots[i];
        if (s->gen == 0u) return i;
        if (s->lru_frame + 2ull < frame_n && s->lru_tick < best_cold_t) {
            best_cold_t = s->lru_tick;
            best_cold   = i;
        }
        if (s->lru_tick < best_any_t) {
            best_any_t = s->lru_tick;
            best_any   = i;
        }
    }
    uint32_t idx = (best_cold != LRU_UNR_NONE) ? best_cold : best_any;
    vk_phys_slot_meta_t *ev = &lru->slots[idx];
    if (ev->refs > 0u) {
        if (on_evict) on_evict(lru->base_slot + idx, evict_ctx);
        ev->refs = 0u;
        if (lru->live > 0u) lru->live--;
    }
    return idx;
}

int p_vk_slot_lru_alloc_or_evict(p_vk_slot_lru_t *lru, uint32_t owner_id,
                               int has_key, uint64_t klo, uint64_t khi, uint64_t frame_n,
                               p_vk_slot_lru_evict_fn on_evict, void *evict_ctx,
                               uint32_t *out_slot, uint32_t *out_gen, uint64_t *out_tick) {
    if (!lru || !lru->slots) return 0;
    uint32_t idx = LRU_UNR_NONE;
    if (lru->allocated < lru->cap) {
        idx = lru->allocated++;
    } else if (lru->unr_head != LRU_UNR_NONE) {
        idx = lru->unr_head;
        lru_unr_unlink(lru, idx);
    } else if (lru_grow_slots(lru)) {
        idx = lru->allocated++;
    } else {
        idx = lru_pick_evict_idx(lru, frame_n, on_evict, evict_ctx);
    }

    vk_phys_slot_meta_t *s = &lru->slots[idx];
    if (s->gen != 0u && (s->key_lo != 0ull || s->key_hi != 0ull)) {
        lru_hash_remove(lru, idx, s->key_lo, s->key_hi);
    }
    uint32_t gen = ++s->gen;
    if (gen == 0u) gen = ++s->gen;
    s->owner     = owner_id;
    s->refs      = 1u;
    s->unr_prev  = LRU_UNR_NONE;
    s->unr_next  = LRU_UNR_NONE;
    s->in_unr    = 0u;
    s->key_lo    = has_key ? klo : 0ull;
    s->key_hi    = has_key ? khi : 0ull;
    s->lru_frame = frame_n;
    s->lru_tick  = ++lru->clock;
    lru->live++;
    if (has_key && (klo != 0ull || khi != 0ull)) {
        lru_hash_insert(lru, idx, klo, khi);
    }
    if (out_slot) *out_slot = lru->base_slot + idx;
    if (out_gen)  *out_gen  = gen;
    if (out_tick) *out_tick = s->lru_tick;
    return 1;
}

uint64_t p_vk_slot_lru_touch(p_vk_slot_lru_t *lru, uint32_t slot, uint32_t owner_id, uint64_t frame_n) {
    vk_phys_slot_meta_t *s = lru_at(lru, slot);
    if (!s) return 0ull;
    uint64_t tick = ++lru->clock;
    if (owner_id != 0u) s->owner = owner_id;
    s->lru_frame = frame_n;
    s->lru_tick  = tick;
    return tick;
}

void p_vk_slot_lru_release(p_vk_slot_lru_t *lru, uint32_t slot, uint32_t owner_id) {
    vk_phys_slot_meta_t *s = lru_at(lru, slot);
    if (!s) return;
    if (owner_id != 0u && s->owner == owner_id) s->owner = 0u;
    if (s->refs > 0u) {
        s->refs--;
        if (s->refs == 0u) {
            if (lru->live > 0u) lru->live--;
            lru_unr_push_tail(lru, slot - lru->base_slot);
        }
    }
}

void p_vk_slot_lru_invalidate_key(p_vk_slot_lru_t *lru, uint32_t slot) {
    vk_phys_slot_meta_t *s = lru_at(lru, slot);
    if (!s) return;
    if (s->key_lo != 0ull || s->key_hi != 0ull) {
        lru_hash_remove(lru, slot - lru->base_slot, s->key_lo, s->key_hi);
    }
    s->key_lo = 0ull;
    s->key_hi = 0ull;
}
