/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_image.c
 * Layer-0/1a opaque physical texture slot allocator, Tier-1/Tier-2 free scanner,
 * deferred frame-paced slot retirement, and Tier-2 LRU eviction engine.
 *
 * Pure C23, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO mutable globals.
 */
#include "p_vk_kit_image.h"

#include "bs_forge_runtime_contract.h"
#include "bs_bellows_mem_ops.h"
#include "p_vk_internal.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_sync_contract.h"

#include <stddef.h>

#define VK_PHYS_T1_END     P_VK_SLOT_TEX_T1_MAX
#define VK_PHYS_T2_START   P_VK_SLOT_TEX_T2_BASE
#define VK_PHYS_T2_END     P_VK_SLOT_TEX_T2_MAX
#define VK_PHYS_SLOT_CAP      65536u
#define VK_FB_STAGE_CACHE_CAP 16u

struct p_vk_kit_image {
    p_vk_kit_image_deps_t d;
    uint8_t                *state;     /* 0=free, 1=live, 2=retired_pending */
    uint32_t               *gen;
    uint32_t               *owner;
    uint64_t               *retire_f;
    bs_tex_id              *tex_ids;   /* Option A bs_tex_id table covering T1, internal & T2 slots */
    bs_tex_id              *blit_2da_views; /* Lazy zero-copy Cube/CubeArray -> 2DArray blit views */
    uint32_t               *id_gens;
    uint32_t                t2_hi;
    uint32_t                retired_cnt;
    uint32_t                t1_cursor;
    uint32_t                t2_cursor;
    uint32_t                t1_free_cnt;
    uint32_t                t2_free_cnt;
    uint32_t                t1_retired_cnt;
    uint32_t                t2_retired_cnt;
    uint64_t                t1_min_retire_f;
    uint64_t                t2_min_retire_f;
    uint32_t                t2_evictions;
    uint32_t                t2_alloc_fails;
    uint32_t                res_tmp_gen;
    uint32_t                res_tmp_w;
    uint32_t                res_tmp_h;
    uint32_t                res_tmp_fmt;
    struct {
        uint32_t slot, gen, w, h, layers, fmt, samples;
    } stage3d[8];
    struct {
        uint32_t slot, gen, w, h, mips, layers, fmt, samples, tex_type;
        uint64_t last_use;
    } fb_stage[VK_FB_STAGE_CACHE_CAP];
    uint64_t fb_stage_seq;
};

int p_vk_kit_image_valid(uint32_t ps) {
    return (ps >= 1u && ps <= VK_PHYS_T1_END) ||
           (ps >= VK_PHYS_T2_START && ps <= VK_PHYS_T2_END);
}

p_vk_kit_image_t *p_vk_kit_image_create(const p_vk_kit_image_deps_t *deps) {
    p_vk_kit_image_t *p = (p_vk_kit_image_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*p));
    if (!p) return NULL;
    if (deps) p->d = *deps;
    p->t1_cursor       = 1u;
    p->t2_cursor       = VK_PHYS_T2_START;
    p->t1_free_cnt     = VK_PHYS_T1_END;
    p->t2_free_cnt     = VK_PHYS_T2_END - VK_PHYS_T2_START + 1u;
    p->t1_min_retire_f = UINT64_MAX;
    p->t2_min_retire_f = UINT64_MAX;
    p->state     = (uint8_t *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(uint8_t));
    p->gen       = (uint32_t *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(uint32_t));
    p->owner     = (uint32_t *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(uint32_t));
    p->retire_f  = (uint64_t *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(uint64_t));
    p->tex_ids   = (bs_tex_id *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(bs_tex_id));
    p->id_gens   = (uint32_t *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(uint32_t));
    if (!p->state || !p->gen || !p->owner || !p->retire_f || !p->tex_ids || !p->id_gens) {
        p_vk_kit_image_destroy(p);
        return NULL;
    }
    return p;
}

void p_vk_kit_image_destroy(p_vk_kit_image_t *p) {
    if (!p) return;
    if (p->tex_ids && p->d.res_svc && p->d.res_svc->vt && p->d.res_svc->vt->destroy_tex) {
        const bs_forge_resource_service_v1_t *rs = p->d.res_svc;
        for (uint32_t ps = 1u; ps < VK_PHYS_SLOT_CAP; ps++) {
            bs_tex_id tid = p->tex_ids[ps];
            if (BS_TEX_ID_IS_VALID(tid)) {
                rs->vt->destroy_tex(rs->res, tid, 0ull);
                p->tex_ids[ps] = (bs_tex_id){ 0ull };
                if (p->id_gens) p->id_gens[ps] = 0u;
            }
        }
    }
    if (p->blit_2da_views && p->d.res_svc && p->d.res_svc->vt && p->d.res_svc->vt->destroy_tex) {
        const bs_forge_resource_service_v1_t *rs = p->d.res_svc;
        for (uint32_t ps = 1u; ps < VK_PHYS_SLOT_CAP; ps++) {
            bs_tex_id vid = p->blit_2da_views[ps];
            if (BS_TEX_ID_IS_VALID(vid)) {
                rs->vt->destroy_tex(rs->res, vid, 0ull);
                p->blit_2da_views[ps] = (bs_tex_id){ 0ull };
            }
        }
    }
    bs_mem_host_free(NULL, p->state);
    bs_mem_host_free(NULL, p->gen);
    bs_mem_host_free(NULL, p->owner);
    bs_mem_host_free(NULL, p->retire_f);
    bs_mem_host_free(NULL, p->tex_ids);
    bs_mem_host_free(NULL, p->blit_2da_views);
    bs_mem_host_free(NULL, p->id_gens);
    bs_mem_host_free(NULL, p);
}

static void pp_set_state(p_vk_kit_image_t *p, uint32_t ps, uint8_t ns) {
    uint8_t os = p->state[ps];
    if (os == ns) return;
    int is_t1 = (ps >= 1u && ps <= VK_PHYS_T1_END);
    int is_t2 = (ps >= VK_PHYS_T2_START && ps <= VK_PHYS_T2_END);
    if (os == 0u) {
        if (is_t1 && p->t1_free_cnt > 0u) p->t1_free_cnt--;
        else if (is_t2 && p->t2_free_cnt > 0u) p->t2_free_cnt--;
    } else if (os == 2u) {
        if (p->retired_cnt > 0u) p->retired_cnt--;
        if (is_t1 && p->t1_retired_cnt > 0u) p->t1_retired_cnt--;
        else if (is_t2 && p->t2_retired_cnt > 0u) p->t2_retired_cnt--;
    }
    if (ns == 0u) {
        if (is_t1) p->t1_free_cnt++;
        else if (is_t2) p->t2_free_cnt++;
    } else if (ns == 2u) {
        p->retired_cnt++;
        if (is_t1) p->t1_retired_cnt++;
        else if (is_t2) p->t2_retired_cnt++;
    }
    p->state[ps] = ns;
}

static uint64_t pp_gpu_done_for(const p_vk_kit_image_t *p, uint64_t min_rf, uint64_t host_frame_n) {
    if (p && p->d.sync_svc && p->d.sync_svc->vt) {
        const bs_forge_sync_contract_v1_t *sv = p->d.sync_svc->vt;
        uint64_t done = sv->done_serial ? sv->done_serial(p->d.sync_svc->sync) : 0ull;
        if (done >= min_rf) return done;
        if (sv->submitted_serial && min_rf > sv->submitted_serial(p->d.sync_svc->sync)) return done;
        if (sv->poll_done) return sv->poll_done(p->d.sync_svc->sync);
        return done;
    }
    return (host_frame_n > 3ull) ? (host_frame_n - 3ull) : 0ull;
}

static uint64_t pp_wait_gpu_done(const p_vk_kit_image_t *p, uint64_t target_fn) {
    if (!p || target_fn == 0ull || !p->d.sync_svc) return 0ull;
    return bs_forge_sync_wait_frame_done(p->d.sync_svc->sync, p->d.sync_svc->vt, target_fn, 2000u);
}

static void pp_reap_range(p_vk_kit_image_t *p, uint32_t lo, uint32_t hi,
                          uint64_t done_frame, uint32_t *tier_ret_cnt, uint64_t *tier_min_rf) {
    if (*tier_ret_cnt == 0u || done_frame < *tier_min_rf) return;
    uint64_t next_min = UINT64_MAX;
    for (uint32_t ps = lo; ps <= hi; ps++) {
        if (p->state[ps] != 2u) continue;
        if (p->retire_f[ps] <= done_frame) {
            p->owner[ps] = 0u;
            pp_set_state(p, ps, 0u);
            if (*tier_ret_cnt == 0u) break;
        } else if (p->retire_f[ps] < next_min) {
            next_min = p->retire_f[ps];
        }
    }
    *tier_min_rf = (*tier_ret_cnt == 0u) ? UINT64_MAX : next_min;
}

void p_vk_kit_image_retire_up_to(p_vk_kit_image_t *p, uint64_t done_frame) {
    if (!p || !p->state || p->retired_cnt == 0u) return;
    pp_reap_range(p, 1u, VK_PHYS_T1_END, done_frame, &p->t1_retired_cnt, &p->t1_min_retire_f);
    if (p->t2_retired_cnt > 0u && p->t2_hi >= VK_PHYS_T2_START) {
        uint32_t hi = (p->t2_hi > VK_PHYS_T2_END) ? VK_PHYS_T2_END : p->t2_hi;
        pp_reap_range(p, VK_PHYS_T2_START, hi, done_frame, &p->t2_retired_cnt, &p->t2_min_retire_f);
    }
}

static uint32_t pp_scan_range(const p_vk_kit_image_t *p, uint32_t lo, uint32_t hi,
                              uint32_t *cursor, uint8_t want_state) {
    uint32_t span  = hi - lo + 1u;
    uint32_t start = *cursor;
    if (start < lo || start > hi) start = lo;
    for (uint32_t i = 0u; i < span; i++) {
        uint32_t cand = lo + ((start - lo + i) % span);
        if (p->state[cand] == want_state) {
            *cursor = lo + ((cand - lo + 1u) % span);
            return cand;
        }
    }
    return 0u;
}

static uint32_t pp_scan_free_t1(p_vk_kit_image_t *p) {
    return (p->t1_free_cnt > 0u) ? pp_scan_range(p, 1u, VK_PHYS_T1_END, &p->t1_cursor, 0u) : 0u;
}

static uint32_t pp_scan_free_t2(p_vk_kit_image_t *p) {
    return (p->t2_free_cnt > 0u) ? pp_scan_range(p, VK_PHYS_T2_START, VK_PHYS_T2_END, &p->t2_cursor, 0u) : 0u;
}

static uint32_t pp_reclaim_retired_slot(p_vk_kit_image_t *p) {
    if (p->t2_retired_cnt > 0u) {
        return pp_scan_range(p, VK_PHYS_T2_START, VK_PHYS_T2_END, &p->t2_cursor, 2u);
    }
    if (p->t1_retired_cnt > 0u) {
        return pp_scan_range(p, 1u, VK_PHYS_T1_END, &p->t1_cursor, 2u);
    }
    return 0u;
}

static uint32_t pp_evict_t2(p_vk_kit_image_t *p, uint32_t skip_vtex, uint64_t host_frame_n) {
    if (!p || !p->state || !p->d.evict_probe_fn || p->t2_hi < VK_PHYS_T2_START) return 0u;
    uint32_t hi = (p->t2_hi > VK_PHYS_T2_END) ? VK_PHYS_T2_END : p->t2_hi;
    uint32_t best_ub_cold = 0u, best_ub_any = 0u, best_b_cold = 0u, best_b_any = 0u;
    uint64_t t_ub_cold = UINT64_MAX, t_ub_any = UINT64_MAX, t_b_cold = UINT64_MAX, t_b_any = UINT64_MAX;
    for (uint32_t ps = VK_PHYS_T2_START; ps <= hi; ps++) {
        if (p->state[ps] != 1u) continue;
        uint32_t vid = p->owner[ps];
        if (vid == 0u || vid == skip_vtex) continue;
        int is_cold = 0, is_bound = 0;
        uint64_t lru_tick = 0ull;
        if (!p->d.evict_probe_fn(p->d.cb_ctx, vid, host_frame_n, &is_cold, &is_bound, &lru_tick)) continue;
        if (!is_bound) {
            if (is_cold && lru_tick < t_ub_cold) { t_ub_cold = lru_tick; best_ub_cold = ps; }
            if (lru_tick < t_ub_any)             { t_ub_any  = lru_tick; best_ub_any  = ps; }
        } else {
            if (is_cold && lru_tick < t_b_cold)  { t_b_cold  = lru_tick; best_b_cold  = ps; }
            if (lru_tick < t_b_any)              { t_b_any   = lru_tick; best_b_any   = ps; }
        }
    }
    uint32_t victim_ps = best_ub_cold ? best_ub_cold
                       : best_ub_any  ? best_ub_any
                       : best_b_cold  ? best_b_cold : best_b_any;
    if (victim_ps == 0u) return 0u;
    if (host_frame_n > 0ull) {
        uint64_t sub = (p->d.sync_svc && p->d.sync_svc->vt && p->d.sync_svc->vt->submitted_serial)
                           ? p->d.sync_svc->vt->submitted_serial(p->d.sync_svc->sync) : host_frame_n;
        if (host_frame_n <= sub) (void)pp_wait_gpu_done(p, host_frame_n);
    }
    uint32_t vid = p->owner[victim_ps];
    uint64_t ev_rf = p->d.evict_commit_fn ? p->d.evict_commit_fn(p->d.cb_ctx, vid, victim_ps) : 0ull;
    p_vk_kit_image_destroy_id(p, victim_ps, 0u, ev_rf);
    p->owner[victim_ps] = 0u;
    pp_set_state(p, victim_ps, 0u);
    p->t2_evictions++;
    return victim_ps;
}

static uint32_t pp_wait_and_reclaim(p_vk_kit_image_t *p, int tier1) {
    if (p->retired_cnt == 0u) return 0u;
    uint64_t min_rf = (p->t1_min_retire_f < p->t2_min_retire_f) ? p->t1_min_retire_f : p->t2_min_retire_f;
    if (min_rf == UINT64_MAX) return 0u;
    if (p->d.sync_svc && p->d.sync_svc->vt && p->d.sync_svc->vt->submitted_serial) {
        if (min_rf > p->d.sync_svc->vt->submitted_serial(p->d.sync_svc->sync)) return 0u;
    }
    uint64_t done = pp_wait_gpu_done(p, min_rf);
    p_vk_kit_image_retire_up_to(p, done);
    uint32_t ps = tier1 ? pp_scan_free_t1(p) : 0u;
    return ps ? ps : pp_scan_free_t2(p);
}

static uint32_t pp_try_reap_t1(p_vk_kit_image_t *p, uint64_t host_frame_n) {
    if (p->t1_retired_cnt == 0u) return 0u;
    uint64_t done = pp_gpu_done_for(p, p->t1_min_retire_f, host_frame_n);
    pp_reap_range(p, 1u, VK_PHYS_T1_END, done, &p->t1_retired_cnt, &p->t1_min_retire_f);
    return pp_scan_free_t1(p);
}

static uint32_t pp_try_reap_t2(p_vk_kit_image_t *p, uint64_t host_frame_n) {
    if (p->t2_retired_cnt == 0u || p->t2_hi < VK_PHYS_T2_START) return 0u;
    uint64_t done = pp_gpu_done_for(p, p->t2_min_retire_f, host_frame_n);
    uint32_t hi   = (p->t2_hi > VK_PHYS_T2_END) ? VK_PHYS_T2_END : p->t2_hi;
    pp_reap_range(p, VK_PHYS_T2_START, hi, done, &p->t2_retired_cnt, &p->t2_min_retire_f);
    return pp_scan_free_t2(p);
}

static uint32_t pp_find_slot(p_vk_kit_image_t *p, int tier1, uint32_t owner_vtex, uint64_t host_frame_n) {
    uint32_t ps = tier1 ? pp_scan_free_t1(p) : pp_scan_free_t2(p);
    if (ps == 0u) ps = tier1 ? pp_try_reap_t1(p, host_frame_n) : pp_try_reap_t2(p, host_frame_n);
    if (ps == 0u && tier1) {
        ps = pp_scan_free_t2(p);
        if (ps == 0u) ps = pp_try_reap_t2(p, host_frame_n);
    }
    if (ps == 0u) ps = pp_wait_and_reclaim(p, tier1);
    if (ps == 0u && p->retired_cnt > 0u) ps = pp_reclaim_retired_slot(p);
    if (ps == 0u) ps = pp_evict_t2(p, owner_vtex, host_frame_n);
    return ps;
}

uint32_t p_vk_kit_image_alloc(p_vk_kit_image_t *p, int tier1, uint32_t owner_vtex,
                                uint64_t host_frame_n, uint32_t *out_gen) {
    if (!p || !p->state) {
        if (out_gen) *out_gen = 0u;
        return 0u;
    }
    uint32_t ps = pp_find_slot(p, tier1, owner_vtex, host_frame_n);
    if (ps == 0u) {
        if (!tier1) p->t2_alloc_fails++;
        if (out_gen) *out_gen = 0u;
        return 0u;
    }
    uint32_t gen = ++p->gen[ps];
    if (gen == 0u) gen = ++p->gen[ps];
    pp_set_state(p, ps, 1u);
    p->owner[ps] = owner_vtex;
    if (ps >= VK_PHYS_T2_START && ps > p->t2_hi) p->t2_hi = ps;
    if (out_gen) *out_gen = gen;
    return ps;
}

uint32_t p_vk_kit_image_next_gen(p_vk_kit_image_t *p, uint32_t ps) {
    if (!p || !p->gen || ps == 0u || ps >= VK_PHYS_SLOT_CAP) return 1u;
    uint32_t g = ++p->gen[ps];
    if (g == 0u) g = ++p->gen[ps];
    return g;
}

void p_vk_kit_image_retire(p_vk_kit_image_t *p, uint32_t owner_vtex,
                             uint32_t ps, uint64_t retire_frame) {
    if (!p || !p->state || !p_vk_kit_image_valid(ps)) return;
    if (owner_vtex == 0u || (p->owner && p->owner[ps] == owner_vtex)) {
        p->owner[ps]    = 0u;
        p->retire_f[ps] = retire_frame;
        pp_set_state(p, ps, 2u);
        if (ps <= VK_PHYS_T1_END) {
            if (retire_frame < p->t1_min_retire_f) p->t1_min_retire_f = retire_frame;
        } else if (ps >= VK_PHYS_T2_START && ps <= VK_PHYS_T2_END) {
            if (retire_frame < p->t2_min_retire_f) p->t2_min_retire_f = retire_frame;
        }
    }
}

void p_vk_kit_image_release_unused(p_vk_kit_image_t *p, uint32_t ps) {
    if (!p || !p->state || !p_vk_kit_image_valid(ps)) return;
    pp_set_state(p, ps, 0u);
    p->owner[ps] = 0u;
}

uint32_t p_vk_kit_image_owner(const p_vk_kit_image_t *p, uint32_t ps) {
    if (!p || !p->owner || ps == 0u || ps >= VK_PHYS_SLOT_CAP) return 0u;
    return p->owner[ps];
}

static void pp_clear_blit_view(p_vk_kit_image_t *p, uint32_t ps, uint64_t retire_serial) {
    if (!p || !p->blit_2da_views || ps == 0u || ps >= VK_PHYS_SLOT_CAP) return;
    bs_tex_id vid = { __atomic_exchange_n(&p->blit_2da_views[ps].raw, 0ull, __ATOMIC_ACQ_REL) };
    if (BS_TEX_ID_IS_VALID(vid) && p->d.res_svc && p->d.res_svc->vt && p->d.res_svc->vt->destroy_tex) {
        p->d.res_svc->vt->destroy_tex(p->d.res_svc->res, vid, retire_serial);
    }
}

void p_vk_kit_image_set_id(p_vk_kit_image_t *p, uint32_t ps, uint32_t gen,
                             bs_tex_id tid, uint64_t retire_serial) {
    if (!p || !p->tex_ids || !p->id_gens || ps == 0u || ps >= VK_PHYS_SLOT_CAP) return;
    bs_tex_id old = { __atomic_load_n(&p->tex_ids[ps].raw, __ATOMIC_ACQUIRE) };
    if (old.raw != tid.raw) pp_clear_blit_view(p, ps, retire_serial);
    if (BS_TEX_ID_IS_VALID(old) && old.raw != tid.raw &&
        p->d.res_svc && p->d.res_svc->vt && p->d.res_svc->vt->destroy_tex) {
        p->d.res_svc->vt->destroy_tex(p->d.res_svc->res, old, retire_serial);
    }
    uint32_t g = BS_TEX_ID_IS_VALID(tid) ? (gen ? gen : 1u) : 0u;
    __atomic_store_n(&p->id_gens[ps], g, __ATOMIC_RELEASE);
    __atomic_store_n(&p->tex_ids[ps].raw, tid.raw, __ATOMIC_RELEASE);
}

void p_vk_kit_image_destroy_id(p_vk_kit_image_t *p, uint32_t ps, uint32_t gen,
                                 uint64_t retire_serial) {
    if (!p || !p->tex_ids || !p->id_gens || ps == 0u || ps >= VK_PHYS_SLOT_CAP) return;
    bs_tex_id old = { __atomic_load_n(&p->tex_ids[ps].raw, __ATOMIC_ACQUIRE) };
    if (!BS_TEX_ID_IS_VALID(old)) return;
    uint32_t cur_g = __atomic_load_n(&p->id_gens[ps], __ATOMIC_ACQUIRE);
    if (gen != 0u && cur_g != gen) return;
    pp_clear_blit_view(p, ps, retire_serial);
    __atomic_store_n(&p->tex_ids[ps].raw, 0ull, __ATOMIC_RELEASE);
    __atomic_store_n(&p->id_gens[ps], 0u, __ATOMIC_RELEASE);
    if (p->d.res_svc && p->d.res_svc->vt && p->d.res_svc->vt->destroy_tex) {
        p->d.res_svc->vt->destroy_tex(p->d.res_svc->res, old, retire_serial);
    }
}

bs_tex_id p_vk_kit_image_resolve_id(const p_vk_kit_image_t *p, uint32_t ps, uint32_t gen) {
    if (!p || !p->tex_ids || !p->id_gens || ps == 0u || ps >= VK_PHYS_SLOT_CAP) {
        return (bs_tex_id){ 0ull };
    }
    bs_tex_id tid = { __atomic_load_n(&p->tex_ids[ps].raw, __ATOMIC_ACQUIRE) };
    if (!BS_TEX_ID_IS_VALID(tid)) return (bs_tex_id){ 0ull };
    uint32_t cur_g = __atomic_load_n(&p->id_gens[ps], __ATOMIC_ACQUIRE);
    if (gen != 0u && cur_g != gen) return (bs_tex_id){ 0ull };
    return tid;
}

uint8_t p_vk_kit_image_tex_kind(const p_vk_kit_image_t *p, uint32_t ps, uint32_t gen) {
    if (!p || !p->d.res_svc || !p->d.res_svc->vt || !p->d.res_svc->vt->get_tex_meta) {
        return BS_CORE_TK_NONE;
    }
    bs_tex_id tid = p_vk_kit_image_resolve_id(p, ps, gen);
    if (!BS_TEX_ID_IS_VALID(tid)) return BS_CORE_TK_NONE;
    bs_core_res_meta_t meta;
    bs_mem_zero(NULL, &meta, sizeof(meta));
    return p->d.res_svc->vt->get_tex_meta(p->d.res_svc->res, tid, &meta) ? meta.tex_kind : BS_CORE_TK_NONE;
}

bs_tex_id p_vk_kit_image_get_blit_2da_view(p_vk_kit_image_t *p, uint32_t ps, uint32_t gen,
                                           uint32_t mtl_fmt, uint32_t mips, uint32_t layers) {
    if (!p || ps == 0u || ps >= VK_PHYS_SLOT_CAP ||
        !p->d.res_svc || !p->d.res_svc->vt || !p->d.res_svc->vt->create_tex_view) {
        return (bs_tex_id){ 0ull };
    }
    bs_tex_id tid = p_vk_kit_image_resolve_id(p, ps, gen);
    if (!BS_TEX_ID_IS_VALID(tid)) return (bs_tex_id){ 0ull };
    if (p->blit_2da_views) {
        bs_tex_id cached = { __atomic_load_n(&p->blit_2da_views[ps].raw, __ATOMIC_ACQUIRE) };
        if (BS_TEX_ID_IS_VALID(cached)) return cached;
    } else {
        p->blit_2da_views = (bs_tex_id *)bs_mem_host_calloc(NULL, VK_PHYS_SLOT_CAP, sizeof(bs_tex_id));
        if (!p->blit_2da_views) return (bs_tex_id){ 0ull };
    }
    bs_core_tex_view_desc_t vd = {
        .pixel_format = mtl_fmt,
        .tex_type     = 2u,
        .base_mip     = 0u,
        .mip_count    = mips ? mips : 1u,
        .base_layer   = 0u,
        .layer_count  = layers ? layers : 6u,
        .swizzle      = 0u,
        .min_lod      = 0.0f,
    };
    bs_tex_id vid = p->d.res_svc->vt->create_tex_view(p->d.res_svc->res, tid, &vd);
    if (BS_TEX_ID_IS_VALID(vid)) {
        __atomic_store_n(&p->blit_2da_views[ps].raw, vid.raw, __ATOMIC_RELEASE);
    }
    return vid;
}

int p_vk_kit_image_ensure_resolve_tmp(p_vk_kit_image_t *p, uint32_t slot,
                                      uint32_t w, uint32_t h, uint32_t mtl_fmt,
                                      uint64_t retire_serial, uint32_t *out_gen) {
    if (!p || !p->d.res_svc || !p->d.res_svc->vt || !p->d.res_svc->vt->create_tex ||
        slot == 0u || slot >= VK_PHYS_SLOT_CAP || w == 0u || h == 0u || mtl_fmt == 0u) {
        return 0;
    }
    if (p->res_tmp_gen == 0u || p->res_tmp_w != w || p->res_tmp_h != h || p->res_tmp_fmt != mtl_fmt) {
        uint32_t new_gen = p->res_tmp_gen + 1u;
        if (new_gen == 0u) new_gen = 1u;
        bs_core_texture_desc_t td = { slot, new_gen, w, h, mtl_fmt, 1u, 1u, 1u | 2u };
        bs_tex_id tid = p->d.res_svc->vt->create_tex(p->d.res_svc->res, &td);
        if (!BS_TEX_ID_IS_VALID(tid)) return 0;
        p_vk_kit_image_set_id(p, slot, new_gen, tid, retire_serial);
        p->res_tmp_gen = new_gen;
        p->res_tmp_w   = w;
        p->res_tmp_h   = h;
        p->res_tmp_fmt = mtl_fmt;
    }
    if (out_gen) *out_gen = p->res_tmp_gen;
    return 1;
}

int p_vk_kit_image_ensure_3d_stage(p_vk_kit_image_t *p, uint32_t idx,
                                   uint32_t w, uint32_t h, uint32_t layers,
                                   uint32_t mtl_fmt, uint32_t samples,
                                   uint64_t retire_serial,
                                   uint32_t *out_slot, uint32_t *out_gen) {
    if (!p || idx >= 8u || !p->d.res_svc || !p->d.res_svc->vt || !p->d.res_svc->vt->create_tex ||
        w == 0u || h == 0u || layers < 2u || layers > 2048u || mtl_fmt == 0u) {
        return 0;
    }
    uint32_t sc = samples ? samples : 1u;
    if (p->stage3d[idx].slot == 0u) {
        uint32_t g = 0u;
        uint32_t sl = p_vk_kit_image_alloc(p, 1, 0u, retire_serial, &g);
        if (sl == 0u) return 0;
        p->stage3d[idx].slot = sl;
    }
    if (p->stage3d[idx].gen == 0u || p->stage3d[idx].w != w || p->stage3d[idx].h != h ||
        p->stage3d[idx].layers != layers || p->stage3d[idx].fmt != mtl_fmt ||
        p->stage3d[idx].samples != sc) {
        uint32_t sl = p->stage3d[idx].slot;
        uint32_t ng = p_vk_kit_image_next_gen(p, sl);
        uint32_t uf = (1u | 2u) | (1u << 8) | ((layers & 0xFFFFu) << 16);
        bs_core_texture_desc_t td = { sl, ng, w, h, mtl_fmt, 1u, sc, uf };
        bs_tex_id tid = p->d.res_svc->vt->create_tex(p->d.res_svc->res, &td);
        if (!BS_TEX_ID_IS_VALID(tid)) return 0;
        p_vk_kit_image_set_id(p, sl, ng, tid, retire_serial);
        p->stage3d[idx].gen     = ng;
        p->stage3d[idx].w       = w;
        p->stage3d[idx].h       = h;
        p->stage3d[idx].layers  = layers;
        p->stage3d[idx].fmt     = mtl_fmt;
        p->stage3d[idx].samples = sc;
    }
    if (out_slot) *out_slot = p->stage3d[idx].slot;
    if (out_gen)  *out_gen  = p->stage3d[idx].gen;
    return 1;
}

static int pp_slot_in_list(uint32_t slot, const uint32_t *excl, uint32_t excl_cnt) {
    if (slot == 0u || !excl) return 0;
    for (uint32_t i = 0u; i < excl_cnt; i++) {
        if (excl[i] == slot) return 1;
    }
    return 0;
}

int p_vk_kit_image_ensure_fb_stage(p_vk_kit_image_t *p,
                                   const uint32_t *excl_slots, uint32_t excl_cnt,
                                   uint32_t w, uint32_t h,
                                   uint32_t mips, uint32_t layers, uint32_t mtl_fmt,
                                   uint32_t samples, uint32_t tex_type,
                                   uint64_t retire_serial,
                                   uint32_t *out_slot, uint32_t *out_gen) {
    if (!p || !p->d.res_svc || !p->d.res_svc->vt || !p->d.res_svc->vt->create_tex ||
        w == 0u || h == 0u || mtl_fmt == 0u) {
        return 0;
    }
    uint32_t sc = samples ? samples : 1u;
    uint32_t ml = mips ? mips : 1u;
    uint32_t ly = layers ? layers : 1u;
    for (uint32_t i = 0u; i < VK_FB_STAGE_CACHE_CAP; i++) {
        if (p->fb_stage[i].slot == 0u || p->fb_stage[i].gen == 0u) continue;
        if (pp_slot_in_list(p->fb_stage[i].slot, excl_slots, excl_cnt)) continue;
        if (p->fb_stage[i].w == w && p->fb_stage[i].h == h &&
            p->fb_stage[i].mips == ml && p->fb_stage[i].layers == ly &&
            p->fb_stage[i].fmt == mtl_fmt && p->fb_stage[i].samples == sc &&
            p->fb_stage[i].tex_type == tex_type) {
            p->fb_stage[i].last_use = ++p->fb_stage_seq;
            if (out_slot) *out_slot = p->fb_stage[i].slot;
            if (out_gen)  *out_gen  = p->fb_stage[i].gen;
            return 1;
        }
    }
    uint32_t pick = VK_FB_STAGE_CACHE_CAP;
    uint64_t best_use = UINT64_MAX;
    for (uint32_t i = 0u; i < VK_FB_STAGE_CACHE_CAP; i++) {
        if (p->fb_stage[i].slot == 0u) { pick = i; break; }
        if (pp_slot_in_list(p->fb_stage[i].slot, excl_slots, excl_cnt)) continue;
        if (p->fb_stage[i].last_use < best_use) {
            best_use = p->fb_stage[i].last_use;
            pick = i;
        }
    }
    if (pick >= VK_FB_STAGE_CACHE_CAP) return 0;
    uint32_t sl = p->fb_stage[pick].slot;
    if (sl == 0u) {
        uint32_t g = 0u;
        sl = p_vk_kit_image_alloc(p, 1, 0u, retire_serial, &g);
        if (sl == 0u) return 0;
        p->fb_stage[pick].slot = sl;
    }
    uint32_t ng = p_vk_kit_image_next_gen(p, sl);
    uint32_t uf = (1u | 2u) | ((tex_type & 0xFu) << 8) | ((ly & 0xFFFFu) << 16);
    bs_core_texture_desc_t td = { sl, ng, w, h, mtl_fmt, ml, sc, uf };
    bs_tex_id tid = p->d.res_svc->vt->create_tex(p->d.res_svc->res, &td);
    if (!BS_TEX_ID_IS_VALID(tid)) return 0;
    p_vk_kit_image_set_id(p, sl, ng, tid, retire_serial);
    p->fb_stage[pick].gen      = ng;
    p->fb_stage[pick].w        = w;
    p->fb_stage[pick].h        = h;
    p->fb_stage[pick].mips     = ml;
    p->fb_stage[pick].layers   = ly;
    p->fb_stage[pick].fmt      = mtl_fmt;
    p->fb_stage[pick].samples  = sc;
    p->fb_stage[pick].tex_type = tex_type;
    p->fb_stage[pick].last_use = ++p->fb_stage_seq;
    if (out_slot) *out_slot = sl;
    if (out_gen)  *out_gen  = ng;
    return 1;
}

void p_vk_kit_image_get_stats(const p_vk_kit_image_t *p, p_vk_kit_image_stats_t *out) {
    if (!out) return;
    bs_mem_zero(NULL, out, sizeof(*out));
    if (!p) return;
    if (p->t2_hi >= VK_PHYS_T2_START) {
        uint32_t hi = (p->t2_hi > VK_PHYS_T2_END) ? VK_PHYS_T2_END : p->t2_hi;
        out->t2_used = hi - VK_PHYS_T2_START + 1u;
        if (p->state) {
            for (uint32_t ps = VK_PHYS_T2_START; ps <= hi; ps++) {
                if (p->state[ps] == 1u) out->t2_live++;
            }
        }
    }
    out->t2_evictions   = p->t2_evictions;
    out->t2_alloc_fails = p->t2_alloc_fails;
}
