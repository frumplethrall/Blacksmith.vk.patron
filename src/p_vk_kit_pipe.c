/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_pipe.c
 * Layer-1 deep Kit: Vulkan Patron Option A pipeline, shader library, depth-stencil,
 * binary function, VFT/IFT, and ML-PSO handle table over "forge.shader.v1" + "forge.pso.v1".
 *
 * Pure C23 — zero Metal/ObjC/Core internals, zero mutable globals, Bellows locks/futex/mem.
 */
#include "p_vk_kit_pipe.h"
#include "p_vk_internal.h"

#include "bs_forge_services_contract.h"
#include "bs_bellows_futex.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_pso_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_sync_contract.h"

#include <stddef.h>

enum {
    KP_TBL_LIB = 0,
    KP_TBL_PSO,
    KP_TBL_CPSO,
    KP_TBL_DS,
    KP_TBL_BIN,
    KP_TBL_VFT,
    KP_TBL_IFT,
    KP_TBL_ML_PSO,
    KP_TBL_COUNT
};

#define KP_PAGE_SHIFT 8u
#define KP_PAGE_SIZE  (1u << KP_PAGE_SHIFT) /* 256 slots per page */
#define KP_PAGE_MASK  (KP_PAGE_SIZE - 1u)
#define KP_MAX_PAGES  256u                  /* 65,536 max slots per table */
#define KP_MAX_SLOTS  (KP_MAX_PAGES * KP_PAGE_SIZE)

_Static_assert(KP_MAX_SLOTS == 65536u, "kp_table_t paged ceiling must be 65536");

static constexpr uint32_t kKpTblCaps[KP_TBL_COUNT] = {
    [KP_TBL_LIB]    = P_VK_SLOT_LIB_CAP,
    [KP_TBL_PSO]    = P_VK_SLOT_RPSO_CAP,
    [KP_TBL_CPSO]   = P_VK_SLOT_CPSO_CAP,
    [KP_TBL_DS]     = 256u,
    [KP_TBL_BIN]    = BS_CORE_MAX_BINARY_FUNCS,
    [KP_TBL_VFT]    = BS_CORE_MAX_VIS_FUNC_TABLES,
    [KP_TBL_IFT]    = BS_CORE_RT_MAX_ISECT_TABLES,
    [KP_TBL_ML_PSO] = 256u,
};

static constexpr int8_t kCoreKindToTbl[20] = {
    [BS_CORE_SLOT_BUFFER]           = -1,
    [BS_CORE_SLOT_TEXTURE]          = -1,
    [BS_CORE_SLOT_SAMPLER]          = -1,
    [BS_CORE_SLOT_LIBRARY]          = KP_TBL_LIB,
    [BS_CORE_SLOT_PSO]              = KP_TBL_PSO,
    [BS_CORE_SLOT_DEPTH_STENCIL]    = KP_TBL_DS,
    [BS_CORE_SLOT_COMPUTE_PSO]      = KP_TBL_CPSO,
    [BS_CORE_SLOT_HEAP]             = -1,
    [BS_CORE_SLOT_VIEW_POOL]        = -1,
    [BS_CORE_SLOT_BINARY_FUNC]      = KP_TBL_BIN,
    [BS_CORE_SLOT_VIS_FUNC_TABLE]   = KP_TBL_VFT,
    [BS_CORE_SLOT_TILE_PSO]         = -1,
    [BS_CORE_SLOT_RATE_MAP]         = -1,
    [BS_CORE_SLOT_EVENT]            = -1,
    [BS_CORE_SLOT_ACCEL_STRUCT]     = -1,
    [BS_CORE_SLOT_ISECT_FUNC_TABLE] = KP_TBL_IFT,
    [BS_CORE_SLOT_FX_SCALER]        = -1,
    [BS_CORE_SLOT_TENSOR]           = -1,
    [BS_CORE_SLOT_ML_PSO]           = KP_TBL_ML_PSO,
    [BS_CORE_SLOT_IO_FILE]          = -1,
};

typedef struct kp_page {
    uint64_t raw[KP_PAGE_SIZE];
    uint32_t gen[KP_PAGE_SIZE];
    uint32_t failed_gen[KP_PAGE_SIZE];
} kp_page_t;

typedef struct kp_table {
    kp_page_t *pages[KP_MAX_PAGES];
    uint32_t   cap;
} kp_table_t;

struct p_vk_kit_pipe {
    const bs_forge_shader_service_v1_t *shader_svc;
    const bs_forge_pso_service_v1_t    *pso_svc;
    const bs_forge_sync_service_v1_t   *sync_svc;
    bs_lock_t                           lock;
    bs_waitword_t                       pub_seq;
    uint32_t                            stop_requested;
    kp_table_t                          tbl[KP_TBL_COUNT];
};

static uint64_t kp_next_retire_serial(const p_vk_kit_pipe_t *kp) {
    if (kp && kp->sync_svc && kp->sync_svc->vt && kp->sync_svc->vt->submitted_serial) {
        return kp->sync_svc->vt->submitted_serial(kp->sync_svc->sync) + 1ull;
    }
    return 1ull;
}

typedef void (*kp_destroy_raw_fn)(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire);

static void kp_destroy_lib_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->shader_svc && kp->shader_svc->vt && kp->shader_svc->vt->destroy_lib) {
        kp->shader_svc->vt->destroy_lib(kp->shader_svc->shader, (bs_lib_id){ raw }, retire);
    }
}
static void kp_destroy_pso_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_pso) {
        kp->pso_svc->vt->destroy_pso(kp->pso_svc->shader, (bs_pso_id){ raw }, retire);
    }
}
static void kp_destroy_cpso_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_cpso) {
        kp->pso_svc->vt->destroy_cpso(kp->pso_svc->shader, (bs_cpso_id){ raw }, retire);
    }
}
static void kp_destroy_ds_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_ds) {
        kp->pso_svc->vt->destroy_ds(kp->pso_svc->shader, (bs_ds_id){ raw }, retire);
    }
}
static void kp_destroy_bin_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_bin_func) {
        kp->pso_svc->vt->destroy_bin_func(kp->pso_svc->shader, (bs_bin_func_id){ raw }, retire);
    }
}
static void kp_destroy_vft_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_vft) {
        kp->pso_svc->vt->destroy_vft(kp->pso_svc->shader, (bs_vft_id){ raw }, retire);
    }
}
static void kp_destroy_ift_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_ift) {
        kp->pso_svc->vt->destroy_ift(kp->pso_svc->shader, (bs_ift_id){ raw }, retire);
    }
}
static void kp_destroy_ml_pso_raw(const p_vk_kit_pipe_t *kp, uint64_t raw, uint64_t retire) {
    if (kp->pso_svc && kp->pso_svc->vt && kp->pso_svc->vt->destroy_ml_pso) {
        kp->pso_svc->vt->destroy_ml_pso(kp->pso_svc->shader, (bs_ml_pso_id){ raw }, retire);
    }
}

static const kp_destroy_raw_fn kKpDestroyRaw[KP_TBL_COUNT] = {
    [KP_TBL_LIB]    = kp_destroy_lib_raw,
    [KP_TBL_PSO]    = kp_destroy_pso_raw,
    [KP_TBL_CPSO]   = kp_destroy_cpso_raw,
    [KP_TBL_DS]     = kp_destroy_ds_raw,
    [KP_TBL_BIN]    = kp_destroy_bin_raw,
    [KP_TBL_VFT]    = kp_destroy_vft_raw,
    [KP_TBL_IFT]    = kp_destroy_ift_raw,
    [KP_TBL_ML_PSO] = kp_destroy_ml_pso_raw,
};

/* ---------------- Generic Paged Table Helpers ---------------- */

static void kp_tbl_init(kp_table_t *t, uint32_t cap) {
    t->cap = (cap <= KP_MAX_SLOTS) ? cap : KP_MAX_SLOTS;
}

static kp_page_t *kp_tbl_get_page(const kp_table_t *t, uint32_t slot) {
    if (!t || slot == 0u || slot >= t->cap) return NULL;
    uint32_t pi = slot >> KP_PAGE_SHIFT;
    if (pi >= KP_MAX_PAGES) return NULL;
    return __atomic_load_n(&t->pages[pi], __ATOMIC_ACQUIRE);
}

static kp_page_t *kp_tbl_ensure_page(p_vk_kit_pipe_t *kp, kp_table_t *t, uint32_t slot) {
    kp_page_t *pg = kp_tbl_get_page(t, slot);
    if (pg) return pg;
    if (!kp || !t || slot == 0u || slot >= t->cap) return NULL;
    uint32_t pi = slot >> KP_PAGE_SHIFT;
    if (pi >= KP_MAX_PAGES) return NULL;
    kp_page_t *np = (kp_page_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*np));
    if (!np) return NULL;
    bs_lock_lock(&kp->lock);
    pg = t->pages[pi];
    if (!pg) {
        __atomic_store_n(&t->pages[pi], np, __ATOMIC_RELEASE);
        pg = np;
        np = NULL;
    }
    bs_lock_unlock(&kp->lock);
    if (np) bs_mem_host_free(NULL, np);
    return pg;
}

static uint64_t kp_tbl_resolve_raw(const p_vk_kit_pipe_t *kp, uint32_t kind_idx,
                                   uint32_t slot, uint32_t want_gen, uint32_t *out_cur_gen) {
    if (out_cur_gen) *out_cur_gen = 0u;
    if (!kp || kind_idx >= KP_TBL_COUNT) return 0ull;
    const kp_page_t *pg = kp_tbl_get_page(&kp->tbl[kind_idx], slot);
    if (!pg) return 0ull;
    uint32_t lo = slot & KP_PAGE_MASK;
    bs_lock_t *lk = (bs_lock_t *)(uintptr_t)&kp->lock;
    bs_lock_lock(lk);
    uint32_t g   = pg->gen[lo];
    uint64_t raw = (g != 0u && (want_gen == 0u || g == want_gen)) ? pg->raw[lo] : 0ull;
    bs_lock_unlock(lk);
    if (out_cur_gen) *out_cur_gen = g;
    return raw;
}

static void kp_tbl_install(p_vk_kit_pipe_t *kp, uint32_t kind_idx,
                           uint32_t slot, uint32_t gen, uint64_t new_raw, int wake) {
    kp_table_t *t = &kp->tbl[kind_idx];
    kp_page_t *pg = kp_tbl_ensure_page(kp, t, slot);
    if (!pg) {
        if (new_raw != 0ull) kKpDestroyRaw[kind_idx](kp, new_raw, 0ull);
        return;
    }
    uint32_t lo      = slot & KP_PAGE_MASK;
    uint32_t eff_gen = gen ? gen : 1u;
    uint64_t old_raw = 0ull;
    int      stale   = 0;

    bs_lock_lock(&kp->lock);
    if (pg->gen[lo] != 0u && eff_gen < pg->gen[lo]) {
        stale = 1;
    } else {
        old_raw     = pg->raw[lo];
        pg->raw[lo] = new_raw;
        pg->gen[lo] = eff_gen;
    }
    bs_lock_unlock(&kp->lock);

    if (stale) {
        if (new_raw != 0ull) kKpDestroyRaw[kind_idx](kp, new_raw, 0ull);
        return;
    }
    if (old_raw != 0ull && old_raw != new_raw) {
        kKpDestroyRaw[kind_idx](kp, old_raw, kp_next_retire_serial(kp));
    }
    if (wake) bs_waitword_wake_all(&kp->pub_seq);
}

typedef struct kp_wait_ctx {
    p_vk_kit_pipe_t *kp;
    uint32_t         kind_idx;
    uint32_t         slot;
    uint32_t         want_gen;
    uint32_t         alt_slot;
    uint32_t         alt_gen;
} kp_wait_ctx_t;

/* Returns 0=pending, 1=ready(live handle at want_gen), 2=dead(failed/stale/invalid). */
static int kp_slot_wait_state(p_vk_kit_pipe_t *kp, uint32_t kind_idx, uint32_t slot, uint32_t want_gen) {
    if (!kp || kind_idx >= KP_TBL_COUNT || slot == 0u || slot >= kp->tbl[kind_idx].cap || want_gen == 0u) return 2;
    const kp_page_t *pg = kp_tbl_get_page(&kp->tbl[kind_idx], slot);
    if (!pg) return 0;
    uint32_t lo = slot & KP_PAGE_MASK;
    bs_lock_lock(&kp->lock);
    uint32_t g   = pg->gen[lo];
    uint32_t fg  = pg->failed_gen[lo];
    uint64_t raw = pg->raw[lo];
    bs_lock_unlock(&kp->lock);
    if (g == want_gen && raw != 0ull) return 1;
    return (g >= want_gen || fg >= want_gen) ? 2 : 0;
}

static int kp_wait_pred(void *vctx) {
    const kp_wait_ctx_t *w = (const kp_wait_ctx_t *)vctx;
    if (__atomic_load_n(&w->kp->stop_requested, __ATOMIC_ACQUIRE) != 0u) return 1;
    int s0 = kp_slot_wait_state(w->kp, w->kind_idx, w->slot, w->want_gen);
    int s1 = (w->alt_slot != 0u) ? kp_slot_wait_state(w->kp, w->kind_idx, w->alt_slot, w->alt_gen) : 2;
    return (s0 == 1 || s1 == 1 || (s0 == 2 && s1 == 2)) ? 1 : 0;
}

static void kp_tbl_wait_resolve_pair(p_vk_kit_pipe_t *kp, uint32_t kind_idx,
                                     uint32_t slot, uint32_t want_gen,
                                     uint32_t alt_slot, uint32_t alt_gen,
                                     uint64_t *out_raw, uint64_t *out_alt_raw) {
    if (out_raw) *out_raw = 0ull;
    if (out_alt_raw) *out_alt_raw = 0ull;
    if (!kp || kind_idx >= KP_TBL_COUNT) return;
    kp_wait_ctx_t wctx = { kp, kind_idx, slot, want_gen, alt_slot, alt_gen };
    if (!kp_wait_pred(&wctx)) {
        (void)bs_waitword_wait(&kp->pub_seq, kp_wait_pred, &wctx, 2000u);
    }
    if (out_raw && slot > 0u) *out_raw = kp_tbl_resolve_raw(kp, kind_idx, slot, want_gen, NULL);
    if (out_alt_raw && alt_slot > 0u) *out_alt_raw = kp_tbl_resolve_raw(kp, kind_idx, alt_slot, alt_gen, NULL);
}

static uint64_t kp_tbl_wait_resolve_raw(p_vk_kit_pipe_t *kp, uint32_t kind_idx,
                                        uint32_t slot, uint32_t want_gen) {
    uint64_t raw = 0ull;
    kp_tbl_wait_resolve_pair(kp, kind_idx, slot, want_gen, 0u, 0u, &raw, NULL);
    return raw;
}

static void kp_tbl_mark_failed(p_vk_kit_pipe_t *kp, uint32_t kind_idx,
                               uint32_t slot, uint32_t gen) {
    if (!kp || kind_idx >= KP_TBL_COUNT) return;
    kp_page_t *pg = kp_tbl_ensure_page(kp, &kp->tbl[kind_idx], slot);
    if (!pg) return;
    uint32_t lo      = slot & KP_PAGE_MASK;
    uint32_t eff_gen = gen ? gen : 1u;
    uint64_t cur_raw = 0ull;
    bs_lock_lock(&kp->lock);
    if (eff_gen > pg->failed_gen[lo]) pg->failed_gen[lo] = eff_gen;
    if (pg->gen[lo] == eff_gen) cur_raw = pg->raw[lo];
    bs_lock_unlock(&kp->lock);
    if (cur_raw != 0ull && kp->pso_svc && kp->pso_svc->vt) {
        if (kind_idx == KP_TBL_PSO && kp->pso_svc->vt->fail_pso) {
            kp->pso_svc->vt->fail_pso(kp->pso_svc->shader, (bs_pso_id){ cur_raw });
        } else if (kind_idx == KP_TBL_CPSO && kp->pso_svc->vt->fail_cpso) {
            kp->pso_svc->vt->fail_cpso(kp->pso_svc->shader, (bs_cpso_id){ cur_raw });
        }
    }
    bs_waitword_wake_all(&kp->pub_seq);
}

static bs_lib_id kp_resolve_lib(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_lib_id){ kp_tbl_resolve_raw(kp, KP_TBL_LIB, slot, gen, NULL) };
}

static bs_lib_id kp_wait_resolve_lib(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_lib_id){ kp_tbl_wait_resolve_raw(kp, KP_TBL_LIB, slot, gen) };
}

static bs_bin_func_id kp_resolve_bin(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_bin_func_id){ kp_tbl_resolve_raw(kp, KP_TBL_BIN, slot, gen, NULL) };
}

static void kp_resolve_bin_list(const p_vk_kit_pipe_t *kp, const uint32_t *slots,
                                const uint32_t *gens, uint32_t count, bs_bin_func_id *out) {
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t sl = slots ? slots[i] : 0u;
        uint32_t gn = (gens && gens[i] != 0u) ? gens[i] : 1u;
        out[i] = sl ? kp_resolve_bin(kp, sl, gn) : (bs_bin_func_id){ 0ull };
    }
}

/* ---------------- Public Lifecycle & Global Controls ---------------- */

p_vk_kit_pipe_t *p_vk_kit_pipe_create(const bs_forge_shader_service_v1_t *shader_svc,
                                      const bs_forge_pso_service_v1_t    *pso_svc,
                                      const bs_forge_sync_service_v1_t   *sync_svc) {
    if (!shader_svc || !shader_svc->vt || !pso_svc || !pso_svc->vt) return NULL;
    p_vk_kit_pipe_t *kp = (p_vk_kit_pipe_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*kp));
    if (!kp) return NULL;
    kp->shader_svc = shader_svc;
    kp->pso_svc    = pso_svc;
    kp->sync_svc   = sync_svc;
    kp->lock       = (bs_lock_t)BS_LOCK_INIT;
    kp->pub_seq    = (bs_waitword_t)BS_WAITWORD_INIT;
    for (uint32_t i = 0u; i < KP_TBL_COUNT; i++) {
        kp_tbl_init(&kp->tbl[i], kKpTblCaps[i]);
    }
    return kp;
}

void p_vk_kit_pipe_request_stop(p_vk_kit_pipe_t *kp) {
    if (!kp) return;
    __atomic_store_n(&kp->stop_requested, 1u, __ATOMIC_RELEASE);
    bs_waitword_wake_all(&kp->pub_seq);
}

void p_vk_kit_pipe_destroy(p_vk_kit_pipe_t *kp) {
    if (!kp) return;
    p_vk_kit_pipe_request_stop(kp);
    p_vk_kit_pipe_flush_compiles(kp);
    /* Destroy dependent objects (tables/PSOs/bin funcs) before libraries. */
    static constexpr uint32_t kTeardownOrder[KP_TBL_COUNT] = {
        KP_TBL_VFT, KP_TBL_IFT, KP_TBL_ML_PSO, KP_TBL_PSO,
        KP_TBL_CPSO, KP_TBL_DS, KP_TBL_BIN, KP_TBL_LIB,
    };
    for (uint32_t oi = 0u; oi < KP_TBL_COUNT; oi++) {
        uint32_t k = kTeardownOrder[oi];
        kp_table_t *t = &kp->tbl[k];
        for (uint32_t pi = 0u; pi < KP_MAX_PAGES; pi++) {
            kp_page_t *pg = t->pages[pi];
            if (!pg) continue;
            for (uint32_t lo = 0u; lo < KP_PAGE_SIZE; lo++) {
                uint32_t s = (pi << KP_PAGE_SHIFT) | lo;
                if (s == 0u || s >= t->cap) continue;
                if (pg->raw[lo] != 0ull) kKpDestroyRaw[k](kp, pg->raw[lo], 0ull);
            }
            bs_mem_host_free(NULL, pg);
            t->pages[pi] = NULL;
        }
    }
    bs_mem_host_free(NULL, kp);
}

void p_vk_kit_pipe_flush_compiles(const p_vk_kit_pipe_t *kp) {
    if (kp && kp->shader_svc && kp->shader_svc->vt && kp->shader_svc->vt->flush_compiles) {
        kp->shader_svc->vt->flush_compiles(kp->shader_svc->shader);
    }
}

void p_vk_kit_pipe_get_build_stats(const p_vk_kit_pipe_t *kp, bs_core_shader_build_stats_t *out) {
    if (!out) return;
    (void)bs_mem_zero(NULL, out, sizeof(*out));
    if (kp && kp->shader_svc && kp->shader_svc->vt && kp->shader_svc->vt->get_build_stats) {
        kp->shader_svc->vt->get_build_stats(kp->shader_svc->shader, out);
    }
}

/* ---------------- Async Library & PSO Submissions ---------------- */

int p_vk_kit_pipe_submit_lib(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen,
                             uint32_t is_air_flags, uint32_t msl_ver,
                             const void *code_bytes, uint32_t code_len) {
    (void)msl_ver;
    if (!kp || !kp->shader_svc || !kp->shader_svc->vt || !kp->shader_svc->vt->submit_lib ||
        !code_bytes || code_len < 4u || slot == 0u || slot >= kKpTblCaps[KP_TBL_LIB] ||
        (is_air_flags & BS_CORE_LIB_FLAG_AIR_BINARY) == 0u) {
        return BS_FORGE_ERR_INVALID;
    }
    const uint8_t *b = (const uint8_t *)code_bytes;
    if (b[0] != 'M' || b[1] != 'T' || b[2] != 'L' || b[3] != 'B') {
        return BS_FORGE_ERR_INVALID;
    }
    bs_lib_id lid = kp->shader_svc->vt->submit_lib(kp->shader_svc->shader,
                                                   is_air_flags, 0u, code_bytes, code_len);
    if (!BS_LIB_ID_IS_VALID(lid)) {
        kp_tbl_mark_failed(kp, KP_TBL_LIB, slot, gen);
        return BS_FORGE_ERR_NOMEM;
    }
    kp_tbl_install(kp, KP_TBL_LIB, slot, gen, lid.raw, 1);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_submit_pso(p_vk_kit_pipe_t *kp, const bs_core_pso_desc_t *desc,
                             const bs_core_spec_const_t *vs_specs, uint32_t vs_cnt,
                             const bs_core_spec_const_t *fs_specs, uint32_t fs_cnt) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->submit_pso ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_PSO]) {
        return BS_FORGE_ERR_INVALID;
    }
    bs_lib_id vlib = kp_wait_resolve_lib(kp, desc->lib_slot, desc->lib_gen);
    if (!BS_LIB_ID_IS_VALID(vlib)) {
        kp_tbl_mark_failed(kp, KP_TBL_PSO, desc->slot, desc->gen);
        return BS_FORGE_ERR_NOENT;
    }
    int has_fs = (desc->fs_entry[0] != '\0') ? 1 : 0;
    bs_lib_id flib = { 0ull };
    if (has_fs) {
        flib = (desc->fs_lib_slot != 0u)
                   ? kp_wait_resolve_lib(kp, desc->fs_lib_slot, desc->fs_lib_gen)
                   : vlib;
        if (!BS_LIB_ID_IS_VALID(flib)) {
            kp_tbl_mark_failed(kp, KP_TBL_PSO, desc->slot, desc->gen);
            return BS_FORGE_ERR_NOENT;
        }
    }
    bs_pso_id pid = kp->pso_svc->vt->submit_pso(kp->pso_svc->shader, desc, vlib, flib,
                                                vs_specs, vs_cnt, fs_specs, fs_cnt);
    if (!BS_PSO_ID_IS_VALID(pid)) {
        kp_tbl_mark_failed(kp, KP_TBL_PSO, desc->slot, desc->gen);
        return BS_FORGE_ERR_NOMEM;
    }
    kp_tbl_install(kp, KP_TBL_PSO, desc->slot, desc->gen, pid.raw, 1);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_submit_mesh_pso(p_vk_kit_pipe_t *kp, const bs_core_mesh_pso_desc_t *desc,
                                  const bs_core_spec_const_t *obj_specs, uint32_t obj_cnt,
                                  const bs_core_spec_const_t *mesh_specs, uint32_t mesh_cnt,
                                  const bs_core_spec_const_t *fs_specs, uint32_t fs_cnt) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->submit_mesh_pso ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_PSO]) {
        return BS_FORGE_ERR_INVALID;
    }
    bs_lib_id mlib = kp_wait_resolve_lib(kp, desc->mesh_lib_slot, desc->mesh_lib_gen);
    int has_obj = (desc->obj_entry[0] != '\0') ? 1 : 0;
    int has_fs  = (desc->fs_entry[0]  != '\0') ? 1 : 0;
    bs_lib_id olib = has_obj ? kp_wait_resolve_lib(kp, desc->obj_lib_slot, desc->obj_lib_gen)
                             : (bs_lib_id){ 0ull };
    bs_lib_id flib = has_fs  ? kp_wait_resolve_lib(kp, desc->fs_lib_slot, desc->fs_lib_gen)
                             : (bs_lib_id){ 0ull };
    if (!BS_LIB_ID_IS_VALID(mlib) || (has_obj && !BS_LIB_ID_IS_VALID(olib)) ||
        (has_fs && !BS_LIB_ID_IS_VALID(flib))) {
        kp_tbl_mark_failed(kp, KP_TBL_PSO, desc->slot, desc->gen);
        return BS_FORGE_ERR_NOENT;
    }
    bs_pso_id pid = kp->pso_svc->vt->submit_mesh_pso(kp->pso_svc->shader, desc, olib, mlib, flib,
                                                     obj_specs, obj_cnt, mesh_specs, mesh_cnt,
                                                     fs_specs, fs_cnt);
    if (!BS_PSO_ID_IS_VALID(pid)) {
        kp_tbl_mark_failed(kp, KP_TBL_PSO, desc->slot, desc->gen);
        return BS_FORGE_ERR_NOMEM;
    }
    kp_tbl_install(kp, KP_TBL_PSO, desc->slot, desc->gen, pid.raw, 1);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_submit_cpso(p_vk_kit_pipe_t *kp, const bs_core_compute_pso_desc_t *desc,
                              const bs_core_spec_const_t *cs_specs, uint32_t cs_cnt) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->submit_cpso ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_CPSO]) {
        return BS_FORGE_ERR_INVALID;
    }
    bs_lib_id clib = kp_wait_resolve_lib(kp, desc->lib_slot, desc->lib_gen);
    if (!BS_LIB_ID_IS_VALID(clib)) {
        kp_tbl_mark_failed(kp, KP_TBL_CPSO, desc->slot, desc->gen);
        return BS_FORGE_ERR_NOENT;
    }
    bs_cpso_id cid = kp->pso_svc->vt->submit_cpso(kp->pso_svc->shader, desc, clib,
                                                  cs_specs, cs_cnt);
    if (!BS_CPSO_ID_IS_VALID(cid)) {
        kp_tbl_mark_failed(kp, KP_TBL_CPSO, desc->slot, desc->gen);
        return BS_FORGE_ERR_NOMEM;
    }
    kp_tbl_install(kp, KP_TBL_CPSO, desc->slot, desc->gen, cid.raw, 1);
    return BS_FORGE_OK;
}

void p_vk_kit_pipe_fail_pso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    kp_tbl_mark_failed(kp, KP_TBL_PSO, slot, gen);
}

void p_vk_kit_pipe_fail_cpso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    kp_tbl_mark_failed(kp, KP_TBL_CPSO, slot, gen);
}

/* ---------------- Depth-Stencil, GPL/RT Linking, VFT/IFT & ML PSO ---------------- */

int p_vk_kit_pipe_create_ds_basic(p_vk_kit_pipe_t *kp, const bs_core_ds_desc_t *desc) {
    if (!desc) return BS_FORGE_ERR_INVALID;
    bs_core_ds_stencil_desc_t full;
    (void)bs_mem_zero(NULL, &full, sizeof(full));
    full.slot               = desc->slot;
    full.gen                = desc->gen;
    full.depth_compare_func = desc->depth_compare_func;
    full.depth_write_enable = desc->depth_write_enable;
    return p_vk_kit_pipe_create_ds(kp, &full);
}

int p_vk_kit_pipe_create_ds(p_vk_kit_pipe_t *kp, const bs_core_ds_stencil_desc_t *desc) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->create_ds ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_DS]) {
        return BS_FORGE_ERR_INVALID;
    }
    bs_ds_id dsid = kp->pso_svc->vt->create_ds(kp->pso_svc->shader, desc);
    if (!BS_DS_ID_IS_VALID(dsid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_DS, desc->slot, desc->gen, dsid.raw, 0);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_compile_bin(p_vk_kit_pipe_t *kp, const bs_core_binary_func_desc_t *desc,
                              const bs_core_spec_const_t *specs, uint32_t spec_cnt) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->compile_bin_func ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_BIN]) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_kit_pipe_flush_compiles(kp);
    bs_lib_id lid = kp_resolve_lib(kp, desc->lib_slot, desc->lib_gen);
    if (!BS_LIB_ID_IS_VALID(lid)) return BS_FORGE_ERR_NOENT;
    bs_bin_func_id bfid = kp->pso_svc->vt->compile_bin_func(kp->pso_svc->shader, lid, desc,
                                                            specs, spec_cnt);
    if (!BS_BIN_FUNC_ID_IS_VALID(bfid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_BIN, desc->slot, desc->gen, bfid.raw, 0);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_create_linked_pso(p_vk_kit_pipe_t *kp, const bs_core_linked_pso_desc_t *desc) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->create_linked_pso ||
        !desc || desc->pso.slot == 0u || desc->pso.slot >= kKpTblCaps[KP_TBL_PSO]) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_kit_pipe_flush_compiles(kp);
    bs_lib_id vlib = kp_resolve_lib(kp, desc->pso.lib_slot, desc->pso.lib_gen);
    if (!BS_LIB_ID_IS_VALID(vlib)) return BS_FORGE_ERR_NOENT;
    int has_fs = (desc->pso.fs_entry[0] != '\0') ? 1 : 0;
    bs_lib_id flib = { 0ull };
    if (has_fs) {
        flib = (desc->pso.fs_lib_slot != 0u)
                   ? kp_resolve_lib(kp, desc->pso.fs_lib_slot, desc->pso.fs_lib_gen)
                   : vlib;
    }
    bs_lib_id vs_s[8], fs_s[8];
    bs_bin_func_id vs_b[8], fs_b[8];
    uint32_t vsc = (desc->vs_static_count <= 8u) ? desc->vs_static_count : 8u;
    uint32_t fsc = (desc->fs_static_count <= 8u) ? desc->fs_static_count : 8u;
    uint32_t vbc = (desc->vs_bin_count <= 8u) ? desc->vs_bin_count : 8u;
    uint32_t fbc = (desc->fs_bin_count <= 8u) ? desc->fs_bin_count : 8u;
    for (uint32_t i = 0u; i < vsc; i++) vs_s[i] = kp_resolve_lib(kp, desc->vs_static[i].lib_slot, desc->vs_static[i].lib_gen);
    for (uint32_t i = 0u; i < fsc; i++) fs_s[i] = kp_resolve_lib(kp, desc->fs_static[i].lib_slot, desc->fs_static[i].lib_gen);
    kp_resolve_bin_list(kp, desc->vs_bin_slots, desc->vs_bin_gens, vbc, vs_b);
    kp_resolve_bin_list(kp, desc->fs_bin_slots, desc->fs_bin_gens, fbc, fs_b);
    bs_pso_id pid = kp->pso_svc->vt->create_linked_pso(kp->pso_svc->shader, desc, vlib, flib,
                                                       vs_s, vsc, fs_s, fsc, vs_b, vbc, fs_b, fbc);
    if (!BS_PSO_ID_IS_VALID(pid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_PSO, desc->pso.slot, desc->pso.gen, pid.raw, 1);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_create_linked_cpso(p_vk_kit_pipe_t *kp,
                                     const bs_core_linked_compute_pso_desc_t *desc) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->create_linked_cpso ||
        !desc || desc->pso.slot == 0u || desc->pso.slot >= kKpTblCaps[KP_TBL_CPSO]) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_kit_pipe_flush_compiles(kp);
    bs_lib_id clib = kp_resolve_lib(kp, desc->pso.lib_slot, desc->pso.lib_gen);
    if (!BS_LIB_ID_IS_VALID(clib)) return BS_FORGE_ERR_NOENT;
    bs_lib_id st_libs[8];
    uint32_t sc = (desc->static_count <= 8u) ? desc->static_count : 8u;
    for (uint32_t i = 0u; i < sc; i++) st_libs[i] = kp_resolve_lib(kp, desc->statics[i].lib_slot, desc->statics[i].lib_gen);

    uint32_t bc = desc->bin_count;
    const uint32_t *bslots = desc->bin_slots_ptr ? desc->bin_slots_ptr : desc->bin_slots;
    const uint32_t *bgens  = desc->bin_gens_ptr  ? desc->bin_gens_ptr  : desc->bin_gens;
    if (!desc->bin_slots_ptr && bc > 16u) bc = 16u;
    if (bc > BS_CORE_MAX_LINKED_FUNCS) return BS_FORGE_ERR_INVALID;

    bs_bin_func_id stack_b[32];
    bs_bin_func_id *bins = stack_b;
    if (bc > 32u) {
        bins = (bs_bin_func_id *)bs_mem_host_alloc(NULL, (uint64_t)bc * sizeof(*bins), 16u);
        if (!bins) return BS_FORGE_ERR_NOMEM;
    }
    kp_resolve_bin_list(kp, bslots, bgens, bc, bins);
    bs_cpso_id cid = kp->pso_svc->vt->create_linked_cpso(kp->pso_svc->shader, desc, clib,
                                                         st_libs, sc, bins, bc);
    if (bins != stack_b) bs_mem_host_free(NULL, bins);
    if (!BS_CPSO_ID_IS_VALID(cid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_CPSO, desc->pso.slot, desc->pso.gen, cid.raw, 1);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_create_vft(p_vk_kit_pipe_t *kp, const bs_core_vis_func_table_desc_t *desc) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->create_vft ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_VFT]) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_kit_pipe_flush_compiles(kp);
    bs_pso_id  rpso = desc->is_compute ? (bs_pso_id){ 0ull }
                                       : p_vk_kit_pipe_resolve_pso(kp, desc->pso_slot, desc->pso_gen);
    bs_cpso_id cpso = desc->is_compute ? p_vk_kit_pipe_resolve_cpso(kp, desc->pso_slot, desc->pso_gen)
                                       : (bs_cpso_id){ 0ull };
    uint32_t fc = desc->func_count;
    const uint32_t *bslots = desc->bin_slots_ptr ? desc->bin_slots_ptr : desc->bin_slots;
    const uint32_t *bgens  = desc->bin_gens_ptr  ? desc->bin_gens_ptr  : desc->bin_gens;
    if (!desc->bin_slots_ptr && fc > 16u) fc = 16u;
    if (fc == 0u || fc > BS_CORE_MAX_LINKED_FUNCS) return BS_FORGE_ERR_INVALID;

    bs_bin_func_id stack_b[32];
    bs_bin_func_id *bins = stack_b;
    if (fc > 32u) {
        bins = (bs_bin_func_id *)bs_mem_host_alloc(NULL, (uint64_t)fc * sizeof(*bins), 16u);
        if (!bins) return BS_FORGE_ERR_NOMEM;
    }
    kp_resolve_bin_list(kp, bslots, bgens, fc, bins);
    bs_vft_id vid = kp->pso_svc->vt->create_vft(kp->pso_svc->shader, desc, rpso, cpso, bins, fc);
    if (bins != stack_b) bs_mem_host_free(NULL, bins);
    if (!BS_VFT_ID_IS_VALID(vid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_VFT, desc->slot, desc->gen, vid.raw, 0);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_create_ift(p_vk_kit_pipe_t *kp, const bs_core_rt_isect_table_desc_t *desc) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->create_ift ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_IFT] ||
        desc->func_count == 0u || desc->func_count > 16u) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_kit_pipe_flush_compiles(kp);
    bs_pso_id  rpso = desc->is_compute ? (bs_pso_id){ 0ull }
                                       : p_vk_kit_pipe_resolve_pso(kp, desc->pso_slot, desc->pso_gen);
    bs_cpso_id cpso = desc->is_compute ? p_vk_kit_pipe_resolve_cpso(kp, desc->pso_slot, desc->pso_gen)
                                       : (bs_cpso_id){ 0ull };
    bs_bin_func_id bins[16];
    kp_resolve_bin_list(kp, desc->bin_slots, desc->bin_gens, desc->func_count, bins);
    bs_ift_id iid = kp->pso_svc->vt->create_ift(kp->pso_svc->shader, desc, rpso, cpso,
                                                bins, desc->func_count);
    if (!BS_IFT_ID_IS_VALID(iid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_IFT, desc->slot, desc->gen, iid.raw, 0);
    return BS_FORGE_OK;
}

int p_vk_kit_pipe_install_ml_pso(p_vk_kit_pipe_t *kp, const bs_core_ml_pso_desc_t *desc,
                                 uint64_t *out_intermediates_bytes) {
    if (!kp || !kp->pso_svc || !kp->pso_svc->vt || !kp->pso_svc->vt->install_ml_pso ||
        !desc || desc->slot == 0u || desc->slot >= kKpTblCaps[KP_TBL_ML_PSO]) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_kit_pipe_flush_compiles(kp);
    bs_lib_id lid = kp_resolve_lib(kp, desc->lib_slot, desc->lib_gen);
    if (!BS_LIB_ID_IS_VALID(lid)) return BS_FORGE_ERR_NOENT;
    bs_ml_pso_id mid = kp->pso_svc->vt->install_ml_pso(kp->pso_svc->shader, desc, lid,
                                                       out_intermediates_bytes);
    if (!BS_ML_PSO_ID_IS_VALID(mid)) return BS_FORGE_ERR_NOMEM;
    kp_tbl_install(kp, KP_TBL_ML_PSO, desc->slot, desc->gen, mid.raw, 0);
    return BS_FORGE_OK;
}

void p_vk_kit_pipe_destroy_kind(p_vk_kit_pipe_t *kp, uint32_t slot_kind,
                                uint32_t slot, uint32_t gen, uint64_t retire_frame) {
    if (!kp || slot_kind >= 20u) return;
    int8_t kidx = kCoreKindToTbl[slot_kind];
    if (kidx < 0) return;
    kp_page_t *pg = kp_tbl_get_page(&kp->tbl[kidx], slot);
    if (!pg) return;
    uint32_t lo = slot & KP_PAGE_MASK;
    uint64_t old_raw = 0ull;
    bs_lock_lock(&kp->lock);
    if (pg->gen[lo] != 0u && (gen == 0u || pg->gen[lo] == gen)) {
        old_raw     = pg->raw[lo];
        pg->raw[lo] = 0ull;
    }
    bs_lock_unlock(&kp->lock);
    if (old_raw != 0ull) kKpDestroyRaw[kidx](kp, old_raw, retire_frame);
}

/* ---------------- Public Option A Handle Resolvers ---------------- */

bs_pso_id p_vk_kit_pipe_resolve_pso(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_pso_id){ kp_tbl_resolve_raw(kp, KP_TBL_PSO, slot, gen, NULL) };
}

bs_pso_id p_vk_kit_pipe_wait_resolve_pso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_pso_id){ kp_tbl_wait_resolve_raw(kp, KP_TBL_PSO, slot, gen) };
}

bs_cpso_id p_vk_kit_pipe_resolve_cpso(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_cpso_id){ kp_tbl_resolve_raw(kp, KP_TBL_CPSO, slot, gen, NULL) };
}

bs_cpso_id p_vk_kit_pipe_wait_resolve_cpso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_cpso_id){ kp_tbl_wait_resolve_raw(kp, KP_TBL_CPSO, slot, gen) };
}

bs_ds_id p_vk_kit_pipe_resolve_ds(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_ds_id){ kp_tbl_resolve_raw(kp, KP_TBL_DS, slot, gen, NULL) };
}

bs_vft_id p_vk_kit_pipe_resolve_vft(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_vft_id){ kp_tbl_resolve_raw(kp, KP_TBL_VFT, slot, gen, NULL) };
}

bs_ift_id p_vk_kit_pipe_resolve_ift(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_ift_id){ kp_tbl_resolve_raw(kp, KP_TBL_IFT, slot, gen, NULL) };
}

bs_ml_pso_id p_vk_kit_pipe_resolve_ml_pso(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen) {
    return (bs_ml_pso_id){ kp_tbl_resolve_raw(kp, KP_TBL_ML_PSO, slot, gen, NULL) };
}

void p_vk_kit_pipe_resolve_pso_ids(p_vk_kit_pipe_t *kp, const bs_core_set_pso_t *p,
                                   bs_core_cmd_set_pso_ids_t *out) {
    if (!out) return;
    if (!p) { *out = (bs_core_cmd_set_pso_ids_t){ 0 }; return; }
    uint32_t oob = (p->pso_slot == 0u || p->pso_slot >= kKpTblCaps[KP_TBL_PSO]) ? 1u : 0u;
    *out = (bs_core_cmd_set_pso_ids_t){
        .diag_slot = p->pso_slot,
        .diag_gen  = p->pso_gen,
        .diag_oob  = oob,
    };
    if (!kp) return;
    int has_si = (p->stand_in_pso_slot > 0u && p->stand_in_pso_slot < kKpTblCaps[KP_TBL_PSO]) ? 1 : 0;
    if (!oob) out->pso_id = p_vk_kit_pipe_resolve_pso(kp, p->pso_slot, p->pso_gen);
    if (has_si) out->standin_id = p_vk_kit_pipe_resolve_pso(kp, p->stand_in_pso_slot, p->stand_in_pso_gen);
    if (!oob && !BS_PSO_ID_IS_VALID(out->pso_id) && !BS_PSO_ID_IS_VALID(out->standin_id)) {
        uint64_t r0 = 0ull, r1 = 0ull;
        kp_tbl_wait_resolve_pair(kp, KP_TBL_PSO, p->pso_slot, p->pso_gen,
                                 has_si ? p->stand_in_pso_slot : 0u,
                                 has_si ? p->stand_in_pso_gen : 0u, &r0, &r1);
        out->pso_id     = (bs_pso_id){ r0 };
        out->standin_id = (bs_pso_id){ r1 };
    } else if (!oob && has_si && !BS_PSO_ID_IS_VALID(out->standin_id)) {
        out->standin_id = p_vk_kit_pipe_wait_resolve_pso(kp, p->stand_in_pso_slot, p->stand_in_pso_gen);
    }
}

void p_vk_kit_pipe_resolve_ds_ids(const p_vk_kit_pipe_t *kp, const bs_core_set_ds_t *d,
                                  bs_core_cmd_set_ds_ids_t *out) {
    if (!out) return;
    if (!d) { *out = (bs_core_cmd_set_ds_ids_t){ 0 }; return; }
    uint32_t oob = (d->ds_slot >= kKpTblCaps[KP_TBL_DS]) ? 1u : 0u;
    *out = (bs_core_cmd_set_ds_ids_t){
        .ds_id       = (kp && d->ds_slot > 0u && !oob) ? p_vk_kit_pipe_resolve_ds(kp, d->ds_slot, d->ds_gen) : (bs_ds_id){ 0ull },
        .stencil_ref = d->stencil_ref,
        .diag_slot   = d->ds_slot,
        .diag_gen    = d->ds_gen,
        .diag_oob    = oob,
    };
}

bs_cpso_id p_vk_kit_pipe_resolve_dispatch_cpso(p_vk_kit_pipe_t *kp, const bs_core_dispatch_t *dp,
                                               uint32_t *out_diag_oob) {
    uint32_t oob = (!dp || dp->pso_slot == 0u || dp->pso_slot >= kKpTblCaps[KP_TBL_CPSO]) ? 1u : 0u;
    if (out_diag_oob) *out_diag_oob = oob;
    if (!kp || oob) return (bs_cpso_id){ 0ull };
    return p_vk_kit_pipe_wait_resolve_cpso(kp, dp->pso_slot, dp->pso_gen);
}
