/*
 * Blacksmith/patrons/patron_vk/src/p_vk_shader_sched.c
 * Layer-1a opaque deep module owning Vulkan SPIR-V shader modules, content-addressed
 * stage MTLLibrary cache, compile fence slab, workgroup cache, and multi-tier
 * SPIR-V->AIR/MSL worker pool (with folded scheduling predicates).
 *
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_shader_sched.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_services_contract.h"
#include "bs_bellows_futex.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_kit_spirv.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "bs_nibbler.h"
#include "p_vk_disk_cache.h"
#include "bs_bellows_os.h"
#include "bs_abi_vk_wire.h"
#include "bs_forge_temper_contract.h"
#include <stdio.h>
#include <string.h>

#define SS_PAGE_SHIFT           8u
#define SS_PAGE_SIZE            (1u << SS_PAGE_SHIFT) /* 256 slots per page */
#define SS_PAGE_MASK            (SS_PAGE_SIZE - 1u)
#define SS_MAX_PAGES            256u                  /* 65,536 max slots */
#define SS_MAX_SLOTS            (SS_MAX_PAGES * SS_PAGE_SIZE)
#define SS_STAGE_CACHE_INIT_CAP 1024u
#define SS_STAGE_CACHE_MAX_CAP  131072u

_Static_assert(SS_MAX_SLOTS == 65536u, "shader sched paged ceiling must be 65536");

typedef struct ss_cs_wg_page {
    uint32_t wg[SS_PAGE_SIZE][3];
    uint32_t gen[SS_PAGE_SIZE];
} ss_cs_wg_page_t;

typedef struct ss_lib_page {
    uint32_t gen[SS_PAGE_SIZE];
    uint32_t inflight[SS_PAGE_SIZE];
    uint32_t vs_done_gen[SS_PAGE_SIZE];
    uint32_t fs_done_gen[SS_PAGE_SIZE];
    uint32_t cs_done_gen[SS_PAGE_SIZE];
    uint16_t fs_color_mask[SS_PAGE_SIZE];
} ss_lib_page_t;

typedef struct vk_stage_lib_entry {
    uint64_t key_lo;
    uint64_t key_hi;
    uint32_t lib_slot;
    uint32_t lib_gen;
} vk_stage_lib_entry_t;

typedef struct vk_shader_mod {
    uint32_t               *words;
    uint32_t                word_count;
    uint32_t                received_words;
    uint64_t                spv_hash;
    uint32_t                gen;
    uint32_t                cpso_refs;
    uint32_t                pending_copy;
    uint8_t                 in_use;
    uint8_t                 ready;
    uint8_t                 retire_pending;
    uint8_t                 dead;
    uint8_t                 has_side_effects;
    uint8_t                 has_discard;
    uint8_t                 is_ndc_passthrough;
    uint8_t                 is_depth_rect_copy;
    uint8_t                 uses_draw_id;
    uint8_t                 uses_cull_dist;
    uint8_t                 has_xfb;
    uint8_t                 used_set_mask;
    uint8_t                 cc_fs_kind;
    uint8_t                 cc_fs_set;
    uint8_t                 cc_fs_bnd;
    uint8_t                 cc_vs_kind;
    uint8_t                 cc_vs_ubo_set;
    uint8_t                 cc_vs_ubo_bnd;
    uint8_t                 cc_vs_mat_cnt;
    uint16_t                cc_vs_mat_off[2];
    p_vk_kit_spirv_filter_meta_t pfx_filter;
} vk_shader_mod_t;

typedef struct vk_compile_task {
    int                     is_comp;
    uint32_t                est_words;
    vk_pipe_compile_job_t   pipe_job;
    vk_comp_compile_job_t   comp_job;
    uint32_t               *vs_words;
    uint32_t                vs_wc;
    uint32_t               *tcs_words;
    uint32_t                tcs_wc;
    uint32_t               *tes_words;
    uint32_t                tes_wc;
    uint32_t               *task_words;
    uint32_t                task_wc;
    uint32_t               *mesh_words;
    uint32_t                mesh_wc;
    uint32_t               *gs_words;
    uint32_t                gs_wc;
    uint32_t               *fs_words;
    uint32_t                fs_wc;
    uint32_t               *cs_words;
    uint32_t                cs_wc;
    struct vk_compile_task *next;
} vk_compile_task_t;

typedef struct vk_cp_worker_arg {
    p_vk_shader_sched_t *c;
    uint32_t       wid;
} vk_cp_worker_arg_t;

typedef struct vk_shader_retire_ent {
    uint32_t mid;
    uint32_t gen;
} vk_shader_retire_ent_t;

struct p_vk_shader_sched {
    p_vk_shader_sched_deps_t deps;
    bs_mem_t          *mem;
    bs_smelter_ctx_t  *smelter;
    bs_forge_shader_contract_v1_t shader_vt;
    p_vk_kit_spirv_ctx_t  *dair;

    uint32_t air_libs_ok;
    uint32_t msl_libs_ok;
    uint32_t noop_air_fallbacks;
    uint32_t util_lib_mask;
    uint32_t util_cpso_mask;
    uint32_t mesh_ovf_used;
    uint32_t lib_cache_hits;
    uint32_t lib_cache_misses;

    volatile uint32_t *compile_fences;
    uint32_t           compile_fence_count;

    bs_lock_t page_mtx;
    void     *cs_wg_pages[SS_MAX_PAGES];
    void     *lib_pages[SS_MAX_PAGES];

    bs_waitword_t stage_ww;
    bs_waitword_t idle_ww;
    bs_waitword_t shader_ww;
    bs_waitword_t work_ww;

    vk_stage_lib_entry_t *stage_lib_cache;
    uint32_t              stage_lib_cache_cap;
    uint32_t              stage_lib_cache_live;
    uint32_t              last_alloc_slot[2];
    uint32_t              next_lib_slot;

    bs_lock_t          cp_mtx;
    uint32_t           cp_work_avail;
    bs_os_thread_t    *cp_threads[BS_FORGE_MAX_WORKERS];
    vk_cp_worker_arg_t cp_wargs[BS_FORGE_MAX_WORKERS];
    uint32_t           cp_nworkers;
    uint32_t           cp_claimed;
    uint32_t           cp_inflight;
    uint32_t           cp_active_large[3];
    uint64_t           cp_last_present_ns;
    uint32_t           cp_fast_flip_streak;
    uint32_t           cp_gameplay_mode;
    uint32_t           cp_urgent_boosts;
    int                cp_sync_ready;
    int                cp_started;
    int                cp_stop;
    vk_compile_task_t *cp_urgent_head;
    vk_compile_task_t *cp_urgent_tail;
    vk_compile_task_t *cp_small_head;
    vk_compile_task_t *cp_small_tail;
    vk_compile_task_t *cp_large_head[3];
    vk_compile_task_t *cp_large_tail[3];

    vk_shader_mod_t        *shaders;
    vk_id_pool_t           *shader_pool;
    vk_shader_retire_ent_t *shader_retire;
    uint32_t                shader_retire_cnt;
    uint32_t                next_shader_gen;

    bs_lock_t        rej_cap_mtx;
    uint32_t         rej_last_seq;
    uint32_t         rej_last_code;
    uint32_t         rej_last_line;
    char             rej_last_reason[48];
    char             rej_last_detail[128];
};

/* ---------------- Folded Scheduling Predicates (formerly vk_compile_sched.c) ---------------- */

static int cp_skip_existing_for_comp(int existing_is_comp, int existing_compiles_cs,
                                     uint32_t existing_words, uint32_t incoming_words) {
    return (existing_is_comp && existing_compiles_cs && existing_words <= incoming_words) ? 1 : 0;
}

static int cp_large_throttled(uint32_t gameplay_mode, uint32_t active_large_total,
                              int head_is_comp) {
    if (head_is_comp) return 0;
    return (gameplay_mode != 0u && active_large_total >= 2u) ? 1 : 0;
}

static void *ss_ensure_page(p_vk_shader_sched_t *c, void **slot_pp, size_t sz) {
    void *pg = __atomic_load_n(slot_pp, __ATOMIC_ACQUIRE);
    if (pg) return pg;
    void *np = bs_mem_host_calloc(c->mem, 1u, sz);
    if (!np) return NULL;
    bs_lock_lock(&c->page_mtx);
    pg = *slot_pp;
    if (!pg) {
        __atomic_store_n(slot_pp, np, __ATOMIC_RELEASE);
        pg = np;
        np = NULL;
    }
    bs_lock_unlock(&c->page_mtx);
    if (np) bs_mem_host_free(c->mem, np);
    return pg;
}

static ss_cs_wg_page_t *ss_get_wg_page(const p_vk_shader_sched_t *c, uint32_t slot) {
    return (c && slot < SS_MAX_SLOTS)
        ? (ss_cs_wg_page_t *)__atomic_load_n(&c->cs_wg_pages[slot >> SS_PAGE_SHIFT], __ATOMIC_ACQUIRE)
        : NULL;
}

static ss_cs_wg_page_t *ss_ensure_wg_page(p_vk_shader_sched_t *c, uint32_t slot) {
    return (c && slot < SS_MAX_SLOTS)
        ? (ss_cs_wg_page_t *)ss_ensure_page(c, &c->cs_wg_pages[slot >> SS_PAGE_SHIFT], sizeof(ss_cs_wg_page_t))
        : NULL;
}

static ss_lib_page_t *ss_get_lib_page(const p_vk_shader_sched_t *c, uint32_t slot) {
    if (!c || slot >= VK_INT_LIB_CAP || (slot >> SS_PAGE_SHIFT) >= SS_MAX_PAGES) return NULL;
    return (ss_lib_page_t *)__atomic_load_n(&c->lib_pages[slot >> SS_PAGE_SHIFT], __ATOMIC_ACQUIRE);
}

static ss_lib_page_t *ss_ensure_lib_page(p_vk_shader_sched_t *c, uint32_t slot) {
    if (!c || slot >= VK_INT_LIB_CAP || (slot >> SS_PAGE_SHIFT) >= SS_MAX_PAGES) return NULL;
    return (ss_lib_page_t *)ss_ensure_page(c, &c->lib_pages[slot >> SS_PAGE_SHIFT], sizeof(ss_lib_page_t));
}

enum { SS_DONE_VS = 0u, SS_DONE_FS = 1u, SS_DONE_CS = 2u };

static uint32_t *ss_done_gen_ptr(ss_lib_page_t *pg, uint32_t kind, uint32_t lo) {
    return (kind == SS_DONE_VS) ? &pg->vs_done_gen[lo]
         : (kind == SS_DONE_FS) ? &pg->fs_done_gen[lo] : &pg->cs_done_gen[lo];
}

typedef struct stage_gen_wait_ctx {
    const p_vk_shader_sched_t *c;
    uint32_t kind, slot, want_gen;
} stage_gen_wait_ctx_t;

static int stage_gen_or_stop_pred(void *ctx) {
    const stage_gen_wait_ctx_t *p = (const stage_gen_wait_ctx_t *)ctx;
    ss_lib_page_t *pg = ss_get_lib_page(p->c, p->slot);
    if (pg && __atomic_load_n(ss_done_gen_ptr(pg, p->kind, p->slot & SS_PAGE_MASK), __ATOMIC_ACQUIRE) >= p->want_gen) {
        return 1;
    }
    return __atomic_load_n(&p->c->cp_stop, __ATOMIC_ACQUIRE) ? 1 : 0;
}

static void stage_mark_done_gen(p_vk_shader_sched_t *c, uint32_t kind, uint32_t slot, uint32_t gen) {
    ss_lib_page_t *pg = ss_ensure_lib_page(c, slot);
    if (!pg) return;
    __atomic_store_n(ss_done_gen_ptr(pg, kind, slot & SS_PAGE_MASK), gen, __ATOMIC_RELEASE);
    bs_waitword_wake_all(&c->stage_ww);
}

static void stage_wait_done_gen(p_vk_shader_sched_t *c, uint32_t kind, uint32_t slot, uint32_t gen) {
    if (!c || slot >= VK_INT_LIB_CAP) return;
    stage_gen_wait_ctx_t pctx = { c, kind, slot, gen };
    (void)bs_waitword_wait(&c->stage_ww, stage_gen_or_stop_pred, &pctx, BS_FUTEX_INFINITE);
}

static void cp_mark_vs_lib_done(void *ctx, uint32_t s, uint32_t g) { stage_mark_done_gen((p_vk_shader_sched_t *)ctx, SS_DONE_VS, s, g); }
static void cp_wait_vs_lib_done(void *ctx, uint32_t s, uint32_t g) { stage_wait_done_gen((p_vk_shader_sched_t *)ctx, SS_DONE_VS, s, g); }
static void cp_mark_fs_lib_done(void *ctx, uint32_t s, uint32_t g) { stage_mark_done_gen((p_vk_shader_sched_t *)ctx, SS_DONE_FS, s, g); }
static void cp_wait_fs_lib_done(void *ctx, uint32_t s, uint32_t g) { stage_wait_done_gen((p_vk_shader_sched_t *)ctx, SS_DONE_FS, s, g); }
static void cp_mark_cs_lib_done(void *ctx, uint32_t s, uint32_t g) { stage_mark_done_gen((p_vk_shader_sched_t *)ctx, SS_DONE_CS, s, g); }
static void cp_wait_cs_lib_done(void *ctx, uint32_t s, uint32_t g) { stage_wait_done_gen((p_vk_shader_sched_t *)ctx, SS_DONE_CS, s, g); }
static uint16_t cp_get_fs_cm(void *ctx, uint32_t lib_slot) {
    const ss_lib_page_t *pg = ss_get_lib_page((const p_vk_shader_sched_t *)ctx, lib_slot);
    return pg ? __atomic_load_n(&pg->fs_color_mask[lib_slot & SS_PAGE_MASK], __ATOMIC_ACQUIRE) : 0u;
}
static void cp_set_fs_cm(void *ctx, uint32_t lib_slot, uint16_t cm) {
    ss_lib_page_t *pg = ss_ensure_lib_page((p_vk_shader_sched_t *)ctx, lib_slot);
    if (pg) __atomic_store_n(&pg->fs_color_mask[lib_slot & SS_PAGE_MASK], cm, __ATOMIC_RELEASE);
}
static void cp_get_cs_wg(void *ctx, uint32_t pso_slot, uint32_t out_wg[3]) {
    p_vk_shader_sched_get_cs_wg((const p_vk_shader_sched_t *)ctx, pso_slot, out_wg);
}
static void cp_set_cs_wg_if_gen(void *ctx, uint32_t pso_slot, uint32_t pso_gen, const uint32_t wg[3]) {
    p_vk_shader_sched_t *c = (p_vk_shader_sched_t *)ctx;
    ss_cs_wg_page_t *pg = wg ? ss_get_wg_page(c, pso_slot) : NULL;
    uint32_t lo = pso_slot & SS_PAGE_MASK;
    if (!pg || __atomic_load_n(&pg->gen[lo], __ATOMIC_ACQUIRE) != pso_gen) return;
    __atomic_store_n(&pg->wg[lo][0], wg[0], __ATOMIC_RELEASE);
    __atomic_store_n(&pg->wg[lo][1], wg[1], __ATOMIC_RELEASE);
    __atomic_store_n(&pg->wg[lo][2], wg[2], __ATOMIC_RELEASE);
}

static void cp_notify_pcache_sig(void *ctx) {
    p_vk_shader_sched_t *c = (p_vk_shader_sched_t *)ctx;
    if (c) bs_waitword_wake_all(&c->idle_ww);
}

static void vk_dair_on_reject(void *cb_ctx, const bs_smelter_reject_info_t *info) {
    p_vk_shader_sched_t *c = (p_vk_shader_sched_t *)cb_ctx;
    if (!c || !info) return;
    bs_lock_lock(&c->rej_cap_mtx);
    uint32_t seq = __atomic_load_n(&c->rej_last_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&c->rej_last_seq, seq + 1u, __ATOMIC_RELEASE);
    c->rej_last_code = info->code;
    c->rej_last_line = info->line;
    snprintf(c->rej_last_reason, sizeof(c->rej_last_reason), "%s", info->reason ? info->reason : "other");
    snprintf(c->rej_last_detail, sizeof(c->rej_last_detail), "%s", info->detail ? info->detail : "");
    __atomic_store_n(&c->rej_last_seq, seq + 2u, __ATOMIC_RELEASE);
    bs_lock_unlock(&c->rej_cap_mtx);
}

static int cp_want_capture_bundles(void *ctx) {
    const p_vk_shader_sched_t *c = (const p_vk_shader_sched_t *)ctx;
    return (c && c->deps.want_capture_bundles)
               ? c->deps.want_capture_bundles(c->deps.diag_cb_ctx) : 0;
}

static void cp_on_capture_bundle(void *ctx, const p_vk_shader_sched_bundle_info_t *info) {
    p_vk_shader_sched_t *c = (p_vk_shader_sched_t *)ctx;
    if (!c || !c->deps.on_capture_bundle || !info || !info->bundle_bytes || info->bundle_len == 0u) return;
    p_vk_shader_sched_bundle_info_t out = *info;
    char reason_buf[192];
    reason_buf[0] = '\0';
    if (out.is_reject && (!out.reason || out.reason[0] == '\0')) {
        bs_lock_lock(&c->rej_cap_mtx);
        if (c->rej_last_reason[0] != '\0') {
            if (c->rej_last_detail[0] != '\0') {
                snprintf(reason_buf, sizeof(reason_buf), "%s(code=%u,line=%u:%s)",
                         c->rej_last_reason, c->rej_last_code, c->rej_last_line, c->rej_last_detail);
            } else {
                snprintf(reason_buf, sizeof(reason_buf), "%s(code=%u,line=%u)",
                         c->rej_last_reason, c->rej_last_code, c->rej_last_line);
            }
            out.reason = reason_buf;
        }
        bs_lock_unlock(&c->rej_cap_mtx);
    }
    c->deps.on_capture_bundle(c->deps.diag_cb_ctx, &out);
}

static void cp_inflight_dec(p_vk_shader_sched_t *c) {
    if (!c) return;
    uint32_t cur = __atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE);
    while (cur > 0u) {
        if (__atomic_compare_exchange_n(&c->cp_inflight, &cur, cur - 1u, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            break;
        }
    }
    bs_waitword_wake_all(&c->idle_ww);
}

static p_vk_stage_runner_env_t build_stage_env(p_vk_shader_sched_t *c) {
    p_vk_stage_runner_env_t env;
    bs_mem_zero(c->mem, &env, sizeof(env));
    env.pipes                 = c->deps.pipes;
    env.mem                   = c->mem;
    env.nibbler               = c->deps.nibbler;
    env.dair                  = c->dair;
    env.shader_vt             = &c->shader_vt;
    env.core_caps_flags       = c->deps.core_caps_flags;
    env.pcache                = c->deps.pcache;
    env.cfg                   = &c->deps.cfg;
    env.stop_flag             = &c->cp_stop;
    env.air_libs_ok           = &c->air_libs_ok;
    env.msl_libs_ok           = &c->msl_libs_ok;
    env.noop_air_fallbacks    = &c->noop_air_fallbacks;
    env.util_lib_mask         = &c->util_lib_mask;
    env.mesh_ovf_used         = &c->mesh_ovf_used;
    env.sync.mark_vs_lib_done = cp_mark_vs_lib_done;
    env.sync.wait_vs_lib_done = cp_wait_vs_lib_done;
    env.sync.mark_fs_lib_done = cp_mark_fs_lib_done;
    env.sync.wait_fs_lib_done = cp_wait_fs_lib_done;
    env.sync.mark_cs_lib_done  = cp_mark_cs_lib_done;
    env.sync.wait_cs_lib_done  = cp_wait_cs_lib_done;
    env.sync.notify_pcache_sig = cp_notify_pcache_sig;
    env.sync.get_fs_cm         = cp_get_fs_cm;
    env.sync.set_fs_cm         = cp_set_fs_cm;
    env.sync.get_cs_wg         = cp_get_cs_wg;
    env.sync.set_cs_wg_if_gen  = cp_set_cs_wg_if_gen;
    env.sync.ctx               = c;
    env.want_capture_bundles   = c->deps.want_capture_bundles ? cp_want_capture_bundles : NULL;
    env.on_capture_bundle      = c->deps.on_capture_bundle    ? cp_on_capture_bundle    : NULL;
    env.cb_ctx                 = c;
    return env;
}

/* ---------------- Timing, Hashing & Direct Lib Emission ---------------- */

int p_vk_shader_sched_has_mesh_ovf(const p_vk_shader_sched_t *c) {
    return (c && __atomic_load_n(&c->mesh_ovf_used, __ATOMIC_ACQUIRE) != 0u) ? 1 : 0;
}

double p_vk_shader_sched_timing_ms(void) {
    return p_vk_stage_runner_timing_ms();
}

uint64_t p_vk_shader_sched_spv_hash_words(const uint32_t *w, uint32_t n) {
    return p_vk_stage_runner_spv_hash_words(w, n);
}

int p_vk_shader_sched_emit_air_lib(p_vk_shader_sched_t *c, uint32_t slot, uint32_t gen,
                             const uint8_t *air, uint32_t alen) {
    if (!c) return BS_FORGE_OK;
    p_vk_stage_runner_env_t env = build_stage_env(c);
    return p_vk_stage_runner_emit_air_lib(&env, slot, gen, air, alen);
}

/* ---------------- Lifecycle ---------------- */

static void vk_dair_trace_log(void *cb_ctx, int level, const char *msg) {
    const p_vk_shader_sched_t *c = (const p_vk_shader_sched_t *)cb_ctx;
    if (!c || !msg) return;
    bs_nibbler_fault(c->deps.nibbler, "subsys.vk",
                     (level > 0) ? BS_NIB_LEVEL_WARN : BS_NIB_LEVEL_INFO,
                     "smelter_trace", __func__, (uint32_t)level, 0u,
                     BS_NIB_FMT_U32, "len", (uint32_t)strlen(msg));
}

p_vk_shader_sched_t *p_vk_shader_sched_create(const p_vk_shader_sched_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = deps->mem;
    p_vk_shader_sched_t *c = (p_vk_shader_sched_t *)bs_mem_host_calloc(mem, 1u, sizeof(*c));
    if (!c) return NULL;

    (void)bs_mem_copy(mem, &c->deps, sizeof(c->deps), deps, sizeof(*deps));
    c->mem           = mem;
    c->next_lib_slot = VK_INT_LIB_BASE;

    c->page_mtx    = (bs_lock_t)BS_LOCK_INIT;
    c->rej_cap_mtx = (bs_lock_t)BS_LOCK_INIT;

    bs_smelter_deps_t ddeps = {0};
    ddeps.mem            = c->mem;
    ddeps.nibbler        = deps->nibbler;
    ddeps.log_fn         = deps->cfg.air_trace ? vk_dair_trace_log : NULL;
    ddeps.reject_fn      = vk_dair_on_reject;
    ddeps.cb_ctx         = c;
    ddeps.target_air_ver = (deps->core_caps_flags & BS_CORE_CAP_METAL4_1)
        ? BS_SMELTER_TARGET_M41_AIR29 : BS_SMELTER_TARGET_M40_AIR28;
    ddeps.opt_level      = deps->cfg.no_link_opt ? 1u : 2u;
    ddeps.flags          = deps->cfg.air_trace ? BS_SMELTER_CTX_FLAG_TRACE_REJECTS : 0u;
    if (bs_forge_shader_create_smelter_v1(deps->svc, &ddeps, &c->smelter, &c->shader_vt) == BS_FORGE_OK) {
        p_vk_kit_spirv_deps_t kdeps = {
            c->mem, c->smelter, &c->shader_vt,
            ddeps.target_air_ver, ddeps.opt_level, ddeps.flags
        };
        c->dair = p_vk_kit_spirv_ctx_create(&kdeps);
    }

    vk_id_pool_cfg_t scfg = { 64u, VK_MAX_SHADERS, VK_MAX_SHADERS, 0u, 0u };
    c->shaders             = (vk_shader_mod_t *)bs_mem_host_calloc(mem, VK_MAX_SHADERS, sizeof(vk_shader_mod_t));
    c->shader_pool         = vk_id_pool_create(&scfg);
    c->shader_retire       = (vk_shader_retire_ent_t *)bs_mem_host_calloc(mem, VK_MAX_SHADERS, sizeof(vk_shader_retire_ent_t));
    c->stage_lib_cache_cap = SS_STAGE_CACHE_INIT_CAP;
    c->stage_lib_cache     = (vk_stage_lib_entry_t *)bs_mem_host_calloc(mem, c->stage_lib_cache_cap, sizeof(*c->stage_lib_cache));
    if (!c->dair || !c->shaders || !c->shader_pool || !c->shader_retire || !c->stage_lib_cache) {
        p_vk_shader_sched_destroy(c);
        return NULL;
    }

    c->cp_mtx        = (bs_lock_t)BS_LOCK_INIT;
    c->work_ww       = (bs_waitword_t)BS_WAITWORD_INIT;
    c->cp_sync_ready = 1;
    return c;
}

static void compile_task_free(bs_mem_t *mem, vk_compile_task_t *t) {
    if (!t) return;
    bs_mem_host_free(mem, t->vs_words);
    bs_mem_host_free(mem, t->tcs_words);
    bs_mem_host_free(mem, t->tes_words);
    bs_mem_host_free(mem, t->task_words);
    bs_mem_host_free(mem, t->mesh_words);
    bs_mem_host_free(mem, t->gs_words);
    bs_mem_host_free(mem, t->fs_words);
    bs_mem_host_free(mem, t->cs_words);
    bs_mem_host_free(mem, t);
}

static void drain_task_list(p_vk_shader_sched_t *c, vk_compile_task_t **head, vk_compile_task_t **tail) {
    vk_compile_task_t *t = *head;
    while (t) {
        vk_compile_task_t *nxt = t->next;
        p_vk_shader_sched_signal_fence(c, t->is_comp ? t->comp_job.fence_slot : t->pipe_job.fence_slot);
        compile_task_free(c->mem, t);
        t = nxt;
    }
    *head = NULL;
    *tail = NULL;
}

void p_vk_shader_sched_shutdown_pool(p_vk_shader_sched_t *c) {
    if (!c || !c->cp_sync_ready) return;
    if (__atomic_load_n(&c->cp_started, __ATOMIC_ACQUIRE) && c->cp_nworkers > 0u) {
        bs_lock_lock(&c->cp_mtx);
        __atomic_store_n(&c->cp_stop, 1, __ATOMIC_RELEASE);
        bs_lock_unlock(&c->cp_mtx);
        bs_waitword_wake_all(&c->work_ww);
        bs_waitword_wake_all(&c->stage_ww);
        bs_waitword_wake_all(&c->idle_ww);
        bs_waitword_wake_all(&c->shader_ww);
        for (uint32_t i = 0u; i < c->cp_nworkers; i++) {
            bs_os_thread_join(c->cp_threads[i]);
            c->cp_threads[i] = NULL;
        }
    }
    drain_task_list(c, &c->cp_urgent_head, &c->cp_urgent_tail);
    drain_task_list(c, &c->cp_small_head,  &c->cp_small_tail);
    for (uint32_t qi = 0u; qi < 3u; qi++) {
        drain_task_list(c, &c->cp_large_head[qi], &c->cp_large_tail[qi]);
    }
    c->cp_sync_ready = 0;
    if (c->cp_claimed > 0u && c->deps.release_workers) {
        c->deps.release_workers(c->deps.host_ctx, c->cp_claimed);
    }
    c->cp_claimed  = 0u;
    c->cp_nworkers = 0u;
    c->cp_started  = 0;
}

static void p_vk_shader_sched_destroy_gpu_slots(p_vk_shader_sched_t *c) {
    if (!c || !c->deps.pipes) return;
    uint32_t lm = __atomic_exchange_n(&c->util_lib_mask, 0u, __ATOMIC_ACQ_REL);
    for (uint32_t b = 0u; b < 32u && lm != 0u; b++, lm >>= 1u) {
        if (lm & 1u) {
            p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_LIBRARY, P_VK_SLOT_LIB_INT_BASE + b, 1u, 0ull);
        }
    }
    uint32_t cm = __atomic_exchange_n(&c->util_cpso_mask, 0u, __ATOMIC_ACQ_REL);
    for (uint32_t b = 0u; b < 32u && cm != 0u; b++, cm >>= 1u) {
        if (cm & 1u) {
            p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_COMPUTE_PSO, P_VK_SLOT_CPSO_INT_BASE + b, 1u, 0ull);
        }
    }
    for (uint32_t pi = 0u; pi < SS_MAX_PAGES; pi++) {
        const ss_lib_page_t *pg = c->lib_pages[pi];
        if (!pg) continue;
        for (uint32_t lo = 0u; lo < SS_PAGE_SIZE; lo++) {
            uint32_t s = (pi << SS_PAGE_SHIFT) | lo;
            if (s < VK_INT_LIB_BASE || s > VK_INT_LIB_MAX || s >= VK_INT_LIB_CAP) continue;
            uint32_t g = __atomic_load_n(&pg->gen[lo], __ATOMIC_ACQUIRE);
            if (g != 0u) {
                p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_LIBRARY, s, g, 0ull);
            }
        }
    }
}

void p_vk_shader_sched_destroy(p_vk_shader_sched_t *c) {
    if (!c) return;
    bs_mem_t *mem = c->mem;
    p_vk_shader_sched_shutdown_pool(c);
    p_vk_shader_sched_destroy_gpu_slots(c);
    for (uint32_t pi = 0u; pi < SS_MAX_PAGES; pi++) {
        bs_mem_host_free(mem, c->cs_wg_pages[pi]);
        bs_mem_host_free(mem, c->lib_pages[pi]);
    }
    bs_mem_host_free(mem, c->stage_lib_cache);
    if (c->shaders) {
        for (uint32_t i = 0u; i < VK_MAX_SHADERS; i++) {
            bs_mem_host_free(mem, c->shaders[i].words);
        }
        bs_mem_host_free(mem, c->shaders);
    }
    vk_id_pool_destroy(c->shader_pool);
    bs_mem_host_free(mem, c->shader_retire);
    p_vk_kit_spirv_ctx_destroy(c->dair);
    c->dair = NULL;
    if (c->smelter && c->shader_vt.ctx_destroy) {
        c->shader_vt.ctx_destroy(c->smelter);
    }
    c->smelter = NULL;
    __atomic_store_n(&c->compile_fences, NULL, __ATOMIC_RELEASE);
    __atomic_store_n(&c->compile_fence_count, 0u, __ATOMIC_RELEASE);
    bs_mem_host_free(mem, c);
}

int p_vk_shader_sched_use_spvc(const p_vk_shader_sched_t *c) {
    return c ? 1 : 0;
}

uint32_t p_vk_shader_sched_push_buf_idx(const p_vk_shader_sched_t *c) {
    (void)c;
    return P_VK_BIND_PUSH_BUF_IDX;
}

void p_vk_shader_sched_emit_push_const(const p_vk_shader_sched_t *c,
                                 const bs_forge_frame_contract_v1_t *frame,
                                 struct bs_core_cmd_enc *enc, const uint8_t *push_buf, uint32_t push_len) {
    if (!enc || !frame || !frame->enc_set_inline_bytes || !push_buf || push_len == 0u) return;
    frame->enc_set_inline_bytes(enc, p_vk_shader_sched_push_buf_idx(c), push_buf, push_len);
}

int p_vk_shader_sched_apply_push_const(const p_vk_shader_sched_t *c,
                                 const bs_forge_frame_contract_v1_t *frame,
                                 struct bs_core_cmd_enc *enc, const vk_cmd_push_const_t *pc,
                                 uint32_t cmd_size, uint8_t push_buf[256], uint32_t *io_push_len) {
    if (!pc || !push_buf || !io_push_len || cmd_size < (uint32_t)sizeof(*pc)) return 0;
    if (pc->offset > 256u || pc->byte_len > 256u - pc->offset) return 0;
    if (pc->byte_len > cmd_size - (uint32_t)sizeof(*pc)) return 0;
    if (pc->byte_len > 0u) {
        bs_mem_copy(c ? c->mem : NULL, push_buf + pc->offset, 256u - pc->offset, (const uint8_t *)(pc + 1), pc->byte_len);
        uint32_t end_off = pc->offset + pc->byte_len;
        if (end_off > *io_push_len) *io_push_len = end_off;
    }
    p_vk_shader_sched_emit_push_const(c, frame, enc, push_buf, *io_push_len);
    return 1;
}

int p_vk_shader_sched_timing_enabled(const p_vk_shader_sched_t *c) {
    return c ? c->deps.cfg.compile_timing : 0;
}

void p_vk_shader_sched_get_stats(const p_vk_shader_sched_t *c, p_vk_shader_sched_stats_t *out_stats) {
    if (!out_stats) return;
    bs_mem_zero(c ? c->mem : NULL, out_stats, sizeof(*out_stats));
    if (!c) return;
    out_stats->air_libs_ok        = __atomic_load_n(&c->air_libs_ok, __ATOMIC_RELAXED);
    out_stats->msl_libs_ok        = __atomic_load_n(&c->msl_libs_ok, __ATOMIC_RELAXED);
    out_stats->noop_air_fallbacks = __atomic_load_n(&c->noop_air_fallbacks, __ATOMIC_RELAXED);
    out_stats->lib_cache_hits       = c->lib_cache_hits;
    out_stats->lib_cache_misses     = c->lib_cache_misses;
    out_stats->gameplay_mode_active = __atomic_load_n(&c->cp_gameplay_mode, __ATOMIC_ACQUIRE) ? 1u : 0u;
    out_stats->urgent_boosts        = __atomic_load_n(&c->cp_urgent_boosts, __ATOMIC_RELAXED);
    if (c->dair) {
        bs_smelter_stats_t dst;
        p_vk_kit_spirv_get_stats(c->dair, &dst);
        out_stats->smelter_compiled_ok    = dst.compiled_ok;
        out_stats->smelter_rejected       = dst.rejected;
        out_stats->rt_queries_total       = dst.rt_queries_total;
        out_stats->rt_queries_specialized = dst.rt_queries_specialized;
    }
    if (c->deps.pipes) {
        bs_core_shader_build_stats_t bst;
        p_vk_kit_pipe_get_build_stats(c->deps.pipes, &bst);
        uint64_t mf = bst.lib_compile_failed + bst.pso_compile_failed +
                      bst.mesh_pso_compile_failed + bst.cpso_compile_failed;
        out_stats->metal_compile_failed = (mf > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)mf;
    }
    if (c->deps.core_cmd && c->deps.frame && c->deps.frame->cmd_get_stats) {
        bs_core_cmd_stats_t cmst;
        bs_mem_zero(c->mem, &cmst, sizeof(cmst));
        c->deps.frame->cmd_get_stats(c->deps.core_cmd, &cmst);
        uint64_t sd = cmst.draws_dropped_no_pso + cmst.dispatches_dropped_no_cpso;
        out_stats->silent_drops = (sd > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)sd;
    }
    for (uint32_t tries = 0u; tries < 64u; tries++) {
        uint32_t s0 = __atomic_load_n(&c->rej_last_seq, __ATOMIC_ACQUIRE);
        if (s0 & 1u) continue;
        out_stats->last_reject_code = c->rej_last_code;
        out_stats->last_reject_line = c->rej_last_line;
        (void)bs_mem_copy(c->mem, out_stats->last_reject_reason, sizeof(out_stats->last_reject_reason),
                          c->rej_last_reason, sizeof(c->rej_last_reason));
        (void)bs_mem_copy(c->mem, out_stats->last_reject_detail, sizeof(out_stats->last_reject_detail),
                          c->rej_last_detail, sizeof(c->rej_last_detail));
        if (s0 == __atomic_load_n(&c->rej_last_seq, __ATOMIC_ACQUIRE)) break;
    }
    out_stats->last_reject_reason[sizeof(out_stats->last_reject_reason) - 1u] = '\0';
    out_stats->last_reject_detail[sizeof(out_stats->last_reject_detail) - 1u] = '\0';
}

void p_vk_shader_sched_dump_air_stats(const p_vk_shader_sched_t *c) {
    if (c && c->dair) p_vk_kit_spirv_dump_reject_stats(c->dair);
}

uint32_t p_vk_shader_sched_format_air_stats(const p_vk_shader_sched_t *c, char *out_buf, uint32_t out_cap) {
    if (!c || !c->dair) {
        if (out_buf && out_cap > 0u) out_buf[0] = '\0';
        return 0u;
    }
    return p_vk_kit_spirv_format_reject_stats(c->dair, out_buf, out_cap);
}

uint32_t p_vk_shader_sched_format_backend_status(const p_vk_shader_sched_t *c, char *out_buf, uint32_t out_cap) {
    if (!out_buf || out_cap == 0u) return 0u;
    out_buf[0] = '\0';
    if (!c) return 0u;
    bs_core_shader_build_stats_t bst;
    p_vk_kit_pipe_get_build_stats(c->deps.pipes, &bst);
    bs_core_cmd_stats_t cmst;
    bs_mem_zero(c->mem, &cmst, sizeof(cmst));
    if (c->deps.core_cmd && c->deps.frame && c->deps.frame->cmd_get_stats) {
        c->deps.frame->cmd_get_stats(c->deps.core_cmd, &cmst);
    }
    uint32_t air_ok  = __atomic_load_n(&c->air_libs_ok, __ATOMIC_RELAXED);
    uint32_t noop_fb = __atomic_load_n(&c->noop_air_fallbacks, __ATOMIC_RELAXED);
    bs_smelter_stats_t dst = {0};
    if (c->dair) p_vk_kit_spirv_get_stats(c->dair, &dst);
    int n = snprintf(out_buf, out_cap,
                     "metal4_backend: air_libs=%u noop_fallback=%u lib_fail=%llu pso_fail=%llu "
                     "mpso_fail=%llu cpso_fail=%llu standin=%llu drop_draw=%llu drop_disp=%llu "
                     "rt_opt=%u/%u\n",
                     air_ok, noop_fb,
                     (unsigned long long)bst.lib_compile_failed,
                     (unsigned long long)bst.pso_compile_failed,
                     (unsigned long long)bst.mesh_pso_compile_failed,
                     (unsigned long long)bst.cpso_compile_failed,
                     (unsigned long long)cmst.standin_fallbacks,
                     (unsigned long long)cmst.draws_dropped_no_pso,
                     (unsigned long long)cmst.dispatches_dropped_no_cpso,
                     dst.rt_queries_specialized, dst.rt_queries_total);
    return (n > 0) ? ((uint32_t)n < out_cap ? (uint32_t)n : (out_cap - 1u)) : 0u;
}

/* ---------------- Shader Module Table ---------------- */

static void shader_analyze_spv(vk_shader_mod_t *sm) {
    if (!sm || !sm->words || sm->word_count == 0u) return;
    sm->has_side_effects = p_vk_kit_spirv_spv_has_side_effects(sm->words, sm->word_count);
    p_vk_kit_spirv_spv_meta_t meta;
    p_vk_kit_spirv_spv_scan_meta(sm->words, sm->word_count, &meta);
    sm->has_discard        = meta.has_discard;
    sm->is_ndc_passthrough = meta.is_ndc_vs;
    sm->is_depth_rect_copy = meta.is_depth_copy_fs;
    sm->uses_draw_id       = meta.uses_draw_id;
    sm->uses_cull_dist     = meta.uses_cull_dist;
    sm->has_xfb            = meta.has_xfb;
    sm->used_set_mask      = meta.used_sets_mask;
    p_vk_kit_spirv_color_copy_t cc;
    p_vk_kit_spirv_spv_scan_color_copy(sm->words, sm->word_count,
                                   sm->has_discard, sm->has_side_effects,
                                   sm->is_ndc_passthrough, &cc);
    sm->cc_fs_kind       = cc.fs_kind;
    sm->cc_fs_set        = cc.fs_set;
    sm->cc_fs_bnd        = cc.fs_bnd;
    sm->cc_vs_kind       = cc.vs_kind;
    sm->cc_vs_ubo_set    = cc.vs_ubo_set;
    sm->cc_vs_ubo_bnd    = cc.vs_ubo_bnd;
    sm->cc_vs_mat_cnt    = cc.vs_mat_cnt;
    sm->cc_vs_mat_off[0] = cc.vs_mat_off[0];
    sm->cc_vs_mat_off[1] = cc.vs_mat_off[1];
    p_vk_kit_spirv_classify_filter(sm->words, sm->word_count, &sm->pfx_filter);
}

static uint32_t shader_next_gen(p_vk_shader_sched_t *c) {
    uint32_t g = ++c->next_shader_gen;
    if (g == 0u) g = ++c->next_shader_gen;
    return g;
}

static void shader_release_slot(p_vk_shader_sched_t *c, uint32_t mid) {
    if (!c || mid < 64u || mid >= VK_MAX_SHADERS) return;
    if (!c->shaders[mid].in_use || c->shaders[mid].retire_pending) return;
    if (__atomic_load_n(&c->shaders[mid].pending_copy, __ATOMIC_ACQUIRE) == 0u) {
        bs_mem_host_free(c->mem, c->shaders[mid].words);
        bs_mem_zero(c->mem, &c->shaders[mid], sizeof(c->shaders[mid]));
        vk_id_pool_free(c->shader_pool, mid);
    } else {
        c->shaders[mid].retire_pending = 1u;
        if (c->shader_retire && c->shader_retire_cnt >= VK_MAX_SHADERS) {
            p_vk_shader_sched_reap_retired(c);
        }
        if (c->shader_retire && c->shader_retire_cnt < VK_MAX_SHADERS) {
            c->shader_retire[c->shader_retire_cnt++] = (vk_shader_retire_ent_t){ mid, c->shaders[mid].gen };
        }
    }
}

void p_vk_shader_sched_reap_retired(p_vk_shader_sched_t *c) {
    if (!c || !c->shader_retire || c->shader_retire_cnt == 0u) return;
    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < c->shader_retire_cnt; i++) {
        vk_shader_retire_ent_t ent = c->shader_retire[i];
        uint32_t mid = ent.mid;
        if (mid < 64u || mid >= VK_MAX_SHADERS) continue;
        vk_shader_mod_t *sm = &c->shaders[mid];
        if (!sm->in_use || !sm->retire_pending || sm->gen != ent.gen) continue;
        if (__atomic_load_n(&sm->pending_copy, __ATOMIC_ACQUIRE) == 0u) {
            bs_mem_host_free(c->mem, sm->words);
            bs_mem_zero(c->mem, sm, sizeof(*sm));
            vk_id_pool_free(c->shader_pool, mid);
        } else {
            c->shader_retire[keep++] = ent;
        }
    }
    c->shader_retire_cnt = keep;
}

uint32_t p_vk_shader_sched_alloc_shader_id(p_vk_shader_sched_t *c) {
    if (!c || !c->shader_pool) return 0u;
    p_vk_shader_sched_reap_retired(c);
    uint32_t id = vk_id_pool_alloc(c->shader_pool, NULL, NULL);
    if (id >= 64u && id < VK_MAX_SHADERS) {
        c->shaders[id].in_use = 1u;
        c->shaders[id].gen    = shader_next_gen(c);
    }
    return id;
}

typedef struct shader_copy_wait_ctx {
    const vk_shader_mod_t *shader;
    const int             *stop_flag;
} shader_copy_wait_ctx_t;

static int shader_copy_done_pred(void *ctx) {
    const shader_copy_wait_ctx_t *p = (const shader_copy_wait_ctx_t *)ctx;
    if (__atomic_load_n(&p->shader->pending_copy, __ATOMIC_ACQUIRE) == 0u) return 1;
    return __atomic_load_n(p->stop_flag, __ATOMIC_ACQUIRE) ? 1 : 0;
}

static void wait_shader_copy_done(p_vk_shader_sched_t *c, uint32_t mod_id) {
    if (!c || mod_id >= VK_MAX_SHADERS) return;
    if (__builtin_expect(__atomic_load_n(&c->shaders[mod_id].pending_copy, __ATOMIC_ACQUIRE) == 0u, 1)) return;
    shader_copy_wait_ctx_t pctx = { &c->shaders[mod_id], &c->cp_stop };
    (void)bs_waitword_wait(&c->shader_ww, shader_copy_done_pred, &pctx, BS_FUTEX_INFINITE);
}

void p_vk_shader_sched_create_shader(p_vk_shader_sched_t *c, uint32_t mod_id,
                               const uint32_t *words, uint32_t word_count) {
    if (!c || mod_id == 0u || mod_id >= VK_MAX_SHADERS || !words || word_count == 0u) return;
    wait_shader_copy_done(c, mod_id);
    if (mod_id >= 64u) (void)vk_id_pool_claim(c->shader_pool, mod_id);
    bs_mem_host_free(c->mem, c->shaders[mod_id].words);
    bs_mem_zero(c->mem, &c->shaders[mod_id], sizeof(c->shaders[mod_id]));
    c->shaders[mod_id].in_use = 1u;
    c->shaders[mod_id].gen    = shader_next_gen(c);
    c->shaders[mod_id].words  = (uint32_t *)bs_mem_host_alloc(c->mem, (uint64_t)word_count * 4u, 16u);
    if (c->shaders[mod_id].words) {
        bs_mem_copy(c->mem, c->shaders[mod_id].words, (uint64_t)word_count * 4u, words, (uint64_t)word_count * 4u);
        c->shaders[mod_id].word_count     = word_count;
        c->shaders[mod_id].received_words = word_count;
        c->shaders[mod_id].spv_hash       = p_vk_stage_runner_spv_hash_words(c->shaders[mod_id].words, word_count);
        shader_analyze_spv(&c->shaders[mod_id]);
        __atomic_store_n(&c->shaders[mod_id].ready, 1u, __ATOMIC_RELEASE);
    }
}

void p_vk_shader_sched_create_shader_chunk(p_vk_shader_sched_t *c, uint32_t mod_id,
                                     uint32_t total_words, uint32_t word_offset,
                                     uint32_t chunk_words, const uint32_t *words) {
    if (!c || mod_id == 0u || mod_id >= VK_MAX_SHADERS || !words ||
        total_words == 0u || chunk_words == 0u ||
        word_offset > total_words || chunk_words > total_words - word_offset) {
        return;
    }
    if (word_offset == 0u) {
        wait_shader_copy_done(c, mod_id);
        if (mod_id >= 64u) (void)vk_id_pool_claim(c->shader_pool, mod_id);
        bs_mem_host_free(c->mem, c->shaders[mod_id].words);
        bs_mem_zero(c->mem, &c->shaders[mod_id], sizeof(c->shaders[mod_id]));
        c->shaders[mod_id].in_use = 1u;
        c->shaders[mod_id].gen    = shader_next_gen(c);
        c->shaders[mod_id].words  = (uint32_t *)bs_mem_host_calloc(c->mem, (uint64_t)total_words, sizeof(uint32_t));
        if (c->shaders[mod_id].words) {
            c->shaders[mod_id].word_count = total_words;
        }
    }
    if (c->shaders[mod_id].words && c->shaders[mod_id].word_count == total_words) {
        bs_mem_copy(c->mem, c->shaders[mod_id].words + word_offset, (uint64_t)(total_words - word_offset) * 4u,
                    words, (uint64_t)chunk_words * 4u);
        if (c->shaders[mod_id].received_words <= total_words - chunk_words) {
            c->shaders[mod_id].received_words += chunk_words;
        } else {
            c->shaders[mod_id].received_words = total_words;
        }
        if (word_offset + chunk_words == total_words &&
            c->shaders[mod_id].received_words == total_words) {
            c->shaders[mod_id].spv_hash = p_vk_stage_runner_spv_hash_words(c->shaders[mod_id].words, total_words);
            shader_analyze_spv(&c->shaders[mod_id]);
            __atomic_store_n(&c->shaders[mod_id].ready, 1u, __ATOMIC_RELEASE);
        }
    }
}

void p_vk_shader_sched_destroy_shader(p_vk_shader_sched_t *c, uint32_t mod_id) {
    if (!c || mod_id < 64u || mod_id >= VK_MAX_SHADERS) return;
    if (c->shaders[mod_id].cpso_refs > 0u) {
        c->shaders[mod_id].dead = 1u;
        return;
    }
    shader_release_slot(c, mod_id);
}

void p_vk_shader_sched_shader_add_ref(p_vk_shader_sched_t *c, uint32_t mod_id) {
    if (!c || mod_id < 64u || mod_id >= VK_MAX_SHADERS) return;
    c->shaders[mod_id].cpso_refs++;
    c->shaders[mod_id].dead = 0u;
}

void p_vk_shader_sched_shader_release_ref(p_vk_shader_sched_t *c, uint32_t mod_id) {
    if (!c || mod_id < 64u || mod_id >= VK_MAX_SHADERS) return;
    if (c->shaders[mod_id].cpso_refs > 0u) {
        c->shaders[mod_id].cpso_refs--;
        if (c->shaders[mod_id].cpso_refs == 0u && c->shaders[mod_id].dead) {
            c->shaders[mod_id].dead = 0u;
            shader_release_slot(c, mod_id);
        }
    }
}

int p_vk_shader_sched_get_shader_meta(const p_vk_shader_sched_t *c, uint32_t mod_id, vk_shader_meta_t *out_meta) {
    if (!c || !out_meta || mod_id == 0u || mod_id >= VK_MAX_SHADERS) return 0;
    const vk_shader_mod_t *sm = &c->shaders[mod_id];
    bs_mem_zero(c->mem, out_meta, sizeof(*out_meta));
    out_meta->spv_hash           = sm->spv_hash;
    out_meta->word_count         = sm->word_count;
    out_meta->in_use             = sm->in_use;
    out_meta->has_side_effects   = sm->has_side_effects;
    out_meta->has_discard        = sm->has_discard;
    out_meta->is_ndc_passthrough = sm->is_ndc_passthrough;
    out_meta->is_depth_rect_copy = sm->is_depth_rect_copy;
    out_meta->uses_draw_id       = sm->uses_draw_id;
    out_meta->uses_cull_dist     = sm->uses_cull_dist;
    out_meta->has_xfb            = sm->has_xfb;
    out_meta->used_set_mask      = sm->used_set_mask;
    out_meta->cc_fs_kind         = sm->cc_fs_kind;
    out_meta->cc_fs_set          = sm->cc_fs_set;
    out_meta->cc_fs_bnd          = sm->cc_fs_bnd;
    out_meta->cc_vs_kind         = sm->cc_vs_kind;
    out_meta->cc_vs_ubo_set      = sm->cc_vs_ubo_set;
    out_meta->cc_vs_ubo_bnd      = sm->cc_vs_ubo_bnd;
    out_meta->cc_vs_mat_cnt      = sm->cc_vs_mat_cnt;
    out_meta->cc_vs_mat_off[0]   = sm->cc_vs_mat_off[0];
    out_meta->cc_vs_mat_off[1]   = sm->cc_vs_mat_off[1];
    out_meta->pfx_filter         = sm->pfx_filter;
    return sm->in_use ? 1 : 0;
}

const uint32_t *p_vk_shader_sched_shader_words(const p_vk_shader_sched_t *c, uint32_t mod_id, uint32_t *out_wc) {
    if (out_wc) *out_wc = 0u;
    if (!c || mod_id == 0u || mod_id >= VK_MAX_SHADERS || !c->shaders[mod_id].words) return NULL;
    if (out_wc) *out_wc = c->shaders[mod_id].word_count;
    return c->shaders[mod_id].words;
}

uint64_t p_vk_shader_sched_shader_hash(const p_vk_shader_sched_t *c, uint32_t mod_id) {
    if (!c || mod_id == 0u || mod_id >= VK_MAX_SHADERS) return 0ull;
    return c->shaders[mod_id].spv_hash;
}

/* ---------------- Stage Library Cache ---------------- */

static void pin_lib_slots(p_vk_shader_sched_t *c, const uint32_t *slots, uint32_t n, int delta) {
    if (!c || !slots) return;
    int woke = 0;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t s = slots[i];
        if (s < VK_INT_LIB_BASE || s > VK_INT_LIB_MAX) continue;
        uint32_t lo = s & SS_PAGE_MASK;
        if (delta > 0) {
            ss_lib_page_t *pg = ss_ensure_lib_page(c, s);
            if (pg) __atomic_fetch_add(&pg->inflight[lo], 1u, __ATOMIC_ACQ_REL);
        } else {
            ss_lib_page_t *pg = ss_get_lib_page(c, s);
            if (pg && __atomic_fetch_sub(&pg->inflight[lo], 1u, __ATOMIC_ACQ_REL) == 1u) {
                woke = 1;
            }
        }
    }
    if (woke) bs_waitword_wake_all(&c->idle_ww);
}

static void pin_pipe_lib_slots(p_vk_shader_sched_t *c, const vk_pipe_compile_job_t *j, int delta) {
    if (!j || j->cache_only) return;
    uint32_t slots[3] = { j->vs_lib_slot, j->fs_lib_slot, j->mesh_lib_slot };
    pin_lib_slots(c, slots, 3u, delta);
}

static void pin_comp_lib_slot(p_vk_shader_sched_t *c, const vk_comp_compile_job_t *j, int delta) {
    if (!j || j->cache_only) return;
    pin_lib_slots(c, &j->lib_slot, 1u, delta);
}

static uint32_t find_free_lib_slot(const p_vk_shader_sched_t *c) {
    const uint32_t span = VK_INT_LIB_MAX - VK_INT_LIB_BASE + 1u;
    uint32_t start = c->next_lib_slot;
    if (start < VK_INT_LIB_BASE || start > VK_INT_LIB_MAX) start = VK_INT_LIB_BASE;
    for (uint32_t k = 0u; k < span; k++) {
        uint32_t cand = VK_INT_LIB_BASE + ((start - VK_INT_LIB_BASE + k) % span);
        if (cand == c->last_alloc_slot[0] || cand == c->last_alloc_slot[1]) continue;
        const ss_lib_page_t *pg = ss_get_lib_page(c, cand);
        if (!pg || __atomic_load_n(&pg->inflight[cand & SS_PAGE_MASK], __ATOMIC_ACQUIRE) == 0u) {
            return cand;
        }
    }
    return 0u;
}

static int any_lib_slot_free_or_stop_pred(void *ctx) {
    const p_vk_shader_sched_t *c = (const p_vk_shader_sched_t *)ctx;
    if (find_free_lib_slot(c) != 0u) return 1;
    if (__atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE) == 0u) return 1;
    return __atomic_load_n(&c->cp_stop, __ATOMIC_ACQUIRE) ? 1 : 0;
}

uint32_t p_vk_shader_sched_alloc_lib_slot(p_vk_shader_sched_t *c, uint32_t *out_gen) {
    if (!c) { if (out_gen) *out_gen = 1u; return VK_INT_LIB_BASE; }
    uint32_t slot = find_free_lib_slot(c);
    while (slot == 0u && !__atomic_load_n(&c->cp_stop, __ATOMIC_ACQUIRE) &&
           __atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE) > 0u) {
        (void)bs_waitword_wait(&c->idle_ww, any_lib_slot_free_or_stop_pred, c, 100u);
        slot = find_free_lib_slot(c);
    }
    if (slot == 0u) {
        slot = c->next_lib_slot;
        if (slot < VK_INT_LIB_BASE || slot > VK_INT_LIB_MAX) slot = VK_INT_LIB_BASE;
    }
    c->next_lib_slot = (slot < VK_INT_LIB_MAX) ? (slot + 1u) : VK_INT_LIB_BASE;
    c->last_alloc_slot[1] = c->last_alloc_slot[0];
    c->last_alloc_slot[0] = slot;
    uint32_t gen = 1u;
    ss_lib_page_t *pg = ss_ensure_lib_page(c, slot);
    if (pg) {
        uint32_t lo = slot & SS_PAGE_MASK;
        gen = __atomic_add_fetch(&pg->gen[lo], 1u, __ATOMIC_ACQ_REL);
        if (gen == 0u) gen = __atomic_add_fetch(&pg->gen[lo], 1u, __ATOMIC_ACQ_REL);
    }
    if (out_gen) *out_gen = gen;
    return slot;
}

int p_vk_shader_sched_lib_slot_alive(const p_vk_shader_sched_t *c, uint32_t slot, uint32_t gen) {
    if (!c || slot == 0u || slot >= VK_INT_LIB_CAP || gen == 0u) return 0;
    if (slot < VK_INT_LIB_BASE || slot > VK_INT_LIB_MAX) return 1;
    const ss_lib_page_t *pg = ss_get_lib_page(c, slot);
    return (pg && __atomic_load_n(&pg->gen[slot & SS_PAGE_MASK], __ATOMIC_ACQUIRE) == gen) ? 1 : 0;
}

static void stage_lib_cache_rehash(p_vk_shader_sched_t *c) {
    if (!c || !c->stage_lib_cache || c->stage_lib_cache_cap == 0u) return;
    uint32_t old_cap = c->stage_lib_cache_cap;
    uint32_t alive_n = 0u;
    for (uint32_t i = 0u; i < old_cap; i++) {
        const vk_stage_lib_entry_t *e = &c->stage_lib_cache[i];
        if (e->lib_slot >= VK_INT_LIB_BASE && e->lib_slot <= VK_INT_LIB_MAX &&
            p_vk_shader_sched_lib_slot_alive(c, e->lib_slot, e->lib_gen)) {
            alive_n++;
        }
    }
    uint32_t new_cap = old_cap;
    if ((uint64_t)(alive_n + 1u) * 2ull >= (uint64_t)old_cap && old_cap < SS_STAGE_CACHE_MAX_CAP) {
        new_cap = old_cap << 1u;
    }
    vk_stage_lib_entry_t *nt = (vk_stage_lib_entry_t *)bs_mem_host_calloc(c->mem, new_cap, sizeof(*nt));
    if (!nt) return;
    uint32_t mask = new_cap - 1u;
    uint32_t placed = 0u;
    for (uint32_t i = 0u; i < old_cap; i++) {
        const vk_stage_lib_entry_t *e = &c->stage_lib_cache[i];
        if (e->lib_slot < VK_INT_LIB_BASE || e->lib_slot > VK_INT_LIB_MAX ||
            !p_vk_shader_sched_lib_slot_alive(c, e->lib_slot, e->lib_gen)) {
            continue;
        }
        uint32_t base = (uint32_t)(e->key_lo & (uint64_t)mask);
        uint32_t dst  = base;
        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t idx = (base + p) & mask;
            if (nt[idx].lib_slot == 0u) { dst = idx; break; }
        }
        if (nt[dst].lib_slot == 0u) placed++;
        nt[dst] = *e;
    }
    bs_mem_host_free(c->mem, c->stage_lib_cache);
    c->stage_lib_cache      = nt;
    c->stage_lib_cache_cap  = new_cap;
    c->stage_lib_cache_live = placed;
}

int p_vk_shader_sched_stage_lib_lookup_or_alloc(p_vk_shader_sched_t *c, uint64_t lo, uint64_t hi,
                                          uint32_t *out_slot, uint32_t *out_gen) {
    if (!c || !c->stage_lib_cache || c->stage_lib_cache_cap == 0u) return 0;
    if (lo == 0ull && hi == 0ull) lo = 1ull;
    uint32_t mask     = c->stage_lib_cache_cap - 1u;
    uint32_t base     = (uint32_t)(lo & (uint64_t)mask);
    uint32_t free_idx = 0xFFFFFFFFu;
    for (uint32_t p = 0u; p < 16u; p++) {
        uint32_t idx = (base + p) & mask;
        vk_stage_lib_entry_t *e = &c->stage_lib_cache[idx];
        int alive = (e->lib_slot >= VK_INT_LIB_BASE && e->lib_slot <= VK_INT_LIB_MAX &&
                     p_vk_shader_sched_lib_slot_alive(c, e->lib_slot, e->lib_gen));
        if (alive && e->key_lo == lo && e->key_hi == hi) {
            *out_slot = e->lib_slot;
            *out_gen  = e->lib_gen;
            c->lib_cache_hits++;
            return 1;
        }
        if (!alive && free_idx == 0xFFFFFFFFu) {
            free_idx = idx;
        }
    }
    if (free_idx == 0xFFFFFFFFu ||
        ((uint64_t)(c->stage_lib_cache_live + 1u) * 10ull >= (uint64_t)c->stage_lib_cache_cap * 7ull &&
         c->stage_lib_cache_cap < SS_STAGE_CACHE_MAX_CAP)) {
        stage_lib_cache_rehash(c);
        mask     = c->stage_lib_cache_cap - 1u;
        base     = (uint32_t)(lo & (uint64_t)mask);
        free_idx = 0xFFFFFFFFu;
        for (uint32_t p = 0u; p < 16u; p++) {
            uint32_t idx = (base + p) & mask;
            const vk_stage_lib_entry_t *e = &c->stage_lib_cache[idx];
            if (e->lib_slot == 0u || !p_vk_shader_sched_lib_slot_alive(c, e->lib_slot, e->lib_gen)) {
                free_idx = idx;
                break;
            }
        }
    }
    uint32_t lg = 1u;
    uint32_t ls = p_vk_shader_sched_alloc_lib_slot(c, &lg);
    uint32_t dst = (free_idx != 0xFFFFFFFFu) ? free_idx : base;
    if (c->stage_lib_cache[dst].lib_slot == 0u) c->stage_lib_cache_live++;
    c->stage_lib_cache[dst].key_lo   = lo;
    c->stage_lib_cache[dst].key_hi   = hi;
    c->stage_lib_cache[dst].lib_slot = ls;
    c->stage_lib_cache[dst].lib_gen  = lg;
    *out_slot = ls;
    *out_gen  = lg;
    c->lib_cache_misses++;
    return 0;
}

/* ---------------- Compile Fences, Workgroups & Cadence ---------------- */

void p_vk_shader_sched_set_fences(p_vk_shader_sched_t *c, volatile uint32_t *slab, uint32_t count) {
    if (!c) return;
    __atomic_store_n(&c->compile_fences, slab, __ATOMIC_RELEASE);
    __atomic_store_n(&c->compile_fence_count, count, __ATOMIC_RELEASE);
}

void p_vk_shader_sched_signal_fence(p_vk_shader_sched_t *c, uint32_t fence_slot) {
    if (!c || fence_slot == VK_FENCE_NONE) return;
    volatile uint32_t *slab = __atomic_load_n(&c->compile_fences, __ATOMIC_ACQUIRE);
    uint32_t cnt = __atomic_load_n(&c->compile_fence_count, __ATOMIC_ACQUIRE);
    if (slab && fence_slot < cnt) {
        __atomic_store_n(&slab[fence_slot], 1u, __ATOMIC_RELEASE);
    }
}

void p_vk_shader_sched_set_cs_wg(p_vk_shader_sched_t *c, uint32_t pso_slot, uint32_t pso_gen, const uint32_t wg[3]) {
    if (!c || pso_slot >= SS_MAX_SLOTS || !wg) return;
    ss_cs_wg_page_t *pg = ss_ensure_wg_page(c, pso_slot);
    if (!pg) return;
    uint32_t lo = pso_slot & SS_PAGE_MASK;
    __atomic_store_n(&pg->gen[lo], pso_gen, __ATOMIC_RELEASE);
    __atomic_store_n(&pg->wg[lo][0], wg[0], __ATOMIC_RELEASE);
    __atomic_store_n(&pg->wg[lo][1], wg[1], __ATOMIC_RELEASE);
    __atomic_store_n(&pg->wg[lo][2], wg[2], __ATOMIC_RELEASE);
}

void p_vk_shader_sched_get_cs_wg(const p_vk_shader_sched_t *c, uint32_t pso_slot, uint32_t out_wg[3]) {
    if (!out_wg) return;
    const ss_cs_wg_page_t *pg = ss_get_wg_page(c, pso_slot);
    if (!pg) { out_wg[0] = out_wg[1] = out_wg[2] = 0u; return; }
    uint32_t lo = pso_slot & SS_PAGE_MASK;
    out_wg[0] = __atomic_load_n(&pg->wg[lo][0], __ATOMIC_ACQUIRE);
    out_wg[1] = __atomic_load_n(&pg->wg[lo][1], __ATOMIC_ACQUIRE);
    out_wg[2] = __atomic_load_n(&pg->wg[lo][2], __ATOMIC_ACQUIRE);
}

uint32_t p_vk_shader_sched_inflight(const p_vk_shader_sched_t *c) {
    return c ? __atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE) : 0u;
}

typedef struct idle_progress_ctx {
    const p_vk_shader_sched_t *c;
    uint32_t             prev_inf;
} idle_progress_ctx_t;

static int idle_progress_pred(void *ctx) {
    const idle_progress_ctx_t *p = (const idle_progress_ctx_t *)ctx;
    uint32_t cur = __atomic_load_n(&p->c->cp_inflight, __ATOMIC_ACQUIRE);
    if (cur == 0u || cur != p->prev_inf) return 1;
    return __atomic_load_n(&p->c->cp_stop, __ATOMIC_ACQUIRE) ? 1 : 0;
}

void p_vk_shader_sched_wait_idle(p_vk_shader_sched_t *c) {
    if (!c) return;
    uint32_t prev_inf = __atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE);
    if (prev_inf == 0u) return;
    uint64_t t0_ns = bs_forge_now_ns();
    const uint64_t kMaxTotalNs = 120000ull * 1000000ull;
    while (prev_inf > 0u && !__atomic_load_n(&c->cp_stop, __ATOMIC_ACQUIRE)) {
        uint64_t now_ns = bs_forge_now_ns();
        if (now_ns - t0_ns >= kMaxTotalNs) break;
        uint64_t rem_ms = (kMaxTotalNs - (now_ns - t0_ns)) / 1000000ull;
        uint32_t slice_ms = (rem_ms < 15000ull) ? (uint32_t)(rem_ms ? rem_ms : 1ull) : 15000u;
        idle_progress_ctx_t pctx = { c, prev_inf };
        int wrc = bs_waitword_wait(&c->idle_ww, idle_progress_pred, &pctx, slice_ms);
        uint32_t cur_inf = __atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE);
        if (cur_inf == 0u) break;
        if (wrc == BS_FUTEX_TIMEOUT && cur_inf == prev_inf) break;
        prev_inf = cur_inf;
    }
}

typedef struct pcache_sig_wait_ctx {
    const p_vk_shader_sched_t *c;
    uint64_t             sig;
} pcache_sig_wait_ctx_t;

static int pcache_sig_or_idle_pred(void *ctx) {
    const pcache_sig_wait_ctx_t *p = (const pcache_sig_wait_ctx_t *)ctx;
    if (p->c->deps.pcache && p_vk_disk_cache_sig_has(p->c->deps.pcache, p->sig)) return 1;
    if (__atomic_load_n(&p->c->cp_inflight, __ATOMIC_ACQUIRE) == 0u) return 1;
    return __atomic_load_n(&p->c->cp_stop, __ATOMIC_ACQUIRE) ? 1 : 0;
}

int p_vk_shader_sched_wait_pcache_sig(p_vk_shader_sched_t *c, uint64_t sig, uint32_t timeout_ms) {
    if (!c || !c->deps.pcache || sig == 0ull) return 0;
    if (p_vk_disk_cache_sig_has(c->deps.pcache, sig)) return 1;
    if (__atomic_load_n(&c->cp_inflight, __ATOMIC_ACQUIRE) == 0u) {
        return p_vk_disk_cache_sig_has(c->deps.pcache, sig);
    }
    pcache_sig_wait_ctx_t pctx = { c, sig };
    (void)bs_waitword_wait(&c->idle_ww, pcache_sig_or_idle_pred, &pctx, timeout_ms);
    return p_vk_disk_cache_sig_has(c->deps.pcache, sig);
}

void p_vk_shader_sched_on_present_cadence(p_vk_shader_sched_t *c) {
    if (!c) return;
    uint64_t now_ns = bs_forge_now_ns();
    if (c->cp_last_present_ns != 0ull && now_ns > c->cp_last_present_ns &&
        (now_ns - c->cp_last_present_ns) <= 60000000ull) {
        if (c->cp_fast_flip_streak < 16u) c->cp_fast_flip_streak++;
    } else {
        c->cp_fast_flip_streak = 0u;
    }
    c->cp_last_present_ns = now_ns;
    uint32_t infl = __atomic_load_n(&c->cp_inflight, __ATOMIC_RELAXED);
    uint32_t want_gp = (c->cp_fast_flip_streak >= 8u && infl <= 16u) ? 1u : 0u;
    uint32_t prev_gp = __atomic_exchange_n(&c->cp_gameplay_mode, want_gp, __ATOMIC_RELEASE);
    if (prev_gp && !want_gp && c->cp_sync_ready && __atomic_load_n(&c->cp_started, __ATOMIC_ACQUIRE)) {
        bs_lock_lock(&c->cp_mtx);
        __atomic_store_n(&c->cp_work_avail, 1u, __ATOMIC_RELEASE);
        bs_lock_unlock(&c->cp_mtx);
        bs_waitword_wake_all(&c->work_ww);
    }
}

/* ---------------- Multi-Tier Compile Worker Pool ---------------- */

static uint32_t cp_active_large_total_locked(const p_vk_shader_sched_t *c) {
    return c->cp_active_large[0] + c->cp_active_large[1] + c->cp_active_large[2];
}

static int cp_can_run_work_locked(const p_vk_shader_sched_t *c) {
    if (c->cp_urgent_head != NULL || c->cp_small_head != NULL) return 1;
    uint32_t gp = __atomic_load_n(&c->cp_gameplay_mode, __ATOMIC_ACQUIRE);
    uint32_t act = cp_active_large_total_locked(c);
    for (int qi = 0; qi < 3; qi++) {
        if (c->cp_large_head[qi] != NULL &&
            !cp_large_throttled(gp, act, c->cp_large_head[qi]->is_comp)) {
            return 1;
        }
    }
    return 0;
}

static int cp_work_or_stop_pred(void *p) {
    const p_vk_shader_sched_t *c = (const p_vk_shader_sched_t *)p;
    return (__atomic_load_n(&c->cp_work_avail, __ATOMIC_ACQUIRE) != 0u ||
            __atomic_load_n(&c->cp_stop, __ATOMIC_ACQUIRE) != 0) ? 1 : 0;
}

static vk_compile_task_t *cp_pop_queue_locked(p_vk_shader_sched_t *c, int tier, int allow_q2_overcap) {
    if (tier == -2) {
        vk_compile_task_t *t = c->cp_urgent_head;
        if (!t) return NULL;
        c->cp_urgent_head = t->next;
        if (!c->cp_urgent_head) c->cp_urgent_tail = NULL;
        t->next = NULL;
        return t;
    }
    if (tier < 0) {
        vk_compile_task_t *t = c->cp_small_head;
        if (!t) return NULL;
        c->cp_small_head = t->next;
        if (!c->cp_small_head) c->cp_small_tail = NULL;
        t->next = NULL;
        return t;
    }
    vk_compile_task_t *t = c->cp_large_head[tier];
    if (!t) return NULL;
    if (cp_large_throttled(__atomic_load_n(&c->cp_gameplay_mode, __ATOMIC_ACQUIRE),
                           cp_active_large_total_locked(c), t->is_comp)) {
        return NULL;
    }
    if (tier == 2 && !allow_q2_overcap && c->cp_active_large[2] >= 4u &&
        (c->cp_small_head != NULL || c->cp_large_head[0] != NULL || c->cp_large_head[1] != NULL)) {
        return NULL;
    }
    c->cp_large_head[tier] = t->next;
    if (!c->cp_large_head[tier]) c->cp_large_tail[tier] = NULL;
    t->next = NULL;
    c->cp_active_large[tier]++;
    return t;
}

void p_vk_shader_sched_boost_pso(p_vk_shader_sched_t *c, int is_comp, uint32_t pso_slot) {
    if (!c || pso_slot == 0u) return;
    int woke_gp = (__atomic_exchange_n(&c->cp_gameplay_mode, 0u, __ATOMIC_RELEASE) != 0u) ? 1 : 0;
    if (!c->cp_sync_ready || !__atomic_load_n(&c->cp_started, __ATOMIC_ACQUIRE)) return;
    bs_lock_lock(&c->cp_mtx);
    vk_compile_task_t **heads[4] = { &c->cp_small_head, &c->cp_large_head[0], &c->cp_large_head[1], &c->cp_large_head[2] };
    vk_compile_task_t **tails[4] = { &c->cp_small_tail, &c->cp_large_tail[0], &c->cp_large_tail[1], &c->cp_large_tail[2] };
    int promoted = 0;
    for (int qi = 0; qi < 4 && !promoted; qi++) {
        vk_compile_task_t *prev = NULL, *cur = *heads[qi];
        while (cur) {
            uint32_t slot = cur->is_comp ? cur->comp_job.pso_slot : cur->pipe_job.pso_slot;
            if (cur->is_comp == is_comp && slot == pso_slot) {
                if (prev) prev->next = cur->next;
                else      *heads[qi] = cur->next;
                if (*tails[qi] == cur) *tails[qi] = prev;
                cur->next = NULL;
                if (c->cp_urgent_tail) c->cp_urgent_tail->next = cur;
                else                   c->cp_urgent_head = cur;
                c->cp_urgent_tail = cur;
                __atomic_fetch_add(&c->cp_urgent_boosts, 1u, __ATOMIC_RELAXED);
                promoted = 1;
                break;
            }
            prev = cur;
            cur  = cur->next;
        }
    }
    int wake = (promoted || (woke_gp && cp_can_run_work_locked(c))) ? 1 : 0;
    if (wake) __atomic_store_n(&c->cp_work_avail, 1u, __ATOMIC_RELEASE);
    bs_lock_unlock(&c->cp_mtx);
    if (wake) bs_waitword_wake_all(&c->work_ww);
}

static void execute_compile_task(p_vk_shader_sched_t *c, vk_compile_task_t *t) {
    p_vk_stage_runner_env_t env = build_stage_env(c);
    uint32_t fslot = t->is_comp ? t->comp_job.fence_slot : t->pipe_job.fence_slot;
    uint64_t ct0   = bs_nibbler_station_begin(c->deps.nibbler);
    const char *csym = "p_vk_stage_runner_run_gfx_pipe";
    uint32_t pslot = t->is_comp ? t->comp_job.pso_slot : t->pipe_job.pso_slot;
    uint32_t pgen  = t->is_comp ? t->comp_job.pso_gen  : t->pipe_job.pso_gen;
    if (t->is_comp) {
        csym = "p_vk_stage_runner_run_comp_pipe";
        p_vk_stage_runner_run_comp_pipe(&env, &t->comp_job, t->cs_words, t->cs_wc);
    } else if (t->pipe_job.is_tess) {
        csym = "p_vk_stage_runner_run_tess_pipe";
        p_vk_stage_runner_run_tess_pipe(&env, &t->pipe_job, t->vs_words, t->vs_wc,
                                   t->tcs_words, t->tcs_wc, t->tes_words, t->tes_wc,
                                   t->gs_words, t->gs_wc, t->fs_words, t->fs_wc);
    } else if (t->pipe_job.is_gs) {
        csym = "p_vk_stage_runner_run_gs_pipe";
        p_vk_stage_runner_run_gs_pipe(&env, &t->pipe_job, t->vs_words, t->vs_wc,
                                 t->gs_words, t->gs_wc, t->fs_words, t->fs_wc);
    } else if (t->pipe_job.is_mesh) {
        csym = "p_vk_stage_runner_run_mesh_pipe";
        p_vk_stage_runner_run_mesh_pipe(&env, &t->pipe_job, t->task_words, t->task_wc,
                                   t->mesh_words, t->mesh_wc, t->fs_words, t->fs_wc);
    } else {
        double pt0 = c->deps.cfg.compile_timing ? p_vk_stage_runner_timing_ms() : 0.0;
        p_vk_stage_runner_run_gfx_pipe(&env, &t->pipe_job, t->vs_words, t->vs_wc, t->fs_words, t->fs_wc);
        if (c->deps.cfg.compile_timing) {
            bs_nibbler_fault(c->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "forge_time_pipe_job",
                             __func__, t->pipe_job.pso_slot, (uint32_t)t->pipe_job.cache_only,
                             BS_NIB_FMT_U32, "ms", (uint32_t)(p_vk_stage_runner_timing_ms() - pt0));
        }
    }
    bs_nibbler_station_end(c->deps.nibbler, "subsys.vk", "vk_shader_compile", 4000u, ct0, pslot, pgen, csym);
    if (t->is_comp) {
        pin_comp_lib_slot(c, &t->comp_job, -1);
    } else {
        pin_pipe_lib_slots(c, &t->pipe_job, -1);
    }
    p_vk_shader_sched_signal_fence(c, fslot);
    compile_task_free(c->mem, t);
}

static void cp_worker_main(void *arg) {
    vk_cp_worker_arg_t *wa = (vk_cp_worker_arg_t *)arg;
    p_vk_shader_sched_t *c = wa->c;
    uint32_t wid = wa->wid;
    bs_os_qos_t cur_qos = BS_OS_QOS_USER_INITIATED;
    bs_os_thread_set_qos(cur_qos, 0);
    uint32_t small_lane_cnt = (c->cp_nworkers >= 6u) ? (c->cp_nworkers / 3u) : 1u;
    int home_tier = (wid < small_lane_cnt) ? -1 : (int)((wid - small_lane_cnt) % 3u);

    for (;;) {
        bs_lock_lock(&c->cp_mtx);
        while (!cp_can_run_work_locked(c) && !__atomic_load_n(&c->cp_stop, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&c->cp_work_avail, 0u, __ATOMIC_RELEASE);
            bs_lock_unlock(&c->cp_mtx);
            (void)bs_waitword_wait(&c->work_ww, cp_work_or_stop_pred, c, BS_FUTEX_INFINITE);
            bs_lock_lock(&c->cp_mtx);
        }
        if (__atomic_load_n(&c->cp_stop, __ATOMIC_ACQUIRE)) {
            bs_lock_unlock(&c->cp_mtx);
            return;
        }
        int popped_tier = -1, is_urgent = 0;
        vk_compile_task_t *t = cp_pop_queue_locked(c, -2, 1);
        if (t) {
            popped_tier = -2;
            is_urgent   = 1;
        } else {
            t = cp_pop_queue_locked(c, home_tier, 0);
            if (t) {
                popped_tier = home_tier;
            } else {
                static constexpr int kStealOrder[4] = { -1, 0, 1, 2 };
                for (int si = 0; si < 4 && !t; si++) {
                    if (kStealOrder[si] == home_tier) continue;
                    t = cp_pop_queue_locked(c, kStealOrder[si], 0);
                    if (t) popped_tier = kStealOrder[si];
                }
                if (!t) {
                    t = cp_pop_queue_locked(c, 2, 1);
                    if (t) popped_tier = 2;
                }
            }
        }
        int gp_now = (!is_urgent && popped_tier >= 0 &&
                      __atomic_load_n(&c->cp_gameplay_mode, __ATOMIC_RELAXED) != 0u);
        bs_lock_unlock(&c->cp_mtx);
        if (!t) continue;

        bs_os_qos_t want_qos = gp_now ? BS_OS_QOS_UTILITY : BS_OS_QOS_USER_INITIATED;
        if (want_qos != cur_qos) {
            bs_os_thread_set_qos(want_qos, 0);
            cur_qos = want_qos;
        }
        execute_compile_task(c, t);
        if (popped_tier >= 0) {
            bs_lock_lock(&c->cp_mtx);
            if (c->cp_active_large[popped_tier] > 0u) c->cp_active_large[popped_tier]--;
            int more = cp_can_run_work_locked(c);
            __atomic_store_n(&c->cp_work_avail, (uint32_t)more, __ATOMIC_RELEASE);
            bs_lock_unlock(&c->cp_mtx);
            if (more) bs_waitword_wake_all(&c->work_ww);
        }
        cp_inflight_dec(c);
    }
}

static int cp_ensure(p_vk_shader_sched_t *c) {
    if (!c || !c->cp_sync_ready) return -1;
    if (__atomic_load_n(&c->cp_started, __ATOMIC_ACQUIRE) != 0) {
        return (__atomic_load_n(&c->cp_nworkers, __ATOMIC_ACQUIRE) > 0u) ? 0 : -1;
    }
    bs_lock_lock(&c->cp_mtx);
    if (c->cp_started) {
        int rc = (c->cp_nworkers > 0u) ? 0 : -1;
        bs_lock_unlock(&c->cp_mtx);
        return rc;
    }
    uint32_t non_eff = 0u, nw = 0u;
    if (c->deps.temper_svc && c->deps.temper_svc->vt && c->deps.temper_svc->vt->recommend_workers) nw = c->deps.temper_svc->vt->recommend_workers(c->deps.temper_svc->temper, 0u);
    else { bs_forge_cpu_topology(&non_eff, NULL); nw = (non_eff > 1u) ? (non_eff - 1u) : 1u; }
    if (nw > BS_FORGE_MAX_WORKERS) nw = BS_FORGE_MAX_WORKERS;
    uint32_t claimed = 0u;
    if (c->deps.claim_workers) {
        claimed = c->deps.claim_workers(c->deps.host_ctx, nw);
        nw = claimed;
    }
    if (nw == 0u) {
        __atomic_store_n(&c->cp_nworkers, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&c->cp_started, 1, __ATOMIC_RELEASE);
        bs_lock_unlock(&c->cp_mtx);
        return -1;
    }
    c->cp_stop = 0;
    c->cp_nworkers = nw;
    bs_mem_zero(c->mem, c->cp_active_large, sizeof(c->cp_active_large));
    uint32_t created = 0u;
    for (uint32_t i = 0u; i < nw; i++) {
        c->cp_wargs[created].c   = c;
        c->cp_wargs[created].wid = created;
        c->cp_threads[created] = bs_os_thread_spawn(cp_worker_main, &c->cp_wargs[created]);
        if (c->cp_threads[created]) {
            created++;
        }
    }
    if (claimed > created && c->deps.release_workers) {
        c->deps.release_workers(c->deps.host_ctx, claimed - created);
    }
    c->cp_claimed = (claimed > 0u) ? created : 0u;
    __atomic_store_n(&c->cp_nworkers, created, __ATOMIC_RELEASE);
    __atomic_store_n(&c->cp_started, 1, __ATOMIC_RELEASE);
    bs_lock_unlock(&c->cp_mtx);
    return (created > 0u) ? 0 : -1;
}

static int cp_enqueue(p_vk_shader_sched_t *c, vk_compile_task_t *t) {
    if (c->deps.cfg.compile_timing && !t->is_comp) {
        bs_nibbler_fault(c->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "forge_time_enqueue",
                         __func__, t->pipe_job.pso_slot, (uint32_t)t->pipe_job.cache_only,
                         BS_NIB_FMT_U32, "ms", (uint32_t)p_vk_stage_runner_timing_ms());
    }
    if (cp_ensure(c) != 0) {
        execute_compile_task(c, t);
        cp_inflight_dec(c);
        return BS_FORGE_OK;
    }
    bs_lock_lock(&c->cp_mtx);
    t->next = NULL;
    int woke_gp = 0;
    if (!t->is_comp && t->pipe_job.urgent) {
        if (c->cp_urgent_tail) c->cp_urgent_tail->next = t;
        else                   c->cp_urgent_head = t;
        c->cp_urgent_tail = t;
        __atomic_fetch_add(&c->cp_urgent_boosts, 1u, __ATOMIC_RELAXED);
        if (__atomic_exchange_n(&c->cp_gameplay_mode, 0u, __ATOMIC_RELEASE) != 0u) woke_gp = 1;
    } else if (t->est_words < 12000u) {
        if (c->cp_small_tail) c->cp_small_tail->next = t;
        else                  c->cp_small_head = t;
        c->cp_small_tail = t;
    } else {
        uint32_t lq = (t->est_words < 32000u) ? 0u : (t->est_words < 96000u) ? 1u : 2u;
        if (t->is_comp && t->comp_job.compile_cs) {
            vk_compile_task_t **pp = &c->cp_large_head[lq];
            while (*pp && cp_skip_existing_for_comp((*pp)->is_comp, (*pp)->comp_job.compile_cs,
                                                    (*pp)->est_words, t->est_words)) {
                pp = &(*pp)->next;
            }
            t->next = *pp;
            *pp = t;
            if (!t->next) c->cp_large_tail[lq] = t;
        } else {
            if (c->cp_large_tail[lq]) c->cp_large_tail[lq]->next = t;
            else                      c->cp_large_head[lq] = t;
            c->cp_large_tail[lq] = t;
        }
    }
    if (__atomic_load_n(&c->cp_inflight, __ATOMIC_RELAXED) > 16u &&
        __atomic_exchange_n(&c->cp_gameplay_mode, 0u, __ATOMIC_RELEASE) != 0u) woke_gp = 1;
    int avail = cp_can_run_work_locked(c);
    if (avail) __atomic_store_n(&c->cp_work_avail, 1u, __ATOMIC_RELEASE);
    bs_lock_unlock(&c->cp_mtx);
    if (avail) {
        if (woke_gp) bs_waitword_wake_all(&c->work_ww);
        else         bs_waitword_wake_one(&c->work_ww);
    }
    return BS_FORGE_OK;
}

/* ---------------- Shader Pinning, Job Submission & Async Handling ---------------- */

static void pin_pipe_shaders(p_vk_shader_sched_t *c, const vk_pipe_compile_job_t *j, int delta) {
    uint32_t ids[7] = { j->vs_mod_id, j->fs_mod_id, j->tcs_mod_id, j->tes_mod_id,
                        j->task_mod_id, j->mesh_mod_id, j->gs_mod_id };
    int woke_any = 0;
    for (int k = 0; k < 7; k++) {
        if (ids[k] > 0u && ids[k] < VK_MAX_SHADERS) {
            if (delta > 0) {
                __atomic_fetch_add(&c->shaders[ids[k]].pending_copy, 1u, __ATOMIC_ACQ_REL);
            } else if (__atomic_fetch_sub(&c->shaders[ids[k]].pending_copy, 1u, __ATOMIC_ACQ_REL) == 1u) {
                woke_any = 1;
            }
        }
    }
    if (woke_any) bs_waitword_wake_all(&c->shader_ww);
}

static void pin_comp_shader(p_vk_shader_sched_t *c, const vk_comp_compile_job_t *j, int delta) {
    if (j->cs_mod_id == 0u || j->cs_mod_id >= VK_MAX_SHADERS) return;
    if (delta > 0) __atomic_fetch_add(&c->shaders[j->cs_mod_id].pending_copy, 1u, __ATOMIC_ACQ_REL);
    else if (__atomic_fetch_sub(&c->shaders[j->cs_mod_id].pending_copy, 1u, __ATOMIC_ACQ_REL) == 1u) bs_waitword_wake_all(&c->shader_ww);
}

static int shader_mod_ready(const p_vk_shader_sched_t *c, uint32_t mod_id) {
    if (!c || mod_id == 0u || mod_id >= VK_MAX_SHADERS) return 0;
    return (__atomic_load_n(&c->shaders[mod_id].ready, __ATOMIC_ACQUIRE) != 0u &&
            c->shaders[mod_id].words != NULL && c->shaders[mod_id].word_count > 0u) ? 1 : 0;
}

static int copy_shader_words(const p_vk_shader_sched_t *c, uint32_t mod_id, uint32_t **out_buf, uint32_t *out_wc) {
    if (mod_id == 0u) return 1;
    if (!shader_mod_ready(c, mod_id)) return 0;
    uint32_t wc = c->shaders[mod_id].word_count;
    uint32_t *buf = (uint32_t *)bs_mem_host_alloc(c->mem, (uint64_t)wc * sizeof(uint32_t), 16u);
    if (!buf) return 0;
    bs_mem_copy(c->mem, buf, (uint64_t)wc * sizeof(uint32_t), c->shaders[mod_id].words, (uint64_t)wc * sizeof(uint32_t));
    *out_buf = buf; *out_wc = wc;
    return 1;
}

int p_vk_shader_sched_submit_pipe_job(p_vk_shader_sched_t *c, const vk_pipe_compile_job_t *job) {
    if (!c || !job || !c->deps.submit_async) return BS_FORGE_ERR_INVALID;
    pin_pipe_shaders(c, job, +1); pin_pipe_lib_slots(c, job, +1);
    __atomic_fetch_add(&c->cp_inflight, 1u, __ATOMIC_ACQ_REL);
    int rc = c->deps.submit_async(c->deps.host_ctx, c->deps.subsys_id, c->deps.job_kind_pipe, job, (uint32_t)sizeof(*job));
    if (rc != BS_FORGE_OK) { cp_inflight_dec(c); pin_pipe_lib_slots(c, job, -1); pin_pipe_shaders(c, job, -1); }
    return rc;
}

int p_vk_shader_sched_submit_comp_job(p_vk_shader_sched_t *c, const vk_comp_compile_job_t *job) {
    if (!c || !job || !c->deps.submit_async) return BS_FORGE_ERR_INVALID;
    if (job->compile_cs && !shader_mod_ready(c, job->cs_mod_id)) {
        p_vk_shader_sched_signal_fence(c, job->fence_slot); return BS_FORGE_ERR_INVALID;
    }
    pin_comp_shader(c, job, +1); pin_comp_lib_slot(c, job, +1);
    __atomic_fetch_add(&c->cp_inflight, 1u, __ATOMIC_ACQ_REL);
    int rc = c->deps.submit_async(c->deps.host_ctx, c->deps.subsys_id, c->deps.job_kind_comp, job, (uint32_t)sizeof(*job));
    if (rc != BS_FORGE_OK) { cp_inflight_dec(c); pin_comp_lib_slot(c, job, -1); pin_comp_shader(c, job, -1); }
    return rc;
}

int p_vk_shader_sched_on_async_pipe_job(p_vk_shader_sched_t *c, const vk_pipe_compile_job_t *job) {
    if (!c || !job) return BS_FORGE_ERR_INVALID;
    if (!(job->is_mesh ? shader_mod_ready(c, job->mesh_mod_id) : shader_mod_ready(c, job->vs_mod_id))) {
        pin_pipe_lib_slots(c, job, -1); pin_pipe_shaders(c, job, -1);
        p_vk_shader_sched_signal_fence(c, job->fence_slot); cp_inflight_dec(c);
        return BS_FORGE_ERR_INVALID;
    }
    vk_compile_task_t *t = (vk_compile_task_t *)bs_mem_host_calloc(c->mem, 1u, sizeof(*t));
    if (!t) {
        pin_pipe_lib_slots(c, job, -1); pin_pipe_shaders(c, job, -1);
        p_vk_shader_sched_signal_fence(c, job->fence_slot); cp_inflight_dec(c);
        return BS_FORGE_ERR_NOMEM;
    }
    t->is_comp = 0;
    (void)bs_mem_copy(c->mem, &t->pipe_job, sizeof(t->pipe_job), job, sizeof(*job));
    int ok = !job->is_mesh ? copy_shader_words(c, job->vs_mod_id, &t->vs_words, &t->vs_wc)
                           : (copy_shader_words(c, job->mesh_mod_id, &t->mesh_words, &t->mesh_wc) &&
                              copy_shader_words(c, job->task_mod_id, &t->task_words, &t->task_wc));
    if (ok) ok = copy_shader_words(c, job->fs_mod_id,  &t->fs_words,  &t->fs_wc);
    if (ok) ok = copy_shader_words(c, job->tcs_mod_id, &t->tcs_words, &t->tcs_wc);
    if (ok) ok = copy_shader_words(c, job->tes_mod_id, &t->tes_words, &t->tes_wc);
    if (ok) ok = copy_shader_words(c, job->gs_mod_id,  &t->gs_words,  &t->gs_wc);
    pin_pipe_shaders(c, job, -1);
    if (!ok) {
        pin_pipe_lib_slots(c, job, -1); compile_task_free(c->mem, t);
        p_vk_shader_sched_signal_fence(c, job->fence_slot); cp_inflight_dec(c);
        return BS_FORGE_ERR_NOMEM;
    }
    t->est_words = t->vs_wc + t->tcs_wc + t->tes_wc + t->gs_wc + t->task_wc + t->mesh_wc + t->fs_wc;
    return cp_enqueue(c, t);
}

int p_vk_shader_sched_on_async_comp_job(p_vk_shader_sched_t *c, const vk_comp_compile_job_t *job) {
    if (!c || !job) return BS_FORGE_ERR_INVALID;
    if (job->compile_cs && !shader_mod_ready(c, job->cs_mod_id)) {
        pin_comp_lib_slot(c, job, -1); pin_comp_shader(c, job, -1);
        p_vk_shader_sched_signal_fence(c, job->fence_slot); cp_inflight_dec(c);
        return BS_FORGE_ERR_INVALID;
    }
    vk_compile_task_t *t = (vk_compile_task_t *)bs_mem_host_calloc(c->mem, 1u, sizeof(*t));
    if (!t) {
        pin_comp_lib_slot(c, job, -1); pin_comp_shader(c, job, -1);
        p_vk_shader_sched_signal_fence(c, job->fence_slot); cp_inflight_dec(c);
        return BS_FORGE_ERR_NOMEM;
    }
    t->is_comp = 1;
    (void)bs_mem_copy(c->mem, &t->comp_job, sizeof(t->comp_job), job, sizeof(*job));
    int ok = job->compile_cs ? copy_shader_words(c, job->cs_mod_id, &t->cs_words, &t->cs_wc) : 1;
    t->est_words = (job->cs_mod_id > 0u && job->cs_mod_id < VK_MAX_SHADERS) ? c->shaders[job->cs_mod_id].word_count : t->cs_wc;
    pin_comp_shader(c, job, -1);
    if (!ok) {
        pin_comp_lib_slot(c, job, -1); compile_task_free(c->mem, t);
        p_vk_shader_sched_signal_fence(c, job->fence_slot); cp_inflight_dec(c);
        return BS_FORGE_ERR_NOMEM;
    }
    return cp_enqueue(c, t);
}

int p_vk_shader_sched_run_blit_pipe(p_vk_shader_sched_t *c, const vk_internal_pso_job_t *j) {
    if (!c || !j) return BS_FORGE_ERR_INVALID;
    p_vk_stage_runner_env_t env = build_stage_env(c); return p_vk_stage_runner_run_blit_pipe(&env, j);
}
int p_vk_shader_sched_run_clear_pipe(p_vk_shader_sched_t *c, const vk_internal_pso_job_t *j) {
    if (!c || !j) return BS_FORGE_ERR_INVALID;
    p_vk_stage_runner_env_t env = build_stage_env(c); return p_vk_stage_runner_run_clear_pipe(&env, j);
}
int p_vk_shader_sched_run_standin_pipe(p_vk_shader_sched_t *c, const vk_standin_pso_job_t *j) {
    if (!c || !j) return BS_FORGE_ERR_INVALID;
    p_vk_stage_runner_env_t env = build_stage_env(c); return p_vk_stage_runner_run_standin_pipe(&env, j);
}
int p_vk_shader_sched_emit_util_lib(p_vk_shader_sched_t *c, uint32_t util_kind, uint32_t lib_slot, uint32_t msl_ver, int try_air) {
    if (!c) return BS_FORGE_ERR_INVALID;
    p_vk_stage_runner_env_t env = build_stage_env(c); return p_vk_stage_runner_emit_util_lib(&env, util_kind, lib_slot, msl_ver, try_air);
}

int p_vk_shader_sched_boot_util_cpso(p_vk_shader_sched_t *c, uint32_t util_kind, uint32_t lib_slot,
                                     uint32_t cpso_slot, const char *cs_entry, int try_air) {
    if (!c || !cs_entry || !c->deps.pipes) return BS_FORGE_ERR_INVALID;
    if (util_kind != 0u) (void)p_vk_shader_sched_emit_util_lib(c, util_kind, lib_slot, 24u, try_air);
    bs_core_compute_pso_desc_t cpso = {0};
    cpso.slot = cpso_slot; cpso.gen = 1u; cpso.lib_slot = lib_slot; cpso.lib_gen = 1u;
    snprintf(cpso.cs_entry, sizeof(cpso.cs_entry), "%s", cs_entry);
    int rc = p_vk_kit_pipe_submit_cpso(c->deps.pipes, &cpso, NULL, 0u);
    if (rc == BS_FORGE_OK && cpso_slot >= P_VK_SLOT_CPSO_INT_BASE && cpso_slot <= P_VK_SLOT_CPSO_INT_MAX) {
        uint32_t bit = cpso_slot - P_VK_SLOT_CPSO_INT_BASE;
        if (bit < 32u) __atomic_fetch_or(&c->util_cpso_mask, 1u << bit, __ATOMIC_RELEASE);
    }
    return rc;
}

int p_vk_shader_sched_scan_rt_stage(p_vk_shader_sched_t *c, uint32_t mod_id, uint32_t stage,
                                    const char *entry_name, p_vk_kit_spirv_rt_stage_info_t *out) {
    if (!c || !out) return 0;
    uint32_t *words = NULL, wc = 0u;
    if (!copy_shader_words(c, mod_id, &words, &wc) || !words || wc == 0u) {
        bs_mem_host_free(c->mem, words);
        return p_vk_kit_spirv_scan_rt_stage(NULL, 0u, stage, entry_name, out);
    }
    int ok = p_vk_kit_spirv_scan_rt_stage(words, wc, stage, entry_name, out);
    bs_mem_host_free(c->mem, words);
    return ok;
}

static void ss_bump_lib_gen_on_fail(p_vk_shader_sched_t *c, uint32_t lib_slot) {
    ss_lib_page_t *pg = ss_get_lib_page(c, lib_slot);
    if (pg) __atomic_fetch_add(&pg->gen[lib_slot & SS_PAGE_MASK], 1u, __ATOMIC_RELEASE);
}

int p_vk_shader_sched_run_rt_stage(p_vk_shader_sched_t *c, const vk_rt_stage_compile_req_t *req,
                                   uint32_t *out_lib_slot, uint32_t *out_lib_gen) {
    if (!c || !req || !out_lib_slot || !out_lib_gen ||
        req->stage < BS_SMELTER_STAGE_RGEN || req->stage > BS_SMELTER_STAGE_RCALL) return BS_FORGE_ERR_INVALID;
    uint32_t *words = NULL, wc = 0u;
    if (!copy_shader_words(c, req->mod_id, &words, &wc) || !words || wc == 0u) {
        bs_mem_host_free(c->mem, words); return BS_FORGE_ERR_INVALID;
    }
    uint64_t klo = BS_HASH_FNV64_SEED, khi = 0x5254535447455631ull;
    bs_hash128_u64(&klo, &khi, req->stage);
    bs_hash128_u64(&klo, &khi, p_vk_stage_runner_spv_hash_words(words, wc));
    bs_hash128_u64(&klo, &khi, ((uint64_t)req->argbuf_set_mask << 32) | req->robust_flags);
    bs_hash128_u64(&klo, &khi, ((uint64_t)req->rt_ctx_need_mask << 32) | req->rt_pipe_hints);
    if (req->entry_name[0] != '\0') bs_hash128_bytes(&klo, &khi, req->entry_name, strlen(req->entry_name) + 1u);
    if (req->spec_count > 0u) bs_hash128_bytes(&klo, &khi, req->specs, (uint64_t)((req->spec_count <= P_VK_BIND_MAX_SPECS) ? req->spec_count : P_VK_BIND_MAX_SPECS) * sizeof(req->specs[0]));
    if (req->bind_map_count > 0u && req->bind_map) bs_hash128_bytes(&klo, &khi, req->bind_map, (uint64_t)req->bind_map_count * sizeof(req->bind_map[0]));
    uint32_t lib_slot = 0u, lib_gen = 0u;
    int rc = BS_FORGE_OK;
    if (!p_vk_shader_sched_stage_lib_lookup_or_alloc(c, klo, khi, &lib_slot, &lib_gen)) {
        p_vk_stage_runner_env_t env = build_stage_env(c);
        rc = p_vk_stage_runner_run_rt_stage(&env, req, words, wc, lib_slot, lib_gen);
        if (rc != BS_FORGE_OK) ss_bump_lib_gen_on_fail(c, lib_slot);
    }
    bs_mem_host_free(c->mem, words);
    if (rc != BS_FORGE_OK) return rc;
    *out_lib_slot = lib_slot; *out_lib_gen = lib_gen;
    return BS_FORGE_OK;
}

int p_vk_shader_sched_run_rt_mono(p_vk_shader_sched_t *c, const vk_rt_mono_compile_req_t *req,
                                  uint32_t *out_lib_slot, uint32_t *out_lib_gen) {
    if (!c || !req || !req->stages || !out_lib_slot || !out_lib_gen ||
        req->stage_count == 0u || req->stage_count > P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES) return BS_FORGE_ERR_INVALID;
    uint32_t *words_arr[P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES] = {0};
    p_vk_kit_spirv_rt_mono_stage_t *stages = (p_vk_kit_spirv_rt_mono_stage_t *)bs_mem_host_calloc(c->mem, req->stage_count, sizeof(*stages));
    if (!stages) return BS_FORGE_ERR_NOMEM;
    uint64_t klo = BS_HASH_FNV64_SEED, khi = 0x52544D4F4E4F5631ull;
    bs_hash128_u64(&klo, &khi, ((uint64_t)req->stage_count << 32) | req->argbuf_set_mask);
    bs_hash128_u64(&klo, &khi, ((uint64_t)req->rt_ctx_need_mask << 32) | req->rt_pipe_hints);
    if (req->bind_map_count > 0u && req->bind_map) bs_hash128_bytes(&klo, &khi, req->bind_map, (uint64_t)req->bind_map_count * sizeof(req->bind_map[0]));
    int rc = BS_FORGE_OK;
    for (uint32_t i = 0u; i < req->stage_count; i++) {
        const vk_rt_stage_compile_req_t *sr = &req->stages[i];
        uint32_t wc = 0u;
        if (!copy_shader_words(c, sr->mod_id, &words_arr[i], &wc) || !words_arr[i] || wc == 0u) { rc = BS_FORGE_ERR_INVALID; break; }
        stages[i].words = words_arr[i]; stages[i].word_count = wc; stages[i].stage = sr->stage; stages[i].robust_flags = sr->robust_flags;
        stages[i].spec_count = (sr->spec_count <= P_VK_BIND_MAX_SPECS) ? sr->spec_count : P_VK_BIND_MAX_SPECS;
        stages[i].spv_entry_name = (sr->entry_name[0] != '\0') ? sr->entry_name : NULL;
        if (stages[i].spec_count > 0u) {
            (void)bs_mem_copy(c->mem, stages[i].specs, sizeof(stages[i].specs), sr->specs, (uint64_t)stages[i].spec_count * sizeof(stages[i].specs[0]));
            bs_hash128_bytes(&klo, &khi, stages[i].specs, (uint64_t)stages[i].spec_count * sizeof(stages[i].specs[0]));
        }
        bs_hash128_u64(&klo, &khi, ((uint64_t)sr->stage << 32) | sr->robust_flags);
        bs_hash128_u64(&klo, &khi, p_vk_stage_runner_spv_hash_words(words_arr[i], wc));
        if (sr->entry_name[0] != '\0') bs_hash128_bytes(&klo, &khi, sr->entry_name, strlen(sr->entry_name) + 1u);
    }
    uint32_t lib_slot = 0u, lib_gen = 0u;
    if (rc == BS_FORGE_OK && !p_vk_shader_sched_stage_lib_lookup_or_alloc(c, klo, khi, &lib_slot, &lib_gen)) {
        p_vk_kit_spirv_rt_mono_req_t mreq = { req->stage_count, stages, req->argbuf_set_mask, req->bind_map_count,
                                              req->bind_map, req->rt_ctx_need_mask, req->rt_pipe_hints, "rt_mono_vk" };
        p_vk_stage_runner_env_t env = build_stage_env(c);
        rc = p_vk_stage_runner_run_rt_mono(&env, &mreq, lib_slot, lib_gen);
        if (rc != BS_FORGE_OK) ss_bump_lib_gen_on_fail(c, lib_slot);
    }
    for (uint32_t i = 0u; i < req->stage_count; i++) bs_mem_host_free(c->mem, words_arr[i]);
    bs_mem_host_free(c->mem, stages);
    if (rc != BS_FORGE_OK) return rc;
    *out_lib_slot = lib_slot; *out_lib_gen = lib_gen;
    return BS_FORGE_OK;
}
