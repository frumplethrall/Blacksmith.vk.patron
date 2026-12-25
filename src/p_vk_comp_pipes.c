/*
 * Blacksmith/patrons/patron_vk/src/p_vk_comp_pipes.c
 * Layer-1b leaf deep module owning Vulkan Compute Pipeline LRU, content-addressed
 * physical slot sharing, workgroup cache, and compute Spec-Constant UBO table.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_comp_pipes.h"
#include "p_vk_util_pipes.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_slot_lru.h"
#include "p_vk_disk_cache.h"
#include "bs_abi_vk_wire.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_runtime_contract.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_mem_ops.h"

#include <stdlib.h>
#include <string.h>

typedef struct vk_host_cpso {
    uint32_t               phys_slot;
    uint32_t               phys_gen;
    uint32_t               cs_mod_id;
    uint32_t               spec_count;
    p_vk_kit_spirv_spec_const_t specs[P_VK_BIND_MAX_SPECS];
    uint32_t               argbuf_set_mask;
    uint32_t               bind_map_count;
    p_vk_kit_spirv_bind_entry_t bind_map[P_VK_BIND_MAX_BIND_MAP];
    uint64_t               lru_frame;
    uint64_t               lru_tick;
    uint32_t               wg[3];
    vk_spec_ubo_data_t     cs_spec;
    char                   cs_entry_name[VK_WIRE_MAX_ENTRY_NAME];
    uint32_t               robust_flags;
    uint8_t                dispatch_base;
    uint8_t                valid;
} vk_host_cpso_t;

#define VK_CPSO_INIT_CAP 256u

struct p_vk_comp_pipes {
    bs_mem_t           *mem;
    p_vk_comp_pipes_deps_t deps;
    vk_host_cpso_t     *host_cpsos;
    vk_id_pool_t       *cpso_pool;
    uint32_t            cpso_cap;
    p_vk_slot_lru_t    *lru;
    vk_spec_ubo_data_t *cpso_spec;
    uint32_t            cpso_spec_cap;
    uint32_t            spec_ubo_cs_cnt;
};

static int cpso_ensure_spec(p_vk_comp_pipes_t *cm, uint32_t slot) {
    if (!cm || slot >= P_VK_SLOT_CPSO_CAP) return 0;
    if (slot < cm->cpso_spec_cap && cm->cpso_spec) return 1;
    uint32_t nc = cm->cpso_spec_cap ? cm->cpso_spec_cap : VK_CPSO_INIT_CAP;
    while (nc <= slot) nc = (nc <= P_VK_SLOT_CPSO_CAP / 2u) ? (nc * 2u) : P_VK_SLOT_CPSO_CAP;
    vk_spec_ubo_data_t *ns = (vk_spec_ubo_data_t *)bs_mem_host_calloc(cm->mem, nc, sizeof(*ns));
    if (!ns) return 0;
    if (cm->cpso_spec && cm->cpso_spec_cap > 0u) {
        (void)bs_mem_copy(cm->mem, ns, (uint64_t)nc * sizeof(*ns),
                          cm->cpso_spec, (uint64_t)cm->cpso_spec_cap * sizeof(*ns));
        bs_mem_host_free(cm->mem, cm->cpso_spec);
    }
    cm->cpso_spec     = ns;
    cm->cpso_spec_cap = nc;
    return 1;
}

static int cpso_grow(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    p_vk_comp_pipes_t *cm = (p_vk_comp_pipes_t *)ctx;
    if (!cm || new_cap <= old_cap || new_cap > VK_MAX_HOST_CPSO) return 0;
    if (cm->host_cpsos && new_cap <= cm->cpso_cap) return 1;
    uint32_t copy_n = (cm->cpso_cap < new_cap) ? cm->cpso_cap : new_cap;
    vk_host_cpso_t *ncp = (vk_host_cpso_t *)bs_mem_host_calloc(cm->mem, new_cap, sizeof(vk_host_cpso_t));
    if (!ncp) return 0;
    if (cm->host_cpsos && copy_n > 0u) {
        (void)bs_mem_copy(cm->mem, ncp, (uint64_t)new_cap * sizeof(vk_host_cpso_t),
                          cm->host_cpsos, (uint64_t)copy_n * sizeof(vk_host_cpso_t));
        bs_mem_host_free(cm->mem, cm->host_cpsos);
    }
    cm->host_cpsos = ncp;
    cm->cpso_cap   = new_cap;
    return 1;
}

static int cpso_ensure(p_vk_comp_pipes_t *cm, uint32_t vid) {
    if (!cm || vid == 0u || vid >= VK_MAX_HOST_CPSO) return 0;
    if (vid < cm->cpso_cap && cm->host_cpsos) return 1;
    uint32_t nc = cm->cpso_cap ? cm->cpso_cap : VK_CPSO_INIT_CAP;
    while (nc <= vid) nc = (nc <= VK_MAX_HOST_CPSO / 2u) ? (nc * 2u) : VK_MAX_HOST_CPSO;
    return cpso_grow(cm->cpso_cap, nc, cm);
}

static uint64_t cpso_frame_n(const p_vk_comp_pipes_t *cm) {
    return (cm && cm->deps.get_frame_n) ? cm->deps.get_frame_n(cm->deps.cb_ctx) : 0ull;
}

static void cpso_emit_inline(const p_vk_comp_pipes_t *cm, uint32_t binding, const void *data, uint32_t len) {
    if (!cm || !data || len == 0u || !cm->deps.get_enc || !cm->deps.frame || !cm->deps.frame->enc_set_inline_bytes) {
        return;
    }
    struct bs_core_cmd_enc *enc = cm->deps.get_enc(cm->deps.cb_ctx);
    if (enc) {
        cm->deps.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

p_vk_comp_pipes_t *p_vk_comp_pipes_create(const p_vk_comp_pipes_deps_t *deps) {
    if (!deps) return NULL;
    p_vk_comp_pipes_t *cm = (p_vk_comp_pipes_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*cm));
    if (!cm) return NULL;
    cm->mem        = NULL;
    cm->deps       = *deps;
    cm->cpso_cap   = (VK_CPSO_INIT_CAP < VK_MAX_HOST_CPSO) ? VK_CPSO_INIT_CAP : VK_MAX_HOST_CPSO;
    cm->host_cpsos = (vk_host_cpso_t *)bs_mem_host_calloc(NULL, cm->cpso_cap, sizeof(vk_host_cpso_t));
    vk_id_pool_cfg_t pcfg = { 1u, cm->cpso_cap, VK_MAX_HOST_CPSO, 0u, 0u };
    cm->cpso_pool  = vk_id_pool_create(&pcfg);
    cm->lru        = p_vk_slot_lru_create(VK_INT_CPSO_BASE, VK_INT_CPSO_MAX);
    if (!cm->host_cpsos || !cm->cpso_pool || !cm->lru) {
        vk_id_pool_destroy(cm->cpso_pool);
        p_vk_slot_lru_destroy(cm->lru);
        bs_mem_host_free(NULL, cm->host_cpsos);
        bs_mem_host_free(NULL, cm);
        return NULL;
    }
    return cm;
}

static void cpso_destroy_slot_cb(uint32_t slot, uint32_t gen, void *ctx) {
    const p_vk_comp_pipes_t *cm = (const p_vk_comp_pipes_t *)ctx;
    if (!cm || !cm->deps.pipes) return;
    p_vk_kit_pipe_destroy_kind(cm->deps.pipes, BS_CORE_SLOT_COMPUTE_PSO, slot, gen, 0ull);
}

void p_vk_comp_pipes_destroy(p_vk_comp_pipes_t *cm) {
    if (!cm) return;
    bs_mem_t *mem = cm->mem;
    p_vk_slot_lru_for_each_allocated(cm->lru, cpso_destroy_slot_cb, cm);
    p_vk_slot_lru_destroy(cm->lru);
    vk_id_pool_destroy(cm->cpso_pool);
    bs_mem_host_free(mem, cm->cpso_spec);
    bs_mem_host_free(mem, cm->host_cpsos);
    bs_mem_host_free(mem, cm);
}

static void cpso_on_phys_evict(uint32_t evicted_slot, void *ctx) {
    p_vk_comp_pipes_t *cm = (p_vk_comp_pipes_t *)ctx;
    if (!cm || !cm->host_cpsos) return;
    for (uint32_t vi = 1u; vi < cm->cpso_cap; vi++) {
        if (cm->host_cpsos[vi].valid && cm->host_cpsos[vi].phys_slot == evicted_slot) {
            cm->host_cpsos[vi].phys_slot = 0u;
            cm->host_cpsos[vi].phys_gen  = 0u;
        }
    }
}

static void cpso_hash_stage_lib(const p_vk_comp_pipes_t *cm, const vk_host_cpso_t *hc,
                                const vk_comp_compile_job_t *job, uint32_t cs_wc,
                                uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0xbb67ae8584caa73bull;
    bs_hash128_u64(&lo, &hi, 0x43533031ull);
    bs_hash128_u64(&lo, &hi, p_vk_shader_sched_shader_hash(cm->deps.comp, hc->cs_mod_id));
    bs_hash128_u64(&lo, &hi, ((uint64_t)cs_wc << 32) | ((uint64_t)job->dispatch_base << 16) |
                             ((uint64_t)job->robust_flags << 8) | (uint64_t)job->spec_ubo_mode);
    bs_hash128_u64(&lo, &hi, ((uint64_t)job->argbuf_set_mask << 32) | (uint64_t)job->bind_map_count);
    if (job->cs_entry_name[0] != '\0') {
        bs_hash128_bytes(&lo, &hi, job->cs_entry_name, strlen(job->cs_entry_name) + 1u);
    }
    if (job->bind_map_count > 0u) {
        bs_hash128_bytes(&lo, &hi, job->bind_map, (size_t)job->bind_map_count * sizeof(job->bind_map[0]));
    }
    if (!job->spec_ubo_mode) {
        bs_hash128_u64(&lo, &hi, (uint64_t)job->spec_count);
        if (job->spec_count > 0u) {
            uint32_t sc = (job->spec_count <= P_VK_BIND_MAX_SPECS) ? job->spec_count : P_VK_BIND_MAX_SPECS;
            bs_hash128_bytes(&lo, &hi, job->specs, (size_t)sc * sizeof(job->specs[0]));
        }
    }
    *out_lo = lo;
    *out_hi = hi;
}

static void cpso_materialize(p_vk_comp_pipes_t *cm, uint32_t vcpso_id, vk_host_cpso_t *hc, uint32_t fence_slot) {
    vk_comp_compile_job_t job;
    (void)bs_mem_zero(cm->mem, &job, sizeof(job));
    job.cs_mod_id       = hc->cs_mod_id;
    job.spec_count      = hc->spec_count;
    (void)bs_mem_copy(cm->mem, job.specs, sizeof(job.specs), hc->specs, sizeof(job.specs));
    (void)bs_mem_copy(cm->mem, job.cs_entry_name, sizeof(job.cs_entry_name), hc->cs_entry_name, sizeof(hc->cs_entry_name));
    job.argbuf_set_mask = hc->argbuf_set_mask;
    job.bind_map_count  = hc->bind_map_count;
    job.robust_flags    = hc->robust_flags;
    job.dispatch_base   = hc->dispatch_base;
    job.fence_slot      = fence_slot;
    job.cache_only      = 0u;
    if (job.bind_map_count > 0u) {
        (void)bs_mem_copy(cm->mem, job.bind_map, sizeof(job.bind_map), hc->bind_map,
                          (uint64_t)job.bind_map_count * sizeof(job.bind_map[0]));
    }
    (void)bs_mem_zero(cm->mem, &hc->cs_spec, sizeof(hc->cs_spec));
    uint64_t pk_lo = 0ull, pk_hi = 0ull;
    int can_share = 0;
    uint32_t cs_wc = 0u;
    const uint32_t *cs_w = p_vk_shader_sched_shader_words(cm->deps.comp, hc->cs_mod_id, &cs_wc);
    if (cs_w && cs_wc > 0u) {
        if (!p_vk_kit_spirv_spv_get_local_size_entry(cs_w, cs_wc, BS_SMELTER_STAGE_CS, hc->cs_entry_name, job.specs, job.spec_count, hc->wg)) {
            hc->wg[0] = 8u; hc->wg[1] = 8u; hc->wg[2] = 1u;
        }
    }
    if (p_vk_shader_sched_use_spvc(cm->deps.comp) && cs_w && cs_wc > 0u) {
        if (!cm->deps.no_spec_ubo &&
            vk_pso_buf23_free(job.argbuf_set_mask, job.bind_map, job.bind_map_count, cs_w, cs_wc)) {
            p_vk_kit_spirv_spec_ubo_layout_t lay;
            p_vk_kit_spirv_spv_analyze_spec_ubo(cs_w, cs_wc, 2u, &lay);
            if (lay.eligible) {
                job.spec_ubo_mode = 1u;
                vk_pso_fill_spec_ubo_data(&lay, job.specs, job.spec_count, &hc->cs_spec);
                cm->spec_ubo_cs_cnt++;
            }
        }
        uint64_t lo = 0ull, hi = 0ull;
        cpso_hash_stage_lib(cm, hc, &job, cs_wc, &lo, &hi);
        if (!p_vk_shader_sched_stage_lib_lookup_or_alloc(cm->deps.comp, lo, hi, &job.lib_slot, &job.lib_gen)) {
            job.compile_cs = 1u;
        }
        uint64_t wg_mix = ((uint64_t)hc->wg[0] << 40) ^ ((uint64_t)hc->wg[1] << 20) ^ (uint64_t)hc->wg[2];
        pk_lo = ((uint64_t)job.lib_slot << 32) | (uint64_t)job.lib_gen;
        pk_hi = 0x4350534F53484152ull ^ bs_hash_combine64(lo, wg_mix);
        can_share = 1;
    } else {
        job.lib_slot   = p_vk_shader_sched_alloc_lib_slot(cm->deps.comp, &job.lib_gen);
        job.compile_cs = 1u;
    }

    uint64_t frame_n = cpso_frame_n(cm);
    if (can_share && pk_lo != 0ull) {
        uint32_t ps = 0u, pg = 0u;
        uint64_t pt = 0ull;
        if (p_vk_slot_lru_try_share(cm->lru, pk_lo, pk_hi, vcpso_id, frame_n, &ps, &pg, &pt)) {
            hc->phys_slot = ps;
            hc->phys_gen  = pg;
            hc->lru_frame = frame_n;
            hc->lru_tick  = pt;
            p_vk_shader_sched_signal_fence(cm->deps.comp, fence_slot);
            return;
        }
    }

    uint32_t slot = 0u, gen = 0u;
    uint64_t tick = 0ull;
    if (!p_vk_slot_lru_alloc_or_evict(cm->lru, vcpso_id, can_share, pk_lo, pk_hi, frame_n,
                                    cpso_on_phys_evict, cm, &slot, &gen, &tick)) {
        p_vk_shader_sched_signal_fence(cm->deps.comp, fence_slot);
        return;
    }
    hc->phys_slot = slot;
    hc->phys_gen  = gen;
    hc->lru_frame = frame_n;
    hc->lru_tick  = tick;

    job.pso_slot = slot;
    job.pso_gen  = gen;
    if (cpso_ensure_spec(cm, slot)) {
        (void)bs_mem_copy(cm->mem, &cm->cpso_spec[slot], sizeof(cm->cpso_spec[slot]),
                          &hc->cs_spec, sizeof(hc->cs_spec));
    }
    if (slot < P_VK_SLOT_CPSO_CAP && hc->wg[0] != 0u) {
        p_vk_shader_sched_set_cs_wg(cm->deps.comp, slot, gen, hc->wg);
    }
    if (p_vk_shader_sched_submit_comp_job(cm->deps.comp, &job) != BS_FORGE_OK) {
        p_vk_shader_sched_signal_fence(cm->deps.comp, fence_slot);
    }
}

static void cpso_precompile_ir(p_vk_comp_pipes_t *cm, const vk_host_cpso_t *hc, uint32_t fence_slot) {
    uint32_t cs_wc = 0u;
    const uint32_t *cs_w = p_vk_shader_sched_shader_words(cm->deps.comp, hc->cs_mod_id, &cs_wc);
    if (!p_vk_shader_sched_use_spvc(cm->deps.comp) || !cs_w || cs_wc == 0u) {
        p_vk_shader_sched_signal_fence(cm->deps.comp, fence_slot);
        return;
    }
    vk_comp_compile_job_t job;
    (void)bs_mem_zero(cm->mem, &job, sizeof(job));
    job.compile_cs      = 1u;
    job.cache_only      = 1u;
    job.fence_slot      = fence_slot;
    job.cs_mod_id       = hc->cs_mod_id;
    job.spec_count      = hc->spec_count;
    (void)bs_mem_copy(cm->mem, job.specs, sizeof(job.specs), hc->specs, sizeof(job.specs));
    (void)bs_mem_copy(cm->mem, job.cs_entry_name, sizeof(job.cs_entry_name), hc->cs_entry_name, sizeof(hc->cs_entry_name));
    job.argbuf_set_mask = hc->argbuf_set_mask;
    job.bind_map_count  = hc->bind_map_count;
    job.robust_flags    = hc->robust_flags;
    job.dispatch_base   = hc->dispatch_base;
    if (job.bind_map_count > 0u) {
        (void)bs_mem_copy(cm->mem, job.bind_map, sizeof(job.bind_map), hc->bind_map,
                          (uint64_t)job.bind_map_count * sizeof(job.bind_map[0]));
    }
    if (!cm->deps.no_spec_ubo &&
        vk_pso_buf23_free(job.argbuf_set_mask, job.bind_map, job.bind_map_count, cs_w, cs_wc)) {
        p_vk_kit_spirv_spec_ubo_layout_t lay;
        p_vk_kit_spirv_spv_analyze_spec_ubo(cs_w, cs_wc, 2u, &lay);
        if (lay.eligible) job.spec_ubo_mode = 1u;
    }
    if (p_vk_shader_sched_submit_comp_job(cm->deps.comp, &job) != BS_FORGE_OK) {
        p_vk_shader_sched_signal_fence(cm->deps.comp, fence_slot);
    }
}

uint32_t p_vk_comp_pipes_alloc_id(p_vk_comp_pipes_t *cm) {
    if (!cm || !cm->cpso_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(cm->cpso_pool, cpso_grow, cm);
    if (id == 0u || !cm->host_cpsos || id >= cm->cpso_cap) return 0u;
    (void)bs_mem_zero(cm->mem, &cm->host_cpsos[id], sizeof(cm->host_cpsos[id]));
    return id;
}

static void cpso_clear_slot(p_vk_comp_pipes_t *cm, uint32_t vcpso_id) {
    if (!cm || !cm->host_cpsos || vcpso_id == 0u || vcpso_id >= cm->cpso_cap) return;
    vk_host_cpso_t *hc = &cm->host_cpsos[vcpso_id];
    if (!hc->valid) return;
    p_vk_slot_lru_release(cm->lru, hc->phys_slot, vcpso_id);
    uint32_t mid = hc->cs_mod_id;
    (void)bs_mem_zero(cm->mem, hc, sizeof(*hc));
    p_vk_shader_sched_shader_release_ref(cm->deps.comp, mid);
}

void p_vk_comp_pipes_create_cpso(p_vk_comp_pipes_t *cm, const vk_create_compute_pipe_pkt_t *p) {
    if (!cm || !p) return;
    uint32_t vid   = p->pso_slot;
    uint32_t fence = p->fence_slot;
    if (!cpso_ensure(cm, vid)) {
        p_vk_shader_sched_signal_fence(cm->deps.comp, fence);
        return;
    }
    if (cm->cpso_pool) (void)vk_id_pool_claim(cm->cpso_pool, vid);
    if (cm->host_cpsos[vid].valid) cpso_clear_slot(cm, vid);
    vk_host_cpso_t *hc = &cm->host_cpsos[vid];
    (void)bs_mem_zero(cm->mem, hc, sizeof(*hc));
    hc->valid         = 1u;
    hc->cs_mod_id     = p->cs_mod_id;
    hc->robust_flags  = p->robust_flags;
    hc->dispatch_base = (p->comp_flags & VK_WIRE_COMP_FLAG_DISPATCH_BASE) ? 1u : 0u;
    hc->spec_count = (p->spec_count <= P_VK_BIND_MAX_SPECS) ? p->spec_count : P_VK_BIND_MAX_SPECS;
    (void)bs_mem_copy(cm->mem, hc->specs, sizeof(hc->specs), p->specs, sizeof(hc->specs));
    (void)bs_mem_copy(cm->mem, hc->cs_entry_name, sizeof(hc->cs_entry_name), p->cs_entry_name, sizeof(p->cs_entry_name));
    hc->cs_entry_name[VK_WIRE_MAX_ENTRY_NAME - 1u] = '\0';
    (void)p_vk_descriptors_get_pl_bind_map(cm->deps.desc, p->pl_id,
                                      &hc->argbuf_set_mask,
                                      hc->bind_map, P_VK_BIND_MAX_BIND_MAP,
                                      &hc->bind_map_count);
    p_vk_shader_sched_shader_add_ref(cm->deps.comp, hc->cs_mod_id);
    if (p_vk_slot_lru_has_headroom(cm->lru)) {
        cpso_materialize(cm, vid, hc, fence);
    } else {
        cpso_precompile_ir(cm, hc, fence);
    }
}

void p_vk_comp_pipes_ensure_cpso(p_vk_comp_pipes_t *cm, uint32_t vcpso_id, uint32_t *out_slot, uint32_t *out_gen) {
    if (!cm || !cm->host_cpsos || vcpso_id == 0u || vcpso_id >= cm->cpso_cap) {
        if (out_slot) *out_slot = 0u;
        if (out_gen)  *out_gen  = 0u;
        return;
    }
    vk_host_cpso_t *hc = &cm->host_cpsos[vcpso_id];
    if (!hc->valid) {
        if (out_slot) *out_slot = 0u;
        if (out_gen)  *out_gen  = 0u;
        return;
    }
    if (hc->phys_slot == 0u) {
        cpso_materialize(cm, vcpso_id, hc, VK_FENCE_NONE);
    } else {
        uint64_t fn = cpso_frame_n(cm);
        hc->lru_frame = fn;
        hc->lru_tick  = p_vk_slot_lru_touch(cm->lru, hc->phys_slot, vcpso_id, fn);
    }
    if (__builtin_expect(p_vk_shader_sched_inflight(cm->deps.comp) > 0u, 0) && hc->phys_slot != 0u) {
        p_vk_shader_sched_boost_pso(cm->deps.comp, 1, hc->phys_slot);
    }
    if (out_slot) *out_slot = hc->phys_slot;
    if (out_gen)  *out_gen  = hc->phys_gen;
}

void p_vk_comp_pipes_destroy_cpso(p_vk_comp_pipes_t *cm, uint32_t vcpso_id) {
    if (!cm || vcpso_id == 0u || vcpso_id >= VK_MAX_HOST_CPSO) return;
    cpso_clear_slot(cm, vcpso_id);
    if (cm->cpso_pool) vk_id_pool_free(cm->cpso_pool, vcpso_id);
}

int p_vk_comp_pipes_get_wg(const p_vk_comp_pipes_t *cm, uint32_t vcpso_id, uint32_t out_wg[3]) {
    if (!cm || !out_wg || !cm->host_cpsos || vcpso_id == 0u || vcpso_id >= cm->cpso_cap) return 0;
    const vk_host_cpso_t *hc = &cm->host_cpsos[vcpso_id];
    if (!hc->valid || hc->wg[0] == 0u) return 0;
    out_wg[0] = hc->wg[0];
    out_wg[1] = hc->wg[1];
    out_wg[2] = hc->wg[2];
    return 1;
}

int p_vk_comp_pipes_has_dispatch_base(const p_vk_comp_pipes_t *cm, uint32_t vcpso_id) {
    if (!cm || !cm->host_cpsos || vcpso_id == 0u || vcpso_id >= cm->cpso_cap) return 0;
    const vk_host_cpso_t *hc = &cm->host_cpsos[vcpso_id];
    return (hc->valid && hc->dispatch_base != 0u) ? 1 : 0;
}

uint32_t p_vk_comp_pipes_get_mod_id(const p_vk_comp_pipes_t *cm, uint32_t vcpso_id) {
    if (!cm || !cm->host_cpsos || vcpso_id == 0u || vcpso_id >= cm->cpso_cap) return 0u;
    const vk_host_cpso_t *hc = &cm->host_cpsos[vcpso_id];
    return hc->valid ? hc->cs_mod_id : 0u;
}

void p_vk_comp_pipes_emit_spec_ubo(const p_vk_comp_pipes_t *cm, uint32_t cur_vcpso_id, uint32_t phys_slot) {
    if (!cm || phys_slot >= P_VK_SLOT_CPSO_CAP) return;
    const vk_spec_ubo_data_t *cs = (cm->cpso_spec && phys_slot < cm->cpso_spec_cap)
                                 ? &cm->cpso_spec[phys_slot] : NULL;
    if (cur_vcpso_id > 0u && cur_vcpso_id < cm->cpso_cap && cm->host_cpsos &&
        cm->host_cpsos[cur_vcpso_id].valid && cm->host_cpsos[cur_vcpso_id].phys_slot == phys_slot) {
        cs = &cm->host_cpsos[cur_vcpso_id].cs_spec;
    }
    if (__builtin_expect(!cs || !cs->enabled || cs->count == 0u, 1)) return;
    cpso_emit_inline(cm, P_VK_BIND_SPEC_UBO_IDX, cs->vals, (uint32_t)cs->count * 8u);
}

uint32_t p_vk_comp_pipes_spec_ubo_count(const p_vk_comp_pipes_t *cm) {
    return cm ? cm->spec_ubo_cs_cnt : 0u;
}
