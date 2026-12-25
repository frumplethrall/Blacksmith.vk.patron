/*
 * Blacksmith/patrons/patron_vk/src/p_vk_util_pipes.c
 * Layer-1b-leaf opaque cache for lazy internal Metal PSOs (stand-in, blit, clear),
 * deduplicated 235-slot static stencil depth-stencil states, and Spec-Constant UBO helpers.
 */
#include "p_vk_util_pipes.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_mem_ops.h"
#include "p_vk_stage_runner.h"
#include "p_vk_internal.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_disk_cache.h"
#include "bs_abi_vk_wire.h"

#include <stdlib.h>
#include <string.h>

#define VK_MAX_STANDIN_PSOS 64u

typedef struct vk_standin_pso_entry {
    uint64_t key_lo;
    uint64_t key_hi;
    uint32_t gen;
} vk_standin_pso_entry_t;

typedef struct vk_blit_pso_entry {
    vk_blit_pso_kind_t kind;
    uint32_t           mtl_fmt;
    uint32_t           gen;
} vk_blit_pso_entry_t;

typedef struct vk_clear_pso_entry {
    uint64_t key_lo;
    uint64_t key_hi;
    uint32_t gen;
} vk_clear_pso_entry_t;

struct p_vk_util_pipes {
    bs_mem_t           *mem;
    p_vk_util_pipes_deps_t deps;

    vk_standin_pso_entry_t standin_psos[VK_MAX_STANDIN_PSOS];
    uint32_t               standin_pso_cnt;
    uint32_t               standin_pso_cursor;
    uint32_t               standin_lib_sent;
    uint32_t               mesh_standin_lib_sent;

    vk_blit_pso_entry_t blit_psos[32];
    uint32_t            blit_pso_cnt;
    uint32_t            blit_pso_cursor;
    uint8_t             blit_lib_sent[4];

    vk_clear_pso_entry_t clear_psos[32];
    uint32_t             clear_pso_cnt;
    uint32_t             clear_pso_cursor;
    uint32_t             clear_lib_sent;
    uint32_t             clear_mrt_lib_sent;

    vk_create_ds_stencil_pkt_t ds_stencil_descs[256];
    uint32_t static_stencil_next_slot;
    uint32_t static_stencil_gen;
};

static uint32_t cache_next_gen(uint32_t prev_gen) {
    uint32_t g = prev_gen + 1u;
    return (g == 0u) ? 1u : g;
}

static int cache_submit_async(const p_vk_util_pipes_t *c, uint32_t job_kind, const void *data, uint32_t len) {
    if (c && c->deps.submit_async) {
        return c->deps.submit_async(c->deps.cb_ctx, job_kind, data, len);
    }
    return -1;
}

p_vk_util_pipes_t *p_vk_util_pipes_create(const p_vk_util_pipes_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = deps->mem;
    p_vk_util_pipes_t *c = (p_vk_util_pipes_t *)bs_mem_host_calloc(mem, 1u, sizeof(*c));
    if (!c) return NULL;
    c->mem                      = mem;
    c->deps                     = *deps;
    c->static_stencil_next_slot = 1u;
    c->static_stencil_gen       = 1u;
    return c;
}

static void cache_destroy_gpu_slots(const p_vk_util_pipes_t *c) {
    if (!c || !c->deps.pipes) return;
    for (uint32_t i = 0u; i < c->standin_pso_cnt && i < VK_MAX_STANDIN_PSOS; i++) {
        if (c->standin_psos[i].gen != 0u) {
            p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_PSO, VK_INT_STANDIN_PSO_BASE + i, c->standin_psos[i].gen, 0ull);
        }
    }
    for (uint32_t i = 0u; i < c->blit_pso_cnt && i < 32u; i++) {
        if (c->blit_psos[i].gen != 0u) {
            p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_PSO, VK_INT_BLIT_PSO_BASE + i, c->blit_psos[i].gen, 0ull);
        }
    }
    for (uint32_t i = 0u; i < c->clear_pso_cnt && i < 32u; i++) {
        if (c->clear_psos[i].gen != 0u) {
            p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_PSO, VK_INT_CLEAR_PSO_BASE + i, c->clear_psos[i].gen, 0ull);
        }
    }
    for (uint32_t k = 1u; k < 256u; k++) {
        if (c->ds_stencil_descs[k].slot == k && c->ds_stencil_descs[k].gen != 0u) {
            p_vk_kit_pipe_destroy_kind(c->deps.pipes, BS_CORE_SLOT_DEPTH_STENCIL, k, c->ds_stencil_descs[k].gen, 0ull);
        }
    }
}

void p_vk_util_pipes_destroy(p_vk_util_pipes_t *c) {
    if (!c) return;
    bs_mem_t *mem = c->mem;
    cache_destroy_gpu_slots(c);
    bs_mem_host_free(mem, c);
}

uint16_t p_vk_util_pipes_get_standin(p_vk_util_pipes_t *c, uint32_t color_fmt,
                                  uint32_t extra_cnt, const uint32_t *extra_fmts,
                                  uint32_t sc, uint32_t depth_only, uint32_t is_mesh,
                                  uint32_t *out_gen) {
    if (out_gen) *out_gen = 0u;
    if (!c) return 0u;
    if (sc == 0u) sc = 1u;
    if (extra_cnt > BS_CORE_MAX_COLOR_ATTS - 1u) extra_cnt = BS_CORE_MAX_COLOR_ATTS - 1u;
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0x6a09e667f3bcc908ull;
    bs_hash128_u64(&lo, &hi, ((uint64_t)(is_mesh ? 1u : 0u) << 56) | ((uint64_t)depth_only << 48) |
                             ((uint64_t)sc << 32) | (uint64_t)color_fmt);
    bs_hash128_u64(&lo, &hi, (uint64_t)extra_cnt);
    for (uint32_t i = 0u; i < extra_cnt; i++) {
        bs_hash128_u64(&lo, &hi, (uint64_t)extra_fmts[i]);
    }
    if (lo == 0ull && hi == 0ull) lo = 1ull;
    for (uint32_t i = 0u; i < c->standin_pso_cnt; i++) {
        if (c->standin_psos[i].key_lo == lo && c->standin_psos[i].key_hi == hi) {
            if (out_gen) *out_gen = c->standin_psos[i].gen;
            return (uint16_t)(VK_INT_STANDIN_PSO_BASE + i);
        }
    }
    uint32_t idx = 0u;
    if (c->standin_pso_cnt < VK_MAX_STANDIN_PSOS) {
        idx = c->standin_pso_cnt++;
    } else {
        idx = c->standin_pso_cursor;
        c->standin_pso_cursor = (idx + 1u) % VK_MAX_STANDIN_PSOS;
    }
    uint32_t gen = cache_next_gen(c->standin_psos[idx].gen);
    c->standin_psos[idx].key_lo = lo;
    c->standin_psos[idx].key_hi = hi;
    c->standin_psos[idx].gen    = gen;
    vk_standin_pso_job_t job;
    (void)bs_mem_zero(c->mem, &job, sizeof(job));
    job.pso_slot          = VK_INT_STANDIN_PSO_BASE + idx;
    job.pso_gen           = gen;
    job.color_format      = depth_only ? 0u : (color_fmt ? color_fmt : BS_CORE_FMT_BGRA8_UNORM);
    job.extra_color_count = depth_only ? 0u : extra_cnt;
    for (uint32_t i = 0u; i < job.extra_color_count; i++) {
        job.extra_color_formats[i] = extra_fmts[i];
    }
    job.sample_count = sc;
    job.depth_only   = depth_only ? 1u : 0u;
    job.is_mesh      = is_mesh ? 1u : 0u;
    if (job.is_mesh) {
        job.compile_lib          = c->mesh_standin_lib_sent ? 0u : 1u;
        c->mesh_standin_lib_sent = 1u;
    } else {
        job.compile_lib     = c->standin_lib_sent ? 0u : 1u;
        c->standin_lib_sent = 1u;
    }
    if (cache_submit_async(c, c->deps.job_compile_standin, &job, (uint32_t)sizeof(job)) != 0) {
        if (c->deps.pipes) p_vk_kit_pipe_fail_pso(c->deps.pipes, job.pso_slot, job.pso_gen);
    }
    if (out_gen) *out_gen = gen;
    return (uint16_t)job.pso_slot;
}

uint32_t p_vk_util_pipes_get_blit(p_vk_util_pipes_t *c, vk_blit_pso_kind_t kind,
                               uint32_t mtl_fmt, uint32_t *out_gen) {
    if (!c || (uint32_t)kind >= (uint32_t)VK_BLIT_PSO_KIND_COUNT) {
        if (out_gen) *out_gen = 1u;
        return VK_INT_BLIT_PSO_BASE;
    }
    uint32_t norm_fmt = (kind == VK_BLIT_PSO_DREZ)
                          ? 0u
                          : (mtl_fmt ? mtl_fmt : BS_CORE_FMT_BGRA8_UNORM);
    for (uint32_t i = 0u; i < c->blit_pso_cnt; i++) {
        if (c->blit_psos[i].kind == kind && c->blit_psos[i].mtl_fmt == norm_fmt) {
            if (out_gen) *out_gen = c->blit_psos[i].gen;
            return VK_INT_BLIT_PSO_BASE + i;
        }
    }
    uint32_t idx = 0u;
    if (c->blit_pso_cnt < 32u) {
        idx = c->blit_pso_cnt++;
    } else {
        idx = c->blit_pso_cursor;
        c->blit_pso_cursor = (idx + 1u) & 31u;
    }
    uint32_t gen = cache_next_gen(c->blit_psos[idx].gen);
    c->blit_psos[idx].kind    = kind;
    c->blit_psos[idx].mtl_fmt = norm_fmt;
    c->blit_psos[idx].gen     = gen;
    vk_internal_pso_job_t job;
    (void)bs_mem_zero(c->mem, &job, sizeof(job));
    job.pso_slot     = VK_INT_BLIT_PSO_BASE + idx;
    job.pso_gen      = c->blit_psos[idx].gen;
    job.color_format = norm_fmt;
    job.sample_count = 1u;
    job.blit_kind    = kind;
    static constexpr uint8_t kBlitLibGroup[VK_BLIT_PSO_KIND_COUNT] = {
        0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u
    };
    uint8_t lg = kBlitLibGroup[kind];
    job.compile_lib      = c->blit_lib_sent[lg] ? 0u : 1u;
    c->blit_lib_sent[lg] = 1u;
    cache_submit_async(c, c->deps.job_compile_blit, &job, (uint32_t)sizeof(job));
    if (out_gen) *out_gen = job.pso_gen;
    return job.pso_slot;
}

uint32_t p_vk_util_pipes_get_clear(p_vk_util_pipes_t *c, const vk_clear_pso_desc_t *desc,
                                uint32_t *out_gen) {
    if (!c || !desc) {
        if (out_gen) *out_gen = 1u;
        return VK_INT_CLEAR_PSO_BASE;
    }
    uint32_t fmt   = desc->color_fmt ? desc->color_fmt : BS_CORE_FMT_BGRA8_UNORM;
    uint32_t sc    = desc->sample_count ? desc->sample_count : 1u;
    uint32_t flags = desc->flags & (VK_CLEAR_PSO_FLAG_DEPTH_ONLY | VK_CLEAR_PSO_FLAG_LAYERED);
    uint32_t ec    = (desc->extra_cnt <= BS_CORE_MAX_COLOR_ATTS - 1u)
                       ? desc->extra_cnt : (BS_CORE_MAX_COLOR_ATTS - 1u);
    uint32_t ta    = desc->target_att;
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0x6a09e667f3bcc908ull;
    bs_hash128_u64(&lo, &hi, ((uint64_t)sc << 32) | (uint64_t)fmt);
    bs_hash128_u64(&lo, &hi, ((uint64_t)ta << 32) | ((uint64_t)ec << 16) | (uint64_t)flags);
    for (uint32_t ei = 0u; ei < ec; ei++) {
        bs_hash128_u64(&lo, &hi, (uint64_t)desc->extra_fmts[ei]);
    }
    if (lo == 0ull && hi == 0ull) lo = 1ull;
    for (uint32_t i = 0u; i < c->clear_pso_cnt; i++) {
        if (c->clear_psos[i].key_lo == lo && c->clear_psos[i].key_hi == hi) {
            if (out_gen) *out_gen = c->clear_psos[i].gen;
            return VK_INT_CLEAR_PSO_BASE + i;
        }
    }
    uint32_t idx = 0u;
    if (c->clear_pso_cnt < 32u) {
        idx = c->clear_pso_cnt++;
    } else {
        idx = c->clear_pso_cursor;
        c->clear_pso_cursor = (idx + 1u) & 31u;
    }
    uint32_t gen = cache_next_gen(c->clear_psos[idx].gen);
    c->clear_psos[idx].key_lo = lo;
    c->clear_psos[idx].key_hi = hi;
    c->clear_psos[idx].gen    = gen;
    vk_internal_pso_job_t job;
    (void)bs_mem_zero(c->mem, &job, sizeof(job));
    job.pso_slot          = VK_INT_CLEAR_PSO_BASE + idx;
    job.pso_gen           = c->clear_psos[idx].gen;
    job.color_format      = fmt;
    job.sample_count      = sc;
    job.clear_flags       = flags;
    job.extra_color_count = ec;
    job.target_att        = ta;
    for (uint32_t ei = 0u; ei < ec; ei++) job.extra_color_formats[ei] = desc->extra_fmts[ei];
    int use_mrt = (ec > 0u || ta > 0u || (flags & VK_CLEAR_PSO_FLAG_LAYERED) != 0u) ? 1 : 0;
    if (use_mrt) {
        job.compile_lib       = c->clear_mrt_lib_sent ? 0u : 1u;
        c->clear_mrt_lib_sent = 1u;
    } else {
        job.compile_lib   = c->clear_lib_sent ? 0u : 1u;
        c->clear_lib_sent = 1u;
    }
    cache_submit_async(c, c->deps.job_compile_clear, &job, (uint32_t)sizeof(job));
    if (out_gen) *out_gen = job.pso_gen;
    return job.pso_slot;
}

int p_vk_util_pipes_is_static_stencil_slot(uint32_t slot) {
    return ((slot >= 1u && slot < VK_INT_DS_BASE) || (slot >= 200u && slot < 256u)) ? 1 : 0;
}

int p_vk_util_pipes_alloc_static_stencil(p_vk_util_pipes_t *c, const vk_create_ds_stencil_pkt_t *in_dsp,
                                      uint32_t avoid_slot0, uint32_t avoid_slot1,
                                      uint32_t *out_slot, uint32_t *out_gen) {
    if (!c || !in_dsp) return 0;
    vk_create_ds_stencil_pkt_t dsp;
    (void)bs_mem_zero(c->mem, &dsp, sizeof(dsp));
    dsp.depth_compare_func  = in_dsp->depth_compare_func & 7u;
    dsp.depth_write_enable  = in_dsp->depth_write_enable ? 1u : 0u;
    dsp.stencil_enable      = in_dsp->stencil_enable ? 1u : 0u;
    dsp.front.fail_op       = in_dsp->front.fail_op & 7u;
    dsp.front.depth_fail_op = in_dsp->front.depth_fail_op & 7u;
    dsp.front.pass_op       = in_dsp->front.pass_op & 7u;
    dsp.front.compare_func  = in_dsp->front.compare_func & 7u;
    dsp.front.read_mask     = in_dsp->front.read_mask & 0xFFu;
    dsp.front.write_mask    = in_dsp->front.write_mask & 0xFFu;
    dsp.back.fail_op        = in_dsp->back.fail_op & 7u;
    dsp.back.depth_fail_op  = in_dsp->back.depth_fail_op & 7u;
    dsp.back.pass_op        = in_dsp->back.pass_op & 7u;
    dsp.back.compare_func   = in_dsp->back.compare_func & 7u;
    dsp.back.read_mask      = in_dsp->back.read_mask & 0xFFu;
    dsp.back.write_mask     = in_dsp->back.write_mask & 0xFFu;

    uint32_t sslot = 0u, sgen = 0u;
    for (uint32_t k = 1u; k < 256u; k++) {
        if (!p_vk_util_pipes_is_static_stencil_slot(k)) continue;
        const vk_create_ds_stencil_pkt_t *ex = &c->ds_stencil_descs[k];
        if (ex->slot == k &&
            ex->depth_compare_func == dsp.depth_compare_func &&
            ex->depth_write_enable == dsp.depth_write_enable &&
            ex->stencil_enable == dsp.stencil_enable &&
            bs_mem_cmp(&ex->front, &dsp.front, sizeof(dsp.front)) == 0 &&
            bs_mem_cmp(&ex->back, &dsp.back, sizeof(dsp.back)) == 0) {
            sslot = k;
            sgen  = ex->gen;
            break;
        }
    }
    if (sslot != 0u) {
        if (out_slot) *out_slot = sslot;
        if (out_gen)  *out_gen  = sgen;
        return 0;
    }
    for (uint32_t tries = 0u; tries < 256u; tries++) {
        if (!p_vk_util_pipes_is_static_stencil_slot(c->static_stencil_next_slot)) {
            if (c->static_stencil_next_slot >= VK_INT_DS_BASE && c->static_stencil_next_slot < 200u) {
                c->static_stencil_next_slot = 200u;
            } else {
                c->static_stencil_next_slot = 1u;
                c->static_stencil_gen++;
                if (c->static_stencil_gen == 0u) c->static_stencil_gen = 1u;
            }
        }
        sslot = c->static_stencil_next_slot++;
        if (c->static_stencil_next_slot == VK_INT_DS_BASE) c->static_stencil_next_slot = 200u;
        if (sslot != avoid_slot0 && sslot != avoid_slot1) break;
    }
    sgen     = c->static_stencil_gen ? c->static_stencil_gen : 1u;
    dsp.slot = sslot;
    dsp.gen  = sgen;
    c->ds_stencil_descs[sslot] = dsp;
    cache_submit_async(c, c->deps.job_create_ds_stencil, &dsp, (uint32_t)sizeof(dsp));
    if (out_slot) *out_slot = sslot;
    if (out_gen)  *out_gen  = sgen;
    return 1;
}

int p_vk_util_pipes_get_static_stencil(const p_vk_util_pipes_t *c, uint32_t slot,
                                    vk_create_ds_stencil_pkt_t *out_desc) {
    if (!c || !out_desc || !p_vk_util_pipes_is_static_stencil_slot(slot)) return 0;
    *out_desc = c->ds_stencil_descs[slot];
    return 1;
}

int p_vk_util_pipes_stencil_gen_matches(const p_vk_util_pipes_t *c, uint32_t slot, uint32_t gen) {
    if (!c || !p_vk_util_pipes_is_static_stencil_slot(slot)) return 0;
    return (c->ds_stencil_descs[slot].gen == gen) ? 1 : 0;
}

int vk_pso_buf23_free(uint32_t argbuf_set_mask, const p_vk_kit_spirv_bind_entry_t *bm, uint32_t bm_cnt,
                      const uint32_t *words, uint32_t wc) {
    if (bm && bm_cnt > 0u) {
        for (uint32_t i = 0u; i < bm_cnt; i++) {
            if ((bm[i].flags & P_VK_BIND_FLAG_ARGBUF) == 0u &&
                bm[i].kind == 0u && bm[i].msl_idx == P_VK_BIND_SPEC_UBO_IDX) {
                return 0;
            }
        }
        if (argbuf_set_mask != 0u) return 1;
    }
    if (argbuf_set_mask != 0u) return 1;
    return p_vk_kit_spirv_spv_uses_desc_set(words, wc, 2u) ? 0 : 1;
}

void vk_pso_fill_spec_ubo_data(const p_vk_kit_spirv_spec_ubo_layout_t *lay,
                               const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_cnt,
                               vk_spec_ubo_data_t *dst) {
    (void)bs_mem_zero(NULL, dst, sizeof(*dst));
    if (!lay || !lay->eligible || lay->count == 0u || lay->count > P_VK_BIND_MAX_SPECS) return;
    dst->enabled = 1u;
    dst->count   = (uint8_t)lay->count;
    for (uint32_t i = 0u; i < lay->count; i++) {
        dst->vals[i] = lay->defaults[i];
    }
    uint32_t lim = (spec_cnt <= P_VK_BIND_MAX_SPECS) ? spec_cnt : P_VK_BIND_MAX_SPECS;
    for (uint32_t k = 0u; k < lim; k++) {
        for (uint32_t i = 0u; i < lay->count; i++) {
            if (lay->spec_ids[i] == specs[k].constant_id) {
                dst->vals[i] = specs[k].value_u64;
                break;
            }
        }
    }
}
