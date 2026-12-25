/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_sampler.c
 * Layer-1a opaque leaf module owning virtual VkSampler deduplication, built-in
 * default/nearest/linear-clamp samplers, and Option A bs_smp_id lifecycle via forge_resource.
 * Compiled with -Wall -Wextra -Werror -fvisibility=hidden (ZERO mutable globals).
 */
#include "p_vk_kit_sampler.h"
#include "bs_forge_services_contract.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_resource_contract.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_abi_maps.h"
#include "bs_abi_vk_wire.h"

#include <float.h>
#include <stddef.h>

#define VK_MAX_HOST_SMP  65536u
#define VK_SMP_DEDUP_CAP 512u

enum vk_smp_builtin_idx {
    VK_SMP_BI_DEFAULT      = 0u,
    VK_SMP_BI_NEAREST      = 1u,
    VK_SMP_BI_LINEAR_CLAMP = 2u,
    VK_SMP_BI_COUNT        = 3u
};

typedef struct vk_host_smp {
    bs_smp_id smp_id;
    uint32_t  vgen;
    uint16_t  dedup_idx;
    uint8_t   valid;
    uint8_t   owns_ref;
} vk_host_smp_t;

typedef struct vk_smp_dedup_ent {
    bs_smp_id smp_id;
    uint32_t  linear;
    uint32_t  clamp;
    uint32_t  lod_bias;
    uint32_t  lod_min;
    uint32_t  lod_max;
    uint32_t  refcnt;
} vk_smp_dedup_ent_t;

struct p_vk_kit_sampler {
    p_vk_kit_sampler_deps_t  deps;
    vk_host_smp_t     *host_smp;
    vk_id_pool_t      *smp_pool;
    bs_smp_id          builtin[VK_SMP_BI_COUNT];
    vk_smp_dedup_ent_t dedup[VK_SMP_DEDUP_CAP];
};

static bs_smp_id sm_create_core_smp(const p_vk_kit_sampler_t *sm, const bs_core_sampler_desc_t *desc) {
    if (!sm || !desc || !sm->deps.res_svc || !sm->deps.res_svc->vt ||
        !sm->deps.res_svc->vt->create_smp) {
        return (bs_smp_id){ 0ull };
    }
    return sm->deps.res_svc->vt->create_smp(sm->deps.res_svc->res, desc);
}

static void sm_destroy_core_smp(const p_vk_kit_sampler_t *sm, bs_smp_id sid, uint64_t retire_serial) {
    if (!sm || !BS_SMP_ID_IS_VALID(sid) || !sm->deps.res_svc || !sm->deps.res_svc->vt ||
        !sm->deps.res_svc->vt->destroy_smp) {
        return;
    }
    sm->deps.res_svc->vt->destroy_smp(sm->deps.res_svc->res, sid, retire_serial);
}

static constexpr bs_core_sampler_desc_t kBuiltinSmpDescs[VK_SMP_BI_COUNT] = {
    [VK_SMP_BI_DEFAULT]      = { 0u, 1u, 1u,             0u, 0.0f, 0.0f, 0.0f },
    [VK_SMP_BI_NEAREST]      = { 0u, 1u, (1u << 1),      1u, 0.0f, 0.0f, 0.0f },
    [VK_SMP_BI_LINEAR_CLAMP] = { 0u, 1u, 1u | (1u << 1), 1u, 0.0f, 0.0f, 0.0f },
};

p_vk_kit_sampler_t *p_vk_kit_sampler_create(const p_vk_kit_sampler_deps_t *deps) {
    p_vk_kit_sampler_t *sm = (p_vk_kit_sampler_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*sm));
    if (!sm) return NULL;
    if (deps) sm->deps = *deps;
    sm->host_smp = (vk_host_smp_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_SMP, sizeof(vk_host_smp_t));
    vk_id_pool_cfg_t scfg = { 1u, VK_MAX_HOST_SMP, VK_MAX_HOST_SMP,
                              VK_WIRE_RESERVED_SMP_LO, VK_WIRE_RESERVED_SMP_HI };
    sm->smp_pool = vk_id_pool_create_gen(&scfg);
    if (!sm->host_smp || !sm->smp_pool) {
        vk_id_pool_destroy(sm->smp_pool);
        bs_mem_host_free(NULL, sm->host_smp);
        bs_mem_host_free(NULL, sm);
        return NULL;
    }
    for (uint32_t i = 0u; i < VK_SMP_BI_COUNT; i++) {
        sm->builtin[i] = sm_create_core_smp(sm, &kBuiltinSmpDescs[i]);
    }
    return sm;
}

void p_vk_kit_sampler_destroy(p_vk_kit_sampler_t *sm) {
    if (!sm) return;
    for (uint32_t i = 0u; i < VK_SMP_DEDUP_CAP; i++) {
        if (BS_SMP_ID_IS_VALID(sm->dedup[i].smp_id)) {
            sm_destroy_core_smp(sm, sm->dedup[i].smp_id, 0ull);
            sm->dedup[i].smp_id = (bs_smp_id){ 0ull };
        }
    }
    for (uint32_t i = 0u; i < VK_SMP_BI_COUNT; i++) {
        if (BS_SMP_ID_IS_VALID(sm->builtin[i])) {
            sm_destroy_core_smp(sm, sm->builtin[i], 0ull);
            sm->builtin[i] = (bs_smp_id){ 0ull };
        }
    }
    vk_id_pool_destroy(sm->smp_pool);
    bs_mem_host_free(NULL, sm->host_smp);
    bs_mem_host_free(NULL, sm);
}

uint32_t p_vk_kit_sampler_alloc_id(p_vk_kit_sampler_t *sm, uint32_t *out_gen) {
    if (out_gen) *out_gen = 0u;
    if (!sm || !sm->smp_pool) return 0u;
    return vk_id_pool_alloc_gen(sm->smp_pool, NULL, NULL, out_gen);
}

void p_vk_kit_sampler_retire_up_to(p_vk_kit_sampler_t *sm, uint64_t done_frame) {
    (void)sm;
    (void)done_frame;
}

static void sm_clear_slot(p_vk_kit_sampler_t *sm, uint32_t vsmp, uint32_t vgen,
                          uint64_t retire_after_frame, uint64_t host_frame_n) {
    if (!sm || !sm->host_smp || vsmp == 0u || vsmp >= VK_MAX_HOST_SMP) return;
    vk_host_smp_t *hs = &sm->host_smp[vsmp];
    if (!hs->valid || (vgen != 0u && hs->vgen != vgen)) return;
    if (hs->owns_ref && hs->dedup_idx < VK_SMP_DEDUP_CAP) {
        vk_smp_dedup_ent_t *e = &sm->dedup[hs->dedup_idx];
        if (BS_SMP_ID_IS_VALID(e->smp_id) && e->smp_id.raw == hs->smp_id.raw) {
            if (e->refcnt > 0u) e->refcnt--;
            if (e->refcnt == 0u) {
                uint64_t rf = (retire_after_frame > host_frame_n + 2ull)
                                  ? retire_after_frame : (host_frame_n + 2ull);
                sm_destroy_core_smp(sm, e->smp_id, rf);
                (void)bs_mem_zero(NULL, e, sizeof(*e));
            }
        }
    }
    (void)bs_mem_zero(NULL, hs, sizeof(*hs));
}

void p_vk_kit_sampler_destroy_smp(p_vk_kit_sampler_t *sm, uint32_t vsmp, uint32_t vgen,
                            uint64_t retire_after_frame, uint64_t host_frame_n) {
    if (!sm || vsmp == 0u || vsmp >= VK_MAX_HOST_SMP) return;
    sm_clear_slot(sm, vsmp, vgen, retire_after_frame, host_frame_n);
    if (sm->smp_pool) vk_id_pool_free_gen(sm->smp_pool, vsmp, vgen);
}

int p_vk_kit_sampler_create_smp(p_vk_kit_sampler_t *sm, const vk_create_sampler_pkt_t *p, uint64_t host_frame_n) {
    if (!sm || !p || !sm->host_smp || p->slot == 0u || p->slot >= VK_MAX_HOST_SMP) return BS_FORGE_OK;
    uint32_t vsmp = p->slot;
    if (sm->smp_pool) (void)vk_id_pool_claim(sm->smp_pool, vsmp);
    if (sm->host_smp[vsmp].valid) {
        sm_clear_slot(sm, vsmp, 0u, host_frame_n + 2ull, host_frame_n);
    }
    uint32_t linear = 1u, clamp = 0u;
    vk_mtl_decode_sampler_desc(p, &linear, &clamp);
    int unnorm = (p->has_ci && p->unnormalized != 0u) ? 1 : 0;
    float lod_bias = (p->has_ci && !unnorm) ? p->mip_lod_bias : 0.0f;
    float lod_min  = (p->has_ci && !unnorm && p->min_lod > 0.0f) ? p->min_lod : 0.0f;
    float lod_max  = unnorm ? 0.0f : (p->has_ci ? ((p->max_lod >= lod_min) ? p->max_lod : lod_min) : FLT_MAX);
    uint32_t lod_bias_bits = 0u, lod_min_bits = 0u, lod_max_bits = 0u;
    if (lod_bias != 0.0f) (void)bs_mem_copy(NULL, &lod_bias_bits, sizeof(lod_bias_bits), &lod_bias, sizeof(lod_bias));
    (void)bs_mem_copy(NULL, &lod_min_bits, sizeof(lod_min_bits), &lod_min, sizeof(lod_min));
    (void)bs_mem_copy(NULL, &lod_max_bits, sizeof(lod_max_bits), &lod_max, sizeof(lod_max));

    uint32_t idx = VK_SMP_DEDUP_CAP;
    uint32_t free_idx = VK_SMP_DEDUP_CAP;
    for (uint32_t i = 0u; i < VK_SMP_DEDUP_CAP; i++) {
        vk_smp_dedup_ent_t *e = &sm->dedup[i];
        if (!BS_SMP_ID_IS_VALID(e->smp_id)) {
            if (free_idx == VK_SMP_DEDUP_CAP) free_idx = i;
            continue;
        }
        if (e->linear == linear && e->clamp == clamp &&
            e->lod_bias == lod_bias_bits && e->lod_min == lod_min_bits && e->lod_max == lod_max_bits) {
            e->refcnt++;
            idx = i;
            break;
        }
    }

    bs_smp_id sid = { 0ull };
    uint8_t owns_ref = 0u;
    if (idx < VK_SMP_DEDUP_CAP) {
        sid      = sm->dedup[idx].smp_id;
        owns_ref = 1u;
    } else if (free_idx < VK_SMP_DEDUP_CAP) {
        bs_core_sampler_desc_t desc = { 0u, 1u, linear, clamp, lod_bias, lod_min, lod_max };
        sid = sm_create_core_smp(sm, &desc);
        if (BS_SMP_ID_IS_VALID(sid)) {
            vk_smp_dedup_ent_t *e = &sm->dedup[free_idx];
            e->smp_id   = sid;
            e->linear   = linear;
            e->clamp    = clamp;
            e->lod_bias = lod_bias_bits;
            e->lod_min  = lod_min_bits;
            e->lod_max  = lod_max_bits;
            e->refcnt   = 1u;
            idx         = free_idx;
            owns_ref    = 1u;
        }
    }

    vk_host_smp_t *hs = &sm->host_smp[vsmp];
    hs->valid     = 1u;
    hs->vgen      = p->gen;
    hs->smp_id    = BS_SMP_ID_IS_VALID(sid) ? sid : sm->builtin[VK_SMP_BI_DEFAULT];
    hs->dedup_idx = (uint16_t)(owns_ref ? idx : VK_SMP_DEDUP_CAP);
    hs->owns_ref  = owns_ref;
    return BS_FORGE_OK;
}

bs_smp_id p_vk_kit_sampler_resolve(const p_vk_kit_sampler_t *sm, uint32_t vsmp, uint32_t vgen) {
    (void)vgen;
    if (!sm) return (bs_smp_id){ 0ull };
    if (vsmp == VK_INT_SMP_DEFAULT)      return sm->builtin[VK_SMP_BI_DEFAULT];
    if (vsmp == VK_INT_SMP_NEAREST)      return sm->builtin[VK_SMP_BI_NEAREST];
    if (vsmp == VK_INT_SMP_LINEAR_CLAMP) return sm->builtin[VK_SMP_BI_LINEAR_CLAMP];
    if (vsmp > 0u && vsmp < VK_MAX_HOST_SMP && sm->host_smp) {
        const vk_host_smp_t *hs = &sm->host_smp[vsmp];
        if (hs->valid && BS_SMP_ID_IS_VALID(hs->smp_id)) return hs->smp_id;
    }
    return sm->builtin[VK_SMP_BI_DEFAULT];
}

static void sm_fill_builtin_info(const p_vk_kit_sampler_t *sm, uint32_t bi, vk_smp_info_t *out) {
    out->smp_id_raw = sm->builtin[bi].raw;
    out->linear     = kBuiltinSmpDescs[bi].min_mag_linear;
    out->clamp      = kBuiltinSmpDescs[bi].addr_clamp;
    out->lod_bias   = kBuiltinSmpDescs[bi].lod_bias;
    out->lod_min    = kBuiltinSmpDescs[bi].lod_min;
    out->lod_max    = kBuiltinSmpDescs[bi].lod_max;
    out->valid      = 1u;
    out->is_builtin = 1u;
}

int p_vk_kit_sampler_get_info(const p_vk_kit_sampler_t *sm, uint32_t vsmp, vk_smp_info_t *out_info) {
    if (!out_info) return 0;
    (void)bs_mem_zero(NULL, out_info, sizeof(*out_info));
    if (!sm) return 0;
    if (vsmp == VK_INT_SMP_DEFAULT)      { sm_fill_builtin_info(sm, VK_SMP_BI_DEFAULT, out_info);      return 1; }
    if (vsmp == VK_INT_SMP_NEAREST)      { sm_fill_builtin_info(sm, VK_SMP_BI_NEAREST, out_info);      return 1; }
    if (vsmp == VK_INT_SMP_LINEAR_CLAMP) { sm_fill_builtin_info(sm, VK_SMP_BI_LINEAR_CLAMP, out_info); return 1; }
    if (vsmp == 0u || vsmp >= VK_MAX_HOST_SMP || !sm->host_smp || !sm->host_smp[vsmp].valid) return 0;
    const vk_host_smp_t *hs = &sm->host_smp[vsmp];
    if (hs->owns_ref && hs->dedup_idx < VK_SMP_DEDUP_CAP) {
        const vk_smp_dedup_ent_t *e = &sm->dedup[hs->dedup_idx];
        out_info->smp_id_raw = hs->smp_id.raw;
        out_info->linear     = e->linear;
        out_info->clamp      = e->clamp;
        (void)bs_mem_copy(NULL, &out_info->lod_bias, sizeof(float), &e->lod_bias, sizeof(uint32_t));
        (void)bs_mem_copy(NULL, &out_info->lod_min,  sizeof(float), &e->lod_min,  sizeof(uint32_t));
        (void)bs_mem_copy(NULL, &out_info->lod_max,  sizeof(float), &e->lod_max,  sizeof(uint32_t));
        out_info->valid      = 1u;
        out_info->is_builtin = 0u;
        return 1;
    }
    sm_fill_builtin_info(sm, VK_SMP_BI_DEFAULT, out_info);
    out_info->smp_id_raw = hs->smp_id.raw;
    return 1;
}
