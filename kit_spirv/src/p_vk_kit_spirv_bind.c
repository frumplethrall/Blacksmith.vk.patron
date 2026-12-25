/*
 * Blacksmith/patrons/patron_vk/kit_spirv/src/p_vk_kit_spirv_bind.c
 * Pure-C23 Vulkan Patron private Metal 4 ArgumentTable slot-mapping & bind-map helpers.
 *
 * Owned strictly by patrons/patron_vk/ (never exposed in abi/, smelter/, forge/, or Core).
 * Compiled with -std=c23 -Wall -Wextra -Werror, ZERO mutable globals, ZERO OS/Metal calls.
 */
#include "p_vk_kit_spirv.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

uint32_t p_vk_kit_spirv_vtx_buf_idx(uint32_t binding) {
    if (binding < 4u) return binding;
    if (binding < 15u) return 8u + binding;
    return 24u;
}

uint32_t p_vk_kit_spirv_buf_idx(uint32_t set, uint32_t bind) {
    if (set == 0u) {
        uint32_t nb = (bind >= 16u) ? (bind & 7u) : ((bind < 8u) ? bind : 7u);
        return 4u + nb;
    }
    if (set == 1u) {
        uint32_t nb = (bind >= 16u) ? (bind & 7u) : bind;
        return 12u + ((nb < 7u) ? nb : 6u);
    }
    if (set == 2u) {
        uint32_t nb = (bind >= 16u) ? (bind & 7u) : bind;
        return 19u + ((nb < 7u) ? nb : 6u);
    }
    if (set == 3u) {
        uint32_t nb = (bind >= 16u) ? (bind & 1u) : ((bind < 2u) ? bind : 1u);
        return 26u + nb;
    }
    return 28u;
}

uint32_t p_vk_kit_spirv_tex_idx(uint32_t set, uint32_t bind) {
    if (set == 0u) return (bind < 22u) ? bind : (bind & 7u);
    if (set == 1u) return 22u + ((bind < 10u) ? bind : (bind & 7u));
    if (set == 2u) return 10u + (bind & 3u);
    if (set == 3u) return 14u + (bind & 7u);
    if (set == 4u) return 8u + (bind & 1u);
    return 30u + (bind & 1u);
}

uint32_t p_vk_kit_spirv_smp_idx(uint32_t set, uint32_t bind) {
    if (set == 0u) {
        if (bind < 16u) return bind;
        if (bind < 32u) return 15u;
        return bind & 3u;
    }
    if (set == 1u) {
        uint32_t nb = (bind >= 32u) ? (bind & 7u) : ((bind < 8u) ? bind : 7u);
        return 4u + nb;
    }
    if (set == 2u) {
        uint32_t nb = (bind >= 32u) ? (bind & 1u) : ((bind < 2u) ? bind : 1u);
        return 12u + nb;
    }
    uint32_t nb = (bind >= 32u) ? (bind & 1u) : ((bind < 2u) ? bind : 1u);
    return 14u + nb;
}

int p_vk_kit_spirv_pull_vtx_needed(const p_vk_kit_spirv_pull_vtx_t *pv) {
    if (!pv) return 0;
    if (pv->attr_count > P_VK_BIND_MAX_ATTRS || pv->dyn_stride_mask != 0u) return 1;
    uint32_t nb = (pv->bind_count <= P_VK_BIND_MAX_PULL_BINDS)
                      ? pv->bind_count : P_VK_BIND_MAX_PULL_BINDS;
    for (uint32_t b = 0u; b < nb; b++) {
        if (pv->binds[b].step_function == 2u &&
            pv->binds[b].divisor != 0u && pv->binds[b].divisor != 1u) {
            return 1;
        }
    }
    uint32_t na = (pv->attr_count <= P_VK_BIND_MAX_PULL_ATTRS)
                      ? pv->attr_count : P_VK_BIND_MAX_PULL_ATTRS;
    for (uint32_t k = 0u; k < na; k++) {
        uint32_t bi = pv->attrs[k].binding;
        if (bi >= 4u || pv->attrs[k].location >= 16u || bi >= nb ||
            pv->binds[bi].stride == 0u || pv->attrs[k].mtl_format >= 54u) {
            return 1;
        }
    }
    return 0;
}

const p_vk_kit_spirv_bind_entry_t *p_vk_kit_spirv_bind_map_find(
    const p_vk_kit_spirv_bind_entry_t *bind_map, uint32_t bind_map_count,
    uint32_t set, uint32_t binding, uint32_t kind) {
    if (!bind_map || bind_map_count == 0u) return NULL;
    for (uint32_t i = 0u; i < bind_map_count; i++) {
        const p_vk_kit_spirv_bind_entry_t *be = &bind_map[i];
        if (be->set == set && be->binding == binding && be->kind == kind) return be;
    }
    return NULL;
}

uint32_t p_vk_kit_spirv_bind_map_argbuf_end_id(
    const p_vk_kit_spirv_bind_entry_t *bind_map, uint32_t bind_map_count, uint32_t set) {
    if (!bind_map || bind_map_count == 0u) return 0u;
    uint32_t max_end = 0u;
    for (uint32_t i = 0u; i < bind_map_count; i++) {
        const p_vk_kit_spirv_bind_entry_t *be = &bind_map[i];
        if (be->set != set || (be->flags & P_VK_BIND_FLAG_ARGBUF) == 0u) continue;
        uint32_t span_est;
        if (be->flags & (P_VK_BIND_FLAG_BINDLESS | P_VK_BIND_FLAG_IND_TABLE)) {
            span_est = 2u;
        } else if (be->flags & P_VK_BIND_FLAG_INLINE) {
            uint32_t bsz = be->aux ? (uint32_t)be->aux : 16u;
            span_est = ((bsz + 15u) & ~15u) / 8u;
            if (span_est == 0u) span_est = 2u;
        } else {
            span_est = be->aux ? (uint32_t)be->aux : 1u;
        }
        uint32_t end_id = (uint32_t)be->msl_idx + span_est;
        if (end_id > max_end) max_end = end_id;
    }
    return max_end;
}

int p_vk_kit_spirv_bind_map_has_overflow(
    const p_vk_kit_spirv_bind_entry_t *bind_map, uint32_t bind_map_count) {
    if (!bind_map || bind_map_count == 0u) return 0;
    for (uint32_t i = 0u; i < bind_map_count; i++) {
        const p_vk_kit_spirv_bind_entry_t *be = &bind_map[i];
        if ((be->flags & P_VK_BIND_FLAG_ARGBUF) == 0u &&
            be->kind == 0u && be->msl_idx >= 32u) {
            return 1;
        }
    }
    return 0;
}

typedef struct p_vk_util_slot_spec {
    uint8_t buf_slots[8];
    uint8_t tex_slots[4];
    uint8_t smp_slots[4];
    char    entry_names[4][16];
    uint8_t use_bda;
} p_vk_util_slot_spec_t;

#define P_VK_UD ((uint8_t)BS_SMELTER_UTIL_SLOT_DEFAULT)
#define P_VK_UD4 { P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }
#define P_VK_UD8 { P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }
#define P_VK_UE4 { "", "", "", "" }

static constexpr p_vk_util_slot_spec_t kVkUtilTable[24] = {
    [0]                             = { P_VK_UD8, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_NOOP_GFX]      = { P_VK_UD8, P_VK_UD4, P_VK_UD4, { "vs_vk", "fs_vk", "", "" }, 0u },
    [BS_SMELTER_UTIL_NOOP_CS]       = { P_VK_UD8, P_VK_UD4, P_VK_UD4, { "cs_vk", "", "", "" }, 0u },
    [BS_SMELTER_UTIL_NOOP_MESH]     = { P_VK_UD8, P_VK_UD4, P_VK_UD4, { "obj_vk", "mesh_vk", "fs_vk", "" }, 0u },
    [BS_SMELTER_UTIL_NOOP_TESS]     = { P_VK_UD8, P_VK_UD4, P_VK_UD4, { "obj_vk", "mesh_vk", "fs_vk", "" }, 0u },
    [BS_SMELTER_UTIL_TESS_IND]      = { { 19u, 20u, 21u, 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_IND_CLAMP]     = { { 19u, 20u, 21u, 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_FILL_BUF]      = { { 19u, 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_DREZ]          = { P_VK_UD8, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_BLIT]          = { { P_VK_BIND_PUSH_BUF_IDX, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_CLEAR]         = { { P_VK_BIND_PUSH_BUF_IDX, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_CLEAR_MRT]     = { { P_VK_BIND_PUSH_BUF_IDX, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_STANDIN_GFX]   = { P_VK_UD8, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_STANDIN_MESH]  = { P_VK_UD8, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_WIDEN_U8_IB]   = { { 19u, 21u, 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_QUERY_COPY]    = { { 19u, 21u, 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_RT_INST_XFORM] = { { 19u, 20u, 21u, 22u, 23u, 24u, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 1u },
    [BS_SMELTER_UTIL_IREZ]          = { { P_VK_BIND_PUSH_BUF_IDX, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_FAN_IB]        = { { 19u, 20u, 21u, 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_YCBCR]         = { { 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_RT_ENTRY]      = { { 20u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, { "rt_dispatch_vk", "", "", "" }, 0u },
    [BS_SMELTER_UTIL_RT_IND]        = { { 19u, 20u, 21u, 22u, 23u, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 1u },
    [BS_SMELTER_UTIL_REPACK_TEX]    = { { 22u, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD, P_VK_UD }, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
    [BS_SMELTER_UTIL_UNPACK_LEGACY] = { P_VK_UD8, P_VK_UD4, P_VK_UD4, P_VK_UE4, 0u },
};

#undef P_VK_UD
#undef P_VK_UD4
#undef P_VK_UD8
#undef P_VK_UE4

_Static_assert(sizeof(kVkUtilTable) / sizeof(kVkUtilTable[0]) == (size_t)BS_SMELTER_UTIL_UNPACK_LEGACY + 1u,
               "kVkUtilTable out of sync with bs_smelter_util_kind_t");

void p_vk_kit_spirv_util_cfg(bs_smelter_util_kind_t kind, bs_smelter_util_cfg_t *out) {
    if (!out) return;
    uint32_t idx = ((uint32_t)kind <= (uint32_t)BS_SMELTER_UTIL_UNPACK_LEGACY) ? (uint32_t)kind : 0u;
    const p_vk_util_slot_spec_t *sp = &kVkUtilTable[idx];
    out->size = (uint32_t)sizeof(*out);
    for (uint32_t i = 0u; i < 8u; i++) out->buf_slots[i] = sp->buf_slots[i];
    for (uint32_t i = 0u; i < 4u; i++) {
        out->tex_slots[i]   = sp->tex_slots[i];
        out->smp_slots[i]   = sp->smp_slots[i];
        out->entry_names[i] = (sp->entry_names[i][0] != '\0') ? sp->entry_names[i] : NULL;
    }
    out->bda_va_base    = sp->use_bda ? BS_BDA_VA_BASE    : 0ull;
    out->bda_off_mask   = sp->use_bda ? BS_BDA_OFF_MASK   : 0ull;
    out->bda_slot_shift = sp->use_bda ? BS_BDA_SLOT_SHIFT : 0u;
    out->bda_max_slots  = sp->use_bda ? BS_BDA_MAX_SLOTS  : 0u;
}

/* Minimal spirv-val-clean empty fragment shader (`void main() {}`) for masked-sample no-FS PSOs. */
static constexpr uint32_t kVkEmptyFsSpv[32] = {
    0x07230203u, 0x00010000u, 0u, 6u, 0u,
    (2u << 16) | 17u, 1u,
    (3u << 16) | 14u, 0u, 1u,
    (5u << 16) | 15u, 4u, 4u, 0x6E69616Du, 0u,
    (3u << 16) | 16u, 4u, 7u,
    (2u << 16) | 19u, 2u,
    (3u << 16) | 33u, 3u, 2u,
    (5u << 16) | 54u, 2u, 4u, 0u, 3u,
    (2u << 16) | 248u, 5u,
    (1u << 16) | 253u,
    (1u << 16) | 56u,
};

const uint32_t *p_vk_kit_spirv_empty_fs_spv(uint32_t *out_wc) {
    if (out_wc) *out_wc = (uint32_t)(sizeof(kVkEmptyFsSpv) / sizeof(kVkEmptyFsSpv[0]));
    return kVkEmptyFsSpv;
}
