/*
 * Blacksmith/patrons/patron_vk/src/p_vk_ext_registry.h
 * Private build-time generated Vulkan 1.4 extension registry contract
 * (populated from Khronos vk.xml into build/gen/p_vk_ext_registry_gen.c).
 *
 * Pure C23 leaf header inside patrons/patron_vk/src/ (zero peer includes,
 * zero mutable state, zero Core/Metal leakage).
 */
#ifndef P_VK_EXT_REGISTRY_H
#define P_VK_EXT_REGISTRY_H

#include <stdint.h>

typedef struct p_vk_ext_desc {
    const char *name;
    uint32_t    spec_version;
    uint8_t     is_device;       /* 0 = instance extension, 1 = device extension */
    uint8_t     req_fake_nv;     /* 1 = advertise only when fake_nv spoof is enabled */
    uint16_t    dep_offset;      /* start offset in k_p_vk_ext_deps[] */
    uint16_t    dep_count;       /* count of required registry-index dependencies */
    uint32_t    req_core_flags;  /* ALL bits required in bs_core_caps_t.flags */
    uint32_t    req_hw_features; /* ALL bits required in bs_core_caps_t.hw_features */
    uint64_t    req_feat_core;   /* ALL bits required in vk_ans_props_pkt_t.feat_core */
    uint32_t    req_feat_v11;    /* ALL bits required in vk_ans_props_pkt_t.feat_v11 */
    uint32_t    req_feat_v12;    /* ALL bits required in vk_ans_props_pkt_t.feat_v12 */
    uint32_t    req_feat_v13;    /* ALL bits required in vk_ans_props_pkt_t.feat_v13 */
    uint32_t    req_feat_v14;    /* ALL bits required in vk_ans_props_pkt_t.feat_v14 */
} p_vk_ext_desc_t;

extern const p_vk_ext_desc_t k_p_vk_ext_registry[];
extern const uint32_t        k_p_vk_ext_registry_count;
extern const uint16_t        k_p_vk_ext_deps[];

#endif /* P_VK_EXT_REGISTRY_H */
