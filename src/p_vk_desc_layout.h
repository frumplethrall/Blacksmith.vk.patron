/*
 * Blacksmith/patrons/patron_vk/src/p_vk_desc_layout.h
 * Layer-1b-leaf opaque module owning Vulkan DescriptorSetLayout (DSL) and PipelineLayout (PL)
 * tables, Tongs Tier-2 ArgBuf layout planning, and Vulkan §14.2.2 bind-map slot packing.
 *
 * Pure C11 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef VK_DESC_LAYOUT_H
#define VK_DESC_LAYOUT_H

#include "p_vk_internal.h"
#include "bs_abi_vk_wire.h"
#include "p_vk_kit_spirv.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_binding_contract_v1 bs_forge_binding_contract_v1_t;
typedef struct vk_desc_layout vk_desc_layout_t;

/* Non-owning read-only view of a compiled DSL for fast binding/updating inside p_vk_descriptors. */
typedef struct vk_desc_dsl_view {
    uint32_t                  flags; /* bit0=argbuf, bit1=uab, bit2=arr_dyn, bit3=bindless, bit4=push, bit5=host_only, bit6=ind_table */
    uint32_t                  argbuf_bytes;
    uint32_t                  argbuf_size_id;
    uint32_t                  argbuf_sz_off;
    uint32_t                  dyn_buf_count;
    uint32_t                  bindless_first_binding;
    uint32_t                  bl_count;
    uint32_t                  bl_bindings[VK_BINDLESS_MAX_SLICES];
    uint32_t                  decl_count;
    const vk_wire_dsl_decl_t *decls;
    uint32_t                  imm_count;
    const vk_wire_dsl_imm_t  *imms;
} vk_desc_dsl_view_t;

typedef struct vk_desc_layout_deps {
    int                                   no_argbuf;
    const bs_forge_binding_contract_v1_t *tongs_vt;
    void (*on_dsl_bindless_log)(void *cb_ctx, const char *line);
    void *cb_ctx;
} vk_desc_layout_deps_t;

vk_desc_layout_t *vk_desc_layout_create(const vk_desc_layout_deps_t *deps);
void              vk_desc_layout_destroy(vk_desc_layout_t *l);

/* DSL lifecycle & queries */
uint32_t vk_desc_layout_alloc_dsl_id(vk_desc_layout_t *l);
void     vk_desc_layout_create_dsl(vk_desc_layout_t *l, const uint8_t *raw, uint32_t raw_len);
void     vk_desc_layout_destroy_dsl(vk_desc_layout_t *l, uint32_t dsl_id);
void     vk_desc_layout_dsl_retain(vk_desc_layout_t *l, uint32_t dsl_id);
void     vk_desc_layout_dsl_release(vk_desc_layout_t *l, uint32_t dsl_id);
void     vk_desc_layout_query_dsl_support(const uint8_t *raw, uint32_t raw_len,
                                          vk_ans_cache_pkt_t *out_ans);
int      vk_desc_layout_get_dsl(const vk_desc_layout_t *l, uint32_t dsl_id,
                                vk_desc_dsl_view_t *out_view);
int      vk_desc_layout_dsl_is_bindless(const vk_desc_layout_t *l, uint32_t dsl_id);
int      vk_desc_layout_has_any_bindless(const vk_desc_layout_t *l);
int      vk_desc_layout_dsl_has_ind_table(const vk_desc_layout_t *l, uint32_t dsl_id);
int      vk_desc_layout_dsl_is_argbuf(const vk_desc_layout_t *l, uint32_t dsl_id);
int      vk_desc_layout_dsl_bl_slice(const vk_desc_dsl_view_t *dsl, uint32_t binding);
const vk_wire_dsl_decl_t *vk_desc_layout_dsl_find_decl(const vk_desc_dsl_view_t *dsl, uint32_t binding);
int      vk_desc_layout_dsl_has_imm(const vk_desc_dsl_view_t *dsl, uint32_t binding, uint32_t array_elem);
void     vk_desc_layout_resolve_elem(const vk_desc_dsl_view_t *dsl,
                                     uint32_t base_bind, uint32_t base_elem, uint32_t offset,
                                     uint32_t *out_bind, uint32_t *out_elem);

/* PipelineLayout lifecycle & queries */
uint32_t vk_desc_layout_alloc_pl_id(vk_desc_layout_t *l);
void     vk_desc_layout_create_pl(vk_desc_layout_t *l, const uint8_t *raw, uint32_t raw_len);
void     vk_desc_layout_destroy_pl(vk_desc_layout_t *l, uint32_t pl_id);
int      vk_desc_layout_get_pl_bind_map(const vk_desc_layout_t *l, uint32_t pl_id,
                                        uint32_t *out_argbuf_set_mask,
                                        p_vk_kit_spirv_bind_entry_t *out_map, uint32_t max_entries,
                                        uint32_t *out_count);
int      vk_desc_layout_pl_set_uses_argbuf(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx);
uint32_t vk_desc_layout_pl_set_dyn_base(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx);
uint32_t vk_desc_layout_pl_lookup_msl(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx,
                                      uint32_t binding, uint32_t array_elem, uint32_t kind);
int      vk_desc_layout_pl_get_push_dsl(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx,
                                        vk_desc_dsl_view_t *out_view);

#ifdef __cplusplus
}
#endif

#endif /* VK_DESC_LAYOUT_H */
