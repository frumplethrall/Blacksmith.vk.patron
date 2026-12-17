/*
 * Blacksmith/patrons/patron_vk/src/p_vk_desc_table.h
 * Layer-1b-leaf opaque deep module owning per-(ds_id, binding) indirect Tier-2
 * descriptor tables (2-level sparse paged CPU store + lazy geometric Tongs GPU
 * handle and parallel size buffers up to 1,000,000 elements), O(D) dirty-page
 * flushes, zero-VRAM HOST_ONLY storage, and O(1) reverse texture retargeting.
 *
 * Pure C23 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_DESC_TABLE_H
#define P_VK_DESC_TABLE_H

#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_tongs                     bs_tongs_t;
typedef struct bs_forge_binding_contract_v1 bs_forge_binding_contract_v1_t;
typedef struct bs_anvil                     bs_anvil_t;
typedef struct bs_nibbler                   bs_nibbler_t;
typedef struct p_vk_kit_buffer              p_vk_kit_buffer_t;
typedef struct p_vk_images                  p_vk_images_t;
typedef struct vk_desc_bind_info            vk_desc_bind_info_t;

typedef struct p_vk_desc_table p_vk_desc_table_t;

typedef struct p_vk_desc_table_deps {
    bs_tongs_t                           *tongs;
    const bs_forge_binding_contract_v1_t *tongs_vt;
    p_vk_kit_buffer_t                    *mm;
    p_vk_images_t                        *tex;
    bs_anvil_t                           *rg;
    bs_nibbler_t                         *nibbler;
    uint64_t                            (*get_frame_n)(void *cb_ctx);
    bs_as_id                            (*resolve_as)(void *cb_ctx, uint32_t slot, uint32_t gen);
    void                                 *cb_ctx;
} p_vk_desc_table_deps_t;

p_vk_desc_table_t *p_vk_desc_table_create(const p_vk_desc_table_deps_t *deps);
void               p_vk_desc_table_destroy(p_vk_desc_table_t *dt, uint64_t retire_frame);

/* Write one concrete descriptor into (ds_id, binding, elem). Returns 1 if GPU table pointer changed. */
int p_vk_desc_table_write(p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                          uint32_t elem, uint32_t max_cap, int host_only, int needs_size_tbl,
                          const vk_desc_bind_info_t *info);

/* O(1) read of stored descriptor state for vkCopyDescriptorSets (returns 1 if slot was written). */
int p_vk_desc_table_get_entry(const p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                              uint32_t elem, vk_desc_bind_info_t *out_info);

/* Ensure non-HOST_ONLY GPU handle/size buffers exist and return their Option A bs_buf_id handles. */
int p_vk_desc_table_ensure_gpu(p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                               uint32_t max_cap, int needs_size_tbl,
                               bs_buf_id *out_handles_buf, bs_buf_id *out_sizes_buf);

int  p_vk_desc_table_has_dirty(const p_vk_desc_table_t *dt);
void p_vk_desc_table_flush_dirty(p_vk_desc_table_t *dt);

void p_vk_desc_table_release_ds(p_vk_desc_table_t *dt, uint32_t ds_id, uint64_t retire_frame);
void p_vk_desc_table_retarget_vtex(p_vk_desc_table_t *dt, uint32_t canon_vid, int clear_vtex);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_DESC_TABLE_H */
