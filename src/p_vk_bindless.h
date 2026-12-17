/*
 * Blacksmith/patrons/patron_vk/src/p_vk_bindless.h
 * Layer-1b-leaf opaque deep module owning per-(ds_id, slice) Vulkan bindless
 * texture indirection tables, dirty-pair Tongs batch flushes, O(1) reverse
 * texture-retarget bookkeeping, and Core bindless table activation lifecycle.
 *
 * Pure C23 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_BINDLESS_H
#define P_VK_BINDLESS_H

#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_tongs                       bs_tongs_t;
typedef struct bs_forge_binding_contract_v1   bs_forge_binding_contract_v1_t;
typedef struct bs_forge_resource_service_v1   bs_forge_resource_service_v1_t;
typedef struct bs_anvil                       bs_anvil_t;
typedef struct bs_nibbler                     bs_nibbler_t;
typedef struct p_vk_images                    p_vk_images_t;
typedef struct vk_desc_bindless_stats         vk_desc_bindless_stats_t;
typedef struct vk_desc_bindless_entry         vk_desc_bindless_entry_t;

typedef struct p_vk_bindless p_vk_bindless_t;

typedef struct p_vk_bindless_deps {
    bs_tongs_t                           *tongs;
    const bs_forge_binding_contract_v1_t *tongs_vt;
    const bs_forge_resource_service_v1_t *res_svc;
    p_vk_images_t                        *tex;
    bs_anvil_t                           *rg;
    bs_nibbler_t                         *nibbler;
    uint32_t                              job_activate_bindless;
    uint64_t                            (*get_frame_n)(void *cb_ctx);
    int                                 (*submit_async)(void *cb_ctx, uint32_t job_kind,
                                                        const void *data, uint32_t len);
    void                                 *cb_ctx;
} p_vk_bindless_deps_t;

p_vk_bindless_t *p_vk_bindless_create(const p_vk_bindless_deps_t *deps);
void             p_vk_bindless_destroy(p_vk_bindless_t *bl, uint64_t retire_frame);

void      p_vk_bindless_ensure_booted(p_vk_bindless_t *bl);
int       p_vk_bindless_boot_gpu(p_vk_bindless_t *bl);
int       p_vk_bindless_is_booted(const p_vk_bindless_t *bl);

bs_buf_id p_vk_bindless_ensure_table(p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice,
                                     uint32_t cap_elems, int *out_created);
int       p_vk_bindless_bind_vtex(p_vk_bindless_t *bl, uint32_t ds_id, uint32_t dsl_id,
                                  uint32_t slice, uint32_t elem, uint32_t cap_elems,
                                  uint32_t raw_vid);
int       p_vk_bindless_copy_elem(p_vk_bindless_t *bl, uint32_t src_ds, uint32_t src_slice,
                                  uint32_t src_elem, uint32_t dst_ds, uint32_t dst_dsl,
                                  uint32_t dst_slice, uint32_t dst_elem, uint32_t dst_cap);
void      p_vk_bindless_patch_legacy(p_vk_bindless_t *bl, uint32_t elem,
                                     uint32_t new_slot, uint32_t exp_old);
void      p_vk_bindless_release_ds(p_vk_bindless_t *bl, uint32_t ds_id, uint64_t retire_frame);
void      p_vk_bindless_retarget_vtex(p_vk_bindless_t *bl, uint32_t canon_vid,
                                      uint32_t new_phys, int clear_vtex);

int       p_vk_bindless_has_dirty(const p_vk_bindless_t *bl);
void      p_vk_bindless_flush_dirty(p_vk_bindless_t *bl);
bs_buf_id p_vk_bindless_bound_buf(const p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice);
uint64_t  p_vk_bindless_gpu_addr(const p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice);
void      p_vk_bindless_get_stats(const p_vk_bindless_t *bl, vk_desc_bindless_stats_t *out_stats);
int       p_vk_bindless_for_each(const p_vk_bindless_t *bl,
                                 int (*cb)(const vk_desc_bindless_entry_t *e, void *user_ctx),
                                 void *user_ctx);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_BINDLESS_H */
