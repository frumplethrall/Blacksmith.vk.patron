/*
 * Blacksmith/patrons/patron_vk/src/p_vk_descriptors.h
 * Layer-1b opaque deep module owning Vulkan DescriptorSetLayouts, PipelineLayouts,
 * DescriptorPools, DescriptorSets, Push Descriptors, Tier-2 Argument Buffer heap & OVF slices,
 * Bindless Texture Map & retargeting, BDA pointer table batching, and Volumetric DS tracking.
 *
 * Pure C11 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_DESCRIPTORS_H
#define P_VK_DESCRIPTORS_H

#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_sync_service_v1     bs_forge_sync_service_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct bs_forge_frame_contract_v1   bs_forge_frame_contract_v1_t;
typedef struct bs_forge_shader_contract_v1  bs_forge_shader_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct bs_core_mem              bs_mem_t;
typedef struct bs_nibbler            bs_nibbler_t;
typedef struct bs_anvil              bs_anvil_t;
typedef struct bs_tongs              bs_tongs_t;
typedef struct bs_cast_vol            bs_cast_vol_t;
typedef struct bs_cast_vol_service_v1 bs_cast_vol_service_v1_t;
typedef struct p_vk_kit_spirv_bind_entry p_vk_kit_spirv_bind_entry_t;
typedef struct bs_tongs_entry         bs_tongs_entry_t;
typedef struct p_vk_images            p_vk_images_t;
typedef struct p_vk_kit_buffer            p_vk_kit_buffer_t;
typedef struct vk_ans_ds_alloc_pkt   vk_ans_ds_alloc_pkt_t;
typedef struct vk_ans_cache_pkt      vk_ans_cache_pkt_t;
typedef struct vk_ds_ctrl_pkt        vk_ds_ctrl_pkt_t;
typedef struct vk_ds_update_pkt      vk_ds_update_pkt_t;
typedef struct vk_cmd_bind_ds_host   vk_cmd_bind_ds_host_t;
typedef struct vk_cmd_push_desc_host vk_cmd_push_desc_host_t;

typedef struct p_vk_descriptors p_vk_descriptors_t;

#define VK_DESC_BP_GFX   0u
#define VK_DESC_BP_COMP  1u
#define VK_DESC_BP_RT    2u
#define VK_DESC_BP_COUNT 3u

typedef struct p_vk_descriptors_deps {
    bs_tongs_t                       *tongs;
    const bs_forge_sync_service_v1_t     *sync_svc;
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_frame_contract_v1_t   *frame;
    const bs_forge_shader_contract_v1_t  *shader_vt;
    p_vk_kit_buffer_t                         *mm;
    bs_nibbler_t           *nibbler;
    bs_anvil_t             *rg;
    bs_cast_vol_t                  *vol;
    const bs_cast_vol_service_v1_t *vol_vt;
    p_vk_images_t           *tex;
    int                     no_argbuf;
    int                     use_spvc;
    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t              (*get_frame_n)(void *cb_ctx);
    int                   (*submit_async)(void *cb_ctx, uint32_t job_kind, const void *data, uint32_t len);
    int                   (*on_ring_exhausted)(void *cb_ctx, uint32_t new_ring);
    void                  (*on_dsl_bindless_log)(void *cb_ctx, const char *line);
    bs_as_id              (*resolve_as)(void *cb_ctx, uint32_t slot, uint32_t gen);
    void                   *cb_ctx;
    uint32_t                job_activate_bindless;
    uint32_t                job_boot_bda;
    uint32_t                job_boot_desc_heap;
} p_vk_descriptors_deps_t;

typedef struct vk_desc_bind_info {
    uint32_t binding;
    uint32_t array_elem;
    uint32_t desc_type;
    uint32_t slot;
    uint32_t gen;
    uint32_t smp_slot;
    uint32_t smp_gen;
    uint32_t buf_offset;
    uint32_t buf_range;
    uint32_t buf_total_size;
    uint32_t flags;
} vk_desc_bind_info_t;

typedef struct vk_desc_bindless_stats {
    uint32_t booted;
    uint32_t hi_elem;
    uint32_t nonzero;
    uint32_t zero_with_vtex;
    uint32_t slice_nonzero[8];
} vk_desc_bindless_stats_t;

typedef struct vk_desc_bindless_entry {
    uint32_t ds_id;
    uint32_t slice;
    uint32_t elem;
    uint32_t canon_vid;
    uint32_t core_slot;
} vk_desc_bindless_entry_t;

typedef int (*vk_desc_bind_iter_fn)(const vk_desc_bind_info_t *b, void *user_ctx);
typedef int (*vk_desc_bindless_iter_fn)(const vk_desc_bindless_entry_t *e, void *user_ctx);

p_vk_descriptors_t *p_vk_descriptors_create(const p_vk_descriptors_deps_t *deps);
void           p_vk_descriptors_destroy(p_vk_descriptors_t *m);

/* Boot helpers & frame/cmdbuf lifecycle */
void     p_vk_descriptors_ensure_desc_heap_booted(p_vk_descriptors_t *m);
void     p_vk_descriptors_ensure_bda_booted(p_vk_descriptors_t *m);
uint32_t p_vk_descriptors_active_ring(const p_vk_descriptors_t *m);
int      p_vk_descriptors_ring_has_allocs(const p_vk_descriptors_t *m);
void     p_vk_descriptors_note_ring_commit(p_vk_descriptors_t *m, uint32_t ring_idx, uint64_t commit_fn);
void     p_vk_descriptors_on_midframe_commit(p_vk_descriptors_t *m, uint64_t commit_fn);
void     p_vk_descriptors_advance_frame_ring(p_vk_descriptors_t *m);
void     p_vk_descriptors_retire_up_to(p_vk_descriptors_t *m, uint64_t done_frame);
void     p_vk_descriptors_reset_cmdbuf_state(p_vk_descriptors_t *m);
void     p_vk_descriptors_prepare_cmdbuf(p_vk_descriptors_t *m, const uint8_t *base, uint32_t byte_len);

/* BDA callback & pending flush */
void p_vk_descriptors_queue_bda_entry(p_vk_descriptors_t *m, uint32_t vbuf_id,
                                 bs_buf_id buf_id, uint32_t base_off);
int  p_vk_descriptors_set_bda_internal(p_vk_descriptors_t *m, uint32_t slot,
                                  bs_buf_id buf_id, uint32_t base_off);
void p_vk_descriptors_flush_bda(p_vk_descriptors_t *m);

/* Bindless retarget callback (wired into p_vk_images) & diagnostics */
void p_vk_descriptors_retarget_bindless_vtex(p_vk_descriptors_t *m, uint32_t canon_vid,
                                        uint32_t new_phys, int clear_vtex);
void p_vk_descriptors_flush_bindless(p_vk_descriptors_t *m);
void p_vk_descriptors_get_bindless_stats(const p_vk_descriptors_t *m, vk_desc_bindless_stats_t *out_stats);
int  p_vk_descriptors_for_each_bindless(const p_vk_descriptors_t *m, vk_desc_bindless_iter_fn cb, void *user_ctx);

/* Overflow buffer (buffer(32..159) -> buffer(28)) */
int  p_vk_descriptors_ovf_needs_flush(const p_vk_descriptors_t *m);
void p_vk_descriptors_flush_ovf(p_vk_descriptors_t *m);
void p_vk_descriptors_set_ovf_entry(p_vk_descriptors_t *m, uint32_t bidx,
                               bs_buf_id buf_id, uint32_t off);
void p_vk_descriptors_invalidate_ovf_bound(p_vk_descriptors_t *m);
void p_vk_descriptors_get_ovf_dirty_masks(const p_vk_descriptors_t *m, uint64_t out_mask[2]);

/* Descriptor control, updates, queries, ID allocation */
uint32_t p_vk_descriptors_alloc_dsl_id(p_vk_descriptors_t *m);
uint32_t p_vk_descriptors_alloc_pl_id(p_vk_descriptors_t *m);
uint32_t p_vk_descriptors_create_pool(p_vk_descriptors_t *m, uint32_t max_sets, uint32_t flags);
void     p_vk_descriptors_alloc_sets(p_vk_descriptors_t *m, uint32_t pool_id, uint32_t count,
                                uint64_t single_dsl_id, const uint32_t *dsl_arr,
                                const uint32_t *var_arr, vk_ans_ds_alloc_pkt_t *out_ans);
void     p_vk_descriptors_query_dsl_support(const uint8_t *raw, uint32_t raw_len,
                                       vk_ans_cache_pkt_t *out_ans);
void     p_vk_descriptors_handle_ctrl(p_vk_descriptors_t *m, const vk_ds_ctrl_pkt_t *p,
                                 const uint8_t *raw, uint32_t raw_len);
void     p_vk_descriptors_handle_update(p_vk_descriptors_t *m, const vk_ds_update_pkt_t *p,
                                   const uint8_t *raw, uint32_t raw_len);

/* Pipeline creation query: copy PipelineLayout argbuf mask & SPIR-V bind map */
int p_vk_descriptors_get_pl_bind_map(const p_vk_descriptors_t *m, uint32_t pl_id,
                                uint32_t *out_argbuf_set_mask,
                                p_vk_kit_spirv_bind_entry_t *out_map, uint32_t max_entries,
                                uint32_t *out_count);

/* Command-buffer descriptor binding & push descriptors */
void p_vk_descriptors_unpack_bind_ds(const vk_cmd_bind_ds_host_t *dh, uint32_t cmd_size,
                                uint32_t *single_id_buf,
                                const uint32_t **out_ds_ids, uint32_t *out_set_cnt,
                                const uint32_t **out_dyn_offs, uint32_t *out_dyn_cnt);
void p_vk_descriptors_bind(p_vk_descriptors_t *m, const vk_cmd_bind_ds_host_t *c, uint32_t cmd_size);
void p_vk_descriptors_bind_prescan(p_vk_descriptors_t *m, const vk_cmd_bind_ds_host_t *c, uint32_t cmd_size);
void p_vk_descriptors_push_desc(p_vk_descriptors_t *m, const vk_cmd_push_desc_host_t *c, uint32_t cmd_size);
int  p_vk_descriptors_activate_bp(p_vk_descriptors_t *m, uint32_t bp);
void p_vk_descriptors_invalidate_active_bp(p_vk_descriptors_t *m);
void p_vk_descriptors_sync_rt_tex_epoch(p_vk_descriptors_t *m);
void p_vk_descriptors_get_bp_argbufs(const p_vk_descriptors_t *m, uint32_t bp, uint8_t out_valid[8], uint32_t out_off[8]);
uint32_t p_vk_descriptors_get_bp_dyn_offsets(const p_vk_descriptors_t *m, uint32_t bp, uint32_t out_offs[32]);
int  p_vk_descriptors_is_bda_booted(const p_vk_descriptors_t *m);
int  p_vk_descriptors_is_bindless_booted(const p_vk_descriptors_t *m);
uint64_t p_vk_descriptors_heap_gpu_addr(const p_vk_descriptors_t *m);
uint64_t p_vk_descriptors_bda_gpu_addr(const p_vk_descriptors_t *m);
uint64_t p_vk_descriptors_bindless_gpu_addr(const p_vk_descriptors_t *m);
int      p_vk_descriptors_bind_bda_table(const p_vk_descriptors_t *m, struct bs_core_cmd_enc *enc,
                                    uint32_t binding_index);
int      p_vk_descriptors_write_batch(const p_vk_descriptors_t *m, bs_buf_id dst_buf,
                                 const bs_tongs_entry_t *ents, uint32_t count);

/* Intra-pass DS cache & prescan state save/restore */
void     p_vk_descriptors_pass_cache_begin(p_vk_descriptors_t *m);
void     p_vk_descriptors_pass_cache_end(p_vk_descriptors_t *m);
void     p_vk_descriptors_rebind_cached_argbufs(const p_vk_descriptors_t *m, uint32_t set_mask);
uint32_t p_vk_descriptors_save_dyn_offsets(const p_vk_descriptors_t *m, uint32_t out_offs[32]);
void     p_vk_descriptors_restore_dyn_offsets(p_vk_descriptors_t *m, const uint32_t offs[32], uint32_t len, int emit_now);

/* Volumetric compute tracking */
int  p_vk_descriptors_has_bound_volumes(const p_vk_descriptors_t *m);
void p_vk_descriptors_vol_sync_for_compute(p_vk_descriptors_t *m);
void p_vk_descriptors_vol_mark_written(p_vk_descriptors_t *m);

/* Read-only descriptor inspection for DAG/liveness/PostFX/copy-elision */
int p_vk_descriptors_ds_is_valid(const p_vk_descriptors_t *m, uint32_t ds_id);
int p_vk_descriptors_ds_is_bindless(const p_vk_descriptors_t *m, uint32_t ds_id);
int p_vk_descriptors_ds_is_argbuf(const p_vk_descriptors_t *m, uint32_t ds_id);
int p_vk_descriptors_ds_has_dyn_bufs(const p_vk_descriptors_t *m, uint32_t ds_id);
int p_vk_descriptors_ds_uses_tex(const p_vk_descriptors_t *m, uint32_t ds_id, uint32_t log_slot);
int p_vk_descriptors_ds_find_tex(const p_vk_descriptors_t *m, uint32_t ds_id, uint32_t binding,
                            uint32_t *out_slot, uint32_t *out_gen);
int p_vk_descriptors_ds_find_ubo(const p_vk_descriptors_t *m, uint32_t ds_id, uint32_t binding,
                            uint32_t *out_vbuf, uint32_t *out_buf_offset, int *out_is_dynamic);
int p_vk_descriptors_resolve_ubo(const p_vk_descriptors_t *m, const uint32_t *ds_ids, uint32_t ds_cnt,
                            uint32_t set_idx, uint32_t binding,
                            const uint32_t *dyn_offs, uint32_t dyn_cnt,
                            uint32_t *out_vbuf, uint64_t *out_byte_off);
int p_vk_descriptors_ds_for_each_binding(const p_vk_descriptors_t *m, uint32_t ds_id,
                                    vk_desc_bind_iter_fn cb, void *user_ctx);
int p_vk_descriptors_ds_for_each_tex_binding(const p_vk_descriptors_t *m, uint32_t ds_id,
                                        vk_desc_bind_iter_fn cb, void *user_ctx);

/* Async boot executors for bindless map, BDA pointer table, and descriptor heap */
int p_vk_descriptors_boot_bindless_gpu(p_vk_descriptors_t *m);
int p_vk_descriptors_boot_bda_gpu(p_vk_descriptors_t *m);
int p_vk_descriptors_boot_heap_gpu(p_vk_descriptors_t *m);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_DESCRIPTORS_H */
