/*
 * Blacksmith/patrons/patron_vk/src/p_vk_images.h
 * Layer-1a opaque deep module owning virtual Vulkan images/views/buffer-views,
 * Tier-2 texture LRU, TBDR memoryless promotion/demotion, Metal texture sanitization,
 * linear-image GPU sync, memory/subresource layout queries, and virtual VkSampler dedup.
 *
 * Pure C11 — ZERO struct bodies, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_IMAGES_H
#define P_VK_IMAGES_H

#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "bs_cast_vol.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_images                   p_vk_images_t;
typedef struct p_vk_kit_buffer                   p_vk_kit_buffer_t;
typedef struct bs_nibbler                   bs_nibbler_t;
typedef struct bs_forge_sync_service_v1     bs_forge_sync_service_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct bs_forge_temper_service_v1   bs_forge_temper_service_v1_t;
typedef struct vk_smp_info                  vk_smp_info_t;

typedef void (*vk_tex_bindless_retarget_fn)(void *cb_ctx, uint32_t canon_vid,
                                            uint32_t new_phys_slot, int clear_vtex);
typedef struct bs_core_cmd_enc *(*vk_tex_get_enc_fn)(void *cb_ctx);
typedef void (*vk_tex_quiesce_fn)(void *cb_ctx, uint32_t flags);
typedef uint64_t (*vk_tex_safe_retire_fn)(void *cb_ctx);

typedef struct p_vk_images_deps {
    const bs_forge_sync_service_v1_t     *sync_svc;
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_temper_service_v1_t   *temper_svc;
    const bs_forge_frame_contract_v1_t   *frame;
    const bs_forge_frame_tex_policy_v1_t    *tex_policy;
    const bs_forge_frame_heap_alias_v1_t    *heap_alias;
    const bs_forge_frame_upload_policy_v1_t *upload_policy;
    p_vk_kit_buffer_t                         *mm;
    bs_anvil_t             *rg;
    bs_anvil_stream_t      *anvil_stream;
    bs_cast_vol_t          *vol;
    const bs_cast_vol_service_v1_t *vol_vt;
    int                     tbdr_opt;
    int                     allow_lossy;
    vk_tex_get_enc_fn       get_enc_fn;
    vk_tex_quiesce_fn       quiesce_fn;
    vk_tex_safe_retire_fn   safe_retire_fn;
    void                   *enc_cb_ctx;
    bs_nibbler_t           *nibbler;   /* Physical re-creation reports (capture mode only) */
} p_vk_images_deps_t;

/* Read-only snapshot DTO returned by p_vk_images_get_info(). */
typedef struct vk_tex_info {
    uint32_t phys_slot;
    uint32_t phys_gen;
    uint32_t width;
    uint32_t height;
    uint32_t pixel_format;
    uint32_t mip_levels;
    uint32_t sample_count;
    uint32_t parent_vtex;
    uint32_t vk_format;
    uint32_t vk_usage;
    uint32_t vk_flags;
    uint32_t vol_shadow_slot;
    uint32_t vol_shadow_gen;
    uint32_t real_view_ref_cnt;
    uint32_t view_ref_cnt;
    uint16_t array_layers;
    uint16_t depth;
    uint16_t view_base_mip;
    uint16_t view_base_layer;
    uint32_t view_swizzle;
    float    view_min_lod;
    uint8_t  view_tex_type;
    uint8_t  image_type;
    uint8_t  tiling;
    uint8_t  is_tier2_bc;
    uint8_t  is_memoryless;
    uint8_t  explicit_transient;
    uint8_t  is_view;
    uint8_t  is_bufview;
    uint8_t  is_alias;
    uint8_t  is_rt;
    uint8_t  is_cube;
    uint8_t  is_3d;
    uint8_t  uploaded;
    uint8_t  is_swapchain;
    uint8_t  plane_count;
    uint8_t  is_packed_422;
    uint8_t  is_ycbcr_view;
} vk_tex_info_t;

#define VK_TEX_SHADOW_NONE          0u
#define VK_TEX_SHADOW_YCBCR         1u
#define VK_TEX_SHADOW_BORDER_RGBA8  2u
#define VK_TEX_SHADOW_BORDER_BGR5A1 3u

typedef struct vk_ycbcr_sync_item {
    uint32_t            view_vtex;
    uint32_t            dst_phys_slot;
    uint32_t            dst_phys_gen;
    uint32_t            src_phys_slot[3];
    uint32_t            src_phys_gen[3];
    uint32_t            parent_vtex;
    uint32_t            parent_epoch;
    uint32_t            dst_w;
    uint32_t            dst_h;
    uint32_t            dst_d;
    uint32_t            dst_layers;
    uint32_t            dst_mips;
    uint32_t            src_base_mip;
    uint32_t            src_base_layer;
    uint32_t            parent_vk_fmt;
    uint32_t            view_swizzle;
    uint8_t             src_is_array;
    uint8_t             dst_is_array;
    uint8_t             plane_count;
    uint8_t             layout_kind;
    uint8_t             chroma_div_x;
    uint8_t             chroma_div_y;
    uint8_t             shadow_kind; /* VK_TEX_SHADOW_* */
    uint8_t             src_dim;     /* 0=2D, 1=2DA, 2=3D (border repack) */
    vk_wire_ycbcr_cfg_t cfg;
} vk_ycbcr_sync_item_t;

p_vk_images_t *p_vk_images_create(const p_vk_images_deps_t *deps);
void          p_vk_images_destroy(p_vk_images_t *tm);

void p_vk_images_set_bindless_retarget(p_vk_images_t *tm, vk_tex_bindless_retarget_fn fn, void *cb_ctx);
void p_vk_images_set_swapchain_state(p_vk_images_t *tm, uint32_t width, uint32_t height,
                                    uint32_t mtl_fmt, uint32_t rt_gen, uint32_t depth_gen);
uint32_t p_vk_images_swapchain_mtl_fmt(const p_vk_images_t *tm);
int  p_vk_images_is_swapchain(const p_vk_images_t *tm, uint32_t vtex_id);
int  p_vk_images_phys_valid(uint32_t phys_slot);
int  p_vk_images_slot_is_rg_managed(uint32_t phys_slot);

/* ID allocation & resource lifecycle */
uint32_t p_vk_images_alloc_id(p_vk_images_t *tm);
int      p_vk_images_create_image(p_vk_images_t *tm, const vk_create_img_pkt_t *p, uint64_t host_frame_n);
int      p_vk_images_create_image_view(p_vk_images_t *tm, const vk_create_img_view_pkt_t *p, uint64_t host_frame_n);
int      p_vk_images_create_bufview(p_vk_images_t *tm, const vk_create_bufview_pkt_t *p,
                                   bs_buf_id buf_id, uint32_t buf_base_off, uint64_t host_frame_n);
uint32_t p_vk_images_bufview_texel_shift(const p_vk_images_t *tm, uint32_t vtex_id);
void     p_vk_images_upload_image(p_vk_images_t *tm, const vk_upload_img_pkt_t *p, uint64_t host_frame_n);
void     p_vk_images_destroy_tex(p_vk_images_t *tm, uint32_t vtex_id, uint64_t retire_after_frame,
                                uint64_t host_frame_n, int recycle_id);
void     p_vk_images_register_sparse_tex(p_vk_images_t *tm, uint32_t slot, uint32_t gen, bs_tex_id tid,
                                        uint32_t width, uint32_t height, uint32_t mtl_fmt, uint32_t usage_flags);

/* Memory binding, linear-image sync & Vulkan queries */
typedef struct vk_linear_buf_copy_desc {
    bs_buf_id src_buf;
    uint32_t  src_slot;
    uint32_t  src_gen;
    uint64_t src_base_off;
    uint32_t aspect_mask;
    uint32_t mip;
    uint32_t dx;
    uint32_t dy;
    uint32_t w;
    uint32_t h;
    uint32_t src_bpr;
    uint32_t src_layer_stride;
    uint32_t base_slice;
    uint32_t slice_cnt;
} vk_linear_buf_copy_desc_t;

int  p_vk_images_bind_mem(p_vk_images_t *tm, uint32_t vtex_id, uint32_t mem_id, uint64_t mem_off,
                         uint32_t plane_aspect);
void p_vk_images_sync_linear_img(p_vk_images_t *tm, uint32_t vtex_id, int is_readback, uint64_t host_frame_n);
void p_vk_images_sync_linear_mem(p_vk_images_t *tm, uint32_t mem_id, uint64_t host_frame_n);
int  p_vk_images_copy_buf_to_linear_slab(p_vk_images_t *tm, uint32_t vtex_id, const vk_linear_buf_copy_desc_t *d);
void p_vk_images_mark_uploaded(p_vk_images_t *tm, uint32_t vtex_id);
void p_vk_images_mark_written(p_vk_images_t *tm, uint32_t vtex_id);
void p_vk_images_bump_all_ycbcr_epochs(p_vk_images_t *tm);
int  p_vk_images_has_ycbcr_views(const p_vk_images_t *tm);
uint32_t p_vk_images_resolve_plane(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t aspect_mask);
uint32_t p_vk_images_collect_dirty_ycbcr(p_vk_images_t *tm, uint64_t host_frame_n,
                                        vk_ycbcr_sync_item_t *out_items, uint32_t cap);
void p_vk_images_mark_ycbcr_synced(p_vk_images_t *tm, uint32_t view_vtex, uint32_t epoch);
void p_vk_images_query_mem_req(const p_vk_images_t *tm, int is_buf, uint32_t vtex_id, uint32_t plane_aspect,
                              const vk_ask_mem_req_in_t *in_opt, vk_ans_mem_req_pkt_t *out_ans);
void p_vk_images_query_subres_layout(const p_vk_images_t *tm, uint32_t vtex_id,
                                    const vk_ask_subres_layout_in_t *in_opt,
                                    vk_ans_subres_layout_pkt_t *out_ans);

/* Resolution, promotion/demotion, subresource aliasing & queries */
typedef int (*vk_tex_visit_fn)(uint32_t vtex_id, const vk_tex_info_t *info, void *user_ctx);
int      p_vk_images_get_info(const p_vk_images_t *tm, uint32_t vtex_id, vk_tex_info_t *out_info);
void     p_vk_images_for_each_live(const p_vk_images_t *tm, vk_tex_visit_fn fn, void *user_ctx);
uint32_t p_vk_images_canonical(const p_vk_images_t *tm, uint32_t vtex_id);
uint32_t p_vk_images_root_image(const p_vk_images_t *tm, uint32_t vtex_id);
uint32_t p_vk_images_sample_count(const p_vk_images_t *tm, uint32_t vtex_id);
uint32_t p_vk_images_peek_phys(const p_vk_images_t *tm, uint32_t vtex_id);
uint32_t p_vk_images_peek_phys_rg(const p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id);
uint32_t p_vk_images_peek_sampled_phys_rg(const p_vk_images_t *tm, const bs_anvil_t *rg,
                                          uint32_t vtex_id, uint32_t *out_canon_vid);
int      p_vk_images_peek_phys_atomic(const p_vk_images_t *tm, uint32_t vtex_id,
                                     uint32_t *out_slot, uint32_t *out_gen);
int      p_vk_images_peek_phys_rg_atomic(const p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id,
                                        uint32_t *out_slot, uint32_t *out_gen);
uint32_t p_vk_images_rg_slot(p_vk_images_t *tm, uint32_t vtex_id, uint32_t gen,
                            uint64_t host_frame_n, uint32_t *out_gen);
void      p_vk_images_resolve(p_vk_images_t *tm, uint32_t vtex_id, uint32_t gen,
                             uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen);
void      p_vk_images_resolve_rg(p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id, uint32_t gen,
                                uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen);
void      p_vk_images_resolve_sampled_rg(p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id, uint32_t gen,
                                         uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen);
bs_tex_id p_vk_images_resolve_id(const p_vk_images_t *tm, uint32_t phys_slot, uint32_t phys_gen);
bs_tex_id p_vk_images_resolve_id_cb(const void *tm_ctx, uint32_t phys_slot, uint32_t phys_gen);
void      p_vk_images_set_ext_tex_id(p_vk_images_t *tm, uint32_t phys_slot, uint32_t phys_gen,
                                    bs_tex_id tid, uint64_t retire_serial);
void      p_vk_images_destroy_ext_tex_id(p_vk_images_t *tm, uint32_t phys_slot, uint32_t phys_gen,
                                        uint64_t retire_serial);
int       p_vk_images_ensure_resolve_tmp(p_vk_images_t *tm, uint32_t w, uint32_t h, uint32_t mtl_fmt,
                                         uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen);
int       p_vk_images_ensure_3d_stage(p_vk_images_t *tm, uint32_t idx, uint32_t w, uint32_t h,
                                      uint32_t layers, uint32_t mtl_fmt, uint32_t samples,
                                      uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen);
int       p_vk_images_ensure_fb_stage(p_vk_images_t *tm, const uint32_t *excl_slots, uint32_t excl_cnt,
                                      uint32_t w, uint32_t h,
                                      uint32_t mips, uint32_t layers, uint32_t mtl_fmt,
                                      uint32_t samples, uint32_t tex_type, uint64_t host_frame_n,
                                      uint32_t *out_slot, uint32_t *out_gen);
int       p_vk_images_ensure_postfx_out(p_vk_images_t *tm, uint32_t w, uint32_t h,
                                        uint32_t mtl_fmt, uint64_t host_frame_n,
                                        uint32_t *out_gen);
void      p_vk_images_release_transient_slot(p_vk_images_t *tm, uint32_t phys_slot,
                                             uint64_t host_frame_n);
void      p_vk_images_unbind_transient_slot(p_vk_images_t *tm, uint32_t phys_slot);
void      p_vk_images_on_end_frame(p_vk_images_t *tm);
typedef struct p_vk_images_stats {
    uint32_t t2_used;
    uint32_t t2_live;
    uint32_t t2_evictions;
    uint32_t t2_alloc_fails;
} p_vk_images_stats_t;

void     p_vk_images_ensure_phys(p_vk_images_t *tm, uint32_t vtex_id, uint64_t host_frame_n);
void     p_vk_images_promote_usage(p_vk_images_t *tm, uint32_t vtex_id, uint32_t add_bits);
void     p_vk_images_ensure_usage(p_vk_images_t *tm, uint32_t vtex_id, uint32_t need_bits);
int      p_vk_images_note_upload(p_vk_images_t *tm, uint32_t vtex_id, int full_overwrite);
int      p_vk_images_demote_memoryless(p_vk_images_t *tm, uint32_t vtex_id);
void     p_vk_images_note_pass_use(p_vk_images_t *tm, uint32_t vtex_id, int transient_only);
int      p_vk_images_try_promote_memless(p_vk_images_t *tm, uint32_t vtex_id);
int      p_vk_images_is_recurring_rt(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t flip_seq);
void     p_vk_images_note_rt_pass(p_vk_images_t *tm, uint32_t vtex_id, uint32_t flip_seq, int is_rebuilt);
int       p_vk_images_same_image(const p_vk_images_t *tm, uint32_t a, uint32_t b);
uint8_t   p_vk_images_tex_kind(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t vgen);
bs_tex_id p_vk_images_resolve_blit_src(p_vk_images_t *tm, uint32_t vtex_id, uint32_t vgen,
                                       uint64_t host_frame_n, uint8_t *out_tex_kind);
int       p_vk_images_is_msaa_array(const p_vk_images_t *tm, uint32_t vtex_id);
int      p_vk_images_covers_subresource(const p_vk_images_t *tm, uint32_t writer, uint32_t target);
void     p_vk_images_retire_up_to(p_vk_images_t *tm, uint64_t done_frame);
uint32_t p_vk_images_rebind_epoch(const p_vk_images_t *tm);
void     p_vk_images_get_stats(const p_vk_images_t *tm, p_vk_images_stats_t *out_stats);
void     p_vk_images_sanitize_desc(const p_vk_images_t *tm, bs_core_texture_desc_t *at);

/* Bindless map refcount bookkeeping (used by descriptor manager) */
void p_vk_images_bindless_get(const p_vk_images_t *tm, uint32_t canon_vid,
                             uint32_t *out_ref_cnt, uint32_t *out_elem);
void p_vk_images_bindless_set(p_vk_images_t *tm, uint32_t canon_vid,
                             uint32_t ref_cnt, uint32_t elem);
void p_vk_images_bindless_ref(p_vk_images_t *tm, uint32_t canon_vid, int delta, uint32_t elem);
void p_vk_images_on_rg_remap(p_vk_images_t *tm, uint32_t log_slot, uint32_t new_phys_slot);

/* Virtual VkSampler deduplication engine (Option A bs_smp_id via forge_resource) */
uint32_t  p_vk_images_alloc_smp_id(p_vk_images_t *tm, uint32_t *out_gen);
int       p_vk_images_smp_create(p_vk_images_t *tm, const vk_create_sampler_pkt_t *p, uint64_t host_frame_n);
void      p_vk_images_smp_destroy(p_vk_images_t *tm, uint32_t vsmp, uint32_t vgen,
                                 uint64_t retire_after_frame, uint64_t host_frame_n);
bs_smp_id p_vk_images_smp_resolve(const p_vk_images_t *tm, uint32_t vsmp, uint32_t vgen);
int       p_vk_images_smp_get_info(const p_vk_images_t *tm, uint32_t vsmp, vk_smp_info_t *out_info);
void      p_vk_images_smp_retire_up_to(p_vk_images_t *tm, uint64_t done_frame);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_IMAGES_H */
