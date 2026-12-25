/*
 * Blacksmith/patrons/patron_vk/src/p_vk_image_layout.h
 * Layer-0 pure leaf: Vulkan image memory requirement and subresource layout math.
 * Pure C11 — ZERO peer .h includes, ZERO header inlines, ZERO mutable state.
 */
#ifndef P_VK_IMAGE_LAYOUT_H
#define P_VK_IMAGE_LAYOUT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1    bs_forge_frame_contract_v1_t;
typedef struct bs_forge_frame_tex_policy_v1  bs_forge_frame_tex_policy_v1_t;
typedef struct vk_create_img_pkt             vk_create_img_pkt_t;
typedef struct vk_upload_img_pkt          vk_upload_img_pkt_t;
typedef struct vk_ask_mem_req_in          vk_ask_mem_req_in_t;
typedef struct vk_ans_mem_req_pkt         vk_ans_mem_req_pkt_t;
typedef struct vk_ask_subres_layout_in    vk_ask_subres_layout_in_t;
typedef struct vk_ans_subres_layout_pkt   vk_ans_subres_layout_pkt_t;

typedef struct vk_tex_copy_stride {
    uint32_t w;
    uint32_t h;
    uint32_t bytes_per_row;
    uint32_t layer_stride;
    uint32_t r_aspect;    /* 0=color, 1=depth, 2=stencil */
    uint32_t base_slice;
    uint32_t slice_count;
} vk_tex_copy_stride_t;

typedef struct vk_img_usage_plan {
    uint32_t width;
    uint32_t height;
    uint32_t usage_flags;
    uint32_t deferred_uf;
    uint32_t policy_flags;
    uint16_t array_layers;
    uint16_t depth;
    uint8_t  is_rt;
    uint8_t  is_cube;
    uint8_t  is_3d;
    uint8_t  is_tier2_bc;
    uint8_t  explicit_transient;
    uint8_t  is_memoryless;
} vk_img_usage_plan_t;

typedef struct vk_img_geom {
    uint32_t vk_format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t mip_levels;
    uint32_t array_layers;
    uint32_t sample_count;
    uint32_t vk_usage;
    uint32_t vk_flags;
    uint8_t  image_type;
    uint8_t  tiling;
    uint8_t  is_3d;
} vk_img_geom_t;

typedef struct vk_linear_region_bytes {
    uint32_t row_bytes;
    uint32_t rows;
    uint32_t dx_bytes;
    uint32_t dy_rows;
} vk_linear_region_bytes_t;

typedef struct vk_view_swiz_plan {
    uint32_t want_fmt;
    uint32_t raw_mtl_swiz;
    uint32_t mtl_swiz;
    int      alias_swiz;
} vk_view_swiz_plan_t;

typedef struct vk_rt_recur {
    uint32_t last_flip_p1;
    uint8_t  streak;
} vk_rt_recur_t;

typedef struct vk_border_shadow_plan {
    uint32_t vw, vh, vd, mc, lc;
    uint32_t src_dim;      /* 0=2D, 1=2DA, 2=3D */
    uint32_t bk_fmt, sh_fmt, bk_uf;
    uint32_t shadow_tt, sh_swiz;
    uint8_t  need_src_view;
    uint8_t  is_b5;
} vk_border_shadow_plan_t;

void p_vk_image_layout_decode_view_swizzle(uint32_t vp_swizzle, uint32_t vp_vk_fmt, int has_parent,
                                           uint32_t par_vk_fmt, uint32_t par_mtl_fmt,
                                           uint32_t par_vk_usage, uint32_t par_usage_flags,
                                           vk_view_swiz_plan_t *out);
void p_vk_image_layout_plan_border_shadow(uint32_t par_w, uint32_t par_h, uint32_t par_d,
                                          uint32_t par_layers, uint32_t par_mtl_fmt, uint32_t par_usage_flags,
                                          int par_is_3d, int par_is_cube,
                                          uint32_t base_mip, uint32_t mip_cnt, uint32_t layer_cnt,
                                          uint32_t raw_vt, uint32_t eff_fmt,
                                          uint32_t raw_mtl_swiz, uint32_t mtl_swiz,
                                          vk_border_shadow_plan_t *out);
void p_vk_image_layout_calc_upload_stride(const bs_forge_frame_contract_v1_t *frame,
                                          uint32_t mtl_fmt, uint32_t img_w, uint32_t img_h,
                                          uint32_t img_layers, int is_3d, int is_packed_422,
                                          const vk_upload_img_pkt_t *up,
                                          vk_tex_copy_stride_t *out_cs, uint32_t *out_dx, uint32_t *out_dy);
[[gnu::const]] int p_vk_image_layout_subres_covers(int w_is_view, int w_is_3d, uint32_t w_bm, uint32_t w_cm,
                                                   uint32_t w_bl, uint32_t w_depth, uint32_t w_layers,
                                                   int t_is_view, int t_is_3d, uint32_t t_bm, uint32_t t_cm,
                                                   uint32_t t_bl, uint32_t t_depth, uint32_t t_layers);

void p_vk_image_layout_calc_mem_req(const bs_forge_frame_contract_v1_t *frame, int is_buf,
                                const vk_ask_mem_req_in_t *in, vk_ans_mem_req_pkt_t *mans);
void p_vk_image_layout_calc_subres(const bs_forge_frame_contract_v1_t *frame,
                               const vk_ask_subres_layout_in_t *in,
                               vk_ans_subres_layout_pkt_t *lans);
void p_vk_image_layout_calc_geom_mem_req(const bs_forge_frame_contract_v1_t *frame,
                                         const vk_img_geom_t *g, uint32_t plane_aspect,
                                         vk_ans_mem_req_pkt_t *mans);
void p_vk_image_layout_calc_geom_subres(const bs_forge_frame_contract_v1_t *frame,
                                        const vk_img_geom_t *g, const vk_ask_subres_layout_in_t *in_opt,
                                        uint32_t aspect, uint32_t mip, uint32_t lay,
                                        vk_ans_subres_layout_pkt_t *lans);
void p_vk_image_layout_plan_usage(const bs_forge_frame_contract_v1_t *frame,
                                  const bs_forge_frame_tex_policy_v1_t *tex_policy,
                                  const vk_create_img_pkt_t *p, uint32_t mtl_fmt,
                                  uint32_t sample_count, uint32_t mip_levels,
                                  int tbdr_opt, int is_swapchain, int allow_lossy,
                                  vk_img_usage_plan_t *out);
uint32_t p_vk_image_layout_resolve_view_type(uint32_t sample_count, int is_3d, int is_cube,
                                             uint32_t par_w, uint32_t par_h, uint32_t par_lays,
                                             uint32_t raw_vt, uint32_t layer_count,
                                             uint32_t *io_base_mip, uint32_t *io_mip_count);
void p_vk_image_layout_calc_linear_region(const bs_forge_frame_contract_v1_t *frame,
                                          uint32_t mtl_fmt, uint32_t aspect_mask,
                                          uint32_t dx, uint32_t dy, uint32_t w, uint32_t h,
                                          vk_linear_region_bytes_t *out);
void p_vk_image_layout_calc_copy_stride(const bs_forge_frame_contract_v1_t *frame,
                                    uint32_t mtl_fmt, uint32_t img_w, uint32_t img_h,
                                    uint32_t img_layers, int is_3d, uint32_t aspect_mask,
                                    uint32_t ext_w, uint32_t ext_h, uint32_t ext_d,
                                    uint32_t buf_row_len, uint32_t buf_img_h,
                                    int32_t off_z, uint32_t base_layer, uint32_t layer_count,
                                    vk_tex_copy_stride_t *out);
void p_vk_image_layout_ycbcr_plane_dims(uint32_t vk_fmt, uint32_t plane_idx, uint32_t img_w, uint32_t img_h,
                                    uint32_t *out_w, uint32_t *out_h, uint32_t *out_mtl_fmt);
int  p_vk_image_layout_rt_is_recurring(const vk_rt_recur_t *st, uint32_t flip_seq);
void p_vk_image_layout_rt_note_pass(vk_rt_recur_t *st, uint32_t flip_seq, int is_rebuilt);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_IMAGE_LAYOUT_H */
