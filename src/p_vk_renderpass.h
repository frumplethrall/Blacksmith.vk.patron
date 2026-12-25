/*
 * Blacksmith/patrons/patron_vk/src/p_vk_renderpass.h
 * Layer-1b opaque deep module owning Vulkan RenderPass, Framebuffer, DynamicRendering
 * attachment resolution, subrect clear conversion, stencil-view redirection, and active RP state.
 *
 * Pure C11 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_RENDERPASS_H
#define P_VK_RENDERPASS_H

#include "bs_core_abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_anvil                        bs_anvil_t;
typedef struct bs_forge_frame_hsr_deferred_v1  bs_forge_frame_hsr_deferred_v1_t;
typedef struct p_vk_images                     p_vk_images_t;
typedef struct vk_cmd_hdr                  vk_cmd_hdr_t;
typedef struct vk_cmd_begin_pass           vk_cmd_begin_pass_t;
typedef struct vk_cmd_begin_rp_host        vk_cmd_begin_rp_host_t;
typedef struct vk_cmd_begin_rendering_host vk_cmd_begin_rendering_host_t;
typedef struct vk_cmd_clear_att            vk_cmd_clear_att_t;
typedef struct vk_rp_ctrl_pkt              vk_rp_ctrl_pkt_t;

typedef struct p_vk_renderpass p_vk_renderpass_t;

typedef struct p_vk_renderpass_deps {
    bs_anvil_t                             *rg;
    const bs_forge_frame_hsr_deferred_v1_t *hsr_def;
    p_vk_images_t                          *tex;
    void        (*get_swap_info)(void *cb_ctx, uint32_t *out_w, uint32_t *out_h, uint32_t *out_mtl_fmt);
    void         *cb_ctx;
} p_vk_renderpass_deps_t;

p_vk_renderpass_t *p_vk_renderpass_create(const p_vk_renderpass_deps_t *deps);
void         p_vk_renderpass_destroy(p_vk_renderpass_t *m);

/* Clear color format encoding utility */
void vk_rp_encode_clear_color_mtl(uint32_t mf, const uint32_t raw[4], float out_rgba[4]);

/* RenderPass & Framebuffer host table management */
uint32_t p_vk_renderpass_alloc_rp_id(p_vk_renderpass_t *m);
uint32_t p_vk_renderpass_alloc_fb_id(p_vk_renderpass_t *m);
void     p_vk_renderpass_handle_ctrl(p_vk_renderpass_t *m, const vk_rp_ctrl_pkt_t *p,
                               const uint8_t *raw, uint32_t raw_len);

/* Pipeline creation query: resolve subpass color attachment formats, deferred fusion & view mask */
int p_vk_renderpass_get_subpass_color_formats(const p_vk_renderpass_t *m, uint32_t rp_id, uint32_t subpass,
                                        uint32_t *out_c0_fmt,
                                        uint32_t out_extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1],
                                        uint32_t *out_extra_cnt);
int p_vk_renderpass_get_subpass_fusion(const p_vk_renderpass_t *m, uint32_t rp_id, uint32_t subpass,
                                       uint32_t *out_c0_fmt,
                                       uint32_t out_extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1],
                                       uint32_t *out_extra_cnt,
                                       int8_t out_color_out_slot[BS_CORE_MAX_COLOR_ATTS],
                                       int8_t out_color_in_slot[BS_CORE_MAX_COLOR_ATTS]);
int      p_vk_renderpass_try_fused_next_subpass(p_vk_renderpass_t *m);
int      p_vk_renderpass_is_active_fused(const p_vk_renderpass_t *m);
uint32_t p_vk_renderpass_active_fused_span(const p_vk_renderpass_t *m);
uint32_t p_vk_renderpass_get_active_fused_inputs(const p_vk_renderpass_t *m,
                                                 uint32_t out_vtex[BS_CORE_MAX_COLOR_ATTS]);
uint32_t p_vk_renderpass_get_subpass_view_mask(const p_vk_renderpass_t *m, uint32_t rp_id, uint32_t subpass);
uint32_t p_vk_renderpass_peek_cmd_view_mask(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch);

/* Command-buffer lookahead header resolution (pure read-only) */
const vk_cmd_begin_pass_t *p_vk_renderpass_decode_begin_pass(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch,
                                                       vk_cmd_begin_pass_t *out_tmp);
int p_vk_renderpass_resolve_hdr(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch,
                          vk_cmd_begin_pass_t *out_bp);
int p_vk_renderpass_resolve_hdr_ex(const p_vk_renderpass_t *m, const vk_cmd_hdr_t *ch,
                             vk_cmd_begin_pass_t *out_bp,
                             int *out_is_subrect, uint32_t *out_post_clr_mask,
                             int32_t *out_area_x, int32_t *out_area_y,
                             uint32_t *out_area_w, uint32_t *out_area_h);

/* Active RenderPass lifecycle & DynamicRendering pass synthesis (view_offset=0, view_mask=0 for N=1) */
int  p_vk_renderpass_begin_rp(p_vk_renderpass_t *m, const vk_cmd_begin_rp_host_t *rh,
                        vk_cmd_begin_pass_t *out_bp,
                        int *out_is_subrect, uint32_t *out_sub_clr_mask,
                        vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt);
int  p_vk_renderpass_begin_rp_view(p_vk_renderpass_t *m, const vk_cmd_begin_rp_host_t *rh,
                             uint32_t view_offset, uint32_t view_mask, int is_first_view,
                             vk_cmd_begin_pass_t *out_bp,
                             int *out_is_subrect, uint32_t *out_sub_clr_mask,
                             vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt);
void p_vk_renderpass_next_subpass(p_vk_renderpass_t *m, vk_cmd_begin_pass_t *out_bp);
void p_vk_renderpass_next_subpass_view(p_vk_renderpass_t *m, uint32_t view_offset, uint32_t view_mask,
                                 int advance_subpass, vk_cmd_begin_pass_t *out_bp,
                                 int *out_is_subrect, uint32_t *out_sub_clr_mask,
                                 vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt);
void p_vk_renderpass_get_active_area(const p_vk_renderpass_t *m, uint32_t *out_x, uint32_t *out_y,
                                     uint32_t *out_w, uint32_t *out_h);
void p_vk_renderpass_end_rp(p_vk_renderpass_t *m);
int  p_vk_renderpass_begin_dyn(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                         vk_cmd_begin_pass_t *out_bp,
                         int *out_is_subrect, uint32_t *out_sub_clr_mask,
                         vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt);
int  p_vk_renderpass_begin_dyn_view(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                              uint32_t view_offset, vk_cmd_begin_pass_t *out_bp,
                              int *out_is_subrect, uint32_t *out_sub_clr_mask,
                              vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt);
int  p_vk_renderpass_begin_dyn_view_ex(const p_vk_renderpass_t *m, const vk_cmd_begin_rendering_host_t *dr,
                                 uint32_t view_offset, int preserve_stitch_ops,
                                 vk_cmd_begin_pass_t *out_bp,
                                 int *out_is_subrect, uint32_t *out_sub_clr_mask,
                                 vk_cmd_clear_att_t *out_sub_clrs, uint32_t *out_sub_clr_cnt);

/* DAG eligibility query */
int p_vk_renderpass_is_simple_single_subpass(const p_vk_renderpass_t *m, uint32_t rp_id);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_RENDERPASS_H */
