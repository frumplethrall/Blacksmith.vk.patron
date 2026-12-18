/*
 * Blacksmith/patrons/patron_vk/src/p_vk_abi_maps.h
 * ARM64 Forge Vulkan -> Metal/Core translation tables (pure C23, ZERO Vulkan/Metal headers).
 * Pure declarations only — ZERO static / static inline functions.
 */
#ifndef P_VK_ABI_MAPS_H
#define P_VK_ABI_MAPS_H

#include "bs_abi_handles.h"

#include <stdint.h>

struct bs_core_cmd_enc;
typedef struct bs_core_pass_desc    bs_core_pass_desc_t;
typedef struct bs_core_pass_ext     bs_core_pass_ext_t;
typedef struct bs_core_blit_copy    bs_core_blit_copy_t;
typedef struct bs_core_texture_desc bs_core_texture_desc_t;
typedef struct bs_anvil                    bs_anvil_t;
typedef struct bs_temper_profile           bs_temper_profile_t;
typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct vk_create_sampler_pkt vk_create_sampler_pkt_t;
typedef struct vk_wire_blend_att     vk_wire_blend_att_t;

#define VK_MTL_FMT_CLASS_NONE   0u
#define VK_MTL_FMT_CLASS_FLOAT  1u
#define VK_MTL_FMT_CLASS_UNORM8 2u
#define VK_MTL_FMT_CLASS_UINT   3u
#define VK_MTL_FMT_CLASS_SINT   4u

/* Canonical YCbCr format descriptor (layout_kind: 1=2plane, 2=3plane, 3=G8B8G8R8, 4=B8G8R8G8). */
typedef struct vk_ycbcr_fmt_info {
    uint32_t vk_fmt;
    uint8_t  plane_count;
    uint8_t  layout_kind;
    uint8_t  chroma_div_x;
    uint8_t  chroma_div_y;
    uint16_t plane_mtl_fmt[3];
    uint16_t plane_vk_fmt[3];
} vk_ycbcr_fmt_info_t;

/* Virtual primitive topology code for VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN (lowered to
 * BS_CORE_PRIM_TRIANGLE + U32 IB by vk_pass_prescan + BS_SMELTER_UTIL_FAN_IB). */
#define VK_PRIM_TRIANGLE_FAN    5u

/* Canonical Vulkan pipeline stage masks (Sync1 & Sync2). */
#define VK_STAGE_MASK_FRAG_PRODUCER 0x00018780ull         /* FRAG|EARLY|LATE|COLOR_ATT|ALL_GFX|ALL_CMD */
#define VK_STAGE_MASK_PRE_RASTER    0x000000700019807Eull /* DRAW_IND|VTX_IN|VS|TCS|TES|GS|TASK|MESH|ALL_GFX|ALL_CMD|SYNC2_PRE */
#define VK_STAGE_MASK_GFX_PRODUCER  0x00000070001987FCull
#define VK_STAGE_MASK_TRANSFER_ALL  0x0000000F00001000ull /* TRANSFER|SYNC2_COPY|RESOLVE|BLIT|CLEAR */
#define VK_STAGE_MASK_NON_GFX_DST   0x0000000F12211800ull /* COMPUTE|TRANSFER|ALL_CMD|RT|AS|AS_COPY|SYNC2_XFER */

[[gnu::const]] uint32_t vk_map_vk_fmt_to_mtl(uint32_t f);
[[gnu::const]] uint32_t vk_map_vk_rgb_texbuf_fmt_to_mtl(uint32_t f);
[[gnu::const]] uint32_t vk_map_swapchain_vk_fmt_to_mtl(uint32_t vk_format);
[[gnu::const]] uint32_t vk_map_vtx_fmt_legacy(uint32_t f);
[[gnu::const]] uint32_t vk_map_vtx_fmt_to_mtl(uint32_t f);
[[gnu::const]] uint32_t vk_map_color_write_mask(uint32_t m);
[[gnu::const]] uint32_t vk_map_blend_factor(uint32_t f);
uint32_t vk_mtl_fmt_view_group(const bs_forge_frame_contract_v1_t *frame, uint32_t f);
int      vk_mtl_fmts_view_compatible(const bs_forge_frame_contract_v1_t *frame, uint32_t src_fmt, uint32_t view_fmt);
int      vk_mtl_fmts_srgb_pair(const bs_forge_frame_contract_v1_t *frame, uint32_t a, uint32_t b);
[[gnu::const]] uint32_t vk_map_swizzle_ch(uint32_t sw, uint32_t ident_mtl);
void     vk_mtl_norm_fmt_swizzle(uint32_t vk_fmt, uint32_t mtl_fmt, int ds_ok, int bgra4_view, uint32_t sw[4]);
[[gnu::const]] int      vk_mtl_fmt_has_alpha0_border_errata(uint32_t mtl_fmt);
[[gnu::const]] uint32_t vk_mtl_compose_a8_swizzle(uint32_t mtl_swiz);
[[gnu::const]] int      vk_fmt_is_native_metal_host(uint32_t f);
[[gnu::const]] uint32_t vk_pack_mtl_blend_factors(uint32_t raw_vk_bf);
void     vk_pack_wire_blend_att(const vk_wire_blend_att_t *ba, uint32_t *out_blend_enable,
                                uint32_t *out_blend_factors, uint32_t *out_write_mask);
[[gnu::const]] int      vk_mtl_fmt_is_depth_stencil(uint32_t pf);
int      vk_mtl_fmt_is_srgb(const bs_forge_frame_contract_v1_t *frame, uint32_t pf);
int      vk_mtl_fmt_is_bc(const bs_forge_frame_contract_v1_t *frame, uint32_t pf);
uint32_t vk_mtl_fmt_bpp(const bs_forge_frame_contract_v1_t *frame, uint32_t pf);
int      vk_mtl_fmt_supports_shader_write(const bs_forge_frame_contract_v1_t *frame, uint32_t pf);
int      vk_mtl_fmt_supports_render_target(const bs_forge_frame_contract_v1_t *frame, uint32_t pf);
int      vk_mtl_fmt_supports_msaa(const bs_forge_frame_contract_v1_t *frame, uint32_t pf);
[[gnu::const]] int      vk_mtl_fmt_supports_pfv(uint32_t pf);
[[gnu::const]] int      vk_mtl_fmt_needs_no_gpu_opt(uint32_t pf);
uint32_t vk_mtl_extended_usage_backing_fmt(const bs_forge_frame_contract_v1_t *frame,
                                           uint32_t vk_fmt, uint32_t mtl_fmt,
                                           uint32_t vk_usage, uint32_t vk_flags);
[[gnu::const]] uint8_t  vk_fmt_cap_class_host(uint32_t f);
[[gnu::const]] uint32_t vk_mtl_fmt_classify(uint32_t pf);
[[gnu::const]] uint8_t  vk_mtl_fmt_logic_class(uint32_t mtl_fmt);
void                    vk_fill_fs_att_logic_fmts(int depth_only, uint32_t color_fmt, uint32_t extra_cnt,
                                                  const uint32_t *extra_fmts, uint8_t out_logic[8]);
uint64_t                vk_pack_fs_logic_key(uint8_t enable, uint8_t op, int depth_only, uint32_t color_fmt,
                                             uint32_t extra_cnt, const uint32_t *extra_fmts);
[[gnu::const]] int      vk_mtl_fmt_is_integer(uint32_t pf);
[[gnu::const]] int      vk_mtl_fmt_is_32bit_float(uint32_t pf);
[[gnu::const]] int      vk_mtl_fmt_is_32bit_color(uint32_t pf);
void     vk_fmt_features_host(const bs_forge_frame_contract_v1_t *frame, uint32_t core_caps_flags,
                              uint32_t core_hw_features, uint32_t vk_fmt,
                              uint64_t *out_lin, uint64_t *out_opt, uint64_t *out_buf);
[[gnu::const]] uint32_t vk_map_topology_to_core(uint32_t vk_topo);
[[gnu::const]] uint32_t vk_map_topology_to_pso_flag(uint32_t vk_topo);
[[gnu::const]] uint16_t vk_pack_fs_cm(uint16_t color_out_mask, uint8_t fs_tbdr_flags);
[[gnu::const]] uint32_t vk_unpack_fs_tbdr_pso_flags(uint16_t fs_cm);
[[gnu::const]] uint32_t vk_fs_compile_flags(uint32_t pso_flags, uint32_t sample_mask_kill);
[[gnu::const]] uint32_t vk_prim_count_for_topo(uint32_t vk_topo, uint32_t vcnt, uint32_t patch_cp);
[[gnu::const]] int      vk_topo_needs_ib_expand(uint32_t vk_topo);
[[gnu::const]] uint32_t vk_ib_widen_kind(uint8_t ib_is_u8, uint8_t ib_is_u32,
                                         uint8_t is_tess, uint8_t vk_topo, uint8_t prim_restart);
[[gnu::const]] uint32_t vk_calc_point_depth_bias_bits(uint32_t depth_fmt, float bias, float clamp, float depth_range);
[[gnu::const]] uint32_t vk_pack_wide_line_half_ndc(float line_width, float vp_w, float vp_h);
[[gnu::const]] uint32_t vk_topo_expand_out_verts(uint32_t vk_topo);
[[gnu::const]] uint32_t vk_topo_expand_core_prim(uint32_t vk_topo);
[[gnu::const]] uint32_t vk_map_cull_to_core(uint32_t vk_cull);
[[gnu::const]] uint32_t vk_map_load_op_to_core(uint32_t vk_load);
[[gnu::const]] uint32_t vk_map_store_op_to_core(uint32_t vk_store);
[[gnu::const]] int      vk_dt_is_sampled_image(uint32_t dt);
[[gnu::const]] int      vk_dt_is_texture(uint32_t dt);
[[gnu::const]] int      vk_dt_is_buffer(uint32_t dt);
[[gnu::const]] int      vk_dt_is_dynamic_buf(uint32_t dt);
[[gnu::const]] int      vk_dt_is_storage_write(uint32_t dt);
[[gnu::const]] int      vk_dt_needs_size_tbl(uint32_t dt);
void     vk_mtl_align_bufview_offset(uint32_t byte_off, uint32_t bpp, uint32_t hw_align,
                                     uint32_t *out_aligned_off, uint32_t *out_texel_shift);
void     vk_clip_signed_scissor(int32_t x, int32_t y, uint32_t w, uint32_t h,
                                uint32_t *ox, uint32_t *oy, uint32_t *ow, uint32_t *oh);
void     vk_normalize_viewport_y(float in_y, float in_h, float *out_y, float *out_h, uint32_t *out_is_neg);
[[gnu::const]] int      vk_viewport_covers_extent(float vx, float vy, float vw, float vh, uint32_t ext_w, uint32_t ext_h);
void     vk_mtl_sanitize_tex_desc(const bs_forge_frame_contract_v1_t *frame,
                                  const bs_temper_profile_t *tp,
                                  bs_core_texture_desc_t *at);
void     vk_mtl_decode_sampler_desc(const vk_create_sampler_pkt_t *p, uint32_t *out_linear, uint32_t *out_clamp);
[[gnu::const]] const char *vk_fe_op_name(uint32_t op_id);
int      vk_mtl_ycbcr_fmt_info(uint32_t vk_fmt, vk_ycbcr_fmt_info_t *out);
[[gnu::const]] int vk_mtl_ycbcr_plane_idx(uint32_t aspect_mask);
void     vk_mtl_unorm_channel_bits(uint32_t vk_fmt, uint8_t out_bits[3]);

/* Shared Anvil pass/blit Option A handle packers for patron_vk. */
typedef bs_tex_id (*vk_mtl_resolve_tex_fn)(const void *ctx, uint32_t slot, uint32_t gen);
int         vk_mtl_emit_pass(const bs_forge_frame_contract_v1_t *frame, bs_anvil_t *anvil,
                             vk_mtl_resolve_tex_fn resolve_tex, const void *tex_ctx,
                             struct bs_core_cmd_enc *enc, const bs_core_pass_desc_t *desc,
                             const bs_core_pass_ext_t *ext, bs_buf_id vis_buf_id,
                             bs_rate_map_id rate_map_id);
int         vk_mtl_emit_blit(const bs_forge_frame_contract_v1_t *frame, bs_anvil_t *anvil,
                             vk_mtl_resolve_tex_fn resolve_tex, const void *tex_ctx,
                             struct bs_core_cmd_enc *enc, const bs_core_blit_copy_t *cp,
                             bs_buf_id src_buf, bs_buf_id dst_buf);

#endif /* P_VK_ABI_MAPS_H */
