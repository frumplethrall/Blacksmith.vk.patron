/*
 * Blacksmith/patrons/patron_vk/kit_spirv/src/p_vk_kit_spirv_xfb.hpp
 * Layer 1b/2b helper: VK_EXT_transform_feedback SPIR-V output layout extraction
 * and unified GPU capture emission for VS-only, TES-only, and multi-stream GS pipelines.
 */
#ifndef P_VK_KIT_SPIRV_XFB_HPP
#define P_VK_KIT_SPIRV_XFB_HPP

#include "p_vk_kit_spirv_internal.hpp"

namespace forge_air {

struct XfbField {
  uint8_t  buf          = 0u;    /* XfbBuffer 0..3 */
  uint8_t  stream       = 0u;    /* Stream 0..3 */
  uint16_t byte_off     = 0u;    /* Byte offset within XFB vertex record */
  uint32_t spv_tid      = 0u;    /* Scalar or vector SPIR-V leaf type ID */
  int32_t  builtin      = -1;    /* BuiltIn ID if built-in, else -1 */
  uint32_t builtin_idx  = 0u;    /* Element index for ClipDistance/CullDistance */
  uint32_t var_id       = 0u;    /* Owning OpVariable ID */
  uint32_t agg_leaf_idx = 0u;    /* Leaf index in agg_allocas when is_agg == true */
  bool     is_agg       = false;
  int32_t  location     = -1;    /* Vulkan Location for EmbedIoLayout lookup */
  uint32_t component    = 0u;    /* Vulkan Component 0..3 */
  uint32_t pack_off     = 0u;    /* Packed byte offset for TES threadgroup staging */
};

struct XfbLayout {
  bool                    active = false;
  uint32_t                buf_stride[4]      = {0u, 0u, 0u, 0u};
  uint8_t                 stream_buf_mask[4] = {0u, 0u, 0u, 0u};
  uint32_t                stream_pack_bytes[4] = {0u, 0u, 0u, 0u};
  bs_mem::Vec<XfbField>   fields;
};

struct XfbGsStreamState {
  ValueId              strip_len_al{};
  ValueId              det_emitted_al{};
  uint32_t             fixed_prim_count = 0u;
  bs_mem::Vec<uint32_t> field_indices;
  bs_mem::Vec<ValueId> prev0_als;
  bs_mem::Vec<ValueId> prev1_als;
};

struct XfbGsState {
  XfbLayout        layout;
  uint8_t          gs_out_topo = 0u; /* 0=tristrip, 1=linestrip, 2=points */
  ValueId          xfb_flags{};
  ValueId          ctrl_addr{};      /* i64 GPU VA of p_vk_kit_spirv_xfb_ctrl_t */
  ValueId          det_inv_idx{};    /* Optional deterministic invocation index (flat_p * invocs + inv_id) */
  XfbGsStreamState streams[4];
};

XfbLayout build_xfb_layout(const SpvLowerer &spv);
bool      spv_var_has_xfb_user_out(const SpvLowerer &spv, uint32_t vid);
uint32_t  spv_var_output_stream(const SpvLowerer &spv, uint32_t vid);

/* Store xfb header { flat_prim_or_0, xfb_flags, ctrl_lo, ctrl_hi } from tdp[9..11] into pay[hdr_off..hdr_off+15]. */
void emit_store_tdp_xfb_pay(Module &mod, Builder &b, ValueId tdp, ValueId pay_i8,
                            int32_t hdr_off, ValueId flat_prim_val);

/* Load { xfb_flags, ctrl_addr_u64 } from pay[hdr_off+4..hdr_off+15]. */
void emit_load_pay_xfb_ctrl(Module &mod, Builder &b, ValueId pay_i8, int32_t hdr_off,
                            ValueId &out_flags, ValueId &out_ctrl_addr);

/* Return 0 when P_VK_XFB_CTRL_FLAG_RASTER_DISCARD is set in xfb_flags, else raw_pc. */
ValueId emit_xfb_raster_prim_count(Module &mod, Builder &b, ValueId raw_pc, bool has_xfb, ValueId xfb_flags);

/* Deterministic VS-only XFB capture from cp_base (addrspace 6, un-flipped clip-space outputs). */
void emit_xfb_vs_prim(const SpvLowerer &vs_l, Module &mod, Builder &b,
                      ValueId cp_base, const EmbedIoLayout &cp_lay, const XfbLayout &xfb,
                      uint32_t in_verts, ValueId flat_prim_id, ValueId xfb_flags, ValueId ctrl_addr);

/* Statically prove per-stream fixed emitted primitive counts for a GS entry span (0 = dynamic). */
void scan_gs_xfb_static_prim_counts(const SpvLowerer &gs_l, uint32_t gs_pos, uint32_t gs_end,
                                    uint8_t out_topo, uint32_t out_counts[4]);

/* Multi-stream GS XFB state init, EmitStreamVertex capture, and EndStreamPrimitive reset. */
void init_xfb_gs_state(const SpvLowerer &gs_l, Module &mod, Builder &b,
                       const XfbLayout &xfb, uint8_t gs_out_topo,
                       ValueId xfb_flags, ValueId ctrl_addr, XfbGsState &out,
                       ValueId det_inv_idx = {}, const uint32_t *fixed_prims = nullptr);
void emit_xfb_gs_vertex(const SpvLowerer &gs_l, LowerCtx &c, uint32_t stream);
void emit_xfb_gs_end_prim(LowerCtx &c, uint32_t stream);

/* TES-only XFB capture: pack vertex fields into tg_xfb (addrspace 3), then write assembled prim. */
void emit_xfb_tes_pack_vtx(const SpvLowerer &tes_l, LowerCtx &ec, ValueId tg_xfb,
                           ValueId vi, const XfbLayout &xfb);
void emit_xfb_tes_prim(const SpvLowerer &tes_l, Module &mod, Builder &b,
                       ValueId tg_xfb, const XfbLayout &xfb, uint32_t vpp,
                       const ValueId *vidxs, ValueId xfb_flags, ValueId ctrl_addr);

}  // namespace forge_air

#endif /* P_VK_KIT_SPIRV_XFB_HPP */
