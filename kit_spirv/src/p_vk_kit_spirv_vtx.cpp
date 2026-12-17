/*
 * Blacksmith/patrons/patron_vk/kit_spirv/src/p_vk_kit_spirv_vtx.cpp
 * Layer 1c: Metal 4 software pull-vertex decoder (MTLVertexFormat 0..53 + synthetic Vulkan pull 54..89) & stage input loader.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv_fp64.hpp"

namespace forge_air {

namespace {

enum : uint8_t {
  kPullSigned  = 1u << 0,
  kPullNorm    = 1u << 1,
  kPullScaled  = 1u << 2,
  kPullSwapRB  = 1u << 3,
  kPullFloat64 = 1u << 4,
};

struct PullDecodeCtx;
struct PullFmtEntry;
using PullDecodeFn = void (*)(PullDecodeCtx &, const PullFmtEntry &);

struct PullFmtEntry {
  PullDecodeFn fn;        /* nullptr = unsupported MTLVertexFormat */
  uint8_t      ncomp;     /* 1..4 */
  uint8_t      elem_bits; /* 8, 16, or 32 */
  uint8_t      flags;     /* kPullSigned | kPullNorm | kPullScaled | kPullSwapRB */
};

struct PullDecodeCtx {
  Module  &mod;
  Builder &b;
  ValueId  vbp;
  ValueId  boff;
  ValueId  comps[4];
  uint32_t ncomp = 0u;
  char     ckind = 'f'; /* 'f'=float, 'i'=int32, 'u'=uint32 */

  ValueId load_scalar(uint32_t off_b, TypeId ty, uint32_t align) {
    ValueId a = (off_b == 0u) ? boff : b.binop(Op::Add, boff, mod.c_i32((int32_t)off_b));
    return emit_buf_load(mod, b, vbp, 1u, a, ty, align);
  }
  ValueId clamp_snorm(ValueId x) {
    ValueId neg1 = mod.c_float(-1.0f);
    return b.select(b.fcmp(FCmpPred::OLt, x, neg1), neg1, x);
  }
};

void decode_int_lanes(PullDecodeCtx &d, const PullFmtEntry &e) {
  const bool is_signed = (e.flags & kPullSigned) != 0u;
  const bool is_norm   = (e.flags & kPullNorm)   != 0u;
  const bool is_scaled = (e.flags & kPullScaled) != 0u;
  const uint32_t bytes = e.elem_bits / 8u;
  const TypeId load_ty = (e.elem_bits == 8u)  ? d.mod.ty_i8()
                       : (e.elem_bits == 16u) ? d.mod.ty_i16() : d.mod.ty_i32();
  const float inv_max  = (e.elem_bits == 8u)  ? (is_signed ? (1.0f / 127.0f)   : (1.0f / 255.0f))
                       : (e.elem_bits == 16u) ? (is_signed ? (1.0f / 32767.0f) : (1.0f / 65535.0f))
                                              : 1.0f;
  d.ncomp = e.ncomp;
  d.ckind = (is_norm || is_scaled) ? 'f' : (is_signed ? 'i' : 'u');
  for (uint32_t i = 0u; i < e.ncomp; i++) {
    ValueId v = d.load_scalar(i * bytes, load_ty, bytes);
    if (e.elem_bits < 32u) v = d.b.cast(is_signed ? Op::SExt : Op::ZExt, v, d.mod.ty_i32());
    if (is_norm || is_scaled) {
      v = d.b.cast(is_signed ? Op::SIToFP : Op::UIToFP, v, d.mod.ty_float());
      if (is_norm) {
        v = d.b.binop(Op::FMul, v, d.mod.c_float(inv_max));
        if (is_signed) v = d.clamp_snorm(v);
      }
    }
    d.comps[i] = v;
  }
  if ((e.flags & kPullSwapRB) != 0u && e.ncomp >= 3u) bs_mem::swap_val(d.comps[0], d.comps[2]);
}

void decode_fp_lanes(PullDecodeCtx &d, const PullFmtEntry &e) {
  const bool is_f16 = (e.elem_bits == 16u);
  const uint32_t bytes = is_f16 ? 2u : 4u;
  const TypeId load_ty = is_f16 ? d.mod.ty_half() : d.mod.ty_float();
  d.ncomp = e.ncomp;
  d.ckind = 'f';
  for (uint32_t i = 0u; i < e.ncomp; i++) {
    ValueId v = d.load_scalar(i * bytes, load_ty, bytes);
    d.comps[i] = is_f16 ? d.b.cast(Op::FPExt, v, d.mod.ty_float()) : v;
  }
}

void decode_pack_1010102(PullDecodeCtx &d, const PullFmtEntry &e) {
  const bool is_signed = (e.flags & kPullSigned) != 0u;
  const bool is_norm   = (e.flags & kPullNorm)   != 0u;
  const bool swap_rb   = (e.flags & kPullSwapRB) != 0u;
  ValueId w = d.load_scalar(0u, d.mod.ty_i32(), 4u);
  auto unpack10 = [&](int sh) -> ValueId {
    ValueId raw = is_signed
        ? d.b.binop(Op::AShr, d.b.binop(Op::Shl, w, d.mod.c_i32(22 - sh)), d.mod.c_i32(22))
        : d.b.binop(Op::And, sh ? d.b.binop(Op::LShr, w, d.mod.c_i32(sh)) : w, d.mod.c_i32(1023));
    ValueId f = d.b.cast(is_signed ? Op::SIToFP : Op::UIToFP, raw, d.mod.ty_float());
    if (!is_norm) return f;
    f = d.b.binop(Op::FMul, f, d.mod.c_float(is_signed ? (1.0f / 511.0f) : (1.0f / 1023.0f)));
    return is_signed ? d.clamp_snorm(f) : f;
  };
  ValueId a2_raw = d.b.binop(is_signed ? Op::AShr : Op::LShr, w, d.mod.c_i32(30));
  ValueId a2 = d.b.cast(is_signed ? Op::SIToFP : Op::UIToFP, a2_raw, d.mod.ty_float());
  if (is_norm) a2 = is_signed ? d.clamp_snorm(a2) : d.b.binop(Op::FMul, a2, d.mod.c_float(1.0f / 3.0f));
  d.comps[swap_rb ? 2 : 0] = unpack10(0);
  d.comps[1]               = unpack10(10);
  d.comps[swap_rb ? 0 : 2] = unpack10(20);
  d.comps[3]               = a2;
  d.ncomp = 4u;
  d.ckind = 'f';
}

void decode_64bit_lanes(PullDecodeCtx &d, const PullFmtEntry &e) {
  d.ncomp = e.ncomp;
  d.ckind = (e.flags & kPullFloat64) ? 'd' : ((e.flags & kPullSigned) ? 'I' : 'U');
  for (uint32_t i = 0u; i < e.ncomp; i++) {
    d.comps[i] = d.load_scalar(i * 8u, d.mod.ty_i64(), 8u);
  }
}

/* Read-only O(1) dispatch table indexed by Metal MTLVertexFormat (0..53) + synthetic Vulkan pull codes (54..89). */
static constexpr PullFmtEntry kPullFmtTable[90] = {
  /*  0 Invalid */                    { nullptr,             0u,  0u, 0u },
  /*  1 UChar2 */                     { decode_int_lanes,    2u,  8u, 0u },
  /*  2 UChar3 */                     { decode_int_lanes,    3u,  8u, 0u },
  /*  3 UChar4 */                     { decode_int_lanes,    4u,  8u, 0u },
  /*  4 Char2 */                      { decode_int_lanes,    2u,  8u, kPullSigned },
  /*  5 Char3 */                      { decode_int_lanes,    3u,  8u, kPullSigned },
  /*  6 Char4 */                      { decode_int_lanes,    4u,  8u, kPullSigned },
  /*  7 UChar2Normalized */           { decode_int_lanes,    2u,  8u, kPullNorm },
  /*  8 UChar3Normalized */           { decode_int_lanes,    3u,  8u, kPullNorm },
  /*  9 UChar4Normalized */           { decode_int_lanes,    4u,  8u, kPullNorm },
  /* 10 Char2Normalized */            { decode_int_lanes,    2u,  8u, kPullSigned | kPullNorm },
  /* 11 Char3Normalized */            { decode_int_lanes,    3u,  8u, kPullSigned | kPullNorm },
  /* 12 Char4Normalized */            { decode_int_lanes,    4u,  8u, kPullSigned | kPullNorm },
  /* 13 UShort2 */                    { decode_int_lanes,    2u, 16u, 0u },
  /* 14 UShort3 */                    { decode_int_lanes,    3u, 16u, 0u },
  /* 15 UShort4 */                    { decode_int_lanes,    4u, 16u, 0u },
  /* 16 Short2 */                     { decode_int_lanes,    2u, 16u, kPullSigned },
  /* 17 Short3 */                     { decode_int_lanes,    3u, 16u, kPullSigned },
  /* 18 Short4 */                     { decode_int_lanes,    4u, 16u, kPullSigned },
  /* 19 UShort2Normalized */          { decode_int_lanes,    2u, 16u, kPullNorm },
  /* 20 UShort3Normalized */          { decode_int_lanes,    3u, 16u, kPullNorm },
  /* 21 UShort4Normalized */          { decode_int_lanes,    4u, 16u, kPullNorm },
  /* 22 Short2Normalized */           { decode_int_lanes,    2u, 16u, kPullSigned | kPullNorm },
  /* 23 Short3Normalized */           { decode_int_lanes,    3u, 16u, kPullSigned | kPullNorm },
  /* 24 Short4Normalized */           { decode_int_lanes,    4u, 16u, kPullSigned | kPullNorm },
  /* 25 Half2 */                      { decode_fp_lanes,     2u, 16u, 0u },
  /* 26 Half3 */                      { decode_fp_lanes,     3u, 16u, 0u },
  /* 27 Half4 */                      { decode_fp_lanes,     4u, 16u, 0u },
  /* 28 Float */                      { decode_fp_lanes,     1u, 32u, 0u },
  /* 29 Float2 */                     { decode_fp_lanes,     2u, 32u, 0u },
  /* 30 Float3 */                     { decode_fp_lanes,     3u, 32u, 0u },
  /* 31 Float4 */                     { decode_fp_lanes,     4u, 32u, 0u },
  /* 32 Int */                        { decode_int_lanes,    1u, 32u, kPullSigned },
  /* 33 Int2 */                       { decode_int_lanes,    2u, 32u, kPullSigned },
  /* 34 Int3 */                       { decode_int_lanes,    3u, 32u, kPullSigned },
  /* 35 Int4 */                       { decode_int_lanes,    4u, 32u, kPullSigned },
  /* 36 UInt */                       { decode_int_lanes,    1u, 32u, 0u },
  /* 37 UInt2 */                      { decode_int_lanes,    2u, 32u, 0u },
  /* 38 UInt3 */                      { decode_int_lanes,    3u, 32u, 0u },
  /* 39 UInt4 */                      { decode_int_lanes,    4u, 32u, 0u },
  /* 40 Int1010102Normalized */       { decode_pack_1010102, 4u, 32u, kPullSigned | kPullNorm },
  /* 41 UInt1010102Normalized */      { decode_pack_1010102, 4u, 32u, kPullNorm },
  /* 42 UChar4Normalized_BGRA */      { decode_int_lanes,    4u,  8u, kPullNorm | kPullSwapRB },
  /* 43 Reserved */                   { nullptr,             0u,  0u, 0u },
  /* 44 Reserved */                   { nullptr,             0u,  0u, 0u },
  /* 45 UChar */                      { decode_int_lanes,    1u,  8u, 0u },
  /* 46 Char */                       { decode_int_lanes,    1u,  8u, kPullSigned },
  /* 47 UCharNormalized */            { decode_int_lanes,    1u,  8u, kPullNorm },
  /* 48 CharNormalized */             { decode_int_lanes,    1u,  8u, kPullSigned | kPullNorm },
  /* 49 UShort */                     { decode_int_lanes,    1u, 16u, 0u },
  /* 50 Short */                      { decode_int_lanes,    1u, 16u, kPullSigned },
  /* 51 UShortNormalized */           { decode_int_lanes,    1u, 16u, kPullNorm },
  /* 52 ShortNormalized */            { decode_int_lanes,    1u, 16u, kPullSigned | kPullNorm },
  /* 53 Half */                       { decode_fp_lanes,     1u, 16u, 0u },
  /* 54 A2R10G10B10_UNORM_PACK32 */   { decode_pack_1010102, 4u, 32u, kPullNorm | kPullSwapRB },
  /* 55 A2R10G10B10_SNORM_PACK32 */   { decode_pack_1010102, 4u, 32u, kPullSigned | kPullNorm | kPullSwapRB },
  /* 56 A2B10G10R10_USCALED_PACK32 */ { decode_pack_1010102, 4u, 32u, kPullScaled },
  /* 57 A2B10G10R10_SSCALED_PACK32 */ { decode_pack_1010102, 4u, 32u, kPullSigned | kPullScaled },
  /* 58 A2R10G10B10_USCALED_PACK32 */ { decode_pack_1010102, 4u, 32u, kPullScaled | kPullSwapRB },
  /* 59 A2R10G10B10_SSCALED_PACK32 */ { decode_pack_1010102, 4u, 32u, kPullSigned | kPullScaled | kPullSwapRB },
  /* 60 R8G8B8A8_USCALED */           { decode_int_lanes,    4u,  8u, kPullScaled },
  /* 61 R8G8B8A8_SSCALED */           { decode_int_lanes,    4u,  8u, kPullSigned | kPullScaled },
  /* 62 B8G8R8A8_USCALED */           { decode_int_lanes,    4u,  8u, kPullScaled | kPullSwapRB },
  /* 63 B8G8R8A8_SSCALED */           { decode_int_lanes,    4u,  8u, kPullSigned | kPullScaled | kPullSwapRB },
  /* 64 R16G16B16A16_USCALED */       { decode_int_lanes,    4u, 16u, kPullScaled },
  /* 65 R16G16B16A16_SSCALED */       { decode_int_lanes,    4u, 16u, kPullSigned | kPullScaled },
  /* 66 R64_UINT */                   { decode_64bit_lanes,  1u, 64u, 0u },
  /* 67 R64_SINT */                   { decode_64bit_lanes,  1u, 64u, kPullSigned },
  /* 68 R64_SFLOAT */                 { decode_64bit_lanes,  1u, 64u, kPullFloat64 },
  /* 69 R64G64_UINT */                { decode_64bit_lanes,  2u, 64u, 0u },
  /* 70 R64G64_SINT */                { decode_64bit_lanes,  2u, 64u, kPullSigned },
  /* 71 R64G64_SFLOAT */              { decode_64bit_lanes,  2u, 64u, kPullFloat64 },
  /* 72 R64G64B64_UINT */             { decode_64bit_lanes,  3u, 64u, 0u },
  /* 73 R64G64B64_SINT */             { decode_64bit_lanes,  3u, 64u, kPullSigned },
  /* 74 R64G64B64_SFLOAT */           { decode_64bit_lanes,  3u, 64u, kPullFloat64 },
  /* 75 R64G64B64A64_UINT */          { decode_64bit_lanes,  4u, 64u, 0u },
  /* 76 R64G64B64A64_SINT */          { decode_64bit_lanes,  4u, 64u, kPullSigned },
  /* 77 R64G64B64A64_SFLOAT */        { decode_64bit_lanes,  4u, 64u, kPullFloat64 },
  /* 78 R8_USCALED */                 { decode_int_lanes,    1u,  8u, kPullScaled },
  /* 79 R8_SSCALED */                 { decode_int_lanes,    1u,  8u, kPullSigned | kPullScaled },
  /* 80 R8G8_USCALED */               { decode_int_lanes,    2u,  8u, kPullScaled },
  /* 81 R8G8_SSCALED */               { decode_int_lanes,    2u,  8u, kPullSigned | kPullScaled },
  /* 82 R8G8B8_USCALED */             { decode_int_lanes,    3u,  8u, kPullScaled },
  /* 83 R8G8B8_SSCALED */             { decode_int_lanes,    3u,  8u, kPullSigned | kPullScaled },
  /* 84 R16_USCALED */                { decode_int_lanes,    1u, 16u, kPullScaled },
  /* 85 R16_SSCALED */                { decode_int_lanes,    1u, 16u, kPullSigned | kPullScaled },
  /* 86 R16G16_USCALED */             { decode_int_lanes,    2u, 16u, kPullScaled },
  /* 87 R16G16_SSCALED */             { decode_int_lanes,    2u, 16u, kPullSigned | kPullScaled },
  /* 88 R16G16B16_USCALED */          { decode_int_lanes,    3u, 16u, kPullScaled },
  /* 89 R16G16B16_SSCALED */          { decode_int_lanes,    3u, 16u, kPullSigned | kPullScaled },
};

ValueId coerce_pull_flt64(Module &mod, Builder &b, char ckind, ValueId cv) {
  if (ckind == 'd') return cv;
  if (ckind == 'f') return fp64_from_f32(mod, b, cv);
  if (ckind == 'I' || ckind == 'U') return (ckind == 'I') ? fp64_from_i64(mod, b, cv) : fp64_from_u64(mod, b, cv);
  ValueId i64 = b.cast((ckind == 'i') ? Op::SExt : Op::ZExt, cv, mod.ty_i64());
  return (ckind == 'i') ? fp64_from_i64(mod, b, i64) : fp64_from_u64(mod, b, i64);
}

ValueId coerce_pull_comp(Module &mod, Builder &b, const PullDecodeCtx &d,
                         const SType &we, TypeId elem_ty, uint32_t idx) {
  if (idx >= d.ncomp) {
    bool is_w = (idx == 3u);
    if (we.kind == STypeKind::Float && we.bits == 64u) {
      return mod.c_i64(is_w ? (int64_t)0x3FF0000000000000ULL : 0ll);
    }
    if (we.kind == STypeKind::Float) {
      return (we.bits == 16u) ? mod.c_half_bits(is_w ? 0x3C00u : 0x0000u) : mod.c_float(is_w ? 1.0f : 0.0f);
    }
    return mod.c_int(elem_ty, is_w ? 1 : 0);
  }
  ValueId cv = d.comps[idx];
  if (we.kind == STypeKind::Float) {
    if (we.bits == 64u) return coerce_pull_flt64(mod, b, d.ckind, cv);
    if (d.ckind == 'd') cv = fp64_to_f32(mod, b, cv);
    else if (d.ckind == 'i' || d.ckind == 'I') cv = b.cast(Op::SIToFP, cv, mod.ty_float());
    else if (d.ckind == 'u' || d.ckind == 'U') cv = b.cast(Op::UIToFP, cv, mod.ty_float());
    return (we.bits == 16u) ? b.cast(Op::FPTrunc, cv, mod.ty_half()) : cv;
  }
  if (d.ckind == 'd') cv = we.is_signed ? fp64_to_i64(mod, b, cv) : fp64_to_u64(mod, b, cv);
  else if (d.ckind == 'f') cv = b.cast(we.is_signed ? Op::FPToSI : Op::FPToUI, cv, mod.ty_i32());
  return b.coerce_int(cv, elem_ty, we.is_signed);
}

ValueId coerce_pull_result(const SpvLowerer &self, LowerCtx &c, const PullDecodeCtx &d,
                           uint32_t val_tid, TypeId want_ty, uint32_t comp_off) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &wt = self.types[val_tid];
  uint32_t want_n = (wt.kind == STypeKind::Vec) ? wt.count : 1u;
  const SType &we = (wt.kind == STypeKind::Vec) ? self.types[wt.elem] : wt;
  TypeId elem_ty = self.to_mir_type(mod, (wt.kind == STypeKind::Vec) ? wt.elem : val_tid);
  if (want_n == 1u) return coerce_pull_comp(mod, b, d, we, elem_ty, comp_off);
  ValueId pulled = mod.c_undef(want_ty);
  for (uint32_t ci = 0u; ci < want_n; ci++) {
    pulled = b.insert_elt(pulled, coerce_pull_comp(mod, b, d, we, elem_ty, comp_off + ci), ci);
  }
  return pulled;
}

ValueId emit_robust_pull_attr(const SpvLowerer &self, LowerCtx &c, PullDecodeCtx &d,
                              const PullFmtEntry &fe, uint32_t bind, ValueId idx_v,
                              ValueId stride_v, uint32_t attr_off, uint32_t val_tid,
                              TypeId want_ty, uint32_t comp_off) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t attr_bytes = (fe.fn == decode_pack_1010102) ? 4u
                      : (uint32_t)fe.ncomp * ((uint32_t)fe.elem_bits / 8u);
  ValueId vb_sz = emit_buf_load(mod, b, b.param(c.vstrides_param), 2u,
                                mod.c_i32((int32_t)((16u + bind) * 4u)), mod.ty_i32(), 4u);
  ValueId off64 = b.binop(Op::Add,
                          b.binop(Op::Mul, b.cast(Op::ZExt, idx_v, mod.ty_i64()),
                                  b.cast(Op::ZExt, stride_v, mod.ty_i64())),
                          mod.c_i64((int64_t)attr_off));
  ValueId need  = mod.c_i32((int32_t)attr_bytes);
  ValueId has_r = b.icmp(ICmpPred::UGe, vb_sz, need);
  ValueId max64 = b.cast(Op::ZExt, b.binop(Op::Sub, vb_sz, need), mod.ty_i64());
  ValueId in_b  = b.binop(Op::And, has_r, b.icmp(ICmpPred::ULe, off64, max64));
  uint32_t slot_al = (fe.elem_bits == 64u) ? 8u : 4u;
  ValueId slot  = b.alloca_entry(want_ty, slot_al);
  b.store(slot, mod.c_zero(want_ty), slot_al);
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(in_b, ok_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  d.boff = b.cast(Op::Trunc, off64, mod.ty_i32());
  d.vbp  = b.param(c.vb_param[bind]);
  fe.fn(d, fe);
  b.store(slot, coerce_pull_result(self, c, d, val_tid, want_ty, comp_off), slot_al);
  b.br(mg_bb);
  c.add_edge(ok_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
  return b.load(slot, slot_al);
}

}  // namespace

ValueId SpvLowerer::pull_vertex_leaf(LowerCtx &c, ValueId vid_v, ValueId iid_v, ValueId bi_v,
                                     int32_t attr_loc, uint32_t comp_off, uint32_t val_tid) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const LowerOpts &opts = c.opts;
  TypeId want_ty = to_mir_type(mod, val_tid);
  if (!want_ty.valid()) { fail_reason = "pull_vtx_ty"; fail_code = val_tid; fail_line = __LINE__; return {}; }
  PullDecodeCtx d{mod, b, {}, {}, {}, 0u, 'f'};
  if (opts.pull_vtx && opts.pull_vtx->attr_count > 0u) {
    for (uint32_t k = 0u; k < opts.pull_vtx->attr_count && k < P_VK_BIND_MAX_PULL_ATTRS; k++) {
      if ((int32_t)opts.pull_vtx->attrs[k].location != attr_loc) continue;
      uint32_t bind = opts.pull_vtx->attrs[k].binding;
      uint32_t mtl_fmt = opts.pull_vtx->attrs[k].mtl_format;
      if (mtl_fmt >= (uint32_t)(sizeof(kPullFmtTable) / sizeof(kPullFmtTable[0]))) {
        fail_reason = "mtl_fmt_ext"; fail_code = mtl_fmt; fail_line = __LINE__;
        return {};
      }
      if (bind >= P_VK_BIND_MAX_PULL_BINDS || c.vb_param[bind] == UINT32_MAX) {
        fail_reason = "pull_vtx_bind"; fail_code = bind; fail_line = __LINE__;
        return {};
      }
      const auto &bd = opts.pull_vtx->binds[bind];
      ValueId idx_v = vid_v;
      if (bd.step_function == 2u) {
        if (bd.divisor == 0xFFFFFFFFu) idx_v = bi_v;
        else if (bd.divisor > 1u) {
          idx_v = b.binop(Op::Add, bi_v, b.binop(Op::UDiv, b.binop(Op::Sub, iid_v, bi_v),
                                                 mod.c_i32((int32_t)bd.divisor)));
        } else idx_v = iid_v;
      }
      ValueId stride_v = ((opts.pull_vtx->dyn_stride_mask & (1u << bind)) != 0u)
          ? emit_buf_load(mod, b, b.param(c.vstrides_param), 2u, mod.c_i32((int32_t)(bind * 4u)), mod.ty_i32(), 4u)
          : mod.c_i32((int32_t)bd.stride);
      const PullFmtEntry &fe = kPullFmtTable[mtl_fmt];
      if (!fe.fn) { fail_reason = "pull_vtx_fmt"; fail_code = mtl_fmt; fail_line = __LINE__; return {}; }
      if ((opts.robust_flags & BS_SMELTER_ROBUST_VTX) != 0u && c.vstrides_param != UINT32_MAX) {
        return emit_robust_pull_attr(*this, c, d, fe, bind, idx_v, stride_v,
                                     opts.pull_vtx->attrs[k].offset, val_tid, want_ty, comp_off);
      }
      d.boff = b.binop(Op::Add, b.binop(Op::Mul, idx_v, stride_v),
                       mod.c_i32((int32_t)opts.pull_vtx->attrs[k].offset));
      d.vbp  = b.param(c.vb_param[bind]);
      fe.fn(d, fe);
      break;
    }
  }
  return coerce_pull_result(*this, c, d, val_tid, want_ty, comp_off);
}

bool SpvLowerer::emit_pull_vertex_inputs(LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (c.opts.stage == 0u) {
    ValueId vid_v = c.override_vid.valid() ? c.override_vid : ((c.vid_param != UINT32_MAX) ? b.param(c.vid_param) : mod.c_i32(0));
    ValueId iid_v = c.override_iid.valid() ? c.override_iid : ((c.iid_param != UINT32_MAX) ? b.param(c.iid_param) : mod.c_i32(0));
    ValueId bi_v  = c.override_bi.valid()  ? c.override_bi  : ((c.bi_param != UINT32_MAX) ? b.param(c.bi_param) : mod.c_i32(0));
    for (uint32_t v_id : c.in_locs) {
      IoVarFlat &vf = c.in_flat[v_id];
      if (vf.leaves.empty()) {
        const SVar &sv = vars[v_id];
        if (!flatten_io_slots(sv.val_type_id, sv.location, sv.component,
                              sv.flat, sv.nopersp, sv.centroid, vf.leaves)) return false;
      }
      bs_mem::Vec<ValueId> inits;
      inits.reserve(vf.leaves.size());
      for (const IoLeafSlot &lf : vf.leaves) {
        ValueId pulled = pull_vertex_leaf(c, vid_v, iid_v, bi_v, lf.location, lf.component, lf.elem_tid);
        if (!pulled.valid()) return false;
        inits.push_back(pulled);
      }
      vf.agg_id = alloc_agg_slots(c, inits);
      if (v_id < c.vals.size()) c.vals[v_id].local_agg_id = vf.agg_id;
    }
  } else if (c.opts.stage == 1u) {
    for (uint32_t v_id : c.in_locs) {
      IoVarFlat &vf = c.in_flat[v_id];
      bs_mem::Vec<ValueId> inits;
      inits.reserve(vf.slots.size());
      for (size_t k = 0u; k < vf.slots.size(); k++) {
        if (k < vf.ovf_offs.size() && vf.ovf_offs[k] != UINT32_MAX &&
            c.fs_mesh_ovf_buf_param != UINT32_MAX && c.fs_mesh_ovf_idx_param != UINT32_MAX) {
          TypeId lmt = to_mir_type(mod, vf.leaves[k].elem_tid);
          ValueId base = b.binop(Op::Shl, b.param(c.fs_mesh_ovf_idx_param), mod.c_i32(8));
          ValueId off = b.binop(Op::Add, base, mod.c_i32((int32_t)vf.ovf_offs[k]));
          inits.push_back(emit_buf_load(mod, b, b.param(c.fs_mesh_ovf_buf_param), 1u, off, lmt, 4u));
          continue;
        }
        ValueId pv = b.param(vf.slots[k]);
        uint32_t i64n = (k < vf.leaves.size()) ? io_i64_lanes(vf.leaves[k].elem_tid) : 0u;
        if (i64n > 0u) {
          ValueId hi = (k < vf.slots_hi.size() && vf.slots_hi[k] != UINT32_MAX) ? b.param(vf.slots_hi[k]) : ValueId{};
          pv = unpack_i64_io_val(mod, b, i64n, pv, hi);
        } else if (k < vf.interp_params.size() && vf.interp_params[k] != UINT32_MAX) {
          const IoLeafSlot &lf = vf.leaves[k];
          TypeId vty = to_mir_type(mod, lf.elem_tid);
          uint8_t mode = lf.sample ? 2u : (lf.centroid ? 1u : 0u);
          ValueId sid = (mode == 2u && c.sample_id_param != UINT32_MAX) ? b.param(c.sample_id_param) : mod.c_i32(0);
          pv = b.interp_frag_in(pv, vty, mode, lf.nopersp, sid);
          if (!pv.valid()) return false;
        }
        inits.push_back(pv);
      }
      vf.agg_id = alloc_agg_slots(c, inits);
    }
  }
  return true;
}

ValueId SpvLowerer::eval_fs_interp_at(LowerCtx &c, const MVal &ptr, uint32_t res_tid, uint8_t mode, ValueId arg) const {
  if (c.opts.stage != 1u || !ptr.valid || !ptr.is_ptr || ptr.base_var >= id_bound) return {};
  auto fit = c.in_flat.find(ptr.base_var);
  if (fit == c.in_flat.end() || fit->second.interp_params.empty()) return {};
  const IoVarFlat &vf = fit->second;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId eff_arg = arg;
  if (mode == 3u) {
    if (!arg.valid()) return {};
    ValueId ox = b.binop(Op::FAdd, b.coerce_float(b.extract_elt(arg, 0u), mod.ty_float()), mod.c_float(0.5f));
    ValueId oy = b.binop(Op::FAdd, b.coerce_float(b.extract_elt(arg, 1u), mod.ty_float()), mod.c_float(0.5f));
    eff_arg = b.make_f2(ox, oy);
  }
  auto eval_leaf = [&](uint32_t idx) -> ValueId {
    if (idx >= vf.interp_params.size() || vf.interp_params[idx] == UINT32_MAX) return {};
    const IoLeafSlot &lf = vf.leaves[idx];
    TypeId lmt = to_mir_type(mod, lf.elem_tid);
    ValueId v = b.interp_frag_in(b.param(vf.interp_params[idx]), lmt, mode, lf.nopersp, eff_arg);
    return extract_vec_elem(mod, b, v, ptr.ptr_comp, ptr.ptr_dyn_comp);
  };
  uint32_t base = ptr.local_leaf_off;
  if (ptr.local_arr_idx.valid() && ptr.local_dyn_count > 0u) {
    ValueId iv = b.coerce_to_i32(ptr.local_arr_idx);
    ValueId res = eval_leaf(base);
    if (!res.valid()) return {};
    for (uint32_t k = 1u; k < ptr.local_dyn_count; k++) {
      uint32_t step = k * ptr.local_dyn_stride;
      ValueId kv = eval_leaf(base + step);
      if (!kv.valid()) break;
      res = b.select(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)step)), kv, res);
    }
    return res;
  }
  (void)res_tid;
  return eval_leaf(base);
}

}  // namespace forge_air
