/*
 * Blacksmith/smelter/src/smelter_spv_alu.cpp
 * Layer 1d: SPIR-V composite construct/extract/insert, vector shuffle, and
 * GLSL.std.450 extended math/pack/bit intrinsic lowering.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv_fp64.hpp"

namespace forge_air {

namespace {

/* Shared DRY cofactor/determinant engine for 2x2, 3x3, and 4x4 float/half matrices. */
ValueId emit_mat_det2(Builder &b, ValueId a, ValueId bv, ValueId cv, ValueId d) {
  return b.binop(Op::FSub, b.binop(Op::FMul, a, d), b.binop(Op::FMul, bv, cv));
}

ValueId emit_mat_minor(Builder &b, const bs_mem::Vec<ValueId> &cs, uint32_t n,
                       uint32_t skip_c, uint32_t skip_r) {
  auto mel = [&](uint32_t col, uint32_t row) { return b.extract_elt(cs[col], row); };
  uint32_t cc[3], rr[3], cn = 0u, rn = 0u;
  for (uint32_t k = 0u; k < n; k++) {
    if (k != skip_c) cc[cn++] = k;
    if (k != skip_r) rr[rn++] = k;
  }
  if (n == 2u) return mel(cc[0], rr[0]);
  if (n == 3u) return emit_mat_det2(b, mel(cc[0], rr[0]), mel(cc[1], rr[0]), mel(cc[0], rr[1]), mel(cc[1], rr[1]));
  ValueId d0 = emit_mat_det2(b, mel(cc[1], rr[1]), mel(cc[2], rr[1]), mel(cc[1], rr[2]), mel(cc[2], rr[2]));
  ValueId d1 = emit_mat_det2(b, mel(cc[0], rr[1]), mel(cc[2], rr[1]), mel(cc[0], rr[2]), mel(cc[2], rr[2]));
  ValueId d2 = emit_mat_det2(b, mel(cc[0], rr[1]), mel(cc[1], rr[1]), mel(cc[0], rr[2]), mel(cc[1], rr[2]));
  ValueId t0 = b.binop(Op::FMul, mel(cc[0], rr[0]), d0);
  ValueId t1 = b.binop(Op::FMul, mel(cc[1], rr[0]), d1);
  ValueId t2 = b.binop(Op::FMul, mel(cc[2], rr[0]), d2);
  return b.binop(Op::FAdd, b.binop(Op::FSub, t0, t1), t2);
}

ValueId emit_mat_cofactor(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cs, uint32_t n,
                          uint32_t col, uint32_t row) {
  ValueId m = emit_mat_minor(b, cs, n, col, row);
  return (((col + row) & 1u) != 0u) ? emit_fneg(mod, b, m) : m;
}

ValueId emit_mat_det(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cs) {
  uint32_t n = (uint32_t)cs.size();
  if (n < 2u || n > 4u) return {};
  ValueId acc{};
  for (uint32_t col = 0u; col < n; col++) {
    ValueId term = b.binop(Op::FMul, b.extract_elt(cs[col], 0u), emit_mat_cofactor(mod, b, cs, n, col, 0u));
    acc = (col == 0u) ? term : b.binop(Op::FAdd, acc, term);
  }
  return acc;
}

bool emit_mat_inverse(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cs,
                      uint32_t fbits, bs_mem::Vec<ValueId> &out_cols) {
  uint32_t n = (uint32_t)cs.size();
  if (n < 2u || n > 4u) return false;
  if (fbits == 16u) {
    TypeId col32_ty = mod.ty_vec(mod.ty_float(), n);
    TypeId col16_ty = mod.value_type(cs[0]);
    bs_mem::Vec<ValueId> cs32(n), out32;
    for (uint32_t col = 0u; col < n; col++) cs32[col] = b.cast(Op::FPExt, cs[col], col32_ty);
    if (!emit_mat_inverse(mod, b, cs32, 32u, out32)) return false;
    out_cols.resize(n);
    for (uint32_t col = 0u; col < n; col++) out_cols[col] = b.cast(Op::FPTrunc, out32[col], col16_ty);
    return true;
  }
  ValueId det = emit_mat_det(mod, b, cs);
  if (!det.valid()) return false;
  ValueId inv_det = b.binop(Op::FDiv, splat_const_f(mod, b, fbits, 0u, 1.0f), det);
  TypeId col_ty = mod.value_type(cs[0]);
  ValueId inv_v = splat_scalar(mod, b, inv_det, n);
  out_cols.resize(n);
  for (uint32_t col = 0u; col < n; col++) {
    ValueId adj = mod.c_undef(col_ty);
    for (uint32_t row = 0u; row < n; row++) {
      /* Adjugate(col, row) = Cofactor(row, col) */
      adj = b.insert_elt(adj, emit_mat_cofactor(mod, b, cs, n, row, col), row);
    }
    out_cols[col] = b.binop(Op::FMul, adj, inv_v);
  }
  return true;
}

std::pair<ValueId, ValueId> emit_modf_pair(Module &mod, Builder &b, ValueId x,
                                           uint32_t fbits, const bs_mem::Str &s) {
  ValueId ipart = b.air_unary("air.trunc." + s, x, false);
  ValueId diff = b.binop(Op::FSub, x, ipart);
  TypeId fty = mod.value_type(x);
  const Type &ft = mod.types[fty.id];
  const uint32_t vc = (ft.kind == TypeKind::Vector) ? ft.bits_or_count : 0u;
  const TypeId it_sc = (fbits == 16u) ? mod.ty_i16() : mod.ty_i32();
  const TypeId ity = (vc >= 2u) ? mod.ty_vec(it_sc, vc) : it_sc;
  const int64_t abs_m = (fbits == 16u) ? 0x7FFFll : 0x7FFFFFFFll;
  const int64_t exp_m = (fbits == 16u) ? 0x7C00ll : 0x7F800000ll;
  const int64_t sgn_m = (fbits == 16u) ? 0x8000ll : 0x80000000ll;
  ValueId xb = b.cast(Op::BitCast, x, ity);
  ValueId xabs = b.binop(Op::And, xb, splat_const_i(mod, b, fbits, vc, abs_m));
  ValueId is_inf = b.icmp(ICmpPred::Eq, xabs, splat_const_i(mod, b, fbits, vc, exp_m));
  ValueId xsgn = b.binop(Op::And, xb, splat_const_i(mod, b, fbits, vc, sgn_m));
  ValueId dabs = b.binop(Op::And, b.cast(Op::BitCast, diff, ity), splat_const_i(mod, b, fbits, vc, abs_m));
  ValueId fmag = b.select(is_inf, splat_const_i(mod, b, fbits, vc, 0ll), dabs);
  ValueId fpart = b.cast(Op::BitCast, b.binop(Op::Or, fmag, xsgn), fty);
  return {fpart, ipart};
}

std::pair<ValueId, ValueId> emit_frexp_scalar_f32(Module &mod, Builder &b, ValueId x) {
  ValueId bits = b.cast(Op::BitCast, x, mod.ty_i32());
  ValueId abs_b = b.binop(Op::And, bits, mod.c_i32(0x7FFFFFFF));
  ValueId is_zero = b.icmp(ICmpPred::Eq, abs_b, mod.c_i32(0));
  ValueId is_sub = b.binop(Op::And, b.icmp(ICmpPred::ULt, abs_b, mod.c_i32(0x00800000)),
                           b.icmp(ICmpPred::Ne, abs_b, mod.c_i32(0)));
  ValueId nx = b.select(is_sub, b.binop(Op::FMul, x, mod.c_float(16777216.0f)), x);
  ValueId nb = b.cast(Op::BitCast, nx, mod.ty_i32());
  ValueId raw_exp = b.binop(Op::And, b.binop(Op::LShr, nb, mod.c_i32(23)), mod.c_i32(0xFF));
  ValueId exp_n = b.binop(Op::Sub, b.binop(Op::Sub, raw_exp, mod.c_i32(126)),
                          b.select(is_sub, mod.c_i32(24), mod.c_i32(0)));
  ValueId mant_s = b.binop(Op::And, nb, mod.c_i32((int32_t)0x807FFFFFu));
  ValueId sig_b = b.binop(Op::Or, mant_s, mod.c_i32(0x3F000000));
  return { b.select(is_zero, x, b.cast(Op::BitCast, sig_b, mod.ty_float())),
           b.select(is_zero, mod.c_i32(0), exp_n) };
}

std::pair<ValueId, ValueId> emit_frexp_pair(Module &mod, Builder &b, ValueId x,
                                            uint32_t fbits, uint32_t lanes, TypeId exp_ty) {
  auto do_lane = [&](ValueId lx) -> std::pair<ValueId, ValueId> {
    ValueId x32 = (fbits == 16u) ? b.cast(Op::FPExt, lx, mod.ty_float()) : lx;
    auto [s32, e32] = emit_frexp_scalar_f32(mod, b, x32);
    ValueId sf = (fbits == 16u) ? b.cast(Op::FPTrunc, s32, mod.ty_half()) : s32;
    return {sf, e32};
  };
  if (lanes <= 1u) {
    auto [sf, ef] = do_lane(x);
    return {sf, b.coerce_int(ef, exp_ty, true)};
  }
  TypeId sig_ty = mod.value_type(x);
  TypeId exp_elem = mod.types[exp_ty.id].elem;
  ValueId sv = mod.c_undef(sig_ty), ev = mod.c_undef(exp_ty);
  for (uint32_t l = 0u; l < lanes; l++) {
    auto [sl, el] = do_lane(b.extract_elt(x, l));
    sv = b.insert_elt(sv, sl, l);
    ev = b.insert_elt(ev, b.coerce_int(el, exp_elem, true), l);
  }
  return {sv, ev};
}

}  // namespace

bool SpvLowerer::lower_composite_construct(LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
  if (rid >= id_bound) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  const SType &rt = types[rtid];
  if (rt.kind == STypeKind::Mat || rt.kind == STypeKind::Struct ||
      (rt.kind == STypeKind::Array && rt.count > 0u && rt.count <= 512u)) {
    MVal res;
    res.valid = true;
    res.spv_type = rtid;
    for (uint32_t k = 3u; k < len; k++) {
      uint32_t oid = words[pos + k];
      if (oid >= id_bound || !vals[oid].valid) return false;
      if (!vals[oid].cols.empty()) {
        for (ValueId lv : vals[oid].cols) res.cols.push_back(lv);
      } else if (vals[oid].is_ptr) {
        ValueId pv = resolve_mem_ptr(c, vals[oid]);
        if (!pv.valid()) return false;
        res.cols.push_back(pv);
      } else if (vals[oid].v.valid()) {
        res.cols.push_back(vals[oid].v);
      } else {
        return false;
      }
    }
    if (res.cols.empty()) return false;
    vals[rid] = std::move(res);
    return true;
  }
  if (rt.kind != STypeKind::Vec) return false;
  TypeId mt = to_mir_type(mod, rtid);
  ValueId v = mod.c_undef(mt);
  uint32_t dst_i = 0u;
  for (uint32_t k = 3u; k < len; k++) {
    uint32_t oid = words[pos + k];
    if (oid >= id_bound || !vals[oid].valid || !vals[oid].v.valid()) return false;
    const SType &ot = types[vals[oid].spv_type];
    if (ot.kind == STypeKind::Vec) {
      for (uint32_t e = 0u; e < ot.count && dst_i < rt.count; e++) {
        v = b.insert_elt(v, b.extract_elt(vals[oid].v, e), dst_i++);
      }
    } else if (dst_i < rt.count) {
      v = b.insert_elt(v, vals[oid].v, dst_i++);
    }
  }
  if (dst_i != rt.count) return false;
  vals[rid] = MVal::scalar(rtid, v);
  return true;
}

bool SpvLowerer::lower_composite_extract(LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], cid = words[pos + 3u];
  auto &vals = c.vals;
  if (rid >= id_bound || cid >= id_bound || !vals[cid].valid) return false;
  Builder &b = *c.b_ptr;
  const SType &ct = types[vals[cid].spv_type];
  if (!vals[cid].cols.empty()) {
    uint32_t cur_ty = vals[cid].spv_type;
    uint32_t leaf_off = 0u;
    for (uint32_t k = 4u; k < len; k++) {
      uint32_t idx = words[pos + k];
      const SType &t = types[cur_ty];
      if (t.kind == STypeKind::Struct) {
        if (idx >= t.members.size()) return false;
        for (uint32_t m = 0u; m < idx; m++) leaf_off += leaf_count(t.members[m]);
        cur_ty = t.members[idx];
      } else if (t.kind == STypeKind::Mat) {
        if (idx >= t.count) return false;
        leaf_off += idx;
        cur_ty = t.elem;
      } else if (t.kind == STypeKind::Array) {
        if (idx >= t.count) return false;
        leaf_off += idx * leaf_count(t.elem);
        cur_ty = t.elem;
      } else if (t.kind == STypeKind::Vec) {
        if (k + 1u != len || leaf_off >= vals[cid].cols.size()) return false;
        vals[rid] = MVal::scalar(rtid, b.extract_elt(vals[cid].cols[leaf_off], idx));
        return true;
      } else {
        return false;
      }
    }
    const SType &rt = types[rtid];
    if (rt.kind == STypeKind::Struct || rt.kind == STypeKind::Mat || rt.kind == STypeKind::Array) {
      uint32_t nl = leaf_count(rtid);
      if (nl == 0u || leaf_off + nl > vals[cid].cols.size()) return false;
      MVal res;
      res.valid = true;
      res.spv_type = rtid;
      res.cols.assign(vals[cid].cols.begin() + leaf_off, vals[cid].cols.begin() + leaf_off + nl);
      vals[rid] = std::move(res);
      return true;
    }
    if (leaf_off >= vals[cid].cols.size()) return false;
    vals[rid] = (rt.kind == STypeKind::Ptr)
                    ? make_ptr_mval(c, rtid, vals[cid].cols[leaf_off])
                    : MVal::scalar(rtid, vals[cid].cols[leaf_off]);
    return true;
  }
  if (ct.kind == STypeKind::Vec && len == 5u) {
    ValueId ev = b.extract_elt(vals[cid].v, words[pos + 4u]);
    vals[rid] = MVal::scalar(rtid, ev);
    return true;
  }
  return false;
}

bool SpvLowerer::lower_composite_insert(LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 6u) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
  uint32_t obj = words[pos + 3u], comp = words[pos + 4u];
  auto &vals = c.vals;
  if (rid >= id_bound || obj >= id_bound || comp >= id_bound || !vals[obj].valid || !vals[comp].valid) return false;
  Builder &b = *c.b_ptr;
  if (types[rtid].kind == STypeKind::Vec && len == 6u) {
    ValueId r = b.insert_elt(vals[comp].v, vals[obj].v, words[pos + 5u]);
    vals[rid] = MVal::scalar(rtid, r);
    return true;
  }
  if (!vals[comp].cols.empty()) {
    MVal res = vals[comp];
    res.spv_type = rtid;
    uint32_t cur_ty = vals[comp].spv_type;
    uint32_t leaf_off = 0u;
    for (uint32_t k = 5u; k < len; k++) {
      uint32_t idx = words[pos + k];
      const SType &t = types[cur_ty];
      if (t.kind == STypeKind::Struct) {
        if (idx >= t.members.size()) return false;
        for (uint32_t m = 0u; m < idx; m++) leaf_off += leaf_count(t.members[m]);
        cur_ty = t.members[idx];
      } else if (t.kind == STypeKind::Mat) {
        if (idx >= t.count) return false;
        leaf_off += idx;
        cur_ty = t.elem;
      } else if (t.kind == STypeKind::Array) {
        if (idx >= t.count) return false;
        leaf_off += idx * leaf_count(t.elem);
        cur_ty = t.elem;
      } else if (t.kind == STypeKind::Vec) {
        if (k + 1u != len || leaf_off >= res.cols.size() || !vals[obj].v.valid()) return false;
        res.cols[leaf_off] = b.insert_elt(res.cols[leaf_off], vals[obj].v, idx);
        vals[rid] = std::move(res);
        return true;
      } else {
        return false;
      }
    }
    if (!vals[obj].cols.empty()) {
      if (leaf_off + vals[obj].cols.size() > res.cols.size()) return false;
      for (size_t i = 0u; i < vals[obj].cols.size(); i++) res.cols[leaf_off + i] = vals[obj].cols[i];
    } else if (vals[obj].is_ptr) {
      ValueId pv = resolve_mem_ptr(c, vals[obj]);
      if (!pv.valid() || leaf_off >= res.cols.size()) return false;
      res.cols[leaf_off] = pv;
    } else if (vals[obj].v.valid()) {
      if (leaf_off >= res.cols.size()) return false;
      res.cols[leaf_off] = vals[obj].v;
    } else {
      return false;
    }
    vals[rid] = std::move(res);
    return true;
  }
  return false;
}

bool SpvLowerer::lower_vector_shuffle(LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 6u) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
  uint32_t v0 = words[pos + 3u], v1 = words[pos + 4u];
  auto &vals = c.vals;
  if (rid >= id_bound || v0 >= id_bound || v1 >= id_bound || !vals[v0].valid || !vals[v1].valid) return false;
  uint32_t n0 = types[vals[v0].spv_type].count;
  uint32_t n1 = types[vals[v1].spv_type].count;
  uint32_t rn = types[rtid].count;
  if (len - 5u != rn) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (n0 == n1) {
    bs_mem::Vec<uint32_t> mask;
    for (uint32_t k = 0u; k < rn; k++) {
      uint32_t idx = words[pos + 5u + k];
      if (idx >= n0 + n1) idx = 0u;
      mask.push_back(idx);
    }
    ValueId r = b.shuffle(vals[v0].v, vals[v1].v, mask);
    vals[rid] = MVal::scalar(rtid, r);
  } else {
    TypeId mt = to_mir_type(mod, rtid);
    ValueId r = mod.c_undef(mt);
    for (uint32_t k = 0u; k < rn; k++) {
      uint32_t idx = words[pos + 5u + k];
      if (idx >= n0 + n1) idx = 0u;
      ValueId el = (idx < n0) ? b.extract_elt(vals[v0].v, idx) : b.extract_elt(vals[v1].v, idx - n0);
      r = b.insert_elt(r, el, k);
    }
    vals[rid] = MVal::scalar(rtid, r);
  }
  return true;
}

namespace {

constexpr uint8_t kGlslNeedSuf  = 1u << 0;
constexpr uint8_t kGlslFastPfx  = 1u << 1;
constexpr uint8_t kGlslFastFlag = 1u << 2;
constexpr uint8_t kGlslVec2     = 1u << 3;
constexpr uint8_t kGlslSigned    = 1u << 4;
constexpr uint8_t kGlslHandles64 = 1u << 5;

struct GlslCtx {
  SpvLowerer        &self;
  LowerCtx          &c;
  uint32_t           pos;
  uint32_t           len;
  uint32_t           rtid;
  uint32_t           rid;
  uint32_t           fbits;
  uint32_t           f64_lanes;
  const bs_mem::Str &s;
  const bs_mem::Str &fpfx;
  const bs_mem::Str &fsuf;

  ValueId arg(uint32_t i) const {
    uint32_t id = self.words[pos + 5u + i];
    return (id < self.id_bound && c.vals[id].valid) ? c.vals[id].v : ValueId{};
  }
  uint32_t float_bits_of(uint32_t tid) const {
    const SType &t = self.types[tid];
    if (t.kind == STypeKind::Float) return t.bits;
    if (t.kind == STypeKind::Vec && self.types[t.elem].kind == STypeKind::Float) return self.types[t.elem].bits;
    return 0u;
  }
  bs_mem::Str type_suf(uint32_t tid) const {
    const SType &t = self.types[tid];
    uint32_t fb = float_bits_of(tid);
    if (fb != 32u && fb != 16u) return "";
    const char *ft = (fb == 16u) ? "f16" : "f32";
    if (t.kind == STypeKind::Float) return ft;
    return "v" + bs_mem::to_str(t.count) + ft;
  }
};

struct GlslOpEntry;
using GlslOpFn   = bool (*)(const GlslCtx &gx, const GlslOpEntry &e, MVal &out);
using GlslFp64Fn = ValueId (*)(const GlslCtx &gx, const GlslOpEntry &e);

struct GlslOpEntry {
  uint8_t     gop;
  uint8_t     min_words;
  uint8_t     val_args;
  uint8_t     flags;
  const char *air_stem;
  uint8_t     aux;
  GlslOpFn    fn;
  GlslFp64Fn  fp64_fn;
};

bool glsl_set_scalar(uint32_t rtid, ValueId v, MVal &out) {
  if (!v.valid()) return false;
  out = MVal::scalar(rtid, v);
  return true;
}

/* --- Shared generic FP32 / FP16 / Int GLSL.std.450 handlers --- */

bool glsl_air_unary(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  const bs_mem::Str pfx = (e.flags & kGlslFastPfx) ? gx.fpfx : bs_mem::Str("air.");
  const bool fast = (e.flags & kGlslFastFlag) != 0u;
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->air_unary(pfx + e.air_stem + gx.s, gx.arg(0), fast), out);
}

bool glsl_air_binary(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  const bs_mem::Str pfx = (e.flags & kGlslFastPfx) ? gx.fpfx : bs_mem::Str("air.");
  const bool fast = (e.flags & kGlslFastFlag) != 0u;
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->air_binary(pfx + e.air_stem + gx.s, gx.arg(0), gx.arg(1), fast), out);
}

bool glsl_fminmax(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId a = gx.arg(0), bv = gx.arg(1);
  const bs_mem::Str pfx = (e.flags & kGlslFastPfx) ? gx.fpfx : bs_mem::Str("air.");
  const bool fast = (e.flags & kGlslFastFlag) != 0u;
  ValueId r = b.air_binary(pfx + e.air_stem + gx.s, a, bv, fast);
  if (gx.self.float_ctrl_mask != 0u && (gx.fbits == 16u || gx.fbits == 32u)) {
    TypeId fty = mod.value_type(r);
    const Type &ft = mod.types[fty.id];
    const uint32_t vc = (ft.kind == TypeKind::Vector) ? ft.bits_or_count : 0u;
    const TypeId it_sc = (gx.fbits == 16u) ? mod.ty_i16() : mod.ty_i32();
    const TypeId ity = (vc >= 2u) ? mod.ty_vec(it_sc, vc) : it_sc;
    const int64_t abs_m = (gx.fbits == 16u) ? 0x7FFFll : 0x7FFFFFFFll;
    ValueId ab = b.cast(Op::BitCast, a, ity), bb = b.cast(Op::BitCast, bv, ity), rb = b.cast(Op::BitCast, r, ity);
    ValueId mag_or = b.binop(Op::And, b.binop(Op::Or, ab, bb), splat_const_i(mod, b, gx.fbits, vc, abs_m));
    ValueId both_z = b.icmp(ICmpPred::Eq, mag_or, splat_const_i(mod, b, gx.fbits, vc, 0ll));
    ValueId zbits = (e.aux == (uint8_t)FCmpPred::OLt) ? b.binop(Op::Or, ab, bb) : b.binop(Op::And, ab, bb);
    r = b.cast(Op::BitCast, b.select(both_z, zbits, rb), fty);
  }
  return glsl_set_scalar(gx.rtid, r, out);
}

bool glsl_pow(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  const bs_mem::Str pfx = (e.flags & kGlslFastPfx) ? gx.fpfx : bs_mem::Str("air.");
  const bool fast = (e.flags & kGlslFastFlag) != 0u;
  ValueId x = gx.c.b_ptr->air_unary(pfx + "fabs." + gx.s, gx.arg(0), fast);
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->air_binary(pfx + e.air_stem + gx.s, x, gx.arg(1), fast), out);
}

bool glsl_air_clamp(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  ValueId x = gx.arg(0), lo = gx.arg(1), hi = gx.arg(2);
  TypeId xt = gx.c.mod.value_type(x);
  FuncId cfn = gx.c.mod.declare_func(gx.fpfx + e.air_stem + gx.s, xt, {xt, xt, xt});
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->call(cfn, {x, lo, hi}, true), out);
}

bool glsl_int_minmax(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  ValueId a = gx.arg(0), bv = gx.arg(1);
  return glsl_set_scalar(gx.rtid, b.select(b.icmp(static_cast<ICmpPred>(e.aux), a, bv), a, bv), out);
}

bool glsl_int_clamp(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  const bool sg = (e.flags & kGlslSigned) != 0u;
  ValueId x = gx.arg(0), lo_v = gx.arg(1), hi_v = gx.arg(2);
  ValueId lo = b.select(b.icmp(sg ? ICmpPred::SGt : ICmpPred::UGt, x, lo_v), x, lo_v);
  return glsl_set_scalar(gx.rtid, b.select(b.icmp(sg ? ICmpPred::SLt : ICmpPred::ULt, lo, hi_v), lo, hi_v), out);
}

bool glsl_pack_norm(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  ValueId x = gx.arg(0);
  FuncId pfn = gx.c.mod.declare_func(e.air_stem, gx.c.mod.ty_i32(), {gx.c.mod.value_type(x)});
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->call(pfn, {x}, false), out);
}

bool glsl_unpack_norm(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  TypeId rty = (e.flags & kGlslVec2) ? gx.c.mod.ty_f2() : gx.c.mod.ty_f4();
  FuncId ufn = gx.c.mod.declare_func(e.air_stem, rty, {gx.c.mod.ty_i32()});
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->call(ufn, {gx.arg(0)}, true), out);
}

bool glsl_scale_const(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  uint32_t vc = (gx.self.types[gx.rtid].kind == STypeKind::Vec) ? gx.self.types[gx.rtid].count : 0u;
  float k = (e.aux == 0u) ? 0.01745329251994329577f : 57.2957795130823208768f;
  ValueId fac = splat_const_f(gx.c.mod, *gx.c.b_ptr, gx.fbits, vc, k);
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->binop(Op::FMul, gx.arg(0), fac), out);
}

bool glsl_find_bit(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  const SType &rt = gx.self.types[gx.rtid];
  const SType &ret_e = (rt.kind == STypeKind::Vec) ? gx.self.types[rt.elem] : rt;
  TypeId ret_ety = gx.self.to_mir_type(mod, (rt.kind == STypeKind::Vec) ? rt.elem : gx.rtid);
  uint32_t lanes = (rt.kind == STypeKind::Vec) ? rt.count : 1u;
  auto find_lane = [&](ValueId x) -> ValueId {
    TypeId xt = mod.value_type(x);
    uint32_t xb = mod.types[xt.id].bits_or_count;
    ValueId z = mod.c_int(xt, 0), neg1 = mod.c_int(xt, -1), top = mod.c_int(xt, (int64_t)xb - 1);
    ValueId out_l;
    if (e.aux == 0u) {
      out_l = b.select(b.icmp(ICmpPred::Eq, x, z), neg1, b.bit_ctz(x));
    } else {
      ValueId v = (e.aux == 1u) ? b.select(b.icmp(ICmpPred::SLt, x, z), b.binop(Op::Xor, x, neg1), x) : x;
      out_l = b.select(b.icmp(ICmpPred::Eq, v, z), neg1, b.binop(Op::Sub, top, b.bit_clz(v)));
    }
    return b.coerce_int(out_l, ret_ety, ret_e.is_signed);
  };
  if (lanes == 1u) return glsl_set_scalar(gx.rtid, find_lane(gx.arg(0)), out);
  ValueId res = mod.c_undef(gx.self.to_mir_type(mod, gx.rtid));
  for (uint32_t l = 0u; l < lanes; l++) res = b.insert_elt(res, find_lane(b.extract_elt(gx.arg(0), l)), l);
  return glsl_set_scalar(gx.rtid, res, out);
}

bool glsl_interp(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  uint32_t pid = gx.self.words[gx.pos + 5u];
  if (pid >= gx.self.id_bound || !gx.c.vals[pid].valid || !gx.c.vals[pid].is_ptr) return false;
  ValueId arg1 = (e.aux >= 2u && gx.len >= 7u) ? gx.arg(1) : ValueId{};
  ValueId hw = gx.self.eval_fs_interp_at(gx.c, gx.c.vals[pid], gx.rtid, e.aux, arg1);
  if (hw.valid()) return glsl_set_scalar(gx.rtid, hw, out);
  MVal lv = gx.self.load_from_ptr(gx.c, gx.c.vals[pid], gx.rtid);
  return (lv.valid && lv.v.valid()) ? glsl_set_scalar(gx.rtid, lv.v, out) : false;
}

/* --- Bespoke named FP32 / FP16 / Int GLSL.std.450 handlers --- */

bool glsl_fract(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  ValueId x = gx.arg(0);
  return glsl_set_scalar(gx.rtid, gx.c.b_ptr->binop(Op::FSub, x, gx.c.b_ptr->air_unary("air.floor." + gx.s, x, false)), out);
}

bool glsl_sabs(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0), z = gx.c.mod.c_zero(gx.c.mod.value_type(x));
  return glsl_set_scalar(gx.rtid, b.select(b.icmp(ICmpPred::SLt, x, z), b.binop(Op::Sub, z, x), x), out);
}

bool glsl_fsign(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0), z = mod.c_zero(mod.value_type(x));
  uint32_t vc = (gx.self.types[gx.rtid].kind == STypeKind::Vec) ? gx.self.types[gx.rtid].count : 0u;
  ValueId one = splat_const_f(mod, b, gx.fbits, vc, 1.0f);
  ValueId neg1 = splat_const_f(mod, b, gx.fbits, vc, -1.0f);
  return glsl_set_scalar(gx.rtid, b.select(b.fcmp(FCmpPred::OGt, x, z), one,
                                           b.select(b.fcmp(FCmpPred::OLt, x, z), neg1, z)), out);
}

bool glsl_ssign(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0), z = mod.c_zero(mod.value_type(x));
  const SType &rt = gx.self.types[gx.rtid];
  const SType &et = (rt.kind == STypeKind::Vec) ? gx.self.types[rt.elem] : rt;
  uint32_t vc = (rt.kind == STypeKind::Vec) ? rt.count : 0u;
  ValueId one = splat_const_i(mod, b, et.bits, vc, 1ll);
  ValueId neg1 = splat_const_i(mod, b, et.bits, vc, -1ll);
  if (!one.valid() || !neg1.valid()) return false;
  return glsl_set_scalar(gx.rtid, b.select(b.icmp(ICmpPred::SGt, x, z), one,
                                           b.select(b.icmp(ICmpPred::SLt, x, z), neg1, z)), out);
}

bool glsl_det(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  uint32_t mid = gx.self.words[gx.pos + 5u];
  if (mid >= gx.self.id_bound || !gx.c.vals[mid].valid || gx.c.vals[mid].cols.empty()) return false;
  ValueId r = (gx.fbits == 64u) ? fp64_mat_det(gx.c.mod, *gx.c.b_ptr, gx.c.vals[mid].cols)
                                : emit_mat_det(gx.c.mod, *gx.c.b_ptr, gx.c.vals[mid].cols);
  return glsl_set_scalar(gx.rtid, r, out);
}

bool glsl_mat_inv(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  uint32_t mid = gx.self.words[gx.pos + 5u];
  if (mid >= gx.self.id_bound || !gx.c.vals[mid].valid || gx.c.vals[mid].cols.empty()) return false;
  uint32_t mfb = gx.float_bits_of(gx.self.types[gx.rtid].elem);
  if (!mfb) return false;
  MVal inv;
  inv.valid = true;
  inv.spv_type = gx.rtid;
  bool ok = (mfb == 64u) ? fp64_mat_inv(gx.c.mod, *gx.c.b_ptr, gx.c.vals[mid].cols, inv.cols)
                         : emit_mat_inverse(gx.c.mod, *gx.c.b_ptr, gx.c.vals[mid].cols, mfb, inv.cols);
  if (!ok) return false;
  out = std::move(inv);
  return true;
}

bool glsl_modf(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  uint32_t pid = gx.self.words[gx.pos + 6u];
  if (pid >= gx.self.id_bound || !gx.c.vals[pid].valid || !gx.c.vals[pid].is_ptr) return false;
  uint32_t lanes = (gx.self.types[gx.rtid].kind == STypeKind::Vec) ? gx.self.types[gx.rtid].count : 1u;
  auto [fpart, ipart] = (gx.fbits == 64u) ? fp64_modf(gx.c.mod, *gx.c.b_ptr, lanes, gx.arg(0))
                                          : emit_modf_pair(gx.c.mod, *gx.c.b_ptr, gx.arg(0), gx.fbits, gx.s);
  if (!gx.self.store_to_ptr(gx.c, gx.c.vals[pid], MVal::scalar(gx.rtid, ipart))) {
    gx.self.fail_reason = "glsl_modf_store"; gx.self.fail_code = e.gop; gx.self.fail_line = __LINE__;
    return false;
  }
  return glsl_set_scalar(gx.rtid, fpart, out);
}

bool glsl_modf_struct(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  const SType &rt = gx.self.types[gx.rtid];
  if (rt.kind != STypeKind::Struct || rt.members.size() < 2u) return false;
  uint32_t mfb = gx.float_bits_of(rt.members[0]);
  uint32_t lanes = (gx.self.types[rt.members[0]].kind == STypeKind::Vec) ? gx.self.types[rt.members[0]].count : 1u;
  std::pair<ValueId, ValueId> pr;
  if (mfb == 64u) {
    pr = fp64_modf(gx.c.mod, *gx.c.b_ptr, lanes, gx.arg(0));
  } else {
    bs_mem::Str ms = gx.type_suf(rt.members[0]);
    if (ms.empty() || (mfb != 16u && mfb != 32u)) return false;
    pr = emit_modf_pair(gx.c.mod, *gx.c.b_ptr, gx.arg(0), mfb, ms);
  }
  out.valid = true; out.spv_type = gx.rtid; out.cols = {pr.first, pr.second};
  return true;
}

bool glsl_frexp(const GlslCtx &gx, const GlslOpEntry &e, MVal &out) {
  uint32_t pid = gx.self.words[gx.pos + 6u];
  if (pid >= gx.self.id_bound || !gx.c.vals[pid].valid || !gx.c.vals[pid].is_ptr) return false;
  uint32_t exp_tid = gx.self.types[gx.c.vals[pid].spv_type].elem;
  TypeId exp_mty = gx.self.to_mir_type(gx.c.mod, exp_tid);
  if (!exp_mty.valid()) return false;
  uint32_t lanes = (gx.self.types[gx.rtid].kind == STypeKind::Vec) ? gx.self.types[gx.rtid].count : 1u;
  auto [sig, expv] = (gx.fbits == 64u) ? fp64_frexp(gx.c.mod, *gx.c.b_ptr, lanes, gx.arg(0), exp_mty)
                                       : emit_frexp_pair(gx.c.mod, *gx.c.b_ptr, gx.arg(0), gx.fbits, lanes, exp_mty);
  if (!gx.self.store_to_ptr(gx.c, gx.c.vals[pid], MVal::scalar(exp_tid, expv))) {
    gx.self.fail_reason = "glsl_frexp_store"; gx.self.fail_code = e.gop; gx.self.fail_line = __LINE__;
    return false;
  }
  return glsl_set_scalar(gx.rtid, sig, out);
}

bool glsl_frexp_struct(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  const SType &rt = gx.self.types[gx.rtid];
  if (rt.kind != STypeKind::Struct || rt.members.size() < 2u) return false;
  uint32_t ftid = rt.members[0], etid = rt.members[1];
  uint32_t ffb = gx.float_bits_of(ftid);
  TypeId exp_mty = gx.self.to_mir_type(gx.c.mod, etid);
  if ((ffb != 16u && ffb != 32u && ffb != 64u) || !exp_mty.valid()) return false;
  uint32_t lanes = (gx.self.types[ftid].kind == STypeKind::Vec) ? gx.self.types[ftid].count : 1u;
  auto [sig, expv] = (ffb == 64u) ? fp64_frexp(gx.c.mod, *gx.c.b_ptr, lanes, gx.arg(0), exp_mty)
                                  : emit_frexp_pair(gx.c.mod, *gx.c.b_ptr, gx.arg(0), ffb, lanes, exp_mty);
  out.valid = true; out.spv_type = gx.rtid; out.cols = {sig, expv};
  return true;
}

bool glsl_fmix(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0), y = gx.arg(1), a = gx.arg(2);
  return glsl_set_scalar(gx.rtid, b.binop(Op::FAdd, x, b.binop(Op::FMul, b.binop(Op::FSub, y, x), a)), out);
}

bool glsl_imix(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  return glsl_set_scalar(gx.rtid, b.select(b.coerce_bool(gx.arg(2)), gx.arg(1), gx.arg(0)), out);
}

bool glsl_step(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId edge = gx.arg(0), x = gx.arg(1);
  uint32_t vc = (gx.self.types[gx.rtid].kind == STypeKind::Vec) ? gx.self.types[gx.rtid].count : 0u;
  ValueId one = splat_const_f(mod, b, gx.fbits, vc, 1.0f);
  return glsl_set_scalar(gx.rtid, b.select(b.fcmp(FCmpPred::OLt, x, edge), mod.c_zero(mod.value_type(x)), one), out);
}

bool glsl_smoothstep(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId e0 = gx.arg(0), e1 = gx.arg(1), x = gx.arg(2);
  TypeId xt = mod.value_type(x);
  uint32_t vc = (gx.self.types[gx.rtid].kind == STypeKind::Vec) ? gx.self.types[gx.rtid].count : 0u;
  ValueId one = splat_const_f(mod, b, gx.fbits, vc, 1.0f);
  ValueId two = splat_const_f(mod, b, gx.fbits, vc, 2.0f);
  ValueId three = splat_const_f(mod, b, gx.fbits, vc, 3.0f);
  ValueId raw = b.binop(Op::FDiv, b.binop(Op::FSub, x, e0), b.binop(Op::FSub, e1, e0));
  FuncId cfn = mod.declare_func(gx.fpfx + "clamp." + gx.s, xt, {xt, xt, xt});
  ValueId t = b.call(cfn, {raw, mod.c_zero(xt), one}, true);
  return glsl_set_scalar(gx.rtid, b.binop(Op::FMul, b.binop(Op::FMul, t, t), b.binop(Op::FSub, three, b.binop(Op::FMul, two, t))), out);
}

bool glsl_fma(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  return glsl_set_scalar(gx.rtid, b.binop(Op::FAdd, b.binop(Op::FMul, gx.arg(0), gx.arg(1)), gx.arg(2)), out);
}

bool glsl_ldexp(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0), e = gx.arg(1);
  TypeId xty = mod.value_type(x);
  const Type &xt = mod.types[xty.id];
  const uint32_t vc = (xt.kind == TypeKind::Vector) ? xt.bits_or_count : 0u;
  TypeId ety = vc ? mod.ty_vec(mod.ty_i32(), vc) : mod.ty_i32();
  const Type &et_in = mod.types[mod.value_type(e).id];
  const uint32_t ebits = (et_in.kind == TypeKind::Vector) ? mod.types[et_in.elem.id].bits_or_count : et_in.bits_or_count;
  if (ebits > 32u) {
    /* Saturate signed >32-bit exponents before truncating to i32 so values like +-2^32
     * cannot wrap modulo 2^32 to 0; [-4096, 4096] spans beyond IEEE f16/f32/f64 range. */
    ValueId lo = splat_const_i(mod, b, ebits, vc, -4096ll);
    ValueId hi = splat_const_i(mod, b, ebits, vc, 4096ll);
    e = b.select(b.icmp(ICmpPred::SLt, e, lo), lo, b.select(b.icmp(ICmpPred::SGt, e, hi), hi, e));
  }
  if (mod.value_type(e) != ety) e = b.coerce_int(e, ety, true);
  FuncId fn = mod.declare_func("air.ldexp." + gx.s, xty, {xty, ety});
  return glsl_set_scalar(gx.rtid, b.call(fn, {x, e}, false), out);
}

bool glsl_pack_half2x16(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0);
  ValueId h0 = b.cast(Op::ZExt, b.cast(Op::BitCast, b.cast(Op::FPTrunc, b.extract_elt(x, 0u), mod.ty_half()), mod.ty_i16()), mod.ty_i32());
  ValueId h1 = b.cast(Op::ZExt, b.cast(Op::BitCast, b.cast(Op::FPTrunc, b.extract_elt(x, 1u), mod.ty_half()), mod.ty_i16()), mod.ty_i32());
  return glsl_set_scalar(gx.rtid, b.binop(Op::Or, h0, b.binop(Op::Shl, h1, mod.c_i32(16))), out);
}

bool glsl_unpack_half2x16(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0);
  ValueId f0 = b.cast(Op::FPExt, b.cast(Op::BitCast, b.cast(Op::Trunc, x, mod.ty_i16()), mod.ty_half()), mod.ty_float());
  ValueId f1 = b.cast(Op::FPExt, b.cast(Op::BitCast, b.cast(Op::Trunc, b.binop(Op::LShr, x, mod.c_i32(16)), mod.ty_i16()), mod.ty_half()), mod.ty_float());
  return glsl_set_scalar(gx.rtid, b.make_f2(f0, f1), out);
}

bool glsl_unpack_double2x32(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0);
  ValueId lo = b.cast(Op::Trunc, x, mod.ty_i32());
  ValueId hi = b.cast(Op::Trunc, b.binop(Op::LShr, x, mod.c_i64(32)), mod.ty_i32());
  ValueId v2 = b.insert_elt(mod.c_undef(mod.ty_i2()), lo, 0u);
  return glsl_set_scalar(gx.rtid, b.insert_elt(v2, hi, 1u), out);
}

bool glsl_length(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0);
  uint32_t atid = gx.c.vals[gx.self.words[gx.pos + 5u]].spv_type;
  ValueId r = (gx.self.types[atid].kind == STypeKind::Float)
                  ? b.air_unary(gx.fpfx + "fabs." + gx.fsuf, x)
                  : b.air_unary(gx.fpfx + "sqrt." + gx.fsuf, emit_fdot(gx.c.mod, b, x, x, gx.self.types[atid].count));
  return glsl_set_scalar(gx.rtid, r, out);
}

bool glsl_distance(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  ValueId d = b.binop(Op::FSub, gx.arg(0), gx.arg(1));
  uint32_t atid = gx.c.vals[gx.self.words[gx.pos + 5u]].spv_type;
  ValueId r = (gx.self.types[atid].kind == STypeKind::Float)
                  ? b.air_unary(gx.fpfx + "fabs." + gx.fsuf, d)
                  : b.air_unary(gx.fpfx + "sqrt." + gx.fsuf, emit_fdot(gx.c.mod, b, d, d, gx.self.types[atid].count));
  return glsl_set_scalar(gx.rtid, r, out);
}

bool glsl_cross(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  if (gx.self.types[gx.rtid].kind != STypeKind::Vec || gx.self.types[gx.rtid].count != 3u) return false;
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0), y = gx.arg(1);
  ValueId x0 = b.extract_elt(x, 0u), x1 = b.extract_elt(x, 1u), x2 = b.extract_elt(x, 2u);
  ValueId y0 = b.extract_elt(y, 0u), y1 = b.extract_elt(y, 1u), y2 = b.extract_elt(y, 2u);
  ValueId res = gx.c.mod.c_undef(gx.self.to_mir_type(gx.c.mod, gx.rtid));
  res = b.insert_elt(res, b.binop(Op::FSub, b.binop(Op::FMul, x1, y2), b.binop(Op::FMul, x2, y1)), 0u);
  res = b.insert_elt(res, b.binop(Op::FSub, b.binop(Op::FMul, x2, y0), b.binop(Op::FMul, x0, y2)), 1u);
  res = b.insert_elt(res, b.binop(Op::FSub, b.binop(Op::FMul, x0, y1), b.binop(Op::FMul, x1, y0)), 2u);
  return glsl_set_scalar(gx.rtid, res, out);
}

bool glsl_normalize(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Builder &b = *gx.c.b_ptr;
  ValueId x = gx.arg(0);
  if (gx.self.types[gx.rtid].kind == STypeKind::Float) {
    return glsl_set_scalar(gx.rtid, b.binop(Op::FDiv, x, b.air_unary(gx.fpfx + "fabs." + gx.fsuf, x)), out);
  }
  uint32_t n = gx.self.types[gx.rtid].count;
  ValueId inv = b.air_unary(gx.fpfx + "rsqrt." + gx.fsuf, emit_fdot(gx.c.mod, b, x, x, n));
  return glsl_set_scalar(gx.rtid, b.binop(Op::FMul, x, splat_scalar(gx.c.mod, b, inv, n)), out);
}

bool glsl_faceforward(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId N = gx.arg(0), I = gx.arg(1), Nref = gx.arg(2);
  ValueId dp = (gx.self.types[gx.rtid].kind == STypeKind::Float)
                   ? b.binop(Op::FMul, Nref, I)
                   : emit_fdot(mod, b, Nref, I, gx.self.types[gx.rtid].count);
  return glsl_set_scalar(gx.rtid, b.select(b.fcmp(FCmpPred::OLt, dp, splat_const_f(mod, b, gx.fbits, 0u, 0.0f)), N, emit_fneg(mod, b, N)), out);
}

bool glsl_reflect(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId I = gx.arg(0), N = gx.arg(1);
  ValueId two_s = splat_const_f(mod, b, gx.fbits, 0u, 2.0f);
  if (gx.self.types[gx.rtid].kind == STypeKind::Float) {
    ValueId dp = b.binop(Op::FMul, N, I);
    return glsl_set_scalar(gx.rtid, b.binop(Op::FSub, I, b.binop(Op::FMul, b.binop(Op::FMul, two_s, dp), N)), out);
  }
  uint32_t n = gx.self.types[gx.rtid].count;
  ValueId sc = splat_scalar(mod, b, b.binop(Op::FMul, two_s, emit_fdot(mod, b, N, I, n)), n);
  return glsl_set_scalar(gx.rtid, b.binop(Op::FSub, I, b.binop(Op::FMul, sc, N)), out);
}

bool glsl_refract(const GlslCtx &gx, const GlslOpEntry &, MVal &out) {
  Module &mod = gx.c.mod;
  Builder &b = *gx.c.b_ptr;
  ValueId I = gx.arg(0), N = gx.arg(1), eta = gx.arg(2);
  bool is_sc = (gx.self.types[gx.rtid].kind == STypeKind::Float);
  uint32_t n = is_sc ? 1u : gx.self.types[gx.rtid].count;
  ValueId dp = is_sc ? b.binop(Op::FMul, N, I) : emit_fdot(mod, b, N, I, n);
  ValueId one = splat_const_f(mod, b, gx.fbits, 0u, 1.0f);
  ValueId zero_s = splat_const_f(mod, b, gx.fbits, 0u, 0.0f);
  ValueId k = b.binop(Op::FSub, one, b.binop(Op::FMul, b.binop(Op::FMul, eta, eta), b.binop(Op::FSub, one, b.binop(Op::FMul, dp, dp))));
  ValueId k_pos = b.air_binary("air.fmax." + gx.fsuf, k, zero_s, true);
  ValueId sn = b.binop(Op::FAdd, b.binop(Op::FMul, eta, dp), b.air_unary(gx.fpfx + "sqrt." + gx.fsuf, k_pos));
  ValueId eta_v = is_sc ? eta : splat_scalar(mod, b, eta, n);
  ValueId sn_v  = is_sc ? sn  : splat_scalar(mod, b, sn, n);
  ValueId raw = b.binop(Op::FSub, b.binop(Op::FMul, eta_v, I), b.binop(Op::FMul, sn_v, N));
  return glsl_set_scalar(gx.rtid, b.select(b.fcmp(FCmpPred::OLt, k, zero_s), mod.c_zero(mod.value_type(I)), raw), out);
}

/* --- Software IEEE-754 FP64 handlers (unified in kGlslOps[82]) --- */

using Fp64UnaryFn = ValueId (*)(Module &, Builder &, ValueId);
constexpr Fp64UnaryFn kFp64UnaryOps[9] = {
  fp64_round_even, fp64_trunc, fp64_abs, fp64_floor, fp64_ceil, fp64_fract, fp64_sqrt, fp64_rsqrt, fp64_sign,
};

ValueId glsl_f64_unary(const GlslCtx &gx, const GlslOpEntry &e) {
  return fp64_apply_unary(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), kFp64UnaryOps[e.aux]);
}
ValueId glsl_f64_minmax(const GlslCtx &gx, const GlslOpEntry &e) {
  return fp64_apply_binary(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1),
                           (e.aux == (uint8_t)FCmpPred::OLt) ? fp64_min : fp64_max);
}
ValueId glsl_f64_clamp(const GlslCtx &gx, const GlslOpEntry &) { return fp64_clamp(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1), gx.arg(2)); }
ValueId glsl_f64_mix(const GlslCtx &gx, const GlslOpEntry &)   { return fp64_mix(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1), gx.arg(2)); }
ValueId glsl_f64_scale(const GlslCtx &gx, const GlslOpEntry &e){ return fp64_scale_deg_rad(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), e.aux != 0u); }
ValueId glsl_f64_step(const GlslCtx &gx, const GlslOpEntry &)  { return fp64_step(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1)); }
ValueId glsl_f64_smoothstep(const GlslCtx &gx, const GlslOpEntry &) { return fp64_smoothstep(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1), gx.arg(2)); }
ValueId glsl_f64_fma(const GlslCtx &gx, const GlslOpEntry &)   { return fp64_fma(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1), gx.arg(2)); }
ValueId glsl_f64_ldexp(const GlslCtx &gx, const GlslOpEntry &) { return fp64_ldexp(gx.c.mod, *gx.c.b_ptr, gx.f64_lanes, gx.arg(0), gx.arg(1)); }
ValueId glsl_f64_pack_double(const GlslCtx &gx, const GlslOpEntry &) { return fp64_pack_double2x32(gx.c.mod, *gx.c.b_ptr, gx.arg(0)); }
ValueId glsl_f64_geom(const GlslCtx &gx, const GlslOpEntry &e) {
  Module &mod = gx.c.mod; Builder &b = *gx.c.b_ptr;
  uint32_t atid = gx.c.vals[gx.self.words[gx.pos + 5u]].spv_type;
  uint32_t al = (gx.self.types[atid].kind == STypeKind::Vec) ? gx.self.types[atid].count : 1u;
  using GeomFn = ValueId (*)(Module &, Builder &, uint32_t, const GlslCtx &);
  static constexpr GeomFn kGeom[7] = {
    [](Module &m, Builder &bd, uint32_t l, const GlslCtx &g) { return fp64_length(m, bd, l, g.arg(0)); },
    [](Module &m, Builder &bd, uint32_t l, const GlslCtx &g) { return fp64_distance(m, bd, l, g.arg(0), g.arg(1)); },
    [](Module &m, Builder &bd, uint32_t,   const GlslCtx &g) { return (g.f64_lanes == 3u) ? fp64_cross(m, bd, g.arg(0), g.arg(1)) : ValueId{}; },
    [](Module &m, Builder &bd, uint32_t,   const GlslCtx &g) { return fp64_normalize(m, bd, g.f64_lanes, g.arg(0)); },
    [](Module &m, Builder &bd, uint32_t,   const GlslCtx &g) { return fp64_faceforward(m, bd, g.f64_lanes, g.arg(0), g.arg(1), g.arg(2)); },
    [](Module &m, Builder &bd, uint32_t,   const GlslCtx &g) { return fp64_reflect(m, bd, g.f64_lanes, g.arg(0), g.arg(1)); },
    [](Module &m, Builder &bd, uint32_t,   const GlslCtx &g) { return fp64_refract(m, bd, g.f64_lanes, g.arg(0), g.arg(1), g.arg(2)); },
  };
  return (e.aux < 7u) ? kGeom[e.aux](mod, b, al, gx) : ValueId{};
}

constexpr uint8_t kF = kGlslNeedSuf | kGlslFastPfx | kGlslFastFlag;

constexpr GlslOpEntry kGlslOps[82] = {
  /*  0 */ {  0u, 6u, 0u, 0u,                         nullptr,                      0u,                     nullptr,                 nullptr              },
  /*  1 */ {  1u, 6u, 1u, kGlslNeedSuf,               "rint.",                      0u,                     glsl_air_unary,          glsl_f64_unary       },
  /*  2 */ {  2u, 6u, 1u, kGlslNeedSuf,               "rint.",                      0u,                     glsl_air_unary,          glsl_f64_unary       },
  /*  3 */ {  3u, 6u, 1u, kGlslNeedSuf,               "trunc.",                     1u,                     glsl_air_unary,          glsl_f64_unary       },
  /*  4 */ {  4u, 6u, 1u, kF,                         "fabs.",                      2u,                     glsl_air_unary,          glsl_f64_unary       },
  /*  5 */ {  5u, 6u, 1u, 0u,                         nullptr,                      0u,                     glsl_sabs,               nullptr              },
  /*  6 */ {  6u, 6u, 1u, kGlslNeedSuf,               nullptr,                      8u,                     glsl_fsign,              glsl_f64_unary       },
  /*  7 */ {  7u, 6u, 1u, 0u,                         nullptr,                      0u,                     glsl_ssign,              nullptr              },
  /*  8 */ {  8u, 6u, 1u, kGlslNeedSuf,               "floor.",                     3u,                     glsl_air_unary,          glsl_f64_unary       },
  /*  9 */ {  9u, 6u, 1u, kGlslNeedSuf,               "ceil.",                      4u,                     glsl_air_unary,          glsl_f64_unary       },
  /* 10 */ { 10u, 6u, 1u, kGlslNeedSuf,               nullptr,                      5u,                     glsl_fract,              glsl_f64_unary       },
  /* 11 */ { 11u, 6u, 1u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_scale_const,        glsl_f64_scale       },
  /* 12 */ { 12u, 6u, 1u, kGlslNeedSuf,               nullptr,                      1u,                     glsl_scale_const,        glsl_f64_scale       },
  /* 13 */ { 13u, 6u, 1u, kF,                         "sin.",                       0u,                     glsl_air_unary,          nullptr              },
  /* 14 */ { 14u, 6u, 1u, kF,                         "cos.",                       0u,                     glsl_air_unary,          nullptr              },
  /* 15 */ { 15u, 6u, 1u, kF,                         "tan.",                       0u,                     glsl_air_unary,          nullptr              },
  /* 16 */ { 16u, 6u, 1u, kF,                         "asin.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 17 */ { 17u, 6u, 1u, kF,                         "acos.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 18 */ { 18u, 6u, 1u, kF,                         "atan.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 19 */ { 19u, 6u, 1u, kF,                         "sinh.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 20 */ { 20u, 6u, 1u, kF,                         "cosh.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 21 */ { 21u, 6u, 1u, kGlslNeedSuf,               "tanh.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 22 */ { 22u, 6u, 1u, kF,                         "asinh.",                     0u,                     glsl_air_unary,          nullptr              },
  /* 23 */ { 23u, 6u, 1u, kF,                         "acosh.",                     0u,                     glsl_air_unary,          nullptr              },
  /* 24 */ { 24u, 6u, 1u, kF,                         "atanh.",                     0u,                     glsl_air_unary,          nullptr              },
  /* 25 */ { 25u, 7u, 2u, kGlslNeedSuf,               "atan2.",                     0u,                     glsl_air_binary,         nullptr              },
  /* 26 */ { 26u, 7u, 2u, kF,                         "pow.",                       0u,                     glsl_pow,                nullptr              },
  /* 27 */ { 27u, 6u, 1u, kF,                         "exp.",                       0u,                     glsl_air_unary,          nullptr              },
  /* 28 */ { 28u, 6u, 1u, kF,                         "log.",                       0u,                     glsl_air_unary,          nullptr              },
  /* 29 */ { 29u, 6u, 1u, kF,                         "exp2.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 30 */ { 30u, 6u, 1u, kF,                         "log2.",                      0u,                     glsl_air_unary,          nullptr              },
  /* 31 */ { 31u, 6u, 1u, kF,                         "sqrt.",                      6u,                     glsl_air_unary,          glsl_f64_unary       },
  /* 32 */ { 32u, 6u, 1u, kF,                         "rsqrt.",                     7u,                     glsl_air_unary,          glsl_f64_unary       },
  /* 33 */ { 33u, 6u, 0u, kGlslHandles64,             nullptr,                      0u,                     glsl_det,                nullptr              },
  /* 34 */ { 34u, 6u, 0u, kGlslHandles64,             nullptr,                      0u,                     glsl_mat_inv,            nullptr              },
  /* 35 */ { 35u, 7u, 1u, kGlslNeedSuf | kGlslHandles64, nullptr,                   0u,                     glsl_modf,               nullptr              },
  /* 36 */ { 36u, 6u, 1u, kGlslHandles64,             nullptr,                      0u,                     glsl_modf_struct,        nullptr              },
  /* 37 */ { 37u, 7u, 2u, kF,                         "fmin.",                      (uint8_t)FCmpPred::OLt, glsl_fminmax,            glsl_f64_minmax      },
  /* 38 */ { 38u, 7u, 2u, 0u,                         nullptr,                      (uint8_t)ICmpPred::ULt, glsl_int_minmax,         nullptr              },
  /* 39 */ { 39u, 7u, 2u, 0u,                         nullptr,                      (uint8_t)ICmpPred::SLt, glsl_int_minmax,         nullptr              },
  /* 40 */ { 40u, 7u, 2u, kF,                         "fmax.",                      (uint8_t)FCmpPred::OGt, glsl_fminmax,            glsl_f64_minmax      },
  /* 41 */ { 41u, 7u, 2u, 0u,                         nullptr,                      (uint8_t)ICmpPred::UGt, glsl_int_minmax,         nullptr              },
  /* 42 */ { 42u, 7u, 2u, 0u,                         nullptr,                      (uint8_t)ICmpPred::SGt, glsl_int_minmax,         nullptr              },
  /* 43 */ { 43u, 8u, 3u, kF,                         "clamp.",                     0u,                     glsl_air_clamp,          glsl_f64_clamp       },
  /* 44 */ { 44u, 8u, 3u, 0u,                         nullptr,                      0u,                     glsl_int_clamp,          nullptr              },
  /* 45 */ { 45u, 8u, 3u, kGlslSigned,                nullptr,                      0u,                     glsl_int_clamp,          nullptr              },
  /* 46 */ { 46u, 8u, 3u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_fmix,               glsl_f64_mix         },
  /* 47 */ { 47u, 8u, 3u, 0u,                         nullptr,                      0u,                     glsl_imix,               nullptr              },
  /* 48 */ { 48u, 7u, 2u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_step,               glsl_f64_step        },
  /* 49 */ { 49u, 8u, 3u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_smoothstep,         glsl_f64_smoothstep  },
  /* 50 */ { 50u, 8u, 3u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_fma,                glsl_f64_fma         },
  /* 51 */ { 51u, 7u, 1u, kGlslNeedSuf | kGlslHandles64, nullptr,                   0u,                     glsl_frexp,              nullptr              },
  /* 52 */ { 52u, 6u, 1u, kGlslHandles64,             nullptr,                      0u,                     glsl_frexp_struct,       nullptr              },
  /* 53 */ { 53u, 7u, 2u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_ldexp,              glsl_f64_ldexp       },
  /* 54 */ { 54u, 6u, 1u, 0u,                         "air.pack.snorm4x8.v4f32",    0u,                     glsl_pack_norm,          nullptr              },
  /* 55 */ { 55u, 6u, 1u, 0u,                         "air.pack.unorm4x8.v4f32",    0u,                     glsl_pack_norm,          nullptr              },
  /* 56 */ { 56u, 6u, 1u, 0u,                         "air.pack.snorm2x16.v2f32",   0u,                     glsl_pack_norm,          nullptr              },
  /* 57 */ { 57u, 6u, 1u, 0u,                         "air.pack.unorm2x16.v2f32",   0u,                     glsl_pack_norm,          nullptr              },
  /* 58 */ { 58u, 6u, 1u, 0u,                         nullptr,                      0u,                     glsl_pack_half2x16,      nullptr              },
  /* 59 */ { 59u, 6u, 1u, 0u,                         nullptr,                      0u,                     nullptr,                 glsl_f64_pack_double },
  /* 60 */ { 60u, 6u, 1u, kGlslVec2,                  "air.unpack.snorm2x16.v2f32", 0u,                     glsl_unpack_norm,        nullptr              },
  /* 61 */ { 61u, 6u, 1u, kGlslVec2,                  "air.unpack.unorm2x16.v2f32", 0u,                     glsl_unpack_norm,        nullptr              },
  /* 62 */ { 62u, 6u, 1u, 0u,                         nullptr,                      0u,                     glsl_unpack_half2x16,    nullptr              },
  /* 63 */ { 63u, 6u, 1u, 0u,                         "air.unpack.snorm4x8.v4f32",  0u,                     glsl_unpack_norm,        nullptr              },
  /* 64 */ { 64u, 6u, 1u, 0u,                         "air.unpack.unorm4x8.v4f32",  0u,                     glsl_unpack_norm,        nullptr              },
  /* 65 */ { 65u, 6u, 1u, 0u,                         nullptr,                      0u,                     glsl_unpack_double2x32,  nullptr              },
  /* 66 */ { 66u, 6u, 1u, kGlslNeedSuf,               nullptr,                      0u,                     glsl_length,             glsl_f64_geom        },
  /* 67 */ { 67u, 7u, 2u, kGlslNeedSuf,               nullptr,                      1u,                     glsl_distance,           glsl_f64_geom        },
  /* 68 */ { 68u, 7u, 2u, kGlslNeedSuf,               nullptr,                      2u,                     glsl_cross,              glsl_f64_geom        },
  /* 69 */ { 69u, 6u, 1u, kGlslNeedSuf,               nullptr,                      3u,                     glsl_normalize,          glsl_f64_geom        },
  /* 70 */ { 70u, 8u, 3u, kGlslNeedSuf,               nullptr,                      4u,                     glsl_faceforward,        glsl_f64_geom        },
  /* 71 */ { 71u, 7u, 2u, kGlslNeedSuf,               nullptr,                      5u,                     glsl_reflect,            glsl_f64_geom        },
  /* 72 */ { 72u, 8u, 3u, kGlslNeedSuf,               nullptr,                      6u,                     glsl_refract,            glsl_f64_geom        },
  /* 73 */ { 73u, 6u, 1u, 0u,                         nullptr,                      0u,                     glsl_find_bit,           nullptr              },
  /* 74 */ { 74u, 6u, 1u, 0u,                         nullptr,                      1u,                     glsl_find_bit,           nullptr              },
  /* 75 */ { 75u, 6u, 1u, 0u,                         nullptr,                      2u,                     glsl_find_bit,           nullptr              },
  /* 76 */ { 76u, 6u, 0u, 0u,                         nullptr,                      1u,                     glsl_interp,             nullptr              },
  /* 77 */ { 77u, 7u, 0u, 0u,                         nullptr,                      2u,                     glsl_interp,             nullptr              },
  /* 78 */ { 78u, 7u, 0u, 0u,                         nullptr,                      3u,                     glsl_interp,             nullptr              },
  /* 79 */ { 79u, 7u, 2u, kF,                         "fmin.",                      (uint8_t)FCmpPred::OLt, glsl_fminmax,            glsl_f64_minmax      },
  /* 80 */ { 80u, 7u, 2u, kF,                         "fmax.",                      (uint8_t)FCmpPred::OGt, glsl_fminmax,            glsl_f64_minmax      },
  /* 81 */ { 81u, 8u, 3u, kF,                         "clamp.",                     0u,                     glsl_air_clamp,          glsl_f64_clamp       },
};

consteval bool verify_glsl_table() {
  for (size_t i = 0; i < sizeof(kGlslOps) / sizeof(kGlslOps[0]); ++i) {
    if (kGlslOps[i].gop != i) return false;
    if (i > 0u && !kGlslOps[i].fn && !kGlslOps[i].fp64_fn) return false;
  }
  return true;
}
static_assert(verify_glsl_table(), "kGlslOps index/completeness drift");

}  // namespace

bool SpvLowerer::lower_glsl_ext_inst(LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len >= 4u && non_semantic_ext_ids.count(words[pos + 3u])) {
    uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
    if (rid < id_bound) {
      const bool is_void = (rtid >= id_bound || types[rtid].kind == STypeKind::Void);
      TypeId mt = is_void ? TypeId{} : to_mir_type(c.mod, rtid);
      c.vals[rid] = mt.valid() ? MVal::scalar(rtid, c.mod.c_zero(mt)) : MVal::scalar(rtid, {});
    }
    return true;
  }
  if (len < 6u || words[pos + 3u] != glsl_ext_id) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], gop = words[pos + 4u];
  if (rid >= id_bound) return false;

  uint32_t f64_lanes = 0u;
  const bool is_f64 = is_fp64_ty(rtid, f64_lanes);
  if (gop >= (sizeof(kGlslOps) / sizeof(kGlslOps[0]))) {
    AIR_FAIL(is_f64 ? "glsl_ext_fp64" : "glsl_ext", gop);
  }
  const GlslOpEntry &e = kGlslOps[gop];

  const bs_mem::Str empty_s;
  GlslCtx probe{*this, c, pos, len, rtid, rid, 0u, f64_lanes, empty_s, empty_s, empty_s};
  if (is_f64 && (e.fp64_fn || (e.flags & kGlslHandles64) == 0u)) {
    if (!e.fp64_fn) AIR_FAIL("glsl_ext_fp64", gop);
    if (len < e.min_words) AIR_FAIL("glsl_ext_fp64_invalid", gop);
    for (uint32_t i = 0u; i < e.val_args; ++i) {
      if (!probe.arg(i).valid()) AIR_FAIL("glsl_ext_fp64_invalid", gop);
    }
    ValueId res64 = e.fp64_fn(probe, e);
    if (!res64.valid()) AIR_FAIL("glsl_ext_fp64_invalid", gop);
    c.vals[rid] = MVal::scalar(rtid, res64);
    return true;
  }

  if (!e.fn) AIR_FAIL("glsl_ext", gop);
  const bs_mem::Str s = probe.type_suf(rtid);
  const uint32_t fbits = probe.float_bits_of(rtid);
  const bs_mem::Str fpfx = (fbits == 16u || (float_ctrl_mask & 0xAu) != 0u) ? "air." : "air.fast_";
  const bs_mem::Str fsuf = (fbits == 16u) ? "f16" : "f32";
  GlslCtx gx{*this, c, pos, len, rtid, rid, fbits, f64_lanes, s, fpfx, fsuf};

  if (len < e.min_words || (!is_f64 && (e.flags & kGlslNeedSuf) != 0u && s.empty())) {
    AIR_FAIL("glsl_ext_invalid", gop);
  }
  for (uint32_t i = 0u; i < e.val_args; ++i) {
    if (!gx.arg(i).valid()) AIR_FAIL("glsl_ext_invalid", gop);
  }
  MVal out;
  if (!e.fn(gx, e, out)) {
    if (!fail_reason) AIR_FAIL("glsl_ext_invalid", gop);
    return false;
  }
  c.vals[rid] = std::move(out);
  return true;
}

ValueId emit_quantize_to_f16(Module &mod, Builder &b, ValueId x) {
  const Type &xt = mod.types[mod.value_type(x).id];
  const uint32_t vc = (xt.kind == TypeKind::Vector) ? xt.bits_or_count : 0u;
  TypeId hty = (vc >= 2u) ? mod.ty_vec(mod.ty_half(), vc) : mod.ty_half();
  TypeId ity = (vc >= 2u) ? mod.ty_vec(mod.ty_i16(), vc) : mod.ty_i16();
  ValueId h = b.cast(Op::FPTrunc, x, hty);
  ValueId hb = b.cast(Op::BitCast, h, ity);
  ValueId exp_mask = splat_const_i(mod, b, 16u, vc, 0x7C00ll);
  ValueId sgn_mask = splat_const_i(mod, b, 16u, vc, 0x8000ll);
  ValueId z16 = splat_const_i(mod, b, 16u, vc, 0ll);
  ValueId is_sub = b.icmp(ICmpPred::Eq, b.binop(Op::And, hb, exp_mask), z16);
  ValueId fl = b.select(is_sub, b.binop(Op::And, hb, sgn_mask), hb);
  return b.cast(Op::FPExt, b.cast(Op::BitCast, fl, hty), mod.value_type(x));
}

namespace {

bool math_quantize_f16(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], aid = self.words[pos + 3u];
  if (rid >= self.id_bound || aid >= self.id_bound || !c.vals[aid].valid || !c.vals[aid].v.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, emit_quantize_to_f16(c.mod, *c.b_ptr, c.vals[aid].v));
  return true;
}

ValueId emit_mul64_hi(Module &mod, Builder &b, ValueId a, ValueId bv, uint32_t vc, bool is_signed) {
  ValueId m32 = splat_const_i(mod, b, 64u, vc, 0xFFFFFFFFll);
  ValueId s32 = splat_const_i(mod, b, 64u, vc, 32ll);
  ValueId alo = b.binop(Op::And, a, m32), ahi = b.binop(Op::LShr, a, s32);
  ValueId blo = b.binop(Op::And, bv, m32), bhi = b.binop(Op::LShr, bv, s32);
  ValueId p0 = b.binop(Op::Mul, alo, blo), p1 = b.binop(Op::Mul, alo, bhi);
  ValueId p2 = b.binop(Op::Mul, ahi, blo), p3 = b.binop(Op::Mul, ahi, bhi);
  ValueId mid = b.binop(Op::Add, b.binop(Op::Add, b.binop(Op::LShr, p0, s32), b.binop(Op::And, p1, m32)),
                        b.binop(Op::And, p2, m32));
  ValueId hi = b.binop(Op::Add, b.binop(Op::Add, p3, b.binop(Op::LShr, p1, s32)),
                       b.binop(Op::Add, b.binop(Op::LShr, p2, s32), b.binop(Op::LShr, mid, s32)));
  if (is_signed) {
    ValueId z = splat_const_i(mod, b, 64u, vc, 0ll);
    ValueId ca = b.select(b.icmp(ICmpPred::SLt, a, z), bv, z);
    ValueId cb = b.select(b.icmp(ICmpPred::SLt, bv, z), a, z);
    hi = b.binop(Op::Sub, hi, b.binop(Op::Add, ca, cb));
  }
  return hi;
}

bool math_ext_int(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t aid = self.words[pos + 3u], bid = self.words[pos + 4u];
  if (rid >= self.id_bound || aid >= self.id_bound || bid >= self.id_bound ||
      !c.vals[aid].valid || !c.vals[bid].valid || !c.vals[aid].v.valid() || !c.vals[bid].v.valid()) return false;
  const SType &rt = self.types[rtid];
  if (rt.kind != STypeKind::Struct || rt.members.size() != 2u) return false;
  const SType &mt = self.types[rt.members[0]];
  const SType &et = (mt.kind == STypeKind::Vec) ? self.types[mt.elem] : mt;
  uint32_t vc = (mt.kind == STypeKind::Vec) ? mt.count : 0u;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  TypeId mty = self.to_mir_type(mod, rt.members[0]);
  if (!mty.valid()) return false;
  ValueId av = c.vals[aid].v, bv = c.vals[bid].v, lo, hi;
  if (op == OpIAddCarry) {
    lo = b.binop(Op::Add, av, bv);
    hi = b.cast(Op::ZExt, b.icmp(ICmpPred::ULt, lo, av), mty);
  } else if (op == OpISubBorrow) {
    lo = b.binop(Op::Sub, av, bv);
    hi = b.cast(Op::ZExt, b.icmp(ICmpPred::ULt, av, bv), mty);
  } else if (et.bits == 64u) {
    lo = b.binop(Op::Mul, av, bv);
    hi = emit_mul64_hi(mod, b, av, bv, vc, op == OpSMulExtended);
  } else {
    TypeId ws = (et.bits == 8u) ? mod.ty_i16() : (et.bits == 16u) ? mod.ty_i32() : mod.ty_i64();
    TypeId wty = (vc >= 2u) ? mod.ty_vec(ws, vc) : ws;
    Op ext = (op == OpSMulExtended) ? Op::SExt : Op::ZExt;
    ValueId prod = b.binop(Op::Mul, b.cast(ext, av, wty), b.cast(ext, bv, wty));
    lo = b.cast(Op::Trunc, prod, mty);
    hi = b.cast(Op::Trunc, b.binop(Op::LShr, prod, splat_const_i(mod, b, et.bits * 2u, vc, (int64_t)et.bits)), mty);
  }
  MVal res; res.valid = true; res.spv_type = rtid; res.cols = {lo, hi};
  c.vals[rid] = std::move(res);
  return true;
}

ValueId emit_sat_i128_to_int(Module &mod, Builder &b, ValueId slo, ValueId shi,
                             uint32_t rbits, TypeId rty, bool res_signed) {
  ValueId z64 = mod.c_i64(0), neg1 = mod.c_i64(-1);
  if (!res_signed) {
    uint64_t umax = (rbits >= 64u) ? UINT64_MAX : ((1ull << rbits) - 1ull);
    ValueId hi_nz = b.icmp(ICmpPred::Ne, shi, z64);
    ValueId ovf = (rbits < 64u) ? b.binop(Op::Or, hi_nz, b.icmp(ICmpPred::UGt, slo, mod.c_i64((int64_t)umax))) : hi_nz;
    ValueId cl = b.select(ovf, mod.c_i64((int64_t)umax), slo);
    return (rbits < 64u) ? b.cast(Op::Trunc, cl, rty) : cl;
  }
  int64_t smax = (rbits >= 64u) ? INT64_MAX : ((1ll << (rbits - 1u)) - 1ll);
  int64_t smin = (rbits >= 64u) ? INT64_MIN : -(1ll << (rbits - 1u));
  ValueId ovf_hi = b.binop(Op::Or, b.icmp(ICmpPred::SGt, shi, z64),
                           b.binop(Op::And, b.icmp(ICmpPred::Eq, shi, z64), b.icmp(ICmpPred::UGt, slo, mod.c_i64(smax))));
  ValueId ovf_lo = b.binop(Op::Or, b.icmp(ICmpPred::SLt, shi, neg1),
                           b.binop(Op::And, b.icmp(ICmpPred::Eq, shi, neg1), b.icmp(ICmpPred::ULt, slo, mod.c_i64(smin))));
  ValueId cl = b.select(ovf_hi, mod.c_i64(smax), b.select(ovf_lo, mod.c_i64(smin), slo));
  return (rbits < 64u) ? b.cast(Op::Trunc, cl, rty) : cl;
}

struct IntDotDesc { uint16_t op; bool a_signed; bool b_signed; bool acc_sat; };
constexpr IntDotDesc kIntDotOps[6] = {
  { OpSDot,        true,  true,  false },
  { OpUDot,        false, false, false },
  { OpSUDot,       true,  false, false },
  { OpSDotAccSat,  true,  true,  true  },
  { OpUDotAccSat,  false, false, true  },
  { OpSUDotAccSat, true,  false, true  },
};

bool math_int_dot(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  const IntDotDesc *dd = nullptr;
  for (const IntDotDesc &e : kIntDotOps) { if (e.op == op) { dd = &e; break; } }
  if (!dd || len < (dd->acc_sat ? 6u : 5u)) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t aid = self.words[pos + 3u], bid = self.words[pos + 4u];
  if (rid >= self.id_bound || aid >= self.id_bound || bid >= self.id_bound ||
      !c.vals[aid].valid || !c.vals[bid].valid || !c.vals[aid].v.valid() || !c.vals[bid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &rt = self.types[rtid], &ta = self.types[c.vals[aid].spv_type];
  TypeId rty = self.to_mir_type(mod, rtid);
  if (!rty.valid() || rt.kind != STypeKind::Int) return false;
  bool packed = (ta.kind == STypeKind::Int);
  uint32_t n = packed ? 4u : ta.count;
  uint32_t ebits = packed ? 8u : self.types[ta.elem].bits;
  auto lane = [&](ValueId v, uint32_t k) -> ValueId {
    if (!packed) return b.extract_elt(v, k);
    return b.cast(Op::Trunc, k ? b.binop(Op::LShr, v, mod.c_i32((int32_t)(k * 8u))) : v, mod.ty_i8());
  };
  if (!dd->acc_sat) {
    ValueId acc = mod.c_int(rty, 0);
    for (uint32_t k = 0u; k < n; k++) {
      ValueId ak = b.coerce_int(lane(c.vals[aid].v, k), rty, dd->a_signed);
      ValueId bk = b.coerce_int(lane(c.vals[bid].v, k), rty, dd->b_signed);
      acc = b.binop(Op::Add, acc, b.binop(Op::Mul, ak, bk));
    }
    c.vals[rid] = MVal::scalar(rtid, acc);
    return true;
  }
  uint32_t acid = self.words[pos + 5u];
  if (acid >= self.id_bound || !c.vals[acid].valid || !c.vals[acid].v.valid()) return false;
  bool res_signed = dd->a_signed || dd->b_signed;
  ValueId slo = b.coerce_int(c.vals[acid].v, mod.ty_i64(), res_signed);
  ValueId shi = res_signed ? b.binop(Op::AShr, slo, mod.c_i64(63)) : mod.c_i64(0);
  auto add128 = [&](ValueId plo, ValueId phi) {
    ValueId nlo = b.binop(Op::Add, slo, plo);
    ValueId cy = b.cast(Op::ZExt, b.icmp(ICmpPred::ULt, nlo, slo), mod.ty_i64());
    shi = b.binop(Op::Add, b.binop(Op::Add, shi, phi), cy);
    slo = nlo;
  };
  for (uint32_t k = 0u; k < n; k++) {
    ValueId ak = b.coerce_int(lane(c.vals[aid].v, k), mod.ty_i64(), dd->a_signed);
    ValueId bk = b.coerce_int(lane(c.vals[bid].v, k), mod.ty_i64(), dd->b_signed);
    ValueId plo = b.binop(Op::Mul, ak, bk);
    ValueId phi = (ebits == 64u) ? emit_mul64_hi(mod, b, ak, bk, 0u, res_signed)
                : res_signed     ? b.binop(Op::AShr, plo, mod.c_i64(63)) : mod.c_i64(0);
    add128(plo, phi);
  }
  c.vals[rid] = MVal::scalar(rtid, emit_sat_i128_to_int(mod, b, slo, shi, rt.bits, rty, res_signed));
  return true;
}

using Fp64BinFn = ValueId (*)(Module &, Builder &, ValueId, ValueId);
constexpr Fp64BinFn kFp64Binops[5] = { fp64_add, fp64_sub, fp64_mul, fp64_div, fp64_frem };

bool alu_unary_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, const SpvAluEntry &ae) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], aid = self.words[pos + 3u];
  if (rid >= self.id_bound || aid >= self.id_bound || !c.vals[aid].valid || !c.vals[aid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId r;
  if (op == OpFNegate || op == OpSNegate) {
    uint32_t f64_lanes = 0u;
    if (op == OpFNegate && self.is_fp64_ty(rtid, f64_lanes)) {
      r = fp64_apply_unary(mod, b, f64_lanes, c.vals[aid].v, fp64_neg);
    } else {
      r = (op == OpFNegate) ? emit_fneg(mod, b, c.vals[aid].v) : emit_sneg(mod, b, c.vals[aid].v);
    }
  } else if (ae.aux == 2u) { /* OpLogicalNot */
    uint32_t vcnt = (self.types[rtid].kind == STypeKind::Vec) ? self.types[rtid].count : 0u;
    r = b.binop(Op::Xor, c.vals[aid].v, splat_const_bool(mod, b, vcnt, true));
  } else { /* OpNot */
    const SType &rt = self.types[rtid];
    const SType &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
    uint32_t vcnt = (rt.kind == STypeKind::Vec) ? rt.count : 0u;
    ValueId ones = splat_const_i(mod, b, et.bits, vcnt, -1ll);
    if (!ones.valid()) return false;
    r = b.binop(Op::Xor, c.vals[aid].v, ones);
  }
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool alu_binop_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, const SpvAluEntry &ae) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t a = self.words[pos + 3u], b_id = self.words[pos + 4u];
  if (rid >= self.id_bound || a >= self.id_bound || b_id >= self.id_bound ||
      !c.vals[a].valid || !c.vals[b_id].valid || !c.vals[a].v.valid() || !c.vals[b_id].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (ae.flags & kSpvAluSMod) {
    ValueId av = c.vals[a].v, bv = c.vals[b_id].v, z = mod.c_zero(mod.value_type(av));
    ValueId rem = b.binop(Op::SRem, av, bv);
    ValueId nz = b.icmp(ICmpPred::Ne, rem, z);
    ValueId ds = b.icmp(ICmpPred::SLt, b.binop(Op::Xor, rem, bv), z);
    c.vals[rid] = MVal::scalar(rtid, b.select(b.binop(Op::And, nz, ds), b.binop(Op::Add, rem, bv), rem));
    return true;
  }
  uint32_t f64_lanes = 0u;
  if ((ae.flags & kSpvAluFp64Arith) && self.is_fp64_ty(rtid, f64_lanes)) {
    c.vals[rid] = MVal::scalar(rtid, fp64_apply_binary(mod, b, f64_lanes, c.vals[a].v, c.vals[b_id].v, kFp64Binops[ae.aux]));
    return true;
  }
  ValueId lhs = c.vals[a].v, rhs = c.vals[b_id].v;
  if (ae.kind == SpvAluKind::ShiftBinop) {
    TypeId lt = mod.value_type(lhs), rmt = mod.value_type(rhs);
    if (lt != rmt) {
      const SType &ta = self.types[c.vals[a].spv_type], &tb = self.types[c.vals[b_id].spv_type];
      uint32_t lb = (ta.kind == STypeKind::Vec) ? self.types[ta.elem].bits : ta.bits;
      uint32_t rb = (tb.kind == STypeKind::Vec) ? self.types[tb.elem].bits : tb.bits;
      rhs = b.cast(rb > lb ? Op::Trunc : Op::ZExt, rhs, lt);
    }
  }
  c.vals[rid] = MVal::scalar(rtid, b.binop(ae.mir_op, lhs, rhs));
  return true;
}

bool lower_ptr_bitcast(SpvLowerer &self, LowerCtx &c, uint32_t rtid, uint32_t rid, uint32_t aid) {
  const MVal &src = c.vals[aid];
  const bool dst_is_ptr = (self.types[rtid].kind == STypeKind::Ptr);
  if (src.is_ptr && dst_is_ptr) {
    MVal pm = src;
    pm.spv_type = rtid;
    c.vals[rid] = pm;
    return true;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (dst_is_ptr) {
    if (!src.v.valid()) return false;
    TypeId sty = mod.value_type(src.v);
    ValueId u64;
    if (sty == mod.ty_i64()) {
      u64 = src.v;
    } else if (sty == mod.ty_i2() || sty == mod.ty_f2()) {
      ValueId v2 = (sty == mod.ty_f2()) ? b.cast(Op::BitCast, src.v, mod.ty_i2()) : src.v;
      ValueId lo = b.cast(Op::ZExt, b.extract_elt(v2, 0u), mod.ty_i64());
      ValueId hi = b.binop(Op::Shl, b.cast(Op::ZExt, b.extract_elt(v2, 1u), mod.ty_i64()), mod.c_i64(32));
      u64 = b.binop(Op::Or, lo, hi);
    } else {
      return false;
    }
    ValueId pv = b.cast(Op::IntToPtr, u64, mod.ty_ptr(mod.ty_i8(), self.ptr_addrspace_for_spv(rtid)));
    if (!pv.valid()) return false;
    c.vals[rid] = self.make_ptr_mval(c, rtid, pv);
    return true;
  }
  ValueId pv = self.resolve_mem_ptr(c, src);
  if (!pv.valid()) return false;
  TypeId dt = self.to_mir_type(mod, rtid);
  if (!dt.valid()) return false;
  ValueId u64 = b.cast(Op::PtrToInt, pv, mod.ty_i64());
  ValueId r;
  if (dt == mod.ty_i64()) {
    r = u64;
  } else if (dt == mod.ty_i2() || dt == mod.ty_f2()) {
    ValueId lo = b.cast(Op::Trunc, u64, mod.ty_i32());
    ValueId hi = b.cast(Op::Trunc, b.binop(Op::LShr, u64, mod.c_i64(32)), mod.ty_i32());
    ValueId v2 = b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), lo, 0u), hi, 1u);
    r = (dt == mod.ty_f2()) ? b.cast(Op::BitCast, v2, mod.ty_f2()) : v2;
  } else {
    return false;
  }
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

ValueId sat_narrow_i64(Module &mod, Builder &b, ValueId iv, uint32_t lanes, uint32_t db, TypeId dt, bool is_signed) {
  if (db >= 64u) return iv;
  auto splat64 = [&](int64_t v) {
    ValueId c = mod.c_i64(v);
    return (lanes > 1u) ? splat_scalar(mod, b, c, lanes) : c;
  };
  if (is_signed) {
    int64_t hi = (int64_t)((1ull << (db - 1u)) - 1ull);
    ValueId lo_v = splat64(-hi - 1ll), hi_v = splat64(hi);
    iv = b.select(b.icmp(ICmpPred::SLt, iv, lo_v), lo_v, b.select(b.icmp(ICmpPred::SGt, iv, hi_v), hi_v, iv));
  } else {
    ValueId hi_v = splat64((int64_t)((1ull << db) - 1ull));
    iv = b.select(b.icmp(ICmpPred::UGt, iv, hi_v), hi_v, iv);
  }
  return b.cast(Op::Trunc, iv, dt);
}

bool alu_cast_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, const SpvAluEntry &ae) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], aid = self.words[pos + 3u];
  if (rid >= self.id_bound || aid >= self.id_bound || !c.vals[aid].valid) return false;
  if (op == OpBitcast && (c.vals[aid].is_ptr || self.types[rtid].kind == STypeKind::Ptr)) {
    return lower_ptr_bitcast(self, c, rtid, rid, aid);
  }
  if (!c.vals[aid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  TypeId dt = self.to_mir_type(mod, rtid);
  if (!dt.valid()) return false;
  ValueId src_v = c.vals[aid].v;
  uint32_t stid = c.vals[aid].spv_type;
  uint32_t sb = self.types[stid].kind == STypeKind::Vec ? self.types[self.types[stid].elem].bits : self.types[stid].bits;
  uint32_t db = self.types[rtid].kind == STypeKind::Vec ? self.types[self.types[rtid].elem].bits : self.types[rtid].bits;
  uint32_t sf64 = 0u, df64 = 0u;
  bool src_f64 = self.is_fp64_ty(stid, sf64), dst_f64 = self.is_fp64_ty(rtid, df64);
  ValueId r;
  if (op != OpBitcast && (src_f64 || dst_f64)) {
    if (op == OpFConvert) {
      if (src_f64 && dst_f64) {
        r = src_v;
      } else if (dst_f64) {
        ValueId fv = src_v;
        if (sb == 16u) fv = b.cast(Op::FPExt, src_v, (df64 > 1u) ? mod.ty_vec(mod.ty_float(), df64) : mod.ty_float());
        r = fp64_apply_unary(mod, b, df64, fv, fp64_from_f32);
      } else if (db == 16u) {
        r = fp64_apply_unary(mod, b, sf64, src_v, (self.dec_fp_rounding[rid] == 1) ? fp64_to_f16_rtz : fp64_to_f16_rte);
      } else {
        r = fp64_apply_unary(mod, b, sf64, src_v, fp64_to_f32);
      }
    } else if ((op == OpConvertSToF || op == OpConvertUToF) && dst_f64) {
      ValueId iv = src_v;
      if (sb < 64u) iv = b.cast(op == OpConvertSToF ? Op::SExt : Op::ZExt, src_v, (df64 > 1u) ? mod.ty_vec(mod.ty_i64(), df64) : mod.ty_i64());
      r = fp64_apply_unary(mod, b, df64, iv, op == OpConvertSToF ? fp64_from_i64 : fp64_from_u64);
    } else if ((op == OpConvertFToS || op == OpConvertFToU) && src_f64) {
      ValueId iv = fp64_apply_unary(mod, b, sf64, src_v, op == OpConvertFToS ? fp64_to_i64 : fp64_to_u64);
      r = sat_narrow_i64(mod, b, iv, sf64, db, dt, op == OpConvertFToS);
    } else {
      return false;
    }
  } else if (mod.value_type(src_v) == dt) {
    r = src_v;
  } else if (ae.kind == SpvAluKind::CastIntWidth) {
    r = b.cast((db < sb) ? Op::Trunc : ((ae.flags & kSpvAluSigned) ? Op::SExt : Op::ZExt), src_v, dt);
  } else if (ae.kind == SpvAluKind::CastFltWidth) {
    if (sb == 32u && db == 16u && self.dec_fp_rounding[rid] == 1) r = emit_f32_to_f16_rtz(mod, b, src_v);
    else r = b.cast(db > sb ? Op::FPExt : Op::FPTrunc, src_v, dt);
  } else {
    r = b.cast(ae.mir_op, src_v, dt);
  }
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool alu_cmp_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, const SpvAluEntry &ae) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t a = self.words[pos + 3u], b_id = self.words[pos + 4u];
  if (rid >= self.id_bound || a >= self.id_bound || b_id >= self.id_bound ||
      !c.vals[a].valid || !c.vals[b_id].valid) return false;
  ValueId r;
  if (ae.kind == SpvAluKind::ICmp) {
    r = c.b_ptr->icmp(static_cast<ICmpPred>(ae.pred), c.vals[a].v, c.vals[b_id].v);
  } else {
    FCmpPred pr = static_cast<FCmpPred>(ae.pred);
    uint32_t f64_lanes = 0u;
    r = self.is_fp64_ty(c.vals[a].spv_type, f64_lanes)
            ? fp64_apply_cmp(c.mod, *c.b_ptr, f64_lanes, pr, c.vals[a].v, c.vals[b_id].v)
            : c.b_ptr->fcmp(pr, c.vals[a].v, c.vals[b_id].v);
  }
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool math_copy_logical(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], oid = self.words[pos + 3u];
  if (rid >= self.id_bound || oid >= self.id_bound || !c.vals[oid].valid) return false;
  c.vals[rid] = c.vals[oid];
  c.vals[rid].spv_type = rtid;
  return true;
}

bool math_fmod(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t a = self.words[pos + 3u], b_id = self.words[pos + 4u];
  if (rid >= self.id_bound || a >= self.id_bound || b_id >= self.id_bound ||
      !c.vals[a].valid || !c.vals[b_id].valid || !c.vals[a].v.valid() || !c.vals[b_id].v.valid()) return false;
  uint32_t f64_l = 0u;
  Builder &b = *c.b_ptr;
  if (self.is_fp64_ty(rtid, f64_l)) {
    c.vals[rid] = MVal::scalar(rtid, fp64_apply_binary(c.mod, b, f64_l, c.vals[a].v, c.vals[b_id].v, fp64_fmod));
    return true;
  }
  const SType &rt = self.types[rtid], &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
  if (et.kind != STypeKind::Float || (et.bits != 32u && et.bits != 16u)) {
    self.fail_reason = "fmod_ty"; self.fail_code = (uint32_t)rt.kind; self.fail_line = __LINE__; return false;
  }
  bs_mem::Str es = (et.bits == 16u) ? "f16" : "f32";
  bs_mem::Str fs = (rt.kind == STypeKind::Vec) ? ("v" + bs_mem::to_str(rt.count) + es) : es;
  ValueId fl = b.air_unary("air.floor." + fs, b.binop(Op::FDiv, c.vals[a].v, c.vals[b_id].v), false);
  c.vals[rid] = MVal::scalar(rtid, b.binop(Op::FSub, c.vals[a].v, b.binop(Op::FMul, c.vals[b_id].v, fl)));
  return true;
}

bool math_transpose(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], mid = self.words[pos + 3u];
  if (rid >= self.id_bound || mid >= self.id_bound || !c.vals[mid].valid || c.vals[mid].cols.empty()) return false;
  const auto &in_cols = c.vals[mid].cols;
  uint32_t in_c = (uint32_t)in_cols.size(), in_r = self.types[self.types[c.vals[mid].spv_type].elem].count;
  TypeId out_ct = self.to_mir_type(c.mod, self.types[rtid].elem);
  if (!out_ct.valid()) return false;
  MVal res; res.valid = true; res.spv_type = rtid; res.cols.resize(in_r);
  for (uint32_t r = 0u; r < in_r; r++) {
    ValueId cv = c.mod.c_undef(out_ct);
    for (uint32_t ci = 0u; ci < in_c; ci++) cv = c.b_ptr->insert_elt(cv, c.b_ptr->extract_elt(in_cols[ci], r), ci);
    res.cols[r] = cv;
  }
  c.vals[rid] = std::move(res);
  return true;
}

bool math_outer_product(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t v1 = self.words[pos + 3u], v2 = self.words[pos + 4u];
  if (rid >= self.id_bound || v1 >= self.id_bound || v2 >= self.id_bound || !c.vals[v1].valid || !c.vals[v2].valid) return false;
  uint32_t rows = self.types[c.vals[v1].spv_type].count, cols = self.types[c.vals[v2].spv_type].count, f64_l = 0u;
  bool is_f64 = self.is_fp64_ty(c.vals[v1].spv_type, f64_l);
  MVal res; res.valid = true; res.spv_type = rtid; res.cols.resize(cols);
  for (uint32_t ci = 0u; ci < cols; ci++) {
    ValueId sv = splat_scalar(c.mod, *c.b_ptr, c.b_ptr->extract_elt(c.vals[v2].v, ci), rows);
    res.cols[ci] = is_f64 ? fp64_apply_binary(c.mod, *c.b_ptr, rows, c.vals[v1].v, sv, fp64_mul)
                          : c.b_ptr->binop(Op::FMul, c.vals[v1].v, sv);
  }
  c.vals[rid] = std::move(res);
  return true;
}

bool math_bit_ops(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  if (rid >= self.id_bound) return false;
  const SType &rt = self.types[rtid], &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
  uint32_t lanes = (rt.kind == STypeKind::Vec) ? rt.count : 1u;
  if (et.kind != STypeKind::Int || (et.bits != 8u && et.bits != 16u && et.bits != 32u && et.bits != 64u)) {
    self.fail_reason = "bitop_ty"; self.fail_code = et.bits; self.fail_line = __LINE__; return false;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  TypeId ret_ety = self.to_mir_type(mod, (rt.kind == STypeKind::Vec) ? rt.elem : rtid);
  auto lane_of = [&](ValueId v, uint32_t l) { return (lanes > 1u) ? b.extract_elt(v, l) : v; };
  auto apply_lanes = [&](auto fn) -> ValueId {
    if (lanes == 1u) return fn(0u);
    ValueId out = mod.c_undef(self.to_mir_type(mod, rtid));
    for (uint32_t l = 0u; l < lanes; l++) out = b.insert_elt(out, fn(l), l);
    return out;
  };
  ValueId r;
  if (op == OpBitReverse || op == OpBitCount) {
    if (len < 4u || self.words[pos + 3u] >= self.id_bound || !c.vals[self.words[pos + 3u]].valid) return false;
    ValueId x = c.vals[self.words[pos + 3u]].v;
    r = apply_lanes([&](uint32_t l) {
      ValueId res_l = (op == OpBitReverse) ? b.bit_reverse(lane_of(x, l)) : b.bit_popcount(lane_of(x, l));
      return b.coerce_int(res_l, ret_ety, false);
    });
  } else if (op == OpBitFieldSExtract || op == OpBitFieldUExtract) {
    if (len < 6u) return false;
    uint32_t bid = self.words[pos + 3u], oid = self.words[pos + 4u], cid = self.words[pos + 5u];
    if (bid >= self.id_bound || oid >= self.id_bound || cid >= self.id_bound ||
        !c.vals[bid].valid || !c.vals[oid].valid || !c.vals[cid].valid) return false;
    ValueId base = c.vals[bid].v, off = b.coerce_int(c.vals[oid].v, ret_ety, false), cnt = b.coerce_int(c.vals[cid].v, ret_ety, false);
    ValueId w_c = mod.c_int(ret_ety, (int64_t)et.bits), z_c = mod.c_int(ret_ety, 0), m_c = mod.c_int(ret_ety, (int64_t)(et.bits - 1u));
    Op shr_op = (op == OpBitFieldSExtract) ? Op::AShr : Op::LShr;
    r = apply_lanes([&](uint32_t l) {
      ValueId bv = lane_of(base, l);
      ValueId sh_l = b.binop(Op::And, b.binop(Op::Sub, w_c, b.binop(Op::Add, off, cnt)), m_c);
      ValueId sh_r = b.binop(Op::And, b.binop(Op::Sub, w_c, cnt), m_c);
      ValueId ext = b.binop(shr_op, b.binop(Op::Shl, bv, sh_l), sh_r);
      return b.select(b.icmp(ICmpPred::Eq, cnt, z_c), z_c, b.select(b.icmp(ICmpPred::UGe, cnt, w_c), bv, ext));
    });
  } else { /* OpBitFieldInsert */
    if (len < 7u) return false;
    uint32_t bid = self.words[pos + 3u], iid = self.words[pos + 4u], oid = self.words[pos + 5u], cid = self.words[pos + 6u];
    if (bid >= self.id_bound || iid >= self.id_bound || oid >= self.id_bound || cid >= self.id_bound ||
        !c.vals[bid].valid || !c.vals[iid].valid || !c.vals[oid].valid || !c.vals[cid].valid) return false;
    ValueId base = c.vals[bid].v, ins = c.vals[iid].v;
    ValueId off = b.coerce_int(c.vals[oid].v, ret_ety, false), cnt = b.coerce_int(c.vals[cid].v, ret_ety, false);
    ValueId w_c = mod.c_int(ret_ety, (int64_t)et.bits), z_c = mod.c_int(ret_ety, 0), m_c = mod.c_int(ret_ety, (int64_t)(et.bits - 1u));
    ValueId one_c = mod.c_int(ret_ety, 1), all1_c = mod.c_int(ret_ety, -1);
    r = apply_lanes([&](uint32_t l) {
      ValueId bv = lane_of(base, l), iv = lane_of(ins, l);
      ValueId s_cnt = b.binop(Op::And, cnt, m_c), s_off = b.binop(Op::And, off, m_c);
      ValueId mask = b.binop(Op::Shl, b.binop(Op::Sub, b.binop(Op::Shl, one_c, s_cnt), one_c), s_off);
      ValueId merged = b.binop(Op::Or, b.binop(Op::And, bv, b.binop(Op::Xor, mask, all1_c)), b.binop(Op::And, b.binop(Op::Shl, iv, s_off), mask));
      return b.select(b.icmp(ICmpPred::Eq, cnt, z_c), bv, b.select(b.icmp(ICmpPred::UGe, cnt, w_c), iv, merged));
    });
  }
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool math_vec_mat_mul(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t a = self.words[pos + 3u], b_id = self.words[pos + 4u];
  if (rid >= self.id_bound || a >= self.id_bound || b_id >= self.id_bound || !c.vals[a].valid || !c.vals[b_id].valid) return false;
  Module &mod = c.mod; Builder &b = *c.b_ptr;
  uint32_t col_tid = (self.types[rtid].kind == STypeKind::Mat) ? self.types[rtid].elem : rtid, f64_l = 0u;
  bool is_f64 = self.is_fp64_ty(col_tid, f64_l);
  auto vmul = [&](ValueId x, ValueId y, uint32_t n) { return is_f64 ? fp64_apply_binary(mod, b, n, x, y, fp64_mul) : b.binop(Op::FMul, x, y); };
  auto vadd = [&](ValueId x, ValueId y, uint32_t n) { return is_f64 ? fp64_apply_binary(mod, b, n, x, y, fp64_add) : b.binop(Op::FAdd, x, y); };
  auto vdot = [&](ValueId x, ValueId y, uint32_t n) { return is_f64 ? fp64_dot(mod, b, n, x, y) : emit_fdot(mod, b, x, y, n); };
  if (op == OpVectorTimesScalar) {
    uint32_t n = self.types[rtid].count;
    c.vals[rid] = MVal::scalar(rtid, vmul(c.vals[a].v, splat_scalar(mod, b, c.vals[b_id].v, n), n));
    return true;
  }
  if (op == OpMatrixTimesScalar) {
    uint32_t rows = self.types[col_tid].count;
    ValueId sv = splat_scalar(mod, b, c.vals[b_id].v, rows);
    MVal res; res.valid = true; res.spv_type = rtid;
    for (ValueId col : c.vals[a].cols) res.cols.push_back(vmul(col, sv, rows));
    c.vals[rid] = std::move(res);
    return true;
  }
  if (op == OpMatrixTimesVector) {
    const auto &cols = c.vals[a].cols; uint32_t rows = self.types[rtid].count;
    if (cols.empty()) return false;
    ValueId acc = vmul(cols[0], splat_scalar(mod, b, b.extract_elt(c.vals[b_id].v, 0u), rows), rows);
    for (uint32_t ci = 1u; ci < cols.size(); ci++) {
      acc = vadd(acc, vmul(cols[ci], splat_scalar(mod, b, b.extract_elt(c.vals[b_id].v, ci), rows), rows), rows);
    }
    c.vals[rid] = MVal::scalar(rtid, acc);
    return true;
  }
  if (op == OpVectorTimesMatrix) {
    const auto &cols = c.vals[b_id].cols; uint32_t vlen = self.types[c.vals[a].spv_type].count;
    ValueId out = mod.c_undef(self.to_mir_type(mod, rtid));
    for (uint32_t ci = 0u; ci < cols.size(); ci++) out = b.insert_elt(out, vdot(c.vals[a].v, cols[ci], vlen), ci);
    c.vals[rid] = MVal::scalar(rtid, out);
    return true;
  }
  const auto &lcols = c.vals[a].cols, &rcols = c.vals[b_id].cols;
  uint32_t rows = self.types[col_tid].count;
  if (lcols.empty() || rcols.empty()) return false;
  MVal res; res.valid = true; res.spv_type = rtid;
  for (ValueId rc : rcols) {
    ValueId acc = vmul(lcols[0], splat_scalar(mod, b, b.extract_elt(rc, 0u), rows), rows);
    for (uint32_t k = 1u; k < lcols.size(); k++) {
      acc = vadd(acc, vmul(lcols[k], splat_scalar(mod, b, b.extract_elt(rc, k), rows), rows), rows);
    }
    res.cols.push_back(acc);
  }
  c.vals[rid] = std::move(res);
  return true;
}

bool math_dot(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t a = self.words[pos + 3u], b_id = self.words[pos + 4u];
  if (rid >= self.id_bound || a >= self.id_bound || b_id >= self.id_bound || !c.vals[a].valid || !c.vals[b_id].valid) return false;
  uint32_t n = self.types[c.vals[a].spv_type].count, f64_l = 0u;
  ValueId r = self.is_fp64_ty(rtid, f64_l) ? fp64_dot(c.mod, *c.b_ptr, n, c.vals[a].v, c.vals[b_id].v)
                                           : emit_fdot(c.mod, *c.b_ptr, c.vals[a].v, c.vals[b_id].v, n);
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool math_vec_dyn(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (op == OpVectorExtractDynamic) {
    if (len < 5u) return false;
    uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], vid = self.words[pos + 3u], iid = self.words[pos + 4u];
    if (rid >= self.id_bound || vid >= self.id_bound || iid >= self.id_bound ||
        !c.vals[vid].valid || !c.vals[vid].v.valid() || !c.vals[iid].valid || !c.vals[iid].v.valid()) return false;
    c.vals[rid] = MVal::scalar(rtid, c.b_ptr->extract_elt_dyn(c.vals[vid].v, c.b_ptr->coerce_to_i32(c.vals[iid].v)));
    return true;
  }
  if (len < 6u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t vid = self.words[pos + 3u], cid = self.words[pos + 4u], iid = self.words[pos + 5u];
  if (rid >= self.id_bound || vid >= self.id_bound || cid >= self.id_bound || iid >= self.id_bound ||
      !c.vals[vid].valid || !c.vals[vid].v.valid() || !c.vals[cid].valid || !c.vals[cid].v.valid() ||
      !c.vals[iid].valid || !c.vals[iid].v.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, c.b_ptr->insert_elt_dyn(c.vals[vid].v, c.vals[cid].v, c.b_ptr->coerce_to_i32(c.vals[iid].v)));
  return true;
}

bool math_deriv(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], pid = self.words[pos + 3u];
  if (rid >= self.id_bound || pid >= self.id_bound || !c.vals[pid].valid || !c.vals[pid].v.valid()) return false;
  const SType &rt = self.types[rtid], &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
  if (et.kind != STypeKind::Float || (et.bits != 32u && et.bits != 16u)) return false;
  const char *base = (op == OpDPdx || op == OpDPdxFine || op == OpDPdxCoarse) ? "air.dfdx."
                   : (op == OpDPdy || op == OpDPdyFine || op == OpDPdyCoarse) ? "air.dfdy." : "air.fwidth.";
  bs_mem::Str nm = base;
  if (rt.kind == STypeKind::Vec) nm += "v" + bs_mem::to_str(rt.count);
  nm += (et.bits == 16u) ? "f16" : "f32";
  c.vals[rid] = MVal::scalar(rtid, c.b_ptr->air_unary(nm, c.vals[pid].v, true));
  return true;
}

bool math_any_all(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], vid = self.words[pos + 3u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  uint32_t n = self.types[c.vals[vid].spv_type].count;
  if (n < 2u || n > 4u) return false;
  ValueId acc = c.b_ptr->extract_elt(c.vals[vid].v, 0u);
  Op bop = (op == OpAny) ? Op::Or : Op::And;
  for (uint32_t k = 1u; k < n; k++) acc = c.b_ptr->binop(bop, acc, c.b_ptr->extract_elt(c.vals[vid].v, k));
  c.vals[rid] = MVal::scalar(rtid, acc);
  return true;
}

struct SpvFpClassOp { uint32_t op; FpClass cls; };
constexpr SpvFpClassOp kSpvFpClassOps[5] = {
  { OpIsNan, FpClass::Nan }, { OpIsInf, FpClass::Inf }, { OpIsFinite, FpClass::Finite },
  { OpIsNormal, FpClass::Normal }, { OpSignBitSet, FpClass::SignBit },
};

bool math_fp_pred(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], vid = self.words[pos + 3u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  for (const SpvFpClassOp &e : kSpvFpClassOps) {
    if (e.op != op) continue;
    ValueId r = emit_fp_class_test(c.mod, *c.b_ptr, c.vals[vid].v, e.cls);
    if (!r.valid()) return false;
    c.vals[rid] = MVal::scalar(rtid, r);
    return true;
  }
  return false;
}

bool math_fp_order(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t aid = self.words[pos + 3u], bid = self.words[pos + 4u];
  if (rid >= self.id_bound || aid >= self.id_bound || bid >= self.id_bound ||
      !c.vals[aid].valid || !c.vals[bid].valid || !c.vals[aid].v.valid() || !c.vals[bid].v.valid()) return false;
  uint32_t f64_l = 0u;
  auto cmp_f = [&](FCmpPred pr, ValueId x, ValueId y) {
    return self.is_fp64_ty(c.vals[aid].spv_type, f64_l)
               ? fp64_apply_cmp(c.mod, *c.b_ptr, f64_l, pr, x, y) : c.b_ptr->fcmp(pr, x, y, true);
  };
  ValueId r;
  if (op == OpLessOrGreater) r = cmp_f(FCmpPred::ONe, c.vals[aid].v, c.vals[bid].v);
  else if (op == OpOrdered) r = c.b_ptr->binop(Op::And, cmp_f(FCmpPred::OEq, c.vals[aid].v, c.vals[aid].v), cmp_f(FCmpPred::OEq, c.vals[bid].v, c.vals[bid].v));
  else r = c.b_ptr->binop(Op::Or, cmp_f(FCmpPred::UNe, c.vals[aid].v, c.vals[aid].v), cmp_f(FCmpPred::UNe, c.vals[bid].v, c.vals[bid].v));
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool math_comp_construct(SpvLowerer &s, LowerCtx &c, uint32_t p, uint32_t, uint32_t l) { return s.lower_composite_construct(c, p, l); }
bool math_comp_extract(SpvLowerer &s, LowerCtx &c, uint32_t p, uint32_t, uint32_t l)   { return s.lower_composite_extract(c, p, l); }
bool math_comp_insert(SpvLowerer &s, LowerCtx &c, uint32_t p, uint32_t, uint32_t l)    { return s.lower_composite_insert(c, p, l); }
bool math_vec_shuffle(SpvLowerer &s, LowerCtx &c, uint32_t p, uint32_t, uint32_t l)    { return s.lower_vector_shuffle(c, p, l); }
bool math_glsl_ext(SpvLowerer &s, LowerCtx &c, uint32_t p, uint32_t, uint32_t l)       { return s.lower_glsl_ext_inst(c, p, l); }

using MathOpFn = bool (*)(SpvLowerer &, LowerCtx &, uint32_t, uint32_t, uint32_t);
struct MathOpEntry {
  uint16_t op;
  MathOpFn fn;
};

constexpr MathOpEntry kSpvMathOps[] = {
  { OpQuantizeToF16,       math_quantize_f16   },
  { OpCopyLogical,         math_copy_logical   },
  { OpFMod,                math_fmod           },
  { OpTranspose,           math_transpose      },
  { OpOuterProduct,        math_outer_product  },
  { OpIAddCarry,           math_ext_int        },
  { OpISubBorrow,          math_ext_int        },
  { OpUMulExtended,        math_ext_int        },
  { OpSMulExtended,        math_ext_int        },
  { OpSDot,                math_int_dot        },
  { OpUDot,                math_int_dot        },
  { OpSUDot,               math_int_dot        },
  { OpSDotAccSat,          math_int_dot        },
  { OpUDotAccSat,          math_int_dot        },
  { OpSUDotAccSat,         math_int_dot        },
  { OpBitFieldInsert,      math_bit_ops        },
  { OpBitFieldSExtract,    math_bit_ops        },
  { OpBitFieldUExtract,    math_bit_ops        },
  { OpBitReverse,          math_bit_ops        },
  { OpBitCount,            math_bit_ops        },
  { OpVectorTimesScalar,   math_vec_mat_mul    },
  { OpMatrixTimesScalar,   math_vec_mat_mul    },
  { OpMatrixTimesVector,   math_vec_mat_mul    },
  { OpVectorTimesMatrix,   math_vec_mat_mul    },
  { OpMatrixTimesMatrix,   math_vec_mat_mul    },
  { OpDot,                 math_dot            },
  { OpCompositeConstruct,  math_comp_construct },
  { OpCompositeExtract,    math_comp_extract   },
  { OpCompositeInsert,     math_comp_insert    },
  { OpVectorShuffle,       math_vec_shuffle    },
  { OpVectorExtractDynamic,math_vec_dyn        },
  { OpVectorInsertDynamic, math_vec_dyn        },
  { OpDPdx,                math_deriv          },
  { OpDPdy,                math_deriv          },
  { OpFwidth,              math_deriv          },
  { OpDPdxFine,            math_deriv          },
  { OpDPdyFine,            math_deriv          },
  { OpFwidthFine,          math_deriv          },
  { OpDPdxCoarse,          math_deriv          },
  { OpDPdyCoarse,          math_deriv          },
  { OpFwidthCoarse,        math_deriv          },
  { OpAny,                 math_any_all        },
  { OpAll,                 math_any_all        },
  { OpIsNan,               math_fp_pred        },
  { OpIsInf,               math_fp_pred        },
  { OpIsFinite,            math_fp_pred        },
  { OpIsNormal,            math_fp_pred        },
  { OpSignBitSet,          math_fp_pred        },
  { OpLessOrGreater,       math_fp_order       },
  { OpOrdered,             math_fp_order       },
  { OpUnordered,           math_fp_order       },
  { OpExtInst,             math_glsl_ext       },
};

using AluKindFn = bool (*)(SpvLowerer &, LowerCtx &, uint32_t, uint32_t, uint32_t, const SpvAluEntry &);
constexpr AluKindFn kAluKindFns[11] = {
  /* None         */ nullptr,
  /* CastDirect   */ alu_cast_op,
  /* CastIntWidth */ alu_cast_op,
  /* CastFltWidth */ alu_cast_op,
  /* Unary        */ alu_unary_op,
  /* IntBinop     */ alu_binop_op,
  /* ShiftBinop   */ alu_binop_op,
  /* FltBinop     */ alu_binop_op,
  /* LogicBinop   */ alu_binop_op,
  /* ICmp         */ alu_cmp_op,
  /* FCmp         */ alu_cmp_op,
};

}  // namespace

bool SpvLowerer::lower_alu_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  handled = false;
  if (const SpvAluEntry *ae = spv_lookup_alu(op)) {
    const size_t ki = static_cast<size_t>(ae->kind);
    if (ki < 11u && kAluKindFns[ki]) {
      handled = true;
      return kAluKindFns[ki](*this, c, pos, op, len, *ae);
    }
  }
  for (const MathOpEntry &e : kSpvMathOps) {
    if (e.op == op) { handled = true; return e.fn(*this, c, pos, op, len); }
  }
  return true;
}

}  // namespace forge_air
