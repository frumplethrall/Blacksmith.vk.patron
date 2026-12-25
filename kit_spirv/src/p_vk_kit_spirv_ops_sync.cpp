/*
 * Blacksmith/smelter/src/smelter_spv_ops_sync.cpp
 * Layer 1c: SPIR-V subgroup (OpGroupNonUniform*), memory barrier, and atomic lowering.
 * Strictly acyclic: depends only on smelter_spv_internal.hpp and smelter_ops.h.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv_fp64.hpp"

namespace forge_air {

namespace {

void split_i64(Module &mod, Builder &b, ValueId v, ValueId &lo, ValueId &hi) {
  lo = b.cast(Op::Trunc, v, mod.ty_i32());
  hi = b.cast(Op::Trunc, b.binop(Op::LShr, v, mod.c_i64(32)), mod.ty_i32());
}

ValueId join_i64(Module &mod, Builder &b, ValueId lo, ValueId hi) {
  ValueId lo64 = b.cast(Op::ZExt, lo, mod.ty_i64());
  ValueId hi64 = b.binop(Op::Shl, b.cast(Op::ZExt, hi, mod.ty_i64()), mod.c_i64(32));
  return b.binop(Op::Or, lo64, hi64);
}

const char *simd_type_suffix(const SType &et, int sign_override /* 0=auto, 1=signed, 2=unsigned */) {
  if (et.kind == STypeKind::Float) {
    return (et.bits == 16u) ? "f16" : (et.bits == 32u) ? "f32" : nullptr;
  }
  if (et.kind == STypeKind::Int) {
    bool sg = (sign_override == 1) ? true : (sign_override == 2) ? false : et.is_signed;
    if (et.bits == 8u)  return sg ? "s.i8"  : "u.i8";
    if (et.bits == 16u) return sg ? "s.i16" : "u.i16";
    if (et.bits == 32u) return sg ? "s.i32" : "u.i32";
  }
  return nullptr;
}

template <typename Fn>
ValueId apply_sg_lanes(Module &mod, Builder &b, const SType &rt, TypeId dst_ty, ValueId src, Fn &&fn) {
  if (rt.kind != STypeKind::Vec) return fn(src);
  ValueId r = mod.c_undef(dst_ty);
  for (uint32_t ci = 0u; ci < rt.count; ci++) {
    ValueId cv = fn(b.extract_elt(src, ci));
    if (!cv.valid()) return {};
    r = b.insert_elt(r, cv, ci);
  }
  return r;
}

ValueId emit_simd_scalar(Module &mod, Builder &b, const char *pfx, const char *suf,
                         ValueId sc, ValueId lane16, bool has_lane, bool is_bool, bool is_i64) {
  if (is_i64) {
    ValueId lo, hi;
    split_i64(mod, b, sc, lo, hi);
    ValueId olo = has_lane ? b.simd_lane_op(pfx, suf, lo, lane16) : b.simd_unary(pfx, suf, lo);
    ValueId ohi = has_lane ? b.simd_lane_op(pfx, suf, hi, lane16) : b.simd_unary(pfx, suf, hi);
    return join_i64(mod, b, olo, ohi);
  }
  ValueId arg = is_bool ? b.cast(Op::ZExt, sc, mod.ty_i32()) : sc;
  ValueId out = has_lane ? b.simd_lane_op(pfx, suf, arg, lane16) : b.simd_unary(pfx, suf, arg);
  return is_bool ? b.icmp(ICmpPred::Ne, out, mod.c_i32(0)) : out;
}

struct SubgroupOpEntry;
using SgIdFn      = ValueId (*)(Module &mod, const SType &et, TypeId ty);
using SgCombFn    = ValueId (*)(Module &mod, Builder &b, const SType &et, const SubgroupOpEntry &e, ValueId a, ValueId v);
using SgHandlerFn = bool (*)(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &e);

constexpr uint8_t kSgBroadcastFirst = 1u << 0;
constexpr uint8_t kSgLane           = 1u << 1;
constexpr uint8_t kSgAssoc          = 1u << 2;
constexpr uint8_t kSgQuadNoVs       = 1u << 3;
constexpr uint8_t kSgQuadSwapAdj    = 1u << 4;
constexpr uint8_t kSgAddMul         = 1u << 5;
constexpr uint8_t kSgBitwise        = 1u << 6;
constexpr uint8_t kSgForceTree      = 1u << 7;

struct SubgroupOpEntry {
  uint16_t    spv_op;
  SgHandlerFn fn;
  uint8_t     flags;
  int8_t      sign_ov;
  uint8_t     aux;
  Op          comb_op;
  ICmpPred    comb_pred;
  const char *air_pfx;
  const char *scan_inc_pfx;
  const char *scan_exc_pfx;
  SgIdFn      id_fn;
  SgCombFn    comb_fn;
};

ValueId sg_id_int0(Module &mod, const SType &, TypeId ty) { return mod.c_int(ty, 0); }
ValueId sg_id_int1(Module &mod, const SType &, TypeId ty) { return mod.c_int(ty, 1); }
ValueId sg_id_intm1(Module &mod, const SType &, TypeId ty) { return mod.c_int(ty, -1); }
ValueId sg_id_smin_id(Module &mod, const SType &et, TypeId ty) {
  int64_t mx = (et.bits == 8u) ? 0x7Fll : (et.bits == 16u) ? 0x7FFFll
             : (et.bits == 32u) ? 0x7FFFFFFFll : 0x7FFFFFFFFFFFFFFFll;
  return mod.c_int(ty, mx);
}
ValueId sg_id_smax_id(Module &mod, const SType &et, TypeId ty) {
  int64_t mn = (et.bits == 8u) ? -128ll : (et.bits == 16u) ? -32768ll
             : (et.bits == 32u) ? (-2147483647ll - 1ll) : (-9223372036854775807ll - 1ll);
  return mod.c_int(ty, mn);
}
ValueId sg_id_f0(Module &mod, const SType &et, TypeId) {
  if (et.bits == 64u) return mod.c_i64(0ll);
  return (et.bits == 16u) ? mod.c_half_bits(0x0000u) : mod.c_float(0.0f);
}
ValueId sg_id_f1(Module &mod, const SType &et, TypeId) {
  if (et.bits == 64u) return mod.c_i64(0x3FF0000000000000ll);
  return (et.bits == 16u) ? mod.c_half_bits(0x3C00u) : mod.c_float(1.0f);
}
ValueId sg_id_fpos_inf(Module &mod, const SType &et, TypeId) {
  if (et.bits == 64u) return mod.c_i64(0x7FF0000000000000ll);
  return (et.bits == 16u) ? mod.c_half_bits(0x7C00u) : mod.c_float(std::bit_cast<float>(0x7F800000u));
}
ValueId sg_id_fneg_inf(Module &mod, const SType &et, TypeId) {
  if (et.bits == 64u) return mod.c_i64((int64_t)0xFFF0000000000000ull);
  return (et.bits == 16u) ? mod.c_half_bits(0xFC00u) : mod.c_float(std::bit_cast<float>(0xFF800000u));
}

ValueId sg_comb_binop(Module &mod, Builder &b, const SType &et, const SubgroupOpEntry &e, ValueId a, ValueId v) {
  if (et.kind == STypeKind::Float && et.bits == 64u) {
    return (e.comb_op == Op::FMul) ? fp64_mul(mod, b, a, v) : fp64_add(mod, b, a, v);
  }
  return b.binop(e.comb_op, a, v);
}
ValueId sg_comb_icmp(Module &, Builder &b, const SType &, const SubgroupOpEntry &e, ValueId a, ValueId v) {
  return b.select(b.icmp(e.comb_pred, a, v), a, v);
}
ValueId sg_comb_fmin(Module &mod, Builder &b, const SType &et, const SubgroupOpEntry &, ValueId a, ValueId v) {
  if (et.bits == 64u) return b.select(fp64_cmp(mod, b, FCmpPred::OLt, a, v), a, v);
  return b.air_binary(et.bits == 16u ? "air.fmin.f16" : "air.fmin.f32", a, v, false);
}
ValueId sg_comb_fmax(Module &mod, Builder &b, const SType &et, const SubgroupOpEntry &, ValueId a, ValueId v) {
  if (et.bits == 64u) return b.select(fp64_cmp(mod, b, FCmpPred::OGt, a, v), a, v);
  return b.air_binary(et.bits == 16u ? "air.fmax.f16" : "air.fmax.f32", a, v, false);
}

uint32_t sg_cluster_steps(uint32_t csz) {
  uint32_t s = 0u;
  while ((1u << s) < csz && s < 5u) s++;
  return s;
}

ValueId sg_cluster_mask(Module &mod, Builder &b, ValueId lane, uint32_t csz) {
  if (csz >= 32u) return mod.c_i32(-1);
  ValueId cbase = b.binop(Op::And, lane, mod.c_i32((int32_t)~(csz - 1u)));
  return b.binop(Op::Shl, mod.c_i32((int32_t)((1u << csz) - 1u)), cbase);
}

/* Exact active-mask tree Reduce / InclusiveScan / ExclusiveScan / ClusteredReduce for any associative op/width. */
ValueId emit_simd_assoc_tree(Module &mod, Builder &b, const SubgroupOpEntry &e, uint32_t gop,
                             const SType &et, ValueId sc, ValueId lane, uint32_t csz) {
  if (gop == 3u && csz == 1u) return sc;
  TypeId ty = mod.value_type(sc);
  bool is_64b = (et.bits == 64u);
  const char *shuf_suf = is_64b ? "u.i32" : simd_type_suffix(et, 0);
  if (!shuf_suf) return ValueId{};
  ValueId active = b.cast(Op::Trunc, b.simd_ballot(mod.c_i1(true)), mod.ty_i32());
  uint32_t steps = 5u;
  if (gop == 3u && csz < 32u) {
    steps = sg_cluster_steps(csz);
    active = b.binop(Op::And, active, sg_cluster_mask(mod, b, lane, csz));
  }
  auto shuf = [&](ValueId val, ValueId target_lane) {
    return emit_simd_scalar(mod, b, "air.simd_shuffle.", shuf_suf, val, b.coerce_to_i16(target_lane), true, false, is_64b);
  };
  ValueId acc = sc;
  for (uint32_t s = 0u; s < steps; s++) {
    uint32_t stride = 1u << s;
    uint32_t half_bits = (1u << stride) - 1u;
    ValueId base = b.binop(Op::And, lane, mod.c_i32((int32_t)~(2u * stride - 1u)));
    ValueId left_act = b.binop(Op::And, active, b.binop(Op::Shl, mod.c_i32((int32_t)half_bits), base));
    ValueId has_left = b.icmp(ICmpPred::Ne, left_act, mod.c_i32(0));
    ValueId in_right = b.icmp(ICmpPred::Ne, b.binop(Op::And, lane, mod.c_i32((int32_t)stride)), mod.c_i32(0));
    ValueId leader = b.select(has_left, b.binop(Op::Sub, mod.c_i32(31), b.bit_clz_i32(left_act)), lane);
    ValueId peer = shuf(acc, leader);
    ValueId comb = e.comb_fn(mod, b, et, e, peer, acc);
    acc = b.select(b.binop(Op::And, in_right, has_left), comb, acc);
  }
  if (gop == 1u) return acc;
  if (gop == 0u || gop == 3u) {
    ValueId last = b.binop(Op::Sub, mod.c_i32(31), b.bit_clz_i32(active));
    return shuf(acc, last);
  }
  ValueId prev_mask = b.binop(Op::Sub, b.binop(Op::Shl, mod.c_i32(1), lane), mod.c_i32(1));
  ValueId prev_act = b.binop(Op::And, active, prev_mask);
  ValueId has_prev = b.icmp(ICmpPred::Ne, prev_act, mod.c_i32(0));
  ValueId prev_lane = b.select(has_prev, b.binop(Op::Sub, mod.c_i32(31), b.bit_clz_i32(prev_act)), lane);
  return b.select(has_prev, shuf(acc, prev_lane), e.id_fn(mod, et, ty));
}

bool sg_elect(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  if (rid >= self.id_bound) return false;
  c.vals[rid] = MVal::scalar(rtid, c.b_ptr->simd_is_first());
  return true;
}

bool sg_all_any(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &e) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], pid = self.words[pos + 4u];
  if (rid >= self.id_bound || pid >= self.id_bound || !c.vals[pid].valid || !c.vals[pid].v.valid()) return false;
  Builder &b = *c.b_ptr;
  ValueId r = (e.aux == 0u) ? b.simd_all(c.vals[pid].v) : b.simd_any(c.vals[pid].v);
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool sg_all_equal(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], vid = self.words[pos + 4u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &vt = self.types[c.vals[vid].spv_type];
  const SType &et = (vt.kind == STypeKind::Vec) ? self.types[vt.elem] : vt;
  uint32_t ncomp = (vt.kind == STypeKind::Vec) ? vt.count : 1u;
  if (ncomp < 1u || ncomp > 4u) return false;
  bool is_bool = (et.kind == STypeKind::Bool);
  bool is_64b = (et.bits == 64u);
  const char *suf = (is_bool || is_64b) ? "u.i32" : simd_type_suffix(et, 2);
  if (!suf) return false;
  ValueId eq_all = mod.c_i1(true);
  for (uint32_t ci = 0u; ci < ncomp; ci++) {
    ValueId sc = (vt.kind == STypeKind::Vec) ? b.extract_elt(c.vals[vid].v, ci) : c.vals[vid].v;
    ValueId f0 = emit_simd_scalar(mod, b, "air.simd_broadcast_first.", suf, sc, ValueId{}, false, is_bool, is_64b);
    ValueId eq = (et.kind == STypeKind::Float && et.bits == 64u) ? fp64_cmp(mod, b, FCmpPred::OEq, sc, f0)
               : (et.kind == STypeKind::Float)                  ? b.fcmp(FCmpPred::OEq, sc, f0)
                                                                : b.icmp(ICmpPred::Eq, sc, f0);
    eq_all = (ci == 0u) ? eq : b.binop(Op::And, eq_all, eq);
  }
  c.vals[rid] = MVal::scalar(rtid, b.simd_all(eq_all));
  return true;
}

bool sg_ballot(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], pid = self.words[pos + 4u];
  if (rid >= self.id_bound || pid >= self.id_bound || !c.vals[pid].valid || !c.vals[pid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId lo, hi;
  split_i64(mod, b, b.simd_ballot(c.vals[pid].v), lo, hi);
  ValueId v4 = b.insert_elt(mod.c_undef(mod.ty_i4()), lo, 0u);
  v4 = b.insert_elt(v4, hi, 1u);
  v4 = b.insert_elt(v4, mod.c_i32(0), 2u);
  v4 = b.insert_elt(v4, mod.c_i32(0), 3u);
  c.vals[rid] = MVal::scalar(rtid, v4);
  return true;
}

bool sg_inv_ballot(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len < 5u) return false;
  ValueId lane = get_subgroup_lane_id(c);
  if (!lane.valid()) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], vid = self.words[pos + 4u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId v0 = b.extract_elt(c.vals[vid].v, 0u);
  ValueId sh = b.binop(Op::LShr, v0, lane);
  c.vals[rid] = MVal::scalar(rtid, b.icmp(ICmpPred::Ne, b.binop(Op::And, sh, mod.c_i32(1)), mod.c_i32(0)));
  return true;
}

bool sg_ballot_extract(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len < 6u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t vid = self.words[pos + 4u], iid = self.words[pos + 5u];
  if (rid >= self.id_bound || vid >= self.id_bound || iid >= self.id_bound ||
      !c.vals[vid].valid || !c.vals[iid].valid || !c.vals[vid].v.valid() || !c.vals[iid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId v0 = b.extract_elt(c.vals[vid].v, 0u);
  ValueId bi = b.coerce_to_i32(c.vals[iid].v);
  ValueId in_lo = b.icmp(ICmpPred::ULt, bi, mod.c_i32(32));
  ValueId safe_bi = b.select(in_lo, bi, mod.c_i32(0));
  ValueId bit_on = b.icmp(ICmpPred::Ne, b.binop(Op::And, b.binop(Op::LShr, v0, safe_bi), mod.c_i32(1)), mod.c_i32(0));
  c.vals[rid] = MVal::scalar(rtid, b.select(in_lo, bit_on, mod.c_i1(false)));
  return true;
}

bool sg_ballot_bitcount(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len < 6u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t gop = self.words[pos + 4u], vid = self.words[pos + 5u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId v0 = b.extract_elt(c.vals[vid].v, 0u);
  ValueId masked;
  if (gop == 0u /* Reduce */) {
    masked = v0;
  } else if (gop == 1u || gop == 2u) {
    ValueId lane = get_subgroup_lane_id(c);
    if (!lane.valid()) return false;
    ValueId pm = emit_subgroup_prefix_mask(mod, b, lane, gop == 1u);
    masked = b.binop(Op::And, v0, pm);
  } else {
    return false;
  }
  c.vals[rid] = MVal::scalar(rtid, b.bit_popcount_i32(masked));
  return true;
}

bool sg_ballot_find_bit(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &e) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], vid = self.words[pos + 4u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  Builder &b = *c.b_ptr;
  ValueId v0 = b.extract_elt(c.vals[vid].v, 0u);
  ValueId r = (e.aux == 0u) ? b.bit_ctz_i32(v0) : b.binop(Op::Sub, c.mod.c_i32(31), b.bit_clz_i32(v0));
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool read_cluster_size(const SpvLowerer &self, uint32_t pos, uint32_t idx, uint32_t &out_csz) {
  uint32_t cid = self.words[pos + idx];
  if (cid >= self.id_bound || !self.consts[cid].valid) return false;
  uint32_t v = self.consts[cid].raw_u32;
  if (v == 0u || (v & (v - 1u)) != 0u) return false;
  out_csz = (v >= 32u) ? 32u : v;
  return true;
}

bool sg_simd_or_tree(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &e) {
  const bool is_bc_first = (e.flags & kSgBroadcastFirst) != 0u;
  const bool is_lane     = (e.flags & kSgLane) != 0u;
  const bool is_assoc    = (e.flags & kSgAssoc) != 0u;
  if (is_bc_first && len < 5u) return false;
  if (is_lane && len < 6u) return false;
  if (is_assoc && len != 6u && len != 7u) return false;

  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t vid = (is_bc_first || is_lane) ? self.words[pos + 4u] : self.words[pos + 5u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;

  const bool vs_quad_emu = ((e.flags & kSgQuadNoVs) != 0u && c.opts.stage == BS_SMELTER_STAGE_VS);
  ValueId lane16{};
  if (is_lane) {
    uint32_t lid = self.words[pos + 5u];
    if (lid >= self.id_bound || !c.vals[lid].valid || !c.vals[lid].v.valid()) return false;
    ValueId lv = b.coerce_to_i32(c.vals[lid].v);
    if ((e.flags & kSgQuadSwapAdj) != 0u) lv = b.binop(Op::Add, lv, mod.c_i32(1));
    else if (vs_quad_emu || (e.aux >= 1u && e.aux <= 3u)) {
      ValueId ln = get_subgroup_lane_id(c);
      if (!ln.valid()) return false;
      lv = vs_quad_emu ? b.binop(Op::Or, b.binop(Op::And, ln, mod.c_i32(-4)), b.binop(Op::And, lv, mod.c_i32(3)))
                       : b.binop((e.aux == 1u) ? Op::Xor : (e.aux == 2u) ? Op::Sub : Op::Add, ln, lv);
    }
    lane16 = b.coerce_to_i16(lv);
  }

  const SType &rt = self.types[rtid];
  const SType &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
  if (rt.kind == STypeKind::Vec && (rt.count < 2u || rt.count > 4u)) return false;
  TypeId dst_ty = self.to_mir_type(mod, rtid);
  if (!dst_ty.valid()) return false;

  uint32_t gop = is_assoc ? self.words[pos + 4u] : 0u;
  uint32_t csz = 32u;
  if (is_assoc) {
    if (gop == 3u) {
      if (len != 7u || !read_cluster_size(self, pos, 6u, csz)) return false;
      if (csz == 1u) { c.vals[rid] = c.vals[vid]; return true; }
      if (csz >= 32u) gop = 0u;
    } else if (gop > 2u || len != 6u) {
      return false;
    }
  }
  bool is_bool    = (et.kind == STypeKind::Bool);
  bool is_64b     = (et.bits == 64u);
  bool is_bitwise = (e.flags & kSgBitwise) != 0u;
  bool is_add_mul = (e.flags & kSgAddMul) != 0u;
  bool use_tree   = is_assoc && (((e.flags & kSgForceTree) != 0u) || gop == 3u ||
                                 (gop != 0u && !is_add_mul) ||
                                 (is_64b && !(is_bitwise && gop == 0u)));

  const char *pfx = nullptr;
  const char *suf = nullptr;
  ValueId sg_lane{};
  if (!use_tree) {
    pfx = vs_quad_emu ? (((e.flags & kSgQuadSwapAdj) != 0u) ? "air.simd_shuffle_xor." : "air.simd_shuffle.")
        : (gop == 1u && e.scan_inc_pfx) ? e.scan_inc_pfx
        : (gop == 2u && e.scan_exc_pfx) ? e.scan_exc_pfx
                                        : e.air_pfx;
    suf = (is_bool || is_64b) ? "u.i32" : simd_type_suffix(et, e.sign_ov);
    if (!pfx || !suf || (is_assoc && is_bool)) return false;
  } else {
    sg_lane = get_subgroup_lane_id(c);
    if (!sg_lane.valid() || is_bool) return false;
  }

  ValueId r = apply_sg_lanes(mod, b, rt, dst_ty, c.vals[vid].v, [&](ValueId sc) -> ValueId {
    if (use_tree) return emit_simd_assoc_tree(mod, b, e, gop, et, sc, sg_lane, csz);
    return emit_simd_scalar(mod, b, pfx, suf, sc, lane16, is_lane, is_bool, is_64b);
  });
  if (!r.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool sg_logical_assoc(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &e) {
  if (len != 6u && len != 7u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t gop = self.words[pos + 4u], vid = self.words[pos + 5u];
  if (rid >= self.id_bound || vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  uint32_t csz = 32u;
  if (gop == 3u) {
    if (len != 7u || !read_cluster_size(self, pos, 6u, csz)) return false;
    if (csz == 1u) { c.vals[rid] = c.vals[vid]; return true; }
    if (csz >= 32u) gop = 0u;
  } else if (gop > 2u || len != 6u) {
    return false;
  }
  const SType &rt = self.types[rtid];
  const SType &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
  if (et.kind != STypeKind::Bool) return false;
  TypeId dst_ty = self.to_mir_type(c.mod, rtid);
  if (!dst_ty.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId mask{};
  if (gop != 0u) {
    ValueId lane = get_subgroup_lane_id(c);
    if (!lane.valid()) return false;
    mask = (gop == 3u) ? sg_cluster_mask(mod, b, lane, csz)
                       : emit_subgroup_prefix_mask(mod, b, lane, gop == 1u);
  }
  ValueId r = apply_sg_lanes(mod, b, rt, dst_ty, c.vals[vid].v, [&](ValueId sc) -> ValueId {
    if (gop == 0u) {
      if (e.aux == 0u) return b.simd_all(sc);
      if (e.aux == 1u) return b.simd_any(sc);
      return emit_simd_scalar(mod, b, "air.simd_xor.", "u.i32", sc, ValueId{}, false, true, false);
    }
    ValueId b_in = (e.aux == 0u) ? b.binop(Op::Xor, sc, mod.c_i1(true)) : sc;
    ValueId m = b.binop(Op::And, b.cast(Op::Trunc, b.simd_ballot(b_in), mod.ty_i32()), mask);
    if (e.aux == 0u) return b.icmp(ICmpPred::Eq, m, mod.c_i32(0));
    if (e.aux == 1u) return b.icmp(ICmpPred::Ne, m, mod.c_i32(0));
    return b.icmp(ICmpPred::Ne, b.binop(Op::And, b.bit_popcount_i32(m), mod.c_i32(1)), mod.c_i32(0));
  });
  if (!r.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool sg_rotate_khr(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, const SubgroupOpEntry &) {
  if (len != 6u && len != 7u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t vid = self.words[pos + 4u], did = self.words[pos + 5u];
  if (rid >= self.id_bound || vid >= self.id_bound || did >= self.id_bound ||
      !c.vals[vid].valid || !c.vals[vid].v.valid() || !c.vals[did].valid || !c.vals[did].v.valid()) return false;
  uint32_t csz = 32u;
  if (len == 7u && !read_cluster_size(self, pos, 6u, csz)) return false;
  if (csz == 1u) { c.vals[rid] = c.vals[vid]; return true; }
  ValueId lane = get_subgroup_lane_id(c);
  if (!lane.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t mask = csz - 1u;
  ValueId delta = b.coerce_to_i32(c.vals[did].v);
  ValueId rot = b.binop(Op::And, b.binop(Op::Add, lane, delta), mod.c_i32((int32_t)mask));
  ValueId tgt = (csz < 32u) ? b.binop(Op::Or, b.binop(Op::And, lane, mod.c_i32((int32_t)~mask)), rot) : rot;
  ValueId tgt16 = b.coerce_to_i16(tgt);
  const SType &rt = self.types[rtid];
  const SType &et = (rt.kind == STypeKind::Vec) ? self.types[rt.elem] : rt;
  TypeId dst_ty = self.to_mir_type(mod, rtid);
  if (!dst_ty.valid()) return false;
  bool is_bool = (et.kind == STypeKind::Bool);
  bool is_64b  = (et.bits == 64u);
  const char *suf = (is_bool || is_64b) ? "u.i32" : simd_type_suffix(et, 0);
  if (!suf) return false;
  ValueId r = apply_sg_lanes(mod, b, rt, dst_ty, c.vals[vid].v, [&](ValueId sc) -> ValueId {
    return emit_simd_scalar(mod, b, "air.simd_shuffle.", suf, sc, tgt16, true, is_bool, is_64b);
  });
  if (!r.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

constexpr uint32_t kSubgroupBase = OpGroupNonUniformElect;
constexpr size_t   kSubgroupCount = (OpGroupNonUniformQuadSwap - OpGroupNonUniformElect) + 1u;

constexpr SubgroupOpEntry kSubgroupOpTable[kSubgroupCount] = {
  /* 333 */ { OpGroupNonUniformElect,           sg_elect,           0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 334 */ { OpGroupNonUniformAll,             sg_all_any,         0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 335 */ { OpGroupNonUniformAny,             sg_all_any,         0u,                0, 1u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 336 */ { OpGroupNonUniformAllEqual,        sg_all_equal,       0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 337 */ { OpGroupNonUniformBroadcast,       sg_simd_or_tree,    kSgLane,           0, 0u, Op::Add,  ICmpPred::Eq,  "air.simd_broadcast.",      nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 338 */ { OpGroupNonUniformBroadcastFirst,  sg_simd_or_tree,    kSgBroadcastFirst, 0, 0u, Op::Add,  ICmpPred::Eq,  "air.simd_broadcast_first.",nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 339 */ { OpGroupNonUniformBallot,          sg_ballot,          0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 340 */ { OpGroupNonUniformInverseBallot,   sg_inv_ballot,      0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 341 */ { OpGroupNonUniformBallotBitExtract,sg_ballot_extract,  0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 342 */ { OpGroupNonUniformBallotBitCount,  sg_ballot_bitcount, 0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 343 */ { OpGroupNonUniformBallotFindLSB,   sg_ballot_find_bit, 0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 344 */ { OpGroupNonUniformBallotFindMSB,   sg_ballot_find_bit, 0u,                0, 1u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 345 */ { OpGroupNonUniformShuffle,         sg_simd_or_tree,    kSgLane,           0, 0u, Op::Add,  ICmpPred::Eq,  "air.simd_shuffle.",        nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 346 */ { OpGroupNonUniformShuffleXor,      sg_simd_or_tree,    kSgLane,           0, 1u, Op::Add,  ICmpPred::Eq,  "air.simd_shuffle.",        nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 347 */ { OpGroupNonUniformShuffleUp,       sg_simd_or_tree,    kSgLane,           0, 2u, Op::Add,  ICmpPred::Eq,  "air.simd_shuffle.",        nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 348 */ { OpGroupNonUniformShuffleDown,     sg_simd_or_tree,    kSgLane,           0, 3u, Op::Add,  ICmpPred::Eq,  "air.simd_shuffle.",        nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 349 */ { OpGroupNonUniformIAdd,            sg_simd_or_tree,    kSgAssoc|kSgAddMul,0, 0u, Op::Add,  ICmpPred::Eq,  "air.simd_sum.",            "air.simd_prefix_inclusive_sum.",    "air.simd_prefix_exclusive_sum.",    sg_id_int0,    sg_comb_binop },
  /* 350 */ { OpGroupNonUniformFAdd,            sg_simd_or_tree,    kSgAssoc|kSgForceTree,0,0u,Op::FAdd,ICmpPred::Eq,  "air.simd_sum.",            "air.simd_prefix_inclusive_sum.",    "air.simd_prefix_exclusive_sum.",    sg_id_f0,      sg_comb_binop },
  /* 351 */ { OpGroupNonUniformIMul,            sg_simd_or_tree,    kSgAssoc|kSgAddMul,0, 0u, Op::Mul,  ICmpPred::Eq,  "air.simd_product.",        "air.simd_prefix_inclusive_product.","air.simd_prefix_exclusive_product.",sg_id_int1,    sg_comb_binop },
  /* 352 */ { OpGroupNonUniformFMul,            sg_simd_or_tree,    kSgAssoc|kSgForceTree,0,0u,Op::FMul,ICmpPred::Eq,  "air.simd_product.",        "air.simd_prefix_inclusive_product.","air.simd_prefix_exclusive_product.",sg_id_f1,      sg_comb_binop },
  /* 353 */ { OpGroupNonUniformSMin,            sg_simd_or_tree,    kSgAssoc,          1, 0u, Op::Add,  ICmpPred::SLt, "air.simd_min.",            nullptr,                             nullptr,                             sg_id_smin_id, sg_comb_icmp  },
  /* 354 */ { OpGroupNonUniformUMin,            sg_simd_or_tree,    kSgAssoc,          2, 0u, Op::Add,  ICmpPred::ULt, "air.simd_min.",            nullptr,                             nullptr,                             sg_id_intm1,   sg_comb_icmp  },
  /* 355 */ { OpGroupNonUniformFMin,            sg_simd_or_tree,    kSgAssoc|kSgForceTree,0,0u,Op::Add, ICmpPred::Eq,  "air.simd_min.",            nullptr,                             nullptr,                             sg_id_fpos_inf,sg_comb_fmin  },
  /* 356 */ { OpGroupNonUniformSMax,            sg_simd_or_tree,    kSgAssoc,          1, 0u, Op::Add,  ICmpPred::SGt, "air.simd_max.",            nullptr,                             nullptr,                             sg_id_smax_id, sg_comb_icmp  },
  /* 357 */ { OpGroupNonUniformUMax,            sg_simd_or_tree,    kSgAssoc,          2, 0u, Op::Add,  ICmpPred::UGt, "air.simd_max.",            nullptr,                             nullptr,                             sg_id_int0,    sg_comb_icmp  },
  /* 358 */ { OpGroupNonUniformFMax,            sg_simd_or_tree,    kSgAssoc|kSgForceTree,0,0u,Op::Add, ICmpPred::Eq,  "air.simd_max.",            nullptr,                             nullptr,                             sg_id_fneg_inf,sg_comb_fmax  },
  /* 359 */ { OpGroupNonUniformBitwiseAnd,      sg_simd_or_tree,    kSgAssoc|kSgBitwise,0,0u, Op::And,  ICmpPred::Eq,  "air.simd_and.",            nullptr,                             nullptr,                             sg_id_intm1,   sg_comb_binop },
  /* 360 */ { OpGroupNonUniformBitwiseOr,       sg_simd_or_tree,    kSgAssoc|kSgBitwise,0,0u, Op::Or,   ICmpPred::Eq,  "air.simd_or.",             nullptr,                             nullptr,                             sg_id_int0,    sg_comb_binop },
  /* 361 */ { OpGroupNonUniformBitwiseXor,      sg_simd_or_tree,    kSgAssoc|kSgBitwise,0,0u, Op::Xor,  ICmpPred::Eq,  "air.simd_xor.",            nullptr,                             nullptr,                             sg_id_int0,    sg_comb_binop },
  /* 362 */ { OpGroupNonUniformLogicalAnd,      sg_logical_assoc,   0u,                0, 0u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 363 */ { OpGroupNonUniformLogicalOr,       sg_logical_assoc,   0u,                0, 1u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 364 */ { OpGroupNonUniformLogicalXor,      sg_logical_assoc,   0u,                0, 2u, Op::Add,  ICmpPred::Eq,  nullptr,                    nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 365 */ { OpGroupNonUniformQuadBroadcast,   sg_simd_or_tree,    kSgLane|kSgQuadNoVs,0,0u, Op::Add,  ICmpPred::Eq,  "air.quad_broadcast.",      nullptr,                             nullptr,                             nullptr,       nullptr       },
  /* 366 */ { OpGroupNonUniformQuadSwap,        sg_simd_or_tree,    kSgLane|kSgQuadNoVs|kSgQuadSwapAdj,0,0u,Op::Add,ICmpPred::Eq,"air.quad_shuffle_xor.",nullptr,                      nullptr,                             nullptr,       nullptr       },
};

constexpr SubgroupOpEntry kSubgroupRotateEntry = {
  OpGroupNonUniformRotateKHR, sg_rotate_khr, 0u, 0, 0u, Op::Add, ICmpPred::Eq,
  "air.simd_shuffle.", nullptr, nullptr, nullptr, nullptr
};

const SubgroupOpEntry *lookup_subgroup_op(uint32_t op) {
  if (op == OpGroupNonUniformRotateKHR) return &kSubgroupRotateEntry;
  if (op >= kSubgroupBase && (op - kSubgroupBase) < kSubgroupCount) {
    return &kSubgroupOpTable[op - kSubgroupBase];
  }
  return nullptr;
}

consteval bool verify_subgroup_table() {
  if (!spv_op_is_subgroup(OpGroupNonUniformRotateKHR)) return false;
  for (size_t i = 0; i < kSubgroupCount; ++i) {
    const SubgroupOpEntry &e = kSubgroupOpTable[i];
    if (e.spv_op != kSubgroupBase + i || !spv_op_is_subgroup(e.spv_op) || !e.fn) return false;
    if ((e.flags & kSgAssoc) != 0u && (!e.air_pfx || !e.id_fn || !e.comb_fn)) return false;
  }
  return true;
}
static_assert(verify_subgroup_table(), "kSubgroupOpTable order/completeness drift");

enum class AtomicOpKind : uint8_t {
  Unsupported = 0,
  Load,
  Store,
  CmpXchg,
  ConstDelta,
  Rmw,
};

struct AtomicOpEntry {
  uint16_t     spv_op;
  AtomicOpKind kind;
  const char  *rmw_suf;
  int32_t      const_delta;
};

constexpr uint32_t kAtomicBase = OpAtomicLoad;
constexpr size_t   kAtomicCount = (OpAtomicXor - OpAtomicLoad) + 1u;

constexpr AtomicOpEntry kAtomicOpTable[kAtomicCount] = {
  /* 227 */ { OpAtomicLoad,            AtomicOpKind::Load,        nullptr,     0 },
  /* 228 */ { OpAtomicStore,           AtomicOpKind::Store,       nullptr,     0 },
  /* 229 */ { OpAtomicExchange,        AtomicOpKind::Rmw,         "xchg.i32",  0 },
  /* 230 */ { OpAtomicCompareExchange, AtomicOpKind::CmpXchg,     nullptr,     0 },
  /* 231 */ { 231u,                    AtomicOpKind::Unsupported, nullptr,     0 },
  /* 232 */ { OpAtomicIIncrement,      AtomicOpKind::ConstDelta,  "add.u.i32", 1 },
  /* 233 */ { OpAtomicIDecrement,      AtomicOpKind::ConstDelta,  "sub.u.i32", 1 },
  /* 234 */ { OpAtomicIAdd,            AtomicOpKind::Rmw,         "add.u.i32", 0 },
  /* 235 */ { OpAtomicISub,            AtomicOpKind::Rmw,         "sub.u.i32", 0 },
  /* 236 */ { OpAtomicSMin,            AtomicOpKind::Rmw,         "min.s.i32", 0 },
  /* 237 */ { OpAtomicUMin,            AtomicOpKind::Rmw,         "min.u.i32", 0 },
  /* 238 */ { OpAtomicSMax,            AtomicOpKind::Rmw,         "max.s.i32", 0 },
  /* 239 */ { OpAtomicUMax,            AtomicOpKind::Rmw,         "max.u.i32", 0 },
  /* 240 */ { OpAtomicAnd,             AtomicOpKind::Rmw,         "and.u.i32", 0 },
  /* 241 */ { OpAtomicOr,              AtomicOpKind::Rmw,         "or.u.i32",  0 },
  /* 242 */ { OpAtomicXor,             AtomicOpKind::Rmw,         "xor.u.i32", 0 },
};

consteval bool verify_atomic_table() {
  for (size_t i = 0; i < kAtomicCount; ++i) {
    const AtomicOpEntry &e = kAtomicOpTable[i];
    if (e.spv_op != kAtomicBase + i) return false;
    if ((e.kind == AtomicOpKind::Rmw || e.kind == AtomicOpKind::ConstDelta) && !e.rmw_suf) return false;
  }
  return true;
}
static_assert(verify_atomic_table(), "kAtomicOpTable order/completeness drift");

bool lower_memory_barrier(const SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 3u) return false;
  uint32_t mscope = spv_const_u32(self, self.words[pos + 1u], 1u);
  uint32_t sem = spv_const_u32(self, self.words[pos + 2u], 0x40u);
  uint32_t mflags = spv_mem_sem_to_air_flags(sem, c.opts.stage);
  if (!c.task_wg_spills.empty() && (mflags & 2u) != 0u) mflags |= 1u;
  if (mflags == 0u) return true;
  c.b_ptr->atomic_fence(mflags, 5u /*seq_cst*/, spv_mem_scope_to_air(mscope, c.opts.stage));
  return true;
}

bool resolve_atomic_ptr(const SpvLowerer &self, LowerCtx &c, uint32_t pid,
                        TypeId elem_ty, ValueId &out_ptr, uint32_t &out_as,
                        ValueId &out_off, ValueId &out_buf_sz) {
  if (pid >= self.id_bound || !c.vals[pid].valid || !c.vals[pid].is_ptr) return false;
  const MVal &ptr = c.vals[pid];
  ValueId base;
  uint32_t as = ptr.addrspace;
  if (ptr.base_ptr_val.valid()) {
    base = self.resolve_deref_base(c, ptr, ptr.base_ptr_val);
    as = (ptr.addrspace == 3u || ptr.addrspace == 6u) ? ptr.addrspace : 1u;
  } else if (ptr.base_var < self.id_bound && c.var_handle.count(ptr.base_var) &&
             (self.is_var_ssbo(ptr.base_var) || self.vars[ptr.base_var].sc == kScWorkgroup ||
              (self.vars[ptr.base_var].sc == kScTaskPayloadWorkgroupEXT && c.task_payload_tg_bytes > 0u))) {
    base = c.var_handle[ptr.base_var];
    as = (self.vars[ptr.base_var].sc == kScWorkgroup ||
          self.vars[ptr.base_var].sc == kScTaskPayloadWorkgroupEXT) ? 3u : 1u;
  } else {
    return false;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  out_off = ptr.dyn_byte_off.valid() ? ptr.dyn_byte_off : mod.c_i32(0);
  out_buf_sz = (as == 1u) ? ptr.buf_size_val : ValueId{};
  ValueId bp = ptr.dyn_byte_off.valid() ? b.gep(mod.ty_i8(), base, {ptr.dyn_byte_off}) : base;
  out_ptr = b.cast(Op::BitCast, bp, mod.ty_ptr(elem_ty, as));
  out_as = as;
  return out_ptr.valid();
}

template <typename Fn>
ValueId emit_guarded_atomic_val(LowerCtx &c, TypeId res_ty, ValueId off, ValueId buf_sz, Fn &&fn,
                                uint32_t elem_bytes = 4u) {
  if (!buf_sz.valid()) return fn();
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const uint32_t al = (elem_bytes >= 8u) ? 8u : (elem_bytes >= 4u) ? 4u : 2u;
  ValueId in_b = emit_buf_in_bounds(mod, b, off, elem_bytes, buf_sz);
  ValueId slot = b.alloca_entry(res_ty, al);
  b.store(slot, mod.c_zero(res_ty), al);
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(in_b, ok_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  b.store(slot, fn(), al);
  BlockId end_bb = b.current_block();
  b.br(mg_bb);
  c.add_edge(end_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
  return b.load(slot, al);
}

template <typename Fn>
void emit_guarded_atomic_void(LowerCtx &c, ValueId off, ValueId buf_sz, Fn &&fn, uint32_t elem_bytes = 4u) {
  if (!buf_sz.valid()) { fn(); return; }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId in_b = emit_buf_in_bounds(mod, b, off, elem_bytes, buf_sz);
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(in_b, ok_bb, mg_bb);
  c.add_edge(from_bb, ok_bb); c.add_edge(from_bb, mg_bb);
  b.set_block(ok_bb); c.cur_bb = ok_bb;
  fn();
  BlockId end_bb = b.current_block();
  b.br(mg_bb); c.add_edge(end_bb, mg_bb);
  b.set_block(mg_bb); c.cur_bb = mg_bb;
}

ValueId emit_ordered_fminmax(Module &mod, Builder &b, ValueId a, ValueId bv, bool is_max, bool is_f16) {
  const char *intr = is_f16 ? (is_max ? "air.fmax.f16" : "air.fmin.f16")
                            : (is_max ? "air.fmax.f32" : "air.fmin.f32");
  TypeId flt_ty = is_f16 ? mod.ty_half() : mod.ty_float();
  TypeId int_ty = is_f16 ? mod.ty_i16() : mod.ty_i32();
  ValueId zero_c = is_f16 ? mod.c_half_bits(0u) : mod.c_float(0.0f);
  ValueId mm = b.air_binary(intr, a, bv, false);
  ValueId both_z = b.binop(Op::And, b.fcmp(FCmpPred::OEq, a, zero_c), b.fcmp(FCmpPred::OEq, bv, zero_c));
  ValueId ab = b.cast(Op::BitCast, a, int_ty);
  ValueId bb = b.cast(Op::BitCast, bv, int_ty);
  ValueId zb = b.binop(is_max ? Op::And : Op::Or, ab, bb);
  return b.select(both_z, b.cast(Op::BitCast, zb, flt_ty), mm);
}

template <typename ComputeFn>
ValueId emit_cas_loop_i32(LowerCtx &c, ValueId aptr, uint32_t as, uint32_t scope, ComputeFn &&compute_new) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId cur_slot = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(cur_slot, b.atomic_load_i32(aptr, as, scope), 4u);
  BlockId pre_bb  = b.current_block();
  BlockId loop_bb = b.new_block();
  BlockId done_bb = b.new_block();
  b.br(loop_bb);
  c.add_edge(pre_bb, loop_bb);
  b.set_block(loop_bb);
  c.cur_bb = loop_bb;
  ValueId expected = b.load(cur_slot, 4u);
  ValueId desired  = compute_new(expected);
  ValueId observed = b.atomic_cmpxchg_i32(aptr, as, expected, desired, scope);
  b.store(cur_slot, observed, 4u);
  b.cond_br(b.icmp(ICmpPred::Eq, observed, expected), done_bb, loop_bb);
  c.add_edge(loop_bb, done_bb);
  c.add_edge(loop_bb, loop_bb);
  b.set_block(done_bb);
  c.cur_bb = done_bb;
  return b.load(cur_slot, 4u);
}

bool resolve_atomic_f16_ptr(const SpvLowerer &self, LowerCtx &c, uint32_t pid,
                            ValueId &out_ptr, ValueId &out_shift, uint32_t &out_as,
                            ValueId &out_off, ValueId &out_buf_sz) {
  if (pid >= self.id_bound || !c.vals[pid].valid || !c.vals[pid].is_ptr) return false;
  const MVal &ptr = c.vals[pid];
  ValueId base;
  uint32_t as = ptr.addrspace;
  bool derived = false;
  if (ptr.base_ptr_val.valid()) {
    base = self.resolve_deref_base(c, ptr, ptr.base_ptr_val);
    as = (ptr.addrspace == 3u || ptr.addrspace == 6u) ? ptr.addrspace : 1u;
    derived = true;
  } else if (ptr.base_var < self.id_bound && c.var_handle.count(ptr.base_var) &&
             (self.is_var_ssbo(ptr.base_var) || self.vars[ptr.base_var].sc == kScWorkgroup ||
              (self.vars[ptr.base_var].sc == kScTaskPayloadWorkgroupEXT && c.task_payload_tg_bytes > 0u))) {
    base = c.var_handle[ptr.base_var];
    as = (self.vars[ptr.base_var].sc == kScWorkgroup ||
          self.vars[ptr.base_var].sc == kScTaskPayloadWorkgroupEXT) ? 3u : 1u;
  } else {
    return false;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  out_off = ptr.dyn_byte_off.valid() ? ptr.dyn_byte_off : mod.c_i32(0);
  out_buf_sz = (as == 1u) ? ptr.buf_size_val : ValueId{};
  out_as = as;
  if (as == 3u && !derived) {
    ValueId word_off = b.binop(Op::And, out_off, mod.c_i32(-4));
    ValueId bp = b.gep(mod.ty_i8(), base, {word_off});
    out_ptr = b.cast(Op::BitCast, bp, mod.ty_ptr(mod.ty_i32(), 3u));
    out_shift = b.binop(Op::Shl, b.binop(Op::And, out_off, mod.c_i32(2)), mod.c_i32(3));
    return out_ptr.valid();
  }
  ValueId bp = ptr.dyn_byte_off.valid() ? b.gep(mod.ty_i8(), base, {ptr.dyn_byte_off}) : base;
  ValueId addr64 = b.cast(Op::PtrToInt, bp, mod.ty_i64());
  ValueId aligned64 = b.binop(Op::And, addr64, mod.c_i64(-4ll));
  out_ptr = b.cast(Op::IntToPtr, aligned64, mod.ty_ptr(mod.ty_i32(), as));
  ValueId low2 = b.cast(Op::Trunc, b.binop(Op::And, addr64, mod.c_i64(2ll)), mod.ty_i32());
  out_shift = b.binop(Op::Shl, low2, mod.c_i32(3));
  return out_ptr.valid();
}

ValueId emit_f16_lane_combine(Module &mod, Builder &b, uint32_t op, ValueId old_word,
                              ValueId shift, ValueId op_val, ValueId cmp_val) {
  ValueId old_i16 = b.cast(Op::Trunc, b.binop(Op::LShr, old_word, shift), mod.ty_i16());
  ValueId old_h   = b.cast(Op::BitCast, old_i16, mod.ty_half());
  ValueId new_i16 = old_i16;
  switch (op) {
    case OpAtomicStore:
    case OpAtomicExchange:
      new_i16 = b.cast(Op::BitCast, op_val, mod.ty_i16());
      break;
    case OpAtomicCompareExchange: {
      ValueId eq = b.icmp(ICmpPred::Eq, old_i16, b.cast(Op::BitCast, cmp_val, mod.ty_i16()));
      new_i16 = b.select(eq, b.cast(Op::BitCast, op_val, mod.ty_i16()), old_i16);
      break;
    }
    case OpAtomicFAddEXT:
      new_i16 = b.cast(Op::BitCast, b.binop(Op::FAdd, old_h, op_val), mod.ty_i16());
      break;
    case OpAtomicFMinEXT:
      new_i16 = b.cast(Op::BitCast, emit_ordered_fminmax(mod, b, old_h, op_val, false, true), mod.ty_i16());
      break;
    case OpAtomicFMaxEXT:
      new_i16 = b.cast(Op::BitCast, emit_ordered_fminmax(mod, b, old_h, op_val, true, true), mod.ty_i16());
      break;
    default: break;
  }
  ValueId mask = b.binop(Op::Shl, mod.c_i32(0xFFFF), shift);
  ValueId clr  = b.binop(Op::And, old_word, b.binop(Op::Xor, mask, mod.c_i32(-1)));
  ValueId ins  = b.binop(Op::Shl, b.cast(Op::ZExt, new_i16, mod.ty_i32()), shift);
  return b.binop(Op::Or, clr, ins);
}

bool lower_atomic_f16_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  const bool is_store = (op == OpAtomicStore);
  const bool is_load  = (op == OpAtomicLoad);
  const bool is_cas   = (op == OpAtomicCompareExchange);
  if (op != OpAtomicLoad && op != OpAtomicStore && op != OpAtomicExchange &&
      op != OpAtomicCompareExchange && op != OpAtomicFAddEXT &&
      op != OpAtomicFMinEXT && op != OpAtomicFMaxEXT) {
    self.fail_reason = "atomic_f16_op"; self.fail_code = op; self.fail_line = __LINE__; return false;
  }
  uint32_t min_len = is_store ? 5u : is_load ? 6u : is_cas ? 9u : 7u;
  if (len < min_len) return false;
  uint32_t pid = self.words[pos + (is_store ? 1u : 3u)];
  uint32_t spv_scope = spv_const_u32(self, self.words[pos + (is_store ? 2u : 4u)], 1u);
  uint32_t sem = spv_const_u32(self, self.words[pos + (is_store ? 3u : 5u)], 0u);
  if (is_cas) sem |= spv_const_u32(self, self.words[pos + 6u], 0u);
  ValueId op_v{}, cmp_v{};
  if (!is_load) {
    uint32_t vid = self.words[pos + (is_store ? 4u : is_cas ? 7u : 6u)];
    if (vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
    op_v = c.vals[vid].v;
    if (is_cas) {
      uint32_t cid = self.words[pos + 8u];
      if (cid >= self.id_bound || !c.vals[cid].valid || !c.vals[cid].v.valid()) return false;
      cmp_v = c.vals[cid].v;
    }
  }
  ValueId aptr, shift, aoff, abuf_sz; uint32_t as = 1u;
  if (!resolve_atomic_f16_ptr(self, c, pid, aptr, shift, as, aoff, abuf_sz)) {
    self.fail_reason = "atomic_ptr"; self.fail_code = op; self.fail_line = __LINE__; return false;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t scope = (as == 3u) ? 1u : 2u, extra_mf = (as == 3u) ? 2u : 1u;
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, true, extra_mf);
  ValueId old_word = emit_guarded_atomic_val(c, mod.ty_i32(), aoff, abuf_sz, [&]() -> ValueId {
    if (is_load) return b.atomic_load_i32(aptr, as, scope);
    return emit_cas_loop_i32(c, aptr, as, scope, [&](ValueId exp_w) {
      return emit_f16_lane_combine(mod, b, op, exp_w, shift, op_v, cmp_v);
    });
  }, 2u);
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, false, extra_mf);
  if (is_store) return true;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  ValueId old_i16 = b.cast(Op::Trunc, b.binop(Op::LShr, old_word, shift), mod.ty_i16());
  c.vals[rid] = MVal::scalar(rtid, b.cast(Op::BitCast, old_i16, mod.ty_half()));
  return true;
}

bool lower_atomic_f32_ext_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len,
                             uint32_t spv_scope, uint32_t sem) {
  if (len < 7u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t pid = self.words[pos + 3u], vid = self.words[pos + 6u];
  if (vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId val_f = c.vals[vid].v;
  ValueId aptr, aoff, abuf_sz; uint32_t as = 1u;
  if (!resolve_atomic_ptr(self, c, pid, mod.ty_i32(), aptr, as, aoff, abuf_sz)) {
    self.fail_reason = "atomic_ptr"; self.fail_code = op; self.fail_line = __LINE__; return false;
  }
  uint32_t scope = (as == 3u) ? 1u : 2u, extra_mf = (as == 3u) ? 2u : 1u;
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, true, extra_mf);
  ValueId fv = emit_guarded_atomic_val(c, mod.ty_float(), aoff, abuf_sz, [&]() -> ValueId {
    if (op == OpAtomicFAddEXT && as == 1u) {
      ValueId fp = b.cast(Op::BitCast, aptr, mod.ty_ptr(mod.ty_float(), 1u));
      return b.atomic_rmw_f32("add.f32", fp, 1u, val_f, 2u);
    }
    ValueId old_u = emit_cas_loop_i32(c, aptr, as, scope, [&](ValueId exp_u) {
      ValueId old_f = b.cast(Op::BitCast, exp_u, mod.ty_float());
      ValueId res_f = (op == OpAtomicFAddEXT)
                          ? b.binop(Op::FAdd, old_f, val_f)
                          : emit_ordered_fminmax(mod, b, old_f, val_f, op == OpAtomicFMaxEXT, false);
      return b.cast(Op::BitCast, res_f, mod.ty_i32());
    });
    return b.cast(Op::BitCast, old_u, mod.ty_float());
  });
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, false, extra_mf);
  c.vals[rid] = MVal::scalar(rtid, fv);
  return true;
}

bool lower_atomic_store_buf(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 5u) return false;
  uint32_t pid = self.words[pos + 1u], vid = self.words[pos + 4u];
  if (pid < self.id_bound && c.vals[pid].valid && c.vals[pid].is_img_texel_ptr) {
    return self.lower_tex_atomic_op(c, pos, op, len);
  }
  if (vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId v = c.vals[vid].v;
  if (mod.value_type(v) == mod.ty_half()) return lower_atomic_f16_op(self, c, pos, op, len);
  if (mod.value_type(v) == mod.ty_float()) v = b.cast(Op::BitCast, v, mod.ty_i32());
  if (mod.value_type(v) != mod.ty_i32()) { self.fail_reason = "atomic_ty"; self.fail_code = op; self.fail_line = __LINE__; return false; }
  ValueId aptr, aoff, abuf_sz; uint32_t as = 1u;
  if (!resolve_atomic_ptr(self, c, pid, mod.ty_i32(), aptr, as, aoff, abuf_sz)) { self.fail_reason = "atomic_ptr"; self.fail_code = op; self.fail_line = __LINE__; return false; }
  uint32_t spv_scope = spv_const_u32(self, self.words[pos + 2u], 1u), sem = spv_const_u32(self, self.words[pos + 3u], 0u);
  uint32_t extra_mf = (as == 3u) ? 2u : 1u;
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, true, extra_mf);
  emit_guarded_atomic_void(c, aoff, abuf_sz, [&]() { b.atomic_store_i32(aptr, as, v, (as == 3u) ? 1u : 2u); }, 4u);
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, false, extra_mf);
  return true;
}

}  // namespace

/* Exact branchless 5-step hardware SIMD lane-ID synthesis for stages without [[thread_index_in_simdgroup]] (VS). */
ValueId synthesize_vs_subgroup_lane_id(LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId w = b.cast(Op::Trunc, b.simd_ballot(mod.c_i1(true)), mod.ty_i32());
  ValueId rem = b.simd_unary("air.simd_prefix_exclusive_sum.", "u.i32", mod.c_i32(1));
  ValueId pos = mod.c_i32(0);
  static constexpr uint32_t kSteps[4][2] = {
    { 16u, 0x0000FFFFu }, { 8u, 0x000000FFu }, { 4u, 0x0000000Fu }, { 2u, 0x00000003u }
  };
  for (uint32_t i = 0u; i < 4u; i++) {
    ValueId lo = b.binop(Op::And, w, mod.c_i32((int32_t)kSteps[i][1]));
    ValueId cnt = b.bit_popcount_i32(lo);
    ValueId go_hi = b.icmp(ICmpPred::UGe, rem, cnt);
    pos = b.select(go_hi, b.binop(Op::Add, pos, mod.c_i32((int32_t)kSteps[i][0])), pos);
    rem = b.select(go_hi, b.binop(Op::Sub, rem, cnt), rem);
    w   = b.select(go_hi, b.binop(Op::LShr, w, mod.c_i32((int32_t)kSteps[i][0])), lo);
  }
  ValueId bit0 = b.binop(Op::And, w, mod.c_i32(1));
  ValueId go1 = b.icmp(ICmpPred::UGe, rem, bit0);
  return b.select(go1, b.binop(Op::Add, pos, mod.c_i32(1)), pos);
}

ValueId get_subgroup_lane_id(LowerCtx &c) {
  if (c.sg_lane_param != UINT32_MAX) return c.b_ptr->param(c.sg_lane_param);
  if (c.vs_sg_lane_val.valid()) return c.vs_sg_lane_val;
  return synthesize_vs_subgroup_lane_id(c);
}

bool SpvLowerer::lower_subgroup_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  const SubgroupOpEntry *e = lookup_subgroup_op(op);
  if (!e) {
    handled = false;
    return true;
  }
  handled = true;
  return e->fn(*this, c, pos, len, *e);
}

bool SpvLowerer::lower_atomic_or_barrier_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  handled = true;
  if (op == OpMemoryBarrier) return lower_memory_barrier(*this, c, pos, len);
  if (op == OpAtomicStore) return lower_atomic_store_buf(*this, c, pos, op, len);

  if (len < 6u) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], pid = words[pos + 3u];
  if (rid >= id_bound || rtid >= id_bound) return false;
  if (pid < id_bound && vals[pid].valid && vals[pid].is_img_texel_ptr) return lower_tex_atomic_op(c, pos, op, len);
  const SType &rt = types[rtid];
  uint32_t spv_scope = spv_const_u32(*this, words[pos + 4u], 1u);
  uint32_t sem = spv_const_u32(*this, words[pos + 5u], 0u);
  if (op == OpAtomicCompareExchange && len >= 7u) sem |= spv_const_u32(*this, words[pos + 6u], 0u);

  if (rt.kind == STypeKind::Float && rt.bits == 16u) {
    return lower_atomic_f16_op(*this, c, pos, op, len);
  }
  if (op == OpAtomicFAddEXT || op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT) {
    if (rt.kind != STypeKind::Float || rt.bits != 32u) AIR_FAIL("atomic_f32", op);
    return lower_atomic_f32_ext_op(*this, c, pos, op, len, spv_scope, sem);
  }

  bool is_f32_bits = (rt.kind == STypeKind::Float && rt.bits == 32u);
  if (!(rt.kind == STypeKind::Int && rt.bits == 32u) && !is_f32_bits) AIR_FAIL("atomic_ty", rt.bits);
  if (op < kAtomicBase || (op - kAtomicBase) >= kAtomicCount) AIR_FAIL("atomic_op", op);
  const AtomicOpEntry &ae = kAtomicOpTable[op - kAtomicBase];
  if (ae.kind == AtomicOpKind::Unsupported) AIR_FAIL("atomic_op", op);

  ValueId aptr, aoff, abuf_sz; uint32_t as = 1u;
  if (!resolve_atomic_ptr(*this, c, pid, mod.ty_i32(), aptr, as, aoff, abuf_sz)) AIR_FAIL("atomic_ptr", op);
  uint32_t scope = (as == 3u) ? 1u : 2u, extra_mf = (as == 3u) ? 2u : 1u;
  ValueId op_v{}, cmp_v{};
  if (ae.kind == AtomicOpKind::CmpXchg) {
    if (len < 9u) return false;
    uint32_t val_id = words[pos + 7u], cmp_id = words[pos + 8u];
    if (val_id >= id_bound || cmp_id >= id_bound || !vals[val_id].valid || !vals[cmp_id].valid) return false;
    op_v = vals[val_id].v; cmp_v = vals[cmp_id].v;
    if (mod.value_type(op_v) == mod.ty_float()) op_v = b.cast(Op::BitCast, op_v, mod.ty_i32());
    if (mod.value_type(cmp_v) == mod.ty_float()) cmp_v = b.cast(Op::BitCast, cmp_v, mod.ty_i32());
  } else if (ae.kind == AtomicOpKind::Rmw) {
    if (len < 7u) return false;
    uint32_t vid = words[pos + 6u];
    if (vid >= id_bound || !vals[vid].valid || !vals[vid].v.valid()) return false;
    op_v = vals[vid].v;
    if (mod.value_type(op_v) == mod.ty_float()) op_v = b.cast(Op::BitCast, op_v, mod.ty_i32());
  }
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, true, extra_mf);
  ValueId res = emit_guarded_atomic_val(c, mod.ty_i32(), aoff, abuf_sz, [&]() -> ValueId {
    if (ae.kind == AtomicOpKind::Load)       return b.atomic_load_i32(aptr, as, scope);
    if (ae.kind == AtomicOpKind::ConstDelta) return b.atomic_rmw_i32(ae.rmw_suf, aptr, as, mod.c_i32(ae.const_delta), scope);
    if (ae.kind == AtomicOpKind::CmpXchg)    return b.atomic_cmpxchg_i32(aptr, as, cmp_v, op_v, scope);
    return b.atomic_rmw_i32(ae.rmw_suf, aptr, as, op_v, scope);
  });
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, false, extra_mf);
  if (is_f32_bits) res = b.cast(Op::BitCast, res, mod.ty_float());
  vals[rid] = MVal::scalar(rtid, res);
  return true;
}

}  // namespace forge_air
