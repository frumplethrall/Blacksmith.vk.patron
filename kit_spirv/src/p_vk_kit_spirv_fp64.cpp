/*
 * Blacksmith/smelter/src/smelter_spv_fp64.cpp
 * 53-bit IEEE-754 Software FP64 lowering onto Apple Silicon AIR i64 registers.
 */
#include "p_vk_kit_spirv_fp64.hpp"

namespace forge_air {

namespace {

constexpr int64_t kSignMask64 = static_cast<int64_t>(0x8000000000000000ull);
constexpr int64_t kAbsMask64  = static_cast<int64_t>(0x7FFFFFFFFFFFFFFFull);
constexpr int64_t kInf64      = static_cast<int64_t>(0x7FF0000000000000ull);
constexpr int64_t kQNaN64     = static_cast<int64_t>(0x7FF8000000000000ull);
constexpr int64_t kOne64      = static_cast<int64_t>(0x3FF0000000000000ull);
constexpr int64_t kTwo64      = static_cast<int64_t>(0x4000000000000000ull);
constexpr int64_t kThree64    = static_cast<int64_t>(0x4008000000000000ull);
constexpr int64_t kMantMask64 = static_cast<int64_t>(0x000FFFFFFFFFFFFFull);
constexpr int64_t kImpBit64   = static_cast<int64_t>(0x0010000000000000ull);

ValueId clz64(Module &mod, Builder &b, ValueId x64) {
  ValueId hi = b.cast(Op::Trunc, b.binop(Op::LShr, x64, mod.c_i64(32)), mod.ty_i32());
  ValueId lo = b.cast(Op::Trunc, x64, mod.ty_i32());
  ValueId hi_z = b.icmp(ICmpPred::Eq, hi, mod.c_i32(0));
  ValueId c32 = b.select(hi_z, b.binop(Op::Add, mod.c_i32(32), b.bit_clz_i32(lo)), b.bit_clz_i32(hi));
  return b.cast(Op::ZExt, c32, mod.ty_i64());
}

ValueId fp64_splat(Module &mod, Builder &b, uint32_t lanes, ValueId scalar) {
  if (lanes <= 1u) return scalar;
  ValueId v = mod.c_undef(mod.ty_vec(mod.ty_i64(), lanes));
  for (uint32_t l = 0u; l < lanes; l++) v = b.insert_elt(v, scalar, l);
  return v;
}

ValueId fp64_is_nan(Module &mod, Builder &b, ValueId x) {
  return b.icmp(ICmpPred::UGt, b.binop(Op::And, x, mod.c_i64(kAbsMask64)), mod.c_i64(kInf64));
}

ValueId rne_shift_u64(Module &mod, Builder &b, ValueId val, ValueId sh) {
  ValueId q = b.binop(Op::LShr, val, sh);
  ValueId mask = b.binop(Op::Sub, b.binop(Op::Shl, mod.c_i64(1), sh), mod.c_i64(1));
  ValueId rem = b.binop(Op::And, val, mask);
  ValueId half = b.binop(Op::Shl, mod.c_i64(1), b.binop(Op::Sub, sh, mod.c_i64(1)));
  ValueId lsb = b.icmp(ICmpPred::Ne, b.binop(Op::And, q, mod.c_i64(1)), mod.c_i64(0));
  ValueId inc = b.binop(Op::Or, b.icmp(ICmpPred::UGt, rem, half),
                        b.binop(Op::And, b.icmp(ICmpPred::Eq, rem, half), lsb));
  return b.binop(Op::Add, q, b.cast(Op::ZExt, inc, mod.ty_i64()));
}

struct Fp64CmpSpec {
  FCmpPred fpred;
  ICmpPred ipred;
  bool     unordered;
};

constexpr Fp64CmpSpec kFp64CmpTable[12] = {
  { FCmpPred::OEq, ICmpPred::Eq,  false },
  { FCmpPred::UEq, ICmpPred::Eq,  true  },
  { FCmpPred::ONe, ICmpPred::Ne,  false },
  { FCmpPred::UNe, ICmpPred::Ne,  true  },
  { FCmpPred::OLt, ICmpPred::SLt, false },
  { FCmpPred::ULt, ICmpPred::SLt, true  },
  { FCmpPred::OLe, ICmpPred::SLe, false },
  { FCmpPred::ULe, ICmpPred::SLe, true  },
  { FCmpPred::OGt, ICmpPred::SGt, false },
  { FCmpPred::UGt, ICmpPred::SGt, true  },
  { FCmpPred::OGe, ICmpPred::SGe, false },
  { FCmpPred::UGe, ICmpPred::SGe, true  },
};

std::pair<ValueId, ValueId> fp64_modf_scalar(Module &mod, Builder &b, ValueId x) {
  ValueId ipart = fp64_trunc(mod, b, x);
  ValueId diff = fp64_sub(mod, b, x, ipart);
  ValueId xsgn = b.binop(Op::And, x, mod.c_i64(kSignMask64));
  ValueId xabs = b.binop(Op::And, x, mod.c_i64(kAbsMask64));
  ValueId is_inf = b.icmp(ICmpPred::Eq, xabs, mod.c_i64(kInf64));
  ValueId is_nan = b.icmp(ICmpPred::UGt, xabs, mod.c_i64(kInf64));
  ValueId dabs = b.binop(Op::And, diff, mod.c_i64(kAbsMask64));
  ValueId fpart = b.binop(Op::Or, b.select(is_inf, mod.c_i64(0), dabs), xsgn);
  fpart = b.select(is_nan, mod.c_i64(kQNaN64), fpart);
  return {fpart, ipart};
}

std::pair<ValueId, ValueId> fp64_frexp_scalar(Module &mod, Builder &b, ValueId x) {
  ValueId s = b.binop(Op::And, x, mod.c_i64(kSignMask64));
  ValueId abs_x = b.binop(Op::And, x, mod.c_i64(kAbsMask64));
  ValueId e = b.binop(Op::LShr, abs_x, mod.c_i64(52));
  ValueId mant = b.binop(Op::And, x, mod.c_i64(kMantMask64));
  ValueId is_zero = b.icmp(ICmpPred::Eq, abs_x, mod.c_i64(0));
  ValueId is_spec = b.icmp(ICmpPred::Eq, e, mod.c_i64(0x7FF));
  ValueId is_sub = b.binop(Op::And, b.icmp(ICmpPred::Eq, e, mod.c_i64(0)),
                           b.icmp(ICmpPred::Ne, mant, mod.c_i64(0)));
  ValueId safe_m = b.select(is_sub, mant, mod.c_i64(1));
  ValueId shift = b.binop(Op::Sub, clz64(mod, b, safe_m), mod.c_i64(11));
  ValueId m_sub = b.binop(Op::And, b.binop(Op::Shl, safe_m, shift), mod.c_i64(kMantMask64));
  ValueId e_norm = b.select(is_sub, b.binop(Op::Sub, mod.c_i64(1), shift), e);
  ValueId m_norm = b.select(is_sub, m_sub, mant);
  ValueId sig = b.binop(Op::Or, b.binop(Op::Or, s, mod.c_i64(1022ll << 52)), m_norm);
  ValueId exp_n = b.cast(Op::Trunc, b.binop(Op::Sub, e_norm, mod.c_i64(1022)), mod.ty_i32());
  ValueId passthrough = b.binop(Op::Or, is_zero, is_spec);
  return { b.select(passthrough, x, sig), b.select(passthrough, mod.c_i32(0), exp_n) };
}

ValueId fp64_ldexp_scalar(Module &mod, Builder &b, ValueId x, ValueId exp_i64) {
  ValueId s = b.binop(Op::And, x, mod.c_i64(kSignMask64));
  ValueId abs_x = b.binop(Op::And, x, mod.c_i64(kAbsMask64));
  ValueId e = b.binop(Op::LShr, abs_x, mod.c_i64(52));
  ValueId mant = b.binop(Op::And, x, mod.c_i64(kMantMask64));
  ValueId is_zero = b.icmp(ICmpPred::Eq, abs_x, mod.c_i64(0));
  ValueId is_spec = b.icmp(ICmpPred::Eq, e, mod.c_i64(0x7FF));
  ValueId is_sub = b.binop(Op::And, b.icmp(ICmpPred::Eq, e, mod.c_i64(0)),
                           b.icmp(ICmpPred::Ne, mant, mod.c_i64(0)));
  ValueId safe_m = b.select(is_sub, mant, mod.c_i64(1));
  ValueId shift = b.binop(Op::Sub, clz64(mod, b, safe_m), mod.c_i64(11));
  ValueId e_norm = b.select(is_sub, b.binop(Op::Sub, mod.c_i64(1), shift), e);
  ValueId m_norm = b.select(is_sub, b.binop(Op::And, b.binop(Op::Shl, safe_m, shift), mod.c_i64(kMantMask64)), mant);
  ValueId e_cl = b.select(b.icmp(ICmpPred::SGt, exp_i64, mod.c_i64(4096)), mod.c_i64(4096),
                          b.select(b.icmp(ICmpPred::SLt, exp_i64, mod.c_i64(-4096)), mod.c_i64(-4096), exp_i64));
  ValueId new_e = b.binop(Op::Add, e_norm, e_cl);

  ValueId norm_v = b.binop(Op::Or, b.binop(Op::Or, s, b.binop(Op::Shl, new_e, mod.c_i64(52))), m_norm);
  ValueId in_sub = b.binop(Op::And, b.icmp(ICmpPred::SGe, new_e, mod.c_i64(-52)),
                           b.icmp(ICmpPred::SLe, new_e, mod.c_i64(0)));
  ValueId sub_sh = b.select(in_sub, b.binop(Op::Sub, mod.c_i64(1), new_e), mod.c_i64(1));
  ValueId sub_sig = b.binop(Op::Or, m_norm, mod.c_i64(kImpBit64));
  ValueId sub_v = b.binop(Op::Or, s, rne_shift_u64(mod, b, sub_sig, sub_sh));
  ValueId res = b.select(b.icmp(ICmpPred::SGe, new_e, mod.c_i64(0x7FF)), b.binop(Op::Or, s, mod.c_i64(kInf64)),
                         b.select(b.icmp(ICmpPred::SGe, new_e, mod.c_i64(1)), norm_v,
                                  b.select(in_sub, sub_v, s)));
  return b.select(b.binop(Op::Or, is_zero, is_spec), x, res);
}

ValueId fp64_det2(Module &mod, Builder &b, ValueId a, ValueId bv, ValueId cv, ValueId d) {
  return fp64_sub(mod, b, fp64_mul(mod, b, a, d), fp64_mul(mod, b, bv, cv));
}

ValueId fp64_mat_minor(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cs, uint32_t n,
                       uint32_t skip_c, uint32_t skip_r) {
  auto mel = [&](uint32_t col, uint32_t row) { return b.extract_elt(cs[col], row); };
  uint32_t cc[3], rr[3], cn = 0u, rn = 0u;
  for (uint32_t k = 0u; k < n; k++) {
    if (k != skip_c) cc[cn++] = k;
    if (k != skip_r) rr[rn++] = k;
  }
  if (n == 2u) return mel(cc[0], rr[0]);
  if (n == 3u) return fp64_det2(mod, b, mel(cc[0], rr[0]), mel(cc[1], rr[0]), mel(cc[0], rr[1]), mel(cc[1], rr[1]));
  ValueId d0 = fp64_det2(mod, b, mel(cc[1], rr[1]), mel(cc[2], rr[1]), mel(cc[1], rr[2]), mel(cc[2], rr[2]));
  ValueId d1 = fp64_det2(mod, b, mel(cc[0], rr[1]), mel(cc[2], rr[1]), mel(cc[0], rr[2]), mel(cc[2], rr[2]));
  ValueId d2 = fp64_det2(mod, b, mel(cc[0], rr[1]), mel(cc[1], rr[1]), mel(cc[0], rr[2]), mel(cc[1], rr[2]));
  ValueId t0 = fp64_mul(mod, b, mel(cc[0], rr[0]), d0);
  ValueId t1 = fp64_mul(mod, b, mel(cc[1], rr[0]), d1);
  ValueId t2 = fp64_mul(mod, b, mel(cc[2], rr[0]), d2);
  return fp64_add(mod, b, fp64_sub(mod, b, t0, t1), t2);
}

ValueId fp64_mat_cofactor(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cs, uint32_t n,
                          uint32_t col, uint32_t row) {
  ValueId m = fp64_mat_minor(mod, b, cs, n, col, row);
  return (((col + row) & 1u) != 0u) ? fp64_neg(mod, b, m) : m;
}

ValueId fp64_to_f16_impl(Module &mod, Builder &b, ValueId u64, bool rtz) {
  ValueId s16 = b.binop(Op::And, b.cast(Op::Trunc, b.binop(Op::LShr, u64, mod.c_i64(48)), mod.ty_i16()),
                        mod.c_i16(static_cast<int16_t>(0x8000u)));
  ValueId e64 = b.cast(Op::Trunc, b.binop(Op::And, b.binop(Op::LShr, u64, mod.c_i64(52)), mod.c_i64(0x7FF)), mod.ty_i32());
  ValueId m64 = b.binop(Op::And, u64, mod.c_i64(kMantMask64));
  ValueId e16 = b.binop(Op::Sub, e64, mod.c_i32(1008));
  ValueId m10_64 = rtz ? b.binop(Op::LShr, m64, mod.c_i64(42)) : rne_shift_u64(mod, b, m64, mod.c_i64(42));
  ValueId m10 = b.cast(Op::Trunc, m10_64, mod.ty_i16());
  ValueId e16_s = b.binop(Op::Shl, b.cast(Op::Trunc, e16, mod.ty_i16()), mod.c_i16(10));
  ValueId norm = b.binop(Op::Or, s16, b.binop(Op::Add, e16_s, m10));

  ValueId in_sub = b.binop(Op::And, b.icmp(ICmpPred::SGe, e16, mod.c_i32(-10)),
                           b.icmp(ICmpPred::SLe, e16, mod.c_i32(0)));
  ValueId sh_sub = b.select(in_sub, b.cast(Op::ZExt, b.binop(Op::Sub, mod.c_i32(43), e16), mod.ty_i64()), mod.c_i64(43));
  ValueId sig53 = b.binop(Op::Or, m64, mod.c_i64(kImpBit64));
  ValueId sub_m = rtz ? b.binop(Op::LShr, sig53, sh_sub) : rne_shift_u64(mod, b, sig53, sh_sub);
  ValueId small = b.select(in_sub, b.binop(Op::Or, s16, b.cast(Op::Trunc, sub_m, mod.ty_i16())), s16);

  ValueId ovf = b.binop(Op::Or, s16, mod.c_i16(rtz ? 0x7BFF : 0x7C00));
  ValueId is_nan = b.binop(Op::And, b.icmp(ICmpPred::Eq, e64, mod.c_i32(0x7FF)), b.icmp(ICmpPred::Ne, m64, mod.c_i64(0)));
  ValueId inf_nan = b.binop(Op::Or, s16, b.select(is_nan, mod.c_i16(0x7E00), mod.c_i16(0x7C00)));
  ValueId r = b.select(b.icmp(ICmpPred::SGe, e16, mod.c_i32(31)), ovf, norm);
  r = b.select(b.icmp(ICmpPred::SLe, e16, mod.c_i32(0)), small, r);
  r = b.select(b.icmp(ICmpPred::Eq, e64, mod.c_i32(0x7FF)), inf_nan, r);
  return b.cast(Op::BitCast, r, mod.ty_half());
}

}  // namespace

ValueId fp64_to_f16_rte(Module &mod, Builder &b, ValueId u64) { return fp64_to_f16_impl(mod, b, u64, false); }
ValueId fp64_to_f16_rtz(Module &mod, Builder &b, ValueId u64) { return fp64_to_f16_impl(mod, b, u64, true); }

ValueId fp64_neg(Module &mod, Builder &b, ValueId a) {
  return b.binop(Op::Xor, a, mod.c_i64(kSignMask64));
}

ValueId fp64_abs(Module &mod, Builder &b, ValueId a) {
  return b.binop(Op::And, a, mod.c_i64(kAbsMask64));
}

ValueId fp64_from_f32(Module &mod, Builder &b, ValueId f32) {
  ValueId u = b.cast(Op::BitCast, f32, mod.ty_i32());
  ValueId s = b.binop(Op::Shl, b.cast(Op::ZExt, b.binop(Op::LShr, u, mod.c_i32(31)), mod.ty_i64()), mod.c_i64(63));
  ValueId e32 = b.binop(Op::And, b.binop(Op::LShr, u, mod.c_i32(23)), mod.c_i32(0xFF));
  ValueId f32m = b.binop(Op::And, u, mod.c_i32(0x7FFFFF));
  ValueId e64 = b.binop(Op::Shl, b.cast(Op::ZExt, b.binop(Op::Add, e32, mod.c_i32(896)), mod.ty_i64()), mod.c_i64(52));
  ValueId m64 = b.binop(Op::Shl, b.cast(Op::ZExt, f32m, mod.ty_i64()), mod.c_i64(29));
  ValueId norm = b.binop(Op::Or, b.binop(Op::Or, s, e64), m64);
  ValueId spec = b.binop(Op::Or, b.binop(Op::Or, s, mod.c_i64(kInf64)), m64);
  ValueId safe_m = b.select(b.icmp(ICmpPred::Eq, f32m, mod.c_i32(0)), mod.c_i32(1), f32m);
  ValueId sh = b.binop(Op::Sub, b.bit_clz_i32(safe_m), mod.c_i32(8));
  ValueId sub_e = b.binop(Op::Shl, b.cast(Op::ZExt, b.binop(Op::Sub, mod.c_i32(897), sh), mod.ty_i64()), mod.c_i64(52));
  ValueId sub_m = b.binop(Op::Shl, b.cast(Op::ZExt, b.binop(Op::And, b.binop(Op::Shl, safe_m, sh), mod.c_i32(0x7FFFFF)), mod.ty_i64()), mod.c_i64(29));
  ValueId sub_v = b.select(b.icmp(ICmpPred::Eq, f32m, mod.c_i32(0)), s, b.binop(Op::Or, b.binop(Op::Or, s, sub_e), sub_m));
  ValueId r = b.select(b.icmp(ICmpPred::Eq, e32, mod.c_i32(0xFF)), spec, norm);
  return b.select(b.icmp(ICmpPred::Eq, e32, mod.c_i32(0)), sub_v, r);
}

ValueId fp64_to_f32(Module &mod, Builder &b, ValueId u64) {
  ValueId s32 = b.binop(Op::And, b.cast(Op::Trunc, b.binop(Op::LShr, u64, mod.c_i64(32)), mod.ty_i32()),
                        mod.c_i32(static_cast<int32_t>(0x80000000u)));
  ValueId e64 = b.cast(Op::Trunc, b.binop(Op::And, b.binop(Op::LShr, u64, mod.c_i64(52)), mod.c_i64(0x7FF)), mod.ty_i32());
  ValueId m64 = b.binop(Op::And, u64, mod.c_i64(kMantMask64));
  ValueId e32 = b.binop(Op::Sub, e64, mod.c_i32(896));
  ValueId m32 = b.cast(Op::Trunc, rne_shift_u64(mod, b, m64, mod.c_i64(29)), mod.ty_i32());
  ValueId norm = b.binop(Op::Or, s32, b.binop(Op::Add, b.binop(Op::Shl, e32, mod.c_i32(23)), m32));

  ValueId in_sub = b.binop(Op::And, b.icmp(ICmpPred::SGe, e32, mod.c_i32(-23)),
                           b.icmp(ICmpPred::SLe, e32, mod.c_i32(0)));
  ValueId sh_sub = b.select(in_sub, b.cast(Op::ZExt, b.binop(Op::Sub, mod.c_i32(30), e32), mod.ty_i64()), mod.c_i64(30));
  ValueId sig53 = b.binop(Op::Or, m64, mod.c_i64(kImpBit64));
  ValueId sub_v = b.binop(Op::Or, s32, b.cast(Op::Trunc, rne_shift_u64(mod, b, sig53, sh_sub), mod.ty_i32()));
  ValueId small = b.select(in_sub, sub_v, s32);

  ValueId is_nan = b.binop(Op::And, b.icmp(ICmpPred::Eq, e64, mod.c_i32(0x7FF)), b.icmp(ICmpPred::Ne, m64, mod.c_i64(0)));
  ValueId inf_nan = b.binop(Op::Or, s32, b.select(is_nan, mod.c_i32(0x7FC00000), mod.c_i32(0x7F800000)));
  ValueId r = b.select(b.icmp(ICmpPred::SGe, e32, mod.c_i32(255)), b.binop(Op::Or, s32, mod.c_i32(0x7F800000)), norm);
  r = b.select(b.icmp(ICmpPred::SLe, e32, mod.c_i32(0)), small, r);
  r = b.select(b.icmp(ICmpPred::Eq, e64, mod.c_i32(0x7FF)), inf_nan, r);
  return b.cast(Op::BitCast, r, mod.ty_float());
}

ValueId fp64_from_u64(Module &mod, Builder &b, ValueId u64) {
  ValueId is_z = b.icmp(ICmpPred::Eq, u64, mod.c_i64(0));
  ValueId safe = b.select(is_z, mod.c_i64(1), u64);
  ValueId msb = b.binop(Op::Sub, mod.c_i64(63), clz64(mod, b, safe));
  ValueId exp = b.binop(Op::Add, mod.c_i64(1023), msb);
  ValueId gt52 = b.icmp(ICmpPred::UGt, msb, mod.c_i64(52));
  ValueId sh_r = b.select(gt52, b.binop(Op::Sub, msb, mod.c_i64(52)), mod.c_i64(1));
  ValueId sh_l = b.select(gt52, mod.c_i64(0), b.binop(Op::Sub, mod.c_i64(52), msb));
  ValueId m_hi = rne_shift_u64(mod, b, safe, sh_r);
  ValueId m_lo = b.binop(Op::Shl, safe, sh_l);
  ValueId mant = b.select(gt52, m_hi, m_lo);
  ValueId packed = b.binop(Op::Add, b.binop(Op::Shl, exp, mod.c_i64(52)), b.binop(Op::Sub, mant, mod.c_i64(kImpBit64)));
  return b.select(is_z, mod.c_i64(0), packed);
}

ValueId fp64_from_i64(Module &mod, Builder &b, ValueId s64) {
  ValueId neg = b.icmp(ICmpPred::SLt, s64, mod.c_i64(0));
  ValueId mag = b.select(neg, b.binop(Op::Sub, mod.c_i64(0), s64), s64);
  ValueId f = fp64_from_u64(mod, b, mag);
  return b.select(neg, b.binop(Op::Or, f, mod.c_i64(kSignMask64)), f);
}

static ValueId fp64_mag_to_u64(Module &mod, Builder &b, ValueId u64,
                               ValueId &out_neg, ValueId &out_nan, ValueId &out_exp) {
  ValueId raw_exp = b.binop(Op::And, b.binop(Op::LShr, u64, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId mant    = b.binop(Op::And, u64, mod.c_i64(kMantMask64));
  out_neg = b.icmp(ICmpPred::Ne, b.binop(Op::And, u64, mod.c_i64(kSignMask64)), mod.c_i64(0));
  out_nan = b.binop(Op::And, b.icmp(ICmpPred::Eq, raw_exp, mod.c_i64(0x7FF)),
                    b.icmp(ICmpPred::Ne, mant, mod.c_i64(0)));
  out_exp = b.binop(Op::Sub, raw_exp, mod.c_i64(1023));
  ValueId sig  = b.binop(Op::Or, mant, mod.c_i64(kImpBit64));
  ValueId lt0  = b.icmp(ICmpPred::SLt, out_exp, mod.c_i64(0));
  ValueId ge52 = b.icmp(ICmpPred::SGe, out_exp, mod.c_i64(52));
  ValueId sh_l_raw = b.binop(Op::Sub, out_exp, mod.c_i64(52));
  ValueId sh_l = b.select(ge52, b.select(b.icmp(ICmpPred::SLt, sh_l_raw, mod.c_i64(12)), sh_l_raw, mod.c_i64(11)), mod.c_i64(0));
  ValueId sh_r = b.select(b.binop(Op::Or, ge52, lt0), mod.c_i64(0), b.binop(Op::Sub, mod.c_i64(52), out_exp));
  ValueId mag  = b.select(ge52, b.binop(Op::Shl, sig, sh_l), b.binop(Op::LShr, sig, sh_r));
  return b.select(lt0, mod.c_i64(0), mag);
}

ValueId fp64_to_u64(Module &mod, Builder &b, ValueId u64) {
  ValueId neg, is_nan, exp;
  ValueId mag = fp64_mag_to_u64(mod, b, u64, neg, is_nan, exp);
  ValueId zero_c = b.binop(Op::Or, neg, is_nan);
  ValueId ovf    = b.icmp(ICmpPred::SGe, exp, mod.c_i64(64));
  return b.select(zero_c, mod.c_i64(0), b.select(ovf, mod.c_i64(-1), mag));
}

ValueId fp64_to_i64(Module &mod, Builder &b, ValueId u64) {
  ValueId neg, is_nan, exp;
  ValueId mag = fp64_mag_to_u64(mod, b, u64, neg, is_nan, exp);
  ValueId ovf = b.icmp(ICmpPred::SGe, exp, mod.c_i64(63));
  ValueId sgn = b.select(neg, b.binop(Op::Sub, mod.c_i64(0), mag), mag);
  ValueId sat = b.select(neg, mod.c_i64(kSignMask64), mod.c_i64(kAbsMask64));
  return b.select(is_nan, mod.c_i64(0), b.select(ovf, sat, sgn));
}

ValueId fp64_add(Module &mod, Builder &b, ValueId a, ValueId bb) {
  ValueId abs_a = b.binop(Op::And, a, mod.c_i64(kAbsMask64));
  ValueId abs_b = b.binop(Op::And, bb, mod.c_i64(kAbsMask64));
  ValueId swap = b.icmp(ICmpPred::ULt, abs_a, abs_b);
  ValueId x = b.select(swap, bb, a), y = b.select(swap, a, bb);
  ValueId sx = b.binop(Op::And, x, mod.c_i64(kSignMask64)), sy = b.binop(Op::And, y, mod.c_i64(kSignMask64));
  ValueId ex = b.binop(Op::And, b.binop(Op::LShr, x, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId ey = b.binop(Op::And, b.binop(Op::LShr, y, mod.c_i64(52)), mod.c_i64(0x7FF));

  ValueId mx = b.select(b.icmp(ICmpPred::Eq, ex, mod.c_i64(0)), mod.c_i64(0),
                        b.binop(Op::Shl, b.binop(Op::Or, b.binop(Op::And, x, mod.c_i64(kMantMask64)), mod.c_i64(kImpBit64)), mod.c_i64(3)));
  ValueId my = b.select(b.icmp(ICmpPred::Eq, ey, mod.c_i64(0)), mod.c_i64(0),
                        b.binop(Op::Shl, b.binop(Op::Or, b.binop(Op::And, y, mod.c_i64(kMantMask64)), mod.c_i64(kImpBit64)), mod.c_i64(3)));

  ValueId diff = b.binop(Op::Sub, ex, ey);
  ValueId big_d = b.icmp(ICmpPred::UGe, diff, mod.c_i64(56));
  ValueId sh = b.select(big_d, mod.c_i64(0), diff);
  ValueId shifted = b.select(big_d, mod.c_i64(0), b.binop(Op::LShr, my, sh));
  ValueId lost_m = b.binop(Op::Sub, b.binop(Op::Shl, mod.c_i64(1), sh), mod.c_i64(1));
  ValueId sticky = b.select(big_d, b.icmp(ICmpPred::Ne, my, mod.c_i64(0)),
                            b.icmp(ICmpPred::Ne, b.binop(Op::And, my, lost_m), mod.c_i64(0)));
  ValueId my_al = b.binop(Op::Or, shifted, b.cast(Op::ZExt, sticky, mod.ty_i64()));
  ValueId sum = b.select(b.icmp(ICmpPred::Eq, sx, sy), b.binop(Op::Add, mx, my_al), b.binop(Op::Sub, mx, my_al));

  ValueId sum_z = b.icmp(ICmpPred::Eq, sum, mod.c_i64(0));
  ValueId safe_sum = b.select(sum_z, mod.c_i64(1), sum);
  ValueId msb = b.binop(Op::Sub, mod.c_i64(63), clz64(mod, b, safe_sum));
  ValueId new_e = b.binop(Op::Sub, b.binop(Op::Add, ex, msb), mod.c_i64(55));
  ValueId gt52 = b.icmp(ICmpPred::UGt, msb, mod.c_i64(52));
  ValueId sh_r = b.select(gt52, b.binop(Op::Sub, msb, mod.c_i64(52)), mod.c_i64(1));
  ValueId sh_l = b.select(gt52, mod.c_i64(0), b.binop(Op::Sub, mod.c_i64(52), msb));
  ValueId m52 = b.select(gt52, rne_shift_u64(mod, b, safe_sum, sh_r), b.binop(Op::Shl, safe_sum, sh_l));
  ValueId ov = b.icmp(ICmpPred::UGe, m52, mod.c_i64(kImpBit64 << 1));
  m52 = b.select(ov, b.binop(Op::LShr, m52, mod.c_i64(1)), m52);
  new_e = b.select(ov, b.binop(Op::Add, new_e, mod.c_i64(1)), new_e);

  ValueId packed = b.binop(Op::Or, sx, b.binop(Op::Or, b.binop(Op::Shl, new_e, mod.c_i64(52)),
                                               b.binop(Op::And, m52, mod.c_i64(kMantMask64))));
  packed = b.select(b.icmp(ICmpPred::SLe, new_e, mod.c_i64(0)), sx, packed);
  packed = b.select(b.icmp(ICmpPred::SGe, new_e, mod.c_i64(0x7FF)), b.binop(Op::Or, sx, mod.c_i64(kInf64)), packed);
  packed = b.select(sum_z, mod.c_i64(0), packed);
  packed = b.select(b.icmp(ICmpPred::Eq, ey, mod.c_i64(0)), x, packed);
  packed = b.select(b.icmp(ICmpPred::Eq, ex, mod.c_i64(0x7FF)), x, packed);
  ValueId both_z = b.binop(Op::And, b.icmp(ICmpPred::Eq, ex, mod.c_i64(0)), b.icmp(ICmpPred::Eq, ey, mod.c_i64(0)));
  packed = b.select(both_z, b.binop(Op::And, sx, sy), packed);
  ValueId inf_diff = b.binop(Op::And, b.binop(Op::And, b.icmp(ICmpPred::Eq, ex, mod.c_i64(0x7FF)),
                                              b.icmp(ICmpPred::Eq, ey, mod.c_i64(0x7FF))),
                             b.icmp(ICmpPred::Ne, sx, sy));
  ValueId ret_nan = b.binop(Op::Or, b.binop(Op::Or, b.icmp(ICmpPred::UGt, abs_a, mod.c_i64(kInf64)),
                                            b.icmp(ICmpPred::UGt, abs_b, mod.c_i64(kInf64))),
                            inf_diff);
  return b.select(ret_nan, mod.c_i64(kQNaN64), packed);
}

ValueId fp64_sub(Module &mod, Builder &b, ValueId a, ValueId bb) {
  return fp64_add(mod, b, a, fp64_neg(mod, b, bb));
}

ValueId fp64_mul(Module &mod, Builder &b, ValueId a, ValueId bb) {
  ValueId s = b.binop(Op::And, b.binop(Op::Xor, a, bb), mod.c_i64(kSignMask64));
  ValueId ea = b.binop(Op::And, b.binop(Op::LShr, a, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId eb = b.binop(Op::And, b.binop(Op::LShr, bb, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId az = b.icmp(ICmpPred::Eq, ea, mod.c_i64(0)), bz = b.icmp(ICmpPred::Eq, eb, mod.c_i64(0));
  ValueId aspec = b.icmp(ICmpPred::Eq, ea, mod.c_i64(0x7FF)), bspec = b.icmp(ICmpPred::Eq, eb, mod.c_i64(0x7FF));

  ValueId ma = b.binop(Op::Or, b.binop(Op::And, a, mod.c_i64(kMantMask64)), mod.c_i64(kImpBit64));
  ValueId mb = b.binop(Op::Or, b.binop(Op::And, bb, mod.c_i64(kMantMask64)), mod.c_i64(kImpBit64));
  ValueId mask26 = mod.c_i64(0x3FFFFFFll);
  ValueId ah = b.binop(Op::LShr, ma, mod.c_i64(26)), al = b.binop(Op::And, ma, mask26);
  ValueId bh = b.binop(Op::LShr, mb, mod.c_i64(26)), bl = b.binop(Op::And, mb, mask26);

  ValueId phh = b.binop(Op::Mul, ah, bh);
  ValueId pmid = b.binop(Op::Add, b.binop(Op::Mul, ah, bl), b.binop(Op::Mul, al, bh));
  ValueId pll = b.binop(Op::Mul, al, bl);
  ValueId t1 = b.binop(Op::Add, pmid, b.binop(Op::LShr, pll, mod.c_i64(26)));
  ValueId prod = b.binop(Op::Add, phh, b.binop(Op::LShr, t1, mod.c_i64(26)));

  ValueId hi_bit = b.icmp(ICmpPred::Ne, b.binop(Op::And, prod, mod.c_i64(kImpBit64 << 1)), mod.c_i64(0));
  ValueId e = b.binop(Op::Sub, b.binop(Op::Add, ea, eb), b.select(hi_bit, mod.c_i64(1022), mod.c_i64(1023)));
  ValueId pll_nz = b.icmp(ICmpPred::Ne, b.binop(Op::And, pll, mask26), mod.c_i64(0));
  ValueId g0 = b.icmp(ICmpPred::Ne, b.binop(Op::And, t1, mod.c_i64(1ll << 25)), mod.c_i64(0));
  ValueId st0 = b.binop(Op::Or, b.icmp(ICmpPred::Ne, b.binop(Op::And, t1, mod.c_i64(0x1FFFFFFll)), mod.c_i64(0)), pll_nz);
  ValueId inc0 = b.binop(Op::And, g0, b.binop(Op::Or, st0, b.icmp(ICmpPred::Ne, b.binop(Op::And, prod, mod.c_i64(1)), mod.c_i64(0))));
  ValueId g1 = b.icmp(ICmpPred::Ne, b.binop(Op::And, prod, mod.c_i64(1)), mod.c_i64(0));
  ValueId st1 = b.binop(Op::Or, b.icmp(ICmpPred::Ne, b.binop(Op::And, t1, mask26), mod.c_i64(0)), pll_nz);
  ValueId inc1 = b.binop(Op::And, g1, b.binop(Op::Or, st1, b.icmp(ICmpPred::Ne, b.binop(Op::And, prod, mod.c_i64(2)), mod.c_i64(0))));
  ValueId m = b.select(hi_bit, b.binop(Op::Add, b.binop(Op::LShr, prod, mod.c_i64(1)), b.cast(Op::ZExt, inc1, mod.ty_i64())),
                       b.binop(Op::Add, prod, b.cast(Op::ZExt, inc0, mod.ty_i64())));
  ValueId ov = b.icmp(ICmpPred::UGe, m, mod.c_i64(kImpBit64 << 1));
  m = b.select(ov, b.binop(Op::LShr, m, mod.c_i64(1)), m);
  e = b.select(ov, b.binop(Op::Add, e, mod.c_i64(1)), e);

  ValueId packed = b.binop(Op::Or, s, b.binop(Op::Or, b.binop(Op::Shl, e, mod.c_i64(52)),
                                              b.binop(Op::And, m, mod.c_i64(kMantMask64))));
  packed = b.select(b.icmp(ICmpPred::SLe, e, mod.c_i64(0)), s, packed);
  packed = b.select(b.icmp(ICmpPred::SGe, e, mod.c_i64(0x7FF)), b.binop(Op::Or, s, mod.c_i64(kInf64)), packed);
  packed = b.select(b.binop(Op::Or, az, bz), s, packed);
  packed = b.select(b.binop(Op::Or, aspec, bspec), b.binop(Op::Or, s, mod.c_i64(kInf64)), packed);
  ValueId ret_nan = b.binop(Op::Or, b.binop(Op::Or, fp64_is_nan(mod, b, a), fp64_is_nan(mod, b, bb)),
                            b.binop(Op::Or, b.binop(Op::And, aspec, bz), b.binop(Op::And, bspec, az)));
  return b.select(ret_nan, mod.c_i64(kQNaN64), packed);
}

ValueId fp64_div(Module &mod, Builder &b, ValueId a, ValueId bb) {
  ValueId s = b.binop(Op::And, b.binop(Op::Xor, a, bb), mod.c_i64(kSignMask64));
  ValueId ea = b.binop(Op::And, b.binop(Op::LShr, a, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId eb = b.binop(Op::And, b.binop(Op::LShr, bb, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId az = b.icmp(ICmpPred::Eq, ea, mod.c_i64(0)), bz = b.icmp(ICmpPred::Eq, eb, mod.c_i64(0));
  ValueId aspec = b.icmp(ICmpPred::Eq, ea, mod.c_i64(0x7FF)), bspec = b.icmp(ICmpPred::Eq, eb, mod.c_i64(0x7FF));

  /* Normalize both operands into [1.0, 2.0) so float32 reciprocal refinement never overflows/underflows. */
  ValueId exp_one = mod.c_i64(kOne64);
  ValueId an = b.binop(Op::Or, b.binop(Op::And, a, mod.c_i64(kMantMask64)), exp_one);
  ValueId bn = b.binop(Op::Or, b.binop(Op::And, bb, mod.c_i64(kMantMask64)), exp_one);
  ValueId fb = fp64_to_f32(mod, b, bn);

  ValueId q0 = fp64_from_f32(mod, b, b.binop(Op::FDiv, fp64_to_f32(mod, b, an), fb));
  ValueId r1 = fp64_sub(mod, b, an, fp64_mul(mod, b, bn, q0));
  ValueId q1 = fp64_add(mod, b, q0, fp64_from_f32(mod, b, b.binop(Op::FDiv, fp64_to_f32(mod, b, r1), fb)));
  ValueId r2 = fp64_sub(mod, b, an, fp64_mul(mod, b, bn, q1));
  ValueId q2 = fp64_add(mod, b, q1, fp64_from_f32(mod, b, b.binop(Op::FDiv, fp64_to_f32(mod, b, r2), fb)));

  ValueId eq = b.binop(Op::And, b.binop(Op::LShr, q2, mod.c_i64(52)), mod.c_i64(0x7FF));
  ValueId new_e = b.binop(Op::Sub, b.binop(Op::Add, eq, ea), eb);
  ValueId mant = b.binop(Op::And, q2, mod.c_i64(kMantMask64));
  ValueId packed = b.binop(Op::Or, s, b.binop(Op::Or, b.binop(Op::Shl, new_e, mod.c_i64(52)), mant));
  packed = b.select(b.icmp(ICmpPred::SLe, new_e, mod.c_i64(0)), s, packed);
  packed = b.select(b.icmp(ICmpPred::SGe, new_e, mod.c_i64(0x7FF)), b.binop(Op::Or, s, mod.c_i64(kInf64)), packed);
  packed = b.select(b.binop(Op::Or, az, bspec), s, packed);
  packed = b.select(b.binop(Op::Or, aspec, bz), b.binop(Op::Or, s, mod.c_i64(kInf64)), packed);
  ValueId ret_nan = b.binop(Op::Or, b.binop(Op::Or, fp64_is_nan(mod, b, a), fp64_is_nan(mod, b, bb)),
                            b.binop(Op::Or, b.binop(Op::And, az, bz), b.binop(Op::And, aspec, bspec)));
  return b.select(ret_nan, mod.c_i64(kQNaN64), packed);
}

ValueId fp64_cmp(Module &mod, Builder &b, FCmpPred pred, ValueId a, ValueId bb) {
  ValueId abs_a = b.binop(Op::And, a, mod.c_i64(kAbsMask64));
  ValueId abs_b = b.binop(Op::And, bb, mod.c_i64(kAbsMask64));
  ValueId is_nan = b.binop(Op::Or, b.icmp(ICmpPred::UGt, abs_a, mod.c_i64(kInf64)),
                           b.icmp(ICmpPred::UGt, abs_b, mod.c_i64(kInf64)));
  auto to_key = [&](ValueId x, ValueId ax) -> ValueId {
    ValueId neg = b.icmp(ICmpPred::SLt, x, mod.c_i64(0));
    ValueId k = b.select(neg, b.binop(Op::Sub, mod.c_i64(kSignMask64), x), x);
    return b.select(b.icmp(ICmpPred::Eq, ax, mod.c_i64(0)), mod.c_i64(0), k);
  };
  ICmpPred ip = ICmpPred::Eq;
  bool unordered = false;
  for (const Fp64CmpSpec &sp : kFp64CmpTable) {
    if (sp.fpred == pred) { ip = sp.ipred; unordered = sp.unordered; break; }
  }
  ValueId c = b.icmp(ip, to_key(a, abs_a), to_key(bb, abs_b));
  return unordered ? b.binop(Op::Or, is_nan, c) : b.binop(Op::And, b.binop(Op::Xor, is_nan, mod.c_i1(true)), c);
}

ValueId fp64_sign(Module &mod, Builder &b, ValueId x) {
  ValueId z = mod.c_i64(0);
  ValueId neg1 = mod.c_i64(static_cast<int64_t>(0xBFF0000000000000ull));
  return b.select(fp64_cmp(mod, b, FCmpPred::OGt, x, z), mod.c_i64(kOne64),
                  b.select(fp64_cmp(mod, b, FCmpPred::OLt, x, z), neg1, z));
}

ValueId fp64_min(Module &mod, Builder &b, ValueId a, ValueId bb) {
  ValueId pick_a = b.binop(Op::Or, fp64_is_nan(mod, b, bb), fp64_cmp(mod, b, FCmpPred::OLt, a, bb));
  ValueId res = b.select(pick_a, a, bb);
  ValueId both_z = b.icmp(ICmpPred::Eq, b.binop(Op::And, b.binop(Op::Or, a, bb), mod.c_i64(kAbsMask64)), mod.c_i64(0));
  return b.select(both_z, b.binop(Op::Or, a, bb), res);
}

ValueId fp64_max(Module &mod, Builder &b, ValueId a, ValueId bb) {
  ValueId pick_a = b.binop(Op::Or, fp64_is_nan(mod, b, bb), fp64_cmp(mod, b, FCmpPred::OGt, a, bb));
  ValueId res = b.select(pick_a, a, bb);
  ValueId both_z = b.icmp(ICmpPred::Eq, b.binop(Op::And, b.binop(Op::Or, a, bb), mod.c_i64(kAbsMask64)), mod.c_i64(0));
  return b.select(both_z, b.binop(Op::And, a, bb), res);
}

ValueId fp64_clamp(Module &mod, Builder &b, uint32_t lanes, ValueId x, ValueId lo, ValueId hi) {
  return fp64_apply_binary(mod, b, lanes, fp64_apply_binary(mod, b, lanes, x, lo, fp64_max), hi, fp64_min);
}

ValueId fp64_mix(Module &mod, Builder &b, uint32_t lanes, ValueId x, ValueId y, ValueId a) {
  ValueId diff = fp64_apply_binary(mod, b, lanes, y, x, fp64_sub);
  return fp64_apply_binary(mod, b, lanes, x, fp64_apply_binary(mod, b, lanes, diff, a, fp64_mul), fp64_add);
}

ValueId fp64_step(Module &mod, Builder &b, uint32_t lanes, ValueId edge, ValueId x) {
  return b.select(fp64_apply_cmp(mod, b, lanes, FCmpPred::OLt, x, edge),
                  mod.c_zero(mod.value_type(x)), fp64_splat(mod, b, lanes, mod.c_i64(kOne64)));
}

ValueId fp64_fma(Module &mod, Builder &b, uint32_t lanes, ValueId a, ValueId bb, ValueId c) {
  return fp64_apply_binary(mod, b, lanes, fp64_apply_binary(mod, b, lanes, a, bb, fp64_mul), c, fp64_add);
}

ValueId fp64_scale_deg_rad(Module &mod, Builder &b, uint32_t lanes, ValueId x, bool to_deg) {
  int64_t k = to_deg ? 0x404CA5DC1A63C1F8ll : 0x3F91DF46A2529D39ll;
  return fp64_apply_binary(mod, b, lanes, x, fp64_splat(mod, b, lanes, mod.c_i64(k)), fp64_mul);
}

ValueId fp64_pack_double2x32(Module &mod, Builder &b, ValueId v2) {
  ValueId lo = b.cast(Op::ZExt, b.extract_elt(v2, 0u), mod.ty_i64());
  ValueId hi = b.cast(Op::ZExt, b.extract_elt(v2, 1u), mod.ty_i64());
  return b.binop(Op::Or, lo, b.binop(Op::Shl, hi, mod.c_i64(32)));
}

ValueId fp64_trunc(Module &mod, Builder &b, ValueId x) {
  ValueId e = b.binop(Op::Sub, b.binop(Op::And, b.binop(Op::LShr, x, mod.c_i64(52)), mod.c_i64(0x7FF)), mod.c_i64(1023));
  ValueId lt0 = b.icmp(ICmpPred::SLt, e, mod.c_i64(0));
  ValueId ge52 = b.icmp(ICmpPred::SGe, e, mod.c_i64(52));
  ValueId sh = b.select(b.binop(Op::Or, lt0, ge52), mod.c_i64(0), b.binop(Op::Sub, mod.c_i64(52), e));
  ValueId fmask = b.binop(Op::Sub, b.binop(Op::Shl, mod.c_i64(1), sh), mod.c_i64(1));
  ValueId tr = b.binop(Op::And, x, b.binop(Op::Xor, fmask, mod.c_i64(-1)));
  return b.select(ge52, x, b.select(lt0, b.binop(Op::And, x, mod.c_i64(kSignMask64)), tr));
}

ValueId fp64_floor(Module &mod, Builder &b, ValueId x) {
  ValueId t = fp64_trunc(mod, b, x);
  ValueId need = b.binop(Op::And, b.icmp(ICmpPred::SLt, x, mod.c_i64(0)), b.icmp(ICmpPred::Ne, x, t));
  return b.select(need, fp64_sub(mod, b, t, mod.c_i64(kOne64)), t);
}

ValueId fp64_ceil(Module &mod, Builder &b, ValueId x) {
  ValueId t = fp64_trunc(mod, b, x);
  ValueId need = b.binop(Op::And, b.icmp(ICmpPred::SGe, x, mod.c_i64(0)), b.icmp(ICmpPred::Ne, x, t));
  return b.select(need, fp64_add(mod, b, t, mod.c_i64(kOne64)), t);
}

ValueId fp64_round_even(Module &mod, Builder &b, ValueId x) {
  ValueId s = b.binop(Op::And, x, mod.c_i64(kSignMask64));
  ValueId e = b.binop(Op::Sub, b.binop(Op::And, b.binop(Op::LShr, x, mod.c_i64(52)), mod.c_i64(0x7FF)), mod.c_i64(1023));
  ValueId ge52 = b.icmp(ICmpPred::SGe, e, mod.c_i64(52));
  ValueId lt_m1 = b.icmp(ICmpPred::SLt, e, mod.c_i64(-1));
  ValueId is_m1 = b.icmp(ICmpPred::Eq, e, mod.c_i64(-1));
  ValueId gt_half = b.icmp(ICmpPred::Ne, b.binop(Op::And, x, mod.c_i64(kMantMask64)), mod.c_i64(0));
  ValueId r_m1 = b.select(gt_half, b.binop(Op::Or, s, mod.c_i64(kOne64)), s);

  ValueId in_mid = b.binop(Op::And, b.icmp(ICmpPred::SGe, e, mod.c_i64(0)), b.icmp(ICmpPred::SLt, e, mod.c_i64(52)));
  ValueId sh = b.select(in_mid, b.binop(Op::Sub, mod.c_i64(52), e), mod.c_i64(1));
  ValueId step = b.binop(Op::Shl, mod.c_i64(1), sh);
  ValueId fmask = b.binop(Op::Sub, step, mod.c_i64(1));
  ValueId frac = b.binop(Op::And, x, fmask);
  ValueId half = b.binop(Op::Shl, mod.c_i64(1), b.binop(Op::Sub, sh, mod.c_i64(1)));
  ValueId odd_int = b.select(b.icmp(ICmpPred::Eq, e, mod.c_i64(0)), mod.c_i1(true),
                             b.icmp(ICmpPred::Ne, b.binop(Op::And, x, step), mod.c_i64(0)));
  ValueId inc = b.binop(Op::Or, b.icmp(ICmpPred::UGt, frac, half),
                        b.binop(Op::And, b.icmp(ICmpPred::Eq, frac, half), odd_int));
  ValueId tr = b.binop(Op::And, x, b.binop(Op::Xor, fmask, mod.c_i64(-1)));
  ValueId r_mid = b.select(inc, b.binop(Op::Add, tr, step), tr);
  return b.select(ge52, x, b.select(lt_m1, s, b.select(is_m1, r_m1, r_mid)));
}

ValueId fp64_fract(Module &mod, Builder &b, ValueId x) {
  return fp64_sub(mod, b, x, fp64_floor(mod, b, x));
}

ValueId fp64_fmod(Module &mod, Builder &b, ValueId a, ValueId bb) {
  return fp64_sub(mod, b, a, fp64_mul(mod, b, bb, fp64_floor(mod, b, fp64_div(mod, b, a, bb))));
}

ValueId fp64_frem(Module &mod, Builder &b, ValueId a, ValueId bb) {
  return fp64_sub(mod, b, a, fp64_mul(mod, b, bb, fp64_trunc(mod, b, fp64_div(mod, b, a, bb))));
}

ValueId fp64_sqrt(Module &mod, Builder &b, ValueId x) {
  ValueId abs_x = b.binop(Op::And, x, mod.c_i64(kAbsMask64));
  ValueId e = b.binop(Op::LShr, abs_x, mod.c_i64(52));
  ValueId is_z = b.icmp(ICmpPred::Eq, e, mod.c_i64(0));
  ValueId is_neg = b.icmp(ICmpPred::SLt, x, mod.c_i64(0));
  ValueId is_pos_inf = b.icmp(ICmpPred::Eq, x, mod.c_i64(kInf64));
  ValueId is_nan = b.binop(Op::Or, b.icmp(ICmpPred::UGt, abs_x, mod.c_i64(kInf64)),
                           b.binop(Op::And, is_neg, b.binop(Op::Xor, is_z, mod.c_i1(true))));

  /* Scale x = 2^(2k) * xn with xn in [1.0, 4.0) for overflow-free Newton-Raphson. */
  ValueId eu = b.binop(Op::Sub, e, mod.c_i64(1023));
  ValueId odd = b.binop(Op::And, eu, mod.c_i64(1));
  ValueId k = b.binop(Op::AShr, b.binop(Op::Sub, eu, odd), mod.c_i64(1));
  ValueId xn = b.binop(Op::Or, b.binop(Op::Shl, b.binop(Op::Add, mod.c_i64(1023), odd), mod.c_i64(52)),
                       b.binop(Op::And, x, mod.c_i64(kMantMask64)));
  ValueId y0 = fp64_from_f32(mod, b, b.air_unary("air.sqrt.f32", fp64_to_f32(mod, b, xn), false));
  ValueId s1 = fp64_add(mod, b, y0, fp64_div(mod, b, xn, y0));
  ValueId y1 = b.binop(Op::Sub, s1, mod.c_i64(1ll << 52));
  ValueId s2 = fp64_add(mod, b, y1, fp64_div(mod, b, xn, y1));
  ValueId y2 = b.binop(Op::Sub, s2, mod.c_i64(1ll << 52));
  ValueId res = b.binop(Op::Add, y2, b.binop(Op::Shl, k, mod.c_i64(52)));

  res = b.select(is_z, b.binop(Op::And, x, mod.c_i64(kSignMask64)), res);
  res = b.select(is_pos_inf, mod.c_i64(kInf64), res);
  return b.select(is_nan, mod.c_i64(kQNaN64), res);
}

ValueId fp64_rsqrt(Module &mod, Builder &b, ValueId x) {
  return fp64_div(mod, b, mod.c_i64(kOne64), fp64_sqrt(mod, b, x));
}

std::pair<ValueId, ValueId> fp64_modf(Module &mod, Builder &b, uint32_t lanes, ValueId x) {
  if (lanes <= 1u) return fp64_modf_scalar(mod, b, x);
  TypeId vt = mod.value_type(x);
  ValueId fv = mod.c_undef(vt), iv = mod.c_undef(vt);
  for (uint32_t l = 0u; l < lanes; l++) {
    auto [fl, il] = fp64_modf_scalar(mod, b, b.extract_elt(x, l));
    fv = b.insert_elt(fv, fl, l);
    iv = b.insert_elt(iv, il, l);
  }
  return {fv, iv};
}

std::pair<ValueId, ValueId> fp64_frexp(Module &mod, Builder &b, uint32_t lanes, ValueId x, TypeId exp_ty) {
  if (lanes <= 1u) {
    auto [sf, ef] = fp64_frexp_scalar(mod, b, x);
    return {sf, b.coerce_int(ef, exp_ty, true)};
  }
  TypeId sig_ty = mod.value_type(x);
  TypeId exp_elem = mod.types[exp_ty.id].elem;
  ValueId sv = mod.c_undef(sig_ty), ev = mod.c_undef(exp_ty);
  for (uint32_t l = 0u; l < lanes; l++) {
    auto [sl, el] = fp64_frexp_scalar(mod, b, b.extract_elt(x, l));
    sv = b.insert_elt(sv, sl, l);
    ev = b.insert_elt(ev, b.coerce_int(el, exp_elem, true), l);
  }
  return {sv, ev};
}

ValueId fp64_ldexp(Module &mod, Builder &b, uint32_t lanes, ValueId x, ValueId exp_v) {
  if (lanes <= 1u) return fp64_ldexp_scalar(mod, b, x, b.coerce_int(exp_v, mod.ty_i64(), true));
  ValueId out = mod.c_undef(mod.value_type(x));
  for (uint32_t l = 0u; l < lanes; l++) {
    ValueId el = b.coerce_int(b.extract_elt(exp_v, l), mod.ty_i64(), true);
    out = b.insert_elt(out, fp64_ldexp_scalar(mod, b, b.extract_elt(x, l), el), l);
  }
  return out;
}

ValueId fp64_apply_unary(Module &mod, Builder &b, uint32_t lanes, ValueId x,
                         ValueId (*fn)(Module &, Builder &, ValueId)) {
  if (lanes <= 1u) return fn(mod, b, x);
  ValueId first = fn(mod, b, b.extract_elt(x, 0u));
  TypeId vt = mod.ty_vec(mod.value_type(first), lanes);
  ValueId out = b.insert_elt(mod.c_undef(vt), first, 0u);
  for (uint32_t l = 1u; l < lanes; l++) out = b.insert_elt(out, fn(mod, b, b.extract_elt(x, l)), l);
  return out;
}

ValueId fp64_apply_binary(Module &mod, Builder &b, uint32_t lanes, ValueId a, ValueId bb,
                          ValueId (*fn)(Module &, Builder &, ValueId, ValueId)) {
  if (lanes <= 1u) return fn(mod, b, a, bb);
  ValueId first = fn(mod, b, b.extract_elt(a, 0u), b.extract_elt(bb, 0u));
  TypeId vt = mod.ty_vec(mod.value_type(first), lanes);
  ValueId out = b.insert_elt(mod.c_undef(vt), first, 0u);
  for (uint32_t l = 1u; l < lanes; l++) {
    out = b.insert_elt(out, fn(mod, b, b.extract_elt(a, l), b.extract_elt(bb, l)), l);
  }
  return out;
}

ValueId fp64_apply_cmp(Module &mod, Builder &b, uint32_t lanes, FCmpPred pred, ValueId a, ValueId bb) {
  if (lanes <= 1u) return fp64_cmp(mod, b, pred, a, bb);
  TypeId vt = mod.ty_vec(mod.ty_i1(), lanes);
  ValueId out = mod.c_undef(vt);
  for (uint32_t l = 0u; l < lanes; l++) {
    out = b.insert_elt(out, fp64_cmp(mod, b, pred, b.extract_elt(a, l), b.extract_elt(bb, l)), l);
  }
  return out;
}

ValueId fp64_dot(Module &mod, Builder &b, uint32_t lanes, ValueId a, ValueId bb) {
  if (lanes <= 1u) return fp64_mul(mod, b, a, bb);
  ValueId acc = fp64_mul(mod, b, b.extract_elt(a, 0u), b.extract_elt(bb, 0u));
  for (uint32_t l = 1u; l < lanes; l++) {
    acc = fp64_add(mod, b, acc, fp64_mul(mod, b, b.extract_elt(a, l), b.extract_elt(bb, l)));
  }
  return acc;
}

ValueId fp64_smoothstep(Module &mod, Builder &b, uint32_t lanes, ValueId e0, ValueId e1, ValueId x) {
  ValueId zero = fp64_splat(mod, b, lanes, mod.c_i64(0));
  ValueId one = fp64_splat(mod, b, lanes, mod.c_i64(kOne64));
  ValueId two = fp64_splat(mod, b, lanes, mod.c_i64(kTwo64));
  ValueId three = fp64_splat(mod, b, lanes, mod.c_i64(kThree64));
  ValueId raw = fp64_apply_binary(mod, b, lanes, fp64_apply_binary(mod, b, lanes, x, e0, fp64_sub),
                                  fp64_apply_binary(mod, b, lanes, e1, e0, fp64_sub), fp64_div);
  ValueId t = fp64_apply_binary(mod, b, lanes, fp64_apply_binary(mod, b, lanes, raw, zero, fp64_max), one, fp64_min);
  ValueId t2 = fp64_apply_binary(mod, b, lanes, t, t, fp64_mul);
  ValueId f = fp64_apply_binary(mod, b, lanes, three, fp64_apply_binary(mod, b, lanes, two, t, fp64_mul), fp64_sub);
  return fp64_apply_binary(mod, b, lanes, t2, f, fp64_mul);
}

ValueId fp64_length(Module &mod, Builder &b, uint32_t lanes, ValueId x) {
  if (lanes <= 1u) return fp64_abs(mod, b, x);
  return fp64_sqrt(mod, b, fp64_dot(mod, b, lanes, x, x));
}

ValueId fp64_distance(Module &mod, Builder &b, uint32_t lanes, ValueId p0, ValueId p1) {
  return fp64_length(mod, b, lanes, fp64_apply_binary(mod, b, lanes, p0, p1, fp64_sub));
}

ValueId fp64_cross(Module &mod, Builder &b, ValueId x, ValueId y) {
  ValueId x0 = b.extract_elt(x, 0u), x1 = b.extract_elt(x, 1u), x2 = b.extract_elt(x, 2u);
  ValueId y0 = b.extract_elt(y, 0u), y1 = b.extract_elt(y, 1u), y2 = b.extract_elt(y, 2u);
  ValueId r = mod.c_undef(mod.ty_vec(mod.ty_i64(), 3u));
  r = b.insert_elt(r, fp64_sub(mod, b, fp64_mul(mod, b, x1, y2), fp64_mul(mod, b, x2, y1)), 0u);
  r = b.insert_elt(r, fp64_sub(mod, b, fp64_mul(mod, b, x2, y0), fp64_mul(mod, b, x0, y2)), 1u);
  return b.insert_elt(r, fp64_sub(mod, b, fp64_mul(mod, b, x0, y1), fp64_mul(mod, b, x1, y0)), 2u);
}

ValueId fp64_normalize(Module &mod, Builder &b, uint32_t lanes, ValueId x) {
  if (lanes <= 1u) return fp64_div(mod, b, x, fp64_abs(mod, b, x));
  ValueId inv = fp64_rsqrt(mod, b, fp64_dot(mod, b, lanes, x, x));
  return fp64_apply_binary(mod, b, lanes, x, fp64_splat(mod, b, lanes, inv), fp64_mul);
}

ValueId fp64_faceforward(Module &mod, Builder &b, uint32_t lanes, ValueId n, ValueId i, ValueId nref) {
  ValueId dp = fp64_dot(mod, b, lanes, nref, i);
  ValueId neg_n = fp64_apply_unary(mod, b, lanes, n, fp64_neg);
  return b.select(fp64_cmp(mod, b, FCmpPred::OLt, dp, mod.c_i64(0)), n, neg_n);
}

ValueId fp64_reflect(Module &mod, Builder &b, uint32_t lanes, ValueId i, ValueId n) {
  ValueId sc = fp64_mul(mod, b, mod.c_i64(kTwo64), fp64_dot(mod, b, lanes, n, i));
  ValueId term = fp64_apply_binary(mod, b, lanes, fp64_splat(mod, b, lanes, sc), n, fp64_mul);
  return fp64_apply_binary(mod, b, lanes, i, term, fp64_sub);
}

ValueId fp64_refract(Module &mod, Builder &b, uint32_t lanes, ValueId i, ValueId n, ValueId eta) {
  ValueId dp = fp64_dot(mod, b, lanes, n, i);
  ValueId one = mod.c_i64(kOne64), zero = mod.c_i64(0);
  ValueId k = fp64_sub(mod, b, one, fp64_mul(mod, b, fp64_mul(mod, b, eta, eta),
                                             fp64_sub(mod, b, one, fp64_mul(mod, b, dp, dp))));
  ValueId sn = fp64_add(mod, b, fp64_mul(mod, b, eta, dp), fp64_sqrt(mod, b, fp64_max(mod, b, k, zero)));
  ValueId raw = fp64_apply_binary(mod, b, lanes,
                                  fp64_apply_binary(mod, b, lanes, fp64_splat(mod, b, lanes, eta), i, fp64_mul),
                                  fp64_apply_binary(mod, b, lanes, fp64_splat(mod, b, lanes, sn), n, fp64_mul),
                                  fp64_sub);
  return b.select(fp64_cmp(mod, b, FCmpPred::OLt, k, zero), mod.c_zero(mod.value_type(i)), raw);
}

ValueId fp64_mat_det(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cols) {
  uint32_t n = static_cast<uint32_t>(cols.size());
  if (n < 2u || n > 4u) return {};
  ValueId acc{};
  for (uint32_t col = 0u; col < n; col++) {
    ValueId term = fp64_mul(mod, b, b.extract_elt(cols[col], 0u), fp64_mat_cofactor(mod, b, cols, n, col, 0u));
    acc = (col == 0u) ? term : fp64_add(mod, b, acc, term);
  }
  return acc;
}

bool fp64_mat_inv(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cols, bs_mem::Vec<ValueId> &out_cols) {
  uint32_t n = static_cast<uint32_t>(cols.size());
  if (n < 2u || n > 4u) return false;
  ValueId det = fp64_mat_det(mod, b, cols);
  if (!det.valid()) return false;
  ValueId inv_det = fp64_div(mod, b, mod.c_i64(kOne64), det);
  ValueId inv_v = fp64_splat(mod, b, n, inv_det);
  TypeId col_ty = mod.value_type(cols[0]);
  out_cols.resize(n);
  for (uint32_t col = 0u; col < n; col++) {
    ValueId adj = mod.c_undef(col_ty);
    for (uint32_t row = 0u; row < n; row++) {
      adj = b.insert_elt(adj, fp64_mat_cofactor(mod, b, cols, n, row, col), row);
    }
    out_cols[col] = fp64_apply_binary(mod, b, n, adj, inv_v, fp64_mul);
  }
  return true;
}

ValueId emit_f32_to_f16_rtz(Module &mod, Builder &b, ValueId x) {
  const Type &xt = mod.types[mod.value_type(x).id];
  const uint32_t vc = (xt.kind == TypeKind::Vector) ? xt.bits_or_count : 0u;
  TypeId i32_ty = (vc >= 2u) ? mod.ty_vec(mod.ty_i32(), vc) : mod.ty_i32();
  TypeId i16_ty = (vc >= 2u) ? mod.ty_vec(mod.ty_i16(), vc) : mod.ty_i16();
  TypeId h_ty   = (vc >= 2u) ? mod.ty_vec(mod.ty_half(), vc) : mod.ty_half();
  auto c32 = [&](int64_t v) {
    ValueId sc = mod.c_i32(static_cast<int32_t>(v));
    if (vc < 2u) return sc;
    ValueId vec = mod.c_undef(i32_ty);
    for (uint32_t l = 0u; l < vc; l++) vec = b.insert_elt(vec, sc, l);
    return vec;
  };
  ValueId u      = b.cast(Op::BitCast, x, i32_ty);
  ValueId sign16 = b.binop(Op::And, b.binop(Op::LShr, u, c32(16)), c32(0x8000));
  ValueId abs_u  = b.binop(Op::And, u, c32(0x7FFFFFFF));
  ValueId exp32  = b.binop(Op::LShr, abs_u, c32(23));
  ValueId sig    = b.binop(Op::Or, b.binop(Op::And, abs_u, c32(0x007FFFFF)), c32(0x00800000));
  ValueId is_sub = b.binop(Op::And, b.icmp(ICmpPred::UGe, abs_u, c32(0x33800000)),
                           b.icmp(ICmpPred::ULt, abs_u, c32(0x38800000)));
  ValueId sub_sh = b.select(is_sub, b.binop(Op::Sub, c32(126), exp32), c32(0));
  ValueId sub_v  = b.select(is_sub, b.binop(Op::LShr, sig, sub_sh), c32(0));
  ValueId norm_v = b.binop(Op::LShr, b.binop(Op::Sub, abs_u, c32(0x38000000)), c32(13));
  ValueId mag    = b.select(b.icmp(ICmpPred::ULt, abs_u, c32(0x38800000)), sub_v, norm_v);
  mag = b.select(b.icmp(ICmpPred::UGe, abs_u, c32(0x47800000)), c32(0x7BFF), mag);
  mag = b.select(b.icmp(ICmpPred::Eq,  abs_u, c32(0x7F800000)), c32(0x7C00), mag);
  ValueId nan_v  = b.binop(Op::Or, c32(0x7E00), b.binop(Op::And, b.binop(Op::LShr, abs_u, c32(13)), c32(0x03FF)));
  mag = b.select(b.icmp(ICmpPred::UGt, abs_u, c32(0x7F800000)), nan_v, mag);
  ValueId h16 = b.cast(Op::Trunc, b.binop(Op::Or, sign16, mag), i16_ty);
  return b.cast(Op::BitCast, h16, h_ty);
}

}  // namespace forge_air
