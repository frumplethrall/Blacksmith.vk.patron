/*
 * Blacksmith/smelter/src/smelter_spv_fp64.hpp
 * 53-bit IEEE-754 Software FP64 lowering onto Apple Silicon AIR i64 registers.
 * Enables SPIR-V Capability Float64 on Apple GPUs (which lack native FP64 ALUs).
 */
#ifndef P_VK_KIT_SPIRV_FP64_HPP
#define P_VK_KIT_SPIRV_FP64_HPP

#include "bs_smelter_ops_cpp.hpp"
#include <utility>

namespace forge_air {

using namespace bs::mir;

ValueId fp64_neg(Module &mod, Builder &b, ValueId a);
ValueId fp64_abs(Module &mod, Builder &b, ValueId a);
ValueId fp64_from_f32(Module &mod, Builder &b, ValueId f32);
ValueId fp64_to_f32(Module &mod, Builder &b, ValueId u64);
ValueId fp64_to_f16_rte(Module &mod, Builder &b, ValueId u64);
ValueId fp64_to_f16_rtz(Module &mod, Builder &b, ValueId u64);
ValueId fp64_from_u64(Module &mod, Builder &b, ValueId u64);
ValueId fp64_from_i64(Module &mod, Builder &b, ValueId s64);
ValueId fp64_to_u64(Module &mod, Builder &b, ValueId u64);
ValueId fp64_to_i64(Module &mod, Builder &b, ValueId u64);
ValueId fp64_add(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_sub(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_mul(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_div(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_cmp(Module &mod, Builder &b, FCmpPred pred, ValueId a, ValueId bb);

/* NaN-safe IEEE-754 min/max, sign, clamp/mix/step/fma, rounding, roots, and decompose/compose. */
ValueId fp64_sign(Module &mod, Builder &b, ValueId x);
ValueId fp64_min(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_max(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_clamp(Module &mod, Builder &b, uint32_t lanes, ValueId x, ValueId lo, ValueId hi);
ValueId fp64_mix(Module &mod, Builder &b, uint32_t lanes, ValueId x, ValueId y, ValueId a);
ValueId fp64_step(Module &mod, Builder &b, uint32_t lanes, ValueId edge, ValueId x);
ValueId fp64_fma(Module &mod, Builder &b, uint32_t lanes, ValueId a, ValueId bb, ValueId c);
ValueId fp64_scale_deg_rad(Module &mod, Builder &b, uint32_t lanes, ValueId x, bool to_deg);
ValueId fp64_pack_double2x32(Module &mod, Builder &b, ValueId v2);
ValueId fp64_trunc(Module &mod, Builder &b, ValueId x);
ValueId fp64_floor(Module &mod, Builder &b, ValueId x);
ValueId fp64_ceil(Module &mod, Builder &b, ValueId x);
ValueId fp64_round_even(Module &mod, Builder &b, ValueId x);
ValueId fp64_fract(Module &mod, Builder &b, ValueId x);
ValueId fp64_fmod(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_frem(Module &mod, Builder &b, ValueId a, ValueId bb);
ValueId fp64_sqrt(Module &mod, Builder &b, ValueId x);
ValueId fp64_rsqrt(Module &mod, Builder &b, ValueId x);

std::pair<ValueId, ValueId> fp64_modf(Module &mod, Builder &b, uint32_t lanes, ValueId x);
std::pair<ValueId, ValueId> fp64_frexp(Module &mod, Builder &b, uint32_t lanes, ValueId x, TypeId exp_ty);
ValueId fp64_ldexp(Module &mod, Builder &b, uint32_t lanes, ValueId x, ValueId exp_v);

/* Vector-aware helpers: apply scalar fp64 ops lane-wise when lanes > 1. */
ValueId fp64_apply_unary(Module &mod, Builder &b, uint32_t lanes, ValueId x,
                         ValueId (*fn)(Module &, Builder &, ValueId));
ValueId fp64_apply_binary(Module &mod, Builder &b, uint32_t lanes, ValueId a, ValueId bb,
                          ValueId (*fn)(Module &, Builder &, ValueId, ValueId));
ValueId fp64_apply_cmp(Module &mod, Builder &b, uint32_t lanes, FCmpPred pred, ValueId a, ValueId bb);

/* Vector/geometric and 2x2..4x4 matrix FP64 operations. */
ValueId fp64_dot(Module &mod, Builder &b, uint32_t lanes, ValueId a, ValueId bb);
ValueId fp64_smoothstep(Module &mod, Builder &b, uint32_t lanes, ValueId e0, ValueId e1, ValueId x);
ValueId fp64_length(Module &mod, Builder &b, uint32_t lanes, ValueId x);
ValueId fp64_distance(Module &mod, Builder &b, uint32_t lanes, ValueId p0, ValueId p1);
ValueId fp64_cross(Module &mod, Builder &b, ValueId x, ValueId y);
ValueId fp64_normalize(Module &mod, Builder &b, uint32_t lanes, ValueId x);
ValueId fp64_faceforward(Module &mod, Builder &b, uint32_t lanes, ValueId n, ValueId i, ValueId nref);
ValueId fp64_reflect(Module &mod, Builder &b, uint32_t lanes, ValueId i, ValueId n);
ValueId fp64_refract(Module &mod, Builder &b, uint32_t lanes, ValueId i, ValueId n, ValueId eta);
ValueId fp64_mat_det(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cols);
bool    fp64_mat_inv(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &cols, bs_mem::Vec<ValueId> &out_cols);

/* Branchless IEEE-754 binary32 -> binary16 Round-Toward-Zero (SPIR-V FPRoundingMode RTZ). */
ValueId emit_f32_to_f16_rtz(Module &mod, Builder &b, ValueId x);

}  // namespace forge_air

#endif
