/*
 * Blacksmith/smelter/src/smelter_spv_parse.cpp
 * Layer 1a: SPIR-V module parser, layout/size calculator, and constant materialization.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include <bit>

namespace forge_air {

namespace {

constexpr uint32_t kSpvAluBase  = OpConvertFToU; /* 109 */
constexpr size_t   kSpvAluCount = (OpNot - OpConvertFToU) + 1u; /* 92: 109..200 */

#define ALU_NONE(op) { (uint16_t)(op), SpvAluKind::None, Op::RetVoid, 0u, 0u, 0u }

constexpr SpvAluEntry kSpvAluTable[kSpvAluCount] = {
  /* 109 */ { OpConvertFToU,            SpvAluKind::CastDirect,   Op::FPToUI,  0u,                      kSpvAluDeferredSpec,                       0u },
  /* 110 */ { OpConvertFToS,            SpvAluKind::CastDirect,   Op::FPToSI,  0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 111 */ { OpConvertSToF,            SpvAluKind::CastDirect,   Op::SIToFP,  0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 112 */ { OpConvertUToF,            SpvAluKind::CastDirect,   Op::UIToFP,  0u,                      kSpvAluDeferredSpec,                       0u },
  /* 113 */ { OpUConvert,               SpvAluKind::CastIntWidth, Op::ZExt,    0u,                      kSpvAluDeferredSpec,                       0u },
  /* 114 */ { OpSConvert,               SpvAluKind::CastIntWidth, Op::SExt,    0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 115 */ { OpFConvert,               SpvAluKind::CastFltWidth, Op::FPExt,   0u,                      kSpvAluDeferredSpec,                       0u },
  /* 116 */ ALU_NONE(116u),
  /* 117 */ ALU_NONE(117u),
  /* 118 */ ALU_NONE(118u),
  /* 119 */ ALU_NONE(119u),
  /* 120 */ ALU_NONE(120u),
  /* 121 */ ALU_NONE(121u),
  /* 122 */ ALU_NONE(122u),
  /* 123 */ ALU_NONE(123u),
  /* 124 */ { OpBitcast,                SpvAluKind::CastDirect,   Op::BitCast, 0u,                      kSpvAluDeferredSpec,                       0u },
  /* 125 */ ALU_NONE(125u),
  /* 126 */ { OpSNegate,                SpvAluKind::Unary,        Op::Sub,     0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 127 */ { OpFNegate,                SpvAluKind::Unary,        Op::FSub,    0u,                      kSpvAluDeferredSpec,                       1u },
  /* 128 */ { OpIAdd,                   SpvAluKind::IntBinop,     Op::Add,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 129 */ { OpFAdd,                   SpvAluKind::FltBinop,     Op::FAdd,    0u,                      kSpvAluFp64Arith | kSpvAluDeferredSpec,    0u },
  /* 130 */ { OpISub,                   SpvAluKind::IntBinop,     Op::Sub,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 131 */ { OpFSub,                   SpvAluKind::FltBinop,     Op::FSub,    0u,                      kSpvAluFp64Arith | kSpvAluDeferredSpec,    1u },
  /* 132 */ { OpIMul,                   SpvAluKind::IntBinop,     Op::Mul,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 133 */ { OpFMul,                   SpvAluKind::FltBinop,     Op::FMul,    0u,                      kSpvAluFp64Arith | kSpvAluDeferredSpec,    2u },
  /* 134 */ { OpUDiv,                   SpvAluKind::IntBinop,     Op::UDiv,    0u,                      kSpvAluDeferredSpec,                       0u },
  /* 135 */ { OpSDiv,                   SpvAluKind::IntBinop,     Op::SDiv,    0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 136 */ { OpFDiv,                   SpvAluKind::FltBinop,     Op::FDiv,    0u,                      kSpvAluFp64Arith | kSpvAluDeferredSpec,    3u },
  /* 137 */ { OpUMod,                   SpvAluKind::IntBinop,     Op::URem,    0u,                      kSpvAluDeferredSpec,                       0u },
  /* 138 */ { OpSRem,                   SpvAluKind::IntBinop,     Op::SRem,    0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 139 */ { OpSMod,                   SpvAluKind::IntBinop,     Op::SRem,    0u,                      kSpvAluSigned | kSpvAluSMod | kSpvAluDeferredSpec, 0u },
  /* 140 */ { OpFRem,                   SpvAluKind::FltBinop,     Op::FRem,    0u,                      kSpvAluFp64Arith | kSpvAluDeferredSpec,    4u },
  /* 141 */ ALU_NONE(141u),
  /* 142 */ ALU_NONE(142u),
  /* 143 */ ALU_NONE(143u),
  /* 144 */ ALU_NONE(144u),
  /* 145 */ ALU_NONE(145u),
  /* 146 */ ALU_NONE(146u),
  /* 147 */ ALU_NONE(147u),
  /* 148 */ ALU_NONE(148u),
  /* 149 */ ALU_NONE(149u),
  /* 150 */ ALU_NONE(150u),
  /* 151 */ ALU_NONE(151u),
  /* 152 */ ALU_NONE(152u),
  /* 153 */ ALU_NONE(153u),
  /* 154 */ ALU_NONE(154u),
  /* 155 */ ALU_NONE(155u),
  /* 156 */ ALU_NONE(156u),
  /* 157 */ ALU_NONE(157u),
  /* 158 */ ALU_NONE(158u),
  /* 159 */ ALU_NONE(159u),
  /* 160 */ ALU_NONE(160u),
  /* 161 */ ALU_NONE(161u),
  /* 162 */ ALU_NONE(162u),
  /* 163 */ ALU_NONE(163u),
  /* 164 */ { OpLogicalEqual,           SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::Eq,   kSpvAluBoolCmp | kSpvAluDeferredSpec,      0u },
  /* 165 */ { OpLogicalNotEqual,        SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::Ne,   kSpvAluBoolCmp | kSpvAluDeferredSpec,      0u },
  /* 166 */ { OpLogicalOr,              SpvAluKind::LogicBinop,   Op::Or,      0u,                      kSpvAluDeferredSpec,                       0u },
  /* 167 */ { OpLogicalAnd,             SpvAluKind::LogicBinop,   Op::And,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 168 */ { OpLogicalNot,             SpvAluKind::Unary,        Op::Xor,     0u,                      kSpvAluDeferredSpec,                       2u },
  /* 169 */ ALU_NONE(169u),
  /* 170 */ { OpIEqual,                 SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::Eq,   kSpvAluDeferredSpec,                       0u },
  /* 171 */ { OpINotEqual,              SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::Ne,   kSpvAluDeferredSpec,                       0u },
  /* 172 */ { OpUGreaterThan,           SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::UGt,  kSpvAluDeferredSpec,                       0u },
  /* 173 */ { OpSGreaterThan,           SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::SGt,  kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 174 */ { OpUGreaterThanEqual,      SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::UGe,  kSpvAluDeferredSpec,                       0u },
  /* 175 */ { OpSGreaterThanEqual,      SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::SGe,  kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 176 */ { OpULessThan,              SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::ULt,  kSpvAluDeferredSpec,                       0u },
  /* 177 */ { OpSLessThan,              SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::SLt,  kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 178 */ { OpULessThanEqual,         SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::ULe,  kSpvAluDeferredSpec,                       0u },
  /* 179 */ { OpSLessThanEqual,         SpvAluKind::ICmp,         Op::ICmp,    (uint8_t)ICmpPred::SLe,  kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 180 */ { OpFOrdEqual,              SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::OEq,  0u,                                        0u },
  /* 181 */ { OpFUnordEqual,            SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::UEq,  0u,                                        0u },
  /* 182 */ { OpFOrdNotEqual,           SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::ONe,  0u,                                        0u },
  /* 183 */ { OpFUnordNotEqual,         SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::UNe,  0u,                                        0u },
  /* 184 */ { OpFOrdLessThan,           SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::OLt,  0u,                                        0u },
  /* 185 */ { OpFUnordLessThan,         SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::ULt,  0u,                                        0u },
  /* 186 */ { OpFOrdGreaterThan,        SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::OGt,  0u,                                        0u },
  /* 187 */ { OpFUnordGreaterThan,      SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::UGt,  0u,                                        0u },
  /* 188 */ { OpFOrdLessThanEqual,      SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::OLe,  0u,                                        0u },
  /* 189 */ { OpFUnordLessThanEqual,    SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::ULe,  0u,                                        0u },
  /* 190 */ { OpFOrdGreaterThanEqual,   SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::OGe,  0u,                                        0u },
  /* 191 */ { OpFUnordGreaterThanEqual, SpvAluKind::FCmp,         Op::FCmp,    (uint8_t)FCmpPred::UGe,  0u,                                        0u },
  /* 192 */ ALU_NONE(192u),
  /* 193 */ ALU_NONE(193u),
  /* 194 */ { OpShiftRightLogical,      SpvAluKind::ShiftBinop,   Op::LShr,    0u,                      kSpvAluDeferredSpec,                       0u },
  /* 195 */ { OpShiftRightArithmetic,   SpvAluKind::ShiftBinop,   Op::AShr,    0u,                      kSpvAluSigned | kSpvAluDeferredSpec,       0u },
  /* 196 */ { OpShiftLeftLogical,       SpvAluKind::ShiftBinop,   Op::Shl,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 197 */ { OpBitwiseOr,              SpvAluKind::IntBinop,     Op::Or,      0u,                      kSpvAluDeferredSpec,                       0u },
  /* 198 */ { OpBitwiseXor,             SpvAluKind::IntBinop,     Op::Xor,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 199 */ { OpBitwiseAnd,             SpvAluKind::IntBinop,     Op::And,     0u,                      kSpvAluDeferredSpec,                       0u },
  /* 200 */ { OpNot,                    SpvAluKind::Unary,        Op::Xor,     0u,                      kSpvAluDeferredSpec,                       3u },
};

#undef ALU_NONE

consteval bool verify_spv_alu_table() {
  for (size_t i = 0; i < kSpvAluCount; ++i) {
    if (kSpvAluTable[i].spv_op != kSpvAluBase + i) return false;
  }
  return true;
}
static_assert(verify_spv_alu_table(), "kSpvAluTable index drift");

using IntFoldFn = bool (*)(uint64_t ua, uint64_t ub, int64_t sa, int64_t sb, uint32_t sh, uint64_t &out);

bool ifold_add(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o)  { o = ua + ub; return true; }
bool ifold_sub(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o)  { o = ua - ub; return true; }
bool ifold_mul(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o)  { o = ua * ub; return true; }
bool ifold_udiv(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o) { if (!ub) return false; o = ua / ub; return true; }
bool ifold_sdiv(uint64_t, uint64_t, int64_t sa, int64_t sb, uint32_t, uint64_t &o) { if (!sb) return false; o = (uint64_t)(sa / sb); return true; }
bool ifold_urem(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o) { if (!ub) return false; o = ua % ub; return true; }
bool ifold_srem(uint64_t, uint64_t, int64_t sa, int64_t sb, uint32_t, uint64_t &o) { if (!sb) return false; o = (uint64_t)(sa % sb); return true; }
bool ifold_shl(uint64_t ua, uint64_t, int64_t, int64_t, uint32_t sh, uint64_t &o)  { o = ua << sh; return true; }
bool ifold_lshr(uint64_t ua, uint64_t, int64_t, int64_t, uint32_t sh, uint64_t &o) { o = ua >> sh; return true; }
bool ifold_ashr(uint64_t, uint64_t, int64_t sa, int64_t, uint32_t sh, uint64_t &o) { o = (uint64_t)(sa >> sh); return true; }
bool ifold_and(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o)  { o = ua & ub; return true; }
bool ifold_or(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o)   { o = ua | ub; return true; }
bool ifold_xor(uint64_t ua, uint64_t ub, int64_t, int64_t, uint32_t, uint64_t &o)  { o = ua ^ ub; return true; }

constexpr IntFoldFn kIntFoldFns[13] = {
  ifold_add, ifold_sub, ifold_mul, ifold_udiv, ifold_sdiv, ifold_urem, ifold_srem,
  ifold_shl, ifold_lshr, ifold_ashr, ifold_and, ifold_or, ifold_xor,
};
static_assert(static_cast<size_t>(Op::Xor) - static_cast<size_t>(Op::Add) + 1u == 13u, "kIntFoldFns size drift");

using FltFoldFn = double (*)(double a, double b);
double ffold_add(double a, double b) { return a + b; }
double ffold_sub(double a, double b) { return a - b; }
double ffold_mul(double a, double b) { return a * b; }
double ffold_div(double a, double b) { return a / b; }
double ffold_rem(double a, double b) { return __builtin_fmod(a, b); }
constexpr FltFoldFn kFltFoldFns[5] = { ffold_add, ffold_sub, ffold_mul, ffold_div, ffold_rem };

using ICmpFoldFn = bool (*)(uint64_t ua, uint64_t ub, int64_t sa, int64_t sb);
bool cmp_eq(uint64_t ua, uint64_t ub, int64_t, int64_t)  { return ua == ub; }
bool cmp_ne(uint64_t ua, uint64_t ub, int64_t, int64_t)  { return ua != ub; }
bool cmp_ugt(uint64_t ua, uint64_t ub, int64_t, int64_t) { return ua > ub; }
bool cmp_uge(uint64_t ua, uint64_t ub, int64_t, int64_t) { return ua >= ub; }
bool cmp_ult(uint64_t ua, uint64_t ub, int64_t, int64_t) { return ua < ub; }
bool cmp_ule(uint64_t ua, uint64_t ub, int64_t, int64_t) { return ua <= ub; }
bool cmp_sgt(uint64_t, uint64_t, int64_t sa, int64_t sb) { return sa > sb; }
bool cmp_sge(uint64_t, uint64_t, int64_t sa, int64_t sb) { return sa >= sb; }
bool cmp_slt(uint64_t, uint64_t, int64_t sa, int64_t sb) { return sa < sb; }
bool cmp_sle(uint64_t, uint64_t, int64_t sa, int64_t sb) { return sa <= sb; }

constexpr size_t kICmpFoldBase = static_cast<size_t>(ICmpPred::Eq);
constexpr ICmpFoldFn kICmpFoldFns[10] = {
  cmp_eq, cmp_ne, cmp_ugt, cmp_uge, cmp_ult, cmp_ule, cmp_sgt, cmp_sge, cmp_slt, cmp_sle,
};
static_assert(static_cast<size_t>(ICmpPred::SLe) - kICmpFoldBase + 1u == 10u, "kICmpFoldFns size drift");

constexpr uint16_t kStgAll     = 0x3FFFu;
constexpr uint16_t kStgVs      = (uint16_t)(1u << BS_SMELTER_STAGE_VS);
constexpr uint16_t kStgFs      = (uint16_t)(1u << BS_SMELTER_STAGE_FS);
constexpr uint16_t kStgCs      = (uint16_t)(1u << BS_SMELTER_STAGE_CS);
constexpr uint16_t kStgTcs     = (uint16_t)(1u << BS_SMELTER_STAGE_TCS);
constexpr uint16_t kStgTes     = (uint16_t)(1u << BS_SMELTER_STAGE_TES);
constexpr uint16_t kStgTask    = (uint16_t)(1u << BS_SMELTER_STAGE_TASK);
constexpr uint16_t kStgMesh    = (uint16_t)(1u << BS_SMELTER_STAGE_MESH);
constexpr uint16_t kStgGs      = (uint16_t)(1u << BS_SMELTER_STAGE_GS);
constexpr uint16_t kStgRtAll   = (uint16_t)((1u << BS_SMELTER_STAGE_RGEN)  | (1u << BS_SMELTER_STAGE_RCHIT) |
                                            (1u << BS_SMELTER_STAGE_RMISS) | (1u << BS_SMELTER_STAGE_RAHIT) |
                                            (1u << BS_SMELTER_STAGE_RINT)  | (1u << BS_SMELTER_STAGE_RCALL));
constexpr uint16_t kStgGridGrp = (uint16_t)(kStgCs | kStgTask | kStgMesh);

constexpr SpvInputBuiltinSpec kSpvInputBuiltins[] = {
  /* Vertex / Draw */
  { kBiVertexIndex,              kStgAll,                                          SpvBiSlot::VertexId,     &LowerCtx::vid_param            },
  { kBiInstanceIndex,            kStgVs,                                           SpvBiSlot::InstanceId,   &LowerCtx::iid_param            },
  { kBiInstanceIndex,            (uint16_t)(kStgAll & ~kStgVs),                    SpvBiSlot::None,         nullptr                         },
  { kBiInstanceId,               kStgVs,                                           SpvBiSlot::InstanceId,   &LowerCtx::iid_param            },
  { kBiInstanceId,               (uint16_t)(kStgAll & ~kStgVs),                    SpvBiSlot::None,         nullptr                         },
  { kBiBaseVertex,               kStgVs,                                           SpvBiSlot::BaseVertex,   &LowerCtx::bv_param             },
  { kBiBaseInstance,             kStgVs,                                           SpvBiSlot::BaseInstance, &LowerCtx::bi_param             },
  { kBiDrawIndex,                (uint16_t)(kStgVs | kStgTask | kStgMesh),         SpvBiSlot::DrawIndex,    nullptr                         },
  { kBiDeviceIndex,              kStgAll,                                          SpvBiSlot::None,         nullptr                         },
  { kBiViewIndex,                (uint16_t)(kStgVs | kStgFs | kStgTask | kStgMesh | kStgTcs | kStgTes | kStgGs), SpvBiSlot::ViewIndex, nullptr },
  /* Fragment */
  { kBiFragCoord,                kStgAll,                                          SpvBiSlot::FragCoord,    &LowerCtx::fragcoord_param      },
  { kBiFrontFacing,              kStgAll,                                          SpvBiSlot::FrontFacing,  &LowerCtx::frontface_param      },
  { kBiSampleId,                 kStgFs,                                           SpvBiSlot::SampleId,     &LowerCtx::sample_id_param      },
  { kBiSampleMask,               kStgFs,                                           SpvBiSlot::SampleMaskIn, &LowerCtx::sample_mask_in_param },
  { kBiPointCoord,               kStgFs,                                           SpvBiSlot::PointCoord,   &LowerCtx::point_coord_param    },
  { kBiLayer,                    kStgFs,                                           SpvBiSlot::FsLayer,      &LowerCtx::fs_layer_param       },
  { kBiViewportIndex,            kStgFs,                                           SpvBiSlot::FsVp,         &LowerCtx::fs_vp_param          },
  { kBiPrimitiveId,              kStgFs,                                           SpvBiSlot::FsPrim,       &LowerCtx::fs_prim_param        },
  { kBiPrimitiveId,              kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiSamplePosition,           kStgFs,                                           SpvBiSlot::SampleId,     nullptr                         },
  { kBiHelperInvocation,         kStgFs,                                           SpvBiSlot::None,         nullptr                         },
  { kBiClipDistance,             kStgFs,                                           SpvBiSlot::None,         nullptr                         },
  { kBiCullDistance,             kStgFs,                                           SpvBiSlot::None,         nullptr                         },
  /* Compute / Task / Mesh Grid */
  { kBiGlobalInvocationId,       kStgAll,                                          SpvBiSlot::Gid,          &LowerCtx::gid_param            },
  { kBiWorkgroupId,              kStgAll,                                          SpvBiSlot::Wgid,         &LowerCtx::wgid_param           },
  { kBiLocalInvocationId,        kStgAll,                                          SpvBiSlot::Lid,          &LowerCtx::lid_param            },
  { kBiLocalInvocationIndex,     kStgAll,                                          SpvBiSlot::Lidx,         &LowerCtx::lidx_param           },
  { kBiNumWorkgroups,            kStgAll,                                          SpvBiSlot::Nwg,          &LowerCtx::nwg_param            },
  /* Subgroups */
  { kBiSubgroupLocalInvocationId,kStgAll,                                          SpvBiSlot::SgLane,       &LowerCtx::sg_lane_param        },
  { kBiSubgroupEqMask,           kStgAll,                                          SpvBiSlot::SgLane,       nullptr                         },
  { kBiSubgroupGeMask,           kStgAll,                                          SpvBiSlot::SgLane,       nullptr                         },
  { kBiSubgroupGtMask,           kStgAll,                                          SpvBiSlot::SgLane,       nullptr                         },
  { kBiSubgroupLeMask,           kStgAll,                                          SpvBiSlot::SgLane,       nullptr                         },
  { kBiSubgroupLtMask,           kStgAll,                                          SpvBiSlot::SgLane,       nullptr                         },
  { kBiSubgroupSize,             kStgAll,                                          SpvBiSlot::SgSize,       nullptr                         },
  { kBiSubgroupId,               kStgGridGrp,                                      SpvBiSlot::SgId,         &LowerCtx::sg_id_param          },
  { kBiNumSubgroups,             kStgGridGrp,                                      SpvBiSlot::NumSg,        &LowerCtx::num_sg_param         },
  /* Ray Tracing (unified Stage::Visible -> RtCtx in param 1) */
  { kBiLaunchId,                 kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiLaunchSize,               kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiWorldRayOrigin,           kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiObjectRayOrigin,          kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiWorldRayDirection,        kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiObjectRayDirection,       kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiRayTmin,                  kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiHitTNV,                   kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiRayTmax,                  kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiRayGeometryIndex,         kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiInstanceCustomIndex,      kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiHitKind,                  kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiIncomingRayFlags,         kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiObjectToWorld,            kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiWorldToObject,            kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiCullMaskKHR,              kStgRtAll,                                        SpvBiSlot::None,         nullptr                         },
  { kBiHitTriangleVertexPositionsKHR, kStgRtAll,                                   SpvBiSlot::None,         nullptr                         },
};

consteval bool verify_input_builtin_table() {
  constexpr size_t N = sizeof(kSpvInputBuiltins) / sizeof(kSpvInputBuiltins[0]);
  for (size_t i = 0; i < N; ++i) {
    if (kSpvInputBuiltins[i].stage_mask == 0u) return false;
    for (size_t j = i + 1; j < N; ++j) {
      if (kSpvInputBuiltins[i].builtin == kSpvInputBuiltins[j].builtin &&
          (kSpvInputBuiltins[i].stage_mask & kSpvInputBuiltins[j].stage_mask) != 0u) {
        return false;
      }
    }
  }
  return true;
}
static_assert(verify_input_builtin_table(), "kSpvInputBuiltins overlapping stage_mask");

constexpr uint32_t kStageExecModel[14] = {
  0u, 4u, 5u, 1u, 2u, 5364u, 5365u, 3u, 5313u, 5316u, 5317u, 5315u, 5314u, 5318u,
};

struct SpvDecEntry {
  uint32_t dec;
  bs_mem::Vec<int32_t> SpvLowerer::*i32_vec;
  bs_mem::Vec<uint32_t> SpvLowerer::*u32_vec;
  bs_mem::Vec<bool> SpvLowerer::*bool_vec;
};

constexpr SpvDecEntry kSpvDecTable[] = {
  { kDecSpecId,          &SpvLowerer::dec_spec_id,      nullptr,                        nullptr                       },
  { kDecLocation,        &SpvLowerer::dec_location,     nullptr,                        nullptr                       },
  { kDecComponent,       nullptr,                       &SpvLowerer::dec_component,     nullptr                       },
  { 32u,                 nullptr,                       &SpvLowerer::dec_index,         nullptr                       },
  { kDecBinding,         &SpvLowerer::dec_binding,      nullptr,                        nullptr                       },
  { kDecDescriptorSet,   &SpvLowerer::dec_set,          nullptr,                        nullptr                       },
  { kDecInputAttachmentIndex, &SpvLowerer::dec_input_att_idx, nullptr,                  nullptr                       },
  { kDecBuiltIn,         &SpvLowerer::dec_builtin,      nullptr,                        nullptr                       },
  { kDecArrayStride,     nullptr,                       &SpvLowerer::dec_array_stride,  nullptr                       },
  { 3u,                  nullptr,                       nullptr,                        &SpvLowerer::dec_buffer_block },
  { kDecFlat,            nullptr,                       nullptr,                        &SpvLowerer::dec_flat         },
  { kDecNoPerspective,   nullptr,                       nullptr,                        &SpvLowerer::dec_nopersp      },
  { kDecCentroid,        nullptr,                       nullptr,                        &SpvLowerer::dec_centroid     },
  { kDecSample,          nullptr,                       nullptr,                        &SpvLowerer::dec_sample       },
  { kDecPerPrimitiveEXT, nullptr,                       nullptr,                        &SpvLowerer::dec_per_primitive},
  { kDecPatch,           nullptr,                       nullptr,                        &SpvLowerer::dec_patch        },
  { kDecNoContraction,   nullptr,                       nullptr,                        &SpvLowerer::dec_no_contract  },
  { kDecFpRoundingMode,  &SpvLowerer::dec_fp_rounding,  nullptr,                        nullptr                       },
  { 21u,                 nullptr,                       nullptr,                        &SpvLowerer::dec_coherent     },
  { 23u,                 nullptr,                       nullptr,                        &SpvLowerer::dec_coherent     },
  { 25u,                 nullptr,                       nullptr,                        &SpvLowerer::dec_non_readable },
  { kDecStream,          nullptr,                       &SpvLowerer::dec_xfb_stream,    nullptr                       },
  { kDecOffset,          &SpvLowerer::dec_xfb_offset,   nullptr,                        nullptr                       },
  { kDecXfbBuffer,       &SpvLowerer::dec_xfb_buf,      nullptr,                        nullptr                       },
  { kDecXfbStride,       nullptr,                       &SpvLowerer::dec_xfb_stride,    nullptr                       },
};

struct SpvMDecEntry {
  uint32_t dec;
  bool     bool_val;
  bs_mem::Vec<uint32_t> SType::*u32_vec;
  bs_mem::Vec<int32_t>  SType::*i32_vec;
  bs_mem::Vec<bool>     SType::*bool_vec;
};

constexpr SpvMDecEntry kSpvMDecTable[] = {
  { kDecOffset,        false, &SType::member_off,        nullptr,           nullptr                 },
  { kDecLocation,      false, nullptr,                   &SType::member_loc,nullptr                 },
  { kDecComponent,     false, &SType::member_comp,       nullptr,           nullptr                 },
  { kDecBuiltIn,       false, nullptr,                   &SType::member_bi, nullptr                 },
  { kDecMatrixStride,  false, &SType::member_mat_stride, nullptr,           nullptr                 },
  { kDecRowMajor,      true,  nullptr,                   nullptr,           &SType::member_row_major},
  { kDecColMajor,      false, nullptr,                   nullptr,           &SType::member_row_major},
  { kDecFlat,          true,  nullptr,                   nullptr,           &SType::member_flat     },
  { kDecNoPerspective, true,  nullptr,                   nullptr,           &SType::member_nopersp  },
  { kDecCentroid,      true,  nullptr,                   nullptr,           &SType::member_centroid      },
  { kDecSample,        true,  nullptr,                   nullptr,           &SType::member_sample        },
  { kDecPatch,         true,  nullptr,                   nullptr,           &SType::member_patch         },
  { kDecPerPrimitiveEXT, true, nullptr,                  nullptr,           &SType::member_per_primitive },
  { kDecStream,        false, &SType::member_xfb_stream, nullptr,           nullptr                      },
  { kDecXfbBuffer,     false, nullptr,                   &SType::member_xfb_buf, nullptr                 },
  { kDecXfbStride,     false, &SType::member_xfb_stride, nullptr,           nullptr                      },
};

struct SpvRawDec { uint32_t dec = 0u; uint32_t lit0 = 0u; bool has_lit0 = false; };

void apply_spv_dec(SpvLowerer &self, uint32_t tid, uint32_t dec, uint32_t lit0, bool has_lit0) {
  if (tid >= self.id_bound) return;
  if (dec == 40u /* FPFastMathMode */ && has_lit0 && (lit0 & 0x10u) == 0u && (lit0 & 0x7000Fu) != 0x7000Fu) {
    self.dec_no_contract[tid] = true;
    self.float_ctrl_mask |= 3u;
    return;
  }
  for (const SpvDecEntry &e : kSpvDecTable) {
    if (e.dec != dec) continue;
    if (e.i32_vec && has_lit0) (self.*(e.i32_vec))[tid] = static_cast<int32_t>(lit0);
    else if (e.u32_vec && has_lit0) (self.*(e.u32_vec))[tid] = lit0;
    else if (e.bool_vec) (self.*(e.bool_vec))[tid] = true;
    return;
  }
}

void ensure_struct_member_vecs(SType &st, size_t n) {
  if (st.member_off.size() < n)        st.member_off.resize(n, 0u);
  if (st.member_bi.size() < n)         st.member_bi.resize(n, -1);
  if (st.member_loc.size() < n)        st.member_loc.resize(n, -1);
  if (st.member_comp.size() < n)       st.member_comp.resize(n, 0u);
  if (st.member_mat_stride.size() < n) st.member_mat_stride.resize(n, 0u);
  if (st.member_row_major.size() < n)  st.member_row_major.resize(n, false);
  if (st.member_flat.size() < n)       st.member_flat.resize(n, false);
  if (st.member_nopersp.size() < n)    st.member_nopersp.resize(n, false);
  if (st.member_centroid.size() < n)   st.member_centroid.resize(n, false);
  if (st.member_sample.size() < n)        st.member_sample.resize(n, false);
  if (st.member_patch.size() < n)         st.member_patch.resize(n, false);
  if (st.member_per_primitive.size() < n) st.member_per_primitive.resize(n, false);
  if (st.member_has_off.size() < n)       st.member_has_off.resize(n, false);
  if (st.member_xfb_buf.size() < n)       st.member_xfb_buf.resize(n, -1);
  if (st.member_xfb_stride.size() < n)    st.member_xfb_stride.resize(n, 0u);
  if (st.member_xfb_stream.size() < n)    st.member_xfb_stream.resize(n, 0u);
}

bool apply_spv_mdec(SpvLowerer &self, uint32_t stid, uint32_t mem, uint32_t dec, uint32_t lit0, bool has_lit0) {
  if (stid >= self.id_bound) return true;
  if (dec == 32u && has_lit0 && lit0 != 0u) {
    self.fail_reason = "mdec_index"; self.fail_code = lit0; self.fail_line = __LINE__;
    return false;
  }
  SType &st = self.types[stid];
  if (dec == 21u || dec == 23u) { st.has_coherent_member = true; return true; }
  ensure_struct_member_vecs(st, static_cast<size_t>(mem) + 1u);
  if (dec == kDecOffset && has_lit0) st.member_has_off[mem] = true;
  for (const SpvMDecEntry &e : kSpvMDecTable) {
    if (e.dec != dec) continue;
    if (e.u32_vec && has_lit0) (st.*(e.u32_vec))[mem] = lit0;
    else if (e.i32_vec && has_lit0) (st.*(e.i32_vec))[mem] = static_cast<int32_t>(lit0);
    else if (e.bool_vec) (st.*(e.bool_vec))[mem] = e.bool_val;
    return true;
  }
  return true;
}

bool try_parse_decorate_op(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t op, uint32_t len,
                           bs_mem::Map<uint32_t, bs_mem::Vec<SpvRawDec>> &dec_groups, bool &ok) {
  ok = true;
  if (op == OpDecorate && len >= 3u) {
    bool hl = (len >= 4u);
    uint32_t l0 = hl ? w[pos + 3u] : 0u;
    apply_spv_dec(self, w[pos + 1u], w[pos + 2u], l0, hl);
    dec_groups[w[pos + 1u]].push_back(SpvRawDec{w[pos + 2u], l0, hl});
    return true;
  }
  if (op == OpMemberDecorate && len >= 4u) {
    bool hl = (len >= 5u);
    ok = apply_spv_mdec(self, w[pos + 1u], w[pos + 2u], w[pos + 3u], hl ? w[pos + 4u] : 0u, hl);
    return true;
  }
  if (op == OpDecorationGroup) return true;
  if (op == OpGroupDecorate && len >= 2u) {
    auto git = dec_groups.find(w[pos + 1u]);
    if (git != dec_groups.end()) {
      for (uint32_t k = 2u; k < len; k++) {
        for (const SpvRawDec &rd : git->second) apply_spv_dec(self, w[pos + k], rd.dec, rd.lit0, rd.has_lit0);
      }
    }
    return true;
  }
  if (op == OpGroupMemberDecorate && len >= 2u) {
    auto git = dec_groups.find(w[pos + 1u]);
    if (git != dec_groups.end()) {
      for (uint32_t k = 2u; k + 1u < len; k += 2u) {
        for (const SpvRawDec &rd : git->second) {
          if (!apply_spv_mdec(self, w[pos + k], w[pos + k + 1u], rd.dec, rd.lit0, rd.has_lit0)) {
            ok = false; return true;
          }
        }
      }
    }
    return true;
  }
  return false;
}

using TypeParseFn = bool (*)(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t len, STypeKind kind);
struct SpvTypeParseEntry {
  uint16_t    op;
  uint8_t     min_len;
  STypeKind   kind;
  TypeParseFn fn;
};

bool tp_kind_only(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t, STypeKind kind) {
  self.types[w[pos + 1u]].kind = kind;
  return true;
}

bool tp_int_or_flt(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t, STypeKind kind) {
  uint32_t bw = w[pos + 2u];
  if (kind == STypeKind::Int) {
    if (bw != 8u && bw != 16u && bw != 32u && bw != 64u) return false;
    self.types[w[pos + 1u]].is_signed = (w[pos + 3u] != 0u);
  } else {
    if (bw != 16u && bw != 32u && bw != 64u) return false;
  }
  self.types[w[pos + 1u]].kind = kind;
  self.types[w[pos + 1u]].bits = bw;
  return true;
}

bool tp_elem_cnt(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t, STypeKind kind) {
  SType &t = self.types[w[pos + 1u]];
  t.kind = kind;
  t.elem = w[pos + 2u];
  if (kind == STypeKind::Vec || kind == STypeKind::Mat) t.count = w[pos + 3u];
  else if (kind == STypeKind::Array) {
    uint32_t lid = w[pos + 3u];
    t.count = (lid < self.id_bound && self.consts[lid].valid) ? self.consts[lid].raw_u32 : 0u;
    t.array_stride = self.dec_array_stride[w[pos + 1u]];
  } else if (kind == STypeKind::RuntimeArray) {
    t.array_stride = self.dec_array_stride[w[pos + 1u]];
  }
  return true;
}

bool tp_image(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t, STypeKind) {
  SType &t = self.types[w[pos + 1u]];
  t.kind = STypeKind::Image;
  t.elem = w[pos + 2u];
  t.img_dim = w[pos + 3u];
  t.img_depth = (w[pos + 4u] == 2u) ? 0u : w[pos + 4u];
  t.img_arrayed = w[pos + 5u];
  t.img_ms = w[pos + 6u];
  t.img_sampled = w[pos + 7u];
  t.img_fmt = w[pos + 8u];
  return true;
}

bool tp_struct(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t len, STypeKind) {
  SType &t = self.types[w[pos + 1u]];
  t.kind = STypeKind::Struct;
  uint32_t nm = len - 2u;
  t.members.resize(nm);
  for (uint32_t m = 0u; m < nm; m++) t.members[m] = w[pos + 2u + m];
  ensure_struct_member_vecs(t, nm);
  return true;
}

bool tp_ptr(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t, STypeKind) {
  SType &t = self.types[w[pos + 1u]];
  t.kind = STypeKind::Ptr;
  t.sc = w[pos + 2u];
  t.elem = w[pos + 3u];
  t.array_stride = self.dec_array_stride[w[pos + 1u]];
  return true;
}

bool tp_fwd_ptr(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t, STypeKind) {
  SType &t = self.types[w[pos + 1u]];
  t.kind = STypeKind::Ptr;
  t.sc = w[pos + 2u];
  return true;
}

constexpr SpvTypeParseEntry kSpvTypeParseTable[] = {
  { OpTypeVoid,                      2u, STypeKind::Void,         tp_kind_only  },
  { OpTypeBool,                      2u, STypeKind::Bool,         tp_kind_only  },
  { OpTypeInt,                       4u, STypeKind::Int,          tp_int_or_flt },
  { OpTypeFloat,                     3u, STypeKind::Float,        tp_int_or_flt },
  { OpTypeVector,                    4u, STypeKind::Vec,          tp_elem_cnt   },
  { OpTypeMatrix,                    4u, STypeKind::Mat,          tp_elem_cnt   },
  { OpTypeImage,                     9u, STypeKind::Image,        tp_image      },
  { OpTypeSampler,                   2u, STypeKind::Sampler,      tp_kind_only  },
  { OpTypeSampledImage,              3u, STypeKind::SampledImage, tp_elem_cnt   },
  { OpTypeAccelerationStructureKHR,  2u, STypeKind::AccelStruct,  tp_kind_only  },
  { OpTypeRayQueryKHR,               2u, STypeKind::RayQuery,     tp_kind_only  },
  { OpTypeArray,                     4u, STypeKind::Array,        tp_elem_cnt   },
  { OpTypeRuntimeArray,              3u, STypeKind::RuntimeArray, tp_elem_cnt   },
  { OpTypeStruct,                    2u, STypeKind::Struct,       tp_struct     },
  { OpTypePointer,                   4u, STypeKind::Ptr,          tp_ptr        },
  { OpTypeFunction,                  3u, STypeKind::Func,         tp_elem_cnt   },
  { OpTypeForwardPointer,            3u, STypeKind::Ptr,          tp_fwd_ptr    },
};

bool scan_module_functions(SpvLowerer &self, SpvCursor &cur, const SpvInst &first_fn) {
  const uint32_t *w = self.words;
  SpvInst fcur = first_fn;
  bool has_fcur = true;
  while (has_fcur) {
    if (fcur.op == OpFunction && fcur.len >= 3u) {
      SpvFuncInfo fi;
      fi.id = w[fcur.pos + 2u];
      fi.ret_tid = w[fcur.pos + 1u];
      fi.body_pos = cur.pos;
      uint32_t lbl_cnt = 0u;
      bool has_branch = false, in_params = true;
      SpvInst body;
      while (spv_cursor_next(&cur, &body)) {
        if (in_params && (body.op == OpLine || body.op == OpNoLine || body.op == OpNop)) {
          fi.body_pos = cur.pos;
          continue;
        }
        if (in_params && body.op == OpFunctionParameter) {
          if (body.len >= 3u) {
            fi.param_ids.push_back(w[body.pos + 2u]);
            fi.param_tids.push_back(w[body.pos + 1u]);
          }
          fi.body_pos = cur.pos;
          continue;
        }
        in_params = false;
        if (body.op == OpFunctionEnd) { fi.end_pos = body.pos; break; }
        if (body.op == OpLabel) {
          lbl_cnt++;
          if (body.len >= 2u && w[body.pos + 1u] < self.id_bound) fi.label_ids.push_back(w[body.pos + 1u]);
        } else if (body.op == OpBranch || body.op == OpBranchConditional || body.op == OpSwitch) {
          has_branch = true;
        } else if (body.op == OpPhi) {
          has_branch = true;
          if (body.len >= 3u && w[body.pos + 2u] < self.id_bound) fi.local_def_ids.push_back(w[body.pos + 2u]);
        } else if (body.len >= 3u && body.op != OpStore && body.op != OpImageWrite &&
                   body.op != OpKill && body.op != OpReturn && body.op != OpReturnValue &&
                   body.op != OpUnreachable && body.op != OpNop && body.op != OpLine && body.op != OpNoLine &&
                   body.op != OpSelectionMerge && body.op != OpLoopMerge && body.op != OpControlBarrier &&
                   body.op != OpMemoryBarrier && body.op != OpAtomicStore &&
                   body.op != OpTerminateInvocation && body.op != OpDemoteToHelperInvocation &&
                   body.op != OpTraceRayKHR && body.op != OpExecuteCallableKHR &&
                   body.op != OpIgnoreIntersectionKHR && body.op != OpTerminateRayKHR &&
                   body.op != OpRayQueryInitializeKHR && body.op != OpRayQueryTerminateKHR &&
                   body.op != OpRayQueryGenerateIntersectionKHR && body.op != OpRayQueryConfirmIntersectionKHR &&
                   body.op != OpEmitMeshTasksEXT && body.op != OpSetMeshOutputsEXT &&
                   body.op != OpEmitVertex && body.op != OpEndPrimitive &&
                   body.op != OpEmitStreamVertex && body.op != OpEndStreamPrimitive) {
          uint32_t rtid = w[body.pos + 1u], rid = w[body.pos + 2u];
          if (rtid < self.id_bound && self.types[rtid].kind != STypeKind::None &&
              rid < self.id_bound && !self.consts[rid].valid && !self.vars[rid].valid &&
              self.types[rid].kind == STypeKind::None) {
            fi.local_def_ids.push_back(rid);
          }
        }
      }
      if (cur.error) return false;
      fi.single_block = (lbl_cnt == 1u && !has_branch && fi.end_pos > fi.body_pos);
      if (fi.id != self.entry_fn_id) self.helper_funcs[fi.id] = std::move(fi);
    }
    has_fcur = spv_cursor_next(&cur, &fcur);
  }
  return !cur.error;
}

struct ExecModeEntry {
  uint16_t mode;
  uint8_t  val;
  uint8_t  SpvLowerer::*u8_a;
  uint8_t  SpvLowerer::*u8_b;
  uint32_t SpvLowerer::*u32_f;
};

constexpr ExecModeEntry kExecModeTable[] = {
  { 1u,    0u, &SpvLowerer::tess_spacing,    nullptr,                  nullptr                  },
  { 2u,    1u, &SpvLowerer::tess_spacing,    nullptr,                  nullptr                  },
  { 3u,    2u, &SpvLowerer::tess_spacing,    nullptr,                  nullptr                  },
  { 4u,    0u, &SpvLowerer::tess_ccw,        nullptr,                  nullptr                  },
  { 5u,    1u, &SpvLowerer::tess_ccw,        nullptr,                  nullptr                  },
  { 10u,   1u, &SpvLowerer::tess_point_mode, nullptr,                  nullptr                  },
  { 11u,   1u, &SpvLowerer::has_xfb_mode,    nullptr,                  nullptr                  },
  { 19u,   1u, nullptr,                      nullptr,                  &SpvLowerer::gs_in_verts },
  { 20u,   2u, nullptr,                      nullptr,                  &SpvLowerer::gs_in_verts },
  { 21u,   4u, nullptr,                      nullptr,                  &SpvLowerer::gs_in_verts },
  { 22u,   1u, &SpvLowerer::tess_domain,     nullptr,                  nullptr                  },
  { 23u,   6u, nullptr,                      nullptr,                  &SpvLowerer::gs_in_verts },
  { 24u,   0u, &SpvLowerer::tess_domain,     nullptr,                  nullptr                  },
  { 25u,   2u, &SpvLowerer::tess_domain,     nullptr,                  nullptr                  },
  { 27u,   2u, &SpvLowerer::mesh_topology,   &SpvLowerer::gs_out_topo, nullptr                  },
  { 28u,   1u, &SpvLowerer::mesh_topology,   &SpvLowerer::gs_out_topo, nullptr                  },
  { 29u,   0u, &SpvLowerer::mesh_topology,   &SpvLowerer::gs_out_topo, nullptr                  },
  { 5269u, 1u, &SpvLowerer::mesh_topology,   &SpvLowerer::gs_out_topo, nullptr                  },
  { 5298u, 0u, &SpvLowerer::mesh_topology,   &SpvLowerer::gs_out_topo, nullptr                  },
};

void apply_exec_mode(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t len) {
  if (len < 3u || (self.entry_fn_id != 0u && w[pos + 1u] != self.entry_fn_id)) return;
  uint32_t mode = w[pos + 2u];
  if (mode == 22u) self.gs_in_verts = 3u;
  for (const ExecModeEntry &e : kExecModeTable) {
    if (e.mode != mode) continue;
    if (e.u8_a) self.*(e.u8_a) = e.val;
    if (e.u8_b) self.*(e.u8_b) = e.val;
    if (e.u32_f) self.*(e.u32_f) = e.val;
    return;
  }
  if (mode == 9u) { self.early_frag_tests = true; return; }
  if (mode == 17u && len >= 6u) {
    for (uint32_t d = 0u; d < 3u; d++) self.local_size[d] = w[pos + 3u + d] ? w[pos + 3u + d] : 1u;
    return;
  }
  if (len < 4u) return;
  const uint32_t arg = w[pos + 3u];
  if (mode == 0u) self.gs_invocations = arg ? arg : 1u;
  if (mode == 26u) { self.mesh_max_verts = arg ? arg : 3u; self.tess_out_verts = arg; }
  if (mode == 5270u) self.mesh_max_prims = arg ? arg : 1u; else if ((mode == 4461u || mode == 4462u) && (arg == 16u || arg == 32u)) self.float_ctrl_mask |= (uint8_t)((arg == 16u ? 1u : 2u) << (mode == 4462u ? 2u : 0u));
}

void apply_exec_mode_id(const SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t len,
                        uint32_t local_size_ids[3], bool &has_local_size_id,
                        bs_mem::Vec<std::pair<uint32_t, uint32_t>> &fp_fmd) {
  if (len < 3u || (self.entry_fn_id != 0u && w[pos + 1u] != self.entry_fn_id)) return;
  const uint32_t mode = w[pos + 2u];
  if (mode == 38u /* LocalSizeId */ && len >= 6u) {
    for (uint32_t d = 0u; d < 3u; d++) local_size_ids[d] = w[pos + 3u + d];
    has_local_size_id = true;
  } else if (mode == 6028u /* FPFastMathDefault */ && len >= 5u) {
    fp_fmd.push_back({w[pos + 3u], w[pos + 4u]});
  }
}

void finalize_fp_fast_math_defaults(SpvLowerer &self,
                                    const bs_mem::Vec<std::pair<uint32_t, uint32_t>> &fp_fmd) {
  for (const auto &kv : fp_fmd) {
    const uint32_t tid = kv.first, cid = kv.second;
    if (tid >= self.id_bound || cid >= self.consts.size() || !self.consts[cid].valid) continue;
    const uint32_t m = self.consts[cid].raw_u32;
    if ((m & 0x10u) == 0u && (m & 0x7000Fu) != 0x7000Fu) {
      const uint32_t bw = (self.types[tid].kind == STypeKind::Float) ? self.types[tid].bits : 32u;
      self.float_ctrl_mask |= (bw == 16u) ? 1u : 2u;
    }
  }
}

bool try_parse_type_op(SpvLowerer &self, const uint32_t *w, uint32_t pos, uint32_t op, uint32_t len, bool &ok) {
  ok = true;
  for (const SpvTypeParseEntry &e : kSpvTypeParseTable) {
    if (e.op != op) continue;
    if (len >= e.min_len && w[pos + 1u] < self.id_bound) {
      ok = e.fn(self, w, pos, len, e.kind);
    }
    return true;
  }
  return false;
}

struct RemapCtx {
  const bs_mem::Map<uint32_t, uint32_t> &rm;
  const bs_mem::Map<uint32_t, uint32_t> &val_bits;
  void map1(uint32_t *iw, uint32_t len, uint32_t k) const {
    if (k < len) {
      auto it = rm.find(iw[k]);
      if (it != rm.end()) iw[k] = it->second;
    }
  }
  void map_rng(uint32_t *iw, uint32_t len, uint32_t s, uint32_t e) const {
    for (uint32_t k = s; k < e && k < len; k++) map1(iw, len, k);
  }
};

using IdRemapFn = void (*)(uint32_t *iw, uint32_t len, const RemapCtx &rc);
void rm_none(uint32_t *, uint32_t, const RemapCtx &) {}
template <uint32_t S, uint32_t E> void rm_rng(uint32_t *iw, uint32_t len, const RemapCtx &rc) { rc.map_rng(iw, len, S, E); }
template <uint32_t K> void rm_skip(uint32_t *iw, uint32_t len, const RemapCtx &rc) {
  rc.map_rng(iw, len, 1u, K);
  rc.map_rng(iw, len, K + 1u, len);
}
void rm_all(uint32_t *iw, uint32_t len, const RemapCtx &rc) { rc.map_rng(iw, len, 1u, len); }
void rm_entry_pt(uint32_t *iw, uint32_t len, const RemapCtx &rc) {
  rc.map1(iw, len, 2u);
  uint32_t k = 3u;
  while (k < len) {
    uint32_t wv = iw[k++];
    if (((wv & 0xFFu) == 0u) || (((wv >> 8) & 0xFFu) == 0u) ||
        (((wv >> 16) & 0xFFu) == 0u) || (((wv >> 24) & 0xFFu) == 0u)) break;
  }
  rc.map_rng(iw, len, k, len);
}
void rm_grp_mdec(uint32_t *iw, uint32_t len, const RemapCtx &rc) {
  rc.map1(iw, len, 1u);
  for (uint32_t k = 2u; k < len; k += 2u) rc.map1(iw, len, k);
}
void rm_switch(uint32_t *iw, uint32_t len, const RemapCtx &rc) {
  uint32_t sw = 1u;
  auto it = rc.val_bits.find(iw[1u]);
  if (it != rc.val_bits.end() && it->second > 32u) sw = 2u;
  rc.map1(iw, len, 1u); rc.map1(iw, len, 2u);
  for (uint32_t k = 3u + sw; k < len; k += (sw + 1u)) rc.map1(iw, len, k);
}

struct SpvIdLayout {
  uint16_t  op;
  uint8_t   res_word;
  IdRemapFn fn;
};

/* Sorted ascending by op; any op not listed defaults to {res_word=2, fn=rm_all}. */
constexpr SpvIdLayout kSpvIdLayouts[] = {
  { 0u,    0u, rm_none },         /* OpNop */
  { 2u,    0u, rm_none },         /* OpSourceContinued */
  { 3u,    0u, rm_rng<3u, 4u> },  /* OpSource */
  { 4u,    0u, rm_none },         /* OpSourceExtension */
  { 5u,    0u, rm_rng<1u, 2u> },  /* OpName */
  { 6u,    0u, rm_rng<1u, 2u> },  /* OpMemberName */
  { 7u,    1u, rm_rng<1u, 2u> },  /* OpString */
  { 8u,    0u, rm_rng<1u, 2u> },  /* OpLine */
  { 10u,   0u, rm_none },         /* OpExtension */
  { 11u,   1u, rm_rng<1u, 2u> },  /* OpExtInstImport */
  { 12u,   2u, rm_skip<4u> },     /* OpExtInst */
  { 14u,   0u, rm_none },         /* OpMemoryModel */
  { 15u,   0u, rm_entry_pt },     /* OpEntryPoint */
  { 16u,   0u, rm_rng<1u, 2u> },  /* OpExecutionMode */
  { 17u,   0u, rm_none },         /* OpCapability */
  { 19u,   1u, rm_rng<1u, 2u> },  /* OpTypeVoid */
  { 20u,   1u, rm_rng<1u, 2u> },  /* OpTypeBool */
  { 21u,   1u, rm_rng<1u, 2u> },  /* OpTypeInt */
  { 22u,   1u, rm_rng<1u, 2u> },  /* OpTypeFloat */
  { 23u,   1u, rm_rng<1u, 3u> },  /* OpTypeVector */
  { 24u,   1u, rm_rng<1u, 3u> },  /* OpTypeMatrix */
  { 25u,   1u, rm_rng<1u, 3u> },  /* OpTypeImage */
  { 26u,   1u, rm_rng<1u, 2u> },  /* OpTypeSampler */
  { 27u,   1u, rm_rng<1u, 3u> },  /* OpTypeSampledImage */
  { 28u,   1u, rm_all },          /* OpTypeArray */
  { 29u,   1u, rm_rng<1u, 3u> },  /* OpTypeRuntimeArray */
  { 30u,   1u, rm_all },          /* OpTypeStruct */
  { 32u,   1u, rm_skip<2u> },     /* OpTypePointer */
  { 33u,   1u, rm_all },          /* OpTypeFunction */
  { 39u,   0u, rm_rng<1u, 2u> },  /* OpTypeForwardPointer */
  { 41u,   2u, rm_rng<1u, 3u> },  /* OpConstantTrue */
  { 42u,   2u, rm_rng<1u, 3u> },  /* OpConstantFalse */
  { 43u,   2u, rm_rng<1u, 3u> },  /* OpConstant */
  { 46u,   2u, rm_rng<1u, 3u> },  /* OpConstantNull */
  { 48u,   2u, rm_rng<1u, 3u> },  /* OpSpecConstantTrue */
  { 49u,   2u, rm_rng<1u, 3u> },  /* OpSpecConstantFalse */
  { 50u,   2u, rm_rng<1u, 3u> },  /* OpSpecConstant */
  { 52u,   2u, rm_skip<3u> },     /* OpSpecConstantOp */
  { 54u,   2u, rm_skip<3u> },     /* OpFunction */
  { 56u,   0u, rm_none },         /* OpFunctionEnd */
  { 59u,   2u, rm_skip<3u> },     /* OpVariable */
  { 61u,   2u, rm_rng<1u, 4u> },  /* OpLoad */
  { 62u,   0u, rm_rng<1u, 3u> },  /* OpStore */
  { 63u,   0u, rm_rng<1u, 3u> },  /* OpCopyMemory */
  { 64u,   0u, rm_rng<1u, 4u> },  /* OpCopyMemorySized */
  { 68u,   2u, rm_rng<1u, 4u> },  /* OpArrayLength */
  { 71u,   0u, rm_rng<1u, 2u> },  /* OpDecorate */
  { 72u,   0u, rm_rng<1u, 2u> },  /* OpMemberDecorate */
  { 73u,   1u, rm_rng<1u, 2u> },  /* OpDecorationGroup */
  { 74u,   0u, rm_all },          /* OpGroupDecorate */
  { 75u,   0u, rm_grp_mdec },     /* OpGroupMemberDecorate */
  { 79u,   2u, rm_rng<1u, 5u> },  /* OpVectorShuffle */
  { 81u,   2u, rm_rng<1u, 4u> },  /* OpCompositeExtract */
  { 82u,   2u, rm_rng<1u, 5u> },  /* OpCompositeInsert */
  { 87u,   2u, rm_skip<5u> },     /* OpImageSampleImplicitLod */
  { 88u,   2u, rm_skip<5u> },     /* OpImageSampleExplicitLod */
  { 89u,   2u, rm_skip<6u> },     /* OpImageSampleDrefImplicitLod */
  { 90u,   2u, rm_skip<6u> },     /* OpImageSampleDrefExplicitLod */
  { 91u,   2u, rm_skip<5u> },     /* OpImageSampleProjImplicitLod */
  { 92u,   2u, rm_skip<5u> },     /* OpImageSampleProjExplicitLod */
  { 93u,   2u, rm_skip<6u> },     /* OpImageSampleProjDrefImplicitLod */
  { 94u,   2u, rm_skip<6u> },     /* OpImageSampleProjDrefExplicitLod */
  { 95u,   2u, rm_skip<5u> },     /* OpImageFetch */
  { 96u,   2u, rm_skip<6u> },     /* OpImageGather */
  { 97u,   2u, rm_skip<6u> },     /* OpImageDrefGather */
  { 98u,   2u, rm_skip<5u> },     /* OpImageRead */
  { 99u,   0u, rm_skip<4u> },     /* OpImageWrite */
  { 218u,  0u, rm_none },         /* OpEmitVertex */
  { 219u,  0u, rm_none },         /* OpEndPrimitive */
  { 220u,  0u, rm_all },          /* OpEmitStreamVertex */
  { 221u,  0u, rm_all },          /* OpEndStreamPrimitive */
  { 224u,  0u, rm_all },          /* OpControlBarrier */
  { 225u,  0u, rm_all },          /* OpMemoryBarrier */
  { 228u,  0u, rm_all },          /* OpAtomicStore */
  { 246u,  0u, rm_rng<1u, 3u> },  /* OpLoopMerge */
  { 247u,  0u, rm_rng<1u, 2u> },  /* OpSelectionMerge */
  { 248u,  1u, rm_rng<1u, 2u> },  /* OpLabel */
  { 249u,  0u, rm_all },          /* OpBranch */
  { 250u,  0u, rm_rng<1u, 4u> },  /* OpBranchConditional */
  { 251u,  0u, rm_switch },       /* OpSwitch */
  { 252u,  0u, rm_none },         /* OpKill */
  { 253u,  0u, rm_none },         /* OpReturn */
  { 254u,  0u, rm_all },          /* OpReturnValue */
  { 255u,  0u, rm_none },         /* OpUnreachable */
  { 256u,  0u, rm_rng<1u, 2u> },  /* OpLifetimeStart */
  { 257u,  0u, rm_rng<1u, 2u> },  /* OpLifetimeStop */
  { 317u,  0u, rm_none },         /* OpNoLine */
  { 330u,  0u, rm_none },         /* OpModuleProcessed */
  { 331u,  0u, rm_skip<2u> },     /* OpExecutionModeId */
  { 332u,  0u, rm_skip<2u> },     /* OpDecorateId */
  { 349u,  2u, rm_skip<4u> },     /* OpGroupNonUniformIAdd */
  { 350u,  2u, rm_skip<4u> },     /* OpGroupNonUniformFAdd */
  { 351u,  2u, rm_skip<4u> },     /* OpGroupNonUniformIMul */
  { 352u,  2u, rm_skip<4u> },     /* OpGroupNonUniformFMul */
  { 353u,  2u, rm_skip<4u> },     /* OpGroupNonUniformSMin */
  { 354u,  2u, rm_skip<4u> },     /* OpGroupNonUniformUMin */
  { 355u,  2u, rm_skip<4u> },     /* OpGroupNonUniformFMin */
  { 356u,  2u, rm_skip<4u> },     /* OpGroupNonUniformSMax */
  { 357u,  2u, rm_skip<4u> },     /* OpGroupNonUniformUMax */
  { 358u,  2u, rm_skip<4u> },     /* OpGroupNonUniformFMax */
  { 359u,  2u, rm_skip<4u> },     /* OpGroupNonUniformBitwiseAnd */
  { 360u,  2u, rm_skip<4u> },     /* OpGroupNonUniformBitwiseOr */
  { 361u,  2u, rm_skip<4u> },     /* OpGroupNonUniformBitwiseXor */
  { 362u,  2u, rm_skip<4u> },     /* OpGroupNonUniformLogicalAnd */
  { 363u,  2u, rm_skip<4u> },     /* OpGroupNonUniformLogicalOr */
  { 364u,  2u, rm_skip<4u> },     /* OpGroupNonUniformLogicalXor */
  { 4416u, 0u, rm_none },         /* OpTerminateInvocation */
  { 4445u, 0u, rm_all },          /* OpTraceRayKHR */
  { 4446u, 0u, rm_all },          /* OpExecuteCallableKHR */
  { 4448u, 0u, rm_none },         /* OpIgnoreIntersectionKHR */
  { 4449u, 0u, rm_none },         /* OpTerminateRayKHR */
  { 4450u, 2u, rm_rng<1u, 5u> },  /* OpSDot */
  { 4451u, 2u, rm_rng<1u, 5u> },  /* OpUDot */
  { 4452u, 2u, rm_rng<1u, 5u> },  /* OpSUDot */
  { 4453u, 2u, rm_rng<1u, 6u> },  /* OpSDotAccSat */
  { 4454u, 2u, rm_rng<1u, 6u> },  /* OpUDotAccSat */
  { 4455u, 2u, rm_rng<1u, 6u> },  /* OpSUDotAccSat */
  { 4472u, 1u, rm_rng<1u, 2u> },  /* OpTypeRayQueryKHR */
  { 4473u, 0u, rm_all },          /* OpRayQueryInitializeKHR */
  { 4474u, 0u, rm_all },          /* OpRayQueryTerminateKHR */
  { 4475u, 0u, rm_all },          /* OpRayQueryGenerateIntersectionKHR */
  { 4476u, 0u, rm_all },          /* OpRayQueryConfirmIntersectionKHR */
  { 5294u, 0u, rm_all },          /* OpEmitMeshTasksEXT */
  { 5295u, 0u, rm_all },          /* OpSetMeshOutputsEXT */
  { 5341u, 1u, rm_rng<1u, 2u> },  /* OpTypeAccelerationStructureKHR */
  { 5380u, 0u, rm_none },         /* OpDemoteToHelperInvocation */
  { 5630u, 0u, rm_all },          /* OpAssumeTrueKHR */
  { 5632u, 0u, rm_rng<1u, 2u> },  /* OpDecorateString */
  { 5633u, 0u, rm_rng<1u, 2u> },  /* OpMemberDecorateString */
};

consteval bool verify_id_layouts() {
  constexpr size_t N = sizeof(kSpvIdLayouts) / sizeof(kSpvIdLayouts[0]);
  for (size_t i = 0; i < N; ++i) {
    if (!kSpvIdLayouts[i].fn) return false;
    if (i > 0 && kSpvIdLayouts[i].op <= kSpvIdLayouts[i - 1].op) return false;
  }
  return true;
}
static_assert(verify_id_layouts(), "kSpvIdLayouts unsorted or null");

const SpvIdLayout *lookup_id_layout(uint32_t op) {
  size_t lo = 0u, hi = sizeof(kSpvIdLayouts) / sizeof(kSpvIdLayouts[0]);
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2u;
    if (kSpvIdLayouts[mid].op == op) return &kSpvIdLayouts[mid];
    if (kSpvIdLayouts[mid].op < op) lo = mid + 1u;
    else hi = mid;
  }
  return nullptr;
}

bool compact_sparse_spv_ids(const uint32_t *w, uint32_t wc,
                            bs_mem::Vec<uint32_t> &out_words, uint32_t &out_bound) {
  bs_mem::Map<uint32_t, uint32_t> rm, ty_bits, val_bits;
  uint32_t next_id = 1u;
  SpvCursor cur;
  if (!spv_cursor_init(&cur, w, wc)) return false;
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    const SpvIdLayout *ly = lookup_id_layout(ins.op);
    uint32_t ridx = ly ? ly->res_word : (ins.len >= 3u ? 2u : 0u);
    if (ridx != 0u && ridx < ins.len) {
      uint32_t rid = w[ins.pos + ridx];
      if (rid != 0u && rm.find(rid) == rm.end()) rm[rid] = next_id++;
    }
    if (ins.op == 21u && ins.len >= 3u) ty_bits[w[ins.pos + 1u]] = w[ins.pos + 2u];
    else if (ridx == 2u && ins.len >= 3u) {
      auto it = ty_bits.find(w[ins.pos + 1u]);
      if (it != ty_bits.end()) val_bits[w[ins.pos + 2u]] = it->second;
    }
  }
  if (cur.error || next_id > 262144u) return false;
  out_words.assign(w, w + wc);
  out_words[3] = next_id;
  if (!spv_cursor_init(&cur, out_words.data(), wc)) return false;
  RemapCtx rc{rm, val_bits};
  while (spv_cursor_next(&cur, &ins)) {
    const SpvIdLayout *ly = lookup_id_layout(ins.op);
    (ly ? ly->fn : rm_all)(&out_words[ins.pos], ins.len, rc);
  }
  out_bound = next_id;
  return !cur.error;
}

bs_mem::Str decode_spv_str(const uint32_t *w, uint32_t nwords) {
  bs_mem::Str s;
  for (uint32_t i = 0u; i < nwords; i++) {
    uint32_t v = w[i];
    for (uint32_t b = 0u; b < 4u; b++) {
      char ch = static_cast<char>((v >> (b * 8u)) & 0xFFu);
      if (ch == '\0') return s;
      s.push_back(ch);
    }
  }
  return s;
}

uint16_t f64_to_f16_rte_bits(double dv) {
  uint64_t u = std::bit_cast<uint64_t>(dv);
  uint16_t s = static_cast<uint16_t>((u >> 48) & 0x8000u);
  int32_t e64 = static_cast<int32_t>((u >> 52) & 0x7FFu);
  uint64_t m64 = u & 0x000FFFFFFFFFFFFFull;
  if (e64 == 0x7FF) return static_cast<uint16_t>(s | (m64 ? 0x7E00u : 0x7C00u));
  int32_t e16 = e64 - 1008;
  if (e16 >= 31) return static_cast<uint16_t>(s | 0x7C00u);
  if (e16 > 0) {
    uint64_t q = m64 >> 42, rem = m64 & ((1ull << 42) - 1ull), half = 1ull << 41;
    uint64_t inc = (rem > half || (rem == half && (q & 1ull))) ? 1ull : 0ull;
    return static_cast<uint16_t>(s | static_cast<uint16_t>((e16 << 10) + static_cast<int32_t>(q + inc)));
  }
  if (e16 < -10) return s;
  uint64_t sig = m64 | (1ull << 52);
  uint32_t sh = static_cast<uint32_t>(43 - e16);
  uint64_t q = sig >> sh, rem = sig & ((1ull << sh) - 1ull), half = 1ull << (sh - 1u);
  uint64_t inc = (rem > half || (rem == half && (q & 1ull))) ? 1ull : 0ull;
  return static_cast<uint16_t>(s | static_cast<uint16_t>(q + inc));
}

uint32_t quantize_f32_to_f16_u32(uint32_t u) {
  uint16_t h = std::bit_cast<uint16_t>(static_cast<__fp16>(std::bit_cast<float>(u)));
  if ((h & 0x7C00u) == 0u) h &= 0x8000u;
  return std::bit_cast<uint32_t>(static_cast<float>(std::bit_cast<__fp16>(h)));
}

int64_t sext_u64_bits(uint64_t u, uint32_t bits) {
  return (bits == 8u) ? (int64_t)(int8_t)(u & 0xFFu) : (bits == 16u) ? (int64_t)(int16_t)(u & 0xFFFFu)
       : (bits == 32u) ? (int64_t)(int32_t)(u & 0xFFFFFFFFu) : (int64_t)u;
}

uint64_t zext_u64_bits(uint64_t u, uint32_t bits) {
  return (bits == 8u) ? (u & 0xFFull) : (bits == 16u) ? (u & 0xFFFFull) : (bits == 32u) ? (u & 0xFFFFFFFFull) : u;
}

bool fold_spec_composite(SpvLowerer &self, uint32_t pos, uint32_t len, uint32_t rtid, uint32_t cid, uint32_t sop) {
  const uint32_t *w = self.words;
  auto valid_c = [&](uint32_t ai) -> bool {
    if (pos + 4u + ai >= pos + len) return false;
    uint32_t aid = w[pos + 4u + ai];
    return aid < self.consts.size() && self.consts[aid].valid && (aid >= self.id_bound || self.spec_ubo_slot[aid] < 0);
  };
  if (sop == OpCompositeExtract && len >= 6u && valid_c(0u)) {
    const SConst *cur = &self.consts[w[pos + 4u]];
    for (uint32_t k = 5u; k < len; k++) {
      if (cur->is_null || cur->is_undef) {
        self.consts[cid] = SConst{}; self.consts[cid].valid = true; self.consts[cid].type_id = rtid;
        self.consts[cid].is_null = cur->is_null; self.consts[cid].is_undef = cur->is_undef;
        return true;
      }
      uint32_t idx = w[pos + k];
      if (idx >= cur->elems.size() || cur->elems[idx] >= self.consts.size() || !self.consts[cur->elems[idx]].valid) return false;
      cur = &self.consts[cur->elems[idx]];
    }
    self.consts[cid] = *cur; self.consts[cid].type_id = rtid;
    return true;
  }
  if (sop == OpCompositeInsert && len == 7u && valid_c(0u) && valid_c(1u)) {
    uint32_t idx = w[pos + 6u];
    const SConst &b = self.consts[w[pos + 5u]];
    if (idx >= b.elems.size()) return false;
    self.consts[cid] = b; self.consts[cid].type_id = rtid; self.consts[cid].elems[idx] = w[pos + 4u];
    return true;
  }
  if (sop == OpVectorShuffle && len >= 7u && valid_c(0u) && valid_c(1u)) {
    const SConst a = self.consts[w[pos + 4u]], b = self.consts[w[pos + 5u]];
    uint32_t n0 = self.types[a.type_id].count, n1 = self.types[b.type_id].count;
    if (n0 == 0u || n1 == 0u) return false;
    self.consts[cid] = SConst{}; self.consts[cid].valid = true; self.consts[cid].type_id = rtid;
    uint32_t etid = self.types[rtid].elem;
    for (uint32_t k = 6u; k < len; k++) {
      uint32_t si = w[pos + k];
      if (si < n0 && si < a.elems.size()) self.consts[cid].elems.push_back(a.elems[si]);
      else if (si >= n0 && si < n0 + n1 && (si - n0) < b.elems.size()) self.consts[cid].elems.push_back(b.elems[si - n0]);
      else {
        SConst sc{}; sc.valid = true; sc.type_id = etid; sc.is_undef = true;
        self.consts[cid].elems.push_back((uint32_t)self.consts.size());
        self.consts.push_back(sc);
      }
    }
    return true;
  }
  if (sop == OpQuantizeToF16 && valid_c(0u) && self.types[rtid].kind == STypeKind::Vec) {
    const SConst a = self.consts[w[pos + 4u]];
    self.consts[cid] = SConst{}; self.consts[cid].valid = true; self.consts[cid].type_id = rtid;
    uint32_t etid = self.types[rtid].elem;
    for (uint32_t eid : a.elems) {
      if (eid >= self.consts.size() || !self.consts[eid].valid) return false;
      SConst sc{}; sc.valid = true; sc.type_id = etid;
      sc.raw_u32 = quantize_f32_to_f16_u32(self.consts[eid].raw_u32); sc.raw_u64 = sc.raw_u32;
      self.consts[cid].elems.push_back((uint32_t)self.consts.size()); self.consts.push_back(sc);
    }
    return true;
  }
  return false;
}

}  // namespace

const SpvInputBuiltinSpec *spv_lookup_input_builtin(uint32_t builtin, uint32_t stage) {
  if (stage >= 16u) return nullptr;
  const uint16_t sbit = (uint16_t)(1u << stage);
  for (const SpvInputBuiltinSpec &e : kSpvInputBuiltins) {
    if (e.builtin == builtin && (e.stage_mask & sbit) != 0u) return &e;
  }
  return nullptr;
}

const SpvAluEntry *spv_lookup_alu(uint32_t op) {
  if (op < kSpvAluBase) return nullptr;
  const uint32_t idx = op - kSpvAluBase;
  return (idx < kSpvAluCount && kSpvAluTable[idx].kind != SpvAluKind::None) ? &kSpvAluTable[idx] : nullptr;
}

bool SpvLowerer::eval_spec_const_op(uint32_t pos, uint32_t len, uint32_t rtid, uint32_t cid, uint32_t sop) {
  if (fold_spec_composite(*this, pos, len, rtid, cid, sop)) return true;
  const uint32_t *w = words;
  const SType &rt = types[rtid];
  auto get_c = [&](uint32_t ai, SConst &o) -> bool {
    if (pos + 4u + ai >= pos + len) return false;
    uint32_t aid = w[pos + 4u + ai];
    if (aid >= consts.size() || !consts[aid].valid || (aid < id_bound && spec_ubo_slot[aid] >= 0)) return false;
    o = consts[aid]; return true;
  };
  auto get_f64 = [&](const SConst &sc) -> double {
    uint32_t ab = types[sc.type_id].bits;
    if (ab == 16u) return (double)static_cast<float>(std::bit_cast<__fp16>((uint16_t)sc.raw_u32));
    return (ab == 64u) ? std::bit_cast<double>(sc.raw_u64) : (double)std::bit_cast<float>(sc.raw_u32);
  };
  auto put_flt = [&](double dv) -> uint64_t {
    if (rt.bits == 16u) return (uint64_t)f64_to_f16_rte_bits(dv);
    return (rt.bits == 64u) ? std::bit_cast<uint64_t>(dv) : (uint64_t)std::bit_cast<uint32_t>((float)dv);
  };
  bool folded = false;
  uint64_t r64 = 0ull;
  SConst a, b, c;
  if (sop == OpQuantizeToF16 && get_c(0u, a) && rt.kind == STypeKind::Float) {
    r64 = quantize_f32_to_f16_u32(a.raw_u32); folded = true;
  } else if (sop == OpSelect && get_c(0u, a) && get_c(1u, b) && get_c(2u, c) &&
             (rt.kind == STypeKind::Int || rt.kind == STypeKind::Float || rt.kind == STypeKind::Bool)) {
    r64 = a.raw_u32 ? b.raw_u64 : c.raw_u64; folded = true;
  }
  const SpvAluEntry *ae = folded ? nullptr : spv_lookup_alu(sop);
  if (ae && ae->kind == SpvAluKind::Unary && get_c(0u, a)) {
    if (ae->aux == 0u && rt.kind == STypeKind::Int)        { r64 = (uint64_t)(-sext_u64_bits(a.raw_u64, rt.bits)); folded = true; }
    else if (ae->aux == 1u && rt.kind == STypeKind::Float) { r64 = put_flt(-get_f64(a)); folded = true; }
    else if (ae->aux == 2u && rt.kind == STypeKind::Bool)  { r64 = a.raw_u32 ? 0ull : 1ull; folded = true; }
    else if (ae->aux == 3u && rt.kind == STypeKind::Int)   { r64 = zext_u64_bits(~a.raw_u64, rt.bits); folded = true; }
  } else if (ae && (ae->kind == SpvAluKind::CastDirect || ae->kind == SpvAluKind::CastIntWidth ||
                    ae->kind == SpvAluKind::CastFltWidth) && get_c(0u, a)) {
    uint32_t sb = types[a.type_id].bits;
    if ((ae->kind == SpvAluKind::CastIntWidth || ae->mir_op == Op::BitCast) && (rt.kind == STypeKind::Int || rt.kind == STypeKind::Float)) {
      r64 = (ae->flags & kSpvAluSigned) ? (uint64_t)sext_u64_bits(a.raw_u64, sb) : zext_u64_bits(a.raw_u64, sb); folded = true;
    } else if (ae->kind == SpvAluKind::CastFltWidth && rt.kind == STypeKind::Float) {
      r64 = put_flt(get_f64(a)); folded = true;
    } else if ((ae->mir_op == Op::SIToFP || ae->mir_op == Op::UIToFP) && rt.kind == STypeKind::Float) {
      r64 = put_flt((ae->flags & kSpvAluSigned) ? (double)sext_u64_bits(a.raw_u64, sb) : (double)zext_u64_bits(a.raw_u64, sb)); folded = true;
    } else if ((ae->mir_op == Op::FPToSI || ae->mir_op == Op::FPToUI) && rt.kind == STypeKind::Int) {
      double dv = get_f64(a); r64 = (ae->flags & kSpvAluSigned) ? (uint64_t)(int64_t)dv : (uint64_t)dv; folded = true;
    }
  } else if (ae && get_c(0u, a) && get_c(1u, b)) {
    if ((ae->kind == SpvAluKind::IntBinop || ae->kind == SpvAluKind::ShiftBinop) && rt.kind == STypeKind::Int &&
        (rt.bits == 8u || rt.bits == 16u || rt.bits == 32u || rt.bits == 64u)) {
      uint64_t ua = zext_u64_bits(a.raw_u64, rt.bits), ub = zext_u64_bits(b.raw_u64, rt.bits);
      int64_t  sa = sext_u64_bits(a.raw_u64, rt.bits), sb = sext_u64_bits(b.raw_u64, rt.bits);
      if (ae->flags & kSpvAluSMod) {
        if (sb) { int64_t rem = sa % sb; r64 = (uint64_t)((rem && ((rem < 0) != (sb < 0))) ? rem + sb : rem); folded = true; }
      } else {
        const size_t fi = static_cast<size_t>(ae->mir_op) - static_cast<size_t>(Op::Add);
        if (fi < 13u) folded = kIntFoldFns[fi](ua, ub, sa, sb, (uint32_t)(ub & (rt.bits - 1u)), r64);
      }
    } else if (ae->kind == SpvAluKind::FltBinop && (ae->flags & kSpvAluFp64Arith) && rt.kind == STypeKind::Float) {
      r64 = put_flt(kFltFoldFns[ae->aux](get_f64(a), get_f64(b))); folded = true;
    } else if (rt.kind == STypeKind::Bool) {
      if (ae->kind == SpvAluKind::LogicBinop) {
        r64 = (ae->mir_op == Op::Or) ? ((a.raw_u32 != 0u) || (b.raw_u32 != 0u)) : ((a.raw_u32 != 0u) && (b.raw_u32 != 0u)); folded = true;
      } else if (ae->kind == SpvAluKind::ICmp && (ae->flags & kSpvAluBoolCmp)) {
        r64 = (ae->pred == (uint8_t)ICmpPred::Eq) ? ((a.raw_u32 != 0u) == (b.raw_u32 != 0u)) : ((a.raw_u32 != 0u) != (b.raw_u32 != 0u)); folded = true;
      } else if (ae->kind == SpvAluKind::ICmp) {
        uint32_t atb = types[a.type_id].bits;
        const size_t ci = static_cast<size_t>(ae->pred) - kICmpFoldBase;
        if (ci < 10u) { r64 = kICmpFoldFns[ci](zext_u64_bits(a.raw_u64, atb), zext_u64_bits(b.raw_u64, atb), sext_u64_bits(a.raw_u64, atb), sext_u64_bits(b.raw_u64, atb)); folded = true; }
      }
    }
  }
  if (!folded) return false;
  consts[cid].valid = true; consts[cid].type_id = rtid; consts[cid].is_bool = (rt.kind == STypeKind::Bool);
  r64 = (rt.kind == STypeKind::Int) ? zext_u64_bits(r64, rt.bits) : r64;
  consts[cid].raw_u32 = (uint32_t)r64; consts[cid].raw_u64 = r64;
  return true;
}

bool SpvLowerer::try_bind_spec_ubo_const(uint32_t cid, uint32_t tid) {
  if (!spec_ubo.eligible || dec_spec_id[cid] < 0) return false;
  for (uint32_t k = 0u; k < spec_ubo.count; k++) {
    if (spec_ubo.spec_ids[k] == (uint32_t)dec_spec_id[cid]) {
      spec_ubo_slot[cid] = (int32_t)k;
      spec_ubo_type[cid] = tid;
      uses_spec_ubo = true;
      return true;
    }
  }
  return false;
}

static bool struct_has_per_prim_member(const SpvLowerer &self, uint32_t tid) {
  if (tid < self.id_bound && self.types[tid].kind == STypeKind::Array) tid = self.types[tid].elem;
  if (tid >= self.id_bound || self.types[tid].kind != STypeKind::Struct) return false;
  for (bool mp : self.types[tid].member_per_primitive) { if (mp) return true; }
  return false;
}

static void init_parse_dec_vecs(SpvLowerer &self, uint32_t n) {
  self.types.resize(n); self.consts.resize(n); self.vars.resize(n); self.var_uses_dref.assign(n, 0u);
  self.dec_spec_id.assign(n, -1); self.dec_location.assign(n, -1); self.dec_binding.assign(n, -1);
  self.dec_component.assign(n, 0u); self.dec_index.assign(n, 0u); self.dec_set.assign(n, 0);
  self.dec_input_att_idx.assign(n, -1);
  self.dec_builtin.assign(n, -1); self.dec_array_stride.assign(n, 0u); self.dec_fp_rounding.assign(n, -1);
  self.dec_flat.assign(n, false); self.dec_nopersp.assign(n, false);
  self.dec_centroid.assign(n, false); self.dec_sample.assign(n, false);
  self.dec_per_primitive.assign(n, false); self.dec_patch.assign(n, false);
  self.dec_buffer_block.assign(n, false); self.dec_no_contract.assign(n, false);
  self.dec_coherent.assign(n, false); self.dec_non_readable.assign(n, false);
  self.dec_xfb_buf.assign(n, -1); self.dec_xfb_stride.assign(n, 0u);
  self.dec_xfb_offset.assign(n, -1); self.dec_xfb_stream.assign(n, 0u);
  self.spec_ubo_slot.assign(n, -1); self.spec_ubo_type.assign(n, 0u); self.hw_fc_slot.assign(n, -1);
}

static void apply_var_decs(const SpvLowerer &self, SVar &v, uint32_t vid, uint32_t stage) {
  v.location = self.dec_location[vid]; v.component = self.dec_component[vid];
  v.index = self.dec_index[vid]; v.binding = self.dec_binding[vid];
  v.desc_set = self.dec_set[vid]; v.input_att_idx = self.dec_input_att_idx[vid];
  v.builtin = self.dec_builtin[vid];
  v.flat = self.dec_flat[vid] || (stage == 1u && self.dec_per_primitive[vid]);
  v.nopersp = self.dec_nopersp[vid]; v.centroid = self.dec_centroid[vid]; v.sample = self.dec_sample[vid];
  v.per_primitive = self.dec_per_primitive[vid] || struct_has_per_prim_member(self, v.val_type_id);
  v.is_patch = self.dec_patch[vid];
  v.coherent = self.dec_coherent[vid] ||
      (v.val_type_id < self.id_bound && self.types[v.val_type_id].has_coherent_member);
  v.non_readable = self.dec_non_readable[vid];
  v.xfb_buf = self.dec_xfb_buf[vid]; v.xfb_stride = self.dec_xfb_stride[vid];
  v.xfb_offset = self.dec_xfb_offset[vid]; v.xfb_stream = self.dec_xfb_stream[vid];
  if (!v.is_patch && v.val_type_id < self.id_bound) {
    for (bool mp : self.types[v.val_type_id].member_patch) if (mp) { v.is_patch = true; break; }
  }
}

bool SpvLowerer::parse(const uint32_t *w, uint32_t wc, const LowerOpts &opts) {
    compacted_words.clear(); non_semantic_ext_ids.clear(); entry_iface.clear();
    glsl_ext_id = 0u; entry_fn_id = 0u; has_multi_entry = false; has_buffer_block_ssbo = false; task_payload_atomic = false;
    tess_out_verts = 0u; tess_domain = 0xFFu; tess_spacing = 0xFFu; tess_ccw = 0xFFu; tess_point_mode = 0u; has_xfb_mode = 0u; float_ctrl_mask = 0u;
    if (!w || wc < 6u || w[0] != kSpvMagic) AIR_FAIL("bad_magic", 0u);
    id_bound = w[3];
    if (id_bound == 0u || id_bound > 0x400000u) AIR_FAIL("id_bound", id_bound);
    if (id_bound > 65536u) {
      if (!compact_sparse_spv_ids(w, wc, compacted_words, id_bound)) AIR_FAIL("id_bound", w[3]);
      w = compacted_words.data();
    }
    words = w;
    word_count = wc;

    init_parse_dec_vecs(*this, id_bound);
    uses_hw_fc = false; deferred_spec_ops.clear(); is_deferred_spec_op.assign(id_bound, 0u);
    spec_ubo = {}; uses_spec_ubo = false;
    if (opts.spec_ubo_mode) {
      p_vk_kit_spirv_spv_analyze_spec_ubo(w, wc, opts.stage, &spec_ubo);
    }

    if (opts.specs && opts.spec_count > 0u) {
      uint32_t n = std::min(opts.spec_count, P_VK_BIND_MAX_SPECS);
      for (uint32_t i = 0u; i < n; i++) {
        spec_overrides[opts.specs[i].constant_id] = opts.specs[i].value_u64;
      }
    }

    uint32_t want_em = (opts.stage < 14u) ? kStageExecModel[opts.stage] : 5u;
    uint32_t local_size_ids[3] = { 0u, 0u, 0u }, wg_size_const_id = 0u, ep_count = 0u;
    bool has_local_size_id = false;
    bs_mem::Vec<std::pair<uint32_t, uint32_t>> fp_fmd;
    bs_mem::Map<uint32_t, bs_mem::Vec<SpvRawDec>> dec_groups;
    SpvCursor cur;
    if (!spv_cursor_init(&cur, w, wc)) AIR_FAIL("bad_magic", 0u);
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      uint32_t pos = ins.pos, op = ins.op, len = ins.len;

      switch (op) {
        case OpCapability:
          break;
        case OpExtInstImport:
          if (len >= 3u) {
            bs_mem::Str nm = decode_spv_str(&w[pos + 2u], len - 2u);
            if (nm == "GLSL.std.450") glsl_ext_id = w[pos + 1u];
            else if (nm.rfind("NonSemantic.", 0) == 0) non_semantic_ext_ids.insert(w[pos + 1u]);
          }
          break;
        case OpEntryPoint:
          if (++ep_count > 1u) has_multi_entry = true;
          if (len >= 4u && w[pos + 1u] == want_em &&
              ((opts.spv_entry_name && opts.spv_entry_name[0]) ? decode_spv_str(&w[pos + 3u], len - 3u) == opts.spv_entry_name : entry_fn_id == 0u)) {
            entry_fn_id = w[pos + 2u]; entry_iface.clear();
            uint32_t ek = 3u;
            while (ek < len) { uint32_t sw = w[pos + ek++]; if (!(sw & 0xFFu) || !(sw & 0xFF00u) || !(sw & 0xFF0000u) || !(sw & 0xFF000000u)) break; }
            while (ek < len) entry_iface.insert(w[pos + ek++]);
          }
          break;
        case OpExecutionMode: apply_exec_mode(*this, w, pos, len); break;
        case 331u: apply_exec_mode_id(*this, w, pos, len, local_size_ids, has_local_size_id, fp_fmd); break;
        case OpConstantTrue:
        case OpSpecConstantTrue:
        case OpConstantFalse:
        case OpSpecConstantFalse:
          if (len >= 3u && w[pos + 2u] < id_bound) {
            uint32_t cid = w[pos + 2u];
            bool is_spec = (op == OpSpecConstantTrue || op == OpSpecConstantFalse);
            if (is_spec && try_bind_spec_ubo_const(cid, w[pos + 1u])) break;
            consts[cid].valid = true;
            consts[cid].type_id = w[pos + 1u];
            consts[cid].is_bool = true;
            consts[cid].raw_u32 = (op == OpConstantTrue || op == OpSpecConstantTrue) ? 1u : 0u;
            if (is_spec && dec_spec_id[cid] >= 0) {
              if (opts.hw_spec_const_mode) { hw_fc_slot[cid] = dec_spec_id[cid]; uses_hw_fc = true; }
              else {
                auto it = spec_overrides.find((uint32_t)dec_spec_id[cid]);
                if (it != spec_overrides.end()) consts[cid].raw_u32 = it->second ? 1u : 0u;
              }
            }
          }
          break;
        case OpConstant:
        case OpSpecConstant:
          if (len >= 4u && w[pos + 2u] < id_bound) {
            uint32_t cid = w[pos + 2u];
            if (op == OpSpecConstant && try_bind_spec_ubo_const(cid, w[pos + 1u])) break;
            consts[cid].valid = true;
            consts[cid].type_id = w[pos + 1u];
            consts[cid].raw_u32 = w[pos + 3u];
            consts[cid].raw_u64 = (len >= 5u)
                ? ((uint64_t)w[pos + 3u] | ((uint64_t)w[pos + 4u] << 32))
                : (uint64_t)w[pos + 3u];
            if (op == OpSpecConstant && dec_spec_id[cid] >= 0) {
              const SType &ct = types[w[pos + 1u]];
              if (opts.hw_spec_const_mode &&
                  (ct.kind == STypeKind::Int || ct.kind == STypeKind::Float) && ct.bits == 32u) {
                hw_fc_slot[cid] = dec_spec_id[cid];
                uses_hw_fc = true;
              } else {
                auto it = spec_overrides.find((uint32_t)dec_spec_id[cid]);
                if (it != spec_overrides.end()) {
                  consts[cid].raw_u32 = (uint32_t)it->second;
                  consts[cid].raw_u64 = it->second;
                }
              }
            }
          }
          break;
        case 52u: { /* OpSpecConstantOp: static fold, or defer to runtime entry ALU when touching hw_fc/spec_ubo */
          if (len < 4u || w[pos + 2u] >= id_bound) AIR_FAIL("spec_const_op", 52);
          uint32_t rtid = w[pos + 1u], cid = w[pos + 2u], sop = w[pos + 3u];
          uint32_t nargs = (len > 4u) ? (len - 4u) : 0u;
          auto is_dyn_spec = [&](uint32_t aid) {
            return aid < id_bound && (hw_fc_slot[aid] >= 0 || spec_ubo_slot[aid] >= 0 || is_deferred_spec_op[aid]);
          };
          bool touches_dyn = false;
          for (uint32_t ai = 0u; ai < nargs; ai++) {
            uint32_t aid = w[pos + 4u + ai];
            if ((sop == 79u && ai >= 2u) || (sop == 81u && ai >= 1u) || (sop == 82u && ai >= 2u)) break;
            if (is_dyn_spec(aid)) { touches_dyn = true; break; }
          }
          if (touches_dyn) {
            DeferredSpecOp d{};
            d.rtid = rtid; d.cid = cid; d.sop = sop; d.nargs = nargs;
            d.args.assign(w + pos + 4u, w + pos + 4u + nargs);
            deferred_spec_ops.push_back(std::move(d));
            is_deferred_spec_op[cid] = 1u;
            break;
          }
          if (!eval_spec_const_op(pos, len, rtid, cid, sop)) AIR_FAIL("spec_const_op", sop);
          break;
        }
        case OpConstantNull:
          if (len >= 3u && w[pos + 2u] < id_bound) {
            uint32_t cid = w[pos + 2u];
            consts[cid].valid = true;
            consts[cid].type_id = w[pos + 1u];
            consts[cid].is_null = true;
            consts[cid].is_bool = (w[pos + 1u] < id_bound && types[w[pos + 1u]].kind == STypeKind::Bool);
          }
          break;
        case OpConstantComposite:
        case OpSpecConstantComposite:
          if (len >= 4u && w[pos + 2u] < id_bound) {
            uint32_t cid = w[pos + 2u];
            bool touches_dyn = false;
            if (op == OpSpecConstantComposite) {
              for (uint32_t k = 3u; k < len; k++) {
                uint32_t eid = w[pos + k];
                if (eid < id_bound && (hw_fc_slot[eid] >= 0 || spec_ubo_slot[eid] >= 0 || is_deferred_spec_op[eid])) {
                  touches_dyn = true;
                  break;
                }
              }
            }
            if (touches_dyn) {
              DeferredSpecOp d{};
              d.rtid = w[pos + 1u]; d.cid = cid; d.sop = OpSpecConstantComposite; d.nargs = len - 3u;
              d.args.assign(w + pos + 3u, w + pos + len);
              deferred_spec_ops.push_back(std::move(d));
              is_deferred_spec_op[cid] = 1u;
            } else {
              consts[cid].valid = true;
              consts[cid].type_id = w[pos + 1u];
              for (uint32_t k = 3u; k < len; k++) consts[cid].elems.push_back(w[pos + k]);
            }
            if (dec_builtin[cid] == 25 /* BuiltIn WorkgroupSize */) {
              wg_size_const_id = cid;
            }
          }
          break;
        case OpUndef:
          if (len >= 3u && w[pos + 2u] < id_bound) {
            uint32_t cid = w[pos + 2u];
            consts[cid].valid = true;
            consts[cid].type_id = w[pos + 1u];
            consts[cid].is_undef = true;
          }
          break;
        case OpVariable:
          if (len >= 4u && w[pos + 2u] < id_bound && w[pos + 3u] != kScFunction) {
            uint32_t vid = w[pos + 2u];
            uint32_t ptid = w[pos + 1u];
            if (ptid >= id_bound || types[ptid].kind != STypeKind::Ptr) return false;
            SVar &v = vars[vid];
            v.valid = true;
            v.ptr_type_id = ptid;
            v.val_type_id = types[ptid].elem;
            v.sc = w[pos + 3u];
            apply_var_decs(*this, v, vid, opts.stage);
            if (len >= 5u) v.init_id = w[pos + 4u];
          }
          break;
        case OpFunction: {
          if (!scan_module_functions(*this, cur, ins)) return false;
          goto done_header;
        }
        default: {
          bool sub_ok = true;
          if (try_parse_type_op(*this, w, pos, op, len, sub_ok)) {
            if (!sub_ok) return false;
          } else if (try_parse_decorate_op(*this, w, pos, op, len, dec_groups, sub_ok) && !sub_ok) {
            return false;
          }
          break;
        }
      }
    }
    if (cur.error) return false;
  done_header:
    finalize_fp_fast_math_defaults(*this, fp_fmd);
    for (uint32_t vid = 1u; vid < id_bound; vid++) {
      if (vars[vid].valid && vars[vid].sc == kScUniform && is_var_ssbo(vid)) { has_buffer_block_ssbo = true; break; }
    }
    if (opts.stage == 2u || opts.stage == 5u || opts.stage == 6u) {
      if (has_local_size_id) {
        for (uint32_t d = 0u; d < 3u; d++) {
          uint32_t eid = local_size_ids[d];
          if (eid >= id_bound || !consts[eid].valid || spec_ubo_slot[eid] >= 0) {
            AIR_FAIL("local_size_id", eid);
          }
          local_size[d] = consts[eid].raw_u32 ? consts[eid].raw_u32 : 1u;
        }
      } else if (wg_size_const_id != 0u && wg_size_const_id < id_bound &&
                 consts[wg_size_const_id].elems.size() >= 3u) {
        for (uint32_t d = 0u; d < 3u; d++) {
          uint32_t eid = consts[wg_size_const_id].elems[d];
          if (eid >= id_bound || !consts[eid].valid || spec_ubo_slot[eid] >= 0) {
            AIR_FAIL("wg_size_spec", eid);
          }
          local_size[d] = consts[eid].raw_u32 ? consts[eid].raw_u32 : 1u;
        }
      }
      if (opts.out_wg) {
        opts.out_wg[0] = local_size[0];
        opts.out_wg[1] = local_size[1];
        opts.out_wg[2] = local_size[2];
      }
    }
    return entry_fn_id != 0u;
  }

bool SpvLowerer::locate_entry_span(uint32_t &out_fn_pos, uint32_t &out_fn_end) const {
  out_fn_pos = 0u;
  out_fn_end = 0u;
  SpvCursor cur;
  if (!spv_cursor_init(&cur, words, word_count)) return false;
  bool in_entry = false;
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (ins.op == OpFunction && ins.len >= 3u && words[ins.pos + 2u] == entry_fn_id) {
      in_entry = true;
      out_fn_pos = cur.pos;
    } else if (in_entry && ins.op == OpFunctionEnd) {
      out_fn_end = ins.pos;
      break;
    }
  }
  return !cur.error && out_fn_pos > 0u && out_fn_end > out_fn_pos;
}

}  // namespace forge_air
