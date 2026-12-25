/*
 * Blacksmith/smelter/src/smelter_spv_internal.hpp
 * Private shared types, SPIR-V constants, LowerCtx, and SpvLowerer declarations
 * for the acyclic Direct SPIR-V -> Metal 4.0 Apple AIR backend.
 */
#ifndef P_VK_KIT_SPIRV_INTERNAL_HPP
#define P_VK_KIT_SPIRV_INTERNAL_HPP

#include "bs_smelter_ops_cpp.hpp"
#include "bs_forge_shader_contract.h"
#include "p_vk_kit_spirv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace forge_air {

using namespace bs::mir;

#define AIR_FAIL(reason_str, code_val) do { fail_reason = (reason_str); fail_code = (uint32_t)(code_val); fail_line = __LINE__; return false; } while (0)

constexpr uint32_t kSpvMagic = 0x07230203u;

/* Canonical bounds-checked SPIR-V word-stream cursor (Layer 1a: smelter_spv_parse.cpp). */
struct SpvCursor {
  const uint32_t *words = nullptr;
  uint32_t        pos   = 0u;
  uint32_t        end   = 0u;
  bool            error = false;
};

struct SpvInst {
  uint32_t pos = 0u;
  uint32_t op  = 0u;
  uint32_t len = 0u;
};

bool spv_cursor_init(SpvCursor *c, const uint32_t *words, uint32_t word_count);
bool spv_cursor_init_range(SpvCursor *c, const uint32_t *words, uint32_t start, uint32_t end);
bool spv_cursor_next(SpvCursor *c, SpvInst *out);

/* SPIR-V Opcodes */
enum SpvOp : uint32_t {
  OpNop = 0,
  OpUndef = 1,
  OpSourceContinued = 2,
  OpSource = 3,
  OpSourceExtension = 4,
  OpName = 5,
  OpMemberName = 6,
  OpString = 7,
  OpLine = 8,
  OpExtension = 10,
  OpExtInstImport = 11,
  OpExtInst = 12,
  OpMemoryModel = 14,
  OpEntryPoint = 15,
  OpExecutionMode = 16,
  OpCapability = 17,
  OpTypeVoid = 19,
  OpTypeBool = 20,
  OpTypeInt = 21,
  OpTypeFloat = 22,
  OpTypeVector = 23,
  OpTypeMatrix = 24,
  OpTypeImage = 25,
  OpTypeSampler = 26,
  OpTypeSampledImage = 27,
  OpTypeArray = 28,
  OpTypeRuntimeArray = 29,
  OpTypeStruct = 30,
  OpTypePointer = 32,
  OpTypeFunction = 33,
  OpTypeForwardPointer = 39,
  OpConstantTrue = 41,
  OpConstantFalse = 42,
  OpConstant = 43,
  OpConstantComposite = 44,
  OpConstantNull = 46,
  OpSpecConstantTrue = 48,
  OpSpecConstantFalse = 49,
  OpSpecConstant = 50,
  OpSpecConstantComposite = 51,
  OpFunction = 54,
  OpFunctionParameter = 55,
  OpFunctionEnd = 56,
  OpFunctionCall = 57,
  OpVariable = 59,
  OpImageTexelPointer = 60,
  OpLoad = 61,
  OpStore = 62,
  OpCopyMemory = 63,
  OpCopyMemorySized = 64,
  OpAccessChain = 65,
  OpInBoundsAccessChain = 66,
  OpPtrAccessChain = 67,
  OpArrayLength = 68,
  OpInBoundsPtrAccessChain = 70,
  OpDecorate = 71,
  OpMemberDecorate = 72,
  OpDecorationGroup = 73,
  OpGroupDecorate = 74,
  OpGroupMemberDecorate = 75,
  OpVectorExtractDynamic = 77,
  OpVectorInsertDynamic = 78,
  OpVectorShuffle = 79,
  OpCompositeConstruct = 80,
  OpCompositeExtract = 81,
  OpCompositeInsert = 82,
  OpCopyObject = 83,
  OpTranspose = 84,
  OpSampledImage = 86,
  OpImageSampleImplicitLod = 87,
  OpImageSampleExplicitLod = 88,
  OpImageSampleDrefImplicitLod = 89,
  OpImageSampleDrefExplicitLod = 90,
  OpImageSampleProjImplicitLod = 91,
  OpImageSampleProjExplicitLod = 92,
  OpImageSampleProjDrefImplicitLod = 93,
  OpImageSampleProjDrefExplicitLod = 94,
  OpImageFetch = 95,
  OpImageGather = 96,
  OpImageDrefGather = 97,
  OpImageRead = 98,
  OpImageWrite = 99,
  OpImage = 100,
  OpImageQuerySizeLod = 103,
  OpImageQuerySize = 104,
  OpImageQueryLod = 105,
  OpImageQueryLevels = 106,
  OpImageQuerySamples = 107,
  OpConvertFToU = 109,
  OpConvertFToS = 110,
  OpConvertSToF = 111,
  OpConvertUToF = 112,
  OpUConvert = 113,
  OpSConvert = 114,
  OpFConvert = 115,
  OpQuantizeToF16 = 116,
  OpConvertPtrToU = 117,
  OpConvertUToPtr = 120,
  OpBitcast = 124,
  OpSNegate = 126,
  OpFNegate = 127,
  OpIAdd = 128,
  OpFAdd = 129,
  OpISub = 130,
  OpFSub = 131,
  OpIMul = 132,
  OpFMul = 133,
  OpUDiv = 134,
  OpSDiv = 135,
  OpFDiv = 136,
  OpUMod = 137,
  OpSRem = 138,
  OpSMod = 139,
  OpFRem = 140,
  OpFMod = 141,
  OpVectorTimesScalar = 142,
  OpMatrixTimesScalar = 143,
  OpVectorTimesMatrix = 144,
  OpMatrixTimesVector = 145,
  OpMatrixTimesMatrix = 146,
  OpOuterProduct = 147,
  OpDot = 148,
  OpIAddCarry = 149,
  OpISubBorrow = 150,
  OpUMulExtended = 151,
  OpSMulExtended = 152,
  OpAny = 154,
  OpAll = 155,
  OpIsNan = 156,
  OpIsInf = 157,
  OpIsFinite = 158,
  OpIsNormal = 159,
  OpSignBitSet = 160,
  OpLessOrGreater = 161,
  OpOrdered = 162,
  OpUnordered = 163,
  OpLogicalEqual = 164,
  OpLogicalNotEqual = 165,
  OpLogicalOr = 166,
  OpLogicalAnd = 167,
  OpLogicalNot = 168,
  OpSelect = 169,
  OpIEqual = 170,
  OpINotEqual = 171,
  OpUGreaterThan = 172,
  OpSGreaterThan = 173,
  OpUGreaterThanEqual = 174,
  OpSGreaterThanEqual = 175,
  OpULessThan = 176,
  OpSLessThan = 177,
  OpULessThanEqual = 178,
  OpSLessThanEqual = 179,
  OpFOrdEqual = 180,
  OpFUnordEqual = 181,
  OpFOrdNotEqual = 182,
  OpFUnordNotEqual = 183,
  OpFOrdLessThan = 184,
  OpFUnordLessThan = 185,
  OpFOrdGreaterThan = 186,
  OpFUnordGreaterThan = 187,
  OpFOrdLessThanEqual = 188,
  OpFUnordLessThanEqual = 189,
  OpFOrdGreaterThanEqual = 190,
  OpFUnordGreaterThanEqual = 191,
  OpShiftRightLogical = 194,
  OpShiftRightArithmetic = 195,
  OpShiftLeftLogical = 196,
  OpBitwiseOr = 197,
  OpBitwiseXor = 198,
  OpBitwiseAnd = 199,
  OpNot = 200,
  OpBitFieldInsert = 201,
  OpBitFieldSExtract = 202,
  OpBitFieldUExtract = 203,
  OpBitReverse = 204,
  OpBitCount = 205,
  OpDPdx = 207,
  OpDPdy = 208,
  OpFwidth = 209,
  OpDPdxFine = 210,
  OpDPdyFine = 211,
  OpFwidthFine = 212,
  OpDPdxCoarse = 213,
  OpDPdyCoarse = 214,
  OpFwidthCoarse = 215,
  OpEmitVertex = 218,
  OpEndPrimitive = 219,
  OpEmitStreamVertex = 220,
  OpEndStreamPrimitive = 221,
  OpControlBarrier = 224,
  OpMemoryBarrier = 225,
  OpAtomicLoad = 227,
  OpAtomicStore = 228,
  OpAtomicExchange = 229,
  OpAtomicCompareExchange = 230,
  OpAtomicIIncrement = 232,
  OpAtomicIDecrement = 233,
  OpAtomicIAdd = 234,
  OpAtomicISub = 235,
  OpAtomicSMin = 236,
  OpAtomicUMin = 237,
  OpAtomicSMax = 238,
  OpAtomicUMax = 239,
  OpAtomicAnd = 240,
  OpAtomicOr = 241,
  OpAtomicXor = 242,
  OpPhi = 245,
  OpLoopMerge = 246,
  OpSelectionMerge = 247,
  OpLabel = 248,
  OpBranch = 249,
  OpBranchConditional = 250,
  OpSwitch = 251,
  OpReturn = 253,
  OpReturnValue = 254,
  OpKill = 252,
  OpUnreachable = 255,
  OpNoLine = 317,
  OpModuleProcessed = 330,
  OpGroupNonUniformElect = 333,
  OpGroupNonUniformAll = 334,
  OpGroupNonUniformAny = 335,
  OpGroupNonUniformAllEqual = 336,
  OpGroupNonUniformBroadcast = 337,
  OpGroupNonUniformBroadcastFirst = 338,
  OpGroupNonUniformBallot = 339,
  OpGroupNonUniformInverseBallot = 340,
  OpGroupNonUniformBallotBitExtract = 341,
  OpGroupNonUniformBallotBitCount = 342,
  OpGroupNonUniformBallotFindLSB = 343,
  OpGroupNonUniformBallotFindMSB = 344,
  OpGroupNonUniformShuffle = 345,
  OpGroupNonUniformShuffleXor = 346,
  OpGroupNonUniformShuffleUp = 347,
  OpGroupNonUniformShuffleDown = 348,
  OpGroupNonUniformIAdd = 349,
  OpGroupNonUniformFAdd = 350,
  OpGroupNonUniformIMul = 351,
  OpGroupNonUniformFMul = 352,
  OpGroupNonUniformSMin = 353,
  OpGroupNonUniformUMin = 354,
  OpGroupNonUniformFMin = 355,
  OpGroupNonUniformSMax = 356,
  OpGroupNonUniformUMax = 357,
  OpGroupNonUniformFMax = 358,
  OpGroupNonUniformBitwiseAnd = 359,
  OpGroupNonUniformBitwiseOr = 360,
  OpGroupNonUniformBitwiseXor = 361,
  OpGroupNonUniformLogicalAnd = 362,
  OpGroupNonUniformLogicalOr = 363,
  OpGroupNonUniformLogicalXor = 364,
  OpGroupNonUniformQuadBroadcast = 365,
  OpGroupNonUniformQuadSwap = 366,
  OpGroupNonUniformRotateKHR = 4431,
  OpCopyLogical = 400,
  OpPtrEqual = 401,
  OpPtrNotEqual = 402,
  OpPtrDiff = 403,
  OpTerminateInvocation = 4416,
  OpTraceRayKHR = 4445,
  OpExecuteCallableKHR = 4446,
  OpConvertUToAccelerationStructureKHR = 4447,
  OpIgnoreIntersectionKHR = 4448,
  OpTerminateRayKHR = 4449,
  OpSDot = 4450,
  OpUDot = 4451,
  OpSUDot = 4452,
  OpSDotAccSat = 4453,
  OpUDotAccSat = 4454,
  OpSUDotAccSat = 4455,
  OpTypeRayQueryKHR = 4472,
  OpRayQueryInitializeKHR = 4473,
  OpRayQueryTerminateKHR = 4474,
  OpRayQueryGenerateIntersectionKHR = 4475,
  OpRayQueryConfirmIntersectionKHR = 4476,
  OpRayQueryProceedKHR = 4477,
  OpRayQueryGetIntersectionTypeKHR = 4479,
  OpIsHelperInvocationEXT = 4499,
  OpEmitMeshTasksEXT = 5294,
  OpSetMeshOutputsEXT = 5295,
  OpReportIntersectionKHR = 5334,
  OpRayQueryGetIntersectionTriangleVertexPositionsKHR = 5340,
  OpTypeAccelerationStructureKHR = 5341,
  OpDemoteToHelperInvocation = 5380,
  OpIsHelperInvocationLegacyEXT = 5381,
  OpAtomicFMinEXT = 5614,
  OpAtomicFMaxEXT = 5615,
  OpAssumeTrueKHR = 5630,
  OpExpectKHR = 5631,
  OpDecorateString = 5632,
  OpMemberDecorateString = 5633,
  OpRayQueryGetRayTMinKHR = 6016,
  OpRayQueryGetRayFlagsKHR = 6017,
  OpRayQueryGetIntersectionTKHR = 6018,
  OpRayQueryGetIntersectionInstanceCustomIndexKHR = 6019,
  OpRayQueryGetIntersectionInstanceIdKHR = 6020,
  OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR = 6021,
  OpRayQueryGetIntersectionGeometryIndexKHR = 6022,
  OpRayQueryGetIntersectionPrimitiveIndexKHR = 6023,
  OpRayQueryGetIntersectionBarycentricsKHR = 6024,
  OpRayQueryGetIntersectionFrontFaceKHR = 6025,
  OpRayQueryGetIntersectionCandidateAABBOpaqueKHR = 6026,
  OpRayQueryGetIntersectionObjectRayDirectionKHR = 6027,
  OpRayQueryGetIntersectionObjectRayOriginKHR = 6028,
  OpRayQueryGetWorldRayDirectionKHR = 6029,
  OpRayQueryGetWorldRayOriginKHR = 6030,
  OpRayQueryGetIntersectionObjectToWorldKHR = 6031,
  OpRayQueryGetIntersectionWorldToObjectKHR = 6032,
  OpAtomicFAddEXT = 6035,
};

/* Storage Classes */
constexpr uint32_t kScUniformConstant = 0;
constexpr uint32_t kScInput = 1;
constexpr uint32_t kScUniform = 2;
constexpr uint32_t kScOutput = 3;
constexpr uint32_t kScWorkgroup = 4;
constexpr uint32_t kScPrivate = 6;
constexpr uint32_t kScFunction = 7;
constexpr uint32_t kScPushConstant = 9;
constexpr uint32_t kScStorageBuffer = 12;
constexpr uint32_t kScCallableData = 5328;
constexpr uint32_t kScIncomingCallableData = 5329;
constexpr uint32_t kScRayPayload = 5338;
constexpr uint32_t kScHitAttribute = 5339;
constexpr uint32_t kScIncomingRayPayload = 5342;
constexpr uint32_t kScShaderRecordBufferKHR = 5343;
constexpr uint32_t kScPhysicalStorageBuffer = 5349;
constexpr uint32_t kScTaskPayloadWorkgroupEXT = 5402;

/* Decorations */
constexpr uint32_t kDecSpecId = 1;
constexpr uint32_t kDecRowMajor = 4;
constexpr uint32_t kDecColMajor = 5;
constexpr uint32_t kDecArrayStride = 6;
constexpr uint32_t kDecMatrixStride = 7;
constexpr uint32_t kDecBuiltIn = 11;
constexpr uint32_t kDecNoPerspective = 13;
constexpr uint32_t kDecFlat = 14;
constexpr uint32_t kDecCentroid = 16;
constexpr uint32_t kDecSample = 17;
constexpr uint32_t kDecPatch = 15;
constexpr uint32_t kDecStream = 29;
constexpr uint32_t kDecLocation = 30;
constexpr uint32_t kDecComponent = 31;
constexpr uint32_t kDecBinding = 33;
constexpr uint32_t kDecDescriptorSet = 34;
constexpr uint32_t kDecOffset = 35;
constexpr uint32_t kDecXfbBuffer = 36;
constexpr uint32_t kDecXfbStride = 37;
constexpr uint32_t kDecFpRoundingMode = 39;
constexpr uint32_t kDecNoContraction = 42;
constexpr uint32_t kDecInputAttachmentIndex = 43;
constexpr uint32_t kDecPerPrimitiveEXT = 5271;

/* BuiltIns */
constexpr uint32_t kBiPosition = 0;
constexpr uint32_t kBiPointSize = 1;
constexpr uint32_t kBiClipDistance = 3;
constexpr uint32_t kBiCullDistance = 4;
constexpr uint32_t kBiInstanceId = 6;
constexpr uint32_t kBiPrimitiveId = 7;
constexpr uint32_t kBiInvocationId = 8;
constexpr uint32_t kBiLayer = 9;
constexpr uint32_t kBiViewportIndex = 10;
constexpr uint32_t kBiTessLevelOuter = 11;
constexpr uint32_t kBiTessLevelInner = 12;
constexpr uint32_t kBiTessCoord = 13;
constexpr uint32_t kBiPatchVertices = 14;
constexpr uint32_t kBiFragCoord = 15;
constexpr uint32_t kBiPointCoord = 16;
constexpr uint32_t kBiFrontFacing = 17;
constexpr uint32_t kBiSampleId = 18;
constexpr uint32_t kBiSamplePosition = 19;
constexpr uint32_t kBiSampleMask = 20;
constexpr uint32_t kBiFragDepth = 22;
constexpr uint32_t kBiHelperInvocation = 23;
constexpr uint32_t kBiNumWorkgroups = 24;
constexpr uint32_t kBiWorkgroupId = 26;
constexpr uint32_t kBiLocalInvocationId = 27;
constexpr uint32_t kBiGlobalInvocationId = 28;
constexpr uint32_t kBiLocalInvocationIndex = 29;
constexpr uint32_t kBiSubgroupSize = 36;
constexpr uint32_t kBiNumSubgroups = 38;
constexpr uint32_t kBiSubgroupId = 40;
constexpr uint32_t kBiSubgroupLocalInvocationId = 41;
constexpr uint32_t kBiVertexIndex = 42;
constexpr uint32_t kBiInstanceIndex = 43;
constexpr uint32_t kBiSubgroupEqMask = 4416;
constexpr uint32_t kBiSubgroupGeMask = 4417;
constexpr uint32_t kBiSubgroupGtMask = 4418;
constexpr uint32_t kBiSubgroupLeMask = 4419;
constexpr uint32_t kBiSubgroupLtMask = 4420;
constexpr uint32_t kBiBaseVertex = 4424;
constexpr uint32_t kBiBaseInstance = 4425;
constexpr uint32_t kBiDrawIndex = 4426;
constexpr uint32_t kBiDeviceIndex = 4438;
constexpr uint32_t kBiViewIndex = 4440;
constexpr uint32_t kBiLaunchId = 5319;
constexpr uint32_t kBiLaunchSize = 5320;
constexpr uint32_t kBiWorldRayOrigin = 5321;
constexpr uint32_t kBiWorldRayDirection = 5322;
constexpr uint32_t kBiObjectRayOrigin = 5323;
constexpr uint32_t kBiObjectRayDirection = 5324;
constexpr uint32_t kBiRayTmin = 5325;
constexpr uint32_t kBiRayTmax = 5326;
constexpr uint32_t kBiInstanceCustomIndex = 5327;
constexpr uint32_t kBiObjectToWorld = 5330;
constexpr uint32_t kBiWorldToObject = 5331;
constexpr uint32_t kBiHitTNV = 5332;
constexpr uint32_t kBiHitKind = 5333;
constexpr uint32_t kBiHitTriangleVertexPositionsKHR = 5335;
constexpr uint32_t kBiIncomingRayFlags = 5351;
constexpr uint32_t kBiRayGeometryIndex = 5352;
constexpr uint32_t kBiCullMaskKHR = 6021;
constexpr uint32_t kBiPrimitivePointIndicesEXT = 5294;
constexpr uint32_t kBiPrimitiveLineIndicesEXT = 5295;
constexpr uint32_t kBiPrimitiveTriangleIndicesEXT = 5296;
constexpr uint32_t kBiCullPrimitiveEXT = 5299;

inline bool is_rt_stage(uint32_t stage) { return stage >= 8u && stage <= 13u; }
inline bool is_task_stage(uint32_t stage) { return stage == 5u; }
inline bool is_mesh_stage(uint32_t stage) { return stage == 6u; }

/* ---- SPIR-V memory-semantics helpers (defined in p_vk_kit_spirv_ops_sync.cpp) ---- */
struct SpvLowerer;
struct SpvMemAccessInfo {
  bool     coherent    = false;
  bool     make_avail  = false;
  bool     make_vis    = false;
  uint32_t avail_scope = 1u;
  uint32_t vis_scope   = 1u;
};
uint32_t spv_const_u32(const SpvLowerer &self, uint32_t id, uint32_t fallback);
bool     spv_stage_has_tg(uint32_t stage);
uint32_t spv_mem_scope_to_air(uint32_t spv_scope, uint32_t stage);
uint32_t spv_mem_sem_to_air_flags(uint32_t sem, uint32_t stage);
void     emit_spv_sem_fence(Builder &b, uint32_t spv_scope, uint32_t sem, uint32_t stage, bool pre_release,
                            uint32_t extra_mflags = 0u);
uint32_t decode_spv_mem_access(const SpvLowerer &self, uint32_t pos, uint32_t len, uint32_t op_idx,
                               SpvMemAccessInfo &out);

enum class STypeKind : uint8_t {
  None, Void, Bool, Int, Float, Vec, Mat, Array, RuntimeArray, Struct, Ptr, Func,
  Image, Sampler, SampledImage, AccelStruct, RayQuery
};

struct SType {
  STypeKind kind = STypeKind::None;
  uint32_t bits = 0;       // Int/Float width
  bool is_signed = false;
  uint32_t count = 0;      // Vec len / Mat cols / Array len
  uint32_t elem = 0;       // Element/col/pointee/sampled-image type ID
  uint32_t sc = 0;         // Pointer storage class
  uint32_t array_stride = 0;
  uint32_t img_dim = 0;    // 0=1D, 1=2D, 2=3D, 3=Cube, 5=Buffer
  uint32_t img_depth = 0;
  uint32_t img_arrayed = 0;
  uint32_t img_ms = 0;
  uint32_t img_sampled = 0;
  uint32_t img_fmt = 0;
  bs_mem::Vec<uint32_t> members;
  bs_mem::Vec<uint32_t> member_off;
  bs_mem::Vec<int32_t> member_bi;
  bs_mem::Vec<int32_t> member_loc;
  bs_mem::Vec<uint32_t> member_comp;
  bs_mem::Vec<uint32_t> member_mat_stride;
  bs_mem::Vec<bool> member_row_major;
  bs_mem::Vec<bool> member_flat;
  bs_mem::Vec<bool> member_nopersp;
  bs_mem::Vec<bool> member_centroid;
  bs_mem::Vec<bool> member_sample;
  bs_mem::Vec<bool> member_patch;
  bs_mem::Vec<bool> member_per_primitive;
  bs_mem::Vec<bool> member_has_off;
  bs_mem::Vec<int32_t> member_xfb_buf;
  bs_mem::Vec<uint32_t> member_xfb_stride;
  bs_mem::Vec<uint32_t> member_xfb_stream;
  bool has_coherent_member = false;
};

struct SConst {
  bool valid = false;
  uint32_t type_id = 0;
  bool is_bool = false;
  bool is_undef = false;
  bool is_null = false;
  uint32_t raw_u32 = 0;
  uint64_t raw_u64 = 0;
  bs_mem::Vec<uint32_t> elems; // composite element IDs
};

struct SVar {
  bool valid = false;
  uint32_t ptr_type_id = 0;
  uint32_t val_type_id = 0;
  uint32_t sc = 0;
  int32_t location = -1;
  uint32_t component = 0u;
  uint32_t index = 0u; /* Dual-source blend index (Decoration Index = 32) */
  int32_t binding = -1;
  int32_t desc_set = 0;
  int32_t input_att_idx = -1;
  int32_t builtin = -1;
  bool flat = false;
  bool nopersp = false;
  bool centroid = false;
  bool sample = false;
  bool per_primitive = false;
  bool is_patch = false;
  bool is_bindless_img = false;
  uint32_t bindless_slice = 0u;
  bool is_ovf_buf = false;
  bool coherent = false;
  bool non_readable = false;
  int32_t xfb_buf = -1;
  uint32_t xfb_stride = 0u;
  int32_t xfb_offset = -1;
  uint32_t xfb_stream = 0u;
  uint32_t init_id = 0;
};

/* Representation of a lowered SPIR-V value in MIR (either scalar/vec ValueId or Mat columns) */
struct MVal {
  bool valid = false;
  uint32_t spv_type = 0;
  ValueId v;                  // scalar/vec/tex/samp
  bs_mem::Vec<ValueId> cols;  // matrix columns (vec2/vec3/vec4)
  /* Pointer / AccessChain info (when this ID is a pointer) */
  bool is_ptr = false;
  uint32_t base_var = 0;
  ValueId dyn_byte_off;       // i32 byte offset into buffer (for Uniform/PushConstant/StorageBuffer/BDA)
  uint32_t addrspace = 2u;
  int32_t ptr_builtin = -1;
  int32_t ptr_comp = -1;      // >= 0 if indexing into a vector Output/Local
  bool is_row_major = false;
  uint32_t mat_stride = 16u;
  uint32_t row_major_col_stride = 0u;
  /* SampledImage pair (OpSampledImage) or ImageTexelPointer */
  bool is_sampled_img = false;
  bool is_img_texel_ptr = false;
  ValueId img_val;
  ValueId smp_val;
  ValueId texel_coord;
  uint32_t img_dim = 1u;
  bool img_arrayed = false;
  /* BDA PhysicalStorageBuffer base pointer, descriptor-array element handle, or bindless index */
  ValueId base_ptr_val;
  ValueId base_smp_val;
  ValueId bindless_idx;
  ValueId desc_arr_idx;       // Clamped/raw descriptor-array element index for lazy OpArrayLength
  ValueId buf_size_val;       // Optional i32 byte size of backing buffer when robustBufferAccess active
  ValueId texbuf_shift;       // Optional i32 leading texel shift for sub-16B aligned VkBufferView
  uint8_t img_elem_kind = 0u; /* 0=float, 1=uint32, 2=int32 */
  bool img_is_depth = false;
  bool img_is_storage = false;
  bool img_is_ms = false;
  bool is_subpass_rt_in = false;
  bool is_coherent = false;
  bool img_is_coherent = false;
  bool img_is_non_readable = false;
  ValueId local_arr_idx = {};
  /* Entry-block alloca & SROA composite local addressing (promoted to SSA by smelter_dom_ssa) */
  ValueId alloca_ptr = {};
  uint32_t local_agg_id = UINT32_MAX;
  uint32_t local_leaf_off = 0u;
  uint32_t local_dyn_stride = 0u;
  uint32_t local_dyn_count = 0u;
  ValueId ptr_dyn_comp = {};
  ValueId mesh_elem_idx = {};
  /* Wave 5C canonical per-Location embedded I/O pointer state */
  uint8_t  embed_io_kind = 0u; /* 0=none, 1=embed_in, 2=embed_out, 3=embed_patch_in, 4=embed_patch_out */
  int32_t  embed_io_loc  = -1; /* Vulkan Location (-1 at interface-block root with member_loc) */
  uint32_t embed_io_comp = 0u; /* Vulkan Component (0..3) */
  bool     embed_io_dead = false;

  MVal() = default;

  static MVal scalar(uint32_t tid, ValueId val) {
    MVal m;
    m.valid = true;
    m.spv_type = tid;
    m.v = val;
    m.img_dim = 0u;
    return m;
  }
};

struct SpvFuncInfo {
  uint32_t id = 0;
  uint32_t ret_tid = 0;
  uint32_t body_pos = 0;
  uint32_t end_pos = 0;
  bs_mem::Vec<uint32_t> param_ids;
  bs_mem::Vec<uint32_t> param_tids;
  bs_mem::Vec<uint32_t> local_def_ids;
  bs_mem::Vec<uint32_t> label_ids;
  bool single_block = false;
};

struct LowerOpts {
  const bs_forge_shader_contract_v1_t *shader_vt = nullptr;
  uint32_t stage = 0;         // 0=VS, 1=FS, 2=CS, 3=TCS, 4=TES, 5=TASK, 6=MESH, 7=GS, 8..13=RT
  const char *entry_name = "vs_vk";
  const char *spv_entry_name = nullptr;
  bool flip_y = false;
  uint32_t spec_count = 0;
  const p_vk_kit_spirv_spec_const_t *specs = nullptr;
  const p_vk_kit_spirv_pull_vtx_t *pull_vtx = nullptr;
  uint32_t bind_map_count = 0;
  const p_vk_kit_spirv_bind_entry_t *bind_map = nullptr;
  uint32_t argbuf_set_mask = 0;
  bool spec_ubo_mode = false;
  bool hw_spec_const_mode = false;
  bool disable_rasterization = false;
  bool strip_point_size = false;
  uint32_t robust_flags = 0u; /* BS_SMELTER_ROBUST_* */
  bool sample_shading = false;
  uint32_t sample_mask_kill = 0u;
  bool multiview = false;
  bool dispatch_base = false;
  bool poly_point = false;
  bool fs_prim_id_stage_in = false;
  uint32_t provoking_flat_mask = 0u;
  uint8_t fs_att_class[8] = {0, 0, 0, 0, 0, 0, 0, 0};     /* 0=auto, 1=float4, 2=uint4, 3=int4 */
  uint8_t fs_att_logic_fmt[8] = {0, 0, 0, 0, 0, 0, 0, 0}; /* enum p_vk_logic_fmt */
  bool    logic_op_enable = false;
  uint8_t logic_op = 3u;                                  /* VK_LOGIC_OP_COPY */
  bool    has_subpass_fusion = false;
  int8_t  subpass_color_out_slot[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  int8_t  subpass_color_in_slot[8]  = {-1, -1, -1, -1, -1, -1, -1, -1};
  uint32_t rt_ctx_need_mask = 0u;                         /* 0 -> P_VK_RT_CTX_NEED_ALL */
  uint32_t rt_pipe_hints = 0u;                            /* P_VK_RT_PIPE_HINT_* */
  bool air_trace = false;
  bool strict_verify = false;
  uint32_t opt_level = 2u; /* 0 = O0, 1 = scalar opt, 2 = scalar + AGX opt */
  uint16_t *out_color_mask = nullptr;
  uint32_t *out_wg = nullptr;
  uint8_t *out_used_ovf = nullptr;
  uint8_t *out_used_bindless = nullptr;
  uint8_t *out_used_bda = nullptr;
  bs_mem::Map<bs_mem::Str, uint32_t> *mesh_prim_spill_map = nullptr;
};

struct PendingPhi {
  BlockId bb;
  ValueId phi_v;
  uint32_t leaf_idx = UINT32_MAX; // UINT32_MAX = scalar/vec (.v), else composite leaf (.cols[leaf_idx])
  bs_mem::Vec<std::pair<uint32_t, uint32_t>> in_lbls; // (val_spv_id, pred_spv_label)
  ValueId size_phi_v{};           // Optional companion i32 remaining-size Phi for robust pointer Phis
};

struct EmbedSlotTable {
  ValueId  base_ptr{};
  uint32_t addrspace = 3u;
  uint32_t elem_stride = 0u;
  uint32_t pos_off = UINT32_MAX;
  uint32_t psize_off = UINT32_MAX;
  uint32_t clip_off = UINT32_MAX;
  uint32_t cull_off = UINT32_MAX;
  bs_mem::Map<uint64_t, uint32_t> loc_off; /* loc -> 16-byte-aligned slot byte offset (comp adds comp*4) */
};

struct IoLeafSlot {
  int32_t  location = -1;
  uint32_t component = 0u;
  uint32_t elem_tid = 0u;
  bool     flat = false;
  bool     nopersp = false;
  bool     centroid = false;
  bool     sample = false;
};

struct IoVarFlat {
  bs_mem::Vec<IoLeafSlot> leaves;
  bs_mem::Vec<uint32_t>   slots;  /* FS input: param index; VS output: out_fields index */
  bs_mem::Vec<uint32_t>   slots_hi; /* Optional 2nd param/out_field for 64-bit vec3/vec4 (UINT32_MAX if none) */
  bs_mem::Vec<uint32_t>   interp_params; /* Optional FS %struct._interpolant_t* param index per leaf (UINT32_MAX if none) */
  bs_mem::Vec<uint32_t>   ovf_offs; /* Optional Mesh->FS >124-scalar overflow byte offset per leaf (UINT32_MAX if none) */
  uint32_t                agg_id = UINT32_MAX;
};

struct MeshBuiltinUsage {
  bool psize = false;
  bool layer = false;
  bool vp = false;
  bool cull = false;
  bool prim_id = false;
  bool pos_comp = false;
  uint32_t clip_count = 0u;
  uint32_t cull_count = 0u;
};

struct LowerCtx {
  Module &mod;
  const LowerOpts &opts;
  FuncId fn{};
  bs_mem::Unique<Builder> b_ptr;

  bs_mem::Vec<uint32_t> in_locs;
  bs_mem::Vec<uint32_t> out_locs;
  bool has_psize_out = false;
  uint32_t psize_field = UINT32_MAX;
  bool has_layer_out = false;
  uint32_t layer_field = UINT32_MAX;
  bool has_vp_out = false;
  uint32_t vp_field = UINT32_MAX;
  uint32_t clip_out_count = 0u;
  uint32_t clip_out_field = UINT32_MAX;
  uint32_t clip_out_vfield[2] = {UINT32_MAX, UINT32_MAX};
  uint32_t clip_out_agg_id = UINT32_MAX;
  uint32_t clip_in_count = 0u;
  uint32_t clip_in_param[2] = {UINT32_MAX, UINT32_MAX};
  uint32_t clip_in_agg_id = UINT32_MAX;
  uint32_t cull_out_count = 0u;
  uint32_t cull_out_vfield[2] = {UINT32_MAX, UINT32_MAX};
  uint32_t cull_out_agg_id = UINT32_MAX;
  uint32_t cull_in_count = 0u;
  uint32_t cull_in_param[2] = {UINT32_MAX, UINT32_MAX};
  uint32_t cull_in_agg_id = UINT32_MAX;
  bool has_depth_out = false;
  uint32_t depth_field = UINT32_MAX;
  bool has_smask_out = false;
  uint32_t smask_field = UINT32_MAX;
  bs_mem::Map<uint32_t, uint8_t> fs_out_cls;       /* field_idx -> 1=float4, 2=uint4, 3=int4 */
  bs_mem::Map<uint32_t, uint8_t> fs_logic_fmt;     /* field_idx -> enum p_vk_logic_fmt */
  bs_mem::Map<uint32_t, uint32_t> fs_logic_in_param; /* field_idx -> RenderTargetIn param idx */
  bs_mem::Map<uint32_t, uint32_t> subpass_rt_in_param; /* SubpassData var_id -> RenderTargetIn param idx */
  TypeId ret_ty{};
  bs_mem::Vec<TypeId> out_fields;
  bs_mem::Map<uint32_t, uint32_t> var_to_param;
  bs_mem::Map<uint32_t, IoVarFlat> in_flat;
  bs_mem::Map<uint32_t, IoVarFlat> out_flat;

  uint32_t vid_param = UINT32_MAX, iid_param = UINT32_MAX, bv_param = UINT32_MAX, bi_param = UINT32_MAX;
  uint32_t draw_id_param = UINT32_MAX, view_idx_param = UINT32_MAX, dispatch_base_param = UINT32_MAX;
  uint32_t fragcoord_param = UINT32_MAX, frontface_param = UINT32_MAX;
  uint32_t sample_id_param = UINT32_MAX, sample_mask_in_param = UINT32_MAX, point_coord_param = UINT32_MAX;
  uint32_t fs_layer_param = UINT32_MAX, fs_vp_param = UINT32_MAX, fs_prim_param = UINT32_MAX;
  uint32_t fs_hw_prim_param = UINT32_MAX;
  ValueId  argbuf_set_ptr[8]{};
  uint32_t gid_param = UINT32_MAX, wgid_param = UINT32_MAX, lid_param = UINT32_MAX;
  uint32_t lidx_param = UINT32_MAX, tptg_param = UINT32_MAX, nwg_param = UINT32_MAX, sg_lane_param = UINT32_MAX;
  ValueId  vs_sg_lane_val{};
  uint32_t gsz_param = UINT32_MAX;
  uint32_t rt_pl_param = UINT32_MAX, rt_ctx_param = UINT32_MAX, rt_res_param = UINT32_MAX;
  ValueId  rt_pl_val{}, rt_ctx_val{}, rt_parent_rq{};
  ValueId  rt_ctx_alloca{};
  ValueId  rt_trace_rq{};
  bs_mem::Vec<ValueId> *host_entry_rqs = nullptr;
  using RtInlineCallFn = bool (*)(void *user, LowerCtx &caller, uint32_t target_stage,
                                  ValueId vft_idx, ValueId pl_ptr, ValueId ctx_ptr, ValueId parent_rq);
  RtInlineCallFn rt_inline_call_fn = nullptr;
  void          *rt_inline_call_ctx = nullptr;
  uint32_t sg_size_param = UINT32_MAX, sg_id_param = UINT32_MAX, num_sg_param = UINT32_MAX;
  uint32_t vstrides_param = UINT32_MAX, spec_ubo_param = UINT32_MAX, ovf_param = UINT32_MAX;
  ValueId  bda_ptr{}, bmap_ptr{}, btex_ptr{}, dyn_off_ptr{};
  uint32_t mesh_mgp_param = UINT32_MAX, mesh_obj_param = UINT32_MAX;
  uint32_t task_payload_var = 0u, task_payload_param = UINT32_MAX;
  uint32_t task_payload_tg_bytes = 0u;
  ValueId  task_payload_tg_ptr{};
  struct TaskWgSpill {
    uint32_t tg_limit = 0u;
    uint32_t pay_base = 0u;
    ValueId  tg_ptr{};
    ValueId  pay_ptr{};
  };
  uint32_t task_wg_spill_pay_base = 0u;
  uint32_t task_wg_spill_bytes = 0u;
  bs_mem::Map<uint32_t, TaskWgSpill> task_wg_spills;
  uint32_t mesh_pos_tg_idx = UINT32_MAX;
  ValueId  mesh_pos_tg_ptr{};
  uint32_t mesh_cull_count = 0u;
  uint32_t mesh_cull_attr_idx[2] = {UINT32_MAX, UINT32_MAX};
  uint32_t mesh_prim_id_attr = UINT32_MAX;
  bool     mesh_default_psize = false;
  bool     mesh_line_vflip = false;
  uint32_t mesh_prim_spill_first = UINT32_MAX;
  uint32_t mesh_ovf_idx_attr = UINT32_MAX;
  uint32_t mesh_ovf_buf_param = UINT32_MAX;
  uint32_t fs_mesh_ovf_idx_param = UINT32_MAX;
  uint32_t fs_mesh_ovf_buf_param = UINT32_MAX;
  uint32_t mesh_cull_tg_idx = UINT32_MAX;
  uint32_t mesh_idx_tg_idx = UINT32_MAX;
  ValueId  mesh_cull_tg_ptr{};
  ValueId  mesh_idx_tg_ptr{};
  BlockId  mesh_epilog_bb{};
  BlockId  fs_epilog_bb{};
  ValueId  fs_demote_alloca{};
  BlockId  first_spv_bb{};
  bool     has_img_read = false;
  bool     has_img_sync = false;
  bool     dev_coherent_mem = false;
  bool     fs_sample_rate = false;
  bs_mem::Set<uint32_t> interp_fn_vars;
  ValueId  cur_buf_size{};
  bs_mem::Map<uint32_t, uint32_t> mesh_vtx_attr_idx;
  bs_mem::Map<uint32_t, uint32_t> mesh_prim_attr_idx;
  /* Wave 5C embedded stage lowering (VS/TCS/TES/GS inline inside Object/Mesh host) */
  bool    embed_mode = false;
  BlockId embed_ret_bb{};
  ValueId override_vid{}, override_iid{}, override_bv{}, override_bi{};
  ValueId override_inv_id{}, override_prim_id{}, override_patch_verts{}, override_tess_coord{};
  ValueId embed_tf_outer_ptr{}, embed_tf_inner_ptr{};
  uint32_t embed_tf_as = 3u;
  EmbedSlotTable embed_in;
  EmbedSlotTable embed_patch_in;
  EmbedSlotTable embed_out;
  EmbedSlotTable embed_patch_out;
  ValueId embed_out_pos_alloca{}, embed_out_psize_alloca{};
  ValueId embed_out_layer_alloca{}, embed_out_vp_alloca{}, embed_out_prim_alloca{};
  bs_mem::Map<uint32_t, ValueId> embed_out_var_allocas;
  bs_mem::Vec<uint32_t> embed_out_agg_vars;
  /* GS EmitVertex / EndPrimitive runtime state */
  ValueId gs_vtx_cnt_alloca{}, gs_prim_cnt_alloca{}, gs_strip_len_alloca{}, gs_vtx_cap_alloca{};
  uint8_t gs_out_topo = 0u; /* 0=tristrip, 1=linestrip, 2=points */
  bool    gs_poly_point = false;
  uint32_t gs_max_verts = 4u;
  ValueId gs_y_sign{};
  ValueId gs_db_off{};
  uint32_t gs_cull_count = 0u;
  ValueId gs_cull_tg_ptr{};
  uint32_t gs_raster_stream = 0u;
  struct XfbGsState *gs_xfb_state = nullptr;
  struct EmbedMeshAttr {
    uint32_t var_id      = 0u;
    uint32_t attr_idx    = 0u;
    uint32_t spv_tid     = 0u;
    uint32_t byte_off    = 0u;
    bool     is_agg      = false;
    uint8_t  clip_chunk  = 0u; /* 0=user, 1=clip0+hw, 2=clip1+hw, 3=cull0, 4=cull1 */
    int32_t  location    = -1;
    uint32_t component   = 0u;
    uint32_t attr_idx_hi = UINT32_MAX; /* Optional 2nd mesh attr for 64-bit vec3/vec4 */
  };
  bs_mem::Vec<EmbedMeshAttr> gs_out_attr_order;
  uint32_t vb_param[P_VK_BIND_MAX_PULL_BINDS];

  bs_mem::Map<uint32_t, ValueId> var_handle;
  bs_mem::Map<uint32_t, ValueId> var_buf_size;
  bs_mem::Map<uint32_t, ValueId> tex_smp_handle;
  struct DescArrInfo {
    bool     is_tlas = false;
    bool     is_tex = false;
    bool     is_sampler = false;
    bool     is_sampled_img = false;
    bool     is_argbuf = false;
    bool     is_ptr_table = false;
    bool     is_ind_table = false;
    uint32_t addrspace = 1u;
    uint8_t  argbuf_set = 0xFFu;
    uint32_t base_param = UINT32_MAX;
    uint32_t base_slot = 0u;
    uint32_t smp_base_slot = 0u;
    uint32_t size_tbl_id = UINT32_MAX;
    uint32_t ind_size_slot = UINT32_MAX;
    uint32_t dyn_idx = UINT32_MAX;
    TypeId   tex_ptr_ty{};
    uint32_t img_dim = 1u;
    bool     img_arrayed = false;
    bool     img_is_depth = false;
    bool     img_is_storage = false;
    bool     img_is_ms = false;
    uint8_t  img_elem_kind = 0u;
    ValueId  table_ptr;
    ValueId  ind_size_ptr;
    bs_mem::Vec<uint32_t> direct_params;
    bs_mem::Vec<uint32_t> smp_direct_params;
  };
  bs_mem::Map<uint32_t, DescArrInfo> desc_arr_info;
  bs_mem::Vec<ValueId> allocated_ray_queries;
  bs_mem::Map<uint32_t, ValueId> rq_flags_alloca;
  bs_mem::Map<uint32_t, bs_mem::Vec<ValueId>> rq_flags_agg;
  bs_mem::Map<uint32_t, BlockId> label_to_bb;
  bs_mem::Map<uint64_t, bs_mem::Vec<BlockId>> spv_edge_preds;
  struct DemoteTarget {
    uint32_t header_lbl = 0u;
    uint32_t merge_lbl  = 0u;
    BlockId  merge_bb{};
  };
  uint32_t pending_sel_merge_lbl = 0u;
  uint32_t pending_loop_merge_lbl = 0u;
  bs_mem::Vec<uint32_t> active_non_sel_merges;
  bs_mem::Map<uint32_t, DemoteTarget> demote_targets;
  uint32_t cur_spv_label = 0u;
  uint32_t block_count = 0u;

  bs_mem::Vec<MVal> vals;
  bs_mem::Vec<bs_mem::Vec<ValueId>> agg_allocas;
  BlockId helper_ret_bb = {};
  bs_mem::Vec<ValueId> helper_ret_allocas;
  uint32_t helper_ret_tid = 0u;
  MVal *helper_opaque_ret = nullptr;
  bool helper_any_ret = false;
  bs_mem::Map<uint32_t, ValueId> out_allocas;
  bs_mem::Map<uint32_t, bs_mem::Vec<BlockId>> bb_preds;
  bs_mem::Vec<BlockId> pending_rets;
  BlockId cur_bb{};
  bool bb_terminated = false;
  struct InterpOrigin {
    uint32_t param_idx = UINT32_MAX;
    TypeId   val_ty{};
    bool     nopersp = false;
  };
  bs_mem::Map<uint32_t, InterpOrigin> val_interp_origin;
  bs_mem::Map<uint32_t, InterpOrigin> alloca_interp_origin;
  BlockId  grad_cache_bb{};
  ValueId  grad_cache_coord{};
  ValueId  grad_cache_dx{};
  ValueId  grad_cache_dy{};
  uint32_t grad_cache_orig_param = UINT32_MAX;
  bs_mem::Vec<PendingPhi> pending_phis;

  LowerCtx(Module &m, const LowerOpts &o) : mod(m), opts(o) {
    bs_mem::fill_n(vb_param, P_VK_BIND_MAX_PULL_BINDS, UINT32_MAX);
  }

  void add_edge(BlockId from, BlockId to) {
    auto &ps = bb_preds[to.id];
    for (BlockId p : ps) { if (p == from) return; }
    ps.push_back(from);
  }

  void record_spv_edge(uint32_t from_lbl, BlockId from_bb, BlockId to_bb) {
    add_edge(from_bb, to_bb);
    uint64_t key = ((uint64_t)from_lbl << 32) | (uint64_t)to_bb.id;
    auto &v = spv_edge_preds[key];
    for (BlockId b : v) { if (b == from_bb) return; }
    v.push_back(from_bb);
  }
};

/* Single-source SPIR-V atomic opcode classifier shared across reflect, filter, lower, sig, and mem ops. */
inline constexpr bool spv_op_is_atomic(uint32_t op) {
  return (op >= OpAtomicLoad && op <= 244u) ||
         op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT ||
         (op >= OpAtomicFAddEXT && op <= 6038u);
}

/* Single-source SPIR-V non-uniform subgroup opcode classifier shared across lower and ops_sync. */
inline constexpr bool spv_op_is_subgroup(uint32_t op) {
  return (op >= OpGroupNonUniformElect && op <= OpGroupNonUniformQuadSwap) ||
         op == OpGroupNonUniformRotateKHR;
}

ValueId synthesize_vs_subgroup_lane_id(LowerCtx &c);
ValueId get_subgroup_lane_id(LowerCtx &c);
ValueId emit_quantize_to_f16(Module &mod, Builder &b, ValueId x);
ValueId emit_buf_load_checked(LowerCtx &c, ValueId bp, uint32_t as, ValueId off, TypeId ty, uint32_t align, ValueId buf_sz);
void    emit_buf_store_checked(LowerCtx &c, ValueId bp, uint32_t as, ValueId off, ValueId val, uint32_t align, ValueId buf_sz);

struct SpvLowerer {
  const char *fail_reason = nullptr;
  uint32_t fail_code = 0;
  uint32_t fail_line = 0;
  bs_mem::Str fail_detail;
  const uint32_t *words = nullptr;
  uint32_t word_count = 0;
  uint32_t id_bound = 0;
  uint32_t glsl_ext_id = 0;
  bs_mem::Set<uint32_t> non_semantic_ext_ids;
  bs_mem::Set<uint32_t> entry_iface;
  bool has_multi_entry = false;
  bs_mem::Vec<uint32_t> compacted_words;
  uint32_t entry_fn_id = 0;
  uint32_t local_size[3] = {8u, 8u, 1u};
  uint32_t mesh_max_verts = 3u;
  uint32_t mesh_max_prims = 1u;
  uint8_t  mesh_topology = 0u; /* 0=triangle, 1=line, 2=point */
  uint32_t tess_out_verts = 0u; /* 0=unset (OpExecutionMode OutputVertices) */
  uint8_t  tess_domain = 0xFFu;  /* 0=quads, 1=triangles, 2=isolines, 0xFF=unset */
  uint8_t  tess_spacing = 0xFFu; /* 0=equal, 1=frac_even, 2=frac_odd, 0xFF=unset */
  uint8_t  tess_ccw = 0xFFu;     /* 0=cw, 1=ccw, 0xFF=unset */
  uint8_t  tess_point_mode = 0u;
  uint32_t gs_in_verts = 1u;
  uint32_t gs_invocations = 1u;
  uint8_t  gs_out_topo = 0u;   /* 0=tristrip, 1=linestrip, 2=points */
  uint8_t  has_xfb_mode = 0u;  /* 1=OpExecutionMode Xfb (11) */
  bool     early_frag_tests = false;
  uint8_t  float_ctrl_mask  = 0u; /* b0/1=SignedZeroInfNanPreserve 16/32, b2/3=RoundingModeRTE 16/32 */
  bool     has_buffer_block_ssbo = false;
  bool     task_payload_atomic = false;

  bs_mem::Vec<SType> types;
  bs_mem::Vec<SConst> consts;
  bs_mem::Vec<SVar> vars;
  bs_mem::Vec<uint8_t> var_uses_dref;
  bs_mem::Map<uint32_t, SpvFuncInfo> helper_funcs;
  bs_mem::Vec<int32_t> dec_spec_id;
  bs_mem::Vec<int32_t> dec_location;
  bs_mem::Vec<uint32_t> dec_component;
  bs_mem::Vec<uint32_t> dec_index;
  bs_mem::Vec<int32_t> dec_binding;
  bs_mem::Vec<int32_t> dec_set;
  bs_mem::Vec<int32_t> dec_input_att_idx;
  bs_mem::Vec<int32_t> dec_builtin;
  bs_mem::Vec<uint32_t> dec_array_stride;
  bs_mem::Vec<bool> dec_flat;
  bs_mem::Vec<bool> dec_nopersp;
  bs_mem::Vec<bool> dec_centroid;
  bs_mem::Vec<bool> dec_sample;
  bs_mem::Vec<bool> dec_per_primitive;
  bs_mem::Vec<bool> dec_patch;
  bs_mem::Vec<bool> dec_buffer_block; /* SPIR-V 1.0 BufferBlock (dec=3) -> StorageBuffer SSBO */
  bs_mem::Vec<bool> dec_no_contract;  /* SPIR-V NoContraction (dec=42) -> forbid FMA/fast-math */
  bs_mem::Vec<bool> dec_coherent;     /* SPIR-V Coherent (dec=23) -> Metal device_coherent */
  bs_mem::Vec<bool> dec_non_readable; /* SPIR-V NonReadable (dec=25) -> writeonly image */
  bs_mem::Vec<int32_t> dec_fp_rounding; /* SPIR-V FPRoundingMode (dec=39): 0=RTE, 1=RTZ, 2=RTP, 3=RTN, -1=unset */
  bs_mem::Vec<int32_t> dec_xfb_buf;
  bs_mem::Vec<uint32_t> dec_xfb_stride;
  bs_mem::Vec<int32_t> dec_xfb_offset;
  bs_mem::Vec<uint32_t> dec_xfb_stream;
  bs_mem::Map<uint32_t, uint64_t> spec_overrides;

  bool is_var_ssbo(uint32_t vid) const {
    if (vid >= id_bound || !vars[vid].valid) return false;
    if (vars[vid].sc == kScStorageBuffer) return true;
    if (vars[vid].sc == kScUniform && vars[vid].val_type_id < id_bound) {
      uint32_t vt = vars[vid].val_type_id;
      if (dec_buffer_block[vt]) return true;
      if ((types[vt].kind == STypeKind::Array || types[vt].kind == STypeKind::RuntimeArray) &&
          types[vt].elem < id_bound && dec_buffer_block[types[vt].elem]) {
        return true;
      }
    }
    return false;
  }

  bool is_fp64_ty(uint32_t tid, uint32_t &lanes) const {
    if (tid >= id_bound) return false;
    const SType &t = types[tid];
    if (t.kind == STypeKind::Float && t.bits == 64u) { lanes = 1u; return true; }
    if (t.kind == STypeKind::Vec && t.elem < id_bound &&
        types[t.elem].kind == STypeKind::Float && types[t.elem].bits == 64u) {
      lanes = t.count;
      return true;
    }
    return false;
  }
  p_vk_kit_spirv_spec_ubo_layout_t spec_ubo = {};
  bs_mem::Vec<int32_t> spec_ubo_slot;    /* >= 0 if const ID loads from [[buffer(23)]] */
  bs_mem::Vec<uint32_t> spec_ubo_type;
  bool uses_spec_ubo = false;
  bs_mem::Vec<int32_t> hw_fc_slot;       /* >= 0 if const ID loads from Metal [[function_constant(id)]] */
  bool uses_hw_fc = false;
  struct DeferredSpecOp {
    uint32_t rtid = 0u, cid = 0u, sop = 0u, nargs = 0u;
    bs_mem::Vec<uint32_t> args;
  };
  bs_mem::Vec<DeferredSpecOp> deferred_spec_ops;
  bs_mem::Vec<uint8_t> is_deferred_spec_op;

  /* Layer 1a: smelter_spv_parse.cpp / smelter_spv_sig.cpp */
  bool        try_bind_spec_ubo_const(uint32_t cid, uint32_t tid);
  bool        eval_spec_const_op(uint32_t pos, uint32_t len, uint32_t rtid, uint32_t cid, uint32_t sop);
  bool        parse(const uint32_t *w, uint32_t wc, const LowerOpts &opts);
  bool        locate_entry_span(uint32_t &out_fn_pos, uint32_t &out_fn_end) const;
  uint32_t    type_byte_size(uint32_t tid) const;
  uint32_t    elem_align_of(uint32_t tid) const;
  uint32_t    natural_layout_align(uint32_t tid) const;
  uint32_t    natural_layout_size(uint32_t tid) const;
  uint32_t    struct_member_offset(uint32_t struct_tid, uint32_t member_idx) const;
  bool        collect_leaf_types(uint32_t tid, bs_mem::Vec<uint32_t> &out_tids, uint32_t max_leaves = 512u) const;
  uint32_t    leaf_count(uint32_t tid) const;
  bool        is_empty_struct_type(uint32_t tid) const;
  bool        has_user_io_struct_loc(uint32_t vid) const;
  uint32_t    dist_array_count(uint32_t tid) const;
  uint32_t    scan_dist_builtin_count(uint32_t sc, uint32_t target_bi) const;
  bool        is_int_or_bool_leaf(uint32_t tid) const;
  uint32_t    io_i64_lanes(uint32_t tid) const;
  void        pack_i64_io_val(Module &mod, Builder &b, ValueId val, uint32_t lanes,
                              ValueId &out_lo, ValueId &out_hi) const;
  ValueId     unpack_i64_io_val(Module &mod, Builder &b, uint32_t lanes,
                                ValueId in_lo, ValueId in_hi) const;
  uint32_t    spv_io_loc_count(uint32_t tid) const;
  bool        flatten_io_slots(uint32_t tid, int32_t base_loc, uint32_t base_comp,
                               bool flat, bool nopersp, bool centroid,
                               bs_mem::Vec<IoLeafSlot> &out, bool sample = false) const;
  uint32_t    alloc_agg_slots(LowerCtx &c, const bs_mem::Vec<ValueId> &init_vals) const;
  ValueId     pull_vertex_leaf(LowerCtx &c, ValueId vid_v, ValueId iid_v, ValueId bi_v,
                               int32_t attr_loc, uint32_t comp_off, uint32_t val_tid);
  bool        alloc_local_var(LowerCtx &c, uint32_t vid, uint32_t ptid, uint32_t val_tid, uint32_t init_id);
  bool        load_agg_from_mem(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                                ValueId byte_off, uint32_t tid, bool is_row_major,
                                uint32_t mat_stride, bs_mem::Vec<ValueId> &out_leaves);
  bool        store_agg_to_mem(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                               ValueId byte_off, uint32_t tid, bool is_row_major,
                               uint32_t mat_stride, const bs_mem::Vec<ValueId> &leaves, size_t &cursor);
  bool        lower_inline_call(LowerCtx &c, uint32_t pos, uint32_t len, int inline_depth);
  bool        has_bda_type() const;
  uint32_t    ptr_addrspace_for_spv(uint32_t ptr_tid) const;
  TypeId      to_mir_type(Module &mod, uint32_t tid) const;
  bs_mem::Str msl_type_str(uint32_t tid) const;
  MVal        materialize_undef(Module &mod, uint32_t tid, bool zero_fill = false) const;
  MVal        materialize_const(Module &mod, Builder &b, uint32_t cid) const;
  bool        setup_function_signature(LowerCtx &c, uint32_t &out_fn_pos, uint32_t &out_fn_end);
  void        init_var_ptrs_and_locals(LowerCtx &c);

  /* Layer 1b: smelter_spv_ops_mem.cpp / smelter_spv_lower_tex.cpp / smelter_spv_lower_rt.cpp */
  ValueId load_maybe_vec3(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                          ValueId byte_off, uint32_t res_tid, TypeId mt);
  void    store_maybe_vec3(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                           ValueId byte_off, const MVal &obj);
  bool emit_pull_vertex_inputs(LowerCtx &c);
  ValueId eval_fs_interp_at(LowerCtx &c, const MVal &ptr, uint32_t res_tid, uint8_t mode, ValueId arg) const;
  ValueId translate_bda_addr(LowerCtx &c, ValueId addr) const;
  ValueId resolve_deref_base(LowerCtx &c, const MVal &pm, ValueId bp) const;
  ValueId resolve_mem_ptr(LowerCtx &c, const MVal &pm) const;
  MVal    make_ptr_mval(LowerCtx &c, uint32_t ptr_tid, ValueId ptr_v) const;
  using BufMemLoadFn  = MVal (*)(SpvLowerer &, LowerCtx &, ValueId, const MVal &, uint32_t);
  using BufMemStoreFn = bool (*)(SpvLowerer &, LowerCtx &, ValueId, const MVal &, const MVal &);
  MVal load_task_wg_spill_ptr(LowerCtx &c, const LowerCtx::TaskWgSpill &sp, const MVal &ptr,
                              uint32_t res_tid, BufMemLoadFn load_fn);
  bool store_task_wg_spill_ptr(LowerCtx &c, const LowerCtx::TaskWgSpill &sp, const MVal &ptr,
                               const MVal &obj, BufMemStoreFn store_fn);
  MVal load_from_ptr(LowerCtx &c, const MVal &ptr, uint32_t res_tid);
  bool store_to_ptr(LowerCtx &c, const MVal &ptr, const MVal &obj);
  bool lower_copy_object(LowerCtx &c, uint32_t pos, uint32_t len);
  ValueId load_argbuf_buf_size_lazy(LowerCtx &c, const MVal &ptr) const;
  bool lower_desc_arr_access(LowerCtx &c, MVal &dst, uint32_t idx_id, uint32_t &cur_ty);
  bool lower_image_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  bool lower_tex_atomic_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len);
  bool lower_atomic_or_barrier_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  bool lower_subgroup_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  bool lower_mem_or_image_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  bool lower_rt_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  void init_rt_vars(LowerCtx &c);
  bool try_load_rt_builtin(LowerCtx &c, const SVar &sv, const MVal &ptr, uint32_t res_tid, MVal &out);
  void emit_dealloc_ray_queries(LowerCtx &c);
  void scan_mesh_builtin_outputs(uint32_t fn_pos, uint32_t fn_end, MeshBuiltinUsage &out) const;
  bool lower_mesh_output_store(LowerCtx &c, const MVal &ptr, const MVal &obj);
  bool flatten_embed_var_io(uint32_t et, int32_t var_loc, uint32_t var_comp,
                            bs_mem::Vec<IoLeafSlot> &out_slots,
                            bs_mem::Vec<uint32_t> *out_leaf_idx = nullptr) const;
  bool try_load_embed_builtin(LowerCtx &c, const SVar &sv, const MVal &ptr, uint32_t res_tid, MVal &out);
  MVal load_embed_io_ptr(LowerCtx &c, const MVal &ptr, uint32_t res_tid);
  bool store_embed_io_ptr(LowerCtx &c, const MVal &ptr, const MVal &obj);
  bool try_load_embed_input_array(LowerCtx &c, const SVar &sv, uint32_t res_tid, MVal &out);
  bool try_embed_access_chain(LowerCtx &c, MVal &dst, uint32_t &cur_ty, const uint32_t *idx_ids, uint32_t nidx);
  bool lower_embed_output_store(LowerCtx &c, const MVal &ptr, const MVal &obj);
  bool lower_geom_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  bool lower_embedded_body(LowerCtx &c, uint32_t fn_pos, uint32_t fn_end);

  /* Layer 2: smelter_spv_alu.cpp / smelter_spv_lower.cpp */
  bool lower_composite_construct(LowerCtx &c, uint32_t pos, uint32_t len);
  bool lower_composite_extract(LowerCtx &c, uint32_t pos, uint32_t len);
  bool lower_composite_insert(LowerCtx &c, uint32_t pos, uint32_t len);
  bool lower_vector_shuffle(LowerCtx &c, uint32_t pos, uint32_t len);
  bool lower_glsl_ext_inst(LowerCtx &c, uint32_t pos, uint32_t len);
  bool lower_alu_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled);
  bool lower_inst(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len,
                  int inline_depth, bool in_helper);
  bool lower_into(Module &mod, const LowerOpts &opts);
};

/* Wave 5C: Smelter AIR Tessellation (VS+[TCS]+TES) and Geometry (VS+GS) compilers */
struct TessCompileIn {
  const bs_forge_shader_contract_v1_t *shader_vt = nullptr;
  const uint32_t *vs_words = nullptr; uint32_t vs_wc = 0u;
  const uint32_t *tcs_words = nullptr; uint32_t tcs_wc = 0u;
  const uint32_t *tes_words = nullptr; uint32_t tes_wc = 0u;
  uint32_t patch_cp = 3u;
  uint32_t domain_origin = 0u;
  bool     disable_rasterization = false;
  uint32_t vs_spec_count = 0u;  const p_vk_kit_spirv_spec_const_t *vs_specs = nullptr;
  uint32_t tcs_spec_count = 0u; const p_vk_kit_spirv_spec_const_t *tcs_specs = nullptr;
  uint32_t tes_spec_count = 0u; const p_vk_kit_spirv_spec_const_t *tes_specs = nullptr;
  const p_vk_kit_spirv_pull_vtx_t *pull_vtx = nullptr;
  uint32_t bind_map_count = 0u; const p_vk_kit_spirv_bind_entry_t *bind_map = nullptr;
  uint32_t argbuf_set_mask = 0u;
  uint32_t opt_level = 2u;
  bool     strict_verify = false;
  uint8_t  air_ver_minor = 8u;
  uint8_t  metal_ver_major = 4u;
  uint8_t  metal_ver_minor = 0u;
  const char *vs_spv_entry = nullptr;
  const char *tcs_spv_entry = nullptr;
  const char *tes_spv_entry = nullptr;
  uint32_t vs_robust_flags = 0u;
  uint32_t tcs_robust_flags = 0u;
  uint32_t tes_robust_flags = 0u;
  bool     multiview = false;
  const uint32_t *gs_words = nullptr; uint32_t gs_wc = 0u;
  uint32_t gs_spec_count = 0u; const p_vk_kit_spirv_spec_const_t *gs_specs = nullptr;
  const char *gs_spv_entry = nullptr;
  uint32_t gs_robust_flags = 0u;
  bool     emit_prim_id = false;
  bool     poly_point = false;
  uint32_t rasterization_stream = 0u;
};

bool spv_uses_builtin(const uint32_t *words, uint32_t word_count, uint32_t builtin_id);

struct TessCompileOut {
  uint32_t    payload_bytes = 256u;
  uint32_t    max_obj_threads = 32u;
  uint32_t    max_mesh_threads = 32u;
  uint32_t    max_mesh_grid_tgs = 64u;
  uint32_t    in_cp_count = 3u;
  uint32_t    out_cp_count = 3u;
  uint32_t    domain = 0u;
  uint32_t    obj_grid_z = 1u;
  uint32_t    out_topology = 0u;
  const char *obj_ssa_tag = "tess_obj_verify_ssa";
  const char *obj_fin_tag = "tess_obj_verify";
  const char *mesh_ssa_tag = "tess_mesh_verify_ssa";
  const char *mesh_fin_tag = "tess_mesh_verify";
};

uint32_t tess_gs_compute_obj_z(uint32_t invocs, uint32_t max_v, uint32_t out_topo,
                               uint32_t *out_gs_per_tg = nullptr);

struct GsCompileIn {
  const bs_forge_shader_contract_v1_t *shader_vt = nullptr;
  const uint32_t *vs_words = nullptr; uint32_t vs_wc = 0u;
  const uint32_t *gs_words = nullptr; uint32_t gs_wc = 0u;
  bool     flip_y = false;
  uint8_t  synth_vs_mode = 0u;
  uint8_t  synth_vs_topo = 0u;
  bool     poly_point = false;
  uint32_t vs_spec_count = 0u; const p_vk_kit_spirv_spec_const_t *vs_specs = nullptr;
  uint32_t gs_spec_count = 0u; const p_vk_kit_spirv_spec_const_t *gs_specs = nullptr;
  const p_vk_kit_spirv_pull_vtx_t *pull_vtx = nullptr;
  uint32_t bind_map_count = 0u; const p_vk_kit_spirv_bind_entry_t *bind_map = nullptr;
  uint32_t argbuf_set_mask = 0u;
  uint32_t opt_level = 2u;
  bool     strict_verify = false;
  uint8_t  air_ver_minor = 8u;
  uint8_t  metal_ver_major = 4u;
  uint8_t  metal_ver_minor = 0u;
  const char *vs_spv_entry = nullptr;
  const char *gs_spv_entry = nullptr;
  uint32_t vs_robust_flags = 0u;
  uint32_t gs_robust_flags = 0u;
  bool     multiview = false;
  uint32_t rasterization_stream = 0u;
};

struct GsCompileOut {
  uint32_t    payload_bytes = 256u;
  uint32_t    max_obj_threads = 32u;
  uint32_t    max_mesh_threads = 32u;
  uint32_t    max_mesh_grid_tgs = 1u;
  uint32_t    in_verts = 1u;
  uint32_t    max_out_verts = 4u;
  uint32_t    out_topology = 0u;
  const char *obj_ssa_tag = "gs_obj_verify_ssa";
  const char *obj_fin_tag = "gs_obj_verify";
  const char *mesh_ssa_tag = "gs_mesh_verify_ssa";
  const char *mesh_fin_tag = "gs_mesh_verify";
};

struct StageFailInfo {
  const char *reason = nullptr;
  uint32_t    code   = 0u;
  uint32_t    line   = 0u;
  bs_mem::Str detail;
};

bool lower_tess_modules(const TessCompileIn &in, Module &omod, Module &mmod,
                        TessCompileOut &out, StageFailInfo *fail_info = nullptr);
bool lower_gs_modules(const GsCompileIn &in, Module &omod, Module &mmod,
                      GsCompileOut &out, StageFailInfo *fail_info = nullptr);

struct RtMonoCompileIn {
  const bs_forge_shader_contract_v1_t  *shader_vt = nullptr;
  uint32_t                              stage_count = 0u;
  const p_vk_kit_spirv_rt_mono_stage_t *stages = nullptr;
  uint32_t                              argbuf_set_mask = 0u;
  uint32_t                              bind_map_count = 0u;
  const p_vk_kit_spirv_bind_entry_t    *bind_map = nullptr;
  uint32_t                              rt_ctx_need_mask = 0u;
  uint32_t                              rt_pipe_hints = 0u;
  const char                           *entry_name = "rt_mono_vk";
  uint32_t                              opt_level = 2u;
  bool                                  strict_verify = false;
};

struct RtMonoCompileOut {
  uint8_t used_ovf = 0u;
  uint8_t used_bindless = 0u;
  uint8_t used_bda = 0u;
};

bool lower_rt_mono_module(const RtMonoCompileIn &in, Module &mod,
                          RtMonoCompileOut &out, StageFailInfo *fail_info = nullptr);

/* Shared Layer 1b image/var helpers and single-owner ResourcePlanner (smelter_spv_res.cpp) */
bool   is_supported_live_image(const SType &t, uint32_t id_bound, const bs_mem::Vec<SType> &types);
bool   is_metal_depth_image(const SType &it, const SType &et, bool uses_dref);
bool   spv_var_uses_dref(const SpvLowerer &spv, uint32_t vid);
TypeId describe_tex_param(Module &mod, const SType &it, const SType &et, ParamMeta &pm,
                          bool multiview_subpass = false, bool uses_dref = false);
void   mark_inst_var_refs(const uint32_t *words, uint32_t pos, uint32_t op, uint32_t len,
                          uint32_t id_bound, const bs_mem::Vec<SVar> &vars,
                          bs_mem::Vec<uint8_t> &var_used);
void   scan_stage_var_refs(const SpvLowerer &spv, uint32_t fn_pos, uint32_t fn_end,
                           bs_mem::Vec<uint8_t> &var_used, bool &uses_bda, bool &uses_draw_id);
void   scan_dref_img_vars(const SpvLowerer &spv, uint32_t fn_pos, uint32_t fn_end,
                          bs_mem::Vec<uint8_t> &out_uses_dref);

struct StageResourceIn {
  uint32_t push_var = 0u;
  bs_mem::Vec<uint32_t> buf_vars;
  bs_mem::Vec<uint32_t> tlas_vars;
  bs_mem::Vec<uint32_t> tex_vars;
  bs_mem::Vec<uint32_t> bindless_vars;
  bs_mem::Vec<uint32_t> smp_vars;
  bool     uses_bda = false;
  bool     uses_draw_id = false;
  bool     uses_view_idx = false;
  bool     uses_dispatch_base = false;
  uint32_t reserved_buf_mask = 0u;
  uint32_t vb_msl_mask = 0u;
  uint32_t rt_env_param = UINT32_MAX;
  bool     plan_pull_vtx = false;
  bool     plan_draw_id = false;
  bool     dedup_slots = false;
  bool     skip_reserved_slots = false;
  bool     strict_errors = true;
};

struct StageResourcePlan {
  struct ArgBufLoad {
    uint32_t v_id;
    uint32_t set;
    uint32_t byte_off;
    TypeId   ptr_ty;
    bool     is_tex_smp;
    bool     is_inline;
    uint32_t dyn_idx;
    uint32_t size_tbl_id = UINT32_MAX;
    uint32_t buf_slot = 0u;
    uint32_t inline_bytes = 0u;
    bool     is_ind_table = false;
  };
  enum class OvfLoadKind : uint8_t { Buffer = 0u, DescArrTable = 1u, Tlas = 2u };
  struct OvfBufLoad {
    uint32_t    v_id;
    uint32_t    ovf_idx;
    OvfLoadKind kind = OvfLoadKind::Buffer;
  };
  bs_mem::Map<uint32_t, uint32_t> var_to_param;
  bs_mem::Map<uint32_t, uint32_t> tex_to_smp_param;
  bs_mem::Map<uint32_t, LowerCtx::DescArrInfo> desc_arr_info;
  bs_mem::Vec<ArgBufLoad> argbuf_loads;
  bs_mem::Vec<OvfBufLoad> ovf_loads;
  uint32_t rt_push_var = 0u;
  bool used_ovf = false;
  bool used_bindless = false;
  bool used_bda = false;
};

struct ResourcePlanner {
  struct ResSlot {
    uint8_t   kind = 0u; /* 0=buf, 1=tex, 2=smp, 3=tlas */
    uint32_t  msl_slot = 0u;
    uint32_t  addrspace = 2u;
    bool      writable = false;
    uint32_t  param_idx = UINT32_MAX;
    TypeId    ptr_ty{};
    ParamMeta pm;
  };
  using ArgBufLoad  = StageResourcePlan::ArgBufLoad;
  using OvfLoadKind = StageResourcePlan::OvfLoadKind;
  using OvfBufLoad  = StageResourcePlan::OvfBufLoad;

  bs_mem::Vec<ResSlot> slots;
  uint32_t used_direct_bufs = 0u;
  uint32_t argbuf_param[8];
  uint32_t dyn_off_param = UINT32_MAX;
  uint32_t ovf_param = UINT32_MAX;
  uint32_t bmap_param = UINT32_MAX;
  uint32_t btex_param = UINT32_MAX;
  uint32_t bda_param = UINT32_MAX;
  uint32_t draw_id_param = UINT32_MAX;
  uint32_t view_idx_param = UINT32_MAX;
  uint32_t dispatch_base_param = UINT32_MAX;
  uint32_t vstrides_param = UINT32_MAX;
  uint32_t rt_env_param = UINT32_MAX;
  uint8_t  rt_argbuf_mask = 0u;
  bool     rt_uses_dyn_off = false;
  bool     rt_uses_bda = false;
  bool     rt_uses_bindless = false;
  uint32_t vb_param[P_VK_BIND_MAX_PULL_BINDS];

  ResourcePlanner() {
    bs_mem::fill_n(argbuf_param, 8, UINT32_MAX);
    bs_mem::fill_n(vb_param, P_VK_BIND_MAX_PULL_BINDS, UINT32_MAX);
  }

  bool plan_stage(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                  const StageResourceIn &in, StageResourcePlan &out,
                  bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  bool plan_embedded_stage(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                           uint32_t fn_pos, uint32_t fn_end, uint32_t reserved_buf_mask,
                           StageResourcePlan &out,
                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void bind_stage(Module &mod, Builder &b, const StageResourcePlan &plan, LowerCtx &c) const;

 private:
  uint32_t alloc_direct_slot(const LowerOpts &opts, const StageResourceIn &in, uint32_t want);
  void     plan_pull_vtx_params(Module &mod, const LowerOpts &opts,
                                bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  bool     plan_tlas_vars(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                          const StageResourceIn &in, StageResourcePlan &out,
                          bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  bool     plan_buf_desc_arr(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                             const StageResourceIn &in, StageResourcePlan &out,
                             uint32_t v_id, uint32_t set, uint32_t bnd, bool is_ssbo,
                             bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  bool     plan_tex_var(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                        const StageResourceIn &in, StageResourcePlan &out, uint32_t v_id,
                        bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  bool     plan_smp_var(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                        const StageResourceIn &in, StageResourcePlan &out, uint32_t v_id,
                        bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     plan_bindless_vars(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                              const StageResourceIn &in, StageResourcePlan &out,
                              bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  uint32_t ensure_argbuf_set(Module &mod, uint32_t set,
                             bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  uint32_t ensure_dyn_off(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  uint32_t ensure_ovf(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     ensure_bindless_tex(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     ensure_bindless_map(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     ensure_bda(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     plan_aux_params(Module &mod, const LowerOpts &opts, const StageResourceIn &in,
                           StageResourcePlan &out, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     ensure_draw_id(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     ensure_view_idx(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  void     ensure_dispatch_base(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  uint32_t ensure_buf_slot(Module &mod, uint32_t msl_slot, uint32_t as, bool writable,
                           uint32_t elem_size, uint32_t elem_align,
                           const char *type_name, const bs_mem::Str &arg_name,
                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  uint32_t ensure_tex_slot(Module &mod, uint32_t msl_slot, const SType &it, const SType &et,
                           const bs_mem::Str &arg_name,
                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas,
                           bool multiview_subpass = false, bool uses_dref = false);
  uint32_t ensure_smp_slot(Module &mod, uint32_t msl_slot, const bs_mem::Str &arg_name,
                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
  uint32_t ensure_tlas_slot(Module &mod, uint32_t msl_slot, const bs_mem::Str &arg_name,
                            bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);
};

/* Single-source SPIR-V ALU / Cast / Comparison opcode descriptor table (defined in Layer 1a smelter_spv_parse.cpp). */
enum class SpvAluKind : uint8_t {
  None = 0,
  CastDirect,
  CastIntWidth,
  CastFltWidth,
  Unary,
  IntBinop,
  ShiftBinop,
  FltBinop,
  LogicBinop,
  ICmp,
  FCmp,
};

constexpr uint8_t kSpvAluSigned       = 1u << 0;
constexpr uint8_t kSpvAluFp64Arith    = 1u << 1;
constexpr uint8_t kSpvAluBoolCmp      = 1u << 2;
constexpr uint8_t kSpvAluSMod         = 1u << 3;
constexpr uint8_t kSpvAluDeferredSpec = 1u << 4;

struct SpvAluEntry {
  uint16_t   spv_op;
  SpvAluKind kind;
  Op         mir_op;
  uint8_t    pred;
  uint8_t    flags;
  uint8_t    aux;
};

const SpvAluEntry *spv_lookup_alu(uint32_t op);

/* Single-source SPIR-V input BuiltIn descriptor table (defined in Layer 1a smelter_spv_parse.cpp). */
enum class SpvBiSlot : uint8_t {
  None = 0,
  VertexId,
  InstanceId,
  BaseVertex,
  BaseInstance,
  DrawIndex,
  ViewIndex,
  FragCoord,
  FrontFacing,
  SampleId,
  SampleMaskIn,
  PointCoord,
  FsLayer,
  FsVp,
  FsPrim,
  Gid,
  Gsz,
  Wgid,
  Lid,
  Lidx,
  Tptg,
  Nwg,
  SgLane,
  SgSize,
  SgId,
  NumSg,
};

struct SpvInputBuiltinSpec {
  uint32_t            builtin;
  uint16_t            stage_mask;
  SpvBiSlot           slot;
  uint32_t LowerCtx::*param_slot;
};

const SpvInputBuiltinSpec *spv_lookup_input_builtin(uint32_t builtin, uint32_t stage);
bool smelter_img_arr_is_bindless(const p_vk_kit_spirv_bind_entry_t *be, STypeKind kind);

/* Shared Wave 5C embedded-stage host helpers (defined in smelter_spv_lower_geom.cpp, used by smelter_spv_tess.cpp) */
struct EmbedIoLayout {
  uint32_t pos_off = 0u;
  uint32_t psize_off = UINT32_MAX;
  uint32_t clip_off = UINT32_MAX;
  uint32_t cull_off = UINT32_MAX;
  uint32_t layer_off = UINT32_MAX;
  uint32_t vp_off = UINT32_MAX;
  uint32_t total_bytes = 16u;
  bs_mem::Map<uint64_t, uint32_t> loc_off;
};

struct TessIoPlan {
  EmbedIoLayout vs_lay;
  EmbedIoLayout tcs_tg_lay;
  EmbedIoLayout pay_cp_lay;
  EmbedIoLayout tcs_pout_lay;
  EmbedIoLayout pay_patch_lay;
  uint32_t      k_patch_off = 112u;
  uint32_t      k_cp_off    = 128u;
  uint32_t      pay_bytes   = 256u;
};

bs_mem::Str air_mesh_data_suffix(const Module &mod, TypeId ty);
void collect_embed_mesh_vtx_attrs(const SpvLowerer &spv, const char *arg_pfx,
                                  bs_mem::Vec<OutputMeta> &mesh_vtx_attrs,
                                  bs_mem::Vec<LowerCtx::EmbedMeshAttr> &out_attrs,
                                  uint32_t raster_stream = 0u, bool filter_stream = false);
void emit_embed_mesh_vtx_attrs(const SpvLowerer &spv, LowerCtx &c, ValueId mesh, ValueId vidx,
                               const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &attrs);
void scan_stage_out_vp_layer(const SpvLowerer &spv, bool &out_layer, bool &out_vp);
EmbedIoLayout build_embed_io_layout(const SpvLowerer &spv, uint32_t sc_filter, bool want_patch, bool include_pos);
bool build_tess_io_plan(const SpvLowerer &tcs_l, bool has_tcs, const SpvLowerer &tes_l,
                        uint32_t out_cp, TessIoPlan &out, bool has_xfb = false);
void emit_copy_embed_layout_tg_to_pay(Module &mod, Builder &b, ValueId src_tg, ValueId src_base,
                                      ValueId dst_pay, ValueId dst_base,
                                      const EmbedIoLayout &src_lay, const EmbedIoLayout &dst_lay);
void init_embedded_stage_ctx(SpvLowerer &spv, LowerCtx &c,
                             const ResourcePlanner &planner, const StageResourcePlan &plan,
                             bool alloc_scalar_outputs);
void emit_flush_embed_vs_outputs(SpvLowerer &vs_l, LowerCtx &vc, ValueId dst_ptr, uint32_t dst_as,
                                 ValueId cp_off, const EmbedIoLayout &lay);
ValueId emit_pull_vid_from_tdp(Module &mod, Builder &b, ValueId tdp, ValueId ib,
                               ValueId prim_id, ValueId vert_in_prim, uint32_t verts_per_prim,
                               bool topo_aware = false);
ValueId emit_load_tdp_db_off(Module &mod, Builder &b, ValueId tdp);
void    emit_store_tdp_raster_pay(Module &mod, Builder &b, ValueId tdp, ValueId pay_i8,
                                  int32_t y_off, int32_t cull_off, int32_t db_off_pos);
struct EmbedObjStdParams { uint32_t tdp, ib, tid, tgid, pay, mgp; };
EmbedObjStdParams add_embed_obj_std_params(Module &omod, uint32_t pay_words, uint32_t pay_bytes,
                                           bool has_xfb, const char *pay_type_name,
                                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas);

ValueId emit_apply_point_depth_bias(Module &mod, Builder &b, ValueId pos, ValueId db_off);

}  // namespace forge_air

#endif /* P_VK_KIT_SPIRV_INTERNAL_HPP */
