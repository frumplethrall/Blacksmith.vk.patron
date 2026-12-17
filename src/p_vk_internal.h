/*
 * Blacksmith/patrons/patron_vk/src/p_vk_internal.h
 * ARM64 Forge-internal Vulkan subsystem definitions (Core slot reservations,
 * host display state, and Core-ABI-coupled structs).
 *
 * NEVER included by Wine/x64 facades!
 * Enforced by Makefile compile-time include barriers.
 */
#ifndef P_VK_INTERNAL_H
#define P_VK_INTERNAL_H

#include "bs_core_abi.h"
#include "bs_abi_handles.h"
#include "bs_abi_vk_wire.h"
#include "p_vk_kit_spirv.h"

#include <stdint.h>

/* Deferred GPU resource retirement horizon: covers the last submitted frame (host_frame_n)
 * plus the currently recording frame (host_frame_n + 1), reaping only once done_n >= +2. */
#define VK_RETIRE_FRAME_MARGIN    2ull

/* ---- Vulkan Patron-private wire/table index ranges (never exposed to Forge/Core) ---- */
/* 1. Compute PSOs (1..65535; fixed util + RT bottom-packed, 65,375 dynamic user slots) */
#define P_VK_SLOT_CPSO_CAP        65536u
#define P_VK_SLOT_CPSO_INT_BASE   1u    /* 1..32: up to 32 Vulkan internal compute PSOs */
#define P_VK_SLOT_CPSO_INT_MAX    32u
#define P_VK_SLOT_RT_CPSO_BASE    33u   /* 33..160: 128 Vulkan RT linked compute PSOs */
#define P_VK_SLOT_RT_CPSO_MAX     160u
#define P_VK_SLOT_CPSO_USER_BASE  161u  /* 161..65535: 65,375 dynamic user compute PSOs */
#define P_VK_SLOT_CPSO_USER_MAX   65535u
/* 2. Render PSOs (1..65535; 1..63 GPL, 64..191 fixed util, 200..65535 unified user+variant pool) */
#define P_VK_SLOT_RPSO_CAP        65536u
#define P_VK_SLOT_RPSO_BASE       200u
#define P_VK_SLOT_RPSO_MAX        65535u
#define P_VK_SLOT_RPSO_TABLE_CAP  P_VK_SLOT_RPSO_CAP
/* 3. Shader Libraries (1..65535; 1..179 GPL, 180..199 util, 200..65535 dynamic lib ring) */
#define P_VK_SLOT_LIB_CAP         65536u
#define P_VK_SLOT_LIB_INT_BASE    180u  /* 180..199: Vulkan internal shader libs */
#define P_VK_SLOT_LIB_BASE        200u  /* 200..65535: Vulkan dynamic lib ring (65,336 slots) */
#define P_VK_SLOT_LIB_MAX         65535u
/* 4. Textures (T1 1..3790, internal 3800..3899, T2 4096..65279) */
#define P_VK_SLOT_TEX_T1_MAX      3790u
#define P_VK_SLOT_TEX_INT_BASE    3800u
#define P_VK_SLOT_TEX_INT_MAX     3899u
#define P_VK_SLOT_TEX_T2_BASE     4096u
#define P_VK_SLOT_TEX_T2_MAX      65279u
/* 5. Samplers (1..495) & Heaps (1..239) */
#define P_VK_SLOT_SMP_BASE        1u
#define P_VK_SLOT_SMP_MAX         495u
#define P_VK_SLOT_HEAP_BASE       1u
#define P_VK_SLOT_HEAP_MAX        239u
/* 6. Slabs & Virtual Buffers (1..VK_MAX_HOST_{MEM,BUF}-1, full BS_BDA_MAX_SLOTS range) */
#define P_VK_SLOT_MEM_SLAB_MAX    (VK_MAX_HOST_MEM - 1u)
#define P_VK_SLOT_MEM_VBUF_MAX    (VK_MAX_HOST_BUF - 1u)
/* 7. Direct Vulkan MetalFX slots (48..63) */
#define P_VK_SLOT_FX_BASE         48u
#define P_VK_SLOT_FX_MAX          63u
/* 8. Binary Functions & Visible Function Tables (GPL 1..63, RT 64..max) */
#define P_VK_SLOT_BINFUNC_CAP     8192u
#define P_VK_SLOT_GPL_BIN_BASE    1u
#define P_VK_SLOT_GPL_BIN_MAX     63u
#define P_VK_SLOT_RT_BIN_BASE     64u
#define P_VK_SLOT_RT_BIN_MAX      8191u
#define P_VK_SLOT_VFT_CAP         1024u
#define P_VK_SLOT_GPL_VFT_BASE    1u
#define P_VK_SLOT_GPL_VFT_MAX     63u
#define P_VK_SLOT_RT_VFT_BASE     64u
#define P_VK_SLOT_RT_VFT_MAX      1023u

_Static_assert(P_VK_SLOT_CPSO_INT_MAX < P_VK_SLOT_RT_CPSO_BASE,   "VK int/RT CPSO overlap");
_Static_assert(P_VK_SLOT_RT_CPSO_MAX < P_VK_SLOT_CPSO_USER_BASE,  "VK RT/user CPSO overlap");
_Static_assert(P_VK_SLOT_CPSO_USER_MAX < P_VK_SLOT_CPSO_CAP,      "VK CPSO overflow");
_Static_assert(P_VK_SLOT_GPL_BIN_MAX < P_VK_SLOT_RT_BIN_BASE,     "VK GPL/RT binary func overlap");
_Static_assert(P_VK_SLOT_RT_BIN_MAX < P_VK_SLOT_BINFUNC_CAP,      "VK RT binary func overflow");
_Static_assert(P_VK_SLOT_GPL_VFT_MAX < P_VK_SLOT_RT_VFT_BASE,     "VK GPL/RT VFT overlap");
_Static_assert(P_VK_SLOT_RT_VFT_MAX < P_VK_SLOT_VFT_CAP,          "VK RT VFT overflow");
_Static_assert(P_VK_SLOT_RPSO_MAX < P_VK_SLOT_RPSO_CAP,           "VK RPSO overflow");
_Static_assert(P_VK_SLOT_LIB_MAX < P_VK_SLOT_LIB_CAP,             "VK lib overflow");
_Static_assert(P_VK_SLOT_TEX_T1_MAX < P_VK_SLOT_TEX_INT_BASE,     "VK T1/int tex overlap");
_Static_assert(P_VK_SLOT_TEX_INT_MAX < P_VK_SLOT_TEX_T2_BASE,     "VK int/T2 tex overlap");
_Static_assert(P_VK_SLOT_TEX_T2_MAX < 65536u,                     "VK T2 tex overflow");
_Static_assert(P_VK_SLOT_SMP_MAX < 512u,                          "VK sampler overflow");
_Static_assert(P_VK_SLOT_HEAP_MAX < 256u,                         "VK heap overflow");
_Static_assert(P_VK_SLOT_MEM_SLAB_MAX < VK_MAX_HOST_MEM,          "VK slab overflow");
_Static_assert(P_VK_SLOT_MEM_VBUF_MAX < VK_MAX_HOST_BUF,          "VK vbuf overflow");
_Static_assert(P_VK_SLOT_FX_MAX < 64u,                            "VK FX overflow");

/* Internal Vulkan Patron texture/buffer/PSO/lib slots (private to patron_vk) */
#define VK_INT_RT_OFFSCREEN       3800u
#define VK_INT_DEPTH_OFFSCREEN    3801u
#define VK_INT_RESOLVE_TMP_TEX    3802u /* Scratch 1x texture for sub-region vkCmdResolveImage (bs_mem owned) */
/* 3803u reserved (retired VK_INT_DUMMY_DEPTH) */
#define VK_INT_POSTFX_OUT_TEX     3804u /* Optional pre-present Post-FX delivery output texture */

/* Canonical Metal 4 ArgumentTable buffer indices owned by patron_vk */
#define VK_MTL_ARGBUF_SET_BASE      4u  /* [[buffer(4..11)]]: Tier-2 Argument Buffer sets 0..7 */
#define VK_MTL_ARGBUF_SET_END       11u
#define VK_MTL_DRAW_ID_BUF_IDX      P_VK_BIND_DRAW_ID_BUF_IDX /* [[buffer(19)]]: gl_DrawID buffer */
#define VK_MTL_SPEC_UBO_BUF_IDX     P_VK_BIND_SPEC_UBO_IDX    /* [[buffer(23)]]: Vulkan specialization-constant UBO */
#define VK_MTL_BINDLESS_MAP_BUF_IDX 24u /* [[buffer(24)]]: Bindless texture indirection map */
#define VK_MTL_BINDLESS_TEX_BUF_IDX 25u /* [[buffer(25)]]: Core bindless texture table (Patron-chosen slot) */
#define VK_MTL_DYN_OFF_BUF_IDX      26u /* [[buffer(26)]]: Dynamic UBO/SSBO offsets table */
#define VK_MTL_BDA_TBL_BUF_IDX      27u /* [[buffer(27)]]: Buffer Device Address GPU pointer table */
#define VK_MTL_OVF_BUF_IDX          28u /* [[buffer(28)]]: >31-buffer overflow GPU pointer table */
#define VK_INT_IND_SCRATCH_BUF    3814u /* 16 MiB GPU scratch indirect buffer for drawIndirectCount (3+ in-flight frames) */
#define VK_INT_IND_SCRATCH_BYTES  (16u * 1024u * 1024u)
/* 3815u, 3816u, 3819u retired: Tongs owns Option A bs_buf_id handles for bindless map, BDA table & descriptor heap */
#define VK_BINDLESS_SLICE_ELEMS   P_VK_BIND_BINDLESS_SLICE_ELEMS
#define VK_BINDLESS_MAX_SLICES    8u
#define VK_INT_BDA_TBL_BYTES      (BS_BDA_MAX_SLOTS * 8u) /* BS_BDA_MAX_SLOTS x uint64 GPU base addresses */
#define VK_INT_DESC_HEAP_BYTES    (56u * 1024u * 1024u)
#define VK_INT_DESC_STATIC_BYTES  (8u * 1024u * 1024u)
#define VK_INT_DESC_RING_BYTES    (16u * 1024u * 1024u)
#define VK_INT_TESS_IND_BUF       3820u /* 4 MiB GPU scratch indirect mesh-dispatch + draw-params buffer for tessellation */
#define VK_INT_TESS_IND_BYTES     (4u * 1024u * 1024u)
/* 3821u retired: Anvil owns Option A volumetric streaming scratch via anvil_cast_contract */
/* 3822u retired: p_vk_kit_sync owns per-pool chunked Option A visibility bs_buf_id handles */
#define VK_INT_RT_INST_BUF        3823u /* Scratch Metal RT instance descriptor buffer for VkAccelerationStructureInstanceKHR conversion (Shot 103) */
#define VK_INT_HIC_READBACK_BUF   3824u /* bs_mem-owned shared readback staging buffer for vkCopyImageToMemory */
#define VK_INT_RT_COMPACT_BUF     3825u /* 32 KiB (4096 x uint64) hardware RT compacted AS size query buffer */
#define VK_INT_RT_AS_MAP_BUF      3826u /* 32 KiB (4096 x uint64) AS slot -> Metal gpuResourceID table for GPU TLAS instance xform */
#define VK_INT_CLR_SCRATCH_BUF    3827u /* bs_mem-owned GPU scratch fill buffer for non-RT color image clears (A8/B4G4R4A4/RGB9E5) */
#define VK_INT_RT_ENV_RING_BUF    3828u /* 3-frame GPU bump ring for RT dispatch RtEnv, push_buf, dyn_offs & indirect args */
#define VK_INT_RT_INST_META_BUF   3829u /* Persistent GPU uint64 (custom_idx | sbt_off<<24) table (+3830u grow ping-pong) */
#define VK_INT_MESH_OVF_BUF       3831u /* Lazy 256 KiB Mesh->FS >124-scalar primitive overflow ring (1024 x 256B) */
#define VK_INT_MESH_OVF_BYTES     (256u * 1024u)
#define VK_INT_XFB_STATE_BUF      3832u /* Lazy XFB live/base byte counters + 4-frame control/indirect ring */
#define VK_INT_XFB_QUERY_BUF      3833u /* Lazy 64 KiB (4096 x 2 uint64) XFB stream written/needed query buffer */
#define VK_INT_XFB_QUERY_SLOTS    4096u
#define VK_INT_XFB_QUERY_BYTES    (VK_INT_XFB_QUERY_SLOTS * 16u)
#define VK_INT_RT_COMPACT_SLOTS   4096u
#define VK_INT_RT_COMPACT_BYTES   (VK_INT_RT_COMPACT_SLOTS * 8u)
#define VK_INT_RT_AS_MAP_SLOTS    BS_CORE_RT_MAX_ACCEL_STRUCTS
#define VK_INT_RT_AS_MAP_BYTES    (VK_INT_RT_AS_MAP_SLOTS * 8u)
#define VK_INT_SMP_DEFAULT        380u
#define VK_INT_SMP_NEAREST        381u
#define VK_INT_SMP_LINEAR_CLAMP   382u
#define VK_INT_DS_BASE            180u /* 180..195: 8 compare ops x 2 depth_write */
#define VK_INT_DS_OFF             196u /* Always + write=0 */
#define VK_INT_DS_CLR_S           197u /* Depth=Always+write=0, Stencil=Always+Replace(0xFF) */
#define VK_INT_DS_CLR_DS          198u /* Depth=Always+write=1, Stencil=Always+Replace(0xFF) */
#define VK_INT_DS_LE_WRITE        (VK_INT_DS_BASE + 3u * 2u + 1u)
#define VK_INT_REPACK_TEX_LIB_SLOT 180u
#define VK_INT_RT_ENTRY_LIB_SLOT  181u
#define VK_INT_RT_IND_LIB_SLOT    182u
#define VK_INT_YCBCR_LIB_SLOT     183u
#define VK_INT_FAN_IB_LIB_SLOT    184u
#define VK_INT_IREZ_LIB_SLOT      185u
#define VK_INT_RT_INST_LIB_SLOT   186u
#define VK_INT_BLIT_3D_LIB_SLOT   187u
#define VK_INT_QCOPY_LIB_SLOT     188u
#define VK_INT_MESH_STANDIN_LIB_SLOT 189u
#define VK_INT_CLEAR_MRT_LIB_SLOT 190u
#define VK_INT_TESS_IND_LIB_SLOT  191u
#define VK_INT_FILL_LIB_SLOT      192u
#define VK_INT_STANDIN_LIB_SLOT   193u
#define VK_INT_DREZ_LIB_SLOT      194u
#define VK_INT_U8_IB_LIB_SLOT     195u
#define VK_INT_BDA_REC_LIB_SLOT   196u
#define VK_INT_IND_CLAMP_LIB_SLOT 197u
#define VK_INT_BLIT_LIB_SLOT      198u
#define VK_INT_CLEAR_LIB_SLOT     199u
#define VK_INT_LIB_CAP            P_VK_SLOT_LIB_CAP
#define VK_INT_LIB_BASE           P_VK_SLOT_LIB_BASE
#define VK_INT_LIB_MAX            P_VK_SLOT_LIB_MAX
#define VK_INT_STANDIN_PSO_BASE   64u   /* 64..127: 64 lazy zero-stall graphics stand-in PSOs (disjoint from 1..63 GPL) */
#define VK_INT_BLIT_PSO_BASE      128u  /* 128..159: lazy per-format blit PSOs */
#define VK_INT_CLEAR_PSO_BASE     160u  /* 160..191: lazy per-format clear-attachment PSOs */
#define VK_INT_PSO_BASE           P_VK_SLOT_RPSO_BASE /* 200..65535: 65,336 unified graphics + MRT/VP-sign variant PSOs */
#define VK_INT_PSO_MAX            P_VK_SLOT_RPSO_MAX
#define VK_INT_CPSO_BASE          P_VK_SLOT_CPSO_USER_BASE
#define VK_INT_CPSO_MAX           P_VK_SLOT_CPSO_USER_MAX /* 161..65535: user compute PSOs (disjoint from int 1..32 & RT 33..160) */
#define VK_INT_RT_CPSO_BASE       P_VK_SLOT_RT_CPSO_BASE  /* 33..160: 128 linked Metal 4 RT pipeline compute PSOs */
#define VK_INT_RT_CPSO_MAX        P_VK_SLOT_RT_CPSO_MAX
#define VK_INT_TESS_IND_CPSO      (P_VK_SLOT_CPSO_INT_BASE + 0u)  /* 1: VkDraw[Indexed]Indirect -> Metal 4 mesh indirect */
#define VK_INT_RT_IND_CPSO        (P_VK_SLOT_CPSO_INT_BASE + 1u)  /* 2: VkTraceRaysIndirectCommandKHR -> MTLDispatchThreadsIndirectArguments + RtEnv */
#define VK_INT_BDA_REC_CPSO       (P_VK_SLOT_CPSO_INT_BASE + 2u)  /* 3: MTLBuffer.gpuAddress recorder for BDA */
#define VK_INT_IND_CLAMP_CPSO     (P_VK_SLOT_CPSO_INT_BASE + 3u)  /* 4: GPU drawIndirectCount clamping */
#define VK_INT_FILL_CPSO          (P_VK_SLOT_CPSO_INT_BASE + 4u)  /* 5: arbitrary-size GPU vkCmdFillBuffer */
#define VK_INT_U8_IB_CPSO         (P_VK_SLOT_CPSO_INT_BASE + 5u)  /* 6: VK_INDEX_TYPE_UINT8 -> uint16 GPU widening */
#define VK_INT_QCOPY_CPSO         (P_VK_SLOT_CPSO_INT_BASE + 6u)  /* 7: GPU vkCmdCopyQueryPoolResults */
#define VK_INT_RT_INST_CPSO       (P_VK_SLOT_CPSO_INT_BASE + 7u)  /* 8: GPU VkAccelerationStructureInstanceKHR -> Metal TLAS instances */
#define VK_INT_FAN_IB_CPSO        (P_VK_SLOT_CPSO_INT_BASE + 8u)  /* 9: GPU TRIANGLE_FAN direct IB expander */
#define VK_INT_FAN_IND_CPSO       (P_VK_SLOT_CPSO_INT_BASE + 9u)  /* 10: GPU TRIANGLE_FAN indirect args + IB expander */
#define VK_INT_YCBCR_2D_2D_CPSO   (P_VK_SLOT_CPSO_INT_BASE + 10u) /* 11: YCbCr 2D -> 2D reconstruct + color conversion */
#define VK_INT_YCBCR_2DA_2D_CPSO  (P_VK_SLOT_CPSO_INT_BASE + 11u) /* 12: YCbCr 2DArray -> 2D reconstruct + color conversion */
#define VK_INT_YCBCR_2D_2DA_CPSO  (P_VK_SLOT_CPSO_INT_BASE + 12u) /* 13: YCbCr 2D -> 2DArray reconstruct + color conversion */
#define VK_INT_YCBCR_2DA_2DA_CPSO (P_VK_SLOT_CPSO_INT_BASE + 13u) /* 14: YCbCr 2DArray -> 2DArray reconstruct + color conversion */
#define VK_INT_RT_AABB_PAD_CPSO   (P_VK_SLOT_CPSO_INT_BASE + 14u) /* 15: GPU AABB outward ULP pad + tight 24B pack */
#define VK_INT_REPACK_F_2D_CPSO   (P_VK_SLOT_CPSO_INT_BASE + 15u) /* 16: Border-safe float4 2D repack */
#define VK_INT_REPACK_F_2DA_CPSO  (P_VK_SLOT_CPSO_INT_BASE + 16u) /* 17: Border-safe float4 2DArray repack */
#define VK_INT_REPACK_F_3D_CPSO   (P_VK_SLOT_CPSO_INT_BASE + 17u) /* 18: Border-safe float4 3D repack */
#define VK_INT_REPACK_B5_2D_CPSO  (P_VK_SLOT_CPSO_INT_BASE + 18u) /* 19: Border-safe A1BGR5 -> BGR5A1 2D repack */
#define VK_INT_REPACK_B5_2DA_CPSO (P_VK_SLOT_CPSO_INT_BASE + 19u) /* 20: Border-safe A1BGR5 -> BGR5A1 2DArray repack */
#define VK_INT_REPACK_B5_3D_CPSO  (P_VK_SLOT_CPSO_INT_BASE + 20u) /* 21: Border-safe A1BGR5 -> BGR5A1 3D repack */
#define VK_INT_RT_IND2_CPSO       (P_VK_SLOT_CPSO_INT_BASE + 21u) /* 22: VkTraceRaysIndirectCommand2KHR -> MTLDispatchThreadsIndirectArguments + RtEnv */
#define VK_INT_RT_POS_PACK_CPSO   (P_VK_SLOT_CPSO_INT_BASE + 22u) /* 23: BLAS triangle vertices -> 48B per-primitive positions for position fetch */
#define VK_INT_XFB_IND_CPSO       (P_VK_SLOT_CPSO_INT_BASE + 23u) /* 24: XFB byte-count -> VkDrawIndirectCommand */
#define VK_INT_XFB_CTR_CPSO       (P_VK_SLOT_CPSO_INT_BASE + 24u) /* 25: XFB u32 counter copy/zero */

_Static_assert(VK_INT_REPACK_TEX_LIB_SLOT >= P_VK_SLOT_LIB_INT_BASE, "VK repack lib slot below P_VK_SLOT_LIB_INT_BASE");
_Static_assert((P_VK_SLOT_LIB_BASE - P_VK_SLOT_LIB_INT_BASE) <= 32u, "VK internal lib range exceeds uint32_t util_lib_mask");
_Static_assert(VK_INT_RT_ENTRY_LIB_SLOT >= P_VK_SLOT_LIB_INT_BASE,   "VK RT entry lib slot below P_VK_SLOT_LIB_INT_BASE");
_Static_assert(VK_INT_YCBCR_LIB_SLOT >= P_VK_SLOT_LIB_INT_BASE,      "VK internal lib slot below P_VK_SLOT_LIB_INT_BASE");
_Static_assert(P_VK_SLOT_BINFUNC_CAP == BS_CORE_MAX_BINARY_FUNCS,    "p_vk binfunc cap drift vs bs_core_abi.h");
_Static_assert(P_VK_SLOT_VFT_CAP == BS_CORE_MAX_VIS_FUNC_TABLES,     "p_vk VFT cap drift vs bs_core_abi.h");
_Static_assert(VK_INT_RT_ENV_RING_BUF >= VK_WIRE_RESERVED_BUF_LO &&
               (VK_INT_RT_INST_META_BUF + 1u) < VK_WIRE_RESERVED_BUF_HI,
               "VK_INT_RT_ENV_RING_BUF/META_BUF outside reserved internal buffer slot range");
_Static_assert(VK_INT_CLEAR_LIB_SLOT < P_VK_SLOT_LIB_BASE,           "VK internal lib slot collides with dynamic lib ring");
_Static_assert(VK_INT_STANDIN_PSO_BASE >= 64u,                       "VK StandIn PSO collides with GPL 1..63");
_Static_assert(VK_INT_STANDIN_PSO_BASE + 64u <= VK_INT_BLIT_PSO_BASE, "VK StandIn/Blit PSO overlap");
_Static_assert(VK_INT_BLIT_PSO_BASE + 32u <= VK_INT_CLEAR_PSO_BASE,   "VK Blit/Clear PSO overlap");
_Static_assert(VK_INT_CLEAR_PSO_BASE + 32u <= P_VK_SLOT_RPSO_BASE,    "VK Clear/dynamic RPSO overlap");
_Static_assert(VK_INT_XFB_CTR_CPSO <= P_VK_SLOT_CPSO_INT_MAX,       "VK internal CPSO slot overflows P_VK_SLOT_CPSO_INT_MAX");
_Static_assert(VK_INT_XFB_STATE_BUF >= VK_WIRE_RESERVED_BUF_LO &&
               VK_INT_XFB_QUERY_BUF <  VK_WIRE_RESERVED_BUF_HI,
               "VK_INT_XFB_{STATE,QUERY}_BUF outside reserved internal buffer slot range");
_Static_assert((P_VK_SLOT_CPSO_INT_MAX - P_VK_SLOT_CPSO_INT_BASE) < 32u,
               "VK internal CPSO range exceeds uint32_t util_cpso_mask");
_Static_assert(VK_INT_RT_AS_MAP_BUF >= VK_WIRE_RESERVED_BUF_LO &&
               VK_INT_RT_AS_MAP_BUF <  VK_WIRE_RESERVED_BUF_HI,
               "VK_INT_RT_AS_MAP_BUF outside reserved internal buffer slot range");
_Static_assert(VK_INT_HIC_READBACK_BUF >= VK_WIRE_RESERVED_BUF_LO &&
               VK_INT_HIC_READBACK_BUF <  VK_WIRE_RESERVED_BUF_HI,
               "VK_INT_HIC_READBACK_BUF outside reserved internal buffer slot range");
_Static_assert(VK_INT_CLR_SCRATCH_BUF >= VK_WIRE_RESERVED_BUF_LO &&
               VK_INT_CLR_SCRATCH_BUF <  VK_WIRE_RESERVED_BUF_HI,
               "VK_INT_CLR_SCRATCH_BUF outside reserved internal buffer slot range");

/* Host-side resolved render pass descriptor (synthesized on ARM64 from VK_CMD_BEGIN_RP_HOST / BEGIN_RENDERING_HOST) */
typedef struct vk_cmd_begin_pass {
    vk_cmd_hdr_t h;
    uint32_t     clear_color;
    uint32_t     clear_depth;
    float        rgba[4];
    float        depth;
    uint32_t     width;
    uint32_t     height;
    /* Extended attachment slots (0 = default swapchain offscreen RT / depth) */
    uint32_t     color_slot;
    uint32_t     color_gen;
    uint32_t     depth_slot;
    uint32_t     depth_gen;
    uint32_t     color_load;  /* BS_CORE_LOAD_* (0xFF -> derive from clear_color) */
    uint32_t     color_store; /* BS_CORE_STORE_* */
    uint32_t     depth_load;  /* BS_CORE_LOAD_* (0xFF -> derive from clear_depth) */
    uint32_t     depth_store; /* BS_CORE_STORE_* */
    uint32_t     mip_slice_flags; /* packed c0_lvl|c0_slc|d_lvl|d_slc -> bs_core_pass_desc_t.flags */
    uint32_t     color_fmt;       /* MTLPixelFormat of color attachment 0 (0 = BGRA8) */
    uint32_t     resolve_slot;    /* Optional MSAA resolve target texture slot (0 = none) */
    uint32_t     resolve_gen;
    uint32_t     resolve_mip_slice; /* bit31=explicit: bits0..3=lvl, 4..15=slc; 0=inherit c0 */
    uint32_t     sample_count;    /* 0 or 1 = single-sample; >1 = MSAA */
    uint32_t     stencil_pack;    /* bit8=valid, bits0..1=sstore, bits4..5=sload, bits16..23=clear_stencil */
    uint32_t     depth_resolve_slot;    /* Optional MSAA depth/stencil resolve target (0 = none) */
    uint32_t     depth_resolve_gen;
    uint32_t     depth_resolve_mode;    /* BS_CORE_DS_RESOLVE_* */
    uint32_t     stencil_resolve_mode;  /* BS_CORE_DS_RESOLVE_* */
    uint32_t     depth_resolve_mip_slc; /* bits0..3=level, 4..15=slice */
    uint32_t     layer_count;           /* Framebuffer / DynamicRendering layerCount (1 = single-layer) */
    /* Optional MRT extra color attachments 1..BS_CORE_MAX_COLOR_ATTS-1 */
    uint32_t                  extra_color_count;
    bs_core_extra_color_att_t extra_colors[BS_CORE_MAX_COLOR_ATTS - 1u];
} vk_cmd_begin_pass_t;

/* Host-side depth-stencil Core asset descriptor alias */
typedef bs_core_ds_stencil_desc_t vk_create_ds_stencil_pkt_t;

/* Vulkan VkDescriptorType frozen constants (shared across desc/analysis/pass modules) */
#define VK_DT_SAMPLER                    0u
#define VK_DT_COMBINED_IMAGE_SAMPLER     1u
#define VK_DT_SAMPLED_IMAGE              2u
#define VK_DT_STORAGE_IMAGE              3u
#define VK_DT_UNIFORM_TEXEL_BUFFER       4u
#define VK_DT_STORAGE_TEXEL_BUFFER       5u
#define VK_DT_UNIFORM_BUFFER             6u
#define VK_DT_STORAGE_BUFFER             7u
#define VK_DT_UNIFORM_BUFFER_DYNAMIC     8u
#define VK_DT_STORAGE_BUFFER_DYNAMIC     9u
#define VK_DT_INPUT_ATTACHMENT           10u
#define VK_DT_INLINE_UNIFORM_BLOCK       1000138000u
#define VK_DT_ACCELERATION_STRUCTURE_KHR 1000150000u
#define VK_DT_MUTABLE_EXT                1000351000u

/* Compact stack-friendly physical texture read mask covering Tier-1 [1..4095] bitset
 * plus exact Tier-2 [4096..65535] slot list (overflow latches conservative read-all).
 * Manipulated strictly via vk_pass_hazards_{mark_vtex_read_mask,mark_ds_reads,mask_test}. */
typedef struct vk_hazard_read_mask {
    uint64_t t1_bits[64];
    uint32_t t2_slots[16];
    uint32_t t2_cnt;
    uint8_t  t2_overflow;
} vk_hazard_read_mask_t;

/* Cohesive descriptor for sample-0 integer MSAA color resolve (render-pass & vkCmdResolveImage). */
typedef struct vk_int_resolve_desc {
    uint32_t src_vtex;
    uint32_t src_gen;
    uint32_t dst_vtex;
    uint32_t dst_gen;
    uint32_t dst_mtl_fmt;
    uint16_t src_mip;
    uint16_t src_layer;
    uint16_t dst_mip;
    uint16_t dst_layer;
    uint16_t layer_count;
    uint16_t is_subrect;
    int32_t  src_x;
    int32_t  src_y;
    uint32_t dst_x;
    uint32_t dst_y;
    uint32_t width;
    uint32_t height;
    uint8_t  is_ds_compat;
} vk_int_resolve_desc_t;

/* Typed internal blit / depth-resolve / integer-MSAA-resolve PSO kinds. */
typedef enum vk_blit_pso_kind {
    VK_BLIT_PSO_2D            = 0u,
    VK_BLIT_PSO_2D_NEAR       = 1u,
    VK_BLIT_PSO_2D_ARRAY      = 2u,
    VK_BLIT_PSO_2D_ARRAY_NEAR = 3u,
    VK_BLIT_PSO_3D            = 4u,
    VK_BLIT_PSO_3D_NEAR       = 5u,
    VK_BLIT_PSO_DREZ          = 6u,
    VK_BLIT_PSO_IREZ_2D       = 7u,
    VK_BLIT_PSO_IREZ_2D_ARRAY = 8u,
    VK_BLIT_PSO_KIND_COUNT    = 9u
} vk_blit_pso_kind_t;

#define VK_CLEAR_PSO_FLAG_DEPTH_ONLY (1u << 0)
#define VK_CLEAR_PSO_FLAG_LAYERED    (1u << 1)

/* Cohesive descriptor for lazy clear-attachment PSO lookup/compilation. */
typedef struct vk_clear_pso_desc {
    uint32_t color_fmt;
    uint32_t sample_count;
    uint32_t flags;        /* VK_CLEAR_PSO_FLAG_* */
    uint32_t target_att;
    uint32_t extra_cnt;
    uint32_t extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1u];
} vk_clear_pso_desc_t;

/* Canonical bitflags for vk_pass_exec_quiesce() and injected quiesce callbacks. */
#define VK_PASS_QUIESCE_MRT      (1u << 0) /* Flush open MRT-superset pass & clear mrt_sup.valid */
#define VK_PASS_QUIESCE_CLEARS   (1u << 1) /* Flush pending deferred Anvil stream clears */
#define VK_PASS_QUIESCE_DEFERRED (1u << 2) /* Break open deferred render pass */
#define VK_PASS_QUIESCE_ALL      (VK_PASS_QUIESCE_MRT | VK_PASS_QUIESCE_CLEARS | VK_PASS_QUIESCE_DEFERRED)

/* Pull vertex-buffer binding count (asserted == P_VK_BIND_MAX_PULL_BINDS in p_vk_core.c). */
#define VK_MAX_PULL_BINDS        16u

/* Packed fragment-shader metadata carried in uint16_t fs_cm / fs_lib_color_mask[]:
 * bits 0..7 = active color outputs, bit 8 = color mask valid,
 * bits 9..13 = post-opt BS_SMELTER_FS_FLAG_* TBDR bits, bit 14 = TBDR flags valid. */
#define VK_FSCM_COLOR_MASK       0x00FFu
#define VK_FSCM_VALID_BIT        0x0100u
#define VK_FSCM_TBDR_SHIFT       9u
#define VK_FSCM_TBDR_MASK        0x001Fu
#define VK_FSCM_TBDR_VALID       0x4000u
#define VK_FSCM_MESH_OVF_BIT     0x8000u

/* Cohesive POD snapshot of Vulkan graphics & compute binding state shared across
 * command playback (vk_cmd_exec), render-pass execution (vk_pass_exec), prescan
 * (vk_pass_prescan), and pass-elision optimizers (vk_pass_opt). */
typedef struct vk_gfx_state {
    bs_buf_id ib_buf;
    uint32_t ib_slot;
    uint32_t ib_gen;
    uint32_t ib_byte_offset;
    uint32_t ib_is_u32;
    uint32_t ib_vbuf;
    uint32_t ib_rel_off;
    uint64_t ib_byte_size;
    uint64_t ib_avail_bytes;
    uint8_t  ib_is_u8;
    uint8_t  cur_prim_restart;

    uint32_t cur_cull_mode;
    uint32_t cur_front_face;
    uint32_t cur_prim_type;
    uint32_t cur_vgpso_id;
    uint32_t cur_pso_slot;
    uint32_t cur_pso_gen;

    uint32_t cur_ds_slot;
    uint32_t cur_ds_gen;
    uint32_t cur_ds_base_slot;
    uint32_t cur_depth_test;
    uint32_t cur_depth_write;
    uint32_t cur_depth_op;
    uint32_t cur_stencil_ref;
    uint32_t cur_stencil_dyn_mask;
    uint32_t cur_stencil_cmp_f, cur_stencil_cmp_b;
    uint32_t cur_stencil_wr_f, cur_stencil_wr_b;
    uint32_t cur_stencil_en_dyn, cur_stencil_en;
    uint32_t cur_stencil_op_dyn_f, cur_stencil_op_dyn_b;
    bs_core_stencil_face_t cur_stencil_f, cur_stencil_b;

    uint32_t cur_raster_dirty;
    uint32_t cur_depth_bias_en;
    uint32_t cur_depth_clip_clamp;
    uint32_t cur_fill_mode_lines;
    uint32_t cur_raster_discard;
    uint32_t cur_static_raster_discard;
    uint32_t cur_vb_dyn_stride;
    uint32_t cur_robust_vtx;
    uint32_t cur_vb_strides[VK_MAX_PULL_BINDS];
    uint32_t cur_vb_sizes[VK_MAX_PULL_BINDS];
    uint32_t cur_vb_stride_set_mask;
    uint32_t vb_strides_dirty;
    float    cur_depth_bias;
    float    cur_slope_scale;
    float    cur_bias_clamp;
    float    cur_blend_rgba[4];
    uint32_t cur_depth_bounds_en;
    uint32_t cur_depth_bounds_empty;
    float    cur_depth_bounds_min;
    float    cur_depth_bounds_max;
    float    cur_line_width;
    uint32_t cur_line_stipple_factor;
    uint32_t cur_line_stipple_pattern;
    uint8_t  cur_line_raster_mode;
    uint8_t  cur_wide_line; /* 0=no, 1=line topo quad, 2=POLYGON_MODE_LINE quad */
    uint8_t  cur_pso_sample_count;
    uint8_t  cur_sl_enable;
    uint8_t  cur_sl_dynamic;
    uint8_t  cur_sl_static_cnt;
    uint8_t  cur_sl_dyn_cnt;
    bs_core_sample_pos_t cur_sl_static[8];
    bs_core_sample_pos_t cur_sl_dyn[8];

    bs_core_viewport_t vps[BS_CORE_MAX_VIEWPORTS];
    bs_core_scissor_t  scs[BS_CORE_MAX_VIEWPORTS];
    uint8_t            vp_count, sc_count;
    uint16_t           vp_valid_mask, sc_valid_mask;
    uint32_t           vp_set, sc_set, sc_empty;

    uint32_t cur_bound_ds[8];
    uint32_t cur_bound_comp_ds[8];
    uint8_t   cur_vb_valid[VK_MAX_PULL_BINDS];
    bs_buf_id cur_vb_buf[VK_MAX_PULL_BINDS];
    uint32_t  cur_vb_slot[VK_MAX_PULL_BINDS];
    uint32_t  cur_vb_gen[VK_MAX_PULL_BINDS];
    uint32_t  cur_vb_off[VK_MAX_PULL_BINDS];
    uint32_t cur_vb0_vbuf;
    uint32_t cur_vb0_voff;

    uint8_t  cur_is_tess;
    uint8_t  cur_patch_cp;
    uint8_t  cur_tess_obj_tpg;
    uint8_t  cur_tess_obj_z;
    uint8_t  cur_vk_topo;
    uint8_t  cur_gs_out_topo;
    uint8_t  cur_is_mesh;
    uint8_t  cur_stage_mask;
    uint16_t cur_mesh_obj_tpg[3];
    uint16_t cur_mesh_mesh_tpg[3];
    uint8_t  cur_vp_neg;
    uint8_t  cur_view_active;
    uint32_t cur_view_index;
    uint32_t cur_view_iter;

    uint8_t  push_buf[256];
    uint32_t push_len;
} vk_gfx_state_t;

/* Packed barrier-action telemetry (bits[15:0]=flags, bits[39:16]=mtl_src, bits[63:40]=mtl_dst). */
#define VK_BAR_ACT_COMP_SYNC   (1u << 0)
#define VK_BAR_ACT_HZ_FLUSH    (1u << 1)
#define VK_BAR_ACT_HZ_GLOBAL   (1u << 2)
#define VK_BAR_ACT_HZ_IMG_ONLY (1u << 3)
#define VK_BAR_ACT_ELIDE_COMP  (1u << 4)
#define VK_BAR_ACT_ELIDE_ATT   (1u << 5)
#define VK_BAR_ACT_MRT_QUIESCE (1u << 6)
#define VK_BAR_ACT_MRT_DEFER   (1u << 7)
#define VK_BAR_ACT_SPLIT_PASS  (1u << 8)
#define VK_BAR_ACT_INTRAPASS   (1u << 9)
#define VK_BAR_ACT_BREAK_DEF   (1u << 10)
#define VK_BAR_ACT_EMIT_STAGE  (1u << 11)
#define VK_BAR_PACK(act, msrc, mdst) \
    (((uint64_t)((act) & 0xFFFFu)) | \
     (((uint64_t)((msrc) & 0xFFFFFFu)) << 16) | \
     (((uint64_t)((mdst) & 0xFFFFFFu)) << 40))

/* Live-capture query lifecycle trace POD (Layer-1 p_vk_kit_sync -> DIP -> Layer-2b diag). */
#define VK_QTRACE_OP_CREATE     0u
#define VK_QTRACE_OP_DESTROY    1u
#define VK_QTRACE_OP_HOST_RESET 2u
#define VK_QTRACE_OP_RESULTS    3u

typedef struct vk_sync_query_trace {
    uint32_t op;
    uint32_t qp_id;
    uint32_t first;
    uint32_t count;
    uint32_t flags;
    uint64_t done_n;
    uint64_t host_frame_n;
    uint64_t max_lgf;
    uint8_t  reset_mode; /* 0=cpu_zero, 1=gpu_blit, 2=wait_cpu_zero, 3=sw_only */
    uint8_t  all_ready;
    uint8_t  flushed;
    uint8_t  val_cnt;
    uint8_t  hw_kind;
    uint32_t pool_count;
    uint64_t vals[16];
    uint64_t sub_frames[16];
    uint8_t  avails[16];
} vk_sync_query_trace_t;

#endif /* P_VK_INTERNAL_H */
