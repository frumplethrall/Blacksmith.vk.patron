/*
 * Blacksmith/patrons/patron_vk/kit_spirv/p_vk_kit_spirv.h
 * Vulkan Patron Private SPIR-V Kit -> Neutral Smelter Shader Ops / Apple Metal 4.0 AIR.
 *
 * Owned strictly by the Vulkan Patron (patrons/patron_vk/); NEVER shipped in blacksmith.bsmith
 * or Blacksmith's Wine/Vulkan-free SDK headers. Decodes SPIR-V, maps the Vulkan ABI (sets, bindings,
 * push constants, specialization constants, tessellation/geometry lowering) onto Smelter neutral ops.
 *
 * Pure C23 header — ZERO Metal, ObjC, AppKit, Win32, or static inline functions (Gate A7).
 */
#ifndef P_VK_KIT_SPIRV_H
#define P_VK_KIT_SPIRV_H

#include "bs_abi_binding.h"
#include "bs_bellows_mem_ops.h"
#include "bs_smelter.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_kit_spirv_ctx p_vk_kit_spirv_ctx_t;
struct bs_forge_shader_contract_v1;

/* ============================================================================
 * Vulkan Patron Private Metal 4 ArgumentTable Binding Layout & Helpers
 * (Owned strictly by patrons/patron_vk/; never exposed below Patrons.)
 * ============================================================================ */
#define P_VK_BIND_MESH_OVF_BUF_IDX       0u /* Native Mesh+FS >124-scalar primitive overflow buffer (no VBs) */
#define P_VK_BIND_DRAW_ID_BUF_IDX       19u /* Synthetic per-draw gl_DrawID / indirect DrawID buffer */
#define P_VK_BIND_SPEC_UBO_IDX          23u /* Specialization-constant inline UBO */
#define P_VK_BIND_PUSH_BUF_IDX          29u /* Push-constant inline buffer */
#define P_VK_BIND_VIEW_IDX_BUF_IDX      30u /* Multiview gl_ViewIndex inline buffer (graphics stages) */
#define P_VK_BIND_DISPATCH_BASE_BUF_IDX 30u /* Compute vkCmdDispatchBase uint4 inline buffer (compute stage) */

#define P_VK_BIND_MAX_SPECS             32u
#define P_VK_BIND_MAX_PULL_BINDS        16u
#define P_VK_BIND_MAX_BIND_MAP          1024u
#define P_VK_BIND_BINDLESS_SLICE_ELEMS  1000000u
#define P_VK_BIND_MAX_ATTRS             8u
#define P_VK_BIND_MAX_PULL_ATTRS        16u

#define P_VK_BIND_FLAG_ARGBUF           (1u << 0)
#define P_VK_BIND_FLAG_DYNAMIC          (1u << 1)
#define P_VK_BIND_FLAG_INLINE           (1u << 2)
#define P_VK_BIND_FLAG_BINDLESS         (1u << 3)
#define P_VK_BIND_FLAG_IND_TABLE        (1u << 4)

typedef struct p_vk_kit_spirv_bind_entry {
    uint8_t  set;
    uint8_t  kind;     /* 0 = buffer, 1 = texture, 2 = sampler, 3 = argbuf size_buf_id */
    uint8_t  flags;    /* P_VK_BIND_FLAG_* */
    uint8_t  slice_id; /* Bindless slice index 0..7 */
    uint16_t msl_idx;  /* Metal discrete slot OR Tier-2 ArgBuf [[id(N)]] */
    uint16_t aux;      /* Array count, dyn_idx, or inline byte_len */
    uint32_t binding;  /* Full 32-bit descriptor binding number */
} p_vk_kit_spirv_bind_entry_t;

typedef struct p_vk_kit_spirv_spec_const {
    uint32_t constant_id;
    uint32_t byte_size;
    uint64_t value_u64;
} p_vk_kit_spirv_spec_const_t;

typedef struct p_vk_kit_spirv_pull_attr {
    uint16_t location;
    uint16_t binding;
    uint32_t mtl_format;
    uint32_t offset;
} p_vk_kit_spirv_pull_attr_t;

typedef struct p_vk_kit_spirv_pull_bind {
    uint32_t stride;
    uint32_t step_function; /* 1 = per-vertex, 2 = per-instance */
    uint32_t divisor;       /* 0/1 = std, 0xFFFFFFFF = divisor 0, >1 = inst/div */
} p_vk_kit_spirv_pull_bind_t;

typedef struct p_vk_kit_spirv_pull_vtx {
    uint32_t                   attr_count;
    uint32_t                   bind_count;
    uint32_t                   dyn_stride_mask;
    p_vk_kit_spirv_pull_attr_t attrs[P_VK_BIND_MAX_PULL_ATTRS];
    p_vk_kit_spirv_pull_bind_t binds[P_VK_BIND_MAX_PULL_BINDS];
} p_vk_kit_spirv_pull_vtx_t;

/* Vulkan Patron-private GPU control block for VK_EXT_transform_feedback capture. */
#define P_VK_XFB_CTRL_FLAG_ACTIVE         (1u << 0)
#define P_VK_XFB_CTRL_FLAG_RASTER_DISCARD (1u << 1)

typedef struct p_vk_kit_spirv_xfb_ctrl {
    uint32_t flags;              /* P_VK_XFB_CTRL_FLAG_* */
    uint32_t prims_per_inst;     /* Primitives per instance (0 = derive from tdp) */
    uint64_t dst_addr[4];        /* Bound XFB buffer GPU addr + offset (0 if unbound) */
    uint32_t max_bytes[4];       /* Effective byte capacity per XFB buffer */
    uint64_t ctr_addr[4];        /* GPU addr of uint32_t live byte counter [0..3] */
    uint64_t base_addr[4];       /* GPU addr of read-only draw-start uint32_t base [0..3] */
    uint64_t q_written_addr[4];  /* GPU addr of uint64_t stream primitivesWritten (0 if none) */
    uint64_t q_needed_addr[4];   /* GPU addr of uint64_t stream primitivesNeeded (0 if none) */
    uint32_t stream_prim_ctr[4]; /* Per-draw atomic primitive counter for GS/TES dynamic XFB */
    uint32_t pad_[2];
} p_vk_kit_spirv_xfb_ctrl_t;

/* Deterministic Vulkan (set, binding) -> Metal 4 ArgumentTable slot formulas. */
[[gnu::const]] uint32_t p_vk_kit_spirv_vtx_buf_idx(uint32_t binding);
[[gnu::const]] uint32_t p_vk_kit_spirv_buf_idx(uint32_t set, uint32_t bind);
[[gnu::const]] uint32_t p_vk_kit_spirv_tex_idx(uint32_t set, uint32_t bind);
[[gnu::const]] uint32_t p_vk_kit_spirv_smp_idx(uint32_t set, uint32_t bind);

/* Vulkan bind-map lookup, ArgBuf end-ID bound, overflow check, and pull-vertex predicate. */
[[gnu::pure]] int                                p_vk_kit_spirv_pull_vtx_needed(const p_vk_kit_spirv_pull_vtx_t *pv);
[[gnu::pure]] const p_vk_kit_spirv_bind_entry_t *p_vk_kit_spirv_bind_map_find(
    const p_vk_kit_spirv_bind_entry_t *bind_map, uint32_t bind_map_count,
    uint32_t set, uint32_t binding, uint32_t kind);
[[gnu::pure]] uint32_t                           p_vk_kit_spirv_bind_map_argbuf_end_id(
    const p_vk_kit_spirv_bind_entry_t *bind_map, uint32_t bind_map_count, uint32_t set);
[[gnu::pure]] int                                p_vk_kit_spirv_bind_map_has_overflow(
    const p_vk_kit_spirv_bind_entry_t *bind_map, uint32_t bind_map_count);

/* Fill Vulkan Patron's private Metal 4 utility shader slot/entry/BDA config for Smelter. */
void p_vk_kit_spirv_util_cfg(bs_smelter_util_kind_t kind, bs_smelter_util_cfg_t *out);

typedef struct p_vk_kit_spirv_deps {
    bs_mem_t                                 *mem;
    bs_smelter_ctx_t                         *smelter;        /* Smelter instance owned by Forge/Shopkeep */
    const struct bs_forge_shader_contract_v1 *shader_vt;      /* Forge "forge.shader.v1" doorway */
    uint32_t                                  target_air_ver; /* BS_SMELTER_TARGET_* */
    uint32_t                                  opt_level;      /* 0 = O0, 1 = O1, 2 = O2 AGX */
    uint32_t                                  flags;          /* BS_SMELTER_CTX_FLAG_* */
} p_vk_kit_spirv_deps_t;

/* Vulkan Patron-private per-attachment format classes for programmable-blending VkLogicOp lowering. */
enum p_vk_logic_fmt {
    P_VK_LOGIC_FMT_NONE       = 0u, /* SFLOAT / UFLOAT / sRGB / unused: logicOp passes through unmodified */
    P_VK_LOGIC_FMT_UNORM8     = 1u,
    P_VK_LOGIC_FMT_UNORM16    = 2u,
    P_VK_LOGIC_FMT_SNORM8     = 3u,
    P_VK_LOGIC_FMT_SNORM16    = 4u,
    P_VK_LOGIC_FMT_UNORM10_A2 = 5u,
    P_VK_LOGIC_FMT_UNORM565   = 6u,
    P_VK_LOGIC_FMT_UNORM5551  = 7u,
    P_VK_LOGIC_FMT_UNORM4     = 8u,
    P_VK_LOGIC_FMT_UINT8      = 9u,
    P_VK_LOGIC_FMT_UINT16     = 10u,
    P_VK_LOGIC_FMT_UINT32     = 11u,
    P_VK_LOGIC_FMT_UINT10_A2  = 12u,
    P_VK_LOGIC_FMT_SINT8      = 13u,
    P_VK_LOGIC_FMT_SINT16     = 14u,
    P_VK_LOGIC_FMT_SINT32     = 15u,
};

/* Pipeline-aware RT stage RtCtx demand bits (0 in stage_req -> conservative P_VK_RT_CTX_NEED_ALL). */
#define P_VK_RT_CTX_NEED_PRIM_ID      (1u << 0)
#define P_VK_RT_CTX_NEED_GEOM_ID      (1u << 1)
#define P_VK_RT_CTX_NEED_INST_ID      (1u << 2)
#define P_VK_RT_CTX_NEED_CUSTOM_IDX   (1u << 3)
#define P_VK_RT_CTX_NEED_OBJ_RAY      (1u << 4)
#define P_VK_RT_CTX_NEED_OBJ_TO_WORLD (1u << 5)
#define P_VK_RT_CTX_NEED_WORLD_TO_OBJ (1u << 6)
#define P_VK_RT_CTX_NEED_HIT_KIND     (1u << 7)
#define P_VK_RT_CTX_NEED_BARY         (1u << 8)
#define P_VK_RT_CTX_NEED_PRIM_DATA    (1u << 9)
#define P_VK_RT_CTX_NEED_SBT_REC      (1u << 10)
#define P_VK_RT_CTX_NEED_RAY_TMAX     (1u << 11)
#define P_VK_RT_CTX_NEED_ALL          0x0FFFu
#define P_VK_RT_CTX_NEED_KNOWN        (1u << 31) /* Explicit scanned mask (distinguishes 0-need from unset 0) */

/* Pipeline-aware RT lowering hints (0 = conservative legacy behavior). */
#define P_VK_RT_PIPE_HINT_NO_RINT       (1u << 0) /* 0 intersection stages in pipeline */
#define P_VK_RT_PIPE_HINT_NO_RAHIT      (1u << 1) /* 0 any-hit stages in pipeline */
#define P_VK_RT_PIPE_HINT_NO_LIVE_RMISS (1u << 2) /* all miss stages are proven no-ops or absent */
#define P_VK_RT_PIPE_HINT_NO_AABB_GEOM  (1u << 3) /* caller guarantees TLAS contains no AABBs */

typedef struct p_vk_kit_spirv_rt_stage_info {
    uint32_t ctx_need_mask; /* Bitwise OR of P_VK_RT_CTX_NEED_* read by this stage */
    uint8_t  is_noop;       /* 1 = matched entry point body is pure return (no ops/side effects) */
    uint8_t  has_trace;     /* 1 = invokes OpTraceRayKHR or OpExecuteCallableKHR */
    uint8_t  pad_[2];
} p_vk_kit_spirv_rt_stage_info_t;

int p_vk_kit_spirv_scan_rt_stage(const uint32_t *words, uint32_t word_count,
                                 uint32_t stage, const char *spv_entry_or_null,
                                 p_vk_kit_spirv_rt_stage_info_t *out);

typedef struct p_vk_kit_spirv_stage_req {
    const uint32_t                *words;
    uint32_t                       word_count;
    uint32_t                       stage;           /* BS_SMELTER_STAGE_* */
    uint32_t                       flip_y;
    uint32_t                       argbuf_set_mask;
    uint32_t                       spec_ubo_mode;
    uint32_t                       hw_spec_const_mode;
    uint32_t                       disable_rasterization;
    uint32_t                       strip_point_size;/* 1 = non-point topology: ignore BuiltIn PointSize outputs */
    uint32_t                       robust_flags;    /* BS_SMELTER_ROBUST_* */
    uint32_t                       compile_flags;   /* BS_SMELTER_COMPILE_FLAG_* */
    uint32_t                       sample_shading;  /* 1 = force per-sample FS shading & sample-rate FragCoord */
    uint32_t                       sample_mask_kill;/* ~pSampleMask[0] (0 = all samples enabled; kills masked bits) */
    uint32_t                       multiview;       /* 1 = pipeline executes inside viewMask != 0 multiview pass */
    uint32_t                       dispatch_base;   /* 1 = compute pipeline allows non-zero vkCmdDispatchBase */
    uint32_t                       poly_point;      /* 1 = mesh shader VK_POLYGON_MODE_POINT (tri -> point) */
    uint8_t                        fs_att_class[8];     /* 0=auto/SPIR-V, 1=float4, 2=uint4, 3=int4 */
    uint8_t                        fs_att_logic_fmt[8]; /* enum p_vk_logic_fmt per color attachment 0..7 */
    uint8_t                        logic_op_enable;     /* 1 = lower VkLogicOp via Metal [[color(N)]] */
    uint8_t                        logic_op;            /* raw VkLogicOp (0..15) */
    uint8_t                        has_subpass_fusion;  /* 1 = fused deferred subpass: remap outputs & SubpassData -> [[color(N)]] */
    int8_t                         subpass_color_out_slot[8]; /* logical FS output loc -> union physical [[color(N)]] (-1=identity) */
    int8_t                         subpass_color_in_slot[8];  /* InputAttachmentIndex -> union physical [[color(N)]] (-1=DRAM tex) */
    uint32_t                       rt_ctx_need_mask;    /* 0 -> P_VK_RT_CTX_NEED_ALL */
    uint32_t                       rt_pipe_hints;       /* P_VK_RT_PIPE_HINT_* */
    uint32_t                       spec_count;
    p_vk_kit_spirv_spec_const_t        specs[P_VK_BIND_MAX_SPECS];
    const p_vk_kit_spirv_pull_vtx_t   *pull_vtx;
    uint32_t                       bind_map_count;
    const p_vk_kit_spirv_bind_entry_t *bind_map;
    const char                    *entry_name;      /* Optional Metal entry name (NULL/"" -> stage default) */
    const char                    *spv_entry_name;  /* Optional SPIR-V OpEntryPoint name (NULL/"" -> first match) */
} p_vk_kit_spirv_stage_req_t;

typedef struct p_vk_kit_spirv_gfx_pair_req {
    p_vk_kit_spirv_stage_req_t vs;
    p_vk_kit_spirv_stage_req_t fs;
    uint32_t                 color_att_mask;      /* Active color attachments bitmask (0 = keep all FS RTs) */
    uint32_t                 provoking_flat_mask; /* Extra varying locations forced [[flat]] */
} p_vk_kit_spirv_gfx_pair_req_t;

typedef struct p_vk_kit_spirv_tess_req {
    const uint32_t                *vs_words;
    uint32_t                       vs_word_count;
    const uint32_t                *tcs_words;             /* Optional (NULL = pass-through TCS) */
    uint32_t                       tcs_word_count;
    const uint32_t                *tes_words;
    uint32_t                       tes_word_count;
    uint32_t                       patch_control_points;  /* 1..32 */
    uint32_t                       tess_domain_origin;    /* 0=upper_left, 1=lower_left */
    uint32_t                       disable_rasterization; /* 1 = rasterizerDiscardEnable (unique-vertex TES only) */
    uint32_t                       poly_point;            /* 1 = VK_POLYGON_MODE_POINT (TES or TES+GS tri -> point) */
    uint32_t                       vs_spec_count;
    p_vk_kit_spirv_spec_const_t        vs_specs[P_VK_BIND_MAX_SPECS];
    uint32_t                       tcs_spec_count;
    p_vk_kit_spirv_spec_const_t        tcs_specs[P_VK_BIND_MAX_SPECS];
    uint32_t                       tes_spec_count;
    p_vk_kit_spirv_spec_const_t        tes_specs[P_VK_BIND_MAX_SPECS];
    const p_vk_kit_spirv_pull_vtx_t   *pull_vtx;
    uint32_t                       bind_map_count;
    const p_vk_kit_spirv_bind_entry_t *bind_map;
    uint32_t                       argbuf_set_mask;
    const char                    *vs_spv_entry;
    const char                    *tcs_spv_entry;
    const char                    *tes_spv_entry;
    uint32_t                       vs_robust_flags;
    uint32_t                       tcs_robust_flags;
    uint32_t                       tes_robust_flags;
    uint32_t                       multiview;
    uint32_t                       rasterization_stream;  /* VkPipelineRasterizationStateStreamCreateInfoEXT */
    const uint32_t                *gs_words;              /* Optional combined VS+[TCS]+TES+GS */
    uint32_t                       gs_word_count;
    uint32_t                       gs_spec_count;
    p_vk_kit_spirv_spec_const_t        gs_specs[P_VK_BIND_MAX_SPECS];
    const char                    *gs_spv_entry;
    uint32_t                       gs_robust_flags;
    const p_vk_kit_spirv_stage_req_t *fs_req;             /* Optional: cross-stage link Mesh<->FS */
    uint8_t                       *out_fs_air;
    uint32_t                       fs_air_cap;
    bs_smelter_artifact_t         *out_fs_art;
} p_vk_kit_spirv_tess_req_t;

typedef struct p_vk_kit_spirv_tess_artifact {
    uint32_t obj_air_len;
    uint32_t mesh_air_len;
    uint32_t payload_bytes;
    uint32_t max_obj_threads;
    uint32_t max_mesh_threads;
    uint32_t max_mesh_grid_tgs;
    uint32_t in_cp_count;
    uint32_t out_cp_count;
    uint32_t domain;            /* 0=quads, 1=triangles, 2=isolines */
    uint32_t obj_grid_z;        /* Object threadgroup grid Z slices (1 for tess-only, 1..32 for tess+GS) */
    uint32_t out_topology;      /* Output primitive topology (0=tri, 1=line, 2=point) */
    uint8_t  air_ver_minor;
    uint8_t  metal_ver_major;
    uint8_t  metal_ver_minor;
    uint8_t  pad0_;
} p_vk_kit_spirv_tess_artifact_t;

/* Synthetic VS-only Object+Mesh lowering modes (when gs_words == NULL) */
#define P_VK_KIT_SPIRV_SYNTH_VS_NONE        0u /* Standard VS + GS pipeline */
#define P_VK_KIT_SPIRV_SYNTH_VS_POLY_POINT  1u /* Triangle -> Points w/ Vulkan face culling */
#define P_VK_KIT_SPIRV_SYNTH_VS_PASSTHROUGH 2u /* Topology-preserving VS -> Mesh (CullDistance / XFB) */
#define P_VK_KIT_SPIRV_SYNTH_VS_WIDE_LINE   3u /* Line / POLY_LINE -> Vulkan parallelogram quads */

typedef struct p_vk_kit_spirv_gs_req {
    const uint32_t                *vs_words;
    uint32_t                       vs_word_count;
    const uint32_t                *gs_words;
    uint32_t                       gs_word_count;
    uint8_t                        flip_y;
    uint8_t                        synth_vs_mode; /* P_VK_KIT_SPIRV_SYNTH_VS_* */
    uint8_t                        synth_vs_topo; /* PASSTHROUGH primitive class: 0=tri(3v), 1=line(2v), 2=point(1v) */
    uint8_t                        poly_point;    /* 1 = real GS VK_POLYGON_MODE_POINT (tri strip -> point) */
    uint32_t                       vs_spec_count;
    p_vk_kit_spirv_spec_const_t        vs_specs[P_VK_BIND_MAX_SPECS];
    uint32_t                       gs_spec_count;
    p_vk_kit_spirv_spec_const_t        gs_specs[P_VK_BIND_MAX_SPECS];
    const p_vk_kit_spirv_pull_vtx_t   *pull_vtx;
    uint32_t                       bind_map_count;
    const p_vk_kit_spirv_bind_entry_t *bind_map;
    uint32_t                       argbuf_set_mask;
    const char                    *vs_spv_entry;
    const char                    *gs_spv_entry;
    uint32_t                       vs_robust_flags;
    uint32_t                       gs_robust_flags;
    uint32_t                       multiview;
    uint32_t                       rasterization_stream;  /* VkPipelineRasterizationStateStreamCreateInfoEXT */
    const p_vk_kit_spirv_stage_req_t *fs_req;             /* Optional: cross-stage link Mesh<->FS */
    uint8_t                       *out_fs_air;
    uint32_t                       fs_air_cap;
    bs_smelter_artifact_t         *out_fs_art;
} p_vk_kit_spirv_gs_req_t;

typedef struct p_vk_kit_spirv_gs_artifact {
    uint32_t obj_air_len;
    uint32_t mesh_air_len;
    uint32_t payload_bytes;
    uint32_t max_obj_threads;
    uint32_t max_mesh_threads;
    uint32_t max_mesh_grid_tgs;
    uint32_t in_verts;
    uint32_t max_out_verts;
    uint32_t out_topology;      /* 0=triangle, 1=line, 2=point */
    uint8_t  air_ver_minor;
    uint8_t  metal_ver_major;
    uint8_t  metal_ver_minor;
    uint8_t  pad0_;
} p_vk_kit_spirv_gs_artifact_t;

p_vk_kit_spirv_ctx_t *p_vk_kit_spirv_ctx_create(const p_vk_kit_spirv_deps_t *deps);
void                p_vk_kit_spirv_ctx_destroy(p_vk_kit_spirv_ctx_t *ctx);

/* Compile a single SPIR-V stage via Smelter neutral ops -> Apple AIR (.metallib). */
int p_vk_kit_spirv_compile_stage(p_vk_kit_spirv_ctx_t *ctx,
                               const p_vk_kit_spirv_stage_req_t *req,
                               uint8_t *out_air, uint32_t out_cap,
                               bs_smelter_artifact_t *out_art);

/* Compile and cross-stage link a SPIR-V VS+FS pair via Smelter SSA lowering. */
int p_vk_kit_spirv_compile_gfx_pair(p_vk_kit_spirv_ctx_t *ctx,
                                  const p_vk_kit_spirv_gfx_pair_req_t *req,
                                  uint8_t *out_vs_air, uint32_t vs_cap,
                                  bs_smelter_artifact_t *out_vs_art,
                                  uint8_t *out_fs_air, uint32_t fs_cap,
                                  bs_smelter_artifact_t *out_fs_art);

/* Compile Vulkan tessellation (VS + [TCS] + TES) into Metal 4 Object + Mesh AIR. */
int p_vk_kit_spirv_compile_tess_air(p_vk_kit_spirv_ctx_t *ctx,
                                  const p_vk_kit_spirv_tess_req_t *req,
                                  uint8_t *out_obj_air, uint32_t obj_cap,
                                  uint8_t *out_mesh_air, uint32_t mesh_cap,
                                  p_vk_kit_spirv_tess_artifact_t *out_art);

/* Compile Vulkan geometry pipeline (VS + GS) into Metal 4 Object + Mesh AIR. */
int p_vk_kit_spirv_compile_gs_air(p_vk_kit_spirv_ctx_t *ctx,
                                const p_vk_kit_spirv_gs_req_t *req,
                                uint8_t *out_obj_air, uint32_t obj_cap,
                                uint8_t *out_mesh_air, uint32_t mesh_cap,
                                p_vk_kit_spirv_gs_artifact_t *out_art);

#define P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES 32u

typedef struct p_vk_kit_spirv_rt_mono_stage {
    const uint32_t                *words;
    uint32_t                       word_count;
    uint32_t                       stage;           /* BS_SMELTER_STAGE_RGEN..BS_SMELTER_STAGE_RINT */
    uint32_t                       robust_flags;    /* BS_SMELTER_ROBUST_* */
    uint32_t                       spec_count;
    p_vk_kit_spirv_spec_const_t    specs[P_VK_BIND_MAX_SPECS];
    const char                    *spv_entry_name;  /* Optional SPIR-V OpEntryPoint name */
} p_vk_kit_spirv_rt_mono_stage_t;

typedef struct p_vk_kit_spirv_rt_mono_req {
    uint32_t                              stage_count; /* 1..P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES */
    const p_vk_kit_spirv_rt_mono_stage_t *stages;      /* Indexed by pipeline / SBT stage index */
    uint32_t                              argbuf_set_mask;
    uint32_t                              bind_map_count;
    const p_vk_kit_spirv_bind_entry_t    *bind_map;
    uint32_t                              rt_ctx_need_mask; /* P_VK_RT_CTX_NEED_* | P_VK_RT_CTX_NEED_KNOWN */
    uint32_t                              rt_pipe_hints;    /* P_VK_RT_PIPE_HINT_* */
    const char                           *entry_name;       /* Optional Metal entry name (NULL/"" -> "rt_mono_vk") */
} p_vk_kit_spirv_rt_mono_req_t;

/* Compile a recursion-depth<=1 Vulkan RT pipeline into a single zero-VFT Metal 4 compute kernel. */
int p_vk_kit_spirv_compile_rt_mono(p_vk_kit_spirv_ctx_t *ctx,
                                   const p_vk_kit_spirv_rt_mono_req_t *req,
                                   uint8_t *out_air, uint32_t out_cap,
                                   bs_smelter_artifact_t *out_art);

/* Binary replay bundle (.dairreq) codec & replayer (pure buffer API — zero file I/O). */
#define P_VK_KIT_SPIRV_BUNDLE_KIND_STAGE    1u
#define P_VK_KIT_SPIRV_BUNDLE_KIND_GFX_PAIR 2u
#define P_VK_KIT_SPIRV_BUNDLE_KIND_TESS     3u
#define P_VK_KIT_SPIRV_BUNDLE_KIND_GS       4u

typedef struct p_vk_kit_spirv_bundle_replay_res {
    uint32_t kind;
    uint32_t primary_stage;
    int32_t  compile_rc;
    uint32_t air0_len;
    uint32_t air1_len;
    uint32_t total_words;
    uint32_t first_words[4];
} p_vk_kit_spirv_bundle_replay_res_t;

int p_vk_kit_spirv_bundle_pack_stage(bs_mem_t *mem, const p_vk_kit_spirv_stage_req_t *req,
                                   uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len);
int p_vk_kit_spirv_bundle_pack_gfx_pair(bs_mem_t *mem, const p_vk_kit_spirv_gfx_pair_req_t *req,
                                      uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len);
int p_vk_kit_spirv_bundle_pack_tess(bs_mem_t *mem, const p_vk_kit_spirv_tess_req_t *req,
                                  uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len);
int p_vk_kit_spirv_bundle_pack_gs(bs_mem_t *mem, const p_vk_kit_spirv_gs_req_t *req,
                                uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len);
int p_vk_kit_spirv_bundle_replay(p_vk_kit_spirv_ctx_t *ctx,
                               const uint8_t *bundle, uint32_t bundle_len,
                               uint8_t *out_air0, uint32_t cap0,
                               uint8_t *out_air1, uint32_t cap1,
                               p_vk_kit_spirv_bundle_replay_res_t *out_res);

/* Read-only snapshot & reject diagnostics for a SPIR-V Kit context. */
void     p_vk_kit_spirv_get_stats(const p_vk_kit_spirv_ctx_t *ctx, bs_smelter_stats_t *out_stats);
void     p_vk_kit_spirv_dump_reject_stats(const p_vk_kit_spirv_ctx_t *ctx);
uint32_t p_vk_kit_spirv_format_reject_stats(const p_vk_kit_spirv_ctx_t *ctx,
                                          char *out_buf, uint32_t out_cap);

/* Bounds-checked SPIR-V OpEntryPoint stage detector (-> BS_SMELTER_STAGE_*). */
int      p_vk_kit_spirv_detect_stage(const uint32_t *words, uint32_t word_count,
                                   uint32_t *out_stage);

/* Pure-C23 SPIR-V static analyzers & reflection (zero SPIRV-Cross). */
typedef struct p_vk_kit_spirv_spec_ubo_layout {
    uint32_t eligible;
    uint32_t count;
    uint32_t spec_ids[P_VK_BIND_MAX_SPECS];
    uint64_t defaults[P_VK_BIND_MAX_SPECS];
} p_vk_kit_spirv_spec_ubo_layout_t;

typedef struct p_vk_kit_spirv_spv_meta {
    uint8_t has_discard;
    uint8_t is_ndc_vs;
    uint8_t is_depth_copy_fs;
    uint8_t uses_draw_id;
    uint8_t used_sets_mask;
    uint8_t uses_cull_dist;
    uint8_t has_xfb;
    uint8_t pad_;
} p_vk_kit_spirv_spv_meta_t;

typedef struct p_vk_kit_spirv_color_copy {
    uint8_t  fs_kind;
    uint8_t  fs_set;
    uint8_t  fs_bnd;
    uint8_t  vs_kind;
    uint8_t  vs_ubo_set;
    uint8_t  vs_ubo_bnd;
    uint8_t  vs_mat_cnt;
    uint8_t  pad_;
    uint16_t vs_mat_off[2];
} p_vk_kit_spirv_color_copy_t;

int      p_vk_kit_spirv_spv_uses_desc_set(const uint32_t *words, uint32_t word_count, uint32_t target_set);
uint8_t  p_vk_kit_spirv_spv_has_side_effects(const uint32_t *words, uint32_t word_count);
int             p_vk_kit_spirv_spv_is_empty_fs(const uint32_t *words, uint32_t word_count);
const uint32_t *p_vk_kit_spirv_empty_fs_spv(uint32_t *out_wc);
uint32_t p_vk_kit_spirv_spv_get_tess_output_vertices(const uint32_t *words, uint32_t word_count);
uint32_t p_vk_kit_spirv_spv_get_tess_out_topo(const uint32_t *tcs_words, uint32_t tcs_word_count,
                                              const uint32_t *tes_words, uint32_t tes_word_count);
void     p_vk_kit_spirv_spv_get_gs_meta(const uint32_t *words, uint32_t word_count,
                                      uint32_t *out_in_verts, uint32_t *out_topo);
uint32_t p_vk_kit_spirv_spv_get_tess_gs_obj_z(const uint32_t *gs_words, uint32_t gs_word_count);
int      p_vk_kit_spirv_spv_get_local_size(const uint32_t *words, uint32_t word_count,
                                         const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_count,
                                         uint32_t out_wg[3]);
int      p_vk_kit_spirv_spv_get_local_size_entry(const uint32_t *words, uint32_t word_count,
                                               uint32_t stage, const char *spv_entry_name,
                                               const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_count,
                                               uint32_t out_wg[3]);
void     p_vk_kit_spirv_spv_scan_meta(const uint32_t *words, uint32_t word_count,
                                    p_vk_kit_spirv_spv_meta_t *out);
void     p_vk_kit_spirv_spv_scan_color_copy(const uint32_t *words, uint32_t word_count,
                                          uint8_t has_discard, uint8_t has_side_effects,
                                          uint8_t is_ndc_passthrough,
                                          p_vk_kit_spirv_color_copy_t *out);
void     p_vk_kit_spirv_spv_analyze_spec_ubo(const uint32_t *words, uint32_t word_count,
                                           uint32_t stage,
                                           p_vk_kit_spirv_spec_ubo_layout_t *out);
int      p_vk_kit_spirv_spv_extract_hw_spec_consts(const uint32_t *words, uint32_t word_count,
                                                 const p_vk_kit_spirv_spec_const_t *specs,
                                                 uint32_t spec_count,
                                                 bs_spec_const_t *out_core_specs,
                                                 uint32_t max_out);
int      p_vk_kit_spirv_spv_stage_io_mismatch(const uint32_t *vs_words, uint32_t vs_wc,
                                            const uint32_t *fs_words, uint32_t fs_wc);

/* Compile-time pure fullscreen filter classifier & kernel constant extractor. */
#define P_VK_KIT_SPIRV_FILTER_MAX_TAPS 16u

enum p_vk_kit_spirv_filter_kind {
    P_VK_KIT_SPIRV_FILTER_NONE              = 0u,
    P_VK_KIT_SPIRV_FILTER_DOWNSAMPLE_BOX    = 1u,
    P_VK_KIT_SPIRV_FILTER_SEPARABLE_BLUR    = 2u,
    P_VK_KIT_SPIRV_FILTER_REDUCE_SCALAR     = 3u,
    P_VK_KIT_SPIRV_FILTER_MBLUR_TILEMAX     = 4u,
    P_VK_KIT_SPIRV_FILTER_MBLUR_NEIGHBORMAX = 5u,
    P_VK_KIT_SPIRV_FILTER_MBLUR_GATHER      = 6u
};

typedef struct p_vk_kit_spirv_filter_meta {
    uint8_t  kind;
    uint8_t  tap_count;
    uint8_t  has_accum_tex;
    uint8_t  has_mode_branch;
    uint8_t  tex0_set;
    uint8_t  tex0_bind;
    uint8_t  tex1_set;
    uint8_t  tex1_bind;
    uint8_t  tex2_set;
    uint8_t  tex2_bind;
    uint8_t  has_ubo_scale;
    uint8_t  scale_ubo_set;
    uint8_t  scale_ubo_bind;
    uint8_t  scale_ubo_comp;
    uint16_t reserved_;
    uint32_t scale_ubo_byte_off;
    float    weights[P_VK_KIT_SPIRV_FILTER_MAX_TAPS];
    float    offsets[P_VK_KIT_SPIRV_FILTER_MAX_TAPS];
} p_vk_kit_spirv_filter_meta_t;

int p_vk_kit_spirv_classify_filter(const uint32_t *words, uint32_t word_count,
                                 p_vk_kit_spirv_filter_meta_t *out_meta);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_SPIRV_H */
