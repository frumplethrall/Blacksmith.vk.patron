/*
 * Blacksmith/patrons/patron_vk/src/p_vk_device_query.c
 * Layer-2b deep module: Vulkan physical-device properties, limits, extensions,
 * surface capabilities, format features, and synchronous VK_KIND_ASK dispatcher.
 */
#include "p_vk_device_query.h"
#include "p_vk_ext_registry.h"

#include "bs_abi_display_metrics.h"
#include "bs_forge_runtime_contract.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_temper_contract.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_abi_maps.h"
#include "p_vk_disk_cache.h"
#include "p_vk_renderpass.h"
#include "p_vk_rt_pipes.h"
#include "p_vk_kit_sync.h"
#include "p_vk_images.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

struct vk_device_query {
    vk_device_query_deps_t d;
    bs_mem_t              *mem;
    uint32_t               native_fmt_bits[8];
    uint32_t               native_fmt_a8;
    uint32_t               native_fmt_ready;
};

/* ============================================================================
 * Internal Helpers
 * ============================================================================ */

static void dq_read_core_caps(const vk_device_query_t *dq, bs_core_caps_t *out) {
    (void)bs_mem_zero(dq ? dq->mem : NULL, out, sizeof(*out));
    if (!dq) return;
    if (dq->d.res_svc && dq->d.res_svc->vt && dq->d.res_svc->vt->get_caps) {
        dq->d.res_svc->vt->get_caps(dq->d.res_svc->res, out);
        return;
    }
    out->flags = dq->d.core_caps_flags;
}

typedef struct dq_cap_gate {
    uint32_t req_core_flags;  /* ALL bits required in cc->flags (0 = unconditional) */
    uint32_t req_hw_features; /* ALL bits required in cc->hw_features (0 = unconditional) */
    uint32_t min_viewports;   /* minimum max_viewports (0 = unconditional) */
    uint8_t  req_fake_nv;     /* 1 = advertise only when fake_nv spoof is enabled */
    uint64_t req_temper_mask; /* ALL BS_TEMPER_FEAT_BIT() required via forge.temper.v1 */
} dq_cap_gate_t;

static int dq_temper_has_mask(const bs_forge_temper_service_v1_t *ts, uint64_t mask) {
    if (mask == 0ull || !ts || !ts->vt || !ts->vt->has_feature) return 1;
    while (mask != 0ull) {
        uint32_t bit = (uint32_t)__builtin_ctzll(mask);
        if (!ts->vt->has_feature(ts->temper, (bs_temper_feature_t)bit)) return 0;
        mask &= (mask - 1ull);
    }
    return 1;
}

static int dq_gate_ok(const vk_device_query_t *dq, const bs_core_caps_t *cc, const dq_cap_gate_t *g) {
    if (!g) return 1;
    const uint8_t fake_nv = dq ? dq->d.fake_nv : 0u;
    const bs_forge_temper_service_v1_t *ts = dq ? dq->d.temper_svc : NULL;
    const bs_temper_profile_t *tp = ts ? ts->profile : NULL;
    if (g->req_fake_nv && !fake_nv) return 0;
    if (!dq_temper_has_mask(ts, g->req_temper_mask)) return 0;
    if (!cc) return (g->req_core_flags == 0u && g->req_hw_features == 0u && g->min_viewports == 0u) ? 1 : 0;
    if ((cc->flags & g->req_core_flags) != g->req_core_flags) return 0;
    if ((cc->hw_features & g->req_hw_features) != g->req_hw_features) return 0;
    uint32_t vps = (tp && tp->max_viewports) ? tp->max_viewports : cc->hw_scope.max_viewports;
    if (g->min_viewports > 0u && vps < g->min_viewports) return 0;
    return 1;
}

static uint32_t dq_min_u32(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

static uint32_t dq_mip_levels(uint32_t dim) {
    uint32_t m = 0u;
    while (dim > 0u) { dim >>= 1; m++; }
    return m ? m : 1u;
}

typedef struct dq_effective_limits {
    uint32_t dim2d;
    uint32_t dim3d;
    uint32_t layers;
    uint32_t mips2d;
    uint32_t mips3d;
    uint32_t color_atts;
    uint32_t viewports;
    uint32_t vtx_attrs;
    uint32_t vtx_binds;
    uint32_t per_stage_ubos;
    uint32_t tg_mem;
    uint32_t wg_inv;
    uint32_t wg_z;
    uint64_t max_buf_sz;
    uint64_t uma_ws;
} dq_effective_limits_t;

static void dq_compute_hw_limits(const vk_device_query_t *dq, const bs_core_caps_t *cc,
                                 dq_effective_limits_t *out) {
    const bs_core_hw_scope_t *hs = cc ? &cc->hw_scope : NULL;
    const bs_forge_temper_service_v1_t *ts = dq ? dq->d.temper_svc : NULL;
    const bs_temper_profile_t *tp = ts ? ts->profile : NULL;
    const uint64_t uma_total_bytes = (tp && tp->phys_mem_bytes)
                                         ? tp->phys_mem_bytes
                                         : (dq ? dq->d.uma_total_bytes : 0ull);
    const uint64_t kMaxBdaBuf = 4ull * 1024ull * 1024ull * 1024ull;
    uint32_t d2   = (tp && tp->max_tex_dim_2d)       ? tp->max_tex_dim_2d       : (hs ? hs->max_tex_dim_2d       : 0u);
    uint32_t d3   = (tp && tp->max_tex_dim_3d)       ? tp->max_tex_dim_3d       : (hs ? hs->max_tex_dim_3d       : 0u);
    uint32_t lay  = (tp && tp->max_tex_array_layers) ? tp->max_tex_array_layers : (hs ? hs->max_tex_array_layers : 0u);
    uint32_t catt = (tp && tp->max_color_atts)       ? tp->max_color_atts       : (hs ? hs->max_color_atts       : 0u);
    uint32_t vp   = (tp && tp->max_viewports)        ? tp->max_viewports        : (hs ? hs->max_viewports        : 0u);
    uint32_t va   = (tp && tp->max_vtx_attrs)        ? tp->max_vtx_attrs        : (hs ? hs->max_vtx_attrs        : 0u);
    uint32_t vb   = (tp && tp->max_vtx_buf_layouts)  ? tp->max_vtx_buf_layouts  : (hs ? hs->max_vtx_buf_layouts  : 0u);
    uint32_t ubo  = (tp && tp->max_arg_buf_binds)    ? tp->max_arg_buf_binds    : (hs ? hs->max_arg_buf_binds    : 0u);
    uint32_t tgm  = (tp && tp->max_tg_mem_bytes)     ? tp->max_tg_mem_bytes     : (hs ? hs->max_tg_mem_bytes     : 0u);
    uint32_t wgi  = (tp && tp->max_threads_per_tg[0]) ? tp->max_threads_per_tg[0] : (hs ? hs->max_threads_per_tg[0] : 0u);
    uint32_t wgz  = (tp && tp->max_threads_per_tg[2]) ? tp->max_threads_per_tg[2] : (hs ? hs->max_threads_per_tg[2] : 0u);
    uint64_t rws  = (tp && tp->recommended_working_set) ? tp->recommended_working_set : (hs ? hs->recommended_working_set : 0ull);
    out->dim2d          = d2   ? d2   : 16384u;
    out->dim3d          = d3   ? d3   : 2048u;
    out->layers         = lay  ? lay  : 2048u;
    out->mips2d         = dq_mip_levels(out->dim2d);
    out->mips3d         = dq_mip_levels(out->dim3d);
    out->color_atts     = catt ? dq_min_u32(catt, BS_CORE_MAX_COLOR_ATTS) : BS_CORE_MAX_COLOR_ATTS;
    out->viewports      = vp   ? dq_min_u32(vp, BS_CORE_MAX_VIEWPORTS)    : BS_CORE_MAX_VIEWPORTS;
    out->vtx_attrs      = va   ? dq_min_u32(va, 16u)  : 16u;
    out->vtx_binds      = vb   ? dq_min_u32(vb, 16u)  : 16u;
    out->per_stage_ubos = ubo  ? dq_min_u32(ubo, 31u) : 31u;
    out->tg_mem         = tgm  ? tgm  : 32768u;
    out->wg_inv         = wgi  ? wgi  : 1024u;
    out->wg_z           = wgz  ? dq_min_u32(wgz, out->wg_inv) : 64u;
    out->uma_ws         = rws  ? rws
                               : (uma_total_bytes ? ((uma_total_bytes * 3ull) / 4ull)
                                                  : (12ull * 1024ull * 1024ull * 1024ull));
    uint64_t mb = kMaxBdaBuf;
    if (ts && ts->vt && ts->vt->clamp_buffer_bytes) {
        uint64_t c = ts->vt->clamp_buffer_bytes(ts->temper, kMaxBdaBuf);
        if (c > 0ull && c < mb) mb = c;
    } else if (hs && hs->max_buffer_bytes && hs->max_buffer_bytes < mb) {
        mb = hs->max_buffer_bytes;
    }
    if (out->uma_ws > 0ull && mb > out->uma_ws) mb = out->uma_ws;
    out->max_buf_sz = mb;
}

static void dq_fill_ext_props(const vk_device_query_t *dq, const bs_core_caps_t *cc,
                              const dq_effective_limits_t *lim, vk_wire_ext_props_t *ep) {
    (void)bs_mem_zero(dq ? dq->mem : NULL, ep, sizeof(*ep));
    ep->conform_major = 0u; ep->conform_minor = 0u;
    uint32_t sg_stages = VK_WIRE_STAGE_VERTEX_BIT | VK_WIRE_STAGE_FRAGMENT_BIT |
                         VK_WIRE_STAGE_COMPUTE_BIT;
    if (cc && (cc->flags & BS_CORE_CAP_MESH) != 0u) {
        sg_stages |= VK_WIRE_STAGE_TASK_BIT_EXT | VK_WIRE_STAGE_MESH_BIT_EXT;
    }
    if (cc && (cc->flags & BS_CORE_CAP_RT) != 0u) {
        sg_stages |= VK_WIRE_STAGE_RAYGEN_BIT_KHR | VK_WIRE_STAGE_ANY_HIT_BIT_KHR |
                     VK_WIRE_STAGE_CLOSEST_HIT_BIT_KHR | VK_WIRE_STAGE_MISS_BIT_KHR |
                     VK_WIRE_STAGE_INTERSECTION_BIT_KHR | VK_WIRE_STAGE_CALLABLE_BIT_KHR;
    }
    ep->subgroup_supported_stages = sg_stages;
    ep->subgroup_supported_ops =
        VK_WIRE_SUBGROUP_FEATURE_BASIC_BIT |
        VK_WIRE_SUBGROUP_FEATURE_VOTE_BIT |
        VK_WIRE_SUBGROUP_FEATURE_ARITHMETIC_BIT |
        VK_WIRE_SUBGROUP_FEATURE_BALLOT_BIT |
        VK_WIRE_SUBGROUP_FEATURE_SHUFFLE_BIT |
        VK_WIRE_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
        VK_WIRE_SUBGROUP_FEATURE_CLUSTERED_BIT |
        VK_WIRE_SUBGROUP_FEATURE_QUAD_BIT |
        VK_WIRE_SUBGROUP_FEATURE_ROTATE_BIT |
        VK_WIRE_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
    ep->subgroup_quad_all_stages       = 0u; /* Quad ops in FS|CS on Apple Metal */
    ep->subgroup_req_stages            = sg_stages;
    ep->max_per_set_descriptors        = 1024u;
    ep->max_memory_alloc_size          = lim->max_buf_sz;
    ep->denorm_independence            = VK_WIRE_FLOAT_INDEP_NONE;
    ep->rounding_independence          = VK_WIRE_FLOAT_INDEP_ALL;
    ep->float_ctrl_flags               = VK_WIRE_FLOAT_CTRL_PRESERVE_F16 |
                                         VK_WIRE_FLOAT_CTRL_PRESERVE_F32 |
                                         VK_WIRE_FLOAT_CTRL_RTE_F16 |
                                         VK_WIRE_FLOAT_CTRL_RTE_F32;
    ep->max_uab_in_all_pools           = 1000000u;
    ep->max_per_stage_uab_samplers     = 1000000u;
    ep->max_per_stage_uab_ubos         = lim->per_stage_ubos;
    ep->max_per_stage_uab_ssbos        = 1000000u;
    ep->max_per_stage_uab_sampled_imgs = 1000000u;
    ep->max_per_stage_uab_storage_imgs = 1000000u;
    ep->max_per_stage_uab_resources    = 1000000u;
    ep->max_ds_uab_samplers            = 1000000u;
    ep->max_ds_uab_ubos                = 96u;
    ep->max_ds_uab_ssbos               = 1000000u;
    ep->max_ds_uab_sampled_imgs        = 1000000u;
    ep->max_ds_uab_storage_imgs        = 1000000u;
    ep->depth_resolve_modes            = VK_WIRE_RESOLVE_SAMPLE_ZERO_BIT;
    ep->stencil_resolve_modes          = VK_WIRE_RESOLVE_SAMPLE_ZERO_BIT;
    ep->max_timeline_sem_diff          = UINT64_MAX;
    ep->max_iub_size                   = 256u;
    ep->max_per_stage_iubs             = 4u;
    ep->max_ds_iubs                    = 4u;
    ep->max_buffer_size                = lim->max_buf_sz;
    ep->line_sub_pixel_prec_bits       = 4u;
    ep->max_vtx_attrib_divisor         = 0xFFFFFFFFu;
    ep->supports_nonzero_first_inst    = 1u;
    ep->max_push_descriptors           = 32u;
    /* Apple Metal 4 has no fixed-function PSO sampleMask, so static pSampleMask
     * executes via FS [[sample_mask]] after early sample counting (EARLY_SM = false). */
    ep->v14_bool_flags                 = VK_WIRE_V14_BOOL_LOCAL_READ_DS |
                                         VK_WIRE_V14_BOOL_LOCAL_READ_MS |
                                         VK_WIRE_V14_BOOL_EARLY_COV |
                                         VK_WIRE_V14_BOOL_DS_SWIZ_ONE |
                                         VK_WIRE_V14_BOOL_POLY_PT_SZ |
                                         VK_WIRE_V14_BOOL_IDENT_MEM_REQ;
    ep->max_combined_img_smp_desc_cnt  = 1u;
    ep->dot_prod_accel_mask            = 0xFFFu;
}

typedef struct dq_feat_entry {
    dq_cap_gate_t gate;
    uint64_t      feat_core;
    uint32_t      feat_v11;
    uint32_t      feat_v12;
    uint32_t      feat_v13;
    uint32_t      feat_v14;
    uint32_t      feat_ext;
} dq_feat_entry_t;

/* Single-source declarative Vulkan feature table evaluated dynamically against live bs_core_caps_t. */
static constexpr dq_feat_entry_t kDqFeatTable[] = {
    {
        /* Unconditional Vulkan 1.0-1.4 Metal 4 baseline */
        .gate      = { 0u, 0u, 0u, 0u, 0ull },
        .feat_core = VK_FEAT_CORE_LARGE_POINTS | VK_FEAT_CORE_SAMPLER_ANISO | VK_FEAT_CORE_FILL_NON_SOLID |
                     VK_FEAT_CORE_FULL_DRAW_UINT32 | VK_FEAT_CORE_FRAG_STORES_ATOMICS |
                     VK_FEAT_CORE_VERT_STORES_ATOMICS | VK_FEAT_CORE_INDEPENDENT_BLEND |
                     VK_FEAT_CORE_DUAL_SRC_BLEND | VK_FEAT_CORE_LOGIC_OP | VK_FEAT_CORE_DRAW_IND_FIRST_INST |
                     VK_FEAT_CORE_MULTI_DRAW_IND | VK_FEAT_CORE_DEPTH_CLAMP | VK_FEAT_CORE_DEPTH_BIAS_CLAMP |
                     VK_FEAT_CORE_IMAGE_CUBE_ARRAY | VK_FEAT_CORE_TEX_COMP_ETC2 |
                     VK_FEAT_CORE_TEX_COMP_ASTC_LDR | VK_FEAT_CORE_DYN_IDX_UBO |
                     VK_FEAT_CORE_DYN_IDX_SAMPLED_IMG | VK_FEAT_CORE_DYN_IDX_SSBO |
                     VK_FEAT_CORE_DYN_IDX_STORAGE_IMG | VK_FEAT_CORE_IMAGE_GATHER_EXT |
                     VK_FEAT_CORE_STORAGE_IMG_EXT_FMT | VK_FEAT_CORE_STORAGE_IMG_RD_NO_FMT |
                     VK_FEAT_CORE_STORAGE_IMG_WR_NO_FMT | VK_FEAT_CORE_SHADER_INT16 |
                     VK_FEAT_CORE_SHADER_INT64 | VK_FEAT_CORE_OCCLUSION_PRECISE |
                     VK_FEAT_CORE_PIPELINE_STATISTICS | VK_FEAT_CORE_INHERITED_QUERIES | VK_FEAT_CORE_ALPHA_TO_ONE |
                     VK_FEAT_CORE_VAR_MULTISAMPLE | VK_FEAT_CORE_SHADER_MIN_LOD |
                     VK_FEAT_CORE_SHADER_FLOAT64 | VK_FEAT_CORE_SHADER_CLIP_DIST |
                     VK_FEAT_CORE_DEPTH_BOUNDS | VK_FEAT_CORE_ROBUST_BUF | VK_FEAT_CORE_SAMPLE_RATE_SHADING,
        .feat_v11  = VK_FEAT_V11_STORAGE_16 | VK_FEAT_V11_VAR_POINTERS |
                     VK_FEAT_V11_YCBCR | VK_FEAT_V11_DRAW_PARAMS,
        .feat_v12  = VK_FEAT_V12_MIRROR_CLAMP | VK_FEAT_V12_DRAW_IND_COUNT | VK_FEAT_V12_STORAGE_8 |
                     VK_FEAT_V12_FLOAT16_INT8 | VK_FEAT_V12_DESC_INDEXING | VK_FEAT_V12_SCALAR_BLOCK_LAYOUT |
                     VK_FEAT_V12_IMAGELESS_FB | VK_FEAT_V12_UBO_STD_LAYOUT | VK_FEAT_V12_SUBGROUP_EXT_TYPES |
                     VK_FEAT_V12_SEP_DS_LAYOUTS | VK_FEAT_V12_HOST_QUERY_RESET |
                     VK_FEAT_V12_TIMELINE_SEMAPHORE | VK_FEAT_V12_BUFFER_DEVICE_ADDR |
                     VK_FEAT_V12_VULKAN_MEM_MODEL | VK_FEAT_V12_SUBGROUP_BCAST_DYN |
                     VK_FEAT_V12_SHADER_OUT_VP_LAYER | VK_FEAT_V12_SAMPLER_MINMAX |
                     VK_FEAT_V12_BDA_CAPTURE_REPLAY,
        .feat_v13  = VK_FEAT_V13_ROBUST_IMAGE_ACCESS | VK_FEAT_V13_INLINE_UNIFORM_BLOCK |
                     VK_FEAT_V13_PIPE_CACHE_CONTROL | VK_FEAT_V13_PRIVATE_DATA | VK_FEAT_V13_DEMOTE_HELPER |
                     VK_FEAT_V13_TERMINATE_INVOCATION | VK_FEAT_V13_SUBGROUP_SIZE_CTRL | VK_FEAT_V13_SYNC2 |
                     VK_FEAT_V13_ZERO_INIT_WG_MEM | VK_FEAT_V13_DYNAMIC_RENDERING |
                     VK_FEAT_V13_INT_DOT_PRODUCT | VK_FEAT_V13_MAINTENANCE4 | VK_FEAT_V13_EXT_DYN_STATE |
                     VK_FEAT_V13_TEXEL_BUF_ALIGN | VK_FEAT_V13_TEX_COMP_ASTC_HDR,
        .feat_v14  = VK_FEAT_V14_GLOBAL_PRIO_QUERY | VK_FEAT_V14_PIPE_ROBUSTNESS |
                     VK_FEAT_V14_SUBGROUP_ROTATE | VK_FEAT_V14_FLOAT_CONTROLS2 | VK_FEAT_V14_EXPECT_ASSUME |
                     VK_FEAT_V14_LINE_RASTER | VK_FEAT_V14_DYN_RENDER_LOCAL_READ |
                     VK_FEAT_V14_VTX_ATTR_DIVISOR | VK_FEAT_V14_MAINTENANCE5 | VK_FEAT_V14_MAINTENANCE6 |
                     VK_FEAT_V14_HOST_IMAGE_COPY | VK_FEAT_V14_PUSH_DESCRIPTOR | VK_FEAT_V14_INDEX_TYPE_UINT8 |
                     VK_FEAT_V14_DYN_RENDER_UNUSED_ATT | VK_FEAT_V14_DEPTH_CLIP_ENABLE |
                     VK_FEAT_V14_ROBUSTNESS2_BUF | VK_FEAT_V14_NULL_DESCRIPTOR |
                     VK_FEAT_V14_MUTABLE_DESC_TYPE,
        .feat_ext  = VK_FEAT_EXT_ROBUSTNESS2_IMG,
    },
    { { 0u, BS_CORE_HW_FEAT_BC_COMPRESSION, 0u, 0u, BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_BC_COMPRESSION) },
      VK_FEAT_CORE_TEX_COMP_BC, 0u, 0u, 0u, 0u, 0u },
    { { 0u, 0u, 16u, 0u, 0ull },                       VK_FEAT_CORE_MULTI_VIEWPORT, 0u, 0u, 0u, 0u, 0u },
    { { BS_CORE_CAP_MULTIVIEW, 0u, 0u, 0u, BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_MULTIVIEW) },
      0ull, VK_FEAT_V11_MULTIVIEW, 0u, 0u, 0u, 0u },
    { { BS_CORE_CAP_MESH, 0u, 0u, 0u, BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_MESH_SHADERS) },
      VK_FEAT_CORE_TESSELLATION | VK_FEAT_CORE_GEOMETRY_SHADER |
      VK_FEAT_CORE_TESS_GEOM_POINT_SIZE | VK_FEAT_CORE_SHADER_CULL_DIST | VK_FEAT_CORE_WIDE_LINES,
      0u, 0u, 0u,
      VK_FEAT_V14_MESH_SHADER | VK_FEAT_V14_TRANSFORM_FEEDBACK | VK_FEAT_V14_GEOMETRY_STREAMS, 0u },
    { { BS_CORE_CAP_MESH | BS_CORE_CAP_MULTIVIEW, 0u, 0u, 0u,
        BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_MESH_SHADERS) | BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_MULTIVIEW) },
      0ull, VK_FEAT_V11_MULTIVIEW_GS | VK_FEAT_V11_MULTIVIEW_TESS, 0u, 0u, 0u, 0u },
    { { BS_CORE_CAP_RT, 0u, 0u, 0u, BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_RAYTRACING_API) },
      0ull, 0u, 0u, 0u,
      VK_FEAT_V14_RAY_TRACING | VK_FEAT_V14_RAY_TRACING_PIPE |
      VK_FEAT_V14_RAY_TRACING_MAINT1 | VK_FEAT_V14_RAY_TRACING_POS_FETCH, 0u },
    { { BS_CORE_CAP_METAL4, 0u, 0u, 0u, 0ull },        0ull, 0u, 0u, 0u, VK_FEAT_V14_SAMPLE_LOCS, 0u },
    { { BS_CORE_CAP_METALFX_TEMPORAL, 0u, 0u, 0u, 0ull },    0ull, 0u, 0u, 0u, VK_FEAT_V14_METALFX, 0u },
    { { BS_CORE_CAP_METALFX_FRAME_INTERP, 0u, 0u, 0u, 0ull }, 0ull, 0u, 0u, 0u, VK_FEAT_V14_FRAME_INTERP, 0u },
    { { BS_CORE_CAP_TEX_VIEW_MIN_LOD, 0u, 0u, 0u, 0ull },    0ull, 0u, 0u, 0u, VK_FEAT_V14_IMAGE_VIEW_MIN_LOD, 0u },
    { { 0u, BS_CORE_HW_FEAT_ATOMIC_FLOAT, 0u, 0u, BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_ATOMIC_FLOAT) },
      0ull, 0u, 0u, 0u,
      VK_FEAT_V14_ATOMIC_FLOAT_F32 | VK_FEAT_V14_ATOMIC_FLOAT2_F32 | VK_FEAT_V14_ATOMIC_FLOAT2_F16, 0u },
};

static void dq_fill_props_features(const vk_device_query_t *dq, const bs_core_caps_t *cc,
                                   vk_ans_props_pkt_t *ans) {
    uint64_t fc = 0ull;
    uint32_t f11 = 0u, f12 = 0u, f13 = 0u, f14 = 0u, fext = 0u;
    const size_t n = sizeof(kDqFeatTable) / sizeof(kDqFeatTable[0]);
    for (size_t i = 0u; i < n; i++) {
        if (!dq_gate_ok(dq, cc, &kDqFeatTable[i].gate)) continue;
        fc   |= kDqFeatTable[i].feat_core;
        f11  |= kDqFeatTable[i].feat_v11;
        f12  |= kDqFeatTable[i].feat_v12;
        f13  |= kDqFeatTable[i].feat_v13;
        f14  |= kDqFeatTable[i].feat_v14;
        fext |= kDqFeatTable[i].feat_ext;
    }
    ans->feat_core = fc;
    ans->feat_v11  = f11;
    ans->feat_v12  = f12;
    ans->feat_v13  = f13;
    ans->feat_v14  = f14;
    ans->feat_ext  = fext;
}

static void dq_fill_win_gpu_identity(const bs_temper_profile_t *tp, vk_ans_props_pkt_t *ans) {
    if (tp && tp->win_gpu.vendor_id != 0u) {
        const bs_temper_win_gpu_t *g = &tp->win_gpu;
        ans->vendor_id      = g->vendor_id;
        ans->device_id      = g->device_id;
        ans->device_type    = g->device_type ? g->device_type : BS_TEMPER_GPU_TYPE_DISCRETE;
        ans->driver_id      = g->vk_driver_id ? g->vk_driver_id : 4u;
        ans->driver_version = g->vk_driver_version ? g->vk_driver_version : (615u << 22);
        snprintf(ans->device_name, sizeof(ans->device_name), "%s",
                 g->gpu_name[0] ? g->gpu_name : "NVIDIA GeForce RTX 5060");
        snprintf(ans->driver_name, sizeof(ans->driver_name), "%s",
                 g->driver_name[0] ? g->driver_name : "NVIDIA");
        snprintf(ans->driver_info, sizeof(ans->driver_info), "%s",
                 g->driver_info[0] ? g->driver_info : "615.00 (Blacksmith Metal 4)");
        return;
    }
    ans->vendor_id      = 0x10DEu;
    ans->device_id      = 0x2D05u;
    ans->device_type    = BS_TEMPER_GPU_TYPE_DISCRETE;
    ans->driver_id      = 4u;
    ans->driver_version = (615u << 22);
    snprintf(ans->device_name, sizeof(ans->device_name), "NVIDIA GeForce RTX 5060");
    snprintf(ans->driver_name, sizeof(ans->driver_name), "NVIDIA");
    snprintf(ans->driver_info, sizeof(ans->driver_info), "615.00 (Blacksmith Metal 4)");
}

static void dq_fill_props_pkt(vk_device_query_t *dq, const vk_ask_pkt_t *ask, vk_ans_props_pkt_t *ans) {
    (void)bs_mem_zero(dq->mem, ans, sizeof(*ans));
    bs_core_caps_t cc;
    dq_read_core_caps(dq, &cc);
    dq_effective_limits_t lim;
    dq_compute_hw_limits(dq, &cc, &lim);
    const bs_temper_profile_t *tp   = dq->d.temper_svc ? dq->d.temper_svc->profile : NULL;
    ans->qid                        = ask->qid;
    ans->api_version                = (1u << 22) | (4u << 12);      /* Vulkan 1.4.0 */
    dq_fill_win_gpu_identity(tp, ans);
    ans->max_image_dim_2d           = lim.dim2d;
    ans->max_image_dim_3d           = lim.dim3d;
    ans->max_array_layers           = lim.layers;
    ans->max_mip_levels             = lim.mips2d;
    ans->sample_counts              = 1u | 2u | 4u;
    ans->max_push_constants         = 256u;
    ans->subgroup_size              = 32u;
    ans->max_color_attachments      = lim.color_atts;
    ans->max_viewports              = lim.viewports;
    ans->max_vtx_attrs              = lim.vtx_attrs;
    ans->max_vtx_binds              = lim.vtx_binds;
    ans->max_bound_desc_sets        = 8u;
    ans->max_compute_shared_mem     = lim.tg_mem;
    ans->max_compute_wg_invocations = lim.wg_inv;
    ans->max_uniform_buf_range      = (lim.max_buf_sz < 65536ull) ? (uint32_t)lim.max_buf_sz : 65536u;
    ans->max_storage_buf_range      = (lim.max_buf_sz < 1073741824ull) ? (uint32_t)lim.max_buf_sz : 1073741824u;
    ans->max_sampler_anisotropy     = 16u;
    ans->min_ubo_align              = 256u;
    ans->min_ssbo_align             = 16u;
    ans->max_memory_allocations     = VK_MAX_HOST_MEM - 1u;
    ans->max_sampler_allocations    = VK_MAX_HOST_SMP - 4u;
    {
        p_vk_disk_cache_stats_t pcst;
        p_vk_disk_cache_get_stats(dq->d.pcache, &pcst);
        ans->cache_disk_loaded = (pcst.disk_loaded_count > 0u) ? 1u : 0u;
        ans->cache_entry_count = pcst.entry_count;
    }

    dq_fill_props_features(dq, &cc, ans);

    uint64_t vram_bytes    = (tp && tp->win_gpu.effective_vram_bytes)
                                 ? tp->win_gpu.effective_vram_bytes : lim.uma_ws;
    ans->uma_heap_bytes    = vram_bytes;
    ans->uma_budget_bytes  = vram_bytes;
    ans->mem_type_count    = 3u;
    ans->mem_type_flags[0] = 1u;                /* DEVICE_LOCAL */
    ans->mem_type_flags[1] = 1u | 2u | 4u;      /* DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT */
    ans->mem_type_flags[2] = 1u | 2u | 4u | 8u; /* + HOST_CACHED */
    if (__builtin_expect(!__atomic_load_n(&dq->native_fmt_ready, __ATOMIC_ACQUIRE), 0)) {
        (void)bs_mem_zero(dq->mem, dq->native_fmt_bits, sizeof(dq->native_fmt_bits));
        int has_bc = ((cc.hw_features & BS_CORE_HW_FEAT_BC_COMPRESSION) != 0u &&
                      dq_temper_has_mask(dq->d.temper_svc, BS_TEMPER_FEAT_BIT(BS_TEMPER_FEAT_BC_COMPRESSION))) ? 1 : 0;
        for (uint32_t f = 0u; f < 256u; f++) {
            if (f >= 131u && f <= 146u && !has_bc) continue;
            if (vk_fmt_is_native_metal_host(f)) {
                dq->native_fmt_bits[f >> 5] |= (1u << (f & 31u));
            }
        }
        dq->native_fmt_a8 = vk_fmt_is_native_metal_host(1000470001u) ? 1u : 0u;
        __atomic_store_n(&dq->native_fmt_ready, 1u, __ATOMIC_RELEASE);
    }
    (void)bs_mem_copy(dq->mem, ans->native_fmt_bits, sizeof(ans->native_fmt_bits),
                      dq->native_fmt_bits, sizeof(dq->native_fmt_bits));
    ans->native_fmt_a8 = dq->native_fmt_a8;
    (void)bs_mem_copy(dq->mem, ans->pipeline_cache_uuid, sizeof(ans->pipeline_cache_uuid),
                      p_vk_disk_cache_uuid(), 16u);
}

/* ============================================================================
 * Per-Query Handlers
 * ============================================================================ */

static int dq_ask_surface_caps(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_surface_caps_pkt_t sans;
    (void)bs_mem_zero(dq->mem, &sans, sizeof(sans));
    sans.qid = ask->qid;
    uint32_t disp_w = 1920u, disp_h = 1080u, refresh_hz = 60u;
    uint32_t win_w = 0u, win_h = 0u;
    uint32_t vsync_off = 0u, explicit_sz = 0u;
    const bs_display_metrics_t *ds = dq->d.get_display_metrics ? dq->d.get_display_metrics(dq->d.cb_ctx) : NULL;
    if (ds) {
        uint32_t dw = __atomic_load_n(&ds->display_w, __ATOMIC_ACQUIRE);
        uint32_t dh = __atomic_load_n(&ds->display_h, __ATOMIC_ACQUIRE);
        uint32_t hz = __atomic_load_n(&ds->refresh_hz, __ATOMIC_ACQUIRE);
        uint32_t ww = __atomic_load_n(&ds->window_w, __ATOMIC_ACQUIRE);
        uint32_t wh = __atomic_load_n(&ds->window_h, __ATOMIC_ACQUIRE);
        vsync_off   = __atomic_load_n(&ds->vsync_disabled, __ATOMIC_ACQUIRE);
        explicit_sz = __atomic_load_n(&ds->explicit_size, __ATOMIC_ACQUIRE);
        if (dw > 0u && dh > 0u) { disp_w = dw; disp_h = dh; }
        if (hz > 0u)            { refresh_hz = hz; }
        if (ww > 0u && wh > 0u) { win_w = ww; win_h = wh; }
    }
    if (explicit_sz && win_w > 0u && win_h > 0u) {
        sans.current_w = win_w;
        sans.current_h = win_h;
    } else {
        sans.current_w = disp_w;
        sans.current_h = disp_h;
    }
    sans.min_w           = 1u;
    sans.min_h           = 1u;
    sans.max_w           = sans.current_w;
    sans.max_h           = sans.current_h;
    sans.display_w       = disp_w;
    sans.display_h       = disp_h;
    sans.refresh_hz      = refresh_hz;
    sans.min_image_count = 2u;
    sans.max_image_count = 3u;
    sans.supported_usage = 0x1Fu | 0x80u;
    sans.format_count    = 4u;
    sans.formats[0]      = 44u; /* VK_FORMAT_B8G8R8A8_UNORM */
    sans.formats[1]      = 50u; /* VK_FORMAT_B8G8R8A8_SRGB */
    sans.formats[2]      = 97u; /* VK_FORMAT_R16G16B16A16_SFLOAT (scRGB Extended Linear EDR) */
    sans.formats[3]      = 64u; /* VK_FORMAT_A2B10G10R10_UNORM_PACK32 (HDR10 PQ ST.2084) */
    sans.color_spaces[0] = 0u;
    sans.color_spaces[1] = 0u;
    sans.color_spaces[2] = 1000104002u;
    sans.color_spaces[3] = 1000104008u;
    sans.present_mode_count = 3u;
    if (vsync_off) {
        sans.present_modes[0] = 0u;
        sans.present_modes[1] = 1u;
        sans.present_modes[2] = 2u;
    } else {
        sans.present_modes[0] = 2u;
        sans.present_modes[1] = 1u;
        sans.present_modes[2] = 0u;
    }
    return dq->d.emit_return(dq->d.cb_ctx, &sans, (uint32_t)sizeof(sans));
}

static int dq_ext_entry_ok(const p_vk_ext_desc_t *e, const bs_core_caps_t *cc,
                           const vk_ans_props_pkt_t *props, uint8_t fake_nv) {
    if (!e || !props) return 0;
    if (e->req_fake_nv && !fake_nv) return 0;
    if (e->req_core_flags != 0u && (!cc || (cc->flags & e->req_core_flags) != e->req_core_flags)) return 0;
    if (e->req_hw_features != 0u && (!cc || (cc->hw_features & e->req_hw_features) != e->req_hw_features)) return 0;
    if ((props->feat_core & e->req_feat_core) != e->req_feat_core) return 0;
    if ((props->feat_v11  & e->req_feat_v11)  != e->req_feat_v11)  return 0;
    if ((props->feat_v12  & e->req_feat_v12)  != e->req_feat_v12)  return 0;
    if ((props->feat_v13  & e->req_feat_v13)  != e->req_feat_v13)  return 0;
    if ((props->feat_v14  & e->req_feat_v14)  != e->req_feat_v14)  return 0;
    return 1;
}

static void dq_fill_caps_exts(const vk_device_query_t *dq, const bs_core_caps_t *cc,
                              const vk_ans_props_pkt_t *props, vk_wire_caps_blob_t *blob) {
    enum { DQ_EXT_REG_CAP = VK_WIRE_MAX_INST_EXTS + VK_WIRE_MAX_DEV_EXTS };
    const uint8_t fnv = dq ? dq->d.fake_nv : 0u;
    uint32_t n = k_p_vk_ext_registry_count;
    if (n > (uint32_t)DQ_EXT_REG_CAP) n = (uint32_t)DQ_EXT_REG_CAP;

    uint8_t active[DQ_EXT_REG_CAP];
    for (uint32_t i = 0u; i < n; i++) {
        active[i] = (uint8_t)dq_ext_entry_ok(&k_p_vk_ext_registry[i], cc, props, fnv);
    }

    int changed = 1;
    while (changed) {
        changed = 0;
        for (uint32_t i = 0u; i < n; i++) {
            if (!active[i]) continue;
            const p_vk_ext_desc_t *e = &k_p_vk_ext_registry[i];
            for (uint32_t d = 0u; d < e->dep_count; d++) {
                uint16_t dep = k_p_vk_ext_deps[e->dep_offset + d];
                if (dep >= n || !active[dep]) {
                    active[i] = 0u;
                    changed = 1;
                    break;
                }
            }
        }
    }

    uint32_t iext_n = 0u, ext_n = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (!active[i]) continue;
        const p_vk_ext_desc_t *e = &k_p_vk_ext_registry[i];
        if (!e->is_device) {
            if (iext_n < VK_WIRE_MAX_INST_EXTS) {
                snprintf(blob->inst_exts[iext_n].name, sizeof(blob->inst_exts[iext_n].name), "%s", e->name);
                blob->inst_exts[iext_n++].spec_version = e->spec_version;
            }
        } else if (ext_n < VK_WIRE_MAX_DEV_EXTS) {
            snprintf(blob->dev_exts[ext_n].name, sizeof(blob->dev_exts[ext_n].name), "%s", e->name);
            blob->dev_exts[ext_n++].spec_version = e->spec_version;
        }
    }
    blob->inst_ext_count = iext_n;
    blob->dev_ext_count  = ext_n;
}

static void dq_fill_caps_limits(const bs_core_caps_t *cc, const dq_effective_limits_t *lim, vk_wire_limits_t *lm) {
    const uint32_t core_caps_flags = cc ? cc->flags : 0u;
    lm->max_texel_buffer_elements    = 134217728u;
    lm->max_per_stage_samplers       = 256u;
    lm->max_per_stage_ubos           = lim->per_stage_ubos;
    lm->max_per_stage_ssbos          = 512u;
    lm->max_per_stage_sampled_imgs   = 512u;
    lm->max_per_stage_storage_imgs   = 256u;
    lm->max_per_stage_input_atts     = 4u;
    lm->max_per_stage_resources      = 1024u;
    lm->max_desc_set_samplers        = 512u;
    lm->max_desc_set_ubos            = 96u;
    lm->max_desc_set_ubos_dyn        = 16u;
    lm->max_desc_set_ssbos           = 512u;
    lm->max_desc_set_ssbos_dyn       = 16u;
    lm->max_desc_set_sampled_imgs    = 512u;
    lm->max_desc_set_storage_imgs    = 256u;
    lm->max_desc_set_input_atts      = 8u;
    lm->max_vtx_attr_offset          = 2047u;
    lm->max_vtx_bind_stride          = 2048u;
    lm->max_tess_gen_level           = 64u;
    lm->max_tess_patch_size          = 32u;
    lm->max_tess_ctrl_in_comp        = 128u;
    lm->max_tess_ctrl_out_comp       = 128u;
    lm->max_tess_ctrl_patch_out_comp = 120u;
    lm->max_tess_ctrl_total_out_comp = 4096u;
    lm->max_tess_eval_in_comp        = 128u;
    lm->max_tess_eval_out_comp       = 128u;
    lm->max_geom_invocations         = 32u;
    lm->max_geom_in_comp             = 64u;
    lm->max_geom_out_comp            = 64u;
    lm->max_geom_out_verts           = 256u;
    lm->max_geom_total_out_comp      = 1024u;
    lm->max_vtx_out_comp             = 64u;
    lm->max_frag_in_comp             = 64u;
    lm->max_compute_wg_count[0]      = 65535u;
    lm->max_compute_wg_count[1]      = 65535u;
    lm->max_compute_wg_count[2]      = 65535u;
    lm->max_compute_wg_size_z        = lim->wg_z;
    lm->storage_img_sample_counts    = 1u;
    lm->min_texel_buf_offset_align   = 16u;
    lm->min_mem_map_align            = 64u;
    lm->buf_img_granularity          = 1u;
    lm->opt_buf_copy_offset_align    = 16u;
    lm->opt_buf_copy_row_pitch_align = 16u;
    lm->non_coherent_atom_size       = 64u;
    lm->max_sampler_lod_bias         = (core_caps_flags & BS_CORE_CAP_METAL4) ? 16.0f : 0.0f;
    lm->max_draw_indexed_index_val   = 0xFFFFFFFFu;
    lm->max_draw_indirect_count      = 0xFFFFFFFFu;
    lm->max_frag_dual_src_atts       = 1u;
    lm->max_frag_combined_out_res    = 32u;
    lm->sub_pixel_prec_bits          = 8u;
    lm->sub_texel_prec_bits          = 8u;
    lm->mipmap_prec_bits             = 8u;
    lm->viewport_sub_pixel_bits      = 8u;
    lm->min_texel_offset             = -8;
    lm->max_texel_offset             = 7u;
    lm->min_texel_gather_offset      = -8;
    lm->max_texel_gather_offset      = 7u;
    lm->min_interp_offset            = -0.5f;
    lm->max_interp_offset            = 0.5f;
    lm->sub_pixel_interp_offset_bits = 4u;
    lm->max_sample_mask_words        = 1u;
    lm->max_clip_distances           = 8u;
    lm->max_cull_distances           = (core_caps_flags & BS_CORE_CAP_MESH) ? 8u : 0u;
    lm->max_combined_clip_cull_dist  = 8u;
    lm->discrete_queue_priorities    = 2u;
    lm->point_size_range[0]          = 1.0f;
    lm->point_size_range[1]          = 511.0f;
    lm->line_width_range[0]          = 1.0f;
    lm->line_width_range[1]          = (core_caps_flags & BS_CORE_CAP_MESH) ? 64.0f : 1.0f;
    lm->point_size_granularity       = 0.125f;
    lm->line_width_granularity       = (core_caps_flags & BS_CORE_CAP_MESH) ? 0.125f : 0.0f;
    lm->standard_sample_locations    = 1u;
    lm->timestamp_period             = 1.0f;
    lm->timestamp_compute_and_gfx    = 1u;
}

static int dq_ask_caps_blob(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t cans;
    (void)bs_mem_zero(dq->mem, &cans, sizeof(cans));
    cans.qid = ask->qid;
    vk_wire_caps_blob_t *blob = (ask->bulk_ref.length >= sizeof(vk_wire_caps_blob_t))
        ? (vk_wire_caps_blob_t *)(uintptr_t)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    if (!blob) {
        cans.status = 2u;
        return dq->d.emit_return(dq->d.cb_ctx, &cans, (uint32_t)sizeof(cans));
    }
    bs_core_caps_t cc;
    dq_read_core_caps(dq, &cc);
    dq_effective_limits_t lim;
    dq_compute_hw_limits(dq, &cc, &lim);
    (void)bs_mem_zero(dq->mem, blob, sizeof(*blob));
    blob->version            = 1u;
    blob->default_in_flight  = 3u;
    blob->render_area_gran_w = 1u;
    blob->render_area_gran_h = 1u;

    blob->queue_family_count                     = 1u;
    blob->queue_families[0].queue_flags          = 1u | 2u | 4u;
    blob->queue_families[0].queue_count          = 1u;
    blob->queue_families[0].timestamp_valid_bits = 64u;
    blob->queue_families[0].gran_w               = 1u;
    blob->queue_families[0].gran_h               = 1u;
    blob->queue_families[0].gran_d               = 1u;

    vk_ans_props_pkt_t feat_props;
    (void)bs_mem_zero(dq->mem, &feat_props, sizeof(feat_props));
    dq_fill_props_features(dq, &cc, &feat_props);
    dq_fill_caps_exts(dq, &cc, &feat_props, blob);
    dq_fill_caps_limits(&cc, &lim, &blob->limits);
    dq_fill_ext_props(dq, &cc, &lim, &blob->ext_props);

    for (uint32_t f = 0u; f < 256u; f++) {
        vk_fmt_features_host(dq->d.frame, cc.flags, cc.hw_features, f, &blob->fmt_feats[f].linear,
                             &blob->fmt_feats[f].optimal, &blob->fmt_feats[f].buffer);
    }
    vk_fmt_features_host(dq->d.frame, cc.flags, cc.hw_features, 1000470001u, &blob->fmt_a8_feats.linear,
                         &blob->fmt_a8_feats.optimal, &blob->fmt_a8_feats.buffer);

    cans.status    = 0u;
    cans.byte_size = (uint32_t)sizeof(vk_wire_caps_blob_t);
    return dq->d.emit_return(dq->d.cb_ctx, &cans, (uint32_t)sizeof(cans));
}

static int dq_ask_img_fmt_props(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_img_fmt_props_pkt_t ians;
    (void)bs_mem_zero(dq->mem, &ians, sizeof(ians));
    ians.qid       = ask->qid;
    ians.vk_result = -11; /* VK_ERROR_FORMAT_NOT_SUPPORTED */
    const vk_ask_img_fmt_props_in_t *in = (ask->bulk_ref.length >= sizeof(vk_ask_img_fmt_props_in_t))
        ? (const vk_ask_img_fmt_props_in_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    if (in) {
        bs_core_caps_t cc;
        dq_read_core_caps(dq, &cc);
        dq_effective_limits_t lim;
        dq_compute_hw_limits(dq, &cc, &lim);
        vk_ycbcr_fmt_info_t yi;
        int is_ycbcr = vk_mtl_ycbcr_fmt_info(in->format, &yi);
        uint64_t lin = 0ull, opt = 0ull, buf = 0ull;
        vk_fmt_features_host(dq->d.frame, cc.flags, cc.hw_features, in->format, &lin, &opt, &buf);
        uint64_t feats = (in->tiling == 1u) ? lin : opt;
        uint32_t mf = vk_map_vk_fmt_to_mtl(in->format);
        int ok = (feats != 0ull);
        if (ok && in->image_type == 2u && (vk_mtl_fmt_is_depth_stencil(mf) || (mf >= 170u && mf <= 236u))) ok = 0;
        if (ok && is_ycbcr) {
            if (in->image_type != 1u || (in->flags & VK_WIRE_IMG_CREATE_CUBE_COMPAT)) ok = 0;
            if ((in->flags & VK_WIRE_IMG_CREATE_DISJOINT) && yi.plane_count < 2u) ok = 0;
        }
        int ext_mp  = (is_ycbcr && yi.plane_count >= 2u && (in->flags & VK_WIRE_IMG_CREATE_EXTENDED_USAGE));
        int ext_mut = (!is_ycbcr && !vk_mtl_fmt_is_depth_stencil(mf) && !vk_mtl_fmt_is_bc(dq->d.frame, mf) &&
                       (in->flags & VK_WIRE_IMG_CREATE_EXTENDED_USAGE) &&
                       (in->flags & VK_WIRE_IMG_CREATE_MUTABLE_FMT));
        if (ok && ext_mut) {
            feats |= (in->tiling == 1u) ? 0xC001ull : 0xC083ull;
        }
        if (ok && (in->usage & 0x0001u) && !(feats & 0x4000ull)) ok = 0;
        if (ok && (in->usage & 0x0002u) && !(feats & 0x8000ull)) ok = 0;
        if (ok && (in->usage & 0x0004u) && !(feats & 0x0001ull)) ok = 0;
        if (ok && (in->usage & 0x0008u) && !ext_mp && !(feats & 0x0002ull)) ok = 0;
        if (ok && (in->usage & 0x0010u) && !ext_mp && !(feats & 0x0080ull)) ok = 0;
        if (ok && (in->usage & 0x0020u) && !(feats & 0x0200ull)) ok = 0;
        if (ok && (in->usage & 0x0080u) && !ext_mp && !(feats & (0x0080ull | 0x0200ull))) ok = 0;
        if (ok) {
            ians.vk_result = 0;
            if (in->image_type == 2u) {
                ians.max_w = lim.dim3d; ians.max_h = lim.dim3d; ians.max_d = lim.dim3d;
                ians.max_mips      = lim.mips3d;
                ians.max_layers    = 1u;
                ians.sample_counts = 1u;
            } else {
                ians.max_w = lim.dim2d;
                ians.max_h = (in->image_type == 0u) ? 1u : lim.dim2d;
                ians.max_d = 1u;
                ians.max_mips   = lim.mips2d;
                ians.max_layers = lim.layers;
                int msaa32_ok = (!vk_mtl_fmt_is_32bit_color(mf) || (cc.hw_features & BS_CORE_HW_FEAT_32BIT_MSAA) != 0u);
                int msaa_ok = (!is_ycbcr && in->tiling == 0u && in->image_type == 1u &&
                               !(in->flags & VK_WIRE_IMG_CREATE_CUBE_COMPAT) &&
                               !(in->usage & 0x0008u) &&
                               (feats & (0x0080ull | 0x0200ull)) != 0ull &&
                               msaa32_ok && vk_mtl_fmt_supports_msaa(dq->d.frame, mf));
                ians.sample_counts = msaa_ok ? (1u | 2u | 4u) : 1u;
            }
            ians.max_resource_size = lim.max_buf_sz;
        }
    }
    return dq->d.emit_return(dq->d.cb_ctx, &ians, (uint32_t)sizeof(ians));
}

static int dq_ask_pipe_cache_has(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t cans;
    (void)bs_mem_zero(dq->mem, &cans, sizeof(cans));
    cans.qid = ask->qid;
    int is_comp = (ask->arg1 == 0xFFFFFFFFu) ? 1 : 0;
    uint32_t m0 = ask->arg0;
    uint32_t m1 = is_comp ? 0u : ask->arg1;
    uint64_t spec_hash = ask->aux_u64;
    int cache_empty = 0;
    if (ask->bulk_ref.length >= sizeof(vk_ask_pipe_cache_has_payload_t)) {
        const vk_ask_pipe_cache_has_payload_t *pl =
            (const vk_ask_pipe_cache_has_payload_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref);
        if (pl) {
            is_comp = pl->is_compute ? 1 : 0;
            m0 = pl->mod0;
            m1 = is_comp ? 0u : pl->mod1;
            if (pl->cache_valid && !pl->cache_had_init && pl->cache_built_cnt == 0u) {
                cache_empty = 1;
            } else {
                uint32_t c0 = pl->spec0_cnt > VK_WIRE_MAX_SPECS ? VK_WIRE_MAX_SPECS : pl->spec0_cnt;
                uint32_t c1 = pl->spec1_cnt > VK_WIRE_MAX_SPECS ? VK_WIRE_MAX_SPECS : pl->spec1_cnt;
                spec_hash = p_vk_disk_cache_hash_specs(is_comp, pl->spec0, c0, pl->spec1, c1);
            }
        }
    }
    int hit = 0;
    if (!cache_empty) {
        uint64_t h0 = p_vk_shader_sched_shader_hash(dq->d.comp, m0);
        uint64_t h1 = !is_comp ? p_vk_shader_sched_shader_hash(dq->d.comp, m1) : 0ull;
        uint64_t sig = (h0 != 0ull) ? p_vk_disk_cache_sig_compute(is_comp, h0, h1, spec_hash) : 0ull;
        hit = (sig != 0ull)
            ? (dq->d.comp ? p_vk_shader_sched_wait_pcache_sig(dq->d.comp, sig, 20u)
                          : p_vk_disk_cache_sig_has(dq->d.pcache, sig))
            : 0;
    }
    p_vk_disk_cache_stats_t pcst;
    p_vk_disk_cache_get_stats(dq->d.pcache, &pcst);
    cans.status      = hit ? 0u : 1u;
    cans.entry_count = pcst.entry_count;
    return dq->d.emit_return(dq->d.cb_ctx, &cans, (uint32_t)sizeof(cans));
}

/* ============================================================================
 * Public API
 * ============================================================================ */

vk_device_query_t *vk_device_query_create(const vk_device_query_deps_t *deps) {
    if (!deps) return NULL;
    vk_device_query_t *dq = (vk_device_query_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*dq));
    if (!dq) return NULL;
    dq->d   = *deps;
    dq->mem = NULL;
    return dq;
}

void vk_device_query_destroy(vk_device_query_t *dq) {
    if (!dq) return;
    bs_mem_t *mem = dq->mem;
    bs_mem_host_free(mem, dq);
}

static int dq_ask_fmt_props(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_fmt_props_pkt_t fans;
    (void)bs_mem_zero(dq->mem, &fans, sizeof(fans));
    fans.qid = ask->qid;
    bs_core_caps_t cc;
    dq_read_core_caps(dq, &cc);
    vk_fmt_features_host(dq->d.frame, cc.flags, cc.hw_features, ask->arg0,
                         &fans.linear, &fans.optimal, &fans.buffer);
    return dq->d.emit_return(dq->d.cb_ctx, &fans, (uint32_t)sizeof(fans));
}

static int dq_ask_buf_bda(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_bda_pkt_t bans;
    (void)bs_mem_zero(dq->mem, &bans, sizeof(bans));
    bans.qid = ask->qid;
    uint32_t vbuf_id = ask->arg0;
    if (vbuf_id > 0u && vbuf_id < BS_BDA_MAX_SLOTS) {
        if (dq->d.mm) p_vk_kit_buffer_vbuf_set_flag(dq->d.mm, vbuf_id, VK_MEM_VBUF_FLAG_BDA, 1);
        bans.addr = BS_BDA_VA_BASE + ((uint64_t)vbuf_id << BS_BDA_SLOT_SHIFT);
    }
    return dq->d.emit_return(dq->d.cb_ctx, &bans, (uint32_t)sizeof(bans));
}

static int dq_ask_query_results(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t qans;
    (void)bs_mem_zero(dq->mem, &qans, sizeof(qans));
    qans.qid    = ask->qid;
    qans.status = 1u;
    uint8_t *uma = (ask->bulk_ref.length >= sizeof(vk_ask_query_results_in_t))
        ? (uint8_t *)(uintptr_t)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    if (uma) {
        vk_ask_query_results_in_t in;
        (void)bs_mem_copy(dq->mem, &in, sizeof(in), uma, sizeof(in));
        uint32_t hdr_sz = ask->arg1 ? ask->arg1 : (uint32_t)((sizeof(in) + 15u) & ~15u);
        if (hdr_sz <= ask->bulk_ref.length) {
            uint64_t avail_out = (uint64_t)ask->bulk_ref.length - (uint64_t)hdr_sz;
            uint64_t out_sz = (in.data_size <= avail_out) ? in.data_size : avail_out;
            int all_rdy = 0;
            uint64_t fn = dq->d.get_frame_n ? dq->d.get_frame_n(dq->d.cb_ctx) : 0ull;
            p_vk_kit_sync_query_results(dq->d.sync, &in, fn, uma + hdr_sz, out_sz, &qans.byte_size, &all_rdy);
            qans.status = all_rdy ? 0u : 1u;
        }
    }
    return dq->d.emit_return(dq->d.cb_ctx, &qans, (uint32_t)sizeof(qans));
}

static int dq_ask_host_img_read(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t rans;
    (void)bs_mem_zero(dq->mem, &rans, sizeof(rans));
    rans.qid    = ask->qid;
    rans.status = 1u;
    uint8_t *uma = (ask->bulk_ref.length >= sizeof(vk_ask_host_img_read_in_t))
        ? (uint8_t *)(uintptr_t)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    if (uma && dq->d.host_read_image) {
        vk_ask_host_img_read_in_t in;
        (void)bs_mem_copy(dq->mem, &in, sizeof(in), uma, sizeof(in));
        uint32_t hdr_sz = ask->arg1 ? ask->arg1 : (uint32_t)((sizeof(in) + 15u) & ~15u);
        if (hdr_sz <= ask->bulk_ref.length) {
            uint32_t avail = ask->bulk_ref.length - hdr_sz;
            uint32_t got   = 0u;
            if (dq->d.host_read_image(dq->d.cb_ctx, &in, uma + hdr_sz, avail, &got)) {
                rans.status    = 0u;
                rans.byte_size = got;
            }
        }
    }
    return dq->d.emit_return(dq->d.cb_ctx, &rans, (uint32_t)sizeof(rans));
}

static int dq_ask_sparse_tile(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t tans;
    (void)bs_mem_zero(dq->mem, &tans, sizeof(tans));
    tans.qid    = ask->qid;
    tans.status = 1u;
    if (dq->d.res_svc && dq->d.res_svc->vt && dq->d.res_svc->vt->query_sparse_tile_size) {
        uint32_t mf = vk_map_vk_fmt_to_mtl(ask->arg0);
        if (!mf) mf = BS_CORE_FMT_RGBA8_UNORM;
        bs_core_sparse_tile_info_t ti;
        (void)bs_mem_zero(dq->mem, &ti, sizeof(ti));
        if (dq->d.res_svc->vt->query_sparse_tile_size(
                dq->d.res_svc->res, mf, 1u,
                ask->arg1 ? ask->arg1 : BS_CORE_SPARSE_PAGE_64K, &ti) == BS_CORE_OK) {
            tans.status      = 0u;
            tans.entry_count = (ti.tile_w & 0xFFFFu) | ((ti.tile_h & 0xFFFFu) << 16);
            tans.byte_size   = ti.page_bytes;
        }
    }
    return dq->d.emit_return(dq->d.cb_ctx, &tans, (uint32_t)sizeof(tans));
}

static int dq_ask_rate_map_size(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t rans;
    (void)bs_mem_zero(dq->mem, &rans, sizeof(rans));
    rans.qid    = ask->qid;
    rans.status = 1u;
    if (dq->d.res_svc && dq->d.res_svc->vt && dq->d.res_svc->vt->rate_map_physical_size &&
        dq->d.resolve_rate_map) {
        bs_rate_map_id rm_id = dq->d.resolve_rate_map(dq->d.cb_ctx, ask->arg0, ask->arg1);
        uint32_t pw = 0u, ph = 0u;
        bs_core_size_align_t sa = { 0ull, 0ull };
        if (BS_RATE_MAP_ID_IS_VALID(rm_id) &&
            dq->d.res_svc->vt->rate_map_physical_size(
                dq->d.res_svc->res, rm_id, 0u, &pw, &ph, &sa) == BS_CORE_OK) {
            rans.status      = 0u;
            rans.entry_count = (pw & 0xFFFFu) | ((ph & 0xFFFFu) << 16);
            rans.byte_size   = (uint32_t)sa.size;
        }
    }
    return dq->d.emit_return(dq->d.cb_ctx, &rans, (uint32_t)sizeof(rans));
}

static int dq_ask_rt_sizes(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t rtans;
    (void)bs_mem_zero(dq->mem, &rtans, sizeof(rtans));
    rtans.qid    = ask->qid;
    rtans.status = 1u;
    uint8_t *uma = (ask->bulk_ref.length >= sizeof(bs_core_rt_build_desc_t))
        ? (uint8_t *)(uintptr_t)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    if (uma && dq->d.rt_mgr && dq->d.res_svc && dq->d.res_svc->vt && dq->d.res_svc->vt->rt_get_sizes) {
        bs_core_rt_build_desc_t in_d;
        bs_core_rt_build_ids_t  ids_d;
        (void)bs_mem_copy(dq->mem, &in_d, sizeof(in_d), uma, sizeof(in_d));
        in_d.geoms_ptr = NULL;
        bs_core_rt_geom_ids_t *ext_g = NULL;
        uint32_t out_off = ask->arg1 ? ask->arg1 : (uint32_t)sizeof(bs_core_rt_build_desc_t);
        int ext_ok = 1;
        if (!in_d.is_tlas && in_d.geom_count > BS_CORE_RT_MAX_GEOMS) {
            uint64_t geoms_off = ((uint64_t)sizeof(bs_core_rt_build_desc_t) + 15ull) & ~15ull;
            uint64_t wire_b    = (uint64_t)in_d.geom_count * sizeof(bs_core_rt_tri_geom_t);
            if (in_d.geom_count > BS_CORE_RT_MAX_EXT_GEOMS || geoms_off + wire_b > (uint64_t)out_off) {
                ext_ok = 0;
            } else {
                ext_g = (bs_core_rt_geom_ids_t *)bs_mem_host_alloc(
                    dq->mem, (uint64_t)in_d.geom_count * sizeof(bs_core_rt_geom_ids_t), 16u);
                if (!ext_g) ext_ok = 0;
                else in_d.geoms_ptr = (const bs_core_rt_tri_geom_t *)(uma + geoms_off);
            }
        }
        if (ext_ok) {
            p_vk_rt_pipes_resolve_build_ids(dq->d.rt_mgr, &in_d, &ids_d, ext_g);
            bs_core_rt_as_sizes_t sz;
            (void)bs_mem_zero(dq->mem, &sz, sizeof(sz));
            if (out_off >= sizeof(bs_core_rt_build_desc_t) &&
                out_off + sizeof(sz) <= ask->bulk_ref.length &&
                dq->d.res_svc->vt->rt_get_sizes(dq->d.res_svc->res, &ids_d, &sz) == BS_CORE_OK) {
                (void)bs_mem_copy(dq->mem, uma + out_off, ask->bulk_ref.length - out_off, &sz, sizeof(sz));
                rtans.status    = 0u;
                rtans.byte_size = (uint32_t)sizeof(sz);
            }
        }
        bs_mem_host_free(dq->mem, ext_g);
    }
    return dq->d.emit_return(dq->d.cb_ctx, &rtans, (uint32_t)sizeof(rtans));
}

static int dq_ask_fence_status(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_sync_pkt_t fans;
    (void)bs_mem_zero(dq->mem, &fans, sizeof(fans));
    fans.qid = ask->qid;
    uint64_t fn = dq->d.get_frame_n ? dq->d.get_frame_n(dq->d.cb_ctx) : 0ull;
    if (p_vk_kit_sync_fence_needs_commit(dq->d.sync, ask->arg0, fn) && dq->d.commit_frame) {
        (void)dq->d.commit_frame(dq->d.cb_ctx, 2u, 0ull);
        fn = dq->d.get_frame_n ? dq->d.get_frame_n(dq->d.cb_ctx) : fn;
    }
    fans.committed_fn = fn;
    fans.status = (uint32_t)p_vk_kit_sync_fence_status(dq->d.sync, ask->arg0, ask->aux_u64, &fans.wait_fn);
    return dq->d.emit_return(dq->d.cb_ctx, &fans, (uint32_t)sizeof(fans));
}

static int dq_ask_sync_commit(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_sync_pkt_t sans;
    (void)bs_mem_zero(dq->mem, &sans, sizeof(sans));
    sans.qid    = ask->qid;
    sans.status = 0u;
    if (dq->d.handle_sync_commit) {
        dq->d.handle_sync_commit(dq->d.cb_ctx, ask->arg0, ask->arg1, ask->aux_u64,
                                 &sans.committed_fn, &sans.wait_fn);
    }
    return dq->d.emit_return(dq->d.cb_ctx, &sans, (uint32_t)sizeof(sans));
}

static int dq_ask_ds_alloc(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_ds_alloc_pkt_t dans;
    (void)bs_mem_zero(dq->mem, &dans, sizeof(dans));
    dans.qid = ask->qid;
    uint32_t raw_cnt = ask->arg1 & ~VK_DS_ALLOC_HAS_VAR_BIT;
    int has_var = ((ask->arg1 & VK_DS_ALLOC_HAS_VAR_BIT) != 0u) ? 1 : 0;
    const uint32_t *dsl_arr = NULL, *var_arr = NULL;
    uint32_t need_words = has_var ? (raw_cnt * 2u) : raw_cnt;
    if (raw_cnt > 1u && ask->bulk_ref.length >= need_words * sizeof(uint32_t)) {
        dsl_arr = (const uint32_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref);
        if (has_var && dsl_arr) var_arr = dsl_arr + raw_cnt;
    }
    p_vk_descriptors_alloc_sets(dq->d.desc, ask->arg0, ask->arg1, ask->aux_u64, dsl_arr, var_arr, &dans);
    return dq->d.emit_return(dq->d.cb_ctx, &dans, (uint32_t)sizeof(dans));
}

typedef uint32_t (*dq_alloc_id_fn_t)(const vk_device_query_t *dq, const vk_ask_pkt_t *ask, uint32_t *out_gen);
static uint32_t dq_alloc_dsl(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)    { (void)a; (void)g; return p_vk_descriptors_alloc_dsl_id(dq->d.desc); }
static uint32_t dq_alloc_shader(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g) { (void)a; (void)g; return p_vk_shader_sched_alloc_shader_id(dq->d.comp); }
static uint32_t dq_alloc_cmdbuf(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g) { (void)g; return p_vk_kit_sync_cmdbuf_alloc(dq->d.sync, a->arg1); }
static uint32_t dq_alloc_tex(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)    { (void)a; (void)g; return p_vk_images_alloc_id(dq->d.tex); }
static uint32_t dq_alloc_rp(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)     { (void)a; (void)g; return p_vk_renderpass_alloc_rp_id(dq->d.rp); }
static uint32_t dq_alloc_fb(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)     { (void)a; (void)g; return p_vk_renderpass_alloc_fb_id(dq->d.rp); }
static uint32_t dq_alloc_pl(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)     { (void)a; (void)g; return p_vk_descriptors_alloc_pl_id(dq->d.desc); }
static uint32_t dq_alloc_gpso(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)   { (void)a; (void)g; return p_vk_gfx_pipes_alloc_gpso_id(dq->d.pso); }
static uint32_t dq_alloc_cpso(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)   { (void)a; (void)g; return p_vk_gfx_pipes_alloc_cpso_id(dq->d.pso); }
static uint32_t dq_alloc_rt_pso(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g) { (void)a; (void)g; return p_vk_rt_pipes_alloc_pipe_id(dq->d.rt_mgr); }
static uint32_t dq_alloc_qpool(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)  { (void)a; (void)g; return p_vk_kit_sync_qpool_alloc_id(dq->d.sync); }
static uint32_t dq_alloc_event(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)  { (void)a; (void)g; return p_vk_kit_sync_event_alloc_id(dq->d.sync); }
static uint32_t dq_alloc_buf(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)    { return p_vk_kit_buffer_alloc_buf_id(dq->d.mm, a->arg1, (uint32_t)a->aux_u64, g); }
static uint32_t dq_alloc_mem(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)    { return p_vk_kit_buffer_alloc_mem_id(dq->d.mm, a->arg1, (uint32_t)a->aux_u64, g); }
static uint32_t dq_alloc_smp(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)    { (void)a; return p_vk_images_alloc_smp_id(dq->d.tex, g); }
static uint32_t dq_alloc_rt_as(const vk_device_query_t *dq, const vk_ask_pkt_t *a, uint32_t *g)  { (void)a; return p_vk_rt_pipes_alloc_as_id(dq->d.rt_mgr, g); }

static constexpr uint32_t kDqAllocIdCap = VK_ALLOC_ID_RT_AS + 1u;
static const dq_alloc_id_fn_t kDqAllocIdOps[17] = {
    [VK_ALLOC_ID_DSL]    = dq_alloc_dsl,
    [VK_ALLOC_ID_SHADER] = dq_alloc_shader,
    [VK_ALLOC_ID_CMDBUF] = dq_alloc_cmdbuf,
    [VK_ALLOC_ID_TEX]    = dq_alloc_tex,
    [VK_ALLOC_ID_RP]     = dq_alloc_rp,
    [VK_ALLOC_ID_FB]     = dq_alloc_fb,
    [VK_ALLOC_ID_PL]     = dq_alloc_pl,
    [VK_ALLOC_ID_GPSO]   = dq_alloc_gpso,
    [VK_ALLOC_ID_CPSO]   = dq_alloc_cpso,
    [VK_ALLOC_ID_RT_PSO] = dq_alloc_rt_pso,
    [VK_ALLOC_ID_QPOOL]  = dq_alloc_qpool,
    [VK_ALLOC_ID_EVENT]  = dq_alloc_event,
    [VK_ALLOC_ID_BUF]    = dq_alloc_buf,
    [VK_ALLOC_ID_MEM]    = dq_alloc_mem,
    [VK_ALLOC_ID_SMP]    = dq_alloc_smp,
    [VK_ALLOC_ID_RT_AS]  = dq_alloc_rt_as,
};
static_assert(sizeof(kDqAllocIdOps) / sizeof(kDqAllocIdOps[0]) == kDqAllocIdCap);

static int dq_ask_alloc_id(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t aans;
    (void)bs_mem_zero(dq->mem, &aans, sizeof(aans));
    aans.qid = ask->qid;
    uint32_t gen = 0u;
    uint32_t id = (ask->arg0 < kDqAllocIdCap && kDqAllocIdOps[ask->arg0])
        ? kDqAllocIdOps[ask->arg0](dq, ask, &gen) : 0u;
    aans.status      = (id > 0u) ? 0u : 2u;
    aans.byte_size   = (id > 0u) ? gen : 0u;
    aans.entry_count = id;
    return dq->d.emit_return(dq->d.cb_ctx, &aans, (uint32_t)sizeof(aans));
}

static int dq_ask_mem_req(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_mem_req_pkt_t mans;
    (void)bs_mem_zero(dq->mem, &mans, sizeof(mans));
    mans.qid = ask->qid;
    const vk_ask_mem_req_in_t *in = (ask->bulk_ref.length >= sizeof(vk_ask_mem_req_in_t))
        ? (const vk_ask_mem_req_in_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    p_vk_images_query_mem_req(dq->d.tex, ask->query_type == VK_ASK_BUF_MEM_REQ, ask->arg0, ask->arg1, in, &mans);
    return dq->d.emit_return(dq->d.cb_ctx, &mans, (uint32_t)sizeof(mans));
}

static int dq_ask_subres_layout(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_subres_layout_pkt_t lans;
    (void)bs_mem_zero(dq->mem, &lans, sizeof(lans));
    lans.qid = ask->qid;
    const vk_ask_subres_layout_in_t *in_raw = (ask->bulk_ref.length >= sizeof(vk_ask_subres_layout_in_t))
        ? (const vk_ask_subres_layout_in_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    p_vk_images_query_subres_layout(dq->d.tex, ask->arg0, in_raw, &lans);
    return dq->d.emit_return(dq->d.cb_ctx, &lans, (uint32_t)sizeof(lans));
}

static int dq_ask_pipe_cache_io(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t cans;
    (void)bs_mem_zero(dq->mem, &cans, sizeof(cans));
    cans.qid = ask->qid;
    if (ask->query_type == VK_ASK_PIPE_CACHE_UPLOAD) {
        const uint8_t *src = (ask->arg0 > 0u && ask->bulk_ref.length >= ask->arg0)
            ? (const uint8_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
        p_vk_disk_cache_upload_chunk(dq->d.pcache, ask->arg1, ask->aux_u64, src, ask->arg0, &cans);
        return dq->d.emit_return(dq->d.cb_ctx, &cans, (uint32_t)sizeof(cans));
    }
    int empty_only = (ask->arg1 == 1u) ? 1 : 0;
    if (!empty_only) p_vk_shader_sched_wait_idle(dq->d.comp);
    if (ask->query_type == VK_ASK_PIPE_CACHE_SIZE) {
        p_vk_disk_cache_query_size(dq->d.pcache, empty_only, &cans);
    } else {
        uint8_t *dst = (ask->arg0 > 0u && ask->bulk_ref.length >= ask->arg0)
            ? (uint8_t *)(uintptr_t)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
        p_vk_disk_cache_query_data(dq->d.pcache, empty_only, ask->aux_u64, dst, ask->arg0, &cans);
    }
    return dq->d.emit_return(dq->d.cb_ctx, &cans, (uint32_t)sizeof(cans));
}

static int dq_ask_simple_u32(const vk_device_query_t *dq, uint32_t qid, uint32_t status, uint32_t val) {
    vk_ans_cache_pkt_t ans;
    (void)bs_mem_zero(dq->mem, &ans, sizeof(ans));
    ans.qid         = qid;
    ans.status      = status;
    ans.entry_count = val;
    return dq->d.emit_return(dq->d.cb_ctx, &ans, (uint32_t)sizeof(ans));
}

static int dq_ask_event_status(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    return dq_ask_simple_u32(dq, ask->qid, p_vk_kit_sync_event_is_set(dq->d.sync, ask->arg0) ? 1u : 0u, 0u);
}

static int dq_ask_sem_value(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_sync_pkt_t sans;
    (void)bs_mem_zero(dq->mem, &sans, sizeof(sans));
    sans.qid          = ask->qid;
    sans.committed_fn = p_vk_kit_sync_sem_value(dq->d.sync, ask->arg0, ask->arg1);
    return dq->d.emit_return(dq->d.cb_ctx, &sans, (uint32_t)sizeof(sans));
}

static int dq_ask_mem_budget(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_mem_budget_pkt_t mans;
    (void)bs_mem_zero(dq->mem, &mans, sizeof(mans));
    mans.qid = ask->qid;
    uint64_t budget = 0ull, usage = 0ull;
    if (dq->d.res_svc && dq->d.res_svc->vt && dq->d.res_svc->vt->get_budget_usage) {
        dq->d.res_svc->vt->get_budget_usage(dq->d.res_svc->res, &budget, &usage);
    }
    if (budget == 0ull) {
        budget = dq->d.uma_total_bytes ? ((dq->d.uma_total_bytes * 3ull) / 4ull)
                                       : (12ull * 1024ull * 1024ull * 1024ull);
    }
    mans.heap_budget = budget;
    mans.heap_usage  = usage;
    return dq->d.emit_return(dq->d.cb_ctx, &mans, (uint32_t)sizeof(mans));
}

static int dq_ask_fence_create(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    uint32_t fid = p_vk_kit_sync_fence_create(dq->d.sync, ask->arg0);
    return dq_ask_simple_u32(dq, ask->qid, (fid > 0u) ? 0u : 2u, fid);
}

static int dq_ask_descpool_create(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    uint32_t pid = p_vk_descriptors_create_pool(dq->d.desc, ask->arg0, ask->arg1);
    return dq_ask_simple_u32(dq, ask->qid, (pid > 0u) ? 0u : 2u, pid);
}

static int dq_ask_cmdpool_create(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    uint32_t pid = p_vk_kit_sync_cmdpool_create(dq->d.sync);
    return dq_ask_simple_u32(dq, ask->qid, (pid > 0u) ? 0u : 2u, pid);
}

static int dq_ask_dsl_support(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t dans;
    (void)bs_mem_zero(dq->mem, &dans, sizeof(dans));
    dans.qid = ask->qid;
    const uint8_t *raw = (ask->bulk_ref.length >= sizeof(vk_wire_dsl_hdr_t))
        ? (const uint8_t *)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    p_vk_descriptors_query_dsl_support(raw, ask->bulk_ref.length, &dans);
    return dq->d.emit_return(dq->d.cb_ctx, &dans, (uint32_t)sizeof(dans));
}

static int dq_ask_wait_compile(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    p_vk_disk_cache_stats_t pcst;
    p_vk_disk_cache_get_stats(dq->d.pcache, &pcst);
    return dq_ask_simple_u32(dq, ask->qid, 0u, pcst.entry_count);
}

static int dq_ask_rt_group_handles(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_cache_pkt_t ans;
    (void)bs_mem_zero(dq->mem, &ans, sizeof(ans));
    ans.qid    = ask->qid;
    ans.status = 2u;
    void *dst = (ask->bulk_ref.length > 0u && dq->d.uma_ptr)
                    ? (void *)(uintptr_t)dq->d.uma_ptr(dq->d.cb_ctx, &ask->bulk_ref) : NULL;
    uint32_t written = 0u;
    if (dst && dq->d.rt_mgr &&
        p_vk_rt_pipes_get_group_handles(dq->d.rt_mgr, ask->arg0, ask->arg1, (uint32_t)ask->aux_u64,
                                         dst, ask->bulk_ref.length, &written) == BS_FORGE_OK) {
        ans.status    = 0u;
        ans.byte_size = written;
    }
    return dq->d.emit_return(dq->d.cb_ctx, &ans, (uint32_t)sizeof(ans));
}

static int dq_ask_rt_as_addr(const vk_device_query_t *dq, const vk_ask_pkt_t *ask) {
    vk_ans_sync_pkt_t sans;
    (void)bs_mem_zero(dq->mem, &sans, sizeof(sans));
    sans.qid = ask->qid;
    if (dq->d.res_svc && dq->d.res_svc->vt && dq->d.res_svc->vt->as_gpu_id &&
        dq->d.rt_mgr && ask->arg0 != 0u) {
        bs_as_id aid = p_vk_rt_pipes_resolve_as(dq->d.rt_mgr, ask->arg0, ask->arg1);
        if (BS_AS_ID_IS_VALID(aid)) {
            sans.committed_fn = dq->d.res_svc->vt->as_gpu_id(dq->d.res_svc->res, aid);
        }
    }
    return dq->d.emit_return(dq->d.cb_ctx, &sans, (uint32_t)sizeof(sans));
}

typedef int (*dq_ask_fn_t)(const vk_device_query_t *dq, const vk_ask_pkt_t *ask);
static constexpr uint32_t kDqAskOpCap = VK_ASK_RT_AS_ADDR + 1u;

static const dq_ask_fn_t kDqAskOps[34] = {
    [VK_ASK_PIPE_CACHE_SIZE]   = dq_ask_pipe_cache_io,
    [VK_ASK_PIPE_CACHE_DATA]   = dq_ask_pipe_cache_io,
    [VK_ASK_SURFACE_CAPS]      = dq_ask_surface_caps,
    [VK_ASK_PIPE_CACHE_HAS]    = dq_ask_pipe_cache_has,
    [VK_ASK_PIPE_CACHE_UPLOAD] = dq_ask_pipe_cache_io,
    [VK_ASK_DSL_SUPPORT]       = dq_ask_dsl_support,
    [VK_ASK_IMG_MEM_REQ]       = dq_ask_mem_req,
    [VK_ASK_BUF_MEM_REQ]       = dq_ask_mem_req,
    [VK_ASK_IMG_SUBRES_LAYOUT] = dq_ask_subres_layout,
    [VK_ASK_CAPS_BLOB]         = dq_ask_caps_blob,
    [VK_ASK_IMG_FMT_PROPS]     = dq_ask_img_fmt_props,
    [VK_ASK_BUF_BDA]           = dq_ask_buf_bda,
    [VK_ASK_FMT_PROPS]         = dq_ask_fmt_props,
    [VK_ASK_QUERY_RESULTS]     = dq_ask_query_results,
    [VK_ASK_EVENT_STATUS]      = dq_ask_event_status,
    [VK_ASK_WAIT_COMPILE]      = dq_ask_wait_compile,
    [VK_ASK_FENCE_CREATE]      = dq_ask_fence_create,
    [VK_ASK_FENCE_STATUS]      = dq_ask_fence_status,
    [VK_ASK_CMDPOOL_CREATE]    = dq_ask_cmdpool_create,
    [VK_ASK_ALLOC_ID]          = dq_ask_alloc_id,
    [VK_ASK_SYNC_COMMIT]       = dq_ask_sync_commit,
    [VK_ASK_DESCPOOL_CREATE]   = dq_ask_descpool_create,
    [VK_ASK_DS_ALLOC]          = dq_ask_ds_alloc,
    [VK_ASK_SEM_VALUE]         = dq_ask_sem_value,
    [VK_ASK_SPARSE_TILE]       = dq_ask_sparse_tile,
    [VK_ASK_RATE_MAP_SIZE]     = dq_ask_rate_map_size,
    [VK_ASK_RT_SIZES]          = dq_ask_rt_sizes,
    [VK_ASK_MEM_BUDGET]        = dq_ask_mem_budget,
    [VK_ASK_HOST_IMG_READ]     = dq_ask_host_img_read,
    [VK_ASK_RT_GROUP_HANDLES]  = dq_ask_rt_group_handles,
    [VK_ASK_RT_AS_ADDR]        = dq_ask_rt_as_addr,
};
static_assert(sizeof(kDqAskOps) / sizeof(kDqAskOps[0]) == kDqAskOpCap);

int vk_device_query_handle_ask(vk_device_query_t *dq, const void *body, uint32_t body_len) {
    if (!dq || !dq->d.emit_return) return BS_FORGE_ERR_INVALID;
    vk_ask_pkt_t ask;
    (void)bs_mem_zero(dq->mem, &ask, sizeof(ask));
    if (body_len >= sizeof(ask)) (void)bs_mem_copy(dq->mem, &ask, sizeof(ask), body, sizeof(ask));
    else if (body_len >= 4u)     (void)bs_mem_copy(dq->mem, &ask.qid, sizeof(ask.qid), body, 4u);
    ask.proc_name[sizeof(ask.proc_name) - 1u] = '\0';

    if (ask.query_type < kDqAskOpCap && kDqAskOps[ask.query_type]) {
        return kDqAskOps[ask.query_type](dq, &ask);
    }
    vk_ans_props_pkt_t ans;
    dq_fill_props_pkt(dq, &ask, &ans);
    return dq->d.emit_return(dq->d.cb_ctx, &ans, (uint32_t)sizeof(ans));
}
