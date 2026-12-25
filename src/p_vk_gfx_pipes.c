/*
 * Blacksmith/patrons/patron_vk/src/p_vk_gfx_pipes.c
 * Layer-1b opaque deep module owning Vulkan Graphics & Compute Pipeline LRU and
 * content-addressed physical slot sharing, stand-in/blit/clear PSO caches,
 * deduplicated static stencil DS cache, Spec-Constant UBO tables, MRT-superset
 * variant compatibility, and viewport-sign tracking.
 */
#include "p_vk_gfx_pipes.h"
#include "p_vk_comp_pipes.h"
#include "p_vk_util_pipes.h"
#include "p_vk_shader_sched.h"
#include "p_vk_renderpass.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "bs_nibbler.h"
#include "p_vk_slot_lru.h"
#include "p_vk_disk_cache.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_runtime_contract.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"

#include <stdio.h>
#include <string.h>

typedef struct vk_host_gpso {
    uint8_t               valid;
    uint8_t               has_stencil;
    uint8_t               opaque_full;
    uint8_t               opaque_all_atts;
    uint8_t               has_side_effects;
    uint8_t               fs_has_discard;
    uint8_t               vs_ndc_passthrough;
    uint8_t               is_depth_rect_copy;
    uint8_t               uses_draw_id;
    uint8_t               used_set_mask;
    uint8_t               cc_fs_kind;
    uint8_t               cc_fs_set;
    uint8_t               cc_fs_bnd;
    uint8_t               cc_vs_kind;
    uint8_t               cc_vs_ubo_set;
    uint8_t               cc_vs_ubo_bnd;
    uint8_t               cc_vs_mat_cnt;
    uint8_t               cc_pos_fmt;
    uint8_t               cc_uv_fmt;
    uint8_t               cc_col_fmt;
    uint16_t              cc_vs_mat_off[2];
    uint16_t              cc_vtx_stride;
    uint16_t              cc_pos_off;
    uint16_t              cc_uv_off;
    uint16_t              cc_col_off;
    uint8_t               depth_test;
    uint8_t               depth_write;
    uint8_t               depth_op;
    uint8_t               depth_bounds_en;
    uint8_t               has_static_depth_bounds;
    uint8_t               depth_clip_clamp;
    uint8_t               fill_mode_lines;
    uint8_t               line_raster_mode;
    uint8_t               wide_line;
    uint8_t               sample_locs_enable;
    uint8_t               sample_locs_count;
    bs_core_sample_pos_t  sample_locs[8];
    uint8_t               depth_bias_en;
    uint8_t               raster_discard;
    uint8_t               vb_dyn_stride;
    uint8_t               robust_vtx;
    uint8_t               stencil_dyn_mask;
    uint8_t               has_static_depth_bias;
    uint8_t               has_static_stencil_ref;
    uint8_t               has_static_blend_const;
    uint8_t               has_static_vp;
    uint8_t               has_static_sc;
    uint8_t               stencil_ref_front;
    uint8_t               stencil_ref_back;
    uint8_t               is_tess;
    uint8_t               patch_cp;
    uint8_t               tess_obj_tpg;
    uint8_t               tess_obj_z;
    uint8_t               vk_topo;
    uint8_t               gs_out_topo;
    uint8_t               is_mesh;
    uint8_t               prim_restart_enable;
    uint16_t              mesh_obj_tpg[3];
    uint16_t              mesh_mesh_tpg[3];
    uint32_t              phys_slot;
    uint32_t              phys_gen;
    uint32_t              pl_id;
    uint32_t              cull_mode;
    uint32_t              front_face;
    uint32_t              prim_type;
    uint32_t              stencil_ds_slot;
    uint32_t              stencil_ds_gen;
    vk_create_ds_stencil_pkt_t stencil_ds_desc;
    uint32_t              vb_strides[P_VK_BIND_MAX_PULL_BINDS];
    float                 depth_bias_const;
    float                 depth_bias_slope;
    float                 depth_bias_clamp;
    float                 depth_bounds_min;
    float                 depth_bounds_max;
    float                 line_width;
    float                 blend_const[4];
    bs_core_viewport_t    vps[BS_CORE_MAX_VIEWPORTS];
    bs_core_scissor_t     scs[BS_CORE_MAX_VIEWPORTS];
    uint8_t               vp_count;
    uint8_t               sc_count;
    uint64_t              dyn_state_mask;
    uint64_t              lru_frame;
    uint64_t              lru_tick;
    vk_spec_ubo_data_t    vs_spec;
    vk_spec_ubo_data_t    fs_spec;
    uint64_t              fs_spv_hash;
    p_vk_kit_spirv_filter_meta_t pfx_filter;
    vk_pipe_compile_job_t tpl;
} vk_host_gpso_t;

typedef struct vk_mrt_var_entry {
    uint32_t base_slot;
    uint32_t base_gen;
    uint32_t color_fmt;
    uint32_t sample_count;
    uint32_t extra_cnt;
    uint32_t extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t var_slot;
    uint32_t var_gen;
    uint8_t  flip_y;
    uint8_t  flex_color_map;
    uint8_t  active;
} vk_mrt_var_entry_t;

typedef struct vk_rpso_phys_meta {
    uint8_t            opaque_full;
    uint8_t            has_side_effects;
    uint8_t            uses_draw_id;
    uint16_t           standin_slot;
    uint32_t           standin_gen;
    vk_spec_ubo_data_t vs_spec;
    vk_spec_ubo_data_t fs_spec;
} vk_rpso_phys_meta_t;

#define VK_MRT_HASH_TOMB UINT32_MAX

struct p_vk_gfx_pipes {
    p_vk_gfx_pipes_deps_t deps;
    bs_mem_t         *mem;

    /* Compute PSO LRU & content-addressed physical slot sharing (Layer-1b leaf) */
    p_vk_comp_pipes_t  *cpso;

    /* Graphics PSO LRU & content-addressed physical slot sharing */
    vk_host_gpso_t *host_gpsos;
    vk_id_pool_t   *gpso_pool;
    uint32_t        gpso_cap;
    uint32_t        discard_pso_cnt;
    uint32_t        pfx_filter_pso_cnt;
    p_vk_slot_lru_t  *lru;

    /* Lazy dynamically-grown per-physical-slot metadata & spec UBOs */
    vk_rpso_phys_meta_t *phys_meta;
    uint32_t             phys_meta_cap;
    uint32_t             spec_ubo_vs_cnt;
    uint32_t             spec_ubo_fs_cnt;

    /* Stand-in / Blit / Clear PSO & Static Stencil DS cache (Layer-1b leaf) */
    p_vk_util_pipes_t *cache;

    /* Dynamic O(1)-hashed MRT-superset / viewport-sign variant cache (slots from m->lru) */
    vk_mrt_var_entry_t *mrt_vars;
    uint32_t            mrt_var_cnt;
    uint32_t            mrt_var_cap;
    uint32_t            mrt_var_live;
    uint32_t           *mrt_hash;
    uint32_t            mrt_hash_cap;
    uint32_t            mrt_hash_used;
    uint8_t             seen_pos_vp;
    uint8_t             seen_neg_vp;
};

static void pso_mrt_var_prune_slot(p_vk_gfx_pipes_t *m, uint32_t slot, uint32_t keep_gen, int is_evict);

/* ---------------- Internal Helpers ---------------- */

static uint64_t pso_frame_n(const p_vk_gfx_pipes_t *m) {
    return (m && m->deps.get_frame_n) ? m->deps.get_frame_n(m->deps.cb_ctx) : 0ull;
}

static uint32_t pso_flip_seq(const p_vk_gfx_pipes_t *m) {
    return (m && m->deps.get_flip_seq) ? m->deps.get_flip_seq(m->deps.cb_ctx) : 0u;
}

static uint32_t pso_swap_fmt(const p_vk_gfx_pipes_t *m) {
    return (m && m->deps.get_swap_fmt) ? m->deps.get_swap_fmt(m->deps.cb_ctx) : BS_CORE_FMT_BGRA8_UNORM;
}

static int pso_windowed(const p_vk_gfx_pipes_t *m) {
    return (m && m->deps.get_windowed) ? m->deps.get_windowed(m->deps.cb_ctx) : 0;
}

static void pso_emit_inline(const p_vk_gfx_pipes_t *m, uint32_t binding, const void *data, uint32_t len) {
    if (!m || !data || len == 0u || !m->deps.get_enc || !m->deps.frame || !m->deps.frame->enc_set_inline_bytes) {
        return;
    }
    struct bs_core_cmd_enc *enc = m->deps.get_enc(m->deps.cb_ctx);
    if (enc) {
        m->deps.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

_Static_assert(VK_WIRE_ROBUST_UBO      == BS_SMELTER_ROBUST_UBO,      "VK_WIRE_ROBUST_UBO drift");
_Static_assert(VK_WIRE_ROBUST_SSBO     == BS_SMELTER_ROBUST_SSBO,     "VK_WIRE_ROBUST_SSBO drift");
_Static_assert(VK_WIRE_ROBUST_VTX      == BS_SMELTER_ROBUST_VTX,      "VK_WIRE_ROBUST_VTX drift");
_Static_assert(VK_WIRE_ROBUST_NULL_TEX == BS_SMELTER_ROBUST_NULL_TEX, "VK_WIRE_ROBUST_NULL_TEX drift");

static void pso_hash_entry_name(uint64_t *lo, uint64_t *hi, const char *nm) {
    if (nm && nm[0] != '\0') bs_hash128_bytes(lo, hi, nm, strlen(nm) + 1u);
}

static void pso_hash_vs_stage_key(const vk_pipe_compile_job_t *job, uint64_t vs_sh, uint32_t vs_wc,
                                  int depth_only, int has_fs, uint64_t fs_sh,
                                  uint64_t *out_lo, uint64_t *out_hi) {
    uint32_t single_rt = (job->color_format != 0xFFFFFFFFu && job->extra_color_count == 0u) ? 1u : 0u;
    uint32_t unorm8_single = (single_rt && vk_mtl_fmt_classify(job->color_format) == VK_MTL_FMT_CLASS_UNORM8) ? 1u : 0u;
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0x517cc1b727220a95ull;
    bs_hash128_u64(&lo, &hi, 0x56533031ull);
    bs_hash128_u64(&lo, &hi, vs_sh);
    pso_hash_entry_name(&lo, &hi, job->vs_entry_name);
    if (has_fs) pso_hash_entry_name(&lo, &hi, job->fs_entry_name);
    bs_hash128_u64(&lo, &hi, ((uint64_t)vs_wc << 32) | ((uint64_t)(job->vtx_layout.flip_y ? 1u : 0u) << 16) |
                             ((uint64_t)depth_only << 8) | ((uint64_t)single_rt << 6) |
                             ((uint64_t)job->vs_spec_ubo_mode << 4) | (uint64_t)unorm8_single);
    bs_hash128_u64(&lo, &hi, has_fs ? fs_sh : 0ull);
    bs_hash128_u64(&lo, &hi, ((uint64_t)job->argbuf_set_mask << 32) | (uint64_t)job->bind_map_count);
    if (job->bind_map_count > 0u) {
        bs_hash128_bytes(&lo, &hi, job->bind_map, (size_t)job->bind_map_count * sizeof(job->bind_map[0]));
    }
    if (!job->vs_spec_ubo_mode) {
        bs_hash128_u64(&lo, &hi, (uint64_t)job->vs_spec_count);
        if (job->vs_spec_count > 0u) {
            uint32_t sc = (job->vs_spec_count <= P_VK_BIND_MAX_SPECS) ? job->vs_spec_count : P_VK_BIND_MAX_SPECS;
            bs_hash128_bytes(&lo, &hi, job->vs_specs, (size_t)sc * sizeof(job->vs_specs[0]));
        }
    }
    bs_hash128_bytes(&lo, &hi, &job->vk_vtx, sizeof(job->vk_vtx));
    const uint64_t kPsoHashRasterDiscard = 0x52444953ull; /* 'RDIS' */
    uint64_t strip_ps = ((job->pso_flags & (BS_CORE_PSO_FLAG_TOPO_LINE | BS_CORE_PSO_FLAG_TOPO_TRIANGLE)) != 0u) ? 1ull : 0ull;
    bs_hash128_u64(&lo, &hi, (job->raster_discard ? kPsoHashRasterDiscard : 0ull) ^
                             ((uint64_t)job->vs_robust_flags << 40) ^ ((uint64_t)job->fs_robust_flags << 48) ^
                             ((uint64_t)job->sample_shading << 56));
    bs_hash128_u64(&lo, &hi, ((uint64_t)job->sample_mask_kill) | ((uint64_t)job->multiview << 32) | (strip_ps << 40));
    *out_lo = lo;
    *out_hi = hi;
}

#define VK_GPSO_INIT_CAP 256u

static int gpso_grow(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    p_vk_gfx_pipes_t *m = (p_vk_gfx_pipes_t *)ctx;
    if (!m || new_cap <= old_cap || new_cap > VK_MAX_HOST_GPSO) return 0;
    if (m->host_gpsos && new_cap <= m->gpso_cap) return 1;
    uint32_t copy_n = (m->gpso_cap < new_cap) ? m->gpso_cap : new_cap;
    vk_host_gpso_t *ng = (vk_host_gpso_t *)bs_mem_host_calloc(m->mem, new_cap, sizeof(vk_host_gpso_t));
    if (!ng) return 0;
    if (m->host_gpsos && copy_n > 0u) {
        bs_mem_copy(m->mem, ng, (uint64_t)new_cap * sizeof(vk_host_gpso_t),
                    m->host_gpsos, (uint64_t)copy_n * sizeof(vk_host_gpso_t));
        bs_mem_host_free(m->mem, m->host_gpsos);
    }
    m->host_gpsos = ng;
    m->gpso_cap   = new_cap;
    return 1;
}

static int gpso_ensure(p_vk_gfx_pipes_t *m, uint32_t vgpso_id) {
    if (!m || vgpso_id == 0u || vgpso_id >= VK_MAX_HOST_GPSO) return 0;
    if (vgpso_id < m->gpso_cap && m->host_gpsos) return 1;
    uint32_t nc = m->gpso_cap ? m->gpso_cap : VK_GPSO_INIT_CAP;
    while (nc <= vgpso_id) nc = (nc <= VK_MAX_HOST_GPSO / 2u) ? (nc * 2u) : VK_MAX_HOST_GPSO;
    return gpso_grow(m->gpso_cap, nc, m);
}

static int pso_ensure_phys_meta(p_vk_gfx_pipes_t *m, uint32_t slot) {
    if (!m || slot >= P_VK_SLOT_RPSO_CAP) return 0;
    if (slot < m->phys_meta_cap && m->phys_meta) return 1;
    uint32_t nc = m->phys_meta_cap ? m->phys_meta_cap : VK_GPSO_INIT_CAP;
    while (nc <= slot) nc = (nc <= P_VK_SLOT_RPSO_CAP / 2u) ? (nc * 2u) : P_VK_SLOT_RPSO_CAP;
    vk_rpso_phys_meta_t *nm = (vk_rpso_phys_meta_t *)bs_mem_host_calloc(m->mem, nc, sizeof(*nm));
    if (!nm) return 0;
    if (m->phys_meta && m->phys_meta_cap > 0u) {
        bs_mem_copy(m->mem, nm, (uint64_t)nc * sizeof(*nm),
                    m->phys_meta, (uint64_t)m->phys_meta_cap * sizeof(*nm));
        bs_mem_host_free(m->mem, m->phys_meta);
    }
    m->phys_meta     = nm;
    m->phys_meta_cap = nc;
    return 1;
}

/* ---------------- Lifecycle ---------------- */

p_vk_gfx_pipes_t *p_vk_gfx_pipes_create(const p_vk_gfx_pipes_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = deps->mem;
    p_vk_gfx_pipes_t *m = (p_vk_gfx_pipes_t *)bs_mem_host_calloc(mem, 1u, sizeof(*m));
    if (!m) return NULL;
    m->mem      = mem;
    m->deps     = *deps;
    p_vk_util_pipes_deps_t cdeps = {
        deps->pipes, m->mem,
        deps->submit_async, deps->cb_ctx,
        deps->job_compile_standin, deps->job_compile_blit,
        deps->job_compile_clear, deps->job_create_ds_stencil
    };
    p_vk_comp_pipes_deps_t cpdeps = {
        deps->pipes, deps->comp, deps->desc, deps->frame, deps->no_spec_ubo,
        deps->get_enc, deps->get_frame_n, deps->cb_ctx
    };
    m->cache      = p_vk_util_pipes_create(&cdeps);
    m->cpso       = p_vk_comp_pipes_create(&cpdeps);
    m->gpso_cap   = (VK_GPSO_INIT_CAP < VK_MAX_HOST_GPSO) ? VK_GPSO_INIT_CAP : VK_MAX_HOST_GPSO;
    m->host_gpsos = (vk_host_gpso_t *)bs_mem_host_calloc(mem, m->gpso_cap, sizeof(vk_host_gpso_t));
    vk_id_pool_cfg_t gcfg = { 1u, m->gpso_cap, VK_MAX_HOST_GPSO, 0u, 0u };
    m->gpso_pool  = vk_id_pool_create(&gcfg);
    m->lru        = p_vk_slot_lru_create(VK_INT_PSO_BASE, VK_INT_PSO_MAX);
    if (!m->cache || !m->cpso || !m->host_gpsos || !m->gpso_pool || !m->lru) {
        vk_id_pool_destroy(m->gpso_pool);
        p_vk_slot_lru_destroy(m->lru);
        p_vk_util_pipes_destroy(m->cache);
        p_vk_comp_pipes_destroy(m->cpso);
        bs_mem_host_free(mem, m->host_gpsos);
        bs_mem_host_free(mem, m);
        return NULL;
    }
    return m;
}

static void gpso_destroy_slot_cb(uint32_t slot, uint32_t gen, void *ctx) {
    const p_vk_gfx_pipes_t *m = (const p_vk_gfx_pipes_t *)ctx;
    if (!m || !m->deps.pipes) return;
    p_vk_kit_pipe_destroy_kind(m->deps.pipes, BS_CORE_SLOT_PSO, slot, gen, 0ull);
}

void p_vk_gfx_pipes_destroy(p_vk_gfx_pipes_t *m) {
    if (!m) return;
    bs_mem_t *mem = m->mem;
    p_vk_slot_lru_for_each_allocated(m->lru, gpso_destroy_slot_cb, m);
    p_vk_slot_lru_destroy(m->lru);
    vk_id_pool_destroy(m->gpso_pool);
    p_vk_util_pipes_destroy(m->cache);
    p_vk_comp_pipes_destroy(m->cpso);
    bs_mem_host_free(mem, m->mrt_hash);
    bs_mem_host_free(mem, m->mrt_vars);
    bs_mem_host_free(mem, m->phys_meta);
    bs_mem_host_free(mem, m->host_gpsos);
    bs_mem_host_free(mem, m);
}

static void gpso_on_phys_evict(uint32_t evicted_slot, void *ctx) {
    p_vk_gfx_pipes_t *m = (p_vk_gfx_pipes_t *)ctx;
    bs_nibbler_fault(m->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "pso_lru_evict", __func__,
                     evicted_slot, 0u, BS_NIB_FMT_U32, "evicted_phys_slot", evicted_slot);
    if (!m) return;
    pso_mrt_var_prune_slot(m, evicted_slot, 0u, 1);
    if (!m->host_gpsos) return;
    for (uint32_t vi = 1u; vi < m->gpso_cap; vi++) {
        if (m->host_gpsos[vi].valid && m->host_gpsos[vi].phys_slot == evicted_slot) {
            m->host_gpsos[vi].phys_slot = 0u;
            m->host_gpsos[vi].phys_gen  = 0u;
        }
    }
}

/* ---------------- Stand-in / Blit / Clear PSO & Static Stencil DS Delegation ---------------- */

uint32_t p_vk_gfx_pipes_standin_for(const p_vk_gfx_pipes_t *m, uint32_t phys_slot, uint32_t *out_gen) {
    if (out_gen) *out_gen = 0u;
    if (!m || !pso_windowed(m) || m->deps.no_standin || pso_flip_seq(m) <= 5u ||
        !m->phys_meta || phys_slot >= m->phys_meta_cap || m->phys_meta[phys_slot].has_side_effects) {
        return 0u;
    }
    uint32_t slot = (uint32_t)m->phys_meta[phys_slot].standin_slot;
    if (slot != 0u && out_gen) *out_gen = m->phys_meta[phys_slot].standin_gen;
    return slot;
}

uint32_t p_vk_gfx_pipes_get_blit_pso(p_vk_gfx_pipes_t *m, vk_blit_pso_kind_t kind,
                                 uint32_t mtl_fmt, uint32_t *out_gen) {
    if (m) return p_vk_util_pipes_get_blit(m->cache, kind, mtl_fmt, out_gen);
    if (out_gen) *out_gen = 1u;
    return VK_INT_BLIT_PSO_BASE;
}

uint32_t p_vk_gfx_pipes_get_clear_pso(p_vk_gfx_pipes_t *m, const vk_clear_pso_desc_t *desc,
                                  uint32_t *out_gen) {
    if (m) return p_vk_util_pipes_get_clear(m->cache, desc, out_gen);
    if (out_gen) *out_gen = 1u;
    return VK_INT_CLEAR_PSO_BASE;
}

int p_vk_gfx_pipes_is_static_stencil_slot(uint32_t slot) {
    return p_vk_util_pipes_is_static_stencil_slot(slot);
}

int p_vk_gfx_pipes_alloc_static_stencil_ds(p_vk_gfx_pipes_t *m, const vk_create_ds_stencil_pkt_t *in_dsp,
                                       uint32_t avoid_slot0, uint32_t avoid_slot1,
                                       uint32_t *out_slot, uint32_t *out_gen) {
    return m ? p_vk_util_pipes_alloc_static_stencil(m->cache, in_dsp, avoid_slot0, avoid_slot1, out_slot, out_gen) : 0;
}

int p_vk_gfx_pipes_get_static_stencil_desc(const p_vk_gfx_pipes_t *m, uint32_t slot,
                                       vk_create_ds_stencil_pkt_t *out_desc) {
    return m ? p_vk_util_pipes_get_static_stencil(m->cache, slot, out_desc) : 0;
}

void p_vk_gfx_pipes_refresh_gpso_stencil_ds(p_vk_gfx_pipes_t *m, uint32_t vgpso_id,
                                        uint32_t avoid_slot0, uint32_t avoid_slot1,
                                        uint32_t *out_slot, uint32_t *out_gen) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return;
    vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid || hg->stencil_ds_slot == 0u) return;
    if (!p_vk_util_pipes_stencil_gen_matches(m->cache, hg->stencil_ds_slot, hg->stencil_ds_gen)) {
        uint32_t ns = 0u, ng = 0u;
        p_vk_util_pipes_alloc_static_stencil(m->cache, &hg->stencil_ds_desc, avoid_slot0, avoid_slot1, &ns, &ng);
        hg->stencil_ds_slot = ns;
        hg->stencil_ds_gen  = ng;
    }
    if (out_slot) *out_slot = hg->stencil_ds_slot;
    if (out_gen)  *out_gen  = hg->stencil_ds_gen ? hg->stencil_ds_gen : 1u;
}

/* ---------------- Spec-Constant UBO Emission ---------------- */

void p_vk_gfx_pipes_emit_gfx_spec_ubo(const p_vk_gfx_pipes_t *m, uint32_t cur_vgpso_id, uint32_t phys_slot) {
    if (!m || phys_slot >= P_VK_SLOT_RPSO_CAP) return;
    const vk_spec_ubo_data_t *vs = (m->phys_meta && phys_slot < m->phys_meta_cap)
                                 ? &m->phys_meta[phys_slot].vs_spec : NULL;
    const vk_spec_ubo_data_t *fs = (m->phys_meta && phys_slot < m->phys_meta_cap)
                                 ? &m->phys_meta[phys_slot].fs_spec : NULL;
    if (cur_vgpso_id > 0u && cur_vgpso_id < m->gpso_cap && m->host_gpsos &&
        m->host_gpsos[cur_vgpso_id].valid && m->host_gpsos[cur_vgpso_id].phys_slot == phys_slot) {
        vs = &m->host_gpsos[cur_vgpso_id].vs_spec;
        fs = &m->host_gpsos[cur_vgpso_id].fs_spec;
    }
    if (__builtin_expect((!vs || !vs->enabled) && (!fs || !fs->enabled), 1)) return;
    uint64_t buf[P_VK_BIND_MAX_SPECS * 2u];
    uint32_t n_u64 = 0u;
    if (fs && fs->enabled && fs->count > 0u) {
        bs_mem_zero(m->mem, buf, sizeof(buf));
        if (vs && vs->enabled && vs->count > 0u) {
            bs_mem_copy(m->mem, buf, sizeof(buf), vs->vals, (uint64_t)vs->count * sizeof(uint64_t));
        }
        bs_mem_copy(m->mem, buf + P_VK_BIND_MAX_SPECS, P_VK_BIND_MAX_SPECS * sizeof(uint64_t),
                    fs->vals, (uint64_t)fs->count * sizeof(uint64_t));
        n_u64 = P_VK_BIND_MAX_SPECS + (uint32_t)fs->count;
    } else if (vs && vs->enabled && vs->count > 0u) {
        bs_mem_copy(m->mem, buf, sizeof(buf), vs->vals, (uint64_t)vs->count * sizeof(uint64_t));
        n_u64 = (uint32_t)vs->count;
    }
    if (n_u64 > 0u) {
        pso_emit_inline(m, P_VK_BIND_SPEC_UBO_IDX, buf, n_u64 * 8u);
    }
}

void p_vk_gfx_pipes_emit_comp_spec_ubo(const p_vk_gfx_pipes_t *m, uint32_t cur_vcpso_id, uint32_t phys_slot) {
    if (m) p_vk_comp_pipes_emit_spec_ubo(m->cpso, cur_vcpso_id, phys_slot);
}

void p_vk_gfx_pipes_get_spec_stats(const p_vk_gfx_pipes_t *m, uint32_t *out_vs, uint32_t *out_fs, uint32_t *out_cs) {
    if (out_vs) *out_vs = m ? m->spec_ubo_vs_cnt : 0u;
    if (out_fs) *out_fs = m ? m->spec_ubo_fs_cnt : 0u;
    if (out_cs) *out_cs = m ? p_vk_comp_pipes_spec_ubo_count(m->cpso) : 0u;
}

/* ---------------- Compute PSO Delegation ---------------- */

uint32_t p_vk_gfx_pipes_alloc_gpso_id(p_vk_gfx_pipes_t *m) {
    if (!m || !m->gpso_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(m->gpso_pool, gpso_grow, m);
    if (id == 0u || !m->host_gpsos || id >= m->gpso_cap) return 0u;
    bs_mem_zero(m->mem, &m->host_gpsos[id], sizeof(m->host_gpsos[id]));
    return id;
}

uint32_t p_vk_gfx_pipes_alloc_cpso_id(p_vk_gfx_pipes_t *m) {
    return m ? p_vk_comp_pipes_alloc_id(m->cpso) : 0u;
}

void p_vk_gfx_pipes_create_cpso(p_vk_gfx_pipes_t *m, const vk_create_compute_pipe_pkt_t *p) {
    if (m) p_vk_comp_pipes_create_cpso(m->cpso, p);
}

void p_vk_gfx_pipes_ensure_cpso(p_vk_gfx_pipes_t *m, uint32_t vcpso_id,
                            uint32_t *out_slot, uint32_t *out_gen, uint32_t *out_mod_id) {
    if (m) {
        p_vk_comp_pipes_ensure_cpso(m->cpso, vcpso_id, out_slot, out_gen);
        if (out_mod_id) *out_mod_id = p_vk_comp_pipes_get_mod_id(m->cpso, vcpso_id);
    } else {
        if (out_slot)   *out_slot   = 0u;
        if (out_gen)    *out_gen    = 0u;
        if (out_mod_id) *out_mod_id = 0u;
    }
}

void p_vk_gfx_pipes_destroy_cpso(p_vk_gfx_pipes_t *m, uint32_t vcpso_id) {
    if (m) p_vk_comp_pipes_destroy_cpso(m->cpso, vcpso_id);
}

/* ---------------- Graphics PSO Stage Prep, LRU & Sharing ---------------- */

static void pso_hash_fs_stage_key(const vk_pipe_compile_job_t *job, uint64_t fs_sh, uint32_t fs_wc,
                                  uint64_t vs_sh, int depth_only, uint32_t att_cls, uint32_t unorm8_single,
                                  uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0x9e3779b97f4a7c15ull;
    bs_hash128_u64(&lo, &hi, 0x46533031ull);
    bs_hash128_u64(&lo, &hi, fs_sh);
    pso_hash_entry_name(&lo, &hi, job->fs_entry_name);
    pso_hash_entry_name(&lo, &hi, job->vs_entry_name);
    bs_hash128_u64(&lo, &hi, ((uint64_t)fs_wc << 32) | ((uint64_t)job->sample_shading << 28) |
                             ((uint64_t)job->fs_robust_flags << 24) |
                             ((uint64_t)job->vs_robust_flags << 20) | ((uint64_t)att_cls << 8) |
                             ((uint64_t)job->fs_spec_ubo_mode << 6) | ((uint64_t)depth_only << 4) |
                             (uint64_t)unorm8_single);
    bs_hash128_u64(&lo, &hi, ((uint64_t)job->sample_mask_kill) | ((uint64_t)job->multiview << 32) |
                             ((uint64_t)vk_fs_compile_flags(job->pso_flags, job->sample_mask_kill) << 40));
    bs_hash128_u64(&lo, &hi, vk_pack_fs_logic_key(job->logic_op_enable, job->logic_op, depth_only, job->color_format, job->extra_color_count, job->extra_color_formats));
    if (job->has_subpass_fusion) {
        bs_hash128_u64(&lo, &hi, 0x5350465553453031ull);
        bs_hash128_bytes(&lo, &hi, job->subpass_color_out_slot, sizeof(job->subpass_color_out_slot));
        bs_hash128_bytes(&lo, &hi, job->subpass_color_in_slot, sizeof(job->subpass_color_in_slot));
    }
    bs_hash128_u64(&lo, &hi, vs_sh);
    bs_hash128_u64(&lo, &hi, ((uint64_t)job->argbuf_set_mask << 32) | (uint64_t)job->bind_map_count);
    if (job->bind_map_count > 0u) {
        bs_hash128_bytes(&lo, &hi, job->bind_map, (size_t)job->bind_map_count * sizeof(job->bind_map[0]));
    }
    if (!job->fs_spec_ubo_mode) {
        bs_hash128_u64(&lo, &hi, (uint64_t)job->fs_spec_count);
        if (job->fs_spec_count > 0u) {
            uint32_t sc = (job->fs_spec_count <= P_VK_BIND_MAX_SPECS) ? job->fs_spec_count : P_VK_BIND_MAX_SPECS;
            bs_hash128_bytes(&lo, &hi, job->fs_specs, (size_t)sc * sizeof(job->fs_specs[0]));
        }
    }
    *out_lo = lo;
    *out_hi = hi;
}

static int pso_is_obj_mesh(const vk_pipe_compile_job_t *j) {
    return (j && (j->is_tess || j->is_gs)) ? 1 : 0;
}

static void pso_prepare_mesh_tess_stages(p_vk_gfx_pipes_t *m, vk_pipe_compile_job_t *job, int cache_only) {
    int depth_only = (job->color_format == 0xFFFFFFFFu && job->extra_color_count == 0u) ? 1 : 0;
    uint32_t fs_wc = 0u;
    const uint32_t *fs_w = p_vk_shader_sched_shader_words(m->deps.comp, job->fs_mod_id, &fs_wc);
    int has_fs = p_vk_stage_runner_resolve_fs(fs_w, fs_wc, 0ull, depth_only,
                                              job->sample_mask_kill, job->raster_discard ? 1 : 0,
                                              &fs_w, &fs_wc, NULL);
    int has_obj = pso_is_obj_mesh(job) || (p_vk_shader_sched_shader_words(m->deps.comp, job->task_mod_id, NULL) != NULL);
    if (cache_only) {
        job->compile_vs = 1u;
        job->compile_fs = has_fs ? 1u : 0u;
        return;
    }
    if (has_obj) job->vs_lib_slot = p_vk_shader_sched_alloc_lib_slot(m->deps.comp, &job->vs_lib_gen);
    job->mesh_lib_slot = p_vk_shader_sched_alloc_lib_slot(m->deps.comp, &job->mesh_lib_gen);
    job->compile_vs    = 1u;
    if (has_fs) {
        job->fs_lib_slot = p_vk_shader_sched_alloc_lib_slot(m->deps.comp, &job->fs_lib_gen);
        job->compile_fs  = 1u;
    }
}

static void pso_analyze_spec_ubos(p_vk_gfx_pipes_t *m, vk_pipe_compile_job_t *job,
                                  const uint32_t *vs_w, uint32_t vs_wc,
                                  int has_fs, const uint32_t *fs_w, uint32_t fs_wc,
                                  vk_spec_ubo_data_t *out_vs_spec, vk_spec_ubo_data_t *out_fs_spec,
                                  int cache_only) {
    if (m->deps.no_spec_ubo) return;
    if (vs_w && vs_wc > 0u &&
        vk_pso_buf23_free(job->argbuf_set_mask, job->bind_map, job->bind_map_count, vs_w, vs_wc)) {
        p_vk_kit_spirv_spec_ubo_layout_t lay;
        p_vk_kit_spirv_spv_analyze_spec_ubo(vs_w, vs_wc, 0u, &lay);
        if (lay.eligible) {
            job->vs_spec_ubo_mode = 1u;
            if (!cache_only && out_vs_spec) {
                vk_pso_fill_spec_ubo_data(&lay, job->vs_specs, job->vs_spec_count, out_vs_spec);
                m->spec_ubo_vs_cnt++;
            }
        }
    }
    if (has_fs && fs_w &&
        vk_pso_buf23_free(job->argbuf_set_mask, job->bind_map, job->bind_map_count, fs_w, fs_wc)) {
        p_vk_kit_spirv_spec_ubo_layout_t lay;
        p_vk_kit_spirv_spv_analyze_spec_ubo(fs_w, fs_wc, 1u, &lay);
        if (lay.eligible) {
            job->fs_spec_ubo_mode = 1u;
            if (!cache_only && out_fs_spec) {
                vk_pso_fill_spec_ubo_data(&lay, job->fs_specs, job->fs_spec_count, out_fs_spec);
                m->spec_ubo_fs_cnt++;
            }
        }
    }
}

static void gpso_prepare_stages(p_vk_gfx_pipes_t *m, vk_pipe_compile_job_t *job,
                                vk_spec_ubo_data_t *out_vs_spec, vk_spec_ubo_data_t *out_fs_spec,
                                int cache_only) {
    job->compile_vs       = 0u;
    job->compile_fs       = 0u;
    job->vs_spec_ubo_mode = 0u;
    job->fs_spec_ubo_mode = 0u;
    if (out_vs_spec) bs_mem_zero(m->mem, out_vs_spec, sizeof(*out_vs_spec));
    if (out_fs_spec) bs_mem_zero(m->mem, out_fs_spec, sizeof(*out_fs_spec));
    if (!m->deps.comp) return;
    if (pso_is_obj_mesh(job) || job->is_mesh) {
        pso_prepare_mesh_tess_stages(m, job, cache_only);
        return;
    }
    int depth_only = (job->color_format == 0xFFFFFFFFu && job->extra_color_count == 0u) ? 1 : 0;
    uint32_t vs_wc = 0u, fs_wc = 0u;
    const uint32_t *vs_w = p_vk_shader_sched_shader_words(m->deps.comp, job->vs_mod_id, &vs_wc);
    uint64_t vs_sh = p_vk_shader_sched_shader_hash(m->deps.comp, job->vs_mod_id);
    const uint32_t *fs_w = p_vk_shader_sched_shader_words(m->deps.comp, job->fs_mod_id, &fs_wc);
    uint64_t fs_sh = p_vk_shader_sched_shader_hash(m->deps.comp, job->fs_mod_id);
    int has_fs = p_vk_stage_runner_resolve_fs(fs_w, fs_wc, fs_sh, depth_only,
                                              job->sample_mask_kill, job->raster_discard ? 1 : 0,
                                              &fs_w, &fs_wc, &fs_sh);

    pso_analyze_spec_ubos(m, job, vs_w, vs_wc, has_fs, fs_w, fs_wc, out_vs_spec, out_fs_spec, cache_only);
    if (cache_only) {
        job->compile_vs = 1u;
        job->compile_fs = has_fs ? 1u : 0u;
        return;
    }
    uint32_t att_cls = 0u;
    if (!depth_only) {
        if (job->color_format != 0xFFFFFFFFu) att_cls |= vk_mtl_fmt_classify(job->color_format);
        for (uint32_t ei = 0u; ei < job->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            att_cls |= (vk_mtl_fmt_classify(job->extra_color_formats[ei]) << ((ei + 1u) * 4u));
        }
    }
    uint32_t single_rt = (job->color_format != 0xFFFFFFFFu && job->extra_color_count == 0u) ? 1u : 0u;
    uint32_t unorm8_single = (single_rt && vk_mtl_fmt_classify(job->color_format) == VK_MTL_FMT_CLASS_UNORM8) ? 1u : 0u;
    uint64_t lo = 0ull, hi = 0ull;
    pso_hash_vs_stage_key(job, vs_sh, vs_wc, depth_only, has_fs, fs_sh, &lo, &hi);
    if (!p_vk_shader_sched_stage_lib_lookup_or_alloc(m->deps.comp, lo, hi, &job->vs_lib_slot, &job->vs_lib_gen)) {
        job->compile_vs = 1u;
    }
    if (has_fs) {
        pso_hash_fs_stage_key(job, fs_sh, fs_wc, vs_sh, depth_only, att_cls, unorm8_single, &lo, &hi);
        if (!p_vk_shader_sched_stage_lib_lookup_or_alloc(m->deps.comp, lo, hi, &job->fs_lib_slot, &job->fs_lib_gen)) {
            job->compile_fs = 1u;
        }
    }
}

static void gpso_materialize(p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_host_gpso_t *hg, uint32_t fence_slot) {
    vk_pipe_compile_job_t job;
    (void)bs_mem_copy(m->mem, &job, sizeof(job), &hg->tpl, sizeof(job));
    job.fence_slot = fence_slot;
    job.cache_only = 0u;
    gpso_prepare_stages(m, &job, &hg->vs_spec, &hg->fs_spec, 0);

    uint64_t frame_n = pso_frame_n(m);
    uint64_t pk_lo = 0ull, pk_hi = 0ull;
    int can_share = (!pso_is_obj_mesh(&job) && !job.is_mesh && job.vs_lib_slot != 0u);
    if (can_share) {
        pk_lo = BS_HASH_FNV64_SEED;
        pk_hi = 0x4750534F53484152ull;
        bs_hash128_u64(&pk_lo, &pk_hi, ((uint64_t)job.vs_lib_slot << 32) | (uint64_t)job.vs_lib_gen);
        bs_hash128_u64(&pk_lo, &pk_hi, ((uint64_t)job.fs_lib_slot << 32) | (uint64_t)job.fs_lib_gen);
        bs_hash128_u64(&pk_lo, &pk_hi, ((uint64_t)job.color_format << 32) | (uint64_t)job.color_write_mask);
        bs_hash128_u64(&pk_lo, &pk_hi, ((uint64_t)job.blend_enable << 32) | (uint64_t)job.blend_factors);
        bs_hash128_u64(&pk_lo, &pk_hi, ((uint64_t)job.sample_count << 32) | (uint64_t)job.extra_color_count);
        bs_hash128_u64(&pk_lo, &pk_hi, (uint64_t)job.pso_flags);
        if (job.extra_color_count > 0u) {
            uint32_t ec = (job.extra_color_count < BS_CORE_MAX_COLOR_ATTS) ? job.extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
            bs_hash128_bytes(&pk_lo, &pk_hi, job.extra_color_formats, (size_t)ec * sizeof(uint32_t));
            bs_hash128_bytes(&pk_lo, &pk_hi, job.extra_blend_enable,  (size_t)ec * sizeof(uint32_t));
            bs_hash128_bytes(&pk_lo, &pk_hi, job.extra_blend_factors, (size_t)ec * sizeof(uint32_t));
            bs_hash128_bytes(&pk_lo, &pk_hi, job.extra_write_mask,    (size_t)ec * sizeof(uint32_t));
        }
        bs_hash128_bytes(&pk_lo, &pk_hi, &job.vtx_layout, sizeof(job.vtx_layout));
        uint32_t ps = 0u, pg = 0u;
        uint64_t pt = 0ull;
        if (p_vk_slot_lru_try_share(m->lru, pk_lo, pk_hi, vgpso_id, frame_n, &ps, &pg, &pt)) {
            hg->phys_slot         = ps;
            hg->phys_gen          = pg;
            hg->lru_frame         = frame_n;
            hg->lru_tick          = pt;
            hg->tpl.vs_lib_slot   = job.vs_lib_slot;
            hg->tpl.vs_lib_gen    = job.vs_lib_gen;
            hg->tpl.mesh_lib_slot = job.mesh_lib_slot;
            hg->tpl.mesh_lib_gen  = job.mesh_lib_gen;
            hg->tpl.fs_lib_slot   = job.fs_lib_slot;
            hg->tpl.fs_lib_gen    = job.fs_lib_gen;
            p_vk_shader_sched_signal_fence(m->deps.comp, fence_slot);
            return;
        }
    }

    uint32_t slot = 0u, gen = 0u;
    uint64_t tick = 0ull;
    if (!p_vk_slot_lru_alloc_or_evict(m->lru, vgpso_id, can_share, pk_lo, pk_hi, frame_n,
                                    gpso_on_phys_evict, m, &slot, &gen, &tick)) {
        p_vk_shader_sched_signal_fence(m->deps.comp, fence_slot);
        return;
    }
    if (gen > 1u) pso_mrt_var_prune_slot(m, slot, gen, 0);
    hg->phys_slot = slot;
    hg->phys_gen  = gen;
    hg->lru_frame = frame_n;
    hg->lru_tick  = tick;

    job.pso_slot = slot;
    job.pso_gen  = gen;
    if (pso_ensure_phys_meta(m, slot)) {
        vk_rpso_phys_meta_t *pm = &m->phys_meta[slot];
        (void)bs_mem_copy(m->mem, &pm->vs_spec, sizeof(pm->vs_spec), &hg->vs_spec, sizeof(hg->vs_spec));
        (void)bs_mem_copy(m->mem, &pm->fs_spec, sizeof(pm->fs_spec), &hg->fs_spec, sizeof(hg->fs_spec));
        pm->opaque_full      = hg->opaque_full;
        pm->has_side_effects = hg->has_side_effects;
        pm->uses_draw_id     = hg->uses_draw_id;
        if (pso_windowed(m) && !m->deps.no_standin && !hg->has_side_effects) {
            int loc0_unused = (job.color_format == 0xFFFFFFFFu) ? 1 : 0;
            int depth_only  = (loc0_unused && job.extra_color_count == 0u) ? 1 : 0;
            pm->standin_slot = p_vk_util_pipes_get_standin(m->cache, loc0_unused ? 0u : job.color_format,
                depth_only ? 0u : job.extra_color_count,
                job.extra_color_formats, job.sample_count, (uint32_t)depth_only,
                (pso_is_obj_mesh(&job) || job.is_mesh) ? 1u : 0u, &pm->standin_gen);
        } else {
            pm->standin_slot = 0u;
            pm->standin_gen  = 0u;
        }
    }
    hg->tpl.vs_lib_slot   = job.vs_lib_slot;
    hg->tpl.vs_lib_gen    = job.vs_lib_gen;
    hg->tpl.mesh_lib_slot = job.mesh_lib_slot;
    hg->tpl.mesh_lib_gen  = job.mesh_lib_gen;
    hg->tpl.fs_lib_slot   = job.fs_lib_slot;
    hg->tpl.fs_lib_gen    = job.fs_lib_gen;
    if (p_vk_shader_sched_submit_pipe_job(m->deps.comp, &job) != BS_FORGE_OK) {
        p_vk_shader_sched_signal_fence(m->deps.comp, fence_slot);
    }
}

static void gpso_precompile_ir(p_vk_gfx_pipes_t *m, const vk_host_gpso_t *hg, uint32_t fence_slot) {
    uint32_t req_mod = hg->tpl.is_mesh ? hg->tpl.mesh_mod_id : hg->tpl.vs_mod_id;
    if (!p_vk_shader_sched_shader_words(m->deps.comp, req_mod, NULL)) {
        p_vk_shader_sched_signal_fence(m->deps.comp, fence_slot);
        return;
    }
    vk_pipe_compile_job_t job;
    (void)bs_mem_copy(m->mem, &job, sizeof(job), &hg->tpl, sizeof(job));
    job.pso_slot   = 0u;
    job.pso_gen    = 0u;
    job.fence_slot = fence_slot;
    job.cache_only = 1u;
    gpso_prepare_stages(m, &job, NULL, NULL, 1);
    if (p_vk_shader_sched_submit_pipe_job(m->deps.comp, &job) != BS_FORGE_OK) {
        p_vk_shader_sched_signal_fence(m->deps.comp, fence_slot);
    }
}

/* ---------------- Graphics PSO Creation, Ensure & Destroy ---------------- */

static void gpso_log_capture(p_vk_gfx_pipes_t *m, uint32_t vid, const vk_host_gpso_t *hg) {
    if (!m || !m->deps.on_pipeline_log || !hg) return;
    const vk_pipe_compile_job_t *tpl = &hg->tpl;
    char line[512];
    snprintf(line, sizeof(line),
             "PIPE vid=%u vs=%u fs=%u fmt=%u blend=0x%x bf=0x%x wm=0x%x dtest=%u dwr=%u dop=%u "
             "cull=%u ff=%u dyn=0x%llx svp=%u st=%u sref_st=%u(%u/%u) "
             "sf=(f=%u df=%u p=%u c=%u rm=0x%x wm=0x%x) sb=(f=%u df=%u p=%u c=%u rm=0x%x wm=0x%x)",
             vid, tpl->vs_mod_id, tpl->fs_mod_id, tpl->color_format,
             tpl->blend_enable, tpl->blend_factors, tpl->color_write_mask,
             hg->depth_test, hg->depth_write, hg->depth_op,
             hg->cull_mode, hg->front_face, (unsigned long long)hg->dyn_state_mask, tpl->static_vp_sign,
             hg->has_stencil, hg->has_static_stencil_ref, hg->stencil_ref_front, hg->stencil_ref_back,
             hg->stencil_ds_desc.front.fail_op, hg->stencil_ds_desc.front.depth_fail_op,
             hg->stencil_ds_desc.front.pass_op, hg->stencil_ds_desc.front.compare_func,
             hg->stencil_ds_desc.front.read_mask, hg->stencil_ds_desc.front.write_mask,
             hg->stencil_ds_desc.back.fail_op, hg->stencil_ds_desc.back.depth_fail_op,
             hg->stencil_ds_desc.back.pass_op, hg->stencil_ds_desc.back.compare_func,
             hg->stencil_ds_desc.back.read_mask, hg->stencil_ds_desc.back.write_mask);
    m->deps.on_pipeline_log(m->deps.cb_ctx, line);
}

static void gpso_populate_vp_sc(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg,
                                const vk_wire_gfx_pipe_desc_t *d, uint64_t dyn) {
    uint32_t vc = d->vp_count ? d->vp_count : (d->has_vp ? 1u : 0u);
    if (vc > BS_CORE_MAX_VIEWPORTS) vc = BS_CORE_MAX_VIEWPORTS;
    if (!(dyn & VK_WIRE_DYN_VP_WITH_COUNT)) hg->vp_count = (uint8_t)vc;
    if (d->has_vp && !(dyn & VK_WIRE_DYN_VIEWPORT)) {
        hg->has_static_vp = 1u;
        hg->vp_count      = (uint8_t)(vc ? vc : 1u);
        hg->vps[0]        = (bs_core_viewport_t){ d->vp_x, d->vp_y, d->vp_w, d->vp_h, d->vp_min_z, d->vp_max_z };
        for (uint32_t i = 1u; i < hg->vp_count; i++) {
            const vk_wire_vp_t *ev = &d->extra_vps[i - 1u];
            hg->vps[i] = (bs_core_viewport_t){ ev->x, ev->y, ev->w, ev->h, ev->min_z, ev->max_z };
        }
        p_vk_gfx_pipes_note_viewport_sign(m, (d->vp_h < 0.0f) ? 1u : 0u);
    }
    uint32_t sc = d->sc_count ? d->sc_count : (d->has_sc ? 1u : 0u);
    if (sc > BS_CORE_MAX_VIEWPORTS) sc = BS_CORE_MAX_VIEWPORTS;
    if (!(dyn & VK_WIRE_DYN_SC_WITH_COUNT)) hg->sc_count = (uint8_t)sc;
    if (d->has_sc && !(dyn & VK_WIRE_DYN_SCISSOR)) {
        hg->has_static_sc = 1u;
        hg->sc_count      = (uint8_t)(sc ? sc : 1u);
        vk_clip_signed_scissor(d->sc_x, d->sc_y, d->sc_w, d->sc_h,
                               &hg->scs[0].x, &hg->scs[0].y, &hg->scs[0].w, &hg->scs[0].h);
        for (uint32_t i = 1u; i < hg->sc_count; i++) {
            const vk_wire_sc_t *es = &d->extra_scs[i - 1u];
            vk_clip_signed_scissor(es->x, es->y, es->w, es->h,
                                   &hg->scs[i].x, &hg->scs[i].y, &hg->scs[i].w, &hg->scs[i].h);
        }
    }
}

static void gpso_populate_static_state(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg, const vk_wire_gfx_pipe_desc_t *d) {
    uint64_t dyn = d->dyn_state_mask;
    hg->dyn_state_mask = dyn;
    hg->cull_mode  = d->has_raster ? vk_map_cull_to_core(d->cull_mode) : BS_CORE_CULL_NONE;
    hg->front_face = (d->has_raster && d->front_face == 0u) ? BS_CORE_WINDING_CCW : BS_CORE_WINDING_CW;
    hg->prim_type           = vk_map_topology_to_core(d->topology);
    hg->vk_topo             = (uint8_t)(d->topology & 0xFFu);
    hg->prim_restart_enable = d->prim_restart_enable ? 1u : 0u;
    hg->line_width = 1.0f;
    hg->sample_locs_enable = d->sample_locs_enable ? 1u : 0u;
    hg->sample_locs_count  = (d->sample_locs_count <= 8u) ? d->sample_locs_count : 8u;
    if (hg->sample_locs_count > 0u) {
        bs_mem_copy(m->mem, hg->sample_locs, sizeof(hg->sample_locs),
                    d->sample_locs, (uint64_t)hg->sample_locs_count * sizeof(bs_core_sample_pos_t));
    }
    if (d->has_raster) {
        hg->depth_clip_clamp = d->has_depth_clip_state
            ? (d->depth_clip_enable ? 0u : 1u)
            : (d->depth_clamp_enable ? 1u : 0u);
        hg->fill_mode_lines  = (d->polygon_mode == 1u) ? 1u : 0u;
        hg->depth_bias_en    = d->depth_bias_enable ? 1u : 0u;
        hg->raster_discard   = (d->rasterizer_discard_enable && !(dyn & VK_WIRE_DYN_RASTER_DISCARD)) ? 1u : 0u;
        hg->line_width       = d->line_width;
        hg->line_raster_mode = (uint8_t)(d->line_raster_mode & 0xFFu);
        if ((d->depth_bias_enable || (dyn & VK_WIRE_DYN_DEPTH_BIAS_ENABLE)) &&
            !(dyn & VK_WIRE_DYN_DEPTH_BIAS)) {
            hg->has_static_depth_bias = 1u;
            hg->depth_bias_const      = d->depth_bias_const;
            hg->depth_bias_slope      = d->depth_bias_slope;
            hg->depth_bias_clamp      = d->depth_bias_clamp;
        }
    }
    hg->vb_dyn_stride = (dyn & VK_WIRE_DYN_VTX_INPUT_STRIDE) ? 1u : 0u;
    if (dyn & VK_WIRE_DYN_STENCIL_CMP_MASK) hg->stencil_dyn_mask |= 1u;
    if (dyn & VK_WIRE_DYN_STENCIL_WR_MASK)  hg->stencil_dyn_mask |= 2u;
    if (d->has_blend && !(dyn & VK_WIRE_DYN_BLEND_CONSTANTS)) {
        hg->has_static_blend_const = 1u;
        bs_mem_copy(m->mem, hg->blend_const, sizeof(hg->blend_const), d->blend_constants, sizeof(hg->blend_const));
    }
    gpso_populate_vp_sc(m, hg, d, dyn);
    if (d->has_ds) {
        hg->depth_test  = d->depth_test_enable ? 1u : 0u;
        hg->depth_write = d->depth_write_enable ? 1u : 0u;
        uint32_t op = d->depth_compare_op & 7u;
        if (d->rp_id == 0u && !d->has_dyn_ren && d->depth_test_enable && op == 0u) op = 3u;
        hg->depth_op        = (uint8_t)op;
        hg->depth_bounds_en = d->depth_bounds_test_enable ? 1u : 0u;
        if (!(dyn & VK_WIRE_DYN_DEPTH_BOUNDS)) {
            hg->has_static_depth_bounds = 1u;
            hg->depth_bounds_min        = d->min_depth_bounds;
            hg->depth_bounds_max        = d->max_depth_bounds;
        }
        if (d->stencil_test_enable || (dyn & VK_WIRE_DYN_STENCIL_TEST_ENABLE)) {
            hg->has_stencil = d->stencil_test_enable ? 1u : 0u;
            if (!(dyn & VK_WIRE_DYN_STENCIL_REF)) {
                hg->has_static_stencil_ref = 1u;
                hg->stencil_ref_front      = (uint8_t)(d->stencil_front.reference & 0xFFu);
                hg->stencil_ref_back       = (uint8_t)(d->stencil_back.reference & 0xFFu);
            }
            vk_create_ds_stencil_pkt_t dsp;
            bs_mem_zero(m->mem, &dsp, sizeof(dsp));
            dsp.depth_compare_func  = hg->depth_test ? hg->depth_op : 7u;
            dsp.depth_write_enable  = (hg->depth_test && hg->depth_write) ? 1u : 0u;
            dsp.stencil_enable      = d->stencil_test_enable ? 1u : 0u;
            dsp.front.fail_op       = d->stencil_front.fail_op & 7u;
            dsp.front.depth_fail_op = d->stencil_front.depth_fail_op & 7u;
            dsp.front.pass_op       = d->stencil_front.pass_op & 7u;
            dsp.front.compare_func  = d->stencil_front.compare_op & 7u;
            dsp.front.read_mask     = d->stencil_front.compare_mask;
            dsp.front.write_mask    = d->stencil_front.write_mask;
            dsp.back.fail_op        = d->stencil_back.fail_op & 7u;
            dsp.back.depth_fail_op  = d->stencil_back.depth_fail_op & 7u;
            dsp.back.pass_op        = d->stencil_back.pass_op & 7u;
            dsp.back.compare_func   = d->stencil_back.compare_op & 7u;
            dsp.back.read_mask      = d->stencil_back.compare_mask;
            dsp.back.write_mask     = d->stencil_back.write_mask;
            uint32_t sslot = 0u, sgen = 0u;
            p_vk_gfx_pipes_alloc_static_stencil_ds(m, &dsp, 0u, 0u, &sslot, &sgen);
            hg->stencil_ds_desc = dsp;
            hg->stencil_ds_slot = sslot;
            hg->stencil_ds_gen  = sgen;
        }
    }
}

static void gpso_copy_entry_names(bs_mem_t *mem, const p_vk_renderpass_t *rp, vk_host_gpso_t *hg,
                                  vk_pipe_compile_job_t *tpl, const vk_wire_gfx_pipe_desc_t *d) {
    bs_mem_copy(mem, tpl->vs_entry_name,   sizeof(tpl->vs_entry_name),   d->vs_entry_name,   sizeof(d->vs_entry_name));
    bs_mem_copy(mem, tpl->fs_entry_name,   sizeof(tpl->fs_entry_name),   d->fs_entry_name,   sizeof(d->fs_entry_name));
    bs_mem_copy(mem, tpl->tcs_entry_name,  sizeof(tpl->tcs_entry_name),  d->tcs_entry_name,  sizeof(d->tcs_entry_name));
    bs_mem_copy(mem, tpl->tes_entry_name,  sizeof(tpl->tes_entry_name),  d->tes_entry_name,  sizeof(d->tes_entry_name));
    bs_mem_copy(mem, tpl->task_entry_name, sizeof(tpl->task_entry_name), d->task_entry_name, sizeof(d->task_entry_name));
    bs_mem_copy(mem, tpl->mesh_entry_name, sizeof(tpl->mesh_entry_name), d->mesh_entry_name, sizeof(d->mesh_entry_name));
    bs_mem_copy(mem, tpl->gs_entry_name,   sizeof(tpl->gs_entry_name),   d->gs_entry_name,   sizeof(d->gs_entry_name));
    tpl->vs_entry_name[63] = '\0';   tpl->fs_entry_name[63] = '\0';
    tpl->tcs_entry_name[63] = '\0';  tpl->tes_entry_name[63] = '\0';
    tpl->task_entry_name[63] = '\0'; tpl->mesh_entry_name[63] = '\0';
    tpl->gs_entry_name[63] = '\0';
    tpl->vs_robust_flags   = d->vs_robust_flags;   tpl->fs_robust_flags   = d->fs_robust_flags;
    tpl->tcs_robust_flags  = d->tcs_robust_flags;  tpl->tes_robust_flags  = d->tes_robust_flags;
    tpl->task_robust_flags = d->task_robust_flags; tpl->mesh_robust_flags = d->mesh_robust_flags;
    tpl->gs_robust_flags   = d->gs_robust_flags;
    tpl->sample_shading       = d->sample_shading;
    tpl->sample_mask_kill     = d->sample_mask_kill;
    tpl->rasterization_stream = d->rasterization_stream;
    tpl->logic_op_enable      = d->logic_op_enable; tpl->logic_op = d->logic_op & 15u;
    tpl->multiview            = (d->view_mask != 0u || p_vk_renderpass_get_subpass_view_mask(rp, d->rp_id, d->subpass) != 0u) ? 1u : 0u;
    hg->robust_vtx         = ((d->vs_robust_flags & VK_WIRE_ROBUST_VTX) != 0u) ? 1u : 0u;
}

static void gpso_init_mesh_tpg(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg, const vk_wire_gfx_pipe_desc_t *d) {
    uint32_t wg_t[3] = { 32u, 1u, 1u }, wg_m[3] = { 32u, 1u, 1u };
    uint32_t twc = 0u, mwc = 0u;
    const uint32_t *tw = p_vk_shader_sched_shader_words(m->deps.comp, d->task_mod_id, &twc);
    const uint32_t *mw = p_vk_shader_sched_shader_words(m->deps.comp, d->mesh_mod_id, &mwc);
    if (tw && twc > 0u) {
        p_vk_kit_spirv_spv_get_local_size_entry(tw, twc, BS_SMELTER_STAGE_TASK, hg->tpl.task_entry_name, hg->tpl.task_specs, hg->tpl.task_spec_count, wg_t);
    }
    if (mw && mwc > 0u) {
        p_vk_kit_spirv_spv_get_local_size_entry(mw, mwc, BS_SMELTER_STAGE_MESH, hg->tpl.mesh_entry_name, hg->tpl.mesh_specs, hg->tpl.mesh_spec_count, wg_m);
    }
    for (uint32_t d_i = 0u; d_i < 3u; d_i++) {
        hg->mesh_obj_tpg[d_i]  = (uint16_t)(wg_t[d_i] ? wg_t[d_i] : 1u);
        hg->mesh_mesh_tpg[d_i] = (uint16_t)(wg_m[d_i] ? wg_m[d_i] : 1u);
    }
}

static uint32_t gpso_populate_vtx_layout(vk_host_gpso_t *hg, vk_pipe_compile_job_t *tpl,
                                         const vk_wire_gfx_pipe_desc_t *d) {
    uint32_t nb = (d->vtx_bind_count <= P_VK_BIND_MAX_PULL_BINDS) ? d->vtx_bind_count : P_VK_BIND_MAX_PULL_BINDS;
    if (nb > 0u) {
        tpl->vtx_layout.stride = d->vtx_binds[0].stride;
        tpl->vk_vtx.bind_count = nb;
        for (uint32_t b = 0u; b < nb; b++) {
            uint32_t bi = d->vtx_binds[b].binding;
            if (bi < P_VK_BIND_MAX_PULL_BINDS) {
                tpl->vk_vtx.binds[bi].stride        = d->vtx_binds[b].stride;
                tpl->vk_vtx.binds[bi].step_function = (d->vtx_binds[b].input_rate == 1u) ? 2u : 1u;
                tpl->vk_vtx.binds[bi].divisor       = d->vtx_binds[b].divisor;
                hg->vb_strides[bi]                  = d->vtx_binds[b].stride;
                if (bi + 1u > tpl->vk_vtx.bind_count) tpl->vk_vtx.bind_count = bi + 1u;
            }
        }
    }
    if (hg->vb_dyn_stride) tpl->vk_vtx.dyn_stride_mask = 0xFFFFu;
    uint32_t na_in  = d->vtx_attr_count;
    uint32_t na_leg = (na_in < P_VK_BIND_MAX_ATTRS) ? na_in : P_VK_BIND_MAX_ATTRS;
    uint32_t na_vk  = (na_in < P_VK_BIND_MAX_PULL_ATTRS) ? na_in : P_VK_BIND_MAX_PULL_ATTRS;
    tpl->vtx_layout.attr_count = na_leg;
    tpl->vk_vtx.attr_count     = na_vk;
    for (uint32_t k = 0u; k < na_vk; k++) {
        const vk_wire_vtx_attr_t *ad = &d->vtx_attrs[k];
        if (k < na_leg) {
            tpl->vtx_layout.attrs[k].location = ad->location;
            tpl->vtx_layout.attrs[k].offset   = ad->offset;
            tpl->vtx_layout.attrs[k].format   = vk_map_vtx_fmt_legacy(ad->vk_format);
        }
        tpl->vk_vtx.attrs[k].location   = (uint16_t)ad->location;
        tpl->vk_vtx.attrs[k].binding    = (uint16_t)ad->binding;
        tpl->vk_vtx.attrs[k].mtl_format = vk_map_vtx_fmt_to_mtl(ad->vk_format);
        tpl->vk_vtx.attrs[k].offset     = ad->offset;
    }
    return na_vk;
}

static void gpso_populate_synth_vs(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg, vk_pipe_compile_job_t *tpl,
                                   const vk_wire_gfx_pipe_desc_t *d) {
    int is_tri = (d->topology == 3u || d->topology == 4u || d->topology == 5u) ? 1 : 0;
    if (d->has_raster && d->polygon_mode == 2u && is_tri) {
        tpl->is_gs = 1u; tpl->synth_vs_mode = P_VK_KIT_SPIRV_SYNTH_VS_POLY_POINT; tpl->synth_vs_topo = 0u;
        hg->is_tess = 2u; hg->patch_cp = 3u; hg->tess_obj_tpg = 3u; hg->gs_out_topo = 2u;
        return;
    }
    if (d->vs_mod_id == 0u) return;
    int wl_line = (d->topology == 1u || d->topology == 2u) ? 1 : 0;
    int wl_poly = (d->has_raster && d->polygon_mode == 1u && is_tri) ? 1 : 0;
    if ((wl_line || wl_poly) &&
        (((d->dyn_state_mask & VK_WIRE_DYN_LINE_WIDTH) != 0u) ||
         (d->has_raster && d->line_width > 1.0f))) {
        uint8_t st = wl_line ? 1u : 0u, iv = wl_line ? 2u : 3u;
        tpl->is_gs = 1u; tpl->synth_vs_mode = P_VK_KIT_SPIRV_SYNTH_VS_WIDE_LINE; tpl->synth_vs_topo = st;
        hg->is_tess = 2u; hg->patch_cp = iv; hg->tess_obj_tpg = iv; hg->gs_out_topo = 0u;
        hg->wide_line = wl_line ? 1u : 2u;
        if (wl_poly) hg->fill_mode_lines = 0u;
        return;
    }
    vk_shader_meta_t vs_m;
    if (p_vk_shader_sched_get_shader_meta(m->deps.comp, d->vs_mod_id, &vs_m) &&
        (vs_m.uses_cull_dist || vs_m.has_xfb)) {
        uint8_t st = (d->topology == 0u) ? 2u
                   : ((d->topology == 1u || d->topology == 2u ||
                       d->topology == 6u || d->topology == 7u) ? 1u : 0u);
        uint8_t iv = (st == 2u) ? 1u : ((st == 1u) ? 2u : 3u);
        tpl->is_gs = 1u; tpl->synth_vs_mode = P_VK_KIT_SPIRV_SYNTH_VS_PASSTHROUGH; tpl->synth_vs_topo = st;
        hg->is_tess = 2u; hg->patch_cp = iv; hg->tess_obj_tpg = iv; hg->gs_out_topo = st;
    }
}

static void gpso_populate_stage_ext(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg, vk_pipe_compile_job_t *tpl,
                                    const vk_wire_gfx_pipe_desc_t *d) {
    uint8_t poly_pt = (d->has_raster && d->polygon_mode == 2u) ? 1u : 0u;
    tpl->poly_point = poly_pt;
    if (d->tes_mod_id != 0u) {
        tpl->is_tess        = 1u;
        tpl->tcs_mod_id     = d->tcs_mod_id;
        tpl->tes_mod_id     = d->tes_mod_id;
        tpl->tcs_spec_count = (d->tcs_spec_count <= P_VK_BIND_MAX_SPECS) ? d->tcs_spec_count : P_VK_BIND_MAX_SPECS;
        tpl->tes_spec_count = (d->tes_spec_count <= P_VK_BIND_MAX_SPECS) ? d->tes_spec_count : P_VK_BIND_MAX_SPECS;
        bs_mem_copy(m->mem, tpl->tcs_specs, sizeof(tpl->tcs_specs), d->tcs_specs, sizeof(tpl->tcs_specs));
        bs_mem_copy(m->mem, tpl->tes_specs, sizeof(tpl->tes_specs), d->tes_specs, sizeof(tpl->tes_specs));
        uint32_t in_cp = d->patch_control_points ? d->patch_control_points : 3u;
        if (in_cp > 32u) in_cp = 32u;
        tpl->patch_control_points = in_cp;
        tpl->tess_domain_origin   = d->tess_domain_origin;
        uint32_t out_cp = in_cp, swc[2] = { 0u, 0u };
        const uint32_t *sw[2] = { NULL, NULL };
        uint32_t scan_mids[2] = { d->tcs_mod_id, d->tes_mod_id };
        for (int sm = 0; sm < 2; sm++) {
            sw[sm] = p_vk_shader_sched_shader_words(m->deps.comp, scan_mids[sm], &swc[sm]);
            uint32_t ov = p_vk_kit_spirv_spv_get_tess_output_vertices(sw[sm], swc[sm]);
            if (ov > 0u) out_cp = ov;
        }
        if (out_cp > 32u) out_cp = 32u;
        uint32_t otpg = (in_cp > out_cp) ? in_cp : out_cp;
        uint32_t tot = p_vk_kit_spirv_spv_get_tess_out_topo(sw[0], swc[0], sw[1], swc[1]);
        hg->is_tess      = 1u;
        hg->patch_cp     = (uint8_t)in_cp;
        hg->tess_obj_tpg = (uint8_t)(otpg ? otpg : 1u);
        hg->tess_obj_z   = 1u;
        hg->gs_out_topo  = (poly_pt && tot == 0u) ? 2u : (uint8_t)(tot & 3u);
        if (d->gs_mod_id != 0u) {
            tpl->gs_mod_id     = d->gs_mod_id;
            tpl->gs_spec_count = (d->gs_spec_count <= P_VK_BIND_MAX_SPECS) ? d->gs_spec_count : P_VK_BIND_MAX_SPECS;
            bs_mem_copy(m->mem, tpl->gs_specs, sizeof(tpl->gs_specs), d->gs_specs, sizeof(tpl->gs_specs));
            uint32_t gwc = 0u, in_v = 3u, out_t = 0u;
            const uint32_t *gw = p_vk_shader_sched_shader_words(m->deps.comp, d->gs_mod_id, &gwc);
            p_vk_kit_spirv_spv_get_gs_meta(gw, gwc, &in_v, &out_t);
            hg->is_tess     = 3u;
            hg->gs_out_topo = (poly_pt && out_t == 0u) ? 2u : (uint8_t)(out_t & 3u);
            hg->tess_obj_z  = (uint8_t)p_vk_kit_spirv_spv_get_tess_gs_obj_z(gw, gwc);
        }
    } else if (d->gs_mod_id != 0u) {
        tpl->is_gs         = 1u;
        tpl->gs_mod_id     = d->gs_mod_id;
        tpl->gs_spec_count = (d->gs_spec_count <= P_VK_BIND_MAX_SPECS) ? d->gs_spec_count : P_VK_BIND_MAX_SPECS;
        bs_mem_copy(m->mem, tpl->gs_specs, sizeof(tpl->gs_specs), d->gs_specs, sizeof(tpl->gs_specs));
        uint32_t gwc = 0u, in_v = 3u, out_t = 0u;
        const uint32_t *gw = p_vk_shader_sched_shader_words(m->deps.comp, d->gs_mod_id, &gwc);
        p_vk_kit_spirv_spv_get_gs_meta(gw, gwc, &in_v, &out_t);
        hg->is_tess      = 2u;
        hg->patch_cp     = (uint8_t)(in_v ? in_v : 3u);
        hg->tess_obj_tpg = hg->patch_cp;
        hg->gs_out_topo  = (poly_pt && out_t == 0u) ? 2u : (uint8_t)(out_t & 3u);
    } else if (d->mesh_mod_id != 0u) {
        tpl->is_mesh         = 1u;
        tpl->task_mod_id     = d->task_mod_id;
        tpl->mesh_mod_id     = d->mesh_mod_id;
        tpl->task_spec_count = (d->task_spec_count <= P_VK_BIND_MAX_SPECS) ? d->task_spec_count : P_VK_BIND_MAX_SPECS;
        tpl->mesh_spec_count = (d->mesh_spec_count <= P_VK_BIND_MAX_SPECS) ? d->mesh_spec_count : P_VK_BIND_MAX_SPECS;
        bs_mem_copy(m->mem, tpl->task_specs, sizeof(tpl->task_specs), d->task_specs, sizeof(tpl->task_specs));
        bs_mem_copy(m->mem, tpl->mesh_specs, sizeof(tpl->mesh_specs), d->mesh_specs, sizeof(tpl->mesh_specs));
        uint32_t mwc = 0u, out_t = 0u;
        const uint32_t *mw = p_vk_shader_sched_shader_words(m->deps.comp, d->mesh_mod_id, &mwc);
        p_vk_kit_spirv_spv_get_gs_meta(mw, mwc, NULL, &out_t);
        hg->is_mesh     = 1u;
        hg->gs_out_topo = (poly_pt && out_t == 0u) ? 2u : (uint8_t)(out_t & 3u);
        gpso_init_mesh_tpg(m, hg, d);
    } else {
        gpso_populate_synth_vs(m, hg, tpl, d);
    }
}

static void gpso_populate_template(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg, const vk_wire_gfx_pipe_desc_t *d,
                                   uint32_t *out_c0_blend_en, uint32_t *out_c0_wmask_raw, uint32_t *out_na_vk) {
    vk_pipe_compile_job_t *tpl = &hg->tpl;
    bs_mem_zero(m->mem, tpl, sizeof(*tpl));
    gpso_copy_entry_names(m->mem, m->deps.rp, hg, tpl, d);
    if (hg->has_static_vp) {
        tpl->static_vp_sign    = (hg->vps[0].h < 0.0f) ? 2u : 1u;
        tpl->vtx_layout.flip_y = (hg->vps[0].h < 0.0f) ? 0u : 1u;
    } else {
        tpl->vtx_layout.flip_y = (m->seen_neg_vp && !m->seen_pos_vp) ? 0u : 1u;
    }
    tpl->vs_mod_id     = d->vs_mod_id;
    tpl->fs_mod_id     = d->fs_mod_id;
    tpl->vs_spec_count = (d->vs_spec_count <= P_VK_BIND_MAX_SPECS) ? d->vs_spec_count : P_VK_BIND_MAX_SPECS;
    tpl->fs_spec_count = (d->fs_spec_count <= P_VK_BIND_MAX_SPECS) ? d->fs_spec_count : P_VK_BIND_MAX_SPECS;
    bs_mem_copy(m->mem, tpl->vs_specs, sizeof(tpl->vs_specs), d->vs_specs, sizeof(tpl->vs_specs));
    bs_mem_copy(m->mem, tpl->fs_specs, sizeof(tpl->fs_specs), d->fs_specs, sizeof(tpl->fs_specs));
    gpso_populate_stage_ext(m, hg, tpl, d);
    tpl->sample_count     = d->sample_count ? d->sample_count : 1u;
    tpl->color_format     = BS_CORE_FMT_BGRA8_UNORM;
    tpl->color_write_mask = vk_map_color_write_mask(0xFu);
    tpl->raster_discard   = hg->raster_discard;
    tpl->pso_flags = (d->alpha_to_coverage_enable ? BS_CORE_PSO_FLAG_ALPHA_TO_COVERAGE : 0u) |
                     (d->alpha_to_one_enable ? BS_CORE_PSO_FLAG_ALPHA_TO_ONE : 0u) |
                     ((!pso_is_obj_mesh(tpl) && !tpl->is_mesh) ? vk_map_topology_to_pso_flag(d->topology) : 0u);

    uint32_t c0_blend_en = 0u, c0_wmask_raw = 0xFu;
    if (p_vk_renderpass_get_subpass_fusion(m->deps.rp, d->rp_id, d->subpass,
                                           &tpl->color_format,
                                           tpl->extra_color_formats,
                                           &tpl->extra_color_count,
                                           tpl->subpass_color_out_slot,
                                           tpl->subpass_color_in_slot)) {
        tpl->has_subpass_fusion = 1u;
        tpl->blend_enable       = 0u;
        tpl->blend_factors      = 0u;
        tpl->color_write_mask   = vk_map_color_write_mask(0u);
        c0_wmask_raw            = 0u;
        for (uint32_t ei = 0u; ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            tpl->extra_blend_enable[ei]  = 0u;
            tpl->extra_blend_factors[ei] = 0u;
            tpl->extra_write_mask[ei]    = vk_map_color_write_mask(0u);
        }
        for (uint32_t k = 0u; k < BS_CORE_MAX_COLOR_ATTS; k++) {
            int8_t p = tpl->subpass_color_out_slot[k];
            if (p < 0 || (uint32_t)p >= BS_CORE_MAX_COLOR_ATTS) continue;
            const vk_wire_blend_att_t *ba = (d->has_blend && k < d->blend_att_count) ? &d->blend_atts[k] : NULL;
            if (p == 0) {
                vk_pack_wire_blend_att(ba, &tpl->blend_enable, &tpl->blend_factors, &tpl->color_write_mask);
                c0_wmask_raw = ba ? (ba->color_write_mask & 0xFu) : 0xFu;
                c0_blend_en  = (!d->logic_op_enable && ba && ba->blend_enable) ? 1u : 0u;
                if (d->logic_op_enable) { tpl->blend_enable = 0u; tpl->blend_factors = 0u; }
            } else {
                uint32_t ei = (uint32_t)(p - 1);
                vk_pack_wire_blend_att(ba, &tpl->extra_blend_enable[ei], &tpl->extra_blend_factors[ei],
                                       &tpl->extra_write_mask[ei]);
                if (d->logic_op_enable) { tpl->extra_blend_enable[ei] = 0u; tpl->extra_blend_factors[ei] = 0u; }
            }
        }
    } else {
        if (d->has_blend && d->blend_att_count > 0u) {
            const vk_wire_blend_att_t *ba = &d->blend_atts[0];
            c0_wmask_raw = ba->color_write_mask & 0xFu;
            c0_blend_en  = (!d->logic_op_enable && ba->blend_enable) ? 1u : 0u;
            vk_pack_wire_blend_att(ba, &tpl->blend_enable, &tpl->blend_factors, &tpl->color_write_mask);
            if (d->logic_op_enable) { tpl->blend_enable = 0u; tpl->blend_factors = 0u; }
        }
        for (uint32_t ei = 0u; ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            const vk_wire_blend_att_t *eba = (d->has_blend && (ei + 1u) < d->blend_att_count)
                                           ? &d->blend_atts[ei + 1u] : NULL;
            vk_pack_wire_blend_att(eba, &tpl->extra_blend_enable[ei], &tpl->extra_blend_factors[ei],
                                   &tpl->extra_write_mask[ei]);
            if (d->logic_op_enable) { tpl->extra_blend_enable[ei] = 0u; tpl->extra_blend_factors[ei] = 0u; }
        }
        if (!p_vk_renderpass_get_subpass_color_formats(m->deps.rp, d->rp_id, d->subpass,
                                                 &tpl->color_format,
                                                 tpl->extra_color_formats,
                                                 &tpl->extra_color_count) &&
            d->has_dyn_ren) {
            if (d->dyn_color_count > 0u) {
                uint32_t f0 = d->dyn_color_formats[0];
                tpl->color_format = f0 ? vk_map_vk_fmt_to_mtl(f0) : 0xFFFFFFFFu;
                if (d->dyn_color_count > 1u) {
                    uint32_t ec = d->dyn_color_count - 1u;
                    if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
                    tpl->extra_color_count = ec;
                    for (uint32_t ei = 0u; ei < ec; ei++) {
                        uint32_t fe = d->dyn_color_formats[ei + 1u];
                        tpl->extra_color_formats[ei] = fe ? vk_map_vk_fmt_to_mtl(fe) : 0u;
                    }
                }
            } else {
                tpl->color_format = 0xFFFFFFFFu;
            }
        }
    }
    while (tpl->extra_color_count > 0u &&
           tpl->extra_color_formats[tpl->extra_color_count - 1u] == 0u) {
        tpl->extra_color_count--;
    }

    uint32_t na_vk = gpso_populate_vtx_layout(hg, tpl, d);

    hg->pl_id = d->pl_id;
    (void)p_vk_descriptors_get_pl_bind_map(m->deps.desc, d->pl_id,
                                      &tpl->argbuf_set_mask,
                                      tpl->bind_map, P_VK_BIND_MAX_BIND_MAP,
                                      &tpl->bind_map_count);
    *out_c0_blend_en  = c0_blend_en;
    *out_c0_wmask_raw = c0_wmask_raw;
    *out_na_vk        = na_vk;
}

static void gpso_populate_shader_meta(p_vk_gfx_pipes_t *m, vk_host_gpso_t *hg,
                                      const vk_wire_gfx_pipe_desc_t *d, uint32_t na_vk) {
    vk_shader_meta_t vs_m, fs_m, tcs_m, tes_m, task_m, mesh_m, gs_m;
    int has_vs_m   = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->vs_mod_id,   &vs_m);
    int has_fs_m   = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->fs_mod_id,   &fs_m);
    int has_tcs_m  = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->tcs_mod_id,  &tcs_m);
    int has_tes_m  = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->tes_mod_id,  &tes_m);
    int has_task_m = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->task_mod_id, &task_m);
    int has_mesh_m = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->mesh_mod_id, &mesh_m);
    int has_gs_m   = p_vk_shader_sched_get_shader_meta(m->deps.comp, d->gs_mod_id,   &gs_m);
    uint8_t vs_se  = has_vs_m  ? vs_m.has_side_effects  : 0u;
    uint8_t fs_se  = has_fs_m  ? fs_m.has_side_effects  : 0u;
    uint8_t tcs_se = has_tcs_m ? tcs_m.has_side_effects : 0u;
    uint8_t tes_se = has_tes_m ? tes_m.has_side_effects : 0u;
    uint8_t gs_se  = has_gs_m  ? gs_m.has_side_effects  : 0u;
    hg->has_side_effects   = (vs_se | fs_se | tcs_se | tes_se | gs_se);
    hg->fs_has_discard     = has_fs_m ? fs_m.has_discard : 1u;
    hg->vs_ndc_passthrough = has_vs_m ? vs_m.is_ndc_passthrough : 0u;
    hg->uses_draw_id       = (uint8_t)((has_vs_m ? vs_m.uses_draw_id : 0u) |
                                       (has_task_m ? task_m.uses_draw_id : 0u) |
                                       (has_mesh_m ? mesh_m.uses_draw_id : 0u));
    if (hg->uses_draw_id)   hg->tpl.pso_flags |= BS_CORE_PSO_FLAG_USES_DRAW_ID;
    if (hg->fs_has_discard) hg->tpl.pso_flags |= BS_CORE_PSO_FLAG_FS_DISCARD;
    hg->used_set_mask      = (uint8_t)((has_vs_m ? vs_m.used_set_mask : 0u) |
                                       (has_fs_m ? fs_m.used_set_mask : 0u) |
                                       (has_tcs_m ? tcs_m.used_set_mask : 0u) |
                                       (has_tes_m ? tes_m.used_set_mask : 0u) |
                                       (has_task_m ? task_m.used_set_mask : 0u) |
                                       (has_mesh_m ? mesh_m.used_set_mask : 0u) |
                                       (has_gs_m ? gs_m.used_set_mask : 0u));
    hg->is_depth_rect_copy = (has_fs_m && fs_m.is_depth_rect_copy &&
                              hg->depth_test && hg->depth_write && hg->depth_op == 7u && !hg->has_stencil &&
                              !hg->depth_bounds_en && !(hg->dyn_state_mask & VK_WIRE_DYN_DEPTH_BOUNDS_ENABLE)) ? 1u : 0u;
    if (hg->opaque_full && !hg->fs_has_discard && !hg->has_side_effects &&
        has_vs_m && has_fs_m &&
        fs_m.cc_fs_kind != 0u && vs_m.cc_vs_kind != 0u &&
        d->vtx_bind_count >= 1u && d->vtx_binds[0].binding == 0u &&
        d->vtx_binds[0].input_rate == 0u && d->vtx_binds[0].stride >= 16u &&
        d->vtx_binds[0].stride <= 256u) {
        uint8_t pfmt = 0u, ufmt = 0u, cfmt = 0u;
        uint16_t poff = 0u, uoff = 0u, coff = 0u;
        int all_b0 = 1;
        for (uint32_t k = 0u; k < na_vk; k++) {
            const vk_wire_vtx_attr_t *ad = &d->vtx_attrs[k];
            if (ad->binding != 0u) { all_b0 = 0; break; }
            if (ad->location == 0u) {
                if (ad->vk_format == 103u) pfmt = 2u;
                else if (ad->vk_format == 106u) pfmt = 3u;
                else if (ad->vk_format == 109u) pfmt = 4u;
                poff = (uint16_t)ad->offset;
            } else if (ad->location == 1u) {
                if (ad->vk_format == 103u) ufmt = 2u;
                uoff = (uint16_t)ad->offset;
            } else if (ad->location == 2u) {
                if (ad->vk_format == 37u) cfmt = 1u;
                else if (ad->vk_format == 109u) cfmt = 4u;
                coff = (uint16_t)ad->offset;
            }
        }
        if (all_b0 && pfmt != 0u && ufmt != 0u && (fs_m.cc_fs_kind == 1u || cfmt != 0u)) {
            hg->cc_fs_kind       = fs_m.cc_fs_kind;
            hg->cc_fs_set        = fs_m.cc_fs_set;
            hg->cc_fs_bnd        = fs_m.cc_fs_bnd;
            hg->cc_vs_kind       = vs_m.cc_vs_kind;
            hg->cc_vs_ubo_set    = vs_m.cc_vs_ubo_set;
            hg->cc_vs_ubo_bnd    = vs_m.cc_vs_ubo_bnd;
            hg->cc_vs_mat_cnt    = vs_m.cc_vs_mat_cnt;
            hg->cc_vs_mat_off[0] = vs_m.cc_vs_mat_off[0];
            hg->cc_vs_mat_off[1] = vs_m.cc_vs_mat_off[1];
            hg->cc_vtx_stride    = (uint16_t)d->vtx_binds[0].stride;
            hg->cc_pos_fmt       = pfmt; hg->cc_pos_off = poff;
            hg->cc_uv_fmt        = ufmt; hg->cc_uv_off  = uoff;
            hg->cc_col_fmt       = cfmt; hg->cc_col_off = coff;
        }
    }
    if (has_fs_m && fs_m.in_use) {
        hg->fs_spv_hash = fs_m.spv_hash;
        hg->pfx_filter  = fs_m.pfx_filter;
    }
    uint8_t all_op = hg->opaque_full;
    if (all_op && d->has_blend) {
        uint32_t bc = (d->blend_att_count <= VK_WIRE_MAX_COLOR_ATTS) ? d->blend_att_count : VK_WIRE_MAX_COLOR_ATTS;
        for (uint32_t bi = 1u; bi < bc; bi++) {
            if (d->blend_atts[bi].blend_enable != 0u || (d->blend_atts[bi].color_write_mask & 0xFu) != 0xFu) {
                all_op = 0u;
                break;
            }
        }
    }
    hg->opaque_all_atts = all_op;
}

static void gpso_clear_slot(p_vk_gfx_pipes_t *m, uint32_t vgpso_id) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return;
    vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid) return;
    if (hg->fs_has_discard && m->discard_pso_cnt > 0u) m->discard_pso_cnt--;
    if (hg->pfx_filter.kind != P_VK_KIT_SPIRV_FILTER_NONE && m->pfx_filter_pso_cnt > 0u) {
        m->pfx_filter_pso_cnt--;
    }
    p_vk_slot_lru_release(m->lru, hg->phys_slot, vgpso_id);
    uint32_t mids[7] = { hg->tpl.vs_mod_id, hg->tpl.fs_mod_id, hg->tpl.tcs_mod_id,
                         hg->tpl.tes_mod_id, hg->tpl.task_mod_id, hg->tpl.mesh_mod_id, hg->tpl.gs_mod_id };
    bs_mem_zero(m->mem, hg, sizeof(*hg));
    for (int k = 0; k < 7; k++) {
        p_vk_shader_sched_shader_release_ref(m->deps.comp, mids[k]);
    }
}

void p_vk_gfx_pipes_create_gpso(p_vk_gfx_pipes_t *m, uint32_t vgpso_id, uint32_t fence_slot,
                            const vk_wire_gfx_pipe_desc_t *d, uint32_t desc_bytes) {
    if (!m) return;
    if (m->deps.compile_timing) {
        bs_nibbler_fault(m->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "forge_time_create_pipe",
                         __func__, vgpso_id, 0u, BS_NIB_FMT_U32, "ms",
                         (uint32_t)p_vk_shader_sched_timing_ms());
    }
    if (!d || desc_bytes < sizeof(vk_wire_gfx_pipe_desc_t) || !gpso_ensure(m, vgpso_id)) {
        p_vk_shader_sched_signal_fence(m->deps.comp, fence_slot);
        return;
    }
    if (m->gpso_pool) (void)vk_id_pool_claim(m->gpso_pool, vgpso_id);
    if (m->host_gpsos[vgpso_id].valid) gpso_clear_slot(m, vgpso_id);
    vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    bs_mem_zero(m->mem, hg, sizeof(*hg));
    hg->valid = 1u;

    gpso_populate_static_state(m, hg, d);
    uint32_t c0_blend_en = 0u, c0_wmask_raw = 0xFu, na_vk = 0u;
    gpso_populate_template(m, hg, d, &c0_blend_en, &c0_wmask_raw, &na_vk);
    hg->opaque_full = (c0_blend_en == 0u && c0_wmask_raw == 0xFu && !d->logic_op_enable) ? 1u : 0u;
    if (__builtin_expect(m->deps.on_pipeline_log != NULL, 0)) {
        gpso_log_capture(m, vgpso_id, hg);
    }
    gpso_populate_shader_meta(m, hg, d, na_vk);
    if (hg->fs_has_discard) m->discard_pso_cnt++;
    if (hg->pfx_filter.kind != P_VK_KIT_SPIRV_FILTER_NONE) m->pfx_filter_pso_cnt++;

    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->vs_mod_id);
    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->fs_mod_id);
    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->tcs_mod_id);
    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->tes_mod_id);
    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->task_mod_id);
    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->mesh_mod_id);
    p_vk_shader_sched_shader_add_ref(m->deps.comp, d->gs_mod_id);

    if (p_vk_slot_lru_has_headroom(m->lru)) {
        gpso_materialize(m, vgpso_id, hg, fence_slot);
    } else {
        gpso_precompile_ir(m, hg, fence_slot);
    }
}

void p_vk_gfx_pipes_ensure_gpso(p_vk_gfx_pipes_t *m, uint32_t vgpso_id, uint32_t *out_slot, uint32_t *out_gen) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) {
        if (out_slot) *out_slot = 0u;
        if (out_gen)  *out_gen  = 0u;
        return;
    }
    vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid) {
        if (out_slot) *out_slot = 0u;
        if (out_gen)  *out_gen  = 0u;
        return;
    }
    if (hg->tpl.static_vp_sign == 0u && !pso_is_obj_mesh(&hg->tpl) &&
        m->seen_neg_vp && !m->seen_pos_vp &&
        hg->tpl.vtx_layout.flip_y != 0u) {
        if (hg->phys_slot != 0u) {
            p_vk_slot_lru_release(m->lru, hg->phys_slot, vgpso_id);
            hg->phys_slot = 0u;
            hg->phys_gen  = 0u;
        }
        hg->tpl.vtx_layout.flip_y = 0u;
    }
    if (hg->phys_slot == 0u) {
        gpso_materialize(m, vgpso_id, hg, VK_FENCE_NONE);
    } else {
        uint64_t fn = pso_frame_n(m);
        hg->lru_frame = fn;
        hg->lru_tick  = p_vk_slot_lru_touch(m->lru, hg->phys_slot, vgpso_id, fn);
    }
    uint32_t ps = hg->phys_slot;
    uint32_t pg = hg->phys_gen;
    if (__builtin_expect(p_vk_shader_sched_inflight(m->deps.comp) > 0u, 0) && ps != 0u) {
        p_vk_shader_sched_boost_pso(m->deps.comp, 0, ps);
    }
    if (out_slot) *out_slot = ps;
    if (out_gen)  *out_gen  = pg;
}

void p_vk_gfx_pipes_destroy_gpso(p_vk_gfx_pipes_t *m, uint32_t vgpso_id) {
    if (!m || vgpso_id == 0u || vgpso_id >= VK_MAX_HOST_GPSO) return;
    gpso_clear_slot(m, vgpso_id);
    if (m->gpso_pool) vk_id_pool_free(m->gpso_pool, vgpso_id);
}

/* ---------------- Read-Only Queries ---------------- */

static void gpso_fill_info_flags(const vk_host_gpso_t *hg, vk_gpso_info_t *out_info) {
    out_info->cc_vs_mat_off[0]        = hg->cc_vs_mat_off[0];
    out_info->cc_vs_mat_off[1]        = hg->cc_vs_mat_off[1];
    out_info->cc_vtx_stride           = hg->cc_vtx_stride;
    out_info->cc_pos_off              = hg->cc_pos_off;
    out_info->cc_uv_off               = hg->cc_uv_off;
    out_info->cc_col_off              = hg->cc_col_off;
    out_info->has_stencil             = hg->has_stencil;
    out_info->opaque_full             = hg->opaque_full;
    out_info->opaque_all_atts         = hg->opaque_all_atts;
    out_info->has_side_effects        = hg->has_side_effects;
    out_info->fs_has_discard          = hg->fs_has_discard;
    out_info->vs_ndc_passthrough      = hg->vs_ndc_passthrough;
    out_info->is_depth_rect_copy      = hg->is_depth_rect_copy;
    out_info->uses_draw_id            = hg->uses_draw_id;
    out_info->used_set_mask           = hg->used_set_mask;
    out_info->cc_fs_kind              = hg->cc_fs_kind;
    out_info->cc_fs_set               = hg->cc_fs_set;
    out_info->cc_fs_bnd               = hg->cc_fs_bnd;
    out_info->cc_vs_kind              = hg->cc_vs_kind;
    out_info->cc_vs_ubo_set           = hg->cc_vs_ubo_set;
    out_info->cc_vs_ubo_bnd           = hg->cc_vs_ubo_bnd;
    out_info->cc_vs_mat_cnt           = hg->cc_vs_mat_cnt;
    out_info->cc_pos_fmt              = hg->cc_pos_fmt;
    out_info->cc_uv_fmt               = hg->cc_uv_fmt;
    out_info->cc_col_fmt              = hg->cc_col_fmt;
    out_info->depth_test = hg->depth_test; out_info->depth_write = hg->depth_write; out_info->depth_op = hg->depth_op;
    out_info->depth_bounds_en = hg->depth_bounds_en; out_info->has_static_depth_bounds = hg->has_static_depth_bounds;
    out_info->depth_clip_clamp = hg->depth_clip_clamp; out_info->fill_mode_lines = hg->fill_mode_lines;
    out_info->depth_bias_en = hg->depth_bias_en; out_info->raster_discard = hg->raster_discard;
    out_info->vb_dyn_stride = hg->vb_dyn_stride; out_info->robust_vtx = hg->robust_vtx;
    out_info->stencil_dyn_mask = hg->stencil_dyn_mask; out_info->has_static_depth_bias = hg->has_static_depth_bias;
    out_info->has_static_stencil_ref = hg->has_static_stencil_ref; out_info->has_static_blend_const = hg->has_static_blend_const;
    out_info->has_static_vp = hg->has_static_vp; out_info->has_static_sc = hg->has_static_sc;
    out_info->stencil_ref_front = hg->stencil_ref_front; out_info->stencil_ref_back = hg->stencil_ref_back;
    out_info->is_tess = hg->is_tess; out_info->patch_cp = hg->patch_cp; out_info->tess_obj_tpg = hg->tess_obj_tpg;
    out_info->tess_obj_z = hg->tess_obj_z; out_info->vk_topo = hg->vk_topo; out_info->gs_out_topo = hg->gs_out_topo;
    out_info->is_mesh = hg->is_mesh; out_info->prim_restart_enable = hg->prim_restart_enable;
    out_info->line_raster_mode = hg->line_raster_mode; out_info->wide_line = hg->wide_line;
    out_info->sample_count            = (uint8_t)(hg->tpl.sample_count ? hg->tpl.sample_count : 1u);
    out_info->sample_locs_enable      = hg->sample_locs_enable;
    out_info->sample_locs_count       = hg->sample_locs_count;
    if (hg->sample_locs_count > 0u) {
        bs_mem_copy(NULL, out_info->sample_locs, sizeof(out_info->sample_locs),
                    hg->sample_locs, (uint64_t)hg->sample_locs_count * sizeof(bs_core_sample_pos_t));
    }
}

int p_vk_gfx_pipes_get_gpso_info(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_gpso_info_t *out_info) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return 0;
    const vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid) return 0;
    if (!out_info) return 1;
    bs_mem_zero(m->mem, out_info, sizeof(*out_info));
    out_info->phys_slot              = hg->phys_slot;
    out_info->phys_gen               = hg->phys_gen;
    out_info->pl_id                  = hg->pl_id;
    out_info->dyn_state_mask         = hg->dyn_state_mask;
    out_info->cull_mode              = hg->cull_mode;
    out_info->front_face             = hg->front_face;
    out_info->prim_type              = hg->prim_type;
    out_info->stencil_ds_slot        = hg->stencil_ds_slot;
    out_info->stencil_ds_gen         = hg->stencil_ds_gen;
    out_info->stencil_ds_desc        = hg->stencil_ds_desc;
    bs_mem_copy(m->mem, out_info->vb_strides, sizeof(out_info->vb_strides), hg->vb_strides, sizeof(out_info->vb_strides));
    out_info->depth_bias_const       = hg->depth_bias_const;
    out_info->depth_bias_slope       = hg->depth_bias_slope;
    out_info->depth_bias_clamp       = hg->depth_bias_clamp;
    out_info->depth_bounds_min       = hg->depth_bounds_min;
    out_info->depth_bounds_max       = hg->depth_bounds_max;
    out_info->line_width             = hg->line_width;
    bs_mem_copy(m->mem, out_info->blend_const, sizeof(out_info->blend_const), hg->blend_const, sizeof(out_info->blend_const));
    bs_mem_copy(m->mem, out_info->vps, sizeof(out_info->vps), hg->vps, sizeof(out_info->vps));
    bs_mem_copy(m->mem, out_info->scs, sizeof(out_info->scs), hg->scs, sizeof(out_info->scs));
    out_info->vp_count               = hg->vp_count;
    out_info->sc_count               = hg->sc_count;
    out_info->fs_spv_hash            = hg->fs_spv_hash;
    out_info->pfx_filter             = hg->pfx_filter;
    out_info->vs_mod_id              = hg->tpl.vs_mod_id;
    out_info->fs_mod_id              = hg->tpl.fs_mod_id;
    out_info->tcs_mod_id             = hg->tpl.tcs_mod_id;
    out_info->tes_mod_id             = hg->tpl.tes_mod_id;
    out_info->task_mod_id            = hg->tpl.task_mod_id;
    out_info->mesh_mod_id            = hg->tpl.mesh_mod_id;
    out_info->gs_mod_id              = hg->tpl.gs_mod_id;
    out_info->vs_lib_slot            = hg->tpl.vs_lib_slot;
    out_info->color_format           = hg->tpl.color_format;
    out_info->extra_color_count      = hg->tpl.extra_color_count;
    out_info->blend_enable           = hg->tpl.blend_enable;
    out_info->blend_factors          = hg->tpl.blend_factors;
    out_info->color_write_mask       = hg->tpl.color_write_mask;
    out_info->vtx_stride0            = hg->tpl.vk_vtx.binds[0].stride;
    out_info->vtx_attr_count         = hg->tpl.vk_vtx.attr_count;
    for (uint32_t ai = 0u; ai < hg->tpl.vk_vtx.attr_count && ai < 16u; ai++) {
        out_info->vtx_attr_bindings[ai] = hg->tpl.vk_vtx.attrs[ai].binding;
    }
    bs_mem_copy(m->mem, out_info->mesh_obj_tpg,  sizeof(out_info->mesh_obj_tpg),  hg->mesh_obj_tpg,  sizeof(out_info->mesh_obj_tpg));
    bs_mem_copy(m->mem, out_info->mesh_mesh_tpg, sizeof(out_info->mesh_mesh_tpg), hg->mesh_mesh_tpg, sizeof(out_info->mesh_mesh_tpg));
    gpso_fill_info_flags(hg, out_info);
    return 1;
}

int p_vk_gfx_pipes_get_bind_info(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_gpso_bind_info_t *out) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return 0;
    const vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid) return 0;
    if (!out) return 1;
    *out = (vk_gpso_bind_info_t){
        .dyn_state_mask          = hg->dyn_state_mask,
        .stencil_ds_slot         = hg->stencil_ds_slot,
        .line_width              = hg->line_width,
        .depth_bias_const        = hg->depth_bias_const,
        .depth_bias_slope        = hg->depth_bias_slope,
        .depth_bias_clamp        = hg->depth_bias_clamp,
        .depth_bounds_min        = hg->depth_bounds_min,
        .depth_bounds_max        = hg->depth_bounds_max,
        .blend_const             = hg->has_static_blend_const ? hg->blend_const : NULL,
        .vb_strides              = (hg->vb_dyn_stride || hg->robust_vtx) ? hg->vb_strides : NULL,
        .vps                     = hg->has_static_vp ? hg->vps : NULL,
        .scs                     = hg->has_static_sc ? hg->scs : NULL,
        .sample_locs             = (hg->sample_locs_count > 0u) ? hg->sample_locs : NULL,
        .mesh_obj_tpg            = hg->is_mesh ? hg->mesh_obj_tpg : NULL,
        .mesh_mesh_tpg           = hg->is_mesh ? hg->mesh_mesh_tpg : NULL,
        .cull_mode               = (uint8_t)hg->cull_mode,
        .front_face              = (uint8_t)hg->front_face,
        .prim_type               = (uint8_t)hg->prim_type,
        .vk_topo                 = hg->vk_topo,
        .is_tess                 = hg->is_tess,
        .patch_cp                = hg->patch_cp,
        .tess_obj_tpg            = hg->tess_obj_tpg,
        .tess_obj_z              = hg->tess_obj_z,
        .gs_out_topo             = hg->gs_out_topo,
        .is_mesh                 = hg->is_mesh,
        .wide_line               = hg->wide_line,
        .stage_mask              = (uint8_t)((hg->tpl.fs_mod_id ? 1u : 0u) | (hg->tpl.gs_mod_id ? 2u : 0u) |
                                             (hg->tpl.tcs_mod_id ? 4u : 0u) | (hg->is_mesh ? 8u : 0u) |
                                             (hg->tpl.tes_mod_id ? 16u : 0u)),
        .stencil_dyn_mask        = hg->stencil_dyn_mask,
        .depth_test              = hg->depth_test,
        .depth_write             = hg->depth_write,
        .depth_op                = hg->depth_op,
        .has_static_stencil_ref  = hg->has_static_stencil_ref,
        .stencil_ref_front       = hg->stencil_ref_front,
        .stencil_ref_back        = hg->stencil_ref_back,
        .depth_clip_clamp        = hg->depth_clip_clamp,
        .fill_mode_lines         = hg->fill_mode_lines,
        .depth_bias_en           = hg->depth_bias_en,
        .depth_bounds_en         = hg->depth_bounds_en,
        .raster_discard          = hg->raster_discard,
        .prim_restart_enable     = hg->prim_restart_enable,
        .line_raster_mode        = hg->line_raster_mode,
        .sample_count            = (uint8_t)hg->tpl.sample_count,
        .sample_locs_enable      = hg->sample_locs_enable,
        .sample_locs_count       = hg->sample_locs_count,
        .vb_dyn_stride           = hg->vb_dyn_stride,
        .robust_vtx              = hg->robust_vtx,
        .has_static_depth_bounds = hg->has_static_depth_bounds,
        .has_static_depth_bias   = hg->has_static_depth_bias,
        .has_static_blend_const  = hg->has_static_blend_const,
        .has_static_vp           = hg->has_static_vp,
        .has_static_sc           = hg->has_static_sc,
        .vp_count                = (uint8_t)hg->vp_count,
        .sc_count                = (uint8_t)hg->sc_count,
    };
    return 1;
}

uint32_t p_vk_gfx_pipes_get_phys_slot(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return 0u;
    const vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    return hg->valid ? hg->phys_slot : 0u;
}

int p_vk_gfx_pipes_get_scan_info(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_gpso_scan_info_t *out) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return 0;
    const vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid) return 0;
    if (!out) return 1;
    uint32_t bmask = 0u;
    for (uint32_t ai = 0u; ai < hg->tpl.vk_vtx.attr_count && ai < 16u; ai++) {
        uint32_t b = hg->tpl.vk_vtx.attrs[ai].binding;
        if (b < 32u) bmask |= (1u << b);
    }
    *out = (vk_gpso_scan_info_t){
        .dyn_state_mask        = hg->dyn_state_mask,
        .phys_slot             = hg->phys_slot,
        .vtx_attr_bind_mask    = bmask,
        .vp0                   = hg->vps[0],
        .sc0                   = hg->scs[0],
        .prim_type             = (uint8_t)hg->prim_type,
        .vk_topo               = hg->vk_topo,
        .is_tess               = hg->is_tess,
        .patch_cp              = hg->patch_cp,
        .tess_obj_z            = hg->tess_obj_z,
        .is_mesh               = hg->is_mesh,
        .raster_discard        = hg->raster_discard,
        .has_stencil           = hg->has_stencil,
        .stencil_writes        = (hg->has_stencil &&
                                  (hg->stencil_ds_desc.front.write_mask != 0u ||
                                   hg->stencil_ds_desc.back.write_mask != 0u)) ? 1u : 0u,
        .depth_test            = hg->depth_test,
        .depth_write           = hg->depth_write,
        .depth_op              = hg->depth_op,
        .depth_bounds_en       = hg->depth_bounds_en,
        .depth_bias_en         = hg->depth_bias_en,
        .has_static_depth_bias = hg->has_static_depth_bias,
        .prim_restart_enable   = hg->prim_restart_enable,
        .line_raster_mode      = hg->line_raster_mode,
        .sample_locs_enable    = hg->sample_locs_enable,
        .has_static_vp         = hg->has_static_vp,
        .has_static_sc         = hg->has_static_sc,
        .vp_count              = (uint8_t)hg->vp_count,
        .sc_count              = (uint8_t)hg->sc_count,
        .opaque_full           = hg->opaque_full,
        .opaque_all_atts       = hg->opaque_all_atts,
        .fs_has_discard        = hg->fs_has_discard,
        .vs_ndc_passthrough    = hg->vs_ndc_passthrough,
        .has_side_effects      = hg->has_side_effects,
        .used_set_mask         = hg->used_set_mask,
        .uses_draw_id          = hg->uses_draw_id,
        .is_depth_rect_copy    = hg->is_depth_rect_copy,
    };
    return 1;
}

static const vk_pipe_compile_job_t *pso_lookup_base_job(const p_vk_gfx_pipes_t *m, uint32_t base_slot) {
    if (!m || base_slot < VK_INT_PSO_BASE || base_slot > VK_INT_PSO_MAX) return NULL;
    uint32_t oid = p_vk_slot_lru_owner(m->lru, base_slot);
    if (oid > 0u && oid < m->gpso_cap && m->host_gpsos && m->host_gpsos[oid].valid) {
        return &m->host_gpsos[oid].tpl;
    }
    return NULL;
}

int p_vk_gfx_pipes_gpso_has_template(const p_vk_gfx_pipes_t *m, uint32_t vgpso_or_phys) {
    if (!m) return 0;
    if (vgpso_or_phys > 0u && vgpso_or_phys < m->gpso_cap &&
        m->host_gpsos && m->host_gpsos[vgpso_or_phys].valid) {
        return 1;
    }
    return (pso_lookup_base_job(m, vgpso_or_phys) != NULL) ? 1 : 0;
}

int p_vk_gfx_pipes_has_any_discard(const p_vk_gfx_pipes_t *m) {
    return (m && m->discard_pso_cnt > 0u) ? 1 : 0;
}

int p_vk_gfx_pipes_has_any_pfx_filter(const p_vk_gfx_pipes_t *m) {
    return (m && m->pfx_filter_pso_cnt > 0u) ? 1 : 0;
}

int p_vk_gfx_pipes_get_cpso_wg(const p_vk_gfx_pipes_t *m, uint32_t vcpso_id, uint32_t out_wg[3]) {
    return m ? p_vk_comp_pipes_get_wg(m->cpso, vcpso_id, out_wg) : 0;
}

int p_vk_gfx_pipes_cpso_has_dispatch_base(const p_vk_gfx_pipes_t *m, uint32_t vcpso_id) {
    return m ? p_vk_comp_pipes_has_dispatch_base(m->cpso, vcpso_id) : 0;
}

uint32_t p_vk_gfx_pipes_phys_flags(const p_vk_gfx_pipes_t *m, uint32_t phys_slot) {
    if (!m || !m->phys_meta || phys_slot >= m->phys_meta_cap) return 0u;
    const vk_rpso_phys_meta_t *pm = &m->phys_meta[phys_slot];
    uint32_t f = 0u;
    if (pm->opaque_full)      f |= VK_PSO_PHYS_FLAG_OPAQUE_FULL;
    if (pm->has_side_effects) f |= VK_PSO_PHYS_FLAG_HAS_SIDE_EFFECTS;
    if (pm->uses_draw_id)     f |= VK_PSO_PHYS_FLAG_USES_DRAW_ID;
    if (pm->vs_spec.enabled || pm->fs_spec.enabled) f |= VK_PSO_PHYS_FLAG_HAS_SPEC_UBO;
    return f;
}

int p_vk_gfx_pipes_get_pfx_filter(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id,
                                  p_vk_kit_spirv_filter_meta_t *out_meta, uint8_t *out_opaque_full) {
    if (!m || !m->host_gpsos || vgpso_id == 0u || vgpso_id >= m->gpso_cap) return 0;
    const vk_host_gpso_t *hg = &m->host_gpsos[vgpso_id];
    if (!hg->valid) return 0;
    if (out_opaque_full) *out_opaque_full = hg->opaque_full;
    if (out_meta) {
        if (hg->pfx_filter.kind != P_VK_KIT_SPIRV_FILTER_NONE) *out_meta = hg->pfx_filter;
        else out_meta->kind = P_VK_KIT_SPIRV_FILTER_NONE;
    }
    return 1;
}

/* ---------------- MRT-Superset / Viewport-Sign Variant Compatibility ---------------- */

static uint64_t pso_mrt_var_key_hash(uint32_t base_slot, uint32_t base_gen, uint32_t color_fmt,
                                     uint32_t sc, uint32_t ec, const uint32_t *extra_fmts,
                                     uint8_t flip_y, uint8_t flex) {
    uint64_t h = bs_hash_fnv64_u64(BS_HASH_FNV64_SEED, ((uint64_t)base_slot << 32) | (uint64_t)base_gen);
    h = bs_hash_fnv64_u64(h, ((uint64_t)color_fmt << 32) | (uint64_t)sc);
    h = bs_hash_fnv64_u64(h, ((uint64_t)ec << 16) | ((uint64_t)flip_y << 8) | (uint64_t)flex);
    if (ec > 0u && extra_fmts) h = bs_hash_fnv64_u32s(h, extra_fmts, ec);
    return bs_hash_mix64(h);
}

static int pso_mrt_var_matches(const vk_mrt_var_entry_t *e, uint32_t base_slot, uint32_t base_gen,
                               uint32_t color_fmt, uint32_t sc, uint32_t ec,
                               const uint32_t *extra_fmts, uint8_t flip_y, uint8_t flex) {
    return (e->active && e->base_slot == base_slot && e->base_gen == base_gen &&
            e->color_fmt == color_fmt && e->sample_count == sc && e->extra_cnt == ec &&
            e->flip_y == flip_y && e->flex_color_map == flex &&
            (ec == 0u || bs_mem_cmp(e->extra_fmts, extra_fmts, ec * sizeof(uint32_t)) == 0));
}

static int pso_mrt_hash_rebuild(p_vk_gfx_pipes_t *m, uint32_t new_hcap) {
    uint32_t *nt = (uint32_t *)bs_mem_host_calloc(m->mem, new_hcap, sizeof(uint32_t));
    if (!nt) return 0;
    uint32_t w = 0u, mask = new_hcap - 1u;
    for (uint32_t i = 0u; i < m->mrt_var_cnt; i++) {
        if (!m->mrt_vars[i].active) continue;
        if (w != i) m->mrt_vars[w] = m->mrt_vars[i];
        const vk_mrt_var_entry_t *e = &m->mrt_vars[w];
        uint32_t pos = (uint32_t)(pso_mrt_var_key_hash(e->base_slot, e->base_gen, e->color_fmt,
            e->sample_count, e->extra_cnt, e->extra_fmts, e->flip_y, e->flex_color_map) & mask);
        while (nt[pos] != 0u) pos = (pos + 1u) & mask;
        nt[pos] = w + 1u;
        w++;
    }
    bs_mem_host_free(m->mem, m->mrt_hash);
    m->mrt_var_cnt   = w;
    m->mrt_var_live  = w;
    m->mrt_hash      = nt;
    m->mrt_hash_cap  = new_hcap;
    m->mrt_hash_used = w;
    return 1;
}

static void pso_mrt_hash_tomb(p_vk_gfx_pipes_t *m, uint32_t idx) {
    if (!m->mrt_hash || m->mrt_hash_cap == 0u) return;
    const vk_mrt_var_entry_t *e = &m->mrt_vars[idx];
    uint32_t mask = m->mrt_hash_cap - 1u;
    uint32_t pos  = (uint32_t)(pso_mrt_var_key_hash(e->base_slot, e->base_gen, e->color_fmt,
        e->sample_count, e->extra_cnt, e->extra_fmts, e->flip_y, e->flex_color_map) & mask);
    uint32_t want = idx + 1u;
    for (uint32_t n = 0u; n < m->mrt_hash_cap; n++) {
        uint32_t v = m->mrt_hash[pos];
        if (v == 0u) return;
        if (v == want) { m->mrt_hash[pos] = VK_MRT_HASH_TOMB; return; }
        pos = (pos + 1u) & mask;
    }
}

static void pso_mrt_var_prune_slot(p_vk_gfx_pipes_t *m, uint32_t slot, uint32_t keep_gen, int is_evict) {
    if (!m || !m->mrt_vars || m->mrt_var_live == 0u) return;
    for (uint32_t i = 0u; i < m->mrt_var_cnt; i++) {
        vk_mrt_var_entry_t *e = &m->mrt_vars[i];
        if (!e->active) continue;
        int dead_var  = (e->var_slot == slot);
        int dead_base = (e->base_slot == slot && (is_evict || e->base_gen != keep_gen));
        if (!dead_var && !dead_base) continue;
        pso_mrt_hash_tomb(m, i);
        uint32_t vs = e->var_slot;
        e->active = 0u;
        if (m->mrt_var_live > 0u) m->mrt_var_live--;
        if (dead_base && !dead_var && vs != 0u && vs != slot) {
            p_vk_slot_lru_release(m->lru, vs, 0u);
        }
    }
}

static uint32_t pso_mrt_var_find(const p_vk_gfx_pipes_t *m, uint32_t base_slot, uint32_t base_gen,
                                 uint32_t color_fmt, uint32_t sc, uint32_t ec,
                                 const uint32_t *extra_fmts, uint8_t flip_y, uint8_t flex) {
    if (!m->mrt_hash || m->mrt_hash_cap == 0u) return UINT32_MAX;
    uint32_t mask = m->mrt_hash_cap - 1u;
    uint32_t pos  = (uint32_t)(pso_mrt_var_key_hash(base_slot, base_gen, color_fmt, sc, ec,
                                                    extra_fmts, flip_y, flex) & mask);
    for (uint32_t n = 0u; n < m->mrt_hash_cap; n++) {
        uint32_t v = m->mrt_hash[pos];
        if (v == 0u) return UINT32_MAX;
        if (v != VK_MRT_HASH_TOMB &&
            pso_mrt_var_matches(&m->mrt_vars[v - 1u], base_slot, base_gen, color_fmt, sc, ec,
                                extra_fmts, flip_y, flex)) {
            return v - 1u;
        }
        pos = (pos + 1u) & mask;
    }
    return UINT32_MAX;
}

static void pso_mrt_var_insert(p_vk_gfx_pipes_t *m, const vk_mrt_var_entry_t *ent) {
    if (m->mrt_var_cnt >= m->mrt_var_cap) {
        if (m->mrt_var_live * 2u < m->mrt_var_cap && m->mrt_hash_cap > 0u) {
            (void)pso_mrt_hash_rebuild(m, m->mrt_hash_cap);
        }
        if (m->mrt_var_cnt >= m->mrt_var_cap) {
            uint32_t nc = m->mrt_var_cap ? (m->mrt_var_cap * 2u) : 64u;
            vk_mrt_var_entry_t *nv = (vk_mrt_var_entry_t *)bs_mem_host_calloc(m->mem, nc, sizeof(*nv));
            if (!nv) return;
            if (m->mrt_vars && m->mrt_var_cnt > 0u) {
                (void)bs_mem_copy(m->mem, nv, (uint64_t)nc * sizeof(*nv),
                                  m->mrt_vars, (uint64_t)m->mrt_var_cnt * sizeof(*nv));
                bs_mem_host_free(m->mem, m->mrt_vars);
            }
            m->mrt_vars    = nv;
            m->mrt_var_cap = nc;
        }
    }
    if (m->mrt_hash_cap == 0u ||
        (uint64_t)(m->mrt_hash_used + 1u) * 10ull >= (uint64_t)m->mrt_hash_cap * 7ull) {
        uint32_t nh = m->mrt_hash_cap ? m->mrt_hash_cap : 128u;
        if ((uint64_t)(m->mrt_var_live + 1u) * 4ull >= (uint64_t)nh) nh <<= 1u;
        if (!pso_mrt_hash_rebuild(m, nh)) return;
    }
    uint32_t idx = m->mrt_var_cnt++;
    m->mrt_vars[idx]        = *ent;
    m->mrt_vars[idx].active = 1u;
    m->mrt_var_live++;
    uint32_t mask = m->mrt_hash_cap - 1u, first_tomb = UINT32_MAX;
    uint32_t pos  = (uint32_t)(pso_mrt_var_key_hash(ent->base_slot, ent->base_gen, ent->color_fmt,
        ent->sample_count, ent->extra_cnt, ent->extra_fmts, ent->flip_y, ent->flex_color_map) & mask);
    for (uint32_t n = 0u; n < m->mrt_hash_cap; n++) {
        uint32_t v = m->mrt_hash[pos];
        if (v == 0u) {
            if (first_tomb != UINT32_MAX) m->mrt_hash[first_tomb] = idx + 1u;
            else { m->mrt_hash[pos] = idx + 1u; m->mrt_hash_used++; }
            return;
        }
        if (v == VK_MRT_HASH_TOMB && first_tomb == UINT32_MAX) first_tomb = pos;
        pos = (pos + 1u) & mask;
    }
    if (first_tomb != UINT32_MAX) m->mrt_hash[first_tomb] = idx + 1u;
}

static int pso_job_libs_alive(const p_vk_shader_sched_t *comp, const vk_pipe_compile_job_t *j) {
    if (!comp || !j) return 0;
    if (pso_is_obj_mesh(j) || j->is_mesh) {
        if (j->vs_lib_slot != 0u && !p_vk_shader_sched_lib_slot_alive(comp, j->vs_lib_slot, j->vs_lib_gen)) return 0;
        if (!p_vk_shader_sched_lib_slot_alive(comp, j->mesh_lib_slot, j->mesh_lib_gen)) return 0;
    } else {
        if (!p_vk_shader_sched_lib_slot_alive(comp, j->vs_lib_slot, j->vs_lib_gen)) return 0;
    }
    if (j->fs_lib_slot != 0u && !p_vk_shader_sched_lib_slot_alive(comp, j->fs_lib_slot, j->fs_lib_gen)) return 0;
    return 1;
}

static uint8_t pso_want_flip_y(const vk_pipe_compile_job_t *bj, uint8_t vp_neg) {
    if (bj->static_vp_sign == 1u) return 1u;
    if (bj->static_vp_sign == 2u) return 0u;
    return vp_neg ? 0u : 1u;
}

static void pso_build_mrt_var_job(p_vk_gfx_pipes_t *m, const vk_pipe_compile_job_t *bj,
                                  uint32_t base_slot, uint32_t vslot, uint32_t vgen,
                                  uint32_t want_fmt0, uint32_t want_sc, uint32_t want_ec,
                                  const uint32_t *extra_fmts, uint8_t want_flip_y, uint8_t want_flex,
                                  uint8_t allow_standin, vk_pipe_compile_job_t *vj) {
    int flip_changed = (!pso_is_obj_mesh(bj) && ((bj->vtx_layout.flip_y ? 1u : 0u) != want_flip_y)) ? 1 : 0;
    (void)bs_mem_copy(m->mem, vj, sizeof(*vj), bj, sizeof(*bj));
    vj->pso_slot          = vslot;
    vj->pso_gen           = vgen;
    vj->compile_vs        = 0u;
    vj->compile_fs        = 0u;
    vj->fence_slot        = VK_FENCE_NONE;
    vj->cache_only        = 0u;
    vj->urgent            = 1u;
    vj->color_format      = want_fmt0;
    vj->sample_count      = want_sc;
    vj->vtx_layout.flip_y = want_flip_y;
    int loc0_unused = (want_fmt0 == 0xFFFFFFFFu) ? 1 : 0;
    int depth_only  = (loc0_unused && want_ec == 0u) ? 1 : 0;
    int has_any_col = !loc0_unused;
    if (loc0_unused || bj->color_format == 0xFFFFFFFFu) {
        vj->blend_enable     = 0u;
        vj->blend_factors    = 0u;
        vj->color_write_mask = loc0_unused ? 0u : 0x10u;
    }
    vj->extra_color_count = want_ec;
    for (uint32_t i = 0u; i < want_ec; i++) {
        vj->extra_color_formats[i] = extra_fmts[i];
        if (extra_fmts[i] != 0u) has_any_col = 1;
        if (i >= bj->extra_color_count || bj->extra_color_formats[i] == 0u || extra_fmts[i] == 0u) {
            vj->extra_blend_enable[i]  = 0u;
            vj->extra_blend_factors[i] = 0u;
            vj->extra_write_mask[i]    = (extra_fmts[i] == 0u) ? 0u : 0x10u;
        }
    }
    for (uint32_t i = want_ec; i < BS_CORE_MAX_COLOR_ATTS - 1u; i++) {
        vj->extra_color_formats[i] = 0u;
        vj->extra_blend_enable[i]  = 0u;
        vj->extra_blend_factors[i] = 0u;
        vj->extra_write_mask[i]    = 0u;
    }
    if (has_any_col && !bj->raster_discard && want_flex) vj->pso_flags |= BS_CORE_PSO_FLAG_FLEX_COLOR_MAP;
    else                                                 vj->pso_flags &= ~BS_CORE_PSO_FLAG_FLEX_COLOR_MAP;
    if (pso_ensure_phys_meta(m, vslot)) {
        vk_rpso_phys_meta_t *vpm = &m->phys_meta[vslot];
        if (base_slot < m->phys_meta_cap) {
            const vk_rpso_phys_meta_t *bpm = &m->phys_meta[base_slot];
            (void)bs_mem_copy(m->mem, &vpm->vs_spec, sizeof(vpm->vs_spec), &bpm->vs_spec, sizeof(bpm->vs_spec));
            (void)bs_mem_copy(m->mem, &vpm->fs_spec, sizeof(vpm->fs_spec), &bpm->fs_spec, sizeof(bpm->fs_spec));
            vpm->opaque_full      = bpm->opaque_full;
            vpm->has_side_effects = bpm->has_side_effects;
            vpm->uses_draw_id     = bpm->uses_draw_id;
        }
        if (allow_standin && pso_windowed(m) && !m->deps.no_standin && !vpm->has_side_effects) {
            vpm->standin_slot = p_vk_util_pipes_get_standin(m->cache,
                loc0_unused ? 0u : want_fmt0,
                depth_only ? 0u : want_ec, extra_fmts,
                want_sc, (uint32_t)depth_only, (pso_is_obj_mesh(bj) || bj->is_mesh) ? 1u : 0u,
                &vpm->standin_gen);
        } else {
            vpm->standin_slot = 0u;
            vpm->standin_gen  = 0u;
        }
    }
    int fs_shape_chg = (vj->color_format != bj->color_format || vj->extra_color_count != bj->extra_color_count ||
                        (want_ec > 0u && bs_mem_cmp(vj->extra_color_formats, bj->extra_color_formats, want_ec * sizeof(uint32_t)) != 0));
    if (flip_changed || fs_shape_chg || !pso_job_libs_alive(m->deps.comp, vj)) {
        gpso_prepare_stages(m, vj,
                            (m->phys_meta && vslot < m->phys_meta_cap) ? &m->phys_meta[vslot].vs_spec : NULL,
                            (m->phys_meta && vslot < m->phys_meta_cap) ? &m->phys_meta[vslot].fs_spec : NULL, 0);
    }
}

int p_vk_gfx_pipes_matches_pass(const p_vk_gfx_pipes_t *m, uint32_t base_slot, const vk_pso_pass_fmt_t *pf) {
    if (!m || !pf || base_slot < VK_INT_PSO_BASE || base_slot > VK_INT_PSO_MAX) return 1;
    const vk_pipe_compile_job_t *bj = pso_lookup_base_job(m, base_slot);
    if (!bj) return 1;
    if (!pso_is_obj_mesh(bj)) {
        uint8_t want_flip_y = pso_want_flip_y(bj, pf->vp_neg);
        uint8_t cur_flip_y  = bj->vtx_layout.flip_y ? 1u : 0u;
        if (cur_flip_y != want_flip_y) return 0;
    }
    uint32_t want_sc   = pf->sample_count ? pf->sample_count : 1u;
    uint32_t bj_sc     = bj->sample_count ? bj->sample_count : 1u;
    if (bj->raster_discard) {
        return (bj_sc == want_sc) ? 1 : 0;
    }
    uint32_t want_fmt0 = (pf->color_fmt == 0xFFFFFFFFu) ? 0xFFFFFFFFu
                         : (pf->color_fmt ? pf->color_fmt : pso_swap_fmt(m));
    uint32_t bj_fmt0   = (bj->color_format == 0xFFFFFFFFu) ? 0xFFFFFFFFu
                         : (bj->color_format ? bj->color_format : BS_CORE_FMT_BGRA8_UNORM);
    uint32_t want_ec   = (pf->extra_cnt < BS_CORE_MAX_COLOR_ATTS) ? pf->extra_cnt : (BS_CORE_MAX_COLOR_ATTS - 1u);
    uint32_t bj_ec     = (bj->extra_color_count < BS_CORE_MAX_COLOR_ATTS) ? bj->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
    uint8_t want_flex  = (pf->flex_color_map != 0u && (want_fmt0 != 0xFFFFFFFFu || want_ec > 0u)) ? 1u : 0u;
    uint8_t bj_flex    = ((bj->pso_flags & BS_CORE_PSO_FLAG_FLEX_COLOR_MAP) != 0u) ? 1u : 0u;
    if (bj_fmt0 != want_fmt0 || bj_sc != want_sc || bj_ec != want_ec || bj_flex != want_flex) return 0;
    for (uint32_t i = 0u; i < want_ec; i++) {
        if (bj->extra_color_formats[i] != pf->extra_fmts[i]) return 0;
    }
    return 1;
}

static void pso_fill_set_pso(const p_vk_gfx_pipes_t *m, uint32_t slot, uint32_t gen,
                             int allow_standin, bs_core_set_pso_t *out_pso) {
    if (!out_pso) return;
    uint32_t sg = 0u;
    uint32_t si = allow_standin ? p_vk_gfx_pipes_standin_for(m, slot, &sg) : 0u;
    *out_pso = (bs_core_set_pso_t){ slot, gen, si, sg };
}

int p_vk_gfx_pipes_resolve_pass_compat(p_vk_gfx_pipes_t *m, uint32_t base_slot, uint32_t base_gen,
                                   const vk_pso_pass_fmt_t *pf, bs_core_set_pso_t *out_pso) {
    if (!m || !pf || p_vk_gfx_pipes_matches_pass(m, base_slot, pf)) {
        pso_fill_set_pso(m, base_slot, base_gen, (pf && pf->allow_standin) ? 1 : 0, out_pso);
        return 1;
    }
    const vk_pipe_compile_job_t *bj = pso_lookup_base_job(m, base_slot);
    if (!bj) {
        pso_fill_set_pso(m, base_slot, base_gen, pf->allow_standin ? 1 : 0, out_pso);
        return 0;
    }
    uint32_t want_fmt0  = (pf->color_fmt == 0xFFFFFFFFu) ? 0xFFFFFFFFu
                          : (pf->color_fmt ? pf->color_fmt : pso_swap_fmt(m));
    uint32_t want_sc    = pf->sample_count ? pf->sample_count : 1u;
    uint32_t want_ec    = (pf->extra_cnt < BS_CORE_MAX_COLOR_ATTS) ? pf->extra_cnt : (BS_CORE_MAX_COLOR_ATTS - 1u);
    uint8_t want_flip_y = pso_is_obj_mesh(bj) ? (bj->vtx_layout.flip_y ? 1u : 0u) : pso_want_flip_y(bj, pf->vp_neg);
    uint8_t want_flex   = (pf->flex_color_map != 0u && !bj->raster_discard && (want_fmt0 != 0xFFFFFFFFu || want_ec > 0u)) ? 1u : 0u;

    uint32_t hi = pso_mrt_var_find(m, base_slot, base_gen, want_fmt0, want_sc, want_ec,
                                   pf->extra_fmts, want_flip_y, want_flex);
    if (hi != UINT32_MAX) {
        uint32_t vs = m->mrt_vars[hi].var_slot;
        p_vk_slot_lru_touch(m->lru, vs, 0u, pso_frame_n(m));
        if (__builtin_expect(p_vk_shader_sched_inflight(m->deps.comp) > 0u, 0)) p_vk_shader_sched_boost_pso(m->deps.comp, 0, vs);
        pso_fill_set_pso(m, vs, m->mrt_vars[hi].var_gen, pf->allow_standin ? 1 : 0, out_pso);
        return 1;
    }
    uint64_t frame_n = pso_frame_n(m);
    p_vk_slot_lru_touch(m->lru, base_slot, 0u, frame_n);
    uint32_t vslot = 0u, vgen = 0u;
    if (!p_vk_slot_lru_alloc_or_evict(m->lru, 0u, 0, 0ull, 0ull, frame_n,
                                      gpso_on_phys_evict, m, &vslot, &vgen, NULL)) {
        pso_fill_set_pso(m, base_slot, base_gen, pf->allow_standin ? 1 : 0, out_pso);
        return 0;
    }
    if (vgen > 1u) pso_mrt_var_prune_slot(m, vslot, vgen, 0);
    vk_pipe_compile_job_t vj;
    pso_build_mrt_var_job(m, bj, base_slot, vslot, vgen, want_fmt0, want_sc, want_ec,
                          pf->extra_fmts, want_flip_y, want_flex, pf->allow_standin, &vj);
    (void)p_vk_shader_sched_submit_pipe_job(m->deps.comp, &vj);
    p_vk_shader_sched_boost_pso(m->deps.comp, 0, vslot);

    vk_mrt_var_entry_t ent;
    bs_mem_zero(m->mem, &ent, sizeof(ent));
    ent.base_slot      = base_slot;
    ent.base_gen       = base_gen;
    ent.color_fmt      = want_fmt0;
    ent.sample_count   = want_sc;
    ent.extra_cnt      = want_ec;
    ent.flip_y         = want_flip_y;
    ent.flex_color_map = want_flex;
    if (want_ec > 0u) {
        bs_mem_copy(m->mem, ent.extra_fmts, sizeof(ent.extra_fmts),
                    pf->extra_fmts, (uint64_t)want_ec * sizeof(uint32_t));
    }
    ent.var_slot = vslot;
    ent.var_gen  = vgen;
    pso_mrt_var_insert(m, &ent);
    pso_fill_set_pso(m, vslot, vgen, pf->allow_standin ? 1 : 0, out_pso);
    return 1;
}

/* ---------------- Viewport-Sign Polarity Tracking ---------------- */

void p_vk_gfx_pipes_note_viewport_sign(p_vk_gfx_pipes_t *m, uint8_t vp_neg) {
    if (!m) return;
    if (vp_neg) m->seen_neg_vp = 1u;
    else        m->seen_pos_vp = 1u;
}
