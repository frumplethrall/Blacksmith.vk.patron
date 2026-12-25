/*
 * Blacksmith/patrons/patron_vk/src/p_vk_gfx_pipes.h
 * Layer-1b opaque deep module owning Vulkan Graphics & Compute Pipeline LRU and
 * content-addressed physical slot sharing, stand-in/blit/clear PSO caches,
 * deduplicated static stencil depth-stencil state cache, Spec-Constant UBO layout
 * & emission, MRT-superset variant compatibility, and viewport-sign tracking.
 *
 * Pure C11 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_GFX_PIPES_H
#define P_VK_GFX_PIPES_H

#include "bs_core_abi.h"
#include "p_vk_kit_spirv.h"
#include "p_vk_internal.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1 bs_forge_frame_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct bs_core_mem     bs_mem_t;
typedef struct bs_nibbler      bs_nibbler_t;
typedef struct p_vk_kit_pipe   p_vk_kit_pipe_t;
typedef struct p_vk_shader_sched     p_vk_shader_sched_t;
typedef struct p_vk_renderpass       p_vk_renderpass_t;
typedef struct p_vk_descriptors     p_vk_descriptors_t;

typedef struct p_vk_gfx_pipes p_vk_gfx_pipes_t;

enum {
    VK_PSO_PHYS_FLAG_OPAQUE_FULL      = 1u << 0,
    VK_PSO_PHYS_FLAG_HAS_SIDE_EFFECTS = 1u << 1,
    VK_PSO_PHYS_FLAG_USES_DRAW_ID     = 1u << 2,
    VK_PSO_PHYS_FLAG_HAS_SPEC_UBO     = 1u << 3
};

typedef struct p_vk_gfx_pipes_deps {
    p_vk_kit_pipe_t                    *pipes;
    const bs_forge_frame_contract_v1_t *frame;
    bs_mem_t               *mem;
    bs_nibbler_t           *nibbler;
    p_vk_shader_sched_t          *comp;
    p_vk_renderpass_t            *rp;
    p_vk_descriptors_t          *desc;
    int                     no_spec_ubo;
    int                     no_standin;
    int                     compile_timing;
    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t              (*get_frame_n)(void *cb_ctx);
    uint32_t              (*get_flip_seq)(void *cb_ctx);
    uint32_t              (*get_swap_fmt)(void *cb_ctx);
    int                   (*get_windowed)(void *cb_ctx);
    int                   (*submit_async)(void *cb_ctx, uint32_t job_kind, const void *data, uint32_t len);
    void                  (*on_pipeline_log)(void *cb_ctx, const char *line);
    void                   *cb_ctx;
    uint32_t                job_compile_standin;
    uint32_t                job_compile_blit;
    uint32_t                job_compile_clear;
    uint32_t                job_create_ds_stencil;
} p_vk_gfx_pipes_deps_t;

typedef struct p_vk_gfx_pass_fmt {
    uint32_t color_fmt;
    uint32_t sample_count;
    uint32_t extra_cnt;
    uint32_t extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1];
    uint8_t  vp_neg;
    uint8_t  flex_color_map;
    uint8_t  allow_standin;
} vk_pso_pass_fmt_t;

/* Read-only value snapshot DTO returned by p_vk_gfx_pipes_get_gpso_info(). */
typedef struct vk_gpso_info {
    uint32_t phys_slot;
    uint32_t phys_gen;
    uint32_t pl_id;
    uint64_t dyn_state_mask;
    uint32_t cull_mode;
    uint32_t front_face;
    uint32_t prim_type;
    uint32_t stencil_ds_slot;
    uint32_t stencil_ds_gen;
    vk_create_ds_stencil_pkt_t stencil_ds_desc;
    uint32_t vb_strides[P_VK_BIND_MAX_PULL_BINDS];
    float    depth_bias_const;
    float    depth_bias_slope;
    float    depth_bias_clamp;
    float    depth_bounds_min;
    float    depth_bounds_max;
    float    line_width;
    float    blend_const[4];
    bs_core_viewport_t vps[BS_CORE_MAX_VIEWPORTS];
    bs_core_scissor_t  scs[BS_CORE_MAX_VIEWPORTS];
    uint8_t            vp_count;
    uint8_t            sc_count;
    uint64_t fs_spv_hash;
    p_vk_kit_spirv_filter_meta_t pfx_filter;
    uint32_t vs_mod_id;
    uint32_t fs_mod_id;
    uint32_t tcs_mod_id;
    uint32_t tes_mod_id;
    uint32_t task_mod_id;
    uint32_t mesh_mod_id;
    uint32_t gs_mod_id;
    uint32_t vs_lib_slot;
    uint32_t color_format;
    uint32_t extra_color_count;
    uint32_t blend_enable;
    uint32_t blend_factors;
    uint32_t color_write_mask;
    uint32_t vtx_stride0;
    uint32_t vtx_attr_count;
    uint16_t vtx_attr_bindings[16];
    uint16_t mesh_obj_tpg[3];
    uint16_t mesh_mesh_tpg[3];
    uint16_t cc_vs_mat_off[2];
    uint16_t cc_vtx_stride;
    uint16_t cc_pos_off;
    uint16_t cc_uv_off;
    uint16_t cc_col_off;
    uint8_t  has_stencil;
    uint8_t  opaque_full;
    uint8_t  opaque_all_atts;
    uint8_t  has_side_effects;
    uint8_t  fs_has_discard;
    uint8_t  vs_ndc_passthrough;
    uint8_t  is_depth_rect_copy;
    uint8_t  uses_draw_id;
    uint8_t  used_set_mask;
    uint8_t  cc_fs_kind;
    uint8_t  cc_fs_set;
    uint8_t  cc_fs_bnd;
    uint8_t  cc_vs_kind;
    uint8_t  cc_vs_ubo_set;
    uint8_t  cc_vs_ubo_bnd;
    uint8_t  cc_vs_mat_cnt;
    uint8_t  cc_pos_fmt;
    uint8_t  cc_uv_fmt;
    uint8_t  cc_col_fmt;
    uint8_t  depth_test;
    uint8_t  depth_write;
    uint8_t  depth_op;
    uint8_t  depth_bounds_en;
    uint8_t  has_static_depth_bounds;
    uint8_t  depth_clip_clamp;
    uint8_t  fill_mode_lines;
    uint8_t  depth_bias_en;
    uint8_t  raster_discard;
    uint8_t  vb_dyn_stride;
    uint8_t  robust_vtx;
    uint8_t  stencil_dyn_mask;
    uint8_t  has_static_depth_bias;
    uint8_t  has_static_stencil_ref;
    uint8_t  has_static_blend_const;
    uint8_t  has_static_vp;
    uint8_t  has_static_sc;
    uint8_t  stencil_ref_front;
    uint8_t  stencil_ref_back;
    uint8_t  is_tess;
    uint8_t  patch_cp;
    uint8_t  tess_obj_tpg;
    uint8_t  tess_obj_z;
    uint8_t  vk_topo;
    uint8_t  gs_out_topo;
    uint8_t  is_mesh;
    uint8_t  prim_restart_enable;
    uint8_t  line_raster_mode;
    uint8_t  wide_line;
    uint8_t  sample_count;
    uint8_t  sample_locs_enable;
    uint8_t  sample_locs_count;
    bs_core_sample_pos_t sample_locs[8];
} vk_gpso_info_t;

typedef struct vk_gpso_scan_info {
    uint64_t     dyn_state_mask;
    uint32_t     phys_slot;
    uint32_t     vtx_attr_bind_mask;
    bs_core_viewport_t vp0;
    bs_core_scissor_t  sc0;
    uint8_t      prim_type;
    uint8_t      vk_topo;
    uint8_t      is_tess;
    uint8_t      patch_cp;
    uint8_t      tess_obj_z;
    uint8_t      is_mesh;
    uint8_t      raster_discard;
    uint8_t      has_stencil;
    uint8_t      stencil_writes;
    uint8_t      depth_test;
    uint8_t      depth_write;
    uint8_t      depth_op;
    uint8_t      depth_bounds_en;
    uint8_t      depth_bias_en;
    uint8_t      has_static_depth_bias;
    uint8_t      prim_restart_enable;
    uint8_t      line_raster_mode;
    uint8_t      sample_locs_enable;
    uint8_t      has_static_vp;
    uint8_t      has_static_sc;
    uint8_t      vp_count;
    uint8_t      sc_count;
    uint8_t      opaque_full;
    uint8_t      opaque_all_atts;
    uint8_t      fs_has_discard;
    uint8_t      vs_ndc_passthrough;
    uint8_t      has_side_effects;
    uint8_t      used_set_mask;
    uint8_t      uses_draw_id;
    uint8_t      is_depth_rect_copy;
} vk_gpso_scan_info_t;

typedef struct vk_gpso_bind_info {
    uint64_t                    dyn_state_mask;
    uint32_t                    stencil_ds_slot;
    float                       line_width, depth_bias_const, depth_bias_slope, depth_bias_clamp;
    float                       depth_bounds_min, depth_bounds_max;
    const float                *blend_const;
    const uint32_t             *vb_strides;
    const bs_core_viewport_t   *vps;
    const bs_core_scissor_t    *scs;
    const bs_core_sample_pos_t *sample_locs;
    const uint16_t             *mesh_obj_tpg;
    const uint16_t             *mesh_mesh_tpg;
    uint8_t                     cull_mode, front_face, prim_type, vk_topo;
    uint8_t                     is_tess, patch_cp, tess_obj_tpg, tess_obj_z;
    uint8_t                     gs_out_topo, is_mesh, wide_line, stage_mask;
    uint8_t                     stencil_dyn_mask, depth_test, depth_write, depth_op;
    uint8_t                     has_static_stencil_ref, stencil_ref_front, stencil_ref_back;
    uint8_t                     depth_clip_clamp, fill_mode_lines, depth_bias_en, depth_bounds_en;
    uint8_t                     raster_discard, prim_restart_enable, line_raster_mode;
    uint8_t                     sample_count, sample_locs_enable, sample_locs_count;
    uint8_t                     vb_dyn_stride, robust_vtx;
    uint8_t                     has_static_depth_bounds, has_static_depth_bias, has_static_blend_const;
    uint8_t                     has_static_vp, has_static_sc, vp_count, sc_count;
} vk_gpso_bind_info_t;

p_vk_gfx_pipes_t *p_vk_gfx_pipes_create(const p_vk_gfx_pipes_deps_t *deps);
void          p_vk_gfx_pipes_destroy(p_vk_gfx_pipes_t *m);

/* Pipeline creation & destruction */
uint32_t p_vk_gfx_pipes_alloc_gpso_id(p_vk_gfx_pipes_t *m);
uint32_t p_vk_gfx_pipes_alloc_cpso_id(p_vk_gfx_pipes_t *m);
void p_vk_gfx_pipes_create_gpso(p_vk_gfx_pipes_t *m, uint32_t vgpso_id, uint32_t fence_slot,
                            const vk_wire_gfx_pipe_desc_t *d, uint32_t desc_bytes);
void p_vk_gfx_pipes_create_cpso(p_vk_gfx_pipes_t *m, const vk_create_compute_pipe_pkt_t *p);
void p_vk_gfx_pipes_destroy_gpso(p_vk_gfx_pipes_t *m, uint32_t vgpso_id);
void p_vk_gfx_pipes_destroy_cpso(p_vk_gfx_pipes_t *m, uint32_t vcpso_id);

/* Physical slot ensure & read-only queries */
void     p_vk_gfx_pipes_ensure_gpso(p_vk_gfx_pipes_t *m, uint32_t vgpso_id, uint32_t *out_slot, uint32_t *out_gen);
void     p_vk_gfx_pipes_ensure_cpso(p_vk_gfx_pipes_t *m, uint32_t vcpso_id,
                                uint32_t *out_slot, uint32_t *out_gen, uint32_t *out_mod_id);
int      p_vk_gfx_pipes_get_gpso_info(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_gpso_info_t *out_info);
int      p_vk_gfx_pipes_get_bind_info(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_gpso_bind_info_t *out_info);
int      p_vk_gfx_pipes_get_scan_info(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id, vk_gpso_scan_info_t *out_info);
uint32_t p_vk_gfx_pipes_get_phys_slot(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id);
int      p_vk_gfx_pipes_gpso_has_template(const p_vk_gfx_pipes_t *m, uint32_t vgpso_or_phys);
int      p_vk_gfx_pipes_get_cpso_wg(const p_vk_gfx_pipes_t *m, uint32_t vcpso_id, uint32_t out_wg[3]);
int      p_vk_gfx_pipes_cpso_has_dispatch_base(const p_vk_gfx_pipes_t *m, uint32_t vcpso_id);
uint32_t p_vk_gfx_pipes_phys_flags(const p_vk_gfx_pipes_t *m, uint32_t phys_slot);
int      p_vk_gfx_pipes_has_any_discard(const p_vk_gfx_pipes_t *m);
int      p_vk_gfx_pipes_has_any_pfx_filter(const p_vk_gfx_pipes_t *m);
int      p_vk_gfx_pipes_get_pfx_filter(const p_vk_gfx_pipes_t *m, uint32_t vgpso_id,
                                       p_vk_kit_spirv_filter_meta_t *out_meta, uint8_t *out_opaque_full);

/* Spec-Constant UBO emission & stats */
void p_vk_gfx_pipes_emit_gfx_spec_ubo(const p_vk_gfx_pipes_t *m, uint32_t cur_vgpso_id, uint32_t phys_slot);
void p_vk_gfx_pipes_emit_comp_spec_ubo(const p_vk_gfx_pipes_t *m, uint32_t cur_vcpso_id, uint32_t phys_slot);
void p_vk_gfx_pipes_get_spec_stats(const p_vk_gfx_pipes_t *m, uint32_t *out_vs, uint32_t *out_fs, uint32_t *out_cs);

/* Stand-in, Blit, Clear PSO & Static Stencil DS caches */
uint32_t p_vk_gfx_pipes_standin_for(const p_vk_gfx_pipes_t *m, uint32_t phys_slot, uint32_t *out_gen);
uint32_t p_vk_gfx_pipes_get_blit_pso(p_vk_gfx_pipes_t *m, vk_blit_pso_kind_t kind,
                                 uint32_t mtl_fmt, uint32_t *out_gen);
uint32_t p_vk_gfx_pipes_get_clear_pso(p_vk_gfx_pipes_t *m, const vk_clear_pso_desc_t *desc,
                                  uint32_t *out_gen);
int  p_vk_gfx_pipes_is_static_stencil_slot(uint32_t slot);
int  p_vk_gfx_pipes_alloc_static_stencil_ds(p_vk_gfx_pipes_t *m, const vk_create_ds_stencil_pkt_t *in_dsp,
                                        uint32_t avoid_slot0, uint32_t avoid_slot1,
                                        uint32_t *out_slot, uint32_t *out_gen);
int  p_vk_gfx_pipes_get_static_stencil_desc(const p_vk_gfx_pipes_t *m, uint32_t slot,
                                        vk_create_ds_stencil_pkt_t *out_desc);
void p_vk_gfx_pipes_refresh_gpso_stencil_ds(p_vk_gfx_pipes_t *m, uint32_t vgpso_id,
                                        uint32_t avoid_slot0, uint32_t avoid_slot1,
                                        uint32_t *out_slot, uint32_t *out_gen);

/* MRT-superset / viewport-sign variant compatibility & viewport-sign tracking */
int  p_vk_gfx_pipes_matches_pass(const p_vk_gfx_pipes_t *m, uint32_t base_slot, const vk_pso_pass_fmt_t *pass_fmt);
int  p_vk_gfx_pipes_resolve_pass_compat(p_vk_gfx_pipes_t *m, uint32_t base_slot, uint32_t base_gen,
                                    const vk_pso_pass_fmt_t *pass_fmt, bs_core_set_pso_t *out_pso);
void p_vk_gfx_pipes_note_viewport_sign(p_vk_gfx_pipes_t *m, uint8_t vp_neg);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_GFX_PIPES_H */
