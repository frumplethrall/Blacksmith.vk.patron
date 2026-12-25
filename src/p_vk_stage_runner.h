/*
 * Blacksmith/patrons/patron_vk/src/p_vk_stage_runner.h
 * Layer-1a-leaf stateless SPIR-V -> Metal 4.0 AIR 2.8 pipeline stage compiler
 * (tessellation, mesh, graphics, compute, and internal blit/clear/stand-in PSOs).
 *
 * Pure C11 — ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_STAGE_RUNNER_H
#define P_VK_STAGE_RUNNER_H

#include "bs_core_abi.h"
#include "bs_bellows_mem_ops.h"
#include "p_vk_kit_spirv.h"
#include "p_vk_internal.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_nibbler    bs_nibbler_t;
typedef struct p_vk_kit_pipe p_vk_kit_pipe_t;
typedef struct p_vk_disk_cache p_vk_disk_cache_t;
struct bs_forge_shader_contract_v1;

typedef struct vk_vtx_attr_legacy {
    uint32_t location;
    uint32_t offset;
    uint32_t format;
} vk_vtx_attr_legacy_t;

typedef struct vk_vtx_layout {
    uint32_t             stride;
    uint32_t             attr_count;
    vk_vtx_attr_legacy_t attrs[P_VK_BIND_MAX_ATTRS];
    uint32_t             flip_y;
} vk_vtx_layout_t;

typedef struct vk_standin_pso_job {
    uint32_t pso_slot;
    uint32_t pso_gen;
    uint32_t color_format;
    uint32_t extra_color_count;
    uint32_t extra_color_formats[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t sample_count;
    uint32_t depth_only;
    uint32_t compile_lib;
    uint32_t is_mesh;
} vk_standin_pso_job_t;

typedef struct vk_internal_pso_job {
    uint32_t           pso_slot;
    uint32_t           pso_gen;
    uint32_t           color_format;
    uint32_t           sample_count;
    vk_blit_pso_kind_t blit_kind;
    uint32_t           clear_flags; /* VK_CLEAR_PSO_FLAG_* */
    uint32_t           compile_lib;
    uint32_t           extra_color_count;
    uint32_t           extra_color_formats[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t           target_att;
} vk_internal_pso_job_t;

typedef struct vk_pipe_compile_job {
    uint32_t                pso_slot;
    uint32_t                pso_gen;
    uint32_t                vs_lib_slot;
    uint32_t                vs_lib_gen;
    uint32_t                fs_lib_slot;
    uint32_t                fs_lib_gen;
    uint32_t                compile_vs;
    uint32_t                compile_fs;
    uint32_t                vs_spec_ubo_mode;
    uint32_t                fs_spec_ubo_mode;
    uint32_t                blend_enable;
    uint32_t                blend_factors;
    uint32_t                color_format;
    uint32_t                color_write_mask;
    uint32_t                vs_mod_id;
    uint32_t                fs_mod_id;
    uint32_t                vs_spec_count;
    uint32_t                fs_spec_count;
    p_vk_kit_spirv_spec_const_t vs_specs[P_VK_BIND_MAX_SPECS];
    p_vk_kit_spirv_spec_const_t fs_specs[P_VK_BIND_MAX_SPECS];
    vk_vtx_layout_t         vtx_layout;
    p_vk_kit_spirv_pull_vtx_t   vk_vtx;
    uint32_t                extra_color_count;
    uint32_t                extra_color_formats[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t                extra_blend_enable[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t                extra_blend_factors[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t                extra_write_mask[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t                sample_count;
    uint32_t                argbuf_set_mask;
    uint32_t                bind_map_count;
    p_vk_kit_spirv_bind_entry_t bind_map[P_VK_BIND_MAX_BIND_MAP];
    uint32_t                fence_slot;
    uint8_t                 cache_only;
    uint8_t                 is_tess;
    uint8_t                 static_vp_sign;
    uint8_t                 is_mesh;
    uint8_t                 is_gs;
    uint8_t                 synth_vs_mode;
    uint8_t                 synth_vs_topo;
    uint8_t                 poly_point;
    uint8_t                 raster_discard;
    uint32_t                pso_flags;
    uint32_t                tcs_mod_id;
    uint32_t                tes_mod_id;
    uint32_t                tcs_spec_count;
    uint32_t                tes_spec_count;
    p_vk_kit_spirv_spec_const_t tcs_specs[P_VK_BIND_MAX_SPECS];
    p_vk_kit_spirv_spec_const_t tes_specs[P_VK_BIND_MAX_SPECS];
    uint32_t                patch_control_points;
    uint32_t                tess_domain_origin;
    uint32_t                task_mod_id;
    uint32_t                mesh_mod_id;
    uint32_t                task_spec_count;
    uint32_t                mesh_spec_count;
    p_vk_kit_spirv_spec_const_t task_specs[P_VK_BIND_MAX_SPECS];
    p_vk_kit_spirv_spec_const_t mesh_specs[P_VK_BIND_MAX_SPECS];
    uint32_t                mesh_lib_slot;
    uint32_t                mesh_lib_gen;
    uint32_t                gs_mod_id;
    uint32_t                gs_spec_count;
    p_vk_kit_spirv_spec_const_t gs_specs[P_VK_BIND_MAX_SPECS];
    char                    vs_entry_name[64];
    char                    fs_entry_name[64];
    char                    tcs_entry_name[64];
    char                    tes_entry_name[64];
    char                    task_entry_name[64];
    char                    mesh_entry_name[64];
    char                    gs_entry_name[64];
    uint8_t                 vs_robust_flags;
    uint8_t                 fs_robust_flags;
    uint8_t                 tcs_robust_flags;
    uint8_t                 tes_robust_flags;
    uint8_t                 task_robust_flags;
    uint8_t                 mesh_robust_flags;
    uint8_t                 gs_robust_flags;
    uint8_t                 sample_shading;
    uint8_t                 multiview;
    uint8_t                 urgent;
    uint8_t                 logic_op_enable;
    uint8_t                 logic_op;
    uint8_t                 has_subpass_fusion;
    int8_t                  subpass_color_out_slot[BS_CORE_MAX_COLOR_ATTS];
    int8_t                  subpass_color_in_slot[BS_CORE_MAX_COLOR_ATTS];
    uint32_t                sample_mask_kill;
    uint32_t                rasterization_stream;
} vk_pipe_compile_job_t;

typedef struct vk_comp_compile_job {
    uint32_t                pso_slot;
    uint32_t                pso_gen;
    uint32_t                lib_slot;
    uint32_t                lib_gen;
    uint32_t                compile_cs;
    uint32_t                spec_ubo_mode;
    uint32_t                cs_mod_id;
    uint32_t                spec_count;
    p_vk_kit_spirv_spec_const_t specs[P_VK_BIND_MAX_SPECS];
    uint32_t                argbuf_set_mask;
    uint32_t                bind_map_count;
    p_vk_kit_spirv_bind_entry_t bind_map[P_VK_BIND_MAX_BIND_MAP];
    uint32_t                fence_slot;
    uint8_t                 cache_only;
    uint32_t                robust_flags;
    uint32_t                dispatch_base;
    char                    cs_entry_name[64];
} vk_comp_compile_job_t;

typedef struct vk_rt_stage_compile_req {
    uint32_t                       stage;           /* BS_SMELTER_STAGE_RGEN..RCALL (8..13) */
    uint32_t                       mod_id;
    uint32_t                       spec_count;
    uint32_t                       robust_flags;
    uint32_t                       argbuf_set_mask;
    uint32_t                       rt_ctx_need_mask; /* 0 -> P_VK_RT_CTX_NEED_ALL */
    uint32_t                       rt_pipe_hints;    /* P_VK_RT_PIPE_HINT_* */
    uint32_t                       bind_map_count;
    const p_vk_kit_spirv_bind_entry_t *bind_map;
    p_vk_kit_spirv_spec_const_t        specs[P_VK_BIND_MAX_SPECS];
    char                           entry_name[64];
} vk_rt_stage_compile_req_t;

typedef struct vk_rt_mono_compile_req {
    uint32_t                           stage_count;
    const vk_rt_stage_compile_req_t   *stages;
    uint32_t                           argbuf_set_mask;
    uint32_t                           rt_ctx_need_mask;
    uint32_t                           rt_pipe_hints;
    uint32_t                           bind_map_count;
    const p_vk_kit_spirv_bind_entry_t *bind_map;
} vk_rt_mono_compile_req_t;

typedef struct p_vk_shader_sched_cfg {
    int no_link_opt;
    int air_trace;
    int compile_timing;
    int strict_mode;
} p_vk_shader_sched_cfg_t;

typedef struct p_vk_shader_sched_bundle_info {
    uint64_t       hash_lo;
    uint64_t       hash_hi;
    uint32_t       stage;
    int            is_reject;
    const uint8_t *bundle_bytes;
    uint32_t       bundle_len;
    const char    *reason;
} p_vk_shader_sched_bundle_info_t;

/* Named DI sync callbacks inverted from p_vk_shader_sched (0 mutexes/condvars in header). */
typedef struct p_vk_stage_runner_sync_ops {
    void     (*mark_vs_lib_done)(void *ctx, uint32_t slot, uint32_t gen);
    void     (*wait_vs_lib_done)(void *ctx, uint32_t slot, uint32_t gen);
    void     (*mark_fs_lib_done)(void *ctx, uint32_t slot, uint32_t gen);
    void     (*wait_fs_lib_done)(void *ctx, uint32_t slot, uint32_t gen);
    void     (*mark_cs_lib_done)(void *ctx, uint32_t slot, uint32_t gen);
    void     (*wait_cs_lib_done)(void *ctx, uint32_t slot, uint32_t gen);
    void     (*notify_pcache_sig)(void *ctx);
    uint16_t (*get_fs_cm)(void *ctx, uint32_t lib_slot);
    void     (*set_fs_cm)(void *ctx, uint32_t lib_slot, uint16_t cm);
    void     (*get_cs_wg)(void *ctx, uint32_t pso_slot, uint32_t out_wg[3]);
    void     (*set_cs_wg_if_gen)(void *ctx, uint32_t pso_slot, uint32_t pso_gen, const uint32_t wg[3]);
    void      *ctx;
} p_vk_stage_runner_sync_ops_t;

/* Narrow read/write state handles passed from p_vk_shader_sched to stage compilers. */
typedef struct p_vk_stage_runner_env {
    p_vk_kit_pipe_t         *pipes;
    bs_mem_t                *mem;
    bs_nibbler_t            *nibbler;
    p_vk_kit_spirv_ctx_t        *dair;
    const struct bs_forge_shader_contract_v1 *shader_vt;
    uint32_t                 core_caps_flags;
    p_vk_disk_cache_t         *pcache;
    const p_vk_shader_sched_cfg_t *cfg;
    const int               *stop_flag;
    uint32_t                *air_libs_ok;
    uint32_t                *msl_libs_ok;
    uint32_t                *noop_air_fallbacks;
    uint32_t                *util_lib_mask;
    uint32_t                *mesh_ovf_used;
    p_vk_stage_runner_sync_ops_t      sync;
    int                    (*want_capture_bundles)(void *cb_ctx);
    void                   (*on_capture_bundle)(void *cb_ctx, const p_vk_shader_sched_bundle_info_t *info);
    void                    *cb_ctx;
} p_vk_stage_runner_env_t;

/* Shared timing, hashing & library emission helpers */
double   p_vk_stage_runner_timing_ms(void);
uint64_t p_vk_stage_runner_spv_hash_words(const uint32_t *w, uint32_t n);
int      p_vk_stage_runner_resolve_fs(const uint32_t *fs_w, uint32_t fs_wc, uint64_t fs_sh,
                                      int depth_only, uint32_t sample_mask_kill, int raster_discard,
                                      const uint32_t **out_w, uint32_t *out_wc, uint64_t *out_sh);
int      p_vk_stage_runner_emit_air_lib(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen,
                               const uint8_t *air, uint32_t alen);
int      p_vk_stage_runner_emit_util_lib(const p_vk_stage_runner_env_t *env, uint32_t util_kind,
                                uint32_t lib_slot, uint32_t msl_ver, int try_air);

/* Pipeline stage compilers */
void p_vk_stage_runner_run_tess_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                                const uint32_t *vs_words, uint32_t vs_wc,
                                const uint32_t *tcs_words, uint32_t tcs_wc,
                                const uint32_t *tes_words, uint32_t tes_wc,
                                const uint32_t *gs_words, uint32_t gs_wc,
                                const uint32_t *fs_words, uint32_t fs_wc);
void p_vk_stage_runner_run_gs_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                              const uint32_t *vs_words, uint32_t vs_wc,
                              const uint32_t *gs_words, uint32_t gs_wc,
                              const uint32_t *fs_words, uint32_t fs_wc);
void p_vk_stage_runner_run_mesh_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                                const uint32_t *task_words, uint32_t task_wc,
                                const uint32_t *mesh_words, uint32_t mesh_wc,
                                const uint32_t *fs_words, uint32_t fs_wc);
void p_vk_stage_runner_run_gfx_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                               const uint32_t *vs_words, uint32_t vs_wc,
                               const uint32_t *fs_words, uint32_t fs_wc);
void p_vk_stage_runner_run_comp_pipe(const p_vk_stage_runner_env_t *env, const vk_comp_compile_job_t *jp,
                                const uint32_t *cs_words, uint32_t cs_wc);
int  p_vk_stage_runner_run_rt_stage(const p_vk_stage_runner_env_t *env, const vk_rt_stage_compile_req_t *req,
                               const uint32_t *words, uint32_t wc, uint32_t lib_slot, uint32_t lib_gen);
int  p_vk_stage_runner_run_rt_mono(const p_vk_stage_runner_env_t *env, const p_vk_kit_spirv_rt_mono_req_t *req,
                                   uint32_t lib_slot, uint32_t lib_gen);

/* Internal utility PSO compilers */
int p_vk_stage_runner_run_blit_pipe(const p_vk_stage_runner_env_t *env, const vk_internal_pso_job_t *j);
int p_vk_stage_runner_run_clear_pipe(const p_vk_stage_runner_env_t *env, const vk_internal_pso_job_t *j);
int p_vk_stage_runner_run_standin_pipe(const p_vk_stage_runner_env_t *env, const vk_standin_pso_job_t *j);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_STAGE_RUNNER_H */
