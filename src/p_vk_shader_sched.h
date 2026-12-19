/*
 * Blacksmith/patrons/patron_vk/src/p_vk_shader_sched.h
 * Layer-1a opaque deep module owning Vulkan SPIR-V shader modules, content-addressed
 * stage MTLLibrary cache, compile fence slab, workgroup cache, and multi-tier
 * SPIR-V->AIR/MSL worker pool (including folded scheduling predicates).
 *
 * Pure C11 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_SHADER_SCHED_H
#define P_VK_SHADER_SCHED_H

#include "p_vk_stage_runner.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VK_MAX_SHADERS 65536u
#define VK_FENCE_NONE  0xFFFFFFFFu

typedef struct bs_forge_frame_contract_v1 bs_forge_frame_contract_v1_t;
typedef struct bs_forge_temper_service_v1 bs_forge_temper_service_v1_t;
struct bs_forge_services_v1;
struct bs_core_cmd;
struct bs_core_cmd_enc;
typedef struct p_vk_shader_sched p_vk_shader_sched_t;
typedef struct vk_cmd_push_const vk_cmd_push_const_t;

/* Read-only snapshot DTO of a SPIR-V shader module's analyzed metadata. */
typedef struct vk_shader_meta {
    uint64_t                spv_hash;
    uint32_t                word_count;
    uint8_t                 in_use;
    uint8_t                 has_side_effects;
    uint8_t                 has_discard;
    uint8_t                 is_ndc_passthrough;
    uint8_t                 is_depth_rect_copy;
    uint8_t                 uses_draw_id;
    uint8_t                 uses_cull_dist;
    uint8_t                 has_xfb;
    uint8_t                 used_set_mask;
    uint8_t                 cc_fs_kind;
    uint8_t                 cc_fs_set;
    uint8_t                 cc_fs_bnd;
    uint8_t                 cc_vs_kind;
    uint8_t                 cc_vs_ubo_set;
    uint8_t                 cc_vs_ubo_bnd;
    uint8_t                 cc_vs_mat_cnt;
    uint16_t                cc_vs_mat_off[2];
    p_vk_kit_spirv_filter_meta_t pfx_filter;
} vk_shader_meta_t;

typedef struct p_vk_shader_sched_deps {
    const struct bs_forge_services_v1  *svc;
    const bs_forge_temper_service_v1_t *temper_svc;
    p_vk_kit_pipe_t                    *pipes;
    const bs_forge_frame_contract_v1_t *frame;
    struct bs_core_cmd                 *core_cmd;
    bs_mem_t                           *mem;
    bs_nibbler_t                       *nibbler;
    uint32_t                core_caps_flags;
    uint32_t                core_hw_features;
    p_vk_disk_cache_t        *pcache;
    void                   *host_ctx;
    uint32_t              (*claim_workers)(void *host_ctx, uint32_t max_n);
    void                  (*release_workers)(void *host_ctx, uint32_t n);
    int                   (*submit_async)(void *host_ctx, uint32_t target_subsys_id,
                                          uint32_t job_kind, const void *data, uint32_t len);
    uint32_t                subsys_id;
    uint32_t                job_kind_pipe;
    uint32_t                job_kind_comp;
    int                   (*want_capture_bundles)(void *cb_ctx);
    void                  (*on_capture_bundle)(void *cb_ctx, const p_vk_shader_sched_bundle_info_t *info);
    void                   *diag_cb_ctx;
    p_vk_shader_sched_cfg_t       cfg;
} p_vk_shader_sched_deps_t;

typedef struct p_vk_shader_sched_stats {
    uint32_t air_libs_ok;
    uint32_t msl_libs_ok;
    uint32_t noop_air_fallbacks;
    uint32_t lib_cache_hits;
    uint32_t lib_cache_misses;
    uint32_t smelter_compiled_ok;
    uint32_t smelter_rejected;
    uint32_t metal_compile_failed;
    uint32_t silent_drops;
    uint32_t last_reject_code;
    uint32_t last_reject_line;
    char     last_reject_reason[48];
    char     last_reject_detail[128];
    uint32_t gameplay_mode_active;
    uint32_t urgent_boosts;
    uint32_t rt_queries_total;
    uint32_t rt_queries_specialized;
} p_vk_shader_sched_stats_t;

p_vk_shader_sched_t *p_vk_shader_sched_create(const p_vk_shader_sched_deps_t *deps);
void           p_vk_shader_sched_shutdown_pool(p_vk_shader_sched_t *c);
void           p_vk_shader_sched_destroy(p_vk_shader_sched_t *c);

int      p_vk_shader_sched_use_spvc(const p_vk_shader_sched_t *c);
uint32_t p_vk_shader_sched_push_buf_idx(const p_vk_shader_sched_t *c);
void     p_vk_shader_sched_emit_push_const(const p_vk_shader_sched_t *c,
                                     const bs_forge_frame_contract_v1_t *frame,
                                     struct bs_core_cmd_enc *enc, const uint8_t *push_buf, uint32_t push_len);
int      p_vk_shader_sched_apply_push_const(const p_vk_shader_sched_t *c,
                                      const bs_forge_frame_contract_v1_t *frame,
                                      struct bs_core_cmd_enc *enc, const vk_cmd_push_const_t *pc,
                                      uint32_t cmd_size, uint8_t push_buf[256], uint32_t *io_push_len);
int      p_vk_shader_sched_timing_enabled(const p_vk_shader_sched_t *c);
double p_vk_shader_sched_timing_ms(void);
void   p_vk_shader_sched_get_stats(const p_vk_shader_sched_t *c, p_vk_shader_sched_stats_t *out_stats);
void     p_vk_shader_sched_dump_air_stats(const p_vk_shader_sched_t *c);
uint32_t p_vk_shader_sched_format_air_stats(const p_vk_shader_sched_t *c, char *out_buf, uint32_t out_cap);
uint32_t p_vk_shader_sched_format_backend_status(const p_vk_shader_sched_t *c, char *out_buf, uint32_t out_cap);

/* Hashing utilities */
uint64_t p_vk_shader_sched_spv_hash_words(const uint32_t *w, uint32_t n);

/* Shader module table */
uint32_t        p_vk_shader_sched_alloc_shader_id(p_vk_shader_sched_t *c);
void            p_vk_shader_sched_create_shader(p_vk_shader_sched_t *c, uint32_t mod_id,
                                          const uint32_t *words, uint32_t word_count);
void            p_vk_shader_sched_create_shader_chunk(p_vk_shader_sched_t *c, uint32_t mod_id,
                                                uint32_t total_words, uint32_t word_offset,
                                                uint32_t chunk_words, const uint32_t *words);
void            p_vk_shader_sched_destroy_shader(p_vk_shader_sched_t *c, uint32_t mod_id);
void            p_vk_shader_sched_shader_add_ref(p_vk_shader_sched_t *c, uint32_t mod_id);
void            p_vk_shader_sched_shader_release_ref(p_vk_shader_sched_t *c, uint32_t mod_id);
void            p_vk_shader_sched_reap_retired(p_vk_shader_sched_t *c);
int             p_vk_shader_sched_get_shader_meta(const p_vk_shader_sched_t *c, uint32_t mod_id, vk_shader_meta_t *out_meta);
const uint32_t *p_vk_shader_sched_shader_words(const p_vk_shader_sched_t *c, uint32_t mod_id, uint32_t *out_wc);
uint64_t        p_vk_shader_sched_shader_hash(const p_vk_shader_sched_t *c, uint32_t mod_id);

/* Stage library cache & direct library emission */
uint32_t p_vk_shader_sched_alloc_lib_slot(p_vk_shader_sched_t *c, uint32_t *out_gen);
int      p_vk_shader_sched_lib_slot_alive(const p_vk_shader_sched_t *c, uint32_t slot, uint32_t gen);
int      p_vk_shader_sched_stage_lib_lookup_or_alloc(p_vk_shader_sched_t *c, uint64_t lo, uint64_t hi,
                                               uint32_t *out_slot, uint32_t *out_gen);
int      p_vk_shader_sched_emit_air_lib(p_vk_shader_sched_t *c, uint32_t slot, uint32_t gen,
                                  const uint8_t *air, uint32_t alen);

/* Compile fences, workgroups, throttling, boost & synchronization */
void     p_vk_shader_sched_set_fences(p_vk_shader_sched_t *c, volatile uint32_t *slab, uint32_t count);
void     p_vk_shader_sched_signal_fence(p_vk_shader_sched_t *c, uint32_t fence_slot);
void     p_vk_shader_sched_set_cs_wg(p_vk_shader_sched_t *c, uint32_t pso_slot, uint32_t pso_gen, const uint32_t wg[3]);
void     p_vk_shader_sched_get_cs_wg(const p_vk_shader_sched_t *c, uint32_t pso_slot, uint32_t out_wg[3]);
uint32_t p_vk_shader_sched_inflight(const p_vk_shader_sched_t *c);
int      p_vk_shader_sched_has_mesh_ovf(const p_vk_shader_sched_t *c);
void     p_vk_shader_sched_wait_idle(p_vk_shader_sched_t *c);
int      p_vk_shader_sched_wait_pcache_sig(p_vk_shader_sched_t *c, uint64_t sig, uint32_t timeout_ms);
void     p_vk_shader_sched_on_present_cadence(p_vk_shader_sched_t *c);
void     p_vk_shader_sched_boost_pso(p_vk_shader_sched_t *c, int is_comp, uint32_t pso_slot);

/* Compile job submission & async execution */
int p_vk_shader_sched_submit_pipe_job(p_vk_shader_sched_t *c, const vk_pipe_compile_job_t *job);
int p_vk_shader_sched_submit_comp_job(p_vk_shader_sched_t *c, const vk_comp_compile_job_t *job);
int p_vk_shader_sched_on_async_pipe_job(p_vk_shader_sched_t *c, const vk_pipe_compile_job_t *job);
int p_vk_shader_sched_on_async_comp_job(p_vk_shader_sched_t *c, const vk_comp_compile_job_t *job);
int p_vk_shader_sched_run_blit_pipe(p_vk_shader_sched_t *c, const vk_internal_pso_job_t *job);
int p_vk_shader_sched_run_clear_pipe(p_vk_shader_sched_t *c, const vk_internal_pso_job_t *job);
int p_vk_shader_sched_run_standin_pipe(p_vk_shader_sched_t *c, const vk_standin_pso_job_t *job);
int p_vk_shader_sched_emit_util_lib(p_vk_shader_sched_t *c, uint32_t util_kind, uint32_t lib_slot,
                              uint32_t msl_ver, int try_air);
int p_vk_shader_sched_boot_util_cpso(p_vk_shader_sched_t *c, uint32_t util_kind, uint32_t lib_slot,
                               uint32_t cpso_slot, const char *cs_entry, int try_air);
int p_vk_shader_sched_scan_rt_stage(p_vk_shader_sched_t *c, uint32_t mod_id, uint32_t stage,
                                    const char *entry_name, p_vk_kit_spirv_rt_stage_info_t *out);
int p_vk_shader_sched_run_rt_stage(p_vk_shader_sched_t *c, const vk_rt_stage_compile_req_t *req,
                                 uint32_t *out_lib_slot, uint32_t *out_lib_gen);
int p_vk_shader_sched_run_rt_mono(p_vk_shader_sched_t *c, const vk_rt_mono_compile_req_t *req,
                                  uint32_t *out_lib_slot, uint32_t *out_lib_gen);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_SHADER_SCHED_H */
