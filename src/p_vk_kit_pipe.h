/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_pipe.h
 * Layer-1 deep Kit: Vulkan Patron Option A pipeline, shader library, depth-stencil,
 * binary function, VFT/IFT, and ML-PSO handle table over "forge.shader.v1" + "forge.pso.v1".
 *
 * Pure C23 — opaque p_vk_kit_pipe_t, 0 header inlines, 0 mutable globals,
 * ZERO bs_core.h / bs_mem.h / peer p_vk_*.h includes.
 */
#ifndef P_VK_KIT_PIPE_H
#define P_VK_KIT_PIPE_H

#include "bs_core_abi.h"
#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_shader_service_v1 bs_forge_shader_service_v1_t;
typedef struct bs_forge_pso_service_v1    bs_forge_pso_service_v1_t;
typedef struct bs_forge_sync_service_v1   bs_forge_sync_service_v1_t;
typedef struct p_vk_kit_pipe              p_vk_kit_pipe_t;

/* Lifecycle & global compile controls */
p_vk_kit_pipe_t *p_vk_kit_pipe_create(const bs_forge_shader_service_v1_t *shader_svc,
                                      const bs_forge_pso_service_v1_t    *pso_svc,
                                      const bs_forge_sync_service_v1_t   *sync_svc);
void p_vk_kit_pipe_request_stop(p_vk_kit_pipe_t *kp);
void p_vk_kit_pipe_destroy(p_vk_kit_pipe_t *kp);
void p_vk_kit_pipe_flush_compiles(const p_vk_kit_pipe_t *kp);
void p_vk_kit_pipe_get_build_stats(const p_vk_kit_pipe_t *kp, bs_core_shader_build_stats_t *out);

/* Async library & PSO submissions (publish Option A handles & wake waiters) */
int  p_vk_kit_pipe_submit_lib(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen,
                              uint32_t is_air_flags, uint32_t msl_ver,
                              const void *code_bytes, uint32_t code_len);
int  p_vk_kit_pipe_submit_pso(p_vk_kit_pipe_t *kp, const bs_core_pso_desc_t *desc,
                              const bs_core_spec_const_t *vs_specs, uint32_t vs_cnt,
                              const bs_core_spec_const_t *fs_specs, uint32_t fs_cnt);
int  p_vk_kit_pipe_submit_mesh_pso(p_vk_kit_pipe_t *kp, const bs_core_mesh_pso_desc_t *desc,
                                   const bs_core_spec_const_t *obj_specs, uint32_t obj_cnt,
                                   const bs_core_spec_const_t *mesh_specs, uint32_t mesh_cnt,
                                   const bs_core_spec_const_t *fs_specs, uint32_t fs_cnt);
int  p_vk_kit_pipe_submit_cpso(p_vk_kit_pipe_t *kp, const bs_core_compute_pso_desc_t *desc,
                               const bs_core_spec_const_t *cs_specs, uint32_t cs_cnt);
void p_vk_kit_pipe_fail_pso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
void p_vk_kit_pipe_fail_cpso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);

/* Synchronous depth-stencil, GPL/RT linking, function tables & ML PSOs */
int  p_vk_kit_pipe_create_ds_basic(p_vk_kit_pipe_t *kp, const bs_core_ds_desc_t *desc);
int  p_vk_kit_pipe_create_ds(p_vk_kit_pipe_t *kp, const bs_core_ds_stencil_desc_t *desc);
int  p_vk_kit_pipe_compile_bin(p_vk_kit_pipe_t *kp, const bs_core_binary_func_desc_t *desc,
                               const bs_core_spec_const_t *specs, uint32_t spec_cnt);
int  p_vk_kit_pipe_create_linked_pso(p_vk_kit_pipe_t *kp, const bs_core_linked_pso_desc_t *desc);
int  p_vk_kit_pipe_create_linked_cpso(p_vk_kit_pipe_t *kp,
                                      const bs_core_linked_compute_pso_desc_t *desc);
int  p_vk_kit_pipe_create_vft(p_vk_kit_pipe_t *kp, const bs_core_vis_func_table_desc_t *desc);
int  p_vk_kit_pipe_create_ift(p_vk_kit_pipe_t *kp, const bs_core_rt_isect_table_desc_t *desc);
int  p_vk_kit_pipe_install_ml_pso(p_vk_kit_pipe_t *kp, const bs_core_ml_pso_desc_t *desc,
                                  uint64_t *out_intermediates_bytes);

/* Unified deferred destruction by BS_CORE_SLOT_* kind */
void p_vk_kit_pipe_destroy_kind(p_vk_kit_pipe_t *kp, uint32_t slot_kind,
                                uint32_t slot, uint32_t gen, uint64_t retire_frame);

/* Option A handle resolvers (wait_resolve blocks via Bellows futex until published/failed/stop) */
bs_pso_id    p_vk_kit_pipe_resolve_pso(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_pso_id    p_vk_kit_pipe_wait_resolve_pso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_cpso_id   p_vk_kit_pipe_resolve_cpso(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_cpso_id   p_vk_kit_pipe_wait_resolve_cpso(p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_ds_id     p_vk_kit_pipe_resolve_ds(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_vft_id    p_vk_kit_pipe_resolve_vft(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_ift_id    p_vk_kit_pipe_resolve_ift(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);
bs_ml_pso_id p_vk_kit_pipe_resolve_ml_pso(const p_vk_kit_pipe_t *kp, uint32_t slot, uint32_t gen);

/* Command-encoder Option A descriptor resolvers (single source of OOB/standin/wait policy) */
void       p_vk_kit_pipe_resolve_pso_ids(p_vk_kit_pipe_t *kp, const bs_core_set_pso_t *p,
                                         bs_core_cmd_set_pso_ids_t *out);
void       p_vk_kit_pipe_resolve_ds_ids(const p_vk_kit_pipe_t *kp, const bs_core_set_ds_t *d,
                                        bs_core_cmd_set_ds_ids_t *out);
bs_cpso_id p_vk_kit_pipe_resolve_dispatch_cpso(p_vk_kit_pipe_t *kp, const bs_core_dispatch_t *dp,
                                               uint32_t *out_diag_oob);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_PIPE_H */
