/*
 * Blacksmith/patrons/patron_vk/src/p_vk_rt_pipes.h
 * Layer-2a opaque deep module owning Vulkan Ray Tracing Acceleration Structure
 * GPU-ID mapping, GPU VkAccelerationStructureInstanceKHR -> Metal TLAS instance
 * translation, AS build/refit/copy/compact command execution, and
 * VK_KHR_ray_tracing_pipeline lifecycle, SBT handles, and direct/indirect dispatch.
 *
 * Pure C23 — opaque p_vk_rt_pipes_t, ZERO peer .h includes, ZERO header inlines,
 * ZERO struct bodies or locks in header, explicit DI via p_vk_rt_pipes_deps_t.
 */
#ifndef P_VK_RT_PIPES_H
#define P_VK_RT_PIPES_H

#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct bs_forge_frame_contract_v1   bs_forge_frame_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct bs_core_rt_build_desc        bs_core_rt_build_desc_t;
typedef struct bs_core_rt_build_ids         bs_core_rt_build_ids_t;
typedef struct bs_core_rt_geom_ids          bs_core_rt_geom_ids_t;
typedef struct bs_nibbler              bs_nibbler_t;
typedef struct bs_vk_bulk_ref          bs_vk_bulk_ref_t;
typedef struct bs_anvil                bs_anvil_t;
typedef struct p_vk_kit_buffer         p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe           p_vk_kit_pipe_t;
typedef struct p_vk_shader_sched             p_vk_shader_sched_t;
typedef struct p_vk_descriptors             p_vk_descriptors_t;
typedef struct p_vk_kit_sync         p_vk_kit_sync_t;
typedef struct vk_pass_hazards         vk_pass_hazards_t;
typedef struct vk_cmd_rt_op            vk_cmd_rt_op_t;
typedef struct vk_create_rt_pipe_pkt   vk_create_rt_pipe_pkt_t;
typedef struct vk_cmd_trace_rays       vk_cmd_trace_rays_t;
typedef struct vk_cmd_trace_rays_ind   vk_cmd_trace_rays_ind_t;

typedef struct p_vk_rt_pipes p_vk_rt_pipes_t;

typedef struct p_vk_rt_pipes_deps {
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_frame_contract_v1_t   *frame;
    p_vk_kit_buffer_t                    *mm;
    p_vk_kit_pipe_t                      *pipes;
    bs_nibbler_t           *nibbler;
    bs_anvil_t             *rg;
    p_vk_shader_sched_t          *comp;
    p_vk_descriptors_t          *desc;
    p_vk_kit_sync_t      *sync;
    vk_pass_hazards_t      *hazards;

    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t           (*get_frame_n)(void *cb_ctx);
    const void        *(*uma_ptr)(void *cb_ctx, const bs_vk_bulk_ref_t *ref);
    void               (*quiesce)(void *cb_ctx, uint32_t flags);
    void               (*on_comp_dirty)(void *cb_ctx);
    void               (*sync_ycbcr)(void *cb_ctx);
    void              *cb_ctx;
} p_vk_rt_pipes_deps_t;

p_vk_rt_pipes_t *p_vk_rt_pipes_create(const p_vk_rt_pipes_deps_t *deps);
void              p_vk_rt_pipes_destroy(p_vk_rt_pipes_t *rt);

/* Acceleration-structure Option A bs_as_id + Metal gpuResourceID tracking & build/op execution. */
uint32_t p_vk_rt_pipes_alloc_as_id(p_vk_rt_pipes_t *rt, uint32_t *out_gen);
void     p_vk_rt_pipes_free_as_id(p_vk_rt_pipes_t *rt, uint32_t slot, uint32_t gen);
void     p_vk_rt_pipes_set_as(p_vk_rt_pipes_t *rt, uint32_t slot, uint32_t gen,
                               bs_as_id as_id, uint64_t gpu_id,
                               uint64_t byte_size, uint8_t is_tlas_hint);
bs_as_id p_vk_rt_pipes_resolve_as(const p_vk_rt_pipes_t *rt, uint32_t slot, uint32_t gen);
void     p_vk_rt_pipes_resolve_build_ids(const p_vk_rt_pipes_t *rt,
                                          const bs_core_rt_build_desc_t *src,
                                          bs_core_rt_build_ids_t *dst,
                                          bs_core_rt_geom_ids_t *ext_geoms_or_null);
void     p_vk_rt_pipes_exec_as_op(p_vk_rt_pipes_t *rt, const vk_cmd_rt_op_t *c);

/* VK_KHR_ray_tracing_pipeline lifecycle, SBT handles, binding & trace dispatch. */
uint32_t p_vk_rt_pipes_alloc_pipe_id(p_vk_rt_pipes_t *rt);
int  p_vk_rt_pipes_create_pipe(p_vk_rt_pipes_t *rt, const vk_create_rt_pipe_pkt_t *pkt);
void p_vk_rt_pipes_destroy_pipe(p_vk_rt_pipes_t *rt, uint32_t vrt_id);
int  p_vk_rt_pipes_get_group_handles(const p_vk_rt_pipes_t *rt, uint32_t vrt_id,
                                      uint32_t first_group, uint32_t group_count,
                                      void *out_buf, uint32_t out_cap, uint32_t *out_bytes);
void p_vk_rt_pipes_bind_pipe(p_vk_rt_pipes_t *rt, uint32_t vrt_id);
void p_vk_rt_pipes_set_stack_size(p_vk_rt_pipes_t *rt, uint32_t stack_bytes);
void p_vk_rt_pipes_reset_cmdbuf_state(p_vk_rt_pipes_t *rt);
typedef struct vk_rt_pipe_info {
    uint32_t        vrt_id;
    uint32_t        pl_id;
    uint32_t        cpso_slot;
    uint32_t        cpso_gen;
    uint32_t        vft_slot;
    uint32_t        vft_gen;
    uint32_t        pipe_flags_rt;
    uint32_t        max_rec;
    uint32_t        stage_count;
    uint32_t        group_count;
    uint8_t         is_library;
    const uint8_t  *stage_types;
    const uint32_t *stage_mod_ids;
} vk_rt_pipe_info_t;

void p_vk_rt_pipes_trace_rays(p_vk_rt_pipes_t *rt, const vk_cmd_trace_rays_t *c,
                               const uint8_t push_buf[256]);
void p_vk_rt_pipes_trace_rays_indirect(p_vk_rt_pipes_t *rt, const vk_cmd_trace_rays_ind_t *c,
                                        const uint8_t push_buf[256]);
uint32_t p_vk_rt_pipes_cur_id(const p_vk_rt_pipes_t *rt);
int      p_vk_rt_pipes_get_info(const p_vk_rt_pipes_t *rt, uint32_t vrt_id, vk_rt_pipe_info_t *out_info);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_RT_PIPES_H */
