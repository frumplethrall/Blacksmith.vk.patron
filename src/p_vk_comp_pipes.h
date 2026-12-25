/*
 * Blacksmith/patrons/patron_vk/src/p_vk_comp_pipes.h
 * Layer-1b leaf deep module: Vulkan Compute Pipeline LRU, content-addressed
 * physical slot sharing, workgroup cache, and compute Spec-Constant UBO table.
 *
 * Pure C11 — opaque p_vk_comp_pipes_t, ZERO peer .h includes, ZERO header inlines,
 * explicit DI via p_vk_comp_pipes_deps_t.
 */
#ifndef P_VK_COMP_PIPES_H
#define P_VK_COMP_PIPES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_kit_pipe              p_vk_kit_pipe_t;
typedef struct bs_forge_frame_contract_v1 bs_forge_frame_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct p_vk_shader_sched               p_vk_shader_sched_t;
typedef struct p_vk_descriptors               p_vk_descriptors_t;
typedef struct vk_create_compute_pipe_pkt vk_create_compute_pipe_pkt_t;

typedef struct p_vk_comp_pipes p_vk_comp_pipes_t;

typedef struct p_vk_comp_pipes_deps {
    p_vk_kit_pipe_t        *pipes;
    p_vk_shader_sched_t          *comp;
    const p_vk_descriptors_t    *desc;
    const bs_forge_frame_contract_v1_t *frame;
    int                                 no_spec_ubo;
    struct bs_core_cmd_enc            *(*get_enc)(void *cb_ctx);
    uint64_t               (*get_frame_n)(void *cb_ctx);
    void                   *cb_ctx;
} p_vk_comp_pipes_deps_t;

p_vk_comp_pipes_t *p_vk_comp_pipes_create(const p_vk_comp_pipes_deps_t *deps);
void           p_vk_comp_pipes_destroy(p_vk_comp_pipes_t *cm);

uint32_t p_vk_comp_pipes_alloc_id(p_vk_comp_pipes_t *cm);
void     p_vk_comp_pipes_create_cpso(p_vk_comp_pipes_t *cm, const vk_create_compute_pipe_pkt_t *p);
void     p_vk_comp_pipes_ensure_cpso(p_vk_comp_pipes_t *cm, uint32_t vcpso_id,
                                 uint32_t *out_slot, uint32_t *out_gen);
void     p_vk_comp_pipes_destroy_cpso(p_vk_comp_pipes_t *cm, uint32_t vcpso_id);
int      p_vk_comp_pipes_get_wg(const p_vk_comp_pipes_t *cm, uint32_t vcpso_id, uint32_t out_wg[3]);
int      p_vk_comp_pipes_has_dispatch_base(const p_vk_comp_pipes_t *cm, uint32_t vcpso_id);
uint32_t p_vk_comp_pipes_get_mod_id(const p_vk_comp_pipes_t *cm, uint32_t vcpso_id);
void     p_vk_comp_pipes_emit_spec_ubo(const p_vk_comp_pipes_t *cm, uint32_t cur_vcpso_id, uint32_t phys_slot);
uint32_t p_vk_comp_pipes_spec_ubo_count(const p_vk_comp_pipes_t *cm);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_COMP_PIPES_H */
