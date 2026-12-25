/*
 * Blacksmith/patrons/patron_vk/src/p_vk_util_pipes.h
 * Layer-1b-leaf opaque cache owned by p_vk_gfx_pipes for lazy internal Metal PSOs
 * (stand-in, blit, clear-attachment), deduplicated static stencil DS states,
 * and Spec-Constant UBO layout helpers.
 *
 * Pure C11 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_UTIL_PIPES_H
#define P_VK_UTIL_PIPES_H

#include "p_vk_kit_spirv.h"
#include "p_vk_internal.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_kit_pipe  p_vk_kit_pipe_t;
typedef struct bs_core_mem    bs_mem_t;
typedef struct p_vk_util_pipes   p_vk_util_pipes_t;

typedef struct vk_spec_ubo_data {
    uint8_t  enabled;
    uint8_t  count;
    uint16_t pad_;
    uint64_t vals[P_VK_BIND_MAX_SPECS];
} vk_spec_ubo_data_t;

typedef struct p_vk_util_pipes_deps {
    p_vk_kit_pipe_t *pipes;
    bs_mem_t        *mem;
    int     (*submit_async)(void *cb_ctx, uint32_t job_kind, const void *data, uint32_t len);
    void     *cb_ctx;
    uint32_t  job_compile_standin;
    uint32_t  job_compile_blit;
    uint32_t  job_compile_clear;
    uint32_t  job_create_ds_stencil;
} p_vk_util_pipes_deps_t;

p_vk_util_pipes_t *p_vk_util_pipes_create(const p_vk_util_pipes_deps_t *deps);
void            p_vk_util_pipes_destroy(p_vk_util_pipes_t *c);

/* Lazy internal PSO caches */
uint16_t p_vk_util_pipes_get_standin(p_vk_util_pipes_t *c, uint32_t color_fmt,
                                  uint32_t extra_cnt, const uint32_t *extra_fmts,
                                  uint32_t sc, uint32_t depth_only, uint32_t is_mesh,
                                  uint32_t *out_gen);
uint32_t p_vk_util_pipes_get_blit(p_vk_util_pipes_t *c, vk_blit_pso_kind_t kind,
                               uint32_t mtl_fmt, uint32_t *out_gen);
uint32_t p_vk_util_pipes_get_clear(p_vk_util_pipes_t *c, const vk_clear_pso_desc_t *desc,
                                uint32_t *out_gen);

/* Deduplicated 235-slot static stencil depth-stencil state cache */
int p_vk_util_pipes_is_static_stencil_slot(uint32_t slot);
int p_vk_util_pipes_alloc_static_stencil(p_vk_util_pipes_t *c, const vk_create_ds_stencil_pkt_t *in_dsp,
                                      uint32_t avoid_slot0, uint32_t avoid_slot1,
                                      uint32_t *out_slot, uint32_t *out_gen);
int p_vk_util_pipes_get_static_stencil(const p_vk_util_pipes_t *c, uint32_t slot,
                                    vk_create_ds_stencil_pkt_t *out_desc);
int p_vk_util_pipes_stencil_gen_matches(const p_vk_util_pipes_t *c, uint32_t slot, uint32_t gen);

/* Pure Spec-Constant UBO helpers */
int  vk_pso_buf23_free(uint32_t argbuf_set_mask, const p_vk_kit_spirv_bind_entry_t *bm, uint32_t bm_cnt,
                       const uint32_t *words, uint32_t wc);
void vk_pso_fill_spec_ubo_data(const p_vk_kit_spirv_spec_ubo_layout_t *lay,
                               const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_cnt,
                               vk_spec_ubo_data_t *dst);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_UTIL_PIPES_H */
