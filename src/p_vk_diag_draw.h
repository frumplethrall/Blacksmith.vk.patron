/*
 * Blacksmith/patrons/patron_vk/src/p_vk_diag_draw.h
 * Layer-2b opaque sibling helper: Filtered per-draw VB/IB/UBO/push-constant
 * micro-slice tracker and dumper (draw_slices_<tag>.txt).
 *
 * Pure C23 — opaque p_vk_diag_draw_t, ZERO mutexes, ZERO static inline,
 * ZERO peer .h includes.
 */
#ifndef P_VK_DIAG_DRAW_H
#define P_VK_DIAG_DRAW_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_core_mem         bs_mem_t;
typedef struct p_vk_descriptors    p_vk_descriptors_t;
typedef struct vk_diag_dump_ctx    vk_diag_dump_ctx_t;
typedef struct vk_cmd_hdr          vk_cmd_hdr_t;
typedef struct vk_gpso_info        vk_gpso_info_t;

typedef struct p_vk_diag_draw p_vk_diag_draw_t;

p_vk_diag_draw_t *p_vk_diag_draw_create(bs_mem_t *mem);
void              p_vk_diag_draw_destroy(p_vk_diag_draw_t *dd);
void              p_vk_diag_draw_begin_frame(p_vk_diag_draw_t *dd);
void              p_vk_diag_draw_on_begin_pass(p_vk_diag_draw_t *dd, uint32_t pass_seq,
                                               uint32_t color_vtex, uint32_t depth_vtex,
                                               uint32_t vw, uint32_t vh);
void              p_vk_diag_draw_on_bind_pipe(p_vk_diag_draw_t *dd, uint32_t pso_vid,
                                              const vk_gpso_info_t *hg);
void              p_vk_diag_draw_on_cmd(p_vk_diag_draw_t *dd, const p_vk_descriptors_t *desc,
                                        const vk_cmd_hdr_t *h);
void              p_vk_diag_draw_dump(p_vk_diag_draw_t *dd, const vk_diag_dump_ctx_t *ctx,
                                      const char *out_dir, const char *tag);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_DIAG_DRAW_H */
