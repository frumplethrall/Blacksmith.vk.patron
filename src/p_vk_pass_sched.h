/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_sched.h
 * Layer-2a deep module: Render-Graph DAG pass parser, wavefront scheduler,
 * disjoint shadow-atlas depth-rect-copy analyzer, fullscreen copy verifier,
 * and trailing dead-copy fusion lookahead.
 * Pure C11 — opaque p_vk_pass_sched_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef P_VK_PASS_SCHED_H
#define P_VK_PASS_SCHED_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_kit_buffer                p_vk_kit_buffer_t;
typedef struct bs_anvil                       bs_anvil_t;
typedef struct bs_forge_frame_hsr_deferred_v1 bs_forge_frame_hsr_deferred_v1_t;
typedef struct p_vk_images                    p_vk_images_t;
typedef struct p_vk_descriptors       p_vk_descriptors_t;
typedef struct p_vk_renderpass         p_vk_renderpass_t;
typedef struct p_vk_gfx_pipes        p_vk_gfx_pipes_t;
typedef struct vk_gpso_info      vk_gpso_info_t;
typedef struct vk_cmd_liveness   vk_cmd_liveness_t;
typedef struct vk_cmd_hdr          vk_cmd_hdr_t;
typedef struct vk_cmd_begin_pass   vk_cmd_begin_pass_t;
typedef struct vk_hazard_read_mask vk_hazard_read_mask_t;
typedef struct bs_nibbler          bs_nibbler_t;

typedef struct p_vk_pass_sched p_vk_pass_sched_t;

typedef struct p_vk_pass_sched_deps {
    const p_vk_kit_buffer_t                *mm;
    bs_anvil_t                             *rg;
    const bs_forge_frame_hsr_deferred_v1_t *hsr_def;
    const p_vk_images_t                    *tex;
    const p_vk_descriptors_t     *desc;
    const p_vk_renderpass_t       *rp;
    const p_vk_gfx_pipes_t      *pso;
    const vk_cmd_liveness_t *liveness;
    bs_nibbler_t            *nibbler;
    uint32_t (*get_swap_fmt)(void *cb_ctx);
    void     (*get_display_dim)(void *cb_ctx, uint32_t *out_w, uint32_t *out_h);
    void    *cb_ctx;
} p_vk_pass_sched_deps_t;

typedef struct vk_dcopy_query {
    uint32_t depth_slot;
    uint32_t ds0;
    int      has_dyn0;
    uint32_t dyn0;
    float    vp_x, vp_y, vp_w, vp_h;
    int32_t  sc_x, sc_y;
    uint32_t sc_w, sc_h;
} vk_dcopy_query_t;

typedef struct vk_dcopy_rects {
    uint32_t src_vtex;
    uint32_t src_gen;
    int32_t  rx0, ry0;
    int32_t  dx0, dy0;
    int32_t  dw, dh;
} vk_dcopy_rects_t;

typedef struct vk_fscopy_query {
    const vk_gpso_info_t *hg;
    uint32_t vw, vh;
    float    vp_x, vp_y, vp_w, vp_h;
    uint32_t vb0_vbuf, vb0_off;
    int      is_idx;
    uint32_t ib_vbuf, ib_off, ib_u32;
    uint32_t draw_cnt, first_idx, first_vtx;
    int32_t  vtx_off;
    const uint32_t *ds_ids;   /* 4 entries */
    const uint32_t *dyn_offs; /* dyn_cnt entries (up to 8) */
    uint32_t dyn_cnt;
} vk_fscopy_query_t;

typedef struct vk_dead_copy_query {
    const uint8_t  *base;
    uint32_t        byte_len;
    uint32_t        after_p0_off;
    uint32_t        src_vtex;
    uint32_t        vw, vh;
    uint32_t                     fmt_a;
    const vk_hazard_read_mask_t *p0_read_mask;
    int                          p0_reads_unknown;
    const uint32_t *bound_ds;      /* 8 entries */
    const uint32_t *bound_comp_ds; /* 8 entries */
} vk_dead_copy_query_t;

typedef struct vk_dead_copy_result {
    uint32_t dst_vtex;
    uint32_t dst_gen;
    uint32_t dst_fmt;
    uint32_t copy_off;
} vk_dead_copy_result_t;

p_vk_pass_sched_t *p_vk_pass_sched_create(const p_vk_pass_sched_deps_t *deps);
void               p_vk_pass_sched_destroy(p_vk_pass_sched_t *an);

/* Pure geometry & format helpers */
uint8_t  p_vk_pass_sched_is_fullscreen_tri_bytes(const void *ptr, uint32_t byte_size);
int      p_vk_pass_sched_rects_overlap(int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1,
                                       int32_t bx0, int32_t by0, int32_t bx1, int32_t by1);
int      p_vk_pass_sched_is_img_render_barrier(const vk_cmd_hdr_t *ch);
uint32_t p_vk_pass_sched_vtex_mtl_fmt(const p_vk_pass_sched_t *an, uint32_t vtex, uint32_t bp_fmt);

/* Analysis queries */
int p_vk_pass_sched_resolve_dcopy_rects(const p_vk_pass_sched_t *an,
                                        const vk_dcopy_query_t *q,
                                        vk_dcopy_rects_t *out);
int p_vk_pass_sched_verify_fullscreen_copy(const p_vk_pass_sched_t *an,
                                           const vk_fscopy_query_t *q);
int p_vk_pass_sched_find_trailing_dead_copy(const p_vk_pass_sched_t *an,
                                            const vk_dead_copy_query_t *q,
                                            vk_dead_copy_result_t *out);

typedef struct p_vk_pass_sched_stats {
    uint64_t dag_calls;
    uint64_t dag_reordered;
    uint64_t dag_bail_short;
    uint64_t dag_bail_no_gain;
    uint64_t dag_bail_len_mismatch;
    uint64_t dag_windows_capped;
    uint32_t dag_max_window_passes;
    uint32_t pad_;
    uint64_t hsr_reordered;
    uint64_t hsr_opaque_hoisted;
} p_vk_pass_sched_stats_t;

/* Schedules [0..dag_prefix) of `base` (keeping [dag_prefix..byte_len) appended untouched).
 * Returns 1 and writes *out_base / *out_len iff scheduling reordered at least one window;
 * returns 0 (zero-copy) if no reordering benefited. */
int  p_vk_pass_sched_schedule_prefix(p_vk_pass_sched_t *an, const uint8_t *base,
                                     uint32_t dag_prefix, uint32_t byte_len,
                                     const uint8_t **out_base, uint32_t *out_len);
void p_vk_pass_sched_get_stats(const p_vk_pass_sched_t *an, p_vk_pass_sched_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_PASS_SCHED_H */
