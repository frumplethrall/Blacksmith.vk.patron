/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_exec.h
 * Layer-2b deep module: TBDR Render-Pass execution engine — owns pass lifecycle,
 * MRT-superset coalescing, copy-fusion (Opt #1c), depth-rect blit (Opt #1),
 * fullscreen color-copy elision (Opt #1b), deferred clear folding (Opt #4),
 * dynamic-rendering MRT extra resolves, pass-format PSO compatibility, and
 * ring-exhaustion pass reopening.
 *
 * Pure C11 — opaque vk_pass_exec_t, ZERO peer .h includes, ZERO header inlines,
 * explicit DI via vk_pass_exec_deps_t.
 */
#ifndef VK_PASS_EXEC_H
#define VK_PASS_EXEC_H

#include "bs_core_abi.h"
#include "bs_abi_handles.h"
#include "p_vk_internal.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1     bs_forge_frame_contract_v1_t;
typedef struct bs_forge_frame_pass_fusion_v1  bs_forge_frame_pass_fusion_v1_t;
typedef struct bs_forge_shader_contract_v1    bs_forge_shader_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct p_vk_kit_buffer            p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe              p_vk_kit_pipe_t;
typedef struct bs_anvil            bs_anvil_t;
typedef struct bs_anvil_stream     bs_anvil_stream_t;
typedef struct bs_cast_vol            bs_cast_vol_t;
typedef struct bs_cast_vol_service_v1 bs_cast_vol_service_v1_t;
typedef struct p_vk_images          p_vk_images_t;
typedef struct p_vk_renderpass           p_vk_renderpass_t;
typedef struct p_vk_descriptors         p_vk_descriptors_t;
typedef struct p_vk_gfx_pipes          p_vk_gfx_pipes_t;
typedef struct p_vk_shader_sched         p_vk_shader_sched_t;
typedef struct p_vk_kit_sync     p_vk_kit_sync_t;
typedef struct vk_cmd_liveness     vk_cmd_liveness_t;
typedef struct p_vk_pass_sched     p_vk_pass_sched_t;
typedef struct vk_pass_hazards     vk_pass_hazards_t;
typedef struct vk_pass_prescan     vk_pass_prescan_t;
typedef struct vk_diag_capture     vk_diag_capture_t;
typedef struct vk_cmd_hdr          vk_cmd_hdr_t;
typedef struct vk_cmd_barrier      vk_cmd_barrier_t;
typedef struct vk_cmd_clear_att           vk_cmd_clear_att_t;
typedef struct vk_cmd_viewport            vk_cmd_viewport_t;
typedef struct vk_cmd_scissor             vk_cmd_scissor_t;
typedef struct vk_cmd_set_pass_ext        vk_cmd_set_pass_ext_t;
typedef struct vk_cmd_set_rendering_locs  vk_cmd_set_rendering_locs_t;
typedef struct bs_nibbler                 bs_nibbler_t;

typedef struct vk_pass_exec vk_pass_exec_t;

typedef struct vk_pass_exec_deps {
    const bs_forge_frame_contract_v1_t    *frame;
    const bs_forge_frame_pass_fusion_v1_t *pass_fusion;
    const bs_forge_shader_contract_v1_t   *shader_vt;
    p_vk_kit_buffer_t                  *mm;
    p_vk_kit_pipe_t                    *pipes;
    bs_anvil_t                         *rg;
    bs_anvil_stream_t      *anvil_stream;
    bs_cast_vol_t                  *vol;
    const bs_cast_vol_service_v1_t *vol_vt;
    p_vk_images_t           *tex;
    p_vk_renderpass_t            *rp;
    p_vk_descriptors_t          *desc;
    p_vk_gfx_pipes_t           *pso;
    const p_vk_shader_sched_t    *comp;
    p_vk_kit_sync_t      *sync;
    const vk_cmd_liveness_t *liveness;
    p_vk_pass_sched_t      *analysis;
    vk_pass_hazards_t      *hazards;
    vk_pass_prescan_t      *prescan;
    vk_diag_capture_t      *diag;
    bs_nibbler_t           *nibbler;

    int                     strict_sync;
    int                     tbdr_opt;

    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t           (*get_frame_n)(void *cb_ctx);
    uint32_t           (*get_flip_seq)(void *cb_ctx);
    void               (*get_display_dim)(void *cb_ctx, uint32_t *out_w, uint32_t *out_h);
    void               (*get_default_targets)(void *cb_ctx, uint32_t *out_rt_s, uint32_t *out_rt_g,
                                              uint32_t *out_d_s, uint32_t *out_d_g);
    void               (*resolve_int_msaa)(void *cb_ctx, const vk_int_resolve_desc_t *rd);
    void               (*sync_ycbcr)(void *cb_ctx);
    bs_rate_map_id     (*resolve_rate_map)(void *cb_ctx, uint32_t slot, uint32_t gen);
    void              *cb_ctx;
} vk_pass_exec_deps_t;

vk_pass_exec_t *vk_pass_exec_create(const vk_pass_exec_deps_t *deps);
void            vk_pass_exec_destroy(vk_pass_exec_t *pe);

/* Render-pass command handlers (Tell, Don't Ask) */
void vk_pass_exec_begin_pass(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                             const vk_cmd_hdr_t *h, const uint8_t *base,
                             uint32_t off, uint32_t byte_len,
                             uint32_t *io_off, const vk_cmd_hdr_t **io_hdr);
void vk_pass_exec_begin_pass_view(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                  const vk_cmd_hdr_t *h,
                                  uint32_t view_offset, uint32_t view_mask, int is_first_view,
                                  const uint8_t *base, uint32_t off, uint32_t byte_len,
                                  uint32_t *io_off, const vk_cmd_hdr_t **io_hdr);
void vk_pass_exec_end_view_slice(vk_pass_exec_t *pe);
void vk_pass_exec_end_pass(vk_pass_exec_t *pe);
void vk_pass_exec_end_rp_host(vk_pass_exec_t *pe);
void vk_pass_exec_clear_att(vk_pass_exec_t *pe, vk_gfx_state_t *st, const vk_cmd_clear_att_t *c);
void vk_pass_exec_set_pass_ext(vk_pass_exec_t *pe, const vk_cmd_set_pass_ext_t *c);
void vk_pass_exec_set_parallel_stitch(vk_pass_exec_t *pe, uint32_t enc_opts);
void vk_pass_exec_set_rendering_locs(vk_pass_exec_t *pe, vk_gfx_state_t *st, const vk_cmd_set_rendering_locs_t *c);
uint64_t vk_pass_exec_on_barrier(vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                 const vk_cmd_hdr_t *h, const vk_cmd_barrier_t *bc,
                                 uint64_t src_stg, uint64_t dst_stg,
                                 uint32_t mem_cnt, uint32_t img_cnt, uint32_t bflags);

/* Pass/PSO state transitions & low-level pass boundaries */
void vk_pass_exec_set_pso(vk_pass_exec_t *pe, const bs_core_set_pso_t *p);
void vk_pass_exec_note_draw(vk_pass_exec_t *pe, uint32_t prim_weight);
void vk_pass_exec_flush_pending_pso(vk_pass_exec_t *pe, const vk_gfx_state_t *st);
void vk_pass_exec_prepare_draw(vk_pass_exec_t *pe, vk_gfx_state_t *st);
void vk_pass_exec_split_for_compute(vk_pass_exec_t *pe);
void vk_pass_exec_note_pipe_bound(vk_pass_exec_t *pe);
void vk_pass_exec_quiesce(vk_pass_exec_t *pe, uint32_t flags);
void vk_pass_exec_flush_mrt_sup(vk_pass_exec_t *pe);
void vk_pass_exec_break_deferred_pass(vk_pass_exec_t *pe);
void vk_pass_exec_clear_deferred_flags(vk_pass_exec_t *pe);
void vk_pass_exec_reset_cmdbuf_fuse(vk_pass_exec_t *pe);
void vk_pass_exec_on_end_frame(vk_pass_exec_t *pe);

void vk_pass_exec_hal_begin_pass(vk_pass_exec_t *pe, const bs_core_pass_desc_t *desc);
void vk_pass_exec_hal_end_pass(vk_pass_exec_t *pe);
void vk_pass_exec_hal_begin_internal_pass(vk_pass_exec_t *pe, const bs_core_pass_desc_t *desc);
void vk_pass_exec_hal_end_internal_pass(vk_pass_exec_t *pe);
int  vk_pass_exec_close_for_ring_flush(vk_pass_exec_t *pe);
void vk_pass_exec_reopen_after_ring_flush(vk_pass_exec_t *pe, vk_gfx_state_t *st);

/* Pass-format PSO compatibility & viewport/raster state emitters */
int  vk_pass_exec_pso_matches_pass(const vk_pass_exec_t *pe, uint32_t base_slot, uint8_t vp_neg);
int  vk_pass_exec_resolve_compat_pso(const vk_pass_exec_t *pe, uint32_t base_slot, uint32_t base_gen,
                                     uint8_t vp_neg, uint32_t *out_slot, uint32_t *out_gen,
                                     uint32_t *out_standin);
void vk_pass_exec_set_viewports(const vk_pass_exec_t *pe, vk_gfx_state_t *st,
                                const vk_cmd_viewport_t *c, uint32_t pkt_size,
                                uint8_t *out_vp_neg_changed);
void vk_pass_exec_set_scissors(const vk_pass_exec_t *pe, vk_gfx_state_t *st,
                               const vk_cmd_scissor_t *c, uint32_t pkt_size);
void vk_pass_exec_emit_vp_sc(const vk_pass_exec_t *pe, vk_gfx_state_t *st);
void vk_pass_exec_emit_raster_state(const vk_pass_exec_t *pe, const vk_gfx_state_t *st, uint32_t mask);

typedef struct vk_pass_exec_stats {
    uint64_t passes_begun;
    uint64_t deferred_coalesced;
    uint64_t deferred_break_unsafe;
    uint64_t deferred_break_barrier;
    uint64_t deferred_break_quiesce;
    uint64_t mrt_subset_coalesced;
    uint64_t mrt_subset_reject_shape;
    uint64_t mrt_subset_reject_live;
    uint64_t barrier_splits_in_pass;
} vk_pass_exec_stats_t;

/* Narrow read-only queries */
uint32_t vk_pass_exec_peek_view_mask(const vk_pass_exec_t *pe, const vk_cmd_hdr_t *h);
int  vk_pass_exec_is_in_pass(const vk_pass_exec_t *pe);
int  vk_pass_exec_is_logical_in_pass(const vk_pass_exec_t *pe);
int  vk_pass_exec_is_pso_pending(const vk_pass_exec_t *pe);
int  vk_pass_exec_needs_prepare_draw(const vk_pass_exec_t *pe);
int  vk_pass_exec_is_deferred_open(const vk_pass_exec_t *pe);
int  vk_pass_exec_is_mrt_sup_valid(const vk_pass_exec_t *pe);
int      vk_pass_exec_has_depth_att(const vk_pass_exec_t *pe);
uint32_t vk_pass_exec_depth_fmt(const vk_pass_exec_t *pe);
void vk_pass_exec_get_pass_dims(const vk_pass_exec_t *pe, uint32_t *out_w, uint32_t *out_h);
void vk_pass_exec_get_stats(const vk_pass_exec_t *pe, vk_pass_exec_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* VK_PASS_EXEC_H */
