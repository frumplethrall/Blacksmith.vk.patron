/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_prescan.h
 * Layer-2b deep module: Pre-pass command-stream lookahead scanner, GPU-driven
 * drawIndirectCount / tessellation indirect compaction pre-pass dispatcher, and
 * temporary bind replay/restore engine.
 * Pure C11 — opaque vk_pass_prescan_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef VK_PASS_PRESCAN_H
#define VK_PASS_PRESCAN_H

#include "p_vk_internal.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct bs_forge_shader_contract_v1 bs_forge_shader_contract_v1_t;
struct bs_core_cmd_enc;
struct bs_nibbler;
typedef struct p_vk_kit_buffer            p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe              p_vk_kit_pipe_t;
typedef struct bs_anvil         bs_anvil_t;
typedef struct p_vk_descriptors      p_vk_descriptors_t;
typedef struct p_vk_renderpass        p_vk_renderpass_t;
typedef struct p_vk_gfx_pipes       p_vk_gfx_pipes_t;
typedef struct p_vk_shader_sched      p_vk_shader_sched_t;
typedef struct p_vk_kit_sync  p_vk_kit_sync_t;
typedef struct vk_pass_hazards  vk_pass_hazards_t;
typedef struct vk_cmd_hdr       vk_cmd_hdr_t;
typedef struct vk_cmd_begin_pass vk_cmd_begin_pass_t;

#define VK_PS_TESS_IND_DEFERRED 0xFFFFFFFEu

typedef struct vk_pass_prescan vk_pass_prescan_t;

typedef struct vk_pass_prescan_deps {
    const bs_forge_frame_contract_v1_t  *frame;
    const bs_forge_shader_contract_v1_t *shader_vt;
    p_vk_kit_buffer_t                  *mm;
    p_vk_kit_pipe_t                    *pipes;
    bs_anvil_t              *rg;
    p_vk_descriptors_t           *desc;
    const p_vk_renderpass_t       *rp;
    p_vk_gfx_pipes_t            *pso;
    const p_vk_shader_sched_t     *comp;
    const p_vk_kit_sync_t *sync;
    const vk_pass_hazards_t *hazards;
    uint32_t                 job_boot_ind_clamp;
    uint32_t                 job_boot_tess_ind;
    uint32_t                 job_boot_u8_ib;
    uint32_t                 job_boot_fan_ib;

    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    void               (*quiesce)(void *cb_ctx, uint32_t flags);
    int                (*submit_async)(void *cb_ctx, uint32_t job_kind, const void *data, uint32_t len);
    void              *cb_ctx;
    struct bs_nibbler *nibbler;
} vk_pass_prescan_deps_t;

typedef struct vk_pass_prescan_in {
    const vk_cmd_begin_pass_t *c;
    const uint8_t             *base;
    uint32_t                   start_off;
    uint32_t                   byte_len;
    uint32_t                   vw;
    uint32_t                   vh;
    uint32_t                   post_clr_mask;
    int                        mrt_sup_valid;
    vk_gfx_state_t            *gfx;
} vk_pass_prescan_in_t;

typedef struct vk_pass_scan_result {
    int      pass_uses_depth_test;
    int      pass_writes_depth;
    int      pass_saw_end;
    int      first_draw_opaque_full;
    int      first_draw_proven_fs_load;
    int      first_draw_opaque_all;
    int      pass_has_tex_hazard;
    int      pass_has_u8_widen;
    int      pass_has_prescan_comp;
    int      pass_reads_unknown_tex;
    int      pass_has_side_effects;
    int      pass_uses_occ_query;
    bs_buf_id pass_occ_vis_buf;
    uint8_t  pass_has_occ_switch;
    int      pass_has_clear_att;
    uint32_t pass_frag_barrier_cnt;
    int      pass_has_set_locs;
    uint8_t  pass_bres_mask; /* bit0=bresenham draw, bit1=non-bresenham draw */
    uint8_t  pass_has_sample_locs;
    uint32_t pass_ind_total;
    uint32_t pass_ind_prepassed;
    int      saw_any_draw;
    uint32_t              sim_ds_override_mask;
    uint32_t              pass_used_set_mask;
    vk_hazard_read_mask_t pass_read_tex;
    uint32_t              fb_rect_x0;
    uint32_t              fb_rect_y0;
    uint32_t              fb_rect_x1;
    uint32_t              fb_rect_y1;
    uint8_t               fb_rect_valid;
    uint8_t               fb_rect_any;

    /* Opt #1 + #1b lookahead summary */
    uint32_t dcopy_draws;
    uint32_t dcopy_end_off;
    uint32_t dcopy_vgpso;
    uint32_t dcopy_ds0;
    uint32_t dcopy_dyn0;
    int      dcopy_has_dyn0;
    int      dcopy_draw_ok;
    uint32_t cc_ds[4];
    uint32_t cc_dyn[8];
    uint32_t cc_dyn_cnt;
    uint32_t cc_vb0_vbuf;
    uint32_t cc_vb0_off;
    uint32_t cc_ib_vbuf;
    uint32_t cc_ib_off;
    uint32_t cc_ib_u32;
    int      cc_draw_is_idx;
    uint32_t cc_draw_cnt;
    uint32_t cc_first_idx;
    int32_t  cc_vtx_off;
    uint32_t cc_first_vtx;
    float    dcopy_vp_x, dcopy_vp_y, dcopy_vp_w, dcopy_vp_h;
    int32_t  dcopy_sc_x, dcopy_sc_y;
    uint32_t dcopy_sc_w, dcopy_sc_h;
} vk_pass_scan_result_t;

vk_pass_prescan_t *vk_pass_prescan_create(const vk_pass_prescan_deps_t *deps);
void               vk_pass_prescan_destroy(vk_pass_prescan_t *ps);

void     vk_pass_prescan_run(vk_pass_prescan_t *ps, const vk_pass_prescan_in_t *in,
                             vk_pass_scan_result_t *out);
int      vk_pass_prescan_next_ind_off(vk_pass_prescan_t *ps, uint32_t *out_off);
int      vk_pass_prescan_next_u8_off(vk_pass_prescan_t *ps, uint32_t *out_off);
int      vk_pass_prescan_next_fan_draw(vk_pass_prescan_t *ps, uint32_t *out_ib_off, uint32_t *out_ind_off);
uint32_t vk_pass_prescan_next_tess_ind_off(vk_pass_prescan_t *ps);
uint32_t vk_pass_prescan_dispatch_tess_ind_now(vk_pass_prescan_t *ps,
                                               const vk_gfx_state_t *gfx,
                                               const vk_cmd_hdr_t *sh,
                                               uint32_t db_bits,
                                               uint32_t xfb_flags,
                                               uint64_t xfb_ctrl_addr);

#ifdef __cplusplus
}
#endif

#endif /* VK_PASS_PRESCAN_H */
