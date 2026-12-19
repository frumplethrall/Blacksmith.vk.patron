/*
 * Blacksmith/patrons/patron_vk/src/p_vk_diag_capture.h
 * Layer-2b deep module: Per-instance diagnostic frame capture, atlas pass tracer,
 * texture/bindless snapshot dumper, shader bundle & reject recorder, and
 * pipeline/DSL/obs/mem-bind logger (zero mutable globals).
 * Pure C23 — opaque vk_diag_capture_t, 0 header inlines, 0 peer .h includes,
 * explicit DI via deps struct.
 */
#ifndef VK_DIAG_CAPTURE_H
#define VK_DIAG_CAPTURE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_nibbler                  bs_nibbler_t;
typedef struct bs_core_cmd                 bs_core_cmd_t;
typedef struct bs_core_cmd_enc             bs_core_cmd_enc_t;
typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct bs_forge_display_service_v1 bs_forge_display_service_v1_t;
typedef struct p_vk_kit_buffer                p_vk_kit_buffer_t;
typedef struct vk_mem_vbuf_info          vk_mem_vbuf_info_t;
typedef struct bs_core_pass_desc bs_core_pass_desc_t;
typedef struct bs_anvil          bs_anvil_t;
typedef struct p_vk_images        p_vk_images_t;
typedef struct p_vk_descriptors       p_vk_descriptors_t;
typedef struct p_vk_shader_sched       p_vk_shader_sched_t;
typedef struct p_vk_rt_pipes           p_vk_rt_pipes_t;
typedef struct vk_gpso_info      vk_gpso_info_t;
typedef struct vk_cmd_hdr        vk_cmd_hdr_t;
typedef struct vk_cmd_begin_pass vk_cmd_begin_pass_t;
typedef struct vk_cmd_clear_att  vk_cmd_clear_att_t;
typedef struct vk_sync_query_trace vk_sync_query_trace_t;

typedef struct vk_diag_capture vk_diag_capture_t;

typedef struct vk_diag_capture_deps {
    const bs_forge_frame_contract_v1_t  *frame;
    bs_core_cmd_t                       *core_cmd;
    bs_core_cmd_enc_t                   *primary_enc;
    const bs_forge_display_service_v1_t *disp_svc;
    const p_vk_kit_buffer_t             *mm;
    bs_nibbler_t                        *nibbler;
    const bs_anvil_t       *rg;
    const p_vk_images_t     *tex;
    const p_vk_descriptors_t    *desc;
    const p_vk_shader_sched_t    *comp;
    const p_vk_rt_pipes_t       *rt;
    const char             *cap_dir;
    const char             *fallback_data_dir;
    const char             *fallback_logs_dir;
    uint32_t                target_flip;
    uint32_t                inspect_flip;
    int                     enable_gputrace;
    const char             *live_trigger_path;
    uint32_t                atlas_min_w;
    uint32_t                atlas_min_h;
    uint32_t                atlas_max_passes;
    void                  (*flush_for_probe)(void *cb_ctx);
    void                   *flush_ctx;
} vk_diag_capture_deps_t;

typedef struct vk_diag_shader_bundle {
    uint64_t       hash_lo;
    uint64_t       hash_hi;
    uint32_t       stage;
    int            is_reject;
    const uint8_t *bundle_bytes;
    uint32_t       bundle_len;
    const char    *reason;
} vk_diag_shader_bundle_t;

typedef struct vk_diag_cmd_state {
    uint32_t width;
    uint32_t height;
    uint32_t cur_comp_slot;
    uint32_t cur_comp_vid;
    uint32_t cur_comp_mod_id;
    uint32_t in_pass;
    uint32_t deferred_render_pass_open;
} vk_diag_cmd_state_t;

typedef struct vk_diag_pass_info {
    uint32_t                   flip_seq;
    uint32_t                   op;
    const vk_cmd_begin_pass_t *raw;
    const bs_core_pass_desc_t *bp;
    uint32_t                   vw;
    uint32_t                   vh;
    uint32_t                   pass_color_fmt;
    uint32_t                   post_clr_mask;
    const vk_cmd_clear_att_t  *post_clr_att;
    int                        post_scissor;
    uint32_t                   post_sc_x;
    uint32_t                   post_sc_y;
    uint32_t                   post_sc_w;
    uint32_t                   post_sc_h;
    uint32_t                   vis_buf_slot;
    uint8_t                    vis_type;
    uint8_t                    want_occ;
    uint8_t                    occ_scan;
} vk_diag_pass_info_t;

typedef struct vk_diag_pipe_info {
    uint32_t              pso_slot;
    uint32_t              phys_pso;
    const vk_gpso_info_t *hg;
    uint32_t              cur_depth_test;
    uint32_t              cur_depth_write;
    uint32_t              cur_depth_op;
    uint32_t              cur_cull_mode;
    uint32_t              cur_front_face;
    uint32_t              cur_stencil_en;
    uint32_t              cur_stencil_en_dyn;
    uint32_t              cur_stencil_ref;
    uint32_t              ds_slot;
    uint32_t              ds_gen;
} vk_diag_pipe_info_t;

/* Returns NULL if cap_dir is empty so hot paths skip with a single pointer test. */
vk_diag_capture_t *vk_diag_capture_create(const vk_diag_capture_deps_t *deps);
void               vk_diag_capture_destroy(vk_diag_capture_t *dc);

void vk_diag_capture_on_bind_buf(vk_diag_capture_t *dc, uint32_t vbuf_id, uint32_t mem_id,
                                 uint64_t mem_offset, const vk_mem_vbuf_info_t *vinfo);
int  vk_diag_capture_is_active(const vk_diag_capture_t *dc);
void vk_diag_capture_on_cmd(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h,
                            const vk_diag_cmd_state_t *st);
void vk_diag_capture_on_barrier_result(vk_diag_capture_t *dc, uint64_t act_pack);
void vk_diag_capture_on_begin_pass(vk_diag_capture_t *dc, const vk_diag_pass_info_t *info);
void vk_diag_capture_on_end_pass(vk_diag_capture_t *dc);
void vk_diag_capture_on_query_trace(vk_diag_capture_t *dc, const vk_sync_query_trace_t *tr);
int  vk_diag_capture_is_pass_probing(const vk_diag_capture_t *dc);
void vk_diag_capture_on_dispatch_done(vk_diag_capture_t *dc, uint32_t cs_mod_id,
                                      const uint32_t bound_comp_ds[8]);
void vk_diag_capture_on_copy_img(vk_diag_capture_t *dc, uint32_t src_vid, uint32_t dst_vid,
                                 uint32_t ss, uint32_t ds, int swapped, int used_later);
void vk_diag_capture_on_bind_pipe(vk_diag_capture_t *dc, const vk_diag_pipe_info_t *info);
void vk_diag_capture_request_live(vk_diag_capture_t *dc);
void vk_diag_capture_on_present(vk_diag_capture_t *dc, uint32_t flip_seq, uint32_t prev_draws,
                                uint32_t width, uint32_t height,
                                uint32_t pres_slot, uint32_t pres_gen);

int  vk_diag_capture_wants_bundles(const vk_diag_capture_t *dc);
void vk_diag_capture_on_shader_bundle(vk_diag_capture_t *dc,
                                      const vk_diag_shader_bundle_t *bundle);
void vk_diag_capture_on_pipeline_create(vk_diag_capture_t *dc, const char *line);
void vk_diag_capture_on_dsl_bindless(vk_diag_capture_t *dc, const char *line);
void vk_diag_capture_write_obs_stats(vk_diag_capture_t *dc, const char *text);
void vk_diag_capture_write_reject_summary(vk_diag_capture_t *dc);
void vk_diag_capture_write_reject_summary_if_any(vk_diag_capture_t *dc);

#ifdef __cplusplus
}
#endif

#endif /* VK_DIAG_CAPTURE_H */
