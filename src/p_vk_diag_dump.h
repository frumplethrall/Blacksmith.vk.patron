/*
 * Blacksmith/patrons/patron_vk/src/p_vk_diag_dump.h
 * Layer-2b sibling helper: Pure-C23 frame capture dumpers (SPIR-V shaders &
 * uncapped bind-map manifest, texture summary inspect, uncapped deduplicated
 * descriptor dump, bit-exact raw target dumps, and chunked GPU buffer dumps).
 *
 * Pure C23 — ZERO mutexes, ZERO static inline, ZERO peer .h includes.
 */
#ifndef P_VK_DIAG_DUMP_H
#define P_VK_DIAG_DUMP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_core_mem                 bs_mem_t;
typedef struct bs_nibbler                  bs_nibbler_t;
typedef struct bs_anvil                    bs_anvil_t;
typedef struct bs_core_cmd                 bs_core_cmd_t;
typedef struct bs_core_cmd_enc             bs_core_cmd_enc_t;
typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct bs_forge_display_service_v1 bs_forge_display_service_v1_t;
typedef struct p_vk_kit_buffer             p_vk_kit_buffer_t;
typedef struct p_vk_images                 p_vk_images_t;
typedef struct p_vk_descriptors            p_vk_descriptors_t;
typedef struct p_vk_shader_sched           p_vk_shader_sched_t;
typedef struct p_vk_rt_pipes               p_vk_rt_pipes_t;
typedef struct vk_tex_info                 vk_tex_info_t;
typedef struct bs_os_file                  bs_os_file_t;
typedef struct bs_core_pass_desc           bs_core_pass_desc_t;
typedef struct vk_cmd_begin_pass           vk_cmd_begin_pass_t;
typedef struct vk_sync_query_trace         vk_sync_query_trace_t;

#define VK_DIAG_TARG_COLOR   (1u << 0)
#define VK_DIAG_TARG_DEPTH   (1u << 1)
#define VK_DIAG_TARG_UAV     (1u << 2)
#define VK_DIAG_TARG_SAMPLED (1u << 3)

#define VK_DIAG_VBUF_IND     (1u << 0)
#define VK_DIAG_VBUF_UBO     (1u << 1)
#define VK_DIAG_VBUF_SSBO    (1u << 2)
#define VK_DIAG_VBUF_VB      (1u << 3)
#define VK_DIAG_VBUF_IB      (1u << 4)
#define VK_DIAG_VBUF_XFER    (1u << 5)
#define VK_DIAG_VBUF_HI_MASK (VK_DIAG_VBUF_IND | VK_DIAG_VBUF_UBO | VK_DIAG_VBUF_SSBO)

typedef struct vk_diag_cap_shader {
    uint32_t mod_id;
    uint32_t sample_vid;
    uint32_t sample_phys;
    uint32_t sample_pl_id;
    uint32_t bind_count;
    uint8_t  stage;
} vk_diag_cap_shader_t;

typedef struct vk_diag_cap_ds {
    uint32_t ds_id;
    uint32_t pl_id;
    uint32_t set_idx;
    uint32_t bind_count;
} vk_diag_cap_ds_t;

typedef struct vk_diag_cap_target {
    uint32_t vtex_id;
    uint8_t  roles;
} vk_diag_cap_target_t;

typedef struct vk_diag_cap_vbuf {
    uint32_t vbuf_id;
    uint8_t  roles;
} vk_diag_cap_vbuf_t;

typedef struct vk_diag_cap_rt_pipe {
    uint32_t vrt_id;
    uint32_t dispatch_count;
} vk_diag_cap_rt_pipe_t;

typedef struct vk_diag_dump_ctx {
    bs_mem_t                            *mem;
    const bs_forge_frame_contract_v1_t  *frame;
    bs_core_cmd_t                       *core_cmd;
    const bs_forge_display_service_v1_t *disp_svc;
    const p_vk_kit_buffer_t             *mm;
    bs_nibbler_t                        *nibbler;
    const bs_anvil_t                    *rg;
    const p_vk_images_t                 *tex;
    const p_vk_descriptors_t            *desc;
    const p_vk_shader_sched_t           *comp;
    const p_vk_rt_pipes_t               *rt;
    void                               (*lock_io)(void *lock_ctx);
    void                               (*unlock_io)(void *lock_ctx);
    void                                *lock_ctx;
} vk_diag_dump_ctx_t;

int  p_vk_diag_dump_is_key_tier2_bc(const vk_diag_dump_ctx_t *ctx, const vk_tex_info_t *info);
void p_vk_diag_dump_shaders(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                            const vk_diag_cap_shader_t *shaders, uint32_t shader_cnt,
                            uint32_t shaders_dropped);
void p_vk_diag_dump_inspect(const vk_diag_dump_ctx_t *ctx, const char *ipath,
                            uint32_t pres_slot, uint32_t pres_gen);
void p_vk_diag_dump_descriptors(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                                const vk_diag_cap_ds_t *sets, uint32_t set_cnt);
void p_vk_diag_dump_textures(const vk_diag_dump_ctx_t *ctx, const char *tpath);
void p_vk_diag_dump_samplers(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                             const vk_diag_cap_ds_t *sets, uint32_t set_cnt);
void p_vk_diag_dump_bindless(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag);
void p_vk_diag_dump_rt_pipes(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                             const vk_diag_cap_rt_pipe_t *pipes, uint32_t pipe_cnt);
void p_vk_diag_record_vbuf_prio(vk_diag_cap_vbuf_t *vbufs, uint32_t *io_cnt, uint32_t cap,
                                uint32_t vbuf_id, uint8_t role);
void p_vk_diag_collect_pass_sampled_texs(const vk_diag_dump_ctx_t *ctx,
                                         const uint32_t *pass_ds, uint32_t pass_ds_cnt,
                                         vk_diag_cap_target_t *targs, uint32_t *io_cnt,
                                         uint32_t cap, uint32_t max_add);
void p_vk_diag_dump_targets(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                            const vk_diag_cap_target_t *targs, uint32_t targ_cnt,
                            uint32_t max_mb, const char *explicit_csv);
void p_vk_diag_dump_buffers(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                            const vk_diag_cap_vbuf_t *vbufs, uint32_t vbuf_cnt,
                            uint32_t ssbo_max_mb, const char *explicit_csv);
void p_vk_diag_dump_begin_pass(bs_os_file_t *fp, uint32_t op, const vk_cmd_begin_pass_t *c,
                               const bs_core_pass_desc_t *bp, uint32_t vw, uint32_t vh,
                               uint32_t vis_buf_slot, uint8_t vis_type, uint8_t want_occ, uint8_t occ_scan);
void p_vk_diag_dump_query_trace(bs_os_file_t *fp, const vk_sync_query_trace_t *tr);
typedef struct vk_diag_prof_state {
    uint8_t active;
    uint8_t in_session;
    char    tmp_path[544];
    char    ar_path[544];
    char    entry_name[128];
} vk_diag_prof_state_t;

void p_vk_diag_dump_occ_depth(const vk_diag_dump_ctx_t *ctx, bs_os_file_t *fp,
                              const char *out_dir, const char *tag,
                              uint32_t pass_idx, uint32_t depth_vtex);
void p_vk_diag_dump_screenshot(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                               uint32_t pres_slot, uint32_t pres_gen);
uint32_t p_vk_diag_alloc_live_stage(const char *cap_dir, uint32_t prev_seq, char out_dir[544]);
void p_vk_diag_pack_and_arm_profile(const vk_diag_dump_ctx_t *ctx, struct bs_core_cmd_enc *primary_enc,
                                    int is_live, int arm_prof, const char *cap_dir,
                                    uint32_t seq, uint32_t flip_seq, const char *out_dir,
                                    const char *tag, vk_diag_prof_state_t *prof);
void p_vk_diag_end_profile_window(const vk_diag_dump_ctx_t *ctx, struct bs_core_cmd_enc *primary_enc,
                                  vk_diag_prof_state_t *prof);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_DIAG_DUMP_H */
