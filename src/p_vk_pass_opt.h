/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_opt.h
 * Layer-2a/2b leaf module: Render-pass elision & clear-folding optimizations
 * (Opt #1c dead-copy fusion, Opt #1 depth-rect blit, Opt #1b fullscreen color-copy
 * elision, Opt #4 zero-draw deferred clear folding, and unattached clear flushing).
 *
 * Pure C11 — opaque vk_pass_opt_t, ZERO peer .h includes, ZERO header inlines,
 * explicit DI via vk_pass_opt_deps_t.
 */
#ifndef VK_PASS_OPT_H
#define VK_PASS_OPT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd_enc;
typedef struct bs_forge_frame_contract_v1  bs_forge_frame_contract_v1_t;
typedef struct bs_forge_shader_contract_v1 bs_forge_shader_contract_v1_t;
typedef struct p_vk_kit_buffer                 p_vk_kit_buffer_t;
typedef struct bs_anvil            bs_anvil_t;
typedef struct bs_anvil_stream     bs_anvil_stream_t;
typedef struct p_vk_images          p_vk_images_t;
typedef struct p_vk_renderpass           p_vk_renderpass_t;
typedef struct p_vk_descriptors         p_vk_descriptors_t;
typedef struct vk_cmd_liveness     vk_cmd_liveness_t;
typedef struct p_vk_pass_sched     p_vk_pass_sched_t;
typedef struct vk_pass_hazards     vk_pass_hazards_t;
typedef struct p_vk_gfx_pipes          p_vk_gfx_pipes_t;
typedef struct vk_pass_scan_result vk_pass_scan_result_t;
typedef struct vk_gpso_info        vk_gpso_info_t;
typedef struct vk_gfx_state        vk_gfx_state_t;
typedef struct vk_cmd_hdr          vk_cmd_hdr_t;
typedef struct vk_cmd_begin_pass   vk_cmd_begin_pass_t;

typedef struct vk_pass_opt vk_pass_opt_t;

typedef struct vk_pass_opt_deps {
    const bs_forge_frame_contract_v1_t  *frame;
    const bs_forge_shader_contract_v1_t *shader_vt;
    p_vk_kit_buffer_t                       *mm;
    bs_anvil_t                         *rg;
    bs_anvil_stream_t       *anvil_stream;
    p_vk_images_t            *tex;
    p_vk_renderpass_t             *rp;
    p_vk_descriptors_t           *desc;
    const vk_cmd_liveness_t *liveness;
    p_vk_pass_sched_t       *analysis;
    vk_pass_hazards_t       *hazards;
    p_vk_gfx_pipes_t            *pso;
    int                      strict_sync;
    int                      tbdr_opt;
    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t                (*get_frame_n)(void *cb_ctx);
    void                    *cb_ctx;
    void                    (*prepare_direct_blit)(void *pass_ctx);
    void                    *pass_ctx;
} vk_pass_opt_deps_t;

typedef struct vk_pass_opt_ctx {
    const vk_cmd_begin_pass_t   *c;
    const uint8_t               *base;
    uint32_t                     off;
    uint32_t                     hdr_size;
    uint32_t                     byte_len;
    uint32_t                     vw;
    uint32_t                     vh;
    int                          post_scissor;
    uint32_t                     post_clr_mask;
    uint32_t                     dyn_extra_res_cnt;
    uint32_t                     mrt_sup_valid;
    uint32_t                     c0_rg;
    uint32_t                     c0_rg_gen;
    uint32_t                     d_rg;
    uint32_t                     d_rg_gen;
    int                          skip_opt1b;
    const vk_pass_scan_result_t *psr;
    const vk_gpso_info_t        *dcopy_hg;
    int                          has_dcopy_hg;
    uint32_t                     flip_seq;
} vk_pass_opt_ctx_t;

vk_pass_opt_t *vk_pass_opt_create(const vk_pass_opt_deps_t *deps);
void           vk_pass_opt_destroy(vk_pass_opt_t *opt);
void           vk_pass_opt_reset_cmdbuf_fuse(vk_pass_opt_t *opt);

int  vk_pass_opt_try_copy_fuse(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                               vk_pass_opt_ctx_t *ctx,
                               vk_cmd_begin_pass_t *bp_fuse_redir,
                               uint32_t *io_off, const vk_cmd_hdr_t **io_hdr);
int  vk_pass_opt_try_dcopy_blit(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                                const vk_pass_opt_ctx_t *ctx,
                                uint32_t *io_off, const vk_cmd_hdr_t **io_hdr);
int  vk_pass_opt_try_fscopy_elide(vk_pass_opt_t *opt, vk_gfx_state_t *st,
                                  const vk_pass_opt_ctx_t *ctx,
                                  uint32_t *io_off, const vk_cmd_hdr_t **io_hdr);
int  vk_pass_opt_try_defer_clear(vk_pass_opt_t *opt,
                                 const vk_pass_opt_ctx_t *ctx,
                                 uint32_t *io_off, const vk_cmd_hdr_t **io_hdr);
void vk_pass_opt_flush_unattached_clears(vk_pass_opt_t *opt,
                                         const vk_pass_opt_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* VK_PASS_OPT_H */
