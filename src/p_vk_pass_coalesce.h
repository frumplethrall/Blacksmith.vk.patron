/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_coalesce.h
 * Layer-2b leaf module: TBDR Render-Pass coalescing & load/store/barrier policy
 * engine — owns MRT-superset pass coalescing, deferred render-pass coalescing,
 * out-of-pass attachment/resource barrier arbitration, TBDR load/store/depth
 * elision & memoryless attachment demotion, and pass-quiescing orchestration.
 *
 * Pure C23 — opaque vk_pass_coalesce_t, ZERO peer .h includes, ZERO header
 * static inline functions, explicit DI via vk_pass_coalesce_deps_t.
 */
#ifndef VK_PASS_COALESCE_H
#define VK_PASS_COALESCE_H

#include "bs_core_abi.h"
#include "p_vk_internal.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd_enc;
typedef struct bs_core_mem                    bs_mem_t;
typedef struct bs_forge_frame_contract_v1     bs_forge_frame_contract_v1_t;
typedef struct bs_forge_frame_pass_fusion_v1  bs_forge_frame_pass_fusion_v1_t;
typedef struct bs_anvil                       bs_anvil_t;
typedef struct bs_anvil_stream     bs_anvil_stream_t;
typedef struct p_vk_images          p_vk_images_t;
typedef struct vk_cmd_liveness     vk_cmd_liveness_t;
typedef struct vk_pass_hazards     vk_pass_hazards_t;
typedef struct vk_pass_scan_result vk_pass_scan_result_t;
typedef struct vk_cmd_hdr          vk_cmd_hdr_t;
typedef struct vk_cmd_begin_pass   vk_cmd_begin_pass_t;
typedef struct vk_cmd_barrier      vk_cmd_barrier_t;
typedef struct bs_nibbler          bs_nibbler_t;

typedef struct vk_pass_coalesce vk_pass_coalesce_t;

typedef struct vk_pass_coalesce_deps {
    const bs_forge_frame_contract_v1_t    *frame;
    const bs_forge_frame_pass_fusion_v1_t *pass_fusion;
    bs_mem_t                              *mem;
    bs_anvil_t              *rg;
    bs_anvil_stream_t       *anvil_stream;
    p_vk_images_t            *tex;
    vk_pass_hazards_t        *hazards;
    const vk_cmd_liveness_t *liveness;
    bs_nibbler_t            *nibbler;
    int                      strict_sync;
    int                      tbdr_opt;
    struct bs_core_cmd_enc *(*get_enc)(void *cb_ctx);
    uint64_t                (*get_frame_n)(void *cb_ctx);
    void                    *cb_ctx;
    void                    (*end_pass)(void *pass_ctx);
    void                    *pass_ctx;
} vk_pass_coalesce_deps_t;

typedef struct vk_pass_coalesce_mrt_query {
    const vk_cmd_begin_pass_t   *c;
    const uint8_t               *base;
    uint32_t                     after_off;
    uint32_t                     byte_len;
    uint32_t                     vw;
    uint32_t                     vh;
    uint32_t                     post_clr_mask;
    const vk_pass_scan_result_t *psr;
} vk_pass_coalesce_mrt_query_t;

typedef struct vk_pass_coalesce_mrt_out {
    uint32_t color_fmt;
    uint32_t sample_count;
    uint32_t extra_cnt;
    uint32_t extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint8_t  flex_map_active;
    uint8_t  map_count;
    uint8_t  l2p[BS_CORE_MAX_COLOR_ATTS];
} vk_pass_coalesce_mrt_out_t;

typedef struct vk_pass_coalesce_mrt_rec {
    const vk_cmd_begin_pass_t *c;
    const bs_core_pass_desc_t *bp;
    const bs_core_pass_ext_t  *ext;
    uint32_t                   vw;
    uint32_t                   vh;
    uint32_t                   color_fmt;
    uint32_t                   pass_sample_count;
    uint32_t                   dyn_extra_res_cnt;
    uint8_t                    standin_allowed;
    const uint32_t            *extra_vtex_slots;
    const uint32_t            *extra_log_slots;
    const uint32_t            *extra_fmts;
} vk_pass_coalesce_mrt_rec_t;

typedef struct vk_pass_coalesce_standin_ctx {
    const vk_cmd_begin_pass_t   *c;
    const bs_core_pass_desc_t   *bp;
    const vk_pass_scan_result_t *psr;
    const uint32_t              *extra_vtex_slots;
    uint32_t                     clr_mask;
    uint32_t                     flip_seq;
    uint8_t                      is_attachmentless;
} vk_pass_coalesce_standin_ctx_t;

typedef struct vk_pass_coalesce_open_chk {
    const vk_cmd_begin_pass_t   *c;
    const bs_core_pass_desc_t   *bp;
    const bs_core_pass_ext_t    *ext;
    const vk_pass_scan_result_t *psr;
    uint32_t                     color_fmt;
    uint32_t                     sample_count;
    const uint32_t              *extra_fmts;
    uint32_t                     dyn_extra_res_cnt;
    int                          depth_is_clr;
    int                          pass_samples_tex_hazard;
} vk_pass_coalesce_open_chk_t;

typedef struct vk_pass_coalesce_open_rec {
    const vk_cmd_begin_pass_t   *c;
    const bs_core_pass_desc_t   *bp;
    const bs_core_pass_ext_t    *ext;
    const vk_pass_scan_result_t *psr;
    uint32_t                     color_fmt;
    uint32_t                     sample_count;
    const uint32_t              *extra_fmts;
    const uint32_t              *extra_vtex_slots;
    uint8_t                      uses_occ;
} vk_pass_coalesce_open_rec_t;

typedef struct vk_pass_coalesce_tbdr_ctx {
    const vk_cmd_begin_pass_t   *c;
    const vk_pass_scan_result_t *psr;
    const uint8_t               *base;
    uint32_t                     after_off;
    uint32_t                     byte_len;
    const uint32_t              *bound_ds;
    const uint32_t              *bound_comp_ds;
    bs_core_pass_desc_t         *bp;
    bs_core_pass_ext_t          *pend_ext;
    uint32_t                    *io_c0_rg;
    uint32_t                    *io_c0_rg_gen;
    uint32_t                    *io_d_rg;
    uint32_t                    *io_d_rg_gen;
    const uint32_t              *extra_vtex_slots;
    uint32_t                    *io_extra_log_slots;
    uint32_t                     extra_res_src_mask;
    int                          force_split_store;
} vk_pass_coalesce_tbdr_ctx_t;

typedef struct vk_pass_coalesce_stats {
    uint64_t deferred_coalesced;
    uint64_t deferred_break_unsafe;
    uint64_t deferred_break_barrier;
    uint64_t deferred_break_quiesce;
    uint64_t mrt_subset_coalesced;
    uint64_t mrt_subset_reject_shape;
    uint64_t mrt_subset_reject_live;
} vk_pass_coalesce_stats_t;

vk_pass_coalesce_t *vk_pass_coalesce_create(const vk_pass_coalesce_deps_t *deps);
void                vk_pass_coalesce_destroy(vk_pass_coalesce_t *coal);

/* Tell, Don't Ask coalescing, TBDR optimization, barrier & quiesce commands */
void vk_pass_coalesce_quiesce(vk_pass_coalesce_t *coal, uint32_t flags);
void vk_pass_coalesce_flush_mrt_sup(vk_pass_coalesce_t *coal);
void vk_pass_coalesce_break_deferred(vk_pass_coalesce_t *coal);
void vk_pass_coalesce_clear_deferred(vk_pass_coalesce_t *coal);
void vk_pass_coalesce_on_end_frame(vk_pass_coalesce_t *coal);

int  vk_pass_coalesce_try_mrt_subset(vk_pass_coalesce_t *coal,
                                     const vk_pass_coalesce_mrt_query_t *q,
                                     vk_pass_coalesce_mrt_out_t *out);
void vk_pass_coalesce_record_mrt_sup(vk_pass_coalesce_t *coal,
                                     const vk_pass_coalesce_mrt_rec_t *r);
uint8_t vk_pass_coalesce_eval_standin_safe(vk_pass_coalesce_t *coal,
                                           const vk_pass_coalesce_standin_ctx_t *sc);
uint8_t vk_pass_coalesce_mrt_sup_standin_allowed(const vk_pass_coalesce_t *coal);

void vk_pass_coalesce_optimize_tbdr(vk_pass_coalesce_t *coal,
                                    vk_pass_coalesce_tbdr_ctx_t *tctx);
int  vk_pass_coalesce_prepare_ds_resolve(vk_pass_coalesce_t *coal,
                                         const vk_cmd_begin_pass_t *c,
                                         bs_core_pass_ext_t *pend_ext,
                                         uint32_t *out_tmp_slot, uint32_t *out_tmp_gen);
void vk_pass_coalesce_stage_3d_begin(vk_pass_coalesce_t *coal,
                                     const vk_cmd_begin_pass_t *c,
                                     bs_core_pass_desc_t *bp,
                                     const uint32_t extra_vtex_slots[BS_CORE_MAX_COLOR_ATTS - 1u]);
void vk_pass_coalesce_stage_fb_begin(vk_pass_coalesce_t *coal,
                                     const vk_cmd_begin_pass_t *c,
                                     const vk_pass_scan_result_t *psr,
                                     bs_core_pass_desc_t *bp,
                                     const uint32_t extra_vtex_slots[BS_CORE_MAX_COLOR_ATTS - 1u]);
int  vk_pass_coalesce_stage_fb_sync(vk_pass_coalesce_t *coal, uint32_t dst_core);
void vk_pass_coalesce_remap_fb_slot(const vk_pass_coalesce_t *coal,
                                    uint32_t *io_pslot, uint32_t *io_pgen);
void vk_pass_coalesce_stage_end(vk_pass_coalesce_t *coal);
int  vk_pass_coalesce_has_stage(const vk_pass_coalesce_t *coal);
void vk_pass_coalesce_prepare_open(vk_pass_coalesce_t *coal,
                                   const vk_pass_coalesce_open_chk_t *chk,
                                   uint8_t *io_want_occ);
void vk_pass_coalesce_record_open(vk_pass_coalesce_t *coal,
                                  const vk_pass_coalesce_open_rec_t *rec);
void vk_pass_coalesce_sync_open_desc(vk_pass_coalesce_t *coal,
                                     const bs_core_pass_desc_t *bp);
void vk_pass_coalesce_on_end_pass(vk_pass_coalesce_t *coal,
                                  int was_in_pass, int force_close);
uint64_t vk_pass_coalesce_on_barrier(vk_pass_coalesce_t *coal,
                                     const vk_cmd_hdr_t *h, const vk_cmd_barrier_t *bc,
                                     uint64_t src_stg, uint64_t dst_stg,
                                     uint32_t mem_cnt, uint32_t img_cnt,
                                     uint32_t bflags, uint32_t dst_core);

/* Narrow read-only queries */
int  vk_pass_coalesce_is_deferred_open(const vk_pass_coalesce_t *coal);
int  vk_pass_coalesce_is_mrt_sup_valid(const vk_pass_coalesce_t *coal);
void vk_pass_coalesce_get_stats(const vk_pass_coalesce_t *coal,
                                vk_pass_coalesce_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* VK_PASS_COALESCE_H */
