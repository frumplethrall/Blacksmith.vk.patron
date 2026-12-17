/*
 * Blacksmith/patrons/patron_vk/tests/vk_test_harness.h
 * Shared public-API test environment and bounds-checked command-stream builder
 * for patrons/patron_vk real Metal 4 GPU suites.
 * 100% bs_mem* for all memory operations; zero private headers; zero inline code.
 */
#ifndef VK_TEST_HARNESS_H
#define VK_TEST_HARNESS_H

#include "bs_core.h"
#include "bs_nibbler.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge.h"
#include "p_vk_contract.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

typedef struct vk_test_env {
    bs_nibbler_t       *nib;
    bs_core_t          *core;
    bs_mem_t           *mem;
    bs_forge_t         *forge;
    p_vk_service_v1_t *vk;
    uint8_t            *uma;
    uint32_t            uma_bytes;
    uint32_t            uma_cursor;
    uint64_t            frame_n;
    int                 allow_shader_rejects;
    int                 allow_contract_faults;
    int                 allow_empty_passes;
    int                 allow_teardown_leaks;
    int                 allow_output_nan;
    uint32_t            nib_hard_faults;
    uint32_t            nib_empty_passes;
    uint32_t            nib_teardown_leaks;
    uint32_t            nib_output_nan;
    uint32_t            nib_recreate[4];   /* per BS_NIB_BUILTIN_RECREATE_* outcome (LOST..TRANSIENT) */
    uint32_t            nib_pso_lru_evicts;
    uint32_t            nib_bindless_collisions;
    uint32_t            nib_bindless_drops;
    uint32_t            nib_recreate_with_views;
    uint32_t            nib_pass_probe_nan;
    uint32_t            nib_unwired_dyn;
    uint32_t            nib_memless_demote_loss;
    char                nib_first_reason[48];
    char                nib_first_op[64];
    uint32_t            tracked_imgs[512];
    uint32_t            tracked_img_cnt;
    uint32_t            tracked_smps[64];
    uint32_t            tracked_smp_cnt;
    uint32_t            tracked_bufs[128];
    uint32_t            tracked_buf_cnt;
    uint32_t            tracked_mems[128];
    uint32_t            tracked_mem_cnt;
    uint32_t            tracked_as[32];
    uint32_t            tracked_as_cnt;
} vk_test_env_t;

typedef struct vk_cb {
    bs_mem_t *mem;
    uint8_t  *buf;
    uint32_t  cap;
    uint32_t  len;
    int       overflow;
} vk_cb_t;

/* Environment & resource lifecycle (100% public bs_core / bs_mem / bs_forge / vk.v1 APIs) */
int      vk_test_env_boot(vk_test_env_t *e, uint32_t uma_bytes);
void     vk_test_env_destroy(vk_test_env_t *e);
int      vk_test_get_shader_stats(const vk_test_env_t *e, p_vk_shader_stats_t *out);
uint32_t vk_test_uma_stage(vk_test_env_t *e, const void *data, uint32_t len);
void     vk_test_create_img(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                            uint32_t vk_fmt, uint32_t vk_usage);
void     vk_test_track_img(vk_test_env_t *e, uint32_t slot);
void     vk_test_track_mem(vk_test_env_t *e, uint32_t mem_id);
void     vk_test_track_as(vk_test_env_t *e, uint32_t as_id);
void     vk_test_create_dev_mem(vk_test_env_t *e, uint32_t mem_id, uint64_t bytes);
void     vk_test_bind_buf(vk_test_env_t *e, uint32_t mem_id, uint32_t vbuf_id,
                          uint32_t bytes, uint64_t mem_offset);
void     vk_test_create_buf(vk_test_env_t *e, uint32_t mem_id, uint32_t vbuf_id, uint32_t bytes);
void     vk_test_create_sampler(vk_test_env_t *e, uint32_t slot);
void     vk_test_upload_shader(vk_test_env_t *e, uint32_t mod_id,
                               const uint32_t *words, uint32_t nwords);
void     vk_test_create_dsl_pl_1b(vk_test_env_t *e, uint32_t id, uint32_t desc_type,
                                  uint32_t count, uint32_t stage_flags);
void     vk_test_alloc_ds(vk_test_env_t *e, uint32_t ds_id, uint32_t dsl_id);
void     vk_test_write_ds_buf(vk_test_env_t *e, uint32_t ds_id, uint32_t binding,
                              uint32_t desc_type, uint32_t buf_slot, uint32_t range);
void     vk_test_write_ds_img(vk_test_env_t *e, uint32_t ds_id, uint32_t binding,
                              uint32_t array_elem, uint32_t desc_type,
                              uint32_t tex_slot, uint32_t smp_slot);
void     vk_test_create_gfx_pso_desc(vk_test_env_t *e, const vk_wire_gfx_pipe_desc_t *desc);
void     vk_test_create_gfx_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                                uint32_t vs_mod, uint32_t fs_mod,
                                uint32_t vk_fmt, uint32_t w, uint32_t h);
void     vk_test_create_compute_pso(vk_test_env_t *e, uint32_t pso_id,
                                    uint32_t pl_id, uint32_t cs_mod);
void     vk_test_wait_idle(bs_core_t *core, uint32_t timeout_ms);
void     vk_test_flush_pipelines(vk_test_env_t *e);
void     vk_test_commit_present(vk_test_env_t *e);
void     vk_test_commit_sync(vk_test_env_t *e, uint32_t wait_idle);
uint32_t vk_test_resolved_slot(const vk_test_env_t *e, uint32_t vtex);
int      vk_test_read_pixel(const vk_test_env_t *e, uint32_t vtex,
                            uint32_t w, uint32_t h, uint32_t x, uint32_t y,
                            uint8_t out_px[4]);
int      vk_test_read_pixel_f16(const vk_test_env_t *e, uint32_t vtex,
                                uint32_t w, uint32_t h, uint32_t x, uint32_t y,
                                float out_rgba[4]);
float    vk_test_fp16_to_f32(uint16_t h);

/* Bounds-checked command-stream builder (100% bs_mem_copy / bs_mem_zero) */
void vk_cb_init(vk_cb_t *cb, bs_mem_t *mem, uint8_t *buf, uint32_t cap);
void vk_cb_emit(vk_cb_t *cb, const void *pkt, uint32_t bytes);
vk_wire_dyn_att_t vk_test_dyn_att(uint32_t tex_slot, uint32_t vk_fmt,
                                  uint32_t w, uint32_t h, uint32_t load_op, uint32_t store_op);
void vk_cb_begin_dyn(vk_cb_t *cb, uint32_t w, uint32_t h,
                     uint8_t color_cnt, uint8_t has_depth, uint8_t has_stencil,
                     const vk_wire_dyn_att_t *atts);
void vk_cb_begin_dyn_clear(vk_cb_t *cb, uint32_t tex_slot, uint32_t vk_fmt,
                           uint32_t w, uint32_t h, const float rgba[4]);
void vk_cb_begin_dyn_load(vk_cb_t *cb, uint32_t tex_slot, uint32_t vk_fmt,
                          uint32_t w, uint32_t h);
void vk_cb_end_rp(vk_cb_t *cb);
void vk_cb_bind_pipe(vk_cb_t *cb, uint32_t pso_id, uint32_t is_compute);
void vk_cb_set_vp(vk_cb_t *cb, float x, float y, float w, float h,
                  uint32_t sc_w, uint32_t sc_h);
void vk_cb_set_sc(vk_cb_t *cb, int32_t x, int32_t y, uint32_t w, uint32_t h);
void vk_cb_set_vp_sc(vk_cb_t *cb, uint32_t w, uint32_t h);
void vk_cb_bind_ds(vk_cb_t *cb, uint32_t set_idx, uint32_t ds_id,
                   uint32_t pl_id, uint32_t is_compute);
void vk_cb_draw(vk_cb_t *cb, uint32_t vtx_cnt, uint32_t inst_cnt);
void vk_cb_dispatch(vk_cb_t *cb, uint32_t gx, uint32_t gy, uint32_t gz);
void vk_cb_barrier(vk_cb_t *cb, uint32_t flags,
                   uint64_t src_stage, uint64_t dst_stage,
                   uint64_t src_acc, uint64_t dst_acc,
                   uint16_t mem_cnt, const uint32_t *img_slots, uint16_t img_cnt);
void vk_cb_copy_buf(vk_cb_t *cb, uint32_t src_slot, uint32_t dst_slot,
                    uint32_t src_off, uint32_t dst_off, uint32_t bytes);
void vk_cb_copy_img(vk_cb_t *cb, uint32_t src_slot, uint32_t dst_slot,
                    uint32_t w, uint32_t h);
void vk_cb_fill_buf(vk_cb_t *cb, uint32_t dst_slot, uint64_t bytes, uint32_t pattern);
void vk_cb_update_buf(vk_cb_t *cb, uint32_t dst_slot, uint32_t uma_off, uint32_t bytes);
void vk_cb_copy_buf_to_img(vk_cb_t *cb, uint32_t src_buf, uint32_t dst_img,
                           uint32_t w, uint32_t h);
void vk_cb_clear_img(vk_cb_t *cb, uint32_t img_slot, uint32_t vk_fmt,
                     uint32_t w, uint32_t h, const float rgba[4]);
void vk_cb_draw_quad_pass(vk_cb_t *cb, uint32_t dst_tex, uint32_t vk_fmt,
                          uint32_t w, uint32_t h, uint32_t pso_id,
                          uint32_t ds_id, uint32_t pl_id);

int  vk_test_nib_read_str(const bs_nibbler_archive_t *ar, const char *entry,
                          char *buf, size_t cap);
int  vk_test_nib_check_spv_magic(const bs_nibbler_archive_t *ar, const char *entry);
int  vk_test_nib_read_u32s(const bs_nibbler_archive_t *ar, const char *entry,
                           uint32_t *out, uint32_t cnt);

#endif /* VK_TEST_HARNESS_H */
