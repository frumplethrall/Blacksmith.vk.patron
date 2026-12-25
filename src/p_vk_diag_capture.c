/*
 * Blacksmith/patrons/patron_vk/src/p_vk_diag_capture.c
 * Layer-2b deep module: Per-instance diagnostic frame capture, atlas pass tracer,
 * texture/bindless snapshot dumper, shader bundle & reject recorder, and
 * pipeline/DSL/obs/mem-bind logger (zero mutable globals).
 */
#include "p_vk_diag_capture.h"
#include "p_vk_diag_draw.h"
#include "p_vk_diag_dump.h"
#include "p_vk_cmd_stream.h"

#include "bs_core_abi.h"
#include "bs_bellows_lock.h"
#include "bs_nibbler.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_smelter.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_runtime_contract.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_abi_maps.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_images.h"
#include "p_vk_rt_pipes.h"
#include "bs_abi_vk_wire.h"

#include <stdio.h>
#include <string.h>

#define VK_DIAG_MAX_MEM_BIND_LINES   4096u
#define VK_DIAG_MAX_ATLAS_LINES      5000u
#define VK_DIAG_MAX_CAP_SHADERS      512u
#define VK_DIAG_MAX_CAP_DS           4096u
#define VK_DIAG_MAX_CAP_TARGETS      256u
#define VK_DIAG_MAX_CAP_VBUFS        2048u
#define VK_DIAG_MAX_PROBE_PASS_DS    32u
#define VK_DIAG_MAX_NAN_SAMPLED_TEXS 24u
#define VK_DIAG_DEFAULT_TEX_MAX_MB   64u
#define VK_DIAG_DEFAULT_BUF_MAX_MB   4u
#define VK_DIAG_MAX_REJ_CAP_HASHES   128u
#define VK_DIAG_MAX_PASS_CAP_HASHES  2048u
#define VK_DIAG_MAX_DS_LOG_BINDS     64u
#define VK_DIAG_MAX_PASS_PROBES      256u
#define VK_DIAG_PROBE_MIN_W          128u
#define VK_DIAG_PROBE_MIN_H          64u
#define VK_DIAG_PROBE_MAX_NAN_SNAPS  4u
#define VK_DIAG_PROBE_MAX_INF_SNAPS  4u
#define VK_DIAG_PROBE_MAX_ZERO_SNAPS 8u
#define VK_DIAG_DEFAULT_ATLAS_DIM    1024u
#define VK_DIAG_FMT_R8_UNORM         10u
#define VK_DIAG_FMT_R16_FLOAT        25u
#define VK_DIAG_3D_DRAW_THRESH       50u
#define VK_DIAG_SECOND_FLIP_DELTA    150u
#define VK_DIAG_DEFAULT_LIVE_TRIGGER "/tmp/bs_capture_now"

#ifndef VK_CMD_MAX
#define VK_CMD_MAX                   (VK_CMD_TRACE_RAYS_INDIRECT + 1u)
#endif

typedef enum diag_cap_mode {
    DIAG_CAP_IDLE = 0,
    DIAG_CAP_SCHEDULED,
    DIAG_CAP_3D,
    DIAG_CAP_INSPECT,
    DIAG_CAP_LIVE
} diag_cap_mode_t;

struct vk_diag_capture {
    bs_mem_t               *mem;
    uint8_t                 gputrace_active;
    uint8_t                 cap_3d_done;
    uint8_t                 atlas_pass_on;
    uint8_t                 session_logs;
    const bs_forge_frame_contract_v1_t  *frame;
    bs_core_cmd_t                       *core_cmd;
    bs_core_cmd_enc_t                   *primary_enc;
    const bs_forge_display_service_v1_t *disp_svc;
    const p_vk_kit_buffer_t             *mm;
    bs_nibbler_t                        *nibbler;
    const bs_anvil_t                    *rg;
    const p_vk_images_t     *tex;
    const p_vk_descriptors_t    *desc;
    const p_vk_shader_sched_t    *comp;
    const p_vk_rt_pipes_t       *rt;
    p_vk_diag_draw_t            *draw_cap;
    vk_diag_prof_state_t         prof;

    char     cap_dir[512];
    char     live_trigger_path[512];
    uint32_t target_flip;
    uint32_t inspect_flip;
    uint32_t atlas_min_w;
    uint32_t atlas_min_h;
    uint32_t atlas_max_passes;
    int      enable_gputrace;

    bs_lock_t       cap_mtx;
    diag_cap_mode_t cap_mode;
    char            cap_tag[32];
    char            cap_out_dir[544];
    uint32_t        cap_end_flip;
    uint32_t        live_seq;
    uint32_t        live_req_pending;
    uint64_t        last_trig_poll_ns;
    uint32_t        bundle_cap_active;
    bs_os_file_t           *cap_fp;

    vk_diag_cap_shader_t *cap_shaders;
    uint32_t              cap_shader_cnt;
    uint32_t              cap_shaders_dropped;
    vk_diag_cap_ds_t     *cap_ds;
    uint32_t              cap_ds_cnt;
    vk_diag_cap_target_t *cap_targets;
    uint32_t              cap_target_cnt;
    vk_diag_cap_vbuf_t   *cap_vbufs;
    uint32_t              cap_vbuf_cnt;
    vk_diag_cap_rt_pipe_t cap_rt_pipes[64];
    uint32_t              cap_rt_pipe_cnt;
    uint32_t              tex_max_mb;
    uint32_t              buf_max_mb;
    char                  explicit_vbufs[256];
    char                  explicit_texs[256];

    uint64_t  rej_cap_hashes[VK_DIAG_MAX_REJ_CAP_HASHES];
    uint32_t  rej_cap_count;
    uint64_t *pass_cap_hashes;
    uint32_t  pass_cap_count;

    bs_os_file_t    *atlas_fp;
    uint32_t atlas_lines;
    uint32_t atlas_passes;

    bs_os_file_t    *mbfp;
    uint32_t mblines;

    void          (*flush_for_probe)(void *cb_ctx);
    void           *flush_ctx;
    bs_os_file_t   *pass_probe_fp;
    uint32_t        cur_pl_id[2];
    uint32_t        probe_cur_ds[8];
    uint32_t        probe_pass_ds[VK_DIAG_MAX_PROBE_PASS_DS];
    uint32_t        probe_pass_ds_cnt;
    uint32_t        probe_c_vtex[BS_CORE_MAX_COLOR_ATTS];
    uint32_t        probe_c_cnt;
    uint32_t        probe_vs_mod;
    uint32_t        probe_fs_mod;
    uint32_t        probe_pass_idx;
    uint8_t         probe_has_draw;
    uint8_t         in_pass_probe;
    uint8_t         probe_nan_snaps;
    uint8_t         probe_inf_snaps;
    uint8_t         probe_zero_snaps;
    double          probe_prev_zero_pct;
    uint32_t        cap_pass_seq;
    uint32_t        occ_depth_vtex;
    uint32_t        occ_depth_pass_idx;
    uint8_t         occ_depth_snaps;
};

/* ============================================================================
 * Shader Recording & Per-Frame SPIR-V Manifest Dump
 * ============================================================================ */

static void diag_lock_io_cb(void *lock_ctx) {
    bs_lock_lock(&((vk_diag_capture_t *)lock_ctx)->cap_mtx);
}

static void diag_unlock_io_cb(void *lock_ctx) {
    bs_lock_unlock(&((vk_diag_capture_t *)lock_ctx)->cap_mtx);
}

static vk_diag_dump_ctx_t diag_make_dump_ctx(vk_diag_capture_t *dc) {
    return (vk_diag_dump_ctx_t){
        dc->mem, dc->frame, dc->core_cmd, dc->disp_svc, dc->mm, dc->nibbler,
        dc->rg, dc->tex, dc->desc, dc->comp, dc->rt, diag_lock_io_cb, diag_unlock_io_cb, dc
    };
}

static void diag_record_target(vk_diag_capture_t *dc, uint32_t vtex_id, uint8_t role) {
    if (!dc || dc->cap_mode == DIAG_CAP_IDLE || !dc->cap_targets ||
        vtex_id == 0u || vtex_id == BS_CORE_NO_COLOR_SLOT || vtex_id == VK_WIRE_SWAPCHAIN_TEX_ID) {
        return;
    }
    for (uint32_t i = 0u; i < dc->cap_target_cnt; i++) {
        if (dc->cap_targets[i].vtex_id == vtex_id) {
            dc->cap_targets[i].roles |= role;
            return;
        }
    }
    if (dc->cap_target_cnt >= VK_DIAG_MAX_CAP_TARGETS) return;
    dc->cap_targets[dc->cap_target_cnt++] = (vk_diag_cap_target_t){ vtex_id, role };
}

static void diag_record_vbuf(vk_diag_capture_t *dc, uint32_t vbuf_id, uint8_t role) {
    if (!dc || dc->cap_mode == DIAG_CAP_IDLE || !dc->cap_vbufs) return;
    p_vk_diag_record_vbuf_prio(dc->cap_vbufs, &dc->cap_vbuf_cnt, VK_DIAG_MAX_CAP_VBUFS, vbuf_id, role);
}

static int diag_ds_track_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    vk_diag_capture_t *dc = (vk_diag_capture_t *)user_ctx;
    if (!dc || !b || b->slot == 0u) return 0;
    if (b->desc_type == VK_DT_STORAGE_IMAGE) {
        diag_record_target(dc, b->slot, VK_DIAG_TARG_UAV);
    } else if (vk_dt_is_buffer(b->desc_type)) {
        uint8_t role = vk_dt_is_storage_write(b->desc_type) ? VK_DIAG_VBUF_SSBO : VK_DIAG_VBUF_UBO;
        diag_record_vbuf(dc, b->slot, role);
    }
    return 0;
}

static void diag_record_ds(vk_diag_capture_t *dc, uint32_t ds_id, uint32_t pl_id, uint32_t set_idx) {
    if (!dc || dc->cap_mode == DIAG_CAP_IDLE || !dc->cap_ds || ds_id == 0u || ds_id == 0xFFFFFFFFu) {
        return;
    }
    for (uint32_t i = 0u; i < dc->cap_ds_cnt; i++) {
        if (dc->cap_ds[i].ds_id == ds_id) {
            dc->cap_ds[i].bind_count++;
            if (dc->cap_ds[i].pl_id == 0u && pl_id != 0u) dc->cap_ds[i].pl_id = pl_id;
            return;
        }
    }
    if (dc->cap_ds_cnt >= VK_DIAG_MAX_CAP_DS) return;
    dc->cap_ds[dc->cap_ds_cnt++] = (vk_diag_cap_ds_t){ ds_id, pl_id, set_idx, 1u };
    if (dc->desc && p_vk_descriptors_ds_is_valid(dc->desc, ds_id)) {
        (void)p_vk_descriptors_ds_for_each_binding(dc->desc, ds_id, diag_ds_track_cb, dc);
    }
}

static void diag_record_shader(vk_diag_capture_t *dc, uint32_t mod_id, uint8_t stage,
                               uint32_t sample_vid, uint32_t sample_phys, uint32_t sample_pl_id) {
    if (!dc || dc->cap_mode == DIAG_CAP_IDLE || !dc->cap_shaders || mod_id == 0u) return;
    for (uint32_t i = 0u; i < dc->cap_shader_cnt; i++) {
        if (dc->cap_shaders[i].mod_id == mod_id && dc->cap_shaders[i].stage == stage) {
            dc->cap_shaders[i].bind_count++;
            if (dc->cap_shaders[i].sample_pl_id == 0u && sample_pl_id != 0u) {
                dc->cap_shaders[i].sample_pl_id = sample_pl_id;
            }
            return;
        }
    }
    if (dc->cap_shader_cnt >= VK_DIAG_MAX_CAP_SHADERS) {
        dc->cap_shaders_dropped++;
        return;
    }
    vk_diag_cap_shader_t *e = &dc->cap_shaders[dc->cap_shader_cnt++];
    e->mod_id       = mod_id;
    e->sample_vid   = sample_vid;
    e->sample_phys  = sample_phys;
    e->sample_pl_id = sample_pl_id;
    e->bind_count   = 1u;
    e->stage        = stage;
}

static void diag_dump_shaders_dir(vk_diag_capture_t *dc, const char *out_dir, const char *tag) {
    if (!dc) return;
    vk_diag_dump_ctx_t dctx = diag_make_dump_ctx(dc);
    p_vk_diag_dump_shaders(&dctx, out_dir, tag, dc->cap_shaders, dc->cap_shader_cnt, dc->cap_shaders_dropped);
    dc->cap_shader_cnt      = 0u;
    dc->cap_shaders_dropped = 0u;
}

/* ============================================================================
 * Table-Driven Command Trace Logging (kDiagCmdLogHandlers[VK_CMD_MAX])
 * ============================================================================ */

typedef struct vk_cap_ds_log_ctx {
    const p_vk_images_t *tex;
    bs_os_file_t               *f;
    uint32_t            count;
} vk_cap_ds_log_ctx_t;

typedef void (*diag_cmd_log_fn_t)(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                  const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st);

static int diag_ds_log_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    vk_cap_ds_log_ctx_t *lc = (vk_cap_ds_log_ctx_t *)user_ctx;
    if (lc->count >= VK_DIAG_MAX_DS_LOG_BINDS) return 1;
    lc->count++;
    if (vk_dt_is_sampled_image(b->desc_type) || b->desc_type == VK_DT_STORAGE_IMAGE) {
        uint32_t ps = p_vk_images_peek_phys(lc->tex, b->slot);
        bs_os_file_printf(lc->f, " b%u:T(%u->p%u)", b->binding, b->slot, ps);
    } else if (vk_dt_is_buffer(b->desc_type)) {
        bs_os_file_printf(lc->f, " b%u:B(%u+%u)", b->binding, b->slot, b->buf_offset);
    }
    return 0;
}

static void diag_log_begin_pass(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    const vk_cmd_begin_pass_t *c = (const vk_cmd_begin_pass_t *)h;
    uint32_t cs = c->color_slot, ds = c->depth_slot;
    int cs_rg = p_vk_images_slot_is_rg_managed(cs);
    int ds_rg = p_vk_images_slot_is_rg_managed(ds);
    bs_anvil_tex_info_t ci = {0}, di = {0};
    if (cs_rg) dc->frame->get_tex_info(dc->rg, cs, &ci);
    if (ds_rg) dc->frame->get_tex_info(dc->rg, ds, &di);
    bs_os_file_printf(f, "BEGIN_PASS c0=%u(%ux%u fmt=%u) d=%u(%ux%u fmt=%u) load=%u/%u store=%u/%u clr=%u(%.2f,%.2f,%.2f,%.2f) ec=%u\n",
            cs, cs_rg ? ci.width : st->width, cs_rg ? ci.height : st->height,
            cs_rg ? ci.fmt : c->color_fmt,
            ds, ds_rg ? di.width : 0u, ds_rg ? di.height : 0u, ds_rg ? di.fmt : 0u,
            c->color_load, c->depth_load, c->color_store, c->depth_store,
            c->clear_color, c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3], c->extra_color_count);
}

static void diag_log_end_pass(const vk_diag_capture_t *dc, bs_os_file_t *f,
                              const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)h; (void)st;
    bs_os_file_printf(f, "END_PASS\n");
}

static void diag_log_bind_pipe(const vk_diag_capture_t *dc, bs_os_file_t *f,
                               const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_bind_pipe_t *c = (const vk_cmd_bind_pipe_t *)h;
    bs_os_file_printf(f, "  BIND_PIPE vid=%u comp=%u\n", c->pso_slot, c->is_compute);
}

static void diag_log_bind_arg(const vk_diag_capture_t *dc, bs_os_file_t *f,
                              const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st;
    const vk_cmd_bind_arg_t *c = (const vk_cmd_bind_arg_t *)h;
    if (c->arg_kind == BS_CORE_ARG_TEXTURE) {
        uint32_t ts = c->slot;
        int ts_rg = p_vk_images_slot_is_rg_managed(ts);
        bs_anvil_tex_info_t ti = {0};
        if (ts_rg) dc->frame->get_tex_info(dc->rg, ts, &ti);
        bs_os_file_printf(f, "    ARG_TEX set=%u b=%u slot=%u(%ux%u fmt=%u mips=%u fl=0x%x)\n",
                c->set_idx, c->binding, ts,
                ts_rg ? ti.width : 0u, ts_rg ? ti.height : 0u,
                ts_rg ? ti.fmt : 0u, ts_rg ? ti.mips : 0u,
                ts_rg ? (uint32_t)ti.flags : 0u);
    } else if (c->arg_kind == BS_CORE_ARG_BUFFER) {
        bs_os_file_printf(f, "    ARG_BUF set=%u b=%u slot=%u off=%u\n",
                c->set_idx, c->binding, c->slot, c->byte_offset);
    } else if (c->arg_kind == BS_CORE_ARG_SAMPLER) {
        bs_os_file_printf(f, "    ARG_SMP set=%u b=%u slot=%u\n",
                c->set_idx, c->binding, c->slot);
    }
}

static void diag_log_draw(const vk_diag_capture_t *dc, bs_os_file_t *f,
                          const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_draw_t *c = (const vk_cmd_draw_t *)h;
    bs_os_file_printf(f, "    DRAW v=%u inst=%u fv=%u fi=%u\n",
            c->vertex_count, c->instance_count, c->first_vertex, c->first_instance);
}

static void diag_log_draw_indexed(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                  const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_draw_indexed_t *c = (const vk_cmd_draw_indexed_t *)h;
    bs_os_file_printf(f, "    DRAW_INDEXED idx=%u inst=%u fi=%u vo=%d finst=%u\n",
            c->index_count, c->instance_count, c->first_index, c->vertex_offset, c->first_instance);
}

static void diag_log_draw_indirect(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                   const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_draw_indexed_indirect_t *c = (const vk_cmd_draw_indexed_indirect_t *)h;
    bs_os_file_printf(f, "    DRAW_IND(op=%u) buf=%u off=%u cnt=%u str=%u\n",
            h->op, c->buf_slot, c->byte_offset, c->draw_count, c->stride);
}

static void diag_log_draw_ind_cnt(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                  const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_draw_indirect_count_t *c = (const vk_cmd_draw_indirect_count_t *)h;
    bs_os_file_printf(f, "    DRAW_IND_CNT(op=%u) buf=%u off=%u cnt_buf=%u cnt_off=%u max=%u str=%u\n",
            h->op, c->buf_slot, c->byte_offset, c->cnt_slot, c->cnt_offset, c->max_draw_count, c->stride);
}

static void diag_log_draw_mesh(const vk_diag_capture_t *dc, bs_os_file_t *f,
                               const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_draw_mesh_tasks_t *c = (const vk_cmd_draw_mesh_tasks_t *)h;
    bs_os_file_printf(f, "    DRAW_MESH %ux%ux%u\n", c->gx, c->gy, c->gz);
}

static void diag_log_draw_mesh_ind(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                   const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_draw_indexed_indirect_t *c = (const vk_cmd_draw_indexed_indirect_t *)h;
    bs_os_file_printf(f, "    DRAW_MESH_IND buf=%u off=%u cnt=%u str=%u\n",
            c->buf_slot, c->byte_offset, c->draw_count, c->stride);
}

static void diag_log_dispatch(const vk_diag_capture_t *dc, bs_os_file_t *f,
                              const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    const vk_cmd_dispatch_t *c = (const vk_cmd_dispatch_t *)h;
    uint32_t ps = st->cur_comp_slot;
    uint32_t wg[3] = { 0u, 0u, 0u };
    uint64_t ovf_m[2] = { 0ull, 0ull };
    p_vk_shader_sched_get_cs_wg(dc->comp, ps, wg);
    p_vk_descriptors_get_ovf_dirty_masks(dc->desc, ovf_m);
    bs_os_file_printf(f, "  DISPATCH pso=%u vid=%u cs=%u %ux%ux%u tpg=%ux%ux%u ovf=0x%llx:%llx\n",
            ps, st->cur_comp_vid, st->cur_comp_mod_id,
            c->gx, c->gy, c->gz, wg[0], wg[1], wg[2],
            (unsigned long long)ovf_m[1], (unsigned long long)ovf_m[0]);
}

static void diag_log_dispatch_ind(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                  const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    const vk_cmd_dispatch_indirect_t *c = (const vk_cmd_dispatch_indirect_t *)h;
    uint64_t ovf_m[2] = { 0ull, 0ull };
    p_vk_descriptors_get_ovf_dirty_masks(dc->desc, ovf_m);
    bs_os_file_printf(f, "  DISPATCH_IND pso=%u vid=%u cs=%u buf=%u off=%u ovf=0x%llx:%llx\n",
            st->cur_comp_slot, st->cur_comp_vid, st->cur_comp_mod_id,
            c->buf_slot, c->byte_offset,
            (unsigned long long)ovf_m[1], (unsigned long long)ovf_m[0]);
}

static void diag_log_img_xfer(const vk_diag_capture_t *dc, bs_os_file_t *f,
                              const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    const int is_blit = (h->op == VK_CMD_BLIT_IMG);
    uint32_t src_v = is_blit ? ((const vk_cmd_blit_img_t *)h)->src_slot
                             : ((const vk_cmd_copy_img_t *)h)->src_slot;
    uint32_t dst_v = is_blit ? ((const vk_cmd_blit_img_t *)h)->dst_slot
                             : ((const vk_cmd_copy_img_t *)h)->dst_slot;
    uint32_t ss = p_vk_images_peek_phys(dc->tex, src_v);
    uint32_t ds = p_vk_images_peek_phys(dc->tex, dst_v);
    int ss_rg = p_vk_images_slot_is_rg_managed(ss);
    int ds_rg = p_vk_images_slot_is_rg_managed(ds);
    bs_anvil_tex_info_t si = {0}, di = {0};
    if (ss_rg) dc->frame->get_tex_info(dc->rg, ss, &si);
    if (ds_rg) dc->frame->get_tex_info(dc->rg, ds, &di);
    bs_os_file_printf(f, "  %s src=%u->p%u(%ux%u fmt=%u) -> dst=%u->p%u(%ux%u fmt=%u)",
            is_blit ? "BLIT_IMG" : "COPY_IMG",
            src_v, ss, ss_rg ? si.width : st->width, ss_rg ? si.height : st->height,
            ss_rg ? si.fmt : BS_CORE_FMT_BGRA8_UNORM,
            dst_v, ds, ds_rg ? di.width : st->width, ds_rg ? di.height : st->height,
            ds_rg ? di.fmt : BS_CORE_FMT_BGRA8_UNORM);
    if (is_blit) {
        const vk_cmd_blit_img_t *b = (const vk_cmd_blit_img_t *)h;
        bs_os_file_printf(f, " dst=(%d,%d)-(%d,%d)\n", b->dst_x0, b->dst_y0, b->dst_x1, b->dst_y1);
    } else {
        const vk_cmd_copy_img_t *c = (const vk_cmd_copy_img_t *)h;
        bs_os_file_printf(f, " %ux%ux%u\n", c->ext_w, c->ext_h, c->ext_d);
    }
}

static void diag_log_viewport(const vk_diag_capture_t *dc, bs_os_file_t *f,
                              const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_viewport_t *c = (const vk_cmd_viewport_t *)h;
    bs_os_file_printf(f, "    VP (%.1f,%.1f %.1fx%.1f z=%.2f..%.2f) first=%u cnt=%u\n",
            c->x, c->y, c->w, c->h_vp, c->min_z, c->max_z,
            c->first_vp & ~VK_WIRE_VP_EXACT_COUNT_BIT, c->vp_count);
}

static void diag_log_scissor(const vk_diag_capture_t *dc, bs_os_file_t *f,
                             const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_scissor_t *c = (const vk_cmd_scissor_t *)h;
    bs_os_file_printf(f, "    SCISSOR (%d,%d %ux%u) first=%u cnt=%u\n",
            c->x, c->y, c->w, c->h_sc, c->first_sc & ~VK_WIRE_VP_EXACT_COUNT_BIT, c->sc_count);
}

static void diag_log_dyn_state(const vk_diag_capture_t *dc, bs_os_file_t *f,
                               const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_set_dyn_state_t *c = (const vk_cmd_set_dyn_state_t *)h;
    bs_os_file_printf(f, "    DYN_STATE mask=0x%x cull=%u ff=%u dt=%u dw=%u dop=%u st=%u sref=0x%x sop=0x%x\n",
            c->mask, c->cull_mode, c->front_face, c->depth_test, c->depth_write, c->depth_op,
            c->stencil_enable, c->stencil_ref, c->stencil_op_pack);
}

static void diag_log_clear_att(const vk_diag_capture_t *dc, bs_os_file_t *f,
                               const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_clear_att_t *c = (const vk_cmd_clear_att_t *)h;
    bs_os_file_printf(f, "    CLEAR_ATT aspect=0x%x catt=%u rect=(%d,%d %ux%u) rgba=(%.3f,%.3f,%.3f,%.3f) d=%.3f s=%u\n",
            c->aspect_mask, c->color_attachment, c->rect_x, c->rect_y, c->rect_w, c->rect_h,
            c->rgba[0], c->rgba[1], c->rgba[2], c->rgba[3], c->depth, c->stencil);
}

static void diag_log_clear_img(const vk_diag_capture_t *dc, bs_os_file_t *f,
                               const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_clear_img_t *c = (const vk_cmd_clear_img_t *)h;
    bs_os_file_printf(f, "  CLEAR_IMG img=%u is_d=%u aspect=0x%x d=%.3f s=%u\n",
            c->img_slot, c->is_depth, c->aspect_mask, c->depth, c->stencil);
}

static void diag_log_vbuf_bind(const vk_diag_capture_t *dc, bs_os_file_t *f,
                               const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st;
    const int is_ib = (h->op == VK_CMD_BIND_IB);
    uint32_t slot = is_ib ? ((const vk_cmd_bind_ib_t *)h)->slot
                          : ((const vk_cmd_bind_vb_t *)h)->slot;
    uint32_t off  = is_ib ? ((const vk_cmd_bind_ib_t *)h)->byte_offset
                          : ((const vk_cmd_bind_vb_t *)h)->byte_offset;
    uint32_t cs = 0u, cg = 0u, boff = 0u, mem = 0u, sh = 0u, bsz = 0u;
    vk_mem_vbuf_info_t vi;
    if (dc->mm && p_vk_kit_buffer_vbuf_get_info(dc->mm, slot, &vi)) {
        cs = (uint32_t)(vi.buf_id.raw & 0xFFFFFFFFull);
        cg = (uint32_t)(vi.buf_id.raw >> 32);
        boff = vi.base_off;
        mem = vi.slab_id; sh = vi.is_shared; bsz = vi.byte_size;
    }
    if (is_ib) {
        const vk_cmd_bind_ib_t *c = (const vk_cmd_bind_ib_t *)h;
        bs_os_file_printf(f, "    BIND_IB vbuf=%u(cs=%u:%u mem=%u sh=%u sz=%u) off=%u+boff=%u idx_type=%u\n",
                slot, cs, cg, mem, sh, bsz, off, boff, c->index_type);
    } else {
        const vk_cmd_bind_vb_t *c = (const vk_cmd_bind_vb_t *)h;
        bs_os_file_printf(f, "    BIND_VB b=%u vbuf=%u(cs=%u:%u mem=%u sh=%u sz=%u) off=%u+boff=%u\n",
                c->binding, slot, cs, cg, mem, sh, bsz, off, boff);
    }
}

static void diag_log_bind_ds(const vk_diag_capture_t *dc, bs_os_file_t *f,
                             const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st;
    const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)h;
    uint32_t sid_tmp = 0u, sc = 0u, dc_cnt = 0u;
    const uint32_t *sids = NULL, *doffs = NULL;
    p_vk_descriptors_unpack_bind_ds(dh, h->size, &sid_tmp, &sids, &sc, &doffs, &dc_cnt);
    uint32_t d0 = (sc > 0u && sids) ? sids[0] : 0u;
    bs_os_file_printf(f, "    BIND_DS set=%u cnt=%u ds0=%u", dh->set_idx, sc, d0);
    if (sc > 1u && sids) {
        bs_os_file_printf(f, " ds=[");
        for (uint32_t si = 0u; si < sc && si < 8u; si++) {
            bs_os_file_printf(f, "%s%u", si ? "," : "", sids[si]);
        }
        bs_os_file_printf(f, "]");
    }
    bs_os_file_printf(f, " pl=%u dyn=%u[", dh->pl_id, dc_cnt);
    for (uint32_t di = 0u; di < dc_cnt && di < 8u; di++) {
        bs_os_file_printf(f, "%s%u", di ? "," : "", doffs ? doffs[di] : 0u);
    }
    bs_os_file_printf(f, "]");
    vk_cap_ds_log_ctx_t lc = { dc->tex, f, 0u };
    for (uint32_t si = 0u; si < sc && si < 8u && sids && lc.count < VK_DIAG_MAX_DS_LOG_BINDS; si++) {
        if (p_vk_descriptors_ds_is_valid(dc->desc, sids[si])) {
            (void)p_vk_descriptors_ds_for_each_binding(dc->desc, sids[si], diag_ds_log_cb, &lc);
        }
    }
    bs_os_file_printf(f, "\n");
}

static void diag_log_raster_state(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                  const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_set_raster_state_t *c = (const vk_cmd_set_raster_state_t *)h;
    bs_os_file_printf(f, "    RASTER_STATE mask=0x%x bias=(%.3f,%.3f,%.3f) bias_en=%u clip=%u fill=%u\n",
            c->mask, c->depth_bias, c->slope_scale, c->bias_clamp,
            c->depth_bias_enable, c->depth_clip_clamp, c->fill_mode_lines);
}

static void diag_log_barrier(const vk_diag_capture_t *dc, bs_os_file_t *f,
                             const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc;
    if (h->size < (uint16_t)sizeof(vk_cmd_barrier_t)) return;
    const vk_cmd_barrier_t *b = (const vk_cmd_barrier_t *)h;
    bs_os_file_printf(f, "  BARRIER flags=0x%x src=0x%llx dst=0x%llx sacc=0x%llx dacc=0x%llx dep=0x%x m=%u b=%u i=%u ev=%u in_pass=%u def_open=%u",
            b->flags, (unsigned long long)b->src_stage_mask, (unsigned long long)b->dst_stage_mask,
            (unsigned long long)b->src_access_mask, (unsigned long long)b->dst_access_mask,
            b->dep_flags, b->mem_cnt, b->buf_cnt, b->img_cnt, b->event_cnt,
            st->in_pass, st->deferred_render_pass_open);
    uint32_t n_img = 0u;
    const uint32_t *islots = vk_cmd_barrier_img_slots(h, &n_img);
    if (n_img > 0u) {
        bs_os_file_printf(f, " imgs=[");
        for (uint32_t ii = 0u; ii < n_img; ii++) {
            bs_os_file_printf(f, "%s%u", ii ? "," : "", islots[ii]);
        }
        bs_os_file_printf(f, "]");
    }
    bs_os_file_printf(f, "\n");
}

static void diag_log_copy_buf(const vk_diag_capture_t *dc, bs_os_file_t *f,
                              const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    const vk_cmd_copy_buf_t *c = (const vk_cmd_copy_buf_t *)h;
    bs_os_file_printf(f, "  COPY_BUF src=%u+%u -> dst=%u+%u sz=%u\n",
            c->src_slot, c->src_offset, c->dst_slot, c->dst_offset, c->byte_size);
}

static void diag_log_copy_buf_to_img(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                     const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st;
    const vk_cmd_copy_buf_to_img_t *c = (const vk_cmd_copy_buf_to_img_t *)h;
    int dst_rg = p_vk_images_slot_is_rg_managed(c->dst_slot);
    bs_anvil_tex_info_t di = {0};
    if (dst_rg) dc->frame->get_tex_info(dc->rg, c->dst_slot, &di);
    bs_os_file_printf(f, "  COPY_BUF_TO_IMG buf=%u off=%llu -> tex=%u(%ux%u fmt=%u) dst=%d,%d,%d sz=%ux%ux%u rl=%u ih=%u\n",
            c->src_slot, (unsigned long long)c->buf_offset, c->dst_slot,
            dst_rg ? di.width : 0u, dst_rg ? di.height : 0u, dst_rg ? di.fmt : 0u,
            c->off_x, c->off_y, c->off_z,
            c->ext_w, c->ext_h, c->ext_d, c->buf_row_length, c->buf_img_height);
}

static void diag_log_push_const(const vk_diag_capture_t *dc, bs_os_file_t *f,
                                const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st;
    if (h->size < (uint16_t)sizeof(vk_cmd_push_const_t)) return;
    const vk_cmd_push_const_t *c = (const vk_cmd_push_const_t *)h;
    uint32_t avail = (uint32_t)h->size - (uint32_t)sizeof(*c);
    uint32_t nbytes = (c->byte_len < avail) ? c->byte_len : avail;
    uint32_t nw = nbytes / 4u;
    if (nw > 8u) nw = 8u;
    const uint32_t *w = (const uint32_t *)(c + 1);
    bs_os_file_printf(f, "    PUSH_CONST off=%u len=%u pl=%u stg=0x%x u32=[",
            c->offset, c->byte_len, c->pl_id, c->stage_flags);
    for (uint32_t i = 0u; i < nw; i++) {
        bs_os_file_printf(f, "%s0x%08x", i ? "," : "", w[i]);
    }
    bs_os_file_printf(f, "]\n");
}

static void diag_log_fill_buf(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_fill_buf_t *c = (const vk_cmd_fill_buf_t *)h;
    bs_os_file_printf(f, "  FILL_BUF dst=%u+%llu sz=%llu val=0x%08x\n", c->dst_slot, (unsigned long long)c->dst_offset, (unsigned long long)c->byte_size, c->fill_u32);
}
static void diag_log_update_buf(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_update_buf_t *c = (const vk_cmd_update_buf_t *)h;
    bs_os_file_printf(f, "  UPDATE_BUF dst=%u+%u sz=%u\n", c->dst_slot, c->dst_offset, c->byte_size);
}
static void diag_log_copy_img_to_buf(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_copy_img_to_buf_t *c = (const vk_cmd_copy_img_to_buf_t *)h;
    bs_os_file_printf(f, "  COPY_IMG_TO_BUF tex=%u -> buf=%u+%llu %ux%ux%u\n", c->src_slot, c->dst_slot, (unsigned long long)c->buf_offset, c->ext_w, c->ext_h, c->ext_d);
}
static void diag_log_resolve_img(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st; const vk_cmd_resolve_img_t *c = (const vk_cmd_resolve_img_t *)h;
    bs_os_file_printf(f, "  RESOLVE_IMG src=%u->p%u -> dst=%u->p%u %ux%ux%u\n", c->src_slot, p_vk_images_peek_phys(dc->tex, c->src_slot), c->dst_slot, p_vk_images_peek_phys(dc->tex, c->dst_slot), c->ext_w, c->ext_h, c->ext_d);
}
static void diag_log_push_desc(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_push_desc_host_t *c = (const vk_cmd_push_desc_host_t *)h;
    bs_os_file_printf(f, "    PUSH_DESC pl=%u set=%u writes=%u iub=%u bp=0x%x\n", c->pl_id, c->set_idx, c->write_count, c->iub_bytes, c->bind_point);
}
static void diag_log_rendering_locs(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_set_rendering_locs_t *c = (const vk_cmd_set_rendering_locs_t *)h;
    bs_os_file_printf(f, "    RENDERING_LOCS input=%u cnt=%u\n", c->is_input_indices, c->count);
}
static void diag_log_query_op(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_query_op_t *c = (const vk_cmd_query_op_t *)h;
    bs_os_file_printf(f, "  QUERY_OP op=%u qp=%u first=%u cnt=%u flags=0x%x\n", c->op, c->qp_id, c->first, c->count, c->flags);
}
static void diag_log_event_op(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_event_op_t *c = (const vk_cmd_event_op_t *)h;
    bs_os_file_printf(f, "  EVENT_OP ev=%u set=%u stg=0x%llx\n", c->ev_id, c->set_val, (unsigned long long)c->stage_mask);
}
static void diag_log_exec_secondary(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_exec_secondary_t *c = (const vk_cmd_exec_secondary_t *)h;
    bs_os_file_printf(f, "  EXEC_SECONDARY cb=%u\n", c->cb_id);
}
static void diag_log_pass_ext(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_set_pass_ext_t *c = (const vk_cmd_set_pass_ext_t *)h;
    bs_os_file_printf(f, "    PASS_EXT rmap=%u rt_arr=%u samp=%u vamp=%u\n", c->rate_map_slot, c->rt_array_len, c->sample_pos_count, c->vtx_amp_count);
}
static void diag_log_rt_op(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_rt_op_t *c = (const vk_cmd_rt_op_t *)h;
    bs_os_file_printf(f, "  RT_OP op=%u src=%u dst=%u tlas=%u inst=%u geoms=%u flags=0x%x\n", c->op, c->src_as_slot, c->dst_as_slot, c->build_desc.is_tlas, c->build_desc.inst_count, c->build_desc.geom_count, c->build_desc.reserved);
}
static void diag_log_fx_encode(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_fx_encode_t *c = (const vk_cmd_fx_encode_t *)h;
    bs_os_file_printf(f, "  FX_ENCODE slot=%u color=%u out=%u\n", c->params.fx_slot, c->params.color_slot, c->params.output_slot);
}
static void diag_log_dispatch_ml(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)dc; (void)st; const vk_cmd_dispatch_ml_t *c = (const vk_cmd_dispatch_ml_t *)h;
    bs_os_file_printf(f, "  DISPATCH_ML pso=%u binds=%u\n", c->dispatch.ml_pso_slot, c->dispatch.binding_count);
}
static void diag_log_trace_rays(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st; const vk_cmd_trace_rays_t *c = (const vk_cmd_trace_rays_t *)h;
    vk_rt_pipe_info_t ri; uint32_t vrt = p_vk_rt_pipes_cur_id(dc->rt);
    uint32_t cpso = (vrt && p_vk_rt_pipes_get_info(dc->rt, vrt, &ri)) ? ri.cpso_slot : 0u;
    bs_os_file_printf(f, "  TRACE_RAYS %ux%ux%u vrt=%u cpso=%u\n", c->width, c->height, c->depth, vrt, cpso);
}
static void diag_log_trace_rays_ind(const vk_diag_capture_t *dc, bs_os_file_t *f, const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    (void)st; const vk_cmd_trace_rays_ind_t *c = (const vk_cmd_trace_rays_ind_t *)h;
    vk_rt_pipe_info_t ri; uint32_t vrt = p_vk_rt_pipes_cur_id(dc->rt);
    uint32_t cpso = (vrt && p_vk_rt_pipes_get_info(dc->rt, vrt, &ri)) ? ri.cpso_slot : 0u;
    bs_os_file_printf(f, "  TRACE_RAYS_IND addr=0x%llx vrt=%u cpso=%u\n", (unsigned long long)c->indirect_addr, vrt, cpso);
}

typedef struct diag_cmd_log_spec {
    diag_cmd_log_fn_t fn;
    uint16_t          min_bytes;
} diag_cmd_log_spec_t;

static const diag_cmd_log_spec_t kDiagCmdLogHandlers[VK_CMD_MAX] = {
    [VK_CMD_BEGIN_PASS]                     = { diag_log_begin_pass,      (uint16_t)sizeof(vk_cmd_begin_pass_t)            },
    [VK_CMD_END_PASS]                       = { diag_log_end_pass,        (uint16_t)sizeof(vk_cmd_hdr_t)                   },
    [VK_CMD_END_RP_HOST]                    = { diag_log_end_pass,        (uint16_t)sizeof(vk_cmd_hdr_t)                   },
    [VK_CMD_BIND_PIPE]                      = { diag_log_bind_pipe,       (uint16_t)sizeof(vk_cmd_bind_pipe_t)             },
    [VK_CMD_PUSH_CONST]                     = { diag_log_push_const,      (uint16_t)sizeof(vk_cmd_push_const_t)            },
    [VK_CMD_BIND_ARG]                       = { diag_log_bind_arg,        (uint16_t)sizeof(vk_cmd_bind_arg_t)              },
    [VK_CMD_DRAW]                           = { diag_log_draw,            (uint16_t)sizeof(vk_cmd_draw_t)                  },
    [VK_CMD_DRAW_INDEXED]                   = { diag_log_draw_indexed,    (uint16_t)sizeof(vk_cmd_draw_indexed_t)          },
    [VK_CMD_DRAW_INDIRECT]                  = { diag_log_draw_indirect,   (uint16_t)sizeof(vk_cmd_draw_indexed_indirect_t) },
    [VK_CMD_DRAW_INDEXED_INDIRECT]          = { diag_log_draw_indirect,   (uint16_t)sizeof(vk_cmd_draw_indexed_indirect_t) },
    [VK_CMD_DRAW_INDIRECT_COUNT]            = { diag_log_draw_ind_cnt,    (uint16_t)sizeof(vk_cmd_draw_indirect_count_t)   },
    [VK_CMD_DRAW_INDEXED_INDIRECT_COUNT]    = { diag_log_draw_ind_cnt,    (uint16_t)sizeof(vk_cmd_draw_indirect_count_t)   },
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT] = { diag_log_draw_ind_cnt,    (uint16_t)sizeof(vk_cmd_draw_indirect_count_t)   },
    [VK_CMD_DRAW_MESH_TASKS]                = { diag_log_draw_mesh,       (uint16_t)sizeof(vk_cmd_draw_mesh_tasks_t)       },
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT]       = { diag_log_draw_mesh_ind,   (uint16_t)sizeof(vk_cmd_draw_indexed_indirect_t) },
    [VK_CMD_DISPATCH]                       = { diag_log_dispatch,        (uint16_t)sizeof(vk_cmd_dispatch_t)              },
    [VK_CMD_DISPATCH_INDIRECT]              = { diag_log_dispatch_ind,    (uint16_t)sizeof(vk_cmd_dispatch_indirect_t)     },
    [VK_CMD_COPY_IMG]                       = { diag_log_img_xfer,        (uint16_t)sizeof(vk_cmd_copy_img_t)              },
    [VK_CMD_BLIT_IMG]                       = { diag_log_img_xfer,        (uint16_t)sizeof(vk_cmd_blit_img_t)              },
    [VK_CMD_COPY_IMG_TO_BUF]                = { diag_log_copy_img_to_buf, (uint16_t)sizeof(vk_cmd_copy_img_to_buf_t)       },
    [VK_CMD_RESOLVE_IMG]                    = { diag_log_resolve_img,     (uint16_t)sizeof(vk_cmd_resolve_img_t)           },
    [VK_CMD_UPDATE_BUF]                     = { diag_log_update_buf,      (uint16_t)sizeof(vk_cmd_update_buf_t)            },
    [VK_CMD_FILL_BUF]                       = { diag_log_fill_buf,        (uint16_t)sizeof(vk_cmd_fill_buf_t)              },
    [VK_CMD_SET_VIEWPORT]                   = { diag_log_viewport,        (uint16_t)sizeof(vk_cmd_viewport_t)              },
    [VK_CMD_SET_SCISSOR]                    = { diag_log_scissor,         (uint16_t)sizeof(vk_cmd_scissor_t)               },
    [VK_CMD_SET_DYN_STATE]                  = { diag_log_dyn_state,       (uint16_t)sizeof(vk_cmd_set_dyn_state_t)         },
    [VK_CMD_CLEAR_ATT]                      = { diag_log_clear_att,       (uint16_t)sizeof(vk_cmd_clear_att_t)             },
    [VK_CMD_CLEAR_IMG]                      = { diag_log_clear_img,       (uint16_t)sizeof(vk_cmd_clear_img_t)             },
    [VK_CMD_BIND_VB]                        = { diag_log_vbuf_bind,       (uint16_t)sizeof(vk_cmd_bind_vb_t)               },
    [VK_CMD_BIND_IB]                        = { diag_log_vbuf_bind,       (uint16_t)sizeof(vk_cmd_bind_ib_t)               },
    [VK_CMD_BIND_DS_HOST]                   = { diag_log_bind_ds,         (uint16_t)sizeof(vk_cmd_bind_ds_host_t)          },
    [VK_CMD_PUSH_DESC_HOST]                 = { diag_log_push_desc,       (uint16_t)sizeof(vk_cmd_push_desc_host_t)        },
    [VK_CMD_SET_RENDERING_LOCS]             = { diag_log_rendering_locs,  (uint16_t)sizeof(vk_cmd_set_rendering_locs_t)    },
    [VK_CMD_QUERY_OP]                       = { diag_log_query_op,        (uint16_t)sizeof(vk_cmd_query_op_t)              },
    [VK_CMD_EVENT_OP]                       = { diag_log_event_op,        (uint16_t)sizeof(vk_cmd_event_op_t)              },
    [VK_CMD_EXEC_SECONDARY]                 = { diag_log_exec_secondary,  (uint16_t)sizeof(vk_cmd_exec_secondary_t)        },
    [VK_CMD_SET_PASS_EXT]                   = { diag_log_pass_ext,        (uint16_t)sizeof(vk_cmd_set_pass_ext_t)          },
    [VK_CMD_RT_OP]                          = { diag_log_rt_op,           (uint16_t)sizeof(vk_cmd_rt_op_t)                 },
    [VK_CMD_FX_ENCODE]                      = { diag_log_fx_encode,       (uint16_t)sizeof(vk_cmd_fx_encode_t)             },
    [VK_CMD_DISPATCH_ML]                    = { diag_log_dispatch_ml,     (uint16_t)sizeof(vk_cmd_dispatch_ml_t)           },
    [VK_CMD_TRACE_RAYS]                     = { diag_log_trace_rays,      (uint16_t)sizeof(vk_cmd_trace_rays_t)            },
    [VK_CMD_TRACE_RAYS_INDIRECT]            = { diag_log_trace_rays_ind,  (uint16_t)sizeof(vk_cmd_trace_rays_ind_t)        },
    [VK_CMD_SET_RASTER_STATE]               = { diag_log_raster_state,    (uint16_t)sizeof(vk_cmd_set_raster_state_t)      },
    [VK_CMD_BARRIER]                        = { diag_log_barrier,         (uint16_t)sizeof(vk_cmd_barrier_t)               },
    [VK_CMD_COPY_BUF]                       = { diag_log_copy_buf,        (uint16_t)sizeof(vk_cmd_copy_buf_t)              },
    [VK_CMD_COPY_BUF_TO_IMG]                = { diag_log_copy_buf_to_img, (uint16_t)sizeof(vk_cmd_copy_buf_to_img_t)       },
};

typedef void (*diag_cmd_rec_fn_t)(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h);

static void diag_note_pass_ds(vk_diag_capture_t *dc, uint32_t dsid) {
    if (dsid == 0u || dsid == 0xFFFFFFFFu || dc->probe_pass_ds_cnt >= VK_DIAG_MAX_PROBE_PASS_DS) return;
    for (uint32_t i = 0u; i < dc->probe_pass_ds_cnt; i++) {
        if (dc->probe_pass_ds[i] == dsid) return;
    }
    dc->probe_pass_ds[dc->probe_pass_ds_cnt++] = dsid;
}

static void diag_rec_bind_ds(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)h;
    uint32_t bp = (((uint32_t)dh->flags >> 8u) & 0xFu) == 1u ? 1u : 0u;
    uint32_t sid_tmp = 0u, sc = 0u, dc_cnt = 0u;
    const uint32_t *sids = NULL, *doffs = NULL;
    p_vk_descriptors_unpack_bind_ds(dh, h->size, &sid_tmp, &sids, &sc, &doffs, &dc_cnt);
    for (uint32_t si = 0u; si < sc && si < 8u && sids; si++) {
        uint32_t sidx = (uint32_t)dh->set_idx + si;
        diag_record_ds(dc, sids[si], dh->pl_id, sidx);
        if (bp == 0u && sidx < 8u) {
            dc->probe_cur_ds[sidx] = sids[si];
            diag_note_pass_ds(dc, sids[si]);
        }
    }
}
static void diag_rec_bind_vb(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_bind_vb_t *)h)->slot, VK_DIAG_VBUF_VB);
}
static void diag_rec_bind_ib(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_bind_ib_t *)h)->slot, VK_DIAG_VBUF_IB);
}
static void diag_rec_bind_arg(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    const vk_cmd_bind_arg_t *c = (const vk_cmd_bind_arg_t *)h;
    if (c->arg_kind == BS_CORE_ARG_BUFFER) diag_record_vbuf(dc, c->slot, VK_DIAG_VBUF_SSBO);
}
static void diag_rec_draw_ind(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_draw_indexed_indirect_t *)h)->buf_slot, VK_DIAG_VBUF_IND);
}
static void diag_rec_draw_ind_cnt(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    const vk_cmd_draw_indirect_count_t *c = (const vk_cmd_draw_indirect_count_t *)h;
    diag_record_vbuf(dc, c->buf_slot, VK_DIAG_VBUF_IND);
    diag_record_vbuf(dc, c->cnt_slot, VK_DIAG_VBUF_IND);
}
static void diag_rec_disp_ind(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_dispatch_indirect_t *)h)->buf_slot, VK_DIAG_VBUF_IND);
}
static void diag_rec_copy_buf(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    const vk_cmd_copy_buf_t *c = (const vk_cmd_copy_buf_t *)h;
    diag_record_vbuf(dc, c->src_slot, VK_DIAG_VBUF_XFER);
    diag_record_vbuf(dc, c->dst_slot, VK_DIAG_VBUF_XFER);
}
static void diag_rec_fill_buf(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_fill_buf_t *)h)->dst_slot, VK_DIAG_VBUF_XFER);
}
static void diag_rec_update_buf(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_update_buf_t *)h)->dst_slot, VK_DIAG_VBUF_XFER);
}
static void diag_rec_img_to_buf(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    diag_record_vbuf(dc, ((const vk_cmd_copy_img_to_buf_t *)h)->dst_slot, VK_DIAG_VBUF_XFER);
}
static void diag_rec_trace_rays(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h) {
    (void)h;
    uint32_t vrt = p_vk_rt_pipes_cur_id(dc->rt);
    if (vrt == 0u) return;
    for (uint32_t i = 0u; i < dc->cap_rt_pipe_cnt; i++) {
        if (dc->cap_rt_pipes[i].vrt_id == vrt) { dc->cap_rt_pipes[i].dispatch_count++; return; }
    }
    if (dc->cap_rt_pipe_cnt < 64u) {
        dc->cap_rt_pipes[dc->cap_rt_pipe_cnt++] = (vk_diag_cap_rt_pipe_t){ vrt, 1u };
    }
    vk_rt_pipe_info_t ri;
    if (!p_vk_rt_pipes_get_info(dc->rt, vrt, &ri) || !ri.stage_types || !ri.stage_mod_ids) return;
    for (uint32_t si = 0u; si < ri.stage_count; si++) {
        diag_record_shader(dc, ri.stage_mod_ids[si], ri.stage_types[si], vrt, ri.cpso_slot, ri.pl_id);
    }
}

static const diag_cmd_rec_fn_t kDiagCmdRecHandlers[VK_CMD_MAX] = {
    [VK_CMD_BIND_DS_HOST]                   = diag_rec_bind_ds,
    [VK_CMD_BIND_VB]                        = diag_rec_bind_vb,
    [VK_CMD_BIND_IB]                        = diag_rec_bind_ib,
    [VK_CMD_BIND_ARG]                       = diag_rec_bind_arg,
    [VK_CMD_DRAW_INDIRECT]                  = diag_rec_draw_ind,
    [VK_CMD_DRAW_INDEXED_INDIRECT]          = diag_rec_draw_ind,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT]       = diag_rec_draw_ind,
    [VK_CMD_DRAW_INDIRECT_COUNT]            = diag_rec_draw_ind_cnt,
    [VK_CMD_DRAW_INDEXED_INDIRECT_COUNT]    = diag_rec_draw_ind_cnt,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT] = diag_rec_draw_ind_cnt,
    [VK_CMD_DISPATCH_INDIRECT]              = diag_rec_disp_ind,
    [VK_CMD_COPY_BUF]                       = diag_rec_copy_buf,
    [VK_CMD_FILL_BUF]                       = diag_rec_fill_buf,
    [VK_CMD_UPDATE_BUF]                     = diag_rec_update_buf,
    [VK_CMD_COPY_IMG_TO_BUF]                = diag_rec_img_to_buf,
    [VK_CMD_TRACE_RAYS]                     = diag_rec_trace_rays,
    [VK_CMD_TRACE_RAYS_INDIRECT]            = diag_rec_trace_rays,
};

static void diag_log_cmd_to(const vk_diag_capture_t *dc, bs_os_file_t *f,
                            const vk_cmd_hdr_t *h, const vk_diag_cmd_state_t *st) {
    if (!dc || !f || !h || !st || h->op >= VK_CMD_MAX) return;
    const diag_cmd_log_spec_t *sp = &kDiagCmdLogHandlers[h->op];
    if (!sp->fn || !vk_cmd_stream_validate_payload(h, (uint32_t)sp->min_bytes)) return;
    sp->fn(dc, f, h, st);
}

/* ============================================================================
 * Texture Snapshot, Clean Frame N+1 GPU Profile & Value Inspection Helpers
 * ============================================================================ */

static void diag_end_profile_window(vk_diag_capture_t *dc) {
    if (!dc || !dc->prof.active) return;
    vk_diag_dump_ctx_t dctx = diag_make_dump_ctx(dc);
    p_vk_diag_end_profile_window(&dctx, dc->primary_enc, &dc->prof);
}

/* ============================================================================
 * Metal .gputrace, Frame Capture Lifecycle & Thread-Safe File Helpers
 * ============================================================================ */

static void diag_start_gputrace(vk_diag_capture_t *dc, const char *out_dir, const char *tag) {
    if (!dc || !dc->enable_gputrace || dc->gputrace_active || !out_dir || !out_dir[0] ||
        !dc->disp_svc || !dc->disp_svc->vt->capture_begin) {
        return;
    }
    char gpath[768];
    snprintf(gpath, sizeof(gpath), "%s/frame_%s.gputrace", out_dir, tag);
    if (dc->disp_svc->vt->capture_begin(dc->disp_svc->display, gpath) == BS_CORE_OK) {
        dc->gputrace_active = 1u;
    }
}

static void diag_stop_gputrace(vk_diag_capture_t *dc) {
    if (!dc || !dc->gputrace_active) return;
    dc->gputrace_active = 0u;
    if (dc->disp_svc && dc->disp_svc->vt->capture_end) {
        (void)dc->disp_svc->vt->capture_end(dc->disp_svc->display);
    }
}

static int diag_is_atlas_pass(const vk_diag_capture_t *dc, const vk_diag_pass_info_t *info) {
    if (info->pass_color_fmt == VK_DIAG_FMT_R8_UNORM || info->pass_color_fmt == VK_DIAG_FMT_R16_FLOAT) {
        return 1;
    }
    if (dc->atlas_min_w > 0u || dc->atlas_min_h > 0u) {
        return (info->vw >= dc->atlas_min_w && info->vh >= dc->atlas_min_h) ? 1 : 0;
    }
    return (info->vw == VK_DIAG_DEFAULT_ATLAS_DIM && info->vh == VK_DIAG_DEFAULT_ATLAS_DIM) ? 1 : 0;
}

static void diag_atlas_begin_pass(vk_diag_capture_t *dc, const vk_diag_pass_info_t *info) {
    dc->atlas_pass_on = 0u;
    if (!dc->session_logs || dc->cap_dir[0] == '\0' || dc->atlas_lines >= VK_DIAG_MAX_ATLAS_LINES ||
        dc->atlas_passes >= dc->atlas_max_passes || !diag_is_atlas_pass(dc, info)) {
        return;
    }
    if (!dc->atlas_fp) {
        char apath[640];
        snprintf(apath, sizeof(apath), "%s/atlas_passes.txt", dc->cap_dir);
        dc->atlas_fp = bs_os_file_open(apath, BS_OS_FILE_WRITE_TRUNC);
    }
    if (!dc->atlas_fp) return;
    const vk_cmd_begin_pass_t *c  = info->raw;
    const bs_core_pass_desc_t *bp = info->bp;
    dc->atlas_pass_on = 1u;
    dc->atlas_passes++;
    dc->atlas_lines++;
    uint32_t crx = info->post_clr_att ? (uint32_t)info->post_clr_att->rect_x : 0u;
    uint32_t cry = info->post_clr_att ? (uint32_t)info->post_clr_att->rect_y : 0u;
    uint32_t crw = info->post_clr_att ? info->post_clr_att->rect_w : 0u;
    uint32_t crh = info->post_clr_att ? info->post_clr_att->rect_h : 0u;
    bs_os_file_printf(dc->atlas_fp,
            "=== flip=%u BEGIN_PASS op=%u c0=%u(phys=%u fmt=%u) d=%u(phys=%u) %ux%u "
            "raw(cl=%u dl=%u sp=0x%x) final(cl=%u cs=%u dl=0x%x ds=0x%x) "
            "rgba=(%.3f,%.3f,%.3f,%.3f) dclr=%.3f post_clr=0x%x rect=(%u,%u %ux%u) post_sc=%d(%u,%u %ux%u) nobar=%u ===\n",
            info->flip_seq, info->op, c->color_slot, bp->color_tex_slot, info->pass_color_fmt,
            c->depth_slot, bp->depth_tex_slot, info->vw, info->vh,
            c->color_load, c->depth_load, c->stencil_pack,
            bp->load_action & 3u, bp->store_action & 3u, bp->depth_load_action, bp->depth_store_action,
            bp->clear_rgba[0], bp->clear_rgba[1], bp->clear_rgba[2], bp->clear_rgba[3], bp->clear_depth,
            info->post_clr_mask, crx, cry, crw, crh,
            info->post_scissor, info->post_sc_x, info->post_sc_y, info->post_sc_w, info->post_sc_h,
            (bp->load_action & BS_CORE_LOAD_NO_AUTO_BARRIER) ? 1u : 0u);
}

typedef struct diag_arm_spec {
    diag_cap_mode_t mode;
    const char     *tag;
    const char     *label;
    uint32_t        hdr_flip;
    uint32_t        end_flip;
    uint32_t        prev_draws;
    uint32_t        width;
    uint32_t        height;
} diag_arm_spec_t;

static bs_os_file_t *diag_open_frame_log(const vk_diag_capture_t *dc, const char *out_dir,
                                         const diag_arm_spec_t *sp) {
    if (!sp->label || !out_dir || !out_dir[0]) return NULL;
    bs_anvil_stats_t rgst;
    dc->frame->get_stats(dc->rg, &rgst);
    char fpath[768];
    snprintf(fpath, sizeof(fpath), "%s/frame_%s.txt", out_dir, sp->tag);
    bs_os_file_t *fp = bs_os_file_open(fpath, BS_OS_FILE_WRITE_TRUNC);
    if (!fp) return NULL;
    bs_os_file_printf(fp, "=== BLACKSMITH VK %s FRAME CAPTURE flip=%u frame_seq=%u prev_draws=%u swap=%ux%u ===\n",
            sp->label, sp->hdr_flip, rgst.frame_seq, sp->prev_draws, sp->width, sp->height);
    return fp;
}

static void diag_arm_capture(vk_diag_capture_t *dc, const diag_arm_spec_t *sp) {
    char out_dir[544];
    if (sp->mode == DIAG_CAP_LIVE) dc->live_seq = p_vk_diag_alloc_live_stage(dc->cap_dir, dc->live_seq, out_dir);
    else { snprintf(out_dir, sizeof(out_dir), "%s", dc->cap_dir); (void)bs_os_mkdir_p(out_dir); }

    bs_os_file_t *fp = diag_open_frame_log(dc, out_dir, sp);
    int log_required = (sp->mode == DIAG_CAP_SCHEDULED || sp->mode == DIAG_CAP_3D);
    if (log_required && !fp) return;

    char mpath[768];
    snprintf(mpath, sizeof(mpath), "%s/shaders_%s/manifest.txt", out_dir, sp->tag);
    (void)bs_os_unlink(mpath);

    bs_os_file_t *old_fp = NULL, *old_pfp = NULL;
    bs_lock_lock(&dc->cap_mtx);
    old_fp                  = dc->cap_fp;
    old_pfp                 = dc->pass_probe_fp;
    dc->cap_fp              = fp;
    dc->pass_probe_fp       = NULL;
    dc->cap_mode            = sp->mode;
    dc->cap_end_flip        = sp->end_flip;
    dc->cap_shader_cnt      = 0u;
    dc->cap_shaders_dropped = 0u;
    dc->cap_ds_cnt          = 0u;
    dc->cap_target_cnt      = 0u;
    dc->cap_vbuf_cnt        = 0u;
    dc->cap_rt_pipe_cnt     = 0u;
    dc->pass_cap_count      = 0u;
    dc->cap_pass_seq        = 0u;
    dc->occ_depth_vtex      = 0u;
    dc->occ_depth_pass_idx  = 0u;
    dc->occ_depth_snaps     = 0u;
    snprintf(dc->cap_tag, sizeof(dc->cap_tag), "%s", sp->tag);
    snprintf(dc->cap_out_dir, sizeof(dc->cap_out_dir), "%s", out_dir);
    __atomic_store_n(&dc->bundle_cap_active, 1u, __ATOMIC_RELEASE);
    bs_lock_unlock(&dc->cap_mtx);
    if (old_fp)  (void)bs_os_file_close(old_fp);
    if (old_pfp) (void)bs_os_file_close(old_pfp);

    dc->probe_vs_mod = 0u; dc->probe_fs_mod = 0u; dc->probe_pass_ds_cnt = 0u;
    (void)bs_mem_zero(dc->mem, dc->probe_cur_ds, sizeof(dc->probe_cur_ds));
    p_vk_diag_draw_begin_frame(dc->draw_cap);
    if (sp->mode == DIAG_CAP_INSPECT || sp->mode == DIAG_CAP_LIVE) {
        dc->probe_pass_idx = 0u; dc->probe_c_cnt = 0u; dc->probe_has_draw = 0u;
        dc->probe_nan_snaps = 0u; dc->probe_inf_snaps = 0u; dc->probe_zero_snaps = 0u;
        dc->probe_prev_zero_pct = 0.0;
        if (dc->disp_svc && dc->disp_svc->vt->inspect_texture && dc->flush_for_probe) {
            char ppath[768];
            snprintf(ppath, sizeof(ppath), "%s/pass_probe_%s.txt", dc->cap_out_dir, sp->tag);
            dc->pass_probe_fp = bs_os_file_open(ppath, BS_OS_FILE_WRITE_TRUNC);
            if (dc->pass_probe_fp) {
                bs_os_file_printf(dc->pass_probe_fp, "=== BLACKSMITH PER-PASS 4x4 SANITY PROBE tag=%s flip=%u ===\n",
                                  sp->tag, sp->hdr_flip);
            }
        }
        diag_start_gputrace(dc, dc->cap_out_dir, sp->tag);
    }
}

static void diag_drain_probe(const vk_diag_capture_t *dc) {
    if (dc && dc->disp_svc && dc->disp_svc->vt && dc->disp_svc->vt->drain_probe) {
        dc->disp_svc->vt->drain_probe(dc->disp_svc->display);
    }
}

static void diag_finalize_capture(vk_diag_capture_t *dc, uint32_t flip_seq, uint32_t prev_draws,
                                  uint32_t pres_slot, uint32_t pres_gen) {
    diag_cap_mode_t mode = DIAG_CAP_IDLE;
    bs_os_file_t           *fp   = NULL;
    bs_os_file_t           *pfp  = NULL;
    char            tag[32], out_dir[544];
    tag[0] = '\0'; out_dir[0] = '\0';

    bs_lock_lock(&dc->cap_mtx);
    if (dc->cap_mode != DIAG_CAP_IDLE && flip_seq >= dc->cap_end_flip) {
        mode = dc->cap_mode;
        fp   = dc->cap_fp;
        pfp  = dc->pass_probe_fp;
        snprintf(tag, sizeof(tag), "%s", dc->cap_tag);
        snprintf(out_dir, sizeof(out_dir), "%s", dc->cap_out_dir);
        if (mode == DIAG_CAP_3D) dc->cap_3d_done = 1u;
        dc->cap_fp         = NULL;
        dc->pass_probe_fp  = NULL;
        dc->cap_mode       = DIAG_CAP_IDLE;
        dc->cap_tag[0]     = '\0';
        dc->cap_out_dir[0] = '\0';
        dc->cap_end_flip   = 0u;
        __atomic_store_n(&dc->bundle_cap_active, 0u, __ATOMIC_RELEASE);
    }
    bs_lock_unlock(&dc->cap_mtx);

    if (mode == DIAG_CAP_IDLE) return;
    if (pfp) {
        bs_os_file_printf(pfp, "=== PASS_PROBE_END passes=%u nan_snaps=%u inf_snaps=%u zero_snaps=%u ===\n",
                          dc->probe_pass_idx, dc->probe_nan_snaps, dc->probe_inf_snaps, dc->probe_zero_snaps);
        (void)bs_os_file_close(pfp);
    }
    vk_diag_dump_ctx_t dctx = diag_make_dump_ctx(dc);
    if (mode == DIAG_CAP_INSPECT || mode == DIAG_CAP_LIVE) {
        diag_stop_gputrace(dc);
        diag_drain_probe(dc);
        char ipath[768];
        snprintf(ipath, sizeof(ipath), "%s/inspect_%s.txt", out_dir, tag);
        p_vk_diag_dump_inspect(&dctx, ipath, pres_slot, pres_gen);
        p_vk_diag_dump_targets(&dctx, out_dir, tag, dc->cap_targets, dc->cap_target_cnt,
                               dc->tex_max_mb, dc->explicit_texs);
        p_vk_diag_dump_buffers(&dctx, out_dir, tag, dc->cap_vbufs, dc->cap_vbuf_cnt,
                               dc->buf_max_mb, dc->explicit_vbufs);
        p_vk_diag_draw_dump(dc->draw_cap, &dctx, out_dir, tag);
    }
    p_vk_diag_dump_screenshot(&dctx, out_dir, tag, pres_slot, pres_gen);
    if (fp) {
        bs_os_file_printf(fp, "=== PRESENT flip=%u draws=%u ===\n", flip_seq, prev_draws);
        (void)bs_os_file_close(fp);
        char tpath[768];
        snprintf(tpath, sizeof(tpath), "%s/textures_%s.txt", out_dir, tag);
        p_vk_diag_dump_textures(&dctx, tpath);
    }
    p_vk_diag_dump_descriptors(&dctx, out_dir, tag, dc->cap_ds, dc->cap_ds_cnt);
    p_vk_diag_dump_samplers(&dctx, out_dir, tag, dc->cap_ds, dc->cap_ds_cnt);
    p_vk_diag_dump_bindless(&dctx, out_dir, tag);
    p_vk_diag_dump_rt_pipes(&dctx, out_dir, tag, dc->cap_rt_pipes, dc->cap_rt_pipe_cnt);
    diag_dump_shaders_dir(dc, out_dir, tag);
    dc->cap_ds_cnt      = 0u;
    dc->cap_target_cnt  = 0u;
    dc->cap_vbuf_cnt    = 0u;
    dc->cap_rt_pipe_cnt = 0u;
    diag_drain_probe(dc);
    p_vk_diag_pack_and_arm_profile(&dctx, dc->primary_enc, (mode == DIAG_CAP_LIVE) ? 1 : 0,
                                   (mode == DIAG_CAP_INSPECT || mode == DIAG_CAP_LIVE) ? 1 : 0,
                                   dc->cap_dir, dc->live_seq, flip_seq, out_dir, tag, &dc->prof);
    if (mode == DIAG_CAP_LIVE) {
        bs_nibbler_fault(dc->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "live_capture_done",
                         __func__, dc->live_seq, flip_seq, BS_NIB_FMT_U32, "passes", dc->probe_pass_idx);
    }
}

static int diag_hash_dedup_insert(uint64_t *arr, uint32_t *cnt, uint32_t cap, uint64_t h) {
    for (uint32_t i = 0u; i < *cnt; i++) {
        if (arr[i] == h) return 0;
    }
    if (*cnt >= cap) return 0;
    arr[(*cnt)++] = h;
    return 1;
}

static int diag_bundle_claim_slot(vk_diag_capture_t *dc, const vk_diag_shader_bundle_t *b,
                                  char out_dir[544], char out_tag[32]) {
    int claimed = 0;
    bs_lock_lock(&dc->cap_mtx);
    if (b->is_reject) {
        claimed = diag_hash_dedup_insert(dc->rej_cap_hashes, &dc->rej_cap_count,
                                         VK_DIAG_MAX_REJ_CAP_HASHES, b->hash_lo);
        if (claimed) snprintf(out_dir, 544u, "%s", dc->cap_dir);
    } else if (__atomic_load_n(&dc->bundle_cap_active, __ATOMIC_RELAXED) && dc->cap_tag[0] != '\0') {
        if (diag_hash_dedup_insert(dc->pass_cap_hashes, &dc->pass_cap_count,
                                   VK_DIAG_MAX_PASS_CAP_HASHES, b->hash_lo)) {
            snprintf(out_tag, 32u, "%s", dc->cap_tag);
            snprintf(out_dir, 544u, "%s", dc->cap_out_dir);
            claimed = 1;
        }
    }
    bs_lock_unlock(&dc->cap_mtx);
    return claimed;
}

static void diag_append_text_file(vk_diag_capture_t *dc, const char *filename,
                                  const char *text, const char *trail) {
    if (!dc || !dc->session_logs || !filename || !text || text[0] == '\0' || dc->cap_dir[0] == '\0') return;
    char path[640];
    snprintf(path, sizeof(path), "%s/%s", dc->cap_dir, filename);
    size_t len = strlen(text);
    bs_lock_lock(&dc->cap_mtx);
    bs_os_file_t *fp = bs_os_file_open(path, BS_OS_FILE_APPEND);
    if (fp) {
        (void)bs_os_file_write(fp, text, len);
        if (trail && trail[0] != '\0' && text[len - 1u] != trail[0]) {
            (void)bs_os_file_puts(fp, trail);
        }
        (void)bs_os_file_close(fp);
    }
    bs_lock_unlock(&dc->cap_mtx);
}

/* ============================================================================
 * Public API
 * ============================================================================ */

static void diag_copy_trimmed(char *dst, size_t cap, const char *src, const char *suffix) {
    if (!dst || cap == 0u || !src) return;
    size_t len = strlen(src);
    while (len > 1u && src[len - 1u] == '/') len--;
    snprintf(dst, cap, "%.*s%s", (int)len, src, suffix ? suffix : "");
}

static int diag_resolve_cap_dir(vk_diag_capture_t *dc, const vk_diag_capture_deps_t *deps) {
    if (deps && deps->cap_dir && deps->cap_dir[0] != '\0') {
        dc->session_logs = 1u;
        diag_copy_trimmed(dc->cap_dir, sizeof(dc->cap_dir), deps->cap_dir, "");
        return 1;
    }
    dc->session_logs = 0u;
    const char *env_cap = bs_forge_env_path("BS_CAPTURE_DIR");
    if (env_cap && env_cap[0] != '\0') {
        diag_copy_trimmed(dc->cap_dir, sizeof(dc->cap_dir), env_cap, "");
        return 1;
    }
    const char *data_dir = (deps && deps->fallback_data_dir && deps->fallback_data_dir[0] != '\0')
                               ? deps->fallback_data_dir
                               : bs_forge_env_path("BLACKSMITH_DATA_DIR");
    if (data_dir && data_dir[0] != '\0') {
        diag_copy_trimmed(dc->cap_dir, sizeof(dc->cap_dir), data_dir, "/Nibbler");
        return 1;
    }
    const char *logs_dir = (deps && deps->fallback_logs_dir && deps->fallback_logs_dir[0] != '\0')
                               ? deps->fallback_logs_dir
                               : bs_forge_env_path("BLACKSMITH_LOGS_DIR");
    if (logs_dir && logs_dir[0] != '\0') {
        diag_copy_trimmed(dc->cap_dir, sizeof(dc->cap_dir), logs_dir, "/Nibbler");
        return 1;
    }
    char cwd[480];
    if (bs_os_getcwd(cwd, sizeof(cwd)) == 0 && cwd[0] != '\0' && bs_os_path_writable(cwd)) {
        diag_copy_trimmed(dc->cap_dir, sizeof(dc->cap_dir), cwd, "/Blacksmith/Nibbler");
        return 1;
    }
    const char *home = bs_forge_env_path("HOME");
    if (home && home[0] != '\0') {
        diag_copy_trimmed(dc->cap_dir, sizeof(dc->cap_dir), home, "/Library/Logs/Blacksmith/Nibbler");
        return 1;
    }
    return 0;
}

static void diag_free_arrays(vk_diag_capture_t *dc) {
    bs_mem_t *mem = dc->mem;
    bs_mem_host_free(mem, dc->cap_vbufs);
    bs_mem_host_free(mem, dc->cap_targets);
    bs_mem_host_free(mem, dc->cap_ds);
    bs_mem_host_free(mem, dc->pass_cap_hashes);
    bs_mem_host_free(mem, dc->cap_shaders);
}

vk_diag_capture_t *vk_diag_capture_create(const vk_diag_capture_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = NULL;
    vk_diag_capture_t *dc = (vk_diag_capture_t *)bs_mem_host_calloc(mem, 1u, sizeof(*dc));
    if (!dc) return NULL;
    dc->mem = mem;
    if (!diag_resolve_cap_dir(dc, deps)) {
        bs_mem_host_free(mem, dc);
        return NULL;
    }
    dc->cap_shaders     = (vk_diag_cap_shader_t *)bs_mem_host_calloc(mem, VK_DIAG_MAX_CAP_SHADERS, sizeof(*dc->cap_shaders));
    dc->pass_cap_hashes = (uint64_t *)bs_mem_host_calloc(mem, VK_DIAG_MAX_PASS_CAP_HASHES, sizeof(*dc->pass_cap_hashes));
    dc->cap_ds          = (vk_diag_cap_ds_t *)bs_mem_host_calloc(mem, VK_DIAG_MAX_CAP_DS, sizeof(*dc->cap_ds));
    dc->cap_targets     = (vk_diag_cap_target_t *)bs_mem_host_calloc(mem, VK_DIAG_MAX_CAP_TARGETS, sizeof(*dc->cap_targets));
    dc->cap_vbufs       = (vk_diag_cap_vbuf_t *)bs_mem_host_calloc(mem, VK_DIAG_MAX_CAP_VBUFS, sizeof(*dc->cap_vbufs));
    dc->draw_cap        = p_vk_diag_draw_create(mem);
    if (!dc->cap_shaders || !dc->pass_cap_hashes || !dc->cap_ds || !dc->cap_targets || !dc->cap_vbufs || !dc->draw_cap) {
        p_vk_diag_draw_destroy(dc->draw_cap);
        diag_free_arrays(dc);
        bs_mem_host_free(mem, dc);
        return NULL;
    }
    dc->cap_mtx          = (bs_lock_t)BS_LOCK_INIT;
    dc->frame            = deps->frame;
    dc->core_cmd         = deps->core_cmd;
    dc->primary_enc      = deps->primary_enc;
    dc->disp_svc         = deps->disp_svc;
    dc->mm               = deps->mm;
    dc->nibbler          = deps->nibbler;
    dc->rg               = deps->rg;
    dc->tex              = deps->tex;
    dc->desc             = deps->desc;
    dc->comp             = deps->comp;
    dc->rt               = deps->rt;
    dc->target_flip      = deps->target_flip;
    dc->inspect_flip     = deps->inspect_flip;
    dc->enable_gputrace  = deps->enable_gputrace ? 1 : 0;
    dc->atlas_min_w      = deps->atlas_min_w;
    dc->atlas_min_h      = deps->atlas_min_h;
    dc->atlas_max_passes = deps->atlas_max_passes ? deps->atlas_max_passes : VK_DIAG_MAX_ATLAS_LINES;
    dc->flush_for_probe  = deps->flush_for_probe;
    dc->flush_ctx        = deps->flush_ctx;
    dc->tex_max_mb       = bs_forge_env_u32("BS_CAPTURE_TEX_MAX_MB", VK_DIAG_DEFAULT_TEX_MAX_MB);
    dc->buf_max_mb       = bs_forge_env_u32("BS_CAPTURE_BUF_MAX_MB", VK_DIAG_DEFAULT_BUF_MAX_MB);
    const char *evb      = bs_forge_env_path("BS_CAPTURE_VBUFS");
    if (evb && evb[0] != '\0') snprintf(dc->explicit_vbufs, sizeof(dc->explicit_vbufs), "%s", evb);
    const char *etx      = bs_forge_env_path("BS_CAPTURE_TEXS");
    if (etx && etx[0] != '\0') snprintf(dc->explicit_texs, sizeof(dc->explicit_texs), "%s", etx);
    const char *trig = (deps->live_trigger_path && deps->live_trigger_path[0] != '\0')
                           ? deps->live_trigger_path
                           : VK_DIAG_DEFAULT_LIVE_TRIGGER;
    snprintf(dc->live_trigger_path, sizeof(dc->live_trigger_path), "%s", trig);
    if (dc->session_logs) {
        (void)bs_os_mkdir_p(dc->cap_dir);
        static const char *const kSessionAppendLogs[3] = {
            "vk_obs_stats.txt", "pipelines.txt", "dsl_bindless.txt"
        };
        for (uint32_t i = 0u; i < 3u; i++) {
            char lpath[640];
            snprintf(lpath, sizeof(lpath), "%s/%s", dc->cap_dir, kSessionAppendLogs[i]);
            (void)bs_os_unlink(lpath);
        }
        if (dc->inspect_flip == 1u) {
            const diag_arm_spec_t sp = { DIAG_CAP_INSPECT, "1", NULL, 1u, 1u, 0u, 0u, 0u };
            diag_arm_capture(dc, &sp);
        }
    }
    return dc;
}

void vk_diag_capture_destroy(vk_diag_capture_t *dc) {
    if (!dc) return;
    diag_end_profile_window(dc);
    diag_stop_gputrace(dc);
    diag_drain_probe(dc);
    bs_lock_lock(&dc->cap_mtx);
    diag_cap_mode_t abort_mode = dc->cap_mode;
    char abort_dir[544];
    snprintf(abort_dir, sizeof(abort_dir), "%s", dc->cap_out_dir);
    __atomic_store_n(&dc->bundle_cap_active, 0u, __ATOMIC_RELEASE);
    dc->cap_mode = DIAG_CAP_IDLE;
    if (dc->cap_fp)        { (void)bs_os_file_close(dc->cap_fp);        dc->cap_fp        = NULL; }
    if (dc->pass_probe_fp) { (void)bs_os_file_close(dc->pass_probe_fp); dc->pass_probe_fp = NULL; }
    if (dc->atlas_fp)      { (void)bs_os_file_close(dc->atlas_fp);      dc->atlas_fp      = NULL; }
    if (dc->mbfp)          { (void)bs_os_file_close(dc->mbfp);          dc->mbfp          = NULL; }
    bs_lock_unlock(&dc->cap_mtx);
    if (abort_mode == DIAG_CAP_LIVE && abort_dir[0] != '\0') (void)bs_os_remove_tree(abort_dir);
    bs_mem_t *mem = dc->mem;
    p_vk_diag_draw_destroy(dc->draw_cap);
    diag_free_arrays(dc);
    bs_mem_host_free(mem, dc);
}

void vk_diag_capture_on_bind_buf(vk_diag_capture_t *dc, uint32_t vbuf_id, uint32_t mem_id,
                                 uint64_t mem_offset, const vk_mem_vbuf_info_t *vinfo) {
    if (!dc || !dc->session_logs || !vinfo || !dc->cap_dir[0]) return;
    if (!dc->mbfp && dc->mblines == 0u) {
        char mpath[640];
        snprintf(mpath, sizeof(mpath), "%s/mem_binds.txt", dc->cap_dir);
        dc->mbfp = bs_os_file_open(mpath, BS_OS_FILE_WRITE_TRUNC);
    }
    if (dc->mbfp && dc->mblines < VK_DIAG_MAX_MEM_BIND_LINES) {
        vk_mem_slab_info_t sinfo;
        (void)bs_mem_zero(dc->mem, &sinfo, sizeof(sinfo));
        if (dc->mm) p_vk_kit_buffer_slab_get_info(dc->mm, mem_id, &sinfo);
        dc->mblines++;
        bs_os_file_printf(dc->mbfp, "BIND_BUF vbuf=%u sz=%u mem=%u mem_sz=%llu off=%llu shared=%u cslot=%u cgen=%u\n",
                vbuf_id, vinfo->byte_size, mem_id, (unsigned long long)sinfo.byte_size,
                (unsigned long long)mem_offset, sinfo.is_shared,
                (uint32_t)(vinfo->buf_id.raw & 0xFFFFFFFFull), (uint32_t)(vinfo->buf_id.raw >> 32));
        if ((dc->mblines & 63u) == 0u) bs_os_file_flush(dc->mbfp);
    }
}

static void diag_probe_maybe_snap(vk_diag_capture_t *dc, const char *kind, uint32_t mod_id,
                                  uint32_t vtex_id, bs_tex_id tid, const bs_core_tex_stats_t *st,
                                  double zero_pct, int is_2d) {
    if (!dc || !st || !st->format_known || st->is_bc_raw) return;
    int is_int = vk_mtl_fmt_is_integer(st->pixel_format);
    if (is_int) return;
    int is_depth = (st->pixel_format == 250u || st->pixel_format == 252u || st->pixel_format == 260u);
    const char *reason = NULL;
    if (st->nan_texels > 0u) {
        bs_nibbler_fault(dc->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "pass_probe_nan",
                         __func__, mod_id, vtex_id, BS_NIB_FMT_U32, "nan_px", st->nan_texels);
        if (is_2d && dc->probe_nan_snaps < VK_DIAG_PROBE_MAX_NAN_SNAPS) { dc->probe_nan_snaps++; reason = "nan"; }
    } else if (st->inf_texels > 0u) {
        bs_nibbler_fault(dc->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "pass_probe_inf",
                         __func__, mod_id, vtex_id, BS_NIB_FMT_U32, "inf_px", st->inf_texels);
        if (is_2d && dc->probe_inf_snaps < VK_DIAG_PROBE_MAX_INF_SNAPS) { dc->probe_inf_snaps++; reason = "inf"; }
    } else if (is_2d && !is_depth && st->width >= 480u && st->height >= 270u && zero_pct >= 20.0 &&
               dc->probe_zero_snaps < VK_DIAG_PROBE_MAX_ZERO_SNAPS &&
               (dc->probe_zero_snaps == 0u || zero_pct >= dc->probe_prev_zero_pct + 15.0)) {
        dc->probe_zero_snaps++;
        dc->probe_prev_zero_pct = zero_pct;
        reason = "zero_spike";
    }
    if (st->nan_texels > 0u || st->inf_texels > 0u) {
        vk_diag_dump_ctx_t dctx = diag_make_dump_ctx(dc);
        p_vk_diag_collect_pass_sampled_texs(&dctx, dc->probe_pass_ds, dc->probe_pass_ds_cnt,
                                            dc->cap_targets, &dc->cap_target_cnt,
                                            VK_DIAG_MAX_CAP_TARGETS, VK_DIAG_MAX_NAN_SAMPLED_TEXS);
    }
    if (reason && dc->disp_svc && dc->disp_svc->vt->snapshot_texture && dc->cap_out_dir[0] != '\0') {
        char spath[768];
        snprintf(spath, sizeof(spath), "%s/pass_%03u_%s%u_v%u_%s.png",
                 dc->cap_out_dir, dc->probe_pass_idx, kind, mod_id, vtex_id, reason);
        if (dc->disp_svc->vt->snapshot_texture(dc->disp_svc->display, tid, 0u, spath) == BS_CORE_OK &&
            dc->pass_probe_fp) {
            bs_os_file_printf(dc->pass_probe_fp, "  -> SNAPSHOT pass_%03u_%s%u_v%u_%s.png (reason=%s)\n",
                              dc->probe_pass_idx, kind, mod_id, vtex_id, reason, reason);
        }
    }
}

static int diag_probe_tex_eligible(const p_vk_images_t *tex, uint32_t vtex_id, vk_tex_info_t *out_ti) {
    if (!tex || !out_ti || vtex_id == 0u || !p_vk_images_get_info(tex, vtex_id, out_ti)) return 0;
    if (out_ti->is_bufview) return 0;
    if (out_ti->is_view && out_ti->parent_vtex > 0u && out_ti->width == 0u) {
        (void)p_vk_images_get_info(tex, out_ti->parent_vtex, out_ti);
    }
    return (!out_ti->is_memoryless && !out_ti->is_bufview && out_ti->sample_count <= 1u &&
            out_ti->width >= VK_DIAG_PROBE_MIN_W && out_ti->height >= VK_DIAG_PROBE_MIN_H) ? 1 : 0;
}

static void diag_probe_inspect_tex(vk_diag_capture_t *dc, const char *kind, uint32_t mod_id,
                                   uint32_t aux_mod, uint32_t att_idx, uint32_t vtex_id) {
    if (!dc || !dc->pass_probe_fp || !dc->disp_svc || !dc->disp_svc->vt->inspect_texture || vtex_id == 0u) return;
    vk_tex_info_t ti;
    if (!diag_probe_tex_eligible(dc->tex, vtex_id, &ti)) return;
    uint32_t pslot = 0u, pgen = 0u;
    if (!p_vk_images_peek_phys_rg_atomic(dc->tex, dc->rg, vtex_id, &pslot, &pgen) || pslot == 0u) return;
    bs_tex_id tid = p_vk_images_resolve_id(dc->tex, pslot, pgen);
    if (!BS_TEX_ID_IS_VALID(tid)) return;
    bs_core_tex_stats_t st;
    (void)bs_mem_zero(dc->mem, &st, sizeof(st));
    uint32_t sl = ti.is_3d ? ((ti.depth > 1u) ? (ti.depth / 2u) : 0u) : 0u;
    if (dc->disp_svc->vt->inspect_texture(dc->disp_svc->display, tid, 0u, 0u, sl, &st) != BS_CORE_OK) return;
    if (!st.format_known) return;
    double zero_pct = st.sampled_texels ? (100.0 * (double)st.zero_texels / (double)st.sampled_texels) : 0.0;
    bs_os_file_printf(dc->pass_probe_fp,
            "PASS #%u op=%s mod=%u aux=%u att=%u vtex=%u(p%u:%u fmt=%u %ux%u) reg=%u/%u zero=%.1f%% "
            "nan=%u inf=%u neg=%u min=(%.3g,%.3g,%.3g) max=(%.3g,%.3g,%.3g)\n",
            dc->probe_pass_idx, kind, mod_id, aux_mod, att_idx, vtex_id, pslot, pgen, st.pixel_format,
            st.width, st.height, st.regions_nonzero, st.regions_sampled, zero_pct,
            st.nan_texels, st.inf_texels, st.neg_texels,
            st.min_rgba[0], st.min_rgba[1], st.min_rgba[2],
            st.max_rgba[0], st.max_rgba[1], st.max_rgba[2]);
    diag_probe_maybe_snap(dc, kind, mod_id, vtex_id, tid, &st, zero_pct, (!ti.is_3d && !ti.is_cube) ? 1 : 0);
}

typedef struct diag_uav_collect {
    const p_vk_images_t *tex;
    uint32_t             vtex[4];
    uint32_t             cnt;
} diag_uav_collect_t;

static int diag_collect_uav_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    diag_uav_collect_t *uc = (diag_uav_collect_t *)user_ctx;
    if (!b || !uc || uc->cnt >= 4u || b->desc_type != VK_DT_STORAGE_IMAGE || b->slot == 0u) return 0;
    for (uint32_t i = 0u; i < uc->cnt; i++) {
        if (uc->vtex[i] == b->slot) return 0;
    }
    vk_tex_info_t ti;
    if (!diag_probe_tex_eligible(uc->tex, b->slot, &ti)) return 0;
    uc->vtex[uc->cnt++] = b->slot;
    return (uc->cnt >= 4u) ? 1 : 0;
}

int vk_diag_capture_is_pass_probing(const vk_diag_capture_t *dc) {
    return (dc && dc->pass_probe_fp != NULL && !dc->in_pass_probe &&
            dc->probe_pass_idx < VK_DIAG_MAX_PASS_PROBES) ? 1 : 0;
}

void vk_diag_capture_on_copy_img(vk_diag_capture_t *dc, uint32_t src_vid, uint32_t dst_vid,
                                 uint32_t ss, uint32_t ds, int swapped, int used_later) {
    if (!dc || !dc->cap_fp) return;
    bs_os_file_printf(dc->cap_fp, "  COPY_IMG_RESULT mode=%s src=%u->p%u dst=%u->p%u used_later=%d\n",
                      swapped ? "P3B_SWAP" : "GPU_BLIT", src_vid, ss, dst_vid, ds, used_later);
}

void vk_diag_capture_on_dispatch_done(vk_diag_capture_t *dc, uint32_t cs_mod_id,
                                      const uint32_t bound_comp_ds[8]) {
    if (!vk_diag_capture_is_pass_probing(dc) || !bound_comp_ds || !dc->flush_for_probe) return;
    diag_uav_collect_t uc = { dc->tex, { 0u, 0u, 0u, 0u }, 0u };
    for (uint32_t si = 0u; si < 8u && uc.cnt < 4u; si++) {
        if (bound_comp_ds[si] != 0u && p_vk_descriptors_ds_is_valid(dc->desc, bound_comp_ds[si])) {
            (void)p_vk_descriptors_ds_for_each_binding(dc->desc, bound_comp_ds[si], diag_collect_uav_cb, &uc);
        }
    }
    if (uc.cnt == 0u) return;
    dc->probe_pass_ds_cnt = 0u;
    for (uint32_t si = 0u; si < 8u; si++) diag_note_pass_ds(dc, bound_comp_ds[si]);
    dc->in_pass_probe = 1u;
    dc->flush_for_probe(dc->flush_ctx);
    dc->probe_pass_idx++;
    for (uint32_t i = 0u; i < uc.cnt; i++) {
        diag_probe_inspect_tex(dc, "CS", cs_mod_id, 0u, i, uc.vtex[i]);
    }
    bs_os_file_flush(dc->pass_probe_fp);
    dc->in_pass_probe = 0u;
}

int vk_diag_capture_is_active(const vk_diag_capture_t *dc) {
    return (dc && (dc->cap_mode != DIAG_CAP_IDLE || dc->atlas_pass_on != 0u || dc->session_logs != 0u)) ? 1 : 0;
}

void vk_diag_capture_on_barrier_result(vk_diag_capture_t *dc, uint64_t act_pack) {
    if (!dc || dc->cap_mode == DIAG_CAP_IDLE || !dc->cap_fp) return;
    uint32_t act  = (uint32_t)(act_pack & 0xFFFFull);
    uint32_t msrc = (uint32_t)((act_pack >> 16) & 0xFFFFFFull);
    uint32_t mdst = (uint32_t)((act_pack >> 40) & 0xFFFFFFull);
    bs_os_file_printf(dc->cap_fp,
            "    BARRIER_ACT act=0x%x(comp=%u hz_fl=%u hz_g=%u hz_img=%u split=%u intra=%u "
            "mrt_q=%u mrt_d=%u brk_def=%u emit=%u elide_c=%u elide_a=%u) mtl=0x%x->0x%x\n",
            act,
            (act & VK_BAR_ACT_COMP_SYNC)   ? 1u : 0u,
            (act & VK_BAR_ACT_HZ_FLUSH)    ? 1u : 0u,
            (act & VK_BAR_ACT_HZ_GLOBAL)   ? 1u : 0u,
            (act & VK_BAR_ACT_HZ_IMG_ONLY) ? 1u : 0u,
            (act & VK_BAR_ACT_SPLIT_PASS)  ? 1u : 0u,
            (act & VK_BAR_ACT_INTRAPASS)   ? 1u : 0u,
            (act & VK_BAR_ACT_MRT_QUIESCE) ? 1u : 0u,
            (act & VK_BAR_ACT_MRT_DEFER)   ? 1u : 0u,
            (act & VK_BAR_ACT_BREAK_DEF)   ? 1u : 0u,
            (act & VK_BAR_ACT_EMIT_STAGE)  ? 1u : 0u,
            (act & VK_BAR_ACT_ELIDE_COMP)  ? 1u : 0u,
            (act & VK_BAR_ACT_ELIDE_ATT)   ? 1u : 0u,
            msrc, mdst);
}

void vk_diag_capture_on_cmd(vk_diag_capture_t *dc, const vk_cmd_hdr_t *h,
                            const vk_diag_cmd_state_t *st) {
    if (!dc || !h || !st) return;
    if (h->op == VK_CMD_BIND_DS_HOST && vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_bind_ds_host_t))) {
        const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)h;
        uint32_t bp = (((uint32_t)dh->flags >> 8u) & 0xFu) == 1u ? 1u : 0u;
        if (dh->pl_id != 0u) {
            dc->cur_pl_id[bp] = dh->pl_id;
            if (bp == 0u && dc->cap_mode != DIAG_CAP_IDLE && dc->cap_shaders) {
                for (uint32_t i = 0u; i < dc->cap_shader_cnt; i++) {
                    if (dc->cap_shaders[i].sample_pl_id == 0u &&
                        (dc->cap_shaders[i].mod_id == dc->probe_vs_mod || dc->cap_shaders[i].mod_id == dc->probe_fs_mod)) {
                        dc->cap_shaders[i].sample_pl_id = dh->pl_id;
                    }
                }
            }
        }
    }
    if (dc->pass_probe_fp &&
        (h->op == VK_CMD_DRAW || h->op == VK_CMD_DRAW_INDEXED || h->op == VK_CMD_DRAW_INDIRECT ||
         h->op == VK_CMD_DRAW_INDEXED_INDIRECT || h->op == VK_CMD_DRAW_INDIRECT_COUNT ||
         h->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT || h->op == VK_CMD_DRAW_MESH_TASKS ||
         h->op == VK_CMD_DRAW_MESH_TASKS_INDIRECT || h->op == VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT)) {
        dc->probe_has_draw = 1u;
    }
    if (dc->cap_mode != DIAG_CAP_IDLE) {
        if (h->op == VK_CMD_DISPATCH || h->op == VK_CMD_DISPATCH_INDIRECT) {
            diag_record_shader(dc, st->cur_comp_mod_id, BS_SMELTER_STAGE_CS,
                               st->cur_comp_vid, st->cur_comp_slot, dc->cur_pl_id[1]);
        }
        if (h->op < VK_CMD_MAX && kDiagCmdRecHandlers[h->op] &&
            vk_cmd_stream_validate_payload(h, (uint32_t)kDiagCmdLogHandlers[h->op].min_bytes)) {
            kDiagCmdRecHandlers[h->op](dc, h);
        }
        p_vk_diag_draw_on_cmd(dc->draw_cap, dc->desc, h);
    }
    if (dc->cap_mode != DIAG_CAP_IDLE && dc->cap_fp != NULL) {
        diag_log_cmd_to(dc, dc->cap_fp, h, st);
    }
    if (dc->atlas_pass_on && dc->atlas_fp != NULL && dc->atlas_lines < VK_DIAG_MAX_ATLAS_LINES) {
        diag_log_cmd_to(dc, dc->atlas_fp, h, st);
        dc->atlas_lines++;
    }
}

void vk_diag_capture_on_begin_pass(vk_diag_capture_t *dc, const vk_diag_pass_info_t *info) {
    if (!dc || !info || !info->raw || !info->bp) return;
    const vk_cmd_begin_pass_t *c  = info->raw;
    const bs_core_pass_desc_t *bp = info->bp;
    if (dc->cap_mode != DIAG_CAP_IDLE) {
        dc->cap_pass_seq++;
        p_vk_diag_draw_on_begin_pass(dc->draw_cap, dc->cap_pass_seq, c->color_slot, c->depth_slot, info->vw, info->vh);
        diag_record_target(dc, c->color_slot, VK_DIAG_TARG_COLOR);
        diag_record_target(dc, c->depth_slot, VK_DIAG_TARG_DEPTH);
        uint32_t rec_ec = (c->extra_color_count < BS_CORE_MAX_COLOR_ATTS - 1u)
                              ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
        for (uint32_t ei = 0u; ei < rec_ec; ei++) {
            diag_record_target(dc, c->extra_colors[ei].tex_slot, VK_DIAG_TARG_COLOR);
        }
        if (!dc->in_pass_probe && (info->want_occ || info->occ_scan) && c->depth_slot != 0u &&
            (bp->depth_load_action & 3u) == BS_CORE_LOAD_LOAD && dc->occ_depth_snaps < 4u) {
            dc->occ_depth_vtex     = c->depth_slot;
            dc->occ_depth_pass_idx = dc->cap_pass_seq;
        }
    }
    if (dc->cap_fp) {
        p_vk_diag_dump_begin_pass(dc->cap_fp, info->op, c, bp, info->vw, info->vh,
                                  info->vis_buf_slot, info->vis_type, info->want_occ, info->occ_scan);
    }
    diag_atlas_begin_pass(dc, info);
    if (dc->pass_probe_fp && !dc->in_pass_probe) {
        dc->probe_c_cnt = 0u; dc->probe_has_draw = 0u; dc->probe_pass_ds_cnt = 0u;
        for (uint32_t si = 0u; si < 8u; si++) diag_note_pass_ds(dc, dc->probe_cur_ds[si]);
        if (c->color_slot != 0u && c->color_slot != BS_CORE_NO_COLOR_SLOT) {
            dc->probe_c_vtex[dc->probe_c_cnt++] = c->color_slot;
        }
        uint32_t ec = (c->extra_color_count < BS_CORE_MAX_COLOR_ATTS - 1u) ? c->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
        for (uint32_t ei = 0u; ei < ec; ei++) {
            uint32_t ev = c->extra_colors[ei].tex_slot;
            if (ev != 0u && ev != BS_CORE_NO_COLOR_SLOT) dc->probe_c_vtex[dc->probe_c_cnt++] = ev;
        }
    }
}

void vk_diag_capture_on_end_pass(vk_diag_capture_t *dc) {
    if (!dc) return;
    if (dc->atlas_pass_on && dc->atlas_fp) bs_os_file_flush(dc->atlas_fp);
    dc->atlas_pass_on = 0u;
    int flushed = 0;
    if (vk_diag_capture_is_pass_probing(dc) && dc->probe_has_draw && dc->probe_c_cnt > 0u && dc->flush_for_probe) {
        uint32_t cnt = dc->probe_c_cnt, fs_m = dc->probe_fs_mod, vs_m = dc->probe_vs_mod;
        uint32_t vtexs[BS_CORE_MAX_COLOR_ATTS];
        bs_mem_copy(dc->mem, vtexs, sizeof(vtexs), dc->probe_c_vtex, (uint64_t)cnt * sizeof(uint32_t));
        dc->probe_c_cnt = 0u; dc->probe_has_draw = 0u;
        dc->in_pass_probe = 1u;
        dc->flush_for_probe(dc->flush_ctx);
        flushed = 1;
        dc->probe_pass_idx++;
        for (uint32_t i = 0u; i < cnt; i++) {
            diag_probe_inspect_tex(dc, "FS", fs_m, vs_m, i, vtexs[i]);
        }
        bs_os_file_flush(dc->pass_probe_fp);
        dc->in_pass_probe = 0u;
    } else {
        dc->probe_c_cnt = 0u; dc->probe_has_draw = 0u;
    }
    if (dc->cap_mode != DIAG_CAP_IDLE && !dc->in_pass_probe && dc->occ_depth_vtex != 0u && dc->flush_for_probe) {
        uint32_t dv = dc->occ_depth_vtex, pidx = dc->occ_depth_pass_idx;
        dc->occ_depth_vtex = 0u; dc->occ_depth_snaps++;
        dc->in_pass_probe = 1u;
        if (!flushed) dc->flush_for_probe(dc->flush_ctx);
        vk_diag_dump_ctx_t dctx = diag_make_dump_ctx(dc);
        p_vk_diag_dump_occ_depth(&dctx, dc->cap_fp, dc->cap_out_dir, dc->cap_tag, pidx, dv);
        dc->in_pass_probe = 0u;
    } else {
        dc->occ_depth_vtex = 0u;
    }
}

void vk_diag_capture_on_query_trace(vk_diag_capture_t *dc, const vk_sync_query_trace_t *tr) {
    if (!dc || !tr || dc->cap_mode == DIAG_CAP_IDLE) return;
    bs_lock_lock(&dc->cap_mtx);
    if (dc->cap_mode != DIAG_CAP_IDLE && dc->cap_fp) p_vk_diag_dump_query_trace(dc->cap_fp, tr);
    bs_lock_unlock(&dc->cap_mtx);
}

void vk_diag_capture_on_bind_pipe(vk_diag_capture_t *dc, const vk_diag_pipe_info_t *info) {
    if (!dc || !info || !info->hg) return;
    const vk_gpso_info_t *hg = info->hg;
    if (dc->cap_mode != DIAG_CAP_IDLE && !dc->in_pass_probe) {
        dc->probe_vs_mod = hg->vs_mod_id;
        dc->probe_fs_mod = hg->fs_mod_id;
    }
    if (dc->cap_mode != DIAG_CAP_IDLE) {
        p_vk_diag_draw_on_bind_pipe(dc->draw_cap, info->pso_slot, hg);
        uint32_t pl = hg->pl_id ? hg->pl_id : dc->cur_pl_id[0];
        diag_record_shader(dc, hg->vs_mod_id,   BS_SMELTER_STAGE_VS,   info->pso_slot, info->phys_pso, pl);
        diag_record_shader(dc, hg->fs_mod_id,   BS_SMELTER_STAGE_FS,   info->pso_slot, info->phys_pso, pl);
        diag_record_shader(dc, hg->tcs_mod_id,  BS_SMELTER_STAGE_TCS,  info->pso_slot, info->phys_pso, pl);
        diag_record_shader(dc, hg->tes_mod_id,  BS_SMELTER_STAGE_TES,  info->pso_slot, info->phys_pso, pl);
        diag_record_shader(dc, hg->task_mod_id, BS_SMELTER_STAGE_TASK, info->pso_slot, info->phys_pso, pl);
        diag_record_shader(dc, hg->mesh_mod_id, BS_SMELTER_STAGE_MESH, info->pso_slot, info->phys_pso, pl);
        diag_record_shader(dc, hg->gs_mod_id,   BS_SMELTER_STAGE_GS,   info->pso_slot, info->phys_pso, pl);
    }
    if (dc->cap_fp) {
        bs_os_file_printf(dc->cap_fp, "    PIPE_STATE vid=%u phys=%u vs=%u fs=%u dtest=%u dwr=%u dop=%u cull=%u ff=%u st=%u ds=%u:%u clip=%u str0=%u attrs=%u fmt=%u ec=%u",
                info->pso_slot, info->phys_pso, hg->vs_mod_id, hg->fs_mod_id,
                info->cur_depth_test, info->cur_depth_write, info->cur_depth_op,
                info->cur_cull_mode, info->cur_front_face,
                info->cur_stencil_en_dyn ? info->cur_stencil_en : hg->has_stencil,
                info->ds_slot, info->ds_gen, hg->depth_clip_clamp,
                hg->vtx_stride0, hg->vtx_attr_count,
                hg->color_format, hg->extra_color_count);
        if (hg->tcs_mod_id || hg->tes_mod_id) {
            bs_os_file_printf(dc->cap_fp, " tcs=%u tes=%u cp=%u",
                    hg->tcs_mod_id, hg->tes_mod_id, (uint32_t)hg->patch_cp);
        }
        if (hg->task_mod_id || hg->mesh_mod_id) {
            bs_os_file_printf(dc->cap_fp, " task=%u mesh=%u", hg->task_mod_id, hg->mesh_mod_id);
        }
        if (hg->gs_mod_id) {
            bs_os_file_printf(dc->cap_fp, " gs=%u", hg->gs_mod_id);
        }
        bs_os_file_printf(dc->cap_fp, "\n");
    }
    if (dc->atlas_pass_on && dc->atlas_fp && dc->atlas_lines < VK_DIAG_MAX_ATLAS_LINES) {
        dc->atlas_lines++;
        bs_os_file_printf(dc->atlas_fp,
                "    PIPE_STATE vid=%u phys=%u vs=%u fs=%u fmt=%u blend=0x%x bf=0x%x wm=0x%x "
                "dtest=%u dwr=%u dop=%u cull=%u ff=%u st=%u ds=%u:%u sref=0x%x "
                "sf=(f=%u df=%u p=%u c=%u rm=0x%x wm=0x%x) sb=(f=%u df=%u p=%u c=%u rm=0x%x wm=0x%x)\n",
                info->pso_slot, info->phys_pso, hg->vs_mod_id, hg->fs_mod_id, hg->color_format,
                hg->blend_enable, hg->blend_factors, hg->color_write_mask,
                hg->depth_test, hg->depth_write, hg->depth_op,
                hg->cull_mode, hg->front_face, hg->has_stencil, info->ds_slot, info->ds_gen, info->cur_stencil_ref,
                hg->stencil_ds_desc.front.fail_op, hg->stencil_ds_desc.front.depth_fail_op,
                hg->stencil_ds_desc.front.pass_op, hg->stencil_ds_desc.front.compare_func,
                hg->stencil_ds_desc.front.read_mask, hg->stencil_ds_desc.front.write_mask,
                hg->stencil_ds_desc.back.fail_op, hg->stencil_ds_desc.back.depth_fail_op,
                hg->stencil_ds_desc.back.pass_op, hg->stencil_ds_desc.back.compare_func,
                hg->stencil_ds_desc.back.read_mask, hg->stencil_ds_desc.back.write_mask);
    }
}

void vk_diag_capture_request_live(vk_diag_capture_t *dc) {
    if (!dc || dc->cap_dir[0] == '\0') return;
    __atomic_store_n(&dc->live_req_pending, 1u, __ATOMIC_RELEASE);
    bs_nibbler_fault(dc->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "live_capture_armed",
                     __func__, dc->live_seq + 1u, 0u, BS_NIB_FMT_U32, "next_seq", dc->live_seq + 1u);
}

void vk_diag_capture_on_present(vk_diag_capture_t *dc, uint32_t flip_seq, uint32_t prev_draws,
                                uint32_t width, uint32_t height,
                                uint32_t pres_slot, uint32_t pres_gen) {
    if (!dc || dc->cap_dir[0] == '\0') return;
    diag_end_profile_window(dc);
    diag_finalize_capture(dc, flip_seq, prev_draws, pres_slot, pres_gen);

    uint32_t next_flip   = flip_seq + 1u;
    uint32_t second_flip = dc->target_flip ? (dc->target_flip + VK_DIAG_SECOND_FLIP_DELTA) : 0u;
    int trig_req  = (__builtin_expect(__atomic_load_n(&dc->live_req_pending, __ATOMIC_ACQUIRE) != 0u, 0) &&
                     __atomic_exchange_n(&dc->live_req_pending, 0u, __ATOMIC_ACQ_REL) != 0u);
    int trig_file = 0;
    if (!trig_req) {
        uint64_t now_ns = bs_os_uptime_ns();
        if (now_ns - dc->last_trig_poll_ns >= 250000000ull) {
            dc->last_trig_poll_ns = now_ns;
            trig_file = bs_os_path_exists(dc->live_trigger_path);
        }
    }
    if (trig_req || trig_file) {
        if (trig_file) (void)bs_os_unlink(dc->live_trigger_path);
        const diag_arm_spec_t sp = { DIAG_CAP_LIVE, "live", "LIVE", next_flip, next_flip, prev_draws, width, height };
        diag_arm_capture(dc, &sp);
        return;
    }
    if (!dc->session_logs) return;
    if (dc->inspect_flip > 0u && next_flip == dc->inspect_flip) {
        char tag[32];
        snprintf(tag, sizeof(tag), "%u", next_flip);
        const diag_arm_spec_t sp = { DIAG_CAP_INSPECT, tag, "INSPECT", next_flip, next_flip, prev_draws, width, height };
        diag_arm_capture(dc, &sp);
        return;
    }
    if (dc->target_flip == 0u || dc->cap_mode != DIAG_CAP_IDLE) return;
    if (!dc->cap_3d_done && prev_draws >= VK_DIAG_3D_DRAW_THRESH) {
        const diag_arm_spec_t sp = { DIAG_CAP_3D, "3d", "3D", flip_seq, next_flip, prev_draws, width, height };
        diag_arm_capture(dc, &sp);
    } else if (flip_seq == dc->target_flip || flip_seq == second_flip) {
        char tag[32];
        snprintf(tag, sizeof(tag), "%u", flip_seq);
        const diag_arm_spec_t sp = { DIAG_CAP_SCHEDULED, tag, "SCHEDULED", flip_seq, next_flip, prev_draws, width, height };
        diag_arm_capture(dc, &sp);
    }
}

int vk_diag_capture_wants_bundles(const vk_diag_capture_t *dc) {
    if (!dc) return 0;
    return __atomic_load_n(&dc->bundle_cap_active, __ATOMIC_ACQUIRE) ? 1 : 0;
}

void vk_diag_capture_on_shader_bundle(vk_diag_capture_t *dc,
                                      const vk_diag_shader_bundle_t *bundle) {
    if (!dc || !bundle || !bundle->bundle_bytes || bundle->bundle_len == 0u || dc->cap_dir[0] == '\0') {
        return;
    }
    if (bundle->is_reject && !dc->session_logs) return;
    if (!bundle->is_reject && !vk_diag_capture_wants_bundles(dc)) return;

    char tag[32], out_dir[544];
    tag[0] = '\0'; out_dir[0] = '\0';
    if (!diag_bundle_claim_slot(dc, bundle, out_dir, tag) || out_dir[0] == '\0') return;

    char rdir[768], fname[96], bpath[896], mpath[896];
    if (bundle->is_reject) snprintf(rdir, sizeof(rdir), "%s/rejected_spv", out_dir);
    else                   snprintf(rdir, sizeof(rdir), "%s/shaders_%s", out_dir, tag);
    (void)bs_os_mkdir_p(rdir);

    snprintf(fname, sizeof(fname), "st%u_%016llx.dairreq",
             bundle->stage, (unsigned long long)bundle->hash_lo);
    snprintf(bpath, sizeof(bpath), "%s/%s", rdir, fname);
    bs_os_file_t *bf = bs_os_file_open(bpath, BS_OS_FILE_WRITE_TRUNC);
    if (bf) {
        (void)bs_os_file_write(bf, bundle->bundle_bytes, bundle->bundle_len);
        (void)bs_os_file_close(bf);
    }

    snprintf(mpath, sizeof(mpath), "%s/manifest.txt", rdir);
    bs_lock_lock(&dc->cap_mtx);
    bs_os_file_t *mf = bs_os_file_open(mpath, BS_OS_FILE_APPEND);
    if (mf) {
        if (bundle->is_reject) {
            const char *rsn = (bundle->reason && bundle->reason[0] != '\0') ? bundle->reason : "unknown";
            bs_os_file_printf(mf, "%s stage=%u bytes=%u hash=0x%016llx%016llx reason=%s\n",
                    fname, bundle->stage, bundle->bundle_len,
                    (unsigned long long)bundle->hash_hi, (unsigned long long)bundle->hash_lo, rsn);
        } else {
            bs_os_file_printf(mf, "%s stage=%u bytes=%u hash=0x%016llx%016llx\n",
                    fname, bundle->stage, bundle->bundle_len,
                    (unsigned long long)bundle->hash_hi, (unsigned long long)bundle->hash_lo);
        }
        (void)bs_os_file_close(mf);
    }
    bs_lock_unlock(&dc->cap_mtx);
}

void vk_diag_capture_on_pipeline_create(vk_diag_capture_t *dc, const char *line) {
    diag_append_text_file(dc, "pipelines.txt", line, "\n");
}

void vk_diag_capture_on_dsl_bindless(vk_diag_capture_t *dc, const char *line) {
    diag_append_text_file(dc, "dsl_bindless.txt", line, "\n");
}

void vk_diag_capture_write_obs_stats(vk_diag_capture_t *dc, const char *text) {
    diag_append_text_file(dc, "vk_obs_stats.txt", text, "");
}

void vk_diag_capture_write_reject_summary(vk_diag_capture_t *dc) {
    if (!dc || !dc->session_logs || !dc->comp || dc->cap_dir[0] == '\0') return;
    char buf[4096], bbuf[256];
    uint32_t n  = p_vk_shader_sched_format_air_stats(dc->comp, buf, (uint32_t)sizeof(buf));
    uint32_t bn = p_vk_shader_sched_format_backend_status(dc->comp, bbuf, (uint32_t)sizeof(bbuf));
    if (n == 0u && bn == 0u) return;
    char path[640];
    snprintf(path, sizeof(path), "%s/air_rejects.txt", dc->cap_dir);
    bs_lock_lock(&dc->cap_mtx);
    bs_os_file_t *fp = bs_os_file_open(path, BS_OS_FILE_WRITE_TRUNC);
    if (fp) {
        if (n > 0u)  (void)bs_os_file_write(fp, buf, n);
        if (bn > 0u) (void)bs_os_file_write(fp, bbuf, bn);
        (void)bs_os_file_close(fp);
    }
    bs_lock_unlock(&dc->cap_mtx);
}

void vk_diag_capture_write_reject_summary_if_any(vk_diag_capture_t *dc) {
    if (!dc || !dc->comp || dc->cap_dir[0] == '\0') return;
    p_vk_shader_sched_stats_t cst;
    p_vk_shader_sched_get_stats(dc->comp, &cst);
    if (cst.smelter_rejected == 0u) return;
    vk_diag_capture_write_reject_summary(dc);
}
