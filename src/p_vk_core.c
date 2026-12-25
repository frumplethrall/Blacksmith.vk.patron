/*
 * Blacksmith/patrons/patron_vk/src/p_vk_core.c
 * Tier-1 Forge Vulkan Front-End Subsystem ("vk.v1").
 * Translates Vulkan commands and SPIR-V shaders through Forge doorways ("forge.*.v1")
 * + per-thread struct bs_core_cmd_enc with ZERO legacy rings and ZERO mutable globals.
 * Strictly exports ONLY p_vk_get_contract_v1().
 */
#include "p_vk_contract.h"
#include "bs_forge_runtime_contract.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_binding_contract.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_pso_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_forge_config_contract.h"
#include "bs_forge_temper_contract.h"
#include "bs_forge_window_contract.h"
#include "bs_smelter.h"
#include "bs_cast_vol.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
_Static_assert(BS_ANVIL_MAX_SLOTS > P_VK_SLOT_TEX_T2_MAX, "anvil must cover Tier-2 Vulkan texture slots");
#include "p_vk_abi_maps.h"
#include "bs_nibbler.h"
#include "p_vk_disk_cache.h"
#include "p_vk_kit_sync.h"
#include "p_vk_images.h"
#include "p_vk_shader_sched.h"
#include "p_vk_renderpass.h"
#include "p_vk_descriptors.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_cmd_liveness.h"
#include "p_vk_pass_sched.h"
#include "p_vk_postfx_takeover.h"
#include "p_vk_diag_capture.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_rt_pipes.h"
#include "p_vk_transfer_exec.h"
#include "p_vk_device_query.h"
#include "p_vk_pass_prescan.h"
#include "p_vk_pass_exec.h"
#include "p_vk_xfb.h"
#include "p_vk_cmd_exec.h"
#include "p_vk_parallel_rec.h"
#include "p_vk_ext_ops.h"
#include "p_vk_rpc.h"
#include "p_vk_khronos.h"
#include "p_vk_selftest.h"
#include "bs_abi_guest_rpc.h"

_Static_assert(VK_WIRE_MAX_COLOR_ATTS == BS_CORE_MAX_COLOR_ATTS, "VK_WIRE_MAX_COLOR_ATTS must match BS_CORE_MAX_COLOR_ATTS");
_Static_assert(VK_WIRE_MAX_SPECS == P_VK_BIND_MAX_SPECS, "VK_WIRE_MAX_SPECS must match P_VK_BIND_MAX_SPECS");
_Static_assert(VK_MAX_PULL_BINDS == P_VK_BIND_MAX_PULL_BINDS, "VK_MAX_PULL_BINDS must match P_VK_BIND_MAX_PULL_BINDS");
_Static_assert(sizeof(vk_wire_spec_const_t) == sizeof(p_vk_kit_spirv_spec_const_t), "vk_wire_spec_const_t must match p_vk_kit_spirv_spec_const_t");
#include "bs_bellows_os.h"
#include <stdio.h>
#include <string.h>

enum vk_async_job_kind {
    VK_JOB_BOOT_SWAPCHAIN      = 1u,
    VK_JOB_COMPILE_PIPE        = 2u,
    VK_JOB_DESTROY_RES         = 3u,
    VK_JOB_COMPILE_COMP_PIPE   = 4u,
    VK_JOB_CREATE_DS_STENCIL   = 5u,
    VK_JOB_COMPILE_BLIT_PSO    = 6u,
    VK_JOB_COMPILE_CLEAR_PSO   = 7u,
    VK_JOB_BOOT_INTERNALS      = 8u,
    VK_JOB_BOOT_IND_CLAMP      = 9u,
    VK_JOB_ACTIVATE_BINDLESS   = 10u,
    VK_JOB_BOOT_BDA            = 11u,
    VK_JOB_BOOT_DESC_HEAP      = 12u,
    VK_JOB_COMPILE_STANDIN_PSO = 13u,
    VK_JOB_BOOT_FILL_BUF       = 14u,
    VK_JOB_BOOT_TESS_IND       = 15u,
    VK_JOB_BOOT_U8_IB          = 16u,
    VK_JOB_BOOT_FAN_IB         = 17u
};

typedef struct vk_subsys_cfg {
    int      ir_cache, spec_ubo, tbdr_opt, strict_sync, strict_mode, standin_pso;
    int      air_stats, air_trace, no_link_opt, rg_stats, compile_timing, auto_pyramid;
    int      shader_log, fake_nv, enable_dlss, no_argbuf, async_submit, config_dump, enable_gputrace, lossy_tex;
    uint32_t cap_target_flip;
    uint32_t inspect_flip;
    uint32_t ir_ring_mb;
    char     cap_dir[512];
    char     ir_cache_path[512];
    char     pfx_cache_path[512];
    char     shared_mem_dir[192];
} vk_subsys_cfg_t;

typedef struct vk_subsys_ctx {
    bs_forge_services_v1_t                svc;
    const bs_forge_sync_service_v1_t     *sync_svc;
    const bs_forge_display_service_v1_t  *disp_svc;
    const bs_forge_polish_service_v1_t   *polish_svc;
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_shader_service_v1_t   *shader_svc;
    const bs_forge_pso_service_v1_t      *pso_svc;
    const bs_forge_frame_service_v1_t    *frame_svc;
    const bs_forge_window_service_v1_t   *win_svc;
    const bs_forge_temper_service_v1_t   *temper_svc;
    const bs_forge_config_service_v1_t   *config_svc;
    bs_display_metrics_t                  live_disp_metrics;
    struct bs_core_cmd                   *core_cmd;
    bs_nibbler_t                         *nibbler;
    uint32_t                              core_caps_flags, core_hw_features, core_max_vis_bytes;
    p_vk_service_v1_t      pub_svc;
    vk_subsys_cfg_t         cfg;

    struct bs_core_cmd_enc *primary_enc;
    struct bs_core_cmd_enc *active_enc;
    int                    enc_begun;

    /* Vulkan Patron Option A Buffer/Slab/VBuf/Ring/UMA & Pipeline Kits + synchronous in-process reply buffer */
    p_vk_kit_buffer_t     *mm;
    p_vk_kit_pipe_t       *pipes;
    const uint8_t         *async_uma_override;
    uint32_t               async_uma_override_off;
    uint32_t               async_uma_override_len;
    void                  *reply_buf;
    uint32_t               reply_cap;
    uint32_t              *reply_out_len;

    bs_lock_t              state_lock;

    uint32_t width;
    uint32_t height;
    uint32_t windowed;
    uint32_t enable_depth;
    uint32_t rt_slot;
    uint32_t rt_gen;
    uint32_t depth_slot;
    uint32_t depth_gen;
    uint32_t swap_gen;
    uint32_t last_pres_slot;
    uint32_t last_pres_gen;
    uint32_t swap_mtl_fmt;
    uint32_t swap_color_space; /* raw VkColorSpaceKHR (0=SRGB, 1000104002=EXT_SRGB_LIN, 1000104008=HDR10_PQ) */

    /* Active command-buffer playback, parallel recording & ext-ctrl engines (Layer-2b/2c) */
    vk_cmd_exec_t         *cmd_exec;
    vk_parallel_rec_t     *par_rec;
    p_vk_ext_ops_t         *ext_ctrl;

    /* Shared Anvil TBDR Render Graph, Per-Stream Handle & Tongs Descriptor Heap (Rev 25 Kinds 8-9) */
    bs_anvil_t                   *rg;
    bs_anvil_stream_t            *anvil_stream;
    bs_tongs_t                   *tongs;
    bs_forge_frame_contract_v1_t          frame;
    const bs_forge_frame_tex_policy_v1_t   *tex_policy;
    const bs_forge_frame_heap_alias_v1_t     *heap_alias;
    const bs_forge_frame_pass_fusion_v1_t    *pass_fusion;
    const bs_forge_frame_stream_stitch_v1_t  *stream_stitch;
    const bs_forge_frame_hsr_deferred_v1_t   *hsr_def;
    const bs_forge_frame_upload_policy_v1_t  *upload_policy;
    bs_forge_binding_contract_v1_t            binding;
    bs_forge_shader_contract_v1_t  shader_vt;

    /* Shared Volumetric Cast plugged onto Anvil (3D/2D BC BLOCK_TEXEL_VIEW_COMPATIBLE shadow volumes) */
    bs_cast_vol_t                  *vol;
    const bs_cast_vol_service_v1_t *vol_vt;

    /* Lazy-boot flags */
    uint32_t internals_booted;
    uint32_t ind_scratch_buf_booted, tess_ind_buf_booted, rt_created_gen, depth_created_gen;
    uint32_t qcopy_cpso_booted, xfb_cpsos_booted;
    /* Layer-1b opaque Descriptor, PipelineLayout, Bindless, ArgBuf Heap, BDA & OVF Manager */
    p_vk_descriptors_t      *desc;
    /* Layer-1a opaque Texture, View, Tier-2 LRU & Virtual Sampler Manager */
    p_vk_images_t       *tex;
    uint64_t            host_frame_n;            /* Forge-owned authoritative monotonic frame/sync sequence */
    uint32_t            host_submits_pending;    /* 1 if GPU work was recorded since last host_frame_n commit */
    uint64_t            present_fn_hist[16];     /* Committed host_frame_n per Swapchain Present (true in_flight pacing) */
    uint64_t            present_count;           /* Monotonic Swapchain Present count */
    /* Layer-1b opaque Graphics/Compute PSO LRU, Spec-UBO, Stand-In/Blit/Clear & MRT Variant Manager */
    p_vk_gfx_pipes_t       *pso;
    /* Native ARM64 Host RenderPass & Framebuffer Engine (Layer-1b opaque module) */
    p_vk_renderpass_t         *rp;
    /* Layer-2a/2b opaque Liveness, DAG Analysis & Post-FX Takeover Engines */
    vk_cmd_liveness_t    *liveness;
    p_vk_pass_sched_t    *analysis;
    vk_postfx_takeover_t *pfx_takeover;
    /* Layer-2a opaque TBDR Render-Pass & Compute hazard tracker (RAW + WAW + WAR) & RT manager */
    vk_pass_hazards_t   *hazards;
    p_vk_rt_pipes_t    *rt_mgr;
    /* Layer-2b opaque Transfer/Copy/Clear/Resolve/Blit, Device Query, Pass Prescan & Pass Exec Engines */
    vk_transfer_exec_t  *transfer;
    vk_device_query_t   *query;
    vk_pass_prescan_t   *prescan;
    vk_pass_exec_t      *pass_exec;
    p_vk_xfb_t          *xfb;
    uint8_t              frame_had_cmdbuf; /* 1 when current frame emitted GPU commands (cmdbuf_open==1) */

    /* Persistent + in-memory SPIR-V -> MSL/AIR pipeline cache (opaque p_vk_disk_cache_t) */
    p_vk_disk_cache_t     *pcache;
    /* Opaque SPIR-V shader store, stage lib cache & multi-tier compile pool (p_vk_shader_sched_t) */
    p_vk_shader_sched_t       *comp;

    /* Live in-process Blacksmith host display & hardware memory state (polled via VK_KIND_ASK) */
    const bs_display_metrics_t *display_state;
    uint64_t                       uma_total_bytes;

    /* Layer-0 opaque QueryPool, Event, Semaphore, Fence, CommandPool & CommandBuffer module */
    p_vk_kit_sync_t *sync;
    uint8_t          fake_nv;

    /* Optional single-frame + shader diagnostic capture (MTLF_VK_CAPTURE_FLIP / MTLF_VK_CAPTURE_DIR) */
    uint32_t           flip_seq;
    vk_diag_capture_t *diag;
    p_vk_rpc_t        *rpc;
    p_vk_khronos_t    *khronos;
    p_vk_selftest_t    selftest;
} vk_subsys_ctx_t;

static inline struct bs_core_cmd_enc *vk_cur_enc(vk_subsys_ctx_t *s) {
    return (s && s->active_enc) ? s->active_enc : (s ? s->primary_enc : NULL);
}

static inline void vk_ensure_enc_begun(vk_subsys_ctx_t *s, struct bs_core_cmd_enc *enc) {
    if (!s || !enc || !s->frame.enc_begin) return;
    if (enc == s->primary_enc) {
        if (!s->enc_begun) {
            s->frame.enc_begin(enc);
            s->enc_begun = 1;
        }
    }
}

static inline struct bs_core_cmd_enc *vk_enc_ready(vk_subsys_ctx_t *s) {
    struct bs_core_cmd_enc *enc = vk_cur_enc(s);
    if (enc) vk_ensure_enc_begun(s, enc);
    return enc;
}

static const void *vk_uma_ptr(const vk_subsys_ctx_t *s, const bs_vk_bulk_ref_t *ref) {
    if (!s || !ref) return NULL;
    if (s->async_uma_override && ref->region_id == 0u &&
        ref->offset == s->async_uma_override_off &&
        ref->length == s->async_uma_override_len) {
        return s->async_uma_override;
    }
    if (!s->mm) return NULL;
    return p_vk_kit_buffer_uma_ptr(s->mm, ref->offset, ref->length);
}

static int vk_emit_return(vk_subsys_ctx_t *s, const void *body, uint32_t body_len) {
    if (!s) return BS_FORGE_ERR_INVALID;
    if (s->reply_buf && body && body_len > 0u) {
        uint32_t copy_n = (body_len <= s->reply_cap) ? body_len : s->reply_cap;
        bs_mem_copy(NULL, s->reply_buf, s->reply_cap, body, copy_n);
        if (s->reply_out_len) *s->reply_out_len = copy_n;
    } else if (s->reply_out_len) {
        *s->reply_out_len = 0u;
    }
    return BS_FORGE_OK;
}

static int vk_on_async_job(void *ctx, uint32_t job_kind, const void *data, uint32_t len);
static int vk_job_is_heavy(uint32_t job_kind);

static int vk_submit_async(vk_subsys_ctx_t *s, uint32_t target_subsys_id,
                           uint32_t job_kind, const void *data, uint32_t len) {
    if (!s) return BS_FORGE_ERR_INVALID;
    /* In direct in-process Blacksmith C2, resource creation / boot / destroy jobs execute
     * synchronously in submission order so subsequent draws and descriptor writes never race
     * against background P-core threads. Shader/PSO compiles stay async. */
    if (!vk_job_is_heavy(job_kind) && target_subsys_id == VK_SUBSYS_ID) {
        return vk_on_async_job(s, job_kind, data, len);
    }
    if (!s->svc.submit_async) return BS_FORGE_ERR_INVALID;
    return s->svc.submit_async(s->svc.host_ctx, target_subsys_id, job_kind, data, len);
}

static void vk_note_desc_rings_committed(vk_subsys_ctx_t *s, uint8_t ring_mask, uint64_t fn) {
    if (!s || !s->desc || fn == 0ull || ring_mask == 0u) return;
    for (uint32_t r = 0u; r < 3u; r++) {
        if (ring_mask & (1u << r)) {
            p_vk_descriptors_note_ring_commit(s->desc, r, fn);
        }
    }
}

static void vk_hal_end_frame(vk_subsys_ctx_t *s, uint64_t frame_n) {
    if (!s || !s->disp_svc || !s->disp_svc->vt->commit_encoders) return;
    struct bs_core_cmd_enc *encs[65];
    uint8_t par_ring_mask = 0u;
    uint32_t n = vk_parallel_rec_drain_pending_locked(s->par_rec, encs, 64u, &par_ring_mask);
    if (s->primary_enc && s->enc_begun && s->frame.enc_end) {
        s->frame.enc_end(s->primary_enc);
        s->enc_begun = 0;
        encs[n++] = s->primary_enc;
    }
    if (s->desc) p_vk_descriptors_flush_bindless(s->desc);
    vk_note_desc_rings_committed(s, par_ring_mask, frame_n);
    s->disp_svc->vt->commit_encoders(s->disp_svc->display, n ? encs : NULL, n, frame_n);
}

static void vk_mem_bda_cb(void *user_ctx, uint32_t vbuf_id, bs_buf_id buf_id, uint32_t base_off) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)user_ctx;
    p_vk_descriptors_queue_bda_entry(s ? s->desc : NULL, vbuf_id, buf_id, base_off);
}

static inline int vk_has_uncommitted_work(const vk_subsys_ctx_t *s) {
    return (s && (s->host_submits_pending || s->enc_begun ||
                  (s->anvil_stream && s->frame.stream_has_pending_clears(s->anvil_stream)))) ? 1 : 0;
}
static inline uint64_t vk_safe_retire_fn(const vk_subsys_ctx_t *s) {
    if (!s) return 0ull;
    uint64_t fn = s->host_frame_n;
    if (s->sync_svc && s->sync_svc->vt && s->sync_svc->vt->submitted_serial) {
        uint64_t sub = s->sync_svc->vt->submitted_serial(s->sync_svc->sync);
        if (sub > fn) fn = sub;
    }
    return vk_has_uncommitted_work(s) ? (fn + 1ull) : fn;
}
static int vk_host_mem_handle_ctrl(vk_subsys_ctx_t *s, const vk_mem_ctrl_pkt_t *p) {
    if (!s || !p || !s->mm) return BS_FORGE_ERR_INVALID;
    uint64_t def_retire = vk_safe_retire_fn(s);
    switch (p->op) {
        case VK_MEM_CTRL_CREATE_SHARED: {
            char full_path[256];
            const char *imp_path = NULL;
            if (p->name[0] != '\0') {
                char safe_name[64];
                bs_mem_copy(NULL, safe_name, sizeof(safe_name), p->name, sizeof(safe_name));
                safe_name[sizeof(safe_name) - 1u] = '\0';
                snprintf(full_path, sizeof(full_path), "%s%s", s->cfg.shared_mem_dir, safe_name);
                imp_path = full_path;
            }
            return p_vk_kit_buffer_slab_create_shared(s->mm, p->mem_id, p->mem_gen, p->byte_size,
                                                      imp_path, (void *)(uintptr_t)p->host_ptr, def_retire)
                       ? BS_FORGE_OK : BS_FORGE_ERR_NOMEM;
        }
        case VK_MEM_CTRL_CREATE_DEV:
            return p_vk_kit_buffer_slab_create_device(s->mm, p->mem_id, p->mem_gen, p->byte_size, def_retire)
                       ? BS_FORGE_OK : BS_FORGE_ERR_NOMEM;
        case VK_MEM_CTRL_DESTROY_MEM: {
            uint64_t rf = (p->retire_after_frame > def_retire) ? p->retire_after_frame : def_retire;
            p_vk_kit_buffer_slab_destroy(s->mm, p->mem_id, p->mem_gen, rf);
            break;
        }
        case VK_MEM_CTRL_BIND_BUF: {
            vk_mem_vbuf_info_t vinfo;
            bs_mem_zero(NULL, &vinfo, sizeof(vinfo));
            if (!p_vk_kit_buffer_vbuf_bind(s->mm, p->vbuf_id, p->mem_id, p->mem_offset, def_retire, &vinfo)) return BS_FORGE_OK;
            if (__builtin_expect(s->diag != NULL && s->cfg.cap_dir[0] != '\0', 0)) {
                vk_diag_capture_on_bind_buf(s->diag, p->vbuf_id, p->mem_id, p->mem_offset, &vinfo);
            }
            break;
        }
        case VK_MEM_CTRL_BIND_IMG: {
            if (p->vbuf_id > 0u && p->vbuf_id < VK_MAX_HOST_TEX &&
                !p_vk_images_bind_mem(s->tex, p->vbuf_id, p->mem_id, p->mem_offset, p->reserved)) return BS_FORGE_ERR_NOMEM;
            break;
        }
        case VK_MEM_CTRL_SYNC_BOUND_IMG: p_vk_images_sync_linear_mem(s->tex, p->mem_id, s->host_frame_n); break;
        default: break;
    }
    return BS_FORGE_OK;
}

static void vk_tex_bindless_retarget_cb(void *cb_ctx, uint32_t canon_vid, uint32_t new_phys, int clear_vtex) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    p_vk_descriptors_retarget_bindless_vtex(s ? s->desc : NULL, canon_vid, new_phys, clear_vtex);
}

static void vk_rg_on_tex_remap_cb(void *cb_ctx, uint32_t log_slot, uint32_t new_phys_slot) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    p_vk_images_on_rg_remap(s ? s->tex : NULL, log_slot, new_phys_slot);
}

static uint64_t vk_desc_get_frame_n_cb(void *cb_ctx) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    return s ? s->host_frame_n : 0ull;
}

static int vk_desc_submit_async_cb(void *cb_ctx, uint32_t job_kind, const void *data, uint32_t len) {
    return vk_submit_async((vk_subsys_ctx_t *)cb_ctx, VK_SUBSYS_ID, job_kind, data, len);
}

static int vk_desc_on_ring_exhausted_cb(void *cb_ctx, uint32_t new_ring) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || !s->frame_had_cmdbuf) return 0;
    bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "desc_ring_or_oob", __func__,
                     new_ring, (uint32_t)s->host_frame_n, BS_NIB_FMT_U32, "new_ring", new_ring);
    int was_in_pass = vk_pass_exec_close_for_ring_flush(s->pass_exec);
    vk_hal_end_frame(s, ++s->host_frame_n);
    if (was_in_pass) {
        vk_cmd_exec_reopen_pass_after_ring_flush(s->cmd_exec);
    }
    return 1;
}

static struct bs_core_cmd_enc *vk_tex_get_enc_cb(void *cb_ctx) { return vk_enc_ready((vk_subsys_ctx_t *)cb_ctx); }
static uint64_t vk_tex_safe_retire_fn_cb(void *cb_ctx) { return vk_safe_retire_fn((const vk_subsys_ctx_t *)cb_ctx); }

static uint32_t vk_pso_get_flip_seq_cb(void *cb_ctx) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    return s ? s->flip_seq : 0u;
}

static uint32_t vk_pso_get_swap_fmt_cb(void *cb_ctx) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    return s ? p_vk_images_swapchain_mtl_fmt(s->tex) : BS_CORE_FMT_BGRA8_UNORM;
}

static void vk_analysis_get_display_dim_cb(void *cb_ctx, uint32_t *out_w, uint32_t *out_h) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    if (out_w) *out_w = s ? s->width  : 800u;
    if (out_h) *out_h = s ? s->height : 600u;
}

static int vk_pso_get_windowed_cb(void *cb_ctx) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    return (s && s->windowed) ? 1 : 0;
}

static int vk_comp_want_capture_bundles_cb(void *cb_ctx) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    return (s && s->diag) ? vk_diag_capture_wants_bundles(s->diag) : 0;
}

static void vk_comp_on_capture_bundle_cb(void *cb_ctx, const p_vk_shader_sched_bundle_info_t *info) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || !s->diag || !info) return;
    vk_diag_shader_bundle_t b = {
        info->hash_lo, info->hash_hi, info->stage, info->is_reject,
        info->bundle_bytes, info->bundle_len, info->reason
    };
    vk_diag_capture_on_shader_bundle(s->diag, &b);
}

static void vk_desc_on_dsl_bindless_log_cb(void *cb_ctx, const char *line) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s && s->diag) vk_diag_capture_on_dsl_bindless(s->diag, line);
}

static void vk_pso_on_pipeline_log_cb(void *cb_ctx, const char *line) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s && s->diag) vk_diag_capture_on_pipeline_create(s->diag, line);
}

/* ---------------- Fast Lane (Thread 1) ---------------- */
#define VK_CFG_SPEC(ENV, KIND, FIELD, DEF, MAXU, DEFSTR) \
    { (ENV), (KIND), (uint32_t)offsetof(vk_subsys_cfg_t, FIELD), \
      (uint32_t)sizeof(((const vk_subsys_cfg_t *)0)->FIELD), (DEF), (MAXU), (DEFSTR) }

static const bs_forge_env_spec_t kVkCfgSpecs[] = {
    VK_CFG_SPEC("MTLF_VK_NO_IR_CACHE",         BS_FORGE_ENV_BOOL_INV, ir_cache,        0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_NO_SPEC_UBO",         BS_FORGE_ENV_BOOL_INV, spec_ubo,        0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_STRICT_SYNC",         BS_FORGE_ENV_BOOL,     strict_sync,     0u,  0u,   NULL),
    VK_CFG_SPEC("BLACKSMITH_VK_STRICT",        BS_FORGE_ENV_BOOL,     strict_mode,     0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_NO_TBDR_OPT",         BS_FORGE_ENV_BOOL_INV, tbdr_opt,        0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_NO_STANDIN",          BS_FORGE_ENV_BOOL_INV, standin_pso,     0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_AIR_STATS",           BS_FORGE_ENV_BOOL,     air_stats,       0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_AIR_TRACE",           BS_FORGE_ENV_BOOL,     air_trace,       0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_NO_LINK_OPT",         BS_FORGE_ENV_BOOL,     no_link_opt,     0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_RG_STATS",            BS_FORGE_ENV_BOOL,     rg_stats,        0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_COMPILE_TIMING",      BS_FORGE_ENV_BOOL,     compile_timing,  0u,  0u,   NULL),
    VK_CFG_SPEC("BLACKSMITH_PFX_AUTO_PYRAMID", BS_FORGE_ENV_BOOL,     auto_pyramid,    1u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_CORE_SHADER_LOG",        BS_FORGE_ENV_BOOL,     shader_log,      0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_FAKE_NV",                BS_FORGE_ENV_BOOL,     fake_nv,         0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_ENABLE_DLSS",            BS_FORGE_ENV_BOOL,     enable_dlss,     0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_NO_ARGBUF",           BS_FORGE_ENV_BOOL,     no_argbuf,       0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_SYNC_SUBMIT",         BS_FORGE_ENV_BOOL_INV, async_submit,    0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_CONFIG_DUMP",         BS_FORGE_ENV_BOOL,     config_dump,     0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_GPUTRACE",            BS_FORGE_ENV_BOOL,     enable_gputrace, 0u,  0u,   NULL),
    VK_CFG_SPEC("BLACKSMITH_VK_LOSSY_TEX",     BS_FORGE_ENV_BOOL,     lossy_tex,       0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_CAPTURE_FLIP",        BS_FORGE_ENV_U32,      cap_target_flip, 0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_INSPECT_FRAME",       BS_FORGE_ENV_U32,      inspect_flip,    0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_IR_RING_MB",          BS_FORGE_ENV_U32,      ir_ring_mb,      128u, 512u, NULL),
    VK_CFG_SPEC("MTLF_VK_CAPTURE_DIR",         BS_FORGE_ENV_PATH_BUF, cap_dir,         0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_IR_CACHE_PATH",       BS_FORGE_ENV_PATH_BUF, ir_cache_path,   0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_VK_PFX_CACHE_PATH",      BS_FORGE_ENV_PATH_BUF, pfx_cache_path,  0u,  0u,   NULL),
    VK_CFG_SPEC("MTLF_BS_REGION_DIR",          BS_FORGE_ENV_PATH_BUF, shared_mem_dir,  0u,  0u,   "./"),
};
#undef VK_CFG_SPEC

static void vk_subsys_load_config(vk_subsys_ctx_t *s) {
    vk_subsys_cfg_t *cfg = &s->cfg;
    bs_mem_zero(NULL, cfg, sizeof(*cfg));
    bs_forge_env_load_table(cfg, sizeof(*cfg), kVkCfgSpecs,
                            (uint32_t)(sizeof(kVkCfgSpecs) / sizeof(kVkCfgSpecs[0])));

    if (cfg->strict_sync) cfg->tbdr_opt = 0;
    if (cfg->strict_mode) cfg->standin_pso = 0;
    if (bs_forge_env_path("MTLF_CORE_SNAP_PATH") != NULL) cfg->standin_pso = 0;
    if (!cfg->ir_cache) cfg->ir_cache_path[0] = '\0';
    if (!cfg->pfx_cache_path[0]) {
        const char *pso_p = bs_forge_env_path("BS_CORE_PSO_CACHE_PATH");
        if (!pso_p) pso_p = bs_forge_env_path("MTLF_CORE_PSO_CACHE_PATH");
        if (pso_p) snprintf(cfg->pfx_cache_path, sizeof(cfg->pfx_cache_path), "%s.pfx.patterns", pso_p);
    }

    if (cfg->config_dump) {
        uint32_t cflags = (cfg->spec_ubo ? 1u : 0u) | (cfg->tbdr_opt ? 2u : 0u) |
                          (cfg->standin_pso ? 4u : 0u) | (cfg->ir_cache_path[0] ? 8u : 0u);
        bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "vk_config", __func__,
                         cfg->ir_ring_mb, (uint32_t)cfg->ir_cache, BS_NIB_FMT_HEX, "flags", cflags);
    }
}

static int   vk_svc_exec_op(void *ctx, uint32_t vk_kind, const void *in_body, uint32_t in_len, void *out_reply, uint32_t out_cap, uint32_t *out_len);
static int   vk_svc_exec_cmdbuf(void *ctx, struct bs_core_cmd_enc *enc_or_null, const uint8_t *cmd_bytes, uint32_t byte_len);
static p_vk_rec_ctx_t *vk_svc_rec_ctx_create(void *ctx);
static void  vk_svc_rec_ctx_destroy(void *ctx, p_vk_rec_ctx_t *rec);
static int   vk_svc_exec_cmdbuf_parallel(void *ctx, p_vk_rec_ctx_t *rec, const uint8_t *cmd_bytes, uint32_t byte_len);
static int   vk_svc_commit_parallel(void *ctx, p_vk_rec_ctx_t *const *recs, uint32_t rec_count, uint64_t frame_n);
static void *vk_svc_map_buffer_uma(void *ctx, uint32_t vbuf_id, uint64_t *out_byte_size);
static void *vk_svc_map_mem_uma(void *ctx, uint32_t mem_id, uint64_t *out_byte_size);
static int       vk_svc_resolve_tex_slot(void *ctx, uint32_t vtex_id, uint32_t *out_slot, uint32_t *out_gen);
static bs_tex_id vk_svc_resolve_tex_id(void *ctx, uint32_t vtex_id);
static void      vk_svc_bind_display_metrics(void *ctx, const bs_display_metrics_t *metrics);
static void  vk_svc_set_uma_pool(void *ctx, const uint8_t *base, uint32_t byte_len);
static void  vk_svc_flush_compiles(void *ctx);
static void  vk_svc_get_shader_stats(void *ctx, p_vk_shader_stats_t *out_stats);
static void  vk_svc_get_rg_stats(void *ctx, p_vk_rg_stats_t *out_stats);
static int   vk_svc_get_khronos_bridge(void *ctx, p_vk_khronos_bridge_v1_t *out_bridge);
static void  vk_svc_set_khronos_factory(void *ctx, const void *factory_v1_or_null);

static void vk_shader_log_cb(void *user_ctx, uint32_t level,
                             const char *subsystem, const char *category,
                             const char *message) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)user_ctx;
    (void)subsystem;
    (void)category;
    bs_nibbler_level_t nlv = (level >= 2u) ? BS_NIB_LEVEL_ERROR
                                           : ((level == 1u) ? BS_NIB_LEVEL_WARN : BS_NIB_LEVEL_INFO);
    bs_nibbler_fault(s ? s->nibbler : NULL, "subsys.vk", nlv, "metal_shader_log", __func__,
                     level, 0u, BS_NIB_FMT_U32, "msg_len",
                     message ? (uint32_t)strlen(message) : 0u);
}

static void vk_tx_get_swap_info_cb(void *cb_ctx, uint32_t *w, uint32_t *h, uint32_t *rt_gen) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    if (w) *w = s ? s->width : 800u;
    if (h) *h = s ? s->height : 600u;
    if (rt_gen) *rt_gen = s ? s->rt_gen : 1u;
}
static const void *vk_tx_uma_ptr_cb(void *cb_ctx, const bs_vk_bulk_ref_t *ref) { return vk_uma_ptr((const vk_subsys_ctx_t *)cb_ctx, ref); }
static void vk_pass_quiesce_cb(void *cb_ctx, uint32_t flags) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; if (s) vk_pass_exec_quiesce(s->pass_exec, flags); }
static void vk_tx_on_comp_dirty_cb(void *cb_ctx) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; if (s) vk_cmd_exec_mark_comp_dirty(s->cmd_exec); }
static void vk_ce_on_cmdbuf_active_cb(void *cb_ctx) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; if (s) s->frame_had_cmdbuf = 1u; }
static int vk_sq_ensure_qcopy_cpso_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || !s->comp) return 0;
    if (!s->qcopy_cpso_booted) {
        if (p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_QUERY_COPY, VK_INT_QCOPY_LIB_SLOT, VK_INT_QCOPY_CPSO, "cs_query_copy", 1) != BS_FORGE_OK) return 0;
        s->qcopy_cpso_booted = 1u;
    }
    return 1;
}
static int vk_xfb_ensure_cpsos_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || !s->comp) return 0;
    if (!s->xfb_cpsos_booted) {
        if (p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_IND_CLAMP, VK_INT_IND_CLAMP_LIB_SLOT, VK_INT_XFB_IND_CPSO, "cs_byte_cnt_ind", 1) != BS_FORGE_OK ||
            p_vk_shader_sched_boot_util_cpso(s->comp, 0u, VK_INT_IND_CLAMP_LIB_SLOT, VK_INT_XFB_CTR_CPSO, "cs_u32_copy_zero", 1) != BS_FORGE_OK) return 0;
        s->xfb_cpsos_booted = 1u;
    }
    return 1;
}
static void vk_tx_begin_pass_cb(void *cb_ctx, const bs_core_pass_desc_t *bp) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s && bp) vk_pass_exec_hal_begin_internal_pass(s->pass_exec, bp);
}
static void vk_tx_end_pass_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s) vk_pass_exec_hal_end_internal_pass(s->pass_exec);
}
static void vk_tx_restore_push_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s && s->cmd_exec) vk_cmd_exec_restore_push_const(s->cmd_exec);
}
static void vk_pe_resolve_int_msaa_cb(void *cb_ctx, const vk_int_resolve_desc_t *rd) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s && s->transfer && rd) vk_transfer_exec_resolve_int_msaa(s->transfer, rd);
}
static void vk_pe_sync_ycbcr_cb(void *cb_ctx) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; if (s && s->transfer) vk_transfer_exec_sync_ycbcr_views(s->transfer); }
static void vk_pe_get_default_targets_cb(void *cb_ctx, uint32_t *out_rt_s, uint32_t *out_rt_g,
                                         uint32_t *out_d_s, uint32_t *out_d_g) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    if (out_rt_s) *out_rt_s = s ? s->rt_slot    : 0u;
    if (out_rt_g) *out_rt_g = s ? s->rt_gen     : 0u;
    if (out_d_s)  *out_d_s  = s ? s->depth_slot : 0u;
    if (out_d_g)  *out_d_g  = s ? s->depth_gen  : 0u;
}
static uint64_t vk_host_commit_frame(vk_subsys_ctx_t *s, uint32_t flags, uint64_t explicit_fn);
static const bs_display_metrics_t *vk_dq_get_display_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return NULL;
    if (s->display_state) return s->display_state;
    if (!s->win_svc || !s->win_svc->get_display_metrics) return NULL;
    s->win_svc->get_display_metrics(s->win_svc->ctx, &s->live_disp_metrics);
    return &s->live_disp_metrics;
}
static uint64_t vk_dq_commit_frame_cb(void *cb_ctx, uint32_t flags, uint64_t explicit_fn) { return vk_host_commit_frame((vk_subsys_ctx_t *)cb_ctx, flags, explicit_fn); }
static int vk_dq_emit_return_cb(void *cb_ctx, const void *data, uint32_t len) { return vk_emit_return((vk_subsys_ctx_t *)cb_ctx, data, len); }
static void vk_tx_commit_and_wait_cb(void *cb_ctx) {
    const uint32_t kCommitNoPresent = 2u;
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return;
    s->host_submits_pending = 1u;
    uint64_t fn = vk_host_commit_frame(s, kCommitNoPresent, 0ull);
    if (fn > 0ull && s->sync_svc) {
        (void)bs_forge_sync_wait_frame_done(s->sync_svc->sync, s->sync_svc->vt, fn, 5000u);
    }
}
static void vk_diag_flush_for_probe_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || s->active_enc != s->primary_enc) return;
    vk_pass_exec_quiesce(s->pass_exec, VK_PASS_QUIESCE_ALL); uint64_t fn = ++s->host_frame_n; vk_hal_end_frame(s, fn);
    if (s->sync_svc) (void)bs_forge_sync_wait_frame_done(s->sync_svc->sync, s->sync_svc->vt, fn, 5000u);
    p_vk_descriptors_prepare_cmdbuf(s->desc, NULL, 0u); vk_cmd_exec_mark_comp_dirty(s->cmd_exec); vk_cmd_exec_restore_push_const(s->cmd_exec);
}
static int vk_dq_host_read_image_cb(void *cb_ctx, const vk_ask_host_img_read_in_t *in,
                                    void *dst_uma, uint32_t out_cap, uint32_t *out_bytes) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    return (s && s->transfer)
        ? vk_transfer_exec_host_read_image(s->transfer, in, dst_uma, out_cap, out_bytes) : 0;
}
static uint64_t vk_sq_flush_frame_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    return s ? (vk_has_uncommitted_work(s) ? vk_host_commit_frame(s, 2u, 0ull) : s->host_frame_n) : 0ull;
}
static struct bs_core_cmd_enc *vk_sq_prepare_gpu_reset_cb(void *cb_ctx, uint64_t *out_host_frame_n) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return NULL;
    if (s->pass_exec) vk_pass_exec_quiesce(s->pass_exec, VK_PASS_QUIESCE_ALL);
    if (s->hazards) vk_pass_hazards_mark_global_dirty(s->hazards);
    s->host_submits_pending = 1u;
    if (out_host_frame_n) *out_host_frame_n = s->host_frame_n;
    return vk_enc_ready(s);
}
static uint64_t vk_record_present_wait_fn_cb(void *cb_ctx, uint64_t fn, uint32_t inflight) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return fn;
    uint32_t inf = (inflight > 0u) ? ((inflight > 16u) ? 16u : inflight) : 3u;
    s->present_fn_hist[s->present_count++ & 15u] = fn;
    if (inf <= 1u) return fn;
    uint64_t p_wait = (s->present_count >= (uint64_t)inf) ? s->present_fn_hist[(s->present_count - (uint64_t)inf) & 15u] : 0ull;
    uint64_t ring_min = (fn > 2ull) ? (fn - 2ull) : 0ull;
    return (p_wait >= ring_min) ? p_wait : ring_min;
}

static void vk_dq_sync_commit_cb(void *cb_ctx, uint32_t mode, uint32_t arg1, uint64_t aux_u64,
                                 uint64_t *out_committed_fn, uint64_t *out_wait_fn) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return;
    if (mode == 0u) {
        uint64_t fn = vk_host_commit_frame(s, 0u, 0ull);
        *out_committed_fn = fn;
        *out_wait_fn      = vk_record_present_wait_fn_cb(s, fn, arg1);
    } else if (mode == 1u) {
        uint64_t fn = (arg1 != 0u) ? vk_host_commit_frame(s, 1u, s->host_frame_n + 8ull)
                                   : (vk_has_uncommitted_work(s) ? vk_host_commit_frame(s, 1u, 0ull) : s->host_frame_n);
        *out_committed_fn = fn; *out_wait_fn = fn;
    } else if (arg1 == 1u) {
        *out_committed_fn = s->host_frame_n;
        *out_wait_fn      = vk_has_uncommitted_work(s) ? (s->host_frame_n + 1ull) : s->host_frame_n;
    } else {
        uint64_t want_fn = aux_u64;
        uint64_t fn = (vk_has_uncommitted_work(s) || s->host_frame_n == 0ull || want_fn > s->host_frame_n)
                          ? vk_host_commit_frame(s, 2u, (want_fn > s->host_frame_n) ? want_fn : 0ull) : s->host_frame_n;
        *out_committed_fn = fn; *out_wait_fn = fn;
    }
}

static void vk_rp_get_swap_info_cb(void *cb_ctx, uint32_t *out_w, uint32_t *out_h, uint32_t *out_mtl_fmt) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    if (out_w) *out_w = s ? s->width : 800u;
    if (out_h) *out_h = s ? s->height : 600u;
    if (out_mtl_fmt) *out_mtl_fmt = s ? p_vk_images_swapchain_mtl_fmt(s->tex) : BS_CORE_FMT_BGRA8_UNORM;
}

static int vk_on_record(void *ctx, uint32_t kind, const void *body, uint32_t body_len);

static void vk_pr_lock_state_cb(void *cb_ctx)   { bs_lock_lock(&((vk_subsys_ctx_t *)cb_ctx)->state_lock); }
static void vk_pr_unlock_state_cb(void *cb_ctx) { bs_lock_unlock(&((vk_subsys_ctx_t *)cb_ctx)->state_lock); }
static int  vk_sq_diag_active_cb(void *cb_ctx)  { return vk_diag_capture_is_active(((const vk_subsys_ctx_t *)cb_ctx)->diag); }
static void vk_sq_diag_query_cb(void *cb_ctx, const vk_sync_query_trace_t *tr) { vk_diag_capture_on_query_trace(((vk_subsys_ctx_t *)cb_ctx)->diag, tr); }
static uint64_t vk_pr_advance_frame_n_cb(void *cb_ctx, uint64_t explicit_fn) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return explicit_fn;
    uint64_t fn = (explicit_fn > 0ull)
        ? ((explicit_fn > s->host_frame_n) ? explicit_fn : s->host_frame_n)
        : (s->host_frame_n + 1ull);
    s->host_frame_n         = fn;
    s->host_submits_pending = 0u;
    return fn;
}
static void vk_pr_get_rt_target_cb(void *cb_ctx, uint32_t *out_slot, uint32_t *out_gen) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    if (out_slot) *out_slot = s ? s->rt_slot : VK_INT_RT_OFFSCREEN;
    if (out_gen)  *out_gen  = s ? s->rt_gen  : 1u;
}
static int vk_pr_has_primary_begun_cb(void *cb_ctx) {
    const vk_subsys_ctx_t *s = (const vk_subsys_ctx_t *)cb_ctx;
    return (s && s->primary_enc && s->enc_begun) ? 1 : 0;
}
static int vk_pr_has_uncommitted_work_cb(void *cb_ctx) {
    return vk_has_uncommitted_work((const vk_subsys_ctx_t *)cb_ctx);
}
static struct bs_core_cmd_enc *vk_pr_take_primary_if_begun_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || !s->primary_enc || !s->enc_begun) return NULL;
    struct bs_core_cmd_enc *prev = s->active_enc;
    s->active_enc = s->primary_enc;
    vk_pass_exec_quiesce(s->pass_exec, VK_PASS_QUIESCE_ALL);
    s->active_enc = prev;
    if (s->frame.enc_end) s->frame.enc_end(s->primary_enc);
    s->enc_begun = 0;
    return s->primary_enc;
}
static void vk_pr_mark_submits_pending_cb(void *cb_ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (s) { s->host_submits_pending = 1u; s->frame_had_cmdbuf = 1u; }
}
static struct bs_core_cmd_enc *vk_pr_swap_active_enc_cb(void *cb_ctx, struct bs_core_cmd_enc *new_enc) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return NULL;
    struct bs_core_cmd_enc *prev = s->active_enc;
    s->active_enc = new_enc;
    return prev;
}
static void vk_pr_set_async_uma_override_cb(void *cb_ctx, const uint8_t *ptr, uint32_t off, uint32_t len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s) return;
    s->async_uma_override     = ptr;
    s->async_uma_override_off = off;
    s->async_uma_override_len = len;
}
static uint64_t vk_ec_next_frame_n_cb(void *cb_ctx) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? (++s->host_frame_n) : 1ull; }
static bs_event_id vk_ec_resolve_sem_cb(void *cb_ctx, uint32_t sid, uint32_t sgen) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? p_vk_kit_sync_sem_resolve(s->sync, sid, sgen) : (bs_event_id){ 0ull }; }
static bs_fx_id vk_ce_resolve_fx_cb(void *cb_ctx, uint32_t sl, uint32_t g) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? p_vk_ext_ops_resolve_fx(s->ext_ctrl, sl, g) : (bs_fx_id){ 0ull }; }
static bs_tensor_id vk_ce_resolve_tensor_cb(void *cb_ctx, uint32_t sl, uint32_t g) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? p_vk_ext_ops_resolve_tensor(s->ext_ctrl, sl, g) : (bs_tensor_id){ 0ull }; }
static bs_heap_id vk_ce_resolve_heap_cb(void *cb_ctx, uint32_t sl, uint32_t g) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? p_vk_ext_ops_resolve_heap(s->ext_ctrl, sl, g) : (bs_heap_id){ 0ull }; }
static bs_rate_map_id vk_resolve_rate_map_cb(void *cb_ctx, uint32_t sl, uint32_t g) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? p_vk_ext_ops_resolve_rate_map(s->ext_ctrl, sl, g) : (bs_rate_map_id){ 0ull }; }
static bs_as_id vk_resolve_as_cb(void *cb_ctx, uint32_t sl, uint32_t g) { vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx; return s ? p_vk_rt_pipes_resolve_as(s->rt_mgr, sl, g) : (bs_as_id){ 0ull }; }
static void vk_ec_run_on_temp_enc_cb(void *cb_ctx, struct bs_core_cmd_enc *qenc,
                                     const uint8_t *cb_bytes, uint32_t cb_len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)cb_ctx;
    if (!s || !qenc) return;
    if (vk_has_uncommitted_work(s)) (void)vk_host_commit_frame(s, 2u, 0ull);
    else vk_pass_exec_quiesce(s->pass_exec, VK_PASS_QUIESCE_ALL);
    struct bs_core_cmd_enc *prev_enc = s->active_enc;
    int prev_begun = s->enc_begun;
    s->active_enc = qenc;
    s->enc_begun  = 0;
    if (s->frame.enc_begin) {
        s->frame.enc_begin(qenc);
        s->enc_begun = 1;
    }
    if (cb_bytes && cb_len > 0u) vk_cmd_exec_run(s->cmd_exec, cb_bytes, cb_len);
    vk_pass_exec_quiesce(s->pass_exec, VK_PASS_QUIESCE_ALL);
    if (s->frame.enc_end) s->frame.enc_end(qenc);
    s->active_enc = prev_enc;
    s->enc_begun  = prev_begun;
}

static int vk_init_core_and_engines(vk_subsys_ctx_t *s) {
    s->nibbler     = bs_forge_lookup_nibbler_v1(&s->svc);
    vk_subsys_load_config(s);
    s->sync_svc    = bs_forge_lookup_sync_v1(&s->svc);
    s->disp_svc    = bs_forge_lookup_display_v1(&s->svc);
    s->polish_svc  = bs_forge_lookup_polish_v1(&s->svc);
    s->res_svc     = bs_forge_lookup_resource_v1(&s->svc);
    s->shader_svc  = bs_forge_lookup_shader_v1(&s->svc);
    s->pso_svc     = bs_forge_lookup_pso_v1(&s->svc);
    s->frame_svc   = bs_forge_lookup_frame_v1(&s->svc);
    s->win_svc     = bs_forge_lookup_window_v1(&s->svc); s->temper_svc = bs_forge_lookup_temper_v1(&s->svc);
    s->config_svc  = bs_forge_lookup_config_v1(&s->svc);
    s->core_cmd    = s->frame_svc ? s->frame_svc->cmd : NULL;
    if (s->res_svc && s->res_svc->vt->get_caps) {
        bs_core_caps_t cc;
        bs_mem_zero(NULL, &cc, sizeof(cc));
        s->res_svc->vt->get_caps(s->res_svc->res, &cc);
        s->core_caps_flags = cc.flags; s->core_hw_features = cc.hw_features; s->core_max_vis_bytes = cc.hw_scope.max_visibility_query_bytes;
    }
    if (s->shader_svc && s->shader_svc->vt->set_shader_log_cb &&
        (s->core_caps_flags & BS_CORE_CAP_SHADER_LOG) != 0u &&
        s->cfg.shader_log) {
        s->shader_svc->vt->set_shader_log_cb(s->shader_svc->shader, vk_shader_log_cb, s, BS_CORE_LOG_INFO);
    }
    s->fake_nv = (uint8_t)(s->cfg.fake_nv || s->cfg.enable_dlss);
    if (s->res_svc) {
        s->mm = p_vk_kit_buffer_create(s->res_svc, s->temper_svc, s->nibbler);
        if (!s->mm) return BS_FORGE_ERR_NOMEM;
        p_vk_kit_buffer_set_bda_callback(s->mm, vk_mem_bda_cb, s);
    }
    if (s->shader_svc && s->pso_svc) {
        s->pipes = p_vk_kit_pipe_create(s->shader_svc, s->pso_svc, s->sync_svc);
        if (!s->pipes) return BS_FORGE_ERR_NOMEM;
    }
    bs_forge_frame_resolve_v1(&s->frame);
    s->tex_policy    = bs_forge_frame_get_tex_policy_v1();
    s->heap_alias    = bs_forge_frame_get_heap_alias_v1();
    s->pass_fusion   = bs_forge_frame_get_pass_fusion_v1();
    s->stream_stitch = bs_forge_frame_get_stream_stitch_v1();
    s->hsr_def       = bs_forge_frame_get_hsr_deferred_v1();
    s->upload_policy = bs_forge_frame_get_upload_policy_v1();
    if (bs_forge_binding_resolve_v1(&s->binding) != BS_FORGE_OK) return BS_FORGE_ERR_INVALID;
    if (bs_forge_shader_resolve_v1(&s->shader_vt) != BS_FORGE_OK) return BS_FORGE_ERR_INVALID;
    if (s->core_cmd && s->frame.enc_create) {
        s->primary_enc = s->frame.enc_create(s->core_cmd, 0u);
        if (!s->primary_enc) return BS_FORGE_ERR_NOMEM;
        s->active_enc  = s->primary_enc;
    }
    s->pub_svc = (p_vk_service_v1_t){
        (uint32_t)sizeof(s->pub_svc), BS_FORGE_ABI_VERSION, s,
        vk_svc_exec_op, vk_svc_exec_cmdbuf, vk_svc_rec_ctx_create, vk_svc_rec_ctx_destroy,
        vk_svc_exec_cmdbuf_parallel, vk_svc_commit_parallel, vk_svc_map_buffer_uma,
        vk_svc_map_mem_uma, vk_svc_resolve_tex_slot, vk_svc_bind_display_metrics,
        vk_svc_set_uma_pool, vk_svc_flush_compiles, vk_svc_get_shader_stats,
        vk_svc_resolve_tex_id, vk_svc_get_rg_stats, vk_svc_get_khronos_bridge, vk_svc_set_khronos_factory
    };
    if (s->core_cmd) {
        s->rg = bs_forge_frame_create_anvil_v1(&s->svc, vk_rg_on_tex_remap_cb, s);
        if (!s->rg) return BS_FORGE_ERR_NOMEM;
        s->anvil_stream = s->frame.stream_create(s->rg);
        if (!s->anvil_stream) return BS_FORGE_ERR_NOMEM;
    }
    s->width = 800u; s->height = 600u;
    p_vk_kit_sync_deps_t sqd = {
        s->pipes, s->sync_svc, s->disp_svc, &s->frame, s->mm, s->rg, s->core_caps_flags, s->core_max_vis_bytes,
        vk_sq_flush_frame_cb, vk_sq_ensure_qcopy_cpso_cb, vk_sq_prepare_gpu_reset_cb,
        vk_sq_diag_active_cb, vk_sq_diag_query_cb, s, s->nibbler
    };
    s->sync = p_vk_kit_sync_create(&sqd);
    if (!s->sync) return BS_FORGE_ERR_NOMEM;
    uint64_t mem_bytes = (s->temper_svc && s->temper_svc->profile && s->temper_svc->profile->phys_mem_bytes) ? s->temper_svc->profile->phys_mem_bytes : bs_os_phys_mem_bytes();
    s->uma_total_bytes = (mem_bytes > 0ull) ? mem_bytes : (16ull * 1024ull * 1024ull * 1024ull);
    s->vol = bs_forge_frame_create_cast_vol_v1(&s->svc, s->rg, BS_CAST_VOL_DEFAULT_SCRATCH_SZ, &s->vol_vt);
    if (!s->vol || !s->vol_vt) return BS_FORGE_ERR_NOMEM;
    return BS_FORGE_OK;
}

static int vk_init_managers(vk_subsys_ctx_t *s) {
    int allow_lossy = (s->cfg.lossy_tex &&
                       ((s->core_hw_features & BS_CORE_HW_FEAT_LOSSY_COMPRESSION) != 0u) &&
                       (!s->temper_svc || !s->temper_svc->vt || !s->temper_svc->vt->has_feature ||
                        s->temper_svc->vt->has_feature(s->temper_svc->temper, BS_TEMPER_FEAT_LOSSY_COMPRESSION))) ? 1 : 0;
    p_vk_images_deps_t tdeps = {
        s->sync_svc, s->res_svc, s->temper_svc, &s->frame, s->tex_policy, s->heap_alias, s->upload_policy,
        s->mm, s->rg, s->anvil_stream, s->vol, s->vol_vt,
        (int)s->cfg.tbdr_opt, allow_lossy, vk_tex_get_enc_cb, vk_pass_quiesce_cb, vk_tex_safe_retire_fn_cb, s, s->nibbler
    };
    s->tex = p_vk_images_create(&tdeps);
    if (!s->tex) return BS_FORGE_ERR_NOMEM;
    p_vk_images_set_bindless_retarget(s->tex, vk_tex_bindless_retarget_cb, s);
    p_vk_renderpass_deps_t rdeps = { s->rg, s->hsr_def, s->tex, vk_rp_get_swap_info_cb, s };
    s->rp = p_vk_renderpass_create(&rdeps);
    if (!s->rp) return BS_FORGE_ERR_NOMEM;
    uint32_t ir_budget = (s->cfg.ir_ring_mb > 0u) ? (s->cfg.ir_ring_mb * 1024u * 1024u) : (64u * 1024u);
    p_vk_disk_cache_cfg_t pcfg = { s->cfg.ir_cache, s->cfg.ir_cache_path, NULL, ir_budget, s->nibbler };
    s->pcache = p_vk_disk_cache_create(&pcfg);
    if (!s->pcache) return BS_FORGE_ERR_NOMEM;
    int has_cap = (s->cfg.cap_dir[0] != '\0');
    p_vk_shader_sched_deps_t cdeps;
    bs_mem_zero(NULL, &cdeps, sizeof(cdeps));
    cdeps.svc = &s->svc; cdeps.temper_svc = s->temper_svc;
    cdeps.pipes = s->pipes; cdeps.frame = &s->frame; cdeps.core_cmd = s->core_cmd;
    cdeps.mem = NULL; cdeps.nibbler = s->nibbler; cdeps.core_caps_flags = s->core_caps_flags; cdeps.core_hw_features = s->core_hw_features; cdeps.pcache = s->pcache;
    cdeps.host_ctx = s->svc.host_ctx;
    cdeps.claim_workers = s->svc.claim_workers; cdeps.release_workers = s->svc.release_workers;
    cdeps.submit_async = s->svc.submit_async; cdeps.subsys_id = VK_SUBSYS_ID;
    cdeps.job_kind_pipe = VK_JOB_COMPILE_PIPE; cdeps.job_kind_comp = VK_JOB_COMPILE_COMP_PIPE;
    cdeps.want_capture_bundles = has_cap ? vk_comp_want_capture_bundles_cb : NULL;
    cdeps.on_capture_bundle    = has_cap ? vk_comp_on_capture_bundle_cb    : NULL;
    cdeps.diag_cb_ctx          = s;
    cdeps.cfg.no_link_opt    = s->cfg.no_link_opt;    cdeps.cfg.air_trace   = s->cfg.air_trace;
    cdeps.cfg.compile_timing = s->cfg.compile_timing; cdeps.cfg.strict_mode = s->cfg.strict_mode;
    s->comp = p_vk_shader_sched_create(&cdeps);
    if (!s->comp) return BS_FORGE_ERR_NOMEM;
    bs_tongs_cfg_t tcfg = { 16384u, VK_INT_DESC_STATIC_BYTES, VK_INT_DESC_RING_BYTES, 3u };
    s->tongs = bs_forge_binding_create_tongs_v1(&s->svc, &tcfg);
    if (!s->tongs) return BS_FORGE_ERR_NOMEM;
    p_vk_descriptors_deps_t ddeps = {
        s->tongs, s->sync_svc, s->res_svc, &s->frame, &s->shader_vt, s->mm, s->nibbler, s->rg, s->vol, s->vol_vt, s->tex,
        s->cfg.no_argbuf, p_vk_shader_sched_use_spvc(s->comp),
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_desc_submit_async_cb, vk_desc_on_ring_exhausted_cb,
        has_cap ? vk_desc_on_dsl_bindless_log_cb : NULL, vk_resolve_as_cb, s,
        VK_JOB_ACTIVATE_BINDLESS, VK_JOB_BOOT_BDA, VK_JOB_BOOT_DESC_HEAP
    };
    s->desc = p_vk_descriptors_create(&ddeps);
    if (!s->desc) return BS_FORGE_ERR_NOMEM;
    p_vk_gfx_pipes_deps_t pdeps = {
        s->pipes, &s->frame, NULL, s->nibbler, s->comp, s->rp, s->desc,
        !s->cfg.spec_ubo, !s->cfg.standin_pso, s->cfg.compile_timing,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_pso_get_flip_seq_cb,
        vk_pso_get_swap_fmt_cb, vk_pso_get_windowed_cb, vk_desc_submit_async_cb,
        has_cap ? vk_pso_on_pipeline_log_cb : NULL, s,
        VK_JOB_COMPILE_STANDIN_PSO, VK_JOB_COMPILE_BLIT_PSO, VK_JOB_COMPILE_CLEAR_PSO, VK_JOB_CREATE_DS_STENCIL
    };
    s->pso = p_vk_gfx_pipes_create(&pdeps);
    return s->pso ? BS_FORGE_OK : BS_FORGE_ERR_NOMEM;
}

static int vk_init_exec_pipeline(vk_subsys_ctx_t *s) {
    vk_cmd_liveness_deps_t ldeps = { s->tex, s->desc, s->rp, s->pso, s->sync, s->nibbler };
    s->liveness = vk_cmd_liveness_create(&ldeps);
    p_vk_pass_sched_deps_t adeps = {
        s->mm, s->rg, s->hsr_def, s->tex, s->desc, s->rp, s->pso, s->liveness, s->nibbler,
        vk_pso_get_swap_fmt_cb, vk_analysis_get_display_dim_cb, s
    };
    s->analysis = p_vk_pass_sched_create(&adeps);
    vk_postfx_takeover_deps_t ptdeps = {
        &s->frame, s->res_svc, s->mm, s->nibbler, s->rg, s->anvil_stream, s->polish_svc,
        s->tex, s->desc, s->rp, s->pso, s->liveness,
        s->cfg.pfx_cache_path, s->cfg.auto_pyramid, s->cfg.strict_sync,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb,
        vk_pass_quiesce_cb, s
    };
    s->pfx_takeover = vk_postfx_takeover_create(&ptdeps);
    vk_pass_hazards_deps_t hdeps = { &s->frame, s->rg, s->tex, s->desc, s->cfg.tbdr_opt, s->cfg.strict_sync };
    s->hazards = vk_pass_hazards_create(&hdeps);
    p_vk_rt_pipes_deps_t rtdeps = {
        s->res_svc, &s->frame, s->mm, s->pipes, s->nibbler, s->rg,
        s->comp, s->desc, s->sync, s->hazards,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_tx_uma_ptr_cb,
        vk_pass_quiesce_cb, vk_tx_on_comp_dirty_cb, vk_pe_sync_ycbcr_cb, s
    };
    s->rt_mgr = p_vk_rt_pipes_create(&rtdeps);
    if (!s->liveness || !s->analysis || !s->pfx_takeover || !s->hazards || !s->rt_mgr) return BS_FORGE_ERR_NOMEM;
    const char *cfg_logs = (s->config_svc && s->config_svc->vt && s->config_svc->vt->get_dir)
                               ? s->config_svc->vt->get_dir(s->config_svc->ctx, BS_CONFIG_DIR_LOGS) : NULL;
    vk_diag_capture_deps_t dcdeps = {
        &s->frame, s->core_cmd, s->primary_enc, s->disp_svc, s->mm, s->nibbler, s->rg, s->tex, s->desc, s->comp, s->rt_mgr,
        s->cfg.cap_dir, bs_forge_env_path("BS_DATA_DIR"), cfg_logs, s->cfg.cap_target_flip, s->cfg.inspect_flip,
        s->cfg.enable_gputrace, NULL, 0u, 0u, 0u, vk_diag_flush_for_probe_cb, s
    };
    s->diag = vk_diag_capture_create(&dcdeps);
    vk_transfer_exec_deps_t txdeps = {
        s->pipes, &s->frame, s->res_svc, s->mm, s->nibbler, s->rg, s->anvil_stream, s->vol, s->vol_vt, s->tex, s->rp, s->pso, s->comp,
        s->liveness, s->hazards, s->diag, VK_JOB_BOOT_FILL_BUF,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_pso_get_flip_seq_cb, vk_tx_get_swap_info_cb,
        vk_tx_uma_ptr_cb, vk_pass_quiesce_cb,
        vk_tx_on_comp_dirty_cb, vk_tx_begin_pass_cb, vk_tx_end_pass_cb, vk_tx_restore_push_cb,
        vk_desc_submit_async_cb, vk_tx_commit_and_wait_cb, s
    };
    s->transfer = vk_transfer_exec_create(&txdeps);
    vk_device_query_deps_t dqdeps = {
        &s->frame, s->res_svc, s->temper_svc, s->mm,
        s->pcache, s->sync, s->tex, s->comp, s->rp, s->desc, s->pso, s->rt_mgr,
        s->core_caps_flags, s->uma_total_bytes, s->fake_nv,
        vk_dq_get_display_cb, vk_tx_uma_ptr_cb, vk_dq_emit_return_cb,
        vk_desc_get_frame_n_cb, vk_dq_commit_frame_cb, vk_dq_sync_commit_cb,
        vk_dq_host_read_image_cb, vk_resolve_rate_map_cb, s
    };
    s->query = vk_device_query_create(&dqdeps);
    vk_pass_prescan_deps_t psdeps = {
        &s->frame, &s->shader_vt, s->mm, s->pipes, s->rg, s->desc, s->rp, s->pso, s->comp, s->sync, s->hazards,
        VK_JOB_BOOT_IND_CLAMP, VK_JOB_BOOT_TESS_IND, VK_JOB_BOOT_U8_IB, VK_JOB_BOOT_FAN_IB,
        vk_tex_get_enc_cb, vk_pass_quiesce_cb, vk_desc_submit_async_cb, s, s->nibbler
    };
    s->prescan = vk_pass_prescan_create(&psdeps);
    if (!s->transfer || !s->query || !s->prescan) return BS_FORGE_ERR_NOMEM;
    vk_pass_exec_deps_t pedeps = {
        &s->frame, s->pass_fusion, &s->shader_vt, s->mm, s->pipes, s->rg, s->anvil_stream, s->vol, s->vol_vt,
        s->tex, s->rp, s->desc, s->pso, s->comp, s->sync,
        s->liveness, s->analysis, s->hazards, s->prescan, s->diag, s->nibbler,
        s->cfg.strict_sync, s->cfg.tbdr_opt,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_pso_get_flip_seq_cb,
        vk_analysis_get_display_dim_cb, vk_pe_get_default_targets_cb, vk_pe_resolve_int_msaa_cb,
        vk_pe_sync_ycbcr_cb, vk_resolve_rate_map_cb, s
    };
    s->pass_exec = vk_pass_exec_create(&pedeps);
    p_vk_xfb_deps_t xdeps = { &s->frame, s->pipes, s->mm, s->rg, s->desc, s->sync, s->pass_exec, vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_xfb_ensure_cpsos_cb, s };
    s->xfb = p_vk_xfb_create(&xdeps);
    vk_cmd_exec_deps_t cedeps = {
        s->pipes, &s->frame, &s->shader_vt, s->mm, s->nibbler, s->rg, s->vol, s->vol_vt,
        s->tex, s->desc, s->pso, s->comp, s->sync,
        s->liveness, s->analysis, s->pfx_takeover, s->hazards, s->prescan,
        s->pass_exec, s->transfer, s->rt_mgr, s->xfb, s->diag, s->cfg.strict_sync, s->cfg.tbdr_opt,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_analysis_get_display_dim_cb,
        vk_tx_uma_ptr_cb, vk_ce_on_cmdbuf_active_cb,
        vk_ce_resolve_fx_cb, vk_ce_resolve_tensor_cb, vk_ce_resolve_heap_cb, s
    };
    s->cmd_exec = vk_cmd_exec_create(&cedeps);
    if (!s->pass_exec || !s->xfb || !s->cmd_exec) return BS_FORGE_ERR_NOMEM;
    vk_parallel_rec_deps_t prdeps = {
        s->core_cmd, s->disp_svc, &s->frame, s->stream_stitch, &s->shader_vt, s->mm, s->pipes, s->rg, s->tex, s->comp, s->desc, s->cmd_exec, s->nibbler,
        s->cfg.async_submit,
        vk_pr_lock_state_cb, vk_pr_unlock_state_cb, vk_desc_get_frame_n_cb,
        vk_pr_advance_frame_n_cb, vk_pr_get_rt_target_cb, vk_pr_has_primary_begun_cb,
        vk_pr_has_uncommitted_work_cb,
        vk_pr_take_primary_if_begun_cb, vk_pr_mark_submits_pending_cb,
        vk_pr_swap_active_enc_cb, vk_pr_set_async_uma_override_cb,
        vk_on_record, vk_dq_commit_frame_cb, vk_record_present_wait_fn_cb, s
    };
    s->par_rec = vk_parallel_rec_create(&prdeps);
    p_vk_ext_ops_deps_t ecdeps = {
        s->core_cmd, &s->frame, s->pipes, s->sync_svc, s->disp_svc, s->polish_svc, s->res_svc, s->mm, s->rg,
        s->tex, s->rt_mgr, s->core_caps_flags,
        vk_tex_get_enc_cb, vk_desc_get_frame_n_cb, vk_ec_next_frame_n_cb,
        vk_tx_uma_ptr_cb, vk_ec_run_on_temp_enc_cb, vk_ec_resolve_sem_cb, s
    };
    s->ext_ctrl = p_vk_ext_ops_create(&ecdeps);
    return (s->par_rec && s->ext_ctrl) ? BS_FORGE_OK : BS_FORGE_ERR_NOMEM;
}

static void vk_shutdown(void *ctx);
static void vk_boot_default_ds(vk_subsys_ctx_t *s);

static int vk_init(const bs_forge_services_v1_t *svc, void **out_ctx) {
    if (!svc || !out_ctx) return BS_FORGE_ERR_INVALID;
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)bs_mem_host_calloc(NULL, 1u, sizeof(vk_subsys_ctx_t));
    if (!s) return BS_FORGE_ERR_NOMEM;
    s->svc        = *svc;
    s->state_lock = (bs_lock_t)BS_LOCK_INIT;
    int rc = vk_init_core_and_engines(s);
    if (rc == BS_FORGE_OK) rc = vk_init_managers(s);
    if (rc == BS_FORGE_OK) rc = vk_init_exec_pipeline(s);
    if (rc == BS_FORGE_OK) vk_boot_default_ds(s);
    if (rc == BS_FORGE_OK) {
        p_vk_rpc_deps_t rpcdeps = { &s->pub_svc, &s->frame, s->core_cmd };
        s->rpc = p_vk_rpc_create(&rpcdeps);
        p_vk_khronos_deps_t khdeps = { &s->pub_svc, s->rpc, s->res_svc, s->sync_svc, s->win_svc, s->config_svc, s->nibbler };
        s->khronos = s->rpc ? p_vk_khronos_create(&khdeps) : NULL;
        if (!s->khronos) rc = BS_FORGE_ERR_NOMEM;
    }
    if (rc != BS_FORGE_OK) { vk_shutdown(s); return rc; }
    if (svc->size >= (uint32_t)sizeof(bs_forge_services_v1_t) && svc->register_capability) {
        const bs_cap_desc_v1_t caps[2] = {
            { (uint32_t)sizeof(bs_cap_desc_v1_t), BS_CAP_DOMAIN_DRIVER, "driver.vk", "vk.builtin.1.4",
              BS_CAP_VERSION(1u, 4u, 0u), BS_CAP_PRIO_BUILTIN, BS_FORGE_ABI_VERSION, 0u, &s->pub_svc },
            { (uint32_t)sizeof(bs_cap_desc_v1_t), BS_CAP_DOMAIN_DRIVER, VK_RPC_CAP_NAME, "vk.rpc.1.4",
              BS_CAP_VERSION(1u, 4u, 0u), BS_CAP_PRIO_BUILTIN, BS_GUEST_RPC_ABI_V1, 0u, (void *)(uintptr_t)p_vk_rpc_service(s->rpc) },
        };
        for (uint32_t i = 0u; i < 2u; i++) (void)svc->register_capability(svc->host_ctx, svc->self_service_id, &caps[i]);
        p_vk_selftest_register(&s->selftest, svc, &s->pub_svc, s->shader_svc);
    }
    *out_ctx = s;
    return BS_FORGE_OK;
}

static uint32_t vk_format_obs_stats(const vk_subsys_ctx_t *s, const char *tag,
                                    char *out_buf, size_t out_cap) {
    if (!s || !out_buf || out_cap == 0u) return 0u;
    bs_anvil_stats_t rgst; vk_pass_hazards_stats_t hst; vk_cmd_liveness_stats_t lvst;
    vk_postfx_takeover_stats_t pfxst; vk_pass_exec_stats_t pest; p_vk_pass_sched_stats_t anst;
    bs_mem_zero(NULL, &rgst,  sizeof(rgst));
    bs_mem_zero(NULL, &hst,   sizeof(hst));
    bs_mem_zero(NULL, &lvst,  sizeof(lvst));
    bs_mem_zero(NULL, &pfxst, sizeof(pfxst));
    bs_mem_zero(NULL, &pest,  sizeof(pest));
    bs_mem_zero(NULL, &anst,  sizeof(anst));
    if (s->rg)           s->frame.get_stats(s->rg, &rgst);
    if (s->hazards)      vk_pass_hazards_get_stats(s->hazards, &hst);
    if (s->liveness)     vk_cmd_liveness_get_stats(s->liveness, &lvst);
    if (s->pfx_takeover) vk_postfx_takeover_get_stats(s->pfx_takeover, &pfxst);
    if (s->pass_exec)    vk_pass_exec_get_stats(s->pass_exec, &pest);
    if (s->analysis)     p_vk_pass_sched_get_stats(s->analysis, &anst);
    char cbuf[256];
    cbuf[0] = '\0';
    if (s->comp) (void)p_vk_shader_sched_format_backend_status(s->comp, cbuf, (uint32_t)sizeof(cbuf));
    int n = snprintf(out_buf, out_cap,
            "subsys_vk_obs[%s flip=%u]: rg(memless=%u ld_elide=%u st_elide=%u nobar=%u/%u dcopy=%u stclr=%u)\n"
            "  liveness(tot=%llu ok=%llu short=%llu cap_ev=%llu cap_stop=%llu cap_disp=%llu max=%u/%u/%u)\n"
            "  pfx(scans=%llu dis=%llu nolv=%llu nosvc=%llu trunc=%llu cap_sp=%llu rej_lv=%llu/%llu/%llu maxp=%u match=%llu exec=%llu/%llu)\n"
            "  pass_exec(begun=%llu coal=%llu brk_unsafe=%llu brk_bar=%llu brk_q=%llu mrt_ok=%llu mrt_rej=%llu/%llu split=%llu)\n"
            "  dag(calls=%llu reord=%llu short=%llu nogain=%llu lenmis=%llu wcap=%llu maxw=%u)\n"
            "  %s",
            tag ? tag : "snap", s->flip_seq,
            rgst.tbdr_memoryless_tex, rgst.tbdr_loads_elided, rgst.tbdr_stores_elided,
            hst.nobar_passes, hst.nobar_comp_dispatches, hst.dcopy_blits, hst.st_clears_folded,
            (unsigned long long)lvst.builds_total, (unsigned long long)lvst.builds_ok,
            (unsigned long long)lvst.bail_short_stream, (unsigned long long)lvst.bail_ev_cap,
            (unsigned long long)lvst.bail_stop_cap, (unsigned long long)lvst.bail_disp_cap,
            lvst.max_ev_cnt, lvst.max_stop_cnt, lvst.max_disp_cnt,
            (unsigned long long)pfxst.scans_total, (unsigned long long)pfxst.bail_disabled,
            (unsigned long long)pfxst.bail_no_liveness, (unsigned long long)pfxst.bail_no_service,
            (unsigned long long)pfxst.passes_truncated, (unsigned long long)pfxst.spans_capped,
            (unsigned long long)pfxst.mblur_liveness_rej, (unsigned long long)pfxst.bloom_liveness_rej,
            (unsigned long long)pfxst.reduce_liveness_rej, pfxst.max_passes_seen,
            (unsigned long long)pfxst.spans_matched,
            (unsigned long long)pfxst.exec_ok, (unsigned long long)pfxst.exec_fail,
            (unsigned long long)pest.passes_begun, (unsigned long long)pest.deferred_coalesced,
            (unsigned long long)pest.deferred_break_unsafe, (unsigned long long)pest.deferred_break_barrier,
            (unsigned long long)pest.deferred_break_quiesce, (unsigned long long)pest.mrt_subset_coalesced,
            (unsigned long long)pest.mrt_subset_reject_shape, (unsigned long long)pest.mrt_subset_reject_live,
            (unsigned long long)pest.barrier_splits_in_pass,
            (unsigned long long)anst.dag_calls, (unsigned long long)anst.dag_reordered,
            (unsigned long long)anst.dag_bail_short, (unsigned long long)anst.dag_bail_no_gain,
            (unsigned long long)anst.dag_bail_len_mismatch, (unsigned long long)anst.dag_windows_capped,
            anst.dag_max_window_passes,
            cbuf);
    return (n > 0) ? (((size_t)n < out_cap) ? (uint32_t)n : (uint32_t)(out_cap - 1u)) : 0u;
}

static void vk_dump_obs_stats(const vk_subsys_ctx_t *s, const char *tag, int to_stderr) {
    if (!s || (!to_stderr && !s->diag)) return;
    if (to_stderr) {
        bs_anvil_stats_t rgst;
        bs_mem_zero(NULL, &rgst, sizeof(rgst));
        if (s->rg) s->frame.get_stats(s->rg, &rgst);
        bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "obs_stats", __func__,
                         s->flip_seq, rgst.tbdr_loads_elided, BS_NIB_FMT_U32,
                         "st_elide", rgst.tbdr_stores_elided);
    }
    if (s->diag) {
        char buf[2048];
        if (vk_format_obs_stats(s, tag, buf, sizeof(buf)) > 0u) {
            vk_diag_capture_write_obs_stats(s->diag, buf);
        }
    }
}

static void vk_destroy_internal_gpu_slots(vk_subsys_ctx_t *s) {
    if (!s) return;
    if (s->mm) {
        if (s->ind_scratch_buf_booted) p_vk_kit_buffer_buf_destroy_internal(s->mm, VK_INT_IND_SCRATCH_BUF, 1u, 0ull);
        if (s->tess_ind_buf_booted)    p_vk_kit_buffer_buf_destroy_internal(s->mm, VK_INT_TESS_IND_BUF, 1u, 0ull);
    }
    if (s->pipes) {
        for (uint32_t ds = VK_INT_DS_BASE; ds <= VK_INT_DS_CLR_DS; ds++) {
            p_vk_kit_pipe_destroy_kind(s->pipes, BS_CORE_SLOT_DEPTH_STENCIL, ds, 1u, 0ull);
        }
    }
}

static void vk_shutdown(void *ctx) {
    if (!ctx) return;
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    p_vk_selftest_cleanup(&s->selftest);
    p_vk_khronos_destroy(s->khronos); s->khronos = NULL;
    p_vk_rpc_destroy(s->rpc); s->rpc = NULL;
    vk_parallel_rec_destroy(s->par_rec); s->par_rec = NULL;
    p_vk_ext_ops_destroy(s->ext_ctrl);    s->ext_ctrl = NULL;
    if (s->pipes) p_vk_kit_pipe_request_stop(s->pipes);
    p_vk_shader_sched_shutdown_pool(s->comp);
    if (s->pipes) p_vk_kit_pipe_flush_compiles(s->pipes);
    if (s->cfg.rg_stats || s->cfg.cap_dir[0] != '\0') vk_dump_obs_stats(s, "shutdown", 1);
    if (s->diag) vk_diag_capture_write_reject_summary(s->diag);
    if (s->cfg.air_stats && s->pcache && s->comp && s->pso) {
        p_vk_disk_cache_stats_t pcst; p_vk_shader_sched_stats_t cst;
        p_vk_disk_cache_get_stats(s->pcache, &pcst); p_vk_shader_sched_get_stats(s->comp, &cst);
        bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "shader_libs_summary",
                         __func__, cst.air_libs_ok, cst.lib_cache_hits, BS_NIB_FMT_U32,
                         "disk_hits", pcst.hits);
        p_vk_shader_sched_dump_air_stats(s->comp);
    }
    vk_cmd_exec_destroy(s->cmd_exec); s->cmd_exec = NULL;
    p_vk_xfb_destroy(s->xfb); s->xfb = NULL;
    p_vk_rt_pipes_destroy(s->rt_mgr); s->rt_mgr = NULL;
    vk_pass_exec_destroy(s->pass_exec); s->pass_exec = NULL;
    vk_pass_prescan_destroy(s->prescan); s->prescan = NULL;
    vk_device_query_destroy(s->query); s->query = NULL;
    vk_transfer_exec_destroy(s->transfer); s->transfer = NULL;
    vk_postfx_takeover_destroy(s->pfx_takeover); s->pfx_takeover = NULL;
    p_vk_pass_sched_destroy(s->analysis); s->analysis = NULL;
    vk_cmd_liveness_destroy(s->liveness); s->liveness = NULL;
    p_vk_gfx_pipes_destroy(s->pso); s->pso = NULL;
    p_vk_shader_sched_destroy(s->comp); s->comp = NULL;
    vk_diag_capture_destroy(s->diag); s->diag = NULL;
    p_vk_disk_cache_destroy(s->pcache); s->pcache = NULL;
    if (s->cfg.rg_stats && s->rg && s->hazards) {
        bs_anvil_stats_t rgst; vk_pass_hazards_stats_t hst;
        s->frame.get_stats(s->rg, &rgst); vk_pass_hazards_get_stats(s->hazards, &hst);
        bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "tbdr_rg_summary",
                         __func__, rgst.tbdr_loads_elided, rgst.tbdr_stores_elided,
                         BS_NIB_FMT_U32, "nobar", hst.nobar_passes);
    }
    vk_pass_hazards_destroy(s->hazards); s->hazards = NULL;
    if (s->tex && s->desc) {
        p_vk_images_stats_t tst; vk_desc_bindless_stats_t bst;
        p_vk_images_get_stats(s->tex, &tst); p_vk_descriptors_get_bindless_stats(s->desc, &bst);
        if (bst.booted || tst.t2_evictions || tst.t2_alloc_fails || tst.t2_used > 0u) {
            bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "bindless_t2_summary",
                             __func__, bst.hi_elem, tst.t2_used, BS_NIB_FMT_U32,
                             "evict", tst.t2_evictions);
        }
    }
    p_vk_descriptors_destroy(s->desc); s->desc = NULL;
    if (s->tongs && s->binding.destroy) s->binding.destroy(s->tongs, 0ull);
    s->tongs = NULL;
    p_vk_renderpass_destroy(s->rp); s->rp = NULL;
    p_vk_images_destroy(s->tex); s->tex = NULL;
    if (s->vol && s->vol_vt) {
        bs_cast_vol_stats_t vst;
        bs_mem_zero(NULL, &vst, sizeof(vst));
        if (s->vol_vt->get_stats) s->vol_vt->get_stats(s->vol, &vst);
        if (vst.volumes_registered > 0ull) {
            bs_nibbler_fault(s->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "volumetrics_summary",
                             __func__, (uint32_t)vst.volumes_registered,
                             (uint32_t)vst.syncs_to_parent, BS_NIB_FMT_U32,
                             "sync_s", (uint32_t)vst.syncs_to_shadow);
        }
        if (s->vol_vt->destroy) s->vol_vt->destroy(s->vol);
        s->vol = NULL;
    }
    if (s->anvil_stream && s->frame.stream_destroy) s->frame.stream_destroy(s->anvil_stream);
    s->anvil_stream = NULL;
    if (s->rg && s->frame.destroy) s->frame.destroy(s->rg, 0ull);
    s->rg = NULL;
    vk_destroy_internal_gpu_slots(s);
    p_vk_kit_sync_destroy(s->sync); s->sync = NULL;
    if (s->pipes) { p_vk_kit_pipe_destroy(s->pipes); s->pipes = NULL; }
    if (s->mm) { p_vk_kit_buffer_set_bda_callback(s->mm, NULL, NULL); p_vk_kit_buffer_destroy(s->mm); s->mm = NULL; }
    if (s->primary_enc && s->frame.enc_destroy) {
        s->frame.enc_destroy(s->primary_enc);
        s->primary_enc = NULL; s->active_enc = NULL;
    }
    bs_mem_host_free(NULL, s);
}

/* Forge-owned authoritative frame/sync commit (single source of truth for host_frame_n). */
static uint64_t vk_host_commit_frame(vk_subsys_ctx_t *s, uint32_t flags, uint64_t explicit_fn) {
    uint64_t t0_cf = bs_nibbler_station_begin(s->nibbler);
    vk_pass_exec_quiesce(s->pass_exec, VK_PASS_QUIESCE_ALL);
    vk_pass_hazards_reset_frame(s->hazards);
    vk_cmd_exec_on_end_frame(s->cmd_exec);
    uint64_t prev_fn = s->host_frame_n;
    if (explicit_fn > s->host_frame_n) s->host_frame_n = explicit_fn;
    else s->host_frame_n++;
    uint64_t fn = s->host_frame_n;
    uint64_t gpu_retire_fn = (s->sync_svc && s->sync_svc->vt->done_serial)
                                 ? s->sync_svc->vt->done_serial(s->sync_svc->sync)
                                 : ((explicit_fn > prev_fn + 1ull) ? (prev_fn + 1ull) : ((fn > 3ull) ? (fn - 3ull) : 0ull));
    s->host_submits_pending = 0u;
    if (gpu_retire_fn > 0ull) {
        p_vk_images_retire_up_to(s->tex, gpu_retire_fn);
        if (s->mm) p_vk_kit_buffer_retire_up_to(s->mm, gpu_retire_fn);
        p_vk_images_smp_retire_up_to(s->tex, gpu_retire_fn);
        p_vk_descriptors_retire_up_to(s->desc, gpu_retire_fn);
    }
    p_vk_shader_sched_reap_retired(s->comp);
    int did_present = 0;
    uint32_t pres_slot = s->rt_slot, pres_gen = s->rt_gen, prev_draws = 0u;
    if (!(flags & 3u)) {
        vk_postfx_takeover_pre_present(s->pfx_takeover, s->width, s->height,
                                       s->swap_mtl_fmt, s->swap_color_space, fn,
                                       &pres_slot, &pres_gen);
        s->last_pres_slot = pres_slot;
        s->last_pres_gen  = pres_gen;
        if (s->disp_svc && s->disp_svc->vt->present_copy) {
            s->disp_svc->vt->present_copy(s->disp_svc->display, vk_enc_ready(s),
                                          p_vk_images_resolve_id(s->tex, pres_slot, pres_gen), fn);
        }
        s->flip_seq++;
        p_vk_shader_sched_on_present_cadence(s->comp);
        prev_draws = vk_cmd_exec_take_flip_draws(s->cmd_exec);
        did_present = 1;
        if (__builtin_expect(s->diag != NULL && s->cfg.cap_dir[0] != '\0', 0)) {
            int at_target = (s->cfg.cap_target_flip > 0u && s->flip_seq == s->cfg.cap_target_flip);
            if (at_target || (s->flip_seq % 60u) == 0u) {
                vk_dump_obs_stats(s, "capture_flip", 0);
                if (at_target) vk_diag_capture_write_reject_summary(s->diag);
                else           vk_diag_capture_write_reject_summary_if_any(s->diag);
            }
        }
    }
    int is_frame_end = ((flags & 2u) == 0u) ? 1 : 0;
    if (is_frame_end) {
        s->frame.end_frame(s->rg);
        p_vk_images_on_end_frame(s->tex);
        if (s->frame_had_cmdbuf) {
            if (p_vk_descriptors_ring_has_allocs(s->desc)) p_vk_descriptors_advance_frame_ring(s->desc);
            s->frame_had_cmdbuf = 0u;
        }
    } else if (s->desc) {
        p_vk_descriptors_on_midframe_commit(s->desc, fn);
    }
    vk_hal_end_frame(s, fn);
    if (__builtin_expect(did_present && s->diag != NULL, 0)) {
        vk_diag_capture_on_present(s->diag, s->flip_seq, prev_draws, s->width, s->height, pres_slot, pres_gen);
    }
    bs_nibbler_station_end(s->nibbler, "subsys.vk", "vk_host_commit_frame", 4000u, t0_cf,
                           (uint32_t)fn, flags, __func__);
    return fn;
}

static int vk_record_submit_cmdbuf(vk_subsys_ctx_t *s, const vk_submit_cmdbuf_pkt_t *p) {
    s->host_submits_pending = 1u;
    if (__builtin_expect(!s->internals_booted, 0)) {
        s->internals_booted = 1u;
        uint32_t dummy = 0u;
        vk_submit_async(s, VK_SUBSYS_ID, VK_JOB_BOOT_INTERNALS, &dummy, 4u);
        p_vk_descriptors_ensure_desc_heap_booted(s->desc);
    }
    if (p->reserved == 0u) vk_cmd_exec_reset_cmdbuf_state(s->cmd_exec);
    if (p->cmd_ref.region_id == VK_SUBMIT_REGION_FORGE_CB) {
        const uint8_t *cb_data = NULL;
        uint32_t cb_size = 0u;
        if (p_vk_kit_sync_cmdbuf_get_bytes(s->sync, p->cmd_bytes, &cb_data, &cb_size)) {
            vk_cmd_exec_run(s->cmd_exec, cb_data, cb_size);
        }
    } else {
        const uint8_t *cmd_ptr = (const uint8_t *)vk_uma_ptr(s, &p->cmd_ref);
        if (cmd_ptr && p->cmd_bytes > 0u) vk_cmd_exec_run(s->cmd_exec, cmd_ptr, p->cmd_bytes);
    }
    return BS_FORGE_OK;
}

static int vk_record_create_swapchain(vk_subsys_ctx_t *s, const void *body) {
    vk_create_swapchain_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    s->width        = p.width ? p.width : 800u;
    s->height       = p.height ? p.height : 600u;
    s->windowed     = p.windowed;
    s->enable_depth = p.enable_depth;
    if (!p_vk_khronos_has_borrowed_client(s->khronos) &&
        s->win_svc &&
        s->win_svc->size >= (uint32_t)(offsetof(bs_forge_window_service_v1_t, set_active_patron) +
                                       sizeof(s->win_svc->set_active_patron)) &&
        s->win_svc->set_active_patron) {
#ifdef P_PATRON_VERSION_STR
        s->win_svc->set_active_patron(s->win_svc->ctx, "vk", P_PATRON_VERSION_STR);
#else
        s->win_svc->set_active_patron(s->win_svc->ctx, "vk", "0.2.1.0");
#endif
    }
    uint32_t sgen   = ++s->swap_gen;
    p.reserved      = sgen;
    s->rt_slot      = VK_INT_RT_OFFSCREEN;
    s->rt_gen       = sgen;
    s->last_pres_slot = s->rt_slot;
    s->last_pres_gen  = s->rt_gen;
    uint32_t rt_fmt     = vk_map_swapchain_vk_fmt_to_mtl(p.vk_format);
    s->swap_mtl_fmt     = rt_fmt;
    s->swap_color_space = p.vk_color_space;
    s->depth_slot = p.enable_depth ? VK_INT_DEPTH_OFFSCREEN : 0u;
    s->depth_gen  = s->depth_slot ? sgen : 0u;
    p_vk_images_set_swapchain_state(s->tex, s->width, s->height, rt_fmt, s->rt_gen, s->depth_gen);
    if (p.windowed && s->disp_svc && s->disp_svc->vt->resize_layer) {
        s->disp_svc->vt->resize_layer(s->disp_svc->display, s->width, s->height);
    }
    p_vk_descriptors_ensure_bda_booted(s->desc);
    p_vk_descriptors_ensure_desc_heap_booted(s->desc);
    int rc = vk_submit_async(s, VK_SUBSYS_ID, VK_JOB_BOOT_SWAPCHAIN, &p, (uint32_t)sizeof(p));
    bs_tex_id rt_tid = p_vk_images_resolve_id(s->tex, VK_INT_RT_OFFSCREEN, sgen);
    s->frame.register_tex(s->rg, VK_INT_RT_OFFSCREEN, sgen, rt_tid, s->width, s->height, rt_fmt, 1u, 1u, BS_ANVIL_TEX_HAS_VIEWS);
    if (p.enable_depth) {
        bs_tex_id dp_tid = p_vk_images_resolve_id(s->tex, VK_INT_DEPTH_OFFSCREEN, sgen);
        s->frame.register_tex(s->rg, VK_INT_DEPTH_OFFSCREEN, sgen, dp_tid, s->width, s->height, BS_CORE_FMT_D32_FLOAT, 1u, 1u, BS_ANVIL_TEX_HAS_VIEWS);
    }
    return rc;
}

static int vk_record_destroy_res(vk_subsys_ctx_t *s, const void *body, uint32_t body_len) {
    const vk_destroy_res_pkt_t *p = (const vk_destroy_res_pkt_t *)body;
    if (p->slot_kind == VK_DESTROY_KIND_GPSO)   { p_vk_gfx_pipes_destroy_gpso(s->pso, p->slot); return BS_FORGE_OK; }
    if (p->slot_kind == VK_DESTROY_KIND_CPSO)   { p_vk_gfx_pipes_destroy_cpso(s->pso, p->slot); return BS_FORGE_OK; }
    if (p->slot_kind == VK_DESTROY_KIND_RT_PSO) { p_vk_rt_pipes_destroy_pipe(s->rt_mgr, p->slot); return BS_FORGE_OK; }
    if (p->slot_kind == BS_CORE_SLOT_TEXTURE) {
        if (!p_vk_images_is_swapchain(s->tex, p->slot)) {
            p_vk_images_destroy_tex(s->tex, p->slot, p->retire_after_frame, vk_safe_retire_fn(s), 1);
        }
        return BS_FORGE_OK;
    }
    if (p->slot_kind == BS_CORE_SLOT_BUFFER && s->mm && p->slot > 0u && p->slot < VK_MAX_HOST_BUF) {
        uint64_t def_rf = vk_safe_retire_fn(s);
        uint64_t rf = (p->retire_after_frame > def_rf) ? p->retire_after_frame : def_rf;
        p_vk_kit_buffer_vbuf_destroy(s->mm, p->slot, p->gen, rf);
        return BS_FORGE_OK;
    }
    if (p->slot_kind == BS_CORE_SLOT_SAMPLER && p->slot > 0u && p->slot < VK_MAX_HOST_SMP) {
        p_vk_images_smp_destroy(s->tex, p->slot, p->gen, p->retire_after_frame, vk_safe_retire_fn(s));
        return BS_FORGE_OK;
    }
    return vk_submit_async(s, VK_SUBSYS_ID, VK_JOB_DESTROY_RES, body, body_len);
}

static int vk_rec_pipe_cache_ctrl(vk_subsys_ctx_t *s, uint32_t kind, const void *body, uint32_t body_len) {
    (void)kind; (void)body_len;
    vk_pipe_cache_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    if (p.op == 1u && p.byte_size > 0u) {
        const uint8_t *raw = (const uint8_t *)vk_uma_ptr(s, &p.data_ref);
        if (raw && p.byte_size <= p.data_ref.length) p_vk_disk_cache_load_blob(s->pcache, raw, p.byte_size);
    } else if (p.op == 2u && p.byte_size >= 4u) {
        volatile uint32_t *slab = (volatile uint32_t *)vk_uma_ptr(s, &p.data_ref);
        if (slab && p.byte_size <= p.data_ref.length) p_vk_shader_sched_set_fences(s->comp, slab, p.byte_size / 4u);
    } else if (p.op == 3u) {
        p_vk_shader_sched_set_fences(s->comp, NULL, 0u);
    }
    return BS_FORGE_OK;
}

static int vk_rec_create_swapchain(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) { (void)k; (void)l; return vk_record_create_swapchain(s, b); }
static int vk_rec_submit_cmdbuf(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)    { (void)k; (void)l; return vk_record_submit_cmdbuf(s, (const vk_submit_cmdbuf_pkt_t *)b); }
static int vk_rec_destroy_res(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)      { (void)k; return vk_record_destroy_res(s, b, l); }
static int vk_rec_ask(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)              { (void)k; return vk_device_query_handle_ask(s->query, b, l); }
static int vk_rec_ext_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)         { (void)p_vk_ext_ops_handle(s->ext_ctrl, k, b, l); return BS_FORGE_OK; }
static int vk_rec_mem_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)         { (void)k; (void)l; return vk_host_mem_handle_ctrl(s, (const vk_mem_ctrl_pkt_t *)b); }
static int vk_rec_present(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)          { (void)k; (void)l; const vk_present_pkt_t *p = (const vk_present_pkt_t *)b; (void)vk_host_commit_frame(s, p->flags, (uint64_t)p->frame_n); return BS_FORGE_OK; }
static int vk_rec_create_image(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)     { (void)k; (void)l; return p_vk_images_create_image(s->tex, (const vk_create_img_pkt_t *)b, s->host_frame_n); }
static int vk_rec_create_sampler(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)   { (void)k; (void)l; return p_vk_images_smp_create(s->tex, (const vk_create_sampler_pkt_t *)b, s->host_frame_n); }
static int vk_rec_destroy_shader(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)   { (void)k; (void)l; p_vk_shader_sched_destroy_shader(s->comp, ((const vk_destroy_shader_pkt_t *)b)->mod_id); return BS_FORGE_OK; }
static int vk_rec_create_cpso(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)      { (void)k; (void)l; p_vk_gfx_pipes_create_cpso(s->pso, (const vk_create_compute_pipe_pkt_t *)b); return BS_FORGE_OK; }
static int vk_rec_host_img_trans(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)   { (void)k; (void)b; (void)l; vk_pass_hazards_mark_global_dirty(s->hazards); return BS_FORGE_OK; }
static int vk_rec_nibbler_event(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    const vk_nibbler_event_pkt_t *p = (const vk_nibbler_event_pkt_t *)b;
    static const struct { const char *rsn; bs_nibbler_level_t lvl; uint8_t fmt; const char *tag; } kFe[VK_FE_NIB_CODE_COUNT] = {
        { "vk_fe_ok", BS_NIB_LEVEL_INFO, BS_NIB_FMT_HEX, "arg" },
        { "stub_called", BS_NIB_LEVEL_ERROR, BS_NIB_FMT_HEX, "unimplemented_vk_stub" },
        { "unwired_dyn_call", BS_NIB_LEVEL_WARN, BS_NIB_FMT_HEX, "unwired_dynamic_state" },
        { "vk_error_return", BS_NIB_LEVEL_ERROR, BS_NIB_FMT_I32, "VkResult" },
        { "unsupported_feat", BS_NIB_LEVEL_ERROR, BS_NIB_FMT_I32, "VkResult" },
        { "wait_timeout", BS_NIB_LEVEL_WARN, BS_NIB_FMT_U32, "timeout_ms" },
        { "vk_debug_error", BS_NIB_LEVEL_ERROR, BS_NIB_FMT_HEX, "flags" }, { "vk_debug_warn", BS_NIB_LEVEL_WARN, BS_NIB_FMT_HEX, "flags" },
        { "wait_retry", BS_NIB_LEVEL_WARN, BS_NIB_FMT_U32, "retry_ms" }
    };
    if (p->code < VK_FE_NIB_CODE_COUNT) {
        bs_nibbler_fault(s->nibbler, "wine.vk_fe", kFe[p->code].lvl, kFe[p->code].rsn,
                         vk_fe_op_name(p->op_id), p->slot, p->gen, kFe[p->code].fmt, kFe[p->code].tag, p->detail_u);
    }
    return BS_FORGE_OK;
}
static int vk_rec_ds_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)          { (void)k; (void)l; const vk_ds_ctrl_pkt_t *dp = (const vk_ds_ctrl_pkt_t *)b; p_vk_descriptors_handle_ctrl(s->desc, dp, dp->data_ref.length ? (const uint8_t *)vk_uma_ptr(s, &dp->data_ref) : NULL, dp->data_ref.length); return BS_FORGE_OK; }
static int vk_rec_ds_update(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)        { (void)k; (void)l; const vk_ds_update_pkt_t *up = (const vk_ds_update_pkt_t *)b; p_vk_descriptors_handle_update(s->desc, up, up->data_ref.length ? (const uint8_t *)vk_uma_ptr(s, &up->data_ref) : NULL, up->data_ref.length); return BS_FORGE_OK; }
static int vk_rec_rp_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l)          { (void)k; (void)l; const vk_rp_ctrl_pkt_t *rp = (const vk_rp_ctrl_pkt_t *)b; p_vk_renderpass_handle_ctrl(s->rp, rp, rp->total_bytes ? (const uint8_t *)vk_uma_ptr(s, &rp->data_ref) : NULL, rp->data_ref.length); return BS_FORGE_OK; }
static int vk_rec_create_buffer(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    const vk_create_buf_pkt_t *p = (const vk_create_buf_pkt_t *)b;
    if (s->mm) p_vk_kit_buffer_vbuf_create(s->mm, p->slot, p->gen, p->byte_size, p->usage, s->host_frame_n + 2ull);
    return BS_FORGE_OK;
}
static int vk_rec_upload_image(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    s->host_submits_pending = 1u;
    vk_upload_img_pkt_t up; bs_mem_copy(NULL, &up, sizeof(up), b, sizeof(up));
    p_vk_images_upload_image(s->tex, &up, s->host_frame_n);
    return BS_FORGE_OK;
}
static int vk_rec_create_shader(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    const vk_create_shader_pkt_t *p = (const vk_create_shader_pkt_t *)b;
    if (p->mod_id > 0u && p->mod_id < VK_MAX_SHADERS && p->word_count > 0u) {
        const uint32_t *src = (const uint32_t *)vk_uma_ptr(s, &p->spv_ref);
        if (src) p_vk_shader_sched_create_shader(s->comp, p->mod_id, src, p->word_count);
    }
    return BS_FORGE_OK;
}
static int vk_rec_create_shader_chunk(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    const vk_create_shader_chunk_pkt_t *p = (const vk_create_shader_chunk_pkt_t *)b;
    if (p->mod_id > 0u && p->mod_id < VK_MAX_SHADERS && p->total_words > 0u &&
        p->chunk_words > 0u && p->word_offset <= p->total_words &&
        p->chunk_words <= p->total_words - p->word_offset) {
        const uint32_t *src = (const uint32_t *)vk_uma_ptr(s, &p->spv_ref);
        if (src) p_vk_shader_sched_create_shader_chunk(s->comp, p->mod_id, p->total_words, p->word_offset, p->chunk_words, src);
    }
    return BS_FORGE_OK;
}
static int vk_rec_create_pipeline(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    const vk_create_pipeline_pkt_t *p = (const vk_create_pipeline_pkt_t *)b;
    const vk_wire_gfx_pipe_desc_t *d = (const vk_wire_gfx_pipe_desc_t *)vk_uma_ptr(s, &p->desc_ref);
    p_vk_gfx_pipes_create_gpso(s->pso, p->vgpso_id, p->fence_slot, d, p->desc_bytes);
    return BS_FORGE_OK;
}
static int vk_rec_create_bufview(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_create_bufview_pkt_t bp; bs_mem_copy(NULL, &bp, sizeof(bp), b, sizeof(bp));
    uint32_t boff = 0u;
    bs_buf_id bbuf = p_vk_kit_buffer_resolve_buf(s->mm, bp.buf_slot, bp.buf_gen, &boff);
    return p_vk_images_create_bufview(s->tex, &bp, bbuf, boff, s->host_frame_n);
}
static int vk_rec_create_img_view(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_create_img_view_pkt_t vp; bs_mem_copy(NULL, &vp, sizeof(vp), b, sizeof(vp));
    return p_vk_images_create_image_view(s->tex, &vp, s->host_frame_n);
}
static int vk_rec_host_img_copy(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    s->host_submits_pending = 1u;
    vk_cmd_copy_img_t ci; bs_mem_copy(NULL, &ci, sizeof(ci), b, sizeof(ci));
    vk_transfer_exec_copy_img(s->transfer, &ci, NULL, 0u, 0u, NULL, NULL);
    return BS_FORGE_OK;
}
static int vk_rec_query_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_query_ctrl_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), b, sizeof(p));
    p_vk_kit_sync_query_ctrl(s->sync, &p); return BS_FORGE_OK;
}
static int vk_rec_event_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_event_ctrl_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), b, sizeof(p));
    p_vk_kit_sync_event_ctrl(s->sync, &p); return BS_FORGE_OK;
}
static int vk_rec_sem_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_sem_ctrl_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), b, sizeof(p));
    p_vk_kit_sync_sem_ctrl(s->sync, &p, s->host_frame_n); return BS_FORGE_OK;
}
static int vk_rec_fence_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_fence_ctrl_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), b, sizeof(p));
    p_vk_kit_sync_fence_ctrl(s->sync, &p, s->host_frame_n, vk_has_uncommitted_work(s)); return BS_FORGE_OK;
}
static int vk_rec_cmdpool_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_cmdpool_ctrl_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), b, sizeof(p));
    p_vk_kit_sync_cmdpool_ctrl(s->sync, &p); return BS_FORGE_OK;
}
static int vk_rec_cmdbuf_ctrl(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) {
    (void)k; (void)l;
    vk_cmdbuf_ctrl_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), b, sizeof(p));
    const uint8_t *src = (p.op == VK_CMDBUF_CTRL_UPLOAD_CHUNK && p.cmd_bytes > 0u)
        ? (const uint8_t *)vk_uma_ptr(s, &p.cmd_ref) : NULL;
    p_vk_kit_sync_cmdbuf_ctrl(s->sync, &p, src); return BS_FORGE_OK;
}

static int vk_rec_create_rt_pipe(vk_subsys_ctx_t *s, uint32_t k, const void *b, uint32_t l) { (void)k; (void)l; return p_vk_rt_pipes_create_pipe(s->rt_mgr, (const vk_create_rt_pipe_pkt_t *)b); }

typedef int (*vk_record_fn_t)(vk_subsys_ctx_t *s, uint32_t kind, const void *body, uint32_t body_len);
typedef struct vk_record_desc { vk_record_fn_t fn; uint32_t min_len; } vk_record_desc_t;

static constexpr uint32_t kVkRecordOpBase = VK_KIND_CREATE_SWAPCHAIN;
static constexpr uint32_t kVkRecordOpCap  = (VK_KIND_CREATE_RT_PIPE - VK_KIND_CREATE_SWAPCHAIN) + 1u;

static const vk_record_desc_t kVkRecordOps[41] = {
    [VK_KIND_CREATE_SWAPCHAIN    - kVkRecordOpBase] = { vk_rec_create_swapchain,    (uint32_t)sizeof(vk_create_swapchain_pkt_t) },
    [VK_KIND_CREATE_BUFFER       - kVkRecordOpBase] = { vk_rec_create_buffer,       (uint32_t)sizeof(vk_create_buf_pkt_t) },
    [VK_KIND_CREATE_IMAGE        - kVkRecordOpBase] = { vk_rec_create_image,        (uint32_t)sizeof(vk_create_img_pkt_t) },
    [VK_KIND_UPLOAD_IMAGE        - kVkRecordOpBase] = { vk_rec_upload_image,        (uint32_t)sizeof(vk_upload_img_pkt_t) },
    [VK_KIND_CREATE_SAMPLER      - kVkRecordOpBase] = { vk_rec_create_sampler,      (uint32_t)sizeof(vk_create_sampler_pkt_t) },
    [VK_KIND_CREATE_SHADER       - kVkRecordOpBase] = { vk_rec_create_shader,       (uint32_t)sizeof(vk_create_shader_pkt_t) },
    [VK_KIND_CREATE_PIPELINE     - kVkRecordOpBase] = { vk_rec_create_pipeline,     (uint32_t)sizeof(vk_create_pipeline_pkt_t) },
    [VK_KIND_SUBMIT_CMDBUF       - kVkRecordOpBase] = { vk_rec_submit_cmdbuf,       (uint32_t)sizeof(vk_submit_cmdbuf_pkt_t) },
    [VK_KIND_PRESENT             - kVkRecordOpBase] = { vk_rec_present,             (uint32_t)sizeof(vk_present_pkt_t) },
    [VK_KIND_DESTROY_RES         - kVkRecordOpBase] = { vk_rec_destroy_res,         (uint32_t)sizeof(vk_destroy_res_pkt_t) },
    [VK_KIND_ASK                 - kVkRecordOpBase] = { vk_rec_ask,                 0u },
    [VK_KIND_CREATE_COMPUTE_PIPE - kVkRecordOpBase] = { vk_rec_create_cpso,         (uint32_t)sizeof(vk_create_compute_pipe_pkt_t) },
    [VK_KIND_CREATE_BUFVIEW      - kVkRecordOpBase] = { vk_rec_create_bufview,      (uint32_t)sizeof(vk_create_bufview_pkt_t) },
    [VK_KIND_CREATE_IMG_VIEW     - kVkRecordOpBase] = { vk_rec_create_img_view,     (uint32_t)sizeof(vk_create_img_view_pkt_t) },
    [VK_KIND_CREATE_SHADER_CHUNK - kVkRecordOpBase] = { vk_rec_create_shader_chunk, (uint32_t)sizeof(vk_create_shader_chunk_pkt_t) },
    [VK_KIND_DESTROY_SHADER      - kVkRecordOpBase] = { vk_rec_destroy_shader,      (uint32_t)sizeof(vk_destroy_shader_pkt_t) },
    [VK_KIND_DS_CTRL             - kVkRecordOpBase] = { vk_rec_ds_ctrl,             (uint32_t)sizeof(vk_ds_ctrl_pkt_t) },
    [VK_KIND_DS_UPDATE           - kVkRecordOpBase] = { vk_rec_ds_update,           (uint32_t)sizeof(vk_ds_update_pkt_t) },
    [VK_KIND_RP_CTRL             - kVkRecordOpBase] = { vk_rec_rp_ctrl,             (uint32_t)sizeof(vk_rp_ctrl_pkt_t) },
    [VK_KIND_MEM_CTRL            - kVkRecordOpBase] = { vk_rec_mem_ctrl,            (uint32_t)sizeof(vk_mem_ctrl_pkt_t) },
    [VK_KIND_PIPE_CACHE_CTRL     - kVkRecordOpBase] = { vk_rec_pipe_cache_ctrl,     (uint32_t)sizeof(vk_pipe_cache_ctrl_pkt_t) },
    [VK_KIND_HOST_IMG_TRANSITION - kVkRecordOpBase] = { vk_rec_host_img_trans,      0u },
    [VK_KIND_QUERY_CTRL          - kVkRecordOpBase] = { vk_rec_query_ctrl,          (uint32_t)sizeof(vk_query_ctrl_pkt_t) },
    [VK_KIND_EVENT_CTRL          - kVkRecordOpBase] = { vk_rec_event_ctrl,          (uint32_t)sizeof(vk_event_ctrl_pkt_t) },
    [VK_KIND_FENCE_CTRL          - kVkRecordOpBase] = { vk_rec_fence_ctrl,          (uint32_t)sizeof(vk_fence_ctrl_pkt_t) },
    [VK_KIND_CMDPOOL_CTRL        - kVkRecordOpBase] = { vk_rec_cmdpool_ctrl,        (uint32_t)sizeof(vk_cmdpool_ctrl_pkt_t) },
    [VK_KIND_CMDBUF_CTRL         - kVkRecordOpBase] = { vk_rec_cmdbuf_ctrl,         (uint32_t)sizeof(vk_cmdbuf_ctrl_pkt_t) },
    [VK_KIND_SEMAPHORE_CTRL      - kVkRecordOpBase] = { vk_rec_sem_ctrl,            (uint32_t)sizeof(vk_sem_ctrl_pkt_t) },
    [VK_KIND_SUBMIT_QUEUE        - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_submit_queue_pkt_t) },
    [VK_KIND_SPARSE_CTRL         - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_sparse_ctrl_pkt_t) },
    [VK_KIND_RATE_MAP_CTRL       - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_rate_map_ctrl_pkt_t) },
    [VK_KIND_GPL_CTRL            - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_gpl_ctrl_pkt_t) },
    [VK_KIND_RT_CTRL             - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_rt_ctrl_pkt_t) },
    [VK_KIND_FX_CTRL             - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_fx_ctrl_pkt_t) },
    [VK_KIND_ML_CTRL             - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_ml_ctrl_pkt_t) },
    [VK_KIND_IO_CTRL             - kVkRecordOpBase] = { vk_rec_ext_ctrl,            (uint32_t)sizeof(vk_io_ctrl_pkt_t) },
    [VK_KIND_HOST_IMG_COPY       - kVkRecordOpBase] = { vk_rec_host_img_copy,       (uint32_t)sizeof(vk_cmd_copy_img_t) },
    [VK_KIND_NIBBLER_EVENT       - kVkRecordOpBase] = { vk_rec_nibbler_event,       (uint32_t)sizeof(vk_nibbler_event_pkt_t) },
    [VK_KIND_CREATE_RT_PIPE      - kVkRecordOpBase] = { vk_rec_create_rt_pipe,      (uint32_t)sizeof(vk_create_rt_pipe_pkt_t) },
};
static_assert(sizeof(kVkRecordOps) / sizeof(kVkRecordOps[0]) == kVkRecordOpCap);

static int vk_on_record(void *ctx, uint32_t kind, const void *body, uint32_t body_len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || (body_len > 0u && !body)) return BS_FORGE_ERR_INVALID;
    if (__builtin_expect(kind == VK_KIND_SUBMIT_CMDBUF, 1)) {
        if (!body || body_len < sizeof(vk_submit_cmdbuf_pkt_t)) return BS_FORGE_OK;
        return vk_record_submit_cmdbuf(s, (const vk_submit_cmdbuf_pkt_t *)body);
    }
    uint32_t idx = kind - kVkRecordOpBase;
    if (idx < kVkRecordOpCap && kVkRecordOps[idx].fn &&
        body_len >= kVkRecordOps[idx].min_len &&
        (kVkRecordOps[idx].min_len == 0u || body != NULL)) {
        return kVkRecordOps[idx].fn(s, kind, body, body_len);
    }
    return BS_FORGE_OK;
}

static void vk_boot_default_ds(vk_subsys_ctx_t *s) {
    if (!s || !s->pipes) return;
    for (uint32_t op = 0u; op < 8u; op++) {
        for (uint32_t wr = 0u; wr < 2u; wr++) {
            bs_core_ds_desc_t ds = { VK_INT_DS_BASE + op * 2u + wr, 1u, op, wr };
            (void)p_vk_kit_pipe_create_ds_basic(s->pipes, &ds);
        }
    }
    bs_core_ds_desc_t ds_off = { VK_INT_DS_OFF, 1u, 7u, 0u };
    (void)p_vk_kit_pipe_create_ds_basic(s->pipes, &ds_off);
    for (uint32_t dw = 0u; dw < 2u; dw++) {
        bs_core_ds_stencil_desc_t ds_s; bs_mem_zero(NULL, &ds_s, sizeof(ds_s));
        ds_s.slot = dw ? VK_INT_DS_CLR_DS : VK_INT_DS_CLR_S; ds_s.gen = 1u;
        ds_s.depth_compare_func = 7u; ds_s.depth_write_enable = dw; ds_s.stencil_enable = 1u;
        ds_s.front.fail_op = 2u; ds_s.front.depth_fail_op = 2u; ds_s.front.pass_op = 2u;
        ds_s.front.compare_func = 7u; ds_s.front.read_mask = 0xFFu; ds_s.front.write_mask = 0xFFu;
        ds_s.back = ds_s.front;
        (void)p_vk_kit_pipe_create_ds(s->pipes, &ds_s);
    }
}

static int vk_boot_internals_job(vk_subsys_ctx_t *s) {
    if (s->comp) (void)p_vk_shader_sched_emit_util_lib(s->comp, BS_SMELTER_UTIL_STANDIN_MESH, VK_INT_MESH_STANDIN_LIB_SLOT, 0u, 1);
    return BS_FORGE_OK;
}

static int vk_boot_swapchain_job(vk_subsys_ctx_t *s, const vk_create_swapchain_pkt_t *p) {
    uint32_t w = p->width ? p->width : 800u, h = p->height ? p->height : 600u;
    uint32_t sgen = p->reserved ? p->reserved : 1u;
    uint32_t rt_fmt = vk_map_swapchain_vk_fmt_to_mtl(p->vk_format);
    uint32_t uflags = (1u | 2u) | ((rt_fmt != 81u) ? 4u : 0u) | ((p->flags & 1u) ? 8u : 0u);
    if (s->res_svc && s->res_svc->vt && s->res_svc->vt->create_tex) {
        bs_core_texture_desc_t rt = { VK_INT_RT_OFFSCREEN, sgen, w, h, rt_fmt, 1u, 1u, uflags };
        bs_tex_id rt_tid = s->res_svc->vt->create_tex(s->res_svc->res, &rt);
        if (BS_TEX_ID_IS_VALID(rt_tid)) {
            p_vk_images_set_ext_tex_id(s->tex, VK_INT_RT_OFFSCREEN, sgen, rt_tid, s->host_frame_n + 2ull);
            s->rt_created_gen = sgen;
        }
        if (p->enable_depth) {
            bs_core_texture_desc_t dp = { VK_INT_DEPTH_OFFSCREEN, sgen, w, h, BS_CORE_FMT_D32_FLOAT, 1u, 1u, 2u };
            bs_tex_id dp_tid = s->res_svc->vt->create_tex(s->res_svc->res, &dp);
            if (BS_TEX_ID_IS_VALID(dp_tid)) {
                p_vk_images_set_ext_tex_id(s->tex, VK_INT_DEPTH_OFFSCREEN, sgen, dp_tid, s->host_frame_n + 2ull);
                s->depth_created_gen = sgen;
            }
        }
    }
    return BS_FORGE_OK;
}

static void vk_job_ensure_ind_scratch(vk_subsys_ctx_t *s) {
    if (!s->ind_scratch_buf_booted) {
        s->ind_scratch_buf_booted = 1u;
        (void)p_vk_kit_buffer_buf_create_internal(s->mm, VK_INT_IND_SCRATCH_BUF, 1u, VK_INT_IND_SCRATCH_BYTES, NULL, 0u, 0ull);
    }
}

static int vk_job_boot_internals(vk_subsys_ctx_t *s, const void *d, uint32_t l) { (void)d; (void)l; return vk_boot_internals_job(s); }
static int vk_job_boot_bindless(vk_subsys_ctx_t *s, const void *d, uint32_t l)  { (void)d; (void)l; return p_vk_descriptors_boot_bindless_gpu(s->desc); }
static int vk_job_boot_bda(vk_subsys_ctx_t *s, const void *d, uint32_t l)       { (void)d; (void)l; return p_vk_descriptors_boot_bda_gpu(s->desc); }
static int vk_job_boot_desc_heap(vk_subsys_ctx_t *s, const void *d, uint32_t l) { (void)d; (void)l; return p_vk_descriptors_boot_heap_gpu(s->desc); }
static int vk_job_boot_fill(vk_subsys_ctx_t *s, const void *d, uint32_t l)      { (void)d; (void)l; return p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_FILL_BUF, VK_INT_FILL_LIB_SLOT, VK_INT_FILL_CPSO, "cs_fill_buf", 1); }
static int vk_job_boot_tess_ind(vk_subsys_ctx_t *s, const void *d, uint32_t l)  { (void)d; (void)l; s->tess_ind_buf_booted = 1u; (void)p_vk_kit_buffer_buf_create_internal(s->mm, VK_INT_TESS_IND_BUF, 1u, VK_INT_TESS_IND_BYTES, NULL, 0u, 0ull); return p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_TESS_IND, VK_INT_TESS_IND_LIB_SLOT, VK_INT_TESS_IND_CPSO, "cs_conv_tess_indirect", 1); }
static int vk_job_boot_ind_clamp(vk_subsys_ctx_t *s, const void *d, uint32_t l) { (void)d; (void)l; vk_job_ensure_ind_scratch(s); return p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_IND_CLAMP, VK_INT_IND_CLAMP_LIB_SLOT, VK_INT_IND_CLAMP_CPSO, "cs_clamp_indirect", 1); }
static int vk_job_boot_u8_ib(vk_subsys_ctx_t *s, const void *d, uint32_t l)     { (void)d; (void)l; vk_job_ensure_ind_scratch(s); return p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_WIDEN_U8_IB, VK_INT_U8_IB_LIB_SLOT, VK_INT_U8_IB_CPSO, "cs_widen_u8_ib", 1); }
static int vk_job_boot_fan_ib(vk_subsys_ctx_t *s, const void *d, uint32_t l)    { (void)d; (void)l; vk_job_ensure_ind_scratch(s); int rc = p_vk_shader_sched_boot_util_cpso(s->comp, BS_SMELTER_UTIL_FAN_IB, VK_INT_FAN_IB_LIB_SLOT, VK_INT_FAN_IB_CPSO, "cs_expand_fan_ib", 1); return (rc == BS_FORGE_OK) ? p_vk_shader_sched_boot_util_cpso(s->comp, 0u, VK_INT_FAN_IB_LIB_SLOT, VK_INT_FAN_IND_CPSO, "cs_expand_fan_ind", 1) : rc; }
static int vk_job_boot_swapchain(vk_subsys_ctx_t *s, const void *d, uint32_t l) { (void)l; vk_create_swapchain_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), d, sizeof(p)); return vk_boot_swapchain_job(s, &p); }
static int vk_job_compile_pipe(vk_subsys_ctx_t *s, const void *d, uint32_t l)   { (void)l; vk_pipe_compile_job_t j; bs_mem_copy(NULL, &j, sizeof(j), d, sizeof(j)); return p_vk_shader_sched_on_async_pipe_job(s->comp, &j); }
static int vk_job_compile_comp(vk_subsys_ctx_t *s, const void *d, uint32_t l)   { (void)l; vk_comp_compile_job_t j; bs_mem_copy(NULL, &j, sizeof(j), d, sizeof(j)); return p_vk_shader_sched_on_async_comp_job(s->comp, &j); }
static int vk_job_create_ds_st(vk_subsys_ctx_t *s, const void *d, uint32_t l)   { (void)l; bs_core_ds_stencil_desc_t ds; bs_mem_copy(NULL, &ds, sizeof(ds), d, sizeof(ds)); return s->pipes ? p_vk_kit_pipe_create_ds(s->pipes, &ds) : BS_FORGE_OK; }
static int vk_job_compile_blit(vk_subsys_ctx_t *s, const void *d, uint32_t l)   { (void)l; vk_internal_pso_job_t j; bs_mem_copy(NULL, &j, sizeof(j), d, sizeof(j)); return p_vk_shader_sched_run_blit_pipe(s->comp, &j); }
static int vk_job_compile_clear(vk_subsys_ctx_t *s, const void *d, uint32_t l)  { (void)l; vk_internal_pso_job_t j; bs_mem_copy(NULL, &j, sizeof(j), d, sizeof(j)); return p_vk_shader_sched_run_clear_pipe(s->comp, &j); }
static int vk_job_compile_stand(vk_subsys_ctx_t *s, const void *d, uint32_t l)  { (void)l; vk_standin_pso_job_t j; bs_mem_copy(NULL, &j, sizeof(j), d, sizeof(j)); return p_vk_shader_sched_run_standin_pipe(s->comp, &j); }

static int vk_job_destroy_res(vk_subsys_ctx_t *s, const void *d, uint32_t l) {
    (void)l;
    vk_destroy_res_pkt_t p; bs_mem_copy(NULL, &p, sizeof(p), d, sizeof(p));
    uint64_t rf = (p.retire_after_frame > s->host_frame_n + 2ull) ? p.retire_after_frame : (s->host_frame_n + 2ull);
    if (s->pipes) p_vk_kit_pipe_destroy_kind(s->pipes, p.slot_kind, p.slot, p.gen, rf);
    return BS_FORGE_OK;
}

typedef int (*vk_job_fn_t)(vk_subsys_ctx_t *s, const void *data, uint32_t len);
typedef struct vk_job_desc { vk_job_fn_t fn; uint32_t min_len; uint8_t is_heavy; } vk_job_desc_t;

static constexpr uint32_t kVkJobOpCap = VK_JOB_BOOT_FAN_IB + 1u;

static const vk_job_desc_t kVkJobOps[18] = {
    [VK_JOB_BOOT_SWAPCHAIN]      = { vk_job_boot_swapchain, (uint32_t)sizeof(vk_create_swapchain_pkt_t),  0u },
    [VK_JOB_COMPILE_PIPE]        = { vk_job_compile_pipe,   (uint32_t)sizeof(vk_pipe_compile_job_t),      1u },
    [VK_JOB_DESTROY_RES]         = { vk_job_destroy_res,    (uint32_t)sizeof(vk_destroy_res_pkt_t),       0u },
    [VK_JOB_COMPILE_COMP_PIPE]   = { vk_job_compile_comp,   (uint32_t)sizeof(vk_comp_compile_job_t),      1u },
    [VK_JOB_CREATE_DS_STENCIL]   = { vk_job_create_ds_st,   (uint32_t)sizeof(vk_create_ds_stencil_pkt_t), 0u },
    [VK_JOB_COMPILE_BLIT_PSO]    = { vk_job_compile_blit,   (uint32_t)sizeof(vk_internal_pso_job_t),      0u },
    [VK_JOB_COMPILE_CLEAR_PSO]   = { vk_job_compile_clear,  (uint32_t)sizeof(vk_internal_pso_job_t),      0u },
    [VK_JOB_BOOT_INTERNALS]      = { vk_job_boot_internals, 0u,                                           0u },
    [VK_JOB_BOOT_IND_CLAMP]      = { vk_job_boot_ind_clamp, 0u,                                           0u },
    [VK_JOB_ACTIVATE_BINDLESS]   = { vk_job_boot_bindless,  0u,                                           0u },
    [VK_JOB_BOOT_BDA]            = { vk_job_boot_bda,       0u,                                           0u },
    [VK_JOB_BOOT_DESC_HEAP]      = { vk_job_boot_desc_heap, 0u,                                           0u },
    [VK_JOB_COMPILE_STANDIN_PSO] = { vk_job_compile_stand,  (uint32_t)sizeof(vk_standin_pso_job_t),       0u },
    [VK_JOB_BOOT_FILL_BUF]       = { vk_job_boot_fill,      0u,                                           0u },
    [VK_JOB_BOOT_TESS_IND]       = { vk_job_boot_tess_ind,  0u,                                           0u },
    [VK_JOB_BOOT_U8_IB]          = { vk_job_boot_u8_ib,     0u,                                           0u },
    [VK_JOB_BOOT_FAN_IB]         = { vk_job_boot_fan_ib,    0u,                                           0u },
};
static_assert(sizeof(kVkJobOps) / sizeof(kVkJobOps[0]) == kVkJobOpCap);

static int vk_job_is_heavy(uint32_t job_kind) {
    return (job_kind < kVkJobOpCap && kVkJobOps[job_kind].is_heavy) ? 1 : 0;
}

static int vk_on_async_job(void *ctx, uint32_t job_kind, const void *data, uint32_t len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (job_kind < kVkJobOpCap && kVkJobOps[job_kind].fn && len >= kVkJobOps[job_kind].min_len) {
        return kVkJobOps[job_kind].fn(s, data, len);
    }
    return BS_FORGE_ERR_INVALID;
}

/* ---- Published "vk.v1" Direct In-Process Service Methods ---- */

static int vk_svc_exec_op(void *ctx, uint32_t vk_kind,
                          const void *in_body, uint32_t in_len,
                          void *out_reply, uint32_t out_cap, uint32_t *out_len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s) return BS_FORGE_ERR_INVALID;
    if (out_len) *out_len = 0u;
    if (vk_parallel_rec_try_exec_op_async(s->par_rec, vk_kind, in_body, in_len, out_reply, out_cap, out_len)) {
        return BS_FORGE_OK;
    }
    int sync_tok = vk_parallel_rec_begin_sync_op(s->par_rec);
    bs_lock_lock(&s->state_lock);
    s->reply_buf     = out_reply;
    s->reply_cap     = out_cap;
    s->reply_out_len = out_len;
    int rc = vk_on_record(s, vk_kind, in_body, in_len);
    s->reply_buf     = NULL;
    s->reply_cap     = 0u;
    s->reply_out_len = NULL;
    uint64_t synced_fn = s->host_frame_n;
    int      has_work  = vk_has_uncommitted_work(s);
    bs_lock_unlock(&s->state_lock);
    vk_parallel_rec_end_sync_op(s->par_rec, sync_tok, synced_fn, has_work);
    return rc;
}

static int vk_svc_exec_cmdbuf(void *ctx, struct bs_core_cmd_enc *enc_or_null,
                              const uint8_t *cmd_bytes, uint32_t byte_len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || !cmd_bytes || byte_len == 0u) return BS_FORGE_ERR_INVALID;
    vk_parallel_rec_drain_async(s->par_rec);
    bs_lock_lock(&s->state_lock);
    struct bs_core_cmd_enc *prev = s->active_enc;
    if (enc_or_null) s->active_enc = enc_or_null;
    vk_cmd_exec_run(s->cmd_exec, cmd_bytes, byte_len);
    s->active_enc = prev;
    bs_lock_unlock(&s->state_lock);
    return BS_FORGE_OK;
}

static p_vk_rec_ctx_t *vk_svc_rec_ctx_create(void *ctx) { return ctx ? vk_parallel_rec_ctx_create(((vk_subsys_ctx_t *)ctx)->par_rec) : NULL; }
static void vk_svc_rec_ctx_destroy(void *ctx, p_vk_rec_ctx_t *rec) { if (ctx) vk_parallel_rec_ctx_destroy(((vk_subsys_ctx_t *)ctx)->par_rec, rec); }
static int vk_svc_exec_cmdbuf_parallel(void *ctx, p_vk_rec_ctx_t *rec, const uint8_t *cmd_bytes, uint32_t byte_len) { return ctx ? vk_parallel_rec_exec_cmdbuf(((vk_subsys_ctx_t *)ctx)->par_rec, rec, cmd_bytes, byte_len) : BS_FORGE_ERR_INVALID; }
static int vk_svc_commit_parallel(void *ctx, p_vk_rec_ctx_t *const *recs, uint32_t rec_count, uint64_t frame_n) { return ctx ? vk_parallel_rec_commit(((vk_subsys_ctx_t *)ctx)->par_rec, recs, rec_count, frame_n) : BS_FORGE_ERR_INVALID; }
static void *vk_svc_map_buffer_uma(void *ctx, uint32_t vbuf_id, uint64_t *out_byte_size) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || !s->mm) return NULL;
    vk_parallel_rec_drain_async(s->par_rec);
    uint32_t base_off = 0u;
    bs_buf_id bid = p_vk_kit_buffer_resolve_buf_ro(s->mm, vbuf_id, 1u, &base_off);
    if (!BS_BUF_ID_IS_VALID(bid)) return NULL;
    uint64_t total_sz = 0ull;
    uint8_t *p = (uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(s->mm, bid, &total_sz);
    if (!p || base_off > total_sz) return NULL;
    if (out_byte_size) *out_byte_size = total_sz - base_off;
    return p + base_off;
}
static void *vk_svc_map_mem_uma(void *ctx, uint32_t mem_id, uint64_t *out_byte_size) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || !s->mm) return NULL;
    vk_parallel_rec_drain_async(s->par_rec);
    bs_lock_lock(&s->state_lock);
    void *ptr = p_vk_kit_buffer_slab_cpu_map(s->mm, mem_id, out_byte_size);
    bs_lock_unlock(&s->state_lock);
    return ptr;
}
static int vk_svc_resolve_tex_slot(void *ctx, uint32_t vtex_id, uint32_t *out_slot, uint32_t *out_gen) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || !out_slot || !out_gen) return BS_FORGE_ERR_INVALID;
    vk_parallel_rec_drain_async(s->par_rec);
    if (vtex_id == VK_WIRE_PRESENT_OUT_TEX_ID) {
        *out_slot = s->last_pres_slot ? s->last_pres_slot : s->rt_slot;
        *out_gen  = s->last_pres_gen  ? s->last_pres_gen  : (s->rt_gen ? s->rt_gen : 1u);
        return BS_FORGE_OK;
    }
    if (vtex_id == 0u || vtex_id == 0xFFFFFFFFu) {
        *out_slot = vtex_id;
        *out_gen  = 1u;
        return BS_FORGE_OK;
    }
    bs_lock_lock(&s->state_lock);
    uint32_t ps = 0u, pg = 1u;
    p_vk_images_resolve_rg(s->tex, s->rg, vtex_id, 1u, s->host_frame_n, &ps, &pg);
    bs_lock_unlock(&s->state_lock);
    *out_slot = ps ? ps : vtex_id;
    *out_gen  = pg ? pg : 1u;
    return BS_FORGE_OK;
}
static bs_tex_id vk_svc_resolve_tex_id(void *ctx, uint32_t vtex_id) {
    uint32_t ps = 0u, pg = 0u;
    if (vk_svc_resolve_tex_slot(ctx, vtex_id, &ps, &pg) != BS_FORGE_OK || ps == 0u) return (bs_tex_id){ 0ull };
    return p_vk_images_resolve_id(((const vk_subsys_ctx_t *)ctx)->tex, ps, pg);
}
static void vk_svc_bind_display_metrics(void *ctx, const bs_display_metrics_t *metrics) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (s) s->display_state = metrics;
}
static void vk_svc_set_uma_pool(void *ctx, const uint8_t *base, uint32_t byte_len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || !s->mm) return;
    vk_parallel_rec_drain_async(s->par_rec);
    p_vk_kit_buffer_set_uma_pool(s->mm, base, byte_len);
}
static void vk_svc_flush_compiles(void *ctx) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s) return;
    vk_parallel_rec_drain_async(s->par_rec);
    if (s->comp) p_vk_shader_sched_wait_idle(s->comp);
    if (s->pipes) p_vk_kit_pipe_flush_compiles(s->pipes);
}
static void vk_svc_get_shader_stats(void *ctx, p_vk_shader_stats_t *o) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!o) return;
    bs_mem_zero(NULL, o, sizeof(*o));
    if (!s || !s->comp) return;
    p_vk_shader_sched_stats_t c; p_vk_shader_sched_get_stats(s->comp, &c);
    o->compiled_ok = c.smelter_compiled_ok; o->rejected = c.smelter_rejected; o->noop_fallbacks = c.noop_air_fallbacks;
    o->metal_compile_failed = c.metal_compile_failed; o->silent_drops = c.silent_drops;
    o->gameplay_mode_active = c.gameplay_mode_active; o->urgent_boosts = c.urgent_boosts;
    o->last_reject_code = c.last_reject_code; o->last_reject_line = c.last_reject_line;
    bs_mem_copy(NULL, o->last_reject_reason, sizeof(o->last_reject_reason), c.last_reject_reason, sizeof(c.last_reject_reason));
    bs_mem_copy(NULL, o->last_reject_detail, sizeof(o->last_reject_detail), c.last_reject_detail, sizeof(c.last_reject_detail));
}
static void vk_svc_get_rg_stats(void *ctx, p_vk_rg_stats_t *out_stats) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!out_stats) return;
    bs_mem_zero(NULL, out_stats, sizeof(*out_stats));
    if (!s) return;
    if (s->rg) {
        bs_anvil_stats_t rgst; bs_mem_zero(NULL, &rgst, sizeof(rgst));
        s->frame.get_stats(s->rg, &rgst);
        out_stats->tbdr_memoryless_tex = rgst.tbdr_memoryless_tex;
        out_stats->tbdr_loads_elided = rgst.tbdr_loads_elided; out_stats->tbdr_stores_elided = rgst.tbdr_stores_elided;
    }
    if (s->hazards) {
        vk_pass_hazards_stats_t hst; bs_mem_zero(NULL, &hst, sizeof(hst));
        vk_pass_hazards_get_stats(s->hazards, &hst);
        out_stats->nobar_passes = hst.nobar_passes; out_stats->nobar_comp_dispatches = hst.nobar_comp_dispatches;
        out_stats->dcopy_blits = hst.dcopy_blits; out_stats->st_clears_folded = hst.st_clears_folded;
    }
    if (s->pass_exec) {
        vk_pass_exec_stats_t pest; bs_mem_zero(NULL, &pest, sizeof(pest));
        vk_pass_exec_get_stats(s->pass_exec, &pest);
        out_stats->passes_begun = pest.passes_begun; out_stats->deferred_coalesced = pest.deferred_coalesced;
        out_stats->deferred_break_barrier = pest.deferred_break_barrier;
    }
}
static int vk_svc_get_khronos_bridge(void *ctx, p_vk_khronos_bridge_v1_t *b) { return ctx ? p_vk_khronos_get_bridge(((vk_subsys_ctx_t *)ctx)->khronos, b) : BS_FORGE_ERR_INVALID; }
static void vk_svc_set_khronos_factory(void *ctx, const void *f) { if (ctx) p_vk_khronos_set_factory(((vk_subsys_ctx_t *)ctx)->khronos, f); }
static int vk_on_event(void *ctx, uint32_t kind, const void *body, uint32_t len) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (s && s->diag && kind == BS_FORGE_EVENT_HOTKEY && body && len >= (uint32_t)sizeof(uint32_t) &&
        *(const uint32_t *)body == BS_WINDOW_HOTKEY_FRAME_CAPTURE) {
        vk_diag_capture_request_live(s->diag);
    }
    return BS_FORGE_OK;
}
static void *vk_query_service(void *ctx, const char *n) {
    vk_subsys_ctx_t *s = (vk_subsys_ctx_t *)ctx;
    if (!s || !n) return NULL;
    return (strcmp(n, P_VK_SERVICE_NAME) == 0) ? (void *)&s->pub_svc
         : ((strcmp(n, VK_RPC_CAP_NAME) == 0) ? (void *)(uintptr_t)p_vk_rpc_service(s->rpc) : NULL);
}
const bs_forge_services_contract_v1_t *p_vk_get_contract_v1(void) {
    static const bs_forge_services_contract_v1_t kVkAbi = {
        (uint32_t)sizeof(bs_forge_services_contract_v1_t), BS_FORGE_ABI_VERSION, P_VK_PATRON_ID, P_VK_SERVICE_NAME,
        vk_init, vk_shutdown, vk_on_event, vk_on_async_job, vk_query_service, BS_FORGE_PRIO_NORMAL, 0u, "Blacksmith Vulkan 1.4 Patron"
    };
    return &kVkAbi;
}
