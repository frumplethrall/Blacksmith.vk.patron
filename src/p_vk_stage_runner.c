/*
 * Blacksmith/patrons/patron_vk/src/p_vk_stage_runner.c
 * Layer-1a-leaf stateless SPIR-V -> Metal 4.0 Apple AIR 2.8 pipeline stage compiler.
 * ZERO SPIRV-Cross, ZERO MSL text generation, ZERO mutable globals.
 * Compiled with -fvisibility=hidden.
 */
#include "p_vk_stage_runner.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_services_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_os.h"
#include "p_vk_internal.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_mesh_shader.h"
#include "p_vk_abi_maps.h"
#include "bs_nibbler.h"
#include "p_vk_disk_cache.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

static const char *stage_ep_or_null(const char *s) {
    return (s && s[0] != '\0') ? s : NULL;
}

static void stage_hash_ep(uint64_t *lo, uint64_t *hi, const char *s) {
    if (s && s[0] != '\0') bs_hash128_bytes(lo, hi, s, strlen(s) + 1u);
}

_Static_assert(sizeof(p_vk_kit_spirv_spec_const_t) == sizeof(vk_wire_spec_const_t) &&
               offsetof(p_vk_kit_spirv_spec_const_t, constant_id) == offsetof(vk_wire_spec_const_t, constant_id) &&
               offsetof(p_vk_kit_spirv_spec_const_t, byte_size)   == offsetof(vk_wire_spec_const_t, byte_size) &&
               offsetof(p_vk_kit_spirv_spec_const_t, value_u64)   == offsetof(vk_wire_spec_const_t, value_u64),
               "p_vk_kit_spirv_spec_const_t and vk_wire_spec_const_t layout mismatch");

static void stage_mark_vs_done(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen) {
    if (env && env->sync.mark_vs_lib_done && slot < VK_INT_LIB_CAP) env->sync.mark_vs_lib_done(env->sync.ctx, slot, gen);
}
static void stage_wait_vs_done(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen) {
    if (env && env->sync.wait_vs_lib_done && slot < VK_INT_LIB_CAP) env->sync.wait_vs_lib_done(env->sync.ctx, slot, gen);
}
static void stage_mark_fs_done(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen) {
    if (env && env->sync.mark_fs_lib_done && slot < VK_INT_LIB_CAP) env->sync.mark_fs_lib_done(env->sync.ctx, slot, gen);
}
static void stage_wait_fs_done(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen) {
    if (env && env->sync.wait_fs_lib_done && slot < VK_INT_LIB_CAP) env->sync.wait_fs_lib_done(env->sync.ctx, slot, gen);
}
static void stage_mark_cs_done(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen) {
    if (env && env->sync.mark_cs_lib_done && slot < VK_INT_LIB_CAP) env->sync.mark_cs_lib_done(env->sync.ctx, slot, gen);
}
static void stage_wait_cs_done(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen) {
    if (env && env->sync.wait_cs_lib_done && slot < VK_INT_LIB_CAP) env->sync.wait_cs_lib_done(env->sync.ctx, slot, gen);
}
static void stage_notify_pcache_sig(const p_vk_stage_runner_env_t *env) {
    if (env && env->sync.notify_pcache_sig) env->sync.notify_pcache_sig(env->sync.ctx);
}
static uint16_t stage_get_fs_cm(const p_vk_stage_runner_env_t *env, uint32_t slot) {
    return (env && env->sync.get_fs_cm) ? env->sync.get_fs_cm(env->sync.ctx, slot) : 0u;
}
static void stage_set_fs_cm(const p_vk_stage_runner_env_t *env, uint32_t slot, uint16_t cm) {
    if (env && env->sync.set_fs_cm) env->sync.set_fs_cm(env->sync.ctx, slot, cm);
}
static void stage_get_cs_wg(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t out_wg[3]) {
    if (env && env->sync.get_cs_wg) env->sync.get_cs_wg(env->sync.ctx, slot, out_wg);
    else { out_wg[0] = 0u; out_wg[1] = 0u; out_wg[2] = 0u; }
}
static void stage_set_cs_wg_if_gen(const p_vk_stage_runner_env_t *env, uint32_t slot,
                                   uint32_t gen, const uint32_t wg[3]) {
    if (env && env->sync.set_cs_wg_if_gen) env->sync.set_cs_wg_if_gen(env->sync.ctx, slot, gen, wg);
}

static int stage_wants_bundles(const p_vk_stage_runner_env_t *env) {
    return (env && env->want_capture_bundles &&
            env->want_capture_bundles(env->cb_ctx)) ? 1 : 0;
}

static void stage_emit_bundle(const p_vk_stage_runner_env_t *env, uint32_t stage,
                              int is_reject, const uint8_t *buf, uint32_t blen) {
    uint64_t hlo = BS_HASH_FNV64_SEED, hhi = 0x9e3779b97f4a7c15ull;
    bs_hash128_u64(&hlo, &hhi, stage);
    bs_hash128_bytes(&hlo, &hhi, buf, blen);
    if (hlo == 0ull) hlo = 1ull;
    p_vk_shader_sched_bundle_info_t info;
    info.hash_lo      = hlo;
    info.hash_hi      = hhi;
    info.stage        = stage;
    info.is_reject    = is_reject;
    info.bundle_bytes = buf;
    info.bundle_len   = blen;
    info.reason       = NULL;
    env->on_capture_bundle(env->cb_ctx, &info);
}

static void stage_capture_bundle_stage(const p_vk_stage_runner_env_t *env,
                                       const p_vk_kit_spirv_stage_req_t *req,
                                       int is_reject) {
    if (!env || !env->on_capture_bundle || !req || !req->words || req->word_count == 0u) return;
    if (!is_reject && !stage_wants_bundles(env)) return;
    uint32_t cap = 65536u + req->word_count * 4u;
    uint8_t *buf = (uint8_t *)bs_mem_host_alloc(env->mem, cap, 16u);
    if (!buf) return;
    uint32_t blen = 0u;
    if (p_vk_kit_spirv_bundle_pack_stage(env->mem, req, buf, cap, &blen) == BS_SMELTER_OK && blen > 0u) {
        stage_emit_bundle(env, req->stage, is_reject, buf, blen);
    }
    bs_mem_host_free(env->mem, buf);
}

static void stage_capture_bundle_gfx_pair(const p_vk_stage_runner_env_t *env,
                                          const p_vk_kit_spirv_gfx_pair_req_t *req,
                                          int is_reject) {
    if (!env || !env->on_capture_bundle || !req ||
        !req->vs.words || req->vs.word_count == 0u || !req->fs.words || req->fs.word_count == 0u) return;
    if (!is_reject && !stage_wants_bundles(env)) return;
    uint32_t cap = 65536u + (req->vs.word_count + req->fs.word_count) * 4u;
    uint8_t *buf = (uint8_t *)bs_mem_host_alloc(env->mem, cap, 16u);
    if (!buf) return;
    uint32_t blen = 0u;
    if (p_vk_kit_spirv_bundle_pack_gfx_pair(env->mem, req, buf, cap, &blen) == BS_SMELTER_OK && blen > 0u) {
        stage_emit_bundle(env, BS_SMELTER_STAGE_FS, is_reject, buf, blen);
    }
    bs_mem_host_free(env->mem, buf);
}

static void stage_capture_bundle_tess(const p_vk_stage_runner_env_t *env,
                                      const p_vk_kit_spirv_tess_req_t *req,
                                      int is_reject) {
    if (!env || !env->on_capture_bundle || !req ||
        !req->vs_words || req->vs_word_count == 0u || !req->tes_words || req->tes_word_count == 0u) return;
    if (!is_reject && !stage_wants_bundles(env)) return;
    uint32_t cap = 65536u + (req->vs_word_count + req->tcs_word_count + req->tes_word_count + req->gs_word_count) * 4u;
    uint8_t *buf = (uint8_t *)bs_mem_host_alloc(env->mem, cap, 16u);
    if (!buf) return;
    uint32_t blen = 0u;
    if (p_vk_kit_spirv_bundle_pack_tess(env->mem, req, buf, cap, &blen) == BS_SMELTER_OK && blen > 0u) {
        stage_emit_bundle(env, BS_SMELTER_STAGE_TES, is_reject, buf, blen);
    }
    bs_mem_host_free(env->mem, buf);
}

static void stage_capture_bundle_gs(const p_vk_stage_runner_env_t *env,
                                    const p_vk_kit_spirv_gs_req_t *req,
                                    int is_reject) {
    if (!env || !env->on_capture_bundle || !req ||
        !req->vs_words || req->vs_word_count == 0u || !req->gs_words || req->gs_word_count == 0u) return;
    if (!is_reject && !stage_wants_bundles(env)) return;
    uint32_t cap = 65536u + (req->vs_word_count + req->gs_word_count) * 4u;
    uint8_t *buf = (uint8_t *)bs_mem_host_alloc(env->mem, cap, 16u);
    if (!buf) return;
    uint32_t blen = 0u;
    if (p_vk_kit_spirv_bundle_pack_gs(env->mem, req, buf, cap, &blen) == BS_SMELTER_OK && blen > 0u) {
        stage_emit_bundle(env, BS_SMELTER_STAGE_GS, is_reject, buf, blen);
    }
    bs_mem_host_free(env->mem, buf);
}

static uint8_t *stage_alloc_buf(const p_vk_stage_runner_env_t *env, uint32_t bytes) {
    if (!env || bytes == 0u) return NULL;
    return (uint8_t *)bs_mem_host_alloc(env->mem, bytes, 16u);
}

static void stage_free_buf(const p_vk_stage_runner_env_t *env, void *ptr) {
    if (!env || !ptr) return;
    bs_mem_host_free(env->mem, ptr);
}

static uint8_t mtl_fmt_to_dair_att_cls(uint32_t fmt) {
    if (fmt == 0u || fmt == 0xFFFFFFFFu) return 0u;
    uint32_t cls = vk_mtl_fmt_classify(fmt);
    if (cls == VK_MTL_FMT_CLASS_UINT) return 2u;
    if (cls == VK_MTL_FMT_CLASS_SINT) return 3u;
    return 1u;
}

static void fill_fs_att_classes(int depth_only, uint32_t color_fmt, uint32_t extra_cnt,
                                const uint32_t extra_fmts[BS_CORE_MAX_COLOR_ATTS - 1u],
                                uint8_t out_cls[8]) {
    for (uint32_t i = 0u; i < 8u; i++) out_cls[i] = 0u;
    if (depth_only) return;
    out_cls[0] = mtl_fmt_to_dair_att_cls(color_fmt ? color_fmt : BS_CORE_FMT_BGRA8_UNORM);
    for (uint32_t i = 0u; i < extra_cnt && i < 7u; i++) {
        out_cls[i + 1u] = mtl_fmt_to_dair_att_cls(extra_fmts[i]);
    }
}

/* ---------------- Timing & Hashing Utilities ---------------- */

double p_vk_stage_runner_timing_ms(void) {
    return (double)bs_forge_now_ns() * 1e-6;
}

uint64_t p_vk_stage_runner_spv_hash_words(const uint32_t *w, uint32_t n) {
    uint64_t h = bs_hash_fnv64_u32s(BS_HASH_FNV64_SEED, w, n);
    return h ? h : 1ull;
}

int p_vk_stage_runner_resolve_fs(const uint32_t *fs_w, uint32_t fs_wc, uint64_t fs_sh,
                                 int depth_only, uint32_t sample_mask_kill, int raster_discard,
                                 const uint32_t **out_w, uint32_t *out_wc, uint64_t *out_sh) {
    if (raster_discard) {
        if (out_w)  *out_w  = NULL;
        if (out_wc) *out_wc = 0u;
        if (out_sh) *out_sh = 0ull;
        return 0;
    }
    if (fs_w && fs_wc > 0u) {
        if (depth_only && sample_mask_kill == 0u && p_vk_kit_spirv_spv_is_empty_fs(fs_w, fs_wc)) {
            if (out_w)  *out_w  = NULL;
            if (out_wc) *out_wc = 0u;
            if (out_sh) *out_sh = 0ull;
            return 0;
        }
        if (out_w)  *out_w  = fs_w;
        if (out_wc) *out_wc = fs_wc;
        if (out_sh) *out_sh = fs_sh;
        return 1;
    }
    if (sample_mask_kill != 0u) {
        uint32_t ewc = 0u;
        const uint32_t *ew = p_vk_kit_spirv_empty_fs_spv(&ewc);
        if (out_w)  *out_w  = ew;
        if (out_wc) *out_wc = ewc;
        if (out_sh) *out_sh = p_vk_stage_runner_spv_hash_words(ew, ewc);
        return 1;
    }
    if (out_w)  *out_w  = NULL;
    if (out_wc) *out_wc = 0u;
    if (out_sh) *out_sh = 0ull;
    return 0;
}

static uint64_t hash_gfx_specs(const p_vk_kit_spirv_spec_const_t *vs_sp, uint32_t vs_sc,
                               const p_vk_kit_spirv_spec_const_t *fs_sp, uint32_t fs_sc) {
    return p_vk_disk_cache_hash_specs(0, (const vk_wire_spec_const_t *)vs_sp, vs_sc,
                                    (const vk_wire_spec_const_t *)fs_sp, fs_sc);
}

static uint64_t hash_comp_specs(const p_vk_kit_spirv_spec_const_t *cs_sp, uint32_t cs_sc) {
    return p_vk_disk_cache_hash_specs(1, (const vk_wire_spec_const_t *)cs_sp, cs_sc, NULL, 0u);
}

/* ---------------- Option A Library & PSO Submit Helpers ---------------- */

static uint32_t stage_fs_lib_flags(uint8_t used_disc_ts, uint8_t fs_tbdr_flags) {
    return (used_disc_ts ? 0u : BS_CORE_LIB_FLAG_NO_DISC_TS) |
           ((fs_tbdr_flags & BS_SMELTER_FS_FLAG_PRIM_ID) ? BS_CORE_LIB_FLAG_NO_SPEC : 0u);
}

static uint32_t stage_disk_fs_lib_flags(uint8_t disk_flags) {
    return ((disk_flags & 0x20u) ? BS_CORE_LIB_FLAG_NO_DISC_TS : 0u) |
           ((disk_flags & 0x40u) ? BS_CORE_LIB_FLAG_NO_SPEC : 0u);
}

static int emit_air_lib_flags(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen,
                              const uint8_t *air, uint32_t alen, uint32_t extra_lib_flags) {
    if (!env) return BS_FORGE_OK;
    if (env->cfg && env->cfg->compile_timing) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "forge_time_emit_lib",
                         __func__, slot, gen, BS_NIB_FMT_U32, "bytes", alen);
    }
    if (!env->pipes || !air || alen == 0u) {
        return BS_FORGE_OK;
    }
    uint32_t lf = BS_CORE_LIB_FLAG_AIR_BINARY | extra_lib_flags;
    int rc = p_vk_kit_pipe_submit_lib(env->pipes, slot, gen, lf, 0u, air, alen);
    if (rc != BS_FORGE_OK) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "install_lib_fail",
                         __func__, slot, gen, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
        return rc;
    }
    if (env->air_libs_ok) __atomic_fetch_add(env->air_libs_ok, 1u, __ATOMIC_RELAXED);
    if (env->util_lib_mask && slot >= P_VK_SLOT_LIB_INT_BASE && slot < P_VK_SLOT_LIB_BASE) {
        uint32_t bit = slot - P_VK_SLOT_LIB_INT_BASE;
        if (bit < 32u) __atomic_fetch_or(env->util_lib_mask, 1u << bit, __ATOMIC_RELEASE);
    }
    return BS_FORGE_OK;
}

int p_vk_stage_runner_emit_air_lib(const p_vk_stage_runner_env_t *env, uint32_t slot, uint32_t gen,
                          const uint8_t *air, uint32_t alen) {
    return emit_air_lib_flags(env, slot, gen, air, alen, 0u);
}

static int hal_install_pso(const p_vk_stage_runner_env_t *env, const bs_core_pso_desc_t *desc) {
    if (!env->pipes) return BS_FORGE_OK;
    int rc = p_vk_kit_pipe_submit_pso(env->pipes, desc, NULL, 0u, NULL, 0u);
    if (rc != BS_FORGE_OK) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "install_pso_fail",
                         __func__, desc->slot, desc->gen, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
    }
    return rc;
}

static int hal_install_mesh_pso(const p_vk_stage_runner_env_t *env, const bs_core_mesh_pso_desc_t *desc) {
    if (!env->pipes) return BS_FORGE_OK;
    int rc = p_vk_kit_pipe_submit_mesh_pso(env->pipes, desc, NULL, 0u, NULL, 0u, NULL, 0u);
    if (rc != BS_FORGE_OK) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "install_mesh_pso_fail",
                         __func__, desc->slot, desc->gen, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
    }
    return rc;
}

static int hal_install_compute_pso(const p_vk_stage_runner_env_t *env, const bs_core_compute_pso_desc_t *desc) {
    if (!env->pipes) return BS_FORGE_OK;
    int rc = p_vk_kit_pipe_submit_cpso(env->pipes, desc, NULL, 0u);
    if (rc != BS_FORGE_OK) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "install_cpso_fail",
                         __func__, desc->slot, desc->gen, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
    }
    return rc;
}

static int emit_util_air_at(const p_vk_stage_runner_env_t *env, bs_smelter_util_kind_t kind,
                            uint32_t lib_slot, uint32_t lib_gen) {
    if (env->noop_air_fallbacks &&
        (kind == BS_SMELTER_UTIL_NOOP_GFX || kind == BS_SMELTER_UTIL_NOOP_CS ||
         kind == BS_SMELTER_UTIL_NOOP_MESH || kind == BS_SMELTER_UTIL_NOOP_TESS)) {
        __atomic_fetch_add(env->noop_air_fallbacks, 1u, __ATOMIC_RELAXED);
    }
    const uint32_t kCap = 131072u;
    uint8_t *air = stage_alloc_buf(env, kCap);
    if (!air) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "util_air_alloc_fail",
                         __func__, lib_slot, (uint32_t)kind, BS_NIB_FMT_U32, "cap", kCap);
        return BS_FORGE_ERR_NOMEM;
    }
    bs_smelter_util_cfg_t ucfg;
    p_vk_kit_spirv_util_cfg(kind, &ucfg);
    uint32_t alen = (env->shader_vt && env->shader_vt->get_util_air)
                        ? env->shader_vt->get_util_air(kind, &ucfg, air, kCap) : 0u;
    if (alen == 0u) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "util_air_emit_fail",
                         __func__, lib_slot, (uint32_t)kind, BS_NIB_FMT_U32, "cap", kCap);
    }
    uint32_t extra_lf = (kind == BS_SMELTER_UTIL_NOOP_GFX || kind == BS_SMELTER_UTIL_STANDIN_GFX)
                            ? BS_CORE_LIB_FLAG_NO_DISC_TS : 0u;
    int rc = (alen > 0u) ? emit_air_lib_flags(env, lib_slot, lib_gen, air, alen, extra_lf) : BS_FORGE_ERR_INVALID;
    stage_free_buf(env, air);
    return rc;
}

static void stage_notify_fail_slot(const p_vk_stage_runner_env_t *env, uint32_t slot_kind,
                                   uint32_t pso_slot, uint32_t pso_gen) {
    if (!env || !env->pipes || pso_slot == 0u || pso_gen == 0u) return;
    if (slot_kind == BS_CORE_SLOT_COMPUTE_PSO) {
        p_vk_kit_pipe_fail_cpso(env->pipes, pso_slot, pso_gen);
    } else if (slot_kind == BS_CORE_SLOT_PSO) {
        p_vk_kit_pipe_fail_pso(env->pipes, pso_slot, pso_gen);
    }
}

/* Returns 1 if live-game crash-guard NOOP AIR was emitted; 0 in strict/test mode (fail PSO loudly). */
static int stage_handle_compile_fail(const p_vk_stage_runner_env_t *env, const char *stage_tag,
                                     bs_smelter_util_kind_t noop_kind,
                                     uint32_t pso_slot, uint32_t pso_gen,
                                     uint32_t mod_a, uint32_t mod_b,
                                     const uint32_t *lib_slots, const uint32_t *lib_gens,
                                     uint32_t lib_count) {
    (void)stage_tag;
    uint32_t det = (((uint32_t)noop_kind & 0xFFu) << 24) | (mod_b & 0xFFFFFFu);
    if (env && env->cfg && env->cfg->strict_mode) {
        uint32_t slot_kind = (noop_kind == BS_SMELTER_UTIL_NOOP_CS)
            ? BS_CORE_SLOT_COMPUTE_PSO : BS_CORE_SLOT_PSO;
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "shader_compile_fail", __func__,
                         pso_slot, mod_a, BS_NIB_FMT_HI8_LO24, "util_modb", det);
        stage_notify_fail_slot(env, slot_kind, pso_slot, pso_gen);
        return 0;
    }
    if (env) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "noop_air_fallback", __func__,
                         pso_slot, mod_a, BS_NIB_FMT_HI8_LO24, "util_modb", det);
    }
    for (uint32_t i = 0u; i < lib_count; i++) {
        (void)emit_util_air_at(env, noop_kind, lib_slots[i], lib_gens[i]);
    }
    return 1;
}

/* ---------------- Tessellation, Mesh, Graphics & Compute Compilers ---------------- */

static void stage_hash_subpass_fusion(const vk_pipe_compile_job_t *j, uint64_t *lo, uint64_t *hi) {
    if (!j || !j->has_subpass_fusion) return;
    bs_hash128_u64(lo, hi, 0x5350465553453031ull);
    bs_hash128_bytes(lo, hi, j->subpass_color_out_slot, sizeof(j->subpass_color_out_slot));
    bs_hash128_bytes(lo, hi, j->subpass_color_in_slot, sizeof(j->subpass_color_in_slot));
}

static void stage_fill_fs_req(bs_mem_t *mem, const vk_pipe_compile_job_t *j,
                              const uint32_t *fs_words, uint32_t fs_wc, int depth_only,
                              uint32_t c0_fmt, uint32_t extra_cnt, const uint32_t *extra_fmts,
                              p_vk_kit_spirv_stage_req_t *out) {
    (void)bs_mem_zero(mem, out, sizeof(*out));
    out->words            = fs_words;
    out->word_count       = fs_wc;
    out->stage            = BS_SMELTER_STAGE_FS;
    out->spv_entry_name   = stage_ep_or_null(j->fs_entry_name);
    out->robust_flags     = j->fs_robust_flags;
    out->sample_shading   = j->sample_shading;
    out->sample_mask_kill = j->sample_mask_kill;
    out->compile_flags    = vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill);
    out->multiview        = j->multiview;
    out->argbuf_set_mask  = j->argbuf_set_mask;
    out->spec_ubo_mode    = j->fs_spec_ubo_mode;
    out->spec_count       = j->fs_spec_count;
    (void)bs_mem_copy(mem, out->specs, sizeof(out->specs), j->fs_specs, sizeof(j->fs_specs));
    out->bind_map_count   = j->bind_map_count;
    out->bind_map         = j->bind_map_count ? j->bind_map : NULL;
    fill_fs_att_classes(depth_only, c0_fmt, extra_cnt, extra_fmts, out->fs_att_class);
    out->logic_op_enable = (j->logic_op_enable && !depth_only) ? 1u : 0u;
    out->logic_op        = j->logic_op & 15u;
    vk_fill_fs_att_logic_fmts(depth_only, j->color_format, j->extra_color_count, j->extra_color_formats, out->fs_att_logic_fmt);
    if (j->has_subpass_fusion && !depth_only) {
        out->has_subpass_fusion = 1u;
        (void)bs_mem_copy(mem, out->subpass_color_out_slot, sizeof(out->subpass_color_out_slot),
                          j->subpass_color_out_slot, sizeof(out->subpass_color_out_slot));
        (void)bs_mem_copy(mem, out->subpass_color_in_slot, sizeof(out->subpass_color_in_slot),
                          j->subpass_color_in_slot, sizeof(out->subpass_color_in_slot));
    }
}

static void stage_fill_mesh_in(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *j,
                               const uint32_t *task_w, uint32_t task_wc,
                               const uint32_t *mesh_w, uint32_t mesh_wc,
                               const uint32_t *fs_w, uint32_t fs_wc, int has_fs, int depth_only,
                               p_vk_mesh_shader_compile_in_t *min) {
    (void)bs_mem_zero(env->mem, min, sizeof(*min));
    min->dair              = env->dair;
    min->task_words        = task_w; min->task_wc = task_wc;
    min->mesh_words        = mesh_w; min->mesh_wc = mesh_wc;
    min->fs_words          = has_fs ? fs_w : NULL;
    min->fs_wc             = has_fs ? fs_wc : 0u;
    min->flip_y            = j->vtx_layout.flip_y ? 1u : 0u;
    min->depth_only        = (uint32_t)depth_only;
    fill_fs_att_classes(depth_only, j->color_format, j->extra_color_count, j->extra_color_formats, min->fs_att_class);
    min->logic_op_enable   = (j->logic_op_enable && !depth_only) ? 1u : 0u;
    min->logic_op          = j->logic_op & 15u;
    vk_fill_fs_att_logic_fmts(depth_only, j->color_format, j->extra_color_count, j->extra_color_formats, min->fs_att_logic_fmt);
    if (j->has_subpass_fusion && !depth_only) {
        min->has_subpass_fusion = 1u;
        (void)bs_mem_copy(env->mem, min->subpass_color_out_slot, sizeof(min->subpass_color_out_slot),
                          j->subpass_color_out_slot, sizeof(min->subpass_color_out_slot));
        (void)bs_mem_copy(env->mem, min->subpass_color_in_slot, sizeof(min->subpass_color_in_slot),
                          j->subpass_color_in_slot, sizeof(min->subpass_color_in_slot));
    }
    min->task_spec_count   = j->task_spec_count; min->task_specs = j->task_specs;
    min->mesh_spec_count   = j->mesh_spec_count; min->mesh_specs = j->mesh_specs;
    min->fs_spec_count     = j->fs_spec_count;   min->fs_specs   = j->fs_specs;
    min->argbuf_set_mask   = j->argbuf_set_mask;
    min->bind_map_count    = j->bind_map_count;
    min->bind_map          = j->bind_map_count ? j->bind_map : NULL;
    min->task_spv_entry    = stage_ep_or_null(j->task_entry_name); min->task_robust_flags = j->task_robust_flags;
    min->mesh_spv_entry    = stage_ep_or_null(j->mesh_entry_name); min->mesh_robust_flags = j->mesh_robust_flags;
    min->fs_spv_entry      = stage_ep_or_null(j->fs_entry_name);   min->fs_robust_flags   = j->fs_robust_flags;
    min->sample_shading    = j->sample_shading;                    min->sample_mask_kill  = j->sample_mask_kill;
    min->fs_compile_flags  = vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill);
    min->multiview         = j->multiview;
    min->poly_point        = j->poly_point ? 1u : 0u;
}

static void stage_hash_tess_key(const vk_pipe_compile_job_t *j, const p_vk_kit_spirv_tess_req_t *treq,
                                int depth_only, int has_fs,
                                const uint32_t *vs_w, uint32_t vs_wc,
                                const uint32_t *tcs_w, uint32_t tcs_wc,
                                const uint32_t *tes_w, uint32_t tes_wc,
                                const uint32_t *gs_w, uint32_t gs_wc,
                                const uint32_t *fs_w, uint32_t fs_wc,
                                uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t klo = BS_HASH_FNV64_SEED, khi = 0x9e3779b97f4a7c15ull;
    bs_hash128_u64(&klo, &khi, 0x5445535300000008ull);
    bs_hash128_u64(&klo, &khi, ((uint64_t)treq->patch_control_points << 32) |
                               ((uint64_t)treq->disable_rasterization << 24) |
                               ((uint64_t)treq->tess_domain_origin << 16) | ((uint64_t)depth_only << 8) | (uint64_t)has_fs);
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->argbuf_set_mask << 32) | (uint64_t)(depth_only ? 0u : j->color_format));
    if (!depth_only && j->extra_color_count > 0u) {
        bs_hash128_u64(&klo, &khi, j->extra_color_count);
        bs_hash128_bytes(&klo, &khi, j->extra_color_formats, j->extra_color_count * sizeof(uint32_t));
    }
    if (j->bind_map_count > 0u) {
        bs_hash128_u64(&klo, &khi, j->bind_map_count);
        bs_hash128_bytes(&klo, &khi, j->bind_map, j->bind_map_count * sizeof(j->bind_map[0]));
    }
    if (j->vk_vtx.attr_count > 0u) bs_hash128_bytes(&klo, &khi, &j->vk_vtx, sizeof(j->vk_vtx));
    bs_hash128_u64(&klo, &khi, j->vs_spec_count);
    if (j->vs_spec_count > 0u)  bs_hash128_bytes(&klo, &khi, j->vs_specs,  j->vs_spec_count  * sizeof(j->vs_specs[0]));
    bs_hash128_u64(&klo, &khi, j->tcs_spec_count);
    if (j->tcs_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->tcs_specs, j->tcs_spec_count * sizeof(j->tcs_specs[0]));
    bs_hash128_u64(&klo, &khi, j->tes_spec_count);
    if (j->tes_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->tes_specs, j->tes_spec_count * sizeof(j->tes_specs[0]));
    bs_hash128_u64(&klo, &khi, (gs_w && gs_wc > 0u) ? j->gs_spec_count : 0u);
    if (gs_w && gs_wc > 0u && j->gs_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->gs_specs, j->gs_spec_count * sizeof(j->gs_specs[0]));
    bs_hash128_u64(&klo, &khi, j->fs_spec_count);
    if (j->fs_spec_count > 0u)  bs_hash128_bytes(&klo, &khi, j->fs_specs,  j->fs_spec_count  * sizeof(j->fs_specs[0]));
    stage_hash_ep(&klo, &khi, j->vs_entry_name);
    stage_hash_ep(&klo, &khi, j->tcs_entry_name);
    stage_hash_ep(&klo, &khi, j->tes_entry_name);
    if (gs_w && gs_wc > 0u) stage_hash_ep(&klo, &khi, j->gs_entry_name);
    if (has_fs) stage_hash_ep(&klo, &khi, j->fs_entry_name);
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->vs_robust_flags) | ((uint64_t)j->tcs_robust_flags << 8) |
                               ((uint64_t)j->tes_robust_flags << 16) | ((uint64_t)j->fs_robust_flags << 24) |
                               ((uint64_t)j->gs_robust_flags << 32) | ((uint64_t)j->sample_shading << 40) |
                               ((uint64_t)j->multiview << 48) | ((uint64_t)j->poly_point << 49) |
                               ((uint64_t)(j->rasterization_stream & 7u) << 52));
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->sample_mask_kill) |
                               ((uint64_t)vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill) << 32));
    bs_hash128_u64(&klo, &khi, vk_pack_fs_logic_key(j->logic_op_enable, j->logic_op, depth_only, j->color_format, j->extra_color_count, j->extra_color_formats));
    stage_hash_subpass_fusion(j, &klo, &khi);
    bs_hash128_u64(&klo, &khi, vs_wc);  bs_hash128_bytes(&klo, &khi, vs_w, vs_wc * 4u);
    bs_hash128_u64(&klo, &khi, tcs_wc); if (tcs_w && tcs_wc > 0u) bs_hash128_bytes(&klo, &khi, tcs_w, tcs_wc * 4u);
    bs_hash128_u64(&klo, &khi, tes_wc); bs_hash128_bytes(&klo, &khi, tes_w, tes_wc * 4u);
    bs_hash128_u64(&klo, &khi, (gs_w && gs_wc > 0u) ? gs_wc : 0u);
    if (gs_w && gs_wc > 0u) bs_hash128_bytes(&klo, &khi, gs_w, gs_wc * 4u);
    bs_hash128_u64(&klo, &khi, has_fs ? fs_wc : 0u);
    if (has_fs) bs_hash128_bytes(&klo, &khi, fs_w, fs_wc * 4u);
    *out_lo = klo; *out_hi = khi;
}

typedef struct stage_om_meta {
    uint32_t payload_bytes;
    uint32_t max_obj_threads;
    uint32_t max_mesh_threads;
    uint32_t max_mesh_grid_tgs;
    uint32_t obj_air_len;
    uint32_t mesh_air_len;
} stage_om_meta_t;

static void stage_install_obj_mesh_pso(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *j,
                                       const char *stage_tag, uint32_t fail_mod_b,
                                       int ok, int depth_only, int has_fs, uint16_t cm,
                                       const stage_om_meta_t *om,
                                       const uint8_t *obj_air, const uint8_t *mesh_air,
                                       const uint8_t *fs_air, uint32_t fs_air_len) {
    bs_core_mesh_pso_desc_t mpso = {0};
    mpso.slot          = j->pso_slot;
    mpso.gen           = j->pso_gen;
    mpso.obj_lib_slot  = j->vs_lib_slot;
    mpso.obj_lib_gen   = j->vs_lib_gen;
    mpso.mesh_lib_slot = j->mesh_lib_slot;
    mpso.mesh_lib_gen  = j->mesh_lib_gen;
    int use_discard = j->raster_discard ? 1 : 0;
    int use_noop_fs = (!use_discard && !has_fs) ? 1 : 0;
    mpso.raster_discard   = use_discard ? 1u : 0u;
    mpso.pso_flags        = j->pso_flags;
    mpso.draw_id_buf_slot = (j->pso_flags & BS_CORE_PSO_FLAG_USES_DRAW_ID) ? VK_MTL_DRAW_ID_BUF_IDX : 0u;
    if (use_discard) {
        mpso.fs_lib_slot = 0u;
        mpso.fs_lib_gen  = 0u;
    } else if (has_fs) {
        mpso.fs_lib_slot = j->fs_lib_slot;
        mpso.fs_lib_gen  = j->fs_lib_gen;
        snprintf(mpso.fs_entry, sizeof(mpso.fs_entry), "%s", "fs_vk");
    } else {
        mpso.fs_lib_slot = VK_INT_MESH_STANDIN_LIB_SLOT;
        mpso.fs_lib_gen  = 1u;
        snprintf(mpso.fs_entry, sizeof(mpso.fs_entry), "%s", "fs_standin");
    }
    snprintf(mpso.obj_entry,  sizeof(mpso.obj_entry),  "%s", "obj_vk");
    snprintf(mpso.mesh_entry, sizeof(mpso.mesh_entry), "%s", "mesh_vk");
    mpso.payload_bytes     = ok ? om->payload_bytes     : 64u;
    mpso.max_obj_threads   = ok ? om->max_obj_threads   : 32u;
    mpso.max_mesh_threads  = ok ? om->max_mesh_threads  : 32u;
    mpso.max_mesh_grid_tgs = ok ? om->max_mesh_grid_tgs : 64u;
    mpso.color_format      = (depth_only || use_discard) ? 0u : (j->color_format ? j->color_format : BS_CORE_FMT_BGRA8_UNORM);
    mpso.sample_count      = j->sample_count ? j->sample_count : 1u;
    mpso.blend_enable      = (depth_only || use_discard || use_noop_fs) ? 0u : j->blend_enable;
    mpso.blend_factors     = (depth_only || use_discard || use_noop_fs) ? 0u : j->blend_factors;
    mpso.color_write_mask  = (depth_only || use_discard) ? 0u : (use_noop_fs ? 0x10u : j->color_write_mask);
    if (!depth_only && !use_discard && j->extra_color_count > 0u) {
        mpso.extra_color_count = j->extra_color_count;
        (void)bs_mem_copy(env->mem, mpso.extra_color_formats, sizeof(mpso.extra_color_formats),
                          j->extra_color_formats, sizeof(mpso.extra_color_formats));
        if (use_noop_fs) {
            for (uint32_t ei = 0u; ei < j->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
                mpso.extra_write_mask[ei] = 0x10u;
            }
        } else {
            (void)bs_mem_copy(env->mem, mpso.extra_blend_enable,  sizeof(mpso.extra_blend_enable),
                              j->extra_blend_enable,  sizeof(mpso.extra_blend_enable));
            (void)bs_mem_copy(env->mem, mpso.extra_blend_factors, sizeof(mpso.extra_blend_factors),
                              j->extra_blend_factors, sizeof(mpso.extra_blend_factors));
            (void)bs_mem_copy(env->mem, mpso.extra_write_mask,    sizeof(mpso.extra_write_mask),
                              j->extra_write_mask,    sizeof(mpso.extra_write_mask));
        }
    }
    if (ok && has_fs && !use_discard) {
        mpso.pso_flags |= vk_unpack_fs_tbdr_pso_flags(cm);
        if (!depth_only && (cm & VK_FSCM_VALID_BIT)) {
            if (!(cm & 1u)) mpso.color_write_mask = 0x10u;
            for (uint32_t ei = 0u; ei < mpso.extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
                if (!(cm & (uint16_t)(1u << (ei + 1u)))) mpso.extra_write_mask[ei] = 0x10u;
            }
        }
    }
    int install_pso = ok;
    if (ok) {
        p_vk_stage_runner_emit_air_lib(env, j->vs_lib_slot,   j->vs_lib_gen,   obj_air,  om->obj_air_len);
        p_vk_stage_runner_emit_air_lib(env, j->mesh_lib_slot, j->mesh_lib_gen, mesh_air, om->mesh_air_len);
        if (has_fs) p_vk_stage_runner_emit_air_lib(env, j->fs_lib_slot, j->fs_lib_gen, fs_air, fs_air_len);
    } else {
        uint32_t ls[3] = { j->vs_lib_slot, j->mesh_lib_slot, j->fs_lib_slot };
        uint32_t lg[3] = { j->vs_lib_gen,  j->mesh_lib_gen,  j->fs_lib_gen };
        install_pso = stage_handle_compile_fail(env, stage_tag, BS_SMELTER_UTIL_NOOP_TESS, j->pso_slot, j->pso_gen,
                                                j->vs_mod_id, fail_mod_b, ls, lg, has_fs ? 3u : 2u);
    }
    if (install_pso) hal_install_mesh_pso(env, &mpso);
}

static int stage_om_cache_lookup(const p_vk_stage_runner_env_t *env, uint8_t kind,
                                 uint64_t klo, uint64_t khi, int has_fs,
                                 uint8_t *pack_buf, uint32_t pack_cap, uint32_t air_cap,
                                 uint8_t *obj_air, uint8_t *mesh_air, uint8_t *fs_air,
                                 stage_om_meta_t *out_om, uint32_t *out_fs_len, uint16_t *out_cm) {
    p_vk_disk_cache_entry_meta_t ce = {0};
    if (!pack_buf || !p_vk_disk_cache_lookup(env->pcache, kind, klo, khi, &ce, pack_buf, pack_cap,
                                           has_fs ? fs_air : NULL, has_fs ? air_cap : 0u)) {
        return 0;
    }
    if (ce.len0 < sizeof(stage_om_meta_t)) return 0;
    stage_om_meta_t th = {0};
    (void)bs_mem_copy(env->mem, &th, sizeof(th), pack_buf, sizeof(th));
    if (th.obj_air_len > air_cap || th.mesh_air_len > air_cap ||
        sizeof(th) + (size_t)th.obj_air_len + (size_t)th.mesh_air_len > (size_t)ce.len0 ||
        (has_fs && ce.len1 > air_cap)) {
        return 0;
    }
    *out_om = th;
    (void)bs_mem_copy(env->mem, obj_air,  air_cap, pack_buf + sizeof(th),                  th.obj_air_len);
    (void)bs_mem_copy(env->mem, mesh_air, air_cap, pack_buf + sizeof(th) + th.obj_air_len, th.mesh_air_len);
    if (has_fs) *out_fs_len = ce.len1;
    *out_cm = ce.fs_cm ? ce.fs_cm : 0x100u;
    return 1;
}

static void stage_om_cache_store(const p_vk_stage_runner_env_t *env, uint8_t kind,
                                 uint64_t klo, uint64_t khi, int has_fs, uint16_t cm,
                                 uint8_t *pack_buf, uint32_t pack_cap, const stage_om_meta_t *om,
                                 const uint8_t *obj_air, const uint8_t *mesh_air,
                                 const uint8_t *fs_air, uint32_t fs_air_len) {
    if (!pack_buf || sizeof(*om) + (size_t)om->obj_air_len + (size_t)om->mesh_air_len > (size_t)pack_cap) return;
    (void)bs_mem_copy(env->mem, pack_buf, pack_cap, om, sizeof(*om));
    (void)bs_mem_copy(env->mem, pack_buf + sizeof(*om), pack_cap - (uint32_t)sizeof(*om), obj_air, om->obj_air_len);
    (void)bs_mem_copy(env->mem, pack_buf + sizeof(*om) + om->obj_air_len,
                      pack_cap - (uint32_t)sizeof(*om) - om->obj_air_len, mesh_air, om->mesh_air_len);
    uint32_t pack_len = (uint32_t)(sizeof(*om) + om->obj_air_len + om->mesh_air_len);
    uint8_t fl = (uint8_t)(1u | 4u | (has_fs ? (2u | 8u) : 0u));
    p_vk_disk_cache_store(env->pcache, kind, klo, khi, bs_hash_combine64(klo, khi), fl, 40u, 40u, cm, NULL,
                        pack_buf, pack_len, has_fs ? fs_air : NULL, has_fs ? fs_air_len : 0u);
}

static void stage_fill_tess_req(bs_mem_t *mem, const vk_pipe_compile_job_t *j,
                                const uint32_t *vs_words, uint32_t vs_wc,
                                const uint32_t *tcs_words, uint32_t tcs_wc,
                                const uint32_t *tes_words, uint32_t tes_wc,
                                const uint32_t *gs_words, uint32_t gs_wc,
                                p_vk_kit_spirv_tess_req_t *treq) {
    (void)bs_mem_zero(mem, treq, sizeof(*treq));
    treq->vs_words             = vs_words;  treq->vs_word_count  = vs_wc;
    treq->tcs_words            = tcs_words; treq->tcs_word_count = tcs_wc;
    treq->tes_words            = tes_words; treq->tes_word_count = tes_wc;
    treq->gs_words             = gs_words;  treq->gs_word_count  = gs_wc;
    treq->patch_control_points  = j->patch_control_points ? j->patch_control_points : 3u;
    treq->tess_domain_origin    = j->tess_domain_origin;
    treq->disable_rasterization = j->raster_discard ? 1u : 0u;
    treq->poly_point            = j->poly_point ? 1u : 0u;
    treq->vs_spec_count        = j->vs_spec_count;
    treq->tcs_spec_count       = j->tcs_spec_count;
    treq->tes_spec_count       = j->tes_spec_count;
    treq->gs_spec_count        = (gs_words && gs_wc > 0u) ? j->gs_spec_count : 0u;
    (void)bs_mem_copy(mem, treq->vs_specs,  sizeof(treq->vs_specs),  j->vs_specs,  sizeof(treq->vs_specs));
    (void)bs_mem_copy(mem, treq->tcs_specs, sizeof(treq->tcs_specs), j->tcs_specs, sizeof(treq->tcs_specs));
    (void)bs_mem_copy(mem, treq->tes_specs, sizeof(treq->tes_specs), j->tes_specs, sizeof(treq->tes_specs));
    if (gs_words && gs_wc > 0u) (void)bs_mem_copy(mem, treq->gs_specs, sizeof(treq->gs_specs), j->gs_specs, sizeof(treq->gs_specs));
    treq->pull_vtx             = (j->vk_vtx.attr_count > 0u) ? &j->vk_vtx : NULL;
    treq->bind_map_count       = j->bind_map_count;
    treq->bind_map             = j->bind_map_count ? j->bind_map : NULL;
    treq->argbuf_set_mask      = j->argbuf_set_mask;
    treq->vs_spv_entry         = stage_ep_or_null(j->vs_entry_name);  treq->vs_robust_flags  = j->vs_robust_flags;
    treq->tcs_spv_entry        = stage_ep_or_null(j->tcs_entry_name); treq->tcs_robust_flags = j->tcs_robust_flags;
    treq->tes_spv_entry        = stage_ep_or_null(j->tes_entry_name); treq->tes_robust_flags = j->tes_robust_flags;
    treq->gs_spv_entry         = stage_ep_or_null(j->gs_entry_name);  treq->gs_robust_flags  = j->gs_robust_flags;
    treq->multiview            = j->multiview;
    treq->rasterization_stream = j->rasterization_stream;
}

void p_vk_stage_runner_run_tess_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                                const uint32_t *vs_words, uint32_t vs_wc,
                                const uint32_t *tcs_words, uint32_t tcs_wc,
                                const uint32_t *tes_words, uint32_t tes_wc,
                                const uint32_t *gs_words, uint32_t gs_wc,
                                const uint32_t *fs_words, uint32_t fs_wc) {
    if (!env || !jp || !env->dair || !vs_words || vs_wc == 0u || !tes_words || tes_wc == 0u) return;
    vk_pipe_compile_job_t j;
    (void)bs_mem_copy(env->mem, &j, sizeof(j), jp, sizeof(j));
    int depth_only = (j.color_format == 0xFFFFFFFFu && j.extra_color_count == 0u) ? 1 : 0;
    int has_fs = p_vk_stage_runner_resolve_fs(fs_words, fs_wc, 0ull, depth_only,
                                              j.sample_mask_kill, j.raster_discard ? 1 : 0,
                                              &fs_words, &fs_wc, NULL);

    const uint32_t kAirCap = 1024u * 1024u;
    const uint32_t kPackCap = (uint32_t)sizeof(stage_om_meta_t) + kAirCap * 2u;
    uint8_t *obj_air  = stage_alloc_buf(env, kAirCap);
    uint8_t *mesh_air = stage_alloc_buf(env, kAirCap);
    uint8_t *fs_air   = has_fs ? stage_alloc_buf(env, kAirCap) : NULL;
    if (!obj_air || !mesh_air || (has_fs && !fs_air)) {
        stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
        return;
    }

    p_vk_kit_spirv_tess_req_t treq;
    stage_fill_tess_req(env->mem, &j, vs_words, vs_wc, tcs_words, tcs_wc, tes_words, tes_wc, gs_words, gs_wc, &treq);

    uint64_t klo = 0ull, khi = 0ull;
    stage_hash_tess_key(&j, &treq, depth_only, has_fs, vs_words, vs_wc, tcs_words, tcs_wc,
                        tes_words, tes_wc, gs_words, gs_wc, fs_words, fs_wc, &klo, &khi);

    stage_om_meta_t om = {0};
    uint32_t fs_air_len = 0u;
    uint16_t cm = 0x100u;
    uint8_t *pack_buf = stage_alloc_buf(env, kPackCap);
    int ir_hit = stage_om_cache_lookup(env, 2u, klo, khi, has_fs, pack_buf, kPackCap, kAirCap,
                                       obj_air, mesh_air, fs_air, &om, &fs_air_len, &cm);
    int ok = ir_hit;
    if (ir_hit && stage_wants_bundles(env)) {
        stage_capture_bundle_tess(env, &treq, 0);
        if (has_fs) {
            p_vk_kit_spirv_stage_req_t freq;
            stage_fill_fs_req(env->mem, &j, fs_words, fs_wc, depth_only,
                              j.color_format, j.extra_color_count, j.extra_color_formats, &freq);
            stage_capture_bundle_stage(env, &freq, 0);
        }
    }
    if (!ir_hit) {
        p_vk_kit_spirv_stage_req_t freq;
        bs_smelter_artifact_t fart = {0};
        if (has_fs) {
            stage_fill_fs_req(env->mem, &j, fs_words, fs_wc, depth_only,
                              j.color_format, j.extra_color_count, j.extra_color_formats, &freq);
            freq.spec_ubo_mode = 0u;
            treq.fs_req     = &freq;
            treq.out_fs_air = fs_air;
            treq.fs_air_cap = kAirCap;
            treq.out_fs_art = &fart;
        }
        p_vk_kit_spirv_tess_artifact_t tart = {0};
        ok = (p_vk_kit_spirv_compile_tess_air(env->dair, &treq, obj_air, kAirCap, mesh_air, kAirCap, &tart) == BS_SMELTER_OK &&
              tart.obj_air_len > 0u && tart.mesh_air_len > 0u && (!has_fs || fart.byte_len > 0u)) ? 1 : 0;
        stage_capture_bundle_tess(env, &treq, ok ? 0 : 1);
        if (has_fs) {
            stage_capture_bundle_stage(env, &freq, ok ? 0 : 1);
            if (ok) {
                fs_air_len = fart.byte_len;
                cm         = vk_pack_fs_cm(fart.color_out_mask, fart.fs_tbdr_flags);
            }
        }
        if (ok) {
            om = (stage_om_meta_t){
                tart.payload_bytes, tart.max_obj_threads, tart.max_mesh_threads,
                tart.max_mesh_grid_tgs, tart.obj_air_len, tart.mesh_air_len
            };
            stage_om_cache_store(env, 2u, klo, khi, has_fs, cm, pack_buf, kPackCap, &om,
                                 obj_air, mesh_air, fs_air, fs_air_len);
        }
    }
    stage_free_buf(env, pack_buf);
    if (!j.cache_only && !__atomic_load_n(env->stop_flag, __ATOMIC_ACQUIRE)) {
        stage_install_obj_mesh_pso(env, &j, "TESS", j.tes_mod_id, ok, depth_only, has_fs, cm,
                                   &om, obj_air, mesh_air, fs_air, fs_air_len);
    }
    stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
}

static void stage_hash_gs_key(const vk_pipe_compile_job_t *j, int depth_only, int has_fs,
                              const uint32_t *vs_w, uint32_t vs_wc,
                              const uint32_t *gs_w, uint32_t gs_wc,
                              const uint32_t *fs_w, uint32_t fs_wc,
                              uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t klo = BS_HASH_FNV64_SEED, khi = 0x9e3779b97f4a7c15ull;
    bs_hash128_u64(&klo, &khi, 0x47454f4d00000001ull);
    bs_hash128_u64(&klo, &khi, ((uint64_t)(j->rasterization_stream & 7u) << 28) |
                               ((uint64_t)j->poly_point << 24) | ((uint64_t)j->synth_vs_topo << 20) |
                               ((uint64_t)j->synth_vs_mode << 16) | ((uint64_t)depth_only << 8) | (uint64_t)has_fs);
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->argbuf_set_mask << 32) | (uint64_t)(depth_only ? 0u : j->color_format));
    if (!depth_only && j->extra_color_count > 0u) {
        bs_hash128_u64(&klo, &khi, j->extra_color_count);
        bs_hash128_bytes(&klo, &khi, j->extra_color_formats, j->extra_color_count * sizeof(uint32_t));
    }
    if (j->bind_map_count > 0u) {
        bs_hash128_u64(&klo, &khi, j->bind_map_count);
        bs_hash128_bytes(&klo, &khi, j->bind_map, j->bind_map_count * sizeof(j->bind_map[0]));
    }
    if (j->vk_vtx.attr_count > 0u) bs_hash128_bytes(&klo, &khi, &j->vk_vtx, sizeof(j->vk_vtx));
    bs_hash128_u64(&klo, &khi, j->vs_spec_count);
    if (j->vs_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->vs_specs, j->vs_spec_count * sizeof(j->vs_specs[0]));
    bs_hash128_u64(&klo, &khi, j->gs_spec_count);
    if (j->gs_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->gs_specs, j->gs_spec_count * sizeof(j->gs_specs[0]));
    bs_hash128_u64(&klo, &khi, j->fs_spec_count);
    if (j->fs_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->fs_specs, j->fs_spec_count * sizeof(j->fs_specs[0]));
    stage_hash_ep(&klo, &khi, j->vs_entry_name);
    stage_hash_ep(&klo, &khi, j->gs_entry_name);
    if (has_fs) stage_hash_ep(&klo, &khi, j->fs_entry_name);
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->vs_robust_flags) | ((uint64_t)j->gs_robust_flags << 8) |
                               ((uint64_t)j->fs_robust_flags << 16) | ((uint64_t)j->sample_shading << 24) |
                               ((uint64_t)vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill) << 28) |
                               ((uint64_t)j->multiview << 32) | ((uint64_t)j->sample_mask_kill << 33));
    bs_hash128_u64(&klo, &khi, vk_pack_fs_logic_key(j->logic_op_enable, j->logic_op, depth_only, j->color_format, j->extra_color_count, j->extra_color_formats));
    stage_hash_subpass_fusion(j, &klo, &khi);
    bs_hash128_u64(&klo, &khi, vs_wc); bs_hash128_bytes(&klo, &khi, vs_w, vs_wc * 4u);
    bs_hash128_u64(&klo, &khi, gs_w ? gs_wc : 0u);
    if (gs_w && gs_wc > 0u) bs_hash128_bytes(&klo, &khi, gs_w, gs_wc * 4u);
    bs_hash128_u64(&klo, &khi, has_fs ? fs_wc : 0u);
    if (has_fs) bs_hash128_bytes(&klo, &khi, fs_w, fs_wc * 4u);
    *out_lo = klo; *out_hi = khi;
}

static void stage_fill_gs_req(bs_mem_t *mem, const vk_pipe_compile_job_t *j,
                              const uint32_t *vs_words, uint32_t vs_wc,
                              const uint32_t *gs_words, uint32_t gs_wc,
                              p_vk_kit_spirv_gs_req_t *greq) {
    (void)bs_mem_zero(mem, greq, sizeof(*greq));
    greq->vs_words        = vs_words; greq->vs_word_count  = vs_wc;
    greq->gs_words        = gs_words; greq->gs_word_count  = gs_wc;
    greq->flip_y          = 1u;
    greq->synth_vs_mode   = j->synth_vs_mode;
    greq->synth_vs_topo   = j->synth_vs_topo;
    greq->poly_point      = j->poly_point ? 1u : 0u;
    greq->vs_spec_count   = j->vs_spec_count;
    greq->gs_spec_count   = j->gs_spec_count;
    (void)bs_mem_copy(mem, greq->vs_specs, sizeof(greq->vs_specs), j->vs_specs, sizeof(greq->vs_specs));
    (void)bs_mem_copy(mem, greq->gs_specs, sizeof(greq->gs_specs), j->gs_specs, sizeof(greq->gs_specs));
    greq->pull_vtx        = (j->vk_vtx.attr_count > 0u) ? &j->vk_vtx : NULL;
    greq->bind_map_count  = j->bind_map_count;
    greq->bind_map        = j->bind_map_count ? j->bind_map : NULL;
    greq->argbuf_set_mask = j->argbuf_set_mask;
    greq->vs_spv_entry    = stage_ep_or_null(j->vs_entry_name); greq->vs_robust_flags = j->vs_robust_flags;
    greq->gs_spv_entry    = stage_ep_or_null(j->gs_entry_name); greq->gs_robust_flags = j->gs_robust_flags;
    greq->multiview            = j->multiview;
    greq->rasterization_stream = j->rasterization_stream;
}

void p_vk_stage_runner_run_gs_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                              const uint32_t *vs_words, uint32_t vs_wc,
                              const uint32_t *gs_words, uint32_t gs_wc,
                              const uint32_t *fs_words, uint32_t fs_wc) {
    if (!env || !jp || !env->dair || !vs_words || vs_wc == 0u ||
        (jp->synth_vs_mode == P_VK_KIT_SPIRV_SYNTH_VS_NONE && (!gs_words || gs_wc == 0u))) return;
    vk_pipe_compile_job_t j;
    (void)bs_mem_copy(env->mem, &j, sizeof(j), jp, sizeof(j));
    int depth_only = (j.color_format == 0xFFFFFFFFu && j.extra_color_count == 0u) ? 1 : 0;
    int has_fs = p_vk_stage_runner_resolve_fs(fs_words, fs_wc, 0ull, depth_only,
                                              j.sample_mask_kill, j.raster_discard ? 1 : 0,
                                              &fs_words, &fs_wc, NULL);

    const uint32_t kAirCap  = 1024u * 1024u;
    const uint32_t kPackCap = (uint32_t)sizeof(stage_om_meta_t) + kAirCap * 2u;
    uint8_t *obj_air  = stage_alloc_buf(env, kAirCap);
    uint8_t *mesh_air = stage_alloc_buf(env, kAirCap);
    uint8_t *fs_air   = has_fs ? stage_alloc_buf(env, kAirCap) : NULL;
    if (!obj_air || !mesh_air || (has_fs && !fs_air)) {
        stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
        return;
    }

    p_vk_kit_spirv_gs_req_t greq;
    stage_fill_gs_req(env->mem, &j, vs_words, vs_wc, gs_words, gs_wc, &greq);

    uint64_t klo = 0ull, khi = 0ull;
    stage_hash_gs_key(&j, depth_only, has_fs, vs_words, vs_wc, gs_words, gs_wc, fs_words, fs_wc, &klo, &khi);

    stage_om_meta_t om = {0};
    uint32_t fs_air_len = 0u;
    uint16_t cm = 0x100u;
    uint8_t *pack_buf = stage_alloc_buf(env, kPackCap);
    int ir_hit = stage_om_cache_lookup(env, 4u, klo, khi, has_fs, pack_buf, kPackCap, kAirCap,
                                       obj_air, mesh_air, fs_air, &om, &fs_air_len, &cm);
    int ok = ir_hit;
    if (ir_hit && stage_wants_bundles(env)) {
        stage_capture_bundle_gs(env, &greq, 0);
        if (has_fs) {
            p_vk_kit_spirv_stage_req_t freq;
            stage_fill_fs_req(env->mem, &j, fs_words, fs_wc, depth_only,
                              j.color_format, j.extra_color_count, j.extra_color_formats, &freq);
            stage_capture_bundle_stage(env, &freq, 0);
        }
    }
    if (!ir_hit) {
        p_vk_kit_spirv_stage_req_t freq;
        bs_smelter_artifact_t fart = {0};
        if (has_fs) {
            stage_fill_fs_req(env->mem, &j, fs_words, fs_wc, depth_only,
                              j.color_format, j.extra_color_count, j.extra_color_formats, &freq);
            freq.spec_ubo_mode = 0u;
            greq.fs_req     = &freq;
            greq.out_fs_air = fs_air;
            greq.fs_air_cap = kAirCap;
            greq.out_fs_art = &fart;
        }
        p_vk_kit_spirv_gs_artifact_t gart = {0};
        ok = (p_vk_kit_spirv_compile_gs_air(env->dair, &greq, obj_air, kAirCap, mesh_air, kAirCap, &gart) == BS_SMELTER_OK &&
              gart.obj_air_len > 0u && gart.mesh_air_len > 0u && (!has_fs || fart.byte_len > 0u)) ? 1 : 0;
        stage_capture_bundle_gs(env, &greq, ok ? 0 : 1);
        if (has_fs) {
            stage_capture_bundle_stage(env, &freq, ok ? 0 : 1);
            if (ok) {
                fs_air_len = fart.byte_len;
                cm         = vk_pack_fs_cm(fart.color_out_mask, fart.fs_tbdr_flags);
            }
        }
        if (ok) {
            om = (stage_om_meta_t){
                gart.payload_bytes, gart.max_obj_threads, gart.max_mesh_threads,
                gart.max_mesh_grid_tgs, gart.obj_air_len, gart.mesh_air_len
            };
            stage_om_cache_store(env, 4u, klo, khi, has_fs, cm, pack_buf, kPackCap, &om,
                                 obj_air, mesh_air, fs_air, fs_air_len);
        }
    }
    stage_free_buf(env, pack_buf);
    if (!j.cache_only && !__atomic_load_n(env->stop_flag, __ATOMIC_ACQUIRE)) {
        stage_install_obj_mesh_pso(env, &j, "GS", j.gs_mod_id, ok, depth_only, has_fs, cm,
                                   &om, obj_air, mesh_air, fs_air, fs_air_len);
    }
    stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
}

static void stage_capture_mesh_stage(const p_vk_stage_runner_env_t *env,
                                     const vk_pipe_compile_job_t *j,
                                     uint32_t stage, const uint32_t *words, uint32_t wc,
                                     const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_cnt,
                                     int depth_only, int is_reject) {
    if (!words || wc == 0u) return;
    p_vk_kit_spirv_stage_req_t rq;
    (void)bs_mem_zero(env->mem, &rq, sizeof(rq));
    rq.words           = words;
    rq.word_count      = wc;
    rq.stage           = stage;
    rq.flip_y          = (stage == BS_SMELTER_STAGE_MESH && j->vtx_layout.flip_y) ? 1u : 0u;
    rq.poly_point      = (stage == BS_SMELTER_STAGE_MESH && j->poly_point) ? 1u : 0u;
    rq.spec_count      = spec_cnt <= P_VK_BIND_MAX_SPECS ? spec_cnt : P_VK_BIND_MAX_SPECS;
    if (rq.spec_count) {
        (void)bs_mem_copy(env->mem, rq.specs, sizeof(rq.specs), specs, rq.spec_count * sizeof(rq.specs[0]));
    }
    rq.argbuf_set_mask = j->argbuf_set_mask;
    rq.bind_map_count  = j->bind_map_count;
    rq.bind_map        = j->bind_map_count ? j->bind_map : NULL;
    if (stage == BS_SMELTER_STAGE_FS) {
        rq.compile_flags = vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill);
        fill_fs_att_classes(depth_only, j->color_format, j->extra_color_count,
                            j->extra_color_formats, rq.fs_att_class);
        rq.logic_op_enable = (j->logic_op_enable && !depth_only) ? 1u : 0u;
        rq.logic_op        = j->logic_op & 15u;
        vk_fill_fs_att_logic_fmts(depth_only, j->color_format, j->extra_color_count, j->extra_color_formats, rq.fs_att_logic_fmt);
        if (j->has_subpass_fusion && !depth_only) {
            rq.has_subpass_fusion = 1u;
            (void)bs_mem_copy(env->mem, rq.subpass_color_out_slot, sizeof(rq.subpass_color_out_slot),
                              j->subpass_color_out_slot, sizeof(rq.subpass_color_out_slot));
            (void)bs_mem_copy(env->mem, rq.subpass_color_in_slot, sizeof(rq.subpass_color_in_slot),
                              j->subpass_color_in_slot, sizeof(rq.subpass_color_in_slot));
        }
    }
    stage_capture_bundle_stage(env, &rq, is_reject);
}

static void stage_hash_mesh_key(const vk_pipe_compile_job_t *j, int has_task, int depth_only, int has_fs,
                                const uint32_t *task_w, uint32_t task_wc,
                                const uint32_t *mesh_w, uint32_t mesh_wc,
                                const uint32_t *fs_w, uint32_t fs_wc,
                                uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t klo = BS_HASH_FNV64_SEED, khi = 0x9e3779b97f4a7c15ull;
    bs_hash128_u64(&klo, &khi, 0x4d45534800000004ull);
    bs_hash128_u64(&klo, &khi, ((uint64_t)(j->poly_point ? 1u : 0u) << 25) |
                               ((uint64_t)(j->vtx_layout.flip_y ? 1u : 0u) << 24) |
                               ((uint64_t)has_task << 16) | ((uint64_t)depth_only << 8) | (uint64_t)has_fs);
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->argbuf_set_mask << 32) | (uint64_t)(depth_only ? 0u : j->color_format));
    if (!depth_only && j->extra_color_count > 0u) {
        bs_hash128_u64(&klo, &khi, j->extra_color_count);
        bs_hash128_bytes(&klo, &khi, j->extra_color_formats, j->extra_color_count * sizeof(uint32_t));
    }
    if (j->bind_map_count > 0u) {
        bs_hash128_u64(&klo, &khi, j->bind_map_count);
        bs_hash128_bytes(&klo, &khi, j->bind_map, j->bind_map_count * sizeof(j->bind_map[0]));
    }
    bs_hash128_u64(&klo, &khi, j->task_spec_count);
    if (j->task_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->task_specs, j->task_spec_count * sizeof(j->task_specs[0]));
    bs_hash128_u64(&klo, &khi, j->mesh_spec_count);
    if (j->mesh_spec_count > 0u) bs_hash128_bytes(&klo, &khi, j->mesh_specs, j->mesh_spec_count * sizeof(j->mesh_specs[0]));
    bs_hash128_u64(&klo, &khi, j->fs_spec_count);
    if (j->fs_spec_count > 0u)   bs_hash128_bytes(&klo, &khi, j->fs_specs,   j->fs_spec_count   * sizeof(j->fs_specs[0]));
    if (has_task) stage_hash_ep(&klo, &khi, j->task_entry_name);
    stage_hash_ep(&klo, &khi, j->mesh_entry_name);
    if (has_fs) stage_hash_ep(&klo, &khi, j->fs_entry_name);
    bs_hash128_u64(&klo, &khi, ((uint64_t)j->task_robust_flags) | ((uint64_t)j->mesh_robust_flags << 8) |
                               ((uint64_t)j->fs_robust_flags << 16) | ((uint64_t)j->sample_shading << 24) |
                               ((uint64_t)vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill) << 25) |
                               ((uint64_t)j->multiview << 28) | ((uint64_t)j->sample_mask_kill << 32));
    bs_hash128_u64(&klo, &khi, vk_pack_fs_logic_key(j->logic_op_enable, j->logic_op, depth_only, j->color_format, j->extra_color_count, j->extra_color_formats));
    stage_hash_subpass_fusion(j, &klo, &khi);
    bs_hash128_u64(&klo, &khi, has_task ? task_wc : 0u);
    if (has_task) bs_hash128_bytes(&klo, &khi, task_w, task_wc * 4u);
    bs_hash128_u64(&klo, &khi, mesh_wc);
    bs_hash128_bytes(&klo, &khi, mesh_w, mesh_wc * 4u);
    bs_hash128_u64(&klo, &khi, has_fs ? fs_wc : 0u);
    if (has_fs) bs_hash128_bytes(&klo, &khi, fs_w, fs_wc * 4u);
    *out_lo = klo; *out_hi = khi;
}

static void stage_build_mesh_pso_desc(const p_vk_stage_runner_env_t *env,
                                      const vk_pipe_compile_job_t *j,
                                      const p_vk_mesh_shader_compile_out_t *mout,
                                      int has_task, int has_fs, int depth_only, int ok,
                                      bs_core_mesh_pso_desc_t *out_mpso) {
    p_vk_mesh_shader_pso_build_in_t pin = {0};
    pin.pso_slot          = j->pso_slot;      pin.pso_gen       = j->pso_gen;
    pin.obj_lib_slot      = j->vs_lib_slot;   pin.obj_lib_gen   = j->vs_lib_gen;
    pin.mesh_lib_slot     = j->mesh_lib_slot; pin.mesh_lib_gen  = j->mesh_lib_gen;
    pin.fs_lib_slot       = j->fs_lib_slot;   pin.fs_lib_gen    = j->fs_lib_gen;
    pin.has_task          = has_task;         pin.has_fs        = has_fs;
    pin.depth_only        = depth_only;       pin.compile_ok    = ok;
    pin.raster_discard    = j->raster_discard ? 1 : 0;
    pin.pso_flags         = j->pso_flags;
    pin.draw_id_buf_slot  = (j->pso_flags & BS_CORE_PSO_FLAG_USES_DRAW_ID) ? VK_MTL_DRAW_ID_BUF_IDX : 0u;
    pin.noop_fs_lib_slot  = VK_INT_MESH_STANDIN_LIB_SLOT;
    pin.noop_fs_lib_gen   = 1u;
    (void)bs_mem_copy(env->mem, pin.wg_task, sizeof(pin.wg_task), mout->wg_task, sizeof(pin.wg_task));
    (void)bs_mem_copy(env->mem, pin.wg_mesh, sizeof(pin.wg_mesh), mout->wg_mesh, sizeof(pin.wg_mesh));
    pin.fs_color_mask     = mout->fs_color_mask;
    pin.color_format      = j->color_format;
    pin.sample_count      = j->sample_count;
    pin.blend_enable      = j->blend_enable;
    pin.blend_factors     = j->blend_factors;
    pin.color_write_mask  = j->color_write_mask;
    pin.extra_color_count = j->extra_color_count;
    (void)bs_mem_copy(env->mem, pin.extra_color_formats, sizeof(pin.extra_color_formats),
                      j->extra_color_formats, sizeof(pin.extra_color_formats));
    (void)bs_mem_copy(env->mem, pin.extra_blend_enable,  sizeof(pin.extra_blend_enable),
                      j->extra_blend_enable,  sizeof(pin.extra_blend_enable));
    (void)bs_mem_copy(env->mem, pin.extra_blend_factors, sizeof(pin.extra_blend_factors),
                      j->extra_blend_factors, sizeof(pin.extra_blend_factors));
    (void)bs_mem_copy(env->mem, pin.extra_write_mask,    sizeof(pin.extra_write_mask),
                      j->extra_write_mask,    sizeof(pin.extra_write_mask));
    p_vk_mesh_shader_build_pso_pkt(&pin, out_mpso);
}

typedef struct stage_mesh_cache_hdr {
    uint32_t wg_task[3], wg_mesh[3], obj_air_len, mesh_air_len;
} stage_mesh_cache_hdr_t;

static int stage_mesh_cache_lookup(const p_vk_stage_runner_env_t *env, uint64_t klo, uint64_t khi,
                                   int has_task, int has_fs, uint32_t air_cap,
                                   uint8_t *pack_buf, uint32_t pack_cap,
                                   p_vk_mesh_shader_compile_out_t *mout) {
    p_vk_disk_cache_entry_meta_t ce = {0};
    if (!pack_buf || !p_vk_disk_cache_lookup(env->pcache, 3u, klo, khi, &ce, pack_buf, pack_cap,
                                             has_fs ? mout->fs_air : NULL, has_fs ? air_cap : 0u))
        return 0;
    if (ce.len0 < sizeof(stage_mesh_cache_hdr_t)) return 0;
    stage_mesh_cache_hdr_t mh = {0};
    (void)bs_mem_copy(env->mem, &mh, sizeof(mh), pack_buf, sizeof(mh));
    if ((has_task && mh.obj_air_len > air_cap) || mh.mesh_air_len > air_cap ||
        sizeof(mh) + (size_t)mh.obj_air_len + (size_t)mh.mesh_air_len > (size_t)ce.len0 ||
        (has_fs && ce.len1 > air_cap))
        return 0;
    (void)bs_mem_copy(env->mem, mout->wg_task, sizeof(mout->wg_task), mh.wg_task, sizeof(mh.wg_task));
    (void)bs_mem_copy(env->mem, mout->wg_mesh, sizeof(mout->wg_mesh), mh.wg_mesh, sizeof(mh.wg_mesh));
    mout->obj_air_len  = mh.obj_air_len;
    mout->mesh_air_len = mh.mesh_air_len;
    if (has_task) (void)bs_mem_copy(env->mem, mout->obj_air, air_cap, pack_buf + sizeof(mh), mh.obj_air_len);
    (void)bs_mem_copy(env->mem, mout->mesh_air, air_cap, pack_buf + sizeof(mh) + mh.obj_air_len, mh.mesh_air_len);
    if (has_fs) mout->fs_air_len = ce.len1;
    mout->fs_color_mask = ce.fs_cm ? ce.fs_cm : 0x100u;
    return 1;
}

static void stage_mesh_cache_store(const p_vk_stage_runner_env_t *env, uint64_t klo, uint64_t khi,
                                   uint64_t pipe_sig, int has_task, int has_fs,
                                   uint8_t *pack_buf, uint32_t pack_cap,
                                   const p_vk_mesh_shader_compile_out_t *mout) {
    if (!pack_buf ||
        sizeof(stage_mesh_cache_hdr_t) + (size_t)mout->obj_air_len + (size_t)mout->mesh_air_len > (size_t)pack_cap)
        return;
    stage_mesh_cache_hdr_t mh = {0};
    (void)bs_mem_copy(env->mem, mh.wg_task, sizeof(mh.wg_task), mout->wg_task, sizeof(mout->wg_task));
    (void)bs_mem_copy(env->mem, mh.wg_mesh, sizeof(mh.wg_mesh), mout->wg_mesh, sizeof(mout->wg_mesh));
    mh.obj_air_len  = mout->obj_air_len;
    mh.mesh_air_len = mout->mesh_air_len;
    (void)bs_mem_copy(env->mem, pack_buf, pack_cap, &mh, sizeof(mh));
    if (has_task && mh.obj_air_len > 0u) {
        (void)bs_mem_copy(env->mem, pack_buf + sizeof(mh),
                          pack_cap - (uint32_t)sizeof(mh), mout->obj_air, mh.obj_air_len);
    }
    (void)bs_mem_copy(env->mem, pack_buf + sizeof(mh) + mh.obj_air_len,
                      pack_cap - (uint32_t)sizeof(mh) - mh.obj_air_len, mout->mesh_air, mh.mesh_air_len);
    uint32_t pack_len = (uint32_t)(sizeof(mh) + mh.obj_air_len + mh.mesh_air_len);
    uint8_t fl = (uint8_t)(1u | 4u | (has_fs ? (2u | 8u) : 0u));
    p_vk_disk_cache_store(env->pcache, 3u, klo, khi, pipe_sig, fl, 40u, 40u,
                          mout->fs_color_mask, NULL, pack_buf, pack_len,
                          has_fs ? mout->fs_air : NULL, has_fs ? mout->fs_air_len : 0u);
}

void p_vk_stage_runner_run_mesh_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                                const uint32_t *task_words, uint32_t task_wc,
                                const uint32_t *mesh_words, uint32_t mesh_wc,
                                const uint32_t *fs_words, uint32_t fs_wc) {
    if (!env || !jp || !env->dair || !mesh_words || mesh_wc == 0u) return;
    vk_pipe_compile_job_t j;
    (void)bs_mem_copy(env->mem, &j, sizeof(j), jp, sizeof(j));
    int has_task   = (task_words != NULL && task_wc > 0u);
    int depth_only = (j.color_format == 0xFFFFFFFFu && j.extra_color_count == 0u) ? 1 : 0;
    int has_fs = p_vk_stage_runner_resolve_fs(fs_words, fs_wc, 0ull, depth_only,
                                              j.sample_mask_kill, j.raster_discard ? 1 : 0,
                                              &fs_words, &fs_wc, NULL);

    const uint32_t kAirCap = 1024u * 1024u;
    uint8_t *obj_air  = has_task ? stage_alloc_buf(env, kAirCap) : NULL;
    uint8_t *mesh_air = stage_alloc_buf(env, kAirCap);
    uint8_t *fs_air   = has_fs ? stage_alloc_buf(env, kAirCap) : NULL;
    if ((has_task && !obj_air) || !mesh_air || (has_fs && !fs_air)) {
        stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
        return;
    }

    uint64_t klo = 0ull, khi = 0ull;
    stage_hash_mesh_key(&j, has_task, depth_only, has_fs, task_words, task_wc,
                        mesh_words, mesh_wc, fs_words, fs_wc, &klo, &khi);

    p_vk_mesh_shader_compile_out_t mout = {0};
    mout.obj_air       = obj_air;  mout.obj_air_cap  = has_task ? kAirCap : 0u;
    mout.mesh_air      = mesh_air; mout.mesh_air_cap = kAirCap;
    mout.fs_air        = fs_air;   mout.fs_air_cap   = has_fs ? kAirCap : 0u;
    mout.fs_color_mask = 0x100u;

    uint64_t pipe_sig = bs_hash_combine64(klo, khi);
    const uint32_t kPackCap = (uint32_t)sizeof(stage_mesh_cache_hdr_t) + kAirCap * (has_task ? 2u : 1u);
    uint8_t *pack_buf = stage_alloc_buf(env, kPackCap);
    int ok = stage_mesh_cache_lookup(env, klo, khi, has_task, has_fs, kAirCap, pack_buf, kPackCap, &mout);
    if (!ok) {
        p_vk_mesh_shader_compile_in_t min;
        stage_fill_mesh_in(env, &j, task_words, task_wc, mesh_words, mesh_wc,
                           fs_words, fs_wc, has_fs, depth_only, &min);
        ok = p_vk_mesh_shader_compile_stages(&min, &mout);
        if (ok) stage_mesh_cache_store(env, klo, khi, pipe_sig, has_task, has_fs, pack_buf, kPackCap, &mout);
    }
    if (ok && (mout.fs_color_mask & VK_FSCM_MESH_OVF_BIT) != 0u && env->mesh_ovf_used) {
        __atomic_store_n(env->mesh_ovf_used, 1u, __ATOMIC_RELEASE);
    }
    stage_free_buf(env, pack_buf);

    if (j.cache_only || __atomic_load_n(env->stop_flag, __ATOMIC_ACQUIRE)) {
        stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
        return;
    }

    bs_core_mesh_pso_desc_t mpso;
    stage_build_mesh_pso_desc(env, &j, &mout, has_task, has_fs, depth_only, ok, &mpso);

    int install_pso = ok;
    if (ok) {
        if (stage_wants_bundles(env)) {
            if (has_task) stage_capture_mesh_stage(env, &j, BS_SMELTER_STAGE_TASK, task_words, task_wc, j.task_specs, j.task_spec_count, depth_only, 0);
            stage_capture_mesh_stage(env, &j, BS_SMELTER_STAGE_MESH, mesh_words, mesh_wc, j.mesh_specs, j.mesh_spec_count, depth_only, 0);
            if (has_fs)   stage_capture_mesh_stage(env, &j, BS_SMELTER_STAGE_FS,   fs_words,   fs_wc,   j.fs_specs,   j.fs_spec_count,   depth_only, 0);
        }
        if (has_task) p_vk_stage_runner_emit_air_lib(env, j.vs_lib_slot, j.vs_lib_gen, obj_air, mout.obj_air_len);
        p_vk_stage_runner_emit_air_lib(env, j.mesh_lib_slot, j.mesh_lib_gen, mesh_air, mout.mesh_air_len);
        if (has_fs)   p_vk_stage_runner_emit_air_lib(env, j.fs_lib_slot, j.fs_lib_gen, fs_air, mout.fs_air_len);
    } else {
        if (has_task && mout.obj_air_len == 0u) stage_capture_mesh_stage(env, &j, BS_SMELTER_STAGE_TASK, task_words, task_wc, j.task_specs, j.task_spec_count, depth_only, 1);
        if (mout.mesh_air_len == 0u)            stage_capture_mesh_stage(env, &j, BS_SMELTER_STAGE_MESH, mesh_words, mesh_wc, j.mesh_specs, j.mesh_spec_count, depth_only, 1);
        if (has_fs && mout.fs_air_len == 0u)    stage_capture_mesh_stage(env, &j, BS_SMELTER_STAGE_FS, fs_words, fs_wc, j.fs_specs, j.fs_spec_count, depth_only, 1);
        uint32_t ls[3], lg[3], lc = 0u;
        if (has_task) { ls[lc] = j.vs_lib_slot; lg[lc++] = j.vs_lib_gen; }
        ls[lc] = j.mesh_lib_slot; lg[lc++] = j.mesh_lib_gen;
        if (has_fs)   { ls[lc] = j.fs_lib_slot; lg[lc++] = j.fs_lib_gen; }
        install_pso = stage_handle_compile_fail(env, "MESH", BS_SMELTER_UTIL_NOOP_MESH, j.pso_slot, j.pso_gen,
                                                j.mesh_mod_id, j.fs_mod_id, ls, lg, lc);
    }
    stage_free_buf(env, obj_air); stage_free_buf(env, mesh_air); stage_free_buf(env, fs_air);
    if (install_pso) hal_install_mesh_pso(env, &mpso);
}

static void stage_apply_fs_color_mask(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *j,
                                      int depth_only, int has_fs, bs_core_pso_desc_t *pso) {
    uint32_t tbdr_fl = 0u;
    if (has_fs && !j->raster_discard && j->fs_lib_slot < VK_INT_LIB_CAP) {
        uint16_t cm = stage_get_fs_cm(env, j->fs_lib_slot);
        tbdr_fl = vk_unpack_fs_tbdr_pso_flags(cm);
        if (!depth_only && (cm & VK_FSCM_VALID_BIT)) {
            if (!(cm & 1u)) pso->color_write_mask = 0x10u;
            for (uint32_t ei = 0u; ei < pso->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
                if (!(cm & (uint16_t)(1u << (ei + 1u)))) pso->extra_write_mask[ei] = 0x10u;
            }
        }
    }
    pso->fs_lib_slot = (has_fs && !j->raster_discard) ? j->fs_lib_slot : 0u;
    pso->fs_lib_gen  = (has_fs && !j->raster_discard) ? j->fs_lib_gen  : 0u;
    pso->pso_flags  |= j->pso_flags | tbdr_fl;
    if ((pso->pso_flags & BS_CORE_PSO_FLAG_USES_DRAW_ID) != 0u) {
        pso->draw_id_buf_slot = VK_MTL_DRAW_ID_BUF_IDX;
    }
    if (j->raster_discard) {
        pso->pso_flags |= BS_CORE_PSO_FLAG_RASTER_DISCARD;
        pso->fs_entry[0] = '\0';
    }
}

static void stage_install_comp_pso(const p_vk_stage_runner_env_t *env, const vk_comp_compile_job_t *j,
                                   const uint32_t *cs_words, uint32_t cs_wc) {
    bs_core_compute_pso_desc_t cpso = {0};
    cpso.slot     = j->pso_slot;
    cpso.gen      = j->pso_gen;
    cpso.lib_slot = j->lib_slot;
    cpso.lib_gen  = j->lib_gen;
    snprintf(cpso.cs_entry, sizeof(cpso.cs_entry), "%s", "cs_vk");
    uint32_t wg[3] = { 0u, 0u, 0u };
    stage_get_cs_wg(env, j->pso_slot, wg);
    if (wg[0] > 0u && wg[1] > 0u && wg[2] > 0u && (uint64_t)wg[0] * (uint64_t)wg[1] * (uint64_t)wg[2] <= 1024ull) {
        cpso.wg_x = wg[0]; cpso.wg_y = wg[1]; cpso.wg_z = wg[2];
    }
    if (env->pipes &&
        (env->core_caps_flags & BS_CORE_CAP_SPEC_CONST) != 0u &&
        j->spec_count > 0u && !j->spec_ubo_mode && cs_words && cs_wc > 0u) {
        bs_core_spec_const_t hw_specs[P_VK_BIND_MAX_SPECS] = {0};
        int hw_n = p_vk_kit_spirv_spv_extract_hw_spec_consts(cs_words, cs_wc, j->specs, j->spec_count,
                                                         hw_specs, P_VK_BIND_MAX_SPECS);
        if (hw_n > 0) {
            int rc = p_vk_kit_pipe_submit_cpso(env->pipes, &cpso, hw_specs, (uint32_t)hw_n);
            if (rc != BS_FORGE_OK) {
                bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "install_cpso_spec_fail",
                                 __func__, cpso.slot, cpso.gen, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
            }
            return;
        }
    }
    hal_install_compute_pso(env, &cpso);
}

static void stage_fill_vs_req(bs_mem_t *mem, const vk_pipe_compile_job_t *j,
                              const uint32_t *vs_words, uint32_t vs_wc, int allow_discard,
                              p_vk_kit_spirv_stage_req_t *out) {
    (void)bs_mem_zero(mem, out, sizeof(*out));
    out->words                 = vs_words;
    out->word_count            = vs_wc;
    out->stage                 = BS_SMELTER_STAGE_VS;
    out->spv_entry_name        = stage_ep_or_null(j->vs_entry_name);
    out->robust_flags          = j->vs_robust_flags;
    out->multiview             = j->multiview;
    out->flip_y                = j->vtx_layout.flip_y ? 1u : 0u;
    out->argbuf_set_mask       = j->argbuf_set_mask;
    out->spec_ubo_mode         = j->vs_spec_ubo_mode;
    out->disable_rasterization = (allow_discard && j->raster_discard) ? 1u : 0u;
    out->strip_point_size      = ((j->pso_flags & (BS_CORE_PSO_FLAG_TOPO_LINE | BS_CORE_PSO_FLAG_TOPO_TRIANGLE)) != 0u) ? 1u : 0u;
    out->spec_count            = j->vs_spec_count;
    (void)bs_mem_copy(mem, out->specs, sizeof(out->specs), j->vs_specs, sizeof(j->vs_specs));
    out->pull_vtx              = (j->vk_vtx.attr_count > 0u) ? &j->vk_vtx : NULL;
    out->bind_map_count        = j->bind_map_count;
    out->bind_map              = j->bind_map_count ? j->bind_map : NULL;
}

static void stage_hash_gfx_key(const vk_pipe_compile_job_t *j, const bs_core_pso_desc_t *pso,
                               int depth_only, int has_fs,
                               const uint32_t *vs_w, uint32_t vs_wc,
                               const uint32_t *fs_w, uint32_t fs_wc,
                               uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0x517cc1b727220a95ull;
    uint32_t strip_ps = ((j->pso_flags & (BS_CORE_PSO_FLAG_TOPO_LINE | BS_CORE_PSO_FLAG_TOPO_TRIANGLE)) != 0u) ? 32u : 0u;
    uint32_t meta[14] = {
        101u, j->compile_vs, (has_fs && j->compile_fs) ? 1u : 0u,
        (uint32_t)depth_only | ((!has_fs) ? 2u : 0u) | (j->raster_discard ? 4u : 0u) |
        (j->sample_shading ? 8u : 0u) | (j->multiview ? 16u : 0u) | strip_ps |
        ((uint32_t)j->vs_robust_flags << 8) | ((uint32_t)j->fs_robust_flags << 16),
        j->vtx_layout.flip_y ? 1u : 0u, j->argbuf_set_mask,
        j->vs_spec_ubo_mode, j->fs_spec_ubo_mode,
        j->extra_color_count, pso->color_format, vs_wc, has_fs ? fs_wc : 0u,
        j->sample_mask_kill, vk_fs_compile_flags(j->pso_flags, j->sample_mask_kill)
    };
    bs_hash128_bytes(&lo, &hi, meta, sizeof(meta));
    bs_hash128_u64(&lo, &hi, vk_pack_fs_logic_key(j->logic_op_enable, j->logic_op, depth_only, j->color_format, j->extra_color_count, j->extra_color_formats));
    stage_hash_subpass_fusion(j, &lo, &hi);
    if (!depth_only && j->extra_color_count > 0u) {
        bs_hash128_bytes(&lo, &hi, pso->extra_color_formats, sizeof(pso->extra_color_formats));
    }
    stage_hash_ep(&lo, &hi, j->vs_entry_name);
    if (has_fs) stage_hash_ep(&lo, &hi, j->fs_entry_name);
    bs_hash128_bytes(&lo, &hi, vs_w, (size_t)vs_wc * sizeof(uint32_t));
    if (has_fs) bs_hash128_bytes(&lo, &hi, fs_w, (size_t)fs_wc * sizeof(uint32_t));
    if (!j->vs_spec_ubo_mode && j->vs_spec_count > 0u) {
        bs_hash128_bytes(&lo, &hi, &j->vs_spec_count, sizeof(j->vs_spec_count));
        bs_hash128_bytes(&lo, &hi, j->vs_specs, sizeof(j->vs_specs));
    }
    if (has_fs && !j->fs_spec_ubo_mode && j->fs_spec_count > 0u) {
        bs_hash128_bytes(&lo, &hi, &j->fs_spec_count, sizeof(j->fs_spec_count));
        bs_hash128_bytes(&lo, &hi, j->fs_specs, sizeof(j->fs_specs));
    }
    if (j->bind_map_count > 0u) {
        bs_hash128_bytes(&lo, &hi, &j->bind_map_count, sizeof(j->bind_map_count));
        bs_hash128_bytes(&lo, &hi, j->bind_map, (size_t)j->bind_map_count * sizeof(j->bind_map[0]));
    }
    if (j->vk_vtx.attr_count > 0u) bs_hash128_bytes(&lo, &hi, &j->vk_vtx, sizeof(j->vk_vtx));
    *out_lo = lo; *out_hi = hi;
}

void p_vk_stage_runner_run_gfx_pipe(const p_vk_stage_runner_env_t *env, const vk_pipe_compile_job_t *jp,
                               const uint32_t *vs_words, uint32_t vs_wc,
                               const uint32_t *fs_words, uint32_t fs_wc) {
    if (!env || !jp || !env->dair || !vs_words || vs_wc == 0u) return;
    vk_pipe_compile_job_t j;
    (void)bs_mem_copy(env->mem, &j, sizeof(j), jp, sizeof(j));
    int loc0_unused = (j.color_format == 0xFFFFFFFFu) ? 1 : 0;
    int depth_only  = (loc0_unused && j.extra_color_count == 0u) ? 1 : 0;
    const uint32_t *orig_fs_w = fs_words;
    uint32_t orig_fs_wc = fs_wc;
    int has_fs = p_vk_stage_runner_resolve_fs(fs_words, fs_wc, 0ull, depth_only,
                                              j.sample_mask_kill, j.raster_discard ? 1 : 0,
                                              &fs_words, &fs_wc, NULL);
    if (!has_fs && !j.cache_only && j.compile_fs && j.fs_lib_slot < VK_INT_LIB_CAP) {
        stage_mark_fs_done(env, j.fs_lib_slot, j.fs_lib_gen);
    }

    bs_core_pso_desc_t pso;
    (void)bs_mem_zero(env->mem, &pso, sizeof(pso));
    pso.slot             = j.pso_slot;
    pso.gen              = j.pso_gen;
    pso.lib_slot         = j.vs_lib_slot;
    pso.lib_gen          = j.vs_lib_gen;
    pso.color_format     = loc0_unused ? 0u : (j.color_format ? j.color_format : BS_CORE_FMT_BGRA8_UNORM);
    pso.sample_count     = j.sample_count ? j.sample_count : 1u;
    pso.blend_enable     = loc0_unused ? 0u : j.blend_enable;
    pso.blend_factors    = loc0_unused ? 0u : j.blend_factors;
    pso.color_write_mask = loc0_unused ? 0u : j.color_write_mask;
    if (!depth_only && j.extra_color_count > 0u) {
        pso.extra_color_count = j.extra_color_count;
        (void)bs_mem_copy(env->mem, pso.extra_color_formats, sizeof(pso.extra_color_formats),
                          j.extra_color_formats, sizeof(pso.extra_color_formats));
        (void)bs_mem_copy(env->mem, pso.extra_blend_enable,  sizeof(pso.extra_blend_enable),
                          j.extra_blend_enable,  sizeof(pso.extra_blend_enable));
        (void)bs_mem_copy(env->mem, pso.extra_blend_factors, sizeof(pso.extra_blend_factors),
                          j.extra_blend_factors, sizeof(pso.extra_blend_factors));
        (void)bs_mem_copy(env->mem, pso.extra_write_mask,    sizeof(pso.extra_write_mask),
                          j.extra_write_mask,    sizeof(pso.extra_write_mask));
    }
    snprintf(pso.vs_entry, sizeof(pso.vs_entry), "%s", "vs_vk");
    if (has_fs) snprintf(pso.fs_entry, sizeof(pso.fs_entry), "%s", "fs_vk");

    const uint32_t kAirCap = 1024u * 1024u;
    int need_compile = (j.compile_vs || (has_fs && j.compile_fs)) ? 1 : 0;
    int compile_ok = 1;

    if (need_compile) {
        uint8_t *vs_air = stage_alloc_buf(env, kAirCap);
        uint8_t *fs_air = has_fs ? stage_alloc_buf(env, kAirCap) : NULL;
        if (!vs_air || (has_fs && !fs_air)) {
            stage_free_buf(env, vs_air); stage_free_buf(env, fs_air);
            if (j.compile_vs && j.vs_lib_slot < VK_INT_LIB_CAP) stage_mark_vs_done(env, j.vs_lib_slot, j.vs_lib_gen);
            if (has_fs && j.compile_fs && j.fs_lib_slot < VK_INT_LIB_CAP) stage_mark_fs_done(env, j.fs_lib_slot, j.fs_lib_gen);
            return;
        }

        uint64_t ir_klo = 0ull, ir_khi = 0ull;
        int ir_key_ready = 0, ir_hit = 0;
        if (env->pcache != NULL) {
            stage_hash_gfx_key(&j, &pso, depth_only, has_fs, vs_words, vs_wc, fs_words, fs_wc, &ir_klo, &ir_khi);
            ir_key_ready = 1;

            p_vk_disk_cache_entry_meta_t ce = {0};
            if (p_vk_disk_cache_lookup(env->pcache, 1u, ir_klo, ir_khi, &ce,
                                     vs_air, kAirCap, fs_air, has_fs ? kAirCap : 0u)) {
                ir_hit = 1;
                if (!j.cache_only && j.compile_vs && (ce.flags & 4u) && ce.len0 > 0u) {
                    emit_air_lib_flags(env, j.vs_lib_slot, j.vs_lib_gen, vs_air, ce.len0, (ce.flags & 0x10u) ? BS_CORE_LIB_FLAG_NO_DISC_TS : 0u);
                }
                if (!j.cache_only && has_fs && j.compile_fs && (ce.flags & 8u) && ce.len1 > 0u) {
                    if (ce.fs_cm & (VK_FSCM_VALID_BIT | VK_FSCM_TBDR_VALID)) stage_set_fs_cm(env, j.fs_lib_slot, ce.fs_cm);
                    emit_air_lib_flags(env, j.fs_lib_slot, j.fs_lib_gen, fs_air, ce.len1, stage_disk_fs_lib_flags(ce.flags));
                }
            }
        }

        if (!ir_hit || stage_wants_bundles(env)) {
            uint32_t vs_len = 0u, fs_len = 0u;
            uint16_t fs_cm  = 0x100u;
            uint32_t vs_lf = 0u, fs_lf = 0u;
            double t0 = (env->cfg && env->cfg->compile_timing) ? p_vk_stage_runner_timing_ms() : 0.0;
            if (has_fs) {
                p_vk_kit_spirv_gfx_pair_req_t pr;
                (void)bs_mem_zero(env->mem, &pr, sizeof(pr));
                stage_fill_vs_req(env->mem, &j, vs_words, vs_wc, 0, &pr.vs);
                stage_fill_fs_req(env->mem, &j, fs_words, fs_wc, depth_only,
                                  pso.color_format, pso.extra_color_count, pso.extra_color_formats, &pr.fs);

                if (ir_hit) {
                    stage_capture_bundle_gfx_pair(env, &pr, 0);
                } else {
                    bs_smelter_artifact_t va = {0}, fa = {0};
                    if (p_vk_kit_spirv_compile_gfx_pair(env->dair, &pr, vs_air, kAirCap, &va,
                                                    fs_air, kAirCap, &fa) == BS_SMELTER_OK &&
                        va.byte_len > 0u && fa.byte_len > 0u) {
                        stage_capture_bundle_gfx_pair(env, &pr, 0);
                        vs_len = va.byte_len;
                        fs_len = fa.byte_len;
                        fs_cm  = vk_pack_fs_cm(fa.color_out_mask, fa.fs_tbdr_flags);
                        vs_lf  = va.used_disc_ts ? 0u : BS_CORE_LIB_FLAG_NO_DISC_TS;
                        fs_lf  = stage_fs_lib_flags(fa.used_disc_ts, fa.fs_tbdr_flags);
                    } else {
                        stage_capture_bundle_gfx_pair(env, &pr, 1);
                        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "gfx_pair_air_fail",
                                         __func__, j.pso_slot, j.vs_mod_id, BS_NIB_FMT_U32, "fs_mod", j.fs_mod_id);
                        compile_ok = 0;
                    }
                }
            } else {
                p_vk_kit_spirv_stage_req_t vr;
                stage_fill_vs_req(env->mem, &j, vs_words, vs_wc, 1, &vr);
                if (ir_hit) {
                    stage_capture_bundle_stage(env, &vr, 0);
                } else {
                    bs_smelter_artifact_t va;
                    if (p_vk_kit_spirv_compile_stage(env->dair, &vr, vs_air, kAirCap, &va) == BS_SMELTER_OK &&
                        va.byte_len > 0u) {
                        stage_capture_bundle_stage(env, &vr, 0);
                        vs_len = va.byte_len;
                        vs_lf  = va.used_disc_ts ? 0u : BS_CORE_LIB_FLAG_NO_DISC_TS;
                    } else {
                        stage_capture_bundle_stage(env, &vr, 1);
                        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "vs_air_fail",
                                         __func__, j.pso_slot, j.vs_mod_id, BS_NIB_FMT_U32, "vs_wc", vs_wc);
                        compile_ok = 0;
                    }
                }
            }
            if (!ir_hit && env->cfg && env->cfg->compile_timing) {
                bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "forge_time_translate_gfx",
                                 __func__, vs_len, fs_len, BS_NIB_FMT_U32, "ms", (uint32_t)(p_vk_stage_runner_timing_ms() - t0));
            }
            if (!ir_hit && compile_ok) {
                if (!j.cache_only && j.compile_vs && vs_len > 0u) {
                    emit_air_lib_flags(env, j.vs_lib_slot, j.vs_lib_gen, vs_air, vs_len, vs_lf);
                }
                if (!j.cache_only && has_fs && j.compile_fs && fs_len > 0u) {
                    stage_set_fs_cm(env, j.fs_lib_slot, fs_cm);
                    emit_air_lib_flags(env, j.fs_lib_slot, j.fs_lib_gen, fs_air, fs_len, fs_lf);
                }
                uint64_t gfx_sig = p_vk_disk_cache_sig_compute(
                    0, p_vk_stage_runner_spv_hash_words(vs_words, vs_wc),
                    (orig_fs_w && orig_fs_wc > 0u) ? p_vk_stage_runner_spv_hash_words(orig_fs_w, orig_fs_wc) : 0ull,
                    hash_gfx_specs(j.vs_specs, j.vs_spec_count, j.fs_specs, j.fs_spec_count));
                if (ir_key_ready) {
                    uint8_t fl = (uint8_t)((vs_len ? (1u | 4u | ((vs_lf & BS_CORE_LIB_FLAG_NO_DISC_TS) ? 0x10u : 0u)) : 0u) |
                                           (fs_len ? (2u | 8u | ((fs_lf & BS_CORE_LIB_FLAG_NO_DISC_TS) ? 0x20u : 0u) | ((fs_lf & BS_CORE_LIB_FLAG_NO_SPEC) ? 0x40u : 0u)) : 0u));
                    p_vk_disk_cache_store(env->pcache, 1u, ir_klo, ir_khi, gfx_sig, fl, 40u, 40u, fs_cm, NULL,
                                        vs_len ? vs_air : NULL, vs_len, fs_len ? fs_air : NULL, fs_len);
                }
                p_vk_disk_cache_sig_insert(env->pcache, gfx_sig);
                stage_notify_pcache_sig(env);
            }
        }
        stage_free_buf(env, vs_air);
        stage_free_buf(env, fs_air);
        if (j.cache_only) return;
    }

    int install_pso = compile_ok;
    if (!compile_ok) {
        uint32_t ls[2], lg[2], lc = 0u;
        if (j.compile_vs)           { ls[lc] = j.vs_lib_slot; lg[lc++] = j.vs_lib_gen; }
        if (has_fs && j.compile_fs) { ls[lc] = j.fs_lib_slot; lg[lc++] = j.fs_lib_gen; }
        install_pso = stage_handle_compile_fail(env, "GFX", BS_SMELTER_UTIL_NOOP_GFX, j.pso_slot, j.pso_gen,
                                                j.vs_mod_id, j.fs_mod_id, ls, lg, lc);
    }

    if (j.compile_vs && j.vs_lib_slot < VK_INT_LIB_CAP) stage_mark_vs_done(env, j.vs_lib_slot, j.vs_lib_gen);
    else if (!j.compile_vs && j.vs_lib_slot < VK_INT_LIB_CAP) stage_wait_vs_done(env, j.vs_lib_slot, j.vs_lib_gen);
    if (has_fs && j.compile_fs && j.fs_lib_slot < VK_INT_LIB_CAP) stage_mark_fs_done(env, j.fs_lib_slot, j.fs_lib_gen);
    else if (has_fs && !j.compile_fs && j.fs_lib_slot < VK_INT_LIB_CAP) stage_wait_fs_done(env, j.fs_lib_slot, j.fs_lib_gen);

    if (!install_pso || __atomic_load_n(env->stop_flag, __ATOMIC_ACQUIRE)) return;
    stage_apply_fs_color_mask(env, &j, depth_only, has_fs, &pso);
    if (env->cfg && env->cfg->compile_timing) {
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "forge_time_emit_pso",
                         __func__, pso.slot, pso.lib_slot, BS_NIB_FMT_U32, "ms", (uint32_t)p_vk_stage_runner_timing_ms());
    }
    hal_install_pso(env, &pso);
}

static void stage_hash_comp_key(const vk_comp_compile_job_t *j, int use_hw_spec,
                                const uint32_t *cs_w, uint32_t cs_wc,
                                uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t lo = BS_HASH_FNV64_SEED, hi = 0x517cc1b727220a95ull;
    uint32_t cmeta[6] = {
        use_hw_spec ? 112u : 102u, j->robust_flags, j->argbuf_set_mask, j->spec_ubo_mode, cs_wc, j->dispatch_base
    };
    bs_hash128_bytes(&lo, &hi, cmeta, sizeof(cmeta));
    stage_hash_ep(&lo, &hi, j->cs_entry_name);
    bs_hash128_bytes(&lo, &hi, cs_w, (size_t)cs_wc * sizeof(uint32_t));
    if (!j->spec_ubo_mode && !use_hw_spec && j->spec_count > 0u) {
        bs_hash128_bytes(&lo, &hi, &j->spec_count, sizeof(j->spec_count));
        bs_hash128_bytes(&lo, &hi, j->specs, sizeof(j->specs));
    }
    if (j->bind_map_count > 0u) {
        bs_hash128_bytes(&lo, &hi, &j->bind_map_count, sizeof(j->bind_map_count));
        bs_hash128_bytes(&lo, &hi, j->bind_map, (size_t)j->bind_map_count * sizeof(j->bind_map[0]));
    }
    *out_lo = lo; *out_hi = hi;
}

static void stage_fill_comp_req(const p_vk_stage_runner_env_t *env, const vk_comp_compile_job_t *j,
                                const uint32_t *cs_words, uint32_t cs_wc, int use_hw_spec,
                                p_vk_kit_spirv_stage_req_t *out) {
    (void)bs_mem_zero(env->mem, out, sizeof(*out));
    out->words              = cs_words;
    out->word_count         = cs_wc;
    out->stage              = BS_SMELTER_STAGE_CS;
    out->spv_entry_name     = stage_ep_or_null(j->cs_entry_name);
    out->robust_flags       = j->robust_flags;
    out->dispatch_base      = j->dispatch_base;
    out->spec_count         = j->spec_count;
    out->bind_map_count     = j->bind_map_count;
    out->bind_map           = j->bind_map_count ? j->bind_map : NULL;
    out->argbuf_set_mask    = j->argbuf_set_mask;
    out->spec_ubo_mode      = j->spec_ubo_mode;
    out->hw_spec_const_mode = use_hw_spec ? 1u : 0u;
    (void)bs_mem_copy(env->mem, out->specs, sizeof(out->specs), j->specs, sizeof(j->specs));
}

void p_vk_stage_runner_run_comp_pipe(const p_vk_stage_runner_env_t *env, const vk_comp_compile_job_t *jp,
                                const uint32_t *cs_words, uint32_t cs_wc) {
    if (!env || !jp || !env->dair) return;
    vk_comp_compile_job_t j;
    (void)bs_mem_copy(env->mem, &j, sizeof(j), jp, sizeof(j));
    int install_pso = 1;
    if (j.compile_cs) {
        int lib_ok = 0;
        if (cs_words && cs_wc > 0u) {
            const uint32_t kAirCap = 2u * 1024u * 1024u;
            uint8_t *air = stage_alloc_buf(env, kAirCap);
            if (air) {
                uint64_t cs_klo = BS_HASH_FNV64_SEED, cs_khi = 0x517cc1b727220a95ull;
                int use_hw_spec = (env->pipes != NULL &&
                                   (env->core_caps_flags & BS_CORE_CAP_SPEC_CONST) != 0u &&
                                   j.spec_count > 0u && !j.spec_ubo_mode);
                bs_core_spec_const_t hw_specs_chk[P_VK_BIND_MAX_SPECS];
                (void)bs_mem_zero(env->mem, hw_specs_chk, sizeof(hw_specs_chk));
                if (use_hw_spec) {
                    if (p_vk_kit_spirv_spv_extract_hw_spec_consts(cs_words, cs_wc, j.specs, j.spec_count,
                                                              hw_specs_chk, P_VK_BIND_MAX_SPECS) <= 0) {
                        use_hw_spec = 0;
                    }
                }
                int cs_ir_hit = 0;
                if (env->pcache != NULL) {
                    stage_hash_comp_key(&j, use_hw_spec, cs_words, cs_wc, &cs_klo, &cs_khi);
                    p_vk_disk_cache_entry_meta_t ce = {0};
                    if (p_vk_disk_cache_lookup(env->pcache, 0u, cs_klo, cs_khi, &ce, air, kAirCap, NULL, 0u) &&
                        ce.len0 > 0u) {
                        cs_ir_hit = 1;
                        p_vk_disk_cache_sig_insert(env->pcache, p_vk_disk_cache_sig_compute(
                            1, p_vk_stage_runner_spv_hash_words(cs_words, cs_wc), 0ull,
                            hash_comp_specs(j.specs, j.spec_count)));
                        stage_notify_pcache_sig(env);
                        if (!j.cache_only && !use_hw_spec && !j.spec_ubo_mode) {
                            stage_set_cs_wg_if_gen(env, j.pso_slot, j.pso_gen, ce.wg);
                        }
                        lib_ok = j.cache_only ? 1 : (p_vk_stage_runner_emit_air_lib(env, j.lib_slot, j.lib_gen, air, ce.len0) == BS_FORGE_OK);
                    }
                }
                if (!cs_ir_hit || stage_wants_bundles(env)) {
                    p_vk_kit_spirv_stage_req_t req;
                    stage_fill_comp_req(env, &j, cs_words, cs_wc, use_hw_spec, &req);
                    if (cs_ir_hit) {
                        stage_capture_bundle_stage(env, &req, 0);
                    } else {
                        bs_smelter_artifact_t art;
                        if (p_vk_kit_spirv_compile_stage(env->dair, &req, air, kAirCap, &art) == BS_SMELTER_OK &&
                            art.byte_len > 0u) {
                            stage_capture_bundle_stage(env, &req, 0);
                            if (!j.cache_only) {
                                stage_set_cs_wg_if_gen(env, j.pso_slot, j.pso_gen, art.wg_size);
                            }
                            uint64_t comp_sig = p_vk_disk_cache_sig_compute(
                                1, p_vk_stage_runner_spv_hash_words(cs_words, cs_wc), 0ull,
                                hash_comp_specs(j.specs, j.spec_count));
                            if (env->pcache != NULL) {
                                p_vk_disk_cache_store(env->pcache, 0u, cs_klo, cs_khi, comp_sig,
                                                    (uint8_t)(1u | 4u), 40u, 0u, 0u, art.wg_size,
                                                    air, art.byte_len, NULL, 0u);
                            }
                            p_vk_disk_cache_sig_insert(env->pcache, comp_sig);
                            stage_notify_pcache_sig(env);
                            if (j.cache_only) {
                                lib_ok = 1;
                            } else {
                                lib_ok = (p_vk_stage_runner_emit_air_lib(env, j.lib_slot, j.lib_gen, air, art.byte_len) == BS_FORGE_OK);
                            }
                        } else {
                            stage_capture_bundle_stage(env, &req, 1);
                            bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "cs_air_fail",
                                             __func__, j.pso_slot, j.cs_mod_id, BS_NIB_FMT_U32, "words", cs_wc);
                        }
                    }
                }
                stage_free_buf(env, air);
            }
        }
        if (j.cache_only) return;
        if (!lib_ok && !__atomic_load_n(env->stop_flag, __ATOMIC_ACQUIRE)) {
            install_pso = stage_handle_compile_fail(env, "CS", BS_SMELTER_UTIL_NOOP_CS, j.pso_slot, j.pso_gen,
                                                    j.cs_mod_id, cs_wc, &j.lib_slot, &j.lib_gen, 1u);
        }
        if (j.lib_slot < VK_INT_LIB_CAP) stage_mark_cs_done(env, j.lib_slot, j.lib_gen);
    } else if (j.lib_slot < VK_INT_LIB_CAP) {
        stage_wait_cs_done(env, j.lib_slot, j.lib_gen);
    }
    if (!install_pso || j.cache_only || __atomic_load_n(env->stop_flag, __ATOMIC_ACQUIRE)) return;
    stage_install_comp_pso(env, &j, cs_words, cs_wc);
}

int p_vk_stage_runner_run_rt_stage(const p_vk_stage_runner_env_t *env, const vk_rt_stage_compile_req_t *r,
                              const uint32_t *words, uint32_t wc, uint32_t lib_slot, uint32_t lib_gen) {
    if (!env || !r || !words || wc == 0u ||
        r->stage < BS_SMELTER_STAGE_RGEN || r->stage > BS_SMELTER_STAGE_RCALL) {
        return BS_FORGE_ERR_INVALID;
    }
    const uint32_t kAirCap = 16u * 1024u * 1024u;
    uint8_t *air = stage_alloc_buf(env, kAirCap);
    if (!air) return BS_FORGE_ERR_NOMEM;
    p_vk_kit_spirv_stage_req_t req;
    (void)bs_mem_zero(env->mem, &req, sizeof(req));
    req.words           = words;
    req.word_count      = wc;
    req.stage           = r->stage;
    req.spv_entry_name  = stage_ep_or_null(r->entry_name);
    req.robust_flags    = r->robust_flags;
    req.spec_count      = (r->spec_count <= P_VK_BIND_MAX_SPECS) ? r->spec_count : P_VK_BIND_MAX_SPECS;
    req.bind_map_count  = r->bind_map_count;
    req.bind_map        = (r->bind_map_count > 0u) ? r->bind_map : NULL;
    req.argbuf_set_mask = r->argbuf_set_mask;
    req.rt_ctx_need_mask = r->rt_ctx_need_mask;
    req.rt_pipe_hints    = r->rt_pipe_hints;
    if (req.spec_count > 0u) {
        (void)bs_mem_copy(env->mem, req.specs, sizeof(req.specs),
                          r->specs, (uint64_t)req.spec_count * sizeof(req.specs[0]));
    }
    bs_smelter_artifact_t art;
    (void)bs_mem_zero(env->mem, &art, sizeof(art));
    int rc = BS_FORGE_ERR_INVALID;
    if (p_vk_kit_spirv_compile_stage(env->dair, &req, air, kAirCap, &art) == BS_SMELTER_OK && art.byte_len > 0u) {
        stage_capture_bundle_stage(env, &req, 0);
        rc = p_vk_stage_runner_emit_air_lib(env, lib_slot, lib_gen, air, art.byte_len);
    } else {
        stage_capture_bundle_stage(env, &req, 1);
        bs_nibbler_fault(env->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "shader_compile_fail", __func__,
                         r->mod_id, r->stage, BS_NIB_FMT_U32, "words", wc);
    }
    stage_free_buf(env, air);
    return rc;
}

int p_vk_stage_runner_run_rt_mono(const p_vk_stage_runner_env_t *env, const p_vk_kit_spirv_rt_mono_req_t *req,
                                  uint32_t lib_slot, uint32_t lib_gen) {
    if (!env || !req || !req->stages || req->stage_count == 0u) return BS_FORGE_ERR_INVALID;
    const uint32_t kAirCap = 16u * 1024u * 1024u;
    uint8_t *air = stage_alloc_buf(env, kAirCap);
    if (!air) return BS_FORGE_ERR_NOMEM;
    bs_smelter_artifact_t art = {0};
    int rc = BS_FORGE_ERR_INVALID;
    if (p_vk_kit_spirv_compile_rt_mono(env->dair, req, air, kAirCap, &art) == BS_SMELTER_OK && art.byte_len > 0u) {
        rc = p_vk_stage_runner_emit_air_lib(env, lib_slot, lib_gen, air, art.byte_len);
    }
    stage_free_buf(env, air);
    return rc;
}

/* ---------------- Internal Utility PSO Compilers (100% Smelter AIR) ---------------- */

int p_vk_stage_runner_emit_util_lib(const p_vk_stage_runner_env_t *env, uint32_t util_kind,
                           uint32_t lib_slot, uint32_t msl_ver, int try_air) {
    (void)msl_ver;
    (void)try_air;
    if (!env) return BS_FORGE_ERR_INVALID;
    return emit_util_air_at(env, (bs_smelter_util_kind_t)util_kind, lib_slot, 1u);
}

typedef struct vk_blit_pso_spec {
    uint32_t util_kind;
    uint32_t lib_slot;
    char     vs_entry[16];
    char     fs_entry[16];
    char     fs_entry_uint[16];
    char     fs_entry_sint[16];
    uint8_t  is_depth_resolve;
} vk_blit_pso_spec_t;

static constexpr vk_blit_pso_spec_t kBlitPsoSpecs[VK_BLIT_PSO_KIND_COUNT] = {
    [VK_BLIT_PSO_2D]            = { BS_SMELTER_UTIL_BLIT, VK_INT_BLIT_LIB_SLOT, "vs_blit", "fs_blit",       "fs_blit_u",     "fs_blit_i",     0u },
    [VK_BLIT_PSO_2D_NEAR]       = { BS_SMELTER_UTIL_BLIT, VK_INT_BLIT_LIB_SLOT, "vs_blit", "fs_blit_n",     "fs_blit_u",     "fs_blit_i",     0u },
    [VK_BLIT_PSO_2D_ARRAY]      = { BS_SMELTER_UTIL_BLIT, VK_INT_BLIT_LIB_SLOT, "vs_blit", "fs_blit_2da",   "fs_blit_2da_u", "fs_blit_2da_i", 0u },
    [VK_BLIT_PSO_2D_ARRAY_NEAR] = { BS_SMELTER_UTIL_BLIT, VK_INT_BLIT_LIB_SLOT, "vs_blit", "fs_blit_2da_n", "fs_blit_2da_u", "fs_blit_2da_i", 0u },
    [VK_BLIT_PSO_3D]            = { BS_SMELTER_UTIL_BLIT, VK_INT_BLIT_LIB_SLOT, "vs_blit", "fs_blit_3d",    "fs_blit_3d_u",  "fs_blit_3d_i",  0u },
    [VK_BLIT_PSO_3D_NEAR]       = { BS_SMELTER_UTIL_BLIT, VK_INT_BLIT_LIB_SLOT, "vs_blit", "fs_blit_3d_n",  "fs_blit_3d_u",  "fs_blit_3d_i",  0u },
    [VK_BLIT_PSO_DREZ]          = { BS_SMELTER_UTIL_DREZ, VK_INT_DREZ_LIB_SLOT, "vs_drez", "fs_drez",       "",              "",              1u },
    [VK_BLIT_PSO_IREZ_2D]       = { BS_SMELTER_UTIL_IREZ, VK_INT_IREZ_LIB_SLOT, "vs_irez", "fs_irez_u",     "fs_irez_u",     "fs_irez_i",     0u },
    [VK_BLIT_PSO_IREZ_2D_ARRAY] = { BS_SMELTER_UTIL_IREZ, VK_INT_IREZ_LIB_SLOT, "vs_irez", "fs_irez_ua",    "fs_irez_ua",    "fs_irez_ia",    0u },
};

int p_vk_stage_runner_run_blit_pipe(const p_vk_stage_runner_env_t *env, const vk_internal_pso_job_t *j) {
    if (!env || !j || (uint32_t)j->blit_kind >= (uint32_t)VK_BLIT_PSO_KIND_COUNT) {
        return BS_FORGE_ERR_INVALID;
    }
    const vk_blit_pso_spec_t *sp = &kBlitPsoSpecs[j->blit_kind];
    if (j->compile_lib) {
        (void)p_vk_stage_runner_emit_util_lib(env, sp->util_kind, sp->lib_slot, 0u, 1);
    }
    bs_core_pso_desc_t pso;
    (void)bs_mem_zero(env->mem, &pso, sizeof(pso));
    pso.slot             = j->pso_slot;
    pso.gen              = j->pso_gen;
    pso.lib_slot         = sp->lib_slot;
    pso.lib_gen          = 1u;
    pso.color_format     = sp->is_depth_resolve
                             ? 0u
                             : (j->color_format ? j->color_format : BS_CORE_FMT_BGRA8_UNORM);
    pso.sample_count     = 1u;
    pso.color_write_mask = sp->is_depth_resolve ? 0x10u : 0x1Fu;
    uint32_t fmt_cls     = vk_mtl_fmt_classify(j->color_format);
    const char *fs_name  = sp->fs_entry;
    if (fmt_cls == VK_MTL_FMT_CLASS_UINT && sp->fs_entry_uint[0] != '\0')      fs_name = sp->fs_entry_uint;
    else if (fmt_cls == VK_MTL_FMT_CLASS_SINT && sp->fs_entry_sint[0] != '\0') fs_name = sp->fs_entry_sint;
    snprintf(pso.vs_entry, sizeof(pso.vs_entry), "%s", sp->vs_entry);
    snprintf(pso.fs_entry, sizeof(pso.fs_entry), "%s", fs_name);
    return hal_install_pso(env, &pso);
}

int p_vk_stage_runner_run_clear_pipe(const p_vk_stage_runner_env_t *env, const vk_internal_pso_job_t *j) {
    if (!env || !j) return BS_FORGE_ERR_INVALID;
    int depth_only = (j->clear_flags & VK_CLEAR_PSO_FLAG_DEPTH_ONLY) ? 1 : 0;
    int layered    = (j->clear_flags & VK_CLEAR_PSO_FLAG_LAYERED) ? 1 : 0;
    int use_mrt    = (j->extra_color_count > 0u || j->target_att > 0u || layered != 0) ? 1 : 0;
    if (j->compile_lib) {
        if (use_mrt) {
            (void)p_vk_stage_runner_emit_util_lib(env, BS_SMELTER_UTIL_CLEAR_MRT, VK_INT_CLEAR_MRT_LIB_SLOT, 0u, 1);
        } else {
            (void)p_vk_stage_runner_emit_util_lib(env, BS_SMELTER_UTIL_CLEAR, VK_INT_CLEAR_LIB_SLOT, 0u, 1);
        }
    }
    bs_core_pso_desc_t pso;
    (void)bs_mem_zero(env->mem, &pso, sizeof(pso));
    pso.slot             = j->pso_slot;
    pso.gen              = j->pso_gen;
    pso.lib_slot         = use_mrt ? VK_INT_CLEAR_MRT_LIB_SLOT : VK_INT_CLEAR_LIB_SLOT;
    pso.lib_gen          = 1u;
    int no_color         = (j->color_format == 0xFFFFFFFFu) ? 1 : 0;
    pso.color_format     = no_color ? 0u : (j->color_format ? j->color_format : BS_CORE_FMT_BGRA8_UNORM);
    pso.sample_count     = j->sample_count ? j->sample_count : 1u;
    pso.color_write_mask = (depth_only || no_color || j->target_att != 0u) ? 0x10u : 0x1Fu;
    if (j->extra_color_count > 0u) {
        uint32_t ec = (j->extra_color_count <= BS_CORE_MAX_COLOR_ATTS - 1u)
            ? j->extra_color_count : (BS_CORE_MAX_COLOR_ATTS - 1u);
        pso.extra_color_count = ec;
        for (uint32_t ei = 0u; ei < ec; ei++) {
            pso.extra_color_formats[ei] = j->extra_color_formats[ei];
            pso.extra_write_mask[ei]    = (!depth_only && j->target_att == (ei + 1u)) ? 0x1Fu : 0x10u;
        }
    }
    snprintf(pso.vs_entry, sizeof(pso.vs_entry), "%s", layered ? "vs_clear_layered" : "vs_clear");
    if (layered) pso.pso_flags |= BS_CORE_PSO_FLAG_TOPO_TRIANGLE;
    if (!no_color || (!depth_only && j->target_att > 0u && j->extra_color_count >= j->target_att)) {
        uint32_t cf = (j->target_att == 0u) ? pso.color_format
            : ((j->target_att - 1u < BS_CORE_MAX_COLOR_ATTS - 1u && j->extra_color_formats[j->target_att - 1u])
               ? j->extra_color_formats[j->target_att - 1u] : pso.color_format);
        uint32_t cls = vk_mtl_fmt_classify(cf);
        int is_u = (cls == VK_MTL_FMT_CLASS_UINT) ? 1 : 0;
        int is_i = (cls == VK_MTL_FMT_CLASS_SINT) ? 1 : 0;
        if (use_mrt) {
            uint32_t ta = (j->target_att < BS_CORE_MAX_COLOR_ATTS) ? j->target_att : 0u;
            snprintf(pso.fs_entry, sizeof(pso.fs_entry), "fs_c%u%c", ta, is_u ? 'u' : (is_i ? 'i' : 'f'));
        } else {
            snprintf(pso.fs_entry, sizeof(pso.fs_entry), "%s",
                     is_u ? "fs_clear_u32" : (is_i ? "fs_clear_i32" : "fs_clear"));
        }
    }
    return hal_install_pso(env, &pso);
}

int p_vk_stage_runner_run_standin_pipe(const p_vk_stage_runner_env_t *env, const vk_standin_pso_job_t *j) {
    if (!env || !j) return BS_FORGE_ERR_INVALID;
    uint32_t cfmt = j->depth_only ? 0u : (j->color_format ? j->color_format : BS_CORE_FMT_BGRA8_UNORM);
    uint32_t scnt = j->sample_count ? j->sample_count : 1u;
    if (j->is_mesh) {
        if (j->compile_lib) (void)p_vk_stage_runner_emit_util_lib(env, BS_SMELTER_UTIL_STANDIN_MESH, VK_INT_MESH_STANDIN_LIB_SLOT, 0u, 1);
        bs_core_mesh_pso_desc_t mpso = {0};
        mpso.slot = j->pso_slot; mpso.gen = j->pso_gen;
        mpso.obj_lib_slot = mpso.mesh_lib_slot = mpso.fs_lib_slot = VK_INT_MESH_STANDIN_LIB_SLOT;
        mpso.obj_lib_gen  = mpso.mesh_lib_gen  = mpso.fs_lib_gen  = 1u;
        snprintf(mpso.obj_entry,  sizeof(mpso.obj_entry),  "%s", "obj_standin");
        snprintf(mpso.mesh_entry, sizeof(mpso.mesh_entry), "%s", "mesh_standin");
        snprintf(mpso.fs_entry,   sizeof(mpso.fs_entry),   "%s", "fs_standin");
        mpso.payload_bytes = 64u; mpso.max_obj_threads = 32u; mpso.max_mesh_threads = 32u; mpso.max_mesh_grid_tgs = 64u;
        mpso.color_format = cfmt; mpso.sample_count = scnt; mpso.color_write_mask = 0x10u;
        if (!j->depth_only && j->extra_color_count > 0u) {
            mpso.extra_color_count = j->extra_color_count;
            for (uint32_t ei = 0u; ei < j->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
                mpso.extra_color_formats[ei] = j->extra_color_formats[ei]; mpso.extra_write_mask[ei] = 0x10u;
            }
        }
        return hal_install_mesh_pso(env, &mpso);
    }
    if (j->compile_lib) (void)p_vk_stage_runner_emit_util_lib(env, BS_SMELTER_UTIL_STANDIN_GFX, VK_INT_STANDIN_LIB_SLOT, 0u, 1);
    bs_core_pso_desc_t pso = {0};
    pso.slot = j->pso_slot; pso.gen = j->pso_gen; pso.lib_slot = VK_INT_STANDIN_LIB_SLOT; pso.lib_gen = 1u;
    pso.color_format = cfmt; pso.sample_count = scnt; pso.color_write_mask = 0x10u;
    if (!j->depth_only && j->extra_color_count > 0u) {
        pso.extra_color_count = j->extra_color_count;
        for (uint32_t ei = 0u; ei < j->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            pso.extra_color_formats[ei] = j->extra_color_formats[ei]; pso.extra_write_mask[ei] = 0x10u;
        }
    }
    snprintf(pso.vs_entry, sizeof(pso.vs_entry), "%s", "vs_standin");
    if (!j->depth_only) snprintf(pso.fs_entry, sizeof(pso.fs_entry), "%s", "fs_standin");
    return hal_install_pso(env, &pso);
}
