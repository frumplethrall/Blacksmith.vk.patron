/*
 * Blacksmith/patrons/patron_vk/kit_spirv/tests/p_vk_kit_spirv_diff_harness.c
 * Shared pure-C23 Option A Core-lane GPU test harness & Apple air-validate runner.
 */
#include "p_vk_kit_spirv_diff_harness.h"
#include "bs_bellows_os.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

int diff_spirv_ctx_init(diff_spirv_ctx_t *out, const bs_smelter_deps_t *deps) {
    if (!out) return 0;
    bs_mem_t *mem = deps ? deps->mem : NULL;
    (void)bs_mem_zero(mem, out, sizeof(*out));
    bs_smelter_deps_t eff;
    (void)bs_mem_zero(mem, &eff, sizeof(eff));
    if (deps) {
        (void)bs_mem_copy(mem, &eff, sizeof(eff), deps, sizeof(*deps));
    } else {
        eff.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        eff.opt_level      = 2u;
    }
    out->smelter = bs_smelter_ctx_create(&eff);
    if (!out->smelter) return 0;
    out->shader_vt.size                 = (uint32_t)sizeof(out->shader_vt);
    out->shader_vt.abi_version          = BS_FORGE_SHADER_CONTRACT_ABI_V1;
    out->shader_vt.ctx_destroy          = bs_smelter_ctx_destroy;
    out->shader_vt.mod_create           = bs_smelter_mod_create;
    out->shader_vt.mod_destroy          = bs_smelter_mod_destroy;
    out->shader_vt.mod_ops_ptr          = bs_smelter_mod_ops_ptr;
    out->shader_vt.mod_compile          = bs_smelter_mod_compile;
    out->shader_vt.mod_compile_gfx_pair = bs_smelter_mod_compile_gfx_pair;
    out->shader_vt.note_reject          = bs_smelter_note_reject;
    out->shader_vt.get_util_air         = bs_smelter_get_util_air;
    out->shader_vt.get_stats            = bs_smelter_get_stats;
    out->shader_vt.dump_reject_stats    = bs_smelter_dump_reject_stats;
    out->shader_vt.format_reject_stats  = bs_smelter_format_reject_stats;
    p_vk_kit_spirv_deps_t kdeps = {
        eff.mem, out->smelter, &out->shader_vt,
        eff.target_air_ver, eff.opt_level, eff.flags
    };
    out->kit = p_vk_kit_spirv_ctx_create(&kdeps);
    if (!out->kit) {
        bs_smelter_ctx_destroy(out->smelter);
        (void)bs_mem_zero(mem, out, sizeof(*out));
        return 0;
    }
    return 1;
}

void diff_spirv_ctx_destroy(diff_spirv_ctx_t *sc) {
    if (!sc) return;
    p_vk_kit_spirv_ctx_destroy(sc->kit);
    bs_smelter_ctx_destroy(sc->smelter);
    (void)bs_mem_zero(NULL, sc, sizeof(*sc));
}

int diff_find_air_validate(char *out, size_t cap) {
    FILE *fp = popen("dirname \"$(xcrun --find metal 2>/dev/null)\" 2>/dev/null", "r");
    if (!fp) return 0;
    char dir[512];
    dir[0] = '\0';
    if (fgets(dir, (int)sizeof(dir), fp)) {
        size_t n = strlen(dir);
        while (n > 0u && (dir[n - 1u] == '\n' || dir[n - 1u] == '\r')) dir[--n] = '\0';
    }
    pclose(fp);
    if (!dir[0]) return 0;
    snprintf(out, cap, "%s/air-validate", dir);
    return (access(out, X_OK) == 0);
}

int diff_air_validate(const char *bin, const uint8_t *air, uint32_t alen) {
    if (!bin || !bin[0] || !air || alen == 0u) return 0;
    char tmpl[] = "/tmp/bs_dair_diff_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return 0;
    ssize_t wr = write(fd, air, alen);
    close(fd);
    if (wr != (ssize_t)alen) { unlink(tmpl); return 0; }
    fflush(stdout); fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        freopen("/dev/null", "w", stdout);
        freopen("/dev/null", "w", stderr);
        execl(bin, bin, tmpl, (char *)NULL);
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    unlink(tmpl);
    return (WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

int diff_air_opt_disasm(const uint8_t *mtlb, uint32_t mlen, char *out_ll, size_t out_cap) {
    if (!mtlb || mlen < 20u || !out_ll || out_cap < 64u) return 0;
    out_ll[0] = '\0';
    const uint8_t *bc = NULL;
    uint32_t bc_sz = 0u;
    for (uint32_t i = 0u; i + 20u <= mlen; i++) {
        if (mtlb[i] == 0xDEu && mtlb[i + 1u] == 0xC0u && mtlb[i + 2u] == 0x17u && mtlb[i + 3u] == 0x0Bu) {
            uint32_t off = 0u, sz = 0u;
            (void)bs_mem_copy(NULL, &off, 4u, mtlb + i + 8u, 4u);
            (void)bs_mem_copy(NULL, &sz, 4u, mtlb + i + 12u, 4u);
            if (off <= mlen && sz <= mlen && i + off + sz <= mlen) {
                bc = mtlb + i + off;
                bc_sz = sz;
                break;
            }
        }
    }
    if (!bc || bc_sz < 16u) return 0;
    char path[256];
    if (bs_os_write_temp_file("/tmp/bs_airopt_test_", bc, bc_sz, path, sizeof(path)) != 0) return 0;
    const char *const argv[] = { "/usr/bin/xcrun", "air-opt", "-S", path, "-o", "-", NULL };
    size_t out_len = 0u;
    int rc = bs_os_run_capture(argv, 15000u, out_ll, out_cap, &out_len);
    (void)bs_os_unlink(path);
    return (rc == 0 && out_len > 0u) ? 1 : 0;
}

int diff_core_init(diff_core_t *dc, const bs_core_create_info_t *cfg_or_null) {
    if (!dc) return 0;
    (void)bs_mem_zero(NULL, dc, sizeof(*dc));
    bs_core_create_info_t def_cfg;
    (void)bs_mem_zero(NULL, &def_cfg, sizeof(def_cfg));
    dc->core = bs_core_create(cfg_or_null ? cfg_or_null : &def_cfg);
    if (!dc->core) return 0;
    dc->res  = bs_core_get_res_lane(dc->core);
    dc->sh   = bs_core_get_shader_lane(dc->core);
    dc->cmd  = bs_core_get_cmd_lane(dc->core);
    dc->disp = bs_core_get_display_lane(dc->core);
    dc->sync = bs_core_get_sync_lane(dc->core);
    dc->mv   = bs_core_memory_get_contract_v1();
    dc->rv   = bs_core_resource_get_contract_v1();
    dc->sv   = bs_core_shader_get_contract_v1();
    dc->cv   = bs_core_cmd_get_contract_v1();
    dc->dv   = bs_core_display_get_contract_v1();
    dc->yv   = bs_core_sync_get_contract_v1();
    if (!dc->res || !dc->sh || !dc->cmd || !dc->disp || !dc->sync ||
        !dc->mv || !dc->rv || !dc->sv || !dc->cv || !dc->dv || !dc->yv) {
        bs_core_destroy(dc->core);
        (void)bs_mem_zero(NULL, dc, sizeof(*dc));
        return 0;
    }
    return 1;
}

void diff_core_destroy(diff_core_t *dc) {
    if (!dc || !dc->core) return;
    bs_core_destroy(dc->core);
    (void)bs_mem_zero(NULL, dc, sizeof(*dc));
}

int diff_buf_create(diff_core_t *dc, uint32_t bytes, diff_gpu_buf_t *out) {
    if (!dc || !dc->res || !dc->mv || !out || bytes == 0u) return 0;
    (void)bs_mem_zero(NULL, out, sizeof(*out));
    bs_buf_id bid = dc->mv->create_buf(dc->res, (uint64_t)bytes, NULL, 0u);
    if (!BS_BUF_ID_IS_VALID(bid)) return 0;
    bs_core_res_meta_t meta;
    (void)bs_mem_zero(NULL, &meta, sizeof(meta));
    if (!dc->mv->get_buf_meta(dc->res, bid, &meta) || !meta.cpu_ptr || meta.byte_len < (uint64_t)bytes) {
        dc->mv->destroy_buf(dc->res, bid, 0ull);
        return 0;
    }
    out->id    = bid;
    out->cpu   = (uint32_t *)meta.cpu_ptr;
    out->bytes = bytes;
    return 1;
}

int diff_buf_update(diff_core_t *dc, const diff_gpu_buf_t *b, uint32_t off,
                    const void *src, uint32_t len) {
    if (!dc || !dc->res || !dc->mv || !b || !BS_BUF_ID_IS_VALID(b->id) || !src) return 0;
    return (dc->mv->update_buf(dc->res, b->id, off, src, len) == BS_CORE_OK) ? 1 : 0;
}

int diff_buf_read(diff_core_t *dc, const diff_gpu_buf_t *b, uint32_t off,
                  void *dst, uint32_t len) {
    (void)dc;
    if (!b || !BS_BUF_ID_IS_VALID(b->id) || !b->cpu || !dst) return 0;
    if ((uint64_t)off + (uint64_t)len > (uint64_t)b->bytes) return 0;
    return (bs_mem_copy(NULL, dst, len, (const uint8_t *)b->cpu + off, len) == BS_CORE_OK) ? 1 : 0;
}

void diff_buf_destroy(diff_core_t *dc, diff_gpu_buf_t *b) {
    if (!dc || !dc->res || !dc->mv || !b || !BS_BUF_ID_IS_VALID(b->id)) return;
    dc->mv->destroy_buf(dc->res, b->id, 0ull);
    b->id.raw = 0ull;
    b->cpu    = NULL;
    b->bytes  = 0u;
}

static void diff_enc_bind_raw(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                              uint32_t kind, uint32_t idx, uint64_t raw, uint32_t off) {
    bs_core_cmd_arg_ids_t a;
    (void)bs_mem_zero(NULL, &a, sizeof(a));
    a.arg_kind      = kind;
    a.binding_index = idx;
    a.byte_offset   = off;
    a.diag_slot     = (raw != 0ull) ? 1u : 0u;
    a.diag_gen      = 1u;
    a.handle_raw    = raw;
    dc->cv->enc_set_arg(enc, &a);
}

void diff_enc_bind_buf(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                       uint32_t idx, bs_buf_id id, uint32_t off) {
    diff_enc_bind_raw(dc, enc, BS_CORE_ARG_BUFFER, idx, id.raw, off);
}

void diff_enc_bind_tex(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                       uint32_t idx, bs_tex_id id) {
    diff_enc_bind_raw(dc, enc, BS_CORE_ARG_TEXTURE, idx, id.raw, 0u);
}

void diff_enc_bind_smp(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                       uint32_t idx, bs_smp_id id) {
    diff_enc_bind_raw(dc, enc, BS_CORE_ARG_SAMPLER, idx, id.raw, 0u);
}

void diff_enc_bind_as(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                      uint32_t idx, bs_as_id id) {
    diff_enc_bind_raw(dc, enc, BS_CORE_ARG_ACCEL_STRUCT, idx, id.raw, 0u);
}

void diff_enc_bind_vft(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                       uint32_t idx, bs_vft_id id) {
    diff_enc_bind_raw(dc, enc, BS_CORE_ARG_VIS_FUNC_TABLE, idx, id.raw, 0u);
}

void diff_enc_set_pso(diff_core_t *dc, bs_core_cmd_enc_t *enc, bs_pso_id pso) {
    bs_core_cmd_set_pso_ids_t s;
    (void)bs_mem_zero(NULL, &s, sizeof(s));
    s.pso_id    = pso;
    s.diag_slot = BS_PSO_ID_IS_VALID(pso) ? 1u : 0u;
    s.diag_gen  = 1u;
    dc->cv->enc_set_pso(enc, &s);
}

void diff_enc_set_ds(diff_core_t *dc, bs_core_cmd_enc_t *enc, bs_ds_id ds, uint32_t stencil_ref) {
    bs_core_cmd_set_ds_ids_t s;
    (void)bs_mem_zero(NULL, &s, sizeof(s));
    s.ds_id       = ds;
    s.stencil_ref = stencil_ref;
    s.diag_slot   = BS_DS_ID_IS_VALID(ds) ? 1u : 0u;
    s.diag_gen    = 1u;
    dc->cv->enc_set_ds(enc, &s);
}

void diff_enc_begin_pass_tex(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                             const bs_core_pass_desc_t *pass,
                             bs_tex_id color_id, bs_tex_id depth_id) {
    bs_core_cmd_pass_ids_t pids;
    (void)bs_mem_zero(NULL, &pids, sizeof(pids));
    pids.color_id        = color_id;
    pids.color_requested = BS_TEX_ID_IS_VALID(color_id) ? 1u : 0u;
    pids.depth_id        = depth_id;
    pids.depth_requested = BS_TEX_ID_IS_VALID(depth_id) ? 1u : 0u;
    dc->cv->enc_begin_pass(enc, pass, NULL, &pids);
}

void diff_enc_dispatch(diff_core_t *dc, bs_core_cmd_enc_t *enc, bs_cpso_id cpso,
                       uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t tx, uint32_t ty, uint32_t tz) {
    bs_core_dispatch_t dp = { 1u, 1u, gx, gy, gz, tx, ty, tz };
    dc->cv->enc_dispatch(enc, cpso, 0u, &dp);
}

void diff_commit_wait(diff_core_t *dc, bs_core_cmd_enc_t *enc, uint64_t frame_n) {
    bs_core_cmd_enc_t *encs[1] = { enc };
    dc->dv->commit_encoders(dc->disp, encs, 1u, frame_n);
    (void)dc->yv->wait_idle(dc->sync, 5000u);
}

bs_ds_id diff_create_ds(diff_core_t *dc, uint32_t cmp_func, uint32_t depth_write) {
    bs_core_ds_stencil_desc_t d;
    (void)bs_mem_zero(NULL, &d, sizeof(d));
    d.depth_compare_func = cmp_func;
    d.depth_write_enable = depth_write;
    return dc->sv->create_ds(dc->sh, &d);
}

int diff_check_zero_compile_fails(diff_core_t *dc, const char *label) {
    bs_core_shader_build_stats_t sst;
    bs_core_cmd_stats_t cst;
    (void)bs_mem_zero(NULL, &sst, sizeof(sst));
    (void)bs_mem_zero(NULL, &cst, sizeof(cst));
    dc->sv->get_build_stats(dc->sh, &sst);
    dc->cv->get_stats(dc->cmd, &cst);
    if (sst.lib_compile_failed || sst.pso_compile_failed ||
        sst.mesh_pso_compile_failed || sst.cpso_compile_failed ||
        cst.draws_dropped_no_pso || cst.dispatches_dropped_no_cpso) {
        fprintf(stderr, "[FAIL] %s: lib=%llu pso=%llu mpso=%llu cpso=%llu drop_draw=%llu drop_disp=%llu\n",
                label,
                (unsigned long long)sst.lib_compile_failed,
                (unsigned long long)sst.pso_compile_failed,
                (unsigned long long)sst.mesh_pso_compile_failed,
                (unsigned long long)sst.cpso_compile_failed,
                (unsigned long long)cst.draws_dropped_no_pso,
                (unsigned long long)cst.dispatches_dropped_no_cpso);
        return 0;
    }
    return 1;
}

void diff_reap_retired(diff_core_t *dc, uint64_t serial) {
    if (!dc || !dc->res || !dc->mv) return;
    dc->mv->reap_retired(dc->res, serial);
    dc->mv->commit_residency(dc->res);
}
