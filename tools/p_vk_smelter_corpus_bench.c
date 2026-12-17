/*
 * vk.patron/tools/p_vk_smelter_corpus_bench.c
 * Standalone Vulkan SPIR-V -> Smelter AIR corpus benchmark, Apple air-validate
 * checker, .dairreq rejected-pipeline bundle replayer, and Pareto reject profiler.
 * Builds strictly against an installed Blacksmith SDK + vk.patron's private
 * libp_vk_kit_spirv.a (zero Blacksmith source access).
 */
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_forge_pso_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_shopkeep_host.h"
#include "p_vk_kit_spirv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct corpus_cfg {
    int         do_validate;
    int         do_metal;
    int         argbuf_mode;
    int         strict_verify;
    int         verbose;
    uint32_t    min_pct;
    const char *air_validate_bin;
} corpus_cfg_t;

typedef struct corpus_stats {
    uint32_t total;
    uint32_t bundles;
    uint32_t air_ok;
    uint32_t air_fail;
    uint32_t val_ok;
    uint32_t val_fail;
    uint32_t mtl_ok;
    uint32_t mtl_fail;
    uint64_t total_ns;
    uint64_t total_air_bytes;
} corpus_stats_t;

typedef struct corpus_rej_ctx {
    const char *cur_path;
    int         verbose;
} corpus_rej_ctx_t;

typedef struct metal_ctx {
    bs_host_t                           *host;
    const bs_forge_shader_service_v1_t  *sh_svc;
    const bs_forge_pso_service_v1_t     *pso_svc;
} metal_ctx_t;

static uint64_t now_ns(void) {
    return bs_os_uptime_ns();
}

static void on_corpus_reject(void *cb_ctx, const bs_smelter_reject_info_t *info) {
    const corpus_rej_ctx_t *rc = (const corpus_rej_ctx_t *)cb_ctx;
    if (!rc || !rc->verbose || !info) return;
    bs_os_file_printf(NULL, "[REJECT] %s stage=%u reason=%s code=%u line=%u wc=%u detail=\"%s\"\n",
                      rc->cur_path ? rc->cur_path : "?", info->stage,
                      info->reason ? info->reason : "other", info->code, info->line,
                      info->word_count, info->detail ? info->detail : "");
}

static int run_air_validate(const char *bin, const uint8_t *air, uint32_t alen) {
    if (!bin || !bin[0] || !bs_os_path_executable(bin) || !air || alen == 0u) return 0;
    char tmpl[128];
    if (bs_os_write_temp_file("/tmp/bs_dair_val_", air, alen, tmpl, sizeof(tmpl)) != 0) return 0;
    const char *argv[] = { bin, tmpl, NULL };
    int rc = bs_os_run_quiet(argv);
    (void)bs_os_unlink(tmpl);
    return (rc == 0);
}

static void validate_metal_blob(const metal_ctx_t *mc, bs_mem_t *mem, const corpus_cfg_t *cfg,
                                corpus_stats_t *cs, const char *path,
                                const uint8_t *air, uint32_t alen, uint32_t stage) {
    if (!cfg->do_metal || !mc || !mc->sh_svc || !mc->pso_svc || !air || alen == 0u) return;
    struct bs_core_shader *sh = mc->sh_svc->shader;
    const bs_forge_shader_contract_v1_t *svt = mc->sh_svc->vt;
    const bs_forge_pso_contract_v1_t    *pvt = mc->pso_svc->vt;
    if (!sh || !svt || !pvt) return;
    int check_cs = (stage == BS_SMELTER_STAGE_CS) ? 1 : 0;
    bs_core_shader_build_stats_t s0, s1;
    (void)bs_mem_zero(mem, &s0, sizeof(s0));
    (void)bs_mem_zero(mem, &s1, sizeof(s1));
    svt->get_build_stats(sh, &s0);

    bs_lib_id lid = svt->submit_lib(sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air, alen);
    bs_cpso_id cid = { 0ull };
    int ok = BS_LIB_ID_IS_VALID(lid) ? 1 : 0;
    if (ok && check_cs) {
        bs_core_compute_pso_desc_t cp;
        (void)bs_mem_zero(mem, &cp, sizeof(cp));
        snprintf(cp.cs_entry, sizeof(cp.cs_entry), "%s", "cs_vk");
        cid = pvt->submit_cpso(sh, &cp, lid, NULL, 0u);
        ok = BS_CPSO_ID_IS_VALID(cid) ? 1 : 0;
    }
    svt->flush_compiles(sh);
    if (ok) {
        ok = (svt->is_lib_ready(sh, lid) == 1);
        if (ok && check_cs) {
            ok = (pvt->is_cpso_ready(sh, cid) == 1) && (pvt->cpso_max_threads(sh, cid) > 0u);
        }
    }
    svt->get_build_stats(sh, &s1);
    if (s1.lib_compile_failed != s0.lib_compile_failed ||
        s1.cpso_compile_failed != s0.cpso_compile_failed) {
        ok = 0;
    }
    if (BS_CPSO_ID_IS_VALID(cid)) pvt->destroy_cpso(sh, cid, 0ull);
    if (BS_LIB_ID_IS_VALID(lid))  svt->destroy_lib(sh, lid, 0ull);
    if (ok) {
        cs->mtl_ok++;
    } else {
        cs->mtl_fail++;
        bs_os_file_printf(NULL, "[METAL_COMPILE_FAIL] %s (stage=%u bytes=%u)\n", path, stage, alen);
    }
}

static void validate_blob(const metal_ctx_t *mc, bs_mem_t *mem, const corpus_cfg_t *cfg,
                          corpus_stats_t *cs, const char *path,
                          const uint8_t *air, uint32_t alen, uint32_t stage) {
    if (!air || alen == 0u) return;
    if (cfg->do_validate) {
        if (run_air_validate(cfg->air_validate_bin, air, alen)) {
            cs->val_ok++;
        } else {
            cs->val_fail++;
            bs_os_file_printf(NULL, "[AIR_VALIDATE_FAIL] %s (bytes=%u)\n", path, alen);
        }
    }
    validate_metal_blob(mc, mem, cfg, cs, path, air, alen, stage);
}

static void bench_one_spv(const metal_ctx_t *mc, bs_mem_t *mem, p_vk_kit_spirv_ctx_t *dctx,
                          corpus_rej_ctx_t *rctx, const char *path, const corpus_cfg_t *cfg,
                          corpus_stats_t *cs, uint8_t *air_buf, uint32_t air_cap) {
    size_t sz = 0u;
    uint32_t *words = (uint32_t *)bs_os_read_file_alloc(mem, path, 64u * 1024u * 1024u, &sz);
    if (!words) return;
    if (sz < 24u || (sz & 3u) != 0u) { bs_mem_host_free(mem, words); return; }

    uint32_t wc = (uint32_t)(sz / 4);
    uint32_t stage = 0u;
    if (p_vk_kit_spirv_detect_stage(words, wc, &stage) != BS_SMELTER_OK ||
        stage == BS_SMELTER_STAGE_TCS || stage == BS_SMELTER_STAGE_TES || stage == BS_SMELTER_STAGE_GS) {
        bs_mem_host_free(mem, words);
        return;
    }

    p_vk_kit_spirv_pull_vtx_t default_pv;
    (void)bs_mem_zero(mem, &default_pv, sizeof(default_pv));
    if (stage == BS_SMELTER_STAGE_VS) {
        default_pv.attr_count = 16u;
        default_pv.bind_count = 1u;
        default_pv.binds[0].stride = 256u;
        default_pv.binds[0].step_function = 1u;
        default_pv.binds[0].divisor = 1u;
        for (uint32_t k = 0u; k < 16u; k++) {
            default_pv.attrs[k].location = (uint16_t)k;
            default_pv.attrs[k].binding = 0u;
            default_pv.attrs[k].mtl_format = 31u;
            default_pv.attrs[k].offset = k * 16u;
        }
    }

    p_vk_kit_spirv_stage_req_t req;
    (void)bs_mem_zero(mem, &req, sizeof(req));
    req.words           = words;
    req.word_count      = wc;
    req.stage           = stage;
    req.argbuf_set_mask = cfg->argbuf_mode ? 0xFFu : 0u;
    req.pull_vtx        = (stage == BS_SMELTER_STAGE_VS) ? &default_pv : NULL;

    rctx->cur_path = path;
    bs_smelter_artifact_t art;
    (void)bs_mem_zero(mem, &art, sizeof(art));
    uint64_t t0 = now_ns();
    int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, air_cap, &art);
    uint64_t dt = now_ns() - t0;
    bs_mem_host_free(mem, words);

    uint32_t alen = (rc == BS_SMELTER_OK) ? art.byte_len : 0u;
    cs->total++;
    cs->total_ns += dt;
    if (alen > 0u) {
        cs->air_ok++;
        cs->total_air_bytes += alen;
        validate_blob(mc, mem, cfg, cs, path, air_buf, alen, stage);
    } else {
        cs->air_fail++;
    }
}

static void bench_one_bundle(const metal_ctx_t *mc, bs_mem_t *mem, p_vk_kit_spirv_ctx_t *dctx,
                             corpus_rej_ctx_t *rctx, const char *path, const corpus_cfg_t *cfg,
                             corpus_stats_t *cs, uint8_t *air0, uint8_t *air1, uint32_t air_cap) {
    size_t sz = 0u;
    uint8_t *raw = (uint8_t *)bs_os_read_file_alloc(mem, path, 64u * 1024u * 1024u, &sz);
    if (!raw) return;
    if (sz < 48u) { bs_mem_host_free(mem, raw); return; }

    rctx->cur_path = path;
    p_vk_kit_spirv_bundle_replay_res_t rres;
    (void)bs_mem_zero(mem, &rres, sizeof(rres));
    uint64_t t0 = now_ns();
    int rc = p_vk_kit_spirv_bundle_replay(dctx, raw, (uint32_t)sz, air0, air_cap, air1, air_cap, &rres);
    uint64_t dt = now_ns() - t0;
    bs_mem_host_free(mem, raw);

    cs->total++;
    cs->bundles++;
    cs->total_ns += dt;
    if (rc == BS_SMELTER_OK && rres.compile_rc == BS_SMELTER_OK && rres.air0_len > 0u) {
        cs->air_ok++;
        cs->total_air_bytes += (uint64_t)rres.air0_len + (uint64_t)rres.air1_len;
        validate_blob(mc, mem, cfg, cs, path, air0, rres.air0_len, rres.primary_stage);
        if (rres.air1_len > 0u) validate_blob(mc, mem, cfg, cs, path, air1, rres.air1_len, BS_SMELTER_STAGE_FS);
    } else {
        cs->air_fail++;
        if (cfg->verbose) {
            bs_os_file_printf(NULL, "[BUNDLE_FAIL] %s kind=%u stage=%u rc=%d crc=%d words=%u w0=0x%08x\n",
                              path, rres.kind, rres.primary_stage, rc, rres.compile_rc,
                              rres.total_words, rres.first_words[0]);
        }
    }
}

typedef struct walk_ctx {
    const metal_ctx_t    *mc;
    bs_mem_t             *mem;
    p_vk_kit_spirv_ctx_t *dctx;
    corpus_rej_ctx_t     *rctx;
    const corpus_cfg_t   *cfg;
    corpus_stats_t       *cs;
    uint8_t              *air0;
    uint8_t              *air1;
    uint32_t              air_cap;
} walk_ctx_t;

static void walk_dir(const walk_ctx_t *wc, const char *dir_path);

static int walk_dir_cb(const char *entry_name, const char *full_path, void *user_ctx) {
    const walk_ctx_t *wc = (const walk_ctx_t *)user_ctx;
    bs_os_stat_t st;
    if (bs_os_stat(full_path, &st) != 0) return 0;
    if (st.is_dir) {
        walk_dir(wc, full_path);
    } else {
        size_t nl = strlen(entry_name);
        if (nl > 8u && strcmp(entry_name + nl - 8u, ".dairreq") == 0) {
            bench_one_bundle(wc->mc, wc->mem, wc->dctx, wc->rctx, full_path,
                             wc->cfg, wc->cs, wc->air0, wc->air1, wc->air_cap);
        } else if (nl > 4u && strcmp(entry_name + nl - 4u, ".spv") == 0) {
            bench_one_spv(wc->mc, wc->mem, wc->dctx, wc->rctx, full_path,
                          wc->cfg, wc->cs, wc->air0, wc->air_cap);
        }
    }
    return 0;
}

static void walk_dir(const walk_ctx_t *wc, const char *dir_path) {
    (void)bs_os_dir_scan_all(dir_path, walk_dir_cb, (void *)wc);
}

int main(int argc, char **argv) {
    corpus_cfg_t cfg = {0};
    const char *dir = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) { dir = argv[++i]; }
        else if (strcmp(argv[i], "--validate") == 0 && i + 1 < argc) {
            cfg.do_validate = 1;
            cfg.air_validate_bin = argv[++i];
        } else if (strcmp(argv[i], "--metal") == 0) {
            cfg.do_metal = 1;
        } else if (strcmp(argv[i], "--argbuf") == 0) {
            cfg.argbuf_mode = 1;
        } else if (strcmp(argv[i], "--strict-verify") == 0) {
            cfg.strict_verify = 1;
        } else if (strcmp(argv[i], "--verbose") == 0) {
            cfg.verbose = 1;
        } else if (strcmp(argv[i], "--min-pct") == 0 && i + 1 < argc) {
            cfg.min_pct = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
    }
    if (!dir) {
        bs_os_file_printf(NULL, "Usage: %s --dir <spv_or_dairreq_dir> [--argbuf] [--strict-verify] [--verbose] [--metal] [--validate <air-validate>] [--min-pct N]\n", argv[0]);
        return 2;
    }

    metal_ctx_t mc = {0};
    bs_mem_t *mem = NULL;
    if (cfg.do_metal) {
        bs_host_create_info_t hi = {0};
        hi.window_mode = BS_HOST_WINDOW_HEADLESS;
        mc.host = bs_host_create(&hi);
        if (!mc.host) return 3;
        mc.sh_svc = (const bs_forge_shader_service_v1_t *)bs_host_lookup_service(
            mc.host, BS_FORGE_SERVICE_SHADER_V1);
        mc.pso_svc = (const bs_forge_pso_service_v1_t *)bs_host_lookup_service(
            mc.host, BS_FORGE_SERVICE_PSO_V1);
        if (!mc.sh_svc || mc.sh_svc->abi_version != BS_FORGE_SHADER_CONTRACT_ABI_V1 ||
            mc.sh_svc->size < sizeof(*mc.sh_svc) ||
            !mc.pso_svc || mc.pso_svc->abi_version != BS_FORGE_PSO_CONTRACT_ABI_V1 ||
            mc.pso_svc->size < sizeof(*mc.pso_svc)) {
            bs_host_destroy(mc.host);
            return 3;
        }
    }
    corpus_rej_ctx_t rctx = { NULL, cfg.verbose };
    bs_smelter_deps_t deps = {0};
    deps.mem            = mem;
    deps.reject_fn      = on_corpus_reject;
    deps.cb_ctx         = &rctx;
    deps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    deps.opt_level      = 2u;
    deps.flags          = cfg.strict_verify ? BS_SMELTER_CTX_FLAG_STRICT_VERIFY : 0u;
    bs_smelter_ctx_t *smelter = bs_smelter_ctx_create(&deps);
    bs_forge_shader_contract_v1_t shader_vt;
    bs_mem_zero(mem, &shader_vt, sizeof(shader_vt));
    shader_vt.size                 = (uint32_t)sizeof(shader_vt);
    shader_vt.abi_version          = BS_FORGE_SHADER_CONTRACT_ABI_V1;
    shader_vt.ctx_destroy          = bs_smelter_ctx_destroy;
    shader_vt.mod_create           = bs_smelter_mod_create;
    shader_vt.mod_destroy          = bs_smelter_mod_destroy;
    shader_vt.mod_ops_ptr          = bs_smelter_mod_ops_ptr;
    shader_vt.mod_compile          = bs_smelter_mod_compile;
    shader_vt.mod_compile_gfx_pair = bs_smelter_mod_compile_gfx_pair;
    shader_vt.note_reject          = bs_smelter_note_reject;
    shader_vt.get_util_air         = bs_smelter_get_util_air;
    shader_vt.get_stats            = bs_smelter_get_stats;
    shader_vt.dump_reject_stats    = bs_smelter_dump_reject_stats;
    shader_vt.format_reject_stats  = bs_smelter_format_reject_stats;
    p_vk_kit_spirv_deps_t kdeps = { mem, smelter, &shader_vt, deps.target_air_ver, deps.opt_level, deps.flags };
    p_vk_kit_spirv_ctx_t *dctx = smelter ? p_vk_kit_spirv_ctx_create(&kdeps) : NULL;
    const uint32_t air_cap = 2u * 1024u * 1024u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(mem, air_cap, 16u);
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(mem, air_cap, 16u);
    if (!dctx || !air0 || !air1) {
        bs_mem_host_free(mem, air0);
        bs_mem_host_free(mem, air1);
        p_vk_kit_spirv_ctx_destroy(dctx);
        bs_smelter_ctx_destroy(smelter);
        if (mc.host) bs_host_destroy(mc.host);
        return 3;
    }

    corpus_stats_t cs = {0};
    walk_ctx_t wc = { &mc, mem, dctx, &rctx, &cfg, &cs, air0, air1, air_cap };
    walk_dir(&wc, dir);

    double pct = cs.total ? (100.0 * (double)cs.air_ok / (double)cs.total) : 0.0;
    double avg_us = cs.total ? ((double)cs.total_ns / 1000.0 / (double)cs.total) : 0.0;
    bs_os_stdout_printf("SMELTER_CORPUS: dir=%s total=%u (bundles=%u) air_ok=%u (%.1f%%) air_fail=%u avg_us=%.1f air_bytes=%llu",
                        dir, cs.total, cs.bundles, cs.air_ok, pct, cs.air_fail, avg_us,
                        (unsigned long long)cs.total_air_bytes);
    if (cfg.do_validate) {
        bs_os_stdout_printf(" air_validate=%u/%u", cs.val_ok, cs.val_ok + cs.val_fail);
    }
    if (cfg.do_metal) {
        bs_os_stdout_printf(" metal4=%u/%u", cs.mtl_ok, cs.mtl_ok + cs.mtl_fail);
    }
    bs_os_stdout_printf("\n");
    {
        char rbuf[4096];
        if (p_vk_kit_spirv_format_reject_stats(dctx, rbuf, (uint32_t)sizeof(rbuf)) > 0u) {
            bs_os_stdout_printf("%s", rbuf);
        }
    }

    bs_mem_host_free(mem, air0);
    bs_mem_host_free(mem, air1);
    p_vk_kit_spirv_ctx_destroy(dctx);
    bs_smelter_ctx_destroy(smelter);
    if (mc.host) bs_host_destroy(mc.host);
    if (cs.total == 0u || cs.val_fail > 0u || cs.mtl_fail > 0u) return 1;
    if (cfg.min_pct > 0u) {
        if (pct + 1e-6 < (double)cfg.min_pct) return 1;
    } else if (cs.air_fail > 0u) {
        return 1;
    }
    return 0;
}
