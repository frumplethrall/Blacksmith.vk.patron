/*
 * patrons/vk.patron/tests/test_vk_rt_opt_gpu.c
 * Regression suite for Kind 3 pipeline-aware RT lowering, SPIR-V RT stage scanning,
 * AIR disassembly/air-validate checks, concurrent disjoint-scratch BLAS builds,
 * mixed triangle+AABB TLAS safety under NO_RINT, NO_RAHIT auto-commit, and noop RMISS elision.
 */
#include "vk_test_harness.h"
#include "vk_rt_opt_spv_fixtures.h"
#include "p_vk_kit_spirv.h"
#include "bs_bellows_os.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_shader_contract.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t count_substr(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0u;
    uint32_t cnt = 0u;
    size_t nlen = strlen(needle);
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) { cnt++; p += nlen; }
    return cnt;
}

static int run_air_validate_and_disasm(const uint8_t *mtlb, uint32_t mlen,
                                       char *out_ll, size_t out_cap) {
    if (!mtlb || mlen < 20u || !out_ll || out_cap < 64u) return 0;
    out_ll[0] = '\0';
    char mpath[256];
    if (bs_os_write_temp_file("/tmp/bs_rt_opt_mtlb_", mtlb, mlen, mpath, sizeof(mpath)) != 0) return 0;
    const char *const vargv[] = { "/usr/bin/xcrun", "air-validate", mpath, NULL };
    char vout[512];
    size_t vlen = 0u;
    int vrc = bs_os_run_capture(vargv, 15000u, vout, sizeof(vout), &vlen);
    (void)bs_os_unlink(mpath);
    if (vrc != 0) {
        fprintf(stderr, "  [air-validate FAIL rc=%d] %s\n", vrc, vout);
        return 0;
    }

    const uint8_t *bc = NULL;
    uint32_t bc_sz = 0u;
    for (uint32_t i = 0u; i + 20u <= mlen; i++) {
        if (mtlb[i] == 0xDEu && mtlb[i + 1u] == 0xC0u &&
            mtlb[i + 2u] == 0x17u && mtlb[i + 3u] == 0x0Bu) {
            uint32_t off = 0u, sz = 0u;
            (void)bs_mem_copy(NULL, &off, 4u, mtlb + i + 8u, 4u);
            (void)bs_mem_copy(NULL, &sz,  4u, mtlb + i + 12u, 4u);
            if (off <= mlen && sz <= mlen && i + off + sz <= mlen) {
                bc = mtlb + i + off;
                bc_sz = sz;
                break;
            }
        }
    }
    if (!bc || bc_sz < 16u) return 0;
    char bpath[256];
    if (bs_os_write_temp_file("/tmp/bs_rt_opt_bc_", bc, bc_sz, bpath, sizeof(bpath)) != 0) return 0;
    const char *const dargv[] = { "/usr/bin/xcrun", "air-opt", "-S", bpath, "-o", "-", NULL };
    size_t dlen = 0u;
    int drc = bs_os_run_capture(dargv, 15000u, out_ll, out_cap, &dlen);
    (void)bs_os_unlink(bpath);
    return (drc == 0 && dlen > 0u);
}

static int test_r1_scanner(void) {
    p_vk_kit_spirv_rt_stage_info_t info;
    int ok = 1;

    int s0 = p_vk_kit_spirv_scan_rt_stage(kSpvOptRmissNoop, kSpvOptRmissNoopWords,
                                          BS_SMELTER_STAGE_RMISS, "main", &info);
    if (!s0 || info.is_noop != 1u || info.ctx_need_mask != 0u || info.has_trace != 0u) {
        fprintf(stderr, "[FAIL] R1 noop rmiss: ok=%d noop=%u mask=0x%x trace=%u\n",
                s0, info.is_noop, info.ctx_need_mask, info.has_trace);
        ok = 0;
    }

    int s1 = p_vk_kit_spirv_scan_rt_stage(kSpvOptRmissLive, kSpvOptRmissLiveWords,
                                          BS_SMELTER_STAGE_RMISS, "main", &info);
    if (!s1 || info.is_noop != 0u || info.ctx_need_mask != P_VK_RT_CTX_NEED_RAY_TMAX || info.has_trace != 0u) {
        fprintf(stderr, "[FAIL] R1 live rmiss: ok=%d noop=%u mask=0x%x trace=%u\n",
                s1, info.is_noop, info.ctx_need_mask, info.has_trace);
        ok = 0;
    }

    int s2 = p_vk_kit_spirv_scan_rt_stage(kSpvOptRgen, kSpvOptRgenWords,
                                          BS_SMELTER_STAGE_RGEN, "main", &info);
    if (!s2 || info.is_noop != 0u || info.has_trace != 1u) {
        fprintf(stderr, "[FAIL] R1 rgen: ok=%d noop=%u mask=0x%x trace=%u\n",
                s2, info.is_noop, info.ctx_need_mask, info.has_trace);
        ok = 0;
    }

    int s3 = p_vk_kit_spirv_scan_rt_stage(kSpvOptRchitMin, kSpvOptRchitMinWords,
                                          BS_SMELTER_STAGE_RCHIT, "main", &info);
    uint32_t exp_min = P_VK_RT_CTX_NEED_PRIM_ID | P_VK_RT_CTX_NEED_BARY;
    if (!s3 || info.is_noop != 0u || info.ctx_need_mask != exp_min || info.has_trace != 0u) {
        fprintf(stderr, "[FAIL] R1 min rchit: ok=%d noop=%u mask=0x%x exp=0x%x trace=%u\n",
                s3, info.is_noop, info.ctx_need_mask, exp_min, info.has_trace);
        ok = 0;
    }

    int s4 = p_vk_kit_spirv_scan_rt_stage(kSpvOptRchitFull, kSpvOptRchitFullWords,
                                          BS_SMELTER_STAGE_RCHIT, "main", &info);
    uint32_t exp_full = P_VK_RT_CTX_NEED_PRIM_ID | P_VK_RT_CTX_NEED_INST_ID |
                        P_VK_RT_CTX_NEED_CUSTOM_IDX | P_VK_RT_CTX_NEED_OBJ_TO_WORLD |
                        P_VK_RT_CTX_NEED_HIT_KIND | P_VK_RT_CTX_NEED_BARY |
                        P_VK_RT_CTX_NEED_RAY_TMAX;
    if (!s4 || info.is_noop != 0u || info.ctx_need_mask != exp_full || info.has_trace != 0u) {
        fprintf(stderr, "[FAIL] R1 full rchit: ok=%d noop=%u mask=0x%x exp=0x%x trace=%u\n",
                s4, info.is_noop, info.ctx_need_mask, exp_full, info.has_trace);
        ok = 0;
    }

    if (ok) printf("[PASS] R1_SCAN_RT_STAGE: noop=1 live=0 min=0x%x full=0x%x\n", exp_min, exp_full);
    return ok;
}

static void *rt_opt_lookup_svc(void *ctx, const char *name) {
    return bs_forge_lookup_service((bs_forge_t *)ctx, name);
}

static int test_r2_air_disasm(const vk_test_env_t *e) {
    bs_forge_services_v1_t svc;
    bs_mem_zero(e->mem, &svc, sizeof(svc));
    svc.host_ctx       = e->forge;
    svc.lookup_service = rt_opt_lookup_svc;
    bs_smelter_deps_t sdeps;
    bs_mem_zero(e->mem, &sdeps, sizeof(sdeps));
    sdeps.mem            = e->mem;
    sdeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    sdeps.opt_level      = 2u;
    sdeps.flags          = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    bs_smelter_ctx_t *smelter = NULL;
    bs_forge_shader_contract_v1_t sh_vt;
    bs_mem_zero(e->mem, &sh_vt, sizeof(sh_vt));
    if (bs_forge_shader_create_smelter_v1(&svc, &sdeps, &smelter, &sh_vt) != BS_FORGE_OK || !smelter) {
        fprintf(stderr, "[FAIL] R2 bs_forge_shader_create_smelter_v1\n");
        return 0;
    }
    p_vk_kit_spirv_deps_t kdeps;
    bs_mem_zero(e->mem, &kdeps, sizeof(kdeps));
    kdeps.mem            = e->mem;
    kdeps.smelter        = smelter;
    kdeps.shader_vt      = &sh_vt;
    kdeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    kdeps.opt_level      = 2u;
    kdeps.flags          = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    p_vk_kit_spirv_ctx_t *kctx = p_vk_kit_spirv_ctx_create(&kdeps);
    if (!kctx) { sh_vt.ctx_destroy(smelter); fprintf(stderr, "[FAIL] R2 kit_spirv_ctx_create\n"); return 0; }

    p_vk_kit_spirv_bind_entry_t bm[2];
    bs_mem_zero(e->mem, bm, sizeof(bm));
    bm[0].set = 0u; bm[0].binding = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u;
    bm[1].set = 0u; bm[1].binding = 1u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 1u;

    uint8_t *air = (uint8_t *)bs_mem_host_alloc(e->mem, 262144u, 16u);
    char    *ll  = (char *)bs_mem_host_alloc(e->mem, 524288u, 16u);
    int ok = (air != NULL && ll != NULL);

    /* Mode A: conservative (0 / 0) */
    if (ok) {
        p_vk_kit_spirv_stage_req_t req;
        bs_mem_zero(e->mem, &req, sizeof(req));
        req.words = kSpvOptRgen; req.word_count = kSpvOptRgenWords;
        req.stage = BS_SMELTER_STAGE_RGEN; req.argbuf_set_mask = 1u;
        req.bind_map = bm; req.bind_map_count = 2u;
        bs_smelter_artifact_t art;
        bs_mem_zero(e->mem, &art, sizeof(art));
        int rc = p_vk_kit_spirv_compile_stage(kctx, &req, air, 262144u, &art);
        if (rc != BS_SMELTER_OK || !run_air_validate_and_disasm(air, art.byte_len, ll, 524288u)) {
            fprintf(stderr, "[FAIL] R2 Mode A compile/validate rc=%d\n", rc);
            ok = 0;
        } else {
            uint32_t n_otw = count_substr(ll, "object_to_world_transform");
            uint32_t n_vft = count_substr(ll, "call i8* @air.get_function_pointer_visible_function_table");
            if (n_otw == 0u || n_vft < 4u) {
                fprintf(stderr, "[FAIL] R2 Mode A expected full lowering otw=%u vft=%u\n", n_otw, n_vft);
                ok = 0;
            }
        }
    }

    /* Mode B: minimal (PRIM_ID|BARY + NO_RINT|NO_RAHIT|NO_LIVE_RMISS) — mixed-TLAS safe */
    if (ok) {
        p_vk_kit_spirv_stage_req_t req;
        bs_mem_zero(e->mem, &req, sizeof(req));
        req.words = kSpvOptRgen; req.word_count = kSpvOptRgenWords;
        req.stage = BS_SMELTER_STAGE_RGEN; req.argbuf_set_mask = 1u;
        req.bind_map = bm; req.bind_map_count = 2u;
        req.rt_ctx_need_mask = P_VK_RT_CTX_NEED_KNOWN | P_VK_RT_CTX_NEED_PRIM_ID | P_VK_RT_CTX_NEED_BARY;
        req.rt_pipe_hints    = P_VK_RT_PIPE_HINT_NO_RINT | P_VK_RT_PIPE_HINT_NO_RAHIT | P_VK_RT_PIPE_HINT_NO_LIVE_RMISS;
        bs_smelter_artifact_t art;
        bs_mem_zero(e->mem, &art, sizeof(art));
        int rc = p_vk_kit_spirv_compile_stage(kctx, &req, air, 262144u, &art);
        if (rc != BS_SMELTER_OK || !run_air_validate_and_disasm(air, art.byte_len, ll, 524288u)) {
            fprintf(stderr, "[FAIL] R2 Mode B compile/validate rc=%d\n", rc);
            ok = 0;
        } else {
            uint32_t n_otw  = count_substr(ll, "object_to_world_transform");
            uint32_t n_wto  = count_substr(ll, "world_to_object_transform");
            uint32_t n_pd   = count_substr(ll, "primitive_data");
            uint32_t n_aabb = count_substr(ll, "is_candidate_non_opaque_bounding_box");
            uint32_t n_oro  = count_substr(ll, "get_committed_ray_origin");
            uint32_t n_cty  = count_substr(ll, "call i32 @air.get_candidate_intersection_type");
            uint32_t n_vft  = count_substr(ll, "call i8* @air.get_function_pointer_visible_function_table");
            uint32_t n_prim = count_substr(ll, "call i32 @air.get_committed_primitive_id");
            uint32_t n_all  = count_substr(ll, "i32 3, i32 -1, i32 -1, i32 0, i1 false");
            if (n_otw != 0u || n_wto != 0u || n_pd != 0u || n_aabb != 0u || n_oro != 0u ||
                n_cty != 1u || n_vft != 1u || n_prim != 1u || n_all == 0u) {
                fprintf(stderr, "[FAIL] R2 Mode B otw=%u wto=%u pd=%u aabb=%u oro=%u cty=%u vft=%u prim=%u all=%u\n",
                        n_otw, n_wto, n_pd, n_aabb, n_oro, n_cty, n_vft, n_prim, n_all);
                ok = 0;
            }
        }
    }

    /* Mode C: Mode B + NO_AABB_GEOM -> Smelter specializes assume_geometry_type=1 (triangle) */
    if (ok) {
        p_vk_kit_spirv_stage_req_t req;
        bs_mem_zero(e->mem, &req, sizeof(req));
        req.words = kSpvOptRgen; req.word_count = kSpvOptRgenWords;
        req.stage = BS_SMELTER_STAGE_RGEN; req.argbuf_set_mask = 1u;
        req.bind_map = bm; req.bind_map_count = 2u;
        req.rt_ctx_need_mask = P_VK_RT_CTX_NEED_KNOWN | P_VK_RT_CTX_NEED_PRIM_ID | P_VK_RT_CTX_NEED_BARY;
        req.rt_pipe_hints    = P_VK_RT_PIPE_HINT_NO_RINT | P_VK_RT_PIPE_HINT_NO_RAHIT |
                               P_VK_RT_PIPE_HINT_NO_LIVE_RMISS | P_VK_RT_PIPE_HINT_NO_AABB_GEOM;
        bs_smelter_artifact_t art;
        bs_mem_zero(e->mem, &art, sizeof(art));
        int rc = p_vk_kit_spirv_compile_stage(kctx, &req, air, 262144u, &art);
        if (rc != BS_SMELTER_OK || !run_air_validate_and_disasm(air, art.byte_len, ll, 524288u)) {
            fprintf(stderr, "[FAIL] R2 Mode C compile/validate rc=%d\n", rc);
            ok = 0;
        } else {
            uint32_t n_cty = count_substr(ll, "get_candidate_intersection_type");
            uint32_t n_tri = count_substr(ll, "i32 1, i32 -1, i32 -1, i32 0, i1 false");
            if (n_cty != 0u || n_tri == 0u) {
                fprintf(stderr, "[FAIL] R2 Mode C cty=%u tri_spec=%u\n", n_cty, n_tri);
                ok = 0;
            }
        }
    }

    /* Mode D (Kind 4): Monolithic zero-VFT 6-stage kernel (rgen+rmiss+2*rchit+rahit+rint) */
    if (ok) {
        p_vk_kit_spirv_rt_mono_stage_t ms[6];
        bs_mem_zero(e->mem, ms, sizeof(ms));
        ms[0].words = kSpvOptRgen;      ms[0].word_count = kSpvOptRgenWords;      ms[0].stage = BS_SMELTER_STAGE_RGEN;
        ms[1].words = kSpvOptRmissLive; ms[1].word_count = kSpvOptRmissLiveWords; ms[1].stage = BS_SMELTER_STAGE_RMISS;
        ms[2].words = kSpvOptRchitMin;  ms[2].word_count = kSpvOptRchitMinWords;  ms[2].stage = BS_SMELTER_STAGE_RCHIT;
        ms[3].words = kSpvMonoRchitAlt; ms[3].word_count = kSpvMonoRchitAltWords; ms[3].stage = BS_SMELTER_STAGE_RCHIT;
        ms[4].words = kSpvMonoRahit;    ms[4].word_count = kSpvMonoRahitWords;    ms[4].stage = BS_SMELTER_STAGE_RAHIT;
        ms[5].words = kSpvMonoRint;     ms[5].word_count = kSpvMonoRintWords;     ms[5].stage = BS_SMELTER_STAGE_RINT;
        p_vk_kit_spirv_rt_mono_req_t mreq;
        bs_mem_zero(e->mem, &mreq, sizeof(mreq));
        mreq.stage_count     = 6u;
        mreq.stages          = ms;
        mreq.argbuf_set_mask = 1u;
        mreq.bind_map        = bm;
        mreq.bind_map_count  = 2u;
        mreq.entry_name      = "rt_mono_vk";
        bs_smelter_artifact_t art;
        bs_mem_zero(e->mem, &art, sizeof(art));
        int rc = p_vk_kit_spirv_compile_rt_mono(kctx, &mreq, air, 262144u, &art);
        if (rc != BS_SMELTER_OK || !run_air_validate_and_disasm(air, art.byte_len, ll, 524288u)) {
            fprintf(stderr, "[FAIL] R4a mono AIR compile/validate rc=%d\n", rc);
            ok = 0;
        } else {
            uint32_t n_ent = count_substr(ll, "define void @rt_mono_vk(");
            uint32_t n_vft = count_substr(ll, "get_function_pointer_visible_function_table");
            uint32_t n_ind = count_substr(ll, "call void %");
            if (n_ent != 1u || n_vft != 0u || n_ind != 0u) {
                fprintf(stderr, "[FAIL] R4a mono AIR ent=%u vft=%u ind=%u\n", n_ent, n_vft, n_ind);
                ok = 0;
            }
        }
    }

    bs_mem_host_free(e->mem, ll);
    bs_mem_host_free(e->mem, air);
    p_vk_kit_spirv_ctx_destroy(kctx);
    sh_vt.ctx_destroy(smelter);
    if (ok) printf("[PASS] R2_AIR_ELISION_AND_VALIDATE: Mode A/B/C + R4a Mono(0 VFT, 0 indirect, air-validate=OK)\n");
    return ok;
}

static void rt_query_sizes(vk_test_env_t *e, const bs_core_rt_build_desc_t *bd, bs_core_rt_as_sizes_t *out) {
    struct { bs_core_rt_build_desc_t d; bs_core_rt_as_sizes_t o; } pkt;
    bs_mem_zero(e->mem, &pkt, sizeof(pkt));
    pkt.d = *bd;
    uint32_t off = vk_test_uma_stage(e, &pkt, (uint32_t)sizeof(pkt));
    vk_ask_pkt_t ask;
    vk_ans_cache_pkt_t ans;
    uint32_t alen = 0u;
    bs_mem_zero(e->mem, &ask, sizeof(ask));
    bs_mem_zero(e->mem, &ans, sizeof(ans));
    ask.query_type = VK_ASK_RT_SIZES;
    ask.arg0 = (uint32_t)sizeof(bs_core_rt_build_desc_t);
    ask.bulk_ref.offset = off;
    ask.bulk_ref.length = (uint32_t)sizeof(pkt);
    e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
    bs_mem_copy(e->mem, out, sizeof(*out), e->uma + off + (uint32_t)sizeof(bs_core_rt_build_desc_t), sizeof(*out));
}

static void rt_create_as(vk_test_env_t *e, uint32_t slot, uint64_t bytes) {
    vk_rt_ctrl_pkt_t rc;
    bs_mem_zero(e->mem, &rc, sizeof(rc));
    rc.op = VK_RT_CTRL_CREATE_AS; rc.slot = slot; rc.gen = 1u; rc.byte_size = bytes ? bytes : 65536ull;
    e->vk->exec_op(e->vk->ctx, VK_KIND_RT_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);
    vk_test_track_as(e, slot);
}

static int rt_create_pipe_3(vk_test_env_t *e, uint32_t vrt_id, uint32_t pl_id,
                            uint32_t rgen_mod, uint32_t rmiss_mod, uint32_t rchit_mod,
                            uint8_t out_handles[3 * 32]) {
    struct {
        vk_wire_rt_stage_t stages[3];
        vk_wire_rt_group_t groups[3];
    } pay;
    bs_mem_zero(e->mem, &pay, sizeof(pay));
    pay.stages[0].stage = BS_SMELTER_STAGE_RGEN;  pay.stages[0].mod_id = rgen_mod;
    pay.stages[1].stage = BS_SMELTER_STAGE_RMISS; pay.stages[1].mod_id = rmiss_mod;
    pay.stages[2].stage = BS_SMELTER_STAGE_RCHIT; pay.stages[2].mod_id = rchit_mod;
    for (uint32_t i = 0u; i < 3u; i++) {
        (void)bs_mem_copy(e->mem, pay.stages[i].entry, sizeof(pay.stages[i].entry), "main", 5u);
    }
    pay.groups[0].type = VK_RT_GROUP_GENERAL;      pay.groups[0].general_idx = 0u;
    pay.groups[0].chit_idx = VK_RT_SBT_UNUSED;     pay.groups[0].ahit_idx = VK_RT_SBT_UNUSED; pay.groups[0].isect_idx = VK_RT_SBT_UNUSED;
    pay.groups[1].type = VK_RT_GROUP_GENERAL;      pay.groups[1].general_idx = 1u;
    pay.groups[1].chit_idx = VK_RT_SBT_UNUSED;     pay.groups[1].ahit_idx = VK_RT_SBT_UNUSED; pay.groups[1].isect_idx = VK_RT_SBT_UNUSED;
    pay.groups[2].type = VK_RT_GROUP_TRIANGLES_HIT; pay.groups[2].general_idx = VK_RT_SBT_UNUSED;
    pay.groups[2].chit_idx = 2u;                   pay.groups[2].ahit_idx = VK_RT_SBT_UNUSED; pay.groups[2].isect_idx = VK_RT_SBT_UNUSED;

    vk_create_rt_pipe_pkt_t rp;
    bs_mem_zero(e->mem, &rp, sizeof(rp));
    rp.vrt_id = vrt_id; rp.pl_id = pl_id; rp.max_recursion = 1u;
    rp.stage_count = 3u; rp.group_count = 3u;
    rp.payload_bytes = (uint32_t)sizeof(pay);
    rp.payload_ref.offset = vk_test_uma_stage(e, &pay, (uint32_t)sizeof(pay));
    rp.payload_ref.length = (uint32_t)sizeof(pay);
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_RT_PIPE, &rp, (uint32_t)sizeof(rp), NULL, 0u, NULL);

    uint8_t z[96];
    bs_mem_zero(e->mem, z, sizeof(z));
    uint32_t hoff = vk_test_uma_stage(e, z, (uint32_t)sizeof(z));
    vk_ask_pkt_t ask;
    vk_ans_cache_pkt_t ans;
    uint32_t alen = 0u;
    bs_mem_zero(e->mem, &ask, sizeof(ask));
    bs_mem_zero(e->mem, &ans, sizeof(ans));
    ask.query_type = VK_ASK_RT_GROUP_HANDLES;
    ask.arg0 = vrt_id; ask.arg1 = 0u; ask.aux_u64 = 3ull;
    ask.bulk_ref.offset = hoff; ask.bulk_ref.length = 96u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
    if (ans.status != 0u) return 0;
    bs_mem_copy(e->mem, out_handles, 96u, e->uma + hoff, 96u);
    return 1;
}

static uint64_t rt_bda_addr(uint32_t vbuf_slot, uint64_t off) {
    return BS_BDA_VA_BASE + ((uint64_t)vbuf_slot << BS_BDA_SLOT_SHIFT) + off;
}

static int near_f(float a, float b) { return fabsf(a - b) < 1e-3f; }

static int test_r3_gpu_rt_pipelines(vk_test_env_t *e) {
    /* Shared buffers: 10=tri1_vb, 11=tri2_vb, 12=aabb_buf, 13..16=disjoint scratches, 17=inst, 18=sbt1, 19=sbt2, 20=out */
    vk_test_create_buf(e, 10u, 10u, 4096u);
    vk_test_create_buf(e, 11u, 11u, 4096u);
    vk_test_create_buf(e, 12u, 12u, 4096u);
    vk_test_create_buf(e, 13u, 13u, 262144u);
    vk_test_create_buf(e, 14u, 14u, 262144u);
    vk_test_create_buf(e, 15u, 15u, 262144u);
    vk_test_create_buf(e, 16u, 16u, 262144u);
    vk_test_create_buf(e, 17u, 17u, 4096u);
    vk_test_create_buf(e, 18u, 18u, 4096u);
    vk_test_create_buf(e, 19u, 19u, 4096u);
    vk_test_create_buf(e, 20u, 20u, 4096u);

    const float tri1[9] = { 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f };
    const float tri2[9] = { 2.0f, 0.0f, 0.0f,  3.0f, 0.0f, 0.0f,  2.0f, 1.0f, 0.0f };
    const float aabb[6] = { -4.0f, -4.0f, -0.5f,  -2.0f, -2.0f, 0.5f };
    void *p10 = e->vk->map_buffer_uma(e->vk->ctx, 10u, NULL);
    void *p11 = e->vk->map_buffer_uma(e->vk->ctx, 11u, NULL);
    void *p12 = e->vk->map_buffer_uma(e->vk->ctx, 12u, NULL);
    if (!p10 || !p11 || !p12) { fprintf(stderr, "[FAIL] R3 map geometry bufs\n"); return 0; }
    bs_mem_copy(e->mem, p10, 4096u, tri1, sizeof(tri1));
    bs_mem_copy(e->mem, p11, 4096u, tri2, sizeof(tri2));
    bs_mem_copy(e->mem, p12, 4096u, aabb, sizeof(aabb));

    bs_core_rt_build_desc_t b1, b2, b3, tl;
    bs_mem_zero(e->mem, &b1, sizeof(b1));
    b1.geom_count = 1u; b1.geoms[0].geom_type = BS_CORE_RT_GEOM_TRIANGLES;
    b1.geoms[0].vb_slot = 10u; b1.geoms[0].vb_gen = 1u; b1.geoms[0].vb_stride = 12u;
    b1.geoms[0].triangle_count = 1u; b1.geoms[0].opaque = BS_CORE_RT_GEOM_FLAG_OPAQUE;

    bs_mem_zero(e->mem, &b2, sizeof(b2));
    b2.geom_count = 1u; b2.geoms[0].geom_type = BS_CORE_RT_GEOM_TRIANGLES;
    b2.geoms[0].vb_slot = 11u; b2.geoms[0].vb_gen = 1u; b2.geoms[0].vb_stride = 12u;
    b2.geoms[0].triangle_count = 1u; b2.geoms[0].opaque = 0u; /* non-opaque triangle! */

    bs_mem_zero(e->mem, &b3, sizeof(b3));
    b3.geom_count = 1u; b3.geoms[0].geom_type = BS_CORE_RT_GEOM_AABBS;
    b3.geoms[0].vb_slot = 12u; b3.geoms[0].vb_gen = 1u; b3.geoms[0].vb_stride = 24u;
    b3.geoms[0].triangle_count = 1u; b3.geoms[0].opaque = 0u;

    bs_mem_zero(e->mem, &tl, sizeof(tl));
    tl.is_tlas = 1u; tl.inst_count = 3u; tl.inst_buf_slot = 17u; tl.inst_buf_gen = 1u;

    bs_core_rt_as_sizes_t s1, s2, s3, st;
    rt_query_sizes(e, &b1, &s1);
    rt_query_sizes(e, &b2, &s2);
    rt_query_sizes(e, &b3, &s3);
    rt_query_sizes(e, &tl, &st);
    rt_create_as(e, 1u, s1.as_bytes);
    rt_create_as(e, 2u, s2.as_bytes);
    rt_create_as(e, 3u, s3.as_bytes);
    rt_create_as(e, 4u, st.as_bytes);

    bs_core_rt_instance_t insts[3];
    bs_mem_zero(e->mem, insts, sizeof(insts));
    const uint32_t cids[3] = { 7u, 11u, 13u };
    for (uint32_t i = 0u; i < 3u; i++) {
        insts[i].transform_4x3[0] = 1.0f; insts[i].transform_4x3[4] = 1.0f; insts[i].transform_4x3[8] = 1.0f;
        insts[i].mask = 0xFFu;
        insts[i].user_id = cids[i];
        insts[i].blas_slot = 1u + i;
        insts[i].blas_gen  = 1u;
    }
    vk_rt_ctrl_pkt_t wc;
    bs_mem_zero(e->mem, &wc, sizeof(wc));
    wc.op = VK_RT_CTRL_WRITE_INSTANCES; wc.dst_buf_slot = 17u; wc.dst_buf_gen = 1u; wc.count = 3u;
    wc.payload_ref.offset = vk_test_uma_stage(e, insts, (uint32_t)sizeof(insts));
    wc.payload_ref.length = (uint32_t)sizeof(insts);
    e->vk->exec_op(e->vk->ctx, VK_KIND_RT_CTRL, &wc, (uint32_t)sizeof(wc), NULL, 0u, NULL);

    /* DSL 1 + PL 1 + DS 1 (b0=TLAS 4, b1=SSBO 20) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl;
    bs_mem_zero(e->mem, &dsl, sizeof(dsl));
    dsl.h.dsl_id = 1u; dsl.h.decl_count = 2u;
    dsl.d[0].binding = 0u; dsl.d[0].desc_type = 1000150000u; dsl.d[0].count = 1u; dsl.d[0].stage_flags = 0x3F00u;
    dsl.d[1].binding = 1u; dsl.d[1].desc_type = 7u;          dsl.d[1].count = 1u; dsl.d[1].stage_flags = 0x3F00u;
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u;
    dc.data_ref.offset = vk_test_uma_stage(e, &dsl, (uint32_t)sizeof(dsl));
    dc.data_ref.length = (uint32_t)sizeof(dsl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl;
    bs_mem_zero(e->mem, &pl, sizeof(pl));
    pl.pl_id = 1u; pl.set_count = 1u; pl.dsl_ids[0] = 1u;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u;
    dc.data_ref.offset = vk_test_uma_stage(e, &pl, (uint32_t)sizeof(pl));
    dc.data_ref.length = (uint32_t)sizeof(pl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_test_alloc_ds(e, 1u, 1u);
    {
        vk_ds_write_ent_t wr;
        bs_mem_zero(e->mem, &wr, sizeof(wr));
        wr.ds_id = 1u; wr.binding = 0u; wr.desc_type = 1000150000u; wr.slot = 4u; wr.gen = 1u;
        uint32_t woff = vk_test_uma_stage(e, &wr, (uint32_t)sizeof(wr));
        vk_ds_update_pkt_t du;
        bs_mem_zero(e->mem, &du, sizeof(du));
        du.entry_count = 1u; du.total_bytes = (uint32_t)sizeof(wr);
        du.data_ref.offset = woff; du.data_ref.length = (uint32_t)sizeof(wr);
        e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
    }
    vk_test_write_ds_buf(e, 1u, 1u, 7u, 20u, 4096u);

    vk_test_upload_shader(e, 1u, kSpvOptRgen,      kSpvOptRgenWords);
    vk_test_upload_shader(e, 2u, kSpvOptRmissNoop, kSpvOptRmissNoopWords);
    vk_test_upload_shader(e, 3u, kSpvOptRmissLive, kSpvOptRmissLiveWords);
    vk_test_upload_shader(e, 4u, kSpvOptRchitMin,  kSpvOptRchitMinWords);
    vk_test_upload_shader(e, 5u, kSpvOptRchitFull, kSpvOptRchitFullWords);

    uint8_t h1[96], h2[96];
    if (!rt_create_pipe_3(e, 1u, 1u, 1u, 2u, 4u, h1) ||
        !rt_create_pipe_3(e, 2u, 1u, 1u, 3u, 5u, h2)) {
        fprintf(stderr, "[FAIL] R3 create RT pipes\n");
        return 0;
    }
    /* Verify noop RMISS handle (group 1, general_vft_idx at byte +24) was suppressed to VK_RT_SBT_UNUSED */
    uint32_t h1_miss_vft = 0u, h2_miss_vft = 0u;
    bs_mem_copy(e->mem, &h1_miss_vft, 4u, h1 + 32u + 24u, 4u);
    bs_mem_copy(e->mem, &h2_miss_vft, 4u, h2 + 32u + 24u, 4u);
    if (h1_miss_vft != VK_RT_SBT_UNUSED || h2_miss_vft == VK_RT_SBT_UNUSED) {
        fprintf(stderr, "[FAIL] R3 SBT noop rmiss handle check h1=0x%x h2=0x%x\n", h1_miss_vft, h2_miss_vft);
        return 0;
    }

    uint8_t *sbt1 = (uint8_t *)e->vk->map_buffer_uma(e->vk->ctx, 18u, NULL);
    uint8_t *sbt2 = (uint8_t *)e->vk->map_buffer_uma(e->vk->ctx, 19u, NULL);
    bs_mem_zero(e->mem, sbt1, 512u);
    bs_mem_zero(e->mem, sbt2, 512u);
    bs_mem_copy(e->mem, sbt1 + 0u,   32u, h1 + 0u,  32u);
    bs_mem_copy(e->mem, sbt1 + 64u,  32u, h1 + 32u, 32u);
    bs_mem_copy(e->mem, sbt1 + 128u, 32u, h1 + 64u, 32u);
    bs_mem_copy(e->mem, sbt2 + 0u,   32u, h2 + 0u,  32u);
    bs_mem_copy(e->mem, sbt2 + 64u,  32u, h2 + 32u, 32u);
    bs_mem_copy(e->mem, sbt2 + 128u, 32u, h2 + 64u, 32u);

    /* Build all 3 disjoint-scratch BLASes concurrently + TLAS, then trace Pipe 1 (4x2x1 2D TG test) */
    uint8_t *cbuf = (uint8_t *)bs_mem_host_alloc(e->mem, 32768u, 16u);
    if (!cbuf) return 0;
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, 32768u);
    const bs_core_rt_build_desc_t *bds[4] = { &b1, &b2, &b3, &tl };
    for (uint32_t i = 0u; i < 4u; i++) {
        vk_cmd_rt_op_t op;
        bs_mem_zero(e->mem, &op, sizeof(op));
        op.h.op = VK_CMD_RT_OP; op.h.size = (uint16_t)sizeof(op);
        op.op = VK_RT_OP_BUILD; op.dst_as_slot = 1u + i; op.dst_as_gen = 1u;
        op.scratch_buf_slot = 13u + i; op.scratch_buf_gen = 1u;
        op.build_desc = *bds[i];
        vk_cb_emit(&cb, &op, (uint32_t)sizeof(op));
    }
    {
        vk_cmd_bind_pipe_t bp;
        bs_mem_zero(e->mem, &bp, sizeof(bp));
        bp.h.op = VK_CMD_BIND_PIPE; bp.h.size = (uint16_t)sizeof(bp);
        bp.pso_slot = 1u; bp.is_compute = 2u; bp.bind_point = VK_WIRE_BP_RT;
        vk_cb_emit(&cb, &bp, (uint32_t)sizeof(bp));

        vk_cmd_bind_ds_host_t bd;
        bs_mem_zero(e->mem, &bd, sizeof(bd));
        bd.h.op = VK_CMD_BIND_DS_HOST; bd.h.size = (uint16_t)sizeof(bd);
        bd.set_idx = 0u; bd.flags = (uint16_t)(VK_WIRE_BP_RT << 8); bd.ds_id = 1u; bd.pl_id = 1u;
        vk_cb_emit(&cb, &bd, (uint32_t)sizeof(bd));

        vk_cmd_trace_rays_t tr;
        bs_mem_zero(e->mem, &tr, sizeof(tr));
        tr.h.op = VK_CMD_TRACE_RAYS; tr.h.size = (uint16_t)sizeof(tr);
        tr.rgen.device_addr = rt_bda_addr(18u, 0u);   tr.rgen.stride = 64u; tr.rgen.size = 64u;
        tr.miss.device_addr = rt_bda_addr(18u, 64u);  tr.miss.stride = 64u; tr.miss.size = 64u;
        tr.hit.device_addr  = rt_bda_addr(18u, 128u); tr.hit.stride  = 64u; tr.hit.size  = 64u;
        tr.width = 4u; tr.height = 2u; tr.depth = 1u;
        vk_cb_emit(&cb, &tr, (uint32_t)sizeof(tr));
    }
    if (cb.overflow) { fprintf(stderr, "[FAIL] R3 CB1 overflow\n"); bs_mem_host_free(e->mem, cbuf); return 0; }
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    const float *out = (const float *)e->vk->map_buffer_uma(e->vk->ctx, 20u, NULL);
    int ok = 1;
    /* Pipe 1 checks: r0 opaque tri, r1 miss (noop elided), r2 AABB (NO_RINT safe), r3 non-opaque tri (NO_RAHIT auto-commit) */
    if (!out ||
        !near_f(out[0], 100.0f) || !near_f(out[1], 0.25f) || !near_f(out[2], 0.25f) || !near_f(out[3], 1.0f) ||
        !near_f(out[4], 9.0f)   || !near_f(out[5], 8.0f)  || !near_f(out[6], 7.0f)  || !near_f(out[7], 6.0f) ||
        !near_f(out[8], 9.0f)   || !near_f(out[9], 8.0f)  || !near_f(out[10], 7.0f) || !near_f(out[11], 6.0f) ||
        !near_f(out[12], 100.0f)|| !near_f(out[13], 0.25f)|| !near_f(out[14], 0.25f)|| !near_f(out[15], 1.0f)) {
        fprintf(stderr, "[FAIL] R3 Pipe 1 minimal+mixedTLAS:\n"
                "  r0=(%.2f,%.2f,%.2f,%.2f) r1=(%.2f,%.2f,%.2f,%.2f)\n"
                "  r2=(%.2f,%.2f,%.2f,%.2f) r3=(%.2f,%.2f,%.2f,%.2f)\n",
                out ? out[0] : -1.f, out ? out[1] : -1.f, out ? out[2] : -1.f, out ? out[3] : -1.f,
                out ? out[4] : -1.f, out ? out[5] : -1.f, out ? out[6] : -1.f, out ? out[7] : -1.f,
                out ? out[8] : -1.f, out ? out[9] : -1.f, out ? out[10] : -1.f, out ? out[11] : -1.f,
                out ? out[12] : -1.f, out ? out[13] : -1.f, out ? out[14] : -1.f, out ? out[15] : -1.f);
        ok = 0;
    }

    /* Pipe 2: Full-builtin rchit + live rmiss */
    vk_cb_init(&cb, e->mem, cbuf, 32768u);
    {
        vk_cmd_bind_pipe_t bp;
        bs_mem_zero(e->mem, &bp, sizeof(bp));
        bp.h.op = VK_CMD_BIND_PIPE; bp.h.size = (uint16_t)sizeof(bp);
        bp.pso_slot = 2u; bp.is_compute = 2u; bp.bind_point = VK_WIRE_BP_RT;
        vk_cb_emit(&cb, &bp, (uint32_t)sizeof(bp));

        vk_cmd_bind_ds_host_t bd;
        bs_mem_zero(e->mem, &bd, sizeof(bd));
        bd.h.op = VK_CMD_BIND_DS_HOST; bd.h.size = (uint16_t)sizeof(bd);
        bd.set_idx = 0u; bd.flags = (uint16_t)(VK_WIRE_BP_RT << 8); bd.ds_id = 1u; bd.pl_id = 1u;
        vk_cb_emit(&cb, &bd, (uint32_t)sizeof(bd));

        vk_cmd_trace_rays_t tr;
        bs_mem_zero(e->mem, &tr, sizeof(tr));
        tr.h.op = VK_CMD_TRACE_RAYS; tr.h.size = (uint16_t)sizeof(tr);
        tr.rgen.device_addr = rt_bda_addr(19u, 0u);   tr.rgen.stride = 64u; tr.rgen.size = 64u;
        tr.miss.device_addr = rt_bda_addr(19u, 64u);  tr.miss.stride = 64u; tr.miss.size = 64u;
        tr.hit.device_addr  = rt_bda_addr(19u, 128u); tr.hit.stride  = 64u; tr.hit.size  = 64u;
        tr.width = 4u; tr.height = 1u; tr.depth = 1u;
        vk_cb_emit(&cb, &tr, (uint32_t)sizeof(tr));
    }
    if (cb.overflow) { fprintf(stderr, "[FAIL] R3 CB1 overflow\n"); bs_mem_host_free(e->mem, cbuf); return 0; }
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    /* Triangles have +Z normal and rays travel along +Z -> back-facing (gl_HitKindBackFacingTriangleEXT = 0xFF = 255). */
    if (!out ||
        !near_f(out[0], 2.0f)  || !near_f(out[1], 7.0f)  || !near_f(out[2], 0.25f) || !near_f(out[3], 255.0f) ||
        !near_f(out[4], -1.0f) || !near_f(out[5], -2.0f) || !near_f(out[6], -3.0f) || !near_f(out[7], 100.0f) ||
        !near_f(out[8], -1.0f) || !near_f(out[9], -2.0f) || !near_f(out[10], -3.0f)|| !near_f(out[11], 100.0f)||
        !near_f(out[12], 2.0f) || !near_f(out[13], 21.0f)|| !near_f(out[14], 0.25f)|| !near_f(out[15], 255.0f)) {
        fprintf(stderr, "[FAIL] R3 Pipe 2 full+liveRmiss:\n"
                "  r0=(%.2f,%.2f,%.2f,%.2f) r1=(%.2f,%.2f,%.2f,%.2f)\n"
                "  r2=(%.2f,%.2f,%.2f,%.2f) r3=(%.2f,%.2f,%.2f,%.2f)\n",
                out ? out[0] : -1.f, out ? out[1] : -1.f, out ? out[2] : -1.f, out ? out[3] : -1.f,
                out ? out[4] : -1.f, out ? out[5] : -1.f, out ? out[6] : -1.f, out ? out[7] : -1.f,
                out ? out[8] : -1.f, out ? out[9] : -1.f, out ? out[10] : -1.f, out ? out[11] : -1.f,
                out ? out[12] : -1.f, out ? out[13] : -1.f, out ? out[14] : -1.f, out ? out[15] : -1.f);
        ok = 0;
    }

    /* R4b/R4c (Kind 4): Monolithic 6-stage GPU pipe (multi-rchit + rahit ignore/terminate + rint procedural AABB) */
    if (ok) {
        vk_test_create_buf(e, 21u, 21u, 4096u);
        vk_test_upload_shader(e, 6u, kSpvMonoRchitAlt, kSpvMonoRchitAltWords);
        vk_test_upload_shader(e, 7u, kSpvMonoRahit,    kSpvMonoRahitWords);
        vk_test_upload_shader(e, 8u, kSpvMonoRint,     kSpvMonoRintWords);

        struct {
            vk_wire_rt_stage_t stages[6];
            vk_wire_rt_group_t groups[5];
        } pay;
        bs_mem_zero(e->mem, &pay, sizeof(pay));
        const uint32_t stg[6] = { BS_SMELTER_STAGE_RGEN, BS_SMELTER_STAGE_RMISS, BS_SMELTER_STAGE_RCHIT,
                                  BS_SMELTER_STAGE_RCHIT, BS_SMELTER_STAGE_RAHIT, BS_SMELTER_STAGE_RINT };
        const uint32_t mod[6] = { 1u, 3u, 4u, 6u, 7u, 8u };
        for (uint32_t i = 0u; i < 6u; i++) {
            pay.stages[i].stage = stg[i]; pay.stages[i].mod_id = mod[i];
            (void)bs_mem_copy(e->mem, pay.stages[i].entry, sizeof(pay.stages[i].entry), "main", 5u);
        }
        for (uint32_t i = 0u; i < 5u; i++) {
            pay.groups[i].general_idx = VK_RT_SBT_UNUSED; pay.groups[i].chit_idx = VK_RT_SBT_UNUSED;
            pay.groups[i].ahit_idx    = VK_RT_SBT_UNUSED; pay.groups[i].isect_idx = VK_RT_SBT_UNUSED;
        }
        pay.groups[0].type = VK_RT_GROUP_GENERAL;        pay.groups[0].general_idx = 0u;
        pay.groups[1].type = VK_RT_GROUP_GENERAL;        pay.groups[1].general_idx = 1u;
        pay.groups[2].type = VK_RT_GROUP_TRIANGLES_HIT;  pay.groups[2].chit_idx = 2u; pay.groups[2].ahit_idx = 4u;
        pay.groups[3].type = VK_RT_GROUP_TRIANGLES_HIT;  pay.groups[3].chit_idx = 3u; pay.groups[3].ahit_idx = 4u;
        pay.groups[4].type = VK_RT_GROUP_PROCEDURAL_HIT; pay.groups[4].chit_idx = 3u; pay.groups[4].isect_idx = 5u;

        vk_create_rt_pipe_pkt_t rp;
        bs_mem_zero(e->mem, &rp, sizeof(rp));
        rp.vrt_id = 3u; rp.pl_id = 1u; rp.max_recursion = 1u;
        rp.stage_count = 6u; rp.group_count = 5u;
        rp.payload_bytes = (uint32_t)sizeof(pay);
        rp.payload_ref.offset = vk_test_uma_stage(e, &pay, (uint32_t)sizeof(pay));
        rp.payload_ref.length = (uint32_t)sizeof(pay);
        e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_RT_PIPE, &rp, (uint32_t)sizeof(rp), NULL, 0u, NULL);

        uint8_t h3[5 * 32], z5[5 * 32];
        bs_mem_zero(e->mem, z5, sizeof(z5));
        uint32_t hoff = vk_test_uma_stage(e, z5, (uint32_t)sizeof(z5));
        vk_ask_pkt_t ask; vk_ans_cache_pkt_t ans; uint32_t alen = 0u;
        bs_mem_zero(e->mem, &ask, sizeof(ask)); bs_mem_zero(e->mem, &ans, sizeof(ans));
        ask.query_type = VK_ASK_RT_GROUP_HANDLES; ask.arg0 = 3u; ask.arg1 = 0u; ask.aux_u64 = 5ull;
        ask.bulk_ref.offset = hoff; ask.bulk_ref.length = (uint32_t)sizeof(z5);
        e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
        if (ans.status != 0u) { fprintf(stderr, "[FAIL] R4 get handles Pipe 3\n"); ok = 0; }
        else {
            bs_mem_copy(e->mem, h3, sizeof(h3), e->uma + hoff, sizeof(h3));
            uint8_t *sbt3 = (uint8_t *)e->vk->map_buffer_uma(e->vk->ctx, 21u, NULL);
            bs_mem_zero(e->mem, sbt3, 512u);
            for (uint32_t g = 0u; g < 5u; g++) bs_mem_copy(e->mem, sbt3 + g * 64u, 32u, h3 + g * 32u, 32u);

            /* R4b: inst0 -> SBT 0 (rchit_min), inst1 -> SBT 1 (custom_idx=11 -> rahit ignore -> miss), inst2 -> SBT 2 (rint -> rchit_alt) */
            insts[0].user_id = 7u;
            insts[1].user_id = 11u | (1u << 24);
            insts[2].user_id = 13u | (2u << 24);
            wc.payload_ref.offset = vk_test_uma_stage(e, insts, (uint32_t)sizeof(insts));
            e->vk->exec_op(e->vk->ctx, VK_KIND_RT_CTRL, &wc, (uint32_t)sizeof(wc), NULL, 0u, NULL);

            vk_cb_init(&cb, e->mem, cbuf, 32768u);
            vk_cmd_rt_op_t op; bs_mem_zero(e->mem, &op, sizeof(op));
            op.h.op = VK_CMD_RT_OP; op.h.size = (uint16_t)sizeof(op);
            op.op = VK_RT_OP_BUILD; op.dst_as_slot = 4u; op.dst_as_gen = 1u;
            op.scratch_buf_slot = 16u; op.scratch_buf_gen = 1u; op.build_desc = tl;
            vk_cb_emit(&cb, &op, (uint32_t)sizeof(op));

            vk_cmd_bind_pipe_t bp; bs_mem_zero(e->mem, &bp, sizeof(bp));
            bp.h.op = VK_CMD_BIND_PIPE; bp.h.size = (uint16_t)sizeof(bp);
            bp.pso_slot = 3u; bp.is_compute = 2u; bp.bind_point = VK_WIRE_BP_RT;
            vk_cb_emit(&cb, &bp, (uint32_t)sizeof(bp));

            vk_cmd_bind_ds_host_t bd; bs_mem_zero(e->mem, &bd, sizeof(bd));
            bd.h.op = VK_CMD_BIND_DS_HOST; bd.h.size = (uint16_t)sizeof(bd);
            bd.set_idx = 0u; bd.flags = (uint16_t)(VK_WIRE_BP_RT << 8); bd.ds_id = 1u; bd.pl_id = 1u;
            vk_cb_emit(&cb, &bd, (uint32_t)sizeof(bd));

            vk_cmd_trace_rays_t tr; bs_mem_zero(e->mem, &tr, sizeof(tr));
            tr.h.op = VK_CMD_TRACE_RAYS; tr.h.size = (uint16_t)sizeof(tr);
            tr.rgen.device_addr = rt_bda_addr(21u, 0u);   tr.rgen.stride = 64u; tr.rgen.size = 64u;
            tr.miss.device_addr = rt_bda_addr(21u, 64u);  tr.miss.stride = 64u; tr.miss.size = 64u;
            tr.hit.device_addr  = rt_bda_addr(21u, 128u); tr.hit.stride  = 64u; tr.hit.size  = 192u;
            tr.width = 4u; tr.height = 1u; tr.depth = 1u;
            vk_cb_emit(&cb, &tr, (uint32_t)sizeof(tr));
            e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
            vk_test_commit_sync(e, 1u);

            if (!near_f(out[0], 100.0f) || !near_f(out[1], 0.25f) || !near_f(out[2], 0.25f) || !near_f(out[3], 1.0f) ||
                !near_f(out[4], -1.0f)  || !near_f(out[5], -2.0f) || !near_f(out[6], -3.0f) || !near_f(out[7], 100.0f) ||
                !near_f(out[8], 500.75f)|| !near_f(out[9], 13.0f) || !near_f(out[10], 42.0f)|| !near_f(out[11], 1.5f) ||
                !near_f(out[12], -1.0f) || !near_f(out[13], -2.0f)|| !near_f(out[14], -3.0f)|| !near_f(out[15], 100.0f)) {
                fprintf(stderr, "[FAIL] R4b Mono multi-rchit+rahit(ignore)+rint:\n"
                        "  r0=(%.2f,%.2f,%.2f,%.2f) r1=(%.2f,%.2f,%.2f,%.2f)\n"
                        "  r2=(%.2f,%.2f,%.2f,%.2f) r3=(%.2f,%.2f,%.2f,%.2f)\n",
                        out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
                        out[8], out[9], out[10], out[11], out[12], out[13], out[14], out[15]);
                ok = 0;
            }

            /* R4c: update inst1 custom_idx=22 -> rahit terminateRayEXT -> multi-rchit #1 rchit_alt */
            insts[1].user_id = 22u | (1u << 24);
            wc.payload_ref.offset = vk_test_uma_stage(e, insts, (uint32_t)sizeof(insts));
            e->vk->exec_op(e->vk->ctx, VK_KIND_RT_CTRL, &wc, (uint32_t)sizeof(wc), NULL, 0u, NULL);
            e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
            vk_test_commit_sync(e, 1u);

            if (!near_f(out[12], 500.25f) || !near_f(out[13], 22.0f) ||
                !near_f(out[14], 255.0f)  || !near_f(out[15], 2.0f)) {
                fprintf(stderr, "[FAIL] R4c Mono rahit(terminate)+rchit_alt: r3=(%.2f,%.2f,%.2f,%.2f)\n",
                        out[12], out[13], out[14], out[15]);
                ok = 0;
            }
        }
    }

    bs_mem_host_free(e->mem, cbuf);
    if (ok) {
        printf("[PASS] R3_R4_GPU_RT_PIPELINES_MONO: Pipe1/2/3 monolithic (multi-rchit, rahit ignore+terminate, rint proc AABB) exact\n");
    }
    return ok;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 4u * 1024u * 1024u)) {
        vk_test_env_destroy(&env);
        return 1;
    }
    int fails = 0;
    if (!test_r1_scanner())            fails++;
    if (!test_r2_air_disasm(&env))     fails++;
    if (!test_r3_gpu_rt_pipelines(&env)) fails++;
    vk_test_env_destroy(&env);
    if (env.nib_hard_faults != 0u) {
        fprintf(stderr, "[FAIL] Nibbler hard faults=%u (%s:%s)\n",
                env.nib_hard_faults, env.nib_first_reason, env.nib_first_op);
        fails++;
    }
    printf("test_vk_rt_opt_gpu: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
