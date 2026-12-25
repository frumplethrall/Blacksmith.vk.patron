/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_pipeline_sched_gpu.c
 * Real Apple Silicon Metal 4 GPU verification (MTL_DEBUG_LAYER=1) of bs_subsys_vk
 * pipeline variants, descriptor caching, wire bounds, command scheduling, and
 * render-pass synchronization contracts via sealed public p_vk_contract.h + bs_abi_vk_wire.h.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_bellows_os.h"
#include "bs_forge_frame_contract.h"
#include "bs_core_memory_contract.h"
#include "bs_core_resource_contract.h"
#include "bs_core_sync_contract.h"

#include <stdio.h>

/* M1 (from test_vk_mgrs_unit T4): Negative-viewport recompile updates host GPSO
 * template so subsequent pass-compatible format variants (RGBA8 -> RGBA16F) inherit flip_y=0! */
static int test_m1_neg_vp_format_variant_pixel_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 64u, H = 64u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    vk_test_create_img(&env, 10u, W, H, 37u, usage);
    vk_test_create_img(&env, 11u, W, H, 97u, usage);
    vk_test_upload_shader(&env, 1u, kVkTestVsUpperHalfSpv, (uint32_t)(sizeof(kVkTestVsUpperHalfSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    static const uint32_t kTargets[3] = { 10u, 11u, 11u };
    static const uint32_t kFmts[3]    = { 37u, 97u, 97u };
    for (uint32_t p = 0u; p < 3u; p++) {
        uint8_t buf[512];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
        vk_cb_begin_dyn_clear(&cb, kTargets[p], kFmts[p], W, H, NULL);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
        vk_cb_set_sc(&cb, 0, 0, W, H);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&env);
        if (p < 2u) vk_test_flush_pipelines(&env);
    }

    uint8_t top8[4] = { 0 }, bot8[4] = { 0 };
    float top16[4] = { 0 }, bot16[4] = { 0 };
    int ok8  = vk_test_read_pixel(&env, 10u, W, H, 32u, 16u, top8) &&
               vk_test_read_pixel(&env, 10u, W, H, 32u, 48u, bot8);
    int ok16 = vk_test_read_pixel_f16(&env, 11u, W, H, 32u, 16u, top16) &&
               vk_test_read_pixel_f16(&env, 11u, W, H, 32u, 48u, bot16);
    vk_test_env_destroy(&env);

    int ok = ok8 && ok16 &&
             top8[1] > 200u && bot8[1] < 10u && top16[1] > 0.9f && bot16[1] < 0.1f;
    if (!ok) {
        fprintf(stderr, "[FAIL] M1_NEG_VP_FORMAT_VARIANT_PIXEL_GPU: rgba8=(%u,%u) rgba16f=(%.2f,%.2f)\n",
                top8[1], bot8[1], top16[1], bot16[1]);
        return 1;
    }
    printf("[PASS] M1_NEG_VP_FORMAT_VARIANT_PIXEL_GPU: RGBA8(%u,%u) == RGBA16F(%.2f,%.2f) variant inherited neg_vp flip_y!\n",
           top8[1], bot8[1], top16[1], bot16[1]);
    return 0;
}

/* M2 (from test_vk_mgrs_unit T1-T3): DS cache invalidates across frame-ring advance
 * and RG P3b remap so sampled textures never read stale data. */
static int test_m2_ds_cache_invalidation_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    const uint32_t u_rt = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    for (uint32_t s = 20u; s <= 23u; s++) vk_test_create_img(&env, s, W, H, 37u, u_rt);
    vk_test_create_sampler(&env, 1u);
    vk_test_create_dsl_pl_1b(&env, 1u, 1u /* CIS */, 1u, 0x10u);
    vk_test_alloc_ds(&env, 1u, 1u);
    vk_test_write_ds_img(&env, 1u, 0u, 0u, 1u, 22u, 1u);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 1u, 1u, 2u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    static const float kCols[2][4] = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f, 1.0f } };
    uint8_t out_px[2][4];
    bs_mem_zero(env.mem, out_px, sizeof(out_px));
    for (uint32_t f = 0u; f < 2u; f++) {
        uint8_t buf[1024];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
        vk_cb_begin_dyn_clear(&cb, 20u + f, 37u, W, H, kCols[f]);
        vk_cb_end_rp(&cb);
        vk_cb_copy_img(&cb, 20u + f, 22u, W, H);
        vk_cb_draw_quad_pass(&cb, 23u, 37u, W, H, 1u, 1u, 1u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&env);
        (void)vk_test_read_pixel(&env, 23u, W, H, 16u, 16u, out_px[f]);
    }
    vk_test_env_destroy(&env);

    if (out_px[0][0] != 255u || out_px[0][2] != 0u || out_px[1][0] != 0u || out_px[1][2] != 255u) {
        fprintf(stderr, "[FAIL] M2_DS_CACHE_INVALIDATION_GPU: f0=(%u,%u,%u) f1=(%u,%u,%u)\n",
                out_px[0][0], out_px[0][1], out_px[0][2], out_px[1][0], out_px[1][1], out_px[1][2]);
        return 1;
    }
    printf("[PASS] M2_DS_CACHE_INVALIDATION_GPU: remapped DS updated cleanly across frame ring (Red -> Blue)\n");
    return 0;
}

/* M3 (from test_vk_mgrs_unit T15): Oversized scissor (8192x8192 on 64x64 RT) clamps safely. */
static int test_m3_oversized_scissor_clamp_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 64u, H = 64u;
    vk_test_create_img(&env, 30u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 30u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, 8192u, 8192u);
    vk_cb_set_sc(&cb, 0, 0, 8192u, 8192u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint8_t px[4] = { 0 };
    int ok = vk_test_read_pixel(&env, 30u, W, H, 32u, 32u, px);
    vk_test_env_destroy(&env);
    if (!ok || px[0] != 0u || px[1] != 255u || px[2] != 0u) {
        fprintf(stderr, "[FAIL] M3_OVERSIZED_SCISSOR_CLAMP_GPU: ok=%d rgb=(%u,%u,%u)\n", ok, px[0], px[1], px[2]);
        return 1;
    }
    printf("[PASS] M3_OVERSIZED_SCISSOR_CLAMP_GPU: 8192x8192 scissor clamped cleanly on 64x64 RT under MTL_DEBUG_LAYER=1\n");
    return 0;
}

/* M4 (from test_vk_mgrs_unit T24/T25): Truncated wire streams rejected cleanly, and
 * partial shader chunk upload rejects compile until final chunk arrives -> GPU dispatch! */
static int test_m4_wire_bounds_and_chunked_cs_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    uint8_t bad_zero[8] = { 0 }, bad_trunc[6] = { VK_CMD_DRAW, 0, 0, 0, 64, 0 }, tiny[2] = { 0 };
    p_vk_get_contract_v1()->shutdown(NULL);
    (void)env.vk->exec_cmdbuf(env.vk->ctx, NULL, bad_zero, sizeof(bad_zero));
    (void)env.vk->exec_cmdbuf(env.vk->ctx, NULL, bad_trunc, sizeof(bad_trunc));
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, NULL, 0u, NULL, 0u, NULL);
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_BUFFER, NULL, 0u, NULL, 0u, NULL);
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_BUFFER, tiny, sizeof(tiny), NULL, 0u, NULL);
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE,  NULL, 0u, NULL, 0u, NULL);
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT,       NULL, 0u, NULL, 0u, NULL);
    void *bad_map = env.vk->map_buffer_uma(env.vk->ctx, 999u, NULL);

    vk_test_create_buf(&env, 1u, 40u, 256u);
    vk_test_create_dsl_pl_1b(&env, 2u, 7u /* SSBO */, 1u, 0x20u);
    vk_test_alloc_ds(&env, 2u, 2u);
    vk_test_write_ds_buf(&env, 2u, 0u, 7u, 40u, 256u);

    const uint32_t total_w = (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u);
    const uint32_t half_w  = total_w / 2u;
    vk_create_shader_chunk_pkt_t ch;
    bs_mem_zero(env.mem, &ch, sizeof(ch));
    ch.mod_id = 50u; ch.total_words = total_w; ch.chunk_words = half_w;
    ch.spv_ref.offset = vk_test_uma_stage(&env, kVkTestCsWriteConstSpv, half_w * 4u);
    ch.spv_ref.length = half_w * 4u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SHADER_CHUNK, &ch, (uint32_t)sizeof(ch), NULL, 0u, NULL);
    vk_test_create_compute_pso(&env, 1u, 2u, 50u);
    vk_test_flush_pipelines(&env);

    uint32_t rem_w = total_w - half_w;
    ch.word_offset = half_w; ch.chunk_words = rem_w;
    ch.spv_ref.offset = vk_test_uma_stage(&env, kVkTestCsWriteConstSpv + half_w, rem_w * 4u);
    ch.spv_ref.length = rem_w * 4u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SHADER_CHUNK, &ch, (uint32_t)sizeof(ch), NULL, 0u, NULL);
    vk_test_create_compute_pso(&env, 2u, 2u, 50u);
    vk_test_flush_pipelines(&env);

    uint32_t *outp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 40u, NULL);
    if (outp) *outp = 0u;

    uint8_t buf[256];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_bind_pipe(&cb, 2u, 1u);
    vk_cb_bind_ds(&cb, 0u, 2u, 2u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint32_t got = outp ? *outp : 0u;
    vk_test_env_destroy(&env);
    if (bad_map != NULL || got != 0xCAFE1234u) {
        fprintf(stderr, "[FAIL] M4_WIRE_BOUNDS_AND_CHUNKED_CS_GPU: bad_map=%p got=0x%08x\n", bad_map, got);
        return 1;
    }
    printf("[PASS] M4_WIRE_BOUNDS_AND_CHUNKED_CS_GPU: truncated wire rejected + chunked CS executed (0x%08x)\n", got);
    return 0;
}

/* D1 (from test_vk_wave_d_unit D5d): CB pool grows past 32,768 IDs and executes CB #32770 on GPU. */
static int test_d1_cmdbuf_over_32k_capacity_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    vk_ask_pkt_t ask;
    vk_ans_cache_pkt_t ans;
    uint32_t alen = 0u;
    bs_mem_zero(env.mem, &ask, sizeof(ask));
    ask.qid = 1u; ask.query_type = VK_ASK_CMDPOOL_CREATE;
    env.vk->exec_op(env.vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
    uint32_t pool_id = ans.entry_count, id_32768 = 0u, id_32770 = 0u;
    for (uint32_t i = 1u; i <= 32770u; i++) {
        bs_mem_zero(env.mem, &ask, sizeof(ask));
        ask.qid = i + 1u; ask.query_type = VK_ASK_ALLOC_ID;
        ask.arg0 = VK_ALLOC_ID_CMDBUF; ask.arg1 = pool_id;
        env.vk->exec_op(env.vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
        if (i == 32768u) id_32768 = ans.entry_count;
        if (i == 32770u) id_32770 = ans.entry_count;
    }

    vk_test_create_buf(&env, 1u, 60u, 256u);
    vk_test_create_buf(&env, 2u, 61u, 256u);
    bs_forge_flush_async(env.forge);
    uint32_t *sp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 60u, NULL);
    uint32_t *dp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 61u, NULL);
    if (sp && dp) { sp[0] = 0xD5D01234u; dp[0] = 0u; }

    uint8_t sec_buf[128];
    vk_cb_t scb;
    vk_cb_init(&scb, env.mem, sec_buf, (uint32_t)sizeof(sec_buf));
    vk_cb_copy_buf(&scb, 60u, 61u, 0u, 0u, 64u);

    vk_cmdbuf_ctrl_pkt_t ctrl;
    bs_mem_zero(env.mem, &ctrl, sizeof(ctrl));
    ctrl.op = VK_CMDBUF_CTRL_UPLOAD_CHUNK; ctrl.cb_id = id_32770; ctrl.flags = 1u;
    ctrl.cmd_bytes = scb.len;
    ctrl.cmd_ref.offset = vk_test_uma_stage(&env, scb.buf, scb.len);
    ctrl.cmd_ref.length = scb.len;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CMDBUF_CTRL, &ctrl, (uint32_t)sizeof(ctrl), NULL, 0u, NULL);

    vk_cmd_exec_secondary_t sec = { { VK_CMD_EXEC_SECONDARY, (uint16_t)sizeof(sec) }, id_32770, 0u };
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, (const uint8_t *)&sec, (uint32_t)sizeof(sec));
    vk_test_commit_present(&env);

    uint32_t got = dp ? dp[0] : 0u;
    vk_test_env_destroy(&env);
    if (pool_id == 0u || id_32768 == 0u || id_32770 == 0u || got != 0xD5D01234u) {
        fprintf(stderr, "[FAIL] D1_CMDBUF_OVER_32K_CAPACITY_GPU: pool=%u id32770=%u got=0x%08x\n", pool_id, id_32770, got);
        return 1;
    }
    printf("[PASS] D1_CMDBUF_OVER_32K_CAPACITY_GPU: CB #%u (>32768) executed GPU copy exact (0x%08x)\n", id_32770, got);
    return 0;
}

/* D2 (from test_vk_wave_d_unit D5a): Creating >949 unique CPSOs routes overflow slot #952
 * through cpso_precompile_ir and materializes it on demand for real GPU dispatch! */
static int test_d2_cpso_over_949_dispatch_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    vk_test_create_buf(&env, 1u, 70u, 256u);
    vk_test_create_dsl_pl_1b(&env, 3u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 3u, 3u);
    vk_test_write_ds_buf(&env, 3u, 0u, 7u, 70u, 256u);
    vk_test_upload_shader(&env, 70u, kVkTestCsWriteConstSpv, (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u));

    for (uint32_t i = 1u; i <= 952u; i++) {
        vk_create_compute_pipe_pkt_t cp;
        bs_mem_zero(env.mem, &cp, sizeof(cp));
        cp.pso_slot = i; cp.pso_gen = 1u; cp.cs_mod_id = 70u; cp.pl_id = 3u;
        cp.fence_slot = VK_FENCE_NONE; cp.spec_count = 1u;
        cp.specs[0].constant_id = 99u; cp.specs[0].byte_size = 4u; cp.specs[0].value_u64 = i;
        env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp, (uint32_t)sizeof(cp), NULL, 0u, NULL);
    }
    vk_test_flush_pipelines(&env);

    uint32_t *outp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 70u, NULL);
    if (outp) *outp = 0u;

    uint8_t buf[256];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_bind_pipe(&cb, 952u, 1u);
    vk_cb_bind_ds(&cb, 0u, 3u, 3u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint32_t got = outp ? *outp : 0u;
    vk_test_env_destroy(&env);
    if (got != 0xCAFE1234u) {
        fprintf(stderr, "[FAIL] D2_CPSO_OVER_949_DISPATCH_GPU: cpso#952 got=0x%08x\n", got);
        return 1;
    }
    printf("[PASS] D2_CPSO_OVER_949_DISPATCH_GPU: 952 CPSOs created, overflow CPSO #952 dispatched exact (0x%08x)\n", got);
    return 0;
}

/* D3 (from test_vk_wave_d_unit D6a/D6d): Truncated BEGIN_RP_HOST / BEGIN_RENDERING_HOST /
 * BEGIN_PASS and u32-overflow PUSH_CONST (0xFFFFFFFC+4) rejected safely before valid GPU pass! */
static int test_d3_truncated_rp_and_push_const_overflow_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(&env, 80u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);

    struct { vk_wire_rp_att_t a; vk_wire_rp_sub_t s; } rp_raw;
    bs_mem_zero(env.mem, &rp_raw, sizeof(rp_raw));
    rp_raw.a.mtl_fmt = 37u; rp_raw.a.load_op = 1u;
    rp_raw.s.color_count = 1u; rp_raw.s.depth_att = -1; rp_raw.s.resolve_att = -1; rp_raw.s.depth_resolve_att = -1;
    vk_rp_ctrl_pkt_t rc;
    bs_mem_zero(env.mem, &rc, sizeof(rc));
    rc.op = VK_RP_CTRL_CREATE_RP; rc.id0 = 1u; rc.aux0 = 1u; rc.aux1 = 1u;
    rc.total_bytes = (uint32_t)sizeof(rp_raw);
    rc.data_ref.offset = vk_test_uma_stage(&env, &rp_raw, (uint32_t)sizeof(rp_raw));
    rc.data_ref.length = (uint32_t)sizeof(rp_raw);
    env.vk->exec_op(env.vk->ctx, VK_KIND_RP_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);

    vk_wire_fb_att_t fba;
    bs_mem_zero(env.mem, &fba, sizeof(fba));
    fba.tex_slot = 80u; fba.tex_gen = 1u; fba.mtl_fmt = 37u; fba.width = (uint16_t)W; fba.height = (uint16_t)H;
    bs_mem_zero(env.mem, &rc, sizeof(rc));
    rc.op = VK_RP_CTRL_CREATE_FB; rc.id0 = 1u; rc.aux0 = 1u; rc.aux1 = 1u; rc.aux2 = W; rc.aux3 = H;
    rc.total_bytes = (uint32_t)sizeof(fba);
    rc.data_ref.offset = vk_test_uma_stage(&env, &fba, (uint32_t)sizeof(fba));
    rc.data_ref.length = (uint32_t)sizeof(fba);
    env.vk->exec_op(env.vk->ctx, VK_KIND_RP_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);

    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));

    vk_cmd_begin_rp_host_t trp;
    bs_mem_zero(env.mem, &trp, sizeof(trp));
    trp.h.op = VK_CMD_BEGIN_RP_HOST; trp.h.size = (uint16_t)sizeof(trp);
    trp.rp_id = 1u; trp.fb_id = 1u; trp.area_w = W; trp.area_h = H;
    trp.clear_count = 1u; trp.override_att_count = 1u;
    vk_cb_emit(&cb, &trp, (uint32_t)sizeof(trp));

    vk_cmd_begin_rendering_host_t tdr;
    bs_mem_zero(env.mem, &tdr, sizeof(tdr));
    tdr.h.op = VK_CMD_BEGIN_RENDERING_HOST; tdr.h.size = (uint16_t)sizeof(tdr);
    tdr.area_w = W; tdr.area_h = H; tdr.color_count = 1u; tdr.has_depth = 1u;
    vk_cb_emit(&cb, &tdr, (uint32_t)sizeof(tdr));

    struct { vk_cmd_hdr_t h; uint32_t pad; } tbp = { { VK_CMD_BEGIN_PASS, 8u }, 0u };
    vk_cb_emit(&cb, &tbp, (uint32_t)sizeof(tbp));

    struct { vk_cmd_push_const_t pc; uint32_t v; } ovpc;
    bs_mem_zero(env.mem, &ovpc, sizeof(ovpc));
    ovpc.pc.h.op = VK_CMD_PUSH_CONST; ovpc.pc.h.size = (uint16_t)sizeof(ovpc);
    ovpc.pc.offset = 0xFFFFFFFCu; ovpc.pc.byte_len = 4u; ovpc.v = 0xDEADBEEFu;
    vk_cb_emit(&cb, &ovpc, (uint32_t)sizeof(ovpc));

    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 80u, 37u, W, H, green);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint8_t px[4] = { 0 };
    int ok = vk_test_read_pixel(&env, 80u, W, H, 16u, 16u, px);
    vk_test_env_destroy(&env);
    if (!ok || px[0] != 0u || px[1] != 255u || px[2] != 0u) {
        fprintf(stderr, "[FAIL] D3_TRUNCATED_RP_AND_PUSH_CONST_OVERFLOW_GPU: ok=%d rgb=(%u,%u,%u)\n", ok, px[0], px[1], px[2]);
        return 1;
    }
    printf("[PASS] D3_TRUNCATED_RP_AND_PUSH_CONST_OVERFLOW_GPU: truncated RPs + u32 push-const overflow safely rejected, green pass exact\n");
    return 0;
}

/* E1 (from test_vk_wave_e_unit E1b/E1c + E3a DRAW_INDIRECT): Sync2 SHADER_STORAGE_WRITE (1<<33)
 * barriers serialize chained compute SSBO writes, and TCS/TES + DRAW_INDIRECT barriers synchronize RT pass. */
static int test_e1_sync2_storage_write_and_tcs_tes_barrier_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    vk_test_create_buf(&env, 1u, 85u, 256u);
    vk_test_create_img(&env, 86u, W, H, 37u,
                       VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_STORAGE |
                       VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_create_dsl_pl_1b(&env, 5u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 5u, 5u);
    vk_test_write_ds_buf(&env, 5u, 0u, 7u, 85u, 256u);
    vk_test_upload_shader(&env, 85u, kVkTestCsAddOneSpv, (uint32_t)(sizeof(kVkTestCsAddOneSpv) / 4u));
    vk_test_upload_shader(&env, 86u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 87u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_compute_pso(&env, 5u, 5u, 85u);
    vk_test_create_gfx_pso(&env, 85u, 0u, 86u, 87u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    uint32_t *ssbo = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 85u, NULL);
    if (ssbo) *ssbo = 0u;

    uint8_t buf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_bind_pipe(&cb, 5u, 1u);
    vk_cb_bind_ds(&cb, 0u, 5u, 5u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    vk_cb_barrier(&cb, VK_WIRE_BARRIER_SYNC2_BIT, 0x800ull, 0x800ull,
                  (1ull << 33), (1ull << 32) | (1ull << 33), 1u, NULL, 0u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    vk_cb_barrier(&cb, VK_WIRE_BARRIER_SYNC2_BIT, 0x800ull, 0x800ull,
                  (1ull << 33), (1ull << 32) | (1ull << 33), 1u, NULL, 0u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);

    uint32_t img_slot = 86u;
    vk_cb_barrier(&cb, VK_WIRE_BARRIER_SYNC2_BIT, 0x800ull, 0x80ull, (1ull << 33), 0ull, 0u, &img_slot, 1u);
    vk_cb_barrier(&cb, 0u, 0x800ull, 0x10ull | 0x20ull /* TCS|TES */, 0ull, 0ull, 0u, &img_slot, 1u);
    vk_cb_barrier(&cb, 0u, 0x80ull, 0x2ull /* DRAW_INDIRECT */, 0ull, 0ull, 1u, NULL, 0u);
    vk_cb_draw_quad_pass(&cb, 86u, 37u, W, H, 85u, 0u, 0u);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint32_t cnt = ssbo ? *ssbo : 0u;
    uint8_t px[4] = { 0 };
    int ok = vk_test_read_pixel(&env, 86u, W, H, 16u, 16u, px);
    vk_test_env_destroy(&env);
    if (cnt != 3u || !ok || px[0] != 0u || px[1] != 255u || px[2] != 0u) {
        fprintf(stderr, "[FAIL] E1_SYNC2_STORAGE_WRITE_AND_TCS_TES_BARRIER_GPU: cnt=%u ok=%d rgb=(%u,%u,%u)\n",
                cnt, ok, px[0], px[1], px[2]);
        return 1;
    }
    printf("[PASS] E1_SYNC2_STORAGE_WRITE_AND_TCS_TES_BARRIER_GPU: 3x Sync2 SSBO dispatches=%u + TCS/TES/DI barriers + green RT exact\n", cnt);
    return 0;
}

/* E2 (from test_vk_wave_e_unit E2a/E2b/E5a): MRT superset & single-RT deferred passes quiesce
 * cleanly before frame-end, compute dispatch, FILL_BUF, UPDATE_BUF, COPY_BUF_TO_IMG, and CLEAR_IMG. */
static int test_e2_mrt_and_deferred_pass_quiesce_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    const uint32_t img_u = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC |
                           VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_SAMPLED;
    vk_test_create_img(&env, 90u, W, H, 37u, img_u);
    vk_test_create_img(&env, 91u, W, H, 37u, img_u);
    vk_test_create_buf(&env, 1u, 90u, 256u);
    vk_test_create_buf(&env, 2u, 91u, 4096u);
    vk_test_create_buf(&env, 3u, 92u, 256u);
    vk_test_create_dsl_pl_1b(&env, 6u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 6u, 6u);
    vk_test_write_ds_buf(&env, 6u, 0u, 7u, 90u, 256u);
    vk_test_upload_shader(&env, 90u, kVkTestCsAddOneSpv, (uint32_t)(sizeof(kVkTestCsAddOneSpv) / 4u));
    vk_test_create_compute_pso(&env, 6u, 6u, 90u);
    vk_test_flush_pipelines(&env);

    uint32_t *b0 = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 90u, NULL);
    uint32_t *b1 = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 91u, NULL);
    uint32_t *b2 = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 92u, NULL);
    if (b0) b0[0] = 10u;
    if (b2) b2[0] = 0u;

    vk_wire_dyn_att_t mrt_atts[2] = {
        vk_test_dyn_att(90u, 37u, W, H, 1u, 0u),
        vk_test_dyn_att(91u, 37u, W, H, 1u, 0u)
    };
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f }, blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    const float magenta[4] = { 1.0f, 0.0f, 1.0f, 1.0f };
    bs_mem_copy(env.mem, mrt_atts[0].clear_u, sizeof(mrt_atts[0].clear_u), red, 16u);
    bs_mem_copy(env.mem, mrt_atts[1].clear_u, sizeof(mrt_atts[1].clear_u), blue, 16u);

    uint8_t buf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, mrt_atts);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    mrt_atts[0].load_op = 0u; mrt_atts[1].load_op = 0u;
    uint32_t yellow_px[32u * 32u];
    for (uint32_t i = 0u; i < 32u * 32u; i++) yellow_px[i] = 0xFF00FFFFu;
    uint32_t yoff = vk_test_uma_stage(&env, yellow_px, (uint32_t)sizeof(yellow_px));

    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, mrt_atts); vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0ull, 0ull, 1u, NULL, 0u);
    vk_cb_bind_pipe(&cb, 6u, 1u); vk_cb_bind_ds(&cb, 0u, 6u, 6u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u);

    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, mrt_atts); vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0ull, 0ull, 1u, NULL, 0u);
    vk_cb_fill_buf(&cb, 92u, 64u, 0x12345678u);

    vk_cb_begin_dyn_load(&cb, 90u, 37u, W, H); vk_cb_end_rp(&cb);
    vk_cb_update_buf(&cb, 91u, yoff, (uint32_t)sizeof(yellow_px));

    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, mrt_atts); vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0ull, 0ull, 1u, NULL, 0u);
    vk_cb_copy_buf_to_img(&cb, 91u, 90u, W, H);

    vk_cb_begin_dyn_load(&cb, 91u, 37u, W, H); vk_cb_end_rp(&cb);
    vk_cb_clear_img(&cb, 91u, 37u, W, H, magenta);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint32_t v0 = b0 ? b0[0] : 0u, v1 = b1 ? b1[0] : 0u, v2 = b2 ? b2[0] : 0u;
    uint8_t p0[4] = { 0 }, p1[4] = { 0 };
    int ok0 = vk_test_read_pixel(&env, 90u, W, H, 16u, 16u, p0);
    int ok1 = vk_test_read_pixel(&env, 91u, W, H, 16u, 16u, p1);
    vk_test_env_destroy(&env);

    int c0_ok = ok0 && p0[0] == 255u && p0[1] == 255u && p0[2] == 0u;
    int c1_ok = ok1 && p1[0] == 255u && p1[1] == 0u   && p1[2] == 255u;
    if (cb.overflow || v0 != 11u || v1 != 0xFF00FFFFu || v2 != 0x12345678u || !c0_ok || !c1_ok) {
        fprintf(stderr, "[FAIL] E2_MRT_AND_DEFERRED_PASS_QUIESCE_GPU: ovf=%d b=(%u,0x%x,0x%x) c0=(%u,%u,%u) c1=(%u,%u,%u)\n",
                cb.overflow, v0, v1, v2, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
        return 1;
    }
    printf("[PASS] E2_MRT_AND_DEFERRED_PASS_QUIESCE_GPU: frame-end + compute + FILL/UPDATE/B2I/CLEAR quiesced exact\n");
    return 0;
}

/* E3 (from test_vk_wave_e_unit E4a): Stencil-only clear MUST reject MRT-subset & deferred-pass
 * coalescing — proven pixel-exact via fullscreen quad with stencil EQUAL 0x7A! */
static int test_e3_stencil_only_clear_no_coalesce_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(&env, 95u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_create_img(&env, 96u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_create_img(&env, 97u, W, H, 130u, VK_WIRE_IMG_USAGE_DEPTH_ATT | VK_WIRE_IMG_USAGE_SAMPLED);
    vk_test_upload_shader(&env, 95u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 96u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));

    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(env.mem, &gp, sizeof(gp));
    gp.vgpso_id = 95u; gp.vs_mod_id = 95u; gp.fs_mod_id = 96u;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)W; gp.vp_h = (float)H; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = W; gp.sc_h = H;
    gp.has_ds = 1u; gp.stencil_test_enable = 1u;
    gp.stencil_front.compare_op = 2u; /* EQUAL */
    gp.stencil_front.compare_mask = 0xFFu; gp.stencil_front.reference = 0x7Au;
    gp.stencil_back = gp.stencil_front;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    vk_test_create_gfx_pso_desc(&env, &gp);
    vk_test_flush_pipelines(&env);

    float d1 = 1.0f;
    vk_wire_dyn_att_t a_mrt[4] = {
        vk_test_dyn_att(95u, 37u, W, H, 1u, 0u),
        vk_test_dyn_att(96u, 37u, W, H, 1u, 0u),
        vk_test_dyn_att(97u, 130u, W, H, 1u, 0u),
        vk_test_dyn_att(97u, 130u, W, H, 1u, 0u),
    };
    bs_mem_copy(env.mem, &a_mrt[2].clear_u[0], 4u, &d1, 4u);
    a_mrt[3].clear_u[1] = 0x11u;

    vk_wire_dyn_att_t a_st7a[3] = {
        vk_test_dyn_att(95u, 37u, W, H, 0u, 0u),
        vk_test_dyn_att(97u, 130u, W, H, 0u, 0u),
        vk_test_dyn_att(97u, 130u, W, H, 1u, 0u),
    };
    a_st7a[2].clear_u[1] = 0x7Au;

    vk_wire_dyn_att_t a_single[3] = { a_mrt[1], a_mrt[2], a_mrt[3] };

    uint8_t buf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn(&cb, W, H, 2u, 1u, 1u, a_mrt); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn(&cb, W, H, 1u, 1u, 1u, a_st7a);
    vk_cb_bind_pipe(&cb, 95u, 0u); vk_cb_set_vp_sc(&cb, W, H); vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    a_st7a[0].tex_slot = 96u;
    vk_cb_begin_dyn(&cb, W, H, 1u, 1u, 1u, a_single); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn(&cb, W, H, 1u, 1u, 1u, a_st7a);
    vk_cb_bind_pipe(&cb, 95u, 0u); vk_cb_set_vp_sc(&cb, W, H); vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint8_t p0[4] = { 0 }, p1[4] = { 0 };
    int ok0 = vk_test_read_pixel(&env, 95u, W, H, 16u, 16u, p0);
    int ok1 = vk_test_read_pixel(&env, 96u, W, H, 16u, 16u, p1);
    vk_test_env_destroy(&env);

    int mrt_ok = ok0 && p0[0] == 0u && p0[1] == 255u && p0[2] == 0u;
    int def_ok = ok1 && p1[0] == 0u && p1[1] == 255u && p1[2] == 0u;
    if (cb.overflow || !mrt_ok || !def_ok) {
        fprintf(stderr, "[FAIL] E3_STENCIL_ONLY_CLEAR_NO_COALESCE_GPU: mrt=(%u,%u,%u) def=(%u,%u,%u)\n",
                p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
        return 1;
    }
    printf("[PASS] E3_STENCIL_ONLY_CLEAR_NO_COALESCE_GPU: MRT-subset & deferred-pass stencil-only clears broke coalescing (both green)\n");
    return 0;
}

static void s4_create_flagged_img(vk_test_env_t *env, uint32_t slot, uint32_t w, uint32_t h,
                                  uint32_t vk_fmt, uint32_t vk_usage, uint32_t vk_flags) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(env->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h;
    ip.pixel_format = vk_fmt; ip.mip_levels = 1u; ip.array_layers = 1u;
    ip.image_type = 1u; ip.reserved = 1u | (1u << 8);
    ip.vk_usage = vk_usage; ip.vk_flags = vk_flags;
    env->vk->exec_op(env->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(env, slot);
}

static uint64_t s4_assets_installed(const vk_test_env_t *env) {
    bs_core_stats_t st;
    bs_core_get_stats(env->core, &st);
    return st.assets_installed;
}

static uint32_t s4_resolve_gen(const vk_test_env_t *env, uint32_t vtex) {
    uint32_t slot = 0u, gen = 0u;
    (void)env->vk->resolve_tex_slot(env->vk->ctx, vtex, &slot, &gen);
    return gen;
}

/* S1 (from test_vk_stage3_obs_unit S3/S4 liveness): >64 dispatches (70) + >128 PUSH_DESC stops (140)
 * in one stream succeed dynamically; dead depth store before stops keeps memoryless, live store across stops demotes cleanly. */
static int test_s1_liveness_dynamic_caps_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    vk_test_create_buf(&env, 1u, 100u, 256u);
    s4_create_flagged_img(&env, 101u, W, H, 126u /* D32_SFLOAT */, VK_WIRE_IMG_USAGE_DEPTH_ATT, 0u);
    vk_test_create_dsl_pl_1b(&env, 10u, 7u /* SSBO */, 1u, 0x20u);
    vk_test_alloc_ds(&env, 10u, 10u);
    vk_test_write_ds_buf(&env, 10u, 0u, 7u, 100u, 256u);
    vk_test_upload_shader(&env, 100u, kVkTestCsAddOneSpv, (uint32_t)(sizeof(kVkTestCsAddOneSpv) / 4u));
    vk_test_create_compute_pso(&env, 10u, 10u, 100u);
    vk_test_flush_pipelines(&env);

    uint32_t *ssbo = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 100u, NULL);
    if (ssbo) *ssbo = 0u;

    /* Warm up compute descriptor heap so assets_installed delta tracks ONLY texture demotions. */
    uint32_t cap = 32768u;
    uint8_t *buf = (uint8_t *)bs_mem_host_calloc(env.mem, 1u, cap);
    if (!buf) { vk_test_env_destroy(&env); return 1; }
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, cap);
    vk_cb_bind_pipe(&cb, 10u, 1u);
    vk_cb_bind_ds(&cb, 0u, 10u, 10u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    if (ssbo) *ssbo = 0u;

    /* Phase A: Pass 1 (STORE_STORE) -> 70 dispatches (>64 old cap) -> Pass 2 (CLEAR+DONT_CARE).
     * Liveness proves Pass 1 depth is overwritten before any read/stop -> stays memoryless (0 recreates)! */
    uint64_t a0 = s4_assets_installed(&env);
    vk_cb_init(&cb, env.mem, buf, cap);
    vk_wire_dyn_att_t d_st = vk_test_dyn_att(101u, 126u, W, H, 1u, 0u);
    vk_wire_dyn_att_t d_dc = vk_test_dyn_att(101u, 126u, W, H, 1u, 1u);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d_st); vk_cb_end_rp(&cb);
    vk_cb_bind_pipe(&cb, 10u, 1u);
    vk_cb_bind_ds(&cb, 0u, 10u, 10u, 1u);
    for (uint32_t i = 0u; i < 70u; i++) {
        vk_cb_dispatch(&cb, 1u, 1u, 1u);
        vk_cb_barrier(&cb, VK_WIRE_BARRIER_SYNC2_BIT, 0x800ull, 0x800ull,
                      (1ull << 33), (1ull << 32) | (1ull << 33), 1u, NULL, 0u);
    }
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d_dc); vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    int dead_kept_memless = (s4_assets_installed(&env) == a0);

    /* Phase B: Pass 1 (STORE_STORE) -> 140 PUSH_DESC stops (>128 old cap) -> rebind DS & dispatch #71 -> Pass 2.
     * Stops block dead-store elision -> memoryless depth MUST lazily demote (assets_installed increases)! */
    uint64_t a1 = s4_assets_installed(&env);
    vk_cb_init(&cb, env.mem, buf, cap);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d_st); vk_cb_end_rp(&cb);
    for (uint32_t i = 0u; i < 140u; i++) {
        vk_cmd_push_desc_host_t pd;
        bs_mem_zero(env.mem, &pd, sizeof(pd));
        pd.h.op = VK_CMD_PUSH_DESC_HOST; pd.h.size = (uint16_t)sizeof(pd);
        pd.pl_id = 10u; pd.bind_point = 1u;
        vk_cb_emit(&cb, &pd, (uint32_t)sizeof(pd));
    }
    vk_cb_bind_pipe(&cb, 10u, 1u);
    vk_cb_bind_ds(&cb, 0u, 10u, 10u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d_dc); vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    int stops_demoted = (s4_assets_installed(&env) > a1);

    uint32_t cnt = ssbo ? *ssbo : 0u;
    bs_mem_host_free(env.mem, buf);
    vk_test_env_destroy(&env);

    if (cb.overflow || cnt != 71u || !dead_kept_memless || !stops_demoted) {
        fprintf(stderr, "[FAIL] S1_LIVENESS_DYNAMIC_CAPS_GPU: ovf=%d cnt=%u dead_kept=%d stops_dem=%d\n",
                cb.overflow, cnt, dead_kept_memless, stops_demoted);
        return 1;
    }
    printf("[PASS] S1_LIVENESS_DYNAMIC_CAPS_GPU: 70+1 dispatches=%u, dead-depth kept memoryless, 140 PUSH_DESC stops demoted exact\n",
           cnt);
    return 0;
}

/* S2 (from test_vk_stage3_obs_unit S3/S4 DAG): 3-pass DAG inversion with SET_VIEWPORT state-restore
 * (dag_len > dag_prefix) preserves WAW order on t0, viewport isolation on t2, and unscheduled compute tail! */
static int test_s2_dag_reorder_state_restore_and_tail_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 64u, H = 64u;
    const uint32_t rt_u = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    vk_test_create_img(&env, 105u, W, H, 37u, rt_u);
    vk_test_create_img(&env, 106u, W, H, 37u, rt_u);
    vk_test_create_buf(&env, 1u, 107u, 256u);
    vk_test_create_dsl_pl_1b(&env, 11u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 11u, 11u);
    vk_test_write_ds_buf(&env, 11u, 0u, 7u, 107u, 256u);
    vk_test_upload_shader(&env, 105u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 106u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 107u, kVkTestCsWriteConstSpv, (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u));
    vk_test_create_gfx_pso(&env, 105u, 0u, 105u, 106u, 37u, W, H);
    vk_test_create_compute_pso(&env, 11u, 11u, 107u);
    vk_test_flush_pipelines(&env);

    uint32_t *ssbo = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 107u, NULL);
    if (ssbo) *ssbo = 0u;

    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    const float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    uint8_t buf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));

    /* Pass 0: clear t0 Red (lvl 0) */
    vk_cb_begin_dyn_clear(&cb, 105u, 37u, W, H, red);
    vk_cb_end_rp(&cb);
    /* Pass 1: WAW conflict on t0 -> clear Blue (lvl 1), no viewport change */
    vk_cb_begin_dyn_clear(&cb, 105u, 37u, W, H, blue);
    vk_cb_end_rp(&cb);
    /* Pass 2: independent t2 -> clear Black, SET_VIEWPORT bottom half, draw Green -> triggers [0,2,1] + VP restore */
    vk_cb_begin_dyn_clear(&cb, 106u, 37u, W, H, black);
    vk_cb_bind_pipe(&cb, 105u, 0u);
    vk_cb_set_vp(&cb, 0.0f, (float)(H / 2u), (float)W, (float)(H / 2u), W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    /* Unscheduled compute tail after dag_prefix */
    vk_cb_bind_pipe(&cb, 11u, 1u);
    vk_cb_bind_ds(&cb, 0u, 11u, 11u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint8_t p_t0[4] = { 0 }, p_t2_top[4] = { 0 }, p_t2_bot[4] = { 0 };
    int ok0 = vk_test_read_pixel(&env, 105u, W, H, 32u, 32u, p_t0);
    int ok1 = vk_test_read_pixel(&env, 106u, W, H, 32u, 16u, p_t2_top);
    int ok2 = vk_test_read_pixel(&env, 106u, W, H, 32u, 48u, p_t2_bot);
    uint32_t tail_val = ssbo ? *ssbo : 0u;
    vk_test_env_destroy(&env);

    int ok = !cb.overflow && ok0 && ok1 && ok2 &&
             p_t0[0] == 0u && p_t0[1] == 0u && p_t0[2] == 255u &&
             p_t2_top[1] == 0u && p_t2_bot[1] == 255u &&
             tail_val == 0xCAFE1234u;
    if (!ok) {
        fprintf(stderr, "[FAIL] S2_DAG_REORDER_STATE_RESTORE_AND_TAIL_GPU: t0=(%u,%u,%u) t2_g=(%u,%u) tail=0x%08x\n",
                p_t0[0], p_t0[1], p_t0[2], p_t2_top[1], p_t2_bot[1], tail_val);
        return 1;
    }
    printf("[PASS] S2_DAG_REORDER_STATE_RESTORE_AND_TAIL_GPU: WAW t0=blue, t2 bottom=green, tail=0x%08x exact\n", tail_val);
    return 0;
}

/* S3 (from test_vk_stage3_obs_unit S3/S4 pass coalesce + >128 pass stream):
 * Attachment-only barriers preserve single-RT & MRT pass coalescing, FRAGMENT_SHADER barriers &
 * mismatched MRT shapes break coalescing, and 132 passes execute cleanly without truncation. */
static int test_s3_pass_coalesce_att_barrier_and_mrt_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    const uint32_t rt_u = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    for (uint32_t s = 110u; s <= 112u; s++) vk_test_create_img(&env, s, W, H, 37u, rt_u);
    vk_test_create_sampler(&env, 12u);
    vk_test_create_dsl_pl_1b(&env, 12u, 1u /* CIS */, 1u, 0x10u);
    vk_test_alloc_ds(&env, 12u, 12u);
    vk_test_write_ds_img(&env, 12u, 0u, 0u, 1u, 110u, 12u);
    vk_test_upload_shader(&env, 110u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 111u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 112u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_create_gfx_pso(&env, 110u, 0u, 110u, 111u, 37u, W, H);
    vk_test_create_gfx_pso(&env, 111u, 12u, 110u, 112u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    bs_core_stats_t st0, st1;
    bs_core_get_stats(env.core, &st0);

    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    const float yellow[4] = { 1.0f, 1.0f, 0.0f, 1.0f };
    const float cyan[4] = { 0.0f, 1.0f, 1.0f, 1.0f };
    uint32_t c0_slot = 110u;

    uint8_t buf[4096];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    /* 1. Single-RT c0 clear Red -> attachment-only barrier -> load c0 & draw right half Green (MUST coalesce!) */
    vk_cb_begin_dyn_clear(&cb, 110u, 37u, W, H, red); vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x400ull, 0x100ull, 0x180ull, 0u, &c0_slot, 1u);
    vk_cb_begin_dyn_load(&cb, 110u, 37u, W, H);
    vk_cb_bind_pipe(&cb, 110u, 0u);
    vk_cb_set_vp(&cb, (float)(W / 2u), 0.0f, (float)(W / 2u), (float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    /* 2. FRAGMENT_SHADER barrier breaks deferred pass -> sample c0 into c1 */
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0x100ull, 0x20ull, 0u, &c0_slot, 1u);
    vk_cb_draw_quad_pass(&cb, 111u, 37u, W, H, 111u, 12u, 12u);
    /* 3. Identical MRT (c0, c2) -> attachment-only barrier -> identical MRT (c0, c2) (MUST coalesce!) */
    vk_wire_dyn_att_t m1[2] = { vk_test_dyn_att(110u, 37u, W, H, 1u, 0u), vk_test_dyn_att(112u, 37u, W, H, 1u, 0u) };
    bs_mem_copy(env.mem, m1[0].clear_u, 16u, blue, 16u);
    bs_mem_copy(env.mem, m1[1].clear_u, 16u, yellow, 16u);
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, m1); vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x400ull, 0x100ull, 0x180ull, 0u, &c0_slot, 1u);
    m1[0].load_op = 0u; m1[1].load_op = 0u;
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, m1); vk_cb_end_rp(&cb);
    /* 4. Mismatched MRT (c0, c1) clears c0 Cyan while leaving c2 Yellow */
    vk_wire_dyn_att_t m2[2] = { vk_test_dyn_att(110u, 37u, W, H, 1u, 0u), vk_test_dyn_att(111u, 37u, W, H, 0u, 0u) };
    bs_mem_copy(env.mem, m2[0].clear_u, 16u, cyan, 16u);
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, m2); vk_cb_end_rp(&cb);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    bs_core_get_stats(env.core, &st1);

    uint8_t c1_l[4] = { 0 }, c1_r[4] = { 0 }, c0_p[4] = { 0 }, c2_p[4] = { 0 };
    int ok = !cb.overflow &&
             vk_test_read_pixel(&env, 111u, W, H, 8u, 16u, c1_l) &&
             vk_test_read_pixel(&env, 111u, W, H, 24u, 16u, c1_r) &&
             vk_test_read_pixel(&env, 110u, W, H, 16u, 16u, c0_p) &&
             vk_test_read_pixel(&env, 112u, W, H, 16u, 16u, c2_p);
    uint64_t passes_delta = st1.passes_opened - st0.passes_opened;

    /* Also exercise >128 render passes (132) in a single stream cleanly */
    uint32_t big_cap = 32768u;
    uint8_t *big = (uint8_t *)bs_mem_host_calloc(env.mem, 1u, big_cap);
    vk_cb_init(&cb, env.mem, big, big_cap);
    for (uint32_t i = 0u; i < 132u; i++) {
        vk_cb_begin_dyn_load(&cb, 112u, 37u, W, H);
        vk_cb_end_rp(&cb);
    }
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    bs_mem_host_free(env.mem, big);
    vk_test_env_destroy(&env);

    int px_ok = ok && !cb.overflow && passes_delta <= 4ull &&
                c1_l[0] == 255u && c1_l[1] == 0u &&
                c1_r[0] == 0u && c1_r[1] == 255u &&
                c0_p[0] == 0u && c0_p[1] == 255u && c0_p[2] == 255u &&
                c2_p[0] == 255u && c2_p[1] == 255u && c2_p[2] == 0u;
    if (!px_ok) {
        fprintf(stderr, "[FAIL] S3_PASS_COALESCE_ATT_BARRIER_AND_MRT_GPU: passes=%llu c1L=(%u,%u) c1R=(%u,%u) c0=(%u,%u,%u) c2=(%u,%u,%u)\n",
                (unsigned long long)passes_delta, c1_l[0], c1_l[1], c1_r[0], c1_r[1],
                c0_p[0], c0_p[1], c0_p[2], c2_p[0], c2_p[1], c2_p[2]);
        return 1;
    }
    printf("[PASS] S3_PASS_COALESCE_ATT_BARRIER_AND_MRT_GPU: 6 Vulkan passes -> %llu Metal passes + 132-pass stream + pixels exact\n",
           (unsigned long long)passes_delta);
    return 0;
}

/* S4 (from test_vk_stage3_obs_unit S4_PRESCAN_DYNAMIC_PREBINDS): >64 PUSH_CONST pre-binds (80)
 * + >128 DRAW_INDEXED_INDIRECT_COUNT draws (140) in one pass render exact push-const #80 color! */
static int test_s4_prescan_dynamic_prebinds_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(&env, 120u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_create_buf(&env, 1u, 121u, 4096u);
    vk_test_create_buf(&env, 2u, 122u, 256u);
    vk_test_create_buf(&env, 3u, 123u, 256u);
    vk_test_upload_shader(&env, 120u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 121u, kVkTestFsPushConstColorSpv, (uint32_t)(sizeof(kVkTestFsPushConstColorSpv) / 4u));
    vk_test_create_gfx_pso(&env, 120u, 0u, 120u, 121u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    uint32_t *ind = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 121u, NULL);
    uint32_t *cnt = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 122u, NULL);
    uint16_t *idx = (uint16_t *)env.vk->map_buffer_uma(env.vk->ctx, 123u, NULL);
    if (ind) { ind[0] = 3u; ind[1] = 1u; ind[2] = 0u; ind[3] = 0u; ind[4] = 0u; }
    if (cnt) { cnt[0] = 1u; }
    if (idx) { idx[0] = 0u; idx[1] = 1u; idx[2] = 2u; }

    uint32_t cap = 32768u;
    uint8_t *buf = (uint8_t *)bs_mem_host_calloc(env.mem, 1u, cap);
    if (!buf) { vk_test_env_destroy(&env); return 1; }
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, cap);

    vk_cb_begin_dyn_clear(&cb, 120u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 120u, 0u);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cmd_bind_ib_t ib;
    bs_mem_zero(env.mem, &ib, sizeof(ib));
    ib.h.op = VK_CMD_BIND_IB; ib.h.size = (uint16_t)sizeof(ib);
    ib.slot = 123u; ib.gen = 1u; ib.index_type = 0u; /* UINT16 */
    vk_cb_emit(&cb, &ib, (uint32_t)sizeof(ib));
    for (uint32_t i = 1u; i <= 80u; i++) {
        struct { vk_cmd_push_const_t pc; uint32_t val; } pkt;
        bs_mem_zero(env.mem, &pkt, sizeof(pkt));
        pkt.pc.h.op = VK_CMD_PUSH_CONST; pkt.pc.h.size = (uint16_t)sizeof(pkt);
        pkt.pc.offset = 0u; pkt.pc.byte_len = 4u; pkt.val = i;
        vk_cb_emit(&cb, &pkt, (uint32_t)sizeof(pkt));
    }
    for (uint32_t i = 0u; i < 140u; i++) {
        vk_cmd_draw_indirect_count_t ic;
        bs_mem_zero(env.mem, &ic, sizeof(ic));
        ic.h.op = VK_CMD_DRAW_INDEXED_INDIRECT_COUNT; ic.h.size = (uint16_t)sizeof(ic);
        ic.buf_slot = 121u; ic.buf_gen = 1u; ic.cnt_slot = 122u; ic.cnt_gen = 1u;
        ic.max_draw_count = 1u; ic.stride = 24u;
        vk_cb_emit(&cb, &ic, (uint32_t)sizeof(ic));
    }
    vk_cb_end_rp(&cb);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint8_t px[4] = { 0 };
    int ok = !cb.overflow && vk_test_read_pixel(&env, 120u, W, H, 16u, 16u, px) &&
             px[0] == 255u && px[1] == 0u && px[2] == 0u;
    bs_mem_host_free(env.mem, buf);
    vk_test_env_destroy(&env);
    if (!ok) {
        fprintf(stderr, "[FAIL] S4_PRESCAN_DYNAMIC_PREBINDS_GPU: ovf=%d rgb=(%u,%u,%u)\n",
                cb.overflow, px[0], px[1], px[2]);
        return 1;
    }
    printf("[PASS] S4_PRESCAN_DYNAMIC_PREBINDS_GPU: 80 PUSH_CONST + 140 DRAW_INDEXED_INDIRECT_COUNT rendered pc=80 red exact\n");
    return 0;
}

/* S5 (Kind 1 Anvil Texture Policy):
 * Pure DEPTH_ATT starts immediate memoryless and stays memoryless on dead stores; SAMPLED &
 * TRANSFER_DST|MUTABLE_FMT RTs start Private lossless (0 frame-0 recreates on upload/DS/store),
 * full-range alias views keep zero recreates, STORAGE stays Private, and a 2-frame clean
 * transient-only SAMPLED RT auto-promotes to memoryless on Frame 3. */
static int test_s5_memless_promote_and_demote_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    s4_create_flagged_img(&env, 130u, W, H, 126u, VK_WIRE_IMG_USAGE_DEPTH_ATT, 0u);
    s4_create_flagged_img(&env, 131u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED, 0u);
    s4_create_flagged_img(&env, 132u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED, 0u);
    s4_create_flagged_img(&env, 133u, W, H, 37u,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                          VK_WIRE_IMG_CREATE_MUTABLE_FMT);
    s4_create_flagged_img(&env, 134u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_STORAGE, 0u);
    vk_test_create_img(&env, 135u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    s4_create_flagged_img(&env, 137u, W, H, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED, 0u);
    vk_test_create_sampler(&env, 13u);
    vk_test_create_dsl_pl_1b(&env, 13u, 1u, 1u, 0x10u);
    vk_test_alloc_ds(&env, 13u, 13u);
    vk_test_upload_shader(&env, 130u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 131u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_create_gfx_pso(&env, 130u, 13u, 130u, 131u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    /* 1. Full-range same-format alias view on MUTABLE_FMT image MUST stay zero-recreate */
    uint64_t a0 = s4_assets_installed(&env);
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 136u; vp.gen = 1u; vp.src_slot = 133u; vp.src_gen = 1u;
    vp.pixel_format = 37u; vp.tex_type = 1u; vp.mip_count = 1u; vp.layer_count = 1u; vp.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 136u);
    int alias_kept = (s4_assets_installed(&env) == a0);

    /* 2. UPLOAD_IMAGE on TRANSFER_DST|MUTABLE_FMT RT starts Private (0 recreates) & lands pixels */
    uint32_t blue_buf[32u * 32u];
    for (uint32_t i = 0u; i < 32u * 32u; i++) blue_buf[i] = 0xFFFF0000u; /* RGBA8 Blue */
    uint64_t a1 = s4_assets_installed(&env);
    vk_upload_img_pkt_t up;
    bs_mem_zero(env.mem, &up, sizeof(up));
    up.slot = 133u; up.gen = 1u; up.width = W; up.height = H; up.depth = 1u;
    up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(&env, blue_buf, (uint32_t)sizeof(blue_buf));
    up.data_ref.length = (uint32_t)sizeof(blue_buf);
    env.vk->exec_op(env.vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);
    int upload_zero_recreate = (s4_assets_installed(&env) == a1 && s4_resolve_gen(&env, 133u) == 1u);

    /* 3. Binding c2 to SAMPLED_IMAGE DS starts Private (0 recreates, clears MEMLESS_CAND) */
    uint64_t a2 = s4_assets_installed(&env);
    vk_test_write_ds_img(&env, 13u, 0u, 0u, 1u, 132u, 13u);
    int ds_zero_recreate = (s4_assets_installed(&env) == a2 && s4_resolve_gen(&env, 132u) == 1u);

    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    uint8_t buf[2048];
    vk_cb_t cb;

    /* Warm up cmdbuf descriptor/BDA table boot so 4a delta tracks ONLY texture state. */
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_set_vp_sc(&cb, W, H);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    /* 4a. Dead depth store overwritten by DONT_CARE -> stays immediate memoryless (0 recreates!) */
    uint64_t a3 = s4_assets_installed(&env);
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_wire_dyn_att_t d1 = vk_test_dyn_att(130u, 126u, W, H, 1u, 0u);
    vk_wire_dyn_att_t d2 = vk_test_dyn_att(130u, 126u, W, H, 1u, 1u);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d1); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d2); vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    int depth_kept = (s4_assets_installed(&env) == a3 && s4_resolve_gen(&env, 130u) == 1u);

    /* 4b. STORAGE RT live STORE_STORE -> already Private lossless (0 recreates, phys_gen stays 1!) */
    uint64_t a4 = s4_assets_installed(&env);
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 134u, 37u, W, H, red); vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    int st_kept = (s4_assets_installed(&env) == a4 && s4_resolve_gen(&env, 134u) == 1u);

    /* 4c. Live STORE_STORE on SAMPLED c1 -> stays Private lossless (0 recreates, gen stays 1)! */
    uint64_t a5 = s4_assets_installed(&env);
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 131u, 37u, W, H, red); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 132u, 37u, W, H, green); vk_cb_end_rp(&cb);
    uint32_t s132 = 132u;
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0x100ull, 0x20ull, 0u, &s132, 1u);
    vk_cb_draw_quad_pass(&cb, 135u, 37u, W, H, 130u, 13u, 13u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    int c1_zero_recreate = (s4_assets_installed(&env) == a5 && s4_resolve_gen(&env, 131u) == 1u);

    /* 4d. Transient-only SAMPLED RT 137u auto-promotes to memoryless after 2 clean frames (Frame 3)! */
    for (uint32_t f = 0u; f < 3u; f++) {
        vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
        vk_wire_dyn_att_t ct = vk_test_dyn_att(137u, 37u, W, H, 1u, 1u);
        vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &ct); vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&env);
    }
    int hist_promoted = (s4_resolve_gen(&env, 137u) == 2u);

    uint8_t p_up[4] = { 0 }, p_c1[4] = { 0 }, p_c2[4] = { 0 };
    int ok_up = vk_test_read_pixel(&env, 133u, W, H, 16u, 16u, p_up) && p_up[0] == 0u && p_up[2] == 255u;
    int ok_c1 = vk_test_read_pixel(&env, 131u, W, H, 16u, 16u, p_c1) && p_c1[0] == 255u && p_c1[1] == 0u;
    int ok_c2 = vk_test_read_pixel(&env, 135u, W, H, 16u, 16u, p_c2) && p_c2[1] == 255u && p_c2[0] == 0u;
    vk_test_env_destroy(&env);

    if (cb.overflow || !alias_kept || !upload_zero_recreate || !ds_zero_recreate ||
        !depth_kept || !c1_zero_recreate || !st_kept || !hist_promoted || !ok_up || !ok_c1 || !ok_c2) {
        fprintf(stderr, "[FAIL] S5_MEMLESS_PROMOTE_AND_DEMOTE_GPU: alias=%d up0=%d ds0=%d d_k=%d c10=%d st_k=%d prom=%d px=(%d,%d,%d)\n",
                alias_kept, upload_zero_recreate, ds_zero_recreate, depth_kept, c1_zero_recreate,
                st_kept, hist_promoted, ok_up, ok_c1, ok_c2);
        return 1;
    }
    printf("[PASS] S5_MEMLESS_PROMOTE_AND_DEMOTE_GPU: 0 frame-0 recreates on SAMPLED/TRANSFER RTs; dead-depth immediate memoryless; 2-frame transient RT promoted\n");
    return 0;
}

/* S6 (F6 RCA): Wrapping the dynamic MTLLibrary ring (>7952 slots) concurrently without flushing
 * must NEVER overwrite in-flight library slots, and late pass-compatible format variants
 * (RGBA8 -> RGBA16F) must recompile dead library generations cleanly with 0 Metal compile failures! */
static int test_s6_lib_ring_wrap_and_compat_variant_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    vk_test_create_img(&env, 140u, W, H, 37u, usage); /* RGBA8_UNORM */
    vk_test_create_img(&env, 141u, W, H, 97u, usage); /* RGBA16F */
    vk_test_create_buf(&env, 1u, 140u, 256u);
    vk_test_create_dsl_pl_1b(&env, 14u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 14u, 14u);
    vk_test_write_ds_buf(&env, 14u, 0u, 7u, 140u, 256u);

    vk_test_upload_shader(&env, 140u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 141u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 142u, kVkTestCsWriteConstSpv, (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u));
    vk_test_create_gfx_pso(&env, 140u, 0u, 140u, 141u, 37u, W, H);
    vk_test_flush_pipelines(&env);

    /* 1. Materialize base RGBA8 graphics PSO (allocates initial dynamic VS/FS library slots). */
    uint8_t cbuf[4096];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 140u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 140u, 0u);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    /* 2. Materialize 8,050 distinct compute library slots concurrently (wraps both old 1,800 and new 7,952 ring!). */
    const uint32_t kWrapCount = 8050u;
    for (uint32_t i = 1u; i <= kWrapCount; i++) {
        vk_create_compute_pipe_pkt_t cp;
        bs_mem_zero(env.mem, &cp, sizeof(cp));
        cp.pso_slot = i; cp.pso_gen = 1u; cp.cs_mod_id = 142u; cp.pl_id = 14u;
        cp.fence_slot = VK_FENCE_NONE; cp.spec_count = 1u;
        cp.specs[0].constant_id = 99u; cp.specs[0].byte_size = 4u; cp.specs[0].value_u64 = i;
        env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp, (uint32_t)sizeof(cp), NULL, 0u, NULL);
    }
    for (uint32_t base = 1u; base <= kWrapCount; base += 200u) {
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        uint32_t end = (base + 200u <= kWrapCount) ? (base + 200u) : (kWrapCount + 1u);
        for (uint32_t i = base; i < end; i++) {
            vk_cb_bind_pipe(&cb, i, 1u);
        }
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    }
    vk_test_flush_pipelines(&env);

    /* 3. Now draw base graphics PSO 140 onto an RGBA16F pass -> triggers vk_pso_mgr_resolve_pass_compat
     *    AFTER its original vs_lib_slot / fs_lib_slot wrapped to a higher generation! */
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cb_begin_dyn_clear(&cb, 141u, 97u, W, H, NULL);
        vk_cb_bind_pipe(&cb, 140u, 0u);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&env);
        if (pass == 0u) vk_test_flush_pipelines(&env);
    }

    p_vk_shader_stats_t ss;
    bs_mem_zero(env.mem, &ss, sizeof(ss));
    (void)vk_test_get_shader_stats(&env, &ss);
    float px16[4] = { 0 };
    int ok_px = vk_test_read_pixel_f16(&env, 141u, W, H, 16u, 16u, px16) &&
                px16[0] < 0.05f && px16[1] > 0.95f && px16[2] < 0.05f;
    int ok_stats = (ss.metal_compile_failed == 0u && ss.rejected == 0u && ss.silent_drops == 0u);
    if (!ok_px || !ok_stats) {
        fprintf(stderr, "[FAIL] S6_LIB_RING_WRAP_AND_COMPAT_VARIANT_GPU: px=(%.2f,%.2f,%.2f) metal_fail=%u rej=%u drops=%u\n",
                px16[0], px16[1], px16[2], ss.metal_compile_failed, ss.rejected, ss.silent_drops);
        env.allow_shader_rejects = 1;
        vk_test_env_destroy(&env);
        return 1;
    }
    vk_test_env_destroy(&env);
    printf("[PASS] S6_LIB_RING_WRAP_AND_COMPAT_VARIANT_GPU: %u lib-ring wraps + late RGBA16F variant exact green=(%.2f,%.2f,%.2f) with 0 failures\n",
           kWrapCount, px16[0], px16[1], px16[2]);
    return 0;
}

static void s7_create_pipe(vk_test_env_t *e, uint32_t pso_id, uint32_t vs_mod, uint32_t fs_mod,
                           uint32_t w, uint32_t h, uint32_t cull_mode, uint32_t front_face,
                           uint32_t spec_val) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_raster = 1u; gp.cull_mode = cull_mode; gp.front_face = front_face;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    if (spec_val != 0u) {
        gp.vs_spec_count = 1u;
        gp.vs_specs[0].constant_id = 99u;
        gp.vs_specs[0].byte_size   = 4u;
        gp.vs_specs[0].value_u64   = spec_val;
    }
    vk_test_create_gfx_pso_desc(e, &gp);
}

/* S7 (Slice 2.5 RCA): Unified negative-viewport flip_y & winding correctness:
 *   1. >20 pipelines (24) created BEFORE first neg-VP -> pipeline #20 renders top-half exact
 *      via pre-pass BindPipeline -> SetViewport(neg) -> BeginRenderPass -> Draw.
 *   2. Negative-VP culling/winding: CCW+CULL_BACK visible (top green), CW+CULL_BACK culled.
 *   3. Dual-polarity on SAME pipeline: Pos -> Neg -> Pos + intra-pass Pos+Neg exact pixels! */
static int test_s7_neg_vp_polarity_and_winding_gpu(void) {
    const uint32_t W = 64u, H = 64u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    uint8_t cbuf[2048];
    vk_cb_t cb;

    /* Part 1 & 2: 24 early pipelines before first neg-VP + pre-pass bind + winding/cull */
    vk_test_env_t env1;
    if (!vk_test_env_boot(&env1, 0u)) { vk_test_env_destroy(&env1); return 1; }
    vk_test_create_img(&env1, 150u, W, H, 37u, usage);
    vk_test_create_img(&env1, 151u, W, H, 37u, usage);
    vk_test_create_img(&env1, 152u, W, H, 37u, usage);
    vk_test_upload_shader(&env1, 1u, kVkTestVsUpperHalfSpv, (uint32_t)(sizeof(kVkTestVsUpperHalfSpv) / 4u));
    vk_test_upload_shader(&env1, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    for (uint32_t i = 1u; i <= 24u; i++) {
        s7_create_pipe(&env1, i, 1u, 2u, W, H, 0u /* CULL_NONE */, 0u /* CCW */, i);
    }
    s7_create_pipe(&env1, 25u, 1u, 2u, W, H, 2u /* CULL_BACK */, 0u /* FRONT_CCW */, 25u);
    s7_create_pipe(&env1, 26u, 1u, 2u, W, H, 2u /* CULL_BACK */, 1u /* FRONT_CW  */, 26u);
    vk_test_flush_pipelines(&env1);

    /* Pre-pass BindPipeline(20) -> SetViewport(neg) -> BeginRenderPass -> Draw */
    vk_cb_init(&cb, env1.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_bind_pipe(&cb, 20u, 0u);
    vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_begin_dyn_clear(&cb, 150u, 37u, W, H, NULL);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    /* Winding under neg-VP: pipe 25 (CCW+CULL_BACK -> visible), pipe 26 (CW+CULL_BACK -> culled) */
    vk_cb_begin_dyn_clear(&cb, 151u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 25u, 0u);
    vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 152u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 26u, 0u);
    vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env1.vk->exec_cmdbuf(env1.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env1);
    vk_test_flush_pipelines(&env1);

    uint8_t p20_t[4] = { 0 }, p20_b[4] = { 0 }, ccw_t[4] = { 0 }, ccw_b[4] = { 0 };
    uint8_t cw_t[4]  = { 0 }, cw_b[4]  = { 0 };
    int ok1 = vk_test_read_pixel(&env1, 150u, W, H, 32u, 16u, p20_t) &&
              vk_test_read_pixel(&env1, 150u, W, H, 32u, 48u, p20_b) &&
              vk_test_read_pixel(&env1, 151u, W, H, 32u, 16u, ccw_t) &&
              vk_test_read_pixel(&env1, 151u, W, H, 32u, 48u, ccw_b) &&
              vk_test_read_pixel(&env1, 152u, W, H, 32u, 16u, cw_t) &&
              vk_test_read_pixel(&env1, 152u, W, H, 32u, 48u, cw_b) &&
              p20_t[1] > 200u && p20_b[1] < 10u &&
              ccw_t[1] > 200u && ccw_b[1] < 10u &&
              cw_t[1]  < 10u  && cw_b[1]  < 10u;
    p_vk_shader_stats_t ss1;
    bs_mem_zero(env1.mem, &ss1, sizeof(ss1));
    (void)vk_test_get_shader_stats(&env1, &ss1);
    vk_test_env_destroy(&env1);

    /* Part 3: Dual-polarity on SAME pipeline (Pos -> Neg -> Pos + intra-pass Pos+Neg) */
    vk_test_env_t env2;
    if (!vk_test_env_boot(&env2, 0u)) { vk_test_env_destroy(&env2); return 1; }
    for (uint32_t s = 160u; s <= 163u; s++) vk_test_create_img(&env2, s, W, H, 37u, usage);
    vk_test_upload_shader(&env2, 1u, kVkTestVsUpperHalfSpv, (uint32_t)(sizeof(kVkTestVsUpperHalfSpv) / 4u));
    vk_test_upload_shader(&env2, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    s7_create_pipe(&env2, 1u, 1u, 2u, W, H, 0u, 0u, 0u);
    vk_test_flush_pipelines(&env2);

    vk_cb_init(&cb, env2.mem, cbuf, (uint32_t)sizeof(cbuf));
    /* Draw 1: Positive VP -> bottom green */
    vk_cb_begin_dyn_clear(&cb, 160u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    /* Draw 2: Negative VP -> top green (same pipeline 1!) */
    vk_cb_begin_dyn_clear(&cb, 161u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    /* Draw 3: Positive VP again -> bottom green (same pipeline 1!) */
    vk_cb_begin_dyn_clear(&cb, 162u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    /* Draw 4: Intra-pass switch Pos -> Neg on same pipeline 1 -> BOTH halves green! */
    vk_cb_begin_dyn_clear(&cb, 163u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env2.vk->exec_cmdbuf(env2.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env2);
    vk_test_flush_pipelines(&env2);

    uint8_t d1_t[4] = { 0 }, d1_b[4] = { 0 }, d2_t[4] = { 0 }, d2_b[4] = { 0 };
    uint8_t d3_t[4] = { 0 }, d3_b[4] = { 0 }, d4_t[4] = { 0 }, d4_b[4] = { 0 };
    int ok2 = vk_test_read_pixel(&env2, 160u, W, H, 32u, 16u, d1_t) &&
              vk_test_read_pixel(&env2, 160u, W, H, 32u, 48u, d1_b) &&
              vk_test_read_pixel(&env2, 161u, W, H, 32u, 16u, d2_t) &&
              vk_test_read_pixel(&env2, 161u, W, H, 32u, 48u, d2_b) &&
              vk_test_read_pixel(&env2, 162u, W, H, 32u, 16u, d3_t) &&
              vk_test_read_pixel(&env2, 162u, W, H, 32u, 48u, d3_b) &&
              vk_test_read_pixel(&env2, 163u, W, H, 32u, 16u, d4_t) &&
              vk_test_read_pixel(&env2, 163u, W, H, 32u, 48u, d4_b) &&
              d1_t[1] < 10u  && d1_b[1] > 200u &&
              d2_t[1] > 200u && d2_b[1] < 10u  &&
              d3_t[1] < 10u  && d3_b[1] > 200u &&
              d4_t[1] > 200u && d4_b[1] > 200u;
    p_vk_shader_stats_t ss2;
    bs_mem_zero(env2.mem, &ss2, sizeof(ss2));
    (void)vk_test_get_shader_stats(&env2, &ss2);
    vk_test_env_destroy(&env2);

    int ok_stats = (ss1.metal_compile_failed == 0u && ss1.rejected == 0u && ss1.silent_drops == 0u &&
                    ss2.metal_compile_failed == 0u && ss2.rejected == 0u && ss2.silent_drops == 0u);
    if (!ok1 || !ok2 || !ok_stats) {
        fprintf(stderr,
                "[FAIL] S7_NEG_VP_POLARITY_AND_WINDING_GPU: p20=(%u,%u) ccw=(%u,%u) cw=(%u,%u) "
                "pos1=(%u,%u) neg2=(%u,%u) pos3=(%u,%u) intra=(%u,%u) stats_ok=%d\n",
                p20_t[1], p20_b[1], ccw_t[1], ccw_b[1], cw_t[1], cw_b[1],
                d1_t[1], d1_b[1], d2_t[1], d2_b[1], d3_t[1], d3_b[1], d4_t[1], d4_b[1], ok_stats);
        return 1;
    }
    printf("[PASS] S7_NEG_VP_POLARITY_AND_WINDING_GPU: 24-pipe pre-pass p20=(%u,%u), CCW=(%u,%u) CW=(%u,%u), dual Pos/Neg/Pos/Intra exact!\n",
           p20_t[1], p20_b[1], ccw_t[1], ccw_b[1], cw_t[1], cw_b[1]);
    return 0;
}

static void s8_create_img_ex(p_vk_service_v1_t *vk, uint32_t slot, uint32_t w, uint32_t h,
                             uint32_t vk_fmt, uint32_t vk_usage, uint32_t vk_flags) {
    vk_create_img_pkt_t p;
    bs_mem_zero(NULL, &p, sizeof(p));
    p.slot = slot; p.gen = 1u; p.width = w; p.height = h;
    p.pixel_format = vk_fmt; p.mip_levels = 1u; p.vk_usage = vk_usage;
    p.vk_flags = vk_flags; p.array_layers = 1u; p.image_type = 1u;
    vk->exec_op(vk->ctx, VK_KIND_CREATE_IMAGE, &p, (uint32_t)sizeof(p), NULL, 0u, NULL);
}

static void s8_create_view(p_vk_service_v1_t *vk, uint32_t slot, uint32_t parent_slot,
                           uint32_t vk_fmt, uint32_t swizzle) {
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(NULL, &vp, sizeof(vp));
    vp.slot = slot; vp.gen = 1u; vp.src_slot = parent_slot; vp.src_gen = 1u;
    vp.pixel_format = vk_fmt; vp.tex_type = 1u; vp.base_mip = 0u; vp.mip_count = 1u;
    vp.base_layer = 0u; vp.layer_count = 1u; vp.swizzle = swizzle; vp.reserved = 1u;
    vk->exec_op(vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
}

static uint32_t s8_resolve_slot(p_vk_service_v1_t *vk, uint32_t vtex) {
    uint32_t ps = 0u, pg = 0u;
    vk->resolve_tex_slot(vk->ctx, vtex, &ps, &pg);
    return ps;
}

static int s8_part_a_alias_overwrite_and_slot_rollback(void) {
    /* Part A1 (GPU): overwriting a valid alias view (phys_slot==0) via CREATE_IMAGE must decrement
     * parent view_ref_cnt so a subsequent full-range sRGB-pair view can mutate parent in-place. */
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 0; }
    s8_create_img_ex(env.vk, 100u, 32u, 32u, 37u /* RGBA8 */, VK_WIRE_IMG_USAGE_SAMPLED,
                     VK_WIRE_IMG_CREATE_MUTABLE_FMT);
    vk_test_track_img(&env, 100u);
    s8_create_view(env.vk, 101u, 100u, 37u, 0u); /* zero-cost alias view: phys_slot==0, view_ref_cnt=1 */
    s8_create_img_ex(env.vk, 101u, 16u, 16u, 37u, VK_WIRE_IMG_USAGE_SAMPLED, 0u); /* overwrite slot 101 */
    vk_test_track_img(&env, 101u);
    s8_create_view(env.vk, 102u, 100u, 43u /* RGBA8_SRGB */, 0u); /* aliases parent iff view_ref_cnt==0 */
    vk_test_track_img(&env, 102u);
    uint32_t ps_par = s8_resolve_slot(env.vk, 100u);
    uint32_t ps_v2  = s8_resolve_slot(env.vk, 102u);
    int ok_alias = (ps_par != 0u && ps_v2 == ps_par);
    vk_test_env_destroy(&env);

    /* Part A2 (Headless bs_forge + real vk.v1):
     * (1) tm_create_vol_shadow_view releases sh_slot when bs_cast_vol_register returns NULL (129th vol).
     * (2) vk_tex_mgr_create_image_view rolls back parent view_ref_cnt when tm_alloc_phys fails (all slots full). */
    bs_forge_t *f_vol = bs_forge_create(NULL);
    int ok_vol = 0, ok_rb = 0;
    uint32_t probe_ps = 0u, rb_par = 0u, rb_v = 0u;
    if (f_vol && bs_forge_register_contract(f_vol, p_vk_get_contract_v1()) == BS_FORGE_OK) {
        p_vk_service_v1_t *vk = (p_vk_service_v1_t *)bs_forge_lookup_service(f_vol, P_VK_SERVICE_NAME);
        if (vk) {
            /* Fill all 128 BS_CAST_VOL_MAX_VOLUMES slots with BC4 parents + RG32Uint shadow views. */
            for (uint32_t i = 0u; i < 128u; i++) {
                uint32_t pid = 10u + i;
                uint32_t vid = 300u + i;
                s8_create_img_ex(vk, pid, 16u, 16u, 139u /* BC4 */,
                                 VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_STORAGE,
                                 VK_WIRE_IMG_CREATE_MUTABLE_FMT);
                s8_create_view(vk, vid, pid, 101u /* RG32Uint */, 0u);
            }
            /* 129th BC4 parent: bs_cast_vol_register returns NULL -> must release sh_slot every time! */
            s8_create_img_ex(vk, 500u, 16u, 16u, 139u,
                             VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_STORAGE,
                             VK_WIRE_IMG_CREATE_MUTABLE_FMT);
            for (uint32_t k = 0u; k < 4000u; k++) {
                s8_create_view(vk, 501u, 500u, 101u, 0u);
            }
            s8_create_img_ex(vk, 502u, 16u, 16u, 37u, VK_WIRE_IMG_USAGE_SAMPLED, 0u);
            probe_ps = s8_resolve_slot(vk, 502u);
            ok_vol = (probe_ps > 0u && probe_ps <= 3790u);
        }
    }
    if (f_vol) bs_forge_destroy(f_vol);

    bs_forge_t *f_rb = bs_forge_create(NULL);
    if (f_rb && bs_forge_register_contract(f_rb, p_vk_get_contract_v1()) == BS_FORGE_OK) {
        p_vk_service_v1_t *vk = (p_vk_service_v1_t *)bs_forge_lookup_service(f_rb, P_VK_SERVICE_NAME);
        if (vk) {
            s8_create_img_ex(vk, 100u, 32u, 32u, 37u, VK_WIRE_IMG_USAGE_SAMPLED,
                             VK_WIRE_IMG_CREATE_MUTABLE_FMT);
            /* Fill all remaining 64,973 physical slots (Tier-1 1..3790 + Tier-2 4096..65279). */
            uint32_t created = 1u;
            uint32_t first_filler = 0u;
            for (uint32_t vid = 1u; vid < 65400u && created < 64974u; vid++) {
                if (vid == 100u || (vid >= 3791u && vid <= 4095u)) continue;
                s8_create_img_ex(vk, vid, 4u, 4u, 37u, VK_WIRE_IMG_USAGE_SAMPLED, 0u);
                if (first_filler == 0u) first_filler = vid;
                created++;
            }
            /* Attempt a swizzled real view while 0 physical slots remain -> tm_alloc_phys returns 0u. */
            s8_create_view(vk, 65500u, 100u, 37u, 0x5432u /* non-identity swizzle */);
            /* Free 1 filler and advance 6 headless presents so its physical slot retires cleanly. */
            vk_destroy_res_pkt_t dr = { BS_CORE_SLOT_TEXTURE, first_filler, 1u, 0u, 0ull };
            vk->exec_op(vk->ctx, VK_KIND_DESTROY_RES, &dr, (uint32_t)sizeof(dr), NULL, 0u, NULL);
            vk_present_pkt_t pr;
            bs_mem_zero(NULL, &pr, sizeof(pr));
            for (uint32_t f = 0u; f < 6u; f++) {
                pr.frame_n = (uint64_t)(f + 1u);
                vk->exec_op(vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
            }
            /* sRGB-pair full-range view aliases parent iff view_ref_cnt rolled back to 0! */
            s8_create_view(vk, 65501u, 100u, 43u /* RGBA8_SRGB */, 0u);
            rb_par = s8_resolve_slot(vk, 100u);
            rb_v   = s8_resolve_slot(vk, 65501u);
            ok_rb  = (rb_par != 0u && rb_v == rb_par);
        }
    }
    if (f_rb) bs_forge_destroy(f_rb);

    if (!ok_alias || !ok_vol || !ok_rb) {
        fprintf(stderr,
                "[FAIL] S8_PART_A_TEX_MGR_LEAKS: alias(par=%u v2=%u ok=%d) "
                "vol(probe=%u ok=%d) rollback(par=%u v=%u ok=%d)\n",
                ps_par, ps_v2, ok_alias, probe_ps, ok_vol, rb_par, rb_v, ok_rb);
        return 0;
    }
    return 1;
}

static int s8_part_b_compiler_reap_stale_reuse_gpu(void) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 0; }
    vk_test_create_img(&env, 200u, W, H, 37u, usage);
    vk_test_upload_shader(&env, 64u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));

    /* Across 8 shader module IDs (>=64), queue async pipe compiles so pending_copy > 0, destroy
     * the module (pushing it onto shader_retire[]), immediately reuse the SAME mod_id with
     * kVkTestFsGreenSpv BEFORE reap, then trigger reap via commit_present and compile a new PSO! */
    int all_green = 1;
    uint32_t bad_mid = 0u;
    uint8_t bad_px[4] = { 0 };
    uint32_t pso_seq = 1u;
    for (uint32_t mid = 65u; mid < 73u; mid++) {
        vk_test_upload_shader(&env, mid, kVkTestFsPushConstColorSpv, (uint32_t)(sizeof(kVkTestFsPushConstColorSpv) / 4u));
        uint32_t first_pid = pso_seq;
        for (uint32_t k = 0u; k < 24u; k++) {
            uint32_t pid = pso_seq++;
            s7_create_pipe(&env, pid, 64u, mid, W, H, 0u, 0u, pid);
        }
        /* Destroy shader + all referencing pipelines while async pipe jobs still pin pending_copy > 0
         * so shader_release_slot() queues mid onto c->shader_retire[]. */
        vk_destroy_shader_pkt_t ds = { mid, 0u };
        env.vk->exec_op(env.vk->ctx, VK_KIND_DESTROY_SHADER, &ds, (uint32_t)sizeof(ds), NULL, 0u, NULL);
        for (uint32_t pid = first_pid; pid < pso_seq; pid++) {
            vk_destroy_res_pkt_t dp = { VK_DESTROY_KIND_GPSO, pid, 1u, 0u, 0ull };
            env.vk->exec_op(env.vk->ctx, VK_KIND_DESTROY_RES, &dp, (uint32_t)sizeof(dp), NULL, 0u, NULL);
        }
        vk_test_upload_shader(&env, mid, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
        vk_test_commit_present(&env); /* invokes vk_compiler_reap_retired() */

        uint32_t check_pso = pso_seq++;
        s7_create_pipe(&env, check_pso, 64u, mid, W, H, 0u, 0u, check_pso);
        vk_test_flush_pipelines(&env);

        uint8_t cbuf[512];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cb_begin_dyn_clear(&cb, 200u, 37u, W, H, NULL);
        vk_cb_bind_pipe(&cb, check_pso, 0u);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&env);
        uint8_t px[4] = { 0 };
        if (!vk_test_read_pixel(&env, 200u, W, H, 16u, 16u, px) || px[0] > 10u || px[1] < 200u) {
            all_green = 0;
            bad_mid = mid;
            bs_mem_copy(env.mem, bad_px, 4u, px, 4u);
            break;
        }
    }
    if (!all_green) {
        env.allow_shader_rejects = 1;
        fprintf(stderr, "[FAIL] S8_PART_B_COMPILER_REAP_STALE_REUSE: mid=%u px=(%u,%u,%u,%u)\n",
                bad_mid, bad_px[0], bad_px[1], bad_px[2], bad_px[3]);
    }
    vk_test_env_destroy(&env);
    return all_green;
}

static int s8_part_c_subsys_vk_internal_slots_reclaim_gpu(void) {
    bs_core_create_info_t cci;
    bs_mem_zero(NULL, &cci, sizeof(cci));
    bs_core_t *core = bs_core_create(&cci);
    if (!core) return 0;
    bs_core_res_t *res_lane = bs_core_get_res_lane(core);
    bs_core_sync_t *sync_lane = bs_core_get_sync_lane(core);
    const bs_core_resource_contract_v1_t *res_vt = bs_core_resource_get_contract_v1();
    const bs_core_memory_contract_v1_t *mem_vt = bs_core_memory_get_contract_v1();
    const bs_core_sync_contract_v1_t *sync_vt = bs_core_sync_get_contract_v1();
    bs_core_res_health_t rh0, rh_mid, rh1;
    res_vt->get_health(res_lane, &rh0);

    bs_forge_create_info_t fci;
    bs_mem_zero(NULL, &fci, sizeof(fci));
    fci.core = core;
    fci.async_workers = 2u;
    bs_forge_t *forge = bs_forge_create(&fci);
    uint8_t *uma = NULL;
    int ok = 0;
    if (forge && bs_forge_register_contract(forge, p_vk_get_contract_v1()) == BS_FORGE_OK) {
        p_vk_service_v1_t *vk = (p_vk_service_v1_t *)bs_forge_lookup_service(forge, P_VK_SERVICE_NAME);
        if (vk) {
            uint32_t uma_bytes = 65536u;
            uma = (uint8_t *)bs_mem_host_alloc(NULL, uma_bytes, 16384u);
            if (uma) {
                bs_mem_zero(NULL, uma, uma_bytes);
                vk->set_uma_pool(vk->ctx, uma, uma_bytes);
            }
            vk_test_env_t tmp;
            bs_mem_zero(NULL, &tmp, sizeof(tmp));
            tmp.core = core; tmp.mem = NULL; tmp.forge = forge; tmp.vk = vk;
            tmp.uma = uma; tmp.uma_bytes = uma_bytes;

            vk_create_swapchain_pkt_t sw;
            bs_mem_zero(NULL, &sw, sizeof(sw));
            sw.width = 64u; sw.height = 64u; sw.enable_depth = 1u; sw.vk_format = 44u;
            vk->exec_op(vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw, (uint32_t)sizeof(sw), NULL, 0u, NULL);
            /* Trigger per-DS bindless table allocation (1024 elems -> 4104 B) + bind DS. */
            vk_test_create_dsl_pl_1b(&tmp, 1u, 2u /* SAMPLED_IMAGE */, 1024u, 0x10u);
            vk_test_alloc_ds(&tmp, 1u, 1u);
            vk_test_write_ds_img(&tmp, 1u, 0u, 0u, 2u, 0u, 0u);
            uint8_t cbuf[128];
            vk_cb_t cb;
            vk_cb_init(&cb, NULL, cbuf, (uint32_t)sizeof(cbuf));
            vk_cb_bind_ds(&cb, 0u, 1u, 1u, 0u);
            vk->exec_cmdbuf(vk->ctx, NULL, cb.buf, cb.len);
            bs_forge_flush_async(forge);
            res_vt->get_health(res_lane, &rh_mid);

            bs_forge_destroy(forge);
            forge = NULL;
            sync_vt->wait_idle(sync_lane, 5000u);
            mem_vt->reap_retired(res_lane, UINT64_MAX);
            mem_vt->commit_residency(res_lane);
            res_vt->get_health(res_lane, &rh1);
            ok = (rh_mid.live_buf_bytes >= rh0.live_buf_bytes + 59248648ull) &&
                 (rh_mid.live_by_kind[BS_CORE_SLOT_BUFFER] >= rh0.live_by_kind[BS_CORE_SLOT_BUFFER] + 3u) &&
                 (rh1.live_buf_bytes == rh0.live_buf_bytes) &&
                 (rh1.live_by_kind[BS_CORE_SLOT_BUFFER] == rh0.live_by_kind[BS_CORE_SLOT_BUFFER]);
            if (!ok) {
                fprintf(stderr,
                        "[FAIL] S8_PART_C_INTERNAL_SLOTS_RECLAIM: core_buf=%llu->%llu->%llu live_n=%u->%u->%u\n",
                        (unsigned long long)rh0.live_buf_bytes,
                        (unsigned long long)rh_mid.live_buf_bytes,
                        (unsigned long long)rh1.live_buf_bytes,
                        rh0.live_by_kind[BS_CORE_SLOT_BUFFER],
                        rh_mid.live_by_kind[BS_CORE_SLOT_BUFFER],
                        rh1.live_by_kind[BS_CORE_SLOT_BUFFER]);
            }
        }
    }
    if (forge) bs_forge_destroy(forge);
    bs_core_destroy(core);
    if (uma) bs_mem_host_free(NULL, uma);
    return ok;
}

static int test_s8_resource_slot_and_reap_leaks_gpu(void) {
    int ok_a = s8_part_a_alias_overwrite_and_slot_rollback();
    int ok_b = s8_part_b_compiler_reap_stale_reuse_gpu();
    int ok_c = s8_part_c_subsys_vk_internal_slots_reclaim_gpu();
    if (!ok_a || !ok_b || !ok_c) {
        fprintf(stderr, "[FAIL] S8_RESOURCE_SLOT_AND_REAP_LEAKS_GPU: a=%d b=%d c=%d\n", ok_a, ok_b, ok_c);
        return 1;
    }
    printf("[PASS] S8_RESOURCE_SLOT_AND_REAP_LEAKS_GPU: alias-overwrite, vol-slot, alloc-rollback, reap-reuse & internal-slots exact!\n");
    return 0;
}

/* S9 (Kind 2 RCA): Dynamic 65k pipeline/library/variant pools eliminate old 1,450 RPSO / 817 CPSO /
 * 150 MRT-variant caps with zero LRU evictions, and first-time lazy Tier-2 BC texture uploads
 * must emit 0 false BS_NIB_BUILTIN_RECREATE_EVICTED warnings! */
static int test_s9_dynamic_pipeline_pools_and_tier2_bc_evict_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    const uint32_t kGpsoCount = 1650u; /* > old 1,450 RPSO cap */
    const uint32_t kCpsoCount = 1050u; /* > old 817 CPSO cap */
    const uint32_t kMrtCount  = 210u;  /* > old 150 MRT variant cap */
    const uint32_t rt_usage   = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    const uint32_t bc_usage   = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST;

    vk_test_create_img(&env, 150u, W, H, 37u, rt_usage); /* RGBA8_UNORM */
    vk_test_create_img(&env, 151u, W, H, 97u, rt_usage); /* RGBA16F */
    vk_test_create_img(&env, 152u, 16u, 16u, 145u /* BC7_UNORM */, bc_usage);
    vk_test_create_img(&env, 153u, 16u, 16u, 145u /* BC7_UNORM */, bc_usage);
    vk_test_create_buf(&env, 1u, 150u, 256u);
    vk_test_create_dsl_pl_1b(&env, 15u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 15u, 15u);
    vk_test_write_ds_buf(&env, 15u, 0u, 7u, 150u, 256u);

    vk_test_upload_shader(&env, 150u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 151u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 152u, kVkTestCsWriteConstSpv, (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u));

    /* A. Create 1,650 unique graphics PSOs (passing old 1,450 cap with 0 evictions). */
    for (uint32_t i = 1u; i <= kGpsoCount; i++) {
        s7_create_pipe(&env, i, 150u, 151u, W, H, 0u, 0u, i);
    }

    /* B. Create 1,050 unique compute PSOs (passing old 817 cap with 0 evictions). */
    for (uint32_t i = 1u; i <= kCpsoCount; i++) {
        vk_create_compute_pipe_pkt_t cp;
        bs_mem_zero(env.mem, &cp, sizeof(cp));
        cp.pso_slot = i; cp.pso_gen = 1u; cp.cs_mod_id = 152u; cp.pl_id = 15u;
        cp.fence_slot = VK_FENCE_NONE; cp.spec_count = 1u;
        cp.specs[0].constant_id = 99u; cp.specs[0].byte_size = 4u; cp.specs[0].value_u64 = i;
        env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp, (uint32_t)sizeof(cp), NULL, 0u, NULL);
    }
    vk_test_flush_pipelines(&env);

    uint32_t cb_cap = 16384u;
    uint8_t *cb_mem = (uint8_t *)bs_mem_host_calloc(env.mem, 1u, cb_cap);
    if (!cb_mem) { vk_test_env_destroy(&env); return 1; }
    vk_cb_t cb;

    /* Draw with GPSO #1 and GPSO #1650 onto RGBA8 RT 150u, and dispatch CPSO #1050 into SSBO 150u. */
    uint32_t *outp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 150u, NULL);
    if (outp) *outp = 0u;
    vk_cb_init(&cb, env.mem, cb_mem, cb_cap);
    vk_cb_begin_dyn_clear(&cb, 150u, 37u, W, H, NULL);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_bind_pipe(&cb, kGpsoCount, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    vk_cb_bind_pipe(&cb, kCpsoCount, 1u);
    vk_cb_bind_ds(&cb, 0u, 15u, 15u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);

    uint8_t px8[4] = { 0 };
    int ok_gpso = vk_test_read_pixel(&env, 150u, W, H, 16u, 16u, px8) &&
                  px8[0] == 0u && px8[1] == 255u && px8[2] == 0u;
    uint32_t got_cs = outp ? *outp : 0u;
    int ok_cpso = (got_cs == 0xCAFE1234u);

    /* C. Trigger 210 simultaneous RGBA8->RGBA16F pass-format variants (> old 150 MRT cap),
     *    then redraw variant #1 & #210 (O(1) hash hit) and verify RGBA16F green output. */
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        vk_cb_init(&cb, env.mem, cb_mem, cb_cap);
        vk_cb_begin_dyn_clear(&cb, 151u, 97u, W, H, NULL);
        vk_cb_set_vp_sc(&cb, W, H);
        if (pass == 0u) {
            for (uint32_t i = 1u; i <= kMrtCount; i++) {
                vk_cb_bind_pipe(&cb, i, 0u);
                vk_cb_draw(&cb, 3u, 1u);
            }
        } else {
            vk_cb_bind_pipe(&cb, 1u, 0u);
            vk_cb_draw(&cb, 3u, 1u);
            vk_cb_bind_pipe(&cb, kMrtCount, 0u);
            vk_cb_draw(&cb, 3u, 1u);
        }
        vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&env);
        if (pass == 0u) vk_test_flush_pipelines(&env);
    }
    float px16[4] = { 0 };
    int ok_mrt = vk_test_read_pixel_f16(&env, 151u, W, H, 16u, 16u, px16) &&
                 px16[0] < 0.05f && px16[1] > 0.95f && px16[2] < 0.05f;

    /* D. First-time lazy Tier-2 BC7 uploads (UPLOAD_IMAGE + copy_buf_to_img) must NOT fire RECREATE_EVICTED. */
    uint8_t bc_zeros[256];
    bs_mem_zero(env.mem, bc_zeros, sizeof(bc_zeros));
    vk_upload_img_pkt_t up;
    bs_mem_zero(env.mem, &up, sizeof(up));
    up.slot = 152u; up.gen = 1u; up.width = 16u; up.height = 16u; up.depth = 1u;
    up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(&env, bc_zeros, (uint32_t)sizeof(bc_zeros));
    up.data_ref.length = (uint32_t)sizeof(bc_zeros);
    env.vk->exec_op(env.vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    vk_cb_init(&cb, env.mem, cb_mem, cb_cap);
    vk_cb_copy_buf_to_img(&cb, 150u, 153u, 16u, 16u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&env);
    bs_nibbler_flush(env.nib);

    uint32_t pso_evicts = __atomic_load_n(&env.nib_pso_lru_evicts, __ATOMIC_ACQUIRE);
    uint32_t bc_evicts  = __atomic_load_n(
        &env.nib_recreate[BS_NIB_BUILTIN_RECREATE_EVICTED - BS_NIB_BUILTIN_RECREATE_LOST], __ATOMIC_ACQUIRE);

    bs_mem_host_free(env.mem, cb_mem);
    vk_test_env_destroy(&env);

    if (cb.overflow || !ok_gpso || !ok_cpso || !ok_mrt || pso_evicts != 0u || bc_evicts != 0u) {
        fprintf(stderr,
                "[FAIL] S9_DYNAMIC_PIPELINE_POOLS_AND_TIER2_BC_EVICT_GPU: gpso=%d cpso=%d(0x%08x) mrt=%d pso_evicts=%u bc_evicts=%u ovf=%d\n",
                ok_gpso, ok_cpso, got_cs, ok_mrt, pso_evicts, bc_evicts, cb.overflow);
        return 1;
    }
    printf("[PASS] S9_DYNAMIC_PIPELINE_POOLS_AND_TIER2_BC_EVICT_GPU: %u GPSOs + %u CPSOs + %u MRT variants (0 LRU evicts) + 2 lazy BC7 uploads (0 false RECREATE_EVICTED)\n",
           kGpsoCount, kCpsoCount, kMrtCount);
    return 0;
}

/* Validated Vulkan 1.1 FS: writes 0x5EED4242u to set=0 binding=0 SSBO and outputs vec4(0.25, 0.5, 0.75, 1.0). */
static const uint32_t kS10FsSsboStoreSpv[162] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x00000018u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000012u, 0x00030010u, 0x00000004u,
    0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00040005u, 0x00000007u, 0x4274754fu, 0x00006675u, 0x00040006u, 0x00000007u, 0x00000000u, 0x006c6176u,
    0x00040005u, 0x00000009u, 0x6274756fu, 0x00000000u, 0x00040005u, 0x00000012u, 0x5f74756fu, 0x006c6f63u,
    0x00030047u, 0x00000007u, 0x00000002u, 0x00050048u, 0x00000007u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00040047u, 0x00000009u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u, 0x00000022u, 0x00000000u,
    0x00040047u, 0x00000012u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x0003001eu, 0x00000007u, 0x00000006u,
    0x00040020u, 0x00000008u, 0x0000000cu, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x0000000cu,
    0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u,
    0x0004002bu, 0x00000006u, 0x0000000cu, 0x5eed4242u, 0x00040020u, 0x0000000du, 0x0000000cu, 0x00000006u,
    0x00030016u, 0x0000000fu, 0x00000020u, 0x00040017u, 0x00000010u, 0x0000000fu, 0x00000004u, 0x00040020u,
    0x00000011u, 0x00000003u, 0x00000010u, 0x0004003bu, 0x00000011u, 0x00000012u, 0x00000003u, 0x0004002bu,
    0x0000000fu, 0x00000013u, 0x3e800000u, 0x0004002bu, 0x0000000fu, 0x00000014u, 0x3f000000u, 0x0004002bu,
    0x0000000fu, 0x00000015u, 0x3f400000u, 0x0004002bu, 0x0000000fu, 0x00000016u, 0x3f800000u, 0x0007002cu,
    0x00000010u, 0x00000017u, 0x00000013u, 0x00000014u, 0x00000015u, 0x00000016u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu,
    0x00000009u, 0x0000000bu, 0x0003003eu, 0x0000000eu, 0x0000000cu, 0x0003003eu, 0x00000012u, 0x00000017u,
    0x000100fdu, 0x00010038u,
};

static void s10_patch_fs_rb(uint32_t out_spv[88], uint32_t f32_bits) {
    bs_mem_copy(NULL, out_spv, 88u * sizeof(uint32_t), kVkTestFsGreenSpv, 88u * sizeof(uint32_t));
    for (uint32_t i = 0u; i + 3u < 88u; i++) {
        if (out_spv[i] == 0x0004002bu && out_spv[i + 2u] == 0x0000000au && out_spv[i + 3u] == 0x00000000u) {
            out_spv[i + 3u] = f32_bits;
            break;
        }
    }
}

static void s10_present_flip(vk_test_env_t *e) {
    vk_present_pkt_t pr;
    bs_mem_zero(e->mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++e->frame_n);
    pr.flags   = 0u; /* Real presented flip -> advances s->flip_seq */
    e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(e->core, 10000u);
}

static void s10_create_img_mips(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                                uint32_t vk_fmt, uint32_t mips, uint32_t usage) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h; ip.pixel_format = vk_fmt;
    ip.mip_levels = mips; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u; ip.vk_usage = usage;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

static int s10_read_texel(const vk_test_env_t *e, uint32_t vtex, uint32_t w, uint32_t h,
                          uint32_t bpp, uint32_t x, uint32_t y, void *out_px) {
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    if (!BS_TEX_ID_IS_VALID(tid)) return 0;
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    uint32_t bpr = w * bpp, total = bpr * h;
    uint8_t *buf = (uint8_t *)bs_mem_host_calloc(NULL, 1u, total);
    if (!buf) return 0;
    int rc = fvt.readback_texture(bs_core_get_cmd_lane(e->core), tid, 0u, vtex, 0u, w, h, bpr, buf, total);
    if (rc == BS_CORE_OK) bs_mem_copy(NULL, out_px, bpp, buf + (size_t)y * bpr + (size_t)x * bpp, bpp);
    bs_mem_host_free(NULL, buf);
    return (rc == BS_CORE_OK) ? 1 : 0;
}

static void s10_emit_draw_pass(vk_cb_t *cb, uint32_t img, uint32_t vk_fmt, uint32_t w, uint32_t h,
                               uint32_t load_op, uint32_t pso_id, uint32_t ds_id, uint32_t pl_id) {
    vk_wire_dyn_att_t att = vk_test_dyn_att(img, vk_fmt, w, h, load_op, 0u /* STORE */);
    vk_cb_begin_dyn(cb, w, h, 1u, 0u, 0u, &att);
    vk_cb_bind_pipe(cb, pso_id, 0u);
    if (ds_id != 0u) vk_cb_bind_ds(cb, 0u, ds_id, pl_id, 0u);
    vk_cb_set_vp_sc(cb, w, h);
    vk_cb_draw(cb, 3u, 1u);
    vk_cb_end_rp(cb);
}

typedef struct s10_env_save { char v[5][256]; int had[5]; } s10_env_save_t;
static void s10_env_push(s10_env_save_t *sv) {
    static const char *kK[5] = { "BLACKSMITH_VK_STRICT", "BS_CORE_STRICT", "MTLF_VK_NO_STANDIN", "MTLF_VK_IR_CACHE", "MTLF_CORE_PSO_CACHE" };
    static const char *kV[5] = { "0", "0", "0", "", "" };
    for (uint32_t i = 0u; i < 5u; i++) {
        const char *v = bs_os_getenv(kK[i]);
        sv->had[i] = v ? 1 : 0;
        if (v) snprintf(sv->v[i], sizeof(sv->v[i]), "%s", v);
        bs_os_setenv(kK[i], kV[i], 1);
    }
}
static void s10_env_pop(const s10_env_save_t *sv) {
    static const char *kK[5] = { "BLACKSMITH_VK_STRICT", "BS_CORE_STRICT", "MTLF_VK_NO_STANDIN", "MTLF_VK_IR_CACHE", "MTLF_CORE_PSO_CACHE" };
    for (uint32_t i = 0u; i < 5u; i++) {
        if (sv->had[i]) bs_os_setenv(kK[i], sv->v[i], 1); else bs_os_unsetenv(kK[i]);
    }
}

/* S10 (Kind 4 TrashDay RCA regression): Stand-in PSOs must NEVER execute on one-time RTs
 * (R16/RGB10A2/R8 bakes after flip_seq>5), same-flip multi-pass bakes, persistent LOAD-only RTs,
 * or side-effect PSOs — while remaining active on recurring per-frame RTs (streak >= 3). */
static int test_s10_standin_self_healing_rt_policy_gpu(void) {
    s10_env_save_t sv;
    s10_env_push(&sv);

    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 4u * 1024u * 1024u)) { s10_env_pop(&sv); return 1; }

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(env.mem, &sc, sizeof(sc));
    sc.width = 64u; sc.height = 64u; sc.windowed = 1u; sc.vk_format = 44u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    const uint32_t u_rt = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    vk_test_create_img(&env, 10u, 64u, 64u, 37u, u_rt); /* Recurring per-frame RT */
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, 64u, 64u);
    vk_test_flush_pipelines(&env);

    uint8_t cb_buf[4096];
    vk_cb_t cb;
    /* Warm 6 presented flips on recurring RT 10u (flip_seq = 6 > 5, streak = 6 >= 3, RGBA8 standin ready). */
    for (uint32_t f = 0u; f < 6u; f++) {
        vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
        s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u /* CLEAR */, 1u, 0u, 0u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        s10_present_flip(&env);
    }

    /* A. One-time TrashDay terrain bakes (513x513 R16, 513x513 RGB10A2 mips=10, 512x512 R8) at flip_seq > 5. */
    uint32_t fs_t1[88], fs_t2[88], fs_mp[88], fs_ld[88];
    s10_patch_fs_rb(fs_t1, 0x3f000000u); /* 0.50f */
    s10_patch_fs_rb(fs_t2, 0x3f19999au); /* 0.60f */
    s10_patch_fs_rb(fs_mp, 0x3e800000u); /* 0.25f */
    s10_patch_fs_rb(fs_ld, 0x3f400000u); /* 0.75f */
    vk_test_upload_shader(&env, 11u, fs_t1, 88u);
    vk_test_upload_shader(&env, 12u, fs_t2, 88u);
    vk_test_upload_shader(&env, 13u, fs_mp, 88u);
    vk_test_upload_shader(&env, 14u, fs_ld, 88u);
    vk_test_upload_shader(&env, 15u, kS10FsSsboStoreSpv, (uint32_t)(sizeof(kS10FsSsboStoreSpv) / 4u));

    s10_create_img_mips(&env, 20u, 513u, 513u, 70u,  1u, u_rt);
    s10_create_img_mips(&env, 21u, 513u, 513u, 64u, 10u, u_rt);
    s10_create_img_mips(&env, 22u, 512u, 512u,  9u,  1u, u_rt);
    s10_create_img_mips(&env, 23u, 513u, 513u, 70u,  1u, u_rt);
    s10_create_img_mips(&env, 24u, 513u, 513u, 64u, 10u, u_rt);
    s10_create_img_mips(&env, 25u, 512u, 512u,  9u,  1u, u_rt);
    vk_test_create_gfx_pso(&env, 20u, 0u, 1u, 11u, 70u, 513u, 513u);
    vk_test_create_gfx_pso(&env, 21u, 0u, 1u, 11u, 64u, 513u, 513u);
    vk_test_create_gfx_pso(&env, 22u, 0u, 1u, 11u,  9u, 512u, 512u);
    vk_test_create_gfx_pso(&env, 23u, 0u, 1u, 12u, 70u, 513u, 513u);
    vk_test_create_gfx_pso(&env, 24u, 0u, 1u, 12u, 64u, 513u, 513u);
    vk_test_create_gfx_pso(&env, 25u, 0u, 1u, 12u,  9u, 512u, 512u);
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    s10_emit_draw_pass(&cb, 20u, 70u, 513u, 513u, 1u, 20u, 0u, 0u);
    s10_emit_draw_pass(&cb, 21u, 64u, 513u, 513u, 1u, 21u, 0u, 0u);
    s10_emit_draw_pass(&cb, 22u,  9u, 512u, 512u, 1u, 22u, 0u, 0u);
    s10_emit_draw_pass(&cb, 23u, 70u, 513u, 513u, 1u, 23u, 0u, 0u);
    s10_emit_draw_pass(&cb, 24u, 64u, 513u, 513u, 1u, 24u, 0u, 0u);
    s10_emit_draw_pass(&cb, 25u,  9u, 512u, 512u, 1u, 25u, 0u, 0u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    /* B. Same-flip multi-pass bake (4 CLEAR+STORE passes on same flip_seq) stays non-recurring. */
    vk_test_create_img(&env, 30u, 64u, 64u, 37u, u_rt);
    vk_test_create_gfx_pso(&env, 30u, 0u, 1u, 13u, 37u, 64u, 64u);
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    for (uint32_t p = 0u; p < 4u; p++) s10_emit_draw_pass(&cb, 30u, 37u, 64u, 64u, 1u, 1u, 0u, 0u);
    s10_emit_draw_pass(&cb, 30u, 37u, 64u, 64u, 1u, 30u, 0u, 0u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    /* C. Persistent LOAD-only RT across 4 distinct PRESENT flips stays non-recurring. */
    vk_test_create_img(&env, 31u, 64u, 64u, 37u, u_rt);
    for (uint32_t f = 0u; f < 4u; f++) {
        vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
        s10_emit_draw_pass(&cb, 31u, 37u, 64u, 64u, 0u /* LOAD */, 1u, 0u, 0u);
        s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u /* CLEAR (keeps 10u streak alive) */, 1u, 0u, 0u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        s10_present_flip(&env);
    }
    vk_test_create_gfx_pso(&env, 31u, 0u, 1u, 14u, 37u, 64u, 64u);
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    s10_emit_draw_pass(&cb, 31u, 37u, 64u, 64u, 0u /* LOAD */, 31u, 0u, 0u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    /* D1. Cold side-effect PSO (FS SSBO store) on recurring RT 10u still waits synchronously. */
    vk_test_create_buf(&env, 50u, 50u, 256u);
    vk_test_create_dsl_pl_1b(&env, 50u, 7u /* SSBO */, 1u, 0x10u /* FRAGMENT */);
    vk_test_alloc_ds(&env, 50u, 50u);
    vk_test_write_ds_buf(&env, 50u, 0u, 7u, 50u, 256u);
    uint32_t *ssbo = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 50u, NULL);
    if (ssbo) *ssbo = 0u;
    vk_test_create_gfx_pso(&env, 40u, 50u, 1u, 15u, 37u, 64u, 64u);
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u, 40u, 50u, 50u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    bs_core_stats_t st_no_si;
    bs_core_get_stats(env.core, &st_no_si);
    uint32_t got_ssbo = ssbo ? *ssbo : 0u;

    /* D2. Cold normal (no-side-effect) PSOs on recurring RT 10u still trigger stand-in fallback. */
    for (uint32_t k = 0u; k < 6u; k++) {
        uint32_t fs_cold[88];
        s10_patch_fs_rb(fs_cold, 0x3e000000u + k * 0x00100000u);
        vk_test_upload_shader(&env, 60u + k, fs_cold, 88u);
        vk_test_create_gfx_pso(&env, 60u + k, 0u, 1u, 60u + k, 37u, 64u, 64u);
    }
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    vk_wire_dyn_att_t att10 = vk_test_dyn_att(10u, 37u, 64u, 64u, 1u, 0u);
    vk_cb_begin_dyn(&cb, 64u, 64u, 1u, 0u, 0u, &att10);
    vk_cb_set_vp_sc(&cb, 64u, 64u);
    for (uint32_t k = 0u; k < 6u; k++) {
        vk_cb_bind_pipe(&cb, 60u + k, 0u);
        vk_cb_draw(&cb, 3u, 1u);
    }
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    vk_test_flush_pipelines(&env);

    bs_core_stats_t st_with_si;
    bs_core_get_stats(env.core, &st_with_si);

    uint16_t h1 = 0u, h2 = 0u;
    uint32_t n1 = 0u, n2 = 0u;
    uint8_t  o1 = 0u, o2 = 0u, px_mp[4] = { 0 }, px_ld[4] = { 0 };
    s10_read_texel(&env, 20u, 513u, 513u, 2u, 256u, 256u, &h1);
    s10_read_texel(&env, 21u, 513u, 513u, 4u, 256u, 256u, &n1);
    s10_read_texel(&env, 22u, 512u, 512u, 1u, 256u, 256u, &o1);
    s10_read_texel(&env, 23u, 513u, 513u, 2u, 256u, 256u, &h2);
    s10_read_texel(&env, 24u, 513u, 513u, 4u, 256u, 256u, &n2);
    s10_read_texel(&env, 25u, 512u, 512u, 1u, 256u, 512u / 2u, &o2);
    (void)vk_test_read_pixel(&env, 30u, 64u, 64u, 32u, 32u, px_mp);
    (void)vk_test_read_pixel(&env, 31u, 64u, 64u, 32u, 32u, px_ld);

    vk_test_env_destroy(&env);
    s10_env_pop(&sv);

    int ok_t1   = (h1 > 30000u && h1 < 35000u && n1 != 0u && (n1 >> 30) == 3u && o1 > 120u && o1 < 136u);
    int ok_t2   = (h2 > 37000u && h2 < 41000u && n2 != 0u && (n2 >> 30) == 3u && o2 > 145u && o2 < 162u);
    int ok_mp   = (px_mp[0] > 56u && px_mp[0] < 72u && px_mp[1] == 255u);
    int ok_ld   = (px_ld[0] > 183u && px_ld[0] < 200u && px_ld[1] == 255u);
    int ok_ssbo = (got_ssbo == 0x5EED4242u);
    int ok_si   = (st_no_si.standin_fallbacks == 0ull && st_with_si.standin_fallbacks >= 1ull);
    if (cb.overflow || !ok_t1 || !ok_t2 || !ok_mp || !ok_ld || !ok_ssbo || !ok_si) {
        fprintf(stderr,
                "[FAIL] S10_STANDIN_SELF_HEALING_RT_POLICY_GPU: t1=%d(%u,0x%08x,%u) t2=%d(%u,0x%08x,%u) mp=%d(%u,%u) ld=%d(%u,%u) ssbo=%d(0x%08x) si=(%llu->%llu) ovf=%d\n",
                ok_t1, (unsigned)h1, n1, (unsigned)o1, ok_t2, (unsigned)h2, n2, (unsigned)o2,
                ok_mp, (unsigned)px_mp[0], (unsigned)px_mp[1], ok_ld, (unsigned)px_ld[0], (unsigned)px_ld[1],
                ok_ssbo, got_ssbo, (unsigned long long)st_no_si.standin_fallbacks,
                (unsigned long long)st_with_si.standin_fallbacks, cb.overflow);
        return 1;
    }
    printf("[PASS] S10_STANDIN_SELF_HEALING_RT_POLICY_GPU: Terrain1/2 R16/RGB10A2/R8 + same-flip + LOAD-only + SSBO-FS waited (si=0); recurring RT stand-in active (si=%llu)\n",
           (unsigned long long)st_with_si.standin_fallbacks);
    return 0;
}

/* S11 (Kind 2 TrashDay RCA regression): Pass-compat variant draws boost immediately & clear
 * cp_gameplay_mode, urgent base-PSO draws clear cp_gameplay_mode even at inflight<=16, and
 * new-signature stand-in PSOs publish in submission order under a cold-compile burst. */
static int test_s11_cold_variant_boost_and_standin_order_gpu(void) {
    s10_env_save_t sv;
    s10_env_push(&sv);

    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 4u * 1024u * 1024u)) { s10_env_pop(&sv); return 1; }

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(env.mem, &sc, sizeof(sc));
    sc.width = 64u; sc.height = 64u; sc.windowed = 1u; sc.vk_format = 44u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    const uint32_t u_rt = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    vk_test_create_img(&env, 10u, 64u, 64u, 37u, u_rt); /* Recurring RGBA8 */
    vk_test_create_img(&env, 11u, 64u, 64u, 97u, u_rt); /* Recurring RGBA16F */
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, 64u, 64u);
    vk_test_flush_pipelines(&env);

    uint8_t cb_buf[4096];
    vk_cb_t cb;
    /* Warmup 1 pass to cache positive-VP RT #11 variant, then 10 rapid recurring flips -> gameplay_mode=1. */
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u, 1u, 0u, 0u);
    s10_emit_draw_pass(&cb, 11u, 97u, 64u, 64u, 1u, 1u, 0u, 0u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    s10_present_flip(&env);
    vk_test_flush_pipelines(&env);
    for (uint32_t f = 0u; f < 10u; f++) {
        vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
        s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u, 1u, 0u, 0u);
        s10_emit_draw_pass(&cb, 11u, 97u, 64u, 64u, 1u, 1u, 0u, 0u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        s10_present_flip(&env);
    }

    p_vk_shader_stats_t st_gp0 = { 0 };
    env.vk->get_shader_stats(env.vk->ctx, &st_gp0);

    /* A. Cold pass-compat variant (RGBA8 PSO #1 drawn on RGBA16F RT #11 with neg-VP flip_y=0):
     *    must immediately clear gameplay_mode and increment urgent_boosts. */
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    vk_wire_dyn_att_t a11 = vk_test_dyn_att(11u, 97u, 64u, 64u, 1u, 0u);
    vk_cb_begin_dyn(&cb, 64u, 64u, 1u, 0u, 0u, &a11);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp(&cb, 0.0f, 64.0f, 64.0f, -64.0f, 64u, 64u);
    vk_cb_set_sc(&cb, 0, 0, 64u, 64u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    p_vk_shader_stats_t st_var_imm = { 0 };
    env.vk->get_shader_stats(env.vk->ctx, &st_var_imm);
    vk_test_commit_sync(&env, 1u);
    vk_test_flush_pipelines(&env);
    p_vk_shader_stats_t st_var_done = { 0 };
    env.vk->get_shader_stats(env.vk->ctx, &st_var_done);

    /* B. Re-enter gameplay_mode while keeping RT #10/#11 recurring, submit 1 cold base PSO (<=16),
     *    urgent-draw on RT #10: boost_pso must clear cp_gameplay_mode immediately. */
    for (uint32_t f = 0u; f < 10u; f++) {
        vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
        s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u, 1u, 0u, 0u);
        s10_emit_draw_pass(&cb, 11u, 97u, 64u, 64u, 1u, 1u, 0u, 0u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        s10_present_flip(&env);
    }
    p_vk_shader_stats_t st_gp1 = { 0 };
    env.vk->get_shader_stats(env.vk->ctx, &st_gp1);

    uint32_t fs_b[88];
    s10_patch_fs_rb(fs_b, 0x3ea8f5c3u); /* 0.33f */
    vk_test_upload_shader(&env, 20u, fs_b, 88u);
    vk_test_create_gfx_pso(&env, 20u, 0u, 1u, 20u, 37u, 64u, 64u);
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    s10_emit_draw_pass(&cb, 10u, 37u, 64u, 64u, 1u, 20u, 0u, 0u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    p_vk_shader_stats_t st_base_imm = { 0 };
    env.vk->get_shader_stats(env.vk->ctx, &st_base_imm);
    vk_test_commit_sync(&env, 1u);
    vk_test_flush_pipelines(&env);

    /* C. Cold burst (16 single-RT PSOs) + 6 cold MRT(RGBA8+RGBA16F) PSOs with brand-new stand-in:
     *    stand-in PSO publishes in submission order so recurring MRT draws use stand-ins cleanly. */
    bs_core_stats_t cst_pre = { 0 };
    bs_core_get_stats(env.core, &cst_pre);
    for (uint32_t k = 0u; k < 16u; k++) {
        uint32_t fs_c[88];
        s10_patch_fs_rb(fs_c, 0x3d800000u + k * 0x00080000u);
        vk_test_upload_shader(&env, 40u + k, fs_c, 88u);
        vk_test_create_gfx_pso(&env, 40u + k, 0u, 1u, 40u + k, 37u, 64u, 64u);
    }
    for (uint32_t k = 0u; k < 6u; k++) {
        uint32_t fs_m[88];
        s10_patch_fs_rb(fs_m, 0x3e400000u + k * 0x00080000u);
        vk_test_upload_shader(&env, 80u + k, fs_m, 88u);
        vk_wire_gfx_pipe_desc_t gp;
        bs_mem_zero(env.mem, &gp, sizeof(gp));
        gp.vgpso_id = 80u + k; gp.vs_mod_id = 1u; gp.fs_mod_id = 80u + k;
        gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
        gp.has_vp = 1u; gp.vp_w = 64.0f; gp.vp_h = 64.0f; gp.vp_max_z = 1.0f;
        gp.has_sc = 1u; gp.sc_w = 64u; gp.sc_h = 64u;
        gp.has_dyn_ren = 1u; gp.dyn_color_count = 2u;
        gp.dyn_color_formats[0] = 37u; gp.dyn_color_formats[1] = 97u;
        gp.has_blend = 1u; gp.blend_att_count = 2u;
        gp.blend_atts[0].color_write_mask = 0xFu; gp.blend_atts[1].color_write_mask = 0xFu;
        vk_test_create_gfx_pso_desc(&env, &gp);
    }
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    vk_wire_dyn_att_t mrt[2] = {
        vk_test_dyn_att(10u, 37u, 64u, 64u, 1u, 0u),
        vk_test_dyn_att(11u, 97u, 64u, 64u, 1u, 0u),
    };
    vk_cb_begin_dyn(&cb, 64u, 64u, 2u, 0u, 0u, mrt);
    vk_cb_set_vp_sc(&cb, 64u, 64u);
    for (uint32_t k = 0u; k < 6u; k++) {
        vk_cb_bind_pipe(&cb, 80u + k, 0u);
        vk_cb_draw(&cb, 3u, 1u);
    }
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    vk_test_flush_pipelines(&env);
    bs_core_stats_t cst_post = { 0 };
    bs_core_get_stats(env.core, &cst_post);

    /* Redraw settled MRT PSO #80 and verify real green pixel on RT #10. */
    vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
    vk_cb_begin_dyn(&cb, 64u, 64u, 2u, 0u, 0u, mrt);
    vk_cb_set_vp_sc(&cb, 64u, 64u);
    vk_cb_bind_pipe(&cb, 80u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    uint8_t px10[4] = { 0 };
    int ok_px = vk_test_read_pixel(&env, 10u, 64u, 64u, 32u, 32u, px10) && px10[1] == 255u;

    vk_test_env_destroy(&env);
    s10_env_pop(&sv);

    uint64_t si_delta = cst_post.standin_fallbacks - cst_pre.standin_fallbacks;
    int ok_var  = (st_gp0.gameplay_mode_active == 1u && st_var_imm.gameplay_mode_active == 0u &&
                   st_var_done.urgent_boosts > st_gp0.urgent_boosts);
    int ok_base = (st_gp1.gameplay_mode_active == 1u && st_base_imm.gameplay_mode_active == 0u);
    int ok_si   = (si_delta >= 1ull && ok_px);
    if (cb.overflow || !ok_var || !ok_base || !ok_si) {
        fprintf(stderr,
                "[FAIL] S11_COLD_VARIANT_BOOST_AND_STANDIN_ORDER_GPU: gp0=%u var_gp=%u boosts=(%u->%u) gp1=%u base_gp=%u si_delta=%llu px=(%u,%u) ovf=%d\n",
                st_gp0.gameplay_mode_active, st_var_imm.gameplay_mode_active,
                st_gp0.urgent_boosts, st_var_done.urgent_boosts,
                st_gp1.gameplay_mode_active, st_base_imm.gameplay_mode_active,
                (unsigned long long)si_delta, (unsigned)px10[0], (unsigned)px10[1], cb.overflow);
        return 1;
    }
    printf("[PASS] S11_COLD_VARIANT_BOOST_AND_STANDIN_ORDER_GPU: var_gp=1->0 boosts=%u->%u base_gp=1->0 mrt_si=%llu px_g=%u\n",
           st_gp0.urgent_boosts, st_var_done.urgent_boosts, (unsigned long long)si_delta, (unsigned)px10[1]);
    return 0;
}

int main(void) {
    int fails = 0;
    fails += test_m1_neg_vp_format_variant_pixel_gpu();
    fails += test_m2_ds_cache_invalidation_gpu();
    fails += test_m3_oversized_scissor_clamp_gpu();
    fails += test_m4_wire_bounds_and_chunked_cs_gpu();
    fails += test_d1_cmdbuf_over_32k_capacity_gpu();
    fails += test_d2_cpso_over_949_dispatch_gpu();
    fails += test_d3_truncated_rp_and_push_const_overflow_gpu();
    fails += test_e1_sync2_storage_write_and_tcs_tes_barrier_gpu();
    fails += test_e2_mrt_and_deferred_pass_quiesce_gpu();
    fails += test_e3_stencil_only_clear_no_coalesce_gpu();
    fails += test_s1_liveness_dynamic_caps_gpu();
    fails += test_s2_dag_reorder_state_restore_and_tail_gpu();
    fails += test_s3_pass_coalesce_att_barrier_and_mrt_gpu();
    fails += test_s4_prescan_dynamic_prebinds_gpu();
    fails += test_s5_memless_promote_and_demote_gpu();
    fails += test_s6_lib_ring_wrap_and_compat_variant_gpu();
    fails += test_s7_neg_vp_polarity_and_winding_gpu();
    fails += test_s8_resource_slot_and_reap_leaks_gpu();
    fails += test_s9_dynamic_pipeline_pools_and_tier2_bc_evict_gpu();
    fails += test_s10_standin_self_healing_rt_policy_gpu();
    fails += test_s11_cold_variant_boost_and_standin_order_gpu();
    if (fails == 0) printf("TEST_VK_PIPELINE_SCHED_GPU: ALL PASSED\n");
    else fprintf(stderr, "TEST_VK_PIPELINE_SCHED_GPU: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
