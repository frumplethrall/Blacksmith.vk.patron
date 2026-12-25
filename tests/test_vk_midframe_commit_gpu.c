/*
 * patrons/vk.patron/tests/test_vk_midframe_commit_gpu.c
 * Kind #3A GPU regression suite: mid-frame (flags=2u) commit separation,
 * descriptor ring non-rotation & re-priming on reused primary_enc, zero-drain
 * async Path B (mode=2, arg1=0) commits, and fail-closed async work tracking.
 *
 * 100% public SDK + vk_test_harness.h APIs, zero private headers, MTL_DEBUG_LAYER=1.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"

#include <stdio.h>

static uint64_t mf_nib_counter(const vk_test_env_t *e, const char *dom, const char *name) {
    bs_nibbler_flush(e->nib);
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, dom, name, &cs);
    return cs.total;
}

static uint64_t mf_nib_station_samples(const vk_test_env_t *e, const char *dom, const char *st) {
    bs_nibbler_flush(e->nib);
    bs_nibbler_station_stats_t ss;
    bs_mem_zero(e->mem, &ss, sizeof(ss));
    bs_nibbler_get_station_stats(e->nib, dom, st, &ss);
    return ss.samples;
}

static vk_ans_sync_pkt_t mf_sync_commit(vk_test_env_t *e, uint32_t qid,
                                        uint32_t mode, uint32_t arg1, uint64_t aux_u64) {
    vk_ask_pkt_t ask;
    bs_mem_zero(e->mem, &ask, sizeof(ask));
    ask.qid        = qid;
    ask.query_type = VK_ASK_SYNC_COMMIT;
    ask.arg0       = mode;
    ask.arg1       = arg1;
    ask.aux_u64    = aux_u64;
    vk_ans_sync_pkt_t ans;
    bs_mem_zero(e->mem, &ans, sizeof(ans));
    uint32_t alen = 0u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                         &ans, (uint32_t)sizeof(ans), &alen);
    return ans;
}

static void mf_submit_cb_async(vk_test_env_t *e, const uint8_t *cb_bytes, uint32_t cb_len) {
    uint32_t off = vk_test_uma_stage(e, cb_bytes, cb_len);
    vk_submit_cmdbuf_pkt_t sp;
    bs_mem_zero(e->mem, &sp, sizeof(sp));
    sp.cmd_ref.region_id = 0u;
    sp.cmd_ref.offset    = off;
    sp.cmd_ref.length    = cb_len;
    sp.cmd_bytes         = cb_len;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_SUBMIT_CMDBUF, &sp, (uint32_t)sizeof(sp),
                         NULL, 0u, NULL);
}

static void mf_draw_sampled_to_rt(vk_test_env_t *e, uint32_t rt_slot, uint32_t ds_id,
                                  uint32_t w, uint32_t h, const float clr[4]) {
    uint8_t cb_buf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cb_buf, sizeof(cb_buf));
    vk_cb_begin_dyn_clear(&cb, rt_slot, 37u, w, h, clr);
    vk_cb_set_vp_sc(&cb, w, h);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_bind_ds(&cb, 0u, ds_id, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    mf_submit_cb_async(e, cb.buf, cb.len);
}

static int test_k1_midframe_no_ring_rotate_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    static const float kBlue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };

    uint64_t bakes_0 = mf_nib_counter(e, "subsys.vk", "desc_bakes");
    uint64_t scans_0 = mf_nib_counter(e, "subsys.vk", "desc_dyn_scans");

    for (uint32_t i = 0u; i < 12u; i++) {
        vk_test_write_ds_img(e, 10u, 0u, 0u, 1u, 100u, 1u); /* force fresh ring bake */
        mf_draw_sampled_to_rt(e, 101u, 10u, W, H, kBlue);
        (void)mf_sync_commit(e, 100u + i, 2u, 0u, 0ull);
    }

    /* Read pixel first: drains async worker and waits on GPU so all 12 commits have executed */
    uint8_t px[4] = { 0, 0, 0, 0 };
    int px_ok = vk_test_read_pixel(e, 101u, W, H, 16u, 16u, px) &&
                px[0] > 240u && px[1] < 15u && px[2] < 15u && px[3] > 240u;

    uint64_t bakes_mid = mf_nib_counter(e, "subsys.vk", "desc_bakes") - bakes_0;
    uint64_t scans_mid = mf_nib_counter(e, "subsys.vk", "desc_dyn_scans") - scans_0;

    /* Single real Present must advance the ring once and flush all 12 accumulated bakes */
    vk_test_commit_present(e);
    vk_test_wait_idle(e->core, 5000u);
    uint64_t bakes_after = mf_nib_counter(e, "subsys.vk", "desc_bakes") - bakes_0;

    int ok = (bakes_mid == 0ull && scans_mid == 0ull && bakes_after == 12ull && px_ok);
    printf("[%s] K1_MIDFRAME_NO_RING_ROTATE_GPU: bakes_mid=%llu scans_mid=%llu bakes_after=%llu px=(%u,%u,%u,%u)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)bakes_mid, (unsigned long long)scans_mid,
           (unsigned long long)bakes_after, px[0], px[1], px[2], px[3]);
    return ok;
}

static int test_k2_async_mode2_zero_drain_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    static const float kBlue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };

    vk_test_wait_idle(e->core, 5000u);
    uint64_t drains_0 = mf_nib_station_samples(e, "subsys.vk", "vk_async_sync_drain");
    uint64_t prev_cfn = 0ull;
    int mono_ok = 1;

    vk_test_write_ds_img(e, 11u, 0u, 0u, 1u, 102u, 1u); /* green source texture */
    for (uint32_t i = 0u; i < 8u; i++) {
        mf_draw_sampled_to_rt(e, 101u, 11u, W, H, kBlue);
        vk_ans_sync_pkt_t a = mf_sync_commit(e, 200u + i, 2u, 0u, 0ull);
        if (i > 0u && a.committed_fn <= prev_cfn) mono_ok = 0;
        prev_cfn = a.committed_fn;
    }

    /* Idle repeat (mode=2, arg1=0) while worker is active must NOT bump committed_fn or drain */
    vk_ans_sync_pkt_t idle_a = mf_sync_commit(e, 250u, 2u, 0u, 0ull);
    uint64_t drains_mid = mf_nib_station_samples(e, "subsys.vk", "vk_async_sync_drain") - drains_0;

    uint8_t px[4] = { 0, 0, 0, 0 };
    int px_ok = vk_test_read_pixel(e, 101u, W, H, 16u, 16u, px) &&
                px[0] < 15u && px[1] > 240u && px[2] < 15u && px[3] > 240u;

    /* Real frame end via mode=1 (no empty present_copy) */
    (void)mf_sync_commit(e, 260u, 1u, 0u, 0ull);
    vk_test_wait_idle(e->core, 5000u);

    int ok = (drains_mid == 0ull && mono_ok && idle_a.committed_fn == prev_cfn &&
              idle_a.wait_fn == prev_cfn && px_ok);
    printf("[%s] K2_ASYNC_MODE2_ZERO_DRAIN_GPU: drains_mid=%llu mono=%d idle_cfn=%llu/%llu px=(%u,%u,%u,%u)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)drains_mid, mono_ok,
           (unsigned long long)idle_a.committed_fn, (unsigned long long)prev_cfn,
           px[0], px[1], px[2], px[3]);
    return ok;
}

static int test_k3_async_query_work_failclosed_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    static const float kBlack[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    uint8_t cb_buf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cb_buf, sizeof(cb_buf));
    for (uint32_t k = 0u; k < 4u; k++) {
        vk_cb_begin_dyn_clear(&cb, 101u, 37u, W, H, kBlack);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_bind_ds(&cb, 0u, 10u, 1u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
    }

    /* Keep async worker active, commit mid-frame, then send pure-CPU FENCE_CTRL + CREATE_BUFFER */
    for (uint32_t k = 0u; k < 6u; k++) mf_submit_cb_async(e, cb.buf, cb.len);
    vk_ans_sync_pkt_t commit_a = mf_sync_commit(e, 300u, 2u, 0u, 0ull);

    vk_fence_ctrl_pkt_t fcp;
    bs_mem_zero(e->mem, &fcp, sizeof(fcp));
    fcp.op = 0u; /* CREATE */ fcp.fence_id = 400u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_FENCE_CTRL, &fcp, (uint32_t)sizeof(fcp),
                         NULL, 0u, NULL);

    vk_create_buf_pkt_t cbp;
    bs_mem_zero(e->mem, &cbp, sizeof(cbp));
    cbp.slot = 500u; cbp.gen = 1u; cbp.byte_size = 256u; cbp.usage = 0x80u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_BUFFER, &cbp, (uint32_t)sizeof(cbp),
                         NULL, 0u, NULL);

    vk_ans_sync_pkt_t q_idle = mf_sync_commit(e, 301u, 2u, 1u, 0ull);

    /* Enqueue real GPU work -> (mode=2, arg1=1) must report committed_fn + 1 */
    mf_submit_cb_async(e, cb.buf, cb.len);
    vk_ans_sync_pkt_t q_busy = mf_sync_commit(e, 302u, 2u, 1u, 0ull);

    /* Flush and finish frame cleanly */
    (void)mf_sync_commit(e, 303u, 1u, 0u, 0ull);
    vk_test_wait_idle(e->core, 5000u);

    int ok = (q_idle.committed_fn == commit_a.committed_fn &&
              q_idle.wait_fn == q_idle.committed_fn &&
              q_busy.wait_fn == q_busy.committed_fn + 1ull);
    printf("[%s] K3_ASYNC_QUERY_WORK_FAILCLOSED_GPU: commit_fn=%llu idle=(%llu,%llu) busy=(%llu,%llu)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)commit_a.committed_fn,
           (unsigned long long)q_idle.committed_fn, (unsigned long long)q_idle.wait_fn,
           (unsigned long long)q_busy.committed_fn, (unsigned long long)q_busy.wait_fn);
    return ok;
}

static int test_k4_ring_wrap_midframe_reprime_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    static const float kBlack[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    int all_ok = 1;

    /* 6 frames x 6 mid-frame commits rotates through all 3 descriptor rings twice (0->1->2->0->1->2) */
    for (uint32_t frame = 0u; frame < 6u; frame++) {
        uint32_t want_red = (frame & 1u) == 0u;
        for (uint32_t step = 0u; step < 6u; step++) {
            uint32_t src_tex = ((step == 5u) ? (want_red ? 100u : 102u)
                                             : ((step & 1u) ? 102u : 100u));
            vk_test_write_ds_img(e, 12u, 0u, 0u, 1u, src_tex, 1u);
            mf_draw_sampled_to_rt(e, 101u, 12u, W, H, kBlack);
            (void)mf_sync_commit(e, 400u + frame * 16u + step, 2u, 0u, 0ull);
        }
        /* Real frame end rotates ring slot while preserving latest mid-frame ring_commit_fn */
        vk_test_commit_present(e);
        vk_test_wait_idle(e->core, 5000u);

        uint8_t px[4] = { 0, 0, 0, 0 };
        int ok = vk_test_read_pixel(e, 101u, W, H, 16u, 16u, px) &&
                 (want_red ? (px[0] > 240u && px[1] < 15u && px[2] < 15u)
                           : (px[0] < 15u && px[1] > 240u && px[2] < 15u));
        if (!ok) {
            fprintf(stderr, "  frame=%u want_red=%u got=(%u,%u,%u,%u)\n",
                    frame, want_red, px[0], px[1], px[2], px[3]);
            all_ok = 0;
        }
    }
    printf("[%s] K4_RING_WRAP_MIDFRAME_REPRIME_GPU: 6 frames x 6 mid-frame commits across 3 rings (2 full wraps)\n",
           all_ok ? "PASS" : "FAIL");
    return all_ok;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 4u * 1024u * 1024u)) {
        fprintf(stderr, "[FAIL] test_vk_midframe_commit_gpu: boot failed\n");
        return 2;
    }

    const uint32_t W = 32u, H = 32u;
    const uint32_t FMT_RGBA8 = 37u;
    const uint32_t U_RT = 0x10u | 0x04u | 0x01u | 0x02u;
    static const float kRed[4]   = { 1.0f, 0.0f, 0.0f, 1.0f };
    static const float kGreen[4] = { 0.0f, 1.0f, 0.0f, 1.0f };

    vk_test_create_img(&env, 100u, W, H, FMT_RGBA8, U_RT); /* solid red source */
    vk_test_create_img(&env, 101u, W, H, FMT_RGBA8, U_RT); /* target RT */
    vk_test_create_img(&env, 102u, W, H, FMT_RGBA8, U_RT); /* solid green source */
    vk_test_create_sampler(&env, 1u);
    vk_test_create_dsl_pl_1b(&env, 1u, 1u /* COMBINED_IMAGE_SAMPLER */, 1u, 0x10u /* FRAG */);
    for (uint32_t ds = 10u; ds <= 12u; ds++) {
        vk_test_alloc_ds(&env, ds, 1u);
        vk_test_write_ds_img(&env, ds, 0u, 0u, 1u, 100u, 1u);
    }

    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 1u, 1u, 2u, FMT_RGBA8, W, H);
    vk_test_flush_pipelines(&env);

    /* Seed source textures 100 (red) and 102 (green) in baseline frame */
    uint8_t cb_buf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cb_buf, sizeof(cb_buf));
    vk_cb_begin_dyn_clear(&cb, 100u, FMT_RGBA8, W, H, kRed);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 102u, FMT_RGBA8, W, H, kGreen);
    vk_cb_end_rp(&cb);
    mf_submit_cb_async(&env, cb.buf, cb.len);
    vk_test_commit_present(&env);
    vk_test_wait_idle(env.core, 5000u);

    int fails = 0;
    if (!test_k1_midframe_no_ring_rotate_gpu(&env))    fails++;
    if (!test_k2_async_mode2_zero_drain_gpu(&env))     fails++;
    if (!test_k3_async_query_work_failclosed_gpu(&env)) fails++;
    if (!test_k4_ring_wrap_midframe_reprime_gpu(&env)) fails++;

    bs_nibbler_flush(env.nib);
    if (env.nib_hard_faults != 0u || env.nib_empty_passes != 0u) {
        fprintf(stderr, "[FAIL] nibbler faults=%u empty_passes=%u first=%s/%s\n",
                env.nib_hard_faults, env.nib_empty_passes,
                env.nib_first_reason, env.nib_first_op);
        fails++;
    }

    vk_test_env_destroy(&env);
    if (fails) {
        fprintf(stderr, "[FAIL] test_vk_midframe_commit_gpu: %d failure(s)\n", fails);
        return 1;
    }
    printf("[PASS] test_vk_midframe_commit_gpu: ALL 4 Kind 3A GPU checks passed (0 faults, 0 leaks)\n");
    return 0;
}
