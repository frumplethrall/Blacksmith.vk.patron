/*
 * Blacksmith/patrons/patron_vk/tests/test_p_vk_parallel_gpu.c
 * Real Apple Silicon Metal 4 GPU verification of parallel multi-threaded
 * VkCommandBuffer encoding in bs_subsys_vk (MTL_DEBUG_LAYER=1).
 * 100% bs_mem* memory operations.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"

#include <pthread.h>
#include <stdio.h>
#include <time.h>

#define NUM_THREADS 4u
#define PAR_BGRA8   44u

typedef struct worker_arg {
    bs_mem_t           *mem;
    p_vk_service_v1_t *vk;
    p_vk_rec_ctx_t    *rec;
    uint32_t            tex_id;
    uint32_t            src_buf_id;
    uint32_t            dst_buf_id;
    float               rgba[4];
    volatile int       *go_flag;
    int                 rc;
} worker_arg_t;

static int record_clear_and_copy(bs_mem_t *mem, p_vk_service_v1_t *vk, p_vk_rec_ctx_t *rec,
                                 uint32_t tex_id, uint32_t src_buf_id, uint32_t dst_buf_id,
                                 const float rgba[4]) {
    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, tex_id, PAR_BGRA8, 64u, 64u, rgba);
    vk_cb_end_rp(&cb);
    vk_cb_copy_buf(&cb, src_buf_id, dst_buf_id, 0u, 0u, 256u);
    return vk->exec_cmdbuf_parallel(vk->ctx, rec, cb.buf, cb.len);
}

static void *record_worker_fn(void *arg) {
    worker_arg_t *w = (worker_arg_t *)arg;
    while (!__atomic_load_n(w->go_flag, __ATOMIC_ACQUIRE)) {}
    w->rc = record_clear_and_copy(w->mem, w->vk, w->rec, w->tex_id, w->src_buf_id, w->dst_buf_id, w->rgba);
    return NULL;
}

static int ask_present_commit(bs_mem_t *mem, p_vk_service_v1_t *vk, uint32_t qid, uint32_t in_flight,
                              vk_ans_sync_pkt_t *out_ans) {
    vk_ask_pkt_t ask;
    bs_mem_zero(mem, &ask, sizeof(ask));
    ask.qid = qid; ask.query_type = VK_ASK_SYNC_COMMIT; ask.arg0 = 0u; ask.arg1 = in_flight;
    uint32_t alen = 0u;
    bs_mem_zero(mem, out_ans, sizeof(*out_ans));
    int rc = vk->exec_op(vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                         out_ans, (uint32_t)sizeof(*out_ans), &alen);
    return (rc == BS_FORGE_OK && alen >= sizeof(*out_ans)) ? 0 : -1;
}

static int verify_rt_and_buf(const vk_test_env_t *env, uint32_t tex_id, uint32_t dst_id,
                             const uint8_t exp_bgra[4], uint32_t word_base, const char *tag) {
    uint8_t px[4] = { 0 };
    if (!vk_test_read_pixel(env, tex_id, 64u, 64u, 32u, 32u, px) ||
        bs_mem_cmp(px, exp_bgra, 4u) != 0) {
        fprintf(stderr, "[FAIL] %s RT(%u): got=(%u,%u,%u,%u) exp=(%u,%u,%u,%u)\n",
                tag, tex_id, px[0], px[1], px[2], px[3],
                exp_bgra[0], exp_bgra[1], exp_bgra[2], exp_bgra[3]);
        return 1;
    }
    const uint32_t *dp = (const uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, dst_id, NULL);
    for (uint32_t i = 0u; i < 64u; i++) {
        if (!dp || dp[i] != (word_base | i)) {
            fprintf(stderr, "[FAIL] %s BUF(%u)[%u]: got=0x%x exp=0x%x\n",
                    tag, dst_id, i, dp ? dp[i] : 0u, word_base | i);
            return 1;
        }
    }
    return 0;
}

static int test_batched_per_frame_commit(const vk_test_env_t *env, p_vk_rec_ctx_t *recs[NUM_THREADS],
                                         const uint32_t tex_ids[NUM_THREADS],
                                         const uint32_t src_ids[NUM_THREADS],
                                         const uint32_t dst_ids[NUM_THREADS],
                                         const float kColors[NUM_THREADS][4],
                                         const uint8_t kExpBGRA[NUM_THREADS][4]) {
    int fails = 0;
    bs_core_stats_t st0, st1;
    bs_core_get_stats(env->core, &st0);
    uint64_t fn0 = 0ull, fn_last = 0ull, wait_last = 0ull;

    for (uint32_t f = 0u; f < 4u; f++) {
        for (uint32_t s = 0u; s < 2u; s++) {
            uint32_t *sp = (uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, src_ids[s], NULL);
            uint32_t *dp = (uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, dst_ids[s], NULL);
            if (!sp || !dp) return 1;
            for (uint32_t i = 0u; i < 64u; i++) {
                sp[i] = 0xB0000000u | (f << 20) | (s << 16) | i;
                dp[i] = 0u;
            }
            uint32_t ci = (f + s + 2u) % NUM_THREADS;
            if (record_clear_and_copy(env->mem, env->vk, recs[s], tex_ids[s], src_ids[s], dst_ids[s], kColors[ci]) != BS_FORGE_OK ||
                env->vk->commit_parallel(env->vk->ctx, &recs[s], 1u, 0ull) != BS_FORGE_OK) fails++;
        }
        vk_ans_sync_pkt_t ans;
        if (ask_present_commit(env->mem, env->vk, 100u + f, 3u, &ans) != 0) fails++;
        if (f == 0u) fn0 = ans.committed_fn;
        fn_last = ans.committed_fn;
        wait_last = ans.wait_fn;
    }

    vk_test_wait_idle(env->core, 5000u);
    bs_core_get_stats(env->core, &st1);
    if (st1.frames_committed - st0.frames_committed != 4ull ||
        fn_last != fn0 + 3ull || wait_last != fn0 + 1ull) {
        fprintf(stderr, "[FAIL] batched commit stats: delta=%llu fn_jump=%llu wait=%llu\n",
                (unsigned long long)(st1.frames_committed - st0.frames_committed),
                (unsigned long long)(fn_last - fn0), (unsigned long long)wait_last);
        fails++;
    }
    for (uint32_t s = 0u; s < 2u; s++) {
        uint32_t ci = (3u + s + 2u) % NUM_THREADS;
        fails += verify_rt_and_buf(env, tex_ids[s], dst_ids[s], kExpBGRA[ci],
                                   0xB0000000u | (3u << 20) | (s << 16), "batched");
    }

    vk_ans_sync_pkt_t reuse_ans;
    if (record_clear_and_copy(env->mem, env->vk, recs[0], tex_ids[0], src_ids[0], dst_ids[0], kColors[0]) != BS_FORGE_OK ||
        env->vk->commit_parallel(env->vk->ctx, &recs[0], 1u, 0ull) != BS_FORGE_OK ||
        record_clear_and_copy(env->mem, env->vk, recs[0], tex_ids[0], src_ids[0], dst_ids[0], kColors[1]) != BS_FORGE_OK ||
        env->vk->commit_parallel(env->vk->ctx, &recs[0], 1u, 0ull) != BS_FORGE_OK ||
        ask_present_commit(env->mem, env->vk, 200u, 3u, &reuse_ans) != 0) fails++;
    vk_test_wait_idle(env->core, 5000u);
    uint8_t px[4] = { 0 };
    if (!vk_test_read_pixel(env, tex_ids[0], 64u, 64u, 32u, 32u, px) || bs_mem_cmp(px, kExpBGRA[1], 4u) != 0) {
        fprintf(stderr, "[FAIL] mid-frame reuse RT[0]\n");
        fails++;
    }
    return fails;
}

typedef struct fb_worker_arg {
    p_vk_service_v1_t *vk;
    p_vk_rec_ctx_t    *rec;
    const uint8_t      *stream;
    uint32_t            len;
    volatile int       *go;
    int                 rc;
} fb_worker_arg_t;

static void *fb_worker_fn(void *arg) {
    fb_worker_arg_t *w = (fb_worker_arg_t *)arg;
    while (!__atomic_load_n(w->go, __ATOMIC_ACQUIRE)) {}
    w->rc = w->vk->exec_cmdbuf_parallel(w->vk->ctx, w->rec, w->stream, w->len);
    return NULL;
}

static int test_fallback_single_lock(const vk_test_env_t *env, p_vk_rec_ctx_t *rec0, p_vk_rec_ctx_t *rec1,
                                     uint32_t src_id, uint32_t dst_id) {
    const uint32_t kScissorOps = 8000u;
    uint32_t cap = (uint32_t)(sizeof(vk_cmd_bind_pipe_t) + kScissorOps * sizeof(vk_cmd_scissor_t) + sizeof(vk_cmd_copy_buf_t));
    uint8_t *raw = (uint8_t *)bs_mem_host_calloc(env->mem, 1u, cap);
    if (!raw) return 1;

    vk_cb_t cb;
    vk_cb_init(&cb, env->mem, raw, cap);
    vk_cb_bind_pipe(&cb, 0u, 0u);
    for (uint32_t i = 0u; i < kScissorOps; i++) vk_cb_set_sc(&cb, (int32_t)(i & 15u), 0, 64u, 64u);
    vk_cb_copy_buf(&cb, src_id, dst_id, 0u, 0u, 256u);

    uint32_t *sp = (uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, src_id, NULL);
    uint32_t *dp = (uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, dst_id, NULL);
    if (!sp || !dp) { bs_mem_host_free(env->mem, raw); return 1; }
    for (uint32_t i = 0u; i < 64u; i++) { sp[i] = 0xC0000000u | i; dp[i] = 0u; }

    vk_ans_sync_pkt_t ans;
    env->vk->exec_cmdbuf_parallel(env->vk->ctx, rec0, cb.buf, cb.len);
    env->vk->commit_parallel(env->vk->ctx, &rec0, 1u, 0ull);
    ask_present_commit(env->mem, env->vk, 300u, 3u, &ans);
    vk_test_wait_idle(env->core, 5000u);

    int fails = 0;
    uint64_t t_dir = 0ull, t_par = 0ull;
    for (uint32_t r = 0u; r < 4u; r++) {
        uint64_t d0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        env->vk->exec_cmdbuf(env->vk->ctx, NULL, cb.buf, cb.len);
        env->vk->exec_cmdbuf(env->vk->ctx, NULL, cb.buf, cb.len);
        t_dir += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - d0;
        ask_present_commit(env->mem, env->vk, 310u + r, 3u, &ans);

        for (uint32_t i = 0u; i < 64u; i++) dp[i] = 0u;
        volatile int go = 0;
        fb_worker_arg_t a0 = { env->vk, rec0, cb.buf, cb.len, &go, -1 };
        fb_worker_arg_t a1 = { env->vk, rec1, cb.buf, cb.len, &go, -1 };
        pthread_t t0, t1;
        pthread_create(&t0, NULL, fb_worker_fn, &a0);
        pthread_create(&t1, NULL, fb_worker_fn, &a1);
        uint64_t p0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
        pthread_join(t0, NULL); pthread_join(t1, NULL);
        t_par += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - p0;
        if (a0.rc != BS_FORGE_OK || a1.rc != BS_FORGE_OK) fails++;
        p_vk_rec_ctx_t *pair[2] = { rec0, rec1 };
        env->vk->commit_parallel(env->vk->ctx, pair, 2u, 0ull);
        ask_present_commit(env->mem, env->vk, 320u + r, 3u, &ans);
        vk_test_wait_idle(env->core, 5000u);
    }
    for (uint32_t i = 0u; i < 64u; i++) if (dp[i] != (0xC0000000u | i)) { fails++; break; }

    double ratio = (t_dir > 0ull) ? ((double)t_par / (double)t_dir) : 99.0;
    if (ratio > 1.80) {
        fprintf(stderr, "[FAIL] fallback_single_lock contention ratio=%.2fx\n", ratio);
        fails++;
    } else {
        printf("[PASS] T_FALLBACK_SINGLE_LOCK: par2=%.1fus direct2=%.1fus ratio=%.2fx (2x8000 cmds + GPU copy exact)\n",
               (double)t_par / 4000.0, (double)t_dir / 4000.0, ratio);
    }
    bs_mem_host_free(env->mem, raw);
    return fails;
}

static int test_async_uma_snapshot_isolation(vk_test_env_t *env, uint32_t src_id, uint32_t dst_id) {
    uint32_t *sp = (uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, src_id, NULL);
    uint32_t *dp = (uint32_t *)env->vk->map_buffer_uma(env->vk->ctx, dst_id, NULL);
    for (uint32_t i = 0u; i < 64u; i++) { sp[i] = 0xC0DE0000u | i; dp[i] = 0u; }

    for (uint32_t k = 0u; k < 32u; k++) {
        vk_cb_t cb;
        vk_cb_init(&cb, env->mem, env->uma, 256u);
        vk_cb_copy_buf(&cb, src_id, dst_id, k * 4u, k * 4u, 4u);
        vk_submit_cmdbuf_pkt_t spkt;
        bs_mem_zero(env->mem, &spkt, sizeof(spkt));
        spkt.cmd_ref.offset = 0u; spkt.cmd_ref.length = cb.len; spkt.cmd_bytes = cb.len;
        env->vk->exec_op(env->vk->ctx, VK_KIND_SUBMIT_CMDBUF, &spkt, (uint32_t)sizeof(spkt), NULL, 0u, NULL);
        bs_mem_fill(env->mem, env->uma, 0xDEu, cb.len);
    }
    vk_ask_pkt_t ask;
    vk_ans_sync_pkt_t ans;
    uint32_t alen = 0u;
    bs_mem_zero(env->mem, &ask, sizeof(ask));
    bs_mem_zero(env->mem, &ans, sizeof(ans));
    ask.query_type = VK_ASK_SYNC_COMMIT; ask.arg0 = 1u;
    env->vk->exec_op(env->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
    vk_test_wait_idle(env->core, 5000u);

    uint32_t bad = 0u;
    for (uint32_t k = 0u; k < 32u; k++) if (dp[k] != (0xC0DE0000u | k)) bad++;
    if (bad > 0u) {
        fprintf(stderr, "[FAIL] ASYNC_UMA_SNAPSHOT: %u/32 corrupted\n", bad);
        return 1;
    }
    printf("PASS ASYNC_UMA_SNAPSHOT: 32/32 GPU copies exact despite immediate UMA slice overwrite\n");
    return 0;
}

/* Test 5 (from test_vk_mgrs_unit T6): Per-encoder ArgBuf heap priming on 2 parallel encoders. */
static int test_parallel_sampled_ds_draw_gpu(vk_test_env_t *env, p_vk_rec_ctx_t *rec0, p_vk_rec_ctx_t *rec1) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t u_rt = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    for (uint32_t i = 0u; i < 4u; i++) vk_test_create_img(env, 210u + i, W, H, 37u, u_rt);
    vk_test_create_sampler(env, 2u);
    vk_test_create_dsl_pl_1b(env, 20u, 1u /* CIS */, 1u, 0x10u);
    vk_test_alloc_ds(env, 20u, 20u); vk_test_write_ds_img(env, 20u, 0u, 0u, 1u, 210u, 2u);
    vk_test_alloc_ds(env, 21u, 20u); vk_test_write_ds_img(env, 21u, 0u, 0u, 1u, 211u, 2u);
    vk_test_upload_shader(env, 20u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(env, 21u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_create_gfx_pso(env, 20u, 20u, 20u, 21u, 37u, W, H);
    vk_test_flush_pipelines(env);

    const float cols[2][4] = { { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 0.0f, 1.0f, 1.0f } };
    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env->mem, buf, (uint32_t)sizeof(buf));
    for (uint32_t i = 0u; i < 2u; i++) {
        vk_cb_begin_dyn_clear(&cb, 210u + i, 37u, W, H, cols[i]);
        vk_cb_end_rp(&cb);
    }
    env->vk->exec_cmdbuf(env->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(env, 1u);

    p_vk_rec_ctx_t *pair[2] = { rec0, rec1 };
    for (uint32_t i = 0u; i < 2u; i++) {
        vk_cb_init(&cb, env->mem, buf, (uint32_t)sizeof(buf));
        vk_cb_draw_quad_pass(&cb, 212u + i, 37u, W, H, 20u, 20u + i, 20u);
        if (env->vk->exec_cmdbuf_parallel(env->vk->ctx, pair[i], cb.buf, cb.len) != BS_FORGE_OK) return 1;
    }
    if (env->vk->commit_parallel(env->vk->ctx, pair, 2u, 900ull) != BS_FORGE_OK) return 1;
    vk_test_wait_idle(env->core, 5000u);

    uint8_t p0[4] = { 0 }, p1[4] = { 0 };
    int ok0 = vk_test_read_pixel(env, 212u, W, H, 16u, 16u, p0);
    int ok1 = vk_test_read_pixel(env, 213u, W, H, 16u, 16u, p1);
    if (!ok0 || !ok1 || p0[0] != 255u || p0[2] != 0u || p1[0] != 0u || p1[2] != 255u) {
        fprintf(stderr, "[FAIL] PARALLEL_SAMPLED_DS_DRAW: dst0=(%u,%u,%u) dst1=(%u,%u,%u)\n",
                p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
        return 1;
    }
    printf("PASS PARALLEL_SAMPLED_DS_DRAW: 2 parallel encoders bound ArgBuf sampled DS -> pixel-exact Red & Blue\n");
    return 0;
}

/* Test 6 (from test_vk_wave_d_unit D4a/D4b/D4c/D6c): LOAD/STORE_OP_NONE, neg VP + neg scissor clip,
 * null VB (slot=0, gen=0), and zero-len PUSH_CONST on parallel recorder. */
static int test_parallel_edge_cases_gpu(vk_test_env_t *env, p_vk_rec_ctx_t *rec) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t u_rt = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    vk_test_create_img(env, 220u, W, H, 37u, u_rt);
    vk_test_create_img(env, 221u, W, H, 37u, u_rt);
    vk_test_upload_shader(env, 30u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(env, 31u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(env, 30u, 0u, 30u, 31u, 37u, W, H);
    vk_test_flush_pipelines(env);

    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f }, red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    uint8_t buf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env->mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 220u, 37u, W, H, green); vk_cb_end_rp(&cb);

    vk_wire_dyn_att_t a_none = vk_test_dyn_att(220u, 37u, W, H, 1000400000u, 1000301000u);
    vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &a_none); vk_cb_end_rp(&cb);

    vk_cb_begin_dyn_clear(&cb, 221u, 37u, W, H, red);
    vk_cb_bind_pipe(&cb, 30u, 0u);
    vk_cb_set_vp(&cb, 0.0f, (float)H, (float)W, -(float)H, W, H);
    vk_cb_set_sc(&cb, -8, -8, 24u, 24u);
    vk_cmd_bind_vb_t vb; bs_mem_zero(env->mem, &vb, sizeof(vb));
    vb.h.op = VK_CMD_BIND_VB; vb.h.size = (uint16_t)sizeof(vb);
    vk_cb_emit(&cb, &vb, (uint32_t)sizeof(vb));
    vk_cmd_push_const_t pc0; bs_mem_zero(env->mem, &pc0, sizeof(pc0));
    pc0.h.op = VK_CMD_PUSH_CONST; pc0.h.size = (uint16_t)sizeof(pc0);
    vk_cb_emit(&cb, &pc0, (uint32_t)sizeof(pc0));
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    if (env->vk->exec_cmdbuf_parallel(env->vk->ctx, rec, cb.buf, cb.len) != BS_FORGE_OK ||
        env->vk->commit_parallel(env->vk->ctx, &rec, 1u, 950ull) != BS_FORGE_OK) return 1;
    vk_test_wait_idle(env->core, 5000u);

    uint8_t pn[4] = { 0 }, pin[4] = { 0 }, pout[4] = { 0 };
    int ok = vk_test_read_pixel(env, 220u, W, H, 8u, 8u, pn) &&
             vk_test_read_pixel(env, 221u, W, H, 8u, 8u, pin) &&
             vk_test_read_pixel(env, 221u, W, H, 24u, 24u, pout) &&
             pn[1] == 255u && pn[0] == 0u &&
             pin[1] == 255u && pin[0] == 0u &&
             pout[0] == 255u && pout[1] == 0u;
    if (!ok) {
        fprintf(stderr, "[FAIL] PARALLEL_EDGE_CASES: none=(%u,%u) in=(%u,%u) out=(%u,%u)\n",
                pn[0], pn[1], pin[0], pin[1], pout[0], pout[1]);
        return 1;
    }
    printf("PASS PARALLEL_EDGE_CASES: LOAD/STORE_OP_NONE + neg-VP/scissor clip + null VB + 0B push_const exact!\n");
    return 0;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 2u * 1024u * 1024u) ||
        !env.vk->rec_ctx_create || !env.vk->exec_cmdbuf_parallel || !env.vk->commit_parallel) {
        vk_test_env_destroy(&env);
        return 2;
    }

    static const float kColors[NUM_THREADS][4] = {
        { 1.0f, 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f, 1.0f },
        { 0.0f, 0.0f, 1.0f, 1.0f }, { 1.0f, 1.0f, 0.0f, 1.0f },
    };
    static const uint8_t kExpBGRA[NUM_THREADS][4] = {
        { 0u, 0u, 255u, 255u }, { 0u, 255u, 0u, 255u },
        { 255u, 0u, 0u, 255u }, { 0u, 255u, 255u, 255u },
    };

    vk_test_create_dev_mem(&env, 1u, 1024u * 1024u);
    uint32_t tex_ids[NUM_THREADS], src_ids[NUM_THREADS], dst_ids[NUM_THREADS];
    p_vk_rec_ctx_t *recs[NUM_THREADS];
    for (uint32_t t = 0u; t < NUM_THREADS; t++) {
        tex_ids[t] = 101u + t; src_ids[t] = 201u + t * 2u; dst_ids[t] = 202u + t * 2u;
        vk_test_create_img(&env, tex_ids[t], 64u, 64u, PAR_BGRA8,
                           VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
        vk_test_bind_buf(&env, 1u, src_ids[t], 4096u, (uint64_t)(t * 2u) * 4096ull);
        vk_test_bind_buf(&env, 1u, dst_ids[t], 4096u, (uint64_t)(t * 2u + 1u) * 4096ull);
        recs[t] = env.vk->rec_ctx_create(env.vk->ctx);
        if (!recs[t]) { vk_test_env_destroy(&env); return 2; }
    }
    bs_forge_flush_async(env.forge);

    for (uint32_t t = 0u; t < NUM_THREADS; t++) {
        uint32_t *sp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, src_ids[t], NULL);
        uint32_t *dp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, dst_ids[t], NULL);
        for (uint32_t i = 0u; i < 64u; i++) { sp[i] = 0xA0000000u | (t << 16) | i; dp[i] = 0u; }
    }

    volatile int go = 0;
    pthread_t thrs[NUM_THREADS];
    worker_arg_t wargs[NUM_THREADS];
    for (uint32_t t = 0u; t < NUM_THREADS; t++) {
        wargs[t] = (worker_arg_t){ env.mem, env.vk, recs[t], tex_ids[t], src_ids[t], dst_ids[t],
                                   { kColors[t][0], kColors[t][1], kColors[t][2], kColors[t][3] }, &go, -1 };
        pthread_create(&thrs[t], NULL, record_worker_fn, &wargs[t]);
    }
    __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
    for (uint32_t t = 0u; t < NUM_THREADS; t++) pthread_join(thrs[t], NULL);

    int fails = (env.vk->commit_parallel(env.vk->ctx, recs, NUM_THREADS, 1ull) != BS_FORGE_OK) ? 1 : 0;
    vk_test_wait_idle(env.core, 5000u);
    for (uint32_t t = 0u; t < NUM_THREADS; t++) {
        if (wargs[t].rc != BS_FORGE_OK) fails++;
        fails += verify_rt_and_buf(&env, tex_ids[t], dst_ids[t], kExpBGRA[t], 0xA0000000u | (t << 16), "parallel");
    }

    fails += test_batched_per_frame_commit(&env, recs, tex_ids, src_ids, dst_ids, kColors, kExpBGRA);
    fails += test_fallback_single_lock(&env, recs[0], recs[1], src_ids[0], dst_ids[0]);
    fails += test_async_uma_snapshot_isolation(&env, src_ids[0], dst_ids[0]);
    fails += test_parallel_sampled_ds_draw_gpu(&env, recs[0], recs[1]);
    fails += test_parallel_edge_cases_gpu(&env, recs[0]);

    for (uint32_t t = 0u; t < NUM_THREADS; t++) env.vk->rec_ctx_destroy(env.vk->ctx, recs[t]);
    vk_test_env_destroy(&env);

    if (fails == 0) printf("BS_SUBSYS_VK_PARALLEL_PASS: 4 threads -> 4 MTL4CommandBuffers -> 1 commit + 4x batched per-frame commits exact\n");
    else fprintf(stderr, "BS_SUBSYS_VK_PARALLEL_FAIL: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
