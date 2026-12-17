/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_rg_regress_gpu.c
 * Real Metal 4 GPU regression tests for render-graph resource-lifetime and
 * logical->physical resolution hazards (R1-R6). 100% bs_mem* memory operations.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_shader_contract.h"
#include "bs_bellows_os.h"
#include "bs_nibbler.h"
#include "bs_abi_window_types.h"
#include "p_vk_kit_spirv.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define RG_UPDATE_CHUNK_BYTES  65536u
#define RG_STAGING_FLOOD_COUNT 1600u
#define RG_UMA_POOL_BYTES      (1u * 1024u * 1024u)
#define RG_PATTERN_FIRST       0xA0A0A0A0u
#define RG_PATTERN_FLOOD       0xB1B1B1B1u
#define RG_QUERY_COUNT         4096u
#define RG_QUERY_STRIDE        16u
#define RG_QUERY_FLAGS         (1u | 4u)
#define RG_RT_DIM              64u
#define RG_VK_FMT_BGRA8        44u
#define RG_RT_USAGE            (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC | \
                                VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_SAMPLED)

static void rg_fill_u32(uint8_t *dst, uint32_t byte_size, uint32_t pattern) {
    uint32_t *w = (uint32_t *)dst;
    for (uint32_t i = 0u; i < byte_size / 4u; i++) w[i] = pattern;
}

static uint32_t rg_count_mismatches(const uint32_t *words, uint32_t count, uint32_t expected) {
    uint32_t bad = 0u;
    for (uint32_t i = 0u; i < count; i++) if (words[i] != expected) bad++;
    return bad;
}

static void rg_emit_query_op(vk_cb_t *cb, uint32_t op, uint32_t qp_id,
                             uint32_t first, uint32_t count, uint32_t dst_vbuf, uint32_t uma_off) {
    vk_cmd_query_op_t q;
    bs_mem_zero(cb->mem, &q, sizeof(q));
    q.h.op = VK_CMD_QUERY_OP; q.h.size = (uint16_t)sizeof(q);
    q.op = op; q.qp_id = qp_id; q.first = first; q.count = count;
    if (op == VK_QOP_COPY_RESULTS) {
        q.flags = RG_QUERY_FLAGS; q.dst_buf_slot = dst_vbuf; q.dst_buf_gen = 1u;
        q.copy_bytes = count * RG_QUERY_STRIDE; q.stride = RG_QUERY_STRIDE;
        q.scratch_ref.offset = uma_off; q.scratch_ref.length = count * RG_QUERY_STRIDE;
    }
    vk_cb_emit(cb, &q, (uint32_t)sizeof(q));
}

/* R1: vkCmdUpdateBuffer staging bytes stay intact when one cmdbuf floods staging allocator. */
static int test_r1_update_buf_staging_not_reused_before_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    vk_test_create_dev_mem(&env, 1u, 4ull * RG_UPDATE_CHUNK_BYTES);
    vk_test_bind_buf(&env, 1u, 301u, RG_UPDATE_CHUNK_BYTES, 0ull);
    vk_test_bind_buf(&env, 1u, 302u, RG_UPDATE_CHUNK_BYTES, RG_UPDATE_CHUNK_BYTES);
    rg_fill_u32(env.uma, RG_UPDATE_CHUNK_BYTES, RG_PATTERN_FIRST);
    rg_fill_u32(env.uma + RG_UPDATE_CHUNK_BYTES, RG_UPDATE_CHUNK_BYTES, RG_PATTERN_FLOOD);

    uint8_t wbuf[64];
    vk_cb_t wcb;
    vk_cb_init(&wcb, env.mem, wbuf, (uint32_t)sizeof(wbuf));
    vk_cb_update_buf(&wcb, 302u, RG_UPDATE_CHUNK_BYTES, 256u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, wcb.buf, wcb.len);
    vk_test_commit_sync(&env, 1u);
    bs_forge_flush_async(env.forge);

    uint32_t cap = (RG_STAGING_FLOOD_COUNT + 1u) * (uint32_t)sizeof(vk_cmd_update_buf_t);
    uint8_t *raw = (uint8_t *)bs_mem_host_alloc(env.mem, cap, 16u);
    if (!raw) { vk_test_env_destroy(&env); return 1; }
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, raw, cap);
    vk_cb_update_buf(&cb, 301u, 0u, RG_UPDATE_CHUNK_BYTES);
    for (uint32_t i = 0u; i < RG_STAGING_FLOOD_COUNT; i++) {
        vk_cb_update_buf(&cb, 302u, RG_UPDATE_CHUNK_BYTES, RG_UPDATE_CHUNK_BYTES);
    }
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    bs_mem_host_free(env.mem, raw);

    const uint32_t *first = (const uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 301u, NULL);
    const uint32_t *flood = (const uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 302u, NULL);
    const uint32_t words = RG_UPDATE_CHUNK_BYTES / 4u;
    uint32_t bad_f = first ? rg_count_mismatches(first, words, RG_PATTERN_FIRST) : words;
    uint32_t bad_x = flood ? rg_count_mismatches(flood, words, RG_PATTERN_FLOOD) : words;
    vk_test_env_destroy(&env);
    if (bad_f != 0u || bad_x != 0u) {
        fprintf(stderr, "[FAIL] R1_UPDATE_BUF_STAGING_LIFETIME: first_bad=%u flood_bad=%u\n", bad_f, bad_x);
        return 1;
    }
    printf("[PASS] R1_UPDATE_BUF_STAGING_LIFETIME: %u x 64 KiB updates in one cmdbuf, first update intact\n",
           RG_STAGING_FLOOD_COUNT + 1u);
    return 0;
}

/* R1 (query path): vkCmdCopyQueryPoolResults staging bytes stay intact under flood. */
static int test_r1_query_copy_staging_not_reused_before_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t copy_bytes = RG_QUERY_COUNT * RG_QUERY_STRIDE;
    vk_test_create_dev_mem(&env, 1u, 4ull * copy_bytes);
    vk_test_bind_buf(&env, 1u, 401u, copy_bytes, 0ull);
    vk_test_bind_buf(&env, 1u, 402u, copy_bytes, copy_bytes);
    for (uint32_t q = 1u; q <= 2u; q++) {
        vk_query_ctrl_pkt_t qc = { VK_QUERY_CTRL_CREATE, q, 2u /* TIMESTAMP */, 0u, RG_QUERY_COUNT, 0u };
        env.vk->exec_op(env.vk->ctx, VK_KIND_QUERY_CTRL, &qc, (uint32_t)sizeof(qc), NULL, 0u, NULL);
    }

    uint8_t wbuf[128];
    vk_cb_t wcb;
    vk_cb_init(&wcb, env.mem, wbuf, (uint32_t)sizeof(wbuf));
    rg_emit_query_op(&wcb, VK_QOP_COPY_RESULTS, 2u, 0u, 1u, 402u, 0u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, wcb.buf, wcb.len);
    vk_test_commit_sync(&env, 1u);
    bs_forge_flush_async(env.forge);

    uint32_t cap = (RG_QUERY_COUNT + 1u + RG_STAGING_FLOOD_COUNT) * (uint32_t)sizeof(vk_cmd_query_op_t);
    uint8_t *raw = (uint8_t *)bs_mem_host_alloc(env.mem, cap, 16u);
    if (!raw) { vk_test_env_destroy(&env); return 1; }
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, raw, cap);
    for (uint32_t i = 0u; i < RG_QUERY_COUNT; i++) rg_emit_query_op(&cb, VK_QOP_WRITE_TIMESTAMP, 1u, i, 1u, 0u, 0u);
    rg_emit_query_op(&cb, VK_QOP_COPY_RESULTS, 1u, 0u, RG_QUERY_COUNT, 401u, 0u);
    for (uint32_t i = 0u; i < RG_STAGING_FLOOD_COUNT; i++) {
        rg_emit_query_op(&cb, VK_QOP_COPY_RESULTS, 2u, 0u, RG_QUERY_COUNT, 402u, 0u);
    }
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    bs_mem_host_free(env.mem, raw);

    const uint64_t *first = (const uint64_t *)env.vk->map_buffer_uma(env.vk->ctx, 401u, NULL);
    const uint64_t *flood = (const uint64_t *)env.vk->map_buffer_uma(env.vk->ctx, 402u, NULL);
    uint32_t bad_f = 0u, bad_x = 0u;
    for (uint32_t i = 0u; i < RG_QUERY_COUNT; i++) {
        if (!first || first[i * 2u + 1u] != 1ull || first[i * 2u] == 0ull) bad_f++;
        if (!flood || flood[i * 2u + 1u] != 0ull) bad_x++;
    }
    vk_test_env_destroy(&env);
    if (bad_f != 0u || bad_x != 0u) {
        fprintf(stderr, "[FAIL] R1_QUERY_COPY_STAGING_LIFETIME: first_bad=%u flood_bad=%u\n", bad_f, bad_x);
        return 1;
    }
    printf("[PASS] R1_QUERY_COPY_STAGING_LIFETIME: %u x 64 KiB query copies in one cmdbuf, first copy intact\n",
           RG_STAGING_FLOOD_COUNT + 1u);
    return 0;
}

/* R1 (pipelined): 6 back-to-back commits reusing the same UMA source without wait_idle. */
static int test_r1_pipelined_commits_update_buf(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t N = 6u;
    vk_test_create_dev_mem(&env, 1u, (uint64_t)(N + 1u) * RG_UPDATE_CHUNK_BYTES);
    for (uint32_t k = 0u; k < N; k++) {
        vk_test_bind_buf(&env, 1u, 320u + k, RG_UPDATE_CHUNK_BYTES, (uint64_t)k * RG_UPDATE_CHUNK_BYTES);
    }
    for (uint32_t k = 0u; k < N; k++) {
        rg_fill_u32(env.uma, RG_UPDATE_CHUNK_BYTES, 0xC0000000u | ((k + 1u) << 16) | (k + 1u));
        uint8_t buf[64];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
        vk_cb_update_buf(&cb, 320u + k, 0u, RG_UPDATE_CHUNK_BYTES);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 0u);
    }
    vk_test_wait_idle(env.core, 10000u);

    uint32_t bad = 0u;
    for (uint32_t k = 0u; k < N; k++) {
        uint32_t pat = 0xC0000000u | ((k + 1u) << 16) | (k + 1u);
        const uint32_t *p = (const uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 320u + k, NULL);
        if (!p || rg_count_mismatches(p, RG_UPDATE_CHUNK_BYTES / 4u, pat) != 0u) bad++;
    }
    vk_test_env_destroy(&env);
    if (bad != 0u) {
        fprintf(stderr, "[FAIL] R1_PIPELINED_COMMITS_UPDATE_BUF: %u/%u corrupted\n", bad, N);
        return 1;
    }
    printf("[PASS] R1_PIPELINED_COMMITS_UPDATE_BUF: %u pipelined commits intact without wait_idle\n", N);
    return 0;
}

/* R2: Parallel recorder honors P3b zero-copy swap retargeting logical B -> phys(A). */
static int test_r2_parallel_pass_honors_p3b_swap(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f }, green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    vk_test_create_img(&env, 501u, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    vk_test_create_img(&env, 502u, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    bs_forge_flush_async(env.forge);
    uint32_t pa0 = vk_test_resolved_slot(&env, 501u);

    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 501u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, red);
    vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 501u, 502u, RG_RT_DIM, RG_RT_DIM);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t pre[4] = { 0 }, post[4] = { 0 };
    int pre_ok = vk_test_read_pixel(&env, 502u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, pre) &&
                 vk_test_resolved_slot(&env, 502u) == pa0 && pre[2] == 255u && pre[1] == 0u;

    p_vk_rec_ctx_t *rec = env.vk->rec_ctx_create(env.vk->ctx);
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 502u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, green);
    vk_cb_end_rp(&cb);
    int prc = env.vk->exec_cmdbuf_parallel(env.vk->ctx, rec, cb.buf, cb.len);
    env.vk->commit_parallel(env.vk->ctx, &rec, 1u, 1000ull);
    vk_test_wait_idle(env.core, 10000u);
    int post_ok = vk_test_read_pixel(&env, 502u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, post);
    env.vk->rec_ctx_destroy(env.vk->ctx, rec);
    vk_test_env_destroy(&env);

    if (!pre_ok || prc != BS_FORGE_OK || !post_ok || post[1] != 255u || post[2] != 0u) {
        fprintf(stderr, "[FAIL] R2_PARALLEL_HONORS_P3B_SWAP: pre=%d prc=%d post=(%u,%u,%u)\n",
                pre_ok, prc, post[0], post[1], post[2]);
        return 1;
    }
    printf("[PASS] R2_PARALLEL_HONORS_P3B_SWAP: parallel clear landed in swapped physical texture\n");
    return 0;
}

/* R3 (from test_vk_mgrs_unit T10): Bindless table honors P3b swap (R3a), and pinning refuses swap (R3b). */
static int test_r3_bindless_honors_p3b_swap_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    vk_test_create_dsl_pl_1b(&env, 10u, 2u /* SAMPLED_IMAGE */, 1024u /* >512u inline ArgBuf threshold -> bindless_map[] */, 0x1Fu);
    vk_test_alloc_ds(&env, 10u, 10u);
    for (uint32_t s = 601u; s <= 604u; s++) {
        vk_test_create_img(&env, s, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    }
    bs_forge_flush_async(env.forge);
    uint32_t pa0 = vk_test_resolved_slot(&env, 601u);
    uint32_t pd0 = vk_test_resolved_slot(&env, 604u);

    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f }, green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 601u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, red); vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 601u, 602u, RG_RT_DIM, RG_RT_DIM);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    vk_test_write_ds_img(&env, 10u, 0u, 2u, 2u, 602u, 0u);

    uint8_t px_b[4] = { 0 }, px_d[4] = { 0 };
    int r3a_ok = vk_test_read_pixel(&env, 602u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px_b) &&
                 vk_test_resolved_slot(&env, 602u) == pa0 && px_b[2] == 255u && px_b[1] == 0u;

    vk_test_write_ds_img(&env, 10u, 0u, 4u, 2u, 604u, 0u);
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 603u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, green); vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 603u, 604u, RG_RT_DIM, RG_RT_DIM);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint32_t pd1 = vk_test_resolved_slot(&env, 604u);
    int r3b_ok = vk_test_read_pixel(&env, 604u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px_d) &&
                 pd1 == pd0 && px_d[1] == 255u && px_d[2] == 0u;
    vk_test_env_destroy(&env);

    if (!r3a_ok || !r3b_ok) {
        fprintf(stderr, "[FAIL] R3_BINDLESS_HONORS_P3B_SWAP_GPU: r3a=%d r3b=%d pd=%u->%u\n", r3a_ok, r3b_ok, pd0, pd1);
        return 1;
    }
    printf("[PASS] R3_BINDLESS_HONORS_P3B_SWAP_GPU: R3a swapped to phys=%u, R3b pinned D=%u fell back to GPU blit (green)\n", pa0, pd0);
    return 0;
}

/* R4 (from test_vk_mgrs_unit T5/T7): 8-frame pipelined descriptor ring wrap without wait_idle. */
static int test_r4_pipelined_desc_ring_wrap_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t N = 8u;
    vk_test_create_dsl_pl_1b(&env, 1u, 6u /* UBO */, 1u, 0x10u);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsUboColorSpv, (uint32_t)(sizeof(kVkTestFsUboColorSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 1u, 1u, 2u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM);
    vk_test_create_dev_mem(&env, 2u, 4096ull);
    for (uint32_t k = 0u; k < N; k++) {
        vk_test_create_img(&env, 700u + k, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
        vk_test_bind_buf(&env, 2u, 700u + k, 256u, (uint64_t)k * 256ull);
        vk_test_alloc_ds(&env, 100u + k, 1u);
        vk_test_write_ds_buf(&env, 100u + k, 0u, 6u, 700u + k, 256u);
    }
    vk_test_flush_pipelines(&env);

    for (uint32_t k = 0u; k < N; k++) {
        float *u = (float *)env.vk->map_buffer_uma(env.vk->ctx, 700u + k, NULL);
        if (u) { u[0] = (float)(k + 1u) / (float)N; u[1] = 1.0f - u[0]; u[2] = 0.5f; u[3] = 1.0f; }
    }
    for (uint32_t k = 0u; k < N; k++) {
        uint8_t buf[512];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
        vk_cb_draw_quad_pass(&cb, 700u + k, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, 1u, 100u + k, 1u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_present_pkt_t pr;
        bs_mem_zero(env.mem, &pr, sizeof(pr));
        pr.frame_n = k + 1u; pr.flags = 1u;
        env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    }
    vk_test_wait_idle(env.core, 10000u);

    uint32_t bad = 0u;
    for (uint32_t k = 0u; k < N; k++) {
        uint8_t px[4] = { 0 };
        int ok = vk_test_read_pixel(&env, 700u + k, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px);
        int er = (int)((float)(k + 1u) / (float)N * 255.0f + 0.5f);
        int eg = (int)((1.0f - (float)(k + 1u) / (float)N) * 255.0f + 0.5f);
        if (!ok || abs((int)px[2] - er) > 2 || abs((int)px[1] - eg) > 2) bad++;
    }
    vk_test_env_destroy(&env);
    if (bad != 0u) {
        fprintf(stderr, "[FAIL] R4_PIPELINED_DESC_RING_WRAP_GPU: %u/%u mismatched\n", bad, N);
        return 1;
    }
    printf("[PASS] R4_PIPELINED_DESC_RING_WRAP_GPU: %u/8 pipelined frames wrapped desc ring with exact UBO colors\n", N);
    return 0;
}

/* R5 (from test_vk_wave_d_unit D6b): Tier-2 2-mip BC1 parent (>=4096) + non-alias sub-mip view. */
static int test_r5_tier2_bc1_subview_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    vk_create_img_pkt_t ip;
    bs_mem_zero(env.mem, &ip, sizeof(ip));
    ip.slot = 801u; ip.gen = 1u; ip.width = 64u; ip.height = 64u;
    ip.pixel_format = 131u; ip.mip_levels = 2u; ip.array_layers = 1u;
    ip.image_type = 1u; ip.reserved = 1u | (1u << 8);
    ip.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(&env, 801u);

    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 802u; vp.gen = 1u; vp.src_slot = 801u; vp.src_gen = 1u;
    vp.pixel_format = 131u; vp.tex_type = 1u; vp.base_mip = 1u; vp.mip_count = 1u;
    vp.layer_count = 1u; vp.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 802u);
    bs_forge_flush_async(env.forge);

    uint32_t par = vk_test_resolved_slot(&env, 801u), vw = vk_test_resolved_slot(&env, 802u);
    vk_test_env_destroy(&env);
    if (par < 4096u || vw == 0u || vw == par) {
        fprintf(stderr, "[FAIL] R5_TIER2_BC1_SUBVIEW_GPU: par=%u view=%u\n", par, vw);
        return 1;
    }
    printf("[PASS] R5_TIER2_BC1_SUBVIEW_GPU: Tier-2 BC1 parent=%u + mip1 view=%u resolved cleanly\n", par, vw);
    return 0;
}

/* R6 (from test_vk_wave_e_unit E3a/E6a): RG-aliased image barrier breaks deferred pass (R6a)
 * and unattached deferred clear on RG-aliased sampled texture flushes before pass reads it (R6b). */
static int test_r6_rg_alias_barrier_and_unattached_clear_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    vk_test_create_dsl_pl_1b(&env, 20u, 1u /* CIS */, 1u, 0x10u);
    vk_test_create_sampler(&env, 20u);
    vk_test_upload_shader(&env, 20u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 21u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_create_gfx_pso(&env, 20u, 20u, 20u, 21u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM);

    for (uint32_t s = 810u; s <= 815u; s++) {
        vk_test_create_img(&env, s, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    }
    vk_test_alloc_ds(&env, 20u, 20u); vk_test_write_ds_img(&env, 20u, 0u, 0u, 1u, 811u, 20u);
    vk_test_alloc_ds(&env, 21u, 20u); vk_test_write_ds_img(&env, 21u, 0u, 0u, 1u, 814u, 20u);
    vk_test_flush_pipelines(&env);

    uint32_t pa0 = vk_test_resolved_slot(&env, 810u), pc0 = vk_test_resolved_slot(&env, 813u);
    const float red[4]   = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    const float blue[4]  = { 0.0f, 0.0f, 1.0f, 1.0f };

    uint8_t buf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 810u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, red); vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 810u, 811u, RG_RT_DIM, RG_RT_DIM);
    vk_cb_begin_dyn_clear(&cb, 813u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, red); vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 813u, 814u, RG_RT_DIM, RG_RT_DIM);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    int remap_b = (vk_test_resolved_slot(&env, 811u) == pa0);
    int remap_d = (vk_test_resolved_slot(&env, 814u) == pc0);

    uint32_t slot_b = 811u;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 811u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, green); vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0ull, 0ull, 0u, &slot_b, 1u);
    vk_cb_draw_quad_pass(&cb, 812u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, 20u, 20u, 20u);

    vk_cb_clear_img(&cb, 814u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, blue);
    vk_cb_draw_quad_pass(&cb, 815u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, 20u, 21u, 20u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t px1[4] = { 0 }, px2[4] = { 0 };
    int r6a_ok = remap_b && vk_test_read_pixel(&env, 812u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px1) &&
                 px1[0] == 0u && px1[1] == 255u && px1[2] == 0u;
    int r6b_ok = remap_d && vk_test_read_pixel(&env, 815u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px2) &&
                 px2[0] == 255u && px2[1] == 0u && px2[2] == 0u;
    vk_test_env_destroy(&env);

    if (cb.overflow || !r6a_ok || !r6b_ok) {
        fprintf(stderr, "[FAIL] R6_RG_ALIAS_BARRIER_AND_UNATTACHED_CLEAR_GPU: r6a=%d(%u,%u,%u) r6b=%d(%u,%u,%u)\n",
                r6a_ok, px1[0], px1[1], px1[2], r6b_ok, px2[0], px2[1], px2[2]);
        return 1;
    }
    printf("[PASS] R6_RG_ALIAS_BARRIER_AND_UNATTACHED_CLEAR_GPU: RG-aliased barrier (green) + unattached deferred clear flush (blue) exact\n");
    return 0;
}

/* R7: Vulkan §7.1 image-only Render->Compute execution barrier flushes render_pending_for_comp (R7a),
 * and graphics-only image barrier on parent 2DArray breaks open deferred pass on 2D slice view (R7b). */
static int test_r7_img_barrier_render_comp_exec_dep_and_view_alias_gpu(void) {
    setenv("MTLF_VK_RG_STATS", "1", 1);
    vk_test_env_t env;
    int booted = vk_test_env_boot(&env, RG_UMA_POOL_BYTES);
    unsetenv("MTLF_VK_RG_STATS");
    if (!booted) { vk_test_env_destroy(&env); return 1; }

    /* 2-layer 2DArray parent (901) + single-slice 2D view layer 0 (902) + output RT (903) + SSBO (905) */
    vk_create_img_pkt_t ip;
    bs_mem_zero(env.mem, &ip, sizeof(ip));
    ip.slot = 901u; ip.gen = 1u; ip.width = RG_RT_DIM; ip.height = RG_RT_DIM;
    ip.pixel_format = RG_VK_FMT_BGRA8; ip.mip_levels = 1u; ip.array_layers = 2u;
    ip.image_type = 1u; ip.reserved = 1u; ip.vk_usage = RG_RT_USAGE;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(&env, 901u);

    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 902u; vp.gen = 1u; vp.src_slot = 901u; vp.src_gen = 1u;
    vp.pixel_format = RG_VK_FMT_BGRA8; vp.tex_type = 1u; vp.base_mip = 0u; vp.mip_count = 1u;
    vp.base_layer = 0u; vp.layer_count = 1u; vp.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 902u);

    vk_test_create_img(&env, 903u, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    vk_test_create_dev_mem(&env, 3u, 4096ull);
    vk_test_bind_buf(&env, 3u, 905u, 256u, 0ull);

    /* Compute PSO writing 0xCAFE1234 into SSBO 905 (does NOT touch 901/902!) */
    vk_test_create_dsl_pl_1b(&env, 30u, 7u /* STORAGE_BUFFER */, 1u, 0x20u);
    vk_test_upload_shader(&env, 30u, kVkTestCsWriteConstSpv, (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u));
    vk_test_create_compute_pso(&env, 30u, 30u, 30u);
    vk_test_alloc_ds(&env, 30u, 30u);
    vk_test_write_ds_buf(&env, 30u, 0u, 7u, 905u, 256u);

    /* Graphics PSOs: 32 writes solid green into 902 (no texture reads), 31 samples 902 into 903 */
    vk_test_create_dsl_pl_1b(&env, 31u, 1u /* CIS */, 1u, 0x10u);
    vk_test_create_sampler(&env, 31u);
    vk_test_upload_shader(&env, 31u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 32u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_upload_shader(&env, 33u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(&env, 31u, 31u, 31u, 32u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM);
    vk_test_create_gfx_pso(&env, 32u, 31u, 31u, 33u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM);
    vk_test_alloc_ds(&env, 31u, 31u);
    vk_test_write_ds_img(&env, 31u, 0u, 0u, 1u, 902u, 31u);
    vk_test_flush_pipelines(&env);

    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    uint32_t par_slot = 901u;
    uint8_t buf[1536];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));

    /* R7a: Real draw pass into slice view 902 -> image-only barrier on parent 901
     *      (src=EARLY|LATE_Z, dst=COMPUTE|FRAG|VTX) -> compute dispatch touching only SSBO 905.
     *      Vulkan §7.1 execution barrier MUST flush render_pending_for_comp (nobar_comp == 0)! */
    vk_cb_begin_dyn_clear(&cb, 902u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, blue);
    vk_cb_bind_pipe(&cb, 32u, 0u);
    vk_cb_set_vp_sc(&cb, RG_RT_DIM, RG_RT_DIM);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x301ull, 0x889ull, 0x400ull, 0x20ull, 0u, &par_slot, 1u);
    vk_cb_bind_pipe(&cb, 30u, 1u);
    vk_cb_bind_ds(&cb, 0u, 30u, 30u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);

    /* R7b: Real draw pass into slice view 902 (deferred pass stays open) -> graphics-only image
     *      barrier on parent 901 (src=COLOR_ATT, dst=FRAGMENT) -> render pass sampling view 902 into 903.
     *      Parent barrier MUST break deferred pass on child view (brk_bar >= 2: R7a + R7b)! */
    vk_cb_begin_dyn_clear(&cb, 902u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, blue);
    vk_cb_bind_pipe(&cb, 32u, 0u);
    vk_cb_set_vp_sc(&cb, RG_RT_DIM, RG_RT_DIM);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0x100ull, 0x20ull, 0u, &par_slot, 1u);
    vk_cb_draw_quad_pass(&cb, 903u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, 31u, 31u, 31u);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    const uint32_t *ssbo = (const uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 905u, NULL);
    uint32_t ssbo_v = ssbo ? ssbo[0] : 0u;
    uint8_t px[4] = { 0 };
    int px_ok = vk_test_read_pixel(&env, 903u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px) &&
                px[0] == 0u && px[1] == 255u && px[2] == 0u;

    p_vk_rg_stats_t rg7;
    env.vk->get_rg_stats(env.vk->ctx, &rg7);
    vk_test_env_destroy(&env);

    if (cb.overflow || ssbo_v != 0xCAFE1234u || !px_ok ||
        rg7.nobar_comp_dispatches != 0u || rg7.deferred_break_barrier < 2ull) {
        fprintf(stderr, "[FAIL] R7_IMG_BARRIER_EXEC_DEP_AND_VIEW_ALIAS: ssbo=0x%08x px=(%u,%u,%u) nobar_comp=%u(exp 0) brk_bar=%llu(exp >=2)\n",
                ssbo_v, px[0], px[1], px[2], rg7.nobar_comp_dispatches,
                (unsigned long long)rg7.deferred_break_barrier);
        return 1;
    }
    printf("[PASS] R7_IMG_BARRIER_EXEC_DEP_AND_VIEW_ALIAS: nobar_comp=0, brk_bar=%llu, ssbo=0x%08x, view_px=(%u,%u,%u)\n",
           (unsigned long long)rg7.deferred_break_barrier, ssbo_v, px[0], px[1], px[2]);
    return 0;
}

typedef struct rg_spv_b { uint32_t w[512]; uint32_t n; } rg_spv_b_t;
static void rg_spv_init(rg_spv_b_t *s, uint32_t bound) {
    s->w[0] = 0x07230203u; s->w[1] = 0x00010300u; s->w[2] = 0u; s->w[3] = bound; s->w[4] = 0u; s->n = 5u;
}
#define RG_SPV(S, OP, ...) do { \
    const uint32_t _a[] = { __VA_ARGS__ }; \
    const uint32_t _k = (uint32_t)(sizeof(_a) / sizeof(_a[0])); \
    (S)->w[(S)->n++] = ((_k + 1u) << 16) | (uint32_t)(OP); \
    for (uint32_t _i = 0u; _i < _k; _i++) (S)->w[(S)->n++] = _a[_i]; \
} while (0)
#define RG_SPV0(S, OP) do { (S)->w[(S)->n++] = (1u << 16) | (uint32_t)(OP); } while (0)

/* R8 (Enshrouded global bindless clobber): Updating a regular PARTIALLY_BOUND (bf=0x4, cnt=1)
 * ArgBuf descriptor set MUST NOT overwrite bindless_map[0] owned by a cnt=32768 bindless DSL. */
static int test_r8_partially_bound_no_bindless_clobber_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    /* DSL 1: real global bindless (b0=SAMPLED_IMAGE cnt=32768 bf=0x4, b1=SAMPLER cnt=1) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl1;
    bs_mem_zero(env.mem, &dsl1, sizeof(dsl1));
    dsl1.h.dsl_id = 1u; dsl1.h.decl_count = 2u;
    dsl1.d[0].binding = 0u; dsl1.d[0].desc_type = 2u; dsl1.d[0].count = 32768u;
    dsl1.d[0].stage_flags = 0x20u; dsl1.d[0].binding_flags = 0x4u;
    dsl1.d[1].binding = 1u; dsl1.d[1].desc_type = 0u; dsl1.d[1].count = 1u;
    dsl1.d[1].stage_flags = 0x20u;
    uint32_t off1 = vk_test_uma_stage(&env, &dsl1, (uint32_t)sizeof(dsl1));

    /* DSL 2: regular single-texture PARTIALLY_BOUND (b0=SAMPLED_IMAGE cnt=1 bf=0x4) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl2;
    bs_mem_zero(env.mem, &dsl2, sizeof(dsl2));
    dsl2.h.dsl_id = 2u; dsl2.h.decl_count = 1u;
    dsl2.d[0].binding = 0u; dsl2.d[0].desc_type = 2u; dsl2.d[0].count = 1u;
    dsl2.d[0].stage_flags = 0x20u; dsl2.d[0].binding_flags = 0x4u;
    uint32_t off2 = vk_test_uma_stage(&env, &dsl2, (uint32_t)sizeof(dsl2));

    /* DSL 3: output SSBO (b0=STORAGE_BUFFER cnt=1) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl3;
    bs_mem_zero(env.mem, &dsl3, sizeof(dsl3));
    dsl3.h.dsl_id = 3u; dsl3.h.decl_count = 1u;
    dsl3.d[0].binding = 0u; dsl3.d[0].desc_type = 7u; dsl3.d[0].count = 1u; dsl3.d[0].stage_flags = 0x20u;
    uint32_t off3 = vk_test_uma_stage(&env, &dsl3, (uint32_t)sizeof(dsl3));

    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL;
    dc.id0 = 1u; dc.data_ref.offset = off1; dc.data_ref.length = (uint32_t)sizeof(dsl1);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    dc.id0 = 2u; dc.data_ref.offset = off2; dc.data_ref.length = (uint32_t)sizeof(dsl2);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    dc.id0 = 3u; dc.data_ref.offset = off3; dc.data_ref.length = (uint32_t)sizeof(dsl3);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl;
    bs_mem_zero(env.mem, &pl, sizeof(pl));
    pl.pl_id = 1u; pl.set_count = 2u; pl.dsl_ids[0] = 1u; pl.dsl_ids[1] = 3u;
    uint32_t poff = vk_test_uma_stage(&env, &pl, (uint32_t)sizeof(pl));
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = poff; dc.data_ref.length = (uint32_t)sizeof(pl);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_test_alloc_ds(&env, 1u, 1u);
    vk_test_alloc_ds(&env, 2u, 2u);
    vk_test_alloc_ds(&env, 3u, 3u);
    vk_test_create_sampler(&env, 1u);
    vk_test_create_img(&env, 801u, 8u, 8u, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    vk_test_create_img(&env, 802u, 8u, 8u, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    vk_test_create_buf(&env, 10u, 810u, 64u);

    /* CS: sample set0.b0[0] (RuntimeArray of 2D float image) with set0.b1 sampler -> set1.b0 SSBO float4 */
    rg_spv_b_t cs;
    rg_spv_init(&cs, 48u);
    RG_SPV(&cs, 17u, 1u); RG_SPV(&cs, 17u, 5301u); /* Shader + RuntimeDescriptorArray */
    RG_SPV(&cs, 14u, 0u, 1u);
    RG_SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
    RG_SPV(&cs, 16u, 4u, 17u, 1u, 1u, 1u);
    RG_SPV(&cs, 71u, 15u, 6u, 4u); RG_SPV(&cs, 71u, 16u, 2u); RG_SPV(&cs, 72u, 16u, 0u, 35u, 0u);
    RG_SPV(&cs, 71u, 20u, 34u, 0u); RG_SPV(&cs, 71u, 20u, 33u, 0u);
    RG_SPV(&cs, 71u, 21u, 34u, 0u); RG_SPV(&cs, 71u, 21u, 33u, 1u);
    RG_SPV(&cs, 71u, 22u, 34u, 1u); RG_SPV(&cs, 71u, 22u, 33u, 0u);
    RG_SPV(&cs, 19u, 2u); RG_SPV(&cs, 33u, 3u, 2u);
    RG_SPV(&cs, 22u, 5u, 32u); RG_SPV(&cs, 21u, 6u, 32u, 0u);
    RG_SPV(&cs, 23u, 7u, 5u, 2u); RG_SPV(&cs, 23u, 8u, 5u, 4u);
    RG_SPV(&cs, 25u, 9u, 5u, 1u, 0u, 0u, 0u, 1u, 0u);  /* Image 2D float */
    RG_SPV(&cs, 29u, 10u, 9u);                          /* RuntimeArray Image2D */
    RG_SPV(&cs, 32u, 11u, 0u, 10u);                     /* ptr UniformConstant RuntimeArray */
    RG_SPV(&cs, 32u, 12u, 0u, 9u);                      /* ptr UniformConstant Image2D */
    RG_SPV(&cs, 26u, 13u); RG_SPV(&cs, 27u, 14u, 9u);
    RG_SPV(&cs, 32u, 19u, 0u, 13u);
    RG_SPV(&cs, 29u, 15u, 5u); RG_SPV(&cs, 30u, 16u, 15u);
    RG_SPV(&cs, 32u, 17u, 12u, 16u); RG_SPV(&cs, 32u, 18u, 12u, 5u);
    RG_SPV(&cs, 43u, 6u, 23u, 0u); RG_SPV(&cs, 43u, 6u, 24u, 1u);
    RG_SPV(&cs, 43u, 6u, 25u, 2u); RG_SPV(&cs, 43u, 6u, 26u, 3u);
    RG_SPV(&cs, 43u, 5u, 27u, 0x3F000000u); RG_SPV(&cs, 43u, 5u, 28u, 0u);
    RG_SPV(&cs, 44u, 7u, 29u, 27u, 27u);
    RG_SPV(&cs, 59u, 11u, 20u, 0u); RG_SPV(&cs, 59u, 19u, 21u, 0u); RG_SPV(&cs, 59u, 17u, 22u, 12u);
    RG_SPV(&cs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs, 248u, 30u);
    RG_SPV(&cs, 65u, 12u, 31u, 20u, 23u);               /* &tex[0] */
    RG_SPV(&cs, 61u, 9u, 32u, 31u); RG_SPV(&cs, 61u, 13u, 33u, 21u);
    RG_SPV(&cs, 86u, 14u, 34u, 32u, 33u);
    RG_SPV(&cs, 88u, 8u, 35u, 34u, 29u, 2u, 28u);
    RG_SPV(&cs, 81u, 5u, 36u, 35u, 0u); RG_SPV(&cs, 81u, 5u, 37u, 35u, 1u);
    RG_SPV(&cs, 81u, 5u, 38u, 35u, 2u); RG_SPV(&cs, 81u, 5u, 39u, 35u, 3u);
    RG_SPV(&cs, 65u, 18u, 40u, 22u, 23u, 23u); RG_SPV(&cs, 62u, 40u, 36u);
    RG_SPV(&cs, 65u, 18u, 41u, 22u, 23u, 24u); RG_SPV(&cs, 62u, 41u, 37u);
    RG_SPV(&cs, 65u, 18u, 42u, 22u, 23u, 25u); RG_SPV(&cs, 62u, 42u, 38u);
    RG_SPV(&cs, 65u, 18u, 43u, 22u, 23u, 26u); RG_SPV(&cs, 62u, 43u, 39u);
    RG_SPV0(&cs, 253u); RG_SPV0(&cs, 56u);

    vk_test_upload_shader(&env, 1u, cs.w, cs.n);
    vk_test_create_compute_pso(&env, 1u, 1u, 1u);
    vk_test_flush_pipelines(&env);

    /* Clear tex 801 GREEN, tex 802 RED; write 801 into bindless DS 1[0], THEN write 802 into regular PARTIALLY_BOUND DS 2[0]! */
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    const float red[4]   = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_test_write_ds_img(&env, 1u, 0u, 0u, 2u, 801u, 0u);
    vk_test_write_ds_img(&env, 1u, 1u, 0u, 0u, 0u, 1u);
    vk_test_write_ds_img(&env, 2u, 0u, 0u, 2u, 802u, 0u); /* MUST NOT clobber bindless_map[0]! */
    vk_test_write_ds_buf(&env, 3u, 0u, 7u, 810u, 64u);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 801u, RG_VK_FMT_BGRA8, 8u, 8u, green); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 802u, RG_VK_FMT_BGRA8, 8u, 8u, red);   vk_cb_end_rp(&cb);
    const uint32_t imgs[2] = { 801u, 802u };
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x800ull, 0x100ull, 0x20ull, 0u, imgs, 2u);
    vk_cb_bind_pipe(&cb, 1u, 1u);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
    vk_cb_bind_ds(&cb, 1u, 3u, 1u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    const float *out = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 810u, NULL);
    float r = out ? out[0] : -1.0f, g = out ? out[1] : -1.0f, b = out ? out[2] : -1.0f;
    vk_test_env_destroy(&env);
    if (cb.overflow || r > 0.1f || g < 0.9f || b > 0.1f) {
        fprintf(stderr, "[FAIL] R8_PARTIALLY_BOUND_NO_BINDLESS_CLOBBER_GPU: got=(%.2f,%.2f,%.2f) exp=(0,1,0)\n", r, g, b);
        return 1;
    }
    printf("[PASS] R8_PARTIALLY_BOUND_NO_BINDLESS_CLOBBER_GPU: bindless[0] preserved GREEN=(%.2f,%.2f,%.2f)\n", r, g, b);
    return 0;
}

/* R9 (Enshrouded GI textures):
 * - R9a: VK_IMAGE_VIEW_TYPE_CUBE view of a CubeArray (12 layers, base_layer=6) samples cube 1 cleanly.
 * - R9b: E5B9G9R9_UFLOAT_PACK32 (MTLPixelFormatRGB9E5Float=93) supports ShaderWrite + ShaderRead.
 * - R9c: 3D texture creation clamps >2048 width/height cleanly instead of failing Metal validation. */
static int test_r9_cube_view_rgb9e5_write_and_3d_clamp_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    /* R9a: CubeArray parent (12 layers) -> layer 0..5 RED, layer 6..11 GREEN; CUBE view at base_layer=6 */
    vk_create_img_pkt_t ip;
    bs_mem_zero(env.mem, &ip, sizeof(ip));
    ip.slot = 820u; ip.gen = 1u; ip.width = 4u; ip.height = 4u;
    ip.pixel_format = 37u /* R8G8B8A8_UNORM */; ip.mip_levels = 1u;
    ip.array_layers = 12u; ip.image_type = 1u; ip.vk_flags = 0x10u /* CUBE_COMPATIBLE */;
    ip.reserved = 1u; ip.vk_usage = VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_SAMPLED;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(&env, 820u);

    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 821u; vp.gen = 1u; vp.src_slot = 820u; vp.src_gen = 1u;
    vp.pixel_format = 37u; vp.tex_type = 3u /* VK_IMAGE_VIEW_TYPE_CUBE */;
    vp.base_mip = 0u; vp.mip_count = 1u; vp.base_layer = 6u; vp.layer_count = 6u;
    vp.reserved = 1u /* COLOR */;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 821u);

    /* R9b: RGB9E5Float (VkFormat 123) Storage + Sampled */
    bs_mem_zero(env.mem, &ip, sizeof(ip));
    ip.slot = 823u; ip.gen = 1u; ip.width = 4u; ip.height = 4u;
    ip.pixel_format = 123u /* E5B9G9R9_UFLOAT_PACK32 */; ip.mip_levels = 1u;
    ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
    ip.vk_usage = VK_WIRE_IMG_USAGE_STORAGE | VK_WIRE_IMG_USAGE_SAMPLED;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(&env, 823u);

    /* R9c: Oversized 3D image (4096x4096x2) clamped to 2048x2048x2 */
    bs_mem_zero(env.mem, &ip, sizeof(ip));
    ip.slot = 825u; ip.gen = 1u; ip.width = 4096u; ip.height = 4096u;
    ip.pixel_format = 37u; ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 2u /* 3D */;
    ip.reserved = (2u << 8) | 1u; ip.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(&env, 825u);

    vk_test_create_sampler(&env, 1u);
    vk_test_create_buf(&env, 11u, 830u, 12u * 4u * 4u * 4u); /* cube upload buf */
    vk_test_create_buf(&env, 12u, 831u, 64u);                /* output SSBO */
    uint8_t *up = (uint8_t *)env.vk->map_buffer_uma(env.vk->ctx, 830u, NULL);
    if (up) {
        for (uint32_t lay = 0u; lay < 12u; lay++) {
            for (uint32_t p = 0u; p < 16u; p++) {
                uint8_t *dst = up + (lay * 16u + p) * 4u;
                dst[0] = (lay < 6u) ? 255u : 0u;
                dst[1] = (lay < 6u) ? 0u : 255u;
                dst[2] = 0u; dst[3] = 255u;
            }
        }
    }

    /* DSL 1: b0=SAMPLED_IMAGE (cube view 821), b1=SAMPLER, b2=STORAGE_IMAGE (RGB9E5 823), b3=SAMPLED_IMAGE (823), b4=SSBO (831) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[5]; } dsl;
    bs_mem_zero(env.mem, &dsl, sizeof(dsl));
    dsl.h.dsl_id = 1u; dsl.h.decl_count = 5u;
    dsl.d[0].binding = 0u; dsl.d[0].desc_type = 2u; dsl.d[0].count = 1u; dsl.d[0].stage_flags = 0x20u;
    dsl.d[1].binding = 1u; dsl.d[1].desc_type = 0u; dsl.d[1].count = 1u; dsl.d[1].stage_flags = 0x20u;
    dsl.d[2].binding = 2u; dsl.d[2].desc_type = 3u; dsl.d[2].count = 1u; dsl.d[2].stage_flags = 0x20u;
    dsl.d[3].binding = 3u; dsl.d[3].desc_type = 2u; dsl.d[3].count = 1u; dsl.d[3].stage_flags = 0x20u;
    dsl.d[4].binding = 4u; dsl.d[4].desc_type = 7u; dsl.d[4].count = 1u; dsl.d[4].stage_flags = 0x20u;
    uint32_t doff = vk_test_uma_stage(&env, &dsl, (uint32_t)sizeof(dsl));
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = doff; dc.data_ref.length = (uint32_t)sizeof(dsl);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    vk_wire_pl_t pl;
    bs_mem_zero(env.mem, &pl, sizeof(pl));
    pl.pl_id = 1u; pl.set_count = 1u; pl.dsl_ids[0] = 1u;
    uint32_t poff = vk_test_uma_stage(&env, &pl, (uint32_t)sizeof(pl));
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = poff; dc.data_ref.length = (uint32_t)sizeof(pl);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_test_alloc_ds(&env, 1u, 1u);
    vk_test_write_ds_img(&env, 1u, 0u, 0u, 2u, 821u, 0u);
    vk_test_write_ds_img(&env, 1u, 1u, 0u, 0u, 0u, 1u);
    vk_test_write_ds_img(&env, 1u, 2u, 0u, 3u, 823u, 0u);
    vk_test_write_ds_img(&env, 1u, 3u, 0u, 2u, 823u, 0u);
    vk_test_write_ds_buf(&env, 1u, 4u, 7u, 831u, 64u);

    /* CS 1: write (0.5, 1.0, 0.25, 1.0) to RGB9E5 storage image b2 */
    rg_spv_b_t cs_w;
    rg_spv_init(&cs_w, 40u);
    RG_SPV(&cs_w, 17u, 1u); RG_SPV(&cs_w, 14u, 0u, 1u);
    RG_SPV(&cs_w, 15u, 5u, 4u, 0x6E69616Du, 0u); RG_SPV(&cs_w, 16u, 4u, 17u, 1u, 1u, 1u);
    RG_SPV(&cs_w, 71u, 20u, 34u, 0u); RG_SPV(&cs_w, 71u, 20u, 33u, 2u);
    RG_SPV(&cs_w, 19u, 2u); RG_SPV(&cs_w, 33u, 3u, 2u);
    RG_SPV(&cs_w, 22u, 5u, 32u); RG_SPV(&cs_w, 21u, 6u, 32u, 1u);
    RG_SPV(&cs_w, 23u, 7u, 6u, 2u); RG_SPV(&cs_w, 23u, 8u, 5u, 4u);
    RG_SPV(&cs_w, 25u, 9u, 5u, 1u, 0u, 0u, 0u, 2u, 1u);
    RG_SPV(&cs_w, 32u, 10u, 0u, 9u);
    RG_SPV(&cs_w, 43u, 6u, 11u, 0u); RG_SPV(&cs_w, 44u, 7u, 12u, 11u, 11u);
    RG_SPV(&cs_w, 43u, 5u, 13u, 0x3F000000u); RG_SPV(&cs_w, 43u, 5u, 14u, 0x3F800000u);
    RG_SPV(&cs_w, 43u, 5u, 15u, 0x3E800000u);
    RG_SPV(&cs_w, 44u, 8u, 16u, 13u, 14u, 15u, 14u);
    RG_SPV(&cs_w, 59u, 10u, 20u, 0u);
    RG_SPV(&cs_w, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs_w, 248u, 21u);
    RG_SPV(&cs_w, 61u, 9u, 22u, 20u); RG_SPV(&cs_w, 99u, 22u, 12u, 16u);
    RG_SPV0(&cs_w, 253u); RG_SPV0(&cs_w, 56u);

    /* CS 2: sample cube b0 into ssbo[0..3] and sample RGB9E5 b3 into ssbo[4..7] */
    rg_spv_b_t cs_r;
    rg_spv_init(&cs_r, 64u);
    RG_SPV(&cs_r, 17u, 1u); RG_SPV(&cs_r, 14u, 0u, 1u);
    RG_SPV(&cs_r, 15u, 5u, 4u, 0x6E69616Du, 0u); RG_SPV(&cs_r, 16u, 4u, 17u, 1u, 1u, 1u);
    RG_SPV(&cs_r, 71u, 15u, 6u, 4u); RG_SPV(&cs_r, 71u, 16u, 2u); RG_SPV(&cs_r, 72u, 16u, 0u, 35u, 0u);
    RG_SPV(&cs_r, 71u, 20u, 34u, 0u); RG_SPV(&cs_r, 71u, 20u, 33u, 0u);
    RG_SPV(&cs_r, 71u, 21u, 34u, 0u); RG_SPV(&cs_r, 71u, 21u, 33u, 1u);
    RG_SPV(&cs_r, 71u, 22u, 34u, 0u); RG_SPV(&cs_r, 71u, 22u, 33u, 3u);
    RG_SPV(&cs_r, 71u, 23u, 34u, 0u); RG_SPV(&cs_r, 71u, 23u, 33u, 4u);
    RG_SPV(&cs_r, 19u, 2u); RG_SPV(&cs_r, 33u, 3u, 2u);
    RG_SPV(&cs_r, 22u, 5u, 32u); RG_SPV(&cs_r, 21u, 6u, 32u, 0u);
    RG_SPV(&cs_r, 23u, 7u, 5u, 2u); RG_SPV(&cs_r, 23u, 8u, 5u, 3u); RG_SPV(&cs_r, 23u, 9u, 5u, 4u);
    RG_SPV(&cs_r, 25u, 10u, 5u, 3u, 0u, 0u, 0u, 1u, 0u); /* Image Cube */
    RG_SPV(&cs_r, 25u, 11u, 5u, 1u, 0u, 0u, 0u, 1u, 0u); /* Image 2D */
    RG_SPV(&cs_r, 26u, 12u);
    RG_SPV(&cs_r, 27u, 13u, 10u); RG_SPV(&cs_r, 27u, 14u, 11u);
    RG_SPV(&cs_r, 32u, 24u, 0u, 10u); RG_SPV(&cs_r, 32u, 25u, 0u, 12u); RG_SPV(&cs_r, 32u, 26u, 0u, 11u);
    RG_SPV(&cs_r, 29u, 15u, 5u); RG_SPV(&cs_r, 30u, 16u, 15u);
    RG_SPV(&cs_r, 32u, 17u, 12u, 16u); RG_SPV(&cs_r, 32u, 18u, 12u, 5u);
    RG_SPV(&cs_r, 43u, 6u, 27u, 0u); RG_SPV(&cs_r, 43u, 6u, 28u, 1u);
    RG_SPV(&cs_r, 43u, 6u, 29u, 2u); RG_SPV(&cs_r, 43u, 6u, 30u, 4u);
    RG_SPV(&cs_r, 43u, 6u, 31u, 5u); RG_SPV(&cs_r, 43u, 6u, 32u, 6u);
    RG_SPV(&cs_r, 43u, 5u, 33u, 0u); RG_SPV(&cs_r, 43u, 5u, 34u, 0x3F800000u);
    RG_SPV(&cs_r, 43u, 5u, 35u, 0x3E000000u); /* 0.125 */
    RG_SPV(&cs_r, 44u, 8u, 36u, 34u, 33u, 33u); /* vec3(1,0,0) */
    RG_SPV(&cs_r, 44u, 7u, 37u, 35u, 35u);      /* vec2(0.125,0.125) */
    RG_SPV(&cs_r, 59u, 24u, 20u, 0u); RG_SPV(&cs_r, 59u, 25u, 21u, 0u);
    RG_SPV(&cs_r, 59u, 26u, 22u, 0u); RG_SPV(&cs_r, 59u, 17u, 23u, 12u);
    RG_SPV(&cs_r, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs_r, 248u, 40u);
    RG_SPV(&cs_r, 61u, 10u, 41u, 20u); RG_SPV(&cs_r, 61u, 12u, 42u, 21u);
    RG_SPV(&cs_r, 86u, 13u, 43u, 41u, 42u); RG_SPV(&cs_r, 88u, 9u, 44u, 43u, 36u, 2u, 33u);
    RG_SPV(&cs_r, 61u, 11u, 45u, 22u);
    RG_SPV(&cs_r, 86u, 14u, 46u, 45u, 42u); RG_SPV(&cs_r, 88u, 9u, 47u, 46u, 37u, 2u, 33u);
    RG_SPV(&cs_r, 81u, 5u, 48u, 44u, 0u); RG_SPV(&cs_r, 81u, 5u, 49u, 44u, 1u); RG_SPV(&cs_r, 81u, 5u, 50u, 44u, 2u);
    RG_SPV(&cs_r, 81u, 5u, 51u, 47u, 0u); RG_SPV(&cs_r, 81u, 5u, 52u, 47u, 1u); RG_SPV(&cs_r, 81u, 5u, 53u, 47u, 2u);
    RG_SPV(&cs_r, 65u, 18u, 54u, 23u, 27u, 27u); RG_SPV(&cs_r, 62u, 54u, 48u);
    RG_SPV(&cs_r, 65u, 18u, 55u, 23u, 27u, 28u); RG_SPV(&cs_r, 62u, 55u, 49u);
    RG_SPV(&cs_r, 65u, 18u, 56u, 23u, 27u, 29u); RG_SPV(&cs_r, 62u, 56u, 50u);
    RG_SPV(&cs_r, 65u, 18u, 57u, 23u, 27u, 30u); RG_SPV(&cs_r, 62u, 57u, 51u);
    RG_SPV(&cs_r, 65u, 18u, 58u, 23u, 27u, 31u); RG_SPV(&cs_r, 62u, 58u, 52u);
    RG_SPV(&cs_r, 65u, 18u, 59u, 23u, 27u, 32u); RG_SPV(&cs_r, 62u, 59u, 53u);
    RG_SPV0(&cs_r, 253u); RG_SPV0(&cs_r, 56u);

    vk_test_upload_shader(&env, 1u, cs_w.w, cs_w.n);
    vk_test_upload_shader(&env, 2u, cs_r.w, cs_r.n);
    vk_test_create_compute_pso(&env, 1u, 1u, 1u);
    vk_test_create_compute_pso(&env, 2u, 1u, 2u);
    vk_test_flush_pipelines(&env);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cmd_copy_buf_to_img_t cbi;
    bs_mem_zero(env.mem, &cbi, sizeof(cbi));
    cbi.h.op = VK_CMD_COPY_BUF_TO_IMG; cbi.h.size = (uint16_t)sizeof(cbi);
    cbi.src_slot = 830u; cbi.src_gen = 1u; cbi.dst_slot = 820u; cbi.dst_gen = 1u;
    cbi.aspect_mask = 1u; cbi.base_layer = 0u; cbi.layer_count = 12u;
    cbi.ext_w = 4u; cbi.ext_h = 4u; cbi.ext_d = 1u;
    vk_cb_emit(&cb, &cbi, (uint32_t)sizeof(cbi));
    vk_cb_bind_pipe(&cb, 1u, 1u);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    const uint32_t bar_imgs[2] = { 820u, 823u };
    vk_cb_barrier(&cb, 0u, 0x1800ull, 0x800ull, 0x1040ull, 0x20ull, 0u, bar_imgs, 2u);
    vk_cb_bind_pipe(&cb, 2u, 1u);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint32_t tex3d_phys = vk_test_resolved_slot(&env, 825u);
    const float *out = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 831u, NULL);
    float cr = out ? out[0] : -1.0f, cg = out ? out[1] : -1.0f, cb_v = out ? out[2] : -1.0f;
    float er = out ? out[4] : -1.0f, eg = out ? out[5] : -1.0f, eb = out ? out[6] : -1.0f;
    vk_test_env_destroy(&env);

    int cube_ok = (cr < 0.1f && cg > 0.9f && cb_v < 0.1f);
    int e5_ok   = (er > 0.45f && er < 0.55f && eg > 0.95f && eg < 1.05f && eb > 0.20f && eb < 0.30f);
    int t3d_ok  = (tex3d_phys != 0u);
    if (cb.overflow || !cube_ok || !e5_ok || !t3d_ok) {
        fprintf(stderr, "[FAIL] R9_CUBE_VIEW_RGB9E5_3D_CLAMP_GPU: cube=(%.2f,%.2f,%.2f) rgb9e5=(%.2f,%.2f,%.2f) 3d_phys=%u\n",
                cr, cg, cb_v, er, eg, eb, tex3d_phys);
        return 1;
    }
    printf("[PASS] R9_CUBE_VIEW_RGB9E5_3D_CLAMP_GPU: cube1=(%.2f,%.2f,%.2f) rgb9e5=(%.2f,%.2f,%.2f) 3d_phys=%u\n",
           cr, cg, cb_v, er, eg, eb, tex3d_phys);
    return 0;
}

/* R10 (Enshrouded 111,882 DrawID ICB misses + unclamped indirect count):
 * DirectAIR ArgBuf PSO reading BuiltIn DrawIndex with zero discrete textures/samplers MUST execute
 * DRAW_INDEXED_INDIRECT_COUNT (bytes > 256KiB) via GPU ICB (did_miss_ts == 0) and clamp to cnt_buf == 1. */
static int test_r10_directair_draw_id_icb_no_disc_ts_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    vk_test_create_dsl_pl_1b(&env, 1u, 6u /* UBO */, 1u, 0x11u);
    vk_test_alloc_ds(&env, 1u, 1u);
    vk_test_create_buf(&env, 20u, 850u, 64u);     /* dummy UBO */
    vk_test_create_buf(&env, 21u, 851u, 64u);     /* index buffer */
    vk_test_create_buf(&env, 22u, 852u, 400000u); /* indirect buffer (>256KiB -> can_direct_icb) */
    vk_test_create_buf(&env, 23u, 853u, 64u);     /* count buffer (=1) */
    vk_test_create_img(&env, 855u, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    vk_test_write_ds_buf(&env, 1u, 0u, 6u, 850u, 64u);

    uint32_t *ib = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 851u, NULL);
    if (ib) { ib[0] = 0u; ib[1] = 1u; ib[2] = 2u; }
    uint32_t *ind = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 852u, NULL);
    if (ind) {
        bs_mem_zero(env.mem, ind, 400000u);
        /* Draw 0 (valid, <= cnt_buf): GREEN; Draw 1 (past cnt_buf=1!): RED if unclamped! */
        ind[0] = 3u; ind[1] = 1u; ind[2] = 0u; ind[3] = 0u; ind[4] = 0u;
        ind[5] = 3u; ind[6] = 1u; ind[7] = 0u; ind[8] = 0u; ind[9] = 0u;
    }
    uint32_t *cnt = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 853u, NULL);
    if (cnt) cnt[0] = 1u;

    /* VS: fullscreen tri using VertexIndex + outputs flat color GREEN if DrawIndex==0 else RED */
    rg_spv_b_t vs;
    rg_spv_init(&vs, 64u);
    RG_SPV(&vs, 17u, 1u); RG_SPV(&vs, 17u, 4427u /* DrawParameters */);
    RG_SPV(&vs, 14u, 0u, 1u);
    RG_SPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u);
    RG_SPV(&vs, 71u, 10u, 11u, 42u);    /* VertexIndex */
    RG_SPV(&vs, 71u, 11u, 11u, 4426u);  /* DrawIndex */
    RG_SPV(&vs, 71u, 12u, 11u, 0u);     /* Position */
    RG_SPV(&vs, 71u, 13u, 30u, 0u); RG_SPV(&vs, 71u, 13u, 14u); /* Loc 0 Flat */
    RG_SPV(&vs, 19u, 2u); RG_SPV(&vs, 33u, 3u, 2u);
    RG_SPV(&vs, 20u, 5u); RG_SPV(&vs, 21u, 6u, 32u, 1u); RG_SPV(&vs, 22u, 7u, 32u);
    RG_SPV(&vs, 23u, 8u, 7u, 4u);
    RG_SPV(&vs, 32u, 14u, 1u, 6u); RG_SPV(&vs, 32u, 15u, 3u, 8u);
    RG_SPV(&vs, 43u, 6u, 20u, 0u); RG_SPV(&vs, 43u, 6u, 21u, 1u); RG_SPV(&vs, 43u, 6u, 22u, 2u);
    RG_SPV(&vs, 43u, 7u, 23u, 0xBF800000u); /* -1.0 */
    RG_SPV(&vs, 43u, 7u, 24u, 0x40400000u); /*  3.0 */
    RG_SPV(&vs, 43u, 7u, 25u, 0x00000000u); /*  0.0 */
    RG_SPV(&vs, 43u, 7u, 26u, 0x3F800000u); /*  1.0 */
    RG_SPV(&vs, 44u, 8u, 27u, 25u, 26u, 25u, 26u); /* GREEN */
    RG_SPV(&vs, 44u, 8u, 28u, 26u, 25u, 25u, 26u); /* RED */
    RG_SPV(&vs, 59u, 14u, 10u, 1u); RG_SPV(&vs, 59u, 14u, 11u, 1u);
    RG_SPV(&vs, 59u, 15u, 12u, 3u); RG_SPV(&vs, 59u, 15u, 13u, 3u);
    RG_SPV(&vs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&vs, 248u, 30u);
    RG_SPV(&vs, 61u, 6u, 31u, 10u); /* vid */
    RG_SPV(&vs, 170u, 5u, 32u, 31u, 21u); RG_SPV(&vs, 169u, 7u, 33u, 32u, 24u, 23u); /* x = (vid==1)?3:-1 */
    RG_SPV(&vs, 170u, 5u, 34u, 31u, 22u); RG_SPV(&vs, 169u, 7u, 35u, 34u, 24u, 23u); /* y = (vid==2)?3:-1 */
    RG_SPV(&vs, 80u, 8u, 36u, 33u, 35u, 25u, 26u);
    RG_SPV(&vs, 62u, 12u, 36u);
    RG_SPV(&vs, 61u, 6u, 37u, 11u); /* did */
    RG_SPV(&vs, 170u, 5u, 38u, 37u, 20u); /* did == 0 */
    RG_SPV(&vs, 169u, 8u, 39u, 38u, 27u, 28u); /* GREEN if 0 else RED */
    RG_SPV(&vs, 62u, 13u, 39u);
    RG_SPV0(&vs, 253u); RG_SPV0(&vs, 56u);

    /* FS: pass flat loc 0 -> color 0 */
    rg_spv_b_t fs;
    rg_spv_init(&fs, 24u);
    RG_SPV(&fs, 17u, 1u); RG_SPV(&fs, 14u, 0u, 1u);
    RG_SPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u);
    RG_SPV(&fs, 16u, 4u, 7u);
    RG_SPV(&fs, 71u, 10u, 30u, 0u); RG_SPV(&fs, 71u, 10u, 14u);
    RG_SPV(&fs, 71u, 11u, 30u, 0u);
    RG_SPV(&fs, 19u, 2u); RG_SPV(&fs, 33u, 3u, 2u);
    RG_SPV(&fs, 22u, 7u, 32u); RG_SPV(&fs, 23u, 8u, 7u, 4u);
    RG_SPV(&fs, 32u, 14u, 1u, 8u); RG_SPV(&fs, 32u, 15u, 3u, 8u);
    RG_SPV(&fs, 59u, 14u, 10u, 1u); RG_SPV(&fs, 59u, 15u, 11u, 3u);
    RG_SPV(&fs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&fs, 248u, 16u);
    RG_SPV(&fs, 61u, 8u, 17u, 10u); RG_SPV(&fs, 62u, 11u, 17u);
    RG_SPV0(&fs, 253u); RG_SPV0(&fs, 56u);

    vk_test_upload_shader(&env, 1u, vs.w, vs.n);
    vk_test_upload_shader(&env, 2u, fs.w, fs.n);
    vk_test_create_gfx_pso(&env, 1u, 1u, 1u, 2u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM);
    vk_test_flush_pipelines(&env);

    const float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 855u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, black);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, RG_RT_DIM, RG_RT_DIM);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 0u);
    vk_cmd_bind_ib_t bib;
    bs_mem_zero(env.mem, &bib, sizeof(bib));
    bib.h.op = VK_CMD_BIND_IB; bib.h.size = (uint16_t)sizeof(bib);
    bib.slot = 851u; bib.gen = 1u; bib.index_type = 1u /* UINT32 */;
    vk_cb_emit(&cb, &bib, (uint32_t)sizeof(bib));
    vk_cmd_draw_indirect_count_t ic;
    bs_mem_zero(env.mem, &ic, sizeof(ic));
    ic.h.op = VK_CMD_DRAW_INDEXED_INDIRECT_COUNT; ic.h.size = (uint16_t)sizeof(ic);
    ic.buf_slot = 852u; ic.buf_gen = 1u;
    ic.cnt_slot = 853u; ic.cnt_gen = 1u;
    ic.max_draw_count = 20000u; ic.stride = 20u;
    vk_cb_emit(&cb, &ic, (uint32_t)sizeof(ic));
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t px1[4] = { 0 }, px2[4] = { 0 };
    int ok1 = vk_test_read_pixel(&env, 855u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px1) &&
              px1[0] == 0u && px1[1] == 255u && px1[2] == 0u; /* cnt=1 -> GREEN (Draw 1 clamped by GPU did_icb) */

    /* Second pass with cnt_buf=2 -> Draw 1 executes with DrawIndex==1 (RED), proving did_icb DrawID propagation */
    if (cnt) cnt[0] = 2u;
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    int ok2 = vk_test_read_pixel(&env, 855u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px2) &&
              px2[0] == 0u && px2[1] == 0u && px2[2] == 255u; /* cnt=2 -> RED (DrawIndex==1) */

    vk_test_env_destroy(&env);
    if (cb.overflow || !ok1 || !ok2) {
        fprintf(stderr, "[FAIL] R10_DIRECTAIR_DRAW_ID_ICB_NO_DISC_TS_GPU: cnt1=(B=%u,G=%u,R=%u) cnt2=(B=%u,G=%u,R=%u)\n",
                px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
        return 1;
    }
    printf("[PASS] R10_DIRECTAIR_DRAW_ID_ICB_NO_DISC_TS_GPU: cnt1=GREEN(%u,%u,%u) cnt2=RED(%u,%u,%u) GPU did_icb exact\n",
           px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
    return 0;
}

static int rg_file_read_str(const char *path, char *buf, size_t cap) {
    bs_mem_zero(NULL, buf, cap);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    size_t n = fread(buf, 1u, cap - 1u, fp);
    fclose(fp);
    return (n > 0u) ? 1 : 0;
}

/* R11 (Structural RCA observability): single-frame GPU inspector (MTLF_VK_INSPECT_FRAME=1)
 * + unified Blacksmith Capture passing .dairreq bundle emitted into shaders_1/ and replayed at O0 and O2. */
static int test_r11_diag_frame_inspect_and_spv_dump_gpu(void) {
    const char *cap_dir = "/tmp/bs_test_r11_diag";
    char sdir[128];
    snprintf(sdir, sizeof(sdir), "%s/shaders_1", cap_dir);
    (void)unlink("/tmp/bs_test_r11_diag/inspect_1.txt");
    (void)unlink("/tmp/bs_test_r11_diag/frame_1.txt");
    (void)unlink("/tmp/bs_test_r11_diag/frame_1.png");
    (void)unlink("/tmp/bs_test_r11_diag/textures_1.txt");
    (void)unlink("/tmp/bs_test_r11_diag/vk_obs_stats.txt");
    (void)unlink("/tmp/bs_test_r11_diag/air_rejects.txt");
    (void)unlink("/tmp/bs_test_r11_diag/pipelines.txt");
    (void)unlink("/tmp/bs_test_r11_diag/dsl_bindless.txt");
    (void)unlink("/tmp/bs_test_r11_diag/mem_binds.txt");
    (void)unlink("/tmp/bs_test_r11_diag/shaders_1/manifest.txt");
    (void)unlink("/tmp/bs_test_r11_diag/shaders_1/mod_1_cs.spv");

    setenv("MTLF_VK_CAPTURE_DIR",   cap_dir, 1);
    setenv("MTLF_VK_INSPECT_FRAME", "1",     1);
    setenv("MTLF_VK_NO_IR_CACHE",   "1",     1);

    vk_test_env_t env;
    int booted = vk_test_env_boot(&env, RG_UMA_POOL_BYTES);
    unsetenv("MTLF_VK_CAPTURE_DIR");
    unsetenv("MTLF_VK_INSPECT_FRAME");
    unsetenv("MTLF_VK_NO_IR_CACHE");
    if (!booted) { vk_test_env_destroy(&env); return 1; }

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(env.mem, &sc, sizeof(sc));
    sc.width = 64u; sc.height = 64u; sc.vk_format = RG_VK_FMT_BGRA8; sc.windowed = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    /* Create 2D RGBA16F storage image (870), 3D RGBA16F image (871), live RT (872),
     * AND 260 static BC1 cubemaps (slots 100..359) to verify BC cubemaps never starve RT/STORAGE. */
    vk_test_create_img(&env, 870u, 4u, 4u, 97u /* R16G16B16A16_SFLOAT */,
                       VK_WIRE_IMG_USAGE_STORAGE | VK_WIRE_IMG_USAGE_SAMPLED);
    vk_test_create_img(&env, 872u, 8u, 8u, 37u /* R8G8B8A8_UNORM */,
                       VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED);
    for (uint32_t ci = 0u; ci < 260u; ci++) {
        vk_create_img_pkt_t bc;
        bs_mem_zero(env.mem, &bc, sizeof(bc));
        bc.slot = 100u + ci; bc.gen = 1u; bc.width = 4u; bc.height = 4u;
        bc.pixel_format = 131u /* BC1_RGB_UNORM */; bc.mip_levels = 1u;
        bc.array_layers = 6u; bc.image_type = 1u; bc.vk_flags = 0x10u /* CUBE_COMPATIBLE */;
        bc.reserved = 1u; bc.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST;
        env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &bc, (uint32_t)sizeof(bc), NULL, 0u, NULL);
        vk_test_track_img(&env, 100u + ci);
        uint32_t ps = 0u, pg = 0u;
        env.vk->resolve_tex_slot(env.vk->ctx, 100u + ci, &ps, &pg);
    }
    vk_create_img_pkt_t i3d;
    bs_mem_zero(env.mem, &i3d, sizeof(i3d));
    i3d.slot = 871u; i3d.gen = 1u; i3d.width = 4u; i3d.height = 4u;
    i3d.pixel_format = 97u; i3d.mip_levels = 1u; i3d.array_layers = 1u;
    i3d.image_type = 2u; /* 3D */ i3d.reserved = (4u << 8) | 1u;
    i3d.vk_usage = VK_WIRE_IMG_USAGE_STORAGE | VK_WIRE_IMG_USAGE_SAMPLED;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &i3d, (uint32_t)sizeof(i3d), NULL, 0u, NULL);
    vk_test_track_img(&env, 871u);

    /* DSL 1: b0 = STORAGE_IMAGE (870) */
    vk_test_create_dsl_pl_1b(&env, 1u, 3u /* STORAGE_IMAGE */, 1u, 0x20u);
    vk_test_alloc_ds(&env, 1u, 1u);
    vk_test_write_ds_img(&env, 1u, 0u, 0u, 3u, 870u, 0u);

    /* CS writing (2.0, 1.0, 0.5, 1.0) to all 4x4 texels of 2D RGBA16F storage image b0 */
    rg_spv_b_t cs;
    rg_spv_init(&cs, 48u);
    RG_SPV(&cs, 17u, 1u); RG_SPV(&cs, 14u, 0u, 1u);
    RG_SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 20u);
    RG_SPV(&cs, 16u, 4u, 17u, 4u, 4u, 1u);
    RG_SPV(&cs, 71u, 20u, 11u, 28u); /* BuiltIn GlobalInvocationId */
    RG_SPV(&cs, 71u, 21u, 34u, 0u); RG_SPV(&cs, 71u, 21u, 33u, 0u);
    RG_SPV(&cs, 19u, 2u); RG_SPV(&cs, 33u, 3u, 2u);
    RG_SPV(&cs, 22u, 5u, 32u); RG_SPV(&cs, 21u, 6u, 32u, 0u);
    RG_SPV(&cs, 23u, 7u, 6u, 2u); RG_SPV(&cs, 23u, 8u, 6u, 3u); RG_SPV(&cs, 23u, 9u, 5u, 4u);
    RG_SPV(&cs, 25u, 10u, 5u, 1u, 0u, 0u, 0u, 2u, 2u); /* Image 2D Rgba16f storage */
    RG_SPV(&cs, 32u, 11u, 1u, 8u); RG_SPV(&cs, 32u, 12u, 0u, 10u);
    RG_SPV(&cs, 43u, 5u, 13u, 0x40000000u); /* 2.0 */
    RG_SPV(&cs, 43u, 5u, 14u, 0x3F800000u); /* 1.0 */
    RG_SPV(&cs, 43u, 5u, 15u, 0x3F000000u); /* 0.5 */
    RG_SPV(&cs, 44u, 9u, 16u, 13u, 14u, 15u, 14u);
    RG_SPV(&cs, 59u, 11u, 20u, 1u); RG_SPV(&cs, 59u, 12u, 21u, 0u);
    RG_SPV(&cs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs, 248u, 22u);
    RG_SPV(&cs, 61u, 8u, 23u, 20u); RG_SPV(&cs, 79u, 7u, 24u, 23u, 23u, 0u, 1u);
    RG_SPV(&cs, 61u, 10u, 25u, 21u); RG_SPV(&cs, 99u, 25u, 24u, 16u);
    RG_SPV0(&cs, 253u); RG_SPV0(&cs, 56u);

    vk_test_upload_shader(&env, 1u, cs.w, cs.n);
    vk_test_create_compute_pso(&env, 1u, 1u, 1u);
    vk_test_flush_pipelines(&env);

    uint8_t cbuf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    const float rt_clr[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 872u, 37u, 8u, 8u, rt_clr);
    vk_cb_end_rp(&cb);
    vk_cb_bind_pipe(&cb, 1u, 1u);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_present_pkt_t pr;
    bs_mem_zero(env.mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++env.frame_n);
    pr.flags   = 0u; /* Real swapchain present (flip_seq -> 1) */
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(env.core, 10000u);
    vk_test_env_destroy(&env);

    /* 1. Verify inspect_1.txt contains PRESENT, 3D (871), STORAGE (870) with exact (2,1,0.5,1), and summary */
    char ibuf[8192];
    bs_mem_zero(NULL, ibuf, sizeof(ibuf));
    FILE *fi = fopen("/tmp/bs_test_r11_diag/inspect_1.txt", "r");
    size_t in = fi ? fread(ibuf, 1u, sizeof(ibuf) - 1u, fi) : 0u;
    if (fi) fclose(fi);
    int has_pres = (in > 0u && strstr(ibuf, "kind=PRESENT") != NULL);
    int has_3d   = (in > 0u && strstr(ibuf, "kind=3D vtex=871") != NULL);
    int has_st   = (in > 0u && strstr(ibuf, "kind=STORAGE vtex=870") != NULL &&
                    strstr(ibuf, "zero=0.0% nan=0 inf=0 neg=0") != NULL &&
                    strstr(ibuf, "mean=(2,1,0.5,1)") != NULL);
    int has_rt   = (in > 0u && strstr(ibuf, "kind=RT vtex=872") != NULL &&
                    strstr(ibuf, "zero=0.0%") != NULL);
    int no_undec = (in > 0u && strstr(ibuf, "status=UNDECODED") == NULL);
    int has_sum  = (in > 0u && strstr(ibuf, "INSPECT_SUMMARY") != NULL);

    /* 2. Verify shaders_1/manifest.txt lists our passing .dairreq AND mod_1_cs.spv, and O0 + O2 replay succeeds */
    char mline[512], bname[128];
    bs_mem_zero(NULL, mline, sizeof(mline));
    bs_mem_zero(NULL, bname, sizeof(bname));
    int has_manifest = 0, has_spv_entry = 0;
    FILE *fm = fopen("/tmp/bs_test_r11_diag/shaders_1/manifest.txt", "r");
    if (fm) {
        while (fgets(mline, (int)sizeof(mline), fm) != NULL) {
            if (!has_manifest && strstr(mline, ".dairreq") != NULL && sscanf(mline, "%127s", bname) == 1) {
                has_manifest = 1;
            }
            if (strstr(mline, "mod_1_cs.spv") != NULL) has_spv_entry = 1;
        }
        fclose(fm);
    }
    int replay_o0_ok = 0, replay_o2_ok = 0;
    if (has_manifest) {
        char bpath[320];
        snprintf(bpath, sizeof(bpath), "%s/%s", sdir, bname);
        FILE *fb = fopen(bpath, "rb");
        if (fb) {
            fseek(fb, 0, SEEK_END);
            long blen = ftell(fb);
            fseek(fb, 0, SEEK_SET);
            if (blen > 0 && blen < 1024 * 1024) {
                bs_mem_t *hm = NULL;
                uint8_t *bbuf = (uint8_t *)bs_mem_host_alloc(hm, (uint64_t)blen, 16u);
                uint8_t *o0   = (uint8_t *)bs_mem_host_alloc(hm, 262144u, 16u);
                uint8_t *o2   = (uint8_t *)bs_mem_host_alloc(hm, 262144u, 16u);
                if (bbuf && o0 && o2 && fread(bbuf, 1u, (size_t)blen, fb) == (size_t)blen) {
                    bs_smelter_deps_t dp0, dp2;
                    bs_mem_zero(hm, &dp0, sizeof(dp0)); bs_mem_zero(hm, &dp2, sizeof(dp2));
                    dp0.mem = hm; dp0.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; dp0.opt_level = 0u;
                    dp2.mem = hm; dp2.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; dp2.opt_level = 2u;
                    bs_forge_shader_contract_v1_t svt;
                    int svt_ok = (bs_forge_shader_resolve_v1(&svt) == BS_FORGE_OK);
                    bs_smelter_ctx_t *sm0 = svt_ok ? bs_smelter_ctx_create(&dp0) : NULL;
                    bs_smelter_ctx_t *sm2 = svt_ok ? bs_smelter_ctx_create(&dp2) : NULL;
                    p_vk_kit_spirv_deps_t kd0 = { hm, sm0, &svt, dp0.target_air_ver, dp0.opt_level, 0u };
                    p_vk_kit_spirv_deps_t kd2 = { hm, sm2, &svt, dp2.target_air_ver, dp2.opt_level, 0u };
                    p_vk_kit_spirv_ctx_t *d0 = sm0 ? p_vk_kit_spirv_ctx_create(&kd0) : NULL;
                    p_vk_kit_spirv_ctx_t *d2 = sm2 ? p_vk_kit_spirv_ctx_create(&kd2) : NULL;
                    p_vk_kit_spirv_bundle_replay_res_t ro0, ro2;
                    bs_mem_zero(hm, &ro0, sizeof(ro0)); bs_mem_zero(hm, &ro2, sizeof(ro2));
                    replay_o0_ok = (d0 && p_vk_kit_spirv_bundle_replay(d0, bbuf, (uint32_t)blen,
                                                                   o0, 262144u, NULL, 0u, &ro0) == BS_SMELTER_OK &&
                                    ro0.compile_rc == BS_SMELTER_OK && ro0.air0_len > 0u);
                    replay_o2_ok = (d2 && p_vk_kit_spirv_bundle_replay(d2, bbuf, (uint32_t)blen,
                                                                   o2, 262144u, NULL, 0u, &ro2) == BS_SMELTER_OK &&
                                    ro2.compile_rc == BS_SMELTER_OK && ro2.air0_len > 0u);
                    p_vk_kit_spirv_ctx_destroy(d0);
                    p_vk_kit_spirv_ctx_destroy(d2);
                    bs_smelter_ctx_destroy(sm0);
                    bs_smelter_ctx_destroy(sm2);
                }
                bs_mem_host_free(hm, bbuf); bs_mem_host_free(hm, o0); bs_mem_host_free(hm, o2);
            }
            fclose(fb);
        }
        (void)unlink(bpath);
    }
    char obuf[1024], rbuf[1024];
    int has_obs = rg_file_read_str("/tmp/bs_test_r11_diag/vk_obs_stats.txt", obuf, sizeof(obuf)) &&
                  strstr(obuf, "subsys_vk_obs[shutdown") != NULL;
    int has_rej = rg_file_read_str("/tmp/bs_test_r11_diag/air_rejects.txt", rbuf, sizeof(rbuf)) &&
                  strstr(rbuf, "metal4_backend:") != NULL;
    int no_legacy_spv = (access("/tmp/bs_test_r11_diag/spv_dump", F_OK) != 0);
    (void)bs_os_remove_tree(cap_dir);

    if (!has_pres || !has_3d || !has_st || !has_rt || !no_undec || !has_sum ||
        !has_manifest || !has_spv_entry || !replay_o0_ok || !replay_o2_ok ||
        !has_obs || !has_rej || !no_legacy_spv) {
        fprintf(stderr, "[FAIL] R11_DIAG_FRAME_INSPECT_AND_SPV_DUMP_GPU: pres=%d 3d=%d st=%d rt=%d no_undec=%d sum=%d man=%d spv=%d o0=%d o2=%d obs=%d rej=%d noleg=%d\n",
                has_pres, has_3d, has_st, has_rt, no_undec, has_sum,
                has_manifest, has_spv_entry, replay_o0_ok, replay_o2_ok,
                has_obs, has_rej, no_legacy_spv);
        return 1;
    }
    printf("[PASS] R11_DIAG_FRAME_INSPECT_AND_SPV_DUMP_GPU: inspect_1.txt (PRESENT+3D+STORAGE+RT exact, 260 BC cubes skipped) + unified shaders_1/ .dairreq O0/O2 + obs/rejects OK\n");
    return 0;
}

/* R12 (RCA F1/F2/F4):
 * - R12a: Invalid SPIR-V trips p_vk_shader_stats_t (rejected>=1, noop_fallbacks>=1, reason non-empty).
 * - R12b: BG3 XeSS VK_DESCRIPTOR_TYPE_MUTABLE_EXT (1000351000u) compiles with 0 rejects & writes SSBO on GPU.
 * - R12c: BG3 DSL 104 (cnt=40 inline ArgBuf) does NOT clobber DSL 43 (cnt=4096 bindless slice 0). */
static int test_r12_shader_reject_mutable_ext_and_bindless_clobber_gpu(void) {
    int fails = 0;

    /* R12a: Negative shader-reject proof (strict test mode = ZERO NOOP AIR; opt-in game crash-guard = NOOP + error log) */
    {
        vk_test_env_t env;
        setenv("BS_CORE_STRICT", "1", 1);
        setenv("BLACKSMITH_VK_STRICT", "1", 1);
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        env.allow_shader_rejects = 1;
        uint32_t bad_spv[6] = { 0x07230203u, 0x00010000u, 0u, 1u, 0u, 0x0001FFFFu };
        vk_test_create_dsl_pl_1b(&env, 1u, 7u, 1u, 0x20u);
        vk_test_upload_shader(&env, 1u, bad_spv, 6u);
        vk_test_create_compute_pso(&env, 1u, 1u, 1u);
        p_vk_shader_stats_t st;
        int got = vk_test_get_shader_stats(&env, &st);
        vk_test_env_destroy(&env);
        if (!got || st.rejected < 1u || st.noop_fallbacks != 0u || st.last_reject_reason[0] == '\0') {
            fprintf(stderr, "[FAIL] R12a_STRICT_NO_NOOP: got=%d rej=%u noop=%u (expected 0!) reason='%s'\n",
                    got, st.rejected, st.noop_fallbacks, st.last_reject_reason);
            fails++;
        } else {
            printf("[PASS] R12a_STRICT_NO_NOOP: strict test mode failed PSO cleanly (rej=%u noop=0 reason=%s line=%u)\n",
                   st.rejected, st.last_reject_reason, st.last_reject_line);
        }
        /* Opt-in live-game crash-guard verification (BLACKSMITH_VK_STRICT=0) */
        setenv("BS_CORE_STRICT", "0", 1);
        setenv("BLACKSMITH_VK_STRICT", "0", 1);
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { setenv("BS_CORE_STRICT", "1", 1); setenv("BLACKSMITH_VK_STRICT", "1", 1); vk_test_env_destroy(&env); return 1; }
        env.allow_shader_rejects = 1;
        vk_test_create_dsl_pl_1b(&env, 1u, 7u, 1u, 0x20u);
        vk_test_upload_shader(&env, 1u, bad_spv, 6u);
        vk_test_create_compute_pso(&env, 1u, 1u, 1u);
        got = vk_test_get_shader_stats(&env, &st);
        vk_test_env_destroy(&env);
        setenv("BS_CORE_STRICT", "1", 1);
        setenv("BLACKSMITH_VK_STRICT", "1", 1);
        if (!got || st.rejected < 1u || st.noop_fallbacks < 1u) {
            fprintf(stderr, "[FAIL] R12a_GAME_CRASH_GUARD: got=%d rej=%u noop=%u\n", got, st.rejected, st.noop_fallbacks);
            fails++;
        } else {
            printf("[PASS] R12a_GAME_CRASH_GUARD: live-game crash guard logged & survived (rej=%u noop=%u)\n",
                   st.rejected, st.noop_fallbacks);
        }
    }

    /* R12b: BG3 XeSS VK_DESCRIPTOR_TYPE_MUTABLE_EXT (1000351000u) ArgBuf bind_map & runtime write */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        vk_test_create_buf(&env, 11u, 900u, 64u);
        vk_test_create_buf(&env, 12u, 901u, 64u);
        vk_test_create_sampler(&env, 1u);
        uint32_t *out0 = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 901u, NULL);
        if (out0) out0[0] = 0u;

        /* DSL 1 & 2: b0 = VK_DESCRIPTOR_TYPE_MUTABLE_EXT (1000351000u); DSL 3: b0 = SAMPLER (0u) */
        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl;
        vk_ds_ctrl_pkt_t dc;
        const uint32_t dtypes[3] = { 1000351000u, 1000351000u, 0u };
        for (uint32_t i = 0u; i < 3u; i++) {
            bs_mem_zero(env.mem, &dsl, sizeof(dsl));
            dsl.h.dsl_id = i + 1u; dsl.h.decl_count = 1u;
            dsl.d[0].binding = 0u; dsl.d[0].desc_type = dtypes[i]; dsl.d[0].count = 1u; dsl.d[0].stage_flags = 0x20u;
            uint32_t off = vk_test_uma_stage(&env, &dsl, (uint32_t)sizeof(dsl));
            bs_mem_zero(env.mem, &dc, sizeof(dc));
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = i + 1u;
            dc.data_ref.offset = off; dc.data_ref.length = (uint32_t)sizeof(dsl);
            env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        }
        vk_wire_pl_t pl;
        bs_mem_zero(env.mem, &pl, sizeof(pl));
        pl.pl_id = 1u; pl.set_count = 3u; pl.dsl_ids[0] = 1u; pl.dsl_ids[1] = 2u; pl.dsl_ids[2] = 3u;
        uint32_t poff = vk_test_uma_stage(&env, &pl, (uint32_t)sizeof(pl));
        bs_mem_zero(env.mem, &dc, sizeof(dc));
        dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = poff; dc.data_ref.length = (uint32_t)sizeof(pl);
        env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

        vk_test_alloc_ds(&env, 1u, 1u); vk_test_alloc_ds(&env, 2u, 2u); vk_test_alloc_ds(&env, 3u, 3u);
        vk_test_write_ds_buf(&env, 1u, 0u, 7u, 900u, 64u);
        vk_test_write_ds_buf(&env, 2u, 0u, 7u, 901u, 64u);
        vk_test_write_ds_img(&env, 3u, 0u, 0u, 0u, 0u, 1u);

        /* CS writing 0xBEEF1234u to set=1 binding=0 SSBO[0] */
        rg_spv_b_t cs;
        rg_spv_init(&cs, 32u);
        RG_SPV(&cs, 17u, 1u); RG_SPV(&cs, 14u, 0u, 1u);
        RG_SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u); RG_SPV(&cs, 16u, 4u, 17u, 1u, 1u, 1u);
        RG_SPV(&cs, 71u, 7u, 6u, 4u); RG_SPV(&cs, 71u, 8u, 2u); RG_SPV(&cs, 72u, 8u, 0u, 35u, 0u);
        RG_SPV(&cs, 71u, 11u, 34u, 1u); RG_SPV(&cs, 71u, 11u, 33u, 0u);
        RG_SPV(&cs, 19u, 2u); RG_SPV(&cs, 33u, 3u, 2u); RG_SPV(&cs, 21u, 6u, 32u, 0u);
        RG_SPV(&cs, 29u, 7u, 6u); RG_SPV(&cs, 30u, 8u, 7u);
        RG_SPV(&cs, 32u, 9u, 12u, 8u); RG_SPV(&cs, 32u, 10u, 12u, 6u);
        RG_SPV(&cs, 43u, 6u, 12u, 0u); RG_SPV(&cs, 43u, 6u, 13u, 0xBEEF1234u);
        RG_SPV(&cs, 59u, 9u, 11u, 12u);
        RG_SPV(&cs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs, 248u, 14u);
        RG_SPV(&cs, 65u, 10u, 15u, 11u, 12u, 12u); RG_SPV(&cs, 62u, 15u, 13u);
        RG_SPV0(&cs, 253u); RG_SPV0(&cs, 56u);

        vk_test_upload_shader(&env, 1u, cs.w, cs.n);
        vk_test_create_compute_pso(&env, 1u, 1u, 1u);
        p_vk_shader_stats_t st;
        vk_test_get_shader_stats(&env, &st);

        uint8_t cbuf[512];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cb_bind_pipe(&cb, 1u, 1u);
        vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
        vk_cb_bind_ds(&cb, 1u, 2u, 1u, 1u);
        vk_cb_bind_ds(&cb, 2u, 3u, 1u, 1u);
        vk_cb_dispatch(&cb, 1u, 1u, 1u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        uint32_t got = out0 ? out0[0] : 0u;
        int ok = (st.rejected == 0u && st.noop_fallbacks == 0u && st.metal_compile_failed == 0u && got == 0xBEEF1234u);
        if (!ok) {
            fprintf(stderr, "[FAIL] R12b_MUTABLE_EXT_ARGBUF_GPU: rej=%u noop=%u reason=%s code=%u out=0x%08x\n",
                    st.rejected, st.noop_fallbacks, st.last_reject_reason, st.last_reject_code, got);
            env.allow_shader_rejects = 1; /* allow R12c to also run during unfixed repro check */
            fails++;
        } else {
            printf("[PASS] R12b_MUTABLE_EXT_ARGBUF_GPU: 0 rejects, GPU SSBO=0x%08x exact\n", got);
        }
        vk_test_env_destroy(&env);
    }

    /* R12c: BG3 DSL 104 (cnt=40 inline ArgBuf arrays) must NOT clobber DSL 43 (cnt=4096 bindless slice 0) */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        vk_test_create_img(&env, 911u, 8u, 8u, RG_VK_FMT_BGRA8, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED);
        vk_test_create_img(&env, 912u, 8u, 8u, RG_VK_FMT_BGRA8, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED);
        vk_test_create_buf(&env, 11u, 913u, 64u);
        vk_test_create_sampler(&env, 1u);

        vk_ds_ctrl_pkt_t dc;
        /* DSL 1 (BG3 DSL 43 style): b0=SAMPLED_IMAGE cnt=4096 bf=0x4, b1=SAMPLER cnt=1 */
        {
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } d1;
            bs_mem_zero(env.mem, &d1, sizeof(d1));
            d1.h.dsl_id = 1u; d1.h.decl_count = 2u;
            d1.d[0].binding = 0u; d1.d[0].desc_type = 2u; d1.d[0].count = 4096u; d1.d[0].stage_flags = 0x20u; d1.d[0].binding_flags = 0x4u;
            d1.d[1].binding = 1u; d1.d[1].desc_type = 0u; d1.d[1].count = 1u;    d1.d[1].stage_flags = 0x20u;
            uint32_t off = vk_test_uma_stage(&env, &d1, (uint32_t)sizeof(d1));
            bs_mem_zero(env.mem, &dc, sizeof(dc));
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = off; dc.data_ref.length = (uint32_t)sizeof(d1);
            env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        }
        /* DSL 2 (BG3 DSL 104 style): b6/b7/b8 = SAMPLED_IMAGE cnt=40 bf=0x0 (inline ArgBuf, NOT bindless!) */
        {
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[3]; } d2;
            bs_mem_zero(env.mem, &d2, sizeof(d2));
            d2.h.dsl_id = 2u; d2.h.decl_count = 3u;
            for (uint32_t i = 0u; i < 3u; i++) {
                d2.d[i].binding = 6u + i; d2.d[i].desc_type = 2u; d2.d[i].count = 40u; d2.d[i].stage_flags = 0x20u;
            }
            uint32_t off = vk_test_uma_stage(&env, &d2, (uint32_t)sizeof(d2));
            bs_mem_zero(env.mem, &dc, sizeof(dc));
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 2u; dc.data_ref.offset = off; dc.data_ref.length = (uint32_t)sizeof(d2);
            env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        }
        /* DSL 3: b0 = SSBO */
        {
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } d3;
            bs_mem_zero(env.mem, &d3, sizeof(d3));
            d3.h.dsl_id = 3u; d3.h.decl_count = 1u;
            d3.d[0].binding = 0u; d3.d[0].desc_type = 7u; d3.d[0].count = 1u; d3.d[0].stage_flags = 0x20u;
            uint32_t off = vk_test_uma_stage(&env, &d3, (uint32_t)sizeof(d3));
            bs_mem_zero(env.mem, &dc, sizeof(dc));
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 3u; dc.data_ref.offset = off; dc.data_ref.length = (uint32_t)sizeof(d3);
            env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        }
        vk_wire_pl_t pl;
        bs_mem_zero(env.mem, &pl, sizeof(pl));
        pl.pl_id = 1u; pl.set_count = 2u; pl.dsl_ids[0] = 1u; pl.dsl_ids[1] = 3u;
        uint32_t poff = vk_test_uma_stage(&env, &pl, (uint32_t)sizeof(pl));
        bs_mem_zero(env.mem, &dc, sizeof(dc));
        dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = poff; dc.data_ref.length = (uint32_t)sizeof(pl);
        env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

        vk_test_alloc_ds(&env, 1u, 1u); vk_test_alloc_ds(&env, 2u, 2u); vk_test_alloc_ds(&env, 3u, 3u);

        /* CS sampling bindless set=0 b=0[0] with sampler set=0 b=1 into set=1 b=0 SSBO */
        rg_spv_b_t cs;
        rg_spv_init(&cs, 48u);
        RG_SPV(&cs, 17u, 1u); RG_SPV(&cs, 17u, 5301u); RG_SPV(&cs, 14u, 0u, 1u);
        RG_SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u); RG_SPV(&cs, 16u, 4u, 17u, 1u, 1u, 1u);
        RG_SPV(&cs, 71u, 15u, 6u, 4u); RG_SPV(&cs, 71u, 16u, 2u); RG_SPV(&cs, 72u, 16u, 0u, 35u, 0u);
        RG_SPV(&cs, 71u, 20u, 34u, 0u); RG_SPV(&cs, 71u, 20u, 33u, 0u);
        RG_SPV(&cs, 71u, 21u, 34u, 0u); RG_SPV(&cs, 71u, 21u, 33u, 1u);
        RG_SPV(&cs, 71u, 22u, 34u, 1u); RG_SPV(&cs, 71u, 22u, 33u, 0u);
        RG_SPV(&cs, 19u, 2u); RG_SPV(&cs, 33u, 3u, 2u);
        RG_SPV(&cs, 22u, 5u, 32u); RG_SPV(&cs, 21u, 6u, 32u, 0u);
        RG_SPV(&cs, 23u, 7u, 5u, 2u); RG_SPV(&cs, 23u, 8u, 5u, 4u);
        RG_SPV(&cs, 25u, 9u, 5u, 1u, 0u, 0u, 0u, 1u, 0u);
        RG_SPV(&cs, 29u, 10u, 9u);
        RG_SPV(&cs, 32u, 11u, 0u, 10u); RG_SPV(&cs, 32u, 12u, 0u, 9u);
        RG_SPV(&cs, 26u, 13u); RG_SPV(&cs, 27u, 14u, 9u); RG_SPV(&cs, 32u, 19u, 0u, 13u);
        RG_SPV(&cs, 29u, 15u, 5u); RG_SPV(&cs, 30u, 16u, 15u);
        RG_SPV(&cs, 32u, 17u, 12u, 16u); RG_SPV(&cs, 32u, 18u, 12u, 5u);
        RG_SPV(&cs, 43u, 6u, 23u, 0u); RG_SPV(&cs, 43u, 6u, 24u, 1u);
        RG_SPV(&cs, 43u, 6u, 25u, 2u); RG_SPV(&cs, 43u, 6u, 26u, 3u);
        RG_SPV(&cs, 43u, 5u, 27u, 0x3F000000u); RG_SPV(&cs, 43u, 5u, 28u, 0u);
        RG_SPV(&cs, 44u, 7u, 29u, 27u, 27u);
        RG_SPV(&cs, 59u, 11u, 20u, 0u); RG_SPV(&cs, 59u, 19u, 21u, 0u); RG_SPV(&cs, 59u, 17u, 22u, 12u);
        RG_SPV(&cs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs, 248u, 30u);
        RG_SPV(&cs, 65u, 12u, 31u, 20u, 23u);
        RG_SPV(&cs, 61u, 9u, 32u, 31u); RG_SPV(&cs, 61u, 13u, 33u, 21u);
        RG_SPV(&cs, 86u, 14u, 34u, 32u, 33u); RG_SPV(&cs, 88u, 8u, 35u, 34u, 29u, 2u, 28u);
        RG_SPV(&cs, 81u, 5u, 36u, 35u, 0u); RG_SPV(&cs, 81u, 5u, 37u, 35u, 1u); RG_SPV(&cs, 81u, 5u, 38u, 35u, 2u);
        RG_SPV(&cs, 65u, 18u, 40u, 22u, 23u, 23u); RG_SPV(&cs, 62u, 40u, 36u);
        RG_SPV(&cs, 65u, 18u, 41u, 22u, 23u, 24u); RG_SPV(&cs, 62u, 41u, 37u);
        RG_SPV(&cs, 65u, 18u, 42u, 22u, 23u, 25u); RG_SPV(&cs, 62u, 42u, 38u);
        RG_SPV0(&cs, 253u); RG_SPV0(&cs, 56u);

        vk_test_upload_shader(&env, 1u, cs.w, cs.n);
        vk_test_create_compute_pso(&env, 1u, 1u, 1u);
        vk_test_flush_pipelines(&env);

        /* Write GREEN (911) into bindless DS 1[0], THEN write RED (912) into DSL 104 inline array DS 2 b=6[0] */
        const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
        const float red[4]   = { 1.0f, 0.0f, 0.0f, 1.0f };
        vk_test_write_ds_img(&env, 1u, 0u, 0u, 2u, 911u, 0u);
        vk_test_write_ds_img(&env, 1u, 1u, 0u, 0u, 0u, 1u);
        vk_test_write_ds_img(&env, 2u, 6u, 0u, 2u, 912u, 0u); /* MUST NOT clobber bindless_map[0]! */
        vk_test_write_ds_buf(&env, 3u, 0u, 7u, 913u, 64u);

        uint8_t cbuf[1024];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cb_begin_dyn_clear(&cb, 911u, RG_VK_FMT_BGRA8, 8u, 8u, green); vk_cb_end_rp(&cb);
        vk_cb_begin_dyn_clear(&cb, 912u, RG_VK_FMT_BGRA8, 8u, 8u, red);   vk_cb_end_rp(&cb);
        const uint32_t imgs[2] = { 911u, 912u };
        vk_cb_barrier(&cb, 0u, 0x400ull, 0x800ull, 0x100ull, 0x20ull, 0u, imgs, 2u);
        vk_cb_bind_pipe(&cb, 1u, 1u);
        vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
        vk_cb_bind_ds(&cb, 1u, 3u, 1u, 1u);
        vk_cb_dispatch(&cb, 1u, 1u, 1u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        const float *out = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 913u, NULL);
        float r = out ? out[0] : -1.0f, g = out ? out[1] : -1.0f, b = out ? out[2] : -1.0f;
        vk_test_env_destroy(&env);
        if (cb.overflow || r > 0.1f || g < 0.9f || b > 0.1f) {
            fprintf(stderr, "[FAIL] R12c_INLINE_ARR40_NO_BINDLESS_CLOBBER_GPU: got=(%.2f,%.2f,%.2f) exp=(0,1,0)\n", r, g, b);
            fails++;
        } else {
            printf("[PASS] R12c_INLINE_ARR40_NO_BINDLESS_CLOBBER_GPU: bindless[0] preserved GREEN=(%.2f,%.2f,%.2f)\n", r, g, b);
        }
    }
    return fails ? 1 : 0;
}

/* R13 (F7 RCA): Deferred usage promotion (PixelFormatView on MUTABLE_FMT image) MUST NOT wipe
 * previously uploaded or rendered texels on either non-RT textures (like VT page tables) or RTs! */
static int test_r13_mutable_promote_preserves_uploaded_pixels_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 16u, H = 16u;
    /* R13a: Non-RT MUTABLE_FMT RGBA8_UNORM image (vk_fmt=37), uploaded, then viewed as SRGB (43) */
    vk_create_img_pkt_t ci;
    bs_mem_zero(env.mem, &ci, sizeof(ci));
    ci.slot = 930u; ci.gen = 1u; ci.width = W; ci.height = H;
    ci.pixel_format = 37u; ci.mip_levels = 1u; ci.array_layers = 1u;
    ci.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    ci.vk_flags = VK_WIRE_IMG_CREATE_MUTABLE_FMT;
    ci.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);
    vk_test_track_img(&env, 930u);

    /* R13b: RT MUTABLE_FMT RGBA8_UNORM image (vk_fmt=37), rendered to cyan, then viewed as SRGB (43) */
    ci.slot = 932u;
    ci.vk_usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                  VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);
    vk_test_track_img(&env, 932u);

    /* Upload solid orange RGBA8 (255, 128, 32, 255) to 930 */
    uint32_t orange[16u * 16u];
    for (uint32_t i = 0u; i < W * H; i++) orange[i] = 0xFF2080FFu; /* little-endian RGBA = (255, 128, 32, 255) */
    vk_upload_img_pkt_t up;
    bs_mem_zero(env.mem, &up, sizeof(up));
    up.slot = 930u; up.gen = 1u; up.width = W; up.height = H; up.depth = 1u;
    up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(&env, orange, (uint32_t)sizeof(orange));
    up.data_ref.length = (uint32_t)sizeof(orange);
    env.vk->exec_op(env.vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    /* Render cyan (0, 1.0, 0.5, 1.0) into RT 932 and commit so both 930 and 932 hold live GPU texels */
    const float cyan[4] = { 0.0f, 1.0f, 0.5f, 1.0f };
    uint8_t cbuf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 932u, 37u, W, H, cyan);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    /* Now create SRGB views (fmt_diff == 1) on BOTH already-populated images -> triggers promote_usage(16u)! */
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 931u; vp.gen = 1u; vp.src_slot = 930u; vp.src_gen = 1u;
    vp.pixel_format = 43u; /* VK_FORMAT_R8G8B8A8_SRGB */
    vp.tex_type = 1u; vp.mip_count = 1u; vp.layer_count = 1u; vp.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 931u);

    vp.slot = 933u; vp.src_slot = 932u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 933u);
    vk_test_commit_sync(&env, 1u);

    uint8_t px_a[4] = { 0 }, px_b[4] = { 0 };
    int ok_a = vk_test_read_pixel(&env, 930u, W, H, 4u, 4u, px_a) &&
               px_a[0] == 255u && px_a[1] == 128u && px_a[2] == 32u && px_a[3] == 255u;
    int ok_b = vk_test_read_pixel(&env, 932u, W, H, 4u, 4u, px_b) &&
               px_b[0] <= 2u && px_b[1] >= 253u && px_b[2] >= 126u && px_b[2] <= 130u && px_b[3] >= 253u;
    /* Both re-creations must be reported to BS_NIBBLER as texel-preserving (VT tile-cache loss tracing) */
    bs_nibbler_flush(env.nib);
    const uint32_t kB = BS_NIB_BUILTIN_RECREATE_LOST;
    uint32_t rc_lost   = __atomic_load_n(&env.nib_recreate[BS_NIB_BUILTIN_RECREATE_LOST - kB], __ATOMIC_ACQUIRE);
    uint32_t rc_copied = __atomic_load_n(&env.nib_recreate[BS_NIB_BUILTIN_RECREATE_COPIED - kB], __ATOMIC_ACQUIRE);
    uint32_t rc_memls  = __atomic_load_n(&env.nib_recreate[BS_NIB_BUILTIN_RECREATE_TRANSIENT - kB], __ATOMIC_ACQUIRE);
    vk_test_env_destroy(&env);

    if (!ok_a || !ok_b || rc_copied != 1u || rc_memls != 1u || rc_lost != 0u) {
        fprintf(stderr, "[FAIL] R13_MUTABLE_PROMOTE_PRESERVES_PIXELS_GPU: nonRT=(%u,%u,%u,%u) RT=(%u,%u,%u,%u) "
                        "recreate copied=%u (exp 1) lost=%u (exp 0) transient=%u (exp 1)\n",
                px_a[0], px_a[1], px_a[2], px_a[3], px_b[0], px_b[1], px_b[2], px_b[3], rc_copied, rc_lost, rc_memls);
        return 1;
    }
    printf("[PASS] R13_MUTABLE_PROMOTE_PRESERVES_PIXELS_GPU: nonRT=(%u,%u,%u,%u) RT=(%u,%u,%u,%u) preserved across PFV promotion "
           "(nibbler recreate copied=%u transient=%u lost=0)\n",
           px_a[0], px_a[1], px_a[2], px_a[3], px_b[0], px_b[1], px_b[2], px_b[3], rc_copied, rc_memls);
    return 0;
}

/* R14: Unified live Blacksmith Capture MUST emit shaders_live/ (.spv + manifest),
 * MRT extra=[c1=...] + vs=/fs=/cs= in frame_live.txt, TIER2_KEY_TEXTURES in textures_live.txt,
 * pipelines.txt via DI callback, and BC_VT blocks + RGBA32F raw hex + multi-slice 2D_ARRAY in inspect_live.txt. */
static int test_r14_unified_blacksmith_capture_gpu(void) {
    const char *cap_dir = "/tmp/bs_test_r14_live";
    (void)unlink("/tmp/bs_capture_now");
    (void)bs_os_remove_tree(cap_dir);

    setenv("MTLF_VK_CAPTURE_DIR", cap_dir, 1); setenv("BS_CAPTURE_TEXS", "943", 1);
    unsetenv("MTLF_VK_INSPECT_FRAME");

    vk_test_env_t env;
    int booted = vk_test_env_boot(&env, RG_UMA_POOL_BYTES);
    unsetenv("MTLF_VK_CAPTURE_DIR"); unsetenv("BS_CAPTURE_TEXS");
    if (!booted) { vk_test_env_destroy(&env); return 1; }
    env.allow_output_nan = 1; /* R14 intentionally uploads 0xFFFFFFFF (IEEE NaN) to RGBA32F vtex 941 to verify inspect_live.txt */

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(env.mem, &sc, sizeof(sc));
    sc.width = 64u; sc.height = 64u; sc.vk_format = RG_VK_FMT_BGRA8; sc.windowed = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    /* 940: RGBA8 RT (c0), 941: RGBA32F RT (c1 with raw 0xFFFFFFFF + packed u32), 942: 3-slice 2D_ARRAY RT */
    vk_test_create_img(&env, 940u, 16u, 16u, 37u, RG_RT_USAGE);
    vk_test_create_img(&env, 941u, 16u, 16u, 109u /* VK_FORMAT_R32G32B32A32_SFLOAT */, RG_RT_USAGE);
    vk_create_img_pkt_t ci;
    bs_mem_zero(env.mem, &ci, sizeof(ci));
    ci.slot = 942u; ci.gen = 1u; ci.width = 8u; ci.height = 8u;
    ci.pixel_format = 37u; ci.mip_levels = 1u; ci.array_layers = 3u;
    ci.vk_usage = RG_RT_USAGE; ci.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);
    vk_test_track_img(&env, 942u);

    /* 943: Tier-2 BC3 key texture (has real SRGB view 944 -> TIER2_KEY_TEXTURES + BC_VT inspection!) */
    bs_mem_zero(env.mem, &ci, sizeof(ci));
    ci.slot = 943u; ci.gen = 1u; ci.width = 8u; ci.height = 8u;
    ci.pixel_format = 137u /* BC3_UNORM_BLOCK */; ci.mip_levels = 1u; ci.array_layers = 1u;
    ci.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    ci.vk_flags = VK_WIRE_IMG_CREATE_MUTABLE_FMT; ci.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);
    vk_test_track_img(&env, 943u);

    uint32_t bc3_raw[4u * 4u];
    bs_mem_zero(env.mem, bc3_raw, sizeof(bc3_raw));
    bc3_raw[4] = bc3_raw[5] = bc3_raw[6] = bc3_raw[7] = 0xFFFFFFFFu;
    bc3_raw[8] = 0xCAFEBABEu; bc3_raw[9] = 0x11223344u; bc3_raw[10] = 0x55667788u; bc3_raw[11] = 0x99AABBCCu;
    bc3_raw[12] = 0x01010101u; bc3_raw[13] = 0x02020202u; bc3_raw[14] = 0x03030303u; bc3_raw[15] = 0x04040404u;
    vk_upload_img_pkt_t up;
    bs_mem_zero(env.mem, &up, sizeof(up));
    up.slot = 943u; up.gen = 1u; up.width = 8u; up.height = 8u; up.depth = 1u; up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(&env, bc3_raw, (uint32_t)sizeof(bc3_raw));
    up.data_ref.length = (uint32_t)sizeof(bc3_raw);
    env.vk->exec_op(env.vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 944u; vp.gen = 1u; vp.src_slot = 943u; vp.src_gen = 1u;
    vp.pixel_format = 138u /* BC3_SRGB_BLOCK */; vp.tex_type = 1u; vp.mip_count = 1u; vp.layer_count = 1u; vp.reserved = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 944u);

    /* Upload RGBA32F raw pattern to 941 (demotes memoryless + gives raw_nz + raw_ff + u32 sample) */
    uint32_t f32_raw[16u * 16u * 4u];
    bs_mem_zero(env.mem, f32_raw, sizeof(f32_raw));
    f32_raw[0] = f32_raw[1] = f32_raw[2] = f32_raw[3] = 0xFFFFFFFFu;
    f32_raw[4] = 0xDEADBEEFu; f32_raw[5] = 7u; f32_raw[6] = 8u; f32_raw[7] = 9u;
    bs_mem_zero(env.mem, &up, sizeof(up));
    up.slot = 941u; up.gen = 1u; up.width = 16u; up.height = 16u; up.depth = 1u; up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(&env, f32_raw, (uint32_t)sizeof(f32_raw));
    up.data_ref.length = (uint32_t)sizeof(f32_raw);
    env.vk->exec_op(env.vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    /* 942b: 3D R8_SNORM (vk_fmt=10 -> MTLPixelFormatR8Snorm=12) voxel volume (must decode cleanly, not UNDECODED!) */
    bs_mem_zero(env.mem, &ci, sizeof(ci));
    ci.slot = 946u; ci.gen = 1u; ci.width = 4u; ci.height = 4u;
    ci.pixel_format = 10u /* VK_FORMAT_R8_SNORM */; ci.mip_levels = 1u; ci.array_layers = 1u;
    ci.image_type = 2u /* 3D */; ci.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST; ci.reserved = (4u << 8) | 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);
    vk_test_track_img(&env, 946u);
    int8_t vox_s8[4u * 4u * 4u];
    for (uint32_t i = 0u; i < 64u; i++) vox_s8[i] = -64;
    bs_mem_zero(env.mem, &up, sizeof(up));
    up.slot = 946u; up.gen = 1u; up.width = 4u; up.height = 4u; up.depth = 4u; up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(&env, vox_s8, (uint32_t)sizeof(vox_s8));
    up.data_ref.length = (uint32_t)sizeof(vox_s8);
    env.vk->exec_op(env.vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    /* Compute buffer (945) + VB (947, bound BEFORE 945 to verify UBO/SSBO priority pass 0!) + DSL + shaders */
    vk_test_create_buf(&env, 1u, 945u, 256u); vk_test_create_buf(&env, 1u, 947u, 256u);
    vk_test_create_dsl_pl_1b(&env, 1u, 7u, 1u, 0x20u);
    vk_test_alloc_ds(&env, 1u, 1u); vk_test_alloc_ds(&env, 2u, 1u);
    vk_test_write_ds_buf(&env, 1u, 0u, 7u, 945u, 256u); vk_test_write_ds_buf(&env, 2u, 0u, 7u, 945u, 256u);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 3u, kVkTestCsWriteConstSpv, (uint32_t)(sizeof(kVkTestCsWriteConstSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, 16u, 16u); vk_test_create_compute_pso(&env, 1u, 1u, 3u);
    vk_test_flush_pipelines(&env);

    /* Arm live Blacksmith Capture trigger before Frame 1 Present so Frame 2 is captured! */
    FILE *ft = fopen("/tmp/bs_capture_now", "w"); if (ft) fclose(ft);
    vk_present_pkt_t pr; bs_mem_zero(env.mem, &pr, sizeof(pr)); pr.frame_n = (uint32_t)(++env.frame_n);
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);

    /* Frame 2: MRT render pass + swapchain orange clear (for frame_live.png) + PUSH_CONST + FILL_BUF + multi-DS + compute */
    uint8_t cbuf[1536];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts[2];
    atts[0] = vk_test_dyn_att(940u, 37u, 16u, 16u, 1u /* CLEAR */, 0u /* STORE */);
    atts[1] = vk_test_dyn_att(941u, 109u, 16u, 16u, 0u /* LOAD */,  0u /* STORE */);
    vk_cb_begin_dyn(&cb, 16u, 16u, 2u, 0u, 0u, atts);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, 16u, 16u);
    {
        struct { vk_cmd_push_const_t h; uint32_t vals[4]; } pc_cmd;
        bs_mem_zero(env.mem, &pc_cmd, sizeof(pc_cmd));
        pc_cmd.h.h.op = VK_CMD_PUSH_CONST; pc_cmd.h.h.size = (uint16_t)sizeof(pc_cmd);
        pc_cmd.h.offset = 0u; pc_cmd.h.byte_len = 16u; pc_cmd.h.stage_flags = 0x11u; pc_cmd.h.pl_id = 1u;
        pc_cmd.vals[0] = 0x11223344u; pc_cmd.vals[1] = 0x55667788u;
        vk_cb_emit(&cb, &pc_cmd, (uint32_t)sizeof(pc_cmd));
        vk_cmd_bind_vb_t bvb = { .h = { VK_CMD_BIND_VB, (uint16_t)sizeof(bvb) }, .slot = 947u, .gen = 1u };
        vk_cb_emit(&cb, &bvb, (uint32_t)sizeof(bvb));
    }
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    {
        const float orange_sw[4] = { 1.0f, 0.5f, 0.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, VK_WIRE_SWAPCHAIN_TEX_ID, RG_VK_FMT_BGRA8, 64u, 64u, orange_sw);
        vk_cb_end_rp(&cb);
        vk_cmd_fill_buf_t fb;
        bs_mem_zero(env.mem, &fb, sizeof(fb));
        fb.h.op = VK_CMD_FILL_BUF; fb.h.size = (uint16_t)sizeof(fb);
        fb.dst_slot = 945u; fb.dst_gen = 1u; fb.dst_offset = 0u; fb.byte_size = 64u; fb.fill_u32 = 0xA5A55A5Au;
        vk_cb_emit(&cb, &fb, (uint32_t)sizeof(fb));
        vk_cmd_barrier_t bar;
        bs_mem_zero(env.mem, &bar, sizeof(bar));
        bar.h.op = VK_CMD_BARRIER; bar.h.size = (uint16_t)sizeof(bar);
        bar.src_stage_mask = 0x1000ull; bar.dst_stage_mask = 0x0800ull;
        bar.src_access_mask = 0x1000ull; bar.dst_access_mask = 0x60ull; bar.mem_cnt = 1u;
        vk_cb_emit(&cb, &bar, (uint32_t)sizeof(bar));
        struct { vk_cmd_bind_ds_host_t h; uint32_t sids[2]; } mds;
        bs_mem_zero(env.mem, &mds, sizeof(mds));
        mds.h.h.op = VK_CMD_BIND_DS_HOST; mds.h.h.size = (uint16_t)sizeof(mds);
        mds.h.set_idx = 0u; mds.h.flags = (1u << 8) | VK_BIND_DS_FLAG_MULTI;
        mds.h.ds_id = 2u; mds.h.pl_id = 1u;
        mds.sids[0] = 1u; mds.sids[1] = 2u;
        vk_cb_bind_pipe(&cb, 1u, 1u);
        vk_cb_emit(&cb, &mds, (uint32_t)sizeof(mds));
    }
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);

    pr.frame_n = (uint32_t)(++env.frame_n);
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(env.core, 10000u);

    /* Second live capture via Ctrl+Cmd+K Forge hotkey event MUST write to live_002/ without overwriting live_001/! */
    uint32_t hk_cap = BS_WINDOW_HOTKEY_FRAME_CAPTURE;
    (void)bs_forge_dispatch_event(env.forge, BS_FORGE_EVENT_HOTKEY, &hk_cap, (uint32_t)sizeof(hk_cap));
    pr.frame_n = (uint32_t)(++env.frame_n);
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    pr.frame_n = (uint32_t)(++env.frame_n);
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(env.core, 10000u);
    vk_test_env_destroy(&env);

    char fbuf[8192], f2buf[8192], tbuf[8192], ibuf[16384], mbuf[4096], pbuf[2048], dbuf[4096], rtbuf[2048], bbuf[2048];
    const char *ar1_path = "/tmp/bs_test_r14_live/live_001.nibble";
    const char *ar2_path = "/tmp/bs_test_r14_live/live_002.nibble";
    const char *uz1[4] = { "/usr/bin/unzip", "-t", ar1_path, NULL };
    const char *uz2[4] = { "/usr/bin/unzip", "-t", ar2_path, NULL };
    bs_nibbler_archive_t *ar1 = bs_nibbler_archive_read_open(NULL, ar1_path);
    bs_nibbler_archive_t *ar2 = bs_nibbler_archive_read_open(NULL, ar2_path);
    int ok_no_dirs = !bs_os_path_exists("/tmp/bs_test_r14_live/live_001") &&
                     !bs_os_path_exists("/tmp/bs_test_r14_live/live_002") &&
                     bs_os_run_quiet(uz1) == 0 && bs_os_run_quiet(uz2) == 0;
    int ok_f = ok_no_dirs && vk_test_nib_read_str(ar1, "frame_live.txt", fbuf, sizeof(fbuf)) &&
               strstr(fbuf, "extra=[c1=941(") != NULL && strstr(fbuf, "vs=1 fs=2") != NULL &&
               strstr(fbuf, "cs=3") != NULL && strstr(fbuf, "PUSH_CONST ") != NULL &&
               strstr(fbuf, "0x11223344") != NULL && strstr(fbuf, "FILL_BUF ") != NULL &&
               strstr(fbuf, "0xa5a55a5a") != NULL && strstr(fbuf, "ds=[1,2]") != NULL &&
               strstr(fbuf, "BARRIER_ACT ") != NULL && strstr(fbuf, "hz_g=1") != NULL;
    int ok_f2 = vk_test_nib_read_str(ar2, "frame_live.txt", f2buf, sizeof(f2buf)) &&
                strstr(f2buf, "BLACKSMITH VK LIVE FRAME CAPTURE flip=4") != NULL && strstr(f2buf, "vs=1 fs=2") != NULL;
    int ok_png = 0;
    {
        void *pdata = NULL; size_t pn = 0u;
        if (ar1 && bs_nibbler_archive_extract(ar1, "frame_live.png", NULL, &pdata, &pn) == 0 && pdata) {
            const uint8_t *pb = (const uint8_t *)pdata;
            static const uint8_t kSig[8] = { 0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au };
            uint32_t pw = (pn >= 24u) ? (((uint32_t)pb[16] << 24) | ((uint32_t)pb[17] << 16) | ((uint32_t)pb[18] << 8) | (uint32_t)pb[19]) : 0u;
            uint32_t ph = (pn >= 24u) ? (((uint32_t)pb[20] << 24) | ((uint32_t)pb[21] << 16) | ((uint32_t)pb[22] << 8) | (uint32_t)pb[23]) : 0u;
            ok_png = (pn >= 52u && bs_mem_cmp(pb, kSig, 8u) == 0 && pw == 64u && ph == 64u &&
                      pb[48] == 0u && pb[49] >= 250u && pb[50] >= 124u && pb[50] <= 132u && pb[51] <= 5u);
        }
        bs_mem_host_free(NULL, pdata);
    }
    int ok_t = vk_test_nib_read_str(ar1, "textures_live.txt", tbuf, sizeof(tbuf)) &&
               strstr(tbuf, "=== TIER2_KEY_TEXTURES ===") != NULL && strstr(tbuf, "t2 vtex=943") != NULL;
    int ok_i = vk_test_nib_read_str(ar1, "inspect_live.txt", ibuf, sizeof(ibuf)) &&
               strstr(ibuf, "kind=BC_VT vtex=943") != NULL && strstr(ibuf, "bc_blocks=4") != NULL &&
               strstr(ibuf, "0xcafebabe") != NULL && strstr(ibuf, "kind=RT vtex=941") != NULL &&
               strstr(ibuf, "0xdeadbeef") != NULL && strstr(ibuf, "kind=RT vtex=942") != NULL &&
               strstr(ibuf, "slice=0") != NULL && strstr(ibuf, "slice=1") != NULL && strstr(ibuf, "slice=2") != NULL &&
               strstr(ibuf, "kind=3D vtex=946") != NULL && strstr(ibuf, "status=UNDECODED") == NULL;
    int ok_s = vk_test_nib_read_str(ar1, "shaders_live/manifest.txt", mbuf, sizeof(mbuf)) &&
               strstr(mbuf, "mod_1_vs.spv") != NULL && strstr(mbuf, "mod_2_fs.spv") != NULL && strstr(mbuf, "mod_3_cs.spv") != NULL &&
               vk_test_nib_check_spv_magic(ar1, "shaders_live/mod_1_vs.spv") &&
               vk_test_nib_check_spv_magic(ar1, "shaders_live/mod_2_fs.spv") &&
               vk_test_nib_check_spv_magic(ar1, "shaders_live/mod_3_cs.spv");
    int ok_p = rg_file_read_str("/tmp/bs_test_r14_live/pipelines.txt", pbuf, sizeof(pbuf)) && strstr(pbuf, "PIPE vid=1 vs=1 fs=2") != NULL;
    int ok_d = vk_test_nib_read_str(ar1, "descriptors_live.txt", dbuf, sizeof(dbuf)) &&
               strstr(dbuf, "DS id=1 ") != NULL && strstr(dbuf, "DS id=2 ") != NULL &&
               strstr(dbuf, "vbuf=945:") != NULL && strstr(dbuf, "DESCRIPTORS_SUMMARY sets=2") != NULL;
    uint32_t raw_w[8] = { 0 }, bc_w[68] = { 0 }, buf_w[4] = { 0 };
    int ok_rt = vk_test_nib_read_str(ar1, "targets_live/manifest.txt", rtbuf, sizeof(rtbuf)) &&
                strstr(rtbuf, "vtex=941 ") != NULL && strstr(rtbuf, "fnv64=0x") != NULL &&
                strstr(rtbuf, "vtex=943 ") != NULL && strstr(rtbuf, "blk=16") != NULL &&
                vk_test_nib_read_u32s(ar1, "targets_live/vtex_941_fmt125_16x16.raw", raw_w, 8u) &&
                raw_w[0] == 0xFFFFFFFFu && raw_w[4] == 0xDEADBEEFu && raw_w[5] == 7u &&
                vk_test_nib_read_u32s(ar1, "targets_live/vtex_943_fmt134_8x8.raw", bc_w, 68u) &&
                bc_w[4] == 0xFFFFFFFFu && bc_w[64] == 0xCAFEBABEu;
    const char *p945 = NULL, *p947 = NULL;
    int ok_buf = vk_test_nib_read_str(ar1, "buffers_live/manifest.txt", bbuf, sizeof(bbuf)) &&
                 (p945 = strstr(bbuf, "vbuf=945 ")) != NULL && (p947 = strstr(bbuf, "vbuf=947 ")) != NULL &&
                 p945 < p947 && strstr(p945, "dumped=1 ") != NULL &&
                 vk_test_nib_read_u32s(ar1, "buffers_live/vbuf_945.bin", buf_w, 4u) &&
                 buf_w[0] == 0xCAFE1234u && buf_w[1] == 0xA5A55A5Au;
    bs_nibbler_archive_read_close(ar1); bs_nibbler_archive_read_close(ar2);
    (void)bs_os_remove_tree(cap_dir);

    /* Fallback BS_CAPTURE_DIR (MTLF_VK_CAPTURE_DIR + BS_DATA_DIR both unset): Ctrl+Cmd+K writes live_001.nibble with 0 session logs! */
    const char *fb_dir = "/tmp/bs_test_r14_fb"; (void)bs_os_remove_tree(fb_dir);
    unsetenv("MTLF_VK_CAPTURE_DIR"); unsetenv("BS_DATA_DIR"); setenv("BS_CAPTURE_DIR", fb_dir, 1);
    vk_test_env_t fenv; int ok_fb = 0;
    if (vk_test_env_boot(&fenv, 0u)) {
        unsetenv("BS_CAPTURE_DIR");
        bs_mem_zero(fenv.mem, &sc, sizeof(sc)); sc.width = 32u; sc.height = 32u; sc.vk_format = RG_VK_FMT_BGRA8; sc.windowed = 1u;
        fenv.vk->exec_op(fenv.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);
        (void)bs_forge_dispatch_event(fenv.forge, BS_FORGE_EVENT_HOTKEY, &hk_cap, (uint32_t)sizeof(hk_cap));
        bs_mem_zero(fenv.mem, &pr, sizeof(pr)); pr.frame_n = 1u;
        fenv.vk->exec_op(fenv.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
        pr.frame_n = 2u; fenv.vk->exec_op(fenv.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
        vk_test_wait_idle(fenv.core, 5000u); vk_test_env_destroy(&fenv);
        bs_nibbler_archive_t *arf = bs_nibbler_archive_read_open(NULL, "/tmp/bs_test_r14_fb/live_001.nibble");
        ok_fb = (arf != NULL && !bs_os_path_exists("/tmp/bs_test_r14_fb/live_001") &&
                 vk_test_nib_read_str(arf, "frame_live.txt", f2buf, sizeof(f2buf)) &&
                 strstr(f2buf, "BLACKSMITH VK LIVE FRAME CAPTURE") != NULL && access("/tmp/bs_test_r14_fb/pipelines.txt", F_OK) != 0);
        bs_nibbler_archive_read_close(arf);
    } else { unsetenv("BS_CAPTURE_DIR"); vk_test_env_destroy(&fenv); }
    (void)bs_os_remove_tree(fb_dir);

    if (!ok_f || !ok_f2 || !ok_png || !ok_t || !ok_i || !ok_s || !ok_p || !ok_d || !ok_rt || !ok_buf || !ok_fb) {
        fprintf(stderr, "[FAIL] R14_UNIFIED_BLACKSMITH_CAPTURE_GPU: f1=%d f2=%d png=%d tex=%d insp=%d shd=%d pip=%d ds=%d rt=%d buf=%d fb=%d\n",
                ok_f, ok_f2, ok_png, ok_t, ok_i, ok_s, ok_p, ok_d, ok_rt, ok_buf, ok_fb);
        return 1;
    }
    printf("[PASS] R14_UNIFIED_BLACKSMITH_CAPTURE_GPU: live_001+live_002 + BARRIER_ACT + descriptors + raw targets(0x%08x) + buffers(0x%08x/0x%08x) + BS_CAPTURE_DIR hotkey fallback\n",
           raw_w[4], buf_w[0], buf_w[1]);
    return 0;
}

/* R15 (Slice 1.4): Signed negative-rect vkCmdClearAttachments trims width via vk_clip_signed_scissor
 * AND 1:1 vkCmdBlitImage fast path syncs LINEAR host-bound destination images. */
static int test_r15_clear_att_neg_rect_and_blit_linear_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 32u, H = 32u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC |
                           VK_WIRE_IMG_USAGE_TRANSFER_DST;
    vk_test_create_img(&env, 950u, W, H, 37u /* RGBA8 */, usage);
    vk_create_img_pkt_t lip;
    bs_mem_zero(env.mem, &lip, sizeof(lip));
    lip.slot = 951u; lip.gen = 1u; lip.width = W; lip.height = H;
    lip.pixel_format = 37u; lip.mip_levels = 1u; lip.array_layers = 1u;
    lip.image_type = 1u; lip.tiling = VK_WIRE_IMG_TILING_LINEAR;
    lip.reserved = 1u; lip.vk_usage = usage;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &lip, (uint32_t)sizeof(lip), NULL, 0u, NULL);
    vk_test_track_img(&env, 951u);
    vk_mem_ctrl_pkt_t mc;
    bs_mem_zero(env.mem, &mc, sizeof(mc));
    mc.op = VK_MEM_CTRL_CREATE_SHARED; mc.mem_id = 95u; mc.mem_gen = 1u; mc.byte_size = 65536ull;
    env.vk->exec_op(env.vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
    vk_test_track_mem(&env, 95u);
    vk_mem_ctrl_pkt_t bi;
    bs_mem_zero(env.mem, &bi, sizeof(bi));
    bi.op = VK_MEM_CTRL_BIND_IMG; bi.mem_id = 95u; bi.mem_gen = 1u; bi.vbuf_id = 951u; bi.vbuf_gen = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_MEM_CTRL, &bi, (uint32_t)sizeof(bi), NULL, 0u, NULL);
    uint32_t *lin_cpu = (uint32_t *)env.vk->map_mem_uma(env.vk->ctx, 95u, NULL);
    if (lin_cpu) bs_mem_zero(env.mem, lin_cpu, W * H * 4u);

    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 950u, 37u, W, H, green);
    vk_cmd_clear_att_t ca;
    bs_mem_zero(env.mem, &ca, sizeof(ca));
    ca.h.op = VK_CMD_CLEAR_ATT; ca.h.size = (uint16_t)sizeof(ca);
    ca.aspect_mask = 1u; ca.color_attachment = 0u; ca.layer_count = 1u;
    ca.rect_x = -8; ca.rect_y = 0; ca.rect_w = 16u; ca.rect_h = H;
    ca.rgba[0] = 1.0f; ca.rgba[3] = 1.0f; /* RED on clipped [0..7] only! */
    vk_cb_emit(&cb, &ca, (uint32_t)sizeof(ca));
    vk_cb_end_rp(&cb);

    vk_cmd_blit_img_t bl;
    bs_mem_zero(env.mem, &bl, sizeof(bl));
    bl.h.op = VK_CMD_BLIT_IMG; bl.h.size = (uint16_t)sizeof(bl);
    bl.src_slot = 950u; bl.src_gen = 1u; bl.dst_slot = 951u; bl.dst_gen = 1u;
    bl.src_layer_count = 1u; bl.dst_layer_count = 1u;
    bl.src_x1 = (int32_t)W; bl.src_y1 = (int32_t)H; bl.src_z1 = 1;
    bl.dst_x1 = (int32_t)W; bl.dst_y1 = (int32_t)H; bl.dst_z1 = 1;
    vk_cb_emit(&cb, &bl, (uint32_t)sizeof(bl));

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t px_in[4] = { 0 }, px_out[4] = { 0 };
    int ok_in  = vk_test_read_pixel(&env, 950u, W, H, 4u, 4u, px_in) &&
                 px_in[0] > 240u && px_in[1] < 15u;
    int ok_out = vk_test_read_pixel(&env, 950u, W, H, 12u, 4u, px_out) &&
                 px_out[0] < 15u && px_out[1] > 240u;
    uint32_t lin_px = lin_cpu ? lin_cpu[4u * W + 12u] : 0u;
    int ok_lin = (lin_px == 0xFF00FF00u);
    vk_test_env_destroy(&env);

    if (!ok_in || !ok_out || !ok_lin) {
        fprintf(stderr, "[FAIL] R15_CLEAR_ATT_NEG_RECT_AND_BLIT_LINEAR_GPU: in=(%u,%u,%u) out=(%u,%u,%u) lin=0x%08x\n",
                px_in[0], px_in[1], px_in[2], px_out[0], px_out[1], px_out[2], lin_px);
        return 1;
    }
    printf("[PASS] R15_CLEAR_ATT_NEG_RECT_AND_BLIT_LINEAR_GPU: clipped [0..7]=RED [8..31]=GREEN + 1:1 blit linear sync=0x%08x\n", lin_px);
    return 0;
}

/* R16 (Slice 2.3 / CTS W1-D): >32 distinct vkCmdClearAttachments attachment/format combos on one
 * device MUST evict & bump generation in a circular ring rather than returning slot 0 (wrong format)! */
static int test_r16_clear_pso_ring_overflow_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 8u, H = 8u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC;
    /* 9 distinct color formats: 2-attachment MRT pairs yield 9*4 = 36 > 32 unique clear PSO keys! */
    static const uint32_t kFmts[9] = { 37u, 44u, 97u, 100u, 109u, 9u, 16u, 76u, 83u };
    for (uint32_t i = 0u; i < 9u; i++) {
        vk_test_create_img(&env, 960u + i, W, H, kFmts[i], usage);
        if (i < 4u) vk_test_create_img(&env, 970u + i, W, H, kFmts[i], usage);
    }

    uint32_t combos = 0u;
    for (uint32_t a = 0u; a < 9u; a++) {
        for (uint32_t b = 0u; b < 4u; b++) {
            uint8_t cbuf[512];
            vk_cb_t cb;
            vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
            vk_wire_dyn_att_t atts[2];
            atts[0] = vk_test_dyn_att(960u + a, kFmts[a], W, H, 1u, 0u);
            atts[1] = vk_test_dyn_att(970u + b, kFmts[b], W, H, 1u, 0u);
            vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, atts);
            vk_cmd_clear_att_t ca;
            bs_mem_zero(env.mem, &ca, sizeof(ca));
            ca.h.op = VK_CMD_CLEAR_ATT; ca.h.size = (uint16_t)sizeof(ca);
            ca.aspect_mask = 1u; ca.color_attachment = 0u; ca.layer_count = 1u;
            ca.rect_w = W; ca.rect_h = H;
            ca.rgba[1] = 1.0f; ca.rgba[3] = 1.0f;
            vk_cb_emit(&cb, &ca, (uint32_t)sizeof(ca));
            vk_cb_end_rp(&cb);
            env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
            vk_test_commit_sync(&env, 1u);
            combos++;
        }
    }

    uint8_t px[4] = { 0 };
    /* Verify the 36th combo (a=8 -> fmt 83? wait: check combo on RGBA8 slot 960 after wrap!) */
    uint8_t cbuf2[512];
    vk_cb_t cb2;
    vk_cb_init(&cb2, env.mem, cbuf2, (uint32_t)sizeof(cbuf2));
    vk_wire_dyn_att_t atts2[2];
    atts2[0] = vk_test_dyn_att(960u, 37u, W, H, 1u, 0u);
    atts2[1] = vk_test_dyn_att(968u, kFmts[8], W, H, 1u, 0u);
    vk_cb_begin_dyn(&cb2, W, H, 2u, 0u, 0u, atts2);
    vk_cmd_clear_att_t ca2;
    bs_mem_zero(env.mem, &ca2, sizeof(ca2));
    ca2.h.op = VK_CMD_CLEAR_ATT; ca2.h.size = (uint16_t)sizeof(ca2);
    ca2.aspect_mask = 1u; ca2.color_attachment = 0u; ca2.layer_count = 1u;
    ca2.rect_w = W; ca2.rect_h = H;
    ca2.rgba[0] = 0.0f; ca2.rgba[1] = 1.0f; ca2.rgba[2] = 0.0f; ca2.rgba[3] = 1.0f;
    vk_cb_emit(&cb2, &ca2, (uint32_t)sizeof(ca2));
    vk_cb_end_rp(&cb2);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb2.buf, cb2.len);
    vk_test_commit_sync(&env, 1u);

    int ok = vk_test_read_pixel(&env, 960u, W, H, 2u, 2u, px) &&
             px[0] < 15u && px[1] > 240u && px[2] < 15u;
    vk_test_env_destroy(&env);
    if (!ok) {
        fprintf(stderr, "[FAIL] R16_CLEAR_PSO_RING_OVERFLOW_GPU: combos=%u px=(%u,%u,%u)\n",
                combos, px[0], px[1], px[2]);
        return 1;
    }
    printf("[PASS] R16_CLEAR_PSO_RING_OVERFLOW_GPU: %u+1 distinct MRT clear PSOs wrapped 32-slot ring cleanly (px=%u,%u,%u)\n",
           combos, px[0], px[1], px[2]);
    return 0;
}

/* R17 (Slice 2.4 / CTS W1-E): Dynamic rendering & RenderPass with attachment 0 UNUSED
 * (tex_slot=0) and attachment 1 = 4x MSAA color attachment + VK_CMD_CLEAR_ATT on att 1
 * MUST resolve pass sample_count=4, skip attachment-less defaultRasterSampleCount=1,
 * and render/resolve cleanly under MTL_DEBUG_LAYER=1. */
static int test_r17_unused_att0_msaa_extra_att_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 65536u)) { vk_test_env_destroy(&env); return 1; }

    const uint32_t W = 16u, H = 16u;
    const uint32_t usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC |
                           VK_WIRE_IMG_USAGE_TRANSFER_DST;
    vk_create_img_pkt_t mp;
    bs_mem_zero(env.mem, &mp, sizeof(mp));
    mp.slot = 980u; mp.gen = 1u; mp.width = W; mp.height = H;
    mp.pixel_format = 37u /* RGBA8 */; mp.mip_levels = 1u; mp.array_layers = 1u;
    mp.image_type = 1u; mp.reserved = 4u /* 4x MSAA */; mp.vk_usage = usage;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMAGE, &mp, (uint32_t)sizeof(mp), NULL, 0u, NULL);
    vk_test_track_img(&env, 980u);
    vk_test_create_img(&env, 981u, W, H, 37u /* RGBA8 1x resolve dst */, usage);

    /* Sub-test 1: Dynamic rendering with att0 UNUSED, att1 = 4x MSAA + resolve -> CLEAR_ATT att1 GREEN. */
    uint8_t cbuf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts[2];
    bs_mem_zero(env.mem, atts, sizeof(atts));
    /* atts[0] intentionally all-zero (VK_ATTACHMENT_UNUSED / imageView == VK_NULL_HANDLE) */
    atts[1] = vk_test_dyn_att(980u, 37u, W, H, 1u /* CLEAR */, 0u /* STORE */);
    atts[1].sample_count = 4u;
    atts[1].resolve_slot = 981u;
    atts[1].resolve_gen  = 1u;
    atts[1].resolve_mode = 1u; /* VK_RESOLVE_MODE_AVERAGE_BIT */
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    bs_mem_copy(env.mem, atts[1].clear_u, sizeof(atts[1].clear_u), red, sizeof(red));
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, atts);

    vk_cmd_clear_att_t ca;
    bs_mem_zero(env.mem, &ca, sizeof(ca));
    ca.h.op = VK_CMD_CLEAR_ATT; ca.h.size = (uint16_t)sizeof(ca);
    ca.aspect_mask = 1u; ca.color_attachment = 1u; ca.layer_count = 1u;
    ca.rect_w = W; ca.rect_h = H;
    ca.rgba[1] = 1.0f; ca.rgba[3] = 1.0f; /* GREEN over att 1 */
    vk_cb_emit(&cb, &ca, (uint32_t)sizeof(ca));
    vk_cb_end_rp(&cb);

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t px_dyn[4] = { 0 };
    int ok_dyn = vk_test_read_pixel(&env, 981u, W, H, 4u, 4u, px_dyn) &&
                 px_dyn[0] < 15u && px_dyn[1] > 240u && px_dyn[2] < 15u;

    /* Sub-test 2: Host VkRenderPass with subpass color_atts[0] = -1 (UNUSED), color_atts[1] = 0 (4x MSAA)
     * -> CLEAR_ATT att1 BLUE, then explicit vkCmdResolveImage to 981u. */
    struct { vk_wire_rp_att_t a; vk_wire_rp_sub_t s; } rp_raw;
    bs_mem_zero(env.mem, &rp_raw, sizeof(rp_raw));
    rp_raw.a.mtl_fmt = 37u; rp_raw.a.load_op = 0u /* LOAD */; rp_raw.a.store_op = 0u /* STORE */;
    rp_raw.a.samples = 4u;
    rp_raw.s.color_count = 2u;
    for (uint32_t k = 0u; k < VK_WIRE_MAX_COLOR_ATTS; k++) {
        rp_raw.s.color_atts[k]   = -1;
        rp_raw.s.resolve_atts[k] = -1;
        rp_raw.s.input_atts[k]   = -1;
    }
    rp_raw.s.color_atts[1] = 0; /* att0 UNUSED, att1 -> rp att 0 (4x MSAA) */
    rp_raw.s.depth_att = -1; rp_raw.s.resolve_att = -1; rp_raw.s.depth_resolve_att = -1;
    vk_rp_ctrl_pkt_t rc;
    bs_mem_zero(env.mem, &rc, sizeof(rc));
    rc.op = VK_RP_CTRL_CREATE_RP; rc.id0 = 17u; rc.aux0 = 1u; rc.aux1 = 1u;
    rc.total_bytes     = (uint32_t)sizeof(rp_raw);
    rc.data_ref.offset = vk_test_uma_stage(&env, &rp_raw, (uint32_t)sizeof(rp_raw));
    rc.data_ref.length = (uint32_t)sizeof(rp_raw);
    env.vk->exec_op(env.vk->ctx, VK_KIND_RP_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);

    vk_wire_fb_att_t fba;
    bs_mem_zero(env.mem, &fba, sizeof(fba));
    fba.tex_slot = 980u; fba.tex_gen = 1u; fba.mtl_fmt = 37u;
    fba.width = (uint16_t)W; fba.height = (uint16_t)H; fba.sample_count = 4u;
    bs_mem_zero(env.mem, &rc, sizeof(rc));
    rc.op = VK_RP_CTRL_CREATE_FB; rc.id0 = 17u; rc.aux0 = 1u; rc.aux1 = 1u; rc.aux2 = W; rc.aux3 = H;
    rc.total_bytes     = (uint32_t)sizeof(fba);
    rc.data_ref.offset = vk_test_uma_stage(&env, &fba, (uint32_t)sizeof(fba));
    rc.data_ref.length = (uint32_t)sizeof(fba);
    env.vk->exec_op(env.vk->ctx, VK_KIND_RP_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);

    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cmd_begin_rp_host_t brp;
    bs_mem_zero(env.mem, &brp, sizeof(brp));
    brp.h.op = VK_CMD_BEGIN_RP_HOST; brp.h.size = (uint16_t)sizeof(brp);
    brp.rp_id = 17u; brp.fb_id = 17u; brp.area_w = W; brp.area_h = H;
    vk_cb_emit(&cb, &brp, (uint32_t)sizeof(brp));

    bs_mem_zero(env.mem, &ca, sizeof(ca));
    ca.h.op = VK_CMD_CLEAR_ATT; ca.h.size = (uint16_t)sizeof(ca);
    ca.aspect_mask = 1u; ca.color_attachment = 1u; ca.layer_count = 1u;
    ca.rect_w = W; ca.rect_h = H;
    ca.rgba[2] = 1.0f; ca.rgba[3] = 1.0f; /* BLUE over att 1 */
    vk_cb_emit(&cb, &ca, (uint32_t)sizeof(ca));
    vk_cb_end_rp(&cb);

    vk_cmd_resolve_img_t res;
    bs_mem_zero(env.mem, &res, sizeof(res));
    res.h.op = VK_CMD_RESOLVE_IMG; res.h.size = (uint16_t)sizeof(res);
    res.src_slot = 980u; res.src_gen = 1u; res.dst_slot = 981u; res.dst_gen = 1u;
    res.src_layer_count = 1u; res.dst_layer_count = 1u;
    res.ext_w = W; res.ext_h = H; res.ext_d = 1u;
    vk_cb_emit(&cb, &res, (uint32_t)sizeof(res));

    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t px_rp[4] = { 0 };
    int ok_rp = vk_test_read_pixel(&env, 981u, W, H, 4u, 4u, px_rp) &&
                px_rp[0] < 15u && px_rp[1] < 15u && px_rp[2] > 240u;
    vk_test_env_destroy(&env);

    if (!ok_dyn || !ok_rp) {
        fprintf(stderr, "[FAIL] R17_UNUSED_ATT0_MSAA_EXTRA_ATT_GPU: dyn=(%u,%u,%u) rp=(%u,%u,%u)\n",
                px_dyn[0], px_dyn[1], px_dyn[2], px_rp[0], px_rp[1], px_rp[2]);
        return 1;
    }
    printf("[PASS] R17_UNUSED_ATT0_MSAA_EXTRA_ATT_GPU: att0=UNUSED + att1=4xMSAA dyn=(%u,%u,%u) rp=(%u,%u,%u)\n",
           px_dyn[0], px_dyn[1], px_dyn[2], px_rp[0], px_rp[1], px_rp[2]);
    return 0;
}

/* R18: P3b-swapped image destroy after GPU idle keeps textures resident for unswap blit. */
static int test_r18_p3b_swap_destroy_after_idle_no_fault_gpu(void) {
    setenv("BS_CORE_COMMIT_FEEDBACK", "1", 1);
    vk_test_env_t env;
    int booted = vk_test_env_boot(&env, RG_UMA_POOL_BYTES);
    unsetenv("BS_CORE_COMMIT_FEEDBACK");
    if (!booted) { vk_test_env_destroy(&env); return 1; }

    const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    for (uint32_t s = 985u; s <= 989u; s++) vk_test_create_img(&env, s, RG_RT_DIM, RG_RT_DIM, RG_VK_FMT_BGRA8, RG_RT_USAGE);
    bs_forge_flush_async(env.forge);
    uint32_t pa0 = vk_test_resolved_slot(&env, 985u), pc0 = vk_test_resolved_slot(&env, 988u);
    uint8_t buf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 985u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, red); vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 985u, 986u, RG_RT_DIM, RG_RT_DIM);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    int swap_a = (vk_test_resolved_slot(&env, 986u) == pa0);
    vk_destroy_res_pkt_t dr;
    bs_mem_zero(env.mem, &dr, sizeof(dr));
    dr.slot_kind = BS_CORE_SLOT_TEXTURE; dr.slot = 985u; dr.gen = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_DESTROY_RES, &dr, (uint32_t)sizeof(dr), NULL, 0u, NULL);
    vk_test_commit_sync(&env, 1u);
    uint8_t px_p[4] = { 0 }, px_n[4] = { 0 };
    int ok_p = swap_a && vk_test_read_pixel(&env, 986u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px_p) &&
               px_p[2] == 255u && px_p[1] == 0u && px_p[0] == 0u;
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 988u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, green); vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 988u, 989u, RG_RT_DIM, RG_RT_DIM);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    int swap_b = (vk_test_resolved_slot(&env, 989u) == pc0);
    dr.slot = 988u; env.vk->exec_op(env.vk->ctx, VK_KIND_DESTROY_RES, &dr, (uint32_t)sizeof(dr), NULL, 0u, NULL);
    dr.slot = 989u; env.vk->exec_op(env.vk->ctx, VK_KIND_DESTROY_RES, &dr, (uint32_t)sizeof(dr), NULL, 0u, NULL);
    vk_cb_init(&cb, env.mem, buf, (uint32_t)sizeof(buf));
    vk_cb_begin_dyn_clear(&cb, 987u, RG_VK_FMT_BGRA8, RG_RT_DIM, RG_RT_DIM, blue); vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    int ok_n = swap_b && vk_test_read_pixel(&env, 987u, RG_RT_DIM, RG_RT_DIM, 32u, 32u, px_n) &&
               px_n[0] == 255u && px_n[1] == 0u && px_n[2] == 0u;
    bs_nibbler_flush(env.nib);
    uint32_t hard_faults = env.nib_hard_faults;
    vk_test_env_destroy(&env);
    if (!ok_p || !ok_n || hard_faults != 0u) {
        fprintf(stderr, "[FAIL] R18_P3B_SWAP_DESTROY_AFTER_IDLE: sa=%d p=(%u,%u,%u) sb=%d n=(%u,%u,%u) hf=%u\n",
                swap_a, px_p[0], px_p[1], px_p[2], swap_b, px_n[0], px_n[1], px_n[2], hard_faults);
        return 1;
    }
    printf("[PASS] R18_P3B_SWAP_DESTROY_AFTER_IDLE: unswap blit preserved partner + next submit 0 GPU faults\n");
    return 0;
}

int main(void) {
    int fails = 0;
    fails += test_r1_update_buf_staging_not_reused_before_gpu();
    fails += test_r1_query_copy_staging_not_reused_before_gpu();
    fails += test_r1_pipelined_commits_update_buf();
    fails += test_r2_parallel_pass_honors_p3b_swap();
    fails += test_r3_bindless_honors_p3b_swap_gpu();
    fails += test_r4_pipelined_desc_ring_wrap_gpu();
    fails += test_r5_tier2_bc1_subview_gpu();
    fails += test_r6_rg_alias_barrier_and_unattached_clear_gpu();
    fails += test_r7_img_barrier_render_comp_exec_dep_and_view_alias_gpu();
    fails += test_r8_partially_bound_no_bindless_clobber_gpu();
    fails += test_r9_cube_view_rgb9e5_write_and_3d_clamp_gpu();
    fails += test_r10_directair_draw_id_icb_no_disc_ts_gpu();
    fails += test_r11_diag_frame_inspect_and_spv_dump_gpu();
    fails += test_r12_shader_reject_mutable_ext_and_bindless_clobber_gpu();
    fails += test_r13_mutable_promote_preserves_uploaded_pixels_gpu();
    fails += test_r14_unified_blacksmith_capture_gpu();
    fails += test_r15_clear_att_neg_rect_and_blit_linear_gpu();
    fails += test_r16_clear_pso_ring_overflow_gpu();
    fails += test_r17_unused_att0_msaa_extra_att_gpu();
    fails += test_r18_p3b_swap_destroy_after_idle_no_fault_gpu();
    if (fails == 0) printf("TEST_VK_RG_REGRESS_GPU: ALL PASSED\n");
    else fprintf(stderr, "TEST_VK_RG_REGRESS_GPU: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
