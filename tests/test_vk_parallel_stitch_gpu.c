/*
 * Blacksmith/patrons/vk.patron/tests/test_vk_parallel_stitch_gpu.c
 * Standalone SDK real Metal 4 GPU regression suite for Kind 4:
 *   - Parallel CB Metal 4 Suspending/Resuming render-pass stitching
 *   - Intermixed non-render copy CB safety (Rules 2-5)
 *   - Unified same-CB deferred pass coalescing via Anvil plan_pass_fusion
 *
 * 100% public SDK APIs (vk_test_harness.h + bs_forge_frame_contract.h),
 * zero private headers, zero mutable globals, MTL_DEBUG_LAYER=1 + BS_CORE_STRICT=1 clean.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_frame_contract.h"

#include <stdio.h>

#define PS_UMA_BYTES    (4u * 1024u * 1024u)
#define PS_FMT_RGBA8    37u /* VK_FORMAT_R8G8B8A8_UNORM */
#define PS_RT_USAGE     (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                         VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)
#define PS_STITCH_NONE  0u
#define PS_STITCH_SUSP  2u  /* VK_RENDERING_SUSPENDING_BIT in br.reserved */
#define PS_STITCH_RES   4u  /* VK_RENDERING_RESUMING_BIT   in br.reserved */
#define PS_STITCH_BOTH  6u  /* RESUMING | SUSPENDING       in br.reserved */

/* spirv-val (--target-env vulkan1.3) verified 1-RT solid Magenta (1,0,1,1) FS */
static const uint32_t kPsFsMagentaSpv[86] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
    0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00030005u, 0x00000009u, 0x0000306fu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00020013u,
    0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
    0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu,
    0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u, 0x0004002bu,
    0x00000006u, 0x0000000bu, 0x00000000u, 0x0007002cu, 0x00000007u, 0x0000000cu, 0x0000000au, 0x0000000bu,
    0x0000000au, 0x0000000au, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
    0x00000005u, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x000100fdu, 0x00010038u,
};

static uint64_t ps_passes_opened(const vk_test_env_t *e) {
    bs_core_stats_t st;
    bs_mem_zero(e->mem, &st, sizeof(st));
    bs_core_get_stats(e->core, &st);
    return st.passes_opened;
}

static uint64_t ps_nib_counter(const vk_test_env_t *e, const char *dom, const char *name) {
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, dom, name, &cs);
    return cs.total;
}

static int ps_px_eq(const uint8_t px[4], uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return (px[0] >= (r > 5u ? r - 5u : 0u) && px[0] <= (r < 250u ? r + 5u : 255u) &&
            px[1] >= (g > 5u ? g - 5u : 0u) && px[1] <= (g < 250u ? g + 5u : 255u) &&
            px[2] >= (b > 5u ? b - 5u : 0u) && px[2] <= (b < 250u ? b + 5u : 255u) &&
            px[3] >= (a > 5u ? a - 5u : 0u) && px[3] <= (a < 250u ? a + 5u : 255u));
}

static void ps_cb_begin_dyn_stitch(vk_cb_t *cb, uint32_t tex_slot, uint32_t vk_fmt,
                                   uint32_t w, uint32_t h, uint32_t load_op, uint32_t store_op,
                                   const float clear_rgba[4], uint8_t stitch_reserved) {
    vk_cmd_begin_rendering_host_t br;
    bs_mem_zero(cb->mem, &br, sizeof(br));
    br.h.op        = VK_CMD_BEGIN_RENDERING_HOST;
    br.h.size      = (uint32_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
    br.area_w      = w;
    br.area_h      = h;
    br.layer_count = 1u;
    br.color_count = 1u;
    br.reserved    = stitch_reserved;
    vk_wire_dyn_att_t att = vk_test_dyn_att(tex_slot, vk_fmt, w, h, load_op, store_op);
    if (clear_rgba) {
        bs_mem_copy(cb->mem, att.clear_u, sizeof(att.clear_u), clear_rgba, 16u);
    }
    vk_cb_emit(cb, &br, (uint32_t)sizeof(br));
    vk_cb_emit(cb, &att, (uint32_t)sizeof(att));
}

/* K4a: 2-CB parallel Suspending -> Resuming stitched render pass.
 * Both CBs supply identical VkRenderingInfo (clear Red, store); Metal 4 clears once
 * on CB0 and stores once after CB1 while preserving both half-screen draws in Tile SRAM. */
static int test_k4a_parallel_2cb_suspend_resume_gpu(vk_test_env_t *e,
                                                    p_vk_rec_ctx_t *rec0,
                                                    p_vk_rec_ctx_t *rec1) {
    const uint32_t W = 24u, H = 16u, RT = 10u;
    const float kRed[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_test_create_img(e, RT, W, H, PS_FMT_RGBA8, PS_RT_USAGE);

    uint8_t b0[512], b1[512];
    vk_cb_t cb0, cb1;
    vk_cb_init(&cb0, e->mem, b0, (uint32_t)sizeof(b0));
    ps_cb_begin_dyn_stitch(&cb0, RT, PS_FMT_RGBA8, W, H, 1u /* CLEAR */, 0u /* STORE */, kRed, PS_STITCH_SUSP);
    vk_cb_set_vp(&cb0, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb0, 0, 0, 12u, H);
    vk_cb_bind_pipe(&cb0, 1u /* Green */, 0u);
    vk_cb_draw(&cb0, 3u, 1u);
    vk_cb_end_rp(&cb0);

    vk_cb_init(&cb1, e->mem, b1, (uint32_t)sizeof(b1));
    ps_cb_begin_dyn_stitch(&cb1, RT, PS_FMT_RGBA8, W, H, 1u /* CLEAR */, 0u /* STORE */, kRed, PS_STITCH_RES);
    vk_cb_set_vp(&cb1, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb1, 12, 0, 12u, H);
    vk_cb_bind_pipe(&cb1, 2u /* Magenta */, 0u);
    vk_cb_draw(&cb1, 3u, 1u);
    vk_cb_end_rp(&cb1);

    p_vk_rec_ctx_t *recs[2] = { rec0, rec1 };
    int rc0 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec0, cb0.buf, cb0.len);
    int rc1 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec1, cb1.buf, cb1.len);
    int rcc = e->vk->commit_parallel(e->vk->ctx, recs, 2u, ++e->frame_n);
    vk_test_wait_idle(e->core, 5000u);
    bs_nibbler_flush(e->nib);

    uint8_t px_l[4] = { 0 }, px_r[4] = { 0 };
    int ok = (rc0 == BS_FORGE_OK && rc1 == BS_FORGE_OK && rcc == BS_FORGE_OK) &&
             vk_test_read_pixel(e, RT, W, H, 6u, 8u, px_l) &&
             vk_test_read_pixel(e, RT, W, H, 18u, 8u, px_r) &&
             ps_px_eq(px_l, 0u, 255u, 0u, 255u) &&
             ps_px_eq(px_r, 255u, 0u, 255u, 255u);
    if (!ok) {
        fprintf(stderr, "[FAIL] K4a_2CB_SUSPEND_RESUME: rc=(%d,%d,%d) L=(%u,%u,%u,%u) R=(%u,%u,%u,%u)\n",
                rc0, rc1, rcc, px_l[0], px_l[1], px_l[2], px_l[3],
                px_r[0], px_r[1], px_r[2], px_r[3]);
        return 1;
    }
    printf("[PASS] K4a_2CB_SUSPEND_RESUME: L=(%u,%u,%u,%u) R=(%u,%u,%u,%u)\n",
           px_l[0], px_l[1], px_l[2], px_l[3], px_r[0], px_r[1], px_r[2], px_r[3]);
    return 0;
}

/* K4b: 3-CB parallel Suspending -> Resuming|Suspending -> Resuming (0-draw final store).
 * Exercises both draw-bearing (CB0, CB1) and 0-draw final RESUMING (CB2) through the single
 * canonical pass builder, preserving the cleared center band (Red), left (Green), and right (Magenta). */
static int test_k4b_parallel_3cb_chain_gpu(vk_test_env_t *e,
                                           p_vk_rec_ctx_t *rec0,
                                           p_vk_rec_ctx_t *rec1,
                                           p_vk_rec_ctx_t *rec2) {
    const uint32_t W = 36u, H = 16u, RT = 11u;
    const float kRed[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_test_create_img(e, RT, W, H, PS_FMT_RGBA8, PS_RT_USAGE);

    uint8_t b0[512], b1[512], b2[512];
    vk_cb_t cb0, cb1, cb2;
    vk_cb_init(&cb0, e->mem, b0, (uint32_t)sizeof(b0));
    ps_cb_begin_dyn_stitch(&cb0, RT, PS_FMT_RGBA8, W, H, 1u, 0u, kRed, PS_STITCH_SUSP);
    vk_cb_set_vp(&cb0, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb0, 0, 0, 12u, H);
    vk_cb_bind_pipe(&cb0, 1u /* Green */, 0u);
    vk_cb_draw(&cb0, 3u, 1u);
    vk_cb_end_rp(&cb0);

    vk_cb_init(&cb1, e->mem, b1, (uint32_t)sizeof(b1));
    ps_cb_begin_dyn_stitch(&cb1, RT, PS_FMT_RGBA8, W, H, 1u, 0u, kRed, PS_STITCH_BOTH);
    vk_cb_set_vp(&cb1, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb1, 24, 0, 12u, H);
    vk_cb_bind_pipe(&cb1, 2u /* Magenta */, 0u);
    vk_cb_draw(&cb1, 3u, 1u);
    vk_cb_end_rp(&cb1);

    /* CB2: 0-draw final RESUMING pass executing the chain store action */
    vk_cb_init(&cb2, e->mem, b2, (uint32_t)sizeof(b2));
    ps_cb_begin_dyn_stitch(&cb2, RT, PS_FMT_RGBA8, W, H, 1u, 0u, kRed, PS_STITCH_RES);
    vk_cb_end_rp(&cb2);

    p_vk_rec_ctx_t *recs[3] = { rec0, rec1, rec2 };
    int rc0 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec0, cb0.buf, cb0.len);
    int rc1 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec1, cb1.buf, cb1.len);
    int rc2 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec2, cb2.buf, cb2.len);
    int rcc = e->vk->commit_parallel(e->vk->ctx, recs, 3u, ++e->frame_n);
    vk_test_wait_idle(e->core, 5000u);
    bs_nibbler_flush(e->nib);

    uint8_t px_l[4] = { 0 }, px_m[4] = { 0 }, px_r[4] = { 0 };
    int ok = (rc0 == BS_FORGE_OK && rc1 == BS_FORGE_OK && rc2 == BS_FORGE_OK && rcc == BS_FORGE_OK) &&
             vk_test_read_pixel(e, RT, W, H, 6u, 8u, px_l) &&
             vk_test_read_pixel(e, RT, W, H, 18u, 8u, px_m) &&
             vk_test_read_pixel(e, RT, W, H, 30u, 8u, px_r) &&
             ps_px_eq(px_l, 0u, 255u, 0u, 255u) &&
             ps_px_eq(px_m, 255u, 0u, 0u, 255u) &&
             ps_px_eq(px_r, 255u, 0u, 255u, 255u);
    if (!ok) {
        fprintf(stderr, "[FAIL] K4b_3CB_CHAIN: rc=(%d,%d,%d,%d) L=(%u,%u,%u) M=(%u,%u,%u) R=(%u,%u,%u)\n",
                rc0, rc1, rc2, rcc, px_l[0], px_l[1], px_l[2],
                px_m[0], px_m[1], px_m[2], px_r[0], px_r[1], px_r[2]);
        return 1;
    }
    printf("[PASS] K4b_3CB_CHAIN: L=(%u,%u,%u) M=(%u,%u,%u) R=(%u,%u,%u)\n",
           px_l[0], px_l[1], px_l[2], px_m[0], px_m[1], px_m[2], px_r[0], px_r[1], px_r[2]);
    return 0;
}

/* K4c: Intermixed non-render copy CB between two parallel render CBs.
 * Must keep passes unstitched, execute copy CB cleanly, and preserve both render halves. */
static int test_k4c_parallel_intermixed_copy_gpu(vk_test_env_t *e,
                                                 p_vk_rec_ctx_t *rec0,
                                                 p_vk_rec_ctx_t *rec1,
                                                 p_vk_rec_ctx_t *rec2) {
    const uint32_t W = 24u, H = 16u, RT = 12u;
    const uint32_t BUF_SRC = 20u, BUF_DST = 21u;
    const float kRed[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_test_create_img(e, RT, W, H, PS_FMT_RGBA8, PS_RT_USAGE);
    vk_test_create_buf(e, 20u, BUF_SRC, 64u);
    vk_test_create_buf(e, 21u, BUF_DST, 64u);

    uint32_t *sp = (uint32_t *)e->vk->map_buffer_uma(e->vk->ctx, BUF_SRC, NULL);
    uint32_t *dp = (uint32_t *)e->vk->map_buffer_uma(e->vk->ctx, BUF_DST, NULL);
    if (!sp || !dp) {
        fprintf(stderr, "[FAIL] K4c_INTERMIXED_COPY: UMA map failed\n");
        return 1;
    }
    for (uint32_t i = 0u; i < 16u; i++) {
        sp[i] = 0xCAFE0000u | i;
        dp[i] = 0u;
    }

    uint8_t b0[512], b1[256], b2[512];
    vk_cb_t cb0, cb1, cb2;
    vk_cb_init(&cb0, e->mem, b0, (uint32_t)sizeof(b0));
    ps_cb_begin_dyn_stitch(&cb0, RT, PS_FMT_RGBA8, W, H, 1u /* CLEAR */, 0u /* STORE */, kRed, PS_STITCH_NONE);
    vk_cb_set_vp(&cb0, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb0, 0, 0, 12u, H);
    vk_cb_bind_pipe(&cb0, 1u /* Green */, 0u);
    vk_cb_draw(&cb0, 3u, 1u);
    vk_cb_end_rp(&cb0);

    vk_cb_init(&cb1, e->mem, b1, (uint32_t)sizeof(b1));
    vk_cb_copy_buf(&cb1, BUF_SRC, BUF_DST, 0u, 0u, 64u);

    vk_cb_init(&cb2, e->mem, b2, (uint32_t)sizeof(b2));
    ps_cb_begin_dyn_stitch(&cb2, RT, PS_FMT_RGBA8, W, H, 0u /* LOAD */, 0u /* STORE */, NULL, PS_STITCH_NONE);
    vk_cb_set_vp(&cb2, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb2, 12, 0, 12u, H);
    vk_cb_bind_pipe(&cb2, 2u /* Magenta */, 0u);
    vk_cb_draw(&cb2, 3u, 1u);
    vk_cb_end_rp(&cb2);

    p_vk_rec_ctx_t *recs[3] = { rec0, rec1, rec2 };
    int rc0 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec0, cb0.buf, cb0.len);
    int rc1 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec1, cb1.buf, cb1.len);
    int rc2 = e->vk->exec_cmdbuf_parallel(e->vk->ctx, rec2, cb2.buf, cb2.len);
    int rcc = e->vk->commit_parallel(e->vk->ctx, recs, 3u, ++e->frame_n);
    vk_test_wait_idle(e->core, 5000u);
    bs_nibbler_flush(e->nib);

    uint8_t px_l[4] = { 0 }, px_r[4] = { 0 };
    int buf_ok = (dp[0] == 0xCAFE0000u && dp[15] == 0xCAFE000Fu);
    int ok = (rc0 == BS_FORGE_OK && rc1 == BS_FORGE_OK && rc2 == BS_FORGE_OK && rcc == BS_FORGE_OK) &&
             buf_ok &&
             vk_test_read_pixel(e, RT, W, H, 6u, 8u, px_l) &&
             vk_test_read_pixel(e, RT, W, H, 18u, 8u, px_r) &&
             ps_px_eq(px_l, 0u, 255u, 0u, 255u) &&
             ps_px_eq(px_r, 255u, 0u, 255u, 255u);
    if (!ok) {
        fprintf(stderr, "[FAIL] K4c_INTERMIXED_COPY: rc=(%d,%d,%d,%d) dp=(0x%x,0x%x) L=(%u,%u,%u) R=(%u,%u,%u)\n",
                rc0, rc1, rc2, rcc, dp[0], dp[15], px_l[0], px_l[1], px_l[2], px_r[0], px_r[1], px_r[2]);
        return 1;
    }
    printf("[PASS] K4c_INTERMIXED_COPY: dp[0]=0x%x L=(%u,%u,%u) R=(%u,%u,%u)\n",
           dp[0], px_l[0], px_l[1], px_l[2], px_r[0], px_r[1], px_r[2]);
    return 0;
}

/* K4d: Same-CB deferred pass coalescing routed through Anvil plan_pass_fusion.
 * Back-to-back compatible dynamic rendering passes must collapse into 1 Metal pass. */
static int test_k4d_same_cb_anvil_coalesce_gpu(vk_test_env_t *e) {
    const uint32_t W = 24u, H = 16u, RT = 13u;
    const float kRed[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_test_create_img(e, RT, W, H, PS_FMT_RGBA8, PS_RT_USAGE);

    uint64_t p0    = ps_passes_opened(e);
    uint64_t coal0 = ps_nib_counter(e, "subsys.vk", "pass_coal_ok");

    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    ps_cb_begin_dyn_stitch(&cb, RT, PS_FMT_RGBA8, W, H, 1u /* CLEAR */, 0u /* STORE */, kRed, PS_STITCH_NONE);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb, 0, 0, 12u, H);
    vk_cb_bind_pipe(&cb, 1u /* Green */, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    ps_cb_begin_dyn_stitch(&cb, RT, PS_FMT_RGBA8, W, H, 0u /* LOAD */, 0u /* STORE */, NULL, PS_STITCH_NONE);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, W, H);
    vk_cb_set_sc(&cb, 12, 0, 12u, H);
    vk_cb_bind_pipe(&cb, 2u /* Magenta */, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);
    bs_nibbler_flush(e->nib);

    uint64_t dp    = ps_passes_opened(e) - p0;
    uint64_t dcoal = ps_nib_counter(e, "subsys.vk", "pass_coal_ok") - coal0;

    uint8_t px_l[4] = { 0 }, px_r[4] = { 0 };
    int ok = (dp == 1ull && dcoal >= 1ull) &&
             vk_test_read_pixel(e, RT, W, H, 6u, 8u, px_l) &&
             vk_test_read_pixel(e, RT, W, H, 18u, 8u, px_r) &&
             ps_px_eq(px_l, 0u, 255u, 0u, 255u) &&
             ps_px_eq(px_r, 255u, 0u, 255u, 255u);
    if (!ok) {
        fprintf(stderr, "[FAIL] K4d_SAME_CB_COALESCE: dp=%llu dcoal=%llu L=(%u,%u,%u) R=(%u,%u,%u)\n",
                (unsigned long long)dp, (unsigned long long)dcoal,
                px_l[0], px_l[1], px_l[2], px_r[0], px_r[1], px_r[2]);
        return 1;
    }
    printf("[PASS] K4d_SAME_CB_COALESCE: 2 passes -> %llu Metal pass (pass_coal_ok=%llu) L=(%u,%u,%u) R=(%u,%u,%u)\n",
           (unsigned long long)dp, (unsigned long long)dcoal,
           px_l[0], px_l[1], px_l[2], px_r[0], px_r[1], px_r[2]);
    return 0;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, PS_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] test_vk_parallel_stitch_gpu: env boot failed\n");
        return 1;
    }
    const bs_forge_frame_stream_stitch_v1_t *ss = bs_forge_frame_get_stream_stitch_v1();
    if (!ss || ss->abi_version != BS_FORGE_FRAME_STREAM_STITCH_ABI_V1 ||
        !ss->plan_parallel_stitch || !ss->merge_streams_parallel || !ss->get_stitch_stats) {
        fprintf(stderr, "[FAIL] test_vk_parallel_stitch_gpu: stream_stitch doorway unavailable\n");
        vk_test_env_destroy(&env);
        return 1;
    }

    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv,   (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 3u, kPsFsMagentaSpv,   (uint32_t)(sizeof(kPsFsMagentaSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, PS_FMT_RGBA8, 36u, 16u);
    vk_test_create_gfx_pso(&env, 2u, 0u, 1u, 3u, PS_FMT_RGBA8, 36u, 16u);
    vk_test_flush_pipelines(&env);

    p_vk_rec_ctx_t *rec0 = env.vk->rec_ctx_create(env.vk->ctx);
    p_vk_rec_ctx_t *rec1 = env.vk->rec_ctx_create(env.vk->ctx);
    p_vk_rec_ctx_t *rec2 = env.vk->rec_ctx_create(env.vk->ctx);
    int fails = 0;
    if (!rec0 || !rec1 || !rec2) {
        fprintf(stderr, "[FAIL] test_vk_parallel_stitch_gpu: rec_ctx_create failed\n");
        fails++;
    } else {
        fails += test_k4a_parallel_2cb_suspend_resume_gpu(&env, rec0, rec1);
        fails += test_k4b_parallel_3cb_chain_gpu(&env, rec0, rec1, rec2);
        fails += test_k4c_parallel_intermixed_copy_gpu(&env, rec0, rec1, rec2);
        fails += test_k4d_same_cb_anvil_coalesce_gpu(&env);
    }

    if (rec2) env.vk->rec_ctx_destroy(env.vk->ctx, rec2);
    if (rec1) env.vk->rec_ctx_destroy(env.vk->ctx, rec1);
    if (rec0) env.vk->rec_ctx_destroy(env.vk->ctx, rec0);

    vk_test_env_destroy(&env);
    if (env.nib_hard_faults > 0u || env.nib_empty_passes > 0u || env.nib_teardown_leaks > 0u) {
        fprintf(stderr, "[FAIL] test_vk_parallel_stitch_gpu: faults=%u empty=%u leaks=%u (%s %s)\n",
                env.nib_hard_faults, env.nib_empty_passes, env.nib_teardown_leaks,
                env.nib_first_reason, env.nib_first_op);
        fails++;
    }
    printf("test_vk_parallel_stitch_gpu: %s (fails=%d)\n", fails ? "FAIL" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
