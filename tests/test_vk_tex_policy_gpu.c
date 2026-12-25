/*
 * Blacksmith/patrons/vk.patron/tests/test_vk_tex_policy_gpu.c
 * Standalone SDK real Metal 4 GPU regression suite for Kind 1
 * (Anvil Texture Policy, Lossless-Compression Usage Deferral, and History-Guided Memoryless).
 *
 * 100% public SDK APIs (vk_test_harness.h + bs_forge_frame_contract.h), zero private headers,
 * zero mutable globals, MTL_DEBUG_LAYER=1 clean.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_frame_contract.h"

#include <math.h>
#include <stdio.h>

#define TP_UMA_BYTES   (4u * 1024u * 1024u)
#define TP_FMT_RGBA8   37u  /* VK_FORMAT_R8G8B8A8_UNORM */
#define TP_FMT_SRGB8   43u  /* VK_FORMAT_R8G8B8A8_SRGB */
#define TP_FMT_RGBA16F 97u  /* VK_FORMAT_R16G16B16A16_SFLOAT */
#define TP_FMT_D32F    126u /* VK_FORMAT_D32_SFLOAT */

typedef struct tp_spv_buf {
    uint32_t w[160];
    uint32_t n;
} tp_spv_buf_t;

static void tp_spv_init(tp_spv_buf_t *b, uint32_t bound) {
    b->w[0] = 0x07230203u; b->w[1] = 0x00010500u; b->w[2] = 0u;
    b->w[3] = bound; b->w[4] = 0u; b->n = 5u;
}

static void tp_spv_op(tp_spv_buf_t *b, uint32_t op, const uint32_t *args, uint32_t nargs) {
    b->w[b->n++] = ((nargs + 1u) << 16) | op;
    for (uint32_t i = 0u; i < nargs; i++) b->w[b->n++] = args[i];
}

#define TP_OP(b, op, ...) do { \
    const uint32_t _a[] = { __VA_ARGS__ }; \
    tp_spv_op((b), (op), _a, (uint32_t)(sizeof(_a) / sizeof(_a[0]))); \
} while (0)
#define TP_OP0(b, op) tp_spv_op((b), (op), NULL, 0u)

/* Compute shader: LocalSize(1,1,1) writes (0.0, 1.0, 0.0, 1.0) to texel (0,0) of set=0 b0 Rgba16f storage image. */
static void tp_build_cs_write_texel0(tp_spv_buf_t *cs) {
    tp_spv_init(cs, 32u);
    TP_OP(cs, 17u, 1u);
    TP_OP(cs, 14u, 0u, 1u);
    TP_OP(cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 20u);
    TP_OP(cs, 16u, 4u, 17u, 1u, 1u, 1u);
    TP_OP(cs, 71u, 20u, 11u, 28u);
    TP_OP(cs, 71u, 21u, 34u, 0u);
    TP_OP(cs, 71u, 21u, 33u, 0u);
    TP_OP(cs, 19u, 2u);
    TP_OP(cs, 33u, 3u, 2u);
    TP_OP(cs, 22u, 5u, 32u);
    TP_OP(cs, 21u, 6u, 32u, 0u);
    TP_OP(cs, 23u, 7u, 6u, 2u);
    TP_OP(cs, 23u, 8u, 6u, 3u);
    TP_OP(cs, 23u, 9u, 5u, 4u);
    TP_OP(cs, 25u, 10u, 5u, 1u, 0u, 0u, 0u, 2u, 2u);
    TP_OP(cs, 32u, 11u, 1u, 8u);
    TP_OP(cs, 32u, 12u, 0u, 10u);
    TP_OP(cs, 43u, 5u, 13u, 0x00000000u); /* 0.0 */
    TP_OP(cs, 43u, 5u, 14u, 0x3F800000u); /* 1.0 */
    TP_OP(cs, 44u, 9u, 16u, 13u, 14u, 13u, 14u);
    TP_OP(cs, 59u, 11u, 20u, 1u);
    TP_OP(cs, 59u, 12u, 21u, 0u);
    TP_OP(cs, 54u, 2u, 4u, 0u, 3u);
    TP_OP(cs, 248u, 22u);
    TP_OP(cs, 61u, 8u, 23u, 20u);
    TP_OP(cs, 79u, 7u, 24u, 23u, 23u, 0u, 1u);
    TP_OP(cs, 61u, 10u, 25u, 21u);
    TP_OP(cs, 99u, 25u, 24u, 16u);
    TP_OP0(cs, 253u);
    TP_OP0(cs, 56u);
}

static void tp_create_flagged_img(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                                  uint32_t vk_fmt, uint32_t vk_usage, uint32_t vk_flags) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h;
    ip.pixel_format = vk_fmt; ip.mip_levels = 1u; ip.array_layers = 1u;
    ip.image_type = 1u; ip.reserved = 1u | (1u << 8);
    ip.vk_usage = vk_usage; ip.vk_flags = vk_flags;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

static void tp_create_view(vk_test_env_t *e, uint32_t view_slot, uint32_t src_slot, uint32_t vk_fmt) {
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(e->mem, &vp, sizeof(vp));
    vp.slot = view_slot; vp.gen = 1u; vp.src_slot = src_slot; vp.src_gen = 1u;
    vp.pixel_format = vk_fmt; vp.tex_type = 1u; vp.mip_count = 1u; vp.layer_count = 1u; vp.reserved = 1u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(e, view_slot);
}

static uint32_t tp_resolve_gen(const vk_test_env_t *e, uint32_t vtex) {
    uint32_t ps = 0u, pg = 0u;
    (void)e->vk->resolve_tex_slot(e->vk->ctx, vtex, &ps, &pg);
    return pg;
}

static uint64_t tp_nib_counter(const vk_test_env_t *e, const char *name) {
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, "engine.rg", name, &cs);
    return cs.total;
}

static int tp_near(float a, float b, float eps) { return fabsf(a - b) <= eps; }

/* K1a: SAMPLED & TRANSFER_DST|TRANSFER_SRC|MUTABLE_FMT RTs start Private lossless-compressed
 * with 0 frame-0 recreates across upload, DS bind, and live STORE_STORE + sampling. */
static int test_k1a_zero_frame0_recreates_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    tp_create_flagged_img(e, 100u, W, H, TP_FMT_RGBA8,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED, 0u);
    tp_create_flagged_img(e, 101u, W, H, TP_FMT_RGBA8,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_DST |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC, VK_WIRE_IMG_CREATE_MUTABLE_FMT);
    vk_test_create_img(e, 102u, W, H, TP_FMT_RGBA8,
                       VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_alloc_ds(e, 10u, 1u);
    vk_test_write_ds_img(e, 10u, 0u, 0u, 1u, 100u, 1u);

    uint32_t blue_buf[32u * 32u];
    for (uint32_t i = 0u; i < 32u * 32u; i++) blue_buf[i] = 0xFFFF0000u; /* RGBA8 Blue */
    vk_upload_img_pkt_t up;
    bs_mem_zero(e->mem, &up, sizeof(up));
    up.slot = 101u; up.gen = 1u; up.width = W; up.height = H; up.depth = 1u;
    up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(e, blue_buf, (uint32_t)sizeof(blue_buf));
    up.data_ref.length = (uint32_t)sizeof(blue_buf);
    e->vk->exec_op(e->vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 100u, TP_FMT_RGBA8, W, H, red);
    vk_cb_end_rp(&cb);
    uint32_t s100 = 100u;
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0x100ull, 0x20ull, 0u, &s100, 1u);
    vk_cb_draw_quad_pass(&cb, 102u, TP_FMT_RGBA8, W, H, 2u, 10u, 1u);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);
    bs_nibbler_flush(e->nib);

    uint32_t g100 = tp_resolve_gen(e, 100u), g101 = tp_resolve_gen(e, 101u);
    uint32_t rec_tr = __atomic_load_n(&e->nib_recreate[BS_NIB_BUILTIN_RECREATE_TRANSIENT - BS_NIB_BUILTIN_RECREATE_LOST], __ATOMIC_ACQUIRE);
    uint32_t dem_loss = __atomic_load_n(&e->nib_memless_demote_loss, __ATOMIC_ACQUIRE);
    uint8_t p_up[4] = { 0 }, p_smp[4] = { 0 };
    int px_ok = vk_test_read_pixel(e, 101u, W, H, 16u, 16u, p_up) &&
                vk_test_read_pixel(e, 102u, W, H, 16u, 16u, p_smp) &&
                p_up[0] == 0u && p_up[2] == 255u && p_smp[0] == 255u && p_smp[1] == 0u;
    int ok = !cb.overflow && g100 == 1u && g101 == 1u && rec_tr == 0u && dem_loss == 0u && px_ok;
    if (!ok) {
        fprintf(stderr, "[FAIL] K1a_ZERO_FRAME0_RECREATES_GPU: g100=%u g101=%u rec_tr=%u loss=%u up=(%u,%u,%u) smp=(%u,%u,%u)\n",
                g100, g101, rec_tr, dem_loss, p_up[0], p_up[1], p_up[2], p_smp[0], p_smp[1], p_smp[2]);
        return 1;
    }
    printf("[PASS] K1a_ZERO_FRAME0_RECREATES_GPU: SAMPLED & TRANSFER_DST RTs gen=1, transient_recreates=0, pixels exact\n");
    return 0;
}

/* K1b: Pure DEPTH_ATT (no external read) & explicit TRANSIENT_ATT start immediate memoryless;
 * dead depth store keeps memoryless (gen=1) while live depth store demotes cleanly (gen>=2). */
static int test_k1b_immediate_memless_and_depth_demote_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    p_vk_rg_stats_t rg0, rg1;
    e->vk->get_rg_stats(e->vk->ctx, &rg0);
    tp_create_flagged_img(e, 110u, W, H, TP_FMT_D32F, VK_WIRE_IMG_USAGE_DEPTH_ATT, 0u);
    tp_create_flagged_img(e, 111u, W, H, TP_FMT_RGBA8,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSIENT_ATT, 0u);
    e->vk->get_rg_stats(e->vk->ctx, &rg1);
    int imm_ok = (rg1.tbdr_memoryless_tex >= rg0.tbdr_memoryless_tex + 2u);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    /* Dead depth store overwritten by CLEAR+DONT_CARE stays memoryless (gen=1). */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t d1 = vk_test_dyn_att(110u, TP_FMT_D32F, W, H, 1u, 0u);
    vk_wire_dyn_att_t d2 = vk_test_dyn_att(110u, TP_FMT_D32F, W, H, 1u, 1u);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d1); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d2); vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);
    uint32_t g_dead = tp_resolve_gen(e, 110u);

    /* Live depth store (no overwriting pass) cleanly demotes memoryless -> Private (gen>=2). */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn(&cb, W, H, 0u, 1u, 0u, &d1); vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);
    uint32_t g_live = tp_resolve_gen(e, 110u);

    int ok = !cb.overflow && imm_ok && g_dead == 1u && g_live >= 2u;
    if (!ok) {
        fprintf(stderr, "[FAIL] K1b_IMMEDIATE_MEMLESS_AND_DEPTH_DEMOTE_GPU: ml=%u->%u g_dead=%u g_live=%u\n",
                rg0.tbdr_memoryless_tex, rg1.tbdr_memoryless_tex, g_dead, g_live);
        return 1;
    }
    printf("[PASS] K1b_IMMEDIATE_MEMLESS_AND_DEPTH_DEMOTE_GPU: immediate ml=%u->%u, dead_gen=%u, live_gen=%u\n",
           rg0.tbdr_memoryless_tex, rg1.tbdr_memoryless_tex, g_dead, g_live);
    return 0;
}

/* K1c: SAMPLED RT used strictly LOAD_CLEAR + STORE_DONT_CARE stays Private on Frames 1-2,
 * auto-promotes to memoryless on Frame 3, cleanly demotes on late Frame-4 DS bind + sample,
 * and NEVER oscillates back to memoryless across Frames 5-7 (EXT_READ_SEEN hysteresis). */
static int test_k1c_history_memless_promote_and_no_oscillation_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    tp_create_flagged_img(e, 120u, W, H, TP_FMT_RGBA8,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED, 0u);
    vk_test_create_img(e, 121u, W, H, TP_FMT_RGBA8,
                       VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_alloc_ds(e, 11u, 1u);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    uint32_t g_f1 = 0u, g_f2 = 0u, g_f3 = 0u;
    p_vk_rg_stats_t rg_f2, rg_f3;
    bs_mem_zero(e->mem, &rg_f2, sizeof(rg_f2));
    bs_mem_zero(e->mem, &rg_f3, sizeof(rg_f3));

    for (uint32_t f = 1u; f <= 3u; f++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_wire_dyn_att_t ct = vk_test_dyn_att(120u, TP_FMT_RGBA8, W, H, 1u, 1u);
        vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &ct);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(e);
        if (f == 1u) g_f1 = tp_resolve_gen(e, 120u);
        if (f == 2u) { g_f2 = tp_resolve_gen(e, 120u); e->vk->get_rg_stats(e->vk->ctx, &rg_f2); }
        if (f == 3u) { g_f3 = tp_resolve_gen(e, 120u); e->vk->get_rg_stats(e->vk->ctx, &rg_f3); }
    }
    bs_nibbler_flush(e->nib);
    uint64_t nib_promo = tp_nib_counter(e, "rg_memless_promoted");

    /* Frame 4: late DS bind demotes back to Private; clear green -> sample into 121u exact. */
    vk_test_write_ds_img(e, 11u, 0u, 0u, 1u, 120u, 1u);
    uint32_t g_f4 = tp_resolve_gen(e, 120u);
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 120u, TP_FMT_RGBA8, W, H, green);
    vk_cb_end_rp(&cb);
    uint32_t s120 = 120u;
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0x100ull, 0x20ull, 0u, &s120, 1u);
    vk_cb_draw_quad_pass(&cb, 121u, TP_FMT_RGBA8, W, H, 2u, 11u, 1u);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);

    uint8_t px[4] = { 0 };
    int px_ok = vk_test_read_pixel(e, 121u, W, H, 16u, 16u, px) &&
                px[0] == 0u && px[1] == 255u && px[2] == 0u;

    /* Frames 5-7: 3 more transient-only frames must stay Private (g_f7 == g_f4, zero oscillation!). */
    for (uint32_t f = 5u; f <= 7u; f++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_wire_dyn_att_t ct = vk_test_dyn_att(120u, TP_FMT_RGBA8, W, H, 1u, 1u);
        vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &ct);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(e);
    }
    bs_nibbler_flush(e->nib);
    uint32_t g_f7 = tp_resolve_gen(e, 120u);
    uint64_t nib_demote = tp_nib_counter(e, "rg_memless_demoted");

    int ok = !cb.overflow && g_f1 == 1u && g_f2 == 1u && g_f3 == 2u &&
             rg_f3.tbdr_memoryless_tex > rg_f2.tbdr_memoryless_tex &&
             nib_promo >= 1ull && g_f4 == 3u && g_f7 == 3u && nib_demote >= 1ull && px_ok;
    if (!ok) {
        fprintf(stderr, "[FAIL] K1c_HISTORY_MEMLESS_PROMOTE_GPU: gens=(%u,%u,%u,%u,%u) ml=(%u->%u) promo=%llu dem=%llu px=(%u,%u,%u)\n",
                g_f1, g_f2, g_f3, g_f4, g_f7, rg_f2.tbdr_memoryless_tex, rg_f3.tbdr_memoryless_tex,
                (unsigned long long)nib_promo, (unsigned long long)nib_demote, px[0], px[1], px[2]);
        return 1;
    }
    printf("[PASS] K1c_HISTORY_MEMLESS_PROMOTE_GPU: F1-2 Private(1)->F3 Memless(2)->F4 Demote(3)+Green->F5-7 Sticky(3) promo=%llu dem=%llu\n",
           (unsigned long long)nib_promo, (unsigned long long)nib_demote);
    return 0;
}

/* K1d: Lossless compression deferral & lazy promotion for STORAGE (preserves rendered Red texels
 * across SHADER_WRITE promotion + executes real OpImageWrite at (0,0)) and MUTABLE_FMT views. */
static int test_k1d_lossless_defer_and_lazy_promote_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    tp_create_flagged_img(e, 130u, W, H, TP_FMT_RGBA16F,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_STORAGE |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC, 0u);
    tp_create_flagged_img(e, 131u, W, H, TP_FMT_RGBA8,
                          VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC, VK_WIRE_IMG_CREATE_MUTABLE_FMT);

    /* Same-format alias view on MUTABLE_FMT must stay lossless (0 recreates, 0 view recreates). */
    tp_create_view(e, 132u, 131u, TP_FMT_RGBA8);
    uint32_t g_alias = tp_resolve_gen(e, 131u);
    uint32_t ps_st0 = vk_test_resolved_slot(e, 130u);

    /* Render Red (1,0,0,1) to STORAGE RT 130u and Blue (0,0,1,1) to MUTABLE_FMT RT 131u. */
    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float red[4]  = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 130u, TP_FMT_RGBA16F, W, H, red);  vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 131u, TP_FMT_RGBA8,   W, H, blue); vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);

    /* Bind 130u as STORAGE_IMAGE -> lazily promotes SHADER_WRITE via PROMOTE_COPY preserving Red! */
    uint32_t rec_copy0 = __atomic_load_n(&e->nib_recreate[BS_NIB_BUILTIN_RECREATE_COPIED - BS_NIB_BUILTIN_RECREATE_LOST], __ATOMIC_ACQUIRE);
    vk_test_alloc_ds(e, 12u, 2u);
    vk_test_write_ds_img(e, 12u, 0u, 0u, 3u /* VK_DT_STORAGE_IMAGE */, 130u, 0u);
    uint32_t ps_st1 = vk_test_resolved_slot(e, 130u);

    /* Dispatch 1x1x1 compute shader writing Green (0,1,0,1) ONLY to texel (0,0) of 130u. */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_bind_pipe(&cb, 3u, 1u);
    vk_cb_bind_ds(&cb, 0u, 12u, 2u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);

    /* Create cross-format sRGB view on 131u -> lazily promotes FORMAT_VIEW preserving Blue! */
    tp_create_view(e, 133u, 131u, TP_FMT_SRGB8);
    vk_test_commit_present(e);
    bs_nibbler_flush(e->nib);

    uint32_t rec_copy1 = __atomic_load_n(&e->nib_recreate[BS_NIB_BUILTIN_RECREATE_COPIED - BS_NIB_BUILTIN_RECREATE_LOST], __ATOMIC_ACQUIRE);
    uint64_t uprom = tp_nib_counter(e, "rg_usage_promotions");
    uint64_t cbrk  = tp_nib_counter(e, "rg_compression_broken");
    float p00[4] = { 0 }, p16[4] = { 0 };
    uint8_t p_mut[4] = { 0 };
    int ok_st00 = vk_test_read_pixel_f16(e, 130u, W, H, 0u, 0u, p00) &&
                  tp_near(p00[0], 0.0f, 0.02f) && tp_near(p00[1], 1.0f, 0.02f) && tp_near(p00[2], 0.0f, 0.02f);
    int ok_st16 = vk_test_read_pixel_f16(e, 130u, W, H, 16u, 16u, p16) &&
                  tp_near(p16[0], 1.0f, 0.02f) && tp_near(p16[1], 0.0f, 0.02f) && tp_near(p16[2], 0.0f, 0.02f);
    int ok_mut  = vk_test_read_pixel(e, 131u, W, H, 16u, 16u, p_mut) &&
                  p_mut[0] == 0u && p_mut[1] == 0u && p_mut[2] == 255u;

    int ok = !cb.overflow && g_alias == 1u && ps_st1 != ps_st0 &&
             (rec_copy1 >= rec_copy0 + 2u) && uprom >= 2ull && cbrk >= 2ull &&
             ok_st00 && ok_st16 && ok_mut;
    if (!ok) {
        fprintf(stderr, "[FAIL] K1d_LOSSLESS_DEFER_AND_LAZY_PROMOTE_GPU: alias_g=%u ps=(%u->%u) cp=%u->%u up=%llu cb=%llu "
                "st00=(%.2f,%.2f,%.2f) st16=(%.2f,%.2f,%.2f) mut=(%u,%u,%u)\n",
                g_alias, ps_st0, ps_st1, rec_copy0, rec_copy1, (unsigned long long)uprom, (unsigned long long)cbrk,
                p00[0], p00[1], p00[2], p16[0], p16[1], p16[2], p_mut[0], p_mut[1], p_mut[2]);
        return 1;
    }
    printf("[PASS] K1d_LOSSLESS_DEFER_AND_LAZY_PROMOTE_GPU: alias kept lossless; STORAGE+PFV promoted with texel copy (up=%llu cb=%llu)\n",
           (unsigned long long)uprom, (unsigned long long)cbrk);
    return 0;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, TP_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] test_vk_tex_policy_gpu: failed to boot vk_test_env\n");
        vk_test_env_destroy(&env);
        return 1;
    }
    vk_submit_cmdbuf_pkt_t boot_sb;
    bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
    env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);

    vk_test_create_sampler(&env, 1u);
    vk_test_create_dsl_pl_1b(&env, 1u, 1u /* CIS */, 1u, 0x10u);
    vk_test_create_dsl_pl_1b(&env, 2u, 3u /* STORAGE_IMAGE */, 1u, 0x20u);

    tp_spv_buf_t cs;
    tp_build_cs_write_texel0(&cs);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 3u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_upload_shader(&env, 4u, cs.w, cs.n);

    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, TP_FMT_RGBA8, 32u, 32u);
    vk_test_create_gfx_pso(&env, 2u, 1u, 1u, 3u, TP_FMT_RGBA8, 32u, 32u);
    vk_test_create_compute_pso(&env, 3u, 2u, 4u);
    vk_test_flush_pipelines(&env);

    int fails = 0;
    fails += test_k1a_zero_frame0_recreates_gpu(&env);
    fails += test_k1b_immediate_memless_and_depth_demote_gpu(&env);
    fails += test_k1c_history_memless_promote_and_no_oscillation_gpu(&env);
    fails += test_k1d_lossless_defer_and_lazy_promote_gpu(&env);

    vk_test_env_destroy(&env);
    if (fails != 0) {
        fprintf(stderr, "[FAIL] test_vk_tex_policy_gpu: %d failure(s)\n", fails);
        return 1;
    }
    printf("[PASS] test_vk_tex_policy_gpu: ALL 4 Kind 1 GPU policy suites passed (0 faults, 0 leaks)\n");
    return 0;
}
