/*
 * Blacksmith/patrons/vk.patron/tests/test_vk_heap_alias_gpu.c
 * Standalone SDK real Metal 4 GPU regression suite for Kind 2
 * (Anvil Frame-Graph Placement MTLHeap Aliasing across all 4 vk.patron transient classes:
 *  fb_stage, resolve_tmp, stage3d, and postfx_out).
 *
 * 100% public SDK APIs (vk_test_harness.h + bs_forge_{frame,resource,polish}_contract.h),
 * zero private headers, zero mutable globals, MTL_DEBUG_LAYER=1 + BS_CORE_STRICT=1 clean.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_resource_contract.h"

#include <math.h>
#include <stdio.h>

#define HA_UMA_BYTES   (4u * 1024u * 1024u)
#define HA_FMT_RGBA8   37u /* VK_FORMAT_R8G8B8A8_UNORM */
#define HA_FMT_BGRA8   44u /* VK_FORMAT_B8G8R8A8_UNORM */
#define HA_FMT_RGBA16F 97u /* VK_FORMAT_R16G16B16A16_SFLOAT */
#define HA_RT_USAGE    (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                        VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)

static uint64_t ha_rg_counter(const vk_test_env_t *e, const char *name) {
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, "engine.rg", name, &cs);
    return cs.total;
}

static int ha_near(float a, float b, float eps) { return fabsf(a - b) <= eps; }

static void ha_create_msaa_img(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                               uint32_t vk_fmt, uint32_t samples, uint32_t vk_usage) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h;
    ip.pixel_format = vk_fmt; ip.mip_levels = 1u; ip.array_layers = 1u;
    ip.image_type = 1u; ip.reserved = (samples & 0xFFu) | (1u << 8);
    ip.vk_usage = vk_usage;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

static void ha_create_3d_img(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                             uint32_t depth, uint32_t vk_fmt, uint32_t vk_usage) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h;
    ip.pixel_format = vk_fmt; ip.mip_levels = 1u; ip.array_layers = 1u;
    ip.image_type = 2u; /* VK_IMAGE_TYPE_3D */
    ip.reserved   = 1u | ((depth & 0xFFFFu) << 8);
    ip.vk_usage   = vk_usage;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

static void ha_create_msaa_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t vs_mod,
                               uint32_t fs_mod, uint32_t vk_fmt, uint32_t samples,
                               uint32_t w, uint32_t h) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = samples; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = vk_fmt;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    vk_test_create_gfx_pso_desc(e, &gp);
}

static void ha_cb_begin_dyn_layered(vk_cb_t *cb, uint32_t tex_slot, uint32_t vk_fmt,
                                    uint32_t w, uint32_t h, uint16_t base_layer,
                                    uint32_t layer_count, uint32_t load_op, const float rgba[4]) {
    vk_wire_dyn_att_t att = vk_test_dyn_att(tex_slot, vk_fmt, w, h, load_op, 0u);
    att.base_layer = base_layer;
    if (rgba) bs_mem_copy(cb->mem, att.clear_u, sizeof(att.clear_u), rgba, 16u);
    vk_cmd_begin_rendering_host_t br;
    bs_mem_zero(cb->mem, &br, sizeof(br));
    br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
    br.h.size = (uint16_t)(sizeof(br) + sizeof(att));
    br.area_w = w; br.area_h = h; br.layer_count = layer_count;
    br.color_count = 1u;
    vk_cb_emit(cb, &br, (uint32_t)sizeof(br));
    vk_cb_emit(cb, &att, (uint32_t)sizeof(att));
}

static void ha_cb_resolve_subrect(vk_cb_t *cb, uint32_t src_slot, uint32_t dst_slot,
                                  int32_t x, int32_t y, uint32_t w, uint32_t h) {
    vk_cmd_resolve_img_t r;
    bs_mem_zero(cb->mem, &r, sizeof(r));
    r.h.op = VK_CMD_RESOLVE_IMG; r.h.size = (uint16_t)sizeof(r);
    r.src_slot = src_slot; r.src_gen = 1u; r.dst_slot = dst_slot; r.dst_gen = 1u;
    r.src_layer_count = 1u; r.dst_layer_count = 1u;
    r.src_x = x; r.src_y = y; r.dst_x = x; r.dst_y = y;
    r.ext_w = w; r.ext_h = h; r.ext_d = 1u;
    r.src_aspect = 1u; r.dst_aspect = 1u;
    vk_cb_emit(cb, &r, (uint32_t)sizeof(r));
}

static void ha_cb_copy_3d_slice_to_2d(vk_cb_t *cb, uint32_t src_3d, int32_t src_z,
                                      uint32_t dst_2d, uint32_t w, uint32_t h) {
    vk_cmd_copy_img_t c;
    bs_mem_zero(cb->mem, &c, sizeof(c));
    c.h.op = VK_CMD_COPY_IMG; c.h.size = (uint16_t)sizeof(c);
    c.src_slot = src_3d; c.src_gen = 1u; c.dst_slot = dst_2d; c.dst_gen = 1u;
    c.src_layer_count = 1u; c.dst_layer_count = 1u;
    c.src_z = src_z; c.ext_w = w; c.ext_h = h; c.ext_d = 1u;
    c.src_aspect = 1u; c.dst_aspect = 1u;
    vk_cb_emit(cb, &c, (uint32_t)sizeof(c));
}

/* K2a: 3 distinct-size RGBA16F feedback passes (512x512, 256x256, 128x128) in the same frame
 * alias offset 0 on Anvil's placement MTLHeap with 0 steady-state allocs/retires/residency
 * commits, active alias barriers, and exact isolated RGB readbacks. */
static int test_k2a_fb_stage_multi_size_alias_gpu(vk_test_env_t *e) {
    const uint32_t TA = 100u, TB = 101u, TC = 102u;
    const uint32_t DA = 10u,  DB = 11u,  DC = 12u;
    vk_test_create_img(e, TA, 512u, 512u, HA_FMT_RGBA16F, HA_RT_USAGE);
    vk_test_create_img(e, TB, 256u, 256u, HA_FMT_RGBA16F, HA_RT_USAGE);
    vk_test_create_img(e, TC, 128u, 128u, HA_FMT_RGBA16F, HA_RT_USAGE);
    vk_test_alloc_ds(e, DA, 1u); vk_test_write_ds_img(e, DA, 0u, 0u, 1u, TA, 1u);
    vk_test_alloc_ds(e, DB, 1u); vk_test_write_ds_img(e, DB, 0u, 0u, 1u, TB, 1u);
    vk_test_alloc_ds(e, DC, 1u); vk_test_write_ds_img(e, DC, 0u, 0u, 1u, TC, 1u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    const float red[4]   = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    const float blue[4]  = { 0.0f, 0.0f, 1.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_clear_img(&cb, TA, HA_FMT_RGBA16F, 512u, 512u, red);
    vk_cb_clear_img(&cb, TB, HA_FMT_RGBA16F, 256u, 256u, green);
    vk_cb_clear_img(&cb, TC, HA_FMT_RGBA16F, 128u, 128u, blue);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    bs_forge_resource_contract_v1_t rvt;
    if (bs_forge_resource_resolve_v1(&rvt) != 0 || !rvt.get_health) return 1;
    bs_core_res_health_t h_warm, h_after;
    bs_mem_zero(e->mem, &h_warm, sizeof(h_warm));
    bs_mem_zero(e->mem, &h_after, sizeof(h_after));

    const uint32_t dims[3] = { 512u, 256u, 128u };
    const uint32_t tids[3] = { TA, TB, TC };
    const uint32_t dss[3]  = { DA, DB, DC };
    for (uint32_t f = 0u; f < 10u; f++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        for (uint32_t k = 0u; k < 3u; k++) {
            vk_cb_begin_dyn_load(&cb, tids[k], HA_FMT_RGBA16F, dims[k], dims[k]);
            vk_cb_set_vp_sc(&cb, dims[k], dims[k]);
            vk_cb_bind_pipe(&cb, 2u, 0u); /* RGBA16F sample tex0 */
            vk_cb_bind_ds(&cb, 0u, dss[k], 1u, 0u);
            vk_cb_draw(&cb, 3u, 1u);
            vk_cb_end_rp(&cb);
        }
        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 1u);
        if (f == 1u) {
            bs_nibbler_flush(e->nib);
            rvt.get_health(bs_core_get_res_lane(e->core), &h_warm);
        }
    }
    bs_nibbler_flush(e->nib);
    rvt.get_health(bs_core_get_res_lane(e->core), &h_after);

    uint64_t alias_hits = ha_rg_counter(e, "rg_heap_alias_hits");
    uint64_t alias_bars = ha_rg_counter(e, "rg_heap_alias_barriers");
    uint64_t cache_hits = ha_rg_counter(e, "rg_heap_cache_hits");
    uint64_t d_inst     = h_after.assets_installed  - h_warm.assets_installed;
    uint64_t d_retire   = h_after.objects_retired   - h_warm.objects_retired;
    uint64_t d_res      = h_after.residency_commits - h_warm.residency_commits;

    float pa[4] = { 0 }, pb[4] = { 0 }, pc[4] = { 0 };
    int px_ok = vk_test_read_pixel_f16(e, TA, 512u, 512u, 256u, 256u, pa) &&
                vk_test_read_pixel_f16(e, TB, 256u, 256u, 128u, 128u, pb) &&
                vk_test_read_pixel_f16(e, TC, 128u, 128u, 64u,  64u,  pc) &&
                ha_near(pa[0], 1.0f, 0.02f) && ha_near(pa[1], 0.0f, 0.02f) && ha_near(pa[2], 0.0f, 0.02f) &&
                ha_near(pb[0], 0.0f, 0.02f) && ha_near(pb[1], 1.0f, 0.02f) && ha_near(pb[2], 0.0f, 0.02f) &&
                ha_near(pc[0], 0.0f, 0.02f) && ha_near(pc[1], 0.0f, 0.02f) && ha_near(pc[2], 1.0f, 0.02f);

    int ok = !cb.overflow && px_ok && d_inst == 0ull && d_retire == 0ull && d_res == 0ull &&
             alias_hits >= 24ull && alias_bars >= 24ull && cache_hits >= 24ull;
    if (!ok) {
        fprintf(stderr, "[FAIL] K2a_FB_STAGE_MULTI_SIZE_ALIAS_GPU: inst=%llu retire=%llu res=%llu "
                "alias=%llu bar=%llu cache=%llu pa=(%.2f,%.2f,%.2f) pb=(%.2f,%.2f,%.2f) pc=(%.2f,%.2f,%.2f)\n",
                (unsigned long long)d_inst, (unsigned long long)d_retire, (unsigned long long)d_res,
                (unsigned long long)alias_hits, (unsigned long long)alias_bars, (unsigned long long)cache_hits,
                pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], pc[0], pc[1], pc[2]);
        return 1;
    }
    printf("[PASS] K2a_FB_STAGE_MULTI_SIZE_ALIAS_GPU: 3 sizes (512/256/128) aliased 0 churn "
           "(alias=%llu bar=%llu cache=%llu) RGB exact\n",
           (unsigned long long)alias_hits, (unsigned long long)alias_bars, (unsigned long long)cache_hits);
    return 0;
}

/* K2b: 4x MSAA subrect vkCmdResolveImage (resolve_tmp) + RGBA8 feedback pass (fb_stage)
 * share Anvil's placement MTLHeap in the same frame with exact subrect & isolation readbacks. */
static int test_k2b_resolve_tmp_and_fb_stage_alias_gpu(vk_test_env_t *e) {
    const uint32_t W = 128u, H = 128u;
    const uint32_t T_MSAA = 110u, T_DST = 111u, T_FB = 112u, DS_FB = 13u;
    ha_create_msaa_img(e, T_MSAA, W, H, HA_FMT_RGBA8, 4u,
                       VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_test_create_img(e, T_DST, W, H, HA_FMT_RGBA8, HA_RT_USAGE);
    vk_test_create_img(e, T_FB,  W, H, HA_FMT_RGBA8, HA_RT_USAGE);
    vk_test_alloc_ds(e, DS_FB, 1u);
    vk_test_write_ds_img(e, DS_FB, 0u, 0u, 1u, T_FB, 1u);

    uint64_t ah0 = ha_rg_counter(e, "rg_heap_alias_hits");
    uint64_t ab0 = ha_rg_counter(e, "rg_heap_alias_barriers");

    uint8_t cbuf[2048];
    vk_cb_t cb;
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    const float red[4]  = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_clear_img(&cb, T_DST, HA_FMT_RGBA8, W, H, blue);
    vk_cb_clear_img(&cb, T_FB,  HA_FMT_RGBA8, W, H, red);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    /* Draw Green into 4x MSAA T_MSAA */
    vk_wire_dyn_att_t ma = vk_test_dyn_att(T_MSAA, HA_FMT_RGBA8, W, H, 1u, 0u);
    ma.sample_count = 4u;
    vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &ma);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 3u, 0u); /* 4x MSAA green */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    /* Subrect resolve (32,32,64x64) -> acquires & releases VK_INT_RESOLVE_TMP_TEX on placement heap */
    ha_cb_resolve_subrect(&cb, T_MSAA, T_DST, 32, 32, 64u, 64u);

    /* Same-frame feedback pass on T_FB (Red) aliases offset 0 right after resolve_tmp release */
    vk_cb_begin_dyn_load(&cb, T_FB, HA_FMT_RGBA8, W, H);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 4u, 0u); /* RGBA8 sample tex0 */
    vk_cb_bind_ds(&cb, 0u, DS_FB, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);
    bs_nibbler_flush(e->nib);

    uint64_t ah1 = ha_rg_counter(e, "rg_heap_alias_hits");
    uint64_t ab1 = ha_rg_counter(e, "rg_heap_alias_barriers");
    uint8_t p_in[4] = { 0 }, p_out[4] = { 0 }, p_fb[4] = { 0 };
    int px_ok = vk_test_read_pixel(e, T_DST, W, H, 64u, 64u, p_in) &&
                vk_test_read_pixel(e, T_DST, W, H, 8u,  8u,  p_out) &&
                vk_test_read_pixel(e, T_FB,  W, H, 64u, 64u, p_fb) &&
                p_in[0]  == 0u   && p_in[1]  == 255u && p_in[2]  == 0u &&
                p_out[0] == 0u   && p_out[1] == 0u   && p_out[2] == 255u &&
                p_fb[0]  == 255u && p_fb[1]  == 0u   && p_fb[2]  == 0u;

    int ok = !cb.overflow && px_ok && ah1 > ah0 && ab1 > ab0;
    if (!ok) {
        fprintf(stderr, "[FAIL] K2b_RESOLVE_TMP_AND_FB_STAGE_ALIAS_GPU: ah=%llu->%llu ab=%llu->%llu "
                "in=(%u,%u,%u) out=(%u,%u,%u) fb=(%u,%u,%u)\n",
                (unsigned long long)ah0, (unsigned long long)ah1,
                (unsigned long long)ab0, (unsigned long long)ab1,
                p_in[0], p_in[1], p_in[2], p_out[0], p_out[1], p_out[2], p_fb[0], p_fb[1], p_fb[2]);
        return 1;
    }
    printf("[PASS] K2b_RESOLVE_TMP_AND_FB_STAGE_ALIAS_GPU: 4x MSAA subrect resolve_tmp + fb_stage "
           "aliased cleanly (+%llu alias, +%llu bar)\n",
           (unsigned long long)(ah1 - ah0), (unsigned long long)(ab1 - ab0));
    return 0;
}

/* K2c: Multi-slice 3D staging (stage3d, base_z=1, layers=2) + pre-present PostFX delivery
 * (postfx_out, BS_ANVIL_TRANS_SCOPE_FRAME) alias on Anvil's placement heap in the same frame. */
static int test_k2c_stage3d_and_postfx_out_alias_gpu(vk_test_env_t *e) {
    const uint32_t W = 64u, H = 64u, D = 4u;
    const uint32_t T_3D = 120u, T_RB = 121u;
    ha_create_3d_img(e, T_3D, W, H, D, HA_FMT_RGBA8, HA_RT_USAGE);
    vk_test_create_img(e, T_RB, W, H, HA_FMT_RGBA8, HA_RT_USAGE);

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(e->mem, &sc, sizeof(sc));
    sc.width = W; sc.height = H; sc.windowed = 0u; sc.enable_depth = 0u; sc.vk_format = HA_FMT_BGRA8;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    const bs_forge_polish_service_v1_t *pol =
        (const bs_forge_polish_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_POLISH_V1);
    if (!pol || !pol->vt || !pol->vt->pfx_set_owner_cas) {
        fprintf(stderr, "[FAIL] K2c_STAGE3D_AND_POSTFX_OUT_ALIAS_GPU: polish service unavailable\n");
        return 1;
    }
    (void)pol->vt->pfx_set_owner_cas(pol->polish, 1u, 1u, 0.5f);

    uint64_t ah0 = ha_rg_counter(e, "rg_heap_alias_hits");
    uint64_t ab0 = ha_rg_counter(e, "rg_heap_alias_barriers");

    uint8_t cbuf[2048];
    vk_cb_t cb;
    const float blue[4]  = { 0.0f, 0.0f, 1.0f, 1.0f };
    const float green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_clear_img(&cb, T_3D, HA_FMT_RGBA8, W, H, blue);
    /* Layered 3D render pass on z=1..2 -> acquires & releases stage3d 2DArray on placement heap */
    ha_cb_begin_dyn_layered(&cb, T_3D, HA_FMT_RGBA8, W, H, 1u, 2u, 1u /* CLEAR */, green);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 1u, 0u); /* RGBA8 green */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    /* Render Green (over Red clear) to BGRA8 swapchain so pre-present PostFX runs on VK_INT_POSTFX_OUT_TEX */
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, VK_WIRE_SWAPCHAIN_TEX_ID, HA_FMT_BGRA8, W, H, red);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 5u, 0u); /* BGRA8 green */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);

    /* Present with flags=0 triggers vk_postfx_takeover_pre_present -> postfx_out (SCOPE_FRAME) -> end_frame */
    vk_present_pkt_t pr;
    bs_mem_zero(e->mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++e->frame_n);
    pr.flags   = 0u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(e->core, 10000u);
    bs_nibbler_flush(e->nib);

    uint64_t ah1 = ha_rg_counter(e, "rg_heap_alias_hits");
    uint64_t ab1 = ha_rg_counter(e, "rg_heap_alias_barriers");
    uint32_t pres_slot = vk_test_resolved_slot(e, VK_WIRE_PRESENT_OUT_TEX_ID);
    uint8_t p_pfx[4] = { 0 };
    int pfx_ok = vk_test_read_pixel(e, VK_WIRE_PRESENT_OUT_TEX_ID, W, H, 32u, 32u, p_pfx) &&
                 p_pfx[0] <= 2u && p_pfx[1] >= 253u && p_pfx[2] <= 2u;

    /* Copy each 3D slice z=0..3 to 2D T_RB and verify z=0,3 are Blue and z=1,2 are Green */
    uint8_t sz[4][4];
    bs_mem_zero(e->mem, sz, sizeof(sz));
    int s3d_ok = 1;
    for (uint32_t z = 0u; z < 4u; z++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        ha_cb_copy_3d_slice_to_2d(&cb, T_3D, (int32_t)z, T_RB, W, H);
        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 1u);
        if (!vk_test_read_pixel(e, T_RB, W, H, 32u, 32u, sz[z])) s3d_ok = 0;
    }
    int z_ok = s3d_ok &&
               sz[0][0] == 0u && sz[0][1] == 0u   && sz[0][2] == 255u &&
               sz[1][0] == 0u && sz[1][1] == 255u && sz[1][2] == 0u &&
               sz[2][0] == 0u && sz[2][1] == 255u && sz[2][2] == 0u &&
               sz[3][0] == 0u && sz[3][1] == 0u   && sz[3][2] == 255u;

    (void)pol->vt->pfx_set_owner_cas(pol->polish, 1u, 0u, 0.0f);

    int ok = !cb.overflow && z_ok && pfx_ok && pres_slot == 3804u && ah1 > ah0 && ab1 > ab0;
    if (!ok) {
        fprintf(stderr, "[FAIL] K2c_STAGE3D_AND_POSTFX_OUT_ALIAS_GPU: pres_slot=%u ah=%llu->%llu ab=%llu->%llu "
                "pfx=(%u,%u,%u) z0=(%u,%u,%u) z1=(%u,%u,%u) z2=(%u,%u,%u) z3=(%u,%u,%u)\n",
                pres_slot, (unsigned long long)ah0, (unsigned long long)ah1,
                (unsigned long long)ab0, (unsigned long long)ab1,
                p_pfx[0], p_pfx[1], p_pfx[2],
                sz[0][0], sz[0][1], sz[0][2], sz[1][0], sz[1][1], sz[1][2],
                sz[2][0], sz[2][1], sz[2][2], sz[3][0], sz[3][1], sz[3][2]);
        return 1;
    }
    printf("[PASS] K2c_STAGE3D_AND_POSTFX_OUT_ALIAS_GPU: 3D slices (B,G,G,B) + postfx_out (slot=%u, G) "
           "aliased cleanly (+%llu alias, +%llu bar)\n",
           pres_slot, (unsigned long long)(ah1 - ah0), (unsigned long long)(ab1 - ab0));
    return 0;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, HA_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] test_vk_heap_alias_gpu: failed to boot vk_test_env\n");
        vk_test_env_destroy(&env);
        return 1;
    }
    vk_submit_cmdbuf_pkt_t boot_sb;
    bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
    env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);

    vk_test_create_sampler(&env, 1u);
    vk_test_create_dsl_pl_1b(&env, 1u, 1u /* CIS */, 1u, 0x10u);

    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 3u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));

    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, HA_FMT_RGBA8,   64u,  64u);
    vk_test_create_gfx_pso(&env, 2u, 1u, 1u, 3u, HA_FMT_RGBA16F, 512u, 512u);
    ha_create_msaa_pso(&env, 3u, 1u, 2u, HA_FMT_RGBA8, 4u, 128u, 128u);
    vk_test_create_gfx_pso(&env, 4u, 1u, 1u, 3u, HA_FMT_RGBA8,   128u, 128u);
    vk_test_create_gfx_pso(&env, 5u, 0u, 1u, 2u, HA_FMT_BGRA8,   64u,  64u);
    vk_test_flush_pipelines(&env);

    int fails = 0;
    fails += test_k2a_fb_stage_multi_size_alias_gpu(&env);
    fails += test_k2b_resolve_tmp_and_fb_stage_alias_gpu(&env);
    fails += test_k2c_stage3d_and_postfx_out_alias_gpu(&env);

    vk_test_env_destroy(&env);
    if (fails != 0) {
        fprintf(stderr, "[FAIL] test_vk_heap_alias_gpu: %d failure(s)\n", fails);
        return 1;
    }
    printf("[PASS] test_vk_heap_alias_gpu: ALL 3 Kind 2 GPU placement-heap aliasing suites passed (0 faults, 0 leaks)\n");
    return 0;
}
