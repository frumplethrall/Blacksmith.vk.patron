/*
 * Blacksmith/patrons/vk.patron/tests/test_vk_pass_fusion_gpu.c
 * Standalone SDK real Metal 4 GPU regression suite for Kind 3
 * (Anvil Subset/Superset/Permutation Pass Fusion via setColorAttachmentMap
 *  and dynamic rendering VK_ATTACHMENT_UNUSED attachment location remapping).
 *
 * 100% public SDK APIs (vk_test_harness.h + bs_forge_frame_contract.h),
 * zero private headers, zero mutable globals, MTL_DEBUG_LAYER=1 + BS_CORE_STRICT=1 clean.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_frame_contract.h"

#include <math.h>
#include <stdio.h>

#define PF_UMA_BYTES   (4u * 1024u * 1024u)
#define PF_FMT_RGBA8   37u /* VK_FORMAT_R8G8B8A8_UNORM */
#define PF_FMT_RGBA16F 97u /* VK_FORMAT_R16G16B16A16_SFLOAT */
#define PF_RT_USAGE    (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                        VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)

/* spirv-val (--target-env vulkan1.3) verified MRT/subset fragment shaders */
static const uint32_t kPfFsMrt3Spv[130] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000011u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x0000000fu,
    0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
    0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x0000306fu, 0x00030005u, 0x0000000du, 0x0000316fu,
    0x00030005u, 0x0000000fu, 0x0000326fu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u,
    0x0000000du, 0x0000001eu, 0x00000001u, 0x00040047u, 0x0000000fu, 0x0000001eu, 0x00000002u, 0x00020013u,
    0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
    0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu,
    0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u, 0x0004002bu,
    0x00000006u, 0x0000000bu, 0x00000000u, 0x0007002cu, 0x00000007u, 0x0000000cu, 0x0000000au, 0x0000000bu,
    0x0000000bu, 0x0000000au, 0x0004003bu, 0x00000008u, 0x0000000du, 0x00000003u, 0x0007002cu, 0x00000007u,
    0x0000000eu, 0x0000000bu, 0x0000000au, 0x0000000bu, 0x0000000au, 0x0004003bu, 0x00000008u, 0x0000000fu,
    0x00000003u, 0x0007002cu, 0x00000007u, 0x00000010u, 0x0000000bu, 0x0000000bu, 0x0000000au, 0x0000000au,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu,
    0x00000009u, 0x0000000cu, 0x0003003eu, 0x0000000du, 0x0000000eu, 0x0003003eu, 0x0000000fu, 0x00000010u,
    0x000100fdu, 0x00010038u,
};

static const uint32_t kPfFsMrt2Spv[108] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000000fu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00030005u, 0x00000009u, 0x0000306fu, 0x00030005u, 0x0000000du, 0x0000316fu, 0x00040047u,
    0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x0000001eu, 0x00000001u, 0x00020013u,
    0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
    0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu,
    0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u, 0x0004002bu,
    0x00000006u, 0x0000000bu, 0x00000000u, 0x0007002cu, 0x00000007u, 0x0000000cu, 0x0000000au, 0x0000000au,
    0x0000000bu, 0x0000000au, 0x0004003bu, 0x00000008u, 0x0000000du, 0x00000003u, 0x0007002cu, 0x00000007u,
    0x0000000eu, 0x0000000bu, 0x0000000au, 0x0000000au, 0x0000000au, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x0003003eu,
    0x0000000du, 0x0000000eu, 0x000100fdu, 0x00010038u,
};

static const uint32_t kPfFsMagentaSpv[86] = {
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

static uint64_t pf_passes_opened(const vk_test_env_t *e) {
    bs_core_stats_t st;
    bs_mem_zero(e->mem, &st, sizeof(st));
    bs_core_get_stats(e->core, &st);
    return st.passes_opened;
}

static uint64_t pf_nib_counter(const vk_test_env_t *e, const char *dom, const char *name) {
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, dom, name, &cs);
    return cs.total;
}

static int pf_near(float a, float b) { return fabsf(a - b) <= 0.02f; }

static void pf_create_mrt_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                              uint32_t vs_mod, uint32_t fs_mod,
                              uint32_t color_cnt, const uint32_t *fmts,
                              uint32_t w, uint32_t h) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.pl_id = pl_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = color_cnt;
    gp.has_blend = 1u; gp.blend_att_count = color_cnt;
    for (uint32_t i = 0u; i < color_cnt; i++) {
        gp.dyn_color_formats[i] = fmts[i];
        gp.blend_atts[i].color_write_mask = 0xFu;
    }
    vk_test_create_gfx_pso_desc(e, &gp);
}

static void pf_cb_set_locs(vk_cb_t *cb, uint32_t count, const uint32_t *locs) {
    vk_cmd_set_rendering_locs_t pkt;
    bs_mem_zero(cb->mem, &pkt, sizeof(pkt));
    pkt.h.op   = VK_CMD_SET_RENDERING_LOCS;
    pkt.h.size = (uint16_t)sizeof(pkt);
    pkt.count  = count;
    for (uint32_t i = 0u; i < count && i < VK_WIRE_MAX_COLOR_ATTS; i++) pkt.locs[i] = locs[i];
    vk_cb_emit(cb, &pkt, (uint32_t)sizeof(pkt));
}

/* K3a: 3-RT G-buffer {RT0=RGBA8, RT1=RGBA16F, RT2=RGBA8} -> 1-RT non-slot-0 subset {RT1}.
 * Must fuse into 1 Metal 4 TBDR pass via Anvil setColorAttachmentMap without PSO inflation. */
static int test_k3a_mrt3_to_non_slot0_subset_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t RT0 = 100u, RT1 = 101u, RT2 = 102u;
    vk_test_create_img(e, RT0, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);
    vk_test_create_img(e, RT1, W, H, PF_FMT_RGBA16F, PF_RT_USAGE);
    vk_test_create_img(e, RT2, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);

    uint64_t p0   = pf_passes_opened(e);
    uint64_t mrt0 = pf_nib_counter(e, "subsys.vk", "pass_mrt_ok");
    uint64_t map0 = pf_nib_counter(e, "engine.rg", "rg_color_maps");

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t a3[3] = {
        vk_test_dyn_att(RT0, PF_FMT_RGBA8,   W, H, 1u /* CLEAR */, 0u /* STORE */),
        vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 1u /* CLEAR */, 0u /* STORE */),
        vk_test_dyn_att(RT2, PF_FMT_RGBA8,   W, H, 1u /* CLEAR */, 0u /* STORE */),
    };
    vk_cb_begin_dyn(&cb, W, H, 3u, 0u, 0u, a3);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 1u, 0u); /* MRT3: RT0=Red, RT1=Green, RT2=Blue */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    /* Subset pass: 1-RT non-slot-0 {RT1} with LOAD + STORE */
    vk_wire_dyn_att_t a1 = vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 0u /* LOAD */, 0u /* STORE */);
    vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &a1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 2u, 0u); /* 1-RT RGBA16F Magenta */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);
    bs_nibbler_flush(e->nib);

    uint64_t dp   = pf_passes_opened(e) - p0;
    uint64_t dmrt = pf_nib_counter(e, "subsys.vk", "pass_mrt_ok") - mrt0;
    uint64_t dmap = pf_nib_counter(e, "engine.rg", "rg_color_maps") - map0;

    uint8_t px0[4] = { 0 }, px2[4] = { 0 };
    float   px1[4] = { 0 };
    int ok = (dp == 1ull && dmrt >= 1ull && dmap >= 1ull) &&
             vk_test_read_pixel(e, RT0, W, H, 16u, 16u, px0) &&
             vk_test_read_pixel_f16(e, RT1, W, H, 16u, 16u, px1) &&
             vk_test_read_pixel(e, RT2, W, H, 16u, 16u, px2) &&
             px0[0] >= 250u && px0[1] <= 5u && px0[2] <= 5u &&
             pf_near(px1[0], 1.0f) && pf_near(px1[1], 0.0f) && pf_near(px1[2], 1.0f) &&
             px2[0] <= 5u && px2[1] <= 5u && px2[2] >= 250u;
    if (!ok) {
        fprintf(stderr, "[FAIL] K3a_MRT3_NON_SLOT0_SUBSET: dp=%llu mrt=%llu maps=%llu "
                        "RT0=(%u,%u,%u) RT1=(%.2f,%.2f,%.2f) RT2=(%u,%u,%u)\n",
                (unsigned long long)dp, (unsigned long long)dmrt, (unsigned long long)dmap,
                px0[0], px0[1], px0[2], px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
        return 1;
    }
    printf("[PASS] K3a_MRT3_NON_SLOT0_SUBSET: 2 passes -> %llu Metal pass (mrt=%llu maps=%llu) "
           "RT0=(%u,%u,%u) RT1=(%.2f,%.2f,%.2f) RT2=(%u,%u,%u)\n",
           (unsigned long long)dp, (unsigned long long)dmrt, (unsigned long long)dmap,
           px0[0], px0[1], px0[2], px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
    return 0;
}

/* K3b: 3-RT {RT0,RT1,RT2} -> 2-RT permuted subset {RT2,RT0} -> 1-RT subset {RT1}.
 * All 3 passes must fuse into 1 Metal 4 render pass with exact permuted writes. */
static int test_k3b_mrt3_permuted_2rt_and_chain_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t RT0 = 110u, RT1 = 111u, RT2 = 112u;
    vk_test_create_img(e, RT0, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);
    vk_test_create_img(e, RT1, W, H, PF_FMT_RGBA16F, PF_RT_USAGE);
    vk_test_create_img(e, RT2, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);

    uint64_t p0 = pf_passes_opened(e);
    uint8_t cbuf[3072];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));

    /* Pass 1: 3-RT superset */
    vk_wire_dyn_att_t a3[3] = {
        vk_test_dyn_att(RT0, PF_FMT_RGBA8,   W, H, 1u, 0u),
        vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 1u, 0u),
        vk_test_dyn_att(RT2, PF_FMT_RGBA8,   W, H, 1u, 0u),
    };
    vk_cb_begin_dyn(&cb, W, H, 3u, 0u, 0u, a3);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    /* Pass 2: 2-RT permuted subset {RT2, RT0} -> Yellow to RT2, Cyan to RT0 */
    vk_wire_dyn_att_t a2[2] = {
        vk_test_dyn_att(RT2, PF_FMT_RGBA8, W, H, 0u, 0u),
        vk_test_dyn_att(RT0, PF_FMT_RGBA8, W, H, 0u, 0u),
    };
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, a2);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 3u, 0u); /* 2-RT RGBA8/RGBA8: o0=Yellow, o1=Cyan */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    /* Pass 3: 1-RT subset {RT1} -> Magenta to RT1 (RT0=Cyan, RT2=Yellow preserved) */
    vk_wire_dyn_att_t a1 = vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 0u, 0u);
    vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &a1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 2u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint64_t dp = pf_passes_opened(e) - p0;
    uint8_t px0[4] = { 0 }, px2[4] = { 0 };
    float   px1[4] = { 0 };
    int ok = (dp == 1ull) &&
             vk_test_read_pixel(e, RT0, W, H, 16u, 16u, px0) &&
             vk_test_read_pixel_f16(e, RT1, W, H, 16u, 16u, px1) &&
             vk_test_read_pixel(e, RT2, W, H, 16u, 16u, px2) &&
             px0[0] <= 5u && px0[1] >= 250u && px0[2] >= 250u &&
             pf_near(px1[0], 1.0f) && pf_near(px1[1], 0.0f) && pf_near(px1[2], 1.0f) &&
             px2[0] >= 250u && px2[1] >= 250u && px2[2] <= 5u;
    if (!ok) {
        fprintf(stderr, "[FAIL] K3b_MRT3_PERMUTED_2RT_CHAIN: dp=%llu "
                        "RT0=(%u,%u,%u) RT1=(%.2f,%.2f,%.2f) RT2=(%u,%u,%u)\n",
                (unsigned long long)dp, px0[0], px0[1], px0[2],
                px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
        return 1;
    }
    printf("[PASS] K3b_MRT3_PERMUTED_2RT_CHAIN: 3 passes ({0,1,2}->{2,0}->{1}) -> %llu Metal pass exact\n",
           (unsigned long long)dp);
    return 0;
}

/* K3c: vkCmdSetRenderingAttachmentLocations with VK_ATTACHMENT_UNUSED stays in 1 Metal pass. */
static int test_k3c_dyn_rendering_locs_unused_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t RT0 = 120u, RT1 = 121u, RT2 = 122u;
    vk_test_create_img(e, RT0, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);
    vk_test_create_img(e, RT1, W, H, PF_FMT_RGBA16F, PF_RT_USAGE);
    vk_test_create_img(e, RT2, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);

    uint64_t p0 = pf_passes_opened(e);
    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));

    vk_wire_dyn_att_t a3[3] = {
        vk_test_dyn_att(RT0, PF_FMT_RGBA8,   W, H, 1u, 0u),
        vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 1u, 0u),
        vk_test_dyn_att(RT2, PF_FMT_RGBA8,   W, H, 1u, 0u),
    };
    vk_cb_begin_dyn(&cb, W, H, 3u, 0u, 0u, a3);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);

    /* Remap physical RT1 -> loc 0; RT0 & RT2 -> VK_ATTACHMENT_UNUSED */
    const uint32_t locs_rt1[3] = { 0xFFFFFFFFu, 0u, 0xFFFFFFFFu };
    pf_cb_set_locs(&cb, 3u, locs_rt1);
    vk_cb_bind_pipe(&cb, 2u, 0u); /* 1-RT RGBA16F Magenta */
    vk_cb_draw(&cb, 3u, 1u);

    /* Remap physical RT2 -> loc 0, RT0 -> loc 1, RT1 -> VK_ATTACHMENT_UNUSED */
    const uint32_t locs_20[3] = { 1u, 0xFFFFFFFFu, 0u };
    pf_cb_set_locs(&cb, 3u, locs_20);
    vk_cb_bind_pipe(&cb, 3u, 0u); /* 2-RT RGBA8/RGBA8 Yellow/Cyan */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint64_t dp = pf_passes_opened(e) - p0;
    uint8_t px0[4] = { 0 }, px2[4] = { 0 };
    float   px1[4] = { 0 };
    int ok = (dp == 1ull) &&
             vk_test_read_pixel(e, RT0, W, H, 16u, 16u, px0) &&
             vk_test_read_pixel_f16(e, RT1, W, H, 16u, 16u, px1) &&
             vk_test_read_pixel(e, RT2, W, H, 16u, 16u, px2) &&
             px0[0] <= 5u && px0[1] >= 250u && px0[2] >= 250u &&
             pf_near(px1[0], 1.0f) && pf_near(px1[1], 0.0f) && pf_near(px1[2], 1.0f) &&
             px2[0] >= 250u && px2[1] >= 250u && px2[2] <= 5u;
    if (!ok) {
        fprintf(stderr, "[FAIL] K3c_DYN_LOCS_UNUSED_SUBSET: dp=%llu "
                        "RT0=(%u,%u,%u) RT1=(%.2f,%.2f,%.2f) RT2=(%u,%u,%u)\n",
                (unsigned long long)dp, px0[0], px0[1], px0[2],
                px1[0], px1[1], px1[2], px2[0], px2[1], px2[2]);
        return 1;
    }
    printf("[PASS] K3c_DYN_LOCS_UNUSED_SUBSET: VK_ATTACHMENT_UNUSED remaps stayed in %llu Metal pass exact\n",
           (unsigned long long)dp);
    return 0;
}

/* K3d: Correctness split guards — LOAD_CLEAR on shared target and FRAGMENT_SHADER_READ hazard
 * must both split cleanly into 2 Metal passes with exact pixels. */
static int test_k3d_clear_and_read_hazard_splits_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t RT0 = 130u, RT1 = 131u, RT2 = 132u;
    vk_test_create_img(e, RT0, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);
    vk_test_create_img(e, RT1, W, H, PF_FMT_RGBA16F, PF_RT_USAGE);
    vk_test_create_img(e, RT2, W, H, PF_FMT_RGBA8,   PF_RT_USAGE);
    vk_test_alloc_ds(e, 10u, 1u);
    vk_test_write_ds_img(e, 10u, 0u, 0u, 1u, RT0, 1u);

    /* Subtest 1: LOAD_CLEAR on RT1 must split (left half drawn Magenta, right half stays clear Blue). */
    uint64_t p0 = pf_passes_opened(e);
    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t a3[3] = {
        vk_test_dyn_att(RT0, PF_FMT_RGBA8,   W, H, 1u, 0u),
        vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 1u, 0u),
        vk_test_dyn_att(RT2, PF_FMT_RGBA8,   W, H, 1u, 0u),
    };
    vk_cb_begin_dyn(&cb, W, H, 3u, 0u, 0u, a3);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    vk_wire_dyn_att_t a1_clr = vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 1u /* CLEAR */, 0u);
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    bs_mem_copy(e->mem, a1_clr.clear_u, sizeof(a1_clr.clear_u), blue, sizeof(blue));
    vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &a1_clr);
    vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)W, (float)H, W / 2u, H);
    vk_cb_bind_pipe(&cb, 2u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);
    uint64_t dp_clr = pf_passes_opened(e) - p0;

    float pl[4] = { 0 }, pr[4] = { 0 };
    int ok_clr = (dp_clr == 2ull) &&
                 vk_test_read_pixel_f16(e, RT1, W, H, 4u, 16u, pl) &&
                 vk_test_read_pixel_f16(e, RT1, W, H, 24u, 16u, pr) &&
                 pf_near(pl[0], 1.0f) && pf_near(pl[1], 0.0f) && pf_near(pl[2], 1.0f) &&
                 pf_near(pr[0], 0.0f) && pf_near(pr[1], 0.0f) && pf_near(pr[2], 1.0f);

    /* Subtest 2: Sampling RT0 inside Pass 2 ({RT1}) must split so RT0 stores before sampling! */
    uint64_t p1 = pf_passes_opened(e);
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn(&cb, W, H, 3u, 0u, 0u, a3);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 1u, 0u); /* RT0=Red, RT1=Green, RT2=Blue */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    const uint32_t bimg[1] = { RT0 };
    vk_cb_barrier(&cb, 0u, 0x00000400ull /* COLOR_ATT_OUT */, 0x00000080ull /* FRAG_SHADER */,
                  0x00000100ull /* COLOR_ATT_W */, 0x00000020ull /* SHADER_R */, 0u, bimg, 1u);

    vk_wire_dyn_att_t a1_ld = vk_test_dyn_att(RT1, PF_FMT_RGBA16F, W, H, 0u /* LOAD */, 0u);
    vk_cb_begin_dyn(&cb, W, H, 1u, 0u, 0u, &a1_ld);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 4u, 0u); /* sample tex0 -> RT1 */
    vk_cb_bind_ds(&cb, 0u, 10u, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);
    uint64_t dp_haz = pf_passes_opened(e) - p1;

    float ps[4] = { 0 };
    int ok_haz = (dp_haz == 2ull) &&
                 vk_test_read_pixel_f16(e, RT1, W, H, 16u, 16u, ps) &&
                 pf_near(ps[0], 1.0f) && pf_near(ps[1], 0.0f) && pf_near(ps[2], 0.0f);

    if (!ok_clr || !ok_haz) {
        fprintf(stderr, "[FAIL] K3d_CLEAR_AND_HAZARD_SPLITS: dp_clr=%llu pl=(%.2f,%.2f,%.2f) "
                        "pr=(%.2f,%.2f,%.2f) dp_haz=%llu ps=(%.2f,%.2f,%.2f)\n",
                (unsigned long long)dp_clr, pl[0], pl[1], pl[2], pr[0], pr[1], pr[2],
                (unsigned long long)dp_haz, ps[0], ps[1], ps[2]);
        return 1;
    }
    printf("[PASS] K3d_CLEAR_AND_HAZARD_SPLITS: clear split=%llu, read-hazard split=%llu exact\n",
           (unsigned long long)dp_clr, (unsigned long long)dp_haz);
    return 0;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, PF_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] test_vk_pass_fusion_gpu: env boot failed\n");
        return 1;
    }
    const bs_forge_frame_pass_fusion_v1_t *pf = bs_forge_frame_get_pass_fusion_v1();
    if (!pf || pf->abi_version != BS_FORGE_FRAME_PASS_FUSION_ABI_V1) {
        fprintf(stderr, "[FAIL] test_vk_pass_fusion_gpu: pass_fusion doorway unavailable\n");
        vk_test_env_destroy(&env);
        return 1;
    }

    vk_test_create_sampler(&env, 1u);
    vk_test_create_dsl_pl_1b(&env, 1u, 1u /* COMBINED_IMAGE_SAMPLER */, 1u, 0x10u /* FRAG */);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv,      (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kPfFsMrt3Spv,         (uint32_t)(sizeof(kPfFsMrt3Spv) / 4u));
    vk_test_upload_shader(&env, 3u, kPfFsMagentaSpv,      (uint32_t)(sizeof(kPfFsMagentaSpv) / 4u));
    vk_test_upload_shader(&env, 4u, kPfFsMrt2Spv,         (uint32_t)(sizeof(kPfFsMrt2Spv) / 4u));
    vk_test_upload_shader(&env, 5u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));

    const uint32_t fmts3[3] = { PF_FMT_RGBA8, PF_FMT_RGBA16F, PF_FMT_RGBA8 };
    const uint32_t fmts2[2] = { PF_FMT_RGBA8, PF_FMT_RGBA8 };
    const uint32_t fmt16[1] = { PF_FMT_RGBA16F };
    pf_create_mrt_pso(&env, 1u, 0u, 1u, 2u, 3u, fmts3, 32u, 32u);
    pf_create_mrt_pso(&env, 2u, 0u, 1u, 3u, 1u, fmt16, 32u, 32u);
    pf_create_mrt_pso(&env, 3u, 0u, 1u, 4u, 2u, fmts2, 32u, 32u);
    pf_create_mrt_pso(&env, 4u, 1u, 1u, 5u, 1u, fmt16, 32u, 32u);
    vk_test_flush_pipelines(&env);

    int fails = 0;
    fails += test_k3a_mrt3_to_non_slot0_subset_gpu(&env);
    fails += test_k3b_mrt3_permuted_2rt_and_chain_gpu(&env);
    fails += test_k3c_dyn_rendering_locs_unused_gpu(&env);
    fails += test_k3d_clear_and_read_hazard_splits_gpu(&env);

    vk_test_env_destroy(&env);
    if (env.nib_hard_faults > 0u) {
        fprintf(stderr, "[FAIL] test_vk_pass_fusion_gpu: nib_hard_faults=%u (%s %s)\n",
                env.nib_hard_faults, env.nib_first_reason, env.nib_first_op);
        fails++;
    }
    printf("test_vk_pass_fusion_gpu: %s (fails=%d)\n", fails ? "FAIL" : "ALL PASS", fails);
    return fails ? 1 : 0;
}
