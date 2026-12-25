/*
 * End-to-end live-GPU regression tests for Kind #4B + #4C + #4A stand-in pipelines.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_bellows_os.h"
#include <stdio.h>

static void patch_fs_bda(uint32_t out[90], uint32_t f32_bits, int add_bda_cap) {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < 88u; i++) {
        uint32_t w = kVkTestFsGreenSpv[i];
        if (add_bda_cap && i == 1u) w = 0x00010500u; /* SPIR-V 1.5 for core BDA */
        out[n++] = w;
        if (add_bda_cap && i == 6u) { out[n++] = 0x00020011u; out[n++] = 5347u; }
    }
    if (add_bda_cap) {
        for (uint32_t i = 5u; i + 2u < n; i++) {
            if (out[i] == 0x0003000eu && out[i + 1u] == 0u) { out[i + 1u] = 5348u; break; }
        }
    }
    for (uint32_t i = 5u; i + 3u < n; i++) {
        if (out[i] == 0x0004002bu && out[i + 2u] == 0x0000000au && out[i + 3u] == 0x00000000u) {
            out[i + 3u] = f32_bits; break;
        }
    }
}

static void present_flip(vk_test_env_t *e) {
    vk_present_pkt_t pr; bs_mem_zero(e->mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++e->frame_n);
    e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(e->core, 10000u);
}

static uint64_t get_si(vk_test_env_t *e) {
    bs_core_stats_t st; bs_core_get_stats(e->core, &st);
    return st.standin_fallbacks;
}

static void draw_cold_burst(vk_test_env_t *e, uint32_t img, uint32_t store_op,
                            uint32_t id_base, uint32_t salt, int add_bda_cap) {
    uint32_t spv[90], wc = add_bda_cap ? 90u : 88u;
    for (uint32_t k = 0u; k < 8u; k++) {
        patch_fs_bda(spv, 0x3e000000u + ((salt + k) & 0xFFFFFu), add_bda_cap);
        vk_test_upload_shader(e, id_base + k, spv, wc);
        vk_test_create_gfx_pso(e, id_base + k, 0u, 1u, id_base + k, 37u, 64u, 64u);
    }
    uint8_t cb_buf[4096]; vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cb_buf, (uint32_t)sizeof(cb_buf));
    vk_wire_dyn_att_t a = vk_test_dyn_att(img, 37u, 64u, 64u, 1u, store_op);
    vk_cb_begin_dyn(&cb, 64u, 64u, 1u, 0u, 0u, &a);
    vk_cb_set_vp_sc(&cb, 64u, 64u);
    for (uint32_t k = 0u; k < 8u; k++) { vk_cb_bind_pipe(&cb, id_base + k, 0u); vk_cb_draw(&cb, 3u, 1u); }
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u); vk_test_flush_pipelines(e);
}

static const uint32_t kSsboWriteFsSpv[162] = {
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

static uint64_t run_mixed_ssbo_pass(vk_test_env_t *e, uint32_t salt, uint32_t *out_ssbo) {
    vk_test_upload_shader(e, 3u, kSsboWriteFsSpv, 162u);
    vk_test_create_buf(e, 50u, 50u, 256u);
    vk_test_create_dsl_pl_1b(e, 50u, 7u, 1u, 0x10u);
    vk_test_alloc_ds(e, 50u, 50u); vk_test_write_ds_buf(e, 50u, 0u, 7u, 50u, 256u);
    uint32_t *ssbo = (uint32_t *)e->vk->map_buffer_uma(e->vk->ctx, 50u, NULL);
    *ssbo = 0u;
    vk_test_create_gfx_pso(e, 55u, 50u, 1u, 3u, 37u, 64u, 64u);
    uint64_t s0 = get_si(e);
    uint32_t spv[90];
    for (uint32_t k = 0u; k < 8u; k++) {
        patch_fs_bda(spv, 0x3e400000u + ((salt + k) & 0xFFFFFu), 0);
        vk_test_upload_shader(e, 60u + k, spv, 88u);
        vk_test_create_gfx_pso(e, 60u + k, 0u, 1u, 60u + k, 37u, 64u, 64u);
    }
    uint8_t cb_buf[4096]; vk_cb_t cb; vk_cb_init(&cb, e->mem, cb_buf, (uint32_t)sizeof(cb_buf));
    vk_wire_dyn_att_t a10 = vk_test_dyn_att(10u, 37u, 64u, 64u, 1u, 0u);
    vk_cb_begin_dyn(&cb, 64u, 64u, 1u, 0u, 0u, &a10); vk_cb_set_vp_sc(&cb, 64u, 64u);
    vk_cb_bind_pipe(&cb, 55u, 0u); vk_cb_bind_ds(&cb, 0u, 50u, 50u, 0u); vk_cb_draw(&cb, 3u, 1u);
    for (uint32_t k = 0u; k < 8u; k++) { vk_cb_bind_pipe(&cb, 60u + k, 0u); vk_cb_draw(&cb, 3u, 1u); }
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u); vk_test_flush_pipelines(e);
    *out_ssbo = *ssbo;
    return get_si(e) - s0;
}

static uint64_t run_ring_wrap_gen2(vk_test_env_t *e, uint32_t salt) {
    const uint32_t fmts[9] = { 37u, 44u, 97u, 83u, 100u, 9u, 16u, 64u, 76u };
    uint32_t wid = 120u;
    for (uint32_t i = 0u; i < 9u && wid < 185u; i++) {
        for (uint32_t j = 0u; j < 9u && wid < 185u; j++) {
            vk_wire_gfx_pipe_desc_t gp; bs_mem_zero(e->mem, &gp, sizeof(gp));
            gp.vgpso_id = wid++; gp.vs_mod_id = 1u; gp.fs_mod_id = 2u;
            gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
            gp.has_vp = 1u; gp.vp_w = 64.0f; gp.vp_h = 64.0f; gp.vp_max_z = 1.0f;
            gp.has_sc = 1u; gp.sc_w = 64u; gp.sc_h = 64u;
            gp.has_dyn_ren = 1u; gp.dyn_color_count = 2u;
            gp.dyn_color_formats[0] = fmts[i]; gp.dyn_color_formats[1] = fmts[j];
            gp.has_blend = 1u; gp.blend_att_count = 2u;
            gp.blend_atts[0].color_write_mask = 0xFu; gp.blend_atts[1].color_write_mask = 0xFu;
            vk_test_create_gfx_pso_desc(e, &gp);
        }
    }
    vk_test_flush_pipelines(e);
    uint64_t s0 = get_si(e);
    draw_cold_burst(e, 10u, 0u, 200u, salt + 48u, 0);
    return get_si(e) - s0;
}

int main(void) {
    bs_os_setenv("BLACKSMITH_VK_STRICT", "0", 1); bs_os_setenv("BS_CORE_STRICT", "0", 1);
    bs_os_setenv("MTLF_VK_NO_STANDIN", "0", 1);   bs_os_setenv("MTLF_VK_IR_CACHE", "", 1);
    bs_os_setenv("MTLF_CORE_PSO_CACHE", "", 1);
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 8u * 1024u * 1024u)) return 1;
    vk_create_swapchain_pkt_t sc; bs_mem_zero(env.mem, &sc, sizeof(sc));
    sc.width = 64u; sc.height = 64u; sc.windowed = 1u; sc.vk_format = 44u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);
    const uint32_t u_rt = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                          VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    vk_test_create_img(&env, 10u, 64u, 64u, 37u, u_rt);
    vk_test_create_img(&env, 11u, 64u, 64u, 37u, u_rt);
    vk_test_create_img(&env, 12u, 64u, 64u, 37u, u_rt);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, 64u, 64u);
    vk_test_flush_pipelines(&env);
    for (uint32_t f = 0u; f < 6u; f++) {
        uint8_t cb_buf[1024]; vk_cb_t cb; vk_cb_init(&cb, env.mem, cb_buf, (uint32_t)sizeof(cb_buf));
        vk_wire_dyn_att_t a10 = vk_test_dyn_att(10u, 37u, 64u, 64u, 1u, 0u);
        vk_cb_begin_dyn(&cb, 64u, 64u, 1u, 0u, 0u, &a10); vk_cb_set_vp_sc(&cb, 64u, 64u);
        vk_cb_bind_pipe(&cb, 1u, 0u); vk_cb_draw(&cb, 3u, 1u); vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len); present_flip(&env);
    }
    uint32_t salt = (uint32_t)((bs_os_uptime_ns() >> 8) & 0x0007FFFFu);
    uint64_t s0 = get_si(&env); draw_cold_burst(&env, 10u, 0u, 20u, salt, 1);        uint64_t d_bda = get_si(&env) - s0;
    uint64_t s1 = get_si(&env); draw_cold_burst(&env, 11u, 0u, 30u, salt + 16u, 0);  uint64_t d_oneshot = get_si(&env) - s1;
    uint64_t s2 = get_si(&env); draw_cold_burst(&env, 12u, 1u, 40u, salt + 32u, 0);  uint64_t d_dc = get_si(&env) - s2;
    uint32_t got_ssbo = 0u;
    uint64_t d_mixed = run_mixed_ssbo_pass(&env, salt, &got_ssbo);
    uint64_t d_wrap  = run_ring_wrap_gen2(&env, salt);
    uint8_t px[4] = { 0 }; (void)vk_test_read_pixel(&env, 11u, 64u, 64u, 32u, 32u, px);
    vk_test_env_destroy(&env);
    int ok = (d_bda >= 1ull && d_oneshot == 0ull && px[1] == 255u && d_dc >= 1ull &&
              got_ssbo == 0x5EED4242u && d_mixed >= 1ull && d_wrap >= 1ull);
    printf("[%s] test_vk_standin_end2end_gpu (A..E): bda=%llu oneshot=%llu(px_g=%u) dc=%llu mixed=%llu(ssbo=0x%08x) wrap=%llu\n",
           ok ? "PASS" : "FAIL", (unsigned long long)d_bda, (unsigned long long)d_oneshot, px[1],
           (unsigned long long)d_dc, (unsigned long long)d_mixed, got_ssbo, (unsigned long long)d_wrap);
    return ok ? 0 : 1;
}
