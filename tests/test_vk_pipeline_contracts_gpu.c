/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_pipeline_contracts_gpu.c
 * Real Metal 4 GPU regression suite for subsys_vk / DirectAIR pipeline contracts:
 *   R18a: vk_transfer_exec preserves user push constants (buffer(29)) across scaled vkCmdBlitImage.
 *   R18b: vk_pass_prescan preserves pre-pass VB binding 11 (buffer(19)) across DRAW_INDIRECT_COUNT.
 *   R18c: ce_rt_translate_vk_instances logs loud error and aborts TLAS build on translation failure.
 *   R18d: ce_exec_tess_indirect_draws propagates gl_DrawID=1 on draw index 1.
 *   R18e: vk_pipe_cache locks cache UUID & disk version to BS_SMELTER_CACHE_EPOCH.
 *   R18f: Direct-mode VK_DT_ACCELERATION_STRUCTURE_KHR with bidx >= 32 routes through OVF buffer(28).
 *   R18h: IR cache 128 MiB default ring survival (>20 MiB churn), disk persistence, and stale UUID/ver rejection.
 *   R18j: P6F-5A-2 D/S feedback multi-draw barrier staging (R2) + point-mode depth bias (R1a/R1b).
 * 100% bs_mem* memory operations; public headers only.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_smelter.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_os.h"
#include "bs_nibbler.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_resource_contract.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define RG_UMA_POOL_BYTES (1u * 1024u * 1024u)
#define RG_RT_USAGE       (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC | \
                           VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_SAMPLED)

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

static int test_r18_confirmed_subsys_vk_bugs_gpu(void) {
    int fails = 0;

    /* R18a: Push constant preservation across non-1:1 vkCmdBlitImage */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        vk_test_create_img(&env, 982u, 16u, 16u, 37u, RG_RT_USAGE);
        vk_test_create_img(&env, 983u, 8u,  8u,  37u, RG_RT_USAGE);
        vk_test_create_img(&env, 984u, 16u, 16u, 37u, RG_RT_USAGE);

        rg_spv_b_t fs;
        rg_spv_init(&fs, 32u);
        RG_SPV(&fs, 17u, 1u); RG_SPV(&fs, 14u, 0u, 1u);
        RG_SPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 9u);
        RG_SPV(&fs, 16u, 4u, 7u);
        RG_SPV(&fs, 71u, 9u, 30u, 0u);
        RG_SPV(&fs, 71u, 10u, 2u);
        RG_SPV(&fs, 72u, 10u, 0u, 35u, 0u);
        RG_SPV(&fs, 19u, 2u); RG_SPV(&fs, 33u, 3u, 2u);
        RG_SPV(&fs, 22u, 6u, 32u); RG_SPV(&fs, 23u, 7u, 6u, 4u);
        RG_SPV(&fs, 32u, 8u, 3u, 7u); RG_SPV(&fs, 59u, 8u, 9u, 3u);
        RG_SPV(&fs, 30u, 10u, 7u);
        RG_SPV(&fs, 32u, 11u, 9u /* PushConstant */, 10u);
        RG_SPV(&fs, 59u, 11u, 12u, 9u);
        RG_SPV(&fs, 21u, 13u, 32u, 1u); RG_SPV(&fs, 43u, 13u, 14u, 0u);
        RG_SPV(&fs, 32u, 15u, 9u, 7u);
        RG_SPV(&fs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&fs, 248u, 5u);
        RG_SPV(&fs, 65u, 15u, 16u, 12u, 14u);
        RG_SPV(&fs, 61u, 7u, 17u, 16u);
        RG_SPV(&fs, 62u, 9u, 17u);
        RG_SPV0(&fs, 253u); RG_SPV0(&fs, 56u);

        vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
        vk_test_upload_shader(&env, 2u, fs.w, fs.n);
        vk_test_create_gfx_pso(&env, 1u, 0u, 1u, 2u, 37u, 16u, 16u);
        {
            vk_submit_cmdbuf_pkt_t boot_sb;
            bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
            env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);
        }
        vk_test_flush_pipelines(&env);

        uint8_t cbuf[1024];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 982u, 37u, 16u, 16u, blue);
        vk_cb_end_rp(&cb);
        struct { vk_cmd_push_const_t h; float rgba[4]; } pcc;
        bs_mem_zero(env.mem, &pcc, sizeof(pcc));
        pcc.h.h.op = VK_CMD_PUSH_CONST; pcc.h.h.size = (uint16_t)sizeof(pcc);
        pcc.h.byte_len = 16u; pcc.h.stage_flags = 0x10u;
        pcc.rgba[0] = 0.0f; pcc.rgba[1] = 1.0f; pcc.rgba[2] = 0.0f; pcc.rgba[3] = 1.0f;
        vk_cb_emit(&cb, &pcc, (uint32_t)sizeof(pcc));
        vk_cmd_blit_img_t bl;
        bs_mem_zero(env.mem, &bl, sizeof(bl));
        bl.h.op = VK_CMD_BLIT_IMG; bl.h.size = (uint16_t)sizeof(bl);
        bl.src_slot = 982u; bl.src_gen = 1u; bl.dst_slot = 983u; bl.dst_gen = 1u;
        bl.filter = 1u; bl.src_layer_count = 1u; bl.dst_layer_count = 1u;
        bl.src_x1 = 16; bl.src_y1 = 16; bl.src_z1 = 1;
        bl.dst_x1 = 8;  bl.dst_y1 = 8;  bl.dst_z1 = 1;
        vk_cb_emit(&cb, &bl, (uint32_t)sizeof(bl));
        const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 984u, 37u, 16u, 16u, red);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp_sc(&cb, 16u, 16u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        uint8_t px[4] = { 0 };
        int ok = vk_test_read_pixel(&env, 984u, 16u, 16u, 8u, 8u, px) &&
                 px[0] < 15u && px[1] > 240u && px[2] < 15u;
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18a_BLIT_PRESERVES_PUSH_CONST_GPU: px=(%u,%u,%u) exp=(0,255,0)\n",
                    px[0], px[1], px[2]);
            fails++;
        } else {
            printf("[PASS] R18a_BLIT_PRESERVES_PUSH_CONST_GPU: scaled blit preserved user push_const=(%u,%u,%u)\n",
                   px[0], px[1], px[2]);
        }
    }

    /* R18b: Pre-pass VB binding 11 (buffer(19)) preserved across vkCmdDrawIndirectCount prescan */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        vk_test_create_img(&env, 985u, 16u, 16u, 37u, RG_RT_USAGE);
        vk_test_create_buf(&env, 1u, 986u, 256u);
        vk_test_create_buf(&env, 2u, 987u, 1024u);
        vk_test_create_buf(&env, 3u, 988u, 64u);
        float *vbp = (float *)env.vk->map_buffer_uma(env.vk->ctx, 986u, NULL);
        if (vbp) {
            for (uint32_t v = 0u; v < 3u; v++) {
                vbp[v * 4u + 0u] = 0.0f; vbp[v * 4u + 1u] = 1.0f;
                vbp[v * 4u + 2u] = 0.0f; vbp[v * 4u + 3u] = 1.0f;
            }
        }
        uint32_t *indp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 987u, NULL);
        if (indp) {
            for (uint32_t k = 0u; k < 64u; k++) indp[k] = (k % 4u == 0u || k % 4u == 3u) ? 0x3F800000u : 0u;
        }
        uint32_t *cntp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 988u, NULL);
        if (cntp) cntp[0] = 0u;

        rg_spv_b_t vs, fs;
        rg_spv_init(&vs, 64u);
        RG_SPV(&vs, 17u, 1u); RG_SPV(&vs, 14u, 0u, 1u);
        RG_SPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u);
        RG_SPV(&vs, 71u, 10u, 11u, 42u);
        RG_SPV(&vs, 71u, 11u, 30u, 0u);
        RG_SPV(&vs, 71u, 12u, 11u, 0u);
        RG_SPV(&vs, 71u, 13u, 30u, 0u); RG_SPV(&vs, 71u, 13u, 14u);
        RG_SPV(&vs, 19u, 2u); RG_SPV(&vs, 33u, 3u, 2u);
        RG_SPV(&vs, 20u, 5u); RG_SPV(&vs, 21u, 6u, 32u, 1u); RG_SPV(&vs, 22u, 7u, 32u);
        RG_SPV(&vs, 23u, 8u, 7u, 4u);
        RG_SPV(&vs, 32u, 14u, 1u, 6u); RG_SPV(&vs, 32u, 15u, 1u, 8u); RG_SPV(&vs, 32u, 16u, 3u, 8u);
        RG_SPV(&vs, 43u, 6u, 20u, 0u); RG_SPV(&vs, 43u, 6u, 21u, 1u); RG_SPV(&vs, 43u, 6u, 22u, 2u);
        RG_SPV(&vs, 43u, 7u, 23u, 0xBF800000u); RG_SPV(&vs, 43u, 7u, 24u, 0x40400000u);
        RG_SPV(&vs, 43u, 7u, 25u, 0x00000000u); RG_SPV(&vs, 43u, 7u, 26u, 0x3F800000u);
        RG_SPV(&vs, 59u, 14u, 10u, 1u); RG_SPV(&vs, 59u, 15u, 11u, 1u);
        RG_SPV(&vs, 59u, 16u, 12u, 3u); RG_SPV(&vs, 59u, 16u, 13u, 3u);
        RG_SPV(&vs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&vs, 248u, 30u);
        RG_SPV(&vs, 61u, 6u, 31u, 10u);
        RG_SPV(&vs, 170u, 5u, 32u, 31u, 21u); RG_SPV(&vs, 170u, 5u, 33u, 31u, 22u);
        RG_SPV(&vs, 169u, 7u, 34u, 32u, 24u, 23u); RG_SPV(&vs, 169u, 7u, 35u, 33u, 24u, 23u);
        RG_SPV(&vs, 80u, 8u, 36u, 34u, 35u, 25u, 26u);
        RG_SPV(&vs, 62u, 12u, 36u);
        RG_SPV(&vs, 61u, 8u, 37u, 11u);
        RG_SPV(&vs, 62u, 13u, 37u);
        RG_SPV0(&vs, 253u); RG_SPV0(&vs, 56u);

        rg_spv_init(&fs, 24u);
        RG_SPV(&fs, 17u, 1u); RG_SPV(&fs, 14u, 0u, 1u);
        RG_SPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u);
        RG_SPV(&fs, 16u, 4u, 7u);
        RG_SPV(&fs, 71u, 10u, 30u, 0u); RG_SPV(&fs, 71u, 10u, 14u);
        RG_SPV(&fs, 71u, 11u, 30u, 0u);
        RG_SPV(&fs, 19u, 2u); RG_SPV(&fs, 33u, 3u, 2u);
        RG_SPV(&fs, 22u, 6u, 32u); RG_SPV(&fs, 23u, 7u, 6u, 4u);
        RG_SPV(&fs, 32u, 8u, 1u, 7u); RG_SPV(&fs, 32u, 9u, 3u, 7u);
        RG_SPV(&fs, 59u, 8u, 10u, 1u); RG_SPV(&fs, 59u, 9u, 11u, 3u);
        RG_SPV(&fs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&fs, 248u, 12u);
        RG_SPV(&fs, 61u, 7u, 13u, 10u); RG_SPV(&fs, 62u, 11u, 13u);
        RG_SPV0(&fs, 253u); RG_SPV0(&fs, 56u);

        vk_test_upload_shader(&env, 1u, vs.w, vs.n);
        vk_test_upload_shader(&env, 2u, fs.w, fs.n);
        vk_wire_gfx_pipe_desc_t pd;
        bs_mem_zero(env.mem, &pd, sizeof(pd));
        pd.vgpso_id = 1u; pd.vs_mod_id = 1u; pd.fs_mod_id = 2u;
        pd.topology = 3u; pd.sample_count = 1u; pd.dyn_state_mask = 3u;
        pd.has_vp = 1u; pd.vp_w = 16.0f; pd.vp_h = 16.0f; pd.vp_max_z = 1.0f;
        pd.has_sc = 1u; pd.sc_w = 16u; pd.sc_h = 16u;
        pd.has_dyn_ren = 1u; pd.dyn_color_count = 1u; pd.dyn_color_formats[0] = 37u;
        pd.has_blend = 1u; pd.blend_att_count = 1u; pd.blend_atts[0].color_write_mask = 0xFu;
        pd.vtx_bind_count = 1u;
        pd.vtx_binds[0].binding = 11u; pd.vtx_binds[0].stride = 16u; pd.vtx_binds[0].input_rate = 0u;
        pd.vtx_attr_count = 1u;
        pd.vtx_attrs[0].location = 0u; pd.vtx_attrs[0].binding = 11u;
        pd.vtx_attrs[0].vk_format = 109u; pd.vtx_attrs[0].offset = 0u;
        vk_test_create_gfx_pso_desc(&env, &pd);
        vk_test_flush_pipelines(&env);

        uint8_t cbuf[1024];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cmd_bind_vb_t bvb;
        bs_mem_zero(env.mem, &bvb, sizeof(bvb));
        bvb.h.op = VK_CMD_BIND_VB; bvb.h.size = (uint16_t)sizeof(bvb);
        bvb.slot = 986u; bvb.gen = 1u; bvb.binding = 11u;
        vk_cb_emit(&cb, &bvb, (uint32_t)sizeof(bvb));

        const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 985u, 37u, 16u, 16u, blue);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp_sc(&cb, 16u, 16u);
        vk_cmd_draw_indirect_count_t dic;
        bs_mem_zero(env.mem, &dic, sizeof(dic));
        dic.h.op = VK_CMD_DRAW_INDIRECT_COUNT; dic.h.size = (uint16_t)sizeof(dic);
        dic.buf_slot = 987u; dic.buf_gen = 1u;
        dic.cnt_slot = 988u; dic.cnt_gen = 1u;
        dic.max_draw_count = 20u; dic.stride = 16u;
        vk_cb_emit(&cb, &dic, (uint32_t)sizeof(dic));
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        uint8_t px[4] = { 0 };
        int ok = vk_test_read_pixel(&env, 985u, 16u, 16u, 8u, 8u, px) &&
                 px[0] < 15u && px[1] > 240u && px[2] < 15u;
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18b_PRESCAN_PRESERVES_PREPASS_VB11_GPU: px=(%u,%u,%u) exp=(0,255,0)\n",
                    px[0], px[1], px[2]);
            fails++;
        } else {
            printf("[PASS] R18b_PRESCAN_PRESERVES_PREPASS_VB11_GPU: pre-pass VB11 preserved across DRAW_IND_CNT=(%u,%u,%u)\n",
                   px[0], px[1], px[2]);
        }
    }

    /* R18b2: Live DRAW_INDIRECT_COUNT (cnt=1, max=20, plain_icb) reads pre-pass VB14 (buffer(22)) cleanly */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        vk_test_create_img(&env, 985u, 16u, 16u, 37u, RG_RT_USAGE);
        vk_test_create_buf(&env, 1u, 986u, 256u);  /* VB14 = GREEN */
        vk_test_create_buf(&env, 2u, 987u, 1024u); /* indirect args: 1 live draw (3,1,0,0) */
        vk_test_create_buf(&env, 3u, 988u, 64u);   /* count = 1 */
        float *vbp = (float *)env.vk->map_buffer_uma(env.vk->ctx, 986u, NULL);
        if (vbp) {
            for (uint32_t v = 0u; v < 3u; v++) {
                vbp[v * 4u + 0u] = 0.0f; vbp[v * 4u + 1u] = 1.0f;
                vbp[v * 4u + 2u] = 0.0f; vbp[v * 4u + 3u] = 1.0f;
            }
        }
        uint32_t *indp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 987u, NULL);
        if (indp) {
            bs_mem_zero(env.mem, indp, 1024u);
            indp[0] = 3u; indp[1] = 1u; indp[2] = 0u; indp[3] = 0u;
        }
        uint32_t *cntp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 988u, NULL);
        if (cntp) cntp[0] = 1u;

        /* VS reading VertexIndex + pull-vertex VB14 (buffer(22), clobbered by IND_CLAMP inline pc!) */
        rg_spv_b_t vs, fs;
        rg_spv_init(&vs, 64u);
        RG_SPV(&vs, 17u, 1u); RG_SPV(&vs, 14u, 0u, 1u);
        RG_SPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u);
        RG_SPV(&vs, 71u, 10u, 11u, 42u);
        RG_SPV(&vs, 71u, 11u, 30u, 0u);
        RG_SPV(&vs, 71u, 12u, 11u, 0u);
        RG_SPV(&vs, 71u, 13u, 30u, 0u); RG_SPV(&vs, 71u, 13u, 14u);
        RG_SPV(&vs, 19u, 2u); RG_SPV(&vs, 33u, 3u, 2u);
        RG_SPV(&vs, 20u, 5u); RG_SPV(&vs, 21u, 6u, 32u, 1u); RG_SPV(&vs, 22u, 7u, 32u);
        RG_SPV(&vs, 23u, 8u, 7u, 4u);
        RG_SPV(&vs, 32u, 14u, 1u, 6u); RG_SPV(&vs, 32u, 15u, 1u, 8u); RG_SPV(&vs, 32u, 16u, 3u, 8u);
        RG_SPV(&vs, 43u, 6u, 20u, 0u); RG_SPV(&vs, 43u, 6u, 21u, 1u); RG_SPV(&vs, 43u, 6u, 22u, 2u);
        RG_SPV(&vs, 43u, 7u, 23u, 0xBF800000u); RG_SPV(&vs, 43u, 7u, 24u, 0x40400000u);
        RG_SPV(&vs, 43u, 7u, 25u, 0x00000000u); RG_SPV(&vs, 43u, 7u, 26u, 0x3F800000u);
        RG_SPV(&vs, 59u, 14u, 10u, 1u); RG_SPV(&vs, 59u, 15u, 11u, 1u);
        RG_SPV(&vs, 59u, 16u, 12u, 3u); RG_SPV(&vs, 59u, 16u, 13u, 3u);
        RG_SPV(&vs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&vs, 248u, 30u);
        RG_SPV(&vs, 61u, 6u, 31u, 10u);
        RG_SPV(&vs, 170u, 5u, 32u, 31u, 21u); RG_SPV(&vs, 170u, 5u, 33u, 31u, 22u);
        RG_SPV(&vs, 169u, 7u, 34u, 32u, 24u, 23u); RG_SPV(&vs, 169u, 7u, 35u, 33u, 24u, 23u);
        RG_SPV(&vs, 80u, 8u, 36u, 34u, 35u, 25u, 26u);
        RG_SPV(&vs, 62u, 12u, 36u);
        RG_SPV(&vs, 61u, 8u, 37u, 11u);
        RG_SPV(&vs, 62u, 13u, 37u);
        RG_SPV0(&vs, 253u); RG_SPV0(&vs, 56u);

        rg_spv_init(&fs, 24u);
        RG_SPV(&fs, 17u, 1u); RG_SPV(&fs, 14u, 0u, 1u);
        RG_SPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u);
        RG_SPV(&fs, 16u, 4u, 7u);
        RG_SPV(&fs, 71u, 10u, 30u, 0u); RG_SPV(&fs, 71u, 10u, 14u);
        RG_SPV(&fs, 71u, 11u, 30u, 0u);
        RG_SPV(&fs, 19u, 2u); RG_SPV(&fs, 33u, 3u, 2u);
        RG_SPV(&fs, 22u, 6u, 32u); RG_SPV(&fs, 23u, 7u, 6u, 4u);
        RG_SPV(&fs, 32u, 8u, 1u, 7u); RG_SPV(&fs, 32u, 9u, 3u, 7u);
        RG_SPV(&fs, 59u, 8u, 10u, 1u); RG_SPV(&fs, 59u, 9u, 11u, 3u);
        RG_SPV(&fs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&fs, 248u, 12u);
        RG_SPV(&fs, 61u, 7u, 13u, 10u); RG_SPV(&fs, 62u, 11u, 13u);
        RG_SPV0(&fs, 253u); RG_SPV0(&fs, 56u);

        vk_test_upload_shader(&env, 1u, vs.w, vs.n);
        vk_test_upload_shader(&env, 2u, fs.w, fs.n);
        vk_wire_gfx_pipe_desc_t pd;
        bs_mem_zero(env.mem, &pd, sizeof(pd));
        pd.vgpso_id = 1u; pd.vs_mod_id = 1u; pd.fs_mod_id = 2u;
        pd.topology = 3u; pd.sample_count = 1u; pd.dyn_state_mask = 3u;
        pd.has_vp = 1u; pd.vp_w = 16.0f; pd.vp_h = 16.0f; pd.vp_max_z = 1.0f;
        pd.has_sc = 1u; pd.sc_w = 16u; pd.sc_h = 16u;
        pd.has_dyn_ren = 1u; pd.dyn_color_count = 1u; pd.dyn_color_formats[0] = 37u;
        pd.has_blend = 1u; pd.blend_att_count = 1u; pd.blend_atts[0].color_write_mask = 0xFu;
        pd.vtx_bind_count = 1u;
        pd.vtx_binds[0].binding = 14u; pd.vtx_binds[0].stride = 16u; pd.vtx_binds[0].input_rate = 0u;
        pd.vtx_attr_count = 1u;
        pd.vtx_attrs[0].location = 0u; pd.vtx_attrs[0].binding = 14u;
        pd.vtx_attrs[0].vk_format = 109u; pd.vtx_attrs[0].offset = 0u;
        vk_test_create_gfx_pso_desc(&env, &pd);
        vk_test_flush_pipelines(&env);

        uint8_t cbuf[1024];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cmd_bind_vb_t bvb;
        bs_mem_zero(env.mem, &bvb, sizeof(bvb));
        bvb.h.op = VK_CMD_BIND_VB; bvb.h.size = (uint16_t)sizeof(bvb);
        bvb.slot = 986u; bvb.gen = 1u; bvb.binding = 14u;
        vk_cb_emit(&cb, &bvb, (uint32_t)sizeof(bvb));
        const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 985u, 37u, 16u, 16u, blue);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp_sc(&cb, 16u, 16u);
        vk_cmd_draw_indirect_count_t dic;
        bs_mem_zero(env.mem, &dic, sizeof(dic));
        dic.h.op = VK_CMD_DRAW_INDIRECT_COUNT; dic.h.size = (uint16_t)sizeof(dic);
        dic.buf_slot = 987u; dic.buf_gen = 1u;
        dic.cnt_slot = 988u; dic.cnt_gen = 1u;
        dic.max_draw_count = 20u; dic.stride = 16u;
        vk_cb_emit(&cb, &dic, (uint32_t)sizeof(dic));
        vk_cb_end_rp(&cb);
        /* Warmup pass boots async VK_JOB_BOOT_IND_CLAMP, then flush before real measurement pass. */
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);
        vk_test_flush_pipelines(&env);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        uint8_t px[4] = { 0 };
        int ok = vk_test_read_pixel(&env, 985u, 16u, 16u, 8u, 8u, px) &&
                 px[0] < 15u && px[1] > 240u && px[2] < 15u;
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18b2_LIVE_IND_CNT_PRESERVES_VB14_GPU: px=(%u,%u,%u) exp=(0,255,0)\n",
                    px[0], px[1], px[2]);
            fails++;
        } else {
            printf("[PASS] R18b2_LIVE_IND_CNT_PRESERVES_VB14_GPU: live DRAW_IND_CNT read pre-pass VB14=(%u,%u,%u)\n",
                   px[0], px[1], px[2]);
        }
    }

    /* R18c: ce_rt_translate_vk_instances MUST log loud error & abort TLAS build on failure */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        bs_core_set_nibbler_mode(env.core, BS_NIBBLER_CAPTURE);
        bs_nibbler_t *nib = bs_core_get_nibbler(env.core);
        vk_test_create_buf(&env, 1u, 989u, 256u);

        uint8_t cbuf[4096];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cmd_rt_op_t rop;
        bs_mem_zero(env.mem, &rop, sizeof(rop));
        rop.h.op = VK_CMD_RT_OP; rop.h.size = (uint16_t)sizeof(rop);
        rop.op = VK_RT_OP_BUILD; rop.dst_as_slot = 1u; rop.dst_as_gen = 1u;
        rop.build_desc.is_tlas = 1u;
        rop.build_desc.inst_buf_slot = 989u; rop.build_desc.inst_buf_gen = 1u;
        rop.build_desc.inst_count = 0x08000000u;
        rop.build_desc.reserved = VK_RT_BUILD_FLAG_VK_INSTANCES;
        vk_cb_emit(&cb, &rop, (uint32_t)sizeof(rop));
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        bs_nibbler_flush(nib);
        bs_nibbler_stats_t nst;
        bs_mem_zero(env.mem, &nst, sizeof(nst));
        bs_nibbler_get_stats(nib, "subsys.vk", &nst);
        vk_test_env_destroy(&env);

        int ok = (!cb.overflow && nst.total_drained >= 1ull && nst.log_lines_emitted >= 1ull);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18c_RT_TRANSLATE_NO_RAW_FALLBACK: expected Nibbler fault, drained=%llu lines=%llu\n",
                    (unsigned long long)nst.total_drained, (unsigned long long)nst.log_lines_emitted);
            fails++;
        } else {
            printf("[PASS] R18c_RT_TRANSLATE_NO_RAW_FALLBACK: failed TLAS translate emitted Nibbler fault & aborted cleanly (drained=%llu)\n",
                   (unsigned long long)nst.total_drained);
        }
    }

    /* R18d: ce_exec_tess_indirect_draws propagates gl_DrawID=1 on draw 1 */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        vk_test_create_img(&env, 990u, 16u, 16u, 37u, RG_RT_USAGE);
        vk_test_create_buf(&env, 1u, 991u, 256u);
        uint32_t *ind = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 991u, NULL);
        if (ind) {
            ind[0] = 0u; ind[1] = 1u; ind[2] = 0u; ind[3] = 0u;
            ind[4] = 3u; ind[5] = 1u; ind[6] = 0u; ind[7] = 0u;
        }
        rg_spv_b_t vs, tcs, tes, fs;
        rg_spv_init(&vs, 64u);
        RG_SPV(&vs, 17u, 1u); RG_SPV(&vs, 17u, 4427u);
        RG_SPV(&vs, 14u, 0u, 1u);
        RG_SPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u);
        RG_SPV(&vs, 71u, 10u, 11u, 42u);
        RG_SPV(&vs, 71u, 11u, 11u, 4426u);
        RG_SPV(&vs, 71u, 12u, 11u, 0u);
        RG_SPV(&vs, 71u, 13u, 30u, 0u);
        RG_SPV(&vs, 19u, 2u); RG_SPV(&vs, 33u, 3u, 2u);
        RG_SPV(&vs, 20u, 5u); RG_SPV(&vs, 21u, 6u, 32u, 1u); RG_SPV(&vs, 22u, 7u, 32u);
        RG_SPV(&vs, 23u, 8u, 7u, 4u);
        RG_SPV(&vs, 32u, 14u, 1u, 6u); RG_SPV(&vs, 32u, 15u, 3u, 8u);
        RG_SPV(&vs, 43u, 6u, 20u, 0u); RG_SPV(&vs, 43u, 6u, 21u, 1u); RG_SPV(&vs, 43u, 6u, 22u, 2u);
        RG_SPV(&vs, 43u, 7u, 23u, 0xBF800000u); RG_SPV(&vs, 43u, 7u, 24u, 0x40400000u);
        RG_SPV(&vs, 43u, 7u, 25u, 0x00000000u); RG_SPV(&vs, 43u, 7u, 26u, 0x3F800000u);
        RG_SPV(&vs, 44u, 8u, 27u, 25u, 26u, 25u, 26u);
        RG_SPV(&vs, 44u, 8u, 28u, 26u, 25u, 25u, 26u);
        RG_SPV(&vs, 59u, 14u, 10u, 1u); RG_SPV(&vs, 59u, 14u, 11u, 1u);
        RG_SPV(&vs, 59u, 15u, 12u, 3u); RG_SPV(&vs, 59u, 15u, 13u, 3u);
        RG_SPV(&vs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&vs, 248u, 30u);
        RG_SPV(&vs, 61u, 6u, 31u, 10u);
        RG_SPV(&vs, 170u, 5u, 32u, 31u, 21u); RG_SPV(&vs, 170u, 5u, 33u, 31u, 22u);
        RG_SPV(&vs, 169u, 7u, 34u, 32u, 24u, 23u); RG_SPV(&vs, 169u, 7u, 35u, 33u, 24u, 23u);
        RG_SPV(&vs, 80u, 8u, 36u, 34u, 35u, 25u, 26u);
        RG_SPV(&vs, 62u, 12u, 36u);
        RG_SPV(&vs, 61u, 6u, 37u, 11u);
        RG_SPV(&vs, 170u, 5u, 38u, 37u, 21u);
        RG_SPV(&vs, 169u, 8u, 39u, 38u, 27u, 28u);
        RG_SPV(&vs, 62u, 13u, 39u);
        RG_SPV0(&vs, 253u); RG_SPV0(&vs, 56u);

        rg_spv_init(&tcs, 64u);
        RG_SPV(&tcs, 17u, 1u); RG_SPV(&tcs, 17u, 10u);
        RG_SPV(&tcs, 14u, 0u, 1u);
        RG_SPV(&tcs, 15u, 1u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u, 14u, 15u, 16u);
        RG_SPV(&tcs, 16u, 4u, 26u, 3u);
        RG_SPV(&tcs, 71u, 10u, 11u, 8u);
        RG_SPV(&tcs, 71u, 11u, 11u, 0u);
        RG_SPV(&tcs, 71u, 12u, 30u, 0u);
        RG_SPV(&tcs, 71u, 13u, 11u, 0u);
        RG_SPV(&tcs, 71u, 14u, 30u, 0u);
        RG_SPV(&tcs, 71u, 15u, 11u, 11u); RG_SPV(&tcs, 71u, 15u, 13u);
        RG_SPV(&tcs, 71u, 16u, 11u, 12u); RG_SPV(&tcs, 71u, 16u, 13u);
        RG_SPV(&tcs, 19u, 2u); RG_SPV(&tcs, 33u, 3u, 2u);
        RG_SPV(&tcs, 21u, 5u, 32u, 1u); RG_SPV(&tcs, 22u, 6u, 32u); RG_SPV(&tcs, 23u, 7u, 6u, 4u);
        RG_SPV(&tcs, 21u, 8u, 32u, 0u);
        RG_SPV(&tcs, 43u, 8u, 20u, 3u); RG_SPV(&tcs, 43u, 8u, 21u, 4u); RG_SPV(&tcs, 43u, 8u, 22u, 2u);
        RG_SPV(&tcs, 28u, 23u, 7u, 20u);
        RG_SPV(&tcs, 28u, 24u, 6u, 21u);
        RG_SPV(&tcs, 28u, 25u, 6u, 22u);
        RG_SPV(&tcs, 32u, 26u, 1u, 5u); RG_SPV(&tcs, 32u, 27u, 1u, 23u); RG_SPV(&tcs, 32u, 28u, 3u, 23u);
        RG_SPV(&tcs, 32u, 29u, 3u, 24u); RG_SPV(&tcs, 32u, 30u, 3u, 25u);
        RG_SPV(&tcs, 32u, 31u, 1u, 7u); RG_SPV(&tcs, 32u, 32u, 3u, 7u); RG_SPV(&tcs, 32u, 33u, 3u, 6u);
        RG_SPV(&tcs, 43u, 5u, 34u, 0u); RG_SPV(&tcs, 43u, 5u, 35u, 1u); RG_SPV(&tcs, 43u, 5u, 36u, 2u);
        RG_SPV(&tcs, 43u, 6u, 37u, 0x3F800000u);
        RG_SPV(&tcs, 59u, 26u, 10u, 1u); RG_SPV(&tcs, 59u, 27u, 11u, 1u); RG_SPV(&tcs, 59u, 27u, 12u, 1u);
        RG_SPV(&tcs, 59u, 28u, 13u, 3u); RG_SPV(&tcs, 59u, 28u, 14u, 3u);
        RG_SPV(&tcs, 59u, 29u, 15u, 3u); RG_SPV(&tcs, 59u, 30u, 16u, 3u);
        RG_SPV(&tcs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&tcs, 248u, 40u);
        RG_SPV(&tcs, 61u, 5u, 41u, 10u);
        RG_SPV(&tcs, 65u, 31u, 42u, 11u, 41u); RG_SPV(&tcs, 61u, 7u, 43u, 42u);
        RG_SPV(&tcs, 65u, 32u, 44u, 13u, 41u); RG_SPV(&tcs, 62u, 44u, 43u);
        RG_SPV(&tcs, 65u, 31u, 45u, 12u, 41u); RG_SPV(&tcs, 61u, 7u, 46u, 45u);
        RG_SPV(&tcs, 65u, 32u, 47u, 14u, 41u); RG_SPV(&tcs, 62u, 47u, 46u);
        RG_SPV(&tcs, 65u, 33u, 48u, 15u, 34u); RG_SPV(&tcs, 62u, 48u, 37u);
        RG_SPV(&tcs, 65u, 33u, 49u, 15u, 35u); RG_SPV(&tcs, 62u, 49u, 37u);
        RG_SPV(&tcs, 65u, 33u, 50u, 15u, 36u); RG_SPV(&tcs, 62u, 50u, 37u);
        RG_SPV(&tcs, 65u, 33u, 51u, 16u, 34u); RG_SPV(&tcs, 62u, 51u, 37u);
        RG_SPV0(&tcs, 253u); RG_SPV0(&tcs, 56u);

        rg_spv_init(&tes, 64u);
        RG_SPV(&tes, 17u, 1u); RG_SPV(&tes, 17u, 10u);
        RG_SPV(&tes, 14u, 0u, 1u);
        RG_SPV(&tes, 15u, 2u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u, 14u);
        RG_SPV(&tes, 16u, 4u, 22u /* Triangles */); RG_SPV(&tes, 16u, 4u, 1u); RG_SPV(&tes, 16u, 4u, 5u);
        RG_SPV(&tes, 71u, 10u, 11u, 13u);
        RG_SPV(&tes, 71u, 11u, 11u, 0u);
        RG_SPV(&tes, 71u, 12u, 30u, 0u);
        RG_SPV(&tes, 71u, 13u, 11u, 0u);
        RG_SPV(&tes, 71u, 14u, 30u, 0u); RG_SPV(&tes, 71u, 14u, 14u);
        RG_SPV(&tes, 19u, 2u); RG_SPV(&tes, 33u, 3u, 2u);
        RG_SPV(&tes, 21u, 5u, 32u, 1u); RG_SPV(&tes, 22u, 6u, 32u);
        RG_SPV(&tes, 23u, 7u, 6u, 3u); RG_SPV(&tes, 23u, 8u, 6u, 4u);
        RG_SPV(&tes, 21u, 9u, 32u, 0u); RG_SPV(&tes, 43u, 9u, 20u, 3u);
        RG_SPV(&tes, 28u, 21u, 8u, 20u);
        RG_SPV(&tes, 32u, 22u, 1u, 7u); RG_SPV(&tes, 32u, 23u, 1u, 21u);
        RG_SPV(&tes, 32u, 24u, 1u, 8u); RG_SPV(&tes, 32u, 25u, 3u, 8u);
        RG_SPV(&tes, 43u, 5u, 26u, 0u); RG_SPV(&tes, 43u, 5u, 27u, 1u); RG_SPV(&tes, 43u, 5u, 28u, 2u);
        RG_SPV(&tes, 59u, 22u, 10u, 1u); RG_SPV(&tes, 59u, 23u, 11u, 1u); RG_SPV(&tes, 59u, 23u, 12u, 1u);
        RG_SPV(&tes, 59u, 25u, 13u, 3u); RG_SPV(&tes, 59u, 25u, 14u, 3u);
        RG_SPV(&tes, 54u, 2u, 4u, 0u, 3u); RG_SPV(&tes, 248u, 30u);
        RG_SPV(&tes, 61u, 7u, 31u, 10u);
        RG_SPV(&tes, 81u, 6u, 32u, 31u, 0u); RG_SPV(&tes, 81u, 6u, 33u, 31u, 1u); RG_SPV(&tes, 81u, 6u, 34u, 31u, 2u);
        RG_SPV(&tes, 65u, 24u, 35u, 11u, 26u); RG_SPV(&tes, 61u, 8u, 36u, 35u);
        RG_SPV(&tes, 65u, 24u, 37u, 11u, 27u); RG_SPV(&tes, 61u, 8u, 38u, 37u);
        RG_SPV(&tes, 65u, 24u, 39u, 11u, 28u); RG_SPV(&tes, 61u, 8u, 40u, 39u);
        RG_SPV(&tes, 142u, 8u, 41u, 36u, 32u);
        RG_SPV(&tes, 142u, 8u, 42u, 38u, 33u);
        RG_SPV(&tes, 142u, 8u, 43u, 40u, 34u);
        RG_SPV(&tes, 129u, 8u, 44u, 41u, 42u); RG_SPV(&tes, 129u, 8u, 45u, 44u, 43u);
        RG_SPV(&tes, 62u, 13u, 45u);
        RG_SPV(&tes, 65u, 24u, 46u, 12u, 26u); RG_SPV(&tes, 61u, 8u, 47u, 46u);
        RG_SPV(&tes, 62u, 14u, 47u);
        RG_SPV0(&tes, 253u); RG_SPV0(&tes, 56u);

        rg_spv_init(&fs, 24u);
        RG_SPV(&fs, 17u, 1u); RG_SPV(&fs, 14u, 0u, 1u);
        RG_SPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u);
        RG_SPV(&fs, 16u, 4u, 7u);
        RG_SPV(&fs, 71u, 10u, 30u, 0u); RG_SPV(&fs, 71u, 10u, 14u);
        RG_SPV(&fs, 71u, 11u, 30u, 0u);
        RG_SPV(&fs, 19u, 2u); RG_SPV(&fs, 33u, 3u, 2u);
        RG_SPV(&fs, 22u, 6u, 32u); RG_SPV(&fs, 23u, 7u, 6u, 4u);
        RG_SPV(&fs, 32u, 8u, 1u, 7u); RG_SPV(&fs, 32u, 9u, 3u, 7u);
        RG_SPV(&fs, 59u, 8u, 10u, 1u); RG_SPV(&fs, 59u, 9u, 11u, 3u);
        RG_SPV(&fs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&fs, 248u, 12u);
        RG_SPV(&fs, 61u, 7u, 13u, 10u); RG_SPV(&fs, 62u, 11u, 13u);
        RG_SPV0(&fs, 253u); RG_SPV0(&fs, 56u);

        vk_test_upload_shader(&env, 1u, vs.w, vs.n);
        vk_test_upload_shader(&env, 2u, tcs.w, tcs.n);
        vk_test_upload_shader(&env, 3u, tes.w, tes.n);
        vk_test_upload_shader(&env, 4u, fs.w, fs.n);
        vk_wire_gfx_pipe_desc_t tpd;
        bs_mem_zero(env.mem, &tpd, sizeof(tpd));
        tpd.vgpso_id = 1u; tpd.vs_mod_id = 1u; tpd.tcs_mod_id = 2u; tpd.tes_mod_id = 3u; tpd.fs_mod_id = 4u;
        tpd.topology = 10u /* VK_PRIMITIVE_TOPOLOGY_PATCH_LIST */; tpd.patch_control_points = 3u;
        tpd.sample_count = 1u; tpd.dyn_state_mask = 3u;
        tpd.has_vp = 1u; tpd.vp_w = 16.0f; tpd.vp_h = 16.0f; tpd.vp_max_z = 1.0f;
        tpd.has_sc = 1u; tpd.sc_w = 16u; tpd.sc_h = 16u;
        tpd.has_dyn_ren = 1u; tpd.dyn_color_count = 1u; tpd.dyn_color_formats[0] = 37u;
        tpd.has_blend = 1u; tpd.blend_att_count = 1u; tpd.blend_atts[0].color_write_mask = 0xFu;
        vk_test_create_gfx_pso_desc(&env, &tpd);
        vk_test_flush_pipelines(&env);

        uint8_t cbuf[512];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 990u, 37u, 16u, 16u, blue);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_set_vp_sc(&cb, 16u, 16u);
        vk_cmd_draw_indexed_indirect_t di;
        bs_mem_zero(env.mem, &di, sizeof(di));
        di.h.op = VK_CMD_DRAW_INDIRECT; di.h.size = (uint16_t)sizeof(di);
        di.buf_slot = 991u; di.buf_gen = 1u; di.draw_count = 2u; di.stride = 16u;
        vk_cb_emit(&cb, &di, (uint32_t)sizeof(di));
        vk_cb_end_rp(&cb);
        /* Warmup pass boots async VK_JOB_BOOT_TESS_IND, then flush before real measurement pass. */
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);
        vk_test_flush_pipelines(&env);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        uint8_t px[4] = { 0 };
        int ok = vk_test_read_pixel(&env, 990u, 16u, 16u, 8u, 8u, px) &&
                 px[0] < 15u && px[1] > 240u && px[2] < 15u;
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18d_TESS_INDIRECT_DRAW_ID_GPU: px=(%u,%u,%u) exp=(0,255,0)\n",
                    px[0], px[1], px[2]);
            fails++;
        } else {
            printf("[PASS] R18d_TESS_INDIRECT_DRAW_ID_GPU: multi-draw tess indirect gl_DrawID=1 -> GREEN=(%u,%u,%u)\n",
                   px[0], px[1], px[2]);
        }
    }

    /* R18e: Pipeline cache UUID locked to BS_SMELTER_CACHE_EPOCH (public wire query VK_ASK_PIPE_CACHE_DATA) */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }
        uint8_t zero64[64];
        bs_mem_zero(env.mem, zero64, sizeof(zero64));
        uint32_t boff = vk_test_uma_stage(&env, zero64, (uint32_t)sizeof(zero64));
        vk_ask_pkt_t ask;
        bs_mem_zero(env.mem, &ask, sizeof(ask));
        ask.qid = 18u; ask.query_type = VK_ASK_PIPE_CACHE_DATA;
        ask.arg0 = 64u; ask.arg1 = 1u /* empty_only */;
        ask.bulk_ref.offset = boff; ask.bulk_ref.length = 64u;
        vk_ans_cache_pkt_t ans;
        bs_mem_zero(env.mem, &ans, sizeof(ans));
        uint32_t alen = (uint32_t)sizeof(ans);
        env.vk->exec_op(env.vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, alen, &alen);
        const uint8_t *hdr = env.uma + boff;
        const uint8_t exp14 = (uint8_t)(0x04u + ((BS_SMELTER_CACHE_EPOCH >> 8) & 0xFFu));
        const uint8_t exp15 = (uint8_t)(BS_SMELTER_CACHE_EPOCH & 0xFFu);
        int ok = (ans.byte_size >= 32u && hdr[16 + 14] == exp14 && hdr[16 + 15] == exp15);
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18e_PIPE_CACHE_UUID_BUMP: bytes=%u uuid[14..15]=(0x%02x,0x%02x) exp=(0x%02x,0x%02x)\n",
                    ans.byte_size, hdr[30], hdr[31], exp14, exp15);
            fails++;
        } else {
            printf("[PASS] R18e_PIPE_CACHE_UUID_BUMP: public pipe cache UUID[14..15]=(0x%02x,0x%02x) == BS_SMELTER_CACHE_EPOCH(%u)\n",
                   hdr[30], hdr[31], (unsigned)BS_SMELTER_CACHE_EPOCH);
        }
    }

    /* R18f: Direct-mode VK_DT_ACCELERATION_STRUCTURE_KHR with bidx >= 32 routes via OVF buffer(28) */
    {
        setenv("MTLF_VK_NO_ARGBUF", "1", 1);
        vk_test_env_t env;
        int booted = vk_test_env_boot(&env, RG_UMA_POOL_BYTES);
        unsetenv("MTLF_VK_NO_ARGBUF");
        if (!booted) { vk_test_env_destroy(&env); return 1; }

        vk_test_create_buf(&env, 1u, 992u, 256u);  /* verts */
        vk_test_create_buf(&env, 2u, 993u, 65536u);/* scratch */
        vk_test_create_buf(&env, 3u, 994u, 256u);  /* metal instances */
        vk_test_create_buf(&env, 4u, 995u, 64u);   /* output SSBO */
        float *vp = (float *)env.vk->map_buffer_uma(env.vk->ctx, 992u, NULL);
        if (vp) {
            vp[0] = -2.0f; vp[1] = -2.0f; vp[2] = 1.0f;
            vp[3] =  2.0f; vp[4] = -2.0f; vp[5] = 1.0f;
            vp[6] =  0.0f; vp[7] =  2.0f; vp[8] = 1.0f;
        }
        uint32_t *outp = (uint32_t *)env.vk->map_buffer_uma(env.vk->ctx, 995u, NULL);
        if (outp) outp[0] = 0xDEADBEEFu;

        vk_rt_ctrl_pkt_t rc;
        bs_mem_zero(env.mem, &rc, sizeof(rc));
        rc.op = VK_RT_CTRL_CREATE_AS; rc.slot = 1u; rc.gen = 1u; rc.byte_size = 65536ull;
        env.vk->exec_op(env.vk->ctx, VK_KIND_RT_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);
        vk_test_track_as(&env, 1u);
        rc.slot = 2u;
        env.vk->exec_op(env.vk->ctx, VK_KIND_RT_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);
        vk_test_track_as(&env, 2u);

        bs_core_rt_instance_t inst;
        bs_mem_zero(env.mem, &inst, sizeof(inst));
        inst.blas_slot = 1u; inst.blas_gen = 1u; inst.mask = 0xFFu;
        inst.transform_4x3[0] = 1.0f; inst.transform_4x3[4] = 1.0f; inst.transform_4x3[8] = 1.0f;
        bs_mem_zero(env.mem, &rc, sizeof(rc));
        rc.op = VK_RT_CTRL_WRITE_INSTANCES; rc.dst_buf_slot = 994u; rc.dst_buf_gen = 1u; rc.count = 1u;
        rc.payload_ref.offset = vk_test_uma_stage(&env, &inst, (uint32_t)sizeof(inst));
        rc.payload_ref.length = (uint32_t)sizeof(inst);
        env.vk->exec_op(env.vk->ctx, VK_KIND_RT_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);

        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[25]; } dsl;
        bs_mem_zero(env.mem, &dsl, sizeof(dsl));
        dsl.h.dsl_id = 1u; dsl.h.decl_count = 25u;
        for (uint32_t bi = 0u; bi < 24u; bi++) {
            dsl.d[bi].binding = bi; dsl.d[bi].desc_type = 7u /* SSBO */;
            dsl.d[bi].count = 1u; dsl.d[bi].stage_flags = 0x20u;
        }
        dsl.d[24].binding = 24u; dsl.d[24].desc_type = 1000150000u /* ACCEL_STRUCT */;
        dsl.d[24].count = 1u; dsl.d[24].stage_flags = 0x20u;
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
        vk_test_write_ds_buf(&env, 1u, 0u, 7u, 995u, 64u);
        {
            vk_ds_write_ent_t we;
            bs_mem_zero(env.mem, &we, sizeof(we));
            we.ds_id = 1u; we.binding = 24u; we.desc_type = 1000150000u; we.slot = 2u; we.gen = 1u;
            vk_ds_update_pkt_t up;
            bs_mem_zero(env.mem, &up, sizeof(up));
            up.entry_count = 1u; up.total_bytes = (uint32_t)sizeof(we);
            up.data_ref.offset = vk_test_uma_stage(&env, &we, (uint32_t)sizeof(we));
            up.data_ref.length = (uint32_t)sizeof(we);
            env.vk->exec_op(env.vk->ctx, VK_KIND_DS_UPDATE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);
        }

        rg_spv_b_t cs;
        rg_spv_init(&cs, 64u);
        RG_SPV(&cs, 17u, 1u); RG_SPV(&cs, 17u, 4472u /* RayQueryKHR */);
        RG_SPV(&cs, 10u, 0x5F565053u, 0x5F52484Bu, 0x5F796172u, 0x72657571u, 0x00000079u);
        RG_SPV(&cs, 14u, 0u, 1u);
        RG_SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
        RG_SPV(&cs, 16u, 4u, 17u, 1u, 1u, 1u);
        RG_SPV(&cs, 71u, 11u, 2u); RG_SPV(&cs, 72u, 11u, 0u, 35u, 0u);
        RG_SPV(&cs, 71u, 13u, 34u, 0u); RG_SPV(&cs, 71u, 13u, 33u, 0u);
        RG_SPV(&cs, 71u, 16u, 34u, 0u); RG_SPV(&cs, 71u, 16u, 33u, 24u);
        RG_SPV(&cs, 19u, 2u); RG_SPV(&cs, 33u, 3u, 2u);
        RG_SPV(&cs, 20u, 5u); RG_SPV(&cs, 21u, 6u, 32u, 0u); RG_SPV(&cs, 22u, 7u, 32u);
        RG_SPV(&cs, 23u, 8u, 7u, 3u); RG_SPV(&cs, 21u, 9u, 32u, 1u);
        RG_SPV(&cs, 30u, 11u, 6u);
        RG_SPV(&cs, 32u, 12u, 12u, 11u); RG_SPV(&cs, 59u, 12u, 13u, 12u);
        RG_SPV(&cs, 32u, 14u, 12u, 6u);
        RG_SPV(&cs, 5341u, 15u);
        RG_SPV(&cs, 32u, 17u, 0u, 15u); RG_SPV(&cs, 59u, 17u, 16u, 0u);
        RG_SPV(&cs, 4472u, 18u); RG_SPV(&cs, 32u, 19u, 7u, 18u);
        RG_SPV(&cs, 43u, 9u, 20u, 0u);
        RG_SPV(&cs, 43u, 6u, 21u, 0u); RG_SPV(&cs, 43u, 6u, 22u, 0xFFu); RG_SPV(&cs, 43u, 6u, 29u, 1u);
        RG_SPV(&cs, 43u, 7u, 23u, 0x00000000u); RG_SPV(&cs, 43u, 7u, 24u, 0x3F800000u);
        RG_SPV(&cs, 43u, 7u, 25u, 0x3C23D70Au); RG_SPV(&cs, 43u, 7u, 26u, 0x41200000u);
        RG_SPV(&cs, 44u, 8u, 27u, 23u, 23u, 23u); RG_SPV(&cs, 44u, 8u, 28u, 23u, 23u, 24u);
        RG_SPV(&cs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs, 248u, 30u);
        RG_SPV(&cs, 59u, 19u, 31u, 7u);
        RG_SPV(&cs, 61u, 15u, 32u, 16u);
        RG_SPV(&cs, 4473u, 31u, 32u, 21u, 22u, 27u, 25u, 28u, 26u);
        RG_SPV(&cs, 4477u, 5u, 33u, 31u);
        RG_SPV(&cs, 4479u, 6u, 34u, 31u, 29u);
        RG_SPV(&cs, 65u, 14u, 35u, 13u, 20u);
        RG_SPV(&cs, 62u, 35u, 34u);
        RG_SPV0(&cs, 253u); RG_SPV0(&cs, 56u);

        vk_test_upload_shader(&env, 1u, cs.w, cs.n);
        vk_test_create_compute_pso(&env, 1u, 1u, 1u);
        {
            vk_submit_cmdbuf_pkt_t boot_sb;
            bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
            env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);
        }
        vk_test_flush_pipelines(&env);

        uint8_t cbuf[8192];
        vk_cb_t cb;
        vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cmd_rt_op_t b1, b2;
        bs_mem_zero(env.mem, &b1, sizeof(b1));
        b1.h.op = VK_CMD_RT_OP; b1.h.size = (uint16_t)sizeof(b1);
        b1.op = VK_RT_OP_BUILD; b1.dst_as_slot = 1u; b1.dst_as_gen = 1u;
        b1.scratch_buf_slot = 993u; b1.scratch_buf_gen = 1u;
        b1.build_desc.geom_count = 1u;
        b1.build_desc.geoms[0].vb_slot = 992u; b1.build_desc.geoms[0].vb_gen = 1u;
        b1.build_desc.geoms[0].vb_stride = 12u; b1.build_desc.geoms[0].triangle_count = 1u;
        b1.build_desc.geoms[0].opaque = 1u; b1.build_desc.geoms[0].vertex_format = BS_CORE_RT_VTX_FMT_FLOAT3;
        vk_cb_emit(&cb, &b1, (uint32_t)sizeof(b1));
        bs_mem_zero(env.mem, &b2, sizeof(b2));
        b2.h.op = VK_CMD_RT_OP; b2.h.size = (uint16_t)sizeof(b2);
        b2.op = VK_RT_OP_BUILD; b2.dst_as_slot = 2u; b2.dst_as_gen = 1u;
        b2.scratch_buf_slot = 993u; b2.scratch_buf_gen = 1u;
        b2.build_desc.is_tlas = 1u; b2.build_desc.inst_buf_slot = 994u; b2.build_desc.inst_buf_gen = 1u;
        b2.build_desc.inst_count = 1u;
        vk_cb_emit(&cb, &b2, (uint32_t)sizeof(b2));
        vk_cb_bind_pipe(&cb, 1u, 1u);
        vk_cb_bind_ds(&cb, 0u, 1u, 1u, 1u);
        vk_cb_dispatch(&cb, 1u, 1u, 1u);
        env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(&env, 1u);

        bs_core_stats_t cst;
        bs_mem_zero(env.mem, &cst, sizeof(cst));
        bs_core_get_stats(env.core, &cst);
        uint32_t got_hit = outp ? outp[0] : 0u;
        int ok = (!cb.overflow && got_hit == 1u && cst.contract_oob_bind == 0ull);
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18f_DIRECT_TLAS_OVF_GPU: hit=%u(exp 1) oob=%llu\n",
                    got_hit, (unsigned long long)cst.contract_oob_bind);
            fails++;
        } else {
            printf("[PASS] R18f_DIRECT_TLAS_OVF_GPU: direct-mode b24 TLAS via OVF buffer(28) hit=%u oob=0\n", got_hit);
        }
    }

    return fails ? 1 : 0;
}

static void r18g_emit_copy_pass(vk_cb_t *cb, uint32_t dst_slot, int bind_all, int emit_neg_vp,
                                uint32_t ds1_id, uint32_t first_idx) {
    vk_cb_begin_dyn_clear(cb, dst_slot, 37u, 16u, 16u, NULL);
    if (bind_all) vk_cb_bind_pipe(cb, 1u, 0u);
    if (emit_neg_vp) vk_cb_set_vp(cb, 0.0f, 16.0f, 16.0f, -16.0f, 16u, 16u);
    if (bind_all) {
        vk_cb_bind_ds(cb, 0u, 1u, 1u, 0u);
        vk_cmd_bind_vb_t bvb = { { VK_CMD_BIND_VB, (uint16_t)sizeof(vk_cmd_bind_vb_t) }, 21u, 1u, 0u, 0u, 256u };
        vk_cmd_bind_ib_t bib; bs_mem_zero(cb->mem, &bib, sizeof(bib));
        bib.h.op = VK_CMD_BIND_IB; bib.h.size = (uint16_t)sizeof(bib);
        bib.slot = 22u; bib.gen = 1u;
        vk_cb_emit(cb, &bvb, (uint32_t)sizeof(bvb));
        vk_cb_emit(cb, &bib, (uint32_t)sizeof(bib));
    }
    vk_cb_bind_ds(cb, 1u, ds1_id, 1u, 0u);
    vk_cmd_draw_indexed_t dri; bs_mem_zero(cb->mem, &dri, sizeof(dri));
    dri.h.op = VK_CMD_DRAW_INDEXED; dri.h.size = (uint16_t)sizeof(dri);
    dri.index_count = 6u; dri.instance_count = 1u; dri.first_index = first_idx;
    vk_cb_emit(cb, &dri, (uint32_t)sizeof(dri));
    vk_cb_end_rp(cb);
}

static int test_r18g_neg_vp_elided_copy_state_gpu(void) {
    static const uint32_t kVsSpv[412] = {
        0x07230203u, 0x00010000u, 0x000d000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
        0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
        0x000b000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x0000001cu, 0x00000029u,
        0x0000002bu, 0x0000002du, 0x0000002fu, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u,
        0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u, 0x00006576u,
        0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u,
        0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u,
        0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
        0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
        0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu,
        0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x0000000du, 0x00000000u,
        0x00030005u, 0x00000011u, 0x004f4255u, 0x00050006u, 0x00000011u, 0x00000000u, 0x6a6f7270u, 0x00000000u,
        0x00040006u, 0x00000011u, 0x00000001u, 0x0000766du, 0x00030005u, 0x00000013u, 0x00000075u, 0x00040005u,
        0x0000001cu, 0x6f705f61u, 0x00000073u, 0x00040005u, 0x00000029u, 0x76755f76u, 0x00000000u, 0x00040005u,
        0x0000002bu, 0x76755f61u, 0x00000000u, 0x00040005u, 0x0000002du, 0x6f635f76u, 0x0000006cu, 0x00040005u,
        0x0000002fu, 0x6f635f61u, 0x0000006cu, 0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu,
        0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u,
        0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u,
        0x0000000bu, 0x00000004u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00040048u, 0x00000011u, 0x00000000u,
        0x00000005u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000007u, 0x00000010u, 0x00050048u, 0x00000011u,
        0x00000000u, 0x00000023u, 0x00000000u, 0x00040048u, 0x00000011u, 0x00000001u, 0x00000005u, 0x00050048u,
        0x00000011u, 0x00000001u, 0x00000007u, 0x00000010u, 0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u,
        0x00000040u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000022u,
        0x00000000u, 0x00040047u, 0x0000001cu, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000029u, 0x0000001eu,
        0x00000000u, 0x00040047u, 0x0000002bu, 0x0000001eu, 0x00000001u, 0x00040047u, 0x0000002du, 0x0000001eu,
        0x00000001u, 0x00040047u, 0x0000002fu, 0x0000001eu, 0x00000002u, 0x00020013u, 0x00000002u, 0x00030021u,
        0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
        0x00000004u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
        0x00000001u, 0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u,
        0x00000006u, 0x0000000au, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu,
        0x0000000cu, 0x0000000du, 0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu,
        0x0000000eu, 0x0000000fu, 0x00000000u, 0x00040018u, 0x00000010u, 0x00000007u, 0x00000004u, 0x0004001eu,
        0x00000011u, 0x00000010u, 0x00000010u, 0x00040020u, 0x00000012u, 0x00000002u, 0x00000011u, 0x0004003bu,
        0x00000012u, 0x00000013u, 0x00000002u, 0x00040020u, 0x00000014u, 0x00000002u, 0x00000010u, 0x0004002bu,
        0x0000000eu, 0x00000017u, 0x00000001u, 0x00040017u, 0x0000001au, 0x00000006u, 0x00000003u, 0x00040020u,
        0x0000001bu, 0x00000001u, 0x0000001au, 0x0004003bu, 0x0000001bu, 0x0000001cu, 0x00000001u, 0x0004002bu,
        0x00000006u, 0x0000001eu, 0x3f800000u, 0x00040020u, 0x00000025u, 0x00000003u, 0x00000007u, 0x00040017u,
        0x00000027u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000028u, 0x00000003u, 0x00000027u, 0x0004003bu,
        0x00000028u, 0x00000029u, 0x00000003u, 0x00040020u, 0x0000002au, 0x00000001u, 0x00000027u, 0x0004003bu,
        0x0000002au, 0x0000002bu, 0x00000001u, 0x0004003bu, 0x00000025u, 0x0000002du, 0x00000003u, 0x00040020u,
        0x0000002eu, 0x00000001u, 0x00000007u, 0x0004003bu, 0x0000002eu, 0x0000002fu, 0x00000001u, 0x00050036u,
        0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x00000014u,
        0x00000015u, 0x00000013u, 0x0000000fu, 0x0004003du, 0x00000010u, 0x00000016u, 0x00000015u, 0x00050041u,
        0x00000014u, 0x00000018u, 0x00000013u, 0x00000017u, 0x0004003du, 0x00000010u, 0x00000019u, 0x00000018u,
        0x0004003du, 0x0000001au, 0x0000001du, 0x0000001cu, 0x00050051u, 0x00000006u, 0x0000001fu, 0x0000001du,
        0x00000000u, 0x00050051u, 0x00000006u, 0x00000020u, 0x0000001du, 0x00000001u, 0x00050051u, 0x00000006u,
        0x00000021u, 0x0000001du, 0x00000002u, 0x00070050u, 0x00000007u, 0x00000022u, 0x0000001fu, 0x00000020u,
        0x00000021u, 0x0000001eu, 0x00050091u, 0x00000007u, 0x00000023u, 0x00000019u, 0x00000022u, 0x00050091u,
        0x00000007u, 0x00000024u, 0x00000016u, 0x00000023u, 0x00050041u, 0x00000025u, 0x00000026u, 0x0000000du,
        0x0000000fu, 0x0003003eu, 0x00000026u, 0x00000024u, 0x0004003du, 0x00000027u, 0x0000002cu, 0x0000002bu,
        0x0003003eu, 0x00000029u, 0x0000002cu, 0x0004003du, 0x00000007u, 0x00000030u, 0x0000002fu, 0x0003003eu,
        0x0000002du, 0x00000030u, 0x000100fdu, 0x00010038u,
    };
    static const uint32_t kFsSpv[188] = {
        0x07230203u, 0x00010000u, 0x000d000bu, 0x00000019u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
        0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
        0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00000016u,
        0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u,
        0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u, 0x00006576u,
        0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u,
        0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu,
        0x00040005u, 0x0000000du, 0x65745f75u, 0x00000078u, 0x00040005u, 0x00000011u, 0x76755f76u, 0x00000000u,
        0x00040005u, 0x00000016u, 0x6f635f76u, 0x0000006cu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
        0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000001u,
        0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000016u, 0x0000001eu, 0x00000001u,
        0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
        0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
        0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au,
        0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u,
        0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu,
        0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000013u, 0x00000000u,
        0x00040020u, 0x00000015u, 0x00000001u, 0x00000007u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x00000001u,
        0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du,
        0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00070058u,
        0x00000007u, 0x00000014u, 0x0000000eu, 0x00000012u, 0x00000002u, 0x00000013u, 0x0004003du, 0x00000007u,
        0x00000017u, 0x00000016u, 0x00050085u, 0x00000007u, 0x00000018u, 0x00000014u, 0x00000017u, 0x0003003eu,
        0x00000009u, 0x00000018u, 0x000100fdu, 0x00010038u,
    };
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { vk_test_env_destroy(&env); return 1; }
    const uint32_t usage = 0x10u | 0x04u | 0x01u;
    for (uint32_t s = 90u; s <= 94u; s++) vk_test_create_img(&env, s, 16u, 16u, 37u, usage);
    vk_test_create_sampler(&env, 1u);
    vk_test_create_buf(&env, 1u, 20u, 256u);
    vk_test_create_buf(&env, 2u, 21u, 256u);
    vk_test_create_buf(&env, 3u, 22u, 64u);
    vk_test_flush_pipelines(&env);

    float *ubo = (float *)env.vk->map_buffer_uma(env.vk->ctx, 20u, NULL);
    if (ubo) {
        bs_mem_zero(env.mem, ubo, 128u);
        ubo[0] = ubo[5] = ubo[10] = ubo[15] = 1.0f;
        ubo[16] = ubo[21] = ubo[26] = ubo[31] = 1.0f;
    }
    struct { float x, y, z, u, v; uint8_t r, g, b, a; } q0[4] = {
        { -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, 255, 255, 255, 255 },
        {  1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 255, 255, 255, 255 },
        {  1.0f,  1.0f, 0.0f, 1.0f, 0.0f, 255, 255, 255, 255 },
        { -1.0f,  1.0f, 0.0f, 0.0f, 0.0f, 255, 255, 255, 255 },
    };
    uint8_t *vb = (uint8_t *)env.vk->map_buffer_uma(env.vk->ctx, 21u, NULL);
    if (vb) {
        bs_mem_copy(env.mem, vb, sizeof(q0), q0, sizeof(q0));
        for (int k = 0; k < 4; k++) { q0[k].g = 0u; q0[k].b = 0u; }
        bs_mem_copy(env.mem, vb + sizeof(q0), sizeof(q0), q0, sizeof(q0));
    }
    uint16_t *ib = (uint16_t *)env.vk->map_buffer_uma(env.vk->ctx, 22u, NULL);
    if (ib) {
        const uint16_t idx[12] = { 0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7 };
        bs_mem_copy(env.mem, ib, sizeof(idx), idx, sizeof(idx));
    }
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl0 = { { 1u, 0u, 1u, 0u }, { 0u, 6u, 1u, 1u, 0u, 0,0,0,0 } };
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl1 = { { 2u, 0u, 1u, 0u }, { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } };
    vk_ds_ctrl_pkt_t dc; bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u;
    dc.data_ref.offset = vk_test_uma_stage(&env, &dsl0, (uint32_t)sizeof(dsl0)); dc.data_ref.length = (uint32_t)sizeof(dsl0);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    dc.id0 = 2u;
    dc.data_ref.offset = vk_test_uma_stage(&env, &dsl1, (uint32_t)sizeof(dsl1)); dc.data_ref.length = (uint32_t)sizeof(dsl1);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    vk_wire_pl_t pl; bs_mem_zero(env.mem, &pl, sizeof(pl)); pl.pl_id = 1u; pl.set_count = 2u; pl.dsl_ids[0] = 1u; pl.dsl_ids[1] = 2u;
    bs_mem_zero(env.mem, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u;
    dc.data_ref.offset = vk_test_uma_stage(&env, &pl, (uint32_t)sizeof(pl)); dc.data_ref.length = (uint32_t)sizeof(pl);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    vk_test_alloc_ds(&env, 1u, 1u);
    vk_test_write_ds_buf(&env, 1u, 0u, 6u, 20u, 256u);
    for (uint32_t i = 0u; i < 4u; i++) {
        vk_test_alloc_ds(&env, 2u + i, 2u);
        vk_test_write_ds_img(&env, 2u + i, 0u, 0u, 1u, 90u + i, 1u);
    }
    vk_test_upload_shader(&env, 10u, kVsSpv, 412u);
    vk_test_upload_shader(&env, 11u, kFsSpv, 188u);
    vk_wire_gfx_pipe_desc_t gp; bs_mem_zero(env.mem, &gp, sizeof(gp));
    gp.vgpso_id = 1u; gp.pl_id = 1u; gp.vs_mod_id = 10u; gp.fs_mod_id = 11u;
    gp.topology = 3u; gp.sample_count = 1u; gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    gp.vtx_bind_count = 1u; gp.vtx_binds[0].stride = 24u; gp.vtx_attr_count = 3u;
    gp.vtx_attrs[0].location = 0u; gp.vtx_attrs[0].vk_format = 106u; gp.vtx_attrs[0].offset = 0u;
    gp.vtx_attrs[1].location = 1u; gp.vtx_attrs[1].vk_format = 103u; gp.vtx_attrs[1].offset = 12u;
    gp.vtx_attrs[2].location = 2u; gp.vtx_attrs[2].vk_format = 37u;  gp.vtx_attrs[2].offset = 20u;
    vk_test_create_gfx_pso_desc(&env, &gp);
    vk_test_flush_pipelines(&env);

    uint8_t cbuf[4096];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    const float clr[4] = { 40.0f / 255.0f, 160.0f / 255.0f, 220.0f / 255.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 90u, 37u, 16u, 16u, clr);
    vk_cb_end_rp(&cb);
    r18g_emit_copy_pass(&cb, 91u, 1, 1, 2u, 0u); /* Pass 2: explicit neg-VP copy -> elided */
    r18g_emit_copy_pass(&cb, 92u, 0, 0, 3u, 6u); /* Pass 3: red-tinted draw inheriting neg-VP + VB0 + DS0 */
    r18g_emit_copy_pass(&cb, 93u, 0, 0, 4u, 0u); /* Pass 4: inherited neg-VP copy -> also elided */
    r18g_emit_copy_pass(&cb, 94u, 0, 0, 5u, 6u); /* Pass 5: red-tinted draw inheriting neg-VP from elided Pass 4 */
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    bs_core_flush_contracts(env.core);

    bs_core_stats_t cst; bs_mem_zero(env.mem, &cst, sizeof(cst));
    bs_core_get_stats(env.core, &cst);
    uint8_t p91[4] = {0}, p93[4] = {0}, p94[4] = {0};
    int r_ok = vk_test_read_pixel(&env, 91u, 16u, 16u, 8u, 8u, p91) &&
               vk_test_read_pixel(&env, 93u, 16u, 16u, 8u, 8u, p93) &&
               vk_test_read_pixel(&env, 94u, 16u, 16u, 8u, 8u, p94);
    int px_ok = r_ok &&
                abs((int)p91[0] - 40) <= 2 && abs((int)p91[1] - 160) <= 2 && abs((int)p91[2] - 220) <= 2 &&
                abs((int)p93[0] - 40) <= 2 && p93[1] <= 2 && p93[2] <= 2 &&
                abs((int)p94[0] - 40) <= 2 && p94[1] <= 2 && p94[2] <= 2;
    int ok = (!cb.overflow && cst.passes_opened == 3ull && cst.contract_oob_bind == 0ull &&
              cst.contract_unbound_slots == 0ull && px_ok);
    vk_test_env_destroy(&env);
    if (!ok) {
        fprintf(stderr, "[FAIL] R18g_NEG_VP_ELIDED_COPY_STATE_GPU: passes=%llu(exp 3) oob=%llu unb=%llu p91=(%u,%u,%u) p93=(%u,%u,%u) p94=(%u,%u,%u)\n",
                (unsigned long long)cst.passes_opened, (unsigned long long)cst.contract_oob_bind,
                (unsigned long long)cst.contract_unbound_slots,
                p91[0], p91[1], p91[2], p93[0], p93[1], p93[2], p94[0], p94[1], p94[2]);
        return 1;
    }
    printf("[PASS] R18g_NEG_VP_ELIDED_COPY_STATE_GPU: 5 VK passes -> 3 Metal passes, 0 MALFORMED_STATE, 0 unbound, neg-VP+VB0+DS0+IB preserved!\n");
    return 0;
}

static vk_ans_cache_pkt_t r18h_ask_cache(vk_test_env_t *env, uint32_t qtype, uint32_t arg0,
                                         uint32_t arg1, uint64_t aux_u64, uint32_t boff, uint32_t blen) {
    vk_ask_pkt_t ask;
    bs_mem_zero(env->mem, &ask, sizeof(ask));
    ask.qid = 99u; ask.query_type = qtype;
    ask.arg0 = arg0; ask.arg1 = arg1; ask.aux_u64 = aux_u64;
    ask.bulk_ref.offset = boff; ask.bulk_ref.length = blen;
    vk_ans_cache_pkt_t ans;
    bs_mem_zero(env->mem, &ans, sizeof(ans));
    uint32_t alen = (uint32_t)sizeof(ans);
    env->vk->exec_op(env->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, alen, &alen);
    return ans;
}

static int r18h_upload_blob_chunks(vk_test_env_t *env, const uint8_t *blob, uint32_t total_len,
                                   uint32_t *out_entries) {
    const uint32_t kChunk = 256u * 1024u;
    uint32_t sent = 0u;
    vk_ans_cache_pkt_t last;
    bs_mem_zero(env->mem, &last, sizeof(last));
    while (sent < total_len) {
        uint32_t rem = total_len - sent;
        uint32_t n   = (rem < kChunk) ? rem : kChunk;
        uint32_t off = vk_test_uma_stage(env, blob + sent, n);
        uint32_t fl  = (sent == 0u ? 1u : 0u) | (sent + n >= total_len ? 2u : 0u);
        last = r18h_ask_cache(env, VK_ASK_PIPE_CACHE_UPLOAD, n, fl, (uint64_t)total_len, off, n);
        if (last.status != 0u) return 0;
        sent += n;
        env->uma_cursor = 0u;
    }
    if (out_entries) *out_entries = last.entry_count;
    return 1;
}

static int test_r18h_ir_cache_epoch_ring_disk_gpu(void) {
    char disk_path[160];
    snprintf(disk_path, sizeof(disk_path), "/tmp/bs_test_ir_cache_%u.bin", (unsigned)getpid());
    unlink(disk_path);
    unsetenv("MTLF_VK_IR_RING_MB");
    unsetenv("MTLF_VK_NO_IR_CACHE");
    setenv("MTLF_VK_IR_CACHE_PATH", disk_path, 1);

    /* 1. Compile one real GFX pipeline and verify disk persistence + serialized blob */
    uint8_t *real_blob = NULL;
    uint32_t real_blob_len = 0u;
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) {
            unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
        vk_test_upload_shader(&env, 10u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / sizeof(uint32_t)));
        vk_test_upload_shader(&env, 11u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / sizeof(uint32_t)));
        vk_wire_gfx_pipe_desc_t gp;
        bs_mem_zero(env.mem, &gp, sizeof(gp));
        gp.vgpso_id = 1u; gp.vs_mod_id = 10u; gp.fs_mod_id = 11u;
        gp.topology = 3u; gp.sample_count = 1u; gp.has_dyn_ren = 1u;
        gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
        gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
        vk_test_create_gfx_pso_desc(&env, &gp);
        vk_test_flush_pipelines(&env);

        vk_ans_cache_pkt_t sz_ans = r18h_ask_cache(&env, VK_ASK_PIPE_CACHE_SIZE, 0u, 0u, 0ull, 0u, 0u);
        if (sz_ans.entry_count < 1u || sz_ans.byte_size <= 96u || sz_ans.byte_size > RG_UMA_POOL_BYTES / 2u) {
            fprintf(stderr, "[FAIL] R18h_IR_CACHE: initial compile entries=%u bytes=%u\n",
                    sz_ans.entry_count, sz_ans.byte_size);
            vk_test_env_destroy(&env); unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
        real_blob_len = sz_ans.byte_size;
        real_blob = (uint8_t *)bs_mem_host_alloc(NULL, real_blob_len, 16u);
        uint32_t boff = vk_test_uma_stage(&env, real_blob, real_blob_len);
        vk_ans_cache_pkt_t dt_ans = r18h_ask_cache(&env, VK_ASK_PIPE_CACHE_DATA, real_blob_len, 0u, 0ull, boff, real_blob_len);
        if (!real_blob || dt_ans.byte_size != real_blob_len) {
            fprintf(stderr, "[FAIL] R18h_IR_CACHE: serialize readback=%u exp=%u\n", dt_ans.byte_size, real_blob_len);
            bs_mem_host_free(NULL, real_blob); vk_test_env_destroy(&env);
            unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
        bs_mem_copy(NULL, real_blob, real_blob_len, env.uma + boff, real_blob_len);
        vk_test_env_destroy(&env);
    }

    /* 2. Reboot on same disk file -> must reload >= 1 entry before any shader compiles */
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) {
            bs_mem_host_free(NULL, real_blob); unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
        vk_ans_cache_pkt_t sz_ans = r18h_ask_cache(&env, VK_ASK_PIPE_CACHE_SIZE, 0u, 0u, 0ull, 0u, 0u);
        vk_test_env_destroy(&env);
        if (sz_ans.entry_count < 1u || sz_ans.byte_size != real_blob_len) {
            fprintf(stderr, "[FAIL] R18h_IR_CACHE_DISK_RELOAD: entries=%u bytes=%u exp_bytes=%u\n",
                    sz_ans.entry_count, sz_ans.byte_size, real_blob_len);
            bs_mem_host_free(NULL, real_blob); unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
    }

    /* 3. Mutate on-disk version to BS_SMELTER_CACHE_EPOCH - 1 -> reboot must reject & truncate */
    {
        FILE *f = fopen(disk_path, "r+b");
        if (f) {
            uint32_t stale_ver = BS_SMELTER_CACHE_EPOCH - 1u;
            (void)fseek(f, 4L, SEEK_SET);
            (void)fwrite(&stale_ver, sizeof(stale_ver), 1u, f);
            fclose(f);
        }
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) {
            bs_mem_host_free(NULL, real_blob); unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
        vk_ans_cache_pkt_t sz_ans = r18h_ask_cache(&env, VK_ASK_PIPE_CACHE_SIZE, 0u, 0u, 0ull, 0u, 0u);
        vk_test_env_destroy(&env);
        if (sz_ans.entry_count != 0u) {
            fprintf(stderr, "[FAIL] R18h_IR_CACHE_STALE_DISK: stale ver loaded entries=%u (exp 0)\n", sz_ans.entry_count);
            bs_mem_host_free(NULL, real_blob); unsetenv("MTLF_VK_IR_CACHE_PATH"); unlink(disk_path); return 1;
        }
    }
    unsetenv("MTLF_VK_IR_CACHE_PATH");
    unlink(disk_path);

    /* 4. Stale UUID rejection + default 128 MiB ring survival across >20 MiB compute churn */
    int ok = 0;
    {
        vk_test_env_t env;
        if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) {
            bs_mem_host_free(NULL, real_blob); return 1;
        }
        /* 4a: Mutate UUID[15] to old 0x07 -> must be cleanly rejected (0 entries). */
        uint8_t *stale_blob = (uint8_t *)bs_mem_host_alloc(NULL, real_blob_len, 16u);
        uint32_t stale_entries = 99u;
        if (stale_blob) {
            bs_mem_copy(NULL, stale_blob, real_blob_len, real_blob, real_blob_len);
            stale_blob[16u + 15u] = 0x07u;
            (void)r18h_upload_blob_chunks(&env, stale_blob, real_blob_len, &stale_entries);
            bs_mem_host_free(NULL, stale_blob);
        }

        /* 4b: Build valid blob = real GFX entry + 20 x 1 MiB Compute entries (>20 MiB > old 16 MiB ring). */
        const uint32_t kNumCs = 20u;
        const uint32_t kCsPayload = 1024u * 1024u;
        const uint32_t kHdrBytes = 64u;
        const uint32_t big_len = real_blob_len + kNumCs * (kHdrBytes + kCsPayload);
        uint8_t *big_blob = (uint8_t *)bs_mem_host_calloc(NULL, 1u, big_len);
        uint32_t big_entries = 0u;
        uint8_t  first_rec_hdr[64];
        bs_mem_zero(NULL, first_rec_hdr, sizeof(first_rec_hdr));
        uint32_t sz_after = 0u, cnt_after = 0u;
        if (big_blob) {
            bs_mem_copy(NULL, big_blob, big_len, real_blob, real_blob_len);
            uint32_t pos = real_blob_len;
            for (uint32_t i = 0u; i < kNumCs; i++) {
                uint8_t *rh = big_blob + pos;
                uint8_t *rp = rh + kHdrBytes;
                rp[0] = (uint8_t)(0x40u + i);
                rp[kCsPayload - 1u] = (uint8_t)(0x80u + i);
                uint32_t magic = 0x4352494Bu;
                uint32_t ver   = BS_SMELTER_CACHE_EPOCH;
                uint64_t klo   = 0x90000000ull + i;
                uint64_t khi   = 0xA0000000ull + i;
                uint64_t sig   = 0xB0000000ull + i;
                uint32_t wg[3] = { 64u, 1u, 1u };
                uint32_t len0  = kCsPayload;
                uint32_t crc   = bs_hash_fnv32_bytes(BS_HASH_FNV32_SEED, rp, kCsPayload);
                bs_mem_copy(NULL, rh + 0u,  4u, &magic, 4u);
                bs_mem_copy(NULL, rh + 4u,  4u, &ver,   4u);
                bs_mem_copy(NULL, rh + 8u,  8u, &klo,   8u);
                bs_mem_copy(NULL, rh + 16u, 8u, &khi,   8u);
                bs_mem_copy(NULL, rh + 24u, 8u, &sig,   8u);
                rh[32u] = 0u; rh[33u] = 5u; rh[34u] = 40u; /* kind=CS, p0_is_air|has_p0 */
                bs_mem_copy(NULL, rh + 40u, 12u, wg,    12u);
                bs_mem_copy(NULL, rh + 52u, 4u, &len0,  4u);
                bs_mem_copy(NULL, rh + 60u, 4u, &crc,   4u);
                pos += kHdrBytes + kCsPayload;
            }
            (void)r18h_upload_blob_chunks(&env, big_blob, big_len, &big_entries);
            bs_mem_host_free(NULL, big_blob);

            vk_ans_cache_pkt_t sz_ans = r18h_ask_cache(&env, VK_ASK_PIPE_CACHE_SIZE, 0u, 0u, 0ull, 0u, 0u);
            sz_after  = sz_ans.byte_size;
            cnt_after = sz_ans.entry_count;
            uint8_t head_buf[96];
            bs_mem_zero(NULL, head_buf, sizeof(head_buf));
            uint32_t hoff = vk_test_uma_stage(&env, head_buf, (uint32_t)sizeof(head_buf));
            vk_ans_cache_pkt_t dt_ans = r18h_ask_cache(&env, VK_ASK_PIPE_CACHE_DATA, 96u, 0u, 0ull, hoff, 96u);
            if (dt_ans.byte_size == 96u) {
                bs_mem_copy(NULL, first_rec_hdr, 64u, env.uma + hoff + 32u, 64u);
            }
        }
        int gfx_preserved = (bs_mem_cmp(first_rec_hdr + 8u, real_blob + 32u + 8u, 16u) == 0);
        ok = (stale_entries == 0u && big_entries == 1u + kNumCs && cnt_after == 1u + kNumCs &&
              sz_after == big_len && gfx_preserved);
        vk_test_env_destroy(&env);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18h_IR_CACHE_RING_20MIB: stale=%u big_entries=%u cnt=%u(exp %u) bytes=%u(exp %u) gfx_ok=%d\n",
                    stale_entries, big_entries, cnt_after, 1u + kNumCs, sz_after, big_len, gfx_preserved);
        } else {
            printf("[PASS] R18h_IR_CACHE_EPOCH_RING_DISK_GPU: disk reload + stale UUID/ver rejection + GFX entry survived 20 MiB CS churn (entries=%u bytes=%u)\n",
                   cnt_after, sz_after);
        }
    }
    bs_mem_host_free(NULL, real_blob);
    return ok ? 0 : 1;
}

static int test_vk_wire_oob_slot_guards_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) return 1;
    int fails = 0;
    const bs_forge_polish_service_v1_t *pol =
        (const bs_forge_polish_service_v1_t *)bs_forge_lookup_service(env.forge, BS_FORGE_SERVICE_POLISH_V1);
    const bs_forge_resource_service_v1_t *rsvc =
        (const bs_forge_resource_service_v1_t *)bs_forge_lookup_service(env.forge, BS_FORGE_SERVICE_RESOURCE_V1);

    float lut[8 * 4];
    for (uint32_t i = 0u; i < 32u; i++) lut[i] = 0.42f;
    uint32_t lut_id = 0u;
    int rc_lut = (pol && pol->vt && pol->vt->pfx_upload_lut3d)
                     ? pol->vt->pfx_upload_lut3d(pol->polish, 2u, lut, 1u, &lut_id) : -1;

    bs_core_res_health_t rh0, rh1;
    bs_mem_zero(NULL, &rh0, sizeof(rh0));
    bs_mem_zero(NULL, &rh1, sizeof(rh1));
    if (rsvc && rsvc->vt && rsvc->vt->get_health) rsvc->vt->get_health(rsvc->res, &rh0);

    const uint32_t kOobSlab = VK_MAX_HOST_MEM;
    const uint32_t kOobBuf  = VK_MAX_HOST_BUF;
    vk_mem_ctrl_pkt_t mp;
    bs_mem_zero(NULL, &mp, sizeof(mp));
    mp.op = VK_MEM_CTRL_CREATE_DEV; mp.mem_id = kOobSlab; mp.mem_gen = 99u; mp.byte_size = 4096u;
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_MEM_CTRL, &mp, (uint32_t)sizeof(mp), NULL, 0u, NULL);

    vk_create_buf_pkt_t bp;
    bs_mem_zero(NULL, &bp, sizeof(bp));
    bp.slot = kOobBuf; bp.gen = 99u; bp.byte_size = 4096u; bp.usage = 0x20u;
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_BUFFER, &bp, (uint32_t)sizeof(bp), NULL, 0u, NULL);

    vk_sparse_ctrl_pkt_t sp;
    bs_mem_zero(NULL, &sp, sizeof(sp));
    sp.op = VK_SPARSE_CTRL_CREATE_HEAP; sp.heap_slot = 240u; sp.heap_gen = 77u; sp.byte_size = 65536u;
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_SPARSE_CTRL, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

    uint64_t oob_sz = 0ull;
    void *oob_map = env.vk->map_buffer_uma(env.vk->ctx, kOobBuf, &oob_sz);
    if (rsvc && rsvc->vt && rsvc->vt->get_health) rsvc->vt->get_health(rsvc->res, &rh1);

    /* Kind 2: high-slot (>65535) buffer + BDA address + VA non-overlap with VK_MEM_OPAQUE_ADDR_BASE */
    const uint32_t kHiBuf = 70000u;
    vk_test_create_buf(&env, 1u, kHiBuf, 4096u);
    uint64_t hi_sz = 0ull;
    void *hi_map = env.vk->map_buffer_uma(env.vk->ctx, kHiBuf, &hi_sz);
    vk_ask_pkt_t ask;
    bs_mem_zero(NULL, &ask, sizeof(ask));
    ask.qid = 1u; ask.query_type = VK_ASK_BUF_BDA; ask.arg0 = kHiBuf;
    vk_ans_bda_pkt_t bans;
    bs_mem_zero(NULL, &bans, sizeof(bans));
    uint32_t rlen = 0u;
    (void)env.vk->exec_op(env.vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &bans, (uint32_t)sizeof(bans), &rlen);
    const uint64_t exp_bda = BS_BDA_VA_BASE + ((uint64_t)kHiBuf << BS_BDA_SLOT_SHIFT);
    int hi_ok = (hi_map != NULL && hi_sz >= 4096ull && bans.addr == exp_bda &&
                 bans.addr < VK_MEM_OPAQUE_ADDR_BASE);

    int ok = (rc_lut == BS_CORE_OK && lut_id > 0u && oob_map == NULL && hi_ok &&
              rh1.live_by_kind[BS_CORE_SLOT_BUFFER] == rh0.live_by_kind[BS_CORE_SLOT_BUFFER] &&
              rh1.live_by_kind[BS_CORE_SLOT_HEAP] == rh0.live_by_kind[BS_CORE_SLOT_HEAP]);
    if (!ok) {
        fprintf(stderr, "[FAIL] R18i_VK_WIRE_OOB_SLOT_GUARDS: rc_lut=%d lut=%u oob_map=%p hi_map=%p bda=0x%llx/0x%llx opq=0x%llx buf=%u->%u heap=%u->%u\n",
                rc_lut, lut_id, oob_map, hi_map, (unsigned long long)bans.addr, (unsigned long long)exp_bda,
                (unsigned long long)VK_MEM_OPAQUE_ADDR_BASE, rh0.live_by_kind[BS_CORE_SLOT_BUFFER],
                rh1.live_by_kind[BS_CORE_SLOT_BUFFER], rh0.live_by_kind[BS_CORE_SLOT_HEAP],
                rh1.live_by_kind[BS_CORE_SLOT_HEAP]);
        fails++;
    } else {
        printf("[PASS] R18i_VK_WIRE_OOB_SLOT_GUARDS: LUT(id=%u) + rejected OOB slab=%u/vbuf=%u/heap=240 + hi_vbuf=%u BDA=0x%llx\n",
               lut_id, kOobSlab, kOobBuf, kHiBuf, (unsigned long long)bans.addr);
    }
    if (pol && pol->vt && pol->vt->pfx_destroy_lut3d && lut_id > 0u) {
        (void)pol->vt->pfx_destroy_lut3d(pol->polish, lut_id, 0ull);
    }
    vk_test_env_destroy(&env);
    return fails;
}

static const uint32_t kR18jSpvVsPolyPt[325] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000032u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
    0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x0000000cu, 0x00000026u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00030005u, 0x00000009u, 0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
    0x00000024u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x00000024u, 0x00000000u, 0x505f6c67u, 0x7469736fu,
    0x006e6f69u, 0x00070006u, 0x00000024u, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x00000024u,
    0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000024u, 0x00000003u, 0x435f6c67u, 0x446c6c75u,
    0x61747369u, 0x0065636eu, 0x00030005u, 0x00000026u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00030047u,
    0x00000024u, 0x00000002u, 0x00050048u, 0x00000024u, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000024u, 0x00000001u,
    0x0000000bu, 0x00000001u, 0x00050048u, 0x00000024u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000024u, 0x00000003u,
    0x0000000bu, 0x00000004u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u, 0x0000000au,
    0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u,
    0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000000u, 0x00020014u, 0x0000000fu, 0x0004002bu, 0x00000006u, 0x00000014u, 0x00000000u,
    0x0005002cu, 0x00000007u, 0x00000015u, 0x00000014u, 0x00000014u, 0x0004002bu, 0x0000000au, 0x00000018u, 0x00000001u, 0x0004002bu,
    0x00000006u, 0x0000001au, 0xbf666666u, 0x0005002cu, 0x00000007u, 0x0000001bu, 0x0000001au, 0x0000001au, 0x0004002bu, 0x00000006u,
    0x0000001cu, 0x3f666666u, 0x0005002cu, 0x00000007u, 0x0000001du, 0x0000001cu, 0x0000001au, 0x00040017u, 0x00000020u, 0x00000006u,
    0x00000004u, 0x00040015u, 0x00000021u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000021u, 0x00000022u, 0x00000001u, 0x0004001cu,
    0x00000023u, 0x00000006u, 0x00000022u, 0x0006001eu, 0x00000024u, 0x00000020u, 0x00000006u, 0x00000023u, 0x00000023u, 0x00040020u,
    0x00000025u, 0x00000003u, 0x00000024u, 0x0004003bu, 0x00000025u, 0x00000026u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000028u,
    0x3e800000u, 0x0004002bu, 0x00000006u, 0x00000029u, 0x3f800000u, 0x00040020u, 0x0000002du, 0x00000003u, 0x00000020u, 0x0004002bu,
    0x00000006u, 0x0000002fu, 0x41800000u, 0x00040020u, 0x00000030u, 0x00000003u, 0x00000006u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003bu, 0x00000008u,
    0x00000011u, 0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x000500aau, 0x0000000fu, 0x00000010u, 0x0000000du,
    0x0000000eu, 0x000300f7u, 0x00000013u, 0x00000000u, 0x000400fau, 0x00000010u, 0x00000012u, 0x00000016u, 0x000200f8u, 0x00000012u,
    0x0003003eu, 0x00000011u, 0x00000015u, 0x000200f9u, 0x00000013u, 0x000200f8u, 0x00000016u, 0x0004003du, 0x0000000au, 0x00000017u,
    0x0000000cu, 0x000500aau, 0x0000000fu, 0x00000019u, 0x00000017u, 0x00000018u, 0x000600a9u, 0x00000007u, 0x0000001eu, 0x00000019u,
    0x0000001bu, 0x0000001du, 0x0003003eu, 0x00000011u, 0x0000001eu, 0x000200f9u, 0x00000013u, 0x000200f8u, 0x00000013u, 0x0004003du,
    0x00000007u, 0x0000001fu, 0x00000011u, 0x0003003eu, 0x00000009u, 0x0000001fu, 0x0004003du, 0x00000007u, 0x00000027u, 0x00000009u,
    0x00050051u, 0x00000006u, 0x0000002au, 0x00000027u, 0x00000000u, 0x00050051u, 0x00000006u, 0x0000002bu, 0x00000027u, 0x00000001u,
    0x00070050u, 0x00000020u, 0x0000002cu, 0x0000002au, 0x0000002bu, 0x00000028u, 0x00000029u, 0x00050041u, 0x0000002du, 0x0000002eu,
    0x00000026u, 0x0000000eu, 0x0003003eu, 0x0000002eu, 0x0000002cu, 0x00050041u, 0x00000030u, 0x00000031u, 0x00000026u, 0x00000018u,
    0x0003003eu, 0x00000031u, 0x0000002fu, 0x000100fdu, 0x00010038u,
};
static const uint32_t kR18jSpvVsDepthProbe[271] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000028u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
    0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00000018u, 0x0000001cu, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00030005u, 0x0000000cu, 0x00000070u, 0x00060005u, 0x00000016u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u,
    0x00000016u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000016u, 0x00000001u, 0x505f6c67u, 0x746e696fu,
    0x657a6953u, 0x00000000u, 0x00070006u, 0x00000016u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u,
    0x00000016u, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000018u, 0x00000000u, 0x00060005u,
    0x0000001cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00030047u, 0x00000016u, 0x00000002u, 0x00050048u, 0x00000016u,
    0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000016u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x00000016u,
    0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000016u, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x0000001cu,
    0x0000000bu, 0x0000002au, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u,
    0x00000009u, 0x00000003u, 0x0004001cu, 0x0000000au, 0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u, 0x0000000au,
    0x0004002bu, 0x00000006u, 0x0000000du, 0xbf800000u, 0x0005002cu, 0x00000007u, 0x0000000eu, 0x0000000du, 0x0000000du, 0x0004002bu,
    0x00000006u, 0x0000000fu, 0x40400000u, 0x0005002cu, 0x00000007u, 0x00000010u, 0x0000000fu, 0x0000000du, 0x0005002cu, 0x00000007u,
    0x00000011u, 0x0000000du, 0x0000000fu, 0x0006002cu, 0x0000000au, 0x00000012u, 0x0000000eu, 0x00000010u, 0x00000011u, 0x00040017u,
    0x00000013u, 0x00000006u, 0x00000004u, 0x0004002bu, 0x00000008u, 0x00000014u, 0x00000001u, 0x0004001cu, 0x00000015u, 0x00000006u,
    0x00000014u, 0x0006001eu, 0x00000016u, 0x00000013u, 0x00000006u, 0x00000015u, 0x00000015u, 0x00040020u, 0x00000017u, 0x00000003u,
    0x00000016u, 0x0004003bu, 0x00000017u, 0x00000018u, 0x00000003u, 0x00040015u, 0x00000019u, 0x00000020u, 0x00000001u, 0x0004002bu,
    0x00000019u, 0x0000001au, 0x00000000u, 0x00040020u, 0x0000001bu, 0x00000001u, 0x00000019u, 0x0004003bu, 0x0000001bu, 0x0000001cu,
    0x00000001u, 0x00040020u, 0x0000001eu, 0x00000007u, 0x00000007u, 0x0004002bu, 0x00000006u, 0x00000021u, 0x3ecccccdu, 0x0004002bu,
    0x00000006u, 0x00000022u, 0x3f800000u, 0x00040020u, 0x00000026u, 0x00000003u, 0x00000013u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000007u, 0x0003003eu, 0x0000000cu,
    0x00000012u, 0x0004003du, 0x00000019u, 0x0000001du, 0x0000001cu, 0x00050041u, 0x0000001eu, 0x0000001fu, 0x0000000cu, 0x0000001du,
    0x0004003du, 0x00000007u, 0x00000020u, 0x0000001fu, 0x00050051u, 0x00000006u, 0x00000023u, 0x00000020u, 0x00000000u, 0x00050051u,
    0x00000006u, 0x00000024u, 0x00000020u, 0x00000001u, 0x00070050u, 0x00000013u, 0x00000025u, 0x00000023u, 0x00000024u, 0x00000021u,
    0x00000022u, 0x00050041u, 0x00000026u, 0x00000027u, 0x00000018u, 0x0000001au, 0x0003003eu, 0x00000027u, 0x00000025u, 0x000100fdu,
    0x00010038u,
};
static const uint32_t kR18jSpvFsStencilFb[219] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000025u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u, 0x00000028u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000018u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u,
    0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00000073u, 0x00040005u, 0x0000000bu,
    0x645f6e69u, 0x00000073u, 0x00040005u, 0x00000018u, 0x3074756fu, 0x00000000u, 0x00040047u, 0x0000000bu, 0x00000021u, 0x00000000u,
    0x00040047u, 0x0000000bu, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000000bu, 0x0000002bu, 0x00000000u, 0x00040047u, 0x00000018u,
    0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u,
    0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00090019u, 0x00000009u, 0x00000006u, 0x00000006u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000002u, 0x00000000u, 0x00040020u, 0x0000000au, 0x00000000u, 0x00000009u, 0x0004003bu, 0x0000000au,
    0x0000000bu, 0x00000000u, 0x00040015u, 0x0000000du, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000du, 0x0000000eu, 0x00000000u,
    0x00040017u, 0x0000000fu, 0x0000000du, 0x00000002u, 0x0005002cu, 0x0000000fu, 0x00000010u, 0x0000000eu, 0x0000000eu, 0x00040017u,
    0x00000011u, 0x00000006u, 0x00000004u, 0x0004002bu, 0x00000006u, 0x00000013u, 0x00000000u, 0x00030016u, 0x00000015u, 0x00000020u,
    0x00040017u, 0x00000016u, 0x00000015u, 0x00000004u, 0x00040020u, 0x00000017u, 0x00000003u, 0x00000016u, 0x0004003bu, 0x00000017u,
    0x00000018u, 0x00000003u, 0x0004002bu, 0x00000015u, 0x0000001bu, 0x437f0000u, 0x0004002bu, 0x00000006u, 0x0000001eu, 0x00000002u,
    0x00020014u, 0x0000001fu, 0x0004002bu, 0x00000015u, 0x00000021u, 0x3f800000u, 0x0004002bu, 0x00000015u, 0x00000022u, 0x00000000u,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u,
    0x00000007u, 0x0004003du, 0x00000009u, 0x0000000cu, 0x0000000bu, 0x00060062u, 0x00000011u, 0x00000012u, 0x0000000cu, 0x00000010u,
    0x00002000u, 0x00050051u, 0x00000006u, 0x00000014u, 0x00000012u, 0x00000000u, 0x0003003eu, 0x00000008u, 0x00000014u, 0x0004003du,
    0x00000006u, 0x00000019u, 0x00000008u, 0x00040070u, 0x00000015u, 0x0000001au, 0x00000019u, 0x00050088u, 0x00000015u, 0x0000001cu,
    0x0000001au, 0x0000001bu, 0x0004003du, 0x00000006u, 0x0000001du, 0x00000008u, 0x000500aau, 0x0000001fu, 0x00000020u, 0x0000001du,
    0x0000001eu, 0x000600a9u, 0x00000015u, 0x00000023u, 0x00000020u, 0x00000021u, 0x00000022u, 0x00070050u, 0x00000016u, 0x00000024u,
    0x0000001cu, 0x00000023u, 0x00000022u, 0x00000021u, 0x0003003eu, 0x00000018u, 0x00000024u, 0x000100fdu, 0x00010038u,
};

static int r18j_stencil_feedback_gpu(vk_test_env_t *env) {
    vk_test_create_img(env, 990u, 8u, 8u, 37u, RG_RT_USAGE);
    vk_test_create_img(env, 991u, 8u, 8u, 130u,
                       VK_WIRE_IMG_USAGE_DEPTH_ATT | VK_WIRE_IMG_USAGE_SAMPLED |
                       0x80u /*INPUT_ATT*/ | VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST);
    vk_create_img_view_pkt_t iv;
    bs_mem_zero(env->mem, &iv, sizeof(iv));
    iv.slot = 992u; iv.gen = 1u; iv.src_slot = 991u; iv.src_gen = 1u;
    iv.pixel_format = 130u; iv.tex_type = 1u; iv.mip_count = 1u; iv.layer_count = 1u;
    iv.reserved = 4u /*VK_IMAGE_ASPECT_STENCIL_BIT*/;
    env->vk->exec_op(env->vk->ctx, VK_KIND_CREATE_IMG_VIEW, &iv, (uint32_t)sizeof(iv), NULL, 0u, NULL);
    vk_test_track_img(env, 992u);

    vk_test_create_dsl_pl_1b(env, 1u, 10u /*INPUT_ATTACHMENT*/, 1u, 0x10u /*FRAGMENT*/);
    vk_test_alloc_ds(env, 1u, 1u);
    vk_test_write_ds_img(env, 1u, 0u, 0u, 10u, 992u, 0u);
    vk_test_upload_shader(env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(env, 2u, kR18jSpvFsStencilFb, (uint32_t)(sizeof(kR18jSpvFsStencilFb) / 4u));

    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(env->mem, &gp, sizeof(gp));
    gp.vgpso_id = 1u; gp.pl_id = 1u; gp.vs_mod_id = 1u; gp.fs_mod_id = 2u;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    gp.has_ds = 1u; gp.stencil_test_enable = 1u;
    gp.stencil_front = (vk_wire_stencil_op_t){ 0u, 6u /*INCR_WRAP*/, 0u, 7u /*ALWAYS*/, 0xFFu, 0xFFu, 0u, 0u };
    gp.stencil_back  = gp.stencil_front;
    vk_test_create_gfx_pso_desc(env, &gp);
    vk_test_flush_pipelines(env);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts[3];
    atts[0] = vk_test_dyn_att(990u, 37u,  8u, 8u, 1u, 0u);
    atts[1] = vk_test_dyn_att(991u, 130u, 8u, 8u, 1u, 0u); atts[1].clear_u[0] = 0x3F800000u;
    atts[2] = vk_test_dyn_att(991u, 130u, 8u, 8u, 1u, 0u); atts[2].clear_u[0] = 0u;
    vk_cb_begin_dyn(&cb, 8u, 8u, 1u, 1u, 1u, atts);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, 8u, 8u);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_barrier(&cb, 0u, 0x0300ull, 0x0080ull, 0x0400ull, 0x0010ull, 1u, NULL, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_barrier(&cb, 0u, 0x0300ull, 0x0080ull, 0x0400ull, 0x0010ull, 1u, NULL, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env->vk->exec_cmdbuf(env->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(env, 1u);

    uint8_t px[4] = {0};
    int ok = !cb.overflow && vk_test_read_pixel(env, 990u, 8u, 8u, 4u, 4u, px) &&
             px[0] == 2u && px[1] > 240u;
    if (!ok) {
        fprintf(stderr, "[FAIL] R18j_STENCIL_FEEDBACK_MULTI_DRAW_GPU: px=(%u,%u,%u,%u) exp=(2,255,0,255)\n",
                px[0], px[1], px[2], px[3]);
    } else {
        printf("[PASS] R18j_STENCIL_FEEDBACK_MULTI_DRAW_GPU: 3 draws + 2 in-pass barriers read stencil=%u\n", px[0]);
    }
    return ok ? 0 : 1;
}

static int r18j_point_depth_bias_gpu(vk_test_env_t *env) {
    vk_test_create_img(env, 993u, 8u, 8u, 37u, RG_RT_USAGE);
    vk_test_create_img(env, 994u, 8u, 8u, 126u /*D32_SFLOAT*/,
                       VK_WIRE_IMG_USAGE_DEPTH_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST);
    vk_test_create_img(env, 995u, 8u, 8u, 37u, RG_RT_USAGE);
    vk_test_upload_shader(env, 3u, kR18jSpvVsPolyPt, (uint32_t)(sizeof(kR18jSpvVsPolyPt) / 4u));
    vk_test_upload_shader(env, 4u, kR18jSpvVsDepthProbe, (uint32_t)(sizeof(kR18jSpvVsDepthProbe) / 4u));
    vk_test_upload_shader(env, 5u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));

    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(env->mem, &gp, sizeof(gp));
    gp.vs_mod_id = 3u; gp.fs_mod_id = 5u; gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0u;
    gp.has_raster = 1u; gp.polygon_mode = 2u /*POINT*/; gp.depth_bias_enable = 1u; gp.depth_bias_const = 2097152.0f;
    gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = 1u; gp.depth_compare_op = 7u /*ALWAYS*/;
    gp.vgpso_id = 2u; vk_test_create_gfx_pso_desc(env, &gp);
    gp.vgpso_id = 3u; gp.depth_bias_enable = 0u; gp.depth_bias_const = 0.0f;
    vk_test_create_gfx_pso_desc(env, &gp);

    bs_mem_zero(env->mem, &gp, sizeof(gp));
    gp.vgpso_id = 4u; gp.vs_mod_id = 4u; gp.fs_mod_id = 5u;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = 0u; gp.depth_compare_op = 1u /*LESS*/;
    vk_test_create_gfx_pso_desc(env, &gp);
    vk_test_flush_pipelines(env);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        vk_wire_dyn_att_t atts[2];
        atts[0] = vk_test_dyn_att(pass == 0u ? 993u : 995u, 37u, 8u, 8u, 1u, 0u);
        bs_mem_copy(env->mem, atts[0].clear_u, sizeof(atts[0].clear_u), red, 16u);
        atts[1] = vk_test_dyn_att(994u, 126u, 8u, 8u, 1u, 0u); atts[1].clear_u[0] = 0x3F800000u;
        vk_cb_begin_dyn(&cb, 8u, 8u, 1u, 1u, 0u, atts);
        vk_cb_set_vp_sc(&cb, 8u, 8u);
        vk_cb_bind_pipe(&cb, pass == 0u ? 2u : 3u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_bind_pipe(&cb, 4u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
    }
    env->vk->exec_cmdbuf(env->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(env, 1u);

    uint8_t pb[4] = {0}, pu[4] = {0};
    int ok = !cb.overflow &&
             vk_test_read_pixel(env, 993u, 8u, 8u, 4u, 4u, pb) &&
             vk_test_read_pixel(env, 995u, 8u, 8u, 4u, 4u, pu) &&
             pb[1] > 240u && pb[0] < 15u && pu[0] > 240u && pu[1] < 15u;
    if (!ok) {
        fprintf(stderr, "[FAIL] R18j_POINT_MODE_DEPTH_BIAS_GPU: biased=(%u,%u,%u) unbiased=(%u,%u,%u)\n",
                pb[0], pb[1], pb[2], pu[0], pu[1], pu[2]);
    } else {
        printf("[PASS] R18j_POINT_MODE_DEPTH_BIAS_GPU: biased=GREEN(z=0.50>0.40) unbiased=RED(z=0.25<0.40)\n");
    }
    return ok ? 0 : 1;
}

static int test_r18j_ds_feedback_and_point_bias_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) return 1;
    vk_submit_cmdbuf_pkt_t boot_sb;
    bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
    env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);
    int fails = r18j_stencil_feedback_gpu(&env);
    fails += r18j_point_depth_bias_gpu(&env);
    vk_test_env_destroy(&env);
    return fails;
}

static int test_r18k_nibbler_invariant_taps_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) return 1;
    vk_test_create_img(&env, 910u, 16u, 16u, 37u, VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_COLOR_ATT);
    vk_test_create_img(&env, 911u, 16u, 16u, 37u, VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_COLOR_ATT);
    vk_test_create_sampler(&env, 912u);

    /* Two distinct bindless descriptor sets writing different textures to elem=0 must stay isolated (0 collisions). */
    vk_test_create_dsl_pl_1b(&env, 913u, 2u /* SAMPLED_IMAGE */, 1024u, 0x10u);
    vk_test_alloc_ds(&env, 914u, 913u);
    vk_test_alloc_ds(&env, 915u, 913u);
    vk_test_write_ds_img(&env, 914u, 0u, 0u, 2u /* SAMPLED_IMAGE */, 910u, 912u);
    vk_test_write_ds_img(&env, 915u, 0u, 0u, 2u /* SAMPLED_IMAGE */, 911u, 912u);

    /* Create a transient color attachment + view, render into it as memoryless (DONT_CARE), then sample it
     * to trigger recreate_with_views AND memless_demote_loss; also bind a VP/SC_WITH_COUNT pipe (0 unwired_dyn). */
    vk_test_create_img(&env, 916u, 16u, 16u, 37u, VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSIENT_ATT);
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(env.mem, &vp, sizeof(vp));
    vp.slot = 917u; vp.gen = 1u; vp.src_slot = 916u; vp.src_gen = 1u;
    vp.pixel_format = 70u; vp.base_mip = 0u; vp.mip_count = 1u; vp.base_layer = 0u; vp.layer_count = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(&env, 917u);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(env.mem, &gp, sizeof(gp));
    gp.vgpso_id = 1u; gp.vs_mod_id = 1u; gp.fs_mod_id = 2u; gp.topology = 3u; gp.sample_count = 1u;
    gp.dyn_state_mask = VK_WIRE_DYN_VP_WITH_COUNT | VK_WIRE_DYN_SC_WITH_COUNT;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    vk_test_create_gfx_pso_desc(&env, &gp);
    vk_test_flush_pipelines(&env);
    uint8_t cbuf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t att = vk_test_dyn_att(916u, 37u, 16u, 16u, 1u /*CLEAR*/, 1u /*DONT_CARE*/);
    vk_cb_begin_dyn(&cb, 16u, 16u, 1u, 0u, 0u, &att);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, 16u, 16u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);
    vk_test_write_ds_img(&env, 914u, 0u, 1u, 2u /* SAMPLED_IMAGE */, 917u, 912u);

    bs_nibbler_flush(env.nib);
    uint32_t col = __atomic_load_n(&env.nib_bindless_collisions, __ATOMIC_ACQUIRE);
    uint32_t rvw = __atomic_load_n(&env.nib_recreate_with_views, __ATOMIC_ACQUIRE);
    uint32_t uwd = __atomic_load_n(&env.nib_unwired_dyn, __ATOMIC_ACQUIRE);
    uint32_t mll = __atomic_load_n(&env.nib_memless_demote_loss, __ATOMIC_ACQUIRE);
    vk_test_env_destroy(&env);
    int ok = (col == 0u && rvw >= 1u && uwd == 0u && mll >= 1u);
    if (!ok) {
        fprintf(stderr, "[FAIL] R18k_NIBBLER_INVARIANT_TAPS_GPU: col=%u rvw=%u unwired_dyn=%u memless_loss=%u\n",
                col, rvw, uwd, mll);
    } else {
        printf("[PASS] R18k_NIBBLER_INVARIANT_TAPS_GPU: col=%u rvw=%u unwired_dyn=%u memless_loss=%u\n",
               col, rvw, uwd, mll);
    }
    return ok ? 0 : 1;
}

static int test_r18l_f8_pass_probe_and_copy_log_gpu(void) {
    char cap_dir[256];
    snprintf(cap_dir, sizeof(cap_dir), "/tmp/bs_vk_r18l_%d", (int)getpid());
    (void)bs_os_remove_tree(cap_dir);
    setenv("MTLF_VK_CAPTURE_DIR", cap_dir, 1);
    setenv("MTLF_VK_INSPECT_FRAME", "2", 1);

    vk_test_env_t env;
    int booted = vk_test_env_boot(&env, RG_UMA_POOL_BYTES);
    unsetenv("MTLF_VK_CAPTURE_DIR");
    unsetenv("MTLF_VK_INSPECT_FRAME");
    if (!booted) { (void)bs_os_remove_tree(cap_dir); return 1; }
    env.allow_output_nan = 1; /* CS intentionally writes NaN to verify pass_probe_nan + auto-PNG */

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(env.mem, &sc, sizeof(sc));
    sc.width = 256u; sc.height = 128u; sc.windowed = 0u; sc.vk_format = 37u; sc.min_image_count = 3u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    vk_test_create_img(&env, 920u, 256u, 128u, 37u, RG_RT_USAGE);
    vk_test_create_img(&env, 921u, 256u, 128u, 37u, RG_RT_USAGE);
    vk_test_create_img(&env, 924u, 256u, 128u, 97u /* RGBA16F */,
                       VK_WIRE_IMG_USAGE_STORAGE | VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_SRC);
    vk_create_img_view_pkt_t iv;
    bs_mem_zero(env.mem, &iv, sizeof(iv));
    iv.slot = 925u; iv.gen = 1u; iv.src_slot = 924u; iv.src_gen = 1u;
    iv.pixel_format = 97u; iv.tex_type = 1u; iv.mip_count = 1u; iv.layer_count = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_CREATE_IMG_VIEW, &iv, (uint32_t)sizeof(iv), NULL, 0u, NULL);
    vk_test_track_img(&env, 925u);

    rg_spv_b_t cs_nan;
    rg_spv_init(&cs_nan, 32u);
    RG_SPV(&cs_nan, 17u, 1u); RG_SPV(&cs_nan, 14u, 0u, 1u);
    RG_SPV(&cs_nan, 15u, 5u, 4u, 0x6E69616Du, 0u, 18u);
    RG_SPV(&cs_nan, 16u, 4u, 17u, 8u, 8u, 1u);
    RG_SPV(&cs_nan, 71u, 11u, 34u, 0u); RG_SPV(&cs_nan, 71u, 11u, 33u, 0u);
    RG_SPV(&cs_nan, 71u, 18u, 11u, 28u);
    RG_SPV(&cs_nan, 19u, 2u); RG_SPV(&cs_nan, 33u, 3u, 2u);
    RG_SPV(&cs_nan, 22u, 6u, 32u); RG_SPV(&cs_nan, 23u, 7u, 6u, 4u);
    RG_SPV(&cs_nan, 25u, 8u, 6u, 1u, 0u, 0u, 0u, 2u, 2u /* Rgba16f */);
    RG_SPV(&cs_nan, 32u, 9u, 0u, 8u); RG_SPV(&cs_nan, 59u, 9u, 11u, 0u);
    RG_SPV(&cs_nan, 21u, 12u, 32u, 0u); RG_SPV(&cs_nan, 23u, 13u, 12u, 3u);
    RG_SPV(&cs_nan, 23u, 14u, 12u, 2u); RG_SPV(&cs_nan, 32u, 15u, 1u, 13u);
    RG_SPV(&cs_nan, 59u, 15u, 18u, 1u);
    RG_SPV(&cs_nan, 43u, 6u, 20u, 0x7FC00000u); RG_SPV(&cs_nan, 43u, 6u, 21u, 0u);
    RG_SPV(&cs_nan, 43u, 6u, 22u, 0x3F800000u);
    RG_SPV(&cs_nan, 44u, 7u, 23u, 20u, 21u, 21u, 22u);
    RG_SPV(&cs_nan, 54u, 2u, 4u, 0u, 3u); RG_SPV(&cs_nan, 248u, 5u);
    RG_SPV(&cs_nan, 61u, 8u, 24u, 11u); RG_SPV(&cs_nan, 61u, 13u, 25u, 18u);
    RG_SPV(&cs_nan, 79u, 14u, 26u, 25u, 25u, 0u, 1u);
    RG_SPV(&cs_nan, 99u, 24u, 26u, 23u);
    RG_SPV0(&cs_nan, 253u); RG_SPV0(&cs_nan, 56u);

    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 3u, cs_nan.w, cs_nan.n);
    vk_test_upload_shader(&env, 4u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_create_dsl_pl_1b(&env, 922u, 2u /* SAMPLED_IMAGE */, 1u, 0x10u);
    vk_test_alloc_ds(&env, 923u, 922u);
    vk_test_create_gfx_pso(&env, 10u, 922u, 1u, 2u, 37u, 256u, 128u);
    vk_test_create_dsl_pl_1b(&env, 928u, 7u /* STORAGE_BUFFER */, 1u, 0x10u);
    vk_test_alloc_ds(&env, 929u, 928u);
    vk_test_create_gfx_pso(&env, 12u, 928u, 4u, 2u, 37u, 256u, 128u);
    vk_test_create_dsl_pl_1b(&env, 926u, 3u /* STORAGE_IMAGE */, 1u, 0x20u);
    vk_test_alloc_ds(&env, 927u, 926u);
    vk_test_write_ds_img(&env, 927u, 0u, 0u, 3u /* STORAGE_IMAGE */, 925u, 0u);
    vk_test_create_compute_pso(&env, 11u, 926u, 3u);
    vk_test_flush_pipelines(&env);

    /* Real present flip 1 (flags=0) arms DIAG_CAP_INSPECT for Frame 2 (frame_2.txt + pass_probe_2.txt). */
    vk_present_pkt_t pr;
    bs_mem_zero(env.mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++env.frame_n); pr.flags = 0u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(env.core, 10000u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 920u, 37u, 256u, 128u, red);
    vk_cb_set_vp_sc(&cb, 256u, 128u);
    vk_cb_bind_pipe(&cb, 10u, 0u);
    vk_cb_bind_ds(&cb, 0u, 923u, 922u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_bind_pipe(&cb, 12u, 0u);
    vk_cb_bind_ds(&cb, 0u, 929u, 928u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    vk_cb_copy_img(&cb, 920u, 921u, 256u, 128u);
    vk_cb_bind_pipe(&cb, 11u, 1u);
    vk_cb_bind_ds(&cb, 0u, 927u, 926u, 1u);
    vk_cb_dispatch(&cb, 32u, 16u, 1u);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);

    pr.frame_n = (uint32_t)(++env.frame_n); pr.flags = 0u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(env.core, 10000u);

    uint8_t px[4] = { 0 };
    int px_ok = vk_test_read_pixel(&env, 921u, 256u, 128u, 64u, 64u, px) && px[1] > 240u && px[0] < 15u;
    bs_nibbler_flush(env.nib);
    uint32_t nan_faults = __atomic_load_n(&env.nib_pass_probe_nan, __ATOMIC_ACQUIRE);
    vk_test_env_destroy(&env);

    char ppath[320], fpath[320], mpath[320], spath[320];
    snprintf(ppath, sizeof(ppath), "%s/pass_probe_2.txt", cap_dir);
    snprintf(fpath, sizeof(fpath), "%s/frame_2.txt", cap_dir);
    snprintf(mpath, sizeof(mpath), "%s/shaders_2/manifest.txt", cap_dir);
    snprintf(spath, sizeof(spath), "%s/pass_002_CS3_v925_nan.png", cap_dir);
    char pbuf[4096] = {0}, fbuf[8192] = {0}, mbuf[4096] = {0};
    FILE *pf = fopen(ppath, "rb"); if (pf) { (void)fread(pbuf, 1u, sizeof(pbuf) - 1u, pf); fclose(pf); }
    FILE *ff = fopen(fpath, "rb"); if (ff) { (void)fread(fbuf, 1u, sizeof(fbuf) - 1u, ff); fclose(ff); }
    FILE *mf = fopen(mpath, "rb"); if (mf) { (void)fread(mbuf, 1u, sizeof(mbuf) - 1u, mf); fclose(mf); }
    int snap_ok = bs_os_path_exists(spath);
    (void)bs_os_remove_tree(cap_dir);

    int ok = px_ok && snap_ok && nan_faults >= 1u &&
             strstr(pbuf, "PASS #1 op=FS mod=2 aux=4 att=0 vtex=920") != NULL &&
             strstr(pbuf, "PASS #2 op=CS mod=3 aux=0 att=0 vtex=925") != NULL &&
             strstr(pbuf, "SNAPSHOT pass_002_CS3_v925_nan.png (reason=nan)") != NULL &&
             strstr(pbuf, "PASS_PROBE_END passes=2 nan_snaps=1") != NULL &&
             strstr(fbuf, "COPY_IMG_RESULT mode=") != NULL &&
             strstr(mbuf, "pl=922") != NULL && strstr(mbuf, "pl=926") != NULL && strstr(mbuf, "pl=928") != NULL;
    if (!ok) {
        fprintf(stderr, "[FAIL] R18l_F8_PASS_PROBE_AND_COPY_LOG_GPU: px_ok=%d px=(%u,%u,%u) snap=%d nan_faults=%u\npbuf:\n%s\nfbuf:\n%s\nmbuf:\n%s\n",
                px_ok, px[0], px[1], px[2], snap_ok, nan_faults, pbuf, fbuf, mbuf);
    } else {
        printf("[PASS] R18l_F8_PASS_PROBE_AND_COPY_LOG_GPU: FS+CS pass_probe, NaN snap+fault(%u), COPY_IMG_RESULT & bind_map manifest verified\n",
               nan_faults);
    }
    return ok ? 0 : 1;
}

static void r18m_build_bl_cs(rg_spv_b_t *cs, int two_sets) {
    rg_spv_init(cs, 64u);
    RG_SPV(cs, 17u, 1u); RG_SPV(cs, 17u, 5301u); /* Shader + RuntimeDescriptorArray */
    RG_SPV(cs, 14u, 0u, 1u);
    RG_SPV(cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
    RG_SPV(cs, 16u, 4u, 17u, 1u, 1u, 1u);
    RG_SPV(cs, 71u, 15u, 6u, 4u); RG_SPV(cs, 71u, 16u, 2u); RG_SPV(cs, 72u, 16u, 0u, 35u, 0u);
    RG_SPV(cs, 71u, 20u, 34u, 0u); RG_SPV(cs, 71u, 20u, 33u, 0u);
    RG_SPV(cs, 71u, 21u, 34u, 0u); RG_SPV(cs, 71u, 21u, 33u, 1u);
    if (two_sets) {
        RG_SPV(cs, 71u, 44u, 34u, 1u); RG_SPV(cs, 71u, 44u, 33u, 0u);
        RG_SPV(cs, 71u, 45u, 34u, 1u); RG_SPV(cs, 71u, 45u, 33u, 1u);
        RG_SPV(cs, 71u, 22u, 34u, 2u); RG_SPV(cs, 71u, 22u, 33u, 0u);
    } else {
        RG_SPV(cs, 71u, 22u, 34u, 1u); RG_SPV(cs, 71u, 22u, 33u, 0u);
    }
    RG_SPV(cs, 19u, 2u); RG_SPV(cs, 33u, 3u, 2u);
    RG_SPV(cs, 22u, 5u, 32u); RG_SPV(cs, 21u, 6u, 32u, 0u);
    RG_SPV(cs, 23u, 7u, 5u, 2u); RG_SPV(cs, 23u, 8u, 5u, 4u);
    RG_SPV(cs, 25u, 9u, 5u, 1u, 0u, 0u, 0u, 1u, 0u);
    RG_SPV(cs, 29u, 10u, 9u);
    RG_SPV(cs, 32u, 11u, 0u, 10u); RG_SPV(cs, 32u, 12u, 0u, 9u);
    RG_SPV(cs, 26u, 13u); RG_SPV(cs, 27u, 14u, 9u);
    RG_SPV(cs, 32u, 19u, 0u, 13u);
    RG_SPV(cs, 29u, 15u, 5u); RG_SPV(cs, 30u, 16u, 15u);
    RG_SPV(cs, 32u, 17u, 12u, 16u); RG_SPV(cs, 32u, 18u, 12u, 5u);
    RG_SPV(cs, 43u, 6u, 23u, 0u); RG_SPV(cs, 43u, 6u, 24u, 1u);
    RG_SPV(cs, 43u, 6u, 25u, 2u); RG_SPV(cs, 43u, 6u, 26u, 3u);
    if (two_sets) {
        RG_SPV(cs, 43u, 6u, 46u, 4u); RG_SPV(cs, 43u, 6u, 47u, 5u);
        RG_SPV(cs, 43u, 6u, 48u, 6u); RG_SPV(cs, 43u, 6u, 49u, 7u);
    }
    RG_SPV(cs, 43u, 5u, 27u, 0x3F000000u); RG_SPV(cs, 43u, 5u, 28u, 0u);
    RG_SPV(cs, 44u, 7u, 29u, 27u, 27u);
    RG_SPV(cs, 59u, 11u, 20u, 0u); RG_SPV(cs, 59u, 19u, 21u, 0u);
    if (two_sets) { RG_SPV(cs, 59u, 11u, 44u, 0u); RG_SPV(cs, 59u, 19u, 45u, 0u); }
    RG_SPV(cs, 59u, 17u, 22u, 12u);
    RG_SPV(cs, 54u, 2u, 4u, 0u, 3u); RG_SPV(cs, 248u, 30u);
    RG_SPV(cs, 65u, 12u, 31u, 20u, 23u);
    RG_SPV(cs, 61u, 9u, 32u, 31u); RG_SPV(cs, 61u, 13u, 33u, 21u);
    RG_SPV(cs, 86u, 14u, 34u, 32u, 33u);
    RG_SPV(cs, 88u, 8u, 35u, 34u, 29u, 2u, 28u);
    RG_SPV(cs, 81u, 5u, 36u, 35u, 0u); RG_SPV(cs, 81u, 5u, 37u, 35u, 1u);
    RG_SPV(cs, 81u, 5u, 38u, 35u, 2u); RG_SPV(cs, 81u, 5u, 39u, 35u, 3u);
    RG_SPV(cs, 65u, 18u, 40u, 22u, 23u, 23u); RG_SPV(cs, 62u, 40u, 36u);
    RG_SPV(cs, 65u, 18u, 41u, 22u, 23u, 24u); RG_SPV(cs, 62u, 41u, 37u);
    RG_SPV(cs, 65u, 18u, 42u, 22u, 23u, 25u); RG_SPV(cs, 62u, 42u, 38u);
    RG_SPV(cs, 65u, 18u, 43u, 22u, 23u, 26u); RG_SPV(cs, 62u, 43u, 39u);
    if (two_sets) {
        RG_SPV(cs, 65u, 12u, 50u, 44u, 23u);
        RG_SPV(cs, 61u, 9u, 51u, 50u); RG_SPV(cs, 61u, 13u, 52u, 45u);
        RG_SPV(cs, 86u, 14u, 53u, 51u, 52u);
        RG_SPV(cs, 88u, 8u, 54u, 53u, 29u, 2u, 28u);
        RG_SPV(cs, 81u, 5u, 55u, 54u, 0u); RG_SPV(cs, 81u, 5u, 56u, 54u, 1u);
        RG_SPV(cs, 81u, 5u, 57u, 54u, 2u); RG_SPV(cs, 81u, 5u, 58u, 54u, 3u);
        RG_SPV(cs, 65u, 18u, 59u, 22u, 23u, 46u); RG_SPV(cs, 62u, 59u, 55u);
        RG_SPV(cs, 65u, 18u, 60u, 22u, 23u, 47u); RG_SPV(cs, 62u, 60u, 56u);
        RG_SPV(cs, 65u, 18u, 61u, 22u, 23u, 48u); RG_SPV(cs, 62u, 61u, 57u);
        RG_SPV(cs, 65u, 18u, 62u, 22u, 23u, 49u); RG_SPV(cs, 62u, 62u, 58u);
    }
    RG_SPV0(cs, 253u); RG_SPV0(cs, 56u);
}

static int r18m_rgb_eq(const float *p, float er, float eg, float eb) {
    if (!p) return 0;
    float dr = p[0] - er, dg = p[1] - eg, db = p[2] - eb;
    if (dr < 0.0f) dr = -dr; if (dg < 0.0f) dg = -dg; if (db < 0.0f) db = -db;
    return (dr < 0.1f && dg < 0.1f && db < 0.1f) ? 1 : 0;
}

static int test_r18m_per_ds_bindless_isolation_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    /* DSL 1: bindless sampled-image array (cnt=4096, UPDATE_AFTER_BIND|PARTIALLY_BOUND) + sampler */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl1;
    bs_mem_zero(env.mem, &dsl1, sizeof(dsl1));
    dsl1.h.dsl_id = 1u; dsl1.h.decl_count = 2u;
    dsl1.d[0].binding = 0u; dsl1.d[0].desc_type = 2u; dsl1.d[0].count = 4096u;
    dsl1.d[0].stage_flags = 0x20u; dsl1.d[0].binding_flags = 0x5u;
    dsl1.d[1].binding = 1u; dsl1.d[1].desc_type = 0u; dsl1.d[1].count = 1u; dsl1.d[1].stage_flags = 0x20u;
    uint32_t off1 = vk_test_uma_stage(&env, &dsl1, (uint32_t)sizeof(dsl1));

    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl_out;
    bs_mem_zero(env.mem, &dsl_out, sizeof(dsl_out));
    dsl_out.h.dsl_id = 2u; dsl_out.h.decl_count = 1u;
    dsl_out.d[0].binding = 0u; dsl_out.d[0].desc_type = 7u; dsl_out.d[0].count = 1u; dsl_out.d[0].stage_flags = 0x20u;
    uint32_t off2 = vk_test_uma_stage(&env, &dsl_out, (uint32_t)sizeof(dsl_out));

    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL;
    dc.id0 = 1u; dc.data_ref.offset = off1; dc.data_ref.length = (uint32_t)sizeof(dsl1);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    dc.id0 = 2u; dc.data_ref.offset = off2; dc.data_ref.length = (uint32_t)sizeof(dsl_out);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl1, pl2;
    bs_mem_zero(env.mem, &pl1, sizeof(pl1));
    pl1.pl_id = 1u; pl1.set_count = 2u; pl1.dsl_ids[0] = 1u; pl1.dsl_ids[1] = 2u;
    bs_mem_zero(env.mem, &pl2, sizeof(pl2));
    pl2.pl_id = 2u; pl2.set_count = 3u; pl2.dsl_ids[0] = 1u; pl2.dsl_ids[1] = 1u; pl2.dsl_ids[2] = 2u;
    uint32_t po1 = vk_test_uma_stage(&env, &pl1, (uint32_t)sizeof(pl1));
    uint32_t po2 = vk_test_uma_stage(&env, &pl2, (uint32_t)sizeof(pl2));
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL;
    dc.id0 = 1u; dc.data_ref.offset = po1; dc.data_ref.length = (uint32_t)sizeof(pl1);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    dc.id0 = 2u; dc.data_ref.offset = po2; dc.data_ref.length = (uint32_t)sizeof(pl2);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    rg_spv_b_t cs1, cs2;
    r18m_build_bl_cs(&cs1, 0); r18m_build_bl_cs(&cs2, 1);
    vk_test_upload_shader(&env, 1u, cs1.w, cs1.n);
    vk_test_upload_shader(&env, 2u, cs2.w, cs2.n);
    vk_test_create_compute_pso(&env, 1u, 1u, 1u);
    vk_test_create_compute_pso(&env, 2u, 2u, 2u);

    vk_test_create_sampler(&env, 1u);
    vk_test_create_img(&env, 940u, 8u, 8u, 37u, RG_RT_USAGE); /* RED */
    vk_test_create_img(&env, 941u, 8u, 8u, 37u, RG_RT_USAGE); /* GREEN */
    vk_test_create_img(&env, 942u, 8u, 8u, 37u, RG_RT_USAGE); /* BLUE */
    vk_test_create_img(&env, 943u, 8u, 8u, 37u, VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST); /* recreated -> YELLOW */
    for (uint32_t i = 0u; i < 8u; i++) {
        vk_test_create_buf(&env, 10u + i, 950u + i, 64u);
        vk_test_alloc_ds(&env, 20u + i, 2u);
        vk_test_write_ds_buf(&env, 20u + i, 0u, 7u, 950u + i, 64u);
    }
    for (uint32_t d = 11u; d <= 15u; d++) {
        vk_test_alloc_ds(&env, d, 1u);
        vk_test_write_ds_img(&env, d, 1u, 0u, 0u, 0u, 1u);
    }
    vk_test_flush_pipelines(&env);

    /* (A) Double-buffered bindless sets on same DSL & elem=0 + (B) simultaneous dual bindless sets */
    vk_test_write_ds_img(&env, 11u, 0u, 0u, 2u, 940u, 0u); /* dsA[0] = RED */
    vk_test_write_ds_img(&env, 12u, 0u, 0u, 2u, 941u, 0u); /* dsB[0] = GREEN */
    vk_test_write_ds_img(&env, 13u, 0u, 0u, 2u, 942u, 0u); /* dsC[0] = BLUE */

    const float red[4]    = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float green[4]  = { 0.0f, 1.0f, 0.0f, 1.0f };
    const float blue[4]   = { 0.0f, 0.0f, 1.0f, 1.0f };
    const float yellow[4] = { 1.0f, 1.0f, 0.0f, 1.0f };
    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 940u, 37u, 8u, 8u, red);   vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 941u, 37u, 8u, 8u, green); vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 942u, 37u, 8u, 8u, blue);  vk_cb_end_rp(&cb);
    const uint32_t imgs3[3] = { 940u, 941u, 942u };
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x800ull, 0x100ull, 0x20ull, 0u, imgs3, 3u);
    vk_cb_bind_pipe(&cb, 1u, 1u);
    vk_cb_bind_ds(&cb, 0u, 11u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 20u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out0 = dsA (RED) */
    vk_cb_bind_ds(&cb, 0u, 12u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 21u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out1 = dsB (GREEN) */
    vk_cb_bind_ds(&cb, 0u, 14u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 23u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* bake empty dsD */
    vk_cb_bind_pipe(&cb, 2u, 1u);
    vk_cb_bind_ds(&cb, 0u, 11u, 2u, 1u); vk_cb_bind_ds(&cb, 1u, 13u, 2u, 1u); vk_cb_bind_ds(&cb, 2u, 22u, 2u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out2[0..3]=RED, out2[4..7]=BLUE */
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    /* (C) UPDATE_AFTER_BIND on previously baked empty dsD + (D) vkCopyDescriptorSets dsA->dsE then mutate dsA */
    vk_test_write_ds_img(&env, 14u, 0u, 0u, 2u, 942u, 0u); /* dsD[0] = BLUE after prior bake */
    vk_wire_ds_copy_t cpy = { 11u, 15u, 0u, 0u, 0u, 0u, 1u, 0u };
    uint32_t coff = vk_test_uma_stage(&env, &cpy, (uint32_t)sizeof(cpy));
    bs_mem_zero(env.mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_COPY_DS; dc.aux = 1u; dc.data_ref.offset = coff; dc.data_ref.length = (uint32_t)sizeof(cpy);
    env.vk->exec_op(env.vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    vk_test_write_ds_img(&env, 11u, 0u, 0u, 2u, 941u, 0u); /* mutate dsA -> GREEN; dsE must remain RED */

    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_bind_pipe(&cb, 1u, 1u);
    vk_cb_bind_ds(&cb, 0u, 14u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 23u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out3 = dsD (BLUE) */
    vk_cb_bind_ds(&cb, 0u, 15u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 24u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out4 = dsE (RED) */
    vk_cb_bind_ds(&cb, 0u, 11u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 25u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out5 = dsA (GREEN) */
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    /* (E) Bind tex 943 into BOTH dsA[0] & dsB[0], then recreate 943 via RT clear (YELLOW) -> BOTH retarget cleanly */
    vk_test_write_ds_img(&env, 11u, 0u, 0u, 2u, 943u, 0u);
    vk_test_write_ds_img(&env, 12u, 0u, 0u, 2u, 943u, 0u);
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 943u, 37u, 8u, 8u, yellow); vk_cb_end_rp(&cb);
    const uint32_t img943 = 943u;
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x800ull, 0x100ull, 0x20ull, 0u, &img943, 1u);
    vk_cb_bind_pipe(&cb, 1u, 1u);
    vk_cb_bind_ds(&cb, 0u, 11u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 26u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out6 = dsA (YELLOW) */
    vk_cb_bind_ds(&cb, 0u, 12u, 1u, 1u); vk_cb_bind_ds(&cb, 1u, 27u, 1u, 1u); vk_cb_dispatch(&cb, 1u, 1u, 1u); /* out7 = dsB (YELLOW) */
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    const float *o0 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 950u, NULL);
    const float *o1 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 951u, NULL);
    const float *o2 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 952u, NULL);
    const float *o3 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 953u, NULL);
    const float *o4 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 954u, NULL);
    const float *o5 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 955u, NULL);
    const float *o6 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 956u, NULL);
    const float *o7 = (const float *)env.vk->map_buffer_uma(env.vk->ctx, 957u, NULL);
    bs_nibbler_flush(env.nib);
    uint32_t col = __atomic_load_n(&env.nib_bindless_collisions, __ATOMIC_ACQUIRE);

    int ok_a = r18m_rgb_eq(o0, 1.0f, 0.0f, 0.0f) && r18m_rgb_eq(o1, 0.0f, 1.0f, 0.0f);
    int ok_b = o2 && r18m_rgb_eq(o2, 1.0f, 0.0f, 0.0f) && r18m_rgb_eq(o2 + 4, 0.0f, 0.0f, 1.0f);
    int ok_c = r18m_rgb_eq(o3, 0.0f, 0.0f, 1.0f);
    int ok_d = r18m_rgb_eq(o4, 1.0f, 0.0f, 0.0f) && r18m_rgb_eq(o5, 0.0f, 1.0f, 0.0f);
    int ok_e = r18m_rgb_eq(o6, 1.0f, 1.0f, 0.0f) && r18m_rgb_eq(o7, 1.0f, 1.0f, 0.0f);
    int ok = !cb.overflow && col == 0u && ok_a && ok_b && ok_c && ok_d && ok_e;
    if (!ok) {
        fprintf(stderr,
                "[FAIL] R18m_PER_DS_BINDLESS_ISOLATION_GPU: col=%u A=%d(%.1f,%.1f,%.1f/%.1f,%.1f,%.1f) B=%d(%.1f,%.1f,%.1f/%.1f,%.1f,%.1f) C=%d(%.1f,%.1f,%.1f) D=%d(%.1f,%.1f,%.1f/%.1f,%.1f,%.1f) E=%d(%.1f,%.1f,%.1f/%.1f,%.1f,%.1f)\n",
                col, ok_a, o0 ? o0[0] : -1.f, o0 ? o0[1] : -1.f, o0 ? o0[2] : -1.f,
                o1 ? o1[0] : -1.f, o1 ? o1[1] : -1.f, o1 ? o1[2] : -1.f,
                ok_b, o2 ? o2[0] : -1.f, o2 ? o2[1] : -1.f, o2 ? o2[2] : -1.f,
                o2 ? o2[4] : -1.f, o2 ? o2[5] : -1.f, o2 ? o2[6] : -1.f,
                ok_c, o3 ? o3[0] : -1.f, o3 ? o3[1] : -1.f, o3 ? o3[2] : -1.f,
                ok_d, o4 ? o4[0] : -1.f, o4 ? o4[1] : -1.f, o4 ? o4[2] : -1.f,
                o5 ? o5[0] : -1.f, o5 ? o5[1] : -1.f, o5 ? o5[2] : -1.f,
                ok_e, o6 ? o6[0] : -1.f, o6 ? o6[1] : -1.f, o6 ? o6[2] : -1.f,
                o7 ? o7[0] : -1.f, o7 ? o7[1] : -1.f, o7 ? o7[2] : -1.f);
    } else {
        printf("[PASS] R18m_PER_DS_BINDLESS_ISOLATION_GPU: double-buf, dual-set, UAB, copy & dual-retarget isolated (col=0)\n");
    }
    vk_test_env_destroy(&env);
    return ok ? 0 : 1;
}

static int r18n_has_dev_ext(const vk_wire_caps_blob_t *blob, const char *name, uint32_t *out_ver) {
    if (!blob || !name) return 0;
    uint32_t n = blob->dev_ext_count <= VK_WIRE_MAX_DEV_EXTS ? blob->dev_ext_count : VK_WIRE_MAX_DEV_EXTS;
    for (uint32_t i = 0u; i < n; i++) {
        if (strcmp(blob->dev_exts[i].name, name) == 0) {
            if (out_ver) *out_ver = blob->dev_exts[i].spec_version;
            return 1;
        }
    }
    return 0;
}

static int r18n_query_props_and_blob(vk_test_env_t *env, vk_ans_props_pkt_t *props,
                                     vk_wire_caps_blob_t *out_blob) {
    vk_ask_pkt_t ask;
    bs_mem_zero(env->mem, &ask, sizeof(ask));
    ask.qid = 1u; ask.query_type = VK_ASK_PROPS;
    uint32_t olen = 0u;
    if (env->vk->exec_op(env->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                         props, (uint32_t)sizeof(*props), &olen) != BS_FORGE_OK ||
        olen < (uint32_t)sizeof(*props)) {
        return 0;
    }
    uint32_t bsz = (uint32_t)((sizeof(*out_blob) + 15u) & ~15u);
    uint32_t boff = vk_test_uma_stage(env, out_blob, bsz);
    bs_mem_zero(env->mem, &ask, sizeof(ask));
    ask.qid = 2u; ask.query_type = VK_ASK_CAPS_BLOB;
    ask.bulk_ref.offset = boff; ask.bulk_ref.length = bsz;
    vk_ans_cache_pkt_t cans;
    bs_mem_zero(env->mem, &cans, sizeof(cans));
    olen = 0u;
    if (env->vk->exec_op(env->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                         &cans, (uint32_t)sizeof(cans), &olen) != BS_FORGE_OK ||
        cans.status != 0u || cans.byte_size < (uint32_t)sizeof(*out_blob)) {
        return 0;
    }
    bs_mem_copy(env->mem, out_blob, sizeof(*out_blob), env->uma + boff, sizeof(*out_blob));
    return 1;
}

static int test_r18n_dynamic_vk_ext_advertisement_gpu(void) {
    int fails = 0;
    vk_wire_caps_blob_t *blob = (vk_wire_caps_blob_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*blob));
    if (!blob) return 1;

    /* (A) Hardware-equivalent Temper profile (NVX off by default): feature-bit <-> extension lockstep */
    bs_os_unsetenv("MTLF_FAKE_NV");
    bs_os_unsetenv("MTLF_ENABLE_DLSS");
    bs_os_unsetenv("BLACKSMITH_WIN_GPU_TEMPER");
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, 0u)) { bs_mem_host_free(NULL, blob); vk_test_env_destroy(&env); return 1; }
    vk_ans_props_pkt_t props;
    bs_mem_zero(env.mem, &props, sizeof(props));
    if (!r18n_query_props_and_blob(&env, &props, blob)) {
        fprintf(stderr, "[FAIL] R18n_DYN_VK_EXTS: native query failed\n");
        fails++;
    } else {
        int rt_feat     = (props.feat_v14 & VK_FEAT_V14_RAY_TRACING_PIPE) != 0u;
        int mesh_feat   = (props.feat_v14 & VK_FEAT_V14_MESH_SHADER) != 0u;
        int af_feat     = (props.feat_v14 & VK_FEAT_V14_ATOMIC_FLOAT_F32) != 0u;
        int minlod_feat = (props.feat_v14 & VK_FEAT_V14_IMAGE_VIEW_MIN_LOD) != 0u;
        int eds2_feat   = (props.feat_v13 & VK_FEAT_V13_EXT_DYN_STATE_2) != 0u;
        uint32_t dg_v = 0u, lr_v = 0u;
        int ok = (props.vendor_id == 0x10DEu) && (props.device_id != 0u) &&
                 (blob->dev_ext_count >= 95u) &&
                 r18n_has_dev_ext(blob, "VK_KHR_device_group", &dg_v) && dg_v >= 4u &&
                 r18n_has_dev_ext(blob, "VK_KHR_line_rasterization", &lr_v) && lr_v >= 1u &&
                 (r18n_has_dev_ext(blob, "VK_KHR_ray_tracing_pipeline", NULL) == rt_feat) &&
                 (r18n_has_dev_ext(blob, "VK_EXT_mesh_shader", NULL) == mesh_feat) &&
                 (r18n_has_dev_ext(blob, "VK_EXT_shader_atomic_float", NULL) == af_feat) &&
                 (r18n_has_dev_ext(blob, "VK_EXT_image_view_min_lod", NULL) == minlod_feat) &&
                 (r18n_has_dev_ext(blob, "VK_EXT_extended_dynamic_state2", NULL) == eds2_feat) &&
                 !r18n_has_dev_ext(blob, "VK_NVX_binary_import", NULL);
        if (!ok) {
            fprintf(stderr, "[FAIL] R18n_DYN_VK_EXTS: native parity mismatch (dev_cnt=%u dg=%u lr=%u rt=%d mesh=%d af=%d minlod=%d)\n",
                    blob->dev_ext_count, dg_v, lr_v, rt_feat, mesh_feat, af_feat, minlod_feat);
            fails++;
        }
    }
    vk_test_env_destroy(&env);

    /* (B) Dynamic fake_nv=1 + RTX 5080 Temper override: VK_NVX_* + 0x10DE:0x2C02 verified */
    bs_os_setenv("MTLF_FAKE_NV", "1", 1);
    bs_os_setenv("BLACKSMITH_WIN_GPU_TEMPER", "rtx_5080", 1);
    vk_test_env_t env_nv;
    if (!vk_test_env_boot(&env_nv, 0u)) {
        bs_os_unsetenv("MTLF_FAKE_NV");
        bs_os_unsetenv("BLACKSMITH_WIN_GPU_TEMPER");
        bs_mem_host_free(NULL, blob);
        vk_test_env_destroy(&env_nv);
        return 1;
    }
    bs_mem_zero(env_nv.mem, &props, sizeof(props));
    bs_mem_zero(env_nv.mem, blob, sizeof(*blob));
    uint32_t nvx_bin_v = 0u, nvx_img_v = 0u;
    if (!r18n_query_props_and_blob(&env_nv, &props, blob) ||
        props.vendor_id != 0x10DEu || props.device_id != 0x2C02u ||
        blob->dev_ext_count <= 96u ||
        !r18n_has_dev_ext(blob, "VK_NVX_binary_import", &nvx_bin_v) || nvx_bin_v < 2u ||
        !r18n_has_dev_ext(blob, "VK_NVX_image_view_handle", &nvx_img_v) || nvx_img_v < 4u) {
        fprintf(stderr, "[FAIL] R18n_DYN_VK_EXTS: fake_nv=1/rtx_5080 failed (vid=0x%x did=0x%x cnt=%u bin=%u img=%u)\n",
                props.vendor_id, props.device_id, blob->dev_ext_count, nvx_bin_v, nvx_img_v);
        fails++;
    }
    vk_test_env_destroy(&env_nv);
    bs_os_unsetenv("MTLF_FAKE_NV");
    bs_os_unsetenv("BLACKSMITH_WIN_GPU_TEMPER");
    bs_mem_host_free(NULL, blob);

    if (fails == 0) {
        printf("[PASS] R18n_DYN_VK_EXTS: vk.xml dynamic extension registry + live feature parity + fake_nv toggle verified!\n");
    }
    return fails;
}

static int test_r18o_scaled_vtx_fmt_contract_gpu(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, RG_UMA_POOL_BYTES)) { vk_test_env_destroy(&env); return 1; }

    /* (A) VK_ASK_FMT_PROPS must advertise VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT (0x40) for all 12 R8/R16
     * USCALED/SSCALED formats and previously omitted pull formats, while keeping sRGB (43) clear. */
    static const uint32_t kScaledFmts[16] = {
        11u, 12u, 18u, 19u, 25u, 26u, 72u, 73u, 79u, 80u, 86u, 87u,
        39u, 40u, 59u, 94u,
    };
    int fails = 0;
    for (uint32_t i = 0u; i < 16u; i++) {
        vk_ask_pkt_t ask;
        vk_ans_fmt_props_pkt_t ans;
        bs_mem_zero(env.mem, &ask, sizeof(ask));
        bs_mem_zero(env.mem, &ans, sizeof(ans));
        ask.qid = 10u + i; ask.query_type = VK_ASK_FMT_PROPS; ask.arg0 = kScaledFmts[i];
        uint32_t olen = 0u;
        int rc = env.vk->exec_op(env.vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                                 &ans, (uint32_t)sizeof(ans), &olen);
        if (rc != BS_FORGE_OK || olen < (uint32_t)sizeof(ans) ||
            (ans.buffer & 0x40ull) == 0ull || ans.linear != 0ull || ans.optimal != 0ull) {
            fprintf(stderr, "[FAIL] R18o_SCALED_VTX_FMT_PROPS(fmt=%u): rc=%d lin=0x%llx opt=0x%llx buf=0x%llx\n",
                    kScaledFmts[i], rc, (unsigned long long)ans.linear,
                    (unsigned long long)ans.optimal, (unsigned long long)ans.buffer);
            fails++;
        }
    }
    {
        vk_ask_pkt_t ask;
        vk_ans_fmt_props_pkt_t ans;
        bs_mem_zero(env.mem, &ask, sizeof(ask));
        bs_mem_zero(env.mem, &ans, sizeof(ans));
        ask.qid = 99u; ask.query_type = VK_ASK_FMT_PROPS; ask.arg0 = 43u; /* VK_FORMAT_R8G8B8A8_SRGB */
        uint32_t olen = 0u;
        int rc = env.vk->exec_op(env.vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                                 &ans, (uint32_t)sizeof(ans), &olen);
        if (rc != BS_FORGE_OK || (ans.buffer & 0x40ull) != 0ull) {
            fprintf(stderr, "[FAIL] R18o_SRGB_NO_VTX_BIT: rc=%d buf=0x%llx\n", rc, (unsigned long long)ans.buffer);
            fails++;
        }
    }

    /* (B) End-to-end "vk.v1" GPU draw with VK_FORMAT_R16G16_SSCALED (80, L4D2 trigger):
     * int16_t {-1, 1} decodes to (-1.0, +1.0, 0.0, 1.0) -> green (0,255,0) over blue clear (0,0,255). */
    vk_test_create_img(&env, 985u, 16u, 16u, 37u, RG_RT_USAGE);
    vk_test_create_buf(&env, 1u, 986u, 64u);
    int16_t *vbp = (int16_t *)env.vk->map_buffer_uma(env.vk->ctx, 986u, NULL);
    if (vbp) {
        for (uint32_t v = 0u; v < 3u; v++) { vbp[v * 2u + 0u] = -1; vbp[v * 2u + 1u] = 1; }
    }
    rg_spv_b_t vs, fs;
    rg_spv_init(&vs, 64u);
    RG_SPV(&vs, 17u, 1u); RG_SPV(&vs, 14u, 0u, 1u);
    RG_SPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u, 13u);
    RG_SPV(&vs, 71u, 10u, 11u, 42u); RG_SPV(&vs, 71u, 11u, 30u, 0u);
    RG_SPV(&vs, 71u, 12u, 11u, 0u);  RG_SPV(&vs, 71u, 13u, 30u, 0u); RG_SPV(&vs, 71u, 13u, 14u);
    RG_SPV(&vs, 19u, 2u); RG_SPV(&vs, 33u, 3u, 2u);
    RG_SPV(&vs, 20u, 5u); RG_SPV(&vs, 21u, 6u, 32u, 1u); RG_SPV(&vs, 22u, 7u, 32u); RG_SPV(&vs, 23u, 8u, 7u, 4u);
    RG_SPV(&vs, 32u, 14u, 1u, 6u); RG_SPV(&vs, 32u, 15u, 1u, 8u); RG_SPV(&vs, 32u, 16u, 3u, 8u);
    RG_SPV(&vs, 43u, 6u, 21u, 1u); RG_SPV(&vs, 43u, 6u, 22u, 2u);
    RG_SPV(&vs, 43u, 7u, 23u, 0xBF800000u); RG_SPV(&vs, 43u, 7u, 24u, 0x40400000u);
    RG_SPV(&vs, 43u, 7u, 25u, 0u); RG_SPV(&vs, 43u, 7u, 26u, 0x3F800000u);
    RG_SPV(&vs, 59u, 14u, 10u, 1u); RG_SPV(&vs, 59u, 15u, 11u, 1u);
    RG_SPV(&vs, 59u, 16u, 12u, 3u); RG_SPV(&vs, 59u, 16u, 13u, 3u);
    RG_SPV(&vs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&vs, 248u, 30u);
    RG_SPV(&vs, 61u, 6u, 31u, 10u);
    RG_SPV(&vs, 170u, 5u, 32u, 31u, 21u); RG_SPV(&vs, 170u, 5u, 33u, 31u, 22u);
    RG_SPV(&vs, 169u, 7u, 34u, 32u, 24u, 23u); RG_SPV(&vs, 169u, 7u, 35u, 33u, 24u, 23u);
    RG_SPV(&vs, 80u, 8u, 36u, 34u, 35u, 25u, 26u); RG_SPV(&vs, 62u, 12u, 36u);
    RG_SPV(&vs, 61u, 8u, 37u, 11u); RG_SPV(&vs, 62u, 13u, 37u);
    RG_SPV0(&vs, 253u); RG_SPV0(&vs, 56u);

    rg_spv_init(&fs, 24u);
    RG_SPV(&fs, 17u, 1u); RG_SPV(&fs, 14u, 0u, 1u);
    RG_SPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u); RG_SPV(&fs, 16u, 4u, 7u);
    RG_SPV(&fs, 71u, 10u, 30u, 0u); RG_SPV(&fs, 71u, 10u, 14u); RG_SPV(&fs, 71u, 11u, 30u, 0u);
    RG_SPV(&fs, 19u, 2u); RG_SPV(&fs, 33u, 3u, 2u); RG_SPV(&fs, 22u, 6u, 32u); RG_SPV(&fs, 23u, 7u, 6u, 4u);
    RG_SPV(&fs, 32u, 8u, 1u, 7u); RG_SPV(&fs, 32u, 9u, 3u, 7u);
    RG_SPV(&fs, 59u, 8u, 10u, 1u); RG_SPV(&fs, 59u, 9u, 11u, 3u);
    RG_SPV(&fs, 54u, 2u, 4u, 0u, 3u); RG_SPV(&fs, 248u, 12u);
    RG_SPV(&fs, 61u, 7u, 13u, 10u); RG_SPV(&fs, 62u, 11u, 13u);
    RG_SPV0(&fs, 253u); RG_SPV0(&fs, 56u);

    vk_test_upload_shader(&env, 1u, vs.w, vs.n);
    vk_test_upload_shader(&env, 2u, fs.w, fs.n);
    vk_wire_gfx_pipe_desc_t pd;
    bs_mem_zero(env.mem, &pd, sizeof(pd));
    pd.vgpso_id = 1u; pd.vs_mod_id = 1u; pd.fs_mod_id = 2u;
    pd.topology = 3u; pd.sample_count = 1u; pd.dyn_state_mask = 3u;
    pd.has_vp = 1u; pd.vp_w = 16.0f; pd.vp_h = 16.0f; pd.vp_max_z = 1.0f;
    pd.has_sc = 1u; pd.sc_w = 16u; pd.sc_h = 16u;
    pd.has_dyn_ren = 1u; pd.dyn_color_count = 1u; pd.dyn_color_formats[0] = 37u;
    pd.has_blend = 1u; pd.blend_att_count = 1u; pd.blend_atts[0].color_write_mask = 0xFu;
    pd.vtx_bind_count = 1u;
    pd.vtx_binds[0].binding = 0u; pd.vtx_binds[0].stride = 4u; pd.vtx_binds[0].input_rate = 0u;
    pd.vtx_attr_count = 1u;
    pd.vtx_attrs[0].location = 0u; pd.vtx_attrs[0].binding = 0u;
    pd.vtx_attrs[0].vk_format = 80u; /* VK_FORMAT_R16G16_SSCALED */ pd.vtx_attrs[0].offset = 0u;
    vk_test_create_gfx_pso_desc(&env, &pd);
    vk_test_flush_pipelines(&env);

    uint8_t cbuf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, env.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cmd_bind_vb_t bvb;
    bs_mem_zero(env.mem, &bvb, sizeof(bvb));
    bvb.h.op = VK_CMD_BIND_VB; bvb.h.size = (uint16_t)sizeof(bvb);
    bvb.slot = 986u; bvb.gen = 1u; bvb.binding = 0u;
    vk_cb_emit(&cb, &bvb, (uint32_t)sizeof(bvb));
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 985u, 37u, 16u, 16u, blue);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, 16u, 16u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(&env, 1u);

    uint8_t px[4] = { 0 };
    int draw_ok = vk_test_read_pixel(&env, 985u, 16u, 16u, 8u, 8u, px) &&
                  px[0] < 15u && px[1] > 240u && px[2] < 15u;
    vk_test_env_destroy(&env);
    if (!draw_ok) {
        fprintf(stderr, "[FAIL] R18o_R16G16_SSCALED_DRAW_GPU: px=(%u,%u,%u) exp=(0,255,0)\n", px[0], px[1], px[2]);
        fails++;
    } else if (fails == 0) {
        printf("[PASS] R18o_SCALED_VTX_FMT_CONTRACT_GPU: 16/16 fmt_props + sRGB-safe + R16G16_SSCALED draw=(%u,%u,%u)\n",
               px[0], px[1], px[2]);
    }
    return fails;
}
static int test_r18p_nibbler_silent_fallback_gate_gpu(void) {
    vk_test_env_t env; if (!vk_test_env_boot(&env, 256u * 1024u)) { vk_test_env_destroy(&env); return 1; }
    env.allow_contract_faults = 1; env.allow_empty_passes = 1; vk_query_ctrl_pkt_t qc; bs_mem_zero(env.mem, &qc, sizeof(qc)); qc.op = VK_QUERY_CTRL_CREATE; qc.qp_id = 1u; qc.count = 9000u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_QUERY_CTRL, &qc, (uint32_t)sizeof(qc), NULL, 0u, NULL); bs_nibbler_flush(env.nib);
    uint32_t hf0 = __atomic_load_n(&env.nib_hard_faults, __ATOMIC_ACQUIRE);
    qc.op = VK_QUERY_CTRL_DESTROY; env.vk->exec_op(env.vk->ctx, VK_KIND_QUERY_CTRL, &qc, (uint32_t)sizeof(qc), NULL, 0u, NULL);
    uint8_t raw[256]; vk_cb_t cb; vk_cb_init(&cb, env.mem, raw, (uint32_t)sizeof(raw));
    vk_cmd_draw_indirect_count_t ic = { { VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT, (uint16_t)sizeof(ic) }, 0u, 0u, 0u, 0u, 0u, 0u, 2000000u, 12u };
    vk_cb_begin_dyn(&cb, 16u, 16u, 0u, 0u, 0u, NULL); vk_cb_emit(&cb, &ic, (uint32_t)sizeof(ic)); vk_cb_end_rp(&cb);
    env.vk->exec_cmdbuf(env.vk->ctx, NULL, cb.buf, cb.len); bs_nibbler_flush(env.nib);
    uint32_t hf = __atomic_load_n(&env.nib_hard_faults, __ATOMIC_ACQUIRE); char reason[48];
    bs_mem_copy(env.mem, reason, sizeof(reason), env.nib_first_reason, sizeof(reason)); vk_test_env_destroy(&env);
    int ok = (hf0 == 0u && hf >= 1u && strcmp(reason, "ind_scratch_overflow") == 0);
    if (!ok) fprintf(stderr, "[FAIL] R18p_NIBBLER_SILENT_FALLBACK_GATE_GPU: hf0=%u hf=%u reason=%s\n", hf0, hf, reason[0] ? reason : "<none>");
    else printf("[PASS] R18p_NIBBLER_SILENT_FALLBACK_GATE_GPU: 9000-occ hf0=0, live fallback tripped (%u, %s)\n", hf, reason);
    return ok ? 0 : 1;
}

int main(void) {
    int fails = test_r18_confirmed_subsys_vk_bugs_gpu();
    fails += test_r18g_neg_vp_elided_copy_state_gpu();
    fails += test_r18h_ir_cache_epoch_ring_disk_gpu();
    fails += test_vk_wire_oob_slot_guards_gpu();
    fails += test_r18j_ds_feedback_and_point_bias_gpu();
    fails += test_r18k_nibbler_invariant_taps_gpu();
    fails += test_r18l_f8_pass_probe_and_copy_log_gpu();
    fails += test_r18m_per_ds_bindless_isolation_gpu();
    fails += test_r18n_dynamic_vk_ext_advertisement_gpu();
    fails += test_r18o_scaled_vtx_fmt_contract_gpu();
    fails += test_r18p_nibbler_silent_fallback_gate_gpu();
    if (fails == 0) printf("TEST_VK_PIPELINE_CONTRACTS_GPU: ALL PASSED\n");
    else fprintf(stderr, "TEST_VK_PIPELINE_CONTRACTS_GPU: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
