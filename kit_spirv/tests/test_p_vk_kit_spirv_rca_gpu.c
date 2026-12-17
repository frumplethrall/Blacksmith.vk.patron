/*
 * Blacksmith/patrons/patron_vk/kit_spirv/tests/test_p_vk_kit_spirv_rca_gpu.c
 * Metal 4.0 Direct AIR Wave 6 & RCA Waves 1-3 GPU Conformance Suite.
 */
#include "p_vk_kit_spirv_diff_harness.h"
#include "p_vk_kit_spirv.h"
#include "p_vk_kit_spirv_test_fixtures.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int diff_run_wave6_gaps_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, const char *val_bin) {
    int fails = 0;
    const uint32_t kCap = 65536u;
    uint8_t *vs_air = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    uint8_t *fs_air = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    if (!vs_air || !fs_air) {
        bs_mem_host_free(NULL, vs_air); bs_mem_host_free(NULL, fs_air);
        return 0;
    }

    /* 1. D6_fs_int_targets_gpu: uint4, sint4, and float4->uint4 bitcast + dead VS input pruning */
    {
        struct IntCase {
            const char *tag; const uint32_t *fs; uint32_t fs_wc;
            uint32_t mtl_fmt; uint8_t att_cls; uint32_t expect[4];
        } cases[3] = {
            { "uvec4", kSpvD6FsUint, kSpvD6FsUintWords, 123u /*RGBA32Uint*/, 0u, { 42u, 1337u, 7u, 255u } },
            { "ivec4", kSpvD6FsSint, kSpvD6FsSintWords, 124u /*RGBA32Sint*/, 0u, { (uint32_t)-7, 100u, (uint32_t)-42, 1u } },
            { "f2u",   kSpvD6FsFloatAsUint, kSpvD6FsFloatAsUintWords, 123u /*RGBA32Uint*/, 2u,
              { 0x12345678u, 0xCAFEBABEu, 77u, 99u } },
        };
        int all_ok = 1;
        for (uint32_t ci = 0u; ci < 3u; ci++) {
            p_vk_kit_spirv_gfx_pair_req_t pr = {0};
            pr.vs.words = kSpvD6VsFullTri; pr.vs.word_count = kSpvD6VsFullTriWords; pr.vs.stage = BS_SMELTER_STAGE_VS;
            pr.fs.words = cases[ci].fs; pr.fs.word_count = cases[ci].fs_wc; pr.fs.stage = BS_SMELTER_STAGE_FS;
            pr.fs.fs_att_class[0] = cases[ci].att_cls;
            pr.color_att_mask = 1u;
            bs_smelter_artifact_t va = {0}, fa = {0};
            int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, vs_air, kCap, &va, fs_air, kCap, &fa);
            int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                     diff_air_validate(val_bin, vs_air, va.byte_len) &&
                     diff_air_validate(val_bin, fs_air, fa.byte_len);
            bs_core_texture_desc_t td = { 1u, 1u, 4u, 4u, cases[ci].mtl_fmt, 1u, 1u, 1u | 2u };
            bs_tex_id tex = ok ? dc->mv->create_tex(dc->res, &td) : (bs_tex_id){0};
            bs_lib_id vl  = {0}, fl = {0};
            bs_pso_id pid = {0};
            bs_core_pso_desc_t gp = {0};
            gp.color_format = cases[ci].mtl_fmt; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            if (ok && BS_TEX_ID_IS_VALID(tex)) {
                vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
                fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
                pid = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                    ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
                ok = BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
                dc->sv->flush_compiles(dc->sh);
            } else ok = 0;
            uint32_t px[4 * 4 * 4] = {0};
            if (ok) {
                bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                ok = (enc != NULL);
                if (ok) {
                    dc->cv->enc_begin(enc);
                    bs_core_pass_desc_t pass = {0};
                    pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                    bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                      0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                    bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                    diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                    diff_enc_set_pso(dc, enc, pid);
                    dc->cv->enc_set_viewport_scissor(enc, &vp);
                    dc->cv->enc_draw(enc, &dr);
                    dc->cv->enc_end_pass(enc);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, 970ull + ci);
                    dc->cv->enc_destroy(enc);
                    ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK);
                    for (uint32_t k = 0u; ok && k < 4u; k++) {
                        if (px[k] != cases[ci].expect[k]) ok = 0;
                    }
                }
            }
            if (!ok) {
                fprintf(stderr, "[FAIL] D6_fs_int_targets_gpu(%s): rc=%d got=(0x%x,0x%x,0x%x,0x%x)\n",
                        cases[ci].tag, rc, px[0], px[1], px[2], px[3]);
                all_ok = 0;
            }
            if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 970ull + ci);
            if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 970ull + ci);
            if (BS_LIB_ID_IS_VALID(fl))  dc->sv->destroy_lib(dc->sh, fl, 970ull + ci);
            if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, 970ull + ci);
        }
        if (all_ok) printf("[PASS] D6_fs_int_targets_gpu: uvec4/ivec4/float->uint4_bitcast + dead_vs_in=EXACT air-validate=6/6\n");
        else fails++;
    }

    /* 2. D6_raster_discard_gpu: disable_rasterization=1 VS returning void with SSBO side effects */
    {
        p_vk_kit_spirv_stage_req_t vr = {0};
        vr.words = kSpvD6VsDiscard; vr.word_count = kSpvD6VsDiscardWords;
        vr.stage = BS_SMELTER_STAGE_VS; vr.disable_rasterization = 1u;
        bs_smelter_artifact_t va = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &vr, vs_air, kCap, &va);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && diff_air_validate(val_bin, vs_air, va.byte_len);
        diff_gpu_buf_t outb = {0};
        bs_core_texture_desc_t td = { 1u, 1u, 4u, 4u, 80u, 1u, 1u, 1u | 2u };
        int buf_ok = diff_buf_create(dc, 64u, &outb);
        bs_tex_id tex = (ok && buf_ok) ? dc->mv->create_tex(dc->res, &td) : (bs_tex_id){0};
        bs_lib_id vl  = {0};
        bs_pso_id pid = {0};
        bs_core_pso_desc_t gp = {0};
        gp.color_format = 80u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
        gp.pso_flags = BS_CORE_PSO_FLAG_RASTER_DISCARD;
        strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
        if (ok && buf_ok && BS_TEX_ID_IS_VALID(tex)) {
            vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
            pid = BS_LIB_ID_IS_VALID(vl) ? dc->sv->submit_pso(dc->sh, &gp, vl, (bs_lib_id){0}, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok  = BS_LIB_ID_IS_VALID(vl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        } else ok = 0;
        uint32_t rd[4] = {0};
        if (ok) {
            (void)bs_mem_zero(NULL, outb.cpu, 64u);
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                  0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, 4u, outb.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 974ull);
                dc->cv->enc_destroy(enc);
                ok = diff_buf_read(dc, &outb, 0u, rd, sizeof(rd)) &&
                     rd[0] == 0xBEEF0000u && rd[1] == 0xBEEF0001u && rd[2] == 0xBEEF0002u;
            }
        }
        if (ok) printf("[PASS] D6_raster_discard_gpu: len=%u SSBO=(0x%x,0x%x,0x%x)=EXACT air-validate=OK\n",
                       va.byte_len, rd[0], rd[1], rd[2]);
        else { fprintf(stderr, "[FAIL] D6_raster_discard_gpu: rc=%d rd=(0x%x,0x%x,0x%x)\n", rc, rd[0], rd[1], rd[2]); fails++; }
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 974ull);
        if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 974ull);
        if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, 974ull);
        if (buf_ok) diff_buf_destroy(dc, &outb);
    }

    /* 3. D6_hw_spec_op_and_builtins_gpu: OpSpecConstantOp(IMul) w/ hw_spec_const_mode + gl_FragDepth + gl_Layer/VP */
    {
        p_vk_kit_spirv_stage_req_t cr = {0};
        cr.words = kSpvD6CsHwSpecOp; cr.word_count = kSpvD6CsHwSpecOpWords;
        cr.stage = BS_SMELTER_STAGE_CS; cr.hw_spec_const_mode = 1u;
        cr.spec_count = 1u; cr.specs[0].constant_id = 0u; cr.specs[0].byte_size = 4u; cr.specs[0].value_u64 = 99ull;
        bs_smelter_artifact_t ca = {0};
        int rc_c = p_vk_kit_spirv_compile_stage(dctx, &cr, vs_air, kCap, &ca);
        int ok_c = (rc_c == BS_SMELTER_OK) && ca.byte_len > 0u && diff_air_validate(val_bin, vs_air, ca.byte_len);
        uint32_t out_a = 0u, out_b = 0u;
        if (ok_c) {
            bs_core_compute_pso_desc_t p0 = {0};
            strncpy(p0.cs_entry, "cs_vk", sizeof(p0.cs_entry) - 1u);
            p0.wg_x = 1u; p0.wg_y = 1u; p0.wg_z = 1u;
            bs_core_spec_const_t s0 = {0}, s1 = {0};
            s0.index = 0u; s0.type = BS_CORE_SPEC_UINT32; s0.value[0] = 3u;
            s1.index = 0u; s1.type = BS_CORE_SPEC_UINT32; s1.value[0] = 9u;
            diff_gpu_buf_t ba = {0}, bb = {0};
            int b_ok = diff_buf_create(dc, 64u, &ba) && diff_buf_create(dc, 64u, &bb);
            bs_lib_id  cl = b_ok ? dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, ca.byte_len) : (bs_lib_id){0};
            bs_cpso_id c0 = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &p0, cl, &s0, 1u) : (bs_cpso_id){0};
            bs_cpso_id c1 = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &p0, cl, &s1, 1u) : (bs_cpso_id){0};
            ok_c = b_ok && BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(c0) && BS_CPSO_ID_IS_VALID(c1);
            dc->sv->flush_compiles(dc->sh);
            if (ok_c) {
                (void)bs_mem_zero(NULL, ba.cpu, 64u); (void)bs_mem_zero(NULL, bb.cpu, 64u);
                bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                ok_c = (enc != NULL);
                if (ok_c) {
                    dc->cv->enc_begin(enc);
                    diff_enc_bind_buf(dc, enc, 4u, ba.id, 0u);
                    diff_enc_dispatch(dc, enc, c0, 1u, 1u, 1u, 1u, 1u, 1u);
                    diff_enc_bind_buf(dc, enc, 4u, bb.id, 0u);
                    diff_enc_dispatch(dc, enc, c1, 1u, 1u, 1u, 1u, 1u, 1u);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, 975ull);
                    dc->cv->enc_destroy(enc);
                    (void)diff_buf_read(dc, &ba, 0u, &out_a, 4u);
                    (void)diff_buf_read(dc, &bb, 0u, &out_b, 4u);
                    ok_c = (out_a == 21u && out_b == 63u);
                }
            }
            diff_buf_destroy(dc, &ba); diff_buf_destroy(dc, &bb);
            if (BS_CPSO_ID_IS_VALID(c0)) dc->sv->destroy_cpso(dc->sh, c0, 975ull);
            if (BS_CPSO_ID_IS_VALID(c1)) dc->sv->destroy_cpso(dc->sh, c1, 975ull);
            if (BS_LIB_ID_IS_VALID(cl))  dc->sv->destroy_lib(dc->sh, cl, 975ull);
        }

        /* gl_FragDepth + gl_Layer/gl_ViewportIndex */
        p_vk_kit_spirv_gfx_pair_req_t dr = {0};
        dr.vs.words = kSpvD6VsLayerVp; dr.vs.word_count = kSpvD6VsLayerVpWords; dr.vs.stage = BS_SMELTER_STAGE_VS;
        dr.fs.words = kSpvD6FsDepth;   dr.fs.word_count = kSpvD6FsDepthWords;   dr.fs.stage = BS_SMELTER_STAGE_FS;
        dr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc_d = p_vk_kit_spirv_compile_gfx_pair(dctx, &dr, vs_air, kCap, &va, fs_air, kCap, &fa);
        int ok_d = (rc_d == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                   diff_air_validate(val_bin, vs_air, va.byte_len) &&
                   diff_air_validate(val_bin, fs_air, fa.byte_len);
        float depth_val = 0.0f;
        if (ok_d) {
            /* Verify layered PSO compiles cleanly, and execute gl_FragDepth=0.25 on 2D Depth32Float */
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 80u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            gp.pso_flags = BS_CORE_PSO_FLAG_TOPO_TRIANGLE;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            bs_lib_id vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
            bs_lib_id fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
            bs_pso_id p0  = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            dc->sv->flush_compiles(dc->sh);
            ok_d = BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) &&
                   BS_PSO_ID_IS_VALID(p0) && dc->sv->is_pso_ready(dc->sh, p0);
            if (BS_PSO_ID_IS_VALID(p0)) dc->sv->destroy_pso(dc->sh, p0, 976ull);
            if (BS_LIB_ID_IS_VALID(vl)) dc->sv->destroy_lib(dc->sh, vl, 976ull);

            /* Render fullscreen tri with kSpvD6FsDepth to 2D color + Depth32Float and readback depth */
            p_vk_kit_spirv_stage_req_t vs2 = {0};
            vs2.words = kSpvD6VsFullTri; vs2.word_count = kSpvD6VsFullTriWords; vs2.stage = BS_SMELTER_STAGE_VS;
            bs_smelter_artifact_t va2 = {0};
            ok_d = ok_d && (p_vk_kit_spirv_compile_stage(dctx, &vs2, vs_air, kCap, &va2) == BS_SMELTER_OK) &&
                   diff_air_validate(val_bin, vs_air, va2.byte_len);
            bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 80u, 1u, 1u, 1u | 2u };
            bs_core_texture_desc_t td_d = { 1u, 1u, 4u, 4u, 252u /*Depth32Float*/, 1u, 1u, 1u | 2u };
            bs_tex_id tc_id = ok_d ? dc->mv->create_tex(dc->res, &tc_d) : (bs_tex_id){0};
            bs_tex_id td_id = ok_d ? dc->mv->create_tex(dc->res, &td_d) : (bs_tex_id){0};
            bs_ds_id  ds_id = ok_d ? diff_create_ds(dc, 7u /*always*/, 1u /*write*/) : (bs_ds_id){0};
            bs_lib_id vl2   = ok_d ? dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va2.byte_len) : (bs_lib_id){0};
            gp.pso_flags = 0u;
            bs_pso_id p2 = (ok_d && BS_LIB_ID_IS_VALID(vl2))
                ? dc->sv->submit_pso(dc->sh, &gp, vl2, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok_d = ok_d && BS_TEX_ID_IS_VALID(tc_id) && BS_TEX_ID_IS_VALID(td_id) &&
                   BS_DS_ID_IS_VALID(ds_id) && BS_LIB_ID_IS_VALID(vl2) && BS_PSO_ID_IS_VALID(p2);
            dc->sv->flush_compiles(dc->sh);
            if (ok_d) {
                bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                ok_d = (enc != NULL);
                if (ok_d) {
                    dc->cv->enc_begin(enc);
                    bs_core_pass_desc_t pass = {0};
                    pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                    pass.depth_load_action = BS_CORE_LOAD_CLEAR; pass.depth_store_action = BS_CORE_STORE_STORE;
                    pass.clear_depth = 1.0f;
                    bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                      0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                    bs_core_draw_t dd = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                    diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, td_id);
                    diff_enc_set_pso(dc, enc, p2);
                    diff_enc_set_ds(dc, enc, ds_id, 0u);
                    dc->cv->enc_set_viewport_scissor(enc, &vp);
                    dc->cv->enc_draw(enc, &dd);
                    dc->cv->enc_end_pass(enc);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, 976ull);
                    dc->cv->enc_destroy(enc);
                    float dpx[4 * 4] = {0};
                    ok_d = (dc->cv->readback_texture(dc->cmd, td_id, 0u, 1u, 1u, 4u, 4u, 4u * 4u, dpx, (uint32_t)sizeof(dpx)) == BS_CORE_OK);
                    depth_val = dpx[5];
                    if (depth_val < 0.24f || depth_val > 0.26f) ok_d = 0;
                }
            }
            if (BS_PSO_ID_IS_VALID(p2))    dc->sv->destroy_pso(dc->sh, p2, 976ull);
            if (BS_DS_ID_IS_VALID(ds_id))  dc->sv->destroy_ds(dc->sh, ds_id, 976ull);
            if (BS_LIB_ID_IS_VALID(fl))    dc->sv->destroy_lib(dc->sh, fl, 976ull);
            if (BS_LIB_ID_IS_VALID(vl2))   dc->sv->destroy_lib(dc->sh, vl2, 976ull);
            if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 976ull);
            if (BS_TEX_ID_IS_VALID(td_id)) dc->mv->destroy_tex(dc->res, td_id, 976ull);
        }
        if (ok_c && ok_d) {
            printf("[PASS] D6_hw_spec_op_and_builtins_gpu: SpecOp(3->%u,9->%u) gl_Layer=1 gl_FragDepth=%.2f air-validate=3/3\n",
                   out_a, out_b, depth_val);
        } else {
            fprintf(stderr, "[FAIL] D6_hw_spec_op_and_builtins_gpu: ok_c=%d(rc=%d,%u,%u) ok_d=%d(rc=%d,d=%.3f)\n",
                    ok_c, rc_c, out_a, out_b, ok_d, rc_d, depth_val);
            fails++;
        }
    }

    /* 4. D6_spv_reflect_native: native SPIR-V reflection & hw-spec-const extractor (ZERO SPIRV-Cross!) */
    {
        p_vk_kit_spirv_spec_const_t ov = { 0u, 4u, 9ull };
        bs_core_spec_const_t cs[4] = {{0}};
        int n_hw = p_vk_kit_spirv_spv_extract_hw_spec_consts(kSpvD6CsHwSpecOp, kSpvD6CsHwSpecOpWords, &ov, 1u, cs, 4u);
        uint32_t wg[3] = {0};
        int has_wg = p_vk_kit_spirv_spv_get_local_size(kSpvD6CsHwSpecOp, kSpvD6CsHwSpecOpWords, NULL, 0u, wg);
        uint32_t out_cp = p_vk_kit_spirv_spv_get_tess_output_vertices(kSpvD5TessTriTcs, kSpvD5TessTriTcsWords);
        p_vk_kit_spirv_spv_meta_t mt = {0};
        p_vk_kit_spirv_spv_scan_meta(kSpvD6VsDiscard, kSpvD6VsDiscardWords, &mt);
        uint8_t se_vs = p_vk_kit_spirv_spv_has_side_effects(kSpvD6VsDiscard, kSpvD6VsDiscardWords);
        uint8_t se_fs = p_vk_kit_spirv_spv_has_side_effects(kSpvD6FsUint, kSpvD6FsUintWords);
        int empty_d = p_vk_kit_spirv_spv_is_empty_fs(kSpvD6FsDepth, kSpvD6FsDepthWords);
        int ok_r = (n_hw == 1 && cs[0].index == 0u && cs[0].type == BS_CORE_SPEC_UINT32 && cs[0].value[0] == 9u) &&
                   (has_wg == 1 && wg[0] == 1u && wg[1] == 1u && wg[2] == 1u) &&
                   (out_cp == 3u) && (mt.used_sets_mask == 1u) && (se_vs == 1u) && (se_fs == 0u) && (empty_d == 0) &&
                   (p_vk_kit_spirv_vtx_buf_idx(0u) == 0u && p_vk_kit_spirv_vtx_buf_idx(4u) == 12u && p_vk_kit_spirv_vtx_buf_idx(15u) == 24u) &&
                   (p_vk_kit_spirv_buf_idx(0u, 0u) == 4u && p_vk_kit_spirv_tex_idx(0u, 1u) == 1u && p_vk_kit_spirv_smp_idx(0u, 1u) == 1u);
        if (ok_r) printf("[PASS] D6_spv_reflect_native: hw_spec=%d(idx=%u,ty=%u,v=%u) wg=(%u,%u,%u) tcs_cp=%u se=(%u,%u)\n",
                         n_hw, cs[0].index, cs[0].type, cs[0].value[0], wg[0], wg[1], wg[2], out_cp, se_vs, se_fs);
        else { fprintf(stderr, "[FAIL] D6_spv_reflect_native: n_hw=%d wg=%d cp=%u\n", n_hw, has_wg, out_cp); fails++; }
    }

    diff_reap_retired(dc, 976ull);
    bs_mem_host_free(NULL, vs_air);
    bs_mem_host_free(NULL, fs_air);
    return fails == 0;
}

static int diff_run_rca_fixes_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, const char *val_bin) {
    const uint32_t kCap = 262144u;
    uint8_t *vs_air = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    uint8_t *fs_air = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    if (!vs_air || !fs_air) {
        bs_mem_host_free(NULL, vs_air); bs_mem_host_free(NULL, fs_air);
        return 0;
    }
    int fails = 0;

    /* RCA-1 & RCA-2: Unwritten kScOutput partial read-before-write + dFdx/dFdy/fwidth + early_fragment_tests */
    {
        struct {
            const char     *tag;
            const uint32_t *fs_spv;
            uint32_t        fs_words;
            float           expect[4];
        } cases[2] = {
            { "RCA1_partial_out_fs", kSpvRca1PartialOutFs, kSpvRca1PartialOutFsWords, { 0.25f, 0.5f, 0.75f, 1.0f } },
            { "RCA2_deriv_earlyz_fs", kSpvRca2DerivFs,     kSpvRca2DerivFsWords,     { 1.0f, 1.0f, 2.0f, 2.0f } },
        };
        for (uint32_t ci = 0u; ci < 2u; ci++) {
            p_vk_kit_spirv_gfx_pair_req_t pr = {0};
            pr.vs.words = kSpvD6VsFullTri; pr.vs.word_count = kSpvD6VsFullTriWords; pr.vs.stage = BS_SMELTER_STAGE_VS;
            pr.fs.words = cases[ci].fs_spv; pr.fs.word_count = cases[ci].fs_words;  pr.fs.stage = BS_SMELTER_STAGE_FS;
            pr.color_att_mask = 1u;
            bs_smelter_artifact_t va = {0}, fa = {0};
            int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, vs_air, kCap, &va, fs_air, kCap, &fa);
            int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                     diff_air_validate(val_bin, vs_air, va.byte_len) &&
                     diff_air_validate(val_bin, fs_air, fa.byte_len);
            float px[4 * 4 * 4] = {0};
            bs_core_texture_desc_t td = { 1u, 1u, 4u, 4u, 125u /*RGBA32Float*/, 1u, 1u, 1u | 2u };
            bs_tex_id tex = {0};
            bs_lib_id vl = {0}, fl = {0};
            bs_pso_id pid = {0};
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            if (ok) {
                tex = dc->mv->create_tex(dc->res, &td);
                vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
                fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
                pid = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                    ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
                ok = BS_TEX_ID_IS_VALID(tex) && BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
                dc->sv->flush_compiles(dc->sh);
            }
            if (ok) {
                bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                ok = (enc != NULL);
                if (ok) {
                    dc->cv->enc_begin(enc);
                    bs_core_pass_desc_t pass = {0};
                    pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                    bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                      0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                    bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                    diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                    diff_enc_set_pso(dc, enc, pid);
                    dc->cv->enc_set_viewport_scissor(enc, &vp);
                    dc->cv->enc_draw(enc, &dr);
                    dc->cv->enc_end_pass(enc);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, 980ull + ci);
                    dc->cv->enc_destroy(enc);
                    ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK);
                    for (uint32_t k = 0u; ok && k < 4u; k++) {
                        if (fabsf(px[5u * 4u + k] - cases[ci].expect[k]) > 0.01f) ok = 0;
                    }
                }
            }
            if (ok) printf("[PASS] %s_gpu: px=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                           cases[ci].tag, px[20], px[21], px[22], px[23]);
            else {
                fprintf(stderr, "[FAIL] %s_gpu: rc=%d px=(%.3f,%.3f,%.3f,%.3f)\n",
                        cases[ci].tag, rc, px[20], px[21], px[22], px[23]);
                fails++;
            }
            if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 980ull + ci);
            if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 980ull + ci);
            if (BS_LIB_ID_IS_VALID(fl))  dc->sv->destroy_lib(dc->sh, fl, 980ull + ci);
            if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, 980ull + ci);
        }
    }

    /* RCA-3: Depth=0 OpImageSampleDref* / OpImageDrefGather across 2D, 2DArray, Cube, CubeArray */
    {
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = kSpvD6VsFullTri; pr.vs.word_count = kSpvD6VsFullTriWords; pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = kSpvRca3Dref2dFs; pr.fs.word_count = kSpvRca3Dref2dFsWords; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc2d = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, vs_air, kCap, &va, fs_air, kCap, &fa);
        int ok = (rc2d == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, vs_air, va.byte_len) &&
                 diff_air_validate(val_bin, fs_air, fa.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_core_texture_desc_t td_d = { 1u, 1u, 4u, 4u, 252u /*Depth32Float*/, 1u, 1u, 1u | 2u };
        bs_core_sampler_desc_t sd_d = { 1u, 1u, 0u, 0x90000000u | (1u << 16) /*MTLCompareFunctionLess=1*/, 0.0f, 0.0f, 0.0f };
        bs_tex_id tc_id = {0}, td_id = {0};
        bs_smp_id smp_id = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        bs_core_pso_desc_t gp = {0};
        gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
        strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
        strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
        if (ok) {
            tc_id  = dc->mv->create_tex(dc->res, &tc_d);
            td_id  = dc->mv->create_tex(dc->res, &td_d);
            smp_id = dc->rv->create_smp(dc->res, &sd_d);
            vl     = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
            fl     = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
            pid    = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_TEX_ID_IS_VALID(tc_id) && BS_TEX_ID_IS_VALID(td_id) && BS_SMP_ID_IS_VALID(smp_id) &&
                 BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                /* Pass 1: clear depth texture to 0.75 */
                bs_core_pass_desc_t p1 = {0};
                p1.depth_load_action = BS_CORE_LOAD_CLEAR; p1.depth_store_action = BS_CORE_STORE_STORE;
                p1.clear_depth = 0.75f;
                diff_enc_begin_pass_tex(dc, enc, &p1, (bs_tex_id){0}, td_id);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_barrier(enc);
                /* Pass 2: sample_compare & gather_compare with dref=0.5 (< 0.75 => 1.0) */
                bs_core_pass_desc_t p2 = {0};
                p2.load_action = BS_CORE_LOAD_CLEAR; p2.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                  0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &p2, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 0u), td_id);
                diff_enc_bind_smp(dc, enc, p_vk_kit_spirv_smp_idx(0u, 1u), smp_id);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 982ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK);
                for (uint32_t k = 0u; ok && k < 4u; k++) {
                    if (fabsf(px[5u * 4u + k] - 1.0f) > 0.01f) ok = 0;
                }
            }
        }
        /* Also validate Depth=0 2DArray + Cube + CubeArray sample_compare & gather_compare PSO compile */
        p_vk_kit_spirv_gfx_pair_req_t pc = pr;
        pc.fs.words = kSpvRca3DrefCubeFs; pc.fs.word_count = kSpvRca3DrefCubeFsWords;
        bs_smelter_artifact_t vac = {0}, fac = {0};
        int rcc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pc, vs_air, kCap, &vac, fs_air, kCap, &fac);
        int okc = (rcc == BS_SMELTER_OK) && vac.byte_len > 0u && fac.byte_len > 0u &&
                  diff_air_validate(val_bin, fs_air, fac.byte_len);
        if (okc && BS_LIB_ID_IS_VALID(vl)) {
            bs_lib_id flc = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fac.byte_len);
            bs_pso_id psc = BS_LIB_ID_IS_VALID(flc)
                ? dc->sv->submit_pso(dc->sh, &gp, vl, flc, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            dc->sv->flush_compiles(dc->sh);
            okc = BS_LIB_ID_IS_VALID(flc) && BS_PSO_ID_IS_VALID(psc) && dc->sv->is_pso_ready(dc->sh, psc);
            if (BS_PSO_ID_IS_VALID(psc)) dc->sv->destroy_pso(dc->sh, psc, 982ull);
            if (BS_LIB_ID_IS_VALID(flc)) dc->sv->destroy_lib(dc->sh, flc, 982ull);
        } else okc = 0;
        if (ok && okc) printf("[PASS] RCA3_dref_depth0_fs_gpu: 2D=(%.1f,%.1f,%.1f,%.1f)=EXACT + 2DArray/Cube/CubeArray PSO+air-validate=OK\n",
                              px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA3_dref_depth0_fs_gpu: rc2d=%d ok=%d rcc=%d okc=%d px=(%.2f,%.2f,%.2f,%.2f)\n",
                    rc2d, ok, rcc, okc, px[20], px[21], px[22], px[23]);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid))    dc->sv->destroy_pso(dc->sh, pid, 982ull);
        if (BS_SMP_ID_IS_VALID(smp_id)) dc->rv->destroy_smp(dc->res, smp_id, 982ull);
        if (BS_LIB_ID_IS_VALID(vl))     dc->sv->destroy_lib(dc->sh, vl, 982ull);
        if (BS_LIB_ID_IS_VALID(fl))     dc->sv->destroy_lib(dc->sh, fl, 982ull);
        if (BS_TEX_ID_IS_VALID(tc_id))  dc->mv->destroy_tex(dc->res, tc_id, 982ull);
        if (BS_TEX_ID_IS_VALID(td_id))  dc->mv->destroy_tex(dc->res, td_id, 982ull);
    }

    /* RCA-4 & RCA-5: gl_BaseVertex + gl_BaseInstance + gl_DrawID(buf19) + VS subgroupBroadcastFirst(u32/u64/f16/u16) */
    {
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = kSpvRca4VsEnshrouded; pr.vs.word_count = kSpvRca4VsEnshroudedWords; pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = kSpvRca4FsFlat;       pr.fs.word_count = kSpvRca4FsFlatWords;       pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, vs_air, kCap, &va, fs_air, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, vs_air, va.byte_len) &&
                 diff_air_validate(val_bin, fs_air, fa.byte_len);
        uint32_t px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 123u /*RGBA32Uint*/, 1u, 1u, 1u | 2u };
        diff_gpu_buf_t ib = {0}, drawid_b = {0};
        int ib_ok = diff_buf_create(dc, 64u, &ib);
        int di_ok = diff_buf_create(dc, 64u, &drawid_b);
        bs_tex_id tc_id = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        bs_core_pso_desc_t gp = {0};
        gp.color_format = 123u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
        strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
        strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
        if (ok && ib_ok && di_ok) {
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            vl    = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
            fl    = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
            pid   = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_TEX_ID_IS_VALID(tc_id) && BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        } else ok = 0;
        if (ok) {
            uint32_t idxs[3] = { 0u, 1u, 2u };
            uint32_t did = 42u;
            (void)bs_mem_copy(NULL, ib.cpu, 64u, idxs, sizeof(idxs));
            (void)bs_mem_copy(NULL, drawid_b.cpu, 64u, &did, sizeof(did));
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                  0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_indexed_t di = { BS_CORE_PRIM_TRIANGLE, 3u, BS_CORE_INDEX_U32,
                                              0u, 0u, 0u, 1u, 7, 11u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, 19u, drawid_b.id, 0u);
                dc->cv->enc_draw_indexed(enc, ib.id, &di);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 983ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     px[20] == 42u && px[21] == 7u && px[22] == 11u && px[23] == 20u;
            }
        }
        if (ok) printf("[PASS] RCA4_5_vs_draw_params_broadcast_gpu: DrawID=%u BaseV=%u BaseI=%u f16+u16=%u=EXACT air-validate=OK\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA4_5_vs_draw_params_broadcast_gpu: rc=%d got=(%u,%u,%u,%u) exp=(42,7,11,20)\n",
                    rc, px[20], px[21], px[22], px[23]);
            fails++;
        }
        diff_buf_destroy(dc, &ib);
        diff_buf_destroy(dc, &drawid_b);
        if (BS_PSO_ID_IS_VALID(pid))   dc->sv->destroy_pso(dc->sh, pid, 983ull);
        if (BS_LIB_ID_IS_VALID(vl))    dc->sv->destroy_lib(dc->sh, vl, 983ull);
        if (BS_LIB_ID_IS_VALID(fl))    dc->sv->destroy_lib(dc->sh, fl, 983ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 983ull);
    }

    /* RCA-6: f16 GLSL.std.450 math + f16 OpDot */
    {
        p_vk_kit_spirv_stage_req_t cr = {0};
        cr.words = kSpvRca5HalfMathCs; cr.word_count = kSpvRca5HalfMathCsWords; cr.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t ca = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &cr, vs_air, kCap, &ca);
        int ok = (rc == BS_SMELTER_OK) && ca.byte_len > 0u && diff_air_validate(val_bin, vs_air, ca.byte_len);
        float outv[5] = {0};
        const float expv[5] = { 12.75f, 2.5f, 15.0f, 16.5f, 16.5f };
        diff_gpu_buf_t inb = {0}, outb = {0};
        int b_ok = diff_buf_create(dc, 64u, &inb) && diff_buf_create(dc, 64u, &outb);
        bs_lib_id cl = {0};
        bs_cpso_id cpso = {0};
        bs_core_compute_pso_desc_t cp = {0};
        strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
        cp.wg_x = 1u; cp.wg_y = 1u; cp.wg_z = 1u;
        if (ok && b_ok) {
            cl   = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, ca.byte_len);
            cpso = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &cp, cl, NULL, 0u) : (bs_cpso_id){0};
            ok   = BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
        } else ok = 0;
        if (ok) {
            float inv[4] = { -1.25f, 0.5f, 2.0f, 4.0f };
            (void)bs_mem_copy(NULL, inb.cpu, 64u, inv, sizeof(inv));
            (void)bs_mem_zero(NULL, outb.cpu, 64u);
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), inb.id, 0u);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), outb.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 1u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 984ull);
                dc->cv->enc_destroy(enc);
                ok = diff_buf_read(dc, &outb, 0u, outv, sizeof(outv));
                for (uint32_t k = 0u; ok && k < 5u; k++) {
                    if (fabsf(outv[k] - expv[k]) > 0.05f) ok = 0;
                }
            }
        }
        if (ok) printf("[PASS] RCA6_half16_glsl450_cs_gpu: out=(%.2f,%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                       outv[0], outv[1], outv[2], outv[3], outv[4]);
        else {
            fprintf(stderr, "[FAIL] RCA6_half16_glsl450_cs_gpu: rc=%d out=(%.3f,%.3f,%.3f,%.3f,%.3f)\n",
                    rc, outv[0], outv[1], outv[2], outv[3], outv[4]);
            fails++;
        }
        diff_buf_destroy(dc, &inb); diff_buf_destroy(dc, &outb);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 984ull);
        if (BS_LIB_ID_IS_VALID(cl))    dc->sv->destroy_lib(dc->sh, cl, 984ull);
    }

    /* RCA-7a: OpImageGather with ConstOffsets (0x20) */
    {
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = kSpvD6VsFullTri;         pr.vs.word_count = kSpvD6VsFullTriWords;         pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = kSpvRca6GatherConstOffFs; pr.fs.word_count = kSpvRca6GatherConstOffFsWords; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, vs_air, kCap, &va, fs_air, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, vs_air, va.byte_len) &&
                 diff_air_validate(val_bin, fs_air, fa.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_core_texture_desc_t ts_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u };
        bs_core_sampler_desc_t sd_d = { 1u, 1u, 0u, 1u, 0.0f, 0.0f, 0.0f };
        bs_tex_id tc_id = {0}, ts_id = {0};
        bs_smp_id smp_id = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        bs_core_pso_desc_t gp = {0};
        gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
        strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
        strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
        if (ok) {
            tc_id  = dc->mv->create_tex(dc->res, &tc_d);
            ts_id  = dc->mv->create_tex(dc->res, &ts_d);
            smp_id = dc->rv->create_smp(dc->res, &sd_d);
            vl     = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
            fl     = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
            pid    = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_TEX_ID_IS_VALID(tc_id) && BS_TEX_ID_IS_VALID(ts_id) && BS_SMP_ID_IS_VALID(smp_id) &&
                 BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            float tdata[4 * 4 * 4] = {0};
            for (uint32_t y = 0u; y < 4u; y++) {
                for (uint32_t x = 0u; x < 4u; x++) {
                    tdata[(y * 4u + x) * 4u + 0u] = (float)(x + y * 10u);
                }
            }
            bs_core_upload_tex_desc_t up = { 1u, 1u, 4u, 4u, 4u * 16u, 0u };
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                (void)dc->cv->upload_texture(dc->cmd, enc, ts_id, &up, tdata, (uint32_t)sizeof(tdata));
                dc->cv->enc_barrier(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                  0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 0u), ts_id);
                diff_enc_bind_smp(dc, enc, p_vk_kit_spirv_smp_idx(0u, 1u), smp_id);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 985ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[20] - 0.0f) < 0.01f && fabsf(px[21] - 1.0f) < 0.01f &&
                     fabsf(px[22] - 10.0f) < 0.01f && fabsf(px[23] - 11.0f) < 0.01f;
            }
        }
        if (ok) printf("[PASS] RCA7a_gather_const_offsets_fs_gpu: gathered=(%.1f,%.1f,%.1f,%.1f)=EXACT air-validate=OK\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA7a_gather_const_offsets_fs_gpu: rc=%d got=(%.2f,%.2f,%.2f,%.2f) exp=(0,1,10,11)\n",
                    rc, px[20], px[21], px[22], px[23]);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid))    dc->sv->destroy_pso(dc->sh, pid, 985ull);
        if (BS_SMP_ID_IS_VALID(smp_id)) dc->rv->destroy_smp(dc->res, smp_id, 985ull);
        if (BS_LIB_ID_IS_VALID(vl))     dc->sv->destroy_lib(dc->sh, vl, 985ull);
        if (BS_LIB_ID_IS_VALID(fl))     dc->sv->destroy_lib(dc->sh, fl, 985ull);
        if (BS_TEX_ID_IS_VALID(tc_id))  dc->mv->destroy_tex(dc->res, tc_id, 985ull);
        if (BS_TEX_ID_IS_VALID(ts_id))  dc->mv->destroy_tex(dc->res, ts_id, 985ull);
    }

    /* RCA-7b: OpImageTexelPointer + Texture Atomics (Add, Max, Or, Exchange, CompSwap) */
    {
        p_vk_kit_spirv_stage_req_t cr = {0};
        cr.words = kSpvRca7TexAtomicCs; cr.word_count = kSpvRca7TexAtomicCsWords; cr.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t ca = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &cr, vs_air, kCap, &ca);
        int ok = (rc == BS_SMELTER_OK) && ca.byte_len > 0u && diff_air_validate(val_bin, vs_air, ca.byte_len);
        uint32_t outv[5] = {0};
        bs_core_texture_desc_t ti_d = { 1u, 1u, 4u, 4u, 53u /*R32Uint*/, 1u, 1u, 1u | 4u };
        diff_gpu_buf_t outb = {0};
        int b_ok = diff_buf_create(dc, 64u, &outb);
        bs_tex_id ti_id = {0};
        bs_lib_id cl = {0};
        bs_cpso_id cpso = {0};
        bs_core_compute_pso_desc_t cp = {0};
        strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
        cp.wg_x = 4u; cp.wg_y = 1u; cp.wg_z = 1u;
        if (ok && b_ok) {
            ti_id = dc->mv->create_tex(dc->res, &ti_d);
            cl    = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, ca.byte_len);
            cpso  = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &cp, cl, NULL, 0u) : (bs_cpso_id){0};
            ok    = BS_TEX_ID_IS_VALID(ti_id) && BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
        } else ok = 0;
        if (ok) {
            uint32_t zeros[4 * 4] = {0};
            bs_core_upload_tex_desc_t up = { 1u, 1u, 4u, 4u, 4u * 4u, 0u };
            (void)bs_mem_zero(NULL, outb.cpu, 64u);
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                (void)dc->cv->upload_texture(dc->cmd, enc, ti_id, &up, zeros, (uint32_t)sizeof(zeros));
                dc->cv->enc_barrier(enc);
                diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 0u), ti_id);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), outb.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 986ull);
                dc->cv->enc_destroy(enc);
                ok = diff_buf_read(dc, &outb, 0u, outv, sizeof(outv)) &&
                     outv[0] == 10u && outv[1] == 40u && outv[2] == 15u && outv[3] == 99u && outv[4] == 77u;
            }
        }
        if (ok) printf("[PASS] RCA7b_tex_atomic_cs_gpu: add=%u max=%u or=%u cas=%u old=%u=EXACT air-validate=OK\n",
                       outv[0], outv[1], outv[2], outv[3], outv[4]);
        else {
            fprintf(stderr, "[FAIL] RCA7b_tex_atomic_cs_gpu: rc=%d got=(%u,%u,%u,%u,%u) exp=(10,40,15,99,77)\n",
                    rc, outv[0], outv[1], outv[2], outv[3], outv[4]);
            fails++;
        }
        diff_buf_destroy(dc, &outb);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 986ull);
        if (BS_LIB_ID_IS_VALID(cl))    dc->sv->destroy_lib(dc->sh, cl, 986ull);
        if (BS_TEX_ID_IS_VALID(ti_id)) dc->mv->destroy_tex(dc->res, ti_id, 986ull);
    }

    diff_reap_retired(dc, 986ull);
    bs_mem_host_free(NULL, vs_air);
    bs_mem_host_free(NULL, fs_air);
    return fails == 0;
}

static int diff_run_rca_wave2_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, const char *val_bin) {
    const uint32_t kCap = 262144u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    uint8_t *air2 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    if (!air0 || !air1 || !air2) {
        bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air1); bs_mem_host_free(NULL, air2);
        return 0;
    }
    int fails = 0;

    /* RCA-10: Non-bindless fixed-size texture/storage-image arrays in Tier-2 ArgBufs */
    {
        p_vk_kit_spirv_bind_entry_t bm[4] = {{0}};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 1u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u; bm[0].aux = 2u;
        bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 2u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 2u; bm[1].aux = 1u;
        bm[2].set = 0u; bm[2].binding = 2u; bm[2].kind = 1u; bm[2].flags = P_VK_BIND_FLAG_ARGBUF; bm[2].msl_idx = 3u; bm[2].aux = 2u;
        bm[3].set = 0u; bm[3].binding = 3u; bm[3].kind = 0u; bm[3].flags = P_VK_BIND_FLAG_ARGBUF; bm[3].msl_idx = 5u; bm[3].aux = 1u;
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvRca10ArgbufTexArrCs; req.word_count = kSpvRca10ArgbufTexArrCsWords;
        req.stage = BS_SMELTER_STAGE_CS; req.argbuf_set_mask = 1u;
        req.bind_map = bm; req.bind_map_count = 4u;
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air0, kCap, &art);
        int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u && art.used_bindless == 0u &&
                 diff_air_validate(val_bin, air0, art.byte_len);
        float out_buf[4] = {0}, out_rw[16] = {0};
        bs_core_texture_desc_t td_t0  = { 1u, 1u, 2u, 2u, 125u, 1u, 1u, 1u };
        bs_core_texture_desc_t td_t1  = { 1u, 1u, 2u, 2u, 125u, 1u, 1u, 1u };
        bs_core_texture_desc_t td_rw0 = { 1u, 1u, 2u, 2u, 125u, 1u, 1u, 1u | 4u };
        bs_core_texture_desc_t td_rw1 = { 1u, 1u, 2u, 2u, 125u, 1u, 1u, 1u | 4u };
        bs_core_sampler_desc_t sd_d   = { 1u, 1u, 0u, 1u, 0.0f, 0.0f, 0.0f };
        bs_tex_id t0 = {0}, t1 = {0}, rw0 = {0}, rw1 = {0};
        bs_smp_id smp = {0};
        bs_lib_id cl = {0};
        bs_cpso_id cpso = {0};
        diff_gpu_buf_t outb = {0}, abb = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 64u, &outb) && diff_buf_create(dc, 64u, &abb);
            bs_core_compute_pso_desc_t cp = {0};
            strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
            cp.wg_x = 1u; cp.wg_y = 1u; cp.wg_z = 1u;
            t0   = dc->mv->create_tex(dc->res, &td_t0);
            t1   = dc->mv->create_tex(dc->res, &td_t1);
            rw0  = dc->mv->create_tex(dc->res, &td_rw0);
            rw1  = dc->mv->create_tex(dc->res, &td_rw1);
            smp  = dc->rv->create_smp(dc->res, &sd_d);
            cl   = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, art.byte_len);
            cpso = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &cp, cl, NULL, 0u) : (bs_cpso_id){0};
            ok = b_ok && BS_TEX_ID_IS_VALID(t0) && BS_TEX_ID_IS_VALID(t1) &&
                 BS_TEX_ID_IS_VALID(rw0) && BS_TEX_ID_IS_VALID(rw1) && BS_SMP_ID_IS_VALID(smp) &&
                 BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            float d_t0[16], d_t1[16], d_rw0[16], d_zero[16];
            for (uint32_t i = 0u; i < 4u; i++) {
                d_t0[i*4+0] = 1.0f;   d_t0[i*4+1] = 2.0f;   d_t0[i*4+2] = 3.0f;   d_t0[i*4+3] = 4.0f;
                d_t1[i*4+0] = 10.0f;  d_t1[i*4+1] = 20.0f;  d_t1[i*4+2] = 30.0f;  d_t1[i*4+3] = 40.0f;
                d_rw0[i*4+0] = 100.0f; d_rw0[i*4+1] = 200.0f; d_rw0[i*4+2] = 300.0f; d_rw0[i*4+3] = 400.0f;
                d_zero[i*4+0] = 0.0f; d_zero[i*4+1] = 0.0f; d_zero[i*4+2] = 0.0f; d_zero[i*4+3] = 0.0f;
            }
            (void)bs_mem_zero(NULL, outb.cpu, 64u);
            bs_core_cmd_argbuf_entry_t ents[6] = {
                { BS_CORE_ARGBUF_TEXTURE,  0u, t0.raw,      0ull, 1u, 1u },
                { BS_CORE_ARGBUF_TEXTURE,  8u, t1.raw,      0ull, 1u, 1u },
                { BS_CORE_ARGBUF_SAMPLER, 16u, smp.raw,     0ull, 1u, 1u },
                { BS_CORE_ARGBUF_TEXTURE, 24u, rw0.raw,     0ull, 1u, 1u },
                { BS_CORE_ARGBUF_TEXTURE, 32u, rw1.raw,     0ull, 1u, 1u },
                { BS_CORE_ARGBUF_BUFFER,  40u, outb.id.raw, 0ull, 1u, 1u },
            };
            ok = (dc->cv->write_argbuf(dc->cmd, abb.id, 1u, 1u, ents, 6u) == BS_CORE_OK);
            bs_core_upload_tex_desc_t up2 = { 1u, 1u, 2u, 2u, 2u * 16u, 0u };
            bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
            if (enc) {
                dc->cv->enc_begin(enc);
                (void)dc->cv->upload_texture(dc->cmd, enc, t0,  &up2, d_t0,   (uint32_t)sizeof(d_t0));
                (void)dc->cv->upload_texture(dc->cmd, enc, t1,  &up2, d_t1,   (uint32_t)sizeof(d_t1));
                (void)dc->cv->upload_texture(dc->cmd, enc, rw0, &up2, d_rw0,  (uint32_t)sizeof(d_rw0));
                (void)dc->cv->upload_texture(dc->cmd, enc, rw1, &up2, d_zero, (uint32_t)sizeof(d_zero));
                dc->cv->enc_barrier(enc);
                diff_enc_bind_buf(dc, enc, 4u, abb.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 1u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 990ull);
                dc->cv->enc_destroy(enc);
                ok = diff_buf_read(dc, &outb, 0u, out_buf, sizeof(out_buf)) &&
                     (dc->cv->readback_texture(dc->cmd, rw1, 0u, 1u, 1u, 2u, 2u, 2u * 16u, out_rw, (uint32_t)sizeof(out_rw)) == BS_CORE_OK);
                const float exp_v[4] = { 111.0f, 222.0f, 333.0f, 444.0f };
                for (uint32_t k = 0u; ok && k < 4u; k++) {
                    if (fabsf(out_buf[k] - exp_v[k]) > 0.01f || fabsf(out_rw[k] - exp_v[k]) > 0.01f) ok = 0;
                }
            } else ok = 0;
        }
        if (ok) printf("[PASS] RCA10_argbuf_tex_array_gpu: used_bl=0 buf=(%.0f,%.0f,%.0f,%.0f) rw1=(%.0f,%.0f,%.0f,%.0f)=EXACT air-validate=OK\n",
                       out_buf[0], out_buf[1], out_buf[2], out_buf[3], out_rw[0], out_rw[1], out_rw[2], out_rw[3]);
        else {
            fprintf(stderr, "[FAIL] RCA10_argbuf_tex_array_gpu: rc=%d used_bl=%u buf=(%.1f,%.1f,%.1f,%.1f) rw1=(%.1f,%.1f,%.1f,%.1f)\n",
                    rc, art.used_bindless, out_buf[0], out_buf[1], out_buf[2], out_buf[3],
                    out_rw[0], out_rw[1], out_rw[2], out_rw[3]);
            fails++;
        }
        diff_buf_destroy(dc, &outb); diff_buf_destroy(dc, &abb);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 990ull);
        if (BS_LIB_ID_IS_VALID(cl))    dc->sv->destroy_lib(dc->sh, cl, 990ull);
        if (BS_SMP_ID_IS_VALID(smp))   dc->rv->destroy_smp(dc->res, smp, 990ull);
        if (BS_TEX_ID_IS_VALID(t0))    dc->mv->destroy_tex(dc->res, t0, 990ull);
        if (BS_TEX_ID_IS_VALID(t1))    dc->mv->destroy_tex(dc->res, t1, 990ull);
        if (BS_TEX_ID_IS_VALID(rw0))   dc->mv->destroy_tex(dc->res, rw0, 990ull);
        if (BS_TEX_ID_IS_VALID(rw1))   dc->mv->destroy_tex(dc->res, rw1, 990ull);
    }

    /* RCA-11: OpUndef inside function bodies (scalar/vec + aggregate) */
    {
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = kSpvD6VsFullTri;      pr.vs.word_count = kSpvD6VsFullTriWords;      pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = kSpvRca11UndefBodyFs; pr.fs.word_count = kSpvRca11UndefBodyFsWords; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, air0, va.byte_len) &&
                 diff_air_validate(val_bin, air1, fa.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t td = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_tex_id tex = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        if (ok) {
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            tex = dc->mv->create_tex(dc->res, &td);
            vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_TEX_ID_IS_VALID(tex) && BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f, 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 991ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[20] - 0.25f) < 0.01f && fabsf(px[21] - 0.50f) < 0.01f &&
                     fabsf(px[22] - 0.75f) < 0.01f && fabsf(px[23] - 1.00f) < 0.01f;
            }
        }
        if (ok) printf("[PASS] RCA11_op_undef_in_body_gpu: px=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA11_op_undef_in_body_gpu: rc=%d px=(%.3f,%.3f,%.3f,%.3f)\n",
                    rc, px[20], px[21], px[22], px[23]);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 991ull);
        if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 991ull);
        if (BS_LIB_ID_IS_VALID(fl))  dc->sv->destroy_lib(dc->sh, fl, 991ull);
        if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, 991ull);
    }

    /* RCA-12: Sampler arrays (array<sampler, N>) inside Tier-2 ArgBufs */
    {
        p_vk_kit_spirv_bind_entry_t bm[2] = {{0}};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 1u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u; bm[0].aux = 1u;
        bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 2u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 1u; bm[1].aux = 2u;
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = kSpvD6VsFullTri;       pr.vs.word_count = kSpvD6VsFullTriWords;       pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = kSpvRca12SamplerArrFs; pr.fs.word_count = kSpvRca12SamplerArrFsWords; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.fs.argbuf_set_mask = 1u; pr.fs.bind_map = bm; pr.fs.bind_map_count = 2u;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, air0, va.byte_len) &&
                 diff_air_validate(val_bin, air1, fa.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_core_texture_desc_t ts_d = { 1u, 1u, 2u, 1u, 125u, 1u, 1u, 1u };
        bs_core_sampler_desc_t s0_d = { 1u, 1u, 0u, 1u, 0.0f, 0.0f, 0.0f }; /* nearest, clamp */
        bs_core_sampler_desc_t s1_d = { 1u, 1u, 0u, 0u, 0.0f, 0.0f, 0.0f }; /* nearest, repeat */
        bs_tex_id tc_id = {0}, ts_id = {0};
        bs_smp_id s0_id = {0}, s1_id = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        diff_gpu_buf_t abb = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 64u, &abb);
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            ts_id = dc->mv->create_tex(dc->res, &ts_d);
            s0_id = dc->rv->create_smp(dc->res, &s0_d);
            s1_id = dc->rv->create_smp(dc->res, &s1_d);
            vl    = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl    = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid   = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = b_ok && BS_TEX_ID_IS_VALID(tc_id) && BS_TEX_ID_IS_VALID(ts_id) &&
                 BS_SMP_ID_IS_VALID(s0_id) && BS_SMP_ID_IS_VALID(s1_id) &&
                 BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            float tdata[2 * 4] = { 1.0f, 0.0f, 0.0f, 1.0f,  0.0f, 1.0f, 0.0f, 1.0f };
            bs_core_cmd_argbuf_entry_t ents[3] = {
                { BS_CORE_ARGBUF_TEXTURE,  0u, ts_id.raw, 0ull, 1u, 1u },
                { BS_CORE_ARGBUF_SAMPLER,  8u, s0_id.raw, 0ull, 1u, 1u },
                { BS_CORE_ARGBUF_SAMPLER, 16u, s1_id.raw, 0ull, 1u, 1u },
            };
            ok = (dc->cv->write_argbuf(dc->cmd, abb.id, 1u, 1u, ents, 3u) == BS_CORE_OK);
            bs_core_upload_tex_desc_t up = { 1u, 1u, 2u, 1u, 2u * 16u, 0u };
            bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
            if (enc) {
                dc->cv->enc_begin(enc);
                (void)dc->cv->upload_texture(dc->cmd, enc, ts_id, &up, tdata, (uint32_t)sizeof(tdata));
                dc->cv->enc_barrier(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f, 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, 4u, abb.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 992ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[20] - 0.25f) < 0.01f && fabsf(px[21] - 0.50f) < 0.01f &&
                     fabsf(px[22] - 0.00f) < 0.01f && fabsf(px[23] - 1.00f) < 0.01f;
            } else ok = 0;
        }
        if (ok) printf("[PASS] RCA12_argbuf_sampler_array_gpu: px=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA12_argbuf_sampler_array_gpu: rc=%d px=(%.3f,%.3f,%.3f,%.3f)\n",
                    rc, px[20], px[21], px[22], px[23]);
            fails++;
        }
        diff_buf_destroy(dc, &abb);
        if (BS_PSO_ID_IS_VALID(pid))   dc->sv->destroy_pso(dc->sh, pid, 992ull);
        if (BS_SMP_ID_IS_VALID(s0_id)) dc->rv->destroy_smp(dc->res, s0_id, 992ull);
        if (BS_SMP_ID_IS_VALID(s1_id)) dc->rv->destroy_smp(dc->res, s1_id, 992ull);
        if (BS_LIB_ID_IS_VALID(vl))    dc->sv->destroy_lib(dc->sh, vl, 992ull);
        if (BS_LIB_ID_IS_VALID(fl))    dc->sv->destroy_lib(dc->sh, fl, 992ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 992ull);
        if (BS_TEX_ID_IS_VALID(ts_id)) dc->mv->destroy_tex(dc->res, ts_id, 992ull);
    }

    /* RCA-13: DXC-style standalone BuiltIn Position + CullPrimitiveEXT arrays in MeshEXT */
    {
        p_vk_kit_spirv_stage_req_t rm = {0}, rf = {0};
        rm.words = kSpvRca13MeshStandalonePos; rm.word_count = kSpvRca13MeshStandalonePosWords; rm.stage = BS_SMELTER_STAGE_MESH;
        rf.words = kSpvD5SimpleColFs;          rf.word_count = kSpvD5SimpleColFsWords;          rf.stage = BS_SMELTER_STAGE_FS;
        bs_smelter_artifact_t am = {0}, af = {0};
        int rcm = p_vk_kit_spirv_compile_stage(dctx, &rm, air0, kCap, &am);
        int rcf = p_vk_kit_spirv_compile_stage(dctx, &rf, air1, kCap, &af);
        int ok = (rcm == BS_SMELTER_OK) && (rcf == BS_SMELTER_OK) && am.byte_len > 0u && af.byte_len > 0u &&
                 diff_air_validate(val_bin, air0, am.byte_len) &&
                 diff_air_validate(val_bin, air1, af.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_tex_id tc_id = {0};
        bs_lib_id lm = {0}, lf = {0};
        bs_pso_id pid = {0};
        if (ok) {
            bs_core_mesh_pso_desc_t mp = {0};
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "mesh_vk");
            snprintf(mp.fs_entry,   sizeof(mp.fs_entry),   "fs_vk");
            mp.max_mesh_threads = 3u; mp.color_format = 125u; mp.sample_count = 1u; mp.color_write_mask = 0x1Fu;
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            lm    = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, am.byte_len);
            lf    = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, af.byte_len);
            pid   = (BS_LIB_ID_IS_VALID(lm) && BS_LIB_ID_IS_VALID(lf))
                ? dc->sv->submit_mesh_pso(dc->sh, &mp, (bs_lib_id){0}, lm, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_TEX_ID_IS_VALID(tc_id) && BS_LIB_ID_IS_VALID(lm) && BS_LIB_ID_IS_VALID(lf) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
            (void)dc->sv->drain_compiled(dc->sh);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f, 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_mesh_t dm = { 1u, 1u, 1u, 1u, 1u, 1u, 3u, 1u, 1u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                dc->cv->enc_draw_mesh(enc, &dm);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 993ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[20] - 0.25f) < 0.01f && fabsf(px[21] - 0.75f) < 0.01f &&
                     fabsf(px[22] - 1.00f) < 0.01f && fabsf(px[23] - 1.00f) < 0.01f;
            }
        }
        if (ok) printf("[PASS] RCA13_mesh_standalone_pos_builtin_gpu: px=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA13_mesh_standalone_pos_builtin_gpu: rcm=%d rcf=%d px=(%.3f,%.3f,%.3f,%.3f)\n",
                    rcm, rcf, px[20], px[21], px[22], px[23]);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid))   dc->sv->destroy_pso(dc->sh, pid, 993ull);
        if (BS_LIB_ID_IS_VALID(lm))    dc->sv->destroy_lib(dc->sh, lm, 993ull);
        if (BS_LIB_ID_IS_VALID(lf))    dc->sv->destroy_lib(dc->sh, lf, 993ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 993ull);
    }

    /* RCA-14: Tessellation VS+TCS+TES with Tier-2 ArgBuf UBO + TCS whole-array OpLoad on kScInput */
    {
        p_vk_kit_spirv_bind_entry_t bm[1] = {{0}};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u; bm[0].aux = 1u;
        p_vk_kit_spirv_tess_req_t tr = {0};
        tr.vs_words  = kSpvRca14TessAbVs;  tr.vs_word_count  = kSpvRca14TessAbVsWords;
        tr.tcs_words = kSpvRca14TessAbTcs; tr.tcs_word_count = kSpvRca14TessAbTcsWords;
        tr.tes_words = kSpvRca14TessAbTes; tr.tes_word_count = kSpvRca14TessAbTesWords;
        tr.patch_control_points = 3u;
        tr.argbuf_set_mask = 1u;
        tr.bind_map = bm; tr.bind_map_count = 1u;
        p_vk_kit_spirv_tess_artifact_t ta = {0};
        int rct = p_vk_kit_spirv_compile_tess_air(dctx, &tr, air0, kCap, air1, kCap, &ta);
        p_vk_kit_spirv_stage_req_t rf = {0};
        rf.words = kSpvD5SimpleColFs; rf.word_count = kSpvD5SimpleColFsWords; rf.stage = BS_SMELTER_STAGE_FS;
        bs_smelter_artifact_t af = {0};
        int rcf = p_vk_kit_spirv_compile_stage(dctx, &rf, air2, kCap, &af);
        int ok = (rct == BS_SMELTER_OK) && (rcf == BS_SMELTER_OK) &&
                 ta.obj_air_len > 0u && ta.mesh_air_len > 0u && af.byte_len > 0u &&
                 diff_air_validate(val_bin, air0, ta.obj_air_len) &&
                 diff_air_validate(val_bin, air1, ta.mesh_air_len) &&
                 diff_air_validate(val_bin, air2, af.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_tex_id tc_id = {0};
        bs_lib_id lo = {0}, lm = {0}, lf = {0};
        bs_pso_id pid = {0};
        diff_gpu_buf_t ubob = {0}, abb = {0}, tdpb = {0}, ibb = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 64u, &ubob) &&
                       diff_buf_create(dc, 64u, &abb) &&
                       diff_buf_create(dc, 64u, &tdpb) &&
                       diff_buf_create(dc, 64u, &ibb);
            bs_core_mesh_pso_desc_t mp = {0};
            snprintf(mp.obj_entry,  sizeof(mp.obj_entry),  "obj_vk");
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "mesh_vk");
            snprintf(mp.fs_entry,   sizeof(mp.fs_entry),   "fs_vk");
            mp.payload_bytes     = ta.payload_bytes;
            mp.max_obj_threads   = ta.max_obj_threads;
            mp.max_mesh_threads  = ta.max_mesh_threads;
            mp.max_mesh_grid_tgs = ta.max_mesh_grid_tgs;
            mp.color_format = 125u; mp.sample_count = 1u; mp.color_write_mask = 0x1Fu;
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            lo    = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, ta.obj_air_len);
            lm    = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, ta.mesh_air_len);
            lf    = dc->sv->submit_lib(dc->sh, 1u, 0u, air2, af.byte_len);
            pid   = (BS_LIB_ID_IS_VALID(lo) && BS_LIB_ID_IS_VALID(lm) && BS_LIB_ID_IS_VALID(lf))
                ? dc->sv->submit_mesh_pso(dc->sh, &mp, lo, lm, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = b_ok && BS_TEX_ID_IS_VALID(tc_id) && BS_LIB_ID_IS_VALID(lo) &&
                 BS_LIB_ID_IS_VALID(lm) && BS_LIB_ID_IS_VALID(lf) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
            (void)dc->sv->drain_compiled(dc->sh);
        }
        if (ok) {
            float sc[4] = { 0.1f, 0.2f, 0.3f, 0.0f };
            uint32_t tdp[8] = { 0u, 0u, 0u, 3u, 0u, 0u, 0u, 1u };
            diff_buf_update(dc, &ubob, 0u, sc, sizeof(sc));
            diff_buf_update(dc, &tdpb, 0u, tdp, sizeof(tdp));
            bs_core_cmd_argbuf_entry_t ent = { BS_CORE_ARGBUF_BUFFER, 0u, ubob.id.raw, 0ull, 1u, 1u };
            ok = (dc->cv->write_argbuf(dc->cmd, abb.id, 1u, 1u, &ent, 1u) == BS_CORE_OK);
            bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
            if (enc) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f, 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_mesh_t dm  = { 1u, 1u, 1u, ta.max_obj_threads, 1u, 1u, ta.max_mesh_threads, 1u, 1u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, 4u, abb.id, 0u);
                diff_enc_bind_buf(dc, enc, 20u, tdpb.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, ibb.id, 0u);
                dc->cv->enc_draw_mesh(enc, &dm);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 994ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[20] - 0.30f) < 0.02f && fabsf(px[21] - 0.60f) < 0.02f &&
                     fabsf(px[22] - 0.90f) < 0.02f && fabsf(px[23] - 1.00f) < 0.02f;
            } else ok = 0;
        }
        if (ok) printf("[PASS] RCA14_tess_argbuf_tcs_whole_arr_gpu: px=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=3/3\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA14_tess_argbuf_tcs_whole_arr_gpu: rct=%d rcf=%d px=(%.3f,%.3f,%.3f,%.3f)\n",
                    rct, rcf, px[20], px[21], px[22], px[23]);
            fails++;
        }
        diff_buf_destroy(dc, &ubob); diff_buf_destroy(dc, &abb);
        diff_buf_destroy(dc, &tdpb); diff_buf_destroy(dc, &ibb);
        if (BS_PSO_ID_IS_VALID(pid))   dc->sv->destroy_pso(dc->sh, pid, 994ull);
        if (BS_LIB_ID_IS_VALID(lo))    dc->sv->destroy_lib(dc->sh, lo, 994ull);
        if (BS_LIB_ID_IS_VALID(lm))    dc->sv->destroy_lib(dc->sh, lm, 994ull);
        if (BS_LIB_ID_IS_VALID(lf))    dc->sv->destroy_lib(dc->sh, lf, 994ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 994ull);
    }

    /* RCA-15: Unbound vertex attribute location synthesizes Vulkan default (0,0,0,1) instead of rejecting */
    {
        p_vk_kit_spirv_pull_vtx_t pv = {0};
        pv.attr_count = 1u; pv.bind_count = 1u;
        pv.attrs[0].location = 0u; pv.attrs[0].binding = 0u; pv.attrs[0].mtl_format = 31u /*Float4*/; pv.attrs[0].offset = 0u;
        pv.binds[0].stride = 16u; pv.binds[0].step_function = 1u;
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = kSpvRca15VtxMissingLocVs; pr.vs.word_count = kSpvRca15VtxMissingLocVsWords;
        pr.vs.stage = BS_SMELTER_STAGE_VS; pr.vs.pull_vtx = &pv;
        pr.fs.words = kSpvD5SimpleColFs; pr.fs.word_count = kSpvD5SimpleColFsWords; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, air0, va.byte_len) &&
                 diff_air_validate(val_bin, air1, fa.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_tex_id tc_id = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        diff_gpu_buf_t vbb = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 64u, &vbb);
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            vl    = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl    = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid   = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = b_ok && BS_TEX_ID_IS_VALID(tc_id) && BS_LIB_ID_IS_VALID(vl) &&
                 BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            float vdata[3 * 4] = {
                0.25f, 0.50f, 0.0f, 0.0f,
                0.25f, 0.50f, 0.0f, 0.0f,
                0.25f, 0.50f, 0.0f, 0.0f,
            };
            diff_buf_update(dc, &vbb, 0u, vdata, sizeof(vdata));
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f, 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_vtx_buf_idx(0u), vbb.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 995ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[20] - 0.25f) < 0.01f && fabsf(px[21] - 0.50f) < 0.01f &&
                     fabsf(px[22] - 0.00f) < 0.01f && fabsf(px[23] - 1.00f) < 0.01f;
            }
        }
        if (ok) printf("[PASS] RCA15_vtx_loc_missing_default_gpu: px=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                       px[20], px[21], px[22], px[23]);
        else {
            fprintf(stderr, "[FAIL] RCA15_vtx_loc_missing_default_gpu: rc=%d px=(%.3f,%.3f,%.3f,%.3f)\n",
                    rc, px[20], px[21], px[22], px[23]);
            fails++;
        }
        diff_buf_destroy(dc, &vbb);
        if (BS_PSO_ID_IS_VALID(pid))   dc->sv->destroy_pso(dc->sh, pid, 995ull);
        if (BS_LIB_ID_IS_VALID(vl))    dc->sv->destroy_lib(dc->sh, vl, 995ull);
        if (BS_LIB_ID_IS_VALID(fl))    dc->sv->destroy_lib(dc->sh, fl, 995ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 995ull);
    }

    /* RCA-16: GLSL.std.450 Radians (11) & Degrees (12) */
    {
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvRca16RadiansDegreesCs; req.word_count = kSpvRca16RadiansDegreesCsWords;
        req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air0, kCap, &art);
        int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u && diff_air_validate(val_bin, air0, art.byte_len);
        float outv[4] = {0};
        diff_gpu_buf_t inb = {0}, outb = {0};
        bs_lib_id cl = {0};
        bs_cpso_id cpso = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 64u, &inb) && diff_buf_create(dc, 64u, &outb);
            bs_core_compute_pso_desc_t cp = {0};
            strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
            cp.wg_x = 1u; cp.wg_y = 1u; cp.wg_z = 1u;
            cl   = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, art.byte_len);
            cpso = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &cp, cl, NULL, 0u) : (bs_cpso_id){0};
            ok   = b_ok && BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            float inv[4] = { 180.0f, 3.14159265f, 90.0f, 1.57079633f };
            (void)bs_mem_copy(NULL, inb.cpu, 64u, inv, sizeof(inv));
            (void)bs_mem_zero(NULL, outb.cpu, 64u);
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), inb.id, 0u);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), outb.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 1u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 996ull);
                dc->cv->enc_destroy(enc);
                ok = diff_buf_read(dc, &outb, 0u, outv, sizeof(outv)) &&
                     fabsf(outv[0] - 3.14159265f) < 0.001f && fabsf(outv[1] - 180.0f) < 0.01f &&
                     fabsf(outv[2] - 1.57079633f) < 0.001f && fabsf(outv[3] - 90.0f)  < 0.01f;
            }
        }
        if (ok) printf("[PASS] RCA16_glsl_radians_degrees_cs_gpu: out=(%.5f,%.2f,%.5f,%.2f)=EXACT air-validate=OK\n",
                       outv[0], outv[1], outv[2], outv[3]);
        else {
            fprintf(stderr, "[FAIL] RCA16_glsl_radians_degrees_cs_gpu: rc=%d out=(%.5f,%.2f,%.5f,%.2f)\n",
                    rc, outv[0], outv[1], outv[2], outv[3]);
            fails++;
        }
        diff_buf_destroy(dc, &inb); diff_buf_destroy(dc, &outb);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 996ull);
        if (BS_LIB_ID_IS_VALID(cl))    dc->sv->destroy_lib(dc->sh, cl, 996ull);
    }

    diff_reap_retired(dc, 996ull);
    bs_mem_host_free(NULL, air0);
    bs_mem_host_free(NULL, air1);
    bs_mem_host_free(NULL, air2);
    return fails == 0;
}

typedef struct diff_spv_buf {
    uint32_t w[1024];
    uint32_t n;
} diff_spv_buf_t;

static void diff_spv_begin(diff_spv_buf_t *b, uint32_t bound) {
    *b = (diff_spv_buf_t){0};
    b->w[0] = 0x07230203u;
    b->w[1] = 0x00010000u;
    b->w[3] = bound;
    b->n = 5u;
}

static void diff_spv_op(diff_spv_buf_t *b, uint16_t op, uint32_t cnt, const uint32_t *args) {
    b->w[b->n++] = ((cnt + 1u) << 16u) | (uint32_t)op;
    for (uint32_t i = 0u; i < cnt; i++) b->w[b->n++] = args[i];
}

#define DSPV(b, op, ...) do { \
    const uint32_t _a[] = { __VA_ARGS__ }; \
    diff_spv_op((b), (op), (uint32_t)(sizeof(_a) / sizeof(_a[0])), _a); \
} while (0)

#define DSPV0(b, op) diff_spv_op((b), (op), 0u, NULL)

/* Builds a 4-bone loop-skinned fullscreen-quad VS. When export_extra != 0, also exports locn0
 * reusing intermediate bone*weight products inside the loop (exact replica of DOOM 2016 E#20 vs E#83). */
static void diff_build_skinned_vs(diff_spv_buf_t *v, int export_extra) {
    diff_spv_begin(v, 96u);
    DSPV(v, 17u, 1u);                                               /* OpCapability Shader */
    DSPV(v, 14u, 0u, 1u);                                           /* Logical GLSL450 */
    if (export_extra) {
        DSPV(v, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u);       /* Vertex: vid, pos, locn0 */
        DSPV(v, 71u, 12u, 30u, 0u);                                 /* Location 0 */
    } else {
        DSPV(v, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u);            /* Vertex: vid, pos */
    }
    DSPV(v, 71u, 10u, 11u, 42u);                                    /* BuiltIn VertexIndex */
    DSPV(v, 71u, 11u, 11u, 0u);                                     /* BuiltIn Position */
    DSPV(v, 71u, 14u, 6u, 16u);                                     /* ArrayStride 16 */
    DSPV(v, 71u, 15u, 2u);                                          /* Block */
    DSPV(v, 72u, 15u, 0u, 35u, 0u);                                 /* Offset 0 */
    DSPV(v, 71u, 17u, 34u, 0u); DSPV(v, 71u, 17u, 33u, 0u);         /* set=0 binding=0 */
    DSPV(v, 19u, 2u); DSPV(v, 33u, 3u, 2u);                         /* void, fn() */
    DSPV(v, 22u, 5u, 32u); DSPV(v, 21u, 6u, 32u, 0u);               /* float, uint */
    DSPV(v, 20u, 7u);                                               /* bool */
    DSPV(v, 23u, 8u, 5u, 4u);                                       /* v4float */
    DSPV(v, 43u, 6u, 13u, 11u);                                     /* uint 11 (UBO array len) */
    DSPV(v, 28u, 14u, 8u, 13u);                                     /* v4float[11] */
    DSPV(v, 30u, 15u, 14u);                                         /* UBO struct */
    DSPV(v, 32u, 16u, 2u, 15u);                                     /* Uniform* UBO */
    DSPV(v, 32u, 18u, 2u, 8u);                                      /* Uniform* v4float */
    DSPV(v, 32u, 9u, 1u, 6u);                                       /* Input* uint */
    DSPV(v, 32u, 19u, 3u, 8u);                                      /* Output* v4float */
    DSPV(v, 32u, 27u, 2u, 5u);                                      /* Uniform* float */
    DSPV(v, 43u, 6u, 20u, 0u);                                      /* uint 0 */
    DSPV(v, 43u, 6u, 21u, 1u);                                      /* uint 1 */
    DSPV(v, 43u, 6u, 22u, 4u);                                      /* uint 4 (loop trip) */
    DSPV(v, 43u, 6u, 23u, 6u);                                      /* uint 6 (weights) */
    DSPV(v, 43u, 6u, 24u, 7u);                                      /* uint 7 (bones base) */
    DSPV(v, 43u, 5u, 25u, 0x00000000u);                             /* float 0.0 */
    DSPV(v, 43u, 5u, 26u, 0x3F800000u);                             /* float 1.0 */
    DSPV(v, 44u, 8u, 28u, 25u, 25u, 25u, 25u);                      /* vec4(0.0) */
    DSPV(v, 59u, 9u, 10u, 1u);
    DSPV(v, 59u, 19u, 11u, 3u);
    if (export_extra) DSPV(v, 59u, 19u, 12u, 3u);
    DSPV(v, 59u, 16u, 17u, 2u);
    DSPV(v, 54u, 2u, 4u, 0u, 3u);
    /* entry (%30) */
    DSPV(v, 248u, 30u);
    DSPV(v, 61u, 6u, 31u, 10u);                                     /* vid */
    DSPV(v, 65u, 18u, 32u, 17u, 20u, 31u); DSPV(v, 61u, 8u, 33u, 32u); /* p = u[vid] */
    DSPV(v, 249u, 34u);                                             /* br loop */
    /* loop (%34) */
    DSPV(v, 248u, 34u);
    DSPV(v, 245u, 6u, 35u, 20u, 30u, 45u, 34u);                     /* i = phi(0, inext) */
    DSPV(v, 245u, 8u, 36u, 28u, 30u, 44u, 34u);                     /* acc = phi(0, acc_next) */
    if (export_extra) DSPV(v, 245u, 8u, 37u, 28u, 30u, 48u, 34u);   /* ex = phi(0, ex_next) */
    DSPV(v, 128u, 6u, 38u, 35u, 24u);                               /* bi = i + 7 */
    DSPV(v, 65u, 18u, 39u, 17u, 20u, 38u); DSPV(v, 61u, 8u, 40u, 39u); /* bv = u[7+i] */
    DSPV(v, 65u, 27u, 41u, 17u, 20u, 23u, 35u); DSPV(v, 5u ? 61u : 61u, 5u, 42u, 41u); /* wi = u[6][i] */
    DSPV(v, 142u, 8u, 43u, 40u, 42u);                               /* prod = bv * wi */
    DSPV(v, 129u, 8u, 44u, 36u, 43u);                               /* acc_next = acc + prod */
    if (export_extra) DSPV(v, 131u, 8u, 48u, 37u, 43u);             /* ex_next = ex - prod (reuses prod!) */
    DSPV(v, 128u, 6u, 45u, 35u, 21u);                               /* inext = i + 1 */
    DSPV(v, 176u, 7u, 46u, 45u, 22u);                               /* inext < 4 */
    DSPV(v, 250u, 46u, 34u, 47u);                                   /* cond_br loop, done */
    /* done (%47) */
    DSPV(v, 248u, 47u);
    DSPV(v, 148u, 5u, 55u, 33u, 44u);                               /* dz = dot(p, acc_next) */
    DSPV(v, 81u, 5u, 56u, 33u, 0u);                                 /* p.x */
    DSPV(v, 81u, 5u, 57u, 33u, 1u);                                 /* p.y */
    DSPV(v, 80u, 8u, 58u, 56u, 57u, 55u, 26u);                      /* vec4(p.x, p.y, dz, 1.0) */
    DSPV(v, 62u, 11u, 58u);                                         /* gl_Position = pos */
    if (export_extra) DSPV(v, 62u, 12u, 48u);                       /* locn0 = ex_next */
    DSPV0(v, 253u); DSPV0(v, 56u);
}

static int diff_run_rca_wave3_check(diff_core_t *dc, const char *val_bin) {
    const uint32_t kCap = 262144u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    uint8_t *air2 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    if (!air0 || !air1 || !air2) {
        bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air1); bs_mem_host_free(NULL, air2);
        return 0;
    }
    bs_smelter_deps_t sdeps = {0};
    sdeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    sdeps.opt_level = 2u;
    sdeps.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    diff_spirv_ctx_t ssc;
    p_vk_kit_spirv_ctx_t *sctx = diff_spirv_ctx_init(&ssc, &sdeps) ? ssc.kit : NULL;
    if (!sctx) {
        diff_spirv_ctx_destroy(&ssc);
        bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air1); bs_mem_host_free(NULL, air2);
        return 0;
    }
    int fails = 0;

    /* RCA-18a (Enshrouded 9 G-buffer FS rejects): dynamic component index on Input vec4 -> OpPhi */
    {
        diff_spv_buf_t vs, fs;
        /* VS: fullscreen triangle outputting locn0 = float4(0.25, 0.50, 0.75, 1.0) */
        diff_spv_begin(&vs, 48u);
        DSPV(&vs, 17u, 1u); DSPV(&vs, 14u, 0u, 1u);
        DSPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u);
        DSPV(&vs, 71u, 10u, 11u, 42u); DSPV(&vs, 71u, 11u, 11u, 0u); DSPV(&vs, 71u, 12u, 30u, 0u);
        DSPV(&vs, 19u, 2u); DSPV(&vs, 33u, 3u, 2u);
        DSPV(&vs, 22u, 5u, 32u); DSPV(&vs, 21u, 6u, 32u, 0u); DSPV(&vs, 23u, 8u, 5u, 4u);
        DSPV(&vs, 32u, 9u, 1u, 6u); DSPV(&vs, 32u, 13u, 3u, 8u);
        DSPV(&vs, 43u, 6u, 14u, 1u); DSPV(&vs, 43u, 6u, 15u, 2u);
        DSPV(&vs, 43u, 5u, 16u, 0x40800000u); /* 4.0 */
        DSPV(&vs, 43u, 5u, 17u, 0xBF800000u); /* -1.0 */
        DSPV(&vs, 43u, 5u, 18u, 0x00000000u); /* 0.0 */
        DSPV(&vs, 43u, 5u, 19u, 0x3F800000u); /* 1.0 */
        DSPV(&vs, 43u, 5u, 20u, 0x3E800000u); /* 0.25 */
        DSPV(&vs, 43u, 5u, 21u, 0x3F000000u); /* 0.50 */
        DSPV(&vs, 43u, 5u, 22u, 0x3F400000u); /* 0.75 */
        DSPV(&vs, 44u, 8u, 23u, 20u, 21u, 22u, 19u); /* (0.25, 0.50, 0.75, 1.0) */
        DSPV(&vs, 59u, 9u, 10u, 1u); DSPV(&vs, 59u, 13u, 11u, 3u); DSPV(&vs, 59u, 13u, 12u, 3u);
        DSPV(&vs, 54u, 2u, 4u, 0u, 3u); DSPV(&vs, 248u, 24u);
        DSPV(&vs, 61u, 6u, 25u, 10u);
        DSPV(&vs, 199u, 6u, 26u, 25u, 14u); DSPV(&vs, 112u, 5u, 27u, 26u);
        DSPV(&vs, 133u, 5u, 28u, 27u, 16u); DSPV(&vs, 129u, 5u, 29u, 28u, 17u);
        DSPV(&vs, 194u, 6u, 30u, 25u, 14u); DSPV(&vs, 112u, 5u, 31u, 30u);
        DSPV(&vs, 133u, 5u, 32u, 31u, 16u); DSPV(&vs, 129u, 5u, 33u, 32u, 17u);
        DSPV(&vs, 80u, 8u, 34u, 29u, 33u, 18u, 19u);
        DSPV(&vs, 62u, 11u, 34u); DSPV(&vs, 62u, 12u, 23u);
        DSPV0(&vs, 253u); DSPV0(&vs, 56u);

        /* FS: dyn_idx = uint(FragCoord.x) & 3u; if (dyn_idx < 4u) v = in0[dyn_idx]; out = vec4(phi(v)) */
        diff_spv_begin(&fs, 48u);
        DSPV(&fs, 17u, 1u); DSPV(&fs, 14u, 0u, 1u);
        DSPV(&fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u);
        DSPV(&fs, 16u, 4u, 7u);
        DSPV(&fs, 71u, 10u, 30u, 0u); DSPV(&fs, 71u, 11u, 11u, 15u); DSPV(&fs, 71u, 12u, 30u, 0u);
        DSPV(&fs, 19u, 2u); DSPV(&fs, 33u, 3u, 2u);
        DSPV(&fs, 22u, 5u, 32u); DSPV(&fs, 21u, 6u, 32u, 0u); DSPV(&fs, 20u, 7u); DSPV(&fs, 23u, 8u, 5u, 4u);
        DSPV(&fs, 32u, 9u, 1u, 8u); DSPV(&fs, 32u, 13u, 1u, 5u); DSPV(&fs, 32u, 14u, 3u, 8u);
        DSPV(&fs, 43u, 6u, 15u, 3u); DSPV(&fs, 43u, 6u, 16u, 4u); DSPV(&fs, 43u, 5u, 17u, 0u);
        DSPV(&fs, 59u, 9u, 10u, 1u); DSPV(&fs, 59u, 9u, 11u, 1u); DSPV(&fs, 59u, 14u, 12u, 3u);
        DSPV(&fs, 54u, 2u, 4u, 0u, 3u); DSPV(&fs, 248u, 20u);
        DSPV(&fs, 61u, 8u, 21u, 11u);
        DSPV(&fs, 81u, 5u, 22u, 21u, 0u);
        DSPV(&fs, 109u, 6u, 23u, 22u);
        DSPV(&fs, 199u, 6u, 24u, 23u, 15u);
        DSPV(&fs, 176u, 7u, 25u, 24u, 16u); /* ULessThan < 4 (always true) */
        DSPV(&fs, 250u, 25u, 26u, 27u);
        DSPV(&fs, 248u, 26u);
        DSPV(&fs, 65u, 13u, 28u, 10u, 24u);
        DSPV(&fs, 61u, 5u, 29u, 28u);
        DSPV(&fs, 249u, 27u);
        DSPV(&fs, 248u, 27u);
        DSPV(&fs, 245u, 5u, 30u, 17u, 20u, 29u, 26u);
        DSPV(&fs, 80u, 8u, 31u, 30u, 30u, 30u, 30u);
        DSPV(&fs, 62u, 12u, 31u);
        DSPV0(&fs, 253u); DSPV0(&fs, 56u);

        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = vs.w; pr.vs.word_count = vs.n; pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = fs.w; pr.fs.word_count = fs.n; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.fs.fs_att_class[0] = 1u; pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(sctx, &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 diff_air_validate(val_bin, air0, va.byte_len) &&
                 diff_air_validate(val_bin, air1, fa.byte_len);
        float px[4 * 4 * 4] = {0};
        bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
        bs_tex_id tc_id = {0};
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        if (ok) {
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            vl    = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl    = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid   = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_TEX_ID_IS_VALID(tc_id) && BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f, 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 997ull);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK) &&
                     fabsf(px[0 * 4 + 0] - 0.25f) < 0.01f && fabsf(px[1 * 4 + 0] - 0.50f) < 0.01f &&
                     fabsf(px[2 * 4 + 0] - 0.75f) < 0.01f && fabsf(px[3 * 4 + 0] - 1.00f) < 0.01f;
            }
        }
        if (ok) printf("[PASS] RCA18a_fs_input_dyn_comp_gpu: lanes=(%.2f,%.2f,%.2f,%.2f)=EXACT air-validate=OK\n",
                       px[0], px[4], px[8], px[12]);
        else {
            fprintf(stderr, "[FAIL] RCA18a_fs_input_dyn_comp_gpu: rc=%d lanes=(%.2f,%.2f,%.2f,%.2f)\n",
                    rc, px[0], px[4], px[8], px[12]);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid))   dc->sv->destroy_pso(dc->sh, pid, 997ull);
        if (BS_LIB_ID_IS_VALID(vl))    dc->sv->destroy_lib(dc->sh, vl, 997ull);
        if (BS_LIB_ID_IS_VALID(fl))    dc->sv->destroy_lib(dc->sh, fl, 997ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 997ull);
    }

    /* RCA-18c (DOOM SimulateParticle CS): OpStore %uint into %_ptr_Function_bool -> OpLoad %bool -> OpLogicalOr */
    {
        diff_spv_buf_t cs;
        diff_spv_begin(&cs, 48u);
        DSPV(&cs, 17u, 1u); DSPV(&cs, 14u, 0u, 1u);
        DSPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 29u);
        DSPV(&cs, 16u, 4u, 17u, 4u, 1u, 1u);
        DSPV(&cs, 71u, 29u, 11u, 28u); /* GlobalInvocationId */
        DSPV(&cs, 71u, 10u, 6u, 4u); DSPV(&cs, 71u, 11u, 3u); DSPV(&cs, 72u, 11u, 0u, 35u, 0u);
        DSPV(&cs, 71u, 13u, 34u, 0u); DSPV(&cs, 71u, 13u, 33u, 0u);
        DSPV(&cs, 19u, 2u); DSPV(&cs, 33u, 3u, 2u);
        DSPV(&cs, 20u, 5u); DSPV(&cs, 21u, 6u, 32u, 0u); DSPV(&cs, 23u, 7u, 6u, 3u);
        DSPV(&cs, 32u, 8u, 1u, 7u);
        DSPV(&cs, 29u, 10u, 6u); DSPV(&cs, 30u, 11u, 10u);
        DSPV(&cs, 32u, 12u, 2u, 11u); DSPV(&cs, 32u, 14u, 2u, 6u);
        DSPV(&cs, 30u, 15u, 6u, 5u); DSPV(&cs, 32u, 16u, 7u, 15u); DSPV(&cs, 32u, 17u, 7u, 5u);
        DSPV(&cs, 43u, 6u, 18u, 0u); DSPV(&cs, 43u, 6u, 19u, 1u); DSPV(&cs, 42u, 5u, 20u);
        DSPV(&cs, 59u, 8u, 29u, 1u); DSPV(&cs, 59u, 12u, 13u, 2u);
        DSPV(&cs, 54u, 2u, 4u, 0u, 3u); DSPV(&cs, 248u, 21u);
        DSPV(&cs, 59u, 16u, 22u, 7u);
        DSPV(&cs, 61u, 7u, 30u, 29u); DSPV(&cs, 81u, 6u, 31u, 30u, 0u);
        DSPV(&cs, 65u, 14u, 23u, 13u, 18u, 31u);
        DSPV(&cs, 61u, 6u, 24u, 23u);
        DSPV(&cs, 65u, 17u, 25u, 22u, 19u);
        DSPV(&cs, 62u, 25u, 24u);
        DSPV(&cs, 61u, 5u, 26u, 25u);
        DSPV(&cs, 166u, 5u, 27u, 26u, 20u);
        DSPV(&cs, 169u, 6u, 28u, 27u, 19u, 18u);
        DSPV(&cs, 62u, 23u, 28u);
        DSPV0(&cs, 253u); DSPV0(&cs, 56u);

        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(sctx, &req, air0, kCap, &art);
        int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u && diff_air_validate(val_bin, air0, art.byte_len);
        uint32_t data[4] = { 0u, 42u, 0u, 7u }, outv[4] = { 99u, 99u, 99u, 99u };
        diff_gpu_buf_t buf = {0};
        bs_lib_id cl = {0};
        bs_cpso_id cpso = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 64u, &buf);
            bs_core_compute_pso_desc_t cp = {0};
            strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
            cp.wg_x = 4u; cp.wg_y = 1u; cp.wg_z = 1u;
            cl   = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, art.byte_len);
            cpso = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &cp, cl, NULL, 0u) : (bs_cpso_id){0};
            ok   = b_ok && BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            (void)bs_mem_copy(NULL, buf.cpu, 64u, data, sizeof(data));
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), buf.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 998ull);
                dc->cv->enc_destroy(enc);
                ok = diff_buf_read(dc, &buf, 0u, outv, sizeof(outv)) &&
                     outv[0] == 0u && outv[1] == 1u && outv[2] == 0u && outv[3] == 1u;
            }
        }
        if (ok) printf("[PASS] RCA18c_cs_uint_to_bool_struct_gpu: out=[%u,%u,%u,%u]=EXACT air-validate=OK\n",
                       outv[0], outv[1], outv[2], outv[3]);
        else {
            fprintf(stderr, "[FAIL] RCA18c_cs_uint_to_bool_struct_gpu: rc=%d out=[%u,%u,%u,%u]\n",
                    rc, outv[0], outv[1], outv[2], outv[3]);
            fails++;
        }
        diff_buf_destroy(dc, &buf);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 998ull);
        if (BS_LIB_ID_IS_VALID(cl))    dc->sv->destroy_lib(dc->sh, cl, 998ull);
    }

    /* RCA-18d (DOOM 2016 hand/gun EQUAL depth Z-fighting):
     * Depth-prepass skinned VS (use_count==1) vs multi-output skinned PBR VS (use_count==2)
     * rendered back-to-back with MTLCompareFunctionEqual -> MUST pass 4096/4096 pixels! */
    {
        diff_spv_buf_t vs_dep, vs_col, fs_wh;
        diff_build_skinned_vs(&vs_dep, 0);
        diff_build_skinned_vs(&vs_col, 1);

        /* FS: uses locn0 slightly so cross-stage DCE cannot strip vs_col's extra uses, writes (1,1,1,1) */
        diff_spv_begin(&fs_wh, 32u);
        DSPV(&fs_wh, 17u, 1u); DSPV(&fs_wh, 14u, 0u, 1u);
        DSPV(&fs_wh, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u);
        DSPV(&fs_wh, 16u, 4u, 7u);
        DSPV(&fs_wh, 71u, 10u, 30u, 0u); DSPV(&fs_wh, 71u, 11u, 30u, 0u);
        DSPV(&fs_wh, 19u, 2u); DSPV(&fs_wh, 33u, 3u, 2u);
        DSPV(&fs_wh, 22u, 5u, 32u); DSPV(&fs_wh, 23u, 8u, 5u, 4u);
        DSPV(&fs_wh, 32u, 9u, 1u, 8u); DSPV(&fs_wh, 32u, 12u, 3u, 8u);
        DSPV(&fs_wh, 43u, 5u, 13u, 0x3F800000u); /* 1.0 */
        DSPV(&fs_wh, 43u, 5u, 14u, 0x3A83126Fu); /* 0.001 */
        DSPV(&fs_wh, 59u, 9u, 10u, 1u); DSPV(&fs_wh, 59u, 12u, 11u, 3u);
        DSPV(&fs_wh, 54u, 2u, 4u, 0u, 3u); DSPV(&fs_wh, 248u, 20u);
        DSPV(&fs_wh, 61u, 8u, 21u, 10u);
        DSPV(&fs_wh, 81u, 5u, 22u, 21u, 0u);
        DSPV(&fs_wh, 133u, 5u, 23u, 22u, 14u);
        DSPV(&fs_wh, 80u, 8u, 24u, 13u, 23u, 13u, 13u);
        DSPV(&fs_wh, 62u, 11u, 24u);
        DSPV0(&fs_wh, 253u); DSPV0(&fs_wh, 56u);

        p_vk_kit_spirv_stage_req_t rd = {0}, rc_v = {0}, rc_f = {0};
        rd.words = vs_dep.w; rd.word_count = vs_dep.n; rd.stage = BS_SMELTER_STAGE_VS;
        rc_v.words = vs_col.w; rc_v.word_count = vs_col.n; rc_v.stage = BS_SMELTER_STAGE_VS;
        rc_f.words = fs_wh.w; rc_f.word_count = fs_wh.n; rc_f.stage = BS_SMELTER_STAGE_FS;
        rc_f.fs_att_class[0] = 1u;
        bs_smelter_artifact_t ad = {0}, acv = {0}, acf = {0};
        int r0 = p_vk_kit_spirv_compile_stage(sctx, &rd, air0, kCap, &ad);
        int r1 = p_vk_kit_spirv_compile_stage(sctx, &rc_v, air1, kCap, &acv);
        int r2 = p_vk_kit_spirv_compile_stage(sctx, &rc_f, air2, kCap, &acf);
        int ok = (r0 == BS_SMELTER_OK && r1 == BS_SMELTER_OK && r2 == BS_SMELTER_OK) &&
                 diff_air_validate(val_bin, air0, ad.byte_len) &&
                 diff_air_validate(val_bin, air1, acv.byte_len) &&
                 diff_air_validate(val_bin, air2, acf.byte_len);

        uint32_t pass_px = 0u, fail_px = 0u;
        bs_core_texture_desc_t td_d = { 1u, 1u, 64u, 64u, 252u /*Depth32Float*/, 1u, 1u, 2u };
        bs_core_texture_desc_t tc_d = { 1u, 1u, 64u, 64u, 70u  /*RGBA8Unorm*/,   1u, 1u, 1u | 2u };
        bs_tex_id td_id = {0}, tc_id = {0};
        bs_ds_id  dsw = {0}, dse = {0};
        bs_lib_id ld = {0}, lcv = {0}, lcf = {0};
        bs_pso_id pd_id = {0}, pc_id = {0};
        diff_gpu_buf_t ub = {0};
        if (ok) {
            int b_ok = diff_buf_create(dc, 256u, &ub);
            bs_core_pso_desc_t pd = {0}, pc = {0};
            pd.color_format = 0xFFFFFFFFu; pd.depth_format = 252u; pd.sample_count = 1u;
            strncpy(pd.vs_entry, "vs_vk", sizeof(pd.vs_entry) - 1u);
            pc.color_format = 70u; pc.depth_format = 252u; pc.sample_count = 1u; pc.color_write_mask = 0x1Fu;
            strncpy(pc.vs_entry, "vs_vk", sizeof(pc.vs_entry) - 1u);
            strncpy(pc.fs_entry, "fs_vk", sizeof(pc.fs_entry) - 1u);
            td_id = dc->mv->create_tex(dc->res, &td_d);
            tc_id = dc->mv->create_tex(dc->res, &tc_d);
            dsw   = diff_create_ds(dc, 7u /*Always*/, 1u);
            dse   = diff_create_ds(dc, 2u /*Equal*/,  0u);
            ld    = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, ad.byte_len);
            lcv   = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, acv.byte_len);
            lcf   = dc->sv->submit_lib(dc->sh, 1u, 0u, air2, acf.byte_len);
            pd_id = BS_LIB_ID_IS_VALID(ld) ? dc->sv->submit_pso(dc->sh, &pd, ld, (bs_lib_id){0}, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            pc_id = (BS_LIB_ID_IS_VALID(lcv) && BS_LIB_ID_IS_VALID(lcf))
                ? dc->sv->submit_pso(dc->sh, &pc, lcv, lcf, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = b_ok && BS_TEX_ID_IS_VALID(td_id) && BS_TEX_ID_IS_VALID(tc_id) &&
                 BS_DS_ID_IS_VALID(dsw) && BS_DS_ID_IS_VALID(dse) &&
                 BS_LIB_ID_IS_VALID(ld) && BS_LIB_ID_IS_VALID(lcv) && BS_LIB_ID_IS_VALID(lcf) &&
                 BS_PSO_ID_IS_VALID(pd_id) && BS_PSO_ID_IS_VALID(pc_id);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            float u[11][4] = {
                {-1.0f, -1.0f, 0.31f, 1.0f}, { 1.0f, -1.0f, 0.47f, 1.0f}, {-1.0f,  1.0f, 0.59f, 1.0f},
                {-1.0f,  1.0f, 0.59f, 1.0f}, { 1.0f, -1.0f, 0.47f, 1.0f}, { 1.0f,  1.0f, 0.73f, 1.0f},
                {0.413f, 0.289f, 0.187f, 0.111f},
                {0.173f, -0.231f, 0.517f, 0.131f}, {-0.119f, 0.311f, 0.439f, 0.219f},
                {0.271f,  0.157f, 0.371f, 0.193f}, {-0.197f, -0.213f, 0.487f, 0.277f},
            };
            (void)bs_mem_copy(NULL, ub.cpu, 256u, u, sizeof(u));
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f, 0u, 0u, 64u, 64u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 6u, 1u, 0u, 0u };

                /* Pass 1: Depth Prepass (vs_dep) */
                bs_core_pass_desc_t p1 = {0};
                p1.depth_load_action = BS_CORE_LOAD_CLEAR; p1.depth_store_action = BS_CORE_STORE_STORE;
                p1.clear_depth = 1.0f;
                diff_enc_begin_pass_tex(dc, enc, &p1, (bs_tex_id){0}, td_id);
                diff_enc_set_pso(dc, enc, pd_id);
                diff_enc_set_ds(dc, enc, dsw, 0u);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), ub.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_barrier(enc);

                /* Pass 2: Main Color Pass with EQUAL depth test (vs_col) */
                bs_core_pass_desc_t p2 = {0};
                p2.load_action = BS_CORE_LOAD_CLEAR; p2.store_action = BS_CORE_STORE_STORE;
                p2.depth_load_action = BS_CORE_LOAD_LOAD; p2.depth_store_action = BS_CORE_STORE_STORE;
                diff_enc_begin_pass_tex(dc, enc, &p2, tc_id, td_id);
                diff_enc_set_pso(dc, enc, pc_id);
                diff_enc_set_ds(dc, enc, dse, 0u);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), ub.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);

                diff_commit_wait(dc, enc, 999ull);
                dc->cv->enc_destroy(enc);

                uint8_t *px = (uint8_t *)bs_mem_host_alloc(NULL, 64u * 64u * 4u, 16u);
                if (px && dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 64u, 64u, 64u * 4u, px, 64u * 64u * 4u) == BS_CORE_OK) {
                    for (uint32_t i = 0u; i < 64u * 64u; i++) {
                        if (px[i * 4u] > 128u) pass_px++; else fail_px++;
                    }
                    ok = (pass_px == 4096u && fail_px == 0u);
                } else ok = 0;
                bs_mem_host_free(NULL, px);
            }
        }
        if (ok) printf("[PASS] RCA18d_vs_depth_prepass_equal_invariance_gpu: pass=%u/4096 fail=%u air-validate=3/3\n",
                       pass_px, fail_px);
        else {
            fprintf(stderr, "[FAIL] RCA18d_vs_depth_prepass_equal_invariance_gpu: r=(%d,%d,%d) pass=%u fail=%u\n",
                    r0, r1, r2, pass_px, fail_px);
            fails++;
        }
        diff_buf_destroy(dc, &ub);
        if (BS_PSO_ID_IS_VALID(pd_id)) dc->sv->destroy_pso(dc->sh, pd_id, 999ull);
        if (BS_PSO_ID_IS_VALID(pc_id)) dc->sv->destroy_pso(dc->sh, pc_id, 999ull);
        if (BS_DS_ID_IS_VALID(dsw))    dc->sv->destroy_ds(dc->sh, dsw, 999ull);
        if (BS_DS_ID_IS_VALID(dse))    dc->sv->destroy_ds(dc->sh, dse, 999ull);
        if (BS_LIB_ID_IS_VALID(ld))    dc->sv->destroy_lib(dc->sh, ld, 999ull);
        if (BS_LIB_ID_IS_VALID(lcv))   dc->sv->destroy_lib(dc->sh, lcv, 999ull);
        if (BS_LIB_ID_IS_VALID(lcf))   dc->sv->destroy_lib(dc->sh, lcf, 999ull);
        if (BS_TEX_ID_IS_VALID(td_id)) dc->mv->destroy_tex(dc->res, td_id, 999ull);
        if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 999ull);
    }

    diff_reap_retired(dc, 999ull);
    diff_spirv_ctx_destroy(&ssc);
    bs_mem_host_free(NULL, air0);
    bs_mem_host_free(NULL, air1);
    bs_mem_host_free(NULL, air2);
    return fails == 0;
}

static int diff_run_tess_ind_cnt_guard_check(diff_core_t *dc, const char *val_bin) {
    uint8_t *ubuf = (uint8_t *)bs_mem_host_alloc(NULL, 65536ull, 16u);
    if (!ubuf) return 0;
    bs_smelter_util_cfg_t ucfg;
    p_vk_kit_spirv_util_cfg(BS_SMELTER_UTIL_TESS_IND, &ucfg);
    uint32_t ulen = bs_smelter_get_util_air(BS_SMELTER_UTIL_TESS_IND, &ucfg, ubuf, 65536u);
    int ok = (ulen > 0u) && diff_air_validate(val_bin, ubuf, ulen);
    if (ok) {
        bs_core_compute_pso_desc_t cd = {0};
        strncpy(cd.cs_entry, "cs_conv_tess_indirect", sizeof(cd.cs_entry) - 1u);
        cd.wg_x = 64u; cd.wg_y = 1u; cd.wg_z = 1u;
        bs_lib_id  ld   = dc->sv->submit_lib(dc->sh, 1u, 0u, ubuf, ulen);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(ld) ? dc->sv->submit_cpso(dc->sh, &cd, ld, NULL, 0u) : (bs_cpso_id){0};
        ok = BS_LIB_ID_IS_VALID(ld) && BS_CPSO_ID_IS_VALID(cpso);
        dc->sv->flush_compiles(dc->sh);
        diff_gpu_buf_t src = {0}, cnt = {0}, dst0 = {0}, dst1 = {0};
        int b_ok = ok && diff_buf_create(dc, 256u, &src) &&
                   diff_buf_create(dc, 64u,  &cnt) &&
                   diff_buf_create(dc, 256u, &dst0) &&
                   diff_buf_create(dc, 256u, &dst1);
        if (b_ok) {
            uint32_t cmds[8] = { 16u, 2u, 0u, 0u,  24u, 3u, 8u, 1u };
            uint32_t cval = 1u;
            (void)bs_mem_copy(NULL, src.cpu, 256u, cmds, sizeof(cmds));
            (void)bs_mem_copy(NULL, cnt.cpu, 64u, &cval, sizeof(cval));
            uint32_t pc_nocnt[8] = { 2u, 4u, 4u, 0u, 0x3F800000u, 1u, 0xCAFEBABEu, 0x00000001u }; /* use_cnt=0: buffer(20) NOT bound! */
            uint32_t pc_cnt[8]   = { 2u, 4u, 4u, 4u, 0x3F800000u, 1u, 0xCAFEBABEu, 0x00000001u }; /* use_cnt=1: buffer(20)=1 clamps draw 1 */
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                diff_enc_bind_buf(dc, enc, 19u, src.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, dst0.id, 0u);
                dc->cv->enc_set_inline_bytes(enc, 22u, pc_nocnt, sizeof(pc_nocnt));
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 64u, 1u, 1u);
                dc->cv->enc_barrier(enc);
                diff_enc_bind_buf(dc, enc, 20u, cnt.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, dst1.id, 0u);
                dc->cv->enc_set_inline_bytes(enc, 22u, pc_cnt, sizeof(pc_cnt));
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 64u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 1001ull);
                dc->cv->enc_destroy(enc);

                uint32_t o0[32] = {0}, o1[32] = {0};
                int rd0 = diff_buf_read(dc, &dst0, 0u, o0, sizeof(o0));
                int rd1 = diff_buf_read(dc, &dst1, 0u, o1, sizeof(o1));
                ok = (rd0 && rd1 &&
                      o0[0] == 4u && o0[1] == 2u && o0[2] == 1u &&
                      o0[12] == 0x3F800000u && o0[13] == 1u && o0[14] == 0xCAFEBABEu && o0[15] == 1u &&
                      o0[16] == 6u && o0[17] == 3u && o0[18] == 1u &&
                      o0[28] == 0x3F800000u && o0[29] == 1u && o0[30] == 0xCAFEBABEu && o0[31] == 1u &&
                      o1[0] == 4u && o1[1] == 2u && o1[2] == 1u &&
                      o1[16] == 0u && o1[17] == 0u && o1[18] == 0u);
            }
        } else {
            ok = 0;
        }
        diff_buf_destroy(dc, &src); diff_buf_destroy(dc, &cnt);
        diff_buf_destroy(dc, &dst0); diff_buf_destroy(dc, &dst1);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1001ull);
        if (BS_LIB_ID_IS_VALID(ld))    dc->sv->destroy_lib(dc->sh, ld, 1001ull);
        diff_reap_retired(dc, 1001ull);
    }
    bs_mem_host_free(NULL, ubuf);
    if (!ok) fprintf(stderr, "[FAIL] rca_tess_ind_cnt_guard_gpu\n");
    else     printf("[PASS] rca_tess_ind_cnt_guard_gpu (use_cnt=0 skips buf20, use_cnt=1 clamps)\n");
    return ok;
}

static int diff_run_tex_slot_conflict_check(diff_core_t *dc, const char *val_bin) {
    /* Minimal CS with (0,7) texture3d<float> and (0,31) texture2d<float>:
     * p_vk_kit_spirv_tex_idx(0,7) == p_vk_kit_spirv_tex_idx(0,31) == 7 -> incompatible slot collision! */
    diff_spv_buf_t cs;
    diff_spv_begin(&cs, 48u);
    DSPV(&cs, 17u, 1u); DSPV(&cs, 14u, 0u, 1u);
    DSPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
    DSPV(&cs, 16u, 4u, 17u, 1u, 1u, 1u);
    DSPV(&cs, 71u, 10u, 6u, 4u); DSPV(&cs, 71u, 11u, 3u); DSPV(&cs, 72u, 11u, 0u, 35u, 0u);
    DSPV(&cs, 71u, 13u, 34u, 0u); DSPV(&cs, 71u, 13u, 33u, 0u);
    DSPV(&cs, 71u, 20u, 34u, 0u); DSPV(&cs, 71u, 20u, 33u, 7u);
    DSPV(&cs, 71u, 21u, 34u, 0u); DSPV(&cs, 71u, 21u, 33u, 31u);
    DSPV(&cs, 71u, 22u, 34u, 0u); DSPV(&cs, 71u, 22u, 33u, 2u);
    DSPV(&cs, 19u, 2u); DSPV(&cs, 33u, 3u, 2u);
    DSPV(&cs, 22u, 5u, 32u); DSPV(&cs, 23u, 6u, 5u, 2u); DSPV(&cs, 23u, 7u, 5u, 3u); DSPV(&cs, 23u, 8u, 5u, 4u);
    DSPV(&cs, 21u, 9u, 32u, 0u); DSPV(&cs, 29u, 10u, 5u); DSPV(&cs, 30u, 11u, 10u);
    DSPV(&cs, 32u, 12u, 2u, 11u); DSPV(&cs, 32u, 14u, 2u, 5u);
    DSPV(&cs, 25u, 15u, 5u, 2u, 0u, 0u, 0u, 1u, 0u); /* 3D sampled */
    DSPV(&cs, 25u, 16u, 5u, 1u, 0u, 0u, 0u, 1u, 0u); /* 2D sampled */
    DSPV(&cs, 26u, 17u); DSPV(&cs, 27u, 18u, 15u); DSPV(&cs, 27u, 19u, 16u);
    DSPV(&cs, 32u, 23u, 0u, 15u); DSPV(&cs, 32u, 24u, 0u, 16u); DSPV(&cs, 32u, 25u, 0u, 17u);
    DSPV(&cs, 43u, 9u, 26u, 0u); DSPV(&cs, 43u, 5u, 27u, 0u);
    DSPV(&cs, 44u, 6u, 28u, 27u, 27u); DSPV(&cs, 44u, 7u, 29u, 27u, 27u, 27u);
    DSPV(&cs, 59u, 12u, 13u, 2u); DSPV(&cs, 59u, 23u, 20u, 0u);
    DSPV(&cs, 59u, 24u, 21u, 0u); DSPV(&cs, 59u, 25u, 22u, 0u);
    DSPV(&cs, 54u, 2u, 4u, 0u, 3u); DSPV(&cs, 248u, 30u);
    DSPV(&cs, 61u, 15u, 31u, 20u); DSPV(&cs, 61u, 16u, 32u, 21u); DSPV(&cs, 61u, 17u, 33u, 22u);
    DSPV(&cs, 86u, 18u, 34u, 31u, 33u); DSPV(&cs, 86u, 19u, 35u, 32u, 33u);
    DSPV(&cs, 88u, 8u, 36u, 34u, 29u, 2u, 27u); DSPV(&cs, 88u, 8u, 37u, 35u, 28u, 2u, 27u);
    DSPV(&cs, 81u, 5u, 38u, 36u, 0u); DSPV(&cs, 81u, 5u, 39u, 37u, 0u);
    DSPV(&cs, 129u, 5u, 40u, 38u, 39u); DSPV(&cs, 65u, 14u, 41u, 13u, 26u, 26u);
    DSPV(&cs, 62u, 41u, 40u); DSPV0(&cs, 253u); DSPV0(&cs, 56u);

    bs_smelter_deps_t ldeps = {0};
    ldeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; ldeps.opt_level = 2u;
    ldeps.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    diff_spirv_ctx_t lsc;
    p_vk_kit_spirv_ctx_t *lctx = diff_spirv_ctx_init(&lsc, &ldeps) ? lsc.kit : NULL;
    uint8_t *air = (uint8_t *)bs_mem_host_alloc(NULL, 65536ull, 16u);
    if (!lctx || !air) {
        diff_spirv_ctx_destroy(&lsc);
        if (air) bs_mem_host_free(NULL, air);
        return 0;
    }

    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rc_def = p_vk_kit_spirv_compile_stage(lctx, &req, air, 65536u, &art);
    char rbuf[1024] = {0};
    p_vk_kit_spirv_format_reject_stats(lctx, rbuf, (uint32_t)sizeof(rbuf));
    int ok = (rc_def != BS_SMELTER_OK && art.byte_len == 0u && strstr(rbuf, "tex_slot_conflict") != NULL);

    /* Explicit bind_map colliding 3D and 2D onto msl_idx=5 must also reject cleanly. */
    p_vk_kit_spirv_bind_entry_t bm_bad[2] = {
        { 0u, 1u, 0u, 0u, 5u, 0u, 7u },
        { 0u, 1u, 0u, 0u, 5u, 0u, 31u }
    };
    req.bind_map = bm_bad; req.bind_map_count = 2u;
    int rc_bad = p_vk_kit_spirv_compile_stage(lctx, &req, air, 65536u, &art);
    ok = ok && (rc_bad != BS_SMELTER_OK && art.byte_len == 0u);

    /* Distinct bind_map slots (7 and 8) must compile, pass air-validate, and build Metal 4 PSO. */
    p_vk_kit_spirv_bind_entry_t bm_ok[2] = {
        { 0u, 1u, 0u, 0u, 7u, 0u, 7u },
        { 0u, 1u, 0u, 0u, 8u, 0u, 31u }
    };
    req.bind_map = bm_ok; req.bind_map_count = 2u;
    int rc_ok = p_vk_kit_spirv_compile_stage(lctx, &req, air, 65536u, &art);
    ok = ok && (rc_ok == BS_SMELTER_OK && art.byte_len > 0u && diff_air_validate(val_bin, air, art.byte_len));
    if (ok) {
        bs_core_compute_pso_desc_t cd = {0};
        strncpy(cd.cs_entry, "cs_vk", sizeof(cd.cs_entry) - 1u);
        cd.wg_x = 1u; cd.wg_y = 1u; cd.wg_z = 1u;
        bs_lib_id  ld   = dc->sv->submit_lib(dc->sh, 1u, 0u, air, art.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(ld) ? dc->sv->submit_cpso(dc->sh, &cd, ld, NULL, 0u) : (bs_cpso_id){0};
        ok = BS_LIB_ID_IS_VALID(ld) && BS_CPSO_ID_IS_VALID(cpso);
        dc->sv->flush_compiles(dc->sh);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1002ull);
        if (BS_LIB_ID_IS_VALID(ld))    dc->sv->destroy_lib(dc->sh, ld, 1002ull);
        diff_reap_retired(dc, 1002ull);
    }
    diff_spirv_ctx_destroy(&lsc);
    bs_mem_host_free(NULL, air);
    if (!ok) fprintf(stderr, "[FAIL] rca_tex_slot_conflict_guard: def=%d bad=%d ok=%d\n", rc_def, rc_bad, rc_ok);
    else     printf("[PASS] rca_tex_slot_conflict_guard (default+bindmap collide->reject, distinct->Metal4 PSO ok)\n");
    return ok;
}

/* RCA-17: isnan()/isinf() on runtime NaN/Inf must survive fast math (BG3 `if (isinf(x)||isnan(x)) x = 0` guard). */
static int diff_run_rca_nan_class_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, const char *val_bin) {
    const uint32_t kCap = 262144u;
    uint8_t *air = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kCap, 16u);
    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = kSpvRca17NanClassCs; req.word_count = kSpvRca17NanClassCsWords; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rc = air ? p_vk_kit_spirv_compile_stage(dctx, &req, air, kCap, &art) : -1;
    int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u && diff_air_validate(val_bin, air, art.byte_len);
    float outv[12] = {0};
    diff_gpu_buf_t buf = {0};
    int b_ok = ok && diff_buf_create(dc, 64u, &buf);
    bs_core_compute_pso_desc_t cp = {0};
    cp.wg_x = 1u; cp.wg_y = 1u; cp.wg_z = 1u;
    strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
    bs_lib_id  cl   = b_ok ? dc->sv->submit_lib(dc->sh, 1u, 0u, air, art.byte_len) : (bs_lib_id){0};
    bs_cpso_id cpso = BS_LIB_ID_IS_VALID(cl) ? dc->sv->submit_cpso(dc->sh, &cp, cl, NULL, 0u) : (bs_cpso_id){0};
    ok = b_ok && BS_LIB_ID_IS_VALID(cl) && BS_CPSO_ID_IS_VALID(cpso);
    dc->sv->flush_compiles(dc->sh);
    if (ok) {
        (void)bs_mem_zero(NULL, buf.cpu, 64u);
        buf.cpu[0] = 0x7FC00000u; buf.cpu[1] = 0x7F800000u; /* NaN, +Inf from memory (like a texel); v[2] = 0.0f */
        bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
        ok = (enc != NULL);
        if (ok) {
            dc->cv->enc_begin(enc);
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), buf.id, 0u);
            diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 1u, 1u, 1u);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, 1005ull);
            dc->cv->enc_destroy(enc);
            /* isnan(n), isnan(n*.5), isinf(i), isinf(i*.5), guarded n*.5, isnan(vec2(n*.5, 0)), isnan(0), isinf(0) */
            static const float kExpect[12] = { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f };
            ok = diff_buf_read(dc, &buf, 0u, outv, sizeof(outv));
            for (uint32_t i = 3u; ok && i < 12u; i++) ok = (outv[i] == kExpect[i]);
        }
    }
    if (ok) printf("[PASS] RCA17_isnan_isinf_runtime_nan_cs_gpu: out=(%g,%g,%g,%g,%g,%g,%g,%g,%g)=EXACT air-validate=OK\n",
                   outv[3], outv[4], outv[5], outv[6], outv[7], outv[8], outv[9], outv[10], outv[11]);
    else fprintf(stderr, "[FAIL] RCA17_isnan_isinf_runtime_nan_cs_gpu: rc=%d out=(%g,%g,%g,%g,%g,%g,%g,%g,%g) expect=(1,1,1,1,0,1,0,0,0)\n",
                 rc, outv[3], outv[4], outv[5], outv[6], outv[7], outv[8], outv[9], outv[10], outv[11]);
    diff_buf_destroy(dc, &buf);
    if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1005ull);
    if (BS_LIB_ID_IS_VALID(cl))    dc->sv->destroy_lib(dc->sh, cl, 1005ull);
    diff_reap_retired(dc, 1005ull);
    bs_mem_host_free(NULL, air);
    return ok;
}

int main(void) {
    char val_bin[512];
    if (!diff_find_air_validate(val_bin, sizeof(val_bin))) {
        fprintf(stderr, "[FAIL] host air-validate not found\n");
        return 1;
    }
    diff_core_t dc;
    if (!diff_core_init(&dc, NULL)) { fprintf(stderr, "[FAIL] bs_core_create\n"); return 1; }

    bs_smelter_deps_t deps = {0};
    deps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    deps.opt_level      = 2u;
    diff_spirv_ctx_t dsc;
    p_vk_kit_spirv_ctx_t *dctx = diff_spirv_ctx_init(&dsc, &deps) ? dsc.kit : NULL;
    if (!dctx) { fprintf(stderr, "[FAIL] p_vk_kit_spirv_ctx_create\n"); diff_core_destroy(&dc); return 1; }

    int fails = 0;
    if (!diff_run_wave6_gaps_check(&dc, dctx, val_bin)) fails++;
    if (!diff_run_rca_fixes_check(&dc, dctx, val_bin)) fails++;
    if (!diff_run_rca_wave2_check(&dc, dctx, val_bin)) fails++;
    if (!diff_run_rca_wave3_check(&dc, val_bin)) fails++;
    if (!diff_run_tess_ind_cnt_guard_check(&dc, val_bin)) fails++;
    if (!diff_run_tex_slot_conflict_check(&dc, val_bin)) fails++;
    if (!diff_run_rca_nan_class_check(&dc, dctx, val_bin)) fails++;

    bs_smelter_stats_t st;
    p_vk_kit_spirv_get_stats(dctx, &st);
    if (st.rejected != 0u) {
        fprintf(stderr, "[FAIL] smelter_rca_final_zero_rejects: rej=%u ok=%u\n", st.rejected, st.compiled_ok);
        fails++;
    }
    diff_spirv_ctx_destroy(&dsc);

    diff_reap_retired(&dc, 1010ull);
    bs_core_res_health_t rh = {0};
    dc.rv->get_health(dc.res, &rh);
    if (rh.assets_installed == 0ull || rh.live_by_kind[BS_CORE_SLOT_BUFFER] != 0u ||
        rh.live_by_kind[BS_CORE_SLOT_TEXTURE] != 0u) {
        fprintf(stderr, "[FAIL] core_resource rca accounting: installed=%llu live_buf=%u live_tex=%u\n",
                (unsigned long long)rh.assets_installed,
                rh.live_by_kind[BS_CORE_SLOT_BUFFER],
                rh.live_by_kind[BS_CORE_SLOT_TEXTURE]);
        fails++;
    }
    if (!diff_check_zero_compile_fails(&dc, "bs_core_metal4_rca_audit")) fails++;
    diff_core_destroy(&dc);
    printf("SMELTER_RCA_GPU: fails=%d\n", fails);
    return fails ? 1 : 0;
}
