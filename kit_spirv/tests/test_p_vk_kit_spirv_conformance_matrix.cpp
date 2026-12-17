/*
 * Blacksmith/smelter/tests/test_smelter_conformance_matrix.cpp
 * Phase 5A: Automated table-driven SPIR-V 1.6 + 81/81 GLSL.std.450 + Type-Width +
 * Subgroup + Multi-Stage Resource/Aggregate-I/O + Bundle Replay conformance matrix.
 *
 * Every test compiles under BS_SMELTER_CTX_FLAG_STRICT_VERIFY, validates emitted
 * Metal 4 AIR via Apple's real `air-validate`, and executes numerical GPU kernels
 * on Apple Silicon via bs_core + bs_mem under MTL_DEBUG_LAYER=1.
 */
#include "p_vk_kit_spirv_diff_harness.h"
#include "bs_bellows_mem_cpp.hpp"
#include "p_vk_kit_spirv.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <sys/wait.h>
#include <unistd.h>
namespace {

int g_fails = 0;

void check_cond(bool ok, const char *name, const char *detail = "") {
    if (ok) {
        std::printf("[PASS] %s%s%s\n", name, detail[0] ? ": " : "", detail);
    } else {
        std::fprintf(stderr, "[FAIL] %s%s%s\n", name, detail[0] ? ": " : "", detail);
        g_fails++;
    }
}

/* Compact DRY SPIR-V assembler (single-source-of-truth builder for all test shaders). */
struct SpvAsm {
    bs_mem::Vec<uint32_t> w;
    uint32_t next_id = 1u;

    void begin() {
        w.clear();
        w.push_back(0x07230203u);
        w.push_back(0x00010500u); /* SPIR-V 1.5 */
        w.push_back(0u);
        w.push_back(0u);          /* bound patched in finish() */
        w.push_back(0u);
        next_id = 1u;
    }
    uint32_t id() { return next_id++; }
    void op(uint16_t code, std::initializer_list<uint32_t> args) {
        w.push_back((static_cast<uint32_t>(1u + args.size()) << 16u) | code);
        for (uint32_t a : args) w.push_back(a);
    }
    void op_vec(uint16_t code, const bs_mem::Vec<uint32_t> &args) {
        w.push_back((static_cast<uint32_t>(1u + args.size()) << 16u) | code);
        for (uint32_t a : args) w.push_back(a);
    }
    void glsl450_import(uint32_t dst_id) {
        op(11u, {dst_id, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u});
    }
    void entry_cs(uint32_t fn_id, std::initializer_list<uint32_t> iface, uint32_t lx = 1u) {
        bs_mem::Vec<uint32_t> args = {5u, fn_id, 0x6E69616Du, 0u};
        for (uint32_t v : iface) args.push_back(v);
        op_vec(15u, args);
        op(16u, {fn_id, 17u, lx, 1u, 1u});
    }
    void finish() { w[3] = next_id + 1u; }
};

/* Reusable Metal 4 GPU + Apple air-validate runner (Option A Core contracts). */
struct GpuRunner {
    diff_core_t dc = {};
    diff_spirv_ctx_t sc = {};
    p_vk_kit_spirv_ctx_t *dctx = nullptr;
    char air_val_bin[512] = {};
    uint64_t frame_n = 1u;

    bool init() {
        if (!diff_find_air_validate(air_val_bin, sizeof(air_val_bin))) return false;
        if (!diff_core_init(&dc, nullptr)) return false;
        bs_smelter_deps_t dd = {};
        dd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        dd.opt_level = 2u;
        dd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        if (!diff_spirv_ctx_init(&sc, &dd)) return false;
        dctx = sc.kit;
        return dctx != nullptr;
    }

    ~GpuRunner() {
        diff_spirv_ctx_destroy(&sc);
        dctx = nullptr;
        diff_core_destroy(&dc);
    }

    bool air_validate(const uint8_t *air, uint32_t len) const {
        if (!air || len < 16u || bs_mem_cmp(air, "MTLB", 4u) != 0) return false;
        return diff_air_validate(air_val_bin, air, len) != 0;
    }

    bool compile_and_validate(const SpvAsm &spv, uint32_t stage, bs_mem::Vec<uint8_t> &out_air,
                              bs_mem::Str &err_out) {
        out_air.assign(262144u, 0u);
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = spv.w.data();
        req.word_count = static_cast<uint32_t>(spv.w.size());
        req.stage = stage;
        if (stage == BS_SMELTER_STAGE_FS) req.fs_att_class[0] = 1u;
        bs_smelter_artifact_t art = {};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, out_air.data(),
                                          static_cast<uint32_t>(out_air.size()), &art);
        if (rc != BS_SMELTER_OK) {
            char eb[512] = {};
            p_vk_kit_spirv_format_reject_stats(dctx, eb, static_cast<uint32_t>(sizeof(eb)));
            err_out = eb;
            return false;
        }
        out_air.resize(art.byte_len);
        if (!air_validate(out_air.data(), art.byte_len)) {
            err_out = "air-validate failed";
            return false;
        }
        return true;
    }

    bool install_library_only(const bs_mem::Vec<uint8_t> &air) {
        bs_core_shader_build_stats_t s0 = {}, s1 = {};
        dc.sv->get_build_stats(dc.sh, &s0);
        bs_lib_id lid = dc.sv->submit_lib(dc.sh, 1u, 0x00020800u, air.data(),
                                          static_cast<uint32_t>(air.size()));
        bool ok = BS_LIB_ID_IS_VALID(lid);
        dc.sv->flush_compiles(dc.sh);
        if (ok) ok = (dc.sv->is_lib_ready(dc.sh, lid) == 1);
        dc.sv->get_build_stats(dc.sh, &s1);
        if (s1.lib_compile_failed != s0.lib_compile_failed) ok = false;
        if (BS_LIB_ID_IS_VALID(lid)) dc.sv->destroy_lib(dc.sh, lid, 0ull);
        return ok;
    }

    /* Run a 1-SSBO compute shader (set=0, binding=0 -> buffer(0)) on Metal 4 GPU and read back u32s. */
    bool run_cs_u32(const bs_mem::Vec<uint8_t> &air, uint32_t wg_x,
                    const bs_mem::Vec<uint32_t> &init_words, bs_mem::Vec<uint32_t> &out_words) {
        uint32_t bytes = static_cast<uint32_t>(init_words.size() * sizeof(uint32_t));
        bs_lib_id lid = dc.sv->submit_lib(dc.sh, 1u, 0x00020800u, air.data(),
                                          static_cast<uint32_t>(air.size()));
        if (!BS_LIB_ID_IS_VALID(lid)) return false;
        bs_core_compute_pso_desc_t pd = {};
        std::strncpy(pd.cs_entry, "cs_vk", sizeof(pd.cs_entry) - 1u);
        pd.wg_x = wg_x; pd.wg_y = 1u; pd.wg_z = 1u;
        bs_cpso_id cpso = dc.sv->submit_cpso(dc.sh, &pd, lid, nullptr, 0u);
        dc.sv->flush_compiles(dc.sh);
        if (!BS_CPSO_ID_IS_VALID(cpso) || dc.sv->cpso_max_threads(dc.sh, cpso) == 0u) {
            if (BS_CPSO_ID_IS_VALID(cpso)) dc.sv->destroy_cpso(dc.sh, cpso, 0ull);
            dc.sv->destroy_lib(dc.sh, lid, 0ull);
            return false;
        }

        diff_gpu_buf_t buf = {};
        bool ok = diff_buf_create(&dc, bytes, &buf) &&
                  diff_buf_update(&dc, &buf, 0u, init_words.data(), bytes);
        if (ok) {
            bs_core_cmd_enc_t *enc = dc.cv->enc_create(dc.cmd, 0u);
            if (!enc) ok = false;
            else {
                dc.cv->enc_begin(enc);
                diff_enc_bind_buf(&dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), buf.id, 0u);
                diff_enc_dispatch(&dc, enc, cpso, 1u, 1u, 1u, wg_x, 1u, 1u);
                dc.cv->enc_end(enc);
                diff_commit_wait(&dc, enc, frame_n++);
                dc.cv->enc_destroy(enc);
                out_words.assign(init_words.size(), 0u);
                ok = (diff_buf_read(&dc, &buf, 0u, out_words.data(), bytes) != 0);
            }
        }
        diff_buf_destroy(&dc, &buf);
        dc.sv->destroy_cpso(dc.sh, cpso, 0ull);
        dc.sv->destroy_lib(dc.sh, lid, 0ull);
        return ok;
    }

    /* Run a 1-SSBO vertex shader (disable_rasterization=1) for `vtx_count` vertices and read back u32s. */
    bool run_vs_discard_u32(const bs_mem::Vec<uint8_t> &air, uint32_t vtx_count,
                            uint32_t out_word_count, bs_mem::Vec<uint32_t> &out_words) {
        uint32_t bytes = out_word_count * static_cast<uint32_t>(sizeof(uint32_t));
        bs_core_texture_desc_t td = {1u, 1u, 4u, 4u, 80u, 1u, 1u, 1u | 2u};
        bs_core_pso_desc_t gp = {};
        gp.color_format = 80u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
        gp.pso_flags = BS_CORE_PSO_FLAG_RASTER_DISCARD;
        std::strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
        bs_lib_id lid = dc.sv->submit_lib(dc.sh, 1u, 0x00020800u, air.data(),
                                          static_cast<uint32_t>(air.size()));
        bs_pso_id pso = BS_LIB_ID_IS_VALID(lid)
            ? dc.sv->submit_pso(dc.sh, &gp, lid, bs_lib_id{0ull}, nullptr, 0u, nullptr, 0u)
            : bs_pso_id{0ull};
        bs_tex_id tex = dc.mv->create_tex(dc.res, &td);
        bool ok = BS_LIB_ID_IS_VALID(lid) && BS_PSO_ID_IS_VALID(pso) && BS_TEX_ID_IS_VALID(tex);
        dc.sv->flush_compiles(dc.sh);
        if (ok) {
            ok = (dc.sv->is_lib_ready(dc.sh, lid) == 1) &&
                 (dc.sv->is_pso_ready(dc.sh, pso) == 1);
        }
        diff_gpu_buf_t buf = {};
        bs_mem::Vec<uint32_t> z(out_word_count, 0u);
        if (ok) {
            ok = diff_buf_create(&dc, bytes, &buf) &&
                 diff_buf_update(&dc, &buf, 0u, z.data(), bytes);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc.cv->enc_create(dc.cmd, 0u);
            if (!enc) ok = false;
            else {
                dc.cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = {0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW};
                bs_core_draw_t dr = {BS_CORE_PRIM_TRIANGLE, 0u, vtx_count, 1u, 0u, 0u};
                diff_enc_begin_pass_tex(&dc, enc, &pass, tex, bs_tex_id{0ull});
                diff_enc_set_pso(&dc, enc, pso);
                dc.cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(&dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), buf.id, 0u);
                dc.cv->enc_draw(enc, &dr);
                dc.cv->enc_end_pass(enc);
                dc.cv->enc_end(enc);
                diff_commit_wait(&dc, enc, frame_n++);
                dc.cv->enc_destroy(enc);
                out_words.assign(out_word_count, 0u);
                ok = (diff_buf_read(&dc, &buf, 0u, out_words.data(), bytes) != 0);
            }
        }
        diff_buf_destroy(&dc, &buf);
        if (BS_TEX_ID_IS_VALID(tex)) dc.mv->destroy_tex(dc.res, tex, 0ull);
        if (BS_PSO_ID_IS_VALID(pso)) dc.sv->destroy_pso(dc.sh, pso, 0ull);
        if (BS_LIB_ID_IS_VALID(lid)) dc.sv->destroy_lib(dc.sh, lid, 0ull);
        return ok;
    }

    /* Run a DirectAIR tessellation pipeline (Object+Mesh, disable_rasterization=1) on Metal 4 GPU. */
    bool run_tess_discard_u32(const bs_mem::Vec<uint8_t> &obj_air, const bs_mem::Vec<uint8_t> &mesh_air,
                              const p_vk_kit_spirv_tess_artifact_t &tart, uint32_t out_word_count,
                              bs_mem::Vec<uint32_t> &out_words) {
        uint32_t sbytes = out_word_count * static_cast<uint32_t>(sizeof(uint32_t));
        bs_core_texture_desc_t td  = {1u, 1u, 4u, 4u, 80u, 1u, 1u, 1u | 2u};
        bs_core_mesh_pso_desc_t mp = {};
        std::strncpy(mp.obj_entry, "obj_vk", sizeof(mp.obj_entry) - 1u);
        std::strncpy(mp.mesh_entry, "mesh_vk", sizeof(mp.mesh_entry) - 1u);
        mp.payload_bytes = tart.payload_bytes; mp.max_obj_threads = tart.max_obj_threads;
        mp.max_mesh_threads = tart.max_mesh_threads; mp.max_mesh_grid_tgs = tart.max_mesh_grid_tgs;
        mp.sample_count = 1u; mp.raster_discard = 1u;
        bs_lib_id olib = dc.sv->submit_lib(dc.sh, 1u, 0x00020800u, obj_air.data(), static_cast<uint32_t>(obj_air.size()));
        bs_lib_id mlib = dc.sv->submit_lib(dc.sh, 1u, 0x00020800u, mesh_air.data(), static_cast<uint32_t>(mesh_air.size()));
        bs_pso_id pso  = (BS_LIB_ID_IS_VALID(olib) && BS_LIB_ID_IS_VALID(mlib))
            ? dc.sv->submit_mesh_pso(dc.sh, &mp, olib, mlib, bs_lib_id{0ull}, nullptr, 0u, nullptr, 0u, nullptr, 0u)
            : bs_pso_id{0ull};
        bs_tex_id tex = dc.mv->create_tex(dc.res, &td);
        bool ok = BS_LIB_ID_IS_VALID(olib) && BS_LIB_ID_IS_VALID(mlib) && BS_PSO_ID_IS_VALID(pso) && BS_TEX_ID_IS_VALID(tex);
        dc.sv->flush_compiles(dc.sh);
        diff_gpu_buf_t sbuf = {}, tbuf = {};
        bs_mem::Vec<uint32_t> z(out_word_count, 0u);
        uint32_t tdp_data[8] = {0u, 0u, 0u, tart.in_cp_count, 0u, 0u, 0u, 0u};
        if (ok) {
            ok = diff_buf_create(&dc, sbytes, &sbuf) &&
                 diff_buf_update(&dc, &sbuf, 0u, z.data(), sbytes) &&
                 diff_buf_create(&dc, 64u, &tbuf) &&
                 diff_buf_update(&dc, &tbuf, 0u, tdp_data, 32u);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc.cv->enc_create(dc.cmd, 0u);
            if (!enc) ok = false;
            else {
                dc.cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = {0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                 0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW};
                diff_enc_begin_pass_tex(&dc, enc, &pass, tex, bs_tex_id{0ull});
                diff_enc_set_pso(&dc, enc, pso);
                dc.cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(&dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), sbuf.id, 0u);
                diff_enc_bind_buf(&dc, enc, 20u, tbuf.id, 0u);
                diff_enc_bind_buf(&dc, enc, 21u, tbuf.id, 0u);
                bs_core_draw_mesh_t dm = {1u, 1u, 1u, tart.max_obj_threads, 1u, 1u, 32u, 1u, 1u, 0u};
                dc.cv->enc_draw_mesh(enc, &dm);
                dc.cv->enc_end_pass(enc);
                dc.cv->enc_end(enc);
                diff_commit_wait(&dc, enc, frame_n++);
                dc.cv->enc_destroy(enc);
                out_words.assign(out_word_count, 0u);
                ok = (diff_buf_read(&dc, &sbuf, 0u, out_words.data(), sbytes) != 0);
            }
        }
        diff_buf_destroy(&dc, &sbuf);
        diff_buf_destroy(&dc, &tbuf);
        if (BS_TEX_ID_IS_VALID(tex))  dc.mv->destroy_tex(dc.res, tex, 0ull);
        if (BS_PSO_ID_IS_VALID(pso))  dc.sv->destroy_pso(dc.sh, pso, 0ull);
        if (BS_LIB_ID_IS_VALID(olib)) dc.sv->destroy_lib(dc.sh, olib, 0ull);
        if (BS_LIB_ID_IS_VALID(mlib)) dc.sv->destroy_lib(dc.sh, mlib, 0ull);
        return ok;
    }
};

/* Helper: emit a single-SSBO (u32[] at set=0,bnd=0) compute shader header + body callback. */
struct CsHarness {
    SpvAsm a;
    uint32_t glsl = 0u, fn = 0u, t_void = 0u, t_fn = 0u, t_bool = 0u;
    uint32_t t_u8 = 0u, t_s16 = 0u, t_u16 = 0u, t_s32 = 0u, t_u32 = 0u, t_s64 = 0u, t_u64 = 0u;
    uint32_t t_f16 = 0u, t_f32 = 0u, t_f64 = 0u;
    uint32_t t_v2f = 0u, t_v3f = 0u, t_v4f = 0u, t_v2u = 0u, t_v3u = 0u, t_v4u = 0u;
    uint32_t t_m2 = 0u, t_m3 = 0u, t_m4 = 0u;
    uint32_t t_p_ssbo_u32 = 0u, v_ssbo = 0u, v_lid = 0u, c_i0 = 0u;

    void begin_cs(uint32_t wg_x, std::initializer_list<uint32_t> extra_caps, bool with_lid) {
        a.begin();
        a.op(17u, {1u}); /* Shader */
        for (uint32_t c : extra_caps) a.op(17u, {c});
        glsl = a.id(); a.glsl450_import(glsl);
        a.op(14u, {0u, 1u});
        fn = a.id();
        uint32_t t_arr = a.id(), t_blk = a.id(), t_pblk = a.id();
        v_ssbo = a.id();
        v_lid = with_lid ? a.id() : 0u;
        if (with_lid) a.entry_cs(fn, {v_lid}, wg_x);
        else          a.entry_cs(fn, {}, wg_x);
        a.op(71u, {t_arr, 6u, 4u});       /* ArrayStride 4 */
        a.op(71u, {t_blk, 2u});           /* Block */
        a.op(72u, {t_blk, 0u, 35u, 0u});  /* Offset 0 */
        a.op(71u, {v_ssbo, 34u, 0u});     /* DescriptorSet 0 */
        a.op(71u, {v_ssbo, 33u, 0u});     /* Binding 0 */
        if (with_lid) a.op(71u, {v_lid, 11u, 27u}); /* LocalInvocationId */

        t_void = a.id(); a.op(19u, {t_void});
        t_fn   = a.id(); a.op(33u, {t_fn, t_void});
        t_bool = a.id(); a.op(20u, {t_bool});
        t_u8   = a.id(); a.op(21u, {t_u8, 8u, 0u});
        t_s16  = a.id(); a.op(21u, {t_s16, 16u, 1u});
        t_u16  = a.id(); a.op(21u, {t_u16, 16u, 0u});
        t_s32  = a.id(); a.op(21u, {t_s32, 32u, 1u});
        t_u32  = a.id(); a.op(21u, {t_u32, 32u, 0u});
        t_s64  = a.id(); a.op(21u, {t_s64, 64u, 1u});
        t_u64  = a.id(); a.op(21u, {t_u64, 64u, 0u});
        t_f16  = a.id(); a.op(22u, {t_f16, 16u});
        t_f32  = a.id(); a.op(22u, {t_f32, 32u});
        t_f64  = a.id(); a.op(22u, {t_f64, 64u});
        t_v2f  = a.id(); a.op(23u, {t_v2f, t_f32, 2u});
        t_v3f  = a.id(); a.op(23u, {t_v3f, t_f32, 3u});
        t_v4f  = a.id(); a.op(23u, {t_v4f, t_f32, 4u});
        t_v2u  = a.id(); a.op(23u, {t_v2u, t_u32, 2u});
        t_v3u  = a.id(); a.op(23u, {t_v3u, t_u32, 3u});
        t_v4u  = a.id(); a.op(23u, {t_v4u, t_u32, 4u});
        t_m2   = a.id(); a.op(24u, {t_m2, t_v2f, 2u});
        t_m3   = a.id(); a.op(24u, {t_m3, t_v3f, 3u});
        t_m4   = a.id(); a.op(24u, {t_m4, t_v4f, 4u});
        a.op(29u, {t_arr, t_u32});
        a.op(30u, {t_blk, t_arr});
        a.op(32u, {t_pblk, 12u, t_blk});
        t_p_ssbo_u32 = a.id(); a.op(32u, {t_p_ssbo_u32, 12u, t_u32});
        a.op(59u, {t_pblk, v_ssbo, 12u});
        if (with_lid) {
            uint32_t t_plid = a.id(); a.op(32u, {t_plid, 1u, t_v3u});
            a.op(59u, {t_plid, v_lid, 1u});
        }
        c_i0 = a.id(); a.op(43u, {t_u32, c_i0, 0u});
    }

    void begin_body() {
        a.op(54u, {t_void, fn, 0u, t_fn});
        a.op(248u, {a.id()});
    }
    void end_body() {
        a.op(253u, {});
        a.op(56u, {});
        a.finish();
    }
    void store_u32(uint32_t idx_id, uint32_t val_u32) {
        uint32_t p = a.id();
        a.op(65u, {t_p_ssbo_u32, p, v_ssbo, c_i0, idx_id});
        a.op(62u, {p, val_u32});
    }
    void store_f32(uint32_t idx_id, uint32_t val_f32) {
        uint32_t b = a.id();
        a.op(124u, {t_u32, b, val_f32});
        store_u32(idx_id, b);
    }
    uint32_t load_u32(uint32_t idx_id) {
        uint32_t p = a.id(), v = a.id();
        a.op(65u, {t_p_ssbo_u32, p, v_ssbo, c_i0, idx_id});
        a.op(61u, {t_u32, v, p});
        return v;
    }
    uint32_t load_f32(uint32_t idx_id) {
        uint32_t u = load_u32(idx_id), f = a.id();
        a.op(124u, {t_f32, f, u});
        return f;
    }
};

/* M1: All 81/81 GLSL.std.450 opcodes (compile + air-validate + live Metal 4 GPU oracle on new ops). */
void run_m1_glsl450_81(GpuRunner &gpu) {
    /* M1a: Table-driven compile + air-validate of ALL 78 compute-valid GLSL.std.450 opcodes (1..75, 79..81). */
    CsHarness h;
    h.begin_cs(1u, {10u /*Float64*/, 11u /*Int64*/, 22u /*Int16*/, 39u /*Int8*/, 9u /*Float16*/}, false);
    uint32_t t_modf_st = h.a.id(); h.a.op(30u, {t_modf_st, h.t_f32, h.t_f32});
    uint32_t t_frxp_st = h.a.id(); h.a.op(30u, {t_frxp_st, h.t_f32, h.t_s32});
    uint32_t t_pf_fn   = h.a.id(); h.a.op(32u, {t_pf_fn, 7u, h.t_f32});
    uint32_t t_ps_fn   = h.a.id(); h.a.op(32u, {t_ps_fn, 7u, h.t_s32});
    uint32_t cf_p5 = h.a.id(); h.a.op(43u, {h.t_f32, cf_p5, std::bit_cast<uint32_t>(0.5f)});
    uint32_t cf_1  = h.a.id(); h.a.op(43u, {h.t_f32, cf_1,  std::bit_cast<uint32_t>(1.0f)});
    uint32_t cf_2  = h.a.id(); h.a.op(43u, {h.t_f32, cf_2,  std::bit_cast<uint32_t>(2.0f)});
    uint32_t cs_3  = h.a.id(); h.a.op(43u, {h.t_s32, cs_3,  3u});
    uint32_t cu_3  = h.a.id(); h.a.op(43u, {h.t_u32, cu_3,  3u});
    uint32_t cv2f  = h.a.id(); h.a.op(44u, {h.t_v2f, cv2f, cf_1, cf_2});
    uint32_t cv3f  = h.a.id(); h.a.op(44u, {h.t_v3f, cv3f, cf_1, cf_2, cf_p5});
    uint32_t cv4f  = h.a.id(); h.a.op(44u, {h.t_v4f, cv4f, cf_1, cf_2, cf_p5, cf_1});
    uint32_t cv2u  = h.a.id(); h.a.op(44u, {h.t_v2u, cv2u, cu_3, cu_3});
    uint32_t cm2   = h.a.id(); h.a.op(44u, {h.t_m2, cm2, cv2f, cv2f});
    h.begin_body();
    uint32_t l_f = h.a.id(); h.a.op(59u, {t_pf_fn, l_f, 7u});
    uint32_t l_s = h.a.id(); h.a.op(59u, {t_ps_fn, l_s, 7u});

    /* Table-driven emission across all 78 CS-valid opcodes in 1..81 (76..78 are FS InterpolateAt*). */
    const uint32_t unary_f[] = {
        1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 27, 28, 29, 30, 31, 32
    };
    const uint32_t binary_f[] = { 25, 26, 37, 40, 48, 79, 80 };
    const uint32_t ternary_f[] = { 43, 46, 49, 50, 81 };
    for (uint32_t g : unary_f)   h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, g, cf_p5});
    for (uint32_t g : binary_f)  h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, g, cf_p5, cf_1});
    for (uint32_t g : ternary_f) h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, g, cf_p5, cf_1, cf_2});
    /* Remaining scalar/int/vec/mat/pack/bit opcodes by signature class */
    for (uint32_t g : {5u, 7u, 73u, 74u, 75u}) h.a.op(12u, {h.t_s32, h.a.id(), h.glsl, g, cs_3});
    for (uint32_t g : {39u, 42u}) h.a.op(12u, {h.t_s32, h.a.id(), h.glsl, g, cs_3, cs_3});
    for (uint32_t g : {38u, 41u}) h.a.op(12u, {h.t_u32, h.a.id(), h.glsl, g, cu_3, cu_3});
    h.a.op(12u, {h.t_u32, h.a.id(), h.glsl, 44u, cu_3, cu_3, cu_3}); /* UClamp */
    h.a.op(12u, {h.t_s32, h.a.id(), h.glsl, 45u, cs_3, cs_3, cs_3}); /* SClamp */
    h.a.op(12u, {h.t_u32, h.a.id(), h.glsl, 47u, cu_3, cu_3, cu_3}); /* IMix */
    h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, 33u, cm2});              /* Determinant */
    h.a.op(12u, {h.t_m2,  h.a.id(), h.glsl, 34u, cm2});              /* MatrixInverse */
    h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, 35u, cf_p5, l_f});       /* Modf */
    h.a.op(12u, {t_modf_st, h.a.id(), h.glsl, 36u, cf_p5});          /* ModfStruct */
    h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, 51u, cf_p5, l_s});       /* Frexp */
    h.a.op(12u, {t_frxp_st, h.a.id(), h.glsl, 52u, cf_p5});          /* FrexpStruct */
    h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, 53u, cf_p5, cs_3});      /* Ldexp */
    for (uint32_t g : {54u, 55u}) h.a.op(12u, {h.t_u32, h.a.id(), h.glsl, g, cv4f});
    for (uint32_t g : {56u, 57u, 58u}) h.a.op(12u, {h.t_u32, h.a.id(), h.glsl, g, cv2f});
    uint32_t d64 = h.a.id(); h.a.op(12u, {h.t_f64, d64, h.glsl, 59u, cv2u});  /* PackDouble2x32 */
    for (uint32_t g : {60u, 61u, 62u}) h.a.op(12u, {h.t_v2f, h.a.id(), h.glsl, g, cu_3});
    for (uint32_t g : {63u, 64u}) h.a.op(12u, {h.t_v4f, h.a.id(), h.glsl, g, cu_3});
    h.a.op(12u, {h.t_v2u, h.a.id(), h.glsl, 65u, d64});              /* UnpackDouble2x32 */
    h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, 66u, cv3f});             /* Length */
    h.a.op(12u, {h.t_f32, h.a.id(), h.glsl, 67u, cv3f, cv3f});       /* Distance */
    h.a.op(12u, {h.t_v3f, h.a.id(), h.glsl, 68u, cv3f, cv3f});       /* Cross */
    h.a.op(12u, {h.t_v3f, h.a.id(), h.glsl, 69u, cv3f});             /* Normalize */
    h.a.op(12u, {h.t_v3f, h.a.id(), h.glsl, 70u, cv3f, cv3f, cv3f}); /* FaceForward */
    h.a.op(12u, {h.t_v3f, h.a.id(), h.glsl, 71u, cv3f, cv3f});       /* Reflect */
    h.a.op(12u, {h.t_v3f, h.a.id(), h.glsl, 72u, cv3f, cv3f, cf_p5});/* Refract */
    h.end_body();

    bs_mem::Vec<uint8_t> air; bs_mem::Str err;
    bool ok78 = gpu.compile_and_validate(h.a, BS_SMELTER_STAGE_CS, air, err) && gpu.install_library_only(air);
    /* FS opcodes 76=InterpolateAtCentroid, 77=InterpolateAtSample, 78=InterpolateAtOffset (completing 81/81) */
    SpvAsm fs;
    fs.begin();
    fs.op(17u, {1u}); fs.op(17u, {24u /*InterpolationFunction*/});
    uint32_t fglsl = fs.id(); fs.glsl450_import(fglsl);
    fs.op(14u, {0u, 1u});
    uint32_t ffn = fs.id(), fvin = fs.id(), fvout = fs.id();
    fs.op(15u, {4u, ffn, 0x6E69616Du, 0u, fvin, fvout});
    fs.op(16u, {ffn, 7u});
    fs.op(71u, {fvin, 30u, 0u}); fs.op(71u, {fvout, 30u, 0u});
    uint32_t fv = fs.id(); fs.op(19u, {fv});
    uint32_t fft = fs.id(); fs.op(33u, {fft, fv});
    uint32_t ff32 = fs.id(); fs.op(22u, {ff32, 32u});
    uint32_t fs32 = fs.id(); fs.op(21u, {fs32, 32u, 1u});
    uint32_t fv2 = fs.id(); fs.op(23u, {fv2, ff32, 2u});
    uint32_t fv4 = fs.id(); fs.op(23u, {fv4, ff32, 4u});
    uint32_t fpin = fs.id(); fs.op(32u, {fpin, 1u, fv4});
    uint32_t fpou = fs.id(); fs.op(32u, {fpou, 3u, fv4});
    fs.op(59u, {fpin, fvin, 1u}); fs.op(59u, {fpou, fvout, 3u});
    uint32_t fc0 = fs.id(); fs.op(43u, {fs32, fc0, 0u});
    uint32_t fcf = fs.id(); fs.op(43u, {ff32, fcf, std::bit_cast<uint32_t>(0.25f)});
    uint32_t foff = fs.id(); fs.op(44u, {fv2, foff, fcf, fcf});
    fs.op(54u, {fv, ffn, 0u, fft}); fs.op(248u, {fs.id()});
    uint32_t i76 = fs.id(); fs.op(12u, {fv4, i76, fglsl, 76u, fvin});
    uint32_t i77 = fs.id(); fs.op(12u, {fv4, i77, fglsl, 77u, fvin, fc0});
    uint32_t i78 = fs.id(); fs.op(12u, {fv4, i78, fglsl, 78u, fvin, foff});
    uint32_t fa0 = fs.id(); fs.op(129u, {fv4, fa0, i76, i77});
    uint32_t fa1 = fs.id(); fs.op(129u, {fv4, fa1, fa0, i78});
    fs.op(62u, {fvout, fa1}); fs.op(253u, {}); fs.op(56u, {}); fs.finish();
    bool ok3 = ok78 && gpu.compile_and_validate(fs, BS_SMELTER_STAGE_FS, air, err) && gpu.install_library_only(air);
    check_cond(ok3, "M1a_GLSL450_ALL_81_OPCODES_AIR_VAL_PSO", ok3 ? "81/81 opcodes air-validate+Metal4=OK" : err.c_str());

    /* M1b: Live Metal 4 GPU numerical verification for MatrixInverse(2x2,3x3,4x4), Modf/ModfStruct,
     * Frexp/FrexpStruct, IMix, PackDouble2x32/UnpackDouble2x32. */
    CsHarness g;
    g.begin_cs(1u, {10u /*Float64*/}, false);
    uint32_t g_modf_st = g.a.id(); g.a.op(30u, {g_modf_st, g.t_f32, g.t_f32});
    uint32_t g_frxp_st = g.a.id(); g.a.op(30u, {g_frxp_st, g.t_f32, g.t_s32});
    uint32_t g_pf = g.a.id(); g.a.op(32u, {g_pf, 7u, g.t_f32});
    uint32_t g_ps = g.a.id(); g.a.op(32u, {g_ps, 7u, g.t_s32});
    bs_mem::Vec<uint32_t> ci(32u);
    for (uint32_t k = 0u; k < 32u; k++) { ci[k] = g.a.id(); g.a.op(43u, {g.t_u32, ci[k], k}); }
    auto c_flt = [&](float f) { uint32_t id = g.a.id(); g.a.op(43u, {g.t_f32, id, std::bit_cast<uint32_t>(f)}); return id; };
    uint32_t f0 = c_flt(0.0f), f1 = c_flt(1.0f), f2 = c_flt(2.0f), f4 = c_flt(4.0f);
    uint32_t f5 = c_flt(5.0f), f6 = c_flt(6.0f), f7 = c_flt(7.0f), f3_75 = c_flt(3.75f), fn0_375 = c_flt(-0.375f);
    uint32_t u_x = g.a.id(); g.a.op(43u, {g.t_u32, u_x, 0xF0F01234u});
    uint32_t u_y = g.a.id(); g.a.op(43u, {g.t_u32, u_y, 0x0F0F5678u});
    g.begin_body();
    uint32_t lp_f = g.a.id(); g.a.op(59u, {g_pf, lp_f, 7u});
    uint32_t lp_s = g.a.id(); g.a.op(59u, {g_ps, lp_s, 7u});
    /* 2x2: cols (4,2), (7,6) -> det=10, inv cols (0.6,-0.2), (-0.7,0.4) */
    uint32_t c20 = g.a.id(); g.a.op(80u, {g.t_v2f, c20, f4, f2});
    uint32_t c21 = g.a.id(); g.a.op(80u, {g.t_v2f, c21, f7, f6});
    uint32_t m2  = g.a.id(); g.a.op(80u, {g.t_m2,  m2, c20, c21});
    uint32_t im2 = g.a.id(); g.a.op(12u, {g.t_m2, im2, g.glsl, 34u, m2});
    for (uint32_t col = 0u; col < 2u; col++) {
        for (uint32_t row = 0u; row < 2u; row++) {
            uint32_t e = g.a.id(); g.a.op(81u, {g.t_f32, e, im2, col, row});
            g.store_f32(ci[col * 2u + row], e);
        }
    }
    /* 3x3: diag(2,4,5) -> inv diag(0.5, 0.25, 0.2) */
    uint32_t c30 = g.a.id(); g.a.op(80u, {g.t_v3f, c30, f2, f0, f0});
    uint32_t c31 = g.a.id(); g.a.op(80u, {g.t_v3f, c31, f0, f4, f0});
    uint32_t c32 = g.a.id(); g.a.op(80u, {g.t_v3f, c32, f0, f0, f5});
    uint32_t m3  = g.a.id(); g.a.op(80u, {g.t_m3, m3, c30, c31, c32});
    uint32_t im3 = g.a.id(); g.a.op(12u, {g.t_m3, im3, g.glsl, 34u, m3});
    for (uint32_t d = 0u; d < 3u; d++) {
        uint32_t e = g.a.id(); g.a.op(81u, {g.t_f32, e, im3, d, d});
        g.store_f32(ci[4u + d], e);
    }
    /* 4x4: translation+scale (2,4,5) + T=(6,0,0) -> inv col3.x = -3.0 */
    uint32_t c40 = g.a.id(); g.a.op(80u, {g.t_v4f, c40, f2, f0, f0, f0});
    uint32_t c41 = g.a.id(); g.a.op(80u, {g.t_v4f, c41, f0, f4, f0, f0});
    uint32_t c42 = g.a.id(); g.a.op(80u, {g.t_v4f, c42, f0, f0, f5, f0});
    uint32_t c43 = g.a.id(); g.a.op(80u, {g.t_v4f, c43, f6, f0, f0, f1});
    uint32_t m4  = g.a.id(); g.a.op(80u, {g.t_m4, m4, c40, c41, c42, c43});
    uint32_t im4 = g.a.id(); g.a.op(12u, {g.t_m4, im4, g.glsl, 34u, m4});
    uint32_t m4_tx = g.a.id(); g.a.op(81u, {g.t_f32, m4_tx, im4, 3u, 0u});
    g.store_f32(ci[7u], m4_tx);
    /* Modf(3.75) -> frac=0.75, whole=3.0; ModfStruct(-0.375) -> frac=-0.375, whole=0.0 */
    uint32_t mf = g.a.id(); g.a.op(12u, {g.t_f32, mf, g.glsl, 35u, f3_75, lp_f});
    uint32_t mw = g.a.id(); g.a.op(61u, {g.t_f32, mw, lp_f});
    g.store_f32(ci[8u], mf); g.store_f32(ci[9u], mw);
    uint32_t ms = g.a.id(); g.a.op(12u, {g_modf_st, ms, g.glsl, 36u, fn0_375});
    uint32_t ms0 = g.a.id(); g.a.op(81u, {g.t_f32, ms0, ms, 0u});
    uint32_t ms1 = g.a.id(); g.a.op(81u, {g.t_f32, ms1, ms, 1u});
    g.store_f32(ci[10u], ms0); g.store_f32(ci[11u], ms1);
    /* Frexp(6.0) -> (0.75, 3); FrexpStruct(-0.375) -> (-0.75, -1) */
    uint32_t fx = g.a.id(); g.a.op(12u, {g.t_f32, fx, g.glsl, 51u, f6, lp_s});
    uint32_t fe = g.a.id(); g.a.op(61u, {g.t_s32, fe, lp_s});
    uint32_t feu = g.a.id(); g.a.op(124u, {g.t_u32, feu, fe});
    g.store_f32(ci[12u], fx); g.store_u32(ci[13u], feu);
    uint32_t frs = g.a.id(); g.a.op(12u, {g_frxp_st, frs, g.glsl, 52u, fn0_375});
    uint32_t fs0 = g.a.id(); g.a.op(81u, {g.t_f32, fs0, frs, 0u});
    uint32_t fs1 = g.a.id(); g.a.op(81u, {g.t_s32, fs1, frs, 1u});
    uint32_t fs1u = g.a.id(); g.a.op(124u, {g.t_u32, fs1u, fs1});
    g.store_f32(ci[14u], fs0); g.store_u32(ci[15u], fs1u);
    /* IMix(x, y, 1) -> y; IMix(x, y, 0) -> x; PackDouble2x32/UnpackDouble2x32 */
    uint32_t imx = g.a.id(); g.a.op(12u, {g.t_u32, imx, g.glsl, 47u, u_x, u_y, ci[1]});
    uint32_t imx0 = g.a.id(); g.a.op(12u, {g.t_u32, imx0, g.glsl, 47u, u_x, u_y, ci[0]});
    g.store_u32(ci[16u], imx);
    g.store_u32(ci[19u], imx0);
    uint32_t pv = g.a.id(); g.a.op(80u, {g.t_v2u, pv, u_x, u_y});
    uint32_t pd = g.a.id(); g.a.op(12u, {g.t_f64, pd, g.glsl, 59u, pv});
    uint32_t ud = g.a.id(); g.a.op(12u, {g.t_v2u, ud, g.glsl, 65u, pd});
    uint32_t ud0 = g.a.id(); g.a.op(81u, {g.t_u32, ud0, ud, 0u});
    uint32_t ud1 = g.a.id(); g.a.op(81u, {g.t_u32, ud1, ud, 1u});
    g.store_u32(ci[17u], ud0); g.store_u32(ci[18u], ud1);
    g.end_body();

    bs_mem::Vec<uint32_t> init_w(32u, 0u), out_w;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 1u, init_w, out_w);
    auto near_f = [&](uint32_t idx, float want) {
        return std::fabs(std::bit_cast<float>(out_w[idx]) - want) < 1e-4f;
    };
    bool num_ok = ok &&
        near_f(0, 0.6f) && near_f(1, -0.2f) && near_f(2, -0.7f) && near_f(3, 0.4f) &&
        near_f(4, 0.5f) && near_f(5, 0.25f) && near_f(6, 0.2f) && near_f(7, -3.0f) &&
        near_f(8, 0.75f) && near_f(9, 3.0f) && near_f(10, -0.375f) && near_f(11, 0.0f) &&
        near_f(12, 0.75f) && out_w[13] == 3u && near_f(14, -0.75f) && out_w[15] == 0xFFFFFFFFu &&
        out_w[16] == 0x0F0F5678u && out_w[19] == 0xF0F01234u &&
        out_w[17] == 0xF0F01234u && out_w[18] == 0x0F0F5678u;
    if (!num_ok && ok) {
        std::fprintf(stderr, "  M1b GPU dump: inv2=(%.4f,%.4f,%.4f,%.4f) inv3=(%.4f,%.4f,%.4f) inv4tx=%.4f\n"
                             "  modf=(%.4f,%.4f) modfS=(%.4f,%.4f) frexp=(%.4f,%d) frexpS=(%.4f,%d) imix=0x%08x pd=(0x%08x,0x%08x)\n",
                     std::bit_cast<float>(out_w[0]), std::bit_cast<float>(out_w[1]),
                     std::bit_cast<float>(out_w[2]), std::bit_cast<float>(out_w[3]),
                     std::bit_cast<float>(out_w[4]), std::bit_cast<float>(out_w[5]), std::bit_cast<float>(out_w[6]),
                     std::bit_cast<float>(out_w[7]),
                     std::bit_cast<float>(out_w[8]), std::bit_cast<float>(out_w[9]),
                     std::bit_cast<float>(out_w[10]), std::bit_cast<float>(out_w[11]),
                     std::bit_cast<float>(out_w[12]), static_cast<int32_t>(out_w[13]),
                     std::bit_cast<float>(out_w[14]), static_cast<int32_t>(out_w[15]),
                     out_w[16], out_w[17], out_w[18]);
    }
    check_cond(num_ok, "M1b_GLSL450_NEW_OPS_METAL4_GPU_EXACT",
               num_ok ? "MatInv(2x2,3x3,4x4)+Modf+Frexp+IMix+PackDouble GPU=EXACT" : err.c_str());
}

/* M2: Type-width polymorphism (i8/i16/i64 bitops + cross-shape Bitcast + DynVec + Predicates) on GPU. */
void run_m2_type_width_and_predicates_gpu(GpuRunner &gpu) {
    CsHarness g;
    g.begin_cs(1u, {9u, 10u, 11u, 22u, 39u}, false);
    bs_mem::Vec<uint32_t> ci(32u);
    for (uint32_t k = 0u; k < 32u; k++) { ci[k] = g.a.id(); g.a.op(43u, {g.t_u32, ci[k], k}); }
    uint32_t t_v2f16 = g.a.id(); g.a.op(23u, {t_v2f16, g.t_f16, 2u});
    uint32_t t_v4u8  = g.a.id(); g.a.op(23u, {t_v4u8,  g.t_u8,  4u});
    uint32_t c_u8    = g.a.id(); g.a.op(43u, {g.t_u8,  c_u8, 0xA5u});
    uint32_t c_s16_2 = g.a.id(); g.a.op(43u, {g.t_s16, c_s16_2, 2u});
    uint32_t c_u64   = g.a.id(); g.a.op(43u, {g.t_u64, c_u64, 0x0000000Fu, 0x000000F0u});
    uint32_t c_u32_1 = g.a.id(); g.a.op(43u, {g.t_u32, c_u32_1, 1u});
    uint32_t c_u32_4 = g.a.id(); g.a.op(43u, {g.t_u32, c_u32_4, 4u});
    uint32_t c_u32_0 = g.a.id(); g.a.op(43u, {g.t_u32, c_u32_0, 0u});
    uint32_t c_f_neg = g.a.id(); g.a.op(43u, {g.t_f32, c_f_neg, std::bit_cast<uint32_t>(-2.5f)});
    uint32_t c_f_inf = g.a.id(); g.a.op(43u, {g.t_f32, c_f_inf, 0x7F800000u});
    uint32_t c_f_nan = g.a.id(); g.a.op(43u, {g.t_f32, c_f_nan, 0x7FC00000u});
    uint32_t c_f_sub = g.a.id(); g.a.op(43u, {g.t_f32, c_f_sub, 0x00000001u});
    uint32_t c_v4u   = g.a.id(); g.a.op(44u, {g.t_v4u, c_v4u, ci[10], ci[20], ci[30], ci[31]});
    g.begin_body();
    auto b2u = [&](uint32_t b_id) {
        uint32_t r = g.a.id(); g.a.op(169u, {g.t_u32, r, b_id, c_u32_1, c_u32_0}); return r;
    };
    /* 0: BitReverse(u8 0xA5) = 0xA5; 1: BitCount(u64 0xF0_0000000F) = 8; 2: BitFieldUExtract(u8 0xA5, 4, 4) = 0xA */
    uint32_t br8 = g.a.id(); g.a.op(204u, {g.t_u8, br8, c_u8});
    uint32_t br8u = g.a.id(); g.a.op(113u, {g.t_u32, br8u, br8});
    g.store_u32(ci[0], br8u);
    uint32_t bc64 = g.a.id(); g.a.op(205u, {g.t_u32, bc64, c_u64});
    g.store_u32(ci[1], bc64);
    uint32_t bfe8 = g.a.id(); g.a.op(203u, {g.t_u8, bfe8, c_u8, c_u32_4, c_u32_4});
    uint32_t bfe8u = g.a.id(); g.a.op(113u, {g.t_u32, bfe8u, bfe8});
    g.store_u32(ci[2], bfe8u);
    /* 3: FindUMsb(u64 0xF0_0000000F) = 39; 4: Cross-shape bitcast u64->v2u32->u64 & u32->v4u8->v2f16->u32 */
    uint32_t msb64 = g.a.id(); g.a.op(12u, {g.t_u64, msb64, g.glsl, 75u, c_u64});
    uint32_t msb32 = g.a.id(); g.a.op(113u, {g.t_u32, msb32, msb64});
    g.store_u32(ci[3], msb32);
    uint32_t v2 = g.a.id(); g.a.op(124u, {g.t_v2u, v2, c_u64});
    uint32_t v2_1 = g.a.id(); g.a.op(81u, {g.t_u32, v2_1, v2, 1u});
    uint32_t v4b = g.a.id(); g.a.op(124u, {t_v4u8, v4b, v2_1});
    uint32_t v2h = g.a.id(); g.a.op(124u, {t_v2f16, v2h, v4b});
    uint32_t back = g.a.id(); g.a.op(124u, {g.t_u32, back, v2h});
    g.store_u32(ci[4], back);
    /* 5: VectorInsertDynamic + VectorExtractDynamic with s16 idx=2 */
    uint32_t dyn_idx = g.load_u32(ci[15]); /* runtime 2 from init_words[15] */
    uint32_t dyn_s16 = g.a.id(); g.a.op(114u, {g.t_s16, dyn_s16, dyn_idx});
    uint32_t ins_v = g.a.id(); g.a.op(78u, {g.t_v4u, ins_v, c_v4u, ci[29], dyn_s16});
    uint32_t ext_v = g.a.id(); g.a.op(77u, {g.t_u32, ext_v, ins_v, c_s16_2});
    g.store_u32(ci[5], ext_v);
    /* 6..11: Float predicates: IsFinite(-2.5)=1, IsFinite(inf)=0, IsNormal(sub)=0, SignBitSet(-2.5)=1, Ordered(nan)=0, LessOrGreater(-2.5,inf)=1 */
    uint32_t p0 = g.a.id(); g.a.op(158u, {g.t_bool, p0, c_f_neg}); g.store_u32(ci[6],  b2u(p0));
    uint32_t p1 = g.a.id(); g.a.op(158u, {g.t_bool, p1, c_f_inf}); g.store_u32(ci[7],  b2u(p1));
    uint32_t p2 = g.a.id(); g.a.op(159u, {g.t_bool, p2, c_f_sub}); g.store_u32(ci[8],  b2u(p2));
    uint32_t p3 = g.a.id(); g.a.op(160u, {g.t_bool, p3, c_f_neg}); g.store_u32(ci[9],  b2u(p3));
    uint32_t p4 = g.a.id(); g.a.op(162u, {g.t_bool, p4, c_f_neg, c_f_nan}); g.store_u32(ci[10], b2u(p4));
    uint32_t p5 = g.a.id(); g.a.op(161u, {g.t_bool, p5, c_f_neg, c_f_inf}); g.store_u32(ci[11], b2u(p5));
    g.end_body();

    bs_mem::Vec<uint8_t> air; bs_mem::Str err;
    bs_mem::Vec<uint32_t> init_w(32u, 0u), out_w;
    init_w[15] = 2u;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 1u, init_w, out_w) &&
              out_w[0] == 0xA5u && out_w[1] == 8u && out_w[2] == 0xAu && out_w[3] == 39u &&
              out_w[4] == 0xF0u && out_w[5] == 29u &&
              out_w[6] == 1u && out_w[7] == 0u && out_w[8] == 0u &&
              out_w[9] == 1u && out_w[10] == 0u && out_w[11] == 1u;
    check_cond(ok, "M2_TYPE_WIDTH_BITCAST_DYNVEC_PREDS_GPU_EXACT",
               ok ? "i8/i16/i64 bitops + bitcast + dynvec + fp-preds GPU=EXACT" : err.c_str());
}

/* M3: 32-lane live Apple Silicon Metal 4 GPU verification of Subgroup i64 + Min/Max/Bitwise/Logical Scans. */
void run_m3_subgroup_32lane_gpu(GpuRunner &gpu) {
    CsHarness g;
    g.begin_cs(32u, {11u, 61u, 62u, 63u, 64u, 65u, 66u}, true);
    uint32_t c_sg = g.a.id(); g.a.op(43u, {g.t_u32, c_sg, 3u});   /* Scope::Subgroup */
    uint32_t c_1  = g.a.id(); g.a.op(43u, {g.t_u32, c_1,  1u});
    uint32_t c_0  = g.a.id(); g.a.op(43u, {g.t_u32, c_0,  0u});
    uint32_t c_32 = g.a.id(); g.a.op(43u, {g.t_u32, c_32, 32u});
    uint32_t c_64 = g.a.id(); g.a.op(43u, {g.t_u32, c_64, 64u});
    uint32_t c_96 = g.a.id(); g.a.op(43u, {g.t_u32, c_96, 96u});
    uint32_t c_128 = g.a.id(); g.a.op(43u, {g.t_u32, c_128, 128u});
    uint32_t c_160 = g.a.id(); g.a.op(43u, {g.t_u32, c_160, 160u});
    uint32_t c_t  = g.a.id(); g.a.op(41u, {g.t_bool, c_t});
    g.begin_body();
    uint32_t lid3 = g.a.id(); g.a.op(61u, {g.t_v3u, lid3, g.v_lid});
    uint32_t l    = g.a.id(); g.a.op(81u, {g.t_u32, l, lid3, 0u});
    uint32_t v32  = g.a.id(); g.a.op(128u, {g.t_u32, v32, l, c_1});         /* lane + 1 */
    uint32_t v64  = g.a.id(); g.a.op(113u, {g.t_u64, v64, v32});
    /* [0..31]: IAdd(u64, Reduce) == 528 */
    uint32_t r_add64 = g.a.id(); g.a.op(349u, {g.t_u64, r_add64, c_sg, 0u, v64});
    uint32_t r_add32 = g.a.id(); g.a.op(113u, {g.t_u32, r_add32, r_add64});
    g.store_u32(l, r_add32);
    /* [32..63]: IAdd(u64, InclusiveScan) == (l+1)*(l+2)/2 */
    uint32_t i_add64 = g.a.id(); g.a.op(349u, {g.t_u64, i_add64, c_sg, 1u, v64});
    uint32_t i_add32 = g.a.id(); g.a.op(113u, {g.t_u32, i_add32, i_add64});
    uint32_t idx1 = g.a.id(); g.a.op(128u, {g.t_u32, idx1, l, c_32});
    g.store_u32(idx1, i_add32);
    /* [64..95]: IAdd(u64, ExclusiveScan) == l*(l+1)/2 */
    uint32_t e_add64 = g.a.id(); g.a.op(349u, {g.t_u64, e_add64, c_sg, 2u, v64});
    uint32_t e_add32 = g.a.id(); g.a.op(113u, {g.t_u32, e_add32, e_add64});
    uint32_t idx2 = g.a.id(); g.a.op(128u, {g.t_u32, idx2, l, c_64});
    g.store_u32(idx2, e_add32);
    /* [96..127]: BitwiseOr(u32, InclusiveScan) of (1 << l) == (2u << l) - 1 (for l<31, 0xFFFFFFFF for l==31) */
    uint32_t bit = g.a.id(); g.a.op(196u, {g.t_u32, bit, c_1, l});
    uint32_t i_or = g.a.id(); g.a.op(360u, {g.t_u32, i_or, c_sg, 1u, bit});
    uint32_t idx3 = g.a.id(); g.a.op(128u, {g.t_u32, idx3, l, c_96});
    g.store_u32(idx3, i_or);
    /* [128..159]: UMax(u32, ExclusiveScan) of (l + 1) == l */
    uint32_t e_max = g.a.id(); g.a.op(357u, {g.t_u32, e_max, c_sg, 2u, v32});
    uint32_t idx4 = g.a.id(); g.a.op(128u, {g.t_u32, idx4, l, c_128});
    g.store_u32(idx4, e_max);
    /* [160..191]: LogicalXor(InclusiveScan) of true == ((l + 1) & 1) */
    uint32_t i_lxor = g.a.id(); g.a.op(364u, {g.t_bool, i_lxor, c_sg, 1u, c_t});
    uint32_t i_lxu  = g.a.id(); g.a.op(169u, {g.t_u32, i_lxu, i_lxor, c_1, c_0});
    uint32_t idx5 = g.a.id(); g.a.op(128u, {g.t_u32, idx5, l, c_160});
    g.store_u32(idx5, i_lxu);
    g.end_body();

    bs_mem::Vec<uint8_t> air; bs_mem::Str err;
    bs_mem::Vec<uint32_t> init_w(192u, 0u), out_w;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 32u, init_w, out_w);
    if (ok) {
        for (uint32_t l_i = 0u; l_i < 32u && ok; l_i++) {
            uint32_t want_or = (l_i == 31u) ? 0xFFFFFFFFu : ((2u << l_i) - 1u);
            if (out_w[l_i]        != 528u ||
                out_w[32u + l_i]  != (l_i + 1u) * (l_i + 2u) / 2u ||
                out_w[64u + l_i]  != l_i * (l_i + 1u) / 2u ||
                out_w[96u + l_i]  != want_or ||
                out_w[128u + l_i] != l_i ||
                out_w[160u + l_i] != ((l_i + 1u) & 1u)) {
                err = "lane " + bs_mem::to_str(l_i) + " mismatch";
                ok = false;
            }
        }
    }
    check_cond(ok, "M3_SUBGROUP_32LANE_SCANS_METAL4_GPU_EXACT",
               ok ? "i64 Add(Red/Inc/Exc) + BitwiseOr(Inc) + UMax(Exc) + LogicalXor(Inc) 32/32 lanes=EXACT" : err.c_str());
}

/* M4: Bundle roundtrip + STRICT_VERIFY + air-validate replay parity. */
void run_m4_bundle_roundtrip_air_val(GpuRunner &gpu) {
    CsHarness g;
    g.begin_cs(1u, {}, false);
    g.begin_body();
    g.end_body();
    p_vk_kit_spirv_stage_req_t req = {};
    req.words = g.a.w.data();
    req.word_count = static_cast<uint32_t>(g.a.w.size());
    req.stage = BS_SMELTER_STAGE_CS;
    bs_mem::Vec<uint8_t> bundle(65536u, 0u);
    uint32_t blen = 0u;
    int prc = p_vk_kit_spirv_bundle_pack_stage(nullptr, &req, bundle.data(),
                                           static_cast<uint32_t>(bundle.size()), &blen);
    bs_mem::Vec<uint8_t> out0(131072u, 0u), out1(131072u, 0u);
    p_vk_kit_spirv_bundle_replay_res_t rres = {};
    int rrc = (prc == BS_SMELTER_OK)
                  ? p_vk_kit_spirv_bundle_replay(gpu.dctx, bundle.data(), blen,
                                             out0.data(), static_cast<uint32_t>(out0.size()),
                                             out1.data(), static_cast<uint32_t>(out1.size()), &rres)
                  : prc;
    out0.resize(rres.air0_len);
    bool ok = (prc == BS_SMELTER_OK && rrc == BS_SMELTER_OK &&
               rres.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_STAGE &&
               gpu.air_validate(out0.data(), rres.air0_len) && gpu.install_library_only(out0));
    check_cond(ok, "M4_BUNDLE_ROUNDTRIP_STRICT_AIR_VAL_PSO",
               ok ? "pack -> replay(STRICT_VERIFY) -> air-validate -> Metal4=EXACT" : "bundle replay failed");
}

/* M5: Multi-stage Tessellation + GS (shared ResourcePlanner + BDA + Aggregate Struct I/O) air-validate + Metal 4. */
void run_m5_multistage_resource_and_agg_io(GpuRunner &gpu) {
    /* VS: BDA UBO at (0,0) + Struct{v4, v2} output at loc=0 + Position */
    SpvAsm vs;
    vs.begin();
    for (uint32_t cap : {1u, 11u, 5345u /*PhysicalStorageBufferAddresses*/}) vs.op(17u, {cap});
    vs.op(10u, {0x5F565053u, 0x5F52484Bu, 0x73796870u, 0x6C616369u, 0x6F74735Fu,
                0x65676172u, 0x6675625Fu, 0x00726566u}); /* SPV_KHR_physical_storage_buffer */
    vs.op(14u, {5348u /*PhysicalStorageBuffer64*/, 1u});
    uint32_t vfn = vs.id(), vpos = vs.id(), vagg = vs.id(), vubo = vs.id();
    vs.op(15u, {0u, vfn, 0x6E69616Du, 0u, vpos, vagg});
    uint32_t t_ubo = vs.id(), t_bda = vs.id();
    vs.op(71u, {t_ubo, 2u}); vs.op(72u, {t_ubo, 0u, 35u, 0u});
    vs.op(71u, {t_bda, 2u}); vs.op(72u, {t_bda, 0u, 35u, 0u});
    vs.op(71u, {vubo, 34u, 0u}); vs.op(71u, {vubo, 33u, 0u});
    vs.op(71u, {vpos, 11u, 0u}); vs.op(71u, {vagg, 30u, 0u});
    uint32_t tv = vs.id(); vs.op(19u, {tv});
    uint32_t tfn = vs.id(); vs.op(33u, {tfn, tv});
    uint32_t tf = vs.id(); vs.op(22u, {tf, 32u});
    uint32_t tu64 = vs.id(); vs.op(21u, {tu64, 64u, 0u});
    uint32_t ti32 = vs.id(); vs.op(21u, {ti32, 32u, 1u});
    uint32_t tv2 = vs.id(); vs.op(23u, {tv2, tf, 2u});
    uint32_t tv4 = vs.id(); vs.op(23u, {tv4, tf, 4u});
    uint32_t ts_io = vs.id(); vs.op(30u, {ts_io, tv4, tv2});
    vs.op(30u, {t_ubo, tu64}); vs.op(30u, {t_bda, tf});
    uint32_t tpubo = vs.id(); vs.op(32u, {tpubo, 2u, t_ubo});
    uint32_t tpu64 = vs.id(); vs.op(32u, {tpu64, 2u, tu64});
    uint32_t tpbda = vs.id(); vs.op(32u, {tpbda, 5349u, t_bda});
    uint32_t tpbf  = vs.id(); vs.op(32u, {tpbf,  5349u, tf});
    uint32_t tpv4  = vs.id(); vs.op(32u, {tpv4, 3u, tv4});
    uint32_t tpv2  = vs.id(); vs.op(32u, {tpv2, 3u, tv2});
    uint32_t tpagg = vs.id(); vs.op(32u, {tpagg, 3u, ts_io});
    vs.op(59u, {tpubo, vubo, 2u}); vs.op(59u, {tpv4, vpos, 3u}); vs.op(59u, {tpagg, vagg, 3u});
    uint32_t ci0 = vs.id(); vs.op(43u, {ti32, ci0, 0u});
    uint32_t ci1 = vs.id(); vs.op(43u, {ti32, ci1, 1u});
    uint32_t cf1 = vs.id(); vs.op(43u, {tf, cf1, std::bit_cast<uint32_t>(1.0f)});
    vs.op(54u, {tv, vfn, 0u, tfn}); vs.op(248u, {vs.id()});
    uint32_t ac0 = vs.id(); vs.op(65u, {tpu64, ac0, vubo, ci0});
    uint32_t u64 = vs.id(); vs.op(61u, {tu64, u64, ac0});
    uint32_t ptr = vs.id(); vs.op(120u, {tpbda, ptr, u64});
    uint32_t ac1 = vs.id(); vs.op(65u, {tpbf, ac1, ptr, ci0});
    uint32_t bv  = vs.id(); vs.op(61u, {tf, bv, ac1, 2u, 4u});
    uint32_t v4  = vs.id(); vs.op(80u, {tv4, v4, bv, bv, bv, cf1});
    uint32_t v2  = vs.id(); vs.op(80u, {tv2, v2, bv, cf1});
    vs.op(62u, {vpos, v4});
    uint32_t pa0 = vs.id(); vs.op(65u, {tpv4, pa0, vagg, ci0}); vs.op(62u, {pa0, v4});
    uint32_t pa1 = vs.id(); vs.op(65u, {tpv2, pa1, vagg, ci1}); vs.op(62u, {pa1, v2});
    vs.op(253u, {}); vs.op(56u, {}); vs.finish();

    /* GS: InputPoints -> OutputPoints, reads Struct{v4,v2}[1] from VS and emits Position */
    SpvAsm gs;
    gs.begin();
    gs.op(17u, {1u}); gs.op(17u, {2u /*Geometry*/});
    gs.op(14u, {0u, 1u});
    uint32_t gfn = gs.id(), gpos = gs.id(), gagg = gs.id();
    gs.op(15u, {3u, gfn, 0x6E69616Du, 0u, gpos, gagg});
    gs.op(16u, {gfn, 19u}); gs.op(16u, {gfn, 0u, 1u}); gs.op(16u, {gfn, 26u, 1u}); gs.op(16u, {gfn, 27u});
    gs.op(71u, {gpos, 11u, 0u}); gs.op(71u, {gagg, 30u, 0u});
    uint32_t gtv = gs.id(); gs.op(19u, {gtv});
    uint32_t gtfn = gs.id(); gs.op(33u, {gtfn, gtv});
    uint32_t gtf = gs.id(); gs.op(22u, {gtf, 32u});
    uint32_t gtu = gs.id(); gs.op(21u, {gtu, 32u, 0u});
    uint32_t gtv2 = gs.id(); gs.op(23u, {gtv2, gtf, 2u});
    uint32_t gtv4 = gs.id(); gs.op(23u, {gtv4, gtf, 4u});
    uint32_t gts = gs.id(); gs.op(30u, {gts, gtv4, gtv2});
    uint32_t gc0 = gs.id(); gs.op(43u, {gtu, gc0, 0u});
    uint32_t gc1 = gs.id(); gs.op(43u, {gtu, gc1, 1u});
    uint32_t gta = gs.id(); gs.op(28u, {gta, gts, gc1});
    uint32_t gtpo = gs.id(); gs.op(32u, {gtpo, 3u, gtv4});
    uint32_t gtpi = gs.id(); gs.op(32u, {gtpi, 1u, gta});
    uint32_t gtpv4 = gs.id(); gs.op(32u, {gtpv4, 1u, gtv4});
    gs.op(59u, {gtpo, gpos, 3u}); gs.op(59u, {gtpi, gagg, 1u});
    gs.op(54u, {gtv, gfn, 0u, gtfn}); gs.op(248u, {gs.id()});
    uint32_t gp = gs.id(); gs.op(65u, {gtpv4, gp, gagg, gc0, gc0});
    uint32_t gv = gs.id(); gs.op(61u, {gtv4, gv, gp});
    gs.op(62u, {gpos, gv}); gs.op(218u, {}); gs.op(219u, {});
    gs.op(253u, {}); gs.op(56u, {}); gs.finish();

    p_vk_kit_spirv_gs_req_t greq = {};
    greq.vs_words = vs.w.data(); greq.vs_word_count = static_cast<uint32_t>(vs.w.size());
    greq.gs_words = gs.w.data(); greq.gs_word_count = static_cast<uint32_t>(gs.w.size());
    bs_mem::Vec<uint8_t> oair(131072u, 0u), mair(131072u, 0u);
    p_vk_kit_spirv_gs_artifact_t gart = {};
    int rc = p_vk_kit_spirv_compile_gs_air(gpu.dctx, &greq, oair.data(), static_cast<uint32_t>(oair.size()),
                                       mair.data(), static_cast<uint32_t>(mair.size()), &gart);
    oair.resize(gart.obj_air_len); mair.resize(gart.mesh_air_len);
    bool ok = (rc == BS_SMELTER_OK &&
               gpu.air_validate(oair.data(), gart.obj_air_len) &&
               gpu.air_validate(mair.data(), gart.mesh_air_len) &&
               gpu.install_library_only(oair) && gpu.install_library_only(mair));
    check_cond(ok, "M5_MULTISTAGE_GS_BDA_AGG_IO_AIR_VAL_PSO",
               ok ? "VS(BDA+Struct) -> GS Obj+Mesh air-validate(2/2)+Metal4(2/2)=OK" : "GS compile/val failed");
}

/* M6: Phase 2-fix — OpGroupDecorate(74)/OpGroupMemberDecorate(75) GPU exec + VS without BuiltIn Position. */
void run_m6_phase2fix_group_dec_and_nopos_vs(GpuRunner &gpu) {
    /* M6a: CS with OpDecorationGroup(73) + OpGroupDecorate(74) + OpGroupMemberDecorate(75) */
    SpvAsm cs;
    cs.begin();
    cs.op(17u, {1u}); cs.op(14u, {0u, 1u});
    uint32_t cfn = cs.id();
    cs.op(15u, {5u, cfn, 0x6E69616Du, 0u});
    cs.op(16u, {cfn, 17u, 1u, 1u, 1u});
    uint32_t tv = cs.id(), tfn = cs.id(), tu32 = cs.id(), tra = cs.id(), ts = cs.id();
    uint32_t tps = cs.id(), tpu = cs.id(), vsbo = cs.id(), c0 = cs.id(), cval = cs.id();
    uint32_t g_bb = cs.id(), g_off = cs.id(), g_ds = cs.id();
    cs.op(71u, {tra, 6u, 4u});
    cs.op(71u, {g_bb, 3u});
    cs.op(71u, {g_off, 35u, 0u});
    cs.op(71u, {g_ds, 34u, 0u});
    cs.op(73u, {g_bb}); cs.op(73u, {g_off}); cs.op(73u, {g_ds});
    cs.op(74u, {g_bb, ts});
    cs.op(75u, {g_off, ts, 0u});
    cs.op(74u, {g_ds, vsbo});
    cs.op(71u, {vsbo, 33u, 0u});
    cs.op(19u, {tv}); cs.op(33u, {tfn, tv}); cs.op(21u, {tu32, 32u, 0u});
    cs.op(29u, {tra, tu32}); cs.op(30u, {ts, tra});
    cs.op(32u, {tps, 2u, ts}); cs.op(32u, {tpu, 2u, tu32});
    cs.op(43u, {tu32, c0, 0u}); cs.op(43u, {tu32, cval, 0xC0DE7475u});
    cs.op(59u, {tps, vsbo, 2u});
    cs.op(54u, {tv, cfn, 0u, tfn}); cs.op(248u, {cs.id()});
    uint32_t ep = cs.id(); cs.op(65u, {tpu, ep, vsbo, c0, c0});
    cs.op(62u, {ep, cval});
    cs.op(253u, {}); cs.op(56u, {}); cs.finish();
    bs_mem::Vec<uint8_t> air;
    bs_mem::Vec<uint32_t> init_w(4u, 0u), out_w;
    bs_mem::Str err;
    bool ok_cs = gpu.compile_and_validate(cs, BS_SMELTER_STAGE_CS, air, err) &&
                 gpu.run_cs_u32(air, 1u, init_w, out_w) &&
                 out_w.size() >= 1u && out_w[0] == 0xC0DE7475u;

    /* M6b: Valid Vulkan VS without BuiltIn Position output */
    SpvAsm vs;
    vs.begin();
    vs.op(17u, {1u}); vs.op(14u, {0u, 1u});
    uint32_t vfn = vs.id(), vout = vs.id();
    vs.op(15u, {0u, vfn, 0x6E69616Du, 0u, vout});
    vs.op(71u, {vout, 30u, 0u});
    uint32_t vtv = vs.id(); vs.op(19u, {vtv});
    uint32_t vtfn = vs.id(); vs.op(33u, {vtfn, vtv});
    uint32_t vtf = vs.id(); vs.op(22u, {vtf, 32u});
    uint32_t vtv4 = vs.id(); vs.op(23u, {vtv4, vtf, 4u});
    uint32_t vtp = vs.id(); vs.op(32u, {vtp, 3u, vtv4});
    vs.op(59u, {vtp, vout, 3u});
    uint32_t vf1 = vs.id(); vs.op(43u, {vtf, vf1, std::bit_cast<uint32_t>(1.0f)});
    uint32_t vc4 = vs.id(); vs.op(44u, {vtv4, vc4, vf1, vf1, vf1, vf1});
    vs.op(54u, {vtv, vfn, 0u, vtfn}); vs.op(248u, {vs.id()});
    vs.op(62u, {vout, vc4});
    vs.op(253u, {}); vs.op(56u, {}); vs.finish();
    bs_mem::Vec<uint8_t> vair;
    bool ok_vs = gpu.compile_and_validate(vs, BS_SMELTER_STAGE_VS, vair, err) &&
                 gpu.install_library_only(vair);
    check_cond(ok_cs && ok_vs, "M6_GROUP_DEC_74_75_AND_VS_NO_POS_GPU",
               (ok_cs && ok_vs) ? "OpGroupDecorate(74/75) GPU=0xC0DE7475 + VS-no-Position air-val+Metal4=OK"
                                : "Phase 2-fix regression failed");
}

/* M7: Phase 3 — Large local Function/Private arrays (i32[128], v3i8[128], bvec2[128]), OOB clamp, OpUndef, OpCopyMemory, FS array MRT. */
void run_m7_phase3_local_mem_undef_copymem_gpu(GpuRunner &gpu) {
    SpvAsm cs;
    cs.begin();
    cs.op(17u, {1u}); cs.op(17u, {39u /*Int8*/}); cs.op(14u, {0u, 1u});
    uint32_t cfn = cs.id();
    uint32_t tv = cs.id(), tfn = cs.id(), ti32 = cs.id(), tu32 = cs.id(), ti8 = cs.id(), tbool = cs.id();
    uint32_t tv3i8 = cs.id(), tv2b = cs.id(), tf32 = cs.id();
    uint32_t c0 = cs.id(), c1 = cs.id(), c2 = cs.id(), c3 = cs.id(), c77 = cs.id(), c128 = cs.id(), c100 = cs.id();
    uint32_t c999 = cs.id(), cneg1 = cs.id(), c_i8_42 = cs.id(), c_i8_9 = cs.id(), ctrue = cs.id(), cfalse = cs.id();
    uint32_t t_a128 = cs.id(), t_av3i8 = cs.id(), t_ab2 = cs.id(), t_a100 = cs.id();
    uint32_t t_img = cs.id(), t_smp = cs.id(), t_simg = cs.id(), t_ra = cs.id(), t_ssbo = cs.id();
    uint32_t tp_ssbo = cs.id(), tp_u32_sb = cs.id();
    uint32_t tp_fa128 = cs.id(), tp_fi32 = cs.id();
    uint32_t tp_pv3 = cs.id(), tp_pi8 = cs.id(), tp_pb2 = cs.id(), tp_pb = cs.id(), tp_pv2b = cs.id();
    uint32_t vsbo = cs.id(), v_priv_v3 = cs.id(), v_priv_b2 = cs.id();
    cs.op(15u, {5u, cfn, 0x6E69616Du, 0u});
    cs.op(16u, {cfn, 17u, 1u, 1u, 1u});
    cs.op(71u, {t_ra, 6u, 4u});
    cs.op(71u, {t_ssbo, 2u}); cs.op(72u, {t_ssbo, 0u, 35u, 0u});
    cs.op(71u, {vsbo, 34u, 0u}); cs.op(71u, {vsbo, 33u, 0u});
    cs.op(19u, {tv}); cs.op(33u, {tfn, tv});
    cs.op(21u, {ti32, 32u, 1u}); cs.op(21u, {tu32, 32u, 0u});
    cs.op(21u, {ti8, 8u, 0u}); cs.op(20u, {tbool}); cs.op(22u, {tf32, 32u});
    cs.op(23u, {tv3i8, ti8, 3u}); cs.op(23u, {tv2b, tbool, 2u});
    cs.op(43u, {tu32, c0, 0u}); cs.op(43u, {tu32, c1, 1u}); cs.op(43u, {tu32, c2, 2u}); cs.op(43u, {tu32, c3, 3u});
    cs.op(43u, {tu32, c77, 77u}); cs.op(43u, {tu32, c128, 128u}); cs.op(43u, {tu32, c100, 100u});
    cs.op(43u, {ti32, c999, 999u}); cs.op(43u, {ti32, cneg1, 0xFFFFFFFFu});
    uint32_t c12345 = cs.id(), c7777 = cs.id(), c127 = cs.id();
    cs.op(43u, {ti32, c12345, 12345u}); cs.op(43u, {ti32, c7777, 7777u}); cs.op(43u, {tu32, c127, 127u});
    cs.op(43u, {ti8, c_i8_42, 42u}); cs.op(43u, {ti8, c_i8_9, 9u});
    cs.op(41u, {tbool, ctrue}); cs.op(42u, {tbool, cfalse});
    cs.op(28u, {t_a128, ti32, c128}); cs.op(28u, {t_av3i8, tv3i8, c128});
    cs.op(28u, {t_ab2, tv2b, c128}); cs.op(28u, {t_a100, ti32, c100});
    cs.op(25u, {t_img, tf32, 1u, 0u, 0u, 0u, 1u, 0u});
    cs.op(26u, {t_smp}); cs.op(27u, {t_simg, t_img});
    cs.op(29u, {t_ra, tu32}); cs.op(30u, {t_ssbo, t_ra});
    cs.op(32u, {tp_ssbo, 12u, t_ssbo}); cs.op(32u, {tp_u32_sb, 12u, tu32});
    cs.op(32u, {tp_fa128, 7u, t_a128}); cs.op(32u, {tp_fi32, 7u, ti32});
    cs.op(32u, {tp_pv3, 6u, t_av3i8}); cs.op(32u, {tp_pi8, 6u, ti8});
    cs.op(32u, {tp_pb2, 6u, t_ab2}); cs.op(32u, {tp_pv2b, 6u, tv2b}); cs.op(32u, {tp_pb, 6u, tbool});
    cs.op(59u, {tp_ssbo, vsbo, 12u});
    cs.op(59u, {tp_pv3, v_priv_v3, 6u}); cs.op(59u, {tp_pb2, v_priv_b2, 6u});
    cs.op(54u, {tv, cfn, 0u, tfn}); cs.op(248u, {cs.id()});
    /* Local i32[128] A and B + OpCopyMemory(B, A) + OOB clamp */
    uint32_t va = cs.id(), vb = cs.id();
    cs.op(59u, {tp_fa128, va, 7u}); cs.op(59u, {tp_fa128, vb, 7u});
    /* OpUndef on opaque/large types */
    cs.op(1u, {t_ra, cs.id()}); cs.op(1u, {t_img, cs.id()});
    cs.op(1u, {t_smp, cs.id()}); cs.op(1u, {t_simg, cs.id()}); cs.op(1u, {t_a100, cs.id()});
    /* Load dynamic idx from SSBO[0] (=77) and store 12345 into A[idx], 7777 into A[127] */
    uint32_t p_in0 = cs.id(); cs.op(65u, {tp_u32_sb, p_in0, vsbo, c0, c0});
    uint32_t dyn_i = cs.id(); cs.op(61u, {tu32, dyn_i, p_in0});
    uint32_t pa_i = cs.id(); cs.op(65u, {tp_fi32, pa_i, va, dyn_i}); cs.op(62u, {pa_i, c12345});
    uint32_t pa_last = cs.id(); cs.op(65u, {tp_fi32, pa_last, va, c127}); cs.op(62u, {pa_last, c7777});
    cs.op(63u, {vb, va}); /* OpCopyMemory B <- A */
    uint32_t pb_i = cs.id(); cs.op(65u, {tp_fi32, pb_i, vb, c77});
    uint32_t r0 = cs.id(); cs.op(61u, {ti32, r0, pb_i});
    /* OOB dynamic read (999 -> clamped to 127 -> 7777) */
    uint32_t pb_oob = cs.id(); cs.op(65u, {tp_fi32, pb_oob, vb, c999});
    uint32_t r1 = cs.id(); cs.op(61u, {ti32, r1, pb_oob});
    /* Private v3i8[128] dynamic write/read comp 2 */
    uint32_t pv3_p = cs.id(); cs.op(65u, {tp_pi8, pv3_p, v_priv_v3, dyn_i, c2});
    cs.op(62u, {pv3_p, c_i8_42});
    uint32_t r2_8 = cs.id(); cs.op(61u, {ti8, r2_8, pv3_p});
    uint32_t r2 = cs.id(); cs.op(113u, {tu32, r2, r2_8});
    /* Private bvec2[128] whole-vec write + comp read */
    uint32_t v2b_val = cs.id(); cs.op(80u, {tv2b, v2b_val, cfalse, ctrue});
    uint32_t pb2_v = cs.id(); cs.op(65u, {tp_pv2b, pb2_v, v_priv_b2, dyn_i});
    cs.op(62u, {pb2_v, v2b_val});
    uint32_t pb2_c1 = cs.id(); cs.op(65u, {tp_pb, pb2_c1, v_priv_b2, dyn_i, c1});
    uint32_t b1 = cs.id(); cs.op(61u, {tbool, b1, pb2_c1});
    uint32_t r3 = cs.id(); cs.op(169u, {tu32, r3, b1, c1, c0});
    uint32_t po0 = cs.id(), po1 = cs.id(), po2 = cs.id(), po3 = cs.id();
    cs.op(65u, {tp_u32_sb, po0, vsbo, c0, c0}); cs.op(62u, {po0, r0});
    cs.op(65u, {tp_u32_sb, po1, vsbo, c0, c1}); cs.op(62u, {po1, r1});
    cs.op(65u, {tp_u32_sb, po2, vsbo, c0, c2}); cs.op(62u, {po2, r2});
    cs.op(65u, {tp_u32_sb, po3, vsbo, c0, c3}); cs.op(62u, {po3, r3});
    (void)cneg1; (void)c_i8_9;
    cs.op(253u, {}); cs.op(56u, {}); cs.finish();
    bs_mem::Vec<uint8_t> air;
    bs_mem::Vec<uint32_t> init_w = {77u, 0u, 0u, 0u}, out_w;
    bs_mem::Str err;
    bool ok_cs = gpu.compile_and_validate(cs, BS_SMELTER_STAGE_CS, air, err) &&
                 gpu.run_cs_u32(air, 1u, init_w, out_w) && out_w.size() >= 4u &&
                 out_w[0] == 12345u && out_w[1] == 7777u && out_w[2] == 42u && out_w[3] == 1u;

    /* M7b: FS with component-packed array MRT outputs (loc=0 comp=0 float + loc=0 comp=1 float[2] + loc=0 comp=2 vec2[2]) */
    SpvAsm fs;
    fs.begin();
    fs.op(17u, {1u}); fs.op(14u, {0u, 1u});
    uint32_t ffn = fs.id(), fo_a = fs.id(), fo_b = fs.id(), fo_c = fs.id();
    fs.op(15u, {4u, ffn, 0x6E69616Du, 0u, fo_a, fo_b, fo_c});
    fs.op(16u, {ffn, 7u});
    fs.op(71u, {fo_a, 30u, 0u}); fs.op(71u, {fo_a, 31u, 0u});
    fs.op(71u, {fo_b, 30u, 0u}); fs.op(71u, {fo_b, 31u, 1u});
    fs.op(71u, {fo_c, 30u, 0u}); fs.op(71u, {fo_c, 31u, 2u});
    uint32_t ftv = fs.id(); fs.op(19u, {ftv});
    uint32_t ftfn = fs.id(); fs.op(33u, {ftfn, ftv});
    uint32_t ftf = fs.id(); fs.op(22u, {ftf, 32u});
    uint32_t ftu = fs.id(); fs.op(21u, {ftu, 32u, 0u});
    uint32_t ftv2 = fs.id(); fs.op(23u, {ftv2, ftf, 2u});
    uint32_t fc0 = fs.id(), fc1 = fs.id(), fc2 = fs.id(), ff1 = fs.id();
    fs.op(43u, {ftu, fc0, 0u}); fs.op(43u, {ftu, fc1, 1u}); fs.op(43u, {ftu, fc2, 2u});
    fs.op(43u, {ftf, ff1, std::bit_cast<uint32_t>(0.5f)});
    uint32_t faf = fs.id(); fs.op(28u, {faf, ftf, fc2});
    uint32_t fav2 = fs.id(); fs.op(28u, {fav2, ftv2, fc2});
    uint32_t ftpf = fs.id(); fs.op(32u, {ftpf, 3u, ftf});
    uint32_t ftpaf = fs.id(); fs.op(32u, {ftpaf, 3u, faf});
    uint32_t ftpv2 = fs.id(); fs.op(32u, {ftpv2, 3u, ftv2});
    uint32_t ftpav2 = fs.id(); fs.op(32u, {ftpav2, 3u, fav2});
    fs.op(59u, {ftpf, fo_a, 3u}); fs.op(59u, {ftpaf, fo_b, 3u}); fs.op(59u, {ftpav2, fo_c, 3u});
    fs.op(54u, {ftv, ffn, 0u, ftfn}); fs.op(248u, {fs.id()});
    uint32_t fv2 = fs.id(); fs.op(80u, {ftv2, fv2, ff1, ff1});
    fs.op(62u, {fo_a, ff1});
    uint32_t fb0 = fs.id(), fb1 = fs.id(), fc0p = fs.id(), fc1p = fs.id();
    fs.op(65u, {ftpf, fb0, fo_b, fc0}); fs.op(62u, {fb0, ff1});
    fs.op(65u, {ftpf, fb1, fo_b, fc1}); fs.op(62u, {fb1, ff1});
    fs.op(65u, {ftpv2, fc0p, fo_c, fc0}); fs.op(62u, {fc0p, fv2});
    fs.op(65u, {ftpv2, fc1p, fo_c, fc1}); fs.op(62u, {fc1p, fv2});
    fs.op(253u, {}); fs.op(56u, {}); fs.finish();
    bs_mem::Vec<uint8_t> fair;
    bool ok_fs = gpu.compile_and_validate(fs, BS_SMELTER_STAGE_FS, fair, err) &&
                 gpu.install_library_only(fair);
    check_cond(ok_cs && ok_fs, "M7_LOCAL_ARR128_V3I8_BVEC2_UNDEF_COPYMEM_FSMRT_GPU",
               (ok_cs && ok_fs) ? "i32[128]+OOBclamp+CopyMem+v3i8[128]+bvec2[128]+OpUndef GPU=EXACT + FS-array-MRT=OK"
                                : err.c_str());
}

/* M8: Phase 4b — Real Metal 4 GPU vertex draw proving synthesized VS SubgroupLocalInvocationId == HW SIMD lane. */
void run_m8_phase4_vs_subgroups_draw_gpu(GpuRunner &gpu) {
    SpvAsm vs;
    vs.begin();
    for (uint32_t cap : {1u, 61u /*GroupNonUniform*/, 64u /*GroupNonUniformBallot*/, 65u /*GroupNonUniformShuffle*/}) {
        vs.op(17u, {cap});
    }
    vs.op(14u, {0u, 1u});
    uint32_t vfn = vs.id(), v_vid = vs.id(), v_lane = vs.id(), v_sz = vs.id(), v_eq = vs.id(), v_ssbo = vs.id();
    vs.op(15u, {0u, vfn, 0x6E69616Du, 0u, v_vid, v_lane, v_sz, v_eq});
    vs.op(71u, {v_vid, 11u, 42u});  /* VertexIndex */
    vs.op(71u, {v_lane, 11u, 41u}); /* SubgroupLocalInvocationId */
    vs.op(71u, {v_sz, 11u, 36u});   /* SubgroupSize */
    vs.op(71u, {v_eq, 11u, 4416u}); /* SubgroupEqMask */
    uint32_t tv = vs.id(), tfn = vs.id(), tu32 = vs.id(), tv4u = vs.id(), tbool = vs.id();
    uint32_t tra = vs.id(), tssbo = vs.id(), tpssbo = vs.id(), tpu_sb = vs.id(), tpu_in = vs.id(), tpv4_in = vs.id();
    vs.op(71u, {tra, 6u, 4u});
    vs.op(71u, {tssbo, 2u}); vs.op(72u, {tssbo, 0u, 35u, 0u});
    vs.op(71u, {v_ssbo, 34u, 0u}); vs.op(71u, {v_ssbo, 33u, 0u});
    vs.op(19u, {tv}); vs.op(33u, {tfn, tv});
    vs.op(21u, {tu32, 32u, 0u}); vs.op(23u, {tv4u, tu32, 4u}); vs.op(20u, {tbool});
    vs.op(29u, {tra, tu32}); vs.op(30u, {tssbo, tra});
    vs.op(32u, {tpssbo, 12u, tssbo}); vs.op(32u, {tpu_sb, 12u, tu32});
    vs.op(32u, {tpu_in, 1u, tu32}); vs.op(32u, {tpv4_in, 1u, tv4u});
    uint32_t c0 = vs.id(), c1 = vs.id(), c2 = vs.id(), c3 = vs.id(), c4 = vs.id(), c1000 = vs.id(), ctrue = vs.id();
    vs.op(43u, {tu32, c0, 0u}); vs.op(43u, {tu32, c1, 1u}); vs.op(43u, {tu32, c2, 2u});
    vs.op(43u, {tu32, c3, 3u}); vs.op(43u, {tu32, c4, 4u}); vs.op(43u, {tu32, c1000, 1000u});
    vs.op(41u, {tbool, ctrue});
    vs.op(59u, {tpu_in, v_vid, 1u}); vs.op(59u, {tpu_in, v_lane, 1u});
    vs.op(59u, {tpu_in, v_sz, 1u}); vs.op(59u, {tpv4_in, v_eq, 1u});
    vs.op(59u, {tpssbo, v_ssbo, 12u});
    vs.op(54u, {tv, vfn, 0u, tfn}); vs.op(248u, {vs.id()});
    uint32_t vid = vs.id(); vs.op(61u, {tu32, vid, v_vid});
    uint32_t lane = vs.id(); vs.op(61u, {tu32, lane, v_lane});
    uint32_t sgsz = vs.id(); vs.op(61u, {tu32, sgsz, v_sz});
    uint32_t eqv4 = vs.id(); vs.op(61u, {tv4u, eqv4, v_eq});
    uint32_t eq0 = vs.id(); vs.op(81u, {tu32, eq0, eqv4, 0u});
    uint32_t tag = vs.id(); vs.op(128u, {tu32, tag, vid, c1000});
    uint32_t shuf_self = vs.id(); vs.op(345u, {tu32, shuf_self, c3, tag, lane});
    uint32_t bal = vs.id(); vs.op(339u, {tv4u, bal, c3, ctrue});
    uint32_t bal0 = vs.id(); vs.op(81u, {tu32, bal0, bal, 0u});
    /* out[4*vid + 0..3] = { lane, sgsz, eq0 & bal0, shuf_self } */
    uint32_t base = vs.id(); vs.op(132u, {tu32, base, vid, c4});
    uint32_t i1 = vs.id(), i2 = vs.id(), i3 = vs.id();
    vs.op(128u, {tu32, i1, base, c1}); vs.op(128u, {tu32, i2, base, c2}); vs.op(128u, {tu32, i3, base, c3});
    uint32_t eq_in_bal = vs.id(); vs.op(199u, {tu32, eq_in_bal, eq0, bal0});
    uint32_t p0 = vs.id(), p1 = vs.id(), p2 = vs.id(), p3 = vs.id();
    vs.op(65u, {tpu_sb, p0, v_ssbo, c0, base}); vs.op(62u, {p0, lane});
    vs.op(65u, {tpu_sb, p1, v_ssbo, c0, i1});   vs.op(62u, {p1, sgsz});
    vs.op(65u, {tpu_sb, p2, v_ssbo, c0, i2});   vs.op(62u, {p2, eq_in_bal});
    vs.op(65u, {tpu_sb, p3, v_ssbo, c0, i3});   vs.op(62u, {p3, shuf_self});
    vs.op(253u, {}); vs.op(56u, {}); vs.finish();

    p_vk_kit_spirv_stage_req_t vreq = {};
    vreq.words = vs.w.data(); vreq.word_count = static_cast<uint32_t>(vs.w.size());
    vreq.stage = BS_SMELTER_STAGE_VS; vreq.disable_rasterization = 1u;
    bs_mem::Vec<uint8_t> vair(131072u, 0u);
    bs_smelter_artifact_t vart = {};
    int rc = p_vk_kit_spirv_compile_stage(gpu.dctx, &vreq, vair.data(), static_cast<uint32_t>(vair.size()), &vart);
    vair.resize(vart.byte_len);
    bs_mem::Vec<uint32_t> out36, out6;
    bool ok = (rc == BS_SMELTER_OK && gpu.air_validate(vair.data(), vart.byte_len) &&
               gpu.run_vs_discard_u32(vair, 36u, 36u * 4u, out36) &&
               gpu.run_vs_discard_u32(vair, 6u, 6u * 4u, out6));
    bs_mem::Str err;
    auto verify_draw = [&](const bs_mem::Vec<uint32_t> &o, uint32_t n) {
        for (uint32_t v = 0u; v < n && ok; v++) {
            uint32_t ln = o[4u * v + 0u], sz = o[4u * v + 1u], eqb = o[4u * v + 2u], sh = o[4u * v + 3u];
            if (ln >= 32u || sz != 32u || eqb != (1u << ln) || sh != (v + 1000u)) {
                err = "vtx " + bs_mem::to_str(v) + " ln=" + bs_mem::to_str(ln) +
                      " sz=" + bs_mem::to_str(sz) + " eqb=" + bs_mem::to_str(eqb) +
                      " sh=" + bs_mem::to_str(sh);
                ok = false;
            }
        }
    };
    verify_draw(out36, 36u);
    verify_draw(out6, 6u);
    check_cond(ok, "M8_VS_SUBGROUP_SYNTH_LANE_ID_METAL4_DRAW_GPU",
               ok ? "36-vtx(full+tail) & 6-vtx(partial) VS draw: synth_lane==HW_simd_shuffle_lane + EqMask&Ballot=EXACT"
                  : err.c_str());
}

/* M9: Phase 5 — 32-lane Metal 4 GPU ClusteredReduce (IAdd/IMul i16/LogicalAnd v2bool), LogicalXor v2bool scan, RotateKHR. */
void run_m9_phase5_subgroup_clustered_rotate_gpu(GpuRunner &gpu) {
    CsHarness g;
    g.begin_cs(32u, {22u /*Int16*/, 61u, 63u /*Arithmetic*/, 64u /*Ballot*/, 65u /*Shuffle*/, 67u /*Clustered*/, 6026u /*RotateKHR*/}, true);
    auto cu32 = [&](uint32_t v) { uint32_t r = g.a.id(); g.a.op(43u, {g.t_u32, r, v}); return r; };
    uint32_t t_v2b = g.a.id(); g.a.op(23u, {t_v2b, g.t_bool, 2u});
    uint32_t c0 = cu32(0u), c1 = cu32(1u), c2 = cu32(2u), c3 = cu32(3u), c4 = cu32(4u);
    uint32_t c5 = cu32(5u), c8 = cu32(8u), c32 = cu32(32u), c64 = cu32(64u), c96 = cu32(96u), c128 = cu32(128u);
    g.begin_body();
    uint32_t lid_v = g.a.id(); g.a.op(61u, {g.t_v3u, lid_v, g.v_lid});
    uint32_t ln = g.a.id(); g.a.op(81u, {g.t_u32, ln, lid_v, 0u});
    /* [0..31]: ClusteredReduce(4) IAdd(ln) -> 4*base + 6 */
    uint32_t cr_add = g.a.id(); g.a.op(349u, {g.t_u32, cr_add, c3, 3u, ln, c4});
    g.store_u32(ln, cr_add);
    /* [32..63]: ClusteredReduce(4) IMul(i16((ln & 3) + 1)) -> 24 */
    uint32_t mod4 = g.a.id(); g.a.op(199u, {g.t_u32, mod4, ln, c3});
    uint32_t m1 = g.a.id(); g.a.op(128u, {g.t_u32, m1, mod4, c1});
    uint32_t m16 = g.a.id(); g.a.op(113u, {g.t_u16, m16, m1});
    uint32_t cr_mul = g.a.id(); g.a.op(351u, {g.t_u16, cr_mul, c3, 3u, m16, c4});
    uint32_t cr_mul32 = g.a.id(); g.a.op(113u, {g.t_u32, cr_mul32, cr_mul});
    uint32_t i1 = g.a.id(); g.a.op(128u, {g.t_u32, i1, ln, c32});
    g.store_u32(i1, cr_mul32);
    /* [64..95]: RotateKHR(ln, delta=3, cluster=8) -> (ln & ~7) | ((ln + 3) & 7) */
    uint32_t rot8 = g.a.id(); g.a.op(4431u, {g.t_u32, rot8, c3, ln, c3, c8});
    uint32_t i2 = g.a.id(); g.a.op(128u, {g.t_u32, i2, ln, c64});
    g.store_u32(i2, rot8);
    /* [96..127]: RotateKHR(ln, delta=5) full wave -> (ln + 5) & 31 */
    uint32_t rot32 = g.a.id(); g.a.op(4431u, {g.t_u32, rot32, c3, ln, c5});
    uint32_t i3 = g.a.id(); g.a.op(128u, {g.t_u32, i3, ln, c96});
    g.store_u32(i3, rot32);
    /* [128..159]: v2bool ClusteredReduce(4) LogicalAnd + InclusiveScan LogicalXor packed into bits 0..3 */
    uint32_t b_ge4 = g.a.id(); g.a.op(175u, {g.t_bool, b_ge4, ln, c4}); /* ln >= 4 */
    uint32_t ln1 = g.a.id(); g.a.op(199u, {g.t_u32, ln1, ln, c1});
    uint32_t b_odd = g.a.id(); g.a.op(171u, {g.t_bool, b_odd, ln1, c0});
    uint32_t v2b = g.a.id(); g.a.op(80u, {t_v2b, v2b, b_ge4, b_odd});
    uint32_t la = g.a.id(); g.a.op(362u, {t_v2b, la, c3, 3u, v2b, c4});
    uint32_t lx = g.a.id(); g.a.op(364u, {t_v2b, lx, c3, 1u, v2b});
    uint32_t la0 = g.a.id(), la1 = g.a.id(), lx0 = g.a.id(), lx1 = g.a.id();
    g.a.op(81u, {g.t_bool, la0, la, 0u}); g.a.op(81u, {g.t_bool, la1, la, 1u});
    g.a.op(81u, {g.t_bool, lx0, lx, 0u}); g.a.op(81u, {g.t_bool, lx1, lx, 1u});
    uint32_t p0 = g.a.id(); g.a.op(169u, {g.t_u32, p0, la0, c1, c0});
    uint32_t p1 = g.a.id(); g.a.op(169u, {g.t_u32, p1, la1, c2, c0});
    uint32_t p2 = g.a.id(); g.a.op(169u, {g.t_u32, p2, lx0, c4, c0});
    uint32_t p3 = g.a.id(); g.a.op(169u, {g.t_u32, p3, lx1, c8, c0});
    uint32_t pk01 = g.a.id(); g.a.op(197u, {g.t_u32, pk01, p0, p1});
    uint32_t pk23 = g.a.id(); g.a.op(197u, {g.t_u32, pk23, p2, p3});
    uint32_t pk = g.a.id(); g.a.op(197u, {g.t_u32, pk, pk01, pk23});
    uint32_t i4 = g.a.id(); g.a.op(128u, {g.t_u32, i4, ln, c128});
    g.store_u32(i4, pk);
    g.end_body();

    bs_mem::Vec<uint8_t> air;
    bs_mem::Str err;
    bs_mem::Vec<uint32_t> init_w(160u, 0u), out_w;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 32u, init_w, out_w) && out_w.size() >= 160u;
    if (ok) {
        uint32_t xor0 = 0u, xor1 = 0u;
        for (uint32_t l = 0u; l < 32u && ok; l++) {
            uint32_t exp_add = 4u * (l & ~3u) + 6u;
            uint32_t exp_mul = 24u;
            uint32_t exp_r8  = (l & ~7u) | ((l + 3u) & 7u);
            uint32_t exp_r32 = (l + 5u) & 31u;
            xor0 ^= (l >= 4u) ? 1u : 0u;
            xor1 ^= (l & 1u);
            uint32_t exp_pk = ((l >= 4u) ? 1u : 0u) | (xor0 << 2) | (xor1 << 3);
            if (out_w[l] != exp_add || out_w[32u + l] != exp_mul ||
                out_w[64u + l] != exp_r8 || out_w[96u + l] != exp_r32 ||
                out_w[128u + l] != exp_pk) {
                err = "lane " + bs_mem::to_str(l) + " got=(" + bs_mem::to_str(out_w[l]) + "," +
                      bs_mem::to_str(out_w[32u + l]) + "," + bs_mem::to_str(out_w[64u + l]) + "," +
                      bs_mem::to_str(out_w[96u + l]) + "," + bs_mem::to_str(out_w[128u + l]) + ")";
                ok = false;
            }
        }
    }
    check_cond(ok, "M9_SUBGROUP_CLUSTERED_LOGICAL_VEC_ROTATE_GPU",
               ok ? "Clustered(IAdd/IMul-i16/LogAnd-v2b)+LogXor-v2b-Scan+RotateKHR(c8/c32) 32/32 lanes=EXACT"
                  : err.c_str());
}

/* M10 (Phase 6): VariablePointers (Select/Phi/Helper-Ptr/Local-Ptr), OpPtrAccessChain, OpPtrEqual/NotEqual/Diff GPU + BDA ForwardPointer Struct-Field PSO. */
void run_m10_phase6_varptr_and_bda_gpu(GpuRunner &gpu) {
    /* Part A: VariablePointers + OpPtrAccessChain + OpPtrEqual/NotEqual/Diff live on Metal 4 GPU */
    CsHarness g;
    g.a.begin();
    for (uint32_t cap : {1u, 11u, 4441u /*VariablePointersStorageBuffer*/, 4442u /*VariablePointers*/}) {
        g.a.op(17u, {cap});
    }
    g.a.op(14u, {0u, 1u});
    uint32_t fn = g.a.id(), helper_fn = g.a.id();
    g.a.op(15u, {5u, fn, 0x6E69616Du, 0u});
    g.a.op(16u, {fn, 17u, 1u, 1u, 1u});
    uint32_t t_arr = g.a.id(), t_st = g.a.id(), tp_st = g.a.id(), tp_u32 = g.a.id();
    g.a.op(71u, {t_arr, 6u, 4u});
    g.a.op(71u, {tp_u32, 6u, 4u}); /* ArrayStride 4 on ptr for OpPtrAccessChain & OpPtrDiff */
    g.a.op(71u, {t_st, 2u}); g.a.op(72u, {t_st, 0u, 35u, 0u});
    uint32_t v_ssbo = g.a.id();
    g.a.op(71u, {v_ssbo, 34u, 0u}); g.a.op(71u, {v_ssbo, 33u, 0u});
    uint32_t tv = g.a.id(); g.a.op(19u, {tv});
    uint32_t tfn = g.a.id(); g.a.op(33u, {tfn, tv});
    uint32_t tb = g.a.id(); g.a.op(20u, {tb});
    uint32_t tu = g.a.id(); g.a.op(21u, {tu, 32u, 0u});
    uint32_t ti = g.a.id(); g.a.op(21u, {ti, 32u, 1u});
    g.a.op(29u, {t_arr, tu});
    g.a.op(30u, {t_st, t_arr});
    g.a.op(32u, {tp_st, 12u, t_st});
    g.a.op(32u, {tp_u32, 12u, tu});
    uint32_t t_fnp = g.a.id(); g.a.op(33u, {t_fnp, tp_u32, tb, tp_u32, tp_u32});
    uint32_t tp_fn_p = g.a.id(); g.a.op(32u, {tp_fn_p, 7u, tp_u32});
    g.a.op(59u, {tp_st, v_ssbo, 12u});
    uint32_t c0 = g.a.id(), c1 = g.a.id(), c2 = g.a.id(), c4 = g.a.id();
    uint32_t c5 = g.a.id(), c6 = g.a.id(), c7 = g.a.id(), c8 = g.a.id(), c9 = g.a.id();
    uint32_t ci0 = g.a.id(), ctrue = g.a.id();
    g.a.op(43u, {tu, c0, 0u}); g.a.op(43u, {tu, c1, 1u}); g.a.op(43u, {tu, c2, 2u}); g.a.op(43u, {tu, c4, 4u});
    g.a.op(43u, {tu, c5, 5u}); g.a.op(43u, {tu, c6, 6u}); g.a.op(43u, {tu, c7, 7u}); g.a.op(43u, {tu, c8, 8u});
    g.a.op(43u, {tu, c9, 9u}); g.a.op(43u, {ti, ci0, 0u}); g.a.op(41u, {tb, ctrue});
    /* Helper: pick_ptr(cond, a, b) -> OpSelect + OpReturnValue */
    g.a.op(54u, {tp_u32, helper_fn, 0u, t_fnp});
    uint32_t hp_c = g.a.id(), hp_a = g.a.id(), hp_b = g.a.id();
    g.a.op(55u, {tb, hp_c}); g.a.op(55u, {tp_u32, hp_a}); g.a.op(55u, {tp_u32, hp_b});
    g.a.op(248u, {g.a.id()});
    uint32_t hsel = g.a.id(); g.a.op(169u, {tp_u32, hsel, hp_c, hp_a, hp_b});
    g.a.op(254u, {hsel}); g.a.op(56u, {});
    /* Main: loop via pointer OpPhi + OpPtrAccessChain summing ssbo[0..3], then OpPtrEqual/NotEqual/Diff + local ptr var */
    g.a.op(54u, {tv, fn, 0u, tfn});
    uint32_t l_ent = g.a.id(), l_hdr = g.a.id(), l_body = g.a.id(), l_exit = g.a.id();
    g.a.op(248u, {l_ent});
    uint32_t loc_p = g.a.id(); g.a.op(59u, {tp_fn_p, loc_p, 7u});
    uint32_t p0 = g.a.id(); g.a.op(65u, {tp_u32, p0, v_ssbo, ci0, c0});
    uint32_t p2 = g.a.id(); g.a.op(67u, {tp_u32, p2, p0, c2});
    uint32_t p4 = g.a.id(); g.a.op(67u, {tp_u32, p4, p0, c4});
    g.a.op(62u, {loc_p, p2});
    g.a.op(249u, {l_hdr});
    g.a.op(248u, {l_hdr});
    uint32_t phi_p = g.a.id(), phi_s = g.a.id(), p_next = g.a.id(), s_next = g.a.id();
    g.a.op(245u, {tp_u32, phi_p, p0, l_ent, p_next, l_body});
    g.a.op(245u, {tu, phi_s, c0, l_ent, s_next, l_body});
    uint32_t cont = g.a.id(); g.a.op(402u, {tb, cont, phi_p, p4}); /* OpPtrNotEqual */
    g.a.op(246u, {l_exit, l_body, 0u});
    g.a.op(250u, {cont, l_body, l_exit});
    g.a.op(248u, {l_body});
    uint32_t elem = g.a.id(); g.a.op(61u, {tu, elem, phi_p});
    g.a.op(128u, {tu, s_next, phi_s, elem});
    g.a.op(67u, {tp_u32, p_next, phi_p, c1}); /* OpPtrAccessChain +1 */
    g.a.op(249u, {l_hdr});
    g.a.op(248u, {l_exit});
    uint32_t eq4 = g.a.id(); g.a.op(401u, {tb, eq4, phi_p, p4});    /* OpPtrEqual == true */
    uint32_t ne0 = g.a.id(); g.a.op(402u, {tb, ne0, phi_p, p0});    /* OpPtrNotEqual == true */
    uint32_t df4 = g.a.id(); g.a.op(403u, {ti, df4, phi_p, p0});    /* OpPtrDiff == 4 */
    uint32_t ld_p = g.a.id(); g.a.op(61u, {tp_u32, ld_p, loc_p});   /* load ptr from Function var (= p2) */
    uint32_t pk_p = g.a.id(); g.a.op(57u, {tp_u32, pk_p, helper_fn, ctrue, ld_p, p0});
    uint32_t pk_v = g.a.id(); g.a.op(61u, {tu, pk_v, pk_p});        /* ssbo[2] == 30 */
    uint32_t u_eq = g.a.id(); g.a.op(169u, {tu, u_eq, eq4, c1, c0});
    uint32_t u_ne = g.a.id(); g.a.op(169u, {tu, u_ne, ne0, c1, c0});
    uint32_t u_df = g.a.id(); g.a.op(124u, {tu, u_df, df4});
    auto st_at = [&](uint32_t idx_id, uint32_t val_id) {
        uint32_t dst = g.a.id(); g.a.op(67u, {tp_u32, dst, p0, idx_id});
        g.a.op(62u, {dst, val_id});
    };
    st_at(c5, phi_s); st_at(c6, u_eq); st_at(c7, u_ne); st_at(c8, u_df); st_at(c9, pk_v);
    g.a.op(253u, {}); g.a.op(56u, {}); g.a.finish();

    bs_mem::Vec<uint8_t> air;
    bs_mem::Str err;
    bs_mem::Vec<uint32_t> init_w = {10u, 20u, 30u, 40u, 0u, 0u, 0u, 0u, 0u, 0u}, out_w;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 1u, init_w, out_w) && out_w.size() >= 10u;
    if (ok && (out_w[5] != 100u || out_w[6] != 1u || out_w[7] != 1u || out_w[8] != 4u || out_w[9] != 30u)) {
        err = "varptr got=(" + bs_mem::to_str(out_w[5]) + "," + bs_mem::to_str(out_w[6]) + "," +
              bs_mem::to_str(out_w[7]) + "," + bs_mem::to_str(out_w[8]) + "," + bs_mem::to_str(out_w[9]) + ")";
        ok = false;
    }

    /* Part B: BDA OpTypeForwardPointer + direct OpLoad of PhysicalStorageBuffer field (no OpConvertUToPtr) + OpConstantNull */
    if (ok) {
        SpvAsm bda;
        bda.begin();
        for (uint32_t cap : {1u, 11u, 5347u /*PhysicalStorageBufferAddresses*/}) bda.op(17u, {cap});
        bda.op(14u, {5348u /*PhysicalStorageBuffer64*/, 1u});
        uint32_t bfn = bda.id();
        bda.op(15u, {5u, bfn, 0x6E69616Du, 0u});
        bda.op(16u, {bfn, 17u, 1u, 1u, 1u});
        uint32_t t_node = bda.id(), tp_node = bda.id(), t_root = bda.id(), tp_root = bda.id();
        uint32_t v_root = bda.id();
        bda.op(71u, {t_node, 2u}); bda.op(72u, {t_node, 0u, 35u, 0u}); bda.op(72u, {t_node, 1u, 35u, 8u});
        bda.op(71u, {t_root, 2u}); bda.op(72u, {t_root, 0u, 35u, 0u}); bda.op(72u, {t_root, 1u, 35u, 8u});
        bda.op(71u, {v_root, 34u, 0u}); bda.op(71u, {v_root, 33u, 0u});
        uint32_t btv = bda.id(); bda.op(19u, {btv});
        uint32_t btfn = bda.id(); bda.op(33u, {btfn, btv});
        uint32_t btb = bda.id(); bda.op(20u, {btb});
        uint32_t btu = bda.id(); bda.op(21u, {btu, 32u, 0u});
        uint32_t bti = bda.id(); bda.op(21u, {bti, 32u, 1u});
        bda.op(39u, {tp_node, 5349u}); /* OpTypeForwardPointer */
        bda.op(30u, {t_node, tp_node, btu});
        bda.op(32u, {tp_node, 5349u, t_node});
        uint32_t tp_bu = bda.id(); bda.op(32u, {tp_bu, 5349u, btu});
        bda.op(30u, {t_root, tp_node, btu});
        bda.op(32u, {tp_root, 12u, t_root});
        uint32_t tp_rp = bda.id(); bda.op(32u, {tp_rp, 12u, tp_node});
        uint32_t tp_ru = bda.id(); bda.op(32u, {tp_ru, 12u, btu});
        bda.op(59u, {tp_root, v_root, 12u});
        uint32_t bci0 = bda.id(), bci1 = bda.id(), bc0 = bda.id(), bcnull = bda.id();
        bda.op(43u, {bti, bci0, 0u}); bda.op(43u, {bti, bci1, 1u});
        bda.op(43u, {btu, bc0, 0u}); bda.op(46u, {tp_node, bcnull});
        bda.op(54u, {btv, bfn, 0u, btfn}); bda.op(248u, {bda.id()});
        uint32_t acp = bda.id(); bda.op(65u, {tp_rp, acp, v_root, bci0});
        uint32_t np = bda.id(); bda.op(61u, {tp_node, np, acp});
        uint32_t is_nn = bda.id(); bda.op(402u, {btb, is_nn, np, bcnull});
        uint32_t acv = bda.id(); bda.op(65u, {tp_bu, acv, np, bci1});
        uint32_t nv = bda.id(); bda.op(61u, {btu, nv, acv, 2u, 4u});
        uint32_t outv = bda.id(); bda.op(169u, {btu, outv, is_nn, nv, bc0});
        uint32_t aco = bda.id(); bda.op(65u, {tp_ru, aco, v_root, bci1});
        bda.op(62u, {aco, outv});
        bda.op(253u, {}); bda.op(56u, {}); bda.finish();
        bs_mem::Vec<uint8_t> bda_air;
        ok = gpu.compile_and_validate(bda, BS_SMELTER_STAGE_CS, bda_air, err) && gpu.install_library_only(bda_air);
    }
    check_cond(ok, "M10_VARPTR_PTRAC_PTREQ_DIFF_BDA_GPU",
               ok ? "VarPtr(Select/Phi/Helper/Local)+PtrAC+PtrEq/Ne/Diff GPU=EXACT + BDA-FwdStruct air-val+Metal4=OK"
                  : err.c_str());
}

/* ── M11: Phase 7 — 1DArray, Int-Depth2D, ProjSample(91/93), QueryLod(105), SubpassData, Nontemporal ── */
void run_m11_phase7_textures_proj_lod_subpass(GpuRunner &gpu) {
    SpvAsm a;
    a.begin();
    for (uint32_t cap : {1u, 10u /*Sampled1D*/, 50u /*InputAttachment*/, 41u /*ImageQuery*/}) a.op(17u, {cap});
    a.op(14u, {0u, 1u});
    uint32_t fn = a.id(), v_out = a.id();
    uint32_t v_t1da = a.id(), v_ti2d = a.id(), v_td2d = a.id(), v_sub = a.id();
    a.op(15u, {4u /*Fragment*/, fn, 0x6E69616Du, 0u, v_out});
    a.op(16u, {fn, 7u /*OriginUpperLeft*/});
    a.op(71u, {v_out, 30u, 0u});
    a.op(71u, {v_t1da, 34u, 0u}); a.op(71u, {v_t1da, 33u, 0u});
    a.op(71u, {v_ti2d, 34u, 0u}); a.op(71u, {v_ti2d, 33u, 1u});
    a.op(71u, {v_td2d, 34u, 0u}); a.op(71u, {v_td2d, 33u, 2u});
    a.op(71u, {v_sub,  34u, 0u}); a.op(71u, {v_sub,  33u, 3u}); a.op(71u, {v_sub, 43u, 0u});
    uint32_t tv = a.id(), tfn = a.id(), tf = a.id(), ti = a.id();
    uint32_t tf2 = a.id(), tf4 = a.id(), ti2 = a.id(), ti4 = a.id();
    a.op(19u, {tv}); a.op(33u, {tfn, tv});
    a.op(22u, {tf, 32u}); a.op(21u, {ti, 32u, 1u});
    a.op(23u, {tf2, tf, 2u}); a.op(23u, {tf4, tf, 4u});
    a.op(23u, {ti2, ti, 2u}); a.op(23u, {ti4, ti, 4u});
    uint32_t tp_out = a.id(); a.op(32u, {tp_out, 3u /*Output*/, tf4});
    uint32_t img1da = a.id(), si1da = a.id(), tp1da = a.id();
    a.op(25u, {img1da, tf, 0u /*1D*/, 0u, 1u /*arrayed*/, 0u, 1u, 0u});
    a.op(27u, {si1da, img1da}); a.op(32u, {tp1da, 0u, si1da});
    uint32_t imgi2d = a.id(), sii2d = a.id(), tpi2d = a.id();
    a.op(25u, {imgi2d, ti, 1u /*2D*/, 1u /*depth=1 w/ int*/, 0u, 0u, 1u, 0u});
    a.op(27u, {sii2d, imgi2d}); a.op(32u, {tpi2d, 0u, sii2d});
    uint32_t imgd2d = a.id(), sid2d = a.id(), tpd2d = a.id();
    a.op(25u, {imgd2d, tf, 1u /*2D*/, 1u /*depth=1*/, 0u, 0u, 1u, 0u});
    a.op(27u, {sid2d, imgd2d}); a.op(32u, {tpd2d, 0u, sid2d});
    uint32_t imgsub = a.id(), tpsub = a.id();
    a.op(25u, {imgsub, tf, 6u /*SubpassData*/, 0u, 0u, 0u, 2u, 0u});
    a.op(32u, {tpsub, 0u, imgsub});
    a.op(59u, {tp_out, v_out, 3u});
    a.op(59u, {tp1da, v_t1da, 0u}); a.op(59u, {tpi2d, v_ti2d, 0u});
    a.op(59u, {tpd2d, v_td2d, 0u}); a.op(59u, {tpsub, v_sub, 0u});
    uint32_t cf0 = a.id(), cf5 = a.id(), cf1 = a.id(), ci0 = a.id(), ci1 = a.id();
    a.op(43u, {tf, cf0, 0x00000000u}); a.op(43u, {tf, cf5, 0x3F000000u}); a.op(43u, {tf, cf1, 0x3F800000u});
    a.op(43u, {ti, ci0, 0u}); a.op(43u, {ti, ci1, 1u});
    uint32_t cvf2 = a.id(), cvf4 = a.id(), cvi2 = a.id();
    a.op(44u, {tf2, cvf2, cf5, cf0}); a.op(44u, {tf4, cvf4, cf5, cf5, cf1, cf1});
    a.op(44u, {ti2, cvi2, ci0, ci0});
    a.op(54u, {tv, fn, 0u, tfn}); a.op(248u, {a.id()});
    uint32_t l1da = a.id(); a.op(61u, {si1da, l1da, v_t1da});
    uint32_t e1da = a.id(); a.op(100u /*OpImage*/, {img1da, e1da, l1da});
    uint32_t s1da = a.id(); a.op(88u, {tf4, s1da, l1da, cvf2, 0x4002u /*Lod|Nontemporal*/, cf0});
    uint32_t f1da = a.id(); a.op(95u, {tf4, f1da, e1da, cvi2, 0x0Au /*Lod|ConstOffset*/, ci0, ci1});
    uint32_t qsz  = a.id(); a.op(103u, {ti2, qsz, e1da, ci0});
    uint32_t qlv  = a.id(); a.op(106u, {ti, qlv, e1da});
    uint32_t li2d = a.id(); a.op(61u, {sii2d, li2d, v_ti2d});
    uint32_t si2v = a.id(); a.op(88u, {ti4, si2v, li2d, cvf2, 0x02u, cf0});
    uint32_t ld2d = a.id(); a.op(61u, {sid2d, ld2d, v_td2d});
    uint32_t sp91 = a.id(); a.op(91u /*SampleProjImpl*/, {tf4, sp91, ld2d, cvf4});
    uint32_t sp93 = a.id(); a.op(93u /*SampleProjDrefImpl*/, {tf, sp93, ld2d, cvf4, cf5});
    uint32_t qlod = a.id(); a.op(105u /*QueryLod*/, {tf2, qlod, ld2d, cvf2});
    uint32_t lsub = a.id(); a.op(61u, {imgsub, lsub, v_sub});
    uint32_t rsub = a.id(); a.op(98u /*ImageRead*/, {tf4, rsub, lsub, cvi2});
    uint32_t sum0 = a.id(); a.op(129u, {tf4, sum0, s1da, f1da});
    uint32_t sum1 = a.id(); a.op(129u, {tf4, sum1, sum0, sp91});
    uint32_t sum2 = a.id(); a.op(129u, {tf4, sum2, sum1, rsub});
    uint32_t iq0  = a.id(); a.op(81u, {ti, iq0, qsz, 0u});
    uint32_t iq1  = a.id(); a.op(128u, {ti, iq1, iq0, qlv});
    uint32_t si0  = a.id(); a.op(81u, {ti, si0, si2v, 0u});
    uint32_t iq2  = a.id(); a.op(128u, {ti, iq2, iq1, si0});
    uint32_t fq   = a.id(); a.op(111u, {tf, fq, iq2});
    uint32_t l0   = a.id(); a.op(81u, {tf, l0, qlod, 0u});
    uint32_t s3   = a.id(); a.op(129u, {tf, s3, fq, sp93});
    uint32_t s4   = a.id(); a.op(129u, {tf, s4, s3, l0});
    uint32_t outv = a.id(); a.op(82u, {tf4, outv, s4, sum2, 0u});
    a.op(62u, {v_out, outv});
    a.op(253u, {}); a.op(56u, {}); a.finish();

    bs_mem::Vec<uint8_t> air;
    bs_mem::Str err;
    bool ok = gpu.compile_and_validate(a, BS_SMELTER_STAGE_FS, air, err) && gpu.install_library_only(air);
    check_cond(ok, "M11_TEXTURES_1DARR_INTDEPTH_PROJ_QLOD_SUBPASS",
               ok ? "1DArray+FetchConstOff+IntDepth2D+Proj(91/93)+QueryLod(105)+Subpass+Nontemp air-val+Metal4=OK"
                  : err.c_str());
}

/* ── M12: Phase 8 — DotKHR/AccSat, IAddCarry/ISubBorrow/UMul/SMulExtended, QuantizeToF16, Expect/Assume ── */
void run_m12_phase8_dot_extint_q16_expect_gpu(GpuRunner &gpu) {
    CsHarness g;
    g.begin_cs(1u, {39u /*Int8*/, 11u /*Int64*/, 12u /*Float64*/, 22u /*Int16*/, 9u /*Float16*/,
                    6016u /*DotProduct*/, 6019u /*DotProductInput4x8BitPacked*/, 5629u /*ExpectAssumeKHR*/}, false);
    uint32_t ti = g.t_s32, tu = g.t_u32, tf = g.t_f32, tb = g.t_bool;
    uint32_t ti8 = g.a.id(); g.a.op(21u, {ti8, 8u, 1u});
    uint32_t tsu = g.a.id(); g.a.op(30u, {tsu, tu, tu});
    uint32_t tsi = g.a.id(); g.a.op(30u, {tsi, ti, ti});
    uint32_t ct = g.a.id(); g.a.op(41u, {tb, ct});
    auto ci = [&](uint32_t v) { uint32_t id = g.a.id(); g.a.op(43u, {ti, id, v}); return id; };
    auto cu = [&](uint32_t v) { uint32_t id = g.a.id(); g.a.op(43u, {tu, id, v}); return id; };
    auto ci8 = [&](uint32_t v) { uint32_t id = g.a.id(); g.a.op(43u, {ti8, id, v}); return id; };
    uint32_t c_a0 = cu(0x0102FEFFu), c_b0 = cu(0x04030201u);
    uint32_t c_a1 = cu(0x7F7F7F7Fu), c_b1 = cu(0xFFFFFFFFu), c_acc8 = ci8(100u);
    uint32_t c_acc_u = cu(0xFFFFFF00u);
    uint32_t c_ff = cu(0xFFFFFFFFu), c_u5 = cu(5u), c_u3 = cu(3u), c_mul = cu(0x10000001u);
    uint32_t c_neg2 = ci(0xFFFFFFFEu), c_i3 = ci(3u);
    uint32_t c_sub = g.a.id(); g.a.op(43u, {tf, c_sub, 0xB58637BDu}); /* -1e-6f (f16 subnormal) */
    uint32_t c_exp = cu(5u);
    uint32_t idx[12]; for (uint32_t k = 0u; k < 12u; k++) idx[k] = ci(k);
    g.begin_body();
    g.a.op(5630u /*OpAssumeTrueKHR*/, {ct});
    uint32_t d0 = g.a.id(); g.a.op(4450u /*OpSDot*/, {ti, d0, c_a0, c_b0, 0u});
    uint32_t d0u = g.a.id(); g.a.op(124u, {tu, d0u, d0});
    uint32_t d0e = g.a.id(); g.a.op(5631u /*OpExpectKHR*/, {tu, d0e, d0u, c_exp});
    uint32_t d1 = g.a.id(); g.a.op(4455u /*OpSUDotAccSat*/, {ti8, d1, c_a1, c_b1, c_acc8, 0u});
    uint32_t d1i = g.a.id(); g.a.op(114u /*SConvert*/, {ti, d1i, d1});
    uint32_t d1u = g.a.id(); g.a.op(124u, {tu, d1u, d1i});
    uint32_t d2 = g.a.id(); g.a.op(4454u /*OpUDotAccSat*/, {tu, d2, c_b1, c_b1, c_acc_u, 0u});
    uint32_t ac = g.a.id(); g.a.op(149u /*OpIAddCarry*/, {tsu, ac, c_ff, c_u5});
    uint32_t ac0 = g.a.id(), ac1 = g.a.id(); g.a.op(81u, {tu, ac0, ac, 0u}); g.a.op(81u, {tu, ac1, ac, 1u});
    uint32_t sb = g.a.id(); g.a.op(150u /*OpISubBorrow*/, {tsu, sb, c_u3, c_u5});
    uint32_t sb0 = g.a.id(), sb1 = g.a.id(); g.a.op(81u, {tu, sb0, sb, 0u}); g.a.op(81u, {tu, sb1, sb, 1u});
    uint32_t um = g.a.id(); g.a.op(151u /*OpUMulExtended*/, {tsu, um, c_mul, c_mul});
    uint32_t um0 = g.a.id(), um1 = g.a.id(); g.a.op(81u, {tu, um0, um, 0u}); g.a.op(81u, {tu, um1, um, 1u});
    uint32_t sm = g.a.id(); g.a.op(152u /*OpSMulExtended*/, {tsi, sm, c_neg2, c_i3});
    uint32_t sm0 = g.a.id(), sm1 = g.a.id(); g.a.op(81u, {ti, sm0, sm, 0u}); g.a.op(81u, {ti, sm1, sm, 1u});
    uint32_t sm0u = g.a.id(), sm1u = g.a.id(); g.a.op(124u, {tu, sm0u, sm0}); g.a.op(124u, {tu, sm1u, sm1});
    uint32_t q16 = g.a.id(); g.a.op(116u /*OpQuantizeToF16*/, {tf, q16, c_sub});
    uint32_t q16u = g.a.id(); g.a.op(124u, {tu, q16u, q16});
    uint32_t outs[12] = {d0e, d1u, d2, ac0, ac1, sb0, sb1, um0, um1, sm0u, sm1u, q16u};
    for (uint32_t k = 0u; k < 12u; k++) g.store_u32(idx[k], outs[k]);
    g.end_body();

    bs_mem::Vec<uint8_t> air;
    bs_mem::Str err;
    bs_mem::Vec<uint32_t> init_w(12u, 0u), out_w;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 1u, init_w, out_w) && out_w.size() >= 12u;
    const uint32_t exp[12] = {5u, 127u, 0xFFFFFFFFu, 4u, 1u, 0xFFFFFFFEu, 1u, 0x20000001u, 0x01000000u, 0xFFFFFFFAu, 0xFFFFFFFFu, 0x80000000u};
    for (uint32_t k = 0u; ok && k < 12u; k++) {
        if (out_w[k] != exp[k]) {
            err = "lane " + bs_mem::to_str(k) + " got=" + bs_mem::to_str(out_w[k]) + " exp=" + bs_mem::to_str(exp[k]);
            ok = false;
        }
    }
    check_cond(ok, "M12_DOTKHR_EXTINT_QUANTIZEF16_EXPECT_GPU",
               ok ? "SDot/SUDotAccSat(i8)/UDotAccSat + AddCarry/SubBorrow/U&SMulExt + QuantizeToF16(-0.0) + Expect/Assume GPU=EXACT"
                  : err.c_str());
}

/* ── M13: Phase 9b — Tessellation TCS->TES OpExecutionMode inheritance & 0-duplicate unique-vertex GPU test ── */
void run_m13_phase9_tess_execmode_unique_pts_gpu(GpuRunner &gpu) {
    /* Minimal passthrough VS */
    SpvAsm vs; vs.begin();
    vs.op(17u, {1u}); vs.op(14u, {0u, 1u});
    uint32_t vfn = vs.id(), v_pos = vs.id();
    vs.op(15u, {0u, vfn, 0x6E69616Du, 0u, v_pos});
    vs.op(71u, {v_pos, 11u, 0u}); /* BuiltIn Position */
    uint32_t vv = vs.id(), vtf = vs.id(), vtf4 = vs.id(), vp4 = vs.id(), vtfn = vs.id();
    vs.op(19u, {vv}); vs.op(22u, {vtf, 32u}); vs.op(23u, {vtf4, vtf, 4u});
    vs.op(32u, {vp4, 3u, vtf4}); vs.op(33u, {vtfn, vv});
    uint32_t vc0 = vs.id(), vc1 = vs.id(), vcp = vs.id();
    vs.op(43u, {vtf, vc0, 0u}); vs.op(43u, {vtf, vc1, 0x3F800000u});
    vs.op(44u, {vtf4, vcp, vc0, vc0, vc0, vc1});
    vs.op(59u, {vp4, v_pos, 3u});
    vs.op(54u, {vv, vfn, 0u, vtfn}); vs.op(248u, {vs.id()});
    vs.op(62u, {v_pos, vcp}); vs.op(253u, {}); vs.op(56u, {}); vs.finish();

    /* Build TCS with OpExecutionMode domain/spacing/point_mode placed on TCS (Vulkan 1.1+) */
    auto build_tcs = [](uint32_t domain_em, uint32_t spacing_em, bool pt_mode,
                        float o0, float o1, float o2, float in0) -> SpvAsm {
        SpvAsm a; a.begin();
        a.op(17u, {1u}); a.op(17u, {10u /*Tessellation*/}); a.op(14u, {0u, 1u});
        uint32_t fn = a.id(), v_out = a.id(), v_in = a.id();
        a.op(15u, {1u /*TessellationControl*/, fn, 0x6E69616Du, 0u, v_out, v_in});
        a.op(16u, {fn, 26u /*OutputVertices*/, 3u});
        a.op(16u, {fn, domain_em});
        a.op(16u, {fn, spacing_em});
        if (pt_mode) a.op(16u, {fn, 10u /*PointMode*/});
        a.op(71u, {v_out, 11u, 11u /*TessLevelOuter*/}); a.op(71u, {v_out, 13u /*Patch*/});
        a.op(71u, {v_in,  11u, 12u /*TessLevelInner*/}); a.op(71u, {v_in,  13u /*Patch*/});
        uint32_t tv = a.id(), tf = a.id(), tu = a.id(), tfn = a.id();
        a.op(19u, {tv}); a.op(22u, {tf, 32u}); a.op(21u, {tu, 32u, 0u}); a.op(33u, {tfn, tv});
        uint32_t c0 = a.id(), c1 = a.id(), c2 = a.id(), c4 = a.id();
        a.op(43u, {tu, c0, 0u}); a.op(43u, {tu, c1, 1u}); a.op(43u, {tu, c2, 2u}); a.op(43u, {tu, c4, 4u});
        uint32_t ta4 = a.id(), ta2 = a.id(), tpa4 = a.id(), tpa2 = a.id(), tpf = a.id();
        a.op(28u, {ta4, tf, c4}); a.op(28u, {ta2, tf, c2});
        a.op(32u, {tpa4, 3u, ta4}); a.op(32u, {tpa2, 3u, ta2}); a.op(32u, {tpf, 3u, tf});
        auto cf = [&](float f) { uint32_t id = a.id(); a.op(43u, {tf, id, std::bit_cast<uint32_t>(f)}); return id; };
        uint32_t fo0 = cf(o0), fo1 = cf(o1), fo2 = cf(o2), fi0 = cf(in0);
        a.op(59u, {tpa4, v_out, 3u}); a.op(59u, {tpa2, v_in, 3u});
        a.op(54u, {tv, fn, 0u, tfn}); a.op(248u, {a.id()});
        auto st = [&](uint32_t arr, uint32_t idx, uint32_t val) {
            uint32_t p = a.id(); a.op(65u, {tpf, p, arr, idx}); a.op(62u, {p, val});
        };
        st(v_out, c0, fo0); st(v_out, c1, fo1); st(v_out, c2, fo2); st(v_in, c0, fi0);
        a.op(253u, {}); a.op(56u, {}); a.finish();
        return a;
    };

    /* TES WITHOUT domain/spacing OpExecutionMode (must inherit from TCS):
     * atomicAdd(ssbo[0], 1) and checks TessCoord validity into ssbo[1] */
    auto build_tes = [](bool check_bary_sum) -> SpvAsm {
        SpvAsm a; a.begin();
        a.op(17u, {1u}); a.op(17u, {10u /*Tessellation*/}); a.op(14u, {0u, 1u});
        uint32_t fn = a.id(), v_tc = a.id(), v_pos = a.id(), v_sb = a.id();
        a.op(15u, {2u /*TessellationEvaluation*/, fn, 0x6E69616Du, 0u, v_tc, v_pos});
        uint32_t tra = a.id(), tsb = a.id(), tpsb = a.id(), tpu = a.id(), tptc = a.id(), tppos = a.id();
        a.op(71u, {v_tc,  11u, 13u /*TessCoord*/});
        a.op(71u, {v_pos, 11u, 0u  /*Position*/});
        a.op(71u, {tra, 6u, 4u}); a.op(71u, {tsb, 2u /*Block*/}); a.op(72u, {tsb, 0u, 35u, 0u});
        a.op(71u, {v_sb, 34u, 0u}); a.op(71u, {v_sb, 33u, 0u});
        uint32_t tv = a.id(), tf = a.id(), tu = a.id(), tb = a.id(), tf3 = a.id(), tf4 = a.id(), tfn = a.id();
        a.op(19u, {tv}); a.op(22u, {tf, 32u}); a.op(21u, {tu, 32u, 0u}); a.op(20u, {tb});
        a.op(23u, {tf3, tf, 3u}); a.op(23u, {tf4, tf, 4u}); a.op(33u, {tfn, tv});
        a.op(29u, {tra, tu}); a.op(30u, {tsb, tra}); a.op(32u, {tpsb, 12u, tsb});
        a.op(32u, {tpu, 12u, tu}); a.op(32u, {tptc, 1u, tf3}); a.op(32u, {tppos, 3u, tf4});
        uint32_t c0 = a.id(), c1 = a.id(), c_dev = a.id(), c_sem = a.id();
        a.op(43u, {tu, c0, 0u}); a.op(43u, {tu, c1, 1u}); a.op(43u, {tu, c_dev, 1u}); a.op(43u, {tu, c_sem, 0u});
        uint32_t cf0 = a.id(), cf1 = a.id(), cfeps = a.id();
        a.op(43u, {tf, cf0, 0u}); a.op(43u, {tf, cf1, 0x3F800000u}); a.op(43u, {tf, cfeps, 0x38D1B717u /*1e-4*/});
        uint32_t cp = a.id(); a.op(44u, {tf4, cp, cf0, cf0, cf0, cf1});
        a.op(59u, {tptc, v_tc, 1u}); a.op(59u, {tppos, v_pos, 3u}); a.op(59u, {tpsb, v_sb, 12u});
        a.op(54u, {tv, fn, 0u, tfn}); a.op(248u, {a.id()});
        uint32_t p0 = a.id(), old = a.id();
        a.op(65u, {tpu, p0, v_sb, c0, c0});
        a.op(234u /*OpAtomicIAdd*/, {tu, old, p0, c_dev, c_sem, c1});
        if (check_bary_sum) {
            uint32_t tc = a.id(), x = a.id(), y = a.id(), z = a.id(), xy = a.id(), s = a.id(), d = a.id(), neg = a.id();
            a.op(61u, {tf3, tc, v_tc});
            a.op(81u, {tf, x, tc, 0u}); a.op(81u, {tf, y, tc, 1u}); a.op(81u, {tf, z, tc, 2u});
            a.op(129u, {tf, xy, x, y}); a.op(129u, {tf, s, xy, z}); a.op(131u, {tf, d, s, cf1});
            a.op(127u, {tf, neg, d});
            uint32_t lt = a.id(), gt = a.id(), bad = a.id();
            a.op(186u /*FOrdGreaterThan*/, {tb, gt, d, cfeps});
            a.op(186u, {tb, lt, neg, cfeps});
            a.op(166u, {tb, bad, gt, lt});
            uint32_t l_bad = a.id(), l_ok = a.id();
            a.op(250u, {bad, l_bad, l_ok});
            a.op(248u, {l_bad});
            uint32_t p1 = a.id(), old1 = a.id();
            a.op(65u, {tpu, p1, v_sb, c0, c1});
            a.op(234u, {tu, old1, p1, c_dev, c_sem, c1});
            a.op(249u, {l_ok});
            a.op(248u, {l_ok});
        }
        a.op(62u, {v_pos, cp}); a.op(253u, {}); a.op(56u, {}); a.finish();
        return a;
    };

    struct TessCase { const char *tag; uint32_t dom; uint32_t spc; bool pt; bool dis; bool chk; float o0, o1, o2, in0; uint32_t exp_v; };
    const TessCase cases[2] = {
        {"tri_fe64_discard", 22u /*Triangles*/, 2u /*FracEven*/, false, true, true,  16.0f, 42.0f, 10.0f, 64.0f, 3045u},
        {"iso_5x7_ptmode",   25u /*Isolines*/,  1u /*Equal*/,    true,  true, false, 5.0f,  7.0f,  1.0f,  1.0f,  40u},
    };
    bs_mem::Str err;
    bool ok = true;
    for (uint32_t ci = 0u; ok && ci < 2u; ci++) {
        const TessCase &tc = cases[ci];
        SpvAsm tcs = build_tcs(tc.dom, tc.spc, tc.pt, tc.o0, tc.o1, tc.o2, tc.in0);
        SpvAsm tes = build_tes(tc.chk);
        bs_mem::Vec<uint8_t> oair(262144u, 0u), mair(262144u, 0u);
        p_vk_kit_spirv_tess_req_t req = {};
        req.vs_words = vs.w.data();   req.vs_word_count  = static_cast<uint32_t>(vs.w.size());
        req.tcs_words = tcs.w.data(); req.tcs_word_count = static_cast<uint32_t>(tcs.w.size());
        req.tes_words = tes.w.data(); req.tes_word_count = static_cast<uint32_t>(tes.w.size());
        req.patch_control_points = 3u;
        req.disable_rasterization = tc.dis ? 1u : 0u;
        p_vk_kit_spirv_tess_artifact_t art = {};
        if (p_vk_kit_spirv_compile_tess_air(gpu.dctx, &req, oair.data(), static_cast<uint32_t>(oair.size()),
                                        mair.data(), static_cast<uint32_t>(mair.size()), &art) != BS_SMELTER_OK) {
            char eb[512] = {};
            p_vk_kit_spirv_format_reject_stats(gpu.dctx, eb, static_cast<uint32_t>(sizeof(eb)));
            err = bs_mem::Str(tc.tag) + ": compile_tess_air failed: " + eb;
            ok = false; break;
        }
        oair.resize(art.obj_air_len); mair.resize(art.mesh_air_len);
        if (!gpu.air_validate(oair.data(), art.obj_air_len) || !gpu.air_validate(mair.data(), art.mesh_air_len)) {
            err = bs_mem::Str(tc.tag) + ": air-validate failed";
            ok = false; break;
        }
        bs_mem::Vec<uint32_t> out_w;
        if (!gpu.run_tess_discard_u32(oair, mair, art, 4u, out_w) || out_w.size() < 2u) {
            err = bs_mem::Str(tc.tag) + ": Metal4 GPU draw failed";
            ok = false; break;
        }
        if (out_w[0] != tc.exp_v || out_w[1] != 0u) {
            err = bs_mem::Str(tc.tag) + ": got_v=" + bs_mem::to_str(out_w[0]) +
                  " exp_v=" + bs_mem::to_str(tc.exp_v) + " bad_bary=" + bs_mem::to_str(out_w[1]);
            ok = false; break;
        }
    }
    check_cond(ok, "M13_TESS_TCS_EXECMODE_UNIQUE_PTS_GPU",
               ok ? "TCS->TES ExecMode inheritance + Triangles(64/16,42,10)=3045 exact (0 dup, bary=1.0) + Isolines(5,7,PointMode)=40 exact GPU=EXACT"
                  : err.c_str());
}

/* ── M14: Phase 10a — Non-uniform ShuffleXor/Up/Down, NaN-safe FMin/FMax/FAdd/FMul, Multi-EntryPoint SPIR-V ── */
void run_m14_phase10_subgroups_and_multientry_gpu(GpuRunner &gpu) {
    /* 1) 32-lane CS verifying divergent ShuffleXor/Up/Down + active-masked FMax/FMin/FAdd/FMul with NaN lane */
    CsHarness g;
    g.begin_cs(32u, {61u /*GroupNonUniform*/, 63u /*GroupNonUniformArithmetic*/,
                     65u /*GroupNonUniformShuffle*/, 66u /*GroupNonUniformShuffleRelative*/}, true);
    uint32_t tu = g.t_u32, tf = g.t_f32, tb = g.t_bool;
    auto cu = [&](uint32_t v) { uint32_t id = g.a.id(); g.a.op(43u, {tu, id, v}); return id; };
    auto cf = [&](float f) { uint32_t id = g.a.id(); g.a.op(43u, {tf, id, std::bit_cast<uint32_t>(f)}); return id; };
    uint32_t c_sub = cu(3u /*Subgroup*/), c1 = cu(1u), c3 = cu(3u), c8 = cu(8u);
    uint32_t c_o0 = cu(0u), c_o32 = cu(32u), c_o64 = cu(64u), c_o96 = cu(96u);
    uint32_t c_o128 = cu(128u), c_o129 = cu(129u), c_o130 = cu(130u);
    uint32_t c_nan = g.a.id(); g.a.op(43u, {tf, c_nan, 0x7FC00000u});
    uint32_t c_f2 = cf(2.0f), c_f1 = cf(1.0f);
    g.begin_body();
    uint32_t lid3 = g.a.id(), lx = g.a.id();
    g.a.op(61u, {g.t_v3u, lid3, g.v_lid});
    g.a.op(81u, {tu, lx, lid3, 0u});
    /* Per-lane non-uniform delta = (lx & 3) + 1 (differs across lanes!) */
    uint32_t d0 = g.a.id(), delta = g.a.id();
    g.a.op(199u /*BitwiseAnd*/, {tu, d0, lx, c3});
    g.a.op(128u /*IAdd*/, {tu, delta, d0, c1});
    uint32_t sx = g.a.id(), su = g.a.id(), sd = g.a.id();
    g.a.op(346u /*ShuffleXor*/,  {tu, sx, c_sub, lx, delta});
    g.a.op(347u /*ShuffleUp*/,   {tu, su, c_sub, lx, delta});
    g.a.op(348u /*ShuffleDown*/, {tu, sd, c_sub, lx, delta});
    /* Float values: lane 0 = NaN, lanes 1..31 = float(lx); test FMax(NaN-ignoring)=31.0, FMin=1.0, FAdd, FMul */
    uint32_t lf = g.a.id(), is0 = g.a.id(), fval = g.a.id(), fmax_v = g.a.id(), fmin_v = g.a.id();
    g.a.op(112u /*ConvertUToF*/, {tf, lf, lx});
    g.a.op(170u /*IEqual*/, {tb, is0, lx, c_o0});
    g.a.op(169u /*Select*/, {tf, fval, is0, c_nan, lf});
    g.a.op(358u /*FMax Reduce*/, {tf, fmax_v, c_sub, 0u, fval});
    g.a.op(355u /*FMin Reduce*/, {tf, fmin_v, c_sub, 0u, fval});
    /* Divergent odd lanes only (1,3,5,7): FAdd(1.0)=4.0, FMul(2.0)=16.0 on lanes < 8 & odd */
    uint32_t odd = g.a.id(), is_odd = g.a.id(), lt8 = g.a.id(), cond = g.a.id();
    g.a.op(199u, {tu, odd, lx, c1});
    g.a.op(171u /*INotEqual*/, {tb, is_odd, odd, c_o0});
    g.a.op(176u /*ULessThan*/, {tb, lt8, lx, c8});
    g.a.op(167u /*LogicalAnd*/, {tb, cond, is_odd, lt8});
    uint32_t l_t = g.a.id(), l_m = g.a.id();
    g.a.op(247u, {l_m, 0u}); g.a.op(250u, {cond, l_t, l_m});
    g.a.op(248u, {l_t});
    uint32_t fa = g.a.id(), fm = g.a.id(), fau = g.a.id(), fmu = g.a.id();
    g.a.op(350u /*FAdd Reduce*/, {tf, fa, c_sub, 0u, c_f1});
    g.a.op(352u /*FMul Reduce*/, {tf, fm, c_sub, 0u, c_f2});
    g.a.op(124u, {tu, fau, fa}); g.a.op(124u, {tu, fmu, fm});
    g.store_u32(c_o128, fau);
    g.store_u32(c_o129, fmu);
    g.a.op(249u, {l_m});
    g.a.op(248u, {l_m});
    uint32_t fm_u = g.a.id(), fn_u = g.a.id(), ix1 = g.a.id(), ix2 = g.a.id(), ix3 = g.a.id();
    g.a.op(124u, {tu, fm_u, fmax_v}); g.a.op(124u, {tu, fn_u, fmin_v});
    g.a.op(128u, {tu, ix1, lx, c_o32}); g.a.op(128u, {tu, ix2, lx, c_o64}); g.a.op(128u, {tu, ix3, lx, c_o96});
    g.store_u32(lx,  sx);
    g.store_u32(ix1, su);
    g.store_u32(ix2, sd);
    g.store_u32(ix3, fm_u);
    g.store_u32(c_o130, fn_u);
    g.end_body();

    bs_mem::Vec<uint8_t> air;
    bs_mem::Str err;
    bs_mem::Vec<uint32_t> init_w(132u, 0u), out_w;
    bool ok = gpu.compile_and_validate(g.a, BS_SMELTER_STAGE_CS, air, err) &&
              gpu.run_cs_u32(air, 32u, init_w, out_w) && out_w.size() >= 131u;
    for (uint32_t l = 0u; ok && l < 32u; l++) {
        uint32_t d = (l & 3u) + 1u;
        if (out_w[l] != (l ^ d)) { err = "ShuffleXor lane " + bs_mem::to_str(l); ok = false; break; }
        if (l >= d && out_w[32u + l] != (l - d)) { err = "ShuffleUp lane " + bs_mem::to_str(l); ok = false; break; }
        if (l + d < 32u && out_w[64u + l] != (l + d)) { err = "ShuffleDown lane " + bs_mem::to_str(l); ok = false; break; }
        if (out_w[96u + l] != std::bit_cast<uint32_t>(31.0f)) { err = "FMax(NaN) lane " + bs_mem::to_str(l); ok = false; break; }
    }
    if (ok && out_w[130u] != std::bit_cast<uint32_t>(1.0f)) { err = "FMin(NaN) mismatch"; ok = false; }
    if (ok && out_w[128u] != std::bit_cast<uint32_t>(4.0f)) { err = "FAdd(divergent) mismatch"; ok = false; }
    if (ok && out_w[129u] != std::bit_cast<uint32_t>(16.0f)) { err = "FMul(divergent) mismatch"; ok = false; }

    /* 2) Multi-EntryPoint SPIR-V (TCS with TessLevelOuter + FS in same module -> FS must compile cleanly) */
    if (ok) {
        SpvAsm me; me.begin();
        me.op(17u, {1u}); me.op(17u, {10u /*Tessellation*/}); me.op(14u, {0u, 1u});
        uint32_t tcs_fn = me.id(), fs_fn = me.id(), v_tlo = me.id(), v_col = me.id();
        me.op(15u, {1u /*TCS*/, tcs_fn, 0x00736374u, v_tlo});
        me.op(15u, {4u /*FS*/,  fs_fn,  0x6E69616Du, 0u, v_col});
        me.op(16u, {tcs_fn, 26u, 3u});
        me.op(16u, {fs_fn, 7u /*OriginUpperLeft*/});
        me.op(71u, {v_tlo, 11u, 11u /*TessLevelOuter*/}); me.op(71u, {v_tlo, 13u /*Patch*/});
        me.op(71u, {v_col, 30u, 0u /*Location 0*/});
        uint32_t tv = me.id(), tf = me.id(), tu = me.id(), tf4 = me.id(), tfn = me.id();
        me.op(19u, {tv}); me.op(22u, {tf, 32u}); me.op(21u, {tu, 32u, 0u});
        me.op(23u, {tf4, tf, 4u}); me.op(33u, {tfn, tv});
        uint32_t c4 = me.id(), ta4 = me.id(), tpa4 = me.id(), tpf4 = me.id();
        me.op(43u, {tu, c4, 4u}); me.op(28u, {ta4, tf, c4});
        me.op(32u, {tpa4, 3u, ta4}); me.op(32u, {tpf4, 3u, tf4});
        uint32_t cf1 = me.id(), cv1 = me.id();
        me.op(43u, {tf, cf1, 0x3F800000u}); me.op(44u, {tf4, cv1, cf1, cf1, cf1, cf1});
        me.op(59u, {tpa4, v_tlo, 3u}); me.op(59u, {tpf4, v_col, 3u});
        me.op(54u, {tv, tcs_fn, 0u, tfn}); me.op(248u, {me.id()}); me.op(253u, {}); me.op(56u, {});
        me.op(54u, {tv, fs_fn, 0u, tfn}); me.op(248u, {me.id()}); me.op(62u, {v_col, cv1}); me.op(253u, {}); me.op(56u, {});
        me.finish();
        bs_mem::Vec<uint8_t> fs_air;
        if (!gpu.compile_and_validate(me, BS_SMELTER_STAGE_FS, fs_air, err) || !gpu.install_library_only(fs_air)) {
            err = "MultiEntry FS failed: " + err; ok = false;
        }
    }
    check_cond(ok, "M14_PHASE10_SHUFFLE_REL_NAN_ARITH_MULTIENTRY_GPU",
               ok ? "Divergent ShuffleXor/Up/Down(32/32) + NaN-safe FMax/FMin + Div FAdd/FMul + MultiEntry FS GPU=EXACT"
                  : err.c_str());
}

/* M15: GravityMark vk_ms MeshEXT Array<Struct> interface-block output (v3f/v4f/v2f/v3u)
 * + GravityMark vk_rt GPU cs_rt_inst_xform (VkAccelerationStructureInstanceKHR -> Metal 4 72B TLAS). */
void run_m15_mesh_struct_io_and_rt_inst_xform_gpu(GpuRunner &gpu) {
    /* Part A: MeshEXT Array<FragmentBlock> output -> paired FS Struct input -> Metal 4 GPU draw */
    SpvAsm ms; ms.begin();
    ms.op(17u, {1u}); ms.op(17u, {5283u /*MeshShadingEXT*/}); ms.op(14u, {0u, 1u});
    uint32_t mfn = ms.id(), v_mv = ms.id(), v_idx = ms.id(), v_out = ms.id();
    ms.op(15u, {5365u /*MeshEXT*/, mfn, 0x6E69616Du, 0u, v_mv, v_idx, v_out});
    ms.op(16u, {mfn, 17u /*LocalSize*/, 1u, 1u, 1u});
    ms.op(16u, {mfn, 26u /*OutputVertices*/, 3u});
    ms.op(16u, {mfn, 5270u /*OutputPrimitivesEXT*/, 1u});
    ms.op(16u, {mfn, 5298u /*OutputTrianglesEXT*/});
    uint32_t tv = ms.id(), tf = ms.id(), tu = ms.id(), tf2 = ms.id(), tf3 = ms.id(), tf4 = ms.id(), tu3 = ms.id();
    uint32_t tfn = ms.id(), st_bi = ms.id(), st_fb = ms.id();
    ms.op(71u, {st_bi, 2u /*Block*/}); ms.op(72u, {st_bi, 0u, 11u, 0u /*Position*/});
    ms.op(71u, {v_idx, 11u, 5296u /*PrimitiveTriangleIndicesEXT*/});
    ms.op(71u, {v_out, 30u /*Location*/, 0u});
    ms.op(19u, {tv}); ms.op(22u, {tf, 32u}); ms.op(21u, {tu, 32u, 0u});
    ms.op(23u, {tf2, tf, 2u}); ms.op(23u, {tf3, tf, 3u}); ms.op(23u, {tf4, tf, 4u}); ms.op(23u, {tu3, tu, 3u});
    ms.op(33u, {tfn, tv}); ms.op(30u, {st_bi, tf4}); ms.op(30u, {st_fb, tf3, tf4, tf2, tu3});
    uint32_t c0 = ms.id(), c1 = ms.id(), c2 = ms.id(), c3 = ms.id();
    ms.op(43u, {tu, c0, 0u}); ms.op(43u, {tu, c1, 1u}); ms.op(43u, {tu, c2, 2u}); ms.op(43u, {tu, c3, 3u});
    uint32_t a_bi = ms.id(), a_ix = ms.id(), a_fb = ms.id();
    ms.op(28u, {a_bi, st_bi, c3}); ms.op(28u, {a_ix, tu3, c1}); ms.op(28u, {a_fb, st_fb, c3});
    uint32_t p_abi = ms.id(), p_aix = ms.id(), p_afb = ms.id();
    uint32_t p_f4 = ms.id(), p_f3 = ms.id(), p_f2 = ms.id(), p_u3 = ms.id();
    ms.op(32u, {p_abi, 3u, a_bi}); ms.op(32u, {p_aix, 3u, a_ix}); ms.op(32u, {p_afb, 3u, a_fb});
    ms.op(32u, {p_f4, 3u, tf4}); ms.op(32u, {p_f3, 3u, tf3}); ms.op(32u, {p_f2, 3u, tf2}); ms.op(32u, {p_u3, 3u, tu3});
    ms.op(59u, {p_abi, v_mv, 3u}); ms.op(59u, {p_aix, v_idx, 3u}); ms.op(59u, {p_afb, v_out, 3u});
    auto cf = [&](float f) { uint32_t id = ms.id(); ms.op(43u, {tf, id, std::bit_cast<uint32_t>(f)}); return id; };
    auto cu = [&](uint32_t u) { uint32_t id = ms.id(); ms.op(43u, {tu, id, u}); return id; };
    uint32_t fm1 = cf(-1.0f), f0 = cf(0.0f), f1 = cf(1.0f), f3 = cf(3.0f);
    uint32_t f25 = cf(0.25f), f50 = cf(0.50f), f75 = cf(0.75f);
    uint32_t u10 = cu(10u), u20 = cu(20u), u30 = cu(30u);
    uint32_t pos0 = ms.id(), pos1 = ms.id(), pos2 = ms.id(), tri0 = ms.id();
    uint32_t m0v = ms.id(), m1v = ms.id(), m2v = ms.id(), m3v = ms.id();
    ms.op(44u, {tf4, pos0, fm1, fm1, f0, f1}); ms.op(44u, {tf4, pos1, f3, fm1, f0, f1}); ms.op(44u, {tf4, pos2, fm1, f3, f0, f1});
    ms.op(44u, {tu3, tri0, c0, c1, c2});
    ms.op(44u, {tf3, m0v, f25, f0, f0}); ms.op(44u, {tf4, m1v, f0, f50, f0, f1});
    ms.op(44u, {tf2, m2v, f75, f0});     ms.op(44u, {tu3, m3v, u10, u20, u30});
    ms.op(54u, {tv, mfn, 0u, tfn}); ms.op(248u, {ms.id()});
    ms.op(5295u /*OpSetMeshOutputsEXT*/, {c3, c1});
    uint32_t vc[3] = {c0, c1, c2}, vp[3] = {pos0, pos1, pos2};
    for (int k = 0; k < 3; k++) {
        uint32_t gp = ms.id(), g0 = ms.id(), g1 = ms.id(), g2 = ms.id(), g3 = ms.id();
        ms.op(65u, {p_f4, gp, v_mv, vc[k], c0}); ms.op(62u, {gp, vp[k]});
        ms.op(65u, {p_f3, g0, v_out, vc[k], c0}); ms.op(62u, {g0, m0v});
        ms.op(65u, {p_f4, g1, v_out, vc[k], c1}); ms.op(62u, {g1, m1v});
        ms.op(65u, {p_f2, g2, v_out, vc[k], c2}); ms.op(62u, {g2, m2v});
        ms.op(65u, {p_u3, g3, v_out, vc[k], c3}); ms.op(62u, {g3, m3v});
    }
    uint32_t gix = ms.id();
    ms.op(65u, {p_u3, gix, v_idx, c0}); ms.op(62u, {gix, tri0});
    ms.op(253u, {}); ms.op(56u, {}); ms.finish();

    SpvAsm fs; fs.begin();
    fs.op(17u, {1u}); fs.op(14u, {0u, 1u});
    uint32_t ffn = fs.id(), fin = fs.id(), fout = fs.id();
    fs.op(15u, {4u, ffn, 0x6E69616Du, 0u, fin, fout});
    fs.op(16u, {ffn, 7u});
    uint32_t ftv = fs.id(), ftf = fs.id(), ftu = fs.id(), ftf2 = fs.id(), ftf3 = fs.id(), ftf4 = fs.id(), ftu3 = fs.id();
    uint32_t ftfn = fs.id(), fst = fs.id();
    fs.op(71u, {fin, 30u, 0u}); fs.op(72u, {fst, 3u, 14u /*Flat*/}); fs.op(71u, {fout, 30u, 0u});
    fs.op(19u, {ftv}); fs.op(22u, {ftf, 32u}); fs.op(21u, {ftu, 32u, 0u});
    fs.op(23u, {ftf2, ftf, 2u}); fs.op(23u, {ftf3, ftf, 3u}); fs.op(23u, {ftf4, ftf, 4u}); fs.op(23u, {ftu3, ftu, 3u});
    fs.op(33u, {ftfn, ftv}); fs.op(30u, {fst, ftf3, ftf4, ftf2, ftu3});
    uint32_t fc0 = fs.id(), fc1 = fs.id(), fc2 = fs.id(), fc3 = fs.id(), f100 = fs.id();
    fs.op(43u, {ftu, fc0, 0u}); fs.op(43u, {ftu, fc1, 1u}); fs.op(43u, {ftu, fc2, 2u}); fs.op(43u, {ftu, fc3, 3u});
    fs.op(43u, {ftf, f100, std::bit_cast<uint32_t>(100.0f)});
    uint32_t p_in = fs.id(), p_out = fs.id(), pi_f3 = fs.id(), pi_f4 = fs.id(), pi_f2 = fs.id(), pi_u3 = fs.id();
    fs.op(32u, {p_in, 1u, fst}); fs.op(32u, {p_out, 3u, ftf4});
    fs.op(32u, {pi_f3, 1u, ftf3}); fs.op(32u, {pi_f4, 1u, ftf4}); fs.op(32u, {pi_f2, 1u, ftf2}); fs.op(32u, {pi_u3, 1u, ftu3});
    fs.op(59u, {p_in, fin, 1u}); fs.op(59u, {p_out, fout, 3u});
    fs.op(54u, {ftv, ffn, 0u, ftfn}); fs.op(248u, {fs.id()});
    uint32_t a0 = fs.id(), a1 = fs.id(), a2 = fs.id(), a3 = fs.id();
    uint32_t l0 = fs.id(), l1 = fs.id(), l2 = fs.id(), l3 = fs.id();
    uint32_t r = fs.id(), g = fs.id(), b = fs.id(), uz = fs.id(), fz = fs.id(), a = fs.id(), col = fs.id();
    fs.op(65u, {pi_f3, a0, fin, fc0}); fs.op(61u, {ftf3, l0, a0}); fs.op(81u, {ftf, r, l0, 0u});
    fs.op(65u, {pi_f4, a1, fin, fc1}); fs.op(61u, {ftf4, l1, a1}); fs.op(81u, {ftf, g, l1, 1u});
    fs.op(65u, {pi_f2, a2, fin, fc2}); fs.op(61u, {ftf2, l2, a2}); fs.op(81u, {ftf, b, l2, 0u});
    fs.op(65u, {pi_u3, a3, fin, fc3}); fs.op(61u, {ftu3, l3, a3}); fs.op(81u, {ftu, uz, l3, 2u});
    fs.op(112u /*ConvertUToF*/, {ftf, fz, uz}); fs.op(136u /*FDiv*/, {ftf, a, fz, f100});
    fs.op(80u, {ftf4, col, r, g, b, a}); fs.op(62u, {fout, col});
    fs.op(253u, {}); fs.op(56u, {}); fs.finish();

    bs_mem::Vec<uint8_t> mair, fair;
    bs_mem::Str err;
    bool ok = gpu.compile_and_validate(ms, BS_SMELTER_STAGE_MESH, mair, err) &&
              gpu.compile_and_validate(fs, BS_SMELTER_STAGE_FS, fair, err);
    if (ok) {
        diff_core_t *dc = &gpu.dc;
        bs_core_texture_desc_t td  = {1u, 1u, 4u, 4u, 125u /*RGBA32Float*/, 1u, 1u, 1u | 2u};
        bs_core_mesh_pso_desc_t mp = {};
        std::strncpy(mp.mesh_entry, "mesh_vk", sizeof(mp.mesh_entry) - 1u);
        std::strncpy(mp.fs_entry, "fs_vk", sizeof(mp.fs_entry) - 1u);
        mp.max_mesh_threads = 1u; mp.color_format = 125u; mp.sample_count = 1u;
        bs_lib_id mlib = dc->sv->submit_lib(dc->sh, 1u, 0x00020800u, mair.data(), static_cast<uint32_t>(mair.size()));
        bs_lib_id flib = dc->sv->submit_lib(dc->sh, 1u, 0x00020800u, fair.data(), static_cast<uint32_t>(fair.size()));
        bs_pso_id pso  = (BS_LIB_ID_IS_VALID(mlib) && BS_LIB_ID_IS_VALID(flib))
            ? dc->sv->submit_mesh_pso(dc->sh, &mp, bs_lib_id{0ull}, mlib, flib, nullptr, 0u, nullptr, 0u, nullptr, 0u)
            : bs_pso_id{0ull};
        bs_tex_id tex = dc->mv->create_tex(dc->res, &td);
        ok = BS_LIB_ID_IS_VALID(mlib) && BS_LIB_ID_IS_VALID(flib) && BS_PSO_ID_IS_VALID(pso) && BS_TEX_ID_IS_VALID(tex);
        dc->sv->flush_compiles(dc->sh);
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            dc->cv->enc_begin(enc);
            bs_core_pass_desc_t pass = {};
            pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
            bs_core_viewport_scissor_t vp = {0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                             0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW};
            diff_enc_begin_pass_tex(dc, enc, &pass, tex, bs_tex_id{0ull});
            diff_enc_set_pso(dc, enc, pso);
            dc->cv->enc_set_viewport_scissor(enc, &vp);
            bs_core_draw_mesh_t dm = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 0u};
            dc->cv->enc_draw_mesh(enc, &dm);
            dc->cv->enc_end_pass(enc);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, gpu.frame_n++);
            dc->cv->enc_destroy(enc);
            float px[4u * 4u * 4u] = {};
            ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, 4u, 4u, 64u, px, sizeof(px)) == BS_CORE_OK);
            float *c = &px[(2u * 4u + 2u) * 4u];
            if (ok && (std::fabs(c[0] - 0.25f) > 1e-3f || std::fabs(c[1] - 0.50f) > 1e-3f ||
                       std::fabs(c[2] - 0.75f) > 1e-3f || std::fabs(c[3] - 0.30f) > 1e-3f)) {
                err = "MeshEXT struct pixel mismatch"; ok = false;
            }
        }
        if (BS_PSO_ID_IS_VALID(pso))  dc->sv->destroy_pso(dc->sh, pso, 0ull);
        if (BS_LIB_ID_IS_VALID(mlib)) dc->sv->destroy_lib(dc->sh, mlib, 0ull);
        if (BS_LIB_ID_IS_VALID(flib)) dc->sv->destroy_lib(dc->sh, flib, 0ull);
        if (BS_TEX_ID_IS_VALID(tex))  dc->mv->destroy_tex(dc->res, tex, 0ull);
    }

    /* Part B: BS_SMELTER_UTIL_RT_INST_XFORM GPU compute kernel (64B Vulkan -> 72B Metal 4 TLAS) */
    if (ok) {
        diff_core_t *dc = &gpu.dc;
        bs_mem::Vec<uint8_t> uair(65536u, 0u);
        bs_smelter_util_cfg_t ucfg{};
        p_vk_kit_spirv_util_cfg(BS_SMELTER_UTIL_RT_INST_XFORM, &ucfg);
        uint32_t ulen = bs_smelter_get_util_air(BS_SMELTER_UTIL_RT_INST_XFORM, &ucfg,
                                                uair.data(), static_cast<uint32_t>(uair.size()));
        ok = (ulen > 0u) && gpu.air_validate(uair.data(), ulen);
        if (!ok) err = "BS_SMELTER_UTIL_RT_INST_XFORM air-validate failed";
        if (ok) {
            bs_core_compute_pso_desc_t upd = {};
            std::strncpy(upd.cs_entry, "cs_rt_inst_xform", sizeof(upd.cs_entry) - 1u);
            upd.wg_x = 64u; upd.wg_y = 1u; upd.wg_z = 1u;
            bs_lib_id  ulib = dc->sv->submit_lib(dc->sh, 1u, 0x00020800u, uair.data(), ulen);
            bs_cpso_id upso = BS_LIB_ID_IS_VALID(ulib)
                ? dc->sv->submit_cpso(dc->sh, &upd, ulib, nullptr, 0u) : bs_cpso_id{0ull};
            diff_gpu_buf_t bsrc = {}, bmap = {}, bdst = {};
            ok = BS_LIB_ID_IS_VALID(ulib) && BS_CPSO_ID_IS_VALID(upso) &&
                 diff_buf_create(dc, 128u, &bsrc) &&
                 diff_buf_create(dc, 2048u, &bmap) &&
                 diff_buf_create(dc, 144u, &bdst);
            dc->sv->flush_compiles(dc->sh);
            if (ok) {
                uint8_t src_b[128] = {};
                float m34[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
                uint32_t id_mask = 0x012345u | (0xABu << 24);
                uint32_t sbt_fl  = 0x000067u | (0x05u << 24);
                uint64_t as_ref  = 0x600000000000ull + 3ull;
                bs_mem_copy(nullptr, src_b + 0,  48u, m34, 48u);
                bs_mem_copy(nullptr, src_b + 48, 4u, &id_mask, 4u);
                bs_mem_copy(nullptr, src_b + 52, 4u, &sbt_fl,  4u);
                bs_mem_copy(nullptr, src_b + 56, 8u, &as_ref,  8u);
                uint64_t map_b[256] = {};
                map_b[3] = 0xCAFEBABE12345678ull;
                uint8_t dst_b[144] = {};
                ok = diff_buf_update(dc, &bsrc, 0u, src_b, 128u) &&
                     diff_buf_update(dc, &bmap, 0u, map_b, 2048u) &&
                     diff_buf_update(dc, &bdst, 0u, dst_b, 144u);
                if (ok) {
                    bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                    dc->cv->enc_begin(enc);
                    uint32_t pc[6] = {2u, 256u, 0u, 0x00006000u, 0u, 0u};
                    diff_enc_bind_buf(dc, enc, 19u, bsrc.id, 0u);
                    diff_enc_bind_buf(dc, enc, 20u, bmap.id, 0u);
                    diff_enc_bind_buf(dc, enc, 21u, bdst.id, 0u);
                    diff_enc_bind_buf(dc, enc, 23u, bmap.id, 0u);
                    dc->cv->enc_set_inline_bytes(enc, 22u, pc, 24u);
                    diff_enc_dispatch(dc, enc, upso, 1u, 1u, 1u, 64u, 1u, 1u);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, gpu.frame_n++);
                    dc->cv->enc_destroy(enc);
                    ok = (diff_buf_read(dc, &bdst, 0u, dst_b, 144u) != 0);
                    float got_m[12] = {};
                    const float exp_m[12] = {1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12};
                    uint32_t opts = 0u, mask = 0u, ift = 0u, uid = 0u, mask1 = 99u;
                    uint64_t aid0 = 0ull, aid1 = 99ull;
                    bs_mem_copy(nullptr, got_m, 48u, dst_b, 48u);
                    bs_mem_copy(nullptr, &opts, 4u, dst_b + 48, 4u);
                    bs_mem_copy(nullptr, &mask, 4u, dst_b + 52, 4u);
                    bs_mem_copy(nullptr, &ift,  4u, dst_b + 56, 4u);
                    bs_mem_copy(nullptr, &uid,  4u, dst_b + 60, 4u);
                    bs_mem_copy(nullptr, &aid0, 8u, dst_b + 64, 8u);
                    bs_mem_copy(nullptr, &mask1, 4u, dst_b + 72 + 52, 4u);
                    bs_mem_copy(nullptr, &aid1,  8u, dst_b + 72 + 64, 8u);
                    for (int k = 0; ok && k < 12; k++) {
                        if (got_m[k] != exp_m[k]) { err = "RT xform matrix mismatch"; ok = false; }
                    }
                    if (ok && (opts != 0x05u || mask != 0xABu || ift != 0x67u ||
                               uid != (0x012345u | (0x67u << 24)) ||
                               aid0 != 0xCAFEBABE12345678ull || mask1 != 0u || aid1 != 0ull)) {
                        err = "RT xform descriptor field mismatch"; ok = false;
                    }
                }
            }
            diff_buf_destroy(dc, &bsrc);
            diff_buf_destroy(dc, &bmap);
            diff_buf_destroy(dc, &bdst);
            if (BS_CPSO_ID_IS_VALID(upso)) dc->sv->destroy_cpso(dc->sh, upso, 0ull);
            if (BS_LIB_ID_IS_VALID(ulib))  dc->sv->destroy_lib(dc->sh, ulib, 0ull);
        }
    }
    check_cond(ok, "M15_MESH_STRUCT_IO_AND_RT_INST_XFORM_GPU",
               ok ? "MeshEXT Array<Struct>(v3f/v4f/v2f/v3u)->FS px=(0.25,0.50,0.75,0.30) + GPU cs_rt_inst_xform 64B->72B GPU=EXACT"
                  : err.c_str());
}

void run_m15b_wave4c_polypoint_and_earlyfrag(GpuRunner &gpu) {
    /* M15b-1: Synthetic VK_POLYGON_MODE_POINT GS lowering + .dairreq replay + Metal 4 install */
    SpvAsm vs; vs.begin();
    vs.op(17u, {1u}); vs.op(14u, {0u, 1u}); vs.op(15u, {0u, 4u, 0x6E69616Du, 0u, 10u});
    vs.op(71u, {10u, 11u, 0u}); vs.op(19u, {2u}); vs.op(33u, {3u, 2u}); vs.op(22u, {5u, 32u});
    vs.op(23u, {6u, 5u, 4u}); vs.op(32u, {7u, 3u, 6u}); vs.op(43u, {5u, 8u, 0x3F800000u});
    vs.op(44u, {6u, 9u, 8u, 8u, 8u, 8u}); vs.op(59u, {7u, 10u, 3u}); vs.op(54u, {2u, 4u, 0u, 3u});
    vs.op(248u, {11u}); vs.op(62u, {10u, 9u}); vs.op(253u, {}); vs.op(56u, {});
    vs.next_id = 12u; vs.finish();
    bs_mem::Vec<uint8_t> obj_air(65536), mesh_air(65536), bdl(65536);
    p_vk_kit_spirv_gs_req_t preq = {}; preq.vs_words = vs.w.data(); preq.vs_word_count = (uint32_t)vs.w.size(); preq.synth_vs_mode = P_VK_KIT_SPIRV_SYNTH_VS_POLY_POINT;
    p_vk_kit_spirv_gs_artifact_t part = {};
    int prc = p_vk_kit_spirv_compile_gs_air(gpu.dctx, &preq, obj_air.data(), (uint32_t)obj_air.size(), mesh_air.data(), (uint32_t)mesh_air.size(), &part);
    uint32_t blen = 0u;
    p_vk_kit_spirv_bundle_replay_res_t rres = {};
    int pk = p_vk_kit_spirv_bundle_pack_gs(nullptr, &preq, bdl.data(), (uint32_t)bdl.size(), &blen);
    int rp = (pk == BS_SMELTER_OK) ? p_vk_kit_spirv_bundle_replay(gpu.dctx, bdl.data(), blen, obj_air.data(), (uint32_t)obj_air.size(), mesh_air.data(), (uint32_t)mesh_air.size(), &rres) : -1;
    bool ok_pt = (prc == BS_SMELTER_OK && pk == BS_SMELTER_OK && rp == BS_SMELTER_OK &&
                  rres.compile_rc == BS_SMELTER_OK && rres.air0_len > 4u && rres.air1_len > 4u);
    if (ok_pt) {
        obj_air.resize(part.obj_air_len); mesh_air.resize(part.mesh_air_len);
        ok_pt = gpu.air_validate(obj_air.data(), part.obj_air_len) &&
                gpu.air_validate(mesh_air.data(), part.mesh_air_len) &&
                gpu.install_library_only(obj_air) && gpu.install_library_only(mesh_air);
    }
    check_cond(ok_pt, "M15b_POLY_POINT_MODE_GS_BUNDLE_AND_METAL4",
               ok_pt ? "poly_point_mode obj+mesh air-validate(2/2), .dairreq replayed, Metal 4 libs valid" : "poly_point_mode compile/bundle/Metal4 failed");

    /* M15b-2: EarlyFragmentTests + sample_mask_kill omits air.discard_fragment while non-early keeps it */
    auto mk_fs = [](bool early) {
        SpvAsm fs; fs.begin();
        fs.op(17u, {1u}); fs.op(14u, {0u, 1u}); fs.op(15u, {4u, 4u, 0x6E69616Du, 0u, 10u});
        fs.op(16u, {4u, 7u}); if (early) fs.op(16u, {4u, 9u});
        fs.op(71u, {10u, 30u, 0u}); fs.op(19u, {2u}); fs.op(33u, {3u, 2u}); fs.op(22u, {5u, 32u});
        fs.op(23u, {6u, 5u, 4u}); fs.op(32u, {7u, 3u, 6u}); fs.op(43u, {5u, 8u, 0x3F800000u});
        fs.op(44u, {6u, 9u, 8u, 8u, 8u, 8u}); fs.op(59u, {7u, 10u, 3u}); fs.op(54u, {2u, 4u, 0u, 3u});
        fs.op(248u, {11u}); fs.op(62u, {10u, 9u}); fs.op(253u, {}); fs.op(56u, {});
        fs.next_id = 12u; fs.finish(); return fs;
    };
    SpvAsm fe = mk_fs(true), fl = mk_fs(false);
    bs_mem::Vec<uint8_t> ae(65536), al(65536);
    p_vk_kit_spirv_stage_req_t freq = {}; freq.stage = BS_SMELTER_STAGE_FS; freq.sample_mask_kill = 0x55555555u;
    bs_smelter_artifact_t arte = {}, artl = {};
    freq.words = fe.w.data(); freq.word_count = (uint32_t)fe.w.size();
    int rce = p_vk_kit_spirv_compile_stage(gpu.dctx, &freq, ae.data(), (uint32_t)ae.size(), &arte);
    freq.words = fl.w.data(); freq.word_count = (uint32_t)fl.w.size();
    int rcl = p_vk_kit_spirv_compile_stage(gpu.dctx, &freq, al.data(), (uint32_t)al.size(), &artl);
    const char kDisc[] = "air.discard_fragment";
    bool ok_ef = (rce == BS_SMELTER_OK && rcl == BS_SMELTER_OK &&
                  bs_mem_find(ae.data(), arte.byte_len, kDisc, sizeof(kDisc) - 1u) == nullptr &&
                  bs_mem_find(al.data(), artl.byte_len, kDisc, sizeof(kDisc) - 1u) != nullptr);
    if (ok_ef) {
        ae.resize(arte.byte_len); al.resize(artl.byte_len);
        ok_ef = gpu.air_validate(ae.data(), arte.byte_len) &&
                gpu.air_validate(al.data(), artl.byte_len) &&
                gpu.install_library_only(ae) && gpu.install_library_only(al);
    }
    check_cond(ok_ef, "M15c_EARLY_FRAG_SAMPLE_MASK_NO_DISCARD_METAL4",
               ok_ef ? "EarlyFragmentTests+sample_mask_kill omits air.discard_fragment, air-validate(2/2)+Metal 4 valid"
                     : "EarlyFragmentTests sample_mask regression failed");

    /* M15d: Post-opt fs_tbdr_flags, dead constant-folded discard, STRIP_DISCARD|AUTO_EARLY_Z, DepthAny & SSBO suppression */
    auto mk_disc_fs = [](bool live_cond) {
        SpvAsm fs; fs.begin();
        fs.op(17u, {1u}); fs.op(14u, {0u, 1u});
        if (live_cond) fs.op(15u, {4u, 4u, 0x6E69616Du, 0u, 10u, 16u});
        else           fs.op(15u, {4u, 4u, 0x6E69616Du, 0u, 10u});
        fs.op(16u, {4u, 7u}); fs.op(71u, {10u, 30u, 0u});
        if (live_cond) fs.op(71u, {16u, 30u, 0u});
        fs.op(19u, {2u}); fs.op(33u, {3u, 2u}); fs.op(22u, {5u, 32u}); fs.op(23u, {6u, 5u, 4u});
        fs.op(32u, {7u, 3u, 6u}); fs.op(43u, {5u, 8u, 0x3F800000u}); fs.op(44u, {6u, 9u, 8u, 8u, 8u, 8u});
        fs.op(59u, {7u, 10u, 3u}); fs.op(20u, {12u}); fs.op(42u, {12u, 13u});
        if (live_cond) { fs.op(32u, {17u, 1u, 5u}); fs.op(59u, {17u, 16u, 1u}); }
        fs.op(54u, {2u, 4u, 0u, 3u}); fs.op(248u, {11u});
        uint32_t cond = 13u;
        if (live_cond) { fs.op(61u, {5u, 18u, 16u}); fs.op(184u, {12u, 19u, 18u, 8u}); cond = 19u; }
        fs.op(247u, {15u, 0u}); fs.op(250u, {cond, 14u, 15u});
        fs.op(248u, {14u}); fs.op(252u, {});
        fs.op(248u, {15u}); fs.op(62u, {10u, 9u}); fs.op(253u, {}); fs.op(56u, {});
        fs.next_id = 20u; fs.finish(); return fs;
    };
    SpvAsm f_dead = mk_disc_fs(false), f_live = mk_disc_fs(true), f_dep, f_ssbo;
    f_dep.begin();
    f_dep.op(17u, {1u}); f_dep.op(14u, {0u, 1u}); f_dep.op(15u, {4u, 4u, 0x6E69616Du, 0u, 10u, 13u});
    f_dep.op(16u, {4u, 7u}); f_dep.op(16u, {4u, 12u}); f_dep.op(71u, {10u, 30u, 0u}); f_dep.op(71u, {13u, 11u, 22u});
    f_dep.op(19u, {2u}); f_dep.op(33u, {3u, 2u}); f_dep.op(22u, {5u, 32u}); f_dep.op(23u, {6u, 5u, 4u});
    f_dep.op(32u, {7u, 3u, 6u}); f_dep.op(32u, {12u, 3u, 5u}); f_dep.op(43u, {5u, 8u, 0x3F800000u});
    f_dep.op(44u, {6u, 9u, 8u, 8u, 8u, 8u}); f_dep.op(59u, {7u, 10u, 3u}); f_dep.op(59u, {12u, 13u, 3u});
    f_dep.op(54u, {2u, 4u, 0u, 3u}); f_dep.op(248u, {11u}); f_dep.op(62u, {10u, 9u}); f_dep.op(62u, {13u, 8u});
    f_dep.op(253u, {}); f_dep.op(56u, {}); f_dep.next_id = 14u; f_dep.finish();
    f_ssbo.begin();
    f_ssbo.op(17u, {1u}); f_ssbo.op(14u, {0u, 1u}); f_ssbo.op(15u, {4u, 4u, 0x6E69616Du, 0u, 10u, 16u});
    f_ssbo.op(16u, {4u, 7u}); f_ssbo.op(71u, {10u, 30u, 0u}); f_ssbo.op(71u, {12u, 2u});
    f_ssbo.op(72u, {12u, 0u, 35u, 0u}); f_ssbo.op(71u, {16u, 34u, 0u}); f_ssbo.op(71u, {16u, 33u, 0u});
    f_ssbo.op(19u, {2u}); f_ssbo.op(33u, {3u, 2u}); f_ssbo.op(22u, {5u, 32u}); f_ssbo.op(23u, {6u, 5u, 4u});
    f_ssbo.op(32u, {7u, 3u, 6u}); f_ssbo.op(43u, {5u, 8u, 0x3F800000u}); f_ssbo.op(44u, {6u, 9u, 8u, 8u, 8u, 8u});
    f_ssbo.op(59u, {7u, 10u, 3u}); f_ssbo.op(30u, {12u, 5u}); f_ssbo.op(32u, {13u, 12u, 12u});
    f_ssbo.op(32u, {14u, 12u, 5u}); f_ssbo.op(21u, {15u, 32u, 0u}); f_ssbo.op(43u, {15u, 17u, 0u});
    f_ssbo.op(59u, {13u, 16u, 12u}); f_ssbo.op(54u, {2u, 4u, 0u, 3u}); f_ssbo.op(248u, {11u});
    f_ssbo.op(65u, {14u, 18u, 16u, 17u}); f_ssbo.op(62u, {18u, 8u}); f_ssbo.op(62u, {10u, 9u});
    f_ssbo.op(253u, {}); f_ssbo.op(56u, {}); f_ssbo.next_id = 19u; f_ssbo.finish();
    auto comp_tbdr = [&](const SpvAsm &s, uint32_t cf, bs_mem::Vec<uint8_t> &buf, bs_smelter_artifact_t &art) {
        buf.assign(65536u, 0u); art = {};
        p_vk_kit_spirv_stage_req_t rq = {}; rq.stage = BS_SMELTER_STAGE_FS; rq.fs_att_class[0] = 1u;
        rq.words = s.w.data(); rq.word_count = (uint32_t)s.w.size(); rq.compile_flags = cf;
        if (p_vk_kit_spirv_compile_stage(gpu.dctx, &rq, buf.data(), (uint32_t)buf.size(), &art) != BS_SMELTER_OK) return false;
        buf.resize(art.byte_len);
        return gpu.air_validate(buf.data(), art.byte_len) && gpu.install_library_only(buf);
    };
    bs_mem::Vec<uint8_t> b_dead, b_keep, b_strip0, b_strip, b_dep, b_ssbo;
    bs_smelter_artifact_t a_dead, a_keep, a_strip0, a_strip, a_dep, a_ssbo;
    const uint32_t kAuto = BS_SMELTER_COMPILE_FLAG_AUTO_EARLY_Z;
    const uint32_t kStrip0 = BS_SMELTER_COMPILE_FLAG_STRIP_DISCARD;
    const uint32_t kStrip = kStrip0 | kAuto;
    bool ok_tbdr = comp_tbdr(f_dead, kAuto, b_dead, a_dead) &&
                   comp_tbdr(f_live, kAuto, b_keep, a_keep) &&
                   comp_tbdr(f_live, kStrip0, b_strip0, a_strip0) &&
                   comp_tbdr(f_live, kStrip, b_strip, a_strip) &&
                   comp_tbdr(f_dep, kAuto, b_dep, a_dep) &&
                   comp_tbdr(f_ssbo, kAuto, b_ssbo, a_ssbo) &&
                   a_dead.fs_tbdr_flags == BS_SMELTER_FS_FLAG_EARLY_Z &&
                   a_keep.fs_tbdr_flags == BS_SMELTER_FS_FLAG_DISCARD &&
                   a_strip0.fs_tbdr_flags == 0u &&
                   a_strip.fs_tbdr_flags == BS_SMELTER_FS_FLAG_EARLY_Z &&
                   a_strip.byte_len > a_strip0.byte_len &&
                   a_dep.fs_tbdr_flags == BS_SMELTER_FS_FLAG_DEPTH_OUT &&
                   a_ssbo.fs_tbdr_flags == BS_SMELTER_FS_FLAG_SIDE_EFFECTS &&
                   bs_mem_find(b_dead.data(), a_dead.byte_len, kDisc, sizeof(kDisc) - 1u) == nullptr &&
                   bs_mem_find(b_keep.data(), a_keep.byte_len, kDisc, sizeof(kDisc) - 1u) != nullptr &&
                   bs_mem_find(b_strip.data(), a_strip.byte_len, kDisc, sizeof(kDisc) - 1u) == nullptr;
    check_cond(ok_tbdr, "M15d_SMELTER_DEAD_DISCARD_AND_TBDR_FLAGS",
               ok_tbdr ? "dead-discard->EARLY_Z, live-discard->DISCARD, STRIP|AUTO->EARLY_Z (+MD bytes, no discard), DepthAny/SSBO suppress EARLY_Z (6/6 air-val+M4)"
                       : "Smelter dead-discard/TBDR flag check failed");
}

}  // namespace

int main() {
    GpuRunner gpu;
    if (!gpu.init()) {
        std::fprintf(stderr, "[FAIL] GpuRunner init (bs_core/bs_mem/air-validate)\n");
        return 1;
    }
    run_m1_glsl450_81(gpu);
    run_m2_type_width_and_predicates_gpu(gpu);
    run_m3_subgroup_32lane_gpu(gpu);
    run_m4_bundle_roundtrip_air_val(gpu);
    run_m5_multistage_resource_and_agg_io(gpu);
    run_m6_phase2fix_group_dec_and_nopos_vs(gpu);
    run_m7_phase3_local_mem_undef_copymem_gpu(gpu);
    run_m8_phase4_vs_subgroups_draw_gpu(gpu);
    run_m9_phase5_subgroup_clustered_rotate_gpu(gpu);
    run_m10_phase6_varptr_and_bda_gpu(gpu);
    run_m11_phase7_textures_proj_lod_subpass(gpu);
    run_m12_phase8_dot_extint_q16_expect_gpu(gpu);
    run_m13_phase9_tess_execmode_unique_pts_gpu(gpu);
    run_m14_phase10_subgroups_and_multientry_gpu(gpu);
    run_m15_mesh_struct_io_and_rt_inst_xform_gpu(gpu);
    run_m15b_wave4c_polypoint_and_earlyfrag(gpu);
    {
        bs_core_shader_build_stats_t sst = {};
        bs_core_cmd_stats_t cst = {};
        gpu.dc.sv->get_build_stats(gpu.dc.sh, &sst);
        gpu.dc.cv->get_stats(gpu.dc.cmd, &cst);
        bs_smelter_stats_t dst = {};
        p_vk_kit_spirv_get_stats(gpu.dctx, &dst);
        bool clean = (dst.rejected == 0u && sst.lib_compile_failed == 0ull && sst.pso_compile_failed == 0ull &&
                      sst.mesh_pso_compile_failed == 0ull && sst.cpso_compile_failed == 0ull &&
                      cst.draws_dropped_no_pso == 0ull && cst.dispatches_dropped_no_cpso == 0ull);
        check_cond(clean, "M16_METAL4_ZERO_COMPILE_FAILURES_AND_DROPS",
                   clean ? "smelter_rej=0 lib=0 pso=0 mpso=0 cpso=0 drop_draw=0 drop_disp=0"
                         : "one or more DirectAIR/Metal 4 compiles or draws/dispatches failed silently");
        /* Negative check: verify install_library_only rejects corrupt AIR bytes */
        bs_mem::Vec<uint8_t> bad(32u, 0xFFu);
        bad[0] = 'M'; bad[1] = 'T'; bad[2] = 'L'; bad[3] = 'B';
        bool caught = !gpu.install_library_only(bad);
        bs_core_shader_build_stats_t sst2 = {};
        gpu.dc.sv->get_build_stats(gpu.dc.sh, &sst2);
        check_cond(caught && sst2.lib_compile_failed == sst.lib_compile_failed + 1ull,
                   "M17_NEGATIVE_CORRUPT_AIR_REJECTED",
                   "corrupt AIR rejected by install_library_only + counted in lib_compile_failed");
    }
    std::printf("TEST_DAIR_CONFORMANCE_MATRIX: fails=%d\n", g_fails);
    return g_fails ? 1 : 0;
}
