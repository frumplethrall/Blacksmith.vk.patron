/*
 * Blacksmith/smelter/tests/test_smelter_sync_coherence_gpu.c
 * Real Metal 4 GPU regression tests for DirectAIR storage-texture cache coherence
 * (air.fence_texture_* + mem_texture barrier), Pow(-0.0f, y), atomic CAS, and 3D sampling.
 * Pure C11 public APIs only (bs_core.h, bs_mem.h, bs_smelter.h); 100% bs_mem*.
 */
#include "p_vk_kit_spirv_diff_harness.h"
#include "p_vk_kit_spirv.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct spv_buf {
    uint32_t w[512];
    uint32_t n;
} spv_buf_t;

static void spv_begin(spv_buf_t *b, uint32_t bound) {
    b->w[0] = 0x07230203u; b->w[1] = 0x00010300u; b->w[2] = 0u; b->w[3] = bound; b->w[4] = 0u; b->n = 5u;
}

#define SPV(B, OP, ...) do { \
    const uint32_t _a[] = { __VA_ARGS__ }; \
    const uint32_t _k = (uint32_t)(sizeof(_a) / sizeof(_a[0])); \
    (B)->w[(B)->n++] = ((_k + 1u) << 16) | (uint32_t)(OP); \
    for (uint32_t _i = 0u; _i < _k; _i++) (B)->w[(B)->n++] = _a[_i]; \
} while (0)
#define SPV0(B, OP) do { (B)->w[(B)->n++] = (1u << 16) | (uint32_t)(OP); } while (0)

static int run_3d_rw_coherence_gpu(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, uint8_t *air0, uint32_t cap) {
    int fails = 0;
    for (int mode = 0; mode < 4; mode++) {
        const int use_argbuf = (mode == 0 || mode == 3) ? 1 : 0;
        const int with_barrier = (mode < 2) ? 1 : 0;
        const int aliased_fetch = (mode == 3) ? 1 : 0;
        const char *tag = (mode == 0) ? "RCA19a_3d_rw_barrier_argbuf_gpu"
                        : (mode == 1) ? "RCA19a_3d_rw_barrier_disc_gpu"
                        : (mode == 2) ? "RCA19a_3d_rw_same_thread_gpu"
                                      : "RCA19a_3d_aliased_argbuf_gpu";
        const float wval = with_barrier ? 4.0f : 7.0f;
        uint32_t wval_bits = 0u, one_bits = 0x3F800000u;
        bs_mem_copy(NULL, &wval_bits, 4u, &wval, 4u);

        spv_buf_t cs;
        spv_begin(&cs, 96u);
        SPV(&cs, 17u, 1u); SPV(&cs, 14u, 0u, 1u);
        SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 30u);
        SPV(&cs, 16u, 4u, 17u, 4u, 4u, 4u);
        SPV(&cs, 71u, 30u, 11u, 27u);
        SPV(&cs, 71u, 15u, 6u, 4u); SPV(&cs, 71u, 16u, 2u); SPV(&cs, 72u, 16u, 0u, 35u, 0u);
        SPV(&cs, 71u, 31u, 34u, 0u); SPV(&cs, 71u, 31u, 33u, 0u);
        SPV(&cs, 71u, 32u, 34u, 0u); SPV(&cs, 71u, 32u, 33u, 1u);
        if (aliased_fetch) { SPV(&cs, 71u, 35u, 34u, 0u); SPV(&cs, 71u, 35u, 33u, 2u); }

        SPV(&cs, 19u, 2u); SPV(&cs, 33u, 3u, 2u);
        SPV(&cs, 22u, 5u, 32u); SPV(&cs, 21u, 6u, 32u, 0u); SPV(&cs, 21u, 7u, 32u, 1u);
        SPV(&cs, 23u, 8u, 5u, 4u); SPV(&cs, 23u, 9u, 6u, 3u); SPV(&cs, 23u, 10u, 7u, 3u);
        SPV(&cs, 32u, 11u, 1u, 9u);
        SPV(&cs, 25u, 12u, 5u, 2u, 0u, 0u, 0u, 2u, 1u);
        SPV(&cs, 32u, 13u, 0u, 12u);
        if (aliased_fetch) {
            SPV(&cs, 25u, 14u, 5u, 2u, 0u, 0u, 0u, 1u, 0u);
            SPV(&cs, 32u, 19u, 0u, 14u);
        }
        SPV(&cs, 29u, 15u, 5u); SPV(&cs, 30u, 16u, 15u);
        SPV(&cs, 32u, 17u, 12u, 16u); SPV(&cs, 32u, 18u, 12u, 5u);

        SPV(&cs, 43u, 6u, 20u, 0u); SPV(&cs, 43u, 6u, 21u, 1u); SPV(&cs, 43u, 6u, 22u, 2u);
        SPV(&cs, 43u, 6u, 23u, 3u); SPV(&cs, 43u, 6u, 24u, 4u); SPV(&cs, 43u, 6u, 25u, 16u);
        SPV(&cs, 43u, 6u, 26u, 0x908u); SPV(&cs, 43u, 7u, 27u, 3u);
        SPV(&cs, 43u, 5u, 28u, wval_bits); SPV(&cs, 43u, 5u, 29u, one_bits);
        SPV(&cs, 44u, 8u, 33u, 28u, 28u, 28u, 29u);
        SPV(&cs, 44u, 10u, 34u, 27u, 27u, 27u);

        SPV(&cs, 59u, 11u, 30u, 1u); SPV(&cs, 59u, 13u, 31u, 0u); SPV(&cs, 59u, 17u, 32u, 12u);
        if (aliased_fetch) SPV(&cs, 59u, 19u, 35u, 0u);
        SPV(&cs, 54u, 2u, 4u, 0u, 3u); SPV(&cs, 248u, 40u);
        SPV(&cs, 61u, 9u, 41u, 30u);
        SPV(&cs, 81u, 6u, 42u, 41u, 0u); SPV(&cs, 81u, 6u, 43u, 41u, 1u); SPV(&cs, 81u, 6u, 44u, 41u, 2u);
        SPV(&cs, 124u, 10u, 45u, 41u);
        SPV(&cs, 61u, 12u, 46u, 31u);
        SPV(&cs, 99u, 46u, 45u, 33u);
        if (with_barrier) {
            SPV(&cs, 224u, 22u, 22u, 26u);
            SPV(&cs, 130u, 10u, 47u, 34u, 45u);
        } else {
            SPV(&cs, 80u, 10u, 47u, 45u);
        }
        if (aliased_fetch) {
            SPV(&cs, 61u, 14u, 49u, 35u);
            SPV(&cs, 95u, 8u, 48u, 49u, 47u, 2u, 20u);
        } else {
            SPV(&cs, 98u, 8u, 48u, 46u, 47u);
        }
        SPV(&cs, 132u, 6u, 50u, 44u, 25u); SPV(&cs, 132u, 6u, 51u, 43u, 24u);
        SPV(&cs, 128u, 6u, 52u, 50u, 51u); SPV(&cs, 128u, 6u, 53u, 52u, 42u);
        SPV(&cs, 132u, 6u, 54u, 53u, 24u);
        SPV(&cs, 128u, 6u, 55u, 54u, 21u); SPV(&cs, 128u, 6u, 56u, 54u, 22u); SPV(&cs, 128u, 6u, 57u, 54u, 23u);
        SPV(&cs, 81u, 5u, 60u, 48u, 0u); SPV(&cs, 81u, 5u, 61u, 48u, 1u);
        SPV(&cs, 81u, 5u, 62u, 48u, 2u); SPV(&cs, 81u, 5u, 63u, 48u, 3u);
        SPV(&cs, 65u, 18u, 64u, 32u, 20u, 54u); SPV(&cs, 62u, 64u, 60u);
        SPV(&cs, 65u, 18u, 65u, 32u, 20u, 55u); SPV(&cs, 62u, 65u, 61u);
        SPV(&cs, 65u, 18u, 66u, 32u, 20u, 56u); SPV(&cs, 62u, 66u, 62u);
        SPV(&cs, 65u, 18u, 67u, 32u, 20u, 57u); SPV(&cs, 62u, 67u, 63u);
        SPV0(&cs, 253u); SPV0(&cs, 56u);

        p_vk_kit_spirv_bind_entry_t bm[3] = {
            { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 1u, 0u },
            { 0u, 0u, P_VK_BIND_FLAG_ARGBUF, 0u, 1u, 1u, 1u },
            { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 2u, 1u, 2u },
        };
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
        if (use_argbuf) { req.argbuf_set_mask = 1u; req.bind_map = bm; req.bind_map_count = aliased_fetch ? 3u : 2u; }
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air0, cap, &art);
        int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u && (art.used_disc_ts == (use_argbuf ? 0u : 1u));
        uint32_t bad_voxels = 64u;
        float sample0 = -1.0f;
        diff_gpu_buf_t outb = {0}, abb = {0};
        int out_ok = 0, ab_ok = 0;
        bs_tex_id  tex  = { 0ull };
        bs_lib_id  lid  = { 0ull };
        bs_cpso_id cpso = { 0ull };
        bs_core_texture_desc_t td = { 1u, 1u, 4u, 4u, 125u, 1u, 1u,
                                      1u | 4u | (3u << 8) | (4u << 16) };
        if (ok) {
            out_ok = diff_buf_create(dc, 1024u, &outb);
            if (use_argbuf) ab_ok = diff_buf_create(dc, 64u, &abb);
            tex = dc->mv->create_tex(dc->res, &td);
            uint32_t lflags = BS_CORE_LIB_FLAG_AIR_BINARY | (art.used_disc_ts ? 0u : BS_CORE_LIB_FLAG_NO_DISC_TS);
            bs_core_compute_pso_desc_t cp = {0};
            strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
            cp.wg_x = 4u; cp.wg_y = 4u; cp.wg_z = 4u;
            lid  = dc->sv->submit_lib(dc->sh, lflags, 0u, air0, art.byte_len);
            cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &cp, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
            ok = out_ok && (!use_argbuf || ab_ok) && BS_TEX_ID_IS_VALID(tex) &&
                 BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
            if (ok) {
                ok = (dc->sv->is_lib_ready(dc->sh, lid) == 1) &&
                     (dc->sv->is_cpso_ready(dc->sh, cpso) == 1);
            }
        }
        if (ok) {
            bs_mem_zero(NULL, outb.cpu, 1024u);
            if (use_argbuf) {
                bs_core_cmd_argbuf_entry_t ents[3] = {
                    { BS_CORE_ARGBUF_TEXTURE, 0u,  tex.raw,     0ull, 1u, 1u },
                    { BS_CORE_ARGBUF_BUFFER,  8u,  outb.id.raw, 0ull, 1u, 1u },
                    { BS_CORE_ARGBUF_TEXTURE, 16u, tex.raw,     0ull, 1u, 1u },
                };
                dc->cv->write_argbuf(dc->cmd, abb.id, 1u, 1u, ents, aliased_fetch ? 3u : 2u);
            }
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            dc->cv->enc_begin(enc);
            if (use_argbuf) {
                diff_enc_bind_buf(dc, enc, 4u, abb.id, 0u);
            } else {
                diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 0u), tex);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), outb.id, 0u);
            }
            diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 4u, 4u);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, 100ull + (uint64_t)mode);
            dc->cv->enc_destroy(enc);

            float outv[256] = {0};
            if (diff_buf_read(dc, &outb, 0u, outv, sizeof(outv))) {
                sample0 = outv[0];
                bad_voxels = 0u;
                for (uint32_t i = 0u; i < 64u; i++) {
                    if (fabsf(outv[i * 4u + 0u] - wval) > 0.01f ||
                        fabsf(outv[i * 4u + 1u] - wval) > 0.01f ||
                        fabsf(outv[i * 4u + 2u] - wval) > 0.01f ||
                        fabsf(outv[i * 4u + 3u] - 1.0f) > 0.01f) bad_voxels++;
                }
                ok = (bad_voxels == 0u);
            } else ok = 0;
        }
        if (ok) printf("[PASS] %s: 64/64 voxels=%.1f=EXACT used_disc_ts=%u\n", tag, sample0, art.used_disc_ts);
        else {
            fprintf(stderr, "[FAIL] %s: rc=%d bad=%u/64 sample0=%.3f (exp %.1f)\n", tag, rc, bad_voxels, sample0, wval);
            fails++;
        }
        if (out_ok) diff_buf_destroy(dc, &outb);
        if (ab_ok)  diff_buf_destroy(dc, &abb);
        if (BS_TEX_ID_IS_VALID(tex))   dc->mv->destroy_tex(dc->res, tex, 1005ull);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1005ull);
        if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 1005ull);
    }
    return fails;
}

static int run_pow_cas_sample3d_gpu(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, uint8_t *air0, uint32_t cap) {
    spv_buf_t cs;
    spv_begin(&cs, 96u);
    SPV(&cs, 17u, 1u);
    SPV(&cs, 11u, 1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0x00000000u);
    SPV(&cs, 14u, 0u, 1u);
    SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 30u);
    SPV(&cs, 16u, 4u, 17u, 64u, 1u, 1u);
    SPV(&cs, 71u, 30u, 11u, 27u);
    SPV(&cs, 71u, 15u, 6u, 4u); SPV(&cs, 71u, 16u, 2u); SPV(&cs, 72u, 16u, 0u, 35u, 0u);
    SPV(&cs, 71u, 31u, 34u, 0u); SPV(&cs, 71u, 31u, 33u, 0u);
    SPV(&cs, 71u, 32u, 34u, 0u); SPV(&cs, 71u, 32u, 33u, 1u);
    SPV(&cs, 71u, 33u, 34u, 0u); SPV(&cs, 71u, 33u, 33u, 2u);

    SPV(&cs, 19u, 2u); SPV(&cs, 33u, 3u, 2u); SPV(&cs, 20u, 40u);
    SPV(&cs, 22u, 5u, 32u); SPV(&cs, 21u, 6u, 32u, 0u);
    SPV(&cs, 23u, 7u, 6u, 3u); SPV(&cs, 23u, 8u, 5u, 3u); SPV(&cs, 23u, 9u, 5u, 4u);
    SPV(&cs, 32u, 10u, 1u, 7u);
    SPV(&cs, 25u, 11u, 5u, 2u, 0u, 0u, 0u, 1u, 0u);
    SPV(&cs, 26u, 12u); SPV(&cs, 27u, 13u, 11u);
    SPV(&cs, 32u, 14u, 0u, 11u); SPV(&cs, 32u, 19u, 0u, 12u);
    SPV(&cs, 29u, 15u, 6u); SPV(&cs, 30u, 16u, 15u);
    SPV(&cs, 32u, 17u, 12u, 16u); SPV(&cs, 32u, 18u, 12u, 6u);

    SPV(&cs, 43u, 6u, 20u, 0u); SPV(&cs, 43u, 6u, 21u, 1u); SPV(&cs, 43u, 6u, 22u, 2u);
    SPV(&cs, 43u, 6u, 23u, 3u); SPV(&cs, 43u, 6u, 24u, 4u); SPV(&cs, 43u, 6u, 25u, 5u);
    SPV(&cs, 43u, 5u, 26u, 0x00000000u); SPV(&cs, 43u, 5u, 27u, 0x80000000u);
    SPV(&cs, 43u, 5u, 28u, 0x3F000000u); SPV(&cs, 43u, 5u, 29u, 0x3E800000u);
    SPV(&cs, 44u, 8u, 34u, 28u, 28u, 28u);

    SPV(&cs, 59u, 10u, 30u, 1u); SPV(&cs, 59u, 17u, 31u, 12u);
    SPV(&cs, 59u, 14u, 32u, 0u); SPV(&cs, 59u, 19u, 33u, 0u);

    SPV(&cs, 54u, 2u, 4u, 0u, 3u);
    SPV(&cs, 248u, 50u);
    SPV(&cs, 65u, 18u, 51u, 31u, 20u, 20u); SPV(&cs, 61u, 6u, 52u, 51u); SPV(&cs, 249u, 53u);
    SPV(&cs, 248u, 53u);
    SPV(&cs, 245u, 6u, 54u, 52u, 50u, 56u, 53u);
    SPV(&cs, 128u, 6u, 55u, 54u, 21u);
    SPV(&cs, 230u, 6u, 56u, 51u, 21u, 20u, 20u, 55u, 54u);
    SPV(&cs, 170u, 40u, 57u, 56u, 54u);
    SPV(&cs, 246u, 58u, 53u, 0u); SPV(&cs, 250u, 57u, 58u, 53u);

    SPV(&cs, 248u, 58u);
    SPV(&cs, 61u, 7u, 60u, 30u); SPV(&cs, 81u, 6u, 61u, 60u, 0u);
    SPV(&cs, 170u, 40u, 62u, 61u, 20u);
    SPV(&cs, 247u, 80u, 0u); SPV(&cs, 250u, 62u, 63u, 80u);

    SPV(&cs, 248u, 63u);
    SPV(&cs, 12u, 5u, 64u, 1u, 26u, 27u, 28u);
    SPV(&cs, 12u, 5u, 65u, 1u, 26u, 26u, 28u);
    SPV(&cs, 12u, 5u, 66u, 1u, 26u, 26u, 26u);
    SPV(&cs, 12u, 5u, 67u, 1u, 26u, 29u, 28u);
    SPV(&cs, 124u, 6u, 68u, 64u); SPV(&cs, 65u, 18u, 72u, 31u, 20u, 21u); SPV(&cs, 62u, 72u, 68u);
    SPV(&cs, 124u, 6u, 69u, 65u); SPV(&cs, 65u, 18u, 73u, 31u, 20u, 22u); SPV(&cs, 62u, 73u, 69u);
    SPV(&cs, 124u, 6u, 70u, 66u); SPV(&cs, 65u, 18u, 74u, 31u, 20u, 23u); SPV(&cs, 62u, 74u, 70u);
    SPV(&cs, 124u, 6u, 71u, 67u); SPV(&cs, 65u, 18u, 75u, 31u, 20u, 24u); SPV(&cs, 62u, 75u, 71u);
    SPV(&cs, 61u, 11u, 76u, 32u); SPV(&cs, 61u, 12u, 77u, 33u);
    SPV(&cs, 86u, 13u, 78u, 76u, 77u);
    SPV(&cs, 88u, 9u, 79u, 78u, 34u, 2u, 26u);
    SPV(&cs, 81u, 5u, 81u, 79u, 0u); SPV(&cs, 124u, 6u, 82u, 81u);
    SPV(&cs, 65u, 18u, 83u, 31u, 20u, 25u); SPV(&cs, 62u, 83u, 82u);
    SPV(&cs, 249u, 80u);
    SPV(&cs, 248u, 80u); SPV0(&cs, 253u); SPV0(&cs, 56u);

    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air0, cap, &art);
    int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u && art.used_disc_ts == 1u;
    uint32_t outu[8] = {0};
    float p_m0 = -1.0f, p_p0 = -1.0f, p_00 = -1.0f, p_25 = -1.0f, s3d = -1.0f;
    diff_gpu_buf_t outb = {0};
    int out_ok = 0;
    bs_tex_id  tex  = { 0ull };
    bs_smp_id  smp  = { 0ull };
    bs_lib_id  lid  = { 0ull };
    bs_cpso_id cpso = { 0ull };
    bs_core_texture_desc_t td3 = { 1u, 1u, 2u, 2u, 125u, 1u, 1u, 1u | (3u << 8) | (2u << 16) };
    bs_core_sampler_desc_t smd = { 1u, 1u, 0u, 1u, 0.0f, 0.0f, 0.0f };
    if (ok) {
        out_ok = diff_buf_create(dc, 64u, &outb);
        tex    = dc->mv->create_tex(dc->res, &td3);
        smp    = dc->rv->create_smp(dc->res, &smd);
        bs_core_compute_pso_desc_t cp = {0};
        strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
        cp.wg_x = 64u; cp.wg_y = 1u; cp.wg_z = 1u;
        lid  = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air0, art.byte_len);
        cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &cp, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
        ok = out_ok && BS_TEX_ID_IS_VALID(tex) && BS_SMP_ID_IS_VALID(smp) &&
             BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
        dc->sv->flush_compiles(dc->sh);
        if (ok) {
            ok = (dc->sv->is_lib_ready(dc->sh, lid) == 1) &&
                 (dc->sv->is_cpso_ready(dc->sh, cpso) == 1);
        }
    }
    if (ok) {
        bs_mem_zero(NULL, outb.cpu, 64u);
        bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
        dc->cv->enc_begin(enc);
        diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), outb.id, 0u);
        diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 1u), tex);
        diff_enc_bind_smp(dc, enc, p_vk_kit_spirv_smp_idx(0u, 2u), smp);
        diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 64u, 1u, 1u);
        dc->cv->enc_end(enc);
        diff_commit_wait(dc, enc, 200ull);
        dc->cv->enc_destroy(enc);
        if (diff_buf_read(dc, &outb, 0u, outu, sizeof(outu))) {
            bs_mem_copy(NULL, &p_m0, 4u, &outu[1], 4u);
            bs_mem_copy(NULL, &p_p0, 4u, &outu[2], 4u);
            bs_mem_copy(NULL, &p_00, 4u, &outu[3], 4u);
            bs_mem_copy(NULL, &p_25, 4u, &outu[4], 4u);
            bs_mem_copy(NULL, &s3d,  4u, &outu[5], 4u);
            ok = (outu[0] == 64u) &&
                 !isnan(p_m0) && fabsf(p_m0) < 0.001f &&
                 !isnan(p_p0) && fabsf(p_p0) < 0.001f &&
                 !isnan(p_00) && fabsf(p_00 - 1.0f) < 0.001f &&
                 !isnan(p_25) && fabsf(p_25 - 0.5f) < 0.001f &&
                 !isnan(s3d);
        } else ok = 0;
    }
    if (ok) printf("[PASS] RCA19b_pow_negzero_cas_sample3d_gpu: cas=%u pow=(-0:%.2f,+0:%.2f,0^0:%.2f,0.25:%.2f)\n",
                   outu[0], p_m0, p_p0, p_00, p_25);
    else fprintf(stderr, "[FAIL] RCA19b_pow_negzero_cas_sample3d_gpu: rc=%d cas=%u pow=(-0:%g,+0:%g,0^0:%g,0.25:%g)\n",
                 rc, outu[0], p_m0, p_p0, p_00, p_25);
    if (out_ok) diff_buf_destroy(dc, &outb);
    if (BS_TEX_ID_IS_VALID(tex))   dc->mv->destroy_tex(dc->res, tex, 1005ull);
    if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1005ull);
    if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 1005ull);
    if (BS_SMP_ID_IS_VALID(smp))   dc->rv->destroy_smp(dc->res, smp, 1005ull);
    return ok ? 0 : 1;
}

static int run_fence_elision_checks(p_vk_kit_spirv_ctx_t *dctx, uint8_t *air0, uint32_t cap) {
    static const struct {
        const char *tag;
        uint32_t    dim;
        int         write_first;
        int         use_barrier;
        int         expect_fence;
        const char *sym;
    } kCases[3] = {
        { "RCA19c_aliased_3d_barrier_keeps_fence", 2u, 1, 1, 1, "air.fence_texture_3d" },
        { "RCA19d_aliased_3d_fetch_keeps_fence",   2u, 1, 0, 1, "air.fence_texture_3d" },
        { "RCA19e_post_barrier_epilogue_elides",   1u, 0, 1, 0, "air.fence_texture_2d" },
    };
    int fails = 0;
    for (uint32_t ci = 0u; ci < 3u; ci++) {
        spv_buf_t cs;
        spv_begin(&cs, 48u);
        SPV(&cs, 17u, 1u); SPV(&cs, 14u, 0u, 1u);
        SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
        SPV(&cs, 16u, 4u, 17u, 4u, 1u, 1u);
        SPV(&cs, 71u, 20u, 34u, 0u); SPV(&cs, 71u, 20u, 33u, 0u);
        SPV(&cs, 71u, 21u, 34u, 0u); SPV(&cs, 71u, 21u, 33u, 1u);
        SPV(&cs, 19u, 2u); SPV(&cs, 33u, 3u, 2u);
        SPV(&cs, 22u, 5u, 32u); SPV(&cs, 21u, 6u, 32u, 0u); SPV(&cs, 21u, 7u, 32u, 1u);
        SPV(&cs, 23u, 8u, 5u, 4u);
        SPV(&cs, 23u, 9u, 7u, (kCases[ci].dim == 2u) ? 3u : 2u);
        SPV(&cs, 25u, 10u, 5u, kCases[ci].dim, 0u, 0u, 0u, 2u, 1u);
        SPV(&cs, 25u, 11u, 5u, kCases[ci].dim, 0u, 0u, 0u, kCases[ci].write_first ? 1u : 2u, kCases[ci].write_first ? 0u : 1u);
        SPV(&cs, 32u, 12u, 0u, 10u); SPV(&cs, 32u, 13u, 0u, 11u);
        SPV(&cs, 43u, 7u, 14u, 0u);
        if (kCases[ci].dim == 2u) SPV(&cs, 44u, 9u, 15u, 14u, 14u, 14u);
        else                      SPV(&cs, 44u, 9u, 15u, 14u, 14u);
        SPV(&cs, 43u, 5u, 16u, 0x3F800000u); SPV(&cs, 44u, 8u, 17u, 16u, 16u, 16u, 16u);
        SPV(&cs, 43u, 6u, 18u, 2u); SPV(&cs, 43u, 6u, 19u, kCases[ci].write_first ? 0x108u : 0x908u);
        SPV(&cs, 59u, 12u, 20u, 0u); SPV(&cs, 59u, 13u, 21u, 0u);
        SPV(&cs, 54u, 2u, 4u, 0u, 3u); SPV(&cs, 248u, 22u);
        SPV(&cs, 61u, 10u, 23u, 20u);
        if (kCases[ci].write_first) {
            SPV(&cs, 99u, 23u, 15u, 17u);
            if (kCases[ci].use_barrier) SPV(&cs, 224u, 18u, 18u, 19u);
            SPV(&cs, 61u, 11u, 24u, 21u);
            SPV(&cs, 95u, 8u, 25u, 24u, 15u, 2u, 14u);
            SPV(&cs, 99u, 23u, 15u, 25u);
        } else {
            SPV(&cs, 98u, 8u, 25u, 23u, 15u);
            if (kCases[ci].use_barrier) SPV(&cs, 224u, 18u, 18u, 19u);
            SPV(&cs, 61u, 11u, 24u, 21u);
            SPV(&cs, 99u, 24u, 15u, 25u);
        }
        SPV0(&cs, 253u); SPV0(&cs, 56u);
        p_vk_kit_spirv_bind_entry_t abm[2] = {
            { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 1u, 0u },
            { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 1u, 1u, 1u },
        };
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
        req.argbuf_set_mask = 1u; req.bind_map = abm; req.bind_map_count = 2u;
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air0, cap, &art);
        int has_f = (rc == BS_SMELTER_OK &&
                     bs_mem_find(air0, art.byte_len, kCases[ci].sym, strlen(kCases[ci].sym)) != NULL);
        if (rc == BS_SMELTER_OK && has_f == kCases[ci].expect_fence) {
            printf("[PASS] %s: has_fence=%d (exp %d)\n", kCases[ci].tag, has_f, kCases[ci].expect_fence);
        } else {
            fprintf(stderr, "[FAIL] %s: rc=%d has_fence=%d (exp %d)\n", kCases[ci].tag, rc, has_f, kCases[ci].expect_fence);
            fails++;
        }
    }
    /* RCA19f: Loop reading NonWritable srcImg and writing NonReadable (writeonly) dstImg elides texture fence */
    static constexpr uint32_t kWoLoopSpv[168] = {
        0x07230203u, 0x00010300u, 0x00070000u, 0x0000001cu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u,
        0x0005000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000001u, 0x00000001u,
        0x00000001u, 0x00040047u, 0x00000002u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000002u, 0x00000021u, 0x00000000u, 0x00030047u,
        0x00000002u, 0x00000018u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000021u, 0x00000001u,
        0x00030047u, 0x00000003u, 0x00000019u, 0x00020013u, 0x00000004u, 0x00030021u, 0x00000005u, 0x00000004u, 0x00030016u, 0x00000006u,
        0x00000020u, 0x00040015u, 0x00000007u, 0x00000020u, 0x00000001u, 0x00020014u, 0x00000008u, 0x00040017u, 0x00000009u, 0x00000006u,
        0x00000004u, 0x00040017u, 0x0000000au, 0x00000007u, 0x00000002u, 0x00090019u, 0x0000000bu, 0x00000006u, 0x00000001u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000002u, 0x00000001u, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu,
        0x00000002u, 0x00000000u, 0x0004003bu, 0x0000000cu, 0x00000003u, 0x00000000u, 0x0004002bu, 0x00000007u, 0x0000000du, 0x00000000u,
        0x0004002bu, 0x00000007u, 0x0000000eu, 0x00000001u, 0x0004002bu, 0x00000007u, 0x0000000fu, 0x00000010u, 0x00050036u, 0x00000004u,
        0x00000001u, 0x00000000u, 0x00000005u, 0x000200f8u, 0x00000010u, 0x000200f9u, 0x00000011u, 0x000200f8u, 0x00000011u, 0x000700f5u,
        0x00000007u, 0x00000012u, 0x0000000du, 0x00000010u, 0x00000013u, 0x00000014u, 0x000500b1u, 0x00000008u, 0x00000015u, 0x00000012u,
        0x0000000fu, 0x000400f6u, 0x00000016u, 0x00000014u, 0x00000000u, 0x000400fau, 0x00000015u, 0x00000017u, 0x00000016u, 0x000200f8u,
        0x00000017u, 0x00050050u, 0x0000000au, 0x00000018u, 0x00000012u, 0x0000000du, 0x0004003du, 0x0000000bu, 0x00000019u, 0x00000002u,
        0x00050062u, 0x00000009u, 0x0000001au, 0x00000019u, 0x00000018u, 0x0004003du, 0x0000000bu, 0x0000001bu, 0x00000003u, 0x00040063u,
        0x0000001bu, 0x00000018u, 0x0000001au, 0x000200f9u, 0x00000014u, 0x000200f8u, 0x00000014u, 0x00050080u, 0x00000007u, 0x00000013u,
        0x00000012u, 0x0000000eu, 0x000200f9u, 0x00000011u, 0x000200f8u, 0x00000016u, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_bind_entry_t wbm[2] = {
        { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 1u, 0u },
        { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 1u, 1u, 1u },
    };
    p_vk_kit_spirv_stage_req_t wreq = {0};
    wreq.words = kWoLoopSpv; wreq.word_count = 168u; wreq.stage = BS_SMELTER_STAGE_CS;
    wreq.argbuf_set_mask = 1u; wreq.bind_map = wbm; wreq.bind_map_count = 2u;
    bs_smelter_artifact_t wart = {0};
    int wrc = p_vk_kit_spirv_compile_stage(dctx, &wreq, air0, cap, &wart);
    int whas_f = (wrc == BS_SMELTER_OK && bs_mem_find(air0, wart.byte_len, "air.fence_texture_2d", 20u) != NULL);
    if (wrc == BS_SMELTER_OK && whas_f == 0) {
        printf("[PASS] RCA19f_writeonly_loop_elides_fence: has_fence=0 (exp 0)\n");
    } else {
        fprintf(stderr, "[FAIL] RCA19f_writeonly_loop_elides_fence: rc=%d has_fence=%d (exp 0)\n", wrc, whas_f);
        fails++;
    }
    /* RCA19g: OpDecorate Volatile (21) on storage image emits device_coherent read + write AIR */
    spv_buf_t vcs;
    spv_begin(&vcs, 32u);
    SPV(&vcs, 17u, 1u); SPV(&vcs, 14u, 0u, 1u);
    SPV(&vcs, 15u, 5u, 4u, 0x6E69616Du, 0u);
    SPV(&vcs, 16u, 4u, 17u, 8u, 8u, 1u);
    SPV(&vcs, 71u, 20u, 34u, 0u); SPV(&vcs, 71u, 20u, 33u, 0u); SPV(&vcs, 71u, 20u, 21u); /* Volatile */
    SPV(&vcs, 19u, 2u); SPV(&vcs, 33u, 3u, 2u);
    SPV(&vcs, 22u, 5u, 32u); SPV(&vcs, 21u, 6u, 32u, 0u); SPV(&vcs, 21u, 7u, 32u, 1u);
    SPV(&vcs, 23u, 8u, 5u, 4u); SPV(&vcs, 23u, 9u, 7u, 2u);
    SPV(&vcs, 25u, 10u, 5u, 1u, 0u, 0u, 0u, 2u, 1u);
    SPV(&vcs, 32u, 12u, 0u, 10u);
    SPV(&vcs, 43u, 7u, 14u, 0u); SPV(&vcs, 44u, 9u, 15u, 14u, 14u);
    SPV(&vcs, 43u, 5u, 16u, 0x3F800000u); SPV(&vcs, 44u, 8u, 17u, 16u, 16u, 16u, 16u);
    SPV(&vcs, 43u, 6u, 18u, 2u); SPV(&vcs, 43u, 6u, 19u, 0u);
    SPV(&vcs, 59u, 12u, 20u, 0u);
    SPV(&vcs, 54u, 2u, 4u, 0u, 3u); SPV(&vcs, 248u, 22u);
    SPV(&vcs, 61u, 10u, 23u, 20u);
    SPV(&vcs, 99u, 23u, 15u, 17u);
    SPV(&vcs, 224u, 18u, 18u, 19u); /* OpControlBarrier(Workgroup, Workgroup, 0) */
    SPV(&vcs, 98u, 8u, 24u, 23u, 15u);
    SPV(&vcs, 99u, 23u, 15u, 24u);
    SPV0(&vcs, 253u); SPV0(&vcs, 56u);
    p_vk_kit_spirv_bind_entry_t vbm[1] = { { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 1u, 0u } };
    p_vk_kit_spirv_stage_req_t vreq = {0};
    vreq.words = vcs.w; vreq.word_count = vcs.n; vreq.stage = BS_SMELTER_STAGE_CS;
    vreq.argbuf_set_mask = 1u; vreq.bind_map = vbm; vreq.bind_map_count = 1u;
    bs_smelter_artifact_t vart = {0};
    int vrc = p_vk_kit_spirv_compile_stage(dctx, &vreq, air0, cap, &vart);
    int vhas_r = (vrc == BS_SMELTER_OK && bs_mem_find(air0, vart.byte_len, "air.read_texture_2d.device_coherent", 35u) != NULL);
    int vhas_w = (vrc == BS_SMELTER_OK && bs_mem_find(air0, vart.byte_len, "air.write_texture_2d.device_coherent", 36u) != NULL);
    if (vrc == BS_SMELTER_OK && vhas_r && vhas_w) {
        printf("[PASS] RCA19g_volatile_image_device_coherent: read_coh=1 write_coh=1\n");
    } else {
        fprintf(stderr, "[FAIL] RCA19g_volatile_image_device_coherent: rc=%d read_coh=%d write_coh=%d\n", vrc, vhas_r, vhas_w);
        fails++;
    }
    return fails;
}

typedef struct smelter_rej_rec {
    uint32_t count;
    char     last_reason[48];
} smelter_rej_rec_t;

static void smelter_test_rej_cb(void *ctx, const bs_smelter_reject_info_t *info) {
    smelter_rej_rec_t *r = (smelter_rej_rec_t *)ctx;
    if (!r || !info) return;
    r->count++;
    r->last_reason[0] = '\0';
    if (info->reason) {
        size_t n = strlen(info->reason);
        if (n >= sizeof(r->last_reason)) n = sizeof(r->last_reason) - 1u;
        bs_mem_copy(NULL, r->last_reason, sizeof(r->last_reason), info->reason, n);
        r->last_reason[n] = '\0';
    }
}

static void build_ubo_vs(spv_buf_t *vs) {
    spv_begin(vs, 32u);
    SPV(vs, 17u, 1u);
    SPV(vs, 14u, 0u, 1u);
    SPV(vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 14u);
    SPV(vs, 71u, 14u, 11u, 0u);
    SPV(vs, 71u, 9u, 2u);
    SPV(vs, 72u, 9u, 0u, 35u, 0u);
    SPV(vs, 71u, 12u, 34u, 0u);
    SPV(vs, 71u, 12u, 33u, 0u);
    SPV(vs, 19u, 2u); SPV(vs, 33u, 3u, 2u);
    SPV(vs, 22u, 5u, 32u); SPV(vs, 23u, 6u, 5u, 4u);
    SPV(vs, 21u, 7u, 32u, 0u); SPV(vs, 43u, 7u, 8u, 0u);
    SPV(vs, 30u, 9u, 6u);
    SPV(vs, 32u, 10u, 2u, 9u); SPV(vs, 32u, 11u, 2u, 6u);
    SPV(vs, 59u, 10u, 12u, 2u);
    SPV(vs, 32u, 13u, 3u, 6u); SPV(vs, 59u, 13u, 14u, 3u);
    SPV(vs, 54u, 2u, 4u, 0u, 3u); SPV(vs, 248u, 15u);
    SPV(vs, 65u, 11u, 16u, 12u, 8u);
    SPV(vs, 61u, 6u, 17u, 16u);
    SPV(vs, 62u, 14u, 17u);
    SPV0(vs, 253u); SPV0(vs, 56u);
}

static void build_min_tes(spv_buf_t *tes) {
    spv_begin(tes, 24u);
    SPV(tes, 17u, 10u);
    SPV(tes, 14u, 0u, 1u);
    SPV(tes, 15u, 2u, 4u, 0x6E69616Du, 0u, 11u);
    SPV(tes, 16u, 4u, 22u); SPV(tes, 16u, 4u, 1u); SPV(tes, 16u, 4u, 4u);
    SPV(tes, 71u, 11u, 11u, 0u);
    SPV(tes, 19u, 2u); SPV(tes, 33u, 3u, 2u);
    SPV(tes, 22u, 5u, 32u); SPV(tes, 23u, 6u, 5u, 4u);
    SPV(tes, 43u, 5u, 7u, 0u); SPV(tes, 43u, 5u, 8u, 0x3F800000u);
    SPV(tes, 44u, 6u, 9u, 7u, 7u, 7u, 8u);
    SPV(tes, 32u, 10u, 3u, 6u); SPV(tes, 59u, 10u, 11u, 3u);
    SPV(tes, 54u, 2u, 4u, 0u, 3u); SPV(tes, 248u, 12u);
    SPV(tes, 62u, 11u, 9u);
    SPV0(tes, 253u); SPV0(tes, 56u);
}

static void build_min_gs(spv_buf_t *gs) {
    spv_begin(gs, 24u);
    SPV(gs, 17u, 2u);
    SPV(gs, 14u, 0u, 1u);
    SPV(gs, 15u, 3u, 4u, 0x6E69616Du, 0u, 11u);
    SPV(gs, 16u, 4u, 19u); SPV(gs, 16u, 4u, 27u);
    SPV(gs, 16u, 4u, 26u, 1u); SPV(gs, 16u, 4u, 0u, 1u);
    SPV(gs, 71u, 11u, 11u, 0u);
    SPV(gs, 19u, 2u); SPV(gs, 33u, 3u, 2u);
    SPV(gs, 22u, 5u, 32u); SPV(gs, 23u, 6u, 5u, 4u);
    SPV(gs, 43u, 5u, 7u, 0u); SPV(gs, 43u, 5u, 8u, 0x3F800000u);
    SPV(gs, 44u, 6u, 9u, 7u, 7u, 7u, 8u);
    SPV(gs, 32u, 10u, 3u, 6u); SPV(gs, 59u, 10u, 11u, 3u);
    SPV(gs, 54u, 2u, 4u, 0u, 3u); SPV(gs, 248u, 12u);
    SPV(gs, 62u, 11u, 9u);
    SPV0(gs, 218u); SPV0(gs, 219u);
    SPV0(gs, 253u); SPV0(gs, 56u);
}

static int run_loud_reject_and_strict_embed_checks(uint8_t *air0, uint32_t cap) {
    int fails = 0;
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(NULL, cap, 16u);
    smelter_rej_rec_t rec = {0};
    bs_smelter_deps_t rd = {0};
    rd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; rd.opt_level = 2u;
    rd.reject_fn = smelter_test_rej_cb; rd.cb_ctx = &rec;
    diff_spirv_ctx_t rsc;
    p_vk_kit_spirv_ctx_t *rctx = diff_spirv_ctx_init(&rsc, &rd) ? rsc.kit : NULL;
    if (!air1 || !rctx) {
        diff_spirv_ctx_destroy(&rsc);
        if (air1) bs_mem_host_free(NULL, air1);
        return 1;
    }

    spv_buf_t vs, tes, gs;
    build_ubo_vs(&vs); build_min_tes(&tes); build_min_gs(&gs);

    /* 1. Front-door invalid & overflow paths must fire reject_fn and increment stats.rejected */
    p_vk_kit_spirv_stage_req_t sreq = {0};
    bs_smelter_artifact_t art = {0}, art2 = {0};
    p_vk_kit_spirv_tess_artifact_t tart = {0};
    p_vk_kit_spirv_gs_artifact_t gart = {0};
    int r1 = p_vk_kit_spirv_compile_stage(rctx, &sreq, air0, cap, &art); /* NULL words */
    sreq.words = vs.w; sreq.word_count = vs.n; sreq.stage = BS_SMELTER_STAGE_VS;
    int r2 = p_vk_kit_spirv_compile_stage(rctx, &sreq, air0, 16u, &art); /* out_cap < 256 */
    int r3 = p_vk_kit_spirv_compile_gfx_pair(rctx, NULL, air0, cap, &art, air1, cap, &art2);
    int r4 = p_vk_kit_spirv_compile_tess_air(rctx, NULL, air0, cap, air1, cap, &tart);
    int r5 = p_vk_kit_spirv_compile_gs_air(rctx, NULL, air0, cap, air1, cap, &gart);
    int r6 = p_vk_kit_spirv_compile_stage(rctx, &sreq, air0, 256u, &art); /* valid VS overflowing 256B cap */
    bs_smelter_stats_t st = {0};
    p_vk_kit_spirv_get_stats(rctx, &st);
    int ok_fd = (r1 == BS_SMELTER_ERR_INVALID && r2 == BS_SMELTER_ERR_INVALID &&
                 r3 == BS_SMELTER_ERR_INVALID && r4 == BS_SMELTER_ERR_INVALID &&
                 r5 == BS_SMELTER_ERR_INVALID && r6 == BS_SMELTER_ERR_OVERFLOW &&
                 rec.count == 6u && st.rejected == 6u);
    if (ok_fd) printf("[PASS] RCA20a_dair_frontdoor_loud_rejects: 6/6 invalid+overflow rc/cb/stats matched\n");
    else {
        fprintf(stderr, "[FAIL] RCA20a_dair_frontdoor_loud_rejects: rc=(%d,%d,%d,%d,%d,%d) cb=%u rej=%u\n",
                r1, r2, r3, r4, r5, r6, rec.count, st.rejected);
        fails++;
    }

    /* 2. Strict embedded stage enforcement (plan_embedded_stage strict_errors=true) for Tess + GS */
    p_vk_kit_spirv_bind_entry_t abm = { 0u, 0u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 0u, 0u };
    p_vk_kit_spirv_tess_req_t treq = {0};
    treq.vs_words = vs.w; treq.vs_word_count = vs.n;
    treq.tes_words = tes.w; treq.tes_word_count = tes.n;
    treq.patch_control_points = 3u;
    treq.argbuf_set_mask = 1u;
    rec.last_reason[0] = '\0';
    int tr_bad = p_vk_kit_spirv_compile_tess_air(rctx, &treq, air0, cap, air1, cap, &tart);
    int tr_bad_ok = (tr_bad == BS_SMELTER_ERR_REJECTED && strcmp(rec.last_reason, "argbuf_buf_miss") == 0);
    treq.bind_map = &abm; treq.bind_map_count = 1u;
    int tr_good = p_vk_kit_spirv_compile_tess_air(rctx, &treq, air0, cap, air1, cap, &tart);
    int tr_good_ok = (tr_good == BS_SMELTER_OK && tart.obj_air_len > 0u && tart.mesh_air_len > 0u);
    if (tr_bad_ok && tr_good_ok) {
        printf("[PASS] RCA20b_dair_tess_strict_embed: missing_abm=REJECTED(argbuf_buf_miss) mapped=OK(%u+%uB)\n",
               tart.obj_air_len, tart.mesh_air_len);
    } else {
        fprintf(stderr, "[FAIL] RCA20b_dair_tess_strict_embed: bad_rc=%d reason='%s' good_rc=%d len=(%u,%u)\n",
                tr_bad, rec.last_reason, tr_good, tart.obj_air_len, tart.mesh_air_len);
        fails++;
    }

    p_vk_kit_spirv_gs_req_t greq = {0};
    greq.vs_words = vs.w; greq.vs_word_count = vs.n;
    greq.gs_words = gs.w; greq.gs_word_count = gs.n;
    greq.argbuf_set_mask = 1u;
    rec.last_reason[0] = '\0';
    int gr_bad = p_vk_kit_spirv_compile_gs_air(rctx, &greq, air0, cap, air1, cap, &gart);
    int gr_bad_ok = (gr_bad == BS_SMELTER_ERR_REJECTED && strcmp(rec.last_reason, "argbuf_buf_miss") == 0);
    greq.bind_map = &abm; greq.bind_map_count = 1u;
    int gr_good = p_vk_kit_spirv_compile_gs_air(rctx, &greq, air0, cap, air1, cap, &gart);
    int gr_good_ok = (gr_good == BS_SMELTER_OK && gart.obj_air_len > 0u && gart.mesh_air_len > 0u);
    if (gr_bad_ok && gr_good_ok) {
        printf("[PASS] RCA20c_dair_gs_strict_embed: missing_abm=REJECTED(argbuf_buf_miss) mapped=OK(%u+%uB)\n",
               gart.obj_air_len, gart.mesh_air_len);
    } else {
        fprintf(stderr, "[FAIL] RCA20c_dair_gs_strict_embed: bad_rc=%d reason='%s' good_rc=%d len=(%u,%u)\n",
                gr_bad, rec.last_reason, gr_good, gart.obj_air_len, gart.mesh_air_len);
        fails++;
    }

    diff_spirv_ctx_destroy(&rsc);
    bs_mem_host_free(NULL, air1);
    return fails;
}

static int run_float_controls_ieee_gpu(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, uint8_t *air0, uint32_t cap) {
    spv_buf_t cs;
    spv_begin(&cs, 96u);
    SPV(&cs, 17u, 1u);     /* Shader */
    SPV(&cs, 17u, 9u);     /* Float16 */
    SPV(&cs, 17u, 4461u);  /* SignedZeroInfNanPreserve */
    SPV(&cs, 17u, 4462u);  /* RoundingModeRTE */
    SPV(&cs, 14u, 0u, 1u); /* Logical GLSL450 */
    SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
    SPV(&cs, 16u, 4u, 17u, 1u, 1u, 1u);
    SPV(&cs, 16u, 4u, 4461u, 32u); /* SignedZeroInfNanPreserve 32 */
    SPV(&cs, 16u, 4u, 4462u, 32u); /* RoundingModeRTE 32 */
    SPV(&cs, 16u, 4u, 4461u, 16u); /* SignedZeroInfNanPreserve 16 */
    SPV(&cs, 16u, 4u, 4462u, 16u); /* RoundingModeRTE 16 */
    SPV(&cs, 71u, 15u, 6u, 4u); SPV(&cs, 71u, 16u, 2u); SPV(&cs, 72u, 16u, 0u, 35u, 0u);
    SPV(&cs, 71u, 31u, 34u, 0u); SPV(&cs, 71u, 31u, 33u, 0u);
    SPV(&cs, 71u, 32u, 34u, 0u); SPV(&cs, 71u, 32u, 33u, 1u);
    SPV(&cs, 19u, 2u); SPV(&cs, 33u, 3u, 2u);
    SPV(&cs, 22u, 5u, 32u); SPV(&cs, 21u, 6u, 32u, 0u); SPV(&cs, 22u, 7u, 16u); SPV(&cs, 21u, 8u, 16u, 0u);
    SPV(&cs, 29u, 15u, 6u); SPV(&cs, 30u, 16u, 15u);
    SPV(&cs, 32u, 17u, 12u, 16u); SPV(&cs, 32u, 18u, 12u, 6u);
    for (uint32_t k = 0u; k < 10u; k++) SPV(&cs, 43u, 6u, 20u + k, k);
    SPV(&cs, 43u, 5u, 33u, 0x00000000u); /* +0.0f literal for optimizer guard test */
    SPV(&cs, 43u, 5u, 34u, 0x40A00000u); /* +5.0f */
    SPV(&cs, 43u, 5u, 35u, 0x3F800000u); /* +1.0f */
    SPV(&cs, 43u, 7u, 36u, 0x0000u);     /* +0.0h */
    SPV(&cs, 43u, 7u, 37u, 0x4500u);     /* +5.0h */
    SPV(&cs, 43u, 7u, 38u, 0x3C00u);     /* +1.0h */
    SPV(&cs, 59u, 17u, 31u, 12u);        /* in_u[] */
    SPV(&cs, 59u, 17u, 32u, 12u);        /* out_u[] */

    SPV(&cs, 54u, 2u, 4u, 0u, 3u); SPV(&cs, 248u, 40u);
    /* Load runtime inputs: in[0]=-0.0f, in[1]=+0.0f, in[2]=NaN, in[3]=0x8000 (-0.0h) */
    SPV(&cs, 65u, 18u, 41u, 31u, 20u, 20u); SPV(&cs, 61u, 6u, 42u, 41u); SPV(&cs, 124u, 5u, 43u, 42u); /* nz */
    SPV(&cs, 65u, 18u, 44u, 31u, 20u, 21u); SPV(&cs, 61u, 6u, 45u, 44u); SPV(&cs, 124u, 5u, 46u, 45u); /* pz */
    SPV(&cs, 65u, 18u, 47u, 31u, 20u, 22u); SPV(&cs, 61u, 6u, 48u, 47u); SPV(&cs, 124u, 5u, 49u, 48u); /* qnan */
    SPV(&cs, 65u, 18u, 50u, 31u, 20u, 23u); SPV(&cs, 61u, 6u, 51u, 50u);
    SPV(&cs, 114u, 8u, 52u, 51u); SPV(&cs, 124u, 7u, 53u, 52u); /* nz16 */

    /* 0: (-0.0f) + (-0.0f) -> -0.0f (0x80000000) */
    SPV(&cs, 129u, 5u, 60u, 43u, 43u); SPV(&cs, 124u, 6u, 61u, 60u);
    SPV(&cs, 65u, 18u, 62u, 32u, 20u, 20u); SPV(&cs, 62u, 62u, 61u);
    /* 1: (-0.0f) + (+0.0f literal) -> +0.0f (0x00000000) — catches bad a+0->a fold */
    SPV(&cs, 129u, 5u, 63u, 43u, 33u); SPV(&cs, 124u, 6u, 64u, 63u);
    SPV(&cs, 65u, 18u, 65u, 32u, 20u, 21u); SPV(&cs, 62u, 65u, 64u);
    /* 2: (-0.0f) * (+5.0f) -> -0.0f (0x80000000) */
    SPV(&cs, 133u, 5u, 66u, 43u, 34u); SPV(&cs, 124u, 6u, 67u, 66u);
    SPV(&cs, 65u, 18u, 68u, 32u, 20u, 22u); SPV(&cs, 62u, 68u, 67u);
    /* 3: (+1.0f) / (-0.0f) -> -Inf (0xFF800000) */
    SPV(&cs, 136u, 5u, 69u, 35u, 43u); SPV(&cs, 124u, 6u, 70u, 69u);
    SPV(&cs, 65u, 18u, 71u, 32u, 20u, 23u); SPV(&cs, 62u, 71u, 70u);
    /* 4: (+1.0f) / (+0.0f) -> +Inf (0x7F800000) */
    SPV(&cs, 136u, 5u, 72u, 35u, 46u); SPV(&cs, 124u, 6u, 73u, 72u);
    SPV(&cs, 65u, 18u, 74u, 32u, 20u, 24u); SPV(&cs, 62u, 74u, 73u);
    /* 5: (+0.0f) / (+0.0f) -> NaN */
    SPV(&cs, 136u, 5u, 75u, 46u, 46u); SPV(&cs, 124u, 6u, 76u, 75u);
    SPV(&cs, 65u, 18u, 77u, 32u, 20u, 25u); SPV(&cs, 62u, 77u, 76u);
    /* 6: NaN * (+0.0f literal) -> NaN — catches bad a*0->0 fold */
    SPV(&cs, 133u, 5u, 78u, 49u, 33u); SPV(&cs, 124u, 6u, 79u, 78u);
    SPV(&cs, 65u, 18u, 80u, 32u, 20u, 26u); SPV(&cs, 62u, 80u, 79u);
    /* 7: FP16 (-0.0h) * (+5.0h) -> -0.0h (0x8000) */
    SPV(&cs, 133u, 7u, 81u, 53u, 37u); SPV(&cs, 124u, 8u, 82u, 81u); SPV(&cs, 113u, 6u, 83u, 82u);
    SPV(&cs, 65u, 18u, 84u, 32u, 20u, 27u); SPV(&cs, 62u, 84u, 83u);
    /* 8: FP16 (+1.0h) / (-0.0h) -> -Inf16 (0xFC00) */
    SPV(&cs, 136u, 7u, 85u, 38u, 53u); SPV(&cs, 124u, 8u, 86u, 85u); SPV(&cs, 113u, 6u, 87u, 86u);
    SPV(&cs, 65u, 18u, 88u, 32u, 20u, 28u); SPV(&cs, 62u, 88u, 87u);
    SPV0(&cs, 253u); SPV0(&cs, 56u);

    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air0, cap, &art);
    int no_fma = (rc == BS_SMELTER_OK &&
                  bs_mem_find(air0, art.byte_len, "air.fma.", 8u) == NULL);
    int strict_attrs = 0;
    if (rc == BS_SMELTER_OK) {
        char *ll = (char *)bs_mem_host_alloc(NULL, 65536u, 16u);
        if (ll && diff_air_opt_disasm(air0, art.byte_len, ll, 65536u)) {
            strict_attrs = (strstr(ll, "\"no-trapping-math\"=\"true\"") != NULL) &&
                           (strstr(ll, "\"no-nans-fp-math\"") == NULL) &&
                           (strstr(ll, "\"unsafe-fp-math\"") == NULL);
        }
        bs_mem_host_free(NULL, ll);
    }
    int ok = (rc == BS_SMELTER_OK && art.byte_len > 0u && no_fma && strict_attrs);
    diff_gpu_buf_t inb = {0}, outb = {0};
    int in_ok = 0, out_ok = 0;
    bs_lib_id  lid  = { 0ull };
    bs_cpso_id cpso = { 0ull };
    uint32_t outu[10] = {0};
    if (ok) {
        in_ok  = diff_buf_create(dc, 64u, &inb);
        out_ok = diff_buf_create(dc, 64u, &outb);
        bs_core_compute_pso_desc_t cp = {0};
        strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
        cp.wg_x = 1u; cp.wg_y = 1u; cp.wg_z = 1u;
        lid  = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air0, art.byte_len);
        cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &cp, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
        ok = in_ok && out_ok && BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
        dc->sv->flush_compiles(dc->sh);
        if (ok) {
            ok = (dc->sv->is_cpso_ready(dc->sh, cpso) == 1);
        }
    }
    if (ok) {
        uint32_t inv[4] = { 0x80000000u, 0x00000000u, 0x7FC00000u, 0x00008000u };
        bs_mem_copy(NULL, inb.cpu, 64u, inv, sizeof(inv));
        bs_mem_zero(NULL, outb.cpu, 64u);
        bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
        dc->cv->enc_begin(enc);
        diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), inb.id, 0u);
        diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), outb.id, 0u);
        diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 1u, 1u, 1u);
        dc->cv->enc_end(enc);
        diff_commit_wait(dc, enc, 201ull);
        dc->cv->enc_destroy(enc);
        if (diff_buf_read(dc, &outb, 0u, outu, sizeof(outu))) {
            int nan5 = ((outu[5] & 0x7F800000u) == 0x7F800000u) && ((outu[5] & 0x007FFFFFu) != 0u);
            int nan6 = ((outu[6] & 0x7F800000u) == 0x7F800000u) && ((outu[6] & 0x007FFFFFu) != 0u);
            ok = (outu[0] == 0x80000000u) && (outu[1] == 0x00000000u) && (outu[2] == 0x80000000u) &&
                 (outu[3] == 0xFF800000u) && (outu[4] == 0x7F800000u) && nan5 && nan6 &&
                 (outu[7] == 0x00008000u) && (outu[8] == 0x0000FC00u);
        } else ok = 0;
    }
    if (ok) {
        printf("[PASS] RCA20d_dair_float_controls_ieee_gpu: f32(-0=%08x +0=%08x mul=%08x -inf=%08x +inf=%08x nan=%08x,%08x) f16(-0=%04x -inf=%04x) no_fma=1\n",
               outu[0], outu[1], outu[2], outu[3], outu[4], outu[5], outu[6], outu[7], outu[8]);
    } else {
        fprintf(stderr, "[FAIL] RCA20d_dair_float_controls_ieee_gpu: rc=%d no_fma=%d out=(%08x,%08x,%08x,%08x,%08x,%08x,%08x,%04x,%04x)\n",
                rc, no_fma, outu[0], outu[1], outu[2], outu[3], outu[4], outu[5], outu[6], outu[7], outu[8]);
    }
    if (in_ok)  diff_buf_destroy(dc, &inb);
    if (out_ok) diff_buf_destroy(dc, &outb);
    if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1005ull);
    if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 1005ull);
    return ok ? 0 : 1;
}

static int run_air28_air29_barrier_atomic_gpu(diff_core_t *dc, uint8_t *air0, uint32_t cap) {
    spv_buf_t cs;
    spv_begin(&cs, 48u);
    SPV(&cs, 17u, 1u);
    SPV(&cs, 14u, 0u, 1u);
    SPV(&cs, 15u, 5u, 4u, 0x6E69616Du, 0u);
    SPV(&cs, 16u, 4u, 17u, 4u, 1u, 1u);
    SPV(&cs, 71u, 11u, 6u, 4u);
    SPV(&cs, 71u, 12u, 2u); SPV(&cs, 72u, 12u, 0u, 35u, 0u);
    SPV(&cs, 71u, 14u, 34u, 0u); SPV(&cs, 71u, 14u, 33u, 0u);
    SPV(&cs, 19u, 2u); SPV(&cs, 33u, 3u, 2u);
    SPV(&cs, 21u, 6u, 32u, 0u); /* u32 */
    SPV(&cs, 21u, 7u, 32u, 1u); /* i32 */
    SPV(&cs, 29u, 11u, 6u);     /* runtimearr u32 */
    SPV(&cs, 30u, 12u, 11u);    /* struct SSBO */
    SPV(&cs, 32u, 13u, 12u, 12u);
    SPV(&cs, 32u, 15u, 12u, 6u);
    SPV(&cs, 43u, 7u, 16u, 0u);  /* i32 0 */
    SPV(&cs, 43u, 6u, 17u, 1u);  /* u32 1 (Device scope / idx 1) */
    SPV(&cs, 43u, 6u, 18u, 2u);  /* u32 2 (Workgroup scope) */
    SPV(&cs, 43u, 6u, 19u, 0x108u); /* AcquireRelease | WorkgroupMemory */
    SPV(&cs, 43u, 6u, 20u, 0u);  /* u32 0 (Relaxed / expected) */
    SPV(&cs, 43u, 6u, 21u, 10u); /* u32 10 (add delta) */
    SPV(&cs, 43u, 6u, 22u, 77u); /* u32 77 (CAS desired) */
    SPV(&cs, 59u, 13u, 14u, 12u);
    SPV(&cs, 54u, 2u, 4u, 0u, 3u); SPV(&cs, 248u, 23u);
    SPV(&cs, 65u, 15u, 24u, 14u, 16u, 16u); /* &buf[0] */
    SPV(&cs, 234u, 6u, 25u, 24u, 17u, 20u, 21u); /* OpAtomicIAdd +10 */
    SPV(&cs, 224u, 18u, 18u, 19u);               /* OpControlBarrier WG */
    SPV(&cs, 65u, 15u, 26u, 14u, 16u, 17u); /* &buf[1] */
    SPV(&cs, 230u, 6u, 27u, 26u, 17u, 20u, 20u, 22u, 20u); /* OpAtomicCompareExchange 0->77 */
    SPV0(&cs, 253u); SPV0(&cs, 56u);

    char *ll28 = (char *)bs_mem_host_alloc(NULL, 65536u, 16u);
    char *ll29 = (char *)bs_mem_host_alloc(NULL, 65536u, 16u);
    bs_smelter_deps_t d28 = {0}, d29 = {0};
    d28.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; d28.opt_level = 2u; d28.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    d29.target_air_ver = BS_SMELTER_TARGET_M41_AIR29; d29.opt_level = 2u; d29.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    diff_spirv_ctx_t sc28, sc29;
    int ok = (ll28 && ll29 && diff_spirv_ctx_init(&sc28, &d28) && diff_spirv_ctx_init(&sc29, &d29));
    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t a28 = {0}, a29 = {0};
    int opt28 = 0, opt29 = 0, sig28 = 0, sig29 = 0, gpu_ok = 0;
    uint32_t outu[2] = {0, 0};
    if (ok) {
        int rc28 = p_vk_kit_spirv_compile_stage(sc28.kit, &req, air0, cap, &a28);
        if (rc28 == BS_SMELTER_OK && a28.air_ver_minor == 8u) {
            opt28 = diff_air_opt_disasm(air0, a28.byte_len, ll28, 65536u);
            sig28 = opt28 && (strstr(ll28, "@air.wg.barrier(i32 2, i32 1)") != NULL) &&
                    (strstr(ll28, "@air.atomic.global.add.u.i32(i32 addrspace(1)*") != NULL) &&
                    (strstr(ll28, "i32 10, i32 0, i32 2, i1 true)") != NULL);
        }
        int rc29 = p_vk_kit_spirv_compile_stage(sc29.kit, &req, air0, cap, &a29);
        if (rc29 == BS_SMELTER_OK && a29.air_ver_minor == 9u) {
            opt29 = diff_air_opt_disasm(air0, a29.byte_len, ll29, 65536u);
            sig29 = opt29 && (strstr(ll29, "@air.wg.barrier(i32 2, i32 5, i32 1)") != NULL) &&
                    (strstr(ll29, "i32 10, i32 0, i32 2, i32 0, i1 true)") != NULL) &&
                    (strstr(ll29, "i32 77, i32 0, i32 0, i32 2, i32 0, i1 true)") != NULL);
            diff_gpu_buf_t outb = {0};
            if (sig29 && diff_buf_create(dc, 64u, &outb)) {
                bs_mem_zero(NULL, outb.cpu, 64u);
                bs_core_compute_pso_desc_t cp = {0};
                strncpy(cp.cs_entry, "cs_vk", sizeof(cp.cs_entry) - 1u);
                cp.wg_x = 4u; cp.wg_y = 1u; cp.wg_z = 1u;
                bs_lib_id lid = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air0, a29.byte_len);
                bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &cp, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
                dc->sv->flush_compiles(dc->sh);
                if (BS_CPSO_ID_IS_VALID(cpso) && dc->sv->is_cpso_ready(dc->sh, cpso) == 1) {
                    bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                    dc->cv->enc_begin(enc);
                    diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), outb.id, 0u);
                    diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 1u, 1u);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, 202ull);
                    dc->cv->enc_destroy(enc);
                    if (diff_buf_read(dc, &outb, 0u, outu, sizeof(outu))) {
                        gpu_ok = (outu[0] == 40u && outu[1] == 77u);
                    }
                }
                if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 1005ull);
                if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 1005ull);
                diff_buf_destroy(dc, &outb);
            }
        }
        ok = sig28 && sig29 && gpu_ok;
    }
    if (ok) {
        printf("[PASS] RCA21a_air28_air29_barrier_atomic_gpu: air28_opt=%d air29_opt=%d gpu=(sum=%u,cas=%u)\n",
               opt28, opt29, outu[0], outu[1]);
    } else {
        fprintf(stderr, "[FAIL] RCA21a_air28_air29_barrier_atomic_gpu: opt=(%d,%d) sig=(%d,%d) gpu=%d out=(%u,%u)\n",
                opt28, opt29, sig28, sig29, gpu_ok, outu[0], outu[1]);
    }
    diff_spirv_ctx_destroy(&sc29);
    diff_spirv_ctx_destroy(&sc28);
    bs_mem_host_free(NULL, ll29);
    bs_mem_host_free(NULL, ll28);
    return ok ? 0 : 1;
}

static int run_air29_tess_barriers_strict_fp_checks(uint8_t *air0, uint32_t cap) {
    /* Minimal VS + TCS (with OpControlBarrier Workgroup Invocation None) + TES (SignedZeroInfNanPreserve 32) */
    spv_buf_t vs, tcs, tes;
    spv_begin(&vs, 20u);
    SPV(&vs, 17u, 1u); SPV(&vs, 14u, 0u, 1u);
    SPV(&vs, 15u, 0u, 4u, 0x6E69616Du, 0u, 10u);
    SPV(&vs, 71u, 10u, 11u, 0u); /* BuiltIn Position */
    SPV(&vs, 19u, 2u); SPV(&vs, 33u, 3u, 2u);
    SPV(&vs, 22u, 5u, 32u); SPV(&vs, 23u, 6u, 5u, 4u);
    SPV(&vs, 32u, 7u, 3u, 6u);
    SPV(&vs, 43u, 5u, 8u, 0x3F800000u);
    SPV(&vs, 44u, 6u, 9u, 8u, 8u, 8u, 8u);
    SPV(&vs, 59u, 7u, 10u, 3u);
    SPV(&vs, 54u, 2u, 4u, 0u, 3u); SPV(&vs, 248u, 11u);
    SPV(&vs, 62u, 10u, 9u); SPV0(&vs, 253u); SPV0(&vs, 56u);

    spv_begin(&tcs, 36u);
    SPV(&tcs, 17u, 1u); SPV(&tcs, 17u, 10u); /* Shader + Tessellation */
    SPV(&tcs, 14u, 0u, 1u);
    SPV(&tcs, 15u, 1u, 4u, 0x6E69616Du, 0u, 15u, 16u, 17u, 18u);
    SPV(&tcs, 16u, 4u, 26u, 4u); /* OutputVertices 4 */
    SPV(&tcs, 71u, 15u, 11u, 8u);  /* InvocationId */
    SPV(&tcs, 71u, 16u, 30u, 0u);  /* Location 0: out vec4 v_out[4] */
    SPV(&tcs, 71u, 17u, 11u, 11u); SPV(&tcs, 71u, 17u, 15u); /* TessLevelOuter Patch */
    SPV(&tcs, 71u, 18u, 11u, 12u); SPV(&tcs, 71u, 18u, 15u); /* TessLevelInner Patch */
    SPV(&tcs, 19u, 2u); SPV(&tcs, 33u, 3u, 2u);
    SPV(&tcs, 22u, 5u, 32u); SPV(&tcs, 21u, 6u, 32u, 0u);
    SPV(&tcs, 23u, 7u, 5u, 4u);
    SPV(&tcs, 43u, 6u, 8u, 4u); SPV(&tcs, 43u, 6u, 9u, 2u);
    SPV(&tcs, 43u, 6u, 10u, 0u); SPV(&tcs, 43u, 5u, 11u, 0x40000000u); /* 2.0f */
    SPV(&tcs, 44u, 7u, 12u, 11u, 11u, 11u, 11u);
    SPV(&tcs, 28u, 13u, 7u, 8u); /* v4[4] */
    SPV(&tcs, 28u, 14u, 5u, 8u); /* f32[4] */
    SPV(&tcs, 28u, 29u, 5u, 9u); /* f32[2] */
    SPV(&tcs, 32u, 19u, 1u, 6u);  /* ptr Input u32 */
    SPV(&tcs, 32u, 20u, 3u, 13u); /* ptr Output v4[4] */
    SPV(&tcs, 32u, 21u, 3u, 7u);  /* ptr Output v4 */
    SPV(&tcs, 32u, 22u, 3u, 14u); /* ptr Output f32[4] */
    SPV(&tcs, 32u, 23u, 3u, 29u); /* ptr Output f32[2] */
    SPV(&tcs, 32u, 24u, 3u, 5u);  /* ptr Output f32 */
    SPV(&tcs, 59u, 19u, 15u, 1u); SPV(&tcs, 59u, 20u, 16u, 3u);
    SPV(&tcs, 59u, 22u, 17u, 3u); SPV(&tcs, 59u, 23u, 18u, 3u);
    SPV(&tcs, 54u, 2u, 4u, 0u, 3u); SPV(&tcs, 248u, 25u);
    SPV(&tcs, 61u, 6u, 26u, 15u);
    SPV(&tcs, 65u, 21u, 27u, 16u, 26u); SPV(&tcs, 62u, 27u, 12u);
    SPV(&tcs, 224u, 9u, 8u, 10u); /* OpControlBarrier Workgroup(2) Invocation(4) None(0) */
    SPV(&tcs, 65u, 24u, 28u, 17u, 10u); SPV(&tcs, 62u, 28u, 11u);
    SPV(&tcs, 65u, 24u, 30u, 18u, 10u); SPV(&tcs, 62u, 30u, 11u);
    SPV0(&tcs, 253u); SPV0(&tcs, 56u);

    spv_begin(&tes, 28u);
    SPV(&tes, 17u, 1u); SPV(&tes, 17u, 10u); SPV(&tes, 17u, 4461u); /* SignedZeroInfNanPreserve */
    SPV(&tes, 14u, 0u, 1u);
    SPV(&tes, 15u, 2u, 4u, 0x6E69616Du, 0u, 12u);
    SPV(&tes, 16u, 4u, 24u); /* Quads */
    SPV(&tes, 16u, 4u, 1u);  /* SpacingEqual */
    SPV(&tes, 16u, 4u, 5u);  /* VertexOrderCcw */
    SPV(&tes, 16u, 4u, 4461u, 32u); /* SignedZeroInfNanPreserve 32 */
    SPV(&tes, 71u, 12u, 11u, 0u);
    SPV(&tes, 19u, 2u); SPV(&tes, 33u, 3u, 2u);
    SPV(&tes, 22u, 5u, 32u); SPV(&tes, 21u, 6u, 32u, 0u);
    SPV(&tes, 23u, 7u, 5u, 4u);
    SPV(&tes, 32u, 8u, 3u, 7u);
    SPV(&tes, 43u, 6u, 9u, 0x7F800001u); /* NaN cull bit pattern */
    SPV(&tes, 43u, 5u, 10u, 0x3F800000u);
    SPV(&tes, 59u, 8u, 12u, 3u);
    SPV(&tes, 54u, 2u, 4u, 0u, 3u); SPV(&tes, 248u, 13u);
    SPV(&tes, 124u, 5u, 14u, 9u); /* OpBitcast u32 -> f32 NaN */
    SPV(&tes, 80u, 7u, 15u, 14u, 14u, 14u, 10u);
    SPV(&tes, 62u, 12u, 15u); SPV0(&tes, 253u); SPV0(&tes, 56u);

    uint8_t *mair = (uint8_t *)bs_mem_host_alloc(NULL, cap, 16u);
    char *ollo = (char *)bs_mem_host_alloc(NULL, 131072u, 16u);
    char *mllo = (char *)bs_mem_host_alloc(NULL, 131072u, 16u);
    smelter_rej_rec_t rec = {0};
    bs_smelter_deps_t d29 = {0};
    d29.target_air_ver = BS_SMELTER_TARGET_M41_AIR29; d29.opt_level = 2u;
    d29.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    d29.reject_fn = smelter_test_rej_cb; d29.cb_ctx = &rec;
    diff_spirv_ctx_t sc29;
    int ok = (mair && ollo && mllo && diff_spirv_ctx_init(&sc29, &d29));
    int rc = -1, oopt = 0, mopt = 0, bar_ok = 0, fp_ok = 0;
    if (ok) {
        p_vk_kit_spirv_tess_req_t treq = {0};
        treq.vs_words = vs.w; treq.vs_word_count = vs.n;
        treq.tcs_words = tcs.w; treq.tcs_word_count = tcs.n;
        treq.tes_words = tes.w; treq.tes_word_count = tes.n;
        treq.patch_control_points = 4u;
        p_vk_kit_spirv_tess_artifact_t tart = {0};
        rc = p_vk_kit_spirv_compile_tess_air(sc29.kit, &treq, air0, cap, mair, cap, &tart);
        if (rc == BS_SMELTER_OK) {
            oopt = diff_air_opt_disasm(air0, tart.obj_air_len, ollo, 131072u);
            mopt = diff_air_opt_disasm(mair, tart.mesh_air_len, mllo, 131072u);
            bar_ok = oopt && (strstr(ollo, "@air.wg.barrier(i32 2, i32 5, i32 1)") != NULL) &&
                     (strstr(ollo, "@air.wg.barrier(i32 16, i32 5, i32 1)") != NULL) &&
                     (strstr(ollo, "@air.wg.barrier(i32 1,") == NULL);
            fp_ok = mopt && (strstr(mllo, "\"no-trapping-math\"=\"true\"") != NULL) &&
                    (strstr(mllo, "\"no-nans-fp-math\"") == NULL) &&
                    (strstr(mllo, "\"unsafe-fp-math\"") == NULL);
        }
        ok = (rc == BS_SMELTER_OK) && bar_ok && fp_ok;
    }
    if (ok) {
        printf("[PASS] RCA21b_air29_tess_tcs_object_data_strict_fp: obj_opt=%d mesh_opt=%d bar_ok=%d fp_ok=%d\n",
               oopt, mopt, bar_ok, fp_ok);
    } else {
        fprintf(stderr, "[FAIL] RCA21b_air29_tess_tcs_object_data_strict_fp: rc=%d reason='%s' opt=(%d,%d) bar_ok=%d fp_ok=%d\n",
                rc, rec.last_reason, oopt, mopt, bar_ok, fp_ok);
    }
    diff_spirv_ctx_destroy(&sc29);
    bs_mem_host_free(NULL, mllo);
    bs_mem_host_free(NULL, ollo);
    bs_mem_host_free(NULL, mair);
    return ok ? 0 : 1;
}

int main(void) {
    diff_core_t dc;
    if (!diff_core_init(&dc, NULL)) { fprintf(stderr, "[FAIL] bs_core_create\n"); return 1; }
    const uint32_t kCap = 262144u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    bs_smelter_deps_t sd = {0};
    sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; sd.opt_level = 2u;
    sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    diff_spirv_ctx_t dsc;
    p_vk_kit_spirv_ctx_t *dctx = diff_spirv_ctx_init(&dsc, &sd) ? dsc.kit : NULL;
    int fails = 0;
    if (!air0 || !dctx) fails++;
    else {
        fails += run_3d_rw_coherence_gpu(&dc, dctx, air0, kCap);
        fails += run_pow_cas_sample3d_gpu(&dc, dctx, air0, kCap);
        fails += run_fence_elision_checks(dctx, air0, kCap);
        fails += run_loud_reject_and_strict_embed_checks(air0, kCap);
        fails += run_float_controls_ieee_gpu(&dc, dctx, air0, kCap);
        fails += run_air28_air29_barrier_atomic_gpu(&dc, air0, kCap);
        fails += run_air29_tess_barriers_strict_fp_checks(air0, kCap);
        bs_smelter_stats_t dst;
        p_vk_kit_spirv_get_stats(dctx, &dst);
        if (dst.rejected != 0u) {
            fprintf(stderr, "[FAIL] SMELTER_SYNC_COHERENCE_METAL4_AUDIT: smelter_rej=%u\n", dst.rejected);
            fails++;
        }
        if (!diff_check_zero_compile_fails(&dc, "SMELTER_SYNC_COHERENCE_METAL4_AUDIT")) fails++;
    }
    diff_reap_retired(&dc, 1005ull);
    diff_spirv_ctx_destroy(&dsc);
    bs_mem_host_free(NULL, air0);
    diff_core_destroy(&dc);
    printf("SMELTER_SYNC_COHERENCE_GPU: fails=%d\n", fails);
    return fails ? 1 : 0;
}
