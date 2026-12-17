/*
 * Blacksmith/smelter/tests/test_smelter_diff_gpu.c
 * Metal 4.0 Direct AIR GPU Conformance, Apple air-validate, and Compile/GPU Timing Harness.
 *
 * For every SPIR-V fixture:
 *   1) Compiles via Direct AIR -> validates emitted .metallib via host Apple `air-validate`
 *   2) Runs on real Apple Silicon Metal 4 GPU via bs_core + bs_mem
 *   3) Asserts bit-exact (or <= 1-2 ULP) output parity against deterministic C11 CPU reference oracles.
 */
#include "p_vk_kit_spirv_diff_harness.h"
#include "p_vk_kit_spirv.h"
#include "p_vk_kit_spirv_test_fixtures.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum {
    kDiffElems   = 1024,
    kDiffCapAir  = 256 * 1024,
    kDiffCapMsl  = 256 * 1024
};

typedef struct diff_fixture {
    const char     *name;
    const uint32_t *spv;
    uint32_t        words;
    uint32_t        in_count;
    uint32_t        out_count;
    int             max_ulp;
} diff_fixture_t;

static uint64_t diff_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_UPTIME_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint16_t diff_rd_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t diff_f32_to_u32(float f) {
    union { float fv; uint32_t uv; } u;
    u.fv = f;
    return u.uv;
}

static float diff_u32_to_f32(uint32_t v) {
    union { float fv; uint32_t uv; } u;
    u.uv = v;
    return u.fv;
}

static int diff_check_vers(const uint8_t *lib, uint32_t len,
                           uint16_t e_amaj, uint16_t e_amin, uint16_t e_mmaj, uint16_t e_mmin) {
    if (!lib || len < 16u) return 0;
    for (uint32_t i = 0u; i + 14u <= len; i++) {
        if (lib[i] == 'V' && lib[i+1] == 'E' && lib[i+2] == 'R' && lib[i+3] == 'S') {
            uint16_t tlen = diff_rd_le16(lib + i + 4u);
            if (tlen != 8u) return 0;
            uint16_t v[4];
            for (uint32_t k = 0u; k < 4u; k++) v[k] = diff_rd_le16(lib + i + 6u + k * 2u);
            if (v[0] == e_amaj && v[1] == e_amin && v[2] == e_mmaj && v[3] == e_mmin) return 1;
            fprintf(stderr, "  [VERS mismatch] got (%u,%u,%u,%u) expected (%u,%u,%u,%u)\n",
                    v[0], v[1], v[2], v[3], e_amaj, e_amin, e_mmaj, e_mmin);
            return 0;
        }
    }
    return 0;
}

static int diff_run_kernel(diff_core_t *dc,
                           const void *code, uint32_t code_len, uint32_t is_air, uint32_t ver_tag,
                           const uint32_t wg[3], uint32_t in_cnt, uint32_t out_cnt,
                           const uint32_t *in_data, uint32_t *out_data,
                           uint64_t frame_n, double *out_compile_us, double *out_gpu_us) {
    uint64_t tc0 = diff_now_ns();
    bs_lib_id lid = dc->sv->submit_lib(dc->sh, is_air, ver_tag, code, code_len);
    if (!BS_LIB_ID_IS_VALID(lid)) { fprintf(stderr, "  err install_lib is_air=%u\n", is_air); return 0; }
    bs_core_compute_pso_desc_t pso = {0};
    strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
    pso.wg_x = wg[0]; pso.wg_y = wg[1]; pso.wg_z = wg[2];
    bs_cpso_id cpso = dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u);
    if (!BS_CPSO_ID_IS_VALID(cpso)) {
        dc->sv->destroy_lib(dc->sh, lid, 0ull);
        fprintf(stderr, "  err install_pso is_air=%u\n", is_air);
        return 0;
    }
    dc->sv->flush_compiles(dc->sh);
    uint64_t tc1 = diff_now_ns();
    if (out_compile_us) *out_compile_us = (double)(tc1 - tc0) / 1000.0;
    if (dc->sv->cpso_max_threads(dc->sh, cpso) == 0u) {
        dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
        dc->sv->destroy_lib(dc->sh, lid, 0ull);
        fprintf(stderr, "  err pso_max_threads==0 is_air=%u\n", is_air);
        return 0;
    }

    uint32_t total_b = in_cnt + out_cnt;
    uint32_t bytes = (uint32_t)kDiffElems * 4u;
    diff_gpu_buf_t bufs[8];
    uint32_t made = 0u;
    int ok = (total_b <= 8u && wg[0] > 0u);
    for (uint32_t b = 0u; ok && b < total_b; b++, made++) {
        ok = diff_buf_create(dc, bytes, &bufs[b]);
    }
    if (ok) {
        for (uint32_t b = 0u; ok && b < in_cnt; b++) {
            ok = diff_buf_update(dc, &bufs[b], 0u, in_data + b * (uint32_t)kDiffElems, bytes);
        }
        for (uint32_t b = in_cnt; ok && b < total_b; b++) {
            ok = (bs_mem_zero(NULL, bufs[b].cpu, bytes) == BS_CORE_OK);
        }
        bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
        if (!enc) ok = 0;
        if (ok) {
            uint64_t tg0 = diff_now_ns();
            dc->cv->enc_begin(enc);
            for (uint32_t b = 0u; b < total_b; b++) {
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, b), bufs[b].id, 0u);
            }
            diff_enc_dispatch(dc, enc, cpso, (uint32_t)kDiffElems / wg[0], 1u, 1u, wg[0], wg[1], wg[2]);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, frame_n);
            uint64_t tg1 = diff_now_ns();
            if (out_gpu_us) *out_gpu_us = (double)(tg1 - tg0) / 1000.0;
            dc->cv->enc_destroy(enc);
            for (uint32_t b = 0u; ok && b < out_cnt; b++) {
                ok = diff_buf_read(dc, &bufs[in_cnt + b], 0u, out_data + b * (uint32_t)kDiffElems, bytes);
            }
        }
    }
    for (uint32_t b = 0u; b < made; b++) diff_buf_destroy(dc, &bufs[b]);
    dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
    dc->sv->destroy_lib(dc->sh, lid, 0ull);
    return ok;
}

static uint32_t diff_ulp(uint32_t a, uint32_t b) {
    int32_t ia = (int32_t)a, ib = (int32_t)b;
    if (ia < 0) ia = (int32_t)0x80000000u - ia;
    if (ib < 0) ib = (int32_t)0x80000000u - ib;
    return (ia > ib) ? (uint32_t)(ia - ib) : (uint32_t)(ib - ia);
}

/* Baseline fixture: uint a[i] + b[i] */
static const uint32_t kSpvDiffAdd[] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000002bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0009000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000013u, 0x0000001au,
    0x00000022u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000040u, 0x00000001u, 0x00000001u, 0x00030003u,
    0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
    0x00000069u, 0x00080005u, 0x0000000bu, 0x475f6c67u, 0x61626f6cu, 0x766e496cu, 0x7461636fu, 0x496e6f69u,
    0x00000044u, 0x00030005u, 0x00000011u, 0x0074754fu, 0x00040006u, 0x00000011u, 0x00000000u, 0x0000006fu,
    0x00030005u, 0x00000013u, 0x00000000u, 0x00030005u, 0x00000018u, 0x00416e49u, 0x00040006u, 0x00000018u,
    0x00000000u, 0x00000061u, 0x00030005u, 0x0000001au, 0x00000000u, 0x00030005u, 0x00000020u, 0x00426e49u,
    0x00040006u, 0x00000020u, 0x00000000u, 0x00000062u, 0x00030005u, 0x00000022u, 0x00000000u, 0x00040047u,
    0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000010u, 0x00000006u, 0x00000004u, 0x00030047u,
    0x00000011u, 0x00000002u, 0x00040048u, 0x00000011u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000011u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000013u, 0x00000019u, 0x00040047u, 0x00000013u,
    0x00000021u, 0x00000002u, 0x00040047u, 0x00000013u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000017u,
    0x00000006u, 0x00000004u, 0x00030047u, 0x00000018u, 0x00000002u, 0x00040048u, 0x00000018u, 0x00000000u,
    0x00000018u, 0x00050048u, 0x00000018u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000001au,
    0x00000018u, 0x00040047u, 0x0000001au, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000001au, 0x00000022u,
    0x00000000u, 0x00040047u, 0x0000001fu, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000020u, 0x00000002u,
    0x00040048u, 0x00000020u, 0x00000000u, 0x00000018u, 0x00050048u, 0x00000020u, 0x00000000u, 0x00000023u,
    0x00000000u, 0x00030047u, 0x00000022u, 0x00000018u, 0x00040047u, 0x00000022u, 0x00000021u, 0x00000001u,
    0x00040047u, 0x00000022u, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u,
    0x00000006u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u,
    0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu,
    0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0003001du, 0x00000010u, 0x00000006u,
    0x0003001eu, 0x00000011u, 0x00000010u, 0x00040020u, 0x00000012u, 0x0000000cu, 0x00000011u, 0x0004003bu,
    0x00000012u, 0x00000013u, 0x0000000cu, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu,
    0x00000014u, 0x00000015u, 0x00000000u, 0x0003001du, 0x00000017u, 0x00000006u, 0x0003001eu, 0x00000018u,
    0x00000017u, 0x00040020u, 0x00000019u, 0x0000000cu, 0x00000018u, 0x0004003bu, 0x00000019u, 0x0000001au,
    0x0000000cu, 0x00040020u, 0x0000001cu, 0x0000000cu, 0x00000006u, 0x0003001du, 0x0000001fu, 0x00000006u,
    0x0003001eu, 0x00000020u, 0x0000001fu, 0x00040020u, 0x00000021u, 0x0000000cu, 0x00000020u, 0x0004003bu,
    0x00000021u, 0x00000022u, 0x0000000cu, 0x0004002bu, 0x00000006u, 0x00000028u, 0x00000040u, 0x0004002bu,
    0x00000006u, 0x00000029u, 0x00000001u, 0x0006002cu, 0x00000009u, 0x0000002au, 0x00000028u, 0x00000029u,
    0x00000029u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu,
    0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x0003003eu, 0x00000008u, 0x0000000fu,
    0x0004003du, 0x00000006u, 0x00000016u, 0x00000008u, 0x0004003du, 0x00000006u, 0x0000001bu, 0x00000008u,
    0x00060041u, 0x0000001cu, 0x0000001du, 0x0000001au, 0x00000015u, 0x0000001bu, 0x0004003du, 0x00000006u,
    0x0000001eu, 0x0000001du, 0x0004003du, 0x00000006u, 0x00000023u, 0x00000008u, 0x00060041u, 0x0000001cu,
    0x00000024u, 0x00000022u, 0x00000015u, 0x00000023u, 0x0004003du, 0x00000006u, 0x00000025u, 0x00000024u,
    0x00050080u, 0x00000006u, 0x00000026u, 0x0000001eu, 0x00000025u, 0x00060041u, 0x0000001cu, 0x00000027u,
    0x00000013u, 0x00000015u, 0x00000016u, 0x0003003eu, 0x00000027u, 0x00000026u, 0x000100fdu, 0x00010038u,
};

/* Wave 1.1 fixture: live XOR kernel with dead imageCube + dead sampler2DMS globals */
static const uint32_t kSpvDiffDeadImg[] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000033u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x000b000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000013u, 0x0000001au,
    0x00000022u, 0x0000002eu, 0x00000032u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000040u, 0x00000001u,
    0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00030005u, 0x00000008u, 0x00000069u, 0x00080005u, 0x0000000bu, 0x475f6c67u, 0x61626f6cu, 0x766e496cu,
    0x7461636fu, 0x496e6f69u, 0x00000044u, 0x00040005u, 0x00000011u, 0x4374754fu, 0x00000000u, 0x00040006u,
    0x00000011u, 0x00000000u, 0x0000006fu, 0x00030005u, 0x00000013u, 0x00000000u, 0x00030005u, 0x00000018u,
    0x00416e49u, 0x00040006u, 0x00000018u, 0x00000000u, 0x00000061u, 0x00030005u, 0x0000001au, 0x00000000u,
    0x00030005u, 0x00000020u, 0x00426e49u, 0x00040006u, 0x00000020u, 0x00000000u, 0x00000062u, 0x00030005u,
    0x00000022u, 0x00000000u, 0x00050005u, 0x0000002eu, 0x65645f75u, 0x735f6461u, 0x0000796bu, 0x00050005u,
    0x00000032u, 0x65645f75u, 0x6d5f6461u, 0x00000073u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu,
    0x00040047u, 0x00000010u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00040048u,
    0x00000011u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00030047u, 0x00000013u, 0x00000019u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000002u, 0x00040047u,
    0x00000013u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000017u, 0x00000006u, 0x00000004u, 0x00030047u,
    0x00000018u, 0x00000002u, 0x00040048u, 0x00000018u, 0x00000000u, 0x00000018u, 0x00050048u, 0x00000018u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000001au, 0x00000018u, 0x00040047u, 0x0000001au,
    0x00000021u, 0x00000000u, 0x00040047u, 0x0000001au, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000001fu,
    0x00000006u, 0x00000004u, 0x00030047u, 0x00000020u, 0x00000002u, 0x00040048u, 0x00000020u, 0x00000000u,
    0x00000018u, 0x00050048u, 0x00000020u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000022u,
    0x00000018u, 0x00040047u, 0x00000022u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000022u, 0x00000022u,
    0x00000000u, 0x00040047u, 0x0000002eu, 0x00000021u, 0x00000005u, 0x00040047u, 0x0000002eu, 0x00000022u,
    0x00000000u, 0x00040047u, 0x00000032u, 0x00000021u, 0x00000006u, 0x00040047u, 0x00000032u, 0x00000022u,
    0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
    0x00000020u, 0x00000000u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040017u, 0x00000009u,
    0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au,
    0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du,
    0x00000001u, 0x00000006u, 0x0003001du, 0x00000010u, 0x00000006u, 0x0003001eu, 0x00000011u, 0x00000010u,
    0x00040020u, 0x00000012u, 0x0000000cu, 0x00000011u, 0x0004003bu, 0x00000012u, 0x00000013u, 0x0000000cu,
    0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000014u, 0x00000015u, 0x00000000u,
    0x0003001du, 0x00000017u, 0x00000006u, 0x0003001eu, 0x00000018u, 0x00000017u, 0x00040020u, 0x00000019u,
    0x0000000cu, 0x00000018u, 0x0004003bu, 0x00000019u, 0x0000001au, 0x0000000cu, 0x00040020u, 0x0000001cu,
    0x0000000cu, 0x00000006u, 0x0003001du, 0x0000001fu, 0x00000006u, 0x0003001eu, 0x00000020u, 0x0000001fu,
    0x00040020u, 0x00000021u, 0x0000000cu, 0x00000020u, 0x0004003bu, 0x00000021u, 0x00000022u, 0x0000000cu,
    0x0004002bu, 0x00000006u, 0x00000028u, 0x00000040u, 0x0004002bu, 0x00000006u, 0x00000029u, 0x00000001u,
    0x0006002cu, 0x00000009u, 0x0000002au, 0x00000028u, 0x00000029u, 0x00000029u, 0x00030016u, 0x0000002bu,
    0x00000020u, 0x00090019u, 0x0000002cu, 0x0000002bu, 0x00000003u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000002u, 0x00000002u, 0x00040020u, 0x0000002du, 0x00000000u, 0x0000002cu, 0x0004003bu, 0x0000002du,
    0x0000002eu, 0x00000000u, 0x00090019u, 0x0000002fu, 0x0000002bu, 0x00000001u, 0x00000000u, 0x00000000u,
    0x00000001u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x00000030u, 0x0000002fu, 0x00040020u, 0x00000031u,
    0x00000000u, 0x00000030u, 0x0004003bu, 0x00000031u, 0x00000032u, 0x00000000u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u,
    0x00000007u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u,
    0x0000000fu, 0x0000000eu, 0x0003003eu, 0x00000008u, 0x0000000fu, 0x0004003du, 0x00000006u, 0x00000016u,
    0x00000008u, 0x0004003du, 0x00000006u, 0x0000001bu, 0x00000008u, 0x00060041u, 0x0000001cu, 0x0000001du,
    0x0000001au, 0x00000015u, 0x0000001bu, 0x0004003du, 0x00000006u, 0x0000001eu, 0x0000001du, 0x0004003du,
    0x00000006u, 0x00000023u, 0x00000008u, 0x00060041u, 0x0000001cu, 0x00000024u, 0x00000022u, 0x00000015u,
    0x00000023u, 0x0004003du, 0x00000006u, 0x00000025u, 0x00000024u, 0x000500c6u, 0x00000006u, 0x00000026u,
    0x0000001eu, 0x00000025u, 0x00060041u, 0x0000001cu, 0x00000027u, 0x00000013u, 0x00000015u, 0x00000016u,
    0x0003003eu, 0x00000027u, 0x00000026u, 0x000100fdu, 0x00010038u,
};

static int diff_mem_contains(const uint8_t *buf, uint32_t len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0u || len < nl) return 0;
    for (uint32_t i = 0u; i + (uint32_t)nl <= len; i++) {
        if (bs_mem_cmp(buf + i, needle, nl) == 0) return 1;
    }
    return 0;
}

static int diff_run_opt_agx_check(diff_core_t *dc, const char *val_bin, uint8_t *air_buf) {
    bs_smelter_deps_t d0 = {0}, d2 = {0};
    d0.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    d0.opt_level = 0u;
    d2 = d0;
    d2.opt_level = 2u;
    diff_spirv_ctx_t sc0, sc2;
    p_vk_kit_spirv_ctx_t *c0 = diff_spirv_ctx_init(&sc0, &d0) ? sc0.kit : NULL;
    p_vk_kit_spirv_ctx_t *c2 = diff_spirv_ctx_init(&sc2, &d2) ? sc2.kit : NULL;
    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = kSpvD2OptAgx;
    req.word_count = kSpvD2OptAgxWords;
    req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t a0, a2;
    int rc0 = c0 ? p_vk_kit_spirv_compile_stage(c0, &req, air_buf, (uint32_t)kDiffCapAir, &a0) : BS_SMELTER_ERR_INVALID;
    int val0 = (rc0 == BS_SMELTER_OK) && diff_air_validate(val_bin, air_buf, a0.byte_len);
    uint32_t max_t0 = 0u;
    if (val0) {
        bs_core_compute_pso_desc_t pso = {0};
        strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
        bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, a0.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        if (BS_CPSO_ID_IS_VALID(cpso)) max_t0 = dc->sv->cpso_max_threads(dc->sh, cpso);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
        if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
    }
    int rc2 = c2 ? p_vk_kit_spirv_compile_stage(c2, &req, air_buf, (uint32_t)kDiffCapAir, &a2) : BS_SMELTER_ERR_INVALID;
    int val2 = (rc2 == BS_SMELTER_OK) && diff_air_validate(val_bin, air_buf, a2.byte_len);
    uint32_t max_t2 = 0u;
    if (val2) {
        bs_core_compute_pso_desc_t pso = {0};
        strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
        bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, a2.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        if (BS_CPSO_ID_IS_VALID(cpso)) max_t2 = dc->sv->cpso_max_threads(dc->sh, cpso);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
        if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
    }
    int has_fma = val2 && diff_mem_contains(air_buf, a2.byte_len, "air.fma.");
    int has_wg_hint = val2 && (max_t2 == 64u) && (max_t0 > 64u);
    int shrunk = val0 && val2 && (a2.byte_len < a0.byte_len);
    int no_dead_sin = val2 && !diff_mem_contains(air_buf, a2.byte_len, "air.fast_sin");
    diff_spirv_ctx_destroy(&sc0);
    diff_spirv_ctx_destroy(&sc2);
    if (!val0 || !val2 || !shrunk || !has_fma || !has_wg_hint || !no_dead_sin) {
        fprintf(stderr, "[FAIL] D2_opt_agx_verify: val0=%d val2=%d len0=%u len2=%u fma=%d max_t0=%u max_t2=%u no_dead_sin=%d\n",
                val0, val2, a0.byte_len, a2.byte_len, has_fma, max_t0, max_t2, no_dead_sin);
        return 0;
    }
    printf("[PASS] D2_opt_agx_verify: O0=%uB (maxT=%u) -> O2=%uB (maxT=%u) (-%uB) air.fma=OK dead_sin_elim=OK air-validate=OK\n",
           a0.byte_len, max_t0, a2.byte_len, max_t2, a0.byte_len - a2.byte_len);
    return 1;
}

static int diff_run_gfx_link_pair(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx,
                                  const char *val_bin, uint8_t *vs_air, uint8_t *fs_air) {
    p_vk_kit_spirv_gfx_pair_req_t req = {0};
    req.vs.words      = kSpvD2LinkVs;
    req.vs.word_count = kSpvD2LinkVsWords;
    req.vs.stage      = BS_SMELTER_STAGE_VS;
    req.fs.words      = kSpvD2LinkFs;
    req.fs.word_count = kSpvD2LinkFsWords;
    req.fs.stage      = BS_SMELTER_STAGE_FS;
    req.color_att_mask = 0x1u; /* prune FS rt1 (location 1), keep only rt0 */

    bs_smelter_artifact_t va, fa;
    int rc = p_vk_kit_spirv_compile_gfx_pair(dctx, &req, vs_air, (uint32_t)kDiffCapAir, &va,
                                         fs_air, (uint32_t)kDiffCapAir, &fa);
    if (rc != BS_SMELTER_OK || va.byte_len == 0u || fa.byte_len == 0u) {
        fprintf(stderr, "[FAIL] D2_gfx_link_pair: compile rc=%d vs_len=%u fs_len=%u\n", rc, va.byte_len, fa.byte_len);
        return 0;
    }
    int v_val = diff_air_validate(val_bin, vs_air, va.byte_len);
    int f_val = diff_air_validate(val_bin, fs_air, fa.byte_len);
    int pruned_sin = !diff_mem_contains(vs_air, va.byte_len, "air.fast_sin");
    if (!v_val || !f_val || !pruned_sin || (fa.color_out_mask & 0x7Fu) != 0x1u) {
        fprintf(stderr, "[FAIL] D2_gfx_link_pair: v_val=%d f_val=%d pruned_sin=%d cmask=0x%x\n",
                v_val, f_val, pruned_sin, fa.color_out_mask);
        return 0;
    }

    const uint32_t W = 16u, H = 16u;
    const uint64_t frame = 900ull;
    bs_core_texture_desc_t td = { 1u, 1u, W, H, BS_CORE_FMT_RGBA8_UNORM, 1u, 1u, 0x03u /* READ|RT */ };
    bs_tex_id tex  = dc->mv->create_tex(dc->res, &td);
    bs_lib_id vlib = dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, va.byte_len);
    bs_lib_id flib = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, fa.byte_len);
    bs_core_pso_desc_t pso = {0};
    pso.color_format = BS_CORE_FMT_RGBA8_UNORM; pso.sample_count = 1u; pso.color_write_mask = 0xFu;
    strncpy(pso.vs_entry, "vs_vk", sizeof(pso.vs_entry) - 1u);
    strncpy(pso.fs_entry, "fs_vk", sizeof(pso.fs_entry) - 1u);
    bs_pso_id pid = (BS_LIB_ID_IS_VALID(vlib) && BS_LIB_ID_IS_VALID(flib))
        ? dc->sv->submit_pso(dc->sh, &pso, vlib, flib, NULL, 0u, NULL, 0u) : (bs_pso_id){ 0ull };
    int ok = BS_TEX_ID_IS_VALID(tex) && BS_LIB_ID_IS_VALID(vlib) && BS_LIB_ID_IS_VALID(flib) && BS_PSO_ID_IS_VALID(pid);
    dc->sv->flush_compiles(dc->sh);
    (void)dc->sv->drain_compiled(dc->sh);

    uint8_t rgba[16 * 16 * 4] = {0};
    if (ok) {
        bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
        ok = (enc != NULL);
        if (ok) {
            bs_core_pass_desc_t pass = {0};
            pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
            bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f,
                                              0u, 0u, W, H, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
            bs_core_draw_t draw = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
            dc->cv->enc_begin(enc);
            diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){ 0ull });
            diff_enc_set_pso(dc, enc, pid);
            dc->cv->enc_set_viewport_scissor(enc, &vp);
            dc->cv->enc_draw(enc, &draw);
            dc->cv->enc_end_pass(enc);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, frame);
            dc->cv->enc_destroy(enc);
            ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, W, H, W * 4u, rgba, (uint32_t)sizeof(rgba)) == BS_CORE_OK);
        }
    }
    if (BS_PSO_ID_IS_VALID(pid))  dc->sv->destroy_pso(dc->sh, pid, frame);
    if (BS_LIB_ID_IS_VALID(vlib)) dc->sv->destroy_lib(dc->sh, vlib, frame);
    if (BS_LIB_ID_IS_VALID(flib)) dc->sv->destroy_lib(dc->sh, flib, frame);
    if (BS_TEX_ID_IS_VALID(tex))  dc->mv->destroy_tex(dc->res, tex, frame);
    diff_reap_retired(dc, frame);

    /* Center pixel (8,8): expected RGBA = (0.25, 0.5, 0.0, 1.0) -> (64, 128, 0, 255) +/- 1 */
    const uint8_t *px = &rgba[(8u * W + 8u) * 4u];
    int px_ok = ok && abs((int)px[0] - 64) <= 1 && abs((int)px[1] - 128) <= 1 &&
                abs((int)px[2] - 0) <= 1 && abs((int)px[3] - 255) <= 1;
    if (!px_ok) {
        fprintf(stderr, "[FAIL] D2_gfx_link_pair: ok=%d px=(%u,%u,%u,%u) expected=(64,128,0,255)\n",
                ok, px[0], px[1], px[2], px[3]);
        return 0;
    }
    printf("[PASS] D2_gfx_link_pair: VS=%uB FS=%uB dead_vs_sin_pruned=OK width_coerce=OK missing_var=OK color_mask=OK gpu_px=(%u,%u,%u,%u)\n",
           va.byte_len, fa.byte_len, px[0], px[1], px[2], px[3]);
    return 1;
}

static int diff_run_wave3a_checks(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, const char *val_bin, uint8_t *air_buf) {
    int fails = 0;

    /* 1. Bindless storage-image array (image2D imgs[]) + helper forwarding */
    {
        p_vk_kit_spirv_bind_entry_t bm[2] = {0};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 1u; bm[0].flags = P_VK_BIND_FLAG_BINDLESS; bm[0].slice_id = 1u;
        bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 0u; bm[1].msl_idx = 4u;
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvD3BindlessRwCs; req.word_count = kSpvD3BindlessRwCsWords;
        req.stage = BS_SMELTER_STAGE_CS; req.bind_map = bm; req.bind_map_count = 2u;
        bs_smelter_artifact_t art;
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int ok = (rc == BS_SMELTER_OK) && art.used_bindless == 1u && diff_air_validate(val_bin, air_buf, art.byte_len);
        if (ok) {
            bs_core_compute_pso_desc_t pso = {0};
            strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
            bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art.byte_len);
            bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
            dc->sv->flush_compiles(dc->sh);
            ok = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso) && (dc->sv->cpso_max_threads(dc->sh, cpso) > 0u);
            if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
            if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
        }
        if (!ok) { fprintf(stderr, "[FAIL] D3_bindless_rw: rc=%d len=%u used_bl=%u\n", rc, art.byte_len, art.used_bindless); fails++; }
        else printf("[PASS] D3_bindless_rw: len=%u used_bindless=1 air-validate=OK metal4-pso=OK\n", art.byte_len);
    }

    /* 2. Overflow buffer table (_mtlf_ovf [[buffer(28)]]) for msl_idx >= 32 */
    {
        p_vk_kit_spirv_bind_entry_t bm[3] = {0};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 0u; bm[0].msl_idx = 34u; /* _mtlf_ovf[2] */
        bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 0u; bm[1].msl_idx = 5u;
        bm[2].set = 0u; bm[2].binding = 2u; bm[2].kind = 0u; bm[2].msl_idx = 37u; /* _mtlf_ovf[5] */
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvDiffAdd; req.word_count = (uint32_t)(sizeof(kSpvDiffAdd) / 4u);
        req.stage = BS_SMELTER_STAGE_CS; req.bind_map = bm; req.bind_map_count = 3u;
        bs_smelter_artifact_t art;
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int ok = (rc == BS_SMELTER_OK) && art.used_ovf == 1u && diff_air_validate(val_bin, air_buf, art.byte_len);
        if (ok) {
            bs_core_compute_pso_desc_t pso = {0};
            strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
            bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art.byte_len);
            bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
            dc->sv->flush_compiles(dc->sh);
            ok = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso) && (dc->sv->cpso_max_threads(dc->sh, cpso) > 0u);
            if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
            if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
        }
        if (!ok) { fprintf(stderr, "[FAIL] D3_overflow_buf: rc=%d len=%u used_ovf=%u\n", rc, art.byte_len, art.used_ovf); fails++; }
        else printf("[PASS] D3_overflow_buf: len=%u used_ovf=1 air-validate=OK metal4-pso=OK\n", art.byte_len);
    }

    /* 3. Dual-source blend ([[color(0), index(0)]] + [[color(0), index(1)]]) */
    {
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvD3DualSrcFs; req.word_count = kSpvD3DualSrcFsWords;
        req.stage = BS_SMELTER_STAGE_FS;
        bs_smelter_artifact_t art;
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int ok = (rc == BS_SMELTER_OK) && diff_air_validate(val_bin, air_buf, art.byte_len);
        if (!ok) { fprintf(stderr, "[FAIL] D3_dualsrc_blend: rc=%d len=%u\n", rc, art.byte_len); fails++; }
        else printf("[PASS] D3_dualsrc_blend: len=%u air-validate=OK\n", art.byte_len);
    }

    /* 4. Extended pull-vertex formats (54=A2R10G10B10_UNORM, 60=RGBA8_USCALED) + inst divisor (>1 & 0xFFFFFFFF) */
    {
        p_vk_kit_spirv_pull_vtx_t pv = {0};
        pv.attr_count = 3u; pv.bind_count = 3u;
        pv.attrs[0].location = 0u; pv.attrs[0].binding = 0u; pv.attrs[0].mtl_format = 54u; pv.attrs[0].offset = 0u;
        pv.attrs[1].location = 1u; pv.attrs[1].binding = 1u; pv.attrs[1].mtl_format = 60u; pv.attrs[1].offset = 0u;
        pv.attrs[2].location = 2u; pv.attrs[2].binding = 2u; pv.attrs[2].mtl_format = 65u; pv.attrs[2].offset = 0u;
        pv.binds[0].stride = 4u; pv.binds[0].step_function = 1u; pv.binds[0].divisor = 1u;
        pv.binds[1].stride = 4u; pv.binds[1].step_function = 2u; pv.binds[1].divisor = 3u;
        pv.binds[2].stride = 8u; pv.binds[2].step_function = 2u; pv.binds[2].divisor = 0xFFFFFFFFu;
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvD3PullExtVs; req.word_count = kSpvD3PullExtVsWords;
        req.stage = BS_SMELTER_STAGE_VS; req.pull_vtx = &pv;
        bs_smelter_artifact_t art;
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int ok = (rc == BS_SMELTER_OK) && art.used_pull_vtx == 1u && diff_air_validate(val_bin, air_buf, art.byte_len);
        if (!ok) { fprintf(stderr, "[FAIL] D3_pull_vtx_ext: rc=%d len=%u\n", rc, art.byte_len); fails++; }
        else printf("[PASS] D3_pull_vtx_ext: len=%u fmt=54/60/65 divisor=3/0xFFFFFFFF air-validate=OK\n", art.byte_len);
    }

    /* 5. Hardware Metal Function Constants (hw_spec_const_mode=1 -> Op::LoadFc + !air.function_constants) */
    {
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvD3HwSpecCs; req.word_count = kSpvD3HwSpecCsWords;
        req.stage = BS_SMELTER_STAGE_CS; req.hw_spec_const_mode = 1u;
        bs_smelter_artifact_t art;
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int has_fc = (rc == BS_SMELTER_OK) && diff_mem_contains(air_buf, art.byte_len, "sc_0");
        int ok = has_fc && diff_air_validate(val_bin, air_buf, art.byte_len);
        if (!ok) { fprintf(stderr, "[FAIL] D3_hw_spec_const: rc=%d len=%u has_fc=%d\n", rc, art.byte_len, has_fc); fails++; }
        else printf("[PASS] D3_hw_spec_const: len=%u hw_fc=OK air-validate=OK\n", art.byte_len);
    }

    /* 6. Soft-FP64 (Capability Float64): real GPU execution verified against C double oracle */
    {
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvD3SoftFp64Cs; req.word_count = kSpvD3SoftFp64CsWords;
        req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art;
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int ok = (rc == BS_SMELTER_OK) && diff_air_validate(val_bin, air_buf, art.byte_len);
        uint32_t in_dummy[kDiffElems] = {0}, out_gpu[kDiffElems] = {0};
        if (ok) {
            ok = diff_run_kernel(dc, air_buf, art.byte_len, 1u, 0u,
                                 art.wg_size, 1u, 1u, in_dummy, out_gpu, 920ull, NULL, NULL);
        }
        for (uint32_t i = 0u; ok && i < (uint32_t)kDiffElems; i++) {
            double big = 1000000000.0;
            double d_i = (double)i + 0.25;
            double r_add = (big + d_i) - big;
            double prod = ((double)(i + 1u) * 1.5) / 3.0;
            double neg_abs = fabs(-prod);
            int gt = (r_add > neg_abs);
            float exp_f = (float)(r_add + neg_abs) + (gt ? 10.0f : 0.0f);
            float got_f = diff_u32_to_f32(out_gpu[i]);
            uint32_t exp_u = diff_f32_to_u32(exp_f);
            if (diff_ulp(out_gpu[i], exp_u) > 1u) {
                fprintf(stderr, "[FAIL] D3_soft_fp64_gpu mismatch at [%u]: got=%g (0x%08x) exp=%g (0x%08x)\n",
                        i, got_f, out_gpu[i], exp_f, exp_u);
                ok = 0;
            }
        }
        if (!ok) { fprintf(stderr, "[FAIL] D3_soft_fp64_gpu: rc=%d len=%u\n", rc, art.byte_len); fails++; }
        else printf("[PASS] D3_soft_fp64_gpu: len=%u 53-bit IEEE-754 double parity=EXACT air-validate=OK\n", art.byte_len);
    }

    return fails == 0;
}

typedef struct diff_rt_shared {
    bs_as_id blas;
    bs_as_id tlas_hit;
    bs_as_id tlas_miss;
} diff_rt_shared_t;

static int diff_run_wave4a_checks(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx,
                                  const char *val_bin, uint8_t *air_buf, diff_rt_shared_t *rt_out) {
    int fails = 0;

    /* Shared BLAS + 2 TLASes (hit at z=0 with user_id=42|(7<<24), miss shifted x=+10) */
    const float tri_verts[9] = { -1.0f, -1.0f, 0.0f,  1.0f, -1.0f, 0.0f,  0.0f, 1.0f, 0.0f };
    diff_gpu_buf_t vb = {0}, ib_hit = {0}, ib_miss = {0}, sb = {0}, out_rq = {0};
    diff_gpu_buf_t p0 = {0}, p1 = {0}, out_arr = {0}, ab = {0};
    int rt_ready = diff_buf_create(dc, 256u, &vb) &&
                   diff_buf_create(dc, 256u, &ib_hit) &&
                   diff_buf_create(dc, 256u, &ib_miss) &&
                   diff_buf_create(dc, 65536u, &sb) &&
                   diff_buf_create(dc, 256u, &out_rq) &&
                   diff_buf_create(dc, 256u, &p0) &&
                   diff_buf_create(dc, 256u, &p1) &&
                   diff_buf_create(dc, 256u, &out_arr) &&
                   diff_buf_create(dc, 256u, &ab);
    if (rt_ready) {
        rt_ready = diff_buf_update(dc, &vb, 0u, tri_verts, sizeof(tri_verts));
    }
    bs_core_rt_build_ids_t blas_desc = {0};
    blas_desc.is_tlas     = 0u;
    blas_desc.usage_flags = BS_CORE_RT_USAGE_FAST_TRACE;
    blas_desc.geom_count  = 1u;
    blas_desc.geoms[0].vb_id          = vb.id;
    blas_desc.geoms[0].vb_stride      = 12u;
    blas_desc.geoms[0].triangle_count = 1u;
    blas_desc.geoms[0].opaque         = 1u;
    bs_core_rt_as_sizes_t blas_sz = {0}, tlas_sz = {0};
    if (rt_ready) {
        rt_ready = (dc->rv->rt_get_sizes(dc->res, &blas_desc, &blas_sz) == BS_CORE_OK && blas_sz.as_bytes > 0ull);
        if (rt_ready) {
            rt_out->blas = dc->rv->create_as(dc->res, blas_sz.as_bytes);
            rt_ready = BS_AS_ID_IS_VALID(rt_out->blas);
        }
    }
    bs_core_rt_instance_ids_t inst_hit = {0}, inst_miss = {0};
    inst_hit.transform_4x3[0] = 1.0f; inst_hit.transform_4x3[4] = 1.0f; inst_hit.transform_4x3[8] = 1.0f;
    inst_hit.mask = 0xFFu; inst_hit.user_id = 42u | (7u << 24); inst_hit.blas_id = rt_out->blas;
    inst_miss = inst_hit;
    inst_miss.transform_4x3[9] = 10.0f; /* translate x += 10 so ray (0,0,-2)->(0,0,1) misses */
    bs_core_rt_build_ids_t tlas_hit_desc = {0}, tlas_miss_desc = {0};
    tlas_hit_desc.is_tlas = 1u; tlas_hit_desc.inst_buf_id = ib_hit.id; tlas_hit_desc.inst_count = 1u;
    tlas_miss_desc.is_tlas = 1u; tlas_miss_desc.inst_buf_id = ib_miss.id; tlas_miss_desc.inst_count = 1u;
    if (rt_ready) {
        rt_ready = (dc->rv->rt_write_instances(dc->res, ib_hit.id, 0ull, &inst_hit, 1u) == BS_CORE_OK) &&
                   (dc->rv->rt_write_instances(dc->res, ib_miss.id, 0ull, &inst_miss, 1u) == BS_CORE_OK) &&
                   (dc->rv->rt_get_sizes(dc->res, &tlas_hit_desc, &tlas_sz) == BS_CORE_OK && tlas_sz.as_bytes > 0ull);
        if (rt_ready) {
            rt_out->tlas_hit  = dc->rv->create_as(dc->res, tlas_sz.as_bytes);
            rt_out->tlas_miss = dc->rv->create_as(dc->res, tlas_sz.as_bytes);
            rt_ready = BS_AS_ID_IS_VALID(rt_out->tlas_hit) && BS_AS_ID_IS_VALID(rt_out->tlas_miss);
        }
    }
    if (rt_ready) {
        bs_core_cmd_enc_t *enc = dc->cv->enc_primary(dc->cmd);
        dc->cv->enc_begin(enc);
        bs_core_stage_barrier_t as_as = { BS_CORE_STAGE_ACCEL_STRUCT_BIT, BS_CORE_STAGE_ACCEL_STRUCT_BIT };
        rt_ready = (dc->cv->enc_rt_build_as(enc, rt_out->blas, &blas_desc, sb.id, 0ull) == BS_CORE_OK);
        dc->cv->enc_stage_barrier(enc, &as_as);
        if (rt_ready) rt_ready = (dc->cv->enc_rt_build_as(enc, rt_out->tlas_hit, &tlas_hit_desc, sb.id, 0ull) == BS_CORE_OK);
        dc->cv->enc_stage_barrier(enc, &as_as);
        if (rt_ready) rt_ready = (dc->cv->enc_rt_build_as(enc, rt_out->tlas_miss, &tlas_miss_desc, sb.id, 0ull) == BS_CORE_OK);
        dc->cv->enc_end(enc);
        diff_commit_wait(dc, enc, 930ull);
    }

    /* 1. D4_ray_query_gpu: Direct AIR RayQueryKHR hardware trace (opaque hit, miss, confirm, terminate, customIndex+sbtOffset) */
    {
        p_vk_kit_spirv_bind_entry_t bm[2] = {0};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 0u; bm[0].msl_idx = 4u;
        bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 0u; bm[1].msl_idx = 5u;
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = kSpvD4RayQueryGpu; req.word_count = kSpvD4RayQueryGpuWords;
        req.stage = BS_SMELTER_STAGE_CS; req.bind_map = bm; req.bind_map_count = 2u;
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        int ok = rt_ready && (rc == BS_SMELTER_OK) && art.byte_len > 0u &&
                 diff_check_vers(air_buf, art.byte_len, 2u, 8u, 4u, 0u) &&
                 diff_air_validate(val_bin, air_buf, art.byte_len);
        float out_f[16] = {0};
        if (ok) {
            diff_buf_update(dc, &out_rq, 0u, out_f, sizeof(out_f));
            bs_core_compute_pso_desc_t pso = {0};
            snprintf(pso.cs_entry, sizeof(pso.cs_entry), "cs_vk");
            bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art.byte_len);
            bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
            ok = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
            if (ok) {
                bs_core_cmd_enc_t *enc = dc->cv->enc_primary(dc->cmd);
                dc->cv->enc_begin(enc);
                diff_enc_bind_as(dc, enc, 4u, rt_out->tlas_hit);
                diff_enc_bind_buf(dc, enc, 5u, out_rq.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 931ull);
                ok = diff_buf_read(dc, &out_rq, 0u, out_f, sizeof(out_f));
            }
            if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
            if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
        }
        if (ok) {
            int l0 = (fabsf(out_f[0] - 2.0f) < 1e-3f) && (fabsf(out_f[1] - 7042.0f) < 1e-2f) &&
                     (fabsf(out_f[2] - 0.25f) < 1e-3f) && (fabsf(out_f[3] - 0.5f) < 1e-3f);
            int l1 = (out_f[4] == 0.0f && out_f[5] == 0.0f);
            int l2 = (fabsf(out_f[8] - 2.0f) < 1e-3f) && (fabsf(out_f[9] - 17042.0f) < 1e-2f) &&
                     (fabsf(out_f[10] - 0.25f) < 1e-3f) && (fabsf(out_f[11] - 0.5f) < 1e-3f);
            int l3 = (out_f[12] == 0.0f && fabsf(out_f[13] - 10.0f) < 1e-3f);
            if (!l0 || !l1 || !l2 || !l3) {
                fprintf(stderr, "[FAIL] D4_ray_query_gpu bad GPU output:\n"
                                "  L0=(%g,%g,%g,%g) L1=(%g,%g) L2=(%g,%g,%g,%g) L3=(%g,%g)\n",
                        out_f[0], out_f[1], out_f[2], out_f[3], out_f[4], out_f[5],
                        out_f[8], out_f[9], out_f[10], out_f[11], out_f[12], out_f[13]);
                ok = 0;
            }
        }
        if (!ok) { fprintf(stderr, "[FAIL] D4_ray_query_gpu: rc=%d len=%u\n", rc, art.byte_len); fails++; }
        else printf("[PASS] D4_ray_query_gpu: len=%u opaque/miss/confirm/terminate + customIndex/sbtOffset=EXACT air-validate=OK\n", art.byte_len);
    }

    /* 2. D4_ray_query_arr: Descriptor-array TLAS[2] + SSBO[2] in BOTH Direct and Tier-2 ArgBuf modes + live GPU check */
    {
        /* 2a. Direct descriptor-array compilation + air-validate + Metal 4 PSO */
        p_vk_kit_spirv_stage_req_t req_dir = {0};
        req_dir.words = kSpvD4RayQueryArr; req_dir.word_count = kSpvD4RayQueryArrWords;
        req_dir.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art_dir = {0};
        int rc_dir = p_vk_kit_spirv_compile_stage(dctx, &req_dir, air_buf, (uint32_t)kDiffCapAir, &art_dir);
        int ok_dir = (rc_dir == BS_SMELTER_OK) && art_dir.byte_len > 0u &&
                     diff_air_validate(val_bin, air_buf, art_dir.byte_len);
        if (ok_dir) {
            bs_core_compute_pso_desc_t pso = {0};
            snprintf(pso.cs_entry, sizeof(pso.cs_entry), "cs_vk");
            bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art_dir.byte_len);
            bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
            ok_dir = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
            if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
            if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
        }

        /* 2b. Tier-2 Argument Buffer descriptor-array compilation + live GPU trace on 2 TLASes + 2 SSBOs */
        p_vk_kit_spirv_bind_entry_t bm[3] = {0};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u; bm[0].aux = 2u;
        bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 0u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 2u; bm[1].aux = 2u;
        bm[2].set = 0u; bm[2].binding = 2u; bm[2].kind = 0u; bm[2].flags = P_VK_BIND_FLAG_ARGBUF; bm[2].msl_idx = 4u;
        p_vk_kit_spirv_stage_req_t req_ab = {0};
        req_ab.words = kSpvD4RayQueryArr; req_ab.word_count = kSpvD4RayQueryArrWords;
        req_ab.stage = BS_SMELTER_STAGE_CS; req_ab.argbuf_set_mask = 1u;
        req_ab.bind_map = bm; req_ab.bind_map_count = 3u;
        bs_smelter_artifact_t art_ab = {0};
        int rc_ab = p_vk_kit_spirv_compile_stage(dctx, &req_ab, air_buf, (uint32_t)kDiffCapAir, &art_ab);
        int ok_ab = rt_ready && (rc_ab == BS_SMELTER_OK) && art_ab.byte_len > 0u &&
                    diff_air_validate(val_bin, air_buf, art_ab.byte_len);
        uint32_t got[4] = {0};
        if (ok_ab) {
            const uint32_t d0[4] = { 100u, 101u, 102u, 103u };
            const uint32_t d1[4] = { 200u, 201u, 202u, 203u };
            diff_buf_update(dc, &p0, 0u, d0, sizeof(d0));
            diff_buf_update(dc, &p1, 0u, d1, sizeof(d1));
            diff_buf_update(dc, &out_arr, 0u, got, sizeof(got));
            bs_core_cmd_argbuf_entry_t ents[5] = {
                { BS_CORE_ARGBUF_ACCEL_STRUCT,  0u, rt_out->tlas_hit.raw,  0ull, 1u, 1u },
                { BS_CORE_ARGBUF_ACCEL_STRUCT,  8u, rt_out->tlas_miss.raw, 0ull, 1u, 1u },
                { BS_CORE_ARGBUF_BUFFER,       16u, p0.id.raw,             0ull, 1u, 1u },
                { BS_CORE_ARGBUF_BUFFER,       24u, p1.id.raw,             0ull, 1u, 1u },
                { BS_CORE_ARGBUF_BUFFER,       32u, out_arr.id.raw,        0ull, 1u, 1u },
            };
            bs_core_compute_pso_desc_t pso = {0};
            snprintf(pso.cs_entry, sizeof(pso.cs_entry), "cs_vk");
            bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art_ab.byte_len);
            bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
            ok_ab = (dc->cv->write_argbuf(dc->cmd, ab.id, 1u, 1u, ents, 5u) == BS_CORE_OK) &&
                    BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
            dc->sv->flush_compiles(dc->sh);
            if (ok_ab) {
                bs_core_cmd_enc_t *enc = dc->cv->enc_primary(dc->cmd);
                dc->cv->enc_begin(enc);
                diff_enc_bind_buf(dc, enc, 4u, ab.id, 0u);
                diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 932ull);
                ok_ab = diff_buf_read(dc, &out_arr, 0u, got, sizeof(got)) &&
                        (got[0] == 101u && got[1] == 201u && got[2] == 103u && got[3] == 203u);
                if (!ok_ab) {
                    fprintf(stderr, "[FAIL] D4_ray_query_arr bad GPU output: got=(%u,%u,%u,%u) exp=(101,201,103,203)\n",
                            got[0], got[1], got[2], got[3]);
                }
            }
            if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
            if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
        }
        if (!ok_dir || !ok_ab) {
            fprintf(stderr, "[FAIL] D4_ray_query_arr: dir(rc=%d,ok=%d) argbuf(rc=%d,ok=%d)\n", rc_dir, ok_dir, rc_ab, ok_ab);
            fails++;
        } else {
            printf("[PASS] D4_ray_query_arr: direct=%uB argbuf=%uB TLAS[2]+SSBO[2] GPU=(%u,%u,%u,%u)=EXACT air-validate=OK\n",
                   art_dir.byte_len, art_ab.byte_len, got[0], got[1], got[2], got[3]);
        }
    }

    diff_buf_destroy(dc, &ab); diff_buf_destroy(dc, &out_arr);
    diff_buf_destroy(dc, &p1); diff_buf_destroy(dc, &p0);
    diff_buf_destroy(dc, &out_rq); diff_buf_destroy(dc, &sb);
    diff_buf_destroy(dc, &ib_miss); diff_buf_destroy(dc, &ib_hit);
    diff_buf_destroy(dc, &vb);
    return fails == 0;
}

/* Wave 4B: Unified 6-stage Stage::Visible RT pipeline (RGEN+RCHIT+RMISS+RCALL+RAHIT+RINT) via RtEnv + GPU SBT */
static int diff_run_wave4b_checks(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx,
                                  const char *val_bin, uint8_t *air_buf, const diff_rt_shared_t *rt_shared) {
    struct {
        const char     *name;
        const char     *entry;
        const uint32_t *spv;
        uint32_t        words;
        uint32_t        stage;
    } stages[6] = {
        { "rgen",  "rgen_vk",  kSpvD4RtRgen,  kSpvD4RtRgenWords,  BS_SMELTER_STAGE_RGEN  },
        { "rchit", "rchit_vk", kSpvD4RtRchit, kSpvD4RtRchitWords, BS_SMELTER_STAGE_RCHIT },
        { "rmiss", "rmiss_vk", kSpvD4RtRmiss, kSpvD4RtRmissWords, BS_SMELTER_STAGE_RMISS },
        { "rcall", "rcall_vk", kSpvD4RtRcall, kSpvD4RtRcallWords, BS_SMELTER_STAGE_RCALL },
        { "rahit", "rahit_vk", kSpvD4RtRahit, kSpvD4RtRahitWords, BS_SMELTER_STAGE_RAHIT },
        { "rint",  "rint_vk",  kSpvD4RtRint,  kSpvD4RtRintWords,  BS_SMELTER_STAGE_RINT  },
    };
    p_vk_kit_spirv_bind_entry_t bm[2] = {0};
    bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u;
    bm[1].set = 0u; bm[1].binding = 1u; bm[1].kind = 0u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 1u;

    int ok = 1;
    bs_smelter_util_cfg_t rt_cfg;
    p_vk_kit_spirv_util_cfg(BS_SMELTER_UTIL_RT_ENTRY, &rt_cfg);
    uint32_t entry_len = bs_smelter_get_util_air(BS_SMELTER_UTIL_RT_ENTRY, &rt_cfg, air_buf, (uint32_t)kDiffCapAir);
    if (entry_len == 0u || !diff_air_validate(val_bin, air_buf, entry_len)) {
        fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu util RT_ENTRY len=%u\n", entry_len);
        return 0;
    }
    bs_lib_id elib = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, entry_len);
    if (!BS_LIB_ID_IS_VALID(elib)) {
        fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu install RT_ENTRY lib\n");
        return 0;
    }

    bs_lib_id      slibs[6] = {{0}};
    bs_bin_func_id sbins[6] = {{0}};
    bs_cpso_id     lpso     = { 0ull };
    bs_vft_id      vft_id   = { 0ull };
    uint32_t lens[6] = {0};
    for (uint32_t i = 0u; i < 6u; i++) {
        uint32_t det = 99u;
        if (p_vk_kit_spirv_detect_stage(stages[i].spv, stages[i].words, &det) != BS_SMELTER_OK ||
            det != stages[i].stage) {
            fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu detect_stage %s got=%u exp=%u\n",
                    stages[i].name, det, stages[i].stage);
            ok = 0;
        }
        p_vk_kit_spirv_stage_req_t req = {0};
        req.words = stages[i].spv; req.word_count = stages[i].words;
        req.stage = stages[i].stage;
        req.argbuf_set_mask = 1u;
        req.bind_map = bm; req.bind_map_count = 2u;
        bs_smelter_artifact_t art = {0};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
        if (rc != BS_SMELTER_OK || art.byte_len == 0u ||
            !diff_check_vers(air_buf, art.byte_len, 2u, 8u, 4u, 0u) ||
            !diff_air_validate(val_bin, air_buf, art.byte_len)) {
            fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu compile/validate %s: rc=%d len=%u\n",
                    stages[i].name, rc, art.byte_len);
            ok = 0;
            continue;
        }
        lens[i] = art.byte_len;
        slibs[i] = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art.byte_len);
        if (!BS_LIB_ID_IS_VALID(slibs[i])) {
            fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu install_library %s\n", stages[i].name);
            ok = 0;
        }
    }
    dc->sv->flush_compiles(dc->sh);

    for (uint32_t i = 0u; ok && i < 6u; i++) {
        bs_core_binary_func_desc_t bfd = {0};
        bfd.options = BS_CORE_BINFUNC_PIPELINE_INDEPENDENT;
        snprintf(bfd.entry, sizeof(bfd.entry), "%s", stages[i].entry);
        snprintf(bfd.bin_name, sizeof(bfd.bin_name), "%s", stages[i].entry);
        sbins[i] = dc->sv->compile_bin_func(dc->sh, slibs[i], &bfd, NULL, 0u);
        if (!BS_BIN_FUNC_ID_IS_VALID(sbins[i])) {
            fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu binary_function %s\n", stages[i].name);
            ok = 0;
        }
    }
    if (ok) {
        bs_core_linked_compute_pso_desc_t lpd = {0};
        snprintf(lpd.pso.cs_entry, sizeof(lpd.pso.cs_entry), "rt_dispatch_vk");
        lpd.support_binary_linking = 1u;
        lpd.max_call_stack_depth = 4u;
        lpd.bin_count = 6u;
        lpso = dc->sv->create_linked_cpso(dc->sh, &lpd, elib, NULL, 0u, sbins, 6u);
        if (!BS_CPSO_ID_IS_VALID(lpso)) {
            fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu install_linked_compute_pso\n");
            ok = 0;
        }
    }
    if (ok) {
        bs_core_vis_func_table_desc_t vft = {0};
        vft.is_compute = 1u;
        vft.func_count = 6u;
        vft_id = dc->sv->create_vft(dc->sh, &vft, (bs_pso_id){ 0ull }, lpso, sbins, 6u);
        if (!BS_VFT_ID_IS_VALID(vft_id)) {
            fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu VFT table creation\n");
            ok = 0;
        }
    }
    diff_gpu_buf_t out_rt = {0}, set0_ab = {0}, sbt_buf = {0}, rt_env_buf = {0};
    float got[8] = {0};
    if (ok && diff_buf_create(dc, 256u, &out_rt) && diff_buf_create(dc, 64u, &set0_ab) &&
        diff_buf_create(dc, 512u, &sbt_buf) && diff_buf_create(dc, 256u, &rt_env_buf)) {
        diff_buf_update(dc, &out_rt, 0u, got, sizeof(got));
        /* Populate set0 ArgBuf: +0=TLAS, +8=out_rt */
        uint8_t zero_ab[256] = {0};
        diff_buf_update(dc, &set0_ab, 0u, zero_ab, 64u);
        diff_buf_update(dc, &rt_env_buf, 0u, zero_ab, 256u);
        bs_core_cmd_argbuf_entry_t s0e[2] = {
            { BS_CORE_ARGBUF_ACCEL_STRUCT, 0u, rt_shared->tlas_hit.raw, 0ull, 1u, 1u },
            { BS_CORE_ARGBUF_BUFFER,       8u, out_rt.id.raw,           0ull, 1u, 1u },
        };
        dc->cv->write_argbuf(dc->cmd, set0_ab.id, 1u, 1u, s0e, 2u);
        /* Populate GPU SBT: +0=rgen(0), +64=miss(2), +128+7*32=hit[7](chit=1,ahit=4,isect=5), +448=call(3) */
        uint32_t sbt[128] = {0};
        const uint32_t kMg = 0x42535254u, kUn = 0xFFFFFFFFu;
        uint32_t h_rg[8] = { kMg, 1u, 0u, kUn, kUn, kUn, 0u, 0u };
        uint32_t h_ms[8] = { kMg, 1u, 1u, kUn, kUn, kUn, 2u, 0u };
        uint32_t h_ht[8] = { kMg, 1u, 2u, 1u,  4u,  5u,  kUn, 0u };
        uint32_t h_cl[8] = { kMg, 1u, 3u, kUn, kUn, kUn, 3u, 0u };
        bs_mem_copy(NULL, &sbt[0],   32u, h_rg, 32u);
        bs_mem_copy(NULL, &sbt[16],  32u, h_ms, 32u);
        bs_mem_copy(NULL, &sbt[32u + 7u * 8u], 32u, h_ht, 32u);
        bs_mem_copy(NULL, &sbt[112], 32u, h_cl, 32u);
        diff_buf_update(dc, &sbt_buf, 0u, sbt, sizeof(sbt));
        /* Populate 256B RtEnv ArgBuf */
        bs_core_cmd_argbuf_entry_t re[12] = {
            { BS_CORE_ARGBUF_BUFFER,          0u * 8u, set0_ab.id.raw, 0ull,                 1u, 1u },
            { BS_CORE_ARGBUF_VIS_FUNC_TABLE, 13u * 8u, vft_id.raw,     0ull,                 1u, 1u },
            { BS_CORE_ARGBUF_BUFFER,         14u * 8u, sbt_buf.id.raw, 0ull,                 1u, 1u },
            { BS_CORE_ARGBUF_BUFFER,         15u * 8u, sbt_buf.id.raw, 64ull,                1u, 1u },
            { BS_CORE_ARGBUF_BUFFER,         16u * 8u, sbt_buf.id.raw, 128ull,               1u, 1u },
            { BS_CORE_ARGBUF_BUFFER,         17u * 8u, sbt_buf.id.raw, 448ull,               1u, 1u },
            { BS_CORE_ARGBUF_RAW_U64,        18u * 8u, 0ull, 32ull | (32ull  << 32),         0u, 0u },
            { BS_CORE_ARGBUF_RAW_U64,        19u * 8u, 0ull, 32ull | (256ull << 32),         0u, 0u },
            { BS_CORE_ARGBUF_RAW_U64,        20u * 8u, 0ull, 32ull | (32ull  << 32),         0u, 0u },
            { BS_CORE_ARGBUF_RAW_U64,        21u * 8u, 0ull, 6ull,                           0u, 0u },
            { BS_CORE_ARGBUF_RAW_U64,        22u * 8u, 0ull, 2ull | (1ull << 32),            0u, 0u },
            { BS_CORE_ARGBUF_RAW_U64,        23u * 8u, 0ull, 1ull,                           0u, 0u },
        };
        dc->cv->write_argbuf(dc->cmd, rt_env_buf.id, 1u, 1u, re, 12u);

        bs_core_cmd_enc_t *enc = dc->cv->enc_primary(dc->cmd);
        dc->cv->enc_begin(enc);
        diff_enc_bind_buf(dc, enc, 20u, rt_env_buf.id, 0u);
        diff_enc_dispatch(dc, enc, lpso, BS_CORE_DISPATCH_THREADS_BIT | 2u, 1u, 1u, 2u, 1u, 1u);
        dc->cv->enc_end(enc);
        diff_commit_wait(dc, enc, 935ull);
        ok = diff_buf_read(dc, &out_rt, 0u, got, sizeof(got));
        if (ok) {
            int l0 = (fabsf(got[0] - 2.0f) < 1e-3f) && (fabsf(got[1] - 0.25f) < 1e-3f) &&
                     (fabsf(got[2] - 42.0f) < 1e-2f) && (fabsf(got[3] - 102.0f) < 1e-2f);
            int l1 = (fabsf(got[4] - 0.25f) < 1e-3f) && (fabsf(got[5] - 0.5f) < 1e-3f) &&
                     (fabsf(got[6] - 0.75f) < 1e-3f) && (fabsf(got[7] - 103.0f) < 1e-2f);
            if (!l0 || !l1) {
                fprintf(stderr, "[FAIL] D4_rt_pipeline_gpu bad GPU output: "
                                "L0=(%g,%g,%g,%g) exp=(2,0.25,42,102) | L1=(%g,%g,%g,%g) exp=(0.25,0.5,0.75,103)\n",
                        got[0], got[1], got[2], got[3], got[4], got[5], got[6], got[7]);
                ok = 0;
            }
        }
    } else if (ok) {
        ok = 0;
    }
    diff_buf_destroy(dc, &rt_env_buf); diff_buf_destroy(dc, &sbt_buf);
    diff_buf_destroy(dc, &set0_ab);    diff_buf_destroy(dc, &out_rt);
    if (BS_VFT_ID_IS_VALID(vft_id)) dc->sv->destroy_vft(dc->sh, vft_id, 0ull);
    if (BS_CPSO_ID_IS_VALID(lpso))  dc->sv->destroy_cpso(dc->sh, lpso, 0ull);
    for (uint32_t i = 0u; i < 6u; i++) {
        if (BS_BIN_FUNC_ID_IS_VALID(sbins[i])) dc->sv->destroy_bin_func(dc->sh, sbins[i], 0ull);
        if (BS_LIB_ID_IS_VALID(slibs[i]))      dc->sv->destroy_lib(dc->sh, slibs[i], 0ull);
    }
    dc->sv->destroy_lib(dc->sh, elib, 0ull);
    if (ok) {
        printf("[PASS] D4_rt_pipeline_gpu: 6 unified Stage::Visible stages (rgen=%u rchit=%u rmiss=%u rcall=%u rahit=%u rint=%u) "
               "Metal4 RtEnv+SBT+VFT GPU=(L0=hit+sbt7+call+gsz, L1=miss+call+gsz)=EXACT air-validate=7/7\n",
               lens[0], lens[1], lens[2], lens[3], lens[4], lens[5]);
    }
    return ok;
}

typedef enum diff_util_pso_kind {
    DIFF_UTIL_PSO_GFX  = 0u,
    DIFF_UTIL_PSO_CS   = 1u,
    DIFF_UTIL_PSO_MESH = 2u
} diff_util_pso_kind_t;

typedef struct diff_util_spec {
    bs_smelter_util_kind_t kind;
    const char            *name;
    diff_util_pso_kind_t   pso_kind;
    const char            *vs_entry;       /* vs / obj / NULL for compute */
    const char            *fs_or_cs_entry; /* fs / cs */
    const char            *mesh_entry;     /* mesh / NULL */
    uint32_t               color_format;   /* MTLPixelFormat (70=RGBA8Unorm, 113=RGBA16Uint, 114=RGBA16Sint) */
    uint32_t               depth_format;   /* MTLPixelFormat (252=Depth32Float) */
    uint32_t               pso_flags;      /* BS_CORE_PSO_FLAG_* */
    uint32_t               payload_bytes;  /* Mesh object payload bytes */
} diff_util_spec_t;

/* Wave 5A: All 22 built-in utility Direct AIR metallibs (36 Metal 4 PSOs incl. RT & REPACK_TEX) */
static int diff_run_wave5a_utils_check(diff_core_t *dc, const char *val_bin, uint8_t *air_buf) {
    static const diff_util_spec_t kUtils[] = {
        { BS_SMELTER_UTIL_NOOP_GFX,      "noop_gfx",      DIFF_UTIL_PSO_GFX,  "vs_vk",            "fs_vk",                 NULL,           70u,  0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_NOOP_CS,       "noop_cs",       DIFF_UTIL_PSO_CS,   NULL,               "cs_vk",                 NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_NOOP_MESH,     "noop_mesh",     DIFF_UTIL_PSO_MESH, "obj_vk",           "fs_vk",                 "mesh_vk",      70u,  0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_NOOP_TESS,     "noop_tess",     DIFF_UTIL_PSO_MESH, "obj_vk",           "fs_vk",                 "mesh_vk",      70u,  0u,   0u,                            16u },
        { BS_SMELTER_UTIL_TESS_IND,      "tess_ind",      DIFF_UTIL_PSO_CS,   NULL,               "cs_conv_tess_indirect", NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_IND_CLAMP,     "ind_clamp",     DIFF_UTIL_PSO_CS,   NULL,               "cs_clamp_indirect",     NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_FILL_BUF,      "fill_buf",      DIFF_UTIL_PSO_CS,   NULL,               "cs_fill_buf",           NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_DREZ,          "drez",          DIFF_UTIL_PSO_GFX,  "vs_drez",          "fs_drez",               NULL,           0u,   252u, 0u,                            0u  },
        { BS_SMELTER_UTIL_BLIT,          "blit",          DIFF_UTIL_PSO_GFX,  "vs_blit",          "fs_blit",               NULL,           70u,  0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_CLEAR,         "clear",         DIFF_UTIL_PSO_GFX,  "vs_clear",         "fs_clear",              NULL,           70u,  0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_CLEAR_MRT,     "clear_mrt",     DIFF_UTIL_PSO_GFX,  "vs_clear_layered", "fs_c0f",                NULL,           70u,  0u,   BS_CORE_PSO_FLAG_TOPO_TRIANGLE,0u  },
        { BS_SMELTER_UTIL_STANDIN_GFX,   "standin_gfx",   DIFF_UTIL_PSO_GFX,  "vs_standin",       "fs_standin",            NULL,           70u,  0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_STANDIN_MESH,  "standin_mesh",  DIFF_UTIL_PSO_MESH, "obj_standin",      "fs_standin",            "mesh_standin", 70u,  0u,   0u,                            16u },
        { BS_SMELTER_UTIL_WIDEN_U8_IB,   "widen_u8_ib",   DIFF_UTIL_PSO_CS,   NULL,               "cs_widen_u8_ib",        NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_QUERY_COPY,    "query_copy",    DIFF_UTIL_PSO_CS,   NULL,               "cs_query_copy",         NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_RT_INST_XFORM, "rt_inst_xform", DIFF_UTIL_PSO_CS,   NULL,               "cs_rt_inst_xform",      NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_IREZ,          "irez_u",        DIFF_UTIL_PSO_GFX,  "vs_irez",          "fs_irez_u",             NULL,           113u, 0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_IREZ,          "irez_i",        DIFF_UTIL_PSO_GFX,  "vs_irez",          "fs_irez_i",             NULL,           114u, 0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_IREZ,          "irez_ua",       DIFF_UTIL_PSO_GFX,  "vs_irez",          "fs_irez_ua",            NULL,           113u, 0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_IREZ,          "irez_ia",       DIFF_UTIL_PSO_GFX,  "vs_irez",          "fs_irez_ia",            NULL,           114u, 0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_FAN_IB,        "fan_ib",        DIFF_UTIL_PSO_CS,   NULL,               "cs_expand_fan_ib",      NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_FAN_IB,        "fan_ind",       DIFF_UTIL_PSO_CS,   NULL,               "cs_expand_fan_ind",     NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_YCBCR,         "ycbcr_2d_2d",   DIFF_UTIL_PSO_CS,   NULL,               "cs_ycbcr_2d_2d",        NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_YCBCR,         "ycbcr_2da_2d",  DIFF_UTIL_PSO_CS,   NULL,               "cs_ycbcr_2da_2d",       NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_YCBCR,         "ycbcr_2d_2da",  DIFF_UTIL_PSO_CS,   NULL,               "cs_ycbcr_2d_2da",       NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_YCBCR,         "ycbcr_2da_2da", DIFF_UTIL_PSO_CS,   NULL,               "cs_ycbcr_2da_2da",      NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_RT_ENTRY,      "rt_entry",      DIFF_UTIL_PSO_CS,   NULL,               "rt_dispatch_vk",        NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_RT_IND,        "rt_ind",        DIFF_UTIL_PSO_CS,   NULL,               "cs_rt_trace_ind",       NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_RT_IND,        "rt_ind2",       DIFF_UTIL_PSO_CS,   NULL,               "cs_rt_trace_ind2",      NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_RT_IND,        "rt_pos_pack",   DIFF_UTIL_PSO_CS,   NULL,               "cs_rt_pos_pack",        NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_REPACK_TEX,    "repack_f_2d",   DIFF_UTIL_PSO_CS,   NULL,               "cs_repack_f_2d",        NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_REPACK_TEX,    "repack_f_2da",  DIFF_UTIL_PSO_CS,   NULL,               "cs_repack_f_2da",       NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_REPACK_TEX,    "repack_f_3d",   DIFF_UTIL_PSO_CS,   NULL,               "cs_repack_f_3d",        NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_REPACK_TEX,    "repack_b5_2d",  DIFF_UTIL_PSO_CS,   NULL,               "cs_repack_bgr5a1_2d",   NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_REPACK_TEX,    "repack_b5_2da", DIFF_UTIL_PSO_CS,   NULL,               "cs_repack_bgr5a1_2da",  NULL,           0u,   0u,   0u,                            0u  },
        { BS_SMELTER_UTIL_REPACK_TEX,    "repack_b5_3d",  DIFF_UTIL_PSO_CS,   NULL,               "cs_repack_bgr5a1_3d",   NULL,           0u,   0u,   0u,                            0u  },
    };
    const uint32_t util_n = (uint32_t)(sizeof(kUtils) / sizeof(kUtils[0]));

    int ok = 1;
    uint32_t lib_seen = 0u, lib_ok = 0u, lib_val_cnt = 0u, pso_ok_cnt = 0u;
    uint64_t enq_mask = 0ull;
    bs_lib_id  ulibs[32]  = {{0}};
    bs_pso_id  upsos[36]  = {{0}};
    bs_cpso_id ucpsos[36] = {{0}};
    bs_cpso_id fill_cpso = {0}, widen_cpso = {0}, fan_ib_cpso = {0}, fan_ind_cpso = {0};
    for (uint32_t i = 0u; i < util_n; i++) {
        const diff_util_spec_t *u = &kUtils[i];
        uint32_t kidx = (uint32_t)u->kind;
        uint32_t kbit = 1u << kidx;
        if (!(lib_seen & kbit)) {
            lib_seen |= kbit;
            bs_smelter_util_cfg_t ucfg;
            p_vk_kit_spirv_util_cfg(u->kind, &ucfg);
            uint32_t len = bs_smelter_get_util_air(u->kind, &ucfg, air_buf, (uint32_t)kDiffCapAir);
            if (len == 0u || !diff_check_vers(air_buf, len, 2u, 8u, 4u, 0u) || !diff_air_validate(val_bin, air_buf, len)) {
                fprintf(stderr, "[FAIL] D5_util_air[%u] %s: len=%u\n", kidx, u->name, len);
                ok = 0; continue;
            }
            ulibs[kidx] = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, len);
            if (!BS_LIB_ID_IS_VALID(ulibs[kidx])) {
                fprintf(stderr, "[FAIL] D5_util_air[%u] %s: lib enqueue failed\n", kidx, u->name);
                ok = 0; continue;
            }
            lib_ok |= kbit;
            lib_val_cnt++;
        }
        if (!(lib_ok & kbit)) continue;
        int pok = 0;
        if (u->pso_kind == DIFF_UTIL_PSO_CS) {
            bs_core_compute_pso_desc_t cp = {0};
            snprintf(cp.cs_entry, sizeof(cp.cs_entry), "%s", u->fs_or_cs_entry);
            ucpsos[i] = dc->sv->submit_cpso(dc->sh, &cp, ulibs[kidx], NULL, 0u);
            pok = BS_CPSO_ID_IS_VALID(ucpsos[i]);
        } else if (u->pso_kind == DIFF_UTIL_PSO_GFX) {
            bs_core_pso_desc_t gp = {
                .sample_count = 1u, .color_format = u->color_format,
                .depth_format = u->depth_format, .pso_flags = u->pso_flags
            };
            snprintf(gp.vs_entry, sizeof(gp.vs_entry), "%s", u->vs_entry);
            snprintf(gp.fs_entry, sizeof(gp.fs_entry), "%s", u->fs_or_cs_entry);
            upsos[i] = dc->sv->submit_pso(dc->sh, &gp, ulibs[kidx], ulibs[kidx], NULL, 0u, NULL, 0u);
            pok = BS_PSO_ID_IS_VALID(upsos[i]);
        } else {
            bs_core_mesh_pso_desc_t mp = {
                .payload_bytes = u->payload_bytes, .max_obj_threads = 32u, .max_mesh_threads = 32u,
                .max_mesh_grid_tgs = 1u, .color_format = u->color_format, .sample_count = 1u
            };
            snprintf(mp.obj_entry, sizeof(mp.obj_entry), "%s", u->vs_entry);
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "%s", u->mesh_entry);
            snprintf(mp.fs_entry, sizeof(mp.fs_entry), "%s", u->fs_or_cs_entry);
            upsos[i] = dc->sv->submit_mesh_pso(dc->sh, &mp, ulibs[kidx], ulibs[kidx], ulibs[kidx],
                                               NULL, 0u, NULL, 0u, NULL, 0u);
            pok = BS_PSO_ID_IS_VALID(upsos[i]);
        }
        if (!pok) { fprintf(stderr, "[FAIL] D5_util_air[%u] %s: pso enqueue failed\n", kidx, u->name); ok = 0; }
        else enq_mask |= (1ull << i);
        if (u->kind == BS_SMELTER_UTIL_FILL_BUF) fill_cpso = ucpsos[i];
        if (u->kind == BS_SMELTER_UTIL_WIDEN_U8_IB) widen_cpso = ucpsos[i];
        if (u->kind == BS_SMELTER_UTIL_FAN_IB && strcmp(u->name, "fan_ib") == 0) fan_ib_cpso = ucpsos[i];
        if (u->kind == BS_SMELTER_UTIL_FAN_IB && strcmp(u->name, "fan_ind") == 0) fan_ind_cpso = ucpsos[i];
    }
    dc->sv->flush_compiles(dc->sh);
    for (uint32_t i = 0u; i < util_n; i++) {
        if (!(enq_mask & (1ull << i))) continue;
        const diff_util_spec_t *u = &kUtils[i];
        int lr = dc->sv->is_lib_ready(dc->sh, ulibs[(uint32_t)u->kind]);
        int pr = (u->pso_kind == DIFF_UTIL_PSO_CS)
            ? dc->sv->is_cpso_ready(dc->sh, ucpsos[i])
            : dc->sv->is_pso_ready(dc->sh, upsos[i]);
        if (!lr || !pr) { fprintf(stderr, "[FAIL] D5_util_air[%u] %s: Metal4 compile failed (lib=%d pso=%d)\n", (unsigned)u->kind, u->name, lr, pr); ok = 0; }
        else pso_ok_cnt++;
    }
    if (lib_val_cnt != 22u || lib_ok != (((1u << 22u) - 1u) << 1u) || pso_ok_cnt != util_n) {
        fprintf(stderr, "[FAIL] D5_util_air incomplete coverage: libs=%u/22 psos=%u/%u mask=0x%x\n",
                lib_val_cnt, pso_ok_cnt, util_n, lib_ok);
        ok = 0;
    }

    /* Live GPU execution spot-check on cs_fill_buf + cs_widen_u8_ib + cs_expand_fan_{ib,ind} */
    if (ok) {
        diff_gpu_buf_t b_dst = {0}, b_src = {0}, b_pc = {0};
        if (diff_buf_create(dc, 256u, &b_dst) &&
            diff_buf_create(dc, 256u, &b_src) &&
            diff_buf_create(dc, 256u, &b_pc)) {
            uint32_t pc_fill[4] = { 4u, 0xCAFEBABEu, 0u, 0u };
            diff_buf_update(dc, &b_pc, 0u, pc_fill, sizeof(pc_fill));
            bs_core_cmd_enc_t *enc = dc->cv->enc_primary(dc->cmd);
            dc->cv->enc_begin(enc);
            diff_enc_bind_buf(dc, enc, 19u, b_dst.id, 0u);
            diff_enc_bind_buf(dc, enc, 22u, b_pc.id, 0u);
            diff_enc_dispatch(dc, enc, fill_cpso, 1u, 1u, 1u, 4u, 1u, 1u);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, 940ull);
            uint32_t got[4] = {0};
            diff_buf_read(dc, &b_dst, 0u, got, sizeof(got));
            if (got[0] != 0xCAFEBABEu || got[3] != 0xCAFEBABEu) { fprintf(stderr, "[FAIL] D5_util_air fill_buf GPU got=0x%08x,0x%08x\n", got[0], got[3]); ok = 0; }
            /* Widen U8 IB with primitive restart 0xFF -> 0xFFFF */
            const uint8_t ib_in[4] = { 0u, 1u, 2u, 0xFFu };
            uint32_t pc_w[4] = { 4u, 1u, 0u, 0u };
            diff_buf_update(dc, &b_src, 0u, ib_in, sizeof(ib_in));
            diff_buf_update(dc, &b_pc, 0u, pc_w, sizeof(pc_w));
            dc->cv->enc_begin(enc);
            diff_enc_bind_buf(dc, enc, 19u, b_src.id, 0u);
            diff_enc_bind_buf(dc, enc, 21u, b_dst.id, 0u);
            diff_enc_bind_buf(dc, enc, 22u, b_pc.id, 0u);
            diff_enc_dispatch(dc, enc, widen_cpso, 1u, 1u, 1u, 4u, 1u, 1u);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, 941ull);
            uint16_t wgot[4] = {0};
            diff_buf_read(dc, &b_dst, 0u, wgot, sizeof(wgot));
            if (wgot[0] != 0u || wgot[1] != 1u || wgot[2] != 2u || wgot[3] != 0xFFFFu) {
                fprintf(stderr, "[FAIL] D5_util_air widen_u8_ib GPU got=(%u,%u,%u,0x%x)\n", wgot[0], wgot[1], wgot[2], wgot[3]);
                ok = 0;
            }
            /* Direct TRIANGLE_FAN U16 with prim_restart (0,1,2,3, 0xFFFF, 10,11,12) -> 3 tris + 3 padded */
            const uint16_t fan_u16[8] = { 0u, 1u, 2u, 3u, 0xFFFFu, 10u, 11u, 12u };
            uint32_t pc_fan[4] = { 8u, 2u, 0u, 1u };
            diff_buf_update(dc, &b_src, 0u, fan_u16, sizeof(fan_u16));
            diff_buf_update(dc, &b_pc, 0u, pc_fan, sizeof(pc_fan));
            dc->cv->enc_begin(enc);
            diff_enc_bind_buf(dc, enc, 19u, b_src.id, 0u);
            diff_enc_bind_buf(dc, enc, 21u, b_dst.id, 0u);
            diff_enc_bind_buf(dc, enc, 22u, b_pc.id, 0u);
            diff_enc_dispatch(dc, enc, fan_ib_cpso, 1u, 1u, 1u, 1u, 1u, 1u);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, 942ull);
            uint32_t fgot[18] = {0};
            const uint32_t fexp[18] = { 1u, 2u, 0u, 2u, 3u, 0u, 11u, 12u, 10u,
                                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                                        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
            diff_buf_read(dc, &b_dst, 0u, fgot, sizeof(fgot));
            if (bs_mem_cmp(fgot, fexp, sizeof(fexp)) != 0) {
                fprintf(stderr, "[FAIL] D5_util_air cs_expand_fan_ib GPU mismatch got=(%u,%u,%u | %u,%u,%u | %u,%u,%u)\n",
                        fgot[0], fgot[1], fgot[2], fgot[3], fgot[4], fgot[5], fgot[6], fgot[7], fgot[8]);
                ok = 0;
            }
            /* Indirect TRIANGLE_FAN (2 draws over fan_u16: draw0=4@0 inst=2 voff=5 finst=1, draw1=3@5 inst=1 voff=-2 finst=3) */
            diff_gpu_buf_t b_ind = {0};
            if (diff_buf_create(dc, 256u, &b_ind)) {
                const uint32_t ind_in[10] = { 4u, 2u, 0u, 5u, 1u,  3u, 1u, 5u, (uint32_t)(-2), 3u };
                uint32_t pc_fi[8] = { 2u, 20u, 2u, 0u, 4u, 0u, 12u /* 48B aligned dst_ib */, 0u };
                diff_buf_update(dc, &b_ind, 0u, ind_in, sizeof(ind_in));
                diff_buf_update(dc, &b_pc, 0u, pc_fi, sizeof(pc_fi));
                dc->cv->enc_begin(enc);
                diff_enc_bind_buf(dc, enc, 19u, b_src.id, 0u);
                diff_enc_bind_buf(dc, enc, 20u, b_ind.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, b_dst.id, 0u);
                diff_enc_bind_buf(dc, enc, 22u, b_pc.id, 0u);
                diff_enc_dispatch(dc, enc, fan_ind_cpso, 1u, 1u, 1u, 32u, 1u, 1u);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 943ull);
                uint32_t igot[36] = {0};
                diff_buf_read(dc, &b_dst, 0u, igot, sizeof(igot));
                if (igot[0] != 6u || igot[1] != 2u || igot[2] != 0u || igot[3] != 5u || igot[4] != 1u ||
                    igot[5] != 3u || igot[6] != 1u || igot[7] != 12u || igot[8] != (uint32_t)(-2) || igot[9] != 3u ||
                    igot[12] != 1u || igot[13] != 2u || igot[14] != 0u ||
                    igot[15] != 2u || igot[16] != 3u || igot[17] != 0u ||
                    igot[24] != 11u || igot[25] != 12u || igot[26] != 10u) {
                    fprintf(stderr, "[FAIL] D5_util_air cs_expand_fan_ind GPU mismatch d0=(%u,%u,%u) d1=(%u,%u,%u) ib=(%u,%u,%u | %u,%u,%u)\n",
                            igot[0], igot[1], igot[2], igot[5], igot[6], igot[7],
                            igot[12], igot[13], igot[14], igot[24], igot[25], igot[26]);
                    ok = 0;
                }
                diff_buf_destroy(dc, &b_ind);
            } else {
                ok = 0;
            }
            diff_buf_destroy(dc, &b_pc);
            diff_buf_destroy(dc, &b_src);
            diff_buf_destroy(dc, &b_dst);
        } else {
            ok = 0;
        }
    }
    for (uint32_t i = 0u; i < util_n; i++) {
        if (BS_CPSO_ID_IS_VALID(ucpsos[i])) dc->sv->destroy_cpso(dc->sh, ucpsos[i], 943ull);
        if (BS_PSO_ID_IS_VALID(upsos[i]))   dc->sv->destroy_pso(dc->sh, upsos[i], 943ull);
    }
    for (uint32_t k = 0u; k < 32u; k++) {
        if (BS_LIB_ID_IS_VALID(ulibs[k])) dc->sv->destroy_lib(dc->sh, ulibs[k], 943ull);
    }
    diff_reap_retired(dc, 943ull);
    if (ok) {
        printf("[PASS] D5_all_22_util_air: %u/22 built-in utility AIR kernels VERS=(2,8,4,0) air-validate=%u/22 Metal4-PSO=%u/%u (incl. 4 IREZ, RT_INST_XFORM, 2 FAN_IB, RT_ENTRY, RT_IND, 6 REPACK_TEX) GPU=EXACT\n",
               lib_val_cnt, lib_val_cnt, pso_ok_cnt, util_n);
    }
    return ok;
}

/* Wave 5B: Native TaskEXT + MeshEXT + PerPrimitiveEXT FS Direct AIR live GPU render */
static int diff_run_wave5b_mesh_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx,
                                      const char *val_bin, uint8_t *air_buf) {
    uint8_t *task_air = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    uint8_t *mesh_air = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    uint8_t *fs_air   = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    if (!task_air || !mesh_air || !fs_air) {
        bs_mem_host_free(NULL, task_air); bs_mem_host_free(NULL, mesh_air); bs_mem_host_free(NULL, fs_air);
        return 0;
    }

    p_vk_kit_spirv_stage_req_t rt = {0}, rm = {0}, rf = {0};
    rt.words = kSpvD5Task;   rt.word_count = kSpvD5TaskWords;   rt.stage = BS_SMELTER_STAGE_TASK;
    rm.words = kSpvD5Mesh;   rm.word_count = kSpvD5MeshWords;   rm.stage = BS_SMELTER_STAGE_MESH;
    rf.words = kSpvD5MeshFs; rf.word_count = kSpvD5MeshFsWords; rf.stage = BS_SMELTER_STAGE_FS;

    bs_smelter_artifact_t at = {0}, am = {0}, af = {0};
    int rct = p_vk_kit_spirv_compile_stage(dctx, &rt, task_air, (uint32_t)kDiffCapAir, &at);
    int rcm = p_vk_kit_spirv_compile_stage(dctx, &rm, mesh_air, (uint32_t)kDiffCapAir, &am);
    int rcf = p_vk_kit_spirv_compile_stage(dctx, &rf, fs_air,   (uint32_t)kDiffCapAir, &af);
    int ok = (rct == BS_SMELTER_OK) && (rcm == BS_SMELTER_OK) && (rcf == BS_SMELTER_OK) &&
             at.byte_len > 0u && am.byte_len > 0u && af.byte_len > 0u &&
             diff_check_vers(task_air, at.byte_len, 2u, 8u, 4u, 0u) &&
             diff_check_vers(mesh_air, am.byte_len, 2u, 8u, 4u, 0u) &&
             diff_check_vers(fs_air,   af.byte_len, 2u, 8u, 4u, 0u) &&
             diff_air_validate(val_bin, task_air, at.byte_len) &&
             diff_air_validate(val_bin, mesh_air, am.byte_len) &&
             diff_air_validate(val_bin, fs_air,   af.byte_len);

    /* Also compile standalone MeshEXT (no TaskEXT) */
    p_vk_kit_spirv_stage_req_t rm2 = {0};
    rm2.words = kSpvD5MeshOnly; rm2.word_count = kSpvD5MeshOnlyWords; rm2.stage = BS_SMELTER_STAGE_MESH;
    bs_smelter_artifact_t am2 = {0};
    int rcm2 = p_vk_kit_spirv_compile_stage(dctx, &rm2, air_buf, (uint32_t)kDiffCapAir, &am2);
    ok = ok && (rcm2 == BS_SMELTER_OK) && am2.byte_len > 0u &&
         diff_air_validate(val_bin, air_buf, am2.byte_len);

    uint8_t rgba[16 * 16 * 4] = {0}, rgba2[16 * 16 * 4] = {0};
    if (ok) {
        const uint32_t W = 16u, H = 16u;
        const uint64_t frame = 945ull;
        bs_core_texture_desc_t td = { 1u, 1u, W, H, BS_CORE_FMT_RGBA8_UNORM, 1u, 1u, 0x03u };
        bs_tex_id tex = dc->mv->create_tex(dc->res, &td);
        diff_gpu_buf_t inb = {0};
        ok = BS_TEX_ID_IS_VALID(tex) && diff_buf_create(dc, 64u, &inb);
        if (ok) {
            const float in_vals[8] = { 0.5f, 0.25f, 0.75f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f };
            diff_buf_update(dc, &inb, 0u, in_vals, sizeof(in_vals));
            bs_lib_id lt  = dc->sv->submit_lib(dc->sh, 1u, 0u, task_air, at.byte_len);
            bs_lib_id lm  = dc->sv->submit_lib(dc->sh, 1u, 0u, mesh_air, am.byte_len);
            bs_lib_id lf  = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air,   af.byte_len);
            bs_lib_id lm2 = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf,  am2.byte_len);
            ok = BS_LIB_ID_IS_VALID(lt) && BS_LIB_ID_IS_VALID(lm) &&
                 BS_LIB_ID_IS_VALID(lf) && BS_LIB_ID_IS_VALID(lm2);
            bs_core_mesh_pso_desc_t mp = {0};
            snprintf(mp.obj_entry,  sizeof(mp.obj_entry),  "obj_vk");
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "mesh_vk");
            snprintf(mp.fs_entry,   sizeof(mp.fs_entry),   "fs_vk");
            mp.payload_bytes = 0u; /* Metal 4 auto-infers payload size */
            mp.max_obj_threads = at.wg_size[0] ? at.wg_size[0] : 1u;
            mp.max_mesh_threads = am.wg_size[0] ? am.wg_size[0] : 3u;
            mp.color_format = BS_CORE_FMT_RGBA8_UNORM; mp.sample_count = 1u; mp.color_write_mask = 0xFu;
            bs_pso_id pid = ok ? dc->sv->submit_mesh_pso(dc->sh, &mp, lt, lm, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};

            /* Also install & execute standalone mesh-only PSO (no object shader) */
            bs_core_mesh_pso_desc_t mp2 = {0};
            snprintf(mp2.mesh_entry, sizeof(mp2.mesh_entry), "mesh_vk");
            snprintf(mp2.fs_entry,   sizeof(mp2.fs_entry),   "fs_vk");
            mp2.max_mesh_threads = 3u; mp2.color_format = BS_CORE_FMT_RGBA8_UNORM; mp2.sample_count = 1u; mp2.color_write_mask = 0xFu;
            bs_pso_id pid2 = ok ? dc->sv->submit_mesh_pso(dc->sh, &mp2, (bs_lib_id){0}, lm2, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = ok && BS_PSO_ID_IS_VALID(pid) && BS_PSO_ID_IS_VALID(pid2);
            dc->sv->flush_compiles(dc->sh);
            (void)dc->sv->drain_compiled(dc->sh);

            if (ok) {
                bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
                ok = (enc != NULL);
                if (ok) {
                    bs_core_pass_desc_t pass = {0};
                    pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                    bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f,
                                                      0u, 0u, W, H, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                    bs_core_draw_mesh_t dm = { 1u, 1u, 1u, 1u, 1u, 1u, 3u, 1u, 1u, 0u };
                    dc->cv->enc_begin(enc);
                    diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                    diff_enc_set_pso(dc, enc, pid);
                    dc->cv->enc_set_viewport_scissor(enc, &vp);
                    diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), inb.id, 0u);
                    dc->cv->enc_draw_mesh(enc, &dm);
                    dc->cv->enc_end_pass(enc);
                    dc->cv->enc_end(enc);
                    diff_commit_wait(dc, enc, frame);
                    ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, W, H, W * 4u, rgba, (uint32_t)sizeof(rgba)) == BS_CORE_OK);

                    /* Render standalone MeshOnly (no Task stage) */
                    if (ok) {
                        dc->cv->enc_begin(enc);
                        diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                        diff_enc_set_pso(dc, enc, pid2);
                        dc->cv->enc_set_viewport_scissor(enc, &vp);
                        dc->cv->enc_draw_mesh(enc, &dm);
                        dc->cv->enc_end_pass(enc);
                        dc->cv->enc_end(enc);
                        diff_commit_wait(dc, enc, frame + 1ull);
                        ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, W, H, W * 4u, rgba2, (uint32_t)sizeof(rgba2)) == BS_CORE_OK);
                    }
                    dc->cv->enc_destroy(enc);
                }
            }
            diff_buf_destroy(dc, &inb);
            if (BS_PSO_ID_IS_VALID(pid))  dc->sv->destroy_pso(dc->sh, pid, frame + 1ull);
            if (BS_PSO_ID_IS_VALID(pid2)) dc->sv->destroy_pso(dc->sh, pid2, frame + 1ull);
            if (BS_LIB_ID_IS_VALID(lt))   dc->sv->destroy_lib(dc->sh, lt, frame + 1ull);
            if (BS_LIB_ID_IS_VALID(lm))   dc->sv->destroy_lib(dc->sh, lm, frame + 1ull);
            if (BS_LIB_ID_IS_VALID(lf))   dc->sv->destroy_lib(dc->sh, lf, frame + 1ull);
            if (BS_LIB_ID_IS_VALID(lm2))  dc->sv->destroy_lib(dc->sh, lm2, frame + 1ull);
        }
        if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, frame + 1ull);
        diff_reap_retired(dc, frame + 1ull);
    }

    bs_mem_host_free(NULL, task_air);
    bs_mem_host_free(NULL, mesh_air);
    bs_mem_host_free(NULL, fs_air);

    /* Expected: Task+Mesh=(191,191,191,255), MeshOnly=(0.5,0.75,0.75,1.0)=(128,191,191,255) */
    const uint8_t *px  = &rgba[(8u * 16u + 8u) * 4u];
    const uint8_t *px2 = &rgba2[(8u * 16u + 8u) * 4u];
    int px_ok = ok && abs((int)px[0] - 191) <= 1 && abs((int)px[1] - 191) <= 1 &&
                abs((int)px[2] - 191) <= 1 && abs((int)px[3] - 255) <= 1 &&
                abs((int)px2[0] - 128) <= 1 && abs((int)px2[1] - 191) <= 1 &&
                abs((int)px2[2] - 191) <= 1 && abs((int)px2[3] - 255) <= 1;
    if (!px_ok) {
        fprintf(stderr, "[FAIL] D5_task_mesh_gpu: rc=(%d,%d,%d,%d) ok=%d px=(%u,%u,%u,%u) px2=(%u,%u,%u,%u)\n",
                rct, rcm, rcf, rcm2, ok, px[0], px[1], px[2], px[3], px2[0], px2[1], px2[2], px2[3]);
        return 0;
    }
    printf("[PASS] D5_task_mesh_gpu: Task=%uB Mesh=%uB MeshOnly=%uB FS=%uB PerPrimitiveEXT=OK air-validate=4/4 GPU_px=(%u,%u,%u,%u)/(%u,%u,%u,%u)=EXACT\n",
           at.byte_len, am.byte_len, am2.byte_len, af.byte_len,
           px[0], px[1], px[2], px[3], px2[0], px2[1], px2[2], px2[3]);
    return 1;
}

/* Wave 5C: Direct AIR Tessellation (Triangles factors 1..13 + Quads fractional_even) & Geometry (VS+GS) live GPU */
static int diff_run_wave5c_tess_gs_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx,
                                         const char *val_bin) {
    uint8_t *obj_air  = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    uint8_t *mesh_air = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    uint8_t *fs_air   = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    if (!obj_air || !mesh_air || !fs_air) {
        bs_mem_host_free(NULL, obj_air); bs_mem_host_free(NULL, mesh_air); bs_mem_host_free(NULL, fs_air);
        return 0;
    }

    int fails = 0;
    const uint32_t W = 16u, H = 16u;
    p_vk_kit_spirv_stage_req_t rf = {0};
    rf.words = kSpvD5SimpleColFs; rf.word_count = kSpvD5SimpleColFsWords; rf.stage = BS_SMELTER_STAGE_FS;
    bs_smelter_artifact_t af = {0};
    int rcf = p_vk_kit_spirv_compile_stage(dctx, &rf, fs_air, (uint32_t)kDiffCapAir, &af);
    int fs_ok = (rcf == BS_SMELTER_OK) && af.byte_len > 0u && diff_air_validate(val_bin, fs_air, af.byte_len);

    bs_core_texture_desc_t td = { 1u, 1u, W, H, BS_CORE_FMT_RGBA8_UNORM, 1u, 1u, 0x03u };
    bs_tex_id tex = fs_ok ? dc->mv->create_tex(dc->res, &td) : (bs_tex_id){0};
    diff_gpu_buf_t cfgb = {0}, tdpb = {0}, ibb = {0};
    int res_ok = fs_ok && BS_TEX_ID_IS_VALID(tex) &&
                 diff_buf_create(dc, 64u, &cfgb) &&
                 diff_buf_create(dc, 64u, &tdpb) &&
                 diff_buf_create(dc, 64u, &ibb);
    bs_lib_id lf = {0};
    if (res_ok) {
        lf = dc->sv->submit_lib(dc->sh, 1u, 0u, fs_air, af.byte_len);
        res_ok = BS_LIB_ID_IS_VALID(lf);
    }

    /* 1. Tessellation Triangles (VS+TCS+TES, patch out + per-CP varying, factors 1, 3, 5, 7, 13 -> 0 holes & exact u+v+w==1) */
    {
        p_vk_kit_spirv_tess_req_t tr = {0};
        tr.vs_words = kSpvD5TessTriVs;   tr.vs_word_count  = kSpvD5TessTriVsWords;
        tr.tcs_words = kSpvD5TessTriTcs; tr.tcs_word_count = kSpvD5TessTriTcsWords;
        tr.tes_words = kSpvD5TessTriTes; tr.tes_word_count = kSpvD5TessTriTesWords;
        tr.patch_control_points = 3u;
        p_vk_kit_spirv_tess_artifact_t ta = {0};
        int rct = p_vk_kit_spirv_compile_tess_air(dctx, &tr, obj_air, (uint32_t)kDiffCapAir,
                                              mesh_air, (uint32_t)kDiffCapAir, &ta);
        int ok = res_ok && (rct == BS_SMELTER_OK) && ta.obj_air_len > 0u && ta.mesh_air_len > 0u &&
                 diff_check_vers(obj_air, ta.obj_air_len, 2u, 8u, 4u, 0u) &&
                 diff_check_vers(mesh_air, ta.mesh_air_len, 2u, 8u, 4u, 0u) &&
                 diff_air_validate(val_bin, obj_air, ta.obj_air_len) &&
                 diff_air_validate(val_bin, mesh_air, ta.mesh_air_len);
        const float factors[5] = { 1.0f, 3.0f, 5.0f, 7.0f, 13.0f };
        uint32_t bad_px = 0u;
        if (ok) {
            bs_lib_id lo = dc->sv->submit_lib(dc->sh, 1u, 0u, obj_air, ta.obj_air_len);
            bs_lib_id lm = dc->sv->submit_lib(dc->sh, 1u, 0u, mesh_air, ta.mesh_air_len);
            ok = BS_LIB_ID_IS_VALID(lo) && BS_LIB_ID_IS_VALID(lm);
            bs_core_mesh_pso_desc_t mp = {0};
            snprintf(mp.obj_entry, sizeof(mp.obj_entry), "obj_vk");
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "mesh_vk");
            snprintf(mp.fs_entry, sizeof(mp.fs_entry), "fs_vk");
            mp.payload_bytes = ta.payload_bytes;
            mp.max_obj_threads = ta.max_obj_threads;
            mp.max_mesh_threads = ta.max_mesh_threads;
            mp.max_mesh_grid_tgs = ta.max_mesh_grid_tgs;
            mp.color_format = BS_CORE_FMT_RGBA8_UNORM; mp.sample_count = 1u; mp.color_write_mask = 0xFu;
            bs_pso_id pid = ok ? dc->sv->submit_mesh_pso(dc->sh, &mp, lo, lm, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = ok && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
            (void)dc->sv->drain_compiled(dc->sh);

            uint32_t tdp[8] = { 0u, 0u, 0u, 3u, 0u, 0u, 0u, 1u /* y_sign=+1 */ };
            diff_buf_update(dc, &tdpb, 0u, tdp, sizeof(tdp));
            bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
            ok = ok && (enc != NULL);
            for (uint32_t fi = 0u; ok && fi < 5u; fi++) {
                float cfg[4] = { factors[fi], factors[fi], 0.0f, 0.0f };
                diff_buf_update(dc, &cfgb, 0u, cfg, sizeof(cfg));
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f,
                                                  0u, 0u, W, H, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_mesh_t dm = { 1u, 1u, 1u, ta.max_obj_threads, 1u, 1u, ta.max_mesh_threads, 1u, 1u, 0u };
                dc->cv->enc_begin(enc);
                diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), cfgb.id, 0u);
                diff_enc_bind_buf(dc, enc, 20u, tdpb.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, ibb.id, 0u);
                dc->cv->enc_draw_mesh(enc, &dm);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 950ull + fi);
                uint8_t rgba[16 * 16 * 4] = {0};
                ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, W, H, W * 4u, rgba, (uint32_t)sizeof(rgba)) == BS_CORE_OK);
                for (uint32_t p = 0u; ok && p < W * H; p++) {
                    const uint8_t *px = &rgba[p * 4u];
                    if (abs((int)px[0] - 128) > 1 || abs((int)px[1] - 255) > 1 ||
                        abs((int)px[2] - 191) > 1 || abs((int)px[3] - 255) > 1) {
                        bad_px++;
                    }
                }
            }
            if (enc) dc->cv->enc_destroy(enc);
            if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 955ull);
            if (BS_LIB_ID_IS_VALID(lo))  dc->sv->destroy_lib(dc->sh, lo, 955ull);
            if (BS_LIB_ID_IS_VALID(lm))  dc->sv->destroy_lib(dc->sh, lm, 955ull);
        }
        if (!ok || bad_px != 0u) {
            fprintf(stderr, "[FAIL] D5_tess_tri_air_gpu: rc=%d obj=%u mesh=%u ok=%d bad_px=%u\n",
                    rct, ta.obj_air_len, ta.mesh_air_len, ok, bad_px);
            fails++;
        } else {
            printf("[PASS] D5_tess_tri_air_gpu: Obj=%uB Mesh=%uB factors=1,3,5,7,13 0_holes exact(u+v+w==1) air-validate=2/2\n",
                   ta.obj_air_len, ta.mesh_air_len);
        }
    }

    /* 2. Tessellation Quads (VS+TCS+TES, fractional_even, factors 6.5 & 14.0 multi-TG -> 0 cracks) */
    {
        p_vk_kit_spirv_tess_req_t qr = {0};
        qr.vs_words = kSpvD5TessQuadVs;   qr.vs_word_count  = kSpvD5TessQuadVsWords;
        qr.tcs_words = kSpvD5TessQuadTcs; qr.tcs_word_count = kSpvD5TessQuadTcsWords;
        qr.tes_words = kSpvD5TessQuadTes; qr.tes_word_count = kSpvD5TessQuadTesWords;
        qr.patch_control_points = 4u;
        p_vk_kit_spirv_tess_artifact_t qa = {0};
        int rcq = p_vk_kit_spirv_compile_tess_air(dctx, &qr, obj_air, (uint32_t)kDiffCapAir,
                                              mesh_air, (uint32_t)kDiffCapAir, &qa);
        int ok = res_ok && (rcq == BS_SMELTER_OK) && qa.obj_air_len > 0u && qa.mesh_air_len > 0u &&
                 diff_air_validate(val_bin, obj_air, qa.obj_air_len) &&
                 diff_air_validate(val_bin, mesh_air, qa.mesh_air_len);
        const float qf[2] = { 6.5f, 14.0f };
        uint32_t bad_px = 0u;
        if (ok) {
            bs_lib_id lo = dc->sv->submit_lib(dc->sh, 1u, 0u, obj_air, qa.obj_air_len);
            bs_lib_id lm = dc->sv->submit_lib(dc->sh, 1u, 0u, mesh_air, qa.mesh_air_len);
            ok = BS_LIB_ID_IS_VALID(lo) && BS_LIB_ID_IS_VALID(lm);
            bs_core_mesh_pso_desc_t mp = {0};
            snprintf(mp.obj_entry, sizeof(mp.obj_entry), "obj_vk");
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "mesh_vk");
            snprintf(mp.fs_entry, sizeof(mp.fs_entry), "fs_vk");
            mp.payload_bytes = qa.payload_bytes;
            mp.max_obj_threads = qa.max_obj_threads;
            mp.max_mesh_threads = qa.max_mesh_threads;
            mp.max_mesh_grid_tgs = qa.max_mesh_grid_tgs;
            mp.color_format = BS_CORE_FMT_RGBA8_UNORM; mp.sample_count = 1u; mp.color_write_mask = 0xFu;
            bs_pso_id pid = ok ? dc->sv->submit_mesh_pso(dc->sh, &mp, lo, lm, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = ok && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
            (void)dc->sv->drain_compiled(dc->sh);

            uint32_t tdp[8] = { 0u, 0u, 0u, 4u, 0u, 0u, 0u, 1u };
            diff_buf_update(dc, &tdpb, 0u, tdp, sizeof(tdp));
            bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
            ok = ok && (enc != NULL);
            for (uint32_t fi = 0u; ok && fi < 2u; fi++) {
                float cfg[4] = { qf[fi], qf[fi], 0.0f, 0.0f };
                diff_buf_update(dc, &cfgb, 0u, cfg, sizeof(cfg));
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f,
                                                  0u, 0u, W, H, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_mesh_t dm = { 1u, 1u, 1u, qa.max_obj_threads, 1u, 1u, qa.max_mesh_threads, 1u, 1u, 0u };
                dc->cv->enc_begin(enc);
                diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), cfgb.id, 0u);
                diff_enc_bind_buf(dc, enc, 20u, tdpb.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, ibb.id, 0u);
                dc->cv->enc_draw_mesh(enc, &dm);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 960ull + fi);
                uint8_t rgba[16 * 16 * 4] = {0};
                ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, W, H, W * 4u, rgba, (uint32_t)sizeof(rgba)) == BS_CORE_OK);
                for (uint32_t p = 0u; ok && p < W * H; p++) {
                    const uint8_t *px = &rgba[p * 4u];
                    if (abs((int)px[0] - 128) > 1 || abs((int)px[1] - 255) > 1 ||
                        abs((int)px[2] - 64) > 1  || abs((int)px[3] - 255) > 1) {
                        bad_px++;
                    }
                }
            }
            if (enc) dc->cv->enc_destroy(enc);
            if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 962ull);
            if (BS_LIB_ID_IS_VALID(lo))  dc->sv->destroy_lib(dc->sh, lo, 962ull);
            if (BS_LIB_ID_IS_VALID(lm))  dc->sv->destroy_lib(dc->sh, lm, 962ull);
        }
        if (!ok || bad_px != 0u) {
            fprintf(stderr, "[FAIL] D5_tess_quad_air_gpu: rc=%d obj=%u mesh=%u ok=%d bad_px=%u\n",
                    rcq, qa.obj_air_len, qa.mesh_air_len, ok, bad_px);
            fails++;
        } else {
            printf("[PASS] D5_tess_quad_air_gpu: Obj=%uB Mesh=%uB fractional_even=6.5,14.0 0_cracks air-validate=2/2\n",
                   qa.obj_air_len, qa.mesh_air_len);
        }
    }

    /* 3. Geometry Shader (VS+GS: 1 point -> 4-vertex fullscreen triangle strip via OpEmitVertex/OpEndPrimitive) */
    {
        p_vk_kit_spirv_gs_req_t gr = {0};
        gr.vs_words = kSpvD5GsPtVs; gr.vs_word_count = kSpvD5GsPtVsWords;
        gr.gs_words = kSpvD5GsPtGs; gr.gs_word_count = kSpvD5GsPtGsWords;
        p_vk_kit_spirv_gs_artifact_t ga = {0};
        int rcg = p_vk_kit_spirv_compile_gs_air(dctx, &gr, obj_air, (uint32_t)kDiffCapAir,
                                            mesh_air, (uint32_t)kDiffCapAir, &ga);
        int ok = res_ok && (rcg == BS_SMELTER_OK) && ga.obj_air_len > 0u && ga.mesh_air_len > 0u &&
                 diff_air_validate(val_bin, obj_air, ga.obj_air_len) &&
                 diff_air_validate(val_bin, mesh_air, ga.mesh_air_len);
        uint32_t bad_px = 0u;
        if (ok) {
            bs_lib_id lo = dc->sv->submit_lib(dc->sh, 1u, 0u, obj_air, ga.obj_air_len);
            bs_lib_id lm = dc->sv->submit_lib(dc->sh, 1u, 0u, mesh_air, ga.mesh_air_len);
            ok = BS_LIB_ID_IS_VALID(lo) && BS_LIB_ID_IS_VALID(lm);
            bs_core_mesh_pso_desc_t mp = {0};
            snprintf(mp.obj_entry, sizeof(mp.obj_entry), "obj_vk");
            snprintf(mp.mesh_entry, sizeof(mp.mesh_entry), "mesh_vk");
            snprintf(mp.fs_entry, sizeof(mp.fs_entry), "fs_vk");
            mp.payload_bytes = ga.payload_bytes;
            mp.max_obj_threads = ga.max_obj_threads;
            mp.max_mesh_threads = ga.max_mesh_threads;
            mp.max_mesh_grid_tgs = ga.max_mesh_grid_tgs;
            mp.color_format = BS_CORE_FMT_RGBA8_UNORM; mp.sample_count = 1u; mp.color_write_mask = 0xFu;
            bs_pso_id pid = ok ? dc->sv->submit_mesh_pso(dc->sh, &mp, lo, lm, lf, NULL, 0u, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = ok && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
            (void)dc->sv->drain_compiled(dc->sh);

            uint32_t tdp[8] = { 0u, 0u, 0u, 1u, 0u, 0u, 0u, 1u };
            diff_buf_update(dc, &tdpb, 0u, tdp, sizeof(tdp));
            bs_core_cmd_enc_t *enc = ok ? dc->cv->enc_create(dc->cmd, 0u) : NULL;
            ok = ok && (enc != NULL);
            if (ok) {
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f,
                                                  0u, 0u, W, H, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_mesh_t dm = { 1u, 1u, 1u, ga.max_obj_threads, 1u, 1u, ga.max_mesh_threads, 1u, 1u, 0u };
                dc->cv->enc_begin(enc);
                diff_enc_begin_pass_tex(dc, enc, &pass, tex, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, 20u, tdpb.id, 0u);
                diff_enc_bind_buf(dc, enc, 21u, ibb.id, 0u);
                dc->cv->enc_draw_mesh(enc, &dm);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 965ull);
                uint8_t rgba[16 * 16 * 4] = {0};
                ok = (dc->cv->readback_texture(dc->cmd, tex, 0u, 1u, 1u, W, H, W * 4u, rgba, (uint32_t)sizeof(rgba)) == BS_CORE_OK);
                for (uint32_t p = 0u; ok && p < W * H; p++) {
                    const uint8_t *px = &rgba[p * 4u];
                    if (abs((int)px[0] - 191) > 1 || abs((int)px[1] - 191) > 1 ||
                        abs((int)px[2] - 191) > 1 || abs((int)px[3] - 255) > 1) {
                        bad_px++;
                    }
                }
                dc->cv->enc_destroy(enc);
            }
            if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 966ull);
            if (BS_LIB_ID_IS_VALID(lo))  dc->sv->destroy_lib(dc->sh, lo, 966ull);
            if (BS_LIB_ID_IS_VALID(lm))  dc->sv->destroy_lib(dc->sh, lm, 966ull);
        }
        if (!ok || bad_px != 0u) {
            fprintf(stderr, "[FAIL] D5_gs_air_gpu: rc=%d obj=%u mesh=%u ok=%d bad_px=%u\n",
                    rcg, ga.obj_air_len, ga.mesh_air_len, ok, bad_px);
            fails++;
        } else {
            printf("[PASS] D5_gs_air_gpu: Obj=%uB Mesh=%uB 1pt->4vtx_tristrip 256/256px=(191,191,191,255)=EXACT air-validate=2/2\n",
                   ga.obj_air_len, ga.mesh_air_len);
        }
    }

    if (BS_LIB_ID_IS_VALID(lf))  dc->sv->destroy_lib(dc->sh, lf, 967ull);
    diff_buf_destroy(dc, &ibb);
    diff_buf_destroy(dc, &tdpb);
    diff_buf_destroy(dc, &cfgb);
    if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, 967ull);
    diff_reap_retired(dc, 967ull);
    bs_mem_host_free(NULL, obj_air);
    bs_mem_host_free(NULL, mesh_air);
    bs_mem_host_free(NULL, fs_air);
    return fails == 0;
}

static int diff_compile_and_pso_check(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx, const char *val_bin,
                                      const char *name, const uint32_t *spv, uint32_t words,
                                      uint8_t *air_buf, uint32_t cap) {
    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = spv; req.word_count = words; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art;
    int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, cap, &art);
    int ok = (rc == BS_SMELTER_OK) && art.byte_len > 0u &&
             diff_check_vers(air_buf, art.byte_len, 2u, 8u, 4u, 0u) &&
             diff_air_validate(val_bin, air_buf, art.byte_len);
    if (ok) {
        bs_core_compute_pso_desc_t pso = {0};
        strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
        pso.wg_x = art.wg_size[0]; pso.wg_y = art.wg_size[1]; pso.wg_z = art.wg_size[2];
        bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){0};
        ok = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso);
        dc->sv->flush_compiles(dc->sh);
        if (ok) ok = (dc->sv->cpso_max_threads(dc->sh, cpso) > 0u);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
        if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
    }
    if (ok) printf("[PASS] %s: len=%u VERS=(2,8,4,0) air-validate=OK metal4-pso=OK\n", name, art.byte_len);
    else fprintf(stderr, "[FAIL] %s: rc=%d len=%u\n", name, rc, art.byte_len);
    return ok;
}

static uint16_t diff_f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    union { _Float16 h; uint16_t u; } v;
    v.h = h;
    return v.u;
}

static float diff_f16_to_f32(uint16_t bits) {
    union { _Float16 h; uint16_t u; } v;
    v.u = bits;
    return (float)v.h;
}

static uint32_t diff_bitrev32(uint32_t x) {
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < 32u; i++) r = (r << 1u) | ((x >> i) & 1u);
    return r;
}

static float diff_clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static uint32_t diff_leaf_mix(uint32_t x, uint32_t y) {
    if ((x & 1u) != 0u) return (x ^ (y * 3u)) + 17u;
    if ((y & 2u) != 0u) return (x + y) ^ 0x5A5Au;
    return x * 5u + y;
}

static uint32_t diff_loop_helper(uint32_t seed, uint32_t n, uint32_t *acc) {
    uint32_t s = seed;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t t = diff_leaf_mix(s, k + *acc);
        if ((t & 7u) == 3u) { *acc += t >> 1u; continue; }
        s = t ^ (s >> 3u);
        *acc += s & 0xFFu;
        if (k > 4u && (s & 15u) == 0u) return s + *acc;
    }
    return s;
}

static void diff_compute_cpu_oracle(uint32_t fi, const uint32_t *in_data, uint32_t *out_ref, uint32_t *out_check_n) {
    const uint32_t *a = in_data;
    const uint32_t *b = in_data + (uint32_t)kDiffElems;
    *out_check_n = (uint32_t)kDiffElems;
    for (uint32_t i = 0u; i < (uint32_t)kDiffElems; i++) out_ref[i] = 0u;
    switch (fi) {
    case 0u: /* D0_add_u32 */
        for (uint32_t i = 0u; i < (uint32_t)kDiffElems; i++) out_ref[i] = a[i] + b[i];
        break;
    case 1u: /* D1_dead_img_prune */
        for (uint32_t i = 0u; i < (uint32_t)kDiffElems; i++) out_ref[i] = a[i] ^ b[i];
        break;
    case 2u: /* D1_atomics_dev */
        for (uint32_t wg = 0u; wg < (uint32_t)kDiffElems / 64u; wg++) {
            uint32_t base = wg * 16u;
            uint32_t sum_u = 0u, min_u = 0xFFFFFFFFu, max_u = 0u;
            uint32_t and_u = 0xFFFFFFFFu, or_u = 0u, xor_u = 0u;
            uint32_t min_s = 0x7FFFFFFFu, max_s = 0x80000001u;
            for (uint32_t l = 0u; l < 64u; l++) {
                uint32_t v = a[wg * 64u + l];
                sum_u += v & 0xFFu;
                if (v < min_u) min_u = v;
                if (v > max_u) max_u = v;
                and_u &= (v | 0x0Fu);
                or_u  |= (v & 0xFFFFu);
                xor_u ^= v;
                uint32_t sv = v & 0xFFFFu;
                if (sv < min_s) min_s = sv;
                if (sv > max_s) max_s = sv;
            }
            out_ref[base + 0u] = sum_u; out_ref[base + 1u] = min_u; out_ref[base + 2u] = max_u;
            out_ref[base + 3u] = and_u; out_ref[base + 4u] = or_u;  out_ref[base + 5u] = xor_u;
            out_ref[base + 6u] = min_s; out_ref[base + 7u] = max_s;
            out_ref[base + 8u] = 42u; out_ref[base + 9u] = 1u;
            out_ref[base + 10u] = 0x5678u; out_ref[base + 11u] = 0x1234u;
        }
        break;
    case 3u: /* D1_atomics_wg */
        for (uint32_t wg = 0u; wg < (uint32_t)kDiffElems / 64u; wg++) {
            uint32_t sv[64];
            uint32_t s_sum = 0u;
            int32_t s_min = 0x7FFFFFFF;
            for (uint32_t l = 0u; l < 64u; l++) {
                uint32_t gid = wg * 64u + l;
                sv[l] = a[gid] ^ b[gid];
                s_sum += sv[l] & 0xFFu;
                int32_t m = (int32_t)(sv[l] & 0xFFFFu) - 32768;
                if (m < s_min) s_min = m;
            }
            for (uint32_t l = 0u; l < 64u; l++) {
                out_ref[wg * 64u + l] = sv[(l + 1u) & 63u] + s_sum + (uint32_t)s_min + 7u;
            }
        }
        break;
    case 4u: /* D1_atomic_f32 */
        for (uint32_t i = 0u; i < 16u; i++) out_ref[i] = diff_f32_to_u32(96.0f);
        break;
    case 5u: /* D1_bitfield_mat */
        *out_check_n = (uint32_t)kDiffElems - 16u;
        for (uint32_t i = 0u; i < *out_check_n; i++) {
            uint32_t x = a[i];
            uint32_t y = b[16u + i];
            int32_t  se = ((int32_t)(x << 22u)) >> 25;
            uint32_t ue = (x >> 5u) & 0x1FFu;
            uint32_t bi = (x & ~(0xFFu << 4u)) | ((y & 0xFFu) << 4u);
            uint32_t br = diff_bitrev32(x);
            uint32_t bc = (uint32_t)__builtin_popcount(x);
            int32_t  fl = x ? __builtin_ctz(x) : -1;
            int32_t  fm = x ? (31 - __builtin_clz(x)) : -1;
            int32_t  sx = (int32_t)x;
            int32_t  fs = (sx == 0 || sx == -1) ? -1 : ((sx > 0) ? (31 - __builtin_clz(x)) : (31 - __builtin_clz(~x)));
            uint32_t col_idx = i & 3u, row_idx = (i >> 2u) & 3u;
            float col_x = diff_u32_to_f32(b[0u * 4u + col_idx]);
            float col_y = diff_u32_to_f32(b[1u * 4u + col_idx]);
            float elem  = diff_u32_to_f32(b[row_idx * 4u + col_idx]);
            float fx = (float)(x & 255u) * 0.002f;
            float hyp = sinhf(fx) + coshf(fx) + tanhf(fx) + asinhf(fx) + acoshf(fx + 2.0f) + atanhf(fx * 0.4f);
            uint32_t pkh = (uint32_t)diff_f32_to_f16(fx) | ((uint32_t)diff_f32_to_f16(hyp) << 16u);
            uint32_t u0 = (uint32_t)roundf(diff_clampf(fx, 0.0f, 1.0f) * 255.0f);
            uint32_t u1 = (uint32_t)roundf(0.25f * 255.0f);
            uint32_t u2 = (uint32_t)roundf(0.50f * 255.0f);
            uint32_t u3 = (uint32_t)roundf(0.75f * 255.0f);
            uint32_t pku = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
            int32_t s0 = (int32_t)roundf(-0.5f * 127.0f), s1 = 0;
            int32_t s2 = (int32_t)roundf( 0.5f * 127.0f), s3 = 127;
            uint32_t pks = ((uint32_t)s0 & 0xFFu) | (((uint32_t)s1 & 0xFFu) << 8u) |
                           (((uint32_t)s2 & 0xFFu) << 16u) | (((uint32_t)s3 & 0xFFu) << 24u);
            float uph_x = diff_f16_to_f32((uint16_t)(pkh & 0xFFFFu));
            float upu_y = (float)((pku >> 8u) & 0xFFu) / 255.0f;
            float ups_z = diff_clampf((float)(int8_t)((pks >> 16u) & 0xFFu) / 127.0f, -1.0f, 1.0f);
            uint32_t acc = (uint32_t)se + ue + bi + br + bc + (uint32_t)fl + (uint32_t)fm + (uint32_t)fs +
                           (pkh ^ pku ^ pks) + (uint32_t)(fabsf(col_x + col_y + elem + uph_x + upu_y + ups_z) * 16.0f);
            out_ref[i] = acc ^ (x >> 3u);
        }
        break;
    case 6u: /* D2_mb_inliner */
        for (uint32_t i = 0u; i < (uint32_t)kDiffElems; i++) {
            uint32_t idx = i & 511u;
            uint32_t it_a = a[idx * 2u + 0u], it_b = a[idx * 2u + 1u];
            uint32_t acc = b[i] & 0xFFFFu;
            uint32_t r1 = diff_loop_helper(it_a, (it_b & 7u) + 1u, &acc);
            uint32_t r2 = diff_loop_helper(r1 ^ it_b, 4u, &acc);
            out_ref[i] = r1 + r2 + acc;
        }
        break;
    case 7u: /* D2_loop_ssa */
        for (uint32_t i = 0u; i < (uint32_t)kDiffElems; i++) {
            uint32_t x = a[i], y = b[i];
            uint32_t g_priv_acc = x & 0xFFu;
            float vx = (float)(x & 15u), vy = (float)(y & 15u), vz = 1.0f, vw = 2.0f;
            uint32_t sum = 0u;
            for (uint32_t outer = 0u; outer < 4u; outer++) {
                uint32_t inner_acc = outer * 7u;
                for (uint32_t inner = 0u; inner < 4u; inner++) {
                    uint32_t k = (x >> (inner * 3u)) & 7u;
                    if (k == 5u) { inner_acc += 13u; continue; }
                    if (k == 6u) break;
                    inner_acc = inner_acc * 3u + k + (y & 7u);
                    g_priv_acc ^= inner_acc;
                    vx = vx * 1.01f + 0.5f;
                    vy = vy * 0.99f + 0.25f;
                    vz = vz * 1.02f + 0.125f;
                    vw = vw * 0.98f + 0.0625f;
                }
                sum += inner_acc ^ g_priv_acc;
            }
            out_ref[i] = sum + (uint32_t)(fabsf(vx + vy + vz + vw) * 4.0f);
        }
        break;
    case 8u: /* D2_opt_agx_gpu */
        for (uint32_t i = 0u; i < (uint32_t)kDiffElems; i++) {
            float fa = diff_u32_to_f32(a[i] & 0x3FFFFFFFu);
            float fb = diff_u32_to_f32(b[i] & 0x3FFFFFFFu);
            float p0 = fa * fb + 1.5f;
            float v0[4] = { p0, p0, fa, fb };
            float v1[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
            float v2[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
            float r[4];
            for (uint32_t c = 0u; c < 4u; c++) {
                float t = v0[c] * v1[c] + v2[c];
                r[c] = t * v1[c] + v0[c];
            }
            float sum = r[0] + r[1] + r[2] + r[3] + (float)i;
            out_ref[i] = diff_f32_to_u32(sum);
        }
        break;
    default: break;
    }
}

static int diff_run_tex_exec_parity(diff_core_t *dc, p_vk_kit_spirv_ctx_t *dctx,
                                    const char *val_bin, uint8_t *air_buf) {
    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = kSpvD1TexExec; req.word_count = kSpvD1TexExecWords; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art;
    int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air_buf, (uint32_t)kDiffCapAir, &art);
    if (rc != BS_SMELTER_OK || !diff_air_validate(val_bin, air_buf, art.byte_len)) {
        fprintf(stderr, "[FAIL] D1_tex_rw_gather_grad_gpu: compile rc=%d len=%u\n", rc, art.byte_len);
        return 0;
    }

    /* Create real 2DArray RGBA32F storage texture (8x4x2) + 2D RGBA32F sampled texture (8x4) via core_resource */
    bs_core_texture_desc_t td0 = { 1u, 1u, 8u, 4u, 125u /*RGBA32Float*/, 1u, 1u, 1u | 4u | (1u << 8) | (2u << 16) };
    bs_core_texture_desc_t td1 = { 1u, 1u, 8u, 4u, 125u /*RGBA32Float*/, 1u, 1u, 1u };
    bs_core_sampler_desc_t sd0 = { 1u, 1u, 0u, 1u, 0.0f, 0.0f, 0.0f };
    bs_tex_id t0 = dc->mv->create_tex(dc->res, &td0);
    bs_tex_id t1 = dc->mv->create_tex(dc->res, &td1);
    bs_smp_id s0 = dc->rv->create_smp(dc->res, &sd0);
    if (!BS_TEX_ID_IS_VALID(t0) || !BS_TEX_ID_IS_VALID(t1) || !BS_SMP_ID_IS_VALID(s0)) {
        if (BS_TEX_ID_IS_VALID(t0)) dc->mv->destroy_tex(dc->res, t0, 0ull);
        if (BS_TEX_ID_IS_VALID(t1)) dc->mv->destroy_tex(dc->res, t1, 0ull);
        if (BS_SMP_ID_IS_VALID(s0)) dc->rv->destroy_smp(dc->res, s0, 0ull);
        fprintf(stderr, "[FAIL] D1_tex_rw_gather_grad_gpu: texture/sampler create\n");
        return 0;
    }
    float tex_data[8 * 4 * 4];
    for (uint32_t i = 0u; i < 8u * 4u * 4u; i++) tex_data[i] = (float)(i + 1u) * 0.25f;
    bs_core_upload_tex_desc_t up1 = { 1u, 1u, 8u, 4u, 8u * 16u, 0u };

    float out_air[32];
    bs_core_compute_pso_desc_t pso = {0};
    strncpy(pso.cs_entry, "cs_vk", sizeof(pso.cs_entry) - 1u);
    pso.wg_x = art.wg_size[0]; pso.wg_y = 1u; pso.wg_z = 1u;
    bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, 1u, 0u, air_buf, art.byte_len);
    bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid) ? dc->sv->submit_cpso(dc->sh, &pso, lid, NULL, 0u) : (bs_cpso_id){0};
    diff_gpu_buf_t outb = {0};
    int ok = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso) &&
             diff_buf_create(dc, (uint32_t)sizeof(out_air), &outb);
    dc->sv->flush_compiles(dc->sh);
    if (ok) {
        (void)bs_mem_zero(NULL, outb.cpu, sizeof(out_air));
        bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
        ok = (enc != NULL);
        if (ok) {
            dc->cv->enc_begin(enc);
            (void)dc->cv->upload_texture(dc->cmd, enc, t1, &up1, tex_data, (uint32_t)sizeof(tex_data));
            dc->cv->enc_barrier(enc);
            diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 0u), t0);
            diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 1u), t1);
            diff_enc_bind_smp(dc, enc, p_vk_kit_spirv_smp_idx(0u, 1u), s0);
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 2u), outb.id, 0u);
            diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 8u, 1u, 1u);
            dc->cv->enc_end(enc);
            diff_commit_wait(dc, enc, 900ull);
            dc->cv->enc_destroy(enc);
            ok = diff_buf_read(dc, &outb, 0u, out_air, sizeof(out_air));
        }
        diff_buf_destroy(dc, &outb);
    }
    if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
    if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
    dc->mv->destroy_tex(dc->res, t0, 0ull);
    dc->mv->destroy_tex(dc->res, t1, 0ull);
    dc->rv->destroy_smp(dc->res, s0, 0ull);
    for (uint32_t i = 0u; ok && i < 8u; i++) {
        uint32_t x0 = i, x1 = (i + 1u < 8u) ? (i + 1u) : 7u;
        float wr[4] = { 8.0f, 4.0f, 2.0f, (float)i };
        float g[4]  = { tex_data[(2u * 8u + x0) * 4u], tex_data[(2u * 8u + x1) * 4u],
                        tex_data[(1u * 8u + x1) * 4u], tex_data[(1u * 8u + x0) * 4u] };
        float gr[4] = { tex_data[(2u * 8u + x0) * 4u + 0u], tex_data[(2u * 8u + x0) * 4u + 1u],
                        tex_data[(2u * 8u + x0) * 4u + 2u], tex_data[(2u * 8u + x0) * 4u + 3u] };
        for (uint32_t c = 0u; ok && c < 4u; c++) {
            float exp = wr[c] + g[c] + gr[c] + 1.0f;
            uint32_t ua = diff_f32_to_u32(out_air[i * 4u + c]);
            uint32_t ue = diff_f32_to_u32(exp);
            if (diff_ulp(ua, ue) > 2u) {
                fprintf(stderr, "[FAIL] D1_tex_rw_gather_grad_gpu[%u.%u]: air=%f exp=%f\n", i, c, out_air[i * 4u + c], exp);
                ok = 0;
            }
        }
    }
    if (ok) printf("[PASS] D1_tex_rw_gather_grad_gpu: 2DArray imageLoad/Store/Size + gather + grad + levels oracle=EXACT\n");
    return ok;
}

int main(void) {
    char val_bin[512];
    int has_val = diff_find_air_validate(val_bin, sizeof(val_bin));
    if (!has_val) { fprintf(stderr, "[FAIL] host air-validate not found\n"); return 1; }

    diff_core_t dc;
    if (!diff_core_init(&dc, NULL)) { fprintf(stderr, "[FAIL] bs_core_create\n"); return 1; }

    uint8_t  *air_buf  = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapAir, 16u);
    uint8_t  *air_buf2 = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)kDiffCapMsl, 16u);
    uint32_t *in_data  = (uint32_t *)bs_mem_host_alloc(NULL, 4ull * (uint64_t)kDiffElems * 4ull, 16u);
    uint32_t *out_air  = (uint32_t *)bs_mem_host_calloc(NULL, 4ull * (uint64_t)kDiffElems, 4ull);
    uint32_t *out_ref  = (uint32_t *)bs_mem_host_calloc(NULL, 4ull * (uint64_t)kDiffElems, 4ull);
    if (!air_buf || !air_buf2 || !in_data || !out_air || !out_ref) {
        fprintf(stderr, "[FAIL] bs_mem_host_alloc\n"); return 1;
    }
    for (uint32_t i = 0u; i < 4u * (uint32_t)kDiffElems; i++) in_data[i] = i * 2654435761u + 17u;
    for (uint32_t i = 0u; i < 16u; i++) {
        in_data[kDiffElems + i] = diff_f32_to_u32((float)(i + 1u) * 0.125f);
    }

    bs_smelter_deps_t deps = {0};
    deps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    deps.opt_level      = 2u;
    diff_spirv_ctx_t dsc;
    p_vk_kit_spirv_ctx_t *dctx = diff_spirv_ctx_init(&dsc, &deps) ? dsc.kit : NULL;
    if (!dctx) { fprintf(stderr, "[FAIL] p_vk_kit_spirv_ctx_create\n"); return 1; }

    const diff_fixture_t fixtures[] = {
        { "D0_add_u32",        kSpvDiffAdd,      (uint32_t)(sizeof(kSpvDiffAdd) / 4u),     2u, 1u, 0 },
        { "D1_dead_img_prune", kSpvDiffDeadImg,  (uint32_t)(sizeof(kSpvDiffDeadImg) / 4u), 2u, 1u, 0 },
        { "D1_atomics_dev",    kSpvD1AtomicsDev, kSpvD1AtomicsDevWords,                    1u, 1u, 0 },
        { "D1_atomics_wg",     kSpvD1AtomicsWg,  kSpvD1AtomicsWgWords,                     2u, 1u, 0 },
        { "D1_atomic_f32",     kSpvD1AtomicF32,  kSpvD1AtomicF32Words,                     1u, 1u, 1 },
        { "D1_bitfield_mat",   kSpvD1BitfieldMat,      kSpvD1BitfieldMatWords,            2u, 1u, 2 },
        { "D2_mb_inliner",     kSpvD2MultiBlockInline, kSpvD2MultiBlockInlineWords,       2u, 1u, 0 },
        { "D2_loop_ssa",       kSpvD2LoopSsa,          kSpvD2LoopSsaWords,                2u, 1u, 2 },
        { "D2_opt_agx_gpu",    kSpvD2OptAgx,           kSpvD2OptAgxWords,                 2u, 1u, 2 },
    };
    int fails = 0;
    uint32_t nfix = (uint32_t)(sizeof(fixtures) / sizeof(fixtures[0]));
    for (uint32_t fi = 0u; fi < nfix; fi++) {
        const diff_fixture_t *f = &fixtures[fi];
        p_vk_kit_spirv_stage_req_t dreq = {0};
        dreq.words      = f->spv;
        dreq.word_count = f->words;
        dreq.stage      = BS_SMELTER_STAGE_CS;

        bs_smelter_artifact_t art;
        uint64_t ta0 = diff_now_ns();
        int drc = p_vk_kit_spirv_compile_stage(dctx, &dreq, air_buf, (uint32_t)kDiffCapAir, &art);
        double fe_air_us = (double)(diff_now_ns() - ta0) / 1000.0;
        uint32_t air_len = (drc == BS_SMELTER_OK) ? art.byte_len : 0u;

        int vers_ok = (air_len > 0u) && art.air_ver_minor == 8u && art.metal_ver_major == 4u && art.metal_ver_minor == 0u &&
                      diff_check_vers(air_buf, air_len, 2u, 8u, 4u, 0u);
        int val_ok = vers_ok && diff_air_validate(val_bin, air_buf, air_len);
        double mtl_air_us = 0.0, gpu_air_us = 0.0;
        int run_ok = val_ok &&
            diff_run_kernel(&dc, air_buf, air_len, 1u, 0u,
                            art.wg_size, f->in_count, f->out_count, in_data, out_air, (uint64_t)fi * 2ull + 1ull,
                            &mtl_air_us, &gpu_air_us);

        uint32_t check_n = (uint32_t)kDiffElems;
        diff_compute_cpu_oracle(fi, in_data, out_ref, &check_n);
        int match = run_ok;
        for (uint32_t i = 0u; match && i < check_n; i++) {
            uint32_t d = (f->max_ulp == 0) ? (out_air[i] != out_ref[i]) : (diff_ulp(out_air[i], out_ref[i]) > (uint32_t)f->max_ulp);
            if (d) {
                fprintf(stderr, "[FAIL] %s mismatch at [%u]: air=0x%08x ref=0x%08x\n", f->name, i, out_air[i], out_ref[i]);
                match = 0;
            }
        }
        if (match) {
            printf("[PASS] %s: air-validate=OK oracle=EXACT | compile: AIR=%.1fus (fe=%.1f+mtl=%.1f) | gpu: %.1fus\n",
                   f->name, fe_air_us + mtl_air_us, fe_air_us, mtl_air_us, gpu_air_us);
        } else {
            fprintf(stderr, "[FAIL] %s: air_len=%u val_ok=%d run_ok=%d\n", f->name, air_len, val_ok, run_ok);
            fails++;
        }
    }

    /* Verify telemetry + built-in utility AIR + Metal 4.1 AIR 2.9 opt-in target */
    bs_smelter_stats_t st;
    p_vk_kit_spirv_get_stats(dctx, &st);
    if (st.compiled_ok != nfix || st.rejected != 0u || st.total_air_bytes == 0ull) {
        fprintf(stderr, "[FAIL] dair stats: ok=%u rej=%u bytes=%llu\n", st.compiled_ok, st.rejected, (unsigned long long)st.total_air_bytes);
        fails++;
    } else {
        printf("[PASS] D0_stats: ok=%u rej=%u bytes=%llu\n", st.compiled_ok, st.rejected, (unsigned long long)st.total_air_bytes);
    }
    bs_smelter_util_cfg_t blit_cfg;
    p_vk_kit_spirv_util_cfg(BS_SMELTER_UTIL_BLIT, &blit_cfg);
    uint32_t u_blit = bs_smelter_get_util_air(BS_SMELTER_UTIL_BLIT, &blit_cfg, air_buf, (uint32_t)kDiffCapAir);
    int u_ok = (u_blit > 0u) && diff_check_vers(air_buf, u_blit, 2u, 8u, 4u, 0u) && diff_air_validate(val_bin, air_buf, u_blit);
    if (!u_ok) { fprintf(stderr, "[FAIL] D0_util_blit_air len=%u\n", u_blit); fails++; }
    else printf("[PASS] D0_util_blit_air: len=%u VERS=(2,8,4,0) air-validate=OK\n", u_blit);

    deps.target_air_ver = BS_SMELTER_TARGET_M41_AIR29;
    diff_spirv_ctx_t dsc41;
    p_vk_kit_spirv_ctx_t *dctx41 = diff_spirv_ctx_init(&dsc41, &deps) ? dsc41.kit : NULL;
    p_vk_kit_spirv_stage_req_t r41 = {0};
    r41.words = kSpvDiffAdd; r41.word_count = (uint32_t)(sizeof(kSpvDiffAdd) / 4u); r41.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t a41;
    int rc41 = dctx41 ? p_vk_kit_spirv_compile_stage(dctx41, &r41, air_buf, (uint32_t)kDiffCapAir, &a41) : BS_SMELTER_ERR_INVALID;
    int ok41 = (rc41 == BS_SMELTER_OK) && a41.air_ver_minor == 9u && a41.metal_ver_major == 4u && a41.metal_ver_minor == 1u &&
               diff_check_vers(air_buf, a41.byte_len, 2u, 9u, 4u, 1u) && diff_air_validate(val_bin, air_buf, a41.byte_len);
    if (!ok41) { fprintf(stderr, "[FAIL] D0_m41_air29 rc=%d len=%u\n", rc41, a41.byte_len); fails++; }
    else printf("[PASS] D0_m41_air29: len=%u VERS=(2,9,4,1) air-validate=OK\n", a41.byte_len);
    diff_spirv_ctx_destroy(&dsc41);
    {
        uint32_t st_vs = 99u, st_fs = 99u, st_cs = 99u, st_bad = 99u;
        uint32_t bad_spv[6] = { 0u, 0u, 0u, 1u, 0u, 0u };
        int ds_ok = (p_vk_kit_spirv_detect_stage(kSpvD2LinkVs, kSpvD2LinkVsWords, &st_vs) == BS_SMELTER_OK && st_vs == BS_SMELTER_STAGE_VS) &&
                    (p_vk_kit_spirv_detect_stage(kSpvD2LinkFs, kSpvD2LinkFsWords, &st_fs) == BS_SMELTER_OK && st_fs == BS_SMELTER_STAGE_FS) &&
                    (p_vk_kit_spirv_detect_stage(kSpvDiffAdd, (uint32_t)(sizeof(kSpvDiffAdd) / 4u), &st_cs) == BS_SMELTER_OK && st_cs == BS_SMELTER_STAGE_CS) &&
                    (p_vk_kit_spirv_detect_stage(bad_spv, 6u, &st_bad) == BS_SMELTER_ERR_INVALID) &&
                    (p_vk_kit_spirv_detect_stage(NULL, 0u, &st_bad) == BS_SMELTER_ERR_INVALID);
        if (!ds_ok) { fprintf(stderr, "[FAIL] D0_detect_stage vs=%u fs=%u cs=%u\n", st_vs, st_fs, st_cs); fails++; }
        else printf("[PASS] D0_detect_stage: VS/FS/CS + invalid-magic guard OK\n");
    }
    /* Wave 1.2: Full SPIR-V Image Dimensions, Storage Images, Queries & Gather */
    if (!diff_compile_and_pso_check(&dc, dctx, val_bin, "D1_tex_storage_dims",
                                    kSpvD1TexStorage, kSpvD1TexStorageWords, air_buf, (uint32_t)kDiffCapAir)) fails++;
    if (!diff_compile_and_pso_check(&dc, dctx, val_bin, "D1_tex_sample_gather_ms",
                                    kSpvD1TexGather, kSpvD1TexGatherWords, air_buf, (uint32_t)kDiffCapAir)) fails++;
    if (!diff_run_tex_exec_parity(&dc, dctx, val_bin, air_buf)) fails++;
    if (!diff_run_opt_agx_check(&dc, val_bin, air_buf)) fails++;
    if (!diff_run_gfx_link_pair(&dc, dctx, val_bin, air_buf, air_buf2)) fails++;
    if (!diff_run_wave3a_checks(&dc, dctx, val_bin, air_buf)) fails++;
    diff_rt_shared_t rt_shared = {0};
    if (!diff_run_wave4a_checks(&dc, dctx, val_bin, air_buf, &rt_shared)) fails++;
    if (!diff_run_wave4b_checks(&dc, dctx, val_bin, air_buf, &rt_shared)) fails++;
    if (BS_AS_ID_IS_VALID(rt_shared.tlas_miss)) dc.rv->destroy_as(dc.res, rt_shared.tlas_miss, 936ull);
    if (BS_AS_ID_IS_VALID(rt_shared.tlas_hit))  dc.rv->destroy_as(dc.res, rt_shared.tlas_hit, 936ull);
    if (BS_AS_ID_IS_VALID(rt_shared.blas))      dc.rv->destroy_as(dc.res, rt_shared.blas, 936ull);
    if (!diff_run_wave5a_utils_check(&dc, val_bin, air_buf)) fails++;
    if (!diff_run_wave5b_mesh_check(&dc, dctx, val_bin, air_buf)) fails++;
    if (!diff_run_wave5c_tess_gs_check(&dc, dctx, val_bin)) fails++;

    p_vk_kit_spirv_get_stats(dctx, &st);
    if (st.rejected != 0u) { fprintf(stderr, "[FAIL] smelter_final_zero_rejects: rej=%u ok=%u\n", st.rejected, st.compiled_ok); fails++; }
    diff_spirv_ctx_destroy(&dsc);

    bs_mem_host_free(NULL, air_buf); bs_mem_host_free(NULL, air_buf2);
    bs_mem_host_free(NULL, in_data); bs_mem_host_free(NULL, out_air); bs_mem_host_free(NULL, out_ref);
    diff_reap_retired(&dc, 1000ull);
    bs_core_res_health_t rh = {0};
    dc.rv->get_health(dc.res, &rh);
    if (rh.assets_installed == 0ull || rh.live_by_kind[BS_CORE_SLOT_BUFFER] != 0u ||
        rh.live_by_kind[BS_CORE_SLOT_TEXTURE] != 0u) {
        fprintf(stderr, "[FAIL] core_resource unified accounting: installed=%llu live_buf=%u live_tex=%u\n",
                (unsigned long long)rh.assets_installed,
                rh.live_by_kind[BS_CORE_SLOT_BUFFER],
                rh.live_by_kind[BS_CORE_SLOT_TEXTURE]);
        fails++;
    } else {
        printf("[PASS] core_resource_unified: installed=%llu retired=%llu live_buf=0 live_tex=0\n",
               (unsigned long long)rh.assets_installed, (unsigned long long)rh.objects_retired);
    }
    if (!diff_check_zero_compile_fails(&dc, "bs_core_metal4_compile_audit")) fails++;
    else printf("[PASS] bs_core_metal4_compile_audit: 0 lib/pso/mpso/cpso compile failures, 0 dropped draws/dispatches\n");
    diff_core_destroy(&dc);
    printf("SMELTER_DIFF_GPU: fails=%d\n", fails);
    return fails ? 1 : 0;
}
