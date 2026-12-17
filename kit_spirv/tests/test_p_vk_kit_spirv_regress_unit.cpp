/*
 * Blacksmith/smelter/tests/test_smelter_regress_unit.cpp
 * Pure public-API (bs_smelter.h) regression suite for forge_directair.
 * Zero private src/ headers, zero cross-engine leaks.
 */
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_mem_cpp.hpp"
#include "p_vk_kit_spirv_diff_harness.h"

struct TestSpirvCtx {
    diff_spirv_ctx_t sc = {};
    explicit TestSpirvCtx(const bs_smelter_deps_t *d) { diff_spirv_ctx_init(&sc, d); }
    ~TestSpirvCtx() { diff_spirv_ctx_destroy(&sc); }
    operator p_vk_kit_spirv_ctx_t *() const { return sc.kit; }
    explicit operator bool() const { return sc.kit != nullptr; }
};

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
static int g_fails = 0;

#define CHECK(cond, name, fmt, ...) do { \
    if (cond) { \
        std::printf("[PASS] %s\n", name); \
    } else { \
        std::fprintf(stderr, "[FAIL] %s: " fmt "\n", name, ##__VA_ARGS__); \
        g_fails++; \
    } \
} while (0)

struct SpvBuf {
    uint32_t w[1024] = {};
    uint32_t n = 0u;
    uint32_t bound = 0u;
};

static void spv_begin(SpvBuf *b, uint32_t bound) {
    *b = {};
    b->w[0] = 0x07230203u;
    b->w[1] = 0x00010000u;
    b->w[2] = 0u;
    b->w[3] = bound;
    b->w[4] = 0u;
    b->n = 5u;
    b->bound = bound;
}

static void spv_op(SpvBuf *b, uint16_t op, const uint32_t *args, uint16_t nargs) {
    uint16_t wc = (uint16_t)(1u + nargs);
    b->w[b->n++] = ((uint32_t)wc << 16u) | (uint32_t)op;
    for (uint16_t i = 0u; i < nargs; i++) b->w[b->n++] = args[i];
}

static void spv_emit(SpvBuf &b, uint16_t op, std::initializer_list<uint32_t> args) {
    b.w[b.n++] = ((uint32_t)(1u + args.size()) << 16u) | (uint32_t)op;
    for (uint32_t v : args) b.w[b.n++] = v;
}

static int compile_strict(const SpvBuf &spv, uint32_t stage, char *err_out, size_t err_cap) {
    bs_smelter_deps_t sd = {};
    sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
    sd.opt_level = 2u;
    sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    TestSpirvCtx ctx(&sd);
    bs_mem::Vec<uint8_t> air(131072);
    p_vk_kit_spirv_stage_req_t req = {};
    req.words = spv.w; req.word_count = spv.n; req.stage = stage;
    if (stage == BS_SMELTER_STAGE_FS) req.fs_att_class[0] = 1u;
    bs_smelter_artifact_t art = {};
    int rc = p_vk_kit_spirv_compile_stage(ctx, &req, air.data(), (uint32_t)air.size(), &art);
    if (err_out && err_cap) {
        err_out[0] = '\0';
        p_vk_kit_spirv_format_reject_stats(ctx, err_out, (uint32_t)err_cap);
    }
    return (rc == BS_SMELTER_OK && art.byte_len > 4u && bs_mem_cmp(air.data(), "MTLB", 4u) == 0)
        ? BS_SMELTER_OK : (rc == BS_SMELTER_OK ? BS_SMELTER_ERR_REJECTED : rc);
}

static void build_spv_pull_vs(SpvBuf *b, int with_ubo, uint32_t ubo_set, uint32_t ubo_bind) {
    spv_begin(b, 32u);
    uint32_t cap[] = { 1u }; spv_op(b, 17u, cap, 1u);
    uint32_t mm[]  = { 0u, 1u }; spv_op(b, 14u, mm, 2u);
    uint32_t ep[]  = { 0u, 4u, 0x6E69616Du, 0u, 11u, 15u }; spv_op(b, 15u, ep, 6u);
    uint32_t d_pos[] = { 11u, 11u, 0u }; spv_op(b, 71u, d_pos, 3u);
    uint32_t d_in0[] = { 15u, 30u, 0u }; spv_op(b, 71u, d_in0, 3u);
    if (with_ubo) {
        uint32_t d_blk[] = { 20u, 2u }; spv_op(b, 71u, d_blk, 2u);
        uint32_t d_off[] = { 20u, 0u, 35u, 0u }; spv_op(b, 72u, d_off, 4u);
        uint32_t d_set[] = { 22u, 34u, ubo_set }; spv_op(b, 71u, d_set, 3u);
        uint32_t d_bnd[] = { 22u, 33u, ubo_bind }; spv_op(b, 71u, d_bnd, 3u);
    }
    uint32_t tv[]  = { 2u }; spv_op(b, 19u, tv, 1u);
    uint32_t tfn[] = { 3u, 2u }; spv_op(b, 33u, tfn, 2u);
    uint32_t tf[]  = { 6u, 32u }; spv_op(b, 22u, tf, 2u);
    uint32_t tv4[] = { 7u, 6u, 4u }; spv_op(b, 23u, tv4, 3u);
    uint32_t po[]  = { 10u, 3u, 7u }; spv_op(b, 32u, po, 3u);
    uint32_t vo[]  = { 10u, 11u, 3u }; spv_op(b, 59u, vo, 3u);
    uint32_t pi[]  = { 14u, 1u, 7u }; spv_op(b, 32u, pi, 3u);
    uint32_t vi[]  = { 14u, 15u, 1u }; spv_op(b, 59u, vi, 3u);
    if (with_ubo) {
        uint32_t ts[]  = { 20u, 7u }; spv_op(b, 30u, ts, 2u);
        uint32_t pu[]  = { 21u, 2u, 20u }; spv_op(b, 32u, pu, 3u);
        uint32_t vu[]  = { 21u, 22u, 2u }; spv_op(b, 59u, vu, 3u);
        uint32_t ti[]  = { 23u, 32u, 1u }; spv_op(b, 21u, ti, 3u);
        uint32_t c0[]  = { 23u, 24u, 0u }; spv_op(b, 43u, c0, 3u);
        uint32_t puf[] = { 25u, 2u, 7u }; spv_op(b, 32u, puf, 3u);
    }
    uint32_t fn[]  = { 2u, 4u, 0u, 3u }; spv_op(b, 54u, fn, 4u);
    uint32_t lbl[] = { 5u }; spv_op(b, 248u, lbl, 1u);
    uint32_t ld0[] = { 7u, 16u, 15u }; spv_op(b, 61u, ld0, 3u);
    if (with_ubo) {
        uint32_t ac[]  = { 25u, 26u, 22u, 24u }; spv_op(b, 65u, ac, 4u);
        uint32_t ldu[] = { 7u, 27u, 26u }; spv_op(b, 61u, ldu, 3u);
        uint32_t add[] = { 7u, 28u, 16u, 27u }; spv_op(b, 129u, add, 4u);
        uint32_t st[]  = { 11u, 28u }; spv_op(b, 62u, st, 2u);
    } else {
        uint32_t st[]  = { 11u, 16u }; spv_op(b, 62u, st, 2u);
    }
    spv_op(b, 253u, nullptr, 0u);
    spv_op(b, 56u, nullptr, 0u);
}

static const uint32_t kSpvNotI64[] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000017u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x0000000bu, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000au,
    0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u,
    0x000001c2u, 0x000d0004u, 0x455f4c47u, 0x735f5458u, 0x65646168u, 0x78655f72u, 0x63696c70u, 0x615f7469u,
    0x68746972u, 0x6974656du, 0x79745f63u, 0x5f736570u, 0x36746e69u, 0x00000034u, 0x00040005u, 0x00000004u,
    0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00667542u, 0x00040006u, 0x00000008u, 0x00000000u,
    0x00000076u, 0x00030005u, 0x0000000au, 0x00000000u, 0x00040047u, 0x00000007u, 0x00000006u, 0x00000008u,
    0x00030047u, 0x00000008u, 0x00000002u, 0x00050048u, 0x00000008u, 0x00000000u, 0x00000023u, 0x00000000u,
    0x00040047u, 0x0000000au, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000au, 0x00000022u, 0x00000000u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000040u,
    0x00000000u, 0x0003001du, 0x00000007u, 0x00000006u, 0x0003001eu, 0x00000008u, 0x00000007u, 0x00040020u,
    0x00000009u, 0x0000000cu, 0x00000008u, 0x0004003bu, 0x00000009u, 0x0000000au, 0x0000000cu, 0x00040015u,
    0x0000000bu, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000bu, 0x0000000cu, 0x00000000u, 0x0004002bu,
    0x0000000bu, 0x0000000du, 0x00000001u, 0x00040020u, 0x0000000eu, 0x0000000cu, 0x00000006u, 0x00040015u,
    0x00000013u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000014u, 0x00000013u, 0x00000003u, 0x0004002bu,
    0x00000013u, 0x00000015u, 0x00000001u, 0x0006002cu, 0x00000014u, 0x00000016u, 0x00000015u, 0x00000015u,
    0x00000015u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x00060041u, 0x0000000eu, 0x0000000fu, 0x0000000au, 0x0000000cu, 0x0000000du, 0x0004003du, 0x00000006u,
    0x00000010u, 0x0000000fu, 0x000400c8u, 0x00000006u, 0x00000011u, 0x00000010u, 0x00060041u, 0x0000000eu,
    0x00000012u, 0x0000000au, 0x0000000cu, 0x0000000cu, 0x0003003eu, 0x00000012u, 0x00000011u, 0x000100fdu,
    0x00010038u,
};

static const uint32_t kSpvDref[] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000001eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x0000001bu, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00030005u, 0x00000008u, 0x00000073u, 0x00040005u, 0x0000000cu, 0x61685375u, 0x00776f64u,
    0x00040005u, 0x0000001bu, 0x6c6f436fu, 0x0000726fu, 0x00040047u, 0x0000000cu, 0x00000021u, 0x00000000u,
    0x00040047u, 0x0000000cu, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000001bu, 0x0000001eu, 0x00000000u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00090019u, 0x00000009u, 0x00000006u, 0x00000001u,
    0x00000001u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000au, 0x00000009u,
    0x00040020u, 0x0000000bu, 0x00000000u, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000000u,
    0x00040017u, 0x0000000eu, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000fu, 0x3f000000u,
    0x0006002cu, 0x0000000eu, 0x00000010u, 0x0000000fu, 0x0000000fu, 0x0000000fu, 0x0004002bu, 0x00000006u,
    0x00000011u, 0x00000000u, 0x00040015u, 0x00000012u, 0x00000020u, 0x00000001u, 0x00040017u, 0x00000013u,
    0x00000012u, 0x00000002u, 0x0004002bu, 0x00000012u, 0x00000014u, 0x00000001u, 0x0004002bu, 0x00000012u,
    0x00000015u, 0x00000000u, 0x0005002cu, 0x00000013u, 0x00000016u, 0x00000014u, 0x00000015u, 0x00040017u,
    0x00000019u, 0x00000006u, 0x00000004u, 0x00040020u, 0x0000001au, 0x00000003u, 0x00000019u, 0x0004003bu,
    0x0000001au, 0x0000001bu, 0x00000003u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
    0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003du, 0x0000000au,
    0x0000000du, 0x0000000cu, 0x00050051u, 0x00000006u, 0x00000017u, 0x00000010u, 0x00000002u, 0x0009005au,
    0x00000006u, 0x00000018u, 0x0000000du, 0x00000010u, 0x00000017u, 0x0000000au, 0x00000011u, 0x00000016u,
    0x0003003eu, 0x00000008u, 0x00000018u, 0x0004003du, 0x00000006u, 0x0000001cu, 0x00000008u, 0x00070050u,
    0x00000019u, 0x0000001du, 0x0000001cu, 0x0000001cu, 0x0000001cu, 0x0000001cu, 0x0003003eu, 0x0000001bu,
    0x0000001du, 0x000100fdu, 0x00010038u,
};

int main(void) {
    bs_smelter_deps_t deps = {};
    TestSpirvCtx dctx(&deps);
    if (!dctx) { std::fprintf(stderr, "[FAIL] p_vk_kit_spirv_ctx_create\n"); return 1; }

    /* R2a..R2d: has_side_effects catches OpAtomicXor (242), OpAtomicFAddEXT (6035), OpAtomicFMin/MaxEXT (5614/5615) */
    {
        SpvBuf sb;
        spv_begin(&sb, 16u);
        uint32_t ax[] = { 1u, 2u, 3u, 4u, 5u, 6u };
        spv_op(&sb, 242u, ax, 6u);
        uint8_t se_xor = p_vk_kit_spirv_spv_has_side_effects(sb.w, sb.n);
        CHECK(se_xor == 1u, "R2a_SIDE_EFFECTS_ATOMIC_XOR", "got %u", se_xor);

        spv_begin(&sb, 16u);
        spv_op(&sb, 6035u, ax, 6u);
        uint8_t se_fadd = p_vk_kit_spirv_spv_has_side_effects(sb.w, sb.n);
        CHECK(se_fadd == 1u, "R2b_SIDE_EFFECTS_ATOMIC_FADD", "got %u", se_fadd);

        spv_begin(&sb, 16u);
        spv_op(&sb, 5614u, ax, 6u);
        uint8_t se_fmin = p_vk_kit_spirv_spv_has_side_effects(sb.w, sb.n);
        CHECK(se_fmin == 1u, "R2c_SIDE_EFFECTS_ATOMIC_FMIN", "got %u", se_fmin);

        spv_begin(&sb, 16u);
        spv_op(&sb, 5615u, ax, 6u);
        uint8_t se_fmax = p_vk_kit_spirv_spv_has_side_effects(sb.w, sb.n);
        CHECK(se_fmax == 1u, "R2d_SIDE_EFFECTS_ATOMIC_FMAX", "got %u", se_fmax);
    }

    /* R3a: Direct AIR Int64 OpNot */
    {
        uint8_t air[65536];
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = kSpvNotI64;
        req.word_count = (uint32_t)(sizeof(kSpvNotI64) / 4u);
        req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art = {};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air, (uint32_t)sizeof(air), &art);
        CHECK(rc == BS_SMELTER_OK && art.byte_len > 0u, "R3a_DAIR_OPNOT_I64",
              "rc=%d len=%u", rc, art.byte_len);
    }

    /* R3b: Direct AIR OpImageSampleDrefExplicitLod missing Lod bit (0x02) rejects */
    {
        bs_mem::Vec<uint32_t> bad(kSpvDref, kSpvDref + sizeof(kSpvDref) / 4u);
        bool patched = false;
        for (size_t pos = 5u; pos < bad.size();) {
            uint16_t op = (uint16_t)(bad[pos] & 0xFFFFu);
            uint16_t ln = (uint16_t)(bad[pos] >> 16);
            if (ln == 0u || pos + ln > bad.size()) break;
            if (op == 90u && ln == 9u && bad[pos + 6u] == 0x0Au) {
                bad[pos] = (8u << 16u) | 90u;
                bad[pos + 6u] = 0x08u;
                bad[pos + 7u] = bad[pos + 8u];
                bad.erase(bad.begin() + (ptrdiff_t)(pos + 8u));
                patched = true;
                break;
            }
            pos += ln;
        }
        uint8_t air[65536];
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = bad.data();
        req.word_count = (uint32_t)bad.size();
        req.stage = BS_SMELTER_STAGE_FS;
        bs_smelter_artifact_t art = {};
        int rc = p_vk_kit_spirv_compile_stage(dctx, &req, air, (uint32_t)sizeof(air), &art);
        CHECK(patched && rc != BS_SMELTER_OK && art.byte_len == 0u,
              "R3b_DAIR_DREF_EXPLICIT_MISSING_LOD_REJECTED",
              "patched=%d rc=%d len=%u", patched ? 1 : 0, rc, art.byte_len);
    }

    /* R7: p_vk_kit_spirv_spv_get_tess_output_vertices parses OutputVertices */
    {
        static const uint32_t kSpvTcsOutVerts[] = {
            0x07230203u, 0x00010000u, 0u, 10u, 0u,
            (4u << 16) | 16u, 1u, 26u, 7u
        };
        uint32_t ov = p_vk_kit_spirv_spv_get_tess_output_vertices(
            kSpvTcsOutVerts, (uint32_t)(sizeof(kSpvTcsOutVerts) / 4u));
        uint32_t ov_none = p_vk_kit_spirv_spv_get_tess_output_vertices(
            kSpvNotI64, (uint32_t)(sizeof(kSpvNotI64) / 4u));
        CHECK(ov == 7u && ov_none == 0u, "R7_SPV_TESS_OUTPUT_VERTICES",
              "ov=%u ov_none=%u", ov, ov_none);
    }

    /* R8: Direct AIR pull-vertex bindings >= 4 (5->buf13, 15->buf24) + UBO slot collision reject */
    {
        SpvBuf vs_plain, vs_ubo;
        build_spv_pull_vs(&vs_plain, 0, 0u, 0u);
        build_spv_pull_vs(&vs_ubo, 1, 1u, 1u);

        p_vk_kit_spirv_pull_vtx_t pv5 = {};
        pv5.attr_count = 1u; pv5.bind_count = 6u;
        pv5.attrs[0].location = 0u; pv5.attrs[0].binding = 5u;
        pv5.attrs[0].mtl_format = 31u; pv5.attrs[0].offset = 0u;
        pv5.binds[5].stride = 16u; pv5.binds[5].step_function = 1u; pv5.binds[5].divisor = 1u;

        uint8_t air5[65536];
        p_vk_kit_spirv_stage_req_t o5 = {};
        o5.words = vs_plain.w; o5.word_count = vs_plain.n;
        o5.stage = BS_SMELTER_STAGE_VS; o5.flip_y = 1u; o5.pull_vtx = &pv5;
        bs_smelter_artifact_t a5 = {};
        int r5 = p_vk_kit_spirv_compile_stage(dctx, &o5, air5, (uint32_t)sizeof(air5), &a5);
        CHECK(r5 == BS_SMELTER_OK && a5.byte_len > 4u && bs_mem_cmp(air5, "MTLB", 4u) == 0 &&
              p_vk_kit_spirv_vtx_buf_idx(5u) == 13u,
              "R8a_DAIR_PULL_VTX_BINDING_GE4",
              "rc=%d len=%u slot5=%u", r5, a5.byte_len, p_vk_kit_spirv_vtx_buf_idx(5u));

        p_vk_kit_spirv_pull_vtx_t pv15 = {};
        pv15.attr_count = 1u; pv15.bind_count = 16u;
        pv15.attrs[0].location = 0u; pv15.attrs[0].binding = 15u;
        pv15.attrs[0].mtl_format = 31u; pv15.attrs[0].offset = 0u;
        pv15.binds[15].stride = 16u; pv15.binds[15].step_function = 1u; pv15.binds[15].divisor = 1u;

        uint8_t air15[65536];
        p_vk_kit_spirv_stage_req_t o15 = o5;
        o15.pull_vtx = &pv15;
        bs_smelter_artifact_t a15 = {};
        int r15 = p_vk_kit_spirv_compile_stage(dctx, &o15, air15, (uint32_t)sizeof(air15), &a15);

        uint8_t air_col[65536];
        p_vk_kit_spirv_stage_req_t ocol = o5;
        ocol.words = vs_ubo.w; ocol.word_count = vs_ubo.n;
        bs_smelter_artifact_t acol = {};
        int rcol = p_vk_kit_spirv_compile_stage(dctx, &ocol, air_col, (uint32_t)sizeof(air_col), &acol);
        CHECK(r15 == BS_SMELTER_OK && a15.byte_len > 4u && bs_mem_cmp(air15, "MTLB", 4u) == 0 &&
              p_vk_kit_spirv_vtx_buf_idx(15u) == 24u && rcol != BS_SMELTER_OK && acol.byte_len == 0u,
              "R8b_DAIR_PULL_VTX_BIND15_AND_COLLISION",
              "r15=%d l15=%u slot15=%u rcol=%d", r15, a15.byte_len, p_vk_kit_spirv_vtx_buf_idx(15u), rcol);
    }

    /* R9: p_vk_kit_spirv_format_reject_stats emits sorted stage+reason summary for persistent logging */
    {
        char rbuf[2048] = {};
        uint32_t rn = p_vk_kit_spirv_format_reject_stats(dctx, rbuf, (uint32_t)sizeof(rbuf));
        int has_hdr = (rn > 0u && std::strstr(rbuf, "bs_smelter: ok=") != nullptr &&
                       std::strstr(rbuf, "rejected=") != nullptr &&
                       std::strstr(rbuf, "vb_buf_collide") != nullptr);
        CHECK(has_hdr, "R9_DAIR_FORMAT_REJECT_STATS", "rn=%u buf=%.120s", rn, rbuf);
    }

    /* R10 (Phase 1A): DI reject_fn callback + formatted reject stats expose nonzero code + detail */
    {
        struct RejCap {
            uint32_t calls = 0u;
            uint32_t stage = 99u;
            uint32_t code = 0u;
            char reason[64] = {};
            char detail[128] = {};
        } rcap;
        auto on_rej = [](void *ctx, const bs_smelter_reject_info_t *info) {
            auto *rc = static_cast<RejCap *>(ctx);
            rc->calls++;
            rc->stage = info->stage;
            rc->code  = info->code;
            std::snprintf(rc->reason, sizeof(rc->reason), "%s", info->reason ? info->reason : "");
            std::snprintf(rc->detail, sizeof(rc->detail), "%s", info->detail ? info->detail : "");
        };

        /* R10b: trigger structured reject_fn callback + formatted stats via unsupported opcode */
        SpvBuf spv;
        spv_begin(&spv, 16u);
        uint32_t cap0[] = { 1u }; spv_op(&spv, 17u, cap0, 1u);
        uint32_t mm[]   = { 0u, 1u }; spv_op(&spv, 14u, mm, 2u);
        uint32_t ep[]   = { 5u, 4u, 0x6E69616Du, 0u }; spv_op(&spv, 15u, ep, 4u);
        uint32_t em[]   = { 4u, 17u, 1u, 1u, 1u }; spv_op(&spv, 16u, em, 5u);
        uint32_t tv[]   = { 2u }; spv_op(&spv, 19u, tv, 1u);
        uint32_t tfn[]  = { 3u, 2u }; spv_op(&spv, 33u, tfn, 2u);
        uint32_t fn[]   = { 2u, 4u, 0u, 3u }; spv_op(&spv, 54u, fn, 4u);
        uint32_t lbl[]  = { 8u }; spv_op(&spv, 248u, lbl, 1u);
        uint32_t bad[]  = { 2u, 9u }; spv_op(&spv, 0xFFFEu, bad, 2u); /* intentionally unsupported op */
        spv_op(&spv, 253u, nullptr, 0u);
        spv_op(&spv, 56u, nullptr, 0u);

        bs_smelter_deps_t rd = {};
        rd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        rd.opt_level = 0u;
        rd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        rd.reject_fn = on_rej;
        rd.cb_ctx = &rcap;
        TestSpirvCtx rctx(&rd);
        uint8_t out_air[65536];
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = spv.w; req.word_count = spv.n; req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art = {};
        int rc = p_vk_kit_spirv_compile_stage(rctx, &req, out_air, (uint32_t)sizeof(out_air), &art);
        char rbuf[2048] = {};
        uint32_t rn = p_vk_kit_spirv_format_reject_stats(rctx, rbuf, (uint32_t)sizeof(rbuf));
        int ok_diag = (rc == BS_SMELTER_ERR_REJECTED && rn > 0u &&
                       rcap.calls == 1u && rcap.stage == BS_SMELTER_STAGE_CS &&
                       rcap.code == 0xFFFEu && rcap.reason[0] != '\0' &&
                       std::strstr(rbuf, "spv_op") != nullptr);
        CHECK(ok_diag, "R10b_STRUCTURED_VERIFY_DIAG_AND_HOOK",
              "rc=%d calls=%u code=%u reason=%s detail=%s buf=%s",
              rc, rcap.calls, rcap.code, rcap.reason, rcap.detail, rbuf);
    }

    /* R11 (Phase 1B): .dairreq binary bundle pack + replay round-trip (stage + malformed bad_magic) */
    {
        bs_mem_t *bmem = nullptr;
        SpvBuf vs_plain;
        build_spv_pull_vs(&vs_plain, 0, 0u, 0u);
        p_vk_kit_spirv_pull_vtx_t pv = {};
        pv.attr_count = 1u; pv.bind_count = 1u;
        pv.attrs[0].location = 0u; pv.attrs[0].binding = 0u;
        pv.attrs[0].mtl_format = 31u; pv.attrs[0].offset = 0u;
        pv.binds[0].stride = 16u; pv.binds[0].step_function = 1u; pv.binds[0].divisor = 1u;
        p_vk_kit_spirv_bind_entry_t bm[1] = {};
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].kind = 0u; bm[0].msl_idx = 4u;

        p_vk_kit_spirv_stage_req_t sreq = {};
        sreq.words = vs_plain.w; sreq.word_count = vs_plain.n;
        sreq.stage = BS_SMELTER_STAGE_VS; sreq.flip_y = 1u;
        sreq.pull_vtx = &pv; sreq.bind_map_count = 1u; sreq.bind_map = bm;

        uint8_t bbuf[65536] = {};
        uint32_t blen = 0u;
        int prc = p_vk_kit_spirv_bundle_pack_stage(bmem, &sreq, bbuf, (uint32_t)sizeof(bbuf), &blen);
        uint8_t air0[65536] = {}, air1[1024] = {};
        p_vk_kit_spirv_bundle_replay_res_t rres = {};
        int rrc = (prc == BS_SMELTER_OK)
            ? p_vk_kit_spirv_bundle_replay(dctx, bbuf, blen, air0, (uint32_t)sizeof(air0), air1, (uint32_t)sizeof(air1), &rres)
            : BS_SMELTER_ERR_INVALID;
        CHECK(prc == BS_SMELTER_OK && blen > 48u && rrc == BS_SMELTER_OK &&
              rres.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_STAGE && rres.primary_stage == BS_SMELTER_STAGE_VS &&
              rres.compile_rc == BS_SMELTER_OK && rres.air0_len > 4u && bs_mem_cmp(air0, "MTLB", 4u) == 0 &&
              rres.first_words[0] == 0x07230203u,
              "R11a_BUNDLE_PACK_REPLAY_STAGE",
              "prc=%d blen=%u rrc=%d crc=%d air0=%u w0=0x%x",
              prc, blen, rrc, rres.compile_rc, rres.air0_len, rres.first_words[0]);

        /* Malformed bad_magic words still pack & replay so offline tools see exact words + reject */
        uint32_t bad_w[8] = { 0xDEADBEEFu, 0x11223344u, 0u, 10u, 0u, 0u, 0u, 0u };
        p_vk_kit_spirv_stage_req_t breq = {};
        breq.words = bad_w; breq.word_count = 8u; breq.stage = BS_SMELTER_STAGE_CS;
        uint32_t blen2 = 0u;
        int prc2 = p_vk_kit_spirv_bundle_pack_stage(bmem, &breq, bbuf, (uint32_t)sizeof(bbuf), &blen2);
        p_vk_kit_spirv_bundle_replay_res_t rres2 = {};
        int rrc2 = (prc2 == BS_SMELTER_OK)
            ? p_vk_kit_spirv_bundle_replay(dctx, bbuf, blen2, air0, (uint32_t)sizeof(air0), air1, (uint32_t)sizeof(air1), &rres2)
            : BS_SMELTER_ERR_INVALID;
        CHECK(prc2 == BS_SMELTER_OK && rrc2 == BS_SMELTER_OK &&
              rres2.compile_rc == BS_SMELTER_ERR_REJECTED &&
              rres2.first_words[0] == 0xDEADBEEFu && rres2.first_words[1] == 0x11223344u,
              "R11b_BUNDLE_PACK_REPLAY_BAD_MAGIC",
              "prc2=%d rrc2=%d crc2=%d w0=0x%x w1=0x%x",
              prc2, rrc2, rres2.compile_rc, rres2.first_words[0], rres2.first_words[1]);

        /* GFX_PAIR pack + replay round-trip */
        SpvBuf fs_min;
        spv_begin(&fs_min, 20u);
        uint32_t fcap[] = { 1u }; spv_op(&fs_min, 17u, fcap, 1u);
        uint32_t fmm[]  = { 0u, 1u }; spv_op(&fs_min, 14u, fmm, 2u);
        uint32_t fep[]  = { 4u, 4u, 0x6E69616Du, 0u, 10u }; spv_op(&fs_min, 15u, fep, 5u);
        uint32_t fem[]  = { 4u, 7u }; spv_op(&fs_min, 16u, fem, 2u);
        uint32_t fdec[] = { 10u, 30u, 0u }; spv_op(&fs_min, 71u, fdec, 3u);
        uint32_t ftv[]  = { 2u }; spv_op(&fs_min, 19u, ftv, 1u);
        uint32_t ftfn[] = { 3u, 2u }; spv_op(&fs_min, 33u, ftfn, 2u);
        uint32_t ftf[]  = { 5u, 32u }; spv_op(&fs_min, 22u, ftf, 2u);
        uint32_t ftv4[] = { 6u, 5u, 4u }; spv_op(&fs_min, 23u, ftv4, 3u);
        uint32_t ftp[]  = { 7u, 3u, 6u }; spv_op(&fs_min, 32u, ftp, 3u);
        uint32_t fc1[]  = { 5u, 8u, 0x3F800000u }; spv_op(&fs_min, 43u, fc1, 3u);
        uint32_t fcv4[] = { 6u, 9u, 8u, 8u, 8u, 8u }; spv_op(&fs_min, 44u, fcv4, 6u);
        uint32_t fvar[] = { 7u, 10u, 3u }; spv_op(&fs_min, 59u, fvar, 3u);
        uint32_t ffn[]  = { 2u, 4u, 0u, 3u }; spv_op(&fs_min, 54u, ffn, 4u);
        uint32_t flbl[] = { 11u }; spv_op(&fs_min, 248u, flbl, 1u);
        uint32_t fst[]  = { 10u, 9u }; spv_op(&fs_min, 62u, fst, 2u);
        spv_op(&fs_min, 253u, nullptr, 0u);
        spv_op(&fs_min, 56u, nullptr, 0u);

        p_vk_kit_spirv_gfx_pair_req_t preq = {};
        preq.vs = sreq;
        preq.fs.words = fs_min.w; preq.fs.word_count = fs_min.n;
        preq.fs.stage = BS_SMELTER_STAGE_FS; preq.fs.fs_att_class[0] = 1u;
        uint32_t blen3 = 0u;
        int prc3 = p_vk_kit_spirv_bundle_pack_gfx_pair(bmem, &preq, bbuf, (uint32_t)sizeof(bbuf), &blen3);
        uint8_t air1_big[65536] = {};
        p_vk_kit_spirv_bundle_replay_res_t rres3 = {};
        int rrc3 = (prc3 == BS_SMELTER_OK)
            ? p_vk_kit_spirv_bundle_replay(dctx, bbuf, blen3, air0, (uint32_t)sizeof(air0), air1_big, (uint32_t)sizeof(air1_big), &rres3)
            : BS_SMELTER_ERR_INVALID;
        CHECK(prc3 == BS_SMELTER_OK && rrc3 == BS_SMELTER_OK &&
              rres3.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_GFX_PAIR &&
              rres3.compile_rc == BS_SMELTER_OK &&
              rres3.air0_len > 4u && rres3.air1_len > 4u &&
              bs_mem_cmp(air0, "MTLB", 4u) == 0 && bs_mem_cmp(air1_big, "MTLB", 4u) == 0,
              "R11c_BUNDLE_PACK_REPLAY_GFX_PAIR",
              "prc3=%d rrc3=%d crc3=%d air0=%u air1=%u",
              prc3, rrc3, rres3.compile_rc, rres3.air0_len, rres3.air1_len);
        (void)bmem;
    }

    /* R12a (Phase 2B): Public SPIR-V CFG hygiene (same-target OpBranchConditional %c %bb1 %bb1 + unreachable block + Phi) */
    {
        SpvBuf cs_cfg;
        spv_begin(&cs_cfg, 48u);
        spv_emit(cs_cfg, 17u, {1u}); spv_emit(cs_cfg, 14u, {0u, 1u});
        spv_emit(cs_cfg, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_cfg, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs_cfg, 19u, {5u}); spv_emit(cs_cfg, 33u, {6u, 5u});
        spv_emit(cs_cfg, 20u, {7u});                                    /* bool */
        spv_emit(cs_cfg, 21u, {8u, 32u, 1u});                           /* i32 */
        spv_emit(cs_cfg, 41u, {7u, 9u});                                /* true */
        spv_emit(cs_cfg, 43u, {8u, 10u, 7u}); spv_emit(cs_cfg, 43u, {8u, 11u, 9u});
        spv_emit(cs_cfg, 54u, {5u, 4u, 0u, 6u});
        spv_emit(cs_cfg, 248u, {20u});                                  /* bb0 */
        spv_emit(cs_cfg, 250u, {9u, 21u, 21u});                         /* OpBranchConditional %true %bb1 %bb1 */
        spv_emit(cs_cfg, 248u, {22u});                                  /* dead unreachable block */
        spv_emit(cs_cfg, 249u, {21u});                                  /* OpBranch %bb1 */
        spv_emit(cs_cfg, 248u, {21u});                                  /* bb1 */
        spv_emit(cs_cfg, 245u, {8u, 23u, 10u, 20u, 11u, 22u});          /* OpPhi with dead edge %22 */
        spv_emit(cs_cfg, 253u, {}); spv_emit(cs_cfg, 56u, {});
        char ebuf[256] = {};
        int rcfg = compile_strict(cs_cfg, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(rcfg == BS_SMELTER_OK, "R12a_CFG_CLEAN_HYGIENE", "rc=%d stats=%s", rcfg, ebuf);
    }

    /* R12b (Phase 2B): i16 index in OpAccessChain + OpBitFieldUExtract + OpSwitch */
    {
        SpvBuf spv;
        spv_begin(&spv, 48u);
        uint32_t c0[] = { 1u }; spv_op(&spv, 17u, c0, 1u);   /* Shader */
        uint32_t c1[] = { 22u }; spv_op(&spv, 17u, c1, 1u);  /* Int16 */
        uint32_t mm[] = { 0u, 1u }; spv_op(&spv, 14u, mm, 2u);
        uint32_t ep[] = { 5u, 4u, 0x6E69616Du, 0u }; spv_op(&spv, 15u, ep, 4u);
        uint32_t em[] = { 4u, 17u, 1u, 1u, 1u }; spv_op(&spv, 16u, em, 5u);
        uint32_t d_arr[] = { 11u, 6u, 4u }; spv_op(&spv, 71u, d_arr, 3u); /* ArrayStride 4 */
        uint32_t d_blk[] = { 12u, 2u }; spv_op(&spv, 71u, d_blk, 2u);     /* Block */
        uint32_t d_mo[]  = { 12u, 0u, 35u, 0u }; spv_op(&spv, 72u, d_mo, 4u); /* MemberDecorate Offset 0 */
        uint32_t d_set[] = { 14u, 34u, 0u }; spv_op(&spv, 71u, d_set, 3u);
        uint32_t d_bnd[] = { 14u, 33u, 0u }; spv_op(&spv, 71u, d_bnd, 3u);
        uint32_t tv[]   = { 2u }; spv_op(&spv, 19u, tv, 1u);
        uint32_t tfn[]  = { 3u, 2u }; spv_op(&spv, 33u, tfn, 2u);
        uint32_t tu32[] = { 5u, 32u, 0u }; spv_op(&spv, 21u, tu32, 3u);
        uint32_t ti32[] = { 6u, 32u, 1u }; spv_op(&spv, 21u, ti32, 3u);
        uint32_t tu16[] = { 7u, 16u, 0u }; spv_op(&spv, 21u, tu16, 3u);
        uint32_t cu32_0[] = { 5u, 8u, 0u }; spv_op(&spv, 43u, cu32_0, 3u);
        uint32_t cu16_1[] = { 7u, 9u, 1u }; spv_op(&spv, 43u, cu16_1, 3u);
        uint32_t cu16_4[] = { 7u, 10u, 4u }; spv_op(&spv, 43u, cu16_4, 3u);
        uint32_t trta[] = { 11u, 5u }; spv_op(&spv, 29u, trta, 2u);       /* RuntimeArray<u32> */
        uint32_t tst[]  = { 12u, 11u }; spv_op(&spv, 30u, tst, 2u);       /* Struct{RuntimeArray<u32>} */
        uint32_t tpsb[] = { 13u, 12u, 12u }; spv_op(&spv, 32u, tpsb, 3u); /* Ptr StorageBuffer Struct */
        uint32_t vbuf[] = { 13u, 14u, 12u }; spv_op(&spv, 59u, vbuf, 3u); /* StorageBuffer var */
        uint32_t tpu32[]= { 15u, 12u, 5u }; spv_op(&spv, 32u, tpu32, 3u); /* Ptr StorageBuffer u32 */
        uint32_t ci32_0[] = { 6u, 16u, 0u }; spv_op(&spv, 43u, ci32_0, 3u);
        uint32_t fn[]   = { 2u, 4u, 0u, 3u }; spv_op(&spv, 54u, fn, 4u);
        uint32_t lbl0[] = { 20u }; spv_op(&spv, 248u, lbl0, 1u);
        /* AccessChain using u16 index (id 9) */
        uint32_t ac[]   = { 15u, 21u, 14u, 16u, 9u }; spv_op(&spv, 65u, ac, 5u);
        uint32_t ld[]   = { 5u, 22u, 21u }; spv_op(&spv, 61u, ld, 3u);
        /* OpBitFieldUExtract (203) with u16 offset (id 9) and u16 count (id 10) */
        uint32_t bfe[]  = { 5u, 23u, 22u, 9u, 10u }; spv_op(&spv, 203u, bfe, 5u);
        /* OpSwitch (251) on u16 selector (id 9): default=25, case 1 -> 24 */
        uint32_t sw[]   = { 9u, 25u, 1u, 24u }; spv_op(&spv, 251u, sw, 4u);
        uint32_t lbl1[] = { 24u }; spv_op(&spv, 248u, lbl1, 1u);
        uint32_t st1[]  = { 21u, 23u }; spv_op(&spv, 62u, st1, 2u);
        uint32_t br1[]  = { 25u }; spv_op(&spv, 249u, br1, 1u);
        uint32_t lbl2[] = { 25u }; spv_op(&spv, 248u, lbl2, 1u);
        spv_op(&spv, 253u, nullptr, 0u);
        spv_op(&spv, 56u, nullptr, 0u);

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 2u;
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx sctx(&sd);
        uint8_t out_air[65536] = {};
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = spv.w; req.word_count = spv.n; req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art = {};
        int rc = p_vk_kit_spirv_compile_stage(sctx, &req, out_air, (uint32_t)sizeof(out_air), &art);
        char rbuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(sctx, rbuf, (uint32_t)sizeof(rbuf));
        CHECK(rc == BS_SMELTER_OK && art.byte_len > 4u && bs_mem_cmp(out_air, "MTLB", 4u) == 0,
              "R12b_I16_COERCE_ACCESS_CHAIN_SWITCH_BITFIELD", "rc=%d stats=%s", rc, rbuf);
    }

    /* R12c (Phase 2B): OpIsInf on f16 scalar + v2f16 */
    {
        SpvBuf spv;
        spv_begin(&spv, 32u);
        uint32_t c0[] = { 1u }; spv_op(&spv, 17u, c0, 1u);  /* Shader */
        uint32_t c1[] = { 9u }; spv_op(&spv, 17u, c1, 1u);  /* Float16 */
        uint32_t mm[] = { 0u, 1u }; spv_op(&spv, 14u, mm, 2u);
        uint32_t ep[] = { 5u, 4u, 0x6E69616Du, 0u }; spv_op(&spv, 15u, ep, 4u);
        uint32_t em[] = { 4u, 17u, 1u, 1u, 1u }; spv_op(&spv, 16u, em, 5u);
        uint32_t tv[]   = { 2u }; spv_op(&spv, 19u, tv, 1u);
        uint32_t tfn[]  = { 3u, 2u }; spv_op(&spv, 33u, tfn, 2u);
        uint32_t tb[]   = { 5u }; spv_op(&spv, 20u, tb, 1u);
        uint32_t tvb2[] = { 6u, 5u, 2u }; spv_op(&spv, 23u, tvb2, 3u);
        uint32_t tf16[] = { 7u, 16u }; spv_op(&spv, 22u, tf16, 2u);
        uint32_t tvf2[] = { 8u, 7u, 2u }; spv_op(&spv, 23u, tvf2, 3u);
        uint32_t ch0[]  = { 7u, 9u, 0x7C00u }; spv_op(&spv, 43u, ch0, 3u); /* +inf f16 */
        uint32_t cv2[]  = { 8u, 10u, 9u, 9u }; spv_op(&spv, 44u, cv2, 4u);
        uint32_t fn[]   = { 2u, 4u, 0u, 3u }; spv_op(&spv, 54u, fn, 4u);
        uint32_t lbl[]  = { 11u }; spv_op(&spv, 248u, lbl, 1u);
        uint32_t i1[]   = { 5u, 12u, 9u }; spv_op(&spv, 157u, i1, 3u);
        uint32_t i2[]   = { 6u, 13u, 10u }; spv_op(&spv, 157u, i2, 3u);
        spv_op(&spv, 253u, nullptr, 0u);
        spv_op(&spv, 56u, nullptr, 0u);

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 0u; /* disable DCE so OpIsInf stays live through verifier */
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx sctx(&sd);
        uint8_t out_air[65536] = {};
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = spv.w; req.word_count = spv.n; req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art = {};
        int rc = p_vk_kit_spirv_compile_stage(sctx, &req, out_air, (uint32_t)sizeof(out_air), &art);
        char rbuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(sctx, rbuf, (uint32_t)sizeof(rbuf));
        CHECK(rc == BS_SMELTER_OK && art.byte_len > 4u && bs_mem_cmp(out_air, "MTLB", 4u) == 0,
              "R12c_OPISINF_F16_SCALAR_AND_VEC", "rc=%d stats=%s", rc, rbuf);
    }

    /* R13 (Phase 3B): Tessellation VS(BDA + UBO@0,0) + TCS(SSBO@0,0) + TES, and GS VS(BDA + ArgBuf dyn_off) + GS */
    {
        /* Shared VS: reads u64 BDA address from UBO(set=0,bnd=0), derefs float via OpConvertUToPtr, writes gl_Position */
        SpvBuf vs_bda;
        spv_begin(&vs_bda, 48u);
        uint32_t c0[] = { 1u }; spv_op(&vs_bda, 17u, c0, 1u);       /* Shader */
        uint32_t c1[] = { 11u }; spv_op(&vs_bda, 17u, c1, 1u);      /* Int64 */
        uint32_t c2[] = { 5347u }; spv_op(&vs_bda, 17u, c2, 1u);    /* PhysicalStorageBufferAddresses */
        uint32_t mm[] = { 5348u, 1u }; spv_op(&vs_bda, 14u, mm, 2u);/* PhysicalStorageBuffer64, GLSL450 */
        uint32_t ep[] = { 0u, 4u, 0x6E69616Du, 0u, 15u }; spv_op(&vs_bda, 15u, ep, 5u);
        uint32_t d_blk1[] = { 10u, 2u }; spv_op(&vs_bda, 71u, d_blk1, 2u); /* UBO Block */
        uint32_t d_mo1[]  = { 10u, 0u, 35u, 0u }; spv_op(&vs_bda, 72u, d_mo1, 4u);
        uint32_t d_set[]  = { 12u, 34u, 0u }; spv_op(&vs_bda, 71u, d_set, 3u);
        uint32_t d_bnd[]  = { 12u, 33u, 0u }; spv_op(&vs_bda, 71u, d_bnd, 3u);
        uint32_t d_pos[]  = { 15u, 11u, 0u }; spv_op(&vs_bda, 71u, d_pos, 3u); /* BuiltIn Position */
        uint32_t d_blk2[] = { 16u, 2u }; spv_op(&vs_bda, 71u, d_blk2, 2u); /* BDA Block */
        uint32_t d_mo2[]  = { 16u, 0u, 35u, 0u }; spv_op(&vs_bda, 72u, d_mo2, 4u);
        uint32_t tv[]     = { 2u }; spv_op(&vs_bda, 19u, tv, 1u);
        uint32_t tfn[]    = { 3u, 2u }; spv_op(&vs_bda, 33u, tfn, 2u);
        uint32_t tf32[]   = { 5u, 32u }; spv_op(&vs_bda, 22u, tf32, 2u);
        uint32_t tv4f[]   = { 6u, 5u, 4u }; spv_op(&vs_bda, 23u, tv4f, 3u);
        uint32_t tu64[]   = { 7u, 64u, 0u }; spv_op(&vs_bda, 21u, tu64, 3u);
        uint32_t ti32[]   = { 8u, 32u, 1u }; spv_op(&vs_bda, 21u, ti32, 3u);
        uint32_t ci0[]    = { 8u, 9u, 0u }; spv_op(&vs_bda, 43u, ci0, 3u);
        uint32_t tubo[]   = { 10u, 7u }; spv_op(&vs_bda, 30u, tubo, 2u);         /* Struct{u64} */
        uint32_t tpubo[]  = { 11u, 2u, 10u }; spv_op(&vs_bda, 32u, tpubo, 3u);   /* Ptr Uniform Struct */
        uint32_t vubo[]   = { 11u, 12u, 2u }; spv_op(&vs_bda, 59u, vubo, 3u);    /* Uniform var */
        uint32_t tpu64[]  = { 13u, 2u, 7u }; spv_op(&vs_bda, 32u, tpu64, 3u);    /* Ptr Uniform u64 */
        uint32_t tpout[]  = { 14u, 3u, 6u }; spv_op(&vs_bda, 32u, tpout, 3u);    /* Ptr Output v4f */
        uint32_t vpos[]   = { 14u, 15u, 3u }; spv_op(&vs_bda, 59u, vpos, 3u);    /* Output Position */
        uint32_t tbda[]   = { 16u, 5u }; spv_op(&vs_bda, 30u, tbda, 2u);         /* Struct{f32} */
        uint32_t tpbda[]  = { 17u, 5349u, 16u }; spv_op(&vs_bda, 32u, tpbda, 3u);/* Ptr PhysStorageBuf Struct */
        uint32_t tpbf[]   = { 18u, 5349u, 5u }; spv_op(&vs_bda, 32u, tpbf, 3u);  /* Ptr PhysStorageBuf f32 */
        uint32_t cf1[]    = { 5u, 19u, 0x3F800000u }; spv_op(&vs_bda, 43u, cf1, 3u);
        uint32_t fn[]     = { 2u, 4u, 0u, 3u }; spv_op(&vs_bda, 54u, fn, 4u);
        uint32_t lbl[]    = { 20u }; spv_op(&vs_bda, 248u, lbl, 1u);
        uint32_t ac0[]    = { 13u, 21u, 12u, 9u }; spv_op(&vs_bda, 65u, ac0, 4u);
        uint32_t ld0[]    = { 7u, 22u, 21u }; spv_op(&vs_bda, 61u, ld0, 3u);
        uint32_t utp[]    = { 17u, 23u, 22u }; spv_op(&vs_bda, 120u, utp, 3u);   /* OpConvertUToPtr */
        uint32_t ac1[]    = { 18u, 24u, 23u, 9u }; spv_op(&vs_bda, 65u, ac1, 4u);
        uint32_t ld1[]    = { 5u, 25u, 24u, 2u, 4u }; spv_op(&vs_bda, 61u, ld1, 5u); /* Aligned 4 */
        uint32_t cc[]     = { 6u, 26u, 25u, 25u, 25u, 19u }; spv_op(&vs_bda, 80u, cc, 6u);
        uint32_t st[]     = { 15u, 26u }; spv_op(&vs_bda, 62u, st, 2u);
        spv_op(&vs_bda, 253u, nullptr, 0u);
        spv_op(&vs_bda, 56u, nullptr, 0u);

        /* TCS: binds SAME (set=0,bnd=0) as StorageBuffer (addrspace 1) + writes gl_TessLevelOuter/Inner */
        SpvBuf tcs_ssbo;
        spv_begin(&tcs_ssbo, 48u);
        uint32_t tc0[] = { 1u }; spv_op(&tcs_ssbo, 17u, tc0, 1u);
        uint32_t tc1[] = { 10u }; spv_op(&tcs_ssbo, 17u, tc1, 1u); /* Tessellation */
        uint32_t tmm[] = { 0u, 1u }; spv_op(&tcs_ssbo, 14u, tmm, 2u);
        uint32_t tep[] = { 1u, 4u, 0x6E69616Du, 0u, 16u, 18u }; spv_op(&tcs_ssbo, 15u, tep, 6u);
        uint32_t tem[] = { 4u, 26u, 3u }; spv_op(&tcs_ssbo, 16u, tem, 3u); /* OutputVertices 3 */
        uint32_t td_blk[] = { 10u, 2u }; spv_op(&tcs_ssbo, 71u, td_blk, 2u);
        uint32_t td_mo[]  = { 10u, 0u, 35u, 0u }; spv_op(&tcs_ssbo, 72u, td_mo, 4u);
        uint32_t td_set[] = { 12u, 34u, 0u }; spv_op(&tcs_ssbo, 71u, td_set, 3u);
        uint32_t td_bnd[] = { 12u, 33u, 0u }; spv_op(&tcs_ssbo, 71u, td_bnd, 3u);
        uint32_t td_tlo[] = { 16u, 11u, 11u }; spv_op(&tcs_ssbo, 71u, td_tlo, 3u); /* TessLevelOuter */
        uint32_t td_tli[] = { 18u, 11u, 12u }; spv_op(&tcs_ssbo, 71u, td_tli, 3u); /* TessLevelInner */
        uint32_t ttv[]   = { 2u }; spv_op(&tcs_ssbo, 19u, ttv, 1u);
        uint32_t ttfn[]  = { 3u, 2u }; spv_op(&tcs_ssbo, 33u, ttfn, 2u);
        uint32_t ttf32[] = { 5u, 32u }; spv_op(&tcs_ssbo, 22u, ttf32, 2u);
        uint32_t tti32[] = { 6u, 32u, 1u }; spv_op(&tcs_ssbo, 21u, tti32, 3u);
        uint32_t ttu32[] = { 7u, 32u, 0u }; spv_op(&tcs_ssbo, 21u, ttu32, 3u);
        uint32_t tci0[]  = { 6u, 8u, 0u }; spv_op(&tcs_ssbo, 43u, tci0, 3u);
        uint32_t tcu4[]  = { 7u, 9u, 4u }; spv_op(&tcs_ssbo, 43u, tcu4, 3u);
        uint32_t tssbo[] = { 10u, 5u }; spv_op(&tcs_ssbo, 30u, tssbo, 2u);
        uint32_t tpsb[]  = { 11u, 12u, 10u }; spv_op(&tcs_ssbo, 32u, tpsb, 3u); /* StorageBuffer (as=1!) */
        uint32_t vsb[]   = { 11u, 12u, 12u }; spv_op(&tcs_ssbo, 59u, vsb, 3u);
        uint32_t tpsbf[] = { 13u, 12u, 5u }; spv_op(&tcs_ssbo, 32u, tpsbf, 3u);
        uint32_t ta4[]   = { 14u, 5u, 9u }; spv_op(&tcs_ssbo, 28u, ta4, 3u);
        uint32_t tpa4[]  = { 15u, 3u, 14u }; spv_op(&tcs_ssbo, 32u, tpa4, 3u);
        uint32_t vtlo[]  = { 15u, 16u, 3u }; spv_op(&tcs_ssbo, 59u, vtlo, 3u);
        uint32_t tcu2[]  = { 7u, 19u, 2u }; spv_op(&tcs_ssbo, 43u, tcu2, 3u);
        uint32_t ta2[]   = { 17u, 5u, 19u }; spv_op(&tcs_ssbo, 28u, ta2, 3u);
        uint32_t tpa2[]  = { 20u, 3u, 17u }; spv_op(&tcs_ssbo, 32u, tpa2, 3u);
        uint32_t vtli[]  = { 20u, 18u, 3u }; spv_op(&tcs_ssbo, 59u, vtli, 3u);
        uint32_t tpof[]  = { 21u, 3u, 5u }; spv_op(&tcs_ssbo, 32u, tpof, 3u);
        uint32_t tcf2[]  = { 5u, 22u, 0x40000000u }; spv_op(&tcs_ssbo, 43u, tcf2, 3u); /* 2.0f */
        uint32_t tfn_d[] = { 2u, 4u, 0u, 3u }; spv_op(&tcs_ssbo, 54u, tfn_d, 4u);
        uint32_t tlbl[]  = { 23u }; spv_op(&tcs_ssbo, 248u, tlbl, 1u);
        uint32_t tac0[]  = { 13u, 24u, 12u, 8u }; spv_op(&tcs_ssbo, 65u, tac0, 4u);
        uint32_t tst0[]  = { 24u, 22u }; spv_op(&tcs_ssbo, 62u, tst0, 2u); /* SSBO write! */
        uint32_t tac1[]  = { 21u, 25u, 16u, 8u }; spv_op(&tcs_ssbo, 65u, tac1, 4u);
        uint32_t tst1[]  = { 25u, 22u }; spv_op(&tcs_ssbo, 62u, tst1, 2u);
        uint32_t tac2[]  = { 21u, 26u, 18u, 8u }; spv_op(&tcs_ssbo, 65u, tac2, 4u);
        uint32_t tst2[]  = { 26u, 22u }; spv_op(&tcs_ssbo, 62u, tst2, 2u);
        spv_op(&tcs_ssbo, 253u, nullptr, 0u);
        spv_op(&tcs_ssbo, 56u, nullptr, 0u);

        /* TES: Triangles, SpacingEqual, VertexOrderCw, outputs gl_Position */
        SpvBuf tes_min;
        spv_begin(&tes_min, 24u);
        uint32_t ec0[] = { 1u }; spv_op(&tes_min, 17u, ec0, 1u);
        uint32_t ec1[] = { 10u }; spv_op(&tes_min, 17u, ec1, 1u);
        uint32_t emm[] = { 0u, 1u }; spv_op(&tes_min, 14u, emm, 2u);
        uint32_t eep[] = { 2u, 4u, 0x6E69616Du, 0u, 10u }; spv_op(&tes_min, 15u, eep, 5u);
        uint32_t em0[] = { 4u, 19u }; spv_op(&tes_min, 16u, em0, 2u); /* Triangles */
        uint32_t em1[] = { 4u, 21u }; spv_op(&tes_min, 16u, em1, 2u); /* SpacingEqual */
        uint32_t em2[] = { 4u, 24u }; spv_op(&tes_min, 16u, em2, 2u); /* VertexOrderCw */
        uint32_t edp[] = { 10u, 11u, 0u }; spv_op(&tes_min, 71u, edp, 3u);
        uint32_t etv[]  = { 2u }; spv_op(&tes_min, 19u, etv, 1u);
        uint32_t etfn[] = { 3u, 2u }; spv_op(&tes_min, 33u, etfn, 2u);
        uint32_t etf[]  = { 5u, 32u }; spv_op(&tes_min, 22u, etf, 2u);
        uint32_t etv4[] = { 6u, 5u, 4u }; spv_op(&tes_min, 23u, etv4, 3u);
        uint32_t etpo[] = { 7u, 3u, 6u }; spv_op(&tes_min, 32u, etpo, 3u);
        uint32_t ecf1[] = { 5u, 8u, 0x3F800000u }; spv_op(&tes_min, 43u, ecf1, 3u);
        uint32_t ecv4[] = { 6u, 9u, 8u, 8u, 8u, 8u }; spv_op(&tes_min, 44u, ecv4, 6u);
        uint32_t evp[]  = { 7u, 10u, 3u }; spv_op(&tes_min, 59u, evp, 3u);
        uint32_t efn[]  = { 2u, 4u, 0u, 3u }; spv_op(&tes_min, 54u, efn, 4u);
        uint32_t elbl[] = { 11u }; spv_op(&tes_min, 248u, elbl, 1u);
        uint32_t est[]  = { 10u, 9u }; spv_op(&tes_min, 62u, est, 2u);
        spv_op(&tes_min, 253u, nullptr, 0u);
        spv_op(&tes_min, 56u, nullptr, 0u);

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 2u;
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx sctx(&sd);
        bs_mem::Vec<uint8_t> obj_air(65536), mesh_air(65536);

        p_vk_kit_spirv_tess_req_t treq = {};
        treq.vs_words = vs_bda.w; treq.vs_word_count = vs_bda.n;
        treq.tcs_words = tcs_ssbo.w; treq.tcs_word_count = tcs_ssbo.n;
        treq.tes_words = tes_min.w; treq.tes_word_count = tes_min.n;
        treq.patch_control_points = 3u;
        p_vk_kit_spirv_tess_artifact_t tart = {};
        int trc = p_vk_kit_spirv_compile_tess_air(sctx, &treq, obj_air.data(), (uint32_t)obj_air.size(),
                                              mesh_air.data(), (uint32_t)mesh_air.size(), &tart);
        char tbuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(sctx, tbuf, (uint32_t)sizeof(tbuf));
        CHECK(trc == BS_SMELTER_OK && tart.obj_air_len > 4u && tart.mesh_air_len > 4u &&
              bs_mem_cmp(obj_air.data(), "MTLB", 4u) == 0 && bs_mem_cmp(mesh_air.data(), "MTLB", 4u) == 0,
              "R13a_TESS_BDA_AND_SHARED_UBO_SSBO", "rc=%d stats=%s", trc, tbuf);

        /* Minimal GS: InputPoints -> OutputPoints, Invocations 1, OutputVertices 1 */
        SpvBuf gs_min;
        spv_begin(&gs_min, 24u);
        uint32_t gc0[] = { 1u }; spv_op(&gs_min, 17u, gc0, 1u);
        uint32_t gc1[] = { 2u }; spv_op(&gs_min, 17u, gc1, 1u); /* Geometry */
        uint32_t gmm[] = { 0u, 1u }; spv_op(&gs_min, 14u, gmm, 2u);
        uint32_t gep[] = { 3u, 4u, 0x6E69616Du, 0u, 10u }; spv_op(&gs_min, 15u, gep, 5u);
        uint32_t gm0[] = { 4u, 19u }; spv_op(&gs_min, 16u, gm0, 2u); /* InputPoints (19) */
        uint32_t gm1[] = { 4u, 0u, 1u }; spv_op(&gs_min, 16u, gm1, 3u); /* Invocations 1 */
        uint32_t gm2[] = { 4u, 26u, 1u }; spv_op(&gs_min, 16u, gm2, 3u); /* OutputVertices 1 */
        uint32_t gm3[] = { 4u, 27u }; spv_op(&gs_min, 16u, gm3, 2u); /* OutputPoints (27) */
        uint32_t gdp[] = { 10u, 11u, 0u }; spv_op(&gs_min, 71u, gdp, 3u);
        uint32_t gtv[]  = { 2u }; spv_op(&gs_min, 19u, gtv, 1u);
        uint32_t gtfn[] = { 3u, 2u }; spv_op(&gs_min, 33u, gtfn, 2u);
        uint32_t gtf[]  = { 5u, 32u }; spv_op(&gs_min, 22u, gtf, 2u);
        uint32_t gtv4[] = { 6u, 5u, 4u }; spv_op(&gs_min, 23u, gtv4, 3u);
        uint32_t gtpo[] = { 7u, 3u, 6u }; spv_op(&gs_min, 32u, gtpo, 3u);
        uint32_t gcf1[] = { 5u, 8u, 0x3F800000u }; spv_op(&gs_min, 43u, gcf1, 3u);
        uint32_t gcv4[] = { 6u, 9u, 8u, 8u, 8u, 8u }; spv_op(&gs_min, 44u, gcv4, 6u);
        uint32_t gvp[]  = { 7u, 10u, 3u }; spv_op(&gs_min, 59u, gvp, 3u);
        uint32_t gfn[]  = { 2u, 4u, 0u, 3u }; spv_op(&gs_min, 54u, gfn, 4u);
        uint32_t glbl[] = { 11u }; spv_op(&gs_min, 248u, glbl, 1u);
        uint32_t gst[]  = { 10u, 9u }; spv_op(&gs_min, 62u, gst, 2u);
        spv_op(&gs_min, 218u, nullptr, 0u); /* OpEmitVertex */
        spv_op(&gs_min, 219u, nullptr, 0u); /* OpEndPrimitive */
        spv_op(&gs_min, 253u, nullptr, 0u);
        spv_op(&gs_min, 56u, nullptr, 0u);

        p_vk_kit_spirv_bind_entry_t gbm[1] = {};
        gbm[0].set = 0u; gbm[0].binding = 0u; gbm[0].kind = 0u;
        gbm[0].msl_idx = 0u; gbm[0].flags = P_VK_BIND_FLAG_DYNAMIC; gbm[0].aux = 0u;
        p_vk_kit_spirv_gs_req_t greq = {};
        greq.vs_words = vs_bda.w; greq.vs_word_count = vs_bda.n;
        greq.gs_words = gs_min.w; greq.gs_word_count = gs_min.n;
        greq.argbuf_set_mask = 1u; greq.bind_map_count = 1u; greq.bind_map = gbm;
        p_vk_kit_spirv_gs_artifact_t gart = {};
        TestSpirvCtx gctx(&sd);
        int grc = p_vk_kit_spirv_compile_gs_air(gctx, &greq, obj_air.data(), (uint32_t)obj_air.size(),
                                            mesh_air.data(), (uint32_t)mesh_air.size(), &gart);
        char gbuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(gctx, gbuf, (uint32_t)sizeof(gbuf));
        CHECK(grc == BS_SMELTER_OK && gart.obj_air_len > 4u && gart.mesh_air_len > 4u &&
              bs_mem_cmp(obj_air.data(), "MTLB", 4u) == 0 && bs_mem_cmp(mesh_air.data(), "MTLB", 4u) == 0,
              "R13b_GS_BDA_AND_ARGBUF_DYN_OFF", "rc=%d stats=%s", grc, gbuf);
    }

    /* R14 (Phase 4A): Remaining 11 GLSL.std.450 opcodes (81/81 complete) */
    {
        /* R14a CS: MatrixInverse (2x2, 3x3, 4x4), Modf, ModfStruct, IMix, Frexp, FrexpStruct, PackDouble2x32, UnpackDouble2x32 */
        SpvBuf cs;
        spv_begin(&cs, 96u);
        uint32_t c0[] = { 1u }; spv_op(&cs, 17u, c0, 1u);   /* Shader */
        uint32_t c1[] = { 10u }; (void)c1;
        uint32_t c2[] = { 12u }; spv_op(&cs, 17u, c2, 1u);  /* Float64 */
        /* OpExtInstImport %1 "GLSL.std.450" */
        uint32_t imp[] = { 1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u };
        spv_op(&cs, 11u, imp, 5u);
        uint32_t mm[] = { 0u, 1u }; spv_op(&cs, 14u, mm, 2u);
        uint32_t ep[] = { 5u, 4u, 0x6E69616Du, 0u }; spv_op(&cs, 15u, ep, 4u);
        uint32_t em[] = { 4u, 17u, 1u, 1u, 1u }; spv_op(&cs, 16u, em, 5u);
        uint32_t tv[]   = { 2u }; spv_op(&cs, 19u, tv, 1u);
        uint32_t tfn[]  = { 3u, 2u }; spv_op(&cs, 33u, tfn, 2u);
        uint32_t tb[]   = { 5u }; spv_op(&cs, 20u, tb, 1u);
        uint32_t tf32[] = { 6u, 32u }; spv_op(&cs, 22u, tf32, 2u);
        uint32_t tf64[] = { 7u, 64u }; spv_op(&cs, 22u, tf64, 2u);
        uint32_t ti32[] = { 8u, 32u, 1u }; spv_op(&cs, 21u, ti32, 3u);
        uint32_t tu32[] = { 9u, 32u, 0u }; spv_op(&cs, 21u, tu32, 3u);
        uint32_t tv2f[] = { 10u, 6u, 2u }; spv_op(&cs, 23u, tv2f, 3u);
        uint32_t tv3f[] = { 11u, 6u, 3u }; spv_op(&cs, 23u, tv3f, 3u);
        uint32_t tv4f[] = { 12u, 6u, 4u }; spv_op(&cs, 23u, tv4f, 3u);
        uint32_t tv2u[] = { 13u, 9u, 2u }; spv_op(&cs, 23u, tv2u, 3u);
        uint32_t tm2[]  = { 14u, 10u, 2u }; spv_op(&cs, 24u, tm2, 3u);
        uint32_t tm3[]  = { 15u, 11u, 3u }; spv_op(&cs, 24u, tm3, 3u);
        uint32_t tm4[]  = { 16u, 12u, 4u }; spv_op(&cs, 24u, tm4, 3u);
        uint32_t tsmod[]= { 17u, 6u, 6u }; spv_op(&cs, 30u, tsmod, 3u);   /* ModfStruct{f32,f32} */
        uint32_t tsfrx[]= { 18u, 6u, 8u }; spv_op(&cs, 30u, tsfrx, 3u);   /* FrexpStruct{f32,i32} */
        uint32_t tpf[]  = { 19u, 7u, 6u }; spv_op(&cs, 32u, tpf, 3u);     /* Ptr Function f32 */
        uint32_t tpi[]  = { 20u, 7u, 8u }; spv_op(&cs, 32u, tpi, 3u);     /* Ptr Function i32 */
        uint32_t cf0[]  = { 6u, 21u, 0x00000000u }; spv_op(&cs, 43u, cf0, 3u);
        uint32_t cf1[]  = { 6u, 22u, 0x3F800000u }; spv_op(&cs, 43u, cf1, 3u);
        uint32_t cf35[] = { 6u, 23u, 0x40600000u }; spv_op(&cs, 43u, cf35, 3u); /* 3.5f */
        uint32_t ci5[]  = { 8u, 24u, 5u }; spv_op(&cs, 43u, ci5, 3u);
        uint32_t ci9[]  = { 8u, 25u, 9u }; spv_op(&cs, 43u, ci9, 3u);
        uint32_t cbt[]  = { 5u, 26u }; spv_op(&cs, 41u, cbt, 2u); /* ConstantTrue */
        uint32_t cu1[]  = { 9u, 27u, 0x3FF00000u }; spv_op(&cs, 43u, cu1, 3u);
        uint32_t cv2u[] = { 13u, 28u, 27u, 27u }; spv_op(&cs, 44u, cv2u, 4u);
        uint32_t cv2a[] = { 10u, 29u, 22u, 21u }; spv_op(&cs, 44u, cv2a, 4u);
        uint32_t cv2b[] = { 10u, 30u, 21u, 22u }; spv_op(&cs, 44u, cv2b, 4u);
        uint32_t cm2[]  = { 14u, 31u, 29u, 30u }; spv_op(&cs, 44u, cm2, 4u);
        uint32_t cv3a[] = { 11u, 32u, 22u, 21u, 21u }; spv_op(&cs, 44u, cv3a, 5u);
        uint32_t cv3b[] = { 11u, 33u, 21u, 22u, 21u }; spv_op(&cs, 44u, cv3b, 5u);
        uint32_t cv3c[] = { 11u, 34u, 21u, 21u, 22u }; spv_op(&cs, 44u, cv3c, 5u);
        uint32_t cm3[]  = { 15u, 35u, 32u, 33u, 34u }; spv_op(&cs, 44u, cm3, 5u);
        uint32_t cv4a[] = { 12u, 36u, 22u, 21u, 21u, 21u }; spv_op(&cs, 44u, cv4a, 6u);
        uint32_t cv4b[] = { 12u, 37u, 21u, 22u, 21u, 21u }; spv_op(&cs, 44u, cv4b, 6u);
        uint32_t cv4c[] = { 12u, 38u, 21u, 21u, 22u, 21u }; spv_op(&cs, 44u, cv4c, 6u);
        uint32_t cv4d[] = { 12u, 39u, 21u, 21u, 21u, 22u }; spv_op(&cs, 44u, cv4d, 6u);
        uint32_t cm4[]  = { 16u, 40u, 36u, 37u, 38u, 39u }; spv_op(&cs, 44u, cm4, 6u);
        uint32_t fn[]   = { 2u, 4u, 0u, 3u }; spv_op(&cs, 54u, fn, 4u);
        uint32_t lbl[]  = { 41u }; spv_op(&cs, 248u, lbl, 1u);
        uint32_t vf[]   = { 19u, 42u, 7u }; spv_op(&cs, 59u, vf, 3u);
        uint32_t vi[]   = { 20u, 43u, 7u }; spv_op(&cs, 59u, vi, 3u);
        uint32_t e_mi2[]= { 14u, 44u, 1u, 34u, 31u }; spv_op(&cs, 12u, e_mi2, 5u); /* MatrixInverse 2x2 */
        uint32_t e_mi3[]= { 15u, 45u, 1u, 34u, 35u }; spv_op(&cs, 12u, e_mi3, 5u); /* MatrixInverse 3x3 */
        uint32_t e_mi4[]= { 16u, 46u, 1u, 34u, 40u }; spv_op(&cs, 12u, e_mi4, 5u); /* MatrixInverse 4x4 */
        uint32_t e_mod[]= { 6u,  47u, 1u, 35u, 23u, 42u }; spv_op(&cs, 12u, e_mod, 6u); /* Modf */
        uint32_t e_ms[] = { 17u, 48u, 1u, 36u, 23u }; spv_op(&cs, 12u, e_ms, 5u);  /* ModfStruct */
        uint32_t e_imx[]= { 8u,  49u, 1u, 47u, 24u, 25u, 26u }; spv_op(&cs, 12u, e_imx, 7u); /* IMix */
        uint32_t e_frx[]= { 6u,  50u, 1u, 51u, 23u, 43u }; spv_op(&cs, 12u, e_frx, 6u); /* Frexp */
        uint32_t e_fs[] = { 18u, 51u, 1u, 52u, 23u }; spv_op(&cs, 12u, e_fs, 5u);  /* FrexpStruct */
        uint32_t e_pd[] = { 7u,  52u, 1u, 59u, 28u }; spv_op(&cs, 12u, e_pd, 5u);  /* PackDouble2x32 */
        uint32_t e_ud[] = { 13u, 53u, 1u, 65u, 52u }; spv_op(&cs, 12u, e_ud, 5u);  /* UnpackDouble2x32 */
        spv_op(&cs, 253u, nullptr, 0u);
        spv_op(&cs, 56u, nullptr, 0u);

        char ebuf[512] = {};
        int r14a = compile_strict(cs, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(r14a == BS_SMELTER_OK, "R14a_GLSL450_CS_10_OPS", "rc=%d stats=%s", r14a, ebuf);

        /* R14b FS: InterpolateAtCentroid (76), InterpolateAtSample (77), InterpolateAtOffset (78) */
        SpvBuf fs;
        spv_begin(&fs, 48u);
        uint32_t fc0[] = { 1u }; spv_op(&fs, 17u, fc0, 1u);
        uint32_t fc1[] = { 24u }; spv_op(&fs, 17u, fc1, 1u); /* InterpolationFunction */
        spv_op(&fs, 11u, imp, 5u);
        spv_op(&fs, 14u, mm, 2u);
        uint32_t fep[] = { 4u, 4u, 0x6E69616Du, 0u, 12u, 14u }; spv_op(&fs, 15u, fep, 6u);
        uint32_t fem[] = { 4u, 7u }; spv_op(&fs, 16u, fem, 2u);
        uint32_t fd0[] = { 12u, 30u, 0u }; spv_op(&fs, 71u, fd0, 3u);
        uint32_t fd1[] = { 14u, 30u, 0u }; spv_op(&fs, 71u, fd1, 3u);
        uint32_t ftv[] = { 2u }; spv_op(&fs, 19u, ftv, 1u);
        uint32_t ftfn[]= { 3u, 2u }; spv_op(&fs, 33u, ftfn, 2u);
        uint32_t ftf[] = { 5u, 32u }; spv_op(&fs, 22u, ftf, 2u);
        uint32_t fti[] = { 6u, 32u, 1u }; spv_op(&fs, 21u, fti, 3u);
        uint32_t fv2[] = { 7u, 5u, 2u }; spv_op(&fs, 23u, fv2, 3u);
        uint32_t fv4[] = { 8u, 5u, 4u }; spv_op(&fs, 23u, fv4, 3u);
        uint32_t fpin[]= { 11u, 1u, 8u }; spv_op(&fs, 32u, fpin, 3u);
        uint32_t fvin[]= { 11u, 12u, 1u }; spv_op(&fs, 59u, fvin, 3u);
        uint32_t fpou[]= { 13u, 3u, 8u }; spv_op(&fs, 32u, fpou, 3u);
        uint32_t fvou[]= { 13u, 14u, 3u }; spv_op(&fs, 59u, fvou, 3u);
        uint32_t fci0[]= { 6u, 15u, 0u }; spv_op(&fs, 43u, fci0, 3u);
        uint32_t fcfh[]= { 5u, 16u, 0x3E800000u }; spv_op(&fs, 43u, fcfh, 3u); /* 0.25f */
        uint32_t foff[]= { 7u, 17u, 16u, 16u }; spv_op(&fs, 44u, foff, 4u);
        uint32_t ffn[] = { 2u, 4u, 0u, 3u }; spv_op(&fs, 54u, ffn, 4u);
        uint32_t flb[] = { 18u }; spv_op(&fs, 248u, flb, 1u);
        uint32_t ic[]  = { 8u, 19u, 1u, 76u, 12u }; spv_op(&fs, 12u, ic, 5u);
        uint32_t is[]  = { 8u, 20u, 1u, 77u, 12u, 15u }; spv_op(&fs, 12u, is, 6u);
        uint32_t io[]  = { 8u, 21u, 1u, 78u, 12u, 17u }; spv_op(&fs, 12u, io, 6u);
        uint32_t fa0[] = { 8u, 22u, 19u, 20u }; spv_op(&fs, 129u, fa0, 4u);
        uint32_t fa1[] = { 8u, 23u, 22u, 21u }; spv_op(&fs, 129u, fa1, 4u);
        uint32_t fst[] = { 14u, 23u }; spv_op(&fs, 62u, fst, 2u);
        spv_op(&fs, 253u, nullptr, 0u);
        spv_op(&fs, 56u, nullptr, 0u);

        int r14b = compile_strict(fs, BS_SMELTER_STAGE_FS, ebuf, sizeof(ebuf));
        CHECK(r14b == BS_SMELTER_OK, "R14b_GLSL450_FS_INTERP_AT", "rc=%d stats=%s", r14b, ebuf);
    }

    /* R15a: Phase 4B — Type-width polymorphic bitops (i8/i16/i64), Find*Msb/Lsb (i16/i64),
     * and cross-shape + pointer OpBitcast under STRICT_VERIFY + air-validate. */
    {
        SpvBuf cs;
        spv_begin(&cs, 128u);
        for (uint32_t cap : {1u, 11u, 22u, 23u, 39u, 9u}) spv_emit(cs, 17u, {cap});
        spv_emit(cs, 11u, {1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u}); /* GLSL.std.450 */
        spv_emit(cs, 14u, {0u, 1u});
        spv_emit(cs, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs, 19u, {2u});               /* void */
        spv_emit(cs, 33u, {3u, 2u});           /* fn */
        spv_emit(cs, 21u, {5u, 8u, 0u});       /* u8 */
        spv_emit(cs, 21u, {6u, 16u, 0u});      /* u16 */
        spv_emit(cs, 21u, {7u, 32u, 0u});      /* u32 */
        spv_emit(cs, 21u, {8u, 64u, 0u});      /* u64 */
        spv_emit(cs, 22u, {9u, 16u});          /* f16 */
        spv_emit(cs, 23u, {10u, 7u, 2u});      /* v2u32 */
        spv_emit(cs, 23u, {11u, 9u, 2u});      /* v2f16 */
        spv_emit(cs, 23u, {12u, 6u, 4u});      /* v4u16 */
        spv_emit(cs, 23u, {13u, 5u, 4u});      /* v4u8 */
        spv_emit(cs, 21u, {14u, 16u, 1u});     /* s16 */
        spv_emit(cs, 21u, {15u, 64u, 1u});     /* s64 */
        spv_emit(cs, 43u, {5u, 20u, 0xABu});
        spv_emit(cs, 43u, {6u, 21u, 0x1234u});
        spv_emit(cs, 43u, {7u, 22u, 0x12345678u});
        spv_emit(cs, 43u, {8u, 23u, 0xCAFEBABEu, 0x12345678u});
        spv_emit(cs, 43u, {7u, 24u, 2u});      /* off=2 */
        spv_emit(cs, 43u, {7u, 25u, 4u});      /* cnt=4 */
        spv_emit(cs, 43u, {14u, 26u, 0xFF80u});
        spv_emit(cs, 43u, {15u, 27u, 0x00001000u, 0x00000000u});
        spv_emit(cs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(cs, 248u, {30u});
        uint32_t nid = 31u;
        struct BitCase { uint32_t ty; uint32_t val; };
        const BitCase bcases[] = { {5u, 20u}, {6u, 21u}, {8u, 23u} };
        for (const auto &bc : bcases) {
            spv_emit(cs, 204u, {bc.ty, nid++, bc.val});                       /* BitReverse */
            spv_emit(cs, 205u, {bc.ty, nid++, bc.val});                       /* BitCount */
            spv_emit(cs, 203u, {bc.ty, nid++, bc.val, 24u, 25u});             /* BitFieldUExtract */
            spv_emit(cs, 202u, {bc.ty, nid++, bc.val, 24u, 25u});             /* BitFieldSExtract */
            spv_emit(cs, 201u, {bc.ty, nid++, bc.val, bc.val, 24u, 25u});     /* BitFieldInsert */
        }
        for (uint32_t gop : {73u, 74u, 75u}) {
            spv_emit(cs, 12u, {14u, nid++, 1u, gop, 26u});
            spv_emit(cs, 12u, {15u, nid++, 1u, gop, 27u});
        }
        uint32_t bc_v2u = nid++; spv_emit(cs, 124u, {10u, bc_v2u, 23u});      /* u64 -> v2u32 */
        spv_emit(cs, 124u, {8u, nid++, bc_v2u});                              /* v2u32 -> u64 */
        uint32_t bc_v2h = nid++; spv_emit(cs, 124u, {11u, bc_v2h, 22u});      /* u32 -> v2f16 */
        spv_emit(cs, 124u, {7u, nid++, bc_v2h});                              /* v2f16 -> u32 */
        uint32_t bc_v4s = nid++; spv_emit(cs, 124u, {12u, bc_v4s, bc_v2u});   /* v2u32 -> v4u16 */
        spv_emit(cs, 124u, {10u, nid++, bc_v4s});                             /* v4u16 -> v2u32 */
        uint32_t bc_v4b = nid++; spv_emit(cs, 124u, {13u, bc_v4b, 22u});      /* u32 -> v4u8 */
        spv_emit(cs, 124u, {7u, nid++, bc_v4b});                              /* v4u8 -> u32 */
        spv_emit(cs, 253u, {});
        spv_emit(cs, 56u, {});

        char ebuf[512] = {};
        int r15a = compile_strict(cs, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(r15a == BS_SMELTER_OK, "R15a_TYPE_WIDTH_BITOPS_AND_BITCAST", "rc=%d stats=%s", r15a, ebuf);
    }

    /* R15b: Phase 4B — Subgroup polymorphism (i8/i16/i32/i64/f16/f32, IMul/FMul,
     * Min/Max/Bitwise Inclusive/ExclusiveScan, LogicalXor, QuadBroadcast/QuadSwap(f16), AllEqual(i8)). */
    {
        SpvBuf cs;
        spv_begin(&cs, 160u);
        for (uint32_t cap : {1u, 11u, 22u, 23u, 39u, 9u, 61u, 62u, 63u, 64u, 65u, 66u}) spv_emit(cs, 17u, {cap});
        spv_emit(cs, 14u, {0u, 1u});
        spv_emit(cs, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs, 16u, {4u, 17u, 32u, 1u, 1u});
        spv_emit(cs, 19u, {2u});           /* void */
        spv_emit(cs, 33u, {3u, 2u});       /* fn */
        spv_emit(cs, 20u, {5u});           /* bool */
        spv_emit(cs, 21u, {6u, 8u, 0u});   /* u8 */
        spv_emit(cs, 21u, {7u, 16u, 1u});  /* s16 */
        spv_emit(cs, 21u, {8u, 32u, 0u});  /* u32 */
        spv_emit(cs, 21u, {9u, 64u, 1u});  /* s64 */
        spv_emit(cs, 22u, {10u, 16u});     /* f16 */
        spv_emit(cs, 22u, {11u, 32u});     /* f32 */
        spv_emit(cs, 41u, {5u, 20u});      /* true */
        spv_emit(cs, 43u, {6u, 21u, 7u});  /* u8(7) */
        spv_emit(cs, 43u, {7u, 22u, 3u});  /* s16(3) */
        spv_emit(cs, 43u, {8u, 23u, 3u});  /* scope=Subgroup(3) / u32(3) */
        spv_emit(cs, 43u, {9u, 24u, 5u, 0u}); /* s64(5) */
        spv_emit(cs, 43u, {10u, 25u, 0x3C00u}); /* f16(1.0) */
        spv_emit(cs, 43u, {11u, 26u, 0x3F800000u}); /* f32(1.0) */
        spv_emit(cs, 43u, {8u, 27u, 1u});  /* lane=1 */
        spv_emit(cs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(cs, 248u, {30u});
        uint32_t nid = 31u;
        spv_emit(cs, 336u, {5u, nid++, 23u, 21u}); /* AllEqual(u8) */
        for (uint32_t gop : {0u, 1u, 2u}) {
            spv_emit(cs, 349u, {6u, nid++, 23u, gop, 21u});  /* IAdd u8 */
            spv_emit(cs, 349u, {9u, nid++, 23u, gop, 24u});  /* IAdd s64 */
            spv_emit(cs, 351u, {8u, nid++, 23u, gop, 23u});  /* IMul u32 */
            spv_emit(cs, 351u, {9u, nid++, 23u, gop, 24u});  /* IMul s64 */
            spv_emit(cs, 352u, {10u, nid++, 23u, gop, 25u}); /* FMul f16 */
            spv_emit(cs, 352u, {11u, nid++, 23u, gop, 26u}); /* FMul f32 */
            spv_emit(cs, 353u, {7u, nid++, 23u, gop, 22u});  /* SMin s16 */
            spv_emit(cs, 354u, {6u, nid++, 23u, gop, 21u});  /* UMin u8 */
            spv_emit(cs, 355u, {11u, nid++, 23u, gop, 26u}); /* FMin f32 */
            spv_emit(cs, 356u, {9u, nid++, 23u, gop, 24u});  /* SMax s64 */
            spv_emit(cs, 359u, {8u, nid++, 23u, gop, 23u});  /* BitwiseAnd u32 */
            spv_emit(cs, 360u, {9u, nid++, 23u, gop, 24u});  /* BitwiseOr s64 */
            spv_emit(cs, 361u, {6u, nid++, 23u, gop, 21u});  /* BitwiseXor u8 */
            spv_emit(cs, 362u, {5u, nid++, 23u, gop, 20u});  /* LogicalAnd */
            spv_emit(cs, 363u, {5u, nid++, 23u, gop, 20u});  /* LogicalOr */
            spv_emit(cs, 364u, {5u, nid++, 23u, gop, 20u});  /* LogicalXor */
        }
        spv_emit(cs, 365u, {10u, nid++, 23u, 25u, 27u}); /* QuadBroadcast f16 */
        spv_emit(cs, 365u, {9u, nid++, 23u, 24u, 27u});  /* QuadBroadcast s64 */
        spv_emit(cs, 366u, {10u, nid++, 23u, 25u, 27u}); /* QuadSwap f16 */
        spv_emit(cs, 253u, {});
        spv_emit(cs, 56u, {});

        char ebuf[512] = {};
        int r15b = compile_strict(cs, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(r15b == BS_SMELTER_OK, "R15b_SUBGROUP_POLY_AND_SCANS", "rc=%d stats=%s", r15b, ebuf);
    }

    /* R16a: Phase 4C — Core SPIR-V 1.6 ops (VectorExtract/InsertDynamic, CopyMemory/Sized,
     * ArrayLength, IsFinite/IsNormal/SignBitSet/LessOrGreater/Ordered/Unordered across f16/f32/f64,
     * IsHelperInvocationEXT, SpecConstantComposite + extended SpecConstantOp). */
    {
        SpvBuf cs;
        spv_begin(&cs, 160u);
        for (uint32_t cap : {1u, 9u, 10u, 22u, 4447u /*Demote*/}) spv_emit(cs, 17u, {cap});
        spv_emit(cs, 14u, {0u, 1u});
        spv_emit(cs, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs, 16u, {4u, 17u, 1u, 1u, 1u});
        /* Decorate SSBO struct %16 with Block, runtime array %15 ArrayStride 4, var %18 set=0 bind=0 */
        spv_emit(cs, 71u, {15u, 6u, 4u});      /* ArrayStride 4 */
        spv_emit(cs, 71u, {16u, 2u});          /* Block */
        spv_emit(cs, 72u, {16u, 0u, 35u, 0u}); /* Member 0 Offset 0 */
        spv_emit(cs, 72u, {16u, 1u, 35u, 4u}); /* Member 1 Offset 4 */
        spv_emit(cs, 71u, {18u, 34u, 0u});     /* DescriptorSet 0 */
        spv_emit(cs, 71u, {18u, 33u, 0u});     /* Binding 0 */
        spv_emit(cs, 71u, {30u, 1u, 0u});      /* SpecId 0 on %30 */
        spv_emit(cs, 19u, {2u});               /* void */
        spv_emit(cs, 33u, {3u, 2u});           /* fn */
        spv_emit(cs, 20u, {5u});               /* bool */
        spv_emit(cs, 21u, {6u, 16u, 1u});      /* s16 */
        spv_emit(cs, 21u, {7u, 32u, 0u});      /* u32 */
        spv_emit(cs, 22u, {8u, 16u});          /* f16 */
        spv_emit(cs, 22u, {9u, 32u});          /* f32 */
        spv_emit(cs, 22u, {10u, 64u});         /* f64 */
        spv_emit(cs, 23u, {11u, 9u, 4u});      /* v4f32 */
        spv_emit(cs, 23u, {12u, 5u, 4u});      /* v4bool */
        spv_emit(cs, 23u, {13u, 7u, 2u});      /* v2u32 */
        spv_emit(cs, 32u, {14u, 7u, 11u});     /* ptr_fn v4f32 */
        spv_emit(cs, 29u, {15u, 7u});          /* RuntimeArray u32 */
        spv_emit(cs, 30u, {16u, 7u, 15u});     /* struct { u32, u32[] } */
        spv_emit(cs, 32u, {17u, 12u, 16u});    /* ptr_ssbo struct */
        spv_emit(cs, 59u, {17u, 18u, 12u});    /* ssbo var %18 */
        spv_emit(cs, 43u, {6u, 20u, 1u});      /* s16(1) */
        spv_emit(cs, 43u, {7u, 21u, 16u});     /* u32(16) */
        spv_emit(cs, 43u, {8u, 22u, 0x3C00u}); /* f16(1.0) */
        spv_emit(cs, 43u, {9u, 23u, 0x3F800000u}); /* f32(1.0) */
        spv_emit(cs, 43u, {10u, 24u, 0u, 0x3FF00000u}); /* f64(1.0) */
        spv_emit(cs, 44u, {11u, 25u, 23u, 23u, 23u, 23u}); /* v4f32(1) */
        /* Spec constants: %30 SpecConst u32, %31 SpecConstComposite v2u32, %32..%36 SpecConstOp */
        spv_emit(cs, 50u, {7u, 30u, 4u});                  /* OpSpecConstant u32=4 */
        spv_emit(cs, 51u, {13u, 31u, 30u, 21u});           /* OpSpecConstantComposite v2u32 */
        spv_emit(cs, 52u, {9u, 32u, 112u, 30u});           /* OpSpecConstantOp ConvertUToF */
        spv_emit(cs, 52u, {8u, 33u, 115u, 32u});           /* OpSpecConstantOp FConvert f32->f16 */
        spv_emit(cs, 52u, {13u, 34u, 79u, 31u, 31u, 1u, 0u}); /* OpSpecConstantOp VectorShuffle */
        spv_emit(cs, 52u, {13u, 35u, 82u, 21u, 34u, 0u});  /* OpSpecConstantOp CompositeInsert */
        spv_emit(cs, 52u, {6u, 36u, 200u, 20u});           /* OpSpecConstantOp Not s16 */
        spv_emit(cs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(cs, 248u, {40u});
        spv_emit(cs, 59u, {14u, 41u, 7u, 25u}); /* local v4f32 a */
        spv_emit(cs, 59u, {14u, 42u, 7u});      /* local v4f32 b */
        uint32_t nid = 43u;
        spv_emit(cs, 63u, {42u, 41u});                     /* OpCopyMemory */
        spv_emit(cs, 64u, {42u, 41u, 21u});                /* OpCopyMemorySized (16B) */
        spv_emit(cs, 77u, {9u, nid++, 25u, 20u});          /* OpVectorExtractDynamic (s16 idx) */
        spv_emit(cs, 78u, {11u, nid++, 25u, 23u, 20u});    /* OpVectorInsertDynamic (s16 idx) */
        spv_emit(cs, 68u, {7u, nid++, 18u, 1u});           /* OpArrayLength */
        /* Float predicates across f16 (%22), f32 (%23), v4f32 (%25), f64 (%24) */
        for (uint32_t pred_op : {158u, 159u, 160u}) {
            spv_emit(cs, pred_op, {5u, nid++, 22u});
            spv_emit(cs, pred_op, {5u, nid++, 23u});
            spv_emit(cs, pred_op, {12u, nid++, 25u});
            spv_emit(cs, pred_op, {5u, nid++, 24u});
        }
        for (uint32_t bin_op : {161u, 162u, 163u}) {
            spv_emit(cs, bin_op, {5u, nid++, 22u, 22u});
            spv_emit(cs, bin_op, {5u, nid++, 23u, 23u});
            spv_emit(cs, bin_op, {12u, nid++, 25u, 25u});
            spv_emit(cs, bin_op, {5u, nid++, 24u, 24u});
        }
        spv_emit(cs, 4499u, {5u, nid++});                  /* OpIsHelperInvocationEXT */
        spv_emit(cs, 253u, {});
        spv_emit(cs, 56u, {});

        char ebuf[512] = {};
        int r16a = compile_strict(cs, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(r16a == BS_SMELTER_OK, "R16a_SPIRV16_CORE_OPS_AND_SPEC", "rc=%d stats=%s", r16a, ebuf);
    }

    /* R16b: Phase 4C — Missing FS BuiltIns (SampleId, SamplePosition, SampleMask in/out,
     * PointCoord, HelperInvocation, Layer, ViewportIndex, PrimitiveId, ClipDistance) + VS CullDistance. */
    {
        SpvBuf fs;
        spv_begin(&fs, 96u);
        for (uint32_t cap : {1u, 2u /*Geometry for PrimId/Layer*/, 5u /*SampleRate*/, 32u /*ClipDist*/, 33u /*CullDist*/}) {
            spv_emit(fs, 17u, {cap});
        }
        spv_emit(fs, 14u, {0u, 1u});
        spv_emit(fs, 15u, {4u, 4u, 0x6E69616Du, 0u,
            20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u});
        spv_emit(fs, 16u, {4u, 7u});
        /* BuiltIn decorations for FS inputs & outputs */
        struct BiDec { uint32_t vid; uint32_t bi; };
        const BiDec bds[] = {
            {20u, 18u /*SampleId*/}, {21u, 19u /*SamplePosition*/}, {22u, 20u /*SampleMask in*/},
            {23u, 16u /*PointCoord*/}, {24u, 23u /*HelperInvocation*/}, {25u, 9u /*Layer*/},
            {26u, 10u /*ViewportIndex*/}, {27u, 7u /*PrimitiveId*/}, {28u, 3u /*ClipDistance*/},
            {30u, 20u /*SampleMask out*/}
        };
        for (const auto &d : bds) spv_emit(fs, 71u, {d.vid, 11u, d.bi});
        spv_emit(fs, 71u, {29u, 30u, 0u}); /* color out loc 0 */
        spv_emit(fs, 19u, {2u});           /* void */
        spv_emit(fs, 33u, {3u, 2u});       /* fn */
        spv_emit(fs, 20u, {5u});           /* bool */
        spv_emit(fs, 21u, {6u, 32u, 0u});  /* u32 */
        spv_emit(fs, 22u, {7u, 32u});      /* f32 */
        spv_emit(fs, 23u, {8u, 7u, 2u});   /* v2f32 */
        spv_emit(fs, 23u, {9u, 7u, 4u});   /* v4f32 */
        spv_emit(fs, 43u, {6u, 10u, 1u});  /* u32(1) */
        spv_emit(fs, 43u, {6u, 11u, 0u});  /* u32(0) */
        spv_emit(fs, 28u, {12u, 6u, 10u}); /* arr<u32, 1> */
        spv_emit(fs, 28u, {13u, 7u, 10u}); /* arr<f32, 1> */
        /* Input/Output pointer types + vars */
        spv_emit(fs, 32u, {14u, 1u, 6u});  /* in u32 */
        spv_emit(fs, 32u, {15u, 1u, 8u});  /* in v2f32 */
        spv_emit(fs, 32u, {16u, 1u, 12u}); /* in arr<u32,1> */
        spv_emit(fs, 32u, {17u, 1u, 5u});  /* in bool */
        spv_emit(fs, 32u, {18u, 1u, 13u}); /* in arr<f32,1> */
        spv_emit(fs, 32u, {19u, 3u, 9u});  /* out v4f32 */
        spv_emit(fs, 32u, {31u, 3u, 12u}); /* out arr<u32,1> */
        spv_emit(fs, 32u, {32u, 3u, 6u});  /* out u32 */
        spv_emit(fs, 32u, {33u, 1u, 7u});  /* in f32 */
        spv_emit(fs, 59u, {14u, 20u, 1u}); /* SampleId */
        spv_emit(fs, 59u, {15u, 21u, 1u}); /* SamplePosition */
        spv_emit(fs, 59u, {16u, 22u, 1u}); /* SampleMask in */
        spv_emit(fs, 59u, {15u, 23u, 1u}); /* PointCoord */
        spv_emit(fs, 59u, {17u, 24u, 1u}); /* HelperInvocation */
        spv_emit(fs, 59u, {14u, 25u, 1u}); /* Layer */
        spv_emit(fs, 59u, {14u, 26u, 1u}); /* ViewportIndex */
        spv_emit(fs, 59u, {14u, 27u, 1u}); /* PrimitiveId */
        spv_emit(fs, 59u, {18u, 28u, 1u}); /* ClipDistance in */
        spv_emit(fs, 59u, {19u, 29u, 3u}); /* Color out */
        spv_emit(fs, 59u, {31u, 30u, 3u}); /* SampleMask out */
        spv_emit(fs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(fs, 248u, {40u});
        uint32_t nid = 41u;
        uint32_t l_sid = nid++; spv_emit(fs, 61u, {6u, l_sid, 20u});
        uint32_t l_spos = nid++; spv_emit(fs, 61u, {8u, l_spos, 21u});
        uint32_t p_smi = nid++; spv_emit(fs, 65u, {14u, p_smi, 22u, 11u});
        uint32_t l_smi = nid++; spv_emit(fs, 61u, {6u, l_smi, p_smi});
        uint32_t l_pc = nid++; spv_emit(fs, 61u, {8u, l_pc, 23u});
        uint32_t l_hlp = nid++; spv_emit(fs, 61u, {5u, l_hlp, 24u});
        uint32_t l_lay = nid++; spv_emit(fs, 61u, {6u, l_lay, 25u});
        uint32_t l_vp = nid++; spv_emit(fs, 61u, {6u, l_vp, 26u});
        uint32_t l_pid = nid++; spv_emit(fs, 61u, {6u, l_pid, 27u});
        uint32_t p_cd = nid++; spv_emit(fs, 65u, {33u, p_cd, 28u, 11u});
        uint32_t l_cd = nid++; spv_emit(fs, 61u, {7u, l_cd, p_cd});
        uint32_t u0 = nid++; spv_emit(fs, 128u, {6u, u0, l_sid, l_lay});
        uint32_t u1 = nid++; spv_emit(fs, 128u, {6u, u1, l_vp, l_pid});
        uint32_t u2 = nid++; spv_emit(fs, 128u, {6u, u2, u0, u1});
        uint32_t f0 = nid++; spv_emit(fs, 112u, {7u, f0, u2});
        uint32_t f1 = nid++; spv_emit(fs, 81u, {7u, f1, l_spos, 0u});
        uint32_t f2 = nid++; spv_emit(fs, 81u, {7u, f2, l_pc, 1u});
        uint32_t f3 = nid++; spv_emit(fs, 169u, {7u, f3, l_hlp, f0, l_cd});
        uint32_t col = nid++; spv_emit(fs, 80u, {9u, col, f0, f1, f2, f3});
        spv_emit(fs, 62u, {29u, col});
        uint32_t p_smo = nid++; spv_emit(fs, 65u, {32u, p_smo, 30u, 11u});
        spv_emit(fs, 62u, {p_smo, l_smi});
        spv_emit(fs, 253u, {});
        spv_emit(fs, 56u, {});

        char ebuf[512] = {};
        int r16b = compile_strict(fs, BS_SMELTER_STAGE_FS, ebuf, sizeof(ebuf));
        CHECK(r16b == BS_SMELTER_OK, "R16b_FS_BUILTINS_MATRIX", "rc=%d stats=%s", r16b, ebuf);
    }

    /* R17 (Phase 4D): Embedded-stage aggregate I/O (Struct{vec4, mat2}, Array<vec4,2>, gl_PerVertex ClipDistance)
     * across VS -> TCS -> TES and VS -> GS under STRICT_VERIFY. */
    {
        /* Shared VS: writes gl_PerVertex{Position, ClipDistance[1]}, loc=0 Struct{v4, mat2}, loc=3 v4[2] */
        SpvBuf vs;
        spv_begin(&vs, 80u);
        for (uint32_t cap : {1u, 32u /*ClipDistance*/}) spv_emit(vs, 17u, {cap});
        spv_emit(vs, 14u, {0u, 1u});
        spv_emit(vs, 15u, {0u, 4u, 0x6E69616Du, 0u, 20u, 21u, 22u});
        spv_emit(vs, 71u, {10u, 2u});            /* gl_PerVertex Block */
        spv_emit(vs, 72u, {10u, 0u, 11u, 0u});   /* Position */
        spv_emit(vs, 72u, {10u, 1u, 11u, 3u});   /* ClipDistance */
        spv_emit(vs, 71u, {21u, 30u, 0u});       /* Struct{v4, mat2} at loc=0 */
        spv_emit(vs, 71u, {22u, 30u, 3u});       /* Array<v4, 2> at loc=3 */
        spv_emit(vs, 19u, {2u});                 /* void */
        spv_emit(vs, 33u, {3u, 2u});             /* fn */
        spv_emit(vs, 22u, {5u, 32u});            /* f32 */
        spv_emit(vs, 21u, {6u, 32u, 0u});        /* u32 */
        spv_emit(vs, 23u, {7u, 5u, 2u});         /* v2f */
        spv_emit(vs, 23u, {8u, 5u, 4u});         /* v4f */
        spv_emit(vs, 24u, {9u, 7u, 2u});         /* mat2 */
        spv_emit(vs, 43u, {6u, 15u, 1u});        /* u32(1) */
        spv_emit(vs, 43u, {6u, 16u, 2u});        /* u32(2) */
        spv_emit(vs, 43u, {6u, 17u, 0u});        /* u32(0) */
        spv_emit(vs, 28u, {11u, 5u, 15u});       /* f32[1] */
        spv_emit(vs, 30u, {10u, 8u, 11u});       /* gl_PerVertex{v4f, f32[1]} */
        spv_emit(vs, 30u, {12u, 8u, 9u});        /* Struct{v4f, mat2} */
        spv_emit(vs, 28u, {13u, 8u, 16u});       /* v4f[2] */
        spv_emit(vs, 32u, {14u, 3u, 10u});       /* out gl_PerVertex */
        spv_emit(vs, 32u, {18u, 3u, 12u});       /* out Struct */
        spv_emit(vs, 32u, {19u, 3u, 13u});       /* out v4f[2] */
        spv_emit(vs, 32u, {23u, 3u, 8u});        /* out v4f */
        spv_emit(vs, 32u, {24u, 3u, 5u});        /* out f32 */
        spv_emit(vs, 32u, {25u, 3u, 9u});        /* out mat2 */
        spv_emit(vs, 59u, {14u, 20u, 3u});       /* gl_PerVertex var */
        spv_emit(vs, 59u, {18u, 21u, 3u});       /* Struct var */
        spv_emit(vs, 59u, {19u, 22u, 3u});       /* Array var */
        spv_emit(vs, 43u, {5u, 26u, 0x3F800000u}); /* 1.0f */
        spv_emit(vs, 44u, {7u, 27u, 26u, 26u});  /* v2f(1) */
        spv_emit(vs, 44u, {8u, 28u, 26u, 26u, 26u, 26u}); /* v4f(1) */
        spv_emit(vs, 44u, {9u, 29u, 27u, 27u});  /* mat2(1) */
        spv_emit(vs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(vs, 248u, {30u});
        uint32_t nid = 31u;
        uint32_t pp = nid++; spv_emit(vs, 65u, {23u, pp, 20u, 17u}); spv_emit(vs, 62u, {pp, 28u});
        uint32_t pc = nid++; spv_emit(vs, 65u, {24u, pc, 20u, 15u, 17u}); spv_emit(vs, 62u, {pc, 26u});
        uint32_t ps0 = nid++; spv_emit(vs, 65u, {23u, ps0, 21u, 17u}); spv_emit(vs, 62u, {ps0, 28u});
        uint32_t ps1 = nid++; spv_emit(vs, 65u, {25u, ps1, 21u, 15u}); spv_emit(vs, 62u, {ps1, 29u});
        uint32_t pa0 = nid++; spv_emit(vs, 65u, {23u, pa0, 22u, 17u}); spv_emit(vs, 62u, {pa0, 28u});
        uint32_t pa1 = nid++; spv_emit(vs, 65u, {23u, pa1, 22u, 15u}); spv_emit(vs, 62u, {pa1, 28u});
        spv_emit(vs, 253u, {});
        spv_emit(vs, 56u, {});

        /* TCS: reads in_agg[0], gl_in[0].ClipDistance[0], writes out_agg[0] + tess levels */
        SpvBuf tcs;
        spv_begin(&tcs, 96u);
        for (uint32_t cap : {1u, 10u, 32u}) spv_emit(tcs, 17u, {cap});
        spv_emit(tcs, 14u, {0u, 1u});
        spv_emit(tcs, 15u, {1u, 4u, 0x6E69616Du, 0u, 20u, 21u, 22u, 23u, 24u, 25u, 26u});
        spv_emit(tcs, 16u, {4u, 26u, 3u});       /* OutputVertices 3 */
        spv_emit(tcs, 71u, {10u, 2u});
        spv_emit(tcs, 72u, {10u, 0u, 11u, 0u});  /* Position */
        spv_emit(tcs, 72u, {10u, 1u, 11u, 3u});  /* ClipDistance */
        spv_emit(tcs, 71u, {21u, 30u, 0u});      /* in Struct[3] loc=0 */
        spv_emit(tcs, 71u, {22u, 30u, 3u});      /* in (v4f[2])[3] loc=3 */
        spv_emit(tcs, 71u, {23u, 30u, 0u});      /* out Struct[3] loc=0 */
        spv_emit(tcs, 71u, {24u, 30u, 3u});      /* out (v4f[2])[3] loc=3 */
        spv_emit(tcs, 71u, {25u, 11u, 11u});     /* TessLevelOuter */
        spv_emit(tcs, 71u, {26u, 11u, 12u});     /* TessLevelInner */
        spv_emit(tcs, 19u, {2u}); spv_emit(tcs, 33u, {3u, 2u});
        spv_emit(tcs, 22u, {5u, 32u}); spv_emit(tcs, 21u, {6u, 32u, 0u});
        spv_emit(tcs, 23u, {7u, 5u, 2u}); spv_emit(tcs, 23u, {8u, 5u, 4u}); spv_emit(tcs, 24u, {9u, 7u, 2u});
        spv_emit(tcs, 43u, {6u, 15u, 1u}); spv_emit(tcs, 43u, {6u, 16u, 2u});
        spv_emit(tcs, 43u, {6u, 17u, 0u}); spv_emit(tcs, 43u, {6u, 18u, 3u}); spv_emit(tcs, 43u, {6u, 19u, 4u});
        spv_emit(tcs, 28u, {11u, 5u, 15u});      /* f32[1] */
        spv_emit(tcs, 30u, {10u, 8u, 11u});      /* gl_PerVertex */
        spv_emit(tcs, 30u, {12u, 8u, 9u});       /* Struct{v4f, mat2} */
        spv_emit(tcs, 28u, {13u, 8u, 16u});      /* v4f[2] */
        spv_emit(tcs, 28u, {30u, 10u, 18u});     /* gl_PerVertex[3] */
        spv_emit(tcs, 28u, {31u, 12u, 18u});     /* Struct[3] */
        spv_emit(tcs, 28u, {32u, 13u, 18u});     /* (v4f[2])[3] */
        spv_emit(tcs, 28u, {33u, 5u, 19u});      /* f32[4] */
        spv_emit(tcs, 28u, {34u, 5u, 16u});      /* f32[2] */
        spv_emit(tcs, 32u, {35u, 1u, 30u});      /* in gl_PerVertex[3] */
        spv_emit(tcs, 32u, {36u, 1u, 31u});      /* in Struct[3] */
        spv_emit(tcs, 32u, {37u, 1u, 32u});      /* in (v4f[2])[3] */
        spv_emit(tcs, 32u, {38u, 3u, 31u});      /* out Struct[3] */
        spv_emit(tcs, 32u, {39u, 3u, 32u});      /* out (v4f[2])[3] */
        spv_emit(tcs, 32u, {40u, 3u, 33u});      /* out f32[4] */
        spv_emit(tcs, 32u, {41u, 3u, 34u});      /* out f32[2] */
        spv_emit(tcs, 32u, {42u, 1u, 12u});      /* in Struct */
        spv_emit(tcs, 32u, {43u, 3u, 12u});      /* out Struct */
        spv_emit(tcs, 32u, {44u, 1u, 13u});      /* in v4f[2] */
        spv_emit(tcs, 32u, {45u, 3u, 13u});      /* out v4f[2] */
        spv_emit(tcs, 32u, {46u, 1u, 5u});       /* in f32 */
        spv_emit(tcs, 32u, {47u, 3u, 5u});       /* out f32 */
        spv_emit(tcs, 59u, {35u, 20u, 1u});      /* gl_in */
        spv_emit(tcs, 59u, {36u, 21u, 1u});      /* in_struct */
        spv_emit(tcs, 59u, {37u, 22u, 1u});      /* in_arr */
        spv_emit(tcs, 59u, {38u, 23u, 3u});      /* out_struct */
        spv_emit(tcs, 59u, {39u, 24u, 3u});      /* out_arr */
        spv_emit(tcs, 59u, {40u, 25u, 3u});      /* tlo */
        spv_emit(tcs, 59u, {41u, 26u, 3u});      /* tli */
        spv_emit(tcs, 43u, {5u, 48u, 0x40000000u}); /* 2.0f */
        spv_emit(tcs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(tcs, 248u, {50u});
        uint32_t tnid = 51u;
        uint32_t pic = tnid++; spv_emit(tcs, 65u, {46u, pic, 20u, 17u, 15u, 17u}); /* gl_in[0].ClipDistance[0] */
        uint32_t lic = tnid++; spv_emit(tcs, 61u, {5u, lic, pic});
        uint32_t pis = tnid++; spv_emit(tcs, 65u, {42u, pis, 21u, 17u});
        uint32_t lis = tnid++; spv_emit(tcs, 61u, {12u, lis, pis});               /* whole-Struct load */
        uint32_t pos = tnid++; spv_emit(tcs, 65u, {43u, pos, 23u, 17u});
        spv_emit(tcs, 62u, {pos, lis});                                           /* whole-Struct store */
        uint32_t pia = tnid++; spv_emit(tcs, 65u, {44u, pia, 22u, 17u});
        uint32_t lia = tnid++; spv_emit(tcs, 61u, {13u, lia, pia});               /* whole-Array load */
        uint32_t poa = tnid++; spv_emit(tcs, 65u, {45u, poa, 24u, 17u});
        spv_emit(tcs, 62u, {poa, lia});                                           /* whole-Array store */
        uint32_t tlv = tnid++; spv_emit(tcs, 129u, {5u, tlv, 48u, lic});
        uint32_t pto = tnid++; spv_emit(tcs, 65u, {47u, pto, 25u, 17u}); spv_emit(tcs, 62u, {pto, tlv});
        uint32_t pti = tnid++; spv_emit(tcs, 65u, {47u, pti, 26u, 17u}); spv_emit(tcs, 62u, {pti, tlv});
        spv_emit(tcs, 253u, {}); spv_emit(tcs, 56u, {});

        /* TES: reads Struct[3] + (v4f[2])[3], outputs gl_Position */
        SpvBuf tes;
        spv_begin(&tes, 64u);
        for (uint32_t cap : {1u, 10u}) spv_emit(tes, 17u, {cap});
        spv_emit(tes, 14u, {0u, 1u});
        spv_emit(tes, 15u, {2u, 4u, 0x6E69616Du, 0u, 20u, 21u, 22u});
        spv_emit(tes, 16u, {4u, 19u}); spv_emit(tes, 16u, {4u, 21u}); spv_emit(tes, 16u, {4u, 24u});
        spv_emit(tes, 71u, {20u, 11u, 0u}); spv_emit(tes, 71u, {21u, 30u, 0u}); spv_emit(tes, 71u, {22u, 30u, 3u});
        spv_emit(tes, 19u, {2u}); spv_emit(tes, 33u, {3u, 2u});
        spv_emit(tes, 22u, {5u, 32u}); spv_emit(tes, 21u, {6u, 32u, 0u});
        spv_emit(tes, 23u, {7u, 5u, 2u}); spv_emit(tes, 23u, {8u, 5u, 4u}); spv_emit(tes, 24u, {9u, 7u, 2u});
        spv_emit(tes, 43u, {6u, 15u, 1u}); spv_emit(tes, 43u, {6u, 16u, 2u});
        spv_emit(tes, 43u, {6u, 17u, 0u}); spv_emit(tes, 43u, {6u, 18u, 3u});
        spv_emit(tes, 30u, {12u, 8u, 9u}); spv_emit(tes, 28u, {13u, 8u, 16u});
        spv_emit(tes, 28u, {14u, 12u, 18u}); spv_emit(tes, 28u, {19u, 13u, 18u});
        spv_emit(tes, 32u, {23u, 3u, 8u}); spv_emit(tes, 32u, {24u, 1u, 14u}); spv_emit(tes, 32u, {25u, 1u, 19u});
        spv_emit(tes, 32u, {26u, 1u, 8u});
        spv_emit(tes, 59u, {23u, 20u, 3u}); spv_emit(tes, 59u, {24u, 21u, 1u}); spv_emit(tes, 59u, {25u, 22u, 1u});
        spv_emit(tes, 54u, {2u, 4u, 0u, 3u}); spv_emit(tes, 248u, {30u});
        uint32_t enid = 31u;
        uint32_t pe0 = enid++; spv_emit(tes, 65u, {26u, pe0, 21u, 17u, 17u}); /* in_struct[0].v4 */
        uint32_t le0 = enid++; spv_emit(tes, 61u, {8u, le0, pe0});
        uint32_t pe1 = enid++; spv_emit(tes, 65u, {26u, pe1, 22u, 17u, 15u}); /* in_arr[0][1] */
        uint32_t le1 = enid++; spv_emit(tes, 61u, {8u, le1, pe1});
        uint32_t esum = enid++; spv_emit(tes, 129u, {8u, esum, le0, le1});
        spv_emit(tes, 62u, {20u, esum});
        spv_emit(tes, 253u, {}); spv_emit(tes, 56u, {});

        /* GS: InputPoints -> OutputPoints, reads gl_in[0].Position + gl_in[0].ClipDistance[0] + in_struct[0] */
        SpvBuf gs;
        spv_begin(&gs, 64u);
        for (uint32_t cap : {1u, 2u, 32u}) spv_emit(gs, 17u, {cap});
        spv_emit(gs, 14u, {0u, 1u});
        spv_emit(gs, 15u, {3u, 4u, 0x6E69616Du, 0u, 20u, 21u, 22u});
        spv_emit(gs, 16u, {4u, 19u}); spv_emit(gs, 16u, {4u, 0u, 1u});
        spv_emit(gs, 16u, {4u, 26u, 1u}); spv_emit(gs, 16u, {4u, 27u});
        spv_emit(gs, 71u, {10u, 2u});
        spv_emit(gs, 72u, {10u, 0u, 11u, 0u}); spv_emit(gs, 72u, {10u, 1u, 11u, 3u});
        spv_emit(gs, 71u, {20u, 11u, 0u}); spv_emit(gs, 71u, {22u, 30u, 0u});
        spv_emit(gs, 19u, {2u}); spv_emit(gs, 33u, {3u, 2u});
        spv_emit(gs, 22u, {5u, 32u}); spv_emit(gs, 21u, {6u, 32u, 0u});
        spv_emit(gs, 23u, {7u, 5u, 2u}); spv_emit(gs, 23u, {8u, 5u, 4u}); spv_emit(gs, 24u, {9u, 7u, 2u});
        spv_emit(gs, 43u, {6u, 15u, 1u}); spv_emit(gs, 43u, {6u, 17u, 0u});
        spv_emit(gs, 28u, {11u, 5u, 15u}); spv_emit(gs, 30u, {10u, 8u, 11u}); spv_emit(gs, 30u, {12u, 8u, 9u});
        spv_emit(gs, 28u, {13u, 10u, 15u}); spv_emit(gs, 28u, {14u, 12u, 15u});
        spv_emit(gs, 32u, {23u, 3u, 8u}); spv_emit(gs, 32u, {24u, 1u, 13u}); spv_emit(gs, 32u, {25u, 1u, 14u});
        spv_emit(gs, 32u, {26u, 1u, 8u}); spv_emit(gs, 32u, {27u, 1u, 5u});
        spv_emit(gs, 59u, {23u, 20u, 3u}); spv_emit(gs, 59u, {24u, 21u, 1u}); spv_emit(gs, 59u, {25u, 22u, 1u});
        spv_emit(gs, 54u, {2u, 4u, 0u, 3u}); spv_emit(gs, 248u, {30u});
        uint32_t gnid = 31u;
        uint32_t gp0 = gnid++; spv_emit(gs, 65u, {26u, gp0, 21u, 17u, 17u});      /* gl_in[0].Position */
        uint32_t lp0 = gnid++; spv_emit(gs, 61u, {8u, lp0, gp0});
        uint32_t gc0 = gnid++; spv_emit(gs, 65u, {27u, gc0, 21u, 17u, 15u, 17u}); /* gl_in[0].ClipDistance[0] */
        uint32_t lc0 = gnid++; spv_emit(gs, 61u, {5u, lc0, gc0});
        uint32_t gs0 = gnid++; spv_emit(gs, 65u, {26u, gs0, 22u, 17u, 17u});      /* in_struct[0].v4 */
        uint32_t ls0 = gnid++; spv_emit(gs, 61u, {8u, ls0, gs0});
        uint32_t gsum = gnid++; spv_emit(gs, 129u, {8u, gsum, lp0, ls0});
        uint32_t gpos = gnid++; spv_emit(gs, 142u, {8u, gpos, gsum, lc0});
        spv_emit(gs, 62u, {20u, gpos});
        spv_emit(gs, 218u, {}); spv_emit(gs, 219u, {});
        spv_emit(gs, 253u, {}); spv_emit(gs, 56u, {});

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 2u;
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx sctx(&sd);
        bs_mem::Vec<uint8_t> obj_air(65536), mesh_air(65536);

        p_vk_kit_spirv_tess_req_t treq = {};
        treq.vs_words = vs.w; treq.vs_word_count = vs.n;
        treq.tcs_words = tcs.w; treq.tcs_word_count = tcs.n;
        treq.tes_words = tes.w; treq.tes_word_count = tes.n;
        treq.patch_control_points = 3u;
        p_vk_kit_spirv_tess_artifact_t tart = {};
        int r17a = p_vk_kit_spirv_compile_tess_air(sctx, &treq, obj_air.data(), (uint32_t)obj_air.size(),
                                               mesh_air.data(), (uint32_t)mesh_air.size(), &tart);
        char ebuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(sctx, ebuf, (uint32_t)sizeof(ebuf));
        CHECK(r17a == BS_SMELTER_OK && tart.obj_air_len > 4u && tart.mesh_air_len > 4u,
              "R17a_TESS_AGGREGATE_IO", "rc=%d stats=%s", r17a, ebuf);

        p_vk_kit_spirv_gs_req_t greq = {};
        greq.vs_words = vs.w; greq.vs_word_count = vs.n;
        greq.gs_words = gs.w; greq.gs_word_count = gs.n;
        p_vk_kit_spirv_gs_artifact_t gart = {};
        int r17b = p_vk_kit_spirv_compile_gs_air(sctx, &greq, obj_air.data(), (uint32_t)obj_air.size(),
                                             mesh_air.data(), (uint32_t)mesh_air.size(), &gart);
        p_vk_kit_spirv_format_reject_stats(sctx, ebuf, (uint32_t)sizeof(ebuf));
        CHECK(r17b == BS_SMELTER_OK && gart.obj_air_len > 4u && gart.mesh_air_len > 4u,
              "R17b_GS_AGGREGATE_IO_AND_PERVERTEX", "rc=%d stats=%s", r17b, ebuf);
    }

    /* R18a (Enshrouded 9 G-buffer FS rejects): OpAccessChain with dynamic vector component
     * index into StorageClass::Input vec4 feeding OpLoad %float -> OpPhi %float. */
    {
        SpvBuf fs;
        spv_begin(&fs, 64u);
        spv_emit(fs, 17u, {1u});                                       /* OpCapability Shader */
        spv_emit(fs, 14u, {0u, 1u});                                   /* OpMemoryModel Logical GLSL450 */
        spv_emit(fs, 15u, {4u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u});   /* OpEntryPoint Fragment */
        spv_emit(fs, 16u, {4u, 7u});                                   /* OriginUpperLeft */
        spv_emit(fs, 71u, {10u, 30u, 0u});                             /* Location 0 input v4 */
        spv_emit(fs, 71u, {11u, 11u, 15u});                            /* BuiltIn FragCoord */
        spv_emit(fs, 71u, {12u, 30u, 0u});                             /* Location 0 output v4 */
        spv_emit(fs, 19u, {2u});                                       /* void */
        spv_emit(fs, 33u, {3u, 2u});                                   /* fn() */
        spv_emit(fs, 22u, {5u, 32u});                                  /* float */
        spv_emit(fs, 21u, {6u, 32u, 0u});                              /* uint */
        spv_emit(fs, 20u, {7u});                                       /* bool */
        spv_emit(fs, 23u, {8u, 5u, 4u});                               /* v4float */
        spv_emit(fs, 32u, {9u, 1u, 8u});                               /* Input* v4float */
        spv_emit(fs, 32u, {13u, 1u, 5u});                              /* Input* float */
        spv_emit(fs, 32u, {14u, 3u, 8u});                              /* Output* v4float */
        spv_emit(fs, 43u, {6u, 15u, 3u});                              /* uint 3 */
        spv_emit(fs, 43u, {6u, 16u, 0u});                              /* uint 0 */
        spv_emit(fs, 43u, {5u, 17u, 0u});                              /* float 0.0 */
        spv_emit(fs, 59u, {9u, 10u, 1u});                              /* %10 Input v4 */
        spv_emit(fs, 59u, {9u, 11u, 1u});                              /* %11 FragCoord */
        spv_emit(fs, 59u, {14u, 12u, 3u});                             /* %12 Output v4 */
        spv_emit(fs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(fs, 248u, {20u});                                     /* entry */
        spv_emit(fs, 61u, {8u, 21u, 11u});                             /* fc = load FragCoord */
        spv_emit(fs, 81u, {5u, 22u, 21u, 0u});                         /* fc.x */
        spv_emit(fs, 109u, {6u, 23u, 22u});                            /* uint(fc.x) */
        spv_emit(fs, 199u, {6u, 24u, 23u, 15u});                       /* dyn_idx = uint(fc.x) & 3u */
        spv_emit(fs, 170u, {7u, 25u, 24u, 16u});                       /* cond = dyn_idx == 0 */
        spv_emit(fs, 250u, {25u, 26u, 27u});
        spv_emit(fs, 248u, {26u});                                     /* then: dyn index into Input v4 */
        spv_emit(fs, 65u, {13u, 28u, 10u, 24u});                       /* ptr_Input_float %10 %dyn_idx */
        spv_emit(fs, 61u, {5u, 29u, 28u});                             /* scalar float load */
        spv_emit(fs, 249u, {27u});
        spv_emit(fs, 248u, {27u});                                     /* merge */
        spv_emit(fs, 245u, {5u, 30u, 17u, 20u, 29u, 26u});             /* OpPhi %float */
        spv_emit(fs, 80u, {8u, 31u, 30u, 30u, 30u, 30u});
        spv_emit(fs, 62u, {12u, 31u});
        spv_emit(fs, 253u, {}); spv_emit(fs, 56u, {});
        char ebuf[512] = {};
        int rc = compile_strict(fs, BS_SMELTER_STAGE_FS, ebuf, sizeof(ebuf));
        CHECK(rc == BS_SMELTER_OK, "R18a_FS_INPUT_DYN_COMP_INDEX", "rc=%d stats=%s", rc, ebuf);
    }

    /* R18b (Enshrouded 9 Tessellation rejects): embedded VS inside tessellation pipeline
     * contains OpSwitch whose default block executes OpUnreachable (must not poison constants). */
    {
        /* VS: switch(VertexIndex) { case 0: ... default: OpUnreachable } -> Position */
        SpvBuf vs;
        spv_begin(&vs, 64u);
        spv_emit(vs, 17u, {1u});
        spv_emit(vs, 14u, {0u, 1u});
        spv_emit(vs, 15u, {0u, 4u, 0x6E69616Du, 0u, 10u, 11u});
        spv_emit(vs, 71u, {10u, 11u, 42u});                            /* VertexIndex */
        spv_emit(vs, 71u, {11u, 11u, 0u});                             /* Position */
        spv_emit(vs, 19u, {2u}); spv_emit(vs, 33u, {3u, 2u});
        spv_emit(vs, 22u, {5u, 32u}); spv_emit(vs, 21u, {6u, 32u, 0u});
        spv_emit(vs, 23u, {8u, 5u, 4u});
        spv_emit(vs, 32u, {9u, 1u, 6u}); spv_emit(vs, 32u, {12u, 3u, 8u});
        spv_emit(vs, 43u, {5u, 15u, 0x3F800000u});                     /* 1.0f */
        spv_emit(vs, 44u, {8u, 16u, 15u, 15u, 15u, 15u});
        spv_emit(vs, 59u, {9u, 10u, 1u}); spv_emit(vs, 59u, {12u, 11u, 3u});
        spv_emit(vs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(vs, 248u, {20u});
        spv_emit(vs, 61u, {6u, 21u, 10u});
        spv_emit(vs, 251u, {21u, 22u, 0u, 23u});                       /* OpSwitch -> default 22, case 0 -> 23 */
        spv_emit(vs, 248u, {22u});                                     /* default: OpUnreachable */
        spv_emit(vs, 255u, {});
        spv_emit(vs, 248u, {23u});
        spv_emit(vs, 62u, {11u, 16u});
        spv_emit(vs, 253u, {}); spv_emit(vs, 56u, {});

        /* Minimal TES: Triangles, SpacingEqual, VertexOrderCw -> Position */
        SpvBuf tes;
        spv_begin(&tes, 32u);
        for (uint32_t cap : {1u, 10u}) spv_emit(tes, 17u, {cap});
        spv_emit(tes, 14u, {0u, 1u});
        spv_emit(tes, 15u, {2u, 4u, 0x6E69616Du, 0u, 11u});
        spv_emit(tes, 16u, {4u, 19u}); spv_emit(tes, 16u, {4u, 21u}); spv_emit(tes, 16u, {4u, 24u});
        spv_emit(tes, 71u, {11u, 11u, 0u});
        spv_emit(tes, 19u, {2u}); spv_emit(tes, 33u, {3u, 2u});
        spv_emit(tes, 22u, {5u, 32u}); spv_emit(tes, 23u, {8u, 5u, 4u});
        spv_emit(tes, 32u, {12u, 3u, 8u});
        spv_emit(tes, 43u, {5u, 15u, 0x3F800000u});
        spv_emit(tes, 44u, {8u, 16u, 15u, 15u, 15u, 15u});
        spv_emit(tes, 59u, {12u, 11u, 3u});
        spv_emit(tes, 54u, {2u, 4u, 0u, 3u});
        spv_emit(tes, 248u, {20u});
        spv_emit(tes, 62u, {11u, 16u});
        spv_emit(tes, 253u, {}); spv_emit(tes, 56u, {});

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 2u;
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx sctx(&sd);
        bs_mem::Vec<uint8_t> obj_air(65536), mesh_air(65536);
        p_vk_kit_spirv_tess_req_t treq = {};
        treq.vs_words = vs.w; treq.vs_word_count = vs.n;
        treq.tes_words = tes.w; treq.tes_word_count = tes.n;
        treq.patch_control_points = 3u;
        p_vk_kit_spirv_tess_artifact_t tart = {};
        int rc = p_vk_kit_spirv_compile_tess_air(sctx, &treq, obj_air.data(), (uint32_t)obj_air.size(),
                                             mesh_air.data(), (uint32_t)mesh_air.size(), &tart);
        char ebuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(sctx, ebuf, (uint32_t)sizeof(ebuf));
        CHECK(rc == BS_SMELTER_OK && tart.obj_air_len > 4u && tart.mesh_air_len > 4u,
              "R18b_TESS_EMBED_UNREACHABLE", "rc=%d stats=%s", rc, ebuf);
    }

    /* R18c (DOOM 2016 SimulateParticle CS reject): OpStore of %uint into %_ptr_Function_bool
     * struct member followed by OpLoad %bool -> OpLogicalOr %bool. */
    {
        SpvBuf cs;
        spv_begin(&cs, 64u);
        spv_emit(cs, 17u, {1u});
        spv_emit(cs, 14u, {0u, 1u});
        spv_emit(cs, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs, 71u, {10u, 6u, 4u});                              /* ArrayStride 4 */
        spv_emit(cs, 71u, {11u, 3u});                                  /* BufferBlock */
        spv_emit(cs, 72u, {11u, 0u, 35u, 0u});                         /* Offset 0 */
        spv_emit(cs, 71u, {13u, 34u, 0u}); spv_emit(cs, 71u, {13u, 33u, 0u});
        spv_emit(cs, 19u, {2u}); spv_emit(cs, 33u, {3u, 2u});
        spv_emit(cs, 20u, {5u});                                       /* bool */
        spv_emit(cs, 21u, {6u, 32u, 0u});                              /* uint */
        spv_emit(cs, 29u, {10u, 6u});                                  /* uint[] */
        spv_emit(cs, 30u, {11u, 10u});                                 /* SSBO struct */
        spv_emit(cs, 32u, {12u, 2u, 11u});                             /* Uniform* SSBO */
        spv_emit(cs, 32u, {14u, 2u, 6u});                              /* Uniform* uint */
        spv_emit(cs, 30u, {15u, 6u, 5u});                              /* local struct { uint, bool } */
        spv_emit(cs, 32u, {16u, 7u, 15u});                             /* Function* struct */
        spv_emit(cs, 32u, {17u, 7u, 5u});                              /* Function* bool */
        spv_emit(cs, 43u, {6u, 18u, 0u});                              /* uint 0 */
        spv_emit(cs, 43u, {6u, 19u, 1u});                              /* uint 1 */
        spv_emit(cs, 42u, {5u, 20u});                                  /* bool false */
        spv_emit(cs, 59u, {12u, 13u, 2u});                             /* SSBO var */
        spv_emit(cs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(cs, 248u, {21u});
        spv_emit(cs, 59u, {16u, 22u, 7u});                             /* local struct var */
        spv_emit(cs, 65u, {14u, 23u, 13u, 18u, 18u});                  /* &ssbo[0] */
        spv_emit(cs, 61u, {6u, 24u, 23u});                             /* uint v = ssbo[0] */
        spv_emit(cs, 65u, {17u, 25u, 22u, 19u});                       /* &local.flag (bool*) */
        spv_emit(cs, 62u, {25u, 24u});                                 /* pre-1.0 glslang quirk: store uint to bool* */
        spv_emit(cs, 61u, {5u, 26u, 25u});                             /* bool b = local.flag */
        spv_emit(cs, 166u, {5u, 27u, 26u, 20u});                       /* OpLogicalOr bool */
        spv_emit(cs, 169u, {6u, 28u, 27u, 19u, 18u});                  /* OpSelect uint */
        spv_emit(cs, 62u, {23u, 28u});
        spv_emit(cs, 253u, {}); spv_emit(cs, 56u, {});
        char ebuf[512] = {};
        int rc = compile_strict(cs, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(rc == BS_SMELTER_OK, "R18c_CS_STORE_UINT_TO_BOOL_STRUCT", "rc=%d stats=%s", rc, ebuf);
    }

    /* R18d (DOOM 2016 hand/gun EQUAL depth Z-fighting):
     *   1) Vertex shader at O2 must NOT contract fmul+fadd into air.fma.* and must emit
     *      air.compile.fast_math_disable so depth-prepass VS and color VS stay bit-invariant.
     *   2) Compute shader instruction decorated with OpDecorate NoContraction (42) must NOT
     *      be contracted into air.fma.* at O2. */
    {
        auto buf_has = [](const bs_mem::Vec<uint8_t> &buf, uint32_t len, const char *needle) -> bool {
            size_t nlen = std::strlen(needle);
            if (len < nlen) return false;
            for (uint32_t i = 0u; i + nlen <= len; i++) {
                if (bs_mem_cmp(buf.data() + i, needle, nlen) == 0) return true;
            }
            return false;
        };

        /* R18d_1: VS computing pos = a * b + c (use_count(a*b) == 1) */
        SpvBuf vs;
        spv_begin(&vs, 64u);
        spv_emit(vs, 17u, {1u});
        spv_emit(vs, 14u, {0u, 1u});
        spv_emit(vs, 15u, {0u, 4u, 0x6E69616Du, 0u, 10u, 11u});
        spv_emit(vs, 71u, {10u, 11u, 42u});                            /* VertexIndex */
        spv_emit(vs, 71u, {11u, 11u, 0u});                             /* Position */
        spv_emit(vs, 71u, {14u, 6u, 16u});                             /* ArrayStride 16 */
        spv_emit(vs, 71u, {15u, 2u});                                  /* Block */
        spv_emit(vs, 72u, {15u, 0u, 35u, 0u});
        spv_emit(vs, 71u, {17u, 34u, 0u}); spv_emit(vs, 71u, {17u, 33u, 0u});
        spv_emit(vs, 19u, {2u}); spv_emit(vs, 33u, {3u, 2u});
        spv_emit(vs, 22u, {5u, 32u}); spv_emit(vs, 21u, {6u, 32u, 0u});
        spv_emit(vs, 23u, {8u, 5u, 4u});
        spv_emit(vs, 43u, {6u, 12u, 4u});                              /* array len 4 */
        spv_emit(vs, 43u, {6u, 13u, 0u}); spv_emit(vs, 43u, {6u, 18u, 1u}); spv_emit(vs, 43u, {6u, 19u, 2u});
        spv_emit(vs, 28u, {14u, 8u, 12u});                             /* v4[4] */
        spv_emit(vs, 30u, {15u, 14u});                                 /* UBO */
        spv_emit(vs, 32u, {16u, 2u, 15u}); spv_emit(vs, 32u, {20u, 2u, 8u});
        spv_emit(vs, 32u, {9u, 1u, 6u}); spv_emit(vs, 32u, {21u, 3u, 8u});
        spv_emit(vs, 59u, {9u, 10u, 1u}); spv_emit(vs, 59u, {21u, 11u, 3u});
        spv_emit(vs, 59u, {16u, 17u, 2u});
        spv_emit(vs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(vs, 248u, {22u});
        spv_emit(vs, 65u, {20u, 23u, 17u, 13u, 13u}); spv_emit(vs, 61u, {8u, 24u, 23u}); /* a */
        spv_emit(vs, 65u, {20u, 25u, 17u, 13u, 18u}); spv_emit(vs, 61u, {8u, 26u, 25u}); /* b */
        spv_emit(vs, 65u, {20u, 27u, 17u, 13u, 19u}); spv_emit(vs, 61u, {8u, 28u, 27u}); /* c */
        spv_emit(vs, 133u, {8u, 29u, 24u, 26u});                       /* a * b */
        spv_emit(vs, 129u, {8u, 30u, 29u, 28u});                       /* (a * b) + c */
        spv_emit(vs, 62u, {11u, 30u});
        spv_emit(vs, 253u, {}); spv_emit(vs, 56u, {});

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 2u;
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx sctx(&sd);
        bs_mem::Vec<uint8_t> air(131072);
        p_vk_kit_spirv_stage_req_t vreq = {};
        vreq.words = vs.w; vreq.word_count = vs.n; vreq.stage = BS_SMELTER_STAGE_VS;
        bs_smelter_artifact_t vart = {};
        int rcv = p_vk_kit_spirv_compile_stage(sctx, &vreq, air.data(), (uint32_t)air.size(), &vart);
        bool vs_no_fma = (rcv == BS_SMELTER_OK) && !buf_has(air, vart.byte_len, "air.fma.");
        CHECK(vs_no_fma, "R18d1_VS_POSITION_INVARIANCE_NO_FMA",
              "rc=%d no_fma=%d", rcv, (int)vs_no_fma);

        /* R18d_2: CS with OpDecorate %add NoContraction (42) must NOT fuse into air.fma.* */
        SpvBuf cs;
        spv_begin(&cs, 64u);
        spv_emit(cs, 17u, {1u});
        spv_emit(cs, 14u, {0u, 1u});
        spv_emit(cs, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs, 71u, {10u, 6u, 4u});
        spv_emit(cs, 71u, {11u, 3u}); spv_emit(cs, 72u, {11u, 0u, 35u, 0u});
        spv_emit(cs, 71u, {13u, 34u, 0u}); spv_emit(cs, 71u, {13u, 33u, 0u});
        spv_emit(cs, 71u, {28u, 42u});                                 /* OpDecorate %28 NoContraction */
        spv_emit(cs, 19u, {2u}); spv_emit(cs, 33u, {3u, 2u});
        spv_emit(cs, 22u, {5u, 32u}); spv_emit(cs, 21u, {6u, 32u, 0u});
        spv_emit(cs, 29u, {10u, 5u}); spv_emit(cs, 30u, {11u, 10u});
        spv_emit(cs, 32u, {12u, 2u, 11u}); spv_emit(cs, 32u, {14u, 2u, 5u});
        spv_emit(cs, 43u, {6u, 15u, 0u}); spv_emit(cs, 43u, {6u, 16u, 1u}); spv_emit(cs, 43u, {6u, 17u, 2u});
        spv_emit(cs, 59u, {12u, 13u, 2u});
        spv_emit(cs, 54u, {2u, 4u, 0u, 3u});
        spv_emit(cs, 248u, {20u});
        spv_emit(cs, 65u, {14u, 21u, 13u, 15u, 15u}); spv_emit(cs, 61u, {5u, 22u, 21u});
        spv_emit(cs, 65u, {14u, 23u, 13u, 15u, 16u}); spv_emit(cs, 61u, {5u, 24u, 23u});
        spv_emit(cs, 65u, {14u, 25u, 13u, 15u, 17u}); spv_emit(cs, 61u, {5u, 26u, 25u});
        spv_emit(cs, 133u, {5u, 27u, 22u, 24u});                       /* fmul */
        spv_emit(cs, 129u, {5u, 28u, 27u, 26u});                       /* fadd (NoContraction!) */
        spv_emit(cs, 62u, {21u, 28u});
        spv_emit(cs, 253u, {}); spv_emit(cs, 56u, {});

        p_vk_kit_spirv_stage_req_t creq = {};
        creq.words = cs.w; creq.word_count = cs.n; creq.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t cart = {};
        int rcc = p_vk_kit_spirv_compile_stage(sctx, &creq, air.data(), (uint32_t)air.size(), &cart);
        bool cs_no_fma = (rcc == BS_SMELTER_OK) && !buf_has(air, cart.byte_len, "air.fma.");
        CHECK(cs_no_fma, "R18d2_CS_NOCONTRACTION_NO_FMA", "rc=%d no_fma=%d", rcc, (int)cs_no_fma);
    }

    /* R19 (Phase 1 — Unified Stage I/O Flattening & TASK/MESH SubgroupId):
     *   R19a: Linked VS+FS with GLSL FragmentBlock interface struct (Location 0 on var,
     *         per-member Centroid + Flat decorations) alongside gl_PerVertex (GravityMark 3D).
     *   R19b: VS with OutputBlock struct having OpMemberDecorate Location 0 (no Location on var).
     *   R19c: Linked VS+FS with Matrix (mat2v3float) and Array (vec4[2]) varyings.
     *   R19d: VS with pull-vertex Matrix input (mat2v2float at Location 0 -> locs 0 & 1).
     *   R19e: MeshEXT shader reading BuiltIn SubgroupId (40) and NumSubgroups (38). */
    {
        /* R19a: VS + FS FragmentBlock { vec3 (Centroid), uvec3 (Flat), float } + gl_PerVertex */
        SpvBuf vs, fs;
        spv_begin(&vs, 64u);
        spv_emit(vs, 17u, {1u});                                       /* Capability Shader */
        spv_emit(vs, 14u, {0u, 1u});                                   /* MemoryModel Logical GLSL450 */
        spv_emit(vs, 15u, {0u, 4u, 0x6E69616Du, 0u, 14u, 18u, 20u});   /* EntryPoint Vertex */
        spv_emit(vs, 71u, {14u, 30u, 0u});                             /* in_pos Location 0 */
        spv_emit(vs, 71u, {18u, 30u, 0u});                             /* OUT Location 0 */
        spv_emit(vs, 71u, {16u, 2u});                                  /* FragmentBlock Block */
        spv_emit(vs, 72u, {16u, 0u, 16u});                             /* member 0 Centroid */
        spv_emit(vs, 72u, {16u, 1u, 14u});                             /* member 1 Flat */
        spv_emit(vs, 71u, {19u, 2u});                                  /* gl_PerVertex Block */
        spv_emit(vs, 72u, {19u, 0u, 11u, 0u});                         /* BuiltIn Position */
        spv_emit(vs, 72u, {19u, 1u, 11u, 1u});                         /* BuiltIn PointSize */
        spv_emit(vs, 19u, {2u}); spv_emit(vs, 33u, {3u, 2u});
        spv_emit(vs, 22u, {5u, 32u});                                  /* f32 */
        spv_emit(vs, 21u, {6u, 32u, 0u});                              /* u32 */
        spv_emit(vs, 23u, {7u, 5u, 3u});                               /* v3f */
        spv_emit(vs, 23u, {8u, 5u, 4u});                               /* v4f */
        spv_emit(vs, 23u, {9u, 6u, 3u});                               /* v3u */
        spv_emit(vs, 43u, {6u, 10u, 0u});                              /* u32 0 */
        spv_emit(vs, 43u, {6u, 11u, 1u});                              /* u32 1 */
        spv_emit(vs, 43u, {6u, 12u, 2u});                              /* u32 2 */
        spv_emit(vs, 43u, {5u, 25u, 0x3F800000u});                     /* 1.0f */
        spv_emit(vs, 44u, {7u, 26u, 25u, 25u, 25u});                   /* vec3(1) */
        spv_emit(vs, 44u, {9u, 27u, 11u, 12u, 10u});                   /* uvec3(1,2,0) */
        spv_emit(vs, 32u, {13u, 1u, 8u}); spv_emit(vs, 59u, {13u, 14u, 1u}); /* in_pos */
        spv_emit(vs, 30u, {16u, 7u, 9u, 5u});                          /* FragmentBlock */
        spv_emit(vs, 32u, {17u, 3u, 16u}); spv_emit(vs, 59u, {17u, 18u, 3u}); /* OUT */
        spv_emit(vs, 30u, {19u, 8u, 5u});                              /* gl_PerVertex */
        spv_emit(vs, 32u, {21u, 3u, 19u}); spv_emit(vs, 59u, {21u, 20u, 3u}); /* gl_PerVertex var */
        spv_emit(vs, 32u, {22u, 3u, 8u});                              /* ptr Output v4f */
        spv_emit(vs, 32u, {23u, 3u, 7u});                              /* ptr Output v3f */
        spv_emit(vs, 32u, {24u, 3u, 9u});                              /* ptr Output v3u */
        spv_emit(vs, 32u, {28u, 3u, 5u});                              /* ptr Output f32 */
        spv_emit(vs, 54u, {2u, 4u, 0u, 3u}); spv_emit(vs, 248u, {30u});
        spv_emit(vs, 61u, {8u, 31u, 14u});                             /* load in_pos */
        spv_emit(vs, 65u, {22u, 32u, 20u, 10u}); spv_emit(vs, 62u, {32u, 31u}); /* gl_Position */
        spv_emit(vs, 65u, {23u, 33u, 18u, 10u}); spv_emit(vs, 62u, {33u, 26u}); /* OUT.m0 */
        spv_emit(vs, 65u, {24u, 34u, 18u, 11u}); spv_emit(vs, 62u, {34u, 27u}); /* OUT.m1 */
        spv_emit(vs, 65u, {28u, 35u, 18u, 12u}); spv_emit(vs, 62u, {35u, 25u}); /* OUT.m2 */
        spv_emit(vs, 253u, {}); spv_emit(vs, 56u, {});

        spv_begin(&fs, 64u);
        spv_emit(fs, 17u, {1u});
        spv_emit(fs, 14u, {0u, 1u});
        spv_emit(fs, 15u, {4u, 4u, 0x6E69616Du, 0u, 15u, 18u});
        spv_emit(fs, 16u, {4u, 7u});                                   /* OriginUpperLeft */
        spv_emit(fs, 71u, {15u, 30u, 0u});                             /* out_color Location 0 */
        spv_emit(fs, 71u, {18u, 30u, 0u});                             /* IN Location 0 */
        spv_emit(fs, 71u, {16u, 2u});                                  /* FragmentBlock Block */
        spv_emit(fs, 72u, {16u, 0u, 16u});                             /* member 0 Centroid */
        spv_emit(fs, 72u, {16u, 1u, 14u});                             /* member 1 Flat */
        spv_emit(fs, 19u, {2u}); spv_emit(fs, 33u, {3u, 2u});
        spv_emit(fs, 22u, {5u, 32u}); spv_emit(fs, 21u, {6u, 32u, 0u});
        spv_emit(fs, 23u, {7u, 5u, 3u}); spv_emit(fs, 23u, {8u, 5u, 4u}); spv_emit(fs, 23u, {9u, 6u, 3u});
        spv_emit(fs, 43u, {6u, 10u, 0u}); spv_emit(fs, 43u, {6u, 11u, 1u}); spv_emit(fs, 43u, {6u, 12u, 2u});
        spv_emit(fs, 32u, {14u, 3u, 8u}); spv_emit(fs, 59u, {14u, 15u, 3u});
        spv_emit(fs, 30u, {16u, 7u, 9u, 5u});
        spv_emit(fs, 32u, {17u, 1u, 16u}); spv_emit(fs, 59u, {17u, 18u, 1u});
        spv_emit(fs, 32u, {20u, 1u, 7u});                              /* ptr Input v3f */
        spv_emit(fs, 32u, {21u, 1u, 6u});                              /* ptr Input u32 */
        spv_emit(fs, 32u, {22u, 1u, 5u});                              /* ptr Input f32 */
        spv_emit(fs, 54u, {2u, 4u, 0u, 3u}); spv_emit(fs, 248u, {30u});
        spv_emit(fs, 65u, {20u, 31u, 18u, 10u}); spv_emit(fs, 61u, {7u, 32u, 31u});      /* IN.m0 */
        spv_emit(fs, 65u, {21u, 33u, 18u, 11u, 11u}); spv_emit(fs, 61u, {6u, 34u, 33u}); /* IN.m1.y */
        spv_emit(fs, 65u, {22u, 35u, 18u, 12u}); spv_emit(fs, 61u, {5u, 36u, 35u});      /* IN.m2 */
        spv_emit(fs, 112u, {5u, 37u, 34u});                            /* ConvertUToF */
        spv_emit(fs, 129u, {5u, 38u, 36u, 37u});                       /* a = m2 + float(m1.y) */
        spv_emit(fs, 81u, {5u, 39u, 32u, 0u}); spv_emit(fs, 81u, {5u, 40u, 32u, 1u}); spv_emit(fs, 81u, {5u, 41u, 32u, 2u});
        spv_emit(fs, 80u, {8u, 42u, 39u, 40u, 41u, 38u});              /* vec4(m0, a) */
        spv_emit(fs, 62u, {15u, 42u});
        spv_emit(fs, 253u, {}); spv_emit(fs, 56u, {});

        bs_smelter_deps_t sd = {};
        sd.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        sd.opt_level = 2u;
        sd.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx pctx(&sd);
        p_vk_kit_spirv_gfx_pair_req_t preq = {};
        preq.vs.words = vs.w; preq.vs.word_count = vs.n; preq.vs.stage = BS_SMELTER_STAGE_VS;
        preq.fs.words = fs.w; preq.fs.word_count = fs.n; preq.fs.stage = BS_SMELTER_STAGE_FS;
        preq.fs.fs_att_class[0] = 1u;
        bs_mem::Vec<uint8_t> vair(131072), fair(131072);
        bs_smelter_artifact_t vart = {}, fart = {};
        int rcp = p_vk_kit_spirv_compile_gfx_pair(pctx, &preq, vair.data(), (uint32_t)vair.size(), &vart,
                                              fair.data(), (uint32_t)fair.size(), &fart);
        bool mtlb_ok = (rcp == BS_SMELTER_OK) && vart.byte_len > 4u && fart.byte_len > 4u &&
                       bs_mem_cmp(vair.data(), "MTLB", 4u) == 0 &&
                       bs_mem_cmp(fair.data(), "MTLB", 4u) == 0 && vart.has_user_varyings == 1u;
        /* Compile same FS without Centroid decoration on member 0 and verify public AIR output differs */
        bs_mem::Vec<uint32_t> fs_nc;
        fs_nc.reserve(fs.n);
        for (uint32_t i = 0u; i < 5u; i++) fs_nc.push_back(fs.w[i]);
        for (uint32_t pos = 5u; pos < fs.n;) {
            uint16_t op = (uint16_t)(fs.w[pos] & 0xFFFFu);
            uint16_t ln = (uint16_t)(fs.w[pos] >> 16);
            if (ln == 0u || pos + ln > fs.n) break;
            if (op == 72u && ln == 4u && fs.w[pos + 1u] == 16u && fs.w[pos + 2u] == 0u && fs.w[pos + 3u] == 16u) {
                pos += ln;
                continue;
            }
            for (uint32_t k = 0u; k < ln; k++) fs_nc.push_back(fs.w[pos + k]);
            pos += ln;
        }
        preq.fs.words = fs_nc.data(); preq.fs.word_count = (uint32_t)fs_nc.size();
        bs_mem::Vec<uint8_t> vair2(131072), fair2(131072);
        bs_smelter_artifact_t vart2 = {}, fart2 = {};
        int rcp2 = p_vk_kit_spirv_compile_gfx_pair(pctx, &preq, vair2.data(), (uint32_t)vair2.size(), &vart2,
                                               fair2.data(), (uint32_t)fair2.size(), &fart2);
        bool centroid_diff = (rcp2 == BS_SMELTER_OK) && fart2.byte_len > 4u &&
                             (fart.byte_len != fart2.byte_len ||
                              bs_mem_cmp(fair.data(), fair2.data(), fart.byte_len) != 0);
        char ebuf[512] = {};
        p_vk_kit_spirv_format_reject_stats(pctx, ebuf, sizeof(ebuf));
        CHECK(mtlb_ok && centroid_diff, "R19a_VS_FS_INTERFACE_BLOCK_STRUCT",
              "rc=%d mtlb=%d centroid_diff=%d stats=%s", rcp, (int)mtlb_ok, (int)centroid_diff, ebuf);

        /* R19b: VS with OutputBlock struct decorated ONLY via OpMemberDecorate Location 0 */
        SpvBuf vs_mloc;
        spv_begin(&vs_mloc, 48u);
        spv_emit(vs_mloc, 17u, {1u}); spv_emit(vs_mloc, 14u, {0u, 1u});
        spv_emit(vs_mloc, 15u, {0u, 4u, 0x6E69616Du, 0u, 14u, 18u, 20u});
        spv_emit(vs_mloc, 71u, {14u, 30u, 0u});
        spv_emit(vs_mloc, 71u, {16u, 2u});
        spv_emit(vs_mloc, 72u, {16u, 0u, 30u, 0u});                    /* OpMemberDecorate OutputBlock 0 Location 0 */
        spv_emit(vs_mloc, 71u, {19u, 2u});
        spv_emit(vs_mloc, 72u, {19u, 0u, 11u, 0u});
        spv_emit(vs_mloc, 19u, {2u}); spv_emit(vs_mloc, 33u, {3u, 2u});
        spv_emit(vs_mloc, 22u, {5u, 32u}); spv_emit(vs_mloc, 21u, {6u, 32u, 0u});
        spv_emit(vs_mloc, 23u, {8u, 5u, 4u});
        spv_emit(vs_mloc, 43u, {6u, 10u, 0u});
        spv_emit(vs_mloc, 32u, {13u, 1u, 8u}); spv_emit(vs_mloc, 59u, {13u, 14u, 1u});
        spv_emit(vs_mloc, 30u, {16u, 8u});
        spv_emit(vs_mloc, 32u, {17u, 3u, 16u}); spv_emit(vs_mloc, 59u, {17u, 18u, 3u});
        spv_emit(vs_mloc, 30u, {19u, 8u});
        spv_emit(vs_mloc, 32u, {21u, 3u, 19u}); spv_emit(vs_mloc, 59u, {21u, 20u, 3u});
        spv_emit(vs_mloc, 32u, {22u, 3u, 8u});
        spv_emit(vs_mloc, 54u, {2u, 4u, 0u, 3u}); spv_emit(vs_mloc, 248u, {30u});
        spv_emit(vs_mloc, 61u, {8u, 31u, 14u});
        spv_emit(vs_mloc, 65u, {22u, 32u, 20u, 10u}); spv_emit(vs_mloc, 62u, {32u, 31u});
        spv_emit(vs_mloc, 65u, {22u, 33u, 18u, 10u}); spv_emit(vs_mloc, 62u, {33u, 31u});
        spv_emit(vs_mloc, 253u, {}); spv_emit(vs_mloc, 56u, {});
        int rcb = compile_strict(vs_mloc, BS_SMELTER_STAGE_VS, ebuf, sizeof(ebuf));
        CHECK(rcb == BS_SMELTER_OK, "R19b_VS_OUT_MEMBER_LOC_STRUCT", "rc=%d stats=%s", rcb, ebuf);

        /* R19c: Linked VS+FS with mat2v3float (Location 0) and vec4[2] (Location 2) varyings */
        SpvBuf vs_ma, fs_ma;
        spv_begin(&vs_ma, 64u);
        spv_emit(vs_ma, 17u, {1u}); spv_emit(vs_ma, 14u, {0u, 1u});
        spv_emit(vs_ma, 15u, {0u, 4u, 0x6E69616Du, 0u, 14u, 18u, 22u, 24u});
        spv_emit(vs_ma, 71u, {14u, 30u, 0u});
        spv_emit(vs_ma, 71u, {18u, 30u, 0u});                          /* mat2v3float Location 0 */
        spv_emit(vs_ma, 71u, {22u, 30u, 2u});                          /* vec4[2] Location 2 */
        spv_emit(vs_ma, 71u, {24u, 11u, 0u});                          /* BuiltIn Position */
        spv_emit(vs_ma, 19u, {2u}); spv_emit(vs_ma, 33u, {3u, 2u});
        spv_emit(vs_ma, 22u, {5u, 32u}); spv_emit(vs_ma, 21u, {6u, 32u, 0u});
        spv_emit(vs_ma, 23u, {7u, 5u, 3u}); spv_emit(vs_ma, 23u, {8u, 5u, 4u});
        spv_emit(vs_ma, 24u, {16u, 7u, 2u});                           /* mat2v3float */
        spv_emit(vs_ma, 43u, {6u, 10u, 0u}); spv_emit(vs_ma, 43u, {6u, 11u, 1u}); spv_emit(vs_ma, 43u, {6u, 12u, 2u});
        spv_emit(vs_ma, 28u, {20u, 8u, 12u});                          /* vec4[2] */
        spv_emit(vs_ma, 43u, {5u, 25u, 0x3F800000u});
        spv_emit(vs_ma, 44u, {7u, 26u, 25u, 25u, 25u});
        spv_emit(vs_ma, 32u, {13u, 1u, 8u}); spv_emit(vs_ma, 59u, {13u, 14u, 1u});
        spv_emit(vs_ma, 32u, {17u, 3u, 16u}); spv_emit(vs_ma, 59u, {17u, 18u, 3u});
        spv_emit(vs_ma, 32u, {21u, 3u, 20u}); spv_emit(vs_ma, 59u, {21u, 22u, 3u});
        spv_emit(vs_ma, 32u, {23u, 3u, 8u}); spv_emit(vs_ma, 59u, {23u, 24u, 3u});
        spv_emit(vs_ma, 54u, {2u, 4u, 0u, 3u}); spv_emit(vs_ma, 248u, {30u});
        spv_emit(vs_ma, 61u, {8u, 31u, 14u});
        spv_emit(vs_ma, 62u, {24u, 31u});
        spv_emit(vs_ma, 80u, {16u, 32u, 26u, 26u});                    /* CompositeConstruct mat2v3 */
        spv_emit(vs_ma, 62u, {18u, 32u});                              /* Whole-matrix store */
        spv_emit(vs_ma, 65u, {23u, 33u, 22u, 10u}); spv_emit(vs_ma, 62u, {33u, 31u});
        spv_emit(vs_ma, 65u, {23u, 34u, 22u, 11u}); spv_emit(vs_ma, 62u, {34u, 31u});
        spv_emit(vs_ma, 253u, {}); spv_emit(vs_ma, 56u, {});

        spv_begin(&fs_ma, 64u);
        spv_emit(fs_ma, 17u, {1u}); spv_emit(fs_ma, 14u, {0u, 1u});
        spv_emit(fs_ma, 15u, {4u, 4u, 0x6E69616Du, 0u, 15u, 18u, 22u});
        spv_emit(fs_ma, 16u, {4u, 7u});
        spv_emit(fs_ma, 71u, {15u, 30u, 0u});
        spv_emit(fs_ma, 71u, {18u, 30u, 0u});                          /* mat2v3float Location 0 */
        spv_emit(fs_ma, 71u, {22u, 30u, 2u});                          /* vec4[2] Location 2 */
        spv_emit(fs_ma, 19u, {2u}); spv_emit(fs_ma, 33u, {3u, 2u});
        spv_emit(fs_ma, 22u, {5u, 32u}); spv_emit(fs_ma, 21u, {6u, 32u, 0u});
        spv_emit(fs_ma, 23u, {7u, 5u, 3u}); spv_emit(fs_ma, 23u, {8u, 5u, 4u});
        spv_emit(fs_ma, 24u, {16u, 7u, 2u});
        spv_emit(fs_ma, 43u, {6u, 10u, 0u}); spv_emit(fs_ma, 43u, {6u, 11u, 1u}); spv_emit(fs_ma, 43u, {6u, 12u, 2u});
        spv_emit(fs_ma, 28u, {20u, 8u, 12u});
        spv_emit(fs_ma, 32u, {14u, 3u, 8u}); spv_emit(fs_ma, 59u, {14u, 15u, 3u});
        spv_emit(fs_ma, 32u, {17u, 1u, 16u}); spv_emit(fs_ma, 59u, {17u, 18u, 1u});
        spv_emit(fs_ma, 32u, {21u, 1u, 20u}); spv_emit(fs_ma, 59u, {21u, 22u, 1u});
        spv_emit(fs_ma, 32u, {23u, 1u, 8u});
        spv_emit(fs_ma, 54u, {2u, 4u, 0u, 3u}); spv_emit(fs_ma, 248u, {30u});
        spv_emit(fs_ma, 61u, {16u, 31u, 18u});                         /* Whole-matrix load */
        spv_emit(fs_ma, 81u, {7u, 32u, 31u, 1u});                      /* col 1 */
        spv_emit(fs_ma, 65u, {23u, 33u, 22u, 11u}); spv_emit(fs_ma, 61u, {8u, 34u, 33u}); /* arr[1] */
        spv_emit(fs_ma, 81u, {5u, 35u, 32u, 0u});
        spv_emit(fs_ma, 81u, {5u, 36u, 34u, 3u});
        spv_emit(fs_ma, 80u, {8u, 37u, 35u, 35u, 35u, 36u});
        spv_emit(fs_ma, 62u, {15u, 37u});
        spv_emit(fs_ma, 253u, {}); spv_emit(fs_ma, 56u, {});

        TestSpirvCtx pctx_c(&sd);
        preq = {};
        preq.vs.words = vs_ma.w; preq.vs.word_count = vs_ma.n; preq.vs.stage = BS_SMELTER_STAGE_VS;
        preq.fs.words = fs_ma.w; preq.fs.word_count = fs_ma.n; preq.fs.stage = BS_SMELTER_STAGE_FS;
        preq.fs.fs_att_class[0] = 1u;
        vart = {}; fart = {};
        int rcc = p_vk_kit_spirv_compile_gfx_pair(pctx_c, &preq, vair.data(), (uint32_t)vair.size(), &vart,
                                              fair.data(), (uint32_t)fair.size(), &fart);
        p_vk_kit_spirv_format_reject_stats(pctx_c, ebuf, sizeof(ebuf));
        CHECK(rcc == BS_SMELTER_OK, "R19c_VS_FS_MATRIX_AND_ARRAY_VARYING", "rc=%d stats=%s", rcc, ebuf);

        /* R19d: VS with pull-vertex mat2v2float input at Location 0 (consumes locs 0 & 1) */
        SpvBuf vs_min;
        spv_begin(&vs_min, 48u);
        spv_emit(vs_min, 17u, {1u}); spv_emit(vs_min, 14u, {0u, 1u});
        spv_emit(vs_min, 15u, {0u, 4u, 0x6E69616Du, 0u, 14u, 18u});
        spv_emit(vs_min, 71u, {14u, 30u, 0u});                         /* mat2v2 Input Location 0 */
        spv_emit(vs_min, 71u, {18u, 11u, 0u});                         /* BuiltIn Position */
        spv_emit(vs_min, 19u, {2u}); spv_emit(vs_min, 33u, {3u, 2u});
        spv_emit(vs_min, 22u, {5u, 32u}); spv_emit(vs_min, 23u, {7u, 5u, 2u});
        spv_emit(vs_min, 23u, {8u, 5u, 4u}); spv_emit(vs_min, 24u, {12u, 7u, 2u});
        spv_emit(vs_min, 32u, {13u, 1u, 12u}); spv_emit(vs_min, 59u, {13u, 14u, 1u});
        spv_emit(vs_min, 32u, {17u, 3u, 8u}); spv_emit(vs_min, 59u, {17u, 18u, 3u});
        spv_emit(vs_min, 54u, {2u, 4u, 0u, 3u}); spv_emit(vs_min, 248u, {30u});
        spv_emit(vs_min, 61u, {12u, 31u, 14u});                        /* load mat2v2 */
        spv_emit(vs_min, 81u, {7u, 32u, 31u, 0u}); spv_emit(vs_min, 81u, {7u, 33u, 31u, 1u});
        spv_emit(vs_min, 81u, {5u, 34u, 32u, 0u}); spv_emit(vs_min, 81u, {5u, 35u, 32u, 1u});
        spv_emit(vs_min, 81u, {5u, 36u, 33u, 0u}); spv_emit(vs_min, 81u, {5u, 37u, 33u, 1u});
        spv_emit(vs_min, 80u, {8u, 38u, 34u, 35u, 36u, 37u});
        spv_emit(vs_min, 62u, {18u, 38u});
        spv_emit(vs_min, 253u, {}); spv_emit(vs_min, 56u, {});

        TestSpirvCtx pctx_d(&sd);
        p_vk_kit_spirv_pull_vtx_t pv = {};
        pv.attr_count = 2u;
        pv.bind_count = 1u;
        pv.attrs[0] = {0u, 0u, 29u, 0u};                               /* loc=0 bind=0 fmt=Float2 off=0 */
        pv.attrs[1] = {1u, 0u, 29u, 8u};                               /* loc=1 bind=0 fmt=Float2 off=8 */
        pv.binds[0] = {16u, 1u, 1u};
        p_vk_kit_spirv_stage_req_t mreq = {};
        mreq.words = vs_min.w; mreq.word_count = vs_min.n; mreq.stage = BS_SMELTER_STAGE_VS;
        mreq.pull_vtx = &pv;
        bs_smelter_artifact_t mart = {};
        int rcd = p_vk_kit_spirv_compile_stage(pctx_d, &mreq, vair.data(), (uint32_t)vair.size(), &mart);
        p_vk_kit_spirv_format_reject_stats(pctx_d, ebuf, sizeof(ebuf));
        CHECK(rcd == BS_SMELTER_OK, "R19d_VS_IN_MATRIX_PULL", "rc=%d stats=%s", rcd, ebuf);

        /* R19e: MeshEXT shader loading BuiltIn SubgroupId (40) & NumSubgroups (38) */
        SpvBuf ms;
        spv_begin(&ms, 48u);
        spv_emit(ms, 17u, {1u}); spv_emit(ms, 17u, {61u}); spv_emit(ms, 17u, {5283u});
        spv_emit(ms, 14u, {0u, 1u});
        spv_emit(ms, 15u, {5365u, 4u, 0x6E69616Du, 0u, 10u, 11u, 15u});
        spv_emit(ms, 16u, {4u, 17u, 32u, 1u, 1u});                     /* LocalSize 32,1,1 */
        spv_emit(ms, 16u, {4u, 26u, 3u});                              /* OutputVertices 3 */
        spv_emit(ms, 16u, {4u, 5270u, 1u});                            /* OutputPrimitivesEXT 1 */
        spv_emit(ms, 16u, {4u, 5298u});                                /* OutputTrianglesEXT */
        spv_emit(ms, 71u, {10u, 11u, 40u});                            /* SubgroupId */
        spv_emit(ms, 71u, {11u, 11u, 38u});                            /* NumSubgroups */
        spv_emit(ms, 71u, {13u, 2u}); spv_emit(ms, 72u, {13u, 0u, 35u, 0u});
        spv_emit(ms, 71u, {15u, 34u, 0u}); spv_emit(ms, 71u, {15u, 33u, 0u});
        spv_emit(ms, 19u, {2u}); spv_emit(ms, 33u, {3u, 2u});
        spv_emit(ms, 21u, {6u, 32u, 0u});
        spv_emit(ms, 43u, {6u, 7u, 0u});
        spv_emit(ms, 32u, {9u, 1u, 6u});
        spv_emit(ms, 59u, {9u, 10u, 1u}); spv_emit(ms, 59u, {9u, 11u, 1u});
        spv_emit(ms, 30u, {13u, 6u});
        spv_emit(ms, 32u, {14u, 12u, 13u}); spv_emit(ms, 59u, {14u, 15u, 12u});
        spv_emit(ms, 32u, {16u, 12u, 6u});
        spv_emit(ms, 54u, {2u, 4u, 0u, 3u}); spv_emit(ms, 248u, {20u});
        spv_emit(ms, 61u, {6u, 21u, 10u});
        spv_emit(ms, 61u, {6u, 22u, 11u});
        spv_emit(ms, 128u, {6u, 23u, 21u, 22u});
        spv_emit(ms, 65u, {16u, 24u, 15u, 7u}); spv_emit(ms, 62u, {24u, 23u});
        spv_emit(ms, 253u, {}); spv_emit(ms, 56u, {});
        int rce = compile_strict(ms, BS_SMELTER_STAGE_MESH, ebuf, sizeof(ebuf));
        CHECK(rce == BS_SMELTER_OK, "R19e_MESH_SUBGROUP_ID_AND_NUM", "rc=%d stats=%s", rce, ebuf);
    }

    /* R20 (Phase 2 — Parser completeness: NonSemantic.*, OpDecorationGroup, sparse id_bound, empty struct): */
    {
        char ebuf[512] = {};

        /* R20a: CS importing both GLSL.std.450 and NonSemantic.KHR.DebugInfo + NonSemantic OpExtInst(1234) */
        SpvBuf cs_ns;
        spv_begin(&cs_ns, 48u);
        spv_emit(cs_ns, 17u, {1u});
        spv_emit(cs_ns, 11u, {1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0x00000000u}); /* "GLSL.std.450" */
        spv_emit(cs_ns, 11u, {2u, 0x536E6F4Eu, 0x6E616D65u, 0x2E636974u, 0x0052484Bu}); /* "NonSemantic.KHR" */
        spv_emit(cs_ns, 14u, {0u, 1u});
        spv_emit(cs_ns, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_ns, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs_ns, 71u, {10u, 6u, 4u});
        spv_emit(cs_ns, 71u, {11u, 3u}); spv_emit(cs_ns, 72u, {11u, 0u, 35u, 0u});
        spv_emit(cs_ns, 71u, {13u, 34u, 0u}); spv_emit(cs_ns, 71u, {13u, 33u, 0u});
        spv_emit(cs_ns, 19u, {5u}); spv_emit(cs_ns, 33u, {6u, 5u});
        spv_emit(cs_ns, 22u, {7u, 32u}); spv_emit(cs_ns, 21u, {8u, 32u, 0u});
        spv_emit(cs_ns, 29u, {10u, 7u}); spv_emit(cs_ns, 30u, {11u, 10u});
        spv_emit(cs_ns, 32u, {12u, 2u, 11u}); spv_emit(cs_ns, 32u, {14u, 2u, 7u});
        spv_emit(cs_ns, 43u, {8u, 15u, 0u}); spv_emit(cs_ns, 43u, {7u, 16u, 0xBF800000u}); /* -1.0f */
        spv_emit(cs_ns, 59u, {12u, 13u, 2u});
        spv_emit(cs_ns, 54u, {5u, 4u, 0u, 6u}); spv_emit(cs_ns, 248u, {20u});
        spv_emit(cs_ns, 12u, {5u, 21u, 2u, 1234u, 15u});               /* NonSemantic OpExtInst(1234) */
        spv_emit(cs_ns, 12u, {7u, 22u, 1u, 4u, 16u});                  /* GLSL.std.450 FAbs(-1.0f) */
        spv_emit(cs_ns, 65u, {14u, 23u, 13u, 15u, 15u}); spv_emit(cs_ns, 62u, {23u, 22u});
        spv_emit(cs_ns, 253u, {}); spv_emit(cs_ns, 56u, {});
        int rca = compile_strict(cs_ns, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(rca == BS_SMELTER_OK, "R20a_NON_SEMANTIC_EXT_INST", "rc=%d stats=%s", rca, ebuf);

        /* R20b: CS using OpDecorationGroup + OpGroupDecorate + OpGroupMemberDecorate for BufferBlock SSBO */
        SpvBuf cs_dg;
        spv_begin(&cs_dg, 48u);
        spv_emit(cs_dg, 17u, {1u}); spv_emit(cs_dg, 14u, {0u, 1u});
        spv_emit(cs_dg, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_dg, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs_dg, 71u, {10u, 6u, 4u});                           /* ArrayStride 4 */
        spv_emit(cs_dg, 71u, {25u, 3u});                               /* Group 25: BufferBlock */
        spv_emit(cs_dg, 71u, {26u, 35u, 0u});                          /* Group 26: Offset 0 */
        spv_emit(cs_dg, 71u, {27u, 34u, 0u});                          /* Group 27: DescriptorSet 0 */
        spv_emit(cs_dg, 73u, {25u}); spv_emit(cs_dg, 73u, {26u}); spv_emit(cs_dg, 73u, {27u});
        spv_emit(cs_dg, 74u, {25u, 11u});                              /* OpGroupDecorate %25 %struct_11 */
        spv_emit(cs_dg, 75u, {26u, 11u, 0u});                          /* OpGroupMemberDecorate %26 %struct_11 0 */
        spv_emit(cs_dg, 74u, {27u, 13u});                              /* OpGroupDecorate %27 %var_13 */
        spv_emit(cs_dg, 71u, {13u, 33u, 0u});                          /* Binding 0 */
        spv_emit(cs_dg, 19u, {5u}); spv_emit(cs_dg, 33u, {6u, 5u});
        spv_emit(cs_dg, 22u, {7u, 32u}); spv_emit(cs_dg, 21u, {8u, 32u, 0u});
        spv_emit(cs_dg, 29u, {10u, 7u}); spv_emit(cs_dg, 30u, {11u, 10u});
        spv_emit(cs_dg, 32u, {12u, 2u, 11u}); spv_emit(cs_dg, 32u, {14u, 2u, 7u});
        spv_emit(cs_dg, 43u, {8u, 15u, 0u}); spv_emit(cs_dg, 43u, {7u, 16u, 0x3F800000u});
        spv_emit(cs_dg, 59u, {12u, 13u, 2u});
        spv_emit(cs_dg, 54u, {5u, 4u, 0u, 6u}); spv_emit(cs_dg, 248u, {20u});
        spv_emit(cs_dg, 65u, {14u, 21u, 13u, 15u, 15u}); spv_emit(cs_dg, 62u, {21u, 16u});
        spv_emit(cs_dg, 253u, {}); spv_emit(cs_dg, 56u, {});
        int rcb = compile_strict(cs_dg, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(rcb == BS_SMELTER_OK, "R20b_DECORATION_GROUP_BUFFERBLOCK", "rc=%d stats=%s", rcb, ebuf);

        /* R20c: CS with sparse id_bound = 4194002 (0x3FFED2) and high live IDs */
        SpvBuf cs_sp;
        spv_begin(&cs_sp, 4194002u);
        spv_emit(cs_sp, 17u, {1u}); spv_emit(cs_sp, 14u, {0u, 1u});
        spv_emit(cs_sp, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_sp, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs_sp, 71u, {10u, 6u, 4u});
        spv_emit(cs_sp, 71u, {11u, 3u}); spv_emit(cs_sp, 72u, {11u, 0u, 35u, 0u});
        spv_emit(cs_sp, 71u, {13u, 34u, 0u}); spv_emit(cs_sp, 71u, {13u, 33u, 0u});
        spv_emit(cs_sp, 19u, {5u}); spv_emit(cs_sp, 33u, {6u, 5u});
        spv_emit(cs_sp, 21u, {8u, 32u, 0u});
        spv_emit(cs_sp, 29u, {10u, 8u}); spv_emit(cs_sp, 30u, {11u, 10u});
        spv_emit(cs_sp, 32u, {12u, 2u, 11u}); spv_emit(cs_sp, 32u, {14u, 2u, 8u});
        spv_emit(cs_sp, 43u, {8u, 15u, 0u}); spv_emit(cs_sp, 43u, {8u, 16u, 7u});
        spv_emit(cs_sp, 59u, {12u, 13u, 2u});
        spv_emit(cs_sp, 54u, {5u, 4u, 0u, 6u}); spv_emit(cs_sp, 248u, {20u});
        spv_emit(cs_sp, 65u, {14u, 4194000u, 13u, 15u, 15u});
        spv_emit(cs_sp, 61u, {8u, 4194001u, 4194000u});
        spv_emit(cs_sp, 128u, {8u, 2097151u, 4194001u, 16u});
        spv_emit(cs_sp, 62u, {4194000u, 2097151u});
        spv_emit(cs_sp, 253u, {}); spv_emit(cs_sp, 56u, {});
        int rcc = compile_strict(cs_sp, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(rcc == BS_SMELTER_OK, "R20c_SPARSE_ID_BOUND_4M", "rc=%d stats=%s", rcc, ebuf);

        /* R20d: CS with empty OpTypeStruct in Workgroup + Function + OpLoad/OpCopyLogical/OpStore */
        SpvBuf cs_em;
        spv_begin(&cs_em, 48u);
        spv_emit(cs_em, 17u, {1u}); spv_emit(cs_em, 14u, {0u, 1u});
        spv_emit(cs_em, 15u, {5u, 4u, 0x6E69616Du, 0u, 18u});
        spv_emit(cs_em, 16u, {4u, 17u, 1u, 1u, 1u});
        spv_emit(cs_em, 19u, {5u}); spv_emit(cs_em, 33u, {6u, 5u});
        spv_emit(cs_em, 30u, {7u});                                    /* empty OpTypeStruct */
        spv_emit(cs_em, 30u, {8u});                                    /* second empty OpTypeStruct */
        spv_emit(cs_em, 32u, {17u, 4u, 7u}); spv_emit(cs_em, 59u, {17u, 18u, 4u}); /* Workgroup */
        spv_emit(cs_em, 32u, {19u, 7u, 8u});                           /* ptr Function %8 */
        spv_emit(cs_em, 54u, {5u, 4u, 0u, 6u}); spv_emit(cs_em, 248u, {20u});
        spv_emit(cs_em, 59u, {19u, 21u, 7u});                          /* Function var %21 */
        spv_emit(cs_em, 61u, {7u, 22u, 18u});                          /* OpLoad empty WG */
        spv_emit(cs_em, 400u, {8u, 23u, 22u});                         /* OpCopyLogical empty */
        spv_emit(cs_em, 62u, {21u, 23u});                              /* OpStore empty */
        spv_emit(cs_em, 253u, {}); spv_emit(cs_em, 56u, {});
        int rcd = compile_strict(cs_em, BS_SMELTER_STAGE_CS, ebuf, sizeof(ebuf));
        CHECK(rcd == BS_SMELTER_OK, "R20d_EMPTY_STRUCT_WG_AND_LOCAL", "rc=%d stats=%s", rcd, ebuf);
    }

    /* R21: used_disc_ts metadata (ArgBuf vs discrete tex/sampler) + AIR 2.9 3-arg barrier + subgroup barrier */
    {
        SpvBuf cs_tex;
        spv_begin(&cs_tex, 40u);
        spv_emit(cs_tex, 17u, {1u}); spv_emit(cs_tex, 14u, {0u, 1u});
        spv_emit(cs_tex, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_tex, 16u, {4u, 17u, 4u, 1u, 1u});
        spv_emit(cs_tex, 71u, {20u, 34u, 0u}); spv_emit(cs_tex, 71u, {20u, 33u, 0u});
        spv_emit(cs_tex, 19u, {2u}); spv_emit(cs_tex, 33u, {3u, 2u});
        spv_emit(cs_tex, 22u, {5u, 32u}); spv_emit(cs_tex, 21u, {6u, 32u, 0u});
        spv_emit(cs_tex, 21u, {7u, 32u, 1u});
        spv_emit(cs_tex, 23u, {8u, 5u, 4u}); spv_emit(cs_tex, 23u, {9u, 7u, 2u});
        spv_emit(cs_tex, 25u, {10u, 5u, 1u, 0u, 0u, 0u, 2u, 1u});
        spv_emit(cs_tex, 32u, {11u, 0u, 10u});
        spv_emit(cs_tex, 43u, {7u, 12u, 0u}); spv_emit(cs_tex, 44u, {9u, 13u, 12u, 12u});
        spv_emit(cs_tex, 43u, {5u, 14u, 0x3F800000u}); spv_emit(cs_tex, 44u, {8u, 15u, 14u, 14u, 14u, 14u});
        spv_emit(cs_tex, 43u, {6u, 16u, 3u}); spv_emit(cs_tex, 43u, {6u, 17u, 0x908u});
        spv_emit(cs_tex, 59u, {11u, 20u, 0u});
        spv_emit(cs_tex, 54u, {2u, 4u, 0u, 3u}); spv_emit(cs_tex, 248u, {21u});
        spv_emit(cs_tex, 61u, {10u, 22u, 20u});
        spv_emit(cs_tex, 99u, {22u, 13u, 15u});
        spv_emit(cs_tex, 224u, {16u, 16u, 17u}); /* Subgroup barrier with ImageMemory */
        spv_emit(cs_tex, 98u, {8u, 23u, 22u, 13u});
        spv_emit(cs_tex, 253u, {}); spv_emit(cs_tex, 56u, {});

        bs_mem::Vec<uint8_t> air_out(131072);
        p_vk_kit_spirv_stage_req_t req = {};
        req.words = cs_tex.w; req.word_count = cs_tex.n; req.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art_disc = {}, art_ab = {};
        int rc_disc = p_vk_kit_spirv_compile_stage(dctx, &req, air_out.data(), (uint32_t)air_out.size(), &art_disc);
        p_vk_kit_spirv_bind_entry_t bm[1] = { { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 1u, 0u } };
        req.argbuf_set_mask = 1u; req.bind_map = bm; req.bind_map_count = 1u;
        int rc_ab = p_vk_kit_spirv_compile_stage(dctx, &req, air_out.data(), (uint32_t)air_out.size(), &art_ab);
        CHECK(rc_disc == BS_SMELTER_OK && art_disc.used_disc_ts == 1u &&
              rc_ab == BS_SMELTER_OK && art_ab.used_disc_ts == 0u,
              "R21a_USED_DISC_TS_METADATA",
              "rc=(%d,%d) disc_ts=(%u,%u)", rc_disc, rc_ab, art_disc.used_disc_ts, art_ab.used_disc_ts);

        bs_smelter_deps_t d29 = {};
        d29.target_air_ver = BS_SMELTER_TARGET_M40_AIR29;
        d29.opt_level = 2u;
        d29.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        TestSpirvCtx ctx29(&d29);
        bs_smelter_artifact_t art29 = {};
        int rc29 = ctx29 ? p_vk_kit_spirv_compile_stage(ctx29, &req, air_out.data(), (uint32_t)air_out.size(), &art29)
                         : BS_SMELTER_ERR_INVALID;
        CHECK(rc29 == BS_SMELTER_OK && art29.air_ver_minor == 9u && art29.used_disc_ts == 0u,
              "R21b_AIR29_3ARG_SUBGROUP_BARRIER_AND_TEX_FENCE", "rc=%d air_min=%u", rc29, art29.air_ver_minor);
    }

    /* R22: Byte-array struct SROA + dead SSBO load DCE + per-texture write-only fence elision */
    {
        /* R22a: Local struct { vec4 a; vec4 b; } fed from SSBO, only a is live -> SROA eliminates [32 x i8] & dead b load */
        SpvBuf cs_sroa;
        spv_begin(&cs_sroa, 48u);
        spv_emit(cs_sroa, 17u, {1u}); spv_emit(cs_sroa, 14u, {0u, 1u});
        spv_emit(cs_sroa, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_sroa, 16u, {4u, 17u, 8u, 1u, 1u});
        spv_emit(cs_sroa, 71u, {12u, 2u});                              /* Block on SSBO struct */
        spv_emit(cs_sroa, 72u, {12u, 0u, 35u, 0u});                     /* Member 0 Offset 0 */
        spv_emit(cs_sroa, 72u, {12u, 1u, 35u, 16u});                    /* Member 1 Offset 16 */
        spv_emit(cs_sroa, 72u, {12u, 2u, 35u, 32u});                    /* Member 2 Offset 32 */
        spv_emit(cs_sroa, 71u, {14u, 34u, 0u}); spv_emit(cs_sroa, 71u, {14u, 33u, 0u});
        spv_emit(cs_sroa, 19u, {2u}); spv_emit(cs_sroa, 33u, {3u, 2u});
        spv_emit(cs_sroa, 22u, {5u, 32u});                              /* f32 */
        spv_emit(cs_sroa, 21u, {6u, 32u, 1u});                          /* i32 */
        spv_emit(cs_sroa, 23u, {7u, 5u, 4u});                           /* v4f */
        spv_emit(cs_sroa, 30u, {8u, 7u, 7u});                           /* LocalStruct { v4f, v4f } */
        spv_emit(cs_sroa, 32u, {9u, 7u, 8u});                           /* ptr Function LocalStruct */
        spv_emit(cs_sroa, 32u, {10u, 7u, 7u});                          /* ptr Function v4f */
        spv_emit(cs_sroa, 30u, {12u, 7u, 7u, 7u});                      /* SSBO { in_a, in_b, out_a } */
        spv_emit(cs_sroa, 32u, {13u, 12u, 12u});                        /* ptr StorageBuffer SSBO */
        spv_emit(cs_sroa, 32u, {15u, 12u, 7u});                         /* ptr StorageBuffer v4f */
        spv_emit(cs_sroa, 43u, {6u, 16u, 0u});
        spv_emit(cs_sroa, 43u, {6u, 17u, 1u});
        spv_emit(cs_sroa, 43u, {6u, 18u, 2u});
        spv_emit(cs_sroa, 59u, {13u, 14u, 12u});                        /* SSBO var %14 */
        spv_emit(cs_sroa, 54u, {2u, 4u, 0u, 3u}); spv_emit(cs_sroa, 248u, {20u});
        spv_emit(cs_sroa, 59u, {9u, 21u, 7u});                          /* Function LocalStruct %21 */
        spv_emit(cs_sroa, 65u, {15u, 22u, 14u, 16u});                   /* &ssbo.in_a */
        spv_emit(cs_sroa, 61u, {7u, 23u, 22u});                         /* load in_a */
        spv_emit(cs_sroa, 65u, {15u, 24u, 14u, 17u});                   /* &ssbo.in_b */
        spv_emit(cs_sroa, 61u, {7u, 25u, 24u});                         /* load in_b (dead!) */
        spv_emit(cs_sroa, 65u, {10u, 26u, 21u, 16u});                   /* &loc.a */
        spv_emit(cs_sroa, 62u, {26u, 23u});                             /* loc.a = in_a */
        spv_emit(cs_sroa, 65u, {10u, 27u, 21u, 17u});                   /* &loc.b */
        spv_emit(cs_sroa, 62u, {27u, 25u});                             /* loc.b = in_b (dead!) */
        spv_emit(cs_sroa, 61u, {7u, 28u, 26u});                         /* read loc.a */
        spv_emit(cs_sroa, 65u, {15u, 29u, 14u, 18u});                   /* &ssbo.out_a */
        spv_emit(cs_sroa, 62u, {29u, 28u});                             /* ssbo.out_a = loc.a */
        spv_emit(cs_sroa, 253u, {}); spv_emit(cs_sroa, 56u, {});

        bs_mem::Vec<uint8_t> air_o0(131072), air_o2(131072);
        bs_smelter_deps_t d0 = {}, d2 = {};
        d0.target_air_ver = BS_SMELTER_TARGET_M40_AIR28;
        d0.opt_level = 0u;
        d0.flags = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
        d2 = d0;
        d2.opt_level = 2u;
        TestSpirvCtx ctx0(&d0);
        TestSpirvCtx ctx2(&d2);
        p_vk_kit_spirv_stage_req_t sreq = {};
        sreq.words = cs_sroa.w; sreq.word_count = cs_sroa.n; sreq.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art0 = {}, art2 = {};
        int rc0 = p_vk_kit_spirv_compile_stage(ctx0, &sreq, air_o0.data(), (uint32_t)air_o0.size(), &art0);
        int rc2 = p_vk_kit_spirv_compile_stage(ctx2, &sreq, air_o2.data(), (uint32_t)air_o2.size(), &art2);
        CHECK(rc0 == BS_SMELTER_OK && rc2 == BS_SMELTER_OK && art2.byte_len < art0.byte_len,
              "R22a_BYTE_ARRAY_SROA_SHRINKS_AIR", "rc=(%d,%d) o0=%uB o2=%uB", rc0, rc2, art0.byte_len, art2.byte_len);

        /* R22b: Separate read-only tex0 + write-only tex1 -> air.fence_texture_2d MUST be elided;
         * same read-write tex0 -> air.fence_texture_2d MUST be preserved. */
        SpvBuf cs_wo;
        spv_begin(&cs_wo, 40u);
        spv_emit(cs_wo, 17u, {1u}); spv_emit(cs_wo, 14u, {0u, 1u});
        spv_emit(cs_wo, 15u, {5u, 4u, 0x6E69616Du, 0u});
        spv_emit(cs_wo, 16u, {4u, 17u, 4u, 1u, 1u});
        spv_emit(cs_wo, 71u, {20u, 34u, 0u}); spv_emit(cs_wo, 71u, {20u, 33u, 0u});
        spv_emit(cs_wo, 71u, {21u, 34u, 0u}); spv_emit(cs_wo, 71u, {21u, 33u, 1u});
        spv_emit(cs_wo, 19u, {2u}); spv_emit(cs_wo, 33u, {3u, 2u});
        spv_emit(cs_wo, 22u, {5u, 32u}); spv_emit(cs_wo, 21u, {7u, 32u, 1u});
        spv_emit(cs_wo, 23u, {8u, 5u, 4u}); spv_emit(cs_wo, 23u, {9u, 7u, 2u});
        spv_emit(cs_wo, 25u, {10u, 5u, 1u, 0u, 0u, 0u, 2u, 1u});
        spv_emit(cs_wo, 32u, {11u, 0u, 10u});
        spv_emit(cs_wo, 43u, {7u, 12u, 0u}); spv_emit(cs_wo, 44u, {9u, 13u, 12u, 12u});
        spv_emit(cs_wo, 59u, {11u, 20u, 0u}); /* tex_ro (b=0) */
        spv_emit(cs_wo, 59u, {11u, 21u, 0u}); /* tex_wo (b=1) */
        spv_emit(cs_wo, 54u, {2u, 4u, 0u, 3u}); spv_emit(cs_wo, 248u, {22u});
        spv_emit(cs_wo, 61u, {10u, 23u, 20u});
        spv_emit(cs_wo, 98u, {8u, 24u, 23u, 13u});  /* read tex_ro */
        spv_emit(cs_wo, 61u, {10u, 25u, 21u});
        spv_emit(cs_wo, 99u, {25u, 13u, 24u});      /* write tex_wo (write-only!) */
        spv_emit(cs_wo, 253u, {}); spv_emit(cs_wo, 56u, {});

        bs_mem::Vec<uint8_t> air_wo(131072), air_rw(131072);
        p_vk_kit_spirv_stage_req_t wreq = {};
        wreq.words = cs_wo.w; wreq.word_count = cs_wo.n; wreq.stage = BS_SMELTER_STAGE_CS;
        bs_smelter_artifact_t art_wo = {};
        int rc_wo = p_vk_kit_spirv_compile_stage(ctx2, &wreq, air_wo.data(), (uint32_t)air_wo.size(), &art_wo);
        /* Patch OpImageWrite (last inst before Ret) to write %23 (same as read!) */
        SpvBuf cs_rw = cs_wo;
        cs_rw.w[cs_rw.n - 5u] = 23u;
        wreq.words = cs_rw.w; wreq.word_count = cs_rw.n;
        bs_smelter_artifact_t art_rw = {};
        int rc_rw = p_vk_kit_spirv_compile_stage(ctx2, &wreq, air_rw.data(), (uint32_t)air_rw.size(), &art_rw);
        const char kFenceSym[] = "air.fence_texture_2d";
        bool wo_has_fence = (bs_mem_find(air_wo.data(), art_wo.byte_len, kFenceSym, sizeof(kFenceSym) - 1u) != nullptr);
        bool rw_has_fence = (bs_mem_find(air_rw.data(), art_rw.byte_len, kFenceSym, sizeof(kFenceSym) - 1u) != nullptr);
        CHECK(rc_wo == BS_SMELTER_OK && rc_rw == BS_SMELTER_OK && !wo_has_fence && rw_has_fence,
              "R22b_WRITE_ONLY_TEX_FENCE_ELIDED_RW_PRESERVED",
              "rc=(%d,%d) wo_fence=%d rw_fence=%d", rc_wo, rc_rw, (int)wo_has_fence, (int)rw_has_fence);
    }

    std::printf("TEST_DAIR_REGRESS_UNIT: fails=%d\n", g_fails);
    return g_fails ? 1 : 0;
}
