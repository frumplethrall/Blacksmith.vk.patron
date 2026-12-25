/*
 * Pure public-API unit tests for p_vk_kit_spirv_spv_has_side_effects (Kind #4B).
 */
#include "p_vk_kit_spirv.h"
#include <stdint.h>
#include <stdio.h>

typedef struct { uint32_t w[512]; uint32_t n; } spv_t;

static void sb_init(spv_t *s, uint32_t bound) {
    s->w[0] = 0x07230203u; s->w[1] = 0x00010500u; s->w[2] = 0u; s->w[3] = bound; s->w[4] = 0u;
    s->n = 5u;
}

static void sb_op(spv_t *s, uint16_t op, const uint32_t *a, uint32_t na) {
    s->w[s->n++] = ((na + 1u) << 16u) | op;
    for (uint32_t i = 0u; i < na; i++) s->w[s->n++] = a[i];
}

#define OP(s, op, ...) do { const uint32_t _a[] = { __VA_ARGS__ }; sb_op((s), (op), _a, (uint32_t)(sizeof(_a) / 4u)); } while (0)
#define OP0(s, op) sb_op((s), (op), NULL, 0u)

static int check_se(const char *name, const spv_t *s, uint8_t want) {
    uint8_t got = p_vk_kit_spirv_spv_has_side_effects(s->w, s->n);
    if (got != want) {
        fprintf(stderr, "[FAIL] %s: got=%u want=%u\n", name, got, want);
        return 1;
    }
    return 0;
}

static void build_bda(spv_t *s, uint32_t bound, int do_write) {
    sb_init(s, bound);
    OP(s, 17u, 1u); OP(s, 17u, 11u); OP(s, 17u, 5347u);
    OP(s, 14u, 5348u, 1u);
    OP(s, 15u, 4u, 4u, 0x6E69616Du, 0u, 14u);
    OP(s, 19u, 2u); OP(s, 33u, 3u, 2u);
    OP(s, 21u, 6u, 32u, 0u); OP(s, 21u, 7u, 64u, 0u);
    OP(s, 43u, 7u, 8u, 0x1000u, 0u);
    OP(s, 32u, 9u, 5349u, 6u); OP(s, 32u, 10u, 7u, 6u); OP(s, 32u, 11u, 3u, 6u);
    OP(s, 59u, 11u, 14u, 3u);
    OP(s, 54u, 2u, 4u, 0u, 3u); OP(s, 248u, 5u);
    OP(s, 59u, 10u, 15u, 7u);
    OP(s, 120u, 9u, 16u, 8u);
    OP(s, 61u, 6u, 17u, 16u, 2u, 4u);
    OP(s, 62u, 15u, 17u); OP(s, 62u, 14u, 17u);
    if (do_write) OP(s, 62u, 16u, 17u, 2u, 4u);
    OP0(s, 253u); OP0(s, 56u);
}

static void build_buf(spv_t *s, uint32_t sc, int buf_block, int mode) {
    /* mode: 0=RO load, 1=OpStore to buf, 2=OpCopyMemory buf->fn, 3=OpCopyMemory fn->buf, 4=OpCopyMemorySized fn->buf */
    sb_init(s, 32u);
    OP(s, 17u, 1u); OP(s, 14u, 0u, 1u);
    OP(s, 15u, 4u, 4u, 0x6E69616Du, 0u, 14u);
    OP(s, 71u, 8u, buf_block ? 3u : 2u);
    OP(s, 19u, 2u); OP(s, 33u, 3u, 2u);
    OP(s, 21u, 6u, 32u, 0u); OP(s, 43u, 6u, 7u, 0u); OP(s, 43u, 6u, 19u, 4u);
    OP(s, 30u, 8u, 6u);
    OP(s, 32u, 9u, sc, 8u); OP(s, 32u, 10u, sc, 6u); OP(s, 59u, 9u, 12u, sc);
    OP(s, 32u, 13u, 3u, 6u); OP(s, 59u, 13u, 14u, 3u);
    OP(s, 32u, 17u, 7u, 6u);
    OP(s, 54u, 2u, 4u, 0u, 3u); OP(s, 248u, 5u);
    OP(s, 59u, 17u, 18u, 7u);
    OP(s, 65u, 10u, 15u, 12u, 7u);
    OP(s, 61u, 6u, 16u, 15u);
    OP(s, 62u, 14u, 16u);
    if (mode == 1) OP(s, 62u, 15u, 16u);
    else if (mode == 2) OP(s, 63u, 18u, 15u);
    else if (mode == 3) OP(s, 63u, 15u, 18u);
    else if (mode == 4) OP(s, 64u, 15u, 18u, 19u);
    OP0(s, 253u); OP0(s, 56u);
}

static void build_ssa_local(spv_t *s, uint32_t param_sc) {
    /* Helper fn storing to OpFunctionParameter(param_sc) + OpCopyObject/OpSelect/OpPhi local stores. */
    sb_init(s, 40u);
    OP(s, 17u, 1u); OP(s, 14u, 0u, 1u);
    OP(s, 19u, 2u); OP(s, 20u, 20u); OP(s, 41u, 20u, 21u); /* bool, true */
    OP(s, 21u, 6u, 32u, 0u); OP(s, 43u, 6u, 7u, 1u);
    OP(s, 32u, 8u, param_sc, 6u); OP(s, 32u, 9u, 7u, 6u);
    OP(s, 32u, 10u, 6u, 6u); OP(s, 32u, 11u, 4u, 6u);
    OP(s, 59u, 10u, 12u, 6u); OP(s, 59u, 11u, 13u, 4u); /* Private, Workgroup */
    OP(s, 33u, 3u, 2u, 8u);
    OP(s, 54u, 2u, 4u, 0u, 3u);
    OP(s, 55u, 8u, 14u); /* OpFunctionParameter %param */
    OP(s, 248u, 5u);
    OP(s, 59u, 9u, 15u, 7u); OP(s, 59u, 9u, 16u, 7u);
    OP(s, 83u, 9u, 17u, 15u);              /* OpCopyObject */
    OP(s, 169u, 9u, 18u, 21u, 17u, 16u);   /* OpSelect */
    OP(s, 249u, 22u); OP(s, 248u, 22u);
    OP(s, 245u, 9u, 23u, 18u, 5u);         /* OpPhi */
    OP(s, 62u, 14u, 7u); OP(s, 62u, 12u, 7u); OP(s, 62u, 13u, 7u); OP(s, 62u, 23u, 7u);
    OP0(s, 253u); OP0(s, 56u);
}

static void build_bitcast(spv_t *s, int smuggle_local) {
    sb_init(s, 32u);
    OP(s, 17u, 1u); OP(s, 17u, 11u); OP(s, 17u, 5347u); OP(s, 14u, 5348u, 1u);
    OP(s, 19u, 2u); OP(s, 33u, 3u, 2u); OP(s, 21u, 6u, 32u, 0u); OP(s, 21u, 7u, 64u, 0u);
    OP(s, 43u, 7u, 8u, 0x2000u, 0u); OP(s, 43u, 6u, 9u, 7u);
    OP(s, 32u, 10u, 5349u, 6u); OP(s, 32u, 11u, 5349u, 6u); OP(s, 32u, 12u, 7u, 6u);
    OP(s, 54u, 2u, 4u, 0u, 3u); OP(s, 248u, 5u);
    OP(s, 120u, 10u, 13u, 8u);
    OP(s, 124u, smuggle_local ? 12u : 11u, 14u, 13u);
    if (smuggle_local) OP(s, 62u, 14u, 9u);
    OP0(s, 253u); OP0(s, 56u);
}

static int test_edge_and_ext_cases(void) {
    int fails = 0;
    spv_t s;
    build_ssa_local(&s, 7u);   fails += check_se("T5a_param_fn_phi_sel_ro", &s, 0u);
    build_ssa_local(&s, 12u);  fails += check_se("T5b_param_ssbo_wr", &s, 1u);
    const uint16_t ext_ops[] = { 99u, 242u, 318u, 4445u, 4446u, 4458u, 5364u, 5614u, 5615u, 6035u };
    for (size_t i = 0u; i < sizeof(ext_ops) / sizeof(ext_ops[0]); i++) {
        sb_init(&s, 16u); OP(&s, ext_ops[i], 1u, 2u, 3u, 4u, 5u, 6u);
        fails += check_se("T6a_ext_op", &s, 1u);
    }
    sb_init(&s, 16u); OP(&s, 16u, 4u, 11u);           fails += check_se("T6b_xfb_mode", &s, 1u);
    sb_init(&s, 16u); OP(&s, 71u, 4u, 36u, 0u);       fails += check_se("T6b_xfb_dec", &s, 1u);
    sb_init(&s, 16u); OP(&s, 72u, 4u, 0u, 36u, 0u);   fails += check_se("T6b_xfb_mdec", &s, 1u);
    sb_init(&s, 16u); OP(&s, 11u, 1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u); /* "GLSL.std.450" */
    fails += check_se("T6c_glsl_std_450_ro", &s, 0u);
    sb_init(&s, 16u); OP(&s, 11u, 1u, 0x536E6F4Eu, 0x6E616D65u, 0x2E636974u, 0x75626544u, 0x69725067u, 0x0066746Eu);
    fails += check_se("T6c_debug_printf_se", &s, 1u);
    build_bitcast(&s, 0); fails += check_se("T7a_bda_bitcast_ro", &s, 0u);
    build_bitcast(&s, 1); fails += check_se("T7a_bitcast_smuggle", &s, 1u);
    sb_init(&s, 16u); OP(&s, 14u, 2u, 1u);            fails += check_se("T7b_phys64_addr_model", &s, 1u);
    build_bda(&s, 32u, 0); s.w[s.n - 1u] = (9u << 16u) | 62u; /* truncated tail */
    fails += check_se("T7c_truncated_fail_closed", &s, 1u);
    return fails;
}

int main(void) {
    int fails = 0;
    spv_t s;
    build_bda(&s, 32u, 0);     fails += check_se("T1a_bda_ro", &s, 0u);
    build_bda(&s, 32u, 1);     fails += check_se("T1b_bda_wr", &s, 1u);
    build_buf(&s, 12u, 0, 0);  fails += check_se("T2a_ssbo_unmarked_ro", &s, 0u);
    build_buf(&s, 12u, 0, 1);  fails += check_se("T2b_ssbo_wr", &s, 1u);
    build_buf(&s, 2u,  1, 0);  fails += check_se("T2c_bufblk_ro", &s, 0u);
    build_buf(&s, 2u,  1, 1);  fails += check_se("T2d_bufblk_wr", &s, 1u);
    build_buf(&s, 12u, 0, 2);  fails += check_se("T3a_copymem_ssbo_to_fn", &s, 0u);
    build_buf(&s, 12u, 0, 3);  fails += check_se("T3b_copymem_fn_to_ssbo", &s, 1u);
    build_buf(&s, 12u, 0, 4);  fails += check_se("T3c_copymemsz_fn_to_ssbo", &s, 1u);
    build_bda(&s, 70000u, 0);  fails += check_se("T4a_large_bound_ro", &s, 0u);
    build_bda(&s, 300000u, 0); fails += check_se("T4b_huge_bound_fail_closed", &s, 1u);
    fails += test_edge_and_ext_cases();
    if (fails == 0) printf("[PASS] test_vk_spv_side_effects_unit: all T1..T7 cases verified\n");
    return fails ? 1 : 0;
}
