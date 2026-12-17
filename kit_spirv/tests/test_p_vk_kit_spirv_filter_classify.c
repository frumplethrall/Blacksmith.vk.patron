/*
 * Blacksmith/smelter/tests/test_smelter_filter_classify.c
 * Shot 119 Strict TDD tests for compile-time pure fullscreen filter classification & kernel extraction.
 *   T1: 5-tap rotated box downsample (DOOM PSO 254 pattern, with mode branch) -> DOWNSAMPLE_BOX
 *   T2: 8-tap bilinear separable Gaussian blur + tex1 accum + UBO scale (DOOM PSO 256) -> SEPARABLE_BLUR
 *   T3: Scalar luminance downsample (DOOM vid=186 R16F pyramid) -> REDUCE_SCALAR
 *   T4: Negative safety suite (SSBO store, OpKill, 3rd texture dirt mask, MRT, non-unit weights) -> NONE
 */
#include "p_vk_kit_spirv.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct spv_buf {
    uint32_t w[1024];
    uint32_t n;
    uint32_t bound;
} spv_buf_t;

static void spv_begin(spv_buf_t *b, uint32_t bound) {
    *b = (spv_buf_t){0};
    b->w[0] = 0x07230203u;
    b->w[1] = 0x00010000u;
    b->w[2] = 0u;
    b->w[3] = bound;
    b->w[4] = 0u;
    b->n = 5u;
    b->bound = bound;
}

static void spv_op(spv_buf_t *b, uint16_t op, const uint32_t *args, uint16_t nargs) {
    uint16_t wc = (uint16_t)(1u + nargs);
    b->w[b->n++] = ((uint32_t)wc << 16u) | (uint32_t)op;
    for (uint16_t i = 0u; i < nargs; i++) b->w[b->n++] = args[i];
}

static uint32_t f32_bits(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

/* T1: 5-tap rotated box downsample (1 sampled image set=0 bind=2, optional UBO mode branch, loc=0 vec4 out) */
static void build_spv_downsample_5tap(spv_buf_t *b, int with_mode_branch) {
    spv_begin(b, 120u);
    /* OpEntryPoint Fragment %1 "main" */
    uint32_t ep[] = { 4u, 1u, 0x6E69616Du, 0u };
    spv_op(b, 15u, ep, 4u);
    /* Decorations: %20 = tex0 (set=0, bind=2), %21 = out0 (loc=0), %22 = ubo (set=0, bind=0) */
    uint32_t d1[] = { 20u, 34u, 0u }; spv_op(b, 71u, d1, 3u);
    uint32_t d2[] = { 20u, 33u, 2u }; spv_op(b, 71u, d2, 3u);
    uint32_t d3[] = { 21u, 30u, 0u }; spv_op(b, 71u, d3, 3u);
    uint32_t d4[] = { 22u, 34u, 0u }; spv_op(b, 71u, d4, 3u);
    uint32_t d5[] = { 22u, 33u, 0u }; spv_op(b, 71u, d5, 3u);
    /* Types: %2=f32, %3=v4f, %4=img2D, %5=sampledImg, %6=ptr(UC,sampledImg), %7=ptr(Out,v4f), %8=ptr(Uniform,v4f) */
    uint32_t tf[]  = { 2u, 32u }; spv_op(b, 22u, tf, 2u);
    uint32_t tv4[] = { 3u, 2u, 4u }; spv_op(b, 23u, tv4, 3u);
    uint32_t ti[]  = { 4u, 2u, 1u, 0u, 0u, 0u, 1u, 0u }; spv_op(b, 25u, ti, 8u);
    uint32_t tsi[] = { 5u, 4u }; spv_op(b, 27u, tsi, 2u);
    uint32_t p_uc[] = { 6u, 0u, 5u }; spv_op(b, 32u, p_uc, 3u);
    uint32_t p_ou[] = { 7u, 3u, 3u }; spv_op(b, 32u, p_ou, 3u);
    uint32_t p_un[] = { 8u, 2u, 3u }; spv_op(b, 32u, p_un, 3u);
    /* Constant 0.2f (%10) */
    uint32_t c02[] = { 2u, 10u, f32_bits(0.2f) }; spv_op(b, 43u, c02, 3u);
    /* Variables */
    uint32_t v_t0[]  = { 6u, 20u, 0u }; spv_op(b, 59u, v_t0, 3u);
    uint32_t v_out[] = { 7u, 21u, 3u }; spv_op(b, 59u, v_out, 3u);
    uint32_t v_ubo[] = { 8u, 22u, 2u }; spv_op(b, 59u, v_ubo, 3u);
    /* Load tex0 (%30) + 5x OpImageSampleExplicitLod (%31..%35) */
    uint32_t ld_t0[] = { 5u, 30u, 20u }; spv_op(b, 61u, ld_t0, 3u);
    for (uint32_t k = 0u; k < 5u; k++) {
        uint32_t smp[] = { 3u, 31u + k, 30u, 90u + k, 2u, 10u };
        spv_op(b, 88u, smp, 6u);
    }
    /* Sum + * 0.2f */
    uint32_t a1[] = { 3u, 40u, 31u, 32u }; spv_op(b, 129u, a1, 4u);
    uint32_t a2[] = { 3u, 41u, 40u, 33u }; spv_op(b, 129u, a2, 4u);
    uint32_t a3[] = { 3u, 42u, 41u, 34u }; spv_op(b, 129u, a3, 4u);
    uint32_t a4[] = { 3u, 43u, 42u, 35u }; spv_op(b, 129u, a4, 4u);
    uint32_t m1[] = { 3u, 44u, 43u, 10u }; spv_op(b, 142u, m1, 4u);
    if (with_mode_branch) {
        uint32_t br[] = { 99u, 100u, 101u };
        spv_op(b, 250u, br, 3u);
    }
    uint32_t st[] = { 21u, 44u }; spv_op(b, 62u, st, 2u);
}

/* T2: 8-tap bilinear separable Gaussian + tex1 accum + UBO blurstep.z (DOOM PSO 256 exact!) */
static void build_spv_separable_blur_8tap(spv_buf_t *b, int with_accum, int bad_weights, int extra_tex3) {
    static const float kW[8] = {
        0.027062858f, 0.088897429f, 0.189415962f, 0.261922926f,
        0.235102504f, 0.136973053f, 0.051778302f, 0.008846952f
    };
    static const float kO[8] = {
        -6.3269038f, -4.3775406f, -2.4309988f, -0.4861147f,
         1.4584296f,  3.4039848f,  5.3518057f,  7.0f
    };
    spv_begin(b, 200u);
    uint32_t ep[] = { 4u, 1u, 0x6E69616Du, 0u };
    spv_op(b, 15u, ep, 4u);
    /* UBO struct %15: member 0 @ off=0 (positiontoviewtexture), member 1 @ off=16 (blurstep) */
    uint32_t md0[] = { 15u, 0u, 35u, 0u };  spv_op(b, 72u, md0, 4u);
    uint32_t md1[] = { 15u, 1u, 35u, 16u }; spv_op(b, 72u, md1, 4u);
    /* Descriptor bindings: %22=ubo(0,0), %20=tex0(0,1), %21=tex1(0,2), %23=out0(loc=0), optional %24=tex2(0,3) */
    uint32_t d_u0[] = { 22u, 34u, 0u }; spv_op(b, 71u, d_u0, 3u);
    uint32_t d_u1[] = { 22u, 33u, 0u }; spv_op(b, 71u, d_u1, 3u);
    uint32_t d_t0s[] = { 20u, 34u, 0u }; spv_op(b, 71u, d_t0s, 3u);
    uint32_t d_t0b[] = { 20u, 33u, 1u }; spv_op(b, 71u, d_t0b, 3u);
    if (with_accum) {
        uint32_t d_t1s[] = { 21u, 34u, 0u }; spv_op(b, 71u, d_t1s, 3u);
        uint32_t d_t1b[] = { 21u, 33u, 2u }; spv_op(b, 71u, d_t1b, 3u);
    }
    if (extra_tex3) {
        uint32_t d_t2s[] = { 24u, 34u, 0u }; spv_op(b, 71u, d_t2s, 3u);
        uint32_t d_t2b[] = { 24u, 33u, 3u }; spv_op(b, 71u, d_t2b, 3u);
    }
    uint32_t d_out[] = { 23u, 30u, 0u }; spv_op(b, 71u, d_out, 3u);

    /* Types */
    uint32_t tu32[] = { 9u, 32u, 0u }; spv_op(b, 21u, tu32, 3u);
    uint32_t c8[]   = { 9u, 10u, 8u }; spv_op(b, 43u, c8, 3u);
    uint32_t c1[]   = { 9u, 11u, 1u }; spv_op(b, 43u, c1, 3u);
    uint32_t c2[]   = { 9u, 12u, 2u }; spv_op(b, 43u, c2, 3u);
    uint32_t tf[]   = { 2u, 32u };     spv_op(b, 22u, tf, 2u);
    uint32_t tv3[]  = { 13u, 2u, 3u }; spv_op(b, 23u, tv3, 3u);
    uint32_t tv4[]  = { 3u, 2u, 4u };  spv_op(b, 23u, tv4, 3u);
    uint32_t tarr[] = { 14u, 2u, 10u };spv_op(b, 28u, tarr, 3u); /* float[8] */
    uint32_t tstr[] = { 15u, 3u, 3u }; spv_op(b, 30u, tstr, 3u); /* struct { vec4; vec4; } */
    uint32_t ti[]   = { 4u, 2u, 1u, 0u, 0u, 0u, 1u, 0u }; spv_op(b, 25u, ti, 8u);
    uint32_t tsi[]  = { 5u, 4u };      spv_op(b, 27u, tsi, 2u);
    uint32_t p_uc[] = { 6u, 0u, 5u };  spv_op(b, 32u, p_uc, 3u);
    uint32_t p_ou[] = { 7u, 3u, 3u };  spv_op(b, 32u, p_ou, 3u);
    uint32_t p_un[] = { 8u, 2u, 15u }; spv_op(b, 32u, p_un, 3u);
    uint32_t p_uf[] = { 16u, 2u, 2u }; spv_op(b, 32u, p_uf, 3u);

    /* Constant weights %40..%47 -> composite %50; offsets %60..%67 -> composite %70 */
    for (uint32_t i = 0u; i < 8u; i++) {
        float wv = bad_weights ? (kW[i] * 2.5f) : kW[i];
        uint32_t cw[] = { 2u, 40u + i, f32_bits(wv) }; spv_op(b, 43u, cw, 3u);
        uint32_t co[] = { 2u, 60u + i, f32_bits(kO[i]) }; spv_op(b, 43u, co, 3u);
    }
    uint32_t ccw[] = { 14u, 50u, 40u, 41u, 42u, 43u, 44u, 45u, 46u, 47u }; spv_op(b, 44u, ccw, 10u);
    uint32_t cco[] = { 14u, 70u, 60u, 61u, 62u, 63u, 64u, 65u, 66u, 67u }; spv_op(b, 44u, cco, 10u);

    /* Variables */
    uint32_t v_t0[]  = { 6u, 20u, 0u }; spv_op(b, 59u, v_t0, 3u);
    if (with_accum) { uint32_t v_t1[] = { 6u, 21u, 0u }; spv_op(b, 59u, v_t1, 3u); }
    if (extra_tex3) { uint32_t v_t2[] = { 6u, 24u, 0u }; spv_op(b, 59u, v_t2, 3u); }
    uint32_t v_ubo[] = { 8u, 22u, 2u }; spv_op(b, 59u, v_ubo, 3u);
    uint32_t v_out[] = { 7u, 23u, 3u }; spv_op(b, 59u, v_out, 3u);

    /* Body: sample tex0 (%80 -> %81), scale by UBO.blurstep.z (%85 -> %86 -> %87), optional + tex1 (%90 -> %91 -> %92) */
    uint32_t ld_t0[] = { 5u, 80u, 20u }; spv_op(b, 61u, ld_t0, 3u);
    uint32_t smp0[]  = { 3u, 81u, 80u, 150u, 2u, 10u }; spv_op(b, 88u, smp0, 6u);
    uint32_t ac_z[]  = { 16u, 85u, 22u, 11u, 12u }; spv_op(b, 65u, ac_z, 5u); /* ubo.member[1].comp[2] = blurstep.z */
    uint32_t ld_z[]  = { 2u, 86u, 85u }; spv_op(b, 61u, ld_z, 3u);
    uint32_t mul_z[] = { 3u, 87u, 81u, 86u }; spv_op(b, 142u, mul_z, 4u);
    uint32_t fin = 87u;
    if (with_accum) {
        uint32_t ld_t1[] = { 5u, 90u, 21u }; spv_op(b, 61u, ld_t1, 3u);
        uint32_t smp1[]  = { 3u, 91u, 90u, 151u, 2u, 10u }; spv_op(b, 88u, smp1, 6u);
        uint32_t add1[]  = { 3u, 92u, 87u, 91u }; spv_op(b, 129u, add1, 4u);
        fin = 92u;
    }
    if (extra_tex3) {
        uint32_t ld_t2[] = { 5u, 93u, 24u }; spv_op(b, 61u, ld_t2, 3u);
        uint32_t smp2[]  = { 3u, 94u, 93u, 152u, 2u, 10u }; spv_op(b, 88u, smp2, 6u);
    }
    uint32_t st[] = { 23u, fin }; spv_op(b, 62u, st, 2u);
}

/* T3: Scalar luminance reduction (1 tex, 4-tap avg -> scalar float loc=0 out) */
static void build_spv_reduce_scalar(spv_buf_t *b) {
    spv_begin(b, 80u);
    uint32_t ep[] = { 4u, 1u, 0x6E69616Du, 0u }; spv_op(b, 15u, ep, 4u);
    uint32_t d1[] = { 20u, 34u, 0u }; spv_op(b, 71u, d1, 3u);
    uint32_t d2[] = { 20u, 33u, 2u }; spv_op(b, 71u, d2, 3u);
    uint32_t d3[] = { 21u, 30u, 0u }; spv_op(b, 71u, d3, 3u);
    uint32_t tf[]  = { 2u, 32u }; spv_op(b, 22u, tf, 2u);
    uint32_t tv4[] = { 3u, 2u, 4u }; spv_op(b, 23u, tv4, 3u);
    uint32_t ti[]  = { 4u, 2u, 1u, 0u, 0u, 0u, 1u, 0u }; spv_op(b, 25u, ti, 8u);
    uint32_t tsi[] = { 5u, 4u }; spv_op(b, 27u, tsi, 2u);
    uint32_t p_uc[] = { 6u, 0u, 5u }; spv_op(b, 32u, p_uc, 3u);
    uint32_t p_ou[] = { 7u, 3u, 2u }; spv_op(b, 32u, p_ou, 3u); /* scalar float output! */
    uint32_t c25[] = { 2u, 10u, f32_bits(0.25f) }; spv_op(b, 43u, c25, 3u);
    uint32_t v_t0[]  = { 6u, 20u, 0u }; spv_op(b, 59u, v_t0, 3u);
    uint32_t v_out[] = { 7u, 21u, 3u }; spv_op(b, 59u, v_out, 3u);
    uint32_t ld_t0[] = { 5u, 30u, 20u }; spv_op(b, 61u, ld_t0, 3u);
    for (uint32_t k = 0u; k < 4u; k++) {
        uint32_t smp[] = { 3u, 31u + k, 30u, 60u + k, 2u, 10u };
        spv_op(b, 88u, smp, 6u);
    }
    uint32_t a1[] = { 2u, 40u, 31u, 32u }; spv_op(b, 129u, a1, 4u);
    uint32_t a2[] = { 2u, 41u, 40u, 33u }; spv_op(b, 129u, a2, 4u);
    uint32_t a3[] = { 2u, 42u, 41u, 34u }; spv_op(b, 129u, a3, 4u);
    uint32_t m1[] = { 2u, 43u, 42u, 10u }; spv_op(b, 133u, m1, 4u);
    uint32_t st[] = { 21u, 43u }; spv_op(b, 62u, st, 2u);
}

/* T4 helpers: SSBO write, OpKill, MRT */
static void build_spv_bad_ssbo_write(spv_buf_t *b) {
    build_spv_downsample_5tap(b, 0);
    /* Inject StorageBuffer variable %55 (sc=12) + OpStore to %55 */
    uint32_t p_sb[] = { 54u, 12u, 3u }; spv_op(b, 32u, p_sb, 3u);
    uint32_t v_sb[] = { 54u, 55u, 12u }; spv_op(b, 59u, v_sb, 3u);
    uint32_t st[]   = { 55u, 44u }; spv_op(b, 62u, st, 2u);
}

static void build_spv_bad_kill(spv_buf_t *b) {
    build_spv_downsample_5tap(b, 0);
    spv_op(b, 252u /* OpKill */, NULL, 0u);
}

static void build_spv_bad_mrt(spv_buf_t *b) {
    build_spv_downsample_5tap(b, 0);
    uint32_t d_mrt[] = { 56u, 30u, 1u }; spv_op(b, 71u, d_mrt, 3u); /* Location=1 */
    uint32_t v_mrt[] = { 7u, 56u, 3u };  spv_op(b, 59u, v_mrt, 3u);
}

/* T5: Motion Blur TileMax (1 tex set=1 bind=0, OpLoopMerge, 2x OpImageFetch, OpFOrdGreaterThan on .z) */
static void build_spv_mblur_tilemax(spv_buf_t *b) {
    spv_begin(b, 120u);
    uint32_t ep[] = { 4u, 1u, 0x6E69616Du, 0u }; spv_op(b, 15u, ep, 4u);
    uint32_t d1[] = { 20u, 34u, 1u }; spv_op(b, 71u, d1, 3u);
    uint32_t d2[] = { 20u, 33u, 0u }; spv_op(b, 71u, d2, 3u);
    uint32_t d3[] = { 21u, 30u, 0u }; spv_op(b, 71u, d3, 3u);
    uint32_t tf[] = { 2u, 32u }; spv_op(b, 22u, tf, 2u);
    uint32_t tv4[] = { 3u, 2u, 4u }; spv_op(b, 23u, tv4, 3u);
    uint32_t ti[] = { 4u, 2u, 1u, 0u, 0u, 0u, 1u, 0u }; spv_op(b, 25u, ti, 8u);
    uint32_t tsi[] = { 5u, 4u }; spv_op(b, 27u, tsi, 2u);
    uint32_t p_uc[] = { 6u, 0u, 5u }; spv_op(b, 32u, p_uc, 3u);
    uint32_t p_ou[] = { 7u, 3u, 3u }; spv_op(b, 32u, p_ou, 3u);
    uint32_t v_t0[] = { 6u, 20u, 0u }; spv_op(b, 59u, v_t0, 3u);
    uint32_t v_out[] = { 7u, 21u, 3u }; spv_op(b, 59u, v_out, 3u);
    uint32_t ld_t0[] = { 5u, 30u, 20u }; spv_op(b, 61u, ld_t0, 3u);
    uint32_t im_t0[] = { 4u, 36u, 30u }; spv_op(b, 100u /* OpImage */, im_t0, 3u);
    uint32_t f0[] = { 3u, 31u, 36u, 90u }; spv_op(b, 95u /* OpImageFetch */, f0, 4u);
    uint32_t lm[] = { 99u, 98u, 0u }; spv_op(b, 246u /* OpLoopMerge */, lm, 3u);
    uint32_t f1[] = { 3u, 32u, 36u, 91u }; spv_op(b, 95u /* OpImageFetch */, f1, 4u);
    uint32_t ez0[] = { 2u, 33u, 31u, 2u }; spv_op(b, 81u, ez0, 4u);
    uint32_t ez1[] = { 2u, 34u, 32u, 2u }; spv_op(b, 81u, ez1, 4u);
    uint32_t gt[] = { 97u, 35u, 34u, 33u }; spv_op(b, 186u /* OpFOrdGreaterThan */, gt, 4u);
    uint32_t st[] = { 21u, 32u }; spv_op(b, 62u, st, 2u);
}

/* T6: Motion Blur NeighborMax (1 tex set=1 bind=0, 9x SampleExp, 12x FOrdGt, 4x Dot, half_bias=0.498039f) */
static void build_spv_mblur_neighbormax(spv_buf_t *b) {
    spv_begin(b, 160u);
    uint32_t ep[] = { 4u, 1u, 0x6E69616Du, 0u }; spv_op(b, 15u, ep, 4u);
    uint32_t d1[] = { 20u, 34u, 1u }; spv_op(b, 71u, d1, 3u);
    uint32_t d2[] = { 20u, 33u, 0u }; spv_op(b, 71u, d2, 3u);
    uint32_t d3[] = { 21u, 30u, 0u }; spv_op(b, 71u, d3, 3u);
    uint32_t tf[] = { 2u, 32u }; spv_op(b, 22u, tf, 2u);
    uint32_t tv4[] = { 3u, 2u, 4u }; spv_op(b, 23u, tv4, 3u);
    uint32_t ti[] = { 4u, 2u, 1u, 0u, 0u, 0u, 1u, 0u }; spv_op(b, 25u, ti, 8u);
    uint32_t tsi[] = { 5u, 4u }; spv_op(b, 27u, tsi, 2u);
    uint32_t p_uc[] = { 6u, 0u, 5u }; spv_op(b, 32u, p_uc, 3u);
    uint32_t p_ou[] = { 7u, 3u, 3u }; spv_op(b, 32u, p_ou, 3u);
    uint32_t cb[] = { 2u, 10u, f32_bits(0.4980392158f) }; spv_op(b, 43u, cb, 3u);
    uint32_t v_t0[] = { 6u, 20u, 0u }; spv_op(b, 59u, v_t0, 3u);
    uint32_t v_out[] = { 7u, 21u, 3u }; spv_op(b, 59u, v_out, 3u);
    uint32_t ld_t0[] = { 5u, 30u, 20u }; spv_op(b, 61u, ld_t0, 3u);
    for (uint32_t k = 0u; k < 9u; k++) {
        uint32_t smp[] = { 3u, 40u + k, 30u, 120u + k, 2u, 10u };
        spv_op(b, 88u, smp, 6u);
    }
    for (uint32_t k = 0u; k < 12u; k++) {
        uint32_t gt[] = { 100u, 60u + k, 40u, 41u };
        spv_op(b, 186u, gt, 4u);
    }
    for (uint32_t k = 0u; k < 4u; k++) {
        uint32_t dt[] = { 2u, 80u + k, 40u, 41u };
        spv_op(b, 148u, dt, 4u);
    }
    uint32_t st[] = { 21u, 40u }; spv_op(b, 62u, st, 2u);
}

/* T7: Motion Blur Gather (3 imgs: neigh=(1,2)x1, color=(1,0)x13, encode=(1,1)x13 with .z/.w extracted) */
static void build_spv_mblur_gather(spv_buf_t *b, int bad_non_mblur_3tex) {
    spv_begin(b, 260u);
    uint32_t ep[] = { 4u, 1u, 0x6E69616Du, 0u }; spv_op(b, 15u, ep, 4u);
    /* Declare in Quake's actual scrambled order: %20=neigh(1,2), %21=color(1,0), %22=encode(1,1) */
    uint32_t d20s[] = { 20u, 34u, 1u }; spv_op(b, 71u, d20s, 3u);
    uint32_t d20b[] = { 20u, 33u, 2u }; spv_op(b, 71u, d20b, 3u);
    uint32_t d21s[] = { 21u, 34u, 1u }; spv_op(b, 71u, d21s, 3u);
    uint32_t d21b[] = { 21u, 33u, 0u }; spv_op(b, 71u, d21b, 3u);
    uint32_t d22s[] = { 22u, 34u, 1u }; spv_op(b, 71u, d22s, 3u);
    uint32_t d22b[] = { 22u, 33u, 1u }; spv_op(b, 71u, d22b, 3u);
    uint32_t d_out[] = { 23u, 30u, 0u }; spv_op(b, 71u, d_out, 3u);
    uint32_t tf[] = { 2u, 32u }; spv_op(b, 22u, tf, 2u);
    uint32_t tv4[] = { 3u, 2u, 4u }; spv_op(b, 23u, tv4, 3u);
    uint32_t ti[] = { 4u, 2u, 1u, 0u, 0u, 0u, 1u, 0u }; spv_op(b, 25u, ti, 8u);
    uint32_t tsi[] = { 5u, 4u }; spv_op(b, 27u, tsi, 2u);
    uint32_t p_uc[] = { 6u, 0u, 5u }; spv_op(b, 32u, p_uc, 3u);
    uint32_t p_ou[] = { 7u, 3u, 3u }; spv_op(b, 32u, p_ou, 3u);
    uint32_t cb[] = { 2u, 10u, f32_bits(0.4980392158f) }; spv_op(b, 43u, cb, 3u);
    uint32_t cs[] = { 2u, 11u, f32_bits(0.03125f) };      spv_op(b, 43u, cs, 3u);
    uint32_t cp[] = { 2u, 12u, f32_bits(1.0f / 14.0f) };  spv_op(b, 43u, cp, 3u);
    uint32_t v20[] = { 6u, 20u, 0u }; spv_op(b, 59u, v20, 3u);
    uint32_t v21[] = { 6u, 21u, 0u }; spv_op(b, 59u, v21, 3u);
    uint32_t v22[] = { 6u, 22u, 0u }; spv_op(b, 59u, v22, 3u);
    uint32_t v23[] = { 7u, 23u, 3u }; spv_op(b, 59u, v23, 3u);
    uint32_t l20[] = { 5u, 30u, 20u }; spv_op(b, 61u, l20, 3u);
    uint32_t l21[] = { 5u, 31u, 21u }; spv_op(b, 61u, l21, 3u);
    uint32_t l22[] = { 5u, 32u, 22u }; spv_op(b, 61u, l22, 3u);
    /* 1x neigh sample */
    uint32_t sn[] = { 3u, 40u, 30u, 200u, 2u, 10u }; spv_op(b, 88u, sn, 6u);
    uint32_t cnt = bad_non_mblur_3tex ? 1u : 13u;
    for (uint32_t k = 0u; k < cnt; k++) {
        uint32_t sc[] = { 3u, 50u + k, 31u, 201u + k, 2u, 10u }; spv_op(b, 88u, sc, 6u);
        uint32_t se[] = { 3u, 70u + k, 32u, 201u + k, 2u, 10u }; spv_op(b, 88u, se, 6u);
        /* Extract .z and .w from encode samples -> identifies encode vs color! */
        uint32_t ez[] = { 2u, 90u + k, 70u + k, 2u };  spv_op(b, 81u, ez, 4u);
        uint32_t ew[] = { 2u, 110u + k, 70u + k, 3u }; spv_op(b, 81u, ew, 4u);
        /* z*z * speed_scale */
        uint32_t z2[] = { 2u, 130u + k, 90u + k, 90u + k }; spv_op(b, 133u, z2, 4u);
        uint32_t zs[] = { 2u, 150u + k, 130u + k, 11u };    spv_op(b, 133u, zs, 4u);
    }
    if (!bad_non_mblur_3tex) {
        for (uint32_t k = 0u; k < 12u; k++) {
            uint32_t dt[] = { 2u, 170u + k, 50u, 51u }; spv_op(b, 148u, dt, 4u);
            uint32_t gt[] = { 250u, 185u + k, 90u, 91u }; spv_op(b, 186u, gt, 4u);
        }
        uint32_t dv[] = { 3u, 199u, 50u, 51u }; spv_op(b, 136u /* OpFDiv */, dv, 4u);
    }
    uint32_t st[] = { 23u, 50u }; spv_op(b, 62u, st, 2u);
}

int main(void) {
    int fails = 0;
    spv_buf_t spv;
    p_vk_kit_spirv_filter_meta_t m;

    /* T1: 5-tap downsample (with mode branch) */
    build_spv_downsample_5tap(&spv, 1);
    int r1 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r1 != 1 || m.kind != P_VK_KIT_SPIRV_FILTER_DOWNSAMPLE_BOX || m.tap_count != 5u ||
        m.tex0_set != 0u || m.tex0_bind != 2u || m.has_mode_branch != 1u) {
        fprintf(stderr, "[FAIL] T1_DOWNSAMPLE_5TAP: rc=%d kind=%u taps=%u t0=(%u,%u) br=%u\n",
                r1, m.kind, m.tap_count, m.tex0_set, m.tex0_bind, m.has_mode_branch);
        fails++;
    } else {
        printf("[PASS] T1_DOWNSAMPLE_5TAP: kind=DOWNSAMPLE_BOX taps=%u tex0=(%u,%u) mode_branch=%u exact!\n",
               m.tap_count, m.tex0_set, m.tex0_bind, m.has_mode_branch);
    }

    /* T2: 8-tap bilinear Gaussian + tex1 accum + UBO blurstep.z */
    build_spv_separable_blur_8tap(&spv, 1, 0, 0);
    int r2 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    int w_ok = (m.tap_count == 8u &&
                fabsf(m.weights[0] - 0.027062858f) < 1e-5f &&
                fabsf(m.weights[3] - 0.261922926f) < 1e-5f &&
                fabsf(m.offsets[0] - (-6.3269038f)) < 1e-4f &&
                fabsf(m.offsets[7] - 7.0f) < 1e-4f);
    if (r2 != 1 || m.kind != P_VK_KIT_SPIRV_FILTER_SEPARABLE_BLUR || !w_ok ||
        m.has_accum_tex != 1u || m.tex0_bind != 1u || m.tex1_bind != 2u ||
        m.has_ubo_scale != 1u || m.scale_ubo_byte_off != 16u || m.scale_ubo_comp != 2u) {
        fprintf(stderr, "[FAIL] T2_SEPARABLE_BLUR_8TAP: rc=%d kind=%u taps=%u accum=%u t0=%u t1=%u ubo_sc=%u(off=%u,c=%u) w0=%.5f o0=%.3f\n",
                r2, m.kind, m.tap_count, m.has_accum_tex, m.tex0_bind, m.tex1_bind,
                m.has_ubo_scale, m.scale_ubo_byte_off, m.scale_ubo_comp, m.weights[0], m.offsets[0]);
        fails++;
    } else {
        printf("[PASS] T2_SEPARABLE_BLUR_8TAP: kind=SEPARABLE_BLUR taps=8 w0=%.5f o0=%.3f accum=tex(%u,%u) ubo_scale=off%u.%c exact!\n",
               m.weights[0], m.offsets[0], m.tex1_set, m.tex1_bind, m.scale_ubo_byte_off, "xyzw"[m.scale_ubo_comp]);
    }

    /* T3: Scalar luminance reduction */
    build_spv_reduce_scalar(&spv);
    int r3 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r3 != 1 || m.kind != P_VK_KIT_SPIRV_FILTER_REDUCE_SCALAR || m.tap_count != 4u) {
        fprintf(stderr, "[FAIL] T3_REDUCE_SCALAR: rc=%d kind=%u taps=%u\n", r3, m.kind, m.tap_count);
        fails++;
    } else {
        printf("[PASS] T3_REDUCE_SCALAR: kind=REDUCE_SCALAR taps=%u exact!\n", m.tap_count);
    }

    /* T4: Negative safety rejections (must ALL return 0 / NONE) */
    int bad_pass = 1;
    build_spv_bad_ssbo_write(&spv);
    if (p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m) != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T4a_REJECT_SSBO_WRITE: wrongly accepted kind=%u\n", m.kind);
        bad_pass = 0;
    }
    build_spv_bad_kill(&spv);
    if (p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m) != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T4b_REJECT_OPKILL: wrongly accepted kind=%u\n", m.kind);
        bad_pass = 0;
    }
    build_spv_bad_mrt(&spv);
    if (p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m) != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T4c_REJECT_MRT: wrongly accepted kind=%u\n", m.kind);
        bad_pass = 0;
    }
    build_spv_separable_blur_8tap(&spv, 1, 1, 0); /* non-unit weights (sum=2.5) */
    if (p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m) != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T4d_REJECT_NONUNIT_WEIGHTS: wrongly accepted kind=%u\n", m.kind);
        bad_pass = 0;
    }
    build_spv_separable_blur_8tap(&spv, 1, 0, 1); /* 3 textures (dirt mask!) */
    if (p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m) != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T4e_REJECT_3RD_TEXTURE: wrongly accepted kind=%u\n", m.kind);
        bad_pass = 0;
    }
    if (!bad_pass) fails++;
    else printf("[PASS] T4_NEGATIVE_SAFETY_REJECTIONS: SSBO/OpKill/MRT/non-unit-weights/3rd-tex all rejected exact!\n");

    /* T5: Motion Blur TileMax */
    build_spv_mblur_tilemax(&spv);
    int r5 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r5 != 1 || m.kind != P_VK_KIT_SPIRV_FILTER_MBLUR_TILEMAX || m.tex0_set != 1u || m.tex0_bind != 0u) {
        fprintf(stderr, "[FAIL] T5_MBLUR_TILEMAX: rc=%d kind=%u tex0=(%u,%u)\n", r5, m.kind, m.tex0_set, m.tex0_bind);
        fails++;
    } else {
        printf("[PASS] T5_MBLUR_TILEMAX: kind=MBLUR_TILEMAX tex0=(%u,%u) exact!\n", m.tex0_set, m.tex0_bind);
    }

    /* T6: Motion Blur NeighborMax */
    build_spv_mblur_neighbormax(&spv);
    int r6 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r6 != 1 || m.kind != P_VK_KIT_SPIRV_FILTER_MBLUR_NEIGHBORMAX || m.tex0_set != 1u || m.tex0_bind != 0u ||
        fabsf(m.weights[0] - 0.4980392158f) > 1e-4f) {
        fprintf(stderr, "[FAIL] T6_MBLUR_NEIGHBORMAX: rc=%d kind=%u tex0=(%u,%u) bias=%.5f\n",
                r6, m.kind, m.tex0_set, m.tex0_bind, m.weights[0]);
        fails++;
    } else {
        printf("[PASS] T6_MBLUR_NEIGHBORMAX: kind=MBLUR_NEIGHBORMAX tex0=(%u,%u) half_bias=%.6f exact!\n",
               m.tex0_set, m.tex0_bind, m.weights[0]);
    }

    /* T7: Motion Blur Gather (arbitrary tex decl order -> color=(1,0), encode=(1,1), neigh=(1,2)) */
    build_spv_mblur_gather(&spv, 0);
    int r7 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r7 != 1 || m.kind != P_VK_KIT_SPIRV_FILTER_MBLUR_GATHER || m.tap_count != 6u ||
        m.tex0_set != 1u || m.tex0_bind != 0u ||
        m.tex1_set != 1u || m.tex1_bind != 1u ||
        m.tex2_set != 1u || m.tex2_bind != 2u ||
        fabsf(m.weights[0] - 0.4980392158f) > 1e-4f ||
        fabsf(m.weights[1] - 0.03125f) > 1e-5f ||
        fabsf(m.weights[2] - (1.0f / 14.0f)) > 1e-5f) {
        fprintf(stderr, "[FAIL] T7_MBLUR_GATHER: rc=%d kind=%u pairs=%u t0=(%u,%u) t1=(%u,%u) t2=(%u,%u) w=(%.5f,%.5f,%.5f)\n",
                r7, m.kind, m.tap_count, m.tex0_set, m.tex0_bind, m.tex1_set, m.tex1_bind,
                m.tex2_set, m.tex2_bind, m.weights[0], m.weights[1], m.weights[2]);
        fails++;
    } else {
        printf("[PASS] T7_MBLUR_GATHER: kind=MBLUR_GATHER pairs=%u color=(%u,%u) encode=(%u,%u) neigh=(%u,%u) exact!\n",
               m.tap_count, m.tex0_set, m.tex0_bind, m.tex1_set, m.tex1_bind, m.tex2_set, m.tex2_bind);
    }

    /* T8: Negative 3-texture non-mblur rejection (e.g. SMAA BlendWeights 1/1/1 samples) */
    build_spv_mblur_gather(&spv, 1);
    int r8 = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r8 != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T8_REJECT_3TEX_NON_MBLUR: wrongly accepted rc=%d kind=%u\n", r8, m.kind);
        fails++;
    } else {
        printf("[PASS] T8_REJECT_3TEX_NON_MBLUR: 3-tex non-mblur rejected exact!\n");
    }

    /* T9 (migrated R1a/R1b): filter classifier rejects OpDemoteToHelperInvocation (5380) and OpTerminateInvocation (4416) */
    build_spv_downsample_5tap(&spv, 0);
    spv_op(&spv, 5380u, NULL, 0u);
    int r9a = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r9a != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T9a_FILTER_REJECTS_DEMOTE: rc=%d kind=%u\n", r9a, m.kind);
        fails++;
    } else {
        printf("[PASS] T9a_FILTER_REJECTS_DEMOTE\n");
    }

    build_spv_downsample_5tap(&spv, 0);
    spv_op(&spv, 4416u, NULL, 0u);
    int r9b = p_vk_kit_spirv_classify_filter(spv.w, spv.n, &m);
    if (r9b != 0 || m.kind != P_VK_KIT_SPIRV_FILTER_NONE) {
        fprintf(stderr, "[FAIL] T9b_FILTER_REJECTS_TERMINATE: rc=%d kind=%u\n", r9b, m.kind);
        fails++;
    } else {
        printf("[PASS] T9b_FILTER_REJECTS_TERMINATE\n");
    }

    /* T10: Vulkan Patron-private (set, bind) slot formulas, bind-map & pull-vertex predicates */
    {
        int ok = (p_vk_kit_spirv_vtx_buf_idx(0u) == 0u) &&
                 (p_vk_kit_spirv_vtx_buf_idx(4u) == 12u) &&
                 (p_vk_kit_spirv_buf_idx(0u, 0u) == 4u) &&
                 (p_vk_kit_spirv_tex_idx(0u, 3u) == 3u) &&
                 (p_vk_kit_spirv_smp_idx(0u, 2u) == 2u);
        p_vk_kit_spirv_bind_entry_t bm[3];
        (void)bs_mem_zero(NULL, bm, sizeof(bm));
        bm[0].set = 0u; bm[0].kind = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 4u; bm[0].aux = 2u; bm[0].binding = 1u;
        bm[1].set = 0u; bm[1].kind = 1u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF | P_VK_BIND_FLAG_BINDLESS; bm[1].msl_idx = 10u; bm[1].binding = 5u;
        bm[2].set = 1u; bm[2].kind = 0u; bm[2].flags = 0u; bm[2].msl_idx = 33u; bm[2].binding = 0u;
        const p_vk_kit_spirv_bind_entry_t *found = p_vk_kit_spirv_bind_map_find(bm, 3u, 0u, 5u, 1u);
        ok = ok && (found == &bm[1]) &&
             (p_vk_kit_spirv_bind_map_find(bm, 3u, 0u, 99u, 0u) == NULL) &&
             (p_vk_kit_spirv_bind_map_argbuf_end_id(bm, 3u, 0u) == 12u) &&
             (p_vk_kit_spirv_bind_map_has_overflow(bm, 2u) == 0) &&
             (p_vk_kit_spirv_bind_map_has_overflow(bm, 3u) == 1);
        p_vk_kit_spirv_pull_vtx_t pv;
        (void)bs_mem_zero(NULL, &pv, sizeof(pv));
        pv.attr_count = 1u; pv.bind_count = 1u;
        pv.attrs[0].location = 0u; pv.attrs[0].binding = 0u; pv.binds[0].stride = 16u;
        ok = ok && (p_vk_kit_spirv_pull_vtx_needed(NULL) == 0) &&
             (p_vk_kit_spirv_pull_vtx_needed(&pv) == 0);
        pv.dyn_stride_mask = 1u;
        ok = ok && (p_vk_kit_spirv_pull_vtx_needed(&pv) == 1);
        pv.dyn_stride_mask = 0u;
        pv.attrs[0].mtl_format = 68u; /* synthetic VK_FORMAT_R64_SFLOAT pull code */
        ok = ok && (p_vk_kit_spirv_pull_vtx_needed(&pv) == 1);
        if (!ok) {
            fprintf(stderr, "[FAIL] T10_VK_BIND_SLOT_AND_MAP\n");
            fails++;
        } else {
            printf("[PASS] T10_VK_BIND_SLOT_AND_MAP\n");
        }
    }

    printf("BS_SMELTER_FILTER_CLASSIFY_SUMMARY: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
