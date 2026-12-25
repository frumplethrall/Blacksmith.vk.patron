/*
 * Blacksmith/smelter/tests/test_smelter_opt_diff_gpu.c
 * Real Metal 4 GPU O0-vs-O2 differential replay regression suite + CLI corpus runner.
 *
 * Modes:
 *   1. Default (no args): packs 4 real-pattern compute shaders into .dairreq bundles,
 *      replays each at opt_level=0 (unoptimized reference) vs opt_level=2 (AGX O2),
 *      executes BOTH on Apple Silicon GPU with identical inputs, and asserts exact parity.
 *   2. CLI corpus mode: test_smelter_opt_diff_gpu <file.dairreq | dir_of_dairreq>
 *      Replays every .dairreq at O0 vs O2 through DirectAIR + Metal 4 backend compile
 *      to isolate any optimizer divergence across captured game shaders.
 *
 * Pure C23 public APIs only (bs_core.h, bs_mem.h, bs_smelter.h); 100% bs_mem*.
 */
#include "p_vk_kit_spirv_diff_harness.h"
#include "p_vk_kit_spirv.h"

#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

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

/* ============================================================================
 * 4 Real-Pattern SPIR-V Generators (O0 vs O2 GPU Differential Parity)
 * ============================================================================ */

/* Case 1: Aliased 3D storage write (b0) + OpImageFetch (b2, ArgBuf alias) -> SSBO (b1). */
static void build_spv_aliased_3d_fence(spv_buf_t *cs) {
    const uint32_t wval_bits = 0x40E00000u; /* 7.0f */
    const uint32_t one_bits  = 0x3F800000u; /* 1.0f */
    spv_begin(cs, 96u);
    SPV(cs, 17u, 1u); SPV(cs, 14u, 0u, 1u);
    SPV(cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 30u);
    SPV(cs, 16u, 4u, 17u, 4u, 4u, 4u);
    SPV(cs, 71u, 30u, 11u, 27u);
    SPV(cs, 71u, 15u, 6u, 4u); SPV(cs, 71u, 16u, 2u); SPV(cs, 72u, 16u, 0u, 35u, 0u);
    SPV(cs, 71u, 31u, 34u, 0u); SPV(cs, 71u, 31u, 33u, 0u);
    SPV(cs, 71u, 32u, 34u, 0u); SPV(cs, 71u, 32u, 33u, 1u);
    SPV(cs, 71u, 35u, 34u, 0u); SPV(cs, 71u, 35u, 33u, 2u);

    SPV(cs, 19u, 2u); SPV(cs, 33u, 3u, 2u);
    SPV(cs, 22u, 5u, 32u); SPV(cs, 21u, 6u, 32u, 0u); SPV(cs, 21u, 7u, 32u, 1u);
    SPV(cs, 23u, 8u, 5u, 4u); SPV(cs, 23u, 9u, 6u, 3u); SPV(cs, 23u, 10u, 7u, 3u);
    SPV(cs, 32u, 11u, 1u, 9u);
    SPV(cs, 25u, 12u, 5u, 2u, 0u, 0u, 0u, 2u, 1u);
    SPV(cs, 32u, 13u, 0u, 12u);
    SPV(cs, 25u, 14u, 5u, 2u, 0u, 0u, 0u, 1u, 0u);
    SPV(cs, 32u, 19u, 0u, 14u);
    SPV(cs, 29u, 15u, 5u); SPV(cs, 30u, 16u, 15u);
    SPV(cs, 32u, 17u, 12u, 16u); SPV(cs, 32u, 18u, 12u, 5u);

    SPV(cs, 43u, 6u, 20u, 0u); SPV(cs, 43u, 6u, 21u, 1u); SPV(cs, 43u, 6u, 22u, 2u);
    SPV(cs, 43u, 6u, 23u, 3u); SPV(cs, 43u, 6u, 24u, 4u); SPV(cs, 43u, 6u, 25u, 16u);
    SPV(cs, 43u, 5u, 28u, wval_bits); SPV(cs, 43u, 5u, 29u, one_bits);
    SPV(cs, 44u, 8u, 33u, 28u, 28u, 28u, 29u);

    SPV(cs, 59u, 11u, 30u, 1u); SPV(cs, 59u, 13u, 31u, 0u);
    SPV(cs, 59u, 17u, 32u, 12u); SPV(cs, 59u, 19u, 35u, 0u);
    SPV(cs, 54u, 2u, 4u, 0u, 3u); SPV(cs, 248u, 40u);
    SPV(cs, 61u, 9u, 41u, 30u);
    SPV(cs, 81u, 6u, 42u, 41u, 0u); SPV(cs, 81u, 6u, 43u, 41u, 1u); SPV(cs, 81u, 6u, 44u, 41u, 2u);
    SPV(cs, 124u, 10u, 45u, 41u);
    SPV(cs, 61u, 12u, 46u, 31u);
    SPV(cs, 99u, 46u, 45u, 33u);
    SPV(cs, 61u, 14u, 49u, 35u);
    SPV(cs, 95u, 8u, 48u, 49u, 45u, 2u, 20u);
    SPV(cs, 132u, 6u, 50u, 44u, 25u); SPV(cs, 132u, 6u, 51u, 43u, 24u);
    SPV(cs, 128u, 6u, 52u, 50u, 51u); SPV(cs, 128u, 6u, 53u, 52u, 42u);
    SPV(cs, 132u, 6u, 54u, 53u, 24u);
    SPV(cs, 128u, 6u, 55u, 54u, 21u); SPV(cs, 128u, 6u, 56u, 54u, 22u); SPV(cs, 128u, 6u, 57u, 54u, 23u);
    SPV(cs, 81u, 5u, 60u, 48u, 0u); SPV(cs, 81u, 5u, 61u, 48u, 1u);
    SPV(cs, 81u, 5u, 62u, 48u, 2u); SPV(cs, 81u, 5u, 63u, 48u, 3u);
    SPV(cs, 65u, 18u, 64u, 32u, 20u, 54u); SPV(cs, 62u, 64u, 60u);
    SPV(cs, 65u, 18u, 65u, 32u, 20u, 55u); SPV(cs, 62u, 65u, 61u);
    SPV(cs, 65u, 18u, 66u, 32u, 20u, 56u); SPV(cs, 62u, 66u, 62u);
    SPV(cs, 65u, 18u, 67u, 32u, 20u, 57u); SPV(cs, 62u, 67u, 63u);
    SPV0(cs, 253u); SPV0(cs, 56u);
}

/* Case 2: Function-scope local array SROA + loop + conditional branch -> SSBO (b0, 256 floats). */
static void build_spv_local_sroa_loop(spv_buf_t *cs) {
    spv_begin(cs, 96u);
    SPV(cs, 17u, 1u); SPV(cs, 14u, 0u, 1u);
    SPV(cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 30u);
    SPV(cs, 16u, 4u, 17u, 64u, 1u, 1u);
    SPV(cs, 71u, 30u, 11u, 27u);
    SPV(cs, 71u, 15u, 6u, 4u); SPV(cs, 71u, 16u, 2u); SPV(cs, 72u, 16u, 0u, 35u, 0u);
    SPV(cs, 71u, 31u, 34u, 0u); SPV(cs, 71u, 31u, 33u, 0u);

    SPV(cs, 19u, 2u); SPV(cs, 33u, 3u, 2u);
    SPV(cs, 22u, 5u, 32u); SPV(cs, 21u, 6u, 32u, 0u); SPV(cs, 20u, 7u);
    SPV(cs, 23u, 9u, 6u, 3u);
    SPV(cs, 32u, 11u, 1u, 9u);
    SPV(cs, 43u, 6u, 20u, 0u); SPV(cs, 43u, 6u, 21u, 1u); SPV(cs, 43u, 6u, 22u, 2u);
    SPV(cs, 43u, 6u, 23u, 3u); SPV(cs, 43u, 6u, 24u, 4u); SPV(cs, 43u, 6u, 25u, 8u);
    SPV(cs, 43u, 5u, 26u, 0x00000000u); /* 0.0f */
    SPV(cs, 43u, 5u, 27u, 0x3F000000u); /* 0.5f */

    SPV(cs, 28u, 12u, 5u, 24u);         /* float[4] */
    SPV(cs, 32u, 13u, 7u, 12u);         /* Function ptr float[4] */
    SPV(cs, 32u, 14u, 7u, 5u);          /* Function ptr float */
    SPV(cs, 32u, 19u, 7u, 6u);          /* Function ptr uint */
    SPV(cs, 29u, 15u, 5u); SPV(cs, 30u, 16u, 15u);
    SPV(cs, 32u, 17u, 12u, 16u); SPV(cs, 32u, 18u, 12u, 5u);

    SPV(cs, 59u, 11u, 30u, 1u);
    SPV(cs, 59u, 17u, 31u, 12u);

    SPV(cs, 54u, 2u, 4u, 0u, 3u);
    SPV(cs, 248u, 40u);
    SPV(cs, 59u, 13u, 41u, 7u);         /* acc[4] */
    SPV(cs, 59u, 19u, 42u, 7u);         /* i */
    /* Zero acc[0..3] and i = 0 */
    SPV(cs, 65u, 14u, 43u, 41u, 20u); SPV(cs, 62u, 43u, 26u);
    SPV(cs, 65u, 14u, 44u, 41u, 21u); SPV(cs, 62u, 44u, 26u);
    SPV(cs, 65u, 14u, 45u, 41u, 22u); SPV(cs, 62u, 45u, 26u);
    SPV(cs, 65u, 14u, 46u, 41u, 23u); SPV(cs, 62u, 46u, 26u);
    SPV(cs, 62u, 42u, 20u);
    SPV(cs, 61u, 9u, 47u, 30u); SPV(cs, 81u, 6u, 48u, 47u, 0u); /* tid */
    SPV(cs, 249u, 50u);

    /* Loop header %50 */
    SPV(cs, 248u, 50u);
    SPV(cs, 246u, 59u, 58u, 0u);        /* OpLoopMerge merge=%59 cont=%58 */
    SPV(cs, 249u, 51u);

    SPV(cs, 248u, 51u);
    SPV(cs, 61u, 6u, 52u, 42u);         /* iv = i */
    SPV(cs, 176u, 7u, 53u, 52u, 25u);   /* OpULessThan: iv < 8 */
    SPV(cs, 250u, 53u, 54u, 59u);

    /* Loop body %54 */
    SPV(cs, 248u, 54u);
    SPV(cs, 199u, 6u, 60u, 52u, 23u);   /* slot = iv & 3 */
    SPV(cs, 199u, 6u, 61u, 52u, 21u);   /* odd = iv & 1 */
    SPV(cs, 170u, 7u, 62u, 61u, 20u);   /* odd == 0 */
    SPV(cs, 128u, 6u, 63u, 48u, 52u);   /* tid + iv */
    SPV(cs, 112u, 5u, 64u, 63u);        /* float(tid + iv) */
    SPV(cs, 112u, 5u, 65u, 52u);        /* float(iv) */
    SPV(cs, 133u, 5u, 66u, 65u, 27u);   /* 0.5f * float(iv) */
    SPV(cs, 247u, 57u, 0u);             /* OpSelectionMerge %57 */
    SPV(cs, 250u, 62u, 55u, 56u);

    SPV(cs, 248u, 55u);                 /* then: acc[slot] += float(tid + iv) */
    SPV(cs, 65u, 14u, 67u, 41u, 60u);
    SPV(cs, 61u, 5u, 68u, 67u);
    SPV(cs, 129u, 5u, 69u, 68u, 64u);
    SPV(cs, 62u, 67u, 69u);
    SPV(cs, 249u, 57u);

    SPV(cs, 248u, 56u);                 /* else: acc[slot] += 0.5f * float(iv) */
    SPV(cs, 65u, 14u, 70u, 41u, 60u);
    SPV(cs, 61u, 5u, 71u, 70u);
    SPV(cs, 129u, 5u, 72u, 71u, 66u);
    SPV(cs, 62u, 70u, 72u);
    SPV(cs, 249u, 57u);

    SPV(cs, 248u, 57u);
    SPV(cs, 249u, 58u);

    /* Continue %58 */
    SPV(cs, 248u, 58u);
    SPV(cs, 128u, 6u, 73u, 52u, 21u);
    SPV(cs, 62u, 42u, 73u);
    SPV(cs, 249u, 50u);

    /* Merge %59: store acc[0..3] to ssbo[tid*4 + 0..3] */
    SPV(cs, 248u, 59u);
    SPV(cs, 132u, 6u, 74u, 48u, 24u);
    SPV(cs, 128u, 6u, 75u, 74u, 21u);
    SPV(cs, 128u, 6u, 76u, 74u, 22u);
    SPV(cs, 128u, 6u, 77u, 74u, 23u);
    SPV(cs, 61u, 5u, 78u, 43u); SPV(cs, 65u, 18u, 82u, 31u, 20u, 74u); SPV(cs, 62u, 82u, 78u);
    SPV(cs, 61u, 5u, 79u, 44u); SPV(cs, 65u, 18u, 83u, 31u, 20u, 75u); SPV(cs, 62u, 83u, 79u);
    SPV(cs, 61u, 5u, 80u, 45u); SPV(cs, 65u, 18u, 84u, 31u, 20u, 76u); SPV(cs, 62u, 84u, 80u);
    SPV(cs, 61u, 5u, 81u, 46u); SPV(cs, 65u, 18u, 85u, 31u, 20u, 77u); SPV(cs, 62u, 85u, 81u);
    SPV0(cs, 253u); SPV0(cs, 56u);
}

/* Case 3: GLSL.std.450 Pow(-0.0f)/Fma/Clamp/Sqrt/Exp2 lighting math (b0=in, b1=out). */
static void build_spv_math_pow_clamp(spv_buf_t *cs) {
    spv_begin(cs, 96u);
    SPV(cs, 17u, 1u);
    SPV(cs, 11u, 1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u); /* GLSL.std.450 */
    SPV(cs, 14u, 0u, 1u);
    SPV(cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 30u);
    SPV(cs, 16u, 4u, 17u, 64u, 1u, 1u);
    SPV(cs, 71u, 30u, 11u, 27u);
    SPV(cs, 71u, 15u, 6u, 4u); SPV(cs, 71u, 16u, 2u); SPV(cs, 72u, 16u, 0u, 35u, 0u);
    SPV(cs, 71u, 31u, 34u, 0u); SPV(cs, 71u, 31u, 33u, 0u);
    SPV(cs, 71u, 32u, 34u, 0u); SPV(cs, 71u, 32u, 33u, 1u);

    SPV(cs, 19u, 2u); SPV(cs, 33u, 3u, 2u);
    SPV(cs, 22u, 5u, 32u); SPV(cs, 21u, 6u, 32u, 0u); SPV(cs, 23u, 9u, 6u, 3u);
    SPV(cs, 32u, 11u, 1u, 9u);
    SPV(cs, 29u, 15u, 5u); SPV(cs, 30u, 16u, 15u);
    SPV(cs, 32u, 17u, 12u, 16u); SPV(cs, 32u, 18u, 12u, 5u);

    SPV(cs, 43u, 6u, 20u, 0u); SPV(cs, 43u, 6u, 21u, 1u);
    SPV(cs, 43u, 6u, 22u, 2u); SPV(cs, 43u, 6u, 23u, 3u); SPV(cs, 43u, 6u, 24u, 4u);
    SPV(cs, 43u, 5u, 25u, 0x00000000u); /* 0.0f */
    SPV(cs, 43u, 5u, 26u, 0x400CCCCDu); /* 2.2f */
    SPV(cs, 43u, 5u, 27u, 0x3F400000u); /* 0.75f */
    SPV(cs, 43u, 5u, 28u, 0x3E800000u); /* 0.25f */
    SPV(cs, 43u, 5u, 29u, 0x40000000u); /* 2.0f */
    SPV(cs, 43u, 5u, 33u, 0xC0800000u); /* -4.0f */
    SPV(cs, 43u, 5u, 34u, 0x40800000u); /* 4.0f */

    SPV(cs, 59u, 11u, 30u, 1u); SPV(cs, 59u, 17u, 31u, 12u); SPV(cs, 59u, 17u, 32u, 12u);
    SPV(cs, 54u, 2u, 4u, 0u, 3u); SPV(cs, 248u, 40u);
    SPV(cs, 61u, 9u, 41u, 30u); SPV(cs, 81u, 6u, 42u, 41u, 0u);
    SPV(cs, 65u, 18u, 43u, 31u, 20u, 42u); SPV(cs, 61u, 5u, 44u, 43u); /* x = in[tid] */

    SPV(cs, 12u, 5u, 45u, 1u, 40u, 44u, 25u);       /* FMax(x, 0.0f) */
    SPV(cs, 12u, 5u, 46u, 1u, 26u, 45u, 26u);       /* Pow(FMax(x, 0.0f), 2.2f) */
    SPV(cs, 12u, 5u, 47u, 1u, 50u, 44u, 27u, 28u);  /* Fma(x, 0.75f, 0.25f) */
    SPV(cs, 12u, 5u, 48u, 1u, 43u, 47u, 25u, 29u);  /* FClamp(fma, 0, 2) */
    SPV(cs, 12u, 5u, 49u, 1u, 31u, 45u);            /* Sqrt(FMax(x, 0)) */
    SPV(cs, 12u, 5u, 50u, 1u, 43u, 44u, 33u, 34u);  /* FClamp(x, -4, 4) */
    SPV(cs, 12u, 5u, 51u, 1u, 29u, 50u);            /* Exp2(clamp) */

    SPV(cs, 132u, 6u, 52u, 42u, 24u);
    SPV(cs, 128u, 6u, 53u, 52u, 21u); SPV(cs, 128u, 6u, 54u, 52u, 22u); SPV(cs, 128u, 6u, 55u, 52u, 23u);
    SPV(cs, 65u, 18u, 60u, 32u, 20u, 52u); SPV(cs, 62u, 60u, 46u);
    SPV(cs, 65u, 18u, 61u, 32u, 20u, 53u); SPV(cs, 62u, 61u, 48u);
    SPV(cs, 65u, 18u, 62u, 32u, 20u, 54u); SPV(cs, 62u, 62u, 49u);
    SPV(cs, 65u, 18u, 63u, 32u, 20u, 55u); SPV(cs, 62u, 63u, 51u);
    SPV0(cs, 253u); SPV0(cs, 56u);
}

/* Case 4: Workgroup shared array + OpControlBarrier + cross-lane reduction -> SSBO (b0, 64 floats). */
static void build_spv_workgroup_barrier_shared(spv_buf_t *cs) {
    spv_begin(cs, 96u);
    SPV(cs, 17u, 1u); SPV(cs, 14u, 0u, 1u);
    SPV(cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 30u);
    SPV(cs, 16u, 4u, 17u, 64u, 1u, 1u);
    SPV(cs, 71u, 30u, 11u, 27u);
    SPV(cs, 71u, 15u, 6u, 4u); SPV(cs, 71u, 16u, 2u); SPV(cs, 72u, 16u, 0u, 35u, 0u);
    SPV(cs, 71u, 31u, 34u, 0u); SPV(cs, 71u, 31u, 33u, 0u);

    SPV(cs, 19u, 2u); SPV(cs, 33u, 3u, 2u);
    SPV(cs, 22u, 5u, 32u); SPV(cs, 21u, 6u, 32u, 0u); SPV(cs, 23u, 9u, 6u, 3u);
    SPV(cs, 32u, 11u, 1u, 9u);
    SPV(cs, 43u, 6u, 20u, 0u); SPV(cs, 43u, 6u, 21u, 1u); SPV(cs, 43u, 6u, 22u, 2u);
    SPV(cs, 43u, 6u, 23u, 63u); SPV(cs, 43u, 6u, 24u, 64u); SPV(cs, 43u, 6u, 25u, 0x108u);
    SPV(cs, 28u, 12u, 5u, 24u);         /* float[64] */
    SPV(cs, 32u, 13u, 4u, 12u);         /* Workgroup ptr float[64] */
    SPV(cs, 32u, 14u, 4u, 5u);          /* Workgroup ptr float */
    SPV(cs, 29u, 15u, 5u); SPV(cs, 30u, 16u, 15u);
    SPV(cs, 32u, 17u, 12u, 16u); SPV(cs, 32u, 18u, 12u, 5u);

    SPV(cs, 59u, 11u, 30u, 1u); SPV(cs, 59u, 17u, 31u, 12u); SPV(cs, 59u, 13u, 32u, 4u);
    SPV(cs, 54u, 2u, 4u, 0u, 3u); SPV(cs, 248u, 40u);
    SPV(cs, 61u, 9u, 41u, 30u); SPV(cs, 81u, 6u, 42u, 41u, 0u); /* lid */
    SPV(cs, 128u, 6u, 43u, 42u, 21u);   /* lid + 1 */
    SPV(cs, 112u, 5u, 44u, 43u);        /* float(lid + 1) */
    SPV(cs, 65u, 14u, 45u, 32u, 42u);   /* &sh[lid] */
    SPV(cs, 62u, 45u, 44u);
    SPV(cs, 224u, 22u, 22u, 25u);       /* OpControlBarrier(Workgroup, Workgroup, 0x108) */
    SPV(cs, 198u, 6u, 46u, 42u, 21u);   /* lid ^ 1 */
    SPV(cs, 130u, 6u, 47u, 23u, 42u);   /* 63 - lid */
    SPV(cs, 65u, 14u, 48u, 32u, 46u); SPV(cs, 61u, 5u, 49u, 48u);
    SPV(cs, 65u, 14u, 50u, 32u, 47u); SPV(cs, 61u, 5u, 51u, 50u);
    SPV(cs, 129u, 5u, 52u, 49u, 51u);   /* sh[lid^1] + sh[63-lid] */
    SPV(cs, 65u, 18u, 53u, 31u, 20u, 42u); SPV(cs, 62u, 53u, 52u);
    SPV0(cs, 253u); SPV0(cs, 56u);
}

/* ============================================================================
 * GPU Execution & Differential Comparison Engine
 * ============================================================================ */

static int run_cs_variant_gpu(diff_core_t *dc,
                              const uint8_t *air, uint32_t air_len, uint32_t used_disc_ts,
                              uint32_t tpg_x, uint32_t tpg_y, uint32_t tpg_z,
                              int is_argbuf_3d, const diff_gpu_buf_t *in_b, diff_gpu_buf_t *out_b,
                              uint64_t frame_n) {
    uint32_t flags = BS_CORE_LIB_FLAG_AIR_BINARY | (used_disc_ts ? 0u : BS_CORE_LIB_FLAG_NO_DISC_TS);
    bs_core_compute_pso_desc_t cp;
    bs_mem_zero(NULL, &cp, sizeof(cp));
    snprintf(cp.cs_entry, sizeof(cp.cs_entry), "%s", "cs_vk");
    cp.wg_x = tpg_x; cp.wg_y = tpg_y; cp.wg_z = tpg_z;

    bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, flags, 0u, air, air_len);
    bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lid)
        ? dc->sv->submit_cpso(dc->sh, &cp, lid, NULL, 0u) : (bs_cpso_id){ 0ull };
    dc->sv->flush_compiles(dc->sh);
    int ok = BS_LIB_ID_IS_VALID(lid) && BS_CPSO_ID_IS_VALID(cpso) &&
             (dc->sv->is_lib_ready(dc->sh, lid) == 1) &&
             (dc->sv->is_cpso_ready(dc->sh, cpso) == 1) &&
             (dc->sv->cpso_max_threads(dc->sh, cpso) > 0u);
    if (!ok) {
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
        if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
        return 0;
    }

    bs_core_texture_desc_t td = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 4u | (3u << 8) | (4u << 16) };
    diff_gpu_buf_t abb;
    bs_mem_zero(NULL, &abb, sizeof(abb));
    bs_tex_id tex = { 0ull };
    int has_ab = 0;
    if (is_argbuf_3d) {
        tex    = dc->mv->create_tex(dc->res, &td);
        has_ab = diff_buf_create(dc, 64u, &abb);
        if (!BS_TEX_ID_IS_VALID(tex) || !has_ab) ok = 0;
        if (ok) {
            bs_core_cmd_argbuf_entry_t ents[3] = {
                { BS_CORE_ARGBUF_TEXTURE, 0u,  tex.raw,       0ull, 1u, 1u },
                { BS_CORE_ARGBUF_BUFFER,  8u,  out_b->id.raw, 0ull, 1u, 1u },
                { BS_CORE_ARGBUF_TEXTURE, 16u, tex.raw,       0ull, 1u, 1u },
            };
            dc->cv->write_argbuf(dc->cmd, abb.id, 1u, 1u, ents, 3u);
        }
    }

    if (ok) {
        bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
        dc->cv->enc_begin(enc);
        if (is_argbuf_3d) {
            diff_enc_bind_buf(dc, enc, 4u, abb.id, 0u);
        } else if (in_b != NULL) {
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), in_b->id, 0u);
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), out_b->id, 0u);
        } else {
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), out_b->id, 0u);
        }
        diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, tpg_x, tpg_y, tpg_z);
        dc->cv->enc_end(enc);
        diff_commit_wait(dc, enc, frame_n);
        dc->cv->enc_destroy(enc);
    }

    if (has_ab) diff_buf_destroy(dc, &abb);
    if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, frame_n + 2ull);
    dc->sv->destroy_cpso(dc->sh, cpso, frame_n + 2ull);
    dc->sv->destroy_lib(dc->sh, lid, frame_n + 2ull);
    return ok;
}

typedef struct diff_case_spec {
    const char *name;
    void      (*build_spv)(spv_buf_t *);
    uint32_t    tpg_x, tpg_y, tpg_z;
    uint32_t    out_floats;
    int         is_argbuf_3d;
    int         has_in_buf;
    float       tol;
} diff_case_spec_t;

static const diff_case_spec_t kDiffCases[] = {
    { "O0_VS_O2_ALIASED_3D_FENCE",       build_spv_aliased_3d_fence,       4u, 4u, 4u, 256u, 1, 0, 1e-4f },
    { "O0_VS_O2_LOCAL_STRUCT_SROA_LOOP", build_spv_local_sroa_loop,       64u, 1u, 1u, 256u, 0, 0, 1e-4f },
    { "O0_VS_O2_MATH_POW_AND_CLAMP",     build_spv_math_pow_clamp,        64u, 1u, 1u, 256u, 0, 1, 1e-4f },
    { "O0_VS_O2_WORKGROUP_BARRIER_SHM",  build_spv_workgroup_barrier_shared, 64u, 1u, 1u, 64u, 0, 0, 1e-5f },
};

static int run_builtin_diff_suite(diff_core_t *dc,
                                  p_vk_kit_spirv_ctx_t *d0, p_vk_kit_spirv_ctx_t *d2) {
    const uint32_t kCap = 256u * 1024u;
    uint8_t *bundle = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    uint8_t *air0   = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    uint8_t *air2   = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    if (!bundle || !air0 || !air2) {
        bs_mem_host_free(NULL, bundle); bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air2);
        return 1;
    }

    int fails = 0;
    uint64_t frame_n = 10ull;
    const uint32_t ncases = (uint32_t)(sizeof(kDiffCases) / sizeof(kDiffCases[0]));
    for (uint32_t ci = 0u; ci < ncases; ci++) {
        const diff_case_spec_t *sc = &kDiffCases[ci];
        spv_buf_t cs;
        sc->build_spv(&cs);

        p_vk_kit_spirv_bind_entry_t bm[3] = {
            { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 0u, 1u, 0u },
            { 0u, 0u, P_VK_BIND_FLAG_ARGBUF, 0u, 1u, 1u, 1u },
            { 0u, 1u, P_VK_BIND_FLAG_ARGBUF, 0u, 2u, 1u, 2u },
        };
        p_vk_kit_spirv_stage_req_t req;
        bs_mem_zero(NULL, &req, sizeof(req));
        req.words = cs.w; req.word_count = cs.n; req.stage = BS_SMELTER_STAGE_CS;
        if (sc->is_argbuf_3d) { req.argbuf_set_mask = 1u; req.bind_map = bm; req.bind_map_count = 3u; }

        uint32_t blen = 0u;
        p_vk_kit_spirv_bundle_replay_res_t r0, r2;
        bs_mem_zero(NULL, &r0, sizeof(r0)); bs_mem_zero(NULL, &r2, sizeof(r2));
        int ok = (p_vk_kit_spirv_bundle_pack_stage(NULL, &req, bundle, kCap, &blen) == BS_SMELTER_OK && blen > 0u) &&
                 (p_vk_kit_spirv_bundle_replay(d0, bundle, blen, air0, kCap, NULL, 0u, &r0) == BS_SMELTER_OK &&
                  r0.compile_rc == BS_SMELTER_OK && r0.air0_len > 0u) &&
                 (p_vk_kit_spirv_bundle_replay(d2, bundle, blen, air2, kCap, NULL, 0u, &r2) == BS_SMELTER_OK &&
                  r2.compile_rc == BS_SMELTER_OK && r2.air0_len > 0u);

        diff_gpu_buf_t in_b, o0_b, o2_b;
        bs_mem_zero(NULL, &in_b, sizeof(in_b));
        bs_mem_zero(NULL, &o0_b, sizeof(o0_b));
        bs_mem_zero(NULL, &o2_b, sizeof(o2_b));
        uint32_t out_bytes = sc->out_floats * (uint32_t)sizeof(float);
        int has_in = 0, has_o0 = 0, has_o2 = 0;
        if (ok) {
            if (sc->has_in_buf) {
                has_in = diff_buf_create(dc, 256u, &in_b);
                if (has_in) {
                    float *inp = (float *)in_b.cpu;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        if (i == 0u)      inp[i] = -0.0f;
                        else if (i == 1u) inp[i] = 0.0f;
                        else if (i == 2u) inp[i] = -2.0f;
                        else              inp[i] = ((float)i - 16.0f) * 0.25f;
                    }
                }
            }
            has_o0 = diff_buf_create(dc, out_bytes, &o0_b);
            has_o2 = diff_buf_create(dc, out_bytes, &o2_b);
            ok = (!sc->has_in_buf || has_in) && has_o0 && has_o2;
        }
        if (ok) {
            bs_mem_zero(NULL, o0_b.cpu, out_bytes);
            bs_mem_zero(NULL, o2_b.cpu, out_bytes);
            uint32_t disc = sc->is_argbuf_3d ? 0u : 1u;
            ok = run_cs_variant_gpu(dc, air0, r0.air0_len, disc,
                                    sc->tpg_x, sc->tpg_y, sc->tpg_z, sc->is_argbuf_3d,
                                    sc->has_in_buf ? &in_b : NULL, &o0_b, ++frame_n) &&
                 run_cs_variant_gpu(dc, air2, r2.air0_len, disc,
                                    sc->tpg_x, sc->tpg_y, sc->tpg_z, sc->is_argbuf_3d,
                                    sc->has_in_buf ? &in_b : NULL, &o2_b, ++frame_n);
        }

        uint32_t mismatches = sc->out_floats, nan_cnt = 0u, nonzero_cnt = 0u;
        float max_diff = 0.0f, first_o0 = 0.0f, first_o2 = 0.0f;
        if (ok) {
            float v0[256], v2[256];
            bs_mem_zero(NULL, v0, sizeof(v0)); bs_mem_zero(NULL, v2, sizeof(v2));
            if (diff_buf_read(dc, &o0_b, 0u, v0, out_bytes) &&
                diff_buf_read(dc, &o2_b, 0u, v2, out_bytes)) {
                mismatches = 0u;
                for (uint32_t i = 0u; i < sc->out_floats; i++) {
                    if (isnan(v0[i]) || isnan(v2[i]) || isinf(v0[i]) || isinf(v2[i])) {
                        nan_cnt++; mismatches++; continue;
                    }
                    if (v0[i] != 0.0f || v2[i] != 0.0f) nonzero_cnt++;
                    float d = fabsf(v0[i] - v2[i]);
                    if (d > max_diff) max_diff = d;
                    if (d > sc->tol) {
                        if (mismatches == 0u) { first_o0 = v0[i]; first_o2 = v2[i]; }
                        mismatches++;
                    }
                }
                ok = (mismatches == 0u && nan_cnt == 0u && nonzero_cnt > 0u);
            } else ok = 0;
        }

        if (ok) {
            printf("[PASS] %s: %u/%u floats O0==O2 (max_diff=%.2e o0=%uB o2=%uB)\n",
                   sc->name, sc->out_floats, sc->out_floats, max_diff, r0.air0_len, r2.air0_len);
        } else {
            fprintf(stderr, "[FAIL] %s: mis=%u/%u nan=%u nz=%u max_diff=%.4g (o0=%.4g o2=%.4g) r0=%d r2=%d\n",
                    sc->name, mismatches, sc->out_floats, nan_cnt, nonzero_cnt,
                    max_diff, first_o0, first_o2, r0.compile_rc, r2.compile_rc);
            fails++;
        }

        if (has_in) diff_buf_destroy(dc, &in_b);
        if (has_o0) diff_buf_destroy(dc, &o0_b);
        if (has_o2) diff_buf_destroy(dc, &o2_b);
    }

    bs_mem_host_free(NULL, bundle); bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air2);
    if (!diff_check_zero_compile_fails(dc, "BS_CORE_ZERO_COMPILE_FAILURES")) {
        fails++;
    } else {
        printf("[PASS] BS_CORE_ZERO_COMPILE_FAILURES: Metal4 lib/pso/mpso/cpso fails=0 drops=0\n");
    }
    return fails;
}

/* Negative reproducer: prove Metal compile rejection actually trips our failure condition! */
static int run_negative_metal_reject_guard(void) {
    diff_core_t neg;
    if (!diff_core_init(&neg, NULL)) {
        fprintf(stderr, "[FAIL] NEG_METAL_REJECT_GUARD: bs_core_create failed\n");
        return 1;
    }
    const uint8_t bad_air[32] = { 'M', 'T', 'L', 'B', 0xFFu, 0xFFu, 0x00u, 0x00u };
    bs_core_compute_pso_desc_t cp;
    bs_mem_zero(NULL, &cp, sizeof(cp));
    snprintf(cp.cs_entry, sizeof(cp.cs_entry), "%s", "cs_vk");
    bs_lib_id  lid  = neg.sv->submit_lib(neg.sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, bad_air, (uint32_t)sizeof(bad_air));
    bs_cpso_id cpso = neg.sv->submit_cpso(neg.sh, &cp, lid, NULL, 0u);
    neg.sv->flush_compiles(neg.sh);

    int lib_rdy  = neg.sv->is_lib_ready(neg.sh, lid);
    int cpso_rdy = neg.sv->is_cpso_ready(neg.sh, cpso);
    bs_core_shader_build_stats_t st;
    bs_mem_zero(NULL, &st, sizeof(st));
    neg.sv->get_build_stats(neg.sh, &st);
    diff_core_destroy(&neg);

    if (lib_rdy == 0 && cpso_rdy == 0 && st.lib_compile_failed >= 1ull && st.cpso_compile_failed >= 1ull) {
        printf("[PASS] NEG_METAL_REJECT_GUARD: corrupt AIR caught (lib_rdy=0 cpso_rdy=0 lib_fail=%llu cpso_fail=%llu)\n",
               (unsigned long long)st.lib_compile_failed, (unsigned long long)st.cpso_compile_failed);
        return 0;
    }
    fprintf(stderr, "[FAIL] NEG_METAL_REJECT_GUARD: corrupt AIR slipped past check (lib_rdy=%d cpso_rdy=%d lib_fail=%llu cpso_fail=%llu)\n",
            lib_rdy, cpso_rdy, (unsigned long long)st.lib_compile_failed, (unsigned long long)st.cpso_compile_failed);
    return 1;
}

/* ============================================================================
 * CLI Corpus Differential Replay Runner (O0 vs O2 on captured .dairreq files)
 * ============================================================================ */

static int verify_metal_air_load(diff_core_t *dc,
                                 const uint8_t *air, uint32_t air_len,
                                 uint32_t kind, uint32_t stage) {
    if (!air || air_len == 0u) return 0;
    bs_core_shader_build_stats_t s0, s1;
    bs_mem_zero(NULL, &s0, sizeof(s0)); bs_mem_zero(NULL, &s1, sizeof(s1));
    dc->sv->get_build_stats(dc->sh, &s0);
    int check_cpso = (kind == P_VK_KIT_SPIRV_BUNDLE_KIND_STAGE && stage == BS_SMELTER_STAGE_CS) ? 1 : 0;
    bs_lib_id  lid  = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air, air_len);
    bs_cpso_id cpso = { 0ull };
    int ok = BS_LIB_ID_IS_VALID(lid);
    if (ok && check_cpso) {
        bs_core_compute_pso_desc_t cp;
        bs_mem_zero(NULL, &cp, sizeof(cp));
        snprintf(cp.cs_entry, sizeof(cp.cs_entry), "%s", "cs_vk");
        cpso = dc->sv->submit_cpso(dc->sh, &cp, lid, NULL, 0u);
        ok = BS_CPSO_ID_IS_VALID(cpso);
    }
    dc->sv->flush_compiles(dc->sh);
    if (ok) {
        ok = (dc->sv->is_lib_ready(dc->sh, lid) == 1);
        if (ok && check_cpso) {
            ok = (dc->sv->is_cpso_ready(dc->sh, cpso) == 1) &&
                 (dc->sv->cpso_max_threads(dc->sh, cpso) > 0u);
        }
    }
    dc->sv->get_build_stats(dc->sh, &s1);
    if (s1.lib_compile_failed != s0.lib_compile_failed ||
        s1.cpso_compile_failed != s0.cpso_compile_failed) {
        ok = 0;
    }
    if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 0ull);
    if (BS_LIB_ID_IS_VALID(lid))   dc->sv->destroy_lib(dc->sh, lid, 0ull);
    return ok;
}

typedef struct corpus_stats {
    uint32_t total;
    uint32_t passed;
    uint32_t failed;
    uint64_t o0_bytes;
    uint64_t o2_bytes;
} corpus_stats_t;

static void replay_one_dairreq(diff_core_t *dc,
                               p_vk_kit_spirv_ctx_t *d0, p_vk_kit_spirv_ctx_t *d2,
                               const char *path, corpus_stats_t *st) {
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(f); return; }

    const uint32_t kAirCap = 2u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)sz, 16u);
    uint8_t *a0  = (uint8_t *)bs_mem_host_alloc(NULL, kAirCap, 16u);
    uint8_t *a1  = (uint8_t *)bs_mem_host_alloc(NULL, kAirCap, 16u);
    uint8_t *b0  = (uint8_t *)bs_mem_host_alloc(NULL, kAirCap, 16u);
    uint8_t *b1  = (uint8_t *)bs_mem_host_alloc(NULL, kAirCap, 16u);
    int rd_ok = (buf && a0 && a1 && b0 && b1 && fread(buf, 1u, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    if (!rd_ok) {
        bs_mem_host_free(NULL, buf); bs_mem_host_free(NULL, a0); bs_mem_host_free(NULL, a1);
        bs_mem_host_free(NULL, b0);  bs_mem_host_free(NULL, b1);
        return;
    }

    st->total++;
    p_vk_kit_spirv_bundle_replay_res_t r0, r2;
    bs_mem_zero(NULL, &r0, sizeof(r0)); bs_mem_zero(NULL, &r2, sizeof(r2));
    int rc0 = p_vk_kit_spirv_bundle_replay(d0, buf, (uint32_t)sz, a0, kAirCap, a1, kAirCap, &r0);
    int rc2 = p_vk_kit_spirv_bundle_replay(d2, buf, (uint32_t)sz, b0, kAirCap, b1, kAirCap, &r2);

    int ok0 = (rc0 == BS_SMELTER_OK && r0.compile_rc == BS_SMELTER_OK && r0.air0_len > 0u);
    int ok2 = (rc2 == BS_SMELTER_OK && r2.compile_rc == BS_SMELTER_OK && r2.air0_len > 0u);
    int mtl0 = ok0 && verify_metal_air_load(dc, a0, r0.air0_len, r0.kind, r0.primary_stage);
    int mtl2 = ok2 && verify_metal_air_load(dc, b0, r2.air0_len, r2.kind, r2.primary_stage);
    if (mtl0 && r0.air1_len > 0u) mtl0 = verify_metal_air_load(dc, a1, r0.air1_len, r0.kind, BS_SMELTER_STAGE_FS);
    if (mtl2 && r2.air1_len > 0u) mtl2 = verify_metal_air_load(dc, b1, r2.air1_len, r2.kind, BS_SMELTER_STAGE_FS);

    if (ok0 && ok2 && mtl0 && mtl2) {
        st->passed++;
        st->o0_bytes += (uint64_t)r0.air0_len + (uint64_t)r0.air1_len;
        st->o2_bytes += (uint64_t)r2.air0_len + (uint64_t)r2.air1_len;
    } else {
        st->failed++;
        fprintf(stderr, "[DIVERGE] %s: kind=%u st=%u O0(rc=%d/%d len=%u/%u mtl=%d) O2(rc=%d/%d len=%u/%u mtl=%d)\n",
                path, r0.kind ? r0.kind : r2.kind, r0.primary_stage ? r0.primary_stage : r2.primary_stage,
                rc0, r0.compile_rc, r0.air0_len, r0.air1_len, mtl0,
                rc2, r2.compile_rc, r2.air0_len, r2.air1_len, mtl2);
    }

    bs_mem_host_free(NULL, buf); bs_mem_host_free(NULL, a0); bs_mem_host_free(NULL, a1);
    bs_mem_host_free(NULL, b0);  bs_mem_host_free(NULL, b1);
}

static int run_corpus_diff(diff_core_t *dc,
                           p_vk_kit_spirv_ctx_t *d0, p_vk_kit_spirv_ctx_t *d2, const char *target) {
    struct stat sb;
    if (stat(target, &sb) != 0) {
        fprintf(stderr, "test_smelter_opt_diff_gpu: cannot stat '%s'\n", target);
        return 1;
    }
    corpus_stats_t st;
    bs_mem_zero(NULL, &st, sizeof(st));
    if (S_ISDIR(sb.st_mode)) {
        DIR *dir = opendir(target);
        if (!dir) { fprintf(stderr, "test_smelter_opt_diff_gpu: cannot open dir '%s'\n", target); return 1; }
        struct dirent *de;
        while ((de = readdir(dir)) != NULL) {
            size_t nl = strlen(de->d_name);
            if (nl < 9u || strcmp(de->d_name + nl - 8u, ".dairreq") != 0) continue;
            char fpath[512];
            snprintf(fpath, sizeof(fpath), "%s/%s", target, de->d_name);
            replay_one_dairreq(dc, d0, d2, fpath, &st);
        }
        closedir(dir);
    } else {
        replay_one_dairreq(dc, d0, d2, target, &st);
    }
    double pct = (st.o0_bytes > 0ull) ? (100.0 * (double)st.o2_bytes / (double)st.o0_bytes) : 100.0;
    printf("CORPUS_O0_VS_O2: total=%u passed=%u failed=%u O0=%lluB O2=%lluB (%.1f%%)\n",
           st.total, st.passed, st.failed,
           (unsigned long long)st.o0_bytes, (unsigned long long)st.o2_bytes, pct);
    return (st.failed == 0u && st.total > 0u) ? 0 : 1;
}

static int run_p6f3a_spv_asm_regress(p_vk_kit_spirv_ctx_t *kit) {
    uint8_t *air = (uint8_t *)bs_mem_host_alloc(NULL, 131072u, 16u);
    if (!air) return 1;
    char aval[512];
    const int have_aval = diff_find_air_validate(aval, sizeof(aval));
    int fails = 0;

    /* P6F-3A.1: 64-bit float pull-vertex (mtl_format=68 R64_SFLOAT) -> f16 output */
    static constexpr uint32_t kVs64[] = {
        0x07230203u, 0x00010000u, 0u, 32u, 0u,
        (2u<<16)|17u, 1u, (2u<<16)|17u, 10u, (2u<<16)|17u, 4433u, (3u<<16)|14u, 0u, 1u,
        (8u<<16)|15u, 0u, 4u, 0x6E69616Du, 0u, 10u, 11u, 12u,
        (4u<<16)|71u, 10u, 30u, 0u, (4u<<16)|71u, 11u, 30u, 0u, (4u<<16)|71u, 12u, 11u, 0u,
        (2u<<16)|19u, 2u, (3u<<16)|33u, 3u, 2u, (3u<<16)|22u, 5u, 64u, (3u<<16)|22u, 6u, 16u, (3u<<16)|22u, 7u, 32u,
        (4u<<16)|23u, 8u, 7u, 4u, (4u<<16)|32u, 13u, 1u, 5u, (4u<<16)|32u, 14u, 3u, 6u, (4u<<16)|32u, 15u, 3u, 8u,
        (3u<<16)|46u, 8u, 16u, (4u<<16)|59u, 13u, 10u, 1u, (4u<<16)|59u, 14u, 11u, 3u, (4u<<16)|59u, 15u, 12u, 3u,
        (5u<<16)|54u, 2u, 4u, 0u, 3u, (2u<<16)|248u, 20u,
        (4u<<16)|61u, 5u, 21u, 10u, (4u<<16)|115u, 6u, 22u, 21u, (3u<<16)|62u, 11u, 22u, (3u<<16)|62u, 12u, 16u,
        (1u<<16)|253u, (1u<<16)|56u,
    };
    p_vk_kit_spirv_pull_vtx_t pv64 = {0};
    pv64.bind_count = 1u; pv64.binds[0].stride = 8u; pv64.binds[0].step_function = 1u;
    pv64.attr_count = 1u; pv64.attrs[0].location = 0u; pv64.attrs[0].binding = 0u; pv64.attrs[0].mtl_format = 68u;
    p_vk_kit_spirv_stage_req_t r64 = {0};
    r64.words = kVs64; r64.word_count = (uint32_t)(sizeof(kVs64) / 4u);
    r64.stage = BS_SMELTER_STAGE_VS; r64.pull_vtx = &pv64;
    bs_smelter_artifact_t art = {0};
    if (p_vk_kit_spirv_compile_stage(kit, &r64, air, 131072u, &art) != BS_SMELTER_OK || art.byte_len <= 64u ||
        (have_aval && !diff_air_validate(aval, air, art.byte_len))) {
        fprintf(stderr, "[FAIL] P6F3A_1_PULL_VTX_F64\n"); fails++;
    } else printf("[PASS] P6F3A_1_PULL_VTX_F64\n");

    /* P6F-3A.2: Non-Dref OpTypeImage(..., Depth=1) emits air.sample_texture_2d, not air.sample_depth_2d */
    static constexpr uint32_t kCsDepthProp[] = {
        0x07230203u, 0x00010000u, 0u, 40u, 0u,
        (2u<<16)|17u, 1u, (3u<<16)|14u, 0u, 1u, (5u<<16)|15u, 5u, 4u, 0x6E69616Du, 0u,
        (6u<<16)|16u, 4u, 17u, 1u, 1u, 1u,
        (4u<<16)|71u, 20u, 34u, 0u, (4u<<16)|71u, 20u, 33u, 0u,
        (4u<<16)|71u, 21u, 34u, 0u, (4u<<16)|71u, 21u, 33u, 1u,
        (3u<<16)|71u, 14u, 2u, (5u<<16)|72u, 14u, 0u, 35u, 0u,
        (2u<<16)|19u, 2u, (3u<<16)|33u, 3u, 2u, (3u<<16)|22u, 5u, 32u,
        (4u<<16)|23u, 6u, 5u, 2u, (4u<<16)|23u, 7u, 5u, 4u, (4u<<16)|21u, 8u, 32u, 1u,
        (9u<<16)|25u, 10u, 5u, 1u, 1u, 0u, 0u, 1u, 0u, (3u<<16)|27u, 11u, 10u, (4u<<16)|32u, 12u, 0u, 11u,
        (3u<<16)|30u, 14u, 7u, (4u<<16)|32u, 15u, 12u, 14u, (4u<<16)|32u, 16u, 12u, 7u,
        (4u<<16)|43u, 5u, 17u, 0u, (5u<<16)|44u, 6u, 18u, 17u, 17u, (4u<<16)|43u, 8u, 19u, 0u,
        (4u<<16)|59u, 12u, 20u, 0u, (4u<<16)|59u, 15u, 21u, 12u,
        (5u<<16)|54u, 2u, 4u, 0u, 3u, (2u<<16)|248u, 22u, (4u<<16)|61u, 11u, 23u, 20u,
        (7u<<16)|88u, 7u, 24u, 23u, 18u, 2u, 17u, (5u<<16)|65u, 16u, 25u, 21u, 19u, (3u<<16)|62u, 25u, 24u,
        (1u<<16)|253u, (1u<<16)|56u,
    };
    p_vk_kit_spirv_stage_req_t rd = {0};
    rd.words = kCsDepthProp; rd.word_count = (uint32_t)(sizeof(kCsDepthProp) / 4u); rd.stage = BS_SMELTER_STAGE_CS;
    bs_mem_zero(NULL, &art, sizeof(art));
    int rcd = p_vk_kit_spirv_compile_stage(kit, &rd, air, 131072u, &art);
    int has_t2 = (bs_mem_find(air, art.byte_len, "air.sample_texture_2d.", 22u) != NULL);
    int has_d2 = (bs_mem_find(air, art.byte_len, "air.sample_depth_2d.", 20u) != NULL);
    if (rcd != BS_SMELTER_OK || !has_t2 || has_d2 || (have_aval && !diff_air_validate(aval, air, art.byte_len))) {
        fprintf(stderr, "[FAIL] P6F3A_2_NON_DREF_DEPTH_PROP rc=%d t2=%d d2=%d\n", rcd, has_t2, has_d2); fails++;
    } else printf("[PASS] P6F3A_2_NON_DREF_DEPTH_PROP\n");

    /* P6F-3A.3: EarlyFragmentTests + FragDepth store strips [[depth]] output (EARLY_Z set, DEPTH_OUT clear) */
    static constexpr uint32_t kFsEarly[] = {
        0x07230203u, 0x00010000u, 0u, 24u, 0u,
        (2u<<16)|17u, 1u, (3u<<16)|14u, 0u, 1u, (7u<<16)|15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u,
        (3u<<16)|16u, 4u, 7u, (3u<<16)|16u, 4u, 9u, (3u<<16)|16u, 4u, 12u,
        (4u<<16)|71u, 10u, 30u, 0u, (4u<<16)|71u, 11u, 11u, 22u,
        (2u<<16)|19u, 2u, (3u<<16)|33u, 3u, 2u, (3u<<16)|22u, 5u, 32u, (4u<<16)|23u, 6u, 5u, 4u,
        (4u<<16)|32u, 7u, 3u, 6u, (4u<<16)|32u, 8u, 3u, 5u,
        (4u<<16)|43u, 5u, 9u, 0x3F000000u, (7u<<16)|44u, 6u, 12u, 9u, 9u, 9u, 9u,
        (4u<<16)|59u, 7u, 10u, 3u, (4u<<16)|59u, 8u, 11u, 3u,
        (5u<<16)|54u, 2u, 4u, 0u, 3u, (2u<<16)|248u, 15u, (3u<<16)|62u, 11u, 9u, (3u<<16)|62u, 10u, 12u,
        (1u<<16)|253u, (1u<<16)|56u,
    };
    p_vk_kit_spirv_stage_req_t ref = {0};
    ref.words = kFsEarly; ref.word_count = (uint32_t)(sizeof(kFsEarly) / 4u); ref.stage = BS_SMELTER_STAGE_FS;
    bs_mem_zero(NULL, &art, sizeof(art));
    int rcef = p_vk_kit_spirv_compile_stage(kit, &ref, air, 131072u, &art);
    if (rcef != BS_SMELTER_OK || art.fs_tbdr_flags != BS_SMELTER_FS_FLAG_EARLY_Z ||
        (have_aval && !diff_air_validate(aval, air, art.byte_len))) {
        fprintf(stderr, "[FAIL] P6F3A_3_EARLY_FRAG_DEPTH rc=%d flags=0x%x\n", rcef, art.fs_tbdr_flags); fails++;
    } else printf("[PASS] P6F3A_3_EARLY_FRAG_DEPTH\n");

    /* P6F-3A.4: Multi-entry stage-filtered reflection (TCS OutputVertices=4 vs GS OutputVertices=6) */
    static constexpr uint32_t kMultiEp[] = {
        0x07230203u, 0x00010000u, 0u, 16u, 0u,
        (5u<<16)|15u, 1u, 4u, 0x6E69616Du, 0u, (5u<<16)|15u, 3u, 5u, 0x6E69616Du, 0u,
        (3u<<16)|16u, 5u, 22u, (3u<<16)|16u, 5u, 29u, (4u<<16)|16u, 5u, 26u, 6u,
        (4u<<16)|16u, 4u, 26u, 4u, (3u<<16)|16u, 4u, 24u,
    };
    uint32_t ov_tcs = p_vk_kit_spirv_spv_get_tess_output_vertices(kMultiEp, (uint32_t)(sizeof(kMultiEp) / 4u));
    uint32_t gs_iv = 0u, gs_ot = 9u;
    p_vk_kit_spirv_spv_get_gs_meta(kMultiEp, (uint32_t)(sizeof(kMultiEp) / 4u), &gs_iv, &gs_ot);
    if (ov_tcs != 4u || gs_iv != 3u || gs_ot != 0u) {
        fprintf(stderr, "[FAIL] P6F3A_4_MULTI_ENTRY_REFLECT ov=%u iv=%u ot=%u\n", ov_tcs, gs_iv, gs_ot); fails++;
    } else printf("[PASS] P6F3A_4_MULTI_ENTRY_REFLECT\n");

    /* P6F-3A.5: Deferred hw_spec_const OpSpecConstantOp FConvert f32->f64 -> ConvertFToS i32 */
    static constexpr uint32_t kCsSc64[] = {
        0x07230203u, 0x00010000u, 0u, 32u, 0u,
        (2u<<16)|17u, 1u, (2u<<16)|17u, 10u, (3u<<16)|14u, 0u, 1u,
        (5u<<16)|15u, 5u, 4u, 0x6E69616Du, 0u, (6u<<16)|16u, 4u, 17u, 1u, 1u, 1u,
        (4u<<16)|71u, 10u, 1u, 0u, (3u<<16)|71u, 14u, 2u, (5u<<16)|72u, 14u, 0u, 35u, 0u,
        (4u<<16)|71u, 17u, 34u, 0u, (4u<<16)|71u, 17u, 33u, 0u,
        (2u<<16)|19u, 2u, (3u<<16)|33u, 3u, 2u, (3u<<16)|22u, 5u, 32u, (3u<<16)|22u, 6u, 64u, (4u<<16)|21u, 7u, 32u, 1u,
        (4u<<16)|43u, 7u, 9u, 0u, (4u<<16)|50u, 5u, 10u, 0x40400000u,
        (5u<<16)|52u, 6u, 11u, 115u, 10u, (5u<<16)|52u, 7u, 12u, 110u, 11u,
        (3u<<16)|30u, 14u, 7u, (4u<<16)|32u, 15u, 12u, 14u, (4u<<16)|32u, 16u, 12u, 7u,
        (4u<<16)|59u, 15u, 17u, 12u, (5u<<16)|54u, 2u, 4u, 0u, 3u, (2u<<16)|248u, 20u,
        (5u<<16)|65u, 16u, 21u, 17u, 9u, (3u<<16)|62u, 21u, 12u, (1u<<16)|253u, (1u<<16)|56u,
    };
    p_vk_kit_spirv_stage_req_t rsc = {0};
    rsc.words = kCsSc64; rsc.word_count = (uint32_t)(sizeof(kCsSc64) / 4u);
    rsc.stage = BS_SMELTER_STAGE_CS; rsc.hw_spec_const_mode = 1u;
    bs_mem_zero(NULL, &art, sizeof(art));
    int rcsc = p_vk_kit_spirv_compile_stage(kit, &rsc, air, 131072u, &art);
    if (rcsc != BS_SMELTER_OK || art.byte_len <= 64u || (have_aval && !diff_air_validate(aval, air, art.byte_len))) {
        fprintf(stderr, "[FAIL] P6F3A_5_DEFERRED_SPEC_F64 rc=%d\n", rcsc); fails++;
    } else printf("[PASS] P6F3A_5_DEFERRED_SPEC_F64\n");

    bs_mem_host_free(NULL, air);
    return fails;
}

static int run_p6f3b_regress(diff_core_t *dc, p_vk_kit_spirv_ctx_t *kit0, p_vk_kit_spirv_ctx_t *kit2) {
    uint8_t *air = (uint8_t *)bs_mem_host_alloc(NULL, 131072u, 16u);
    if (!air) return 1;
    char aval[512];
    const int have_aval = diff_find_air_validate(aval, sizeof(aval));
    int fails = 0;

    /* P6F-3B.1: native air.ldexp.f32, precise air.tanh.f32 / air.atan2.f32, non-poison bitfieldExtract */
    static constexpr uint32_t kCsPreciseMath[175] = {
        0x07230203u, 0x00010600u, 0x00070000u, 0x0000001fu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
        0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000002u, 0x6e69616du,
        0x00000000u, 0x00000003u, 0x00060010u, 0x00000002u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030047u, 0x00000004u,
        0x00000002u, 0x00050048u, 0x00000004u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u,
        0x00040047u, 0x00000003u, 0x00000021u, 0x00000000u, 0x00020013u, 0x00000005u, 0x00030021u, 0x00000006u, 0x00000005u, 0x00030016u,
        0x00000007u, 0x00000020u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000001u, 0x00040015u, 0x00000009u, 0x00000020u, 0x00000000u,
        0x00040017u, 0x0000000au, 0x00000007u, 0x00000004u, 0x0003001eu, 0x00000004u, 0x0000000au, 0x00040020u, 0x0000000bu, 0x0000000cu,
        0x00000004u, 0x00040020u, 0x0000000cu, 0x0000000cu, 0x0000000au, 0x0004003bu, 0x0000000bu, 0x00000003u, 0x0000000cu, 0x0004002bu,
        0x00000008u, 0x0000000du, 0x00000000u, 0x0004002bu, 0x00000008u, 0x0000000eu, 0xffffffffu, 0x0004002bu, 0x00000008u, 0x0000000fu,
        0x00000001u, 0x0004002bu, 0x00000008u, 0x00000010u, 0x00000080u, 0x0004002bu, 0x00000007u, 0x00000011u, 0x42c80000u, 0x0004002bu,
        0x00000007u, 0x00000012u, 0xbf800000u, 0x0004002bu, 0x00000009u, 0x00000013u, 0x77777777u, 0x00050036u, 0x00000005u, 0x00000002u,
        0x00000000u, 0x00000006u, 0x000200f8u, 0x00000014u, 0x00050041u, 0x0000000cu, 0x00000015u, 0x00000003u, 0x0000000du, 0x0004003du,
        0x0000000au, 0x00000016u, 0x00000015u, 0x00050051u, 0x00000007u, 0x00000017u, 0x00000016u, 0x00000000u, 0x00050051u, 0x00000007u,
        0x00000018u, 0x00000016u, 0x00000001u, 0x0007000cu, 0x00000007u, 0x00000019u, 0x00000001u, 0x00000035u, 0x00000017u, 0x00000010u,
        0x0006000cu, 0x00000007u, 0x0000001au, 0x00000001u, 0x00000015u, 0x00000011u, 0x0007000cu, 0x00000007u, 0x0000001bu, 0x00000001u,
        0x00000019u, 0x00000018u, 0x00000012u, 0x000600cbu, 0x00000009u, 0x0000001cu, 0x00000013u, 0x0000000eu, 0x0000000fu, 0x00040070u,
        0x00000007u, 0x0000001du, 0x0000001cu, 0x00070050u, 0x0000000au, 0x0000001eu, 0x00000019u, 0x0000001au, 0x0000001bu, 0x0000001du,
        0x0003003eu, 0x00000015u, 0x0000001eu, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_stage_req_t rm = {0};
    rm.words = kCsPreciseMath; rm.word_count = (uint32_t)(sizeof(kCsPreciseMath) / 4u); rm.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rcm = p_vk_kit_spirv_compile_stage(kit2, &rm, air, 131072u, &art);
    int ok_m = (rcm == BS_SMELTER_OK) &&
               (bs_mem_find(air, art.byte_len, "air.ldexp.f32", 13u) != NULL) &&
               (bs_mem_find(air, art.byte_len, "air.tanh.f32", 12u) != NULL) &&
               (bs_mem_find(air, art.byte_len, "air.atan2.f32", 13u) != NULL) &&
               (bs_mem_find(air, art.byte_len, "air.fast_tanh.", 14u) == NULL) &&
               (bs_mem_find(air, art.byte_len, "air.fast_atan2.", 15u) == NULL) &&
               (bs_mem_find(air, art.byte_len, "air.fast_exp2.", 14u) == NULL);
    if (!ok_m || (have_aval && !diff_air_validate(aval, air, art.byte_len))) {
        fprintf(stderr, "[FAIL] P6F3B_1_PRECISE_MATH rc=%d\n", rcm); fails++;
    } else printf("[PASS] P6F3B_1_PRECISE_MATH\n");

    /* P6F-3B.2: AGX byte-alloca word-legalization with OpTerminateInvocation at both O0 and O2 */
    static constexpr uint32_t kFsAllocaDiscard[196] = {
        0x07230203u, 0x00010600u, 0x00070000u, 0x00000023u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0009000au, 0x5f565053u, 0x5f52484bu,
        0x6d726574u, 0x74616e69u, 0x6e695f65u, 0x61636f76u, 0x6e6f6974u, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu,
        0x00000004u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00030010u, 0x00000001u, 0x00000007u, 0x00040047u,
        0x00000002u, 0x0000001eu, 0x00000000u, 0x00030047u, 0x00000004u, 0x00000002u, 0x00050048u, 0x00000004u, 0x00000000u, 0x00000023u,
        0x00000000u, 0x00040047u, 0x00000003u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000003u, 0x00000021u, 0x00000000u, 0x00020013u,
        0x00000005u, 0x00030021u, 0x00000006u, 0x00000005u, 0x00040015u, 0x00000007u, 0x00000020u, 0x00000001u, 0x00040015u, 0x00000008u,
        0x00000020u, 0x00000000u, 0x00030016u, 0x00000009u, 0x00000020u, 0x00020014u, 0x0000000au, 0x00040017u, 0x0000000bu, 0x00000009u,
        0x00000004u, 0x0004002bu, 0x00000008u, 0x0000000cu, 0x00000004u, 0x0004001cu, 0x0000000du, 0x00000007u, 0x0000000cu, 0x00040020u,
        0x0000000eu, 0x00000007u, 0x0000000du, 0x00040020u, 0x0000000fu, 0x00000007u, 0x00000007u, 0x0003001eu, 0x00000004u, 0x00000007u,
        0x00040020u, 0x00000010u, 0x00000002u, 0x00000004u, 0x00040020u, 0x00000011u, 0x00000002u, 0x00000007u, 0x00040020u, 0x00000012u,
        0x00000003u, 0x0000000bu, 0x0004003bu, 0x00000010u, 0x00000003u, 0x00000002u, 0x0004003bu, 0x00000012u, 0x00000002u, 0x00000003u,
        0x0004002bu, 0x00000007u, 0x00000013u, 0x00000000u, 0x0004002bu, 0x00000007u, 0x00000014u, 0x00000001u, 0x0004002bu, 0x00000009u,
        0x00000015u, 0x00000000u, 0x0004002bu, 0x00000009u, 0x00000016u, 0x3f800000u, 0x0007002cu, 0x0000000bu, 0x00000017u, 0x00000016u,
        0x00000015u, 0x00000015u, 0x00000016u, 0x00050036u, 0x00000005u, 0x00000001u, 0x00000000u, 0x00000006u, 0x000200f8u, 0x00000018u,
        0x0004003bu, 0x0000000eu, 0x00000019u, 0x00000007u, 0x00050041u, 0x0000000fu, 0x0000001au, 0x00000019u, 0x00000013u, 0x0003003eu,
        0x0000001au, 0x00000014u, 0x00050041u, 0x00000011u, 0x0000001bu, 0x00000003u, 0x00000013u, 0x0004003du, 0x00000007u, 0x0000001cu,
        0x0000001bu, 0x00050041u, 0x0000000fu, 0x0000001du, 0x00000019u, 0x0000001cu, 0x0004003du, 0x00000007u, 0x0000001eu, 0x0000001du,
        0x000500aau, 0x0000000au, 0x0000001fu, 0x0000001eu, 0x00000014u, 0x000300f7u, 0x00000020u, 0x00000000u, 0x000400fau, 0x0000001fu,
        0x00000021u, 0x00000022u, 0x000200f8u, 0x00000021u, 0x0003003eu, 0x00000002u, 0x00000017u, 0x000200f9u, 0x00000020u, 0x000200f8u,
        0x00000022u, 0x00011140u, 0x000200f8u, 0x00000020u, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_stage_req_t ra = {0};
    ra.words = kFsAllocaDiscard; ra.word_count = (uint32_t)(sizeof(kFsAllocaDiscard) / 4u); ra.stage = BS_SMELTER_STAGE_FS;
    bs_mem_zero(NULL, &art, sizeof(art));
    int rca0 = p_vk_kit_spirv_compile_stage(kit0, &ra, air, 131072u, &art);
    int ok_a0 = (rca0 == BS_SMELTER_OK) && (!have_aval || diff_air_validate(aval, air, art.byte_len));
    bs_mem_zero(NULL, &art, sizeof(art));
    int rca2 = p_vk_kit_spirv_compile_stage(kit2, &ra, air, 131072u, &art);
    int ok_a2 = (rca2 == BS_SMELTER_OK) && ((art.fs_tbdr_flags & BS_SMELTER_FS_FLAG_DISCARD) != 0u) &&
                (!have_aval || diff_air_validate(aval, air, art.byte_len));
    if (!ok_a0 || !ok_a2) {
        fprintf(stderr, "[FAIL] P6F3B_2_AGX_ALLOCA_DISCARD rc0=%d rc2=%d\n", rca0, rca2); fails++;
    } else printf("[PASS] P6F3B_2_AGX_ALLOCA_DISCARD\n");

    /* P6F-3B.3: DeviceIndex + vkCmdDispatchBase (slot 30 spvDispatchBase + tptg) */
    static constexpr uint32_t kCsDevGroupBase[167] = {
        0x07230203u, 0x00010600u, 0x00070000u, 0x0000001au, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u, 0x00001155u, 0x0007000au,
        0x5f565053u, 0x5f52484bu, 0x69766564u, 0x675f6563u, 0x70756f72u, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0009000fu,
        0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00000004u, 0x00000005u, 0x00060010u, 0x00000001u,
        0x00000011u, 0x00000004u, 0x00000001u, 0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x00001156u, 0x00040047u, 0x00000003u,
        0x0000000bu, 0x0000001au, 0x00040047u, 0x00000004u, 0x0000000bu, 0x0000001cu, 0x00030047u, 0x00000006u, 0x00000002u, 0x00050048u,
        0x00000006u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u,
        0x00000021u, 0x00000000u, 0x00020013u, 0x00000007u, 0x00030021u, 0x00000008u, 0x00000007u, 0x00040015u, 0x00000009u, 0x00000020u,
        0x00000000u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000bu, 0x00000009u, 0x00000003u, 0x00040020u,
        0x0000000cu, 0x00000001u, 0x00000009u, 0x00040020u, 0x0000000du, 0x00000001u, 0x0000000bu, 0x0003001eu, 0x00000006u, 0x00000009u,
        0x00040020u, 0x0000000eu, 0x0000000cu, 0x00000006u, 0x00040020u, 0x0000000fu, 0x0000000cu, 0x00000009u, 0x0004003bu, 0x0000000cu,
        0x00000002u, 0x00000001u, 0x0004003bu, 0x0000000du, 0x00000003u, 0x00000001u, 0x0004003bu, 0x0000000du, 0x00000004u, 0x00000001u,
        0x0004003bu, 0x0000000eu, 0x00000005u, 0x0000000cu, 0x0004002bu, 0x0000000au, 0x00000010u, 0x00000000u, 0x00050036u, 0x00000007u,
        0x00000001u, 0x00000000u, 0x00000008u, 0x000200f8u, 0x00000011u, 0x0004003du, 0x00000009u, 0x00000012u, 0x00000002u, 0x0004003du,
        0x0000000bu, 0x00000013u, 0x00000003u, 0x0004003du, 0x0000000bu, 0x00000014u, 0x00000004u, 0x00050051u, 0x00000009u, 0x00000015u,
        0x00000013u, 0x00000000u, 0x00050051u, 0x00000009u, 0x00000016u, 0x00000014u, 0x00000000u, 0x00050080u, 0x00000009u, 0x00000017u,
        0x00000012u, 0x00000015u, 0x00050080u, 0x00000009u, 0x00000018u, 0x00000017u, 0x00000016u, 0x00050041u, 0x0000000fu, 0x00000019u,
        0x00000005u, 0x00000010u, 0x0003003eu, 0x00000019u, 0x00000018u, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_stage_req_t rdg = {0};
    rdg.words = kCsDevGroupBase; rdg.word_count = (uint32_t)(sizeof(kCsDevGroupBase) / 4u);
    rdg.stage = BS_SMELTER_STAGE_CS; rdg.dispatch_base = 1u;
    bs_mem_zero(NULL, &art, sizeof(art));
    int rcdg = p_vk_kit_spirv_compile_stage(kit2, &rdg, air, 131072u, &art);
    if (rcdg != BS_SMELTER_OK || art.byte_len <= 64u || (have_aval && !diff_air_validate(aval, air, art.byte_len))) {
        fprintf(stderr, "[FAIL] P6F3B_3_DEVICE_IDX_DISPATCH_BASE rc=%d\n", rcdg); fails++;
    } else printf("[PASS] P6F3B_3_DEVICE_IDX_DISPATCH_BASE\n");

    /* P6F-3B.4: Non-discard FS with 256-elem Private array copy across branch must not ICE AGX PSO compile */
    static constexpr uint32_t kFsNoDiscardLargeArr[201] = {
        0x07230203u, 0x00010000u, 0x00070000u, 0x00000027u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u,
        0x0007000fu, 0x00000004u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00000003u, 0x00030010u, 0x00000001u, 0x00000007u,
        0x00040047u, 0x00000002u, 0x0000000bu, 0x0000000fu, 0x00040047u, 0x00000003u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000004u,
        0x00030021u, 0x00000005u, 0x00000004u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
        0x00040015u, 0x00000008u, 0x00000020u, 0x00000001u, 0x00040015u, 0x00000009u, 0x00000020u, 0x00000000u, 0x00020014u, 0x0000000au,
        0x0004002bu, 0x00000009u, 0x0000000bu, 0x00000100u, 0x0004001cu, 0x0000000cu, 0x00000008u, 0x0000000bu, 0x00040020u, 0x0000000du,
        0x00000001u, 0x00000007u, 0x00040020u, 0x0000000eu, 0x00000003u, 0x00000007u, 0x00040020u, 0x0000000fu, 0x00000006u, 0x0000000cu,
        0x00040020u, 0x00000010u, 0x00000006u, 0x00000008u, 0x0004003bu, 0x0000000du, 0x00000002u, 0x00000001u, 0x0004003bu, 0x0000000eu,
        0x00000003u, 0x00000003u, 0x0004003bu, 0x0000000fu, 0x00000011u, 0x00000006u, 0x0004002bu, 0x00000008u, 0x00000012u, 0x00000000u,
        0x0004002bu, 0x00000008u, 0x00000013u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000014u, 0x00000000u, 0x0004002bu, 0x00000006u,
        0x00000015u, 0x3f800000u, 0x0003002eu, 0x0000000cu, 0x00000016u, 0x00050036u, 0x00000004u, 0x00000001u, 0x00000000u, 0x00000005u,
        0x000200f8u, 0x00000017u, 0x0004003du, 0x00000007u, 0x00000018u, 0x00000002u, 0x00050051u, 0x00000006u, 0x00000019u, 0x00000018u,
        0x00000000u, 0x0004006eu, 0x00000008u, 0x0000001au, 0x00000019u, 0x000500adu, 0x0000000au, 0x0000001bu, 0x0000001au, 0x00000012u,
        0x00050041u, 0x00000010u, 0x0000001cu, 0x00000011u, 0x0000001au, 0x0003003eu, 0x0000001cu, 0x00000013u, 0x000300f7u, 0x0000001du,
        0x00000000u, 0x000400fau, 0x0000001bu, 0x0000001eu, 0x0000001fu, 0x000200f8u, 0x0000001eu, 0x0004003du, 0x0000000cu, 0x00000020u,
        0x00000011u, 0x000200f9u, 0x0000001du, 0x000200f8u, 0x0000001fu, 0x00040053u, 0x0000000cu, 0x00000021u, 0x00000016u, 0x000200f9u,
        0x0000001du, 0x000200f8u, 0x0000001du, 0x000700f5u, 0x0000000cu, 0x00000022u, 0x00000020u, 0x0000001eu, 0x00000021u, 0x0000001fu,
        0x0003003eu, 0x00000011u, 0x00000016u, 0x0003003eu, 0x00000011u, 0x00000022u, 0x00050041u, 0x00000010u, 0x00000023u, 0x00000011u,
        0x0000001au, 0x0004003du, 0x00000008u, 0x00000024u, 0x00000023u, 0x0004006fu, 0x00000006u, 0x00000025u, 0x00000024u, 0x00070050u,
        0x00000007u, 0x00000026u, 0x00000025u, 0x00000014u, 0x00000014u, 0x00000015u, 0x0003003eu, 0x00000003u, 0x00000026u, 0x000100fdu,
        0x00010038u,
    };
    p_vk_kit_spirv_stage_req_t rla = {0};
    rla.words = kFsNoDiscardLargeArr; rla.word_count = (uint32_t)(sizeof(kFsNoDiscardLargeArr) / 4u);
    rla.stage = BS_SMELTER_STAGE_FS;
    bs_mem_zero(NULL, &art, sizeof(art));
    int rcla = p_vk_kit_spirv_compile_stage(kit2, &rla, air, 131072u, &art);
    int ok_la = (rcla == BS_SMELTER_OK) && ((art.fs_tbdr_flags & BS_SMELTER_FS_FLAG_DISCARD) == 0u) &&
                (!have_aval || diff_air_validate(aval, air, art.byte_len));
    if (ok_la) {
        char *ll_la = (char *)bs_mem_host_alloc(NULL, 131072u, 16u);
        if (ll_la && diff_air_opt_disasm(air, art.byte_len, ll_la, 131072u)) {
            if (strstr(ll_la, "alloca [1024 x i8]") == NULL) ok_la = 0;
        }
        bs_mem_host_free(NULL, ll_la);
    }
    if (ok_la) {
        uint8_t vs_air[16384];
        uint32_t vs_len = bs_smelter_get_util_air(BS_SMELTER_UTIL_NOOP_GFX, NULL, vs_air, (uint32_t)sizeof(vs_air));
        bs_lib_id vlib = vs_len ? dc->sv->submit_lib(dc->sh, 1u, 0u, vs_air, vs_len) : (bs_lib_id){ 0ull };
        bs_lib_id flib = dc->sv->submit_lib(dc->sh, 1u, 0u, air, art.byte_len);
        bs_core_pso_desc_t pso = {0};
        pso.color_format = BS_CORE_FMT_BGRA8_UNORM; pso.sample_count = 1u; pso.color_write_mask = 0xFu;
        snprintf(pso.vs_entry, sizeof(pso.vs_entry), "vs_noop");
        snprintf(pso.fs_entry, sizeof(pso.fs_entry), "fs_vk");
        bs_pso_id pid = (BS_LIB_ID_IS_VALID(vlib) && BS_LIB_ID_IS_VALID(flib))
            ? dc->sv->submit_pso(dc->sh, &pso, vlib, flib, NULL, 0u, NULL, 0u) : (bs_pso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        (void)dc->sv->drain_compiled(dc->sh);
        ok_la = BS_PSO_ID_IS_VALID(pid) && dc->sv->is_pso_ready(dc->sh, pid) &&
                diff_check_zero_compile_fails(dc, "P6F3B_4_NODISCARD_LARGE_ALLOCA_PSO");
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 200ull);
        if (BS_LIB_ID_IS_VALID(flib)) dc->sv->destroy_lib(dc->sh, flib, 200ull);
        if (BS_LIB_ID_IS_VALID(vlib)) dc->sv->destroy_lib(dc->sh, vlib, 200ull);
    }
    if (!ok_la) {
        fprintf(stderr, "[FAIL] P6F3B_4_NODISCARD_LARGE_ALLOCA_PSO rc=%d\n", rcla); fails++;
    } else printf("[PASS] P6F3B_4_NODISCARD_LARGE_ALLOCA_PSO\n");

    bs_mem_host_free(NULL, air);
    return fails;
}

static int run_p6f4_regress(diff_core_t *dc, p_vk_kit_spirv_ctx_t *kit2) {
    int fails = 0;
    char aval[512];
    int have_aval = diff_find_air_validate(aval, sizeof(aval));
    uint8_t *air_a = (uint8_t *)bs_mem_host_alloc(NULL, 131072u, 16u);
    uint8_t *air_b = (uint8_t *)bs_mem_host_alloc(NULL, 131072u, 16u);
    if (!air_a || !air_b) {
        bs_mem_host_free(NULL, air_a); bs_mem_host_free(NULL, air_b);
        return 1;
    }

    /* F4-1: imageSize(imageCubeArray) must return cube-array layer count (2), not slices (12). */
    static constexpr uint32_t kCsCubeArrayImgSize[179] = {
        0x07230203u, 0x00010000u, 0x0008000bu, 0x00000018u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u, 0x00000022u, 0x00020011u,
        0x00000032u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
        0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u,
        0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
        0x0074754fu, 0x00040006u, 0x00000008u, 0x00000000u, 0x00007a73u, 0x00040005u, 0x0000000au, 0x6274756fu, 0x00000000u, 0x00040005u,
        0x0000000fu, 0x6d695f75u, 0x00000067u, 0x00030047u, 0x00000008u, 0x00000003u, 0x00050048u, 0x00000008u, 0x00000000u, 0x00000023u,
        0x00000000u, 0x00040047u, 0x0000000au, 0x00000021u, 0x00000001u, 0x00040047u, 0x0000000au, 0x00000022u, 0x00000000u, 0x00030047u,
        0x0000000fu, 0x00000018u, 0x00040047u, 0x0000000fu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000fu, 0x00000022u, 0x00000000u,
        0x00040047u, 0x00000017u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
        0x00000006u, 0x00000020u, 0x00000001u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000003u, 0x0003001eu, 0x00000008u, 0x00000007u,
        0x00040020u, 0x00000009u, 0x00000002u, 0x00000008u, 0x0004003bu, 0x00000009u, 0x0000000au, 0x00000002u, 0x0004002bu, 0x00000006u,
        0x0000000bu, 0x00000000u, 0x00030016u, 0x0000000cu, 0x00000020u, 0x00090019u, 0x0000000du, 0x0000000cu, 0x00000003u, 0x00000000u,
        0x00000001u, 0x00000000u, 0x00000002u, 0x00000004u, 0x00040020u, 0x0000000eu, 0x00000000u, 0x0000000du, 0x0004003bu, 0x0000000eu,
        0x0000000fu, 0x00000000u, 0x00040020u, 0x00000012u, 0x00000002u, 0x00000007u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000000u,
        0x00040017u, 0x00000015u, 0x00000014u, 0x00000003u, 0x0004002bu, 0x00000014u, 0x00000016u, 0x00000001u, 0x0006002cu, 0x00000015u,
        0x00000017u, 0x00000016u, 0x00000016u, 0x00000016u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
        0x00000005u, 0x0004003du, 0x0000000du, 0x00000010u, 0x0000000fu, 0x00040068u, 0x00000007u, 0x00000011u, 0x00000010u, 0x00050041u,
        0x00000012u, 0x00000013u, 0x0000000au, 0x0000000bu, 0x0003003eu, 0x00000013u, 0x00000011u, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_stage_req_t rcube = {0};
    rcube.words = kCsCubeArrayImgSize; rcube.word_count = 179u; rcube.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rc_c = p_vk_kit_spirv_compile_stage(kit2, &rcube, air_a, 131072u, &art);
    int ok_c = (rc_c == BS_SMELTER_OK) && (!have_aval || diff_air_validate(aval, air_a, art.byte_len));
    int32_t got_sz[4] = { -1, -1, -1, -1 };
    if (ok_c) {
        bs_core_compute_pso_desc_t cp = {0};
        snprintf(cp.cs_entry, sizeof(cp.cs_entry), "cs_vk");
        cp.wg_x = 1u; cp.wg_y = 1u; cp.wg_z = 1u;
        bs_lib_id lib = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air_a, art.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lib) ? dc->sv->submit_cpso(dc->sh, &cp, lib, NULL, 0u) : (bs_cpso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        (void)dc->sv->drain_compiled(dc->sh);
        bs_core_texture_desc_t td = {0};
        td.width = 16u; td.height = 16u; td.pixel_format = BS_CORE_FMT_RGBA8_UNORM; td.mip_levels = 1u; td.sample_count = 1u;
        td.usage_flags = 1u | (2u << 8) | (12u << 16); /* Read | CubeArray | 12 slices (2 cubes) */
        bs_tex_id tex = dc->mv->create_tex(dc->res, &td);
        diff_gpu_buf_t outb = {0};
        ok_c = BS_CPSO_ID_IS_VALID(cpso) && dc->sv->is_cpso_ready(dc->sh, cpso) &&
               BS_TEX_ID_IS_VALID(tex) && diff_buf_create(dc, 64u, &outb);
        if (ok_c) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            diff_enc_bind_tex(dc, enc, p_vk_kit_spirv_tex_idx(0u, 0u), tex);
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 1u), outb.id, 0u);
            diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 1u, 1u, 1u);
            diff_commit_wait(dc, enc, 201ull);
            dc->cv->enc_destroy(enc);
            (void)diff_buf_read(dc, &outb, 0u, got_sz, sizeof(got_sz));
            ok_c = (got_sz[0] == 16 && got_sz[1] == 16 && got_sz[2] == 2);
        }
        diff_buf_destroy(dc, &outb);
        if (BS_TEX_ID_IS_VALID(tex)) dc->mv->destroy_tex(dc->res, tex, 202ull);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 202ull);
        if (BS_LIB_ID_IS_VALID(lib)) dc->sv->destroy_lib(dc->sh, lib, 202ull);
    }
    if (!ok_c) {
        fprintf(stderr, "[FAIL] P6F4_1_CUBE_ARRAY_IMAGE_SIZE rc=%d sz=(%d,%d,%d) exp=(16,16,2)\n",
                rc_c, got_sz[0], got_sz[1], got_sz[2]);
        fails++;
    } else printf("[PASS] P6F4_1_CUBE_ARRAY_IMAGE_SIZE sz=(16,16,2)\n");

    /* F4-6: Projected mipmap divergence + w-steep + pull-model split guard (with local alloca copy). */
    static constexpr uint32_t kVsCubeCoord[201] = {
        0x07230203u, 0x00010000u, 0x0008000bu, 0x00000019u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
        0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du,
        0x00000000u, 0x0000000du, 0x00000017u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
        0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u,
        0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
        0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu, 0x00000003u, 0x435f6c67u,
        0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x0000000du, 0x00000000u, 0x00050005u, 0x00000017u, 0x65745f76u, 0x6f6f4378u,
        0x00006472u, 0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u,
        0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
        0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x00000017u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
        0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
        0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x0004001cu, 0x0000000au,
        0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au, 0x0000000au, 0x00040020u, 0x0000000cu,
        0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u,
        0x0004002bu, 0x0000000eu, 0x0000000fu, 0x00000000u, 0x0004002bu, 0x00000006u, 0x00000010u, 0x00000000u, 0x0004002bu, 0x00000006u,
        0x00000011u, 0x3f800000u, 0x0007002cu, 0x00000007u, 0x00000012u, 0x00000010u, 0x00000010u, 0x00000010u, 0x00000011u, 0x00040020u,
        0x00000013u, 0x00000003u, 0x00000007u, 0x00040017u, 0x00000015u, 0x00000006u, 0x00000003u, 0x00040020u, 0x00000016u, 0x00000003u,
        0x00000015u, 0x0004003bu, 0x00000016u, 0x00000017u, 0x00000003u, 0x0006002cu, 0x00000015u, 0x00000018u, 0x00000011u, 0x00000010u,
        0x00000010u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x00000013u,
        0x00000014u, 0x0000000du, 0x0000000fu, 0x0003003eu, 0x00000014u, 0x00000012u, 0x0003003eu, 0x00000017u, 0x00000018u, 0x000100fdu,
        0x00010038u,
    };
    static constexpr uint32_t kFsCubeProjGuard[159] = {
        0x07230203u, 0x00010000u, 0x0008000bu, 0x00000017u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u,
        0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du,
        0x00000000u, 0x0000000bu, 0x0000000fu, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
        0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00006374u, 0x00050005u, 0x0000000bu, 0x65745f76u, 0x6f6f4378u,
        0x00006472u, 0x00050005u, 0x0000000fu, 0x4374756fu, 0x726f6c6fu, 0x00000000u, 0x00050005u, 0x00000013u, 0x61735f75u, 0x656c706du,
        0x00000072u, 0x00040047u, 0x0000000bu, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000fu, 0x0000001eu, 0x00000000u, 0x00040047u,
        0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u,
        0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000003u, 0x00040020u,
        0x00000008u, 0x00000007u, 0x00000007u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000007u, 0x0004003bu, 0x0000000au, 0x0000000bu,
        0x00000001u, 0x00040017u, 0x0000000du, 0x00000006u, 0x00000004u, 0x00040020u, 0x0000000eu, 0x00000003u, 0x0000000du, 0x0004003bu,
        0x0000000eu, 0x0000000fu, 0x00000003u, 0x00090019u, 0x00000010u, 0x00000006u, 0x00000003u, 0x00000000u, 0x00000000u, 0x00000000u,
        0x00000001u, 0x00000000u, 0x0003001bu, 0x00000011u, 0x00000010u, 0x00040020u, 0x00000012u, 0x00000000u, 0x00000011u, 0x0004003bu,
        0x00000012u, 0x00000013u, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
        0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du, 0x00000007u, 0x0000000cu, 0x0000000bu, 0x0003003eu, 0x00000009u,
        0x0000000cu, 0x0004003du, 0x00000011u, 0x00000014u, 0x00000013u, 0x0004003du, 0x00000007u, 0x00000015u, 0x00000009u, 0x00050057u,
        0x0000000du, 0x00000016u, 0x00000014u, 0x00000015u, 0x0003003eu, 0x0000000fu, 0x00000016u, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_gfx_pair_req_t preq = {0};
    preq.vs.words = kVsCubeCoord; preq.vs.word_count = 201u; preq.vs.stage = BS_SMELTER_STAGE_VS;
    preq.fs.words = kFsCubeProjGuard; preq.fs.word_count = 159u; preq.fs.stage = BS_SMELTER_STAGE_FS;
    preq.color_att_mask = 1u;
    bs_smelter_artifact_t vart = {0}, fart = {0};
    int rc_p = p_vk_kit_spirv_compile_gfx_pair(kit2, &preq, air_a, 131072u, &vart, air_b, 131072u, &fart);
    int has_interp = (rc_p == BS_SMELTER_OK) &&
                     ((fart.fs_tbdr_flags & BS_SMELTER_FS_FLAG_PRIM_ID) != 0u) &&
                     bs_mem_find(air_b, fart.byte_len, "air.interpolate_offset_perspective.v3f32", 40u) != NULL &&
                     bs_mem_find(air_b, fart.byte_len, "air.dfdx.v3f32", 14u) != NULL &&
                     bs_mem_find(air_b, fart.byte_len, "air.quad_shuffle_xor.u.i32", 26u) != NULL &&
                     bs_mem_find(air_b, fart.byte_len, "air.sample_texture_cube_grad.v4f32", 34u) != NULL &&
                     bs_mem_find(air_b, fart.byte_len, "air.simd_any", 12u) == NULL;
    int ok_p = has_interp && (!have_aval || (diff_air_validate(aval, air_a, vart.byte_len) &&
                                             diff_air_validate(aval, air_b, fart.byte_len)));
    if (ok_p) {
        bs_lib_id vlib = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air_a, vart.byte_len);
        bs_lib_id flib = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY | BS_CORE_LIB_FLAG_NO_SPEC,
                                            0u, air_b, fart.byte_len);
        bs_core_pso_desc_t pso = {0};
        pso.color_format = BS_CORE_FMT_BGRA8_UNORM; pso.sample_count = 1u; pso.color_write_mask = 0xFu;
        snprintf(pso.vs_entry, sizeof(pso.vs_entry), "vs_vk");
        snprintf(pso.fs_entry, sizeof(pso.fs_entry), "fs_vk");
        bs_pso_id pid = (BS_LIB_ID_IS_VALID(vlib) && BS_LIB_ID_IS_VALID(flib))
            ? dc->sv->submit_pso(dc->sh, &pso, vlib, flib, NULL, 0u, NULL, 0u) : (bs_pso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        (void)dc->sv->drain_compiled(dc->sh);
        ok_p = BS_PSO_ID_IS_VALID(pid) && dc->sv->is_pso_ready(dc->sh, pid) &&
               diff_check_zero_compile_fails(dc, "P6F4_6_PROJ_GUARD_INTERP_AND_PSO");
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 203ull);
        if (BS_LIB_ID_IS_VALID(flib)) dc->sv->destroy_lib(dc->sh, flib, 203ull);
        if (BS_LIB_ID_IS_VALID(vlib)) dc->sv->destroy_lib(dc->sh, vlib, 203ull);
    }
    if (!ok_p) {
        fprintf(stderr, "[FAIL] P6F4_6_PROJ_GUARD_INTERP_AND_PSO rc=%d interp=%d tbdr=0x%x\n",
                rc_p, has_interp, fart.fs_tbdr_flags);
        fails++;
    } else printf("[PASS] P6F4_6_PROJ_GUARD_INTERP_AND_PSO\n");

    /* F4-7: GLSL.std.450 Ldexp(f32, i64) with +/-2^32 exponents (must clamp before i32 trunc). */
    static constexpr uint32_t kCsLdexpI64[183] = {
        0x07230203u, 0x00010300u, 0x00070000u, 0x0000001eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u, 0x0000000bu, 0x0006000bu,
        0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u,
        0x00000002u, 0x6e69616du, 0x00000000u, 0x00000003u, 0x00060010u, 0x00000002u, 0x00000011u, 0x00000004u, 0x00000001u, 0x00000001u,
        0x00040047u, 0x00000003u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000004u, 0x00000006u, 0x00000008u, 0x00040047u, 0x00000005u,
        0x00000006u, 0x00000004u, 0x00030047u, 0x00000006u, 0x00000002u, 0x00050048u, 0x00000006u, 0x00000000u, 0x00000023u, 0x00000000u,
        0x00050048u, 0x00000006u, 0x00000001u, 0x00000023u, 0x00000020u, 0x00040047u, 0x00000007u, 0x00000022u, 0x00000000u, 0x00040047u,
        0x00000007u, 0x00000021u, 0x00000000u, 0x00020013u, 0x00000008u, 0x00030021u, 0x00000009u, 0x00000008u, 0x00030016u, 0x0000000au,
        0x00000020u, 0x00040015u, 0x0000000bu, 0x00000040u, 0x00000001u, 0x00040015u, 0x0000000cu, 0x00000020u, 0x00000000u, 0x00040015u,
        0x0000000du, 0x00000020u, 0x00000001u, 0x00040017u, 0x0000000eu, 0x0000000cu, 0x00000003u, 0x00040020u, 0x0000000fu, 0x00000001u,
        0x0000000eu, 0x0004003bu, 0x0000000fu, 0x00000003u, 0x00000001u, 0x0004002bu, 0x0000000cu, 0x00000010u, 0x00000004u, 0x0004002bu,
        0x0000000du, 0x00000011u, 0x00000000u, 0x0004002bu, 0x0000000du, 0x00000012u, 0x00000001u, 0x0004002bu, 0x0000000au, 0x00000013u,
        0x3fc00000u, 0x0004001cu, 0x00000004u, 0x0000000bu, 0x00000010u, 0x0004001cu, 0x00000005u, 0x0000000au, 0x00000010u, 0x0004001eu,
        0x00000006u, 0x00000004u, 0x00000005u, 0x00040020u, 0x00000014u, 0x0000000cu, 0x00000006u, 0x00040020u, 0x00000015u, 0x0000000cu,
        0x0000000bu, 0x00040020u, 0x00000016u, 0x0000000cu, 0x0000000au, 0x0004003bu, 0x00000014u, 0x00000007u, 0x0000000cu, 0x00050036u,
        0x00000008u, 0x00000002u, 0x00000000u, 0x00000009u, 0x000200f8u, 0x00000017u, 0x0004003du, 0x0000000eu, 0x00000018u, 0x00000003u,
        0x00050051u, 0x0000000cu, 0x00000019u, 0x00000018u, 0x00000000u, 0x00060041u, 0x00000015u, 0x0000001au, 0x00000007u, 0x00000011u,
        0x00000019u, 0x0004003du, 0x0000000bu, 0x0000001bu, 0x0000001au, 0x0007000cu, 0x0000000au, 0x0000001cu, 0x00000001u, 0x00000035u,
        0x00000013u, 0x0000001bu, 0x00060041u, 0x00000016u, 0x0000001du, 0x00000007u, 0x00000012u, 0x00000019u, 0x0003003eu, 0x0000001du,
        0x0000001cu, 0x000100fdu, 0x00010038u,
    };
    p_vk_kit_spirv_stage_req_t rld = {0};
    rld.words = kCsLdexpI64; rld.word_count = 183u; rld.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t lart = {0};
    int rc_ld = p_vk_kit_spirv_compile_stage(kit2, &rld, air_a, 131072u, &lart);
    int ok_ld = (rc_ld == BS_SMELTER_OK) && (!have_aval || diff_air_validate(aval, air_a, lart.byte_len));
    uint32_t ld_bits[4] = { 0u, 0u, 0u, 0u };
    if (ok_ld) {
        bs_core_compute_pso_desc_t cp = {0};
        snprintf(cp.cs_entry, sizeof(cp.cs_entry), "cs_vk");
        cp.wg_x = 4u; cp.wg_y = 1u; cp.wg_z = 1u;
        bs_lib_id lib = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air_a, lart.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lib) ? dc->sv->submit_cpso(dc->sh, &cp, lib, NULL, 0u) : (bs_cpso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        (void)dc->sv->drain_compiled(dc->sh);
        diff_gpu_buf_t sbuf = {0};
        ok_ld = BS_CPSO_ID_IS_VALID(cpso) && dc->sv->is_cpso_ready(dc->sh, cpso) && diff_buf_create(dc, 64u, &sbuf);
        if (ok_ld) {
            int64_t exps[4] = { 0LL, 2LL, (1LL << 32), -(1LL << 32) };
            (void)diff_buf_update(dc, &sbuf, 0u, exps, sizeof(exps));
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), sbuf.id, 0u);
            diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 4u, 1u, 1u);
            diff_commit_wait(dc, enc, 204ull);
            dc->cv->enc_destroy(enc);
            (void)diff_buf_read(dc, &sbuf, 32u, ld_bits, sizeof(ld_bits));
            ok_ld = (ld_bits[0] == 0x3fc00000u && ld_bits[1] == 0x40c00000u &&
                     ld_bits[2] == 0x7f800000u && ld_bits[3] == 0x00000000u);
        }
        diff_buf_destroy(dc, &sbuf);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, 205ull);
        if (BS_LIB_ID_IS_VALID(lib)) dc->sv->destroy_lib(dc->sh, lib, 205ull);
    }
    if (!ok_ld) {
        fprintf(stderr, "[FAIL] P6F4_7_LDEXP_I64_EXTREME_EXP rc=%d got=(0x%08x,0x%08x,0x%08x,0x%08x)\n",
                rc_ld, ld_bits[0], ld_bits[1], ld_bits[2], ld_bits[3]);
        fails++;
    } else printf("[PASS] P6F4_7_LDEXP_I64_EXTREME_EXP\n");

    bs_mem_host_free(NULL, air_a);
    bs_mem_host_free(NULL, air_b);
    return fails;
}

static int run_agx_alloca_cs_case(diff_core_t *dc, p_vk_kit_spirv_ctx_t *kit, const char *aval, int have_aval,
                                  const uint32_t *spv, uint32_t wc, const char *must_have, const char *must_not,
                                  const uint32_t exp[8], uint64_t serial, const char *tag) {
    uint8_t *air = (uint8_t *)bs_mem_host_alloc(NULL, 131072u, 16u);
    char    *ll  = (char *)bs_mem_host_alloc(NULL, 131072u, 16u);
    if (!air || !ll) { bs_mem_host_free(NULL, air); bs_mem_host_free(NULL, ll); return 1; }
    p_vk_kit_spirv_stage_req_t req = {0};
    req.words = spv; req.word_count = wc; req.stage = BS_SMELTER_STAGE_CS;
    bs_smelter_artifact_t art = {0};
    int rc = p_vk_kit_spirv_compile_stage(kit, &req, air, 131072u, &art);
    int ok = (rc == BS_SMELTER_OK) && art.byte_len > 64u && (!have_aval || diff_air_validate(aval, air, art.byte_len));
    int ir_ok = 1;
    if (ok && diff_air_opt_disasm(air, art.byte_len, ll, 131072u)) {
        if (must_have && strstr(ll, must_have) == NULL) ir_ok = 0;
        if (must_not  && strstr(ll, must_not)  != NULL) ir_ok = 0;
    } else if (ok) {
        ir_ok = 0;
    }
    ok = ok && ir_ok;
    uint32_t got[8] = {0};
    if (ok) {
        bs_core_compute_pso_desc_t cp = {0};
        snprintf(cp.cs_entry, sizeof(cp.cs_entry), "cs_vk");
        cp.wg_x = 8u; cp.wg_y = 1u; cp.wg_z = 1u;
        bs_lib_id lib = dc->sv->submit_lib(dc->sh, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air, art.byte_len);
        bs_cpso_id cpso = BS_LIB_ID_IS_VALID(lib) ? dc->sv->submit_cpso(dc->sh, &cp, lib, NULL, 0u) : (bs_cpso_id){ 0ull };
        dc->sv->flush_compiles(dc->sh);
        (void)dc->sv->drain_compiled(dc->sh);
        diff_gpu_buf_t sbuf = {0};
        ok = BS_CPSO_ID_IS_VALID(cpso) && dc->sv->is_cpso_ready(dc->sh, cpso) &&
             diff_check_zero_compile_fails(dc, tag) && diff_buf_create(dc, 64u, &sbuf);
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), sbuf.id, 0u);
            diff_enc_dispatch(dc, enc, cpso, 1u, 1u, 1u, 8u, 1u, 1u);
            diff_commit_wait(dc, enc, serial);
            dc->cv->enc_destroy(enc);
            (void)diff_buf_read(dc, &sbuf, 0u, got, sizeof(got));
            for (uint32_t i = 0u; i < 8u; i++) {
                if (got[i] != exp[i]) ok = 0;
            }
        }
        diff_buf_destroy(dc, &sbuf);
        if (BS_CPSO_ID_IS_VALID(cpso)) dc->sv->destroy_cpso(dc->sh, cpso, serial + 1ull);
        if (BS_LIB_ID_IS_VALID(lib)) dc->sv->destroy_lib(dc->sh, lib, serial + 1ull);
    }
    if (!ok) {
        fprintf(stderr, "[FAIL] %s rc=%d ir_ok=%d got=(%u,%u,%u,%u) exp=(%u,%u,%u,%u)\n",
                tag, rc, ir_ok, got[0], got[1], got[2], got[3], exp[0], exp[1], exp[2], exp[3]);
    } else {
        printf("[PASS] %s\n", tag);
    }
    bs_mem_host_free(NULL, ll);
    bs_mem_host_free(NULL, air);
    return ok ? 0 : 1;
}

static int run_agx_alloca_regress(diff_core_t *dc, p_vk_kit_spirv_ctx_t *kit0, p_vk_kit_spirv_ctx_t *kit2) {
    int fails = 0;
    char aval[512];
    int have_aval = diff_find_air_validate(aval, sizeof(aval));

    /* Non-discard CS with uint32_t arr[8] (32B, <256 words, proven 4B-aligned dynamic GEP):
     * must legalize alloca [32 x i8] -> alloca [8 x i32] to prevent Apple AGX byte-alloca miscompile. */
    static constexpr uint32_t kCsLocalWordArr[260] = {
        0x07230203u, 0x00010300u, 0x00070000u, 0x00000030u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0003000eu, 0x00000000u, 0x00000001u,
        0x0006000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00060010u, 0x00000001u, 0x00000011u, 0x00000008u,
        0x00000001u, 0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000003u, 0x00000006u, 0x00000004u,
        0x00030047u, 0x00000004u, 0x00000002u, 0x00050048u, 0x00000004u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000005u,
        0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u, 0x00000000u, 0x00020013u, 0x00000006u, 0x00030021u, 0x00000007u,
        0x00000006u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000008u, 0x00000003u, 0x00020014u,
        0x0000000au, 0x0004002bu, 0x00000008u, 0x0000000bu, 0x00000000u, 0x0004002bu, 0x00000008u, 0x0000000cu, 0x00000001u, 0x0004002bu,
        0x00000008u, 0x0000000du, 0x00000003u, 0x0004002bu, 0x00000008u, 0x0000000eu, 0x00000007u, 0x0004002bu, 0x00000008u, 0x0000000fu,
        0x00000008u, 0x0004002bu, 0x00000008u, 0x00000010u, 0x0000000au, 0x0004002bu, 0x00000008u, 0x00000011u, 0x00000011u, 0x0004001cu,
        0x00000012u, 0x00000008u, 0x0000000fu, 0x00040020u, 0x00000013u, 0x00000001u, 0x00000009u, 0x00040020u, 0x00000014u, 0x00000007u,
        0x00000012u, 0x00040020u, 0x00000015u, 0x00000007u, 0x00000008u, 0x0003001du, 0x00000003u, 0x00000008u, 0x0003001eu, 0x00000004u,
        0x00000003u, 0x00040020u, 0x00000016u, 0x0000000cu, 0x00000004u, 0x00040020u, 0x00000017u, 0x0000000cu, 0x00000008u, 0x0004003bu,
        0x00000013u, 0x00000002u, 0x00000001u, 0x0004003bu, 0x00000016u, 0x00000005u, 0x0000000cu, 0x00050036u, 0x00000006u, 0x00000001u,
        0x00000000u, 0x00000007u, 0x000200f8u, 0x00000018u, 0x0004003bu, 0x00000014u, 0x00000019u, 0x00000007u, 0x0004003bu, 0x00000015u,
        0x0000001au, 0x00000007u, 0x0004003du, 0x00000009u, 0x0000001bu, 0x00000002u, 0x00050051u, 0x00000008u, 0x0000001cu, 0x0000001bu,
        0x00000000u, 0x0003003eu, 0x0000001au, 0x0000000bu, 0x000200f9u, 0x0000001du, 0x000200f8u, 0x0000001du, 0x0004003du, 0x00000008u,
        0x0000001eu, 0x0000001au, 0x000500b0u, 0x0000000au, 0x0000001fu, 0x0000001eu, 0x0000000fu, 0x000400f6u, 0x00000020u, 0x00000021u,
        0x00000000u, 0x000400fau, 0x0000001fu, 0x00000022u, 0x00000020u, 0x000200f8u, 0x00000022u, 0x00050084u, 0x00000008u, 0x00000023u,
        0x0000001eu, 0x00000010u, 0x00050080u, 0x00000008u, 0x00000024u, 0x00000023u, 0x0000001cu, 0x00050041u, 0x00000015u, 0x00000025u,
        0x00000019u, 0x0000001eu, 0x0003003eu, 0x00000025u, 0x00000024u, 0x000200f9u, 0x00000021u, 0x000200f8u, 0x00000021u, 0x00050080u,
        0x00000008u, 0x00000026u, 0x0000001eu, 0x0000000cu, 0x0003003eu, 0x0000001au, 0x00000026u, 0x000200f9u, 0x0000001du, 0x000200f8u,
        0x00000020u, 0x000500c6u, 0x00000008u, 0x00000027u, 0x0000001cu, 0x0000000du, 0x000500c7u, 0x00000008u, 0x00000028u, 0x00000027u,
        0x0000000eu, 0x00050041u, 0x00000015u, 0x00000029u, 0x00000019u, 0x00000028u, 0x0004003du, 0x00000008u, 0x0000002au, 0x00000029u,
        0x00050041u, 0x00000015u, 0x0000002bu, 0x00000019u, 0x0000000bu, 0x0004003du, 0x00000008u, 0x0000002cu, 0x0000002bu, 0x00050080u,
        0x00000008u, 0x0000002du, 0x0000002au, 0x0000002cu, 0x00050080u, 0x00000008u, 0x0000002eu, 0x0000002du, 0x00000011u, 0x00060041u,
        0x00000017u, 0x0000002fu, 0x00000005u, 0x0000000bu, 0x0000001cu, 0x0003003eu, 0x0000002fu, 0x0000002eu, 0x000100fdu, 0x00010038u,
    };
    uint32_t exp_w[8];
    for (uint32_t t = 0u; t < 8u; t++) exp_w[t] = ((t ^ 3u) & 7u) * 10u + 2u * t + 17u;
    fails += run_agx_alloca_cs_case(dc, kit0, aval, have_aval, kCsLocalWordArr, 260u,
                                    "alloca [8 x i32]", "alloca [32 x i8]", exp_w, 210ull,
                                    "AGX_ALLOCA_CS_WORD_LEGALIZE_O0");
    fails += run_agx_alloca_cs_case(dc, kit2, aval, have_aval, kCsLocalWordArr, 260u,
                                    "alloca [8 x i32]", "alloca [32 x i8]", exp_w, 212ull,
                                    "AGX_ALLOCA_CS_WORD_LEGALIZE_O2");

    /* Non-discard CS with uint16_t arr[8] (16B, stride 2, not 4B-aligned):
     * must keep alloca [16 x i8] untouched so odd 16-bit elements are never corrupted. */
    static constexpr uint32_t kCsLocalU16Arr[251] = {
        0x07230203u, 0x00010300u, 0x00070000u, 0x0000002eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u, 0x00000016u, 0x0003000eu,
        0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000001u, 0x6e69616du, 0x00000000u, 0x00000002u, 0x00060010u, 0x00000001u,
        0x00000011u, 0x00000008u, 0x00000001u, 0x00000001u, 0x00040047u, 0x00000002u, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000003u,
        0x00000006u, 0x00000004u, 0x00030047u, 0x00000004u, 0x00000002u, 0x00050048u, 0x00000004u, 0x00000000u, 0x00000023u, 0x00000000u,
        0x00040047u, 0x00000005u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000005u, 0x00000021u, 0x00000000u, 0x00020013u, 0x00000006u,
        0x00030021u, 0x00000007u, 0x00000006u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x00040015u, 0x00000009u, 0x00000010u,
        0x00000000u, 0x00040017u, 0x0000000au, 0x00000008u, 0x00000003u, 0x00020014u, 0x0000000bu, 0x0004002bu, 0x00000008u, 0x0000000cu,
        0x00000000u, 0x0004002bu, 0x00000008u, 0x0000000du, 0x00000001u, 0x0004002bu, 0x00000008u, 0x0000000eu, 0x00000007u, 0x0004002bu,
        0x00000008u, 0x0000000fu, 0x00000008u, 0x0004002bu, 0x00000008u, 0x00000010u, 0x0000000au, 0x0004001cu, 0x00000011u, 0x00000009u,
        0x0000000fu, 0x00040020u, 0x00000012u, 0x00000001u, 0x0000000au, 0x00040020u, 0x00000013u, 0x00000007u, 0x00000011u, 0x00040020u,
        0x00000014u, 0x00000007u, 0x00000009u, 0x00040020u, 0x00000015u, 0x00000007u, 0x00000008u, 0x0003001du, 0x00000003u, 0x00000008u,
        0x0003001eu, 0x00000004u, 0x00000003u, 0x00040020u, 0x00000016u, 0x0000000cu, 0x00000004u, 0x00040020u, 0x00000017u, 0x0000000cu,
        0x00000008u, 0x0004003bu, 0x00000012u, 0x00000002u, 0x00000001u, 0x0004003bu, 0x00000016u, 0x00000005u, 0x0000000cu, 0x00050036u,
        0x00000006u, 0x00000001u, 0x00000000u, 0x00000007u, 0x000200f8u, 0x00000018u, 0x0004003bu, 0x00000013u, 0x00000019u, 0x00000007u,
        0x0004003bu, 0x00000015u, 0x0000001au, 0x00000007u, 0x0004003du, 0x0000000au, 0x0000001bu, 0x00000002u, 0x00050051u, 0x00000008u,
        0x0000001cu, 0x0000001bu, 0x00000000u, 0x0003003eu, 0x0000001au, 0x0000000cu, 0x000200f9u, 0x0000001du, 0x000200f8u, 0x0000001du,
        0x0004003du, 0x00000008u, 0x0000001eu, 0x0000001au, 0x000500b0u, 0x0000000bu, 0x0000001fu, 0x0000001eu, 0x0000000fu, 0x000400f6u,
        0x00000020u, 0x00000021u, 0x00000000u, 0x000400fau, 0x0000001fu, 0x00000022u, 0x00000020u, 0x000200f8u, 0x00000022u, 0x00050084u,
        0x00000008u, 0x00000023u, 0x0000001eu, 0x00000010u, 0x00050080u, 0x00000008u, 0x00000024u, 0x00000023u, 0x0000001cu, 0x00040071u,
        0x00000009u, 0x00000025u, 0x00000024u, 0x00050041u, 0x00000014u, 0x00000026u, 0x00000019u, 0x0000001eu, 0x0003003eu, 0x00000026u,
        0x00000025u, 0x000200f9u, 0x00000021u, 0x000200f8u, 0x00000021u, 0x00050080u, 0x00000008u, 0x00000027u, 0x0000001eu, 0x0000000du,
        0x0003003eu, 0x0000001au, 0x00000027u, 0x000200f9u, 0x0000001du, 0x000200f8u, 0x00000020u, 0x000500c6u, 0x00000008u, 0x00000028u,
        0x0000001cu, 0x0000000du, 0x000500c7u, 0x00000008u, 0x00000029u, 0x00000028u, 0x0000000eu, 0x00050041u, 0x00000014u, 0x0000002au,
        0x00000019u, 0x00000029u, 0x0004003du, 0x00000009u, 0x0000002bu, 0x0000002au, 0x00040071u, 0x00000008u, 0x0000002cu, 0x0000002bu,
        0x00060041u, 0x00000017u, 0x0000002du, 0x00000005u, 0x0000000cu, 0x0000001cu, 0x0003003eu, 0x0000002du, 0x0000002cu, 0x000100fdu,
        0x00010038u,
    };
    uint32_t exp_u16[8];
    for (uint32_t t = 0u; t < 8u; t++) exp_u16[t] = ((t ^ 1u) & 7u) * 10u + t;
    fails += run_agx_alloca_cs_case(dc, kit2, aval, have_aval, kCsLocalU16Arr, 251u,
                                    "alloca [16 x i8]", "alloca [4 x i32]", exp_u16, 214ull,
                                    "AGX_ALLOCA_CS_U16_STRIDE_SAFE_O2");
    return fails;
}

/* Kind-1 RCA (L4D2): 12 R8/R16 1-3 component USCALED/SSCALED pull-vertex formats + pull-vertex reject diagnostics. */
static int run_scaled_pull_vtx_regress(diff_core_t *dc, p_vk_kit_spirv_ctx_t *kit2) {
    char aval[512];
    int have_aval = diff_find_air_validate(aval, sizeof(aval));

    spv_buf_t vs, fs;
    spv_begin(&vs, 40u);
    SPV(&vs, 17u, 1u); SPV(&vs, 14u, 0u, 1u);
    SPV(&vs, 15u, 0u, 1u, 0x6E69616Du, 0u, 2u, 3u, 5u, 6u);
    SPV(&vs, 71u, 2u, 11u, 42u); SPV(&vs, 71u, 3u, 30u, 0u);
    SPV(&vs, 71u, 5u, 11u, 0u);  SPV(&vs, 71u, 6u, 30u, 0u);
    SPV(&vs, 19u, 7u); SPV(&vs, 33u, 8u, 7u); SPV(&vs, 20u, 9u);
    SPV(&vs, 21u, 10u, 32u, 1u); SPV(&vs, 22u, 11u, 32u); SPV(&vs, 23u, 12u, 11u, 4u);
    SPV(&vs, 43u, 10u, 13u, 0u); SPV(&vs, 43u, 10u, 14u, 1u);
    SPV(&vs, 43u, 11u, 15u, 0xBF800000u); SPV(&vs, 43u, 11u, 16u, 0u);
    SPV(&vs, 43u, 11u, 17u, 0x3F800000u); SPV(&vs, 43u, 11u, 18u, 0x40400000u);
    SPV(&vs, 44u, 12u, 19u, 15u, 15u, 16u, 17u);
    SPV(&vs, 44u, 12u, 20u, 18u, 15u, 16u, 17u);
    SPV(&vs, 44u, 12u, 21u, 15u, 18u, 16u, 17u);
    SPV(&vs, 32u, 22u, 1u, 10u); SPV(&vs, 32u, 23u, 1u, 12u); SPV(&vs, 32u, 24u, 3u, 12u);
    SPV(&vs, 59u, 22u, 2u, 1u); SPV(&vs, 59u, 23u, 3u, 1u);
    SPV(&vs, 59u, 24u, 5u, 3u); SPV(&vs, 59u, 24u, 6u, 3u);
    SPV(&vs, 54u, 7u, 1u, 0u, 8u); SPV(&vs, 248u, 25u);
    SPV(&vs, 61u, 10u, 26u, 2u);
    SPV(&vs, 170u, 9u, 27u, 26u, 13u); SPV(&vs, 170u, 9u, 28u, 26u, 14u);
    SPV(&vs, 169u, 12u, 29u, 28u, 20u, 21u); SPV(&vs, 169u, 12u, 30u, 27u, 19u, 29u);
    SPV(&vs, 62u, 5u, 30u); SPV(&vs, 61u, 12u, 31u, 3u); SPV(&vs, 62u, 6u, 31u);
    SPV0(&vs, 253u); SPV0(&vs, 56u);

    spv_begin(&fs, 16u);
    SPV(&fs, 17u, 1u); SPV(&fs, 14u, 0u, 1u);
    SPV(&fs, 15u, 4u, 1u, 0x6E69616Du, 0u, 2u, 3u); SPV(&fs, 16u, 1u, 7u);
    SPV(&fs, 71u, 2u, 30u, 0u); SPV(&fs, 71u, 3u, 30u, 0u);
    SPV(&fs, 19u, 4u); SPV(&fs, 33u, 5u, 4u); SPV(&fs, 22u, 6u, 32u); SPV(&fs, 23u, 7u, 6u, 4u);
    SPV(&fs, 32u, 8u, 1u, 7u); SPV(&fs, 32u, 9u, 3u, 7u);
    SPV(&fs, 59u, 8u, 2u, 1u); SPV(&fs, 59u, 9u, 3u, 3u);
    SPV(&fs, 54u, 4u, 1u, 0u, 5u); SPV(&fs, 248u, 10u);
    SPV(&fs, 61u, 7u, 11u, 2u); SPV(&fs, 62u, 3u, 11u);
    SPV0(&fs, 253u); SPV0(&fs, 56u);

    static const struct {
        const char *tag;
        uint32_t    mtl_fmt;
        uint32_t    stride;
        uint8_t     bytes[6];
        float       expect[4];
    } kCases[12] = {
        { "R8_USCALED",       78u, 1u, { 0xFFu },                                    { 255.0f,    0.0f,     0.0f,     1.0f } },
        { "R8_SSCALED",       79u, 1u, { 0x80u },                                    { -128.0f,   0.0f,     0.0f,     1.0f } },
        { "R8G8_USCALED",     80u, 2u, { 12u, 250u },                                { 12.0f,     250.0f,   0.0f,     1.0f } },
        { "R8G8_SSCALED",     81u, 2u, { 0xFBu, 127u },                              { -5.0f,     127.0f,   0.0f,     1.0f } },
        { "R8G8B8_USCALED",   82u, 3u, { 1u, 128u, 255u },                           { 1.0f,      128.0f,   255.0f,   1.0f } },
        { "R8G8B8_SSCALED",   83u, 3u, { 0x80u, 0u, 127u },                          { -128.0f,   0.0f,     127.0f,   1.0f } },
        { "R16_USCALED",      84u, 2u, { 0xFFu, 0xFFu },                             { 65535.0f,  0.0f,     0.0f,     1.0f } },
        { "R16_SSCALED",      85u, 2u, { 0x00u, 0x80u },                             { -32768.0f, 0.0f,     0.0f,     1.0f } },
        { "R16G16_USCALED",   86u, 4u, { 0xE8u, 0x03u, 0xFFu, 0xFFu },               { 1000.0f,   65535.0f, 0.0f,     1.0f } },
        { "R16G16_SSCALED",   87u, 4u, { 0x00u, 0x80u, 0xD2u, 0x04u },               { -32768.0f, 1234.0f,  0.0f,     1.0f } },
        { "R16G16B16_USCALED",88u, 6u, { 0xFFu, 0xFFu, 0xD2u, 0x04u, 0x00u, 0x00u }, { 65535.0f,  1234.0f,  0.0f,     1.0f } },
        { "R16G16B16_SSCALED",89u, 6u, { 0x18u, 0xFCu, 0x00u, 0x00u, 0xFFu, 0x7Fu }, { -1000.0f,  0.0f,     32767.0f, 1.0f } },
    };

    const uint32_t kCap = 131072u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    if (!air0 || !air1) {
        bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air1);
        return 1;
    }

    int fails = 0;
    bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
    bs_tex_id tc_id = dc->mv->create_tex(dc->res, &tc_d);
    diff_gpu_buf_t vbb = {0};
    int res_ok = BS_TEX_ID_IS_VALID(tc_id) && diff_buf_create(dc, 64u, &vbb);
    if (!res_ok) fails++;

    for (uint32_t ci = 0u; res_ok && ci < 12u; ci++) {
        p_vk_kit_spirv_pull_vtx_t pv = {0};
        pv.attr_count = 1u; pv.bind_count = 1u;
        pv.attrs[0].location = 0u; pv.attrs[0].binding = 0u;
        pv.attrs[0].mtl_format = kCases[ci].mtl_fmt; pv.attrs[0].offset = 0u;
        pv.binds[0].stride = kCases[ci].stride; pv.binds[0].step_function = 1u;

        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = vs.w; pr.vs.word_count = vs.n;
        pr.vs.stage = BS_SMELTER_STAGE_VS; pr.vs.pull_vtx = &pv;
        pr.fs.words = fs.w; pr.fs.word_count = fs.n;
        pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.color_att_mask = 1u;

        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(kit2, &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 va.used_pull_vtx == 1u &&
                 (!have_aval || (diff_air_validate(aval, air0, va.byte_len) &&
                                 diff_air_validate(aval, air1, fa.byte_len)));
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        float px[4 * 4 * 4] = {0};
        if (ok) {
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            ok = BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl) && BS_PSO_ID_IS_VALID(pid);
            dc->sv->flush_compiles(dc->sh);
        }
        if (ok) {
            uint8_t vbuf[32] = {0};
            for (uint32_t v = 0u; v < 3u; v++) {
                (void)bs_mem_copy(NULL, vbuf + v * kCases[ci].stride,
                                  sizeof(vbuf) - v * kCases[ci].stride,
                                  kCases[ci].bytes, kCases[ci].stride);
            }
            diff_buf_update(dc, &vbb, 0u, vbuf, sizeof(vbuf));
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                  0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_vtx_buf_idx(0u), vbb.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 220ull + ci);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK);
                for (uint32_t k = 0u; ok && k < 4u; k++) {
                    if (fabsf(px[20u + k] - kCases[ci].expect[k]) > 0.01f) ok = 0;
                }
            }
        }
        if (!ok) {
            fprintf(stderr, "[FAIL] RCA19_scaled_pull_vtx(%s fmt=%u): rc=%d got=(%.1f,%.1f,%.1f,%.1f) expect=(%.1f,%.1f,%.1f,%.1f)\n",
                    kCases[ci].tag, kCases[ci].mtl_fmt, rc,
                    px[20], px[21], px[22], px[23],
                    kCases[ci].expect[0], kCases[ci].expect[1], kCases[ci].expect[2], kCases[ci].expect[3]);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 220ull + ci);
        if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 220ull + ci);
        if (BS_LIB_ID_IS_VALID(fl))  dc->sv->destroy_lib(dc->sh, fl, 220ull + ci);
    }
    diff_buf_destroy(dc, &vbb);
    if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 232ull);
    diff_reap_retired(dc, 232ull);

    bs_smelter_deps_t ldeps = {0};
    ldeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; ldeps.opt_level = 2u;
    diff_spirv_ctx_t lsc;
    p_vk_kit_spirv_ctx_t *lctx = diff_spirv_ctx_init(&lsc, &ldeps) ? lsc.kit : NULL;
    if (!lctx) {
        fails++;
    } else {
        p_vk_kit_spirv_pull_vtx_t pv_bad_fmt = {0};
        pv_bad_fmt.attr_count = 1u; pv_bad_fmt.bind_count = 1u;
        pv_bad_fmt.attrs[0].location = 0u; pv_bad_fmt.attrs[0].binding = 0u;
        pv_bad_fmt.attrs[0].mtl_format = 0u;
        pv_bad_fmt.binds[0].stride = 4u; pv_bad_fmt.binds[0].step_function = 1u;
        p_vk_kit_spirv_stage_req_t rq = {0};
        rq.words = vs.w; rq.word_count = vs.n; rq.stage = BS_SMELTER_STAGE_VS; rq.pull_vtx = &pv_bad_fmt;
        bs_smelter_artifact_t art = {0};
        int rc0 = p_vk_kit_spirv_compile_stage(lctx, &rq, air0, kCap, &art);

        p_vk_kit_spirv_pull_vtx_t pv_bad_bind = {0};
        pv_bad_bind.attr_count = 1u; pv_bad_bind.bind_count = 1u;
        pv_bad_bind.attrs[0].location = 0u; pv_bad_bind.attrs[0].binding = P_VK_BIND_MAX_PULL_BINDS;
        pv_bad_bind.attrs[0].mtl_format = 31u;
        pv_bad_bind.binds[0].stride = 16u; pv_bad_bind.binds[0].step_function = 1u;
        rq.pull_vtx = &pv_bad_bind;
        int rc1 = p_vk_kit_spirv_compile_stage(lctx, &rq, air0, kCap, &art);

        char rbuf[1024] = {0};
        p_vk_kit_spirv_format_reject_stats(lctx, rbuf, (uint32_t)sizeof(rbuf));
        if (rc0 == BS_SMELTER_OK || rc1 == BS_SMELTER_OK ||
            strstr(rbuf, "pull_vtx_fmt") == NULL ||
            strstr(rbuf, "vb_bind_oob") == NULL ||
            strstr(rbuf, "other") != NULL) {
            fprintf(stderr, "[FAIL] RCA19_pull_vtx_reject_diag: rc0=%d rc1=%d stats='%s'\n", rc0, rc1, rbuf);
            fails++;
        }
    }
    diff_spirv_ctx_destroy(&lsc);
    bs_mem_host_free(NULL, air0);
    bs_mem_host_free(NULL, air1);
    if (fails == 0) printf("[PASS] RCA19_scaled_pull_vtx_gpu: 12/12 USCALED/SSCALED=EXACT + pull_vtx_fmt/vb_bind_oob reject diag=OK\n");
    return fails;
}

/* Kind-3 RCA (BG3): OpKill demote-to-helper preserves quad derivatives & suppresses SSBO side effects. */
static void build_spv_fs_fullscreen_vs(spv_buf_t *vs) {
    spv_begin(vs, 32u);
    SPV(vs, 17u, 1u); SPV(vs, 14u, 0u, 1u);
    SPV(vs, 15u, 0u, 1u, 0x6E69616Du, 0u, 2u, 3u);
    SPV(vs, 71u, 2u, 11u, 42u); SPV(vs, 71u, 3u, 11u, 0u);
    SPV(vs, 19u, 4u); SPV(vs, 33u, 5u, 4u); SPV(vs, 20u, 6u);
    SPV(vs, 21u, 7u, 32u, 1u); SPV(vs, 22u, 8u, 32u); SPV(vs, 23u, 9u, 8u, 4u);
    SPV(vs, 43u, 7u, 10u, 0u); SPV(vs, 43u, 7u, 11u, 1u);
    SPV(vs, 43u, 8u, 12u, 0xBF800000u); SPV(vs, 43u, 8u, 13u, 0u);
    SPV(vs, 43u, 8u, 14u, 0x3F800000u); SPV(vs, 43u, 8u, 15u, 0x40400000u);
    SPV(vs, 44u, 9u, 16u, 12u, 12u, 13u, 14u);
    SPV(vs, 44u, 9u, 17u, 15u, 12u, 13u, 14u);
    SPV(vs, 44u, 9u, 18u, 12u, 15u, 13u, 14u);
    SPV(vs, 32u, 19u, 1u, 7u); SPV(vs, 32u, 20u, 3u, 9u);
    SPV(vs, 59u, 19u, 2u, 1u); SPV(vs, 59u, 20u, 3u, 3u);
    SPV(vs, 54u, 4u, 1u, 0u, 5u); SPV(vs, 248u, 21u);
    SPV(vs, 61u, 7u, 22u, 2u);
    SPV(vs, 170u, 6u, 23u, 22u, 10u); SPV(vs, 170u, 6u, 24u, 22u, 11u);
    SPV(vs, 169u, 9u, 25u, 24u, 17u, 18u); SPV(vs, 169u, 9u, 26u, 23u, 16u, 25u);
    SPV(vs, 62u, 3u, 26u);
    SPV0(vs, 253u); SPV0(vs, 56u);
}

/* mode 0: if (fc.x < 1) OpKill; dx=dFdxFine(v); dy=dFdyFine(v); ssbo[idx]=1; out=(dx,dy,0,1)
 * mode 1: nested if + OpPhi (BG3 mod_650 pattern) + dFdxFine; out=(dx,k,0,1)
 * mode 2: OpKill inside inlined helper fn + dFdxFine; out=(dx,ret,0,1)
 * mode 3: mode 0 without SSBO (for STRIP_DISCARD) */
static void build_spv_fs_opkill_case(spv_buf_t *fs, uint32_t mode) {
    const int use_ssbo = (mode == 0u);
    const int use_hlp  = (mode == 2u);
    spv_begin(fs, 80u);
    SPV(fs, 17u, 1u); SPV(fs, 14u, 0u, 1u);
    SPV(fs, 15u, 4u, 1u, 0x6E69616Du, 0u, 2u, 3u); SPV(fs, 16u, 1u, 7u);
    SPV(fs, 71u, 2u, 11u, 15u); SPV(fs, 71u, 3u, 30u, 0u);
    if (use_ssbo) {
        SPV(fs, 71u, 17u, 6u, 4u); SPV(fs, 71u, 18u, 2u); SPV(fs, 72u, 18u, 0u, 35u, 0u);
        SPV(fs, 71u, 21u, 34u, 0u); SPV(fs, 71u, 21u, 33u, 0u);
    }
    SPV(fs, 19u, 4u); SPV(fs, 33u, 5u, 4u); SPV(fs, 20u, 6u);
    SPV(fs, 22u, 7u, 32u); SPV(fs, 23u, 8u, 7u, 4u);
    SPV(fs, 21u, 9u, 32u, 0u); SPV(fs, 21u, 10u, 32u, 1u);
    SPV(fs, 32u, 11u, 1u, 8u); SPV(fs, 32u, 12u, 3u, 8u);
    if (use_ssbo) {
        SPV(fs, 29u, 17u, 9u); SPV(fs, 30u, 18u, 17u);
        SPV(fs, 32u, 19u, 12u, 18u); SPV(fs, 32u, 20u, 12u, 9u);
    }
    if (use_hlp) SPV(fs, 33u, 22u, 7u, 7u);
    SPV(fs, 43u, 7u, 13u, 0x00000000u); /* 0.0f */
    SPV(fs, 43u, 7u, 14u, 0x3F800000u); /* 1.0f */
    SPV(fs, 43u, 7u, 15u, 0x41200000u); /* 10.0f */
    SPV(fs, 43u, 7u, 16u, 0x42C80000u); /* 100.0f */
    SPV(fs, 43u, 7u, 23u, 0x40000000u); /* 2.0f */
    SPV(fs, 43u, 9u, 24u, 1u); SPV(fs, 43u, 9u, 25u, 4u); SPV(fs, 43u, 10u, 26u, 0u);
    SPV(fs, 59u, 11u, 2u, 1u); SPV(fs, 59u, 12u, 3u, 3u);
    if (use_ssbo) SPV(fs, 59u, 19u, 21u, 12u);

    if (use_hlp) {
        /* float helper(float x) { if (x < 1.0) OpKill; return x * 2.0; } */
        SPV(fs, 54u, 7u, 70u, 0u, 22u); SPV(fs, 55u, 7u, 71u);
        SPV(fs, 248u, 72u);
        SPV(fs, 184u, 6u, 73u, 71u, 14u);
        SPV(fs, 247u, 75u, 0u); SPV(fs, 250u, 73u, 74u, 75u);
        SPV(fs, 248u, 74u); SPV0(fs, 252u);
        SPV(fs, 248u, 75u);
        SPV(fs, 133u, 7u, 76u, 71u, 23u);
        SPV(fs, 254u, 76u); SPV0(fs, 56u);
    }

    SPV(fs, 54u, 4u, 1u, 0u, 5u); SPV(fs, 248u, 30u);
    SPV(fs, 61u, 8u, 31u, 2u);
    SPV(fs, 81u, 7u, 32u, 31u, 0u); SPV(fs, 81u, 7u, 33u, 31u, 1u);
    SPV(fs, 133u, 7u, 34u, 32u, 15u); SPV(fs, 133u, 7u, 35u, 33u, 16u);
    SPV(fs, 129u, 7u, 36u, 34u, 35u); /* v = fc.x*10 + fc.y*100 */
    uint32_t second_ch = 0u;
    if (mode == 1u) {
        SPV(fs, 190u, 6u, 37u, 33u, 13u); /* fc.y >= 0 */
        SPV(fs, 247u, 42u, 0u); SPV(fs, 250u, 37u, 38u, 42u);
        SPV(fs, 248u, 38u);
        SPV(fs, 184u, 6u, 39u, 32u, 14u); /* fc.x < 1 */
        SPV(fs, 247u, 41u, 0u); SPV(fs, 250u, 39u, 40u, 41u);
        SPV(fs, 248u, 40u); SPV0(fs, 252u);
        SPV(fs, 248u, 41u); SPV(fs, 249u, 42u);
        SPV(fs, 248u, 42u);
        SPV(fs, 245u, 7u, 43u, 14u, 30u, 32u, 41u); /* k = phi(1.0, fc.x) */
        second_ch = 43u;
    } else if (mode == 2u) {
        SPV(fs, 57u, 7u, 43u, 70u, 32u);
        second_ch = 43u;
    } else {
        SPV(fs, 184u, 6u, 37u, 32u, 14u); /* fc.x < 1 */
        SPV(fs, 247u, 39u, 0u); SPV(fs, 250u, 37u, 38u, 39u);
        SPV(fs, 248u, 38u); SPV0(fs, 252u);
        SPV(fs, 248u, 39u);
    }
    SPV(fs, 210u, 7u, 44u, 36u); /* OpDPdxFine(v) */
    SPV(fs, 211u, 7u, 45u, 36u); /* OpDPdyFine(v) */
    if (second_ch == 0u) second_ch = 45u;
    if (use_ssbo) {
        SPV(fs, 109u, 9u, 46u, 32u); SPV(fs, 109u, 9u, 47u, 33u);
        SPV(fs, 132u, 9u, 48u, 47u, 25u); SPV(fs, 128u, 9u, 49u, 48u, 46u);
        SPV(fs, 65u, 20u, 50u, 21u, 26u, 49u); SPV(fs, 62u, 50u, 24u);
    }
    SPV(fs, 80u, 8u, 51u, 44u, second_ch, 13u, 14u);
    SPV(fs, 62u, 3u, 51u);
    SPV0(fs, 253u); SPV0(fs, 56u);
}

static int run_opkill_demote_regress(diff_core_t *dc, p_vk_kit_spirv_ctx_t *kit2) {
    char aval[512];
    int have_aval = diff_find_air_validate(aval, sizeof(aval));
    spv_buf_t vs;
    build_spv_fs_fullscreen_vs(&vs);

    const uint32_t kCap = 131072u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    if (!air0 || !air1) { bs_mem_host_free(NULL, air0); bs_mem_host_free(NULL, air1); return 1; }

    bs_core_texture_desc_t tc_d = { 1u, 1u, 4u, 4u, 125u, 1u, 1u, 1u | 2u };
    bs_tex_id tc_id = dc->mv->create_tex(dc->res, &tc_d);
    diff_gpu_buf_t sb = {0};
    int res_ok = BS_TEX_ID_IS_VALID(tc_id) && diff_buf_create(dc, 64u, &sb);
    int fails = res_ok ? 0 : 1;

    static const char *const kTag[4] = {
        "RCA20a_opkill_quad_deriv_ssbo", "RCA20b_opkill_nested_phi",
        "RCA20c_opkill_helper_fn",       "RCA20d_opkill_strip_discard"
    };
    static const float kExpG[4] = { 100.0f, 1.5f, 3.0f, 100.0f };

    for (uint32_t ci = 0u; res_ok && ci < 4u; ci++) {
        spv_buf_t fs;
        build_spv_fs_opkill_case(&fs, ci);
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = vs.w; pr.vs.word_count = vs.n; pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = fs.w; pr.fs.word_count = fs.n; pr.fs.stage = BS_SMELTER_STAGE_FS;
        if (ci == 3u) pr.fs.compile_flags = BS_SMELTER_COMPILE_FLAG_STRIP_DISCARD;
        pr.color_att_mask = 1u;

        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(kit2, &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 (!have_aval || (diff_air_validate(aval, air0, va.byte_len) &&
                                 diff_air_validate(aval, air1, fa.byte_len)));
        if (ci == 3u && (fa.fs_tbdr_flags & BS_SMELTER_FS_FLAG_DISCARD) != 0u) ok = 0;

        uint32_t zeros[16] = {0};
        if (ok && ci == 0u) diff_buf_update(dc, &sb, 0u, zeros, sizeof(zeros));
        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        float px[4 * 4 * 4] = {0};
        if (ok) {
            bs_core_pso_desc_t gp = {0};
            gp.color_format = 125u; gp.sample_count = 1u; gp.color_write_mask = 0x1Fu;
            strncpy(gp.vs_entry, "vs_vk", sizeof(gp.vs_entry) - 1u);
            strncpy(gp.fs_entry, "fs_vk", sizeof(gp.fs_entry) - 1u);
            vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                ? dc->sv->submit_pso(dc->sh, &gp, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            dc->sv->flush_compiles(dc->sh);
            ok = BS_PSO_ID_IS_VALID(pid);
        }
        if (ok) {
            bs_core_cmd_enc_t *enc = dc->cv->enc_create(dc->cmd, 0u);
            ok = (enc != NULL);
            if (ok) {
                dc->cv->enc_begin(enc);
                bs_core_pass_desc_t pass = {0};
                pass.load_action = BS_CORE_LOAD_CLEAR; pass.store_action = BS_CORE_STORE_STORE;
                for (uint32_t k = 0u; k < 4u; k++) pass.clear_rgba[k] = -1.0f;
                bs_core_viewport_scissor_t vp = { 0.0f, 0.0f, 4.0f, 4.0f, 0.0f, 1.0f,
                                                  0u, 0u, 4u, 4u, BS_CORE_CULL_NONE, BS_CORE_WINDING_CCW };
                bs_core_draw_t dr = { BS_CORE_PRIM_TRIANGLE, 0u, 3u, 1u, 0u, 0u };
                diff_enc_begin_pass_tex(dc, enc, &pass, tc_id, (bs_tex_id){0});
                diff_enc_set_pso(dc, enc, pid);
                dc->cv->enc_set_viewport_scissor(enc, &vp);
                if (ci == 0u) diff_enc_bind_buf(dc, enc, p_vk_kit_spirv_buf_idx(0u, 0u), sb.id, 0u);
                dc->cv->enc_draw(enc, &dr);
                dc->cv->enc_end_pass(enc);
                dc->cv->enc_end(enc);
                diff_commit_wait(dc, enc, 240ull + ci);
                dc->cv->enc_destroy(enc);
                ok = (dc->cv->readback_texture(dc->cmd, tc_id, 0u, 1u, 1u, 4u, 4u, 4u * 16u, px, (uint32_t)sizeof(px)) == BS_CORE_OK);
            }
        }
        if (ok) {
            uint32_t sb_out[16] = {0};
            if (ci == 0u) diff_buf_read(dc, &sb, 0u, sb_out, sizeof(sb_out));
            for (uint32_t y = 0u; ok && y < 4u; y++) {
                const float *p0 = &px[(y * 4u + 0u) * 4u];
                const float *p1 = &px[(y * 4u + 1u) * 4u];
                if (ci == 3u) {
                    if (fabsf(p0[0] - 10.0f) > 0.01f || fabsf(p0[1] - 100.0f) > 0.01f) ok = 0;
                } else {
                    if (fabsf(p0[0] - (-1.0f)) > 0.01f || fabsf(p0[3] - (-1.0f)) > 0.01f) ok = 0;
                }
                if (fabsf(p1[0] - 10.0f) > 0.01f || fabsf(p1[1] - kExpG[ci]) > 0.01f) ok = 0;
                if (ci == 0u && (sb_out[y * 4u + 0u] != 0u || sb_out[y * 4u + 1u] != 1u)) ok = 0;
            }
            if (!ok) {
                fprintf(stderr, "[FAIL] %s: p0=(%.2f,%.2f,%.2f,%.2f) p1=(%.2f,%.2f) exp_p1=(10.0,%.1f) sb=(%u,%u)\n",
                        kTag[ci], px[0], px[1], px[2], px[3], px[4], px[5], kExpG[ci], sb_out[0], sb_out[1]);
                fails++;
            } else printf("[PASS] %s\n", kTag[ci]);
        } else {
            fprintf(stderr, "[FAIL] %s: compile/run failed rc=%d tbdr=0x%x\n", kTag[ci], rc, fa.fs_tbdr_flags);
            fails++;
        }
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 240ull + ci);
        if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 240ull + ci);
        if (BS_LIB_ID_IS_VALID(fl))  dc->sv->destroy_lib(dc->sh, fl, 240ull + ci);
    }
    diff_buf_destroy(dc, &sb);
    if (BS_TEX_ID_IS_VALID(tc_id)) dc->mv->destroy_tex(dc->res, tc_id, 248ull);
    diff_reap_retired(dc, 248ull);
    bs_mem_host_free(NULL, air0);
    bs_mem_host_free(NULL, air1);
    return fails;
}

/* RCA-21: AGX null-texture check hoisting/dedup + non-convergent is_null & discard_fragment attrs. */
static void build_spv_agx_null_hoist_fs(spv_buf_t *fs) {
    spv_begin(fs, 64u);
    SPV(fs, 17u, 1u); SPV(fs, 14u, 0u, 1u);
    SPV(fs, 15u, 4u, 4u, 0x6E69616Du, 0u, 10u, 11u); SPV(fs, 16u, 4u, 7u);
    SPV(fs, 71u, 10u, 11u, 15u); SPV(fs, 71u, 11u, 30u, 0u);
    SPV(fs, 71u, 12u, 34u, 0u); SPV(fs, 71u, 12u, 33u, 0u);
    SPV(fs, 71u, 13u, 34u, 0u); SPV(fs, 71u, 13u, 33u, 1u);
    SPV(fs, 19u, 2u); SPV(fs, 33u, 3u, 2u);
    SPV(fs, 22u, 5u, 32u); SPV(fs, 23u, 6u, 5u, 4u); SPV(fs, 23u, 7u, 5u, 2u); SPV(fs, 20u, 8u);
    SPV(fs, 32u, 9u, 1u, 6u); SPV(fs, 32u, 14u, 3u, 6u);
    SPV(fs, 25u, 15u, 5u, 1u, 0u, 0u, 0u, 1u, 0u);
    SPV(fs, 32u, 16u, 0u, 15u); SPV(fs, 26u, 17u); SPV(fs, 32u, 18u, 0u, 17u); SPV(fs, 27u, 19u, 15u);
    SPV(fs, 43u, 5u, 21u, 0x00000000u); SPV(fs, 43u, 5u, 22u, 0x3F000000u);
    SPV(fs, 43u, 5u, 23u, 0x3F800000u); SPV(fs, 43u, 5u, 24u, 0x40000000u);
    SPV(fs, 44u, 7u, 25u, 22u, 22u);
    SPV(fs, 59u, 9u, 10u, 1u); SPV(fs, 59u, 14u, 11u, 3u);
    SPV(fs, 59u, 16u, 12u, 0u); SPV(fs, 59u, 18u, 13u, 0u);
    SPV(fs, 54u, 2u, 4u, 0u, 3u); SPV(fs, 248u, 30u);
    SPV(fs, 61u, 6u, 31u, 10u); SPV(fs, 81u, 5u, 32u, 31u, 0u); SPV(fs, 184u, 8u, 33u, 32u, 21u);
    SPV(fs, 247u, 35u, 0u); SPV(fs, 250u, 33u, 34u, 35u);
    SPV(fs, 248u, 34u); SPV0(fs, 252u); /* OpKill */
    SPV(fs, 248u, 35u); SPV(fs, 184u, 8u, 36u, 32u, 24u);
    SPV(fs, 247u, 39u, 0u); SPV(fs, 250u, 36u, 37u, 38u);
    SPV(fs, 248u, 37u);
    SPV(fs, 61u, 15u, 40u, 12u); SPV(fs, 61u, 17u, 41u, 13u); SPV(fs, 86u, 19u, 42u, 40u, 41u);
    SPV(fs, 88u, 6u, 43u, 42u, 25u, 2u, 21u);
    SPV(fs, 90u, 5u, 44u, 42u, 25u, 22u, 2u, 21u);
    SPV(fs, 81u, 5u, 45u, 43u, 0u); SPV(fs, 129u, 5u, 46u, 45u, 44u); SPV(fs, 249u, 39u);
    SPV(fs, 248u, 38u);
    SPV(fs, 61u, 15u, 47u, 12u); SPV(fs, 61u, 17u, 48u, 13u); SPV(fs, 86u, 19u, 49u, 47u, 48u);
    SPV(fs, 90u, 5u, 50u, 49u, 25u, 22u, 2u, 21u); SPV(fs, 249u, 39u);
    SPV(fs, 248u, 39u);
    SPV(fs, 245u, 5u, 51u, 46u, 37u, 50u, 38u);
    SPV(fs, 80u, 6u, 52u, 51u, 21u, 21u, 23u); SPV(fs, 62u, 11u, 52u);
    SPV0(fs, 253u); SPV0(fs, 56u);
}

static uint32_t opt_count_substr(const char *hay, const char *needle) {
    uint32_t cnt = 0u;
    size_t nlen = strlen(needle);
    for (const char *p = hay; p && (p = strstr(p, needle)) != NULL; p += nlen) cnt++;
    return cnt;
}

static int opt_check_decl_attr(const char *ll, const char *decl_needle,
                               const char *must_have, const char *must_not_have) {
    const char *d = strstr(ll, decl_needle);
    if (!d) return 0;
    const char *eol = strchr(d, '\n');
    const char *hash = strchr(d, '#');
    if (!hash || (eol && hash > eol)) return 0;
    unsigned gid = 0u;
    if (sscanf(hash + 1, "%u", &gid) != 1) return 0;
    char key[48];
    snprintf(key, sizeof(key), "attributes #%u = {", gid);
    const char *a = strstr(ll, key);
    if (!a) return 0;
    const char *ae = strchr(a, '}');
    if (!ae) return 0;
    size_t alen = (size_t)(ae - a);
    if (alen >= 512u) alen = 511u;
    char buf[512];
    (void)bs_mem_copy(NULL, buf, sizeof(buf), a, alen);
    buf[alen] = '\0';
    if (must_have && !strstr(buf, must_have)) return 0;
    if (must_not_have && strstr(buf, must_not_have)) return 0;
    return 1;
}

static int run_agx_null_check_hoist_regress(diff_core_t *dc,
                                            p_vk_kit_spirv_ctx_t *kit0,
                                            p_vk_kit_spirv_ctx_t *kit2) {
    char aval[512];
    int have_aval = diff_find_air_validate(aval, sizeof(aval));
    spv_buf_t vs, fs;
    build_spv_fs_fullscreen_vs(&vs);
    build_spv_agx_null_hoist_fs(&fs);
    const uint32_t kCap = 131072u;
    uint8_t *air0 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    uint8_t *air1 = (uint8_t *)bs_mem_host_alloc(NULL, kCap, 16u);
    char    *ll   = (char *)bs_mem_host_alloc(NULL, kCap, 16u);
    int fails = (air0 && air1 && ll) ? 0 : 1;

    p_vk_kit_spirv_ctx_t *kits[2] = { kit0, kit2 };
    for (uint32_t oi = 0u; fails == 0 && oi < 2u; oi++) {
        p_vk_kit_spirv_gfx_pair_req_t pr = {0};
        pr.vs.words = vs.w; pr.vs.word_count = vs.n; pr.vs.stage = BS_SMELTER_STAGE_VS;
        pr.fs.words = fs.w; pr.fs.word_count = fs.n; pr.fs.stage = BS_SMELTER_STAGE_FS;
        pr.fs.robust_flags = BS_SMELTER_ROBUST_NULL_TEX;
        pr.color_att_mask = 1u;
        bs_smelter_artifact_t va = {0}, fa = {0};
        int rc = p_vk_kit_spirv_compile_gfx_pair(kits[oi], &pr, air0, kCap, &va, air1, kCap, &fa);
        int ok = (rc == BS_SMELTER_OK) && va.byte_len > 0u && fa.byte_len > 0u &&
                 (!have_aval || (diff_air_validate(aval, air0, va.byte_len) &&
                                 diff_air_validate(aval, air1, fa.byte_len))) &&
                 diff_air_opt_disasm(air1, fa.byte_len, ll, kCap);
        uint32_t n_null = ok ? opt_count_substr(ll, "call i1 @air.is_null_") : 99u;
        uint32_t n_dpth = ok ? opt_count_substr(ll, "@air.is_null_depth_2d") : 99u;
        int an = ok && opt_check_decl_attr(ll, "declare i1 @air.is_null_texture_2d(", "readonly", "convergent");
        int ad = ok && opt_check_decl_attr(ll, "declare void @air.discard_fragment()", "willreturn", NULL);
        ok = ok && (n_null == 1u) && (n_dpth == 0u) && an && ad;

        bs_lib_id vl = {0}, fl = {0};
        bs_pso_id pid = {0};
        if (ok) {
            bs_core_pso_desc_t pd = {0};
            pd.color_format = 70u; pd.sample_count = 1u; pd.color_write_mask = 0xFu;
            strncpy(pd.vs_entry, "vs_vk", sizeof(pd.vs_entry) - 1u);
            strncpy(pd.fs_entry, "fs_vk", sizeof(pd.fs_entry) - 1u);
            vl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air0, va.byte_len);
            fl  = dc->sv->submit_lib(dc->sh, 1u, 0u, air1, fa.byte_len);
            pid = (BS_LIB_ID_IS_VALID(vl) && BS_LIB_ID_IS_VALID(fl))
                      ? dc->sv->submit_pso(dc->sh, &pd, vl, fl, NULL, 0u, NULL, 0u) : (bs_pso_id){0};
            dc->sv->flush_compiles(dc->sh);
            ok = BS_PSO_ID_IS_VALID(pid) && dc->sv->is_pso_ready(dc->sh, pid);
        }
        if (BS_PSO_ID_IS_VALID(pid)) dc->sv->destroy_pso(dc->sh, pid, 260ull + oi);
        if (BS_LIB_ID_IS_VALID(vl))  dc->sv->destroy_lib(dc->sh, vl, 260ull + oi);
        if (BS_LIB_ID_IS_VALID(fl))  dc->sv->destroy_lib(dc->sh, fl, 260ull + oi);
        diff_reap_retired(dc, 260ull + oi);
        if (!ok) {
            fprintf(stderr, "[FAIL] RCA21_agx_null_hoist_O%u: rc=%d calls=%u depth=%u an=%d ad=%d\n",
                    oi ? 2u : 0u, rc, n_null, n_dpth, an, ad);
            fails++;
        }
    }
    bs_mem_host_free(NULL, ll);
    bs_mem_host_free(NULL, air1);
    bs_mem_host_free(NULL, air0);
    if (fails == 0) printf("[PASS] RCA21_agx_null_check_hoist_and_discard_fs_gpu (O0+O2: 3->1 hoisted, 0 depth_2d, !convergent, Metal4 PSO OK)\n");
    return fails;
}

int main(int argc, char **argv) {
    diff_core_t dc;
    if (!diff_core_init(&dc, NULL)) { fprintf(stderr, "[FAIL] bs_core_create failed\n"); return 1; }

    bs_smelter_deps_t dp0, dp2;
    bs_mem_zero(NULL, &dp0, sizeof(dp0)); bs_mem_zero(NULL, &dp2, sizeof(dp2));
    dp0.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; dp0.opt_level = 0u;
    dp2.target_air_ver = BS_SMELTER_TARGET_M40_AIR28; dp2.opt_level = 2u;
    diff_spirv_ctx_t sc0, sc2;
    p_vk_kit_spirv_ctx_t *d0 = diff_spirv_ctx_init(&sc0, &dp0) ? sc0.kit : NULL;
    p_vk_kit_spirv_ctx_t *d2 = diff_spirv_ctx_init(&sc2, &dp2) ? sc2.kit : NULL;

    int rc = 1;
    if (d0 && d2) {
        if (argc > 1) {
            rc = run_corpus_diff(&dc, d0, d2, argv[1]);
        } else {
            int fails = run_builtin_diff_suite(&dc, d0, d2);
            fails += run_negative_metal_reject_guard();
            fails += run_p6f3a_spv_asm_regress(d2);
            fails += run_p6f3b_regress(&dc, d0, d2);
            fails += run_p6f4_regress(&dc, d2);
            fails += run_agx_alloca_regress(&dc, d0, d2);
            fails += run_scaled_pull_vtx_regress(&dc, d2);
            fails += run_opkill_demote_regress(&dc, d2);
            fails += run_agx_null_check_hoist_regress(&dc, d0, d2);
            bs_smelter_stats_t s0, s2;
            p_vk_kit_spirv_get_stats(d0, &s0); p_vk_kit_spirv_get_stats(d2, &s2);
            if (s0.rejected != 0u || s2.rejected != 0u) {
                fprintf(stderr, "[FAIL] smelter_opt_diff zero_rejects: o0_rej=%u o2_rej=%u\n", s0.rejected, s2.rejected);
                fails++;
            }
            if (fails == 0) printf("TEST_DAIR_OPT_DIFF_GPU: ALL PASSED\n");
            else fprintf(stderr, "TEST_DAIR_OPT_DIFF_GPU: fails=%d\n", fails);
            rc = (fails == 0) ? 0 : 1;
        }
    }

    diff_spirv_ctx_destroy(&sc0);
    diff_spirv_ctx_destroy(&sc2);
    diff_core_destroy(&dc);
    return rc;
}
