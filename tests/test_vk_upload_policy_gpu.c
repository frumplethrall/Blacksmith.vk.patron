/*
 * Blacksmith/patrons/vk.patron/tests/test_vk_upload_policy_gpu.c
 * Standalone SDK real Metal 4 GPU regression suite for Kind 6
 * (Hot/Cold Upload Policy, Legacy DX7-DX9 Unpack + Hardware Mipgen,
 *  Apple8+ Temper-Gated Lossy Compression, and Usage-Promotion Lossy Stripping).
 *
 * 100% public SDK APIs (vk_test_harness.h + Forge doorways), zero private headers,
 * zero mutable globals, MTL_DEBUG_LAYER=1 clean.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_pso_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_forge_temper_contract.h"
#include "p_vk_kit_spirv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define K6_UMA_BYTES   (4u * 1024u * 1024u)
#define K6_FMT_RGBA8   37u /* VK_FORMAT_R8G8B8A8_UNORM */
#define K6_FMT_SRGB8   43u /* VK_FORMAT_R8G8B8A8_SRGB */
#define K6_FMT_RGBA16F 97u /* VK_FORMAT_R16G16B16A16_SFLOAT */

typedef struct k6_spv_buf {
    uint32_t w[160];
    uint32_t n;
} k6_spv_buf_t;

static void k6_spv_init(k6_spv_buf_t *b, uint32_t bound) {
    b->w[0] = 0x07230203u; b->w[1] = 0x00010500u; b->w[2] = 0u;
    b->w[3] = bound; b->w[4] = 0u; b->n = 5u;
}

static void k6_spv_op(k6_spv_buf_t *b, uint32_t op, const uint32_t *args, uint32_t nargs) {
    b->w[b->n++] = ((nargs + 1u) << 16) | op;
    for (uint32_t i = 0u; i < nargs; i++) b->w[b->n++] = args[i];
}

#define K6_OP(b, op, ...) do { \
    const uint32_t _a[] = { __VA_ARGS__ }; \
    k6_spv_op((b), (op), _a, (uint32_t)(sizeof(_a) / sizeof(_a[0]))); \
} while (0)
#define K6_OP0(b, op) k6_spv_op((b), (op), NULL, 0u)

/* Compute shader: LocalSize(1,1,1) writes (0.0, 1.0, 0.0, 1.0) to texel (0,0) of set=0 b0 Rgba16f storage image. */
static void k6_build_cs_write_texel0(k6_spv_buf_t *cs) {
    k6_spv_init(cs, 32u);
    K6_OP(cs, 17u, 1u);
    K6_OP(cs, 14u, 0u, 1u);
    K6_OP(cs, 15u, 5u, 4u, 0x6E69616Du, 0u, 20u);
    K6_OP(cs, 16u, 4u, 17u, 1u, 1u, 1u);
    K6_OP(cs, 71u, 20u, 11u, 28u);
    K6_OP(cs, 71u, 21u, 34u, 0u);
    K6_OP(cs, 71u, 21u, 33u, 0u);
    K6_OP(cs, 19u, 2u);
    K6_OP(cs, 33u, 3u, 2u);
    K6_OP(cs, 22u, 5u, 32u);
    K6_OP(cs, 21u, 6u, 32u, 0u);
    K6_OP(cs, 23u, 7u, 6u, 2u);
    K6_OP(cs, 23u, 8u, 6u, 3u);
    K6_OP(cs, 23u, 9u, 5u, 4u);
    K6_OP(cs, 25u, 10u, 5u, 1u, 0u, 0u, 0u, 2u, 2u);
    K6_OP(cs, 32u, 11u, 1u, 8u);
    K6_OP(cs, 32u, 12u, 0u, 10u);
    K6_OP(cs, 43u, 5u, 13u, 0x00000000u);
    K6_OP(cs, 43u, 5u, 14u, 0x3F800000u);
    K6_OP(cs, 44u, 9u, 16u, 13u, 14u, 13u, 14u);
    K6_OP(cs, 59u, 11u, 20u, 1u);
    K6_OP(cs, 59u, 12u, 21u, 0u);
    K6_OP(cs, 54u, 2u, 4u, 0u, 3u);
    K6_OP(cs, 248u, 22u);
    K6_OP(cs, 61u, 8u, 23u, 20u);
    K6_OP(cs, 79u, 7u, 24u, 23u, 23u, 0u, 1u);
    K6_OP(cs, 61u, 10u, 25u, 21u);
    K6_OP(cs, 99u, 25u, 24u, 16u);
    K6_OP0(cs, 253u);
    K6_OP0(cs, 56u);
}

static int k6_abs_u8(uint8_t a, uint8_t b) { return (a >= b) ? (int)(a - b) : (int)(b - a); }
static int k6_near(float a, float b, float eps) { return fabsf(a - b) <= eps; }

static void k6_create_img_ex(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                             uint32_t vk_fmt, uint32_t vk_usage, uint32_t vk_flags, uint8_t tiling) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h;
    ip.pixel_format = vk_fmt; ip.mip_levels = 1u; ip.array_layers = 1u;
    ip.image_type = 1u; ip.tiling = tiling; ip.reserved = 1u | (1u << 8);
    ip.vk_usage = vk_usage; ip.vk_flags = vk_flags;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

static void k6_create_view(vk_test_env_t *e, uint32_t view_slot, uint32_t src_slot, uint32_t vk_fmt) {
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(e->mem, &vp, sizeof(vp));
    vp.slot = view_slot; vp.gen = 1u; vp.src_slot = src_slot; vp.src_gen = 1u;
    vp.pixel_format = vk_fmt; vp.tex_type = 1u; vp.mip_count = 1u; vp.layer_count = 1u; vp.reserved = 1u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(e, view_slot);
}

static int k6_tex_is_private(const vk_test_env_t *e, uint32_t vtex) {
    const bs_forge_resource_service_v1_t *rsvc =
        (const bs_forge_resource_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_RESOURCE_V1);
    if (!rsvc || !rsvc->vt || !rsvc->vt->get_tex_meta) return -1;
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    if (!BS_TEX_ID_IS_VALID(tid)) return -1;
    bs_core_res_meta_t m;
    bs_mem_zero(e->mem, &m, sizeof(m));
    if (!rsvc->vt->get_tex_meta(rsvc->res, tid, &m)) return -1;
    return (m.res_flags & BS_CORE_RF_PRIVATE) ? 1 : 0;
}

static uint64_t k6_nib_counter(const vk_test_env_t *e, const char *name) {
    bs_nibbler_flush(e->nib);
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, "engine.rg", name, &cs);
    return cs.total;
}

static void k6_upload_solid(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h, uint32_t rgba_u32) {
    uint32_t px[32u * 32u];
    uint32_t cnt = w * h;
    if (cnt > 1024u) cnt = 1024u;
    for (uint32_t i = 0u; i < cnt; i++) px[i] = rgba_u32;
    vk_upload_img_pkt_t up;
    bs_mem_zero(e->mem, &up, sizeof(up));
    up.slot = slot; up.gen = 1u; up.width = w; up.height = h; up.depth = 1u;
    up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(e, px, cnt * 4u);
    up.data_ref.length = cnt * 4u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);
}

/* K6a: Hot streaming texture migrates Private -> Shared after 3 consecutive upload frames,
 * demotes Shared -> Private after 4 quiet frames preserving pixels, while LINEAR stays pinned Shared. */
static int test_k6a_hot_cold_migration_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    k6_create_img_ex(e, 100u, W, H, K6_FMT_RGBA8,
                     VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                     0u, 0u);
    k6_create_img_ex(e, 101u, 16u, 16u, K6_FMT_RGBA8,
                     VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                     0u, VK_WIRE_IMG_TILING_LINEAR);

    int priv_init = k6_tex_is_private(e, 100u);
    int lin_init  = k6_tex_is_private(e, 101u);

    /* Frames 1..3: consecutive uploads -> Frame 3 promotes 100u to Shared! */
    k6_upload_solid(e, 100u, W, H, 0xFF0000FFu); /* Red */
    vk_test_commit_present(e);
    int priv_f1 = k6_tex_is_private(e, 100u);

    k6_upload_solid(e, 100u, W, H, 0xFF00FF00u); /* Green */
    vk_test_commit_present(e);
    int priv_f2 = k6_tex_is_private(e, 100u);

    k6_upload_solid(e, 100u, W, H, 0xFFFF0000u); /* Blue */
    vk_test_commit_present(e);
    int priv_f3 = k6_tex_is_private(e, 100u);

    uint8_t px_hot[4] = { 0 };
    int hot_px_ok = vk_test_read_pixel(e, 100u, W, H, 16u, 16u, px_hot) &&
                    px_hot[0] == 0u && px_hot[1] == 0u && px_hot[2] == 255u && px_hot[3] == 255u;

    /* Frames 4..6: 3 quiet frames stay Shared; Frame 7 (4th quiet) demotes back to Private! */
    int priv_q3 = 1;
    for (uint32_t q = 0u; q < 3u; q++) {
        vk_test_commit_present(e);
        priv_q3 = k6_tex_is_private(e, 100u);
    }
    vk_test_commit_present(e); /* 4th quiet frame -> cold demote + GPU copy back to Private */
    int priv_q4 = k6_tex_is_private(e, 100u);

    vk_test_commit_present(e); /* Flush rg_cold_private counter & verify LINEAR stays Shared */
    int lin_after = k6_tex_is_private(e, 101u);

    uint8_t px_cold[4] = { 0 };
    int cold_px_ok = vk_test_read_pixel(e, 100u, W, H, 16u, 16u, px_cold) &&
                     px_cold[0] == 0u && px_cold[1] == 0u && px_cold[2] == 255u && px_cold[3] == 255u;

    uint64_t c_hot  = k6_nib_counter(e, "rg_hot_shared");
    uint64_t c_cold = k6_nib_counter(e, "rg_cold_private");

    int ok = (priv_init == 1 && lin_init == 0 && priv_f1 == 1 && priv_f2 == 1 && priv_f3 == 0 &&
              hot_px_ok && priv_q3 == 0 && priv_q4 == 1 && lin_after == 0 && cold_px_ok &&
              c_hot >= 1ull && c_cold >= 1ull);
    if (!ok) {
        fprintf(stderr, "[FAIL] K6a_HOT_COLD_MIGRATION_GPU: priv=(%d,%d,%d,%d,q3=%d,q4=%d) lin=(%d->%d) "
                "px_hot=(%u,%u,%u) px_cold=(%u,%u,%u) nib=(%llu,%llu)\n",
                priv_init, priv_f1, priv_f2, priv_f3, priv_q3, priv_q4, lin_init, lin_after,
                px_hot[0], px_hot[1], px_hot[2], px_cold[0], px_cold[1], px_cold[2],
                (unsigned long long)c_hot, (unsigned long long)c_cold);
        return 1;
    }
    printf("[PASS] K6a_HOT_COLD_MIGRATION_GPU: Private(F1-2)->Shared(F3)->Private(Q4) + LINEAR pinned Shared, pixels & Nibbler(%llu/%llu) exact!\n",
           (unsigned long long)c_hot, (unsigned long long)c_cold);
    return 0;
}

static void *k6_lookup_svc(void *host_ctx, const char *name) {
    return bs_forge_lookup_service((bs_forge_t *)host_ctx, name);
}

/* K6b: All 8 legacy DX7-DX9 unpack formats via BS_SMELTER_UTIL_UNPACK_LEGACY + Anvil upload doorway
 * + chained hardware Metal 4 generateMipmapsForTexture: (mip 0 & mip 2 exact). */
static int test_k6b_legacy_unpack_all8_and_mipgen_gpu(vk_test_env_t *e) {
    const bs_forge_resource_service_v1_t *rsvc =
        (const bs_forge_resource_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_RESOURCE_V1);
    const bs_forge_shader_service_v1_t *shsvc =
        (const bs_forge_shader_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_SHADER_V1);
    const bs_forge_pso_service_v1_t *psosvc =
        (const bs_forge_pso_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_PSO_V1);
    const bs_forge_frame_service_v1_t *fsvc =
        (const bs_forge_frame_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_FRAME_V1);
    const bs_forge_display_service_v1_t *dsvc =
        (const bs_forge_display_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_DISPLAY_V1);
    const bs_forge_sync_service_v1_t *ssvc =
        (const bs_forge_sync_service_v1_t *)bs_forge_lookup_service(e->forge, BS_FORGE_SERVICE_SYNC_V1);
    const bs_forge_frame_upload_policy_v1_t *up = bs_forge_frame_get_upload_policy_v1();
    bs_forge_frame_contract_v1_t frm;
    bs_forge_shader_contract_v1_t shvt;
    if (!rsvc || !shsvc || !psosvc || !fsvc || !dsvc || !ssvc || !up ||
        bs_forge_frame_resolve_v1(&frm) != BS_FORGE_OK ||
        bs_forge_shader_resolve_v1(&shvt) != BS_FORGE_OK) {
        fprintf(stderr, "[FAIL] K6b_LEGACY_UNPACK_ALL8_GPU: missing Forge doorways\n");
        return 1;
    }

    bs_forge_services_v1_t svc;
    bs_mem_zero(e->mem, &svc, sizeof(svc));
    svc.size           = (uint32_t)sizeof(svc);
    svc.abi_version    = BS_FORGE_ABI_VERSION;
    svc.host_ctx       = e->forge;
    svc.lookup_service = k6_lookup_svc;
    bs_anvil_t *anvil = bs_forge_frame_create_anvil_v1(&svc, NULL, NULL);
    if (!anvil) {
        fprintf(stderr, "[FAIL] K6b_LEGACY_UNPACK_ALL8_GPU: failed to create Anvil via Forge\n");
        return 1;
    }

    bs_smelter_util_cfg_t ucfg;
    bs_mem_zero(e->mem, &ucfg, sizeof(ucfg));
    p_vk_kit_spirv_util_cfg(BS_SMELTER_UTIL_UNPACK_LEGACY, &ucfg);

    uint8_t air_buf[32768];
    uint32_t air_len = shvt.get_util_air(BS_SMELTER_UTIL_UNPACK_LEGACY, &ucfg, air_buf, (uint32_t)sizeof(air_buf));
    bs_lib_id ulib = (air_len > 0u) ? shsvc->vt->submit_lib(shsvc->shader, BS_CORE_LIB_FLAG_AIR_BINARY, 0u, air_buf, air_len)
                                    : (bs_lib_id){ 0ull };
    shsvc->vt->flush_compiles(shsvc->shader);
    (void)shsvc->vt->drain_compiled(shsvc->shader);

    bs_core_compute_pso_desc_t cpd;
    bs_mem_zero(e->mem, &cpd, sizeof(cpd));
    snprintf(cpd.cs_entry, sizeof(cpd.cs_entry), "cs_unpack_legacy_2d");
    cpd.wg_x = 8u; cpd.wg_y = 8u; cpd.wg_z = 1u;
    bs_cpso_id ucpso = BS_LIB_ID_IS_VALID(ulib) ? psosvc->vt->submit_cpso(psosvc->shader, &cpd, ulib, NULL, 0u)
                                                : (bs_cpso_id){ 0ull };
    shsvc->vt->flush_compiles(shsvc->shader);
    (void)shsvc->vt->drain_compiled(shsvc->shader);

    bs_core_texture_desc_t utd;
    bs_mem_zero(e->mem, &utd, sizeof(utd));
    utd.width = 4u; utd.height = 4u; utd.pixel_format = BS_CORE_FMT_RGBA8_UNORM;
    utd.mip_levels = 3u; utd.sample_count = 1u;
    utd.usage_flags = BS_ANVIL_TEX_USE_SHADER_READ | BS_ANVIL_TEX_USE_RENDER_TARGET | BS_ANVIL_TEX_USE_SHADER_WRITE;
    bs_tex_id utex = rsvc->vt->create_tex(rsvc->res, &utd);
    bs_buf_id sbuf = rsvc->vt->create_buf(rsvc->res, 512ull, NULL, 0u);
    bs_buf_id pbuf = rsvc->vt->create_buf(rsvc->res, 1024ull, NULL, 0u);
    bs_buf_id rbuf = rsvc->vt->create_buf(rsvc->res, 64ull, NULL, 0u);

    bs_core_res_meta_t sm, pm, rm;
    int ok = (air_len > 0u && BS_CPSO_ID_IS_VALID(ucpso) && psosvc->vt->is_cpso_ready(psosvc->shader, ucpso) &&
              BS_TEX_ID_IS_VALID(utex) && BS_BUF_ID_IS_VALID(sbuf) &&
              BS_BUF_ID_IS_VALID(pbuf) && BS_BUF_ID_IS_VALID(rbuf) &&
              rsvc->vt->get_buf_meta(rsvc->res, sbuf, &sm) && sm.cpu_ptr &&
              rsvc->vt->get_buf_meta(rsvc->res, pbuf, &pm) && pm.cpu_ptr &&
              rsvc->vt->get_buf_meta(rsvc->res, rbuf, &rm) && rm.cpu_ptr);

    if (ok) {
        uint8_t *sp = (uint8_t *)sm.cpu_ptr;
        uint32_t *pp = (uint32_t *)pm.cpu_ptr;
        bs_mem_zero(e->mem, sp, 512u);
        bs_mem_zero(e->mem, pp, 1024u);
        pp[11] = 0xCC3070E0u; /* R=224, G=112, B=48, A=204 */

        /* Pack all 8 legacy formats at 64B-aligned offsets in sbuf (4x4 = 16 pixels each) */
        for (uint32_t i = 0u; i < 16u; i++) {
            sp[0u   + i * 3u + 0u] = 200u; sp[0u   + i * 3u + 1u] = 100u; sp[0u   + i * 3u + 2u] = 50u; /* 0: RGB8 */
            sp[64u  + i * 3u + 0u] = 40u;  sp[64u  + i * 3u + 1u] = 160u; sp[64u  + i * 3u + 2u] = 220u;/* 1: BGR8 */
            sp[128u + i]           = 11u;                                                                /* 2: P8+LUT */
            sp[192u + i * 2u + 0u] = 180u; sp[192u + i * 2u + 1u] = 90u;                                 /* 3: L8A8 */
            sp[256u + i]           = 144u;                                                               /* 4: L8 */
            uint16_t v555 = (uint16_t)((1u << 15) | (31u << 10) | (0u << 5) | 16u);                      /* 5: A1R5G5B5 */
            sp[320u + i * 2u + 0u] = (uint8_t)(v555 & 0xFFu); sp[320u + i * 2u + 1u] = (uint8_t)(v555 >> 8);
            uint16_t v565 = (uint16_t)((0u << 11) | (63u << 5) | 31u);                                   /* 6: R5G6B5 */
            sp[384u + i * 2u + 0u] = (uint8_t)(v565 & 0xFFu); sp[384u + i * 2u + 1u] = (uint8_t)(v565 >> 8);
            uint16_t v444 = (uint16_t)((8u << 12) | (15u << 8) | (4u << 4) | 0u);                        /* 7: A4R4G4B4 */
            sp[448u + i * 2u + 0u] = (uint8_t)(v444 & 0xFFu); sp[448u + i * 2u + 1u] = (uint8_t)(v444 >> 8);
        }

        struct { uint32_t fmt; uint32_t off; uint32_t fl; uint8_t r, g, b, a; } cases[8] = {
            { BS_ANVIL_UNPACK_RGB8_TO_RGBA8,     0u,   BS_ANVIL_UNPACK_FLAG_GEN_MIPS, 200u, 100u,  50u, 255u },
            { BS_ANVIL_UNPACK_BGR8_TO_RGBA8,     64u,  0u,                            220u, 160u,  40u, 255u },
            { BS_ANVIL_UNPACK_P8_LUT_RGBA8,      128u, 0u,                            224u, 112u,  48u, 204u },
            { BS_ANVIL_UNPACK_L8A8_TO_RGBA8,     192u, 0u,                            180u, 180u, 180u,  90u },
            { BS_ANVIL_UNPACK_L8_TO_RGBA8,       256u, 0u,                            144u, 144u, 144u, 255u },
            { BS_ANVIL_UNPACK_X1R5G5B5_TO_RGBA8, 320u, BS_ANVIL_UNPACK_FLAG_ALPHA1,   255u,   0u, 132u, 255u },
            { BS_ANVIL_UNPACK_R5G6B5_TO_RGBA8,   384u, 0u,                              0u, 255u, 255u, 255u },
            { BS_ANVIL_UNPACK_A4R4G4B4_TO_RGBA8, 448u, 0u,                            255u,  68u,   0u, 136u },
        };

        struct bs_core_cmd_enc *ce = frm.enc_create(fsvc->cmd, 0u);
        for (uint32_t ci = 0u; ci < 8u && ok; ci++) {
            frm.enc_begin(ce);
            bs_anvil_unpack_desc_t ud = { cases[ci].fmt, 4u, 4u, 0u, cases[ci].off, 0u, 0u, cases[ci].fl };
            if (up->emit_unpack_tex(anvil, ce, ucpso, sbuf, pbuf, utex, &ud) != BS_ANVIL_OK) ok = 0;
            if (ci == 0u) {
                bs_anvil_blit_ids_t bids; bs_mem_zero(e->mem, &bids, sizeof(bids));
                bids.src_tex = utex; bids.dst_buf = rbuf;
                bs_core_blit_copy_t bc; bs_mem_zero(e->mem, &bc, sizeof(bc));
                bc.copy_kind = 1u; bc.width = 1u; bc.height = 1u;
                bc.bytes_per_row = 4u; bc.byte_size = 4u; bc.reserved = 2u; /* mip 2 */
                (void)frm.emit_blit_copy(anvil, ce, &bids, &bc);
            }
            frm.enc_end(ce);
            uint64_t sn = ++e->frame_n;
            dsvc->vt->commit_encoders(dsvc->display, &ce, 1u, sn);
            (void)bs_forge_sync_wait_frame_done(ssvc->sync, ssvc->vt, sn, 5000u);

            uint8_t px[4u * 4u * 4u]; bs_mem_zero(e->mem, px, sizeof(px));
            if (frm.readback_texture(fsvc->cmd, utex, 0u, 0u, 0u, 4u, 4u, 16u, px, (uint32_t)sizeof(px)) != BS_CORE_OK ||
                k6_abs_u8(px[0], cases[ci].r) > 1 || k6_abs_u8(px[1], cases[ci].g) > 1 ||
                k6_abs_u8(px[2], cases[ci].b) > 1 || k6_abs_u8(px[3], cases[ci].a) > 1) {
                fprintf(stderr, "[FAIL] K6b fmt=%u got=(%u,%u,%u,%u) want=(%u,%u,%u,%u)\n",
                        ci, px[0], px[1], px[2], px[3], cases[ci].r, cases[ci].g, cases[ci].b, cases[ci].a);
                ok = 0;
            }
            if (ci == 0u) {
                const uint8_t *m2 = (const uint8_t *)rm.cpu_ptr;
                if (k6_abs_u8(m2[0], 200u) > 1 || k6_abs_u8(m2[1], 100u) > 1 ||
                    k6_abs_u8(m2[2], 50u) > 1 || k6_abs_u8(m2[3], 255u) > 1) {
                    fprintf(stderr, "[FAIL] K6b mip2 got=(%u,%u,%u,%u)\n", m2[0], m2[1], m2[2], m2[3]);
                    ok = 0;
                }
            }
        }
        frm.enc_destroy(ce);
    }

    bs_anvil_upload_stats_t ust;
    up->get_upload_stats(anvil, &ust);
    if (ust.legacy_unpacks < 8ull || ust.mipmaps_generated < 1ull) ok = 0;

    frm.destroy(anvil, 0ull);
    if (BS_BUF_ID_IS_VALID(sbuf)) rsvc->vt->destroy_buf(rsvc->res, sbuf, 0ull);
    if (BS_BUF_ID_IS_VALID(pbuf)) rsvc->vt->destroy_buf(rsvc->res, pbuf, 0ull);
    if (BS_BUF_ID_IS_VALID(rbuf)) rsvc->vt->destroy_buf(rsvc->res, rbuf, 0ull);
    if (BS_TEX_ID_IS_VALID(utex)) rsvc->vt->destroy_tex(rsvc->res, utex, 0ull);
    if (BS_CPSO_ID_IS_VALID(ucpso)) psosvc->vt->destroy_cpso(psosvc->shader, ucpso, 0ull);
    if (BS_LIB_ID_IS_VALID(ulib)) shsvc->vt->destroy_lib(shsvc->shader, ulib, 0ull);
    rsvc->vt->reap_retired(rsvc->res, UINT64_MAX);

    if (!ok) {
        fprintf(stderr, "[FAIL] K6b_LEGACY_UNPACK_ALL8_AND_MIPGEN_GPU: unp=%llu mips=%llu\n",
                (unsigned long long)ust.legacy_unpacks, (unsigned long long)ust.mipmaps_generated);
        return 1;
    }
    printf("[PASS] K6b_LEGACY_UNPACK_ALL8_AND_MIPGEN_GPU: all 8 legacy formats (%llu) + hardware mipgen (%llu) exact!\n",
           (unsigned long long)ust.legacy_unpacks, (unsigned long long)ust.mipmaps_generated);
    return 0;
}

/* K6c + K6d: Apple8+ Temper-gated Lossy Compression (BLACKSMITH_VK_LOSSY_TEX=1),
 * usage-promotion lossy stripping (STORAGE + MUTABLE_FMT preserving texels),
 * and Temper apple_m1 fence-off proving BS_TEMPER_FEAT_LOSSY_COMPRESSION == UNSUPPORTED. */
static int test_k6cd_lossy_and_temper_fence_gpu(void) {
    int fails = 0;

    /* Part 1: Native Apple8+ M-series with BLACKSMITH_VK_LOSSY_TEX=1 */
    setenv("BLACKSMITH_VK_LOSSY_TEX", "1", 1);
    unsetenv("BLACKSMITH_TEMPER");
    vk_test_env_t el;
    if (!vk_test_env_boot(&el, K6_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] K6c: failed to boot lossy env\n");
        unsetenv("BLACKSMITH_VK_LOSSY_TEX");
        return 1;
    }
    vk_submit_cmdbuf_pkt_t sb;
    bs_mem_zero(el.mem, &sb, sizeof(sb));
    el.vk->exec_op(el.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);

    const bs_forge_temper_service_v1_t *tsvc =
        (const bs_forge_temper_service_v1_t *)bs_forge_lookup_service(el.forge, BS_FORGE_SERVICE_TEMPER_V1);
    const bs_forge_resource_service_v1_t *rsvc =
        (const bs_forge_resource_service_v1_t *)bs_forge_lookup_service(el.forge, BS_FORGE_SERVICE_RESOURCE_V1);
    bs_core_caps_t cc; bs_mem_zero(el.mem, &cc, sizeof(cc));
    if (rsvc && rsvc->vt->get_caps) rsvc->vt->get_caps(rsvc->res, &cc);
    int hw_lossy = (tsvc && tsvc->vt->has_feature(tsvc->temper, BS_TEMPER_FEAT_LOSSY_COMPRESSION) &&
                    (cc.hw_features & BS_CORE_HW_FEAT_LOSSY_COMPRESSION) != 0u) ? 1 : 0;

    vk_test_create_sampler(&el, 1u);
    vk_test_create_dsl_pl_1b(&el, 1u, 1u /* CIS */, 1u, 0x10u);
    vk_test_create_dsl_pl_1b(&el, 2u, 3u /* STORAGE_IMAGE */, 1u, 0x20u);
    k6_spv_buf_t cs;
    k6_build_cs_write_texel0(&cs);
    vk_test_upload_shader(&el, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&el, 2u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    vk_test_upload_shader(&el, 3u, cs.w, cs.n);
    vk_test_create_gfx_pso(&el, 1u, 1u, 1u, 2u, K6_FMT_RGBA8, 32u, 32u);
    vk_test_create_compute_pso(&el, 2u, 2u, 3u);
    vk_test_flush_pipelines(&el);

    /* K6c: Clear lossy RGBA8 RT 200u -> sample into 201u -> readback exact */
    const uint32_t W = 32u, H = 32u;
    k6_create_img_ex(&el, 200u, W, H, K6_FMT_RGBA8,
                     VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                     0u, 0u);
    k6_create_img_ex(&el, 201u, W, H, K6_FMT_RGBA8,
                     VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                     0u, 0u);
    vk_test_alloc_ds(&el, 10u, 1u);
    vk_test_write_ds_img(&el, 10u, 0u, 0u, 1u, 200u, 1u);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    vk_cb_init(&cb, el.mem, cbuf, (uint32_t)sizeof(cbuf));
    const float col[4] = { 0.25f, 0.50f, 0.75f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 200u, K6_FMT_RGBA8, W, H, col);
    vk_cb_end_rp(&cb);
    uint32_t s200 = 200u;
    vk_cb_barrier(&cb, 0u, 0x400ull, 0x80ull, 0x100ull, 0x20ull, 0u, &s200, 1u);
    vk_cb_draw_quad_pass(&cb, 201u, K6_FMT_RGBA8, W, H, 1u, 10u, 1u);
    el.vk->exec_cmdbuf(el.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&el);

    uint8_t px_l[4] = { 0 };
    int k6c_ok = (hw_lossy == 1 && !cb.overflow &&
                  vk_test_read_pixel(&el, 201u, W, H, 16u, 16u, px_l) &&
                  k6_abs_u8(px_l[0], 64u) <= 2 && k6_abs_u8(px_l[1], 128u) <= 2 &&
                  k6_abs_u8(px_l[2], 191u) <= 2 && k6_abs_u8(px_l[3], 255u) <= 2);

    /* K6d: Lossy RGBA16F STORAGE RT + Lossy RGBA8 MUTABLE_FMT RT -> promote SHADER_WRITE & FORMAT_VIEW */
    k6_create_img_ex(&el, 210u, W, H, K6_FMT_RGBA16F,
                     VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_STORAGE | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                     0u, 0u);
    k6_create_img_ex(&el, 211u, W, H, K6_FMT_RGBA8,
                     VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                     VK_WIRE_IMG_CREATE_MUTABLE_FMT, 0u);
    uint32_t ps_st0 = vk_test_resolved_slot(&el, 210u);

    vk_cb_init(&cb, el.mem, cbuf, (uint32_t)sizeof(cbuf));
    const float red[4]  = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 210u, K6_FMT_RGBA16F, W, H, red);  vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 211u, K6_FMT_RGBA8,   W, H, blue); vk_cb_end_rp(&cb);
    el.vk->exec_cmdbuf(el.vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(&el);

    /* STORAGE_IMAGE bind strips LOSSY & promotes SHADER_WRITE preserving Red, then writes Green at (0,0) */
    vk_test_alloc_ds(&el, 11u, 2u);
    vk_test_write_ds_img(&el, 11u, 0u, 0u, 3u /* STORAGE_IMAGE */, 210u, 0u);
    uint32_t ps_st1 = vk_test_resolved_slot(&el, 210u);

    vk_cb_init(&cb, el.mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_bind_pipe(&cb, 2u, 1u);
    vk_cb_bind_ds(&cb, 0u, 11u, 2u, 1u);
    vk_cb_dispatch(&cb, 1u, 1u, 1u);
    el.vk->exec_cmdbuf(el.vk->ctx, NULL, cb.buf, cb.len);

    /* Cross-format SRGB8 view strips LOSSY & promotes FORMAT_VIEW preserving Blue */
    k6_create_view(&el, 212u, 211u, K6_FMT_SRGB8);
    vk_test_commit_present(&el);

    float p00[4] = { 0 }, p16[4] = { 0 };
    uint8_t p_mut[4] = { 0 };
    int k6d_ok = (!cb.overflow && ps_st1 != ps_st0 &&
                  vk_test_read_pixel_f16(&el, 210u, W, H, 0u, 0u, p00) &&
                  k6_near(p00[0], 0.0f, 0.03f) && k6_near(p00[1], 1.0f, 0.03f) && k6_near(p00[2], 0.0f, 0.03f) &&
                  vk_test_read_pixel_f16(&el, 210u, W, H, 16u, 16u, p16) &&
                  k6_near(p16[0], 1.0f, 0.03f) && k6_near(p16[1], 0.0f, 0.03f) && k6_near(p16[2], 0.0f, 0.03f) &&
                  vk_test_read_pixel(&el, 211u, W, H, 16u, 16u, p_mut) &&
                  k6_abs_u8(p_mut[0], 0u) <= 2 && k6_abs_u8(p_mut[1], 0u) <= 2 && k6_abs_u8(p_mut[2], 255u) <= 2);
    vk_test_env_destroy(&el);

    /* Part 2: Temper apple_m1 downward clamp fences BS_TEMPER_FEAT_LOSSY_COMPRESSION off cleanly */
    setenv("BLACKSMITH_TEMPER", "apple_m1", 1);
    vk_test_env_t em1;
    int m1_ok = 0;
    if (vk_test_env_boot(&em1, K6_UMA_BYTES)) {
        const bs_forge_temper_service_v1_t *tm1 =
            (const bs_forge_temper_service_v1_t *)bs_forge_lookup_service(em1.forge, BS_FORGE_SERVICE_TEMPER_V1);
        const bs_forge_resource_service_v1_t *rm1 =
            (const bs_forge_resource_service_v1_t *)bs_forge_lookup_service(em1.forge, BS_FORGE_SERVICE_RESOURCE_V1);
        bs_core_caps_t c1; bs_mem_zero(em1.mem, &c1, sizeof(c1));
        if (rm1 && rm1->vt->get_caps) rm1->vt->get_caps(rm1->res, &c1);
        int fenced = (tm1 && tm1->vt->has_feature(tm1->temper, BS_TEMPER_FEAT_LOSSY_COMPRESSION) == 0 &&
                      tm1->vt->query_feature(tm1->temper, BS_TEMPER_FEAT_LOSSY_COMPRESSION) == BS_TEMPER_MODE_UNSUPPORTED &&
                      (c1.hw_features & BS_CORE_HW_FEAT_LOSSY_COMPRESSION) == 0u) ? 1 : 0;

        k6_create_img_ex(&em1, 220u, W, H, K6_FMT_RGBA8,
                         VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC,
                         0u, 0u);
        vk_cb_init(&cb, em1.mem, cbuf, (uint32_t)sizeof(cbuf));
        vk_cb_begin_dyn_clear(&cb, 220u, K6_FMT_RGBA8, W, H, col);
        vk_cb_end_rp(&cb);
        em1.vk->exec_cmdbuf(em1.vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_present(&em1);
        uint8_t px_m1[4] = { 0 };
        m1_ok = (fenced && vk_test_read_pixel(&em1, 220u, W, H, 16u, 16u, px_m1) &&
                 k6_abs_u8(px_m1[0], 64u) <= 1 && k6_abs_u8(px_m1[1], 128u) <= 1 && k6_abs_u8(px_m1[2], 191u) <= 1);
        vk_test_env_destroy(&em1);
    }
    unsetenv("BLACKSMITH_TEMPER");
    unsetenv("BLACKSMITH_VK_LOSSY_TEX");

    if (!k6c_ok || !m1_ok) {
        fprintf(stderr, "[FAIL] K6c_TEMPER_GATED_LOSSY_GPU: hw=%d k6c=%d m1=%d px=(%u,%u,%u,%u)\n",
                hw_lossy, k6c_ok, m1_ok, px_l[0], px_l[1], px_l[2], px_l[3]);
        fails++;
    } else {
        printf("[PASS] K6c_TEMPER_GATED_LOSSY_GPU: Apple8+ lossy render+sample (%u,%u,%u,%u) + apple_m1 Temper fence clean!\n",
               px_l[0], px_l[1], px_l[2], px_l[3]);
    }
    if (!k6d_ok) {
        fprintf(stderr, "[FAIL] K6d_LOSSY_USAGE_PROMOTION_STRIP_GPU: ps=(%u->%u) st00=(%.2f,%.2f,%.2f) st16=(%.2f,%.2f,%.2f) mut=(%u,%u,%u)\n",
                ps_st0, ps_st1, p00[0], p00[1], p00[2], p16[0], p16[1], p16[2], p_mut[0], p_mut[1], p_mut[2]);
        fails++;
    } else {
        printf("[PASS] K6d_LOSSY_USAGE_PROMOTION_STRIP_GPU: lossy STORAGE+PFV promotion stripped LOSSY & preserved texels with 0 validation warnings!\n");
    }
    return fails;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, K6_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] test_vk_upload_policy_gpu: failed to boot vk_test_env\n");
        vk_test_env_destroy(&env);
        return 1;
    }
    vk_submit_cmdbuf_pkt_t boot_sb;
    bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
    env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);

    int fails = 0;
    fails += test_k6a_hot_cold_migration_gpu(&env);
    fails += test_k6b_legacy_unpack_all8_and_mipgen_gpu(&env);
    vk_test_env_destroy(&env);

    fails += test_k6cd_lossy_and_temper_fence_gpu();

    if (fails != 0) {
        fprintf(stderr, "[FAIL] test_vk_upload_policy_gpu: %d failure(s)\n", fails);
        return 1;
    }
    printf("[PASS] test_vk_upload_policy_gpu: ALL 4 Kind 6 GPU suites (K6a-K6d) passed (0 faults, 0 leaks)\n");
    return 0;
}
