/*
 * patrons/vk.patron/tests/test_vk_mrt_discard_gpu.c
 * Permanent AIR + live Metal 4 GPU regression suite for Slice #1 (Cyberpunk 2077
 * black foliage/debris patches on Apple Silicon AGX):
 *   - AIR structural invariants (air-validate == 0, coalesced single epilog discard,
 *     zero air.simd_any branchless guarded sample_grad, immediate discard on SSBO FS,
 *     and void/depth-only epilog routing).
 *   - M1: 4-RT MRT (RGB10A2 / RGB10A2 / RGBA8 / RG16F) with 3x inlined demote_cond
 *         and 5 implicit samples (incl. Bias=-1.0) preserves pre-cleared background
 *         on all 3 demote paths while shading kept pixels.
 *   - M2: Side-effecting SSBO + OpIsHelperInvocationEXT shader preserves immediate
 *         air.discard_fragment() so demoted lanes suppress SSBO stores and live lanes
 *         observe helperInvocationEXT() == false.
 *   - M3: Void/depth-only FS with 2x OpDemoteToHelperInvocation coalesces to a single
 *         epilog discard and leaves depth untouched on demoted pixels.
 *   - M4: Branchless repaired-gradient sample_grad selects exact mip 3 (unbiased) and
 *         mip 2 (Bias=-1.0) on a 7-level mipmapped 2D texture.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "vk_mrt_discard_spv_fixtures.h"
#include "p_vk_kit_spirv.h"
#include "bs_bellows_os.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_shader_contract.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MRT_UMA_BYTES  (8u * 1024u * 1024u)
#define MRT_DIM        64u
#define MRT_FMT_RGBA8  37u  /* VK_FORMAT_R8G8B8A8_UNORM */
#define MRT_FMT_10A2   64u  /* VK_FORMAT_A2B10G10R10_UNORM_PACK32 */
#define MRT_FMT_RG16F  83u  /* VK_FORMAT_R16G16_SFLOAT */
#define MRT_FMT_D32F   126u /* VK_FORMAT_D32_SFLOAT */
#define MRT_DT_CIS     1u   /* VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER */
#define MRT_DT_SSBO    7u   /* VK_DESCRIPTOR_TYPE_STORAGE_BUFFER */
#define MRT_RT_USAGE   (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                        VK_WIRE_IMG_USAGE_TRANSFER_SRC)
#define MRT_TEX_USAGE  (VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST)
#define MRT_DS_USAGE   (VK_WIRE_IMG_USAGE_DEPTH_ATT | VK_WIRE_IMG_USAGE_SAMPLED)

static uint32_t count_call_substr(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0u;
    uint32_t cnt = 0u;
    size_t nlen = strlen(needle);
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) {
        const char *ls = p;
        while (ls > hay && ls[-1] != '\n') ls--;
        if (strncmp(ls, "declare ", 8u) != 0) cnt++;
        p += nlen;
    }
    return cnt;
}

typedef struct air_tools {
    char air_validate[512];
    char air_opt[512];
} air_tools_t;

static int resolve_air_tools(air_tools_t *t) {
    const char *const argv[] = { "/usr/bin/xcrun", "--find", "metal", NULL };
    char out[512];
    size_t len = 0u;
    if (bs_os_run_capture(argv, 0u, out, sizeof(out), &len) != 0 || len == 0u) return 0;
    while (len > 0u && (out[len - 1u] == '\n' || out[len - 1u] == '\r')) out[--len] = '\0';
    char *slash = strrchr(out, '/');
    if (!slash) return 0;
    *slash = '\0';
    snprintf(t->air_validate, sizeof(t->air_validate), "%s/air-validate", out);
    snprintf(t->air_opt,      sizeof(t->air_opt),      "%s/air-opt",      out);
    return 1;
}

static int run_air_validate_and_disasm(const air_tools_t *tools,
                                       const uint8_t *mtlb, uint32_t mlen,
                                       char *out_ll, size_t out_cap) {
    if (!tools || !mtlb || mlen < 20u || !out_ll || out_cap < 64u) return 0;
    out_ll[0] = '\0';
    char mpath[256];
    if (bs_os_write_temp_file("/tmp/bs_mrt_disc_mtlb_", mtlb, mlen, mpath, sizeof(mpath)) != 0) return 0;
    const char *const vargv[] = { tools->air_validate, mpath, NULL };
    char vout[512];
    size_t vlen = 0u;
    int vrc = bs_os_run_capture(vargv, 0u, vout, sizeof(vout), &vlen);
    (void)bs_os_unlink(mpath);
    if (vrc != 0) {
        fprintf(stderr, "  [air-validate FAIL rc=%d] %s\n", vrc, vout);
        return 0;
    }

    const uint8_t *bc = NULL;
    uint32_t bc_sz = 0u;
    for (uint32_t i = 0u; i + 20u <= mlen; i++) {
        if (mtlb[i] == 0xDEu && mtlb[i + 1u] == 0xC0u &&
            mtlb[i + 2u] == 0x17u && mtlb[i + 3u] == 0x0Bu) {
            uint32_t off = 0u, sz = 0u;
            (void)bs_mem_copy(NULL, &off, 4u, mtlb + i + 8u, 4u);
            (void)bs_mem_copy(NULL, &sz,  4u, mtlb + i + 12u, 4u);
            if (off <= mlen && sz <= mlen && i + off + sz <= mlen) {
                bc = mtlb + i + off;
                bc_sz = sz;
                break;
            }
        }
    }
    if (!bc || bc_sz < 16u) return 0;
    char bpath[256];
    if (bs_os_write_temp_file("/tmp/bs_mrt_disc_bc_", bc, bc_sz, bpath, sizeof(bpath)) != 0) return 0;
    const char *const dargv[] = { tools->air_opt, "-S", bpath, "-o", "-", NULL };
    size_t dlen = 0u;
    int drc = bs_os_run_capture(dargv, 0u, out_ll, out_cap, &dlen);
    (void)bs_os_unlink(bpath);
    return (drc == 0 && dlen > 0u);
}

static void *mrt_lookup_svc(void *ctx, const char *name) {
    return bs_forge_lookup_service((bs_forge_t *)ctx, name);
}

static int compile_and_disasm_fs(const vk_test_env_t *e, const air_tools_t *tools,
                                 p_vk_kit_spirv_ctx_t *kctx,
                                 const uint32_t *words, uint32_t nwords,
                                 uint32_t argbuf_mask,
                                 const p_vk_kit_spirv_bind_entry_t *bm, uint32_t bm_cnt,
                                 uint8_t *air, uint32_t air_cap,
                                 char *ll, size_t ll_cap) {
    p_vk_kit_spirv_stage_req_t req;
    bs_mem_zero(e->mem, &req, sizeof(req));
    req.words           = words;
    req.word_count      = nwords;
    req.stage           = BS_SMELTER_STAGE_FS;
    req.argbuf_set_mask = argbuf_mask;
    req.bind_map        = bm;
    req.bind_map_count  = bm_cnt;
    req.robust_flags    = BS_SMELTER_ROBUST_NULL_TEX;
    bs_smelter_artifact_t art;
    bs_mem_zero(e->mem, &art, sizeof(art));
    int rc = p_vk_kit_spirv_compile_stage(kctx, &req, air, air_cap, &art);
    if (rc != BS_SMELTER_OK) {
        fprintf(stderr, "  [compile FAIL rc=%d]\n", rc);
        return 0;
    }
    return run_air_validate_and_disasm(tools, air, art.byte_len, ll, ll_cap);
}

static int test_air_invariants(const vk_test_env_t *e) {
    air_tools_t tools;
    bs_mem_zero(e->mem, &tools, sizeof(tools));
    if (!resolve_air_tools(&tools)) {
        fprintf(stderr, "[FAIL] AIR_INV: resolve_air_tools (xcrun --find metal)\n");
        return 1;
    }
    bs_forge_services_v1_t svc;
    bs_mem_zero(e->mem, &svc, sizeof(svc));
    svc.host_ctx       = e->forge;
    svc.lookup_service = mrt_lookup_svc;
    bs_smelter_deps_t sdeps;
    bs_mem_zero(e->mem, &sdeps, sizeof(sdeps));
    sdeps.mem            = e->mem;
    sdeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR29;
    sdeps.opt_level      = 2u;
    sdeps.flags          = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    bs_smelter_ctx_t *smelter = NULL;
    bs_forge_shader_contract_v1_t sh_vt;
    bs_mem_zero(e->mem, &sh_vt, sizeof(sh_vt));
    if (bs_forge_shader_create_smelter_v1(&svc, &sdeps, &smelter, &sh_vt) != BS_FORGE_OK || !smelter) {
        fprintf(stderr, "[FAIL] AIR_INV: bs_forge_shader_create_smelter_v1\n");
        return 1;
    }
    p_vk_kit_spirv_deps_t kdeps;
    bs_mem_zero(e->mem, &kdeps, sizeof(kdeps));
    kdeps.mem            = e->mem;
    kdeps.smelter        = smelter;
    kdeps.shader_vt      = &sh_vt;
    kdeps.target_air_ver = BS_SMELTER_TARGET_M40_AIR29;
    kdeps.opt_level      = 2u;
    kdeps.flags          = BS_SMELTER_CTX_FLAG_STRICT_VERIFY;
    p_vk_kit_spirv_ctx_t *kctx = p_vk_kit_spirv_ctx_create(&kdeps);
    if (!kctx) {
        sh_vt.ctx_destroy(smelter);
        fprintf(stderr, "[FAIL] AIR_INV: p_vk_kit_spirv_ctx_create\n");
        return 1;
    }

    uint8_t *air = (uint8_t *)bs_mem_host_alloc(e->mem, 262144u, 16u);
    char    *ll  = (char *)bs_mem_host_alloc(e->mem, 524288u, 16u);
    int fail = (air == NULL || ll == NULL);

    /* M1 AIR: 3x inlined demote_cond -> 1 discard; 5 implicit samples -> 0 simd_any, >=5 sample_grad */
    if (!fail) {
        p_vk_kit_spirv_bind_entry_t bm[8];
        bs_mem_zero(e->mem, bm, sizeof(bm));
        for (uint32_t i = 0u; i < 4u; i++) {
            bm[i * 2u].set          = 0u;
            bm[i * 2u].kind         = 1u; /* texture */
            bm[i * 2u].binding      = i;
            bm[i * 2u].flags        = P_VK_BIND_FLAG_ARGBUF;
            bm[i * 2u].msl_idx      = (uint16_t)(i * 2u);
            bm[i * 2u + 1u].set     = 0u;
            bm[i * 2u + 1u].kind    = 2u; /* sampler */
            bm[i * 2u + 1u].binding = i;
            bm[i * 2u + 1u].flags   = P_VK_BIND_FLAG_ARGBUF;
            bm[i * 2u + 1u].msl_idx = (uint16_t)(i * 2u + 1u);
        }
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM1Mrt4Spv, (uint32_t)(sizeof(kMrtFsM1Mrt4Spv) / 4u),
                                       1u, bm, 8u, air, 262144u, ll, 524288u);
        uint32_t disc = count_call_substr(ll, "call void @air.discard_fragment(");
        uint32_t sany = count_call_substr(ll, "air.simd_any");
        uint32_t sgrd = count_call_substr(ll, "@air.sample_texture_2d_grad.");
        uint32_t simp = count_call_substr(ll, "@air.sample_texture_2d.v4f32");
        uint32_t iop  = count_call_substr(ll, "@air.interpolate_offset_perspective.");
        const char *p_qsh = strstr(ll, "@air.quad_shuffle_xor.u.i32(");
        const char *p_iop = strstr(ll, "@air.interpolate_offset_perspective.");
        const char *p_br  = p_qsh ? strstr(p_qsh, "br i1 ") : NULL;
        int guarded = (p_br != NULL && p_iop != NULL && p_br < p_iop);
        if (!ok || disc != 1u || sany != 0u || sgrd != 5u || simp != 0u || iop != 4u || !guarded) {
            fprintf(stderr, "[FAIL] M1_AIR: ok=%d disc=%u(exp 1) simd_any=%u(exp 0) grad=%u(exp 5) imp=%u(exp 0) iop=%u(exp 4) guarded=%d\n",
                    ok, disc, sany, sgrd, simp, iop, guarded);
            fail = 1;
        } else {
            printf("[PASS] M1_AIR: air-validate=0 discard=%u simd_any=%u sample_grad=%u sample_imp=%u interp_off=%u(branch-guarded)\n",
                   disc, sany, sgrd, simp, iop);
        }
    }

    /* M2 AIR: SSBO write preserves immediate discard BEFORE air.simd_is_helper_thread */
    if (!fail) {
        p_vk_kit_spirv_bind_entry_t bm[1];
        bs_mem_zero(e->mem, bm, sizeof(bm));
        bm[0].set = 0u; bm[0].binding = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u;
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM2SsboSpv, (uint32_t)(sizeof(kMrtFsM2SsboSpv) / 4u),
                                       1u, bm, 1u, air, 262144u, ll, 524288u);
        const char *p_disc = strstr(ll, "call void @air.discard_fragment(");
        const char *p_help = strstr(ll, "call i1 @air.simd_is_helper_thread(");
        if (!ok || !p_disc || !p_help || p_disc >= p_help) {
            fprintf(stderr, "[FAIL] M2_AIR: ok=%d p_disc=%p p_help=%p (immediate discard must precede helper query)\n",
                    ok, (const void *)p_disc, (const void *)p_help);
            fail = 1;
        } else {
            printf("[PASS] M2_AIR: air-validate=0 immediate discard precedes helper query (SSBO side-effect preserved)\n");
        }
    }

    /* M3 AIR: void/depth-only FS with 2x demote_cond coalesces to single epilog discard */
    if (!fail) {
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM3VoidSpv, (uint32_t)(sizeof(kMrtFsM3VoidSpv) / 4u),
                                       0u, NULL, 0u, air, 262144u, ll, 524288u);
        uint32_t disc = count_call_substr(ll, "call void @air.discard_fragment(");
        if (!ok || disc != 1u) {
            fprintf(stderr, "[FAIL] M3_AIR: ok=%d disc=%u(exp 1)\n", ok, disc);
            fail = 1;
        } else {
            printf("[PASS] M3_AIR: air-validate=0 void/depth-only FS coalesced discard=%u\n", disc);
        }
    }

    /* M4 AIR: 2 implicit texture samples -> 0 simd_any, 2 sample_grad, 0 sample_imp */
    if (!fail) {
        p_vk_kit_spirv_bind_entry_t bm[2];
        bs_mem_zero(e->mem, bm, sizeof(bm));
        bm[0].set = 0u; bm[0].kind = 1u; bm[0].binding = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u;
        bm[1].set = 0u; bm[1].kind = 2u; bm[1].binding = 0u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 1u;
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM4MipSpv, (uint32_t)(sizeof(kMrtFsM4MipSpv) / 4u),
                                       1u, bm, 2u, air, 262144u, ll, 524288u);
        uint32_t sany = count_call_substr(ll, "air.simd_any");
        uint32_t sgrd = count_call_substr(ll, "@air.sample_texture_2d_grad.");
        uint32_t simp = count_call_substr(ll, "@air.sample_texture_2d.v4f32");
        if (!ok || sany != 0u || sgrd != 2u || simp != 0u) {
            fprintf(stderr, "[FAIL] M4_AIR: ok=%d simd_any=%u(exp 0) grad=%u(exp 2) imp=%u(exp 0)\n",
                    ok, sany, sgrd, simp);
            fail = 1;
        } else {
            printf("[PASS] M4_AIR: air-validate=0 simd_any=%u sample_grad=%u sample_imp=%u\n",
                   sany, sgrd, simp);
        }
    }

    /* M5a AIR: subgroup + demote (zero SSBO/helper query) must emit immediate discard BEFORE simd_ballot/simd_sum */
    if (!fail) {
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM5SubgroupSpv, (uint32_t)(sizeof(kMrtFsM5SubgroupSpv) / 4u),
                                       0u, NULL, 0u, air, 262144u, ll, 524288u);
        const char *p_disc = strstr(ll, "call void @air.discard_fragment(");
        const char *p_bal  = strstr(ll, "@air.simd_ballot.");
        const char *p_sum  = strstr(ll, "@air.simd_sum.");
        if (!ok || !p_disc || !p_bal || !p_sum || p_disc >= p_bal || p_disc >= p_sum) {
            fprintf(stderr, "[FAIL] M5a_AIR: ok=%d disc=%p bal=%p sum=%p (immediate discard must precede subgroup ops)\n",
                    ok, (const void *)p_disc, (const void *)p_bal, (const void *)p_sum);
            fail = 1;
        } else {
            printf("[PASS] M5a_AIR: air-validate=0 immediate discard precedes simd_ballot & simd_sum (zero SSBO)\n");
        }
    }

    /* M5b AIR: OpIsHelperInvocationEXT + demote (zero SSBO/subgroup) must emit immediate discard BEFORE simd_is_helper_thread */
    if (!fail) {
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM5HelperSpv, (uint32_t)(sizeof(kMrtFsM5HelperSpv) / 4u),
                                       0u, NULL, 0u, air, 262144u, ll, 524288u);
        const char *p_disc = strstr(ll, "call void @air.discard_fragment(");
        const char *p_help = strstr(ll, "call i1 @air.simd_is_helper_thread(");
        if (!ok || !p_disc || !p_help || p_disc >= p_help) {
            fprintf(stderr, "[FAIL] M5b_AIR: ok=%d disc=%p help=%p (immediate discard must precede helper query without SSBO)\n",
                    ok, (const void *)p_disc, (const void *)p_help);
            fail = 1;
        } else {
            printf("[PASS] M5b_AIR: air-validate=0 immediate discard precedes helper query (zero SSBO)\n");
        }
    }

    /* M6 AIR: direct FS input v_uv sample_2d -> branch-guarded 4x air.interpolate_offset_perspective, 0 simd_any */
    if (!fail) {
        p_vk_kit_spirv_bind_entry_t bm[2];
        bs_mem_zero(e->mem, bm, sizeof(bm));
        bm[0].set = 0u; bm[0].kind = 1u; bm[0].binding = 0u; bm[0].flags = P_VK_BIND_FLAG_ARGBUF; bm[0].msl_idx = 0u;
        bm[1].set = 0u; bm[1].kind = 2u; bm[1].binding = 0u; bm[1].flags = P_VK_BIND_FLAG_ARGBUF; bm[1].msl_idx = 1u;
        int ok = compile_and_disasm_fs(e, &tools, kctx, kMrtFsM6MergedSpv, (uint32_t)(sizeof(kMrtFsM6MergedSpv) / 4u),
                                       1u, bm, 2u, air, 262144u, ll, 524288u);
        uint32_t sany = count_call_substr(ll, "air.simd_any");
        uint32_t sgrd = count_call_substr(ll, "@air.sample_texture_2d_grad.");
        uint32_t simp = count_call_substr(ll, "@air.sample_texture_2d.v4f32");
        uint32_t iop  = count_call_substr(ll, "@air.interpolate_offset_perspective.");
        const char *p_qsh = strstr(ll, "@air.quad_shuffle_xor.u.i32(");
        const char *p_iop = strstr(ll, "@air.interpolate_offset_perspective.");
        const char *p_br  = p_qsh ? strstr(p_qsh, "br i1 ") : NULL;
        int guarded = (p_br != NULL && p_iop != NULL && p_br < p_iop);
        if (!ok || sany != 0u || sgrd != 1u || simp != 0u || iop != 4u || !guarded) {
            fprintf(stderr, "[FAIL] M6_AIR: ok=%d simd_any=%u grad=%u imp=%u iop=%u guarded=%d\n",
                    ok, sany, sgrd, simp, iop, guarded);
            fail = 1;
        } else {
            printf("[PASS] M6_AIR: air-validate=0 simd_any=%u sample_grad=%u interp_off=%u(branch-guarded)\n",
                   sany, sgrd, iop);
        }
    }

    if (air) bs_mem_host_free(e->mem, air);
    if (ll)  bs_mem_host_free(e->mem, ll);
    p_vk_kit_spirv_ctx_destroy(kctx);
    sh_vt.ctx_destroy(smelter);
    return fail;
}

static void mrt_create_img_mips(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                                uint32_t mips, uint32_t vk_fmt, uint32_t vk_usage) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot         = slot;
    ip.gen          = 1u;
    ip.width        = w;
    ip.height       = h;
    ip.pixel_format = vk_fmt;
    ip.mip_levels   = mips;
    ip.array_layers = 1u;
    ip.image_type   = 1u;
    ip.reserved     = 1u | (1u << 8);
    ip.vk_usage     = vk_usage;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

static void mrt_upload_img_mip(vk_test_env_t *e, uint32_t slot, uint32_t mip,
                               uint32_t w, uint32_t h, const uint32_t *rgba) {
    uint32_t bytes = w * h * 4u;
    vk_upload_img_pkt_t up;
    bs_mem_zero(e->mem, &up, sizeof(up));
    up.slot            = slot;
    up.gen             = 1u;
    up.width           = w;
    up.height          = h;
    up.depth           = 1u;
    up.mip_level       = mip;
    up.layer_count     = 1u;
    up.aspect_mask     = 1u;
    up.data_ref.offset = vk_test_uma_stage(e, rgba, bytes);
    up.data_ref.length = bytes;
    e->vk->exec_op(e->vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);
}

static void mrt_create_sampler(vk_test_env_t *e, uint32_t slot, uint32_t addr_mode, float max_lod) {
    vk_create_sampler_pkt_t sp;
    bs_mem_zero(e->mem, &sp, sizeof(sp));
    sp.slot        = slot;
    sp.gen         = 1u;
    sp.has_ci      = 1u;
    sp.mag_filter  = 0u; /* NEAREST */
    sp.min_filter  = 0u; /* NEAREST */
    sp.mipmap_mode = 0u; /* NEAREST */
    sp.addr_u      = addr_mode;
    sp.addr_v      = addr_mode;
    sp.addr_w      = addr_mode;
    sp.min_lod     = 0.0f;
    sp.max_lod     = max_lod;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);
    if (e->tracked_smp_cnt < 64u) e->tracked_smps[e->tracked_smp_cnt++] = slot;
}

static void mrt_create_dsl_pl_nb(vk_test_env_t *e, uint32_t id, uint32_t nbind, uint32_t desc_type) {
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[4]; } dsl;
    bs_mem_zero(e->mem, &dsl, sizeof(dsl));
    dsl.h.dsl_id     = id;
    dsl.h.decl_count = nbind;
    for (uint32_t i = 0u; i < nbind && i < 4u; i++) {
        dsl.d[i].binding     = i;
        dsl.d[i].desc_type   = desc_type;
        dsl.d[i].count       = 1u;
        dsl.d[i].stage_flags = VK_WIRE_STAGE_FRAGMENT_BIT;
    }
    uint32_t dsz = (uint32_t)(sizeof(vk_wire_dsl_hdr_t) + nbind * sizeof(vk_wire_dsl_decl_t));
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op              = VK_DS_CTRL_CREATE_DSL;
    dc.id0             = id;
    dc.data_ref.offset = vk_test_uma_stage(e, &dsl, dsz);
    dc.data_ref.length = dsz;
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl;
    bs_mem_zero(e->mem, &pl, sizeof(pl));
    pl.pl_id = id;
    pl.set_count = 1u;
    pl.dsl_ids[0] = id;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op              = VK_DS_CTRL_CREATE_PL;
    dc.id0             = id;
    dc.data_ref.offset = vk_test_uma_stage(e, &pl, (uint32_t)sizeof(pl));
    dc.data_ref.length = (uint32_t)sizeof(pl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
}

static void mrt_create_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                           uint32_t vs_mod, uint32_t fs_mod,
                           uint32_t color_cnt, const uint32_t *color_fmts,
                           int depth_test, int depth_write) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id       = pso_id;
    gp.pl_id          = pl_id;
    gp.vs_mod_id      = vs_mod;
    gp.fs_mod_id      = fs_mod;
    gp.topology       = 3u;
    gp.sample_count   = 1u;
    gp.dyn_state_mask = 3u;
    gp.has_vp         = 1u;
    gp.vp_w           = (float)MRT_DIM;
    gp.vp_h           = (float)MRT_DIM;
    gp.vp_max_z       = 1.0f;
    gp.has_sc         = 1u;
    gp.sc_w           = MRT_DIM;
    gp.sc_h           = MRT_DIM;
    gp.has_dyn_ren    = 1u;
    gp.dyn_color_count = color_cnt;
    gp.has_blend      = (color_cnt > 0u) ? 1u : 0u;
    gp.blend_att_count = color_cnt;
    for (uint32_t i = 0u; i < color_cnt; i++) {
        gp.dyn_color_formats[i]          = color_fmts[i];
        gp.blend_atts[i].color_write_mask = 0xFu;
    }
    if (depth_test || depth_write) {
        gp.has_ds             = 1u;
        gp.depth_test_enable  = depth_test ? 1u : 0u;
        gp.depth_write_enable = depth_write ? 1u : 0u;
        gp.depth_compare_op   = 1u; /* VK_COMPARE_OP_LESS */
    }
    vk_test_create_gfx_pso_desc(e, &gp);
}

static uint32_t mrt_pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

static int mrt_read_u32(const vk_test_env_t *e, uint32_t vtex, uint32_t x, uint32_t y, uint32_t *out) {
    uint8_t px[4] = { 0 };
    if (!vk_test_read_pixel(e, vtex, MRT_DIM, MRT_DIM, x, y, px)) return 0;
    bs_mem_copy(e->mem, out, 4u, px, 4u);
    return 1;
}

static int mrt_rgb10a2_near(uint32_t packed, float er, float eg, float eb, float ea) {
    float r = (float)(packed & 0x3FFu) / 1023.0f;
    float g = (float)((packed >> 10) & 0x3FFu) / 1023.0f;
    float b = (float)((packed >> 20) & 0x3FFu) / 1023.0f;
    float a = (float)((packed >> 30) & 0x3u) / 3.0f;
    return fabsf(r - er) < 0.02f && fabsf(g - eg) < 0.02f &&
           fabsf(b - eb) < 0.02f && fabsf(a - ea) < 0.02f;
}

static int mrt_rgba8_near(uint32_t packed, uint8_t er, uint8_t eg, uint8_t eb, uint8_t ea, int tol) {
    int r = (int)(packed & 0xFFu);
    int g = (int)((packed >> 8) & 0xFFu);
    int b = (int)((packed >> 16) & 0xFFu);
    int a = (int)((packed >> 24) & 0xFFu);
    return abs(r - (int)er) <= tol && abs(g - (int)eg) <= tol &&
           abs(b - (int)eb) <= tol && abs(a - (int)ea) <= tol;
}

static int mrt_rg16f_near(uint32_t packed, float er, float eg) {
    float r = vk_test_fp16_to_f32((uint16_t)(packed & 0xFFFFu));
    float g = vk_test_fp16_to_f32((uint16_t)((packed >> 16) & 0xFFFFu));
    return fabsf(r - er) < 0.03f && fabsf(g - eg) < 0.03f;
}

static int test_m1_multi_demote_4rt_gpu(vk_test_env_t *e) {
    const uint32_t fmts[4] = { MRT_FMT_10A2, MRT_FMT_10A2, MRT_FMT_RGBA8, MRT_FMT_RG16F };
    for (uint32_t i = 0u; i < 4u; i++) {
        vk_test_create_img(e, 100u + i, MRT_DIM, MRT_DIM, fmts[i], MRT_RT_USAGE);
        vk_test_create_img(e, 110u + i, MRT_DIM, MRT_DIM, MRT_FMT_RGBA8, MRT_TEX_USAGE);
    }
    mrt_create_sampler(e, 10u, 0u /* REPEAT */, 0.0f);

    /* Upload t0 with 4 distinct 8x8 tile modes exercising all 3 demote_cond paths + kept tile */
    uint32_t *pix = (uint32_t *)bs_mem_host_alloc(e->mem, MRT_DIM * MRT_DIM * 4u, 16u);
    if (!pix) return 1;
    for (uint32_t y = 0u; y < MRT_DIM; y++) {
        for (uint32_t x = 0u; x < MRT_DIM; x++) {
            uint32_t mode = ((x / 8u) + (y / 8u)) & 3u;
            if (mode == 0u)      pix[y * MRT_DIM + x] = mrt_pack_rgba8(0u,   200u, 120u, 255u);
            else if (mode == 1u) pix[y * MRT_DIM + x] = mrt_pack_rgba8(200u, 0u,   120u, 255u);
            else if (mode == 2u) pix[y * MRT_DIM + x] = mrt_pack_rgba8(200u, 200u, 120u, 0u);
            else                 pix[y * MRT_DIM + x] = mrt_pack_rgba8(200u, 160u, 120u, 255u);
        }
    }
    mrt_upload_img_mip(e, 110u, 0u, MRT_DIM, MRT_DIM, pix);
    const uint32_t fills[3] = {
        mrt_pack_rgba8(100u, 150u, 200u, 255u),
        mrt_pack_rgba8(180u, 120u,  60u, 255u),
        mrt_pack_rgba8( 80u, 200u, 140u, 255u),
    };
    for (uint32_t t = 0u; t < 3u; t++) {
        for (uint32_t i = 0u; i < MRT_DIM * MRT_DIM; i++) pix[i] = fills[t];
        mrt_upload_img_mip(e, 111u + t, 0u, MRT_DIM, MRT_DIM, pix);
    }
    bs_mem_host_free(e->mem, pix);

    mrt_create_dsl_pl_nb(e, 10u, 4u, MRT_DT_CIS);
    vk_test_alloc_ds(e, 10u, 10u);
    for (uint32_t i = 0u; i < 4u; i++) {
        vk_test_write_ds_img(e, 10u, i, 0u, MRT_DT_CIS, 110u + i, 10u);
    }
    mrt_create_pso(e, 100u, 10u, 1u, 2u, 4u, fmts, 0, 0);
    vk_test_flush_pipelines(e);

    const float clr[4][4] = {
        { 0.80f, 0.10f, 0.90f, 1.0f }, /* RT0 RGB10A2 */
        { 0.90f, 0.10f, 0.20f, 1.0f }, /* RT1 RGB10A2 */
        { 0.10f, 0.80f, 0.20f, 1.0f }, /* RT2 RGBA8   */
        { 0.25f, 0.125f, 0.0f, 1.0f }, /* RT3 RG16F   */
    };

    /* Frame 1: Pre-clear all 4 RTs to distinct non-zero background colors */
    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts_clr[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        atts_clr[i] = vk_test_dyn_att(100u + i, fmts[i], MRT_DIM, MRT_DIM, 1u /* CLEAR */, 0u /* STORE */);
        bs_mem_copy(e->mem, atts_clr[i].clear_u, 16u, clr[i], 16u);
    }
    vk_cb_begin_dyn(&cb, MRT_DIM, MRT_DIM, 4u, 0u, 0u, atts_clr);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    /* Frame 2: LOAD all 4 RTs and draw 3x-demote 4-RT shader */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts_load[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        atts_load[i] = vk_test_dyn_att(100u + i, fmts[i], MRT_DIM, MRT_DIM, 0u /* LOAD */, 0u /* STORE */);
    }
    vk_cb_begin_dyn(&cb, MRT_DIM, MRT_DIM, 4u, 0u, 0u, atts_load);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 100u, 0u);
    vk_cb_bind_ds(&cb, 0u, 10u, 10u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    /* Verify all 3 demote paths (4,4), (12,4), (20,4) preserve background on all 4 RTs */
    const uint32_t dx[3] = { 4u, 12u, 20u };
    int ok = !cb.overflow;
    for (uint32_t d = 0u; d < 3u && ok; d++) {
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        ok = mrt_read_u32(e, 100u, dx[d], 4u, &p0) &&
             mrt_read_u32(e, 101u, dx[d], 4u, &p1) &&
             mrt_read_u32(e, 102u, dx[d], 4u, &p2) &&
             mrt_read_u32(e, 103u, dx[d], 4u, &p3) &&
             mrt_rgb10a2_near(p0, 0.80f, 0.10f, 0.90f, 1.0f) &&
             mrt_rgb10a2_near(p1, 0.90f, 0.10f, 0.20f, 1.0f) &&
             mrt_rgba8_near(p2, 26u, 204u, 51u, 255u, 2) &&
             mrt_rg16f_near(p3, 0.25f, 0.125f);
        if (!ok) {
            fprintf(stderr, "[FAIL] M1_4RT_GPU demote path %u at (%u,4): rt0=0x%08x rt1=0x%08x rt2=0x%08x rt3=0x%08x\n",
                    d, dx[d], p0, p1, p2, p3);
        }
    }
    /* Verify kept tile at (28,4) wrote shaded values on all 4 RTs */
    uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
    if (ok) {
        ok = mrt_read_u32(e, 100u, 28u, 4u, &k0) &&
             mrt_read_u32(e, 101u, 28u, 4u, &k1) &&
             mrt_read_u32(e, 102u, 28u, 4u, &k2) &&
             mrt_read_u32(e, 103u, 28u, 4u, &k3) &&
             !mrt_rgb10a2_near(k0, 0.80f, 0.10f, 0.90f, 1.0f) &&
             mrt_rgb10a2_near(k1, 0.396f, 0.594f, 0.792f, 1.0f) &&
             mrt_rgba8_near(k2, 167u, 162u, 158u, 255u, 3) &&
             mrt_rg16f_near(k3, 0.557f, 0.892f);
        if (!ok) {
            fprintf(stderr, "[FAIL] M1_4RT_GPU kept at (28,4): rt0=0x%08x rt1=0x%08x rt2=0x%08x rt3=0x%08x\n",
                    k0, k1, k2, k3);
        }
    }
    if (ok) printf("[PASS] M1_MULTI_DEMOTE_4RT_GPU: all 3 demote paths preserved 4-RT background (RGB10A2/RGB10A2/RGBA8/RG16F); kept shaded\n");
    return ok ? 0 : 1;
}

static int test_m2_demote_ssbo_side_effect_gpu(vk_test_env_t *e) {
    const uint32_t fmt = MRT_FMT_RGBA8;
    vk_test_create_img(e, 200u, MRT_DIM, MRT_DIM, fmt, MRT_RT_USAGE);
    vk_test_create_buf(e, 20u, 20u, 256u);
    uint32_t *flags = (uint32_t *)e->vk->map_buffer_uma(e->vk->ctx, 20u, NULL);
    if (!flags) { fprintf(stderr, "[FAIL] M2_SSBO_GPU: map_buffer_uma NULL\n"); return 1; }
    bs_mem_zero(e->mem, flags, 256u);

    mrt_create_dsl_pl_nb(e, 20u, 1u, MRT_DT_SSBO);
    vk_test_alloc_ds(e, 20u, 20u);
    vk_test_write_ds_buf(e, 20u, 0u, MRT_DT_SSBO, 20u, 256u);
    mrt_create_pso(e, 200u, 20u, 1u, 3u, 1u, &fmt, 0, 0);
    vk_test_flush_pipelines(e);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    const float bg[4] = { 0.8f, 0.2f, 0.1f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 200u, fmt, MRT_DIM, MRT_DIM, bg);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_load(&cb, 200u, fmt, MRT_DIM, MRT_DIM);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 200u, 0u);
    vk_cb_bind_ds(&cb, 0u, 20u, 20u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint32_t bad_dem = 0u, bad_live = 0u;
    for (uint32_t x = 0u; x < 32u; x++)  if (flags[x] != 0u) bad_dem++;
    for (uint32_t x = 32u; x < 64u; x++) if (flags[x] != 1u) bad_live++;
    uint32_t p_dem = 0u, p_live = 0u;
    int ok = !cb.overflow && bad_dem == 0u && bad_live == 0u &&
             mrt_read_u32(e, 200u, 16u, 16u, &p_dem) &&
             mrt_read_u32(e, 200u, 48u, 16u, &p_live) &&
             mrt_rgba8_near(p_dem, 204u, 51u, 26u, 255u, 2) &&
             mrt_rgba8_near(p_live, 64u, 128u, 191u, 255u, 2);
    if (!ok) {
        fprintf(stderr, "[FAIL] M2_SSBO_GPU: bad_dem=%u bad_live=%u f[0]=%u f[32]=%u p_dem=0x%08x p_live=0x%08x\n",
                bad_dem, bad_live, flags[0], flags[32], p_dem, p_live);
        return 1;
    }
    printf("[PASS] M2_DEMOTE_SSBO_SIDE_EFFECT_GPU: flags[0..31]=0 (suppressed), flags[32..63]=1 (live), RT exact\n");
    return 0;
}

static int test_m3_void_depth_only_demote_gpu(vk_test_env_t *e) {
    const uint32_t cfmt = MRT_FMT_RGBA8;
    vk_test_create_img(e, 300u, MRT_DIM, MRT_DIM, MRT_FMT_D32F, MRT_DS_USAGE);
    vk_test_create_img(e, 301u, MRT_DIM, MRT_DIM, cfmt, MRT_RT_USAGE);

    /* Depth-only PSO (0 color targets, depth write enabled) + depth-tested green color PSO */
    mrt_create_pso(e, 300u, 0u, 1u, 4u, 0u, NULL, 1, 1);
    mrt_create_pso(e, 301u, 0u, 1u, 6u, 1u, &cfmt, 1, 0);
    vk_test_flush_pipelines(e);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    const float dclr[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    const float rclr[4] = { 1.0f, 0.0f, 0.0f, 1.0f };

    /* Pass 1: Depth-only draw at z=0.25; x<32 demoted (stays 1.0), x>=32 writes 0.25 */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t d_only = vk_test_dyn_att(300u, MRT_FMT_D32F, MRT_DIM, MRT_DIM, 1u /* CLEAR */, 0u /* STORE */);
    bs_mem_copy(e->mem, d_only.clear_u, 16u, dclr, 16u);
    vk_cb_begin_dyn(&cb, MRT_DIM, MRT_DIM, 0u, 1u, 0u, &d_only);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 300u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    /* Pass 2: Depth-tested (LESS) green draw at z=0.25 over red clear:
     * x<32 has depth 1.0 -> 0.25 < 1.0 PASSES -> Green
     * x>=32 has depth 0.25 -> 0.25 < 0.25 FAILS -> stays Red */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts[2] = {
        vk_test_dyn_att(301u, cfmt, MRT_DIM, MRT_DIM, 1u /* CLEAR */, 0u /* STORE */),
        vk_test_dyn_att(300u, MRT_FMT_D32F, MRT_DIM, MRT_DIM, 0u /* LOAD */, 0u /* STORE */),
    };
    bs_mem_copy(e->mem, atts[0].clear_u, 16u, rclr, 16u);
    vk_cb_begin_dyn(&cb, MRT_DIM, MRT_DIM, 1u, 1u, 0u, atts);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 301u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint32_t p_left = 0u, p_right = 0u;
    int ok = !cb.overflow &&
             mrt_read_u32(e, 301u, 16u, 32u, &p_left) &&
             mrt_read_u32(e, 301u, 48u, 32u, &p_right) &&
             mrt_rgba8_near(p_left,  0u, 255u, 0u, 255u, 2) &&
             mrt_rgba8_near(p_right, 255u, 0u, 0u, 255u, 2);
    if (!ok) {
        fprintf(stderr, "[FAIL] M3_VOID_DEPTH_ONLY_GPU: left=0x%08x(exp green) right=0x%08x(exp red)\n",
                p_left, p_right);
        return 1;
    }
    printf("[PASS] M3_VOID_DEPTH_ONLY_DEMOTE_GPU: demoted left kept depth=1.0 (green), kept right wrote depth=0.25 (red)\n");
    return 0;
}

static int test_m4_branchless_grad_mip_bias_gpu(vk_test_env_t *e) {
    const uint32_t fmts[2] = { MRT_FMT_RGBA8, MRT_FMT_RGBA8 };
    vk_test_create_img(e, 400u, MRT_DIM, MRT_DIM, MRT_FMT_RGBA8, MRT_RT_USAGE);
    vk_test_create_img(e, 401u, MRT_DIM, MRT_DIM, MRT_FMT_RGBA8, MRT_RT_USAGE);
    mrt_create_img_mips(e, 410u, MRT_DIM, MRT_DIM, 7u, MRT_FMT_RGBA8, MRT_TEX_USAGE);
    mrt_create_sampler(e, 40u, 0u /* REPEAT */, 1000.0f);

    const uint32_t mip_colors[7] = {
        mrt_pack_rgba8(255u, 255u, 255u, 255u), /* mip 0: white   */
        mrt_pack_rgba8(255u, 255u,   0u, 255u), /* mip 1: yellow  */
        mrt_pack_rgba8(  0u, 255u,   0u, 255u), /* mip 2: green (expected rt1, bias=-1.0) */
        mrt_pack_rgba8(255u,   0u,   0u, 255u), /* mip 3: red   (expected rt0, unbiased)  */
        mrt_pack_rgba8(  0u,   0u, 255u, 255u), /* mip 4: blue    */
        mrt_pack_rgba8(255u,   0u, 255u, 255u), /* mip 5: magenta */
        mrt_pack_rgba8(  0u, 255u, 255u, 255u), /* mip 6: cyan    */
    };
    uint32_t *pix = (uint32_t *)bs_mem_host_alloc(e->mem, MRT_DIM * MRT_DIM * 4u, 16u);
    if (!pix) return 1;
    for (uint32_t m = 0u; m < 7u; m++) {
        uint32_t mw = (MRT_DIM >> m) ? (MRT_DIM >> m) : 1u;
        for (uint32_t i = 0u; i < mw * mw; i++) pix[i] = mip_colors[m];
        mrt_upload_img_mip(e, 410u, m, mw, mw, pix);
    }
    bs_mem_host_free(e->mem, pix);

    mrt_create_dsl_pl_nb(e, 40u, 1u, MRT_DT_CIS);
    vk_test_alloc_ds(e, 40u, 40u);
    vk_test_write_ds_img(e, 40u, 0u, 0u, MRT_DT_CIS, 410u, 40u);
    mrt_create_pso(e, 400u, 40u, 1u, 5u, 2u, fmts, 0, 0);
    vk_test_flush_pipelines(e);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    const float blk[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts[2];
    for (uint32_t i = 0u; i < 2u; i++) {
        atts[i] = vk_test_dyn_att(400u + i, MRT_FMT_RGBA8, MRT_DIM, MRT_DIM, 1u /* CLEAR */, 0u /* STORE */);
        bs_mem_copy(e->mem, atts[i].clear_u, 16u, blk, 16u);
    }
    vk_cb_begin_dyn(&cb, MRT_DIM, MRT_DIM, 2u, 0u, 0u, atts);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 400u, 0u);
    vk_cb_bind_ds(&cb, 0u, 40u, 40u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint32_t p0 = 0u, p1 = 0u;
    int ok = !cb.overflow &&
             mrt_read_u32(e, 400u, 32u, 32u, &p0) &&
             mrt_read_u32(e, 401u, 32u, 32u, &p1) &&
             mrt_rgba8_near(p0, 255u, 0u, 0u, 255u, 2) &&
             mrt_rgba8_near(p1, 0u, 255u, 0u, 255u, 2);
    if (!ok) {
        fprintf(stderr, "[FAIL] M4_MIP_BIAS_GPU: rt0=0x%08x(exp mip3 red) rt1=0x%08x(exp mip2 green)\n", p0, p1);
        return 1;
    }
    printf("[PASS] M4_BRANCHLESS_GRAD_MIP_BIAS_GPU: unbiased=mip3(red), bias=-1.0=mip2(green)\n");
    return 0;
}

static int test_m5_helper_demote_no_ssbo_gpu(vk_test_env_t *e) {
    const uint32_t fmt = MRT_FMT_RGBA8;
    vk_test_create_img(e, 500u, MRT_DIM, MRT_DIM, fmt, MRT_RT_USAGE);
    mrt_create_pso(e, 500u, 0u, 1u, 7u, 1u, &fmt, 0, 0);
    vk_test_flush_pipelines(e);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    const float bg[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 500u, fmt, MRT_DIM, MRT_DIM, bg);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_load(&cb, 500u, fmt, MRT_DIM, MRT_DIM);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 500u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint32_t p_even = 0u, p_odd = 0u;
    int ok = !cb.overflow &&
             mrt_read_u32(e, 500u, 32u, 32u, &p_even) &&
             mrt_read_u32(e, 500u, 33u, 32u, &p_odd) &&
             mrt_rgba8_near(p_even, 0u, 0u, 255u, 255u, 2) &&
             mrt_rgba8_near(p_odd,  0u, 255u, 128u, 255u, 2);
    if (!ok) {
        fprintf(stderr, "[FAIL] M5_HELPER_NO_SSBO_GPU: even=0x%08x(exp blue) odd=0x%08x(exp h=0,|dFdx(h)|=1)\n",
                p_even, p_odd);
        return 1;
    }
    printf("[PASS] M5_HELPER_DEMOTE_NO_SSBO_GPU: even discarded(blue), odd saw h=0 & |dFdx(h)|=1 via immediate hardware discard\n");
    return 0;
}

static int test_m6_merged_quad_slowpath_gpu(vk_test_env_t *e) {
    const uint32_t fmt = MRT_FMT_RGBA8;
    vk_test_create_img(e, 600u, MRT_DIM, MRT_DIM, fmt, MRT_RT_USAGE);
    mrt_create_pso(e, 600u, 40u, 8u, 9u, 1u, &fmt, 0, 0);
    vk_test_flush_pipelines(e);

    uint8_t cbuf[1024];
    vk_cb_t cb;
    const float blk[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_clear(&cb, 600u, fmt, MRT_DIM, MRT_DIM, blk);
    vk_cb_set_vp_sc(&cb, MRT_DIM, MRT_DIM);
    vk_cb_bind_pipe(&cb, 600u, 0u);
    vk_cb_bind_ds(&cb, 0u, 40u, 40u, 0u);
    vk_cb_draw(&cb, 6u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    /* Verify both fast-path interior quads and every diagonal merged-quad seam pixel pick exact mip 3 (red). */
    const uint32_t pts[6][2] = {
        { 50u, 10u }, { 10u, 50u }, /* interior fast path */
        { 32u, 32u }, { 33u, 32u }, { 32u, 31u }, { 33u, 31u }, /* diagonal / anti-diagonal merged quads */
    };
    int ok = !cb.overflow;
    for (uint32_t i = 0u; i < 6u && ok; i++) {
        uint32_t px = 0u;
        ok = mrt_read_u32(e, 600u, pts[i][0], pts[i][1], &px) &&
             mrt_rgba8_near(px, 255u, 0u, 0u, 255u, 2);
        if (!ok) {
            fprintf(stderr, "[FAIL] M6_MERGED_QUAD_GPU at (%u,%u): px=0x%08x (exp mip3 red 0xff0000ff)\n",
                    pts[i][0], pts[i][1], px);
        }
    }
    if (ok) {
        printf("[PASS] M6_MERGED_QUAD_SLOWPATH_GPU: interior fast-path + diagonal merged-quad seam all selected exact mip3(red)\n");
    }
    return ok ? 0 : 1;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, MRT_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] vk_test_env_boot\n");
        return 1;
    }

    vk_test_upload_shader(&env, 1u, kMrtVsQuadSpv,      (uint32_t)(sizeof(kMrtVsQuadSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kMrtFsM1Mrt4Spv,    (uint32_t)(sizeof(kMrtFsM1Mrt4Spv) / 4u));
    vk_test_upload_shader(&env, 3u, kMrtFsM2SsboSpv,    (uint32_t)(sizeof(kMrtFsM2SsboSpv) / 4u));
    vk_test_upload_shader(&env, 4u, kMrtFsM3VoidSpv,    (uint32_t)(sizeof(kMrtFsM3VoidSpv) / 4u));
    vk_test_upload_shader(&env, 5u, kMrtFsM4MipSpv,     (uint32_t)(sizeof(kMrtFsM4MipSpv) / 4u));
    vk_test_upload_shader(&env, 6u, kVkTestFsGreenSpv,  (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 7u, kMrtFsM5HelperSpv,  (uint32_t)(sizeof(kMrtFsM5HelperSpv) / 4u));
    vk_test_upload_shader(&env, 8u, kMrtVsM6MergedSpv,  (uint32_t)(sizeof(kMrtVsM6MergedSpv) / 4u));
    vk_test_upload_shader(&env, 9u, kMrtFsM6MergedSpv,  (uint32_t)(sizeof(kMrtFsM6MergedSpv) / 4u));

    int fails = 0;
    fails += test_air_invariants(&env);
    fails += test_m1_multi_demote_4rt_gpu(&env);
    fails += test_m2_demote_ssbo_side_effect_gpu(&env);
    fails += test_m3_void_depth_only_demote_gpu(&env);
    fails += test_m4_branchless_grad_mip_bias_gpu(&env);
    fails += test_m5_helper_demote_no_ssbo_gpu(&env);
    fails += test_m6_merged_quad_slowpath_gpu(&env);

    bs_nibbler_flush(env.nib);
    uint32_t hfaults = __atomic_load_n(&env.nib_hard_faults, __ATOMIC_ACQUIRE);
    vk_test_env_destroy(&env);
    if (hfaults != 0u) {
        fprintf(stderr, "[FAIL] test_vk_mrt_discard_gpu: nib_hard_faults=%u (%s: %s)\n",
                hfaults, env.nib_first_reason, env.nib_first_op);
        fails++;
    }
    if (fails == 0) printf("[PASS] test_vk_mrt_discard_gpu: ALL 13 AIR + GPU checks clean\n");
    return fails ? 1 : 0;
}
