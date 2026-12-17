/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_polish_autohooks_gpu.c
 * Real-GPU integration tests for automatic game-asked Polish / Post-FX hooks (zero env vars):
 *   T1: FSR enable_sharpening/sharpness -> auto-engages & disengages CAS via "forge.polish.v1"
 *   T2: DLSS sharpness -> auto-engages & disengages CAS via "forge.polish.v1"
 *   T2B: Destroying 1 of 2 active FSR SR contexts preserves CAS until final destroy
 *   T3: HDR10 PQ ST.2084 Rec.2020 -> macOS Extended Linear sRGB EDR decode in 1 Lane 1 pass
 *   T4: subsys_vk advertises VK_EXT_swapchain_colorspace + HDR10/scRGB surface formats
 *   T5: BGRA8Unorm_sRGB swapchain MUST NOT double-decode sRGB on VK present
 *   T6: BLACKSMITH_PFX_CAS=false / BLACKSMITH_PFX_BLOOM=off must NOT enable stages
 *   T7: Upscaler CAS never clobbers explicit user CAS or sibling upscaler CAS
 *   T8: Shutting down FSR with an active SR context releases its CAS ownership
 */
#include "bs_core.h"
#include "bs_forge.h"
#include "bs_shopkeep_host.h"
#include "bs_bellows_mem_ops.h"
#include "bs_abi_polish_types.h"
#include "p_dlss_contract.h"
#include "p_fsr_contract.h"
#include "p_vk_contract.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_abi_vk_wire.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *autohooks_forge_lookup_cb(void *ctx, const char *name) {
    return bs_forge_lookup_service((bs_forge_t *)ctx, name);
}

static uint16_t f32_to_fp16(float f) {
    uint32_t bits = 0u;
    (void)bs_mem_copy(NULL, &bits, sizeof(bits), &f, sizeof(bits));
    uint32_t s = (bits >> 16u) & 0x8000u;
    int32_t  e = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t m = bits & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10u) | (m >> 13u));
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h >> 15u)) << 31u;
    uint32_t e = (h >> 10u) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0u) { m <<= 1u; e--; }
            m &= 0x3FFu;
            bits = s | (e << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + (127u - 15u)) << 23u) | (m << 13u);
    }
    float f = 0.0f;
    (void)bs_mem_copy(NULL, &f, sizeof(f), &bits, sizeof(f));
    return f;
}

static bs_host_t *make_headless_host(void) {
    bs_host_create_info_t hci;
    (void)bs_mem_zero(NULL, &hci, sizeof(hci));
    hci.size        = (uint32_t)sizeof(hci);
    hci.abi_version = BS_HOST_ABI_VERSION;
    hci.width       = 64u;
    hci.height      = 64u;
    hci.window_mode = BS_HOST_WINDOW_HEADLESS;
    return bs_host_create(&hci);
}

int main(void) {
    int fails = 0;

    bs_host_t *host = make_headless_host();
    if (!host) {
        fprintf(stderr, "[FAIL] bs_host_create failed\n");
        return 1;
    }
    (void)bs_host_register_contract(host, p_vk_get_contract_v1());
    (void)bs_host_register_contract(host, p_fsr_get_contract_v1());
    (void)bs_host_register_contract(host, p_dlss_get_contract_v1());

    const bs_forge_polish_service_v1_t *ps =
        (const bs_forge_polish_service_v1_t *)bs_host_lookup_service(host, BS_FORGE_SERVICE_POLISH_V1);
    const bs_forge_frame_service_v1_t *fs =
        (const bs_forge_frame_service_v1_t *)bs_host_lookup_service(host, BS_FORGE_SERVICE_FRAME_V1);
    const bs_forge_resource_service_v1_t *rs =
        (const bs_forge_resource_service_v1_t *)bs_host_lookup_service(host, BS_FORGE_SERVICE_RESOURCE_V1);
    const bs_forge_display_service_v1_t *ds =
        (const bs_forge_display_service_v1_t *)bs_host_lookup_service(host, BS_FORGE_SERVICE_DISPLAY_V1);
    const bs_forge_sync_service_v1_t *ss =
        (const bs_forge_sync_service_v1_t *)bs_host_lookup_service(host, BS_FORGE_SERVICE_SYNC_V1);
    p_fsr_service_v1_t  *fsr  = (p_fsr_service_v1_t *)bs_host_lookup_service(host, P_FSR_SERVICE_NAME);
    p_dlss_service_v1_t *dlss = (p_dlss_service_v1_t *)bs_host_lookup_service(host, P_DLSS_SERVICE_NAME);
    p_vk_service_v1_t   *vk   = (p_vk_service_v1_t *)bs_host_lookup_service(host, P_VK_SERVICE_NAME);

    /* T1: FSR enable_sharpening + sharpness automatically engages/disengages CAS */
    {
        uint32_t h = 0u, en_on = 0u, en_off = 1u;
        float sh_on = 0.0f;
        bs_polish_pfx_stats_t st_on = { 0 }, st_off = { 0 };
        p_fsr_create_desc_t cd;
        (void)bs_mem_zero(NULL, &cd, sizeof(cd));
        cd.max_render_w = 64u; cd.max_render_h = 64u;
        cd.max_upscale_w = 128u; cd.max_upscale_h = 128u;
        cd.color_mtl_fmt = 115u; cd.output_mtl_fmt = 115u;
        int rc_c = fsr->create_ctx(fsr->ctx, &cd, &h);

        p_fsr_dispatch_desc_t dd;
        (void)bs_mem_zero(NULL, &dd, sizeof(dd));
        dd.ctx_handle = h;
        dd.color_slot = 1u; dd.output_slot = 2u; dd.depth_slot = 3u; dd.motion_slot = 4u;
        dd.enable_sharpening = 1u; dd.sharpness = 0.80f;
        bs_core_fx_encode_t fxp;
        int rc_d1 = fsr->prepare_dispatch(fsr->ctx, &dd, &fxp);
        (void)ps->vt->pfx_get_cas_state(ps->polish, &en_on, &sh_on);
        ps->vt->pfx_get_stats(ps->polish, &st_on);

        dd.enable_sharpening = 0u; dd.sharpness = 0.0f;
        int rc_d2 = fsr->prepare_dispatch(fsr->ctx, &dd, &fxp);
        (void)ps->vt->pfx_get_cas_state(ps->polish, &en_off, NULL);
        ps->vt->pfx_get_stats(ps->polish, &st_off);
        fsr->destroy_ctx(fsr->ctx, h);

        int ok1 = (rc_c == BS_FORGE_OK) && (rc_d1 == BS_FORGE_OK) && (rc_d2 == BS_FORGE_OK) &&
                  (en_on == 1u) && (fabsf(sh_on - 0.80f) < 0.01f) && (st_on.active_stages == 1u) &&
                  (en_off == 0u) && (st_off.active_stages == 0u);
        if (!ok1) {
            fprintf(stderr, "[FAIL] T1_FSR_SHARPNESS_AUTO_CAS: en_on=%u sh=%.2f st_on=%u en_off=%u st_off=%u\n",
                    en_on, sh_on, st_on.active_stages, en_off, st_off.active_stages);
            fails++;
        } else {
            printf("[PASS] T1_FSR_SHARPNESS_AUTO_CAS: FSR(0.80) auto-armed CAS -> FSR(off) auto-disarmed exact\n");
        }
    }

    /* T2: DLSS sharpness automatically engages CAS & release_feature disengages it */
    {
        uint32_t h = 0u, en_on = 0u, en_off = 1u;
        float sh_on = 0.0f;
        bs_polish_pfx_stats_t st_on = { 0 }, st_off = { 0 };
        p_dlss_create_desc_t cd;
        (void)bs_mem_zero(NULL, &cd, sizeof(cd));
        cd.feature = P_DLSS_FEATURE_SR;
        cd.render_w = 64u; cd.render_h = 64u; cd.output_w = 128u; cd.output_h = 128u;
        cd.color_mtl_fmt = 115u; cd.output_mtl_fmt = 115u;
        int rc_c = dlss->create_feature(dlss->ctx, &cd, &h);

        p_dlss_eval_desc_t ev;
        (void)bs_mem_zero(NULL, &ev, sizeof(ev));
        ev.feature_handle = h;
        ev.color_slot = 1u; ev.output_slot = 2u; ev.depth_slot = 3u; ev.motion_slot = 4u;
        ev.sharpness = 0.65f;
        bs_core_fx_encode_t fxp;
        int rc_e = dlss->prepare_eval(dlss->ctx, &ev, &fxp);
        (void)ps->vt->pfx_get_cas_state(ps->polish, &en_on, &sh_on);
        ps->vt->pfx_get_stats(ps->polish, &st_on);

        dlss->release_feature(dlss->ctx, h);
        (void)ps->vt->pfx_get_cas_state(ps->polish, &en_off, NULL);
        ps->vt->pfx_get_stats(ps->polish, &st_off);

        int ok2 = (rc_c == BS_FORGE_OK) && (rc_e == BS_FORGE_OK) &&
                  (en_on == 1u) && (fabsf(sh_on - 0.65f) < 0.01f) && (st_on.active_stages == 1u) &&
                  (en_off == 0u) && (st_off.active_stages == 0u);
        if (!ok2) {
            fprintf(stderr, "[FAIL] T2_DLSS_SHARPNESS_AUTO_CAS: en_on=%u sh=%.2f st_on=%u en_off=%u st_off=%u\n",
                    en_on, sh_on, st_on.active_stages, en_off, st_off.active_stages);
            fails++;
        } else {
            printf("[PASS] T2_DLSS_SHARPNESS_AUTO_CAS: DLSS(0.65) auto-armed CAS -> release auto-disarmed exact\n");
        }
    }

    /* T2B: Destroying 1 of 2 active FSR SR contexts must NOT prematurely disable CAS */
    {
        uint32_t h1 = 0u, h2 = 0u, en_mid = 0u, en_end = 1u;
        p_fsr_create_desc_t cd;
        (void)bs_mem_zero(NULL, &cd, sizeof(cd));
        cd.max_render_w = 64u; cd.max_render_h = 64u;
        cd.max_upscale_w = 128u; cd.max_upscale_h = 128u;
        cd.color_mtl_fmt = 115u; cd.output_mtl_fmt = 115u;
        (void)fsr->create_ctx(fsr->ctx, &cd, &h1);
        (void)fsr->create_ctx(fsr->ctx, &cd, &h2);

        p_fsr_dispatch_desc_t dd;
        (void)bs_mem_zero(NULL, &dd, sizeof(dd));
        dd.ctx_handle = h1;
        dd.color_slot = 1u; dd.output_slot = 2u; dd.depth_slot = 3u; dd.motion_slot = 4u;
        dd.enable_sharpening = 1u; dd.sharpness = 0.70f;
        bs_core_fx_encode_t fxp;
        (void)fsr->prepare_dispatch(fsr->ctx, &dd, &fxp);

        fsr->destroy_ctx(fsr->ctx, h2);
        (void)ps->vt->pfx_get_cas_state(ps->polish, &en_mid, NULL);

        fsr->destroy_ctx(fsr->ctx, h1);
        (void)ps->vt->pfx_get_cas_state(ps->polish, &en_end, NULL);

        if (en_mid != 1u || en_end != 0u) {
            fprintf(stderr, "[FAIL] T2B_MULTI_CTX_CAS_LIFETIME: en_mid=%u (want 1) en_end=%u (want 0)\n",
                    en_mid, en_end);
            fails++;
        } else {
            printf("[PASS] T2B_MULTI_CTX_CAS_LIFETIME: CAS stayed armed with 1 SR ctx left, disarmed on final destroy\n");
        }
    }

    /* T3: HDR10 SMPTE ST.2084 PQ Rec.2020 -> macOS Extended Linear sRGB EDR decode in 1 Lane 1 pass */
    {
        const uint32_t W = 64u, H = 64u;
        bs_core_texture_desc_t td;
        (void)bs_mem_zero(NULL, &td, sizeof(td));
        td.width = W; td.height = H; td.pixel_format = 115u; /* RGBA16F */
        td.mip_levels = 1u; td.sample_count = 1u; td.usage_flags = 1u | 2u | 4u | 8u;
        bs_tex_id src_tid = rs->vt->create_tex(rs->res, &td);
        td.usage_flags = 1u | 2u | 4u;
        bs_tex_id dst_tid = rs->vt->create_tex(rs->res, &td);

        uint16_t *src = (uint16_t *)bs_mem_host_calloc(NULL, (size_t)W * H * 4u, sizeof(uint16_t));
        uint16_t h_sdr = f32_to_fp16(0.58069f), h_hdr = f32_to_fp16(0.75183f), h1 = f32_to_fp16(1.0f);
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                uint16_t v = (x < 32u) ? h_sdr : h_hdr;
                uint32_t i = (y * W + x) * 4u;
                src[i + 0u] = v; src[i + 1u] = v; src[i + 2u] = v; src[i + 3u] = h1;
            }
        }
        bs_core_upload_tex_desc_t ud = { 0u, 0u, W, H, W * 8u, 0u };
        (void)rs->vt->update_tex(rs->res, src_tid, &ud, src, W * H * 8u);
        bs_mem_host_free(NULL, src);

        bs_polish_pfx_stats_t sb = { 0 }, sa = { 0 };
        ps->vt->pfx_get_stats(ps->polish, &sb);

        struct bs_core_cmd_enc *ce = fs->vt->enc_primary(fs->cmd);
        fs->vt->enc_begin(ce);
        bs_anvil_polish_pfx_ids_t pids;
        (void)bs_mem_zero(NULL, &pids, sizeof(pids));
        pids.src_color_id = src_tid;
        pids.dst_color_id = dst_tid;
        bs_polish_pfx_frame_desc_t fd;
        (void)bs_mem_zero(NULL, &fd, sizeof(fd));
        fd.width = W; fd.height = H;
        fd.src_mtl_fmt = 115u; fd.dst_mtl_fmt = 115u;
        fd.input_color_space  = BS_POLISH_PFX_SPACE_HDR10_PQ;
        fd.output_color_space = BS_POLISH_PFX_SPACE_LINEAR_DISPLAY;
        int rc = fs->vt->emit_polish_postfx(fs->anvil, ce, BS_POLISH_PFX_PHASE_COMBINED, &pids, &fd);
        fs->vt->enc_end(ce);
        ds->vt->commit_encoders(ds->display, &ce, 1u, 1ull);
        ss->vt->wait_idle(ss->sync, 5000u);
        ps->vt->pfx_get_stats(ps->polish, &sa);

        float out_sdr = 0.0f, out_hdr = 0.0f;
        uint16_t *rb = (uint16_t *)bs_mem_host_calloc(NULL, (size_t)W * H * 4u, sizeof(uint16_t));
        if (rb && fs->vt->readback_texture(fs->cmd, dst_tid, 0u, 0u, 0u, W, H, W * 8u, rb, W * H * 8u) == BS_CORE_OK) {
            out_sdr = fp16_to_f32(rb[(32u * W + 16u) * 4u]);
            out_hdr = fp16_to_f32(rb[(32u * W + 48u) * 4u]);
        }
        bs_mem_host_free(NULL, rb);
        rs->vt->destroy_tex(rs->res, src_tid, 0ull);
        rs->vt->destroy_tex(rs->res, dst_tid, 0ull);

        int ok3 = (rc == BS_ANVIL_OK) &&
                  (sa.lane1_compute_dispatches == sb.lane1_compute_dispatches + 1ull) &&
                  (sa.lane2_dispatches == sb.lane2_dispatches) &&
                  (out_sdr > 0.90f && out_sdr < 1.10f) &&
                  (out_hdr > 4.50f && out_hdr < 5.30f);
        if (!ok3) {
            fprintf(stderr, "[FAIL] T3_HDR10_PQ_TO_MACOS_EDR_GPU: rc=%d sdr=%.3f(exp~1.0) hdr=%.3f(exp~4.93)\n",
                    rc, out_sdr, out_hdr);
            fails++;
        } else {
            printf("[PASS] T3_HDR10_PQ_TO_MACOS_EDR_GPU: 1 dispatch PQ(203nit->%.3f, 1000nit->%.3f EDR) exact\n",
                   out_sdr, out_hdr);
        }
    }

    /* T4: subsys_vk advertises VK_EXT_swapchain_colorspace + HDR10/scRGB formats */
    {
        uint32_t uma_sz = (uint32_t)sizeof(vk_wire_caps_blob_t) + 4096u;
        uint8_t *uma = (uint8_t *)bs_mem_host_calloc(NULL, 1u, uma_sz);
        vk->set_uma_pool(vk->ctx, uma, uma_sz);

        vk_ask_pkt_t ask;
        (void)bs_mem_zero(NULL, &ask, sizeof(ask));
        ask.qid = 1u; ask.query_type = VK_ASK_SURFACE_CAPS;
        vk_ans_surface_caps_pkt_t sc;
        (void)bs_mem_zero(NULL, &sc, sizeof(sc));
        uint32_t out_len = 0u;
        int rc1 = vk->exec_op(vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                              &sc, (uint32_t)sizeof(sc), &out_len);

        int has_scrgb = 0, has_hdr10 = 0;
        for (uint32_t i = 0u; i < sc.format_count && i < 8u; i++) {
            if (sc.formats[i] == 97u && sc.color_spaces[i] == 1000104002u) has_scrgb = 1;
            if (sc.formats[i] == 64u && sc.color_spaces[i] == 1000104008u) has_hdr10 = 1;
        }

        ask.qid = 2u; ask.query_type = VK_ASK_CAPS_BLOB;
        ask.bulk_ref.offset = 0u;
        ask.bulk_ref.length = (uint32_t)sizeof(vk_wire_caps_blob_t);
        vk_ans_cache_pkt_t cans;
        (void)bs_mem_zero(NULL, &cans, sizeof(cans));
        uint32_t blen = 0u;
        int rc2 = vk->exec_op(vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                              &cans, (uint32_t)sizeof(cans), &blen);
        const vk_wire_caps_blob_t *blob = (const vk_wire_caps_blob_t *)uma;
        int has_ext = 0;
        for (uint32_t i = 0u; i < blob->inst_ext_count && i < VK_WIRE_MAX_INST_EXTS; i++) {
            if (strcmp(blob->inst_exts[i].name, "VK_EXT_swapchain_colorspace") == 0) has_ext = 1;
        }
        bs_mem_host_free(NULL, uma);

        int ok4 = (rc1 == BS_FORGE_OK) && (rc2 == BS_FORGE_OK) && has_ext && has_scrgb && has_hdr10;
        if (!ok4) {
            fprintf(stderr, "[FAIL] T4_VK_HDR_SWAPCHAIN_ADVERTISED: ext=%d scrgb=%d hdr10=%d fmts=%u\n",
                    has_ext, has_scrgb, has_hdr10, sc.format_count);
            fails++;
        } else {
            printf("[PASS] T4_VK_HDR_SWAPCHAIN_ADVERTISED: VK_EXT_swapchain_colorspace + scRGB + HDR10 active\n");
        }
    }

    /* T5: BGRA8Unorm_sRGB swapchain MUST NOT double-decode sRGB through identity CAS */
    {
        const uint32_t W = 64u, H = 64u;
        vk_create_swapchain_pkt_t sw;
        (void)bs_mem_zero(NULL, &sw, sizeof(sw));
        sw.width = W; sw.height = H;
        sw.windowed = 1u; sw.enable_depth = 0u;
        sw.vk_format = 50u;       /* VK_FORMAT_B8G8R8A8_SRGB -> MTLPixelFormatBGRA8Unorm_sRGB (81) */
        sw.present_mode = 0u;
        sw.min_image_count = 2u;
        sw.vk_color_space = 0u;   /* VK_COLOR_SPACE_SRGB_NONLINEAR_KHR */
        int rc_sw = vk->exec_op(vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw, (uint32_t)sizeof(sw), NULL, 0u, NULL);

        uint32_t sw_slot = 0u, sw_gen = 0u;
        int rc_res_sw = vk->resolve_tex_slot(vk->ctx, VK_WIRE_SWAPCHAIN_TEX_ID, &sw_slot, &sw_gen);
        bs_tex_id sw_tid = vk->resolve_tex_id(vk->ctx, VK_WIRE_SWAPCHAIN_TEX_ID);

        uint8_t *gray = (uint8_t *)bs_mem_host_calloc(NULL, (size_t)W * H * 4u, 1u);
        for (uint32_t i = 0u; i < W * H * 4u; i += 4u) {
            gray[i + 0u] = 188u; gray[i + 1u] = 188u; gray[i + 2u] = 188u; gray[i + 3u] = 255u;
        }
        struct bs_core_cmd_enc *uce = fs->vt->enc_primary(fs->cmd);
        fs->vt->enc_begin(uce);
        bs_core_upload_tex_desc_t ud = { sw_slot, sw_gen, W, H, W * 4u, 0u };
        int rc_up = fs->vt->upload_texture(fs->cmd, uce, sw_tid, &ud, gray, W * H * 4u);
        fs->vt->enc_end(uce);
        ds->vt->commit_encoders(ds->display, &uce, 1u, 2ull);
        ss->vt->wait_idle(ss->sync, 5000u);
        bs_mem_host_free(NULL, gray);

        bs_polish_pfx_stage_params_t cp;
        (void)bs_mem_zero(NULL, &cp, sizeof(cp));
        cp.cas.sharpness = 0.50f;
        (void)ps->vt->pfx_configure_stage(ps->polish, BS_POLISH_PFX_STAGE_CAS, 1u, &cp);

        bs_polish_pfx_stats_t sb5 = { 0 }, sa5 = { 0 };
        ps->vt->pfx_get_stats(ps->polish, &sb5);

        vk_present_pkt_t pr;
        (void)bs_mem_zero(NULL, &pr, sizeof(pr));
        pr.frame_n = 3u; pr.flags = 0u; pr.swapchain_count = 1u; pr.image_index = 0u;
        int rc_pr = vk->exec_op(vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
        ss->vt->wait_idle(ss->sync, 5000u);
        ps->vt->pfx_get_stats(ps->polish, &sa5);

        uint32_t pres_slot = 0u, pres_gen = 0u;
        int rc_res_out = vk->resolve_tex_slot(vk->ctx, VK_WIRE_PRESENT_OUT_TEX_ID, &pres_slot, &pres_gen);
        bs_tex_id pres_tid = vk->resolve_tex_id(vk->ctx, VK_WIRE_PRESENT_OUT_TEX_ID);
        uint8_t *rb = (uint8_t *)bs_mem_host_calloc(NULL, (size_t)W * H * 4u, 1u);
        int rc_rb = fs->vt->readback_texture(fs->cmd, pres_tid, 0u, pres_slot, pres_gen,
                                             W, H, W * 4u, rb, W * H * 4u);
        uint8_t out_b = rb[(32u * W + 32u) * 4u + 0u];
        uint8_t out_g = rb[(32u * W + 32u) * 4u + 1u];
        uint8_t out_r = rb[(32u * W + 32u) * 4u + 2u];
        bs_mem_host_free(NULL, rb);

        (void)ps->vt->pfx_configure_stage(ps->polish, BS_POLISH_PFX_STAGE_CAS, 0u, NULL);

        int ok5 = (rc_sw == BS_FORGE_OK) && (rc_res_sw == BS_FORGE_OK) && (rc_res_out == BS_FORGE_OK) &&
                  (pres_slot != sw_slot) && (rc_up == BS_CORE_OK) && (rc_pr == BS_FORGE_OK) &&
                  (rc_rb == BS_CORE_OK) &&
                  (sa5.lane1_compute_dispatches == sb5.lane1_compute_dispatches + 1ull) &&
                  (out_r >= 184u && out_r <= 192u) &&
                  (out_g >= 184u && out_g <= 192u) &&
                  (out_b >= 184u && out_b <= 192u);
        if (!ok5) {
            fprintf(stderr, "[FAIL] T5_VK_SRGB_SWAPCHAIN_NO_DOUBLE_GAMMA_GPU: sw=%d up=%d pr=%d rb=%d l1=%llu->%llu out_rgb=(%u,%u,%u) exp~188\n",
                    rc_sw, rc_up, rc_pr, rc_rb,
                    (unsigned long long)sb5.lane1_compute_dispatches,
                    (unsigned long long)sa5.lane1_compute_dispatches,
                    out_r, out_g, out_b);
            fails++;
        } else {
            printf("[PASS] T5_VK_SRGB_SWAPCHAIN_NO_DOUBLE_GAMMA_GPU: BGRA8_sRGB(188) -> CAS -> BGRA8(%u,%u,%u) exact gamma\n",
                   out_r, out_g, out_b);
        }
    }

    if (vk && vk->flush_compiles) vk->flush_compiles(vk->ctx);
    if (vk && vk->get_shader_stats) {
        p_vk_shader_stats_t sst;
        vk->get_shader_stats(vk->ctx, &sst);
        if (sst.rejected || sst.noop_fallbacks || sst.metal_compile_failed || sst.silent_drops) {
            fprintf(stderr, "[FAIL] VK_POLISH_AUTOHOOKS shader_reject: rej=%u noop=%u mtl=%u drop=%u (%s)\n",
                    sst.rejected, sst.noop_fallbacks, sst.metal_compile_failed, sst.silent_drops,
                    sst.last_reject_reason);
            fails++;
        }
    }
    bs_host_destroy(host);

    /* T6: BLACKSMITH_PFX_CAS=false / BLACKSMITH_PFX_BLOOM=off must NOT enable stages */
    {
        setenv("BLACKSMITH_PFX_CAS", "false", 1);
        setenv("BLACKSMITH_PFX_BLOOM", "off", 1);
        bs_host_t *h6 = make_headless_host();
        const bs_forge_polish_service_v1_t *p6 = h6
            ? (const bs_forge_polish_service_v1_t *)bs_host_lookup_service(h6, BS_FORGE_SERVICE_POLISH_V1)
            : NULL;
        uint32_t cas_en = 99u; float cas_sh = -1.0f;
        int got = (p6 && p6->vt->pfx_get_cas_state) ? p6->vt->pfx_get_cas_state(p6->polish, &cas_en, &cas_sh) : -1;
        bs_polish_pfx_stats_t pst6;
        (void)bs_mem_zero(NULL, &pst6, sizeof(pst6));
        if (p6 && p6->vt->pfx_get_stats) p6->vt->pfx_get_stats(p6->polish, &pst6);
        unsetenv("BLACKSMITH_PFX_CAS");
        unsetenv("BLACKSMITH_PFX_BLOOM");
        if (!h6 || got != BS_CORE_OK || cas_en != 0u || pst6.active_stages != 0u) {
            fprintf(stderr, "[FAIL] T6_POSTFX_ENV_FALSE_INACTIVE: got=%d cas_en=%u active=%u\n",
                    got, cas_en, pst6.active_stages);
            fails++;
        } else {
            printf("[PASS] T6_POSTFX_ENV_FALSE_INACTIVE\n");
        }
        bs_host_destroy(h6);
    }

    /* T7: Upscaler CAS never clobbers explicit user CAS or sibling upscaler CAS */
    {
        setenv("BLACKSMITH_PFX_CAS", "0.80", 1);
        bs_host_t *h7 = make_headless_host();
        int ok7 = (h7 &&
                   bs_host_register_contract(h7, p_fsr_get_contract_v1()) == BS_FORGE_OK &&
                   bs_host_register_contract(h7, p_dlss_get_contract_v1()) == BS_FORGE_OK);
        unsetenv("BLACKSMITH_PFX_CAS");
        const bs_forge_polish_service_v1_t *p7 = h7
            ? (const bs_forge_polish_service_v1_t *)bs_host_lookup_service(h7, BS_FORGE_SERVICE_POLISH_V1)
            : NULL;
        const p_fsr_service_v1_t  *fs7 = h7 ? (const p_fsr_service_v1_t *)bs_host_lookup_service(h7, P_FSR_SERVICE_NAME) : NULL;
        const p_dlss_service_v1_t *dl7 = h7 ? (const p_dlss_service_v1_t *)bs_host_lookup_service(h7, P_DLSS_SERVICE_NAME) : NULL;

        p_fsr_create_desc_t fcd;
        (void)bs_mem_zero(NULL, &fcd, sizeof(fcd));
        fcd.max_render_w = 128u; fcd.max_render_h = 128u; fcd.max_upscale_w = 256u; fcd.max_upscale_h = 256u;
        fcd.color_mtl_fmt = 115u; fcd.output_mtl_fmt = 115u; fcd.depth_mtl_fmt = 252u; fcd.motion_mtl_fmt = 105u;
        uint32_t fh = 0u;
        int f_ok = (ok7 && fs7 && fs7->create_ctx(fs7->ctx, &fcd, &fh) == BS_FORGE_OK && fh > 0u);
        p_fsr_dispatch_desc_t fdd;
        (void)bs_mem_zero(NULL, &fdd, sizeof(fdd));
        fdd.ctx_handle = fh; fdd.enable_sharpening = 1u; fdd.sharpness = 0.40f;
        bs_core_fx_encode_t fxp;
        if (f_ok) (void)fs7->prepare_dispatch(fs7->ctx, &fdd, &fxp);
        if (f_ok) fs7->destroy_ctx(fs7->ctx, fh);
        uint32_t u_en = 0u; float u_sh = 0.0f;
        if (p7) (void)p7->vt->pfx_get_cas_state(p7->polish, &u_en, &u_sh);
        int user_preserved = (u_en == 1u && fabsf(u_sh - 0.80f) < 1e-3f);

        if (p7) (void)p7->vt->pfx_configure_stage(p7->polish, BS_POLISH_PFX_STAGE_CAS, 0u, NULL);
        fh = 0u;
        f_ok = (f_ok && fs7->create_ctx(fs7->ctx, &fcd, &fh) == BS_FORGE_OK && fh > 0u);
        p_dlss_create_desc_t dcd;
        (void)bs_mem_zero(NULL, &dcd, sizeof(dcd));
        dcd.feature = P_DLSS_FEATURE_SR; dcd.render_w = 128u; dcd.render_h = 128u;
        dcd.output_w = 256u; dcd.output_h = 256u;
        dcd.color_mtl_fmt = 115u; dcd.output_mtl_fmt = 115u; dcd.depth_mtl_fmt = 252u; dcd.motion_mtl_fmt = 105u;
        uint32_t dh = 0u;
        int d_ok = (ok7 && dl7 && dl7->create_feature(dl7->ctx, &dcd, &dh) == BS_FORGE_OK && dh > 0u);
        fdd.ctx_handle = fh; fdd.enable_sharpening = 1u; fdd.sharpness = 0.40f;
        p_dlss_eval_desc_t ded;
        (void)bs_mem_zero(NULL, &ded, sizeof(ded));
        ded.feature_handle = dh; ded.sharpness = 0.70f;
        if (f_ok) (void)fs7->prepare_dispatch(fs7->ctx, &fdd, &fxp);
        if (d_ok) (void)dl7->prepare_eval(dl7->ctx, &ded, &fxp);
        if (f_ok) fs7->destroy_ctx(fs7->ctx, fh);
        uint32_t sib_en = 0u; float sib_sh = 0.0f;
        if (p7) (void)p7->vt->pfx_get_cas_state(p7->polish, &sib_en, &sib_sh);
        int sibling_preserved = (sib_en == 1u && fabsf(sib_sh - 0.70f) < 1e-3f);
        if (d_ok) dl7->release_feature(dl7->ctx, dh);
        uint32_t off_en = 99u; float off_sh = 99.0f;
        if (p7) (void)p7->vt->pfx_get_cas_state(p7->polish, &off_en, &off_sh);
        if (!ok7 || !f_ok || !d_ok || !user_preserved || !sibling_preserved || off_en != 0u) {
            fprintf(stderr, "[FAIL] T7_POSTFX_CAS_USER_AND_SIBLING_ISOLATION\n");
            fails++;
        } else {
            printf("[PASS] T7_POSTFX_CAS_USER_AND_SIBLING_ISOLATION\n");
        }
        bs_host_destroy(h7);
    }

    /* T8: Shutting down FSR with an active SR context releases its CAS ownership */
    {
        bs_host_t *h8 = make_headless_host();
        bs_forge_t *f8 = h8 ? bs_host_get_forge(h8) : NULL;
        const bs_forge_polish_service_v1_t *p8 = h8
            ? (const bs_forge_polish_service_v1_t *)bs_host_lookup_service(h8, BS_FORGE_SERVICE_POLISH_V1)
            : NULL;

        bs_forge_services_v1_t svc;
        (void)bs_mem_zero(NULL, &svc, sizeof(svc));
        svc.size = (uint32_t)sizeof(svc); svc.abi_version = BS_FORGE_ABI_VERSION;
        svc.host_ctx = f8;
        svc.lookup_service = autohooks_forge_lookup_cb;
        const bs_forge_services_contract_v1_t *fsr_abi = p_fsr_get_contract_v1();
        void *fsr_ctx = NULL;
        int init_ok = (h8 && f8 && fsr_abi && fsr_abi->init(&svc, &fsr_ctx) == BS_FORGE_OK && fsr_ctx != NULL);
        const p_fsr_service_v1_t *fs8 = init_ok
            ? (const p_fsr_service_v1_t *)fsr_abi->query_service(fsr_ctx, P_FSR_SERVICE_NAME) : NULL;

        p_fsr_create_desc_t fcd;
        (void)bs_mem_zero(NULL, &fcd, sizeof(fcd));
        fcd.max_render_w = 128u; fcd.max_render_h = 128u; fcd.max_upscale_w = 256u; fcd.max_upscale_h = 256u;
        fcd.color_mtl_fmt = 115u; fcd.output_mtl_fmt = 115u; fcd.depth_mtl_fmt = 252u; fcd.motion_mtl_fmt = 105u;
        uint32_t fh = 0u;
        int h_ok = (fs8 && fs8->create_ctx(fs8->ctx, &fcd, &fh) == BS_FORGE_OK && fh > 0u);
        p_fsr_dispatch_desc_t fdd;
        (void)bs_mem_zero(NULL, &fdd, sizeof(fdd));
        fdd.ctx_handle = fh; fdd.enable_sharpening = 1u; fdd.sharpness = 0.55f;
        bs_core_fx_encode_t fxp;
        if (h_ok) (void)fs8->prepare_dispatch(fs8->ctx, &fdd, &fxp);
        uint32_t b_en = 0u, a_en = 99u; float b_sh = 0.0f, a_sh = 99.0f;
        if (p8) (void)p8->vt->pfx_get_cas_state(p8->polish, &b_en, &b_sh);
        if (init_ok) fsr_abi->shutdown(fsr_ctx);
        if (p8) (void)p8->vt->pfx_get_cas_state(p8->polish, &a_en, &a_sh);
        if (!init_ok || !h_ok || b_en != 1u || a_en != 0u) {
            fprintf(stderr, "[FAIL] T8_UPSCALER_SHUTDOWN_RELEASES_CAS: init=%d h=%d before=%u after=%u\n",
                    init_ok, h_ok, b_en, a_en);
            fails++;
        } else {
            printf("[PASS] T8_UPSCALER_SHUTDOWN_RELEASES_CAS\n");
        }
        bs_host_destroy(h8);
    }

    printf("VK_POLISH_AUTOHOOKS_GPU_SUMMARY: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
