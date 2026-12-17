/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_live_capture_gpu.c
 * Real Metal 4 GPU end-to-end test for Kind 3 Live Capture & GPU Profile Telemetry:
 *   1) samplers_live.txt (decoded filter/mip/aniso/addressing/LOD)
 *   2) descriptors_live.txt (parent/bmip/blay/mlod/swiz/up view metadata)
 *   3) bindless_live.txt (live ds/slice/elem -> vtex -> core_slot map)
 *   4) draw_slices_live.txt (per-draw VB0/IB/UBO/Push micro-slices)
 *   5) rt_pipes_live.txt + shaders_live/mod_*_{rgen,rmiss}.spv + TRACE_RAYS vrt=/cpso=
 *   6) Clean follow-up frame N+1 gpu_profile_live.txt (zero pass_probe stall bias)
 * 100% bs_mem* for all memory operations.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "p_vk_kit_spirv_test_fixtures.h"
#include "bs_abi_window_types.h"
#include "bs_bellows_os.h"
#include "bs_nibbler.h"
#include "bs_smelter.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LC_UMA_BYTES (2u * 1024u * 1024u)
#define LC_FMT_BGRA8 44u
#define LC_FMT_RGBA8 37u
#define LC_RT_USAGE  (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC | \
                      VK_WIRE_IMG_USAGE_TRANSFER_DST | VK_WIRE_IMG_USAGE_SAMPLED)

static int lc_run_session_combined_test(void) {
    const char *sdir = "/tmp/bs_test_live_capture_k3_sess";
    (void)bs_os_remove_tree(sdir);
    (void)bs_os_mkdir_p(sdir);
    setenv("BS_CAPTURE_DIR", sdir, 1);
    unsetenv("MTLF_VK_CAPTURE_DIR");

    bs_nibbler_create_desc_t nd;
    bs_mem_zero(NULL, &nd, sizeof(nd));
    nd.capture_dir  = sdir;
    nd.initial_mode = BS_NIBBLER_CAPTURE;
    bs_nibbler_t *nib = bs_nibbler_create(&nd);
    bs_core_create_info_t cci;
    bs_mem_zero(NULL, &cci, sizeof(cci));
    cci.nibbler      = nib;
    cci.nibbler_mode = BS_NIBBLER_CAPTURE;
    bs_core_t *core = nib ? bs_core_create(&cci) : NULL;
    unsetenv("BS_CAPTURE_DIR");
    bs_forge_create_info_t fci;
    bs_mem_zero(NULL, &fci, sizeof(fci));
    fci.core = core; fci.async_workers = 1u;
    bs_forge_t *forge = core ? bs_forge_create(&fci) : NULL;
    int reg_ok = (forge && bs_forge_register_contract(forge, p_vk_get_contract_v1()) == BS_FORGE_OK);
    p_vk_service_v1_t *vk = reg_ok ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge, P_VK_SERVICE_NAME) : NULL;
    if (!vk) {
        if (forge) bs_forge_destroy(forge);
        if (core) bs_core_destroy(core);
        if (nib) bs_nibbler_destroy(nib);
        (void)bs_os_remove_tree(sdir);
        return 0;
    }

    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(NULL, &sc, sizeof(sc));
    sc.width = 32u; sc.height = 32u; sc.vk_format = LC_FMT_BGRA8; sc.windowed = 1u;
    vk->exec_op(vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    uint8_t cbuf[512];
    vk_cb_t cb;
    vk_cb_init(&cb, NULL, cbuf, (uint32_t)sizeof(cbuf));
    const float clr[4] = { 0.1f, 0.4f, 0.7f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, VK_WIRE_SWAPCHAIN_TEX_ID, LC_FMT_BGRA8, 32u, 32u, clr);
    vk_cb_end_rp(&cb);

    uint32_t hk = BS_WINDOW_HOTKEY_FRAME_CAPTURE;
    (void)bs_forge_dispatch_event(forge, BS_FORGE_EVENT_HOTKEY, &hk, (uint32_t)sizeof(hk));
    vk_present_pkt_t pr;
    bs_mem_zero(NULL, &pr, sizeof(pr));
    pr.frame_n = 1u; vk->exec_op(vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk->exec_cmdbuf(vk->ctx, NULL, cb.buf, cb.len);
    pr.frame_n = 2u; vk->exec_op(vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk->exec_cmdbuf(vk->ctx, NULL, cb.buf, cb.len);
    pr.frame_n = 3u; vk->exec_op(vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(core, 5000u);

    bs_forge_destroy(forge);
    bs_core_destroy(core);
    bs_nibbler_destroy(nib);

    char ar_path[256], loose_dir[256], fbuf[4096], lbuf[4096], gpbuf[8192], mbuf[512];
    snprintf(ar_path, sizeof(ar_path), "%s/nibbler.nibble", sdir);
    snprintf(loose_dir, sizeof(loose_dir), "%s/live_001", sdir);
    bs_nibbler_archive_t *ar = bs_nibbler_archive_read_open(NULL, ar_path);
    const char *uz_argv[4] = { "/usr/bin/unzip", "-t", ar_path, NULL };
    int ok = (ar != NULL && !bs_os_path_exists(loose_dir) &&
              bs_os_run_quiet(uz_argv) == 0 &&
              vk_test_nib_read_str(ar, "manifest.json", mbuf, sizeof(mbuf)) &&
              strstr(mbuf, "\"kind\":\"session\"") != NULL &&
              vk_test_nib_read_str(ar, "nibble128.log", lbuf, sizeof(lbuf)) &&
              strstr(lbuf, "BS_NIBBLER CAPTURE SESSION STARTED") != NULL &&
              vk_test_nib_read_str(ar, "frames/live_001/frame_live.txt", fbuf, sizeof(fbuf)) &&
              strstr(fbuf, "BLACKSMITH VK LIVE FRAME CAPTURE") != NULL &&
              vk_test_nib_read_str(ar, "frames/live_001/gpu_profile_live.txt", gpbuf, sizeof(gpbuf)) &&
              strstr(gpbuf, "MTLF_CORE_PASS_TIMING") != NULL);
    bs_nibbler_archive_read_close(ar);
    (void)bs_os_remove_tree(sdir);
    return ok;
}

static void lc_setup_dsl_and_pl(vk_test_env_t *e) {
    /* DSL 1: b0 = UBO (6), b1 = COMBINED_IMAGE_SAMPLER (1) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl1;
    bs_mem_zero(e->mem, &dsl1, sizeof(dsl1));
    dsl1.h.dsl_id = 1u; dsl1.h.decl_count = 2u;
    dsl1.d[0].binding = 0u; dsl1.d[0].desc_type = 6u; dsl1.d[0].count = 1u; dsl1.d[0].stage_flags = 0x11u;
    dsl1.d[1].binding = 1u; dsl1.d[1].desc_type = 1u; dsl1.d[1].count = 1u; dsl1.d[1].stage_flags = 0x10u;
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u;
    dc.data_ref.offset = vk_test_uma_stage(e, &dsl1, (uint32_t)sizeof(dsl1));
    dc.data_ref.length = (uint32_t)sizeof(dsl1);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    /* DSL 2: b0 = bindless SAMPLED_IMAGE array (count=1024 > 512 Tier-2 bindless threshold) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl2;
    bs_mem_zero(e->mem, &dsl2, sizeof(dsl2));
    dsl2.h.dsl_id = 2u; dsl2.h.decl_count = 1u;
    dsl2.d[0].binding = 0u; dsl2.d[0].desc_type = 2u; dsl2.d[0].count = 1024u;
    dsl2.d[0].stage_flags = 0x10u; dsl2.d[0].binding_flags = 4u; dsl2.d[0].flags = 1u;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 2u;
    dc.data_ref.offset = vk_test_uma_stage(e, &dsl2, (uint32_t)sizeof(dsl2));
    dc.data_ref.length = (uint32_t)sizeof(dsl2);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl;
    bs_mem_zero(e->mem, &pl, sizeof(pl));
    pl.pl_id = 1u; pl.set_count = 2u; pl.dsl_ids[0] = 1u; pl.dsl_ids[1] = 2u;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u;
    dc.data_ref.offset = vk_test_uma_stage(e, &pl, (uint32_t)sizeof(pl));
    dc.data_ref.length = (uint32_t)sizeof(pl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    /* DSL 3 + PL 3: RT layout matching kSpvD4RtRgen (set=0 b0=ACCEL_STRUCT, b1=SSBO) */
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl3;
    bs_mem_zero(e->mem, &dsl3, sizeof(dsl3));
    dsl3.h.dsl_id = 3u; dsl3.h.decl_count = 2u;
    dsl3.d[0].binding = 0u; dsl3.d[0].desc_type = 1000150000u; dsl3.d[0].count = 1u; dsl3.d[0].stage_flags = 0x3F00u;
    dsl3.d[1].binding = 1u; dsl3.d[1].desc_type = 7u;          dsl3.d[1].count = 1u; dsl3.d[1].stage_flags = 0x3F00u;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 3u;
    dc.data_ref.offset = vk_test_uma_stage(e, &dsl3, (uint32_t)sizeof(dsl3));
    dc.data_ref.length = (uint32_t)sizeof(dsl3);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    bs_mem_zero(e->mem, &pl, sizeof(pl));
    pl.pl_id = 3u; pl.set_count = 1u; pl.dsl_ids[0] = 3u;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 3u;
    dc.data_ref.offset = vk_test_uma_stage(e, &pl, (uint32_t)sizeof(pl));
    dc.data_ref.length = (uint32_t)sizeof(pl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
}

static void lc_setup_rt_pipe(vk_test_env_t *e) {
    vk_test_upload_shader(e, 10u, kSpvD4RtRgen,  kSpvD4RtRgenWords);
    vk_test_upload_shader(e, 11u, kSpvD4RtRmiss, kSpvD4RtRmissWords);
    struct {
        vk_wire_rt_stage_t stages[2];
        vk_wire_rt_group_t groups[2];
    } rt_pay;
    bs_mem_zero(e->mem, &rt_pay, sizeof(rt_pay));
    rt_pay.stages[0].stage  = BS_SMELTER_STAGE_RGEN;
    rt_pay.stages[0].mod_id = 10u;
    (void)bs_mem_copy(e->mem, rt_pay.stages[0].entry, sizeof(rt_pay.stages[0].entry), "main", 5u);
    rt_pay.stages[1].stage  = BS_SMELTER_STAGE_RMISS;
    rt_pay.stages[1].mod_id = 11u;
    (void)bs_mem_copy(e->mem, rt_pay.stages[1].entry, sizeof(rt_pay.stages[1].entry), "main", 5u);
    for (uint32_t g = 0u; g < 2u; g++) {
        rt_pay.groups[g].type        = VK_RT_GROUP_GENERAL;
        rt_pay.groups[g].general_idx = g;
        rt_pay.groups[g].chit_idx    = VK_RT_SBT_UNUSED;
        rt_pay.groups[g].ahit_idx    = VK_RT_SBT_UNUSED;
        rt_pay.groups[g].isect_idx   = VK_RT_SBT_UNUSED;
    }
    vk_create_rt_pipe_pkt_t rp;
    bs_mem_zero(e->mem, &rp, sizeof(rp));
    rp.vrt_id             = 1u;
    rp.pl_id              = 3u;
    rp.max_recursion      = 2u;
    rp.stage_count        = 2u;
    rp.group_count        = 2u;
    rp.payload_bytes      = (uint32_t)sizeof(rt_pay);
    rp.payload_ref.offset = vk_test_uma_stage(e, &rt_pay, (uint32_t)sizeof(rt_pay));
    rp.payload_ref.length = (uint32_t)sizeof(rt_pay);
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_RT_PIPE, &rp, (uint32_t)sizeof(rp), NULL, 0u, NULL);
}

static void lc_setup_resources(vk_test_env_t *e) {
    /* Swapchain + color RT 200 + 2-mip sampled image 201 + subresource view 202 (bmip=1, BGRA swiz=0x6345 -> mtl 0x80005234) */
    vk_create_swapchain_pkt_t sc;
    bs_mem_zero(e->mem, &sc, sizeof(sc));
    sc.width = 64u; sc.height = 64u; sc.vk_format = LC_FMT_BGRA8; sc.windowed = 1u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);

    vk_test_create_img(e, 200u, 32u, 32u, LC_FMT_RGBA8, LC_RT_USAGE);
    vk_create_img_pkt_t ci;
    bs_mem_zero(e->mem, &ci, sizeof(ci));
    ci.slot = 201u; ci.gen = 1u; ci.width = 16u; ci.height = 16u;
    ci.pixel_format = LC_FMT_RGBA8; ci.mip_levels = 2u; ci.array_layers = 1u;
    ci.vk_usage = VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_TRANSFER_DST;
    ci.reserved = 1u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);
    vk_test_track_img(e, 201u);

    uint32_t px16[16u * 16u];
    for (uint32_t i = 0u; i < 256u; i++) px16[i] = 0xFF00FF00u;
    vk_upload_img_pkt_t up;
    bs_mem_zero(e->mem, &up, sizeof(up));
    up.slot = 201u; up.gen = 1u; up.width = 16u; up.height = 16u;
    up.depth = 1u; up.layer_count = 1u; up.aspect_mask = 1u;
    up.data_ref.offset = vk_test_uma_stage(e, px16, (uint32_t)sizeof(px16));
    up.data_ref.length = (uint32_t)sizeof(px16);
    e->vk->exec_op(e->vk->ctx, VK_KIND_UPLOAD_IMAGE, &up, (uint32_t)sizeof(up), NULL, 0u, NULL);

    vk_create_img_view_pkt_t vp;
    bs_mem_zero(e->mem, &vp, sizeof(vp));
    vp.slot = 202u; vp.gen = 1u; vp.src_slot = 201u; vp.src_gen = 1u;
    vp.pixel_format = LC_FMT_RGBA8; vp.tex_type = 1u;
    vp.base_mip = 1u; vp.mip_count = 1u; vp.base_layer = 0u; vp.layer_count = 1u;
    vp.swizzle = 0x6345u; vp.min_lod = 0.0f; vp.reserved = 1u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(e, 202u);

    /* Custom sampler 11: linear min/mag, aniso=8, clamp_to_edge, lod_bias=0.5, min=1.0, max=7.0 */
    vk_create_sampler_pkt_t sp;
    bs_mem_zero(e->mem, &sp, sizeof(sp));
    sp.slot = 11u; sp.gen = 1u; sp.has_ci = 1u;
    sp.mag_filter = 1u; sp.min_filter = 1u; sp.mipmap_mode = 1u;
    sp.addr_u = 2u; sp.addr_v = 2u; sp.addr_w = 2u;
    sp.aniso_enable = 1u; sp.max_anisotropy = 8.0f;
    sp.mip_lod_bias = 0.5f; sp.min_lod = 1.0f; sp.max_lod = 7.0f;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

    /* VB 300, IB 301, UBO 302 */
    vk_test_create_dev_mem(e, 1u, 65536u);
    vk_test_bind_buf(e, 1u, 300u, 256u, 0u);
    vk_test_bind_buf(e, 1u, 301u, 256u, 256u);
    vk_test_bind_buf(e, 1u, 302u, 256u, 512u);

    lc_setup_dsl_and_pl(e);
    vk_test_alloc_ds(e, 1u, 1u);
    vk_test_alloc_ds(e, 2u, 2u);
    vk_test_write_ds_buf(e, 1u, 0u, 6u, 302u, 256u);
    vk_test_write_ds_img(e, 1u, 1u, 0u, 1u, 202u, 11u);
    vk_test_write_ds_img(e, 2u, 0u, 7u, 2u, 201u, 0u);

    vk_test_upload_shader(e, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(e, 2u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_create_gfx_pso(e, 1u, 1u, 1u, 2u, LC_FMT_RGBA8, 32u, 32u);
    lc_setup_rt_pipe(e);
    vk_test_flush_pipelines(e);
}

static void lc_emit_frame(vk_test_env_t *e, int with_trace_rays) {
    const float vb_data[4]  = { 1.5f, -2.25f, 0.5f, 1.0f };
    const uint16_t ib_data[4] = { 0u, 1u, 2u, 0u };
    struct { uint32_t magic; float scale; uint32_t pad[2]; } ubo_data = { 0xDEADBEEFu, 42.5f, { 0u, 0u } };
    uint32_t vb_off  = vk_test_uma_stage(e, vb_data, (uint32_t)sizeof(vb_data));
    uint32_t ib_off  = vk_test_uma_stage(e, ib_data, (uint32_t)sizeof(ib_data));
    uint32_t ubo_off = vk_test_uma_stage(e, &ubo_data, (uint32_t)sizeof(ubo_data));

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_update_buf(&cb, 300u, vb_off,  (uint32_t)sizeof(vb_data));
    vk_cb_update_buf(&cb, 301u, ib_off,  (uint32_t)sizeof(ib_data));
    vk_cb_update_buf(&cb, 302u, ubo_off, (uint32_t)sizeof(ubo_data));

    const float clr[4] = { 0.1f, 0.2f, 0.3f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 200u, LC_FMT_RGBA8, 32u, 32u, clr);
    vk_cb_bind_pipe(&cb, 1u, 0u);
    vk_cb_set_vp_sc(&cb, 32u, 32u);
    vk_cb_bind_ds(&cb, 0u, 1u, 1u, 0u);
    vk_cb_bind_ds(&cb, 1u, 2u, 1u, 0u);
    {
        struct { vk_cmd_push_const_t h; uint32_t w0; float f1; uint32_t pad[2]; } pc;
        bs_mem_zero(e->mem, &pc, sizeof(pc));
        pc.h.h.op = VK_CMD_PUSH_CONST; pc.h.h.size = (uint16_t)sizeof(pc);
        pc.h.byte_len = 16u; pc.h.stage_flags = 0x11u; pc.h.pl_id = 1u;
        pc.w0 = 0xCAFEBABEu; pc.f1 = 3.25f;
        vk_cb_emit(&cb, &pc, (uint32_t)sizeof(pc));

        vk_cmd_bind_vb_t bvb = { .h = { VK_CMD_BIND_VB, (uint16_t)sizeof(bvb) }, .slot = 300u, .gen = 1u };
        vk_cb_emit(&cb, &bvb, (uint32_t)sizeof(bvb));
        vk_cmd_bind_ib_t bib = { .h = { VK_CMD_BIND_IB, (uint16_t)sizeof(bib) }, .slot = 301u, .gen = 1u, .index_type = 0u };
        vk_cb_emit(&cb, &bib, (uint32_t)sizeof(bib));
        vk_cmd_draw_indexed_t di;
        bs_mem_zero(e->mem, &di, sizeof(di));
        di.h.op = VK_CMD_DRAW_INDEXED; di.h.size = (uint16_t)sizeof(di);
        di.index_count = 3u; di.instance_count = 1u;
        vk_cb_emit(&cb, &di, (uint32_t)sizeof(di));
    }
    vk_cb_end_rp(&cb);

    if (with_trace_rays) {
        vk_cmd_bind_pipe_t rtb;
        bs_mem_zero(e->mem, &rtb, sizeof(rtb));
        rtb.h.op = VK_CMD_BIND_PIPE; rtb.h.size = (uint16_t)sizeof(rtb);
        rtb.pso_slot = 1u; rtb.is_compute = 2u; rtb.bind_point = VK_WIRE_BP_RT;
        vk_cb_emit(&cb, &rtb, (uint32_t)sizeof(rtb));
        vk_cmd_trace_rays_t tr;
        bs_mem_zero(e->mem, &tr, sizeof(tr));
        tr.h.op = VK_CMD_TRACE_RAYS; tr.h.size = (uint16_t)sizeof(tr);
        tr.width = 4u; tr.height = 4u; tr.depth = 1u;
        vk_cb_emit(&cb, &tr, (uint32_t)sizeof(tr));
    }

    const float sw_clr[4] = { 0.0f, 0.75f, 0.25f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, VK_WIRE_SWAPCHAIN_TEX_ID, LC_FMT_BGRA8, 64u, 64u, sw_clr);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);

    vk_present_pkt_t pr;
    bs_mem_zero(e->mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++e->frame_n);
    e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
}

int main(void) {
    const char *cap_dir = "/tmp/bs_test_live_capture_k3";
    (void)bs_os_remove_tree(cap_dir);
    setenv("BS_CAPTURE_DIR", cap_dir, 1);
    unsetenv("MTLF_VK_CAPTURE_DIR");

    vk_test_env_t env;
    int booted = vk_test_env_boot(&env, LC_UMA_BYTES);
    unsetenv("BS_CAPTURE_DIR");
    if (!booted) { vk_test_env_destroy(&env); return 1; }
    lc_setup_resources(&env);

    /* Frame 1: trigger Ctrl+Cmd+K hotkey before present so Frame 2 is captured into live_001/ */
    uint32_t hk = BS_WINDOW_HOTKEY_FRAME_CAPTURE;
    (void)bs_forge_dispatch_event(env.forge, BS_FORGE_EVENT_HOTKEY, &hk, (uint32_t)sizeof(hk));
    vk_present_pkt_t pr;
    bs_mem_zero(env.mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++env.frame_n);
    env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);

    /* Frame 2 (Captured Frame N): indexed draw + sampler + view + bindless + RT TRACE_RAYS */
    lc_emit_frame(&env, 1);
    /* Frame 3 (Clean Follow-Up Frame N+1): runs at full speed -> flushes gpu_profile_live.txt on present! */
    lc_emit_frame(&env, 0);
    vk_test_wait_idle(env.core, 10000u);

    /* Cleanly destroy custom sampler 11 before teardown leak audit */
    vk_destroy_res_pkt_t dr;
    bs_mem_zero(env.mem, &dr, sizeof(dr));
    dr.slot_kind = BS_CORE_SLOT_SAMPLER; dr.slot = 11u; dr.gen = 1u;
    env.vk->exec_op(env.vk->ctx, VK_KIND_DESTROY_RES, &dr, (uint32_t)sizeof(dr), NULL, 0u, NULL);
    vk_test_env_destroy(&env);

    char fbuf[8192], dbuf[8192], sbuf[4096], bbuf[4096], drbuf[8192], rtbuf[4096], gpbuf[16384], mbuf[512];
    const char *ar_path = "/tmp/bs_test_live_capture_k3/live_001.nibble";
    bs_nibbler_archive_t *ar = bs_nibbler_archive_read_open(NULL, ar_path);
    int ok_no_dir = !bs_os_path_exists("/tmp/bs_test_live_capture_k3/live_001") &&
                    !bs_os_path_exists("/tmp/bs_test_live_capture_k3/.nibble_stage_live_001") &&
                    !bs_os_path_exists("/tmp/bs_test_live_capture_k3/.nibble_prof_live_001.txt");
    const char *uz_argv[4] = { "/usr/bin/unzip", "-t", ar_path, NULL };
    int ok_zip = (ar != NULL && bs_os_run_quiet(uz_argv) == 0 &&
                  vk_test_nib_read_str(ar, "manifest.json", mbuf, sizeof(mbuf)) &&
                  strstr(mbuf, "\"format\":\"nibble\"") != NULL);
    int ok_f = vk_test_nib_read_str(ar, "frame_live.txt", fbuf, sizeof(fbuf)) &&
               strstr(fbuf, "TRACE_RAYS 4x4x1 vrt=1 cpso=") != NULL;
    int ok_d = vk_test_nib_read_str(ar, "descriptors_live.txt", dbuf, sizeof(dbuf)) &&
               strstr(dbuf, "vtex=202:") != NULL && strstr(dbuf, "parent=201") != NULL &&
               strstr(dbuf, "bmip=1") != NULL && strstr(dbuf, "mlod=0.00") != NULL &&
               strstr(dbuf, "swiz=0x80005234") != NULL;
    int ok_s = vk_test_nib_read_str(ar, "samplers_live.txt", sbuf, sizeof(sbuf)) &&
               strstr(sbuf, "smp=11 ") != NULL && strstr(sbuf, "min=lin mag=lin mip=lin aniso=8") != NULL &&
               strstr(sbuf, "addr=(clamp,clamp,clamp)") != NULL &&
               strstr(sbuf, "lod=(bias=0.50 min=1.00 max=7.00)") != NULL;
    int ok_b = vk_test_nib_read_str(ar, "bindless_live.txt", bbuf, sizeof(bbuf)) &&
               strstr(bbuf, "ds=2 sl=0 el=7 vtex=201") != NULL &&
               strstr(bbuf, "BINDLESS_SUMMARY total=1") != NULL;
    int ok_dr = vk_test_nib_read_str(ar, "draw_slices_live.txt", drbuf, sizeof(drbuf)) &&
                strstr(drbuf, "DRAW #0") != NULL && strstr(drbuf, "0xcafebabe") != NULL &&
                strstr(drbuf, "1.5,-2.25,0.5,1") != NULL && strstr(drbuf, "idx=[0,1,2,") != NULL &&
                strstr(drbuf, "UBO0(vbuf=302+0)") != NULL && strstr(drbuf, "0xdeadbeef") != NULL &&
                strstr(drbuf, "42.5") != NULL && strstr(drbuf, "DRAW_SLICES_SUMMARY draws=1") != NULL;
    int ok_rt = vk_test_nib_read_str(ar, "rt_pipes_live.txt", rtbuf, sizeof(rtbuf)) &&
                strstr(rtbuf, "RT_PIPE vrt=1 pl=3 cpso=") != NULL &&
                strstr(rtbuf, "stage[0] type=rgen mod=10") != NULL &&
                strstr(rtbuf, "stage[1] type=rmiss mod=11") != NULL &&
                strstr(rtbuf, "RT_PIPES_SUMMARY pipes=1") != NULL &&
                vk_test_nib_check_spv_magic(ar, "shaders_live/mod_10_rgen.spv") &&
                vk_test_nib_check_spv_magic(ar, "shaders_live/mod_11_rmiss.spv");
    int ok_gp = vk_test_nib_read_str(ar, "gpu_profile_live.txt", gpbuf, sizeof(gpbuf)) &&
                strstr(gpbuf, "MTLF_CORE_PASS_TIMING") != NULL &&
                strstr(gpbuf, "disp_mode=precise") != NULL && strstr(gpbuf, "gpu=") != NULL;
    bs_nibbler_archive_read_close(ar);
    int ok_sess = lc_run_session_combined_test();

    int ok = ok_no_dir && ok_zip && ok_f && ok_d && ok_s && ok_b && ok_dr && ok_rt && ok_gp && ok_sess;
    if (!ok) {
        fprintf(stderr, "[FAIL] LIVE_CAPTURE_K3_GPU: nodir=%d zip=%d frame=%d desc=%d smp=%d bl=%d draw=%d rt=%d gprof=%d sess=%d\n",
                ok_no_dir, ok_zip, ok_f, ok_d, ok_s, ok_b, ok_dr, ok_rt, ok_gp, ok_sess);
        if (!ok_f)  fprintf(stderr, "  frame_live.txt:\n%s\n", fbuf);
        if (!ok_d)  fprintf(stderr, "  descriptors_live.txt:\n%s\n", dbuf);
        if (!ok_gp) fprintf(stderr, "  gpu_profile_live.txt:\n%s\n", gpbuf);
        if (!ok_dr) fprintf(stderr, "  draw_slices_live.txt:\n%s\n", drbuf);
        if (!ok_rt) fprintf(stderr, "  rt_pipes_live.txt:\n%s\n", rtbuf);
        if (!ok_b)  fprintf(stderr, "  bindless_live.txt:\n%s\n", bbuf);
        if (!ok_s)  fprintf(stderr, "  samplers_live.txt:\n%s\n", sbuf);
        (void)bs_os_remove_tree(cap_dir);
        return 1;
    }
    (void)bs_os_remove_tree(cap_dir);
    printf("[PASS] LIVE_CAPTURE_K3_GPU: live_001.nibble + session nibbler.nibble(frames/live_001) + unzip -t + 0 loose folders\n");
    printf("VK_LIVE_CAPTURE_GPU_SUMMARY: fails=0\n");
    return 0;
}
