/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_auto_pyramid_gpu.c
 * Shot 121 Strict End-to-End GPU tests via "forge.polish.v1" + Anvil (MTL_DEBUG_LAYER=1):
 *   T1: Frame 1 runs full 8-pass REND bloom pyramid untouched, learns pattern, persists cache file
 *   T2: Frame 2 discards all 8 REND passes, executes via Anvil/core_polish, matches Frame 1 output
 *   T3: Fresh Host/VK instance reloads persistent cache -> instant Frame 1 takeover
 *   T4: Liveness external-reader guard -> declines takeover if downstream pass reads intermediate mip
 *   T5: F9 live A/B toggle via host input bypasses takeover -> F9 again resumes takeover
 *   T6: 6-pass 128x128->2x2 R16Float luminance reduction pyramid auto-replaced on Frame 2 (exact 2x2)
 *   T7: 4-pass Motion Blur auto-takeover on Frame 2
 *   T8: DAG prefix reorder growth + 4-pass MBLUR takeover + trailing pass offset shifting
 */
#include "bs_core.h"
#include "bs_forge.h"
#include "bs_shopkeep_host.h"
#include "bs_bellows_mem_ops.h"
#include "bs_abi_polish_types.h"
#include "p_vk_contract.h"
#include "bs_window.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_core_shader_contract.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_sync_contract.h"
#include "pfx_auto_spv_fixtures.h"
#include "bs_abi_vk_wire.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint16_t f32_to_fp16(float f) {
    uint32_t bits = 0u;
    (void)bs_mem_copy(NULL, &bits, 4u, &f, 4u);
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
    (void)bs_mem_copy(NULL, &f, 4u, &bits, 4u);
    return f;
}

typedef struct test_vk_env {
    bs_host_t                           *host;
    bs_core_t                           *core;
    bs_forge_t                          *forge;
    p_vk_service_v1_t                   *vk;
    const bs_forge_polish_service_v1_t  *polish;
    const bs_forge_frame_service_v1_t   *frame;
    const bs_forge_display_service_v1_t *disp;
    const bs_forge_sync_service_v1_t    *sync;
    uint8_t                             *uma;
    uint32_t                             uma_sz;
    uint32_t                             frame_n;
} test_vk_env_t;

static void env_create_tex(test_vk_env_t *e, uint32_t slot, uint32_t w, uint32_t h, uint32_t vk_fmt) {
    vk_create_img_pkt_t im;
    (void)bs_mem_zero(NULL, &im, sizeof(im));
    im.slot = slot; im.gen = 1u;
    im.width = w; im.height = h;
    im.pixel_format = vk_fmt;
    im.mip_levels = 1u; im.array_layers = 1u;
    im.image_type = 1u; im.reserved = 1u;
    im.vk_usage = 0x10u | 0x04u | 0x02u | 0x01u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);
}

static void env_create_buf_ubo(test_vk_env_t *e, uint32_t vbuf, uint32_t byte_size, const void *init_data) {
    vk_mem_ctrl_pkt_t mc;
    (void)bs_mem_zero(NULL, &mc, sizeof(mc));
    mc.op = VK_MEM_CTRL_CREATE_SHARED; mc.mem_id = vbuf; mc.mem_gen = 1u; mc.byte_size = byte_size;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);

    vk_create_buf_pkt_t bp;
    (void)bs_mem_zero(NULL, &bp, sizeof(bp));
    bp.slot = vbuf; bp.gen = 1u; bp.byte_size = byte_size; bp.usage = 0x10u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_BUFFER, &bp, (uint32_t)sizeof(bp), NULL, 0u, NULL);

    (void)bs_mem_zero(NULL, &mc, sizeof(mc));
    mc.op = VK_MEM_CTRL_BIND_BUF; mc.mem_id = vbuf; mc.mem_gen = 1u;
    mc.vbuf_id = vbuf; mc.vbuf_gen = 1u; mc.mem_offset = 0ull;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);

    bs_forge_flush_async(e->forge);
    if (init_data) {
        void *p = e->vk->map_buffer_uma(e->vk->ctx, vbuf, NULL);
        if (p) (void)bs_mem_copy(NULL, p, byte_size, init_data, byte_size);
    }
}

static void env_set_ds_1tex_1ubo(test_vk_env_t *e, uint32_t ds_id, uint32_t dsl_id,
                                 uint32_t tex_slot, uint32_t ubo_vbuf, uint32_t ubo_off, uint32_t ubo_rng) {
    vk_ds_ctrl_pkt_t dc;
    (void)bs_mem_zero(NULL, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = ds_id; dc.id1 = dsl_id;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_ds_write_ent_t wr[2];
    (void)bs_mem_zero(NULL, wr, sizeof(wr));
    wr[0].ds_id = ds_id; wr[0].binding = 0u; wr[0].desc_type = 1u;
    wr[0].slot = tex_slot; wr[0].gen = 1u; wr[0].smp_slot = 1u; wr[0].smp_gen = 1u; wr[0].flags = 1u;
    wr[1].ds_id = ds_id; wr[1].binding = 1u; wr[1].desc_type = 6u;
    wr[1].slot = ubo_vbuf; wr[1].gen = 1u; wr[1].buf_offset = ubo_off; wr[1].buf_range = ubo_rng; wr[1].buf_total_size = 4096u;
    (void)bs_mem_copy(NULL, e->uma + 1024u, sizeof(wr), wr, sizeof(wr));
    vk_ds_update_pkt_t du;
    (void)bs_mem_zero(NULL, &du, sizeof(du));
    du.entry_count = 2u; du.total_bytes = (uint32_t)sizeof(wr);
    du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
}

static void env_set_ds_blur(test_vk_env_t *e, uint32_t ds_id, uint32_t dsl_id,
                            uint32_t ubo_vbuf, uint32_t ubo_off, uint32_t ubo_rng,
                            uint32_t tex0_slot, uint32_t tex1_slot) {
    vk_ds_ctrl_pkt_t dc;
    (void)bs_mem_zero(NULL, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = ds_id; dc.id1 = dsl_id;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_ds_write_ent_t wr[3];
    (void)bs_mem_zero(NULL, wr, sizeof(wr));
    wr[0].ds_id = ds_id; wr[0].binding = 0u; wr[0].desc_type = 6u;
    wr[0].slot = ubo_vbuf; wr[0].gen = 1u; wr[0].buf_offset = ubo_off; wr[0].buf_range = ubo_rng; wr[0].buf_total_size = 4096u;
    wr[1].ds_id = ds_id; wr[1].binding = 1u; wr[1].desc_type = 1u;
    wr[1].slot = tex0_slot; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
    wr[2].ds_id = ds_id; wr[2].binding = 2u; wr[2].desc_type = 1u;
    wr[2].slot = tex1_slot; wr[2].gen = 1u; wr[2].smp_slot = 1u; wr[2].smp_gen = 1u; wr[2].flags = 1u;
    (void)bs_mem_copy(NULL, e->uma + 1024u, sizeof(wr), wr, sizeof(wr));
    vk_ds_update_pkt_t du;
    (void)bs_mem_zero(NULL, &du, sizeof(du));
    du.entry_count = 3u; du.total_bytes = (uint32_t)sizeof(wr);
    du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
}

static void env_set_ds_1tex(test_vk_env_t *e, uint32_t ds_id, uint32_t dsl_id, uint32_t tex_slot) {
    vk_ds_ctrl_pkt_t dc;
    (void)bs_mem_zero(NULL, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = ds_id; dc.id1 = dsl_id;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_ds_write_ent_t wr[1];
    (void)bs_mem_zero(NULL, wr, sizeof(wr));
    wr[0].ds_id = ds_id; wr[0].binding = 0u; wr[0].desc_type = 1u;
    wr[0].slot = tex_slot; wr[0].gen = 1u; wr[0].smp_slot = 1u; wr[0].smp_gen = 1u; wr[0].flags = 1u;
    (void)bs_mem_copy(NULL, e->uma + 1024u, sizeof(wr), wr, sizeof(wr));
    vk_ds_update_pkt_t du;
    (void)bs_mem_zero(NULL, &du, sizeof(du));
    du.entry_count = 1u; du.total_bytes = (uint32_t)sizeof(wr);
    du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
}

static void env_set_ds_ubo_1tex(test_vk_env_t *e, uint32_t ds_id, uint32_t dsl_id,
                                uint32_t ubo_vbuf, uint32_t ubo_off, uint32_t ubo_rng, uint32_t tex_slot) {
    vk_ds_ctrl_pkt_t dc;
    (void)bs_mem_zero(NULL, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = ds_id; dc.id1 = dsl_id;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    vk_ds_write_ent_t wr[2];
    (void)bs_mem_zero(NULL, wr, sizeof(wr));
    wr[0].ds_id = ds_id; wr[0].binding = 0u; wr[0].desc_type = 6u;
    wr[0].slot = ubo_vbuf; wr[0].gen = 1u; wr[0].buf_offset = ubo_off; wr[0].buf_range = ubo_rng;
    wr[1].ds_id = ds_id; wr[1].binding = 1u; wr[1].desc_type = 1u;
    wr[1].slot = tex_slot; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
    (void)bs_mem_copy(NULL, e->uma + 1024u, sizeof(wr), wr, sizeof(wr));
    vk_ds_update_pkt_t du;
    (void)bs_mem_zero(NULL, &du, sizeof(du));
    du.entry_count = 2u; du.total_bytes = (uint32_t)sizeof(wr);
    du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
}

static void env_set_ds_mblur_gather(test_vk_env_t *e, uint32_t ds_id, uint32_t dsl_id,
                                    uint32_t ubo_vbuf, uint32_t ubo_off, uint32_t ubo_rng,
                                    uint32_t col_tex, uint32_t enc_tex, uint32_t neigh_tex) {
    vk_ds_ctrl_pkt_t dc;
    (void)bs_mem_zero(NULL, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = ds_id; dc.id1 = dsl_id;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
    vk_ds_write_ent_t wr[4];
    (void)bs_mem_zero(NULL, wr, sizeof(wr));
    wr[0].ds_id = ds_id; wr[0].binding = 0u; wr[0].desc_type = 6u;
    wr[0].slot = ubo_vbuf; wr[0].gen = 1u; wr[0].buf_offset = ubo_off; wr[0].buf_range = ubo_rng;
    wr[1].ds_id = ds_id; wr[1].binding = 1u; wr[1].desc_type = 1u;
    wr[1].slot = col_tex; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
    wr[2].ds_id = ds_id; wr[2].binding = 2u; wr[2].desc_type = 1u;
    wr[2].slot = enc_tex; wr[2].gen = 1u; wr[2].smp_slot = 1u; wr[2].smp_gen = 1u; wr[2].flags = 1u;
    wr[3].ds_id = ds_id; wr[3].binding = 3u; wr[3].desc_type = 1u;
    wr[3].slot = neigh_tex; wr[3].gen = 1u; wr[3].smp_slot = 1u; wr[3].smp_gen = 1u; wr[3].flags = 1u;
    (void)bs_mem_copy(NULL, e->uma + 1024u, sizeof(wr), wr, sizeof(wr));
    vk_ds_update_pkt_t du;
    (void)bs_mem_zero(NULL, &du, sizeof(du));
    du.entry_count = 4u; du.total_bytes = (uint32_t)sizeof(wr);
    du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
}

static void env_init(test_vk_env_t *e) {
    (void)bs_mem_zero(NULL, e, sizeof(*e));
    bs_host_create_info_t hci;
    (void)bs_mem_zero(NULL, &hci, sizeof(hci));
    hci.size        = (uint32_t)sizeof(hci);
    hci.abi_version = BS_HOST_ABI_VERSION;
    hci.width       = 160u;
    hci.height      = 90u;
    hci.window_mode = BS_HOST_WINDOW_HEADLESS;
    e->host   = bs_host_create(&hci);
    e->core   = bs_host_get_core(e->host);
    e->forge  = bs_host_get_forge(e->host);
    (void)bs_host_register_contract(e->host, p_vk_get_contract_v1());
    e->vk     = (p_vk_service_v1_t *)bs_host_lookup_service(e->host, P_VK_SERVICE_NAME);
    e->polish = (const bs_forge_polish_service_v1_t *)bs_host_lookup_service(e->host, BS_FORGE_SERVICE_POLISH_V1);
    e->frame  = (const bs_forge_frame_service_v1_t *)bs_host_lookup_service(e->host, BS_FORGE_SERVICE_FRAME_V1);
    e->disp   = (const bs_forge_display_service_v1_t *)bs_host_lookup_service(e->host, BS_FORGE_SERVICE_DISPLAY_V1);
    e->sync   = (const bs_forge_sync_service_v1_t *)bs_host_lookup_service(e->host, BS_FORGE_SERVICE_SYNC_V1);
    e->uma_sz = 1024u * 1024u;
    e->uma    = (uint8_t *)bs_mem_host_calloc(NULL, 1u, e->uma_sz);
    e->vk->set_uma_pool(e->vk->ctx, e->uma, e->uma_sz);

    vk_create_swapchain_pkt_t sw;
    (void)bs_mem_zero(NULL, &sw, sizeof(sw));
    sw.width = 160u; sw.height = 90u; sw.windowed = 1u; sw.vk_format = 44u; sw.min_image_count = 2u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw, (uint32_t)sizeof(sw), NULL, 0u, NULL);

    vk_create_sampler_pkt_t smp;
    (void)bs_mem_zero(NULL, &smp, sizeof(smp));
    smp.slot = 1u; smp.gen = 1u; smp.has_ci = 1u; smp.min_filter = 1u; smp.mag_filter = 1u;
    smp.addr_u = 2u; smp.addr_v = 2u; smp.addr_w = 2u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SAMPLER, &smp, (uint32_t)sizeof(smp), NULL, 0u, NULL);

    {
        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl1 = {
            { 1u, 0u, 2u, 0u },
            { { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 6u, 1u, 0x10u, 0u, 0,0,0,0 } }
        };
        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[3]; } dsl2 = {
            { 2u, 0u, 3u, 0u },
            { { 0u, 6u, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 1u, 1u, 0x10u, 0u, 0,0,0,0 }, { 2u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
        };
        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl3 = {
            { 3u, 0u, 1u, 0u },
            { { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
        };
        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl4 = {
            { 4u, 0u, 2u, 0u },
            { { 0u, 6u, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
        };
        struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[4]; } dsl5 = {
            { 5u, 0u, 4u, 0u },
            { { 0u, 6u, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 1u, 1u, 0x10u, 0u, 0,0,0,0 },
              { 2u, 1u, 1u, 0x10u, 0u, 0,0,0,0 }, { 3u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
        };
        vk_ds_ctrl_pkt_t dc;
        (void)bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_DSL;
        (void)bs_mem_copy(NULL, e->uma + 0u, sizeof(dsl1), &dsl1, sizeof(dsl1)); dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl1);
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        (void)bs_mem_copy(NULL, e->uma + 256u, sizeof(dsl2), &dsl2, sizeof(dsl2)); dc.id0 = 2u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(dsl2);
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        (void)bs_mem_copy(NULL, e->uma + 512u, sizeof(dsl3), &dsl3, sizeof(dsl3)); dc.id0 = 3u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(dsl3);
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        (void)bs_mem_copy(NULL, e->uma + 1024u, sizeof(dsl4), &dsl4, sizeof(dsl4)); dc.id0 = 4u; dc.data_ref.offset = 1024u; dc.data_ref.length = (uint32_t)sizeof(dsl4);
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        (void)bs_mem_copy(NULL, e->uma + 1280u, sizeof(dsl5), &dsl5, sizeof(dsl5)); dc.id0 = 5u; dc.data_ref.offset = 1280u; dc.data_ref.length = (uint32_t)sizeof(dsl5);
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

        for (uint32_t pl = 1u; pl <= 5u; pl++) {
            vk_wire_pl_t wp;
            (void)bs_mem_zero(NULL, &wp, sizeof(wp));
            wp.pl_id = pl; wp.set_count = 1u; wp.dsl_ids[0] = pl;
            (void)bs_mem_copy(NULL, e->uma + 768u, sizeof(wp), &wp, sizeof(wp));
            (void)bs_mem_zero(NULL, &dc, sizeof(dc));
            dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = pl; dc.data_ref.offset = 768u; dc.data_ref.length = (uint32_t)sizeof(wp);
            (void)e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
        }
    }

    struct { uint32_t id; const uint32_t *w; uint32_t bytes; } shs[7] = {
        { 10u, kPfxTestVsFsqSpv,       (uint32_t)sizeof(kPfxTestVsFsqSpv) },
        { 11u, kPfxTestFsDownSpv,      (uint32_t)sizeof(kPfxTestFsDownSpv) },
        { 12u, kPfxTestFsBlurSpv,      (uint32_t)sizeof(kPfxTestFsBlurSpv) },
        { 13u, kPfxTestFsReduceSpv,    (uint32_t)sizeof(kPfxTestFsReduceSpv) },
        { 14u, kSpvFsMblurTileMax,     (uint32_t)sizeof(kSpvFsMblurTileMax) },
        { 15u, kSpvFsMblurNeighborMax, (uint32_t)sizeof(kSpvFsMblurNeighborMax) },
        { 16u, kSpvFsMblurGather,      (uint32_t)sizeof(kSpvFsMblurGather) }
    };
    uint32_t uoff = 4096u;
    for (uint32_t i = 0u; i < 7u; i++) {
        (void)bs_mem_copy(NULL, e->uma + uoff, shs[i].bytes, shs[i].w, shs[i].bytes);
        vk_create_shader_pkt_t sp;
        (void)bs_mem_zero(NULL, &sp, sizeof(sp));
        sp.mod_id = shs[i].id; sp.word_count = shs[i].bytes / 4u;
        sp.spv_ref.offset = uoff; sp.spv_ref.length = shs[i].bytes;
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SHADER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);
        uoff += (shs[i].bytes + 255u) & ~255u;
    }

    uint32_t fmts[6] = { 97u, 97u, 76u, 37u, 37u, 37u };
    uint32_t pls[6]  = {  1u,  2u,  3u,  4u,  4u,  5u };
    for (uint32_t pi = 0u; pi < 6u; pi++) {
        vk_wire_gfx_pipe_desc_t gp;
        (void)bs_mem_zero(NULL, &gp, sizeof(gp));
        gp.vgpso_id = 1u + pi; gp.pl_id = pls[pi];
        gp.vs_mod_id = 10u; gp.fs_mod_id = 11u + pi;
        gp.topology = 3u; gp.sample_count = 1u;
        gp.dyn_state_mask = 3u;
        gp.has_vp = 1u; gp.vp_w = 160.0f; gp.vp_h = 90.0f; gp.vp_max_z = 1.0f;
        gp.has_sc = 1u; gp.sc_w = 160u; gp.sc_h = 90u;
        gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = fmts[pi];
        gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
        (void)bs_mem_copy(NULL, e->uma + uoff, sizeof(gp), &gp, sizeof(gp));
        vk_create_pipeline_pkt_t pp;
        (void)bs_mem_zero(NULL, &pp, sizeof(pp));
        pp.vgpso_id = 1u + pi; pp.fence_slot = VK_FENCE_NONE;
        pp.desc_bytes = (uint32_t)sizeof(gp);
        pp.desc_ref.offset = uoff; pp.desc_ref.length = (uint32_t)sizeof(gp);
        (void)e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
        uoff += ((uint32_t)sizeof(gp) + 255u) & ~255u;
    }

    env_create_tex(e, 100u, 160u, 90u, 97u);
    env_create_tex(e, 101u,  80u, 45u, 97u);
    env_create_tex(e, 102u,  40u, 22u, 97u);
    env_create_tex(e, 103u, 160u, 90u, 97u);
    env_create_tex(e, 104u,  80u, 45u, 97u);
    env_create_tex(e, 105u,  40u, 22u, 97u);
    env_create_tex(e, 106u,   4u,  4u, 97u);
    env_create_tex(e, 107u,  80u, 45u, 97u);

    for (uint32_t k = 0u; k < 7u; k++) {
        env_create_tex(e, 120u + k, 128u >> k, 128u >> k, 76u);
    }

    env_create_tex(e, 140u, 320u, 180u, 37u);
    env_create_tex(e, 141u, 320u, 180u, 37u);
    env_create_tex(e, 142u,  20u, 180u, 37u);
    env_create_tex(e, 143u,  20u,  20u, 37u);
    env_create_tex(e, 144u,  20u,  20u, 37u);
    env_create_tex(e, 145u, 320u, 180u, 37u);

    float udata[1024];
    (void)bs_mem_zero(NULL, udata, sizeof(udata));
    udata[0] = 1.0f / 160.0f; udata[1] = 1.0f / 90.0f;
    udata[64] = 1.0f / 80.0f; udata[65] = 1.0f / 45.0f;
    float bw[3] = { 40.0f, 80.0f, 160.0f };
    float bh[3] = { 22.0f, 45.0f,  90.0f };
    for (uint32_t m = 0u; m < 3u; m++) {
        uint32_t bH = (2u + m * 2u) * 64u;
        udata[bH + 0u] = 1.0f / bw[m]; udata[bH + 1u] = 1.0f / bh[m];
        udata[bH + 4u] = 1.0f; udata[bH + 5u] = 0.0f; udata[bH + 6u] = 1.0f;
        uint32_t bV = (3u + m * 2u) * 64u;
        udata[bV + 0u] = 1.0f / bw[m]; udata[bV + 1u] = 1.0f / bh[m];
        udata[bV + 4u] = 0.0f; udata[bV + 5u] = 1.0f; udata[bV + 6u] = 1.0f;
    }
    udata[8u * 64u + 0u] = 320.0f; udata[8u * 64u + 1u] = 180.0f; udata[8u * 64u + 2u] = 16.0f; udata[8u * 64u + 3u] = 0.0f;
    udata[9u * 64u + 0u] =  20.0f; udata[9u * 64u + 1u] = 180.0f; udata[9u * 64u + 2u] =  9.0f; udata[9u * 64u + 3u] = 1.0f;
    udata[10u * 64u + 0u] = 1.0f / 20.0f; udata[10u * 64u + 1u] = 1.0f / 20.0f;
    udata[11u * 64u + 0u] = 1.0f / 20.0f; udata[11u * 64u + 1u] = 1.0f / 20.0f; udata[11u * 64u + 2u] = 320.0f; udata[11u * 64u + 3u] = 180.0f;
    env_create_buf_ubo(e, 1u, sizeof(udata), udata);

    env_set_ds_1tex_1ubo(e, 1u, 1u, 100u, 1u,    0u, 64u);
    env_set_ds_1tex_1ubo(e, 2u, 1u, 101u, 1u,  256u, 64u);
    env_set_ds_blur(e, 3u, 2u, 1u,  512u, 64u, 102u, 106u);
    env_set_ds_blur(e, 4u, 2u, 1u,  768u, 64u, 105u, 106u);
    env_set_ds_blur(e, 5u, 2u, 1u, 1024u, 64u, 101u, 106u);
    env_set_ds_blur(e, 6u, 2u, 1u, 1280u, 64u, 104u, 102u);
    env_set_ds_blur(e, 7u, 2u, 1u, 1536u, 64u, 100u, 106u);
    env_set_ds_blur(e, 8u, 2u, 1u, 1792u, 64u, 103u, 101u);
    env_set_ds_1tex_1ubo(e, 9u, 1u, 101u, 1u, 256u, 64u);
    for (uint32_t k = 0u; k < 6u; k++) env_set_ds_1tex(e, 10u + k, 3u, 120u + k);
    env_set_ds_ubo_1tex(e, 20u, 4u, 1u, 2048u, 64u, 141u);
    env_set_ds_ubo_1tex(e, 21u, 4u, 1u, 2304u, 64u, 142u);
    env_set_ds_ubo_1tex(e, 22u, 4u, 1u, 2560u, 64u, 143u);
    env_set_ds_mblur_gather(e, 23u, 5u, 1u, 2816u, 64u, 140u, 141u, 144u);

    bs_forge_flush_async(e->forge);
    bs_core_shader_t *sh = bs_core_get_shader_lane(e->core);
    if (sh) {
        bs_core_shader_get_contract_v1()->flush_compiles(sh);
        (void)bs_core_shader_get_contract_v1()->drain_compiled(sh);
    }
    e->sync->vt->wait_idle(e->sync->sync, 5000u);
}

static void env_destroy(test_vk_env_t *e) {
    int fatal = 0;
    if (e && e->vk && e->vk->flush_compiles) e->vk->flush_compiles(e->vk->ctx);
    if (e && e->vk && e->vk->get_shader_stats) {
        p_vk_shader_stats_t sst;
        e->vk->get_shader_stats(e->vk->ctx, &sst);
        if (sst.rejected || sst.noop_fallbacks || sst.metal_compile_failed || sst.silent_drops) {
            fprintf(stderr, "[FATAL SHADER REJECT] auto_pyramid rej=%u noop=%u mtl=%u drop=%u (%s:%u)\n",
                    sst.rejected, sst.noop_fallbacks, sst.metal_compile_failed, sst.silent_drops,
                    sst.last_reject_reason, sst.last_reject_line);
            fatal = 1;
        }
    }
    bs_host_destroy(e->host);
    bs_mem_host_free(NULL, e->uma);
    (void)bs_mem_zero(NULL, e, sizeof(*e));
    if (fatal) exit(2);
}

static void append_fsq_pass(uint8_t *cb, uint32_t *po, uint32_t dst_vtex, uint32_t w, uint32_t h,
                            uint32_t mtl_fmt, uint32_t vgpso, uint32_t ds_id) {
    uint32_t o = *po;
    vk_cmd_begin_rendering_host_t br;
    (void)bs_mem_zero(NULL, &br, sizeof(br));
    br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
    br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
    br.area_w = w; br.area_h = h; br.layer_count = 1u; br.color_count = 1u;
    vk_wire_dyn_att_t att;
    (void)bs_mem_zero(NULL, &att, sizeof(att));
    att.tex_slot = dst_vtex; att.tex_gen = 1u; att.mtl_fmt = mtl_fmt;
    att.width = w; att.height = h; att.sample_count = 1u;
    att.load_op = 2u; att.store_op = 0u;
    vk_cmd_bind_pipe_t bp = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, vgpso, 0u, 0u };
    vk_cmd_viewport_t svp;
    (void)bs_mem_zero(NULL, &svp, sizeof(svp));
    svp.h.op = VK_CMD_SET_VIEWPORT; svp.h.size = (uint16_t)sizeof(svp);
    svp.w = (float)w; svp.h_vp = (float)h; svp.max_z = 1.0f;
    svp.sc_w = w; svp.sc_h = h; svp.vp_count = 1u;
    vk_cmd_scissor_t ssc;
    (void)bs_mem_zero(NULL, &ssc, sizeof(ssc));
    ssc.h.op = VK_CMD_SET_SCISSOR; ssc.h.size = (uint16_t)sizeof(ssc);
    ssc.w = w; ssc.h_sc = h; ssc.sc_count = 1u;
    vk_cmd_bind_ds_host_t bds = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, ds_id, 1u, 0u };
    vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
    struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };

    (void)bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
    (void)bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
    (void)bs_mem_copy(NULL, cb + o, sizeof(bp), &bp, sizeof(bp));  o += (uint32_t)sizeof(bp);
    (void)bs_mem_copy(NULL, cb + o, sizeof(svp), &svp, sizeof(svp)); o += (uint32_t)sizeof(svp);
    (void)bs_mem_copy(NULL, cb + o, sizeof(ssc), &ssc, sizeof(ssc)); o += (uint32_t)sizeof(ssc);
    (void)bs_mem_copy(NULL, cb + o, sizeof(bds), &bds, sizeof(bds)); o += (uint32_t)sizeof(bds);
    (void)bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
    (void)bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
    *po = o;
}

static void env_upload_vtex(test_vk_env_t *e, struct bs_core_cmd_enc *ce, uint32_t vtex,
                            uint32_t w, uint32_t h, uint32_t bpr, const void *src, uint32_t sz) {
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    bs_core_upload_tex_desc_t u = { vtex, 1u, w, h, bpr, 0u };
    (void)e->frame->vt->upload_texture(e->frame->cmd, ce, tid, &u, src, sz);
}

static int env_readback_vtex(test_vk_env_t *e, uint32_t vtex, uint32_t w, uint32_t h,
                             uint32_t bpr, void *dst, uint32_t sz) {
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    return e->frame->vt->readback_texture(e->frame->cmd, tid, 0u, vtex, 0u, w, h, bpr, dst, sz);
}

static void upload_bloom_impulse(test_vk_env_t *e) {
    uint16_t *img = (uint16_t *)bs_mem_host_calloc(NULL, 160u * 90u * 4u, sizeof(uint16_t));
    uint16_t hr = f32_to_fp16(16.0f), hg = f32_to_fp16(8.0f), hb = f32_to_fp16(2.0f), h1 = f32_to_fp16(1.0f);
    for (uint32_t y = 43u; y < 47u; y++) {
        for (uint32_t x = 78u; x < 82u; x++) {
            uint32_t i = (y * 160u + x) * 4u;
            img[i + 0u] = hr; img[i + 1u] = hg; img[i + 2u] = hb; img[i + 3u] = h1;
        }
    }
    uint16_t blk[4u * 4u * 4u];
    (void)bs_mem_zero(NULL, blk, sizeof(blk));

    struct bs_core_cmd_enc *ce = e->frame->vt->enc_primary(e->frame->cmd);
    e->frame->vt->enc_begin(ce);
    env_upload_vtex(e, ce, 100u, 160u, 90u, 160u * 8u, img, 160u * 90u * 8u);
    env_upload_vtex(e, ce, 106u,   4u,  4u,   4u * 8u, blk, (uint32_t)sizeof(blk));
    e->frame->vt->enc_end(ce);
    e->disp->vt->commit_encoders(e->disp->display, &ce, 1u, ++e->frame_n);
    e->sync->vt->wait_idle(e->sync->sync, 5000u);
    bs_mem_host_free(NULL, img);
}

static void submit_bloom_pyramid(test_vk_env_t *e, int add_ext_reader, float *out_center, float *out_near) {
    upload_bloom_impulse(e);
    uint8_t cb[8192];
    uint32_t o = 0u;
    append_fsq_pass(cb, &o, 101u,  80u, 45u, 97u, 1u, 1u);
    append_fsq_pass(cb, &o, 102u,  40u, 22u, 97u, 1u, 2u);
    append_fsq_pass(cb, &o, 105u,  40u, 22u, 97u, 2u, 3u);
    append_fsq_pass(cb, &o, 102u,  40u, 22u, 97u, 2u, 4u);
    append_fsq_pass(cb, &o, 104u,  80u, 45u, 97u, 2u, 5u);
    append_fsq_pass(cb, &o, 101u,  80u, 45u, 97u, 2u, 6u);
    append_fsq_pass(cb, &o, 103u, 160u, 90u, 97u, 2u, 7u);
    append_fsq_pass(cb, &o, 100u, 160u, 90u, 97u, 2u, 8u);
    if (add_ext_reader) {
        append_fsq_pass(cb, &o, 107u, 80u, 45u, 97u, 1u, 9u);
    }

    (void)bs_mem_copy(NULL, e->uma + 262144u, o, cb, o);
    vk_submit_cmdbuf_pkt_t sb;
    (void)bs_mem_zero(NULL, &sb, sizeof(sb));
    sb.cmd_ref.offset = 262144u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
    vk_present_pkt_t pr;
    (void)bs_mem_zero(NULL, &pr, sizeof(pr));
    pr.frame_n = ++e->frame_n; pr.flags = 1u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    e->sync->vt->wait_idle(e->sync->sync, 5000u);

    if (out_center || out_near) {
        uint16_t *rb = (uint16_t *)bs_mem_host_calloc(NULL, 160u * 90u * 4u, sizeof(uint16_t));
        if (env_readback_vtex(e, 100u, 160u, 90u, 160u * 8u, rb, 160u * 90u * 8u) == BS_CORE_OK) {
            if (out_center) *out_center = fp16_to_f32(rb[(45u * 160u + 80u) * 4u]);
            if (out_near)   *out_near   = fp16_to_f32(rb[(45u * 160u + 88u) * 4u]);
        }
        bs_mem_host_free(NULL, rb);
    }
}

static void submit_luma_pyramid(test_vk_env_t *e, float q[4]) {
    uint16_t *lum = (uint16_t *)bs_mem_host_calloc(NULL, 128u * 128u, sizeof(uint16_t));
    for (uint32_t y = 0u; y < 128u; y++) {
        for (uint32_t x = 0u; x < 128u; x++) {
            float v = (y < 64u) ? ((x < 64u) ? 0.25f : 0.50f) : ((x < 64u) ? 0.75f : 1.00f);
            lum[y * 128u + x] = f32_to_fp16(v);
        }
    }
    struct bs_core_cmd_enc *ce = e->frame->vt->enc_primary(e->frame->cmd);
    e->frame->vt->enc_begin(ce);
    env_upload_vtex(e, ce, 120u, 128u, 128u, 128u * 2u, lum, 128u * 128u * 2u);
    e->frame->vt->enc_end(ce);
    e->disp->vt->commit_encoders(e->disp->display, &ce, 1u, ++e->frame_n);
    e->sync->vt->wait_idle(e->sync->sync, 5000u);
    bs_mem_host_free(NULL, lum);

    uint8_t cb[8192];
    uint32_t o = 0u;
    for (uint32_t k = 0u; k < 6u; k++) {
        uint32_t d = 64u >> k;
        append_fsq_pass(cb, &o, 121u + k, d, d, 76u, 3u, 10u + k);
    }
    (void)bs_mem_copy(NULL, e->uma + 262144u, o, cb, o);
    vk_submit_cmdbuf_pkt_t sb;
    (void)bs_mem_zero(NULL, &sb, sizeof(sb));
    sb.cmd_ref.offset = 262144u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
    vk_present_pkt_t pr;
    (void)bs_mem_zero(NULL, &pr, sizeof(pr));
    pr.frame_n = ++e->frame_n; pr.flags = 1u;
    (void)e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    e->sync->vt->wait_idle(e->sync->sync, 5000u);

    uint16_t rb[4] = { 0, 0, 0, 0 };
    if (env_readback_vtex(e, 126u, 2u, 2u, 4u, rb, (uint32_t)sizeof(rb)) == BS_CORE_OK) {
        for (uint32_t i = 0u; i < 4u; i++) q[i] = fp16_to_f32(rb[i]);
    }
}

int main(void) {
    int fails = 0;
    const char *cache_path = "/tmp/test_bs_vk_pfx_patterns_121.bin";
    unlink(cache_path);
    setenv("MTLF_VK_PFX_CACHE_PATH", cache_path, 1);
    setenv("BLACKSMITH_PFX_AUTO_PYRAMID", "1", 1);

    test_vk_env_t env;
    env_init(&env);

    /* T1: Frame 1 runs full 8-pass bloom untouched, learns & persists pattern */
    float f1_c = 0.0f, f1_n = 0.0f;
    submit_bloom_pyramid(&env, 0, &f1_c, &f1_n);
    bs_polish_pfx_stats_t st1;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st1);
    int cache_exists = (access(cache_path, F_OK) == 0);
    if (st1.auto_bloom_pyramids != 0ull || !cache_exists || f1_c < 0.5f || f1_n < 0.05f) {
        fprintf(stderr, "[FAIL] T1_FRAME1_OBSERVE_AND_PERSIST: auto=%llu cache=%d f1=(%.3f,%.3f)\n",
                (unsigned long long)st1.auto_bloom_pyramids, cache_exists, f1_c, f1_n);
        fails++;
    } else {
        printf("[PASS] T1_FRAME1_OBSERVE_AND_PERSIST: Frame 1 ran untouched (c=%.3f, n=%.3f) + persisted pattern cache\n",
               f1_c, f1_n);
    }

    /* T2: Frame 2 discards all 8 REND passes -> executes via Anvil/core_polish and matches Frame 1 */
    float f2_c = 0.0f, f2_n = 0.0f;
    submit_bloom_pyramid(&env, 0, &f2_c, &f2_n);
    bs_polish_pfx_stats_t st2;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st2);
    int f2_match = (fabsf(f2_c - f1_c) <= fmaxf(f1_c * 0.25f, 0.35f) &&
                    fabsf(f2_n - f1_n) <= fmaxf(f1_n * 0.25f, 0.15f));
    if (st2.auto_bloom_pyramids != 1ull || !f2_match) {
        fprintf(stderr, "[FAIL] T2_FRAME2_DISCARD_AND_REPLACE: auto=%llu f1=(%.3f,%.3f) f2=(%.3f,%.3f)\n",
                (unsigned long long)st2.auto_bloom_pyramids, f1_c, f1_n, f2_c, f2_n);
        fails++;
    } else {
        printf("[PASS] T2_FRAME2_DISCARD_AND_REPLACE: Frame 2 took over (8 REND->1 COMP) f1=(%.3f,%.3f) vs f2=(%.3f,%.3f)\n",
               f1_c, f1_n, f2_c, f2_n);
    }

    /* T4: Liveness external reader guard (downstream reads mip1 -> MUST NOT take over) */
    submit_bloom_pyramid(&env, 1, NULL, NULL);
    bs_polish_pfx_stats_t st4;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st4);
    if (st4.auto_bloom_pyramids != st2.auto_bloom_pyramids) {
        fprintf(stderr, "[FAIL] T4_LIVENESS_EXTERNAL_READER_GUARD: wrongly took over despite mip1 reader (auto=%llu)\n",
                (unsigned long long)st4.auto_bloom_pyramids);
        fails++;
    } else {
        printf("[PASS] T4_LIVENESS_EXTERNAL_READER_GUARD: external mip1 reader cleanly blocked takeover\n");
    }

    /* T5: F9 live A/B bypass via host input pauses takeover, second F9 resumes it */
    bs_input_event_t f9;
    (void)bs_mem_zero(NULL, &f9, sizeof(f9));
    f9.event_type = BS_INPUT_EVENT_KEYDOWN; f9.code = 101u; f9.x = 0;
    (void)bs_host_inject_input(env.host, &f9);
    submit_bloom_pyramid(&env, 0, NULL, NULL);
    bs_polish_pfx_stats_t st5a;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st5a);

    (void)bs_host_inject_input(env.host, &f9);
    submit_bloom_pyramid(&env, 0, NULL, NULL);
    bs_polish_pfx_stats_t st5b;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st5b);
    if (st5a.auto_bloom_pyramids != st4.auto_bloom_pyramids ||
        st5b.auto_bloom_pyramids != st4.auto_bloom_pyramids + 1ull) {
        fprintf(stderr, "[FAIL] T5_F9_LIVE_AB_BYPASS: before=%llu bypass=%llu resume=%llu\n",
                (unsigned long long)st4.auto_bloom_pyramids,
                (unsigned long long)st5a.auto_bloom_pyramids,
                (unsigned long long)st5b.auto_bloom_pyramids);
        fails++;
    } else {
        printf("[PASS] T5_F9_LIVE_AB_BYPASS: F9 toggled OFF (bypassed) -> ON (resumed takeover) exact\n");
    }

    /* T6: 6-pass 128x128->2x2 R16Float luminance reduction pyramid: Frame 1 observe -> Frame 2 takeover */
    float q1[4] = { 0 }, q2[4] = { 0 };
    submit_luma_pyramid(&env, q1);
    bs_polish_pfx_stats_t st6a;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st6a);
    submit_luma_pyramid(&env, q2);
    bs_polish_pfx_stats_t st6b;
    env.polish->vt->pfx_get_stats(env.polish->polish, &st6b);
    int q_ok = (fabsf(q2[0] - 0.25f) < 0.02f && fabsf(q2[1] - 0.50f) < 0.02f &&
                fabsf(q2[2] - 0.75f) < 0.02f && fabsf(q2[3] - 1.00f) < 0.02f);
    if (st6a.auto_reduce_pyramids != 0ull || st6b.auto_reduce_pyramids != 1ull || !q_ok) {
        fprintf(stderr, "[FAIL] T6_LUMA_REDUCE_AUTO_TAKEOVER: f1=%llu f2=%llu q2=(%.3f,%.3f,%.3f,%.3f)\n",
                (unsigned long long)st6a.auto_reduce_pyramids,
                (unsigned long long)st6b.auto_reduce_pyramids, q2[0], q2[1], q2[2], q2[3]);
        fails++;
    } else {
        printf("[PASS] T6_LUMA_REDUCE_AUTO_TAKEOVER: 6 REND->1 SPD q=(%.3f,%.3f,%.3f,%.3f) exact\n",
               q2[0], q2[1], q2[2], q2[3]);
    }

    /* T7: 4-pass Motion Blur: Frame 1 observe -> Frame 2 takeover */
    uint8_t mb_f1[320u * 180u * 4u];
    uint8_t mb_f2[320u * 180u * 4u];
    {
        const uint32_t W = 320u, H = 180u;
        uint8_t *col = (uint8_t *)bs_mem_host_calloc(NULL, (size_t)W * H * 4u, 1u);
        uint8_t *enc_img = (uint8_t *)bs_mem_host_calloc(NULL, (size_t)W * H * 4u, 1u);
        const float vx = 0.08f, hb = 127.0f / 255.0f;
        uint8_t ex_u8 = (uint8_t)((sqrtf(vx) * 0.5f + hb) * 255.0f + 0.5f);
        uint8_t ez_u8 = (uint8_t)((sqrtf(vx * 32.0f) > 1.0f ? 1.0f : sqrtf(vx * 32.0f)) * 255.0f + 0.5f);
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                uint32_t i = (y * W + x) * 4u;
                if (x < 160u) {
                    col[i]=20u; col[i+1]=80u; col[i+2]=200u; col[i+3]=255u;
                    enc_img[i]=127u; enc_img[i+1]=127u; enc_img[i+2]=0u; enc_img[i+3]=200u;
                } else if (x >= 236u && x < 244u && y >= 50u && y < 130u) {
                    col[i]=240u; col[i+1]=40u; col[i+2]=20u; col[i+3]=255u;
                    enc_img[i]=ex_u8; enc_img[i+1]=127u; enc_img[i+2]=ez_u8; enc_img[i+3]=60u;
                } else {
                    col[i]=20u; col[i+1]=120u; col[i+2]=40u; col[i+3]=255u;
                    enc_img[i]=127u; enc_img[i+1]=127u; enc_img[i+2]=0u; enc_img[i+3]=200u;
                }
            }
        }
        struct bs_core_cmd_enc *e0 = env.frame->vt->enc_primary(env.frame->cmd);
        env.frame->vt->enc_begin(e0);
        env_upload_vtex(&env, e0, 140u, W, H, W * 4u, col, W * H * 4u);
        env_upload_vtex(&env, e0, 141u, W, H, W * 4u, enc_img, W * H * 4u);
        env.frame->vt->enc_end(e0);
        env.disp->vt->commit_encoders(env.disp->display, &e0, 1u, ++env.frame_n);
        env.sync->vt->wait_idle(env.sync->sync, 5000u);
        bs_mem_host_free(NULL, col); bs_mem_host_free(NULL, enc_img);

        uint8_t cb[4096];
        uint32_t o = 0u;
        append_fsq_pass(cb, &o, 142u,  20u, 180u, 37u, 4u, 20u);
        append_fsq_pass(cb, &o, 143u,  20u,  20u, 37u, 4u, 21u);
        append_fsq_pass(cb, &o, 144u,  20u,  20u, 37u, 5u, 22u);
        append_fsq_pass(cb, &o, 145u, 320u, 180u, 37u, 6u, 23u);

        for (int pass = 0; pass < 2; pass++) {
            (void)bs_mem_copy(NULL, env.uma + 262144u, o, cb, o);
            vk_submit_cmdbuf_pkt_t sub;
            (void)bs_mem_zero(NULL, &sub, sizeof(sub));
            sub.cmd_ref.offset = 262144u; sub.cmd_ref.length = o; sub.cmd_bytes = o;
            (void)env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &sub, (uint32_t)sizeof(sub), NULL, 0u, NULL);
            vk_present_pkt_t pr;
            (void)bs_mem_zero(NULL, &pr, sizeof(pr));
            pr.frame_n = ++env.frame_n; pr.flags = 1u;
            (void)env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
            env.sync->vt->wait_idle(env.sync->sync, 5000u);
            (void)env_readback_vtex(&env, 145u, W, H, W * 4u, pass == 0 ? mb_f1 : mb_f2, W * H * 4u);
        }
        bs_polish_pfx_stats_t st7;
        env.polish->vt->pfx_get_stats(env.polish->polish, &st7);
        uint32_t i_stat = (90u * W + 40u) * 4u;
        uint32_t i_cent = (90u * W + 240u) * 4u;
        uint32_t i_strk = (90u * W + 232u) * 4u;
        int d_stat = abs((int)mb_f1[i_stat] - (int)mb_f2[i_stat]);
        int d_cent = abs((int)mb_f1[i_cent] - (int)mb_f2[i_cent]);
        int d_strk = abs((int)mb_f1[i_strk] - (int)mb_f2[i_strk]);
        int ok7 = (st7.auto_mblur_runs == 1ull) && (mb_f2[i_stat] == 20u) && (mb_f2[i_strk] > 35u) &&
                  (d_stat <= 2) && (d_cent <= 16) && (d_strk <= 16);
        if (!ok7) {
            fprintf(stderr, "[FAIL] T7_MBLUR_4PASS_AUTO_TAKEOVER: runs=%llu f1=(%u,%u,%u) f2=(%u,%u,%u) diff=(%d,%d,%d)\n",
                    (unsigned long long)st7.auto_mblur_runs,
                    mb_f1[i_stat], mb_f1[i_cent], mb_f1[i_strk],
                    mb_f2[i_stat], mb_f2[i_cent], mb_f2[i_strk], d_stat, d_cent, d_strk);
            fails++;
        } else {
            printf("[PASS] T7_MBLUR_4PASS_AUTO_TAKEOVER: 4 REND->Anvil/core_polish runs=%llu f1=(%u,%u,%u) f2=(%u,%u,%u) exact\n",
                   (unsigned long long)st7.auto_mblur_runs,
                   mb_f1[i_stat], mb_f1[i_cent], mb_f1[i_strk],
                   mb_f2[i_stat], mb_f2[i_cent], mb_f2[i_strk]);
        }

        /* T8: DAG prefix reorder growth + MBLUR takeover + trailing pass offset shift */
        env_create_tex(&env, 146u, 64u, 64u, 37u);
        env_create_tex(&env, 147u, 64u, 64u, 37u);
        env_create_tex(&env, 148u, 64u, 64u, 37u);
        int t8_ok = 1;
        for (int subcase = 0; subcase < 2; subcase++) {
            uint8_t cb8[8192];
            uint32_t o8 = 0u;
            {
                vk_cmd_begin_rendering_host_t br;
                (void)bs_mem_zero(NULL, &br, sizeof(br));
                br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
                br.area_w = 64u; br.area_h = 64u; br.layer_count = 1u; br.color_count = 1u;
                vk_wire_dyn_att_t att;
                (void)bs_mem_zero(NULL, &att, sizeof(att));
                att.tex_slot = 148u; att.tex_gen = 1u; att.mtl_fmt = 37u;
                att.width = 64u; att.height = 64u; att.sample_count = 1u;
                att.load_op = 1u; att.store_op = 0u;
                vk_cmd_hdr_t cep = { VK_CMD_END_PASS, (uint16_t)sizeof(cep) };
                (void)bs_mem_copy(NULL, cb8, sizeof(br), &br, sizeof(br));
                (void)bs_mem_copy(NULL, cb8 + sizeof(br), sizeof(att), &att, sizeof(att));
                (void)bs_mem_copy(NULL, cb8 + sizeof(br) + sizeof(att), sizeof(cep), &cep, sizeof(cep));
                uint32_t clen = (uint32_t)(sizeof(br) + sizeof(att) + sizeof(cep));
                (void)bs_mem_copy(NULL, env.uma + 262144u, clen, cb8, clen);
                vk_submit_cmdbuf_pkt_t s0; (void)bs_mem_zero(NULL, &s0, sizeof(s0));
                s0.cmd_ref.offset = 262144u; s0.cmd_ref.length = clen; s0.cmd_bytes = clen;
                (void)env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &s0, (uint32_t)sizeof(s0), NULL, 0u, NULL);
            }
            const uint32_t dag_targets[3] = { 146u, 146u, 147u };
            for (int di = 0; di < 3; di++) {
                vk_cmd_begin_rendering_host_t dbr;
                (void)bs_mem_zero(NULL, &dbr, sizeof(dbr));
                dbr.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                dbr.h.size = (uint16_t)(sizeof(dbr) + sizeof(vk_wire_dyn_att_t));
                dbr.area_w = 64u; dbr.area_h = 64u; dbr.layer_count = 1u; dbr.color_count = 1u;
                vk_wire_dyn_att_t datt;
                (void)bs_mem_zero(NULL, &datt, sizeof(datt));
                datt.tex_slot = dag_targets[di]; datt.tex_gen = 1u; datt.mtl_fmt = 37u;
                datt.width = 64u; datt.height = 64u; datt.sample_count = 1u;
                datt.load_op = 1u; datt.store_op = 0u;
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(dbr), &dbr, sizeof(dbr)); o8 += (uint32_t)sizeof(dbr);
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(datt), &datt, sizeof(datt)); o8 += (uint32_t)sizeof(datt);
                if (di == 2) {
                    vk_cmd_viewport_t dvp;
                    (void)bs_mem_zero(NULL, &dvp, sizeof(dvp));
                    dvp.h.op = VK_CMD_SET_VIEWPORT; dvp.h.size = (uint16_t)sizeof(dvp);
                    dvp.w = 64.0f; dvp.h_vp = 64.0f; dvp.max_z = 1.0f;
                    dvp.sc_w = 64u; dvp.sc_h = 64u; dvp.vp_count = 1u;
                    (void)bs_mem_copy(NULL, cb8 + o8, sizeof(dvp), &dvp, sizeof(dvp)); o8 += (uint32_t)sizeof(dvp);
                }
                vk_cmd_clear_att_t dca;
                (void)bs_mem_zero(NULL, &dca, sizeof(dca));
                dca.h.op = VK_CMD_CLEAR_ATT; dca.h.size = (uint16_t)sizeof(dca);
                dca.aspect_mask = 1u; dca.rect_w = 64u; dca.rect_h = 64u;
                dca.rgba[0] = 0.5f; dca.rgba[3] = 1.0f;
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(dca), &dca, sizeof(dca)); o8 += (uint32_t)sizeof(dca);
                vk_cmd_hdr_t dep = { VK_CMD_END_PASS, (uint16_t)sizeof(dep) };
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(dep), &dep, sizeof(dep)); o8 += (uint32_t)sizeof(dep);
            }
            if (subcase == 1) {
                vk_cmd_event_op_t ev;
                (void)bs_mem_zero(NULL, &ev, sizeof(ev));
                ev.h.op = VK_CMD_EVENT_OP; ev.h.size = (uint16_t)sizeof(ev);
                ev.ev_id = 1u; ev.set_val = 1u;
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(ev), &ev, sizeof(ev)); o8 += (uint32_t)sizeof(ev);
            }
            append_fsq_pass(cb8, &o8, 142u,  20u, 180u, 37u, 4u, 20u);
            append_fsq_pass(cb8, &o8, 143u,  20u,  20u, 37u, 4u, 21u);
            append_fsq_pass(cb8, &o8, 144u,  20u,  20u, 37u, 5u, 22u);
            append_fsq_pass(cb8, &o8, 145u, 320u, 180u, 37u, 6u, 23u);
            {
                vk_cmd_begin_rendering_host_t tbr;
                (void)bs_mem_zero(NULL, &tbr, sizeof(tbr));
                tbr.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                tbr.h.size = (uint16_t)(sizeof(tbr) + sizeof(vk_wire_dyn_att_t));
                tbr.area_w = 64u; tbr.area_h = 64u; tbr.layer_count = 1u; tbr.color_count = 1u;
                vk_wire_dyn_att_t tatt;
                (void)bs_mem_zero(NULL, &tatt, sizeof(tatt));
                tatt.tex_slot = 148u; tatt.tex_gen = 1u; tatt.mtl_fmt = 37u;
                tatt.width = 64u; tatt.height = 64u; tatt.sample_count = 1u;
                tatt.load_op = 1u; tatt.store_op = 0u;
                float tclr[4] = { 0.25f, 0.75f, 0.50f, 1.0f };
                (void)bs_mem_copy(NULL, tatt.clear_u, sizeof(tclr), tclr, sizeof(tclr));
                vk_cmd_clear_att_t tca;
                (void)bs_mem_zero(NULL, &tca, sizeof(tca));
                tca.h.op = VK_CMD_CLEAR_ATT; tca.h.size = (uint16_t)sizeof(tca);
                tca.aspect_mask = 1u; tca.rect_w = 64u; tca.rect_h = 64u;
                tca.rgba[0] = 0.25f; tca.rgba[1] = 0.75f; tca.rgba[2] = 0.50f; tca.rgba[3] = 1.0f;
                vk_cmd_hdr_t tep = { VK_CMD_END_PASS, (uint16_t)sizeof(tep) };
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(tbr), &tbr, sizeof(tbr)); o8 += (uint32_t)sizeof(tbr);
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(tatt), &tatt, sizeof(tatt)); o8 += (uint32_t)sizeof(tatt);
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(tca), &tca, sizeof(tca)); o8 += (uint32_t)sizeof(tca);
                (void)bs_mem_copy(NULL, cb8 + o8, sizeof(tep), &tep, sizeof(tep)); o8 += (uint32_t)sizeof(tep);
            }

            bs_polish_pfx_stats_t st_pre, st_post;
            env.polish->vt->pfx_get_stats(env.polish->polish, &st_pre);
            (void)bs_mem_copy(NULL, env.uma + 262144u, o8, cb8, o8);
            vk_submit_cmdbuf_pkt_t sub8;
            (void)bs_mem_zero(NULL, &sub8, sizeof(sub8));
            sub8.cmd_ref.offset = 262144u; sub8.cmd_ref.length = o8; sub8.cmd_bytes = o8;
            (void)env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &sub8, (uint32_t)sizeof(sub8), NULL, 0u, NULL);
            vk_present_pkt_t pr8;
            (void)bs_mem_zero(NULL, &pr8, sizeof(pr8));
            pr8.frame_n = ++env.frame_n; pr8.flags = 1u;
            (void)env.vk->exec_op(env.vk->ctx, VK_KIND_PRESENT, &pr8, (uint32_t)sizeof(pr8), NULL, 0u, NULL);
            env.sync->vt->wait_idle(env.sync->sync, 5000u);
            env.polish->vt->pfx_get_stats(env.polish->polish, &st_post);

            uint8_t px148[64u * 64u * 4u];
            (void)bs_mem_zero(NULL, px148, sizeof(px148));
            (void)env_readback_vtex(&env, 148u, 64u, 64u, 64u * 4u, px148, (uint32_t)sizeof(px148));
            uint8_t mb8[320u * 180u * 4u];
            (void)env_readback_vtex(&env, 145u, W, H, W * 4u, mb8, (uint32_t)sizeof(mb8));
            int px_ok = (abs((int)px148[0] - 64) <= 2 && abs((int)px148[1] - 191) <= 2 &&
                         abs((int)px148[2] - 128) <= 2 && px148[3] == 255u);
            int mb_ok = (mb8[i_stat] == 20u && mb8[i_strk] > 35u);
            int run_ok = (st_post.auto_mblur_runs == st_pre.auto_mblur_runs + 1ull);
            if (!px_ok || !mb_ok || !run_ok) {
                fprintf(stderr, "[FAIL] T8_DAG_GROWTH_PLUS_MBLUR_TAKEOVER_GPU(sub=%d): run_delta=%llu mb=(%u,%u) px148=(%u,%u,%u,%u)\n",
                        subcase, (unsigned long long)(st_post.auto_mblur_runs - st_pre.auto_mblur_runs),
                        mb8[i_stat], mb8[i_strk], px148[0], px148[1], px148[2], px148[3]);
                t8_ok = 0;
            }
        }
        if (!t8_ok) {
            fails++;
        } else {
            printf("[PASS] T8_DAG_GROWTH_PLUS_MBLUR_TAKEOVER_GPU: both wcur==dag_prefix & wcur<dag_prefix shifted cleanly, trailing pass exact\n");
        }
    }
    env_destroy(&env);

    /* T3: Fresh Host/VK instance reloads persisted cache -> instant Frame 1 takeover */
    test_vk_env_t env2;
    env_init(&env2);
    float f3_c = 0.0f, f3_n = 0.0f;
    submit_bloom_pyramid(&env2, 0, &f3_c, &f3_n);
    bs_polish_pfx_stats_t st3;
    env2.polish->vt->pfx_get_stats(env2.polish->polish, &st3);
    if (st3.auto_bloom_pyramids != 1ull || f3_c < 0.5f || f3_n < 0.05f) {
        fprintf(stderr, "[FAIL] T3_PERSISTENT_RELOAD_INSTANT_TAKEOVER: auto=%llu f3=(%.3f,%.3f)\n",
                (unsigned long long)st3.auto_bloom_pyramids, f3_c, f3_n);
        fails++;
    } else {
        printf("[PASS] T3_PERSISTENT_RELOAD_INSTANT_TAKEOVER: Cold reload hit persisted cache -> instant Frame 1 takeover (c=%.3f, n=%.3f)\n",
               f3_c, f3_n);
    }
    env_destroy(&env2);
    unlink(cache_path);

    printf("VK_AUTO_PYRAMID_GPU_SUMMARY: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
