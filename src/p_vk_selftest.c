/* vk.patron/src/p_vk_selftest.c — Renders rotating RGB triangle via SPIR-V -> Smelter -> Metal 4. */
#include "p_vk_selftest.h"
#include "p_vk_selftest_spv.h"
#include "bs_abi_vk_wire.h"
#include "bs_bellows_mem_ops.h"
#include "bs_core_abi.h"
#include <math.h>
#include <stdio.h>
enum { VK_ST_IMG = 3780u, VK_ST_VS = 1u, VK_ST_FS = 2u, VK_ST_PSO = 1u, VK_ST_FMT = 44u };
static void st_put(uint8_t *b, uint32_t *len, uint32_t cap, const void *src, uint32_t n) {
    if (*len + n <= cap) { (void)bs_mem_copy(NULL, b + *len, cap - *len, src, n); *len += n; }
}
static void st_spv(const p_vk_service_v1_t *vk, uint8_t *uma, uint32_t off, uint32_t id, const uint32_t *w, uint32_t nw) {
    (void)bs_mem_copy(NULL, uma + off, 4096u, w, (size_t)nw * 4u);
    vk_create_shader_pkt_t sp; (void)bs_mem_zero(NULL, &sp, sizeof(sp));
    sp.mod_id = id; sp.word_count = nw; sp.spv_ref.offset = off; sp.spv_ref.length = nw * 4u;
    (void)vk->exec_op(vk->ctx, VK_KIND_CREATE_SHADER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);
}
void p_vk_selftest_cleanup(void *vctx) {
    p_vk_selftest_t *st = (p_vk_selftest_t *)vctx;
    if (!st) return;
    if (st->ready && st->vk && st->vk->exec_op) {
        vk_destroy_res_pkt_t di = { BS_CORE_SLOT_TEXTURE, VK_ST_IMG, 0u, 0u, 0ull };
        vk_destroy_shader_pkt_t d1 = { VK_ST_VS, 0u }, d2 = { VK_ST_FS, 0u };
        (void)st->vk->exec_op(st->vk->ctx, VK_KIND_DESTROY_RES, &di, (uint32_t)sizeof(di), NULL, 0u, NULL);
        (void)st->vk->exec_op(st->vk->ctx, VK_KIND_DESTROY_SHADER, &d1, (uint32_t)sizeof(d1), NULL, 0u, NULL);
        (void)st->vk->exec_op(st->vk->ctx, VK_KIND_DESTROY_SHADER, &d2, (uint32_t)sizeof(d2), NULL, 0u, NULL);
    }
    if (st->uma && st->vk && st->vk->set_uma_pool) st->vk->set_uma_pool(st->vk->ctx, NULL, 0u);
    bs_mem_host_free(NULL, st->uma); st->uma = NULL; st->ready = 0u; st->w = 0u; st->h = 0u;
}
static int vk_st_setup(p_vk_selftest_t *st, uint32_t w, uint32_t h) {
    p_vk_selftest_cleanup(st);
    st->uma = (uint8_t *)bs_mem_host_alloc(NULL, 16384u, 16384u);
    if (!st->uma) return -2;
    (void)bs_mem_zero(NULL, st->uma, 16384u); st->vk->set_uma_pool(st->vk->ctx, st->uma, 16384u);
    vk_create_img_pkt_t ip; (void)bs_mem_zero(NULL, &ip, sizeof(ip));
    ip.slot = VK_ST_IMG; ip.gen = 1u; ip.width = w; ip.height = h; ip.pixel_format = VK_ST_FMT; ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
    ip.vk_usage = VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_SAMPLED;
    (void)st->vk->exec_op(st->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    st_spv(st->vk, st->uma, 0u, VK_ST_VS, kVkStVsSpv, 516u); st_spv(st->vk, st->uma, 4096u, VK_ST_FS, kVkStFsSpv, 123u);
    vk_wire_gfx_pipe_desc_t gp; (void)bs_mem_zero(NULL, &gp, sizeof(gp));
    gp.vgpso_id = VK_ST_PSO; gp.vs_mod_id = VK_ST_VS; gp.fs_mod_id = VK_ST_FS; gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f; gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = VK_ST_FMT; gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    (void)bs_mem_copy(NULL, st->uma + 8192u, 8192u, &gp, sizeof(gp));
    vk_create_pipeline_pkt_t pp; (void)bs_mem_zero(NULL, &pp, sizeof(pp));
    pp.vgpso_id = VK_ST_PSO; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp); pp.desc_ref.offset = 8192u; pp.desc_ref.length = (uint32_t)sizeof(gp);
    (void)st->vk->exec_op(st->vk->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
    vk_submit_cmdbuf_pkt_t bsb; (void)bs_mem_zero(NULL, &bsb, sizeof(bsb));
    (void)st->vk->exec_op(st->vk->ctx, VK_KIND_SUBMIT_CMDBUF, &bsb, (uint32_t)sizeof(bsb), NULL, 0u, NULL);
    if (st->vk->flush_compiles) st->vk->flush_compiles(st->vk->ctx);
    if (st->sh && st->sh->vt && st->sh->vt->drain_compiled) (void)st->sh->vt->drain_compiled(st->sh->shader);
    st->w = w; st->h = h; st->ready = 1u; return 0;
}
static int vk_st_render(void *vctx, const bs_selftest_gfx_frame_req_t *req, bs_tex_id *out_tex,
                        char *label, uint32_t lcap, char *detail, uint32_t dcap) {
    p_vk_selftest_t *st = (p_vk_selftest_t *)vctx;
    if (!st || !st->vk || !req || !out_tex || !req->width || !req->height) return -1;
    if (label && lcap) (void)snprintf(label, lcap, "Vulkan 1.4 Patron");
    if (!st->ready || st->w != req->width || st->h != req->height) {
        int rc = vk_st_setup(st, req->width, req->height);
        if (rc != 0) { if (detail && dcap) (void)snprintf(detail, dcap, "Vulkan setup failed (%d)", rc); return rc; }
    }
    uint8_t cb[512]; uint32_t len = 0u; const float bg[4] = { 0.08f, 0.09f, 0.14f, 1.0f };
    vk_wire_dyn_att_t att; (void)bs_mem_zero(NULL, &att, sizeof(att));
    att.tex_slot = VK_ST_IMG; att.tex_gen = 1u; att.mtl_fmt = VK_ST_FMT; att.width = (uint16_t)st->w;
    att.height = (uint16_t)st->h; att.sample_count = 1u; att.load_op = 1u;
    (void)bs_mem_copy(NULL, att.clear_u, sizeof(att.clear_u), bg, sizeof(bg));
    vk_cmd_begin_rendering_host_t br; (void)bs_mem_zero(NULL, &br, sizeof(br));
    br.h.op = VK_CMD_BEGIN_RENDERING_HOST; br.h.size = (uint16_t)(sizeof(br) + sizeof(att));
    br.area_w = st->w; br.area_h = st->h; br.layer_count = 1u; br.color_count = 1u;
    vk_cmd_bind_pipe_t bp; (void)bs_mem_zero(NULL, &bp, sizeof(bp)); bp.h.op = VK_CMD_BIND_PIPE; bp.h.size = (uint16_t)sizeof(bp); bp.pso_slot = VK_ST_PSO;
    vk_cmd_viewport_t vp; (void)bs_mem_zero(NULL, &vp, sizeof(vp)); vp.h.op = VK_CMD_SET_VIEWPORT; vp.h.size = (uint16_t)sizeof(vp);
    vp.w = (float)st->w; vp.h_vp = (float)st->h; vp.max_z = 1.0f; vp.sc_w = st->w; vp.sc_h = st->h; vp.vp_count = 1u;
    vk_cmd_scissor_t sc; (void)bs_mem_zero(NULL, &sc, sizeof(sc)); sc.h.op = VK_CMD_SET_SCISSOR; sc.h.size = (uint16_t)sizeof(sc); sc.w = st->w; sc.h_sc = st->h; sc.sc_count = 1u;
    struct { vk_cmd_push_const_t h; float v[12]; } pc; (void)bs_mem_zero(NULL, &pc, sizeof(pc));
    pc.h.h.op = VK_CMD_PUSH_CONST; pc.h.h.size = (uint16_t)sizeof(pc); pc.h.byte_len = 48u; pc.h.stage_flags = 1u;
    float asp = (float)st->w / (float)st->h;
    for (int i = 0; i < 3; i++) { float a = req->phase_rad + (float)i * 2.0943951f - 1.5707963f; pc.v[i * 4] = cosf(a) * 0.72f / asp; pc.v[i * 4 + 1] = sinf(a) * 0.72f; }
    vk_cmd_draw_t dr; (void)bs_mem_zero(NULL, &dr, sizeof(dr)); dr.h.op = VK_CMD_DRAW; dr.h.size = (uint16_t)sizeof(dr); dr.vertex_count = 3u; dr.instance_count = 1u;
    vk_cmd_hdr_t er = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(er) };
    st_put(cb, &len, sizeof(cb), &br, sizeof(br)); st_put(cb, &len, sizeof(cb), &att, sizeof(att)); st_put(cb, &len, sizeof(cb), &bp, sizeof(bp)); st_put(cb, &len, sizeof(cb), &vp, sizeof(vp));
    st_put(cb, &len, sizeof(cb), &sc, sizeof(sc)); st_put(cb, &len, sizeof(cb), &pc, sizeof(pc)); st_put(cb, &len, sizeof(cb), &dr, sizeof(dr)); st_put(cb, &len, sizeof(cb), &er, sizeof(er));
    (void)st->vk->exec_cmdbuf(st->vk->ctx, NULL, cb, len);
    vk_ask_pkt_t ask; vk_ans_sync_pkt_t ans; uint32_t alen = 0u; (void)bs_mem_zero(NULL, &ask, sizeof(ask));
    ask.query_type = VK_ASK_SYNC_COMMIT; ask.arg1 = (req->frame_index == 0u) ? 1u : 0u;
    (void)st->vk->exec_op(st->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
    *out_tex = st->vk->resolve_tex_id(st->vk->ctx, VK_ST_IMG);
    if (!BS_TEX_ID_IS_VALID(*out_tex)) { if (detail && dcap) (void)snprintf(detail, dcap, "Vulkan target invalid"); return -3; }
    if (detail && dcap) (void)snprintf(detail, dcap, "Vulkan 1.4 SPIR-V -> Smelter -> Metal 4 triangle OK"); return 0;
}
void p_vk_selftest_register(p_vk_selftest_t *st, const bs_forge_services_v1_t *svc, const p_vk_service_v1_t *vk, const bs_forge_shader_service_v1_t *sh) {
    if (!st || !svc || !svc->register_capability || !vk) return;
    st->vk = vk; st->sh = sh; st->svc.size = (uint32_t)sizeof(st->svc); st->svc.abi_version = BS_SELFTEST_GFX_ABI_V1;
    st->svc.ctx = st; st->svc.render_frame = vk_st_render; st->svc.cleanup = p_vk_selftest_cleanup;
    bs_cap_desc_v1_t cap = { (uint32_t)sizeof(cap), BS_CAP_DOMAIN_FEATURE, "selftest.gfx.vk", "vk.selftest.1.4", BS_CAP_VERSION(1u, 4u, 0u), BS_CAP_PRIO_BUILTIN, BS_SELFTEST_GFX_ABI_V1, 0u, &st->svc };
    (void)svc->register_capability(svc->host_ctx, svc->self_service_id, &cap);
}
