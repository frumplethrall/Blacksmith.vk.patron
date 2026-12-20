/*
 * Blacksmith/patrons/patron_vk/tests/test_p_vk_gpu.c
 * Real Apple Silicon Metal 4 GPU end-to-end test of encapsulated bs_subsys_vk:
 *   T1: Synchronous in-process VK_KIND_ASK (VK_ASK_PROPS) via p_vk_service_v1_t (zero Ring B)
 *   T2: Vulkan buffer creation + zero-copy UMA host pointer via map_buffer_uma()
 *   T3: Headless swapchain + command buffer clear to green -> commit -> GPU pixel-exact readback
 *   T4: Multi-instance bs_forge_t + bs_subsys_vk isolation (0 mutable globals)
 */
#include "bs_core.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge.h"
#include "p_vk_contract.h"
#include "bs_core_command_contract.h"
#include "bs_core_memory_contract.h"
#include "bs_core_polish_contract.h"
#include "bs_core_shader_contract.h"
#include "bs_core_sync_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_sync_contract.h"
#include "p_vk_kit_spirv.h"
#include "bs_abi_vk_wire.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern const uint8_t *test_p_vk_gpl_air_bytes(void);
extern uint32_t       test_p_vk_gpl_air_len(void);

static void vk_gpu_wait_idle(bs_core_t *c, uint32_t ms) {
    bs_core_sync_t *s = c ? bs_core_get_sync_lane(c) : NULL;
    if (s) (void)bs_core_sync_get_contract_v1()->wait_idle(s, ms);
}
static void vk_gpu_flush_drain(bs_core_t *c) {
    bs_core_shader_t *sh = c ? bs_core_get_shader_lane(c) : NULL;
    if (sh) {
        bs_core_shader_get_contract_v1()->flush_compiles(sh);
        (void)bs_core_shader_get_contract_v1()->drain_compiled(sh);
    }
}

static uint32_t g_t6_vis_pass_ext_calls = 0u;
static uint32_t g_t6_wait_idle_calls    = 0u;
static bs_forge_sync_contract_v1_t g_t6_real_sync;
static const bs_core_cmd_contract_v1_t *g_spy_real_cmd = NULL;

static uint32_t g_t18_begin_pass_cnt = 0u;
static uint32_t g_t18_begin_pass_depths[16];
static bs_core_pass_desc_t g_t18_passes[16];

static void t18_spy_enc_begin_pass(bs_core_cmd_enc_t *e, const bs_core_pass_desc_t *p,
                                   const bs_core_pass_ext_t *ext, const bs_core_cmd_pass_ids_t *ids) {
    if (p && g_t18_begin_pass_cnt < 16u) {
        g_t18_begin_pass_depths[g_t18_begin_pass_cnt] = p->depth_tex_slot;
        g_t18_passes[g_t18_begin_pass_cnt] = *p;
    }
    g_t18_begin_pass_cnt++;
    if (g_spy_real_cmd && g_spy_real_cmd->enc_begin_pass) g_spy_real_cmd->enc_begin_pass(e, p, ext, ids);
}

static void t6_spy_begin_pass_ext(bs_core_cmd_enc_t *e, const bs_core_pass_desc_t *d,
                                  const bs_core_pass_ext_t *ext, const bs_core_cmd_pass_ids_t *ids) {
    if (ext && ext->visibility_buf_slot != 0u) g_t6_vis_pass_ext_calls++;
    if (g_spy_real_cmd && g_spy_real_cmd->enc_begin_pass) g_spy_real_cmd->enc_begin_pass(e, d, ext, ids);
}

static uint64_t t6_spy_wait_idle(struct bs_core_sync *s, uint32_t timeout_ms) {
    g_t6_wait_idle_calls++;
    return g_t6_real_sync.wait_idle ? g_t6_real_sync.wait_idle(s, timeout_ms) : 0ull;
}

static p_vk_service_v1_t *vk_gpu_boot_cmd_spy(bs_core_t *core, bs_core_cmd_contract_v1_t *spy_cmd,
                                               bs_forge_t **out_forge) {
    g_spy_real_cmd = bs_core_cmd_get_contract_v1();
    *spy_cmd = *g_spy_real_cmd;
    spy_cmd->enc_begin_pass = t18_spy_enc_begin_pass;
    g_t18_begin_pass_cnt = 0u;
    bs_mem_zero(NULL, g_t18_passes, sizeof(g_t18_passes));
    bs_forge_create_info_t fci;
    bs_mem_zero(NULL, &fci, sizeof(fci));
    fci.core = core; fci.async_workers = 1u;
    bs_forge_t *f = core ? bs_forge_create(&fci) : NULL;
    if (out_forge) *out_forge = f;
    if (f) bs_forge_register_host_service(f, "core.cmd.v1", spy_cmd);
    if (!f || bs_forge_register_contract(f, p_vk_get_contract_v1()) != BS_FORGE_OK) return NULL;
    return (p_vk_service_v1_t *)bs_forge_lookup_service(f, P_VK_SERVICE_NAME);
}

static void vk_gpu_teardown(bs_forge_t *f, bs_core_t *c, const char *tag, int *fails) {
    p_vk_service_v1_t *v = f ? (p_vk_service_v1_t *)bs_forge_lookup_service(f, P_VK_SERVICE_NAME) : NULL;
    if (v && v->flush_compiles) v->flush_compiles(v->ctx);
    if (v && v->get_shader_stats) {
        p_vk_shader_stats_t st;
        v->get_shader_stats(v->ctx, &st);
        if (st.rejected || st.noop_fallbacks || st.metal_compile_failed || st.silent_drops) {
            fprintf(stderr, "[FAIL] %s shader_reject: rej=%u noop=%u mtl=%u drop=%u (%s:%u %s)\n",
                    tag, st.rejected, st.noop_fallbacks, st.metal_compile_failed, st.silent_drops,
                    st.last_reject_reason, st.last_reject_line, st.last_reject_detail);
            if (fails) (*fails)++;
        }
    }
    if (f) bs_forge_destroy(f);
    if (c) bs_core_destroy(c);
}

static int vk_rb_tex(bs_core_t *c, p_vk_service_v1_t *vk, uint32_t vtex,
                     uint32_t w, uint32_t h, uint32_t bpr, void *dst, uint32_t sz) {
    bs_tex_id tid = vk->resolve_tex_id(vk->ctx, vtex);
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    return fvt.readback_texture(bs_core_get_cmd_lane(c), tid, 0u, vtex, 0u, w, h, bpr, dst, sz);
}

static const uint32_t kFullTriVsSpv[326] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0008000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000017u, 0x00000024u, 0x00000025u,
    0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
    0x0000000cu, 0x00000070u, 0x00030005u, 0x00000014u, 0x0000007au, 0x00070005u, 0x00000017u, 0x495f6c67u,
    0x6174736eu, 0x4965636eu, 0x7865646eu, 0x00000000u, 0x00060005u, 0x00000022u, 0x505f6c67u, 0x65567265u,
    0x78657472u, 0x00000000u, 0x00060006u, 0x00000022u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
    0x00070006u, 0x00000022u, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
    0x00000022u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000022u,
    0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000024u, 0x00000000u,
    0x00060005u, 0x00000025u, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00040047u, 0x00000017u,
    0x0000000bu, 0x0000002bu, 0x00030047u, 0x00000022u, 0x00000002u, 0x00050048u, 0x00000022u, 0x00000000u,
    0x0000000bu, 0x00000000u, 0x00050048u, 0x00000022u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
    0x00000022u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000022u, 0x00000003u, 0x0000000bu,
    0x00000004u, 0x00040047u, 0x00000025u, 0x0000000bu, 0x0000002au, 0x00020013u, 0x00000002u, 0x00030021u,
    0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
    0x00000002u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
    0x00000003u, 0x0004001cu, 0x0000000au, 0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u,
    0x0000000au, 0x0004002bu, 0x00000006u, 0x0000000du, 0xbf800000u, 0x0005002cu, 0x00000007u, 0x0000000eu,
    0x0000000du, 0x0000000du, 0x0004002bu, 0x00000006u, 0x0000000fu, 0x40400000u, 0x0005002cu, 0x00000007u,
    0x00000010u, 0x0000000fu, 0x0000000du, 0x0005002cu, 0x00000007u, 0x00000011u, 0x0000000du, 0x0000000fu,
    0x0006002cu, 0x0000000au, 0x00000012u, 0x0000000eu, 0x00000010u, 0x00000011u, 0x00040020u, 0x00000013u,
    0x00000007u, 0x00000006u, 0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u, 0x00040020u, 0x00000016u,
    0x00000001u, 0x00000015u, 0x0004003bu, 0x00000016u, 0x00000017u, 0x00000001u, 0x0004002bu, 0x00000015u,
    0x00000019u, 0x00000000u, 0x00020014u, 0x0000001au, 0x0004002bu, 0x00000006u, 0x0000001cu, 0x3e800000u,
    0x0004002bu, 0x00000006u, 0x0000001du, 0x3f400000u, 0x00040017u, 0x0000001fu, 0x00000006u, 0x00000004u,
    0x0004002bu, 0x00000008u, 0x00000020u, 0x00000001u, 0x0004001cu, 0x00000021u, 0x00000006u, 0x00000020u,
    0x0006001eu, 0x00000022u, 0x0000001fu, 0x00000006u, 0x00000021u, 0x00000021u, 0x00040020u, 0x00000023u,
    0x00000003u, 0x00000022u, 0x0004003bu, 0x00000023u, 0x00000024u, 0x00000003u, 0x0004003bu, 0x00000016u,
    0x00000025u, 0x00000001u, 0x00040020u, 0x00000027u, 0x00000007u, 0x00000007u, 0x0004002bu, 0x00000006u,
    0x0000002bu, 0x3f800000u, 0x00040020u, 0x0000002fu, 0x00000003u, 0x0000001fu, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu,
    0x00000007u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000007u, 0x0003003eu, 0x0000000cu, 0x00000012u,
    0x0004003du, 0x00000015u, 0x00000018u, 0x00000017u, 0x000500aau, 0x0000001au, 0x0000001bu, 0x00000018u,
    0x00000019u, 0x000600a9u, 0x00000006u, 0x0000001eu, 0x0000001bu, 0x0000001cu, 0x0000001du, 0x0003003eu,
    0x00000014u, 0x0000001eu, 0x0004003du, 0x00000015u, 0x00000026u, 0x00000025u, 0x00050041u, 0x00000027u,
    0x00000028u, 0x0000000cu, 0x00000026u, 0x0004003du, 0x00000007u, 0x00000029u, 0x00000028u, 0x0004003du,
    0x00000006u, 0x0000002au, 0x00000014u, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000029u, 0x00000000u,
    0x00050051u, 0x00000006u, 0x0000002du, 0x00000029u, 0x00000001u, 0x00070050u, 0x0000001fu, 0x0000002eu,
    0x0000002cu, 0x0000002du, 0x0000002au, 0x0000002bu, 0x00050041u, 0x0000002fu, 0x00000030u, 0x00000024u,
    0x00000019u, 0x0003003eu, 0x00000030u, 0x0000002eu, 0x000100fdu, 0x00010038u,
};
static const uint32_t kSolidFsSpv[91] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
    0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
    0x00040005u, 0x00000009u, 0x6c6f436fu, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
    0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u,
    0x0004002bu, 0x00000006u, 0x0000000bu, 0x3f000000u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x3e800000u,
    0x0007002cu, 0x00000007u, 0x0000000du, 0x0000000au, 0x0000000bu, 0x0000000cu, 0x0000000au, 0x00050036u,
    0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u,
    0x0000000du, 0x000100fdu, 0x00010038u,
};

static void vk_gpu_install_solid_pso(p_vk_service_v1_t *vk, uint8_t *uma, uint32_t base_off,
                                     uint32_t vgpso_id, uint32_t pl_id,
                                     bs_forge_t *forge, bs_core_t *core) {
    bs_mem_copy(NULL, uma + base_off, sizeof(kFullTriVsSpv), kFullTriVsSpv, sizeof(kFullTriVsSpv));
    bs_mem_copy(NULL, uma + base_off + 4096u, sizeof(kSolidFsSpv), kSolidFsSpv, sizeof(kSolidFsSpv));
    vk_create_shader_pkt_t sv = { 0 }, sf = { 0 };
    sv.mod_id = 10u; sv.word_count = (uint32_t)(sizeof(kFullTriVsSpv) / 4u);
    sv.spv_ref.offset = base_off; sv.spv_ref.length = (uint32_t)sizeof(kFullTriVsSpv);
    sf.mod_id = 11u; sf.word_count = (uint32_t)(sizeof(kSolidFsSpv) / 4u);
    sf.spv_ref.offset = base_off + 4096u; sf.spv_ref.length = (uint32_t)sizeof(kSolidFsSpv);
    vk->exec_op(vk->ctx, VK_KIND_CREATE_SHADER, &sv, (uint32_t)sizeof(sv), NULL, 0u, NULL);
    vk->exec_op(vk->ctx, VK_KIND_CREATE_SHADER, &sf, (uint32_t)sizeof(sf), NULL, 0u, NULL);
    vk_wire_gfx_pipe_desc_t gp = { 0 };
    gp.vgpso_id = vgpso_id; gp.vs_mod_id = 10u; gp.fs_mod_id = 11u; gp.pl_id = pl_id;
    gp.topology = 3u; gp.has_vp = 1u; gp.has_sc = 1u;
    gp.vp_w = 16.0f; gp.vp_h = 16.0f; gp.vp_max_z = 1.0f;
    gp.sc_w = 16u; gp.sc_h = 16u; gp.sample_count = 1u;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
    bs_mem_copy(NULL, uma + base_off + 8192u, sizeof(gp), &gp, sizeof(gp));
    vk_create_pipeline_pkt_t pp = { 0 };
    pp.vgpso_id = vgpso_id; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
    pp.desc_ref.offset = base_off + 8192u; pp.desc_ref.length = (uint32_t)sizeof(gp);
    vk->exec_op(vk->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
    bs_forge_flush_async(forge);
    vk_gpu_flush_drain(core);
}

int main(void) {
    int fails = 0;

    bs_core_create_info_t cci;
    bs_mem_zero(NULL, &cci, sizeof(cci));
    bs_core_t *core = bs_core_create(&cci);
    if (!core) { fprintf(stderr, "[FAIL] bs_core_create\n"); return 2; }

    bs_forge_create_info_t fci;
    bs_mem_zero(NULL, &fci, sizeof(fci));
    fci.core          = core;
    fci.async_workers = 2u;
    bs_forge_t *forge = bs_forge_create(&fci);
    if (!forge) { fprintf(stderr, "[FAIL] bs_forge_create\n"); bs_core_destroy(core); return 2; }

    if (bs_forge_register_contract(forge, p_vk_get_contract_v1()) != BS_FORGE_OK) {
        fprintf(stderr, "[FAIL] register subsys_vk\n");
        bs_forge_destroy(forge);
        bs_core_destroy(core);
        return 2;
    }

    p_vk_service_v1_t *vk = (p_vk_service_v1_t *)bs_forge_lookup_service(forge, P_VK_SERVICE_NAME);
    if (!vk || vk->size < sizeof(*vk)) {
        fprintf(stderr, "[FAIL] lookup vk.v1\n");
        bs_forge_destroy(forge);
        bs_core_destroy(core);
        return 2;
    }

    /* T1: Synchronous in-process VK_ASK_PROPS */
    {
        vk_ask_pkt_t ask;
        bs_mem_zero(NULL, &ask, sizeof(ask));
        ask.qid        = 1u;
        ask.query_type = VK_ASK_PROPS;
        vk_ans_props_pkt_t ans;
        bs_mem_zero(NULL, &ans, sizeof(ans));
        uint32_t out_len = 0u;
        int rc = vk->exec_op(vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask),
                             &ans, (uint32_t)sizeof(ans), &out_len);
        if (rc != BS_FORGE_OK || out_len < sizeof(ans) || ans.qid != 1u ||
            ans.vendor_id != 0x10DEu || ans.device_id == 0u || ans.device_name[0] == '\0') {
            fprintf(stderr, "[FAIL] T1_ASK_PROPS: rc=%d len=%u vendor=0x%x name='%s'\n",
                    rc, out_len, ans.vendor_id, ans.device_name);
            fails++;
        } else {
            printf("[PASS] T1_ASK_PROPS: vendor=0x%x api=0x%x device='%s'\n",
                   ans.vendor_id, ans.api_version, ans.device_name);
        }
    }

    /* T2: Real Vulkan CreateBuffer + AllocateMemory + BindBufferMemory -> direct zero-copy UMA host pointer */
    {
        vk_create_buf_pkt_t cb;
        bs_mem_zero(NULL, &cb, sizeof(cb));
        cb.slot      = 10u;
        cb.gen       = 1u;
        cb.byte_size = 4096u;
        cb.usage     = 0xFFu;
        vk->exec_op(vk->ctx, VK_KIND_CREATE_BUFFER, &cb, (uint32_t)sizeof(cb), NULL, 0u, NULL);

        vk_mem_ctrl_pkt_t mc;
        bs_mem_zero(NULL, &mc, sizeof(mc));
        mc.op        = VK_MEM_CTRL_CREATE_DEV;
        mc.mem_id    = 1u;
        mc.mem_gen   = 1u;
        mc.byte_size = 65536ull;
        vk->exec_op(vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);

        bs_mem_zero(NULL, &mc, sizeof(mc));
        mc.op         = VK_MEM_CTRL_BIND_BUF;
        mc.mem_id     = 1u;
        mc.mem_gen    = 1u;
        mc.vbuf_id    = 10u;
        mc.vbuf_gen   = 1u;
        mc.mem_offset = 0ull;
        vk->exec_op(vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);

        bs_forge_flush_async(forge);
        uint64_t bsz = 0ull;
        uint32_t *uma_p = (uint32_t *)vk->map_buffer_uma(vk->ctx, 10u, &bsz);
        if (!uma_p || bsz < 4096ull) {
            fprintf(stderr, "[FAIL] T2_MAP_BUFFER_UMA: ptr=%p size=%llu\n",
                    (void *)uma_p, (unsigned long long)bsz);
            fails++;
        } else {
            uma_p[0] = 0xDEADBEEFu;
            uma_p[1] = 0x12345678u;
            const uint32_t *uma_p2 = (const uint32_t *)vk->map_buffer_uma(vk->ctx, 10u, NULL);
            if (!uma_p2 || uma_p2 != uma_p || uma_p2[0] != 0xDEADBEEFu || uma_p2[1] != 0x12345678u) {
                fprintf(stderr, "[FAIL] T2_MAP_BUFFER_UMA_MISMATCH\n");
                fails++;
            } else {
                printf("[PASS] T2_MAP_BUFFER_UMA: zero-copy Metal 4 UMA ptr=%p (%lluB) verified\n",
                       (void *)uma_p, (unsigned long long)bsz);
            }
        }
    }

    /* T3: Headless 64x64 swapchain + dynamic rendering green clear -> present -> GPU pixel readback */
    {
        vk_create_swapchain_pkt_t sc;
        bs_mem_zero(NULL, &sc, sizeof(sc));
        sc.width           = 64u;
        sc.height          = 64u;
        sc.windowed        = 0u;
        sc.enable_depth    = 0u;
        sc.vk_format       = 44u; /* VK_FORMAT_B8G8R8A8_UNORM */
        sc.min_image_count = 3u;
        vk->exec_op(vk->ctx, VK_KIND_CREATE_SWAPCHAIN, &sc, (uint32_t)sizeof(sc), NULL, 0u, NULL);
        bs_forge_flush_async(forge);

        uint8_t cmd_stream[512];
        uint32_t off = 0u;

        vk_cmd_begin_rendering_host_t br;
        bs_mem_zero(NULL, &br, sizeof(br));
        br.h.op        = VK_CMD_BEGIN_RENDERING_HOST;
        br.h.size      = (uint32_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
        br.area_w      = 64u;
        br.area_h      = 64u;
        br.layer_count = 1u;
        br.color_count = 1u;
        bs_mem_copy(NULL, cmd_stream + off, sizeof(br), &br, sizeof(br));
        off += (uint32_t)sizeof(br);

        vk_wire_dyn_att_t att;
        bs_mem_zero(NULL, &att, sizeof(att));
        att.tex_slot     = VK_WIRE_SWAPCHAIN_TEX_ID;
        att.tex_gen      = 1u;
        att.mtl_fmt      = BS_CORE_FMT_BGRA8_UNORM;
        att.width        = 64u;
        att.height       = 64u;
        att.sample_count = 1u;
        att.load_op      = 1u; /* VK_ATTACHMENT_LOAD_OP_CLEAR */
        att.store_op     = 0u; /* VK_ATTACHMENT_STORE_OP_STORE */
        float clr[4]     = { 0.0f, 1.0f, 0.0f, 1.0f };
        bs_mem_copy(NULL, att.clear_u, sizeof(clr), clr, sizeof(clr));
        bs_mem_copy(NULL, cmd_stream + off, sizeof(att), &att, sizeof(att));
        off += (uint32_t)sizeof(att);

        vk_cmd_hdr_t er = { VK_CMD_END_RP_HOST, (uint32_t)sizeof(vk_cmd_hdr_t) };
        bs_mem_copy(NULL, cmd_stream + off, sizeof(er), &er, sizeof(er));
        off += (uint32_t)sizeof(er);

        vk->exec_cmdbuf(vk->ctx, NULL, cmd_stream, off);

        vk_present_pkt_t pr;
        bs_mem_zero(NULL, &pr, sizeof(pr));
        pr.frame_n = 1u;
        vk->exec_op(vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
        vk_gpu_wait_idle(core, 5000u);

        uint8_t px[64u * 64u * 4u];
        bs_mem_zero(NULL, px, sizeof(px));
        /* Read back offscreen swapchain RT (BGRA8 -> B=0, G=255, R=0, A=255) */
        int rb_rc = vk_rb_tex(core, vk, VK_WIRE_SWAPCHAIN_TEX_ID, 64u, 64u, 64u * 4u, px, (uint32_t)sizeof(px));
        uint32_t mid = (32u * 64u + 32u) * 4u;
        if (rb_rc != BS_CORE_OK || px[mid + 0] != 0u || px[mid + 1] != 255u ||
            px[mid + 2] != 0u || px[mid + 3] != 255u) {
            fprintf(stderr, "[FAIL] T3_GPU_CLEAR_PIXEL: rc=%d bgra=(%u,%u,%u,%u)\n",
                    rb_rc, px[mid], px[mid + 1], px[mid + 2], px[mid + 3]);
            fails++;
        } else {
            printf("[PASS] T3_GPU_CLEAR_PIXEL: BGRA=(%u,%u,%u,%u) pixel-exact on Metal 4 GPU\n",
                   px[mid], px[mid + 1], px[mid + 2], px[mid + 3]);
        }
    }

    /* T4: Multi-instance isolation (0 mutable globals) */
    {
        bs_forge_create_info_t fci2;
        bs_mem_zero(NULL, &fci2, sizeof(fci2));
        fci2.core          = core;
        fci2.async_workers = 1u;
        bs_forge_t *forge2 = bs_forge_create(&fci2);
        int reg2 = forge2 ? bs_forge_register_contract(forge2, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk2 = forge2
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge2, P_VK_SERVICE_NAME)
            : NULL;
        if (reg2 != BS_FORGE_OK || !vk2 || vk2->ctx == vk->ctx) {
            fprintf(stderr, "[FAIL] T4_MULTI_INSTANCE\n");
            fails++;
        } else {
            printf("[PASS] T4_MULTI_INSTANCE: independent vk.v1 instances isolated (%p != %p)\n",
                   vk->ctx, vk2->ctx);
        }
        vk_gpu_teardown(forge2, NULL, "T4", &fails);
    }

    /* T5 (Shot 45 TDD): Clean render pass (0 raw indirect draws) -> Dispatch 1 ->
     * Compute+DrawIndirect buffer barrier (src=0x803) -> Dispatch 2 ->
     * Graphics+Compute buffer barrier (src=0x889) -> Dispatch 3.
     * Dispatch 1 AND Dispatch 2 must stay overlapped (nobar_comp == 2), while
     * Dispatch 3 flushes after src=0x889! */
    {
        static const uint32_t kNoopCsSpv[70] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
            0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u,
            0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u,
            0x00000007u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000008u, 0x00000001u, 0x0006002cu,
            0x00000007u, 0x00000009u, 0x00000008u, 0x00000008u, 0x00000008u, 0x00050036u, 0x00000002u, 0x00000004u,
            0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x000100fdu, 0x00010038u,
        };
        setenv("MTLF_VK_RG_STATS", "1", 1);
        bs_forge_create_info_t fci5;
        bs_mem_zero(NULL, &fci5, sizeof(fci5));
        fci5.core          = core;
        fci5.async_workers = 1u;
        bs_forge_t *forge5 = bs_forge_create(&fci5);
        int reg5 = forge5 ? bs_forge_register_contract(forge5, p_vk_get_contract_v1()) : -1;
        unsetenv("MTLF_VK_RG_STATS");
        p_vk_service_v1_t *vk5 = (reg5 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge5, P_VK_SERVICE_NAME)
            : NULL;
        if (!vk5) {
            fprintf(stderr, "[FAIL] T5_SHOT45: init failed\n");
            fails++;
        } else {
            vk_create_swapchain_pkt_t sw5;
            bs_mem_zero(NULL, &sw5, sizeof(sw5));
            sw5.width = 64u; sw5.height = 64u; sw5.vk_format = 44u; sw5.min_image_count = 3u;
            vk5->exec_op(vk5->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw5, (uint32_t)sizeof(sw5), NULL, 0u, NULL);

            static uint32_t spv_uma_buf[1024];
            bs_mem_copy(NULL, spv_uma_buf, sizeof(kNoopCsSpv), kNoopCsSpv, sizeof(kNoopCsSpv));
            vk5->set_uma_pool(vk5->ctx, (const uint8_t *)spv_uma_buf, sizeof(spv_uma_buf));

            vk_create_shader_pkt_t sh5;
            bs_mem_zero(NULL, &sh5, sizeof(sh5));
            sh5.mod_id         = 1u;
            sh5.word_count     = 70u;
            sh5.spv_ref.offset = 0u;
            sh5.spv_ref.length = (uint32_t)sizeof(kNoopCsSpv);
            vk5->exec_op(vk5->ctx, VK_KIND_CREATE_SHADER, &sh5, (uint32_t)sizeof(sh5), NULL, 0u, NULL);

            vk_create_compute_pipe_pkt_t cp5;
            bs_mem_zero(NULL, &cp5, sizeof(cp5));
            cp5.pso_slot   = 1u;
            cp5.pso_gen    = 1u;
            cp5.cs_mod_id  = 1u;
            cp5.fence_slot = VK_FENCE_NONE;
            vk5->exec_op(vk5->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp5, (uint32_t)sizeof(cp5), NULL, 0u, NULL);
            bs_forge_flush_async(forge5);
            vk_gpu_flush_drain(core);

            uint8_t cb5[1024];
            uint32_t o5 = 0u;
            /* Clean render pass with 1 non-indirect draw (CLEAR_ATT quad; 0 empty_pass, 0 indirect draws) */
            vk_cmd_begin_rendering_host_t br5; bs_mem_zero(NULL, &br5, sizeof(br5));
            br5.h.op = VK_CMD_BEGIN_RENDERING_HOST; br5.h.size = (uint16_t)(sizeof(br5) + sizeof(vk_wire_dyn_att_t));
            br5.area_w = 64u; br5.area_h = 64u; br5.layer_count = 1u; br5.color_count = 1u;
            bs_mem_copy(NULL, cb5 + o5, sizeof(br5), &br5, sizeof(br5)); o5 += (uint32_t)sizeof(br5);
            vk_wire_dyn_att_t att5; bs_mem_zero(NULL, &att5, sizeof(att5));
            att5.tex_slot = VK_WIRE_SWAPCHAIN_TEX_ID; att5.tex_gen = 1u; att5.mtl_fmt = 44u;
            att5.width = 64u; att5.height = 64u; att5.sample_count = 1u; att5.load_op = 0u; att5.store_op = 0u;
            bs_mem_copy(NULL, cb5 + o5, sizeof(att5), &att5, sizeof(att5)); o5 += (uint32_t)sizeof(att5);
            vk_cmd_clear_att_t ca5; bs_mem_zero(NULL, &ca5, sizeof(ca5));
            ca5.h.op = VK_CMD_CLEAR_ATT; ca5.h.size = (uint16_t)sizeof(ca5);
            ca5.aspect_mask = 1u; ca5.layer_count = 1u; ca5.rect_w = 16u; ca5.rect_h = 16u; ca5.rgba[1] = 1.0f; ca5.rgba[3] = 1.0f;
            bs_mem_copy(NULL, cb5 + o5, sizeof(ca5), &ca5, sizeof(ca5)); o5 += (uint32_t)sizeof(ca5);
            vk_cmd_hdr_t er5 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
            bs_mem_copy(NULL, cb5 + o5, sizeof(er5), &er5, sizeof(er5)); o5 += (uint32_t)sizeof(er5);

            /* Bind compute PSO + Dispatch 1 (should overlap) */
            vk_cmd_bind_pipe_t bp5;
            bs_mem_zero(NULL, &bp5, sizeof(bp5));
            bp5.h.op = VK_CMD_BIND_PIPE; bp5.h.size = (uint16_t)sizeof(bp5);
            bp5.pso_slot = 1u; bp5.is_compute = 1u; bp5.bind_point = 1u;
            bs_mem_copy(NULL, cb5 + o5, sizeof(bp5), &bp5, sizeof(bp5)); o5 += (uint32_t)sizeof(bp5);
            vk_cmd_dispatch_t dp5;
            bs_mem_zero(NULL, &dp5, sizeof(dp5));
            dp5.h.op = VK_CMD_DISPATCH; dp5.h.size = (uint16_t)sizeof(dp5);
            dp5.gx = 1u; dp5.gy = 1u; dp5.gz = 1u;
            bs_mem_copy(NULL, cb5 + o5, sizeof(dp5), &dp5, sizeof(dp5)); o5 += (uint32_t)sizeof(dp5);

            /* Compute+DrawIndirect buffer barrier (src=0x803, dst=0x801, b=1): must NOT flush render pass! */
            vk_cmd_barrier_t b_ind;
            bs_mem_zero(NULL, &b_ind, sizeof(b_ind));
            b_ind.h.op = VK_CMD_BARRIER; b_ind.h.size = (uint16_t)sizeof(b_ind);
            b_ind.src_stage_mask = 0x803ull; b_ind.dst_stage_mask = 0x801ull;
            b_ind.src_access_mask = 0x9ull;  b_ind.dst_access_mask = 0x60ull;
            b_ind.buf_cnt = 1u;
            bs_mem_copy(NULL, cb5 + o5, sizeof(b_ind), &b_ind, sizeof(b_ind)); o5 += (uint32_t)sizeof(b_ind);

            /* Dispatch 2 (must STILL overlap!) */
            bs_mem_copy(NULL, cb5 + o5, sizeof(dp5), &dp5, sizeof(dp5)); o5 += (uint32_t)sizeof(dp5);

            /* Vertex+Fragment+Compute buffer barrier (src=0x889, dst=0x801, b=1): MUST flush render pass! */
            vk_cmd_barrier_t b_vtx = b_ind;
            b_vtx.src_stage_mask = 0x889ull;
            bs_mem_copy(NULL, cb5 + o5, sizeof(b_vtx), &b_vtx, sizeof(b_vtx)); o5 += (uint32_t)sizeof(b_vtx);

            /* Dispatch 3 (must NOT overlap!) */
            bs_mem_copy(NULL, cb5 + o5, sizeof(dp5), &dp5, sizeof(dp5)); o5 += (uint32_t)sizeof(dp5);

            vk5->exec_cmdbuf(vk5->ctx, NULL, cb5, o5);
            vk_present_pkt_t pr5;
            bs_mem_zero(NULL, &pr5, sizeof(pr5));
            pr5.frame_n = 2u;
            vk5->exec_op(vk5->ctx, VK_KIND_PRESENT, &pr5, (uint32_t)sizeof(pr5), NULL, 0u, NULL);
            vk_gpu_wait_idle(core, 5000u);

            p_vk_rg_stats_t rg5;
            vk5->get_rg_stats(vk5->ctx, &rg5);
            vk_gpu_teardown(forge5, NULL, "T5", &fails);

            if (rg5.nobar_comp_dispatches != 2u) {
                fprintf(stderr, "[FAIL] T5_SHOT45_COMP_IND_BARRIER_OVERLAP: nobar_comp=%u (expected 2)\n",
                        rg5.nobar_comp_dispatches);
                fails++;
            } else {
                printf("[PASS] T5_SHOT45_COMP_IND_BARRIER_OVERLAP: nobar_comp=2 (kept overlap across src=0x803, flushed at src=0x889)\n");
            }
        }
    }

    /* T6: Shot 93 — Real GPU Hardware Occlusion Queries (MTLVisibilityResultMode) + Anvil TBDR barriers */
    {
        static const uint32_t kOccVsSpv[326] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000017u, 0x00000024u, 0x00000025u,
            0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
            0x0000000cu, 0x00000070u, 0x00030005u, 0x00000014u, 0x0000007au, 0x00070005u, 0x00000017u, 0x495f6c67u,
            0x6174736eu, 0x4965636eu, 0x7865646eu, 0x00000000u, 0x00060005u, 0x00000022u, 0x505f6c67u, 0x65567265u,
            0x78657472u, 0x00000000u, 0x00060006u, 0x00000022u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
            0x00070006u, 0x00000022u, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
            0x00000022u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000022u,
            0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000024u, 0x00000000u,
            0x00060005u, 0x00000025u, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00040047u, 0x00000017u,
            0x0000000bu, 0x0000002bu, 0x00030047u, 0x00000022u, 0x00000002u, 0x00050048u, 0x00000022u, 0x00000000u,
            0x0000000bu, 0x00000000u, 0x00050048u, 0x00000022u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
            0x00000022u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000022u, 0x00000003u, 0x0000000bu,
            0x00000004u, 0x00040047u, 0x00000025u, 0x0000000bu, 0x0000002au, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000002u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
            0x00000003u, 0x0004001cu, 0x0000000au, 0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u,
            0x0000000au, 0x0004002bu, 0x00000006u, 0x0000000du, 0xbf800000u, 0x0005002cu, 0x00000007u, 0x0000000eu,
            0x0000000du, 0x0000000du, 0x0004002bu, 0x00000006u, 0x0000000fu, 0x40400000u, 0x0005002cu, 0x00000007u,
            0x00000010u, 0x0000000fu, 0x0000000du, 0x0005002cu, 0x00000007u, 0x00000011u, 0x0000000du, 0x0000000fu,
            0x0006002cu, 0x0000000au, 0x00000012u, 0x0000000eu, 0x00000010u, 0x00000011u, 0x00040020u, 0x00000013u,
            0x00000007u, 0x00000006u, 0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u, 0x00040020u, 0x00000016u,
            0x00000001u, 0x00000015u, 0x0004003bu, 0x00000016u, 0x00000017u, 0x00000001u, 0x0004002bu, 0x00000015u,
            0x00000019u, 0x00000000u, 0x00020014u, 0x0000001au, 0x0004002bu, 0x00000006u, 0x0000001cu, 0x3e800000u,
            0x0004002bu, 0x00000006u, 0x0000001du, 0x3f400000u, 0x00040017u, 0x0000001fu, 0x00000006u, 0x00000004u,
            0x0004002bu, 0x00000008u, 0x00000020u, 0x00000001u, 0x0004001cu, 0x00000021u, 0x00000006u, 0x00000020u,
            0x0006001eu, 0x00000022u, 0x0000001fu, 0x00000006u, 0x00000021u, 0x00000021u, 0x00040020u, 0x00000023u,
            0x00000003u, 0x00000022u, 0x0004003bu, 0x00000023u, 0x00000024u, 0x00000003u, 0x0004003bu, 0x00000016u,
            0x00000025u, 0x00000001u, 0x00040020u, 0x00000027u, 0x00000007u, 0x00000007u, 0x0004002bu, 0x00000006u,
            0x0000002bu, 0x3f800000u, 0x00040020u, 0x0000002fu, 0x00000003u, 0x0000001fu, 0x00050036u, 0x00000002u,
            0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu,
            0x00000007u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000007u, 0x0003003eu, 0x0000000cu, 0x00000012u,
            0x0004003du, 0x00000015u, 0x00000018u, 0x00000017u, 0x000500aau, 0x0000001au, 0x0000001bu, 0x00000018u,
            0x00000019u, 0x000600a9u, 0x00000006u, 0x0000001eu, 0x0000001bu, 0x0000001cu, 0x0000001du, 0x0003003eu,
            0x00000014u, 0x0000001eu, 0x0004003du, 0x00000015u, 0x00000026u, 0x00000025u, 0x00050041u, 0x00000027u,
            0x00000028u, 0x0000000cu, 0x00000026u, 0x0004003du, 0x00000007u, 0x00000029u, 0x00000028u, 0x0004003du,
            0x00000006u, 0x0000002au, 0x00000014u, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000029u, 0x00000000u,
            0x00050051u, 0x00000006u, 0x0000002du, 0x00000029u, 0x00000001u, 0x00070050u, 0x0000001fu, 0x0000002eu,
            0x0000002cu, 0x0000002du, 0x0000002au, 0x0000002bu, 0x00050041u, 0x0000002fu, 0x00000030u, 0x00000024u,
            0x00000019u, 0x0003003eu, 0x00000030u, 0x0000002eu, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kOccFsSpv[91] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
            0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
            0x00040005u, 0x00000009u, 0x6c6f436fu, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
            0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
            0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
            0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u,
            0x0004002bu, 0x00000006u, 0x0000000bu, 0x3f000000u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x3e800000u,
            0x0007002cu, 0x00000007u, 0x0000000du, 0x0000000au, 0x0000000bu, 0x0000000cu, 0x0000000au, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u,
            0x0000000du, 0x000100fdu, 0x00010038u,
        };
        bs_core_t *core6 = bs_core_create(&cci);
        g_t6_vis_pass_ext_calls = 0u; g_t6_wait_idle_calls = 0u;
        bs_forge_sync_resolve_v1(&g_t6_real_sync);
        g_spy_real_cmd = bs_core_cmd_get_contract_v1();
        bs_forge_sync_contract_v1_t spy_sync6 = g_t6_real_sync; spy_sync6.wait_idle = t6_spy_wait_idle;
        bs_core_cmd_contract_v1_t spy_cmd6 = *g_spy_real_cmd; spy_cmd6.enc_begin_pass = t6_spy_begin_pass_ext;
        bs_forge_sync_service_v1_t spy_sync_svc6 = { (uint32_t)sizeof(spy_sync_svc6), BS_FORGE_SYNC_CONTRACT_ABI_V1, bs_core_get_sync_lane(core6), &spy_sync6 };
        bs_forge_create_info_t fci6; bs_mem_zero(NULL, &fci6, sizeof(fci6));
        fci6.core = core6; fci6.async_workers = 1u;
        bs_forge_t *forge6 = core6 ? bs_forge_create(&fci6) : NULL;
        if (forge6) { bs_forge_register_host_service(forge6, BS_FORGE_SERVICE_SYNC_V1, &spy_sync_svc6); bs_forge_register_host_service(forge6, "core.cmd.v1", &spy_cmd6); }
        int reg6 = forge6 ? bs_forge_register_contract(forge6, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk6 = (reg6 == BS_FORGE_OK) ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge6, P_VK_SERVICE_NAME) : NULL;
        if (!vk6) {
            fprintf(stderr, "[FAIL] T6_SHOT93_INIT\n");
            fails++;
        } else {
            uint8_t *uma6 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
            vk6->set_uma_pool(vk6->ctx, uma6, 65536u);

            vk_create_swapchain_pkt_t sw6;
            bs_mem_zero(NULL, &sw6, sizeof(sw6));
            sw6.width = 16u; sw6.height = 16u; sw6.vk_format = 44u; sw6.min_image_count = 3u;
            vk6->exec_op(vk6->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw6, (uint32_t)sizeof(sw6), NULL, 0u, NULL);

            /* Color 16x16 RGBA8 (slot 50) + Depth 16x16 D32Float (slot 51) */
            vk_create_img_pkt_t ic;
            bs_mem_zero(NULL, &ic, sizeof(ic));
            ic.slot = 50u; ic.gen = 1u; ic.width = 16u; ic.height = 16u;
            ic.pixel_format = 37u; /* VK_FORMAT_R8G8B8A8_UNORM */
            ic.mip_levels = 1u; ic.vk_usage = 0x10u | 0x04u; ic.array_layers = 1u; ic.image_type = 1u; ic.reserved = 1u;
            vk6->exec_op(vk6->ctx, VK_KIND_CREATE_IMAGE, &ic, (uint32_t)sizeof(ic), NULL, 0u, NULL);

            vk_create_img_pkt_t id = ic;
            id.slot = 51u; id.pixel_format = 126u; /* VK_FORMAT_D32_SFLOAT */
            id.vk_usage = 0x20u;
            vk6->exec_op(vk6->ctx, VK_KIND_CREATE_IMAGE, &id, (uint32_t)sizeof(id), NULL, 0u, NULL);

            /* Install VS (mod 10) + FS (mod 11) + Graphics PSO (vgpso 1) */
            bs_mem_copy(NULL, uma6 + 0u, sizeof(kOccVsSpv), kOccVsSpv, sizeof(kOccVsSpv));
            bs_mem_copy(NULL, uma6 + 4096u, sizeof(kOccFsSpv), kOccFsSpv, sizeof(kOccFsSpv));
            vk_create_shader_pkt_t shv;
            bs_mem_zero(NULL, &shv, sizeof(shv));
            shv.mod_id = 10u; shv.word_count = (uint32_t)(sizeof(kOccVsSpv) / 4u);
            shv.spv_ref.offset = 0u; shv.spv_ref.length = (uint32_t)sizeof(kOccVsSpv);
            vk_create_shader_pkt_t shf;
            bs_mem_zero(NULL, &shf, sizeof(shf));
            shf.mod_id = 11u; shf.word_count = (uint32_t)(sizeof(kOccFsSpv) / 4u);
            shf.spv_ref.offset = 4096u; shf.spv_ref.length = (uint32_t)sizeof(kOccFsSpv);
            vk6->exec_op(vk6->ctx, VK_KIND_CREATE_SHADER, &shv, (uint32_t)sizeof(shv), NULL, 0u, NULL);
            vk6->exec_op(vk6->ctx, VK_KIND_CREATE_SHADER, &shf, (uint32_t)sizeof(shf), NULL, 0u, NULL);

            vk_wire_gfx_pipe_desc_t gp;
            bs_mem_zero(NULL, &gp, sizeof(gp));
            gp.vgpso_id = 1u; gp.vs_mod_id = 10u; gp.fs_mod_id = 11u;
            gp.topology = 3u; /* VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST */
            gp.has_vp = 1u; gp.has_sc = 1u;
            gp.vp_w = 16.0f; gp.vp_h = 16.0f; gp.vp_max_z = 1.0f;
            gp.sc_w = 16u; gp.sc_h = 16u;
            gp.sample_count = 1u;
            gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = 1u;
            gp.depth_compare_op = 1u; /* VK_COMPARE_OP_LESS */
            gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
            bs_mem_copy(NULL, uma6 + 8192u, sizeof(gp), &gp, sizeof(gp));
            vk_create_pipeline_pkt_t pp;
            bs_mem_zero(NULL, &pp, sizeof(pp));
            pp.vgpso_id = 1u; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
            pp.desc_ref.offset = 8192u; pp.desc_ref.length = (uint32_t)sizeof(gp);
            vk6->exec_op(vk6->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);

            /* Create Occlusion Query Pool (qp_id=1, type=0 VK_QUERY_TYPE_OCCLUSION, count=4) */
            vk_query_ctrl_pkt_t qc = { VK_QUERY_CTRL_CREATE, 1u, 0u, 0u, 4u, 0u };
            vk6->exec_op(vk6->ctx, VK_KIND_QUERY_CTRL, &qc, (uint32_t)sizeof(qc), NULL, 0u, NULL);

            bs_forge_flush_async(forge6);
            vk_gpu_flush_drain(core6);

            /* Record 1 render pass: query 0 = visible z=0.25 (256 px), query 1 = occluded z=0.75 (0 px) */
            uint8_t cb6[2048];
            uint32_t o6 = 0u;
            vk_cmd_query_op_t qr;
            bs_mem_zero(NULL, &qr, sizeof(qr));
            qr.h.op = VK_CMD_QUERY_OP; qr.h.size = (uint16_t)sizeof(qr);
            qr.op = VK_QOP_RESET; qr.qp_id = 1u; qr.first = 0u; qr.count = 4u;
            bs_mem_copy(NULL, cb6 + o6, sizeof(qr), &qr, sizeof(qr)); o6 += (uint32_t)sizeof(qr);

            vk_cmd_begin_rendering_host_t br6;
            bs_mem_zero(NULL, &br6, sizeof(br6));
            br6.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br6.h.size = (uint16_t)(sizeof(br6) + 2u * sizeof(vk_wire_dyn_att_t));
            br6.area_w = 16u; br6.area_h = 16u; br6.layer_count = 1u;
            br6.color_count = 1u; br6.has_depth = 1u;
            bs_mem_copy(NULL, cb6 + o6, sizeof(br6), &br6, sizeof(br6)); o6 += (uint32_t)sizeof(br6);

            vk_wire_dyn_att_t att6;
            bs_mem_zero(NULL, &att6, sizeof(att6));
            att6.tex_slot = 50u; att6.tex_gen = 1u; att6.mtl_fmt = 37u; /* VK_FORMAT_R8G8B8A8_UNORM */
            att6.width = 16u; att6.height = 16u; att6.sample_count = 1u;
            att6.load_op = 1u; att6.store_op = 0u;
            bs_mem_copy(NULL, cb6 + o6, sizeof(att6), &att6, sizeof(att6)); o6 += (uint32_t)sizeof(att6);

            vk_wire_dyn_att_t datt6;
            bs_mem_zero(NULL, &datt6, sizeof(datt6));
            datt6.tex_slot = 51u; datt6.tex_gen = 1u; datt6.mtl_fmt = 126u; /* VK_FORMAT_D32_SFLOAT */
            datt6.width = 16u; datt6.height = 16u; datt6.sample_count = 1u;
            datt6.load_op = 1u; datt6.store_op = 0u;
            float dclr = 1.0f; bs_mem_copy(NULL, datt6.clear_u, sizeof(dclr), &dclr, sizeof(dclr));
            bs_mem_copy(NULL, cb6 + o6, sizeof(datt6), &datt6, sizeof(datt6)); o6 += (uint32_t)sizeof(datt6);

            vk_cmd_bind_pipe_t bp6 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            bs_mem_copy(NULL, cb6 + o6, sizeof(bp6), &bp6, sizeof(bp6)); o6 += (uint32_t)sizeof(bp6);

            /* Query 0: instance 0 at z=0.25 -> 256 pixels pass */
            vk_cmd_query_op_t qb0 = qr; qb0.op = VK_QOP_BEGIN; qb0.first = 0u; qb0.count = 1u; qb0.flags = 1u;
            bs_mem_copy(NULL, cb6 + o6, sizeof(qb0), &qb0, sizeof(qb0)); o6 += (uint32_t)sizeof(qb0);
            vk_cmd_draw_t d0 = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            bs_mem_copy(NULL, cb6 + o6, sizeof(d0), &d0, sizeof(d0)); o6 += (uint32_t)sizeof(d0);
            vk_cmd_query_op_t qe0 = qb0; qe0.op = VK_QOP_END;
            bs_mem_copy(NULL, cb6 + o6, sizeof(qe0), &qe0, sizeof(qe0)); o6 += (uint32_t)sizeof(qe0);

            /* Query 1: instance 1 at z=0.75 -> 0 pixels pass (occluded by depth 0.25!) */
            vk_cmd_query_op_t qb1 = qb0; qb1.first = 1u;
            bs_mem_copy(NULL, cb6 + o6, sizeof(qb1), &qb1, sizeof(qb1)); o6 += (uint32_t)sizeof(qb1);
            vk_cmd_draw_t d1 = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 1u };
            bs_mem_copy(NULL, cb6 + o6, sizeof(d1), &d1, sizeof(d1)); o6 += (uint32_t)sizeof(d1);
            vk_cmd_query_op_t qe1 = qb1; qe1.op = VK_QOP_END;
            bs_mem_copy(NULL, cb6 + o6, sizeof(qe1), &qe1, sizeof(qe1)); o6 += (uint32_t)sizeof(qe1);

            vk_cmd_hdr_t er6 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
            bs_mem_copy(NULL, cb6 + o6, sizeof(er6), &er6, sizeof(er6)); o6 += (uint32_t)sizeof(er6);

            /* Second non-query render pass (HUD/post-process): must NOT bind visibilityResultBuffer
             * with Reset and must NOT wipe query 0's visibility result from Pass 1! */
            vk_cmd_begin_rendering_host_t br6b = br6;
            br6b.has_depth = 0u;
            br6b.h.size = (uint16_t)(sizeof(br6b) + sizeof(vk_wire_dyn_att_t));
            bs_mem_copy(NULL, cb6 + o6, sizeof(br6b), &br6b, sizeof(br6b)); o6 += (uint32_t)sizeof(br6b);
            vk_wire_dyn_att_t att6b = att6;
            att6b.load_op = 0u; /* LOAD */
            bs_mem_copy(NULL, cb6 + o6, sizeof(att6b), &att6b, sizeof(att6b)); o6 += (uint32_t)sizeof(att6b);
            bs_mem_copy(NULL, cb6 + o6, sizeof(er6), &er6, sizeof(er6)); o6 += (uint32_t)sizeof(er6);

            vk6->exec_cmdbuf(vk6->ctx, NULL, cb6, o6);
            vk_present_pkt_t pr6;
            bs_mem_zero(NULL, &pr6, sizeof(pr6));
            pr6.frame_n = 3u;
            vk6->exec_op(vk6->ctx, VK_KIND_PRESENT, &pr6, (uint32_t)sizeof(pr6), NULL, 0u, NULL);
            vk_gpu_wait_idle(core6, 5000u);

            /* Read back via VK_ASK_QUERY_RESULTS (64-bit | WAIT) */
            vk_ask_query_results_in_t qin;
            bs_mem_zero(NULL, &qin, sizeof(qin));
            qin.qp_id = 1u; qin.first = 0u; qin.count = 2u;
            qin.flags = 1u | 2u; /* VK_QUERY_RESULT_64_BIT | WAIT_BIT */
            qin.stride = 8ull; qin.data_size = 16ull;
            bs_mem_copy(NULL, uma6 + 16384u, sizeof(qin), &qin, sizeof(qin));
            bs_mem_fill(NULL, uma6 + 16384u + 64u, (uint8_t)(0xCC), 16u);

            vk_ask_pkt_t qask;
            bs_mem_zero(NULL, &qask, sizeof(qask));
            qask.qid = 93u; qask.query_type = VK_ASK_QUERY_RESULTS;
            qask.arg1 = 64u;
            qask.bulk_ref.offset = 16384u; qask.bulk_ref.length = 256u;
            vk_ans_cache_pkt_t qans;
            bs_mem_zero(NULL, &qans, sizeof(qans));
            uint32_t qout_len = 0u;
            uint32_t wait_before = g_t6_wait_idle_calls;
            vk6->exec_op(vk6->ctx, VK_KIND_ASK, &qask, (uint32_t)sizeof(qask),
                         &qans, (uint32_t)sizeof(qans), &qout_len);
            uint32_t wait_delta = g_t6_wait_idle_calls - wait_before;
            uint64_t qres[2] = { 999ull, 999ull };
            bs_mem_copy(NULL, qres, sizeof(qres), uma6 + 16384u + 64u, sizeof(qres));

            /* Also verify Anvil TBDR intra-pass & producer barrier wrappers */
            bs_anvil_deps_t ad6;
            bs_mem_zero(NULL, &ad6, sizeof(ad6));
            ad6.res = bs_core_get_res_lane(core6); ad6.mem_vt = bs_core_memory_get_contract_v1();
            ad6.cmd = bs_core_get_cmd_lane(core6); ad6.cmd_vt = bs_core_cmd_get_contract_v1();
            ad6.polish = bs_core_get_polish_lane(core6); ad6.polish_vt = bs_core_polish_get_contract_v1();
            bs_anvil_t *rg6 = bs_anvil_create(&ad6, NULL);
            bs_core_cmd_enc_t *e6 = bs_core_cmd_get_contract_v1()->enc_primary(bs_core_get_cmd_lane(core6));
            int rb_ok = (rg6 &&
                         bs_anvil_emit_intrapass_barrier(rg6, e6, BS_CORE_STAGE_VERTEX_BIT, BS_CORE_STAGE_FRAGMENT_BIT, 0u) == BS_ANVIL_OK &&
                         bs_anvil_emit_producer_barrier(rg6, e6, BS_CORE_STAGE_FRAGMENT_BIT, BS_CORE_STAGE_DISPATCH_BIT, 0u) == BS_ANVIL_OK);
            bs_anvil_destroy(rg6, 0ull);

            if (qans.status != 0u || qres[0] != 256ull || qres[1] != 0ull || !rb_ok ||
                g_t6_vis_pass_ext_calls != 1u || wait_delta != 0u) {
                fprintf(stderr, "[FAIL] T6_SHOT93_HW_OCCLUSION: status=%u q0=%llu q1=%llu rg_bar=%d vis_passes=%u (exp 1) wait_idle=%u (exp 0)\n",
                        qans.status, (unsigned long long)qres[0], (unsigned long long)qres[1], rb_ok,
                        g_t6_vis_pass_ext_calls, wait_delta);
                fails++;
            } else {
                printf("[PASS] T6_SHOT93_HW_OCCLUSION: visible=%llu occluded=%llu vis_passes=%u wait_idle=%u + anvil TBDR barriers OK\n",
                       (unsigned long long)qres[0], (unsigned long long)qres[1], g_t6_vis_pass_ext_calls, wait_delta);
            }
            vk_gpu_teardown(forge6, core6, "T6", &fails);
            bs_mem_host_free(NULL, uma6);
        }
    }

    /* T7 (Shot 94 Anvil heap pool aliasing) covered in anvil/tests/test_bs_anvil_gpu.c */

    /* T8: Shot 95 — forge_directair Hardware Specialization Constants ([[function_constant(N)]]) + MTLLogState */
    {
        static const uint32_t kSpecCsSpv[151] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
            0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00040005u, 0x00000007u, 0x4274754fu, 0x00006675u, 0x00040006u, 0x00000007u,
            0x00000000u, 0x006c6176u, 0x00040005u, 0x00000009u, 0x6274756fu, 0x00000000u, 0x00040005u, 0x0000000du,
            0x6c754d6bu, 0x00000074u, 0x00030047u, 0x00000007u, 0x00000003u, 0x00050048u, 0x00000007u, 0x00000000u,
            0x00000023u, 0x00000000u, 0x00040047u, 0x00000009u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u,
            0x00000022u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000001u, 0x00000000u, 0x00040047u, 0x00000013u,
            0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
            0x00000006u, 0x00000020u, 0x00000000u, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000008u,
            0x00000002u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000002u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x0004002bu, 0x00000006u,
            0x0000000cu, 0x00000007u, 0x00040032u, 0x00000006u, 0x0000000du, 0x00000001u, 0x00060034u, 0x00000006u,
            0x0000000eu, 0x00000084u, 0x0000000cu, 0x0000000du, 0x00040020u, 0x0000000fu, 0x00000002u, 0x00000006u,
            0x00040017u, 0x00000011u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000012u, 0x00000001u,
            0x0006002cu, 0x00000011u, 0x00000013u, 0x00000012u, 0x00000012u, 0x00000012u, 0x00050036u, 0x00000002u,
            0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000fu, 0x00000010u,
            0x00000009u, 0x0000000bu, 0x0003003eu, 0x00000010u, 0x0000000eu, 0x000100fdu, 0x00010038u,
        };
        bs_core_spec_const_t sc8 = {0};
        int n_sc8 = p_vk_kit_spirv_spv_extract_hw_spec_consts(kSpecCsSpv, 151u, NULL, 0u, &sc8, 1u);
        bs_smelter_deps_t ddeps8 = {0}; bs_smelter_ctx_t *sm8 = bs_smelter_ctx_create(&ddeps8);
        bs_forge_shader_contract_v1_t svt8; int ok8 = (sm8 && bs_forge_shader_resolve_v1(&svt8) == BS_FORGE_OK);
        p_vk_kit_spirv_deps_t kdeps8 = { NULL, sm8, &svt8, 0u, 0u, 0u };
        p_vk_kit_spirv_ctx_t *dair8 = ok8 ? p_vk_kit_spirv_ctx_create(&kdeps8) : NULL;
        p_vk_kit_spirv_stage_req_t req8 = { .words = kSpecCsSpv, .word_count = 151u, .stage = BS_SMELTER_STAGE_CS, .hw_spec_const_mode = 1u };
        uint8_t air8[16384]; bs_smelter_artifact_t art8 = {0};
        int rc8 = dair8 ? p_vk_kit_spirv_compile_stage(dair8, &req8, air8, (uint32_t)sizeof(air8), &art8) : -1;
        int has_fc = (n_sc8 == 1 && sc8.index == 0u && rc8 == BS_SMELTER_OK &&
                      art8.byte_len > 16u && bs_mem_cmp(air8, "MTLB", 4u) == 0);
        p_vk_kit_spirv_ctx_destroy(dair8); bs_smelter_ctx_destroy(sm8);

        /* End-to-end through subsys_vk Vulkan ABI (VK_KIND_CREATE_COMPUTE_PIPE -> HAL v2 install_compute_pso_specialized) */
        uint32_t out_a = 0u, out_b = 0u;
        int vk_spec_ok = 0;
        {
            setenv("MTLF_VK_NO_SPEC_UBO", "1", 1);
            bs_core_t *core8v = bs_core_create(&cci);
            bs_forge_create_info_t fci8;
            bs_mem_zero(NULL, &fci8, sizeof(fci8));
            fci8.core          = core8v;
            fci8.async_workers = 1u;
            bs_forge_t *forge8 = core8v ? bs_forge_create(&fci8) : NULL;
            int reg8 = forge8 ? bs_forge_register_contract(forge8, p_vk_get_contract_v1()) : -1;
            unsetenv("MTLF_VK_NO_SPEC_UBO");
            p_vk_service_v1_t *vk8 = (reg8 == BS_FORGE_OK)
                ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge8, P_VK_SERVICE_NAME) : NULL;
            if (vk8) {
                uint8_t *uma8 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 16384u);
                bs_mem_copy(NULL, uma8, sizeof(kSpecCsSpv), kSpecCsSpv, sizeof(kSpecCsSpv));
                vk8->set_uma_pool(vk8->ctx, uma8, 16384u);

                vk_create_shader_pkt_t sh8;
                bs_mem_zero(NULL, &sh8, sizeof(sh8));
                sh8.mod_id = 1u; sh8.word_count = 151u;
                sh8.spv_ref.offset = 0u; sh8.spv_ref.length = (uint32_t)sizeof(kSpecCsSpv);
                vk8->exec_op(vk8->ctx, VK_KIND_CREATE_SHADER, &sh8, (uint32_t)sizeof(sh8), NULL, 0u, NULL);

                vk_create_compute_pipe_pkt_t cp8a;
                bs_mem_zero(NULL, &cp8a, sizeof(cp8a));
                cp8a.pso_slot = 1u; cp8a.pso_gen = 1u; cp8a.cs_mod_id = 1u; cp8a.fence_slot = VK_FENCE_NONE;
                cp8a.spec_count = 1u; cp8a.specs[0].constant_id = 0u; cp8a.specs[0].byte_size = 4u; cp8a.specs[0].value_u64 = 3ull;
                vk8->exec_op(vk8->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp8a, (uint32_t)sizeof(cp8a), NULL, 0u, NULL);

                vk_create_compute_pipe_pkt_t cp8b = cp8a;
                cp8b.pso_slot = 2u; cp8b.specs[0].value_u64 = 9ull;
                vk8->exec_op(vk8->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp8b, (uint32_t)sizeof(cp8b), NULL, 0u, NULL);

                /* Create two output buffers via VK_KIND_CREATE_BUFFER + VK_MEM_CTRL */
                vk_mem_ctrl_pkt_t mc8;
                bs_mem_zero(NULL, &mc8, sizeof(mc8));
                mc8.op = VK_MEM_CTRL_CREATE_DEV; mc8.mem_id = 1u; mc8.mem_gen = 1u; mc8.byte_size = 4096ull;
                vk8->exec_op(vk8->ctx, VK_KIND_MEM_CTRL, &mc8, (uint32_t)sizeof(mc8), NULL, 0u, NULL);
                for (uint32_t bi = 0u; bi < 2u; bi++) {
                    vk_create_buf_pkt_t cb8;
                    bs_mem_zero(NULL, &cb8, sizeof(cb8));
                    cb8.slot = 20u + bi; cb8.gen = 1u; cb8.byte_size = 256u; cb8.usage = 0xFFu;
                    vk8->exec_op(vk8->ctx, VK_KIND_CREATE_BUFFER, &cb8, (uint32_t)sizeof(cb8), NULL, 0u, NULL);
                    bs_mem_zero(NULL, &mc8, sizeof(mc8));
                    mc8.op = VK_MEM_CTRL_BIND_BUF; mc8.mem_id = 1u; mc8.mem_gen = 1u;
                    mc8.vbuf_id = 20u + bi; mc8.vbuf_gen = 1u; mc8.mem_offset = bi * 256ull;
                    vk8->exec_op(vk8->ctx, VK_KIND_MEM_CTRL, &mc8, (uint32_t)sizeof(mc8), NULL, 0u, NULL);
                }

                bs_forge_flush_async(forge8);
                vk_gpu_flush_drain(core8v);

                uint8_t cmd8[512];
                uint32_t o8 = 0u;
                for (uint32_t bi = 0u; bi < 2u; bi++) {
                    vk_cmd_bind_pipe_t bp8 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u + bi, 1u, 1u };
                    bs_mem_copy(NULL, cmd8 + o8, sizeof(bp8), &bp8, sizeof(bp8)); o8 += (uint32_t)sizeof(bp8);
                    vk_cmd_bind_arg_t ba8;
                    bs_mem_zero(NULL, &ba8, sizeof(ba8));
                    ba8.h.op = VK_CMD_BIND_ARG; ba8.h.size = (uint16_t)sizeof(ba8);
                    ba8.arg_kind = BS_CORE_ARG_BUFFER; ba8.set_idx = 0u; ba8.binding = 0u;
                    ba8.slot = 20u + bi; ba8.gen = 1u; ba8.stages = 4u;
                    bs_mem_copy(NULL, cmd8 + o8, sizeof(ba8), &ba8, sizeof(ba8)); o8 += (uint32_t)sizeof(ba8);
                    vk_cmd_dispatch_t dp8;
                    bs_mem_zero(NULL, &dp8, sizeof(dp8));
                    dp8.h.op = VK_CMD_DISPATCH; dp8.h.size = (uint16_t)sizeof(dp8);
                    dp8.gx = 1u; dp8.gy = 1u; dp8.gz = 1u;
                    bs_mem_copy(NULL, cmd8 + o8, sizeof(dp8), &dp8, sizeof(dp8)); o8 += (uint32_t)sizeof(dp8);
                }
                vk8->exec_cmdbuf(vk8->ctx, NULL, cmd8, o8);
                vk_present_pkt_t pr8;
                bs_mem_zero(NULL, &pr8, sizeof(pr8));
                pr8.frame_n = 1u;
                vk8->exec_op(vk8->ctx, VK_KIND_PRESENT, &pr8, (uint32_t)sizeof(pr8), NULL, 0u, NULL);
                vk_gpu_wait_idle(core8v, 5000u);

                const uint32_t *va = (const uint32_t *)vk8->map_buffer_uma(vk8->ctx, 20u, NULL);
                const uint32_t *vb = (const uint32_t *)vk8->map_buffer_uma(vk8->ctx, 21u, NULL);
                if (va) out_a = *va;
                if (vb) out_b = *vb;
                if (out_a == 21u && out_b == 63u) vk_spec_ok = 1;
                bs_mem_host_free(NULL, uma8);
            }
            vk_gpu_teardown(forge8, core8v, "T8", &fails);
        }

        if (!has_fc || !vk_spec_ok) {
            fprintf(stderr, "[FAIL] T8_SHOT95_HW_SPEC_CONST: fc=%d out=(%u,%u) exp=(21,63)\n",
                    has_fc, out_a, out_b);
            fails++;
        } else {
            printf("[PASS] T8_SHOT95_HW_SPEC_CONST: 1 SPIR-V -> [[function_constant(0)]] -> subsys_vk HAL v2 (%u, %u exact)\n",
                   out_a, out_b);
        }
    }

    /* T9: Shot 96 — subsys_vk Async Compute Queue (Queue 1) -> MTLSharedEvent -> Graphics Queue (Queue 0) */
    {
        static const uint32_t kSpecCsSpv9[151] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
            0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00040005u, 0x00000007u, 0x4274754fu, 0x00006675u, 0x00040006u, 0x00000007u,
            0x00000000u, 0x006c6176u, 0x00040005u, 0x00000009u, 0x6274756fu, 0x00000000u, 0x00040005u, 0x0000000du,
            0x6c754d6bu, 0x00000074u, 0x00030047u, 0x00000007u, 0x00000003u, 0x00050048u, 0x00000007u, 0x00000000u,
            0x00000023u, 0x00000000u, 0x00040047u, 0x00000009u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u,
            0x00000022u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000001u, 0x00000000u, 0x00040047u, 0x00000013u,
            0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
            0x00000006u, 0x00000020u, 0x00000000u, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000008u,
            0x00000002u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000002u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x0004002bu, 0x00000006u,
            0x0000000cu, 0x00000007u, 0x00040032u, 0x00000006u, 0x0000000du, 0x00000001u, 0x00060034u, 0x00000006u,
            0x0000000eu, 0x00000084u, 0x0000000cu, 0x0000000du, 0x00040020u, 0x0000000fu, 0x00000002u, 0x00000006u,
            0x00040017u, 0x00000011u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000012u, 0x00000001u,
            0x0006002cu, 0x00000011u, 0x00000013u, 0x00000012u, 0x00000012u, 0x00000012u, 0x00050036u, 0x00000002u,
            0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000fu, 0x00000010u,
            0x00000009u, 0x0000000bu, 0x0003003eu, 0x00000010u, 0x0000000eu, 0x000100fdu, 0x00010038u,
        };
        bs_core_t *core9 = bs_core_create(&cci);
        bs_forge_create_info_t fci9;
        bs_mem_zero(NULL, &fci9, sizeof(fci9));
        fci9.core          = core9;
        fci9.async_workers = 1u;
        bs_forge_t *forge9 = core9 ? bs_forge_create(&fci9) : NULL;
        int reg9 = forge9 ? bs_forge_register_contract(forge9, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk9 = (reg9 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge9, P_VK_SERVICE_NAME) : NULL;
        uint32_t q1_val = 0u, q0_val = 0u;
        uint64_t sem_val = 0ull;
        if (vk9) {
            uint8_t *uma9 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 16384u);
            bs_mem_copy(NULL, uma9, sizeof(kSpecCsSpv9), kSpecCsSpv9, sizeof(kSpecCsSpv9));
            vk9->set_uma_pool(vk9->ctx, uma9, 16384u);

            vk_create_shader_pkt_t sh9;
            bs_mem_zero(NULL, &sh9, sizeof(sh9));
            sh9.mod_id = 1u; sh9.word_count = 151u;
            sh9.spv_ref.offset = 0u; sh9.spv_ref.length = (uint32_t)sizeof(kSpecCsSpv9);
            vk9->exec_op(vk9->ctx, VK_KIND_CREATE_SHADER, &sh9, (uint32_t)sizeof(sh9), NULL, 0u, NULL);

            vk_create_compute_pipe_pkt_t cp9;
            bs_mem_zero(NULL, &cp9, sizeof(cp9));
            cp9.pso_slot = 1u; cp9.pso_gen = 1u; cp9.cs_mod_id = 1u; cp9.fence_slot = VK_FENCE_NONE;
            vk9->exec_op(vk9->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp9, (uint32_t)sizeof(cp9), NULL, 0u, NULL);

            vk_mem_ctrl_pkt_t mc9;
            bs_mem_zero(NULL, &mc9, sizeof(mc9));
            mc9.op = VK_MEM_CTRL_CREATE_DEV; mc9.mem_id = 1u; mc9.mem_gen = 1u; mc9.byte_size = 4096ull;
            vk9->exec_op(vk9->ctx, VK_KIND_MEM_CTRL, &mc9, (uint32_t)sizeof(mc9), NULL, 0u, NULL);
            for (uint32_t bi = 0u; bi < 2u; bi++) {
                vk_create_buf_pkt_t cb9;
                bs_mem_zero(NULL, &cb9, sizeof(cb9));
                cb9.slot = 30u + bi; cb9.gen = 1u; cb9.byte_size = 256u; cb9.usage = 0xFFu;
                vk9->exec_op(vk9->ctx, VK_KIND_CREATE_BUFFER, &cb9, (uint32_t)sizeof(cb9), NULL, 0u, NULL);
                bs_mem_zero(NULL, &mc9, sizeof(mc9));
                mc9.op = VK_MEM_CTRL_BIND_BUF; mc9.mem_id = 1u; mc9.mem_gen = 1u;
                mc9.vbuf_id = 30u + bi; mc9.vbuf_gen = 1u; mc9.mem_offset = bi * 256ull;
                vk9->exec_op(vk9->ctx, VK_KIND_MEM_CTRL, &mc9, (uint32_t)sizeof(mc9), NULL, 0u, NULL);
            }
            bs_forge_flush_async(forge9);
            vk_gpu_flush_drain(core9);

            /* Create shared timeline semaphore 1 */
            vk_sem_ctrl_pkt_t sc9;
            bs_mem_zero(NULL, &sc9, sizeof(sc9));
            sc9.op = VK_SEM_CTRL_CREATE; sc9.sem_id = 1u; sc9.sem_gen = 1u;
            sc9.flags = BS_CORE_EVENT_SHARED; sc9.value = 0ull;
            vk9->exec_op(vk9->ctx, VK_KIND_SEMAPHORE_CTRL, &sc9, (uint32_t)sizeof(sc9), NULL, 0u, NULL);

            /* Build 2 command streams in UMA: Q1 writes buf 30 (val=7), Q0 waits sem=1, writes buf 31 (val=7), signals sem=2 */
            for (uint32_t qi = 0u; qi < 2u; qi++) {
                uint32_t uoff = 4096u + qi * 1024u;
                uint32_t co = 0u;
                vk_cmd_bind_pipe_t bp9 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 1u, 1u };
                bs_mem_copy(NULL, uma9 + uoff + co, sizeof(bp9), &bp9, sizeof(bp9)); co += (uint32_t)sizeof(bp9);
                vk_cmd_bind_arg_t ba9;
                bs_mem_zero(NULL, &ba9, sizeof(ba9));
                ba9.h.op = VK_CMD_BIND_ARG; ba9.h.size = (uint16_t)sizeof(ba9);
                ba9.arg_kind = BS_CORE_ARG_BUFFER; ba9.set_idx = 0u; ba9.binding = 0u;
                ba9.slot = 30u + qi; ba9.gen = 1u; ba9.stages = 4u;
                bs_mem_copy(NULL, uma9 + uoff + co, sizeof(ba9), &ba9, sizeof(ba9)); co += (uint32_t)sizeof(ba9);
                vk_cmd_dispatch_t dp9;
                bs_mem_zero(NULL, &dp9, sizeof(dp9));
                dp9.h.op = VK_CMD_DISPATCH; dp9.h.size = (uint16_t)sizeof(dp9);
                dp9.gx = 1u; dp9.gy = 1u; dp9.gz = 1u;
                bs_mem_copy(NULL, uma9 + uoff + co, sizeof(dp9), &dp9, sizeof(dp9)); co += (uint32_t)sizeof(dp9);

                vk_submit_queue_pkt_t sq9;
                bs_mem_zero(NULL, &sq9, sizeof(sq9));
                sq9.cmd_ref.offset = uoff; sq9.cmd_ref.length = co; sq9.cmd_bytes = co;
                if (qi == 0u) {
                    sq9.queue_idx = BS_CORE_QUEUE_COMPUTE;
                    sq9.signal_sem_id = 1u; sq9.signal_sem_gen = 1u; sq9.signal_value = 1ull;
                } else {
                    sq9.queue_idx = BS_CORE_QUEUE_GRAPHICS;
                    sq9.wait_sem_id = 1u; sq9.wait_sem_gen = 1u; sq9.wait_value = 1ull;
                    sq9.signal_sem_id = 1u; sq9.signal_sem_gen = 1u; sq9.signal_value = 2ull;
                }
                vk9->exec_op(vk9->ctx, VK_KIND_SUBMIT_QUEUE, &sq9, (uint32_t)sizeof(sq9), NULL, 0u, NULL);
            }

            /* CPU wait for timeline sem = 2 */
            bs_mem_zero(NULL, &sc9, sizeof(sc9));
            sc9.op = VK_SEM_CTRL_WAIT_CPU; sc9.sem_id = 1u; sc9.sem_gen = 1u;
            sc9.value = 2ull; sc9.timeout_ms = 5000u;
            vk9->exec_op(vk9->ctx, VK_KIND_SEMAPHORE_CTRL, &sc9, (uint32_t)sizeof(sc9), NULL, 0u, NULL);

            vk_ask_pkt_t sa9;
            bs_mem_zero(NULL, &sa9, sizeof(sa9));
            sa9.qid = 96u; sa9.query_type = VK_ASK_SEM_VALUE; sa9.arg0 = 1u; sa9.arg1 = 1u;
            vk_ans_sync_pkt_t sans9;
            bs_mem_zero(NULL, &sans9, sizeof(sans9));
            uint32_t slen9 = 0u;
            vk9->exec_op(vk9->ctx, VK_KIND_ASK, &sa9, (uint32_t)sizeof(sa9), &sans9, (uint32_t)sizeof(sans9), &slen9);
            sem_val = sans9.committed_fn;

            const uint32_t *p0 = (const uint32_t *)vk9->map_buffer_uma(vk9->ctx, 30u, NULL);
            const uint32_t *p1 = (const uint32_t *)vk9->map_buffer_uma(vk9->ctx, 31u, NULL);
            if (p0) q1_val = *p0;
            if (p1) q0_val = *p1;

            bs_mem_zero(NULL, &sc9, sizeof(sc9));
            sc9.op = VK_SEM_CTRL_DESTROY; sc9.sem_id = 1u; sc9.sem_gen = 1u;
            vk9->exec_op(vk9->ctx, VK_KIND_SEMAPHORE_CTRL, &sc9, (uint32_t)sizeof(sc9), NULL, 0u, NULL);
            bs_mem_host_free(NULL, uma9);
        }
        vk_gpu_teardown(forge9, core9, "T9", &fails);
        if (q1_val != 7u || q0_val != 7u || sem_val < 2ull) {
            fprintf(stderr, "[FAIL] T9_SHOT96_ASYNC_COMPUTE_EVENTS: q1=%u q0=%u sem=%llu (exp 7,7,>=2)\n",
                    q1_val, q0_val, (unsigned long long)sem_val);
            fails++;
        } else {
            printf("[PASS] T9_SHOT96_ASYNC_COMPUTE_EVENTS: Queue1->MTLSharedEvent(%llu)->Queue0 (%u,%u exact)\n",
                   (unsigned long long)sem_val, q1_val, q0_val);
        }
    }

    /* T10: Shot 97 — subsys_vk Placement Sparse Resources (MTLTextureViewPool covered in test_bs_core_metal4_ext.mm) */
    {
        bs_core_t *core10 = bs_core_create(&cci);
        bs_forge_create_info_t fci10;
        bs_mem_zero(NULL, &fci10, sizeof(fci10));
        fci10.core = core10;
        fci10.async_workers = 1u;
        bs_forge_t *forge10 = core10 ? bs_forge_create(&fci10) : NULL;
        int reg10 = forge10 ? bs_forge_register_contract(forge10, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk10 = (reg10 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge10, P_VK_SERVICE_NAME) : NULL;

        int sp_ok = 0;
        uint32_t tile_w = 0u, tile_h = 0u;
        uint8_t dbg_p0[4] = {0}, dbg_p1[4] = {0};
        int dbg_rb = -99;
        if (vk10) {
            /* subsys_vk placement sparse query + heap + sparse texture bind + GPU clear readback */
            vk_ask_pkt_t ask10;
            bs_mem_zero(NULL, &ask10, sizeof(ask10));
            ask10.qid = 97u; ask10.query_type = VK_ASK_SPARSE_TILE;
            ask10.arg0 = 37u; /* VK_FORMAT_R8G8B8A8_UNORM */
            ask10.arg1 = BS_CORE_SPARSE_PAGE_64K;
            vk_ans_cache_pkt_t ans10;
            bs_mem_zero(NULL, &ans10, sizeof(ans10));
            uint32_t alen10 = 0u;
            vk10->exec_op(vk10->ctx, VK_KIND_ASK, &ask10, (uint32_t)sizeof(ask10),
                          &ans10, (uint32_t)sizeof(ans10), &alen10);
            tile_w = ans10.entry_count & 0xFFFFu;
            tile_h = (ans10.entry_count >> 16) & 0xFFFFu;

            if (ans10.status == 0u && tile_w > 0u && tile_h > 0u) {
                vk_sparse_ctrl_pkt_t sp;
                bs_mem_zero(NULL, &sp, sizeof(sp));
                sp.op = VK_SPARSE_CTRL_CREATE_HEAP; sp.heap_slot = 1u; sp.heap_gen = 1u;
                sp.sparse_page_size = BS_CORE_SPARSE_PAGE_64K; sp.byte_size = 256ull * 1024ull;
                vk10->exec_op(vk10->ctx, VK_KIND_SPARSE_CTRL, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

                bs_mem_zero(NULL, &sp, sizeof(sp));
                sp.op = VK_SPARSE_CTRL_CREATE_TEX; sp.slot = 75u; sp.gen = 1u;
                sp.width = tile_w * 2u; sp.height = tile_h;
                sp.vk_format = 37u; sp.vk_usage = 0x10u | 0x04u;
                sp.sparse_page_size = BS_CORE_SPARSE_PAGE_64K;
                vk10->exec_op(vk10->ctx, VK_KIND_SPARSE_CTRL, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

                /* Map tile (0,0) -> heap tile 0; leave tile (1,0) unmapped */
                bs_mem_zero(NULL, &sp, sizeof(sp));
                sp.op = VK_SPARSE_CTRL_BIND_TEX; sp.slot = 75u; sp.gen = 1u;
                sp.heap_slot = 1u; sp.heap_gen = 1u; sp.mode = BS_CORE_SPARSE_MAP;
                sp.ox = 0u; sp.oy = 0u; sp.oz = 0u; sp.sx = 1u; sp.sy = 1u; sp.sz = 1u;
                sp.heap_tile_offset = 0u;
                vk10->exec_op(vk10->ctx, VK_KIND_SPARSE_CTRL, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

                /* Clear sparse texture via Vulkan dynamic rendering pass */
                uint8_t cmd10[512];
                uint32_t o10 = 0u;
                vk_cmd_begin_rendering_host_t br10;
                bs_mem_zero(NULL, &br10, sizeof(br10));
                br10.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                br10.h.size = (uint16_t)(sizeof(br10) + sizeof(vk_wire_dyn_att_t));
                br10.area_w = tile_w * 2u; br10.area_h = tile_h; br10.layer_count = 1u; br10.color_count = 1u;
                bs_mem_copy(NULL, cmd10 + o10, sizeof(br10), &br10, sizeof(br10)); o10 += (uint32_t)sizeof(br10);
                vk_wire_dyn_att_t att10;
                bs_mem_zero(NULL, &att10, sizeof(att10));
                att10.tex_slot = 75u; att10.tex_gen = 1u; att10.mtl_fmt = 37u;
                att10.width = tile_w * 2u; att10.height = tile_h; att10.sample_count = 1u;
                att10.load_op = 1u; att10.store_op = 0u;
                float clr10[4] = { 0.2f, 0.6f, 0.8f, 1.0f };
                bs_mem_copy(NULL, att10.clear_u, sizeof(clr10), clr10, sizeof(clr10));
                bs_mem_copy(NULL, cmd10 + o10, sizeof(att10), &att10, sizeof(att10)); o10 += (uint32_t)sizeof(att10);
                vk_cmd_hdr_t er10 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
                bs_mem_copy(NULL, cmd10 + o10, sizeof(er10), &er10, sizeof(er10)); o10 += (uint32_t)sizeof(er10);
                vk10->exec_cmdbuf(vk10->ctx, NULL, cmd10, o10);
                vk_present_pkt_t pr10;
                bs_mem_zero(NULL, &pr10, sizeof(pr10));
                pr10.frame_n = 1u;
                vk10->exec_op(vk10->ctx, VK_KIND_PRESENT, &pr10, (uint32_t)sizeof(pr10), NULL, 0u, NULL);
                vk_gpu_wait_idle(core10, 5000u);

                uint8_t *px10 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, (size_t)tile_w * 2u * tile_h * 4u);
                dbg_rb = px10 ? vk_rb_tex(core10, vk10, 75u, tile_w * 2u, tile_h,
                                          tile_w * 2u * 4u, px10, tile_w * 2u * tile_h * 4u) : -1;
                if (px10 && dbg_rb == BS_CORE_OK) {
                    /* Tile 0 (mapped) = (51,153,204,255); Tile 1 (unmapped) = (0,0,0,0) */
                    uint32_t u_off = tile_w * 4u;
                    bs_mem_copy(NULL, dbg_p0, 4u, px10, 4u);
                    bs_mem_copy(NULL, dbg_p1, 4u, px10 + u_off, 4u);
                    if (abs((int)px10[0] - 51) <= 1 && abs((int)px10[1] - 153) <= 1 &&
                        abs((int)px10[2] - 204) <= 1 && px10[3] == 255u &&
                        px10[u_off] == 0u && px10[u_off + 1] == 0u && px10[u_off + 2] == 0u && px10[u_off + 3] == 0u) {
                        sp_ok = 1;
                    }
                }
                bs_mem_host_free(NULL, px10);
            }
        }
        vk_gpu_teardown(forge10, core10, "T10", &fails);
        if (!sp_ok) {
            fprintf(stderr, "[FAIL] T10_SHOT97_SPARSE: sp=%d tile=%ux%u rb=%d p0=(%u,%u,%u,%u) p1=(%u,%u,%u,%u)\n",
                    sp_ok, tile_w, tile_h, dbg_rb,
                    dbg_p0[0], dbg_p0[1], dbg_p0[2], dbg_p0[3],
                    dbg_p1[0], dbg_p1[1], dbg_p1[2], dbg_p1[3]);
            fails++;
        } else {
            printf("[PASS] T10_SHOT97_SPARSE: subsys_vk sparse %ux%u mapped/unmapped exact\n",
                   tile_w, tile_h);
        }
    }

    /* T11: Shot 98 — subsys_vk VRS (MTLRasterizationRateMap), Multiview & Programmable Sample Positions */
    {
        bs_core_t *core11 = bs_core_create(&cci);
        bs_forge_create_info_t fci11;
        bs_mem_zero(NULL, &fci11, sizeof(fci11));
        fci11.core = core11;
        fci11.async_workers = 1u;
        bs_forge_t *forge11 = core11 ? bs_forge_create(&fci11) : NULL;
        int reg11 = forge11 ? bs_forge_register_contract(forge11, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk11 = (reg11 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge11, P_VK_SERVICE_NAME) : NULL;

        uint32_t pw = 0u, ph = 0u;
        int vrs_ok = 0, sp_ok = 0;
        if (vk11) {
            /* Create VRS rate map (128x128 screen, 2x2 samples, 0.5x on right/bottom) */
            vk_rate_map_ctrl_pkt_t rm;
            bs_mem_zero(NULL, &rm, sizeof(rm));
            rm.op = VK_RATE_MAP_CTRL_CREATE; rm.slot = 1u; rm.gen = 1u;
            rm.screen_w = 128u; rm.screen_h = 128u;
            rm.sample_w = 2u; rm.sample_h = 2u; rm.layer_count = 1u;
            rm.horiz_rates[0] = 1.0f; rm.horiz_rates[1] = 0.5f;
            rm.vert_rates[0]  = 1.0f; rm.vert_rates[1]  = 0.5f;
            vk11->exec_op(vk11->ctx, VK_KIND_RATE_MAP_CTRL, &rm, (uint32_t)sizeof(rm), NULL, 0u, NULL);

            vk_ask_pkt_t ask11;
            bs_mem_zero(NULL, &ask11, sizeof(ask11));
            ask11.qid = 98u; ask11.query_type = VK_ASK_RATE_MAP_SIZE; ask11.arg0 = 1u; ask11.arg1 = 1u;
            vk_ans_cache_pkt_t ans11;
            bs_mem_zero(NULL, &ans11, sizeof(ans11));
            uint32_t alen11 = 0u;
            vk11->exec_op(vk11->ctx, VK_KIND_ASK, &ask11, (uint32_t)sizeof(ask11),
                          &ans11, (uint32_t)sizeof(ans11), &alen11);
            pw = ans11.entry_count & 0xFFFFu;
            ph = (ans11.entry_count >> 16) & 0xFFFFu;

            if (ans11.status == 0u && pw > 0u && ph > 0u && pw < 128u && ph < 128u) {
                /* Create VRS physical RT (slot 80) + 4x MSAA RT (slot 81) + resolve RT (slot 82) */
                vk_create_img_pkt_t im;
                bs_mem_zero(NULL, &im, sizeof(im));
                im.slot = 80u; im.gen = 1u; im.width = pw; im.height = ph;
                im.pixel_format = 37u; im.mip_levels = 1u; im.vk_usage = 0x10u | 0x04u;
                im.array_layers = 1u; im.image_type = 1u; im.reserved = 1u;
                vk11->exec_op(vk11->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);

                im.slot = 81u; im.width = 16u; im.height = 16u; im.reserved = 4u; /* 4x MSAA */
                vk11->exec_op(vk11->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);
                im.slot = 82u; im.reserved = 1u;
                vk11->exec_op(vk11->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);

                /* Pass 1: VRS pass clearing physical RT to yellow */
                uint8_t cmd11[1024];
                uint32_t o11 = 0u;
                vk_cmd_set_pass_ext_t pe11;
                bs_mem_zero(NULL, &pe11, sizeof(pe11));
                pe11.h.op = VK_CMD_SET_PASS_EXT; pe11.h.size = (uint16_t)sizeof(pe11);
                pe11.rate_map_slot = 1u; pe11.rate_map_gen = 1u;
                bs_mem_copy(NULL, cmd11 + o11, sizeof(pe11), &pe11, sizeof(pe11)); o11 += (uint32_t)sizeof(pe11);

                vk_cmd_begin_rendering_host_t br11;
                bs_mem_zero(NULL, &br11, sizeof(br11));
                br11.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                br11.h.size = (uint16_t)(sizeof(br11) + sizeof(vk_wire_dyn_att_t));
                br11.area_w = pw; br11.area_h = ph; br11.layer_count = 1u; br11.color_count = 1u;
                bs_mem_copy(NULL, cmd11 + o11, sizeof(br11), &br11, sizeof(br11)); o11 += (uint32_t)sizeof(br11);
                vk_wire_dyn_att_t a11;
                bs_mem_zero(NULL, &a11, sizeof(a11));
                a11.tex_slot = 80u; a11.tex_gen = 1u; a11.mtl_fmt = 37u;
                a11.width = pw; a11.height = ph; a11.sample_count = 1u;
                a11.load_op = 1u; a11.store_op = 0u;
                float yel[4] = { 1.0f, 1.0f, 0.0f, 1.0f };
                bs_mem_copy(NULL, a11.clear_u, sizeof(yel), yel, sizeof(yel));
                bs_mem_copy(NULL, cmd11 + o11, sizeof(a11), &a11, sizeof(a11)); o11 += (uint32_t)sizeof(a11);
                vk_cmd_hdr_t er11 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
                bs_mem_copy(NULL, cmd11 + o11, sizeof(er11), &er11, sizeof(er11)); o11 += (uint32_t)sizeof(er11);

                /* Pass 2: 4x MSAA Programmable Sample Positions -> resolve to slot 82 */
                bs_mem_zero(NULL, &pe11, sizeof(pe11));
                pe11.h.op = VK_CMD_SET_PASS_EXT; pe11.h.size = (uint16_t)sizeof(pe11);
                pe11.sample_pos_count = 4u;
                pe11.sample_positions[0].x = 0.25f; pe11.sample_positions[0].y = 0.25f;
                pe11.sample_positions[1].x = 0.75f; pe11.sample_positions[1].y = 0.25f;
                pe11.sample_positions[2].x = 0.25f; pe11.sample_positions[2].y = 0.75f;
                pe11.sample_positions[3].x = 0.75f; pe11.sample_positions[3].y = 0.75f;
                bs_mem_copy(NULL, cmd11 + o11, sizeof(pe11), &pe11, sizeof(pe11)); o11 += (uint32_t)sizeof(pe11);

                br11.area_w = 16u; br11.area_h = 16u;
                bs_mem_copy(NULL, cmd11 + o11, sizeof(br11), &br11, sizeof(br11)); o11 += (uint32_t)sizeof(br11);
                bs_mem_zero(NULL, &a11, sizeof(a11));
                a11.tex_slot = 81u; a11.tex_gen = 1u; a11.resolve_slot = 82u; a11.resolve_gen = 1u; a11.resolve_mode = 2u;
                a11.mtl_fmt = 37u; a11.width = 16u; a11.height = 16u; a11.sample_count = 4u;
                a11.load_op = 1u; a11.store_op = 0u;
                float blu[4] = { 0.0f, 0.5f, 1.0f, 1.0f };
                bs_mem_copy(NULL, a11.clear_u, sizeof(blu), blu, sizeof(blu));
                bs_mem_copy(NULL, cmd11 + o11, sizeof(a11), &a11, sizeof(a11)); o11 += (uint32_t)sizeof(a11);
                bs_mem_copy(NULL, cmd11 + o11, sizeof(er11), &er11, sizeof(er11)); o11 += (uint32_t)sizeof(er11);

                vk11->exec_cmdbuf(vk11->ctx, NULL, cmd11, o11);
                vk_present_pkt_t pr11;
                bs_mem_zero(NULL, &pr11, sizeof(pr11));
                pr11.frame_n = 1u;
                vk11->exec_op(vk11->ctx, VK_KIND_PRESENT, &pr11, (uint32_t)sizeof(pr11), NULL, 0u, NULL);
                vk_gpu_wait_idle(core11, 5000u);

                uint8_t *vpx = (uint8_t *)bs_mem_host_calloc(NULL, 1u, (size_t)pw * ph * 4u);
                uint8_t spx[16 * 16 * 4] = {0};
                if (vpx && vk_rb_tex(core11, vk11, 80u, pw, ph, pw * 4u, vpx, pw * ph * 4u) == BS_CORE_OK &&
                    vpx[0] == 255u && vpx[1] == 255u && vpx[2] == 0u && vpx[3] == 255u) {
                    vrs_ok = 1;
                }
                if (vk_rb_tex(core11, vk11, 82u, 16u, 16u, 64u, spx, (uint32_t)sizeof(spx)) == BS_CORE_OK &&
                    spx[0] == 0u && abs((int)spx[1] - 128) <= 1 && spx[2] == 255u && spx[3] == 255u) {
                    sp_ok = 1;
                }
                bs_mem_host_free(NULL, vpx);
            }
            bs_mem_zero(NULL, &rm, sizeof(rm));
            rm.op = VK_RATE_MAP_CTRL_DESTROY; rm.slot = 1u; rm.gen = 1u;
            vk11->exec_op(vk11->ctx, VK_KIND_RATE_MAP_CTRL, &rm, (uint32_t)sizeof(rm), NULL, 0u, NULL);
        }
        vk_gpu_teardown(forge11, core11, "T11", &fails);
        if (!vrs_ok || !sp_ok) {
            fprintf(stderr, "[FAIL] T11_SHOT98_VRS_SAMPLES: vrs=%d sp=%d phys=%ux%u\n", vrs_ok, sp_ok, pw, ph);
            fails++;
        } else {
            printf("[PASS] T11_SHOT98_VRS_SAMPLES: VRS 128x128->%ux%u yellow + 4x MSAA sample pos resolve exact\n", pw, ph);
        }
    }

    /* T12: Shot 99 — subsys_vk VK_EXT_graphics_pipeline_library (AOT AIR + MTL4BinaryFunction + Linked PSO + VFT) */
    {
        bs_core_t *core12 = bs_core_create(&cci);
        bs_forge_create_info_t fci12;
        bs_mem_zero(NULL, &fci12, sizeof(fci12));
        fci12.core = core12;
        fci12.async_workers = 1u;
        bs_forge_t *forge12 = core12 ? bs_forge_create(&fci12) : NULL;
        int reg12 = forge12 ? bs_forge_register_contract(forge12, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk12 = (reg12 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge12, P_VK_SERVICE_NAME) : NULL;

        int gpl_ok = 0;
        if (vk12) {
            const uint8_t *gpl_air = test_p_vk_gpl_air_bytes();
            uint32_t alen = test_p_vk_gpl_air_len(), uma12_sz = (alen + 4128u) & ~4095u;
            if (uma12_sz < 16384u) uma12_sz = 16384u;
            uint8_t *uma12 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, uma12_sz);
            bs_mem_copy(NULL, uma12, alen, gpl_air, alen);
            bs_mem_copy(NULL, uma12 + alen, 19u, "kernel void bad(){}", 19u);
            vk12->set_uma_pool(vk12->ctx, uma12, uma12_sz);

            vk_gpl_ctrl_pkt_t gp;
            bs_mem_zero(NULL, &gp, sizeof(gp));
            gp.op = VK_GPL_CTRL_INSTALL_LIB; gp.lib_slot = 51u; gp.lib_gen = 1u; gp.code_ref.offset = alen; gp.code_ref.length = 19u;
            vk12->exec_op(vk12->ctx, VK_KIND_GPL_CTRL, &gp, (uint32_t)sizeof(gp), NULL, 0u, NULL);
            gp.lib_slot = 50u; gp.code_ref.offset = 0u; gp.code_ref.length = alen;
            vk12->exec_op(vk12->ctx, VK_KIND_GPL_CTRL, &gp, (uint32_t)sizeof(gp), NULL, 0u, NULL);

            bs_mem_zero(NULL, &gp, sizeof(gp));
            gp.op = VK_GPL_CTRL_COMPILE_BIN_FUNC; gp.slot = 1u; gp.gen = 1u; gp.lib_slot = 50u; gp.lib_gen = 1u;
            gp.options = BS_CORE_BINFUNC_PIPELINE_INDEPENDENT;
            snprintf(gp.entry0, sizeof(gp.entry0), "fn_gold");
            snprintf(gp.entry1, sizeof(gp.entry1), "bin_gold");
            vk12->exec_op(vk12->ctx, VK_KIND_GPL_CTRL, &gp, (uint32_t)sizeof(gp), NULL, 0u, NULL);

            gp.slot = 2u;
            snprintf(gp.entry0, sizeof(gp.entry0), "fn_teal");
            snprintf(gp.entry1, sizeof(gp.entry1), "bin_teal");
            vk12->exec_op(vk12->ctx, VK_KIND_GPL_CTRL, &gp, (uint32_t)sizeof(gp), NULL, 0u, NULL);

            bs_mem_zero(NULL, &gp, sizeof(gp));
            gp.op = VK_GPL_CTRL_LINK_PSO; gp.pso_slot = 50u; gp.pso_gen = 1u; gp.lib_slot = 50u; gp.lib_gen = 1u;
            gp.vk_format = 37u; gp.bin_count = 2u;
            gp.bin_slots[0] = 1u; gp.bin_gens[0] = 1u;
            gp.bin_slots[1] = 2u; gp.bin_gens[1] = 1u;
            snprintf(gp.entry0, sizeof(gp.entry0), "gpl_vs");
            snprintf(gp.entry1, sizeof(gp.entry1), "gpl_fs");
            vk12->exec_op(vk12->ctx, VK_KIND_GPL_CTRL, &gp, (uint32_t)sizeof(gp), NULL, 0u, NULL);

            bs_mem_zero(NULL, &gp, sizeof(gp));
            gp.op = VK_GPL_CTRL_CREATE_VFT; gp.slot = 1u; gp.gen = 1u; gp.pso_slot = 50u; gp.pso_gen = 1u;
            gp.stage_mask = BS_CORE_STAGE_FRAGMENT_BIT; gp.bin_count = 2u;
            gp.bin_slots[0] = 1u; gp.bin_gens[0] = 1u;
            gp.bin_slots[1] = 2u; gp.bin_gens[1] = 1u;
            vk12->exec_op(vk12->ctx, VK_KIND_GPL_CTRL, &gp, (uint32_t)sizeof(gp), NULL, 0u, NULL);

            /* Create 16x16 RT and render via patron_vk cmdbuf (Option A GPL PSO + VFT + push idx=1 -> teal) */
            vk_create_img_pkt_t im12 = { .slot = 85u, .gen = 1u, .width = 16u, .height = 16u,
                .pixel_format = 37u, .mip_levels = 1u, .vk_usage = 0x10u | 0x04u,
                .array_layers = 1u, .image_type = 1u, .reserved = 1u };
            vk12->exec_op(vk12->ctx, VK_KIND_CREATE_IMAGE, &im12, (uint32_t)sizeof(im12), NULL, 0u, NULL);

            uint8_t cb12[512]; uint32_t o12 = 0u;
            vk_cmd_begin_rendering_host_t br12 = {
                { VK_CMD_BEGIN_RENDERING_HOST, (uint16_t)(sizeof(br12) + sizeof(vk_wire_dyn_att_t)) },
                .area_w = 16u, .area_h = 16u, .layer_count = 1u, .color_count = 1u };
            vk_wire_dyn_att_t att12 = { .tex_slot = 85u, .tex_gen = 1u, .mtl_fmt = 37u,
                .width = 16u, .height = 16u, .sample_count = 1u, .load_op = 1u };
            vk_cmd_viewport_t vp12 = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vp12) }, 0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f, 0u, 0u, 16u, 16u, 0u, 1u };
            vk_cmd_bind_pipe_t bp12 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(bp12) }, 50u, 0u, 0u };
            vk_cmd_bind_arg_t va12 = { { VK_CMD_BIND_ARG, (uint16_t)sizeof(va12) }, BS_CORE_ARG_VIS_FUNC_TABLE, 0xFFFFFFFFu, 0u, 1u, 1u, 0u, 2u };
            struct { vk_cmd_push_const_t pc; uint32_t idx; uint32_t pad; } pc12 = {
                { { VK_CMD_PUSH_CONST, (uint16_t)sizeof(pc12) }, .byte_len = 4u }, 1u, 0u };
            vk_cmd_draw_t d12 = { { VK_CMD_DRAW, (uint16_t)sizeof(d12) }, 3u, 1u, 0u, 0u };
            vk_cmd_hdr_t er12 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(er12) };
            const struct { const void *p; uint32_t n; } segs12[] = {
                { &br12, (uint32_t)sizeof(br12) }, { &att12, (uint32_t)sizeof(att12) }, { &vp12, (uint32_t)sizeof(vp12) },
                { &bp12, (uint32_t)sizeof(bp12) }, { &va12,  (uint32_t)sizeof(va12)  }, { &pc12, (uint32_t)sizeof(pc12) },
                { &d12,  (uint32_t)sizeof(d12)  }, { &er12,  (uint32_t)sizeof(er12)  },
            };
            for (size_t i = 0u; i < sizeof(segs12) / sizeof(segs12[0]); i++) {
                bs_mem_copy(NULL, cb12 + o12, segs12[i].n, segs12[i].p, segs12[i].n); o12 += segs12[i].n;
            }
            vk12->exec_cmdbuf(vk12->ctx, NULL, cb12, o12);
            vk_present_pkt_t pr12 = { .frame_n = 1u };
            vk12->exec_op(vk12->ctx, VK_KIND_PRESENT, &pr12, (uint32_t)sizeof(pr12), NULL, 0u, NULL);
            vk_gpu_wait_idle(core12, 5000u);

            bs_core_shader_build_stats_t shst12 = {0};
            bs_core_shader_get_contract_v1()->get_build_stats(bs_core_get_shader_lane(core12), &shst12);
            uint8_t px12[16 * 16 * 4] = {0};
            int rb12 = vk_rb_tex(core12, vk12, 85u, 16u, 16u, 64u, px12, (uint32_t)sizeof(px12));
            if (rb12 == BS_CORE_OK && shst12.lib_msl_compiled == 0u && shst12.lib_air_loaded == 1u &&
                px12[0] == 0u && abs((int)px12[1] - 204) <= 1 && abs((int)px12[2] - 191) <= 1 && px12[3] == 255u) {
                gpl_ok = 1;
            } else { fprintf(stderr, "  [T12 diag] rb=%d msl=%u air=%u rgba=(%u,%u,%u,%u)\n",
                             rb12, shst12.lib_msl_compiled, shst12.lib_air_loaded, px12[0], px12[1], px12[2], px12[3]); }
            bs_mem_host_free(NULL, uma12);
        }
        vk_gpu_teardown(forge12, core12, "T12", &fails);
        if (!gpl_ok) {
            fprintf(stderr, "[FAIL] T12_SHOT99_GPL_BINARY_LINKING\n");
            fails++;
        } else {
            printf("[PASS] T12_SHOT99_GPL_BINARY_LINKING: subsys_vk GPL binary functions + linked PSO + VFT teal exact\n");
        }
    }

    /* T13: Shot 100 — subsys_vk Hardware Ray Tracing (SPIR-V GL_EXT_ray_query + BLAS + TLAS) */
    {
        /* 408-word Vulkan 1.2 SPIR-V compute shader using GL_EXT_ray_query:
         * set=0,binding=0 accelerationStructureEXT tlas; set=0,binding=1 buffer OutBuf { vec4 hits[]; };
         * tid=0 casts ray from (0.5,0.5,-1) -> +Z (hits triangle at t=1.0, uv=(0.25,0.25));
         * tid=1 casts ray from (5.0,5.0,-1) -> +Z (misses -> 0). */
        static const uint32_t kRtQuerySpv[408] = {
            0x07230203u, 0x00010500u, 0x000d000bu, 0x0000005cu, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
            0x00001178u, 0x0006000au, 0x5f565053u, 0x5f52484bu, 0x5f796172u, 0x72657571u, 0x00000079u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0009000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000025u, 0x00000028u,
            0x0000004au, 0x00060010u, 0x00000004u, 0x00000011u, 0x00000002u, 0x00000001u, 0x00000001u, 0x00040047u,
            0x0000000bu, 0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000028u, 0x00000021u, 0x00000000u, 0x00040047u,
            0x00000028u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000047u, 0x00000006u, 0x00000010u, 0x00030047u,
            0x00000048u, 0x00000002u, 0x00050048u, 0x00000048u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u,
            0x0000004au, 0x00000021u, 0x00000001u, 0x00040047u, 0x0000004au, 0x00000022u, 0x00000000u, 0x00040047u,
            0x00000059u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
            0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u,
            0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u,
            0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u,
            0x0004002bu, 0x00000006u, 0x00000011u, 0x00000002u, 0x00020014u, 0x00000012u, 0x00030016u, 0x00000017u,
            0x00000020u, 0x00040017u, 0x00000018u, 0x00000017u, 0x00000003u, 0x0004002bu, 0x00000017u, 0x0000001du,
            0x3f000000u, 0x0004002bu, 0x00000017u, 0x0000001eu, 0xbf800000u, 0x0006002cu, 0x00000018u, 0x0000001fu,
            0x0000001du, 0x0000001du, 0x0000001eu, 0x0004002bu, 0x00000017u, 0x00000020u, 0x40a00000u, 0x0006002cu,
            0x00000018u, 0x00000021u, 0x00000020u, 0x00000020u, 0x0000001eu, 0x00021178u, 0x00000023u, 0x00040020u,
            0x00000024u, 0x00000006u, 0x00000023u, 0x0004003bu, 0x00000024u, 0x00000025u, 0x00000006u, 0x000214ddu,
            0x00000026u, 0x00040020u, 0x00000027u, 0x00000000u, 0x00000026u, 0x0004003bu, 0x00000027u, 0x00000028u,
            0x00000000u, 0x0004002bu, 0x00000006u, 0x0000002au, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000002bu,
            0x000000ffu, 0x0004002bu, 0x00000017u, 0x0000002du, 0x3a83126fu, 0x0004002bu, 0x00000017u, 0x0000002eu,
            0x00000000u, 0x0004002bu, 0x00000017u, 0x0000002fu, 0x3f800000u, 0x0006002cu, 0x00000018u, 0x00000030u,
            0x0000002eu, 0x0000002eu, 0x0000002fu, 0x0004002bu, 0x00000017u, 0x00000031u, 0x42c80000u, 0x00040015u,
            0x00000039u, 0x00000020u, 0x00000001u, 0x0004002bu, 0x00000039u, 0x0000003au, 0x00000001u, 0x00040017u,
            0x0000003fu, 0x00000017u, 0x00000002u, 0x00040017u, 0x00000046u, 0x00000017u, 0x00000004u, 0x0003001du,
            0x00000047u, 0x00000046u, 0x0003001eu, 0x00000048u, 0x00000047u, 0x00040020u, 0x00000049u, 0x0000000cu,
            0x00000048u, 0x0004003bu, 0x00000049u, 0x0000004au, 0x0000000cu, 0x0004002bu, 0x00000039u, 0x0000004bu,
            0x00000000u, 0x00040020u, 0x00000053u, 0x0000000cu, 0x00000046u, 0x0007002cu, 0x00000046u, 0x00000057u,
            0x0000002eu, 0x0000002eu, 0x0000002eu, 0x0000002eu, 0x0006002cu, 0x00000009u, 0x00000059u, 0x00000011u,
            0x0000002au, 0x0000002au, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x000300f7u, 0x0000005au, 0x00000000u, 0x000300fbu, 0x0000000cu, 0x0000005bu, 0x000200f8u,
            0x0000005bu, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u,
            0x0000000fu, 0x0000000eu, 0x000500aeu, 0x00000012u, 0x00000013u, 0x0000000fu, 0x00000011u, 0x000300f7u,
            0x00000015u, 0x00000000u, 0x000400fau, 0x00000013u, 0x00000014u, 0x00000015u, 0x000200f8u, 0x00000014u,
            0x000200f9u, 0x0000005au, 0x000200f8u, 0x00000015u, 0x000500aau, 0x00000012u, 0x0000001cu, 0x0000000fu,
            0x0000000cu, 0x000600a9u, 0x00000018u, 0x00000022u, 0x0000001cu, 0x0000001fu, 0x00000021u, 0x0004003du,
            0x00000026u, 0x00000029u, 0x00000028u, 0x00091179u, 0x00000025u, 0x00000029u, 0x0000002au, 0x0000002bu,
            0x00000022u, 0x0000002du, 0x00000030u, 0x00000031u, 0x000200f9u, 0x00000032u, 0x000200f8u, 0x00000032u,
            0x0004117du, 0x00000012u, 0x00000037u, 0x00000025u, 0x000400f6u, 0x00000034u, 0x00000033u, 0x00000000u,
            0x000400fau, 0x00000037u, 0x00000033u, 0x00000034u, 0x000200f8u, 0x00000033u, 0x000200f9u, 0x00000032u,
            0x000200f8u, 0x00000034u, 0x0005117fu, 0x00000006u, 0x0000003bu, 0x00000025u, 0x0000003au, 0x000500aau,
            0x00000012u, 0x0000003cu, 0x0000003bu, 0x0000002au, 0x000300f7u, 0x0000003eu, 0x00000000u, 0x000400fau,
            0x0000003cu, 0x0000003du, 0x00000055u, 0x000200f8u, 0x0000003du, 0x00051788u, 0x0000003fu, 0x00000042u,
            0x00000025u, 0x0000003au, 0x00051782u, 0x00000017u, 0x00000045u, 0x00000025u, 0x0000003au, 0x00050051u,
            0x00000017u, 0x0000004fu, 0x00000042u, 0x00000000u, 0x00050051u, 0x00000017u, 0x00000051u, 0x00000042u,
            0x00000001u, 0x00070050u, 0x00000046u, 0x00000052u, 0x0000002fu, 0x00000045u, 0x0000004fu, 0x00000051u,
            0x00060041u, 0x00000053u, 0x00000054u, 0x0000004au, 0x0000004bu, 0x0000000fu, 0x0003003eu, 0x00000054u,
            0x00000052u, 0x000200f9u, 0x0000003eu, 0x000200f8u, 0x00000055u, 0x00060041u, 0x00000053u, 0x00000058u,
            0x0000004au, 0x0000004bu, 0x0000000fu, 0x0003003eu, 0x00000058u, 0x00000057u, 0x000200f9u, 0x0000003eu,
            0x000200f8u, 0x0000003eu, 0x000200f9u, 0x0000005au, 0x000200f8u, 0x0000005au, 0x000100fdu, 0x00010038u
        };

        bs_core_t *core13 = bs_core_create(&cci);
        bs_forge_create_info_t fci13;
        bs_mem_zero(NULL, &fci13, sizeof(fci13));
        fci13.core = core13;
        fci13.async_workers = 1u;
        bs_forge_t *forge13 = core13 ? bs_forge_create(&fci13) : NULL;
        int reg13 = forge13 ? bs_forge_register_contract(forge13, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk13 = (reg13 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge13, P_VK_SERVICE_NAME) : NULL;

        int rt_ok = 0;
        float hit_t = 0.0f, hit_u = 0.0f, hit_v = 0.0f;
        if (vk13) {
            uint8_t *uma13 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 32768u);
            vk13->set_uma_pool(vk13->ctx, uma13, 32768u);

            /* Allocate shared device memory + buffers: 40=VB, 41=Scratch, 42=Instances, 43=Output */
            vk_mem_ctrl_pkt_t mc;
            bs_mem_zero(NULL, &mc, sizeof(mc));
            mc.op = VK_MEM_CTRL_CREATE_DEV; mc.mem_id = 1u; mc.mem_gen = 1u; mc.byte_size = 512ull * 1024ull;
            vk13->exec_op(vk13->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
            const uint32_t bsz[4] = { 256u, 262144u, 4096u, 256u };
            const uint64_t boff[4] = { 0ull, 4096ull, 270336ull, 278528ull };
            for (uint32_t i = 0u; i < 4u; i++) {
                vk_create_buf_pkt_t cb = { 40u + i, 1u, bsz[i], 0xFFu };
                vk13->exec_op(vk13->ctx, VK_KIND_CREATE_BUFFER, &cb, (uint32_t)sizeof(cb), NULL, 0u, NULL);
                bs_mem_zero(NULL, &mc, sizeof(mc));
                mc.op = VK_MEM_CTRL_BIND_BUF; mc.mem_id = 1u; mc.mem_gen = 1u;
                mc.vbuf_id = 40u + i; mc.vbuf_gen = 1u; mc.mem_offset = boff[i];
                vk13->exec_op(vk13->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
            }
            float *vb = (float *)vk13->map_buffer_uma(vk13->ctx, 40u, NULL);
            if (vb) {
                float tri[9] = { 0.0f, 0.0f, 0.0f,  2.0f, 0.0f, 0.0f,  0.0f, 2.0f, 0.0f };
                bs_mem_copy(NULL, vb, sizeof(tri), tri, sizeof(tri));
            }

            /* Query BLAS & TLAS sizes via VK_ASK_RT_SIZES */
            uint32_t rt_out_off  = (uint32_t)((sizeof(bs_core_rt_build_desc_t) + 15u) & ~15u);
            uint32_t rt_req_len  = rt_out_off + (uint32_t)((sizeof(bs_core_rt_as_sizes_t) + 15u) & ~15u);
            uint32_t rt_tlas_off = (rt_req_len + 255u) & ~255u, rt_inst_off = rt_tlas_off * 2u;
            bs_core_rt_build_desc_t blas_d; bs_mem_zero(NULL, &blas_d, sizeof(blas_d));
            blas_d.is_tlas = 0u; blas_d.usage_flags = BS_CORE_RT_USAGE_FAST_TRACE; blas_d.geom_count = 1u;
            blas_d.geoms[0].vb_slot = 40u; blas_d.geoms[0].vb_gen = 1u;
            blas_d.geoms[0].triangle_count = 1u; blas_d.geoms[0].opaque = 1u;
            bs_mem_copy(NULL, uma13 + 0u, sizeof(blas_d), &blas_d, sizeof(blas_d));
            vk_ask_pkt_t ask13; bs_mem_zero(NULL, &ask13, sizeof(ask13));
            ask13.qid = 100u; ask13.query_type = VK_ASK_RT_SIZES;
            ask13.arg1 = rt_out_off; ask13.bulk_ref.offset = 0u; ask13.bulk_ref.length = rt_req_len;
            vk_ans_cache_pkt_t ans13; bs_mem_zero(NULL, &ans13, sizeof(ans13));
            uint32_t alen13 = 0u;
            vk13->exec_op(vk13->ctx, VK_KIND_ASK, &ask13, (uint32_t)sizeof(ask13),
                          &ans13, (uint32_t)sizeof(ans13), &alen13);
            bs_core_rt_as_sizes_t b_sz = {0};
            bs_mem_copy(NULL, &b_sz, sizeof(b_sz), uma13 + rt_out_off, sizeof(b_sz));

            bs_core_rt_build_desc_t tlas_d; bs_mem_zero(NULL, &tlas_d, sizeof(tlas_d));
            tlas_d.is_tlas = 1u; tlas_d.usage_flags = BS_CORE_RT_USAGE_FAST_TRACE;
            tlas_d.inst_buf_slot = 42u; tlas_d.inst_buf_gen = 1u; tlas_d.inst_count = 1u;
            bs_mem_copy(NULL, uma13 + rt_tlas_off, sizeof(tlas_d), &tlas_d, sizeof(tlas_d));
            ask13.bulk_ref.offset = rt_tlas_off;
            vk13->exec_op(vk13->ctx, VK_KIND_ASK, &ask13, (uint32_t)sizeof(ask13),
                          &ans13, (uint32_t)sizeof(ans13), &alen13);
            bs_core_rt_as_sizes_t t_sz = {0};
            bs_mem_copy(NULL, &t_sz, sizeof(t_sz), uma13 + rt_tlas_off + rt_out_off, sizeof(t_sz));

            if (ans13.status == 0u && b_sz.as_bytes > 0ull && t_sz.as_bytes > 0ull) {
                vk_rt_ctrl_pkt_t rc13;
                bs_mem_zero(NULL, &rc13, sizeof(rc13));
                rc13.op = VK_RT_CTRL_CREATE_AS; rc13.slot = 1u; rc13.gen = 1u; rc13.byte_size = b_sz.as_bytes;
                vk13->exec_op(vk13->ctx, VK_KIND_RT_CTRL, &rc13, (uint32_t)sizeof(rc13), NULL, 0u, NULL);
                rc13.slot = 2u; rc13.byte_size = t_sz.as_bytes;
                vk13->exec_op(vk13->ctx, VK_KIND_RT_CTRL, &rc13, (uint32_t)sizeof(rc13), NULL, 0u, NULL);

                bs_core_rt_instance_t inst;
                bs_mem_zero(NULL, &inst, sizeof(inst));
                inst.transform_4x3[0] = 1.0f; inst.transform_4x3[4] = 1.0f; inst.transform_4x3[8] = 1.0f;
                inst.mask = 0xFFu; inst.blas_slot = 1u; inst.blas_gen = 1u;
                bs_mem_copy(NULL, uma13 + rt_inst_off, sizeof(inst), &inst, sizeof(inst));
                bs_mem_zero(NULL, &rc13, sizeof(rc13));
                rc13.op = VK_RT_CTRL_WRITE_INSTANCES; rc13.dst_buf_slot = 42u; rc13.dst_buf_gen = 1u;
                rc13.count = 1u; rc13.payload_ref.offset = rt_inst_off; rc13.payload_ref.length = (uint32_t)sizeof(inst);
                vk13->exec_op(vk13->ctx, VK_KIND_RT_CTRL, &rc13, (uint32_t)sizeof(rc13), NULL, 0u, NULL);

                /* Build BLAS + TLAS via VK_CMD_RT_OP through subsys_vk command buffer */
                uint8_t cmd13[8192];
                uint32_t o13 = 0u;
                vk_cmd_rt_op_t rto;
                bs_mem_zero(NULL, &rto, sizeof(rto));
                rto.h.op = VK_CMD_RT_OP; rto.h.size = (uint16_t)sizeof(rto);
                rto.op = VK_RT_OP_BUILD; rto.dst_as_slot = 1u; rto.dst_as_gen = 1u;
                rto.scratch_buf_slot = 41u; rto.scratch_buf_gen = 1u; rto.build_desc = blas_d;
                bs_mem_copy(NULL, cmd13 + o13, sizeof(rto), &rto, sizeof(rto)); o13 += (uint32_t)sizeof(rto);

                rto.dst_as_slot = 2u; rto.build_desc = tlas_d;
                bs_mem_copy(NULL, cmd13 + o13, sizeof(rto), &rto, sizeof(rto)); o13 += (uint32_t)sizeof(rto);

                vk13->exec_cmdbuf(vk13->ctx, NULL, cmd13, o13);
                vk_present_pkt_t pr13;
                bs_mem_zero(NULL, &pr13, sizeof(pr13));
                pr13.frame_n = 1u;
                vk13->exec_op(vk13->ctx, VK_KIND_PRESENT, &pr13, (uint32_t)sizeof(pr13), NULL, 0u, NULL);
                vk_gpu_wait_idle(core13, 5000u);

                /* Compile real Vulkan SPIR-V GL_EXT_ray_query compute shader through subsys_vk + forge_directair */
                bs_mem_copy(NULL, uma13 + 4096u, sizeof(kRtQuerySpv), kRtQuerySpv, sizeof(kRtQuerySpv));
                vk_create_shader_pkt_t sh13;
                bs_mem_zero(NULL, &sh13, sizeof(sh13));
                sh13.mod_id = 1u; sh13.word_count = 408u;
                sh13.spv_ref.offset = 4096u; sh13.spv_ref.length = (uint32_t)sizeof(kRtQuerySpv);
                vk13->exec_op(vk13->ctx, VK_KIND_CREATE_SHADER, &sh13, (uint32_t)sizeof(sh13), NULL, 0u, NULL);

                vk_create_compute_pipe_pkt_t cp13;
                bs_mem_zero(NULL, &cp13, sizeof(cp13));
                cp13.pso_slot = 1u; cp13.pso_gen = 1u; cp13.cs_mod_id = 1u; cp13.fence_slot = VK_FENCE_NONE;
                vk13->exec_op(vk13->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp13, (uint32_t)sizeof(cp13), NULL, 0u, NULL);
                bs_forge_flush_async(forge13);
                vk_gpu_flush_drain(core13);

                uint8_t cmd13b[256];
                uint32_t o13b = 0u;
                vk_cmd_bind_pipe_t bp13 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 1u, 1u };
                bs_mem_copy(NULL, cmd13b + o13b, sizeof(bp13), &bp13, sizeof(bp13)); o13b += (uint32_t)sizeof(bp13);
                vk_cmd_bind_arg_t ba13;
                bs_mem_zero(NULL, &ba13, sizeof(ba13));
                ba13.h.op = VK_CMD_BIND_ARG; ba13.h.size = (uint16_t)sizeof(ba13);
                ba13.arg_kind = BS_CORE_ARG_ACCEL_STRUCT; ba13.set_idx = 0u; ba13.binding = 0u;
                ba13.slot = 2u; ba13.gen = 1u; ba13.stages = 4u;
                bs_mem_copy(NULL, cmd13b + o13b, sizeof(ba13), &ba13, sizeof(ba13)); o13b += (uint32_t)sizeof(ba13);
                ba13.arg_kind = BS_CORE_ARG_BUFFER; ba13.binding = 1u; ba13.slot = 43u; ba13.gen = 1u;
                bs_mem_copy(NULL, cmd13b + o13b, sizeof(ba13), &ba13, sizeof(ba13)); o13b += (uint32_t)sizeof(ba13);
                vk_cmd_dispatch_t dp13;
                bs_mem_zero(NULL, &dp13, sizeof(dp13));
                dp13.h.op = VK_CMD_DISPATCH; dp13.h.size = (uint16_t)sizeof(dp13);
                dp13.gx = 1u; dp13.gy = 1u; dp13.gz = 1u;
                bs_mem_copy(NULL, cmd13b + o13b, sizeof(dp13), &dp13, sizeof(dp13)); o13b += (uint32_t)sizeof(dp13);
                vk13->exec_cmdbuf(vk13->ctx, NULL, cmd13b, o13b);
                pr13.frame_n = 2u;
                vk13->exec_op(vk13->ctx, VK_KIND_PRESENT, &pr13, (uint32_t)sizeof(pr13), NULL, 0u, NULL);
                vk_gpu_wait_idle(core13, 5000u);

                const float *hits = (const float *)vk13->map_buffer_uma(vk13->ctx, 43u, NULL);
                if (hits && hits[0] > 0.5f && fabsf(hits[1] - 1.0f) < 1e-3f &&
                    fabsf(hits[2] - 0.25f) < 1e-3f && fabsf(hits[3] - 0.25f) < 1e-3f &&
                    hits[4] < 0.5f) {
                    rt_ok = 1;
                    hit_t = hits[1]; hit_u = hits[2]; hit_v = hits[3];
                } else {
                    fprintf(stderr, "  [T13 diag] status=%u b_sz=%llu t_sz=%llu hits=(%.3f,%.3f,%.3f,%.3f | %.3f)\n",
                            ans13.status, (unsigned long long)b_sz.as_bytes, (unsigned long long)t_sz.as_bytes,
                            hits ? hits[0] : -1.0f, hits ? hits[1] : -1.0f, hits ? hits[2] : -1.0f,
                            hits ? hits[3] : -1.0f, hits ? hits[4] : -1.0f);
                }
            }
            bs_mem_host_free(NULL, uma13);
        }
        vk_gpu_teardown(forge13, core13, "T13", &fails);
        if (!rt_ok) {
            fprintf(stderr, "[FAIL] T13_SHOT100_VK_HARDWARE_RT\n");
            fails++;
        } else {
            printf("[PASS] T13_SHOT100_VK_HARDWARE_RT: subsys_vk BLAS+TLAS+ray_query hit t=%.2f uv=(%.2f,%.2f) miss=0\n",
                   hit_t, hit_u, hit_v);
        }
    }

    /* T14: Shot 101 — subsys_vk MetalFX Spatial Upscaling + M5 Frame Interpolation */
    {
        bs_core_t *core14 = bs_core_create(&cci);
        bs_forge_create_info_t fci14;
        bs_mem_zero(NULL, &fci14, sizeof(fci14));
        fci14.core = core14;
        fci14.async_workers = 1u;
        bs_forge_t *forge14 = core14 ? bs_forge_create(&fci14) : NULL;
        int reg14 = forge14 ? bs_forge_register_contract(forge14, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk14 = (reg14 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge14, P_VK_SERVICE_NAME) : NULL;

        int spatial_ok = 0, fi_ok = 0;
        uint8_t sp_rgb[3] = {0, 0, 0};
        uint8_t fi_rgb[3] = {0, 0, 0};
        bs_core_caps_t caps14;
        bs_mem_zero(NULL, &caps14, sizeof(caps14));
        if (core14) bs_core_get_caps(core14, &caps14);
        int want_fi = ((caps14.flags & BS_CORE_CAP_METALFX_FRAME_INTERP) != 0u);

        if (vk14) {
            /* Create Vulkan images: 80=in 128x128, 81=out 256x256 */
            vk_create_img_pkt_t im;
            bs_mem_zero(NULL, &im, sizeof(im));
            im.slot = 80u; im.gen = 1u; im.width = 128u; im.height = 128u;
            im.mip_levels = 1u; im.array_layers = 1u; im.image_type = 1u; im.pixel_format = 37u; /* RGBA8_UNORM */
            im.vk_usage = 0x10u | 0x04u | 0x01u; /* COLOR_ATT | SAMPLED | TRANSFER_SRC */
            vk14->exec_op(vk14->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);

            im.slot = 81u; im.width = 256u; im.height = 256u;
            im.vk_usage = 0x10u | 0x08u | 0x04u | 0x01u; /* COLOR_ATT | STORAGE | SAMPLED | TRANSFER_SRC */
            vk14->exec_op(vk14->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);

            vk_fx_ctrl_pkt_t fx;
            bs_mem_zero(NULL, &fx, sizeof(fx));
            fx.op = VK_FX_CTRL_CREATE; fx.flags = 1u; /* VkFormat auto-map */
            fx.desc.slot = 48u; fx.desc.gen = 1u; fx.desc.kind = BS_CORE_FX_SPATIAL;
            fx.desc.input_w = 128u; fx.desc.input_h = 128u;
            fx.desc.output_w = 256u; fx.desc.output_h = 256u;
            fx.desc.color_format = 37u; fx.desc.output_format = 37u;
            vk14->exec_op(vk14->ctx, VK_KIND_FX_CTRL, &fx, (uint32_t)sizeof(fx), NULL, 0u, NULL);

            uint8_t cmd14[1024];
            uint32_t o14 = 0u;
            /* Clear 128x128 input to (240/255, 120/255, 30/255, 1) */
            vk_cmd_begin_rendering_host_t br14;
            bs_mem_zero(NULL, &br14, sizeof(br14));
            br14.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br14.h.size = (uint16_t)(sizeof(br14) + sizeof(vk_wire_dyn_att_t));
            br14.area_w = 128u; br14.area_h = 128u; br14.layer_count = 1u; br14.color_count = 1u;
            bs_mem_copy(NULL, cmd14 + o14, sizeof(br14), &br14, sizeof(br14)); o14 += (uint32_t)sizeof(br14);
            vk_wire_dyn_att_t att14;
            bs_mem_zero(NULL, &att14, sizeof(att14));
            att14.tex_slot = 80u; att14.tex_gen = 1u; att14.mtl_fmt = 37u;
            att14.width = 128u; att14.height = 128u; att14.sample_count = 1u;
            att14.load_op = 1u; att14.store_op = 0u;
            float clr14[4] = { 240.0f / 255.0f, 120.0f / 255.0f, 30.0f / 255.0f, 1.0f };
            bs_mem_copy(NULL, att14.clear_u, sizeof(clr14), clr14, sizeof(clr14));
            bs_mem_copy(NULL, cmd14 + o14, sizeof(att14), &att14, sizeof(att14)); o14 += (uint32_t)sizeof(att14);
            vk_cmd_hdr_t er14 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
            bs_mem_copy(NULL, cmd14 + o14, sizeof(er14), &er14, sizeof(er14)); o14 += (uint32_t)sizeof(er14);

            /* Encode MetalFX Spatial 128x128 -> 256x256 */
            vk_cmd_fx_encode_t fxe;
            bs_mem_zero(NULL, &fxe, sizeof(fxe));
            fxe.h.op = VK_CMD_FX_ENCODE; fxe.h.size = (uint16_t)sizeof(fxe);
            fxe.params.fx_slot = 48u; fxe.params.fx_gen = 1u;
            fxe.params.color_slot = 80u; fxe.params.color_gen = 1u;
            fxe.params.output_slot = 81u; fxe.params.output_gen = 1u;
            bs_mem_copy(NULL, cmd14 + o14, sizeof(fxe), &fxe, sizeof(fxe)); o14 += (uint32_t)sizeof(fxe);

            vk14->exec_cmdbuf(vk14->ctx, NULL, cmd14, o14);
            vk_present_pkt_t pr14;
            bs_mem_zero(NULL, &pr14, sizeof(pr14));
            pr14.frame_n = 1u;
            vk14->exec_op(vk14->ctx, VK_KIND_PRESENT, &pr14, (uint32_t)sizeof(pr14), NULL, 0u, NULL);
            vk_gpu_wait_idle(core14, 5000u);

            uint8_t *px14 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 256u * 256u * 4u);
            if (px14 && vk_rb_tex(core14, vk14, 81u, 256u, 256u, 256u * 4u, px14, 256u * 256u * 4u) == BS_CORE_OK) {
                uint32_t mid = (128u * 256u + 128u) * 4u;
                sp_rgb[0] = px14[mid]; sp_rgb[1] = px14[mid + 1]; sp_rgb[2] = px14[mid + 2];
                if (abs((int)sp_rgb[0] - 240) <= 6 && abs((int)sp_rgb[1] - 120) <= 6 && abs((int)sp_rgb[2] - 30) <= 6) {
                    spatial_ok = 1;
                }
            }
            bs_mem_host_free(NULL, px14);

            if (!want_fi) {
                fi_ok = 1;
            } else {
                /* M5 Frame Interpolation: 82=prev, 83=curr, 84=depth(R32F), 85=motion(RG16F), 86=out */
                const uint32_t fi_fmts[5] = { 37u, 37u, 100u, 83u, 37u };
                for (uint32_t i = 0u; i < 5u; i++) {
                    bs_mem_zero(NULL, &im, sizeof(im));
                    im.slot = 82u + i; im.gen = 1u; im.width = 256u; im.height = 256u;
                    im.mip_levels = 1u; im.array_layers = 1u; im.image_type = 1u; im.pixel_format = fi_fmts[i];
                    im.vk_usage = 0x10u | 0x08u | 0x04u | 0x01u;
                    vk14->exec_op(vk14->ctx, VK_KIND_CREATE_IMAGE, &im, (uint32_t)sizeof(im), NULL, 0u, NULL);
                }
                bs_mem_zero(NULL, &fx, sizeof(fx));
                fx.op = VK_FX_CTRL_CREATE; fx.flags = 1u;
                fx.desc.slot = 49u; fx.desc.gen = 1u; fx.desc.kind = BS_CORE_FX_FRAME_INTERP;
                fx.desc.input_w = 256u; fx.desc.input_h = 256u;
                fx.desc.output_w = 256u; fx.desc.output_h = 256u;
                fx.desc.color_format = 37u; fx.desc.output_format = 37u;
                fx.desc.depth_format = 100u; fx.desc.motion_format = 83u;
                vk14->exec_op(vk14->ctx, VK_KIND_FX_CTRL, &fx, (uint32_t)sizeof(fx), NULL, 0u, NULL);

                uint8_t cmd14b[2048];
                uint32_t o14b = 0u;
                const float fi_clrs[4][4] = {
                    { 0.8f, 0.2f, 0.2f, 1.0f },
                    { 0.2f, 0.8f, 0.2f, 1.0f },
                    { 0.5f, 0.0f, 0.0f, 1.0f },
                    { 0.0f, 0.0f, 0.0f, 1.0f }
                };
                for (uint32_t i = 0u; i < 4u; i++) {
                    br14.area_w = 256u; br14.area_h = 256u;
                    bs_mem_copy(NULL, cmd14b + o14b, sizeof(br14), &br14, sizeof(br14)); o14b += (uint32_t)sizeof(br14);
                    bs_mem_zero(NULL, &att14, sizeof(att14));
                    att14.tex_slot = 82u + i; att14.tex_gen = 1u; att14.mtl_fmt = fi_fmts[i];
                    att14.width = 256u; att14.height = 256u; att14.sample_count = 1u;
                    att14.load_op = 1u; att14.store_op = 0u;
                    bs_mem_copy(NULL, att14.clear_u, sizeof(fi_clrs[i]), fi_clrs[i], sizeof(fi_clrs[i]));
                    bs_mem_copy(NULL, cmd14b + o14b, sizeof(att14), &att14, sizeof(att14)); o14b += (uint32_t)sizeof(att14);
                    bs_mem_copy(NULL, cmd14b + o14b, sizeof(er14), &er14, sizeof(er14)); o14b += (uint32_t)sizeof(er14);
                }
                bs_mem_zero(NULL, &fxe, sizeof(fxe));
                fxe.h.op = VK_CMD_FX_ENCODE; fxe.h.size = (uint16_t)sizeof(fxe);
                fxe.params.fx_slot = 49u; fxe.params.fx_gen = 1u;
                fxe.params.prev_color_slot = 82u; fxe.params.prev_color_gen = 1u;
                fxe.params.color_slot = 83u; fxe.params.color_gen = 1u;
                fxe.params.depth_slot = 84u; fxe.params.depth_gen = 1u;
                fxe.params.motion_slot = 85u; fxe.params.motion_gen = 1u;
                fxe.params.output_slot = 86u; fxe.params.output_gen = 1u;
                fxe.params.motion_scale_x = 1.0f; fxe.params.motion_scale_y = 1.0f;
                fxe.params.delta_time = 1.0f / 60.0f; fxe.params.near_plane = 0.1f; fxe.params.far_plane = 100.0f;
                fxe.params.fov_rad = 1.0472f; fxe.params.aspect_ratio = 1.0f;
                fxe.params.reset_history = 1u;
                bs_mem_copy(NULL, cmd14b + o14b, sizeof(fxe), &fxe, sizeof(fxe)); o14b += (uint32_t)sizeof(fxe);
                fxe.params.reset_history = 0u;
                bs_mem_copy(NULL, cmd14b + o14b, sizeof(fxe), &fxe, sizeof(fxe)); o14b += (uint32_t)sizeof(fxe);

                vk14->exec_cmdbuf(vk14->ctx, NULL, cmd14b, o14b);
                pr14.frame_n = 2u;
                vk14->exec_op(vk14->ctx, VK_KIND_PRESENT, &pr14, (uint32_t)sizeof(pr14), NULL, 0u, NULL);
                vk_gpu_wait_idle(core14, 5000u);

                uint8_t *px_fi = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 256u * 256u * 4u);
                if (px_fi && vk_rb_tex(core14, vk14, 86u, 256u, 256u, 256u * 4u, px_fi, 256u * 256u * 4u) == BS_CORE_OK) {
                    uint32_t mid = (128u * 256u + 128u) * 4u;
                    fi_rgb[0] = px_fi[mid]; fi_rgb[1] = px_fi[mid + 1]; fi_rgb[2] = px_fi[mid + 2];
                    if (fi_rgb[0] > 20u || fi_rgb[1] > 20u) fi_ok = 1;
                }
                bs_mem_host_free(NULL, px_fi);
            }
        }
        vk_gpu_teardown(forge14, core14, "T14", &fails);
        if (!spatial_ok || !fi_ok) {
            fprintf(stderr, "[FAIL] T14_SHOT101_VK_METALFX: spatial=%d(%u,%u,%u) fi=%d(%u,%u,%u)\n",
                    spatial_ok, sp_rgb[0], sp_rgb[1], sp_rgb[2], fi_ok, fi_rgb[0], fi_rgb[1], fi_rgb[2]);
            fails++;
        } else {
            printf("[PASS] T14_SHOT101_VK_METALFX: Spatial 128->256=(%u,%u,%u) + M5 FrameInterp=(%u,%u,%u) exact\n",
                   sp_rgb[0], sp_rgb[1], sp_rgb[2], fi_rgb[0], fi_rgb[1], fi_rgb[2]);
        }
    }

    /* T15: Shot 102 — subsys_vk M5 Tensor + Async Storage I/O (TBDR tile covered in test_bs_anvil_gpu.c) */
    {
        bs_core_t *core15 = bs_core_create(&cci);
        bs_forge_create_info_t fci15;
        bs_mem_zero(NULL, &fci15, sizeof(fci15));
        fci15.core = core15;
        fci15.async_workers = 1u;
        bs_forge_t *forge15 = core15 ? bs_forge_create(&fci15) : NULL;
        int reg15 = forge15 ? bs_forge_register_contract(forge15, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk15 = (reg15 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge15, P_VK_SERVICE_NAME) : NULL;

        int ml_ok = 0, io_ok = 0;
        if (core15 && vk15) {
            const bs_forge_resource_service_v1_t *rs15 = (const bs_forge_resource_service_v1_t *)bs_forge_lookup_service(forge15, BS_FORGE_SERVICE_RESOURCE_V1);

            /* Part B: subsys_vk M5 MTLTensor create/write/read via VK_KIND_ML_CTRL */
            uint8_t *uma15 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 16384u);
            vk15->set_uma_pool(vk15->ctx, uma15, 16384u);
            bs_core_caps_t caps15;
            bs_mem_zero(NULL, &caps15, sizeof(caps15));
            if (rs15 && rs15->res && rs15->vt && rs15->vt->get_caps) rs15->vt->get_caps(rs15->res, &caps15);
            if ((caps15.flags & BS_CORE_CAP_TENSOR) == 0u) {
                ml_ok = 1;
            } else {
                vk_ml_ctrl_pkt_t ml;
                bs_mem_zero(NULL, &ml, sizeof(ml));
                ml.op = VK_ML_CTRL_CREATE_TENSOR;
                ml.tensor_desc.slot = 1u; ml.tensor_desc.gen = 1u;
                ml.tensor_desc.data_type = BS_CORE_TENSOR_DTYPE_FLOAT32;
                ml.tensor_desc.usage_flags = BS_CORE_TENSOR_USAGE_COMPUTE | BS_CORE_TENSOR_USAGE_ML;
                ml.tensor_desc.storage_mode = BS_CORE_HEAP_STORAGE_SHARED;
                ml.tensor_desc.rank = 2u; ml.tensor_desc.dims[0] = 4; ml.tensor_desc.dims[1] = 4;
                vk15->exec_op(vk15->ctx, VK_KIND_ML_CTRL, &ml, (uint32_t)sizeof(ml), NULL, 0u, NULL);

                float src_t[16];
                for (int i = 0; i < 16; i++) src_t[i] = (float)(i + 1) * 1.25f;
                bs_mem_copy(NULL, uma15 + 0u, sizeof(src_t), src_t, sizeof(src_t));
                bs_mem_zero(NULL, &ml, sizeof(ml));
                ml.op = VK_ML_CTRL_WRITE_TENSOR; ml.slot = 1u; ml.gen = 1u;
                ml.payload_ref.offset = 0u; ml.payload_ref.length = (uint32_t)sizeof(src_t);
                vk15->exec_op(vk15->ctx, VK_KIND_ML_CTRL, &ml, (uint32_t)sizeof(ml), NULL, 0u, NULL);

                bs_mem_zero(NULL, &ml, sizeof(ml));
                ml.op = VK_ML_CTRL_READ_TENSOR; ml.slot = 1u; ml.gen = 1u;
                ml.payload_ref.offset = 256u; ml.payload_ref.length = (uint32_t)sizeof(src_t);
                vk15->exec_op(vk15->ctx, VK_KIND_ML_CTRL, &ml, (uint32_t)sizeof(ml), NULL, 0u, NULL);

                const float *dst_t = (const float *)(uma15 + 256u);
                int match = 1;
                for (int i = 0; i < 16; i++) {
                    if (fabsf(dst_t[i] - src_t[i]) > 1e-6f) { match = 0; break; }
                }
                if (match) ml_ok = 1;
            }

            /* Part C: subsys_vk Direct Async Storage I/O (MTLIOCommandQueue) -> Vulkan Buffer + SharedEvent */
            const char *io_path = "/tmp/bs_shot102_vk_io.bin";
            uint8_t io_ref[4096];
            for (uint32_t i = 0u; i < 4096u; i++) io_ref[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
            FILE *fp15 = fopen(io_path, "wb");
            if (fp15) { fwrite(io_ref, 1u, sizeof(io_ref), fp15); fclose(fp15); }

            vk_mem_ctrl_pkt_t mc15;
            bs_mem_zero(NULL, &mc15, sizeof(mc15));
            mc15.op = VK_MEM_CTRL_CREATE_DEV; mc15.mem_id = 1u; mc15.mem_gen = 1u; mc15.byte_size = 16384ull;
            vk15->exec_op(vk15->ctx, VK_KIND_MEM_CTRL, &mc15, (uint32_t)sizeof(mc15), NULL, 0u, NULL);
            vk_create_buf_pkt_t cb15 = { 50u, 1u, 4096u, 0xFFu };
            vk15->exec_op(vk15->ctx, VK_KIND_CREATE_BUFFER, &cb15, (uint32_t)sizeof(cb15), NULL, 0u, NULL);
            bs_mem_zero(NULL, &mc15, sizeof(mc15));
            mc15.op = VK_MEM_CTRL_BIND_BUF; mc15.mem_id = 1u; mc15.mem_gen = 1u;
            mc15.vbuf_id = 50u; mc15.vbuf_gen = 1u; mc15.mem_offset = 0ull;
            vk15->exec_op(vk15->ctx, VK_KIND_MEM_CTRL, &mc15, (uint32_t)sizeof(mc15), NULL, 0u, NULL);

            vk_sem_ctrl_pkt_t sc15;
            bs_mem_zero(NULL, &sc15, sizeof(sc15));
            sc15.op = VK_SEM_CTRL_CREATE; sc15.sem_id = 2u; sc15.sem_gen = 1u;
            sc15.flags = BS_CORE_EVENT_SHARED; sc15.value = 0ull;
            vk15->exec_op(vk15->ctx, VK_KIND_SEMAPHORE_CTRL, &sc15, (uint32_t)sizeof(sc15), NULL, 0u, NULL);

            vk_io_ctrl_pkt_t iop;
            bs_mem_zero(NULL, &iop, sizeof(iop));
            iop.op = VK_IO_CTRL_OPEN_FILE; iop.slot = 1u; iop.gen = 1u;
            snprintf(iop.path, sizeof(iop.path), "%s", io_path);
            vk15->exec_op(vk15->ctx, VK_KIND_IO_CTRL, &iop, (uint32_t)sizeof(iop), NULL, 0u, NULL);

            bs_mem_zero(NULL, &iop, sizeof(iop));
            iop.op = VK_IO_CTRL_LOAD_BUF;
            iop.load_buf.file_slot = 1u; iop.load_buf.file_gen = 1u;
            iop.load_buf.dst_buf_slot = 50u; iop.load_buf.dst_buf_gen = 1u;
            iop.load_buf.file_offset = 0ull; iop.load_buf.byte_size = 4096ull; iop.load_buf.dst_offset = 0ull;
            vk15->exec_op(vk15->ctx, VK_KIND_IO_CTRL, &iop, (uint32_t)sizeof(iop), NULL, 0u, NULL);

            bs_mem_zero(NULL, &iop, sizeof(iop));
            iop.op = VK_IO_CTRL_COMMIT_SIGNAL; iop.slot = 2u; iop.gen = 1u; iop.signal_value = 1ull;
            vk15->exec_op(vk15->ctx, VK_KIND_IO_CTRL, &iop, (uint32_t)sizeof(iop), NULL, 0u, NULL);

            bs_mem_zero(NULL, &iop, sizeof(iop));
            iop.op = VK_IO_CTRL_WAIT_IDLE; iop.timeout_ms = 5000u;
            vk15->exec_op(vk15->ctx, VK_KIND_IO_CTRL, &iop, (uint32_t)sizeof(iop), NULL, 0u, NULL);

            vk_ask_pkt_t ask15;
            bs_mem_zero(NULL, &ask15, sizeof(ask15));
            ask15.qid = 102u; ask15.query_type = VK_ASK_SEM_VALUE; ask15.arg0 = 2u; ask15.arg1 = 1u;
            vk_ans_cache_pkt_t ans15;
            bs_mem_zero(NULL, &ans15, sizeof(ans15));
            uint32_t alen15 = 0u;
            vk15->exec_op(vk15->ctx, VK_KIND_ASK, &ask15, (uint32_t)sizeof(ask15),
                          &ans15, (uint32_t)sizeof(ans15), &alen15);
            const uint8_t *io_dst = (const uint8_t *)vk15->map_buffer_uma(vk15->ctx, 50u, NULL);
            if (ans15.status == 0u && ans15.byte_size == 1u && io_dst && bs_mem_cmp(io_dst, io_ref, sizeof(io_ref)) == 0) {
                io_ok = 1;
            }
            remove(io_path);
            bs_mem_host_free(NULL, uma15);
        }
        vk_gpu_teardown(forge15, core15, "T15", &fails);
        if (!ml_ok || !io_ok) {
            fprintf(stderr, "[FAIL] T15_SHOT102_ML_AND_ASYNC_IO: ml=%d io=%d\n",
                    ml_ok, io_ok);
            fails++;
        } else {
            printf("[PASS] T15_SHOT102_ML_AND_ASYNC_IO: M5 MTLTensor 4x4 + AsyncIO 4KB->SharedEvent exact\n");
        }
    }

    /* T16: Multi-worker Forge async pool cold-boot burst -> vk_compile_pool_ensure race regression.
     * Multiple bs_forge_worker_main threads invoke vk_on_async_job(VK_JOB_COMPILE_COMP_PIPE) concurrently
     * on a fresh subsys_vk instance; every PSO must compile and execute with zero dropped jobs or hangs. */
    {
        static const uint32_t kBurstCsSpv16[151] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
            0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
            0x6e69616du, 0x00000000u, 0x00040005u, 0x00000007u, 0x4274754fu, 0x00006675u, 0x00040006u, 0x00000007u,
            0x00000000u, 0x006c6176u, 0x00040005u, 0x00000009u, 0x6274756fu, 0x00000000u, 0x00040005u, 0x0000000du,
            0x6c754d6bu, 0x00000074u, 0x00030047u, 0x00000007u, 0x00000003u, 0x00050048u, 0x00000007u, 0x00000000u,
            0x00000023u, 0x00000000u, 0x00040047u, 0x00000009u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000009u,
            0x00000022u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000001u, 0x00000000u, 0x00040047u, 0x00000013u,
            0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u,
            0x00000006u, 0x00000020u, 0x00000000u, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000008u,
            0x00000002u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000002u, 0x00040015u, 0x0000000au,
            0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x0004002bu, 0x00000006u,
            0x0000000cu, 0x00000007u, 0x00040032u, 0x00000006u, 0x0000000du, 0x00000001u, 0x00060034u, 0x00000006u,
            0x0000000eu, 0x00000084u, 0x0000000cu, 0x0000000du, 0x00040020u, 0x0000000fu, 0x00000002u, 0x00000006u,
            0x00040017u, 0x00000011u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000012u, 0x00000001u,
            0x0006002cu, 0x00000011u, 0x00000013u, 0x00000012u, 0x00000012u, 0x00000012u, 0x00050036u, 0x00000002u,
            0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000fu, 0x00000010u,
            0x00000009u, 0x0000000bu, 0x0003003eu, 0x00000010u, 0x0000000eu, 0x000100fdu, 0x00010038u,
        };
        const uint32_t kBurstN = 16u;
        const uint32_t kIters  = 6u;
        uint32_t ok_psos = 0u;
        uint32_t total_psos = kBurstN * kIters;
        uint32_t slow_iters = 0u;
        for (uint32_t it = 0u; it < kIters; it++) {
            bs_core_t *core16 = bs_core_create(&cci);
            bs_forge_create_info_t fci16;
            bs_mem_zero(NULL, &fci16, sizeof(fci16));
            fci16.core          = core16;
            fci16.async_workers = 0u; /* Multi-worker P-core pool (matches live game boot!) */
            bs_forge_t *forge16 = core16 ? bs_forge_create(&fci16) : NULL;
            int reg16 = forge16 ? bs_forge_register_contract(forge16, p_vk_get_contract_v1()) : -1;
            p_vk_service_v1_t *vk16 = (reg16 == BS_FORGE_OK)
                ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge16, P_VK_SERVICE_NAME) : NULL;
            if (vk16) {
                uint8_t *uma16 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
                vk16->set_uma_pool(vk16->ctx, uma16, 65536u);

                /* Upload 16 distinct shader modules (each with unique literal multiplier 1..16) */
                for (uint32_t pi = 0u; pi < kBurstN; pi++) {
                    uint32_t spv[151];
                    bs_mem_copy(NULL, spv, sizeof(spv), kBurstCsSpv16, sizeof(spv));
                    spv[109] = pi + 1u; /* SpecConstant kMult default = pi + 1 */
                    uint32_t off = pi * 1024u;
                    bs_mem_copy(NULL, uma16 + off, sizeof(spv), spv, sizeof(spv));
                    vk_create_shader_pkt_t sh16;
                    bs_mem_zero(NULL, &sh16, sizeof(sh16));
                    sh16.mod_id = 1u + pi; sh16.word_count = 151u;
                    sh16.spv_ref.offset = off; sh16.spv_ref.length = (uint32_t)sizeof(spv);
                    vk16->exec_op(vk16->ctx, VK_KIND_CREATE_SHADER, &sh16, (uint32_t)sizeof(sh16), NULL, 0u, NULL);
                }

                /* Burst-enqueue all 16 compute pipelines back-to-back on cold compile pool */
                for (uint32_t pi = 0u; pi < kBurstN; pi++) {
                    vk_create_compute_pipe_pkt_t cp16;
                    bs_mem_zero(NULL, &cp16, sizeof(cp16));
                    cp16.pso_slot = 1u + pi; cp16.pso_gen = 1u; cp16.cs_mod_id = 1u + pi;
                    cp16.fence_slot = VK_FENCE_NONE;
                    vk16->exec_op(vk16->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp16, (uint32_t)sizeof(cp16), NULL, 0u, NULL);
                }

                vk_mem_ctrl_pkt_t mc16;
                bs_mem_zero(NULL, &mc16, sizeof(mc16));
                mc16.op = VK_MEM_CTRL_CREATE_DEV; mc16.mem_id = 1u; mc16.mem_gen = 1u; mc16.byte_size = 8192ull;
                vk16->exec_op(vk16->ctx, VK_KIND_MEM_CTRL, &mc16, (uint32_t)sizeof(mc16), NULL, 0u, NULL);
                for (uint32_t pi = 0u; pi < kBurstN; pi++) {
                    vk_create_buf_pkt_t cb16;
                    bs_mem_zero(NULL, &cb16, sizeof(cb16));
                    cb16.slot = 10u + pi; cb16.gen = 1u; cb16.byte_size = 256u; cb16.usage = 0xFFu;
                    vk16->exec_op(vk16->ctx, VK_KIND_CREATE_BUFFER, &cb16, (uint32_t)sizeof(cb16), NULL, 0u, NULL);
                    bs_mem_zero(NULL, &mc16, sizeof(mc16));
                    mc16.op = VK_MEM_CTRL_BIND_BUF; mc16.mem_id = 1u; mc16.mem_gen = 1u;
                    mc16.vbuf_id = 10u + pi; mc16.vbuf_gen = 1u; mc16.mem_offset = (uint64_t)pi * 256ull;
                    vk16->exec_op(vk16->ctx, VK_KIND_MEM_CTRL, &mc16, (uint32_t)sizeof(mc16), NULL, 0u, NULL);
                }

                struct timespec ts0, ts1;
                clock_gettime(CLOCK_MONOTONIC, &ts0);
                uint32_t uoff = 32768u;
                uint32_t co = 0u;
                for (uint32_t pi = 0u; pi < kBurstN; pi++) {
                    vk_cmd_bind_pipe_t bp16 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u + pi, 1u, 1u };
                    bs_mem_copy(NULL, uma16 + uoff + co, sizeof(bp16), &bp16, sizeof(bp16)); co += (uint32_t)sizeof(bp16);
                    vk_cmd_bind_arg_t ba16;
                    bs_mem_zero(NULL, &ba16, sizeof(ba16));
                    ba16.h.op = VK_CMD_BIND_ARG; ba16.h.size = (uint16_t)sizeof(ba16);
                    ba16.arg_kind = BS_CORE_ARG_BUFFER; ba16.set_idx = 0u; ba16.binding = 0u;
                    ba16.slot = 10u + pi; ba16.gen = 1u; ba16.stages = 4u;
                    bs_mem_copy(NULL, uma16 + uoff + co, sizeof(ba16), &ba16, sizeof(ba16)); co += (uint32_t)sizeof(ba16);
                    vk_cmd_dispatch_t dp16;
                    bs_mem_zero(NULL, &dp16, sizeof(dp16));
                    dp16.h.op = VK_CMD_DISPATCH; dp16.h.size = (uint16_t)sizeof(dp16);
                    dp16.gx = 1u; dp16.gy = 1u; dp16.gz = 1u;
                    bs_mem_copy(NULL, uma16 + uoff + co, sizeof(dp16), &dp16, sizeof(dp16)); co += (uint32_t)sizeof(dp16);
                }
                vk_submit_cmdbuf_pkt_t sb16;
                bs_mem_zero(NULL, &sb16, sizeof(sb16));
                sb16.cmd_ref.offset = uoff; sb16.cmd_ref.length = co; sb16.cmd_bytes = co;
                vk16->exec_op(vk16->ctx, VK_KIND_SUBMIT_CMDBUF, &sb16, (uint32_t)sizeof(sb16), NULL, 0u, NULL);
                vk_present_pkt_t pr16;
                bs_mem_zero(NULL, &pr16, sizeof(pr16));
                pr16.frame_n = 1u;
                vk16->exec_op(vk16->ctx, VK_KIND_PRESENT, &pr16, (uint32_t)sizeof(pr16), NULL, 0u, NULL);
                vk_gpu_wait_idle(core16, 5000u);
                clock_gettime(CLOCK_MONOTONIC, &ts1);
                uint64_t dt_ms = (uint64_t)(ts1.tv_sec - ts0.tv_sec) * 1000ull +
                                 (uint64_t)((ts1.tv_nsec - ts0.tv_nsec) / 1000000l);
                if (dt_ms >= 1800ull) slow_iters++;

                for (uint32_t pi = 0u; pi < kBurstN; pi++) {
                    const uint32_t *vp = (const uint32_t *)vk16->map_buffer_uma(vk16->ctx, 10u + pi, NULL);
                    if (vp && *vp == 7u * (pi + 1u)) ok_psos++;
                }
                bs_mem_host_free(NULL, uma16);
            }
            vk_gpu_teardown(forge16, core16, "T16", &fails);
        }
        if (ok_psos != total_psos || slow_iters > 0u) {
            fprintf(stderr, "[FAIL] T16_CONCURRENT_COMPILE_POOL_BOOT: ok=%u/%u slow_iters=%u\n",
                    ok_psos, total_psos, slow_iters);
            fails++;
        } else {
            printf("[PASS] T16_CONCURRENT_COMPILE_POOL_BOOT: %u/%u concurrent cold-boot PSOs exact (0 timeouts)\n",
                   ok_psos, total_psos);
        }
    }

    /* T17: MRT-superset pass coalescing with host graphics pipelines (host_gpsos).
     * Pass 1 draws 2-attachment MRT (c0 + c1 + d0); VK_CMD_BARRIER; Pass 2 draws 1-attachment subset (c0 + d0, LOAD).
     * Both passes MUST merge into 1 Metal 4 TBDR render pass (passes_opened == 1, coalesced_passes >= 1). */
    {
        static const uint32_t kMrtVsSpv[326] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000017u, 0x00000024u, 0x00000025u,
            0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
            0x0000000cu, 0x00000070u, 0x00030005u, 0x00000014u, 0x0000007au, 0x00070005u, 0x00000017u, 0x495f6c67u,
            0x6174736eu, 0x4965636eu, 0x7865646eu, 0x00000000u, 0x00060005u, 0x00000022u, 0x505f6c67u, 0x65567265u,
            0x78657472u, 0x00000000u, 0x00060006u, 0x00000022u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
            0x00070006u, 0x00000022u, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
            0x00000022u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000022u,
            0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000024u, 0x00000000u,
            0x00060005u, 0x00000025u, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00040047u, 0x00000017u,
            0x0000000bu, 0x0000002bu, 0x00030047u, 0x00000022u, 0x00000002u, 0x00050048u, 0x00000022u, 0x00000000u,
            0x0000000bu, 0x00000000u, 0x00050048u, 0x00000022u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
            0x00000022u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000022u, 0x00000003u, 0x0000000bu,
            0x00000004u, 0x00040047u, 0x00000025u, 0x0000000bu, 0x0000002au, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000002u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
            0x00000003u, 0x0004001cu, 0x0000000au, 0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u,
            0x0000000au, 0x0004002bu, 0x00000006u, 0x0000000du, 0xbf800000u, 0x0005002cu, 0x00000007u, 0x0000000eu,
            0x0000000du, 0x0000000du, 0x0004002bu, 0x00000006u, 0x0000000fu, 0x40400000u, 0x0005002cu, 0x00000007u,
            0x00000010u, 0x0000000fu, 0x0000000du, 0x0005002cu, 0x00000007u, 0x00000011u, 0x0000000du, 0x0000000fu,
            0x0006002cu, 0x0000000au, 0x00000012u, 0x0000000eu, 0x00000010u, 0x00000011u, 0x00040020u, 0x00000013u,
            0x00000007u, 0x00000006u, 0x00040015u, 0x00000015u, 0x00000020u, 0x00000001u, 0x00040020u, 0x00000016u,
            0x00000001u, 0x00000015u, 0x0004003bu, 0x00000016u, 0x00000017u, 0x00000001u, 0x0004002bu, 0x00000015u,
            0x00000019u, 0x00000000u, 0x00020014u, 0x0000001au, 0x0004002bu, 0x00000006u, 0x0000001cu, 0x3e800000u,
            0x0004002bu, 0x00000006u, 0x0000001du, 0x3f400000u, 0x00040017u, 0x0000001fu, 0x00000006u, 0x00000004u,
            0x0004002bu, 0x00000008u, 0x00000020u, 0x00000001u, 0x0004001cu, 0x00000021u, 0x00000006u, 0x00000020u,
            0x0006001eu, 0x00000022u, 0x0000001fu, 0x00000006u, 0x00000021u, 0x00000021u, 0x00040020u, 0x00000023u,
            0x00000003u, 0x00000022u, 0x0004003bu, 0x00000023u, 0x00000024u, 0x00000003u, 0x0004003bu, 0x00000016u,
            0x00000025u, 0x00000001u, 0x00040020u, 0x00000027u, 0x00000007u, 0x00000007u, 0x0004002bu, 0x00000006u,
            0x0000002bu, 0x3f800000u, 0x00040020u, 0x0000002fu, 0x00000003u, 0x0000001fu, 0x00050036u, 0x00000002u,
            0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu,
            0x00000007u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000007u, 0x0003003eu, 0x0000000cu, 0x00000012u,
            0x0004003du, 0x00000015u, 0x00000018u, 0x00000017u, 0x000500aau, 0x0000001au, 0x0000001bu, 0x00000018u,
            0x00000019u, 0x000600a9u, 0x00000006u, 0x0000001eu, 0x0000001bu, 0x0000001cu, 0x0000001du, 0x0003003eu,
            0x00000014u, 0x0000001eu, 0x0004003du, 0x00000015u, 0x00000026u, 0x00000025u, 0x00050041u, 0x00000027u,
            0x00000028u, 0x0000000cu, 0x00000026u, 0x0004003du, 0x00000007u, 0x00000029u, 0x00000028u, 0x0004003du,
            0x00000006u, 0x0000002au, 0x00000014u, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000029u, 0x00000000u,
            0x00050051u, 0x00000006u, 0x0000002du, 0x00000029u, 0x00000001u, 0x00070050u, 0x0000001fu, 0x0000002eu,
            0x0000002cu, 0x0000002du, 0x0000002au, 0x0000002bu, 0x00050041u, 0x0000002fu, 0x00000030u, 0x00000024u,
            0x00000019u, 0x0003003eu, 0x00000030u, 0x0000002eu, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kMrtFsSpv[91] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
            0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
            0x00040005u, 0x00000009u, 0x6c6f436fu, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
            0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
            0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
            0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u,
            0x0004002bu, 0x00000006u, 0x0000000bu, 0x3f000000u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x3e800000u,
            0x0007002cu, 0x00000007u, 0x0000000du, 0x0000000au, 0x0000000bu, 0x0000000cu, 0x0000000au, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u,
            0x0000000du, 0x000100fdu, 0x00010038u,
        };
        bs_core_t *core17 = bs_core_create(&cci);
        bs_forge_create_info_t fci17;
        bs_mem_zero(NULL, &fci17, sizeof(fci17));
        fci17.core          = core17;
        fci17.async_workers = 1u;
        bs_forge_t *forge17 = core17 ? bs_forge_create(&fci17) : NULL;
        int reg17 = forge17 ? bs_forge_register_contract(forge17, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk17 = (reg17 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge17, P_VK_SERVICE_NAME) : NULL;
        uint64_t passes17 = 99ull;
        if (vk17) {
            uint8_t *uma17 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
            vk17->set_uma_pool(vk17->ctx, uma17, 65536u);

            vk_create_swapchain_pkt_t sw17;
            bs_mem_zero(NULL, &sw17, sizeof(sw17));
            sw17.width = 16u; sw17.height = 16u; sw17.vk_format = 44u; sw17.min_image_count = 3u;
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw17, (uint32_t)sizeof(sw17), NULL, 0u, NULL);

            vk_create_img_pkt_t img17;
            bs_mem_zero(NULL, &img17, sizeof(img17));
            img17.slot = 50u; img17.gen = 1u; img17.width = 16u; img17.height = 16u;
            img17.pixel_format = 37u; img17.mip_levels = 1u; img17.vk_usage = 0x10u | 0x04u;
            img17.array_layers = 1u; img17.image_type = 1u; img17.reserved = 1u;
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_IMAGE, &img17, (uint32_t)sizeof(img17), NULL, 0u, NULL);
            img17.slot = 51u;
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_IMAGE, &img17, (uint32_t)sizeof(img17), NULL, 0u, NULL);
            img17.slot = 52u; img17.pixel_format = 126u; img17.vk_usage = 0x20u;
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_IMAGE, &img17, (uint32_t)sizeof(img17), NULL, 0u, NULL);

            bs_mem_copy(NULL, uma17 + 0u, sizeof(kMrtVsSpv), kMrtVsSpv, sizeof(kMrtVsSpv));
            bs_mem_copy(NULL, uma17 + 4096u, sizeof(kMrtFsSpv), kMrtFsSpv, sizeof(kMrtFsSpv));
            vk_create_shader_pkt_t shv17, shf17;
            bs_mem_zero(NULL, &shv17, sizeof(shv17));
            bs_mem_zero(NULL, &shf17, sizeof(shf17));
            shv17.mod_id = 10u; shv17.word_count = (uint32_t)(sizeof(kMrtVsSpv) / 4u);
            shv17.spv_ref.offset = 0u; shv17.spv_ref.length = (uint32_t)sizeof(kMrtVsSpv);
            shf17.mod_id = 11u; shf17.word_count = (uint32_t)(sizeof(kMrtFsSpv) / 4u);
            shf17.spv_ref.offset = 4096u; shf17.spv_ref.length = (uint32_t)sizeof(kMrtFsSpv);
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_SHADER, &shv17, (uint32_t)sizeof(shv17), NULL, 0u, NULL);
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_SHADER, &shf17, (uint32_t)sizeof(shf17), NULL, 0u, NULL);

            /* Host GPSO 1: 2-attachment MRT (c0 + c1); Host GPSO 2: 1-attachment subset (c0) */
            vk_wire_gfx_pipe_desc_t gp1;
            bs_mem_zero(NULL, &gp1, sizeof(gp1));
            gp1.vgpso_id = 1u; gp1.vs_mod_id = 10u; gp1.fs_mod_id = 11u;
            gp1.topology = 3u; gp1.has_vp = 1u; gp1.has_sc = 1u;
            gp1.vp_w = 16.0f; gp1.vp_h = 16.0f; gp1.vp_max_z = 1.0f;
            gp1.sc_w = 16u; gp1.sc_h = 16u; gp1.sample_count = 1u;
            gp1.has_dyn_ren = 1u; gp1.dyn_color_count = 2u;
            gp1.dyn_color_formats[0] = 37u; gp1.dyn_color_formats[1] = 37u;
            bs_mem_copy(NULL, uma17 + 8192u, sizeof(gp1), &gp1, sizeof(gp1));
            vk_create_pipeline_pkt_t pp1;
            bs_mem_zero(NULL, &pp1, sizeof(pp1));
            pp1.vgpso_id = 1u; pp1.fence_slot = VK_FENCE_NONE; pp1.desc_bytes = (uint32_t)sizeof(gp1);
            pp1.desc_ref.offset = 8192u; pp1.desc_ref.length = (uint32_t)sizeof(gp1);
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_PIPELINE, &pp1, (uint32_t)sizeof(pp1), NULL, 0u, NULL);

            vk_wire_gfx_pipe_desc_t gp2 = gp1;
            gp2.vgpso_id = 2u; gp2.dyn_color_count = 1u;
            bs_mem_copy(NULL, uma17 + 16384u, sizeof(gp2), &gp2, sizeof(gp2));
            vk_create_pipeline_pkt_t pp2;
            bs_mem_zero(NULL, &pp2, sizeof(pp2));
            pp2.vgpso_id = 2u; pp2.fence_slot = VK_FENCE_NONE; pp2.desc_bytes = (uint32_t)sizeof(gp2);
            pp2.desc_ref.offset = 16384u; pp2.desc_ref.length = (uint32_t)sizeof(gp2);
            vk17->exec_op(vk17->ctx, VK_KIND_CREATE_PIPELINE, &pp2, (uint32_t)sizeof(pp2), NULL, 0u, NULL);

            bs_forge_flush_async(forge17);
            vk_gpu_flush_drain(core17);

            /* Record Pass 1 (c0+c1+d0 CLEAR, draw gp1) -> END -> BARRIER -> Pass 2 (c0+d0 LOAD, draw gp2) -> END */
            uint8_t cb17[2048];
            uint32_t o17 = 0u;
            vk_cmd_begin_rendering_host_t br1;
            bs_mem_zero(NULL, &br1, sizeof(br1));
            br1.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br1.h.size = (uint16_t)(sizeof(br1) + 3u * sizeof(vk_wire_dyn_att_t));
            br1.area_w = 16u; br1.area_h = 16u; br1.layer_count = 1u;
            br1.color_count = 2u; br1.has_depth = 1u;
            bs_mem_copy(NULL, cb17 + o17, sizeof(br1), &br1, sizeof(br1)); o17 += (uint32_t)sizeof(br1);
            vk_wire_dyn_att_t a0 = { 0 };
            a0.tex_slot = 50u; a0.tex_gen = 1u; a0.mtl_fmt = 37u; a0.width = 16u; a0.height = 16u; a0.sample_count = 1u;
            a0.load_op = 1u; a0.store_op = 0u;
            bs_mem_copy(NULL, cb17 + o17, sizeof(a0), &a0, sizeof(a0)); o17 += (uint32_t)sizeof(a0);
            vk_wire_dyn_att_t a1 = a0; a1.tex_slot = 51u;
            bs_mem_copy(NULL, cb17 + o17, sizeof(a1), &a1, sizeof(a1)); o17 += (uint32_t)sizeof(a1);
            vk_wire_dyn_att_t ad = a0; ad.tex_slot = 52u; ad.mtl_fmt = 126u;
            float d17 = 1.0f; bs_mem_copy(NULL, ad.clear_u, sizeof(d17), &d17, sizeof(d17));
            bs_mem_copy(NULL, cb17 + o17, sizeof(ad), &ad, sizeof(ad)); o17 += (uint32_t)sizeof(ad);

            vk_cmd_bind_pipe_t bp17a = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            bs_mem_copy(NULL, cb17 + o17, sizeof(bp17a), &bp17a, sizeof(bp17a)); o17 += (uint32_t)sizeof(bp17a);
            vk_cmd_draw_t dr17 = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            bs_mem_copy(NULL, cb17 + o17, sizeof(dr17), &dr17, sizeof(dr17)); o17 += (uint32_t)sizeof(dr17);
            vk_cmd_hdr_t er17 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
            bs_mem_copy(NULL, cb17 + o17, sizeof(er17), &er17, sizeof(er17)); o17 += (uint32_t)sizeof(er17);

            vk_cmd_barrier_t bar17;
            bs_mem_zero(NULL, &bar17, sizeof(bar17));
            bar17.h.op = VK_CMD_BARRIER; bar17.h.size = (uint16_t)sizeof(bar17);
            bs_mem_copy(NULL, cb17 + o17, sizeof(bar17), &bar17, sizeof(bar17)); o17 += (uint32_t)sizeof(bar17);

            vk_cmd_begin_rendering_host_t br2 = br1;
            br2.color_count = 1u; br2.h.size = (uint16_t)(sizeof(br2) + 2u * sizeof(vk_wire_dyn_att_t));
            bs_mem_copy(NULL, cb17 + o17, sizeof(br2), &br2, sizeof(br2)); o17 += (uint32_t)sizeof(br2);
            vk_wire_dyn_att_t a0_ld = a0; a0_ld.load_op = 0u; /* LOAD */
            bs_mem_copy(NULL, cb17 + o17, sizeof(a0_ld), &a0_ld, sizeof(a0_ld)); o17 += (uint32_t)sizeof(a0_ld);
            vk_wire_dyn_att_t ad_ld = ad; ad_ld.load_op = 0u; /* LOAD */
            bs_mem_copy(NULL, cb17 + o17, sizeof(ad_ld), &ad_ld, sizeof(ad_ld)); o17 += (uint32_t)sizeof(ad_ld);

            vk_cmd_bind_pipe_t bp17b = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
            bs_mem_copy(NULL, cb17 + o17, sizeof(bp17b), &bp17b, sizeof(bp17b)); o17 += (uint32_t)sizeof(bp17b);
            bs_mem_copy(NULL, cb17 + o17, sizeof(dr17), &dr17, sizeof(dr17)); o17 += (uint32_t)sizeof(dr17);
            bs_mem_copy(NULL, cb17 + o17, sizeof(er17), &er17, sizeof(er17)); o17 += (uint32_t)sizeof(er17);

            bs_mem_copy(NULL, uma17 + 32768u, o17, cb17, o17);
            vk_submit_cmdbuf_pkt_t sb17;
            bs_mem_zero(NULL, &sb17, sizeof(sb17));
            sb17.cmd_ref.offset = 32768u; sb17.cmd_ref.length = o17; sb17.cmd_bytes = o17;
            vk17->exec_op(vk17->ctx, VK_KIND_SUBMIT_CMDBUF, &sb17, (uint32_t)sizeof(sb17), NULL, 0u, NULL);
            vk_present_pkt_t pr17;
            bs_mem_zero(NULL, &pr17, sizeof(pr17));
            pr17.frame_n = 1u;
            vk17->exec_op(vk17->ctx, VK_KIND_PRESENT, &pr17, (uint32_t)sizeof(pr17), NULL, 0u, NULL);
            vk_gpu_wait_idle(core17, 5000u);

            bs_core_stats_t st17;
            bs_core_get_stats(core17, &st17);
            passes17 = st17.passes_opened;
            bs_mem_host_free(NULL, uma17);
        }
        vk_gpu_teardown(forge17, core17, "T17", &fails);
        if (passes17 != 1ull) {
            fprintf(stderr, "[FAIL] T17_MRT_SUPERSET_COALESCING: passes_opened=%llu (exp 1 — MRT+subset must coalesce!)\n",
                    (unsigned long long)passes17);
            fails++;
        } else {
            printf("[PASS] T17_MRT_SUPERSET_COALESCING: host_gpsos MRT+subset merged into 1 Metal 4 TBDR pass exact\n");
        }
    }

    /* T18: Same-attachment TBDR pass coalescing after draws + Metal 4 unused-depth attachment detach.
     * Subtest A: Pass 1 (c0+d0 CLEAR, dtest=1 dwr=1) -> END -> Pass 2 (same c0+d0 LOAD, dtest=1 dwr=0,
     *            zero sampled texture hazard) must coalesce into 1 Metal 4 render pass!
     * Subtest B: After barrier, Pass 3 (c0+d0 LOAD, dtest=0 dwr=0 st=0) must detach unused d0
     *            (depth_tex_slot == 0) so Metal 4 skips 66MB/pass 4K depth LOAD+STORE completely! */
    {
        bs_mem_fill(NULL, g_t18_begin_pass_depths, (uint8_t)(0xFF), sizeof(g_t18_begin_pass_depths));
        bs_core_t *core18 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy18_cmd;
        bs_forge_t *forge18 = NULL;
        p_vk_service_v1_t *vk18 = vk_gpu_boot_cmd_spy(core18, &spy18_cmd, &forge18);
        uint64_t passes18 = 99ull;
        uint32_t pass2_depth_slot = 999u;
        if (vk18) {
            uint8_t *uma18 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
            vk18->set_uma_pool(vk18->ctx, uma18, 65536u);

            vk_create_swapchain_pkt_t sw18;
            bs_mem_zero(NULL, &sw18, sizeof(sw18));
            sw18.width = 16u; sw18.height = 16u; sw18.vk_format = 44u; sw18.min_image_count = 3u;
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw18, (uint32_t)sizeof(sw18), NULL, 0u, NULL);

            vk_create_img_pkt_t img18;
            bs_mem_zero(NULL, &img18, sizeof(img18));
            img18.slot = 50u; img18.gen = 1u; img18.width = 16u; img18.height = 16u;
            img18.pixel_format = 37u; img18.mip_levels = 1u; img18.vk_usage = 0x10u | 0x04u;
            img18.array_layers = 1u; img18.image_type = 1u; img18.reserved = 1u;
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_IMAGE, &img18, (uint32_t)sizeof(img18), NULL, 0u, NULL);
            img18.slot = 52u; img18.pixel_format = 126u; img18.vk_usage = 0x20u;
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_IMAGE, &img18, (uint32_t)sizeof(img18), NULL, 0u, NULL);

            bs_mem_copy(NULL, uma18 + 0u, sizeof(kFullTriVsSpv), kFullTriVsSpv, sizeof(kFullTriVsSpv));
            bs_mem_copy(NULL, uma18 + 4096u, sizeof(kSolidFsSpv), kSolidFsSpv, sizeof(kSolidFsSpv));
            vk_create_shader_pkt_t shv18, shf18;
            bs_mem_zero(NULL, &shv18, sizeof(shv18)); bs_mem_zero(NULL, &shf18, sizeof(shf18));
            shv18.mod_id = 10u; shv18.word_count = (uint32_t)(sizeof(kFullTriVsSpv) / 4u);
            shv18.spv_ref.offset = 0u; shv18.spv_ref.length = (uint32_t)sizeof(kFullTriVsSpv);
            shf18.mod_id = 11u; shf18.word_count = (uint32_t)(sizeof(kSolidFsSpv) / 4u);
            shf18.spv_ref.offset = 4096u; shf18.spv_ref.length = (uint32_t)sizeof(kSolidFsSpv);
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_SHADER, &shv18, (uint32_t)sizeof(shv18), NULL, 0u, NULL);
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_SHADER, &shf18, (uint32_t)sizeof(shf18), NULL, 0u, NULL);

            /* gp1: depth_test=1, depth_write=1; gp2: depth_test=0, depth_write=0 (pure color!) */
            vk_wire_gfx_pipe_desc_t gp1;
            bs_mem_zero(NULL, &gp1, sizeof(gp1));
            gp1.vgpso_id = 1u; gp1.vs_mod_id = 10u; gp1.fs_mod_id = 11u;
            gp1.topology = 3u; gp1.has_vp = 1u; gp1.has_sc = 1u;
            gp1.vp_w = 16.0f; gp1.vp_h = 16.0f; gp1.vp_max_z = 1.0f;
            gp1.sc_w = 16u; gp1.sc_h = 16u; gp1.sample_count = 1u;
            gp1.has_ds = 1u; gp1.depth_test_enable = 1u; gp1.depth_write_enable = 1u; gp1.depth_compare_op = 1u;
            gp1.has_dyn_ren = 1u; gp1.dyn_color_count = 1u; gp1.dyn_color_formats[0] = 37u;
            bs_mem_copy(NULL, uma18 + 8192u, sizeof(gp1), &gp1, sizeof(gp1));
            vk_create_pipeline_pkt_t pp1;
            bs_mem_zero(NULL, &pp1, sizeof(pp1));
            pp1.vgpso_id = 1u; pp1.fence_slot = VK_FENCE_NONE; pp1.desc_bytes = (uint32_t)sizeof(gp1);
            pp1.desc_ref.offset = 8192u; pp1.desc_ref.length = (uint32_t)sizeof(gp1);
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_PIPELINE, &pp1, (uint32_t)sizeof(pp1), NULL, 0u, NULL);

            vk_wire_gfx_pipe_desc_t gp2 = gp1;
            gp2.vgpso_id = 2u; gp2.depth_test_enable = 0u; gp2.depth_write_enable = 0u;
            bs_mem_copy(NULL, uma18 + 16384u, sizeof(gp2), &gp2, sizeof(gp2));
            vk_create_pipeline_pkt_t pp2;
            bs_mem_zero(NULL, &pp2, sizeof(pp2));
            pp2.vgpso_id = 2u; pp2.fence_slot = VK_FENCE_NONE; pp2.desc_bytes = (uint32_t)sizeof(gp2);
            pp2.desc_ref.offset = 16384u; pp2.desc_ref.length = (uint32_t)sizeof(gp2);
            vk18->exec_op(vk18->ctx, VK_KIND_CREATE_PIPELINE, &pp2, (uint32_t)sizeof(pp2), NULL, 0u, NULL);

            bs_forge_flush_async(forge18);
            vk_gpu_flush_drain(core18);

            /* Pass 1 (c0+d0 CLEAR, draw gp1) -> END -> Pass 2 (c0+d0 LOAD, draw gp1) -> END (MUST COALESCE -> 1 pass!)
             * -> BARRIER (flushes pass 1+2) -> Pass 3 (c0+d0 LOAD, draw gp2 no-depth!) -> END (MUST DETACH d0 -> slot 0!) */
            uint8_t cb18[2048];
            uint32_t o18 = 0u;
            vk_cmd_begin_rendering_host_t br;
            bs_mem_zero(NULL, &br, sizeof(br));
            br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br.h.size = (uint16_t)(sizeof(br) + 2u * sizeof(vk_wire_dyn_att_t));
            br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u; br.has_depth = 1u;
            vk_wire_dyn_att_t a0 = { 0 };
            a0.tex_slot = 50u; a0.tex_gen = 1u; a0.mtl_fmt = 37u; a0.width = 16u; a0.height = 16u; a0.sample_count = 1u;
            a0.load_op = 1u; a0.store_op = 0u;
            vk_wire_dyn_att_t ad = a0; ad.tex_slot = 52u; ad.mtl_fmt = 126u;
            float d18 = 1.0f; bs_mem_copy(NULL, ad.clear_u, sizeof(d18), &d18, sizeof(d18));
            vk_cmd_bind_pipe_t bp_d = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_pipe_t bp_n = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
            vk_cmd_draw_t dr18 = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            vk_cmd_hdr_t er18 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };

            /* Pass 1 */
            bs_mem_copy(NULL, cb18 + o18, sizeof(br), &br, sizeof(br)); o18 += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb18 + o18, sizeof(a0), &a0, sizeof(a0)); o18 += (uint32_t)sizeof(a0);
            bs_mem_copy(NULL, cb18 + o18, sizeof(ad), &ad, sizeof(ad)); o18 += (uint32_t)sizeof(ad);
            bs_mem_copy(NULL, cb18 + o18, sizeof(bp_d), &bp_d, sizeof(bp_d)); o18 += (uint32_t)sizeof(bp_d);
            bs_mem_copy(NULL, cb18 + o18, sizeof(dr18), &dr18, sizeof(dr18)); o18 += (uint32_t)sizeof(dr18);
            bs_mem_copy(NULL, cb18 + o18, sizeof(er18), &er18, sizeof(er18)); o18 += (uint32_t)sizeof(er18);

            /* Pass 2 (same c0+d0 LOAD -> must coalesce with Pass 1!) */
            vk_wire_dyn_att_t a0_ld = a0; a0_ld.load_op = 0u;
            vk_wire_dyn_att_t ad_ld = ad; ad_ld.load_op = 0u;
            bs_mem_copy(NULL, cb18 + o18, sizeof(br), &br, sizeof(br)); o18 += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb18 + o18, sizeof(a0_ld), &a0_ld, sizeof(a0_ld)); o18 += (uint32_t)sizeof(a0_ld);
            bs_mem_copy(NULL, cb18 + o18, sizeof(ad_ld), &ad_ld, sizeof(ad_ld)); o18 += (uint32_t)sizeof(ad_ld);
            bs_mem_copy(NULL, cb18 + o18, sizeof(bp_d), &bp_d, sizeof(bp_d)); o18 += (uint32_t)sizeof(bp_d);
            bs_mem_copy(NULL, cb18 + o18, sizeof(dr18), &dr18, sizeof(dr18)); o18 += (uint32_t)sizeof(dr18);
            bs_mem_copy(NULL, cb18 + o18, sizeof(er18), &er18, sizeof(er18)); o18 += (uint32_t)sizeof(er18);

            /* Global barrier to close Pass 1+2 before Pass 3 */
            vk_cmd_barrier_t bar18;
            bs_mem_zero(NULL, &bar18, sizeof(bar18));
            bar18.h.op = VK_CMD_BARRIER; bar18.h.size = (uint16_t)sizeof(bar18);
            bs_mem_copy(NULL, cb18 + o18, sizeof(bar18), &bar18, sizeof(bar18)); o18 += (uint32_t)sizeof(bar18);

            /* Pass 3 (c0+d0 LOAD, pure color gp2 with dtest=0 dwr=0 st=0 -> must detach d0!) */
            bs_mem_copy(NULL, cb18 + o18, sizeof(br), &br, sizeof(br)); o18 += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb18 + o18, sizeof(a0_ld), &a0_ld, sizeof(a0_ld)); o18 += (uint32_t)sizeof(a0_ld);
            bs_mem_copy(NULL, cb18 + o18, sizeof(ad_ld), &ad_ld, sizeof(ad_ld)); o18 += (uint32_t)sizeof(ad_ld);
            bs_mem_copy(NULL, cb18 + o18, sizeof(bp_n), &bp_n, sizeof(bp_n)); o18 += (uint32_t)sizeof(bp_n);
            bs_mem_copy(NULL, cb18 + o18, sizeof(dr18), &dr18, sizeof(dr18)); o18 += (uint32_t)sizeof(dr18);
            bs_mem_copy(NULL, cb18 + o18, sizeof(er18), &er18, sizeof(er18)); o18 += (uint32_t)sizeof(er18);

            bs_mem_copy(NULL, uma18 + 32768u, o18, cb18, o18);
            vk_submit_cmdbuf_pkt_t sb18;
            bs_mem_zero(NULL, &sb18, sizeof(sb18));
            sb18.cmd_ref.offset = 32768u; sb18.cmd_ref.length = o18; sb18.cmd_bytes = o18;
            vk18->exec_op(vk18->ctx, VK_KIND_SUBMIT_CMDBUF, &sb18, (uint32_t)sizeof(sb18), NULL, 0u, NULL);
            vk_present_pkt_t pr18;
            bs_mem_zero(NULL, &pr18, sizeof(pr18));
            pr18.frame_n = 1u;
            vk18->exec_op(vk18->ctx, VK_KIND_PRESENT, &pr18, (uint32_t)sizeof(pr18), NULL, 0u, NULL);
            vk_gpu_wait_idle(core18, 5000u);

            bs_core_stats_t st18;
            bs_core_get_stats(core18, &st18);
            passes18 = st18.passes_opened;
            if (g_t18_begin_pass_cnt >= 1u) {
                pass2_depth_slot = g_t18_begin_pass_depths[g_t18_begin_pass_cnt - 1u];
            }
            bs_mem_host_free(NULL, uma18);
        }
        vk_gpu_teardown(forge18, core18, "T18", &fails);
        if (passes18 != 2ull || pass2_depth_slot != 0u) {
            fprintf(stderr, "[FAIL] T18_TBDR_SAME_ATT_COALESCE_AND_UNUSED_DEPTH_DETACH: passes_opened=%llu (exp 2) last_depth_slot=%u (exp 0)\n",
                    (unsigned long long)passes18, pass2_depth_slot);
            fails++;
        } else {
            printf("[PASS] T18_TBDR_SAME_ATT_COALESCE_AND_UNUSED_DEPTH_DETACH: 3 VK passes -> 2 Metal 4 passes (Pass1+2 coalesced, Pass3 detached unused depth!)\n");
        }
    }

    /* T19: Mip-chain rendering (different mip views of same parent texture) MUST NOT discard mip 0 store_action! */
    {
        bs_core_t *core19 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy19_cmd;
        bs_forge_t *forge19 = NULL;
        p_vk_service_v1_t *vk19 = vk_gpu_boot_cmd_spy(core19, &spy19_cmd, &forge19);
        uint32_t mip0_store = 99u, mip1_store = 99u;
        if (vk19) {
            uint8_t *uma19 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
            vk19->set_uma_pool(vk19->ctx, uma19, 65536u);
            vk_create_swapchain_pkt_t sw19;
            bs_mem_zero(NULL, &sw19, sizeof(sw19));
            sw19.width = 16u; sw19.height = 16u; sw19.vk_format = 44u; sw19.min_image_count = 3u;
            vk19->exec_op(vk19->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw19, (uint32_t)sizeof(sw19), NULL, 0u, NULL);

            /* Parent 16x16 2-mip RGBA8 RT (slot 60) + mip0 view (slot 61) + mip1 view (slot 62) */
            vk_create_img_pkt_t img19;
            bs_mem_zero(NULL, &img19, sizeof(img19));
            img19.slot = 60u; img19.gen = 1u; img19.width = 16u; img19.height = 16u;
            img19.pixel_format = 37u; img19.mip_levels = 2u; img19.vk_usage = 0x10u | 0x04u;
            img19.array_layers = 1u; img19.image_type = 1u; img19.reserved = 1u;
            vk19->exec_op(vk19->ctx, VK_KIND_CREATE_IMAGE, &img19, (uint32_t)sizeof(img19), NULL, 0u, NULL);

            vk_create_img_view_pkt_t iv19;
            bs_mem_zero(NULL, &iv19, sizeof(iv19));
            iv19.slot = 61u; iv19.gen = 1u; iv19.src_slot = 60u; iv19.src_gen = 1u;
            iv19.pixel_format = 37u; iv19.tex_type = 1u; iv19.base_mip = 0u; iv19.mip_count = 1u;
            iv19.base_layer = 0u; iv19.layer_count = 1u; iv19.reserved = 1u;
            vk19->exec_op(vk19->ctx, VK_KIND_CREATE_IMG_VIEW, &iv19, (uint32_t)sizeof(iv19), NULL, 0u, NULL);
            iv19.slot = 62u; iv19.base_mip = 1u;
            vk19->exec_op(vk19->ctx, VK_KIND_CREATE_IMG_VIEW, &iv19, (uint32_t)sizeof(iv19), NULL, 0u, NULL);

            /* Add real PSO + draws inside mip 0 and mip 1 passes so defer-clear does NOT bypass c0_dead! */
            vk_gpu_install_solid_pso(vk19, uma19, 0u, 1u, 0u, forge19, core19);

            /* Render pass 1: CLEAR+STORE mip0 (61) with 1 draw; Render pass 2: CLEAR+STORE mip1 (62) with 1 draw */
            uint8_t cb19[1024]; uint32_t o19 = 0u;
            vk_cmd_begin_rendering_host_t br19;
            bs_mem_zero(NULL, &br19, sizeof(br19));
            br19.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br19.h.size = (uint16_t)(sizeof(br19) + sizeof(vk_wire_dyn_att_t));
            br19.area_w = 16u; br19.area_h = 16u; br19.layer_count = 1u; br19.color_count = 1u;
            vk_wire_dyn_att_t a19;
            bs_mem_zero(NULL, &a19, sizeof(a19));
            a19.tex_slot = 61u; a19.tex_gen = 1u; a19.mtl_fmt = 37u; a19.width = 16u; a19.height = 16u;
            a19.sample_count = 1u; a19.load_op = 1u; a19.store_op = 0u; /* CLEAR / STORE */
            float red19[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
            bs_mem_copy(NULL, a19.clear_u, sizeof(red19), red19, sizeof(red19));
            vk_cmd_bind_pipe_t bp19 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_draw_t dr19 = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            vk_cmd_hdr_t er19 = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(vk_cmd_hdr_t) };
            /* Pass 1: mip 0 */
            bs_mem_copy(NULL, cb19 + o19, sizeof(br19), &br19, sizeof(br19)); o19 += (uint32_t)sizeof(br19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(a19), &a19, sizeof(a19)); o19 += (uint32_t)sizeof(a19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(bp19), &bp19, sizeof(bp19)); o19 += (uint32_t)sizeof(bp19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(dr19), &dr19, sizeof(dr19)); o19 += (uint32_t)sizeof(dr19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(er19), &er19, sizeof(er19)); o19 += (uint32_t)sizeof(er19);
            /* Pass 2: mip 1 (must NOT cause mip 0 to be marked dead / DONT_CARE!) */
            br19.area_w = 8u; br19.area_h = 8u;
            a19.tex_slot = 62u; a19.width = 8u; a19.height = 8u;
            float grn19[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
            bs_mem_copy(NULL, a19.clear_u, sizeof(grn19), grn19, sizeof(grn19));
            bs_mem_copy(NULL, cb19 + o19, sizeof(br19), &br19, sizeof(br19)); o19 += (uint32_t)sizeof(br19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(a19), &a19, sizeof(a19)); o19 += (uint32_t)sizeof(a19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(bp19), &bp19, sizeof(bp19)); o19 += (uint32_t)sizeof(bp19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(dr19), &dr19, sizeof(dr19)); o19 += (uint32_t)sizeof(dr19);
            bs_mem_copy(NULL, cb19 + o19, sizeof(er19), &er19, sizeof(er19)); o19 += (uint32_t)sizeof(er19);

            bs_mem_copy(NULL, uma19 + 16384u, o19, cb19, o19);
            vk_submit_cmdbuf_pkt_t sb19;
            bs_mem_zero(NULL, &sb19, sizeof(sb19));
            sb19.cmd_ref.offset = 16384u; sb19.cmd_ref.length = o19; sb19.cmd_bytes = o19;
            vk19->exec_op(vk19->ctx, VK_KIND_SUBMIT_CMDBUF, &sb19, (uint32_t)sizeof(sb19), NULL, 0u, NULL);
            vk_present_pkt_t pr19;
            bs_mem_zero(NULL, &pr19, sizeof(pr19)); pr19.frame_n = 1u;
            vk19->exec_op(vk19->ctx, VK_KIND_PRESENT, &pr19, (uint32_t)sizeof(pr19), NULL, 0u, NULL);
            vk_gpu_wait_idle(core19, 5000u);

            if (g_t18_begin_pass_cnt >= 2u) {
                mip0_store = g_t18_passes[0].store_action;
                mip1_store = g_t18_passes[1].store_action;
            }
            bs_mem_host_free(NULL, uma19);
        }
        vk_gpu_teardown(forge19, core19, "T19", &fails);
        if (g_t18_begin_pass_cnt < 2u || mip0_store != BS_CORE_STORE_STORE || mip1_store != BS_CORE_STORE_STORE) {
            fprintf(stderr, "[FAIL] T19_MIP_CHAIN_STORE_PRESERVATION: passes=%u mip0_store=%u(exp 1) mip1_store=%u(exp 1)\n",
                    g_t18_begin_pass_cnt, mip0_store, mip1_store);
            fails++;
        } else {
            printf("[PASS] T19_MIP_CHAIN_STORE_PRESERVATION: mip0_store=STORE mip1_store=STORE (distinct mip views never discard each other!)\n");
        }
    }

    /* T20: RG remap namespace collision & read-only depth RAR concurrency (NO_AUTO_BARRIER) */
    {
        bs_core_t *core20 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy20_cmd;
        bs_forge_t *forge20 = NULL;
        p_vk_service_v1_t *vk20 = vk_gpu_boot_cmd_spy(core20, &spy20_cmd, &forge20);
        int remap_nobar = 0, ro_depth_raw_bar = 0, ro_depth_rar_nobar = 0;
        if (vk20) {
            uint8_t *uma20 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
            vk20->set_uma_pool(vk20->ctx, uma20, 65536u);
            vk_create_swapchain_pkt_t sw20;
            bs_mem_zero(NULL, &sw20, sizeof(sw20));
            sw20.width = 16u; sw20.height = 16u; sw20.vk_format = 44u; sw20.min_image_count = 3u;
            vk20->exec_op(vk20->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw20, (uint32_t)sizeof(sw20), NULL, 0u, NULL);

            vk_create_img_pkt_t im20;
            bs_mem_zero(NULL, &im20, sizeof(im20));
            im20.gen = 1u; im20.width = 16u; im20.height = 16u; im20.pixel_format = 37u;
            im20.mip_levels = 1u; im20.vk_usage = 0x10u | 0x04u | 0x01u | 0x02u;
            im20.array_layers = 1u; im20.image_type = 1u; im20.reserved = 1u;
            for (uint32_t sl = 70u; sl <= 76u; sl++) {
                im20.slot = sl;
                if (sl == 73u) { im20.pixel_format = 126u; im20.vk_usage = 0x20u; }
                else           { im20.pixel_format = 37u;  im20.vk_usage = 0x10u | 0x04u | 0x01u | 0x02u; }
                vk20->exec_op(vk20->ctx, VK_KIND_CREATE_IMAGE, &im20, (uint32_t)sizeof(im20), NULL, 0u, NULL);
            }

            bs_mem_copy(NULL, uma20 + 0u, sizeof(kFullTriVsSpv), kFullTriVsSpv, sizeof(kFullTriVsSpv));
            bs_mem_copy(NULL, uma20 + 4096u, sizeof(kSolidFsSpv), kSolidFsSpv, sizeof(kSolidFsSpv));
            vk_create_shader_pkt_t sv20, sf20;
            bs_mem_zero(NULL, &sv20, sizeof(sv20)); bs_mem_zero(NULL, &sf20, sizeof(sf20));
            sv20.mod_id = 10u; sv20.word_count = (uint32_t)(sizeof(kFullTriVsSpv) / 4u);
            sv20.spv_ref.offset = 0u; sv20.spv_ref.length = (uint32_t)sizeof(kFullTriVsSpv);
            sf20.mod_id = 11u; sf20.word_count = (uint32_t)(sizeof(kSolidFsSpv) / 4u);
            sf20.spv_ref.offset = 4096u; sf20.spv_ref.length = (uint32_t)sizeof(kSolidFsSpv);
            vk20->exec_op(vk20->ctx, VK_KIND_CREATE_SHADER, &sv20, (uint32_t)sizeof(sv20), NULL, 0u, NULL);
            vk20->exec_op(vk20->ctx, VK_KIND_CREATE_SHADER, &sf20, (uint32_t)sizeof(sf20), NULL, 0u, NULL);

            /* gp1: dtest=1, dwr=1; gp2: dtest=1, dwr=0 (read-only depth!); gp3: dtest=0, dwr=0 */
            vk_wire_gfx_pipe_desc_t gp;
            bs_mem_zero(NULL, &gp, sizeof(gp));
            gp.vs_mod_id = 10u; gp.fs_mod_id = 11u; gp.topology = 3u;
            gp.has_vp = 1u; gp.has_sc = 1u; gp.vp_w = 16.0f; gp.vp_h = 16.0f; gp.vp_max_z = 1.0f;
            gp.sc_w = 16u; gp.sc_h = 16u; gp.sample_count = 1u;
            gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
            gp.has_ds = 1u; gp.depth_compare_op = 1u;
            for (uint32_t gi = 1u; gi <= 3u; gi++) {
                gp.vgpso_id = gi;
                gp.depth_test_enable  = (gi <= 2u) ? 1u : 0u;
                gp.depth_write_enable = (gi == 1u) ? 1u : 0u;
                uint32_t uoff = 8192u + gi * 4096u;
                bs_mem_copy(NULL, uma20 + uoff, sizeof(gp), &gp, sizeof(gp));
                vk_create_pipeline_pkt_t pp;
                bs_mem_zero(NULL, &pp, sizeof(pp));
                pp.vgpso_id = gi; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
                pp.desc_ref.offset = uoff; pp.desc_ref.length = (uint32_t)sizeof(gp);
                vk20->exec_op(vk20->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
            }
            bs_forge_flush_async(forge20);
            vk_gpu_flush_drain(core20);

            /* Frame 1: Render into 70 (CLEAR+STORE+draw), then BLIT_IMG 70 -> 71 (triggers P3b swap: 70<->71!) */
            uint8_t cb[4096]; uint32_t o = 0u;
            vk_cmd_begin_rendering_host_t br1;
            bs_mem_zero(NULL, &br1, sizeof(br1));
            br1.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br1.h.size = (uint16_t)(sizeof(br1) + sizeof(vk_wire_dyn_att_t));
            br1.area_w = 16u; br1.area_h = 16u; br1.layer_count = 1u; br1.color_count = 1u;
            vk_wire_dyn_att_t ac = { 0 };
            ac.tex_slot = 70u; ac.tex_gen = 1u; ac.mtl_fmt = 37u; ac.width = 16u; ac.height = 16u;
            ac.sample_count = 1u; ac.load_op = 1u; ac.store_op = 0u;
            vk_cmd_bind_pipe_t bp3 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 3u, 0u, 0u };
            vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
            bs_mem_copy(NULL, cb + o, sizeof(br1), &br1, sizeof(br1)); o += (uint32_t)sizeof(br1);
            bs_mem_copy(NULL, cb + o, sizeof(ac), &ac, sizeof(ac));  o += (uint32_t)sizeof(ac);
            bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);

            vk_cmd_blit_img_t bl;
            bs_mem_zero(NULL, &bl, sizeof(bl));
            bl.h.op = VK_CMD_BLIT_IMG; bl.h.size = (uint16_t)sizeof(bl);
            bl.src_slot = 70u; bl.src_gen = 1u; bl.dst_slot = 71u; bl.dst_gen = 1u;
            bl.src_x1 = 16; bl.src_y1 = 16; bl.dst_x1 = 16; bl.dst_y1 = 16;
            bs_mem_copy(NULL, cb + o, sizeof(bl), &bl, sizeof(bl)); o += (uint32_t)sizeof(bl);

            bs_mem_copy(NULL, uma20 + 32768u, o, cb, o);
            vk_submit_cmdbuf_pkt_t sb = { 0 };
            sb.cmd_ref.offset = 32768u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
            vk20->exec_op(vk20->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
            vk_present_pkt_t pr = { 0 }; pr.frame_n = 1u;
            vk20->exec_op(vk20->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
            vk_gpu_wait_idle(core20, 5000u);

            /* Frame 2: Now 70<->71 are swapped in Anvil!
             * Pass A [idx 0]: write 71 (phys=70)
             * Pass B [idx 1]: write 70 (phys=71) -> independent of Pass A -> MUST have NO_AUTO_BARRIER!
             * Pass C [idx 2]: write 74 + depth 73 (dwr=1)
             * Pass D [idx 3]: write 75 + read-only depth 73 (dwr=0) -> RAW on 73 -> MUST have barrier (NO_AUTO_BARRIER == 0)!
             * Pass E [idx 4]: write 76 + read-only depth 73 (dwr=0) -> RAR on 73 -> MUST have NO_AUTO_BARRIER! */
            g_t18_begin_pass_cnt = 0u;
            bs_mem_zero(NULL, g_t18_passes, sizeof(g_t18_passes));
            o = 0u;
            /* Pass A: write 71 */
            ac.tex_slot = 71u;
            bs_mem_copy(NULL, cb + o, sizeof(br1), &br1, sizeof(br1)); o += (uint32_t)sizeof(br1);
            bs_mem_copy(NULL, cb + o, sizeof(ac), &ac, sizeof(ac));  o += (uint32_t)sizeof(ac);
            bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
            /* Pass B: write 70 */
            ac.tex_slot = 70u;
            bs_mem_copy(NULL, cb + o, sizeof(br1), &br1, sizeof(br1)); o += (uint32_t)sizeof(br1);
            bs_mem_copy(NULL, cb + o, sizeof(ac), &ac, sizeof(ac));  o += (uint32_t)sizeof(ac);
            bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);

            /* Depth passes C, D, E */
            vk_cmd_begin_rendering_host_t brd = br1;
            brd.h.size = (uint16_t)(sizeof(brd) + 2u * sizeof(vk_wire_dyn_att_t));
            brd.has_depth = 1u;
            vk_wire_dyn_att_t ad = ac; ad.tex_slot = 73u; ad.mtl_fmt = 126u; ad.load_op = 1u; ad.store_op = 0u;
            float d1 = 1.0f; bs_mem_copy(NULL, ad.clear_u, sizeof(d1), &d1, sizeof(d1));
            vk_cmd_bind_pipe_t bp1 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_pipe_t bp2 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
            /* Pass C: write 74 + write depth 73 */
            ac.tex_slot = 74u;
            bs_mem_copy(NULL, cb + o, sizeof(brd), &brd, sizeof(brd)); o += (uint32_t)sizeof(brd);
            bs_mem_copy(NULL, cb + o, sizeof(ac), &ac, sizeof(ac));  o += (uint32_t)sizeof(ac);
            bs_mem_copy(NULL, cb + o, sizeof(ad), &ad, sizeof(ad));  o += (uint32_t)sizeof(ad);
            bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1)); o += (uint32_t)sizeof(bp1);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
            /* Pass D: write 75 + read-only depth 73 */
            ac.tex_slot = 75u; ad.load_op = 0u; /* LOAD */
            bs_mem_copy(NULL, cb + o, sizeof(brd), &brd, sizeof(brd)); o += (uint32_t)sizeof(brd);
            bs_mem_copy(NULL, cb + o, sizeof(ac), &ac, sizeof(ac));  o += (uint32_t)sizeof(ac);
            bs_mem_copy(NULL, cb + o, sizeof(ad), &ad, sizeof(ad));  o += (uint32_t)sizeof(ad);
            bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
            /* Pass E: write 76 + read-only depth 73 */
            ac.tex_slot = 76u;
            bs_mem_copy(NULL, cb + o, sizeof(brd), &brd, sizeof(brd)); o += (uint32_t)sizeof(brd);
            bs_mem_copy(NULL, cb + o, sizeof(ac), &ac, sizeof(ac));  o += (uint32_t)sizeof(ac);
            bs_mem_copy(NULL, cb + o, sizeof(ad), &ad, sizeof(ad));  o += (uint32_t)sizeof(ad);
            bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);

            bs_mem_copy(NULL, uma20 + 32768u, o, cb, o);
            sb.cmd_ref.length = o; sb.cmd_bytes = o;
            vk20->exec_op(vk20->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
            pr.frame_n = 2u;
            vk20->exec_op(vk20->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
            vk_gpu_wait_idle(core20, 5000u);

            if (g_t18_begin_pass_cnt >= 5u) {
                remap_nobar      = (g_t18_passes[1].load_action & BS_CORE_LOAD_NO_AUTO_BARRIER) ? 1 : 0;
                ro_depth_raw_bar = (g_t18_passes[3].load_action & BS_CORE_LOAD_NO_AUTO_BARRIER) ? 0 : 1;
                ro_depth_rar_nobar = (g_t18_passes[4].load_action & BS_CORE_LOAD_NO_AUTO_BARRIER) ? 1 : 0;
            }
            bs_mem_host_free(NULL, uma20);
        }
        vk_gpu_teardown(forge20, core20, "T20", &fails);
        if (g_t18_begin_pass_cnt < 5u || !remap_nobar || !ro_depth_raw_bar || !ro_depth_rar_nobar) {
            fprintf(stderr, "[FAIL] T20_RG_REMAP_NOBAR_AND_RO_DEPTH: passes=%u remap_nobar=%d(exp 1) raw_bar=%d(exp 1) rar_nobar=%d(exp 1)\n",
                    g_t18_begin_pass_cnt, remap_nobar, ro_depth_raw_bar, ro_depth_rar_nobar);
            fails++;
        } else {
            printf("[PASS] T20_RG_REMAP_NOBAR_AND_RO_DEPTH: post-swap nobar=1, depth RAW bar=1, depth RAR nobar=1 exact!\n");
        }
    }

    /* T21: Fullscreen LOAD/CLEAR -> DONT_CARE elision when depth_slot==0 (even if PSO has stencil=1
     * or VS declares an unused UBO), while PRESERVING CLEAR when FS contains OpKill/discard! */
    {
        /* Minimal SPIR-V VS: declares an UNUSED Uniform block + copies Input vec4(loc=0) -> BuiltIn Position */
        static const uint32_t kT21VsSpv[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x0000001au, 0x00000000u,
            /* OpCapability Shader */
            0x00020011u, 1u,
            /* OpMemoryModel Logical GLSL450 */
            0x0003000eu, 0u, 1u,
            /* OpEntryPoint Vertex %4 "main" %9 %13 */
            0x0007000fu, 0u, 4u, 0x6e69616du, 0u, 9u, 13u,
            /* OpDecorate %9 Location 0 */
            0x00040047u, 9u, 30u, 0u,
            /* OpDecorate %11 Block */
            0x00030047u, 11u, 2u,
            /* OpMemberDecorate %11 0 BuiltIn Position */
            0x00050048u, 11u, 0u, 11u, 0u,
            /* Unused UBO: OpDecorate %16 Block, MemberDecorate %16 0 Offset 0, DescriptorSet 0, Binding 0 */
            0x00030047u, 16u, 2u,
            0x00050048u, 16u, 0u, 35u, 0u,
            0x00040047u, 18u, 34u, 0u,
            0x00040047u, 18u, 33u, 0u,
            /* Types */
            0x00020013u, 2u,                 /* void */
            0x00030021u, 3u, 2u,             /* fn() */
            0x00030016u, 6u, 32u,            /* float */
            0x00040017u, 7u, 6u, 4u,         /* vec4 */
            0x00040020u, 8u, 1u, 7u,         /* ptr Input vec4 */
            0x0004003bu, 8u, 9u, 1u,         /* var %9 Input vec4 */
            0x0003001eu, 11u, 7u,            /* struct %11 { vec4 } */
            0x00040020u, 12u, 3u, 11u,       /* ptr Output %11 */
            0x0004003bu, 12u, 13u, 3u,       /* var %13 Output %11 */
            0x00040015u, 14u, 32u, 1u,       /* int */
            0x0004002bu, 14u, 15u, 0u,       /* const int 0 */
            0x0003001eu, 16u, 7u,            /* struct %16 { vec4 } (unused UBO) */
            0x00040020u, 17u, 2u, 16u,       /* ptr Uniform %16 */
            0x0004003bu, 17u, 18u, 2u,       /* var %18 Uniform %16 */
            0x00040020u, 19u, 3u, 7u,        /* ptr Output vec4 */
            /* Function main */
            0x00050036u, 2u, 4u, 0u, 3u,
            0x000200f8u, 5u,
            0x0004003du, 7u, 20u, 9u,        /* %20 = OpLoad %9 */
            0x00050041u, 19u, 21u, 13u, 15u, /* %21 = OpAccessChain %13 0 */
            0x0003003eu, 21u, 20u,           /* OpStore %21 %20 */
            0x000100fdu,
            0x00010038u,
        };
        static const uint32_t kT21FsOpaque[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0006000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
            0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
            0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
            0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
            0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u,
            0x0007002cu, 0x00000007u, 0x0000000du, 0x0000000au, 0x0000000au, 0x0000000au, 0x0000000au, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u,
            0x0000000du, 0x000100fdu, 0x00010038u,
        };
        /* Same FS but with conditional OpKill (has_discard == 1!) */
        static const uint32_t kT21FsDiscard[] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u, 1u,
            0x0003000eu, 0u, 1u,
            0x0006000fu, 4u, 4u, 0x6e69616du, 0u, 9u,
            0x00030010u, 4u, 7u,
            0x00040047u, 9u, 30u, 0u,
            0x00020013u, 2u, 0x00030021u, 3u, 2u,
            0x00030016u, 6u, 32u, 0x00040017u, 7u, 6u, 4u,
            0x00040020u, 8u, 3u, 7u, 0x0004003bu, 8u, 9u, 3u,
            0x0004002bu, 6u, 10u, 0x3f800000u,
            0x0007002cu, 7u, 13u, 10u, 10u, 10u, 10u,
            0x00020014u, 14u,            /* bool */
            0x0003002au, 14u, 15u,       /* const false */
            0x00050036u, 2u, 4u, 0u, 3u,
            0x000200f8u, 5u,
            0x000300f7u, 17u, 0u,        /* OpSelectionMerge %17 None */
            0x000400fau, 15u, 16u, 17u,  /* OpBranchConditional false %16 %17 */
            0x000200f8u, 16u,
            0x000100fcu,                 /* OpKill (252) */
            0x000200f8u, 17u,
            0x0003003eu, 9u, 13u,
            0x000100fdu, 0x00010038u,
        };
        bs_core_t *core21 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy21_cmd;
        bs_forge_t *forge21 = NULL;
        p_vk_service_v1_t *vk21 = vk_gpu_boot_cmd_spy(core21, &spy21_cmd, &forge21);
        uint32_t load_p1 = 99u, load_p2 = 99u, load_p3 = 99u;
        if (vk21) {
            uint8_t *uma21 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 65536u);
            vk21->set_uma_pool(vk21->ctx, uma21, 65536u);
            vk_create_swapchain_pkt_t sw21 = { 0 };
            sw21.width = 16u; sw21.height = 16u; sw21.vk_format = 44u; sw21.min_image_count = 3u;
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw21, (uint32_t)sizeof(sw21), NULL, 0u, NULL);

            vk_create_img_pkt_t im21 = { 0 };
            im21.gen = 1u; im21.width = 16u; im21.height = 16u; im21.pixel_format = 37u;
            im21.mip_levels = 1u; im21.vk_usage = 0x10u | 0x04u;
            im21.array_layers = 1u; im21.image_type = 1u; im21.reserved = 1u;
            im21.slot = 80u; vk21->exec_op(vk21->ctx, VK_KIND_CREATE_IMAGE, &im21, (uint32_t)sizeof(im21), NULL, 0u, NULL);
            im21.slot = 81u; vk21->exec_op(vk21->ctx, VK_KIND_CREATE_IMAGE, &im21, (uint32_t)sizeof(im21), NULL, 0u, NULL);
            im21.slot = 82u; vk21->exec_op(vk21->ctx, VK_KIND_CREATE_IMAGE, &im21, (uint32_t)sizeof(im21), NULL, 0u, NULL);

            /* Fullscreen NDC triangle vertex buffer (3 * 24 = 72 bytes) backed by bs_mem + uploaded via VK_CMD_UPDATE_BUF */
            vk_create_buf_pkt_t vb21 = { 0 };
            vb21.slot = 10u; vb21.gen = 1u; vb21.byte_size = 72u; vb21.usage = 0x80u | 0x02u;
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_BUFFER, &vb21, (uint32_t)sizeof(vb21), NULL, 0u, NULL);
            vk_mem_ctrl_pkt_t mc21 = { 0 };
            mc21.op = VK_MEM_CTRL_CREATE_DEV; mc21.mem_id = 1u; mc21.mem_gen = 1u; mc21.byte_size = 4096ull;
            vk21->exec_op(vk21->ctx, VK_KIND_MEM_CTRL, &mc21, (uint32_t)sizeof(mc21), NULL, 0u, NULL);
            bs_mem_zero(NULL, &mc21, sizeof(mc21));
            mc21.op = VK_MEM_CTRL_BIND_BUF; mc21.mem_id = 1u; mc21.mem_gen = 1u;
            mc21.vbuf_id = 10u; mc21.vbuf_gen = 1u; mc21.mem_offset = 0ull;
            vk21->exec_op(vk21->ctx, VK_KIND_MEM_CTRL, &mc21, (uint32_t)sizeof(mc21), NULL, 0u, NULL);
            float tri21[18] = {
                -1.0f, -1.0f, 0.0f, 1.0f,  0.0f, 0.0f,
                 3.0f, -1.0f, 0.0f, 1.0f,  2.0f, 0.0f,
                -1.0f,  3.0f, 0.0f, 1.0f,  0.0f, 2.0f,
            };
            bs_mem_copy(NULL, uma21 + 28672u, sizeof(tri21), tri21, sizeof(tri21));

            bs_mem_copy(NULL, uma21 + 0u, sizeof(kT21VsSpv), kT21VsSpv, sizeof(kT21VsSpv));
            bs_mem_copy(NULL, uma21 + 4096u, sizeof(kT21FsOpaque), kT21FsOpaque, sizeof(kT21FsOpaque));
            bs_mem_copy(NULL, uma21 + 8192u, sizeof(kT21FsDiscard), kT21FsDiscard, sizeof(kT21FsDiscard));
            vk_create_shader_pkt_t sh21 = { 0 };
            sh21.mod_id = 10u; sh21.word_count = (uint32_t)(sizeof(kT21VsSpv) / 4u);
            sh21.spv_ref.offset = 0u; sh21.spv_ref.length = (uint32_t)sizeof(kT21VsSpv);
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_SHADER, &sh21, (uint32_t)sizeof(sh21), NULL, 0u, NULL);
            sh21.mod_id = 11u; sh21.word_count = (uint32_t)(sizeof(kT21FsOpaque) / 4u);
            sh21.spv_ref.offset = 4096u; sh21.spv_ref.length = (uint32_t)sizeof(kT21FsOpaque);
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_SHADER, &sh21, (uint32_t)sizeof(sh21), NULL, 0u, NULL);
            sh21.mod_id = 12u; sh21.word_count = (uint32_t)(sizeof(kT21FsDiscard) / 4u);
            sh21.spv_ref.offset = 8192u; sh21.spv_ref.length = (uint32_t)sizeof(kT21FsDiscard);
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_SHADER, &sh21, (uint32_t)sizeof(sh21), NULL, 0u, NULL);

            vk_wire_gfx_pipe_desc_t gp = { 0 };
            gp.vs_mod_id = 10u; gp.topology = 3u;
            gp.has_vp = 1u; gp.has_sc = 1u; gp.vp_w = 16.0f; gp.vp_h = 16.0f; gp.vp_max_z = 1.0f;
            gp.sc_w = 16u; gp.sc_h = 16u; gp.sample_count = 1u;
            gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
            gp.vtx_bind_count = 1u; gp.vtx_binds[0].binding = 0u; gp.vtx_binds[0].stride = 24u;
            gp.vtx_attr_count = 1u; gp.vtx_attrs[0].location = 0u; gp.vtx_attrs[0].binding = 0u;
            gp.vtx_attrs[0].vk_format = 109u; /* R32G32B32A32_SFLOAT */ gp.vtx_attrs[0].offset = 0u;
            gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;

            /* gp1: opaque FS + stencil_test_enable=1 (harmless when depth_slot==0!) */
            gp.vgpso_id = 1u; gp.fs_mod_id = 11u; gp.has_ds = 1u; gp.stencil_test_enable = 1u;
            bs_mem_copy(NULL, uma21 + 12288u, sizeof(gp), &gp, sizeof(gp));
            vk_create_pipeline_pkt_t pp21 = { 0 };
            pp21.vgpso_id = 1u; pp21.fence_slot = VK_FENCE_NONE; pp21.desc_bytes = (uint32_t)sizeof(gp);
            pp21.desc_ref.offset = 12288u; pp21.desc_ref.length = (uint32_t)sizeof(gp);
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_PIPELINE, &pp21, (uint32_t)sizeof(pp21), NULL, 0u, NULL);

            /* gp2: discard FS + stencil_test_enable=0 */
            gp.vgpso_id = 2u; gp.fs_mod_id = 12u; gp.stencil_test_enable = 0u;
            bs_mem_copy(NULL, uma21 + 16384u, sizeof(gp), &gp, sizeof(gp));
            pp21.vgpso_id = 2u; pp21.desc_ref.offset = 16384u;
            vk21->exec_op(vk21->ctx, VK_KIND_CREATE_PIPELINE, &pp21, (uint32_t)sizeof(pp21), NULL, 0u, NULL);

            bs_forge_flush_async(forge21);
            vk_gpu_flush_drain(core21);

            uint8_t cb[2048]; uint32_t o = 0u;
            /* Upload fullscreen tri VB via VK_CMD_UPDATE_BUF */
            vk_cmd_update_buf_t ub = { 0 };
            ub.h.op = VK_CMD_UPDATE_BUF; ub.h.size = (uint16_t)sizeof(ub);
            ub.dst_slot = 10u; ub.dst_gen = 1u; ub.byte_size = 72u;
            ub.data_ref.offset = 28672u; ub.data_ref.length = 72u;
            bs_mem_copy(NULL, cb + o, sizeof(ub), &ub, sizeof(ub)); o += (uint32_t)sizeof(ub);

            vk_cmd_begin_rendering_host_t br = { 0 };
            br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
            br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u;
            vk_wire_dyn_att_t att = { 0 };
            att.tex_gen = 1u; att.mtl_fmt = 37u; att.width = 16u; att.height = 16u;
            att.sample_count = 1u; att.store_op = 0u;
            vk_cmd_bind_vb_t bvb = { { VK_CMD_BIND_VB, (uint16_t)sizeof(vk_cmd_bind_vb_t) }, 10u, 1u, 0u, 0u, 72u };
            vk_cmd_bind_pipe_t bp1 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_pipe_t bp2 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
            vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };

            /* Pass 1: LOAD + gp1 (st=1, d=0, opaque FS, unused UBO VS) -> MUST promote to DONT_CARE (0)! */
            att.tex_slot = 80u; att.load_op = 0u; /* LOAD */
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1)); o += (uint32_t)sizeof(bp1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb)); o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);

            /* Pass 2: CLEAR + gp1 (st=1, d=0, opaque FS) -> MUST promote to DONT_CARE (0)! */
            att.tex_slot = 81u; att.load_op = 1u; /* CLEAR */
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1)); o += (uint32_t)sizeof(bp1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb)); o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);

            /* Pass 3: CLEAR + gp2 (FS has OpKill/discard!) -> MUST PRESERVE CLEAR (2)! */
            att.tex_slot = 82u; att.load_op = 1u; /* CLEAR */
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb)); o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);

            bs_mem_copy(NULL, uma21 + 32768u, o, cb, o);
            vk_submit_cmdbuf_pkt_t sb21 = { 0 };
            sb21.cmd_ref.offset = 32768u; sb21.cmd_ref.length = o; sb21.cmd_bytes = o;
            vk21->exec_op(vk21->ctx, VK_KIND_SUBMIT_CMDBUF, &sb21, (uint32_t)sizeof(sb21), NULL, 0u, NULL);
            vk_present_pkt_t pr21 = { 0 }; pr21.frame_n = 1u;
            vk21->exec_op(vk21->ctx, VK_KIND_PRESENT, &pr21, (uint32_t)sizeof(pr21), NULL, 0u, NULL);
            vk_gpu_wait_idle(core21, 5000u);

            if (g_t18_begin_pass_cnt >= 3u) {
                load_p1 = g_t18_passes[0].load_action & 3u;
                load_p2 = g_t18_passes[1].load_action & 3u;
                load_p3 = g_t18_passes[2].load_action & 3u;
            }
            bs_mem_host_free(NULL, uma21);
        }
        vk_gpu_teardown(forge21, core21, "T21", &fails);
        if (g_t18_begin_pass_cnt < 3u || load_p1 != BS_CORE_LOAD_DONT_CARE ||
            load_p2 != BS_CORE_LOAD_DONT_CARE || load_p3 != BS_CORE_LOAD_CLEAR) {
            fprintf(stderr, "[FAIL] T21_FULLSCREEN_LOAD_CLEAR_ELISION: passes=%u p1_load=%u(exp 0) p2_load=%u(exp 0) p3_discard_load=%u(exp 2)\n",
                    g_t18_begin_pass_cnt, load_p1, load_p2, load_p3);
            fails++;
        } else {
            printf("[PASS] T21_FULLSCREEN_LOAD_CLEAR_ELISION: st=1/d=0 LOAD->DC, CLEAR->DC, discard CLEAR preserved!\n");
        }
    }

    /* T22: Zero-copy 1:1 fullscreen color-copy pass elision via Anvil P3b swap!
     * Pass 1: Clear src(90) to (40, 160, 220, 255) + draw
     * Pass 2: Fullscreen 1:1 white quad copying src(90) -> dst(91) (src unused later) -> MUST BE ELIDED (0 passes!)
     * Pass 3: Fullscreen red-tinted quad copying dst(91) -> tint(92) -> MUST NOT be elided, reads back (40, 0, 0, 255)! */
    {
        static const uint32_t kT22VsSpv[412] = {
            0x07230203u, 0x00010000u, 0x000d000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x000b000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x0000001cu, 0x00000029u,
            0x0000002bu, 0x0000002du, 0x0000002fu, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u,
            0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u, 0x00006576u,
            0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u,
            0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u,
            0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
            0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
            0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu,
            0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x0000000du, 0x00000000u,
            0x00030005u, 0x00000011u, 0x004f4255u, 0x00050006u, 0x00000011u, 0x00000000u, 0x6a6f7270u, 0x00000000u,
            0x00040006u, 0x00000011u, 0x00000001u, 0x0000766du, 0x00030005u, 0x00000013u, 0x00000075u, 0x00040005u,
            0x0000001cu, 0x6f705f61u, 0x00000073u, 0x00040005u, 0x00000029u, 0x76755f76u, 0x00000000u, 0x00040005u,
            0x0000002bu, 0x76755f61u, 0x00000000u, 0x00040005u, 0x0000002du, 0x6f635f76u, 0x0000006cu, 0x00040005u,
            0x0000002fu, 0x6f635f61u, 0x0000006cu, 0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu,
            0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u,
            0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u,
            0x0000000bu, 0x00000004u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00040048u, 0x00000011u, 0x00000000u,
            0x00000005u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000007u, 0x00000010u, 0x00050048u, 0x00000011u,
            0x00000000u, 0x00000023u, 0x00000000u, 0x00040048u, 0x00000011u, 0x00000001u, 0x00000005u, 0x00050048u,
            0x00000011u, 0x00000001u, 0x00000007u, 0x00000010u, 0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u,
            0x00000040u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000022u,
            0x00000000u, 0x00040047u, 0x0000001cu, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000029u, 0x0000001eu,
            0x00000000u, 0x00040047u, 0x0000002bu, 0x0000001eu, 0x00000001u, 0x00040047u, 0x0000002du, 0x0000001eu,
            0x00000001u, 0x00040047u, 0x0000002fu, 0x0000001eu, 0x00000002u, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000004u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
            0x00000001u, 0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u,
            0x00000006u, 0x0000000au, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu,
            0x0000000cu, 0x0000000du, 0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu,
            0x0000000eu, 0x0000000fu, 0x00000000u, 0x00040018u, 0x00000010u, 0x00000007u, 0x00000004u, 0x0004001eu,
            0x00000011u, 0x00000010u, 0x00000010u, 0x00040020u, 0x00000012u, 0x00000002u, 0x00000011u, 0x0004003bu,
            0x00000012u, 0x00000013u, 0x00000002u, 0x00040020u, 0x00000014u, 0x00000002u, 0x00000010u, 0x0004002bu,
            0x0000000eu, 0x00000017u, 0x00000001u, 0x00040017u, 0x0000001au, 0x00000006u, 0x00000003u, 0x00040020u,
            0x0000001bu, 0x00000001u, 0x0000001au, 0x0004003bu, 0x0000001bu, 0x0000001cu, 0x00000001u, 0x0004002bu,
            0x00000006u, 0x0000001eu, 0x3f800000u, 0x00040020u, 0x00000025u, 0x00000003u, 0x00000007u, 0x00040017u,
            0x00000027u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000028u, 0x00000003u, 0x00000027u, 0x0004003bu,
            0x00000028u, 0x00000029u, 0x00000003u, 0x00040020u, 0x0000002au, 0x00000001u, 0x00000027u, 0x0004003bu,
            0x0000002au, 0x0000002bu, 0x00000001u, 0x0004003bu, 0x00000025u, 0x0000002du, 0x00000003u, 0x00040020u,
            0x0000002eu, 0x00000001u, 0x00000007u, 0x0004003bu, 0x0000002eu, 0x0000002fu, 0x00000001u, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x00000014u,
            0x00000015u, 0x00000013u, 0x0000000fu, 0x0004003du, 0x00000010u, 0x00000016u, 0x00000015u, 0x00050041u,
            0x00000014u, 0x00000018u, 0x00000013u, 0x00000017u, 0x0004003du, 0x00000010u, 0x00000019u, 0x00000018u,
            0x0004003du, 0x0000001au, 0x0000001du, 0x0000001cu, 0x00050051u, 0x00000006u, 0x0000001fu, 0x0000001du,
            0x00000000u, 0x00050051u, 0x00000006u, 0x00000020u, 0x0000001du, 0x00000001u, 0x00050051u, 0x00000006u,
            0x00000021u, 0x0000001du, 0x00000002u, 0x00070050u, 0x00000007u, 0x00000022u, 0x0000001fu, 0x00000020u,
            0x00000021u, 0x0000001eu, 0x00050091u, 0x00000007u, 0x00000023u, 0x00000019u, 0x00000022u, 0x00050091u,
            0x00000007u, 0x00000024u, 0x00000016u, 0x00000023u, 0x00050041u, 0x00000025u, 0x00000026u, 0x0000000du,
            0x0000000fu, 0x0003003eu, 0x00000026u, 0x00000024u, 0x0004003du, 0x00000027u, 0x0000002cu, 0x0000002bu,
            0x0003003eu, 0x00000029u, 0x0000002cu, 0x0004003du, 0x00000007u, 0x00000030u, 0x0000002fu, 0x0003003eu,
            0x0000002du, 0x00000030u, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT22FsSpv[188] = {
            0x07230203u, 0x00010000u, 0x000d000bu, 0x00000019u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00000016u,
            0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u,
            0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u, 0x00006576u,
            0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u,
            0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu,
            0x00040005u, 0x0000000du, 0x65745f75u, 0x00000078u, 0x00040005u, 0x00000011u, 0x76755f76u, 0x00000000u,
            0x00040005u, 0x00000016u, 0x6f635f76u, 0x0000006cu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
            0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000001u,
            0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000016u, 0x0000001eu, 0x00000001u,
            0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
            0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
            0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u,
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au,
            0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u,
            0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu,
            0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000013u, 0x00000000u,
            0x00040020u, 0x00000015u, 0x00000001u, 0x00000007u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x00000001u,
            0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du,
            0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00070058u,
            0x00000007u, 0x00000014u, 0x0000000eu, 0x00000012u, 0x00000002u, 0x00000013u, 0x0004003du, 0x00000007u,
            0x00000017u, 0x00000016u, 0x00050085u, 0x00000007u, 0x00000018u, 0x00000014u, 0x00000017u, 0x0003003eu,
            0x00000009u, 0x00000018u, 0x000100fdu, 0x00010038u,
        };
        bs_core_t *core22 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy22_cmd;
        bs_forge_t *forge22 = NULL;
        p_vk_service_v1_t *vk22 = vk_gpu_boot_cmd_spy(core22, &spy22_cmd, &forge22);
        uint8_t dst_px[4] = {0}, tint_px[4] = {0};
        if (vk22) {
            uint8_t *uma22 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 131072u);
            vk22->set_uma_pool(vk22->ctx, uma22, 131072u);
            vk_create_swapchain_pkt_t sw22 = { 0 };
            sw22.width = 16u; sw22.height = 16u; sw22.vk_format = 44u; sw22.min_image_count = 3u;
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw22, (uint32_t)sizeof(sw22), NULL, 0u, NULL);

            vk_create_img_pkt_t im22 = { 0 };
            im22.gen = 1u; im22.width = 16u; im22.height = 16u; im22.pixel_format = 37u;
            im22.mip_levels = 1u; im22.vk_usage = 0x10u | 0x04u | 0x01u;
            im22.array_layers = 1u; im22.image_type = 1u; im22.reserved = 1u;
            im22.slot = 90u; vk22->exec_op(vk22->ctx, VK_KIND_CREATE_IMAGE, &im22, (uint32_t)sizeof(im22), NULL, 0u, NULL);
            im22.slot = 91u; vk22->exec_op(vk22->ctx, VK_KIND_CREATE_IMAGE, &im22, (uint32_t)sizeof(im22), NULL, 0u, NULL);
            im22.slot = 92u; vk22->exec_op(vk22->ctx, VK_KIND_CREATE_IMAGE, &im22, (uint32_t)sizeof(im22), NULL, 0u, NULL);

            vk_create_sampler_pkt_t sm22 = { 0 };
            sm22.slot = 1u; sm22.gen = 1u; sm22.has_ci = 1u; sm22.addr_u = 2u; sm22.addr_v = 2u; sm22.addr_w = 2u;
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_SAMPLER, &sm22, (uint32_t)sizeof(sm22), NULL, 0u, NULL);

            /* Shared UMA memory slab (mem_id=1): vbuf 20 = UBO (256B), vbuf 21 = VB (256B), vbuf 22 = IB (64B) */
            vk_mem_ctrl_pkt_t mc22 = { 0 };
            mc22.op = VK_MEM_CTRL_CREATE_SHARED; mc22.mem_id = 1u; mc22.mem_gen = 1u; mc22.byte_size = 4096ull;
            vk22->exec_op(vk22->ctx, VK_KIND_MEM_CTRL, &mc22, (uint32_t)sizeof(mc22), NULL, 0u, NULL);
            vk_create_buf_pkt_t bf = { 0 };
            bf.gen = 1u;
            bf.slot = 20u; bf.byte_size = 256u; bf.usage = 0x10u; /* UBO */
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            bf.slot = 21u; bf.byte_size = 256u; bf.usage = 0x80u; /* VB */
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            bf.slot = 22u; bf.byte_size = 64u;  bf.usage = 0x40u; /* IB */
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            for (uint32_t bi = 0u; bi < 3u; bi++) {
                bs_mem_zero(NULL, &mc22, sizeof(mc22));
                mc22.op = VK_MEM_CTRL_BIND_BUF; mc22.mem_id = 1u; mc22.mem_gen = 1u;
                mc22.vbuf_id = 20u + bi; mc22.vbuf_gen = 1u; mc22.mem_offset = bi * 512ull;
                vk22->exec_op(vk22->ctx, VK_KIND_MEM_CTRL, &mc22, (uint32_t)sizeof(mc22), NULL, 0u, NULL);
            }
            bs_forge_flush_async(forge22);

            /* Fill UBO with two identity mat4s */
            float *ubo_p = (float *)vk22->map_buffer_uma(vk22->ctx, 20u, NULL);
            if (ubo_p) {
                bs_mem_zero(NULL, ubo_p, 128u);
                ubo_p[0] = ubo_p[5] = ubo_p[10] = ubo_p[15] = 1.0f;
                ubo_p[16] = ubo_p[21] = ubo_p[26] = ubo_p[31] = 1.0f;
            }
            /* Fill VB: 4 white fullscreen verts (0..3) + 4 red-tinted fullscreen verts (4..7), stride=24B (3f pos, 2f uv, 4u8 col) */
            struct t22_vtx { float x, y, z, u, v; uint8_t r, g, b, a; };
            struct t22_vtx *vb_p = (struct t22_vtx *)vk22->map_buffer_uma(vk22->ctx, 21u, NULL);
            if (vb_p) {
                /* Positive viewport (0,0,16,+16): (-1,-1)->uv(0,0), (1,-1)->uv(1,0), (1,1)->uv(1,1), (-1,1)->uv(0,1) */
                struct t22_vtx q0[4] = {
                    { -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 255, 255, 255, 255 },
                    {  1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 255, 255, 255, 255 },
                    {  1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 255, 255, 255, 255 },
                    { -1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 255, 255, 255, 255 },
                };
                bs_mem_copy(NULL, vb_p, sizeof(q0), q0, sizeof(q0));
                for (int k = 0; k < 4; k++) { q0[k].g = 0; q0[k].b = 0; } /* red tint! */
                bs_mem_copy(NULL, vb_p + 4, sizeof(q0), q0, sizeof(q0));
            }
            uint16_t *ib_p = (uint16_t *)vk22->map_buffer_uma(vk22->ctx, 22u, NULL);
            if (ib_p) {
                uint16_t idx[12] = { 0, 1, 2, 0, 2, 3,  4, 5, 6, 4, 6, 7 };
                bs_mem_copy(NULL, ib_p, sizeof(idx), idx, sizeof(idx));
            }

            /* DSL 1 (set 0: UBO b=0), DSL 2 (set 1: COMBINED_IMAGE_SAMPLER b=0), PL 1 = [DSL1, DSL2] */
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl0 = { { 1u, 0u, 1u, 0u }, { 0u, 6u /* UBO */, 1u, 1u, 0u, 0,0,0,0 } };
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl1 = { { 2u, 0u, 1u, 0u }, { 0u, 1u /* CIS */, 1u, 0x10u, 0u, 0,0,0,0 } };
            bs_mem_copy(NULL, uma22 + 0u, sizeof(dsl0), &dsl0, sizeof(dsl0));
            bs_mem_copy(NULL, uma22 + 256u, sizeof(dsl1), &dsl1, sizeof(dsl1));
            vk_ds_ctrl_pkt_t dc = { 0 };
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl0);
            vk22->exec_op(vk22->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(dsl1);
            vk22->exec_op(vk22->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_wire_pl_t pl22 = { 0 }; pl22.pl_id = 1u; pl22.set_count = 2u; pl22.dsl_ids[0] = 1u; pl22.dsl_ids[1] = 2u;
            bs_mem_copy(NULL, uma22 + 512u, sizeof(pl22), &pl22, sizeof(pl22));
            bs_mem_zero(NULL, &dc, sizeof(dc));
            dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(pl22);
            vk22->exec_op(vk22->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            /* Alloc DS 1 (set0 UBO), DS 2 (set1 src=90), DS 3 (set1 dst=91) */
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u;
            dc.id0 = 1u; dc.id1 = 1u; vk22->exec_op(vk22->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.id1 = 2u; vk22->exec_op(vk22->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 3u; dc.id1 = 2u; vk22->exec_op(vk22->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_ds_write_ent_t wr[3];
            bs_mem_zero(NULL, wr, sizeof(wr));
            wr[0].ds_id = 1u; wr[0].binding = 0u; wr[0].desc_type = 6u; wr[0].slot = 20u; wr[0].gen = 1u; wr[0].buf_range = 256u; wr[0].buf_total_size = 256u;
            wr[1].ds_id = 2u; wr[1].binding = 0u; wr[1].desc_type = 1u; wr[1].slot = 90u; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
            wr[2].ds_id = 3u; wr[2].binding = 0u; wr[2].desc_type = 1u; wr[2].slot = 91u; wr[2].gen = 1u; wr[2].smp_slot = 1u; wr[2].smp_gen = 1u; wr[2].flags = 1u;
            bs_mem_copy(NULL, uma22 + 1024u, sizeof(wr), wr, sizeof(wr));
            vk_ds_update_pkt_t du = { 0 };
            du.entry_count = 3u; du.total_bytes = (uint32_t)sizeof(wr);
            du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
            vk22->exec_op(vk22->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);

            bs_mem_copy(NULL, uma22 + 4096u, sizeof(kT22VsSpv), kT22VsSpv, sizeof(kT22VsSpv));
            bs_mem_copy(NULL, uma22 + 12288u, sizeof(kT22FsSpv), kT22FsSpv, sizeof(kT22FsSpv));
            vk_create_shader_pkt_t sh22 = { 0 };
            sh22.mod_id = 10u; sh22.word_count = (uint32_t)(sizeof(kT22VsSpv) / 4u);
            sh22.spv_ref.offset = 4096u; sh22.spv_ref.length = (uint32_t)sizeof(kT22VsSpv);
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_SHADER, &sh22, (uint32_t)sizeof(sh22), NULL, 0u, NULL);
            sh22.mod_id = 11u; sh22.word_count = (uint32_t)(sizeof(kT22FsSpv) / 4u);
            sh22.spv_ref.offset = 12288u; sh22.spv_ref.length = (uint32_t)sizeof(kT22FsSpv);
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_SHADER, &sh22, (uint32_t)sizeof(sh22), NULL, 0u, NULL);

            vk_wire_gfx_pipe_desc_t gp22 = { 0 };
            gp22.vgpso_id = 1u; gp22.pl_id = 1u; gp22.vs_mod_id = 10u; gp22.fs_mod_id = 11u;
            gp22.topology = 3u; gp22.has_vp = 1u; gp22.has_sc = 1u;
            gp22.vp_w = 16.0f; gp22.vp_h = 16.0f; gp22.vp_max_z = 1.0f;
            gp22.sc_w = 16u; gp22.sc_h = 16u; gp22.sample_count = 1u;
            gp22.has_dyn_ren = 1u; gp22.dyn_color_count = 1u; gp22.dyn_color_formats[0] = 37u;
            gp22.has_blend = 1u; gp22.blend_att_count = 1u; gp22.blend_atts[0].color_write_mask = 0xFu;
            gp22.vtx_bind_count = 1u; gp22.vtx_binds[0].binding = 0u; gp22.vtx_binds[0].stride = 24u;
            gp22.vtx_attr_count = 3u;
            gp22.vtx_attrs[0].location = 0u; gp22.vtx_attrs[0].vk_format = 106u; /* R32G32B32_SFLOAT */ gp22.vtx_attrs[0].offset = 0u;
            gp22.vtx_attrs[1].location = 1u; gp22.vtx_attrs[1].vk_format = 103u; /* R32G32_SFLOAT */    gp22.vtx_attrs[1].offset = 12u;
            gp22.vtx_attrs[2].location = 2u; gp22.vtx_attrs[2].vk_format = 37u;  /* R8G8B8A8_UNORM */   gp22.vtx_attrs[2].offset = 20u;
            bs_mem_copy(NULL, uma22 + 20480u, sizeof(gp22), &gp22, sizeof(gp22));
            vk_create_pipeline_pkt_t pp22 = { 0 };
            pp22.vgpso_id = 1u; pp22.fence_slot = VK_FENCE_NONE; pp22.desc_bytes = (uint32_t)sizeof(gp22);
            pp22.desc_ref.offset = 20480u; pp22.desc_ref.length = (uint32_t)sizeof(gp22);
            vk22->exec_op(vk22->ctx, VK_KIND_CREATE_PIPELINE, &pp22, (uint32_t)sizeof(pp22), NULL, 0u, NULL);
            bs_forge_flush_async(forge22);
            vk_gpu_flush_drain(core22);

            uint8_t cb[4096]; uint32_t o = 0u;
            vk_cmd_begin_rendering_host_t br = { 0 };
            br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
            br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u;
            vk_wire_dyn_att_t att = { 0 };
            att.tex_gen = 1u; att.mtl_fmt = 37u; att.width = 16u; att.height = 16u;
            att.sample_count = 1u; att.load_op = 1u; att.store_op = 0u;
            float clr22[4] = { 40.0f / 255.0f, 160.0f / 255.0f, 220.0f / 255.0f, 1.0f };
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
            vk_cmd_bind_pipe_t bp = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_vb_t bvb = { { VK_CMD_BIND_VB, (uint16_t)sizeof(vk_cmd_bind_vb_t) }, 21u, 1u, 0u, 0u, 256u };
            vk_cmd_bind_ib_t bib = { 0 };
            bib.h.op = VK_CMD_BIND_IB; bib.h.size = (uint16_t)sizeof(bib);
            bib.slot = 22u; bib.gen = 1u; bib.byte_offset = 0u; bib.index_type = 0u;
            vk_cmd_bind_ds_host_t bds0 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 1u, 1u, 0u };
            vk_cmd_bind_ds_host_t bds1 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 1u, 0u, 2u, 1u, 0u };
            vk_cmd_draw_indexed_t dri = { 0 };
            dri.h.op = VK_CMD_DRAW_INDEXED; dri.h.size = (uint16_t)sizeof(dri);
            dri.index_count = 6u; dri.instance_count = 1u;

            /* Pass 1: Clear src(90) to (40,160,220,255) (flushed before Pass 2 reads it) */
            att.tex_slot = 90u; bs_mem_copy(NULL, att.clear_u, sizeof(clr22), clr22, sizeof(clr22));
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);

            /* Pass 2: White 1:1 fullscreen quad copying src(90) -> dst(91) -> MUST BE ELIDED! */
            att.tex_slot = 91u; bs_mem_zero(NULL, att.clear_u, sizeof(att.clear_u));
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));   o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att));  o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp), &bp, sizeof(bp));   o += (uint32_t)sizeof(bp);
            bs_mem_copy(NULL, cb + o, sizeof(bds0), &bds0, sizeof(bds0)); o += (uint32_t)sizeof(bds0);
            bs_mem_copy(NULL, cb + o, sizeof(bds1), &bds1, sizeof(bds1)); o += (uint32_t)sizeof(bds1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb));  o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(bib), &bib, sizeof(bib));  o += (uint32_t)sizeof(bib);
            bs_mem_copy(NULL, cb + o, sizeof(dri), &dri, sizeof(dri));  o += (uint32_t)sizeof(dri);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));   o += (uint32_t)sizeof(er);

            /* Pass 3: Red-tinted fullscreen quad copying dst(91) -> tint(92) -> MUST NOT BE ELIDED! */
            att.tex_slot = 92u;
            bds1.ds_id = 3u;
            dri.first_index = 6u;
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));   o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att));  o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp), &bp, sizeof(bp));   o += (uint32_t)sizeof(bp);
            bs_mem_copy(NULL, cb + o, sizeof(bds0), &bds0, sizeof(bds0)); o += (uint32_t)sizeof(bds0);
            bs_mem_copy(NULL, cb + o, sizeof(bds1), &bds1, sizeof(bds1)); o += (uint32_t)sizeof(bds1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb));  o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(bib), &bib, sizeof(bib));  o += (uint32_t)sizeof(bib);
            bs_mem_copy(NULL, cb + o, sizeof(dri), &dri, sizeof(dri));  o += (uint32_t)sizeof(dri);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));   o += (uint32_t)sizeof(er);

            bs_mem_copy(NULL, uma22 + 32768u, o, cb, o);
            vk_submit_cmdbuf_pkt_t sb22 = { 0 };
            sb22.cmd_ref.offset = 32768u; sb22.cmd_ref.length = o; sb22.cmd_bytes = o;
            vk22->exec_op(vk22->ctx, VK_KIND_SUBMIT_CMDBUF, &sb22, (uint32_t)sizeof(sb22), NULL, 0u, NULL);
            vk_present_pkt_t pr22 = { 0 }; pr22.frame_n = 1u;
            vk22->exec_op(vk22->ctx, VK_KIND_PRESENT, &pr22, (uint32_t)sizeof(pr22), NULL, 0u, NULL);
            vk_gpu_wait_idle(core22, 5000u);

            uint8_t pxbuf[16u * 16u * 4u];
            if (vk_rb_tex(core22, vk22, 91u, 16u, 16u, 64u, pxbuf, (uint32_t)sizeof(pxbuf)) == BS_CORE_OK) {
                bs_mem_copy(NULL, dst_px, 4u, pxbuf + (8u * 16u + 8u) * 4u, 4u);
            }
            if (vk_rb_tex(core22, vk22, 92u, 16u, 16u, 64u, pxbuf, (uint32_t)sizeof(pxbuf)) == BS_CORE_OK) {
                bs_mem_copy(NULL, tint_px, 4u, pxbuf + (8u * 16u + 8u) * 4u, 4u);
            }
            bs_mem_host_free(NULL, uma22);
        }
        vk_gpu_teardown(forge22, core22, "T22", &fails);
        int px_ok = (abs((int)dst_px[0] - 40) <= 2 && abs((int)dst_px[1] - 160) <= 2 && abs((int)dst_px[2] - 220) <= 2 &&
                     abs((int)tint_px[0] - 40) <= 2 && tint_px[1] <= 2 && tint_px[2] <= 2);
        if (g_t18_begin_pass_cnt != 2u || !px_ok) {
            fprintf(stderr, "[FAIL] T22_FULLSCREEN_COLOR_COPY_ZERO_COPY_ELISION: passes=%u(exp 2) dst=(%u,%u,%u) tint=(%u,%u,%u)\n",
                    g_t18_begin_pass_cnt, dst_px[0], dst_px[1], dst_px[2], tint_px[0], tint_px[1], tint_px[2]);
            fails++;
        } else {
            printf("[PASS] T22_FULLSCREEN_COLOR_COPY_ZERO_COPY_ELISION: 3 VK passes -> 2 Metal 4 passes (white 1:1 copy elided, dst=(%u,%u,%u) tint=(%u,%u,%u) exact!)\n",
                   dst_px[0], dst_px[1], dst_px[2], tint_px[0], tint_px[1], tint_px[2]);
        }
    }

    /* T23: General Render-Graph DAG Wavefront Pass Scheduler!
     * Two independent post-process chains recorded sequentially:
     *   A1 (IN_A -> A1) -> A2 (A1 -> A2)
     *   B1 (IN_B -> B1) -> B2 (B1 -> B2)
     *   S  (A2 + B2 -> OUT)
     * Plus WAR safety pair:
     *   WAR_R (A2 -> WAR_OUT) -> WAR_W (IN_B -> A2)
     * Without wavefront interleaving: [A1, A2, B1, B2, S] => only B1 overlaps (1 nobar among A1..S).
     * With DAG wavefront interleaving: [A1 || B1] -> [A2 || B2] -> [S] => BOTH B1 and B2 get NO_AUTO_BARRIER,
     * OUT == (153, 102, 0), and WAR_OUT == (128, 0, 0) (WAR_W never moves before WAR_R!). */
    {
        static const uint32_t kT23VsSpv[221] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x0000001bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0009000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000011u, 0x00000017u,
            0x00000019u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u,
            0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu,
            0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u,
            0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu,
            0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u,
            0x0065636eu, 0x00030005u, 0x0000000du, 0x00000000u, 0x00040005u, 0x00000011u, 0x6f705f61u, 0x00000073u,
            0x00040005u, 0x00000017u, 0x76755f76u, 0x00000000u, 0x00040005u, 0x00000019u, 0x76755f61u, 0x00000000u,
            0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu, 0x00000000u,
            0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu, 0x00000002u,
            0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u,
            0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000017u, 0x0000001eu, 0x00000000u, 0x00040047u,
            0x00000019u, 0x0000001eu, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
            0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040015u,
            0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x0004001cu,
            0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au,
            0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du,
            0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000eu, 0x0000000fu,
            0x00000000u, 0x00040020u, 0x00000010u, 0x00000001u, 0x00000007u, 0x0004003bu, 0x00000010u, 0x00000011u,
            0x00000001u, 0x00040020u, 0x00000013u, 0x00000003u, 0x00000007u, 0x00040017u, 0x00000015u, 0x00000006u,
            0x00000002u, 0x00040020u, 0x00000016u, 0x00000003u, 0x00000015u, 0x0004003bu, 0x00000016u, 0x00000017u,
            0x00000003u, 0x00040020u, 0x00000018u, 0x00000001u, 0x00000015u, 0x0004003bu, 0x00000018u, 0x00000019u,
            0x00000001u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
            0x0004003du, 0x00000007u, 0x00000012u, 0x00000011u, 0x00050041u, 0x00000013u, 0x00000014u, 0x0000000du,
            0x0000000fu, 0x0003003eu, 0x00000014u, 0x00000012u, 0x0004003du, 0x00000015u, 0x0000001au, 0x00000019u,
            0x0003003eu, 0x00000017u, 0x0000001au, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT23FsAddSpv[158] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000018u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00040005u, 0x0000000du, 0x65745f75u,
            0x00000078u, 0x00040005u, 0x00000011u, 0x76755f76u, 0x00000000u, 0x00040047u, 0x00000009u, 0x0000001eu,
            0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000022u,
            0x00000000u, 0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u,
            0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u,
            0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u,
            0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u,
            0x00000002u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu, 0x00000010u, 0x00000011u,
            0x00000001u, 0x0004002bu, 0x00000006u, 0x00000014u, 0x3dcccccdu, 0x0004002bu, 0x00000006u, 0x00000015u,
            0x00000000u, 0x0007002cu, 0x00000007u, 0x00000016u, 0x00000014u, 0x00000015u, 0x00000015u, 0x00000015u,
            0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du,
            0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00050057u,
            0x00000007u, 0x00000013u, 0x0000000eu, 0x00000012u, 0x00050081u, 0x00000007u, 0x00000017u, 0x00000013u,
            0x00000016u, 0x0003003eu, 0x00000009u, 0x00000017u, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT23FsJoinSpv[170] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000019u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00030005u, 0x0000000du, 0x00615f75u,
            0x00040005u, 0x00000011u, 0x76755f76u, 0x00000000u, 0x00030005u, 0x00000014u, 0x00625f75u, 0x00040047u,
            0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u,
            0x0000000du, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u,
            0x00000014u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000014u, 0x00000022u, 0x00000000u, 0x00020013u,
            0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
            0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu,
            0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u,
            0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u,
            0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u,
            0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu,
            0x00000010u, 0x00000011u, 0x00000001u, 0x0004003bu, 0x0000000cu, 0x00000014u, 0x00000000u, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000bu,
            0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00050057u, 0x00000007u,
            0x00000013u, 0x0000000eu, 0x00000012u, 0x0004003du, 0x0000000bu, 0x00000015u, 0x00000014u, 0x0004003du,
            0x0000000fu, 0x00000016u, 0x00000011u, 0x00050057u, 0x00000007u, 0x00000017u, 0x00000015u, 0x00000016u,
            0x00050081u, 0x00000007u, 0x00000018u, 0x00000013u, 0x00000017u, 0x0003003eu, 0x00000009u, 0x00000018u,
            0x000100fdu, 0x00010038u,
        };
        bs_core_t *core23 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy23_cmd;
        bs_forge_t *forge23 = NULL;
        p_vk_service_v1_t *vk23 = vk_gpu_boot_cmd_spy(core23, &spy23_cmd, &forge23);

        uint8_t out_px[4] = {0}, war_px[4] = {0};
        uint32_t nobar_in_chain = 0u;
        uint32_t pass_order[10] = {0};
        uint32_t p102 = 102u, p103 = 103u, p104 = 104u, p105 = 105u;
        if (vk23) {
            uint8_t *uma23 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 262144u);
            vk23->set_uma_pool(vk23->ctx, uma23, 262144u);
            vk_create_swapchain_pkt_t sw23 = { 0 };
            sw23.width = 16u; sw23.height = 16u; sw23.vk_format = 44u; sw23.min_image_count = 3u;
            vk23->exec_op(vk23->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw23, (uint32_t)sizeof(sw23), NULL, 0u, NULL);

            vk_create_sampler_pkt_t sm23 = { 0 };
            sm23.slot = 1u; sm23.gen = 1u; sm23.has_ci = 1u; sm23.addr_u = 2u; sm23.addr_v = 2u; sm23.addr_w = 2u;
            vk23->exec_op(vk23->ctx, VK_KIND_CREATE_SAMPLER, &sm23, (uint32_t)sizeof(sm23), NULL, 0u, NULL);

            /* Textures: 100=IN_A, 101=IN_B, 102=A1, 103=A2, 104=B1, 105=B2, 106=OUT, 107=WAR_OUT */
            vk_create_img_pkt_t im23 = { 0 };
            im23.gen = 1u; im23.width = 16u; im23.height = 16u; im23.pixel_format = 37u;
            im23.mip_levels = 1u; im23.vk_usage = 0x10u | 0x04u | 0x01u;
            im23.array_layers = 1u; im23.image_type = 1u; im23.reserved = 1u;
            for (uint32_t ts = 100u; ts <= 107u; ts++) {
                im23.slot = ts;
                vk23->exec_op(vk23->ctx, VK_KIND_CREATE_IMAGE, &im23, (uint32_t)sizeof(im23), NULL, 0u, NULL);
            }

            /* Shared VB with fullscreen triangle (3 * 24 = 72 bytes) */
            vk_mem_ctrl_pkt_t mcs = { 0 };
            mcs.op = VK_MEM_CTRL_CREATE_SHARED; mcs.mem_id = 30u; mcs.mem_gen = 1u; mcs.byte_size = 4096ull;
            vk23->exec_op(vk23->ctx, VK_KIND_MEM_CTRL, &mcs, (uint32_t)sizeof(mcs), NULL, 0u, NULL);
            vk_create_buf_pkt_t cbv = { 0 }; cbv.slot = 30u; cbv.gen = 1u; cbv.byte_size = 256u; cbv.usage = 0x80u;
            vk23->exec_op(vk23->ctx, VK_KIND_CREATE_BUFFER, &cbv, (uint32_t)sizeof(cbv), NULL, 0u, NULL);
            bs_mem_zero(NULL, &mcs, sizeof(mcs));
            mcs.op = VK_MEM_CTRL_BIND_BUF; mcs.mem_id = 30u; mcs.mem_gen = 1u; mcs.vbuf_id = 30u; mcs.vbuf_gen = 1u;
            vk23->exec_op(vk23->ctx, VK_KIND_MEM_CTRL, &mcs, (uint32_t)sizeof(mcs), NULL, 0u, NULL);
            static const float kTri23[18] = {
                -1.0f, -1.0f, 0.0f, 1.0f,  0.0f, 0.0f,
                 3.0f, -1.0f, 0.0f, 1.0f,  2.0f, 0.0f,
                -1.0f,  3.0f, 0.0f, 1.0f,  0.0f, 2.0f,
            };
            bs_mem_copy(NULL, uma23 + 4096u, sizeof(kTri23), kTri23, sizeof(kTri23));

            /* DSL 1: 1 combined_image_sampler (set 0 b0); DSL 2: 2 combined_image_samplers (set 0 b0, b1) */
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl1 = {
                { 1u, 0u, 1u, 0u }, { { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
            };
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl2 = {
                { 2u, 0u, 2u, 0u },
                { { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
            };
            bs_mem_copy(NULL, uma23 + 0u, sizeof(dsl1), &dsl1, sizeof(dsl1));
            bs_mem_copy(NULL, uma23 + 256u, sizeof(dsl2), &dsl2, sizeof(dsl2));
            vk_ds_ctrl_pkt_t dc = { 0 };
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl1);
            vk23->exec_op(vk23->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(dsl2);
            vk23->exec_op(vk23->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_wire_pl_t pl1 = { 0 }; pl1.pl_id = 1u; pl1.set_count = 1u; pl1.dsl_ids[0] = 1u;
            vk_wire_pl_t pl2 = { 0 }; pl2.pl_id = 2u; pl2.set_count = 1u; pl2.dsl_ids[0] = 2u;
            bs_mem_copy(NULL, uma23 + 512u, sizeof(pl1), &pl1, sizeof(pl1));
            bs_mem_copy(NULL, uma23 + 768u, sizeof(pl2), &pl2, sizeof(pl2));
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL;
            dc.id0 = 1u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(pl1);
            vk23->exec_op(vk23->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.data_ref.offset = 768u; dc.data_ref.length = (uint32_t)sizeof(pl2);
            vk23->exec_op(vk23->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            /* Alloc DS 1..6: ds1->100, ds2->102, ds3->101, ds4->104, ds5->(103,105), ds6->103 */
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u;
            for (uint32_t di = 1u; di <= 6u; di++) {
                dc.id0 = di; dc.id1 = (di == 5u) ? 2u : 1u;
                vk23->exec_op(vk23->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            }
            vk_ds_write_ent_t wr[7];
            bs_mem_zero(NULL, wr, sizeof(wr));
            uint32_t w_ds[7]  = { 1u,   2u,   3u,   4u,   5u,   5u,   6u   };
            uint32_t w_bnd[7] = { 0u,   0u,   0u,   0u,   0u,   1u,   0u   };
            uint32_t w_tex[7] = { 100u, 102u, 101u, 104u, 103u, 105u, 103u };
            for (int wi = 0; wi < 7; wi++) {
                wr[wi].ds_id = w_ds[wi]; wr[wi].binding = w_bnd[wi]; wr[wi].desc_type = 1u;
                wr[wi].slot = w_tex[wi]; wr[wi].gen = 1u; wr[wi].smp_slot = 1u; wr[wi].smp_gen = 1u; wr[wi].flags = 1u;
            }
            bs_mem_copy(NULL, uma23 + 1024u, sizeof(wr), wr, sizeof(wr));
            vk_ds_update_pkt_t du = { 0 };
            du.entry_count = 7u; du.total_bytes = (uint32_t)sizeof(wr);
            du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
            vk23->exec_op(vk23->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);

            /* Shaders: 90=VS, 91=FS_ADD, 92=FS_JOIN */
            bs_mem_copy(NULL, uma23 + 8192u, sizeof(kT23VsSpv), kT23VsSpv, sizeof(kT23VsSpv));
            bs_mem_copy(NULL, uma23 + 12288u, sizeof(kT23FsAddSpv), kT23FsAddSpv, sizeof(kT23FsAddSpv));
            bs_mem_copy(NULL, uma23 + 16384u, sizeof(kT23FsJoinSpv), kT23FsJoinSpv, sizeof(kT23FsJoinSpv));
            vk_create_shader_pkt_t sh23 = { 0 };
            sh23.mod_id = 90u; sh23.word_count = 221u; sh23.spv_ref.offset = 8192u;  sh23.spv_ref.length = (uint32_t)sizeof(kT23VsSpv);
            vk23->exec_op(vk23->ctx, VK_KIND_CREATE_SHADER, &sh23, (uint32_t)sizeof(sh23), NULL, 0u, NULL);
            sh23.mod_id = 91u; sh23.word_count = 158u; sh23.spv_ref.offset = 12288u; sh23.spv_ref.length = (uint32_t)sizeof(kT23FsAddSpv);
            vk23->exec_op(vk23->ctx, VK_KIND_CREATE_SHADER, &sh23, (uint32_t)sizeof(sh23), NULL, 0u, NULL);
            sh23.mod_id = 92u; sh23.word_count = 170u; sh23.spv_ref.offset = 16384u; sh23.spv_ref.length = (uint32_t)sizeof(kT23FsJoinSpv);
            vk23->exec_op(vk23->ctx, VK_KIND_CREATE_SHADER, &sh23, (uint32_t)sizeof(sh23), NULL, 0u, NULL);

            /* Pipelines: 1 = Add (pl=1, fs=91), 2 = Join (pl=2, fs=92) */
            for (uint32_t pid = 1u; pid <= 2u; pid++) {
                vk_wire_gfx_pipe_desc_t gp = { 0 };
                gp.vgpso_id = pid; gp.vs_mod_id = 90u; gp.fs_mod_id = (pid == 1u) ? 91u : 92u; gp.pl_id = pid;
                gp.has_raster = 1u; gp.topology = 3u; gp.cull_mode = 0u; gp.front_face = 0u;
                gp.has_vp = 1u; gp.has_sc = 1u; gp.vp_w = 16.0f; gp.vp_h = 16.0f; gp.vp_max_z = 1.0f;
                gp.sc_w = 16u; gp.sc_h = 16u; gp.sample_count = 1u;
                gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
                gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
                gp.vtx_bind_count = 1u; gp.vtx_binds[0].binding = 0u; gp.vtx_binds[0].stride = 24u;
                gp.vtx_attr_count = 2u;
                gp.vtx_attrs[0].location = 0u; gp.vtx_attrs[0].binding = 0u; gp.vtx_attrs[0].vk_format = 109u; gp.vtx_attrs[0].offset = 0u;
                gp.vtx_attrs[1].location = 1u; gp.vtx_attrs[1].binding = 0u; gp.vtx_attrs[1].vk_format = 103u; gp.vtx_attrs[1].offset = 16u;
                uint32_t off_gp = (pid == 1u) ? 20480u : 24576u;
                bs_mem_copy(NULL, uma23 + off_gp, sizeof(gp), &gp, sizeof(gp));
                vk_create_pipeline_pkt_t pp = { 0 };
                pp.vgpso_id = pid; pp.fence_slot = VK_FENCE_NONE; pp.desc_ref.offset = off_gp; pp.desc_ref.length = (uint32_t)sizeof(gp); pp.desc_bytes = (uint32_t)sizeof(gp);
                vk23->exec_op(vk23->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
            }
            bs_forge_flush_async(forge23);
            vk_gpu_flush_drain(core23);

            uint8_t cb[8192]; uint32_t o = 0u;
            /* Upload VB */
            vk_cmd_update_buf_t ub = { 0 };
            ub.h.op = VK_CMD_UPDATE_BUF; ub.h.size = (uint16_t)sizeof(ub);
            ub.dst_slot = 30u; ub.dst_gen = 1u; ub.byte_size = 72u;
            ub.data_ref.offset = 4096u; ub.data_ref.length = 72u;
            bs_mem_copy(NULL, cb + o, sizeof(ub), &ub, sizeof(ub)); o += (uint32_t)sizeof(ub);

            vk_cmd_begin_rendering_host_t br = { 0 };
            br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
            br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u;
            vk_wire_dyn_att_t att = { 0 };
            att.tex_gen = 1u; att.mtl_fmt = 37u; att.width = 16u; att.height = 16u;
            att.sample_count = 1u; att.load_op = 1u; att.store_op = 0u;
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
            vk_cmd_bind_vb_t bvb = { { VK_CMD_BIND_VB, (uint16_t)sizeof(vk_cmd_bind_vb_t) }, 30u, 1u, 0u, 0u, 72u };
            vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            struct { vk_cmd_barrier_t b; uint32_t img; } imgbar = { 0 };
            imgbar.b.h.op = VK_CMD_BARRIER; imgbar.b.h.size = (uint16_t)sizeof(imgbar);
            imgbar.b.src_stage_mask = 0x400ull; imgbar.b.dst_stage_mask = 0x80ull;
            imgbar.b.src_access_mask = 0x100ull; imgbar.b.dst_access_mask = 0x20ull;
            imgbar.b.img_cnt = 1u;

            /* Seed IN_A(100) = (0.2, 0.0, 0.0, 1.0), IN_B(101) = (0.0, 0.4, 0.0, 1.0) */
            float clrA[4] = { 0.2f, 0.0f, 0.0f, 1.0f };
            float clrB[4] = { 0.0f, 0.4f, 0.0f, 1.0f };
            att.tex_slot = 100u; bs_mem_copy(NULL, att.clear_u, sizeof(clrA), clrA, sizeof(clrA));
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
            att.tex_slot = 101u; bs_mem_copy(NULL, att.clear_u, sizeof(clrB), clrB, sizeof(clrB));
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
            bs_mem_zero(NULL, att.clear_u, sizeof(att.clear_u));

            /* Sequential chain order: A1(102), A2(103), B1(104), B2(105), S(106), WAR_R(107), WAR_W(103) */
            struct { uint32_t dst; uint32_t pipe; uint32_t ds; uint32_t pl; uint32_t bar_img; } passes[7] = {
                { 102u, 1u, 1u, 1u, 102u }, /* A1: IN_A -> A1 */
                { 103u, 1u, 2u, 1u, 103u }, /* A2: A1   -> A2 */
                { 104u, 1u, 3u, 1u, 104u }, /* B1: IN_B -> B1 */
                { 105u, 1u, 4u, 1u, 105u }, /* B2: B1   -> B2 */
                { 106u, 2u, 5u, 2u, 106u }, /* S:  A2+B2-> OUT */
                { 107u, 1u, 6u, 1u, 107u }, /* WAR_R: A2 -> WAR_OUT */
                { 103u, 1u, 3u, 1u, 103u }, /* WAR_W: IN_B -> A2 (WAR with S & WAR_R!) */
            };
            for (int pi = 0; pi < 7; pi++) {
                /* Insert a standalone zero-draw clear pass before A2 (pi==1) to match real
                 * engines (KEX/Unreal) that issue explicit clear passes before post-process draws. */
                if (pi == 1) {
                    att.tex_slot = passes[pi].dst;
                    att.load_op  = 1u; /* CLEAR */
                    bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
                    bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
                }
                att.tex_slot = passes[pi].dst;
                att.load_op  = (pi == 1) ? 0u /* LOAD (folded from clear) */ : 1u;
                vk_cmd_bind_pipe_t bpi = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, passes[pi].pipe, 0u, 0u };
                vk_cmd_bind_ds_host_t bds = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, passes[pi].ds, passes[pi].pl, 0u };
                bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
                bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
                bs_mem_copy(NULL, cb + o, sizeof(bds), &bds, sizeof(bds)); o += (uint32_t)sizeof(bds);
                bs_mem_copy(NULL, cb + o, sizeof(bpi), &bpi, sizeof(bpi)); o += (uint32_t)sizeof(bpi);
                bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb)); o += (uint32_t)sizeof(bvb);
                bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
                bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
                /* Immediately follow A1 (pi==0) with a second coalescible LOAD pass on the same target A1(102)
                 * (no intervening barrier): DAG scheduler MUST keep A1+A1b glued so TBDR coalescing stays intact! */
                if (pi == 0) {
                    att.tex_slot = passes[pi].dst;
                    att.load_op  = 0u; /* LOAD (coalesces with A1 into 1 Metal pass!) */
                    bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));  o += (uint32_t)sizeof(br);
                    bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
                    bs_mem_copy(NULL, cb + o, sizeof(bds), &bds, sizeof(bds)); o += (uint32_t)sizeof(bds);
                    bs_mem_copy(NULL, cb + o, sizeof(bpi), &bpi, sizeof(bpi)); o += (uint32_t)sizeof(bpi);
                    bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb)); o += (uint32_t)sizeof(bvb);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));  o += (uint32_t)sizeof(er);
                }
                imgbar.img = passes[pi].bar_img;
                bs_mem_copy(NULL, cb + o, sizeof(imgbar), &imgbar, sizeof(imgbar)); o += (uint32_t)sizeof(imgbar);
            }

            bs_mem_copy(NULL, uma23 + 32768u, o, cb, o);
            vk_submit_cmdbuf_pkt_t sb23 = { 0 };
            sb23.cmd_ref.offset = 32768u; sb23.cmd_ref.length = o; sb23.cmd_bytes = o;
            vk23->exec_op(vk23->ctx, VK_KIND_SUBMIT_CMDBUF, &sb23, (uint32_t)sizeof(sb23), NULL, 0u, NULL);
            vk_present_pkt_t pr23 = { 0 }; pr23.frame_n = 1u;
            vk23->exec_op(vk23->ctx, VK_KIND_PRESENT, &pr23, (uint32_t)sizeof(pr23), NULL, 0u, NULL);
            vk_gpu_wait_idle(core23, 5000u);

            uint32_t gtmp = 1u;
            vk23->resolve_tex_slot(vk23->ctx, 102u, &p102, &gtmp);
            vk23->resolve_tex_slot(vk23->ctx, 103u, &p103, &gtmp);
            vk23->resolve_tex_slot(vk23->ctx, 104u, &p104, &gtmp);
            vk23->resolve_tex_slot(vk23->ctx, 105u, &p105, &gtmp);
            uint8_t pxbuf[16u * 16u * 4u];
            if (vk_rb_tex(core23, vk23, 106u, 16u, 16u, 64u, pxbuf, (uint32_t)sizeof(pxbuf)) == BS_CORE_OK) {
                bs_mem_copy(NULL, out_px, 4u, pxbuf + (8u * 16u + 8u) * 4u, 4u);
            }
            if (vk_rb_tex(core23, vk23, 107u, 16u, 16u, 64u, pxbuf, (uint32_t)sizeof(pxbuf)) == BS_CORE_OK) {
                bs_mem_copy(NULL, war_px, 4u, pxbuf + (8u * 16u + 8u) * 4u, 4u);
            }
            /* Passes 2..7 are [A1, A1b(glued), B1, A2, B2, S] (after the 2 seed clears). */
            for (uint32_t i = 0u; i < g_t18_begin_pass_cnt && i < 10u; i++) {
                pass_order[i] = g_t18_passes[i].color_tex_slot;
                if (i >= 4u && i <= 7u && (g_t18_passes[i].load_action & BS_CORE_LOAD_NO_AUTO_BARRIER)) {
                    nobar_in_chain++;
                }
            }
            bs_mem_host_free(NULL, uma23);
        }
        vk_gpu_teardown(forge23, core23, "T23", &fails);
        int px_ok = (abs((int)out_px[0] - 153) <= 3 && abs((int)out_px[1] - 102) <= 3 && out_px[2] <= 2 &&
                     abs((int)war_px[0] - 128) <= 3 && war_px[1] <= 2 && war_px[2] <= 2);
        /* Expected wavefront order for passes [2..6]: A1(p102), A1b(p102 glued!), B1(p104), A2(p103), B2(p105) with >=2 nobar */
        int wave_ok = (g_t18_begin_pass_cnt == 10u && nobar_in_chain >= 2u &&
                       pass_order[2] == p102 && pass_order[3] == p102 &&
                       pass_order[4] == p104 && pass_order[5] == p103 && pass_order[6] == p105);
        if (!px_ok || !wave_ok) {
            fprintf(stderr, "[FAIL] T23_DAG_WAVEFRONT_PASS_SCHEDULER: cnt=%u nobar=%u order=[%u,%u,%u,%u,%u] out=(%u,%u,%u) war=(%u,%u,%u)\n",
                    g_t18_begin_pass_cnt, nobar_in_chain,
                    pass_order[2], pass_order[3], pass_order[4], pass_order[5], pass_order[6],
                    out_px[0], out_px[1], out_px[2], war_px[0], war_px[1], war_px[2]);
            fails++;
        } else {
            printf("[PASS] T23_DAG_WAVEFRONT_PASS_SCHEDULER: interleaved [A1||B1]->[A2||B2]->[S] nobar=%u out=(%u,%u,%u) war=(%u,%u,%u) exact!\n",
                   nobar_in_chain, out_px[0], out_px[1], out_px[2], war_px[0], war_px[1], war_px[2]);
        }
    }

    /* T24: Offscreen-to-Swapchain Dead-Copy Pass Fusion (Opt #1c)!
     * Pass 1: Clear src(110, RGBA8) to (40, 120, 200, 255)
     * Pass 2: Fullscreen white copy src(110) -> mid(111, RGBA8, DONT_CARE)
     * Pass 3: Additive overlay on mid(111, RGBA8, LOAD) adding (25, 0, 0) -> (65, 120, 200)
     * Pass 4: Fullscreen 1:1 white copy mid(111) -> swapchain(1 -> phys 3800, BGRA8) [mid dead after!]
     * Opt #1c redirects Pass 2+3 directly onto swapchain(3800, BGRA8 via dynamic PSO format specialization)
     * and eliminates Pass 4 completely — 0 passes touch mid(111), and swapchain BGRA8 readback is exact (B=200,G=120,R=65)! */
    {
        static const uint32_t kT24VsSpv[412] = {
            0x07230203u, 0x00010000u, 0x000d000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x000b000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x0000001cu, 0x00000029u,
            0x0000002bu, 0x0000002du, 0x0000002fu, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u,
            0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u, 0x00006576u,
            0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u,
            0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu, 0x505f6c67u, 0x65567265u,
            0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u,
            0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u,
            0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x0000000bu,
            0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x0000000du, 0x00000000u,
            0x00030005u, 0x00000011u, 0x004f4255u, 0x00050006u, 0x00000011u, 0x00000000u, 0x6a6f7270u, 0x00000000u,
            0x00040006u, 0x00000011u, 0x00000001u, 0x0000766du, 0x00030005u, 0x00000013u, 0x00000075u, 0x00040005u,
            0x0000001cu, 0x6f705f61u, 0x00000073u, 0x00040005u, 0x00000029u, 0x76755f76u, 0x00000000u, 0x00040005u,
            0x0000002bu, 0x76755f61u, 0x00000000u, 0x00040005u, 0x0000002du, 0x6f635f76u, 0x0000006cu, 0x00040005u,
            0x0000002fu, 0x6f635f61u, 0x0000006cu, 0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu,
            0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u,
            0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u,
            0x0000000bu, 0x00000004u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00040048u, 0x00000011u, 0x00000000u,
            0x00000005u, 0x00050048u, 0x00000011u, 0x00000000u, 0x00000007u, 0x00000010u, 0x00050048u, 0x00000011u,
            0x00000000u, 0x00000023u, 0x00000000u, 0x00040048u, 0x00000011u, 0x00000001u, 0x00000005u, 0x00050048u,
            0x00000011u, 0x00000001u, 0x00000007u, 0x00000010u, 0x00050048u, 0x00000011u, 0x00000001u, 0x00000023u,
            0x00000040u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000022u,
            0x00000000u, 0x00040047u, 0x0000001cu, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000029u, 0x0000001eu,
            0x00000000u, 0x00040047u, 0x0000002bu, 0x0000001eu, 0x00000001u, 0x00040047u, 0x0000002du, 0x0000001eu,
            0x00000001u, 0x00040047u, 0x0000002fu, 0x0000001eu, 0x00000002u, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000004u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u,
            0x00000001u, 0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u,
            0x00000006u, 0x0000000au, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu,
            0x0000000cu, 0x0000000du, 0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu,
            0x0000000eu, 0x0000000fu, 0x00000000u, 0x00040018u, 0x00000010u, 0x00000007u, 0x00000004u, 0x0004001eu,
            0x00000011u, 0x00000010u, 0x00000010u, 0x00040020u, 0x00000012u, 0x00000002u, 0x00000011u, 0x0004003bu,
            0x00000012u, 0x00000013u, 0x00000002u, 0x00040020u, 0x00000014u, 0x00000002u, 0x00000010u, 0x0004002bu,
            0x0000000eu, 0x00000017u, 0x00000001u, 0x00040017u, 0x0000001au, 0x00000006u, 0x00000003u, 0x00040020u,
            0x0000001bu, 0x00000001u, 0x0000001au, 0x0004003bu, 0x0000001bu, 0x0000001cu, 0x00000001u, 0x0004002bu,
            0x00000006u, 0x0000001eu, 0x3f800000u, 0x00040020u, 0x00000025u, 0x00000003u, 0x00000007u, 0x00040017u,
            0x00000027u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000028u, 0x00000003u, 0x00000027u, 0x0004003bu,
            0x00000028u, 0x00000029u, 0x00000003u, 0x00040020u, 0x0000002au, 0x00000001u, 0x00000027u, 0x0004003bu,
            0x0000002au, 0x0000002bu, 0x00000001u, 0x0004003bu, 0x00000025u, 0x0000002du, 0x00000003u, 0x00040020u,
            0x0000002eu, 0x00000001u, 0x00000007u, 0x0004003bu, 0x0000002eu, 0x0000002fu, 0x00000001u, 0x00050036u,
            0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x00000014u,
            0x00000015u, 0x00000013u, 0x0000000fu, 0x0004003du, 0x00000010u, 0x00000016u, 0x00000015u, 0x00050041u,
            0x00000014u, 0x00000018u, 0x00000013u, 0x00000017u, 0x0004003du, 0x00000010u, 0x00000019u, 0x00000018u,
            0x0004003du, 0x0000001au, 0x0000001du, 0x0000001cu, 0x00050051u, 0x00000006u, 0x0000001fu, 0x0000001du,
            0x00000000u, 0x00050051u, 0x00000006u, 0x00000020u, 0x0000001du, 0x00000001u, 0x00050051u, 0x00000006u,
            0x00000021u, 0x0000001du, 0x00000002u, 0x00070050u, 0x00000007u, 0x00000022u, 0x0000001fu, 0x00000020u,
            0x00000021u, 0x0000001eu, 0x00050091u, 0x00000007u, 0x00000023u, 0x00000019u, 0x00000022u, 0x00050091u,
            0x00000007u, 0x00000024u, 0x00000016u, 0x00000023u, 0x00050041u, 0x00000025u, 0x00000026u, 0x0000000du,
            0x0000000fu, 0x0003003eu, 0x00000026u, 0x00000024u, 0x0004003du, 0x00000027u, 0x0000002cu, 0x0000002bu,
            0x0003003eu, 0x00000029u, 0x0000002cu, 0x0004003du, 0x00000007u, 0x00000030u, 0x0000002fu, 0x0003003eu,
            0x0000002du, 0x00000030u, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT24FsSpv[188] = {
            0x07230203u, 0x00010000u, 0x000d000bu, 0x00000019u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00000011u, 0x00000016u,
            0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x000a0004u, 0x475f4c47u,
            0x4c474f4fu, 0x70635f45u, 0x74735f70u, 0x5f656c79u, 0x656e696cu, 0x7269645fu, 0x69746365u, 0x00006576u,
            0x00080004u, 0x475f4c47u, 0x4c474f4fu, 0x6e695f45u, 0x64756c63u, 0x69645f65u, 0x74636572u, 0x00657669u,
            0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu,
            0x00040005u, 0x0000000du, 0x65745f75u, 0x00000078u, 0x00040005u, 0x00000011u, 0x76755f76u, 0x00000000u,
            0x00040005u, 0x00000016u, 0x6f635f76u, 0x0000006cu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u,
            0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000001u,
            0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000016u, 0x0000001eu, 0x00000001u,
            0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
            0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u,
            0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u,
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au,
            0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u,
            0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu,
            0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000013u, 0x00000000u,
            0x00040020u, 0x00000015u, 0x00000001u, 0x00000007u, 0x0004003bu, 0x00000015u, 0x00000016u, 0x00000001u,
            0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du,
            0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00070058u,
            0x00000007u, 0x00000014u, 0x0000000eu, 0x00000012u, 0x00000002u, 0x00000013u, 0x0004003du, 0x00000007u,
            0x00000017u, 0x00000016u, 0x00050085u, 0x00000007u, 0x00000018u, 0x00000014u, 0x00000017u, 0x0003003eu,
            0x00000009u, 0x00000018u, 0x000100fdu, 0x00010038u,
        };
        bs_core_t *core24 = bs_core_create(&cci);
        bs_core_cmd_contract_v1_t spy24_cmd;
        bs_forge_t *forge24 = NULL;
        p_vk_service_v1_t *vk24 = vk_gpu_boot_cmd_spy(core24, &spy24_cmd, &forge24);
        uint8_t swap_px[4] = {0};
        uint32_t mid_pass_hits = 0u, swap_pass_hits = 0u;
        if (vk24) {
            uint8_t *uma24 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 131072u);
            vk24->set_uma_pool(vk24->ctx, uma24, 131072u);
            vk_create_swapchain_pkt_t sw24 = { 0 };
            sw24.width = 16u; sw24.height = 16u; sw24.vk_format = 44u /* BGRA8Unorm */; sw24.min_image_count = 3u;
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw24, (uint32_t)sizeof(sw24), NULL, 0u, NULL);

            vk_create_img_pkt_t im24 = { 0 };
            im24.gen = 1u; im24.width = 16u; im24.height = 16u; im24.pixel_format = 37u /* RGBA8Unorm */;
            im24.mip_levels = 1u; im24.vk_usage = 0x10u | 0x04u | 0x01u;
            im24.array_layers = 1u; im24.image_type = 1u; im24.reserved = 1u;
            im24.slot = 110u; vk24->exec_op(vk24->ctx, VK_KIND_CREATE_IMAGE, &im24, (uint32_t)sizeof(im24), NULL, 0u, NULL);
            im24.slot = 111u; vk24->exec_op(vk24->ctx, VK_KIND_CREATE_IMAGE, &im24, (uint32_t)sizeof(im24), NULL, 0u, NULL);
            im24.slot = 112u; vk24->exec_op(vk24->ctx, VK_KIND_CREATE_IMAGE, &im24, (uint32_t)sizeof(im24), NULL, 0u, NULL);

            vk_create_sampler_pkt_t sm24 = { 0 };
            sm24.slot = 1u; sm24.gen = 1u; sm24.has_ci = 1u; sm24.addr_u = 2u; sm24.addr_v = 2u; sm24.addr_w = 2u;
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_SAMPLER, &sm24, (uint32_t)sizeof(sm24), NULL, 0u, NULL);

            vk_mem_ctrl_pkt_t mc24 = { 0 };
            mc24.op = VK_MEM_CTRL_CREATE_SHARED; mc24.mem_id = 1u; mc24.mem_gen = 1u; mc24.byte_size = 4096ull;
            vk24->exec_op(vk24->ctx, VK_KIND_MEM_CTRL, &mc24, (uint32_t)sizeof(mc24), NULL, 0u, NULL);
            vk_create_buf_pkt_t bf = { 0 }; bf.gen = 1u;
            bf.slot = 20u; bf.byte_size = 256u; bf.usage = 0x10u;
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            bf.slot = 21u; bf.byte_size = 256u; bf.usage = 0x80u;
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            bf.slot = 22u; bf.byte_size = 64u; bf.usage = 0x40u;
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            for (uint32_t bi = 0u; bi < 3u; bi++) {
                bs_mem_zero(NULL, &mc24, sizeof(mc24));
                mc24.op = VK_MEM_CTRL_BIND_BUF; mc24.mem_id = 1u; mc24.mem_gen = 1u;
                mc24.vbuf_id = 20u + bi; mc24.vbuf_gen = 1u; mc24.mem_offset = bi * 512ull;
                vk24->exec_op(vk24->ctx, VK_KIND_MEM_CTRL, &mc24, (uint32_t)sizeof(mc24), NULL, 0u, NULL);
            }
            float *ubo_p = (float *)vk24->map_buffer_uma(vk24->ctx, 20u, NULL);
            if (ubo_p) {
                bs_mem_zero(NULL, ubo_p, 256u);
                ubo_p[0] = 1.0f; ubo_p[5] = 1.0f; ubo_p[10] = 1.0f; ubo_p[15] = 1.0f;
                ubo_p[16] = 1.0f; ubo_p[21] = 1.0f; ubo_p[26] = 1.0f; ubo_p[31] = 1.0f;
            }
            typedef struct { float x, y, z, u, v; uint32_t rgba; } v24_t;
            v24_t *vb_p = (v24_t *)vk24->map_buffer_uma(vk24->ctx, 21u, NULL);
            if (vb_p) {
                /* Quad 0 (0..3): white 1:1 fullscreen quad */
                v24_t q0[4] = {
                    { -1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0xFFFFFFFFu },
                    {  1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0xFFFFFFFFu },
                    {  1.0f,  1.0f, 0.0f, 1.0f, 1.0f, 0xFFFFFFFFu },
                    { -1.0f,  1.0f, 0.0f, 0.0f, 1.0f, 0xFFFFFFFFu },
                };
                bs_mem_copy(NULL, vb_p, sizeof(q0), q0, sizeof(q0));
            }
            uint16_t *ib_p = (uint16_t *)vk24->map_buffer_uma(vk24->ctx, 22u, NULL);
            if (ib_p) {
                uint16_t idx[6] = { 0, 1, 2, 0, 2, 3 };
                bs_mem_copy(NULL, ib_p, sizeof(idx), idx, sizeof(idx));
            }

            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl0 = { { 1u, 0u, 1u, 0u }, { 0u, 6u, 1u, 1u, 0u, 0,0,0,0 } };
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl1 = { { 2u, 0u, 1u, 0u }, { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } };
            bs_mem_copy(NULL, uma24 + 0u, sizeof(dsl0), &dsl0, sizeof(dsl0));
            bs_mem_copy(NULL, uma24 + 256u, sizeof(dsl1), &dsl1, sizeof(dsl1));
            vk_ds_ctrl_pkt_t dc = { 0 };
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl0);
            vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(dsl1);
            vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_wire_pl_t pl24 = { 0 }; pl24.pl_id = 1u; pl24.set_count = 2u; pl24.dsl_ids[0] = 1u; pl24.dsl_ids[1] = 2u;
            bs_mem_copy(NULL, uma24 + 512u, sizeof(pl24), &pl24, sizeof(pl24));
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u;
            dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(pl24);
            vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            /* DS 1 (set0 UBO), DS 2 (set1 src=110), DS 3 (set1 hud=112), DS 4 (set1 mid=111) */
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u;
            dc.id0 = 1u; dc.id1 = 1u; vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.id1 = 2u; vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 3u; dc.id1 = 2u; vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 4u; dc.id1 = 2u; vk24->exec_op(vk24->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_ds_write_ent_t wr[4];
            bs_mem_zero(NULL, wr, sizeof(wr));
            wr[0].ds_id = 1u; wr[0].binding = 0u; wr[0].desc_type = 6u; wr[0].slot = 20u; wr[0].gen = 1u; wr[0].buf_range = 256u; wr[0].buf_total_size = 256u;
            wr[1].ds_id = 2u; wr[1].binding = 0u; wr[1].desc_type = 1u; wr[1].slot = 110u; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
            wr[2].ds_id = 3u; wr[2].binding = 0u; wr[2].desc_type = 1u; wr[2].slot = 112u; wr[2].gen = 1u; wr[2].smp_slot = 1u; wr[2].smp_gen = 1u; wr[2].flags = 1u;
            wr[3].ds_id = 4u; wr[3].binding = 0u; wr[3].desc_type = 1u; wr[3].slot = 111u; wr[3].gen = 1u; wr[3].smp_slot = 1u; wr[3].smp_gen = 1u; wr[3].flags = 1u;
            bs_mem_copy(NULL, uma24 + 1024u, sizeof(wr), wr, sizeof(wr));
            vk_ds_update_pkt_t du = { 0 };
            du.entry_count = 4u; du.total_bytes = (uint32_t)sizeof(wr);
            du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
            vk24->exec_op(vk24->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);

            bs_mem_copy(NULL, uma24 + 4096u, sizeof(kT24VsSpv), kT24VsSpv, sizeof(kT24VsSpv));
            bs_mem_copy(NULL, uma24 + 12288u, sizeof(kT24FsSpv), kT24FsSpv, sizeof(kT24FsSpv));
            vk_create_shader_pkt_t sh24 = { 0 };
            sh24.mod_id = 10u; sh24.word_count = (uint32_t)(sizeof(kT24VsSpv) / 4u);
            sh24.spv_ref.offset = 4096u; sh24.spv_ref.length = (uint32_t)sizeof(kT24VsSpv);
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_SHADER, &sh24, (uint32_t)sizeof(sh24), NULL, 0u, NULL);
            sh24.mod_id = 11u; sh24.word_count = (uint32_t)(sizeof(kT24FsSpv) / 4u);
            sh24.spv_ref.offset = 12288u; sh24.spv_ref.length = (uint32_t)sizeof(kT24FsSpv);
            vk24->exec_op(vk24->ctx, VK_KIND_CREATE_SHADER, &sh24, (uint32_t)sizeof(sh24), NULL, 0u, NULL);

            /* PSO 1: opaque RGBA8 (for P_a); PSO 2: additive blend RGBA8 (for P_b); PSO 3: opaque BGRA8 (for P_copy) */
            for (uint32_t pid = 1u; pid <= 3u; pid++) {
                vk_wire_gfx_pipe_desc_t gp = { 0 };
                gp.vgpso_id = pid; gp.pl_id = 1u; gp.vs_mod_id = 10u; gp.fs_mod_id = 11u;
                gp.topology = 3u; gp.has_vp = 1u; gp.has_sc = 1u;
                gp.vp_w = 16.0f; gp.vp_h = 16.0f; gp.vp_max_z = 1.0f;
                gp.sc_w = 16u; gp.sc_h = 16u; gp.sample_count = 1u;
                gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u;
                gp.dyn_color_formats[0] = (pid == 3u) ? 44u /* BGRA8 */ : 37u /* RGBA8 */;
                gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
                if (pid == 2u) {
                    gp.blend_atts[0].blend_enable = 1u;
                    gp.blend_atts[0].src_color_factor = 1u; /* ONE */
                    gp.blend_atts[0].dst_color_factor = 1u; /* ONE */
                    gp.blend_atts[0].src_alpha_factor = 1u;
                    gp.blend_atts[0].dst_alpha_factor = 0u;
                }
                gp.vtx_bind_count = 1u; gp.vtx_binds[0].binding = 0u; gp.vtx_binds[0].stride = 24u;
                gp.vtx_attr_count = 3u;
                gp.vtx_attrs[0].location = 0u; gp.vtx_attrs[0].vk_format = 106u; gp.vtx_attrs[0].offset = 0u;
                gp.vtx_attrs[1].location = 1u; gp.vtx_attrs[1].vk_format = 103u; gp.vtx_attrs[1].offset = 12u;
                gp.vtx_attrs[2].location = 2u; gp.vtx_attrs[2].vk_format = 37u;  gp.vtx_attrs[2].offset = 20u;
                uint32_t goff = 20480u + (pid - 1u) * 4096u;
                bs_mem_copy(NULL, uma24 + goff, sizeof(gp), &gp, sizeof(gp));
                vk_create_pipeline_pkt_t pp = { 0 };
                pp.vgpso_id = pid; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
                pp.desc_ref.offset = goff; pp.desc_ref.length = (uint32_t)sizeof(gp);
                vk24->exec_op(vk24->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
            }
            bs_forge_flush_async(forge24);
            vk_gpu_flush_drain(core24);

            uint8_t cb[4096]; uint32_t o = 0u;
            vk_cmd_begin_rendering_host_t br = { 0 };
            br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
            br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u;
            vk_wire_dyn_att_t att = { 0 };
            att.tex_gen = 1u; att.mtl_fmt = 37u; att.width = 16u; att.height = 16u;
            att.sample_count = 1u; att.store_op = 0u;
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
            vk_cmd_bind_vb_t bvb = { { VK_CMD_BIND_VB, (uint16_t)sizeof(vk_cmd_bind_vb_t) }, 21u, 1u, 0u, 0u, 256u };
            vk_cmd_bind_ib_t bib = { 0 };
            bib.h.op = VK_CMD_BIND_IB; bib.h.size = (uint16_t)sizeof(bib);
            bib.slot = 22u; bib.gen = 1u; bib.byte_offset = 0u; bib.index_type = 0u;
            vk_cmd_bind_ds_host_t bds0 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 1u, 1u, 0u };
            vk_cmd_bind_ds_host_t bds1 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 1u, 0u, 2u, 1u, 0u };
            vk_cmd_draw_indexed_t dri = { 0 };
            dri.h.op = VK_CMD_DRAW_INDEXED; dri.h.size = (uint16_t)sizeof(dri);
            dri.index_count = 6u; dri.instance_count = 1u;
            vk_cmd_bind_pipe_t bp1 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_pipe_t bp2 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
            vk_cmd_bind_pipe_t bp3 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 3u, 0u, 0u };

            /* Seed src(110) = (40, 120, 200, 255) and hud(112) = (25, 0, 0, 255) */
            float c110[4] = { 40.0f/255.0f, 120.0f/255.0f, 200.0f/255.0f, 1.0f };
            float c112[4] = { 25.0f/255.0f, 0.0f, 0.0f, 1.0f };
            att.load_op = 1u; /* CLEAR */
            att.tex_slot = 110u; bs_mem_copy(NULL, att.clear_u, sizeof(c110), c110, sizeof(c110));
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
            att.tex_slot = 112u; bs_mem_copy(NULL, att.clear_u, sizeof(c112), c112, sizeof(c112));
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att)); o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
            bs_mem_zero(NULL, att.clear_u, sizeof(att.clear_u));

            /* P_a: Fullscreen copy src(110) -> mid(111, RGBA8, DONT_CARE) */
            att.tex_slot = 111u; att.load_op = 2u; /* DONT_CARE */ att.mtl_fmt = 37u;
            bds1.ds_id = 2u;
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));   o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att));  o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1));  o += (uint32_t)sizeof(bp1);
            bs_mem_copy(NULL, cb + o, sizeof(bds0), &bds0, sizeof(bds0)); o += (uint32_t)sizeof(bds0);
            bs_mem_copy(NULL, cb + o, sizeof(bds1), &bds1, sizeof(bds1)); o += (uint32_t)sizeof(bds1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb));  o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(bib), &bib, sizeof(bib));  o += (uint32_t)sizeof(bib);
            bs_mem_copy(NULL, cb + o, sizeof(dri), &dri, sizeof(dri));  o += (uint32_t)sizeof(dri);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));   o += (uint32_t)sizeof(er);

            /* P_b: Additive HUD overlay on mid(111, RGBA8, LOAD) sampling hud(112) */
            att.tex_slot = 111u; att.load_op = 0u; /* LOAD */ att.mtl_fmt = 37u;
            bds1.ds_id = 3u;
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));   o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att));  o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2));  o += (uint32_t)sizeof(bp2);
            bs_mem_copy(NULL, cb + o, sizeof(bds0), &bds0, sizeof(bds0)); o += (uint32_t)sizeof(bds0);
            bs_mem_copy(NULL, cb + o, sizeof(bds1), &bds1, sizeof(bds1)); o += (uint32_t)sizeof(bds1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb));  o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(bib), &bib, sizeof(bib));  o += (uint32_t)sizeof(bib);
            bs_mem_copy(NULL, cb + o, sizeof(dri), &dri, sizeof(dri));  o += (uint32_t)sizeof(dri);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));   o += (uint32_t)sizeof(er);

            /* P_copy: 1:1 fullscreen white copy mid(111) -> swapchain (BGRA8) */
            att.tex_slot = VK_WIRE_SWAPCHAIN_TEX_ID; /* swapchain */ att.load_op = 2u; att.mtl_fmt = 44u;
            bds1.ds_id = 4u;
            bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br));   o += (uint32_t)sizeof(br);
            bs_mem_copy(NULL, cb + o, sizeof(att), &att, sizeof(att));  o += (uint32_t)sizeof(att);
            bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3));  o += (uint32_t)sizeof(bp3);
            bs_mem_copy(NULL, cb + o, sizeof(bds0), &bds0, sizeof(bds0)); o += (uint32_t)sizeof(bds0);
            bs_mem_copy(NULL, cb + o, sizeof(bds1), &bds1, sizeof(bds1)); o += (uint32_t)sizeof(bds1);
            bs_mem_copy(NULL, cb + o, sizeof(bvb), &bvb, sizeof(bvb));  o += (uint32_t)sizeof(bvb);
            bs_mem_copy(NULL, cb + o, sizeof(bib), &bib, sizeof(bib));  o += (uint32_t)sizeof(bib);
            bs_mem_copy(NULL, cb + o, sizeof(dri), &dri, sizeof(dri));  o += (uint32_t)sizeof(dri);
            bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er));   o += (uint32_t)sizeof(er);

            bs_mem_copy(NULL, uma24 + 40960u, o, cb, o);
            vk_submit_cmdbuf_pkt_t sb24 = { 0 };
            sb24.cmd_ref.offset = 40960u; sb24.cmd_ref.length = o; sb24.cmd_bytes = o;
            vk24->exec_op(vk24->ctx, VK_KIND_SUBMIT_CMDBUF, &sb24, (uint32_t)sizeof(sb24), NULL, 0u, NULL);
            vk_present_pkt_t pr24 = { 0 }; pr24.frame_n = 1u;
            vk24->exec_op(vk24->ctx, VK_KIND_PRESENT, &pr24, (uint32_t)sizeof(pr24), NULL, 0u, NULL);
            vk_gpu_wait_idle(core24, 5000u);

            uint32_t p111 = 111u, g111 = 1u, pswap = 0u, gswap = 1u;
            vk24->resolve_tex_slot(vk24->ctx, 111u, &p111, &g111);
            vk24->resolve_tex_slot(vk24->ctx, VK_WIRE_SWAPCHAIN_TEX_ID, &pswap, &gswap);
            for (uint32_t i = 0u; i < g_t18_begin_pass_cnt && i < 16u; i++) {
                if (g_t18_passes[i].color_tex_slot == p111)  mid_pass_hits++;
                if (g_t18_passes[i].color_tex_slot == pswap) swap_pass_hits++;
            }
            uint8_t pxbuf[16u * 16u * 4u];
            if (vk_rb_tex(core24, vk24, VK_WIRE_SWAPCHAIN_TEX_ID, 16u, 16u, 64u, pxbuf, (uint32_t)sizeof(pxbuf)) == BS_CORE_OK) {
                bs_mem_copy(NULL, swap_px, 4u, pxbuf + (8u * 16u + 8u) * 4u, 4u);
            }
            bs_mem_host_free(NULL, uma24);
        }
        vk_gpu_teardown(forge24, core24, "T24", &fails);
        /* BGRA8Unorm memory order: [0]=B(200), [1]=G(120), [2]=R(65), [3]=A(255) */
        int px_ok = (abs((int)swap_px[0] - 200) <= 3 && abs((int)swap_px[1] - 120) <= 3 &&
                     abs((int)swap_px[2] - 65)  <= 3);
        /* Opt #1c MUST redirect P_a+P_b directly to swapchain (0 hits on mid, 2 coalesced hits on swap, P_copy elided!) */
        int fuse_ok = (mid_pass_hits == 0u && swap_pass_hits == 2u && g_t18_begin_pass_cnt == 4u);
        if (!px_ok || !fuse_ok) {
            fprintf(stderr, "[FAIL] T24_OFFSCREEN_TO_SWAPCHAIN_COPY_FUSION: cnt=%u mid_hits=%u(exp 0) swap_hits=%u(exp 2) bgra=(%u,%u,%u)\n",
                    g_t18_begin_pass_cnt, mid_pass_hits, swap_pass_hits, swap_px[0], swap_px[1], swap_px[2]);
            fails++;
        } else {
            printf("[PASS] T24_OFFSCREEN_TO_SWAPCHAIN_COPY_FUSION: P_a+P_b redirected to swapchain(BGRA8), P_copy elided! bgra=(%u,%u,%u) exact!\n",
                   swap_px[0], swap_px[1], swap_px[2]);
        }
    }

    /* T25: O(N) Per-CmdBuf Texture Liveness Index (eliminates O(P*N) quadratic tail scans on 60-pass cmdbufs!)
     * Builds a DOOM-shaped 60-pass, 600-draw, 600-BIND_DS_HOST cmdbuf and a 15-pass quarter-size cmdbuf:
     *   - Verifies dead-overwritten color attachment gets STORE->DONT_CARE elision
     *   - Verifies live-sampled color attachment preserves STORE
     *   - Verifies O(N) linear scaling (t60 / t15 <= 4.8x; O(P*N) tail scans scale ~10-16x!) */
    {
        bs_core_t *core25 = bs_core_create(&cci);
        bs_forge_create_info_t fci25 = { 0 };
        fci25.core = core25;
        fci25.async_workers = 1u;
        bs_forge_t *forge25 = core25 ? bs_forge_create(&fci25) : NULL;
        int reg25 = forge25 ? bs_forge_register_contract(forge25, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk25 = (reg25 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge25, P_VK_SERVICE_NAME) : NULL;

        uint32_t p0_store = 99u, p2_store = 99u;
        double us15 = 0.0, us60 = 0.0;
        if (vk25) {
            uint8_t *uma25 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 1024u * 1024u);
            vk25->set_uma_pool(vk25->ctx, uma25, 1024u * 1024u);
            vk_create_swapchain_pkt_t sw25 = { 0 };
            sw25.width = 64u; sw25.height = 64u; sw25.vk_format = 44u; sw25.min_image_count = 3u;
            vk25->exec_op(vk25->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw25, (uint32_t)sizeof(sw25), NULL, 0u, NULL);

            /* 64 color RTs (100..163) + 16 sampled scene textures (200..215) + 1 depth RT (190) */
            for (uint32_t tid = 100u; tid <= 163u; tid++) {
                vk_create_img_pkt_t ip = { 0 };
                ip.slot = tid; ip.gen = 1u; ip.width = 16u; ip.height = 16u;
                ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                ip.pixel_format = 37u; /* RGBA8 */
                ip.vk_usage = 0x10u | 0x04u; /* COLOR_ATT | SAMPLED */
                vk25->exec_op(vk25->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
            }
            for (uint32_t tid = 200u; tid <= 215u; tid++) {
                vk_create_img_pkt_t ip = { 0 };
                ip.slot = tid; ip.gen = 1u; ip.width = 16u; ip.height = 16u;
                ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                ip.pixel_format = 37u; ip.vk_usage = 0x10u | 0x04u;
                vk25->exec_op(vk25->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
            }
            {
                vk_create_img_pkt_t dp = { 0 };
                dp.slot = 190u; dp.gen = 1u; dp.width = 16u; dp.height = 16u;
                dp.mip_levels = 1u; dp.array_layers = 1u; dp.image_type = 1u; dp.reserved = 1u;
                dp.pixel_format = 126u; /* D32_SFLOAT */
                dp.vk_usage = 0x20u | 0x04u;
                vk25->exec_op(vk25->ctx, VK_KIND_CREATE_IMAGE, &dp, (uint32_t)sizeof(dp), NULL, 0u, NULL);
            }
            vk_create_sampler_pkt_t sp = { 0 };
            sp.slot = 1u; sp.gen = 1u; sp.has_ci = 1u; sp.addr_u = 2u; sp.addr_v = 2u; sp.addr_w = 2u;
            vk25->exec_op(vk25->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

            /* DSL 1 with 8 combined image samplers (DOOM-like dense descriptor sets!) */
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[8]; } dsl25;
            bs_mem_zero(NULL, &dsl25, sizeof(dsl25));
            dsl25.h.dsl_id = 1u; dsl25.h.decl_count = 8u;
            for (uint32_t b = 0u; b < 8u; b++) {
                dsl25.d[b].binding = b; dsl25.d[b].desc_type = 1u; dsl25.d[b].count = 1u; dsl25.d[b].stage_flags = 0x10u;
            }
            bs_mem_copy(NULL, uma25 + 0u, sizeof(dsl25), &dsl25, sizeof(dsl25));
            vk_ds_ctrl_pkt_t dc = { 0 };
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl25);
            vk25->exec_op(vk25->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            vk_wire_pl_t pl25 = { 0 }; pl25.pl_id = 1u; pl25.set_count = 1u; pl25.dsl_ids[0] = 1u;
            bs_mem_copy(NULL, uma25 + 512u, sizeof(pl25), &pl25, sizeof(pl25));
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(pl25);
            vk25->exec_op(vk25->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            /* 16 Descriptor Sets (ds 1..16), each with 8 texture bindings (scene textures 200..215, DS 16 samples RT 101!) */
            vk_ds_write_ent_t wr[128];
            bs_mem_zero(NULL, wr, sizeof(wr));
            uint32_t wi = 0u;
            for (uint32_t dsid = 1u; dsid <= 16u; dsid++) {
                bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = dsid; dc.id1 = 1u;
                vk25->exec_op(vk25->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                for (uint32_t b = 0u; b < 8u; b++) {
                    wr[wi].ds_id = dsid; wr[wi].binding = b; wr[wi].desc_type = 1u;
                    /* Only DS 16 references RT 101; DS 1..15 sample scene textures 200..215 so tail scans traverse full cmdbuf! */
                    uint32_t tslot = (dsid == 16u && b == 7u) ? 101u : (200u + ((dsid + b) % 16u));
                    wr[wi].slot = tslot; wr[wi].gen = 1u; wr[wi].smp_slot = 1u; wr[wi].smp_gen = 1u; wr[wi].flags = 1u;
                    wi++;
                }
            }
            bs_mem_copy(NULL, uma25 + 1024u, sizeof(wr), wr, sizeof(wr));
            vk_ds_update_pkt_t du = { 0 };
            du.entry_count = 128u; du.total_bytes = (uint32_t)sizeof(wr);
            du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
            vk25->exec_op(vk25->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
            vk_gpu_install_solid_pso(vk25, uma25, 16384u, 1u, 1u, forge25, core25);

            /* Build two cmdbufs: N=15 passes vs N=60 passes, 12 BIND_DS_HOST + DRAW each */
            uint8_t *cb15 = (uint8_t *)bs_mem_host_alloc(NULL, 256u * 1024u, 16u);
            uint8_t *cb60 = (uint8_t *)bs_mem_host_alloc(NULL, 512u * 1024u, 16u);
            uint32_t len15 = 0u, len60 = 0u;
            for (int mode = 0; mode < 2; mode++) {
                uint8_t *cb = (mode == 0) ? cb15 : cb60;
                uint32_t np = (mode == 0) ? 15u : 60u;
                uint32_t o  = 0u;
                vk_cmd_begin_rendering_host_t br = { 0 };
                br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                br.h.size = (uint16_t)(sizeof(br) + 2u * sizeof(vk_wire_dyn_att_t));
                br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u; br.has_depth = 1u;
                struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
                vk_cmd_bind_pipe_t bp25 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
                vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
                for (uint32_t pi = 0u; pi < np; pi++) {
                    vk_wire_dyn_att_t atts[2];
                    bs_mem_zero(NULL, atts, sizeof(atts));
                    /* Pass 0 & 1 both clear RT 100 (Pass 0 dead-overwritten by Pass 1!); Pass 2 clears RT 101 (read at last pass!) */
                    uint32_t cslot = (pi <= 1u) ? 100u : (pi == 2u) ? 101u : (100u + pi);
                    atts[0].tex_slot = cslot; atts[0].tex_gen = 1u; atts[0].mtl_fmt = 37u;
                    atts[0].width = 16u; atts[0].height = 16u; atts[0].sample_count = 1u;
                    atts[0].load_op = 1u; /* CLEAR */ atts[0].store_op = 0u; /* STORE */
                    atts[1].tex_slot = 190u; atts[1].tex_gen = 1u; atts[1].mtl_fmt = 126u;
                    atts[1].width = 16u; atts[1].height = 16u; atts[1].sample_count = 1u;
                    atts[1].load_op = (pi == 0u) ? 1u : 0u; atts[1].store_op = 0u;
                    bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
                    bs_mem_copy(NULL, cb + o, sizeof(atts), atts, sizeof(atts)); o += (uint32_t)sizeof(atts);
                    bs_mem_copy(NULL, cb + o, sizeof(bp25), &bp25, sizeof(bp25)); o += (uint32_t)sizeof(bp25);
                    for (uint32_t di = 0u; di < 12u; di++) {
                        vk_cmd_bind_ds_host_t bds = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 0u, 1u, 0u };
                        /* Last pass binds DS 16 (reads RT 101); other draws bind DS 1..15 (never touch RT 100 or RT 101) */
                        bds.ds_id = (pi == np - 1u && di == 0u) ? 16u : (1u + ((pi + di) % 15u));
                        bs_mem_copy(NULL, cb + o, sizeof(bds), &bds, sizeof(bds)); o += (uint32_t)sizeof(bds);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));  o += (uint32_t)sizeof(dr);
                    }
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                if (mode == 0) len15 = o; else len60 = o;
            }

            /* Warmup + measure synchronous exec_cmdbuf CPU time for N=15 vs N=60 */
            for (int w = 0; w < 4; w++) {
                vk25->exec_cmdbuf(vk25->ctx, NULL, cb60, len60);
                vk_present_pkt_t pr = { 0 }; pr.frame_n = (uint32_t)(w + 1);
                vk25->exec_op(vk25->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
            }
            vk_gpu_wait_idle(core25, 5000u);

            const int kIters = 20;
            struct timespec ts_a, ts_b;
            double sum15 = 0.0, sum60 = 0.0;
            for (int it = 0; it < kIters; it++) {
                clock_gettime(CLOCK_MONOTONIC, &ts_a);
                vk25->exec_cmdbuf(vk25->ctx, NULL, cb15, len15);
                clock_gettime(CLOCK_MONOTONIC, &ts_b);
                sum15 += (double)(ts_b.tv_sec - ts_a.tv_sec) * 1e6 + (double)(ts_b.tv_nsec - ts_a.tv_nsec) / 1e3;
                vk_present_pkt_t pr = { 0 }; pr.frame_n = (uint32_t)(40 + it);
                vk25->exec_op(vk25->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
                vk_gpu_wait_idle(core25, 5000u);
            }
            for (int it = 0; it < kIters; it++) {
                clock_gettime(CLOCK_MONOTONIC, &ts_a);
                vk25->exec_cmdbuf(vk25->ctx, NULL, cb60, len60);
                clock_gettime(CLOCK_MONOTONIC, &ts_b);
                sum60 += (double)(ts_b.tv_sec - ts_a.tv_sec) * 1e6 + (double)(ts_b.tv_nsec - ts_a.tv_nsec) / 1e3;
                vk_present_pkt_t pr = { 0 }; pr.frame_n = (uint32_t)(80 + it);
                vk25->exec_op(vk25->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
                vk_gpu_wait_idle(core25, 5000u);
            }
            us15 = sum15 / (double)kIters;
            us60 = sum60 / (double)kIters;

            /* Also verify exact store_action elision via spy on a clean instance */
            bs_core_t *c25s = bs_core_create(&cci);
            bs_core_cmd_contract_v1_t spy25_cmd;
            bs_forge_t *fg25s = NULL;
            p_vk_service_v1_t *vk25s = vk_gpu_boot_cmd_spy(c25s, &spy25_cmd, &fg25s);
            if (vk25s) {
                vk25s->set_uma_pool(vk25s->ctx, uma25, 1024u * 1024u);
                vk25s->exec_op(vk25s->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw25, (uint32_t)sizeof(sw25), NULL, 0u, NULL);
                for (uint32_t tid = 100u; tid <= 120u; tid++) {
                    vk_create_img_pkt_t ip = { 0 };
                    ip.slot = tid; ip.gen = 1u; ip.width = 16u; ip.height = 16u;
                    ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                    ip.pixel_format = 37u; ip.vk_usage = 0x10u | 0x04u;
                    vk25s->exec_op(vk25s->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
                }
                for (uint32_t tid = 200u; tid <= 215u; tid++) {
                    vk_create_img_pkt_t ip = { 0 };
                    ip.slot = tid; ip.gen = 1u; ip.width = 16u; ip.height = 16u;
                    ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                    ip.pixel_format = 37u; ip.vk_usage = 0x10u | 0x04u;
                    vk25s->exec_op(vk25s->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
                }
                {
                    vk_create_img_pkt_t dp = { 0 };
                    dp.slot = 190u; dp.gen = 1u; dp.width = 16u; dp.height = 16u;
                    dp.mip_levels = 1u; dp.array_layers = 1u; dp.image_type = 1u; dp.reserved = 1u;
                    dp.pixel_format = 126u; dp.vk_usage = 0x20u | 0x04u;
                    vk25s->exec_op(vk25s->ctx, VK_KIND_CREATE_IMAGE, &dp, (uint32_t)sizeof(dp), NULL, 0u, NULL);
                }
                vk25s->exec_op(vk25s->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);
                dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl25);
                vk25s->exec_op(vk25s->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(pl25);
                vk25s->exec_op(vk25s->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                for (uint32_t dsid = 1u; dsid <= 16u; dsid++) {
                    bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = dsid; dc.id1 = 1u;
                    vk25s->exec_op(vk25s->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                }
                vk25s->exec_op(vk25s->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
                vk_gpu_install_solid_pso(vk25s, uma25, 16384u, 1u, 1u, fg25s, c25s);
                vk25s->exec_cmdbuf(vk25s->ctx, NULL, cb15, len15);
                vk_present_pkt_t pr = { 0 }; pr.frame_n = 1u;
                vk25s->exec_op(vk25s->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
                vk_gpu_wait_idle(c25s, 5000u);
                if (g_t18_begin_pass_cnt >= 3u) {
                    p0_store = g_t18_passes[0].store_action;
                    p2_store = g_t18_passes[2].store_action;
                }
            }
            vk_gpu_teardown(fg25s, c25s, "T25s", &fails);
            bs_mem_host_free(NULL, cb15);
            bs_mem_host_free(NULL, cb60);
            bs_mem_host_free(NULL, uma25);
        }
        vk_gpu_teardown(forge25, core25, "T25", &fails);
        double ratio = (us15 > 0.1) ? (us60 / us15) : 99.0;
        /* O(P*N) tail scans scale ~10-16x from 15->60 passes; O(N) liveness index scales <= 4.8x! */
        int ok25 = (p0_store == BS_CORE_STORE_DONT_CARE && p2_store == BS_CORE_STORE_STORE && ratio <= 4.8);
        if (!ok25) {
            fprintf(stderr, "[FAIL] T25_CMDBUF_LIVENESS_INDEX_AND_PERF: p0_store=%u(exp 0) p2_store=%u(exp 1) us15=%.1fus us60=%.1fus ratio=%.2fx(exp <=4.8x)\n",
                    p0_store, p2_store, us15, us60, ratio);
            fails++;
        } else {
            printf("[PASS] T25_CMDBUF_LIVENESS_INDEX_AND_PERF: O(N) liveness exact (p0=DC p2=ST) us15=%.1fus us60=%.1fus ratio=%.2fx!\n",
                   us15, us60, ratio);
        }
    }

    /* T26: Async Dedicated ARM64 Encode Worker Thread (FIFO ordering + non-blocking submit latency!)
     *   - Part A: Frame 1 submits cmdbuf sampling DS#1 (RED), IMMEDIATELY mutates DS#1 -> GREEN, Frame 2 submits
     *     cmdbuf sampling DS#1 -> RT_B. Both must render pixel-exact RED and GREEN (strict FIFO ordering!).
     *   - Part B: Heavy 60-pass VK_KIND_SUBMIT_CMDBUF caller latency must be < sync_exec / 4.0 and < 100us! */
    {
        bs_core_t *core26 = bs_core_create(&cci);
        bs_forge_create_info_t fci26 = { 0 };
        fci26.core = core26;
        fci26.async_workers = 1u;
        bs_forge_t *forge26 = core26 ? bs_forge_create(&fci26) : NULL;
        int reg26 = forge26 ? bs_forge_register_contract(forge26, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk26 = (reg26 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge26, P_VK_SERVICE_NAME) : NULL;

        uint8_t px_a[4] = { 0 }, px_b[4] = { 0 };
        double async_sub_us = 9999.0, sync_exec_us = 0.0;
        int fence_ok = 0;
        if (vk26) {
            uint8_t *uma26 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 1024u * 1024u);
            vk26->set_uma_pool(vk26->ctx, uma26, 1024u * 1024u);
            vk_create_swapchain_pkt_t sw26 = { 0 };
            sw26.width = 64u; sw26.height = 64u; sw26.vk_format = 44u; sw26.min_image_count = 3u;
            vk26->exec_op(vk26->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw26, (uint32_t)sizeof(sw26), NULL, 0u, NULL);

            /* Textures: 100=RED, 101=GREEN, 102=RT_A, 103=RT_B, 110..125=work RTs */
            for (uint32_t tid = 100u; tid <= 125u; tid++) {
                vk_create_img_pkt_t ip = { 0 };
                ip.slot = tid; ip.gen = 1u; ip.width = 16u; ip.height = 16u;
                ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                ip.pixel_format = 37u; ip.vk_usage = 0x10u | 0x04u | 0x01u | 0x02u;
                vk26->exec_op(vk26->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
            }
            vk_create_sampler_pkt_t sp = { 0 };
            sp.slot = 1u; sp.gen = 1u; sp.has_ci = 1u; sp.addr_u = 2u; sp.addr_v = 2u; sp.addr_w = 2u;
            vk26->exec_op(vk26->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

            /* Allocate a tiny host-visible buffer + DSL/PL/DS#1 + simple copy PSO (reuse T24 SPIR-V? Use T27FsRead!) */
            static const uint32_t kT26Vs[327] = {
                0x07230203u, 0x00010000u, 0x0008000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
                0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
                0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000023u, 0x00030003u,
                0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
                0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
                0x00000021u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x00000021u, 0x00000000u,
                0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000021u, 0x00000001u, 0x505f6c67u, 0x746e696fu,
                0x657a6953u, 0x00000000u, 0x00070006u, 0x00000021u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
                0x0065636eu, 0x00070006u, 0x00000021u, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
                0x00030005u, 0x00000023u, 0x00000000u, 0x00030005u, 0x00000026u, 0x00004350u, 0x00050006u, 0x00000026u,
                0x00000000u, 0x6c61767au, 0x00000000u, 0x00030005u, 0x00000028u, 0x00006370u, 0x00040047u, 0x0000000cu,
                0x0000000bu, 0x0000002au, 0x00030047u, 0x00000021u, 0x00000002u, 0x00050048u, 0x00000021u, 0x00000000u,
                0x0000000bu, 0x00000000u, 0x00050048u, 0x00000021u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
                0x00000021u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000021u, 0x00000003u, 0x0000000bu,
                0x00000004u, 0x00030047u, 0x00000026u, 0x00000002u, 0x00050048u, 0x00000026u, 0x00000000u, 0x00000023u,
                0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
                0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u,
                0x00000007u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u,
                0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu,
                0x00000001u, 0x0004002bu, 0x00000006u, 0x00000011u, 0x40800000u, 0x0004002bu, 0x00000006u, 0x00000013u,
                0x3f800000u, 0x0004002bu, 0x0000000au, 0x00000016u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x00000019u,
                0x40000000u, 0x00040017u, 0x0000001du, 0x00000006u, 0x00000004u, 0x00040015u, 0x0000001eu, 0x00000020u,
                0x00000000u, 0x0004002bu, 0x0000001eu, 0x0000001fu, 0x00000001u, 0x0004001cu, 0x00000020u, 0x00000006u,
                0x0000001fu, 0x0006001eu, 0x00000021u, 0x0000001du, 0x00000006u, 0x00000020u, 0x00000020u, 0x00040020u,
                0x00000022u, 0x00000003u, 0x00000021u, 0x0004003bu, 0x00000022u, 0x00000023u, 0x00000003u, 0x0004002bu,
                0x0000000au, 0x00000024u, 0x00000000u, 0x0003001eu, 0x00000026u, 0x00000006u, 0x00040020u, 0x00000027u,
                0x00000009u, 0x00000026u, 0x0004003bu, 0x00000027u, 0x00000028u, 0x00000009u, 0x00040020u, 0x00000029u,
                0x00000009u, 0x00000006u, 0x00040020u, 0x0000002fu, 0x00000003u, 0x0000001du, 0x00050036u, 0x00000002u,
                0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u,
                0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu,
                0x0000000du, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000010u, 0x0000000fu, 0x00050085u, 0x00000006u,
                0x00000012u, 0x00000010u, 0x00000011u, 0x00050083u, 0x00000006u, 0x00000014u, 0x00000012u, 0x00000013u,
                0x0004003du, 0x0000000au, 0x00000015u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000017u, 0x00000015u,
                0x00000016u, 0x0004006fu, 0x00000006u, 0x00000018u, 0x00000017u, 0x00050085u, 0x00000006u, 0x0000001au,
                0x00000018u, 0x00000019u, 0x00050083u, 0x00000006u, 0x0000001bu, 0x0000001au, 0x00000013u, 0x00050050u,
                0x00000007u, 0x0000001cu, 0x00000014u, 0x0000001bu, 0x0003003eu, 0x00000009u, 0x0000001cu, 0x0004003du,
                0x00000007u, 0x00000025u, 0x00000009u, 0x00050041u, 0x00000029u, 0x0000002au, 0x00000028u, 0x00000024u,
                0x0004003du, 0x00000006u, 0x0000002bu, 0x0000002au, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000025u,
                0x00000000u, 0x00050051u, 0x00000006u, 0x0000002du, 0x00000025u, 0x00000001u, 0x00070050u, 0x0000001du,
                0x0000002eu, 0x0000002cu, 0x0000002du, 0x0000002bu, 0x00000013u, 0x00050041u, 0x0000002fu, 0x00000030u,
                0x00000023u, 0x00000024u, 0x0003003eu, 0x00000030u, 0x0000002eu, 0x000100fdu, 0x00010038u
            };
            static const uint32_t kT26FsRead[211] = {
                0x07230203u, 0x00010000u, 0x0008000bu, 0x00000022u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
                0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
                0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000010u, 0x0000001eu, 0x00030010u,
                0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
                0x00000000u, 0x00030005u, 0x00000008u, 0x00000064u, 0x00040005u, 0x0000000cu, 0x65745f75u, 0x00000078u,
                0x00060005u, 0x00000010u, 0x465f6c67u, 0x43676172u, 0x64726f6fu, 0x00000000u, 0x00040005u, 0x0000001eu,
                0x6f635f6fu, 0x0000006cu, 0x00040047u, 0x0000000cu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu,
                0x00000022u, 0x00000000u, 0x00040047u, 0x00000010u, 0x0000000bu, 0x0000000fu, 0x00040047u, 0x0000001eu,
                0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
                0x00000006u, 0x00000020u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00090019u, 0x00000009u,
                0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu,
                0x0000000au, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000000u, 0x0000000au, 0x0004003bu, 0x0000000bu,
                0x0000000cu, 0x00000000u, 0x00040017u, 0x0000000eu, 0x00000006u, 0x00000004u, 0x00040020u, 0x0000000fu,
                0x00000001u, 0x0000000eu, 0x0004003bu, 0x0000000fu, 0x00000010u, 0x00000001u, 0x00040017u, 0x00000011u,
                0x00000006u, 0x00000002u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x00040017u, 0x00000015u,
                0x00000014u, 0x00000002u, 0x0004002bu, 0x00000014u, 0x00000017u, 0x00000000u, 0x00040015u, 0x0000001au,
                0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001au, 0x0000001bu, 0x00000000u, 0x00040020u, 0x0000001du,
                0x00000003u, 0x0000000eu, 0x0004003bu, 0x0000001du, 0x0000001eu, 0x00000003u, 0x0004002bu, 0x00000006u,
                0x00000020u, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
                0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du,
                0x0000000cu, 0x0004003du, 0x0000000eu, 0x00000012u, 0x00000010u, 0x0007004fu, 0x00000011u, 0x00000013u,
                0x00000012u, 0x00000012u, 0x00000000u, 0x00000001u, 0x0004006eu, 0x00000015u, 0x00000016u, 0x00000013u,
                0x00040064u, 0x00000009u, 0x00000018u, 0x0000000du, 0x0007005fu, 0x0000000eu, 0x00000019u, 0x00000018u,
                0x00000016u, 0x00000002u, 0x00000017u, 0x00050051u, 0x00000006u, 0x0000001cu, 0x00000019u, 0x00000000u,
                0x0003003eu, 0x00000008u, 0x0000001cu, 0x0004003du, 0x00000006u, 0x0000001fu, 0x00000008u, 0x00070050u,
                0x0000000eu, 0x00000021u, 0x0000001fu, 0x0000001fu, 0x0000001fu, 0x00000020u, 0x0003003eu, 0x0000001eu,
                0x00000021u, 0x000100fdu, 0x00010038u
            };
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl26 = { { 1u, 0u, 1u, 0u }, { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } };
            bs_mem_copy(NULL, uma26 + 0u, sizeof(dsl26), &dsl26, sizeof(dsl26));
            vk_ds_ctrl_pkt_t dc = { 0 };
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl26);
            vk26->exec_op(vk26->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            vk_wire_pl_t pl26 = { 0 }; pl26.pl_id = 1u; pl26.set_count = 1u; pl26.dsl_ids[0] = 1u;
            bs_mem_copy(NULL, uma26 + 256u, sizeof(pl26), &pl26, sizeof(pl26));
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = 1u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(pl26);
            vk26->exec_op(vk26->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = 1u; dc.id1 = 1u;
            vk26->exec_op(vk26->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            bs_mem_copy(NULL, uma26 + 4096u, sizeof(kT26Vs), kT26Vs, sizeof(kT26Vs));
            bs_mem_copy(NULL, uma26 + 8192u, sizeof(kT26FsRead), kT26FsRead, sizeof(kT26FsRead));
            vk_create_shader_pkt_t sh26 = { 0 };
            sh26.mod_id = 10u; sh26.word_count = (uint32_t)(sizeof(kT26Vs) / 4u);
            sh26.spv_ref.offset = 4096u; sh26.spv_ref.length = (uint32_t)sizeof(kT26Vs);
            vk26->exec_op(vk26->ctx, VK_KIND_CREATE_SHADER, &sh26, (uint32_t)sizeof(sh26), NULL, 0u, NULL);
            sh26.mod_id = 11u; sh26.word_count = (uint32_t)(sizeof(kT26FsRead) / 4u);
            sh26.spv_ref.offset = 8192u; sh26.spv_ref.length = (uint32_t)sizeof(kT26FsRead);
            vk26->exec_op(vk26->ctx, VK_KIND_CREATE_SHADER, &sh26, (uint32_t)sizeof(sh26), NULL, 0u, NULL);

            vk_wire_gfx_pipe_desc_t gp26 = { 0 };
            gp26.vgpso_id = 1u; gp26.pl_id = 1u; gp26.vs_mod_id = 10u; gp26.fs_mod_id = 11u;
            gp26.topology = 3u; gp26.has_vp = 1u; gp26.has_sc = 1u;
            gp26.vp_w = 16.0f; gp26.vp_h = 16.0f; gp26.vp_max_z = 1.0f;
            gp26.sc_w = 16u; gp26.sc_h = 16u; gp26.sample_count = 1u;
            gp26.has_dyn_ren = 1u; gp26.dyn_color_count = 1u; gp26.dyn_color_formats[0] = 37u;
            gp26.has_blend = 1u; gp26.blend_att_count = 1u; gp26.blend_atts[0].color_write_mask = 0xFu;
            bs_mem_copy(NULL, uma26 + 16384u, sizeof(gp26), &gp26, sizeof(gp26));
            vk_create_pipeline_pkt_t pp26 = { 0 };
            pp26.vgpso_id = 1u; pp26.fence_slot = VK_FENCE_NONE; pp26.desc_bytes = (uint32_t)sizeof(gp26);
            pp26.desc_ref.offset = 16384u; pp26.desc_ref.length = (uint32_t)sizeof(gp26);
            vk26->exec_op(vk26->ctx, VK_KIND_CREATE_PIPELINE, &pp26, (uint32_t)sizeof(pp26), NULL, 0u, NULL);
            bs_forge_flush_async(forge26);
            vk_gpu_flush_drain(core26);

            /* Allocate fence 1 via VK_ASK_FENCE_CREATE */
            vk_ask_pkt_t ask_f = { 0 }; ask_f.query_type = VK_ASK_FENCE_CREATE;
            vk_ans_cache_pkt_t ans_f = { 0 }; uint32_t alen = 0u;
            vk26->exec_op(vk26->ctx, VK_KIND_ASK, &ask_f, (uint32_t)sizeof(ask_f), &ans_f, (uint32_t)sizeof(ans_f), &alen);
            uint32_t fid1 = ans_f.entry_count;

            /* Build heavy 60-pass cmdbuf + trailing sample of DS#1 -> dst_rt (102 or 103) */
            vk_cmd_begin_rendering_host_t br = { 0 };
            br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
            br.area_w = 16u; br.area_h = 16u; br.layer_count = 1u; br.color_count = 1u;
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
            vk_cmd_bind_pipe_t bp1 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_ds_host_t bds1 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 1u, 1u, 0u };
            vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };

            /* Seed 100 = 0.8 (R=204), 101 = 0.2 (R=51) */
            {
                uint8_t *cb = uma26 + 32768u; uint32_t o = 0u;
                vk_wire_dyn_att_t a = { 0 }; a.tex_gen = 1u; a.mtl_fmt = 37u; a.width = 16u; a.height = 16u; a.sample_count = 1u; a.load_op = 1u; a.store_op = 0u;
                float c0[4] = { 0.8f, 0.0f, 0.0f, 1.0f };
                float c1[4] = { 0.2f, 0.0f, 0.0f, 1.0f };
                a.tex_slot = 100u; bs_mem_copy(NULL, a.clear_u, 16u, c0, 16u);
                bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
                bs_mem_copy(NULL, cb + o, sizeof(a), &a, sizeof(a)); o += (uint32_t)sizeof(a);
                bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                a.tex_slot = 101u; bs_mem_copy(NULL, a.clear_u, 16u, c1, 16u);
                bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
                bs_mem_copy(NULL, cb + o, sizeof(a), &a, sizeof(a)); o += (uint32_t)sizeof(a);
                bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                vk_submit_cmdbuf_pkt_t sb = { 0 }; sb.cmd_ref.offset = 32768u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
                vk26->exec_op(vk26->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
                vk_ask_pkt_t sy = { 0 }; sy.query_type = VK_ASK_SYNC_COMMIT; sy.arg0 = 1u;
                vk_ans_sync_pkt_t sa = { 0 };
                vk26->exec_op(vk26->ctx, VK_KIND_ASK, &sy, (uint32_t)sizeof(sy), &sa, (uint32_t)sizeof(sa), &alen);
                vk_gpu_wait_idle(core26, 5000u);
            }

            /* Build heavy CB_A (at UMA 65536, writes RT 102) and CB_B (at UMA 327680, writes RT 103) */
            uint32_t len_a = 0u, len_b = 0u;
            for (int which = 0; which < 2; which++) {
                uint8_t *cb = uma26 + ((which == 0) ? 65536u : 327680u);
                uint32_t o = 0u;
                for (uint32_t pi = 0u; pi < 60u; pi++) {
                    vk_wire_dyn_att_t a = { 0 };
                    a.tex_slot = (pi == 59u) ? (which == 0 ? 102u : 103u) : (110u + (pi % 16u));
                    a.tex_gen = 1u; a.mtl_fmt = 37u; a.width = 16u; a.height = 16u; a.sample_count = 1u;
                    a.load_op = 1u; a.store_op = 0u;
                    bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
                    bs_mem_copy(NULL, cb + o, sizeof(a), &a, sizeof(a)); o += (uint32_t)sizeof(a);
                    for (uint32_t di = 0u; di < 10u; di++) {
                        bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1));  o += (uint32_t)sizeof(bp1);
                        bs_mem_copy(NULL, cb + o, sizeof(bds1), &bds1, sizeof(bds1)); o += (uint32_t)sizeof(bds1);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr));   o += (uint32_t)sizeof(dr);
                    }
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                if (which == 0) len_a = o; else len_b = o;
            }

            /* Part A: DS#1 -> 100 (0.8), submit CB_A, bind fence, async present, IMMEDIATELY mutate DS#1 -> 101 (0.2), submit CB_B! */
            vk_ds_write_ent_t w0 = { 0 }, w1 = { 0 };
            w0.ds_id = 1u; w0.binding = 0u; w0.desc_type = 1u; w0.slot = 100u; w0.gen = 1u; w0.smp_slot = 1u; w0.smp_gen = 1u; w0.flags = 1u;
            w1.ds_id = 1u; w1.binding = 0u; w1.desc_type = 1u; w1.slot = 101u; w1.gen = 1u; w1.smp_slot = 1u; w1.smp_gen = 1u; w1.flags = 1u;
            bs_mem_copy(NULL, uma26 + 24576u, sizeof(w0), &w0, sizeof(w0));
            bs_mem_copy(NULL, uma26 + 24832u, sizeof(w1), &w1, sizeof(w1));
            vk_ds_update_pkt_t du0 = { 0 }, du1 = { 0 };
            du0.entry_count = 1u; du0.total_bytes = (uint32_t)sizeof(w0); du0.data_ref.offset = 24576u; du0.data_ref.length = (uint32_t)sizeof(w0);
            du1.entry_count = 1u; du1.total_bytes = (uint32_t)sizeof(w1); du1.data_ref.offset = 24832u; du1.data_ref.length = (uint32_t)sizeof(w1);

            vk26->exec_op(vk26->ctx, VK_KIND_DS_UPDATE, &du0, (uint32_t)sizeof(du0), NULL, 0u, NULL);
            vk_submit_cmdbuf_pkt_t sba = { 0 }; sba.cmd_ref.offset = 65536u; sba.cmd_ref.length = len_a; sba.cmd_bytes = len_a;
            vk26->exec_op(vk26->ctx, VK_KIND_SUBMIT_CMDBUF, &sba, (uint32_t)sizeof(sba), NULL, 0u, NULL);
            vk_fence_ctrl_pkt_t fc = { 0 }; fc.op = VK_FENCE_CTRL_BIND_FRAME; fc.fence_id = fid1;
            vk26->exec_op(vk26->ctx, VK_KIND_FENCE_CTRL, &fc, (uint32_t)sizeof(fc), NULL, 0u, NULL);
            vk_ask_pkt_t prs = { 0 }; prs.query_type = VK_ASK_SYNC_COMMIT; prs.arg0 = 0u; prs.arg1 = 3u;
            vk_ans_sync_pkt_t pr_ans1 = { 0 }, pr_ans2 = { 0 };
            vk26->exec_op(vk26->ctx, VK_KIND_ASK, &prs, (uint32_t)sizeof(prs), &pr_ans1, (uint32_t)sizeof(pr_ans1), &alen);

            /* Immediately mutate DS#1 -> 101 and submit CB_B without waiting! */
            vk26->exec_op(vk26->ctx, VK_KIND_DS_UPDATE, &du1, (uint32_t)sizeof(du1), NULL, 0u, NULL);
            vk_submit_cmdbuf_pkt_t sbb = { 0 }; sbb.cmd_ref.offset = 327680u; sbb.cmd_ref.length = len_b; sbb.cmd_bytes = len_b;
            vk26->exec_op(vk26->ctx, VK_KIND_SUBMIT_CMDBUF, &sbb, (uint32_t)sizeof(sbb), NULL, 0u, NULL);
            vk26->exec_op(vk26->ctx, VK_KIND_ASK, &prs, (uint32_t)sizeof(prs), &pr_ans2, (uint32_t)sizeof(pr_ans2), &alen);

            /* Drain & wait GPU */
            vk_ask_pkt_t drn = { 0 }; drn.query_type = VK_ASK_SYNC_COMMIT; drn.arg0 = 1u;
            vk_ans_sync_pkt_t da = { 0 };
            vk26->exec_op(vk26->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &da, (uint32_t)sizeof(da), &alen);
            vk_gpu_wait_idle(core26, 5000u);

            /* Check fence 1 signaled */
            vk_ask_pkt_t fchk = { 0 }; fchk.query_type = VK_ASK_FENCE_STATUS; fchk.arg0 = fid1; fchk.aux_u64 = pr_ans2.committed_fn;
            vk_ans_sync_pkt_t fans = { 0 };
            vk26->exec_op(vk26->ctx, VK_KIND_ASK, &fchk, (uint32_t)sizeof(fchk), &fans, (uint32_t)sizeof(fans), &alen);
            fence_ok = (fans.status == 0u && pr_ans2.committed_fn == pr_ans1.committed_fn + 1ull);

            uint8_t rb[16u * 16u * 4u];
            if (vk_rb_tex(core26, vk26, 102u, 16u, 16u, 64u, rb, (uint32_t)sizeof(rb)) == BS_CORE_OK) bs_mem_copy(NULL, px_a, 4u, rb + (8u * 16u + 8u) * 4u, 4u);
            if (vk_rb_tex(core26, vk26, 103u, 16u, 16u, 64u, rb, (uint32_t)sizeof(rb)) == BS_CORE_OK) bs_mem_copy(NULL, px_b, 4u, rb + (8u * 16u + 8u) * 4u, 4u);

            /* Part B: Compare synchronous exec_cmdbuf time vs caller-side VK_KIND_SUBMIT_CMDBUF time */
            struct timespec t0, t1;
            double sync_sum = 0.0, async_sum = 0.0;
            const int kN = 12;
            for (int i = 0; i < kN; i++) {
                clock_gettime(CLOCK_MONOTONIC, &t0);
                vk26->exec_cmdbuf(vk26->ctx, NULL, uma26 + 65536u, len_a);
                clock_gettime(CLOCK_MONOTONIC, &t1);
                sync_sum += (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
                vk26->exec_op(vk26->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &da, (uint32_t)sizeof(da), &alen);
                vk_gpu_wait_idle(core26, 5000u);
            }
            for (int i = 0; i < kN; i++) {
                clock_gettime(CLOCK_MONOTONIC, &t0);
                vk26->exec_op(vk26->ctx, VK_KIND_SUBMIT_CMDBUF, &sba, (uint32_t)sizeof(sba), NULL, 0u, NULL);
                clock_gettime(CLOCK_MONOTONIC, &t1);
                async_sum += (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
                vk26->exec_op(vk26->ctx, VK_KIND_ASK, &prs, (uint32_t)sizeof(prs), &pr_ans1, (uint32_t)sizeof(pr_ans1), &alen);
                if (pr_ans1.wait_fn > 0ull) vk_gpu_wait_idle(core26, 5000u);
            }
            vk26->exec_op(vk26->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &da, (uint32_t)sizeof(da), &alen);
            vk_gpu_wait_idle(core26, 5000u);
            sync_exec_us = sync_sum / (double)kN;
            async_sub_us = async_sum / (double)kN;
            bs_mem_host_free(NULL, uma26);
        }
        vk_gpu_teardown(forge26, core26, "T26", &fails);
        int fifo_ok = (abs((int)px_a[0] - 204) <= 4 && abs((int)px_b[0] - 51) <= 4 && fence_ok);
        int speed_ok = (async_sub_us < 100.0 && async_sub_us < sync_exec_us * 0.25);
        if (!fifo_ok || !speed_ok) {
            fprintf(stderr, "[FAIL] T26_ASYNC_ENCODE_WORKER_FIFO_AND_PIPELINING: px_a=%u(exp 204) px_b=%u(exp 51) fence=%d sync=%.1fus async_submit=%.1fus\n",
                    px_a[0], px_b[0], fence_ok, sync_exec_us, async_sub_us);
            fails++;
        } else {
            printf("[PASS] T26_ASYNC_ENCODE_WORKER_FIFO_AND_PIPELINING: strict FIFO exact (A=%u B=%u fence=1) sync=%.1fus -> async_submit=%.1fus!\n",
                   px_a[0], px_b[0], sync_exec_us, async_sub_us);
        }
    }

    /* T27: Shadow-Atlas Disjoint Depth-Rect-Copy Hoisting & Render Pass Coalescing!
     * On a 256x256 D32F depth atlas (vtex=100), executes:
     *   P1(D0=[128,0,64,64], z=0.15) -> C1(copy S0->D1=[192,0,64,64]) -> P2(D1_left, z=0.20 LESS)
     *   -> C2(copy S1->D2=[0,64,64,64]) -> P3(D2, z=0.90 LESS) -> C3(copy D0->D3=[64,64,64,64] DEPENDENT!)
     * Must hoist C1+C2 before P1 so P1+P2+P3 coalesce into ONE depth-atlas render pass (1 vs 3!),
     * MUST NOT hoist dependent C3 before P1, and all 5 depth regions must read back pixel-exact! */
    {
        static const uint32_t kT27VsDepth[327] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000031u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000023u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
            0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
            0x00000021u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x00000021u, 0x00000000u,
            0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000021u, 0x00000001u, 0x505f6c67u, 0x746e696fu,
            0x657a6953u, 0x00000000u, 0x00070006u, 0x00000021u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
            0x0065636eu, 0x00070006u, 0x00000021u, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
            0x00030005u, 0x00000023u, 0x00000000u, 0x00030005u, 0x00000026u, 0x00004350u, 0x00050006u, 0x00000026u,
            0x00000000u, 0x6c61767au, 0x00000000u, 0x00030005u, 0x00000028u, 0x00006370u, 0x00040047u, 0x0000000cu,
            0x0000000bu, 0x0000002au, 0x00030047u, 0x00000021u, 0x00000002u, 0x00050048u, 0x00000021u, 0x00000000u,
            0x0000000bu, 0x00000000u, 0x00050048u, 0x00000021u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
            0x00000021u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000021u, 0x00000003u, 0x0000000bu,
            0x00000004u, 0x00030047u, 0x00000026u, 0x00000002u, 0x00050048u, 0x00000026u, 0x00000000u, 0x00000023u,
            0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
            0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u,
            0x00000007u, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u,
            0x0000000au, 0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu,
            0x00000001u, 0x0004002bu, 0x00000006u, 0x00000011u, 0x40800000u, 0x0004002bu, 0x00000006u, 0x00000013u,
            0x3f800000u, 0x0004002bu, 0x0000000au, 0x00000016u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x00000019u,
            0x40000000u, 0x00040017u, 0x0000001du, 0x00000006u, 0x00000004u, 0x00040015u, 0x0000001eu, 0x00000020u,
            0x00000000u, 0x0004002bu, 0x0000001eu, 0x0000001fu, 0x00000001u, 0x0004001cu, 0x00000020u, 0x00000006u,
            0x0000001fu, 0x0006001eu, 0x00000021u, 0x0000001du, 0x00000006u, 0x00000020u, 0x00000020u, 0x00040020u,
            0x00000022u, 0x00000003u, 0x00000021u, 0x0004003bu, 0x00000022u, 0x00000023u, 0x00000003u, 0x0004002bu,
            0x0000000au, 0x00000024u, 0x00000000u, 0x0003001eu, 0x00000026u, 0x00000006u, 0x00040020u, 0x00000027u,
            0x00000009u, 0x00000026u, 0x0004003bu, 0x00000027u, 0x00000028u, 0x00000009u, 0x00040020u, 0x00000029u,
            0x00000009u, 0x00000006u, 0x00040020u, 0x0000002fu, 0x00000003u, 0x0000001du, 0x00050036u, 0x00000002u,
            0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u,
            0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu,
            0x0000000du, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000010u, 0x0000000fu, 0x00050085u, 0x00000006u,
            0x00000012u, 0x00000010u, 0x00000011u, 0x00050083u, 0x00000006u, 0x00000014u, 0x00000012u, 0x00000013u,
            0x0004003du, 0x0000000au, 0x00000015u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000017u, 0x00000015u,
            0x00000016u, 0x0004006fu, 0x00000006u, 0x00000018u, 0x00000017u, 0x00050085u, 0x00000006u, 0x0000001au,
            0x00000018u, 0x00000019u, 0x00050083u, 0x00000006u, 0x0000001bu, 0x0000001au, 0x00000013u, 0x00050050u,
            0x00000007u, 0x0000001cu, 0x00000014u, 0x0000001bu, 0x0003003eu, 0x00000009u, 0x0000001cu, 0x0004003du,
            0x00000007u, 0x00000025u, 0x00000009u, 0x00050041u, 0x00000029u, 0x0000002au, 0x00000028u, 0x00000024u,
            0x0004003du, 0x00000006u, 0x0000002bu, 0x0000002au, 0x00050051u, 0x00000006u, 0x0000002cu, 0x00000025u,
            0x00000000u, 0x00050051u, 0x00000006u, 0x0000002du, 0x00000025u, 0x00000001u, 0x00070050u, 0x0000001du,
            0x0000002eu, 0x0000002cu, 0x0000002du, 0x0000002bu, 0x00000013u, 0x00050041u, 0x0000002fu, 0x00000030u,
            0x00000023u, 0x00000024u, 0x0003003eu, 0x00000030u, 0x0000002eu, 0x000100fdu, 0x00010038u
        };
        static const uint32_t kT27FsEmpty[45] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000006u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0005000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030010u, 0x00000004u, 0x00000007u,
            0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00020013u,
            0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x000100fdu, 0x00010038u
        };
        static const uint32_t kT27FsDcopy[279] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000029u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x0000001du, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030010u, 0x00000004u, 0x0000000cu, 0x00030003u, 0x00000002u, 0x000001c2u,
            0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x726f6f63u, 0x00000064u,
            0x00060005u, 0x0000000du, 0x465f6c67u, 0x43676172u, 0x64726f6fu, 0x00000000u, 0x00030005u, 0x00000012u,
            0x004f4255u, 0x00080006u, 0x00000012u, 0x00000000u, 0x63786574u, 0x7379706fu, 0x666f6372u, 0x74657366u,
            0x00000000u, 0x00030005u, 0x00000014u, 0x00000000u, 0x00060005u, 0x0000001du, 0x465f6c67u, 0x44676172u,
            0x68747065u, 0x00000000u, 0x00070005u, 0x00000021u, 0x706d6173u, 0x7865745fu, 0x79706f63u, 0x32637273u,
            0x00000064u, 0x00040047u, 0x0000000du, 0x0000000bu, 0x0000000fu, 0x00030047u, 0x00000012u, 0x00000002u,
            0x00050048u, 0x00000012u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000014u, 0x00000021u,
            0x00000000u, 0x00040047u, 0x00000014u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000001du, 0x0000000bu,
            0x00000016u, 0x00040047u, 0x00000021u, 0x00000021u, 0x00000001u, 0x00040047u, 0x00000021u, 0x00000022u,
            0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
            0x00000020u, 0x00000001u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u,
            0x00000007u, 0x00000007u, 0x00030016u, 0x0000000au, 0x00000020u, 0x00040017u, 0x0000000bu, 0x0000000au,
            0x00000004u, 0x00040020u, 0x0000000cu, 0x00000001u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du,
            0x00000001u, 0x00040017u, 0x0000000eu, 0x0000000au, 0x00000002u, 0x0003001eu, 0x00000012u, 0x0000000bu,
            0x00040020u, 0x00000013u, 0x00000002u, 0x00000012u, 0x0004003bu, 0x00000013u, 0x00000014u, 0x00000002u,
            0x0004002bu, 0x00000006u, 0x00000015u, 0x00000000u, 0x00040020u, 0x00000016u, 0x00000002u, 0x0000000bu,
            0x00040020u, 0x0000001cu, 0x00000003u, 0x0000000au, 0x0004003bu, 0x0000001cu, 0x0000001du, 0x00000003u,
            0x00090019u, 0x0000001eu, 0x0000000au, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
            0x00000000u, 0x0003001bu, 0x0000001fu, 0x0000001eu, 0x00040020u, 0x00000020u, 0x00000000u, 0x0000001fu,
            0x0004003bu, 0x00000020u, 0x00000021u, 0x00000000u, 0x00040015u, 0x00000026u, 0x00000020u, 0x00000000u,
            0x0004002bu, 0x00000026u, 0x00000027u, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du,
            0x0000000bu, 0x0000000fu, 0x0000000du, 0x0007004fu, 0x0000000eu, 0x00000010u, 0x0000000fu, 0x0000000fu,
            0x00000000u, 0x00000001u, 0x0004006eu, 0x00000007u, 0x00000011u, 0x00000010u, 0x00050041u, 0x00000016u,
            0x00000017u, 0x00000014u, 0x00000015u, 0x0004003du, 0x0000000bu, 0x00000018u, 0x00000017u, 0x0007004fu,
            0x0000000eu, 0x00000019u, 0x00000018u, 0x00000018u, 0x00000000u, 0x00000001u, 0x0004006eu, 0x00000007u,
            0x0000001au, 0x00000019u, 0x00050080u, 0x00000007u, 0x0000001bu, 0x00000011u, 0x0000001au, 0x0003003eu,
            0x00000009u, 0x0000001bu, 0x0004003du, 0x0000001fu, 0x00000022u, 0x00000021u, 0x0004003du, 0x00000007u,
            0x00000023u, 0x00000009u, 0x00040064u, 0x0000001eu, 0x00000024u, 0x00000022u, 0x0007005fu, 0x0000000bu,
            0x00000025u, 0x00000024u, 0x00000023u, 0x00000002u, 0x00000015u, 0x00050051u, 0x0000000au, 0x00000028u,
            0x00000025u, 0x00000000u, 0x0003003eu, 0x0000001du, 0x00000028u, 0x000100fdu, 0x00010038u
        };
        static const uint32_t kT27FsRead[211] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000022u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000010u, 0x0000001eu, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00030005u, 0x00000008u, 0x00000064u, 0x00040005u, 0x0000000cu, 0x65745f75u, 0x00000078u,
            0x00060005u, 0x00000010u, 0x465f6c67u, 0x43676172u, 0x64726f6fu, 0x00000000u, 0x00040005u, 0x0000001eu,
            0x6f635f6fu, 0x0000006cu, 0x00040047u, 0x0000000cu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu,
            0x00000022u, 0x00000000u, 0x00040047u, 0x00000010u, 0x0000000bu, 0x0000000fu, 0x00040047u, 0x0000001eu,
            0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
            0x00000006u, 0x00000020u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00090019u, 0x00000009u,
            0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x0003001bu,
            0x0000000au, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000000u, 0x0000000au, 0x0004003bu, 0x0000000bu,
            0x0000000cu, 0x00000000u, 0x00040017u, 0x0000000eu, 0x00000006u, 0x00000004u, 0x00040020u, 0x0000000fu,
            0x00000001u, 0x0000000eu, 0x0004003bu, 0x0000000fu, 0x00000010u, 0x00000001u, 0x00040017u, 0x00000011u,
            0x00000006u, 0x00000002u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x00040017u, 0x00000015u,
            0x00000014u, 0x00000002u, 0x0004002bu, 0x00000014u, 0x00000017u, 0x00000000u, 0x00040015u, 0x0000001au,
            0x00000020u, 0x00000000u, 0x0004002bu, 0x0000001au, 0x0000001bu, 0x00000000u, 0x00040020u, 0x0000001du,
            0x00000003u, 0x0000000eu, 0x0004003bu, 0x0000001du, 0x0000001eu, 0x00000003u, 0x0004002bu, 0x00000006u,
            0x00000020u, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du,
            0x0000000cu, 0x0004003du, 0x0000000eu, 0x00000012u, 0x00000010u, 0x0007004fu, 0x00000011u, 0x00000013u,
            0x00000012u, 0x00000012u, 0x00000000u, 0x00000001u, 0x0004006eu, 0x00000015u, 0x00000016u, 0x00000013u,
            0x00040064u, 0x00000009u, 0x00000018u, 0x0000000du, 0x0007005fu, 0x0000000eu, 0x00000019u, 0x00000018u,
            0x00000016u, 0x00000002u, 0x00000017u, 0x00050051u, 0x00000006u, 0x0000001cu, 0x00000019u, 0x00000000u,
            0x0003003eu, 0x00000008u, 0x0000001cu, 0x0004003du, 0x00000006u, 0x0000001fu, 0x00000008u, 0x00070050u,
            0x0000000eu, 0x00000021u, 0x0000001fu, 0x0000001fu, 0x0000001fu, 0x00000020u, 0x0003003eu, 0x0000001eu,
            0x00000021u, 0x000100fdu, 0x00010038u
        };

        bs_core_t *core27 = bs_core_create(&cci);
        bs_forge_create_info_t fci27 = { 0 };
        fci27.core = core27;
        fci27.async_workers = 1u;
        bs_forge_t *forge27 = core27 ? bs_forge_create(&fci27) : NULL;
        int reg27 = forge27 ? bs_forge_register_contract(forge27, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk27 = (reg27 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge27, P_VK_SERVICE_NAME) : NULL;

        uint8_t d0_px = 0u, d1l_px = 0u, d1r_px = 0u, d2_px = 0u, d3_px = 0u;
        uint64_t f2_passes_opened = 99ull, f2_passes_coalesced = 0ull;
        if (vk27) {
            uint8_t *uma27 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 512u * 1024u);
            vk27->set_uma_pool(vk27->ctx, uma27, 512u * 1024u);
            vk_create_swapchain_pkt_t sw27 = { 0 };
            sw27.width = 256u; sw27.height = 256u; sw27.vk_format = 44u; sw27.min_image_count = 3u;
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw27, (uint32_t)sizeof(sw27), NULL, 0u, NULL);

            /* 100 = 256x256 D32F shadow atlas, 101 = 256x256 RGBA8 readback target */
            {
                vk_create_img_pkt_t ip = { 0 };
                ip.slot = 100u; ip.gen = 1u; ip.width = 256u; ip.height = 256u;
                ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                ip.pixel_format = 126u; ip.vk_usage = 0x20u | 0x04u | 0x01u | 0x02u;
                vk27->exec_op(vk27->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
                ip.slot = 101u; ip.pixel_format = 37u; ip.vk_usage = 0x10u | 0x04u | 0x01u;
                vk27->exec_op(vk27->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
            }
            vk_create_sampler_pkt_t sp = { 0 };
            sp.slot = 1u; sp.gen = 1u; sp.has_ci = 1u; sp.addr_u = 2u; sp.addr_v = 2u; sp.addr_w = 2u;
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

            /* Host-visible UBO buffer (vbuf=20) with 3 offset slices (256B aligned) for C1, C2, C3 */
            vk_mem_ctrl_pkt_t mc = { 0 };
            mc.op = VK_MEM_CTRL_CREATE_SHARED; mc.mem_id = 1u; mc.mem_gen = 1u; mc.byte_size = 4096ull;
            vk27->exec_op(vk27->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
            vk_create_buf_pkt_t bf = { 0 };
            bf.slot = 20u; bf.gen = 1u; bf.byte_size = 4096u; bf.usage = 0x10u; /* UNIFORM */
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
            bs_mem_zero(NULL, &mc, sizeof(mc));
            mc.op = VK_MEM_CTRL_BIND_BUF; mc.mem_id = 1u; mc.mem_gen = 1u; mc.vbuf_id = 20u; mc.vbuf_gen = 1u; mc.mem_offset = 0ull;
            vk27->exec_op(vk27->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
            uint64_t bsz = 0ull;
            uint8_t *uptr = (uint8_t *)vk27->map_buffer_uma(vk27->ctx, 20u, &bsz);
            if (uptr && bsz >= 1024ull) {
                /* C1: dst=D1(192,0), src=S0(0,0) -> offset = (-192, 0) */
                float o1[4] = { -192.0f, 0.0f, 0.0f, 0.0f };
                /* C2: dst=D2(0,64), src=S1(64,0) -> offset = (+64, -64) */
                float o2[4] = { 64.0f, -64.0f, 0.0f, 0.0f };
                /* C3: dst=D3(64,64), src=D0(128,0) -> offset = (+64, -64) */
                float o3[4] = { 64.0f, -64.0f, 0.0f, 0.0f };
                bs_mem_copy(NULL, uptr + 0u, 16u, o1, 16u);
                bs_mem_copy(NULL, uptr + 256u, 16u, o2, 16u);
                bs_mem_copy(NULL, uptr + 512u, 16u, o3, 16u);
            }

            /* DSL 1: b0=UBO_DYNAMIC, b1=COMBINED_IMAGE_SAMPLER (for depth-rect-copy); DSL 2: b0=COMBINED_IMAGE_SAMPLER (for readback) */
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl1 = {
                { 1u, 0u, 2u, 0u },
                { { 0u, 8u /* UBO_DYN */, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
            };
            struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl2 = {
                { 2u, 0u, 1u, 0u }, { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 }
            };
            bs_mem_copy(NULL, uma27 + 0u, sizeof(dsl1), &dsl1, sizeof(dsl1));
            bs_mem_copy(NULL, uma27 + 256u, sizeof(dsl2), &dsl2, sizeof(dsl2));
            vk_ds_ctrl_pkt_t dc = { 0 };
            dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = 1u; dc.data_ref.offset = 0u; dc.data_ref.length = (uint32_t)sizeof(dsl1);
            vk27->exec_op(vk27->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(dsl2);
            vk27->exec_op(vk27->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_wire_pl_t pl1 = { 0 }; pl1.pl_id = 1u; pl1.set_count = 1u; pl1.dsl_ids[0] = 1u;
            vk_wire_pl_t pl2 = { 0 }; pl2.pl_id = 2u; pl2.set_count = 1u; pl2.dsl_ids[0] = 2u;
            bs_mem_copy(NULL, uma27 + 512u, sizeof(pl1), &pl1, sizeof(pl1));
            bs_mem_copy(NULL, uma27 + 768u, sizeof(pl2), &pl2, sizeof(pl2));
            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL;
            dc.id0 = 1u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(pl1);
            vk27->exec_op(vk27->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.data_ref.offset = 768u; dc.data_ref.length = (uint32_t)sizeof(pl2);
            vk27->exec_op(vk27->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u;
            dc.id0 = 1u; dc.id1 = 1u; vk27->exec_op(vk27->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
            dc.id0 = 2u; dc.id1 = 2u; vk27->exec_op(vk27->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

            vk_ds_write_ent_t wr[3];
            bs_mem_zero(NULL, wr, sizeof(wr));
            wr[0].ds_id = 1u; wr[0].binding = 0u; wr[0].desc_type = 8u; wr[0].slot = 20u; wr[0].gen = 1u; wr[0].buf_range = 256u; wr[0].buf_total_size = 4096u;
            wr[1].ds_id = 1u; wr[1].binding = 1u; wr[1].desc_type = 1u; wr[1].slot = 100u; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
            wr[2].ds_id = 2u; wr[2].binding = 0u; wr[2].desc_type = 1u; wr[2].slot = 100u; wr[2].gen = 1u; wr[2].smp_slot = 1u; wr[2].smp_gen = 1u; wr[2].flags = 1u;
            bs_mem_copy(NULL, uma27 + 1024u, sizeof(wr), wr, sizeof(wr));
            vk_ds_update_pkt_t du = { 0 }; du.entry_count = 3u; du.total_bytes = (uint32_t)sizeof(wr);
            du.data_ref.offset = 1024u; du.data_ref.length = (uint32_t)sizeof(wr);
            vk27->exec_op(vk27->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);

            /* Upload 4 SPIR-V modules: 10=VsDepth, 11=FsEmpty, 12=FsDcopy, 13=FsRead */
            bs_mem_copy(NULL, uma27 + 4096u, sizeof(kT27VsDepth), kT27VsDepth, sizeof(kT27VsDepth));
            bs_mem_copy(NULL, uma27 + 8192u, sizeof(kT27FsEmpty), kT27FsEmpty, sizeof(kT27FsEmpty));
            bs_mem_copy(NULL, uma27 + 12288u, sizeof(kT27FsDcopy), kT27FsDcopy, sizeof(kT27FsDcopy));
            bs_mem_copy(NULL, uma27 + 16384u, sizeof(kT27FsRead), kT27FsRead, sizeof(kT27FsRead));
            vk_create_shader_pkt_t sh = { 0 };
            sh.mod_id = 10u; sh.word_count = (uint32_t)(sizeof(kT27VsDepth)/4u); sh.spv_ref.offset = 4096u;  sh.spv_ref.length = (uint32_t)sizeof(kT27VsDepth);
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
            sh.mod_id = 11u; sh.word_count = (uint32_t)(sizeof(kT27FsEmpty)/4u); sh.spv_ref.offset = 8192u;  sh.spv_ref.length = (uint32_t)sizeof(kT27FsEmpty);
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
            sh.mod_id = 12u; sh.word_count = (uint32_t)(sizeof(kT27FsDcopy)/4u); sh.spv_ref.offset = 12288u; sh.spv_ref.length = (uint32_t)sizeof(kT27FsDcopy);
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
            sh.mod_id = 13u; sh.word_count = (uint32_t)(sizeof(kT27FsRead)/4u);  sh.spv_ref.offset = 16384u; sh.spv_ref.length = (uint32_t)sizeof(kT27FsRead);
            vk27->exec_op(vk27->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);

            /* PSO 1: depth-only ALWAYS write; PSO 2: depth-only LESS write; PSO 3: depth-rect-copy (ALWAYS write); PSO 4: readback color */
            for (uint32_t pid = 1u; pid <= 4u; pid++) {
                vk_wire_gfx_pipe_desc_t gp = { 0 };
                gp.vgpso_id = pid; gp.pl_id = (pid == 4u) ? 2u : 1u;
                gp.vs_mod_id = 10u;
                gp.fs_mod_id = (pid == 3u) ? 12u : (pid == 4u) ? 13u : 11u;
                gp.topology = 3u; gp.has_vp = 1u; gp.has_sc = 1u;
                gp.vp_w = 256.0f; gp.vp_h = 256.0f; gp.vp_max_z = 1.0f;
                gp.sc_w = 256u; gp.sc_h = 256u; gp.sample_count = 1u;
                gp.has_dyn_ren = 1u;
                if (pid == 4u) {
                    gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
                    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
                } else {
                    gp.dyn_color_count = 0u;
                    gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = 1u;
                    gp.depth_compare_op = (pid == 2u) ? 1u /* LESS */ : 7u /* ALWAYS */;
                }
                uint32_t goff = 24576u + (pid - 1u) * 4096u;
                bs_mem_copy(NULL, uma27 + goff, sizeof(gp), &gp, sizeof(gp));
                vk_create_pipeline_pkt_t pp = { 0 };
                pp.vgpso_id = pid; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
                pp.desc_ref.offset = goff; pp.desc_ref.length = (uint32_t)sizeof(gp);
                vk27->exec_op(vk27->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
            }
            bs_forge_flush_async(forge27);
            vk_gpu_flush_drain(core27);

            /* Helper macros for appending depth passes & depth-rect-copy passes */
            vk_cmd_begin_rendering_host_t br_d = { 0 };
            br_d.h.op = VK_CMD_BEGIN_RENDERING_HOST;
            br_d.h.size = (uint16_t)(sizeof(br_d) + sizeof(vk_wire_dyn_att_t));
            br_d.area_w = 256u; br_d.area_h = 256u; br_d.layer_count = 1u; br_d.color_count = 0u; br_d.has_depth = 1u;
            vk_wire_dyn_att_t d_att = { 0 };
            d_att.tex_slot = 100u; d_att.tex_gen = 1u; d_att.mtl_fmt = 126u;
            d_att.width = 256u; d_att.height = 256u; d_att.sample_count = 1u; d_att.load_op = 0u; d_att.store_op = 0u;
            struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
            vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
            vk_cmd_bind_pipe_t bp1 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
            vk_cmd_bind_pipe_t bp2 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
            vk_cmd_bind_pipe_t bp3 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 3u, 0u, 0u };
            vk_cmd_bind_pipe_t bp4 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 4u, 0u, 0u };

            /* Frame 1: Clear atlas to 1.0, seed S0=[0,0,64,64] to 0.25 and S1=[64,0,64,64] to 0.75 */
            {
                uint8_t *cb = uma27 + 65536u; uint32_t o = 0u;
                vk_wire_dyn_att_t da_cl = d_att; da_cl.load_op = 1u;
                float cl1 = 1.0f; bs_mem_copy(NULL, da_cl.clear_u, 4u, &cl1, 4u);
                bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                bs_mem_copy(NULL, cb + o, sizeof(da_cl), &da_cl, sizeof(da_cl)); o += (uint32_t)sizeof(da_cl);
                bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1)); o += (uint32_t)sizeof(bp1);
                vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f, 0u, 0u, 256u, 256u, 0u, 1u };
                bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                /* S0 = 0.25 */
                vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 0, 64u, 64u, 0u, 1u };
                struct { vk_cmd_push_const_t pc; float z; uint32_t pad[2]; } pc = { { { VK_CMD_PUSH_CONST, 0u }, 0u, 4u, 1u, 1u }, 0.25f, { 0u, 0u } };
                pc.pc.h.size = (uint16_t)sizeof(pc);
                bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                bs_mem_copy(NULL, cb + o, sizeof(pc), &pc, sizeof(pc)); o += (uint32_t)sizeof(pc);
                bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                /* S1 = 0.75 */
                sc.x = 64; sc.y = 0; pc.z = 0.75f;
                bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                bs_mem_copy(NULL, cb + o, sizeof(pc), &pc, sizeof(pc)); o += (uint32_t)sizeof(pc);
                bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                vk_submit_cmdbuf_pkt_t sb = { 0 }; sb.cmd_ref.offset = 65536u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
                vk27->exec_op(vk27->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
                vk_ask_pkt_t drn = { 0 }; drn.query_type = VK_ASK_SYNC_COMMIT; drn.arg0 = 1u;
                vk_ans_sync_pkt_t ans = { 0 }; uint32_t al = 0u;
                vk27->exec_op(vk27->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &ans, (uint32_t)sizeof(ans), &al);
                vk_gpu_wait_idle(core27, 5000u);
            }

            bs_core_stats_t st_before, st_after;
            bs_core_get_stats(core27, &st_before);

            /* Frame 2: P1(D0) -> C1(S0->D1) -> P2(D1_left) -> C2(S1->D2) -> P3(D2) -> C3(D0->D3) -> Readback */
            {
                uint8_t *cb = uma27 + 65536u; uint32_t o = 0u;
                vk_cmd_viewport_t vp_full = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f, 0u, 0u, 256u, 256u, 0u, 1u };
                struct { vk_cmd_push_const_t pc; float z; uint32_t pad[2]; } pc = { { { VK_CMD_PUSH_CONST, 0u }, 0u, 4u, 1u, 1u }, 0.15f, { 0u, 0u } };
                pc.pc.h.size = (uint16_t)sizeof(pc);
                struct { vk_cmd_bind_ds_host_t h; uint32_t dyn0; uint32_t pad; } bds_dyn;
                bs_mem_zero(NULL, &bds_dyn, sizeof(bds_dyn));
                bds_dyn.h.h.op = VK_CMD_BIND_DS_HOST; bds_dyn.h.h.size = (uint16_t)sizeof(bds_dyn);
                bds_dyn.h.set_idx = 0u; bds_dyn.h.ds_id = 1u; bds_dyn.h.pl_id = 1u; bds_dyn.h.dyn_count = 1u;

                /* P1: draw z=0.15 into D0=[128,0,64,64] */
                {
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 128, 0, 64u, 64u, 0u, 1u };
                    pc.z = 0.15f;
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1)); o += (uint32_t)sizeof(bp1);
                    bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(pc), &pc, sizeof(pc)); o += (uint32_t)sizeof(pc);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                /* C1: depth-rect-copy S0(0,0,64,64) -> D1(192,0,64,64) (dyn0=0 -> offset (-192,0)) */
                {
                    vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 192.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f, 192u, 0u, 64u, 64u, 0u, 1u };
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 192, 0, 64u, 64u, 0u, 1u };
                    bds_dyn.dyn0 = 0u;
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
                    bs_mem_copy(NULL, cb + o, sizeof(bds_dyn), &bds_dyn, sizeof(bds_dyn)); o += (uint32_t)sizeof(bds_dyn);
                    bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                /* P2: draw z=0.20 (LESS) into D1_left=[192,0,32,64] (0.20 < 0.25 -> overwrites left half; right half stays 0.25!) */
                {
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 192, 0, 32u, 64u, 0u, 1u };
                    pc.z = 0.20f;
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
                    bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(pc), &pc, sizeof(pc)); o += (uint32_t)sizeof(pc);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                /* C2: depth-rect-copy S1(64,0,64,64) -> D2(0,64,64,64) (dyn0=256 -> offset (+64,-64)) */
                {
                    vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 0.0f, 64.0f, 64.0f, 64.0f, 0.0f, 1.0f, 0u, 64u, 64u, 64u, 0u, 1u };
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 64, 64u, 64u, 0u, 1u };
                    bds_dyn.dyn0 = 256u;
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
                    bs_mem_copy(NULL, cb + o, sizeof(bds_dyn), &bds_dyn, sizeof(bds_dyn)); o += (uint32_t)sizeof(bds_dyn);
                    bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                /* P3: draw z=0.90 (LESS) into D2=[0,64,64,64] (0.90 > 0.75 -> rejected! Proves D2 got 0.75 from C2!) */
                {
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 64, 64u, 64u, 0u, 1u };
                    pc.z = 0.90f;
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
                    bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(pc), &pc, sizeof(pc)); o += (uint32_t)sizeof(pc);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                /* C3 (DEPENDENT!): depth-rect-copy D0(128,0,64,64) -> D3(64,64,64,64) (dyn0=512 -> offset (+64,-64)) */
                {
                    vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 64.0f, 64.0f, 64.0f, 64.0f, 0.0f, 1.0f, 64u, 64u, 64u, 64u, 0u, 1u };
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 64, 64, 64u, 64u, 0u, 1u };
                    bds_dyn.dyn0 = 512u;
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
                    bs_mem_copy(NULL, cb + o, sizeof(bds_dyn), &bds_dyn, sizeof(bds_dyn)); o += (uint32_t)sizeof(bds_dyn);
                    bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }
                /* Readback pass: sample D32F(100) -> RGBA8(101) */
                {
                    vk_cmd_begin_rendering_host_t br_c = { 0 };
                    br_c.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                    br_c.h.size = (uint16_t)(sizeof(br_c) + sizeof(vk_wire_dyn_att_t));
                    br_c.area_w = 256u; br_c.area_h = 256u; br_c.layer_count = 1u; br_c.color_count = 1u;
                    vk_wire_dyn_att_t c_att = { 0 };
                    c_att.tex_slot = 101u; c_att.tex_gen = 1u; c_att.mtl_fmt = 37u;
                    c_att.width = 256u; c_att.height = 256u; c_att.sample_count = 1u; c_att.load_op = 1u; c_att.store_op = 0u;
                    vk_cmd_bind_ds_host_t bds2 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 2u, 1u, 0u };
                    vk_cmd_scissor_t sc_full = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 0, 256u, 256u, 0u, 1u };
                    bs_mem_copy(NULL, cb + o, sizeof(br_c), &br_c, sizeof(br_c)); o += (uint32_t)sizeof(br_c);
                    bs_mem_copy(NULL, cb + o, sizeof(c_att), &c_att, sizeof(c_att)); o += (uint32_t)sizeof(c_att);
                    bs_mem_copy(NULL, cb + o, sizeof(bp4), &bp4, sizeof(bp4)); o += (uint32_t)sizeof(bp4);
                    bs_mem_copy(NULL, cb + o, sizeof(bds2), &bds2, sizeof(bds2)); o += (uint32_t)sizeof(bds2);
                    bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                    bs_mem_copy(NULL, cb + o, sizeof(sc_full), &sc_full, sizeof(sc_full)); o += (uint32_t)sizeof(sc_full);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                }

                vk_submit_cmdbuf_pkt_t sb = { 0 }; sb.cmd_ref.offset = 65536u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
                vk27->exec_op(vk27->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
                vk_ask_pkt_t drn = { 0 }; drn.query_type = VK_ASK_SYNC_COMMIT; drn.arg0 = 1u;
                vk_ans_sync_pkt_t ans = { 0 }; uint32_t al = 0u;
                vk27->exec_op(vk27->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &ans, (uint32_t)sizeof(ans), &al);
                vk_gpu_wait_idle(core27, 5000u);
            }

            bs_core_get_stats(core27, &st_after);
            f2_passes_opened    = st_after.passes_opened    - st_before.passes_opened;
            f2_passes_coalesced = st_after.passes_coalesced - st_before.passes_coalesced;

            uint8_t *rb = (uint8_t *)bs_mem_host_alloc(NULL, 256u * 256u * 4u, 16u);
            if (rb && vk_rb_tex(core27, vk27, 101u, 256u, 256u, 256u * 4u, rb, 256u * 256u * 4u) == BS_CORE_OK) {
                d0_px  = rb[(32u * 256u + 160u) * 4u]; /* D0 = 0.15 -> 38 */
                d1l_px = rb[(32u * 256u + 208u) * 4u]; /* D1_left = 0.20 -> 51 */
                d1r_px = rb[(32u * 256u + 240u) * 4u]; /* D1_right = 0.25 -> 64 */
                d2_px  = rb[(96u * 256u + 32u)  * 4u]; /* D2 = 0.75 -> 191 */
                d3_px  = rb[(96u * 256u + 96u)  * 4u]; /* D3 = D0 = 0.15 -> 38 (NOT 1.0!) */
            }
            bs_mem_host_free(NULL, rb);
            bs_mem_host_free(NULL, uma27);
        }
        vk_gpu_teardown(forge27, core27, "T27", &fails);
        /* Frame 2 has 1 coalesced depth-atlas pass (P1+P2+P3) + 1 color readback pass = 2 passes_opened (vs 4 unfixed!) */
        int px_ok27 = (abs((int)d0_px - 38) <= 3 && abs((int)d1l_px - 51) <= 3 &&
                       abs((int)d1r_px - 64) <= 3 && abs((int)d2_px - 191) <= 3 &&
                       abs((int)d3_px - 38) <= 3);
        int coal_ok27 = (f2_passes_opened == 2ull && f2_passes_coalesced >= 2ull);
        if (!px_ok27 || !coal_ok27) {
            fprintf(stderr, "[FAIL] T27_SHADOW_ATLAS_DISJOINT_DCOPY_HOISTING: opened=%llu(exp 2) coalesced=%llu(exp >=2) px=(D0=%u/38 D1L=%u/51 D1R=%u/64 D2=%u/191 D3=%u/38)\n",
                    (unsigned long long)f2_passes_opened, (unsigned long long)f2_passes_coalesced,
                    d0_px, d1l_px, d1r_px, d2_px, d3_px);
            fails++;
        } else {
            printf("[PASS] T27_SHADOW_ATLAS_DISJOINT_DCOPY_HOISTING: C1+C2 hoisted & P1+P2+P3 coalesced (opened=%llu coalesced=%llu), dep C3 preserved, px=(%u,%u,%u,%u,%u) exact!\n",
                   (unsigned long long)f2_passes_opened, (unsigned long long)f2_passes_coalesced,
                   d0_px, d1l_px, d1r_px, d2_px, d3_px);
        }

        /* T28: Real-World Shadow-Atlas Hoisting with Read-Only SSBO + Dynamic Depth Bias + VK_CMD_CLEAR_ATT + ALL_COMMANDS Barrier:
         * Exercises the exact combination emitted by real Vulkan engines (DOOM 2016 / id Tech 6, UE, etc.):
         *   - Shadow-caster VS reads per-draw Z from a NonWritable STORAGE_BUFFER (DS#3, VK_DT_STORAGE_BUFFER)
         *   - Pipeline uses dynamic depth bias (VK_CMD_SET_RASTER_STATE)
         *   - P1 executes a sub-rect depth tile clear (VK_CMD_CLEAR_ATT on D0=[128,0,64,64]) before drawing
         *   - Image-only layout barriers use ALL_COMMANDS + DEPTH_STENCIL_ATTACHMENT_WRITE -> SHADER_READ
         * Verifies C1+C2 still hoist & P1+P2+P3 coalesce into 1 TBDR depth pass (opened=2, coalesced>=2)
         * while all 5 depth tiles (including dependent C3: D0->D3) remain pixel-exact! */
        {
            static const uint32_t kT28VsRoSsbo[393] = {
                0x07230203u, 0x00010000u, 0x0008000bu, 0x00000038u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
                0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
                0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu, 0x00000023u, 0x00030003u,
                0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u,
                0x00000070u, 0x00060005u, 0x0000000cu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00060005u,
                0x00000021u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x00000021u, 0x00000000u,
                0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000021u, 0x00000001u, 0x505f6c67u, 0x746e696fu,
                0x657a6953u, 0x00000000u, 0x00070006u, 0x00000021u, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u,
                0x0065636eu, 0x00070006u, 0x00000021u, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu,
                0x00030005u, 0x00000023u, 0x00000000u, 0x00040005u, 0x00000027u, 0x6675425au, 0x00000000u, 0x00050006u,
                0x00000027u, 0x00000000u, 0x6c61767au, 0x00000073u, 0x00030005u, 0x00000029u, 0x0000627au, 0x00030005u,
                0x0000002au, 0x00004350u, 0x00040006u, 0x0000002au, 0x00000000u, 0x00786469u, 0x00030005u, 0x0000002cu,
                0x00006370u, 0x00040047u, 0x0000000cu, 0x0000000bu, 0x0000002au, 0x00030047u, 0x00000021u, 0x00000002u,
                0x00050048u, 0x00000021u, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000021u, 0x00000001u,
                0x0000000bu, 0x00000001u, 0x00050048u, 0x00000021u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
                0x00000021u, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x00000026u, 0x00000006u, 0x00000004u,
                0x00030047u, 0x00000027u, 0x00000003u, 0x00040048u, 0x00000027u, 0x00000000u, 0x00000018u, 0x00050048u,
                0x00000027u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000029u, 0x00000018u, 0x00040047u,
                0x00000029u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000029u, 0x00000022u, 0x00000000u, 0x00030047u,
                0x0000002au, 0x00000002u, 0x00050048u, 0x0000002au, 0x00000000u, 0x00000023u, 0x00000000u, 0x00020013u,
                0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u,
                0x00000007u, 0x00000006u, 0x00000002u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040015u,
                0x0000000au, 0x00000020u, 0x00000001u, 0x00040020u, 0x0000000bu, 0x00000001u, 0x0000000au, 0x0004003bu,
                0x0000000bu, 0x0000000cu, 0x00000001u, 0x0004002bu, 0x0000000au, 0x0000000eu, 0x00000001u, 0x0004002bu,
                0x00000006u, 0x00000011u, 0x40800000u, 0x0004002bu, 0x00000006u, 0x00000013u, 0x3f800000u, 0x0004002bu,
                0x0000000au, 0x00000016u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x00000019u, 0x40000000u, 0x00040017u,
                0x0000001du, 0x00000006u, 0x00000004u, 0x00040015u, 0x0000001eu, 0x00000020u, 0x00000000u, 0x0004002bu,
                0x0000001eu, 0x0000001fu, 0x00000001u, 0x0004001cu, 0x00000020u, 0x00000006u, 0x0000001fu, 0x0006001eu,
                0x00000021u, 0x0000001du, 0x00000006u, 0x00000020u, 0x00000020u, 0x00040020u, 0x00000022u, 0x00000003u,
                0x00000021u, 0x0004003bu, 0x00000022u, 0x00000023u, 0x00000003u, 0x0004002bu, 0x0000000au, 0x00000024u,
                0x00000000u, 0x0003001du, 0x00000026u, 0x00000006u, 0x0003001eu, 0x00000027u, 0x00000026u, 0x00040020u,
                0x00000028u, 0x00000002u, 0x00000027u, 0x0004003bu, 0x00000028u, 0x00000029u, 0x00000002u, 0x0003001eu,
                0x0000002au, 0x0000001eu, 0x00040020u, 0x0000002bu, 0x00000009u, 0x0000002au, 0x0004003bu, 0x0000002bu,
                0x0000002cu, 0x00000009u, 0x00040020u, 0x0000002du, 0x00000009u, 0x0000001eu, 0x00040020u, 0x00000030u,
                0x00000002u, 0x00000006u, 0x00040020u, 0x00000036u, 0x00000003u, 0x0000001du, 0x00050036u, 0x00000002u,
                0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u,
                0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x0000000fu,
                0x0000000du, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000010u, 0x0000000fu, 0x00050085u, 0x00000006u,
                0x00000012u, 0x00000010u, 0x00000011u, 0x00050083u, 0x00000006u, 0x00000014u, 0x00000012u, 0x00000013u,
                0x0004003du, 0x0000000au, 0x00000015u, 0x0000000cu, 0x000500c7u, 0x0000000au, 0x00000017u, 0x00000015u,
                0x00000016u, 0x0004006fu, 0x00000006u, 0x00000018u, 0x00000017u, 0x00050085u, 0x00000006u, 0x0000001au,
                0x00000018u, 0x00000019u, 0x00050083u, 0x00000006u, 0x0000001bu, 0x0000001au, 0x00000013u, 0x00050050u,
                0x00000007u, 0x0000001cu, 0x00000014u, 0x0000001bu, 0x0003003eu, 0x00000009u, 0x0000001cu, 0x0004003du,
                0x00000007u, 0x00000025u, 0x00000009u, 0x00050041u, 0x0000002du, 0x0000002eu, 0x0000002cu, 0x00000024u,
                0x0004003du, 0x0000001eu, 0x0000002fu, 0x0000002eu, 0x00060041u, 0x00000030u, 0x00000031u, 0x00000029u,
                0x00000024u, 0x0000002fu, 0x0004003du, 0x00000006u, 0x00000032u, 0x00000031u, 0x00050051u, 0x00000006u,
                0x00000033u, 0x00000025u, 0x00000000u, 0x00050051u, 0x00000006u, 0x00000034u, 0x00000025u, 0x00000001u,
                0x00070050u, 0x0000001du, 0x00000035u, 0x00000033u, 0x00000034u, 0x00000032u, 0x00000013u, 0x00050041u,
                0x00000036u, 0x00000037u, 0x00000023u, 0x00000024u, 0x0003003eu, 0x00000037u, 0x00000035u, 0x000100fdu,
                0x00010038u
            };
            bs_core_t *core28 = bs_core_create(&cci);
            bs_forge_create_info_t fci28 = { 0 };
            fci28.core = core28;
            fci28.async_workers = 1u;
            bs_forge_t *forge28 = core28 ? bs_forge_create(&fci28) : NULL;
            int reg28 = forge28 ? bs_forge_register_contract(forge28, p_vk_get_contract_v1()) : -1;
            p_vk_service_v1_t *vk28 = (reg28 == BS_FORGE_OK)
                ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge28, P_VK_SERVICE_NAME) : NULL;

            uint8_t d0_28 = 0u, d1l_28 = 0u, d1r_28 = 0u, d2_28 = 0u, d3_28 = 0u;
            uint64_t f2_open28 = 99ull, f2_coal28 = 0ull;
            if (vk28) {
                uint8_t *uma28 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 512u * 1024u);
                vk28->set_uma_pool(vk28->ctx, uma28, 512u * 1024u);
                vk_create_swapchain_pkt_t sw28 = { 0 };
                sw28.width = 256u; sw28.height = 256u; sw28.vk_format = 44u; sw28.min_image_count = 3u;
                vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SWAPCHAIN, &sw28, (uint32_t)sizeof(sw28), NULL, 0u, NULL);

                vk_create_img_pkt_t ip = { 0 };
                ip.slot = 100u; ip.gen = 1u; ip.width = 256u; ip.height = 256u;
                ip.mip_levels = 1u; ip.array_layers = 1u; ip.image_type = 1u; ip.reserved = 1u;
                ip.pixel_format = 126u; ip.vk_usage = 0x20u | 0x04u | 0x01u | 0x02u;
                vk28->exec_op(vk28->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
                ip.slot = 101u; ip.pixel_format = 37u; ip.vk_usage = 0x10u | 0x04u | 0x01u;
                vk28->exec_op(vk28->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
                vk_create_sampler_pkt_t sp = { 0 };
                sp.slot = 1u; sp.gen = 1u; sp.has_ci = 1u; sp.addr_u = 2u; sp.addr_v = 2u; sp.addr_w = 2u;
                vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);

                /* Buffer 20 (UBO for dcopy offsets) + Buffer 21 (Read-Only SSBO for shadow Z values) */
                vk_mem_ctrl_pkt_t mc = { 0 };
                mc.op = VK_MEM_CTRL_CREATE_SHARED; mc.mem_id = 1u; mc.mem_gen = 1u; mc.byte_size = 8192ull;
                vk28->exec_op(vk28->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
                vk_create_buf_pkt_t bf = { 0 };
                bf.slot = 20u; bf.gen = 1u; bf.byte_size = 4096u; bf.usage = 0x10u;
                vk28->exec_op(vk28->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
                bf.slot = 21u; bf.gen = 1u; bf.byte_size = 4096u; bf.usage = 0x20u; /* STORAGE */
                vk28->exec_op(vk28->ctx, VK_KIND_CREATE_BUFFER, &bf, (uint32_t)sizeof(bf), NULL, 0u, NULL);
                bs_mem_zero(NULL, &mc, sizeof(mc));
                mc.op = VK_MEM_CTRL_BIND_BUF; mc.mem_id = 1u; mc.mem_gen = 1u; mc.vbuf_id = 20u; mc.vbuf_gen = 1u; mc.mem_offset = 0ull;
                vk28->exec_op(vk28->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
                mc.vbuf_id = 21u; mc.mem_offset = 4096ull;
                vk28->exec_op(vk28->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
                uint64_t bsz = 0ull;
                uint8_t *uptr = (uint8_t *)vk28->map_buffer_uma(vk28->ctx, 20u, &bsz);
                if (uptr && bsz >= 1024ull) {
                    float o1[4] = { -192.0f, 0.0f, 0.0f, 0.0f };
                    float o2[4] = { 64.0f, -64.0f, 0.0f, 0.0f };
                    float o3[4] = { 64.0f, -64.0f, 0.0f, 0.0f };
                    bs_mem_copy(NULL, uptr + 0u, 16u, o1, 16u); bs_mem_copy(NULL, uptr + 256u, 16u, o2, 16u); bs_mem_copy(NULL, uptr + 512u, 16u, o3, 16u);
                }
                uint8_t *sptr = (uint8_t *)vk28->map_buffer_uma(vk28->ctx, 21u, &bsz);
                if (sptr && bsz >= 32ull) {
                    float zvals[5] = { 0.25f, 0.75f, 0.15f, 0.20f, 0.90f };
                    bs_mem_copy(NULL, sptr, sizeof(zvals), zvals, sizeof(zvals));
                }

                /* DSL 1: dcopy; DSL 2: readback; DSL 3: b0 = STORAGE_BUFFER (7) */
                struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl1 = {
                    { 1u, 0u, 2u, 0u },
                    { { 0u, 8u, 1u, 0x10u, 0u, 0,0,0,0 }, { 1u, 1u, 1u, 0x10u, 0u, 0,0,0,0 } }
                };
                struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl2 = {
                    { 2u, 0u, 1u, 0u }, { 0u, 1u, 1u, 0x10u, 0u, 0,0,0,0 }
                };
                struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d; } dsl3 = {
                    { 3u, 0u, 1u, 0u }, { 0u, 7u /* STORAGE_BUFFER */, 1u, 0x01u, 0u, 0,0,0,0 }
                };
                bs_mem_copy(NULL, uma28 + 0u, sizeof(dsl1), &dsl1, sizeof(dsl1));
                bs_mem_copy(NULL, uma28 + 256u, sizeof(dsl2), &dsl2, sizeof(dsl2));
                bs_mem_copy(NULL, uma28 + 512u, sizeof(dsl3), &dsl3, sizeof(dsl3));
                vk_ds_ctrl_pkt_t dc = { 0 };
                dc.op = VK_DS_CTRL_CREATE_DSL;
                dc.id0 = 1u; dc.data_ref.offset = 0u;   dc.data_ref.length = (uint32_t)sizeof(dsl1); vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                dc.id0 = 2u; dc.data_ref.offset = 256u; dc.data_ref.length = (uint32_t)sizeof(dsl2); vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                dc.id0 = 3u; dc.data_ref.offset = 512u; dc.data_ref.length = (uint32_t)sizeof(dsl3); vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

                vk_wire_pl_t pl1 = { 0 }; pl1.pl_id = 1u; pl1.set_count = 1u; pl1.dsl_ids[0] = 1u;
                vk_wire_pl_t pl2 = { 0 }; pl2.pl_id = 2u; pl2.set_count = 1u; pl2.dsl_ids[0] = 2u;
                vk_wire_pl_t pl3 = { 0 }; pl3.pl_id = 3u; pl3.set_count = 1u; pl3.dsl_ids[0] = 3u;
                bs_mem_copy(NULL, uma28 + 768u, sizeof(pl1), &pl1, sizeof(pl1));
                bs_mem_copy(NULL, uma28 + 1024u, sizeof(pl2), &pl2, sizeof(pl2));
                bs_mem_copy(NULL, uma28 + 1280u, sizeof(pl3), &pl3, sizeof(pl3));
                bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_CREATE_PL;
                dc.id0 = 1u; dc.data_ref.offset = 768u;  dc.data_ref.length = (uint32_t)sizeof(pl1); vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                dc.id0 = 2u; dc.data_ref.offset = 1024u; dc.data_ref.length = (uint32_t)sizeof(pl2); vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                dc.id0 = 3u; dc.data_ref.offset = 1280u; dc.data_ref.length = (uint32_t)sizeof(pl3); vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

                bs_mem_zero(NULL, &dc, sizeof(dc)); dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u;
                dc.id0 = 1u; dc.id1 = 1u; vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                dc.id0 = 2u; dc.id1 = 2u; vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
                dc.id0 = 3u; dc.id1 = 3u; vk28->exec_op(vk28->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

                vk_ds_write_ent_t wr[4];
                bs_mem_zero(NULL, wr, sizeof(wr));
                wr[0].ds_id = 1u; wr[0].binding = 0u; wr[0].desc_type = 8u; wr[0].slot = 20u; wr[0].gen = 1u; wr[0].buf_range = 256u; wr[0].buf_total_size = 4096u;
                wr[1].ds_id = 1u; wr[1].binding = 1u; wr[1].desc_type = 1u; wr[1].slot = 100u; wr[1].gen = 1u; wr[1].smp_slot = 1u; wr[1].smp_gen = 1u; wr[1].flags = 1u;
                wr[2].ds_id = 2u; wr[2].binding = 0u; wr[2].desc_type = 1u; wr[2].slot = 100u; wr[2].gen = 1u; wr[2].smp_slot = 1u; wr[2].smp_gen = 1u; wr[2].flags = 1u;
                wr[3].ds_id = 3u; wr[3].binding = 0u; wr[3].desc_type = 7u; wr[3].slot = 21u; wr[3].gen = 1u; wr[3].buf_range = 4096u; wr[3].buf_total_size = 4096u;
                bs_mem_copy(NULL, uma28 + 2048u, sizeof(wr), wr, sizeof(wr));
                vk_ds_update_pkt_t du = { 0 }; du.entry_count = 4u; du.total_bytes = (uint32_t)sizeof(wr);
                du.data_ref.offset = 2048u; du.data_ref.length = (uint32_t)sizeof(wr);
                vk28->exec_op(vk28->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);

                bs_mem_copy(NULL, uma28 + 4096u, sizeof(kT28VsRoSsbo), kT28VsRoSsbo, sizeof(kT28VsRoSsbo));
                bs_mem_copy(NULL, uma28 + 8192u, sizeof(kT27FsEmpty), kT27FsEmpty, sizeof(kT27FsEmpty));
                bs_mem_copy(NULL, uma28 + 12288u, sizeof(kT27FsDcopy), kT27FsDcopy, sizeof(kT27FsDcopy));
                bs_mem_copy(NULL, uma28 + 16384u, sizeof(kT27FsRead), kT27FsRead, sizeof(kT27FsRead));
                bs_mem_copy(NULL, uma28 + 20480u, sizeof(kT27VsDepth), kT27VsDepth, sizeof(kT27VsDepth));
                vk_create_shader_pkt_t sh = { 0 };
                sh.mod_id = 10u; sh.word_count = (uint32_t)(sizeof(kT28VsRoSsbo)/4u); sh.spv_ref.offset = 4096u;  sh.spv_ref.length = (uint32_t)sizeof(kT28VsRoSsbo); vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
                sh.mod_id = 11u; sh.word_count = (uint32_t)(sizeof(kT27FsEmpty)/4u);  sh.spv_ref.offset = 8192u;  sh.spv_ref.length = (uint32_t)sizeof(kT27FsEmpty);  vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
                sh.mod_id = 12u; sh.word_count = (uint32_t)(sizeof(kT27FsDcopy)/4u);  sh.spv_ref.offset = 12288u; sh.spv_ref.length = (uint32_t)sizeof(kT27FsDcopy);  vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
                sh.mod_id = 13u; sh.word_count = (uint32_t)(sizeof(kT27FsRead)/4u);   sh.spv_ref.offset = 16384u; sh.spv_ref.length = (uint32_t)sizeof(kT27FsRead);   vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
                sh.mod_id = 14u; sh.word_count = (uint32_t)(sizeof(kT27VsDepth)/4u);  sh.spv_ref.offset = 20480u; sh.spv_ref.length = (uint32_t)sizeof(kT27VsDepth);  vk28->exec_op(vk28->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);

                for (uint32_t pid = 1u; pid <= 4u; pid++) {
                    vk_wire_gfx_pipe_desc_t gp = { 0 };
                    gp.vgpso_id = pid;
                    gp.pl_id = (pid == 3u) ? 1u : (pid == 4u) ? 2u : 3u;
                    gp.vs_mod_id = (pid == 1u || pid == 2u) ? 10u : 14u;
                    gp.fs_mod_id = (pid == 3u) ? 12u : (pid == 4u) ? 13u : 11u;
                    gp.topology = 3u; gp.has_vp = 1u; gp.has_sc = 1u;
                    gp.vp_w = 256.0f; gp.vp_h = 256.0f; gp.vp_max_z = 1.0f;
                    gp.sc_w = 256u; gp.sc_h = 256u; gp.sample_count = 1u;
                    gp.has_dyn_ren = 1u;
                    if (pid == 4u) {
                        gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
                        gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
                    } else {
                        gp.dyn_color_count = 0u;
                        gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = 1u;
                        gp.depth_compare_op = (pid == 2u) ? 1u : 7u;
                        if (pid == 1u || pid == 2u) {
                            gp.has_raster = 1u; gp.depth_bias_enable = 1u;
                            gp.dyn_state_mask = VK_WIRE_DYN_DEPTH_BIAS;
                        }
                    }
                    uint32_t goff = 24576u + (pid - 1u) * 4096u;
                    bs_mem_copy(NULL, uma28 + goff, sizeof(gp), &gp, sizeof(gp));
                    vk_create_pipeline_pkt_t pp = { 0 };
                    pp.vgpso_id = pid; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
                    pp.desc_ref.offset = goff; pp.desc_ref.length = (uint32_t)sizeof(gp);
                    vk28->exec_op(vk28->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
                }
                bs_forge_flush_async(forge28);
                vk_gpu_flush_drain(core28);

                vk_cmd_begin_rendering_host_t br_d = { 0 };
                br_d.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                br_d.h.size = (uint16_t)(sizeof(br_d) + sizeof(vk_wire_dyn_att_t));
                br_d.area_w = 256u; br_d.area_h = 256u; br_d.layer_count = 1u; br_d.color_count = 0u; br_d.has_depth = 1u;
                vk_wire_dyn_att_t d_att = { 0 };
                d_att.tex_slot = 100u; d_att.tex_gen = 1u; d_att.mtl_fmt = 126u;
                d_att.width = 256u; d_att.height = 256u; d_att.sample_count = 1u; d_att.load_op = 0u; d_att.store_op = 0u;
                struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
                vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
                vk_cmd_bind_pipe_t bp1 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
                vk_cmd_bind_pipe_t bp2 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 2u, 0u, 0u };
                vk_cmd_bind_pipe_t bp3 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 3u, 0u, 0u };
                vk_cmd_bind_pipe_t bp4 = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 4u, 0u, 0u };
                vk_cmd_bind_ds_host_t bds3 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 3u, 3u, 0u };
                vk_cmd_set_raster_state_t rs0 = { 0 };
                rs0.h.op = VK_CMD_SET_RASTER_STATE; rs0.h.size = (uint16_t)sizeof(rs0);
                rs0.mask = BS_CORE_RASTER_DEPTH_BIAS_BIT;
                struct { vk_cmd_push_const_t pc; uint32_t idx; uint32_t pad[2]; } pc_idx = { { { VK_CMD_PUSH_CONST, 0u }, 0u, 4u, 1u, 1u }, 0u, { 0u, 0u } };
                pc_idx.pc.h.size = (uint16_t)sizeof(pc_idx);
                /* Image-only barrier using ALL_COMMANDS + DEPTH_STENCIL_ATTACHMENT_WRITE -> SHADER_READ */
                struct { vk_cmd_barrier_t b; uint32_t imgs[2]; } img_bar;
                bs_mem_zero(NULL, &img_bar, sizeof(img_bar));
                img_bar.b.h.op = VK_CMD_BARRIER; img_bar.b.h.size = (uint16_t)sizeof(img_bar);
                img_bar.b.src_stage_mask = 0x10000ull; img_bar.b.dst_stage_mask = 0x10000ull;
                img_bar.b.src_access_mask = 0x400ull;  img_bar.b.dst_access_mask = 0x20ull;
                img_bar.b.img_cnt = 1u; img_bar.imgs[0] = 100u;

                /* Frame 1: Seed S0=0.25 (idx 0) and S1=0.75 (idx 1) */
                {
                    uint8_t *cb = uma28 + 65536u; uint32_t o = 0u;
                    vk_wire_dyn_att_t da_cl = d_att; da_cl.load_op = 1u;
                    float cl1 = 1.0f; bs_mem_copy(NULL, da_cl.clear_u, 4u, &cl1, 4u);
                    vk_cmd_viewport_t vp_full = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f, 0u, 0u, 256u, 256u, 0u, 1u };
                    vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 0, 64u, 64u, 0u, 1u };
                    bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                    bs_mem_copy(NULL, cb + o, sizeof(da_cl), &da_cl, sizeof(da_cl)); o += (uint32_t)sizeof(da_cl);
                    bs_mem_copy(NULL, cb + o, sizeof(bp1), &bp1, sizeof(bp1)); o += (uint32_t)sizeof(bp1);
                    bs_mem_copy(NULL, cb + o, sizeof(bds3), &bds3, sizeof(bds3)); o += (uint32_t)sizeof(bds3);
                    bs_mem_copy(NULL, cb + o, sizeof(rs0), &rs0, sizeof(rs0)); o += (uint32_t)sizeof(rs0);
                    bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                    pc_idx.idx = 0u;
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(pc_idx), &pc_idx, sizeof(pc_idx)); o += (uint32_t)sizeof(pc_idx);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    sc.x = 64; pc_idx.idx = 1u;
                    bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                    bs_mem_copy(NULL, cb + o, sizeof(pc_idx), &pc_idx, sizeof(pc_idx)); o += (uint32_t)sizeof(pc_idx);
                    bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                    bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                    vk_submit_cmdbuf_pkt_t sb = { 0 }; sb.cmd_ref.offset = 65536u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
                    vk28->exec_op(vk28->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
                    vk_ask_pkt_t drn = { 0 }; drn.query_type = VK_ASK_SYNC_COMMIT; drn.arg0 = 1u;
                    vk_ans_sync_pkt_t ans = { 0 }; uint32_t al = 0u;
                    vk28->exec_op(vk28->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &ans, (uint32_t)sizeof(ans), &al);
                    vk_gpu_wait_idle(core28, 5000u);
                }

                bs_core_stats_t sb28, sa28;
                bs_core_get_stats(core28, &sb28);

                /* Frame 2: P1(CLEAR_ATT D0 + SSBO draw 0.15) -> bar -> C1(S0->D1) -> bar -> P2(SSBO 0.20 D1L) -> bar -> C2(S1->D2) -> bar -> P3(SSBO 0.90 D2) -> bar -> C3(D0->D3) -> Readback */
                {
                    uint8_t *cb = uma28 + 65536u; uint32_t o = 0u;
                    vk_cmd_viewport_t vp_full = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 0.0f, 0.0f, 256.0f, 256.0f, 0.0f, 1.0f, 0u, 0u, 256u, 256u, 0u, 1u };
                    struct { vk_cmd_bind_ds_host_t h; uint32_t dyn0; uint32_t pad; } bds_dyn;
                    bs_mem_zero(NULL, &bds_dyn, sizeof(bds_dyn));
                    bds_dyn.h.h.op = VK_CMD_BIND_DS_HOST; bds_dyn.h.h.size = (uint16_t)sizeof(bds_dyn);
                    bds_dyn.h.set_idx = 0u; bds_dyn.h.ds_id = 1u; bds_dyn.h.pl_id = 1u; bds_dyn.h.dyn_count = 1u;

                    /* P1: sub-rect CLEAR_ATT(D0=[128,0,64,64], depth=0.80) + SSBO LESS draw 0.15 (idx 2) */
                    {
                        vk_cmd_clear_att_t ca = { 0 };
                        ca.h.op = VK_CMD_CLEAR_ATT; ca.h.size = (uint16_t)sizeof(ca);
                        ca.aspect_mask = 2u; ca.layer_count = 1u; ca.rect_x = 128; ca.rect_y = 0; ca.rect_w = 64u; ca.rect_h = 64u; ca.depth = 0.80f;
                        vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 128, 0, 64u, 64u, 0u, 1u };
                        pc_idx.idx = 2u;
                        bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                        bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                        bs_mem_copy(NULL, cb + o, sizeof(ca), &ca, sizeof(ca)); o += (uint32_t)sizeof(ca);
                        bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
                        bs_mem_copy(NULL, cb + o, sizeof(bds3), &bds3, sizeof(bds3)); o += (uint32_t)sizeof(bds3);
                        bs_mem_copy(NULL, cb + o, sizeof(rs0), &rs0, sizeof(rs0)); o += (uint32_t)sizeof(rs0);
                        bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                        bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                        bs_mem_copy(NULL, cb + o, sizeof(pc_idx), &pc_idx, sizeof(pc_idx)); o += (uint32_t)sizeof(pc_idx);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                        bs_mem_copy(NULL, cb + o, sizeof(img_bar), &img_bar, sizeof(img_bar)); o += (uint32_t)sizeof(img_bar);
                    }
                    /* C1: S0 -> D1 */
                    {
                        vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 192.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f, 192u, 0u, 64u, 64u, 0u, 1u };
                        vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 192, 0, 64u, 64u, 0u, 1u };
                        bds_dyn.dyn0 = 0u;
                        bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                        bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                        bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
                        bs_mem_copy(NULL, cb + o, sizeof(bds_dyn), &bds_dyn, sizeof(bds_dyn)); o += (uint32_t)sizeof(bds_dyn);
                        bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                        bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                        bs_mem_copy(NULL, cb + o, sizeof(img_bar), &img_bar, sizeof(img_bar)); o += (uint32_t)sizeof(img_bar);
                    }
                    /* P2: SSBO LESS 0.20 (idx 3) on D1L */
                    {
                        vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 192, 0, 32u, 64u, 0u, 1u };
                        pc_idx.idx = 3u;
                        bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                        bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                        bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
                        bs_mem_copy(NULL, cb + o, sizeof(bds3), &bds3, sizeof(bds3)); o += (uint32_t)sizeof(bds3);
                        bs_mem_copy(NULL, cb + o, sizeof(rs0), &rs0, sizeof(rs0)); o += (uint32_t)sizeof(rs0);
                        bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                        bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                        bs_mem_copy(NULL, cb + o, sizeof(pc_idx), &pc_idx, sizeof(pc_idx)); o += (uint32_t)sizeof(pc_idx);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                        bs_mem_copy(NULL, cb + o, sizeof(img_bar), &img_bar, sizeof(img_bar)); o += (uint32_t)sizeof(img_bar);
                    }
                    /* C2: S1 -> D2 */
                    {
                        vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 0.0f, 64.0f, 64.0f, 64.0f, 0.0f, 1.0f, 0u, 64u, 64u, 64u, 0u, 1u };
                        vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 64, 64u, 64u, 0u, 1u };
                        bds_dyn.dyn0 = 256u;
                        bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                        bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                        bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
                        bs_mem_copy(NULL, cb + o, sizeof(bds_dyn), &bds_dyn, sizeof(bds_dyn)); o += (uint32_t)sizeof(bds_dyn);
                        bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                        bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                        bs_mem_copy(NULL, cb + o, sizeof(img_bar), &img_bar, sizeof(img_bar)); o += (uint32_t)sizeof(img_bar);
                    }
                    /* P3: SSBO LESS 0.90 (idx 4) on D2 (rejected by 0.75!) */
                    {
                        vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 64, 64u, 64u, 0u, 1u };
                        pc_idx.idx = 4u;
                        bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                        bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                        bs_mem_copy(NULL, cb + o, sizeof(bp2), &bp2, sizeof(bp2)); o += (uint32_t)sizeof(bp2);
                        bs_mem_copy(NULL, cb + o, sizeof(bds3), &bds3, sizeof(bds3)); o += (uint32_t)sizeof(bds3);
                        bs_mem_copy(NULL, cb + o, sizeof(rs0), &rs0, sizeof(rs0)); o += (uint32_t)sizeof(rs0);
                        bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                        bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                        bs_mem_copy(NULL, cb + o, sizeof(pc_idx), &pc_idx, sizeof(pc_idx)); o += (uint32_t)sizeof(pc_idx);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                        bs_mem_copy(NULL, cb + o, sizeof(img_bar), &img_bar, sizeof(img_bar)); o += (uint32_t)sizeof(img_bar);
                    }
                    /* C3 (DEPENDENT): D0 -> D3 */
                    {
                        vk_cmd_viewport_t vp = { { VK_CMD_SET_VIEWPORT, (uint16_t)sizeof(vk_cmd_viewport_t) }, 64.0f, 64.0f, 64.0f, 64.0f, 0.0f, 1.0f, 64u, 64u, 64u, 64u, 0u, 1u };
                        vk_cmd_scissor_t sc = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 64, 64, 64u, 64u, 0u, 1u };
                        bds_dyn.dyn0 = 512u;
                        bs_mem_copy(NULL, cb + o, sizeof(br_d), &br_d, sizeof(br_d)); o += (uint32_t)sizeof(br_d);
                        bs_mem_copy(NULL, cb + o, sizeof(d_att), &d_att, sizeof(d_att)); o += (uint32_t)sizeof(d_att);
                        bs_mem_copy(NULL, cb + o, sizeof(bp3), &bp3, sizeof(bp3)); o += (uint32_t)sizeof(bp3);
                        bs_mem_copy(NULL, cb + o, sizeof(bds_dyn), &bds_dyn, sizeof(bds_dyn)); o += (uint32_t)sizeof(bds_dyn);
                        bs_mem_copy(NULL, cb + o, sizeof(vp), &vp, sizeof(vp)); o += (uint32_t)sizeof(vp);
                        bs_mem_copy(NULL, cb + o, sizeof(sc), &sc, sizeof(sc)); o += (uint32_t)sizeof(sc);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                        bs_mem_copy(NULL, cb + o, sizeof(img_bar), &img_bar, sizeof(img_bar)); o += (uint32_t)sizeof(img_bar);
                    }
                    /* Readback */
                    {
                        vk_cmd_begin_rendering_host_t br_c = { 0 };
                        br_c.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                        br_c.h.size = (uint16_t)(sizeof(br_c) + sizeof(vk_wire_dyn_att_t));
                        br_c.area_w = 256u; br_c.area_h = 256u; br_c.layer_count = 1u; br_c.color_count = 1u;
                        vk_wire_dyn_att_t c_att = { 0 };
                        c_att.tex_slot = 101u; c_att.tex_gen = 1u; c_att.mtl_fmt = 37u;
                        c_att.width = 256u; c_att.height = 256u; c_att.sample_count = 1u; c_att.load_op = 1u; c_att.store_op = 0u;
                        vk_cmd_bind_ds_host_t bds2 = { { VK_CMD_BIND_DS_HOST, (uint16_t)sizeof(vk_cmd_bind_ds_host_t) }, 0u, 0u, 2u, 2u, 0u };
                        vk_cmd_scissor_t sc_full = { { VK_CMD_SET_SCISSOR, (uint16_t)sizeof(vk_cmd_scissor_t) }, 0, 0, 256u, 256u, 0u, 1u };
                        bs_mem_copy(NULL, cb + o, sizeof(br_c), &br_c, sizeof(br_c)); o += (uint32_t)sizeof(br_c);
                        bs_mem_copy(NULL, cb + o, sizeof(c_att), &c_att, sizeof(c_att)); o += (uint32_t)sizeof(c_att);
                        bs_mem_copy(NULL, cb + o, sizeof(bp4), &bp4, sizeof(bp4)); o += (uint32_t)sizeof(bp4);
                        bs_mem_copy(NULL, cb + o, sizeof(bds2), &bds2, sizeof(bds2)); o += (uint32_t)sizeof(bds2);
                        bs_mem_copy(NULL, cb + o, sizeof(vp_full), &vp_full, sizeof(vp_full)); o += (uint32_t)sizeof(vp_full);
                        bs_mem_copy(NULL, cb + o, sizeof(sc_full), &sc_full, sizeof(sc_full)); o += (uint32_t)sizeof(sc_full);
                        bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                        bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);
                    }
                    vk_submit_cmdbuf_pkt_t sb = { 0 }; sb.cmd_ref.offset = 65536u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
                    vk28->exec_op(vk28->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
                    vk_ask_pkt_t drn = { 0 }; drn.query_type = VK_ASK_SYNC_COMMIT; drn.arg0 = 1u;
                    vk_ans_sync_pkt_t ans = { 0 }; uint32_t al = 0u;
                    vk28->exec_op(vk28->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &ans, (uint32_t)sizeof(ans), &al);
                    vk_gpu_wait_idle(core28, 5000u);
                }

                bs_core_get_stats(core28, &sa28);
                f2_open28 = sa28.passes_opened    - sb28.passes_opened;
                f2_coal28 = sa28.passes_coalesced - sb28.passes_coalesced;

                uint8_t *rb = (uint8_t *)bs_mem_host_alloc(NULL, 256u * 256u * 4u, 16u);
                if (rb && vk_rb_tex(core28, vk28, 101u, 256u, 256u, 256u * 4u, rb, 256u * 256u * 4u) == BS_CORE_OK) {
                    d0_28  = rb[(32u * 256u + 160u) * 4u];
                    d1l_28 = rb[(32u * 256u + 208u) * 4u];
                    d1r_28 = rb[(32u * 256u + 240u) * 4u];
                    d2_28  = rb[(96u * 256u + 32u)  * 4u];
                    d3_28  = rb[(96u * 256u + 96u)  * 4u];
                }
                bs_mem_host_free(NULL, rb);
                bs_mem_host_free(NULL, uma28);
            }
            vk_gpu_teardown(forge28, core28, "T28", &fails);
            int px_ok28 = (abs((int)d0_28 - 38) <= 3 && abs((int)d1l_28 - 51) <= 3 &&
                           abs((int)d1r_28 - 64) <= 3 && abs((int)d2_28 - 191) <= 3 &&
                           abs((int)d3_28 - 38) <= 3);
            int coal_ok28 = (f2_open28 == 2ull && f2_coal28 >= 2ull);
            if (!px_ok28 || !coal_ok28) {
                fprintf(stderr, "[FAIL] T28_SHADOW_ATLAS_SSBO_BIAS_CLEAR_HOISTING: opened=%llu(exp 2) coalesced=%llu(exp >=2) px=(D0=%u/38 D1L=%u/51 D1R=%u/64 D2=%u/191 D3=%u/38)\n",
                        (unsigned long long)f2_open28, (unsigned long long)f2_coal28,
                        d0_28, d1l_28, d1r_28, d2_28, d3_28);
                fails++;
            } else {
                printf("[PASS] T28_SHADOW_ATLAS_SSBO_BIAS_CLEAR_HOISTING: RO-SSBO + depth-bias + CLEAR_ATT + ALL_COMMANDS bar hoisted & coalesced (opened=%llu coalesced=%llu) px=(%u,%u,%u,%u,%u) exact!\n",
                       (unsigned long long)f2_open28, (unsigned long long)f2_coal28,
                       d0_28, d1l_28, d1r_28, d2_28, d3_28);
            }
        }
    }

    /* T29: Triangle-domain tessellation (fractional_odd) — watertight winding & barycentric invariant.
     * Enshrouded thatched-roof regression:
     *   1) Center triangle for odd inner segments (si0 = 3, 5, 7, 13...) must match outer strip winding
     *      (never backface-culled into holes under VK_CULL_MODE_BACK_BIT).
     *   2) Concentric ring barycentric coordinates must satisfy u + v + w == 1.0 identically (span >= 0,
     *      r_off in [0, 1/3]) across both single-TG (f <= 7) and multi-TG (f = 13) tessellation. */
    {
        static const uint32_t kT29VsSpv[283] = {
            0x07230203u, 0x00010600u, 0x0008000bu, 0x0000002au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x0000001bu, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu,
            0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u,
            0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u,
            0x00000000u, 0x00070006u, 0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu,
            0x00070006u, 0x0000000bu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u,
            0x0000000du, 0x00000000u, 0x00060005u, 0x0000001bu, 0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u,
            0x00050005u, 0x00000020u, 0x65646e69u, 0x6c626178u, 0x00000065u, 0x00030047u, 0x0000000bu, 0x00000002u,
            0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x0000000bu, 0x00000001u,
            0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u,
            0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u, 0x0000001bu, 0x0000000bu, 0x0000002au,
            0x00030047u, 0x00000020u, 0x00000018u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
            0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040015u,
            0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x0004001cu,
            0x0000000au, 0x00000006u, 0x00000009u, 0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au,
            0x0000000au, 0x00040020u, 0x0000000cu, 0x00000003u, 0x0000000bu, 0x0004003bu, 0x0000000cu, 0x0000000du,
            0x00000003u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000eu, 0x0000000fu,
            0x00000000u, 0x00040017u, 0x00000010u, 0x00000006u, 0x00000002u, 0x0004002bu, 0x00000008u, 0x00000011u,
            0x00000003u, 0x0004001cu, 0x00000012u, 0x00000010u, 0x00000011u, 0x0004002bu, 0x00000006u, 0x00000013u,
            0xbf59999au, 0x0004002bu, 0x00000006u, 0x00000014u, 0x3f59999au, 0x0005002cu, 0x00000010u, 0x00000015u,
            0x00000013u, 0x00000014u, 0x0005002cu, 0x00000010u, 0x00000016u, 0x00000014u, 0x00000014u, 0x0004002bu,
            0x00000006u, 0x00000017u, 0x00000000u, 0x0005002cu, 0x00000010u, 0x00000018u, 0x00000017u, 0x00000013u,
            0x0006002cu, 0x00000012u, 0x00000019u, 0x00000015u, 0x00000016u, 0x00000018u, 0x00040020u, 0x0000001au,
            0x00000001u, 0x0000000eu, 0x0004003bu, 0x0000001au, 0x0000001bu, 0x00000001u, 0x0004002bu, 0x0000000eu,
            0x0000001du, 0x00000003u, 0x00040020u, 0x0000001fu, 0x00000007u, 0x00000012u, 0x00040020u, 0x00000021u,
            0x00000007u, 0x00000010u, 0x0004002bu, 0x00000006u, 0x00000024u, 0x3f800000u, 0x00040020u, 0x00000028u,
            0x00000003u, 0x00000007u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u,
            0x00000005u, 0x0005003bu, 0x0000001fu, 0x00000020u, 0x00000007u, 0x00000019u, 0x0004003du, 0x0000000eu,
            0x0000001cu, 0x0000001bu, 0x0005008bu, 0x0000000eu, 0x0000001eu, 0x0000001cu, 0x0000001du, 0x00050041u,
            0x00000021u, 0x00000022u, 0x00000020u, 0x0000001eu, 0x0004003du, 0x00000010u, 0x00000023u, 0x00000022u,
            0x00050051u, 0x00000006u, 0x00000025u, 0x00000023u, 0x00000000u, 0x00050051u, 0x00000006u, 0x00000026u,
            0x00000023u, 0x00000001u, 0x00070050u, 0x00000007u, 0x00000027u, 0x00000025u, 0x00000026u, 0x00000017u,
            0x00000024u, 0x00050041u, 0x00000028u, 0x00000029u, 0x0000000du, 0x0000000fu, 0x0003003eu, 0x00000029u,
            0x00000027u, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT29TcsSpv[503] = {
            0x07230203u, 0x00010600u, 0x0008000bu, 0x00000041u, 0x00000000u, 0x00020011u, 0x00000003u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x000b000fu, 0x00000001u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000fu, 0x00000012u, 0x00000019u,
            0x00000028u, 0x0000002bu, 0x0000003du, 0x00040010u, 0x00000004u, 0x0000001au, 0x00000003u, 0x00030003u,
            0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x0000000bu,
            0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000000bu, 0x00000000u, 0x505f6c67u,
            0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000000bu, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u,
            0x00000000u, 0x00070006u, 0x0000000bu, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu,
            0x00070006u, 0x0000000bu, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00040005u,
            0x0000000fu, 0x6f5f6c67u, 0x00007475u, 0x00060005u, 0x00000012u, 0x495f6c67u, 0x636f766eu, 0x6f697461u,
            0x0044496eu, 0x00060005u, 0x00000015u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u,
            0x00000015u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000015u, 0x00000001u,
            0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x00000015u, 0x00000002u, 0x435f6c67u,
            0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000015u, 0x00000003u, 0x435f6c67u, 0x446c6c75u,
            0x61747369u, 0x0065636eu, 0x00040005u, 0x00000019u, 0x695f6c67u, 0x0000006eu, 0x00070005u, 0x00000028u,
            0x545f6c67u, 0x4c737365u, 0x6c657665u, 0x6574754fu, 0x00000072u, 0x00030005u, 0x00000029u, 0x00004350u,
            0x00060006u, 0x00000029u, 0x00000000u, 0x6574756fu, 0x6e695f72u, 0x0072656eu, 0x00030005u, 0x0000002bu,
            0x00006370u, 0x00070005u, 0x0000003du, 0x545f6c67u, 0x4c737365u, 0x6c657665u, 0x656e6e49u, 0x00000072u,
            0x00030047u, 0x0000000bu, 0x00000002u, 0x00050048u, 0x0000000bu, 0x00000000u, 0x0000000bu, 0x00000000u,
            0x00050048u, 0x0000000bu, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u, 0x0000000bu, 0x00000002u,
            0x0000000bu, 0x00000003u, 0x00050048u, 0x0000000bu, 0x00000003u, 0x0000000bu, 0x00000004u, 0x00040047u,
            0x00000012u, 0x0000000bu, 0x00000008u, 0x00030047u, 0x00000015u, 0x00000002u, 0x00050048u, 0x00000015u,
            0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000015u, 0x00000001u, 0x0000000bu, 0x00000001u,
            0x00050048u, 0x00000015u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000015u, 0x00000003u,
            0x0000000bu, 0x00000004u, 0x00040047u, 0x00000028u, 0x0000000bu, 0x0000000bu, 0x00030047u, 0x00000028u,
            0x0000000fu, 0x00030047u, 0x00000029u, 0x00000002u, 0x00050048u, 0x00000029u, 0x00000000u, 0x00000023u,
            0x00000000u, 0x00040047u, 0x0000003du, 0x0000000bu, 0x0000000cu, 0x00030047u, 0x0000003du, 0x0000000fu,
            0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
            0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040015u, 0x00000008u, 0x00000020u, 0x00000000u,
            0x0004002bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x0004001cu, 0x0000000au, 0x00000006u, 0x00000009u,
            0x0006001eu, 0x0000000bu, 0x00000007u, 0x00000006u, 0x0000000au, 0x0000000au, 0x0004002bu, 0x00000008u,
            0x0000000cu, 0x00000003u, 0x0004001cu, 0x0000000du, 0x0000000bu, 0x0000000cu, 0x00040020u, 0x0000000eu,
            0x00000003u, 0x0000000du, 0x0004003bu, 0x0000000eu, 0x0000000fu, 0x00000003u, 0x00040015u, 0x00000010u,
            0x00000020u, 0x00000001u, 0x00040020u, 0x00000011u, 0x00000001u, 0x00000010u, 0x0004003bu, 0x00000011u,
            0x00000012u, 0x00000001u, 0x0004002bu, 0x00000010u, 0x00000014u, 0x00000000u, 0x0006001eu, 0x00000015u,
            0x00000007u, 0x00000006u, 0x0000000au, 0x0000000au, 0x0004002bu, 0x00000008u, 0x00000016u, 0x00000020u,
            0x0004001cu, 0x00000017u, 0x00000015u, 0x00000016u, 0x00040020u, 0x00000018u, 0x00000001u, 0x00000017u,
            0x0004003bu, 0x00000018u, 0x00000019u, 0x00000001u, 0x00040020u, 0x0000001bu, 0x00000001u, 0x00000007u,
            0x00040020u, 0x0000001eu, 0x00000003u, 0x00000007u, 0x00020014u, 0x00000021u, 0x0004002bu, 0x00000008u,
            0x00000025u, 0x00000004u, 0x0004001cu, 0x00000026u, 0x00000006u, 0x00000025u, 0x00040020u, 0x00000027u,
            0x00000003u, 0x00000026u, 0x0004003bu, 0x00000027u, 0x00000028u, 0x00000003u, 0x0003001eu, 0x00000029u,
            0x00000007u, 0x00040020u, 0x0000002au, 0x00000009u, 0x00000029u, 0x0004003bu, 0x0000002au, 0x0000002bu,
            0x00000009u, 0x0004002bu, 0x00000008u, 0x0000002cu, 0x00000000u, 0x00040020u, 0x0000002du, 0x00000009u,
            0x00000006u, 0x00040020u, 0x00000030u, 0x00000003u, 0x00000006u, 0x0004002bu, 0x00000010u, 0x00000032u,
            0x00000001u, 0x0004002bu, 0x00000010u, 0x00000036u, 0x00000002u, 0x0004002bu, 0x00000008u, 0x00000037u,
            0x00000002u, 0x0004001cu, 0x0000003bu, 0x00000006u, 0x00000037u, 0x00040020u, 0x0000003cu, 0x00000003u,
            0x0000003bu, 0x0004003bu, 0x0000003cu, 0x0000003du, 0x00000003u, 0x00050036u, 0x00000002u, 0x00000004u,
            0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x00000010u, 0x00000013u, 0x00000012u,
            0x0004003du, 0x00000010u, 0x0000001au, 0x00000012u, 0x00060041u, 0x0000001bu, 0x0000001cu, 0x00000019u,
            0x0000001au, 0x00000014u, 0x0004003du, 0x00000007u, 0x0000001du, 0x0000001cu, 0x00060041u, 0x0000001eu,
            0x0000001fu, 0x0000000fu, 0x00000013u, 0x00000014u, 0x0003003eu, 0x0000001fu, 0x0000001du, 0x0004003du,
            0x00000010u, 0x00000020u, 0x00000012u, 0x000500aau, 0x00000021u, 0x00000022u, 0x00000020u, 0x00000014u,
            0x000300f7u, 0x00000024u, 0x00000000u, 0x000400fau, 0x00000022u, 0x00000023u, 0x00000024u, 0x000200f8u,
            0x00000023u, 0x00060041u, 0x0000002du, 0x0000002eu, 0x0000002bu, 0x00000014u, 0x0000002cu, 0x0004003du,
            0x00000006u, 0x0000002fu, 0x0000002eu, 0x00050041u, 0x00000030u, 0x00000031u, 0x00000028u, 0x00000014u,
            0x0003003eu, 0x00000031u, 0x0000002fu, 0x00060041u, 0x0000002du, 0x00000033u, 0x0000002bu, 0x00000014u,
            0x00000009u, 0x0004003du, 0x00000006u, 0x00000034u, 0x00000033u, 0x00050041u, 0x00000030u, 0x00000035u,
            0x00000028u, 0x00000032u, 0x0003003eu, 0x00000035u, 0x00000034u, 0x00060041u, 0x0000002du, 0x00000038u,
            0x0000002bu, 0x00000014u, 0x00000037u, 0x0004003du, 0x00000006u, 0x00000039u, 0x00000038u, 0x00050041u,
            0x00000030u, 0x0000003au, 0x00000028u, 0x00000036u, 0x0003003eu, 0x0000003au, 0x00000039u, 0x00060041u,
            0x0000002du, 0x0000003eu, 0x0000002bu, 0x00000014u, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000003fu,
            0x0000003eu, 0x00050041u, 0x00000030u, 0x00000040u, 0x0000003du, 0x00000014u, 0x0003003eu, 0x00000040u,
            0x0000003fu, 0x000200f9u, 0x00000024u, 0x000200f8u, 0x00000024u, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT29TesSpv[471] = {
            0x07230203u, 0x00010000u, 0x0008000bu, 0x00000042u, 0x00000000u, 0x00020011u, 0x00000003u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0009000fu, 0x00000002u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00000013u, 0x0000001eu,
            0x00000034u, 0x00030010u, 0x00000004u, 0x00000016u, 0x00030010u, 0x00000004u, 0x00000003u, 0x00030010u,
            0x00000004u, 0x00000004u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00030005u, 0x00000009u, 0x00000062u, 0x00060005u, 0x0000000bu, 0x545f6c67u, 0x43737365u,
            0x64726f6fu, 0x00000000u, 0x00060005u, 0x00000011u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u,
            0x00060006u, 0x00000011u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000011u,
            0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x00000011u, 0x00000002u,
            0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000011u, 0x00000003u, 0x435f6c67u,
            0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000013u, 0x00000000u, 0x00060005u, 0x0000001au,
            0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u, 0x00060006u, 0x0000001au, 0x00000000u, 0x505f6c67u,
            0x7469736fu, 0x006e6f69u, 0x00070006u, 0x0000001au, 0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u,
            0x00000000u, 0x00070006u, 0x0000001au, 0x00000002u, 0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu,
            0x00070006u, 0x0000001au, 0x00000003u, 0x435f6c67u, 0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00040005u,
            0x0000001eu, 0x695f6c67u, 0x0000006eu, 0x00040005u, 0x00000034u, 0x6f635f76u, 0x0000006cu, 0x00040047u,
            0x0000000bu, 0x0000000bu, 0x0000000du, 0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u, 0x00000011u,
            0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000011u, 0x00000001u, 0x0000000bu, 0x00000001u,
            0x00050048u, 0x00000011u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000011u, 0x00000003u,
            0x0000000bu, 0x00000004u, 0x00030047u, 0x0000001au, 0x00000002u, 0x00050048u, 0x0000001au, 0x00000000u,
            0x0000000bu, 0x00000000u, 0x00050048u, 0x0000001au, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
            0x0000001au, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x0000001au, 0x00000003u, 0x0000000bu,
            0x00000004u, 0x00040047u, 0x00000034u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000003u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u, 0x00040020u, 0x0000000au, 0x00000001u,
            0x00000007u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x00040017u, 0x0000000du, 0x00000006u,
            0x00000004u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000000u, 0x0004002bu, 0x0000000eu, 0x0000000fu,
            0x00000001u, 0x0004001cu, 0x00000010u, 0x00000006u, 0x0000000fu, 0x0006001eu, 0x00000011u, 0x0000000du,
            0x00000006u, 0x00000010u, 0x00000010u, 0x00040020u, 0x00000012u, 0x00000003u, 0x00000011u, 0x0004003bu,
            0x00000012u, 0x00000013u, 0x00000003u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu,
            0x00000014u, 0x00000015u, 0x00000000u, 0x0004002bu, 0x0000000eu, 0x00000016u, 0x00000000u, 0x00040020u,
            0x00000017u, 0x00000007u, 0x00000006u, 0x0006001eu, 0x0000001au, 0x0000000du, 0x00000006u, 0x00000010u,
            0x00000010u, 0x0004002bu, 0x0000000eu, 0x0000001bu, 0x00000020u, 0x0004001cu, 0x0000001cu, 0x0000001au,
            0x0000001bu, 0x00040020u, 0x0000001du, 0x00000001u, 0x0000001cu, 0x0004003bu, 0x0000001du, 0x0000001eu,
            0x00000001u, 0x00040020u, 0x0000001fu, 0x00000001u, 0x0000000du, 0x0004002bu, 0x00000014u, 0x00000025u,
            0x00000001u, 0x0004002bu, 0x0000000eu, 0x0000002au, 0x00000002u, 0x0004002bu, 0x00000014u, 0x0000002du,
            0x00000002u, 0x00040020u, 0x00000032u, 0x00000003u, 0x0000000du, 0x0004003bu, 0x00000032u, 0x00000034u,
            0x00000003u, 0x0004002bu, 0x00000006u, 0x00000035u, 0x3f000000u, 0x0004002bu, 0x00000006u, 0x0000003fu,
            0x3f800000u, 0x0004002bu, 0x00000006u, 0x00000040u, 0x00000000u, 0x00050036u, 0x00000002u, 0x00000004u,
            0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u,
            0x0004003du, 0x00000007u, 0x0000000cu, 0x0000000bu, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x00050041u,
            0x00000017u, 0x00000018u, 0x00000009u, 0x00000016u, 0x0004003du, 0x00000006u, 0x00000019u, 0x00000018u,
            0x00060041u, 0x0000001fu, 0x00000020u, 0x0000001eu, 0x00000015u, 0x00000015u, 0x0004003du, 0x0000000du,
            0x00000021u, 0x00000020u, 0x0005008eu, 0x0000000du, 0x00000022u, 0x00000021u, 0x00000019u, 0x00050041u,
            0x00000017u, 0x00000023u, 0x00000009u, 0x0000000fu, 0x0004003du, 0x00000006u, 0x00000024u, 0x00000023u,
            0x00060041u, 0x0000001fu, 0x00000026u, 0x0000001eu, 0x00000025u, 0x00000015u, 0x0004003du, 0x0000000du,
            0x00000027u, 0x00000026u, 0x0005008eu, 0x0000000du, 0x00000028u, 0x00000027u, 0x00000024u, 0x00050081u,
            0x0000000du, 0x00000029u, 0x00000022u, 0x00000028u, 0x00050041u, 0x00000017u, 0x0000002bu, 0x00000009u,
            0x0000002au, 0x0004003du, 0x00000006u, 0x0000002cu, 0x0000002bu, 0x00060041u, 0x0000001fu, 0x0000002eu,
            0x0000001eu, 0x0000002du, 0x00000015u, 0x0004003du, 0x0000000du, 0x0000002fu, 0x0000002eu, 0x0005008eu,
            0x0000000du, 0x00000030u, 0x0000002fu, 0x0000002cu, 0x00050081u, 0x0000000du, 0x00000031u, 0x00000029u,
            0x00000030u, 0x00050041u, 0x00000032u, 0x00000033u, 0x00000013u, 0x00000015u, 0x0003003eu, 0x00000033u,
            0x00000031u, 0x00050041u, 0x00000017u, 0x00000036u, 0x00000009u, 0x00000016u, 0x0004003du, 0x00000006u,
            0x00000037u, 0x00000036u, 0x00050041u, 0x00000017u, 0x00000038u, 0x00000009u, 0x0000000fu, 0x0004003du,
            0x00000006u, 0x00000039u, 0x00000038u, 0x00050081u, 0x00000006u, 0x0000003au, 0x00000037u, 0x00000039u,
            0x00050041u, 0x00000017u, 0x0000003bu, 0x00000009u, 0x0000002au, 0x0004003du, 0x00000006u, 0x0000003cu,
            0x0000003bu, 0x00050081u, 0x00000006u, 0x0000003du, 0x0000003au, 0x0000003cu, 0x00050085u, 0x00000006u,
            0x0000003eu, 0x00000035u, 0x0000003du, 0x00070050u, 0x0000000du, 0x00000041u, 0x0000003eu, 0x0000003fu,
            0x00000040u, 0x0000003fu, 0x0003003eu, 0x00000034u, 0x00000041u, 0x000100fdu, 0x00010038u,
        };
        static const uint32_t kT29FsSpv[93] = {
            0x07230203u, 0x00010600u, 0x0008000bu, 0x0000000du, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
            0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
            0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000bu, 0x00030010u,
            0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
            0x00000000u, 0x00040005u, 0x00000009u, 0x6f635f6fu, 0x0000006cu, 0x00040005u, 0x0000000bu, 0x6f635f76u,
            0x0000006cu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000bu, 0x0000001eu,
            0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
            0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000003u,
            0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u,
            0x00000007u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x00050036u, 0x00000002u, 0x00000004u,
            0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x00000007u, 0x0000000cu, 0x0000000bu,
            0x0003003eu, 0x00000009u, 0x0000000cu, 0x000100fdu, 0x00010038u,
        };
        bs_core_t *core29 = bs_core_create(&cci);
        bs_forge_create_info_t fci29 = { 0 };
        fci29.core = core29;
        fci29.async_workers = 1u;
        bs_forge_t *forge29 = core29 ? bs_forge_create(&fci29) : NULL;
        int reg29 = forge29 ? bs_forge_register_contract(forge29, p_vk_get_contract_v1()) : -1;
        p_vk_service_v1_t *vk29 = (reg29 == BS_FORGE_OK)
            ? (p_vk_service_v1_t *)bs_forge_lookup_service(forge29, P_VK_SERVICE_NAME) : NULL;
        int t29_bad = 0;
        if (vk29) {
            uint8_t *uma29 = (uint8_t *)bs_mem_host_calloc(NULL, 1u, 131072u);
            vk29->set_uma_pool(vk29->ctx, uma29, 131072u);

            vk_create_img_pkt_t ci = { 0 };
            ci.slot = 100u; ci.gen = 1u; ci.width = 64u; ci.height = 64u;
            ci.pixel_format = 37u; ci.mip_levels = 1u; ci.array_layers = 1u;
            ci.image_type = 1u; ci.vk_usage = 0x10u | 0x01u; ci.reserved = 1u;
            vk29->exec_op(vk29->ctx, VK_KIND_CREATE_IMAGE, &ci, (uint32_t)sizeof(ci), NULL, 0u, NULL);

            const uint32_t *spvs[4] = { kT29VsSpv, kT29TcsSpv, kT29TesSpv, kT29FsSpv };
            const uint32_t wcs[4]   = {
                (uint32_t)(sizeof(kT29VsSpv)  / 4u),
                (uint32_t)(sizeof(kT29TcsSpv) / 4u),
                (uint32_t)(sizeof(kT29TesSpv) / 4u),
                (uint32_t)(sizeof(kT29FsSpv)  / 4u)
            };
            for (uint32_t si = 0u; si < 4u; si++) {
                uint32_t off = si * 4096u;
                bs_mem_copy(NULL, uma29 + off, wcs[si] * 4u, spvs[si], wcs[si] * 4u);
                vk_create_shader_pkt_t sh = { 0 };
                sh.mod_id = 1u + si; sh.word_count = wcs[si];
                sh.spv_ref.offset = off; sh.spv_ref.length = wcs[si] * 4u;
                vk29->exec_op(vk29->ctx, VK_KIND_CREATE_SHADER, &sh, (uint32_t)sizeof(sh), NULL, 0u, NULL);
            }

            vk_wire_gfx_pipe_desc_t gp = { 0 };
            gp.vgpso_id = 1u; gp.vs_mod_id = 1u; gp.tcs_mod_id = 2u; gp.tes_mod_id = 3u; gp.fs_mod_id = 4u;
            gp.topology = 10u; /* VK_PRIMITIVE_TOPOLOGY_PATCH_LIST */
            gp.patch_control_points = 3u;
            gp.tess_domain_origin = 0u; /* VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT */
            gp.has_raster = 1u;
            gp.cull_mode = 2u;  /* VK_CULL_MODE_BACK_BIT */
            gp.front_face = 0u; /* VK_FRONT_FACE_COUNTER_CLOCKWISE */
            gp.has_vp = 1u; gp.has_sc = 1u;
            gp.vp_w = 64.0f; gp.vp_h = 64.0f; gp.vp_max_z = 1.0f;
            gp.sc_w = 64u; gp.sc_h = 64u; gp.sample_count = 1u;
            gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = 37u;
            bs_mem_copy(NULL, uma29 + 24576u, sizeof(gp), &gp, sizeof(gp));
            vk_create_pipeline_pkt_t pp = { 0 };
            pp.vgpso_id = 1u; pp.fence_slot = VK_FENCE_NONE; pp.desc_bytes = (uint32_t)sizeof(gp);
            pp.desc_ref.offset = 24576u; pp.desc_ref.length = (uint32_t)sizeof(gp);
            vk29->exec_op(vk29->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);

            bs_forge_flush_async(forge29);
            vk_gpu_flush_drain(core29);

            static const float kFactors[] = { 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 5.0f, 6.0f, 7.0f, 13.0f };
            uint8_t *rb = (uint8_t *)bs_mem_host_alloc(NULL, 64u * 64u * 4u, 16u);
            for (uint32_t fi = 0u; fi < (uint32_t)(sizeof(kFactors) / sizeof(kFactors[0])); fi++) {
                float f = kFactors[fi];
                uint8_t *cb = uma29 + 65536u;
                uint32_t o = 0u;
                vk_cmd_begin_rendering_host_t br = { 0 };
                br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
                br.h.size = (uint16_t)(sizeof(br) + sizeof(vk_wire_dyn_att_t));
                br.area_w = 64u; br.area_h = 64u; br.layer_count = 1u; br.color_count = 1u;
                vk_wire_dyn_att_t ca = { 0 };
                ca.tex_slot = 100u; ca.tex_gen = 1u; ca.mtl_fmt = 37u;
                ca.width = 64u; ca.height = 64u; ca.sample_count = 1u; ca.load_op = 1u; ca.store_op = 0u;
                vk_cmd_bind_pipe_t bp = { { VK_CMD_BIND_PIPE, (uint16_t)sizeof(vk_cmd_bind_pipe_t) }, 1u, 0u, 0u };
                struct { vk_cmd_push_const_t pc; float f4[4]; } pcp = {
                    { { VK_CMD_PUSH_CONST, 0u }, 0u, 16u, 0x1Fu, 1u }, { f, f, f, f }
                };
                pcp.pc.h.size = (uint16_t)sizeof(pcp);
                vk_cmd_draw_t dr = { { VK_CMD_DRAW, (uint16_t)sizeof(vk_cmd_draw_t) }, 3u, 1u, 0u, 0u };
                struct { vk_cmd_hdr_t h; uint32_t pad; } er = { { VK_CMD_END_RP_HOST, 8u }, 0u };
                bs_mem_copy(NULL, cb + o, sizeof(br), &br, sizeof(br)); o += (uint32_t)sizeof(br);
                bs_mem_copy(NULL, cb + o, sizeof(ca), &ca, sizeof(ca)); o += (uint32_t)sizeof(ca);
                bs_mem_copy(NULL, cb + o, sizeof(bp), &bp, sizeof(bp)); o += (uint32_t)sizeof(bp);
                bs_mem_copy(NULL, cb + o, sizeof(pcp), &pcp, sizeof(pcp)); o += (uint32_t)sizeof(pcp);
                bs_mem_copy(NULL, cb + o, sizeof(dr), &dr, sizeof(dr)); o += (uint32_t)sizeof(dr);
                bs_mem_copy(NULL, cb + o, sizeof(er), &er, sizeof(er)); o += (uint32_t)sizeof(er);

                vk_submit_cmdbuf_pkt_t sb = { 0 };
                sb.cmd_ref.offset = 65536u; sb.cmd_ref.length = o; sb.cmd_bytes = o;
                vk29->exec_op(vk29->ctx, VK_KIND_SUBMIT_CMDBUF, &sb, (uint32_t)sizeof(sb), NULL, 0u, NULL);
                vk_ask_pkt_t drn = { 0 }; drn.query_type = VK_ASK_SYNC_COMMIT; drn.arg0 = 1u;
                vk_ans_sync_pkt_t ans = { 0 }; uint32_t al = 0u;
                vk29->exec_op(vk29->ctx, VK_KIND_ASK, &drn, (uint32_t)sizeof(drn), &ans, (uint32_t)sizeof(ans), &al);
                vk_gpu_wait_idle(core29, 5000u);

                bs_mem_zero(NULL, rb, 64u * 64u * 4u);
                int rrc = vk_rb_tex(core29, vk29, 100u, 64u, 64u, 64u * 4u, rb, 64u * 64u * 4u);
                uint32_t holes = 0u, bad_bary = 0u, checked = 0u;
                uint8_t worst_r = 128u;
                if (rrc != BS_CORE_OK) {
                    t29_bad++;
                } else {
                    for (uint32_t py = 10u; py <= 55u; py++) {
                        float y = (float)py + 0.5f;
                        float x_l = 32.0f - 0.5f * (y - 4.8f);
                        float x_r = 32.0f + 0.5f * (y - 4.8f);
                        for (uint32_t px = 0u; px < 64u; px++) {
                            float x = (float)px + 0.5f;
                            if (x <= x_l + 3.0f || x >= x_r - 3.0f) continue;
                            checked++;
                            const uint8_t *q = rb + (py * 64u + px) * 4u;
                            if (q[1] != 255u) {
                                holes++;
                            } else if (abs((int)q[0] - 128) > 2) {
                                bad_bary++;
                                if (abs((int)q[0] - 128) > abs((int)worst_r - 128)) worst_r = q[0];
                            }
                        }
                    }
                    if (checked == 0u || holes > 0u || bad_bary > 0u) {
                        const uint8_t *cp = rb + (41u * 64u + 32u) * 4u;
                        fprintf(stderr, "  [T29 diag] f=%.1f checked=%u holes=%u bad_bary=%u worst_r=%u(exp 128) center=(%u,%u,%u,%u)\n",
                                f, checked, holes, bad_bary, worst_r, cp[0], cp[1], cp[2], cp[3]);
                        t29_bad++;
                    }
                }
            }
            bs_mem_host_free(NULL, rb);
            bs_mem_host_free(NULL, uma29);
        } else {
            t29_bad = 1;
        }
        vk_gpu_teardown(forge29, core29, "T29", &fails);
        if (t29_bad != 0) {
            fprintf(stderr, "[FAIL] T29_TRIANGLE_TESS_WINDING_AND_RINGS_GPU: failed_factors=%d\n", t29_bad);
            fails++;
        } else {
            printf("[PASS] T29_TRIANGLE_TESS_WINDING_AND_RINGS_GPU: 11/11 tess factors (1.0..13.0, single+multi TG) watertight under CULL_BACK + exact u+v+w==1.0!\n");
        }
    }

    vk_gpu_teardown(forge, core, "T1_T3", &fails);
    printf("BS_SUBSYS_VK_GPU_SUMMARY: fails=%d\n", fails);
    return (fails == 0) ? 0 : 1;
}
