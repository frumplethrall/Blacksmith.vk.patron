/*
 * Blacksmith/patrons/patron_vk/tests/vk_test_harness.c
 * Shared public-API test environment and bounds-checked command-stream builder
 * for patrons/patron_vk real Metal 4 GPU suites. 100% bs_mem* memory operations.
 */
#include "vk_test_harness.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_forge_frame_contract.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float vk_test_fp16_to_f32(uint16_t h) {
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
    bs_mem_copy(NULL, &f, sizeof(f), &bits, sizeof(bits));
    return f;
}

static void vk_test_track_id(uint32_t *arr, uint32_t *cnt, uint32_t cap, uint32_t id) {
    if (!arr || !cnt || id == 0u) return;
    for (uint32_t i = 0u; i < *cnt; i++) {
        if (arr[i] == id) return;
    }
    if (*cnt < cap) arr[(*cnt)++] = id;
}

static void vk_test_nibbler_cb(void *ctx, const bs_nibbler_event_t *ev) {
    vk_test_env_t *e = (vk_test_env_t *)ctx;
    if (!e || !ev) return;
    if (ev->code == BS_NIB_BUILTIN_TEARDOWN_LEAK) {
        __atomic_fetch_add(&e->nib_teardown_leaks, 1u, __ATOMIC_RELAXED);
        return;
    }
    if (ev->code == BS_CORE_CONTRACT_EMPTY_PASS) {
        __atomic_fetch_add(&e->nib_empty_passes, 1u, __ATOMIC_RELAXED);
        return;
    }
    if (ev->code == BS_CORE_CONTRACT_OUTPUT_NAN) {
        __atomic_fetch_add(&e->nib_output_nan, 1u, __ATOMIC_RELAXED);
        return;
    }
    if (ev->code >= BS_NIB_BUILTIN_RECREATE_LOST && ev->code <= BS_NIB_BUILTIN_RECREATE_TRANSIENT) {
        __atomic_fetch_add(&e->nib_recreate[ev->code - BS_NIB_BUILTIN_RECREATE_LOST], (uint32_t)ev->count,
                           __ATOMIC_RELAXED);
        return;
    }
    if (ev->reason && strcmp(ev->reason, "pso_lru_evict") == 0) {
        __atomic_fetch_add(&e->nib_pso_lru_evicts, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    if (ev->reason && strcmp(ev->reason, "bindless_slice_collision") == 0) {
        __atomic_fetch_add(&e->nib_bindless_collisions, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    if (ev->reason && strcmp(ev->reason, "bindless_flush_dropped") == 0) {
        __atomic_fetch_add(&e->nib_bindless_drops, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    if (ev->reason && strcmp(ev->reason, "recreate_with_views") == 0) {
        __atomic_fetch_add(&e->nib_recreate_with_views, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    if (ev->reason && strcmp(ev->reason, "pass_probe_nan") == 0) {
        __atomic_fetch_add(&e->nib_pass_probe_nan, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    if (ev->reason && strcmp(ev->reason, "unwired_dyn_state") == 0) {
        __atomic_fetch_add(&e->nib_unwired_dyn, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    if (ev->reason && strcmp(ev->reason, "memless_demote_loss") == 0) {
        __atomic_fetch_add(&e->nib_memless_demote_loss, (uint32_t)ev->count, __ATOMIC_RELAXED);
    }
    int is_hard = (ev->code == BS_CORE_CONTRACT_STALE_BUF ||
                   ev->code == BS_CORE_CONTRACT_STALE_TEX ||
                   ev->code == BS_CORE_CONTRACT_STALE_SMP ||
                   ev->code == BS_CORE_CONTRACT_STALE_RES ||
                   ev->code == BS_CORE_CONTRACT_OOB_BINDING ||
                   ev->code == BS_CORE_CONTRACT_ARGBUF_OOB ||
                   ev->code == BS_CORE_CONTRACT_ARGBUF_STALE ||
                   ev->code == BS_CORE_CONTRACT_DROP_NO_PASS ||
                   ev->code == BS_CORE_CONTRACT_DROP_BAD_IB ||
                   ev->code == BS_CORE_CONTRACT_DROP_BAD_IND ||
                   ev->code == BS_CORE_CONTRACT_NO_PSO ||
                   ev->code == BS_CORE_CONTRACT_WRONG_TEX_KIND ||
                   ev->code == BS_CORE_CONTRACT_WRONG_TEX_DTYPE ||
                   ev->code == BS_CORE_CONTRACT_PASS_PSO_MISMATCH ||
                   ev->code == BS_CORE_CONTRACT_MALFORMED_STATE ||
                   ev->code == BS_CORE_CONTRACT_STORAGE_MISUSE ||
                   ev->code == BS_CORE_CONTRACT_GPU_FAULT ||
                   ev->code == BS_CORE_CONTRACT_OUTPUT_INF);
    if (!is_hard && ev->reason) {
        static const char *const kHardReasons[] = {
            "tex_view_missing_pfv", "occ_hw_fallback", "occ_vis_wrap",
            "ind_scratch_overflow", "ind_scratch_wrap", "ind_off_cap",
            "silent_cmd_drop"
        };
        for (size_t i = 0u; i < sizeof(kHardReasons) / sizeof(kHardReasons[0]); i++) {
            if (strcmp(ev->reason, kHardReasons[i]) == 0) {
                is_hard = 1;
                break;
            }
        }
    }
    if (is_hard) {
        uint32_t prev = __atomic_fetch_add(&e->nib_hard_faults, 1u, __ATOMIC_RELAXED);
        if (prev == 0u) {
            snprintf(e->nib_first_reason, sizeof(e->nib_first_reason), "%s", ev->reason ? ev->reason : "?");
            snprintf(e->nib_first_op, sizeof(e->nib_first_op), "%s", ev->op ? ev->op : "?");
        }
    }
}

int vk_test_env_boot(vk_test_env_t *e, uint32_t uma_bytes) {
    bs_mem_zero(NULL, e, sizeof(*e));
    /* Tests always run in strict mode (zero NOOP AIR fallback) unless explicitly overridden. */
    setenv("BS_CORE_STRICT", "1", 0);
    setenv("BLACKSMITH_VK_STRICT", "1", 0);
    bs_nibbler_create_desc_t nd;
    bs_mem_zero(NULL, &nd, sizeof(nd));
    nd.initial_mode = BS_NIBBLER_CAPTURE;
    nd.cb           = vk_test_nibbler_cb;
    nd.cb_ctx       = e;
    e->nib = bs_nibbler_create(&nd);
    if (!e->nib) return 0;

    bs_core_create_info_t cci;
    bs_mem_zero(NULL, &cci, sizeof(cci));
    cci.nibbler      = e->nib;
    cci.nibbler_mode = BS_NIBBLER_CAPTURE;
    e->core = bs_core_create(&cci);
    if (!e->core) return 0;
    e->mem = NULL;

    bs_forge_create_info_t fci;
    bs_mem_zero(NULL, &fci, sizeof(fci));
    fci.core          = e->core;
    fci.async_workers = 2u;
    e->forge = bs_forge_create(&fci);
    if (!e->forge || bs_forge_register_contract(e->forge, p_vk_get_contract_v1()) != BS_FORGE_OK) return 0;
    e->vk = (p_vk_service_v1_t *)bs_forge_lookup_service(e->forge, P_VK_SERVICE_NAME);
    if (!e->vk) return 0;

    uint32_t req = uma_bytes ? uma_bytes : (2u * 1024u * 1024u);
    uint32_t aligned = (req + 16383u) & ~16383u;
    e->uma = (uint8_t *)bs_mem_host_alloc(NULL, (uint64_t)aligned, 16384u);
    if (!e->uma) return 0;
    bs_mem_zero(NULL, e->uma, aligned);
    e->uma_bytes = aligned;
    e->vk->set_uma_pool(e->vk->ctx, e->uma, e->uma_bytes);
    return 1;
}

int vk_test_get_shader_stats(const vk_test_env_t *e, p_vk_shader_stats_t *out) {
    if (!e || !e->vk || !e->vk->get_shader_stats || !out) return 0;
    if (e->vk->flush_compiles) e->vk->flush_compiles(e->vk->ctx);
    e->vk->get_shader_stats(e->vk->ctx, out);
    return 1;
}

static void vk_test_destroy_tracked(vk_test_env_t *e) {
    if (!e || !e->vk || !e->vk->exec_op) return;
    for (uint32_t i = e->tracked_img_cnt; i > 0u; i--) {
        vk_destroy_res_pkt_t dp = { BS_CORE_SLOT_TEXTURE, e->tracked_imgs[i - 1u], 0u, 0u, 0ull };
        e->vk->exec_op(e->vk->ctx, VK_KIND_DESTROY_RES, &dp, (uint32_t)sizeof(dp), NULL, 0u, NULL);
    }
    for (uint32_t i = 0u; i < e->tracked_smp_cnt; i++) {
        vk_destroy_res_pkt_t dp = { BS_CORE_SLOT_SAMPLER, e->tracked_smps[i], 0u, 0u, 0ull };
        e->vk->exec_op(e->vk->ctx, VK_KIND_DESTROY_RES, &dp, (uint32_t)sizeof(dp), NULL, 0u, NULL);
    }
    for (uint32_t i = 0u; i < e->tracked_as_cnt; i++) {
        vk_rt_ctrl_pkt_t rc;
        bs_mem_zero(e->mem, &rc, sizeof(rc));
        rc.op = VK_RT_CTRL_DESTROY_AS; rc.slot = e->tracked_as[i]; rc.gen = 1u;
        e->vk->exec_op(e->vk->ctx, VK_KIND_RT_CTRL, &rc, (uint32_t)sizeof(rc), NULL, 0u, NULL);
    }
    for (uint32_t i = 0u; i < e->tracked_buf_cnt; i++) {
        vk_destroy_res_pkt_t dp = { BS_CORE_SLOT_BUFFER, e->tracked_bufs[i], 0u, 0u, 0ull };
        e->vk->exec_op(e->vk->ctx, VK_KIND_DESTROY_RES, &dp, (uint32_t)sizeof(dp), NULL, 0u, NULL);
    }
    for (uint32_t i = 0u; i < e->tracked_mem_cnt; i++) {
        vk_mem_ctrl_pkt_t mc;
        bs_mem_zero(e->mem, &mc, sizeof(mc));
        mc.op = VK_MEM_CTRL_DESTROY_MEM; mc.mem_id = e->tracked_mems[i]; mc.mem_gen = 0u;
        e->vk->exec_op(e->vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
    }
}

void vk_test_env_destroy(vk_test_env_t *e) {
    int fatal_reject = 0;
    if (e && e->vk && e->vk->flush_compiles) e->vk->flush_compiles(e->vk->ctx);
    if (e && !e->allow_shader_rejects && e->vk && e->vk->get_shader_stats) {
        p_vk_shader_stats_t st;
        e->vk->get_shader_stats(e->vk->ctx, &st);
        if (st.rejected > 0u || st.noop_fallbacks > 0u ||
            st.metal_compile_failed > 0u || st.silent_drops > 0u) {
            fprintf(stderr,
                    "[FATAL SHADER REJECT] rejected=%u noop=%u metal_fail=%u drops=%u "
                    "reason=%s code=%u line=%u detail=\"%s\"\n",
                    st.rejected, st.noop_fallbacks, st.metal_compile_failed, st.silent_drops,
                    st.last_reject_reason[0] ? st.last_reject_reason : "<none>",
                    st.last_reject_code, st.last_reject_line, st.last_reject_detail);
            fatal_reject = 1;
        }
    }
    if (e && e->core) vk_test_wait_idle(e->core, 5000u);
    vk_test_destroy_tracked(e);
    if (e && e->forge) bs_forge_destroy(e->forge);
    if (e && e->core)  bs_core_destroy(e->core);
    if (e && e->uma)   bs_mem_host_free(NULL, e->uma);
    if (e && e->nib)   bs_nibbler_flush(e->nib);
    if (e) {
        uint32_t hf = __atomic_load_n(&e->nib_hard_faults, __ATOMIC_ACQUIRE);
        uint32_t ep = __atomic_load_n(&e->nib_empty_passes, __ATOMIC_ACQUIRE);
        uint32_t tl = __atomic_load_n(&e->nib_teardown_leaks, __ATOMIC_ACQUIRE);
        uint32_t on = __atomic_load_n(&e->nib_output_nan, __ATOMIC_ACQUIRE);
        if ((!e->allow_contract_faults && hf > 0u) ||
            (!e->allow_empty_passes && ep > 0u) ||
            (!e->allow_teardown_leaks && tl > 0u) ||
            (!e->allow_output_nan && on > 0u)) {
            fprintf(stderr,
                    "[FATAL BS_NIBBLER GATE] hard_faults=%u (first=%s@%s) empty_pass=%u teardown_leaks=%u output_nan=%u\n",
                    hf, e->nib_first_reason[0] ? e->nib_first_reason : "<none>",
                    e->nib_first_op[0] ? e->nib_first_op : "<none>", ep, tl, on);
            fatal_reject = 1;
        }
    }
    if (e && e->nib) bs_nibbler_destroy(e->nib);
    if (e) bs_mem_zero(NULL, e, sizeof(*e));
    if (fatal_reject) exit(2);
}

uint32_t vk_test_uma_stage(vk_test_env_t *e, const void *data, uint32_t len) {
    uint32_t aligned = (len + 255u) & ~255u;
    if (e->uma_cursor + aligned > e->uma_bytes) e->uma_cursor = 0u;
    uint32_t off = e->uma_cursor;
    bs_mem_copy(e->mem, e->uma + off, e->uma_bytes - off, data, len);
    e->uma_cursor += aligned;
    return off;
}

void vk_test_track_img(vk_test_env_t *e, uint32_t slot) {
    if (e) vk_test_track_id(e->tracked_imgs, &e->tracked_img_cnt, 512u, slot);
}

void vk_test_track_mem(vk_test_env_t *e, uint32_t mem_id) {
    if (e) vk_test_track_id(e->tracked_mems, &e->tracked_mem_cnt, 128u, mem_id);
}

void vk_test_track_as(vk_test_env_t *e, uint32_t as_id) {
    if (e) vk_test_track_id(e->tracked_as, &e->tracked_as_cnt, 32u, as_id);
}

void vk_test_create_img(vk_test_env_t *e, uint32_t slot, uint32_t w, uint32_t h,
                        uint32_t vk_fmt, uint32_t vk_usage) {
    vk_create_img_pkt_t ip;
    bs_mem_zero(e->mem, &ip, sizeof(ip));
    ip.slot = slot; ip.gen = 1u; ip.width = w; ip.height = h;
    ip.pixel_format = vk_fmt; ip.mip_levels = 1u; ip.array_layers = 1u;
    ip.image_type = 1u; ip.reserved = 1u; ip.vk_usage = vk_usage;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMAGE, &ip, (uint32_t)sizeof(ip), NULL, 0u, NULL);
    vk_test_track_img(e, slot);
}

void vk_test_create_dev_mem(vk_test_env_t *e, uint32_t mem_id, uint64_t bytes) {
    vk_mem_ctrl_pkt_t mc;
    bs_mem_zero(e->mem, &mc, sizeof(mc));
    mc.op = VK_MEM_CTRL_CREATE_DEV; mc.mem_id = mem_id; mc.mem_gen = 1u; mc.byte_size = bytes;
    e->vk->exec_op(e->vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
    vk_test_track_id(e->tracked_mems, &e->tracked_mem_cnt, 128u, mem_id);
}

void vk_test_bind_buf(vk_test_env_t *e, uint32_t mem_id, uint32_t vbuf_id,
                      uint32_t bytes, uint64_t mem_offset) {
    vk_create_buf_pkt_t bp;
    bs_mem_zero(e->mem, &bp, sizeof(bp));
    bp.slot = vbuf_id; bp.gen = 1u; bp.byte_size = bytes; bp.usage = 0xFFu;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_BUFFER, &bp, (uint32_t)sizeof(bp), NULL, 0u, NULL);

    vk_mem_ctrl_pkt_t mc;
    bs_mem_zero(e->mem, &mc, sizeof(mc));
    mc.op = VK_MEM_CTRL_BIND_BUF; mc.mem_id = mem_id; mc.mem_gen = 1u;
    mc.vbuf_id = vbuf_id; mc.vbuf_gen = 1u; mc.mem_offset = mem_offset;
    e->vk->exec_op(e->vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
    vk_test_track_id(e->tracked_bufs, &e->tracked_buf_cnt, 128u, vbuf_id);
}

void vk_test_create_buf(vk_test_env_t *e, uint32_t mem_id, uint32_t vbuf_id, uint32_t bytes) {
    vk_mem_ctrl_pkt_t mc;
    bs_mem_zero(e->mem, &mc, sizeof(mc));
    mc.op = VK_MEM_CTRL_CREATE_SHARED; mc.mem_id = mem_id; mc.mem_gen = 1u; mc.byte_size = bytes;
    e->vk->exec_op(e->vk->ctx, VK_KIND_MEM_CTRL, &mc, (uint32_t)sizeof(mc), NULL, 0u, NULL);
    vk_test_track_id(e->tracked_mems, &e->tracked_mem_cnt, 128u, mem_id);
    vk_test_bind_buf(e, mem_id, vbuf_id, bytes, 0ull);
}

void vk_test_create_sampler(vk_test_env_t *e, uint32_t slot) {
    vk_create_sampler_pkt_t sp;
    bs_mem_zero(e->mem, &sp, sizeof(sp));
    sp.slot = slot; sp.gen = 1u; sp.has_ci = 1u;
    sp.addr_u = 2u; sp.addr_v = 2u; sp.addr_w = 2u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SAMPLER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);
    vk_test_track_id(e->tracked_smps, &e->tracked_smp_cnt, 64u, slot);
}

void vk_test_upload_shader(vk_test_env_t *e, uint32_t mod_id,
                           const uint32_t *words, uint32_t nwords) {
    uint32_t bytes = nwords * 4u;
    uint32_t off = vk_test_uma_stage(e, words, bytes);
    vk_create_shader_pkt_t sp;
    bs_mem_zero(e->mem, &sp, sizeof(sp));
    sp.mod_id = mod_id; sp.word_count = nwords;
    sp.spv_ref.offset = off; sp.spv_ref.length = bytes;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_SHADER, &sp, (uint32_t)sizeof(sp), NULL, 0u, NULL);
}

void vk_test_create_dsl_pl_1b(vk_test_env_t *e, uint32_t id, uint32_t desc_type,
                              uint32_t count, uint32_t stage_flags) {
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[1]; } dsl;
    bs_mem_zero(e->mem, &dsl, sizeof(dsl));
    dsl.h.dsl_id = id; dsl.h.decl_count = 1u;
    dsl.d[0].binding = 0u; dsl.d[0].desc_type = desc_type;
    dsl.d[0].count = count; dsl.d[0].stage_flags = stage_flags;
    uint32_t doff = vk_test_uma_stage(e, &dsl, (uint32_t)sizeof(dsl));
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = id;
    dc.data_ref.offset = doff; dc.data_ref.length = (uint32_t)sizeof(dsl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl;
    bs_mem_zero(e->mem, &pl, sizeof(pl));
    pl.pl_id = id; pl.set_count = 1u; pl.dsl_ids[0] = id;
    uint32_t poff = vk_test_uma_stage(e, &pl, (uint32_t)sizeof(pl));
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = id;
    dc.data_ref.offset = poff; dc.data_ref.length = (uint32_t)sizeof(pl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
}

void vk_test_alloc_ds(vk_test_env_t *e, uint32_t ds_id, uint32_t dsl_id) {
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_ALLOC_DS; dc.aux = 1u; dc.id0 = ds_id; dc.id1 = dsl_id;
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
}

static void vk_test_send_ds_write(vk_test_env_t *e, const vk_ds_write_ent_t *wr) {
    uint32_t woff = vk_test_uma_stage(e, wr, (uint32_t)sizeof(*wr));
    vk_ds_update_pkt_t du;
    bs_mem_zero(e->mem, &du, sizeof(du));
    du.entry_count = 1u; du.total_bytes = (uint32_t)sizeof(*wr);
    du.data_ref.offset = woff; du.data_ref.length = (uint32_t)sizeof(*wr);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_UPDATE, &du, (uint32_t)sizeof(du), NULL, 0u, NULL);
}

void vk_test_write_ds_buf(vk_test_env_t *e, uint32_t ds_id, uint32_t binding,
                          uint32_t desc_type, uint32_t buf_slot, uint32_t range) {
    vk_ds_write_ent_t wr;
    bs_mem_zero(e->mem, &wr, sizeof(wr));
    wr.ds_id = ds_id; wr.binding = binding; wr.desc_type = desc_type;
    wr.slot = buf_slot; wr.gen = 1u; wr.buf_range = range; wr.buf_total_size = range;
    vk_test_send_ds_write(e, &wr);
}

void vk_test_write_ds_img(vk_test_env_t *e, uint32_t ds_id, uint32_t binding,
                          uint32_t array_elem, uint32_t desc_type,
                          uint32_t tex_slot, uint32_t smp_slot) {
    vk_ds_write_ent_t wr;
    bs_mem_zero(e->mem, &wr, sizeof(wr));
    wr.ds_id = ds_id; wr.binding = binding; wr.array_elem = array_elem;
    wr.desc_type = desc_type; wr.slot = tex_slot; wr.gen = 1u;
    if (smp_slot != 0u) { wr.smp_slot = smp_slot; wr.smp_gen = 1u; wr.flags = 1u; }
    vk_test_send_ds_write(e, &wr);
}

void vk_test_create_gfx_pso_desc(vk_test_env_t *e, const vk_wire_gfx_pipe_desc_t *desc) {
    uint32_t off = vk_test_uma_stage(e, desc, (uint32_t)sizeof(*desc));
    vk_create_pipeline_pkt_t pp;
    bs_mem_zero(e->mem, &pp, sizeof(pp));
    pp.vgpso_id = desc->vgpso_id; pp.fence_slot = VK_FENCE_NONE;
    pp.desc_bytes = (uint32_t)sizeof(*desc);
    pp.desc_ref.offset = off; pp.desc_ref.length = (uint32_t)sizeof(*desc);
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_PIPELINE, &pp, (uint32_t)sizeof(pp), NULL, 0u, NULL);
}

void vk_test_create_gfx_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                            uint32_t vs_mod, uint32_t fs_mod,
                            uint32_t vk_fmt, uint32_t w, uint32_t h) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.pl_id = pl_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = vk_fmt;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    vk_test_create_gfx_pso_desc(e, &gp);
}

void vk_test_create_compute_pso(vk_test_env_t *e, uint32_t pso_id,
                                uint32_t pl_id, uint32_t cs_mod) {
    vk_create_compute_pipe_pkt_t cp;
    bs_mem_zero(e->mem, &cp, sizeof(cp));
    cp.pso_slot = pso_id; cp.pso_gen = 1u; cp.cs_mod_id = cs_mod;
    cp.pl_id = pl_id; cp.fence_slot = VK_FENCE_NONE;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_COMPUTE_PIPE, &cp, (uint32_t)sizeof(cp), NULL, 0u, NULL);
}

void vk_test_wait_idle(bs_core_t *core, uint32_t timeout_ms) {
    if (!core) return;
    struct bs_core_sync *sync = bs_core_get_sync_lane(core);
    bs_forge_sync_contract_v1_t svt;
    if (sync && bs_forge_sync_resolve_v1(&svt) == 0 && svt.wait_idle) {
        (void)svt.wait_idle(sync, timeout_ms);
    }
}

void vk_test_flush_pipelines(vk_test_env_t *e) {
    bs_forge_flush_async(e->forge);
    e->vk->flush_compiles(e->vk->ctx);
    struct bs_core_shader *sh = bs_core_get_shader_lane(e->core);
    bs_forge_shader_contract_v1_t shvt;
    if (sh && bs_forge_shader_resolve_v1(&shvt) == 0 && shvt.drain_compiled) {
        (void)shvt.drain_compiled(sh);
    }
}

void vk_test_commit_present(vk_test_env_t *e) {
    vk_present_pkt_t pr;
    bs_mem_zero(e->mem, &pr, sizeof(pr));
    pr.frame_n = (uint32_t)(++e->frame_n);
    pr.flags   = 1u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_PRESENT, &pr, (uint32_t)sizeof(pr), NULL, 0u, NULL);
    vk_test_wait_idle(e->core, 10000u);
}

void vk_test_commit_sync(vk_test_env_t *e, uint32_t wait_idle) {
    vk_ask_pkt_t ask;
    vk_ans_sync_pkt_t ans;
    uint32_t alen = 0u;
    bs_mem_zero(e->mem, &ask, sizeof(ask));
    bs_mem_zero(e->mem, &ans, sizeof(ans));
    ask.query_type = VK_ASK_SYNC_COMMIT;
    ask.arg0       = 0u;
    ask.arg1       = wait_idle;
    e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &alen);
    if (wait_idle) vk_test_wait_idle(e->core, 10000u);
}

uint32_t vk_test_resolved_slot(const vk_test_env_t *e, uint32_t vtex) {
    uint32_t ps = 0u, pg = 0u;
    e->vk->resolve_tex_slot(e->vk->ctx, vtex, &ps, &pg);
    return ps;
}

int vk_test_read_pixel(const vk_test_env_t *e, uint32_t vtex,
                       uint32_t w, uint32_t h, uint32_t x, uint32_t y,
                       uint8_t out_px[4]) {
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    uint32_t total = w * h * 4u;
    uint8_t *rb = (uint8_t *)bs_mem_host_calloc(e->mem, 1u, total);
    if (!rb) return 0;
    int ok = (fvt.readback_texture(bs_core_get_cmd_lane(e->core), tid, 0u, vtex, 0u, w, h, w * 4u, rb, total) == BS_CORE_OK);
    if (ok && x < w && y < h) bs_mem_copy(e->mem, out_px, 4u, rb + (y * w + x) * 4u, 4u);
    bs_mem_host_free(e->mem, rb);
    return ok;
}

int vk_test_read_pixel_f16(const vk_test_env_t *e, uint32_t vtex,
                           uint32_t w, uint32_t h, uint32_t x, uint32_t y,
                           float out_rgba[4]) {
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    uint32_t total = w * h * 8u;
    uint16_t *rb = (uint16_t *)bs_mem_host_calloc(e->mem, 1u, total);
    if (!rb) return 0;
    int ok = (fvt.readback_texture(bs_core_get_cmd_lane(e->core), tid, 0u, vtex, 0u, w, h, w * 8u, rb, total) == BS_CORE_OK);
    if (ok && x < w && y < h) {
        const uint16_t *p = rb + (y * w + x) * 4u;
        for (uint32_t c = 0u; c < 4u; c++) out_rgba[c] = vk_test_fp16_to_f32(p[c]);
    }
    bs_mem_host_free(e->mem, rb);
    return ok;
}

/* ============================================================================
 * Bounds-Checked Command-Stream Builder (100% bs_mem_copy / bs_mem_zero)
 * ============================================================================ */

void vk_cb_init(vk_cb_t *cb, bs_mem_t *mem, uint8_t *buf, uint32_t cap) {
    cb->mem = mem; cb->buf = buf; cb->cap = cap; cb->len = 0u; cb->overflow = 0;
}

void vk_cb_emit(vk_cb_t *cb, const void *pkt, uint32_t bytes) {
    if (!cb || !pkt || bytes == 0u || cb->overflow || bytes > cb->cap - cb->len) {
        if (cb) cb->overflow = 1;
        return;
    }
    bs_mem_copy(cb->mem, cb->buf + cb->len, cb->cap - cb->len, pkt, bytes);
    cb->len += bytes;
}

vk_wire_dyn_att_t vk_test_dyn_att(uint32_t tex_slot, uint32_t vk_fmt,
                                  uint32_t w, uint32_t h, uint32_t load_op, uint32_t store_op) {
    vk_wire_dyn_att_t a;
    bs_mem_zero(NULL, &a, sizeof(a));
    a.tex_slot = tex_slot; a.tex_gen = 1u; a.mtl_fmt = vk_fmt;
    a.width = (uint16_t)w; a.height = (uint16_t)h; a.sample_count = 1u;
    a.load_op = load_op; a.store_op = store_op;
    return a;
}

void vk_cb_begin_dyn(vk_cb_t *cb, uint32_t w, uint32_t h,
                     uint8_t color_cnt, uint8_t has_depth, uint8_t has_stencil,
                     const vk_wire_dyn_att_t *atts) {
    uint32_t n = (uint32_t)color_cnt + (uint32_t)has_depth + (uint32_t)has_stencil;
    vk_cmd_begin_rendering_host_t br;
    bs_mem_zero(cb->mem, &br, sizeof(br));
    br.h.op = VK_CMD_BEGIN_RENDERING_HOST;
    br.h.size = (uint16_t)(sizeof(br) + n * sizeof(vk_wire_dyn_att_t));
    br.area_w = w; br.area_h = h; br.layer_count = 1u;
    br.color_count = color_cnt; br.has_depth = has_depth; br.has_stencil = has_stencil;
    vk_cb_emit(cb, &br, (uint32_t)sizeof(br));
    if (n > 0u && atts) vk_cb_emit(cb, atts, n * (uint32_t)sizeof(vk_wire_dyn_att_t));
}

void vk_cb_begin_dyn_clear(vk_cb_t *cb, uint32_t tex_slot, uint32_t vk_fmt,
                           uint32_t w, uint32_t h, const float rgba[4]) {
    vk_wire_dyn_att_t att = vk_test_dyn_att(tex_slot, vk_fmt, w, h, 1u, 0u);
    if (rgba) bs_mem_copy(cb->mem, att.clear_u, sizeof(att.clear_u), rgba, 16u);
    vk_cb_begin_dyn(cb, w, h, 1u, 0u, 0u, &att);
}

void vk_cb_begin_dyn_load(vk_cb_t *cb, uint32_t tex_slot, uint32_t vk_fmt,
                          uint32_t w, uint32_t h) {
    vk_wire_dyn_att_t att = vk_test_dyn_att(tex_slot, vk_fmt, w, h, 0u, 0u);
    vk_cb_begin_dyn(cb, w, h, 1u, 0u, 0u, &att);
}

void vk_cb_end_rp(vk_cb_t *cb) {
    vk_cmd_hdr_t er = { VK_CMD_END_RP_HOST, (uint16_t)sizeof(er) };
    vk_cb_emit(cb, &er, (uint32_t)sizeof(er));
}

void vk_cb_bind_pipe(vk_cb_t *cb, uint32_t pso_id, uint32_t is_compute) {
    vk_cmd_bind_pipe_t bp;
    bs_mem_zero(cb->mem, &bp, sizeof(bp));
    bp.h.op = VK_CMD_BIND_PIPE; bp.h.size = (uint16_t)sizeof(bp);
    bp.pso_slot = pso_id; bp.is_compute = is_compute; bp.bind_point = is_compute ? 1u : 0u;
    vk_cb_emit(cb, &bp, (uint32_t)sizeof(bp));
}

void vk_cb_set_vp(vk_cb_t *cb, float x, float y, float w, float h,
                  uint32_t sc_w, uint32_t sc_h) {
    vk_cmd_viewport_t vp;
    bs_mem_zero(cb->mem, &vp, sizeof(vp));
    vp.h.op = VK_CMD_SET_VIEWPORT; vp.h.size = (uint16_t)sizeof(vp);
    vp.x = x; vp.y = y; vp.w = w; vp.h_vp = h; vp.max_z = 1.0f;
    vp.sc_w = sc_w; vp.sc_h = sc_h; vp.vp_count = 1u;
    vk_cb_emit(cb, &vp, (uint32_t)sizeof(vp));
}

void vk_cb_set_sc(vk_cb_t *cb, int32_t x, int32_t y, uint32_t w, uint32_t h) {
    vk_cmd_scissor_t sc;
    bs_mem_zero(cb->mem, &sc, sizeof(sc));
    sc.h.op = VK_CMD_SET_SCISSOR; sc.h.size = (uint16_t)sizeof(sc);
    sc.x = x; sc.y = y; sc.w = w; sc.h_sc = h; sc.sc_count = 1u;
    vk_cb_emit(cb, &sc, (uint32_t)sizeof(sc));
}

void vk_cb_set_vp_sc(vk_cb_t *cb, uint32_t w, uint32_t h) {
    vk_cb_set_vp(cb, 0.0f, 0.0f, (float)w, (float)h, w, h);
    vk_cb_set_sc(cb, 0, 0, w, h);
}

void vk_cb_bind_ds(vk_cb_t *cb, uint32_t set_idx, uint32_t ds_id,
                   uint32_t pl_id, uint32_t is_compute) {
    vk_cmd_bind_ds_host_t bds;
    bs_mem_zero(cb->mem, &bds, sizeof(bds));
    bds.h.op = VK_CMD_BIND_DS_HOST; bds.h.size = (uint16_t)sizeof(bds);
    bds.set_idx = (uint16_t)set_idx;
    bds.flags = is_compute ? (uint16_t)(1u << 8) : 0u;
    bds.ds_id = ds_id; bds.pl_id = pl_id;
    vk_cb_emit(cb, &bds, (uint32_t)sizeof(bds));
}

void vk_cb_draw(vk_cb_t *cb, uint32_t vtx_cnt, uint32_t inst_cnt) {
    vk_cmd_draw_t dr;
    bs_mem_zero(cb->mem, &dr, sizeof(dr));
    dr.h.op = VK_CMD_DRAW; dr.h.size = (uint16_t)sizeof(dr);
    dr.vertex_count = vtx_cnt; dr.instance_count = inst_cnt;
    vk_cb_emit(cb, &dr, (uint32_t)sizeof(dr));
}

void vk_cb_dispatch(vk_cb_t *cb, uint32_t gx, uint32_t gy, uint32_t gz) {
    vk_cmd_dispatch_t dp;
    bs_mem_zero(cb->mem, &dp, sizeof(dp));
    dp.h.op = VK_CMD_DISPATCH; dp.h.size = (uint16_t)sizeof(dp);
    dp.gx = gx; dp.gy = gy; dp.gz = gz;
    vk_cb_emit(cb, &dp, (uint32_t)sizeof(dp));
}

void vk_cb_barrier(vk_cb_t *cb, uint32_t flags,
                   uint64_t src_stage, uint64_t dst_stage,
                   uint64_t src_acc, uint64_t dst_acc,
                   uint16_t mem_cnt, const uint32_t *img_slots, uint16_t img_cnt) {
    uint32_t inline_cnt = (img_cnt > VK_WIRE_BARRIER_MAX_IMGS) ? VK_WIRE_BARRIER_MAX_IMGS : img_cnt;
    uint32_t pad_cnt = (inline_cnt + 1u) & ~1u;
    vk_cmd_barrier_t b;
    bs_mem_zero(cb->mem, &b, sizeof(b));
    b.h.op = VK_CMD_BARRIER;
    b.h.size = (uint16_t)(sizeof(b) + pad_cnt * sizeof(uint32_t));
    b.flags = flags; b.src_stage_mask = src_stage; b.dst_stage_mask = dst_stage;
    b.src_access_mask = src_acc; b.dst_access_mask = dst_acc;
    b.mem_cnt = mem_cnt; b.img_cnt = img_cnt;
    vk_cb_emit(cb, &b, (uint32_t)sizeof(b));
    if (pad_cnt > 0u) {
        uint32_t slots[VK_WIRE_BARRIER_MAX_IMGS];
        bs_mem_zero(cb->mem, slots, sizeof(slots));
        if (img_slots && inline_cnt > 0u) {
            bs_mem_copy(cb->mem, slots, sizeof(slots), img_slots, inline_cnt * sizeof(uint32_t));
        }
        vk_cb_emit(cb, slots, pad_cnt * (uint32_t)sizeof(uint32_t));
    }
}

void vk_cb_copy_buf(vk_cb_t *cb, uint32_t src_slot, uint32_t dst_slot,
                    uint32_t src_off, uint32_t dst_off, uint32_t bytes) {
    vk_cmd_copy_buf_t c;
    bs_mem_zero(cb->mem, &c, sizeof(c));
    c.h.op = VK_CMD_COPY_BUF; c.h.size = (uint16_t)sizeof(c);
    c.src_slot = src_slot; c.src_gen = 1u; c.dst_slot = dst_slot; c.dst_gen = 1u;
    c.src_offset = src_off; c.dst_offset = dst_off; c.byte_size = bytes;
    vk_cb_emit(cb, &c, (uint32_t)sizeof(c));
}

void vk_cb_copy_img(vk_cb_t *cb, uint32_t src_slot, uint32_t dst_slot,
                    uint32_t w, uint32_t h) {
    vk_cmd_copy_img_t c;
    bs_mem_zero(cb->mem, &c, sizeof(c));
    c.h.op = VK_CMD_COPY_IMG; c.h.size = (uint16_t)sizeof(c);
    c.src_slot = src_slot; c.src_gen = 1u; c.dst_slot = dst_slot; c.dst_gen = 1u;
    c.src_layer_count = 1u; c.dst_layer_count = 1u;
    c.ext_w = w; c.ext_h = h; c.ext_d = 1u;
    vk_cb_emit(cb, &c, (uint32_t)sizeof(c));
}

void vk_cb_fill_buf(vk_cb_t *cb, uint32_t dst_slot, uint64_t bytes, uint32_t pattern) {
    vk_cmd_fill_buf_t f;
    bs_mem_zero(cb->mem, &f, sizeof(f));
    f.h.op = VK_CMD_FILL_BUF; f.h.size = (uint16_t)sizeof(f);
    f.dst_slot = dst_slot; f.dst_gen = 1u; f.byte_size = bytes; f.fill_u32 = pattern;
    vk_cb_emit(cb, &f, (uint32_t)sizeof(f));
}

void vk_cb_update_buf(vk_cb_t *cb, uint32_t dst_slot, uint32_t uma_off, uint32_t bytes) {
    vk_cmd_update_buf_t u;
    bs_mem_zero(cb->mem, &u, sizeof(u));
    u.h.op = VK_CMD_UPDATE_BUF; u.h.size = (uint16_t)sizeof(u);
    u.dst_slot = dst_slot; u.dst_gen = 1u; u.byte_size = bytes;
    u.data_ref.offset = uma_off; u.data_ref.length = bytes;
    vk_cb_emit(cb, &u, (uint32_t)sizeof(u));
}

void vk_cb_copy_buf_to_img(vk_cb_t *cb, uint32_t src_buf, uint32_t dst_img,
                           uint32_t w, uint32_t h) {
    vk_cmd_copy_buf_to_img_t b2i;
    bs_mem_zero(cb->mem, &b2i, sizeof(b2i));
    b2i.h.op = VK_CMD_COPY_BUF_TO_IMG; b2i.h.size = (uint16_t)sizeof(b2i);
    b2i.src_slot = src_buf; b2i.src_gen = 1u; b2i.dst_slot = dst_img; b2i.dst_gen = 1u;
    b2i.aspect_mask = 1u; b2i.layer_count = 1u; b2i.ext_w = w; b2i.ext_h = h; b2i.ext_d = 1u;
    vk_cb_emit(cb, &b2i, (uint32_t)sizeof(b2i));
}

void vk_cb_clear_img(vk_cb_t *cb, uint32_t img_slot, uint32_t vk_fmt,
                     uint32_t w, uint32_t h, const float rgba[4]) {
    vk_cmd_clear_img_t ci;
    bs_mem_zero(cb->mem, &ci, sizeof(ci));
    ci.h.op = VK_CMD_CLEAR_IMG; ci.h.size = (uint16_t)sizeof(ci);
    ci.img_slot = img_slot; ci.img_gen = 1u; ci.aspect_mask = 1u;
    ci.width = w; ci.height = h; ci.color_fmt = vk_fmt; ci.mip_count = 1u; ci.layer_count = 1u;
    if (rgba) bs_mem_copy(cb->mem, ci.rgba, sizeof(ci.rgba), rgba, 16u);
    vk_cb_emit(cb, &ci, (uint32_t)sizeof(ci));
}

void vk_cb_draw_quad_pass(vk_cb_t *cb, uint32_t dst_tex, uint32_t vk_fmt,
                          uint32_t w, uint32_t h, uint32_t pso_id,
                          uint32_t ds_id, uint32_t pl_id) {
    vk_cb_begin_dyn_clear(cb, dst_tex, vk_fmt, w, h, NULL);
    vk_cb_bind_pipe(cb, pso_id, 0u);
    vk_cb_set_vp_sc(cb, w, h);
    if (ds_id != 0u) vk_cb_bind_ds(cb, 0u, ds_id, pl_id, 0u);
    vk_cb_draw(cb, 3u, 1u);
    vk_cb_end_rp(cb);
}

int vk_test_nib_read_str(const bs_nibbler_archive_t *ar, const char *entry,
                         char *buf, size_t cap) {
    if (buf && cap > 0u) bs_mem_zero(NULL, buf, cap);
    if (!ar || !entry || !buf || cap < 2u) return 0;
    void *data = NULL;
    size_t len = 0u;
    if (bs_nibbler_archive_extract(ar, entry, NULL, &data, &len) != 0 || !data || len == 0u) {
        bs_mem_host_free(NULL, data);
        return 0;
    }
    size_t cp = (len < cap - 1u) ? len : (cap - 1u);
    (void)bs_mem_copy(NULL, buf, cap, data, cp);
    buf[cp] = '\0';
    bs_mem_host_free(NULL, data);
    return 1;
}

int vk_test_nib_check_spv_magic(const bs_nibbler_archive_t *ar, const char *entry) {
    void *data = NULL;
    size_t len = 0u;
    if (!ar || bs_nibbler_archive_extract(ar, entry, NULL, &data, &len) != 0 || !data) {
        bs_mem_host_free(NULL, data);
        return 0;
    }
    uint32_t magic = 0u;
    if (len >= sizeof(magic)) (void)bs_mem_copy(NULL, &magic, sizeof(magic), data, sizeof(magic));
    bs_mem_host_free(NULL, data);
    return (len >= sizeof(magic) && magic == 0x07230203u) ? 1 : 0;
}

int vk_test_nib_read_u32s(const bs_nibbler_archive_t *ar, const char *entry,
                          uint32_t *out, uint32_t cnt) {
    void *data = NULL;
    size_t len = 0u;
    size_t need = (size_t)cnt * sizeof(uint32_t);
    if (!ar || bs_nibbler_archive_extract(ar, entry, NULL, &data, &len) != 0 || !data || len < need) {
        bs_mem_host_free(NULL, data);
        return 0;
    }
    (void)bs_mem_copy(NULL, out, need, data, need);
    bs_mem_host_free(NULL, data);
    return 1;
}
