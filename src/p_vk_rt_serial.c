/*
 * Blacksmith/patrons/patron_vk/src/p_vk_rt_serial.c
 * Layer-2a sibling helper: Pure-C23 Vulkan RT acceleration-structure
 * serialization/deserialization, TLAS instance capture, and metadata sizing.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_rt_serial.h"

#include "bs_abi_vk_wire.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_resource_contract.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_pass_hazards.h"

#include <stddef.h>

struct p_vk_rt_serial {
    bs_mem_t *mem;
    bs_as_id *snaps;
    uint32_t  snap_cnt;
    uint32_t  snap_cap;
};

static uint64_t rts_align256(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

static void rts_as_barrier(const p_vk_rt_serial_ctx_t *ctx, struct bs_core_cmd_enc *enc, uint32_t dst_stages) {
    if (ctx && ctx->rg && ctx->frame && ctx->frame->emit_stage_barrier) {
        ctx->frame->emit_stage_barrier(ctx->rg, enc, BS_CORE_STAGE_ACCEL_STRUCT_BIT, dst_stages);
    }
}

p_vk_rt_serial_t *p_vk_rt_serial_create(bs_mem_t *mem) {
    p_vk_rt_serial_t *ser = (p_vk_rt_serial_t *)bs_mem_host_calloc(mem, 1u, sizeof(*ser));
    if (ser) ser->mem = mem;
    return ser;
}

void p_vk_rt_serial_destroy(p_vk_rt_serial_t *ser, const bs_forge_resource_service_v1_t *res_svc) {
    if (!ser) return;
    if (ser->snaps) {
        if (res_svc && res_svc->vt && res_svc->vt->destroy_as) {
            for (uint32_t i = 0u; i < ser->snap_cnt; i++) {
                if (BS_AS_ID_IS_VALID(ser->snaps[i])) {
                    res_svc->vt->destroy_as(res_svc->res, ser->snaps[i], 0ull);
                }
            }
        }
        bs_mem_host_free(ser->mem, ser->snaps);
    }
    bs_mem_host_free(ser->mem, ser);
}

static uint32_t rts_snap_store(p_vk_rt_serial_t *ser, bs_as_id snap_as) {
    if (!ser || !BS_AS_ID_IS_VALID(snap_as) || ser->snap_cnt >= 65536u) return 0u;
    if (ser->snap_cnt >= ser->snap_cap) {
        uint32_t ncap = ser->snap_cap ? (ser->snap_cap * 2u) : 64u;
        if (ncap > 65536u) ncap = 65536u;
        bs_as_id *narr = (bs_as_id *)bs_mem_host_realloc(ser->mem, ser->snaps,
                                                         (uint64_t)ncap * sizeof(bs_as_id), 16u);
        if (!narr) return 0u;
        ser->snaps    = narr;
        ser->snap_cap = ncap;
    }
    ser->snaps[ser->snap_cnt++] = snap_as;
    return ser->snap_cnt; /* 1-based snap_id */
}

int p_vk_rt_serial_decode_bda(p_vk_kit_buffer_t *mm, uint64_t addr, bs_buf_id *out_buf,
                              uint32_t *out_vslot, uint64_t *out_off) {
    if (!mm || addr < BS_BDA_VA_BASE) return 0;
    uint64_t rel  = addr - BS_BDA_VA_BASE;
    uint64_t slot = rel >> BS_BDA_SLOT_SHIFT;
    if (slot == 0ull || slot >= (uint64_t)BS_BDA_MAX_SLOTS) return 0;
    uint32_t boff = 0u;
    bs_buf_id bid = p_vk_kit_buffer_resolve_buf(mm, (uint32_t)slot, 1u, &boff);
    if (!BS_BUF_ID_IS_VALID(bid)) return 0;
    *out_buf = bid;
    if (out_vslot) *out_vslot = (uint32_t)slot;
    *out_off = (rel & BS_BDA_OFF_MASK) + (uint64_t)boff;
    return 1;
}

uint64_t p_vk_rt_serial_deserial_size(const p_vk_rt_serial_ctx_t *ctx, const vk_rt_as_meta_t *meta) {
    uint64_t sz = (meta && meta->as_byte_size) ? meta->as_byte_size : 4096ull;
    if (meta && meta->is_tlas && ctx && ctx->res_svc && ctx->res_svc->vt && ctx->res_svc->vt->rt_get_sizes) {
        bs_core_rt_build_ids_t bd;
        (void)bs_mem_zero(ctx->mem, &bd, sizeof(bd));
        bd.is_tlas     = 1u;
        bd.usage_flags = meta->usage_flags;
        bd.inst_count  = meta->inst_count;
        bs_core_rt_as_sizes_t qsz;
        (void)bs_mem_zero(ctx->mem, &qsz, sizeof(qsz));
        if (ctx->res_svc->vt->rt_get_sizes(ctx->res_svc->res, &bd, &qsz) == BS_CORE_OK) {
            uint64_t bsz = rts_align256(qsz.as_bytes);
            if (bsz > sz) sz = bsz;
        }
    }
    return sz;
}

uint64_t p_vk_rt_serial_serial_size(const p_vk_rt_serial_ctx_t *ctx, const vk_rt_as_meta_t *meta) {
    uint64_t hc   = (meta && meta->is_tlas) ? (uint64_t)meta->inst_count : 0ull;
    uint64_t blob = (uint64_t)sizeof(vk_rt_serial_hdr_t) + hc * sizeof(uint64_t) +
                    (uint64_t)sizeof(vk_rt_serial_payload_t) +
                    ((meta && meta->is_tlas) ? (hc * 64ull) : 0ull);
    uint64_t sz   = rts_align256(blob);
    uint64_t dsz  = meta ? p_vk_rt_serial_deserial_size(ctx, meta) : 0ull;
    if (dsz > sz) sz = dsz;
    return sz ? sz : 256ull;
}

void p_vk_rt_serial_capture_tlas(const p_vk_rt_serial_ctx_t *ctx, uint32_t dst_slot,
                                 const bs_core_rt_build_desc_t *in_bd,
                                 const bs_core_rt_build_ids_t *ids_bd) {
    if (!ctx || !ctx->as_meta || dst_slot == 0u || dst_slot >= ctx->as_meta_slots || !in_bd || !ids_bd) return;
    vk_rt_as_meta_t *dm = &ctx->as_meta[dst_slot];
    uint8_t *copy = NULL;
    uint32_t icnt = in_bd->is_tlas ? in_bd->inst_count : 0u;
    if (in_bd->is_tlas && icnt > 0u && (in_bd->reserved & VK_RT_BUILD_FLAG_VK_INSTANCES) != 0u &&
        BS_BUF_ID_IS_VALID(ids_bd->inst_buf_id) && ctx->mm) {
        uint64_t bytes = (uint64_t)icnt * 64ull;
        uint64_t sb    = 0ull;
        const uint8_t *src = (const uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(ctx->mm, ids_bd->inst_buf_id, &sb);
        copy = (uint8_t *)bs_mem_host_calloc(ctx->mem, icnt, 64u);
        if (copy && src) {
            if ((in_bd->reserved & VK_RT_BUILD_FLAG_PTR_ARRAY) == 0u) {
                if ((uint64_t)ids_bd->inst_buf_offset <= sb && bytes <= sb - (uint64_t)ids_bd->inst_buf_offset) {
                    (void)bs_mem_copy(ctx->mem, copy, bytes, src + ids_bd->inst_buf_offset, bytes);
                }
            } else {
                for (uint32_t i = 0u; i < icnt; i++) {
                    uint64_t poff = (uint64_t)ids_bd->inst_buf_offset + (uint64_t)i * 8ull;
                    if (poff + 8ull > sb) break;
                    uint64_t va = 0ull;
                    (void)bs_mem_copy(NULL, &va, 8u, src + poff, 8u);
                    bs_buf_id ebid = { 0ull };
                    uint64_t  eoff = 0ull, esz = 0ull;
                    if (p_vk_rt_serial_decode_bda(ctx->mm, va, &ebid, NULL, &eoff)) {
                        const uint8_t *ec = (const uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(ctx->mm, ebid, &esz);
                        if (ec && eoff <= esz && 64ull <= esz - eoff) {
                            (void)bs_mem_copy(NULL, copy + (uint64_t)i * 64ull, 64u, ec + eoff, 64u);
                        }
                    }
                }
            }
        }
    }
    bs_mem_host_free(ctx->mem, dm->tlas_insts);
    dm->tlas_insts  = copy;
    dm->is_tlas     = in_bd->is_tlas ? 1u : 0u;
    dm->usage_flags = in_bd->usage_flags;
    dm->inst_count  = (in_bd->is_tlas && (icnt == 0u || copy != NULL)) ? icnt : 0u;
}

void p_vk_rt_serial_meta_propagate(const p_vk_rt_serial_ctx_t *ctx, uint32_t src_slot, uint32_t dst_slot) {
    if (!ctx || !ctx->as_meta || src_slot == 0u || src_slot >= ctx->as_meta_slots ||
        dst_slot == 0u || dst_slot >= ctx->as_meta_slots || src_slot == dst_slot) {
        return;
    }
    const vk_rt_as_meta_t *sm = &ctx->as_meta[src_slot];
    vk_rt_as_meta_t       *dm = &ctx->as_meta[dst_slot];
    uint8_t *dup = NULL;
    if (sm->is_tlas && sm->inst_count > 0u && sm->tlas_insts) {
        uint64_t bytes = (uint64_t)sm->inst_count * 64ull;
        dup = (uint8_t *)bs_mem_host_alloc(ctx->mem, bytes, 16u);
        if (dup) (void)bs_mem_copy(ctx->mem, dup, bytes, sm->tlas_insts, bytes);
    }
    bs_mem_host_free(ctx->mem, dm->tlas_insts);
    dm->tlas_insts  = dup;
    dm->is_tlas     = sm->is_tlas;
    dm->usage_flags = sm->usage_flags;
    dm->inst_count  = (sm->is_tlas && (sm->inst_count == 0u || dup != NULL)) ? sm->inst_count : 0u;
    dm->meta_base   = 0u;
    dm->meta_cap    = 0u;
}

static void rts_upload_blob_and_mirror(const p_vk_rt_serial_ctx_t *ctx, struct bs_core_cmd_enc *enc,
                                       bs_buf_id dst_buf, uint64_t dst_off,
                                       const uint8_t *blob, uint64_t blob_bytes) {
    if (!ctx || !enc || !blob || blob_bytes == 0ull || !BS_BUF_ID_IS_VALID(dst_buf) || !ctx->mm) return;
    uint64_t cap = 0ull;
    uint8_t *cpu = (uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(ctx->mm, dst_buf, &cap);
    if (dst_off > cap || blob_bytes > cap - dst_off || dst_off + blob_bytes > 0xFFFFFFFFull) return;
    const bs_forge_frame_contract_v1_t *fr = ctx->frame;
    if (ctx->rg && fr && fr->emit_stage_barrier) {
        fr->emit_stage_barrier(ctx->rg, enc,
                               BS_CORE_STAGE_ACCEL_STRUCT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                               BS_CORE_STAGE_BLIT_BIT);
    }
    if (ctx->rg && fr && fr->emit_upload_buf) {
        const uint64_t kChunk = 1024ull * 1024ull;
        for (uint64_t pos = 0ull; pos < blob_bytes; ) {
            uint64_t n = blob_bytes - pos;
            if (n > kChunk) n = kChunk;
            (void)fr->emit_upload_buf(ctx->rg, enc, dst_buf, (uint32_t)(dst_off + pos),
                                      blob + pos, (uint32_t)n);
            pos += n;
        }
        if (fr->emit_stage_barrier) {
            fr->emit_stage_barrier(ctx->rg, enc, BS_CORE_STAGE_BLIT_BIT,
                                   BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_ACCEL_STRUCT_BIT);
        }
    }
    if (cpu) (void)bs_mem_copy(ctx->mem, cpu + dst_off, cap - dst_off, blob, blob_bytes);
    vk_pass_hazards_mark_global_dirty(ctx->hazards);
}

void p_vk_rt_serial_exec_serialize(p_vk_rt_serial_t *ser, const p_vk_rt_serial_ctx_t *ctx,
                                   struct bs_core_cmd_enc *enc, const vk_cmd_rt_op_t *c,
                                   bs_as_id src_as, bs_buf_id dst_buf, uint64_t dst_off) {
    if (!ser || !ctx || !c || !BS_AS_ID_IS_VALID(src_as) || !BS_BUF_ID_IS_VALID(dst_buf) ||
        !ctx->as_meta || c->src_as_slot == 0u || c->src_as_slot >= ctx->as_meta_slots ||
        !ctx->res_svc || !ctx->res_svc->vt || !ctx->res_svc->vt->create_as || !ctx->frame) {
        return;
    }
    static constexpr uint8_t kDrv[16] = VK_BS_DRIVER_UUID_INIT;
    static constexpr uint8_t kSer[16] = VK_BS_RT_SERIAL_UUID_INIT;
    const vk_rt_as_meta_t *meta = &ctx->as_meta[c->src_as_slot];
    uint64_t deserial_sz = p_vk_rt_serial_deserial_size(ctx, meta);
    uint64_t serial_sz   = p_vk_rt_serial_serial_size(ctx, meta);

    vk_rt_serial_hdr_t hdr;
    vk_rt_serial_payload_t pl;
    (void)bs_mem_zero(ctx->mem, &hdr, sizeof(hdr));
    (void)bs_mem_zero(ctx->mem, &pl, sizeof(pl));
    (void)bs_mem_copy(NULL, hdr.driver_uuid, 16u, kDrv, 16u);
    (void)bs_mem_copy(NULL, hdr.serial_uuid, 16u, kSer, 16u);
    hdr.serialized_size   = serial_sz;
    hdr.deserialized_size = deserial_sz;
    pl.magic        = VK_RT_SERIAL_MAGIC;
    pl.version      = VK_RT_SERIAL_VERSION;
    pl.is_tlas      = meta->is_tlas ? 1u : 0u;
    pl.usage_flags  = meta->usage_flags;
    pl.as_byte_size = deserial_sz;

    if (!meta->is_tlas) {
        if (!ctx->frame->enc_rt_copy_as) return;
        bs_as_id snap_as = ctx->res_svc->vt->create_as(ctx->res_svc->res, deserial_sz);
        if (!BS_AS_ID_IS_VALID(snap_as)) return;
        uint32_t snap_id = rts_snap_store(ser, snap_as);
        if (snap_id == 0u) {
            if (ctx->res_svc->vt->destroy_as) ctx->res_svc->vt->destroy_as(ctx->res_svc->res, snap_as, 0ull);
            return;
        }
        rts_as_barrier(ctx, enc, BS_CORE_STAGE_ACCEL_STRUCT_BIT);
        (void)ctx->frame->enc_rt_copy_as(enc, src_as, snap_as);
        rts_as_barrier(ctx, enc, BS_CORE_STAGE_ACCEL_STRUCT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
        pl.snap_id = snap_id;
        uint8_t blob[sizeof(hdr) + sizeof(pl)];
        (void)bs_mem_copy(NULL, blob, sizeof(blob), &hdr, sizeof(hdr));
        (void)bs_mem_copy(NULL, blob + sizeof(hdr), sizeof(pl), &pl, sizeof(pl));
        rts_upload_blob_and_mirror(ctx, enc, dst_buf, dst_off, blob, sizeof(blob));
        return;
    }

    uint32_t hc = meta->tlas_insts ? meta->inst_count : 0u;
    hdr.handle_count = (uint64_t)hc;
    pl.inst_count    = hc;
    uint64_t h_bytes    = (uint64_t)hc * sizeof(uint64_t);
    uint64_t inst_bytes = (uint64_t)hc * 64ull;
    uint64_t blob_bytes = (uint64_t)sizeof(hdr) + h_bytes + (uint64_t)sizeof(pl) + inst_bytes;
    uint8_t *blob = (uint8_t *)bs_mem_host_alloc(ctx->mem, blob_bytes, 16u);
    if (!blob) return;
    (void)bs_mem_copy(NULL, blob, blob_bytes, &hdr, sizeof(hdr));
    for (uint32_t i = 0u; i < hc; i++) {
        (void)bs_mem_copy(NULL, blob + sizeof(hdr) + (uint64_t)i * 8ull, 8u,
                          meta->tlas_insts + (uint64_t)i * 64ull + 56ull, 8u);
    }
    uint64_t pl_off = (uint64_t)sizeof(hdr) + h_bytes;
    (void)bs_mem_copy(NULL, blob + pl_off, sizeof(pl), &pl, sizeof(pl));
    if (inst_bytes > 0ull) {
        (void)bs_mem_copy(ctx->mem, blob + pl_off + sizeof(pl), inst_bytes, meta->tlas_insts, inst_bytes);
    }
    rts_upload_blob_and_mirror(ctx, enc, dst_buf, dst_off, blob, blob_bytes);
    bs_mem_host_free(ctx->mem, blob);
}

static void rts_deserialize_blas(const p_vk_rt_serial_t *ser, const p_vk_rt_serial_ctx_t *ctx,
                                 struct bs_core_cmd_enc *enc, uint32_t dst_slot, bs_as_id dst_as,
                                 const vk_rt_serial_payload_t *pl) {
    if (!ctx->frame || !ctx->frame->enc_rt_copy_as || pl->snap_id == 0u || pl->snap_id > ser->snap_cnt) return;
    bs_as_id snap_as = ser->snaps[pl->snap_id - 1u];
    if (!BS_AS_ID_IS_VALID(snap_as)) return;
    const uint32_t kAllRtRead = BS_CORE_STAGE_ACCEL_STRUCT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_FRAGMENT_BIT;
    (void)ctx->frame->enc_rt_copy_as(enc, snap_as, dst_as);
    rts_as_barrier(ctx, enc, kAllRtRead);
    vk_pass_hazards_mark_global_dirty(ctx->hazards);
    if (!ctx->as_meta) return;
    vk_rt_as_meta_t *dm = &ctx->as_meta[dst_slot];
    bs_mem_host_free(ctx->mem, dm->tlas_insts);
    dm->tlas_insts  = NULL;
    dm->is_tlas     = 0u;
    dm->usage_flags = pl->usage_flags;
    dm->inst_count  = 0u;
}

static void rts_deserialize_tlas(const p_vk_rt_serial_ctx_t *ctx, struct bs_core_cmd_enc *enc,
                                 uint32_t dst_slot, bs_as_id dst_as,
                                 const vk_rt_serial_hdr_t *hdr, const vk_rt_serial_payload_t *pl,
                                 const uint8_t *src_cpu, uint64_t src_off, uint64_t pl_off, uint64_t src_cap) {
    if (!ctx->build_tlas_fn || pl->inst_count != hdr->handle_count) return;
    uint32_t hc         = pl->inst_count;
    uint64_t inst_bytes = (uint64_t)hc * 64ull;
    uint64_t raw_off    = pl_off + (uint64_t)sizeof(vk_rt_serial_payload_t);
    if (raw_off > src_cap || inst_bytes > src_cap - raw_off) return;

    uint8_t *patched = NULL;
    if (hc > 0u) {
        patched = (uint8_t *)bs_mem_host_alloc(ctx->mem, inst_bytes, 16u);
        if (!patched) return;
        (void)bs_mem_copy(ctx->mem, patched, inst_bytes, src_cpu + raw_off, inst_bytes);
        for (uint32_t i = 0u; i < hc; i++) {
            uint64_t hval = 0ull;
            (void)bs_mem_copy(NULL, &hval, 8u, src_cpu + src_off + sizeof(vk_rt_serial_hdr_t) + (uint64_t)i * 8ull, 8u);
            (void)bs_mem_copy(NULL, patched + (uint64_t)i * 64ull + 56ull, 8u, &hval, 8u);
        }
    }
    if (!ctx->as_meta) { bs_mem_host_free(ctx->mem, patched); return; }
    vk_rt_as_meta_t *dm = &ctx->as_meta[dst_slot];
    bs_mem_host_free(ctx->mem, dm->tlas_insts);
    dm->tlas_insts  = patched;
    dm->is_tlas     = 1u;
    dm->usage_flags = pl->usage_flags;
    dm->inst_count  = hc;
    ctx->build_tlas_fn(ctx->cb_ctx, enc, dst_slot, dst_as, pl->usage_flags, hc, patched);
}

void p_vk_rt_serial_exec_deserialize(const p_vk_rt_serial_t *ser, const p_vk_rt_serial_ctx_t *ctx,
                                     struct bs_core_cmd_enc *enc, const vk_cmd_rt_op_t *c,
                                     bs_as_id dst_as, bs_buf_id src_buf, uint64_t src_off) {
    if (!ser || !ctx || !c || !BS_AS_ID_IS_VALID(dst_as) || !BS_BUF_ID_IS_VALID(src_buf) ||
        c->dst_as_slot == 0u || c->dst_as_slot >= ctx->as_meta_slots || !ctx->mm) {
        return;
    }
    uint64_t src_cap = 0ull;
    const uint8_t *src_cpu = (const uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(ctx->mm, src_buf, &src_cap);
    if (!src_cpu || src_off > src_cap || src_cap - src_off < sizeof(vk_rt_serial_hdr_t)) return;
    static constexpr uint8_t kDrv[16] = VK_BS_DRIVER_UUID_INIT;
    static constexpr uint8_t kSer[16] = VK_BS_RT_SERIAL_UUID_INIT;
    vk_rt_serial_hdr_t hdr;
    (void)bs_mem_copy(NULL, &hdr, sizeof(hdr), src_cpu + src_off, sizeof(hdr));
    if (bs_mem_cmp(hdr.driver_uuid, kDrv, 16u) != 0 || bs_mem_cmp(hdr.serial_uuid, kSer, 16u) != 0 ||
        hdr.handle_count > (1ull << 24)) {
        return;
    }
    uint64_t pl_off = src_off + (uint64_t)sizeof(hdr) + hdr.handle_count * sizeof(uint64_t);
    if (pl_off > src_cap || src_cap - pl_off < sizeof(vk_rt_serial_payload_t)) return;
    vk_rt_serial_payload_t pl;
    (void)bs_mem_copy(NULL, &pl, sizeof(pl), src_cpu + pl_off, sizeof(pl));
    if (pl.magic != VK_RT_SERIAL_MAGIC || pl.version != VK_RT_SERIAL_VERSION) return;
    if (!pl.is_tlas) {
        rts_deserialize_blas(ser, ctx, enc, c->dst_as_slot, dst_as, &pl);
    } else {
        rts_deserialize_tlas(ctx, enc, c->dst_as_slot, dst_as, &hdr, &pl, src_cpu, src_off, pl_off, src_cap);
    }
}
