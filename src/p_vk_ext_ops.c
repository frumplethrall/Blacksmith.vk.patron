/*
 * Blacksmith/patrons/patron_vk/src/p_vk_ext_ops.c
 * Layer-2b deep module: Metal 4 HAL v2 & modern Vulkan extension control packet engine.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_ext_ops.h"

#include "bs_bellows_mem_ops.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_polish_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_sync_contract.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "p_vk_rt_pipes.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

#define VK_EXT_MAX_RATE_MAPS 256u
#define VK_EXT_MAX_IO_FILES  256u
#define VK_EXT_MAX_HEAPS     (P_VK_SLOT_HEAP_MAX + 1u)
#define VK_EXT_MAX_TENSORS   512u

struct p_vk_ext_ops {
    p_vk_ext_ops_deps_t     d;
    struct bs_core_cmd_enc *queue_encs[2]; /* Persistent reusable encoders: [0]=graphics temp, [1]=async compute */
    bs_fx_id           raw_fx[64];
    uint32_t           raw_fx_gen[64];
    bs_rate_map_id     rate_maps[VK_EXT_MAX_RATE_MAPS];
    uint32_t           rate_map_gen[VK_EXT_MAX_RATE_MAPS];
    bs_io_file_id      io_files[VK_EXT_MAX_IO_FILES];
    uint32_t           io_file_gen[VK_EXT_MAX_IO_FILES];
    bs_heap_id         heaps[VK_EXT_MAX_HEAPS];
    uint32_t           heap_gen[VK_EXT_MAX_HEAPS];
    bs_tensor_id       tensors[VK_EXT_MAX_TENSORS];
    uint32_t           tensor_gen[VK_EXT_MAX_TENSORS];
};

static struct bs_core_cmd_enc *ec_enc(const p_vk_ext_ops_t *ec) {
    return (ec && ec->d.get_enc) ? ec->d.get_enc(ec->d.cb_ctx) : NULL;
}

static uint64_t ec_frame_n(const p_vk_ext_ops_t *ec) {
    return (ec && ec->d.get_frame_n) ? ec->d.get_frame_n(ec->d.cb_ctx) : 0ull;
}

static uint64_t ec_retire_frame_n(const p_vk_ext_ops_t *ec) {
    return ec_frame_n(ec) + VK_RETIRE_FRAME_MARGIN;
}

static const void *ec_uma_ptr(const p_vk_ext_ops_t *ec, const bs_vk_bulk_ref_t *ref) {
    return (ec && ec->d.uma_ptr) ? ec->d.uma_ptr(ec->d.cb_ctx, ref) : NULL;
}

static void ec_resolve_tex(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen,
                           uint32_t *out_slot, uint32_t *out_gen) {
    p_vk_images_resolve_rg(ec->d.tex, ec->d.rg, slot, gen, ec_frame_n(ec), out_slot, out_gen);
}

p_vk_ext_ops_t *p_vk_ext_ops_create(const p_vk_ext_ops_deps_t *deps) {
    if (!deps) return NULL;
    p_vk_ext_ops_t *ec = (p_vk_ext_ops_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*ec));
    if (!ec) return NULL;
    ec->d = *deps;
    return ec;
}

void p_vk_ext_ops_destroy(p_vk_ext_ops_t *ec) {
    if (!ec) return;
    if (ec->d.polish_svc && ec->d.polish_svc->vt->fx_destroy) {
        for (uint32_t i = 0u; i < 64u; i++) {
            if (BS_FX_ID_IS_VALID(ec->raw_fx[i])) {
                ec->d.polish_svc->vt->fx_destroy(ec->d.polish_svc->polish, ec->raw_fx[i], 0ull);
                ec->raw_fx[i]     = (bs_fx_id){ 0ull };
                ec->raw_fx_gen[i] = 0u;
            }
        }
    }
    if (ec->d.res_svc && ec->d.res_svc->vt) {
        const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
        if (rs->vt->destroy_rate_map) {
            for (uint32_t i = 0u; i < VK_EXT_MAX_RATE_MAPS; i++) {
                if (BS_RATE_MAP_ID_IS_VALID(ec->rate_maps[i])) {
                    rs->vt->destroy_rate_map(rs->res, ec->rate_maps[i], 0ull);
                    ec->rate_maps[i]    = (bs_rate_map_id){ 0ull };
                    ec->rate_map_gen[i] = 0u;
                }
            }
        }
        if (rs->vt->io_destroy_file) {
            for (uint32_t i = 0u; i < VK_EXT_MAX_IO_FILES; i++) {
                if (BS_IO_FILE_ID_IS_VALID(ec->io_files[i])) {
                    rs->vt->io_destroy_file(rs->res, ec->io_files[i], 0ull);
                    ec->io_files[i]    = (bs_io_file_id){ 0ull };
                    ec->io_file_gen[i] = 0u;
                }
            }
        }
        if (rs->vt->destroy_heap) {
            for (uint32_t i = 0u; i < VK_EXT_MAX_HEAPS; i++) {
                if (BS_HEAP_ID_IS_VALID(ec->heaps[i])) {
                    rs->vt->destroy_heap(rs->res, ec->heaps[i], 0ull);
                    ec->heaps[i]    = (bs_heap_id){ 0ull };
                    ec->heap_gen[i] = 0u;
                }
            }
        }
        if (rs->vt->destroy_tensor) {
            for (uint32_t i = 0u; i < VK_EXT_MAX_TENSORS; i++) {
                if (BS_TENSOR_ID_IS_VALID(ec->tensors[i])) {
                    rs->vt->destroy_tensor(rs->res, ec->tensors[i], 0ull);
                    ec->tensors[i]    = (bs_tensor_id){ 0ull };
                    ec->tensor_gen[i] = 0u;
                }
            }
        }
    }
    if ((ec->queue_encs[0] || ec->queue_encs[1]) && ec->d.frame) {
        if (ec->d.sync_svc && ec->d.sync_svc->vt->wait_idle) {
            (void)ec->d.sync_svc->vt->wait_idle(ec->d.sync_svc->sync, 2000u);
        }
        for (uint32_t i = 0u; i < 2u; i++) {
            if (ec->queue_encs[i] && ec->d.frame->enc_destroy) {
                ec->d.frame->enc_destroy(ec->queue_encs[i]);
                ec->queue_encs[i] = NULL;
            }
        }
    }
    bs_mem_host_free(NULL, ec);
}

static void ec_handle_submit_queue(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_submit_queue_pkt_t) || !ec->d.core_cmd || !ec->d.frame || !ec->d.disp_svc) return;
    vk_submit_queue_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    const bs_forge_frame_contract_v1_t  *fvt = ec->d.frame;
    const bs_forge_display_service_v1_t *ds  = ec->d.disp_svc;
    uint32_t qidx = (ds->vt->commit_on_queue &&
                     (ec->d.core_caps_flags & BS_CORE_CAP_ASYNC_COMPUTE_QUEUE) != 0u)
                    ? p.queue_idx : BS_CORE_QUEUE_GRAPHICS;
    if (p.wait_sem_id != 0u && ds->vt->queue_wait_event && ec->d.resolve_sem) {
        bs_event_id weid = ec->d.resolve_sem(ec->d.cb_ctx, p.wait_sem_id,
                                             p.wait_sem_gen ? p.wait_sem_gen : 1u);
        if (BS_EVENT_ID_IS_VALID(weid)) {
            ds->vt->queue_wait_event(ds->display, qidx, weid, p.wait_value);
        }
    }
    const uint8_t *cb_bytes = (p.cmd_bytes > 0u) ? (const uint8_t *)ec_uma_ptr(ec, &p.cmd_ref) : NULL;
    uint32_t enc_idx = (qidx == BS_CORE_QUEUE_COMPUTE) ? 1u : 0u;
    if (!ec->queue_encs[enc_idx] && fvt->enc_create) {
        ec->queue_encs[enc_idx] = fvt->enc_create(ec->d.core_cmd, 0u);
    }
    struct bs_core_cmd_enc *qenc = ec->queue_encs[enc_idx];
    if (!qenc) return;
    if (ec->d.run_on_temp_enc) {
        ec->d.run_on_temp_enc(ec->d.cb_ctx, qenc, cb_bytes, p.cmd_bytes);
    }
    uint64_t fn = ec->d.next_frame_n ? ec->d.next_frame_n(ec->d.cb_ctx) : (ec_frame_n(ec) + 1ull);
    if (ds->vt->commit_on_queue) {
        ds->vt->commit_on_queue(ds->display, qidx, &qenc, 1u, fn);
    } else if (ds->vt->commit_encoders) {
        ds->vt->commit_encoders(ds->display, &qenc, 1u, fn);
    }
    if (p.signal_sem_id != 0u && ds->vt->queue_signal_event && ec->d.resolve_sem) {
        bs_event_id seid = ec->d.resolve_sem(ec->d.cb_ctx, p.signal_sem_id,
                                             p.signal_sem_gen ? p.signal_sem_gen : 1u);
        if (BS_EVENT_ID_IS_VALID(seid)) {
            ds->vt->queue_signal_event(ds->display, qidx, seid, p.signal_value);
        }
    }
}

static void ec_sparse_barrier(const p_vk_ext_ops_t *ec) {
    if (ec->d.rg) {
        ec->d.frame->emit_stage_barrier(ec->d.rg, ec_enc(ec), BS_CORE_STAGE_RESOURCE_STATE_BIT,
                                    BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                                    BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
    }
}

bs_heap_id p_vk_ext_ops_resolve_heap(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen) {
    if (!ec || slot < P_VK_SLOT_HEAP_BASE || slot > P_VK_SLOT_HEAP_MAX) return (bs_heap_id){ 0ull };
    if (!BS_HEAP_ID_IS_VALID(ec->heaps[slot])) return (bs_heap_id){ 0ull };
    if (gen != 0u && ec->heap_gen[slot] != gen) return (bs_heap_id){ 0ull };
    return ec->heaps[slot];
}

bs_tensor_id p_vk_ext_ops_resolve_tensor(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen) {
    if (!ec || slot == 0u || slot >= VK_EXT_MAX_TENSORS) return (bs_tensor_id){ 0ull };
    if (!BS_TENSOR_ID_IS_VALID(ec->tensors[slot])) return (bs_tensor_id){ 0ull };
    if (gen != 0u && ec->tensor_gen[slot] != gen) return (bs_tensor_id){ 0ull };
    return ec->tensors[slot];
}

static bs_heap_id ec_resolve_heap(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen) {
    return p_vk_ext_ops_resolve_heap(ec, slot, gen);
}

static void ec_sparse_create_heap(p_vk_ext_ops_t *ec, const vk_sparse_ctrl_pkt_t *p) {
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    if (p->heap_slot < P_VK_SLOT_HEAP_BASE || p->heap_slot > P_VK_SLOT_HEAP_MAX) return;
    if (!rs || !rs->vt || !rs->vt->create_heap) return;
    bs_core_heap_desc_t hd;
    bs_mem_zero(NULL, &hd, sizeof(hd));
    hd.byte_size        = p->byte_size;
    hd.storage_mode     = BS_CORE_HEAP_STORAGE_PRIVATE;
    hd.heap_type        = BS_CORE_HEAP_TYPE_PLACEMENT;
    hd.sparse_page_size = p->sparse_page_size ? p->sparse_page_size : BS_CORE_SPARSE_PAGE_64K;
    bs_heap_id hid = rs->vt->create_heap(rs->res, &hd);
    if (!BS_HEAP_ID_IS_VALID(hid)) return;
    if (BS_HEAP_ID_IS_VALID(ec->heaps[p->heap_slot]) && rs->vt->destroy_heap) {
        rs->vt->destroy_heap(rs->res, ec->heaps[p->heap_slot], ec_retire_frame_n(ec));
    }
    ec->heaps[p->heap_slot]    = hid;
    ec->heap_gen[p->heap_slot] = p->heap_gen ? p->heap_gen : 1u;
}

static void ec_sparse_destroy_heap(p_vk_ext_ops_t *ec, const vk_sparse_ctrl_pkt_t *p) {
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    if (!rs || !rs->vt || !rs->vt->destroy_heap) return;
    bs_heap_id hid = ec_resolve_heap(ec, p->heap_slot, p->heap_gen ? p->heap_gen : 1u);
    if (!BS_HEAP_ID_IS_VALID(hid)) return;
    rs->vt->destroy_heap(rs->res, hid, ec_retire_frame_n(ec));
    ec->heaps[p->heap_slot]    = (bs_heap_id){ 0ull };
    ec->heap_gen[p->heap_slot] = 0u;
}

static void ec_sparse_create_tex(p_vk_ext_ops_t *ec, const vk_sparse_ctrl_pkt_t *p) {
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    if (!p_vk_images_phys_valid(p->slot) || !rs || !rs->vt || !rs->vt->create_sparse_tex) return;
    uint32_t mf = vk_map_vk_fmt_to_mtl(p->vk_format);
    if (!mf) mf = BS_CORE_FMT_RGBA8_UNORM;
    uint32_t uf = 1u | ((p->vk_usage & (0x10u | 0x20u)) ? 2u : 0u) | ((p->vk_usage & 0x08u) ? 4u : 0u) |
                  (vk_mtl_fmt_needs_no_gpu_opt(mf) ? BS_CORE_TEX_USAGE_NO_GPU_OPT : 0u);
    bs_core_sparse_texture_desc_t std;
    bs_mem_zero(NULL, &std, sizeof(std));
    std.tex.slot         = p->slot;
    std.tex.gen          = p->gen ? p->gen : 1u;
    std.tex.width        = p->width;
    std.tex.height       = p->height;
    std.tex.pixel_format = mf;
    std.tex.mip_levels   = 1u;
    std.tex.sample_count = 1u;
    std.tex.usage_flags  = uf;
    std.sparse_page_size = p->sparse_page_size ? p->sparse_page_size : BS_CORE_SPARSE_PAGE_64K;
    bs_tex_id tid = rs->vt->create_sparse_tex(rs->res, &std);
    if (BS_TEX_ID_IS_VALID(tid)) {
        p_vk_images_register_sparse_tex(ec->d.tex, p->slot, std.tex.gen, tid, p->width, p->height, mf, uf);
    }
}

static void ec_sparse_bind_buf(p_vk_ext_ops_t *ec, const vk_sparse_ctrl_pkt_t *p) {
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    if (!rs || !rs->vt || !rs->vt->update_sparse_buf_mappings || !ec->d.mm) return;
    uint32_t boff = 0u;
    bs_buf_id bid = p_vk_kit_buffer_resolve_buf(ec->d.mm, p->slot, p->gen ? p->gen : 1u, &boff);
    (void)boff;
    bs_heap_id hid = (p->heap_slot != 0u)
        ? ec_resolve_heap(ec, p->heap_slot, p->heap_gen ? p->heap_gen : 1u)
        : (bs_heap_id){ 0ull };
    bs_core_sparse_buf_op_t op = { p->mode, p->ox, p->sx ? p->sx : 1u, p->heap_tile_offset };
    if (BS_BUF_ID_IS_VALID(bid)) {
        (void)rs->vt->update_sparse_buf_mappings(rs->res, bid, hid, &op, 1u);
    }
    ec_sparse_barrier(ec);
}

static void ec_sparse_bind_tex(p_vk_ext_ops_t *ec, const vk_sparse_ctrl_pkt_t *p) {
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    if (!rs || !rs->vt || !rs->vt->update_sparse_tex_mappings) return;
    uint32_t pslot = p->slot, pgen = p->gen ? p->gen : 1u;
    ec_resolve_tex(ec, p->slot, pgen, &pslot, &pgen);
    bs_tex_id tid = p_vk_images_resolve_id(ec->d.tex, pslot, pgen);
    bs_heap_id hid = (p->heap_slot != 0u)
        ? ec_resolve_heap(ec, p->heap_slot, p->heap_gen ? p->heap_gen : 1u)
        : (bs_heap_id){ 0ull };
    bs_core_sparse_tex_op_t op;
    bs_mem_zero(NULL, &op, sizeof(op));
    op.mode = p->mode; op.ox = p->ox; op.oy = p->oy; op.oz = p->oz;
    op.sx = p->sx ? p->sx : 1u; op.sy = p->sy ? p->sy : 1u; op.sz = p->sz ? p->sz : 1u;
    op.mip_level = p->mip_level; op.slice = p->slice; op.heap_tile_offset = p->heap_tile_offset;
    if (BS_TEX_ID_IS_VALID(tid)) {
        (void)rs->vt->update_sparse_tex_mappings(rs->res, tid, hid, &op, 1u);
    }
    ec_sparse_barrier(ec);
}

static void ec_handle_sparse_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_sparse_ctrl_pkt_t)) return;
    vk_sparse_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    switch (p.op) {
        case VK_SPARSE_CTRL_CREATE_HEAP:  ec_sparse_create_heap(ec, &p);  break;
        case VK_SPARSE_CTRL_DESTROY_HEAP: ec_sparse_destroy_heap(ec, &p); break;
        case VK_SPARSE_CTRL_CREATE_BUF: {
            if (!ec->d.mm || p.slot == 0u || p.slot >= VK_MEM_MAX_VBUFS) break;
            (void)p_vk_kit_buffer_sparse_create_buf(ec->d.mm, p.slot, p.gen ? p.gen : 1u,
                                               p.byte_size,
                                               p.sparse_page_size ? p.sparse_page_size : BS_CORE_SPARSE_PAGE_64K,
                                               ec_retire_frame_n(ec));
            break;
        }
        case VK_SPARSE_CTRL_CREATE_TEX: ec_sparse_create_tex(ec, &p); break;
        case VK_SPARSE_CTRL_BIND_BUF:   ec_sparse_bind_buf(ec, &p);   break;
        case VK_SPARSE_CTRL_BIND_TEX:   ec_sparse_bind_tex(ec, &p);   break;
        default: break;
    }
}

bs_rate_map_id p_vk_ext_ops_resolve_rate_map(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen) {
    if (!ec || slot == 0u || slot >= VK_EXT_MAX_RATE_MAPS) return (bs_rate_map_id){ 0ull };
    if (!BS_RATE_MAP_ID_IS_VALID(ec->rate_maps[slot])) return (bs_rate_map_id){ 0ull };
    if (gen != 0u && ec->rate_map_gen[slot] != gen) return (bs_rate_map_id){ 0ull };
    return ec->rate_maps[slot];
}

static bs_io_file_id ec_resolve_io_file(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen) {
    if (!ec || slot == 0u || slot >= VK_EXT_MAX_IO_FILES) return (bs_io_file_id){ 0ull };
    if (!BS_IO_FILE_ID_IS_VALID(ec->io_files[slot])) return (bs_io_file_id){ 0ull };
    if (gen != 0u && ec->io_file_gen[slot] != gen) return (bs_io_file_id){ 0ull };
    return ec->io_files[slot];
}

static void ec_handle_rate_map_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_rate_map_ctrl_pkt_t) || !ec->d.res_svc || !ec->d.res_svc->vt) return;
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    vk_rate_map_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    if (p.slot == 0u || p.slot >= VK_EXT_MAX_RATE_MAPS) return;
    uint32_t gen = p.gen ? p.gen : 1u;
    if (p.op == VK_RATE_MAP_CTRL_CREATE && rs->vt->create_rate_map) {
        bs_core_rate_map_desc_t rmd;
        bs_mem_zero(NULL, &rmd, sizeof(rmd));
        rmd.screen_w    = p.screen_w; rmd.screen_h = p.screen_h;
        rmd.sample_w    = p.sample_w; rmd.sample_h = p.sample_h;
        rmd.layer_count = p.layer_count ? p.layer_count : 1u;
        rmd.horiz_rates = p.horiz_rates; rmd.vert_rates = p.vert_rates;
        bs_rate_map_id rid = rs->vt->create_rate_map(rs->res, &rmd);
        if (BS_RATE_MAP_ID_IS_VALID(rid)) {
            if (BS_RATE_MAP_ID_IS_VALID(ec->rate_maps[p.slot]) && rs->vt->destroy_rate_map) {
                rs->vt->destroy_rate_map(rs->res, ec->rate_maps[p.slot], ec_retire_frame_n(ec));
            }
            ec->rate_maps[p.slot]    = rid;
            ec->rate_map_gen[p.slot] = gen;
        }
    } else if (p.op == VK_RATE_MAP_CTRL_DESTROY && rs->vt->destroy_rate_map) {
        bs_rate_map_id rid = p_vk_ext_ops_resolve_rate_map(ec, p.slot, p.gen);
        if (BS_RATE_MAP_ID_IS_VALID(rid)) {
            rs->vt->destroy_rate_map(rs->res, rid, ec_retire_frame_n(ec));
            ec->rate_maps[p.slot]    = (bs_rate_map_id){ 0ull };
            ec->rate_map_gen[p.slot] = 0u;
        }
    } else if (p.op == VK_RATE_MAP_CTRL_COPY_PARAMS && rs->vt->rate_map_copy_params && ec->d.mm) {
        bs_rate_map_id rid = p_vk_ext_ops_resolve_rate_map(ec, p.slot, p.gen);
        if (!BS_RATE_MAP_ID_IS_VALID(rid)) return;
        uint32_t doff = 0u;
        bs_buf_id dst_buf = p_vk_kit_buffer_resolve_buf(ec->d.mm, p.dst_buf_slot,
                                                   p.dst_buf_gen ? p.dst_buf_gen : 1u, &doff);
        if (BS_BUF_ID_IS_VALID(dst_buf)) {
            (void)rs->vt->rate_map_copy_params(rs->res, rid, dst_buf, p.byte_offset + doff);
        }
    }
}

static void ec_handle_gpl_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_gpl_ctrl_pkt_t) || !ec->d.pipes) return;
    vk_gpl_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    switch (p.op) {
        case VK_GPL_CTRL_INSTALL_LIB: {
            const void *code = ec_uma_ptr(ec, &p.code_ref);
            if (code && p.code_ref.length >= 4u) {
                (void)p_vk_kit_pipe_submit_lib(ec->d.pipes, p.lib_slot, p.lib_gen ? p.lib_gen : 1u,
                                               BS_CORE_LIB_FLAG_AIR_BINARY, 0u, code, p.code_ref.length);
            }
            break;
        }
        case VK_GPL_CTRL_COMPILE_BIN_FUNC: {
            p_vk_kit_pipe_flush_compiles(ec->d.pipes);
            bs_core_binary_func_desc_t bfd;
            bs_mem_zero(NULL, &bfd, sizeof(bfd));
            bfd.slot     = p.slot;     bfd.gen     = p.gen ? p.gen : 1u;
            bfd.lib_slot = p.lib_slot; bfd.lib_gen = p.lib_gen ? p.lib_gen : 1u;
            bfd.options  = p.options;
            bs_mem_copy(NULL, bfd.entry, sizeof(bfd.entry), p.entry0, sizeof(bfd.entry));
            bs_mem_copy(NULL, bfd.bin_name, sizeof(bfd.bin_name), p.entry1, sizeof(bfd.bin_name));
            (void)p_vk_kit_pipe_compile_bin(ec->d.pipes, &bfd, NULL, 0u);
            break;
        }
        case VK_GPL_CTRL_LINK_PSO: {
            uint32_t mf = vk_map_vk_fmt_to_mtl(p.vk_format);
            if (!mf) mf = BS_CORE_FMT_RGBA8_UNORM;
            bs_core_linked_pso_desc_t lpd;
            bs_mem_zero(NULL, &lpd, sizeof(lpd));
            lpd.pso.slot         = p.pso_slot; lpd.pso.gen     = p.pso_gen ? p.pso_gen : 1u;
            lpd.pso.lib_slot     = p.lib_slot; lpd.pso.lib_gen = p.lib_gen ? p.lib_gen : 1u;
            lpd.pso.color_format = mf;         lpd.pso.sample_count = 1u;
            bs_mem_copy(NULL, lpd.pso.vs_entry, sizeof(lpd.pso.vs_entry), p.entry0, sizeof(lpd.pso.vs_entry));
            bs_mem_copy(NULL, lpd.pso.fs_entry, sizeof(lpd.pso.fs_entry), p.entry1, sizeof(lpd.pso.fs_entry));
            uint32_t bc = (p.bin_count <= 8u) ? p.bin_count : 8u;
            lpd.fs_bin_count = bc;
            for (uint32_t i = 0u; i < bc; i++) {
                lpd.fs_bin_slots[i] = p.bin_slots[i];
                lpd.fs_bin_gens[i]  = p.bin_gens[i] ? p.bin_gens[i] : 1u;
            }
            lpd.max_call_stack_depth   = 4u;
            lpd.support_binary_linking = 2u;
            (void)p_vk_kit_pipe_create_linked_pso(ec->d.pipes, &lpd);
            break;
        }
        case VK_GPL_CTRL_CREATE_VFT: {
            bs_core_vis_func_table_desc_t vfd;
            bs_mem_zero(NULL, &vfd, sizeof(vfd));
            vfd.slot       = p.slot;     vfd.gen     = p.gen ? p.gen : 1u;
            vfd.pso_slot   = p.pso_slot; vfd.pso_gen = p.pso_gen ? p.pso_gen : 1u;
            vfd.stage_mask = p.stage_mask ? p.stage_mask : BS_CORE_STAGE_FRAGMENT_BIT;
            uint32_t bc = (p.bin_count <= 8u) ? p.bin_count : 8u;
            vfd.func_count = bc;
            for (uint32_t i = 0u; i < bc; i++) {
                vfd.bin_slots[i] = p.bin_slots[i];
                vfd.bin_gens[i]  = p.bin_gens[i] ? p.bin_gens[i] : 1u;
            }
            (void)p_vk_kit_pipe_create_vft(ec->d.pipes, &vfd);
            break;
        }
        case VK_GPL_CTRL_DESTROY_BIN:
        case VK_GPL_CTRL_DESTROY_VFT: {
            uint32_t kind = (p.op == VK_GPL_CTRL_DESTROY_BIN) ? BS_CORE_SLOT_BINARY_FUNC : BS_CORE_SLOT_VIS_FUNC_TABLE;
            p_vk_kit_pipe_destroy_kind(ec->d.pipes, kind, p.slot, p.gen ? p.gen : 1u, ec_retire_frame_n(ec));
            break;
        }
        default: break;
    }
}

static void ec_rt_write_instances(p_vk_ext_ops_t *ec, const vk_rt_ctrl_pkt_t *p) {
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    if (!rs || !rs->vt || !rs->vt->rt_write_instances || !ec->d.mm || !ec->d.rt_mgr || p->count == 0u) return;
    if ((uint64_t)p->count * sizeof(bs_core_rt_instance_t) > (uint64_t)p->payload_ref.length) return;
    const bs_core_rt_instance_t *insts = (const bs_core_rt_instance_t *)ec_uma_ptr(ec, &p->payload_ref);
    if (!insts) return;
    uint32_t boff = 0u;
    bs_buf_id dst_buf = p_vk_kit_buffer_resolve_buf(ec->d.mm, p->dst_buf_slot,
                                               p->dst_buf_gen ? p->dst_buf_gen : 1u, &boff);
    if (!BS_BUF_ID_IS_VALID(dst_buf)) return;
    bs_core_rt_instance_ids_t stack_out[32];
    bs_core_rt_instance_ids_t *out = stack_out;
    if (p->count > 32u) {
        out = (bs_core_rt_instance_ids_t *)bs_mem_host_alloc(NULL, (uint64_t)p->count * sizeof(*out), 16u);
        if (!out) return;
    }
    for (uint32_t i = 0u; i < p->count; i++) {
        (void)bs_mem_copy(NULL, out[i].transform_4x3, sizeof(out[i].transform_4x3),
                          insts[i].transform_4x3, sizeof(insts[i].transform_4x3));
        out[i].options            = insts[i].options;
        out[i].mask               = insts[i].mask;
        out[i].isect_table_offset = insts[i].isect_table_offset;
        out[i].user_id            = insts[i].user_id;
        out[i].blas_id            = p_vk_rt_pipes_resolve_as(ec->d.rt_mgr, insts[i].blas_slot, insts[i].blas_gen);
    }
    (void)rs->vt->rt_write_instances(rs->res, dst_buf, p->byte_offset + boff, out, p->count);
    if (out != stack_out) bs_mem_host_free(NULL, out);
}

static void ec_handle_rt_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_rt_ctrl_pkt_t)) return;
    vk_rt_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    uint32_t g = p.gen ? p.gen : 1u;
    switch (p.op) {
        case VK_RT_CTRL_CREATE_AS: {
            if (!rs || !rs->vt || !rs->vt->create_as || !rs->vt->as_gpu_id || !ec->d.rt_mgr ||
                p.slot == 0u || p.slot >= VK_INT_RT_AS_MAP_SLOTS) break;
            bs_as_id old_id = p_vk_rt_pipes_resolve_as(ec->d.rt_mgr, p.slot, 0u);
            bs_as_id as_id  = rs->vt->create_as(rs->res, p.byte_size);
            if (BS_AS_ID_IS_VALID(as_id)) {
                if (BS_AS_ID_IS_VALID(old_id) && rs->vt->destroy_as) {
                    rs->vt->destroy_as(rs->res, old_id, ec_retire_frame_n(ec));
                }
                p_vk_rt_pipes_set_as(ec->d.rt_mgr, p.slot, g, as_id, rs->vt->as_gpu_id(rs->res, as_id),
                                     p.byte_size, (uint8_t)(p.count ? 1u : 0u));
            }
            break;
        }
        case VK_RT_CTRL_WRITE_INSTANCES:
            ec_rt_write_instances(ec, &p);
            break;
        case VK_RT_CTRL_CREATE_ISECT_TABLE:
            if (ec->d.pipes) {
                const bs_core_rt_isect_table_desc_t *itd = (const bs_core_rt_isect_table_desc_t *)ec_uma_ptr(ec, &p.payload_ref);
                if (itd && p.payload_ref.length >= sizeof(*itd)) (void)p_vk_kit_pipe_create_ift(ec->d.pipes, itd);
            }
            break;
        case VK_RT_CTRL_DESTROY_AS:
            if (ec->d.rt_mgr) {
                if (rs && rs->vt && rs->vt->destroy_as) {
                    bs_as_id as_id = p_vk_rt_pipes_resolve_as(ec->d.rt_mgr, p.slot, p.gen);
                    if (BS_AS_ID_IS_VALID(as_id)) {
                        p_vk_rt_pipes_set_as(ec->d.rt_mgr, p.slot, p.gen, (bs_as_id){ 0ull }, 0ull, 0ull, 0u);
                        rs->vt->destroy_as(rs->res, as_id, ec_retire_frame_n(ec));
                    }
                }
                p_vk_rt_pipes_free_as_id(ec->d.rt_mgr, p.slot, p.gen);
            }
            break;
        case VK_RT_CTRL_DESTROY_ISECT:
            if (ec->d.pipes) {
                p_vk_kit_pipe_destroy_kind(ec->d.pipes, BS_CORE_SLOT_ISECT_FUNC_TABLE, p.slot, g, ec_retire_frame_n(ec));
            }
            break;
        default: break;
    }
}

static void ec_handle_fx_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_fx_ctrl_pkt_t) || !ec->d.polish_svc) return;
    const bs_forge_polish_service_v1_t *ps = ec->d.polish_svc;
    vk_fx_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    uint32_t slot = p.desc.slot;
    uint32_t gen  = p.desc.gen ? p.desc.gen : 1u;
    if (slot < P_VK_SLOT_FX_BASE || slot > P_VK_SLOT_FX_MAX) return;
    if (p.op == VK_FX_CTRL_CREATE && ps->vt->fx_create) {
        bs_core_fx_desc_t fd;
        (void)bs_mem_copy(NULL, &fd, sizeof(fd), &p.desc, sizeof(p.desc));
        if (p.flags & 1u) {
            if (fd.color_format)           fd.color_format           = vk_map_vk_fmt_to_mtl(fd.color_format);
            if (fd.output_format)          fd.output_format          = vk_map_vk_fmt_to_mtl(fd.output_format);
            if (fd.depth_format)           fd.depth_format           = vk_map_vk_fmt_to_mtl(fd.depth_format);
            if (fd.motion_format)          fd.motion_format          = vk_map_vk_fmt_to_mtl(fd.motion_format);
            if (fd.diffuse_albedo_format)  fd.diffuse_albedo_format  = vk_map_vk_fmt_to_mtl(fd.diffuse_albedo_format);
            if (fd.specular_albedo_format) fd.specular_albedo_format = vk_map_vk_fmt_to_mtl(fd.specular_albedo_format);
            if (fd.normal_format)          fd.normal_format          = vk_map_vk_fmt_to_mtl(fd.normal_format);
            if (fd.roughness_format)       fd.roughness_format       = vk_map_vk_fmt_to_mtl(fd.roughness_format);
        }
        bs_fx_id fid = ps->vt->fx_create(ps->polish, &fd);
        if (BS_FX_ID_IS_VALID(fid)) {
            if (BS_FX_ID_IS_VALID(ec->raw_fx[slot]) && ps->vt->fx_destroy) {
                ps->vt->fx_destroy(ps->polish, ec->raw_fx[slot], ec_retire_frame_n(ec));
            }
            ec->raw_fx[slot]     = fid;
            ec->raw_fx_gen[slot] = gen;
        }
    } else if (p.op == VK_FX_CTRL_DESTROY && ps->vt->fx_destroy) {
        if (BS_FX_ID_IS_VALID(ec->raw_fx[slot]) &&
            (p.desc.gen == 0u || ec->raw_fx_gen[slot] == gen)) {
            ps->vt->fx_destroy(ps->polish, ec->raw_fx[slot], ec_retire_frame_n(ec));
            ec->raw_fx[slot]     = (bs_fx_id){ 0ull };
            ec->raw_fx_gen[slot] = 0u;
        }
    }
}

bs_fx_id p_vk_ext_ops_resolve_fx(const p_vk_ext_ops_t *ec, uint32_t slot, uint32_t gen) {
    if (!ec || slot < P_VK_SLOT_FX_BASE || slot > P_VK_SLOT_FX_MAX) return (bs_fx_id){ 0ull };
    if (!BS_FX_ID_IS_VALID(ec->raw_fx[slot])) return (bs_fx_id){ 0ull };
    if (gen != 0u && ec->raw_fx_gen[slot] != gen) return (bs_fx_id){ 0ull };
    return ec->raw_fx[slot];
}

static void ec_handle_ml_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_ml_ctrl_pkt_t)) return;
    vk_ml_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    switch (p.op) {
        case VK_ML_CTRL_CREATE_TENSOR: {
            if (!rs || !rs->vt || !rs->vt->create_tensor) break;
            bs_core_tensor_desc_t td;
            (void)bs_mem_copy(NULL, &td, sizeof(td), &p.tensor_desc, sizeof(p.tensor_desc));
            uint32_t tslot = td.slot ? td.slot : p.slot;
            uint32_t tgen  = td.gen  ? td.gen  : (p.gen ? p.gen : 1u);
            if (tslot == 0u || tslot >= VK_EXT_MAX_TENSORS) break;
            bs_buf_id backing = { 0ull };
            if (td.buf_slot != 0u) {
                uint32_t boff = 0u;
                backing = p_vk_kit_buffer_resolve_buf(ec->d.mm, td.buf_slot, td.buf_gen ? td.buf_gen : 1u, &boff);
                td.buf_offset += boff;
            }
            bs_tensor_id tid = rs->vt->create_tensor(rs->res, &td, backing);
            if (BS_TENSOR_ID_IS_VALID(tid)) {
                if (BS_TENSOR_ID_IS_VALID(ec->tensors[tslot]) && rs->vt->destroy_tensor) {
                    rs->vt->destroy_tensor(rs->res, ec->tensors[tslot], ec_retire_frame_n(ec));
                }
                ec->tensors[tslot]    = tid;
                ec->tensor_gen[tslot] = tgen;
            }
            break;
        }
        case VK_ML_CTRL_WRITE_TENSOR: {
            if (!rs || !rs->vt || !rs->vt->tensor_write) break;
            bs_tensor_id tid = p_vk_ext_ops_resolve_tensor(ec, p.slot, p.gen);
            const void *src  = ec_uma_ptr(ec, &p.payload_ref);
            if (BS_TENSOR_ID_IS_VALID(tid) && src) (void)rs->vt->tensor_write(rs->res, tid, src, NULL);
            break;
        }
        case VK_ML_CTRL_READ_TENSOR: {
            if (!rs || !rs->vt || !rs->vt->tensor_read) break;
            bs_tensor_id tid = p_vk_ext_ops_resolve_tensor(ec, p.slot, p.gen);
            void *dst        = (void *)(uintptr_t)ec_uma_ptr(ec, &p.payload_ref);
            if (BS_TENSOR_ID_IS_VALID(tid) && dst) (void)rs->vt->tensor_read(rs->res, tid, dst, NULL);
            break;
        }
        case VK_ML_CTRL_INSTALL_PSO:
            if (ec->d.pipes) {
                const bs_core_ml_pso_desc_t *md = (const bs_core_ml_pso_desc_t *)ec_uma_ptr(ec, &p.payload_ref);
                if (md && p.payload_ref.length >= sizeof(*md)) {
                    uint64_t inter_sz = 0ull;
                    (void)p_vk_kit_pipe_install_ml_pso(ec->d.pipes, md, &inter_sz);
                }
            }
            break;
        case VK_ML_CTRL_DESTROY_TENSOR: {
            if (!rs || !rs->vt || !rs->vt->destroy_tensor) break;
            bs_tensor_id tid = p_vk_ext_ops_resolve_tensor(ec, p.slot, p.gen);
            if (BS_TENSOR_ID_IS_VALID(tid)) {
                rs->vt->destroy_tensor(rs->res, tid, ec_retire_frame_n(ec));
                ec->tensors[p.slot]    = (bs_tensor_id){ 0ull };
                ec->tensor_gen[p.slot] = 0u;
            }
            break;
        }
        case VK_ML_CTRL_DESTROY_PSO:
            if (ec->d.pipes) {
                p_vk_kit_pipe_destroy_kind(ec->d.pipes, BS_CORE_SLOT_ML_PSO,
                                           p.slot, p.gen ? p.gen : 1u, ec_retire_frame_n(ec));
            }
            break;
        default: break;
    }
}

static void ec_handle_io_ctrl(p_vk_ext_ops_t *ec, const void *body, uint32_t body_len) {
    if (body_len < sizeof(vk_io_ctrl_pkt_t) || !ec->d.res_svc || !ec->d.res_svc->vt) return;
    const bs_forge_resource_service_v1_t *rs = ec->d.res_svc;
    vk_io_ctrl_pkt_t p;
    bs_mem_copy(NULL, &p, sizeof(p), body, sizeof(p));
    p.path[sizeof(p.path) - 1u] = '\0';
    switch (p.op) {
        case VK_IO_CTRL_OPEN_FILE: {
            if (!rs->vt->io_open_file || p.slot == 0u || p.slot >= VK_EXT_MAX_IO_FILES) break;
            bs_io_file_id fid = rs->vt->io_open_file(rs->res, p.path);
            if (BS_IO_FILE_ID_IS_VALID(fid)) {
                if (BS_IO_FILE_ID_IS_VALID(ec->io_files[p.slot]) && rs->vt->io_destroy_file) {
                    rs->vt->io_destroy_file(rs->res, ec->io_files[p.slot], ec_retire_frame_n(ec));
                }
                ec->io_files[p.slot]    = fid;
                ec->io_file_gen[p.slot] = p.gen ? p.gen : 1u;
            }
            break;
        }
        case VK_IO_CTRL_LOAD_BUF: {
            if (!rs->vt->io_load_buffer || !ec->d.mm) break;
            bs_core_io_load_buf_t lb;
            (void)bs_mem_copy(NULL, &lb, sizeof(lb), &p.load_buf, sizeof(p.load_buf));
            bs_io_file_id fid = ec_resolve_io_file(ec, lb.file_slot, lb.file_gen);
            if (!BS_IO_FILE_ID_IS_VALID(fid) || lb.dst_buf_slot == 0u) break;
            uint32_t boff = 0u;
            bs_buf_id dst_buf = p_vk_kit_buffer_resolve_buf(ec->d.mm, lb.dst_buf_slot,
                                                       lb.dst_buf_gen ? lb.dst_buf_gen : 1u, &boff);
            if (BS_BUF_ID_IS_VALID(dst_buf)) {
                (void)rs->vt->io_load_buffer(rs->res, fid, lb.file_offset, dst_buf, lb.dst_offset + boff, lb.byte_size);
            }
            break;
        }
        case VK_IO_CTRL_LOAD_TEX: {
            if (!rs->vt->io_load_texture) break;
            bs_core_io_load_tex_t lt;
            (void)bs_mem_copy(NULL, &lt, sizeof(lt), &p.load_tex, sizeof(p.load_tex));
            bs_io_file_id fid = ec_resolve_io_file(ec, lt.file_slot, lt.file_gen);
            if (!BS_IO_FILE_ID_IS_VALID(fid) || lt.dst_tex_slot == 0u) break;
            ec_resolve_tex(ec, lt.dst_tex_slot, lt.dst_tex_gen ? lt.dst_tex_gen : 1u,
                           &lt.dst_tex_slot, &lt.dst_tex_gen);
            bs_tex_id dst_tex = p_vk_images_resolve_id(ec->d.tex, lt.dst_tex_slot, lt.dst_tex_gen);
            if (BS_TEX_ID_IS_VALID(dst_tex)) {
                (void)rs->vt->io_load_texture(rs->res, fid, dst_tex, &lt);
            }
            break;
        }
        case VK_IO_CTRL_COMMIT_SIGNAL: {
            if (!rs->vt->io_commit_and_signal) break;
            bs_event_id eid = (p.slot != 0u && ec->d.resolve_sem)
                                  ? ec->d.resolve_sem(ec->d.cb_ctx, p.slot, p.gen ? p.gen : 1u)
                                  : (bs_event_id){ 0ull };
            (void)rs->vt->io_commit_and_signal(rs->res, eid, p.signal_value);
            break;
        }
        case VK_IO_CTRL_WAIT_IDLE:
            if (rs->vt->io_wait_idle) (void)rs->vt->io_wait_idle(rs->res, p.timeout_ms ? p.timeout_ms : 5000u);
            break;
        case VK_IO_CTRL_DESTROY_FILE: {
            if (!rs->vt->io_destroy_file) break;
            bs_io_file_id fid = ec_resolve_io_file(ec, p.slot, p.gen);
            if (BS_IO_FILE_ID_IS_VALID(fid)) {
                rs->vt->io_destroy_file(rs->res, fid, ec_retire_frame_n(ec));
                ec->io_files[p.slot]    = (bs_io_file_id){ 0ull };
                ec->io_file_gen[p.slot] = 0u;
            }
            break;
        }
        default: break;
    }
}

int p_vk_ext_ops_handle(p_vk_ext_ops_t *ec, uint32_t kind, const void *body, uint32_t body_len) {
    if (!ec) return 0;
    switch (kind) {
        case VK_KIND_SUBMIT_QUEUE:  ec_handle_submit_queue(ec, body, body_len);  return 1;
        case VK_KIND_SPARSE_CTRL:   ec_handle_sparse_ctrl(ec, body, body_len);   return 1;
        case VK_KIND_RATE_MAP_CTRL: ec_handle_rate_map_ctrl(ec, body, body_len); return 1;
        case VK_KIND_GPL_CTRL:      ec_handle_gpl_ctrl(ec, body, body_len);      return 1;
        case VK_KIND_RT_CTRL:       ec_handle_rt_ctrl(ec, body, body_len);       return 1;
        case VK_KIND_FX_CTRL:       ec_handle_fx_ctrl(ec, body, body_len);       return 1;
        case VK_KIND_ML_CTRL:       ec_handle_ml_ctrl(ec, body, body_len);       return 1;
        case VK_KIND_IO_CTRL:       ec_handle_io_ctrl(ec, body, body_len);       return 1;
        default:                    return 0;
    }
}
