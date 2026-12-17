/*
 * Blacksmith/patrons/patron_vk/src/p_vk_diag_draw.c
 * Layer-2b opaque sibling helper: Filtered per-draw VB/IB/UBO/push-constant
 * micro-slice tracker and dumper (draw_slices_<tag>.txt).
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_diag_draw.h"
#include "p_vk_diag_dump.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_descriptors.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "bs_abi_vk_wire.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_core_abi.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_runtime_contract.h"

#include <stdio.h>

#define DD_MAX_PASS_DRAWS 64u
#define DD_MAX_PUSH_BYTES 64u
#define DD_MAX_VB_READ    4096u
#define DD_MAX_IB_READ    1024u
#define DD_MAX_UBO_READ   1024u

typedef struct dd_draw_rec {
    uint32_t pass_seq;
    uint32_t color_vtex;
    uint32_t depth_vtex;
    uint32_t vw;
    uint32_t vh;
    uint32_t op;
    uint32_t pso_vid;
    uint32_t vs_mod;
    uint32_t fs_mod;
    uint32_t vtx_stride0;
    uint32_t count;
    uint32_t inst_count;
    uint32_t first;
    int32_t  vtx_offset;
    uint32_t vb0_slot;
    uint32_t vb0_off;
    uint32_t ib_slot;
    uint32_t ib_off;
    uint32_t ib_type;
    uint32_t ubo_vbuf[2];
    uint64_t ubo_off[2];
    uint32_t ubo_cnt;
    uint32_t push_len;
    uint8_t  push_bytes[DD_MAX_PUSH_BYTES];
} dd_draw_rec_t;

typedef struct dd_pass_slot {
    uint32_t      pass_seq;
    uint32_t      count;
    dd_draw_rec_t recs[DD_MAX_PASS_DRAWS];
} dd_pass_slot_t;

struct p_vk_diag_draw {
    bs_mem_t      *mem;
    uint32_t       filter_pass;
    uint32_t       filter_fs;

    uint32_t       cur_pass_seq;
    uint32_t       cur_c0;
    uint32_t       cur_depth;
    uint32_t       cur_w;
    uint32_t       cur_h;

    uint32_t       pso_vid;
    uint32_t       vs_mod;
    uint32_t       fs_mod;
    uint32_t       vtx_stride0;

    uint32_t       vb_slot[8];
    uint32_t       vb_off[8];
    uint32_t       ib_slot;
    uint32_t       ib_off;
    uint32_t       ib_type;
    uint32_t       gfx_ds[8];
    uint32_t       gfx_dyn[32];
    uint32_t       gfx_dyn_cnt;
    uint8_t        push_bytes[DD_MAX_PUSH_BYTES];
    uint32_t       push_len;

    dd_pass_slot_t slots[2];
};

typedef struct dd_ubo_collect {
    const uint32_t *dyn_offs;
    uint32_t        dyn_cnt;
    uint32_t        dyn_cursor;
    dd_draw_rec_t  *rec;
} dd_ubo_collect_t;

static int dd_collect_ubo_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    dd_ubo_collect_t *uc = (dd_ubo_collect_t *)user_ctx;
    if (!b || !uc || !uc->rec) return 0;
    uint32_t dyn_add = 0u;
    int is_dyn = (b->desc_type == VK_DT_UNIFORM_BUFFER_DYNAMIC ||
                  b->desc_type == VK_DT_STORAGE_BUFFER_DYNAMIC) ? 1 : 0;
    if (is_dyn) {
        if (uc->dyn_offs && uc->dyn_cursor < uc->dyn_cnt) dyn_add = uc->dyn_offs[uc->dyn_cursor];
        uc->dyn_cursor++;
    }
    if ((b->desc_type == VK_DT_UNIFORM_BUFFER || b->desc_type == VK_DT_UNIFORM_BUFFER_DYNAMIC) &&
        b->slot != 0u && uc->rec->ubo_cnt < 2u) {
        uint32_t k = uc->rec->ubo_cnt++;
        uc->rec->ubo_vbuf[k] = b->slot;
        uc->rec->ubo_off[k]  = (uint64_t)b->buf_offset + (uint64_t)dyn_add;
    }
    return 0;
}

static void dd_capture_ubos(const p_vk_diag_draw_t *dd, const p_vk_descriptors_t *desc,
                            dd_draw_rec_t *rec) {
    if (!dd || !desc || !rec) return;
    dd_ubo_collect_t uc = { dd->gfx_dyn, dd->gfx_dyn_cnt, 0u, rec };
    for (uint32_t si = 0u; si < 8u && rec->ubo_cnt < 2u; si++) {
        uint32_t dsid = dd->gfx_ds[si];
        if (dsid != 0u && dsid != 0xFFFFFFFFu && p_vk_descriptors_ds_is_valid(desc, dsid)) {
            (void)p_vk_descriptors_ds_for_each_binding(desc, dsid, dd_collect_ubo_cb, &uc);
        }
    }
}

static int dd_is_draw_op(uint32_t op) {
    return (op == VK_CMD_DRAW || op == VK_CMD_DRAW_INDEXED || op == VK_CMD_DRAW_INDIRECT ||
            op == VK_CMD_DRAW_INDEXED_INDIRECT || op == VK_CMD_DRAW_INDIRECT_COUNT ||
            op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT) ? 1 : 0;
}

static void dd_record_draw(p_vk_diag_draw_t *dd, const p_vk_descriptors_t *desc,
                           const vk_cmd_hdr_t *h) {
    int filtered = (dd->filter_pass != 0u || dd->filter_fs != 0u) ? 1 : 0;
    if (dd->filter_pass != 0u && dd->cur_pass_seq != dd->filter_pass) return;
    if (dd->filter_fs != 0u && dd->fs_mod != dd->filter_fs) return;

    dd_pass_slot_t *dst = &dd->slots[1];
    if (!filtered && dst->count > 0u && dst->pass_seq != dd->cur_pass_seq) {
        (void)bs_mem_copy(dd->mem, &dd->slots[0], sizeof(dd->slots[0]), dst, sizeof(*dst));
        (void)bs_mem_zero(dd->mem, dst, sizeof(*dst));
    }
    if (dst->count >= DD_MAX_PASS_DRAWS) return;
    if (dst->count == 0u) dst->pass_seq = dd->cur_pass_seq;

    dd_draw_rec_t *r = &dst->recs[dst->count++];
    (void)bs_mem_zero(dd->mem, r, sizeof(*r));
    r->pass_seq    = dd->cur_pass_seq;
    r->color_vtex  = dd->cur_c0;
    r->depth_vtex  = dd->cur_depth;
    r->vw          = dd->cur_w;
    r->vh          = dd->cur_h;
    r->op          = h->op;
    r->pso_vid     = dd->pso_vid;
    r->vs_mod      = dd->vs_mod;
    r->fs_mod      = dd->fs_mod;
    r->vtx_stride0 = dd->vtx_stride0;
    r->vb0_slot    = dd->vb_slot[0];
    r->vb0_off     = dd->vb_off[0];
    r->ib_slot     = dd->ib_slot;
    r->ib_off      = dd->ib_off;
    r->ib_type     = dd->ib_type;
    r->push_len    = dd->push_len;
    if (dd->push_len > 0u) {
        (void)bs_mem_copy(dd->mem, r->push_bytes, sizeof(r->push_bytes), dd->push_bytes, dd->push_len);
    }
    if (h->op == VK_CMD_DRAW && vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_draw_t))) {
        const vk_cmd_draw_t *c = (const vk_cmd_draw_t *)h;
        r->count = c->vertex_count; r->inst_count = c->instance_count; r->first = c->first_vertex;
    } else if (h->op == VK_CMD_DRAW_INDEXED &&
               vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_draw_indexed_t))) {
        const vk_cmd_draw_indexed_t *c = (const vk_cmd_draw_indexed_t *)h;
        r->count = c->index_count; r->inst_count = c->instance_count;
        r->first = c->first_index; r->vtx_offset = c->vertex_offset;
    }
    dd_capture_ubos(dd, desc, r);
}

p_vk_diag_draw_t *p_vk_diag_draw_create(bs_mem_t *mem) {
    p_vk_diag_draw_t *dd = (p_vk_diag_draw_t *)bs_mem_host_calloc(mem, 1u, sizeof(*dd));
    if (!dd) return NULL;
    dd->mem         = mem;
    dd->filter_pass = bs_forge_env_u32("BS_CAPTURE_DRAW_PASS", 0u);
    dd->filter_fs   = bs_forge_env_u32("BS_CAPTURE_DRAW_FS", 0u);
    return dd;
}

void p_vk_diag_draw_destroy(p_vk_diag_draw_t *dd) {
    if (!dd) return;
    bs_mem_host_free(dd->mem, dd);
}

void p_vk_diag_draw_begin_frame(p_vk_diag_draw_t *dd) {
    if (!dd) return;
    dd->cur_pass_seq = 0u; dd->cur_c0 = 0u; dd->cur_depth = 0u; dd->cur_w = 0u; dd->cur_h = 0u;
    dd->pso_vid = 0u; dd->vs_mod = 0u; dd->fs_mod = 0u; dd->vtx_stride0 = 0u;
    dd->ib_slot = 0u; dd->ib_off = 0u; dd->ib_type = 0u;
    dd->gfx_dyn_cnt = 0u; dd->push_len = 0u;
    (void)bs_mem_zero(dd->mem, dd->vb_slot, sizeof(dd->vb_slot));
    (void)bs_mem_zero(dd->mem, dd->vb_off, sizeof(dd->vb_off));
    (void)bs_mem_zero(dd->mem, dd->gfx_ds, sizeof(dd->gfx_ds));
    (void)bs_mem_zero(dd->mem, dd->gfx_dyn, sizeof(dd->gfx_dyn));
    (void)bs_mem_zero(dd->mem, dd->push_bytes, sizeof(dd->push_bytes));
    (void)bs_mem_zero(dd->mem, dd->slots, sizeof(dd->slots));
}

void p_vk_diag_draw_on_begin_pass(p_vk_diag_draw_t *dd, uint32_t pass_seq,
                                  uint32_t color_vtex, uint32_t depth_vtex,
                                  uint32_t vw, uint32_t vh) {
    if (!dd) return;
    dd->cur_pass_seq = pass_seq;
    dd->cur_c0       = color_vtex;
    dd->cur_depth    = depth_vtex;
    dd->cur_w        = vw;
    dd->cur_h        = vh;
}

void p_vk_diag_draw_on_bind_pipe(p_vk_diag_draw_t *dd, uint32_t pso_vid, const vk_gpso_info_t *hg) {
    if (!dd || !hg) return;
    dd->pso_vid     = pso_vid;
    dd->vs_mod      = hg->vs_mod_id;
    dd->fs_mod      = hg->fs_mod_id;
    dd->vtx_stride0 = hg->vtx_stride0;
}

void p_vk_diag_draw_on_cmd(p_vk_diag_draw_t *dd, const p_vk_descriptors_t *desc,
                           const vk_cmd_hdr_t *h) {
    if (!dd || !h) return;
    if (h->op == VK_CMD_BIND_VB && vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_bind_vb_t))) {
        const vk_cmd_bind_vb_t *c = (const vk_cmd_bind_vb_t *)h;
        if (c->binding < 8u) { dd->vb_slot[c->binding] = c->slot; dd->vb_off[c->binding] = c->byte_offset; }
        return;
    }
    if (h->op == VK_CMD_BIND_IB && vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_bind_ib_t))) {
        const vk_cmd_bind_ib_t *c = (const vk_cmd_bind_ib_t *)h;
        dd->ib_slot = c->slot; dd->ib_off = c->byte_offset; dd->ib_type = c->index_type;
        return;
    }
    if (h->op == VK_CMD_PUSH_CONST && vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_push_const_t))) {
        const vk_cmd_push_const_t *c = (const vk_cmd_push_const_t *)h;
        uint32_t avail = (uint32_t)h->size - (uint32_t)sizeof(*c);
        uint32_t n = (c->byte_len < avail) ? c->byte_len : avail;
        if (c->offset < DD_MAX_PUSH_BYTES) {
            uint32_t take = (n <= DD_MAX_PUSH_BYTES - c->offset) ? n : (DD_MAX_PUSH_BYTES - c->offset);
            if (take > 0u) (void)bs_mem_copy(dd->mem, dd->push_bytes + c->offset, take, (const uint8_t *)(c + 1), take);
            if (c->offset + take > dd->push_len) dd->push_len = c->offset + take;
        }
        return;
    }
    if (h->op == VK_CMD_BIND_DS_HOST && vk_cmd_stream_validate_payload(h, (uint32_t)sizeof(vk_cmd_bind_ds_host_t))) {
        const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)h;
        if ((((uint32_t)dh->flags >> 8u) & 0xFu) != 0u) return;
        uint32_t sid_tmp = 0u, sc = 0u, dc_cnt = 0u;
        const uint32_t *sids = NULL, *doffs = NULL;
        p_vk_descriptors_unpack_bind_ds(dh, h->size, &sid_tmp, &sids, &sc, &doffs, &dc_cnt);
        for (uint32_t i = 0u; i < sc && i < 8u && sids; i++) {
            uint32_t sidx = (uint32_t)dh->set_idx + i;
            if (sidx < 8u) dd->gfx_ds[sidx] = sids[i];
        }
        if (dc_cnt > 0u && doffs) {
            uint32_t copy_n = (dc_cnt <= 32u) ? dc_cnt : 32u;
            (void)bs_mem_copy(dd->mem, dd->gfx_dyn, sizeof(dd->gfx_dyn), doffs, (uint64_t)copy_n * sizeof(uint32_t));
            dd->gfx_dyn_cnt = copy_n;
        }
        return;
    }
    if (dd_is_draw_op(h->op)) dd_record_draw(dd, desc, h);
}

static uint32_t dd_read_vbuf_slice(const vk_diag_dump_ctx_t *ctx, uint32_t vbuf_id, uint64_t rel_off,
                                   uint8_t *dst, uint32_t max_bytes) {
    if (!ctx || !ctx->mm || !ctx->frame || !ctx->frame->readback_buffer || !ctx->core_cmd ||
        vbuf_id == 0u || !dst || max_bytes == 0u) {
        return 0u;
    }
    vk_mem_vbuf_info_t vi;
    if (!p_vk_kit_buffer_vbuf_get_info(ctx->mm, vbuf_id, &vi) || !vi.valid ||
        !BS_BUF_ID_IS_VALID(vi.buf_id) || rel_off >= (uint64_t)vi.byte_size) {
        return 0u;
    }
    uint64_t avail = (uint64_t)vi.byte_size - rel_off;
    uint32_t take  = (avail > (uint64_t)max_bytes) ? max_bytes : (uint32_t)avail;
    if (take == 0u) return 0u;
    int rc = ctx->frame->readback_buffer(ctx->core_cmd, vi.buf_id, (uint64_t)vi.base_off + rel_off, dst, take);
    return (rc == BS_CORE_OK) ? take : 0u;
}

static void dd_print_words(bs_os_file_t *f, const char *label, const uint8_t *buf, uint32_t bytes,
                           uint32_t max_words) {
    uint32_t nw = bytes / 4u;
    if (nw > max_words) nw = max_words;
    bs_os_file_printf(f, "  %s(%uB) u32=[", label, bytes);
    for (uint32_t i = 0u; i < nw; i++) {
        uint32_t u = 0u;
        (void)bs_mem_copy(NULL, &u, sizeof(u), buf + (size_t)i * 4u, sizeof(u));
        bs_os_file_printf(f, "%s0x%08x", i ? "," : "", u);
    }
    bs_os_file_printf(f, "] f32=[");
    for (uint32_t i = 0u; i < nw; i++) {
        float fl = 0.0f;
        (void)bs_mem_copy(NULL, &fl, sizeof(fl), buf + (size_t)i * 4u, sizeof(fl));
        bs_os_file_printf(f, "%s%.4g", i ? "," : "", fl);
    }
    bs_os_file_printf(f, "]\n");
}

static void dd_dump_one_draw(const vk_diag_dump_ctx_t *ctx, bs_os_file_t *f, uint32_t idx,
                             const dd_draw_rec_t *r, uint8_t *scratch) {
    bs_os_file_printf(f, "DRAW #%u pass=%u c0=%u d=%u %ux%u op=%u pso=%u vs=%u fs=%u "
                         "cnt=%u inst=%u first=%u voff=%d str0=%u vb0=%u+%u ib=%u+%u(t=%u)\n",
                      idx, r->pass_seq, r->color_vtex, r->depth_vtex, r->vw, r->vh, r->op,
                      r->pso_vid, r->vs_mod, r->fs_mod, r->count, r->inst_count, r->first,
                      r->vtx_offset, r->vtx_stride0, r->vb0_slot, r->vb0_off,
                      r->ib_slot, r->ib_off, r->ib_type);
    if (r->push_len >= 4u) dd_print_words(f, "PUSH", r->push_bytes, r->push_len, 16u);
    if (r->vb0_slot != 0u) {
        uint32_t st = r->vtx_stride0 ? r->vtx_stride0 : 16u;
        uint64_t vbase = (uint64_t)r->vb0_off + ((r->op == VK_CMD_DRAW) ? (uint64_t)r->first * st : 0ull);
        uint32_t got = dd_read_vbuf_slice(ctx, r->vb0_slot, vbase, scratch, DD_MAX_VB_READ);
        if (got >= 4u) dd_print_words(f, "VB0", scratch, got, 24u);
    }
    if ((r->op == VK_CMD_DRAW_INDEXED || r->op == VK_CMD_DRAW_INDEXED_INDIRECT ||
         r->op == VK_CMD_DRAW_INDEXED_INDIRECT_COUNT) && r->ib_slot != 0u) {
        uint32_t esz = (r->ib_type == 1u) ? 4u : ((r->ib_type == 0u) ? 2u : 1u);
        uint64_t ibase = (uint64_t)r->ib_off + (uint64_t)r->first * esz;
        uint32_t got = dd_read_vbuf_slice(ctx, r->ib_slot, ibase, scratch, DD_MAX_IB_READ);
        uint32_t nidx = got / esz;
        if (nidx > 24u) nidx = 24u;
        if (nidx > 0u) {
            bs_os_file_printf(f, "  IB(%uB) idx=[", got);
            for (uint32_t i = 0u; i < nidx; i++) {
                uint32_t v = 0u;
                if (esz == 4u) (void)bs_mem_copy(NULL, &v, 4u, scratch + (size_t)i * 4u, 4u);
                else if (esz == 2u) { uint16_t u16 = 0u; (void)bs_mem_copy(NULL, &u16, 2u, scratch + (size_t)i * 2u, 2u); v = u16; }
                else v = scratch[i];
                bs_os_file_printf(f, "%s%u", i ? "," : "", v);
            }
            bs_os_file_printf(f, "]\n");
        }
    }
    for (uint32_t k = 0u; k < r->ubo_cnt; k++) {
        uint32_t got = dd_read_vbuf_slice(ctx, r->ubo_vbuf[k], r->ubo_off[k], scratch, DD_MAX_UBO_READ);
        if (got >= 4u) {
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "UBO%u(vbuf=%u+%llu)", k, r->ubo_vbuf[k], (unsigned long long)r->ubo_off[k]);
            dd_print_words(f, lbl, scratch, got, 16u);
        }
    }
}

void p_vk_diag_draw_dump(p_vk_diag_draw_t *dd, const vk_diag_dump_ctx_t *ctx,
                         const char *out_dir, const char *tag) {
    if (!dd || !ctx || !out_dir || !out_dir[0] || !tag || !tag[0]) return;
    uint32_t total = dd->slots[0].count + dd->slots[1].count;
    if (total == 0u) return;
    char dpath[768];
    snprintf(dpath, sizeof(dpath), "%s/draw_slices_%s.txt", out_dir, tag);
    bs_os_file_t *f = bs_os_file_open(dpath, BS_OS_FILE_WRITE_TRUNC);
    if (!f) return;
    uint8_t *scratch = (uint8_t *)bs_mem_host_alloc(dd->mem, DD_MAX_VB_READ, 16u);
    if (scratch) {
        uint32_t idx = 0u;
        for (uint32_t s = 0u; s < 2u; s++) {
            for (uint32_t i = 0u; i < dd->slots[s].count; i++) {
                dd_dump_one_draw(ctx, f, idx++, &dd->slots[s].recs[i], scratch);
            }
        }
        bs_mem_host_free(dd->mem, scratch);
    }
    bs_os_file_printf(f, "DRAW_SLICES_SUMMARY draws=%u filter_pass=%u filter_fs=%u\n",
                      total, dd->filter_pass, dd->filter_fs);
    (void)bs_os_file_close(f);
    (void)bs_mem_zero(dd->mem, dd->slots, sizeof(dd->slots));
}
