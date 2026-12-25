/*
 * Blacksmith/patrons/patron_vk/src/p_vk_cmd_liveness.c
 * Layer-2a leaf module: shared validated command-stream cursor + O(N) per-cmdbuf
 * texture liveness index & MRT-subset coalescing safety check.
 */
#include "p_vk_cmd_liveness.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_abi_maps.h"
#include "p_vk_gfx_pipes.h"
#include "p_vk_renderpass.h"
#include "p_vk_images.h"
#include "p_vk_kit_sync.h"
#include "bs_bellows_mem_ops.h"
#include "bs_nibbler.h"

#include <stddef.h>

#define VK_LIVE_EV_INIT_CAP       8192u
#define VK_LIVE_EV_MAX_CAP        262144u
#define VK_LIVE_STOP_INIT_CAP     128u
#define VK_LIVE_STOP_MAX_CAP      16384u
#define VK_LIVE_DISPATCH_INIT_CAP 64u
#define VK_LIVE_DISPATCH_MAX_CAP  65536u

enum {
    VK_LIVE_EV_READ          = 0u,
    VK_LIVE_EV_CLR_COLOR     = 1u,
    VK_LIVE_EV_CLR_DEPTH     = 2u,
    VK_LIVE_EV_CLR_IMG_COLOR = 3u,
    VK_LIVE_EV_CLR_IMG_DEPTH = 4u
};

typedef struct vk_live_ev {
    uint32_t off;
    uint32_t vtex;
    uint32_t next; /* 1-based next index into live_evs (0 = end) */
    uint8_t  kind;
} vk_live_ev_t;

struct vk_cmd_liveness {
    vk_cmd_liveness_deps_t deps;
    const uint8_t         *base;
    uint32_t               byte_len;
    uint32_t               gen;
    int                    active;
    uint32_t               ev_cnt;
    uint32_t               ev_cap;
    uint32_t               stop_cnt;
    uint32_t               stop_cap;
    uint32_t              *stops;
    uint32_t               disp_cnt;
    uint32_t               disp_cap;
    uint32_t              *disp_offs;
    uint32_t              *slot_gen;
    uint32_t              *head;
    uint32_t              *tail;
    vk_live_ev_t          *evs;
    vk_cmd_liveness_stats_t stats;
};

vk_cmd_liveness_t *vk_cmd_liveness_create(const vk_cmd_liveness_deps_t *deps) {
    if (!deps) return NULL;
    vk_cmd_liveness_t *lv = (vk_cmd_liveness_t *)bs_mem_host_calloc(NULL, 1u, sizeof(vk_cmd_liveness_t));
    if (!lv) return NULL;
    lv->deps = *deps;
    return lv;
}

void vk_cmd_liveness_destroy(vk_cmd_liveness_t *lv) {
    if (!lv) return;
    bs_mem_host_free(NULL, lv->slot_gen);
    bs_mem_host_free(NULL, lv->head);
    bs_mem_host_free(NULL, lv->tail);
    bs_mem_host_free(NULL, lv->evs);
    bs_mem_host_free(NULL, lv->stops);
    bs_mem_host_free(NULL, lv->disp_offs);
    bs_mem_host_free(NULL, lv);
}

void vk_cmd_liveness_get_stats(const vk_cmd_liveness_t *lv, vk_cmd_liveness_stats_t *out) {
    if (!out) return;
    if (!lv) { bs_mem_zero(NULL, out, sizeof(*out)); return; }
    *out = lv->stats;
}

int vk_cmd_liveness_is_active(const vk_cmd_liveness_t *lv) {
    return lv ? lv->active : 0;
}

int vk_cmd_liveness_set_active(vk_cmd_liveness_t *lv, int active) {
    if (!lv) return 0;
    int prev = lv->active;
    lv->active = active ? 1 : 0;
    return prev;
}

static int lv_grow_array(void **ptr, uint32_t *cap, uint32_t init_cap, uint32_t max_cap, size_t elem_sz) {
    uint32_t cur = *cap;
    if (cur >= max_cap) return 0;
    uint32_t next = (cur == 0u) ? init_cap : (cur * 2u);
    if (next < cur || next > max_cap) next = max_cap;
    void *nb = bs_mem_host_realloc(NULL, *ptr, (uint64_t)next * elem_sz, 16u);
    if (!nb) return 0;
    *ptr = nb;
    *cap = next;
    return 1;
}

static uint32_t lv_lower_bound_u32(const uint32_t *arr, uint32_t cnt, uint32_t target) {
    uint32_t lo = 0u, hi = cnt;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < target) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static int lv_push_ev(vk_cmd_liveness_t *lv, uint32_t vtex, uint32_t off, uint8_t kind) {
    if (vtex == 0u) return 1;
    uint32_t root = p_vk_images_root_image(lv->deps.tex, vtex);
    if (root == 0u || root >= VK_MAX_HOST_TEX) return 1;
    uint32_t gen = lv->gen;
    if (lv->slot_gen[root] == gen) {
        uint32_t t = lv->tail[root];
        if (t > 0u && kind == VK_LIVE_EV_READ && lv->evs[t - 1u].kind == VK_LIVE_EV_READ) {
            lv->evs[t - 1u].off = off;
            return 1;
        }
    }
    if (lv->ev_cnt >= lv->ev_cap &&
        !lv_grow_array((void **)&lv->evs, &lv->ev_cap, VK_LIVE_EV_INIT_CAP, VK_LIVE_EV_MAX_CAP, sizeof(vk_live_ev_t))) {
        lv->stats.bail_ev_cap++;
        return 0;
    }
    uint32_t idx = ++lv->ev_cnt; /* 1-based */
    if (lv->ev_cnt > lv->stats.max_ev_cnt) lv->stats.max_ev_cnt = lv->ev_cnt;
    vk_live_ev_t *ev = &lv->evs[idx - 1u];
    ev->off  = off;
    ev->vtex = vtex;
    ev->next = 0u;
    ev->kind = kind;
    if (lv->slot_gen[root] != gen) {
        lv->slot_gen[root] = gen;
        lv->head[root]     = idx;
        lv->tail[root]     = idx;
    } else {
        uint32_t prev = lv->tail[root];
        lv->evs[prev - 1u].next = idx;
        lv->tail[root]          = idx;
    }
    return 1;
}

static int lv_push_stop(vk_cmd_liveness_t *lv, uint32_t off) {
    if (lv->stop_cnt > 0u && lv->stops[lv->stop_cnt - 1u] == off) return 1;
    if (lv->stop_cnt >= lv->stop_cap &&
        !lv_grow_array((void **)&lv->stops, &lv->stop_cap, VK_LIVE_STOP_INIT_CAP, VK_LIVE_STOP_MAX_CAP, sizeof(uint32_t))) {
        lv->stats.bail_stop_cap++;
        return 0;
    }
    lv->stops[lv->stop_cnt++] = off;
    if (lv->stop_cnt > lv->stats.max_stop_cnt) lv->stats.max_stop_cnt = lv->stop_cnt;
    return 1;
}

typedef struct lv_ds_ctx {
    vk_cmd_liveness_t *lv;
    uint32_t           off;
} lv_ds_ctx_t;

static int lv_ds_bind_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    lv_ds_ctx_t *lc = (lv_ds_ctx_t *)user_ctx;
    if (vk_dt_is_texture(b->desc_type)) {
        if (!lv_push_ev(lc->lv, b->slot, lc->off, VK_LIVE_EV_READ)) return 1;
    }
    return 0;
}

static int lv_ensure_tables(vk_cmd_liveness_t *lv) {
    if (lv->slot_gen) return 1;
    lv->slot_gen  = (uint32_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_TEX, sizeof(uint32_t));
    lv->head      = (uint32_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_TEX, sizeof(uint32_t));
    lv->tail      = (uint32_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_TEX, sizeof(uint32_t));
    lv->evs       = (vk_live_ev_t *)bs_mem_host_alloc(NULL, (uint64_t)VK_LIVE_EV_INIT_CAP * sizeof(vk_live_ev_t), 16u);
    lv->stops     = (uint32_t *)bs_mem_host_alloc(NULL, (uint64_t)VK_LIVE_STOP_INIT_CAP * sizeof(uint32_t), 16u);
    lv->disp_offs = (uint32_t *)bs_mem_host_alloc(NULL, (uint64_t)VK_LIVE_DISPATCH_INIT_CAP * sizeof(uint32_t), 16u);
    if (!lv->slot_gen || !lv->head || !lv->tail || !lv->evs || !lv->stops || !lv->disp_offs) {
        bs_mem_host_free(NULL, lv->slot_gen);  lv->slot_gen  = NULL;
        bs_mem_host_free(NULL, lv->head);      lv->head      = NULL;
        bs_mem_host_free(NULL, lv->tail);      lv->tail      = NULL;
        bs_mem_host_free(NULL, lv->evs);       lv->evs       = NULL;
        bs_mem_host_free(NULL, lv->stops);     lv->stops     = NULL;
        bs_mem_host_free(NULL, lv->disp_offs); lv->disp_offs = NULL;
        lv->ev_cap = 0u; lv->stop_cap = 0u; lv->disp_cap = 0u;
        return 0;
    }
    lv->ev_cap   = VK_LIVE_EV_INIT_CAP;
    lv->stop_cap = VK_LIVE_STOP_INIT_CAP;
    lv->disp_cap = VK_LIVE_DISPATCH_INIT_CAP;
    return 1;
}

#define VK_LIVE_EXEC_SEC_MAX_DEPTH 4u

enum {
    LV_CLS_STOP       = 0u, /* Fail-closed default for unlisted/unknown/future opcodes */
    LV_CLS_NONE       = 1u,
    LV_CLS_READ_SLOTS = 2u,
    LV_CLS_BIND_DS    = 3u,
    LV_CLS_DISPATCH   = 4u,
    LV_CLS_CLEAR_IMG  = 5u,
    LV_CLS_BEGIN_PASS = 6u,
    LV_CLS_EXEC_SEC   = 7u
};

/* Fail-closed: zero-filled entries map to LV_CLS_STOP; only proven-safe ops map to LV_CLS_NONE. */
static const uint8_t kLvOpClass[VK_CMD_DRAW_INDIRECT_BYTE_COUNT + 1u] = {
    [VK_CMD_NOP]                           = LV_CLS_NONE,
    [VK_CMD_BEGIN_PASS]                    = LV_CLS_BEGIN_PASS,
    [VK_CMD_END_PASS]                      = LV_CLS_NONE,
    [VK_CMD_BIND_PIPE]                     = LV_CLS_NONE,
    [VK_CMD_SET_VIEWPORT]                  = LV_CLS_NONE,
    [VK_CMD_BIND_VB]                       = LV_CLS_NONE,
    [VK_CMD_BIND_IB]                       = LV_CLS_NONE,
    [VK_CMD_PUSH_CONST]                    = LV_CLS_NONE,
    [VK_CMD_DRAW]                          = LV_CLS_NONE,
    [VK_CMD_DRAW_INDEXED]                  = LV_CLS_NONE,
    [VK_CMD_SET_SCISSOR]                   = LV_CLS_NONE,
    [VK_CMD_BIND_ARG]                      = LV_CLS_READ_SLOTS,
    [VK_CMD_COPY_BUF]                      = LV_CLS_NONE,
    [VK_CMD_COPY_BUF_TO_IMG]               = LV_CLS_READ_SLOTS,
    [VK_CMD_DISPATCH]                      = LV_CLS_DISPATCH,
    [VK_CMD_BARRIER]                       = LV_CLS_NONE,
    [VK_CMD_DRAW_INDEXED_INDIRECT]         = LV_CLS_NONE,
    [VK_CMD_COPY_IMG]                      = LV_CLS_READ_SLOTS,
    [VK_CMD_SET_DYN_STATE]                 = LV_CLS_NONE,
    [VK_CMD_SET_RASTER_STATE]              = LV_CLS_NONE,
    [VK_CMD_COPY_IMG_TO_BUF]               = LV_CLS_READ_SLOTS,
    [VK_CMD_DRAW_INDIRECT]                 = LV_CLS_NONE,
    [VK_CMD_DISPATCH_INDIRECT]             = LV_CLS_DISPATCH,
    [VK_CMD_BLIT_IMG]                      = LV_CLS_READ_SLOTS,
    [VK_CMD_CLEAR_ATT]                     = LV_CLS_NONE,
    [VK_CMD_UPDATE_BUF]                    = LV_CLS_NONE,
    [VK_CMD_DRAW_INDIRECT_COUNT]           = LV_CLS_NONE,
    [VK_CMD_DRAW_INDEXED_INDIRECT_COUNT]   = LV_CLS_NONE,
    [VK_CMD_FILL_BUF]                      = LV_CLS_NONE,
    [VK_CMD_CLEAR_IMG]                     = LV_CLS_CLEAR_IMG,
    [VK_CMD_RESOLVE_IMG]                   = LV_CLS_READ_SLOTS,
    [VK_CMD_BIND_DS_HOST]                  = LV_CLS_BIND_DS,
    [VK_CMD_BEGIN_RP_HOST]                 = LV_CLS_BEGIN_PASS,
    [VK_CMD_NEXT_SUBPASS_HOST]             = LV_CLS_STOP,
    [VK_CMD_END_RP_HOST]                   = LV_CLS_NONE,
    [VK_CMD_BEGIN_RENDERING_HOST]          = LV_CLS_BEGIN_PASS,
    [VK_CMD_PUSH_DESC_HOST]                = LV_CLS_STOP,
    [VK_CMD_SET_RENDERING_LOCS]            = LV_CLS_NONE,
    [VK_CMD_QUERY_OP]                      = LV_CLS_NONE,
    [VK_CMD_EVENT_OP]                      = LV_CLS_NONE,
    [VK_CMD_EXEC_SECONDARY]                = LV_CLS_EXEC_SEC,
    [VK_CMD_DRAW_MESH_TASKS]               = LV_CLS_NONE,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT]      = LV_CLS_NONE,
    [VK_CMD_DRAW_MESH_TASKS_INDIRECT_COUNT] = LV_CLS_NONE,
    [VK_CMD_SET_PASS_EXT]                  = LV_CLS_NONE,
    [VK_CMD_RT_OP]                         = LV_CLS_NONE,
    [VK_CMD_FX_ENCODE]                     = LV_CLS_STOP,
    [VK_CMD_DISPATCH_ML]                   = LV_CLS_STOP,
    [VK_CMD_TRACE_RAYS]                    = LV_CLS_STOP,
    [VK_CMD_TRACE_RAYS_INDIRECT]           = LV_CLS_STOP,
    [VK_CMD_BIND_XFB_BUFS]                 = LV_CLS_NONE,
    [VK_CMD_BEGIN_XFB]                     = LV_CLS_STOP,
    [VK_CMD_END_XFB]                       = LV_CLS_STOP,
    [VK_CMD_DRAW_INDIRECT_BYTE_COUNT]      = LV_CLS_STOP,
};

static uint8_t lv_classify_op(uint16_t op) {
    return (op <= VK_CMD_DRAW_INDIRECT_BYTE_COUNT) ? kLvOpClass[op] : LV_CLS_STOP;
}

static int lv_resolve_sec_cb(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t depth,
                             const uint8_t **out_data, uint32_t *out_len) {
    if (!lv || !ch || depth >= VK_LIVE_EXEC_SEC_MAX_DEPTH || !lv->deps.sync ||
        ch->size < (uint16_t)sizeof(vk_cmd_exec_secondary_t)) {
        return 0;
    }
    const vk_cmd_exec_secondary_t *es = (const vk_cmd_exec_secondary_t *)ch;
    const uint8_t *sdata = NULL;
    uint32_t slen = 0u;
    if (!p_vk_kit_sync_cmdbuf_get_bytes(lv->deps.sync, es->cb_id, &sdata, &slen)) return 0;
    if (!sdata && slen > 0u) return 0;
    *out_data = sdata;
    *out_len  = slen;
    return 1;
}

static uint32_t lv_extract_read_slots(const vk_cmd_hdr_t *ch, uint32_t out_slots[2]) {
    switch (ch->op) {
        case VK_CMD_BIND_ARG: {
            const vk_cmd_bind_arg_t *a = (const vk_cmd_bind_arg_t *)ch;
            if (a->arg_kind != BS_CORE_ARG_TEXTURE) return 0u;
            out_slots[0] = a->slot;
            return 1u;
        }
        case VK_CMD_COPY_BUF_TO_IMG:
            out_slots[0] = ((const vk_cmd_copy_buf_to_img_t *)ch)->dst_slot;
            return 1u;
        case VK_CMD_COPY_IMG: {
            const vk_cmd_copy_img_t *ci = (const vk_cmd_copy_img_t *)ch;
            out_slots[0] = ci->src_slot; out_slots[1] = ci->dst_slot;
            return 2u;
        }
        case VK_CMD_COPY_IMG_TO_BUF:
            out_slots[0] = ((const vk_cmd_copy_img_to_buf_t *)ch)->src_slot;
            return 1u;
        case VK_CMD_BLIT_IMG: {
            const vk_cmd_blit_img_t *bi = (const vk_cmd_blit_img_t *)ch;
            out_slots[0] = bi->src_slot; out_slots[1] = bi->dst_slot;
            return 2u;
        }
        case VK_CMD_RESOLVE_IMG: {
            const vk_cmd_resolve_img_t *ri = (const vk_cmd_resolve_img_t *)ch;
            out_slots[0] = ri->src_slot; out_slots[1] = ri->dst_slot;
            return 2u;
        }
        default:
            return 0u;
    }
}

static int lv_build_begin_pass(vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t p) {
    vk_cmd_begin_pass_t bp_tmp;
    const vk_cmd_begin_pass_t *bp = p_vk_renderpass_decode_begin_pass(lv->deps.rp, ch, &bp_tmp);
    if (!bp) return lv_push_stop(lv, p);
    vk_pass_ops_decoded_t ops;
    vk_cmd_decode_pass_ops(bp, &ops);
    if (bp->depth_slot != 0u) {
        int s_clr = (!ops.stencil_valid || ops.stencil_clears);
        uint8_t k = (ops.depth_clears && s_clr) ? VK_LIVE_EV_CLR_DEPTH : VK_LIVE_EV_READ;
        if (!lv_push_ev(lv, bp->depth_slot, p, k)) return 0;
    }
    if (bp->color_slot != 0u) {
        uint8_t k = ops.color_clears ? VK_LIVE_EV_CLR_COLOR : VK_LIVE_EV_READ;
        if (!lv_push_ev(lv, bp->color_slot, p, k)) return 0;
    }
    if (bp->resolve_slot != 0u && !lv_push_ev(lv, bp->resolve_slot, p, VK_LIVE_EV_READ)) return 0;
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (bp->extra_colors[ei].tex_slot != 0u) {
            uint8_t k = (bp->extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR)
                            ? VK_LIVE_EV_CLR_COLOR : VK_LIVE_EV_READ;
            if (!lv_push_ev(lv, bp->extra_colors[ei].tex_slot, p, k)) return 0;
        }
        if (bp->extra_colors[ei].resolve_tex_slot != 0u &&
            !lv_push_ev(lv, bp->extra_colors[ei].resolve_tex_slot, p, VK_LIVE_EV_READ)) return 0;
    }
    return 1;
}

static int lv_build_step(vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t p, uint32_t depth);

static int lv_build_exec_sec(vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t p, uint32_t depth) {
    const uint8_t *sdata = NULL;
    uint32_t slen = 0u;
    if (!lv_resolve_sec_cb(lv, ch, depth, &sdata, &slen)) return lv_push_stop(lv, p);
    vk_cmd_iter_t sit;
    vk_cmd_iter_init(&sit, sdata, 0u, slen);
    const vk_cmd_hdr_t *sch = NULL;
    while ((sch = vk_cmd_iter_next(&sit, NULL)) != NULL) {
        if (!lv_build_step(lv, sch, p, depth + 1u)) return 0;
    }
    return 1;
}

static int lv_build_step(vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t p, uint32_t depth) {
    uint8_t cls = lv_classify_op(ch->op);
    if (cls == LV_CLS_NONE) return 1;
    if (cls == LV_CLS_EXEC_SEC) return lv_build_exec_sec(lv, ch, p, depth);
    switch (cls) {
        case LV_CLS_READ_SLOTS: {
            uint32_t rs[2];
            uint32_t n = lv_extract_read_slots(ch, rs);
            for (uint32_t i = 0u; i < n; i++) {
                if (!lv_push_ev(lv, rs[i], p, VK_LIVE_EV_READ)) return 0;
            }
            return 1;
        }
        case LV_CLS_BIND_DS: {
            const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
            uint32_t sid_tmp = 0u, sc = 0u;
            const uint32_t *sids = NULL;
            p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, NULL, NULL);
            for (uint32_t si = 0u; si < sc; si++) {
                uint32_t ds_id = sids[si];
                if (ds_id == 0u) continue;
                if (ds_id == 0xFFFFFFFFu || p_vk_descriptors_ds_is_bindless(lv->deps.desc, ds_id)) {
                    if (!lv_push_stop(lv, p)) return 0;
                    continue;
                }
                lv_ds_ctx_t lc = { lv, p };
                if (p_vk_descriptors_ds_for_each_tex_binding(lv->deps.desc, ds_id, lv_ds_bind_cb, &lc)) return 0;
            }
            return 1;
        }
        case LV_CLS_STOP:
            return lv_push_stop(lv, p);
        case LV_CLS_DISPATCH:
            if (lv->disp_cnt >= lv->disp_cap &&
                !lv_grow_array((void **)&lv->disp_offs, &lv->disp_cap,
                               VK_LIVE_DISPATCH_INIT_CAP, VK_LIVE_DISPATCH_MAX_CAP, sizeof(uint32_t))) {
                lv->stats.bail_disp_cap++;
                return 0;
            }
            lv->disp_offs[lv->disp_cnt++] = p;
            if (lv->disp_cnt > lv->stats.max_disp_cnt) lv->stats.max_disp_cnt = lv->disp_cnt;
            return 1;
        case LV_CLS_CLEAR_IMG: {
            const vk_cmd_clear_img_t *ci = (const vk_cmd_clear_img_t *)ch;
            uint8_t k = ci->is_depth ? VK_LIVE_EV_CLR_IMG_DEPTH : VK_LIVE_EV_CLR_IMG_COLOR;
            return lv_push_ev(lv, ci->img_slot, p, k);
        }
        case LV_CLS_BEGIN_PASS:
            return lv_build_begin_pass(lv, ch, p);
        default:
            return lv_push_stop(lv, p);
    }
}

void vk_cmd_liveness_build(vk_cmd_liveness_t *lv, const uint8_t *base, uint32_t byte_len) {
    if (!lv) return;
    lv->active = 0;
    lv->stats.builds_total++;
    if (!base || byte_len < 128u) {
        lv->stats.bail_short_stream++;
        return;
    }
    uint64_t t0 = bs_nibbler_station_begin(lv->deps.nibbler);
    if (!lv_ensure_tables(lv)) return;
    if (++lv->gen == 0u) {
        bs_mem_zero(NULL, lv->slot_gen, VK_MAX_HOST_TEX * sizeof(uint32_t));
        lv->gen = 1u;
    }
    lv->base     = base;
    lv->byte_len = byte_len;
    lv->ev_cnt   = 0u;
    lv->stop_cnt = 0u;
    lv->disp_cnt = 0u;

    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, base, 0u, byte_len);
    uint32_t p = 0u;
    const vk_cmd_hdr_t *ch = NULL;
    while ((ch = vk_cmd_iter_next(&it, &p)) != NULL) {
        if (!lv_build_step(lv, ch, p, 0u)) {
            bs_nibbler_station_end(lv->deps.nibbler, "subsys.vk", "vk_liveness", 2000u, t0, byte_len, lv->ev_cnt, __func__);
            return;
        }
    }
    lv->active = 1;
    lv->stats.builds_ok++;
    bs_nibbler_station_end(lv->deps.nibbler, "subsys.vk", "vk_liveness", 2000u, t0, byte_len, lv->ev_cnt, __func__);
}

static uint32_t lv_next_stop(const vk_cmd_liveness_t *lv, uint32_t after_off) {
    if (!lv->stops || lv->stop_cnt == 0u) return 0xFFFFFFFFu;
    uint32_t idx = lv_lower_bound_u32(lv->stops, lv->stop_cnt, after_off);
    return (idx < lv->stop_cnt) ? lv->stops[idx] : 0xFFFFFFFFu;
}

static int lv_bound_ds_uses_tex(const vk_cmd_liveness_t *lv, uint32_t log_slot,
                                const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    for (uint32_t si = 0u; si < 8u; si++) {
        if ((bound_comp_ds && bound_comp_ds[si] != 0u &&
             p_vk_descriptors_ds_uses_tex(lv->deps.desc, bound_comp_ds[si], log_slot)) ||
            (bound_ds && bound_ds[si] != 0u &&
             p_vk_descriptors_ds_uses_tex(lv->deps.desc, bound_ds[si], log_slot))) {
            return 1;
        }
    }
    return 0;
}

static uint32_t lv_clamp_stop_by_dispatches(const vk_cmd_liveness_t *lv, uint32_t after_off,
                                            uint32_t stop_off, uint32_t log_slot,
                                            const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    if (!__builtin_expect(lv->disp_cnt > 0u && lv->disp_offs != NULL, 0)) return stop_off;
    uint32_t idx = lv_lower_bound_u32(lv->disp_offs, lv->disp_cnt, after_off);
    if (idx < lv->disp_cnt && lv->disp_offs[idx] < stop_off) {
        if (lv_bound_ds_uses_tex(lv, log_slot, bound_ds, bound_comp_ds)) {
            return lv->disp_offs[idx];
        }
    }
    return stop_off;
}

static int lv_overwritten_pass_step(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot) {
    vk_cmd_begin_pass_t bp_tmp;
    const vk_cmd_begin_pass_t *bp = p_vk_renderpass_decode_begin_pass(lv->deps.rp, ch, &bp_tmp);
    if (!bp) return 0;
    vk_pass_ops_decoded_t ops;
    vk_cmd_decode_pass_ops(bp, &ops);
    if (p_vk_images_same_image(lv->deps.tex, bp->depth_slot, log_slot)) {
        int s_clr = (!ops.stencil_valid || ops.stencil_clears);
        return (ops.depth_clears && s_clr && p_vk_images_covers_subresource(lv->deps.tex, bp->depth_slot, log_slot)) ? 1 : 0;
    }
    if (p_vk_images_same_image(lv->deps.tex, bp->color_slot, log_slot)) {
        if (!ops.color_clears) return 0;
        if (p_vk_images_covers_subresource(lv->deps.tex, bp->color_slot, log_slot)) return 1;
    }
    if (p_vk_images_same_image(lv->deps.tex, bp->resolve_slot, log_slot)) return 0;
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (p_vk_images_same_image(lv->deps.tex, bp->extra_colors[ei].resolve_tex_slot, log_slot)) return 0;
        if (p_vk_images_same_image(lv->deps.tex, bp->extra_colors[ei].tex_slot, log_slot)) {
            if (bp->extra_colors[ei].load_action != BS_CORE_LOAD_CLEAR) return 0;
            if (p_vk_images_covers_subresource(lv->deps.tex, bp->extra_colors[ei].tex_slot, log_slot)) return 1;
        }
    }
    return -1;
}

static int lv_overwritten_step(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8], uint32_t depth);

static int lv_overwritten_exec_sec(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot,
                                   const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8], uint32_t depth) {
    const uint8_t *sdata = NULL;
    uint32_t slen = 0u;
    if (!lv_resolve_sec_cb(lv, ch, depth, &sdata, &slen)) return 0;
    vk_cmd_iter_t sit;
    vk_cmd_iter_init(&sit, sdata, 0u, slen);
    const vk_cmd_hdr_t *sch = NULL;
    while ((sch = vk_cmd_iter_next(&sit, NULL)) != NULL) {
        int r = lv_overwritten_step(lv, sch, log_slot, bound_ds, bound_comp_ds, depth + 1u);
        if (r >= 0) return r;
    }
    return -1;
}

static int lv_overwritten_step(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8], uint32_t depth) {
    uint8_t cls = lv_classify_op(ch->op);
    if (cls == LV_CLS_NONE) return -1;
    if (cls == LV_CLS_EXEC_SEC) return lv_overwritten_exec_sec(lv, ch, log_slot, bound_ds, bound_comp_ds, depth);
    switch (cls) {
        case LV_CLS_READ_SLOTS: {
            uint32_t rs[2];
            uint32_t n = lv_extract_read_slots(ch, rs);
            for (uint32_t i = 0u; i < n; i++) {
                if (p_vk_images_same_image(lv->deps.tex, rs[i], log_slot)) return 0;
            }
            return -1;
        }
        case LV_CLS_BIND_DS: {
            const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
            uint32_t sid_tmp = 0u, sc = 0u;
            const uint32_t *sids = NULL;
            p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, NULL, NULL);
            for (uint32_t si = 0u; si < sc; si++) {
                if (p_vk_descriptors_ds_uses_tex(lv->deps.desc, sids[si], log_slot)) return 0;
            }
            return -1;
        }
        case LV_CLS_STOP:
            return 0;
        case LV_CLS_DISPATCH:
            return lv_bound_ds_uses_tex(lv, log_slot, bound_ds, bound_comp_ds) ? 0 : -1;
        case LV_CLS_CLEAR_IMG: {
            const vk_cmd_clear_img_t *ci = (const vk_cmd_clear_img_t *)ch;
            return (p_vk_images_covers_subresource(lv->deps.tex, ci->img_slot, log_slot) && ci->is_depth) ? 1 : -1;
        }
        case LV_CLS_BEGIN_PASS:
            return lv_overwritten_pass_step(lv, ch, log_slot);
        default:
            return 0;
    }
}

int vk_cmd_liveness_overwritten_before_read(const vk_cmd_liveness_t *lv, const uint8_t *base,
                                            uint32_t after_off, uint32_t byte_len, uint32_t log_slot,
                                            const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    if (!lv) return 0;
    if (__builtin_expect(lv->active && lv->base == base && lv->byte_len == byte_len, 1)) {
        uint32_t root = p_vk_images_root_image(lv->deps.tex, log_slot);
        if (root > 0u && root < VK_MAX_HOST_TEX) {
            if (lv->slot_gen[root] != lv->gen) return 0;
            uint32_t stop_off = lv_clamp_stop_by_dispatches(
                lv, after_off, lv_next_stop(lv, after_off), log_slot, bound_ds, bound_comp_ds);
            uint32_t idx = lv->head[root];
            while (idx > 0u) {
                const vk_live_ev_t *ev = &lv->evs[idx - 1u];
                idx = ev->next;
                if (ev->off < after_off) continue;
                if (ev->off >= stop_off) return 0;
                if (ev->kind == VK_LIVE_EV_READ) return 0;
                if (ev->kind == VK_LIVE_EV_CLR_DEPTH) {
                    return p_vk_images_covers_subresource(lv->deps.tex, ev->vtex, log_slot) ? 1 : 0;
                }
                if (ev->kind == VK_LIVE_EV_CLR_COLOR || ev->kind == VK_LIVE_EV_CLR_IMG_DEPTH) {
                    if (p_vk_images_covers_subresource(lv->deps.tex, ev->vtex, log_slot)) return 1;
                }
            }
            return 0;
        }
    }
    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, base, after_off, byte_len);
    const vk_cmd_hdr_t *ch = NULL;
    while ((ch = vk_cmd_iter_next(&it, NULL)) != NULL) {
        int r = lv_overwritten_step(lv, ch, log_slot, bound_ds, bound_comp_ds, 0u);
        if (r >= 0) return r;
    }
    return 0;
}

static int lv_used_later_pass_step(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot) {
    vk_cmd_begin_pass_t bp_tmp;
    const vk_cmd_begin_pass_t *bp = p_vk_renderpass_decode_begin_pass(lv->deps.rp, ch, &bp_tmp);
    if (!bp) return 1;
    if (p_vk_images_same_image(lv->deps.tex, bp->color_slot, log_slot)) {
        if (!(bp->color_load == BS_CORE_LOAD_CLEAR || (bp->color_load == 0xFFu && bp->clear_color))) return 1;
        if (p_vk_images_covers_subresource(lv->deps.tex, bp->color_slot, log_slot)) return 0;
    }
    if (p_vk_images_same_image(lv->deps.tex, bp->depth_slot, log_slot) ||
        p_vk_images_same_image(lv->deps.tex, bp->resolve_slot, log_slot)) return 1;
    for (uint32_t ei = 0u; ei < bp->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
        if (p_vk_images_same_image(lv->deps.tex, bp->extra_colors[ei].resolve_tex_slot, log_slot)) return 1;
        if (p_vk_images_same_image(lv->deps.tex, bp->extra_colors[ei].tex_slot, log_slot)) {
            if (bp->extra_colors[ei].load_action != BS_CORE_LOAD_CLEAR) return 1;
            if (p_vk_images_covers_subresource(lv->deps.tex, bp->extra_colors[ei].tex_slot, log_slot)) return 0;
        }
    }
    return -1;
}

static int lv_used_later_step(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot,
                              const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8], uint32_t depth);

static int lv_used_later_exec_sec(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot,
                                  const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8], uint32_t depth) {
    const uint8_t *sdata = NULL;
    uint32_t slen = 0u;
    if (!lv_resolve_sec_cb(lv, ch, depth, &sdata, &slen)) return 1;
    vk_cmd_iter_t sit;
    vk_cmd_iter_init(&sit, sdata, 0u, slen);
    const vk_cmd_hdr_t *sch = NULL;
    while ((sch = vk_cmd_iter_next(&sit, NULL)) != NULL) {
        int r = lv_used_later_step(lv, sch, log_slot, bound_ds, bound_comp_ds, depth + 1u);
        if (r >= 0) return r;
    }
    return -1;
}

static int lv_used_later_step(const vk_cmd_liveness_t *lv, const vk_cmd_hdr_t *ch, uint32_t log_slot,
                              const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8], uint32_t depth) {
    uint8_t cls = lv_classify_op(ch->op);
    if (cls == LV_CLS_NONE) return -1;
    if (cls == LV_CLS_EXEC_SEC) return lv_used_later_exec_sec(lv, ch, log_slot, bound_ds, bound_comp_ds, depth);
    switch (cls) {
        case LV_CLS_READ_SLOTS: {
            uint32_t rs[2];
            uint32_t n = lv_extract_read_slots(ch, rs);
            for (uint32_t i = 0u; i < n; i++) {
                if (p_vk_images_same_image(lv->deps.tex, rs[i], log_slot)) return 1;
            }
            return -1;
        }
        case LV_CLS_BIND_DS: {
            const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
            uint32_t sid_tmp = 0u, sc = 0u;
            const uint32_t *sids = NULL;
            p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, NULL, NULL);
            for (uint32_t si = 0u; si < sc; si++) {
                if (p_vk_descriptors_ds_uses_tex(lv->deps.desc, sids[si], log_slot)) return 1;
            }
            return -1;
        }
        case LV_CLS_STOP:
            return 1;
        case LV_CLS_DISPATCH:
            return lv_bound_ds_uses_tex(lv, log_slot, bound_ds, bound_comp_ds) ? 1 : -1;
        case LV_CLS_CLEAR_IMG: {
            const vk_cmd_clear_img_t *ci = (const vk_cmd_clear_img_t *)ch;
            return p_vk_images_covers_subresource(lv->deps.tex, ci->img_slot, log_slot) ? 0 : -1;
        }
        case LV_CLS_BEGIN_PASS:
            return lv_used_later_pass_step(lv, ch, log_slot);
        default:
            return 1;
    }
}

int vk_cmd_liveness_used_later(const vk_cmd_liveness_t *lv, const uint8_t *base,
                               uint32_t after_off, uint32_t byte_len, uint32_t log_slot,
                               const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]) {
    if (!lv) return 1;
    if (__builtin_expect(lv->active && lv->base == base && lv->byte_len == byte_len, 1)) {
        uint32_t root = p_vk_images_root_image(lv->deps.tex, log_slot);
        if (root > 0u && root < VK_MAX_HOST_TEX) {
            uint32_t stop_off = lv_clamp_stop_by_dispatches(
                lv, after_off, lv_next_stop(lv, after_off), log_slot, bound_ds, bound_comp_ds);
            if (lv->slot_gen[root] == lv->gen) {
                uint32_t idx = lv->head[root];
                while (idx > 0u) {
                    const vk_live_ev_t *ev = &lv->evs[idx - 1u];
                    idx = ev->next;
                    if (ev->off < after_off) continue;
                    if (ev->off >= stop_off) return 1;
                    if (ev->kind == VK_LIVE_EV_READ || ev->kind == VK_LIVE_EV_CLR_DEPTH) return 1;
                    if (ev->kind == VK_LIVE_EV_CLR_COLOR ||
                        ev->kind == VK_LIVE_EV_CLR_IMG_COLOR ||
                        ev->kind == VK_LIVE_EV_CLR_IMG_DEPTH) {
                        if (p_vk_images_covers_subresource(lv->deps.tex, ev->vtex, log_slot)) return 0;
                    }
                }
            }
            return (stop_off < byte_len) ? 1 : 0;
        }
    }
    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, base, after_off, byte_len);
    const vk_cmd_hdr_t *ch = NULL;
    while ((ch = vk_cmd_iter_next(&it, NULL)) != NULL) {
        int r = lv_used_later_step(lv, ch, log_slot, bound_ds, bound_comp_ds, 0u);
        if (r >= 0) return r;
    }
    return 0;
}

int vk_cmd_liveness_vtex_dead_after(const vk_cmd_liveness_t *lv, uint32_t vtex, uint32_t end_off) {
    if (!lv || !lv->active || vtex == 0u) return 0;
    if (lv_next_stop(lv, end_off) != 0xFFFFFFFFu) return 0;
    uint32_t root = p_vk_images_root_image(lv->deps.tex, vtex);
    if (root == 0u || root >= VK_MAX_HOST_TEX) return 0;
    if (lv->slot_gen[root] != lv->gen) return 1;
    uint32_t idx = lv->head[root];
    while (idx > 0u) {
        const vk_live_ev_t *ev = &lv->evs[idx - 1u];
        idx = ev->next;
        if (ev->off < end_off) continue;
        if (ev->kind == VK_LIVE_EV_READ) return 0;
    }
    return 1;
}

static int lv_mrt_subset_scan(const vk_cmd_liveness_t *lv, const uint8_t *base,
                              uint32_t start_off, uint32_t byte_len,
                              const uint32_t *sup_slots, uint32_t sup_cnt, uint32_t depth) {
    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, base, start_off, byte_len);
    const vk_cmd_hdr_t *ch = NULL;
    while ((ch = vk_cmd_iter_next(&it, NULL)) != NULL) {
        if (ch->op == VK_CMD_END_PASS || ch->op == VK_CMD_END_RP_HOST) return (depth == 0u) ? 1 : 0;
        if (ch->op == VK_CMD_CLEAR_ATT || ch->op == VK_CMD_NEXT_SUBPASS_HOST) return 0;
        if (ch->op == VK_CMD_EXEC_SECONDARY) {
            const uint8_t *sdata = NULL;
            uint32_t slen = 0u;
            if (!lv_resolve_sec_cb(lv, ch, depth, &sdata, &slen)) return 0;
            if (lv_mrt_subset_scan(lv, sdata, 0u, slen, sup_slots, sup_cnt, depth + 1u) == 0) return 0;
            continue;
        }
        if (ch->op == VK_CMD_BIND_PIPE) {
            const vk_cmd_bind_pipe_t *bp = (const vk_cmd_bind_pipe_t *)ch;
            if (!bp->is_compute && !p_vk_gfx_pipes_gpso_has_template(lv->deps.pso, bp->pso_slot)) return 0;
        } else if (ch->op == VK_CMD_BIND_ARG) {
            const vk_cmd_bind_arg_t *a = (const vk_cmd_bind_arg_t *)ch;
            if (a->arg_kind == BS_CORE_ARG_TEXTURE && a->slot != 0u) {
                for (uint32_t i = 0u; i < sup_cnt; i++) {
                    if (sup_slots[i] != 0u && a->slot == sup_slots[i]) return 0;
                }
            }
        } else if (ch->op == VK_CMD_BIND_DS_HOST) {
            const vk_cmd_bind_ds_host_t *dh = (const vk_cmd_bind_ds_host_t *)ch;
            uint32_t sid_tmp = 0u, sc = 0u;
            const uint32_t *sids = NULL;
            p_vk_descriptors_unpack_bind_ds(dh, ch->size, &sid_tmp, &sids, &sc, NULL, NULL);
            for (uint32_t si = 0u; si < sc; si++) {
                if (sids[si] == 0xFFFFFFFFu || p_vk_descriptors_ds_is_bindless(lv->deps.desc, sids[si])) return 0;
                for (uint32_t i = 0u; i < sup_cnt; i++) {
                    if (sup_slots[i] != 0u &&
                        p_vk_descriptors_ds_uses_tex(lv->deps.desc, sids[si], sup_slots[i])) return 0;
                }
            }
        } else if (ch->op == VK_CMD_PUSH_DESC_HOST) {
            return 0;
        }
    }
    return (depth == 0u) ? 0 : -1;
}

int vk_cmd_liveness_can_coalesce_mrt_subset(const vk_cmd_liveness_t *lv, const uint8_t *base,
                                            uint32_t start_off, uint32_t byte_len, int strict_sync,
                                            const uint32_t *sup_slots, uint32_t sup_cnt) {
    if (!lv || strict_sync) return 0;
    return (lv_mrt_subset_scan(lv, base, start_off, byte_len, sup_slots, sup_cnt, 0u) == 1) ? 1 : 0;
}
