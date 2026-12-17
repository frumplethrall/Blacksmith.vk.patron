/*
 * Blacksmith/patrons/patron_vk/src/p_vk_bindless.c
 * Layer-1b-leaf opaque deep module owning isolated per-(ds_id, slice) Vulkan
 * bindless texture indirection tables (8-byte header {max_valid_idx, 0} + u32
 * core_slot[cap_elems]), O(D) dirty-pair Tongs batch flushes, O(1) reverse
 * texture-retarget index across all descriptor sets, and Core bindless activation.
 *
 * Pure C23 — ZERO Core/Metal/OS headers, ZERO mutable globals.
 */
#include "p_vk_bindless.h"
#include "p_vk_descriptors.h"
#include "p_vk_images.h"
#include "p_vk_internal.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_binding_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_nibbler.h"
#include "bs_tongs.h"

#include <stddef.h>

#define BL_MIN_CAP_ELEMS  64u
#define BL_INIT_MAX_ELEMS 1024u
#define BL_HDR_BYTES      8u

typedef struct bl_table {
    uint32_t         ds_id;
    uint32_t         slice;
    uint32_t         cap_elems;
    uint32_t         n_dirty_w;
    bs_buf_id        buf_id;
    uint32_t        *map;
    uint32_t        *vtex;
    uint32_t        *ref_node;
    uint64_t        *dirty_bits;
    uint32_t         dirty_any;
    uint32_t         hi_elem;
    uint32_t         in_dirty_list;
    struct bl_table *ds_next;
    struct bl_table *all_prev;
    struct bl_table *all_next;
    struct bl_table *dirty_prev;
    struct bl_table *dirty_next;
} bl_table_t;

typedef struct bl_ref_node {
    bl_table_t *tbl;
    uint32_t    elem;
    uint32_t    prev;
    uint32_t    next;
} bl_ref_node_t;

struct p_vk_bindless {
    p_vk_bindless_deps_t deps;
    bs_mem_t            *mem;
    bs_lock_t            boot_lock;
    uint32_t             booted;
    uint8_t              core_ready;
    bl_table_t         **ds_heads;
    bl_table_t          *all_head;
    bl_table_t          *dirty_head;
    uint32_t            *vtex_head;
    bl_ref_node_t       *refs;
    uint32_t             ref_cap;
    uint32_t             ref_used;
    uint32_t             free_ref_head;
    uint32_t             dirty_any;
};

static inline uint32_t bl_norm_cap(uint32_t want) {
    if (want < BL_MIN_CAP_ELEMS) want = BL_MIN_CAP_ELEMS;
    if (want > VK_BINDLESS_SLICE_ELEMS) want = VK_BINDLESS_SLICE_ELEMS;
    return (want + 1u) & ~1u;
}

static uint32_t bl_pick_grow_cap(uint32_t cur_cap, uint32_t min_need, uint32_t max_lim) {
    uint32_t lim = bl_norm_cap(max_lim);
    uint32_t cap = cur_cap ? (cur_cap * 2u) : BL_INIT_MAX_ELEMS;
    while (cap < min_need && cap < lim) {
        cap = (cap <= lim / 2u) ? (cap * 2u) : lim;
    }
    if (cap > lim) cap = lim;
    return bl_norm_cap(cap);
}

static inline uint64_t bl_frame_n(const p_vk_bindless_t *bl) {
    return (bl && bl->deps.get_frame_n) ? bl->deps.get_frame_n(bl->deps.cb_ctx) : 0ull;
}

static inline uint32_t bl_core_idx(const p_vk_bindless_t *bl, uint32_t ps) {
    bs_tex_id tid = (bl && bl->deps.tex && ps != 0u)
                        ? p_vk_images_resolve_id(bl->deps.tex, ps, 0u)
                        : (bs_tex_id){ 0ull };
    return BS_TEX_ID_IS_VALID(tid) ? (uint32_t)(tid.raw & 0xFFFFFFFFull) : 0u;
}

static bl_table_t *bl_find_tbl(const p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice) {
    if (!bl || !bl->ds_heads || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return NULL;
    for (bl_table_t *t = bl->ds_heads[ds_id]; t != NULL; t = t->ds_next) {
        if (t->slice == slice) return t;
    }
    return NULL;
}

static void bl_dirty_link(p_vk_bindless_t *bl, bl_table_t *tbl) {
    if (!bl || !tbl || tbl->in_dirty_list) return;
    tbl->in_dirty_list = 1u;
    tbl->dirty_prev    = NULL;
    tbl->dirty_next    = bl->dirty_head;
    if (bl->dirty_head) bl->dirty_head->dirty_prev = tbl;
    bl->dirty_head = tbl;
    bl->dirty_any  = 1u;
}

static void bl_dirty_unlink(p_vk_bindless_t *bl, bl_table_t *tbl) {
    if (!bl || !tbl || !tbl->in_dirty_list) return;
    if (tbl->dirty_prev) tbl->dirty_prev->dirty_next = tbl->dirty_next;
    else                 bl->dirty_head              = tbl->dirty_next;
    if (tbl->dirty_next) tbl->dirty_next->dirty_prev = tbl->dirty_prev;
    tbl->dirty_prev = tbl->dirty_next = NULL;
    tbl->in_dirty_list = 0u;
    if (!bl->dirty_head) bl->dirty_any = 0u;
}

static void bl_tbl_set(p_vk_bindless_t *bl, bl_table_t *tbl, uint32_t elem, uint32_t slot) {
    if (!bl || !tbl || !tbl->map || !tbl->dirty_bits || elem >= tbl->cap_elems) return;
    if (tbl->map[elem] == slot) return;
    tbl->map[elem] = slot;
    uint32_t pair = elem >> 1;
    tbl->dirty_bits[pair >> 6] |= (1ull << (pair & 63u));
    tbl->dirty_any = 1u;
    bl_dirty_link(bl, tbl);
}

static uint32_t bl_ref_alloc(p_vk_bindless_t *bl) {
    if (bl->free_ref_head != 0u) {
        uint32_t idx = bl->free_ref_head;
        bl->free_ref_head = bl->refs[idx].next;
        return idx;
    }
    if (bl->ref_used + 1u >= bl->ref_cap) {
        uint32_t ncap = bl->ref_cap ? bl->ref_cap * 2u : 1024u;
        bl_ref_node_t *nr = (bl_ref_node_t *)bs_mem_host_realloc(
            bl->mem, bl->refs, (uint64_t)ncap * sizeof(*nr), 16u);
        if (!nr) return 0u;
        bl->refs    = nr;
        bl->ref_cap = ncap;
        if (bl->ref_used == 0u) bl->ref_used = 1u; /* slot 0 reserved as null sentinel */
    }
    return bl->ref_used++;
}

static void bl_ref_unlink(p_vk_bindless_t *bl, bl_table_t *tbl, uint32_t elem, int notify_img) {
    if (!bl || !tbl || !tbl->vtex || !tbl->ref_node || elem >= tbl->cap_elems) return;
    uint32_t vid = tbl->vtex[elem];
    uint32_t idx = tbl->ref_node[elem];
    tbl->vtex[elem]     = 0u;
    tbl->ref_node[elem] = 0u;
    if (idx != 0u && idx < bl->ref_cap && vid > 0u && vid < VK_MAX_HOST_TEX) {
        uint32_t pv = bl->refs[idx].prev;
        uint32_t nx = bl->refs[idx].next;
        if (pv != 0u) bl->refs[pv].next = nx;
        else if (bl->vtex_head[vid] == idx) bl->vtex_head[vid] = nx;
        if (nx != 0u) bl->refs[nx].prev = pv;
        bl->refs[idx].tbl  = NULL;
        bl->refs[idx].prev = 0u;
        bl->refs[idx].next = bl->free_ref_head;
        bl->free_ref_head  = idx;
    }
    if (notify_img && vid > 0u && bl->deps.tex) {
        p_vk_images_bindless_ref(bl->deps.tex, vid, -1, elem);
    }
}

static void bl_ref_link(p_vk_bindless_t *bl, bl_table_t *tbl, uint32_t elem, uint32_t canon_vid) {
    if (!bl || !tbl || !tbl->vtex || !tbl->ref_node || elem >= tbl->cap_elems ||
        canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX) {
        return;
    }
    uint32_t idx = bl_ref_alloc(bl);
    tbl->vtex[elem]     = canon_vid;
    tbl->ref_node[elem] = idx;
    if (idx != 0u) {
        uint32_t old_head = bl->vtex_head[canon_vid];
        bl->refs[idx] = (bl_ref_node_t){ tbl, elem, 0u, old_head };
        if (old_head != 0u) bl->refs[old_head].prev = idx;
        bl->vtex_head[canon_vid] = idx;
    }
    if (bl->deps.tex) p_vk_images_bindless_ref(bl->deps.tex, canon_vid, +1, elem);
}

static void bl_ensure_core_ready(p_vk_bindless_t *bl) {
    if (!bl) return;
    if (!__atomic_load_n(&bl->core_ready, __ATOMIC_ACQUIRE)) (void)p_vk_bindless_boot_gpu(bl);
}

static int bl_tbl_grow(p_vk_bindless_t *bl, bl_table_t *tbl, uint32_t min_need, uint32_t max_lim) {
    if (!bl || !tbl || !bl->deps.tongs || !bl->deps.tongs_vt || min_need <= tbl->cap_elems) return 0;
    uint32_t ncap    = bl_pick_grow_cap(tbl->cap_elems, min_need, max_lim);
    uint32_t n_pairs = ncap >> 1;
    uint32_t n_dw    = (n_pairs + 63u) >> 6;
    uint32_t *nmap   = (uint32_t *)bs_mem_host_calloc(bl->mem, ncap, sizeof(uint32_t));
    uint32_t *nvtex  = (uint32_t *)bs_mem_host_calloc(bl->mem, ncap, sizeof(uint32_t));
    uint32_t *nref   = (uint32_t *)bs_mem_host_calloc(bl->mem, ncap, sizeof(uint32_t));
    uint64_t *ndirty = (uint64_t *)bs_mem_host_calloc(bl->mem, n_dw, sizeof(uint64_t));
    bs_buf_id nbid   = { 0ull };
    int rc = (nmap && nvtex && nref && ndirty)
                 ? bl->deps.tongs_vt->table_create(bl->deps.tongs, 1u + n_pairs,
                                                   BS_TONGS_TABLE_FLAG_ZERO_FILL, &nbid)
                 : BS_TONGS_ERR_NOMEM;
    if (rc != BS_TONGS_OK || !BS_BUF_ID_IS_VALID(nbid)) {
        bs_mem_host_free(bl->mem, nmap);
        bs_mem_host_free(bl->mem, nvtex);
        bs_mem_host_free(bl->mem, nref);
        bs_mem_host_free(bl->mem, ndirty);
        return 0;
    }
    bs_mem_copy(bl->mem, nmap,  (uint64_t)ncap * sizeof(uint32_t), tbl->map,      (uint64_t)tbl->cap_elems * sizeof(uint32_t));
    bs_mem_copy(bl->mem, nvtex, (uint64_t)ncap * sizeof(uint32_t), tbl->vtex,     (uint64_t)tbl->cap_elems * sizeof(uint32_t));
    bs_mem_copy(bl->mem, nref,  (uint64_t)ncap * sizeof(uint32_t), tbl->ref_node, (uint64_t)tbl->cap_elems * sizeof(uint32_t));
    bs_tongs_entry_t hdr = { BS_TONGS_KIND_RAW_U64, 0u, 0ull, (uint64_t)(ncap - 1u), 0u, 0u };
    (void)bl->deps.tongs_vt->write_batch(bl->deps.tongs, nbid, &hdr, 1u);
    if (BS_BUF_ID_IS_VALID(tbl->buf_id)) {
        bl->deps.tongs_vt->table_destroy(bl->deps.tongs, tbl->buf_id, bl_frame_n(bl) + 3ull);
    }
    bs_mem_host_free(bl->mem, tbl->map);
    bs_mem_host_free(bl->mem, tbl->vtex);
    bs_mem_host_free(bl->mem, tbl->ref_node);
    bs_mem_host_free(bl->mem, tbl->dirty_bits);
    tbl->map        = nmap;
    tbl->vtex       = nvtex;
    tbl->ref_node   = nref;
    tbl->dirty_bits = ndirty;
    tbl->cap_elems  = ncap;
    tbl->n_dirty_w  = n_dw;
    tbl->buf_id     = nbid;
    uint32_t lim = (tbl->hi_elem <= ncap) ? tbl->hi_elem : ncap;
    for (uint32_t el = 0u; el < lim; el++) {
        if (tbl->map[el] != 0u) {
            uint32_t pair = el >> 1;
            tbl->dirty_bits[pair >> 6] |= (1ull << (pair & 63u));
            tbl->dirty_any = 1u;
        }
    }
    if (tbl->dirty_any) bl_dirty_link(bl, tbl);
    return 1;
}

static bl_table_t *bl_tbl_create(p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice, uint32_t want_cap) {
    if (!bl || !bl->ds_heads || ds_id == 0u || ds_id >= VK_MAX_HOST_DS ||
        !bl->deps.tongs || !bl->deps.tongs_vt) {
        return NULL;
    }
    bl_ensure_core_ready(bl);
    uint32_t cap     = bl_norm_cap(want_cap);
    uint32_t n_pairs = cap >> 1;
    uint32_t n_dw    = (n_pairs + 63u) >> 6;
    bl_table_t *tbl  = (bl_table_t *)bs_mem_host_calloc(bl->mem, 1u, sizeof(*tbl));
    if (!tbl) return NULL;
    tbl->ds_id      = ds_id;
    tbl->slice      = slice;
    tbl->cap_elems  = cap;
    tbl->n_dirty_w  = n_dw;
    tbl->map        = (uint32_t *)bs_mem_host_calloc(bl->mem, cap, sizeof(uint32_t));
    tbl->vtex       = (uint32_t *)bs_mem_host_calloc(bl->mem, cap, sizeof(uint32_t));
    tbl->ref_node   = (uint32_t *)bs_mem_host_calloc(bl->mem, cap, sizeof(uint32_t));
    tbl->dirty_bits = (uint64_t *)bs_mem_host_calloc(bl->mem, n_dw, sizeof(uint64_t));
    bs_buf_id bid   = { 0ull };
    int rc = (tbl->map && tbl->vtex && tbl->ref_node && tbl->dirty_bits)
                 ? bl->deps.tongs_vt->table_create(bl->deps.tongs, 1u + n_pairs,
                                                   BS_TONGS_TABLE_FLAG_ZERO_FILL, &bid)
                 : BS_TONGS_ERR_NOMEM;
    if (rc != BS_TONGS_OK || !BS_BUF_ID_IS_VALID(bid)) {
        bs_mem_host_free(bl->mem, tbl->map);
        bs_mem_host_free(bl->mem, tbl->vtex);
        bs_mem_host_free(bl->mem, tbl->ref_node);
        bs_mem_host_free(bl->mem, tbl->dirty_bits);
        bs_mem_host_free(bl->mem, tbl);
        return NULL;
    }
    tbl->buf_id = bid;
    bs_tongs_entry_t hdr = { BS_TONGS_KIND_RAW_U64, 0u, 0ull, (uint64_t)(cap - 1u), 0u, 0u };
    (void)bl->deps.tongs_vt->write_batch(bl->deps.tongs, bid, &hdr, 1u);
    tbl->ds_next       = bl->ds_heads[ds_id];
    bl->ds_heads[ds_id] = tbl;
    tbl->all_prev      = NULL;
    tbl->all_next      = bl->all_head;
    if (bl->all_head) bl->all_head->all_prev = tbl;
    bl->all_head       = tbl;
    return tbl;
}

static void bl_tbl_free(p_vk_bindless_t *bl, bl_table_t *tbl, uint64_t retire_frame, int notify_img) {
    if (!bl || !tbl) return;
    bl_dirty_unlink(bl, tbl);
    uint32_t lim = (tbl->hi_elem <= tbl->cap_elems) ? tbl->hi_elem : tbl->cap_elems;
    for (uint32_t el = 0u; el < lim; el++) {
        if (tbl->vtex && tbl->vtex[el] != 0u) bl_ref_unlink(bl, tbl, el, notify_img);
    }
    if (tbl->all_prev) tbl->all_prev->all_next = tbl->all_next;
    else               bl->all_head            = tbl->all_next;
    if (tbl->all_next) tbl->all_next->all_prev = tbl->all_prev;
    if (bl->deps.tongs && bl->deps.tongs_vt && BS_BUF_ID_IS_VALID(tbl->buf_id)) {
        bl->deps.tongs_vt->table_destroy(bl->deps.tongs, tbl->buf_id, retire_frame);
    }
    bs_mem_host_free(bl->mem, tbl->map);
    bs_mem_host_free(bl->mem, tbl->vtex);
    bs_mem_host_free(bl->mem, tbl->ref_node);
    bs_mem_host_free(bl->mem, tbl->dirty_bits);
    bs_mem_host_free(bl->mem, tbl);
}

p_vk_bindless_t *p_vk_bindless_create(const p_vk_bindless_deps_t *deps) {
    if (!deps || !deps->tongs || !deps->tongs_vt) return NULL;
    bs_mem_t *mem = NULL;
    p_vk_bindless_t *bl = (p_vk_bindless_t *)bs_mem_host_calloc(mem, 1u, sizeof(*bl));
    if (!bl) return NULL;
    bl->mem       = mem;
    bl->deps      = *deps;
    bl->boot_lock = (bs_lock_t)BS_LOCK_INIT;
    bl->ds_heads  = (bl_table_t **)bs_mem_host_calloc(mem, VK_MAX_HOST_DS, sizeof(*bl->ds_heads));
    bl->vtex_head = (uint32_t *)bs_mem_host_calloc(mem, VK_MAX_HOST_TEX, sizeof(*bl->vtex_head));
    if (!bl->ds_heads || !bl->vtex_head) {
        p_vk_bindless_destroy(bl, 0ull);
        return NULL;
    }
    return bl;
}

void p_vk_bindless_destroy(p_vk_bindless_t *bl, uint64_t retire_frame) {
    if (!bl) return;
    bs_mem_t *mem = bl->mem;
    while (bl->all_head) {
        bl_table_t *t = bl->all_head;
        bl_tbl_free(bl, t, retire_frame, 0);
    }
    bs_mem_host_free(mem, bl->ds_heads);
    bs_mem_host_free(mem, bl->vtex_head);
    bs_mem_host_free(mem, bl->refs);
    bs_mem_host_free(mem, bl);
}

void p_vk_bindless_ensure_booted(p_vk_bindless_t *bl) {
    if (!bl || bl->booted) return;
    bl->booted = 1u;
    if (bl->deps.submit_async) {
        uint32_t dummy = 0u;
        (void)bl->deps.submit_async(bl->deps.cb_ctx, bl->deps.job_activate_bindless, &dummy, 4u);
    }
}

int p_vk_bindless_boot_gpu(p_vk_bindless_t *bl) {
    if (!bl || !bl->deps.res_svc || !bl->deps.res_svc->vt) return 0;
    if (__atomic_load_n(&bl->core_ready, __ATOMIC_ACQUIRE)) return BS_TONGS_OK;
    bs_lock_lock(&bl->boot_lock);
    if (!__atomic_load_n(&bl->core_ready, __ATOMIC_ACQUIRE)) {
        if (bl->deps.res_svc->vt->activate_bindless) {
            bl->deps.res_svc->vt->activate_bindless(bl->deps.res_svc->res, VK_MAX_HOST_TEX);
        }
        bl->booted = 1u;
        __atomic_store_n(&bl->core_ready, 1u, __ATOMIC_RELEASE);
    }
    bs_lock_unlock(&bl->boot_lock);
    return BS_TONGS_OK;
}

int p_vk_bindless_is_booted(const p_vk_bindless_t *bl) { return (bl && bl->booted) ? 1 : 0; }

bs_buf_id p_vk_bindless_ensure_table(p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice,
                                     uint32_t cap_elems, int *out_created) {
    if (out_created) *out_created = 0;
    if (!bl || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return (bs_buf_id){ 0ull };
    bl_table_t *tbl = bl_find_tbl(bl, ds_id, slice);
    if (!tbl) {
        uint32_t init_cap = (cap_elems > BL_INIT_MAX_ELEMS) ? BL_INIT_MAX_ELEMS : cap_elems;
        tbl = bl_tbl_create(bl, ds_id, slice, init_cap);
        if (!tbl) return (bs_buf_id){ 0ull };
        if (out_created) *out_created = 1;
    }
    return tbl->buf_id;
}

int p_vk_bindless_bind_vtex(p_vk_bindless_t *bl, uint32_t ds_id, uint32_t dsl_id,
                            uint32_t slice, uint32_t elem, uint32_t cap_elems,
                            uint32_t raw_vid) {
    (void)dsl_id;
    if (!bl || ds_id == 0u || ds_id >= VK_MAX_HOST_DS || elem >= VK_BINDLESS_SLICE_ELEMS) return 0;
    int created = 0;
    uint32_t max_lim = (cap_elems > elem + 1u) ? cap_elems : (elem + 1u);
    bl_table_t *tbl = bl_find_tbl(bl, ds_id, slice);
    if (!tbl) {
        uint32_t init_cap = (max_lim > BL_INIT_MAX_ELEMS && elem < BL_INIT_MAX_ELEMS)
                                ? BL_INIT_MAX_ELEMS
                                : bl_pick_grow_cap(0u, elem + 1u, max_lim);
        tbl = bl_tbl_create(bl, ds_id, slice, init_cap);
        if (!tbl) return 0;
        created = 1;
    } else if (elem >= tbl->cap_elems) {
        if (!bl_tbl_grow(bl, tbl, elem + 1u, max_lim)) return 0;
        created = 1;
    }
    if (elem >= tbl->cap_elems) return created;
    if (raw_vid > 0u) {
        (void)p_vk_images_demote_memoryless(bl->deps.tex, raw_vid);
        p_vk_images_ensure_phys(bl->deps.tex, raw_vid, bl_frame_n(bl));
    }
    uint32_t canon_vid = 0u;
    uint32_t samp_ps = p_vk_images_peek_sampled_phys_rg(bl->deps.tex, bl->deps.rg, raw_vid, &canon_vid);
    uint32_t prev_vid = tbl->vtex[elem];
    if (prev_vid != canon_vid) {
        if (prev_vid != 0u) bl_ref_unlink(bl, tbl, elem, 1);
        if (canon_vid != 0u) bl_ref_link(bl, tbl, elem, canon_vid);
    }
    if (elem + 1u > tbl->hi_elem) tbl->hi_elem = elem + 1u;
    uint32_t core_idx = bl_core_idx(bl, samp_ps);
    if (raw_vid > 0u && core_idx == 0u) {
        bs_nibbler_fault(bl->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "bindless_zero_phys", __func__,
                         elem, raw_vid, BS_NIB_FMT_U32, "samp_ps", samp_ps);
    }
    bl_tbl_set(bl, tbl, elem, core_idx);
    return created;
}

int p_vk_bindless_copy_elem(p_vk_bindless_t *bl, uint32_t src_ds, uint32_t src_slice,
                            uint32_t src_elem, uint32_t dst_ds, uint32_t dst_dsl,
                            uint32_t dst_slice, uint32_t dst_elem, uint32_t dst_cap) {
    if (!bl || dst_ds == 0u || dst_ds >= VK_MAX_HOST_DS || dst_elem >= VK_BINDLESS_SLICE_ELEMS) return 0;
    const bl_table_t *st = bl_find_tbl(bl, src_ds, src_slice);
    uint32_t svid  = (st && src_elem < st->cap_elems && st->vtex) ? st->vtex[src_elem] : 0u;
    uint32_t sslot = (st && src_elem < st->cap_elems && st->map)  ? st->map[src_elem]  : 0u;
    if (svid != 0u) {
        return p_vk_bindless_bind_vtex(bl, dst_ds, dst_dsl, dst_slice, dst_elem, dst_cap, svid);
    }
    int created = 0;
    bl_table_t *dt = bl_find_tbl(bl, dst_ds, dst_slice);
    if (!dt && sslot == 0u) return 0;
    if (!dt) {
        uint32_t max_lim = (dst_cap > dst_elem + 1u) ? dst_cap : (dst_elem + 1u);
        uint32_t init_cap = (max_lim > BL_INIT_MAX_ELEMS && dst_elem < BL_INIT_MAX_ELEMS)
                                ? BL_INIT_MAX_ELEMS
                                : bl_pick_grow_cap(0u, dst_elem + 1u, max_lim);
        dt = bl_tbl_create(bl, dst_ds, dst_slice, init_cap);
        if (!dt) return 0;
        created = 1;
    } else if (dst_elem >= dt->cap_elems) {
        uint32_t max_lim = (dst_cap > dst_elem + 1u) ? dst_cap : (dst_elem + 1u);
        if (!bl_tbl_grow(bl, dt, dst_elem + 1u, max_lim)) return 0;
        created = 1;
    }
    if (dst_elem < dt->cap_elems) {
        if (dt->vtex[dst_elem] != 0u) bl_ref_unlink(bl, dt, dst_elem, 1);
        if (dst_elem + 1u > dt->hi_elem) dt->hi_elem = dst_elem + 1u;
        bl_tbl_set(bl, dt, dst_elem, sslot);
    }
    return created;
}

void p_vk_bindless_patch_legacy(p_vk_bindless_t *bl, uint32_t elem,
                                uint32_t new_slot, uint32_t exp_old) {
    if (!bl) return;
    uint32_t sl  = elem / VK_BINDLESS_SLICE_ELEMS;
    uint32_t loc = elem % VK_BINDLESS_SLICE_ELEMS;
    for (bl_table_t *t = bl->all_head; t != NULL; t = t->all_next) {
        if (t->slice != sl || loc >= t->cap_elems || !t->map) continue;
        if (exp_old == 0xFFFFFFFFu || t->map[loc] == exp_old) bl_tbl_set(bl, t, loc, new_slot);
    }
}

void p_vk_bindless_release_ds(p_vk_bindless_t *bl, uint32_t ds_id, uint64_t retire_frame) {
    if (!bl || !bl->ds_heads || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return;
    bl_table_t *cur = bl->ds_heads[ds_id];
    bl->ds_heads[ds_id] = NULL;
    while (cur != NULL) {
        bl_table_t *next = cur->ds_next;
        bl_tbl_free(bl, cur, retire_frame, 1);
        cur = next;
    }
}

void p_vk_bindless_retarget_vtex(p_vk_bindless_t *bl, uint32_t canon_vid,
                                 uint32_t new_phys, int clear_vtex) {
    if (!bl || !bl->vtex_head || canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX) return;
    uint32_t idx = bl->vtex_head[canon_vid];
    if (idx == 0u) return;
    uint32_t new_idx = bl_core_idx(bl, new_phys);
    while (idx != 0u && idx < bl->ref_cap) {
        bl_ref_node_t *rn = &bl->refs[idx];
        uint32_t next     = rn->next;
        bl_table_t *tbl   = rn->tbl;
        uint32_t el       = rn->elem;
        if (tbl && el < tbl->cap_elems) {
            bl_tbl_set(bl, tbl, el, new_idx);
            if (clear_vtex) {
                tbl->vtex[el]     = 0u;
                tbl->ref_node[el] = 0u;
            }
        }
        if (clear_vtex) {
            rn->tbl           = NULL;
            rn->prev          = 0u;
            rn->next          = bl->free_ref_head;
            bl->free_ref_head = idx;
        }
        idx = next;
    }
    if (clear_vtex) {
        bl->vtex_head[canon_vid] = 0u;
        if (bl->deps.tex) p_vk_images_bindless_set(bl->deps.tex, canon_vid, 0u, 0xFFFFFFFFu);
    }
}

int p_vk_bindless_has_dirty(const p_vk_bindless_t *bl) { return (bl && bl->dirty_any != 0u) ? 1 : 0; }

static void bl_flush_one(p_vk_bindless_t *bl, bl_table_t *tbl) {
    if (!tbl || !tbl->dirty_any || !tbl->map || !tbl->dirty_bits || !BS_BUF_ID_IS_VALID(tbl->buf_id)) {
        if (tbl) tbl->dirty_any = 0u;
        return;
    }
    bs_tongs_entry_t batch[BS_TONGS_MAX_BATCH];
    uint32_t cnt = 0u;
    for (uint32_t wi = 0u; wi < tbl->n_dirty_w; wi++) {
        uint64_t mask = tbl->dirty_bits[wi];
        if (!mask) continue;
        tbl->dirty_bits[wi] = 0ull;
        while (mask) {
            uint32_t bit  = (uint32_t)__builtin_ctzll(mask);
            mask &= (mask - 1ull);
            uint32_t pair = (wi << 6) | bit;
            uint32_t e0   = pair * 2u;
            if (e0 >= tbl->cap_elems) continue;
            uint64_t lo = (uint64_t)tbl->map[e0];
            uint64_t hi = (e0 + 1u < tbl->cap_elems) ? (uint64_t)tbl->map[e0 + 1u] : 0ull;
            batch[cnt++] = (bs_tongs_entry_t){
                BS_TONGS_KIND_RAW_U64, BL_HDR_BYTES + pair * 8u, 0ull, lo | (hi << 32), 0u, 0u
            };
            if (cnt == BS_TONGS_MAX_BATCH) {
                (void)bl->deps.tongs_vt->write_batch(bl->deps.tongs, tbl->buf_id, batch, cnt);
                cnt = 0u;
            }
        }
    }
    if (cnt > 0u) (void)bl->deps.tongs_vt->write_batch(bl->deps.tongs, tbl->buf_id, batch, cnt);
    tbl->dirty_any = 0u;
}

void p_vk_bindless_flush_dirty(p_vk_bindless_t *bl) {
    if (!bl || !bl->dirty_any) return;
    bl_ensure_core_ready(bl);
    while (bl->dirty_head) {
        bl_table_t *tbl = bl->dirty_head;
        bl_dirty_unlink(bl, tbl);
        bl_flush_one(bl, tbl);
    }
    bl->dirty_any = 0u;
}

bs_buf_id p_vk_bindless_bound_buf(const p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice) {
    const bl_table_t *tbl = bl_find_tbl(bl, ds_id, slice);
    return tbl ? tbl->buf_id : (bs_buf_id){ 0ull };
}

uint64_t p_vk_bindless_gpu_addr(const p_vk_bindless_t *bl, uint32_t ds_id, uint32_t slice) {
    if (!bl || !bl->deps.tongs || !bl->deps.tongs_vt) return 0ull;
    bs_buf_id b = p_vk_bindless_bound_buf(bl, ds_id, slice);
    uint64_t addr = 0ull;
    return (BS_BUF_ID_IS_VALID(b) &&
            bl->deps.tongs_vt->buf_gpu_addr(bl->deps.tongs, b, &addr) == BS_TONGS_OK)
               ? addr
               : 0ull;
}

void p_vk_bindless_get_stats(const p_vk_bindless_t *bl, vk_desc_bindless_stats_t *out_stats) {
    if (!out_stats) return;
    bs_mem_zero(bl ? bl->mem : NULL, out_stats, sizeof(*out_stats));
    if (!bl) return;
    out_stats->booted = bl->booted;
    _Static_assert(VK_BINDLESS_MAX_SLICES == 8u, "slice_nonzero size mismatch");
    for (const bl_table_t *t = bl->all_head; t != NULL; t = t->all_next) {
        if (!t->map || !t->vtex) continue;
        uint32_t lim = (t->hi_elem <= t->cap_elems) ? t->hi_elem : t->cap_elems;
        if (lim > out_stats->hi_elem) out_stats->hi_elem = lim;
        for (uint32_t el = 0u; el < lim; el++) {
            if (t->map[el] != 0u) {
                out_stats->nonzero++;
                if (t->slice < VK_BINDLESS_MAX_SLICES) out_stats->slice_nonzero[t->slice]++;
            } else if (t->vtex[el] != 0u) {
                out_stats->zero_with_vtex++;
            }
        }
    }
}

int p_vk_bindless_for_each(const p_vk_bindless_t *bl,
                           int (*cb)(const vk_desc_bindless_entry_t *e, void *user_ctx),
                           void *user_ctx) {
    if (!bl || !cb) return 0;
    for (const bl_table_t *t = bl->all_head; t != NULL; t = t->all_next) {
        if (!t->map || !t->vtex) continue;
        uint32_t lim = (t->hi_elem <= t->cap_elems) ? t->hi_elem : t->cap_elems;
        for (uint32_t el = 0u; el < lim; el++) {
            if (t->vtex[el] == 0u && t->map[el] == 0u) continue;
            vk_desc_bindless_entry_t ent = { t->ds_id, t->slice, el, t->vtex[el], t->map[el] };
            int rc = cb(&ent, user_ctx);
            if (rc != 0) return rc;
        }
    }
    return 0;
}
