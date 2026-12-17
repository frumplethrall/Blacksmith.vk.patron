/*
 * Blacksmith/patrons/patron_vk/src/p_vk_desc_table.c
 * Layer-1b-leaf opaque deep module owning per-(ds_id, binding) indirect Tier-2
 * descriptor tables (2-level sparse paged CPU store + lazy geometric Tongs GPU
 * handle and parallel size buffers up to 1,000,000 elements), O(D) dirty-page
 * flushes, zero-VRAM HOST_ONLY storage, and O(1) reverse texture retargeting.
 *
 * Pure C23 — ZERO Core/Metal/OS headers, ZERO mutable globals.
 */
#include "p_vk_desc_table.h"
#include "p_vk_abi_maps.h"
#include "p_vk_descriptors.h"
#include "p_vk_images.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_binding_contract.h"
#include "bs_nibbler.h"
#include "bs_tongs.h"

#include <stddef.h>

#define DTBL_PAGE_SHIFT   10u
#define DTBL_PAGE_SIZE    (1u << DTBL_PAGE_SHIFT)
#define DTBL_PAGE_MASK    (DTBL_PAGE_SIZE - 1u)
#define DTBL_DIRTY_WORDS  (DTBL_PAGE_SIZE / 64u)
#define DTBL_MAX_ELEMS    VK_BINDLESS_SLICE_ELEMS
#define DTBL_MAX_PAGES    ((DTBL_MAX_ELEMS + DTBL_PAGE_SIZE - 1u) >> DTBL_PAGE_SHIFT)
#define DTBL_INIT_GPU_CAP 256u
#define DTBL_HDR_BYTES    8u

typedef struct dtbl_page {
    vk_desc_bind_info_t info[DTBL_PAGE_SIZE];
    uint32_t            sz_cache[DTBL_PAGE_SIZE];
    uint32_t            vtex[DTBL_PAGE_SIZE];
    uint32_t            ref_node[DTBL_PAGE_SIZE];
    uint64_t            valid_bits[DTBL_DIRTY_WORDS];
    uint64_t            dirty_bits[DTBL_DIRTY_WORDS];
    uint32_t            page_idx;
    uint8_t             in_dirty_list;
    struct dtbl_page   *dirty_next;
} dtbl_page_t;

typedef struct dtbl_inst {
    uint32_t           ds_id;
    uint32_t           binding;
    uint32_t           max_cap;
    uint32_t           gpu_cap;
    uint32_t           page_dir_cap;
    uint8_t            host_only;
    uint8_t            needs_size_tbl;
    uint8_t            in_dirty_list;
    bs_buf_id          handles_buf;
    bs_buf_id          sizes_buf;
    dtbl_page_t      **pages;
    dtbl_page_t       *dirty_pages;
    struct dtbl_inst  *ds_next;
    struct dtbl_inst  *all_prev;
    struct dtbl_inst  *all_next;
    struct dtbl_inst  *dirty_prev;
    struct dtbl_inst  *dirty_next;
} dtbl_inst_t;

typedef struct dtbl_ref_node {
    dtbl_inst_t *tbl;
    uint32_t     elem;
    uint32_t     prev;
    uint32_t     next;
} dtbl_ref_node_t;

struct p_vk_desc_table {
    p_vk_desc_table_deps_t deps;
    bs_mem_t              *mem;
    dtbl_inst_t          **ds_heads;
    dtbl_inst_t           *all_head;
    dtbl_inst_t           *dirty_head;
    uint32_t              *vtex_head;
    dtbl_ref_node_t       *refs;
    uint32_t               ref_cap;
    uint32_t               ref_used;
    uint32_t               free_ref_head;
    uint32_t               dirty_any;
};

static inline uint64_t dtbl_frame_n(const p_vk_desc_table_t *dt) {
    return (dt && dt->deps.get_frame_n) ? dt->deps.get_frame_n(dt->deps.cb_ctx) : 0ull;
}

static uint32_t dtbl_clamp_cap(uint32_t cap) {
    if (cap == 0u) cap = DTBL_INIT_GPU_CAP;
    if (cap > DTBL_MAX_ELEMS) cap = DTBL_MAX_ELEMS;
    return (cap + 1u) & ~1u;
}

static uint32_t dtbl_pick_gpu_cap(uint32_t max_cap, uint32_t min_need, uint32_t cur_cap) {
    uint32_t lim = dtbl_clamp_cap(max_cap);
    uint32_t cap = cur_cap ? (cur_cap * 2u) : DTBL_INIT_GPU_CAP;
    while (cap < min_need && cap < lim) {
        cap = (cap <= lim / 2u) ? (cap * 2u) : lim;
    }
    if (cap > lim) cap = lim;
    if (cap < 64u) cap = 64u;
    return (cap + 1u) & ~1u;
}

static dtbl_inst_t *dtbl_find(const p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding) {
    if (!dt || !dt->ds_heads || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return NULL;
    for (dtbl_inst_t *t = dt->ds_heads[ds_id]; t != NULL; t = t->ds_next) {
        if (t->binding == binding) return t;
    }
    return NULL;
}

static void dtbl_dirty_link(p_vk_desc_table_t *dt, dtbl_inst_t *tbl) {
    if (!dt || !tbl || tbl->host_only || tbl->in_dirty_list) return;
    tbl->in_dirty_list = 1u;
    tbl->dirty_prev    = NULL;
    tbl->dirty_next    = dt->dirty_head;
    if (dt->dirty_head) dt->dirty_head->dirty_prev = tbl;
    dt->dirty_head = tbl;
    dt->dirty_any  = 1u;
}

static void dtbl_dirty_unlink(p_vk_desc_table_t *dt, dtbl_inst_t *tbl) {
    if (!dt || !tbl || !tbl->in_dirty_list) return;
    if (tbl->dirty_prev) tbl->dirty_prev->dirty_next = tbl->dirty_next;
    else                 dt->dirty_head              = tbl->dirty_next;
    if (tbl->dirty_next) tbl->dirty_next->dirty_prev = tbl->dirty_prev;
    tbl->dirty_prev = tbl->dirty_next = NULL;
    tbl->in_dirty_list = 0u;
    if (!dt->dirty_head) dt->dirty_any = 0u;
}

static void dtbl_mark_slot_dirty(p_vk_desc_table_t *dt, dtbl_inst_t *tbl, dtbl_page_t *pg, uint32_t loc) {
    if (!dt || !tbl || !pg || tbl->host_only || loc >= DTBL_PAGE_SIZE) return;
    pg->dirty_bits[loc >> 6] |= (1ull << (loc & 63u));
    if (!pg->in_dirty_list) {
        pg->in_dirty_list = 1u;
        pg->dirty_next    = tbl->dirty_pages;
        tbl->dirty_pages  = pg;
    }
    dtbl_dirty_link(dt, tbl);
}

static dtbl_page_t *dtbl_get_page(p_vk_desc_table_t *dt, dtbl_inst_t *tbl, uint32_t p_idx, int create) {
    if (!dt || !tbl || p_idx >= DTBL_MAX_PAGES) return NULL;
    if (p_idx < tbl->page_dir_cap && tbl->pages && tbl->pages[p_idx]) return tbl->pages[p_idx];
    if (!create) return NULL;
    if (p_idx >= tbl->page_dir_cap) {
        uint32_t ncap = tbl->page_dir_cap ? tbl->page_dir_cap : 16u;
        while (ncap <= p_idx) ncap = (ncap <= DTBL_MAX_PAGES / 2u) ? (ncap * 2u) : DTBL_MAX_PAGES;
        dtbl_page_t **nd = (dtbl_page_t **)bs_mem_host_calloc(dt->mem, ncap, sizeof(*nd));
        if (!nd) return NULL;
        if (tbl->pages && tbl->page_dir_cap > 0u) {
            bs_mem_copy(dt->mem, nd, (uint64_t)ncap * sizeof(*nd),
                        tbl->pages, (uint64_t)tbl->page_dir_cap * sizeof(*nd));
            bs_mem_host_free(dt->mem, tbl->pages);
        }
        tbl->pages        = nd;
        tbl->page_dir_cap = ncap;
    }
    dtbl_page_t *pg = (dtbl_page_t *)bs_mem_host_calloc(dt->mem, 1u, sizeof(*pg));
    if (!pg) return NULL;
    pg->page_idx      = p_idx;
    tbl->pages[p_idx] = pg;
    return pg;
}

static uint32_t dtbl_ref_alloc(p_vk_desc_table_t *dt) {
    if (dt->free_ref_head != 0u) {
        uint32_t idx = dt->free_ref_head;
        dt->free_ref_head = dt->refs[idx].next;
        return idx;
    }
    if (dt->ref_used + 1u >= dt->ref_cap) {
        uint32_t ncap = dt->ref_cap ? (dt->ref_cap * 2u) : 1024u;
        dtbl_ref_node_t *nr = (dtbl_ref_node_t *)bs_mem_host_realloc(
            dt->mem, dt->refs, (uint64_t)ncap * sizeof(*nr), 16u);
        if (!nr) return 0u;
        dt->refs    = nr;
        dt->ref_cap = ncap;
        if (dt->ref_used == 0u) dt->ref_used = 1u;
    }
    return dt->ref_used++;
}

static void dtbl_ref_unlink(p_vk_desc_table_t *dt, dtbl_page_t *pg, uint32_t loc,
                            uint32_t elem, int notify_img) {
    if (!dt || !pg || loc >= DTBL_PAGE_SIZE) return;
    uint32_t vid = pg->vtex[loc];
    uint32_t idx = pg->ref_node[loc];
    pg->vtex[loc]     = 0u;
    pg->ref_node[loc] = 0u;
    if (idx != 0u && idx < dt->ref_cap && vid > 0u && vid < VK_MAX_HOST_TEX) {
        uint32_t pv = dt->refs[idx].prev;
        uint32_t nx = dt->refs[idx].next;
        if (pv != 0u) dt->refs[pv].next = nx;
        else if (dt->vtex_head[vid] == idx) dt->vtex_head[vid] = nx;
        if (nx != 0u) dt->refs[nx].prev = pv;
        dt->refs[idx].tbl  = NULL;
        dt->refs[idx].prev = 0u;
        dt->refs[idx].next = dt->free_ref_head;
        dt->free_ref_head  = idx;
    }
    if (notify_img && vid > 0u && dt->deps.tex) {
        p_vk_images_bindless_ref(dt->deps.tex, vid, -1, elem);
    }
}

static void dtbl_ref_link(p_vk_desc_table_t *dt, dtbl_inst_t *tbl, dtbl_page_t *pg,
                          uint32_t loc, uint32_t elem, uint32_t canon_vid) {
    if (!dt || !tbl || !pg || loc >= DTBL_PAGE_SIZE ||
        canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX) {
        return;
    }
    uint32_t idx = dtbl_ref_alloc(dt);
    pg->vtex[loc]     = canon_vid;
    pg->ref_node[loc] = idx;
    if (idx != 0u) {
        uint32_t old_head = dt->vtex_head[canon_vid];
        dt->refs[idx] = (dtbl_ref_node_t){ tbl, elem, 0u, old_head };
        if (old_head != 0u) dt->refs[old_head].prev = idx;
        dt->vtex_head[canon_vid] = idx;
    }
    if (dt->deps.tex) p_vk_images_bindless_ref(dt->deps.tex, canon_vid, +1, elem);
}

static dtbl_inst_t *dtbl_create_inst(p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                                     uint32_t max_cap, int host_only, int needs_size_tbl) {
    if (!dt || !dt->ds_heads || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return NULL;
    dtbl_inst_t *tbl = (dtbl_inst_t *)bs_mem_host_calloc(dt->mem, 1u, sizeof(*tbl));
    if (!tbl) return NULL;
    tbl->ds_id          = ds_id;
    tbl->binding        = binding;
    tbl->max_cap        = dtbl_clamp_cap(max_cap);
    tbl->host_only      = host_only ? 1u : 0u;
    tbl->needs_size_tbl = needs_size_tbl ? 1u : 0u;
    tbl->ds_next        = dt->ds_heads[ds_id];
    dt->ds_heads[ds_id] = tbl;
    tbl->all_prev       = NULL;
    tbl->all_next       = dt->all_head;
    if (dt->all_head) dt->all_head->all_prev = tbl;
    dt->all_head        = tbl;
    return tbl;
}

static int dtbl_ensure_gpu_cap(p_vk_desc_table_t *dt, dtbl_inst_t *tbl, uint32_t min_need) {
    if (!dt || !tbl || tbl->host_only || !dt->deps.tongs || !dt->deps.tongs_vt) return 0;
    if (BS_BUF_ID_IS_VALID(tbl->handles_buf) && tbl->gpu_cap >= min_need &&
        (!tbl->needs_size_tbl || BS_BUF_ID_IS_VALID(tbl->sizes_buf))) {
        return 0;
    }
    uint32_t ncap = dtbl_pick_gpu_cap(tbl->max_cap, min_need, tbl->gpu_cap);
    bs_buf_id nh = { 0ull }, ns = { 0ull };
    int rc = dt->deps.tongs_vt->table_create(dt->deps.tongs, 1u + ncap,
                                             BS_TONGS_TABLE_FLAG_GUARD_FILL, &nh);
    if (rc != BS_TONGS_OK || !BS_BUF_ID_IS_VALID(nh)) return 0;
    if (tbl->needs_size_tbl) {
        rc = dt->deps.tongs_vt->table_create(dt->deps.tongs, 1u + (ncap >> 1),
                                             BS_TONGS_TABLE_FLAG_ZERO_FILL, &ns);
        if (rc != BS_TONGS_OK || !BS_BUF_ID_IS_VALID(ns)) {
            dt->deps.tongs_vt->table_destroy(dt->deps.tongs, nh, dtbl_frame_n(dt) + 3ull);
            return 0;
        }
    }
    bs_tongs_entry_t hdr = { BS_TONGS_KIND_RAW_U64, 0u, 0ull, (uint64_t)(ncap - 1u), 0u, 0u };
    (void)dt->deps.tongs_vt->write_batch(dt->deps.tongs, nh, &hdr, 1u);
    if (BS_BUF_ID_IS_VALID(ns)) (void)dt->deps.tongs_vt->write_batch(dt->deps.tongs, ns, &hdr, 1u);
    uint64_t ret = dtbl_frame_n(dt) + 3ull;
    if (BS_BUF_ID_IS_VALID(tbl->handles_buf)) dt->deps.tongs_vt->table_destroy(dt->deps.tongs, tbl->handles_buf, ret);
    if (BS_BUF_ID_IS_VALID(tbl->sizes_buf))   dt->deps.tongs_vt->table_destroy(dt->deps.tongs, tbl->sizes_buf, ret);
    tbl->handles_buf = nh;
    tbl->sizes_buf   = ns;
    tbl->gpu_cap     = ncap;
    for (uint32_t pi = 0u; pi < tbl->page_dir_cap; pi++) {
        dtbl_page_t *pg = tbl->pages ? tbl->pages[pi] : NULL;
        if (!pg) continue;
        int any = 0;
        for (uint32_t w = 0u; w < DTBL_DIRTY_WORDS; w++) {
            if (pg->valid_bits[w] != 0ull) { pg->dirty_bits[w] |= pg->valid_bits[w]; any = 1; }
        }
        if (any) {
            if (!pg->in_dirty_list) {
                pg->in_dirty_list = 1u;
                pg->dirty_next    = tbl->dirty_pages;
                tbl->dirty_pages  = pg;
            }
            dtbl_dirty_link(dt, tbl);
        }
    }
    return 1;
}

static void dtbl_free_inst(p_vk_desc_table_t *dt, dtbl_inst_t *tbl, uint64_t retire_frame, int notify_img) {
    if (!dt || !tbl) return;
    dtbl_dirty_unlink(dt, tbl);
    for (uint32_t pi = 0u; pi < tbl->page_dir_cap; pi++) {
        dtbl_page_t *pg = tbl->pages ? tbl->pages[pi] : NULL;
        if (!pg) continue;
        for (uint32_t w = 0u; w < DTBL_DIRTY_WORDS; w++) {
            uint64_t mask = pg->valid_bits[w];
            while (mask) {
                uint32_t bit = (uint32_t)__builtin_ctzll(mask);
                mask &= (mask - 1ull);
                uint32_t loc = (w << 6) | bit;
                if (pg->vtex[loc] != 0u) dtbl_ref_unlink(dt, pg, loc, (pi << DTBL_PAGE_SHIFT) | loc, notify_img);
            }
        }
        bs_mem_host_free(dt->mem, pg);
    }
    bs_mem_host_free(dt->mem, tbl->pages);
    if (tbl->all_prev) tbl->all_prev->all_next = tbl->all_next;
    else               dt->all_head            = tbl->all_next;
    if (tbl->all_next) tbl->all_next->all_prev = tbl->all_prev;
    if (dt->deps.tongs && dt->deps.tongs_vt) {
        if (BS_BUF_ID_IS_VALID(tbl->handles_buf)) {
            dt->deps.tongs_vt->table_destroy(dt->deps.tongs, tbl->handles_buf, retire_frame);
        }
        if (BS_BUF_ID_IS_VALID(tbl->sizes_buf)) {
            dt->deps.tongs_vt->table_destroy(dt->deps.tongs, tbl->sizes_buf, retire_frame);
        }
    }
    bs_mem_host_free(dt->mem, tbl);
}

p_vk_desc_table_t *p_vk_desc_table_create(const p_vk_desc_table_deps_t *deps) {
    if (!deps || !deps->tongs || !deps->tongs_vt) return NULL;
    p_vk_desc_table_t *dt = (p_vk_desc_table_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*dt));
    if (!dt) return NULL;
    dt->deps      = *deps;
    dt->ds_heads  = (dtbl_inst_t **)bs_mem_host_calloc(NULL, VK_MAX_HOST_DS, sizeof(*dt->ds_heads));
    dt->vtex_head = (uint32_t *)bs_mem_host_calloc(NULL, VK_MAX_HOST_TEX, sizeof(*dt->vtex_head));
    if (!dt->ds_heads || !dt->vtex_head) {
        p_vk_desc_table_destroy(dt, 0ull);
        return NULL;
    }
    return dt;
}

void p_vk_desc_table_destroy(p_vk_desc_table_t *dt, uint64_t retire_frame) {
    if (!dt) return;
    while (dt->all_head) dtbl_free_inst(dt, dt->all_head, retire_frame, 0);
    bs_mem_host_free(dt->mem, dt->ds_heads);
    bs_mem_host_free(dt->mem, dt->vtex_head);
    bs_mem_host_free(dt->mem, dt->refs);
    bs_mem_host_free(dt->mem, dt);
}

int p_vk_desc_table_write(p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                          uint32_t elem, uint32_t max_cap, int host_only, int needs_size_tbl,
                          const vk_desc_bind_info_t *info) {
    if (!dt || !info || ds_id == 0u || ds_id >= VK_MAX_HOST_DS || elem >= DTBL_MAX_ELEMS) return 0;
    dtbl_inst_t *tbl = dtbl_find(dt, ds_id, binding);
    if (!tbl) {
        tbl = dtbl_create_inst(dt, ds_id, binding, max_cap, host_only, needs_size_tbl);
        if (!tbl) return 0;
    }
    if (elem >= tbl->max_cap) return 0;
    dtbl_page_t *pg = dtbl_get_page(dt, tbl, elem >> DTBL_PAGE_SHIFT, 1);
    if (!pg) return 0;
    uint32_t loc = elem & DTBL_PAGE_MASK;
    pg->info[loc]             = *info;
    pg->info[loc].binding     = binding;
    pg->info[loc].array_elem  = elem;
    pg->valid_bits[loc >> 6] |= (1ull << (loc & 63u));
    if (tbl->host_only) return 0;

    uint32_t new_vid = 0u;
    if (vk_dt_is_texture(info->desc_type) && info->slot != 0u && dt->deps.tex) {
        if (info->desc_type == VK_DT_STORAGE_IMAGE) p_vk_images_promote_usage(dt->deps.tex, info->slot, 4u);
        (void)p_vk_images_demote_memoryless(dt->deps.tex, info->slot);
        p_vk_images_ensure_phys(dt->deps.tex, info->slot, dtbl_frame_n(dt));
        if (vk_dt_is_sampled_image(info->desc_type)) {
            (void)p_vk_images_peek_sampled_phys_rg(dt->deps.tex, dt->deps.rg, info->slot, &new_vid);
        } else {
            uint32_t ps = 0u, pg_gen = 0u;
            p_vk_images_resolve_rg(dt->deps.tex, dt->deps.rg, info->slot, info->gen, dtbl_frame_n(dt), &ps, &pg_gen);
            new_vid = info->slot;
        }
    }
    if (pg->vtex[loc] != new_vid) {
        if (pg->vtex[loc] != 0u) dtbl_ref_unlink(dt, pg, loc, elem, 1);
        if (new_vid != 0u)       dtbl_ref_link(dt, tbl, pg, loc, elem, new_vid);
    }
    int ptr_changed = dtbl_ensure_gpu_cap(dt, tbl, elem + 1u);
    dtbl_mark_slot_dirty(dt, tbl, pg, loc);
    return ptr_changed;
}

int p_vk_desc_table_get_entry(const p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                              uint32_t elem, vk_desc_bind_info_t *out_info) {
    if (!dt || !out_info || ds_id == 0u || ds_id >= VK_MAX_HOST_DS || elem >= DTBL_MAX_ELEMS) return 0;
    const dtbl_inst_t *tbl = dtbl_find(dt, ds_id, binding);
    if (!tbl) return 0;
    uint32_t pi = elem >> DTBL_PAGE_SHIFT;
    if (pi >= tbl->page_dir_cap || !tbl->pages || !tbl->pages[pi]) return 0;
    const dtbl_page_t *pg = tbl->pages[pi];
    uint32_t loc = elem & DTBL_PAGE_MASK;
    if ((pg->valid_bits[loc >> 6] & (1ull << (loc & 63u))) == 0ull) return 0;
    *out_info = pg->info[loc];
    return 1;
}

int p_vk_desc_table_ensure_gpu(p_vk_desc_table_t *dt, uint32_t ds_id, uint32_t binding,
                               uint32_t max_cap, int needs_size_tbl,
                               bs_buf_id *out_handles_buf, bs_buf_id *out_sizes_buf) {
    if (out_handles_buf) out_handles_buf->raw = 0ull;
    if (out_sizes_buf)   out_sizes_buf->raw   = 0ull;
    if (!dt || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return 0;
    dtbl_inst_t *tbl = dtbl_find(dt, ds_id, binding);
    if (!tbl) {
        tbl = dtbl_create_inst(dt, ds_id, binding, max_cap, 0, needs_size_tbl);
        if (!tbl) return 0;
    }
    if (tbl->host_only) return 0;
    (void)dtbl_ensure_gpu_cap(dt, tbl, DTBL_INIT_GPU_CAP);
    if (out_handles_buf) *out_handles_buf = tbl->handles_buf;
    if (out_sizes_buf)   *out_sizes_buf   = tbl->sizes_buf;
    return BS_BUF_ID_IS_VALID(tbl->handles_buf) ? 1 : 0;
}

static void dtbl_encode_entry(const p_vk_desc_table_t *dt, uint32_t elem,
                              const vk_desc_bind_info_t *b, bs_tongs_entry_t *out_h, uint32_t *out_sz) {
    uint32_t boff = DTBL_HDR_BYTES + elem * 8u;
    *out_sz = 0u;
    *out_h  = (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER, boff, 0ull, 0ull, 0u, 0u };
    if (!dt || !b) return;
    uint32_t t = b->desc_type;
    if (vk_dt_is_buffer(t)) {
        if (b->slot == 0u) return;
        uint32_t rel_off = 0u, dg = b->gen ? b->gen : 1u;
        bs_buf_id bid = p_vk_kit_buffer_resolve_buf(dt->deps.mm, b->slot, dg, &rel_off);
        uint64_t extra = (uint64_t)b->buf_offset + (uint64_t)rel_off;
        uint32_t avail = (b->buf_total_size > b->buf_offset) ? (b->buf_total_size - b->buf_offset) : 0u;
        *out_sz = (b->buf_range != 0xFFFFFFFFu && b->buf_range < avail) ? b->buf_range : avail;
        *out_h  = (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER, boff, bid.raw, extra, b->slot, dg };
        return;
    }
    if (vk_dt_is_texture(t)) {
        if (b->slot == 0u && (b->flags & VK_DS_WRITE_FLAG_EXPLICIT_NULL)) {
            *out_h = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, boff, 0ull, 0ull, 0u, 0u };
            return;
        }
        uint32_t s = 0u, g = 0u;
        if (b->slot != 0u && dt->deps.tex) {
            if (vk_dt_is_sampled_image(t)) p_vk_images_resolve_sampled_rg(dt->deps.tex, dt->deps.rg, b->slot, b->gen, dtbl_frame_n(dt), &s, &g);
            else                           p_vk_images_resolve_rg(dt->deps.tex, dt->deps.rg, b->slot, b->gen, dtbl_frame_n(dt), &s, &g);
        }
        bs_tex_id tid = (s != 0u && dt->deps.tex) ? p_vk_images_resolve_id(dt->deps.tex, s, g) : (bs_tex_id){ 0ull };
        if ((t == VK_DT_UNIFORM_TEXEL_BUFFER || t == VK_DT_STORAGE_TEXEL_BUFFER) && b->slot != 0u && dt->deps.tex) {
            *out_sz = p_vk_images_bufview_texel_shift(dt->deps.tex, b->slot);
        }
        *out_h = (bs_tongs_entry_t){ BS_TONGS_KIND_TEXTURE, boff, tid.raw, 0ull, s, g };
        return;
    }
    if (t == VK_DT_SAMPLER) {
        uint32_t ss = b->smp_slot ? b->smp_slot : b->slot;
        uint32_t sg = b->smp_slot ? b->smp_gen  : b->gen;
        bs_smp_id sid = (ss != 0u && dt->deps.tex) ? p_vk_images_smp_resolve(dt->deps.tex, ss, sg) : (bs_smp_id){ 0ull };
        *out_h = (bs_tongs_entry_t){ BS_TONGS_KIND_SAMPLER, boff, sid.raw, 0ull, ss, sg };
        return;
    }
    if (t == VK_DT_ACCELERATION_STRUCTURE_KHR) {
        if (b->slot == 0u && (b->flags & VK_DS_WRITE_FLAG_EXPLICIT_NULL)) {
            *out_h = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, boff, 0ull, 0ull, 0u, 0u };
            return;
        }
        uint32_t ag = b->slot ? (b->gen ? b->gen : 1u) : 0u;
        bs_as_id aid = (b->slot && dt->deps.resolve_as) ? dt->deps.resolve_as(dt->deps.cb_ctx, b->slot, ag) : (bs_as_id){ 0ull };
        *out_h = (bs_tongs_entry_t){ BS_TONGS_KIND_ACCEL_STRUCT, boff, aid.raw, 0ull, b->slot, ag };
    }
}

static void dtbl_flush_page(p_vk_desc_table_t *dt, dtbl_inst_t *tbl, dtbl_page_t *pg) {
    bs_tongs_entry_t hbatch[BS_TONGS_MAX_BATCH];
    bs_tongs_entry_t sbatch[BS_TONGS_MAX_BATCH];
    uint32_t hcnt = 0u, scnt = 0u;
    uint32_t base_elem = pg->page_idx << DTBL_PAGE_SHIFT;
    int do_sz = (tbl->needs_size_tbl && BS_BUF_ID_IS_VALID(tbl->sizes_buf)) ? 1 : 0;

    for (uint32_t w = 0u; w < DTBL_DIRTY_WORDS; w++) {
        uint64_t mask = pg->dirty_bits[w];
        if (!mask) continue;
        pg->dirty_bits[w] = 0ull;
        uint64_t pair_done = 0ull;
        while (mask) {
            uint32_t bit = (uint32_t)__builtin_ctzll(mask);
            mask &= (mask - 1ull);
            uint32_t loc  = (w << 6) | bit;
            uint32_t elem = base_elem + loc;
            if (elem >= tbl->gpu_cap) continue;
            uint32_t sz = 0u;
            dtbl_encode_entry(dt, elem, &pg->info[loc], &hbatch[hcnt++], &sz);
            pg->sz_cache[loc] = sz;
            if (hcnt == BS_TONGS_MAX_BATCH) {
                (void)dt->deps.tongs_vt->write_batch(dt->deps.tongs, tbl->handles_buf, hbatch, hcnt);
                hcnt = 0u;
            }
            if (do_sz) pair_done |= (1ull << (bit >> 1));
        }
        while (do_sz && pair_done) {
            uint32_t pb = (uint32_t)__builtin_ctzll(pair_done);
            pair_done &= (pair_done - 1ull);
            uint32_t loc0 = (w << 6) | (pb << 1);
            uint32_t elem0 = base_elem + loc0;
            if (elem0 >= tbl->gpu_cap) continue;
            uint64_t lo = (uint64_t)pg->sz_cache[loc0];
            uint64_t hi = (loc0 + 1u < DTBL_PAGE_SIZE && elem0 + 1u < tbl->gpu_cap)
                              ? (uint64_t)pg->sz_cache[loc0 + 1u] : 0ull;
            sbatch[scnt++] = (bs_tongs_entry_t){
                BS_TONGS_KIND_RAW_U64, DTBL_HDR_BYTES + (elem0 >> 1) * 8u, 0ull, lo | (hi << 32), 0u, 0u
            };
            if (scnt == BS_TONGS_MAX_BATCH) {
                (void)dt->deps.tongs_vt->write_batch(dt->deps.tongs, tbl->sizes_buf, sbatch, scnt);
                scnt = 0u;
            }
        }
    }
    if (hcnt > 0u) (void)dt->deps.tongs_vt->write_batch(dt->deps.tongs, tbl->handles_buf, hbatch, hcnt);
    if (scnt > 0u) (void)dt->deps.tongs_vt->write_batch(dt->deps.tongs, tbl->sizes_buf, sbatch, scnt);
}

int p_vk_desc_table_has_dirty(const p_vk_desc_table_t *dt) { return (dt && dt->dirty_any != 0u) ? 1 : 0; }

void p_vk_desc_table_flush_dirty(p_vk_desc_table_t *dt) {
    if (!dt || !dt->dirty_any) return;
    while (dt->dirty_head) {
        dtbl_inst_t *tbl = dt->dirty_head;
        dtbl_dirty_unlink(dt, tbl);
        dtbl_page_t *pg = tbl->dirty_pages;
        tbl->dirty_pages = NULL;
        while (pg) {
            dtbl_page_t *nxt = pg->dirty_next;
            pg->dirty_next    = NULL;
            pg->in_dirty_list = 0u;
            if (!tbl->host_only && BS_BUF_ID_IS_VALID(tbl->handles_buf)) dtbl_flush_page(dt, tbl, pg);
            pg = nxt;
        }
    }
    dt->dirty_any = 0u;
}

void p_vk_desc_table_release_ds(p_vk_desc_table_t *dt, uint32_t ds_id, uint64_t retire_frame) {
    if (!dt || !dt->ds_heads || ds_id == 0u || ds_id >= VK_MAX_HOST_DS) return;
    dtbl_inst_t *cur = dt->ds_heads[ds_id];
    dt->ds_heads[ds_id] = NULL;
    while (cur) {
        dtbl_inst_t *nxt = cur->ds_next;
        dtbl_free_inst(dt, cur, retire_frame, 1);
        cur = nxt;
    }
}

void p_vk_desc_table_retarget_vtex(p_vk_desc_table_t *dt, uint32_t canon_vid, int clear_vtex) {
    if (!dt || !dt->vtex_head || canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX) return;
    uint32_t idx = dt->vtex_head[canon_vid];
    if (idx == 0u) return;
    while (idx != 0u && idx < dt->ref_cap) {
        dtbl_ref_node_t *rn = &dt->refs[idx];
        uint32_t nxt        = rn->next;
        dtbl_inst_t *tbl    = rn->tbl;
        uint32_t elem       = rn->elem;
        if (tbl && !tbl->host_only) {
            dtbl_page_t *pg = dtbl_get_page(dt, tbl, elem >> DTBL_PAGE_SHIFT, 0);
            uint32_t loc    = elem & DTBL_PAGE_MASK;
            if (pg) {
                if (clear_vtex) {
                    pg->vtex[loc]      = 0u;
                    pg->ref_node[loc]  = 0u;
                    pg->info[loc].slot = 0u;
                    pg->info[loc].gen  = 0u;
                }
                dtbl_mark_slot_dirty(dt, tbl, pg, loc);
            }
        }
        if (clear_vtex) {
            rn->tbl           = NULL;
            rn->prev          = 0u;
            rn->next          = dt->free_ref_head;
            dt->free_ref_head = idx;
        }
        idx = nxt;
    }
    if (clear_vtex) dt->vtex_head[canon_vid] = 0u;
}
