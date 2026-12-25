/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_buffer.c
 * Layer-1 opaque deep module owning Vulkan DeviceMemory slabs, Virtual Buffers,
 * sparse buffers, internal scratch/query/RT buffers, per-frame GPU rings, BDA
 * notifications, and shared UMA bulk pool access via "forge.resource.v1".
 *
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_kit_buffer.h"

#include "bs_bellows_lock.h"
#include "bs_nibbler.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_temper_contract.h"
#include "p_vk_id_pool.h"

#include <stddef.h>

#define VK_MEM_INT_CAP        (VK_WIRE_RESERVED_BUF_HI - VK_WIRE_RESERVED_BUF_LO)
#define VK_MEM_MAX_SLAB_BYTES (4ull * 1024ull * 1024ull * 1024ull)
#define VK_MEM_BDA_STACK_CAP  64u

_Static_assert(VK_MEM_MAX_SLABS == VK_MAX_HOST_MEM, "VK slab table must match VK_MAX_HOST_MEM for BDA capture/replay");
_Static_assert(VK_MEM_MAX_VBUFS == VK_MAX_HOST_BUF, "VK vbuf table must match VK_MAX_HOST_BUF for BDA capture/replay");
_Static_assert(VK_MEM_OPAQUE_ADDR_BASE >= BS_BDA_VA_BASE + ((uint64_t)BS_BDA_MAX_SLOTS << BS_BDA_SLOT_SHIFT),
               "BDA and opaque memory VA ranges overlap");

struct vk_mem_slab_ent {
    void     *cpu_map;
    uint64_t  cpu_map_bytes;
    uint64_t  byte_size;
    bs_buf_id buf_id;
    uint32_t  slab_gen;
    uint32_t  bound_img_id;
    uint32_t  bound_vbufs;
    uint32_t  bound_total;
    uint8_t   valid;
    uint8_t   is_shared;
    uint8_t   ever_bound;
    uint8_t   pad;
};

struct vk_mem_vbuf_ent {
    uint32_t  seq; /* Seqlock version: odd = writer active, even = stable */
    uint8_t   valid;
    uint8_t   is_shared;
    uint8_t   owns_buf;
    uint8_t   pad;
    uint32_t  vbuf_gen;
    uint32_t  byte_size;
    uint32_t  usage;
    uint32_t  slab_id;
    uint32_t  base_off;
    uint32_t  flags;
    uint32_t  pad2;
    bs_buf_id buf_id;
};

struct vk_mem_int_ent {
    bs_buf_id buf_id;
    uint32_t  gen;
    uint32_t  pad;
};

struct vk_mem_bda_notif {
    uint32_t  vbuf_id;
    uint32_t  base_off;
    bs_buf_id buf_id;
};

struct vk_mem_bda_vec {
    struct vk_mem_bda_notif  stack[VK_MEM_BDA_STACK_CAP];
    struct vk_mem_bda_notif *items;
    uint32_t                 count;
    uint32_t                 cap;
};

struct p_vk_kit_buffer {
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_temper_service_v1_t   *temper_svc;
    bs_nibbler_t                         *nibbler;
    bs_lock_t                             tbl_lock;
    struct vk_mem_slab_ent               *slabs;
    struct vk_mem_vbuf_ent               *vbufs;
    vk_id_pool_t                         *buf_pool;
    vk_id_pool_t                         *mem_pool;
    uint32_t                              vbuf_hi_water;
    struct vk_mem_int_ent                 int_bufs[VK_MEM_INT_CAP];
    vk_mem_bda_cb_t                       bda_cb;
    void                                 *bda_ctx;
};

/* ---------------- BDA Notification Vector Helpers ---------------- */

static void mm_bda_vec_init(struct vk_mem_bda_vec *v) {
    v->items = v->stack;
    v->count = 0u;
    v->cap   = VK_MEM_BDA_STACK_CAP;
}

static void mm_bda_vec_free(struct vk_mem_bda_vec *v) {
    if (v->items && v->items != v->stack) bs_mem_host_free(NULL, v->items);
    v->items = NULL;
    v->count = 0u;
    v->cap   = 0u;
}

static void mm_bda_vec_push(struct vk_mem_bda_vec *v, uint32_t vid, bs_buf_id bid, uint32_t off) {
    if (v->count >= v->cap) {
        uint32_t ncap = v->cap * 2u;
        struct vk_mem_bda_notif *nb = (struct vk_mem_bda_notif *)bs_mem_host_alloc(
            NULL, (uint64_t)ncap * sizeof(*nb), 16u);
        if (!nb) return;
        (void)bs_mem_copy(NULL, nb, (uint64_t)ncap * sizeof(*nb),
                          v->items, (uint64_t)v->count * sizeof(*nb));
        if (v->items != v->stack) bs_mem_host_free(NULL, v->items);
        v->items = nb;
        v->cap   = ncap;
    }
    v->items[v->count].vbuf_id  = vid;
    v->items[v->count].buf_id   = bid;
    v->items[v->count].base_off = off;
    v->count++;
}

static void mm_fire_bda(vk_mem_bda_cb_t cb, void *ctx, const struct vk_mem_bda_notif *n) {
    if (cb && n && n->vbuf_id != 0u) cb(ctx, n->vbuf_id, n->buf_id, n->base_off);
}

/* ---------------- Resource Contract & Seqlock Helpers ---------------- */

static uint64_t mm_max_slab_bytes(const p_vk_kit_buffer_t *mm) {
    uint64_t cap = VK_MEM_MAX_SLAB_BYTES;
    if (mm && mm->temper_svc && mm->temper_svc->vt && mm->temper_svc->vt->clamp_buffer_bytes) {
        uint64_t c = mm->temper_svc->vt->clamp_buffer_bytes(mm->temper_svc->temper, cap);
        if (c > 0ull && c < cap) cap = c;
    }
    return cap;
}

static bs_buf_id mm_create_buf(const p_vk_kit_buffer_t *mm, uint64_t byte_size,
                               const void *init_data, uint32_t init_len) {
    const bs_forge_resource_service_v1_t *rs = mm ? mm->res_svc : NULL;
    if (!rs || !rs->vt || !rs->vt->create_buf || byte_size == 0ull) return (bs_buf_id){ 0ull };
    return rs->vt->create_buf(rs->res, byte_size, init_data, init_len);
}

static void mm_destroy_buf(const p_vk_kit_buffer_t *mm, bs_buf_id bid, uint64_t retire_frame) {
    const bs_forge_resource_service_v1_t *rs = mm ? mm->res_svc : NULL;
    if (!rs || !rs->vt || !rs->vt->destroy_buf || !BS_BUF_ID_IS_VALID(bid)) return;
    rs->vt->destroy_buf(rs->res, bid, retire_frame);
}

static void *mm_buf_cpu_ptr(const p_vk_kit_buffer_t *mm, bs_buf_id bid, uint64_t *out_bytes) {
    if (out_bytes) *out_bytes = 0ull;
    const bs_forge_resource_service_v1_t *rs = mm ? mm->res_svc : NULL;
    if (!rs || !rs->vt || !rs->vt->get_buf_meta || !BS_BUF_ID_IS_VALID(bid)) return NULL;
    bs_core_res_meta_t meta;
    (void)bs_mem_zero(NULL, &meta, sizeof(meta));
    if (!rs->vt->get_buf_meta(rs->res, bid, &meta)) return NULL;
    if (out_bytes) *out_bytes = meta.byte_len;
    return meta.cpu_ptr;
}

static void mm_vbuf_seq_begin(struct vk_mem_vbuf_ent *vb) {
    uint32_t s = __atomic_load_n(&vb->seq, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->seq, s + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
}

static void mm_vbuf_seq_end(struct vk_mem_vbuf_ent *vb) {
    uint32_t s = __atomic_load_n(&vb->seq, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->seq, s + 1u, __ATOMIC_RELEASE);
}

static void mm_vbuf_publish_locked(struct vk_mem_vbuf_ent *vb, bs_buf_id bid,
                                   uint32_t base_off, uint8_t is_shared, uint8_t owns_buf) {
    mm_vbuf_seq_begin(vb);
    __atomic_store_n(&vb->buf_id.raw, bid.raw,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->base_off,   base_off,  __ATOMIC_RELAXED);
    __atomic_store_n(&vb->is_shared,  is_shared, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->owns_buf,   owns_buf,  __ATOMIC_RELAXED);
    mm_vbuf_seq_end(vb);
}

static void mm_vbuf_clear_locked(struct vk_mem_vbuf_ent *vb) {
    __atomic_store_n(&vb->valid,      0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->is_shared,  0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->owns_buf,   0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->buf_id.raw, 0ull, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->base_off,   0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->vbuf_gen,   0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->byte_size,  0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->usage,      0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->slab_id,    0u,   __ATOMIC_RELAXED);
    __atomic_store_n(&vb->flags,      0u,   __ATOMIC_RELAXED);
}

static int mm_ensure_tables_locked(p_vk_kit_buffer_t *mm) {
    if (!mm->slabs) {
        struct vk_mem_slab_ent *s = (struct vk_mem_slab_ent *)bs_mem_host_calloc(
            NULL, VK_MEM_MAX_SLABS, sizeof(*s));
        if (s) __atomic_store_n(&mm->slabs, s, __ATOMIC_RELEASE);
    }
    if (!mm->vbufs) {
        struct vk_mem_vbuf_ent *v = (struct vk_mem_vbuf_ent *)bs_mem_host_calloc(
            NULL, VK_MEM_MAX_VBUFS, sizeof(*v));
        if (v) __atomic_store_n(&mm->vbufs, v, __ATOMIC_RELEASE);
    }
    return (mm->slabs != NULL && mm->vbufs != NULL) ? 1 : 0;
}

static void mm_vbuf_dec_slab_bound_locked(p_vk_kit_buffer_t *mm, const struct vk_mem_vbuf_ent *vb) {
    if (!mm->slabs || !vb || !vb->valid) return;
    if (vb->slab_id > 0u && vb->slab_id < VK_MEM_MAX_SLABS) {
        struct vk_mem_slab_ent *sl = &mm->slabs[vb->slab_id];
        if (sl->valid) {
            if (sl->bound_total > 0u) sl->bound_total--;
            if (!vb->is_shared && !vb->owns_buf && BS_BUF_ID_IS_VALID(vb->buf_id) && sl->bound_vbufs > 0u) {
                sl->bound_vbufs--;
            }
        }
    }
}

static void mm_slab_ensure_dev_buf_locked(p_vk_kit_buffer_t *mm, struct vk_mem_slab_ent *sl) {
    uint64_t max_slab = mm_max_slab_bytes(mm);
    if (!sl || BS_BUF_ID_IS_VALID(sl->buf_id) ||
        sl->byte_size == 0ull || sl->byte_size > max_slab) {
        return;
    }
    uint64_t bsz = (sl->byte_size + 15ull) & ~15ull;
    if (bsz < 256ull) bsz = 256ull;
    if (bsz > max_slab) bsz = max_slab;
    sl->buf_id = mm_create_buf(mm, bsz, NULL, 0u);
}

static int mm_vbuf_materialize_dev_locked(p_vk_kit_buffer_t *mm, uint32_t vbuf_id,
                                          struct vk_mem_vbuf_ent *vb,
                                          struct vk_mem_bda_notif *out_bda) {
    if (!vb || !vb->valid) return 0;
    if (BS_BUF_ID_IS_VALID(vb->buf_id)) return 1;
    uint64_t bsz = vb->byte_size ? (((uint64_t)vb->byte_size + 15ull) & ~15ull) : 256ull;
    if (bsz > mm_max_slab_bytes(mm)) return 0;
    bs_buf_id bid = mm_create_buf(mm, bsz, NULL, 0u);
    if (!BS_BUF_ID_IS_VALID(bid)) {
        bs_nibbler_fault(mm->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "kit_buf_create_fail",
                         __func__, vbuf_id, 0u, BS_NIB_FMT_U32, "bytes", (uint32_t)bsz);
        return 0;
    }
    mm_vbuf_publish_locked(vb, bid, 0u, 0u, 1u);
    if (out_bda && (vb->flags & VK_MEM_VBUF_FLAG_BDA)) {
        out_bda->vbuf_id  = vbuf_id;
        out_bda->buf_id   = bid;
        out_bda->base_off = 0u;
    }
    return 1;
}

static int mm_vbuf_get_info_locked(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id, vk_mem_vbuf_info_t *out) {
    if (!mm->vbufs || !out || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return 0;
    const struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
    if (!vb->valid) return 0;
    out->valid     = vb->valid;
    out->is_shared = vb->is_shared;
    out->owns_buf  = vb->owns_buf;
    out->pad       = 0u;
    out->vbuf_gen  = vb->vbuf_gen;
    out->byte_size = vb->byte_size;
    out->usage     = vb->usage;
    out->slab_id   = vb->slab_id;
    out->base_off  = (!vb->owns_buf) ? vb->base_off : 0u;
    out->flags     = vb->flags;
    out->pad2      = 0u;
    out->buf_id    = vb->buf_id;
    return 1;
}

/* ---------------- Lifecycle, BDA, Retire & UMA Pool ---------------- */

p_vk_kit_buffer_t *p_vk_kit_buffer_create(const bs_forge_resource_service_v1_t *res_svc,
                                          const bs_forge_temper_service_v1_t *temper_svc,
                                          bs_nibbler_t *nibbler) {
    if (!res_svc || !res_svc->vt) return NULL;
    p_vk_kit_buffer_t *mm = (p_vk_kit_buffer_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*mm));
    if (!mm) return NULL;
    mm->res_svc    = res_svc;
    mm->temper_svc = temper_svc;
    mm->nibbler    = nibbler;
    mm->tbl_lock = (bs_lock_t)BS_LOCK_INIT;
    vk_id_pool_cfg_t bcfg = { 1u, VK_MEM_MAX_VBUFS, VK_MEM_MAX_VBUFS,
                              VK_WIRE_RESERVED_BUF_LO, VK_WIRE_RESERVED_BUF_HI };
    vk_id_pool_cfg_t mcfg = { 1u, VK_MEM_MAX_SLABS, VK_MEM_MAX_SLABS, 0u, 0u };
    mm->buf_pool = vk_id_pool_create_gen(&bcfg);
    mm->mem_pool = vk_id_pool_create_gen(&mcfg);
    if (!mm->buf_pool || !mm->mem_pool) {
        vk_id_pool_destroy(mm->buf_pool);
        vk_id_pool_destroy(mm->mem_pool);
        bs_mem_host_free(NULL, mm);
        return NULL;
    }
    return mm;
}

void p_vk_kit_buffer_destroy(p_vk_kit_buffer_t *mm) {
    if (!mm) return;
    bs_lock_lock(&mm->tbl_lock);
    if (mm->vbufs) {
        uint32_t vlim = (mm->vbuf_hi_water < VK_MEM_MAX_VBUFS) ? mm->vbuf_hi_water : (VK_MEM_MAX_VBUFS - 1u);
        for (uint32_t i = 1u; i <= vlim; i++) {
            struct vk_mem_vbuf_ent *vb = &mm->vbufs[i];
            if (vb->valid && vb->owns_buf && BS_BUF_ID_IS_VALID(vb->buf_id)) {
                mm_destroy_buf(mm, vb->buf_id, 0ull);
                vb->buf_id = (bs_buf_id){ 0ull };
            }
        }
    }
    if (mm->slabs) {
        for (uint32_t i = 1u; i < VK_MEM_MAX_SLABS; i++) {
            struct vk_mem_slab_ent *sl = &mm->slabs[i];
            if (sl->valid && BS_BUF_ID_IS_VALID(sl->buf_id)) {
                mm_destroy_buf(mm, sl->buf_id, 0ull);
                sl->buf_id = (bs_buf_id){ 0ull };
            }
        }
    }
    for (uint32_t i = 0u; i < VK_MEM_INT_CAP; i++) {
        if (BS_BUF_ID_IS_VALID(mm->int_bufs[i].buf_id)) {
            mm_destroy_buf(mm, mm->int_bufs[i].buf_id, 0ull);
            mm->int_bufs[i].buf_id = (bs_buf_id){ 0ull };
        }
    }
    struct vk_mem_slab_ent *slabs = mm->slabs;
    struct vk_mem_vbuf_ent *vbufs = mm->vbufs;
    vk_id_pool_t *bpool = mm->buf_pool;
    vk_id_pool_t *mpool = mm->mem_pool;
    mm->slabs    = NULL;
    mm->vbufs    = NULL;
    mm->buf_pool = NULL;
    mm->mem_pool = NULL;
    bs_lock_unlock(&mm->tbl_lock);
    vk_id_pool_destroy(bpool);
    vk_id_pool_destroy(mpool);
    if (slabs) bs_mem_host_free(NULL, slabs);
    if (vbufs) bs_mem_host_free(NULL, vbufs);
    bs_mem_host_free(NULL, mm);
}

static uint32_t mm_alloc_pool_id_locked(vk_id_pool_t *pool, uint32_t mode,
                                        uint32_t wanted_id, uint32_t *out_gen) {
    if (!pool) return 0u;
    if (mode == VK_ALLOC_ID_MODE_NORMAL) return vk_id_pool_alloc_gen(pool, NULL, NULL, out_gen);
    if (mode == VK_ALLOC_ID_MODE_TOP)    return vk_id_pool_alloc_top_gen(pool, out_gen);
    if (mode == VK_ALLOC_ID_MODE_CLAIM)  return vk_id_pool_claim_exclusive_gen(pool, wanted_id, out_gen) ? wanted_id : 0u;
    return 0u;
}

uint32_t p_vk_kit_buffer_alloc_buf_id(p_vk_kit_buffer_t *mm, uint32_t mode, uint32_t wanted_id, uint32_t *out_gen) {
    if (out_gen) *out_gen = 0u;
    if (!mm) return 0u;
    bs_lock_lock(&mm->tbl_lock);
    uint32_t id = mm_alloc_pool_id_locked(mm->buf_pool, mode, wanted_id, out_gen);
    bs_lock_unlock(&mm->tbl_lock);
    return id;
}

uint32_t p_vk_kit_buffer_alloc_mem_id(p_vk_kit_buffer_t *mm, uint32_t mode, uint32_t wanted_id, uint32_t *out_gen) {
    if (out_gen) *out_gen = 0u;
    if (!mm) return 0u;
    bs_lock_lock(&mm->tbl_lock);
    uint32_t id = mm_alloc_pool_id_locked(mm->mem_pool, mode, wanted_id, out_gen);
    bs_lock_unlock(&mm->tbl_lock);
    return id;
}

void p_vk_kit_buffer_set_bda_callback(p_vk_kit_buffer_t *mm, vk_mem_bda_cb_t cb, void *user_ctx) {
    if (!mm) return;
    bs_lock_lock(&mm->tbl_lock);
    mm->bda_cb  = cb;
    mm->bda_ctx = user_ctx;
    bs_lock_unlock(&mm->tbl_lock);
}

void p_vk_kit_buffer_retire_up_to(p_vk_kit_buffer_t *mm, uint64_t done_frame) {
    if (!mm || !mm->res_svc || !mm->res_svc->vt) return;
    if (mm->res_svc->vt->reap_retired) mm->res_svc->vt->reap_retired(mm->res_svc->res, done_frame);
    if (mm->res_svc->vt->commit_residency) mm->res_svc->vt->commit_residency(mm->res_svc->res);
}

void p_vk_kit_buffer_set_uma_pool(p_vk_kit_buffer_t *mm, const uint8_t *base, uint32_t byte_len) {
    if (!mm || !mm->res_svc || !mm->res_svc->vt || !mm->res_svc->vt->set_uma_pool) return;
    mm->res_svc->vt->set_uma_pool(mm->res_svc->res, base, byte_len);
}

const void *p_vk_kit_buffer_uma_ptr(const p_vk_kit_buffer_t *mm, uint32_t offset, uint32_t length) {
    if (!mm || !mm->res_svc || !mm->res_svc->vt || !mm->res_svc->vt->uma_ptr) return NULL;
    return mm->res_svc->vt->uma_ptr(mm->res_svc->res, offset, length);
}

/* ---------------- DeviceMemory Slabs ---------------- */

static void mm_slab_promote_vbufs_locked(p_vk_kit_buffer_t *mm, uint32_t slab_id, bs_buf_id bid,
                                         uint64_t retire_frame, vk_mem_bda_cb_t bda_cb,
                                         struct vk_mem_bda_vec *pending) {
    uint32_t vlim = (mm->vbuf_hi_water < VK_MEM_MAX_VBUFS) ? mm->vbuf_hi_water : (VK_MEM_MAX_VBUFS - 1u);
    for (uint32_t bi = 1u; bi <= vlim; bi++) {
        struct vk_mem_vbuf_ent *vb = &mm->vbufs[bi];
        if (!vb->valid || vb->slab_id != slab_id) continue;
        mm->slabs[slab_id].ever_bound = 1u;
        uint8_t   old_own = vb->owns_buf;
        bs_buf_id old_bid = vb->buf_id;
        mm_vbuf_publish_locked(vb, bid, vb->base_off, 1u, 0u);
        if (old_own && BS_BUF_ID_IS_VALID(old_bid)) mm_destroy_buf(mm, old_bid, retire_frame);
        if (bda_cb && (vb->flags & VK_MEM_VBUF_FLAG_BDA)) {
            mm_bda_vec_push(pending, bi, bid, vb->base_off);
        }
    }
}

int p_vk_kit_buffer_slab_create_shared(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t slab_gen,
                                  uint64_t byte_size, const char *import_path_or_null,
                                  void *external_host_ptr_or_null, uint64_t retire_frame) {
    if (!mm || !mm->res_svc || !mm->res_svc->vt || slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS) return 0;
    uint64_t max_slab = mm_max_slab_bytes(mm);
    if (byte_size > max_slab) return 0;
    uint64_t aligned_sz = byte_size ? ((byte_size + 16383ull) & ~16383ull) : 16384ull;
    if (aligned_sz > max_slab) aligned_sz = byte_size ? byte_size : max_slab;

    bs_buf_id bid = { 0ull };
    if (external_host_ptr_or_null) {
        if (!mm->res_svc->vt->create_buf_nocopy) return 0;
        bid = mm->res_svc->vt->create_buf_nocopy(mm->res_svc->res, external_host_ptr_or_null, aligned_sz);
    } else if (import_path_or_null && import_path_or_null[0] != '\0') {
        if (!mm->res_svc->vt->import_shared_buf) return 0;
        bid = mm->res_svc->vt->import_shared_buf(mm->res_svc->res, import_path_or_null, aligned_sz, 1u);
    } else {
        bid = mm_create_buf(mm, aligned_sz, NULL, 0u);
    }
    if (!BS_BUF_ID_IS_VALID(bid)) return 0;

    uint64_t actual_sz = 0ull;
    void *uma_ptr = mm_buf_cpu_ptr(mm, bid, &actual_sz);
    if (!uma_ptr) {
        mm_destroy_buf(mm, bid, 0ull);
        return 0;
    }
    uint64_t map_bytes = actual_sz ? actual_sz : aligned_sz;

    struct vk_mem_bda_vec pending;
    mm_bda_vec_init(&pending);
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (!mm_ensure_tables_locked(mm)) {
        bs_lock_unlock(&mm->tbl_lock);
        mm_destroy_buf(mm, bid, 0ull);
        return 0;
    }
    if (mm->mem_pool) (void)vk_id_pool_claim(mm->mem_pool, slab_id);
    struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
    uint32_t old_bound_total = sl->valid ? sl->bound_total : 0u;
    if (sl->valid && BS_BUF_ID_IS_VALID(sl->buf_id)) {
        mm_destroy_buf(mm, sl->buf_id, sl->ever_bound ? retire_frame : 0ull);
    }
    (void)bs_mem_zero(NULL, sl, sizeof(*sl));
    sl->cpu_map       = uma_ptr;
    sl->cpu_map_bytes = map_bytes;
    sl->byte_size     = map_bytes;
    sl->buf_id        = bid;
    sl->slab_gen      = slab_gen;
    sl->bound_total   = old_bound_total;
    sl->valid         = 1u;
    sl->is_shared     = 1u;

    bda_cb  = mm->bda_cb;
    bda_ctx = mm->bda_ctx;
    if (old_bound_total > 0u) {
        mm_slab_promote_vbufs_locked(mm, slab_id, bid, retire_frame, bda_cb, &pending);
    }
    bs_lock_unlock(&mm->tbl_lock);

    for (uint32_t i = 0u; i < pending.count; i++) mm_fire_bda(bda_cb, bda_ctx, &pending.items[i]);
    mm_bda_vec_free(&pending);
    return 1;
}

int p_vk_kit_buffer_slab_create_device(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t slab_gen,
                                  uint64_t byte_size, uint64_t retire_frame) {
    if (!mm || slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS || byte_size > mm_max_slab_bytes(mm)) return 0;
    uint64_t budget = 0ull, usage = 0ull;
    if (mm->res_svc && mm->res_svc->vt && mm->res_svc->vt->get_budget_usage) {
        mm->res_svc->vt->get_budget_usage(mm->res_svc->res, &budget, &usage);
    }
    if (budget > 0ull && byte_size > 0ull) {
        uint64_t safe_budget = (budget * 3ull) / 4ull;
        if (usage >= safe_budget || byte_size > safe_budget - usage) return 0;
    }
    bs_lock_lock(&mm->tbl_lock);
    if (!mm_ensure_tables_locked(mm)) { bs_lock_unlock(&mm->tbl_lock); return 0; }
    struct vk_mem_slab_ent next;
    (void)bs_mem_zero(NULL, &next, sizeof(next));
    next.valid     = 1u;
    next.slab_gen  = slab_gen;
    next.byte_size = byte_size;
    mm_slab_ensure_dev_buf_locked(mm, &next);
    if (byte_size > 0ull && !BS_BUF_ID_IS_VALID(next.buf_id)) {
        bs_lock_unlock(&mm->tbl_lock);
        return 0;
    }
    struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
    if (sl->valid && BS_BUF_ID_IS_VALID(sl->buf_id)) {
        mm_destroy_buf(mm, sl->buf_id, sl->ever_bound ? retire_frame : 0ull);
    }
    if (mm->mem_pool) (void)vk_id_pool_claim(mm->mem_pool, slab_id);
    (void)bs_mem_copy(NULL, sl, sizeof(*sl), &next, sizeof(next));
    bs_lock_unlock(&mm->tbl_lock);
    return 1;
}

void p_vk_kit_buffer_slab_destroy(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t slab_gen,
                             uint64_t retire_frame) {
    if (!mm || slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS) return;
    struct vk_mem_bda_vec unbind;
    mm_bda_vec_init(&unbind);
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (mm->slabs) {
        struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
        if (sl->valid && (slab_gen == 0u || sl->slab_gen == slab_gen)) {
            bda_cb  = mm->bda_cb;
            bda_ctx = mm->bda_ctx;
            if (mm->vbufs && sl->bound_total > 0u) {
                uint32_t vlim = (mm->vbuf_hi_water < VK_MEM_MAX_VBUFS) ? mm->vbuf_hi_water : (VK_MEM_MAX_VBUFS - 1u);
                for (uint32_t bi = 1u; bi <= vlim; bi++) {
                    struct vk_mem_vbuf_ent *vb = &mm->vbufs[bi];
                    if (!vb->valid || vb->slab_id != slab_id) continue;
                    mm_vbuf_seq_begin(vb);
                    __atomic_store_n(&vb->slab_id, 0u, __ATOMIC_RELAXED);
                    if (!vb->owns_buf) {
                        __atomic_store_n(&vb->buf_id.raw, 0ull, __ATOMIC_RELAXED);
                        __atomic_store_n(&vb->base_off,   0u,   __ATOMIC_RELAXED);
                        __atomic_store_n(&vb->is_shared,  0u,   __ATOMIC_RELAXED);
                        __atomic_store_n(&vb->owns_buf,   0u,   __ATOMIC_RELAXED);
                    }
                    mm_vbuf_seq_end(vb);
                    if (vb->owns_buf) continue;
                    if (bda_cb && (vb->flags & VK_MEM_VBUF_FLAG_BDA)) {
                        mm_bda_vec_push(&unbind, bi, (bs_buf_id){ 0ull }, 0u);
                    }
                }
            }
            if (BS_BUF_ID_IS_VALID(sl->buf_id)) {
                mm_destroy_buf(mm, sl->buf_id, sl->ever_bound ? retire_frame : 0ull);
            }
            (void)bs_mem_zero(NULL, sl, sizeof(*sl));
        }
    }
    if (mm->mem_pool) vk_id_pool_free_gen(mm->mem_pool, slab_id, slab_gen);
    bs_lock_unlock(&mm->tbl_lock);

    for (uint32_t i = 0u; i < unbind.count; i++) mm_fire_bda(bda_cb, bda_ctx, &unbind.items[i]);
    mm_bda_vec_free(&unbind);
}

void *p_vk_kit_buffer_slab_cpu_map(const p_vk_kit_buffer_t *mm, uint32_t slab_id, uint64_t *out_bytes) {
    if (out_bytes) *out_bytes = 0ull;
    if (!mm || slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS) return NULL;
    void     *ptr = NULL;
    uint64_t  bsz = 0ull;
    bs_buf_id bid = { 0ull };
    bs_lock_t *lk = (bs_lock_t *)(uintptr_t)&mm->tbl_lock;
    bs_lock_lock(lk);
    if (mm->slabs && mm->slabs[slab_id].valid) {
        const struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
        ptr = sl->is_shared ? sl->cpu_map : NULL;
        bsz = sl->is_shared ? sl->byte_size : 0ull;
        bid = sl->buf_id;
    }
    bs_lock_unlock(lk);
    if (!ptr && BS_BUF_ID_IS_VALID(bid)) ptr = mm_buf_cpu_ptr(mm, bid, &bsz);
    if (out_bytes) *out_bytes = bsz;
    return ptr;
}

int p_vk_kit_buffer_slab_get_info(const p_vk_kit_buffer_t *mm, uint32_t slab_id, vk_mem_slab_info_t *out) {
    if (!mm || !out || slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS) return 0;
    bs_lock_t *lk = (bs_lock_t *)(uintptr_t)&mm->tbl_lock;
    bs_lock_lock(lk);
    if (!mm->slabs || !mm->slabs[slab_id].valid) { bs_lock_unlock(lk); return 0; }
    const struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
    out->valid         = sl->valid;
    out->is_shared     = sl->is_shared;
    out->pad           = 0u;
    out->slab_gen      = sl->slab_gen;
    out->bound_img_id  = sl->bound_img_id;
    out->pad2          = 0u;
    out->buf_id        = sl->buf_id;
    out->byte_size     = sl->byte_size;
    out->cpu_map_bytes = sl->cpu_map_bytes;
    bs_lock_unlock(lk);
    return 1;
}

int p_vk_kit_buffer_slab_bind_image(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t img_id) {
    if (!mm || slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS) return 0;
    bs_lock_lock(&mm->tbl_lock);
    if (!mm->slabs || !mm->slabs[slab_id].valid) { bs_lock_unlock(&mm->tbl_lock); return 0; }
    struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
    sl->bound_img_id = img_id;
    sl->ever_bound   = 1u;
    if (!sl->is_shared && BS_BUF_ID_IS_VALID(sl->buf_id) && sl->bound_vbufs == 0u) {
        mm_destroy_buf(mm, sl->buf_id, 0ull);
        sl->buf_id = (bs_buf_id){ 0ull };
    }
    bs_lock_unlock(&mm->tbl_lock);
    return 1;
}

/* ---------------- Virtual Buffers & Sparse Buffers ---------------- */

int p_vk_kit_buffer_vbuf_create(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t vbuf_gen,
                           uint32_t byte_size, uint32_t usage, uint64_t retire_frame) {
    if (!mm) return 0;
    if (vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) {
        bs_nibbler_fault(mm->nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "vbuf_slot_oob",
                         __func__, vbuf_id, vbuf_gen, BS_NIB_FMT_U32, "max", VK_MEM_MAX_VBUFS - 1u);
        return 0;
    }
    struct vk_mem_bda_notif bda = { 0u, 0u, { 0ull } };
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (!mm_ensure_tables_locked(mm)) { bs_lock_unlock(&mm->tbl_lock); return 0; }
    if (mm->buf_pool) (void)vk_id_pool_claim(mm->buf_pool, vbuf_id);
    if (vbuf_id > mm->vbuf_hi_water) mm->vbuf_hi_water = vbuf_id;
    struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
    mm_vbuf_dec_slab_bound_locked(mm, vb);
    uint8_t   old_valid = vb->valid;
    uint8_t   old_own   = vb->owns_buf;
    bs_buf_id old_bid   = vb->buf_id;
    uint32_t  old_flags = vb->flags;
    mm_vbuf_seq_begin(vb);
    mm_vbuf_clear_locked(vb);
    __atomic_store_n(&vb->valid,     1u,        __ATOMIC_RELAXED);
    __atomic_store_n(&vb->vbuf_gen,  vbuf_gen,  __ATOMIC_RELAXED);
    __atomic_store_n(&vb->byte_size, byte_size, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->usage,     usage,     __ATOMIC_RELAXED);
    __atomic_store_n(&vb->flags,     ((usage & VK_MEM_USAGE_BDA) != 0u) ? VK_MEM_VBUF_FLAG_BDA : 0u,
                     __ATOMIC_RELAXED);
    mm_vbuf_seq_end(vb);
    if (old_valid && old_own && BS_BUF_ID_IS_VALID(old_bid)) mm_destroy_buf(mm, old_bid, retire_frame);
    if (old_valid && (old_flags & VK_MEM_VBUF_FLAG_BDA) && BS_BUF_ID_IS_VALID(old_bid)) {
        bda.vbuf_id = vbuf_id;
        bda_cb      = mm->bda_cb;
        bda_ctx     = mm->bda_ctx;
    }
    bs_lock_unlock(&mm->tbl_lock);
    mm_fire_bda(bda_cb, bda_ctx, &bda);
    return 1;
}

int p_vk_kit_buffer_vbuf_bind(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t slab_id,
                         uint64_t slab_offset, uint64_t retire_frame,
                         vk_mem_vbuf_info_t *out_info) {
    if (!mm || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS ||
        slab_id == 0u || slab_id >= VK_MEM_MAX_SLABS) {
        return 0;
    }
    struct vk_mem_bda_notif bda = { 0u, 0u, { 0ull } };
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (!mm->slabs || !mm->vbufs) { bs_lock_unlock(&mm->tbl_lock); return 0; }
    struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
    struct vk_mem_slab_ent *sl = &mm->slabs[slab_id];
    if (!vb->valid || !sl->valid) { bs_lock_unlock(&mm->tbl_lock); return 0; }

    mm_vbuf_dec_slab_bound_locked(mm, vb);
    if (vb->owns_buf && BS_BUF_ID_IS_VALID(vb->buf_id)) {
        bs_buf_id old_bid = vb->buf_id;
        mm_vbuf_publish_locked(vb, (bs_buf_id){ 0ull }, vb->base_off, vb->is_shared, 0u);
        mm_destroy_buf(mm, old_bid, retire_frame);
    }
    mm_vbuf_seq_begin(vb);
    __atomic_store_n(&vb->slab_id, slab_id, __ATOMIC_RELAXED);
    mm_vbuf_seq_end(vb);
    sl->bound_total++;
    if (sl->is_shared && BS_BUF_ID_IS_VALID(sl->buf_id)) {
        sl->ever_bound = 1u;
        mm_vbuf_publish_locked(vb, sl->buf_id, (uint32_t)slab_offset, 1u, 0u);
        if (vb->flags & VK_MEM_VBUF_FLAG_BDA) {
            bda.vbuf_id = vbuf_id; bda.buf_id = sl->buf_id; bda.base_off = (uint32_t)slab_offset;
        }
    } else {
        if (!BS_BUF_ID_IS_VALID(sl->buf_id) && slab_offset + (uint64_t)vb->byte_size <= sl->byte_size) {
            mm_slab_ensure_dev_buf_locked(mm, sl);
        }
        if (BS_BUF_ID_IS_VALID(sl->buf_id) && slab_offset + (uint64_t)vb->byte_size <= sl->byte_size) {
            sl->bound_vbufs++;
            sl->ever_bound = 1u;
            mm_vbuf_publish_locked(vb, sl->buf_id, (uint32_t)slab_offset, 0u, 0u);
            if (vb->flags & VK_MEM_VBUF_FLAG_BDA) {
                bda.vbuf_id = vbuf_id; bda.buf_id = sl->buf_id; bda.base_off = (uint32_t)slab_offset;
            }
        } else if (!mm_vbuf_materialize_dev_locked(mm, vbuf_id, vb, &bda)) {
            if (sl->bound_total > 0u) sl->bound_total--;
            mm_vbuf_seq_begin(vb);
            __atomic_store_n(&vb->slab_id, 0u, __ATOMIC_RELAXED);
            mm_vbuf_seq_end(vb);
            bs_lock_unlock(&mm->tbl_lock);
            return 0;
        }
    }
    if (out_info) mm_vbuf_get_info_locked(mm, vbuf_id, out_info);
    bda_cb  = mm->bda_cb;
    bda_ctx = mm->bda_ctx;
    bs_lock_unlock(&mm->tbl_lock);
    mm_fire_bda(bda_cb, bda_ctx, &bda);
    return 1;
}

void p_vk_kit_buffer_vbuf_destroy(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t vbuf_gen,
                             uint64_t retire_frame) {
    if (!mm || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return;
    struct vk_mem_bda_notif bda = { 0u, 0u, { 0ull } };
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (mm->vbufs) {
        struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
        if (vb->valid && (vbuf_gen == 0u || vb->vbuf_gen == vbuf_gen)) {
            mm_vbuf_dec_slab_bound_locked(mm, vb);
            uint8_t   old_own   = vb->owns_buf;
            bs_buf_id old_bid   = vb->buf_id;
            uint32_t  old_flags = vb->flags;
            mm_vbuf_seq_begin(vb);
            mm_vbuf_clear_locked(vb);
            mm_vbuf_seq_end(vb);
            if (old_own && BS_BUF_ID_IS_VALID(old_bid)) mm_destroy_buf(mm, old_bid, retire_frame);
            if ((old_flags & VK_MEM_VBUF_FLAG_BDA) && BS_BUF_ID_IS_VALID(old_bid)) {
                bda.vbuf_id = vbuf_id;
                bda_cb      = mm->bda_cb;
                bda_ctx     = mm->bda_ctx;
            }
        }
    }
    if (mm->buf_pool) vk_id_pool_free_gen(mm->buf_pool, vbuf_id, vbuf_gen);
    bs_lock_unlock(&mm->tbl_lock);
    mm_fire_bda(bda_cb, bda_ctx, &bda);
}

int p_vk_kit_buffer_vbuf_resolve(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, vk_mem_vbuf_binding_t *out) {
    if (!mm || !out || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return 0;
    if (p_vk_kit_buffer_vbuf_resolve_ro(mm, vbuf_id, out)) return 1;
    struct vk_mem_bda_notif bda = { 0u, 0u, { 0ull } };
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (!mm->vbufs || !mm->vbufs[vbuf_id].valid) { bs_lock_unlock(&mm->tbl_lock); return 0; }
    struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
    if (!BS_BUF_ID_IS_VALID(vb->buf_id) && !mm_vbuf_materialize_dev_locked(mm, vbuf_id, vb, &bda)) {
        bs_lock_unlock(&mm->tbl_lock);
        return 0;
    }
    out->buf_id    = vb->buf_id;
    out->base_off  = (!vb->owns_buf) ? vb->base_off : 0u;
    out->is_shared = vb->is_shared;
    out->owns_buf  = vb->owns_buf;
    out->pad       = 0u;
    bda_cb  = mm->bda_cb;
    bda_ctx = mm->bda_ctx;
    bs_lock_unlock(&mm->tbl_lock);
    mm_fire_bda(bda_cb, bda_ctx, &bda);
    return 1;
}

int p_vk_kit_buffer_vbuf_resolve_ro(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id, vk_mem_vbuf_binding_t *out) {
    if (!mm || !out || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return 0;
    const struct vk_mem_vbuf_ent *vbufs = __atomic_load_n(&mm->vbufs, __ATOMIC_ACQUIRE);
    if (!vbufs) return 0;
    const struct vk_mem_vbuf_ent *vb = &vbufs[vbuf_id];
    for (;;) {
        uint32_t s1 = __atomic_load_n(&vb->seq, __ATOMIC_ACQUIRE);
        if (s1 & 1u) { __asm__ volatile("yield"); continue; }
        uint8_t  valid = __atomic_load_n(&vb->valid,      __ATOMIC_RELAXED);
        uint64_t raw   = __atomic_load_n(&vb->buf_id.raw, __ATOMIC_RELAXED);
        uint32_t off   = __atomic_load_n(&vb->base_off,   __ATOMIC_RELAXED);
        uint8_t  sh    = __atomic_load_n(&vb->is_shared,  __ATOMIC_RELAXED);
        uint8_t  own   = __atomic_load_n(&vb->owns_buf,   __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&vb->seq, __ATOMIC_RELAXED);
        if (s1 == s2) {
            if (!valid || raw == 0ull) return 0;
            out->buf_id    = (bs_buf_id){ raw };
            out->base_off  = (!own) ? off : 0u;
            out->is_shared = sh;
            out->owns_buf  = own;
            out->pad       = 0u;
            return 1;
        }
    }
}

int p_vk_kit_buffer_vbuf_get_info(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id, vk_mem_vbuf_info_t *out) {
    if (!mm || !out || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return 0;
    const struct vk_mem_vbuf_ent *vbufs = __atomic_load_n(&mm->vbufs, __ATOMIC_ACQUIRE);
    if (!vbufs) return 0;
    const struct vk_mem_vbuf_ent *vb = &vbufs[vbuf_id];
    for (;;) {
        uint32_t s1 = __atomic_load_n(&vb->seq, __ATOMIC_ACQUIRE);
        if (s1 & 1u) { __asm__ volatile("yield"); continue; }
        uint8_t  valid = __atomic_load_n(&vb->valid,      __ATOMIC_RELAXED);
        uint8_t  sh    = __atomic_load_n(&vb->is_shared,  __ATOMIC_RELAXED);
        uint8_t  own   = __atomic_load_n(&vb->owns_buf,   __ATOMIC_RELAXED);
        uint32_t vgen  = __atomic_load_n(&vb->vbuf_gen,   __ATOMIC_RELAXED);
        uint32_t bsz   = __atomic_load_n(&vb->byte_size,  __ATOMIC_RELAXED);
        uint32_t usg   = __atomic_load_n(&vb->usage,      __ATOMIC_RELAXED);
        uint32_t sid   = __atomic_load_n(&vb->slab_id,    __ATOMIC_RELAXED);
        uint32_t off   = __atomic_load_n(&vb->base_off,   __ATOMIC_RELAXED);
        uint32_t flg   = __atomic_load_n(&vb->flags,      __ATOMIC_RELAXED);
        uint64_t raw   = __atomic_load_n(&vb->buf_id.raw, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&vb->seq, __ATOMIC_RELAXED);
        if (s1 == s2) {
            if (!valid) return 0;
            out->valid     = valid;
            out->is_shared = sh;
            out->owns_buf  = own;
            out->pad       = 0u;
            out->vbuf_gen  = vgen;
            out->byte_size = bsz;
            out->usage     = usg;
            out->slab_id   = sid;
            out->base_off  = (!own) ? off : 0u;
            out->flags     = flg;
            out->pad2      = 0u;
            out->buf_id    = (bs_buf_id){ raw };
            return 1;
        }
    }
}

const void *p_vk_kit_buffer_vbuf_cpu_ptr(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id,
                                    uint64_t offset, uint64_t length) {
    if (!mm || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return NULL;
    const void *res = NULL;
    bs_lock_t *lk = (bs_lock_t *)(uintptr_t)&mm->tbl_lock;
    bs_lock_lock(lk);
    if (mm->vbufs && mm->slabs) {
        const struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
        if (vb->valid && vb->is_shared && vb->slab_id > 0u && vb->slab_id < VK_MEM_MAX_SLABS) {
            const struct vk_mem_slab_ent *sl = &mm->slabs[vb->slab_id];
            if (sl->valid && sl->cpu_map) {
                uint64_t total_off = (uint64_t)vb->base_off + offset;
                if (total_off <= sl->cpu_map_bytes && length <= sl->cpu_map_bytes - total_off) {
                    res = (const uint8_t *)sl->cpu_map + total_off;
                }
            }
        }
    }
    bs_lock_unlock(lk);
    return res;
}

void p_vk_kit_buffer_vbuf_set_flag(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t flag_bit, int enabled) {
    if (!mm || vbuf_id == 0u || vbuf_id >= VK_MEM_MAX_VBUFS) return;
    struct vk_mem_bda_notif bda = { 0u, 0u, { 0ull } };
    vk_mem_bda_cb_t bda_cb  = NULL;
    void           *bda_ctx = NULL;

    bs_lock_lock(&mm->tbl_lock);
    if (mm->vbufs && mm->vbufs[vbuf_id].valid) {
        struct vk_mem_vbuf_ent *vb = &mm->vbufs[vbuf_id];
        uint32_t nflg = enabled ? (vb->flags | flag_bit) : (vb->flags & ~flag_bit);
        mm_vbuf_seq_begin(vb);
        __atomic_store_n(&vb->flags, nflg, __ATOMIC_RELAXED);
        mm_vbuf_seq_end(vb);
        if (enabled && (flag_bit & VK_MEM_VBUF_FLAG_BDA) && BS_BUF_ID_IS_VALID(vb->buf_id)) {
            bda.vbuf_id  = vbuf_id;
            bda.buf_id   = vb->buf_id;
            bda.base_off = vb->owns_buf ? 0u : vb->base_off;
            bda_cb       = mm->bda_cb;
            bda_ctx      = mm->bda_ctx;
        }
    }
    bs_lock_unlock(&mm->tbl_lock);
    mm_fire_bda(bda_cb, bda_ctx, &bda);
}

int p_vk_kit_buffer_sparse_create_buf(p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen,
                                 uint64_t byte_size, uint32_t sparse_page_size,
                                 uint64_t retire_frame) {
    if (!mm || !mm->res_svc || !mm->res_svc->vt || !mm->res_svc->vt->create_sparse_buf) return 0;
    if (slot == 0u || slot >= VK_MEM_MAX_VBUFS) return 0;
    bs_core_sparse_buffer_desc_t sbd;
    (void)bs_mem_zero(NULL, &sbd, sizeof(sbd));
    sbd.slot             = slot;
    sbd.gen              = gen ? gen : 1u;
    sbd.byte_size        = byte_size;
    sbd.sparse_page_size = sparse_page_size ? sparse_page_size : BS_CORE_SPARSE_PAGE_64K;
    bs_buf_id bid = mm->res_svc->vt->create_sparse_buf(mm->res_svc->res, &sbd);
    if (!BS_BUF_ID_IS_VALID(bid)) return 0;

    bs_lock_lock(&mm->tbl_lock);
    if (!mm_ensure_tables_locked(mm)) {
        bs_lock_unlock(&mm->tbl_lock);
        mm_destroy_buf(mm, bid, 0ull);
        return 0;
    }
    if (mm->buf_pool) (void)vk_id_pool_claim(mm->buf_pool, slot);
    if (slot > mm->vbuf_hi_water) mm->vbuf_hi_water = slot;
    struct vk_mem_vbuf_ent *vb = &mm->vbufs[slot];
    mm_vbuf_dec_slab_bound_locked(mm, vb);
    if (vb->valid && vb->owns_buf && BS_BUF_ID_IS_VALID(vb->buf_id)) {
        mm_destroy_buf(mm, vb->buf_id, retire_frame);
    }
    mm_vbuf_seq_begin(vb);
    mm_vbuf_clear_locked(vb);
    __atomic_store_n(&vb->valid,      1u,      __ATOMIC_RELAXED);
    __atomic_store_n(&vb->owns_buf,   1u,      __ATOMIC_RELAXED);
    __atomic_store_n(&vb->buf_id.raw, bid.raw, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->vbuf_gen,  sbd.gen, __ATOMIC_RELAXED);
    __atomic_store_n(&vb->byte_size, (byte_size > UINT32_MAX) ? UINT32_MAX : (uint32_t)byte_size,
                     __ATOMIC_RELAXED);
    mm_vbuf_seq_end(vb);
    bs_lock_unlock(&mm->tbl_lock);
    return 1;
}

/* ---------------- Unified Host-Buf Resolution & Internal Buffers ---------------- */

bs_buf_id p_vk_kit_buffer_buf_resolve_internal(const p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen) {
    if (!mm || int_slot < VK_WIRE_RESERVED_BUF_LO || int_slot >= VK_WIRE_RESERVED_BUF_HI) {
        return (bs_buf_id){ 0ull };
    }
    const struct vk_mem_int_ent *e = &mm->int_bufs[int_slot - VK_WIRE_RESERVED_BUF_LO];
    bs_buf_id bid = { __atomic_load_n(&e->buf_id.raw, __ATOMIC_ACQUIRE) };
    uint32_t  g   = __atomic_load_n(&e->gen, __ATOMIC_RELAXED);
    if (!BS_BUF_ID_IS_VALID(bid)) return (bs_buf_id){ 0ull };
    if (int_gen != 0u && g != 0u && g != int_gen) return (bs_buf_id){ 0ull };
    return bid;
}

bs_buf_id p_vk_kit_buffer_resolve_buf(p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen, uint32_t *out_base_off) {
    if (out_base_off) *out_base_off = 0u;
    if (!mm || slot == 0u) return (bs_buf_id){ 0ull };
    if (slot >= VK_WIRE_RESERVED_BUF_LO && slot < VK_WIRE_RESERVED_BUF_HI) {
        return p_vk_kit_buffer_buf_resolve_internal(mm, slot, gen);
    }
    vk_mem_vbuf_binding_t bind;
    if (p_vk_kit_buffer_vbuf_resolve(mm, slot, &bind)) {
        if (out_base_off) *out_base_off = bind.base_off;
        return bind.buf_id;
    }
    return (bs_buf_id){ 0ull };
}

bs_buf_id p_vk_kit_buffer_resolve_buf_ro(const p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen,
                                    uint32_t *out_base_off) {
    if (out_base_off) *out_base_off = 0u;
    if (!mm || slot == 0u) return (bs_buf_id){ 0ull };
    if (slot >= VK_WIRE_RESERVED_BUF_LO && slot < VK_WIRE_RESERVED_BUF_HI) {
        return p_vk_kit_buffer_buf_resolve_internal(mm, slot, gen);
    }
    vk_mem_vbuf_binding_t bind;
    if (p_vk_kit_buffer_vbuf_resolve_ro(mm, slot, &bind)) {
        if (out_base_off) *out_base_off = bind.base_off;
        return bind.buf_id;
    }
    return (bs_buf_id){ 0ull };
}

uint64_t p_vk_kit_buffer_avail_bytes(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id,
                                uint32_t rel_off, uint64_t explicit_size) {
    if (vbuf_id == 0u) return 0ull;
    vk_mem_vbuf_info_t vbi;
    if (!mm || !p_vk_kit_buffer_vbuf_get_info(mm, vbuf_id, &vbi) || !vbi.valid) return UINT64_MAX;
    uint64_t rem = ((uint64_t)vbi.byte_size > (uint64_t)rel_off)
                   ? ((uint64_t)vbi.byte_size - (uint64_t)rel_off) : 0ull;
    if (explicit_size == (UINT64_MAX - 1ull)) return 0ull;
    if (explicit_size > 0ull && explicit_size != UINT64_MAX && explicit_size < rem) return explicit_size;
    return rem;
}

bs_buf_id p_vk_kit_buffer_create_shared_buf(p_vk_kit_buffer_t *mm, uint64_t byte_size) {
    return mm_create_buf(mm, byte_size, NULL, 0u);
}

void p_vk_kit_buffer_destroy_buf(p_vk_kit_buffer_t *mm, bs_buf_id buf_id, uint64_t retire_frame) {
    mm_destroy_buf(mm, buf_id, retire_frame);
}

bs_buf_id p_vk_kit_buffer_buf_create_internal(p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen,
                                         uint64_t byte_size, const void *init_data, uint32_t init_len,
                                         uint64_t retire_frame) {
    if (!mm || int_slot < VK_WIRE_RESERVED_BUF_LO || int_slot >= VK_WIRE_RESERVED_BUF_HI) {
        return (bs_buf_id){ 0ull };
    }
    bs_buf_id bid = mm_create_buf(mm, byte_size, init_data, init_len);
    if (!BS_BUF_ID_IS_VALID(bid)) return bid;
    uint32_t idx = int_slot - VK_WIRE_RESERVED_BUF_LO;
    bs_lock_lock(&mm->tbl_lock);
    bs_buf_id old_bid = mm->int_bufs[idx].buf_id;
    __atomic_store_n(&mm->int_bufs[idx].gen, int_gen ? int_gen : 1u, __ATOMIC_RELAXED);
    __atomic_store_n(&mm->int_bufs[idx].buf_id.raw, bid.raw, __ATOMIC_RELEASE);
    bs_lock_unlock(&mm->tbl_lock);
    if (BS_BUF_ID_IS_VALID(old_bid)) mm_destroy_buf(mm, old_bid, retire_frame);
    return bid;
}

void p_vk_kit_buffer_buf_destroy_internal(p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen,
                                     uint64_t retire_frame) {
    if (!mm || int_slot < VK_WIRE_RESERVED_BUF_LO || int_slot >= VK_WIRE_RESERVED_BUF_HI) return;
    uint32_t idx = int_slot - VK_WIRE_RESERVED_BUF_LO;
    bs_buf_id old_bid = { 0ull };
    bs_lock_lock(&mm->tbl_lock);
    if (BS_BUF_ID_IS_VALID(mm->int_bufs[idx].buf_id) &&
        (int_gen == 0u || mm->int_bufs[idx].gen == int_gen)) {
        old_bid = mm->int_bufs[idx].buf_id;
        __atomic_store_n(&mm->int_bufs[idx].buf_id.raw, 0ull, __ATOMIC_RELEASE);
        __atomic_store_n(&mm->int_bufs[idx].gen, 0u, __ATOMIC_RELAXED);
    }
    bs_lock_unlock(&mm->tbl_lock);
    if (BS_BUF_ID_IS_VALID(old_bid)) mm_destroy_buf(mm, old_bid, retire_frame);
}

void *p_vk_kit_buffer_buf_cpu_ptr(const p_vk_kit_buffer_t *mm, bs_buf_id buf_id, uint64_t *out_bytes) {
    return mm_buf_cpu_ptr(mm, buf_id, out_bytes);
}

bs_gpu_addr_t p_vk_kit_buffer_buf_gpu_addr(const p_vk_kit_buffer_t *mm, bs_buf_id buf_id) {
    const bs_forge_resource_service_v1_t *rs = mm ? mm->res_svc : NULL;
    if (!rs || !rs->vt || !rs->vt->get_buf_meta || !BS_BUF_ID_IS_VALID(buf_id)) return 0ull;
    bs_core_res_meta_t meta;
    (void)bs_mem_zero(NULL, &meta, sizeof(meta));
    return rs->vt->get_buf_meta(rs->res, buf_id, &meta) ? (bs_gpu_addr_t)meta.gpu_id : 0ull;
}

void *p_vk_kit_buffer_int_buf_cpu_ptr(const p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen,
                                 uint64_t *out_bytes) {
    bs_buf_id bid = p_vk_kit_buffer_buf_resolve_internal(mm, int_slot, int_gen);
    return mm_buf_cpu_ptr(mm, bid, out_bytes);
}

/* ---------------- Per-Frame GPU Bump Ring ---------------- */

int p_vk_kit_buffer_ring_init(p_vk_kit_buffer_t *mm, vk_mem_gpu_ring_t *ring,
                         uint32_t int_slot, uint32_t int_gen,
                         uint32_t frame_count, uint32_t slice_bytes,
                         uint32_t base_offset, uint64_t retire_frame) {
    if (!mm || !ring || frame_count == 0u || slice_bytes == 0u) return BS_CORE_ERR_INVALID;
    uint64_t total64 = (uint64_t)base_offset + (uint64_t)frame_count * (uint64_t)slice_bytes;
    if (total64 > UINT32_MAX) return BS_CORE_ERR_INVALID;
    uint32_t g = int_gen ? int_gen : 1u;
    bs_buf_id bid = p_vk_kit_buffer_buf_create_internal(mm, int_slot, g, total64, NULL, 0u, retire_frame);
    if (!BS_BUF_ID_IS_VALID(bid)) return BS_CORE_ERR_DEVICE;
    (void)bs_mem_zero(NULL, ring, sizeof(*ring));
    ring->buf_id      = bid;
    ring->int_slot    = int_slot;
    ring->int_gen     = g;
    ring->frame_count = frame_count;
    ring->slice_bytes = slice_bytes;
    ring->base_offset = base_offset;
    return BS_CORE_OK;
}

void p_vk_kit_buffer_ring_destroy(p_vk_kit_buffer_t *mm, vk_mem_gpu_ring_t *ring, uint64_t retire_frame) {
    if (!mm || !ring || !BS_BUF_ID_IS_VALID(ring->buf_id)) return;
    p_vk_kit_buffer_buf_destroy_internal(mm, ring->int_slot, ring->int_gen, retire_frame);
    ring->buf_id = (bs_buf_id){ 0ull };
}

int p_vk_kit_buffer_ring_reset_frame(vk_mem_gpu_ring_t *ring, uint32_t frame_idx) {
    if (!ring || ring->frame_count == 0u) return BS_CORE_ERR_INVALID;
    ring->cur_frame = frame_idx % ring->frame_count;
    ring->cur_off   = 0u;
    return BS_CORE_OK;
}

int p_vk_kit_buffer_ring_alloc(vk_mem_gpu_ring_t *ring, uint32_t bytes, uint32_t align,
                          uint32_t *out_offset) {
    if (!ring || !out_offset || bytes == 0u || ring->slice_bytes == 0u) return BS_CORE_ERR_INVALID;
    uint32_t al  = (align > 1u) ? align : 16u;
    uint32_t off = (ring->cur_off + (al - 1u)) & ~(al - 1u);
    if (off + bytes > ring->slice_bytes) {
        ring->wrap_count++;
        return BS_CORE_ERR_INVALID;
    }
    ring->cur_off = off + bytes;
    ring->alloc_count++;
    *out_offset = ring->base_offset + ring->cur_frame * ring->slice_bytes + off;
    return BS_CORE_OK;
}
