/*
 * Blacksmith/patrons/patron_vk/src/p_vk_descriptors.c
 * Layer-1b opaque deep module owning DescriptorPools, DescriptorSets, Push Descriptors,
 * Tier-2 Argument Buffer heap & OVF slices, Bindless Texture Map & retargeting,
 * BDA pointer table batching, and Volumetric DS tracking.
 * Delegates immutable DSL/PipelineLayout tables & slot planning to vk_desc_layout.
 */
#include "p_vk_descriptors.h"
#include "p_vk_bindless.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_desc_layout.h"
#include "p_vk_desc_table.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_abi_maps.h"
#include "bs_nibbler.h"
#include "p_vk_disk_cache.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"
#include "bs_forge_runtime_contract.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "p_vk_kit_buffer.h"
#include "bs_forge_binding_contract.h"
#include "bs_smelter.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_cast_vol.h"
#include <stddef.h>

#define VK_OVF_SLOT_BASE  32u
#define VK_OVF_SLOT_COUNT 128u
#define VK_OVF_SLOT_END   (VK_OVF_SLOT_BASE + VK_OVF_SLOT_COUNT)
#define VK_DIRECT_BUF_MAX 31u

typedef enum vk_ovf_kind { VK_OVF_KIND_BUFFER = 0u, VK_OVF_KIND_TLAS = 1u } vk_ovf_kind_t;
typedef struct vk_host_iub { uint32_t binding, len; uint8_t data[256]; } vk_host_iub_t;
typedef struct vk_host_dpool { uint32_t valid, max_sets, alloc_cnt, flags, head_ds; } vk_host_dpool_t;

typedef struct vk_host_ds {
    uint32_t valid, dsl_id, pool_id, pool_prev, pool_next, version;
    uint32_t bind_cnt, bind_cap;
    vk_desc_bind_info_t *binds;
    uint32_t iub_cnt, iub_cap;
    vk_host_iub_t *iubs;
    uint32_t bindless_smp_slot, bindless_smp_gen;
    uint32_t baked_version, baked_tex_epoch, baked_heap_off, baked_heap_size, baked_ring_epoch;
    uint32_t var_desc_count;
    uint8_t  has_var_desc, baked_in_static, ever_baked, has_tex;
} vk_host_ds_t;

typedef struct vk_vol_bound_ent {
    uint32_t set_idx;
    uint32_t shadow_slot;
    uint32_t shadow_gen;
    uint16_t base_mip;
    uint16_t mip_count;
} vk_vol_bound_ent_t;

typedef struct vk_bound_ds_rec {
    uint64_t bind_epoch;
    uint32_t ds_id, pl_id, bind_tex_epoch, bind_ds_version;
    uint8_t  valid, is_push, dyn_cnt;
    uint32_t dyn_offs[32];
} vk_bound_ds_rec_t;

struct p_vk_descriptors {
    p_vk_descriptors_deps_t     deps;
    bs_mem_t              *mem;
    vk_desc_layout_t               *layouts;
    p_vk_bindless_t                *bindless;
    p_vk_desc_table_t              *desc_tables;
    bs_forge_binding_contract_v1_t  tongs_vt;
    bs_tongs_t                     *tongs;
    bs_tongs_stream_t              *stream;
    bs_buf_id                       bda_buf;
    bs_lock_t                       bda_boot_lock;
    uint32_t                        desc_heap_booted;
    uint32_t               frame_ring_idx;
    const struct bs_core_cmd_enc *ring_argbuf_primed_enc[3];
    const struct bs_core_cmd_enc *ring_ovf_bound_enc[3];
    uint64_t               ring_commit_fn[3];
    uint8_t                ring_wait_pending[3];
    uint32_t               bda_booted;
    uint8_t                desc_heap_gpu_ready;
    uint8_t                bda_gpu_ready;
    uint32_t               bda_pending_cnt;
    uint32_t               bda_pending_vbuf[256];
    bs_buf_id              bda_pending_buf[256];
    uint32_t               bda_pending_off[256];
    vk_host_ds_t          *host_ds;
    vk_id_pool_t          *ds_pool;
    vk_host_dpool_t       *host_dpools;
    vk_id_pool_t          *dpool_pool;
    vk_host_ds_t           push_ds[VK_DESC_BP_COUNT][8];
    uint32_t               rt_bindless_ds;
    uint64_t               ovf_handle[VK_OVF_SLOT_COUNT];
    uint32_t               ovf_off[VK_OVF_SLOT_COUNT];
    uint8_t                ovf_kind[VK_OVF_SLOT_COUNT]; /* vk_ovf_kind_t */
    uint64_t               ovf_dirty_mask[2];
    uint32_t               ovf_any_bound;
    uint32_t               ovf_hi_water;
    uint32_t               dyn_offsets[VK_DESC_BP_COUNT][32];
    uint32_t               dyn_offsets_len[VK_DESC_BP_COUNT];
    uint8_t                cur_ds_ab_valid[VK_DESC_BP_COUNT][8];
    uint32_t               cur_ds_ab_off[VK_DESC_BP_COUNT][8];
    vk_vol_bound_ent_t     comp_vol_bound[16];
    uint32_t               comp_vol_bound_cnt;
    vk_bound_ds_rec_t      cur_bound[VK_DESC_BP_COUNT][8];
    uint32_t               synced_tex_epoch[VK_DESC_BP_COUNT];
    uint64_t               bind_epoch;
    uint8_t                active_bp;
    uint8_t                bp_dirty_mask[VK_DESC_BP_COUNT];
    uint8_t                bp_dyn_dirty[VK_DESC_BP_COUNT];
    uint64_t               stat_ds_bakes, stat_ds_hits, stat_ds_dyn_scans;
};

static inline struct bs_core_cmd_enc *desc_enc(const p_vk_descriptors_t *m) { return (m && m->deps.get_enc) ? m->deps.get_enc(m->deps.cb_ctx) : NULL; }
static inline uint64_t desc_frame_n(const p_vk_descriptors_t *m)            { return (m && m->deps.get_frame_n) ? m->deps.get_frame_n(m->deps.cb_ctx) : 0ull; }
static inline void desc_submit_async(p_vk_descriptors_t *m, uint32_t k, const void *d, uint32_t l) { if (m && m->deps.submit_async) m->deps.submit_async(m->deps.cb_ctx, k, d, l); }
static inline void desc_resolve_tex(const p_vk_descriptors_t *m, uint32_t dt, uint32_t s, uint32_t g, uint32_t *os, uint32_t *og) {
    if (vk_dt_is_sampled_image(dt)) p_vk_images_resolve_sampled_rg(m->deps.tex, m->deps.rg, s, g, desc_frame_n(m), os, og);
    else                            p_vk_images_resolve_rg(m->deps.tex, m->deps.rg, s, g, desc_frame_n(m), os, og);
}
static inline const vk_host_ds_t *desc_valid_ds(const p_vk_descriptors_t *m, uint32_t ds_id) {
    return (m && m->host_ds && ds_id > 0u && ds_id < VK_MAX_HOST_DS && m->host_ds[ds_id].valid) ? &m->host_ds[ds_id] : NULL;
}

static inline void desc_set_buf_arg(const p_vk_descriptors_t *m, uint32_t bidx, bs_buf_id bid,
                                    uint32_t byte_off, uint32_t dslot, uint32_t dgen) {
    struct bs_core_cmd_enc *enc = desc_enc(m);
    if (!enc || !m->deps.frame || !m->deps.frame->enc_set_arg) return;
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_BUFFER, bidx, byte_off, dslot, dgen, 0u, bid.raw };
    m->deps.frame->enc_set_arg(enc, &a);
}

static inline void desc_emit_inline(const p_vk_descriptors_t *m, uint32_t bidx, uint32_t stages,
                                    const void *data, uint32_t byte_len) {
    (void)stages;
    struct bs_core_cmd_enc *enc = desc_enc(m);
    if (enc && data && byte_len > 0u && m->deps.frame && m->deps.frame->enc_set_inline_bytes) {
        m->deps.frame->enc_set_inline_bytes(enc, bidx, data, byte_len);
    }
}

static inline void desc_set_smp_arg(const p_vk_descriptors_t *m, uint32_t bidx, uint32_t vsmp_id, uint32_t vgen) {
    struct bs_core_cmd_enc *enc = desc_enc(m);
    if (!enc || !m->deps.frame || !m->deps.frame->enc_set_arg) return;
    bs_smp_id sid = p_vk_images_smp_resolve(m->deps.tex, vsmp_id, vgen);
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_SAMPLER, bidx, 0u, vsmp_id ? vsmp_id : VK_INT_SMP_DEFAULT, vgen ? vgen : 1u, 0u, sid.raw };
    m->deps.frame->enc_set_arg(enc, &a);
}
static inline void desc_set_tex_arg(const p_vk_descriptors_t *m, uint32_t bidx, uint32_t ts, uint32_t tg) {
    struct bs_core_cmd_enc *enc = desc_enc(m);
    if (!enc || !m->deps.frame || !m->deps.frame->enc_set_arg) return;
    bs_tex_id tid = p_vk_images_resolve_id(m->deps.tex, ts, tg);
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_TEXTURE, bidx, 0u, ts, tg, 0u, tid.raw };
    m->deps.frame->enc_set_arg(enc, &a);
}
static inline bs_buf_id desc_heap_buf(const p_vk_descriptors_t *m) {
    return (m && m->tongs) ? m->tongs_vt.heap_buf(m->tongs) : (bs_buf_id){ 0ull };
}
static inline void desc_bind_tongs_buf(const p_vk_descriptors_t *m, struct bs_core_cmd_enc *enc,
                                       uint32_t bidx, bs_buf_id bid, uint32_t byte_off) {
    if (m && m->tongs && enc && BS_BUF_ID_IS_VALID(bid)) {
        (void)m->tongs_vt.table_bind(m->tongs, enc, bidx, bid, byte_off);
    }
}

static uint64_t desc_bl_get_frame_n_cb(void *ctx)            { return desc_frame_n((const p_vk_descriptors_t *)ctx); }
static int desc_bl_submit_async_cb(void *ctx, uint32_t k, const void *d, uint32_t l) { desc_submit_async((p_vk_descriptors_t *)ctx, k, d, l); return 0; }

p_vk_descriptors_t *p_vk_descriptors_create(const p_vk_descriptors_deps_t *deps) {
    if (!deps || !deps->tongs || !deps->shader_vt) return NULL;
    bs_mem_t *mem = NULL;
    p_vk_descriptors_t *m = (p_vk_descriptors_t *)bs_mem_host_calloc(mem, 1u, sizeof(*m));
    if (!m) return NULL;
    m->mem  = mem; m->deps = *deps; m->bda_boot_lock = (bs_lock_t)BS_LOCK_INIT;
    if (bs_forge_binding_resolve_v1(&m->tongs_vt) != BS_FORGE_OK) { p_vk_descriptors_destroy(m); return NULL; }
    vk_id_pool_cfg_t dscfg = { 1u, VK_MAX_HOST_DS, VK_MAX_HOST_DS, 0u, 0u };
    vk_id_pool_cfg_t dpcfg = { 1u, VK_MAX_HOST_DPOOL, VK_MAX_HOST_DPOOL, 0u, 0u };
    vk_desc_layout_deps_t ldeps = { deps->no_argbuf, &m->tongs_vt, deps->on_dsl_bindless_log, deps->cb_ctx };
    p_vk_bindless_deps_t bdeps = {
        deps->tongs, &m->tongs_vt, deps->res_svc, deps->tex, deps->rg, deps->nibbler,
        deps->job_activate_bindless, desc_bl_get_frame_n_cb, desc_bl_submit_async_cb, m
    };
    p_vk_desc_table_deps_t dtdeps = {
        deps->tongs, &m->tongs_vt, deps->mm, deps->tex, deps->rg, deps->nibbler,
        deps->get_frame_n, deps->resolve_as, deps->cb_ctx
    };
    m->layouts     = vk_desc_layout_create(&ldeps);
    m->bindless    = p_vk_bindless_create(&bdeps);
    m->desc_tables = p_vk_desc_table_create(&dtdeps);
    m->tongs       = deps->tongs;
    m->stream      = m->tongs_vt.stream_create(m->tongs);
    m->host_ds     = (vk_host_ds_t *)bs_mem_host_calloc(mem, VK_MAX_HOST_DS, sizeof(vk_host_ds_t));
    m->ds_pool     = vk_id_pool_create(&dscfg);
    m->host_dpools = (vk_host_dpool_t *)bs_mem_host_calloc(mem, VK_MAX_HOST_DPOOL, sizeof(vk_host_dpool_t));
    m->dpool_pool  = vk_id_pool_create(&dpcfg);
    if (!m->layouts || !m->bindless || !m->desc_tables || !m->tongs || !m->stream ||
        !m->host_ds || !m->ds_pool || !m->host_dpools || !m->dpool_pool) {
        p_vk_descriptors_destroy(m);
        return NULL;
    }
    m->active_bp = 0xFFu;
    return m;
}

void p_vk_descriptors_destroy(p_vk_descriptors_t *m) {
    if (!m) return;
    bs_mem_t *mem = m->mem;
    p_vk_bindless_destroy(m->bindless, 0ull);
    m->bindless = NULL;
    p_vk_desc_table_destroy(m->desc_tables, 0ull);
    m->desc_tables = NULL;
    if (m->tongs) {
        bs_buf_id bda = { __atomic_load_n(&m->bda_buf.raw, __ATOMIC_ACQUIRE) };
        if (BS_BUF_ID_IS_VALID(bda)) m->tongs_vt.table_destroy(m->tongs, bda, 0ull);
        m->tongs_vt.stream_destroy(m->stream);
    }
    vk_desc_layout_destroy(m->layouts);
    if (m->host_ds) {
        for (uint32_t i = 0u; i < VK_MAX_HOST_DS; i++) {
            bs_mem_host_free(mem, m->host_ds[i].binds);
            bs_mem_host_free(mem, m->host_ds[i].iubs);
        }
        bs_mem_host_free(mem, m->host_ds);
    }
    for (uint32_t bp = 0u; bp < VK_DESC_BP_COUNT; bp++) {
        for (uint32_t i = 0u; i < 8u; i++) {
            bs_mem_host_free(mem, m->push_ds[bp][i].binds);
            bs_mem_host_free(mem, m->push_ds[bp][i].iubs);
        }
    }
    vk_id_pool_destroy(m->ds_pool);
    bs_mem_host_free(mem, m->host_dpools);
    vk_id_pool_destroy(m->dpool_pool);
    bs_mem_host_free(mem, m);
}

/* ---------------- Boot & Frame/CmdBuf Lifecycle ---------------- */

void p_vk_descriptors_ensure_desc_heap_booted(p_vk_descriptors_t *m) {
    if (!m || m->desc_heap_booted) return;
    m->desc_heap_booted = 1u; uint32_t dummy = 0u;
    desc_submit_async(m, m->deps.job_boot_desc_heap, &dummy, 4u);
}
void p_vk_descriptors_ensure_bda_booted(p_vk_descriptors_t *m) {
    if (!m || m->bda_booted) return;
    m->bda_booted = 1u; uint32_t dummy = 0u;
    desc_submit_async(m, m->deps.job_boot_bda, &dummy, 4u);
}
static void desc_wait_ring_ready(p_vk_descriptors_t *m, uint32_t r) {
    if (!m || r >= 3u || !m->ring_wait_pending[r]) return;
    m->ring_wait_pending[r] = 0u;
    uint64_t wait_fn = m->ring_commit_fn[r];
    if (wait_fn != 0ull && m->deps.sync_svc) {
        (void)bs_forge_sync_wait_frame_done(m->deps.sync_svc->sync, m->deps.sync_svc->vt, wait_fn, 5000u);
    }
}
uint32_t p_vk_descriptors_active_ring(const p_vk_descriptors_t *m)    { return m ? (m->frame_ring_idx % 3u) : 0u; }
int      p_vk_descriptors_ring_has_allocs(const p_vk_descriptors_t *m) { return (m && m->stream && m->tongs_vt.stream_used_bytes(m->stream) > 0u) ? 1 : 0; }
void p_vk_descriptors_note_ring_commit(p_vk_descriptors_t *m, uint32_t ring_idx, uint64_t commit_fn) {
    if (m && ring_idx < 3u && commit_fn > m->ring_commit_fn[ring_idx]) {
        m->ring_commit_fn[ring_idx] = commit_fn;
        if (ring_idx != m->frame_ring_idx) m->ring_wait_pending[ring_idx] = 1u;
    }
}

void p_vk_descriptors_on_midframe_commit(p_vk_descriptors_t *m, uint64_t commit_fn) {
    if (!m) return;
    uint32_t r = m->frame_ring_idx;
    if (p_vk_descriptors_ring_has_allocs(m) && commit_fn > m->ring_commit_fn[r]) {
        m->ring_commit_fn[r] = commit_fn;
    }
    m->ring_argbuf_primed_enc[r] = NULL;
    m->ring_ovf_bound_enc[r]     = NULL;
    m->tongs_vt.stream_pass_cache_end(m->stream);
}

void p_vk_descriptors_advance_frame_ring(p_vk_descriptors_t *m) {
    if (!m) return;
    uint64_t committed = desc_frame_n(m);
    if (committed > m->ring_commit_fn[m->frame_ring_idx]) {
        m->ring_commit_fn[m->frame_ring_idx] = committed;
    }
    m->frame_ring_idx = (m->frame_ring_idx + 1u) % 3u;
    (void)m->tongs_vt.stream_begin(m->stream, m->frame_ring_idx, 0u, 1u);
    m->ring_wait_pending[m->frame_ring_idx]       = 1u;
    m->ring_argbuf_primed_enc[m->frame_ring_idx]  = NULL;
    m->ring_ovf_bound_enc[m->frame_ring_idx]      = NULL;
    m->tongs_vt.stream_pass_cache_end(m->stream);
    if (m->deps.nibbler) {
        if (m->stat_ds_bakes)     { bs_nibbler_add_counter(m->deps.nibbler, "subsys.vk", "desc_bakes", m->stat_ds_bakes); m->stat_ds_bakes = 0ull; }
        if (m->stat_ds_hits)      { bs_nibbler_add_counter(m->deps.nibbler, "subsys.vk", "desc_cache_hits", m->stat_ds_hits); m->stat_ds_hits = 0ull; }
        if (m->stat_ds_dyn_scans) { bs_nibbler_add_counter(m->deps.nibbler, "subsys.vk", "desc_dyn_scans", m->stat_ds_dyn_scans); m->stat_ds_dyn_scans = 0ull; }
    }
}
void p_vk_descriptors_retire_up_to(p_vk_descriptors_t *m, uint64_t done_frame) { if (m && m->tongs) (void)m->tongs_vt.reclaim_static(m->tongs, done_frame); }

void p_vk_descriptors_reset_cmdbuf_state(p_vk_descriptors_t *m) {
    if (!m) return;
    m->comp_vol_bound_cnt = 0u;
    m->active_bp          = 0xFFu;
    m->bind_epoch++;
    m->tongs_vt.stream_pass_cache_end(m->stream);
    for (uint32_t bp = 0u; bp < VK_DESC_BP_COUNT; bp++) {
        for (uint32_t psi = 0u; psi < 8u; psi++) {
            m->push_ds[bp][psi].valid = m->push_ds[bp][psi].bind_cnt = m->push_ds[bp][psi].iub_cnt = 0u;
            m->push_ds[bp][psi].has_tex = 0u;
        }
        m->synced_tex_epoch[bp] = 0u;
        m->dyn_offsets_len[bp]  = 0u;
        m->bp_dirty_mask[bp]    = 0u;
        m->bp_dyn_dirty[bp]     = 0u;
    }
    bs_mem_zero(m->mem, m->cur_bound, sizeof(m->cur_bound));
    bs_mem_zero(m->mem, m->cur_ds_ab_valid, sizeof(m->cur_ds_ab_valid));
}

/* ---------------- BDA & OVF Management ---------------- */

void p_vk_descriptors_flush_bda(p_vk_descriptors_t *m) {
    if (!m || m->bda_pending_cnt == 0u) return;
    bs_buf_id bda = { __atomic_load_n(&m->bda_buf.raw, __ATOMIC_ACQUIRE) };
    if (!BS_BUF_ID_IS_VALID(bda)) { m->bda_pending_cnt = 0u; return; }
    bs_tongs_entry_t ents[BS_TONGS_MAX_BATCH];
    for (uint32_t pos = 0u; pos < m->bda_pending_cnt; ) {
        uint32_t chunk = m->bda_pending_cnt - pos;
        if (chunk > BS_TONGS_MAX_BATCH) chunk = BS_TONGS_MAX_BATCH;
        for (uint32_t i = 0u; i < chunk; i++) {
            uint32_t  vid = m->bda_pending_vbuf[pos + i];
            bs_buf_id bid = m->bda_pending_buf[pos + i];
            uint32_t  off = m->bda_pending_off[pos + i];
            vk_mem_vbuf_binding_t live;
            if (BS_BUF_ID_IS_VALID(bid) && m->deps.mm &&
                (!p_vk_kit_buffer_vbuf_resolve_ro(m->deps.mm, vid, &live) || live.buf_id.raw != bid.raw)) {
                bid.raw = 0ull;
                off     = 0u;
            }
            ents[i] = (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER, vid * 8u, bid.raw, (uint64_t)off, 0u, 0u };
        }
        (void)m->tongs_vt.write_batch(m->tongs, bda, ents, chunk);
        pos += chunk;
    }
    m->bda_pending_cnt = 0u;
}

int p_vk_descriptors_set_bda_internal(p_vk_descriptors_t *m, uint32_t slot, bs_buf_id buf_id, uint32_t base_off) {
    if (!m || !m->tongs || slot >= VK_INT_BDA_TBL_BYTES / 8u) return 0;
    m->bda_booted = 1u;
    if (!__atomic_load_n(&m->bda_gpu_ready, __ATOMIC_ACQUIRE)) (void)p_vk_descriptors_boot_bda_gpu(m);
    bs_buf_id bda = { __atomic_load_n(&m->bda_buf.raw, __ATOMIC_ACQUIRE) };
    if (!BS_BUF_ID_IS_VALID(bda)) return 0;
    bs_tongs_entry_t e = { BS_TONGS_KIND_BUFFER, slot * 8u, buf_id.raw, (uint64_t)base_off, 0u, 0u };
    return (m->tongs_vt.write_batch(m->tongs, bda, &e, 1u) == BS_TONGS_OK) ? 1 : 0;
}

void p_vk_descriptors_queue_bda_entry(p_vk_descriptors_t *m, uint32_t vbuf_id,
                                 bs_buf_id buf_id, uint32_t base_off) {
    if (!m || vbuf_id == 0u || vbuf_id >= BS_BDA_MAX_SLOTS) return;
    for (uint32_t i = 0u; i < m->bda_pending_cnt; i++) {
        if (m->bda_pending_vbuf[i] != vbuf_id) continue;
        if (!BS_BUF_ID_IS_VALID(buf_id) && !m->bda_booted) {
            uint32_t last = --m->bda_pending_cnt;
            m->bda_pending_vbuf[i] = m->bda_pending_vbuf[last];
            m->bda_pending_buf[i]  = m->bda_pending_buf[last];
            m->bda_pending_off[i]  = m->bda_pending_off[last];
        } else {
            m->bda_pending_buf[i] = buf_id;
            m->bda_pending_off[i] = base_off;
        }
        return;
    }
    if (!BS_BUF_ID_IS_VALID(buf_id) && !m->bda_booted) return;
    p_vk_descriptors_ensure_bda_booted(m);
    if (m->bda_pending_cnt >= 256u) p_vk_descriptors_flush_bda(m);
    uint32_t idx = m->bda_pending_cnt++;
    m->bda_pending_vbuf[idx] = vbuf_id;
    m->bda_pending_buf[idx]  = buf_id;
    m->bda_pending_off[idx]  = base_off;
}

int p_vk_descriptors_ovf_needs_flush(const p_vk_descriptors_t *m) {
    if (!m) return 0;
    uint32_t r = m->frame_ring_idx;
    const struct bs_core_cmd_enc *cur_enc = desc_enc(m);
    return (m->ovf_dirty_mask[0] != 0ull || m->ovf_dirty_mask[1] != 0ull ||
            (m->ovf_any_bound != 0u && (cur_enc == NULL || m->ring_ovf_bound_enc[r] != cur_enc)));
}

static void desc_set_ovf_entry_typed(p_vk_descriptors_t *m, uint32_t bidx, vk_ovf_kind_t kind,
                                     uint64_t handle_raw, uint32_t off) {
    if (!m || bidx < VK_OVF_SLOT_BASE || bidx >= VK_OVF_SLOT_END) return;
    uint32_t oi = bidx - VK_OVF_SLOT_BASE;
    m->ovf_handle[oi] = handle_raw;
    m->ovf_off[oi]    = (handle_raw == 0ull || kind != VK_OVF_KIND_BUFFER) ? 0u : off;
    m->ovf_kind[oi]   = (uint8_t)((handle_raw == 0ull) ? VK_OVF_KIND_BUFFER : kind);
    m->ovf_dirty_mask[oi >> 6] |= (1ull << (oi & 63u));
    m->ovf_any_bound = 1u;
    if (oi + 1u > m->ovf_hi_water) m->ovf_hi_water = oi + 1u;
}

void p_vk_descriptors_set_ovf_entry(p_vk_descriptors_t *m, uint32_t bidx, bs_buf_id buf_id, uint32_t off) { desc_set_ovf_entry_typed(m, bidx, VK_OVF_KIND_BUFFER, buf_id.raw, off); }
void p_vk_descriptors_invalidate_ovf_bound(p_vk_descriptors_t *m) { if (m) m->ring_ovf_bound_enc[m->frame_ring_idx] = NULL; }
void p_vk_descriptors_get_ovf_dirty_masks(const p_vk_descriptors_t *m, uint64_t out_mask[2]) { if (out_mask) { out_mask[0] = m ? m->ovf_dirty_mask[0] : 0ull; out_mask[1] = m ? m->ovf_dirty_mask[1] : 0ull; } }

/* ---------------- Sorted Bind / IUB Helpers & Bindless Map ---------------- */

static uint32_t bind_lower_bound(const vk_host_ds_t *ds, uint32_t binding) {
    uint32_t lo = 0u, hi = ds ? ds->bind_cnt : 0u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (ds->binds[mid].binding < binding) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static const vk_desc_bind_info_t *bind_find(const vk_host_ds_t *ds, uint32_t binding, uint32_t array_elem) {
    if (!ds || ds->bind_cnt == 0u) return NULL;
    uint32_t lo = 0u, hi = ds->bind_cnt;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const vk_desc_bind_info_t *b = &ds->binds[mid];
        if (b->binding < binding || (b->binding == binding && b->array_elem < array_elem)) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < ds->bind_cnt && ds->binds[lo].binding == binding && ds->binds[lo].array_elem == array_elem) {
        return &ds->binds[lo];
    }
    return NULL;
}

static vk_desc_bind_info_t *bind_upsert(bs_mem_t *mem, vk_host_ds_t *ds, uint32_t binding, uint32_t array_elem) {
    uint32_t lo = 0u, hi = ds->bind_cnt;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const vk_desc_bind_info_t *b = &ds->binds[mid];
        if (b->binding < binding || (b->binding == binding && b->array_elem < array_elem)) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < ds->bind_cnt && ds->binds[lo].binding == binding && ds->binds[lo].array_elem == array_elem) {
        return &ds->binds[lo];
    }
    if (ds->bind_cnt >= ds->bind_cap) {
        uint32_t ncap = ds->bind_cap ? ds->bind_cap * 2u : 16u;
        vk_desc_bind_info_t *nb = (vk_desc_bind_info_t *)bs_mem_host_realloc(mem, ds->binds, (uint64_t)ncap * sizeof(*nb), 16u);
        if (!nb) return NULL;
        ds->binds    = nb;
        ds->bind_cap = ncap;
    }
    if (lo < ds->bind_cnt) {
        bs_mem_copy(mem, &ds->binds[lo + 1u], (uint64_t)(ds->bind_cap - (lo + 1u)) * sizeof(*ds->binds),
                    &ds->binds[lo], (uint64_t)(ds->bind_cnt - lo) * sizeof(*ds->binds));
    }
    ds->bind_cnt++;
    vk_desc_bind_info_t *b = &ds->binds[lo];
    bs_mem_zero(mem, b, sizeof(*b));
    b->binding    = binding;
    b->array_elem = array_elem;
    return b;
}

static vk_host_iub_t *iub_find(vk_host_ds_t *ds, uint32_t binding) {
    if (!ds) return NULL;
    for (uint32_t i = 0u; i < ds->iub_cnt; i++) {
        if (ds->iubs[i].binding == binding) return &ds->iubs[i];
    }
    return NULL;
}

static vk_host_iub_t *iub_upsert(bs_mem_t *mem, vk_host_ds_t *ds, uint32_t binding) {
    vk_host_iub_t *f = iub_find(ds, binding);
    if (f) return f;
    if (ds->iub_cnt >= ds->iub_cap) {
        uint32_t ncap = ds->iub_cap ? ds->iub_cap * 2u : 4u;
        vk_host_iub_t *ni = (vk_host_iub_t *)bs_mem_host_realloc(mem, ds->iubs, (uint64_t)ncap * sizeof(*ni), 16u);
        if (!ni) return NULL;
        ds->iubs    = ni;
        ds->iub_cap = ncap;
    }
    vk_host_iub_t *e = &ds->iubs[ds->iub_cnt++];
    bs_mem_zero(mem, e, sizeof(*e));
    e->binding = binding;
    return e;
}

static uint32_t ds_decl_cap(const vk_host_ds_t *ds, const vk_wire_dsl_decl_t *dl) {
    uint32_t cap = VK_BINDLESS_SLICE_ELEMS;
    if (dl) {
        uint32_t c = dl->count;
        if (ds && ds->has_var_desc && (dl->binding_flags & 8u) && ds->var_desc_count < c) c = ds->var_desc_count;
        if (c > 0u && c < cap) cap = c;
    }
    return cap;
}

static uint32_t ds_bl_cap_for_binding(const vk_host_ds_t *ds, const vk_desc_dsl_view_t *dsl, uint32_t binding) {
    return ds_decl_cap(ds, vk_desc_layout_dsl_find_decl(dsl, binding));
}

static int ds_is_host_only(const p_vk_descriptors_t *m, const vk_host_ds_t *ds, const vk_desc_dsl_view_t *dsl) {
    if (dsl && (dsl->flags & 32u) != 0u) return 1;
    if (m && ds && m->host_dpools && ds->pool_id > 0u && ds->pool_id < VK_MAX_HOST_DPOOL &&
        m->host_dpools[ds->pool_id].valid && (m->host_dpools[ds->pool_id].flags & 4u) != 0u) return 1;
    return 0;
}

static int ds_decl_needs_size_tbl(const vk_wire_dsl_decl_t *dl) {
    return dl ? vk_dt_needs_size_tbl(dl->desc_type) : 0;
}

void p_vk_descriptors_retarget_bindless_vtex(p_vk_descriptors_t *m, uint32_t canon_vid,
                                             uint32_t new_phys, int clear_vtex) {
    if (!m) return;
    p_vk_bindless_retarget_vtex(m->bindless, canon_vid, new_phys, clear_vtex);
    p_vk_desc_table_retarget_vtex(m->desc_tables, canon_vid, clear_vtex);
}
void p_vk_descriptors_flush_bindless(p_vk_descriptors_t *m) {
    if (!m) return;
    p_vk_bindless_flush_dirty(m->bindless);
    p_vk_desc_table_flush_dirty(m->desc_tables);
}
void p_vk_descriptors_get_bindless_stats(const p_vk_descriptors_t *m, vk_desc_bindless_stats_t *out_stats) {
    if (m && m->bindless) p_vk_bindless_get_stats(m->bindless, out_stats);
    else if (out_stats)   bs_mem_zero(NULL, out_stats, sizeof(*out_stats));
}

/* ---------------- DS / DPool Slot Lifecycle ---------------- */

static void ds_release_static(p_vk_descriptors_t *m, vk_host_ds_t *ds) {
    if (!m || !m->tongs || !ds || !ds->baked_in_static || ds->baked_heap_size == 0u) return;
    (void)m->tongs_vt.free_static(m->tongs, ds->baked_heap_off, ds->baked_heap_size, desc_frame_n(m) + 1ull);
    ds->baked_in_static = 0u; ds->baked_heap_off = ds->baked_heap_size = 0u;
}

static void ds_init_slot(p_vk_descriptors_t *m, uint32_t dsid, uint32_t dslid, uint32_t pool_id) {
    if (!m || !m->host_ds || dsid == 0u || dsid >= VK_MAX_HOST_DS) return;
    (void)vk_id_pool_claim(m->ds_pool, dsid);
    vk_host_ds_t *ds = &m->host_ds[dsid];
    if (ds->valid && ds->dsl_id != 0u) vk_desc_layout_dsl_release(m->layouts, ds->dsl_id);
    uint64_t ret = desc_frame_n(m) + 3ull;
    p_vk_bindless_release_ds(m->bindless, dsid, ret);
    p_vk_desc_table_release_ds(m->desc_tables, dsid, ret);
    ds_release_static(m, ds);
    ds->valid = 1u;
    ds->dsl_id = (dslid < VK_MAX_HOST_DSL) ? dslid : 0u;
    if (ds->dsl_id != 0u) vk_desc_layout_dsl_retain(m->layouts, ds->dsl_id);
    ds->pool_id = ds->pool_prev = ds->pool_next = 0u;
    ds->version = (ds->version + 1u) ? (ds->version + 1u) : 1u;
    ds->bind_cnt = ds->iub_cnt = ds->bindless_smp_slot = ds->bindless_smp_gen = 0u;
    ds->baked_version = ds->baked_heap_off = ds->baked_heap_size = ds->baked_ring_epoch = 0u;
    ds->var_desc_count = 0u; ds->has_var_desc = 0u;
    ds->baked_in_static = ds->ever_baked = ds->has_tex = 0u;
    if (pool_id > 0u && pool_id < VK_MAX_HOST_DPOOL && m->host_dpools && m->host_dpools[pool_id].valid) {
        vk_host_dpool_t *dp = &m->host_dpools[pool_id];
        ds->pool_id   = pool_id;
        ds->pool_next = dp->head_ds;
        if (dp->head_ds > 0u && dp->head_ds < VK_MAX_HOST_DS) m->host_ds[dp->head_ds].pool_prev = dsid;
        dp->head_ds = dsid;
        dp->alloc_cnt++;
    }
    vk_desc_dsl_view_t dsl;
    if (vk_desc_layout_get_dsl(m->layouts, ds->dsl_id, &dsl)) {
        for (uint32_t k = 0u; k < dsl.imm_count; k++) {
            vk_desc_bind_info_t *b = bind_upsert(m->mem, ds, dsl.imms[k].binding, dsl.imms[k].array_elem);
            if (b) {
                b->desc_type = dsl.imms[k].desc_type;
                b->smp_slot  = dsl.imms[k].smp_slot;
                b->smp_gen   = dsl.imms[k].smp_gen;
                if (b->desc_type == VK_DT_SAMPLER) { b->slot = dsl.imms[k].smp_slot; b->gen = dsl.imms[k].smp_gen; }
            }
        }
    }
}

static void ds_free_slot(p_vk_descriptors_t *m, uint32_t dsid, int recycle_id) {
    if (!m || !m->host_ds || dsid == 0u || dsid >= VK_MAX_HOST_DS) return;
    vk_host_ds_t *ds = &m->host_ds[dsid];
    if (!ds->valid) return;
    uint32_t pid = ds->pool_id;
    if (pid > 0u && pid < VK_MAX_HOST_DPOOL && m->host_dpools && m->host_dpools[pid].valid) {
        vk_host_dpool_t *dp = &m->host_dpools[pid];
        if (ds->pool_prev > 0u && ds->pool_prev < VK_MAX_HOST_DS) m->host_ds[ds->pool_prev].pool_next = ds->pool_next;
        else if (dp->head_ds == dsid) dp->head_ds = ds->pool_next;
        if (ds->pool_next > 0u && ds->pool_next < VK_MAX_HOST_DS) m->host_ds[ds->pool_next].pool_prev = ds->pool_prev;
        if (dp->alloc_cnt > 0u) dp->alloc_cnt--;
    }
    uint64_t ret = desc_frame_n(m) + 3ull;
    p_vk_bindless_release_ds(m->bindless, dsid, ret);
    p_vk_desc_table_release_ds(m->desc_tables, dsid, ret);
    ds_release_static(m, ds);
    uint32_t old_dsl = ds->dsl_id;
    ds->valid = ds->dsl_id = ds->pool_id = ds->pool_prev = ds->pool_next = 0u;
    if (old_dsl != 0u) vk_desc_layout_dsl_release(m->layouts, old_dsl);
    ds->bind_cnt = ds->iub_cnt = ds->baked_version = 0u;
    ds->baked_in_static = ds->ever_baked = ds->has_tex = 0u;
    if (recycle_id) vk_id_pool_free(m->ds_pool, dsid);
}

static void dpool_drain(p_vk_descriptors_t *m, uint32_t pool_id) {
    if (!m || !m->host_dpools || pool_id == 0u || pool_id >= VK_MAX_HOST_DPOOL) return;
    vk_host_dpool_t *dp = &m->host_dpools[pool_id];
    if (!dp->valid) return;
    uint32_t cur = dp->head_ds;
    dp->head_ds = dp->alloc_cnt = 0u;
    while (cur > 0u && cur < VK_MAX_HOST_DS) {
        uint32_t nxt = m->host_ds[cur].pool_next;
        m->host_ds[cur].pool_id = m->host_ds[cur].pool_prev = m->host_ds[cur].pool_next = 0u;
        ds_free_slot(m, cur, 1);
        cur = nxt;
    }
}

uint32_t p_vk_descriptors_alloc_dsl_id(p_vk_descriptors_t *m) {
    return m ? vk_desc_layout_alloc_dsl_id(m->layouts) : 0u;
}

uint32_t p_vk_descriptors_alloc_pl_id(p_vk_descriptors_t *m) {
    return m ? vk_desc_layout_alloc_pl_id(m->layouts) : 0u;
}

uint32_t p_vk_descriptors_create_pool(p_vk_descriptors_t *m, uint32_t max_sets, uint32_t flags) {
    if (!m || !m->host_dpools || !m->dpool_pool) return 0u;
    uint32_t pid = vk_id_pool_alloc(m->dpool_pool, NULL, NULL);
    if (pid > 0u && pid < VK_MAX_HOST_DPOOL) {
        vk_host_dpool_t *dp = &m->host_dpools[pid];
        bs_mem_zero(m->mem, dp, sizeof(*dp));
        dp->valid    = 1u;
        dp->max_sets = max_sets;
        dp->flags    = flags;
    }
    return pid;
}

void p_vk_descriptors_alloc_sets(p_vk_descriptors_t *m, uint32_t pool_id, uint32_t count,
                            uint64_t single_dsl_id, const uint32_t *dsl_arr,
                            const uint32_t *var_arr, vk_ans_ds_alloc_pkt_t *out_ans) {
    if (!out_ans) return;
    uint32_t raw_cnt = count & ~VK_DS_ALLOC_HAS_VAR_BIT;
    int has_var = ((count & VK_DS_ALLOC_HAS_VAR_BIT) != 0u) ? 1 : 0;
    if (!m || !m->host_dpools || !m->host_ds || !m->ds_pool || pool_id == 0u || pool_id >= VK_MAX_HOST_DPOOL ||
        !m->host_dpools[pool_id].valid || raw_cnt == 0u || raw_cnt > VK_DS_ALLOC_INLINE_MAX ||
        m->host_dpools[pool_id].alloc_cnt + raw_cnt > m->host_dpools[pool_id].max_sets) {
        out_ans->vk_result = -1000069000;
        return;
    }
    uint32_t alloced = 0u;
    for (uint32_t i = 0u; i < raw_cnt; i++) {
        uint32_t dsid = vk_id_pool_alloc(m->ds_pool, NULL, NULL);
        if (dsid == 0u) break;
        uint32_t dslid = (raw_cnt == 1u) ? (uint32_t)(single_dsl_id & 0xFFFFFFFFull) : (dsl_arr ? dsl_arr[i] : 0u);
        ds_init_slot(m, dsid, dslid, pool_id);
        if (has_var) {
            m->host_ds[dsid].has_var_desc   = 1u;
            m->host_ds[dsid].var_desc_count = (raw_cnt == 1u) ? (uint32_t)(single_dsl_id >> 32) : (var_arr ? var_arr[i] : 0u);
        }
        out_ans->ds_ids[alloced++] = dsid;
    }
    if (alloced < raw_cnt) {
        for (uint32_t i = 0u; i < alloced; i++) { ds_free_slot(m, out_ans->ds_ids[i], 1); out_ans->ds_ids[i] = 0u; }
        out_ans->vk_result = -1000069000;
        out_ans->count     = 0u;
    } else {
        out_ans->vk_result = 0;
        out_ans->count     = alloced;
    }
}

void p_vk_descriptors_query_dsl_support(const uint8_t *raw, uint32_t raw_len, vk_ans_cache_pkt_t *out_ans) {
    vk_desc_layout_query_dsl_support(raw, raw_len, out_ans);
}

static int desc_copy_one_elem(p_vk_descriptors_t *m, uint32_t src_ds_id, vk_host_ds_t *sds,
                              const vk_desc_dsl_view_t *sdsl, uint32_t sb, uint32_t se,
                              uint32_t dst_ds_id, vk_host_ds_t *dds,
                              const vk_desc_dsl_view_t *ddsl, uint32_t db, uint32_t de) {
    const vk_wire_dsl_decl_t *sdl = vk_desc_layout_dsl_find_decl(sdsl, sb);
    const vk_wire_dsl_decl_t *ddl = vk_desc_layout_dsl_find_decl(ddsl, db);
    int src_ind = (sdl && (sdl->flags & 2u) != 0u) ? 1 : 0;
    int dst_ind = (ddl && (ddl->flags & 2u) != 0u) ? 1 : 0;
    int src_bsl = vk_desc_layout_dsl_bl_slice(sdsl, sb);
    int dst_bsl = vk_desc_layout_dsl_bl_slice(ddsl, db);
    vk_desc_bind_info_t sval;
    int has_sval = 0;
    if (src_ind) {
        has_sval = p_vk_desc_table_get_entry(m->desc_tables, src_ds_id, sb, se, &sval);
    } else {
        const vk_desc_bind_info_t *sp = bind_find(sds, sb, se);
        if (sp) { sval = *sp; has_sval = 1; }
    }
    if (has_sval) {
        if (vk_dt_is_texture(sval.desc_type)) dds->has_tex = 1u;
        if (dst_ind) {
            int ptr_chg = p_vk_desc_table_write(m->desc_tables, dst_ds_id, db, de,
                                                ds_decl_cap(dds, ddl), ds_is_host_only(m, dds, ddsl),
                                                ds_decl_needs_size_tbl(ddl), &sval);
            return (ptr_chg && dds->ever_baked) ? 1 : 0;
        }
        if (dst_bsl >= 0 && de < VK_BINDLESS_SLICE_ELEMS && vk_dt_is_sampled_image(sval.desc_type)) {
            int created = p_vk_bindless_bind_vtex(m->bindless, dst_ds_id, dds->dsl_id,
                                                  (uint32_t)dst_bsl, de, ds_decl_cap(dds, ddl), sval.slot);
            if (sval.smp_slot) { dds->bindless_smp_slot = sval.smp_slot; dds->bindless_smp_gen = sval.smp_gen; return 1; }
            return (created && dds->ever_baked) ? 1 : 0;
        }
        vk_desc_bind_info_t *dp = bind_upsert(m->mem, dds, db, de);
        if (dp) {
            uint32_t ps = dp->smp_slot, pg = dp->smp_gen;
            *dp = sval;
            dp->binding    = db;
            dp->array_elem = de;
            if (!sval.smp_slot && vk_desc_layout_dsl_has_imm(ddsl, db, de)) { dp->smp_slot = ps; dp->smp_gen = pg; }
        }
        return 1;
    }
    if (src_bsl >= 0 && dst_bsl >= 0 && se < VK_BINDLESS_SLICE_ELEMS && de < VK_BINDLESS_SLICE_ELEMS) {
        p_vk_bindless_copy_elem(m->bindless, src_ds_id, (uint32_t)src_bsl, se,
                                dst_ds_id, dds->dsl_id, (uint32_t)dst_bsl, de, ds_decl_cap(dds, ddl));
        if (sds->bindless_smp_slot && !dds->bindless_smp_slot) {
            dds->bindless_smp_slot = sds->bindless_smp_slot;
            dds->bindless_smp_gen  = sds->bindless_smp_gen;
        }
        return 1;
    }
    return 0;
}

static void handle_copy_ds(p_vk_descriptors_t *m, uint32_t cc, const uint8_t *raw, uint32_t raw_len) {
    if (!raw || (size_t)cc * sizeof(vk_wire_ds_copy_t) > raw_len) return;
    const vk_wire_ds_copy_t *cps = (const vk_wire_ds_copy_t *)raw;
    for (uint32_t ci = 0u; ci < cc; ci++) {
        const vk_wire_ds_copy_t *cp = &cps[ci];
        if (cp->src_ds_id == 0u || cp->src_ds_id >= VK_MAX_HOST_DS ||
            cp->dst_ds_id == 0u || cp->dst_ds_id >= VK_MAX_HOST_DS || cp->count == 0u) continue;
        vk_host_ds_t *sds = &m->host_ds[cp->src_ds_id];
        vk_host_ds_t *dds = &m->host_ds[cp->dst_ds_id];
        if (!sds->valid || !dds->valid) continue;
        if (sds->has_tex) dds->has_tex = 1u;
        vk_desc_dsl_view_t sdsl_v, ddsl_v;
        const vk_desc_dsl_view_t *sdsl = vk_desc_layout_get_dsl(m->layouts, sds->dsl_id, &sdsl_v) ? &sdsl_v : NULL;
        const vk_desc_dsl_view_t *ddsl = vk_desc_layout_get_dsl(m->layouts, dds->dsl_id, &ddsl_v) ? &ddsl_v : NULL;
        vk_host_iub_t *siub = iub_find(sds, cp->src_binding);
        if (siub) {
            uint32_t src_off = cp->src_array_elem, dst_off = cp->dst_array_elem, sz = cp->count;
            if (src_off < 256u && dst_off < 256u) {
                if (src_off + sz > 256u) sz = 256u - src_off;
                if (dst_off + sz > 256u) sz = 256u - dst_off;
                uint8_t tmp[256];
                bs_mem_copy(m->mem, tmp, sizeof(tmp), siub->data + src_off, sz);
                vk_host_iub_t *diub = iub_upsert(m->mem, dds, cp->dst_binding);
                if (diub) { bs_mem_copy(m->mem, diub->data + dst_off, 256u - dst_off, tmp, sz); if (dst_off + sz > diub->len) diub->len = dst_off + sz; }
            }
            if (++dds->version == 0u) dds->version = 1u;
            continue;
        }
        int rev = (sds == dds && cp->src_binding == cp->dst_binding && cp->dst_array_elem > cp->src_array_elem);
        int bump_ver = 0;
        for (uint32_t step = 0u; step < cp->count; step++) {
            uint32_t j = rev ? (cp->count - 1u - step) : step;
            uint32_t sb = cp->src_binding, se = cp->src_array_elem + j;
            uint32_t db = cp->dst_binding, de = cp->dst_array_elem + j;
            vk_desc_layout_resolve_elem(sdsl, cp->src_binding, cp->src_array_elem, j, &sb, &se);
            vk_desc_layout_resolve_elem(ddsl, cp->dst_binding, cp->dst_array_elem, j, &db, &de);
            if (desc_copy_one_elem(m, cp->src_ds_id, sds, sdsl, sb, se,
                                   cp->dst_ds_id, dds, ddsl, db, de)) {
                bump_ver = 1;
            }
        }
        if (bump_ver && ++dds->version == 0u) dds->version = 1u;
    }
}

void p_vk_descriptors_handle_ctrl(p_vk_descriptors_t *m, const vk_ds_ctrl_pkt_t *p,
                             const uint8_t *raw, uint32_t raw_len) {
    if (!m || !p || !m->host_ds) return;
    switch (p->op) {
        case VK_DS_CTRL_CREATE_DSL:  vk_desc_layout_create_dsl(m->layouts, raw, raw_len); break;
        case VK_DS_CTRL_DESTROY_DSL: vk_desc_layout_destroy_dsl(m->layouts, p->id0);      break;
        case VK_DS_CTRL_CREATE_PL:   vk_desc_layout_create_pl(m->layouts, raw, raw_len);  break;
        case VK_DS_CTRL_DESTROY_PL:  vk_desc_layout_destroy_pl(m->layouts, p->id0);       break;
        case VK_DS_CTRL_ALLOC_DS:    ds_init_slot(m, p->id0, p->id1, 0u);                 break;
        case VK_DS_CTRL_FREE_DS:
            if (p->id0 > 0u && p->id0 < VK_MAX_HOST_DS) {
                ds_free_slot(m, p->id0, (m->host_ds[p->id0].pool_id != 0u || p->id1 != 0u));
            }
            break;
        case VK_DS_CTRL_RESET_POOL: dpool_drain(m, p->id0); break;
        case VK_DS_CTRL_DESTROY_POOL:
            if (m->host_dpools && p->id0 > 0u && p->id0 < VK_MAX_HOST_DPOOL && m->host_dpools[p->id0].valid) {
                dpool_drain(m, p->id0);
                bs_mem_zero(m->mem, &m->host_dpools[p->id0], sizeof(m->host_dpools[p->id0]));
                vk_id_pool_free(m->dpool_pool, p->id0);
            }
            break;
        case VK_DS_CTRL_PATCH_BINDLESS:
            p_vk_bindless_patch_legacy(m->bindless, p->id1, p->aux, p->aux2);
            break;
        case VK_DS_CTRL_COPY_DS: handle_copy_ds(m, p->aux, raw, raw_len); break;
        default: break;
    }
}

static void ds_fill_bind_info(const vk_desc_dsl_view_t *dsl, uint32_t eff_bind, uint32_t eff_ael,
                              const vk_ds_write_ent_t *w, vk_desc_bind_info_t *b) {
    b->binding    = eff_bind;
    b->array_elem = eff_ael;
    b->desc_type  = w->desc_type;
    b->flags      = w->flags;
    if (w->desc_type == VK_DT_COMBINED_IMAGE_SAMPLER) {
        b->slot = w->slot; b->gen = w->gen;
        if ((w->flags & 1u) && !vk_desc_layout_dsl_has_imm(dsl, eff_bind, eff_ael)) {
            b->smp_slot = w->smp_slot; b->smp_gen = w->smp_gen;
        }
    } else if (w->desc_type == VK_DT_SAMPLER) {
        if (!vk_desc_layout_dsl_has_imm(dsl, eff_bind, eff_ael)) {
            b->slot = w->smp_slot ? w->smp_slot : w->slot;
            b->gen  = w->smp_slot ? w->smp_gen  : w->gen;
            b->smp_slot = b->slot; b->smp_gen = b->gen;
        }
    } else if (vk_dt_is_buffer(w->desc_type)) {
        b->slot = w->slot; b->gen = w->gen;
        b->buf_offset = w->buf_offset; b->buf_range = w->buf_range; b->buf_total_size = w->buf_total_size;
    } else {
        b->slot = w->slot; b->gen = w->gen;
    }
}

static int apply_write_entry(p_vk_descriptors_t *m, vk_host_ds_t *ds, const vk_desc_dsl_view_t *dsl,
                             const vk_ds_write_ent_t *w, const uint8_t *iub_base, uint32_t iub_bytes,
                             int allow_bindless) {
    if (w->desc_type == VK_DT_INLINE_UNIFORM_BLOCK) {
        uint32_t off = w->array_elem, sz = w->slot, src_off = w->gen;
        if (off < 256u && sz > 0u && (size_t)src_off + sz <= iub_bytes) {
            if (off + sz > 256u) sz = 256u - off;
            vk_host_iub_t *iub = iub_upsert(m->mem, ds, w->binding);
            if (iub) { bs_mem_copy(m->mem, iub->data + off, 256u - off, iub_base + src_off, sz); if (off + sz > iub->len) iub->len = off + sz; }
        }
        return 1;
    }
    uint32_t eff_bind = w->binding, eff_ael = w->array_elem;
    vk_desc_layout_resolve_elem(dsl, w->binding, w->array_elem, 0u, &eff_bind, &eff_ael);
    const vk_wire_dsl_decl_t *dl = vk_desc_layout_dsl_find_decl(dsl, eff_bind);
    if (allow_bindless && dl && (dl->flags & 2u) != 0u) {
        if (vk_dt_is_texture(w->desc_type)) ds->has_tex = 1u;
        vk_desc_bind_info_t info;
        bs_mem_zero(m->mem, &info, sizeof(info));
        ds_fill_bind_info(dsl, eff_bind, eff_ael, w, &info);
        int ptr_chg = p_vk_desc_table_write(m->desc_tables, w->ds_id, eff_bind, eff_ael,
                                            ds_decl_cap(ds, dl), ds_is_host_only(m, ds, dsl),
                                            ds_decl_needs_size_tbl(dl), &info);
        return (ptr_chg && ds->ever_baked) ? 1 : 0;
    }
    if (allow_bindless) {
        int bsl = vk_dt_is_sampled_image(w->desc_type) ? vk_desc_layout_dsl_bl_slice(dsl, eff_bind) : -1;
        if (bsl >= 0) {
            int created = 0;
            if (eff_ael < VK_BINDLESS_SLICE_ELEMS) {
                uint32_t cap = ds_decl_cap(ds, dl);
                created = p_vk_bindless_bind_vtex(m->bindless, w->ds_id, ds->dsl_id, (uint32_t)bsl, eff_ael, cap, w->slot);
            }
            if ((w->flags & 1u) && w->smp_slot != 0u && w->smp_slot != ds->bindless_smp_slot &&
                !vk_desc_layout_dsl_has_imm(dsl, eff_bind, eff_ael)) {
                ds->bindless_smp_slot = w->smp_slot;
                ds->bindless_smp_gen  = w->smp_gen;
                if (++ds->version == 0u) ds->version = 1u;
            }
            return (created && ds->ever_baked) ? 1 : 0;
        }
    }
    if (w->desc_type == VK_DT_STORAGE_IMAGE && w->slot != 0u) {
        p_vk_images_promote_usage(m->deps.tex, w->slot, 4u);
    }
    if (vk_dt_is_texture(w->desc_type)) {
        if (w->slot != 0u) (void)p_vk_images_demote_memoryless(m->deps.tex, w->slot);
        ds->has_tex = 1u;
    }
    vk_desc_bind_info_t *b = bind_upsert(m->mem, ds, eff_bind, eff_ael);
    if (!b) return 0;
    ds_fill_bind_info(dsl, eff_bind, eff_ael, w, b);
    return 1;
}

void p_vk_descriptors_handle_update(p_vk_descriptors_t *m, const vk_ds_update_pkt_t *p,
                               const uint8_t *raw, uint32_t raw_len) {
    if (!m || !p || !m->host_ds || p->entry_count == 0u || !raw) return;
    if (raw_len < (size_t)p->entry_count * sizeof(vk_ds_write_ent_t)) return;
    const vk_ds_write_ent_t *ents = (const vk_ds_write_ent_t *)raw;
    uint32_t last_ds_id = 0u;
    for (uint32_t i = 0u; i < p->entry_count; i++) {
        const vk_ds_write_ent_t *w = &ents[i];
        if (w->ds_id == 0u || w->ds_id >= VK_MAX_HOST_DS) continue;
        vk_host_ds_t *ds = &m->host_ds[w->ds_id];
        if (!ds->valid) continue;
        vk_desc_dsl_view_t dsl_v;
        const vk_desc_dsl_view_t *dsl = vk_desc_layout_get_dsl(m->layouts, ds->dsl_id, &dsl_v) ? &dsl_v : NULL;
        if (apply_write_entry(m, ds, dsl, w, raw, raw_len, 1) && w->ds_id != last_ds_id) {
            if (++ds->version == 0u) ds->version = 1u;
            last_ds_id = w->ds_id;
        }
    }
}

int p_vk_descriptors_get_pl_bind_map(const p_vk_descriptors_t *m, uint32_t pl_id,
                                uint32_t *out_argbuf_set_mask,
                                p_vk_kit_spirv_bind_entry_t *out_map, uint32_t max_entries,
                                uint32_t *out_count) {
    return m ? vk_desc_layout_get_pl_bind_map(m->layouts, pl_id, out_argbuf_set_mask, out_map, max_entries, out_count) : 0;
}

/* ---------------- Ring Allocator & OVF Flush ---------------- */

static uint32_t desc_ring_alloc(p_vk_descriptors_t *m, uint32_t alloc_sz) {
    uint32_t r = m->frame_ring_idx;
    if (__builtin_expect(!m->tongs_vt.stream_can_alloc(m->stream, alloc_sz), 0)) {
        uint32_t next_r = (r + 1u) % 3u;
        int committed = (m->deps.on_ring_exhausted) ? m->deps.on_ring_exhausted(m->deps.cb_ctx, next_r) : 0;
        if (committed) {
            uint64_t cfn = desc_frame_n(m);
            if (cfn > m->ring_commit_fn[r]) m->ring_commit_fn[r] = cfn;
            r = next_r;
            m->frame_ring_idx = r;
            (void)m->tongs_vt.stream_begin(m->stream, r, 0u, 1u);
            m->ring_wait_pending[r] = 1u;
            desc_wait_ring_ready(m, r);
            m->ring_argbuf_primed_enc[r] = NULL;
            m->ring_ovf_bound_enc[r] = NULL;
            struct bs_core_cmd_enc *cur_enc = desc_enc(m);
            bs_buf_id hbuf = desc_heap_buf(m);
            if (cur_enc && m->ring_argbuf_primed_enc[r] != cur_enc) {
                for (uint32_t bs = VK_MTL_ARGBUF_SET_BASE; bs <= VK_MTL_ARGBUF_SET_END; bs++) {
                    desc_bind_tongs_buf(m, cur_enc, bs, hbuf, 0u);
                }
                desc_bind_tongs_buf(m, cur_enc, VK_MTL_OVF_BUF_IDX, hbuf, 0u);
                m->ring_argbuf_primed_enc[r] = cur_enc;
            }
            uint32_t rbp = (m->active_bp < VK_DESC_BP_RT) ? (uint32_t)m->active_bp : VK_DESC_BP_GFX;
            for (uint32_t si = 0u; si < 8u; si++) {
                if (m->cur_ds_ab_valid[rbp][si]) {
                    desc_bind_tongs_buf(m, desc_enc(m), VK_MTL_ARGBUF_SET_BASE + si, hbuf, m->cur_ds_ab_off[rbp][si]);
                }
            }
            if (m->dyn_offsets_len[rbp] > 0u) {
                desc_emit_inline(m, VK_MTL_DYN_OFF_BUF_IDX, 3u, m->dyn_offsets[rbp], m->dyn_offsets_len[rbp] * 4u);
            }
        } else {
            (void)m->tongs_vt.stream_begin(m->stream, r, 0u, 1u);
            if (m->ring_commit_fn[r] != 0ull) m->ring_wait_pending[r] = 1u;
            m->ring_argbuf_primed_enc[r] = NULL;
            m->ring_ovf_bound_enc[r]     = NULL;
        }
    }
    desc_wait_ring_ready(m, r);
    uint32_t dst_off = 0u;
    (void)m->tongs_vt.stream_alloc(m->stream, alloc_sz, &dst_off, NULL, NULL);
    return dst_off;
}

void p_vk_descriptors_flush_ovf(p_vk_descriptors_t *m) {
    if (!m) return;
    uint32_t r = m->frame_ring_idx;
    struct bs_core_cmd_enc *cur_enc = desc_enc(m);
    p_vk_descriptors_ensure_desc_heap_booted(m);
    if (m->ovf_dirty_mask[0] == 0ull && m->ovf_dirty_mask[1] == 0ull &&
        cur_enc && m->ring_ovf_bound_enc[r] == cur_enc) return;
    uint32_t ovf_n = m->ovf_hi_water ? ((m->ovf_hi_water + 1u) & ~1u) : 2u;
    if (ovf_n > VK_OVF_SLOT_COUNT) ovf_n = VK_OVF_SLOT_COUNT;
    uint32_t dst_off = desc_ring_alloc(m, ovf_n * 8u);
    r = m->frame_ring_idx;
    bs_buf_id hbuf = desc_heap_buf(m);

    bs_tongs_entry_t ents[BS_TONGS_MAX_BATCH];
    uint32_t k = 0u;
    while (k < ovf_n) {
        uint32_t n = (ovf_n - k > BS_TONGS_MAX_BATCH) ? BS_TONGS_MAX_BATCH : (ovf_n - k);
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t idx  = k + i;
            uint32_t kind = (m->ovf_kind[idx] == VK_OVF_KIND_TLAS)
                                ? BS_TONGS_KIND_ACCEL_STRUCT : BS_TONGS_KIND_BUFFER;
            uint64_t off  = (m->ovf_kind[idx] == VK_OVF_KIND_BUFFER && m->ovf_handle[idx] != 0ull)
                                ? (uint64_t)m->ovf_off[idx] : 0ull;
            ents[i] = (bs_tongs_entry_t){ kind, dst_off + idx * 8u, m->ovf_handle[idx], off, 0u, 0u };
        }
        (void)m->tongs_vt.write_batch(m->tongs, hbuf, ents, n);
        k += n;
    }
    cur_enc = desc_enc(m);
    desc_bind_tongs_buf(m, cur_enc, VK_MTL_OVF_BUF_IDX, hbuf, dst_off);
    m->ring_ovf_bound_enc[r] = cur_enc;
    m->ovf_dirty_mask[0] = m->ovf_dirty_mask[1] = 0ull;
}

/* ---------------- Prepare CmdBuf & Binding Execution ---------------- */

void p_vk_descriptors_unpack_bind_ds(const vk_cmd_bind_ds_host_t *dh, uint32_t cmd_size,
                                uint32_t *single_id_buf,
                                const uint32_t **out_ds_ids, uint32_t *out_set_cnt,
                                const uint32_t **out_dyn_offs, uint32_t *out_dyn_cnt) {
    uint32_t avail_u32 = (cmd_size > (uint32_t)sizeof(*dh)) ? (uint32_t)((cmd_size - sizeof(*dh)) / 4u) : 0u;
    const uint32_t *payload = (const uint32_t *)(dh + 1);
    if ((dh->flags & VK_BIND_DS_FLAG_MULTI) != 0u) {
        uint32_t sc = (dh->ds_id > avail_u32) ? avail_u32 : dh->ds_id;
        uint32_t dc = (dh->dyn_count <= avail_u32 - sc) ? dh->dyn_count : (avail_u32 - sc);
        if (out_ds_ids)   *out_ds_ids   = (sc > 0u) ? payload : NULL;
        if (out_set_cnt)  *out_set_cnt  = sc;
        if (out_dyn_offs) *out_dyn_offs = (dc > 0u) ? (payload + sc) : NULL;
        if (out_dyn_cnt)  *out_dyn_cnt  = dc;
    } else {
        *single_id_buf = dh->ds_id;
        uint32_t dc = (dh->dyn_count <= avail_u32) ? dh->dyn_count : avail_u32;
        if (out_ds_ids)   *out_ds_ids   = single_id_buf;
        if (out_set_cnt)  *out_set_cnt  = 1u;
        if (out_dyn_offs) *out_dyn_offs = (dc > 0u) ? payload : NULL;
        if (out_dyn_cnt)  *out_dyn_cnt  = dc;
    }
}

void p_vk_descriptors_prepare_cmdbuf(p_vk_descriptors_t *m, const uint8_t *base, uint32_t byte_len) {
    if (!m) return;
    uint32_t ring = m->frame_ring_idx;
    struct bs_core_cmd_enc *cur_enc = desc_enc(m);
    if (__builtin_expect(cur_enc && !__atomic_load_n(&m->bda_gpu_ready, __ATOMIC_ACQUIRE), 0)) {
        m->bda_booted = 1u; (void)p_vk_descriptors_boot_bda_gpu(m);
    }
    if (__builtin_expect(m->bda_pending_cnt > 0u, 0)) p_vk_descriptors_flush_bda(m);
    if (__builtin_expect(m->desc_heap_booted && cur_enc && m->ring_argbuf_primed_enc[ring] != cur_enc, 0)) {
        bs_buf_id hbuf = desc_heap_buf(m);
        for (uint32_t bs = VK_MTL_ARGBUF_SET_BASE; bs <= VK_MTL_ARGBUF_SET_END; bs++) {
            desc_bind_tongs_buf(m, cur_enc, bs, hbuf, 0u);
        }
        if (m->ring_ovf_bound_enc[ring] != cur_enc) {
            desc_bind_tongs_buf(m, cur_enc, VK_MTL_OVF_BUF_IDX, hbuf, 0u);
        }
        m->ring_argbuf_primed_enc[ring] = cur_enc;
    }
    if (__builtin_expect(m->ovf_any_bound && cur_enc && m->ring_ovf_bound_enc[ring] != cur_enc, 0)) p_vk_descriptors_flush_ovf(m);
    if (__builtin_expect(m->bda_booted, 0)) {
        bs_buf_id bda = { __atomic_load_n(&m->bda_buf.raw, __ATOMIC_ACQUIRE) };
        desc_bind_tongs_buf(m, cur_enc, VK_MTL_BDA_TBL_BUF_IDX, bda, 0u);
    }
    if (__builtin_expect(p_vk_bindless_has_dirty(m->bindless), 0)) p_vk_bindless_flush_dirty(m->bindless);
    if (__builtin_expect(p_vk_desc_table_has_dirty(m->desc_tables), 0)) p_vk_desc_table_flush_dirty(m->desc_tables);
    if (__builtin_expect(!p_vk_bindless_is_booted(m->bindless) &&
                         vk_desc_layout_has_any_bindless(m->layouts) && base != NULL, 0)) {
        vk_cmd_iter_t it;
        vk_cmd_iter_init(&it, base, 0u, byte_len);
        const vk_cmd_hdr_t *sh;
        while ((sh = vk_cmd_iter_next(&it, NULL)) != NULL) {
            if (sh->op == VK_CMD_BIND_DS_HOST) {
                uint32_t sid_tmp = 0u, sc = 0u;
                const uint32_t *sids = NULL;
                p_vk_descriptors_unpack_bind_ds((const vk_cmd_bind_ds_host_t *)sh, sh->size, &sid_tmp, &sids, &sc, NULL, NULL);
                for (uint32_t si = 0u; si < sc; si++) {
                    const vk_host_ds_t *hds = desc_valid_ds(m, sids[si]);
                    if (hds && vk_desc_layout_dsl_is_bindless(m->layouts, hds->dsl_id)) {
                        p_vk_bindless_ensure_booted(m->bindless);
                        return;
                    }
                }
            }
        }
    }
}

static void vol_track_bound_ds(p_vk_descriptors_t *m, const vk_host_ds_t *ds, uint32_t set_idx) {
    uint32_t w = 0u;
    for (uint32_t i = 0u; i < m->comp_vol_bound_cnt; i++) {
        if (m->comp_vol_bound[i].set_idx != set_idx) {
            if (w != i) m->comp_vol_bound[w] = m->comp_vol_bound[i];
            w++;
        }
    }
    m->comp_vol_bound_cnt = w;
    if (!ds || !m->deps.tex) return;
    for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
        const vk_desc_bind_info_t *b = &ds->binds[bi];
        if (b->desc_type != VK_DT_STORAGE_IMAGE || b->slot == 0u) continue;
        vk_tex_info_t ti;
        if (p_vk_images_get_info(m->deps.tex, b->slot, &ti) &&
            ti.vol_shadow_slot != 0u && m->comp_vol_bound_cnt < 16u) {
            uint32_t idx = m->comp_vol_bound_cnt++;
            m->comp_vol_bound[idx].set_idx     = set_idx;
            m->comp_vol_bound[idx].shadow_slot = ti.vol_shadow_slot;
            m->comp_vol_bound[idx].shadow_gen  = ti.vol_shadow_gen;
            m->comp_vol_bound[idx].base_mip    = ti.view_base_mip;
            m->comp_vol_bound[idx].mip_count   = (uint16_t)(ti.mip_levels ? ti.mip_levels : 1u);
        }
    }
}

static int ds_update_scalar_dyn_offsets(p_vk_descriptors_t *m, const vk_desc_dsl_view_t *dsl,
                                        uint32_t pl_id, uint32_t bp, uint32_t set_idx,
                                        const uint32_t *dyn_offs, uint32_t dyn_count, int emit_now) {
    if (!dsl || dsl->dyn_buf_count == 0u || !dsl->decls || bp >= VK_DESC_BP_COUNT) return 0;
    uint32_t base_idx = vk_desc_layout_pl_set_dyn_base(m->layouts, pl_id, set_idx);
    uint32_t scalar_idx = 0u, tmp_di = 0u;
    for (uint32_t di = 0u; di < dsl->decl_count; di++) {
        uint32_t dt = dsl->decls[di].desc_type;
        if (dt == VK_DT_UNIFORM_BUFFER_DYNAMIC || dt == VK_DT_STORAGE_BUFFER_DYNAMIC) {
            uint32_t cnt = dsl->decls[di].count ? dsl->decls[di].count : 1u;
            if (cnt == 1u) {
                uint32_t idx = base_idx + scalar_idx;
                if (idx < 32u) {
                    m->dyn_offsets[bp][idx] = (dyn_offs && tmp_di < dyn_count) ? dyn_offs[tmp_di] : 0u;
                    if (idx + 1u > m->dyn_offsets_len[bp]) m->dyn_offsets_len[bp] = idx + 1u;
                }
                scalar_idx++;
                tmp_di++;
            } else {
                tmp_di += cnt;
            }
        }
    }
    if (emit_now && bp != VK_DESC_BP_RT && scalar_idx > 0u && m->dyn_offsets_len[bp] > 0u) {
        desc_emit_inline(m, VK_MTL_DYN_OFF_BUF_IDX, 3u, m->dyn_offsets[bp], m->dyn_offsets_len[bp] * 4u);
    }
    return (scalar_idx > 0u) ? 1 : 0;
}

static int ds_has_dynamic_tex(const p_vk_descriptors_t *m, const vk_host_ds_t *ds) {
    for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
        const vk_desc_bind_info_t *b = &ds->binds[bi];
        if (b->slot == 0u) continue;
        if (vk_dt_is_texture(b->desc_type)) {
            uint32_t ps = p_vk_images_peek_phys(m->deps.tex, b->slot);
            if (ps == 0u || (p_vk_images_slot_is_rg_managed(ps) && m->deps.frame->tex_is_remapped(m->deps.rg, ps))) {
                return 1;
            }
        }
    }
    return 0;
}

static inline void desc_push_raw(p_vk_descriptors_t *m, uint32_t off, uint32_t kind, uint64_t handle_raw,
                                 uint64_t extra, uint32_t ds, uint32_t dg) {
    bs_tongs_entry_t e = { kind, off, handle_raw, extra, ds, dg };
    (void)m->tongs_vt.stream_writer_push(m->stream, &e);
}
static inline void desc_push_tex(p_vk_descriptors_t *m, uint32_t off, const vk_desc_bind_info_t *b, uint32_t dt) {
    if (b && b->slot == 0u && (b->flags & VK_DS_WRITE_FLAG_EXPLICIT_NULL)) {
        desc_push_raw(m, off, BS_TONGS_KIND_RAW_U64, 0ull, 0ull, 0u, 0u);
        return;
    }
    uint32_t s = 0u, g = 0u;
    if (b && b->slot != 0u) desc_resolve_tex(m, dt, b->slot, b->gen, &s, &g);
    bs_tex_id tid = (s != 0u) ? p_vk_images_resolve_id(m->deps.tex, s, g) : (bs_tex_id){ 0ull };
    desc_push_raw(m, off, BS_TONGS_KIND_TEXTURE, tid.raw, 0ull, s, g);
}
static inline void desc_push_smp(p_vk_descriptors_t *m, uint32_t off, uint32_t smp_slot, uint32_t smp_gen) {
    bs_smp_id sid = (smp_slot != 0u) ? p_vk_images_smp_resolve(m->deps.tex, smp_slot, smp_gen) : (bs_smp_id){ 0ull };
    desc_push_raw(m, off, BS_TONGS_KIND_SAMPLER, sid.raw, 0ull, smp_slot, smp_gen);
}

static void ds_write_buf_argbuf_entry(p_vk_descriptors_t *m, const vk_desc_bind_info_t *b,
                                      uint32_t sid, uint32_t baked_off, int scalar_dyn,
                                      uint32_t *sz_tbl, uint32_t nslots) {
    bs_buf_id bid = { 0ull };
    uint64_t extra = 0ull;
    uint32_t dslot = 0u, dgen = 0u;
    if (b && b->slot != 0u) {
        uint32_t boff = 0u;
        dslot = b->slot;
        dgen  = b->gen ? b->gen : 1u;
        bid   = p_vk_kit_buffer_resolve_buf(m->deps.mm, dslot, dgen, &boff);
        extra = (uint64_t)b->buf_offset + (uint64_t)baked_off + (uint64_t)boff;
        if (sid < nslots) {
            uint64_t tot_off = (uint64_t)b->buf_offset + (uint64_t)baked_off;
            uint32_t avail   = ((uint64_t)b->buf_total_size > tot_off) ? (uint32_t)((uint64_t)b->buf_total_size - tot_off) : 0u;
            int is_whole     = (b->buf_range == 0xFFFFFFFFu) ? 1 : 0;
            uint32_t eff     = (!is_whole && b->buf_range < avail) ? b->buf_range : avail;
            sz_tbl[sid]      = (scalar_dyn && is_whole) ? ((eff & 0x7FFFFFFFu) | 0x80000000u) : eff;
        }
    }
    desc_push_raw(m, sid * 8u, BS_TONGS_KIND_BUFFER, bid.raw, extra, dslot, dgen);
}

static void ds_write_argbuf_decls(p_vk_descriptors_t *m, uint32_t ds_id, vk_host_ds_t *ds, const vk_desc_dsl_view_t *dsl,
                                  const uint32_t *dyn_offs, uint32_t dyn_count, uint32_t *sz_tbl, uint32_t nslots) {
    uint32_t di_dyn = 0u;
    for (uint32_t di = 0u; di < dsl->decl_count; di++) {
        const vk_wire_dsl_decl_t *dl = &dsl->decls[di];
        if (dl->desc_type == VK_DT_INLINE_UNIFORM_BLOCK) {
            vk_host_iub_t *iub = iub_find(ds, dl->binding);
            (void)m->tongs_vt.stream_writer_push_inline_bytes(m->stream, dl->arg_id, dl->arg_span, iub ? iub->data : NULL, iub ? iub->len : 0u);
            continue;
        }
        if (dl->flags & 1u) {
            int bsl = vk_desc_layout_dsl_bl_slice(dsl, dl->binding);
            bs_buf_id bl_buf = { 0ull };
            if (ds_id != 0u && bsl >= 0) {
                uint32_t cap = ds_decl_cap(ds, dl);
                bl_buf = p_vk_bindless_ensure_table(m->bindless, ds_id, (uint32_t)bsl, cap, NULL);
            }
            desc_push_raw(m, (uint32_t)dl->arg_id * 8u, BS_TONGS_KIND_BUFFER, bl_buf.raw, 0ull, 0u, 0u);
            if (dl->desc_type == VK_DT_COMBINED_IMAGE_SAMPLER) {
                desc_push_smp(m, (uint32_t)dl->arg_smp_id * 8u, ds->bindless_smp_slot, ds->bindless_smp_gen);
            }
            continue;
        }
        if (dl->flags & 2u) {
            bs_buf_id h_buf = { 0ull }, s_buf = { 0ull };
            int need_sz = ds_decl_needs_size_tbl(dl);
            if (ds_id != 0u && !ds_is_host_only(m, ds, dsl)) {
                (void)p_vk_desc_table_ensure_gpu(m->desc_tables, ds_id, dl->binding,
                                                 ds_decl_cap(ds, dl), need_sz, &h_buf, &s_buf);
            }
            desc_push_raw(m, (uint32_t)dl->arg_id * 8u, BS_TONGS_KIND_BUFFER, h_buf.raw, 0ull, 0u, 0u);
            if (need_sz && dl->arg_smp_id > 0u) {
                desc_push_raw(m, (uint32_t)dl->arg_smp_id * 8u, BS_TONGS_KIND_BUFFER, s_buf.raw, 0ull, 0u, 0u);
            }
            continue;
        }
        uint32_t cnt = (ds->has_var_desc && (dl->binding_flags & 8u))
                           ? ((ds->var_desc_count < dl->count) ? ds->var_desc_count : dl->count) : (dl->count ? dl->count : 1u);
        if (cnt == 0u) continue;
        int is_dyn = vk_dt_is_dynamic_buf(dl->desc_type);
        if (!is_dyn && cnt > 1u && (dl->desc_type == VK_DT_UNIFORM_BUFFER || dl->desc_type == VK_DT_STORAGE_BUFFER)) {
            for (uint32_t bi = bind_lower_bound(ds, dl->binding); bi < ds->bind_cnt && ds->binds[bi].binding == dl->binding; bi++) {
                const vk_desc_bind_info_t *b = &ds->binds[bi];
                if (b->array_elem < cnt && b->slot != 0u) ds_write_buf_argbuf_entry(m, b, (uint32_t)dl->arg_id + b->array_elem, 0u, 0, sz_tbl, nslots);
            }
            continue;
        }
        uint32_t cur_bi = bind_lower_bound(ds, dl->binding);
        for (uint32_t ae = 0u; ae < cnt; ae++) {
            while (cur_bi < ds->bind_cnt && ds->binds[cur_bi].binding == dl->binding &&
                   ds->binds[cur_bi].array_elem < ae) {
                cur_bi++;
            }
            const vk_desc_bind_info_t *b = (cur_bi < ds->bind_cnt &&
                                            ds->binds[cur_bi].binding == dl->binding &&
                                            ds->binds[cur_bi].array_elem == ae)
                                           ? &ds->binds[cur_bi++] : NULL;
            uint32_t boff = ((uint32_t)dl->arg_id + ae) * 8u;
            uint32_t eff_dt = (dl->desc_type == VK_DT_MUTABLE_EXT && b) ? b->desc_type : dl->desc_type;
            switch (eff_dt) {
                case VK_DT_UNIFORM_BUFFER: case VK_DT_UNIFORM_BUFFER_DYNAMIC:
                case VK_DT_STORAGE_BUFFER: case VK_DT_STORAGE_BUFFER_DYNAMIC: {
                    uint32_t dyn_off = is_dyn ? ((dyn_offs && di_dyn < dyn_count) ? dyn_offs[di_dyn++] : 0u) : 0u;
                    ds_write_buf_argbuf_entry(m, b, (uint32_t)dl->arg_id + ae, (is_dyn && cnt > 1u) ? dyn_off : 0u, (is_dyn && cnt == 1u) ? 1 : 0, sz_tbl, nslots);
                    break;
                }
                case VK_DT_ACCELERATION_STRUCTURE_KHR: {
                    uint32_t as_s = (b && b->slot) ? b->slot : 0u;
                    uint32_t as_g = as_s ? (b->gen ? b->gen : 1u) : 0u;
                    bs_as_id aid  = (as_s && m->deps.resolve_as) ? m->deps.resolve_as(m->deps.cb_ctx, as_s, as_g) : (bs_as_id){ 0ull };
                    desc_push_raw(m, boff, BS_TONGS_KIND_ACCEL_STRUCT, aid.raw, 0ull, as_s, as_g);
                    break;
                }
                case VK_DT_COMBINED_IMAGE_SAMPLER:
                    desc_push_tex(m, boff, b, eff_dt);
                    if (dl->desc_type == VK_DT_COMBINED_IMAGE_SAMPLER) desc_push_smp(m, ((uint32_t)dl->arg_smp_id + ae) * 8u, b ? b->smp_slot : 0u, b ? b->smp_gen : 0u);
                    break;
                case VK_DT_SAMPLED_IMAGE: case VK_DT_INPUT_ATTACHMENT: case VK_DT_STORAGE_IMAGE:
                    desc_push_tex(m, boff, b, eff_dt); break;
                case VK_DT_UNIFORM_TEXEL_BUFFER: case VK_DT_STORAGE_TEXEL_BUFFER: {
                    desc_push_tex(m, boff, b, eff_dt);
                    uint32_t sid = (uint32_t)dl->arg_id + ae;
                    if (sz_tbl && sid < nslots && b && b->slot != 0u && m->deps.tex) {
                        sz_tbl[sid] = p_vk_images_bufview_texel_shift(m->deps.tex, b->slot);
                    }
                    break;
                }
                case VK_DT_SAMPLER:
                    desc_push_smp(m, boff, b ? b->smp_slot : 0u, b ? b->smp_gen : 0u); break;
                default:
                    desc_push_raw(m, boff, BS_TONGS_KIND_BUFFER, 0ull, 0ull, 0u, 0u); break;
            }
        }
    }
}

static void ds_bind_argbuf(p_vk_descriptors_t *m, uint32_t ds_id, vk_host_ds_t *ds, const vk_desc_dsl_view_t *dsl,
                           uint32_t pl_id, uint32_t bp, uint32_t set_idx, int force_transient,
                           int in_pre_scan, const uint32_t *dyn_offs, uint32_t dyn_count) {
    if (in_pre_scan || bp == VK_DESC_BP_RT) {
        (void)ds_update_scalar_dyn_offsets(m, dsl, pl_id, bp, set_idx, dyn_offs, dyn_count, in_pre_scan);
    }
    int emit_enc = (bp != VK_DESC_BP_RT) ? 1 : 0;

    uint32_t ring = m->frame_ring_idx;
    struct bs_core_cmd_enc *cur_enc = desc_enc(m);
    p_vk_descriptors_ensure_desc_heap_booted(m);
    bs_buf_id hbuf = desc_heap_buf(m);
    if (emit_enc && cur_enc && m->ring_argbuf_primed_enc[ring] != cur_enc) {
        for (uint32_t bs = VK_MTL_ARGBUF_SET_BASE; bs <= VK_MTL_ARGBUF_SET_END; bs++) {
            desc_bind_tongs_buf(m, cur_enc, bs, hbuf, 0u);
        }
        if (m->ring_ovf_bound_enc[ring] != cur_enc) {
            desc_bind_tongs_buf(m, cur_enc, VK_MTL_OVF_BUF_IDX, hbuf, 0u);
        }
        m->ring_argbuf_primed_enc[ring] = cur_enc;
    }

    int has_dyn_res = 0;
    if (ds->has_tex) {
        m->stat_ds_dyn_scans++;
        has_dyn_res = ds_has_dynamic_tex(m, ds);
    }
    int has_arr_dyn  = ((dsl->flags & 4u) != 0u && dyn_count > 0u);
    int tex_epoch_ok = (!ds->has_tex || ds->baked_tex_epoch == p_vk_images_rebind_epoch(m->deps.tex));
    if (!force_transient && !has_dyn_res && !has_arr_dyn && tex_epoch_ok &&
        ds->baked_version == ds->version && ds->baked_version != 0u &&
        (ds->baked_in_static || ds->baked_ring_epoch == m->tongs_vt.stream_ring_epoch(m->stream, ring))) {
        m->stat_ds_hits++;
        if (emit_enc) desc_bind_tongs_buf(m, cur_enc, VK_MTL_ARGBUF_SET_BASE + set_idx, hbuf, ds->baked_heap_off);
        if (!in_pre_scan && bp < VK_DESC_BP_COUNT) { m->cur_ds_ab_valid[bp][set_idx] = 1u; m->cur_ds_ab_off[bp][set_idx] = ds->baked_heap_off; }
        return;
    }

    uint64_t pd_dyn_hash = 0ull;
    uint32_t pd_dyn_cnt  = has_arr_dyn ? dyn_count : 0u;
    if (pd_dyn_cnt > 0u && dyn_offs) {
        pd_dyn_hash = bs_hash_fnv64_u32s(BS_HASH_FNV64_SEED, dyn_offs, pd_dyn_cnt);
    }
    bs_tongs_pass_key_t pkey;
    bs_mem_zero(m->mem, &pkey, sizeof(pkey));
    pkey.handle    = (uint64_t)(uintptr_t)ds;
    pkey.dyn_hash  = pd_dyn_hash;
    pkey.version   = ds->version;
    pkey.set_idx   = set_idx;
    pkey.dyn_count = pd_dyn_cnt;
    pkey.tex_epoch = p_vk_images_rebind_epoch(m->deps.tex);
    pkey.check_tex = ds->has_tex ? 1u : 0u;
    uint32_t coff = 0u;
    if (!force_transient && m->tongs_vt.stream_pass_cache_lookup(m->stream, &pkey, &coff)) {
        m->stat_ds_hits++;
        if (emit_enc) desc_bind_tongs_buf(m, cur_enc, VK_MTL_ARGBUF_SET_BASE + set_idx, hbuf, coff);
        if (!in_pre_scan && bp < VK_DESC_BP_COUNT) { m->cur_ds_ab_valid[bp][set_idx] = 1u; m->cur_ds_ab_off[bp][set_idx] = coff; }
        return;
    }
    m->stat_ds_bakes++;

    uint32_t alloc_sz = (dsl->argbuf_bytes ? ((dsl->argbuf_bytes + 15u) & ~15u) : 16u) + 128u;
    uint32_t dst_off  = 0u;
    int use_static    = 0;
    if (!has_dyn_res && !has_arr_dyn && !(dsl->flags & 2u) && !force_transient && !ds->ever_baked &&
        m->tongs_vt.alloc_static(m->tongs, alloc_sz, &dst_off) == BS_TONGS_OK) {
        use_static = 1;
    } else {
        dst_off = desc_ring_alloc(m, alloc_sz);
        ring    = m->frame_ring_idx;
    }
    (void)m->tongs_vt.guard_fill_slice(m->tongs, hbuf, dst_off, alloc_sz);

    (void)m->tongs_vt.stream_writer_begin(m->stream, hbuf, dst_off);
    uint32_t sz_tbl[BS_TONGS_MAX_SIZE_TBL_SLOTS];
    uint32_t nslots = (dsl->argbuf_size_id > 0u)
                          ? ((dsl->argbuf_size_id <= BS_TONGS_MAX_SIZE_TBL_SLOTS) ? dsl->argbuf_size_id : BS_TONGS_MAX_SIZE_TBL_SLOTS)
                          : 0u;
    if (nslots > 0u) bs_mem_zero(m->mem, sz_tbl, (uint64_t)nslots * sizeof(uint32_t));
    ds_write_argbuf_decls(m, ds_id, ds, dsl, dyn_offs, dyn_count, sz_tbl, nslots);
    if (dsl->argbuf_size_id > 0u) {
        (void)m->tongs_vt.stream_writer_push_size_table(m->stream, dsl->argbuf_size_id, dsl->argbuf_sz_off, sz_tbl, nslots);
    }
    (void)m->tongs_vt.stream_writer_flush(m->stream);

    if (!force_transient && !has_dyn_res && !has_arr_dyn) {
        ds_release_static(m, ds);
        ds->baked_version    = ds->version;
        ds->baked_tex_epoch  = p_vk_images_rebind_epoch(m->deps.tex);
        ds->baked_heap_off   = dst_off;
        ds->baked_heap_size  = use_static ? alloc_sz : 0u;
        ds->baked_in_static  = (uint8_t)(use_static ? 1u : 0u);
        ds->baked_ring_epoch = m->tongs_vt.stream_ring_epoch(m->stream, ring);
    } else if (!force_transient) {
        m->tongs_vt.stream_pass_cache_insert(m->stream, &pkey, dst_off);
    }
    ds->ever_baked = 1u;
    if (emit_enc) desc_bind_tongs_buf(m, desc_enc(m), VK_MTL_ARGBUF_SET_BASE + set_idx, hbuf, dst_off);
    if (!in_pre_scan && bp < VK_DESC_BP_COUNT) { m->cur_ds_ab_valid[bp][set_idx] = 1u; m->cur_ds_ab_off[bp][set_idx] = dst_off; }
}

static void desc_bind_tlas(p_vk_descriptors_t *m, uint32_t pl_id, uint32_t set_idx,
                           uint32_t dset, uint32_t fbnd, const vk_desc_bind_info_t *b) {
    uint32_t mi = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, b->binding, b->array_elem, 0u);
    uint32_t bidx = m->deps.use_spvc ? ((mi != 0xFFFFFFFFu) ? mi : p_vk_kit_spirv_buf_idx(dset, fbnd)) : 2u;
    uint32_t ag = b->slot ? (b->gen ? b->gen : 1u) : 0u;
    bs_as_id aid = (b->slot && m->deps.resolve_as) ? m->deps.resolve_as(m->deps.cb_ctx, b->slot, ag) : (bs_as_id){ 0ull };
    if (bidx >= VK_OVF_SLOT_BASE && bidx < VK_OVF_SLOT_END) {
        desc_set_ovf_entry_typed(m, bidx, VK_OVF_KIND_TLAS, aid.raw, 0u);
    } else if (bidx < VK_DIRECT_BUF_MAX) {
        struct bs_core_cmd_enc *enc = desc_enc(m);
        if (enc && m->deps.frame && m->deps.frame->enc_set_arg) {
            bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_ACCEL_STRUCT, bidx, 0u, b->slot, ag, 0u, aid.raw };
            m->deps.frame->enc_set_arg(enc, &a);
        }
    } else {
        bs_nibbler_fault(m->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "desc_ring_or_oob", __func__,
                         b->slot, ag, BS_NIB_FMT_U32, "bidx", bidx);
    }
}

static void ds_bind_bindless(p_vk_descriptors_t *m, uint32_t ds_id, const vk_host_ds_t *ds,
                             const vk_desc_dsl_view_t *dsl, uint32_t pl_id, uint32_t bp,
                             uint32_t set_idx, int use_argbuf) {
    p_vk_bindless_ensure_booted(m->bindless);
    if (p_vk_bindless_has_dirty(m->bindless)) p_vk_bindless_flush_dirty(m->bindless);
    uint32_t cap0 = ds_bl_cap_for_binding(ds, dsl, dsl->bindless_first_binding);
    bs_buf_id bl_buf = (ds_id != 0u) ? p_vk_bindless_ensure_table(m->bindless, ds_id, 0u, cap0, NULL)
                                     : (bs_buf_id){ 0ull };
    if (bp == VK_DESC_BP_RT) { m->rt_bindless_ds = ds_id; return; }
    if (!BS_BUF_ID_IS_VALID(bl_buf) || p_vk_bindless_has_dirty(m->bindless)) {
        bs_nibbler_fault(m->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "bindless_unbound_at_bind", __func__,
                         set_idx, (uint32_t)p_vk_bindless_has_dirty(m->bindless), BS_NIB_FMT_U32, "valid",
                         BS_BUF_ID_IS_VALID(bl_buf) ? 1u : 0u);
    }
    struct bs_core_cmd_enc *enc = desc_enc(m);
    desc_bind_tongs_buf(m, enc, VK_MTL_BINDLESS_MAP_BUF_IDX, bl_buf, 0u);
    if (enc && m->deps.frame && m->deps.frame->enc_set_arg) {
        bs_core_cmd_arg_ids_t bt = { BS_CORE_ARG_BINDLESS_TEX, VK_MTL_BINDLESS_TEX_BUF_IDX, 0u, 0u, 0u, 0u, 0ull };
        m->deps.frame->enc_set_arg(enc, &bt);
    }
    if (!use_argbuf) {
        uint32_t si = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, dsl->bindless_first_binding, 0u, 2u);
        uint32_t smp_idx = (si != 0xFFFFFFFFu) ? si : p_vk_kit_spirv_smp_idx(set_idx, dsl->bindless_first_binding);
        if (smp_idx < 16u) {
            desc_set_smp_arg(m, smp_idx, ds->bindless_smp_slot, ds->bindless_smp_gen);
        }
    }
}

static void ds_bind_impl(p_vk_descriptors_t *m, uint32_t ds_id, vk_host_ds_t *ds, const vk_desc_dsl_view_t *dsl,
                         uint32_t pl_id, uint32_t bp, uint32_t set_idx, int force_transient,
                         int in_pre_scan, const uint32_t *dyn_offs, uint32_t dyn_count) {
    if (!m || !ds || !ds->valid) return;
    if (bp == VK_DESC_BP_COMP && m->deps.vol && m->deps.vol_vt &&
        __builtin_expect(m->deps.vol_vt->has_volumes(m->deps.vol) && !in_pre_scan, 0)) vol_track_bound_ds(m, ds, set_idx);
    int use_argbuf = (dsl && (dsl->flags & 1u) != 0u && set_idx < 8u &&
                      vk_desc_layout_pl_set_uses_argbuf(m->layouts, pl_id, set_idx));
    if (dsl && (dsl->flags & 8u) != 0u) ds_bind_bindless(m, ds_id, ds, dsl, pl_id, bp, set_idx, use_argbuf);
    if (dsl && (dsl->flags & 64u) != 0u && p_vk_desc_table_has_dirty(m->desc_tables)) p_vk_desc_table_flush_dirty(m->desc_tables);
    if (use_argbuf) { ds_bind_argbuf(m, ds_id, ds, dsl, pl_id, bp, set_idx, force_transient, in_pre_scan, dyn_offs, dyn_count); return; }
    if (!in_pre_scan && set_idx < 8u && bp < VK_DESC_BP_COUNT) m->cur_ds_ab_valid[bp][set_idx] = 0u;
    if (bp == VK_DESC_BP_RT) return;

    uint32_t di_dyn = 0u, dset = (set_idx < 6u) ? set_idx : 0u;
    for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
        const vk_desc_bind_info_t *b = &ds->binds[bi];
        uint32_t fbnd = b->binding + b->array_elem;
        switch (b->desc_type) {
            case VK_DT_COMBINED_IMAGE_SAMPLER: {
                uint32_t ti = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, b->binding, b->array_elem, 1u);
                uint32_t si = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, b->binding, b->array_elem, 2u);
                uint32_t ts = 0u, tg = 0u;
                if (b->slot != 0u) desc_resolve_tex(m, b->desc_type, b->slot, b->gen, &ts, &tg);
                desc_set_tex_arg(m, (ti != 0xFFFFFFFFu) ? ti : p_vk_kit_spirv_tex_idx(dset, fbnd), ts, tg);
                desc_set_smp_arg(m, (si != 0xFFFFFFFFu) ? si : p_vk_kit_spirv_smp_idx(dset, fbnd), b->smp_slot, b->smp_gen);
                break;
            }
            case VK_DT_SAMPLED_IMAGE:
            case VK_DT_INPUT_ATTACHMENT:
            case VK_DT_STORAGE_IMAGE:
            case VK_DT_UNIFORM_TEXEL_BUFFER:
            case VK_DT_STORAGE_TEXEL_BUFFER: {
                uint32_t ti = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, b->binding, b->array_elem, 1u);
                uint32_t ts = 0u, tg = 0u;
                if (b->slot != 0u) desc_resolve_tex(m, b->desc_type, b->slot, b->gen, &ts, &tg);
                desc_set_tex_arg(m, (ti != 0xFFFFFFFFu) ? ti : p_vk_kit_spirv_tex_idx(dset, fbnd), ts, tg);
                break;
            }
            case VK_DT_SAMPLER: {
                uint32_t si = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, b->binding, b->array_elem, 2u);
                desc_set_smp_arg(m, (si != 0xFFFFFFFFu) ? si : p_vk_kit_spirv_smp_idx(dset, fbnd), b->smp_slot, b->smp_gen);
                break;
            }
            case VK_DT_UNIFORM_BUFFER:
            case VK_DT_STORAGE_BUFFER:
            case VK_DT_UNIFORM_BUFFER_DYNAMIC:
            case VK_DT_STORAGE_BUFFER_DYNAMIC: {
                uint32_t doff = vk_dt_is_dynamic_buf(b->desc_type)
                                  ? ((dyn_offs && di_dyn < dyn_count) ? dyn_offs[di_dyn++] : 0u) : 0u;
                uint32_t boff = 0u, bg = b->slot ? (b->gen ? b->gen : 1u) : 0u;
                bs_buf_id bid = b->slot ? p_vk_kit_buffer_resolve_buf(m->deps.mm, b->slot, bg, &boff) : (bs_buf_id){ 0ull };
                uint32_t mi = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, b->binding, b->array_elem, 0u);
                uint32_t bidx = m->deps.use_spvc ? ((mi != 0xFFFFFFFFu) ? mi : p_vk_kit_spirv_buf_idx(dset, fbnd)) : 2u;
                uint32_t tot_off = b->slot ? (b->buf_offset + doff + boff) : 0u;
                if (bidx >= VK_OVF_SLOT_BASE && bidx < VK_OVF_SLOT_END) {
                    p_vk_descriptors_set_ovf_entry(m, bidx, bid, tot_off);
                } else {
                    desc_set_buf_arg(m, bidx, bid, tot_off, b->slot, bg);
                }
                break;
            }
            case VK_DT_ACCELERATION_STRUCTURE_KHR:
                desc_bind_tlas(m, pl_id, set_idx, dset, fbnd, b);
                break;
            default: break;
        }
    }
    for (uint32_t ii = 0u; ii < ds->iub_cnt; ii++) {
        if (ds->iubs[ii].len > 0u && ds->iubs[ii].len <= 256u) {
            uint32_t mi = vk_desc_layout_pl_lookup_msl(m->layouts, pl_id, set_idx, ds->iubs[ii].binding, 0u, 0u);
            uint32_t bidx = m->deps.use_spvc ? ((mi != 0xFFFFFFFFu) ? mi : p_vk_kit_spirv_buf_idx(dset, ds->iubs[ii].binding)) : 2u;
            desc_emit_inline(m, bidx, 3u, ds->iubs[ii].data, ds->iubs[ii].len);
        }
    }
}

static void desc_record_bound_set(p_vk_descriptors_t *m, uint32_t bp, uint32_t set_idx,
                                  uint32_t ds_id, uint32_t pl_id, int is_push,
                                  const uint32_t *dyn_offs, uint32_t dyn_cnt) {
    if (!m || bp >= VK_DESC_BP_COUNT || set_idx >= 8u) return;
    vk_bound_ds_rec_t *r = &m->cur_bound[bp][set_idx];
    r->ds_id          = ds_id;
    r->pl_id          = pl_id;
    r->bind_tex_epoch = p_vk_images_rebind_epoch(m->deps.tex);
    r->valid          = 1u;
    r->is_push        = is_push ? 1u : 0u;
    r->dyn_cnt        = (uint8_t)((dyn_cnt > 32u) ? 32u : dyn_cnt);
    if (r->dyn_cnt > 0u && dyn_offs) {
        bs_mem_copy(m->mem, r->dyn_offs, sizeof(r->dyn_offs), dyn_offs, (uint64_t)r->dyn_cnt * sizeof(uint32_t));
    }
}

static void desc_bind_cmd(p_vk_descriptors_t *m, const vk_cmd_bind_ds_host_t *c,
                          uint32_t cmd_size, int in_pre_scan) {
    if (!m || !c || !m->host_ds) return;
    uint32_t sid_tmp = 0u, set_cnt = 0u, dyn_total = 0u;
    const uint32_t *ds_ids = NULL, *dyn_offs = NULL;
    p_vk_descriptors_unpack_bind_ds(c, cmd_size, &sid_tmp, &ds_ids, &set_cnt, &dyn_offs, &dyn_total);
    uint32_t raw_bp = (c->flags >> 8) & 0xFu;
    uint32_t bp = (raw_bp < VK_DESC_BP_COUNT) ? raw_bp : VK_DESC_BP_GFX;
    uint32_t dyn_pos = 0u;
    for (uint32_t si = 0u; si < set_cnt; si++) {
        uint32_t did = ds_ids ? ds_ids[si] : 0u;
        if (did == 0u || did >= VK_MAX_HOST_DS) continue;
        vk_host_ds_t *ds = &m->host_ds[did];
        if (!ds->valid) continue;
        vk_desc_dsl_view_t dsl_v;
        const vk_desc_dsl_view_t *dsl = vk_desc_layout_get_dsl(m->layouts, ds->dsl_id, &dsl_v) ? &dsl_v : NULL;
        uint32_t need  = dsl ? dsl->dyn_buf_count : 0u;
        uint32_t avail = (dyn_offs && dyn_pos < dyn_total) ? (dyn_total - dyn_pos) : 0u;
        uint32_t take  = (set_cnt == 1u && need == 0u) ? avail : ((need <= avail) ? need : avail);
        const uint32_t *sub_dyn = (take > 0u && dyn_offs) ? (dyn_offs + dyn_pos) : NULL;
        uint32_t sidx = (uint32_t)c->set_idx + si;
        if (in_pre_scan || bp == VK_DESC_BP_RT) {
            ds_bind_impl(m, did, ds, dsl, c->pl_id, bp, sidx, 0, in_pre_scan, sub_dyn, take);
            if (!in_pre_scan) desc_record_bound_set(m, bp, sidx, did, c->pl_id, 0, sub_dyn, take);
            else m->active_bp = 0xFFu;
        } else if (sidx < 8u) {
            vk_bound_ds_rec_t *r = &m->cur_bound[bp][sidx];
            if (m->active_bp == (uint8_t)bp && (m->bp_dirty_mask[bp] & (uint8_t)(1u << sidx)) == 0u &&
                r->valid && !r->is_push && r->ds_id == did && r->pl_id == c->pl_id &&
                take == 0u && r->dyn_cnt == 0u && !ds->has_tex &&
                r->bind_ds_version == ds->version &&
                r->bind_epoch != 0ull && r->bind_epoch == m->bind_epoch) {
                dyn_pos += need;
                continue;
            }
            vk_host_ds_t *pds = &m->push_ds[bp][sidx];
            pds->valid = pds->bind_cnt = pds->iub_cnt = 0u;
            pds->has_tex = 0u;
            desc_record_bound_set(m, bp, sidx, did, c->pl_id, 0, sub_dyn, take);
            r->bind_ds_version = 0u;
            r->bind_epoch      = 0ull;
            if (ds_update_scalar_dyn_offsets(m, dsl, c->pl_id, bp, sidx, sub_dyn, take, 0)) m->bp_dyn_dirty[bp] = 1u;
            m->bp_dirty_mask[bp] |= (uint8_t)(1u << sidx);
        }
        dyn_pos += need;
    }
}

void p_vk_descriptors_bind(p_vk_descriptors_t *m, const vk_cmd_bind_ds_host_t *c, uint32_t cmd_size)         { desc_bind_cmd(m, c, cmd_size, 0); }
void p_vk_descriptors_bind_prescan(p_vk_descriptors_t *m, const vk_cmd_bind_ds_host_t *c, uint32_t cmd_size) { desc_bind_cmd(m, c, cmd_size, 1); }

void p_vk_descriptors_push_desc(p_vk_descriptors_t *m, const vk_cmd_push_desc_host_t *c, uint32_t cmd_size) {
    if (!m || !c || c->set_idx >= 8u) return;
    size_t ent_bytes = (size_t)c->write_count * sizeof(vk_ds_write_ent_t);
    if (sizeof(*c) + ent_bytes + c->iub_bytes > cmd_size) return;
    uint32_t bp = (c->bind_point < VK_DESC_BP_COUNT) ? c->bind_point : VK_DESC_BP_GFX;
    vk_desc_dsl_view_t dsl_v;
    const vk_desc_dsl_view_t *dsl = vk_desc_layout_pl_get_push_dsl(m->layouts, c->pl_id, c->set_idx, &dsl_v) ? &dsl_v : NULL;
    vk_host_ds_t *pds = &m->push_ds[bp][c->set_idx];
    if (!pds->valid) {
        pds->valid = pds->version = 1u;
        if (dsl && dsl->imms) {
            for (uint32_t ii = 0u; ii < dsl->imm_count; ii++) {
                vk_desc_bind_info_t *ib = bind_upsert(m->mem, pds, dsl->imms[ii].binding, dsl->imms[ii].array_elem);
                if (ib) {
                    ib->desc_type = dsl->imms[ii].desc_type;
                    ib->smp_slot  = dsl->imms[ii].smp_slot; ib->smp_gen = dsl->imms[ii].smp_gen;
                    if (ib->desc_type == VK_DT_SAMPLER) { ib->slot = ib->smp_slot; ib->gen = ib->smp_gen; }
                }
            }
        }
    }
    const vk_ds_write_ent_t *ents = (const vk_ds_write_ent_t *)(c + 1);
    const uint8_t *iub_src        = (const uint8_t *)(ents + c->write_count);
    for (uint32_t i = 0u; i < c->write_count; i++) (void)apply_write_entry(m, pds, dsl, &ents[i], iub_src, c->iub_bytes, 0);
    if (++pds->version == 0u) pds->version = 1u;
    desc_record_bound_set(m, bp, c->set_idx, 0u, c->pl_id, 1, NULL, 0u);
    if (bp == VK_DESC_BP_RT) ds_bind_impl(m, 0u, pds, dsl, c->pl_id, bp, c->set_idx, 1, 0, NULL, 0u);
    else m->bp_dirty_mask[bp] |= (uint8_t)(1u << c->set_idx);
}

static int desc_replay_bp_sets(p_vk_descriptors_t *m, uint32_t bp, uint8_t replay_mask, int ep_chg, uint32_t cur_ep) {
    uint32_t mask = ep_chg ? 0xFFu : (uint32_t)replay_mask;
    while (mask != 0u) {
        uint32_t s = (uint32_t)__builtin_ctz(mask);
        mask &= (mask - 1u);
        vk_bound_ds_rec_t *r = &m->cur_bound[bp][s];
        if (!r->valid) continue;
        vk_host_ds_t *ds = r->is_push ? &m->push_ds[bp][s]
                         : ((r->ds_id > 0u && r->ds_id < VK_MAX_HOST_DS) ? &m->host_ds[r->ds_id] : NULL);
        if (!ds || !ds->valid) continue;
        int need = ((replay_mask & (uint8_t)(1u << s)) != 0u) ? 1 : 0;
        if (!need && ep_chg && r->bind_tex_epoch != cur_ep) {
            r->bind_tex_epoch = cur_ep;
            need = ds->has_tex ? 1 : 0;
        }
        if (!need) continue;
        r->bind_tex_epoch  = cur_ep;
        r->bind_ds_version = ds->version;
        r->bind_epoch      = m->bind_epoch;
        vk_desc_dsl_view_t dsl_v;
        const vk_desc_dsl_view_t *dsl = r->is_push
            ? (vk_desc_layout_pl_get_push_dsl(m->layouts, r->pl_id, s, &dsl_v) ? &dsl_v : NULL)
            : (vk_desc_layout_get_dsl(m->layouts, ds->dsl_id, &dsl_v) ? &dsl_v : NULL);
        ds_bind_impl(m, r->is_push ? 0u : r->ds_id, ds, dsl, r->pl_id, bp, s, r->is_push ? 1 : 0, 0, r->dyn_cnt ? r->dyn_offs : NULL, r->dyn_cnt);
    }
    return 1;
}

int p_vk_descriptors_activate_bp(p_vk_descriptors_t *m, uint32_t bp) {
    if (!m || bp >= VK_DESC_BP_RT) return 0;
    uint32_t cur_ep  = m->deps.tex ? p_vk_images_rebind_epoch(m->deps.tex) : 0u;
    int      switched = (m->active_bp != (uint8_t)bp) ? 1 : 0;
    uint8_t  dirty   = m->bp_dirty_mask[bp];
    int      ep_chg  = (cur_ep != m->synced_tex_epoch[bp]) ? 1 : 0;
    if (__builtin_expect(!switched && dirty == 0u && !m->bp_dyn_dirty[bp] && !ep_chg, 1)) return 0;
    uint8_t prev_bp = m->active_bp;
    m->active_bp    = (uint8_t)bp;
    if (switched) {
        if (prev_bp < VK_DESC_BP_RT) {
            m->ovf_dirty_mask[0] = m->ovf_dirty_mask[1] = 0ull;
            m->ovf_any_bound     = 0u;
            m->ovf_hi_water      = 0u;
            p_vk_descriptors_invalidate_ovf_bound(m);
        }
        if (bp == VK_DESC_BP_COMP) m->comp_vol_bound_cnt = 0u;
    }
    (void)desc_replay_bp_sets(m, bp, switched ? 0xFFu : dirty, ep_chg, cur_ep);
    if ((switched || m->bp_dyn_dirty[bp]) && m->dyn_offsets_len[bp] > 0u) {
        desc_emit_inline(m, VK_MTL_DYN_OFF_BUF_IDX, 3u, m->dyn_offsets[bp], m->dyn_offsets_len[bp] * 4u);
    }
    m->bp_dirty_mask[bp] = m->bp_dyn_dirty[bp] = 0u;
    m->synced_tex_epoch[bp] = cur_ep;
    if (p_vk_descriptors_ovf_needs_flush(m)) p_vk_descriptors_flush_ovf(m);
    return switched;
}

void p_vk_descriptors_invalidate_active_bp(p_vk_descriptors_t *m) { if (m) { m->active_bp = 0xFFu; m->bind_epoch++; } }

void p_vk_descriptors_sync_rt_tex_epoch(p_vk_descriptors_t *m) {
    if (!m || !m->deps.tex) return;
    uint32_t cur_ep = p_vk_images_rebind_epoch(m->deps.tex);
    if (__builtin_expect(cur_ep == m->synced_tex_epoch[VK_DESC_BP_RT], 1)) return;
    m->synced_tex_epoch[VK_DESC_BP_RT] = cur_ep;
    (void)desc_replay_bp_sets(m, VK_DESC_BP_RT, 0u, 1, cur_ep);
}
int  p_vk_descriptors_is_bda_booted(const p_vk_descriptors_t *m)      { return (m && m->bda_booted) ? 1 : 0; }
int  p_vk_descriptors_is_bindless_booted(const p_vk_descriptors_t *m) { return (m && p_vk_bindless_is_booted(m->bindless)) ? 1 : 0; }
uint64_t p_vk_descriptors_heap_gpu_addr(const p_vk_descriptors_t *m) { return (m && m->tongs) ? m->tongs_vt.heap_gpu_addr(m->tongs) : 0ull; }
static uint64_t desc_atomic_buf_gpu(const p_vk_descriptors_t *m, const bs_buf_id *slot) {
    if (!m || !m->tongs || !slot) return 0ull;
    bs_buf_id b = { __atomic_load_n(&slot->raw, __ATOMIC_ACQUIRE) };
    uint64_t addr = 0ull;
    return (BS_BUF_ID_IS_VALID(b) && m->tongs_vt.buf_gpu_addr(m->tongs, b, &addr) == BS_TONGS_OK) ? addr : 0ull;
}
uint64_t p_vk_descriptors_bda_gpu_addr(const p_vk_descriptors_t *m)      { return desc_atomic_buf_gpu(m, m ? &m->bda_buf : NULL); }
uint64_t p_vk_descriptors_bindless_gpu_addr(const p_vk_descriptors_t *m) { return m ? p_vk_bindless_gpu_addr(m->bindless, m->rt_bindless_ds, 0u) : 0ull; }
int p_vk_descriptors_bind_bda_table(const p_vk_descriptors_t *m, struct bs_core_cmd_enc *enc, uint32_t binding_index) {
    if (!m || !m->tongs || !enc) return 0;
    bs_buf_id b = { __atomic_load_n(&m->bda_buf.raw, __ATOMIC_ACQUIRE) };
    return (BS_BUF_ID_IS_VALID(b) && m->tongs_vt.table_bind(m->tongs, enc, binding_index, b, 0u) == BS_TONGS_OK) ? 1 : 0;
}

void p_vk_descriptors_get_bp_argbufs(const p_vk_descriptors_t *m, uint32_t bp, uint8_t out_valid[8], uint32_t out_off[8]) {
    if (!m || bp >= VK_DESC_BP_COUNT) { if (out_valid) bs_mem_zero(NULL, out_valid, 8u); return; }
    if (out_valid) bs_mem_copy(m->mem, out_valid, 8u, m->cur_ds_ab_valid[bp], 8u);
    if (out_off)   bs_mem_copy(m->mem, out_off, 32u, m->cur_ds_ab_off[bp], 32u);
}

uint32_t p_vk_descriptors_get_bp_dyn_offsets(const p_vk_descriptors_t *m, uint32_t bp, uint32_t out_offs[32]) {
    if (!m || bp >= VK_DESC_BP_COUNT) return 0u;
    uint32_t len = (m->dyn_offsets_len[bp] <= 32u) ? m->dyn_offsets_len[bp] : 32u;
    if (out_offs && len > 0u) bs_mem_copy(m->mem, out_offs, 32u * 4u, m->dyn_offsets[bp], (uint64_t)len * 4u);
    return len;
}

/* ---------------- Pass DS Cache, Prescan Helpers & Volumetrics ---------------- */

void p_vk_descriptors_pass_cache_begin(p_vk_descriptors_t *m) { if (m) { m->bind_epoch++; if (m->stream) m->tongs_vt.stream_pass_cache_begin(m->stream); } }
void p_vk_descriptors_pass_cache_end(p_vk_descriptors_t *m)   { if (m) { m->bind_epoch++; if (m->stream) m->tongs_vt.stream_pass_cache_end(m->stream); } }

void p_vk_descriptors_rebind_cached_argbufs(const p_vk_descriptors_t *m, uint32_t set_mask) {
    if (!m) return;
    bs_buf_id hbuf = desc_heap_buf(m);
    for (uint32_t si = 0u; si < 8u; si++) {
        if ((set_mask & (1u << si)) && m->cur_ds_ab_valid[VK_DESC_BP_GFX][si]) {
            desc_bind_tongs_buf(m, desc_enc(m), VK_MTL_ARGBUF_SET_BASE + si,
                                hbuf, m->cur_ds_ab_off[VK_DESC_BP_GFX][si]);
        }
    }
}

uint32_t p_vk_descriptors_save_dyn_offsets(const p_vk_descriptors_t *m, uint32_t out_offs[32]) { return p_vk_descriptors_get_bp_dyn_offsets(m, VK_DESC_BP_GFX, out_offs); }
void p_vk_descriptors_restore_dyn_offsets(p_vk_descriptors_t *m, const uint32_t offs[32], uint32_t len, int emit_now) {
    if (!m) return;
    if (len > 32u) len = 32u;
    m->dyn_offsets_len[VK_DESC_BP_GFX] = len;
    if (len > 0u && offs) {
        bs_mem_copy(m->mem, m->dyn_offsets[VK_DESC_BP_GFX], sizeof(m->dyn_offsets[VK_DESC_BP_GFX]), offs, (uint64_t)len * 4u);
        if (emit_now && m->active_bp == VK_DESC_BP_GFX) desc_emit_inline(m, VK_MTL_DYN_OFF_BUF_IDX, 3u, m->dyn_offsets[VK_DESC_BP_GFX], len * 4u);
        else m->bp_dyn_dirty[VK_DESC_BP_GFX] = 1u;
    }
}
int  p_vk_descriptors_has_bound_volumes(const p_vk_descriptors_t *m) { return (m && m->comp_vol_bound_cnt != 0u) ? 1 : 0; }
void p_vk_descriptors_vol_sync_for_compute(p_vk_descriptors_t *m)    { if (m && m->deps.vol && m->deps.vol_vt) m->deps.vol_vt->sync_for_compute(m->deps.vol, desc_enc(m), m->comp_vol_bound_cnt != 0u); }
void p_vk_descriptors_vol_mark_written(p_vk_descriptors_t *m) {
    if (!m || !m->deps.vol || !m->deps.vol_vt || m->comp_vol_bound_cnt == 0u) return;
    for (uint32_t vi = 0u; vi < m->comp_vol_bound_cnt; vi++) {
        uint64_t stag = ((uint64_t)m->comp_vol_bound[vi].shadow_slot << 32) | (uint64_t)m->comp_vol_bound[vi].shadow_gen;
        m->deps.vol_vt->mark_shadow_written(m->deps.vol, stag, m->comp_vol_bound[vi].base_mip, m->comp_vol_bound[vi].mip_count);
    }
}

/* ---------------- Read-Only Descriptor Inspection ---------------- */

int p_vk_descriptors_ds_is_valid(const p_vk_descriptors_t *m, uint32_t ds_id)    { return desc_valid_ds(m, ds_id) ? 1 : 0; }
int p_vk_descriptors_ds_is_bindless(const p_vk_descriptors_t *m, uint32_t ds_id) {
    if (!m || !vk_desc_layout_has_any_bindless(m->layouts)) return 0;
    const vk_host_ds_t *ds = desc_valid_ds(m, ds_id);
    return ds ? (vk_desc_layout_dsl_is_bindless(m->layouts, ds->dsl_id) ||
                 vk_desc_layout_dsl_has_ind_table(m->layouts, ds->dsl_id)) : 0;
}
int p_vk_descriptors_ds_is_argbuf(const p_vk_descriptors_t *m, uint32_t ds_id)   { const vk_host_ds_t *ds = desc_valid_ds(m, ds_id); return ds ? vk_desc_layout_dsl_is_argbuf(m->layouts, ds->dsl_id) : 0; }
int p_vk_descriptors_ds_has_dyn_bufs(const p_vk_descriptors_t *m, uint32_t ds_id) {
    const vk_host_ds_t *ds = desc_valid_ds(m, ds_id);
    vk_desc_dsl_view_t dsl;
    return (ds && vk_desc_layout_get_dsl(m->layouts, ds->dsl_id, &dsl) && dsl.dyn_buf_count > 0u) ? 1 : 0;
}
int p_vk_descriptors_ds_uses_tex(const p_vk_descriptors_t *m, uint32_t ds_id, uint32_t log_slot) {
    if (!m || !m->host_ds || ds_id == 0u || log_slot == 0u) return 0;
    if (ds_id == 0xFFFFFFFFu) return 1;
    const vk_host_ds_t *hds = desc_valid_ds(m, ds_id);
    if (!hds) return 0;
    if (vk_desc_layout_has_any_bindless(m->layouts) &&
        (vk_desc_layout_dsl_is_bindless(m->layouts, hds->dsl_id) ||
         vk_desc_layout_dsl_has_ind_table(m->layouts, hds->dsl_id))) return 1;
    if (!hds->has_tex) return 0;
    for (uint32_t i = 0u; i < hds->bind_cnt; i++) {
        if (vk_dt_is_texture(hds->binds[i].desc_type) && p_vk_images_same_image(m->deps.tex, hds->binds[i].slot, log_slot)) return 1;
    }
    return 0;
}
int p_vk_descriptors_ds_find_tex(const p_vk_descriptors_t *m, uint32_t ds_id, uint32_t binding, uint32_t *out_slot, uint32_t *out_gen) {
    const vk_host_ds_t *ds = desc_valid_ds(m, ds_id);
    if (!ds) return 0;
    for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
        if (ds->binds[bi].binding == binding && vk_dt_is_sampled_image(ds->binds[bi].desc_type)) {
            if (out_slot) *out_slot = ds->binds[bi].slot;
            if (out_gen)  *out_gen  = ds->binds[bi].gen;
            return 1;
        }
    }
    return 0;
}
int p_vk_descriptors_ds_find_ubo(const p_vk_descriptors_t *m, uint32_t ds_id, uint32_t binding,
                            uint32_t *out_vbuf, uint32_t *out_buf_offset, int *out_is_dynamic) {
    const vk_host_ds_t *ds = desc_valid_ds(m, ds_id);
    if (!ds) return 0;
    for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
        uint32_t dt = ds->binds[bi].desc_type;
        if (ds->binds[bi].binding == binding && (dt == VK_DT_UNIFORM_BUFFER || dt == VK_DT_UNIFORM_BUFFER_DYNAMIC)) {
            if (out_vbuf) *out_vbuf = ds->binds[bi].slot;
            if (out_buf_offset) *out_buf_offset = ds->binds[bi].buf_offset;
            if (out_is_dynamic) *out_is_dynamic = (dt == VK_DT_UNIFORM_BUFFER_DYNAMIC) ? 1 : 0;
            return 1;
        }
    }
    return 0;
}
int p_vk_descriptors_resolve_ubo(const p_vk_descriptors_t *m, const uint32_t *ds_ids, uint32_t ds_cnt,
                            uint32_t set_idx, uint32_t binding, const uint32_t *dyn_offs, uint32_t dyn_cnt,
                            uint32_t *out_vbuf, uint64_t *out_byte_off) {
    if (!m || !m->host_ds || !ds_ids || set_idx >= ds_cnt) return 0;
    uint32_t vbuf = 0u, boff = 0u, dyn_add = 0u;
    int is_dyn = 0;
    if (!p_vk_descriptors_ds_find_ubo(m, ds_ids[set_idx], binding, &vbuf, &boff, &is_dyn) || vbuf == 0u) return 0;
    if (is_dyn) {
        uint32_t dyn_idx = 0u;
        for (uint32_t si = 0u; si <= set_idx; si++) {
            const vk_host_ds_t *ds = desc_valid_ds(m, ds_ids[si]);
            if (!ds) continue;
            for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
                if (si == set_idx && ds->binds[bi].binding >= binding) continue;
                if (vk_dt_is_dynamic_buf(ds->binds[bi].desc_type)) dyn_idx++;
            }
        }
        if (dyn_idx >= dyn_cnt || !dyn_offs) return 0;
        dyn_add = dyn_offs[dyn_idx];
    }
    if (out_vbuf) *out_vbuf = vbuf;
    if (out_byte_off) *out_byte_off = (uint64_t)boff + (uint64_t)dyn_add;
    return 1;
}
int p_vk_descriptors_ds_for_each_binding(const p_vk_descriptors_t *m, uint32_t ds_id, vk_desc_bind_iter_fn cb, void *user_ctx) {
    const vk_host_ds_t *ds = desc_valid_ds(m, ds_id);
    if (ds && cb) {
        for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
            int rc = cb(&ds->binds[bi], user_ctx);
            if (rc != 0) return rc;
        }
    }
    return 0;
}
int p_vk_descriptors_ds_for_each_tex_binding(const p_vk_descriptors_t *m, uint32_t ds_id, vk_desc_bind_iter_fn cb, void *user_ctx) {
    const vk_host_ds_t *ds = desc_valid_ds(m, ds_id);
    if (!ds || !ds->has_tex || !cb) return 0;
    for (uint32_t bi = 0u; bi < ds->bind_cnt; bi++) {
        if (!vk_dt_is_texture(ds->binds[bi].desc_type)) continue;
        int rc = cb(&ds->binds[bi], user_ctx);
        if (rc != 0) return rc;
    }
    return 0;
}
int p_vk_descriptors_for_each_bindless(const p_vk_descriptors_t *m, vk_desc_bindless_iter_fn cb, void *user_ctx) {
    return (m && m->bindless && cb) ? p_vk_bindless_for_each(m->bindless, cb, user_ctx) : 0;
}

int p_vk_descriptors_boot_bindless_gpu(p_vk_descriptors_t *m) {
    return m ? p_vk_bindless_boot_gpu(m->bindless) : 0;
}
int p_vk_descriptors_boot_bda_gpu(p_vk_descriptors_t *m) {
    if (!m || !m->tongs) return 0;
    if (__atomic_load_n(&m->bda_gpu_ready, __ATOMIC_ACQUIRE)) return BS_TONGS_OK;
    bs_lock_lock(&m->bda_boot_lock);
    if (__atomic_load_n(&m->bda_gpu_ready, __ATOMIC_ACQUIRE)) { bs_lock_unlock(&m->bda_boot_lock); return BS_TONGS_OK; }
    bs_buf_id bid = { 0ull };
    int rc = m->tongs_vt.table_create(m->tongs, VK_INT_BDA_TBL_BYTES / 8u, BS_TONGS_TABLE_FLAG_GUARD_FILL, &bid);
    if (rc == BS_TONGS_OK) {
        __atomic_store_n(&m->bda_buf.raw, bid.raw, __ATOMIC_RELEASE);
        __atomic_store_n(&m->bda_gpu_ready, 1u, __ATOMIC_RELEASE);
    }
    bs_lock_unlock(&m->bda_boot_lock);
    return rc;
}
int p_vk_descriptors_boot_heap_gpu(p_vk_descriptors_t *m) {
    if (!m || !m->tongs) return 0;
    int rc = m->tongs_vt.init_gpu(m->tongs);
    if (rc == BS_TONGS_OK) __atomic_store_n(&m->desc_heap_gpu_ready, 1u, __ATOMIC_RELEASE);
    return rc;
}
int p_vk_descriptors_write_batch(const p_vk_descriptors_t *m, bs_buf_id dst_buf,
                            const bs_tongs_entry_t *ents, uint32_t count) {
    return (m && m->tongs && ents && count > 0u) ? m->tongs_vt.write_batch(m->tongs, dst_buf, ents, count) : -1;
}
