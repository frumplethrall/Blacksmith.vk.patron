/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_sync.c
 * Layer-0 opaque deep module owning Vulkan QueryPools, Events, Timeline Semaphores,
 * Fences, CommandPools, and Forge-side recorded CommandBuffer storage.
 *
 * Pure C11, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO mutable globals.
 */
#include "p_vk_kit_sync.h"
#include "bs_forge_runtime_contract.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_nibbler.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"

#include <stdlib.h>
#include <string.h>

#define VK_SYNC_MAX_QPOOL   VK_MAX_HOST_QPOOL
_Static_assert(VK_MEM_MAX_SLABS == P_VK_SLOT_MEM_SLAB_MAX + 1u &&
               VK_MEM_MAX_VBUFS == P_VK_SLOT_MEM_VBUF_MAX + 1u,
               "p_vk_kit_buffer slab/vbuf cap drift vs p_vk_internal.h");
#define VK_SYNC_MAX_EVENT   VK_MAX_HOST_EVENT
#define VK_SYNC_INIT_FENCE  16384u
#define VK_SYNC_MAX_FENCE   262144u
#define VK_SYNC_INIT_CPOOL  4096u
#define VK_SYNC_MAX_CPOOL   262144u
#define VK_SYNC_INIT_CBUF   32768u
#define VK_SYNC_MAX_CBUF    262144u
#define VK_SYNC_INIT_SEM    256u
#define VK_SYNC_MAX_SEM     4096u

enum vk_qpool_hw_kind {
    VK_QPOOL_HW_NONE       = 0u,
    VK_QPOOL_HW_OCC_VIS    = 1u,
    VK_QPOOL_HW_RT_COMPACT = 2u,
    VK_QPOOL_HW_XFB_STREAM = 3u,
    VK_QPOOL_HW_PSTAT_VIS  = 4u
};

typedef struct vk_host_qpool {
    uint8_t   valid;
    uint8_t   hw_kind;
    uint8_t   vals_per_query;
    uint8_t   frag_val_idx;
    uint32_t  query_type;
    uint32_t  stats_mask;
    uint32_t  count;
    uint32_t  vis_base;
    uint32_t  vis_count;
    bs_buf_id *vis_bufs;
    uint32_t  vis_chunk_cnt;
    uint32_t  vis_chunk_slots;
    uint64_t *values;
    uint8_t  *had_fs_draw;
    uint8_t  *avail;
    uint8_t  *recorded_avail;
    uint8_t  *hw_pending;
    uint64_t *submit_frame;
    uint64_t *last_gpu_frame;
} vk_host_qpool_t;

typedef struct vk_host_cmdbuf {
    uint8_t  *data;
    uint32_t  size;
    uint32_t  cap;
    uint32_t  pool_id;
    uint8_t   in_use;
} vk_host_cmdbuf_t;

struct p_vk_kit_sync {
    p_vk_kit_sync_deps_t deps;
    bs_mem_t              *mem;

    vk_host_qpool_t  *qpools;
    vk_id_pool_t     *qpool_pool;
    uint8_t          *events;
    vk_id_pool_t     *event_pool;

    uint8_t          *fence_used;
    uint8_t          *fence_sig;
    uint64_t         *fence_tfn;
    vk_id_pool_t     *fence_pool;
    uint32_t          fence_cap;

    uint8_t          *cmdpool_used;
    vk_id_pool_t     *cmdpool_pool;
    uint32_t          cmdpool_cap;

    vk_host_cmdbuf_t *cmdbufs;
    vk_id_pool_t     *cmdbuf_pool;
    uint32_t          cmdbuf_cap;

    uint32_t          active_occ_qp;
    uint32_t          active_occ_idx;
    uint64_t          active_occ_draws;
    uint32_t          occ_chunk_slots;
    bs_buf_id         open_pass_vis_buf;
    bs_buf_id         pending_vis_buf;
    uint8_t           occ_vis_switch_pending;
    uint8_t           rt_hw_buf_ready;
    uint8_t           xfb_hw_buf_ready;
    uint8_t           occ_hw_active_draw;
    uint8_t           occ_hw_suspended;
    uint8_t           active_occ_uses_hw;
    uint32_t          rt_vis_next;
    uint32_t          xfb_vis_next;
    uint32_t          active_xfb_qp[VK_XFB_MAX_STREAMS];
    uint32_t          active_xfb_idx[VK_XFB_MAX_STREAMS];
    uint32_t          active_pstat_qp;
    uint32_t          active_pstat_idx;
    uint64_t          active_pstat_vals[11];
    uint8_t           active_pstat_uses_hw;
    uint8_t           active_pstat_had_fs;
    uint8_t           pstat_hw_active_draw;
    uint8_t           pstat_hw_suspended;
    uint64_t          last_query_ts_ns;
    uint64_t          hw_max_gpu_frame[5];

    bs_event_id      *sem_events;
    uint32_t         *sem_gens;
    uint32_t          sem_cap;
};

static uint32_t sq_hw_buf_slot(const vk_host_qpool_t *qp) {
    if (!qp) return 0u;
    if (qp->hw_kind == VK_QPOOL_HW_RT_COMPACT) return VK_INT_RT_COMPACT_BUF;
    if (qp->hw_kind == VK_QPOOL_HW_XFB_STREAM) return VK_INT_XFB_QUERY_BUF;
    return 0u;
}

static int sq_hw_buf_ready(const p_vk_kit_sync_t *sq, const vk_host_qpool_t *qp) {
    if (!sq || !qp || qp->hw_kind == VK_QPOOL_HW_NONE) return 0;
    if (qp->hw_kind == VK_QPOOL_HW_RT_COMPACT) return (int)sq->rt_hw_buf_ready;
    if (qp->hw_kind == VK_QPOOL_HW_XFB_STREAM) return (int)sq->xfb_hw_buf_ready;
    return (qp->vis_bufs && qp->vis_chunk_cnt > 0u) ? 1 : 0;
}

static int sq_qpool_hw_buf_at(const p_vk_kit_sync_t *sq, const vk_host_qpool_t *qp,
                              uint32_t q_idx, bs_buf_id *out_buf,
                              uint32_t *out_slot_off, uint32_t *out_chunk_rem) {
    if (!sq || !qp || !sq->deps.mm || q_idx >= qp->vis_count) return 0;
    if (qp->hw_kind == VK_QPOOL_HW_OCC_VIS || qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS) {
        if (!qp->vis_bufs || qp->vis_chunk_slots == 0u) return 0;
        uint32_t ci = q_idx / qp->vis_chunk_slots;
        uint32_t lo = q_idx % qp->vis_chunk_slots;
        if (ci >= qp->vis_chunk_cnt || !BS_BUF_ID_IS_VALID(qp->vis_bufs[ci])) return 0;
        if (out_buf)      *out_buf      = qp->vis_bufs[ci];
        if (out_slot_off) *out_slot_off = lo;
        if (out_chunk_rem) {
            uint32_t crem = qp->vis_chunk_slots - lo;
            uint32_t prem = qp->vis_count - q_idx;
            *out_chunk_rem = (crem < prem) ? crem : prem;
        }
        return 1;
    }
    if (!sq_hw_buf_ready(sq, qp)) return 0;
    bs_buf_id bid = p_vk_kit_buffer_buf_resolve_internal(sq->deps.mm, sq_hw_buf_slot(qp), 1u);
    if (!BS_BUF_ID_IS_VALID(bid)) return 0;
    if (out_buf)       *out_buf       = bid;
    if (out_slot_off)  *out_slot_off  = qp->vis_base + q_idx;
    if (out_chunk_rem) *out_chunk_rem = qp->vis_count - q_idx;
    return 1;
}

static uint32_t sq_hw_vals_per_query(const vk_host_qpool_t *qp) {
    return (qp && qp->hw_kind == VK_QPOOL_HW_XFB_STREAM) ? 2u : 1u;
}

static uint32_t sq_hw_rw_stages(uint8_t hw_kind) {
    if (hw_kind == VK_QPOOL_HW_RT_COMPACT) {
        return BS_CORE_STAGE_ACCEL_STRUCT_BIT | BS_CORE_STAGE_BLIT_BIT;
    }
    if (hw_kind == VK_QPOOL_HW_XFB_STREAM) {
        return BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_MESH_BIT |
               BS_CORE_STAGE_OBJECT_BIT | BS_CORE_STAGE_BLIT_BIT;
    }
    return BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_BLIT_BIT;
}

static uint64_t sq_poll_done_serial(const p_vk_kit_sync_t *sq) {
    if (!sq || !sq->deps.sync_svc || !sq->deps.sync_svc->vt) return 0ull;
    if (sq->deps.sync_svc->vt->poll_done) {
        return sq->deps.sync_svc->vt->poll_done(sq->deps.sync_svc->sync);
    }
    return sq->deps.sync_svc->vt->done_serial
               ? sq->deps.sync_svc->vt->done_serial(sq->deps.sync_svc->sync) : 0ull;
}

static void sq_note_hw_gpu_frame(p_vk_kit_sync_t *sq, vk_host_qpool_t *qp,
                                 uint32_t first, uint32_t count, uint64_t tfn) {
    if (!sq || !qp || qp->hw_kind == VK_QPOOL_HW_NONE || qp->hw_kind >= 5u || tfn == 0ull) return;
    if (tfn > sq->hw_max_gpu_frame[qp->hw_kind]) sq->hw_max_gpu_frame[qp->hw_kind] = tfn;
    if (!qp->last_gpu_frame) return;
    for (uint32_t k = 0u; k < count && (first + k) < qp->count; k++) {
        uint32_t q = first + k;
        if (tfn > qp->last_gpu_frame[q]) qp->last_gpu_frame[q] = tfn;
    }
}

static void sq_ensure_hw_buf(p_vk_kit_sync_t *sq, uint32_t slot, uint64_t bytes, uint8_t *ready_flag) {
    if (!sq || !ready_flag || *ready_flag || !sq->deps.mm) return;
    bs_buf_id bid = p_vk_kit_buffer_buf_create_internal(sq->deps.mm, slot, 1u, bytes, NULL, 0u, 0ull);
    if (BS_BUF_ID_IS_VALID(bid)) {
        void *p = p_vk_kit_buffer_buf_cpu_ptr(sq->deps.mm, bid, NULL);
        if (p) (void)bs_mem_zero(sq->mem, p, bytes);
        *ready_flag = 1u;
    }
}

static void sq_rt_ensure_hw_buf(p_vk_kit_sync_t *sq) {
    if (!sq || !sq->deps.frame || !sq->deps.frame->enc_rt_write_compacted_size) return;
    sq_ensure_hw_buf(sq, VK_INT_RT_COMPACT_BUF, VK_INT_RT_COMPACT_BYTES, &sq->rt_hw_buf_ready);
}

static void sq_xfb_ensure_hw_buf(p_vk_kit_sync_t *sq) {
    if (!sq) return;
    sq_ensure_hw_buf(sq, VK_INT_XFB_QUERY_BUF, VK_INT_XFB_QUERY_BYTES, &sq->xfb_hw_buf_ready);
}

static uint8_t sq_pstat_frag_slot(uint32_t mask) {
    if ((mask & 0x80u) == 0u) return 0xFFu;
    return (uint8_t)__builtin_popcount(mask & 0x7Fu);
}

static int sq_sync_hw_qpool(p_vk_kit_sync_t *sq, vk_host_qpool_t *qp,
                            uint32_t first, uint32_t count,
                            uint64_t host_frame_n, int wait_gpu) {
    if (!sq || !qp || !sq_hw_buf_ready(sq, qp) || !qp->hw_pending || !sq->deps.mm) return 0;
    int any_pend = 0;
    uint64_t max_req_frame = 0ull;
    for (uint32_t i = 0u; i < count && (first + i) < qp->count; i++) {
        uint32_t q = first + i;
        if (qp->hw_pending[q]) {
            any_pend = 1;
            if (qp->submit_frame && qp->submit_frame[q] > max_req_frame) {
                max_req_frame = qp->submit_frame[q];
            }
        }
    }
    if (!any_pend) return 0;
    int flushed = 0;
    if (max_req_frame > host_frame_n && sq->deps.flush_frame) {
        host_frame_n = sq->deps.flush_frame(sq->deps.cb_ctx);
        flushed = 1;
    }
    uint64_t done_n = sq_poll_done_serial(sq);
    if (sq->deps.sync_svc && wait_gpu && max_req_frame > 0ull && max_req_frame <= host_frame_n && done_n < max_req_frame) {
        done_n = bs_forge_sync_wait_frame_done(sq->deps.sync_svc->sync, sq->deps.sync_svc->vt,
                                               max_req_frame, 200u);
    }
    uint32_t hw_vc = sq_hw_vals_per_query(qp);
    uint32_t vpq   = qp->vals_per_query ? (uint32_t)qp->vals_per_query : 1u;
    uint32_t n     = (first < qp->vis_count)
                         ? ((first + count <= qp->vis_count) ? count : (qp->vis_count - first)) : 0u;
    for (uint32_t done = 0u; done < n; ) {
        bs_buf_id bid = { 0ull };
        uint32_t soff = 0u, crem = 0u;
        if (!sq_qpool_hw_buf_at(sq, qp, first + done, &bid, &soff, &crem) || crem == 0u) break;
        uint32_t step = (n - done < crem) ? (n - done) : crem;
        const uint64_t *vis = (const uint64_t *)p_vk_kit_buffer_buf_cpu_ptr(sq->deps.mm, bid, NULL);
        if (vis) {
            for (uint32_t j = 0u; j < step; j++) {
                uint32_t q = first + done + j;
                if (!qp->hw_pending[q]) continue;
                uint64_t qf = qp->submit_frame ? qp->submit_frame[q] : 0ull;
                if (qf != 0ull && done_n < qf) continue;
                uint32_t sidx = (soff + j) * hw_vc;
                size_t   qoff = (size_t)q * (size_t)vpq;
                if (qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS) {
                    if (qp->frag_val_idx < vpq) {
                        uint64_t fv = (qp->had_fs_draw && qp->had_fs_draw[q]) ? vis[sidx] : 0ull;
                        qp->values[qoff + qp->frag_val_idx] = fv;
                    }
                } else {
                    qp->values[qoff] = vis[sidx];
                    if (hw_vc == 2u && vpq >= 2u) qp->values[qoff + 1u] = vis[sidx + 1u];
                }
                qp->hw_pending[q] = 0u;
                qp->avail[q]      = 1u;
            }
        }
        done += step;
    }
    return flushed;
}

static void sq_store_qval(uint8_t *out, uint64_t data_size, uint64_t off,
                          uint64_t val, int is64, uint64_t *max_wr) {
    if (is64) {
        if (off + 8ull <= data_size) {
            (void)bs_mem_copy(NULL, out + off, data_size - off, &val, 8u);
            if (off + 8ull > *max_wr) *max_wr = off + 8ull;
        }
    } else {
        uint32_t v32 = (uint32_t)val;
        if (off + 4ull <= data_size) {
            (void)bs_mem_copy(NULL, out + off, data_size - off, &v32, 4u);
            if (off + 4ull > *max_wr) *max_wr = off + 4ull;
        }
    }
}

static uint32_t sq_pack_query_results(const vk_host_qpool_t *qp, uint32_t first, uint32_t count,
                                      uint32_t flags, uint64_t stride,
                                      uint8_t *out, uint64_t data_size, int *out_all_ready) {
    int is64   = (flags & 1u) != 0u; /* VK_QUERY_RESULT_64_BIT */
    int with_a = (flags & 4u) != 0u; /* VK_QUERY_RESULT_WITH_AVAILABILITY_BIT */
    int part   = (flags & 8u) != 0u; /* VK_QUERY_RESULT_PARTIAL_BIT */
    uint64_t elem_sz = is64 ? 8ull : 4ull;
    uint64_t vcnt    = (qp && qp->valid && qp->vals_per_query > 0u) ? (uint64_t)qp->vals_per_query : 1ull;
    uint64_t step    = stride ? stride : (elem_sz * (vcnt + (with_a ? 1ull : 0ull)));
    int all_ready    = 1;
    uint64_t max_wr  = 0ull;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t idx  = first + i;
        uint8_t  av   = (qp && qp->valid && qp->avail && idx < qp->count) ? qp->avail[idx] : 0u;
        if (!av) all_ready = 0;
        uint64_t off = (uint64_t)i * step;
        if (av || part) {
            size_t base = (size_t)idx * (size_t)vcnt;
            for (uint64_t k = 0ull; k < vcnt; k++) {
                uint64_t val = (qp && qp->valid && qp->values && idx < qp->count && av) ? qp->values[base + k] : 0ull;
                sq_store_qval(out, data_size, off + k * elem_sz, val, is64, &max_wr);
            }
        }
        if (with_a) {
            sq_store_qval(out, data_size, off + vcnt * elem_sz, av ? 1ull : 0ull, is64, &max_wr);
        }
    }
    if (out_all_ready) *out_all_ready = all_ready;
    return (uint32_t)max_wr;
}

static vk_host_qpool_t *sq_get_qpool(p_vk_kit_sync_t *sq, uint32_t qp_id) {
    if (!sq || !sq->qpools || qp_id == 0u || qp_id >= VK_SYNC_MAX_QPOOL) return NULL;
    return sq->qpools[qp_id].valid ? &sq->qpools[qp_id] : NULL;
}

p_vk_kit_sync_t *p_vk_kit_sync_create(const p_vk_kit_sync_deps_t *deps) {
    bs_mem_t *mem = NULL;
    p_vk_kit_sync_t *sq = (p_vk_kit_sync_t *)bs_mem_host_calloc(mem, 1u, sizeof(*sq));
    if (!sq) return NULL;
    if (deps) sq->deps = *deps;
    sq->mem = mem;
    uint32_t vis_b = sq->deps.max_vis_query_bytes ? sq->deps.max_vis_query_bytes : 65536u;
    sq->occ_chunk_slots = (vis_b >= 8u) ? (vis_b / 8u) : 1u;

    sq->qpools       = (vk_host_qpool_t *)bs_mem_host_calloc(mem, VK_SYNC_MAX_QPOOL, sizeof(vk_host_qpool_t));
    vk_id_pool_cfg_t qcfg = { 1u, VK_SYNC_MAX_QPOOL, VK_SYNC_MAX_QPOOL, 0u, 0u };
    sq->qpool_pool   = vk_id_pool_create(&qcfg);
    sq->events       = (uint8_t *)bs_mem_host_calloc(mem, VK_SYNC_MAX_EVENT, sizeof(uint8_t));
    vk_id_pool_cfg_t ecfg = { 1u, VK_SYNC_MAX_EVENT, VK_SYNC_MAX_EVENT, 0u, 0u };
    sq->event_pool   = vk_id_pool_create(&ecfg);
    sq->fence_cap    = VK_SYNC_INIT_FENCE;
    sq->fence_used   = (uint8_t *)bs_mem_host_calloc(mem, sq->fence_cap, sizeof(uint8_t));
    sq->fence_sig    = (uint8_t *)bs_mem_host_calloc(mem, sq->fence_cap, sizeof(uint8_t));
    sq->fence_tfn    = (uint64_t *)bs_mem_host_calloc(mem, sq->fence_cap, sizeof(uint64_t));
    vk_id_pool_cfg_t fcfg = { 1u, VK_SYNC_INIT_FENCE, VK_SYNC_MAX_FENCE, 0u, 0u };
    sq->fence_pool   = vk_id_pool_create(&fcfg);
    sq->cmdpool_cap  = VK_SYNC_INIT_CPOOL;
    sq->cmdpool_used = (uint8_t *)bs_mem_host_calloc(mem, sq->cmdpool_cap, sizeof(uint8_t));
    vk_id_pool_cfg_t pcfg = { 1u, VK_SYNC_INIT_CPOOL, VK_SYNC_MAX_CPOOL, 0u, 0u };
    sq->cmdpool_pool = vk_id_pool_create(&pcfg);
    sq->cmdbuf_cap   = VK_SYNC_INIT_CBUF;
    sq->cmdbufs      = (vk_host_cmdbuf_t *)bs_mem_host_calloc(mem, sq->cmdbuf_cap, sizeof(vk_host_cmdbuf_t));
    vk_id_pool_cfg_t ccfg = { 1u, VK_SYNC_INIT_CBUF, VK_SYNC_MAX_CBUF, 0u, 0u };
    sq->cmdbuf_pool  = vk_id_pool_create(&ccfg);
    sq->sem_cap      = VK_SYNC_INIT_SEM;
    sq->sem_events   = (bs_event_id *)bs_mem_host_calloc(mem, sq->sem_cap, sizeof(bs_event_id));
    sq->sem_gens     = (uint32_t *)bs_mem_host_calloc(mem, sq->sem_cap, sizeof(uint32_t));

    if (!sq->qpools || !sq->qpool_pool || !sq->events || !sq->event_pool || !sq->fence_used || !sq->fence_sig ||
        !sq->fence_tfn || !sq->fence_pool || !sq->cmdpool_used || !sq->cmdpool_pool ||
        !sq->cmdbufs || !sq->cmdbuf_pool || !sq->sem_events || !sq->sem_gens) {
        p_vk_kit_sync_destroy(sq);
        return NULL;
    }
    return sq;
}

static void sq_free_qpool_arrays(p_vk_kit_sync_t *sq, vk_host_qpool_t *qp, int teardown) {
    bs_mem_t *mem = sq ? sq->mem : NULL;
    if (qp->vis_bufs) {
        if (sq && sq->deps.mm) {
            uint64_t rfn = 0ull;
            if (!teardown && qp->last_gpu_frame) {
                for (uint32_t k = 0u; k < qp->count; k++) {
                    if (qp->last_gpu_frame[k] > rfn) rfn = qp->last_gpu_frame[k];
                }
            }
            for (uint32_t ci = 0u; ci < qp->vis_chunk_cnt; ci++) {
                bs_buf_id bid = qp->vis_bufs[ci];
                if (!BS_BUF_ID_IS_VALID(bid)) continue;
                if (sq->open_pass_vis_buf.raw == bid.raw) sq->open_pass_vis_buf.raw = 0ull;
                if (sq->pending_vis_buf.raw == bid.raw) {
                    sq->pending_vis_buf.raw    = 0ull;
                    sq->occ_vis_switch_pending = 0u;
                }
                p_vk_kit_buffer_destroy_buf(sq->deps.mm, bid, rfn);
            }
        }
        bs_mem_host_free(mem, qp->vis_bufs);
    }
    bs_mem_host_free(mem, qp->values);
    bs_mem_host_free(mem, qp->had_fs_draw);
    bs_mem_host_free(mem, qp->avail);
    bs_mem_host_free(mem, qp->recorded_avail);
    bs_mem_host_free(mem, qp->hw_pending);
    bs_mem_host_free(mem, qp->submit_frame);
    bs_mem_host_free(mem, qp->last_gpu_frame);
    (void)bs_mem_zero(mem, qp, sizeof(*qp));
}

void p_vk_kit_sync_destroy(p_vk_kit_sync_t *sq) {
    if (!sq) return;
    bs_mem_t *mem = sq->mem;
    if (sq->rt_hw_buf_ready && sq->deps.mm) {
        p_vk_kit_buffer_buf_destroy_internal(sq->deps.mm, VK_INT_RT_COMPACT_BUF, 1u, 0ull);
        sq->rt_hw_buf_ready = 0u;
    }
    if (sq->xfb_hw_buf_ready && sq->deps.mm) {
        p_vk_kit_buffer_buf_destroy_internal(sq->deps.mm, VK_INT_XFB_QUERY_BUF, 1u, 0ull);
        sq->xfb_hw_buf_ready = 0u;
    }
    if (sq->sem_events && sq->deps.sync_svc && sq->deps.sync_svc->vt->destroy_event) {
        for (uint32_t i = 1u; i < sq->sem_cap; i++) {
            if (BS_EVENT_ID_IS_VALID(sq->sem_events[i])) {
                sq->deps.sync_svc->vt->destroy_event(sq->deps.sync_svc->sync, sq->sem_events[i], 0ull);
                sq->sem_events[i].raw = 0ull;
            }
        }
    }
    bs_mem_host_free(mem, sq->sem_events);
    bs_mem_host_free(mem, sq->sem_gens);
    if (sq->qpools) {
        for (uint32_t i = 0u; i < VK_SYNC_MAX_QPOOL; i++) {
            sq_free_qpool_arrays(sq, &sq->qpools[i], 1);
        }
        bs_mem_host_free(mem, sq->qpools);
    }
    vk_id_pool_destroy(sq->qpool_pool);
    bs_mem_host_free(mem, sq->events);
    vk_id_pool_destroy(sq->event_pool);
    bs_mem_host_free(mem, sq->fence_used);
    bs_mem_host_free(mem, sq->fence_sig);
    bs_mem_host_free(mem, sq->fence_tfn);
    vk_id_pool_destroy(sq->fence_pool);
    bs_mem_host_free(mem, sq->cmdpool_used);
    vk_id_pool_destroy(sq->cmdpool_pool);
    if (sq->cmdbufs) {
        for (uint32_t i = 0u; i < sq->cmdbuf_cap; i++) {
            bs_mem_host_free(mem, sq->cmdbufs[i].data);
        }
        bs_mem_host_free(mem, sq->cmdbufs);
    }
    vk_id_pool_destroy(sq->cmdbuf_pool);
    bs_mem_host_free(mem, sq);
}

static void sq_seed_pool_gpu_frames(const p_vk_kit_sync_t *sq, vk_host_qpool_t *qp, uint32_t cnt) {
    if (!sq || !qp || !qp->last_gpu_frame || qp->hw_kind == VK_QPOOL_HW_NONE || qp->hw_kind >= 5u) return;
    uint64_t hi = sq->hw_max_gpu_frame[qp->hw_kind];
    if (hi == 0ull) return;
    for (uint32_t i = 0u; i < cnt && i < qp->count; i++) qp->last_gpu_frame[i] = hi;
}

static int sq_alloc_qpool_vis_chunks(p_vk_kit_sync_t *sq, vk_host_qpool_t *qp,
                                     uint32_t qtype, uint32_t cnt) {
    uint32_t cslots  = sq->occ_chunk_slots ? sq->occ_chunk_slots : 8192u;
    uint32_t nchunks = (cnt + cslots - 1u) / cslots;
    bs_buf_id *bufs  = (bs_buf_id *)bs_mem_host_calloc(sq->mem, nchunks, sizeof(bs_buf_id));
    if (!bufs) return 0;
    for (uint32_t ci = 0u; ci < nchunks; ci++) {
        uint32_t rem = cnt - ci * cslots;
        uint32_t sc  = (rem < cslots) ? rem : cslots;
        uint64_t bytes = (uint64_t)sc * 8ull;
        bs_buf_id bid = p_vk_kit_buffer_create_shared_buf(sq->deps.mm, bytes);
        if (!BS_BUF_ID_IS_VALID(bid)) {
            for (uint32_t j = 0u; j < ci; j++) p_vk_kit_buffer_destroy_buf(sq->deps.mm, bufs[j], 0ull);
            bs_mem_host_free(sq->mem, bufs);
            return 0;
        }
        void *p = p_vk_kit_buffer_buf_cpu_ptr(sq->deps.mm, bid, NULL);
        if (p) (void)bs_mem_zero(sq->mem, p, bytes);
        bufs[ci] = bid;
    }
    if (qtype == VK_QTYPE_PIPELINE_STATISTICS) {
        qp->had_fs_draw = (uint8_t *)bs_mem_host_calloc(sq->mem, cnt, sizeof(uint8_t));
        if (!qp->had_fs_draw) {
            for (uint32_t j = 0u; j < nchunks; j++) p_vk_kit_buffer_destroy_buf(sq->deps.mm, bufs[j], 0ull);
            bs_mem_host_free(sq->mem, bufs);
            return 0;
        }
    }
    qp->vis_bufs        = bufs;
    qp->vis_chunk_cnt   = nchunks;
    qp->vis_chunk_slots = cslots;
    qp->vis_base        = 0u;
    qp->vis_count       = cnt;
    qp->hw_kind         = (qtype == 0u) ? VK_QPOOL_HW_OCC_VIS : VK_QPOOL_HW_PSTAT_VIS;
    return 1;
}

static void sq_init_qpool_hw(p_vk_kit_sync_t *sq, vk_host_qpool_t *qp, uint32_t qp_id, uint32_t qtype, uint32_t cnt) {
    int want_vis = (qtype == 0u) || (qtype == VK_QTYPE_PIPELINE_STATISTICS && qp->frag_val_idx < qp->vals_per_query);
    if (want_vis) {
        if (p_vk_kit_sync_occ_hw_ready(sq)) (void)sq_alloc_qpool_vis_chunks(sq, qp, qtype, cnt);
        if (qp->hw_kind == VK_QPOOL_HW_NONE) {
            bs_nibbler_fault(sq->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "occ_hw_fallback",
                             __func__, qp_id, cnt, BS_NIB_FMT_HEX, "caps", sq->deps.core_caps_flags);
        }
        return;
    }
    if (qtype == VK_QTYPE_RT_COMPACT && sq->deps.frame && sq->deps.frame->enc_rt_write_compacted_size) {
        sq_rt_ensure_hw_buf(sq);
        if (sq->rt_hw_buf_ready && cnt <= VK_INT_RT_COMPACT_SLOTS) {
            if (sq->rt_vis_next + cnt > VK_INT_RT_COMPACT_SLOTS) sq->rt_vis_next = 0u;
            qp->vis_base = sq->rt_vis_next; qp->vis_count = cnt; qp->hw_kind = VK_QPOOL_HW_RT_COMPACT;
            sq->rt_vis_next += cnt;
            sq_seed_pool_gpu_frames(sq, qp, cnt);
        }
    } else if (qtype == VK_QTYPE_XFB_STREAM) {
        sq_xfb_ensure_hw_buf(sq);
        if (sq->xfb_hw_buf_ready && cnt <= VK_INT_XFB_QUERY_SLOTS) {
            if (sq->xfb_vis_next + cnt > VK_INT_XFB_QUERY_SLOTS) sq->xfb_vis_next = 0u;
            qp->vis_base = sq->xfb_vis_next; qp->vis_count = cnt; qp->hw_kind = VK_QPOOL_HW_XFB_STREAM;
            sq->xfb_vis_next += cnt;
            sq_seed_pool_gpu_frames(sq, qp, cnt);
        }
    }
}

uint32_t p_vk_kit_sync_qpool_alloc_id(p_vk_kit_sync_t *sq) {
    if (!sq || !sq->qpool_pool) return 0u;
    return vk_id_pool_alloc(sq->qpool_pool, NULL, NULL);
}

void p_vk_kit_sync_query_ctrl(p_vk_kit_sync_t *sq, const vk_query_ctrl_pkt_t *p) {
    if (!sq || !sq->qpools || !p || p->qp_id == 0u || p->qp_id >= VK_SYNC_MAX_QPOOL) return;
    vk_host_qpool_t *qp = &sq->qpools[p->qp_id];
    if (p->op == VK_QUERY_CTRL_CREATE) {
        if (sq->qpool_pool) (void)vk_id_pool_claim(sq->qpool_pool, p->qp_id);
        sq_free_qpool_arrays(sq, qp, 0);
        uint32_t cnt   = p->count ? p->count : 1u;
        if (cnt > 65536u) cnt = 65536u;
        uint32_t smask = (p->query_type == VK_QTYPE_PIPELINE_STATISTICS) ? (p->flags & VK_PSTAT_MASK_ALL) : 0u;
        uint8_t  vpq   = 1u;
        if (p->query_type == VK_QTYPE_XFB_STREAM) vpq = 2u;
        else if (p->query_type == VK_QTYPE_PIPELINE_STATISTICS) {
            uint32_t pc = (uint32_t)__builtin_popcount(smask);
            vpq = (uint8_t)(pc ? pc : 1u);
        }
        qp->values         = (uint64_t *)bs_mem_host_calloc(sq->mem, (size_t)cnt * (size_t)vpq, sizeof(uint64_t));
        qp->avail          = (uint8_t *)bs_mem_host_calloc(sq->mem, cnt, sizeof(uint8_t));
        qp->recorded_avail = (uint8_t *)bs_mem_host_calloc(sq->mem, cnt, sizeof(uint8_t));
        qp->hw_pending     = (uint8_t *)bs_mem_host_calloc(sq->mem, cnt, sizeof(uint8_t));
        qp->submit_frame   = (uint64_t *)bs_mem_host_calloc(sq->mem, cnt, sizeof(uint64_t));
        qp->last_gpu_frame = (uint64_t *)bs_mem_host_calloc(sq->mem, cnt, sizeof(uint64_t));
        if (qp->values && qp->avail && qp->recorded_avail && qp->hw_pending &&
            qp->submit_frame && qp->last_gpu_frame) {
            qp->valid          = 1u;
            qp->query_type     = p->query_type;
            qp->stats_mask     = smask;
            qp->vals_per_query = vpq;
            qp->frag_val_idx   = (p->query_type == VK_QTYPE_PIPELINE_STATISTICS) ? sq_pstat_frag_slot(smask) : 0xFFu;
            qp->count          = cnt;
            sq_init_qpool_hw(sq, qp, p->qp_id, p->query_type, cnt);
        } else {
            sq_free_qpool_arrays(sq, qp, 0);
        }
    } else if (p->op == VK_QUERY_CTRL_DESTROY) {
        if (sq->active_occ_qp == p->qp_id) {
            sq->active_occ_qp = 0u; sq->active_occ_idx = 0u; sq->active_occ_draws = 0ull;
            sq->active_occ_uses_hw = 0u; sq->occ_hw_active_draw = 0u; sq->occ_hw_suspended = 0u;
        }
        for (uint32_t s = 0u; s < VK_XFB_MAX_STREAMS; s++) {
            if (sq->active_xfb_qp[s] == p->qp_id) {
                sq->active_xfb_qp[s]  = 0u;
                sq->active_xfb_idx[s] = 0u;
            }
        }
        if (sq->active_pstat_qp == p->qp_id) {
            sq->active_pstat_qp      = 0u;
            sq->active_pstat_idx     = 0u;
            sq->active_pstat_uses_hw = 0u;
            sq->active_pstat_had_fs  = 0u;
            sq->pstat_hw_active_draw = 0u;
            sq->pstat_hw_suspended   = 0u;
        }
        sq_free_qpool_arrays(sq, qp, 0);
        if (sq->qpool_pool) vk_id_pool_free(sq->qpool_pool, p->qp_id);
    } else if (p->op == VK_QUERY_CTRL_HOST_RESET) {
        p_vk_kit_sync_query_reset(sq, p->qp_id, p->first, p->count);
        return;
    }
    if (__builtin_expect(sq->deps.diag_is_active && sq->deps.diag_on_query &&
                         sq->deps.diag_is_active(sq->deps.cb_ctx), 0)) {
        vk_sync_query_trace_t tr;
        (void)bs_mem_zero(sq->mem, &tr, sizeof(tr));
        tr.op    = (p->op == VK_QUERY_CTRL_CREATE) ? VK_QTRACE_OP_CREATE : VK_QTRACE_OP_DESTROY;
        tr.qp_id = p->qp_id; tr.first = p->first; tr.count = p->count; tr.flags = p->query_type;
        sq->deps.diag_on_query(sq->deps.cb_ctx, &tr);
    }
}

void p_vk_kit_sync_query_results(p_vk_kit_sync_t *sq, const vk_ask_query_results_in_t *in,
                           uint64_t host_frame_n, uint8_t *out_dst, uint64_t out_cap,
                           uint32_t *out_bytes, int *out_all_ready) {
    if (out_bytes) *out_bytes = 0u;
    if (out_all_ready) *out_all_ready = 0;
    if (!sq || !in || !out_dst) return;
    vk_host_qpool_t *qp = sq_get_qpool(sq, in->qp_id);
    int flushed = 0;
    if (qp && qp->hw_kind != VK_QPOOL_HW_NONE) {
        flushed = sq_sync_hw_qpool(sq, qp, in->first, in->count, host_frame_n, (in->flags & 2u) != 0u);
    }
    int all_rdy = 0;
    uint32_t n = sq_pack_query_results(qp, in->first, in->count, in->flags, in->stride,
                                       out_dst, out_cap, &all_rdy);
    if (out_all_ready) *out_all_ready = all_rdy;
    if (out_bytes) *out_bytes = n;
    if (__builtin_expect(sq->deps.diag_is_active && sq->deps.diag_on_query &&
                         sq->deps.diag_is_active(sq->deps.cb_ctx), 0)) {
        vk_sync_query_trace_t tr;
        (void)bs_mem_zero(sq->mem, &tr, sizeof(tr));
        tr.op           = VK_QTRACE_OP_RESULTS;
        tr.qp_id        = in->qp_id;
        tr.first        = in->first;
        tr.count        = in->count;
        tr.flags        = in->flags;
        tr.done_n       = sq_poll_done_serial(sq);
        tr.host_frame_n = host_frame_n;
        tr.all_ready    = all_rdy ? 1u : 0u;
        tr.flushed      = flushed ? 1u : 0u;
        tr.hw_kind      = qp ? qp->hw_kind : 0u;
        tr.pool_count   = qp ? qp->count : 0u;
        uint32_t vc     = (in->count <= 16u) ? in->count : 16u;
        uint32_t vpq    = (qp && qp->vals_per_query > 0u) ? (uint32_t)qp->vals_per_query : 1u;
        tr.val_cnt      = (uint8_t)vc;
        for (uint32_t i = 0u; i < vc; i++) {
            uint32_t idx = in->first + i;
            if (qp && qp->valid && idx < qp->count) {
                tr.vals[i]       = qp->values ? qp->values[(size_t)idx * (size_t)vpq] : 0ull;
                tr.avails[i]     = qp->avail ? qp->avail[idx] : 0u;
                tr.sub_frames[i] = qp->submit_frame ? qp->submit_frame[idx] : 0ull;
            }
        }
        sq->deps.diag_on_query(sq->deps.cb_ctx, &tr);
    }
}

int p_vk_kit_sync_occ_hw_ready(const p_vk_kit_sync_t *sq) {
    return (sq && sq->deps.mm && sq->deps.frame && sq->deps.frame->enc_set_visibility_mode &&
            (sq->deps.core_caps_flags & BS_CORE_CAP_OCCLUSION_QUERY) != 0u) ? 1 : 0;
}

bs_buf_id p_vk_kit_sync_qpool_vis_buf(const p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t query_idx) {
    bs_buf_id bid = { 0ull };
    if (!sq || !sq->qpools || qp_id == 0u || qp_id >= VK_SYNC_MAX_QPOOL) return bid;
    const vk_host_qpool_t *qp = &sq->qpools[qp_id];
    if (!qp->valid || (qp->hw_kind != VK_QPOOL_HW_OCC_VIS && qp->hw_kind != VK_QPOOL_HW_PSTAT_VIS)) return bid;
    (void)sq_qpool_hw_buf_at(sq, qp, query_idx, &bid, NULL, NULL);
    return bid;
}

void p_vk_kit_sync_occ_prepare_query(p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t query_idx) {
    if (!sq || !p_vk_kit_sync_occ_hw_ready(sq)) return;
    bs_buf_id target = p_vk_kit_sync_qpool_vis_buf(sq, qp_id, query_idx);
    if (!BS_BUF_ID_IS_VALID(target)) return;
    if (sq->open_pass_vis_buf.raw != target.raw) {
        sq->pending_vis_buf        = target;
        sq->occ_vis_switch_pending = 1u;
    }
}

int p_vk_kit_sync_occ_prepare_pass_ext(const p_vk_kit_sync_t *sq, int pass_uses_occ,
                                  bs_buf_id hint_vis_buf, bs_core_pass_ext_t *io_ext,
                                  bs_buf_id *out_vis_buf) {
    if (out_vis_buf) out_vis_buf->raw = 0ull;
    if (!sq || !p_vk_kit_sync_occ_hw_ready(sq)) return 0;
    bs_buf_id target = { 0ull };
    if (sq->occ_vis_switch_pending && BS_BUF_ID_IS_VALID(sq->pending_vis_buf)) {
        target = sq->pending_vis_buf;
    } else if (sq->active_occ_uses_hw && sq->active_occ_qp != 0u) {
        target = p_vk_kit_sync_qpool_vis_buf(sq, sq->active_occ_qp, sq->active_occ_idx);
    } else if (sq->active_pstat_uses_hw && sq->active_pstat_qp != 0u) {
        target = p_vk_kit_sync_qpool_vis_buf(sq, sq->active_pstat_qp, sq->active_pstat_idx);
    } else if (pass_uses_occ && BS_BUF_ID_IS_VALID(hint_vis_buf)) {
        target = hint_vis_buf;
    }
    if (!BS_BUF_ID_IS_VALID(target)) return 0;
    if (out_vis_buf) *out_vis_buf = target;
    if (io_ext) {
        uint32_t lo = (uint32_t)(target.raw & 0xFFFFFFFFull);
        io_ext->visibility_buf_slot = lo ? lo : 1u;
        io_ext->visibility_buf_gen  = (uint32_t)(target.raw >> 32);
        io_ext->visibility_type     = BS_CORE_VIS_TYPE_ACCUMULATE;
    }
    return 1;
}

void p_vk_kit_sync_occ_on_begin_pass(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                     bs_buf_id open_vis_buf, uint64_t host_frame_n) {
    if (!sq) return;
    sq->open_pass_vis_buf      = open_vis_buf;
    sq->pending_vis_buf.raw    = 0ull;
    sq->occ_vis_switch_pending = 0u;
    if (!enc || !BS_BUF_ID_IS_VALID(open_vis_buf) || !p_vk_kit_sync_occ_hw_ready(sq)) return;
    if (sq->active_occ_uses_hw && sq->active_occ_qp != 0u) {
        vk_host_qpool_t *qp = sq_get_qpool(sq, sq->active_occ_qp);
        uint32_t q = sq->active_occ_idx, soff = 0u;
        bs_buf_id bid = { 0ull };
        if (qp && qp->hw_kind == VK_QPOOL_HW_OCC_VIS &&
            sq_qpool_hw_buf_at(sq, qp, q, &bid, &soff, NULL) && bid.raw == open_vis_buf.raw) {
            sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_COUNTING, (uint64_t)soff * 8ull);
            if (qp->hw_pending) qp->hw_pending[q] = 1u;
            if (qp->submit_frame) qp->submit_frame[q] = host_frame_n + 1ull;
            sq_note_hw_gpu_frame(sq, qp, q, 1u, host_frame_n + 1ull);
            sq->occ_hw_active_draw   = 1u;
            sq->occ_hw_suspended     = 0u;
            sq->pstat_hw_active_draw = 0u;
            return;
        }
    }
    if (sq->active_pstat_uses_hw && sq->active_pstat_qp != 0u) {
        vk_host_qpool_t *qp = sq_get_qpool(sq, sq->active_pstat_qp);
        uint32_t q = sq->active_pstat_idx, soff = 0u;
        bs_buf_id bid = { 0ull };
        if (qp && qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS &&
            sq_qpool_hw_buf_at(sq, qp, q, &bid, &soff, NULL) && bid.raw == open_vis_buf.raw) {
            sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_COUNTING, (uint64_t)soff * 8ull);
            if (qp->hw_pending) qp->hw_pending[q] = 1u;
            if (qp->submit_frame) qp->submit_frame[q] = host_frame_n + 1ull;
            sq_note_hw_gpu_frame(sq, qp, q, 1u, host_frame_n + 1ull);
            sq->pstat_hw_active_draw = 1u;
            sq->pstat_hw_suspended   = 0u;
        }
    }
}

int p_vk_kit_sync_qpool_uses_hw_vis(const p_vk_kit_sync_t *sq, uint32_t qp_id) {
    if (!sq || !sq->qpools || qp_id == 0u || qp_id >= VK_SYNC_MAX_QPOOL) return 0;
    uint8_t hk = sq->qpools[qp_id].hw_kind;
    return (sq->qpools[qp_id].valid && (hk == VK_QPOOL_HW_OCC_VIS || hk == VK_QPOOL_HW_PSTAT_VIS)) ? 1 : 0;
}

void p_vk_kit_sync_occ_note_draw(p_vk_kit_sync_t *sq) {
    if (sq && __builtin_expect(sq->active_occ_qp != 0u, 0)) {
        sq->active_occ_draws++;
    }
}

void p_vk_kit_sync_pstat_note_draw(p_vk_kit_sync_t *sq, const vk_pstat_draw_t *d) {
    if (!sq || __builtin_expect(sq->active_pstat_qp == 0u, 1) || !d) return;
    sq->active_pstat_vals[0] += d->verts;
    sq->active_pstat_vals[1] += d->prims;
    if ((d->stage_mask & 8u) == 0u) sq->active_pstat_vals[2] += d->verts;
    if ((d->stage_mask & 2u) != 0u) {
        sq->active_pstat_vals[3] += d->prims;
        sq->active_pstat_vals[4] += d->prims;
    }
    if (!d->raster_discard) {
        sq->active_pstat_vals[5] += d->prims;
        sq->active_pstat_vals[6] += d->prims;
        if ((d->stage_mask & 1u) != 0u) {
            sq->active_pstat_had_fs = 1u;
            if (!sq->active_pstat_uses_hw) sq->active_pstat_vals[7] += d->prims;
        }
    }
    if ((d->stage_mask & 4u) != 0u) {
        sq->active_pstat_vals[8] += d->patches;
        if (d->has_tess_eval) sq->active_pstat_vals[9] += d->verts ? d->verts : d->patches;
    }
}

void p_vk_kit_sync_pstat_note_dispatch(p_vk_kit_sync_t *sq, uint64_t invocations) {
    if (!sq || __builtin_expect(sq->active_pstat_qp == 0u, 1)) return;
    sq->active_pstat_vals[10] += invocations;
}

void p_vk_kit_sync_occ_on_end_pass(p_vk_kit_sync_t *sq) {
    if (sq) {
        sq->open_pass_vis_buf.raw = 0ull;
        sq->occ_hw_active_draw    = 0u;
        sq->occ_hw_suspended      = 0u;
        sq->pstat_hw_active_draw  = 0u;
        sq->pstat_hw_suspended    = 0u;
    }
}

void p_vk_kit_sync_occ_suspend(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc) {
    if (!sq || !enc || !sq->deps.frame || !sq->deps.frame->enc_set_visibility_mode) return;
    if (sq->occ_hw_active_draw && !sq->occ_hw_suspended) {
        sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_DISABLED, 0ull);
        sq->occ_hw_suspended = 1u;
    } else if (sq->pstat_hw_active_draw && !sq->pstat_hw_suspended) {
        sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_DISABLED, 0ull);
        sq->pstat_hw_suspended = 1u;
    }
}

int p_vk_kit_sync_occ_is_suspended(const p_vk_kit_sync_t *sq) {
    if (!sq) return 0;
    return (sq->occ_vis_switch_pending ||
            (sq->occ_hw_suspended && sq->occ_hw_active_draw) ||
            (sq->pstat_hw_suspended && sq->pstat_hw_active_draw)) ? 1 : 0;
}

static void sq_clear_qpool_slots(vk_host_qpool_t *qp, uint32_t first, uint32_t count) {
    uint32_t vpq = qp->vals_per_query ? (uint32_t)qp->vals_per_query : 1u;
    for (uint32_t k = 0u; k < count && (first + k) < qp->count; k++) {
        uint32_t q = first + k;
        size_t base = (size_t)q * (size_t)vpq;
        for (uint32_t j = 0u; j < vpq; j++) qp->values[base + j] = 0ull;
        if (qp->had_fs_draw)    qp->had_fs_draw[q]    = 0u;
        qp->avail[q] = 0u;
        if (qp->recorded_avail) qp->recorded_avail[q] = 0u;
        if (qp->hw_pending)     qp->hw_pending[q]     = 0u;
        if (qp->submit_frame)   qp->submit_frame[q]   = 0ull;
    }
}

static int sq_emit_hw_zero_range(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                 vk_host_qpool_t *qp, uint32_t first, uint32_t count,
                                 uint64_t host_frame_n) {
    if (!sq_hw_buf_ready(sq, qp) || !sq->deps.rg || !sq->deps.frame ||
        !sq->deps.frame->emit_upload_buf || !enc || first >= qp->vis_count || count == 0u) {
        return 0;
    }
    uint32_t rw_stages = sq_hw_rw_stages(qp->hw_kind);
    if (sq->deps.frame->emit_stage_barrier) {
        sq->deps.frame->emit_stage_barrier(sq->deps.rg, enc, rw_stages, BS_CORE_STAGE_BLIT_BIT);
    }
    uint32_t elem_b = sq_hw_vals_per_query(qp) * 8u;
    uint32_t n      = (first + count <= qp->vis_count) ? count : (qp->vis_count - first);
    uint8_t zeros[512];
    (void)bs_mem_zero(sq->mem, zeros, sizeof(zeros));
    for (uint32_t done = 0u; done < n; ) {
        bs_buf_id hbid = { 0ull };
        uint32_t soff = 0u, crem = 0u;
        if (!sq_qpool_hw_buf_at(sq, qp, first + done, &hbid, &soff, &crem) || crem == 0u) return 0;
        uint32_t step = (n - done < crem) ? (n - done) : crem;
        uint32_t voff = soff * elem_b;
        uint32_t vlen = step * elem_b;
        for (uint32_t off = 0u; off < vlen; ) {
            uint32_t chunk = vlen - off;
            if (chunk > (uint32_t)sizeof(zeros)) chunk = (uint32_t)sizeof(zeros);
            (void)sq->deps.frame->emit_upload_buf(sq->deps.rg, enc, hbid, voff + off, zeros, chunk);
            off += chunk;
        }
        done += step;
    }
    if (sq->deps.frame->emit_stage_barrier) {
        sq->deps.frame->emit_stage_barrier(sq->deps.rg, enc, BS_CORE_STAGE_BLIT_BIT, rw_stages);
    }
    sq_note_hw_gpu_frame(sq, qp, first, n, host_frame_n + 1ull);
    return 1;
}

static void sq_cpu_zero_hw_range(const p_vk_kit_sync_t *sq, const vk_host_qpool_t *qp,
                                 uint32_t first, uint32_t count) {
    uint32_t vcnt = sq_hw_vals_per_query(qp);
    uint32_t n    = (first < qp->vis_count)
                        ? ((first + count <= qp->vis_count) ? count : (qp->vis_count - first)) : 0u;
    for (uint32_t done = 0u; done < n; ) {
        bs_buf_id bid = { 0ull };
        uint32_t soff = 0u, crem = 0u;
        if (!sq_qpool_hw_buf_at(sq, qp, first + done, &bid, &soff, &crem) || crem == 0u) break;
        uint32_t step = (n - done < crem) ? (n - done) : crem;
        uint64_t *vis = (uint64_t *)p_vk_kit_buffer_buf_cpu_ptr(sq->deps.mm, bid, NULL);
        if (vis) {
            for (uint32_t j = 0u; j < step; j++) {
                uint32_t sidx = (soff + j) * vcnt;
                vis[sidx] = 0ull;
                if (vcnt == 2u) vis[sidx + 1u] = 0ull;
            }
        }
        done += step;
    }
}

void p_vk_kit_sync_query_reset(p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t first, uint32_t count) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || !qp->values || !qp->avail) return;
    sq_clear_qpool_slots(qp, first, count);
    if (!sq_hw_buf_ready(sq, qp) || !sq->deps.mm || first >= qp->vis_count || count == 0u) {
        if (__builtin_expect(sq->deps.diag_is_active && sq->deps.diag_on_query &&
                             sq->deps.diag_is_active(sq->deps.cb_ctx), 0)) {
            vk_sync_query_trace_t tr;
            (void)bs_mem_zero(sq->mem, &tr, sizeof(tr));
            tr.op = VK_QTRACE_OP_HOST_RESET; tr.qp_id = qp_id; tr.first = first; tr.count = count;
            tr.hw_kind = qp->hw_kind; tr.pool_count = qp->count; tr.reset_mode = 3u;
            sq->deps.diag_on_query(sq->deps.cb_ctx, &tr);
        }
        return;
    }
    uint32_t end = (first + count <= qp->vis_count) ? (first + count) : qp->vis_count;
    uint64_t done_n = sq_poll_done_serial(sq);
    struct bs_core_cmd_enc *gpu_enc = NULL;
    uint64_t host_fn = 0ull, max_lgf = 0ull;
    uint8_t  rmode = 0u;
    for (uint32_t k = first; k < end; k++) {
        if (qp->last_gpu_frame && qp->last_gpu_frame[k] > max_lgf) max_lgf = qp->last_gpu_frame[k];
    }
    uint32_t q = first;
    while (q < end) {
        int active = (qp->last_gpu_frame && qp->last_gpu_frame[q] > done_n) ? 1 : 0;
        uint32_t run_end = q + 1u;
        while (run_end < end &&
               (((qp->last_gpu_frame && qp->last_gpu_frame[run_end] > done_n) ? 1 : 0) == active)) {
            run_end++;
        }
        uint32_t run_cnt = run_end - q;
        if (!active) {
            sq_cpu_zero_hw_range(sq, qp, q, run_cnt);
        } else {
            if (!gpu_enc && sq->deps.prepare_gpu_reset) {
                gpu_enc = sq->deps.prepare_gpu_reset(sq->deps.cb_ctx, &host_fn);
            }
            if (!gpu_enc || !sq_emit_hw_zero_range(sq, gpu_enc, qp, q, run_cnt, host_fn)) {
                uint64_t max_tfn = 0ull;
                for (uint32_t k = q; k < run_end; k++) {
                    if (qp->last_gpu_frame[k] > max_tfn) max_tfn = qp->last_gpu_frame[k];
                }
                if (max_tfn > done_n && sq->deps.sync_svc) {
                    done_n = bs_forge_sync_wait_frame_done(sq->deps.sync_svc->sync,
                                                           sq->deps.sync_svc->vt, max_tfn, 200u);
                }
                sq_cpu_zero_hw_range(sq, qp, q, run_cnt);
                rmode = 2u;
            } else if (rmode < 1u) {
                rmode = 1u;
            }
        }
        q = run_end;
    }
    if (__builtin_expect(sq->deps.diag_is_active && sq->deps.diag_on_query &&
                         sq->deps.diag_is_active(sq->deps.cb_ctx), 0)) {
        vk_sync_query_trace_t tr;
        (void)bs_mem_zero(sq->mem, &tr, sizeof(tr));
        tr.op = VK_QTRACE_OP_HOST_RESET; tr.qp_id = qp_id; tr.first = first; tr.count = count;
        tr.done_n = done_n; tr.host_frame_n = host_fn; tr.max_lgf = max_lgf; tr.reset_mode = rmode;
        tr.hw_kind = qp->hw_kind; tr.pool_count = qp->count;
        sq->deps.diag_on_query(sq->deps.cb_ctx, &tr);
    }
}

int p_vk_kit_sync_query_cmd_reset(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                            uint32_t qp_id, uint32_t first, uint32_t count,
                            uint64_t host_frame_n) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || !qp->values || !qp->avail) return 0;
    sq_clear_qpool_slots(qp, first, count);
    return sq_emit_hw_zero_range(sq, enc, qp, first, count, host_frame_n);
}

static uint64_t sq_build_avail_mask(const vk_host_qpool_t *qp, uint32_t first, uint32_t count) {
    uint64_t mask = 0ull;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t q = first + i;
        if ((qp->recorded_avail && qp->recorded_avail[q]) || (qp->avail && qp->avail[q])) {
            mask |= (1ull << i);
        }
    }
    return mask;
}

int p_vk_kit_sync_query_cmd_copy_hw(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                              const vk_cmd_query_op_t *c,
                              bs_buf_id dst_buf, uint32_t dst_byte_off) {
    if (!sq || !enc || !c || !sq->deps.mm || !sq->deps.pipes || !sq->deps.frame ||
        !sq->deps.frame->enc_set_arg || !sq->deps.frame->enc_dispatch) {
        return 0;
    }
    const vk_host_qpool_t *qp = sq_get_qpool(sq, c->qp_id);
    if (!qp || qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS ||
        !sq_hw_buf_ready(sq, qp) || c->count == 0u || c->first + c->count > qp->vis_count) return 0;
    if (!sq->deps.ensure_qcopy_cpso || !sq->deps.ensure_qcopy_cpso(sq->deps.cb_ctx)) return 0;

    if (!BS_BUF_ID_IS_VALID(dst_buf)) return 0;
    if (sq->deps.rg) {
        sq->deps.frame->emit_stage_barrier(sq->deps.rg, enc, sq_hw_rw_stages(qp->hw_kind),
                                           BS_CORE_STAGE_DISPATCH_BIT);
    }
    struct bs_core_cmd_enc *ce = enc;
    uint32_t vcnt   = sq_hw_vals_per_query(qp);
    uint32_t elem_u = (c->flags & 1u) ? 2u : 1u; /* VK_QUERY_RESULT_64_BIT */
    uint32_t step_u = (c->stride > 0u) ? (uint32_t)(c->stride >> 2)
                                       : (elem_u * (vcnt + ((c->flags & 4u) ? 1u : 0u))); /* WITH_AVAILABILITY */
    for (uint32_t done = 0u; done < c->count; ) {
        bs_buf_id src_buf = { 0ull };
        uint32_t soff = 0u, crem = 0u;
        if (!sq_qpool_hw_buf_at(sq, qp, c->first + done, &src_buf, &soff, &crem) || crem == 0u) return 0;
        uint32_t chunk = c->count - done;
        if (chunk > crem) chunk = crem;
        if (chunk > 64u) chunk = 64u;
        uint64_t avail_mask = sq_build_avail_mask(qp, c->first + done, chunk);
        uint32_t slo = (uint32_t)(src_buf.raw & 0xFFFFFFFFull);
        bs_core_cmd_arg_ids_t a_src = { BS_CORE_ARG_BUFFER, 19u, 0u, slo ? slo : 1u, (uint32_t)(src_buf.raw >> 32), 0u, src_buf.raw };
        bs_core_cmd_arg_ids_t a_dst = { BS_CORE_ARG_BUFFER, 21u, dst_byte_off, c->dst_buf_slot, c->dst_buf_gen ? c->dst_buf_gen : 1u, 0u, dst_buf.raw };
        sq->deps.frame->enc_set_arg(ce, &a_src);
        sq->deps.frame->enc_set_arg(ce, &a_dst);
        uint32_t pc[8] = {
            soff, chunk, done * step_u, step_u, c->flags,
            (uint32_t)(avail_mask & 0xFFFFFFFFull), (uint32_t)(avail_mask >> 32),
            (vcnt == 2u) ? 2u : 0u
        };
        if (sq->deps.frame && sq->deps.frame->enc_set_inline_bytes) {
            sq->deps.frame->enc_set_inline_bytes(enc, 22u, pc, (uint32_t)sizeof(pc));
        }
        bs_core_dispatch_t dp = { VK_INT_QCOPY_CPSO, 1u, 1u, 1u, 1u, chunk, 1u, 1u };
        uint32_t oob = 0u;
        bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(sq->deps.pipes, &dp, &oob);
        sq->deps.frame->enc_dispatch(ce, cid, oob, &dp);
        done += chunk;
    }
    return 1;
}

static void sq_pstat_begin(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                           vk_host_qpool_t *qp, uint32_t qp_id, uint32_t first, uint64_t host_frame_n) {
    sq->active_pstat_qp      = qp_id;
    sq->active_pstat_idx     = first;
    sq->active_pstat_uses_hw = 0u;
    sq->active_pstat_had_fs  = 0u;
    sq->pstat_hw_active_draw = 0u;
    sq->pstat_hw_suspended   = 0u;
    (void)bs_mem_zero(sq->mem, sq->active_pstat_vals, sizeof(sq->active_pstat_vals));
    bs_buf_id bid = { 0ull };
    uint32_t soff = 0u;
    if (qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS && sq_qpool_hw_buf_at(sq, qp, first, &bid, &soff, NULL)) {
        sq->active_pstat_uses_hw = 1u;
        if (enc && !sq->occ_hw_active_draw && sq->open_pass_vis_buf.raw == bid.raw &&
            sq->deps.frame && sq->deps.frame->enc_set_visibility_mode) {
            sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_COUNTING, (uint64_t)soff * 8ull);
            if (qp->hw_pending) qp->hw_pending[first] = 1u;
            if (qp->submit_frame) qp->submit_frame[first] = host_frame_n + 1ull;
            sq_note_hw_gpu_frame(sq, qp, first, 1u, host_frame_n + 1ull);
            sq->pstat_hw_active_draw = 1u;
        }
    }
}

static void sq_pstat_end(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                         vk_host_qpool_t *qp, uint32_t qp_id, uint32_t first, uint64_t host_frame_n) {
    int match = (sq->active_pstat_qp == qp_id && sq->active_pstat_idx == first);
    uint32_t vpq = qp->vals_per_query ? (uint32_t)qp->vals_per_query : 1u;
    size_t base  = (size_t)first * (size_t)vpq;
    uint32_t k   = 0u;
    for (uint32_t bit = 0u; bit < 11u && k < vpq; bit++) {
        if ((qp->stats_mask & (1u << bit)) != 0u) {
            qp->values[base + k++] = match ? sq->active_pstat_vals[bit] : 0ull;
        }
    }
    uint8_t had_fs = match ? sq->active_pstat_had_fs : 0u;
    if (qp->had_fs_draw) qp->had_fs_draw[first] = had_fs;
    if (enc && sq->pstat_hw_active_draw && !sq->pstat_hw_suspended && !sq->occ_hw_active_draw &&
        sq->deps.frame && sq->deps.frame->enc_set_visibility_mode) {
        sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_DISABLED, 0ull);
    }
    if (qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS && (sq->pstat_hw_active_draw || sq->active_pstat_uses_hw) && had_fs) {
        if (qp->hw_pending)     qp->hw_pending[first]     = 1u;
        if (qp->submit_frame)   qp->submit_frame[first]   = host_frame_n + 1ull;
        sq_note_hw_gpu_frame(sq, qp, first, 1u, host_frame_n + 1ull);
        if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
        qp->avail[first] = 0u;
    } else {
        if (qp->hw_pending)     qp->hw_pending[first]     = 0u;
        if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
        qp->avail[first] = 1u;
    }
    if (match) {
        sq->active_pstat_qp      = 0u;
        sq->active_pstat_idx     = 0u;
        sq->active_pstat_uses_hw = 0u;
        sq->active_pstat_had_fs  = 0u;
        sq->pstat_hw_active_draw = 0u;
        sq->pstat_hw_suspended   = 0u;
    }
}

void p_vk_kit_sync_query_begin(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                         uint32_t qp_id, uint32_t first, uint64_t host_frame_n) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || first >= qp->count) return;
    if (qp->query_type == VK_QTYPE_PIPELINE_STATISTICS) {
        sq_pstat_begin(sq, enc, qp, qp_id, first, host_frame_n);
        return;
    }
    if (qp->query_type != 0u) return; /* VK_QUERY_TYPE_OCCLUSION */
    sq->active_occ_qp      = qp_id;
    sq->active_occ_idx     = first;
    sq->active_occ_draws   = 0ull;
    sq->active_occ_uses_hw = 0u;
    sq->occ_hw_suspended   = 0u;
    bs_buf_id bid = { 0ull };
    uint32_t soff = 0u;
    if (qp->hw_kind == VK_QPOOL_HW_OCC_VIS && sq_qpool_hw_buf_at(sq, qp, first, &bid, &soff, NULL)) {
        sq->active_occ_uses_hw = 1u;
        if (enc && sq->open_pass_vis_buf.raw == bid.raw &&
            sq->deps.frame && sq->deps.frame->enc_set_visibility_mode) {
            sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_COUNTING, (uint64_t)soff * 8ull);
            if (qp->hw_pending) qp->hw_pending[first] = 1u;
            if (qp->submit_frame) qp->submit_frame[first] = host_frame_n + 1ull;
            sq_note_hw_gpu_frame(sq, qp, first, 1u, host_frame_n + 1ull);
            sq->occ_hw_active_draw   = 1u;
            sq->pstat_hw_active_draw = 0u;
        }
    }
}

void p_vk_kit_sync_query_end(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                       uint32_t qp_id, uint32_t first, uint64_t host_frame_n) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || !qp->values || !qp->avail || first >= qp->count) return;
    if (qp->query_type == VK_QTYPE_PIPELINE_STATISTICS) {
        sq_pstat_end(sq, enc, qp, qp_id, first, host_frame_n);
        return;
    }
    if (qp->query_type == 0u) {
        if (qp->hw_kind == VK_QPOOL_HW_OCC_VIS && (sq->occ_hw_active_draw || sq->active_occ_uses_hw)) {
            if (enc && sq->occ_hw_active_draw && !sq->occ_hw_suspended &&
                sq->deps.frame && sq->deps.frame->enc_set_visibility_mode) {
                sq->deps.frame->enc_set_visibility_mode(enc, BS_CORE_VIS_DISABLED, 0ull);
            }
            sq->occ_hw_active_draw = 0u;
            sq->occ_hw_suspended   = 0u;
            sq->active_occ_uses_hw = 0u;
            if (enc && sq->active_pstat_uses_hw && sq->active_pstat_qp != 0u) {
                /* Metal forbids reusing a visibility offset twice in the same
                 * render encoder; mark pstat suspended so the next draw (if any)
                 * reopens a fresh encoder and resumes counting cleanly. */
                sq->pstat_hw_active_draw = 1u;
                sq->pstat_hw_suspended   = 1u;
            }
            if (qp->hw_pending)     qp->hw_pending[first]     = 1u;
            if (qp->submit_frame)   qp->submit_frame[first]   = host_frame_n + 1ull;
            sq_note_hw_gpu_frame(sq, qp, first, 1u, host_frame_n + 1ull);
            if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
            qp->avail[first] = 0u;
        } else {
            uint64_t samples = (sq->active_occ_qp == qp_id && sq->active_occ_idx == first)
                                 ? sq->active_occ_draws : 0ull;
            qp->values[first] = samples;
            qp->avail[first]  = 1u;
            if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
        }
        if (sq->active_occ_qp == qp_id && sq->active_occ_idx == first) {
            sq->active_occ_qp      = 0u;
            sq->active_occ_idx     = 0u;
            sq->active_occ_draws   = 0ull;
            sq->active_occ_uses_hw = 0u;
        }
    } else {
        qp->values[first] = 0ull;
        qp->avail[first]  = 1u;
        if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
    }
}

void p_vk_kit_sync_query_begin_indexed(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                       uint32_t qp_id, uint32_t first, uint32_t stream_idx,
                                       uint64_t host_frame_n) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp) return;
    if (qp->query_type != VK_QTYPE_XFB_STREAM) {
        p_vk_kit_sync_query_begin(sq, enc, qp_id, first, host_frame_n);
        return;
    }
    if (stream_idx >= VK_XFB_MAX_STREAMS || first >= qp->count) return;
    sq->active_xfb_qp[stream_idx]  = qp_id;
    sq->active_xfb_idx[stream_idx] = first;
    if (qp->hw_kind == VK_QPOOL_HW_XFB_STREAM && sq->xfb_hw_buf_ready && first < qp->vis_count) {
        if (qp->hw_pending)   qp->hw_pending[first]   = 1u;
        if (qp->submit_frame) qp->submit_frame[first] = host_frame_n + 1ull;
        sq_note_hw_gpu_frame(sq, qp, first, 1u, host_frame_n + 1ull);
        qp->avail[first] = 0u;
    }
}

void p_vk_kit_sync_query_end_indexed(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                     uint32_t qp_id, uint32_t first, uint32_t stream_idx,
                                     uint64_t host_frame_n) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp) return;
    if (qp->query_type != VK_QTYPE_XFB_STREAM) {
        p_vk_kit_sync_query_end(sq, enc, qp_id, first, host_frame_n);
        return;
    }
    if (stream_idx >= VK_XFB_MAX_STREAMS || first >= qp->count) return;
    if (sq->active_xfb_qp[stream_idx] == qp_id && sq->active_xfb_idx[stream_idx] == first) {
        sq->active_xfb_qp[stream_idx]  = 0u;
        sq->active_xfb_idx[stream_idx] = 0u;
    }
    if (qp->hw_kind == VK_QPOOL_HW_XFB_STREAM && sq->xfb_hw_buf_ready && first < qp->vis_count) {
        if (qp->hw_pending)     qp->hw_pending[first]     = 1u;
        if (qp->submit_frame)   qp->submit_frame[first]   = host_frame_n + 1ull;
        sq_note_hw_gpu_frame(sq, qp, first, 1u, host_frame_n + 1ull);
        if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
        qp->avail[first] = 0u;
    } else {
        size_t base = (size_t)first * (size_t)(qp->vals_per_query ? qp->vals_per_query : 1u);
        qp->values[base] = 0ull;
        if (qp->vals_per_query >= 2u) qp->values[base + 1u] = 0ull;
        qp->avail[first] = 1u;
        if (qp->recorded_avail) qp->recorded_avail[first] = 1u;
    }
}

int p_vk_kit_sync_xfb_stream_addrs(const p_vk_kit_sync_t *sq, uint32_t stream_idx,
                                   uint64_t *out_written_addr, uint64_t *out_needed_addr) {
    if (out_written_addr) *out_written_addr = 0ull;
    if (out_needed_addr)  *out_needed_addr  = 0ull;
    if (!sq || stream_idx >= VK_XFB_MAX_STREAMS || !sq->xfb_hw_buf_ready || !sq->deps.mm) return 0;
    uint32_t qp_id = sq->active_xfb_qp[stream_idx];
    uint32_t q_idx = sq->active_xfb_idx[stream_idx];
    if (qp_id == 0u || qp_id >= VK_SYNC_MAX_QPOOL || !sq->qpools) return 0;
    const vk_host_qpool_t *qp = &sq->qpools[qp_id];
    if (!qp->valid || qp->hw_kind != VK_QPOOL_HW_XFB_STREAM || q_idx >= qp->vis_count) return 0;
    bs_buf_id bid = p_vk_kit_buffer_buf_resolve_internal(sq->deps.mm, VK_INT_XFB_QUERY_BUF, 1u);
    uint64_t base = (uint64_t)p_vk_kit_buffer_buf_gpu_addr(sq->deps.mm, bid);
    if (base == 0ull) return 0;
    uint64_t off = (uint64_t)(qp->vis_base + q_idx) * 16ull;
    if (out_written_addr) *out_written_addr = base + off;
    if (out_needed_addr)  *out_needed_addr  = base + off + 8ull;
    return 1;
}

void p_vk_kit_sync_query_write_rt_compacted_size(p_vk_kit_sync_t *sq, struct bs_core_cmd_enc *enc,
                                           uint32_t qp_id, uint32_t query_idx,
                                           bs_as_id as_id, uint64_t host_frame_n) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || !qp->values || !qp->avail || query_idx >= qp->count) return;
    if (qp->hw_kind == VK_QPOOL_HW_RT_COMPACT && sq->rt_hw_buf_ready &&
        query_idx < qp->vis_count && enc && sq->deps.mm && BS_AS_ID_IS_VALID(as_id) &&
        sq->deps.frame && sq->deps.frame->enc_rt_write_compacted_size) {
        bs_buf_id cbuf = p_vk_kit_buffer_buf_resolve_internal(sq->deps.mm, VK_INT_RT_COMPACT_BUF, 1u);
        if (sq->deps.rg) {
            sq->deps.frame->emit_stage_barrier(sq->deps.rg, enc,
                                        BS_CORE_STAGE_ACCEL_STRUCT_BIT, BS_CORE_STAGE_ACCEL_STRUCT_BIT);
        }
        (void)sq->deps.frame->enc_rt_write_compacted_size(enc, as_id, cbuf,
                                                          (uint64_t)(qp->vis_base + query_idx) * 8ull);
        if (sq->deps.rg) {
            sq->deps.frame->emit_stage_barrier(sq->deps.rg, enc,
                                        BS_CORE_STAGE_ACCEL_STRUCT_BIT,
                                        BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
        }
        if (qp->hw_pending)     qp->hw_pending[query_idx]     = 1u;
        if (qp->submit_frame)   qp->submit_frame[query_idx]   = host_frame_n + 1ull;
        sq_note_hw_gpu_frame(sq, qp, query_idx, 1u, host_frame_n + 1ull);
        if (qp->recorded_avail) qp->recorded_avail[query_idx] = 1u;
        qp->avail[query_idx] = 0u;
    } else {
        qp->values[query_idx] = 0ull;
        qp->avail[query_idx]  = 1u;
        if (qp->recorded_avail) qp->recorded_avail[query_idx] = 1u;
    }
}

void p_vk_kit_sync_query_write_value(p_vk_kit_sync_t *sq, uint32_t qp_id,
                                     uint32_t query_idx, uint64_t val) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || !qp->values || !qp->avail || query_idx >= qp->count) return;
    qp->values[query_idx] = val;
    qp->avail[query_idx]  = 1u;
    if (qp->recorded_avail) qp->recorded_avail[query_idx] = 1u;
    if (qp->hw_pending)     qp->hw_pending[query_idx]     = 0u;
}

void p_vk_kit_sync_query_write_timestamp(p_vk_kit_sync_t *sq, uint32_t qp_id, uint32_t first) {
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    if (!qp || !qp->values || !qp->avail || first >= qp->count) return;
    uint64_t ns = bs_forge_now_ns();
    if (ns == 0ull) ns = 1ull;
    if (ns <= sq->last_query_ts_ns) ns = sq->last_query_ts_ns + 1ull;
    sq->last_query_ts_ns = ns;
    qp->values[first]    = ns;
    qp->avail[first]     = 1u;
}

int p_vk_kit_sync_query_pack_copy(p_vk_kit_sync_t *sq, uint32_t qp_id,
                             uint32_t first, uint32_t count, uint32_t flags,
                             uint64_t stride, uint64_t host_frame_n,
                             uint8_t *out_dst, uint32_t copy_bytes) {
    if (!sq || !out_dst || copy_bytes == 0u) return 0;
    vk_host_qpool_t *qp = sq_get_qpool(sq, qp_id);
    int flushed = 0;
    if (qp && qp->hw_kind != VK_QPOOL_HW_NONE) {
        int wait_gpu = ((flags & 2u) != 0u || qp->hw_kind == VK_QPOOL_HW_PSTAT_VIS) ? 1 : 0;
        flushed = sq_sync_hw_qpool(sq, qp, first, count, host_frame_n, wait_gpu);
    }
    (void)bs_mem_zero(sq->mem, out_dst, copy_bytes);
    int all_rdy = 0;
    (void)sq_pack_query_results(qp, first, count, flags, stride, out_dst, (uint64_t)copy_bytes, &all_rdy);
    return flushed;
}

uint32_t p_vk_kit_sync_event_alloc_id(p_vk_kit_sync_t *sq) {
    if (!sq || !sq->event_pool) return 0u;
    return vk_id_pool_alloc(sq->event_pool, NULL, NULL);
}

void p_vk_kit_sync_event_ctrl(p_vk_kit_sync_t *sq, const vk_event_ctrl_pkt_t *p) {
    if (!sq || !sq->events || !p || p->ev_id == 0u || p->ev_id >= VK_SYNC_MAX_EVENT) return;
    if (p->op == VK_EVENT_CTRL_CREATE) {
        if (sq->event_pool) (void)vk_id_pool_claim(sq->event_pool, p->ev_id);
        sq->events[p->ev_id] = 0u;
    } else if (p->op == VK_EVENT_CTRL_DESTROY) {
        sq->events[p->ev_id] = 0u;
        if (sq->event_pool) vk_id_pool_free(sq->event_pool, p->ev_id);
    } else if (p->op == VK_EVENT_CTRL_RESET) {
        sq->events[p->ev_id] = 0u;
    } else if (p->op == VK_EVENT_CTRL_SET) {
        sq->events[p->ev_id] = 1u;
    }
}

void p_vk_kit_sync_event_cmd(p_vk_kit_sync_t *sq, uint32_t ev_id, int set_val) {
    if (!sq || !sq->events || ev_id == 0u || ev_id >= VK_SYNC_MAX_EVENT) return;
    sq->events[ev_id] = set_val ? 1u : 0u;
}

int p_vk_kit_sync_event_is_set(const p_vk_kit_sync_t *sq, uint32_t ev_id) {
    if (!sq || !sq->events || ev_id == 0u || ev_id >= VK_SYNC_MAX_EVENT) return 0;
    return sq->events[ev_id] ? 1 : 0;
}

static int sq_ensure_sem_slot(p_vk_kit_sync_t *sq, uint32_t sem_id) {
    if (!sq || sem_id == 0u || sem_id >= VK_SYNC_MAX_SEM) return 0;
    if (sem_id < sq->sem_cap) return 1;
    uint32_t ncap = sq->sem_cap ? sq->sem_cap : VK_SYNC_INIT_SEM;
    while (ncap <= sem_id && ncap < VK_SYNC_MAX_SEM) ncap *= 2u;
    if (ncap > VK_SYNC_MAX_SEM) ncap = VK_SYNC_MAX_SEM;
    if (sem_id >= ncap) return 0;
    bs_event_id *ne = (bs_event_id *)bs_mem_host_calloc(sq->mem, ncap, sizeof(bs_event_id));
    uint32_t    *ng = (uint32_t *)bs_mem_host_calloc(sq->mem, ncap, sizeof(uint32_t));
    if (!ne || !ng) {
        bs_mem_host_free(sq->mem, ne);
        bs_mem_host_free(sq->mem, ng);
        return 0;
    }
    if (sq->sem_events && sq->sem_cap > 0u) {
        (void)bs_mem_copy(sq->mem, ne, (uint64_t)ncap * sizeof(bs_event_id),
                          sq->sem_events, (uint64_t)sq->sem_cap * sizeof(bs_event_id));
    }
    if (sq->sem_gens && sq->sem_cap > 0u) {
        (void)bs_mem_copy(sq->mem, ng, (uint64_t)ncap * sizeof(uint32_t),
                          sq->sem_gens, (uint64_t)sq->sem_cap * sizeof(uint32_t));
    }
    bs_mem_host_free(sq->mem, sq->sem_events);
    bs_mem_host_free(sq->mem, sq->sem_gens);
    sq->sem_events = ne;
    sq->sem_gens   = ng;
    sq->sem_cap    = ncap;
    return 1;
}

bs_event_id p_vk_kit_sync_sem_resolve(const p_vk_kit_sync_t *sq, uint32_t sem_id, uint32_t sem_gen) {
    if (!sq || !sq->sem_events || !sq->sem_gens || sem_id == 0u || sem_id >= sq->sem_cap) {
        return (bs_event_id){ 0ull };
    }
    uint32_t want = sem_gen ? sem_gen : 1u;
    if (sq->sem_gens[sem_id] != want) return (bs_event_id){ 0ull };
    return sq->sem_events[sem_id];
}

void p_vk_kit_sync_sem_ctrl(p_vk_kit_sync_t *sq, const vk_sem_ctrl_pkt_t *p, uint64_t host_frame_n) {
    if (!sq || !p || p->sem_id == 0u || p->sem_id >= VK_SYNC_MAX_SEM || !sq->deps.sync_svc) return;
    const bs_forge_sync_service_v1_t    *ss  = sq->deps.sync_svc;
    const bs_forge_display_service_v1_t *ds  = sq->deps.disp_svc;
    uint32_t gen = p->sem_gen ? p->sem_gen : 1u;
    if (p->op == VK_SEM_CTRL_CREATE && ss->vt->create_event) {
        if (!sq_ensure_sem_slot(sq, p->sem_id)) return;
        if (gen <= sq->sem_gens[p->sem_id]) return;
        bs_event_id eid = ss->vt->create_event(ss->sync, p->flags, p->value);
        if (!BS_EVENT_ID_IS_VALID(eid)) return;
        bs_event_id old = sq->sem_events[p->sem_id];
        sq->sem_events[p->sem_id] = eid;
        sq->sem_gens[p->sem_id]   = gen;
        if (BS_EVENT_ID_IS_VALID(old) && ss->vt->destroy_event) {
            ss->vt->destroy_event(ss->sync, old, host_frame_n);
        }
    } else if (p->op == VK_SEM_CTRL_DESTROY && ss->vt->destroy_event) {
        if (p->sem_id < sq->sem_cap && sq->sem_gens[p->sem_id] == gen &&
            BS_EVENT_ID_IS_VALID(sq->sem_events[p->sem_id])) {
            ss->vt->destroy_event(ss->sync, sq->sem_events[p->sem_id], host_frame_n);
            sq->sem_events[p->sem_id].raw = 0ull;
        }
    } else if (p->op == VK_SEM_CTRL_SIGNAL_CPU && ss->vt->event_signal_cpu) {
        bs_event_id eid = p_vk_kit_sync_sem_resolve(sq, p->sem_id, gen);
        if (BS_EVENT_ID_IS_VALID(eid)) ss->vt->event_signal_cpu(ss->sync, eid, p->value);
    } else if (p->op == VK_SEM_CTRL_WAIT_CPU && ss->vt->event_wait_cpu) {
        bs_event_id eid = p_vk_kit_sync_sem_resolve(sq, p->sem_id, gen);
        if (BS_EVENT_ID_IS_VALID(eid)) {
            ss->vt->event_wait_cpu(ss->sync, eid, p->value, p->timeout_ms ? p->timeout_ms : 5000u);
        }
    } else if (p->op == VK_SEM_CTRL_QUEUE_SIGNAL && ds && ds->vt->queue_signal_event) {
        bs_event_id eid = p_vk_kit_sync_sem_resolve(sq, p->sem_id, gen);
        if (BS_EVENT_ID_IS_VALID(eid)) ds->vt->queue_signal_event(ds->display, p->queue_idx, eid, p->value);
    } else if (p->op == VK_SEM_CTRL_QUEUE_WAIT && ds && ds->vt->queue_wait_event) {
        bs_event_id eid = p_vk_kit_sync_sem_resolve(sq, p->sem_id, gen);
        if (BS_EVENT_ID_IS_VALID(eid)) ds->vt->queue_wait_event(ds->display, p->queue_idx, eid, p->value);
    }
}

uint64_t p_vk_kit_sync_sem_value(const p_vk_kit_sync_t *sq, uint32_t sem_id, uint32_t sem_gen) {
    if (!sq || !sq->deps.sync_svc || !sq->deps.sync_svc->vt->event_value) return 0ull;
    bs_event_id eid = p_vk_kit_sync_sem_resolve(sq, sem_id, sem_gen);
    return BS_EVENT_ID_IS_VALID(eid)
               ? sq->deps.sync_svc->vt->event_value(sq->deps.sync_svc->sync, eid) : 0ull;
}

static int sq_grow_fences(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    p_vk_kit_sync_t *sq = (p_vk_kit_sync_t *)ctx;
    uint8_t  *nu = (uint8_t *)bs_mem_host_calloc(sq->mem, new_cap, sizeof(uint8_t));
    uint8_t  *ns = (uint8_t *)bs_mem_host_calloc(sq->mem, new_cap, sizeof(uint8_t));
    uint64_t *nt = (uint64_t *)bs_mem_host_calloc(sq->mem, new_cap, sizeof(uint64_t));
    if (!nu || !ns || !nt) {
        bs_mem_host_free(sq->mem, nu);
        bs_mem_host_free(sq->mem, ns);
        bs_mem_host_free(sq->mem, nt);
        return 0;
    }
    (void)bs_mem_copy(sq->mem, nu, (uint64_t)new_cap * sizeof(uint8_t),  sq->fence_used, (uint64_t)old_cap * sizeof(uint8_t));
    (void)bs_mem_copy(sq->mem, ns, (uint64_t)new_cap * sizeof(uint8_t),  sq->fence_sig,  (uint64_t)old_cap * sizeof(uint8_t));
    (void)bs_mem_copy(sq->mem, nt, (uint64_t)new_cap * sizeof(uint64_t), sq->fence_tfn,  (uint64_t)old_cap * sizeof(uint64_t));
    bs_mem_host_free(sq->mem, sq->fence_used);
    bs_mem_host_free(sq->mem, sq->fence_sig);
    bs_mem_host_free(sq->mem, sq->fence_tfn);
    sq->fence_used = nu;
    sq->fence_sig  = ns;
    sq->fence_tfn  = nt;
    sq->fence_cap  = new_cap;
    return 1;
}

static int sq_grow_cmdpools(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    p_vk_kit_sync_t *sq = (p_vk_kit_sync_t *)ctx;
    uint8_t *nu = (uint8_t *)bs_mem_host_calloc(sq->mem, new_cap, sizeof(uint8_t));
    if (!nu) return 0;
    (void)bs_mem_copy(sq->mem, nu, (uint64_t)new_cap * sizeof(uint8_t), sq->cmdpool_used, (uint64_t)old_cap * sizeof(uint8_t));
    bs_mem_host_free(sq->mem, sq->cmdpool_used);
    sq->cmdpool_used = nu;
    sq->cmdpool_cap  = new_cap;
    return 1;
}

static int sq_grow_cmdbufs(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    p_vk_kit_sync_t *sq = (p_vk_kit_sync_t *)ctx;
    vk_host_cmdbuf_t *nb = (vk_host_cmdbuf_t *)bs_mem_host_calloc(sq->mem, new_cap, sizeof(vk_host_cmdbuf_t));
    if (!nb) return 0;
    (void)bs_mem_copy(sq->mem, nb, (uint64_t)new_cap * sizeof(vk_host_cmdbuf_t), sq->cmdbufs, (uint64_t)old_cap * sizeof(vk_host_cmdbuf_t));
    bs_mem_host_free(sq->mem, sq->cmdbufs);
    sq->cmdbufs    = nb;
    sq->cmdbuf_cap = new_cap;
    return 1;
}

uint32_t p_vk_kit_sync_fence_create(p_vk_kit_sync_t *sq, uint32_t flags) {
    if (!sq || !sq->fence_used || !sq->fence_pool) return 0u;
    uint32_t fid = vk_id_pool_alloc(sq->fence_pool, sq_grow_fences, sq);
    if (fid > 0u && fid < sq->fence_cap) {
        sq->fence_used[fid] = 1u;
        sq->fence_sig[fid]  = (flags & 1u) ? 1u : 0u;
        sq->fence_tfn[fid]  = 0ull;
    }
    return fid;
}

void p_vk_kit_sync_fence_ctrl(p_vk_kit_sync_t *sq, const vk_fence_ctrl_pkt_t *p,
                        uint64_t host_frame_n, int has_pending_work) {
    if (!sq || !sq->fence_used || !p || p->fence_id == 0u || p->fence_id >= sq->fence_cap) return;
    if (p->op == VK_FENCE_CTRL_DESTROY) {
        if (sq->fence_used[p->fence_id]) {
            sq->fence_used[p->fence_id] = 0u;
            sq->fence_sig[p->fence_id]  = 0u;
            sq->fence_tfn[p->fence_id]  = 0ull;
            vk_id_pool_free(sq->fence_pool, p->fence_id);
        }
    } else if (p->op == VK_FENCE_CTRL_RESET) {
        sq->fence_sig[p->fence_id] = 0u;
        sq->fence_tfn[p->fence_id] = 0ull;
    } else if (p->op == VK_FENCE_CTRL_SIGNAL_NOW) {
        sq->fence_sig[p->fence_id] = 1u;
        sq->fence_tfn[p->fence_id] = 0ull;
    } else if (p->op == VK_FENCE_CTRL_BIND_FRAME) {
        if (p->target_frame_n != 0ull) {
            sq->fence_sig[p->fence_id] = 0u;
            sq->fence_tfn[p->fence_id] = p->target_frame_n;
        } else if (has_pending_work) {
            sq->fence_sig[p->fence_id] = 0u;
            sq->fence_tfn[p->fence_id] = host_frame_n + 1ull;
        } else if (host_frame_n > 0ull) {
            sq->fence_sig[p->fence_id] = 0u;
            sq->fence_tfn[p->fence_id] = host_frame_n;
        } else {
            sq->fence_sig[p->fence_id] = 1u;
            sq->fence_tfn[p->fence_id] = 0ull;
        }
    }
}

int p_vk_kit_sync_fence_needs_commit(const p_vk_kit_sync_t *sq, uint32_t fid, uint64_t host_frame_n) {
    if (!sq || !sq->fence_used || fid == 0u || fid >= sq->fence_cap || !sq->fence_used[fid]) return 0;
    if (sq->fence_sig[fid]) return 0;
    uint64_t tfn = sq->fence_tfn[fid];
    return (tfn > 0ull && tfn > host_frame_n) ? 1 : 0;
}

int p_vk_kit_sync_fence_status(p_vk_kit_sync_t *sq, uint32_t fid, uint64_t completed_fn,
                         uint64_t *out_wait_fn) {
    if (out_wait_fn) *out_wait_fn = 0ull;
    if (!sq || !sq->fence_used || fid == 0u || fid >= sq->fence_cap || !sq->fence_used[fid]) {
        return 1; /* VK_NOT_READY */
    }
    if (sq->fence_sig[fid]) return 0; /* VK_SUCCESS */
    uint64_t tfn = sq->fence_tfn[fid];
    if (tfn > 0ull && completed_fn >= tfn) {
        sq->fence_sig[fid] = 1u;
        return 0;
    }
    if (out_wait_fn) *out_wait_fn = tfn;
    return 1;
}

uint32_t p_vk_kit_sync_cmdpool_create(p_vk_kit_sync_t *sq) {
    if (!sq || !sq->cmdpool_used || !sq->cmdpool_pool) return 0u;
    uint32_t pid = vk_id_pool_alloc(sq->cmdpool_pool, sq_grow_cmdpools, sq);
    if (pid > 0u && pid < sq->cmdpool_cap) {
        sq->cmdpool_used[pid] = 1u;
    }
    return pid;
}

void p_vk_kit_sync_cmdpool_ctrl(p_vk_kit_sync_t *sq, const vk_cmdpool_ctrl_pkt_t *p) {
    if (!sq || !sq->cmdpool_used || !p || p->pool_id == 0u || p->pool_id >= sq->cmdpool_cap) return;
    if (p->op == VK_CMDPOOL_CTRL_RESET && sq->cmdbufs) {
        uint32_t hi = vk_id_pool_high_water(sq->cmdbuf_pool);
        if (hi > sq->cmdbuf_cap) hi = sq->cmdbuf_cap;
        for (uint32_t ci = 1u; ci < hi; ci++) {
            if (sq->cmdbufs[ci].in_use && sq->cmdbufs[ci].pool_id == p->pool_id) {
                sq->cmdbufs[ci].size = 0u;
            }
        }
    } else if (p->op == VK_CMDPOOL_CTRL_DESTROY && sq->cmdpool_used[p->pool_id]) {
        if (sq->cmdbufs) {
            uint32_t hi = vk_id_pool_high_water(sq->cmdbuf_pool);
            if (hi > sq->cmdbuf_cap) hi = sq->cmdbuf_cap;
            for (uint32_t ci = 1u; ci < hi; ci++) {
                if (sq->cmdbufs[ci].in_use && sq->cmdbufs[ci].pool_id == p->pool_id) {
                    bs_mem_host_free(sq->mem, sq->cmdbufs[ci].data);
                    sq->cmdbufs[ci].data    = NULL;
                    sq->cmdbufs[ci].size    = 0u;
                    sq->cmdbufs[ci].cap     = 0u;
                    sq->cmdbufs[ci].pool_id = 0u;
                    sq->cmdbufs[ci].in_use  = 0u;
                    vk_id_pool_free(sq->cmdbuf_pool, ci);
                }
            }
        }
        sq->cmdpool_used[p->pool_id] = 0u;
        vk_id_pool_free(sq->cmdpool_pool, p->pool_id);
    }
}

uint32_t p_vk_kit_sync_cmdbuf_alloc(p_vk_kit_sync_t *sq, uint32_t pool_id) {
    if (!sq || !sq->cmdbufs || !sq->cmdbuf_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(sq->cmdbuf_pool, sq_grow_cmdbufs, sq);
    if (id > 0u && id < sq->cmdbuf_cap) {
        sq->cmdbufs[id].data    = NULL;
        sq->cmdbufs[id].size    = 0u;
        sq->cmdbufs[id].cap     = 0u;
        sq->cmdbufs[id].pool_id = pool_id;
        sq->cmdbufs[id].in_use  = 1u;
    }
    return id;
}

void p_vk_kit_sync_cmdbuf_ctrl(p_vk_kit_sync_t *sq, const vk_cmdbuf_ctrl_pkt_t *p,
                         const uint8_t *chunk_src) {
    if (!sq || !sq->cmdbufs || !p || p->cb_id == 0u || p->cb_id >= sq->cmdbuf_cap ||
        !sq->cmdbufs[p->cb_id].in_use) return;
    vk_host_cmdbuf_t *cb = &sq->cmdbufs[p->cb_id];
    if (p->op == VK_CMDBUF_CTRL_UPLOAD_CHUNK) {
        if (p->flags & 1u) cb->size = 0u;
        if (p->cmd_bytes > 0u && chunk_src) {
            uint32_t need = cb->size + p->cmd_bytes;
            if (need > cb->cap) {
                uint32_t ncap = cb->cap ? cb->cap : 4096u;
                while (ncap < need) {
                    if (ncap >= (1u << 30)) { ncap = need; break; }
                    ncap <<= 1u;
                }
                uint8_t *nd = (uint8_t *)bs_mem_host_realloc(sq->mem, cb->data, (uint64_t)ncap, 16u);
                if (nd) {
                    cb->data = nd;
                    cb->cap  = ncap;
                }
            }
            if (cb->data && need <= cb->cap) {
                (void)bs_mem_copy(sq->mem, cb->data + cb->size, cb->cap - cb->size, chunk_src, p->cmd_bytes);
                cb->size = need;
            }
        }
    } else if (p->op == VK_CMDBUF_CTRL_RESET) {
        cb->size = 0u;
    } else if (p->op == VK_CMDBUF_CTRL_FREE) {
        bs_mem_host_free(sq->mem, cb->data);
        cb->data    = NULL;
        cb->size    = 0u;
        cb->cap     = 0u;
        cb->pool_id = 0u;
        cb->in_use  = 0u;
        vk_id_pool_free(sq->cmdbuf_pool, p->cb_id);
    }
}

int p_vk_kit_sync_cmdbuf_get_bytes(const p_vk_kit_sync_t *sq, uint32_t cb_id,
                             const uint8_t **out_ptr, uint32_t *out_size) {
    if (out_ptr) *out_ptr = NULL;
    if (out_size) *out_size = 0u;
    if (!sq || !sq->cmdbufs || cb_id == 0u || cb_id >= sq->cmdbuf_cap) return 0;
    const vk_host_cmdbuf_t *cb = &sq->cmdbufs[cb_id];
    if (!cb->in_use || !cb->data || cb->size == 0u) return 0;
    if (out_ptr) *out_ptr = cb->data;
    if (out_size) *out_size = cb->size;
    return 1;
}
