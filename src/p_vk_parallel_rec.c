/*
 * Blacksmith/patrons/patron_vk/src/p_vk_parallel_rec.c
 * Layer-2c deep module: Per-thread parallel command-buffer recorder & dedicated
 * ARM64 async FIFO encode worker.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_parallel_rec.h"

#include "bs_forge_services_contract.h"
#include "bs_bellows_futex.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_nibbler.h"
#include "bs_smelter.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_shader_contract.h"
#include "p_vk_cmd_exec.h"
#include "p_vk_cmd_stream.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "p_vk_images.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

#define VK_ASYNC_Q_SLOTS      256u /* power of 2 */
#define VK_ASYNC_INLINE_BYTES 128u

typedef struct vk_async_item {
    uint32_t vk_kind;
    uint32_t in_len;
    uint8_t  is_async_present;
    uint8_t  pad[3];
    uint64_t explicit_fn;
    uint8_t *heap_body;
    uint8_t *uma_copy;
    uint32_t uma_copy_off;
    uint32_t uma_copy_len;
    uint8_t  inline_body[VK_ASYNC_INLINE_BYTES];
} vk_async_item_t;

typedef struct vk_async_q {
    bs_os_thread_t  *thread;
    bs_lock_t        mtx;
    bs_waitword_t    work_ww;
    bs_waitword_t    space_ww;
    bs_waitword_t    drain_ww;
    int              sync_ready;
    int              enabled;
    int              started;
    int              stop;
    int              worker_busy;
    uint32_t         sync_busy;
    uint32_t         active_flag;
    uint32_t         head;
    uint32_t         tail;
    uint32_t         count;
    uint64_t         fn_seq;
    vk_async_item_t *items;
} vk_async_q_t;

struct p_vk_rec_ctx {
    struct bs_core_cmd_enc *enc;
    int                begun;
    int                pass_open;
    uint32_t           queued_pending;
    uint8_t            used_desc_ring_mask;
    bs_buf_id          ib_buf;
    uint32_t           ib_slot;
    uint32_t           ib_gen;
    uint32_t           ib_byte_offset;
    uint32_t           ib_is_u32;
    uint32_t           cur_prim_type;
    uint32_t           cur_cull_mode;
    uint32_t           cur_front_face;
    uint32_t           cur_comp_slot;
    uint32_t           cur_comp_gen;
    uint32_t           cur_comp_wg[3];
    float              vp_x, vp_y, vp_w, vp_h, vp_min_z, vp_max_z;
    uint32_t           sc_x, sc_y, sc_w, sc_h;
    uint8_t            push_buf[256];
    uint32_t           push_len;
};

struct vk_parallel_rec {
    vk_parallel_rec_deps_t d;
    vk_async_q_t           async_q;
    p_vk_rec_ctx_t       *pending_par_recs[64];
    uint32_t               pending_par_cnt;
};

/* ============================================================================
 * Small Shared Helpers
 * ============================================================================ */

static void pr_note_desc_rings(vk_parallel_rec_t *pr, uint8_t ring_mask, uint64_t fn) {
    if (!pr || !pr->d.desc || fn == 0ull || ring_mask == 0u) return;
    for (uint32_t r = 0u; r < 3u; r++) {
        if (ring_mask & (1u << r)) p_vk_descriptors_note_ring_commit(pr->d.desc, r, fn);
    }
}

static struct bs_core_cmd_enc *pr_rec_take_pending(p_vk_rec_ctx_t *r) {
    if (!r) return NULL;
    __atomic_store_n(&r->queued_pending, 0u, __ATOMIC_RELEASE);
    return r->enc;
}

/* ============================================================================
 * Dedicated ARM64 Async FIFO Encode Worker
 * ============================================================================ */

static int pr_work_pred(void *p) {
    const vk_async_q_t *q = (const vk_async_q_t *)p;
    return (__atomic_load_n(&q->count, __ATOMIC_ACQUIRE) > 0u ||
            __atomic_load_n(&q->stop, __ATOMIC_ACQUIRE) != 0) ? 1 : 0;
}

static int pr_space_pred(void *p) {
    const vk_async_q_t *q = (const vk_async_q_t *)p;
    return (__atomic_load_n(&q->count, __ATOMIC_ACQUIRE) < VK_ASYNC_Q_SLOTS ||
            __atomic_load_n(&q->stop, __ATOMIC_ACQUIRE) != 0) ? 1 : 0;
}

static int pr_drain_pred(void *p) {
    const vk_async_q_t *q = (const vk_async_q_t *)p;
    return (__atomic_load_n(&q->active_flag, __ATOMIC_ACQUIRE) == 0u) ? 1 : 0;
}

static void pr_async_worker_main(void *arg) {
    vk_parallel_rec_t *pr = (vk_parallel_rec_t *)arg;
    vk_async_q_t *q = &pr->async_q;
    bs_os_thread_set_qos(BS_OS_QOS_USER_INITIATED, 0);
    bs_lock_lock(&q->mtx);
    for (;;) {
        while (q->count == 0u && !q->stop) {
            q->worker_busy = 0;
            __atomic_store_n(&q->active_flag, 0u, __ATOMIC_RELEASE);
            bs_lock_unlock(&q->mtx);
            bs_waitword_wake_all(&q->drain_ww);
            (void)bs_waitword_wait(&q->work_ww, pr_work_pred, q, BS_FUTEX_INFINITE);
            bs_lock_lock(&q->mtx);
        }
        if (q->stop && q->count == 0u) {
            q->worker_busy = 0;
            __atomic_store_n(&q->active_flag, 0u, __ATOMIC_RELEASE);
            bs_lock_unlock(&q->mtx);
            bs_waitword_wake_all(&q->drain_ww);
            return;
        }
        vk_async_item_t item = q->items[q->head];
        q->items[q->head].heap_body = NULL;
        q->items[q->head].uma_copy  = NULL;
        q->head = (q->head + 1u) & (VK_ASYNC_Q_SLOTS - 1u);
        uint32_t new_cnt = q->count - 1u;
        __atomic_store_n(&q->count, new_cnt, __ATOMIC_RELEASE);
        q->worker_busy = 1;
        __atomic_store_n(&q->active_flag, 1u, __ATOMIC_RELEASE);
        bs_lock_unlock(&q->mtx);
        if (new_cnt == VK_ASYNC_Q_SLOTS - 1u) bs_waitword_wake_all(&q->space_ww);

        uint64_t t0_w = bs_nibbler_station_begin(pr->d.nibbler);
        if (pr->d.lock_state) pr->d.lock_state(pr->d.cb_ctx);
        if (item.is_async_present) {
            if (pr->d.commit_frame) (void)pr->d.commit_frame(pr->d.cb_ctx, 0u, item.explicit_fn);
        } else {
            const void *body = item.heap_body ? (const void *)item.heap_body : (const void *)item.inline_body;
            if (pr->d.set_async_uma_override) {
                pr->d.set_async_uma_override(pr->d.cb_ctx, item.uma_copy, item.uma_copy_off, item.uma_copy_len);
            }
            if (pr->d.on_record) (void)pr->d.on_record(pr->d.cb_ctx, item.vk_kind, body, item.in_len);
            if (pr->d.set_async_uma_override) pr->d.set_async_uma_override(pr->d.cb_ctx, NULL, 0u, 0u);
        }
        if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
        bs_nibbler_station_end(pr->d.nibbler, "subsys.vk", "vk_worker_exec", 4000u, t0_w,
                               item.vk_kind, item.in_len, __func__);
        bs_mem_host_free(NULL, item.heap_body);
        bs_mem_host_free(NULL, item.uma_copy);

        bs_lock_lock(&q->mtx);
    }
}

static int pr_async_ensure_started_locked(vk_parallel_rec_t *pr) {
    vk_async_q_t *q = &pr->async_q;
    if (q->started) return 1;
    if (!q->sync_ready || !q->enabled || q->stop) return 0;
    if (!q->items) {
        q->items = (vk_async_item_t *)bs_mem_host_calloc(NULL, VK_ASYNC_Q_SLOTS, sizeof(vk_async_item_t));
        if (!q->items) return 0;
    }
    q->thread = bs_os_thread_spawn(pr_async_worker_main, pr);
    if (!q->thread) return 0;
    q->started = 1;
    return 1;
}

static int pr_async_extract_uma_ref(uint32_t vk_kind, const void *in_body, uint32_t in_len,
                                    bs_vk_bulk_ref_t *out_ref) {
    if (!in_body || !out_ref) return 0;
    bs_vk_bulk_ref_t r;
    bs_mem_zero(NULL, &r, sizeof(r));
    switch (vk_kind) {
        case VK_KIND_SUBMIT_CMDBUF:
            if (in_len >= sizeof(vk_submit_cmdbuf_pkt_t)) {
                const vk_submit_cmdbuf_pkt_t *p = (const vk_submit_cmdbuf_pkt_t *)in_body;
                if (p->cmd_ref.region_id == 0u && p->cmd_ref.length > 0u) r = p->cmd_ref;
            }
            break;
        case VK_KIND_DS_UPDATE:
            if (in_len >= sizeof(vk_ds_update_pkt_t)) {
                const vk_ds_update_pkt_t *p = (const vk_ds_update_pkt_t *)in_body;
                if (p->data_ref.region_id == 0u && p->data_ref.length > 0u) r = p->data_ref;
            }
            break;
        case VK_KIND_DS_CTRL:
            if (in_len >= sizeof(vk_ds_ctrl_pkt_t)) {
                const vk_ds_ctrl_pkt_t *p = (const vk_ds_ctrl_pkt_t *)in_body;
                if (p->data_ref.region_id == 0u && p->data_ref.length > 0u) r = p->data_ref;
            }
            break;
        case VK_KIND_RP_CTRL:
            if (in_len >= sizeof(vk_rp_ctrl_pkt_t)) {
                const vk_rp_ctrl_pkt_t *p = (const vk_rp_ctrl_pkt_t *)in_body;
                if (p->total_bytes > 0u && p->data_ref.region_id == 0u && p->data_ref.length > 0u) r = p->data_ref;
            }
            break;
        case VK_KIND_CREATE_SHADER:
            if (in_len >= sizeof(vk_create_shader_pkt_t)) {
                const vk_create_shader_pkt_t *p = (const vk_create_shader_pkt_t *)in_body;
                if (p->spv_ref.region_id == 0u && p->spv_ref.length > 0u) r = p->spv_ref;
            }
            break;
        case VK_KIND_CREATE_SHADER_CHUNK:
            if (in_len >= sizeof(vk_create_shader_chunk_pkt_t)) {
                const vk_create_shader_chunk_pkt_t *p = (const vk_create_shader_chunk_pkt_t *)in_body;
                if (p->spv_ref.region_id == 0u && p->spv_ref.length > 0u) r = p->spv_ref;
            }
            break;
        case VK_KIND_CREATE_PIPELINE:
            if (in_len >= sizeof(vk_create_pipeline_pkt_t)) {
                const vk_create_pipeline_pkt_t *p = (const vk_create_pipeline_pkt_t *)in_body;
                if (p->desc_ref.region_id == 0u && p->desc_ref.length > 0u) r = p->desc_ref;
            }
            break;
        case VK_KIND_CMDBUF_CTRL:
            if (in_len >= sizeof(vk_cmdbuf_ctrl_pkt_t)) {
                const vk_cmdbuf_ctrl_pkt_t *p = (const vk_cmdbuf_ctrl_pkt_t *)in_body;
                if (p->op == VK_CMDBUF_CTRL_UPLOAD_CHUNK && p->cmd_bytes > 0u &&
                    p->cmd_ref.region_id == 0u && p->cmd_ref.length > 0u) {
                    r = p->cmd_ref;
                }
            }
            break;
        case VK_KIND_PIPE_CACHE_CTRL:
            if (in_len >= sizeof(vk_pipe_cache_ctrl_pkt_t)) {
                const vk_pipe_cache_ctrl_pkt_t *p = (const vk_pipe_cache_ctrl_pkt_t *)in_body;
                if (p->op == 1u && p->byte_size > 0u &&
                    p->data_ref.region_id == 0u && p->data_ref.length > 0u) {
                    r = p->data_ref;
                }
            }
            break;
        default:
            break;
    }
    if (r.length == 0u) return 0;
    *out_ref = r;
    return 1;
}

static int pr_async_enqueue_locked(vk_parallel_rec_t *pr, uint32_t vk_kind,
                                   const void *in_body, uint32_t in_len,
                                   int is_async_present, uint64_t explicit_fn) {
    vk_async_q_t *q = &pr->async_q;
    uint8_t *heap = NULL;
    if (!is_async_present && in_len > VK_ASYNC_INLINE_BYTES) {
        heap = (uint8_t *)bs_mem_host_alloc(NULL, in_len, 16u);
        if (!heap) return 0;
        if (in_body) bs_mem_copy(NULL, heap, in_len, in_body, in_len);
    }
    uint8_t *uma_copy = NULL;
    uint32_t uma_off = 0u, uma_len = 0u;
    bs_vk_bulk_ref_t uref;
    if (!is_async_present && pr->d.mm && pr_async_extract_uma_ref(vk_kind, in_body, in_len, &uref)) {
        const void *src = p_vk_kit_buffer_uma_ptr(pr->d.mm, uref.offset, uref.length);
        if (src) {
            uma_copy = (uint8_t *)bs_mem_host_alloc(NULL, uref.length, 16u);
            if (!uma_copy) { bs_mem_host_free(NULL, heap); return 0; }
            bs_mem_copy(NULL, uma_copy, uref.length, src, uref.length);
            uma_off = uref.offset;
            uma_len = uref.length;
        }
    }
    if (q->count >= VK_ASYNC_Q_SLOTS && !q->stop) {
        uint64_t t0_sp = bs_nibbler_station_begin(pr->d.nibbler);
        while (q->count >= VK_ASYNC_Q_SLOTS && !q->stop) {
            bs_lock_unlock(&q->mtx);
            (void)bs_waitword_wait(&q->space_ww, pr_space_pred, q, BS_FUTEX_INFINITE);
            bs_lock_lock(&q->mtx);
        }
        bs_nibbler_station_end(pr->d.nibbler, "subsys.vk", "vk_async_q_full", 1000u, t0_sp,
                               vk_kind, in_len, __func__);
    }
    if (q->stop) {
        bs_mem_host_free(NULL, heap);
        bs_mem_host_free(NULL, uma_copy);
        return 0;
    }
    vk_async_item_t *slot = &q->items[q->tail];
    slot->vk_kind          = vk_kind;
    slot->in_len           = in_len;
    slot->is_async_present = (uint8_t)(is_async_present ? 1u : 0u);
    slot->explicit_fn      = explicit_fn;
    slot->heap_body        = heap;
    slot->uma_copy         = uma_copy;
    slot->uma_copy_off     = uma_off;
    slot->uma_copy_len     = uma_len;
    if (!is_async_present && in_len > 0u && in_len <= VK_ASYNC_INLINE_BYTES && in_body) {
        bs_mem_copy(NULL, slot->inline_body, sizeof(slot->inline_body), in_body, in_len);
    }
    q->tail = (q->tail + 1u) & (VK_ASYNC_Q_SLOTS - 1u);
    __atomic_store_n(&q->count, q->count + 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&q->active_flag, 1u, __ATOMIC_RELEASE);
    return 1;
}

static void pr_async_shutdown(vk_parallel_rec_t *pr) {
    vk_async_q_t *q = &pr->async_q;
    if (!q->sync_ready) return;
    int join_it = 0;
    bs_lock_lock(&q->mtx);
    __atomic_store_n(&q->stop, 1, __ATOMIC_RELEASE);
    if (q->started) {
        join_it = 1;
    }
    bs_lock_unlock(&q->mtx);
    bs_waitword_wake_all(&q->work_ww);
    bs_waitword_wake_all(&q->space_ww);
    bs_waitword_wake_all(&q->drain_ww);
    if (join_it) {
        bs_os_thread_join(q->thread);
        q->thread = NULL;
        q->started = 0;
    }
    if (q->items) {
        for (uint32_t i = 0u; i < VK_ASYNC_Q_SLOTS; i++) {
            bs_mem_host_free(NULL, q->items[i].heap_body);
            bs_mem_host_free(NULL, q->items[i].uma_copy);
        }
        bs_mem_host_free(NULL, q->items);
        q->items = NULL;
    }
    q->sync_ready = 0;
}

/* ============================================================================
 * Lifecycle & Async Op Dispatch
 * ============================================================================ */

vk_parallel_rec_t *vk_parallel_rec_create(const vk_parallel_rec_deps_t *deps) {
    if (!deps) return NULL;
    vk_parallel_rec_t *pr = (vk_parallel_rec_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*pr));
    if (!pr) return NULL;
    pr->d                  = *deps;
    pr->async_q.mtx        = (bs_lock_t)BS_LOCK_INIT;
    pr->async_q.work_ww    = (bs_waitword_t)BS_WAITWORD_INIT;
    pr->async_q.space_ww   = (bs_waitword_t)BS_WAITWORD_INIT;
    pr->async_q.drain_ww   = (bs_waitword_t)BS_WAITWORD_INIT;
    pr->async_q.sync_ready = 1;
    pr->async_q.enabled    = deps->async_enabled ? 1 : 0;
    return pr;
}

void vk_parallel_rec_destroy(vk_parallel_rec_t *pr) {
    if (!pr) return;
    pr_async_shutdown(pr);
    vk_parallel_rec_discard_pending(pr);
    bs_mem_host_free(NULL, pr);
}

void vk_parallel_rec_drain_async(vk_parallel_rec_t *pr) {
    if (!pr) return;
    vk_async_q_t *q = &pr->async_q;
    if (__builtin_expect(__atomic_load_n(&q->active_flag, __ATOMIC_ACQUIRE) == 0u, 1)) return;
    if (!q->sync_ready) return;
    uint64_t t0_d = bs_nibbler_station_begin(pr->d.nibbler);
    (void)bs_waitword_wait(&q->drain_ww, pr_drain_pred, q, BS_FUTEX_INFINITE);
    bs_nibbler_station_end(pr->d.nibbler, "subsys.vk", "vk_async_sync_drain", 2000u, t0_d,
                           0u, 1u, __func__);
}

static int pr_mem_ctrl_requires_sync(const void *in_body, uint32_t in_len) {
    _Static_assert(offsetof(vk_mem_ctrl_pkt_t, op) == 0u, "vk_mem_ctrl_pkt_t.op must sit at offset 0");
    if (!in_body || in_len < (uint32_t)sizeof(vk_mem_ctrl_pkt_t)) return 1;
    uint32_t op = 0u;
    (void)bs_mem_copy(NULL, &op, sizeof(op), in_body, sizeof(op));
    /* Only fallible allocations need synchronous BS_FORGE_ERR_NOMEM propagation;
     * BIND_BUF/BIND_IMG/SYNC_BOUND_IMG/DESTROY_MEM stay ordered on the async worker. */
    return (op == VK_MEM_CTRL_CREATE_SHARED || op == VK_MEM_CTRL_CREATE_DEV) ? 1 : 0;
}

int vk_parallel_rec_try_exec_op_async(vk_parallel_rec_t *pr, uint32_t vk_kind,
                                      const void *in_body, uint32_t in_len,
                                      void *out_reply, uint32_t out_cap, uint32_t *out_len) {
    if (!pr) return 0;
    vk_async_q_t *q = &pr->async_q;
    if (!q->sync_ready || !q->enabled || q->stop) return 0;

    /* Path A: Fire-and-forget async submit + ordered follow-up ops while worker active */
    if (out_reply == NULL && out_cap == 0u &&
        vk_kind != VK_KIND_PRESENT && vk_kind != VK_KIND_SUBMIT_QUEUE &&
        (vk_kind != VK_KIND_MEM_CTRL || !pr_mem_ctrl_requires_sync(in_body, in_len))) {
        int want_async = (vk_kind == VK_KIND_SUBMIT_CMDBUF) ||
                         (__atomic_load_n(&q->active_flag, __ATOMIC_ACQUIRE) != 0u);
        if (want_async) {
            bs_lock_lock(&q->mtx);
            int still_want = (q->sync_busy == 0u) &&
                             ((vk_kind == VK_KIND_SUBMIT_CMDBUF) || (q->count > 0u || q->worker_busy));
            if (still_want && pr_async_ensure_started_locked(pr)) {
                if (q->count == 0u && !q->worker_busy && pr->d.get_frame_n) {
                    q->fn_seq = pr->d.get_frame_n(pr->d.cb_ctx);
                }
                int ok = pr_async_enqueue_locked(pr, vk_kind, in_body, in_len, 0, 0ull);
                bs_lock_unlock(&q->mtx);
                if (ok) {
                    bs_waitword_wake_one(&q->work_ww);
                    return 1;
                }
            } else {
                bs_lock_unlock(&q->mtx);
            }
        }
    }

    /* Path B: Zero-stall async Swapchain Present (mode=0) & timeline submit seq query (mode=2, arg1=1) */
    if (vk_kind == VK_KIND_ASK && in_body && in_len >= sizeof(vk_ask_pkt_t) &&
        out_reply && out_cap >= sizeof(vk_ans_sync_pkt_t) &&
        __atomic_load_n(&q->active_flag, __ATOMIC_ACQUIRE) != 0u) {
        const vk_ask_pkt_t *ask = (const vk_ask_pkt_t *)in_body;
        if (ask->query_type == VK_ASK_SYNC_COMMIT &&
            (ask->arg0 == 0u || (ask->arg0 == 2u && ask->arg1 == 1u))) {
            bs_lock_lock(&q->mtx);
            if (q->sync_busy == 0u && (q->count > 0u || q->worker_busy) && q->started && !q->stop) {
                uint64_t committed_fn = 0ull;
                uint64_t wait_fn      = 0ull;
                int      ok           = 1;
                int      enqueued     = 0;
                if (ask->arg0 == 0u) {
                    committed_fn = ++q->fn_seq;
                    wait_fn = pr->d.record_present_wait_fn
                        ? pr->d.record_present_wait_fn(pr->d.cb_ctx, committed_fn, ask->arg1)
                        : committed_fn;
                    ok = pr_async_enqueue_locked(pr, VK_KIND_PRESENT, NULL, 0u, 1, committed_fn);
                    enqueued = ok;
                } else {
                    committed_fn = q->fn_seq;
                    wait_fn      = q->fn_seq + 1ull;
                }
                bs_lock_unlock(&q->mtx);
                if (enqueued) bs_waitword_wake_one(&q->work_ww);
                if (ok) {
                    vk_ans_sync_pkt_t sans;
                    bs_mem_zero(NULL, &sans, sizeof(sans));
                    sans.qid          = ask->qid;
                    sans.committed_fn = committed_fn;
                    sans.wait_fn      = wait_fn;
                    bs_mem_copy(NULL, out_reply, out_cap, &sans, sizeof(sans));
                    if (out_len) *out_len = (uint32_t)sizeof(sans);
                    return 1;
                }
            } else {
                bs_lock_unlock(&q->mtx);
            }
        }
    }
    return 0;
}

int vk_parallel_rec_begin_sync_op(vk_parallel_rec_t *pr) {
    if (!pr) return 0;
    vk_async_q_t *q = &pr->async_q;
    if (q->sync_ready && q->enabled && !q->stop) {
        bs_lock_lock(&q->mtx);
        if (q->count > 0u || q->worker_busy) {
            uint64_t t0_d = bs_nibbler_station_begin(pr->d.nibbler);
            while (q->count > 0u || q->worker_busy) {
                bs_lock_unlock(&q->mtx);
                (void)bs_waitword_wait(&q->drain_ww, pr_drain_pred, q, BS_FUTEX_INFINITE);
                bs_lock_lock(&q->mtx);
            }
            bs_nibbler_station_end(pr->d.nibbler, "subsys.vk", "vk_async_sync_drain", 2000u, t0_d,
                                   q->sync_busy, 0u, __func__);
        }
        q->sync_busy++;
        bs_lock_unlock(&q->mtx);
        return 1;
    }
    vk_parallel_rec_drain_async(pr);
    return 0;
}

void vk_parallel_rec_end_sync_op(vk_parallel_rec_t *pr, int sync_token, uint64_t synced_fn) {
    if (!pr || !sync_token) return;
    vk_async_q_t *q = &pr->async_q;
    bs_lock_lock(&q->mtx);
    if (synced_fn > q->fn_seq) q->fn_seq = synced_fn;
    if (q->sync_busy > 0u) q->sync_busy--;
    bs_lock_unlock(&q->mtx);
}

/* ============================================================================
 * Pending Parallel Encoder Batching & Texture Resolution
 * ============================================================================ */

uint32_t vk_parallel_rec_drain_pending_locked(vk_parallel_rec_t *pr, struct bs_core_cmd_enc **out_encs,
                                              uint32_t max_n, uint8_t *out_ring_mask) {
    if (!pr) return 0u;
    uint32_t n = 0u;
    uint8_t rmask = 0u;
    for (uint32_t i = 0u; i < pr->pending_par_cnt && n < max_n; i++) {
        p_vk_rec_ctx_t *r = pr->pending_par_recs[i];
        pr->pending_par_recs[i] = NULL;
        if (r) {
            rmask |= r->used_desc_ring_mask;
            r->used_desc_ring_mask = 0u;
            struct bs_core_cmd_enc *pe = pr_rec_take_pending(r);
            if (pe) out_encs[n++] = pe;
        }
    }
    pr->pending_par_cnt = 0u;
    if (out_ring_mask) *out_ring_mask |= rmask;
    return n;
}

void vk_parallel_rec_discard_pending(vk_parallel_rec_t *pr) {
    if (!pr) return;
    for (uint32_t i = 0u; i < pr->pending_par_cnt && i < 64u; i++) {
        (void)pr_rec_take_pending(pr->pending_par_recs[i]);
        pr->pending_par_recs[i] = NULL;
    }
    pr->pending_par_cnt = 0u;
}

static void pr_commit_encs(const vk_parallel_rec_t *pr, struct bs_core_cmd_enc *const *encs,
                           uint32_t n, uint64_t frame_n) {
    if (!pr || !pr->d.disp_svc || !pr->d.disp_svc->vt->commit_encoders || n == 0u || n > 65u) return;
    pr->d.disp_svc->vt->commit_encoders(pr->d.disp_svc->display, encs, n, frame_n);
}

static void pr_flush_pending_locked(vk_parallel_rec_t *pr, uint64_t explicit_fn) {
    if (!pr || !pr->d.disp_svc || !pr->d.disp_svc->vt->commit_encoders) return;
    struct bs_core_cmd_enc *encs[65];
    uint8_t rmask = 0u;
    uint32_t n = vk_parallel_rec_drain_pending_locked(pr, encs, 64u, &rmask);
    struct bs_core_cmd_enc *prim = pr->d.take_primary_enc_if_begun ? pr->d.take_primary_enc_if_begun(pr->d.cb_ctx) : NULL;
    if (prim) encs[n++] = prim;
    if (n > 0u) {
        uint64_t fn = pr->d.advance_frame_n ? pr->d.advance_frame_n(pr->d.cb_ctx, explicit_fn) : explicit_fn;
        if (pr->d.desc) {
            rmask |= (uint8_t)(1u << p_vk_descriptors_active_ring(pr->d.desc));
            pr_note_desc_rings(pr, rmask, fn);
        }
        pr_commit_encs(pr, encs, n, fn);
    }
}

uint32_t vk_parallel_rec_resolve_tex(vk_parallel_rec_t *pr, uint32_t vtex_id, uint32_t *out_gen) {
    if (out_gen) *out_gen = 1u;
    if (!pr || vtex_id == 0u || vtex_id == 0xFFFFFFFFu) return vtex_id;
    if (vtex_id >= VK_WIRE_SWAPCHAIN_TEX_BASE && vtex_id < VK_WIRE_SWAPCHAIN_TEX_BASE + 8u) {
        uint32_t rs = VK_INT_RT_OFFSCREEN, rg = 1u;
        if (pr->d.get_rt_target) pr->d.get_rt_target(pr->d.cb_ctx, &rs, &rg);
        if (out_gen) *out_gen = rg ? rg : 1u;
        return rs ? rs : VK_INT_RT_OFFSCREEN;
    }
    if (vtex_id < VK_MAX_HOST_TEX && pr->d.tex) {
        uint32_t ps = 0u, pg = 1u;
        if (p_vk_images_peek_phys_rg_atomic(pr->d.tex, pr->d.rg, vtex_id, &ps, &pg)) {
            if (out_gen) *out_gen = pg;
            return ps;
        }
        if (pr->d.lock_state) pr->d.lock_state(pr->d.cb_ctx);
        uint64_t fn = pr->d.get_frame_n ? pr->d.get_frame_n(pr->d.cb_ctx) : 0ull;
        (void)p_vk_images_demote_memoryless(pr->d.tex, vtex_id);
        p_vk_images_ensure_phys(pr->d.tex, vtex_id, fn);
        vk_tex_info_t ti;
        if (p_vk_images_get_info(pr->d.tex, vtex_id, &ti) && ti.phys_slot != 0u) {
            ps = ti.phys_slot; pg = ti.phys_gen;
        } else {
            uint32_t root = p_vk_images_root_image(pr->d.tex, vtex_id);
            if (root != vtex_id) {
                p_vk_images_ensure_phys(pr->d.tex, root, fn);
                if (p_vk_images_get_info(pr->d.tex, root, &ti)) {
                    ps = ti.phys_slot; pg = ti.phys_gen;
                }
            }
        }
        if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
        if (pr->d.rg && p_vk_images_slot_is_rg_managed(ps)) {
            pr->d.frame->resolve_tex(pr->d.rg, ps, pg, &ps, &pg, NULL);
        }
        if (out_gen) *out_gen = pg ? pg : 1u;
        if (ps != 0u) return ps;
    }
    return vtex_id;
}

/* ============================================================================
 * Per-Thread Parallel Recording Contexts
 * ============================================================================ */

p_vk_rec_ctx_t *vk_parallel_rec_ctx_create(vk_parallel_rec_t *pr) {
    if (!pr || !pr->d.core_cmd || !pr->d.frame || !pr->d.frame->enc_create) return NULL;
    p_vk_rec_ctx_t *r = (p_vk_rec_ctx_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*r));
    if (!r) return NULL;
    r->enc = pr->d.frame->enc_create(pr->d.core_cmd, 0u);
    if (!r->enc) { bs_mem_host_free(NULL, r); return NULL; }
    r->cur_prim_type  = BS_CORE_PRIM_TRIANGLE;
    r->cur_cull_mode  = BS_CORE_CULL_NONE;
    r->cur_front_face = BS_CORE_WINDING_CW;
    r->vp_w = 800.0f; r->vp_h = 600.0f; r->vp_max_z = 1.0f;
    r->sc_w = 800u;   r->sc_h = 600u;
    return r;
}

void vk_parallel_rec_ctx_destroy(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *rec) {
    if (!rec) return;
    if (pr && __atomic_load_n(&rec->queued_pending, __ATOMIC_ACQUIRE)) {
        if (pr->d.lock_state) pr->d.lock_state(pr->d.cb_ctx);
        if (__atomic_load_n(&rec->queued_pending, __ATOMIC_ACQUIRE)) pr_flush_pending_locked(pr, 0ull);
        if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
    }
    if (rec->enc && pr && pr->d.frame && pr->d.frame->enc_destroy) {
        pr->d.frame->enc_destroy(rec->enc);
    }
    bs_mem_host_free(NULL, rec);
}

static int pr_dyn_pass_needs_host(const uint8_t *cmd_bytes, uint32_t start, uint32_t byte_len, int *out_has_draw) {
    int has_draw = 0;
    vk_cmd_iter_t it;
    vk_cmd_iter_init(&it, cmd_bytes, start, byte_len);
    const vk_cmd_hdr_t *sh;
    while ((sh = vk_cmd_iter_next(&it, NULL)) != NULL) {
        if (sh->op == VK_CMD_END_PASS || sh->op == VK_CMD_END_RP_HOST) break;
        if (sh->op == VK_CMD_DRAW || sh->op == VK_CMD_DRAW_INDEXED) has_draw = 1;
        if (sh->op == VK_CMD_BIND_IB && sh->size >= sizeof(vk_cmd_bind_ib_t) &&
            ((const vk_cmd_bind_ib_t *)sh)->index_type == 1000265000u) {
            return 1;
        }
        if (sh->op == VK_CMD_SET_VIEWPORT && sh->size >= sizeof(vk_cmd_viewport_t)) {
            const vk_cmd_viewport_t *v = (const vk_cmd_viewport_t *)sh;
            if ((v->first_vp & ~VK_WIRE_VP_EXACT_COUNT_BIT) != 0u || v->vp_count > 1u) return 1;
        }
        if (sh->op == VK_CMD_SET_SCISSOR && sh->size >= sizeof(vk_cmd_scissor_t)) {
            const vk_cmd_scissor_t *sc = (const vk_cmd_scissor_t *)sh;
            if ((sc->first_sc & ~VK_WIRE_VP_EXACT_COUNT_BIT) != 0u || sc->sc_count > 1u) return 1;
        }
        if (sh->op != VK_CMD_NOP && sh->op != VK_CMD_SET_VIEWPORT &&
            sh->op != VK_CMD_SET_SCISSOR && sh->op != VK_CMD_BIND_VB &&
            sh->op != VK_CMD_BIND_IB && sh->op != VK_CMD_PUSH_CONST &&
            sh->op != VK_CMD_DRAW && sh->op != VK_CMD_DRAW_INDEXED) {
            return 1;
        }
    }
    if (out_has_draw) *out_has_draw = has_draw;
    return 0;
}

static int pr_exec_begin_rendering(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *rec,
                                   const vk_cmd_hdr_t *ch, const uint8_t *cmd_bytes,
                                   uint32_t off, uint32_t byte_len) {
    int has_draw = 0;
    if (pr_dyn_pass_needs_host(cmd_bytes, off + ch->size, byte_len, &has_draw)) return 0;
    if (ch->size < sizeof(vk_cmd_begin_rendering_host_t) || !pr->d.rg) return 1;
    const vk_cmd_begin_rendering_host_t *br = (const vk_cmd_begin_rendering_host_t *)ch;
    if (br->layer_count > 1u || br->view_mask != 0u) return 0;
    uint32_t n_atts = (uint32_t)br->color_count + (uint32_t)(br->has_depth ? 1u : 0u);
    if (ch->size < sizeof(*br) + n_atts * sizeof(vk_wire_dyn_att_t)) return 1;
    const vk_wire_dyn_att_t *atts = (const vk_wire_dyn_att_t *)(cmd_bytes + off + sizeof(*br));
    bs_core_pass_desc_t bp;
    bs_mem_zero(NULL, &bp, sizeof(bp));
    if (br->color_count > 0u) {
        uint32_t cg = 1u;
        bp.color_tex_slot = vk_parallel_rec_resolve_tex(pr, atts[0].tex_slot, &cg);
        bp.color_tex_gen  = cg;
        bp.load_action    = vk_map_load_op_to_core(atts[0].load_op);
        bp.store_action   = vk_map_store_op_to_core(atts[0].store_op);
        bs_mem_copy(NULL, bp.clear_rgba, sizeof(bp.clear_rgba), atts[0].clear_u, 16u);
        if (atts[0].resolve_slot != 0u) {
            uint32_t rg = 1u;
            bp.resolve_tex_slot = vk_parallel_rec_resolve_tex(pr, atts[0].resolve_slot, &rg);
            bp.resolve_tex_gen  = rg;
        }
        uint32_t ec = (br->color_count > 1u) ? (uint32_t)(br->color_count - 1u) : 0u;
        if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
        bp.extra_color_count = ec;
        for (uint32_t ei = 0u; ei < ec; ei++) {
            uint32_t eg = 1u;
            bp.extra_colors[ei].tex_slot     = vk_parallel_rec_resolve_tex(pr, atts[ei + 1u].tex_slot, &eg);
            bp.extra_colors[ei].tex_gen      = eg;
            bp.extra_colors[ei].load_action  = vk_map_load_op_to_core(atts[ei + 1u].load_op);
            bp.extra_colors[ei].store_action = vk_map_store_op_to_core(atts[ei + 1u].store_op);
            bs_mem_copy(NULL, bp.extra_colors[ei].clear_rgba, sizeof(bp.extra_colors[ei].clear_rgba), atts[ei + 1u].clear_u, 16u);
        }
    } else {
        bp.color_tex_slot = 0xFFFFFFFFu;
    }
    if (br->has_depth) {
        const vk_wire_dyn_att_t *da = &atts[br->color_count];
        uint32_t dg = 1u;
        bp.depth_tex_slot     = vk_parallel_rec_resolve_tex(pr, da->tex_slot, &dg);
        bp.depth_tex_gen      = dg;
        bp.depth_load_action  = vk_map_load_op_to_core(da->load_op);
        bp.depth_store_action = vk_map_store_op_to_core(da->store_op);
        bs_mem_copy(NULL, &bp.clear_depth, sizeof(bp.clear_depth), &da->clear_u[0], sizeof(float));
    }
    if (br->area_w > 0u && br->area_h > 0u) {
        rec->sc_x = br->area_x; rec->sc_y = br->area_y;
        rec->sc_w = br->area_w; rec->sc_h = br->area_h;
        rec->vp_x = (float)br->area_x; rec->vp_y = (float)br->area_y;
        rec->vp_w = (float)br->area_w; rec->vp_h = (float)br->area_h;
    }
    if (!has_draw) {
        int has_effect = (bp.color_tex_slot != 0xFFFFFFFFu &&
                          (bp.load_action == BS_CORE_LOAD_CLEAR || bp.resolve_tex_slot != 0u)) ||
                         (bp.depth_tex_slot != 0u && bp.depth_load_action == BS_CORE_LOAD_CLEAR);
        for (uint32_t ei = 0u; !has_effect && ei < bp.extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
            if (bp.extra_colors[ei].load_action == BS_CORE_LOAD_CLEAR) has_effect = 1;
        }
        if (!has_effect) { rec->pass_open = 0; return 1; }
    }
    (void)vk_mtl_emit_pass(pr->d.frame, pr->d.rg, p_vk_images_resolve_id_cb, pr->d.tex, rec->enc, &bp, NULL, (bs_buf_id){ 0ull }, (bs_rate_map_id){ 0ull });
    rec->pass_open = 1;
    return 1;
}

static void pr_emit_vp_sc(const vk_parallel_rec_t *pr, const p_vk_rec_ctx_t *rec) {
    if (!pr->d.frame || !pr->d.frame->enc_set_viewport_scissor) return;
    bs_core_viewport_scissor_t vs = {
        rec->vp_x, rec->vp_y, rec->vp_w, rec->vp_h, rec->vp_min_z, rec->vp_max_z,
        rec->sc_x, rec->sc_y, rec->sc_w, rec->sc_h,
        rec->cur_cull_mode, rec->cur_front_face
    };
    pr->d.frame->enc_set_viewport_scissor(rec->enc, &vs);
}

static int pr_exec_lockfree_draw(const vk_parallel_rec_t *pr, const p_vk_rec_ctx_t *rec,
                                 const vk_cmd_hdr_t *ch) {
    if (rec->cur_prim_type == VK_PRIM_TRIANGLE_FAN) return 0;
    const bs_forge_frame_contract_v1_t *fvt = pr->d.frame;
    if (ch->op == VK_CMD_DRAW) {
        if (ch->size >= sizeof(vk_cmd_draw_t) && fvt && fvt->enc_draw) {
            const vk_cmd_draw_t *d = (const vk_cmd_draw_t *)ch;
            bs_core_draw_t cd = { rec->cur_prim_type, d->first_vertex, d->vertex_count,
                                  d->instance_count ? d->instance_count : 1u, d->first_instance, 0u };
            fvt->enc_draw(rec->enc, &cd);
        }
        return 1;
    }
    if (ch->size >= sizeof(vk_cmd_draw_indexed_t) && pr->d.frame && pr->d.frame->enc_draw_indexed) {
        const vk_cmd_draw_indexed_t *d = (const vk_cmd_draw_indexed_t *)ch;
        uint32_t elem_sz = rec->ib_is_u32 ? 4u : 2u;
        bs_core_draw_indexed_t cd = {
            rec->cur_prim_type, d->index_count,
            rec->ib_is_u32 ? BS_CORE_INDEX_U32 : BS_CORE_INDEX_U16,
            rec->ib_slot, rec->ib_gen, rec->ib_byte_offset + d->first_index * elem_sz,
            d->instance_count ? d->instance_count : 1u, d->vertex_offset, d->first_instance, 0u
        };
        pr->d.frame->enc_draw_indexed(rec->enc, rec->ib_buf, &cd);
    }
    return 1;
}

static void pr_exec_lockfree_dispatch(const vk_parallel_rec_t *pr, const p_vk_rec_ctx_t *rec,
                                      const vk_cmd_dispatch_t *d) {
    if (!pr->d.pipes || !pr->d.frame || !pr->d.frame->enc_dispatch || rec->cur_comp_slot == 0u) return;
    bs_core_dispatch_t cd = {
        rec->cur_comp_slot, rec->cur_comp_gen, d->gx, d->gy, d->gz,
        rec->cur_comp_wg[0] ? rec->cur_comp_wg[0] : 1u,
        rec->cur_comp_wg[1] ? rec->cur_comp_wg[1] : 1u,
        rec->cur_comp_wg[2] ? rec->cur_comp_wg[2] : 1u
    };
    uint32_t oob = 0u;
    bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(pr->d.pipes, &cd, &oob);
    pr->d.frame->enc_dispatch(rec->enc, cid, oob, &cd);
}

static void pr_exec_lockfree_copy_buf(const vk_parallel_rec_t *pr, const p_vk_rec_ctx_t *rec,
                                      const vk_cmd_copy_buf_t *c) {
    uint32_t so = 0u, doff = 0u;
    bs_buf_id sb = p_vk_kit_buffer_resolve_buf_ro(pr->d.mm, c->src_slot, c->src_gen, &so);
    bs_buf_id db = p_vk_kit_buffer_resolve_buf_ro(pr->d.mm, c->dst_slot, c->dst_gen, &doff);
    bs_core_blit_copy_t bl;
    bs_mem_zero(NULL, &bl, sizeof(bl));
    bl.src_slot = c->src_slot; bl.src_gen = c->src_gen;
    bl.dst_slot = c->dst_slot; bl.dst_gen = c->dst_gen;
    bl.src_offset = so + c->src_offset; bl.dst_offset = doff + c->dst_offset;
    bl.byte_size = c->byte_size;
    (void)vk_mtl_emit_blit(pr->d.frame, pr->d.rg, p_vk_images_resolve_id_cb, pr->d.tex, rec->enc, &bl, sb, db);
}

/* Returns 1 if handled lock-free, 0 if caller must hand off tail to host vk_cmd_exec. */
static int pr_exec_lockfree_cmd(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *rec,
                                const vk_cmd_hdr_t *ch, const uint8_t *cmd_bytes,
                                uint32_t off, uint32_t byte_len) {
    const bs_forge_frame_contract_v1_t *fvt = pr->d.frame;
    switch (ch->op) {
        case VK_CMD_NOP:
            return 1;
        case VK_CMD_BEGIN_RENDERING_HOST:
            return pr_exec_begin_rendering(pr, rec, ch, cmd_bytes, off, byte_len);
        case VK_CMD_END_RP_HOST:
        case VK_CMD_END_PASS:
            if (rec->pass_open && pr->d.rg) (void)pr->d.frame->emit_end_pass(pr->d.rg, rec->enc);
            rec->pass_open = 0;
            return 1;
        case VK_CMD_SET_VIEWPORT:
            if (ch->size >= sizeof(vk_cmd_viewport_t)) {
                const vk_cmd_viewport_t *v = (const vk_cmd_viewport_t *)ch;
                if ((v->first_vp & ~VK_WIRE_VP_EXACT_COUNT_BIT) != 0u || v->vp_count > 1u) return 0;
                rec->vp_x = v->x; rec->vp_w = v->w;
                vk_normalize_viewport_y(v->y, v->h_vp, &rec->vp_y, &rec->vp_h, NULL);
                rec->vp_min_z = v->min_z; rec->vp_max_z = v->max_z;
                if (v->sc_w > 0u && v->sc_h > 0u) {
                    rec->sc_x = v->sc_x; rec->sc_y = v->sc_y;
                    rec->sc_w = v->sc_w; rec->sc_h = v->sc_h;
                }
                pr_emit_vp_sc(pr, rec);
            }
            return 1;
        case VK_CMD_SET_SCISSOR:
            if (ch->size >= sizeof(vk_cmd_scissor_t)) {
                const vk_cmd_scissor_t *sc = (const vk_cmd_scissor_t *)ch;
                if ((sc->first_sc & ~VK_WIRE_VP_EXACT_COUNT_BIT) != 0u || sc->sc_count > 1u) return 0;
                vk_clip_signed_scissor(sc->x, sc->y, sc->w, sc->h_sc,
                                       &rec->sc_x, &rec->sc_y, &rec->sc_w, &rec->sc_h);
                pr_emit_vp_sc(pr, rec);
            }
            return 1;
        case VK_CMD_BIND_VB:
            if (ch->size >= sizeof(vk_cmd_bind_vb_t) && pr->d.frame && pr->d.frame->enc_set_arg) {
                const vk_cmd_bind_vb_t *vb = (const vk_cmd_bind_vb_t *)ch;
                uint32_t bo = 0u;
                bs_buf_id bid = p_vk_kit_buffer_resolve_buf_ro(pr->d.mm, vb->slot, vb->gen, &bo);
                bs_core_cmd_arg_ids_t a = {
                    BS_CORE_ARG_BUFFER, p_vk_kit_spirv_vtx_buf_idx(vb->binding),
                    bo + vb->byte_offset, vb->slot, vb->gen, 0u, bid.raw
                };
                pr->d.frame->enc_set_arg(rec->enc, &a);
            }
            return 1;
        case VK_CMD_BIND_IB:
            if (ch->size >= sizeof(vk_cmd_bind_ib_t)) {
                const vk_cmd_bind_ib_t *ib = (const vk_cmd_bind_ib_t *)ch;
                if (ib->index_type == 1000265000u) return 0;
                uint32_t bo = 0u;
                rec->ib_buf         = p_vk_kit_buffer_resolve_buf_ro(pr->d.mm, ib->slot, ib->gen, &bo);
                rec->ib_slot        = ib->slot;
                rec->ib_gen         = ib->gen;
                rec->ib_byte_offset = bo + ib->byte_offset;
                rec->ib_is_u32      = (ib->index_type == 1u) ? 1u : 0u;
            }
            return 1;
        case VK_CMD_PUSH_CONST:
            if (ch->size >= sizeof(vk_cmd_push_const_t)) {
                (void)p_vk_shader_sched_apply_push_const(pr->d.comp, fvt, rec->enc,
                                                   (const vk_cmd_push_const_t *)ch, ch->size,
                                                   rec->push_buf, &rec->push_len);
            }
            return 1;
        case VK_CMD_DRAW:
        case VK_CMD_DRAW_INDEXED:
            return pr_exec_lockfree_draw(pr, rec, ch);
        case VK_CMD_DISPATCH:
            if (ch->size >= sizeof(vk_cmd_dispatch_t)) {
                pr_exec_lockfree_dispatch(pr, rec, (const vk_cmd_dispatch_t *)ch);
            }
            return 1;
        case VK_CMD_COPY_BUF:
            if (ch->size >= sizeof(vk_cmd_copy_buf_t) && pr->d.rg) {
                pr_exec_lockfree_copy_buf(pr, rec, (const vk_cmd_copy_buf_t *)ch);
            }
            return 1;
        case VK_CMD_BARRIER:
            if (pr->d.rg) (void)pr->d.frame->emit_barrier(pr->d.rg, rec->enc);
            return 1;
        default:
            return 0;
    }
}

int vk_parallel_rec_exec_cmdbuf(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *rec,
                                const uint8_t *cmd_bytes, uint32_t byte_len) {
    if (!pr || !rec || !rec->enc || !pr->d.frame || !cmd_bytes || byte_len == 0u) {
        return BS_FORGE_ERR_INVALID;
    }
    vk_parallel_rec_drain_async(pr);
    if (__builtin_expect(__atomic_load_n(&rec->queued_pending, __ATOMIC_ACQUIRE) != 0u, 0)) {
        if (pr->d.lock_state) pr->d.lock_state(pr->d.cb_ctx);
        if (__atomic_load_n(&rec->queued_pending, __ATOMIC_ACQUIRE) != 0u) pr_flush_pending_locked(pr, 0ull);
        if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
    }
    if (!rec->begun && pr->d.frame->enc_begin) {
        pr->d.frame->enc_begin(rec->enc);
        rec->begun = 1;
    }
    uint32_t off = 0u;
    const vk_cmd_hdr_t *ch;
    while ((ch = vk_cmd_stream_peek_at(cmd_bytes, off, byte_len)) != NULL) {
        if (!pr_exec_lockfree_cmd(pr, rec, ch, cmd_bytes, off, byte_len)) {
            if (pr->d.lock_state) pr->d.lock_state(pr->d.cb_ctx);
            vk_cmd_exec_quiesce(pr->d.cmd_exec);
            struct bs_core_cmd_enc *prev = pr->d.swap_active_enc ? pr->d.swap_active_enc(pr->d.cb_ctx, rec->enc) : NULL;
            vk_cmd_exec_reset_handoff_state(pr->d.cmd_exec);
            uint32_t r_before = p_vk_descriptors_active_ring(pr->d.desc);
            vk_cmd_exec_run(pr->d.cmd_exec, cmd_bytes + off, byte_len - off);
            vk_cmd_exec_quiesce(pr->d.cmd_exec);
            uint32_t r_after = p_vk_descriptors_active_ring(pr->d.desc);
            rec->used_desc_ring_mask |= (uint8_t)((1u << r_before) | (1u << r_after));
            if (pr->d.swap_active_enc) (void)pr->d.swap_active_enc(pr->d.cb_ctx, prev);
            if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
            return BS_FORGE_OK;
        }
        off += ch->size;
    }
    return BS_FORGE_OK;
}

static void pr_commit_explicit_locked(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *const *recs,
                                      uint32_t rec_count, uint64_t frame_n) {
    const bs_forge_frame_contract_v1_t *fvt = pr->d.frame;
    if (pr->pending_par_cnt > 0u && pr->pending_par_cnt + rec_count > 64u) {
        pr_flush_pending_locked(pr, 0ull);
    }
    struct bs_core_cmd_enc *encs[65];
    uint8_t rmask = 0u;
    uint32_t n = vk_parallel_rec_drain_pending_locked(pr, encs, 64u, &rmask);
    struct bs_core_cmd_enc *prim = pr->d.take_primary_enc_if_begun ? pr->d.take_primary_enc_if_begun(pr->d.cb_ctx) : NULL;
    if (prim) encs[n++] = prim;
    for (uint32_t i = 0u; i < rec_count && n < 65u; i++) {
        if (!recs[i] || !recs[i]->enc) continue;
        rmask |= recs[i]->used_desc_ring_mask;
        recs[i]->used_desc_ring_mask = 0u;
        if (recs[i]->begun && fvt && fvt->enc_end) {
            fvt->enc_end(recs[i]->enc);
            recs[i]->begun = 0;
        }
        encs[n++] = recs[i]->enc;
    }
    if (pr->d.advance_frame_n) (void)pr->d.advance_frame_n(pr->d.cb_ctx, frame_n);
    if (pr->d.desc) {
        rmask |= (uint8_t)(1u << p_vk_descriptors_active_ring(pr->d.desc));
        pr_note_desc_rings(pr, rmask, frame_n);
    }
    if (n > 0u) pr_commit_encs(pr, encs, n, frame_n);
}

int vk_parallel_rec_commit(vk_parallel_rec_t *pr, p_vk_rec_ctx_t *const *recs,
                           uint32_t rec_count, uint64_t frame_n) {
    if (!pr || !pr->d.core_cmd || !pr->d.frame || !pr->d.disp_svc || !pr->d.disp_svc->vt->commit_encoders ||
        !recs || rec_count == 0u || rec_count > 64u) {
        return BS_FORGE_ERR_INVALID;
    }
    vk_parallel_rec_drain_async(pr);
    const bs_forge_frame_contract_v1_t *fvt = pr->d.frame;
    if (pr->d.lock_state) pr->d.lock_state(pr->d.cb_ctx);
    if (frame_n > 0ull) {
        pr_commit_explicit_locked(pr, recs, rec_count, frame_n);
        if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
        return BS_FORGE_OK;
    }
    int need_flush = (pr->d.has_primary_enc_begun && pr->d.has_primary_enc_begun(pr->d.cb_ctx)) ||
                     (pr->pending_par_cnt + rec_count > 64u);
    if (!need_flush) {
        for (uint32_t i = 0u; i < rec_count; i++) {
            if (recs[i] && __atomic_load_n(&recs[i]->queued_pending, __ATOMIC_ACQUIRE) != 0u) {
                need_flush = 1;
                break;
            }
        }
    }
    if (need_flush) pr_flush_pending_locked(pr, 0ull);
    for (uint32_t i = 0u; i < rec_count; i++) {
        if (!recs[i] || !recs[i]->enc) continue;
        if (recs[i]->begun && fvt->enc_end) {
            fvt->enc_end(recs[i]->enc);
            recs[i]->begun = 0;
        }
        if (pr->pending_par_cnt < 64u) {
            __atomic_store_n(&recs[i]->queued_pending, 1u, __ATOMIC_RELEASE);
            pr->pending_par_recs[pr->pending_par_cnt++] = recs[i];
        }
    }
    if (pr->pending_par_cnt > 0u && pr->d.mark_submits_pending) {
        pr->d.mark_submits_pending(pr->d.cb_ctx);
    }
    if (pr->d.unlock_state) pr->d.unlock_state(pr->d.cb_ctx);
    return BS_FORGE_OK;
}
