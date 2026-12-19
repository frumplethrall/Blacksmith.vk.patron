/*
 * Blacksmith/patrons/vk.patron/src/p_vk_rpc.c
 * Opaque dynamic Guest RPC service ("guest.rpc.vk") and single-owner parallel
 * recording context handle table for vk.patron.
 *
 * 100% pure C23 + Bellows (bs_lock_t, bs_waitword_t, bs_mem_host_*).
 * ZERO mutable globals, ZERO big switches, ZERO Wine/OS headers.
 */
#include "p_vk_rpc.h"
#include "p_vk_contract.h"
#include "bs_abi_guest_rpc.h"
#include "bs_abi_vk_wire.h"
#include "bs_bellows_futex.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"

#include <stddef.h>

#define P_VK_RPC_REC_CAP 256u

typedef struct rpc_rec_slot {
    p_vk_rec_ctx_t *ctx;
    uint32_t        active_uses;
    uint8_t         destroying;
} rpc_rec_slot_t;

struct p_vk_rpc {
    p_vk_rpc_deps_t           d;
    bs_guest_rpc_service_v1_t svc;
    bs_lock_t                 rec_lock;
    bs_waitword_t             rec_ww;
    rpc_rec_slot_t            recs[P_VK_RPC_REC_CAP];
};

/* ---------------- Refcounted Parallel Recorder Handle Table ---------------- */

static int rpc_rec_idle_pred(void *p) {
    const rpc_rec_slot_t *slot = (const rpc_rec_slot_t *)p;
    return (__atomic_load_n(&slot->active_uses, __ATOMIC_ACQUIRE) == 0u) ? 1 : 0;
}

static p_vk_rec_ctx_t *rpc_rec_acquire(p_vk_rpc_t *rpc, uint32_t handle) {
    if (!rpc || handle == 0u || handle >= P_VK_RPC_REC_CAP) return NULL;
    p_vk_rec_ctx_t *r = NULL;
    bs_lock_lock(&rpc->rec_lock);
    rpc_rec_slot_t *slot = &rpc->recs[handle];
    if (slot->ctx && !slot->destroying) {
        __atomic_fetch_add(&slot->active_uses, 1u, __ATOMIC_ACQ_REL);
        r = slot->ctx;
    }
    bs_lock_unlock(&rpc->rec_lock);
    return r;
}

static void rpc_rec_release(p_vk_rpc_t *rpc, uint32_t handle) {
    if (!rpc || handle == 0u || handle >= P_VK_RPC_REC_CAP) return;
    bs_lock_lock(&rpc->rec_lock);
    rpc_rec_slot_t *slot = &rpc->recs[handle];
    if (__atomic_sub_fetch(&slot->active_uses, 1u, __ATOMIC_ACQ_REL) == 0u && slot->destroying) {
        bs_waitword_wake_all(&rpc->rec_ww);
    }
    bs_lock_unlock(&rpc->rec_lock);
}

static void rpc_drain_destroy_recs(p_vk_rpc_t *rpc) {
    if (!rpc || !rpc->d.vk_svc || !rpc->d.vk_svc->rec_ctx_destroy) return;
    p_vk_rec_ctx_t *to_destroy[P_VK_RPC_REC_CAP];
    uint32_t n = 0u;
    bs_lock_lock(&rpc->rec_lock);
    for (uint32_t i = 1u; i < P_VK_RPC_REC_CAP; i++) {
        rpc_rec_slot_t *slot = &rpc->recs[i];
        if (!slot->ctx && !slot->destroying) continue;
        slot->destroying = 1u;
        while (__atomic_load_n(&slot->active_uses, __ATOMIC_ACQUIRE) > 0u) {
            bs_lock_unlock(&rpc->rec_lock);
            (void)bs_waitword_wait(&rpc->rec_ww, rpc_rec_idle_pred, slot, BS_FUTEX_INFINITE);
            bs_lock_lock(&rpc->rec_lock);
        }
        if (slot->ctx) {
            to_destroy[n++] = slot->ctx;
            slot->ctx = NULL;
        }
        slot->destroying = 0u;
    }
    bs_lock_unlock(&rpc->rec_lock);
    for (uint32_t i = 0u; i < n; i++) {
        rpc->d.vk_svc->rec_ctx_destroy(rpc->d.vk_svc->ctx, to_destroy[i]);
    }
}

uint32_t p_vk_rpc_rec_create(p_vk_rpc_t *rpc) {
    if (!rpc || !rpc->d.vk_svc || !rpc->d.vk_svc->rec_ctx_create) return 0u;
    p_vk_rec_ctx_t *r = rpc->d.vk_svc->rec_ctx_create(rpc->d.vk_svc->ctx);
    if (!r) return 0u;
    uint32_t slot = 0u;
    bs_lock_lock(&rpc->rec_lock);
    for (uint32_t i = 1u; i < P_VK_RPC_REC_CAP; i++) {
        if (!rpc->recs[i].ctx && !rpc->recs[i].destroying &&
            __atomic_load_n(&rpc->recs[i].active_uses, __ATOMIC_ACQUIRE) == 0u) {
            rpc->recs[i].ctx = r;
            slot = i;
            break;
        }
    }
    bs_lock_unlock(&rpc->rec_lock);
    if (slot == 0u && rpc->d.vk_svc->rec_ctx_destroy) {
        rpc->d.vk_svc->rec_ctx_destroy(rpc->d.vk_svc->ctx, r);
    }
    return slot;
}

void p_vk_rpc_rec_destroy(p_vk_rpc_t *rpc, uint32_t rec_handle) {
    if (!rpc || rec_handle == 0u || rec_handle >= P_VK_RPC_REC_CAP ||
        !rpc->d.vk_svc || !rpc->d.vk_svc->rec_ctx_destroy) return;
    p_vk_rec_ctx_t *r = NULL;
    bs_lock_lock(&rpc->rec_lock);
    rpc_rec_slot_t *slot = &rpc->recs[rec_handle];
    if (slot->ctx && !slot->destroying) {
        slot->destroying = 1u;
        while (__atomic_load_n(&slot->active_uses, __ATOMIC_ACQUIRE) > 0u) {
            bs_lock_unlock(&rpc->rec_lock);
            (void)bs_waitword_wait(&rpc->rec_ww, rpc_rec_idle_pred, slot, BS_FUTEX_INFINITE);
            bs_lock_lock(&rpc->rec_lock);
        }
        r = slot->ctx;
        slot->ctx        = NULL;
        slot->destroying = 0u;
    }
    bs_lock_unlock(&rpc->rec_lock);
    if (r) rpc->d.vk_svc->rec_ctx_destroy(rpc->d.vk_svc->ctx, r);
}

int p_vk_rpc_rec_exec_parallel(p_vk_rpc_t *rpc, uint32_t rec_handle,
                               const void *cmd_bytes, uint32_t cmd_len) {
    if (!rpc || !rpc->d.vk_svc || !rpc->d.vk_svc->exec_cmdbuf_parallel ||
        !cmd_bytes || cmd_len == 0u) return BS_FORGE_ERR_INVALID;
    p_vk_rec_ctx_t *r = rpc_rec_acquire(rpc, rec_handle);
    if (!r) return BS_FORGE_ERR_INVALID;
    int rc = rpc->d.vk_svc->exec_cmdbuf_parallel(rpc->d.vk_svc->ctx, r,
                                                 (const uint8_t *)cmd_bytes, cmd_len);
    rpc_rec_release(rpc, rec_handle);
    return rc;
}

int p_vk_rpc_rec_commit_parallel(p_vk_rpc_t *rpc, const uint32_t *rec_handles,
                                 uint32_t rec_count, uint64_t frame_n) {
    if (!rpc || !rpc->d.vk_svc || !rpc->d.vk_svc->commit_parallel ||
        !rec_handles || rec_count == 0u || rec_count > VK_RPC_MAX_PAR_RECS) {
        return BS_FORGE_ERR_INVALID;
    }
    p_vk_rec_ctx_t *ptrs[VK_RPC_MAX_PAR_RECS];
    uint32_t acquired[VK_RPC_MAX_PAR_RECS];
    uint32_t n = 0u;
    bs_lock_lock(&rpc->rec_lock);
    for (uint32_t i = 0u; i < rec_count; i++) {
        uint32_t h = rec_handles[i];
        if (h > 0u && h < P_VK_RPC_REC_CAP && rpc->recs[h].ctx && !rpc->recs[h].destroying) {
            __atomic_fetch_add(&rpc->recs[h].active_uses, 1u, __ATOMIC_ACQ_REL);
            ptrs[n]       = rpc->recs[h].ctx;
            acquired[n++] = h;
        }
    }
    bs_lock_unlock(&rpc->rec_lock);
    if (n == 0u) return BS_FORGE_ERR_INVALID;
    int rc = rpc->d.vk_svc->commit_parallel(rpc->d.vk_svc->ctx, ptrs, n, frame_n);
    for (uint32_t i = 0u; i < n; i++) rpc_rec_release(rpc, acquired[i]);
    return rc;
}

/* ---------------- Table-Driven VK_RPC_OP_* Handlers (1001..1008) ---------------- */

typedef int (*rpc_aux_fn_t)(p_vk_rpc_t *rpc,
                            const void *in_buf, uint32_t in_len,
                            void *out_buf, uint32_t out_cap, uint32_t *out_len);

static int rpc_op_rec_create(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                             void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    (void)in_buf;
    (void)in_len;
    if (!out_buf || out_cap < (uint32_t)sizeof(uint32_t)) return BS_FORGE_ERR_INVALID;
    uint32_t h = p_vk_rpc_rec_create(rpc);
    if (h == 0u) return BS_FORGE_ERR_FULL;
    (void)bs_mem_copy(NULL, out_buf, out_cap, &h, sizeof(h));
    if (out_len) *out_len = (uint32_t)sizeof(h);
    return BS_FORGE_OK;
}

static int rpc_op_rec_destroy(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                              void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    (void)out_buf;
    (void)out_cap;
    (void)out_len;
    if (!in_buf || in_len < (uint32_t)sizeof(uint32_t)) return BS_FORGE_ERR_INVALID;
    uint32_t h = 0u;
    (void)bs_mem_copy(NULL, &h, sizeof(h), in_buf, sizeof(h));
    if (h == 0u || h >= P_VK_RPC_REC_CAP) return BS_FORGE_ERR_INVALID;
    p_vk_rpc_rec_destroy(rpc, h);
    return BS_FORGE_OK;
}

static int rpc_op_exec_parallel(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                                void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    (void)out_buf;
    (void)out_cap;
    (void)out_len;
    if (!in_buf || in_len < (uint32_t)sizeof(vk_rpc_exec_parallel_in_t)) return BS_FORGE_ERR_INVALID;
    vk_rpc_exec_parallel_in_t a;
    (void)bs_mem_copy(NULL, &a, sizeof(a), in_buf, sizeof(a));
    if (!a.cmd_ptr || a.cmd_len == 0u) return BS_FORGE_ERR_INVALID;
    return p_vk_rpc_rec_exec_parallel(rpc, a.rec_handle,
                                      (const void *)(uintptr_t)a.cmd_ptr, a.cmd_len);
}

static int rpc_op_commit_parallel(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                                  void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    (void)out_buf;
    (void)out_cap;
    (void)out_len;
    if (!in_buf || in_len < (uint32_t)sizeof(vk_rpc_commit_parallel_in_t)) {
        return BS_FORGE_ERR_INVALID;
    }
    vk_rpc_commit_parallel_in_t a;
    (void)bs_mem_copy(NULL, &a, sizeof(a), in_buf, sizeof(a));
    return p_vk_rpc_rec_commit_parallel(rpc, a.rec_handles, a.rec_count, a.frame_n);
}

static int rpc_op_map_buf_uma(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                              void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    if (!in_buf || in_len < (uint32_t)sizeof(uint32_t) ||
        !out_buf || out_cap < (uint32_t)sizeof(vk_rpc_map_uma_out_t) ||
        !rpc->d.vk_svc->map_buffer_uma) {
        return BS_FORGE_ERR_INVALID;
    }
    uint32_t vbuf_id = 0u;
    (void)bs_mem_copy(NULL, &vbuf_id, sizeof(vbuf_id), in_buf, sizeof(vbuf_id));
    uint64_t bsz = 0ull;
    void *p = rpc->d.vk_svc->map_buffer_uma(rpc->d.vk_svc->ctx, vbuf_id, &bsz);
    vk_rpc_map_uma_out_t out = { (uint64_t)(uintptr_t)p, bsz };
    (void)bs_mem_copy(NULL, out_buf, out_cap, &out, sizeof(out));
    if (out_len) *out_len = (uint32_t)sizeof(out);
    return p ? BS_FORGE_OK : BS_FORGE_ERR_NOENT;
}

static int rpc_op_map_mem_uma(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                              void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    if (!in_buf || in_len < (uint32_t)sizeof(uint32_t) ||
        !out_buf || out_cap < (uint32_t)sizeof(vk_rpc_map_uma_out_t) ||
        !rpc->d.vk_svc->map_mem_uma) {
        return BS_FORGE_ERR_INVALID;
    }
    uint32_t mem_id = 0u;
    (void)bs_mem_copy(NULL, &mem_id, sizeof(mem_id), in_buf, sizeof(mem_id));
    uint64_t bsz = 0ull;
    void *p = rpc->d.vk_svc->map_mem_uma(rpc->d.vk_svc->ctx, mem_id, &bsz);
    vk_rpc_map_uma_out_t out = { (uint64_t)(uintptr_t)p, bsz };
    (void)bs_mem_copy(NULL, out_buf, out_cap, &out, sizeof(out));
    if (out_len) *out_len = (uint32_t)sizeof(out);
    return p ? BS_FORGE_OK : BS_FORGE_ERR_NOENT;
}

static int rpc_op_readback_tex(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                               void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    (void)out_buf;
    (void)out_cap;
    (void)out_len;
    if (!in_buf || in_len < (uint32_t)sizeof(vk_rpc_readback_tex_in_t) ||
        !rpc->d.frame || !rpc->d.frame->readback_texture || !rpc->d.core_cmd) {
        return BS_FORGE_ERR_INVALID;
    }
    vk_rpc_readback_tex_in_t a;
    (void)bs_mem_copy(NULL, &a, sizeof(a), in_buf, sizeof(a));
    if (!a.dst_ptr) return BS_FORGE_ERR_INVALID;
    bs_tex_id tid = rpc->d.vk_svc->resolve_tex_id
                        ? rpc->d.vk_svc->resolve_tex_id(rpc->d.vk_svc->ctx, a.vtex_id)
                        : (bs_tex_id){ 0ull };
    int rc = rpc->d.frame->readback_texture(rpc->d.core_cmd, tid, 0u, a.vtex_id, 0u,
                                            a.width, a.height, a.bytes_per_row,
                                            (void *)(uintptr_t)a.dst_ptr, a.byte_size);
    return (rc == BS_CORE_OK) ? BS_FORGE_OK : BS_FORGE_ERR_INVALID;
}

static int rpc_op_flush_compiles(p_vk_rpc_t *rpc, const void *in_buf, uint32_t in_len,
                                 void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    (void)in_buf;
    (void)in_len;
    (void)out_buf;
    (void)out_cap;
    (void)out_len;
    if (!rpc->d.vk_svc->flush_compiles) return BS_FORGE_ERR_NOENT;
    rpc->d.vk_svc->flush_compiles(rpc->d.vk_svc->ctx);
    return BS_FORGE_OK;
}

static constexpr uint32_t kRpcAuxBase = VK_RPC_OP_REC_CREATE;
static constexpr uint32_t kRpcAuxCap  = (VK_RPC_OP_FLUSH_COMPILES - VK_RPC_OP_REC_CREATE) + 1u;

static const rpc_aux_fn_t kRpcAuxOps[8] = {
    [VK_RPC_OP_REC_CREATE      - kRpcAuxBase] = rpc_op_rec_create,
    [VK_RPC_OP_REC_DESTROY     - kRpcAuxBase] = rpc_op_rec_destroy,
    [VK_RPC_OP_EXEC_PARALLEL   - kRpcAuxBase] = rpc_op_exec_parallel,
    [VK_RPC_OP_COMMIT_PARALLEL - kRpcAuxBase] = rpc_op_commit_parallel,
    [VK_RPC_OP_MAP_BUF_UMA     - kRpcAuxBase] = rpc_op_map_buf_uma,
    [VK_RPC_OP_MAP_MEM_UMA     - kRpcAuxBase] = rpc_op_map_mem_uma,
    [VK_RPC_OP_READBACK_TEX    - kRpcAuxBase] = rpc_op_readback_tex,
    [VK_RPC_OP_FLUSH_COMPILES  - kRpcAuxBase] = rpc_op_flush_compiles,
};
_Static_assert(sizeof(kRpcAuxOps) / sizeof(kRpcAuxOps[0]) == kRpcAuxCap,
               "kRpcAuxOps table size mismatch");

static int rpc_dispatch_call(void *ctx, uint32_t sub_op,
                             const void *in_buf, uint32_t in_len,
                             void *out_buf, uint32_t out_cap, uint32_t *out_len) {
    p_vk_rpc_t *rpc = (p_vk_rpc_t *)ctx;
    if (out_len) *out_len = 0u;
    if (!rpc || !rpc->d.vk_svc) return BS_FORGE_ERR_INVALID;

    if (sub_op >= VK_KIND_CREATE_SWAPCHAIN && sub_op <= VK_KIND_CREATE_RT_PIPE) {
        if (!rpc->d.vk_svc->exec_op) return BS_FORGE_ERR_NOENT;
        return rpc->d.vk_svc->exec_op(rpc->d.vk_svc->ctx, sub_op,
                                      in_buf, in_len, out_buf, out_cap, out_len);
    }

    uint32_t idx = sub_op - kRpcAuxBase;
    if (sub_op >= kRpcAuxBase && idx < kRpcAuxCap && kRpcAuxOps[idx]) {
        return kRpcAuxOps[idx](rpc, in_buf, in_len, out_buf, out_cap, out_len);
    }
    return BS_FORGE_ERR_INVALID;
}

/* ---------------- Lifecycle ---------------- */

p_vk_rpc_t *p_vk_rpc_create(const p_vk_rpc_deps_t *deps) {
    if (!deps || !deps->vk_svc) return NULL;
    p_vk_rpc_t *rpc = (p_vk_rpc_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*rpc));
    if (!rpc) return NULL;
    rpc->d        = *deps;
    rpc->rec_lock = (bs_lock_t)BS_LOCK_INIT;
    rpc->rec_ww   = (bs_waitword_t)BS_WAITWORD_INIT;
    rpc->svc      = (bs_guest_rpc_service_v1_t){
        (uint32_t)sizeof(bs_guest_rpc_service_v1_t),
        BS_GUEST_RPC_ABI_V1,
        rpc,
        rpc_dispatch_call,
        NULL,
    };
    return rpc;
}

void p_vk_rpc_destroy(p_vk_rpc_t *rpc) {
    if (!rpc) return;
    rpc_drain_destroy_recs(rpc);
    bs_mem_host_free(NULL, rpc);
}

const bs_guest_rpc_service_v1_t *p_vk_rpc_service(p_vk_rpc_t *rpc) {
    return rpc ? &rpc->svc : NULL;
}
