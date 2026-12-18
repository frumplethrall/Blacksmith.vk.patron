/*
 * Blacksmith/patrons/patron_vk/src/p_vk_khronos.c
 * Opaque borrowed Khronos Vulkan 1.4 dispatch bridge for patron_vk ("vk.v1").
 *
 * 100% pure C23 + Bellows (bs_os_dl_*, bs_mem_host_*, bs_lock_t, bs_waitword_t).
 * ZERO Wine headers/symbols, ZERO direct OS calls, ZERO mutable globals.
 */
#include "p_vk_khronos.h"
#include "p_vk_contract.h"
#include "bs_abi_vk_wire.h"
#include "bs_bellows_futex.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_forge_window_contract.h"
#include "bs_nibbler.h"

#include <stddef.h>

#define P_VK_KH_REC_CAP       256u
#define P_VK_KH_MAX_PAR_RECS  64u
#define P_VK_KH_UMA_DEFAULT_B (64u * 1024u * 1024u)
#define P_VK_KH_UMA_MIN_B     (4u * 1024u * 1024u)

typedef const bs_vk_khronos_factory_v1_t *(*kh_get_factory_fn_t)(void);

typedef struct kh_rec_slot {
    p_vk_rec_ctx_t *ctx;
    uint32_t        active_uses;
    uint8_t         destroying;
} kh_rec_slot_t;

struct p_vk_khronos {
    p_vk_khronos_deps_t               d;
    bs_lock_t                         lock;
    bs_lock_t                         rec_lock;
    bs_waitword_t                     rec_ww;
    kh_rec_slot_t                     recs[P_VK_KH_REC_CAP];

    const uint8_t                    *ext_uma_base;
    uint32_t                          ext_uma_bytes;
    uint8_t                          *owned_uma_base;
    uint32_t                          owned_uma_bytes;
    uint8_t                           setting_owned_uma;

    bs_os_dl_t                       *dl;
    const bs_vk_khronos_factory_v1_t *dl_factory;
    const bs_vk_khronos_factory_v1_t *injected_factory;
    bs_vk_borrowed_backend_v1_t       backend;
};

static int kh_rec_idle_pred(void *p) {
    const kh_rec_slot_t *slot = (const kh_rec_slot_t *)p;
    return (__atomic_load_n(&slot->active_uses, __ATOMIC_ACQUIRE) == 0u) ? 1 : 0;
}

static p_vk_rec_ctx_t *kh_rec_acquire(p_vk_khronos_t *kh, uint32_t handle) {
    if (!kh || handle == 0u || handle >= P_VK_KH_REC_CAP) return NULL;
    p_vk_rec_ctx_t *r = NULL;
    bs_lock_lock(&kh->rec_lock);
    kh_rec_slot_t *slot = &kh->recs[handle];
    if (slot->ctx && !slot->destroying) {
        __atomic_fetch_add(&slot->active_uses, 1u, __ATOMIC_ACQ_REL);
        r = slot->ctx;
    }
    bs_lock_unlock(&kh->rec_lock);
    return r;
}

static void kh_rec_release(p_vk_khronos_t *kh, uint32_t handle) {
    if (!kh || handle == 0u || handle >= P_VK_KH_REC_CAP) return;
    bs_lock_lock(&kh->rec_lock);
    kh_rec_slot_t *slot = &kh->recs[handle];
    if (__atomic_sub_fetch(&slot->active_uses, 1u, __ATOMIC_ACQ_REL) == 0u && slot->destroying) {
        bs_waitword_wake_all(&kh->rec_ww);
    }
    bs_lock_unlock(&kh->rec_lock);
}

static void kh_drain_destroy_recs(p_vk_khronos_t *kh) {
    if (!kh || !kh->d.vk_svc || !kh->d.vk_svc->rec_ctx_destroy) return;
    p_vk_rec_ctx_t *to_destroy[P_VK_KH_REC_CAP];
    uint32_t n = 0u;
    bs_lock_lock(&kh->rec_lock);
    for (uint32_t i = 1u; i < P_VK_KH_REC_CAP; i++) {
        kh_rec_slot_t *slot = &kh->recs[i];
        if (!slot->ctx && !slot->destroying) continue;
        slot->destroying = 1u;
        while (__atomic_load_n(&slot->active_uses, __ATOMIC_ACQUIRE) > 0u) {
            bs_lock_unlock(&kh->rec_lock);
            (void)bs_waitword_wait(&kh->rec_ww, kh_rec_idle_pred, slot, BS_FUTEX_INFINITE);
            bs_lock_lock(&kh->rec_lock);
        }
        if (slot->ctx) {
            to_destroy[n++] = slot->ctx;
            slot->ctx = NULL;
        }
        slot->destroying = 0u;
    }
    bs_lock_unlock(&kh->rec_lock);
    for (uint32_t i = 0u; i < n; i++) {
        kh->d.vk_svc->rec_ctx_destroy(kh->d.vk_svc->ctx, to_destroy[i]);
    }
}

static int kh_be_get_uma_pool(void *ctx, uint8_t **out_base, uint32_t *out_bytes) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || !out_base || !out_bytes || !kh->d.vk_svc) return -1;
    *out_base = NULL;
    *out_bytes = 0u;
    bs_lock_lock(&kh->lock);
    if (kh->ext_uma_base && kh->ext_uma_bytes >= P_VK_KH_UMA_MIN_B) {
        *out_base  = (uint8_t *)(uintptr_t)kh->ext_uma_base;
        *out_bytes = kh->ext_uma_bytes;
        bs_lock_unlock(&kh->lock);
        return 0;
    }
    if (!kh->owned_uma_base) {
        uint8_t *buf = (uint8_t *)bs_mem_host_alloc(NULL, P_VK_KH_UMA_DEFAULT_B, 16384u);
        if (!buf) {
            bs_lock_unlock(&kh->lock);
            return -1;
        }
        kh->owned_uma_base    = buf;
        kh->owned_uma_bytes   = P_VK_KH_UMA_DEFAULT_B;
        kh->setting_owned_uma = 1u;
        bs_lock_unlock(&kh->lock);
        if (kh->d.vk_svc->set_uma_pool) {
            kh->d.vk_svc->set_uma_pool(kh->d.vk_svc->ctx, buf, P_VK_KH_UMA_DEFAULT_B);
        }
        bs_lock_lock(&kh->lock);
        kh->setting_owned_uma = 0u;
    }
    *out_base  = kh->owned_uma_base;
    *out_bytes = kh->owned_uma_bytes;
    bs_lock_unlock(&kh->lock);
    return (*out_base != NULL) ? 0 : -1;
}

static int kh_be_exec_op(void *ctx, uint32_t vk_kind, const void *in_body, uint32_t in_len,
                         void *out_reply, uint32_t out_cap, uint32_t *out_len) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.vk_svc || !kh->d.vk_svc->exec_op) return -1;
    int rc = kh->d.vk_svc->exec_op(kh->d.vk_svc->ctx, vk_kind, in_body, in_len,
                                   out_reply, out_cap, out_len);
    return (rc == BS_FORGE_OK) ? 0 : -1;
}

static void *kh_be_map_mem_uma(void *ctx, uint32_t mem_id, uint64_t *out_byte_size) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    return (kh && kh->d.vk_svc && kh->d.vk_svc->map_mem_uma)
        ? kh->d.vk_svc->map_mem_uma(kh->d.vk_svc->ctx, mem_id, out_byte_size) : NULL;
}

static void *kh_be_map_buf_uma(void *ctx, uint32_t vbuf_id, uint64_t *out_byte_size) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    return (kh && kh->d.vk_svc && kh->d.vk_svc->map_buffer_uma)
        ? kh->d.vk_svc->map_buffer_uma(kh->d.vk_svc->ctx, vbuf_id, out_byte_size) : NULL;
}

static uint32_t kh_be_rec_create(void *ctx) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.vk_svc || !kh->d.vk_svc->rec_ctx_create) return 0u;
    p_vk_rec_ctx_t *r = kh->d.vk_svc->rec_ctx_create(kh->d.vk_svc->ctx);
    if (!r) return 0u;
    uint32_t slot = 0u;
    bs_lock_lock(&kh->rec_lock);
    for (uint32_t i = 1u; i < P_VK_KH_REC_CAP; i++) {
        if (!kh->recs[i].ctx && !kh->recs[i].destroying &&
            __atomic_load_n(&kh->recs[i].active_uses, __ATOMIC_ACQUIRE) == 0u) {
            kh->recs[i].ctx = r;
            slot = i;
            break;
        }
    }
    bs_lock_unlock(&kh->rec_lock);
    if (slot == 0u && kh->d.vk_svc->rec_ctx_destroy) {
        kh->d.vk_svc->rec_ctx_destroy(kh->d.vk_svc->ctx, r);
    }
    return slot;
}

static void kh_be_rec_destroy(void *ctx, uint32_t rec_handle) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || rec_handle == 0u || rec_handle >= P_VK_KH_REC_CAP ||
        !kh->d.vk_svc || !kh->d.vk_svc->rec_ctx_destroy) return;
    p_vk_rec_ctx_t *r = NULL;
    bs_lock_lock(&kh->rec_lock);
    kh_rec_slot_t *slot = &kh->recs[rec_handle];
    if (slot->ctx && !slot->destroying) {
        slot->destroying = 1u;
        while (__atomic_load_n(&slot->active_uses, __ATOMIC_ACQUIRE) > 0u) {
            bs_lock_unlock(&kh->rec_lock);
            (void)bs_waitword_wait(&kh->rec_ww, kh_rec_idle_pred, slot, BS_FUTEX_INFINITE);
            bs_lock_lock(&kh->rec_lock);
        }
        r = slot->ctx;
        slot->ctx        = NULL;
        slot->destroying = 0u;
    }
    bs_lock_unlock(&kh->rec_lock);
    if (r) kh->d.vk_svc->rec_ctx_destroy(kh->d.vk_svc->ctx, r);
}

static int kh_be_exec_parallel(void *ctx, uint32_t rec_handle,
                               const void *cmd_bytes, uint32_t cmd_len) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.vk_svc || !kh->d.vk_svc->exec_cmdbuf_parallel ||
        !cmd_bytes || cmd_len == 0u) return -1;
    p_vk_rec_ctx_t *r = kh_rec_acquire(kh, rec_handle);
    if (!r) return -1;
    int rc = kh->d.vk_svc->exec_cmdbuf_parallel(kh->d.vk_svc->ctx, r,
                                                (const uint8_t *)cmd_bytes, cmd_len);
    kh_rec_release(kh, rec_handle);
    return (rc == BS_FORGE_OK) ? 0 : -1;
}

static int kh_be_commit_parallel(void *ctx, const uint32_t *rec_handles,
                                 uint32_t rec_count, uint64_t frame_n) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.vk_svc || !kh->d.vk_svc->commit_parallel ||
        !rec_handles || rec_count == 0u || rec_count > P_VK_KH_MAX_PAR_RECS) return -1;
    p_vk_rec_ctx_t *ptrs[P_VK_KH_MAX_PAR_RECS];
    uint32_t acquired[P_VK_KH_MAX_PAR_RECS];
    uint32_t n = 0u;
    bs_lock_lock(&kh->rec_lock);
    for (uint32_t i = 0u; i < rec_count; i++) {
        uint32_t h = rec_handles[i];
        if (h > 0u && h < P_VK_KH_REC_CAP && kh->recs[h].ctx && !kh->recs[h].destroying) {
            __atomic_fetch_add(&kh->recs[h].active_uses, 1u, __ATOMIC_ACQ_REL);
            ptrs[n] = kh->recs[h].ctx;
            acquired[n++] = h;
        }
    }
    bs_lock_unlock(&kh->rec_lock);
    if (n == 0u) return -1;
    int rc = kh->d.vk_svc->commit_parallel(kh->d.vk_svc->ctx, ptrs, n, frame_n);
    for (uint32_t i = 0u; i < n; i++) kh_rec_release(kh, acquired[i]);
    return (rc == BS_FORGE_OK) ? 0 : -1;
}

static uint64_t kh_be_done_frame(void *ctx) {
    const p_vk_khronos_t *kh = (const p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.sync_svc || !kh->d.sync_svc->vt || !kh->d.sync_svc->vt->poll_done) return 0ull;
    return kh->d.sync_svc->vt->poll_done(kh->d.sync_svc->sync);
}

static int kh_be_wait_frame(void *ctx, uint64_t target_frame_n, uint32_t timeout_ms) {
    const p_vk_khronos_t *kh = (const p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.sync_svc || !kh->d.sync_svc->vt) return -1;
    uint32_t ms = timeout_ms ? timeout_ms : 5000u;
    uint64_t done_n = bs_forge_sync_wait_frame_done(kh->d.sync_svc->sync,
                                                    kh->d.sync_svc->vt, target_frame_n, ms);
    return (target_frame_n == 0ull || done_n >= target_frame_n) ? 0 : -1;
}

static void kh_be_wait_idle(void *ctx, uint32_t timeout_ms) {
    const p_vk_khronos_t *kh = (const p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.sync_svc || !kh->d.sync_svc->vt || !kh->d.sync_svc->vt->wait_idle) return;
    (void)kh->d.sync_svc->vt->wait_idle(kh->d.sync_svc->sync, timeout_ms ? timeout_ms : 5000u);
}

static uint32_t kh_be_is_windowed(void *ctx) {
    const p_vk_khronos_t *kh = (const p_vk_khronos_t *)ctx;
    if (!kh || !kh->d.win_svc || !kh->d.win_svc->has_window) return 0u;
    return kh->d.win_svc->has_window(kh->d.win_svc->ctx) ? 1u : 0u;
}

static int kh_factory_valid(const bs_vk_khronos_factory_v1_t *fac) {
    return (fac && fac->size >= (uint32_t)sizeof(*fac) &&
            fac->abi_version == BS_VK_BORROWED_ABI_V1 &&
            fac->get_instance_proc_addr && fac->create_borrowed_instance &&
            fac->create_host_surface) ? 1 : 0;
}

static const bs_vk_khronos_factory_v1_t *kh_try_load_path(p_vk_khronos_t *kh, const char *path) {
    if (!path || !path[0]) return NULL;
    bs_os_dl_t *dl = bs_os_dl_open(path);
    if (!dl) return NULL;
    kh_get_factory_fn_t get_fn = (kh_get_factory_fn_t)bs_os_dl_sym(dl, BS_VK_KHRONOS_FACTORY_SYM);
    const bs_vk_khronos_factory_v1_t *fac = get_fn ? get_fn() : NULL;
    if (!kh_factory_valid(fac)) {
        bs_os_dl_close(dl);
        return NULL;
    }
    kh->dl         = dl;
    kh->dl_factory = fac;
    return fac;
}

static const bs_vk_khronos_factory_v1_t *kh_ensure_factory_locked(p_vk_khronos_t *kh) {
    if (kh_factory_valid(kh->injected_factory)) return kh->injected_factory;
    if (kh_factory_valid(kh->dl_factory)) return kh->dl_factory;
    static const char *const kCandPaths[] = {
        "@rpath/blacksmith_vk_khronos.bsmith",
        "build/blacksmith_vk_khronos.bsmith",
        "blacksmith_vk_khronos.bsmith",
        "/Applications/Blacksmith/SDK/lib/blacksmith_vk_khronos.bsmith",
        "/Applications/Blacksmith/Runtime/bin/blacksmith_vk_khronos.bsmith",
        "/Applications/Blacksmith/Blacksmith.app/Contents/Resources/runtime/bin/blacksmith_vk_khronos.bsmith",
    };
    const char *env_p = bs_forge_env_path("BLACKSMITH_VK_KHRONOS_LIB");
    if (env_p) {
        const bs_vk_khronos_factory_v1_t *fac = kh_try_load_path(kh, env_p);
        if (fac) return fac;
    }
    const size_t n = sizeof(kCandPaths) / sizeof(kCandPaths[0]);
    for (size_t i = 0u; i < n; i++) {
        const bs_vk_khronos_factory_v1_t *fac = kh_try_load_path(kh, kCandPaths[i]);
        if (fac) return fac;
    }
    bs_nibbler_fault(kh->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "khronos_bridge_missing",
                     __func__, 0u, 0u, BS_NIB_FMT_U32, "err", 1u);
    return NULL;
}

static int kh_bridge_create_instance(void *bridge_ctx, const void *vk_ci_or_null,
                                     void **out_vk_instance) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)bridge_ctx;
    if (!kh || !out_vk_instance) return -3; /* VK_ERROR_INITIALIZATION_FAILED */
    bs_lock_lock(&kh->lock);
    const bs_vk_khronos_factory_v1_t *fac = kh_ensure_factory_locked(kh);
    bs_vk_borrowed_backend_v1_t be = kh->backend;
    bs_lock_unlock(&kh->lock);
    if (!fac) return -3;
    return fac->create_borrowed_instance(&be, vk_ci_or_null, out_vk_instance);
}

static int kh_bridge_create_host_surface(void *bridge_ctx, void *vk_instance,
                                         void **out_vk_surface) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)bridge_ctx;
    if (!kh || !vk_instance || !out_vk_surface) return -3;
    bs_lock_lock(&kh->lock);
    const bs_vk_khronos_factory_v1_t *fac = kh_ensure_factory_locked(kh);
    bs_lock_unlock(&kh->lock);
    if (!fac) return -3;
    return fac->create_host_surface(vk_instance, out_vk_surface);
}

p_vk_khronos_t *p_vk_khronos_create(const p_vk_khronos_deps_t *deps) {
    if (!deps || !deps->vk_svc) return NULL;
    p_vk_khronos_t *kh = (p_vk_khronos_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*kh));
    if (!kh) return NULL;
    kh->d        = *deps;
    kh->lock     = (bs_lock_t)BS_LOCK_INIT;
    kh->rec_lock = (bs_lock_t)BS_LOCK_INIT;
    kh->rec_ww   = (bs_waitword_t)BS_WAITWORD_INIT;
    kh->backend  = (bs_vk_borrowed_backend_v1_t){
        (uint32_t)sizeof(bs_vk_borrowed_backend_v1_t), BS_VK_BORROWED_ABI_V1, kh,
        kh_be_get_uma_pool, kh_be_exec_op, kh_be_map_mem_uma, kh_be_map_buf_uma,
        kh_be_rec_create, kh_be_rec_destroy, kh_be_exec_parallel, kh_be_commit_parallel,
        kh_be_done_frame, kh_be_wait_frame, kh_be_wait_idle, kh_be_is_windowed
    };
    return kh;
}

void p_vk_khronos_destroy(p_vk_khronos_t *kh) {
    if (!kh) return;
    kh_drain_destroy_recs(kh);
    uint8_t *owned_uma = NULL;
    bs_os_dl_t *dl = NULL;
    bs_lock_lock(&kh->lock);
    owned_uma           = kh->owned_uma_base;
    kh->owned_uma_base  = NULL;
    kh->owned_uma_bytes = 0u;
    dl                  = kh->dl;
    kh->dl              = NULL;
    kh->dl_factory      = NULL;
    kh->injected_factory = NULL;
    bs_lock_unlock(&kh->lock);
    if (owned_uma) {
        kh_be_wait_idle(kh, 5000u);
        if (kh->d.vk_svc && kh->d.vk_svc->set_uma_pool) {
            kh->d.vk_svc->set_uma_pool(kh->d.vk_svc->ctx, NULL, 0u);
        }
        bs_mem_host_free(NULL, owned_uma);
    }
    if (dl) bs_os_dl_close(dl);
    bs_mem_host_free(NULL, kh);
}

void p_vk_khronos_note_external_uma(p_vk_khronos_t *kh, const uint8_t *base, uint32_t byte_len) {
    if (!kh) return;
    bs_lock_lock(&kh->lock);
    if (!kh->setting_owned_uma) {
        kh->ext_uma_base  = base;
        kh->ext_uma_bytes = byte_len;
    }
    bs_lock_unlock(&kh->lock);
}

void p_vk_khronos_set_factory(p_vk_khronos_t *kh, const void *factory_v1_or_null) {
    if (!kh) return;
    const bs_vk_khronos_factory_v1_t *fac = (const bs_vk_khronos_factory_v1_t *)factory_v1_or_null;
    bs_lock_lock(&kh->lock);
    kh->injected_factory = kh_factory_valid(fac) ? fac : NULL;
    bs_lock_unlock(&kh->lock);
}

int p_vk_khronos_get_bridge(p_vk_khronos_t *kh, p_vk_khronos_bridge_v1_t *out_bridge) {
    if (!kh || !out_bridge) return BS_FORGE_ERR_INVALID;
    (void)bs_mem_zero(NULL, out_bridge, sizeof(*out_bridge));
    bs_lock_lock(&kh->lock);
    const bs_vk_khronos_factory_v1_t *fac = kh_ensure_factory_locked(kh);
    bs_lock_unlock(&kh->lock);
    if (!fac) return BS_FORGE_ERR_NOENT;
    out_bridge->size                     = (uint32_t)sizeof(*out_bridge);
    out_bridge->abi_version              = P_VK_KHRONOS_BRIDGE_ABI_V1;
    out_bridge->get_instance_proc_addr   = fac->get_instance_proc_addr;
    out_bridge->create_borrowed_instance = kh_bridge_create_instance;
    out_bridge->create_host_surface      = kh_bridge_create_host_surface;
    out_bridge->bridge_ctx               = kh;
    return BS_FORGE_OK;
}
