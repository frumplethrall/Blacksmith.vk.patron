/*
 * Blacksmith/patrons/patron_vk/src/p_vk_khronos.c
 * Opaque borrowed Khronos Vulkan 1.4 dispatch bridge for patron_vk ("vk.v1").
 *
 * 100% pure C23 + Bellows (bs_os_dl_*, bs_mem_host_*, bs_lock_t, bs_waitword_t).
 * ZERO Wine headers/symbols, ZERO direct OS calls, ZERO mutable globals.
 */
#include "p_vk_khronos.h"
#include "p_vk_rpc.h"
#include "p_vk_contract.h"
#include "bs_abi_vk_wire.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_forge_config_contract.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_sync_contract.h"
#include "bs_forge_window_contract.h"
#include "bs_nibbler.h"

#include <stddef.h>
#include <string.h>

#define P_VK_KH_UMA_DEFAULT_B (64u * 1024u * 1024u)
#define P_VK_KH_UMA_MIN_B     (4u * 1024u * 1024u)

typedef const bs_vk_khronos_factory_v1_t *(*kh_get_factory_fn_t)(void);

struct p_vk_khronos {
    p_vk_khronos_deps_t               d;
    bs_lock_t                         lock;
    bs_lock_t                         session_lock; /* lock order: session_lock -> lock */

    uint8_t                          *owned_uma_base;
    uint32_t                          owned_uma_bytes;

    bs_os_dl_t                       *dl;
    const bs_vk_khronos_factory_v1_t *dl_factory;
    const bs_vk_khronos_factory_v1_t *injected_factory;
    const bs_vk_khronos_factory_v1_t *session_fac;
    void                             *session;
    bs_vk_borrowed_backend_v1_t       backend;
    uint32_t                          borrowed_client_seen;
};

static int kh_be_get_uma_pool(void *ctx, uint8_t **out_base, uint32_t *out_bytes) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh || !out_base || !out_bytes || !kh->d.vk_svc) return -1;
    *out_base  = NULL;
    *out_bytes = 0u;
    bs_lock_lock(&kh->lock);
    if (kh->d.res_svc && kh->d.res_svc->vt && kh->d.res_svc->vt->get_uma_pool) {
        uint32_t live_bytes = 0u;
        const void *live_base = kh->d.res_svc->vt->get_uma_pool(kh->d.res_svc->res, &live_bytes);
        if (live_base && live_bytes >= P_VK_KH_UMA_MIN_B) {
            *out_base  = (uint8_t *)(uintptr_t)live_base;
            *out_bytes = live_bytes;
            bs_lock_unlock(&kh->lock);
            return 0;
        }
    }
    if (!kh->owned_uma_base) {
        uint8_t *buf = (uint8_t *)bs_mem_host_alloc(NULL, P_VK_KH_UMA_DEFAULT_B, 16384u);
        if (!buf) {
            bs_lock_unlock(&kh->lock);
            return -1;
        }
        kh->owned_uma_base  = buf;
        kh->owned_uma_bytes = P_VK_KH_UMA_DEFAULT_B;
        if (kh->d.vk_svc->set_uma_pool) {
            kh->d.vk_svc->set_uma_pool(kh->d.vk_svc->ctx, buf, P_VK_KH_UMA_DEFAULT_B);
        }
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
    return kh ? p_vk_rpc_rec_create(kh->d.rpc) : 0u;
}

static void kh_be_rec_destroy(void *ctx, uint32_t rec_handle) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (kh) p_vk_rpc_rec_destroy(kh->d.rpc, rec_handle);
}

static int kh_be_exec_parallel(void *ctx, uint32_t rec_handle,
                               const void *cmd_bytes, uint32_t cmd_len) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh) return -1;
    return (p_vk_rpc_rec_exec_parallel(kh->d.rpc, rec_handle, cmd_bytes, cmd_len) == BS_FORGE_OK)
               ? 0 : -1;
}

static int kh_be_commit_parallel(void *ctx, const uint32_t *rec_handles,
                                 uint32_t rec_count, uint64_t frame_n) {
    p_vk_khronos_t *kh = (p_vk_khronos_t *)ctx;
    if (!kh) return -1;
    return (p_vk_rpc_rec_commit_parallel(kh->d.rpc, rec_handles, rec_count, frame_n) == BS_FORGE_OK)
               ? 0 : -1;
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
    uint32_t min_sz = (uint32_t)(offsetof(bs_vk_khronos_factory_v1_t, create_host_surface) +
                                 sizeof(fac->create_host_surface));
    return (fac && fac->size >= min_sz &&
            fac->abi_version == BS_VK_BORROWED_ABI_V1 &&
            fac->get_instance_proc_addr && fac->create_borrowed_instance &&
            fac->create_host_surface) ? 1 : 0;
}

static int kh_factory_has_session(const bs_vk_khronos_factory_v1_t *fac) {
    return (kh_factory_valid(fac) && fac->size >= (uint32_t)sizeof(*fac) &&
            fac->create_borrowed_session && fac->destroy_borrowed_session &&
            fac->create_session_instance) ? 1 : 0;
}

static void kh_reset_session_locked(p_vk_khronos_t *kh) {
    if (kh->session && kh->session_fac && kh->session_fac->destroy_borrowed_session) {
        kh->session_fac->destroy_borrowed_session(kh->session);
    }
    kh->session     = NULL;
    kh->session_fac = NULL;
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

static int kh_join_path(char *out, size_t cap, const char *dir, const char *rel) {
    if (!out || cap == 0u || !dir || !dir[0] || !rel || !rel[0]) return 0;
    size_t dn = strlen(dir);
    size_t rn = strlen(rel);
    int need_slash = (dir[dn - 1u] != '/') ? 1 : 0;
    size_t total = dn + (size_t)need_slash + rn;
    if (total + 1u > cap) return 0;
    (void)bs_mem_copy(NULL, out, cap, dir, dn);
    if (need_slash) out[dn] = '/';
    (void)bs_mem_copy(NULL, out + dn + (size_t)need_slash, cap - dn - (size_t)need_slash, rel, rn);
    out[total] = '\0';
    return 1;
}

static const bs_vk_khronos_factory_v1_t *kh_ensure_factory_locked(p_vk_khronos_t *kh) {
    if (kh_factory_valid(kh->injected_factory)) return kh->injected_factory;
    if (kh_factory_valid(kh->dl_factory)) return kh->dl_factory;
    static const char *const kRelPaths[] = {
        "@rpath/blacksmith_vk_khronos.bsmith",
        "build/blacksmith_vk_khronos.bsmith",
        "blacksmith_vk_khronos.bsmith",
    };
    const char *env_p = bs_forge_env_path("BLACKSMITH_VK_KHRONOS_LIB");
    if (env_p) {
        const bs_vk_khronos_factory_v1_t *fac = kh_try_load_path(kh, env_p);
        if (fac) return fac;
    }
    for (size_t i = 0u; i < sizeof(kRelPaths) / sizeof(kRelPaths[0]); i++) {
        const bs_vk_khronos_factory_v1_t *fac = kh_try_load_path(kh, kRelPaths[i]);
        if (fac) return fac;
    }
    if (kh->d.config_svc && kh->d.config_svc->vt && kh->d.config_svc->vt->get_dir) {
        static const struct { bs_config_dir_kind_t kind; const char *sub; } kCfgSub[2] = {
            { BS_CONFIG_DIR_FORGE, "bin/blacksmith_vk_khronos.bsmith" },
            { BS_CONFIG_DIR_SDK,   "lib/blacksmith_vk_khronos.bsmith" },
        };
        char cand[640];
        for (size_t i = 0u; i < 2u; i++) {
            const char *base = kh->d.config_svc->vt->get_dir(kh->d.config_svc->ctx, kCfgSub[i].kind);
            if (base && base[0] && kh_join_path(cand, sizeof(cand), base, kCfgSub[i].sub)) {
                const bs_vk_khronos_factory_v1_t *fac = kh_try_load_path(kh, cand);
                if (fac) return fac;
            }
        }
    }
    {
        const bs_vk_khronos_factory_v1_t *fac = kh_try_load_path(
            kh, "/Applications/Blacksmith.app/Contents/Resources/runtime/bin/blacksmith_vk_khronos.bsmith");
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
    int rc = -3;
    if (kh_factory_has_session(fac)) {
        bs_lock_lock(&kh->session_lock);
        if (kh->session && kh->session_fac != fac) kh_reset_session_locked(kh);
        if (!kh->session) {
            kh->session = fac->create_borrowed_session(&be);
            if (kh->session) kh->session_fac = fac;
        }
        void *sess = kh->session;
        bs_lock_unlock(&kh->session_lock);
        if (!sess) return -3;
        rc = fac->create_session_instance(sess, vk_ci_or_null, out_vk_instance);
    } else {
        rc = fac->create_borrowed_instance(&be, vk_ci_or_null, out_vk_instance);
    }
    if (rc == 0) {
        __atomic_store_n(&kh->borrowed_client_seen, 1u, __ATOMIC_RELEASE);
    }
    return rc;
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
    if (!deps || !deps->vk_svc || !deps->rpc) return NULL;
    p_vk_khronos_t *kh = (p_vk_khronos_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*kh));
    if (!kh) return NULL;
    kh->d            = *deps;
    kh->lock         = (bs_lock_t)BS_LOCK_INIT;
    kh->session_lock = (bs_lock_t)BS_LOCK_INIT;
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
    bs_lock_lock(&kh->session_lock);
    kh_reset_session_locked(kh);
    bs_lock_unlock(&kh->session_lock);
    uint8_t *owned_uma = NULL;
    bs_os_dl_t *dl = NULL;
    bs_lock_lock(&kh->lock);
    owned_uma            = kh->owned_uma_base;
    kh->owned_uma_base   = NULL;
    kh->owned_uma_bytes  = 0u;
    dl                   = kh->dl;
    kh->dl               = NULL;
    kh->dl_factory       = NULL;
    kh->injected_factory = NULL;
    bs_lock_unlock(&kh->lock);
    if (owned_uma) {
        kh_be_wait_idle(kh, 5000u);
        if (kh->d.vk_svc && kh->d.vk_svc->set_uma_pool) {
            uint32_t cur_bytes = 0u;
            const void *cur = (kh->d.res_svc && kh->d.res_svc->vt && kh->d.res_svc->vt->get_uma_pool)
                ? kh->d.res_svc->vt->get_uma_pool(kh->d.res_svc->res, &cur_bytes) : owned_uma;
            if (cur == owned_uma) {
                kh->d.vk_svc->set_uma_pool(kh->d.vk_svc->ctx, NULL, 0u);
            }
        }
        bs_mem_host_free(NULL, owned_uma);
    }
    if (dl) bs_os_dl_close(dl);
    bs_mem_host_free(NULL, kh);
}

void p_vk_khronos_set_factory(p_vk_khronos_t *kh, const void *factory_v1_or_null) {
    if (!kh) return;
    const bs_vk_khronos_factory_v1_t *fac = (const bs_vk_khronos_factory_v1_t *)factory_v1_or_null;
    const bs_vk_khronos_factory_v1_t *next = kh_factory_valid(fac) ? fac : NULL;
    bs_lock_lock(&kh->session_lock);
    if (kh->session && kh->session_fac != next) kh_reset_session_locked(kh);
    bs_lock_lock(&kh->lock);
    kh->injected_factory = next;
    bs_lock_unlock(&kh->lock);
    bs_lock_unlock(&kh->session_lock);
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

int p_vk_khronos_has_borrowed_client(const p_vk_khronos_t *kh) {
    if (!kh) return 0;
    return (__atomic_load_n(&kh->borrowed_client_seen, __ATOMIC_ACQUIRE) != 0u) ? 1 : 0;
}
