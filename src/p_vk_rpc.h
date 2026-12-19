/*
 * Blacksmith/patrons/vk.patron/src/p_vk_rpc.h
 * Layer-1 opaque dynamic Guest RPC service ("guest.rpc.vk") and single-owner
 * parallel recorder handle table for vk.patron.
 *
 * Exposes all Vulkan wire ops (VK_KIND_CREATE_SWAPCHAIN..VK_KIND_CREATE_RT_PIPE)
 * and auxiliary RPC ops (VK_RPC_OP_REC_* / MAP_*_UMA / READBACK_TEX / FLUSH_COMPILES)
 * through Blacksmith's generic bs_guest_rpc_service_v1_t contract, eliminating
 * hardcoded Vulkan ingress opcodes in Shopkeep.
 *
 * ZERO peer p_vk_*.h includes. ZERO struct bodies or mutexes in header.
 */
#ifndef P_VK_RPC_H
#define P_VK_RPC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct p_vk_service_v1;
struct bs_forge_frame_contract_v1;
struct bs_core_cmd;
struct bs_guest_rpc_service_v1;

typedef struct p_vk_rpc p_vk_rpc_t;

typedef struct p_vk_rpc_deps {
    struct p_vk_service_v1                  *vk_svc;
    const struct bs_forge_frame_contract_v1 *frame;
    struct bs_core_cmd                      *core_cmd;
} p_vk_rpc_deps_t;

p_vk_rpc_t                           *p_vk_rpc_create(const p_vk_rpc_deps_t *deps);
void                                  p_vk_rpc_destroy(p_vk_rpc_t *rpc);
const struct bs_guest_rpc_service_v1 *p_vk_rpc_service(p_vk_rpc_t *rpc);

/* Single-owner refcounted parallel recorder handle table (shared with p_vk_khronos) */
uint32_t p_vk_rpc_rec_create(p_vk_rpc_t *rpc);
void     p_vk_rpc_rec_destroy(p_vk_rpc_t *rpc, uint32_t rec_handle);
int      p_vk_rpc_rec_exec_parallel(p_vk_rpc_t *rpc, uint32_t rec_handle,
                                    const void *cmd_bytes, uint32_t cmd_len);
int      p_vk_rpc_rec_commit_parallel(p_vk_rpc_t *rpc, const uint32_t *rec_handles,
                                      uint32_t rec_count, uint64_t frame_n);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_RPC_H */
