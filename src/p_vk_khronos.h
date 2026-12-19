/*
 * Blacksmith/patrons/patron_vk/src/p_vk_khronos.h
 * Layer-1 opaque borrowed Khronos Vulkan 1.4 dispatch bridge inside patron_vk.
 *
 * Bridges peer Patrons (e.g., patron_dxvk) and native hosts onto this exact live
 * "vk.v1" instance via the engine-free blacksmith_vk_khronos.bsmith factory without
 * booting a second Shopkeep/Core/Window or breaking [F-WINE-OUT]/[F-OS].
 *
 * ZERO peer p_vk_*.h includes. ZERO struct bodies or mutexes in header.
 */
#ifndef P_VK_KHRONOS_H
#define P_VK_KHRONOS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct p_vk_service_v1;
struct p_vk_khronos_bridge_v1;
struct p_vk_rpc;
struct bs_forge_resource_service_v1;
struct bs_forge_sync_service_v1;
struct bs_forge_window_service_v1;
struct bs_forge_config_service_v1;
struct bs_nibbler;

typedef struct p_vk_khronos p_vk_khronos_t;

typedef struct p_vk_khronos_deps {
    struct p_vk_service_v1                      *vk_svc;
    struct p_vk_rpc                             *rpc;
    const struct bs_forge_resource_service_v1   *res_svc;
    const struct bs_forge_sync_service_v1       *sync_svc;
    const struct bs_forge_window_service_v1     *win_svc;
    const struct bs_forge_config_service_v1     *config_svc;
    struct bs_nibbler                           *nibbler;
} p_vk_khronos_deps_t;

p_vk_khronos_t *p_vk_khronos_create(const p_vk_khronos_deps_t *deps);
void            p_vk_khronos_destroy(p_vk_khronos_t *kh);
void            p_vk_khronos_set_factory(p_vk_khronos_t *kh,
                                         const void *factory_v1_or_null);
int             p_vk_khronos_get_bridge(p_vk_khronos_t *kh,
                                        struct p_vk_khronos_bridge_v1 *out_bridge);
int             p_vk_khronos_has_borrowed_client(const p_vk_khronos_t *kh);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KHRONOS_H */
