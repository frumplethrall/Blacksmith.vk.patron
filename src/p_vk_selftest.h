/* vk.patron/src/p_vk_selftest.h — Rotating RGB triangle self-test over real Vulkan 1.4 pipeline. */
#ifndef P_VK_SELFTEST_H
#define P_VK_SELFTEST_H

#include "bs_abi_patron_services.h"
#include "bs_abi_selftest.h"
#include "bs_forge_shader_contract.h"
#include "bs_forge_services_contract.h"

typedef struct p_vk_selftest {
    const p_vk_service_v1_t           *vk;
    const bs_forge_shader_service_v1_t *sh;
    uint8_t                           *uma;
    uint32_t                           w, h, ready;
    bs_selftest_gfx_service_v1_t       svc;
} p_vk_selftest_t;

void p_vk_selftest_register(p_vk_selftest_t *st, const bs_forge_services_v1_t *svc,
                            const p_vk_service_v1_t *vk, const bs_forge_shader_service_v1_t *sh);
void p_vk_selftest_cleanup(void *vctx);
#endif
