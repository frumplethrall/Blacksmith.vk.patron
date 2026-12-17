/*
 * Blacksmith/patrons/patron_vk/include/p_vk_contract.h
 * Sealed Pure-C11 API for Tier-1 Forge Subsystem "vk.v1".
 *
 * ZERO Metal, AppKit, Win32, or legacy ring headers.
 * Exports strictly ONE subsystem getter: p_vk_get_contract_v1().
 * Publishes versioned service P_VK_SERVICE_NAME ("vk.v1") via bs_forge_lookup_service().
 */
#ifndef P_VK_CONTRACT_H
#define P_VK_CONTRACT_H

#include "bs_abi_patron_services.h"
#include "bs_forge_services_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

const bs_forge_services_contract_v1_t *p_vk_get_contract_v1(void);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_CONTRACT_H */
