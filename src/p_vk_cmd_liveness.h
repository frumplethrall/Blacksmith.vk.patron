/*
 * Blacksmith/patrons/patron_vk/src/p_vk_cmd_liveness.h
 * Layer-2a leaf module: shared validated command-stream cursor + O(N) per-cmdbuf
 * texture liveness index & MRT-subset coalescing safety check.
 * Pure C11 — opaque vk_cmd_liveness_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef VK_CMD_LIVENESS_H
#define VK_CMD_LIVENESS_H

#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_images  p_vk_images_t;
typedef struct p_vk_descriptors p_vk_descriptors_t;
typedef struct p_vk_renderpass   p_vk_renderpass_t;
typedef struct p_vk_gfx_pipes  p_vk_gfx_pipes_t;
typedef struct p_vk_kit_sync   p_vk_kit_sync_t;
typedef struct bs_nibbler      bs_nibbler_t;

typedef struct vk_cmd_liveness vk_cmd_liveness_t;

typedef struct vk_cmd_liveness_deps {
    const p_vk_images_t      *tex;
    const p_vk_descriptors_t *desc;
    const p_vk_renderpass_t  *rp;
    const p_vk_gfx_pipes_t   *pso;
    const p_vk_kit_sync_t    *sync;
    bs_nibbler_t             *nibbler;
} vk_cmd_liveness_deps_t;

typedef struct vk_cmd_liveness_stats {
    uint64_t builds_total;
    uint64_t builds_ok;
    uint64_t bail_short_stream;
    uint64_t bail_ev_cap;
    uint64_t bail_stop_cap;
    uint64_t bail_disp_cap;
    uint32_t max_ev_cnt;
    uint32_t max_stop_cnt;
    uint32_t max_disp_cnt;
} vk_cmd_liveness_stats_t;

vk_cmd_liveness_t *vk_cmd_liveness_create(const vk_cmd_liveness_deps_t *deps);
void               vk_cmd_liveness_destroy(vk_cmd_liveness_t *lv);
void               vk_cmd_liveness_get_stats(const vk_cmd_liveness_t *lv, vk_cmd_liveness_stats_t *out);

void vk_cmd_liveness_build(vk_cmd_liveness_t *lv, const uint8_t *base, uint32_t byte_len);
int  vk_cmd_liveness_is_active(const vk_cmd_liveness_t *lv);
int  vk_cmd_liveness_set_active(vk_cmd_liveness_t *lv, int active);

int  vk_cmd_liveness_overwritten_before_read(const vk_cmd_liveness_t *lv, const uint8_t *base,
                                             uint32_t after_off, uint32_t byte_len, uint32_t log_slot,
                                             const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]);
int  vk_cmd_liveness_used_later(const vk_cmd_liveness_t *lv, const uint8_t *base,
                                uint32_t after_off, uint32_t byte_len, uint32_t log_slot,
                                const uint32_t bound_ds[8], const uint32_t bound_comp_ds[8]);
int  vk_cmd_liveness_vtex_dead_after(const vk_cmd_liveness_t *lv, uint32_t vtex, uint32_t end_off);
int  vk_cmd_liveness_can_coalesce_mrt_subset(const vk_cmd_liveness_t *lv, const uint8_t *base,
                                             uint32_t start_off, uint32_t byte_len, int strict_sync,
                                             const uint32_t *sup_slots, uint32_t sup_cnt);

#ifdef __cplusplus
}
#endif

#endif /* VK_CMD_LIVENESS_H */
