/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_hazards.h
 * Layer-2a deep module: TBDR Render-Pass & Compute hazard tracker (RAW + WAW + WAR
 * 65536-slot Tier-1 + Tier-2 physical texture bitsets, NO_AUTO_BARRIER / FRAG_ONLY_BARRIER
 * elision, Shadow||Compute overlap tracking, and explicit Sync1/Sync2 barrier hazard updates).
 * Pure C11 — opaque vk_pass_hazards_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef VK_PASS_HAZARDS_H
#define VK_PASS_HAZARDS_H

#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd_enc;
typedef struct bs_forge_frame_contract_v1 bs_forge_frame_contract_v1_t;
typedef struct bs_anvil                   bs_anvil_t;
typedef struct p_vk_images          p_vk_images_t;
typedef struct p_vk_descriptors         p_vk_descriptors_t;
typedef struct vk_hazard_read_mask vk_hazard_read_mask_t;

typedef struct vk_pass_hazards vk_pass_hazards_t;

typedef struct vk_pass_hazards_deps {
    const bs_forge_frame_contract_v1_t *frame;
    bs_anvil_t          *rg;
    const p_vk_images_t  *tex;
    const p_vk_descriptors_t *desc;
    int                  tbdr_opt;
    int                  strict_sync;
} vk_pass_hazards_deps_t;

typedef struct vk_pass_hazards_stats {
    uint32_t nobar_passes;
    uint32_t nobar_comp_dispatches;
    uint32_t dcopy_blits;
    uint32_t st_clears_folded;
} vk_pass_hazards_stats_t;

vk_pass_hazards_t *vk_pass_hazards_create(const vk_pass_hazards_deps_t *deps);
void               vk_pass_hazards_destroy(vk_pass_hazards_t *hz);

void vk_pass_hazards_reset_frame(vk_pass_hazards_t *hz);
void vk_pass_hazards_clear_dirty(vk_pass_hazards_t *hz);
void vk_pass_hazards_mark_global_dirty(vk_pass_hazards_t *hz);
void vk_pass_hazards_mark_buf_write(vk_pass_hazards_t *hz);
void vk_pass_hazards_mark_vtex_dirty(vk_pass_hazards_t *hz, uint32_t vtex_id, uint32_t resolved_ps);
void vk_pass_hazards_mark_tex_read(vk_pass_hazards_t *hz, uint32_t phys_slot, uint32_t vtex_id);

int  vk_pass_hazards_is_global_dirty(const vk_pass_hazards_t *hz);
int  vk_pass_hazards_phys_is_dirty(const vk_pass_hazards_t *hz, uint32_t ps);
int  vk_pass_hazards_phys_is_dirty_or_read(const vk_pass_hazards_t *hz, uint32_t ps);
int  vk_pass_hazards_vtex_is_dirty(const vk_pass_hazards_t *hz, uint32_t vtex_id);
int  vk_pass_hazards_vtex_is_dirty_or_read(const vk_pass_hazards_t *hz, uint32_t vtex_id);
int  vk_pass_hazards_ds_has_dirty_tex(const vk_pass_hazards_t *hz, uint32_t ds_id);

void vk_pass_hazards_mark_vtex_read_mask(const vk_pass_hazards_t *hz, vk_hazard_read_mask_t *mask, uint32_t vtex_id);
void vk_pass_hazards_mark_ds_reads(const vk_pass_hazards_t *hz, vk_hazard_read_mask_t *mask, uint32_t ds_id);
int  vk_pass_hazards_mask_test(const vk_hazard_read_mask_t *mask, uint32_t phys_slot);
void vk_pass_hazards_set_fused_inputs(vk_pass_hazards_t *hz, const uint32_t *vtex_slots, uint32_t count);
int  vk_pass_hazards_is_fused_input(const vk_pass_hazards_t *hz, uint32_t vtex_id);

void vk_pass_hazards_on_compute_bind_tex(vk_pass_hazards_t *hz, uint32_t vtex_id);
/* Returns 1 if compute dispatch may overlap the prior render pass (increments nobar_comp);
 * returns 0 otherwise (clears pending render->compute overlap). */
int  vk_pass_hazards_try_overlap_compute(vk_pass_hazards_t *hz, const uint32_t comp_ds[8]);
void vk_pass_hazards_on_end_pass_extra_resolve(vk_pass_hazards_t *hz);

/* Applies pass-entry NO_AUTO_BARRIER / FRAG_ONLY_BARRIER flags to *io_load_action and updates
 * read/dirty/compute-overlap tracking state for the pass being opened. */
void vk_pass_hazards_apply_pass_entry(vk_pass_hazards_t *hz,
                                      int has_tex_hazard, int has_side_effects, int used_raw_indirect,
                                      int prescan_needs_vtx_bar,
                                      const vk_hazard_read_mask_t *pass_read_tex, uint32_t *io_load_action);

/* Updates hazard state on VK_CMD_BARRIER and flushes deferred Render->Compute stage barrier if needed.
 * Returns packed VK_BAR_PACK(act, msrc, mdst) telemetry bits. */
uint64_t vk_pass_hazards_on_barrier(vk_pass_hazards_t *hz, struct bs_core_cmd_enc *enc,
                                    const vk_cmd_hdr_t *h, const vk_cmd_barrier_t *bc,
                                    uint64_t src_stg, uint64_t dst_stg,
                                    uint32_t mem_cnt, uint32_t img_cnt, uint32_t bflags);

void vk_pass_hazards_note_dcopy_blit(vk_pass_hazards_t *hz);
void vk_pass_hazards_note_st_clear_folded(vk_pass_hazards_t *hz);
void vk_pass_hazards_get_stats(const vk_pass_hazards_t *hz, vk_pass_hazards_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* VK_PASS_HAZARDS_H */
