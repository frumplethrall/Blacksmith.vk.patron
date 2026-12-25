/*
 * Blacksmith/patrons/patron_vk/src/p_vk_pass_hazards.c
 * Layer-2a deep module: TBDR Render-Pass & Compute hazard tracker (RAW + WAW + WAR).
 */
#include "p_vk_pass_hazards.h"
#include "p_vk_cmd_stream.h"

#include "bs_core_abi.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_abi_maps.h"
#include "p_vk_images.h"

#include <stddef.h>

#define VK_HZ_MAX_PHYS_SLOTS 65536u
#define VK_HZ_WORDS          (VK_HZ_MAX_PHYS_SLOTS / 64u)
#define VK_HZ_T1_WORDS       64u

_Static_assert(VK_HZ_MAX_PHYS_SLOTS > P_VK_SLOT_TEX_T2_MAX,
               "vk_pass_hazards bitset must cover all Tier-2 texture slots");

struct vk_pass_hazards {
    const bs_forge_frame_contract_v1_t *frame;
    bs_mem_t            *mem;
    bs_anvil_t          *rg;
    const p_vk_images_t  *tex;
    const p_vk_descriptors_t *desc;
    int                  tbdr_opt;
    int                  strict_sync;

    uint64_t dirty_tex[VK_HZ_WORDS]; /* 65536 Tier-1+Tier-2 physical texture slots written since last barrier */
    uint64_t read_tex[VK_HZ_WORDS];  /* 65536 Tier-1+Tier-2 physical texture slots sampled/read since last barrier (WAR) */
    uint8_t  dirty_t2_any;
    uint8_t  read_t2_any;
    uint8_t  read_t2_all;
    uint8_t  dirty_global;
    uint8_t  comp_needs_vtx_bar;
    uint8_t  comp_seen_img_only_bar;
    uint8_t  render_pending_for_comp;
    uint8_t  render_used_raw_indirect;

    uint32_t dcopy_blits;
    uint32_t st_clears_folded;
    uint32_t nobar_passes;
    uint32_t nobar_comp_dispatches;
    uint32_t fused_in_vtex[BS_CORE_MAX_COLOR_ATTS];
    uint32_t fused_in_cnt;
};

static uint32_t hz_resolved_phys(const vk_pass_hazards_t *hz, uint32_t vtex_id) {
    return p_vk_images_peek_phys_rg(hz ? hz->tex : NULL, hz ? hz->rg : NULL, vtex_id);
}

static void hz_mark_phys_dirty(vk_pass_hazards_t *hz, uint32_t phys_slot) {
    if (phys_slot > 0u && phys_slot < VK_HZ_MAX_PHYS_SLOTS) {
        hz->dirty_tex[phys_slot >> 6] |= (1ull << (phys_slot & 63u));
        if (phys_slot >= 4096u) hz->dirty_t2_any = 1u;
    }
}

static void hz_mark_phys_read_tracker(vk_pass_hazards_t *hz, uint32_t phys_slot) {
    if (phys_slot > 0u && phys_slot < VK_HZ_MAX_PHYS_SLOTS) {
        hz->read_tex[phys_slot >> 6] |= (1ull << (phys_slot & 63u));
        if (phys_slot >= 4096u) hz->read_t2_any = 1u;
    }
}

static void hz_mark_phys_read_mask(vk_hazard_read_mask_t *mask, uint32_t phys_slot) {
    if (!mask || phys_slot == 0u || phys_slot >= VK_HZ_MAX_PHYS_SLOTS) return;
    if (phys_slot < 4096u) {
        mask->t1_bits[phys_slot >> 6] |= (1ull << (phys_slot & 63u));
        return;
    }
    if (mask->t2_overflow) return;
    for (uint32_t i = 0u; i < mask->t2_cnt; i++) {
        if (mask->t2_slots[i] == phys_slot) return;
    }
    if (mask->t2_cnt < 16u) {
        mask->t2_slots[mask->t2_cnt++] = phys_slot;
    } else {
        mask->t2_overflow = 1u;
    }
}

typedef struct hz_ds_read_ctx {
    const vk_pass_hazards_t *hz;
    vk_hazard_read_mask_t   *mask;
} hz_ds_read_ctx_t;

static int hz_mark_ds_reads_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    hz_ds_read_ctx_t *rc = (hz_ds_read_ctx_t *)user_ctx;
    if (b->desc_type == VK_DT_INPUT_ATTACHMENT && vk_pass_hazards_is_fused_input(rc->hz, b->slot)) return 0;
    if (b->slot != 0u &&
        (vk_dt_is_sampled_image(b->desc_type) ||
         b->desc_type == VK_DT_INPUT_ATTACHMENT ||
         b->desc_type == VK_DT_STORAGE_IMAGE)) {
        vk_pass_hazards_mark_vtex_read_mask(rc->hz, rc->mask, b->slot);
    }
    return 0;
}

static int hz_ds_has_dirty_tex_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    const vk_pass_hazards_t *hz = (const vk_pass_hazards_t *)user_ctx;
    if (b->desc_type == VK_DT_STORAGE_IMAGE) return 1;
    if (b->desc_type == VK_DT_INPUT_ATTACHMENT && vk_pass_hazards_is_fused_input(hz, b->slot)) return 0;
    if (b->slot != 0u &&
        (vk_dt_is_sampled_image(b->desc_type) ||
         b->desc_type == VK_DT_INPUT_ATTACHMENT)) {
        if (vk_pass_hazards_vtex_is_dirty(hz, b->slot)) return 1;
    }
    return 0;
}

vk_pass_hazards_t *vk_pass_hazards_create(const vk_pass_hazards_deps_t *deps) {
    if (!deps) return NULL;
    vk_pass_hazards_t *hz = (vk_pass_hazards_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*hz));
    if (!hz) return NULL;
    hz->frame       = deps->frame;
    hz->mem         = NULL;
    hz->rg          = deps->rg;
    hz->tex         = deps->tex;
    hz->desc        = deps->desc;
    hz->tbdr_opt    = deps->tbdr_opt;
    hz->strict_sync = deps->strict_sync;
    return hz;
}

void vk_pass_hazards_destroy(vk_pass_hazards_t *hz) {
    if (!hz) return;
    bs_mem_host_free(hz->mem, hz);
}

void vk_pass_hazards_reset_frame(vk_pass_hazards_t *hz) {
    if (!hz) return;
    hz->comp_needs_vtx_bar       = 0u;
    hz->comp_seen_img_only_bar   = 0u;
    vk_pass_hazards_clear_dirty(hz);
    hz->render_pending_for_comp  = 0u;
    hz->render_used_raw_indirect = 0u;
    hz->fused_in_cnt             = 0u;
}

void vk_pass_hazards_clear_dirty(vk_pass_hazards_t *hz) {
    if (!hz) return;
    if (hz->dirty_t2_any) {
        bs_mem_zero(hz->mem, hz->dirty_tex, sizeof(hz->dirty_tex));
        hz->dirty_t2_any = 0u;
    } else {
        bs_mem_zero(hz->mem, hz->dirty_tex, VK_HZ_T1_WORDS * sizeof(uint64_t));
    }
    if (hz->read_t2_any) {
        bs_mem_zero(hz->mem, hz->read_tex, sizeof(hz->read_tex));
        hz->read_t2_any = 0u;
    } else {
        bs_mem_zero(hz->mem, hz->read_tex, VK_HZ_T1_WORDS * sizeof(uint64_t));
    }
    hz->read_t2_all  = 0u;
    hz->dirty_global = 0u;
}

void vk_pass_hazards_mark_global_dirty(vk_pass_hazards_t *hz) {
    if (hz) hz->dirty_global = 1u;
}

void vk_pass_hazards_mark_buf_write(vk_pass_hazards_t *hz) {
    if (hz) hz->comp_needs_vtx_bar = 1u;
}

void vk_pass_hazards_mark_vtex_dirty(vk_pass_hazards_t *hz, uint32_t vtex_id, uint32_t resolved_ps) {
    if (!hz) return;
    hz_mark_phys_dirty(hz, resolved_ps);
    uint32_t root = p_vk_images_root_image(hz->tex, vtex_id);
    if (root != vtex_id && root != 0u) {
        hz_mark_phys_dirty(hz, hz_resolved_phys(hz, root));
    }
}

void vk_pass_hazards_mark_tex_read(vk_pass_hazards_t *hz, uint32_t phys_slot, uint32_t vtex_id) {
    if (!hz) return;
    hz_mark_phys_read_tracker(hz, phys_slot);
    if (vtex_id != 0u) {
        hz_mark_phys_read_tracker(hz, hz_resolved_phys(hz, vtex_id));
        uint32_t root = p_vk_images_root_image(hz->tex, vtex_id);
        if (root != vtex_id && root != 0u) {
            hz_mark_phys_read_tracker(hz, hz_resolved_phys(hz, root));
        }
    }
}

int vk_pass_hazards_is_global_dirty(const vk_pass_hazards_t *hz) {
    return (hz && hz->dirty_global != 0u) ? 1 : 0;
}

int vk_pass_hazards_phys_is_dirty(const vk_pass_hazards_t *hz, uint32_t ps) {
    return (hz && ps > 0u && ps < VK_HZ_MAX_PHYS_SLOTS &&
            (hz->dirty_tex[ps >> 6] & (1ull << (ps & 63u))) != 0ull) ? 1 : 0;
}

int vk_pass_hazards_phys_is_dirty_or_read(const vk_pass_hazards_t *hz, uint32_t ps) {
    if (!hz || ps == 0u || ps >= VK_HZ_MAX_PHYS_SLOTS) return 0;
    if (ps >= 4096u && hz->read_t2_all) return 1;
    uint64_t bit = 1ull << (ps & 63u);
    return ((hz->dirty_tex[ps >> 6] | hz->read_tex[ps >> 6]) & bit) != 0ull;
}

int vk_pass_hazards_vtex_is_dirty(const vk_pass_hazards_t *hz, uint32_t vtex_id) {
    if (!hz || vtex_id == 0u) return 0;
    if (vk_pass_hazards_phys_is_dirty(hz, hz_resolved_phys(hz, vtex_id))) return 1;
    uint32_t root = p_vk_images_root_image(hz->tex, vtex_id);
    if (root != vtex_id && root != 0u) {
        if (vk_pass_hazards_phys_is_dirty(hz, hz_resolved_phys(hz, root))) return 1;
    }
    return 0;
}

int vk_pass_hazards_vtex_is_dirty_or_read(const vk_pass_hazards_t *hz, uint32_t vtex_id) {
    if (!hz || vtex_id == 0u) return 0;
    if (vk_pass_hazards_phys_is_dirty_or_read(hz, hz_resolved_phys(hz, vtex_id))) return 1;
    uint32_t root = p_vk_images_root_image(hz->tex, vtex_id);
    if (root != vtex_id && root != 0u) {
        if (vk_pass_hazards_phys_is_dirty_or_read(hz, hz_resolved_phys(hz, root))) return 1;
    }
    return 0;
}

int vk_pass_hazards_ds_has_dirty_tex(const vk_pass_hazards_t *hz, uint32_t ds_id) {
    if (ds_id == 0xFFFFFFFFu) return 1; /* bindless set bound persistently */
    if (!hz || !hz->desc || ds_id == 0u) return 0;
    return p_vk_descriptors_ds_for_each_tex_binding(hz->desc, ds_id, hz_ds_has_dirty_tex_cb, (void *)hz);
}

void vk_pass_hazards_mark_vtex_read_mask(const vk_pass_hazards_t *hz, vk_hazard_read_mask_t *mask, uint32_t vtex_id) {
    if (!hz || !mask || vtex_id == 0u) return;
    hz_mark_phys_read_mask(mask, hz_resolved_phys(hz, vtex_id));
    uint32_t root = p_vk_images_root_image(hz->tex, vtex_id);
    if (root != vtex_id && root != 0u) {
        hz_mark_phys_read_mask(mask, hz_resolved_phys(hz, root));
    }
}

void vk_pass_hazards_mark_ds_reads(const vk_pass_hazards_t *hz, vk_hazard_read_mask_t *mask, uint32_t ds_id) {
    if (!hz || !hz->desc || !mask || ds_id == 0u) return;
    hz_ds_read_ctx_t rc = { hz, mask };
    (void)p_vk_descriptors_ds_for_each_tex_binding(hz->desc, ds_id, hz_mark_ds_reads_cb, &rc);
}

int vk_pass_hazards_mask_test(const vk_hazard_read_mask_t *mask, uint32_t phys_slot) {
    if (!mask || phys_slot == 0u || phys_slot >= VK_HZ_MAX_PHYS_SLOTS) return 0;
    if (phys_slot < 4096u) {
        return (mask->t1_bits[phys_slot >> 6] & (1ull << (phys_slot & 63u))) != 0ull ? 1 : 0;
    }
    if (mask->t2_overflow) return 1;
    for (uint32_t i = 0u; i < mask->t2_cnt; i++) {
        if (mask->t2_slots[i] == phys_slot) return 1;
    }
    return 0;
}

void vk_pass_hazards_set_fused_inputs(vk_pass_hazards_t *hz, const uint32_t *vtex_slots, uint32_t count) {
    if (!hz) return;
    uint32_t n = (vtex_slots && count > 0u) ? ((count <= BS_CORE_MAX_COLOR_ATTS) ? count : BS_CORE_MAX_COLOR_ATTS) : 0u;
    hz->fused_in_cnt = n;
    for (uint32_t i = 0u; i < n; i++) hz->fused_in_vtex[i] = vtex_slots[i];
}

int vk_pass_hazards_is_fused_input(const vk_pass_hazards_t *hz, uint32_t vtex_id) {
    if (!hz || vtex_id == 0u || hz->fused_in_cnt == 0u) return 0;
    uint32_t root = p_vk_images_root_image(hz->tex, vtex_id);
    uint32_t phys = hz_resolved_phys(hz, vtex_id);
    for (uint32_t i = 0u; i < hz->fused_in_cnt; i++) {
        uint32_t fv = hz->fused_in_vtex[i];
        if (fv == vtex_id || (root != 0u && fv == root)) return 1;
        uint32_t froot = p_vk_images_root_image(hz->tex, fv);
        if (froot != 0u && (froot == vtex_id || froot == root)) return 1;
        if (phys != 0u && hz_resolved_phys(hz, fv) == phys) return 1;
    }
    return 0;
}

void vk_pass_hazards_on_compute_bind_tex(vk_pass_hazards_t *hz, uint32_t vtex_id) {
    if (hz && hz->render_pending_for_comp && vk_pass_hazards_vtex_is_dirty(hz, vtex_id)) {
        hz->render_pending_for_comp = 0u;
    }
}

int vk_pass_hazards_try_overlap_compute(vk_pass_hazards_t *hz, const uint32_t comp_ds[8]) {
    if (!hz || !hz->tbdr_opt || hz->strict_sync || !hz->render_pending_for_comp) {
        if (hz) hz->render_pending_for_comp = 0u;
        return 0;
    }
    if (p_vk_descriptors_has_bound_volumes(hz->desc)) {
        hz->render_pending_for_comp = 0u;
        return 0;
    }
    for (uint32_t si = 0u; si < 8u; si++) {
        uint32_t did = comp_ds ? comp_ds[si] : 0u;
        if (did != 0u && vk_pass_hazards_ds_has_dirty_tex(hz, did)) {
            hz->render_pending_for_comp = 0u;
            return 0;
        }
    }
    hz->nobar_comp_dispatches++;
    return 1;
}

void vk_pass_hazards_on_end_pass_extra_resolve(vk_pass_hazards_t *hz) {
    if (!hz) return;
    hz->dirty_global            = 1u;
    hz->render_pending_for_comp = 0u;
}

void vk_pass_hazards_apply_pass_entry(vk_pass_hazards_t *hz,
                                      int has_tex_hazard, int has_side_effects, int used_raw_indirect,
                                      int prescan_needs_vtx_bar,
                                      const vk_hazard_read_mask_t *pass_read_tex, uint32_t *io_load_action) {
    if (!hz || !io_load_action) return;
    if (hz->tbdr_opt && !has_tex_hazard && !prescan_needs_vtx_bar) {
        *io_load_action |= BS_CORE_LOAD_NO_AUTO_BARRIER;
        hz->nobar_passes++;
    } else {
        vk_pass_hazards_clear_dirty(hz);
    }
    if (hz->tbdr_opt && !hz->comp_needs_vtx_bar && !prescan_needs_vtx_bar && hz->comp_seen_img_only_bar) {
        *io_load_action |= BS_CORE_LOAD_FRAG_ONLY_BARRIER;
    }
    hz->comp_needs_vtx_bar     = 0u;
    hz->comp_seen_img_only_bar = 0u;
    if (pass_read_tex) {
        for (uint32_t ri = 0u; ri < VK_HZ_T1_WORDS; ri++) {
            hz->read_tex[ri] |= pass_read_tex->t1_bits[ri];
        }
        if (pass_read_tex->t2_overflow) {
            hz->read_t2_all = 1u;
        }
        for (uint32_t ti = 0u; ti < pass_read_tex->t2_cnt && ti < 16u; ti++) {
            hz_mark_phys_read_tracker(hz, pass_read_tex->t2_slots[ti]);
        }
    }
    if (has_side_effects) hz->dirty_global = 1u;
    hz->render_pending_for_comp  = (!has_side_effects && hz->tbdr_opt && !hz->strict_sync) ? 1u : 0u;
    hz->render_used_raw_indirect = used_raw_indirect ? 1u : 0u;
}

static uint64_t hz_flush_render_for_comp(vk_pass_hazards_t *hz, struct bs_core_cmd_enc *enc) {
    uint64_t out = 0ull;
    if (hz->rg && enc && hz->frame && hz->frame->emit_stage_barrier) {
        uint32_t msrc = BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_OBJECT_BIT |
                        BS_CORE_STAGE_MESH_BIT | BS_CORE_STAGE_FRAGMENT_BIT;
        uint32_t mdst = BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT;
        hz->frame->emit_stage_barrier(hz->rg, enc, msrc, mdst);
        out = VK_BAR_PACK(VK_BAR_ACT_HZ_FLUSH | VK_BAR_ACT_EMIT_STAGE, msrc, mdst);
    }
    hz->render_pending_for_comp = 0u;
    return out;
}

uint64_t vk_pass_hazards_on_barrier(vk_pass_hazards_t *hz, struct bs_core_cmd_enc *enc,
                                    const vk_cmd_hdr_t *h, const vk_cmd_barrier_t *bc,
                                    uint64_t src_stg, uint64_t dst_stg,
                                    uint32_t mem_cnt, uint32_t img_cnt, uint32_t bflags) {
    if (!hz) return 0ull;
    uint64_t act = 0ull;
    const uint64_t kVkStageCompute = 0x00000800ull; /* VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT */
    const uint64_t kVkStageDrawInd = 0x00000002ull; /* VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT */
    uint32_t buf_cnt = bc ? (uint32_t)bc->buf_cnt : 1u;
    int is_img_only_bar = (!hz->strict_sync &&
                           mem_cnt == 0u &&
                           buf_cnt == 0u &&
                           img_cnt > 0u &&
                           (bflags & (VK_WIRE_BARRIER_IMG_OVERFLOW | VK_WIRE_BARRIER_WAIT_EVENT_BIT)) == 0u);
    int is_dst_compute_only = ((dst_stg & kVkStageCompute) != 0ull &&
                               (dst_stg & ~(kVkStageCompute | 0x00000001ull)) == 0ull);
    uint64_t flush_mask = VK_STAGE_MASK_GFX_PRODUCER | (hz->render_used_raw_indirect ? kVkStageDrawInd : 0ull);
    if (!is_img_only_bar) {
        hz->dirty_global = 1u;
        act |= VK_BAR_ACT_HZ_GLOBAL;
        if (!is_dst_compute_only) {
            hz->comp_needs_vtx_bar = 1u;
        }
        if (hz->render_pending_for_comp &&
            ((src_stg & flush_mask) != 0ull || (bflags & VK_WIRE_BARRIER_WAIT_EVENT_BIT) != 0u)) {
            act |= hz_flush_render_for_comp(hz, enc);
        }
    } else if (bc && h) {
        act |= VK_BAR_ACT_HZ_IMG_ONLY;
        if ((dst_stg & VK_STAGE_MASK_PRE_RASTER) != 0ull) {
            hz->comp_needs_vtx_bar = 1u;
        } else {
            hz->comp_seen_img_only_bar = 1u;
        }
        /* Vulkan §7.1: an image-only barrier with graphics producer srcStageMask and compute/transfer
         * dstStageMask establishes a global execution dependency (WAR-syncing graphics SSBO reads
         * before subsequent compute writes even when compute does not bind the listed image). */
        if (hz->render_pending_for_comp &&
            (src_stg & flush_mask) != 0ull &&
            (dst_stg & VK_STAGE_MASK_NON_GFX_DST) != 0ull) {
            act |= hz_flush_render_for_comp(hz, enc);
        }
        /* Sync1 write access bits + Sync2 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT (1<<33) */
        const uint64_t kWriteAcc = 0x00000040ull | 0x00000100ull | 0x00000400ull |
                                   0x00001000ull | 0x00004000ull | 0x00010000ull |
                                   0x0000000200000000ull;
        if ((bc->src_access_mask & kWriteAcc) != 0ull) {
            uint32_t n_img = 0u;
            const uint32_t *islots = vk_cmd_barrier_img_slots(h, &n_img);
            for (uint32_t ii = 0u; ii < n_img; ii++) {
                uint32_t vslot = islots[ii];
                if (vslot == 0u || vslot == VK_WIRE_SWAPCHAIN_TEX_ID) {
                    hz->dirty_global = 1u;
                    act |= VK_BAR_ACT_HZ_GLOBAL;
                    break;
                }
                uint32_t ps = hz_resolved_phys(hz, vslot);
                vk_pass_hazards_mark_vtex_dirty(hz, vslot, ps);
            }
        }
    }
    return act;
}

void vk_pass_hazards_note_dcopy_blit(vk_pass_hazards_t *hz) {
    if (hz) hz->dcopy_blits++;
}

void vk_pass_hazards_note_st_clear_folded(vk_pass_hazards_t *hz) {
    if (hz) hz->st_clears_folded++;
}

void vk_pass_hazards_get_stats(const vk_pass_hazards_t *hz, vk_pass_hazards_stats_t *out) {
    if (!out) return;
    bs_mem_zero(hz ? hz->mem : NULL, out, sizeof(*out));
    if (!hz) return;
    out->nobar_passes          = hz->nobar_passes;
    out->nobar_comp_dispatches = hz->nobar_comp_dispatches;
    out->dcopy_blits           = hz->dcopy_blits;
    out->st_clears_folded      = hz->st_clears_folded;
}
