/*
 * Blacksmith/patrons/patron_vk/src/p_vk_postfx_takeover.h
 * Layer-2b deep module: Observe-Once Post-FX Pyramid / Motion-Blur pattern
 * matcher, CRC32 persistent disk cache, and "forge.polish.v1" + Anvil takeover executor.
 * Pure C23 — opaque vk_postfx_takeover_t, 0 header inlines, explicit DI via deps struct.
 */
#ifndef VK_POSTFX_TAKEOVER_H
#define VK_POSTFX_TAKEOVER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bs_core_cmd_enc;
typedef struct bs_nibbler                   bs_nibbler_t;
typedef struct bs_forge_frame_contract_v1   bs_forge_frame_contract_v1_t;
typedef struct bs_anvil                     bs_anvil_t;
typedef struct bs_anvil_stream              bs_anvil_stream_t;
typedef struct bs_forge_polish_service_v1   bs_forge_polish_service_v1_t;
typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct p_vk_kit_buffer                   p_vk_kit_buffer_t;
typedef struct p_vk_images                   p_vk_images_t;
typedef struct p_vk_descriptors                  p_vk_descriptors_t;
typedef struct p_vk_renderpass                    p_vk_renderpass_t;
typedef struct p_vk_gfx_pipes                   p_vk_gfx_pipes_t;
typedef struct vk_cmd_liveness              vk_cmd_liveness_t;

typedef struct vk_postfx_takeover vk_postfx_takeover_t;

typedef struct vk_postfx_takeover_deps {
    const bs_forge_frame_contract_v1_t   *frame;
    const bs_forge_resource_service_v1_t *res_svc;
    const p_vk_kit_buffer_t              *mm;
    bs_nibbler_t                         *nibbler;
    bs_anvil_t                          *rg;
    bs_anvil_stream_t                   *anvil_stream;
    const bs_forge_polish_service_v1_t  *polish;
    p_vk_images_t                        *tex;
    const p_vk_descriptors_t                 *desc;
    const p_vk_renderpass_t                   *rp;
    const p_vk_gfx_pipes_t                  *pso;
    const vk_cmd_liveness_t             *liveness;
    const char                          *cache_path;
    int                                  auto_pyramid;
    int                                  strict_sync;
    struct bs_core_cmd_enc            *(*get_enc)(void *cb_ctx);
    uint64_t                           (*get_frame_n)(void *cb_ctx);
    void                               (*quiesce)(void *cb_ctx, uint32_t flags);
    void                                *cb_ctx;
} vk_postfx_takeover_deps_t;

typedef struct vk_postfx_takeover_stats {
    uint64_t scans_total;
    uint64_t bail_disabled;
    uint64_t bail_no_liveness;
    uint64_t bail_no_service;
    uint64_t passes_truncated;
    uint64_t spans_capped;
    uint64_t mblur_liveness_rej;
    uint64_t bloom_liveness_rej;
    uint64_t reduce_liveness_rej;
    uint64_t patterns_learned;
    uint64_t spans_matched;
    uint64_t exec_ok;
    uint64_t exec_fail;
    uint32_t max_passes_seen;
} vk_postfx_takeover_stats_t;

vk_postfx_takeover_t *vk_postfx_takeover_create(const vk_postfx_takeover_deps_t *deps);
void                  vk_postfx_takeover_destroy(vk_postfx_takeover_t *pt);
void                  vk_postfx_takeover_get_stats(const vk_postfx_takeover_t *pt,
                                                   vk_postfx_takeover_stats_t *out);

void     vk_postfx_takeover_reset_spans(vk_postfx_takeover_t *pt);
void     vk_postfx_takeover_scan(vk_postfx_takeover_t *pt, const uint8_t *base, uint32_t byte_len);
uint32_t vk_postfx_takeover_first_span_start(const vk_postfx_takeover_t *pt, uint32_t fallback_off);
void     vk_postfx_takeover_shift_spans(vk_postfx_takeover_t *pt, uint32_t from_off, uint32_t delta);

/* If an active takeover span begins at `off`, executes it via Anvil / core_polish.
 * Returns 1 and writes `*out_end_off` when the span succeeded and the caller
 * should advance past it; returns 0 otherwise. */
int vk_postfx_takeover_try_exec_at(vk_postfx_takeover_t *pt, uint32_t off, uint32_t *out_end_off);

/* Optional pre-present Two-Lane Post-FX delivery hook via "forge.polish.v1" + Anvil.
 * Strictly zero GPU work / zero allocations when no Post-FX stages are active. */
void vk_postfx_takeover_pre_present(vk_postfx_takeover_t *pt,
                                    uint32_t width, uint32_t height,
                                    uint32_t swap_mtl_fmt, uint32_t swap_color_space,
                                    uint64_t frame_n,
                                    uint32_t *io_pres_slot, uint32_t *io_pres_gen);

#ifdef __cplusplus
}
#endif

#endif /* VK_POSTFX_TAKEOVER_H */
