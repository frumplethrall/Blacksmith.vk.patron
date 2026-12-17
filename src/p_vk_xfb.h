/*
 * Blacksmith/patrons/patron_vk/src/p_vk_xfb.h
 * Layer-2b opaque deep module owning Vulkan VK_EXT_transform_feedback runtime state:
 * bound capture buffers, GPU live/base byte counters, per-draw control-block ring,
 * pause/resume counter transfer dispatches, and vkCmdDrawIndirectByteCountEXT lowering.
 *
 * Pure C23 — opaque p_vk_xfb_t, ZERO struct bodies, ZERO mutexes, ZERO static inline,
 * ZERO peer p_vk_*.h includes, explicit DI via p_vk_xfb_deps_t.
 */
#ifndef P_VK_XFB_H
#define P_VK_XFB_H

#include "bs_abi_handles.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_frame_contract_v1 bs_forge_frame_contract_v1_t;
struct bs_core_cmd_enc;
typedef struct bs_anvil                   bs_anvil_t;
typedef struct p_vk_kit_buffer            p_vk_kit_buffer_t;
typedef struct p_vk_kit_pipe              p_vk_kit_pipe_t;
typedef struct p_vk_descriptors           p_vk_descriptors_t;
typedef struct p_vk_kit_sync              p_vk_kit_sync_t;
typedef struct vk_pass_exec               vk_pass_exec_t;

typedef struct p_vk_xfb p_vk_xfb_t;

typedef struct p_vk_xfb_deps {
    const bs_forge_frame_contract_v1_t *frame;
    p_vk_kit_pipe_t                    *pipes;
    p_vk_kit_buffer_t                  *mm;
    bs_anvil_t                         *rg;
    p_vk_descriptors_t                 *desc;
    const p_vk_kit_sync_t              *sync;
    vk_pass_exec_t                     *pass_exec;
    struct bs_core_cmd_enc           *(*get_enc)(void *cb_ctx);
    uint64_t                          (*get_frame_n)(void *cb_ctx);
    int                               (*ensure_xfb_cpsos)(void *cb_ctx);
    void                               *cb_ctx;
} p_vk_xfb_deps_t;

p_vk_xfb_t *p_vk_xfb_create(const p_vk_xfb_deps_t *deps);
void        p_vk_xfb_destroy(p_vk_xfb_t *xfb);

void        p_vk_xfb_reset_cmdbuf(p_vk_xfb_t *xfb);
void        p_vk_xfb_on_end_frame(p_vk_xfb_t *xfb);
int         p_vk_xfb_is_active(const p_vk_xfb_t *xfb);

void        p_vk_xfb_bind_buffers(p_vk_xfb_t *xfb, const vk_cmd_bind_xfb_bufs_t *c);
void        p_vk_xfb_begin(p_vk_xfb_t *xfb, const vk_cmd_xfb_state_t *c);
void        p_vk_xfb_end(p_vk_xfb_t *xfb, const vk_cmd_xfb_state_t *c);
void        p_vk_xfb_prepare_draw(p_vk_xfb_t *xfb, int is_raster_discard,
                                  uint32_t *out_flags, uint64_t *out_ctrl_addr);
int         p_vk_xfb_prep_draw_indirect_byte_count(p_vk_xfb_t *xfb,
                                                   const vk_cmd_draw_ind_byte_cnt_t *c,
                                                   bs_buf_id *out_buf, uint32_t *out_slot,
                                                   uint32_t *out_off);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_XFB_H */
