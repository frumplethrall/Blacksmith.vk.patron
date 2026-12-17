/*
 * Blacksmith/patrons/patron_vk/src/p_vk_cmd_stream.h
 * Layer-0 leaf module: bounds-checked Vulkan wire command-stream cursor,
 * payload validation, render-pass load/store/stencil bit-codec, and barrier
 * image-slot unpacker.
 *
 * Pure C11 — ZERO peer .h includes (except whitelisted bs_abi_vk_wire.h),
 * ZERO header static inline, ZERO mutable globals.
 */
#ifndef VK_CMD_STREAM_H
#define VK_CMD_STREAM_H

#include "p_vk_internal.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vk_cmd_iter {
    const uint8_t *base;
    uint32_t       off;
    uint32_t       byte_len;
} vk_cmd_iter_t;

typedef struct vk_pass_ops_decoded {
    uint32_t color_load;
    uint32_t color_store;
    uint32_t depth_load;
    uint32_t depth_store;
    uint32_t stencil_load;
    uint32_t stencil_store;
    uint32_t stencil_clear_val;
    uint8_t  stencil_valid;
    uint8_t  color_clears;
    uint8_t  depth_clears;
    uint8_t  stencil_clears;
    uint8_t  any_clears;
} vk_pass_ops_decoded_t;

void                vk_cmd_iter_init(vk_cmd_iter_t *it, const uint8_t *base,
                                     uint32_t start_off, uint32_t byte_len);
const vk_cmd_hdr_t *vk_cmd_iter_next(vk_cmd_iter_t *it, uint32_t *out_off);
const vk_cmd_hdr_t *vk_cmd_stream_peek_at(const uint8_t *base, uint32_t off, uint32_t byte_len);
const void         *vk_cmd_stream_validate_payload(const vk_cmd_hdr_t *hdr, uint32_t min_bytes);

uint32_t            vk_cmd_decode_store_op(uint32_t wire_store);
void                vk_cmd_decode_pass_ops(const vk_cmd_begin_pass_t *c, vk_pass_ops_decoded_t *out);
const uint32_t     *vk_cmd_barrier_img_slots(const vk_cmd_hdr_t *hdr, uint32_t *out_count);

#ifdef __cplusplus
}
#endif

#endif /* VK_CMD_STREAM_H */
