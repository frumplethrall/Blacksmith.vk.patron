/*
 * Blacksmith/patrons/patron_vk/src/p_vk_cmd_stream.c
 * Layer-0 leaf implementation of validated Vulkan wire command-stream iteration,
 * payload validation, render-pass load/store/stencil decoding, and barrier
 * image-slot unpacking.
 *
 * Pure C11, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO globals.
 */
#include "p_vk_cmd_stream.h"
#include "bs_bellows_mem_ops.h"
#include "bs_core_abi.h"

#include <stddef.h>
#include <string.h>

void vk_cmd_iter_init(vk_cmd_iter_t *it, const uint8_t *base,
                      uint32_t start_off, uint32_t byte_len) {
    if (!it) return;
    it->base     = base;
    it->off      = start_off;
    it->byte_len = byte_len;
}

const vk_cmd_hdr_t *vk_cmd_stream_peek_at(const uint8_t *base, uint32_t off, uint32_t byte_len) {
    if (!base || off > byte_len || (byte_len - off) < (uint32_t)sizeof(vk_cmd_hdr_t)) return NULL;
    const vk_cmd_hdr_t *ch = (const vk_cmd_hdr_t *)(base + off);
    if (ch->size < (uint16_t)sizeof(vk_cmd_hdr_t) || (uint32_t)ch->size > (byte_len - off)) return NULL;
    return ch;
}

const vk_cmd_hdr_t *vk_cmd_iter_next(vk_cmd_iter_t *it, uint32_t *out_off) {
    if (!it) return NULL;
    const vk_cmd_hdr_t *ch = vk_cmd_stream_peek_at(it->base, it->off, it->byte_len);
    if (!ch) return NULL;
    if (out_off) *out_off = it->off;
    it->off += (uint32_t)ch->size;
    return ch;
}

const void *vk_cmd_stream_validate_payload(const vk_cmd_hdr_t *hdr, uint32_t min_bytes) {
    if (!hdr || (uint32_t)hdr->size < min_bytes) return NULL;
    return (const void *)hdr;
}

uint32_t vk_cmd_decode_store_op(uint32_t wire_store) {
    if (wire_store & 0x10u) return wire_store & 0xFu;
    return wire_store ? wire_store : BS_CORE_STORE_STORE;
}

static uint32_t decode_wire_load_op(uint32_t wire_load, uint32_t legacy_clear) {
    if (wire_load == BS_CORE_LOAD_CLEAR)     return BS_CORE_LOAD_CLEAR;
    if (wire_load == BS_CORE_LOAD_LOAD)      return BS_CORE_LOAD_LOAD;
    if (wire_load == BS_CORE_LOAD_DONT_CARE) return BS_CORE_LOAD_DONT_CARE;
    return legacy_clear ? BS_CORE_LOAD_CLEAR : BS_CORE_LOAD_LOAD;
}

void vk_cmd_decode_pass_ops(const vk_cmd_begin_pass_t *c, vk_pass_ops_decoded_t *out) {
    if (!out) return;
    (void)bs_mem_zero(NULL, out, sizeof(*out));
    if (!c) return;
    out->color_load  = decode_wire_load_op(c->color_load, c->clear_color);
    out->color_store = vk_cmd_decode_store_op(c->color_store);
    out->depth_load  = decode_wire_load_op(c->depth_load, c->clear_depth);
    out->depth_store = vk_cmd_decode_store_op(c->depth_store);
    if (c->stencil_pack & 0x100u) {
        out->stencil_valid     = 1u;
        out->stencil_load      = (c->stencil_pack >> 4) & 3u;
        out->stencil_store     = c->stencil_pack & 3u;
        out->stencil_clear_val = (c->stencil_pack >> 16) & 0xFFu;
    } else {
        out->stencil_valid     = 0u;
        out->stencil_load      = BS_CORE_LOAD_DONT_CARE;
        out->stencil_store     = BS_CORE_STORE_DONT_CARE;
        out->stencil_clear_val = 0u;
    }
    out->color_clears   = (out->color_load == BS_CORE_LOAD_CLEAR) ? 1u : 0u;
    out->depth_clears   = (out->depth_load == BS_CORE_LOAD_CLEAR) ? 1u : 0u;
    out->stencil_clears = (out->stencil_valid && out->stencil_load == BS_CORE_LOAD_CLEAR) ? 1u : 0u;
    out->any_clears     = (out->color_clears || out->depth_clears || out->stencil_clears) ? 1u : 0u;
}

const uint32_t *vk_cmd_barrier_img_slots(const vk_cmd_hdr_t *hdr, uint32_t *out_count) {
    if (out_count) *out_count = 0u;
    const vk_cmd_barrier_t *b = (const vk_cmd_barrier_t *)vk_cmd_stream_validate_payload(
        hdr, (uint32_t)sizeof(vk_cmd_barrier_t));
    if (!b || b->img_cnt == 0u) return NULL;
    uint32_t avail = ((uint32_t)hdr->size > (uint32_t)sizeof(vk_cmd_barrier_t))
                   ? (((uint32_t)hdr->size - (uint32_t)sizeof(vk_cmd_barrier_t)) / (uint32_t)sizeof(uint32_t))
                   : 0u;
    uint32_t n = b->img_cnt;
    if (n > VK_WIRE_BARRIER_MAX_IMGS) n = VK_WIRE_BARRIER_MAX_IMGS;
    if (n > avail) n = avail;
    if (n == 0u) return NULL;
    if (out_count) *out_count = n;
    return (const uint32_t *)(b + 1);
}
