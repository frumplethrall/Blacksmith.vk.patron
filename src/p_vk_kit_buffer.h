/*
 * Blacksmith/patrons/patron_vk/src/p_vk_kit_buffer.h
 * Layer-1 opaque deep module owning Vulkan DeviceMemory slabs, Virtual Buffers,
 * sparse buffers, internal scratch/query/RT buffers, per-frame GPU rings, BDA
 * notification callbacks, and the shared bulk UMA pool over "forge.resource.v1".
 *
 * Pure C23 — ZERO struct bodies for private state, ZERO mutexes, ZERO static inline,
 * ZERO bs_core.h / bs_mem.h / peer vk_*.h includes.
 */
#ifndef P_VK_KIT_BUFFER_H
#define P_VK_KIT_BUFFER_H

#include "bs_abi_handles.h"
#include "bs_abi_vk_wire.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_forge_resource_service_v1 bs_forge_resource_service_v1_t;
typedef struct bs_forge_temper_service_v1   bs_forge_temper_service_v1_t;
typedef struct bs_nibbler                   bs_nibbler_t;
typedef struct p_vk_kit_buffer              p_vk_kit_buffer_t;

#define VK_MEM_MAX_SLABS                VK_MAX_HOST_MEM
#define VK_MEM_MAX_VBUFS                VK_MAX_HOST_BUF
#define VK_MEM_USAGE_BDA                0x00020000u
#define VK_MEM_VBUF_FLAG_FULLSCREEN_TRI (1u << 0)
#define VK_MEM_VBUF_FLAG_BDA            (1u << 1)

typedef struct vk_mem_slab_info {
    uint8_t   valid;
    uint8_t   is_shared;
    uint16_t  pad;
    uint32_t  slab_gen;
    uint32_t  bound_img_id;
    uint32_t  pad2;
    bs_buf_id buf_id;
    uint64_t  byte_size;
    uint64_t  cpu_map_bytes;
} vk_mem_slab_info_t;

typedef struct vk_mem_vbuf_info {
    uint8_t   valid;
    uint8_t   is_shared;
    uint8_t   owns_buf;
    uint8_t   pad;
    uint32_t  vbuf_gen;
    uint32_t  byte_size;
    uint32_t  usage;
    uint32_t  slab_id;
    uint32_t  base_off;
    uint32_t  flags;
    uint32_t  pad2;
    bs_buf_id buf_id;
} vk_mem_vbuf_info_t;

typedef struct vk_mem_vbuf_binding {
    bs_buf_id buf_id;
    uint32_t  base_off;
    uint8_t   is_shared;
    uint8_t   owns_buf;
    uint16_t  pad;
} vk_mem_vbuf_binding_t;

typedef struct vk_mem_gpu_ring {
    bs_buf_id buf_id;
    uint32_t  int_slot;
    uint32_t  int_gen;
    uint32_t  frame_count;
    uint32_t  slice_bytes;
    uint32_t  base_offset;
    uint32_t  cur_frame;
    uint32_t  cur_off;
    uint64_t  alloc_count;
    uint64_t  wrap_count;
} vk_mem_gpu_ring_t;

typedef void (*vk_mem_bda_cb_t)(void *user_ctx, uint32_t vbuf_id,
                                bs_buf_id buf_id, uint32_t base_off);

p_vk_kit_buffer_t *p_vk_kit_buffer_create(const bs_forge_resource_service_v1_t *res_svc,
                                          const bs_forge_temper_service_v1_t *temper_svc,
                                          bs_nibbler_t *nibbler);
void          p_vk_kit_buffer_destroy(p_vk_kit_buffer_t *mm);

void          p_vk_kit_buffer_set_bda_callback(p_vk_kit_buffer_t *mm, vk_mem_bda_cb_t cb, void *user_ctx);
void          p_vk_kit_buffer_retire_up_to(p_vk_kit_buffer_t *mm, uint64_t done_frame);

void          p_vk_kit_buffer_set_uma_pool(p_vk_kit_buffer_t *mm, const uint8_t *base, uint32_t byte_len);
const void   *p_vk_kit_buffer_uma_ptr(const p_vk_kit_buffer_t *mm, uint32_t offset, uint32_t length);

/* DeviceMemory Slabs (1..65535) */
uint32_t      p_vk_kit_buffer_alloc_mem_id(p_vk_kit_buffer_t *mm, uint32_t mode, uint32_t wanted_id, uint32_t *out_gen);
int           p_vk_kit_buffer_slab_create_shared(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t slab_gen,
                                            uint64_t byte_size, const char *import_path_or_null,
                                            void *external_host_ptr_or_null, uint64_t retire_frame);
int           p_vk_kit_buffer_slab_create_device(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t slab_gen,
                                            uint64_t byte_size, uint64_t retire_frame);
void          p_vk_kit_buffer_slab_destroy(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t slab_gen,
                                      uint64_t retire_frame);
void         *p_vk_kit_buffer_slab_cpu_map(const p_vk_kit_buffer_t *mm, uint32_t slab_id, uint64_t *out_bytes);
int           p_vk_kit_buffer_slab_get_info(const p_vk_kit_buffer_t *mm, uint32_t slab_id, vk_mem_slab_info_t *out);
int           p_vk_kit_buffer_slab_bind_image(p_vk_kit_buffer_t *mm, uint32_t slab_id, uint32_t img_id);

/* Virtual Buffers (1..65535) & Sparse Buffers (resolve/get_info/avail_bytes use lock-free seqlock fast paths) */
uint32_t      p_vk_kit_buffer_alloc_buf_id(p_vk_kit_buffer_t *mm, uint32_t mode, uint32_t wanted_id, uint32_t *out_gen);
int           p_vk_kit_buffer_vbuf_create(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t vbuf_gen,
                                     uint32_t byte_size, uint32_t usage, uint64_t retire_frame);
int           p_vk_kit_buffer_vbuf_bind(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t slab_id,
                                   uint64_t slab_offset, uint64_t retire_frame,
                                   vk_mem_vbuf_info_t *out_info);
void          p_vk_kit_buffer_vbuf_destroy(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t vbuf_gen,
                                      uint64_t retire_frame);
int           p_vk_kit_buffer_vbuf_resolve(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, vk_mem_vbuf_binding_t *out);
int           p_vk_kit_buffer_vbuf_resolve_ro(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id,
                                         vk_mem_vbuf_binding_t *out);
int           p_vk_kit_buffer_vbuf_get_info(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id, vk_mem_vbuf_info_t *out);
const void   *p_vk_kit_buffer_vbuf_cpu_ptr(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id,
                                      uint64_t offset, uint64_t length);
void          p_vk_kit_buffer_vbuf_set_flag(p_vk_kit_buffer_t *mm, uint32_t vbuf_id, uint32_t flag_bit, int enabled);
int           p_vk_kit_buffer_sparse_create_buf(p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen,
                                           uint64_t byte_size, uint32_t sparse_page_size,
                                           uint64_t retire_frame);

/* Unified Host-Buffer Resolution (vbuf_id or reserved internal buffer slot -> Option A bs_buf_id) */
bs_buf_id     p_vk_kit_buffer_resolve_buf(p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen, uint32_t *out_base_off);
bs_buf_id     p_vk_kit_buffer_resolve_buf_ro(const p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen,
                                        uint32_t *out_base_off);
uint64_t      p_vk_kit_buffer_avail_bytes(const p_vk_kit_buffer_t *mm, uint32_t vbuf_id,
                                     uint32_t rel_off, uint64_t explicit_size);

/* Generic Internal Buffer Registry (reserved range VK_WIRE_RESERVED_BUF_LO..HI) */
bs_buf_id     p_vk_kit_buffer_create_shared_buf(p_vk_kit_buffer_t *mm, uint64_t byte_size);
void          p_vk_kit_buffer_destroy_buf(p_vk_kit_buffer_t *mm, bs_buf_id buf_id, uint64_t retire_frame);
bs_buf_id     p_vk_kit_buffer_buf_create_internal(p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen,
                                             uint64_t byte_size, const void *init_data, uint32_t init_len,
                                             uint64_t retire_frame);
void          p_vk_kit_buffer_buf_destroy_internal(p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen,
                                              uint64_t retire_frame);
bs_buf_id     p_vk_kit_buffer_buf_resolve_internal(const p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen);
void         *p_vk_kit_buffer_buf_cpu_ptr(const p_vk_kit_buffer_t *mm, bs_buf_id buf_id, uint64_t *out_bytes);
bs_gpu_addr_t p_vk_kit_buffer_buf_gpu_addr(const p_vk_kit_buffer_t *mm, bs_buf_id buf_id);
void         *p_vk_kit_buffer_int_buf_cpu_ptr(const p_vk_kit_buffer_t *mm, uint32_t int_slot, uint32_t int_gen,
                                         uint64_t *out_bytes);

/* Per-Frame GPU Bump Ring */
int           p_vk_kit_buffer_ring_init(p_vk_kit_buffer_t *mm, vk_mem_gpu_ring_t *ring,
                                   uint32_t int_slot, uint32_t int_gen,
                                   uint32_t frame_count, uint32_t slice_bytes,
                                   uint32_t base_offset, uint64_t retire_frame);
void          p_vk_kit_buffer_ring_destroy(p_vk_kit_buffer_t *mm, vk_mem_gpu_ring_t *ring, uint64_t retire_frame);
int           p_vk_kit_buffer_ring_reset_frame(vk_mem_gpu_ring_t *ring, uint32_t frame_idx);
int           p_vk_kit_buffer_ring_alloc(vk_mem_gpu_ring_t *ring, uint32_t bytes, uint32_t align,
                                    uint32_t *out_offset);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_BUFFER_H */
