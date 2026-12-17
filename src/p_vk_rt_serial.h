/*
 * Blacksmith/patrons/patron_vk/src/p_vk_rt_serial.h
 * Layer-2a sibling helper: Pure-C23 Vulkan RT acceleration-structure
 * serialization/deserialization, TLAS instance capture, and metadata sizing.
 *
 * ZERO peer .h includes, ZERO mutexes, ZERO static inline, ZERO mutable globals.
 */
#ifndef P_VK_RT_SERIAL_H
#define P_VK_RT_SERIAL_H

#include "bs_abi_handles.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_core_mem                    bs_mem_t;
typedef struct bs_forge_resource_service_v1   bs_forge_resource_service_v1_t;
typedef struct bs_forge_frame_contract_v1     bs_forge_frame_contract_v1_t;
typedef struct bs_anvil                       bs_anvil_t;
struct bs_core_cmd_enc;
typedef struct bs_core_rt_build_desc          bs_core_rt_build_desc_t;
typedef struct bs_core_rt_build_ids           bs_core_rt_build_ids_t;
typedef struct p_vk_kit_buffer                p_vk_kit_buffer_t;
typedef struct vk_pass_hazards                vk_pass_hazards_t;
typedef struct vk_cmd_rt_op                   vk_cmd_rt_op_t;

typedef struct vk_rt_as_meta {
    uint64_t as_byte_size;
    uint32_t usage_flags;
    uint32_t inst_count;
    uint32_t meta_base;
    uint32_t meta_cap;
    uint8_t  is_tlas;
    uint8_t  _pad[7];
    uint8_t *tlas_insts; /* inst_count * 64B raw VkAccelerationStructureInstanceKHR[] */
} vk_rt_as_meta_t;

typedef struct p_vk_rt_serial p_vk_rt_serial_t;

typedef void (*vk_rt_serial_build_tlas_fn)(void *cb_ctx, struct bs_core_cmd_enc *enc,
                                           uint32_t dst_slot, bs_as_id dst_as,
                                           uint32_t usage_flags, uint32_t inst_count,
                                           const uint8_t *patched_insts);

typedef struct p_vk_rt_serial_ctx {
    bs_mem_t                             *mem;
    const bs_forge_resource_service_v1_t *res_svc;
    const bs_forge_frame_contract_v1_t   *frame;
    bs_anvil_t                           *rg;
    p_vk_kit_buffer_t                    *mm;
    vk_pass_hazards_t                    *hazards;
    vk_rt_as_meta_t                      *as_meta;
    uint32_t                              as_meta_slots;
    vk_rt_serial_build_tlas_fn            build_tlas_fn;
    void                                 *cb_ctx;
} p_vk_rt_serial_ctx_t;

p_vk_rt_serial_t *p_vk_rt_serial_create(bs_mem_t *mem);
void              p_vk_rt_serial_destroy(p_vk_rt_serial_t *ser,
                                         const bs_forge_resource_service_v1_t *res_svc);

int      p_vk_rt_serial_decode_bda(p_vk_kit_buffer_t *mm, uint64_t addr, bs_buf_id *out_buf,
                                   uint32_t *out_vslot, uint64_t *out_off);
uint64_t p_vk_rt_serial_deserial_size(const p_vk_rt_serial_ctx_t *ctx, const vk_rt_as_meta_t *meta);
uint64_t p_vk_rt_serial_serial_size(const p_vk_rt_serial_ctx_t *ctx, const vk_rt_as_meta_t *meta);
void     p_vk_rt_serial_capture_tlas(const p_vk_rt_serial_ctx_t *ctx, uint32_t dst_slot,
                                     const bs_core_rt_build_desc_t *in_bd,
                                     const bs_core_rt_build_ids_t *ids_bd);
void     p_vk_rt_serial_meta_propagate(const p_vk_rt_serial_ctx_t *ctx,
                                       uint32_t src_slot, uint32_t dst_slot);
void     p_vk_rt_serial_exec_serialize(p_vk_rt_serial_t *ser, const p_vk_rt_serial_ctx_t *ctx,
                                       struct bs_core_cmd_enc *enc, const vk_cmd_rt_op_t *c,
                                       bs_as_id src_as, bs_buf_id dst_buf, uint64_t dst_off);
void     p_vk_rt_serial_exec_deserialize(const p_vk_rt_serial_t *ser, const p_vk_rt_serial_ctx_t *ctx,
                                         struct bs_core_cmd_enc *enc, const vk_cmd_rt_op_t *c,
                                         bs_as_id dst_as, bs_buf_id src_buf, uint64_t src_off);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_RT_SERIAL_H */
