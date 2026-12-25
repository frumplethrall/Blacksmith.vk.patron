/*
 * Blacksmith/patrons/patron_vk/src/p_vk_mesh_shader.h
 * Encapsulated VK_EXT_mesh_shader unit for subsys_vk.
 * Owns:
 *   - TaskEXT / MeshEXT / FS SPIR-V -> Metal 4.0 AIR 2.8 pipeline translation & PSO descriptor building
 *   - Direct & indirect mesh draw packet construction
 * Pure C11 API — ZERO static inline in header, ZERO mutable globals, ZERO Metal/ObjC/Vulkan headers.
 */
#ifndef P_VK_MESH_SHADER_H
#define P_VK_MESH_SHADER_H

#include "bs_core_abi.h"
#include "p_vk_kit_spirv.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p_vk_mesh_shader_compile_in {
    p_vk_kit_spirv_ctx_t              *dair;
    const uint32_t                *task_words;
    uint32_t                       task_wc;
    const uint32_t                *mesh_words;
    uint32_t                       mesh_wc;
    const uint32_t                *fs_words;
    uint32_t                       fs_wc;
    uint32_t                       flip_y;
    uint32_t                       depth_only;
    uint8_t                        fs_att_class[8];
    uint8_t                        fs_att_logic_fmt[8];
    uint8_t                        logic_op_enable;
    uint8_t                        logic_op;
    uint8_t                        has_subpass_fusion;
    int8_t                         subpass_color_out_slot[8];
    int8_t                         subpass_color_in_slot[8];
    uint32_t                       task_spec_count;
    uint32_t                       mesh_spec_count;
    uint32_t                       fs_spec_count;
    const p_vk_kit_spirv_spec_const_t *task_specs;
    const p_vk_kit_spirv_spec_const_t *mesh_specs;
    const p_vk_kit_spirv_spec_const_t *fs_specs;
    uint32_t                       argbuf_set_mask;
    uint32_t                       bind_map_count;
    const p_vk_kit_spirv_bind_entry_t *bind_map;
    const char                    *task_spv_entry;
    const char                    *mesh_spv_entry;
    const char                    *fs_spv_entry;
    uint32_t                       task_robust_flags;
    uint32_t                       mesh_robust_flags;
    uint32_t                       fs_robust_flags;
    uint32_t                       sample_shading;
    uint32_t                       sample_mask_kill;
    uint32_t                       fs_compile_flags;
    uint32_t                       multiview;
    uint32_t                       poly_point;
} p_vk_mesh_shader_compile_in_t;

typedef struct p_vk_mesh_shader_compile_out {
    uint8_t *obj_air;
    uint32_t obj_air_cap;
    uint32_t obj_air_len;
    uint8_t *mesh_air;
    uint32_t mesh_air_cap;
    uint32_t mesh_air_len;
    uint8_t *fs_air;
    uint32_t fs_air_cap;
    uint32_t fs_air_len;
    uint32_t wg_task[3];
    uint32_t wg_mesh[3];
    uint16_t fs_color_mask;
} p_vk_mesh_shader_compile_out_t;

typedef struct p_vk_mesh_shader_pso_build_in {
    uint32_t pso_slot;
    uint32_t pso_gen;
    uint32_t obj_lib_slot;
    uint32_t obj_lib_gen;
    uint32_t mesh_lib_slot;
    uint32_t mesh_lib_gen;
    uint32_t fs_lib_slot;
    uint32_t fs_lib_gen;
    int      has_task;
    int      has_fs;
    int      depth_only;
    int      compile_ok;
    int      raster_discard;
    uint32_t pso_flags;
    uint32_t draw_id_buf_slot;
    uint32_t noop_fs_lib_slot;
    uint32_t noop_fs_lib_gen;
    uint32_t wg_task[3];
    uint32_t wg_mesh[3];
    uint16_t fs_color_mask;
    uint32_t color_format;
    uint32_t sample_count;
    uint32_t blend_enable;
    uint32_t blend_factors;
    uint32_t color_write_mask;
    uint32_t extra_color_count;
    uint32_t extra_color_formats[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t extra_blend_enable[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t extra_blend_factors[BS_CORE_MAX_COLOR_ATTS - 1u];
    uint32_t extra_write_mask[BS_CORE_MAX_COLOR_ATTS - 1u];
} p_vk_mesh_shader_pso_build_in_t;

/* Compile TaskEXT (optional) + MeshEXT (required) + FS (optional) directly to Metal 4.0 AIR 2.8.
 * Returns 1 on success, 0 on failure. */
int p_vk_mesh_shader_compile_stages(const p_vk_mesh_shader_compile_in_t *in, p_vk_mesh_shader_compile_out_t *out);

/* Populate a Metal 4 bs_core_mesh_pso_desc_t from compiled mesh shader metadata & render state. */
void p_vk_mesh_shader_build_pso_pkt(const p_vk_mesh_shader_pso_build_in_t *in, bs_core_mesh_pso_desc_t *out);

/* Build direct & indirect Metal 4 mesh draw command packets with safe workgroup defaults. */
void p_vk_mesh_shader_build_draw_pkt(uint32_t gx, uint32_t gy, uint32_t gz,
                            const uint16_t obj_tpg[3], const uint16_t mesh_tpg[3],
                            bs_core_draw_mesh_t *out);

void p_vk_mesh_shader_build_draw_indirect_pkt(uint32_t buf_slot, uint32_t buf_gen, uint32_t byte_offset,
                                     uint32_t draw_count, uint32_t stride,
                                     const uint16_t obj_tpg[3], const uint16_t mesh_tpg[3],
                                     bs_core_draw_mesh_indirect_t *out);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_MESH_SHADER_H */
