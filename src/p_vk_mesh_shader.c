/*
 * Blacksmith/patrons/patron_vk/src/p_vk_mesh_shader.c
 * Encapsulated VK_EXT_mesh_shader Smelter AIR implementation for patron_vk.
 * Pure C11, compiled with -Wall -Wextra -Werror, ZERO mutable globals.
 */
#include "p_vk_mesh_shader.h"
#include "bs_bellows_mem_ops.h"
#include "p_vk_abi_maps.h"
#include "p_vk_internal.h"

#include <string.h>

static void mesh_fill_stage_req(const p_vk_mesh_shader_compile_in_t *in, uint32_t stage,
                                const uint32_t *words, uint32_t wc,
                                const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_cnt,
                                const char *spv_entry, uint32_t robust_flags, int copy_fs_att,
                                p_vk_kit_spirv_stage_req_t *req) {
    (void)bs_mem_zero(NULL, req, sizeof(*req));
    req->words            = words;
    req->word_count       = wc;
    req->stage            = stage;
    req->flip_y           = (stage == BS_SMELTER_STAGE_FS) ? 0u : (in->flip_y ? 1u : 0u);
    req->spec_count       = (spec_cnt <= P_VK_BIND_MAX_SPECS) ? spec_cnt : P_VK_BIND_MAX_SPECS;
    if (req->spec_count > 0u && specs) {
        (void)bs_mem_copy(NULL, req->specs, sizeof(req->specs), specs,
                          (uint64_t)req->spec_count * sizeof(req->specs[0]));
    }
    req->bind_map_count   = in->bind_map_count;
    req->bind_map         = in->bind_map_count ? in->bind_map : NULL;
    req->argbuf_set_mask  = in->argbuf_set_mask;
    req->spv_entry_name   = spv_entry;
    req->robust_flags     = robust_flags;
    req->sample_shading   = (stage == BS_SMELTER_STAGE_FS) ? in->sample_shading : 0u;
    req->sample_mask_kill = (stage == BS_SMELTER_STAGE_FS) ? in->sample_mask_kill : 0u;
    req->compile_flags    = (stage == BS_SMELTER_STAGE_FS) ? in->fs_compile_flags : 0u;
    req->multiview        = in->multiview ? 1u : 0u;
    req->poly_point       = (stage == BS_SMELTER_STAGE_MESH && in->poly_point) ? 1u : 0u;
    if (copy_fs_att && !in->depth_only) {
        (void)bs_mem_copy(NULL, req->fs_att_class, sizeof(req->fs_att_class),
                          in->fs_att_class, sizeof(req->fs_att_class));
        (void)bs_mem_copy(NULL, req->fs_att_logic_fmt, sizeof(req->fs_att_logic_fmt),
                          in->fs_att_logic_fmt, sizeof(req->fs_att_logic_fmt));
        req->logic_op_enable = in->logic_op_enable ? 1u : 0u;
        req->logic_op        = in->logic_op & 15u;
        if (in->has_subpass_fusion) {
            req->has_subpass_fusion = 1u;
            (void)bs_mem_copy(NULL, req->subpass_color_out_slot, sizeof(req->subpass_color_out_slot),
                              in->subpass_color_out_slot, sizeof(req->subpass_color_out_slot));
            (void)bs_mem_copy(NULL, req->subpass_color_in_slot, sizeof(req->subpass_color_in_slot),
                              in->subpass_color_in_slot, sizeof(req->subpass_color_in_slot));
        }
    }
}

static int mesh_compile_one_stage(const p_vk_mesh_shader_compile_in_t *in, uint32_t stage,
                                  const uint32_t *words, uint32_t wc,
                                  const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_cnt,
                                  const char *spv_entry, uint32_t robust_flags, int copy_fs_att,
                                  uint8_t *out_air, uint32_t out_cap, bs_smelter_artifact_t *out_art) {
    p_vk_kit_spirv_stage_req_t req;
    mesh_fill_stage_req(in, stage, words, wc, specs, spec_cnt, spv_entry, robust_flags, copy_fs_att, &req);
    return (p_vk_kit_spirv_compile_stage(in->dair, &req, out_air, out_cap, out_art) == BS_SMELTER_OK &&
            out_art->byte_len > 0u) ? 1 : 0;
}

int p_vk_mesh_shader_compile_stages(const p_vk_mesh_shader_compile_in_t *in, p_vk_mesh_shader_compile_out_t *out) {
    if (!in || !in->dair || !out || !in->mesh_words || in->mesh_wc == 0u ||
        !out->mesh_air || out->mesh_air_cap < 256u) {
        return 0;
    }
    int has_task = (in->task_words != NULL && in->task_wc > 0u);
    int has_fs   = (in->fs_words != NULL && in->fs_wc > 0u);
    if (has_task && (!out->obj_air || out->obj_air_cap < 256u)) return 0;
    if (has_fs   && (!out->fs_air  || out->fs_air_cap  < 256u)) return 0;

    out->obj_air_len   = 0u;
    out->mesh_air_len  = 0u;
    out->fs_air_len    = 0u;
    out->wg_task[0]    = 32u; out->wg_task[1] = 1u; out->wg_task[2] = 1u;
    out->wg_mesh[0]    = 32u; out->wg_mesh[1] = 1u; out->wg_mesh[2] = 1u;
    out->fs_color_mask = 0x100u;

    if (has_task) {
        bs_smelter_artifact_t tart;
        if (!mesh_compile_one_stage(in, BS_SMELTER_STAGE_TASK, in->task_words, in->task_wc,
                                    in->task_specs, in->task_spec_count, in->task_spv_entry,
                                    in->task_robust_flags, 0, out->obj_air, out->obj_air_cap, &tart)) {
            return 0;
        }
        out->obj_air_len = tart.byte_len;
        (void)bs_mem_copy(NULL, out->wg_task, sizeof(out->wg_task), tart.wg_size, sizeof(out->wg_task));
    }
    if (has_fs) {
        p_vk_kit_spirv_gfx_pair_req_t preq;
        (void)bs_mem_zero(NULL, &preq, sizeof(preq));
        mesh_fill_stage_req(in, BS_SMELTER_STAGE_MESH, in->mesh_words, in->mesh_wc,
                            in->mesh_specs, in->mesh_spec_count, in->mesh_spv_entry,
                            in->mesh_robust_flags, 0, &preq.vs);
        mesh_fill_stage_req(in, BS_SMELTER_STAGE_FS, in->fs_words, in->fs_wc,
                            in->fs_specs, in->fs_spec_count, in->fs_spv_entry,
                            in->fs_robust_flags, 1, &preq.fs);
        bs_smelter_artifact_t mart, fart;
        if (p_vk_kit_spirv_compile_gfx_pair(in->dair, &preq, out->mesh_air, out->mesh_air_cap, &mart,
                                            out->fs_air, out->fs_air_cap, &fart) != BS_SMELTER_OK ||
            mart.byte_len == 0u || fart.byte_len == 0u) {
            return 0;
        }
        out->mesh_air_len  = mart.byte_len;
        out->fs_air_len    = fart.byte_len;
        out->fs_color_mask = vk_pack_fs_cm(fart.color_out_mask, fart.fs_tbdr_flags) |
                             ((mart.used_ovf & 2u) ? (uint16_t)VK_FSCM_MESH_OVF_BIT : 0u);
        (void)bs_mem_copy(NULL, out->wg_mesh, sizeof(out->wg_mesh), mart.wg_size, sizeof(out->wg_mesh));
    } else {
        bs_smelter_artifact_t mart;
        if (!mesh_compile_one_stage(in, BS_SMELTER_STAGE_MESH, in->mesh_words, in->mesh_wc,
                                    in->mesh_specs, in->mesh_spec_count, in->mesh_spv_entry,
                                    in->mesh_robust_flags, 0, out->mesh_air, out->mesh_air_cap, &mart)) {
            return 0;
        }
        out->mesh_air_len = mart.byte_len;
        (void)bs_mem_copy(NULL, out->wg_mesh, sizeof(out->wg_mesh), mart.wg_size, sizeof(out->wg_mesh));
    }
    return 1;
}

static uint32_t mesh_wg_total(const uint32_t wg[3]) {
    uint64_t x = wg[0] ? wg[0] : 1u;
    uint64_t y = wg[1] ? wg[1] : 1u;
    uint64_t z = wg[2] ? wg[2] : 1u;
    uint64_t prod = x * y * z;
    if (prod < 1ull)    prod = 1ull;
    if (prod > 1024ull) prod = 1024ull;
    return (uint32_t)prod;
}

void p_vk_mesh_shader_build_pso_pkt(const p_vk_mesh_shader_pso_build_in_t *in, bs_core_mesh_pso_desc_t *out) {
    if (!in || !out) return;
    (void)bs_mem_zero(NULL, out, sizeof(*out));
    out->slot          = in->pso_slot;
    out->gen           = in->pso_gen;
    out->obj_lib_slot  = in->has_task ? in->obj_lib_slot : 0u;
    out->obj_lib_gen   = in->has_task ? in->obj_lib_gen  : 0u;
    out->mesh_lib_slot = in->mesh_lib_slot;
    out->mesh_lib_gen  = in->mesh_lib_gen;
    int use_discard = in->raster_discard ? 1 : 0;
    int use_noop_fs = (!use_discard && !in->has_fs && in->noop_fs_lib_slot != 0u) ? 1 : 0;
    out->raster_discard   = use_discard ? 1u : 0u;
    out->pso_flags        = in->pso_flags;
    out->draw_id_buf_slot = in->draw_id_buf_slot;
    if (use_discard) {
        out->fs_lib_slot = 0u;
        out->fs_lib_gen  = 0u;
    } else if (in->has_fs) {
        out->fs_lib_slot = in->fs_lib_slot;
        out->fs_lib_gen  = in->fs_lib_gen;
        strcpy(out->fs_entry, "fs_vk");
    } else if (use_noop_fs) {
        out->fs_lib_slot = in->noop_fs_lib_slot;
        out->fs_lib_gen  = in->noop_fs_lib_gen ? in->noop_fs_lib_gen : 1u;
        strcpy(out->fs_entry, "fs_standin");
    }
    if (in->has_task) strcpy(out->obj_entry, "obj_vk");
    strcpy(out->mesh_entry, "mesh_vk");

    out->payload_bytes     = 0u;
    out->max_obj_threads   = (in->has_task && in->compile_ok) ? mesh_wg_total(in->wg_task) : (in->has_task ? 32u : 0u);
    out->max_mesh_threads  = in->compile_ok ? mesh_wg_total(in->wg_mesh) : 32u;
    out->max_mesh_grid_tgs = 0u;
    out->color_format      = (in->depth_only || use_discard) ? 0u : (in->color_format ? in->color_format : BS_CORE_FMT_BGRA8_UNORM);
    out->sample_count      = in->sample_count ? in->sample_count : 1u;
    out->blend_enable      = (in->depth_only || use_discard || use_noop_fs) ? 0u : in->blend_enable;
    out->blend_factors     = (in->depth_only || use_discard || use_noop_fs) ? 0u : in->blend_factors;
    out->color_write_mask  = (in->depth_only || use_discard) ? 0u : (use_noop_fs ? 0x10u : in->color_write_mask);
    if (!in->depth_only && !use_discard && in->extra_color_count > 0u) {
        uint32_t ec = in->extra_color_count;
        if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
        out->extra_color_count = ec;
        (void)bs_mem_copy(NULL, out->extra_color_formats, sizeof(out->extra_color_formats),
                          in->extra_color_formats, (uint64_t)ec * sizeof(uint32_t));
        if (use_noop_fs) {
            for (uint32_t ei = 0u; ei < ec; ei++) out->extra_write_mask[ei] = 0x10u;
        } else {
            (void)bs_mem_copy(NULL, out->extra_blend_enable, sizeof(out->extra_blend_enable),
                              in->extra_blend_enable, (uint64_t)ec * sizeof(uint32_t));
            (void)bs_mem_copy(NULL, out->extra_blend_factors, sizeof(out->extra_blend_factors),
                              in->extra_blend_factors, (uint64_t)ec * sizeof(uint32_t));
            (void)bs_mem_copy(NULL, out->extra_write_mask, sizeof(out->extra_write_mask),
                              in->extra_write_mask, (uint64_t)ec * sizeof(uint32_t));
        }
    }
    if (in->compile_ok && in->has_fs && !use_discard) {
        out->pso_flags |= vk_unpack_fs_tbdr_pso_flags(in->fs_color_mask);
        if (!in->depth_only && (in->fs_color_mask & VK_FSCM_VALID_BIT)) {
            if (!(in->fs_color_mask & 1u)) out->color_write_mask = 0x10u;
            for (uint32_t ei = 0u; ei < out->extra_color_count && ei < BS_CORE_MAX_COLOR_ATTS - 1u; ei++) {
                if (!(in->fs_color_mask & (uint16_t)(1u << (ei + 1u)))) out->extra_write_mask[ei] = 0x10u;
            }
        }
    }
}

void p_vk_mesh_shader_build_draw_pkt(uint32_t gx, uint32_t gy, uint32_t gz,
                            const uint16_t obj_tpg[3], const uint16_t mesh_tpg[3],
                            bs_core_draw_mesh_t *out) {
    if (!out) return;
    (void)bs_mem_zero(NULL, out, sizeof(*out));
    out->tg_x       = gx;
    out->tg_y       = gy;
    out->tg_z       = gz;
    out->obj_tpg_x  = (obj_tpg  && obj_tpg[0])  ? (uint32_t)obj_tpg[0]  : 32u;
    out->obj_tpg_y  = (obj_tpg  && obj_tpg[1])  ? (uint32_t)obj_tpg[1]  : 1u;
    out->obj_tpg_z  = (obj_tpg  && obj_tpg[2])  ? (uint32_t)obj_tpg[2]  : 1u;
    out->mesh_tpg_x = (mesh_tpg && mesh_tpg[0]) ? (uint32_t)mesh_tpg[0] : 32u;
    out->mesh_tpg_y = (mesh_tpg && mesh_tpg[1]) ? (uint32_t)mesh_tpg[1] : 1u;
    out->mesh_tpg_z = (mesh_tpg && mesh_tpg[2]) ? (uint32_t)mesh_tpg[2] : 1u;
}

void p_vk_mesh_shader_build_draw_indirect_pkt(uint32_t buf_slot, uint32_t buf_gen, uint32_t byte_offset,
                                     uint32_t draw_count, uint32_t stride,
                                     const uint16_t obj_tpg[3], const uint16_t mesh_tpg[3],
                                     bs_core_draw_mesh_indirect_t *out) {
    if (!out) return;
    (void)bs_mem_zero(NULL, out, sizeof(*out));
    out->ind_slot        = buf_slot;
    out->ind_gen         = buf_gen;
    out->ind_byte_offset = byte_offset;
    out->draw_count      = draw_count;
    out->stride          = (stride >= 12u) ? stride : 12u;
    out->obj_tpg_x       = (obj_tpg  && obj_tpg[0])  ? (uint32_t)obj_tpg[0]  : 32u;
    out->obj_tpg_y       = (obj_tpg  && obj_tpg[1])  ? (uint32_t)obj_tpg[1]  : 1u;
    out->obj_tpg_z       = (obj_tpg  && obj_tpg[2])  ? (uint32_t)obj_tpg[2]  : 1u;
    out->mesh_tpg_x      = (mesh_tpg && mesh_tpg[0]) ? (uint32_t)mesh_tpg[0] : 32u;
    out->mesh_tpg_y      = (mesh_tpg && mesh_tpg[1]) ? (uint32_t)mesh_tpg[1] : 1u;
    out->mesh_tpg_z      = (mesh_tpg && mesh_tpg[2]) ? (uint32_t)mesh_tpg[2] : 1u;
}
