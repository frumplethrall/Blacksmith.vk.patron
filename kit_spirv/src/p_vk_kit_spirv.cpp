/*
 * Blacksmith/patrons/patron_vk/kit_spirv/src/p_vk_kit_spirv.cpp
 * Vulkan Patron Private SPIR-V Kit -> Neutral Shader Ops -> Forge "forge.shader.v1".
 *
 * Pure translation front-end (Constitutional Gate #6): decodes Vulkan SPIR-V bytecode
 * into uncompiled neutral bs_smelter_mod_t shader-op containers and submits them to
 * Smelter strictly through the injected Forge Shader Service Contract ("forge.shader.v1").
 * ZERO local optimization, SSA, CFG, verification, linking, or AIR emission passes.
 * ZERO mutable globals (Gate A6).
 */
#include "p_vk_kit_spirv.h"
#include "bs_forge_shader_contract.h"
#include "p_vk_kit_spirv_internal.hpp"

#include <cstring>

struct p_vk_kit_spirv_ctx {
    bs_mem_t                            *mem;
    bs_smelter_ctx_t                    *smelter;
    const bs_forge_shader_contract_v1_t *shader_vt;
    uint32_t                             target_air_ver;
    uint32_t                             opt_level;
    uint32_t                             flags;
};

static constexpr const char *kStageEntryNames[BS_SMELTER_STAGE_RCALL + 1u] = {
    "vs_vk",    /* BS_SMELTER_STAGE_VS    = 0 */
    "fs_vk",    /* BS_SMELTER_STAGE_FS    = 1 */
    "cs_vk",    /* BS_SMELTER_STAGE_CS    = 2 */
    nullptr,    /* BS_SMELTER_STAGE_TCS   = 3 (use compile_tess_air) */
    nullptr,    /* BS_SMELTER_STAGE_TES   = 4 (use compile_tess_air) */
    "obj_vk",   /* BS_SMELTER_STAGE_TASK  = 5 */
    "mesh_vk",  /* BS_SMELTER_STAGE_MESH  = 6 */
    nullptr,    /* BS_SMELTER_STAGE_GS    = 7 (use compile_gs_air) */
    "rgen_vk",  /* BS_SMELTER_STAGE_RGEN  = 8 */
    "rchit_vk", /* BS_SMELTER_STAGE_RCHIT = 9 */
    "rmiss_vk", /* BS_SMELTER_STAGE_RMISS = 10 */
    "rahit_vk", /* BS_SMELTER_STAGE_RAHIT = 11 */
    "rint_vk",  /* BS_SMELTER_STAGE_RINT  = 12 */
    "rcall_vk", /* BS_SMELTER_STAGE_RCALL = 13 */
};
static_assert(sizeof(kStageEntryNames) / sizeof(kStageEntryNames[0]) == BS_SMELTER_STAGE_RCALL + 1u);

static const char *kit_stage_entry_name(uint32_t stage) {
    return (stage <= BS_SMELTER_STAGE_RCALL) ? kStageEntryNames[stage] : nullptr;
}

static void kit_note_reject(const p_vk_kit_spirv_ctx_t *ctx, uint32_t stage, uint32_t wc,
                            const char *reason, uint32_t code, uint32_t line,
                            const char *detail, const char *op) {
    if (ctx && ctx->smelter && ctx->shader_vt && ctx->shader_vt->note_reject) {
        ctx->shader_vt->note_reject(ctx->smelter, stage, wc, reason, code, line, detail, op);
    }
}

static int kit_reject_rc(const p_vk_kit_spirv_ctx_t *ctx, uint32_t stage, uint32_t wc,
                         const char *reason, uint32_t code, uint32_t line, int rc, const char *op) {
    kit_note_reject(ctx, stage, wc, reason, code, line, nullptr, op);
    return rc;
}

static int kit_lower_stage_to_mod(p_vk_kit_spirv_ctx_t *ctx,
                                  const p_vk_kit_spirv_stage_req_t *req,
                                  bs::smelter::Module &mod,
                                  uint32_t out_wg[3], uint16_t *out_cm,
                                  uint8_t *out_used_pull, uint8_t *out_used_ovf,
                                  uint8_t *out_used_bindless, uint8_t *out_used_bda,
                                  bool fs_prim_id_stage_in = false,
                                  uint32_t provoking_flat_mask = 0u,
                                  bs_mem::Map<bs_mem::Str, uint32_t> *mesh_prim_spill_map = nullptr) {
    if (!ctx || !req || !req->words || req->word_count < 6u) {
        return kit_reject_rc(ctx, req ? req->stage : 0u, req ? req->word_count : 0u,
                             "invalid_stage_req", req ? req->word_count : 0u, __LINE__,
                             BS_SMELTER_ERR_INVALID, __func__);
    }
    const char *def_entry = kit_stage_entry_name(req->stage);
    if (!def_entry) {
        kit_note_reject(ctx, req->stage, req->word_count, "stage_wave_pending", req->stage, __LINE__, nullptr, __func__);
        return BS_SMELTER_ERR_REJECTED;
    }
    const char *entry_nm = (req->entry_name && req->entry_name[0] != '\0') ? req->entry_name : def_entry;
    uint32_t spec_n = (req->spec_count <= P_VK_BIND_MAX_SPECS) ? req->spec_count : P_VK_BIND_MAX_SPECS;
    if (out_used_pull) *out_used_pull = (req->stage == BS_SMELTER_STAGE_VS && req->pull_vtx != nullptr) ? 1u : 0u;

    forge_air::LowerOpts lo;
    lo.shader_vt             = ctx->shader_vt;
    lo.stage                 = req->stage;
    lo.entry_name            = entry_nm;
    lo.spv_entry_name        = (req->spv_entry_name && req->spv_entry_name[0] != '\0') ? req->spv_entry_name : nullptr;
    lo.flip_y                = ((req->stage == BS_SMELTER_STAGE_VS || req->stage == BS_SMELTER_STAGE_MESH) && req->flip_y != 0u);
    lo.spec_count            = spec_n;
    lo.specs                 = (spec_n > 0u) ? req->specs : nullptr;
    lo.pull_vtx              = req->pull_vtx;
    lo.bind_map_count        = (req->bind_map && req->bind_map_count > 0u) ? req->bind_map_count : 0u;
    lo.bind_map              = (lo.bind_map_count > 0u) ? req->bind_map : nullptr;
    lo.argbuf_set_mask       = req->argbuf_set_mask;
    lo.spec_ubo_mode         = (req->spec_ubo_mode != 0u);
    lo.hw_spec_const_mode    = (req->hw_spec_const_mode != 0u);
    lo.disable_rasterization = (req->disable_rasterization != 0u);
    lo.strip_point_size      = (req->strip_point_size != 0u);
    lo.robust_flags          = req->robust_flags;
    lo.sample_shading        = (req->sample_shading != 0u);
    lo.sample_mask_kill      = req->sample_mask_kill;
    lo.multiview             = (req->multiview != 0u);
    lo.dispatch_base         = (req->stage == BS_SMELTER_STAGE_CS && req->dispatch_base != 0u);
    lo.poly_point            = (req->stage == BS_SMELTER_STAGE_MESH && req->poly_point != 0u);
    lo.fs_prim_id_stage_in   = fs_prim_id_stage_in;
    lo.provoking_flat_mask   = provoking_flat_mask;
    for (uint32_t ci = 0u; ci < 8u; ci++) {
        lo.fs_att_class[ci]     = req->fs_att_class[ci];
        lo.fs_att_logic_fmt[ci] = req->fs_att_logic_fmt[ci];
    }
    lo.logic_op_enable       = (req->stage == BS_SMELTER_STAGE_FS && req->logic_op_enable != 0u);
    lo.logic_op              = req->logic_op & 15u;
    lo.has_subpass_fusion    = (req->stage == BS_SMELTER_STAGE_FS && req->has_subpass_fusion != 0u);
    if (lo.has_subpass_fusion) {
        for (uint32_t ci = 0u; ci < 8u; ci++) {
            lo.subpass_color_out_slot[ci] = req->subpass_color_out_slot[ci];
            lo.subpass_color_in_slot[ci]  = req->subpass_color_in_slot[ci];
        }
    }
    lo.rt_ctx_need_mask      = req->rt_ctx_need_mask;
    lo.rt_pipe_hints         = req->rt_pipe_hints;
    lo.air_trace             = ((ctx->flags & BS_SMELTER_CTX_FLAG_TRACE_REJECTS) != 0u);
    lo.strict_verify         = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u);
    lo.opt_level             = ctx->opt_level;
    lo.out_color_mask        = out_cm;
    lo.out_wg                = out_wg;
    lo.out_used_ovf          = out_used_ovf;
    lo.out_used_bindless     = out_used_bindless;
    lo.out_used_bda          = out_used_bda;
    lo.mesh_prim_spill_map   = mesh_prim_spill_map;

    forge_air::SpvLowerer l;
    if (!l.parse(req->words, req->word_count, lo) || !l.lower_into(mod, lo)) {
        kit_note_reject(ctx, req->stage, req->word_count, l.fail_reason, l.fail_code, l.fail_line,
                        l.fail_detail.empty() ? nullptr : l.fail_detail.c_str(), __func__);
        return BS_SMELTER_ERR_REJECTED;
    }
    return BS_SMELTER_OK;
}

static bs_smelter_mod_compile_opts_t kit_make_compile_opts(const p_vk_kit_spirv_ctx_t *ctx, uint32_t stage,
                                                           uint32_t wc, uint32_t wg_total,
                                                           uint32_t compile_flags,
                                                           const char *ssa_tag, const char *fin_tag) {
    bs_smelter_mod_compile_opts_t opts{};
    opts.stage          = stage;
    opts.word_count     = wc;
    opts.wg_total       = wg_total;
    opts.opt_level      = ctx->opt_level;
    opts.target_air_ver = ctx->target_air_ver;
    opts.strict_verify  = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u) ? 1u : 0u;
    opts.ssa_tag        = ssa_tag;
    opts.fin_tag        = fin_tag;
    opts.compile_flags  = compile_flags;
    return opts;
}

static int kit_compile_obj_mesh_pair(p_vk_kit_spirv_ctx_t *ctx, uint32_t stage, uint32_t wc,
                                     bs_smelter_mod_t *omod, bs_smelter_mod_t *mmod,
                                     const p_vk_kit_spirv_stage_req_t *fs_req,
                                     const char *o_ssa, const char *o_fin,
                                     const char *m_ssa, const char *m_fin,
                                     uint8_t *out_obj_air, uint32_t obj_cap, bs_smelter_artifact_t *out_oart,
                                     uint8_t *out_mesh_air, uint32_t mesh_cap, bs_smelter_artifact_t *out_mart,
                                     uint8_t *out_fs_air, uint32_t fs_cap, bs_smelter_artifact_t *out_fart,
                                     bool fs_prim_id_stage_in = false) {
    bs_smelter_mod_compile_opts_t oopts = kit_make_compile_opts(ctx, stage, wc, 0u, 0u, o_ssa, o_fin);
    int rc = ctx->shader_vt->mod_compile(ctx->smelter, omod, &oopts, out_obj_air, obj_cap, out_oart);
    if (rc != BS_SMELTER_OK) return rc;
    if (fs_req && fs_req->words && fs_req->word_count >= 6u && out_fs_air && fs_cap >= 256u) {
        p_vk_kit_spirv_stage_req_t freq;
        bs_mem::copy_obj(freq, *fs_req, ctx->mem);
        freq.stage = BS_SMELTER_STAGE_FS;
        bs_smelter_mod_t *fmod = ctx->shader_vt->mod_create(ctx->smelter);
        if (!fmod) return BS_SMELTER_ERR_INVALID;
        auto *fm = static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(fmod));
        uint32_t fwg[3] = { 1u, 1u, 1u };
        uint16_t fcm = 0u;
        uint8_t  fovf = 0u, fbl = 0u, fbda = 0u;
        rc = kit_lower_stage_to_mod(ctx, &freq, *fm, fwg, &fcm, nullptr, &fovf, &fbl, &fbda, fs_prim_id_stage_in);
        if (rc == BS_SMELTER_OK) {
            bs_smelter_gfx_link_opts_t lopts{};
            lopts.opt_level      = ctx->opt_level;
            lopts.target_air_ver = ctx->target_air_ver;
            lopts.strict_verify  = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u) ? 1u : 0u;
            lopts.vs_word_count  = wc;
            lopts.fs_word_count  = freq.word_count;
            lopts.compile_flags  = freq.compile_flags;
            rc = ctx->shader_vt->mod_compile_gfx_pair(ctx->smelter, mmod, fmod, &lopts,
                                                      out_mesh_air, mesh_cap, out_mart,
                                                      out_fs_air, fs_cap, out_fart, nullptr);
        }
        ctx->shader_vt->mod_destroy(fmod);
        if (rc == BS_SMELTER_OK && out_fart) {
            out_fart->used_ovf      = fovf;
            out_fart->used_bindless = fbl;
            out_fart->used_bda      = fbda;
        }
        return rc;
    }
    bs_smelter_mod_compile_opts_t mopts = kit_make_compile_opts(ctx, stage, wc, 0u, 0u, m_ssa, m_fin);
    return ctx->shader_vt->mod_compile(ctx->smelter, mmod, &mopts, out_mesh_air, mesh_cap, out_mart);
}

extern "C" {

p_vk_kit_spirv_ctx_t *p_vk_kit_spirv_ctx_create(const p_vk_kit_spirv_deps_t *deps) {
    if (!deps || !deps->smelter || !deps->shader_vt ||
        !deps->shader_vt->mod_create || !deps->shader_vt->mod_destroy ||
        !deps->shader_vt->mod_ops_ptr || !deps->shader_vt->mod_compile ||
        !deps->shader_vt->mod_compile_gfx_pair) {
        return nullptr;
    }
    bs_mem_t *mem = deps->mem;
    p_vk_kit_spirv_ctx_t *ctx = bs_mem::create_on<p_vk_kit_spirv_ctx>(mem);
    if (!ctx) return nullptr;
    ctx->mem            = mem;
    ctx->smelter        = deps->smelter;
    ctx->shader_vt      = deps->shader_vt;
    ctx->target_air_ver = deps->target_air_ver;
    ctx->opt_level      = deps->opt_level;
    ctx->flags          = deps->flags;
    return ctx;
}

void p_vk_kit_spirv_ctx_destroy(p_vk_kit_spirv_ctx_t *ctx) {
    if (!ctx) return;
    bs_mem_t *mem = ctx->mem;
    bs_mem::destroy_on(mem, ctx);
}

int p_vk_kit_spirv_compile_stage(p_vk_kit_spirv_ctx_t *ctx,
                                 const p_vk_kit_spirv_stage_req_t *req,
                                 uint8_t *out_air, uint32_t out_cap,
                                 bs_smelter_artifact_t *out_art) {
    if (out_art) bs_mem_zero(ctx ? ctx->mem : nullptr, out_art, sizeof(*out_art));
    if (!ctx || !req || !out_air || out_cap < 256u) {
        return kit_reject_rc(ctx, req ? req->stage : 0u, req ? req->word_count : 0u,
                             "invalid_compile_stage", out_cap, __LINE__, BS_SMELTER_ERR_INVALID, __func__);
    }
    bs_smelter_mod_t *smod = ctx->shader_vt->mod_create(ctx->smelter);
    if (!smod) return BS_SMELTER_ERR_INVALID;
    auto *mod = static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(smod));

    uint32_t wg[3] = { 1u, 1u, 1u };
    uint16_t cm = 0u;
    uint8_t  used_pull = 0u, used_ovf = 0u, used_bl = 0u, used_bda = 0u;
    int rc = kit_lower_stage_to_mod(ctx, req, *mod, wg, &cm, &used_pull, &used_ovf, &used_bl, &used_bda);
    if (rc == BS_SMELTER_OK) {
        uint32_t wg_total = (req->stage == BS_SMELTER_STAGE_CS) ? (wg[0] * wg[1] * wg[2]) : 0u;
        bs_smelter_mod_compile_opts_t copts = kit_make_compile_opts(ctx, req->stage, req->word_count, wg_total, req->compile_flags, nullptr, nullptr);
        rc = ctx->shader_vt->mod_compile(ctx->smelter, smod, &copts, out_air, out_cap, out_art);
    }
    ctx->shader_vt->mod_destroy(smod);
    if (rc != BS_SMELTER_OK) return rc;

    if (out_art) {
        out_art->wg_size[0]    = wg[0];
        out_art->wg_size[1]    = wg[1];
        out_art->wg_size[2]    = wg[2];
        if (cm != 0u) out_art->color_out_mask = cm;
        out_art->used_ovf      = used_ovf;
        out_art->used_pull_vtx = used_pull;
        out_art->used_bindless = used_bl;
        out_art->used_bda      = used_bda;
    }
    return BS_SMELTER_OK;
}

static bool mesh_mod_emits_prim_id(const bs::smelter::Module &m) {
    for (const auto &fn : m.funcs) {
        if (fn.stage != bs::smelter::Stage::Mesh) continue;
        for (const auto &om : fn.mesh_prim_attrs) {
            if (om.kind == bs::smelter::OutputKind::MeshPrimitiveData && om.semantic == "user(bs_prim_id)") return true;
        }
    }
    return false;
}

int p_vk_kit_spirv_compile_gfx_pair(p_vk_kit_spirv_ctx_t *ctx,
                                    const p_vk_kit_spirv_gfx_pair_req_t *req,
                                    uint8_t *out_vs_air, uint32_t vs_cap,
                                    bs_smelter_artifact_t *out_vs_art,
                                    uint8_t *out_fs_air, uint32_t fs_cap,
                                    bs_smelter_artifact_t *out_fs_art) {
    if (out_vs_art) bs_mem_zero(ctx ? ctx->mem : nullptr, out_vs_art, sizeof(*out_vs_art));
    if (out_fs_art) bs_mem_zero(ctx ? ctx->mem : nullptr, out_fs_art, sizeof(*out_fs_art));
    if (!ctx || !req || !out_vs_air || vs_cap < 256u || !out_fs_air || fs_cap < 256u) {
        return kit_reject_rc(ctx, BS_SMELTER_STAGE_VS, 0u, "invalid_gfx_pair", vs_cap, __LINE__, BS_SMELTER_ERR_INVALID, __func__);
    }
    p_vk_kit_spirv_stage_req_t vs_req, fs_req;
    bs_mem::copy_obj(vs_req, req->vs, ctx->mem);
    bs_mem::copy_obj(fs_req, req->fs, ctx->mem);
    vs_req.stage = (req->vs.stage == BS_SMELTER_STAGE_MESH) ? BS_SMELTER_STAGE_MESH : BS_SMELTER_STAGE_VS;
    fs_req.stage = BS_SMELTER_STAGE_FS;

    bs_smelter_mod_t *vs_smod = ctx->shader_vt->mod_create(ctx->smelter);
    bs_smelter_mod_t *fs_smod = ctx->shader_vt->mod_create(ctx->smelter);
    if (!vs_smod || !fs_smod) {
        ctx->shader_vt->mod_destroy(vs_smod);
        ctx->shader_vt->mod_destroy(fs_smod);
        return BS_SMELTER_ERR_INVALID;
    }
    auto *vs_mod = static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(vs_smod));
    auto *fs_mod = static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(fs_smod));

    uint32_t vwg[3] = { 1u, 1u, 1u }, fwg[3] = { 1u, 1u, 1u };
    uint16_t vcm = 0u, fcm = 0u;
    uint8_t  used_pull = 0u, v_ovf = 0u, v_bl = 0u, v_bda = 0u, f_ovf = 0u, f_bl = 0u, f_bda = 0u;
    bs_mem::Map<bs_mem::Str, uint32_t> mesh_prim_spill;
    auto *spill_ptr = (vs_req.stage == BS_SMELTER_STAGE_MESH) ? &mesh_prim_spill : nullptr;
    int rc = kit_lower_stage_to_mod(ctx, &vs_req, *vs_mod, vwg, &vcm, &used_pull, &v_ovf, &v_bl, &v_bda,
                                    false, 0u, spill_ptr);
    if (rc == BS_SMELTER_OK) {
        const bool fs_pid = (vs_req.stage == BS_SMELTER_STAGE_MESH) && mesh_mod_emits_prim_id(*vs_mod);
        rc = kit_lower_stage_to_mod(ctx, &fs_req, *fs_mod, fwg, &fcm, nullptr, &f_ovf, &f_bl, &f_bda,
                                    fs_pid, req->provoking_flat_mask, spill_ptr);
    }
    if (rc == BS_SMELTER_OK) {
        bs_smelter_gfx_link_opts_t lopts{};
        lopts.color_att_mask      = req->color_att_mask;
        lopts.provoking_flat_mask = req->provoking_flat_mask;
        lopts.opt_level           = ctx->opt_level;
        lopts.target_air_ver      = ctx->target_air_ver;
        lopts.strict_verify       = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u) ? 1u : 0u;
        lopts.vs_word_count       = req->vs.word_count;
        lopts.fs_word_count       = req->fs.word_count;
        lopts.compile_flags       = req->fs.compile_flags;
        rc = ctx->shader_vt->mod_compile_gfx_pair(ctx->smelter, vs_smod, fs_smod, &lopts,
                                                  out_vs_air, vs_cap, out_vs_art,
                                                  out_fs_air, fs_cap, out_fs_art, nullptr);
    }
    ctx->shader_vt->mod_destroy(vs_smod);
    ctx->shader_vt->mod_destroy(fs_smod);
    if (rc != BS_SMELTER_OK) return rc;

    if (out_vs_art) {
        out_vs_art->wg_size[0]    = vwg[0];
        out_vs_art->wg_size[1]    = vwg[1];
        out_vs_art->wg_size[2]    = vwg[2];
        out_vs_art->used_ovf      = v_ovf;
        out_vs_art->used_pull_vtx = used_pull;
        out_vs_art->used_bindless = v_bl;
        out_vs_art->used_bda      = v_bda;
    }
    if (out_fs_art) {
        out_fs_art->used_ovf      = f_ovf;
        out_fs_art->used_bindless = f_bl;
        out_fs_art->used_bda      = f_bda;
    }
    return BS_SMELTER_OK;
}

static void kit_fill_tess_in(const p_vk_kit_spirv_ctx_t *ctx,
                             const p_vk_kit_spirv_tess_req_t *req,
                             forge_air::TessCompileIn &ti) {
    uint32_t vn = (req->vs_spec_count  <= P_VK_BIND_MAX_SPECS) ? req->vs_spec_count  : P_VK_BIND_MAX_SPECS;
    uint32_t cn = (req->tcs_spec_count <= P_VK_BIND_MAX_SPECS) ? req->tcs_spec_count : P_VK_BIND_MAX_SPECS;
    uint32_t en = (req->tes_spec_count <= P_VK_BIND_MAX_SPECS) ? req->tes_spec_count : P_VK_BIND_MAX_SPECS;
    uint32_t gn = (req->gs_spec_count  <= P_VK_BIND_MAX_SPECS) ? req->gs_spec_count  : P_VK_BIND_MAX_SPECS;

    ti.shader_vt = ctx->shader_vt;
    ti.vs_words = req->vs_words; ti.vs_wc = req->vs_word_count; ti.vs_spv_entry = req->vs_spv_entry; ti.vs_robust_flags = req->vs_robust_flags;
    ti.tcs_words = req->tcs_words; ti.tcs_wc = req->tcs_word_count; ti.tcs_spv_entry = req->tcs_spv_entry; ti.tcs_robust_flags = req->tcs_robust_flags;
    ti.tes_words = req->tes_words; ti.tes_wc = req->tes_word_count; ti.tes_spv_entry = req->tes_spv_entry; ti.tes_robust_flags = req->tes_robust_flags;
    ti.gs_words  = req->gs_words;  ti.gs_wc  = req->gs_word_count;  ti.gs_spv_entry  = req->gs_spv_entry;  ti.gs_robust_flags  = req->gs_robust_flags;
    ti.patch_cp = req->patch_control_points;
    ti.domain_origin = req->tess_domain_origin;
    ti.disable_rasterization = (req->disable_rasterization != 0u);
    ti.poly_point            = (req->poly_point != 0u);
    ti.vs_spec_count = vn;  ti.vs_specs  = vn ? req->vs_specs  : nullptr;
    ti.tcs_spec_count = cn; ti.tcs_specs = cn ? req->tcs_specs : nullptr;
    ti.tes_spec_count = en; ti.tes_specs = en ? req->tes_specs : nullptr;
    ti.gs_spec_count  = gn; ti.gs_specs  = gn ? req->gs_specs  : nullptr;
    ti.pull_vtx = req->pull_vtx;
    ti.bind_map_count = (req->bind_map && req->bind_map_count > 0u) ? req->bind_map_count : 0u;
    ti.bind_map = (ti.bind_map_count > 0u) ? req->bind_map : nullptr;
    ti.argbuf_set_mask = req->argbuf_set_mask;
    ti.multiview = (req->multiview != 0u);
    ti.rasterization_stream = req->rasterization_stream;
    ti.opt_level = ctx->opt_level;
    ti.strict_verify = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u);
}

int p_vk_kit_spirv_compile_tess_air(p_vk_kit_spirv_ctx_t *ctx,
                                    const p_vk_kit_spirv_tess_req_t *req,
                                    uint8_t *out_obj_air, uint32_t obj_cap,
                                    uint8_t *out_mesh_air, uint32_t mesh_cap,
                                    p_vk_kit_spirv_tess_artifact_t *out_art) {
    if (out_art) bs_mem_zero(ctx ? ctx->mem : nullptr, out_art, sizeof(*out_art));
    if (!ctx || !req || !out_obj_air || obj_cap < 256u || !out_mesh_air || mesh_cap < 256u) {
        return kit_reject_rc(ctx, BS_SMELTER_STAGE_TES, req ? req->tes_word_count : 0u,
                             "invalid_tess_req", obj_cap, __LINE__, BS_SMELTER_ERR_INVALID, __func__);
    }
    forge_air::TessCompileIn ti;
    kit_fill_tess_in(ctx, req, ti);
    bool tess_prim_id = (!req->gs_words && req->fs_req && req->fs_req->words && req->fs_req->word_count >= 6u &&
                         forge_air::spv_uses_builtin(req->fs_req->words, req->fs_req->word_count, forge_air::kBiPrimitiveId));
    ti.emit_prim_id = tess_prim_id;

    bs_smelter_mod_t *omod = ctx->shader_vt->mod_create(ctx->smelter);
    bs_smelter_mod_t *mmod = ctx->shader_vt->mod_create(ctx->smelter);
    if (!omod || !mmod) {
        ctx->shader_vt->mod_destroy(omod);
        ctx->shader_vt->mod_destroy(mmod);
        return BS_SMELTER_ERR_INVALID;
    }
    forge_air::TessCompileOut to;
    forge_air::StageFailInfo fi;
    bool lok = forge_air::lower_tess_modules(
        ti, *static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(omod)),
        *static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(mmod)), to, &fi);
    bs_smelter_artifact_t oart{}, mart{};
    int rc = BS_SMELTER_OK;
    if (!lok) {
        kit_note_reject(ctx, BS_SMELTER_STAGE_TES, req->tes_word_count,
                        fi.reason ? fi.reason : "tess", fi.code, fi.line ? fi.line : __LINE__,
                        fi.detail.empty() ? nullptr : fi.detail.c_str(), __func__);
        rc = BS_SMELTER_ERR_REJECTED;
    } else {
        rc = kit_compile_obj_mesh_pair(ctx, BS_SMELTER_STAGE_TES, req->tes_word_count, omod, mmod,
                                       req->fs_req, to.obj_ssa_tag, to.obj_fin_tag, to.mesh_ssa_tag, to.mesh_fin_tag,
                                       out_obj_air, obj_cap, &oart, out_mesh_air, mesh_cap, &mart,
                                       req->out_fs_air, req->fs_air_cap, req->out_fs_art, tess_prim_id);
    }
    ctx->shader_vt->mod_destroy(omod);
    ctx->shader_vt->mod_destroy(mmod);
    if (rc != BS_SMELTER_OK) return rc;

    if (out_art) {
        out_art->obj_air_len       = oart.byte_len;
        out_art->mesh_air_len      = mart.byte_len;
        out_art->payload_bytes     = to.payload_bytes;
        out_art->max_obj_threads   = to.max_obj_threads;
        out_art->max_mesh_threads  = to.max_mesh_threads;
        out_art->max_mesh_grid_tgs = to.max_mesh_grid_tgs;
        out_art->in_cp_count       = to.in_cp_count;
        out_art->out_cp_count      = to.out_cp_count;
        out_art->domain            = to.domain;
        out_art->obj_grid_z        = to.obj_grid_z;
        out_art->out_topology      = to.out_topology;
        out_art->air_ver_minor     = oart.air_ver_minor;
        out_art->metal_ver_major   = oart.metal_ver_major;
        out_art->metal_ver_minor   = oart.metal_ver_minor;
    }
    return BS_SMELTER_OK;
}

int p_vk_kit_spirv_compile_gs_air(p_vk_kit_spirv_ctx_t *ctx,
                                  const p_vk_kit_spirv_gs_req_t *req,
                                  uint8_t *out_obj_air, uint32_t obj_cap,
                                  uint8_t *out_mesh_air, uint32_t mesh_cap,
                                  p_vk_kit_spirv_gs_artifact_t *out_art) {
    if (out_art) bs_mem_zero(ctx ? ctx->mem : nullptr, out_art, sizeof(*out_art));
    if (!ctx || !req || !out_obj_air || obj_cap < 256u || !out_mesh_air || mesh_cap < 256u) {
        return kit_reject_rc(ctx, BS_SMELTER_STAGE_GS, req ? req->gs_word_count : 0u,
                             "invalid_gs_req", obj_cap, __LINE__, BS_SMELTER_ERR_INVALID, __func__);
    }
    uint32_t vn = (req->vs_spec_count <= P_VK_BIND_MAX_SPECS) ? req->vs_spec_count : P_VK_BIND_MAX_SPECS;
    uint32_t gn = (req->gs_spec_count <= P_VK_BIND_MAX_SPECS) ? req->gs_spec_count : P_VK_BIND_MAX_SPECS;

    forge_air::GsCompileIn gi;
    gi.shader_vt = ctx->shader_vt;
    gi.vs_words = req->vs_words; gi.vs_wc = req->vs_word_count; gi.vs_spv_entry = req->vs_spv_entry; gi.vs_robust_flags = req->vs_robust_flags;
    gi.gs_words = req->gs_words; gi.gs_wc = req->gs_word_count; gi.gs_spv_entry = req->gs_spv_entry; gi.gs_robust_flags = req->gs_robust_flags;
    gi.flip_y = (req->flip_y != 0u);
    gi.synth_vs_mode = req->synth_vs_mode;
    gi.synth_vs_topo = req->synth_vs_topo;
    gi.poly_point    = (req->poly_point != 0u);
    gi.vs_spec_count = vn; gi.vs_specs = vn ? req->vs_specs : nullptr;
    gi.gs_spec_count = gn; gi.gs_specs = gn ? req->gs_specs : nullptr;
    gi.pull_vtx = req->pull_vtx;
    gi.bind_map_count = (req->bind_map && req->bind_map_count > 0u) ? req->bind_map_count : 0u;
    gi.bind_map = (gi.bind_map_count > 0u) ? req->bind_map : nullptr;
    gi.argbuf_set_mask = req->argbuf_set_mask;
    gi.multiview = (req->multiview != 0u);
    gi.rasterization_stream = req->rasterization_stream;
    gi.opt_level = ctx->opt_level;
    gi.strict_verify = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u);

    bs_smelter_mod_t *omod = ctx->shader_vt->mod_create(ctx->smelter);
    bs_smelter_mod_t *mmod = ctx->shader_vt->mod_create(ctx->smelter);
    if (!omod || !mmod) {
        ctx->shader_vt->mod_destroy(omod);
        ctx->shader_vt->mod_destroy(mmod);
        return BS_SMELTER_ERR_INVALID;
    }
    forge_air::GsCompileOut go;
    forge_air::StageFailInfo fi;
    bool lok = forge_air::lower_gs_modules(
        gi, *static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(omod)),
        *static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(mmod)), go, &fi);
    bs_smelter_artifact_t oart{}, mart{};
    int rc = BS_SMELTER_OK;
    if (!lok) {
        kit_note_reject(ctx, BS_SMELTER_STAGE_GS, req->gs_word_count,
                        fi.reason ? fi.reason : "gs", fi.code, fi.line ? fi.line : __LINE__,
                        fi.detail.empty() ? nullptr : fi.detail.c_str(), __func__);
        rc = BS_SMELTER_ERR_REJECTED;
    } else {
        rc = kit_compile_obj_mesh_pair(ctx, BS_SMELTER_STAGE_GS, req->gs_word_count, omod, mmod,
                                       req->fs_req, go.obj_ssa_tag, go.obj_fin_tag, go.mesh_ssa_tag, go.mesh_fin_tag,
                                       out_obj_air, obj_cap, &oart, out_mesh_air, mesh_cap, &mart,
                                       req->out_fs_air, req->fs_air_cap, req->out_fs_art);
    }
    ctx->shader_vt->mod_destroy(omod);
    ctx->shader_vt->mod_destroy(mmod);
    if (rc != BS_SMELTER_OK) return rc;

    if (out_art) {
        out_art->obj_air_len       = oart.byte_len;
        out_art->mesh_air_len      = mart.byte_len;
        out_art->payload_bytes     = go.payload_bytes;
        out_art->max_obj_threads   = go.max_obj_threads;
        out_art->max_mesh_threads  = go.max_mesh_threads;
        out_art->max_mesh_grid_tgs = go.max_mesh_grid_tgs;
        out_art->in_verts          = go.in_verts;
        out_art->max_out_verts     = go.max_out_verts;
        out_art->out_topology      = go.out_topology;
        out_art->air_ver_minor     = oart.air_ver_minor;
        out_art->metal_ver_major   = oart.metal_ver_major;
        out_art->metal_ver_minor   = oart.metal_ver_minor;
    }
    return BS_SMELTER_OK;
}

int p_vk_kit_spirv_compile_rt_mono(p_vk_kit_spirv_ctx_t *ctx,
                                   const p_vk_kit_spirv_rt_mono_req_t *req,
                                   uint8_t *out_air, uint32_t out_cap,
                                   bs_smelter_artifact_t *out_art) {
    if (out_art) bs_mem_zero(ctx ? ctx->mem : nullptr, out_art, sizeof(*out_art));
    if (!ctx || !req || !req->stages || req->stage_count == 0u ||
        req->stage_count > P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES || !out_air || out_cap < 256u) {
        return kit_reject_rc(ctx, BS_SMELTER_STAGE_RGEN, 0u, "invalid_rt_mono_req",
                             req ? req->stage_count : 0u, __LINE__, BS_SMELTER_ERR_INVALID, __func__);
    }
    uint32_t total_wc = 0u;
    for (uint32_t i = 0u; i < req->stage_count; i++) total_wc += req->stages[i].word_count;

    forge_air::RtMonoCompileIn ri;
    ri.shader_vt        = ctx->shader_vt;
    ri.stage_count      = req->stage_count;
    ri.stages           = req->stages;
    ri.argbuf_set_mask  = req->argbuf_set_mask;
    ri.bind_map_count   = (req->bind_map && req->bind_map_count > 0u) ? req->bind_map_count : 0u;
    ri.bind_map         = (ri.bind_map_count > 0u) ? req->bind_map : nullptr;
    ri.rt_ctx_need_mask = req->rt_ctx_need_mask;
    ri.rt_pipe_hints    = req->rt_pipe_hints;
    ri.entry_name       = (req->entry_name && req->entry_name[0] != '\0') ? req->entry_name : "rt_mono_vk";
    ri.opt_level        = ctx->opt_level;
    ri.strict_verify    = ((ctx->flags & BS_SMELTER_CTX_FLAG_STRICT_VERIFY) != 0u);

    bs_smelter_mod_t *smod = ctx->shader_vt->mod_create(ctx->smelter);
    if (!smod) return BS_SMELTER_ERR_INVALID;
    auto *mod = static_cast<bs::smelter::Module *>(ctx->shader_vt->mod_ops_ptr(smod));

    forge_air::RtMonoCompileOut ro;
    forge_air::StageFailInfo fi;
    int rc = BS_SMELTER_OK;
    if (!forge_air::lower_rt_mono_module(ri, *mod, ro, &fi)) {
        kit_note_reject(ctx, BS_SMELTER_STAGE_RGEN, total_wc,
                        fi.reason ? fi.reason : "rt_mono", fi.code, fi.line ? fi.line : __LINE__,
                        fi.detail.empty() ? nullptr : fi.detail.c_str(), __func__);
        rc = BS_SMELTER_ERR_REJECTED;
    } else {
        bs_smelter_mod_compile_opts_t copts = kit_make_compile_opts(
            ctx, BS_SMELTER_STAGE_CS, total_wc, 64u, 0u, "rt_mono_verify_ssa", "rt_mono_verify");
        rc = ctx->shader_vt->mod_compile(ctx->smelter, smod, &copts, out_air, out_cap, out_art);
    }
    ctx->shader_vt->mod_destroy(smod);
    if (rc != BS_SMELTER_OK) return rc;

    if (out_art) {
        out_art->wg_size[0]    = 8u;
        out_art->wg_size[1]    = 8u;
        out_art->wg_size[2]    = 1u;
        out_art->used_ovf      = ro.used_ovf;
        out_art->used_bindless = ro.used_bindless;
        out_art->used_bda      = ro.used_bda;
    }
    return BS_SMELTER_OK;
}

void p_vk_kit_spirv_get_stats(const p_vk_kit_spirv_ctx_t *ctx, bs_smelter_stats_t *out_stats) {
    if (!out_stats) return;
    bs_mem_zero(ctx ? ctx->mem : nullptr, out_stats, sizeof(*out_stats));
    if (!ctx || !ctx->smelter || !ctx->shader_vt || !ctx->shader_vt->get_stats) return;
    ctx->shader_vt->get_stats(ctx->smelter, out_stats);
}

void p_vk_kit_spirv_dump_reject_stats(const p_vk_kit_spirv_ctx_t *ctx) {
    if (!ctx || !ctx->smelter || !ctx->shader_vt || !ctx->shader_vt->dump_reject_stats) return;
    ctx->shader_vt->dump_reject_stats(ctx->smelter);
}

uint32_t p_vk_kit_spirv_format_reject_stats(const p_vk_kit_spirv_ctx_t *ctx, char *out_buf, uint32_t out_cap) {
    if (!ctx || !ctx->smelter || !ctx->shader_vt || !ctx->shader_vt->format_reject_stats) {
        if (out_buf && out_cap > 0u) out_buf[0] = '\0';
        return 0u;
    }
    return ctx->shader_vt->format_reject_stats(ctx->smelter, out_buf, out_cap);
}

int p_vk_kit_spirv_detect_stage(const uint32_t *words, uint32_t word_count, uint32_t *out_stage) {
    if (!words || word_count < 6u || !out_stage) return BS_SMELTER_ERR_INVALID;
    forge_air::SpvCursor cur;
    if (!forge_air::spv_cursor_init(&cur, words, word_count)) return BS_SMELTER_ERR_INVALID;
    forge_air::SpvInst ins;
    while (forge_air::spv_cursor_next(&cur, &ins)) {
        if (ins.op == forge_air::OpEntryPoint && ins.len >= 3u) {
            uint32_t em = words[ins.pos + 1u];
            switch (em) {
                case 0u:    *out_stage = BS_SMELTER_STAGE_VS;    return BS_SMELTER_OK;
                case 1u:    *out_stage = BS_SMELTER_STAGE_TCS;   return BS_SMELTER_OK;
                case 2u:    *out_stage = BS_SMELTER_STAGE_TES;   return BS_SMELTER_OK;
                case 3u:    *out_stage = BS_SMELTER_STAGE_GS;    return BS_SMELTER_OK;
                case 4u:    *out_stage = BS_SMELTER_STAGE_FS;    return BS_SMELTER_OK;
                case 5u:    *out_stage = BS_SMELTER_STAGE_CS;    return BS_SMELTER_OK;
                case 5364u: *out_stage = BS_SMELTER_STAGE_TASK;  return BS_SMELTER_OK;
                case 5365u: *out_stage = BS_SMELTER_STAGE_MESH;  return BS_SMELTER_OK;
                case 5313u: *out_stage = BS_SMELTER_STAGE_RGEN;  return BS_SMELTER_OK;
                case 5314u: *out_stage = BS_SMELTER_STAGE_RINT;  return BS_SMELTER_OK;
                case 5315u: *out_stage = BS_SMELTER_STAGE_RAHIT; return BS_SMELTER_OK;
                case 5316u: *out_stage = BS_SMELTER_STAGE_RCHIT; return BS_SMELTER_OK;
                case 5317u: *out_stage = BS_SMELTER_STAGE_RMISS; return BS_SMELTER_OK;
                case 5318u: *out_stage = BS_SMELTER_STAGE_RCALL; return BS_SMELTER_OK;
                default:    return BS_SMELTER_ERR_REJECTED;
            }
        }
    }
    return cur.error ? BS_SMELTER_ERR_INVALID : BS_SMELTER_ERR_REJECTED;
}

}  // extern "C"
