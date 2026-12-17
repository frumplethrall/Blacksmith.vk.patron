/*
 * Blacksmith/patrons/patron_vk/src/p_vk_diag_dump.c
 * Layer-2b sibling helper: Pure-C23 frame capture dumpers (SPIR-V shaders &
 * uncapped bind-map manifest, texture value inspection, uncapped deduplicated
 * descriptor sets, bit-exact raw target dumps, and chunked GPU buffer dumps).
 */
#include "p_vk_diag_dump.h"

#include "bs_abi_vk_wire.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_core_abi.h"
#include "bs_forge_display_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_nibbler.h"
#include "bs_smelter.h"
#include "p_vk_abi_maps.h"
#include "p_vk_descriptors.h"
#include "p_vk_images.h"
#include "p_vk_internal.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_sampler.h"
#include "p_vk_rt_pipes.h"
#include "p_vk_shader_sched.h"

#include <stdio.h>
#include <string.h>

#define VK_DIAG_DUMP_MAX_INSPECT_TEX  256u
#define VK_DIAG_DUMP_MAX_ARRAY_SLICES 8u
#define VK_DIAG_DUMP_CHUNK_BYTES      (16u * 1024u * 1024u)
#define VK_DIAG_DUMP_AUTO_UBO_MAX     (2u * 1024u * 1024u)
#define VK_DIAG_DUMP_AUTO_IND_MAX     (4u * 1024u * 1024u)
#define VK_DIAG_DUMP_EXPLICIT_MAX     (512ull * 1024ull * 1024ull)
#define VK_DIAG_DUMP_MTL_FMT_D32S8    260u

static const char *const kDumpStageName[14] = {
    [BS_SMELTER_STAGE_VS]    = "vs",
    [BS_SMELTER_STAGE_FS]    = "fs",
    [BS_SMELTER_STAGE_CS]    = "cs",
    [BS_SMELTER_STAGE_TCS]   = "tcs",
    [BS_SMELTER_STAGE_TES]   = "tes",
    [BS_SMELTER_STAGE_TASK]  = "task",
    [BS_SMELTER_STAGE_MESH]  = "mesh",
    [BS_SMELTER_STAGE_GS]    = "gs",
    [BS_SMELTER_STAGE_RGEN]  = "rgen",
    [BS_SMELTER_STAGE_RCHIT] = "rchit",
    [BS_SMELTER_STAGE_RMISS] = "rmiss",
    [BS_SMELTER_STAGE_RAHIT] = "rahit",
    [BS_SMELTER_STAGE_RINT]  = "rint",
    [BS_SMELTER_STAGE_RCALL] = "rcall",
};

static const char *dump_stage_name(uint32_t stage) {
    return (stage < 14u && kDumpStageName[stage]) ? kDumpStageName[stage] : "unk";
}

int p_vk_diag_dump_is_key_tier2_bc(const vk_diag_dump_ctx_t *ctx, const vk_tex_info_t *info) {
    if (!info || info->is_view || info->is_bufview || info->is_memoryless || info->sample_count > 1u) return 0;
    uint32_t blk = (ctx && ctx->frame && ctx->frame->fmt_block_info)
                       ? ctx->frame->fmt_block_info(info->pixel_format, NULL, NULL) : 0u;
    if (!(info->is_tier2_bc || blk > 0u)) return 0;
    return (info->width >= 4096u || info->height >= 4096u || info->real_view_ref_cnt > 0u) ? 1 : 0;
}

/* ============================================================================
 * SPIR-V Shader & Uncapped PipelineLayout Bind-Map Manifest Dumper
 * ============================================================================ */

static void dump_write_shader_manifest_row(const vk_diag_dump_ctx_t *ctx, bs_os_file_t *mf,
                                           const vk_diag_cap_shader_t *e,
                                           p_vk_kit_spirv_bind_entry_t *bmap) {
    const char *st = dump_stage_name(e->stage);
    uint32_t wc = 0u;
    (void)p_vk_shader_sched_shader_words(ctx->comp, e->mod_id, &wc);
    uint64_t sh = p_vk_shader_sched_shader_hash(ctx->comp, e->mod_id);
    bs_os_file_printf(mf, "mod_%u_%s.spv mod=%u stage=%s hash=0x%016llx words=%u vid=%u phys=%u binds=%u",
            e->mod_id, st, e->mod_id, st, (unsigned long long)sh, wc,
            e->sample_vid, e->sample_phys, e->bind_count);
    if (e->sample_pl_id != 0u && ctx->desc != NULL && bmap != NULL) {
        uint32_t ab_mask = 0u, bcnt = 0u;
        if (p_vk_descriptors_get_pl_bind_map(ctx->desc, e->sample_pl_id, &ab_mask,
                                             bmap, P_VK_BIND_MAX_BIND_MAP, &bcnt)) {
            bs_os_file_printf(mf, " pl=%u ab=0x%x bmap=[", e->sample_pl_id, ab_mask);
            for (uint32_t bi = 0u; bi < bcnt; bi++) {
                bs_os_file_printf(mf, "%s%u:%u:%u:%u:%u->%u", bi ? "," : "",
                        (uint32_t)bmap[bi].set, bmap[bi].binding, (uint32_t)bmap[bi].kind,
                        (uint32_t)bmap[bi].flags, (uint32_t)bmap[bi].slice_id,
                        (uint32_t)bmap[bi].msl_idx);
            }
            bs_os_file_printf(mf, "]");
        }
    }
    bs_os_file_printf(mf, "\n");
}

void p_vk_diag_dump_shaders(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                            const vk_diag_cap_shader_t *shaders, uint32_t shader_cnt,
                            uint32_t shaders_dropped) {
    if (!ctx || !ctx->comp || !shaders || shader_cnt == 0u ||
        !tag || !tag[0] || !out_dir || !out_dir[0]) {
        return;
    }
    char sdir[768];
    snprintf(sdir, sizeof(sdir), "%s/shaders_%s", out_dir, tag);
    (void)bs_os_mkdir_p(sdir);

    for (uint32_t i = 0u; i < shader_cnt; i++) {
        const vk_diag_cap_shader_t *e = &shaders[i];
        uint32_t wc = 0u;
        const uint32_t *words = p_vk_shader_sched_shader_words(ctx->comp, e->mod_id, &wc);
        if (!words || wc == 0u) continue;
        char spath[896];
        snprintf(spath, sizeof(spath), "%s/mod_%u_%s.spv", sdir, e->mod_id, dump_stage_name(e->stage));
        bs_os_file_t *sf = bs_os_file_open(spath, BS_OS_FILE_WRITE_TRUNC);
        if (sf) {
            (void)bs_os_file_write(sf, words, (size_t)wc * sizeof(uint32_t));
            (void)bs_os_file_close(sf);
        }
    }

    p_vk_kit_spirv_bind_entry_t *bmap = (p_vk_kit_spirv_bind_entry_t *)bs_mem_host_calloc(
        ctx->mem, P_VK_BIND_MAX_BIND_MAP, sizeof(*bmap));
    char mpath[896];
    snprintf(mpath, sizeof(mpath), "%s/manifest.txt", sdir);
    if (ctx->lock_io) ctx->lock_io(ctx->lock_ctx);
    bs_os_file_t *mf = bs_os_file_open(mpath, BS_OS_FILE_APPEND);
    if (mf) {
        for (uint32_t i = 0u; i < shader_cnt; i++) {
            dump_write_shader_manifest_row(ctx, mf, &shaders[i], bmap);
        }
        if (shaders_dropped > 0u) {
            bs_os_file_printf(mf, "SHADERS_TRUNCATED=%u\n", shaders_dropped);
        }
        (void)bs_os_file_close(mf);
    }
    if (ctx->unlock_io) ctx->unlock_io(ctx->lock_ctx);
    bs_mem_host_free(ctx->mem, bmap);
}

/* ============================================================================
 * Texture Value Summary Inspection Dumper
 * ============================================================================ */

typedef struct dump_inspect_item {
    uint32_t vtex_id;
    uint32_t phys_slot;
    uint32_t phys_gen;
    uint32_t vk_format;
    uint32_t vk_usage;
    uint16_t depth;
    uint16_t array_layers;
    uint8_t  prio; /* 0=RT, 1=STORAGE, 2=3D, 3=CUBE, 4=BC_VT */
} dump_inspect_item_t;

typedef struct dump_inspect_collect {
    const vk_diag_dump_ctx_t *ctx;
    dump_inspect_item_t      *items;
    uint32_t                  count;
    uint32_t                  cap;
    uint8_t                   want_prio;
} dump_inspect_collect_t;

typedef struct dump_inspect_summary {
    uint32_t total;
    uint32_t all_zero;
    uint32_t with_nan;
    uint32_t with_inf;
    uint32_t with_neg;
} dump_inspect_summary_t;

static int dump_classify_inspect_prio(const vk_diag_dump_ctx_t *ctx, const vk_tex_info_t *info) {
    if (!info || info->is_view || info->is_bufview || info->is_memoryless || info->sample_count > 1u) {
        return -1;
    }
    uint32_t blk = (ctx && ctx->frame && ctx->frame->fmt_block_info)
                       ? ctx->frame->fmt_block_info(info->pixel_format, NULL, NULL) : 0u;
    if (info->is_tier2_bc || blk > 0u) {
        return p_vk_diag_dump_is_key_tier2_bc(ctx, info) ? 4 : -1;
    }
    if (info->is_rt) return 0;
    if ((info->vk_usage & VK_WIRE_IMG_USAGE_STORAGE) != 0u && !info->is_3d && !info->is_cube) return 1;
    if (info->is_3d) return 2;
    if (info->is_cube) return 3;
    return -1;
}

static int dump_inspect_collect_cb(uint32_t vtex_id, const vk_tex_info_t *info, void *user_ctx) {
    dump_inspect_collect_t *col = (dump_inspect_collect_t *)user_ctx;
    if (col->count >= col->cap) return 1;
    if (dump_classify_inspect_prio(col->ctx, info) != (int)col->want_prio) return 0;
    uint32_t pslot = 0u, pgen = 0u;
    if (!p_vk_images_peek_phys_rg_atomic(col->ctx->tex, col->ctx->rg, vtex_id, &pslot, &pgen) || pslot == 0u) {
        return 0;
    }
    dump_inspect_item_t *it = &col->items[col->count++];
    it->vtex_id      = vtex_id;
    it->phys_slot    = pslot;
    it->phys_gen     = pgen;
    it->vk_format    = info->vk_format;
    it->vk_usage     = info->vk_usage;
    it->depth        = info->depth ? info->depth : 1u;
    it->array_layers = info->array_layers ? info->array_layers : 1u;
    it->prio         = col->want_prio;
    return (col->count >= col->cap) ? 1 : 0;
}

static void dump_inspect_write_slice(const vk_diag_dump_ctx_t *ctx, bs_os_file_t *f,
                                     const char *kind, uint32_t vtex_id,
                                     uint32_t pslot, uint32_t pgen, uint32_t vk_fmt,
                                     uint32_t slice_or_z, dump_inspect_summary_t *sum,
                                     bs_core_tex_stats_t *out_st) {
    bs_core_tex_stats_t st;
    (void)bs_mem_zero(ctx->mem, &st, sizeof(st));
    uint8_t is_dr = (pslot == 0u) ? 1u : 0u;
    bs_tex_id tid = is_dr ? (bs_tex_id){ 0ull } : p_vk_images_resolve_id(ctx->tex, pslot, pgen);
    if (ctx->disp_svc->vt->inspect_texture(ctx->disp_svc->display, tid, is_dr, 0u, slice_or_z, &st) != BS_CORE_OK) {
        return;
    }
    if (out_st) (void)bs_mem_copy(ctx->mem, out_st, sizeof(*out_st), &st, sizeof(st));
    if (!st.format_known) {
        bs_os_file_printf(f, "kind=%s vtex=%u phys=%u:%u vk_fmt=%u mtl_fmt=%u dims=%ux%ux%ux%u slice=%u status=UNDECODED\n",
                kind, vtex_id, pslot, pgen, vk_fmt, st.pixel_format,
                st.width, st.height, st.depth, st.array_layers, slice_or_z);
        return;
    }
    double zero_pct = (st.sampled_texels > 0u)
                          ? (100.0 * (double)st.zero_texels / (double)st.sampled_texels) : 0.0;
    if (st.is_bc_raw) {
        bs_os_file_printf(f, "kind=%s vtex=%u phys=%u:%u vk_fmt=%u mtl_fmt=%u dims=%ux%ux%ux%u slice=%u "
                   "regions=%u/%u bc_blocks=%u zero=%.1f%% raw_nz=%u raw_ff=%u u32=[0x%08x,0x%08x,0x%08x,0x%08x]\n",
                kind, vtex_id, pslot, pgen, vk_fmt, st.pixel_format,
                st.width, st.height, st.depth, st.array_layers, slice_or_z,
                st.regions_nonzero, st.regions_sampled,
                st.sampled_texels, zero_pct, st.raw_nonzero_units, st.raw_allones_units,
                st.raw_sample_u32[0], st.raw_sample_u32[1], st.raw_sample_u32[2], st.raw_sample_u32[3]);
    } else {
        bs_os_file_printf(f, "kind=%s vtex=%u phys=%u:%u vk_fmt=%u mtl_fmt=%u dims=%ux%ux%ux%u slice=%u regions=%u/%u sampled=%u "
                   "zero=%.1f%% nan=%u inf=%u neg=%u "
                   "min=(%.4g,%.4g,%.4g,%.4g) max=(%.4g,%.4g,%.4g,%.4g) mean=(%.4g,%.4g,%.4g,%.4g)",
                kind, vtex_id, pslot, pgen, vk_fmt, st.pixel_format,
                st.width, st.height, st.depth, st.array_layers, slice_or_z,
                st.regions_nonzero, st.regions_sampled, st.sampled_texels,
                zero_pct, st.nan_texels, st.inf_texels, st.neg_texels,
                st.min_rgba[0], st.min_rgba[1], st.min_rgba[2], st.min_rgba[3],
                st.max_rgba[0], st.max_rgba[1], st.max_rgba[2], st.max_rgba[3],
                st.mean_rgba[0], st.mean_rgba[1], st.mean_rgba[2], st.mean_rgba[3]);
        if (st.raw_nonzero_units > 0u || st.raw_allones_units > 0u) {
            bs_os_file_printf(f, " raw_nz=%u raw_ff=%u u32=[0x%08x,0x%08x,0x%08x,0x%08x]",
                    st.raw_nonzero_units, st.raw_allones_units,
                    st.raw_sample_u32[0], st.raw_sample_u32[1], st.raw_sample_u32[2], st.raw_sample_u32[3]);
        }
        bs_os_file_printf(f, "\n");
    }
    sum->total++;
    if (st.sampled_texels > 0u && st.zero_texels == st.sampled_texels) sum->all_zero++;
    if (st.nan_texels > 0u) sum->with_nan++;
    if (st.inf_texels > 0u) sum->with_inf++;
    if (st.neg_texels > 0u) sum->with_neg++;
}

static void dump_inspect_item_slices(const vk_diag_dump_ctx_t *ctx, bs_os_file_t *f,
                                     const dump_inspect_item_t *it, const char *kind,
                                     dump_inspect_summary_t *sum) {
    if (it->prio == 2u) {
        uint32_t mid = it->depth / 2u;
        bs_core_tex_stats_t st;
        (void)bs_mem_zero(ctx->mem, &st, sizeof(st));
        dump_inspect_write_slice(ctx, f, kind, it->vtex_id, it->phys_slot, it->phys_gen,
                                 it->vk_format, mid, sum, &st);
        if (it->depth > 1u && st.format_known && st.zero_texels == st.sampled_texels) {
            dump_inspect_write_slice(ctx, f, kind, it->vtex_id, it->phys_slot, it->phys_gen,
                                     it->vk_format, 0u, sum, NULL);
        }
        return;
    }
    uint32_t nslices = (it->prio == 3u) ? 6u : (it->array_layers ? (uint32_t)it->array_layers : 1u);
    if (it->prio != 3u && nslices > VK_DIAG_DUMP_MAX_ARRAY_SLICES) nslices = VK_DIAG_DUMP_MAX_ARRAY_SLICES;
    for (uint32_t sl = 0u; sl < nslices; sl++) {
        dump_inspect_write_slice(ctx, f, kind, it->vtex_id, it->phys_slot, it->phys_gen,
                                 it->vk_format, sl, sum, NULL);
    }
}

void p_vk_diag_dump_inspect(const vk_diag_dump_ctx_t *ctx, const char *ipath,
                            uint32_t pres_slot, uint32_t pres_gen) {
    if (!ctx || !ctx->disp_svc || !ctx->disp_svc->vt->inspect_texture || !ipath) return;
    bs_os_file_t *f = bs_os_file_open(ipath, BS_OS_FILE_WRITE_TRUNC);
    if (!f) return;

    static const char *const kPrioName[5] = { "RT", "STORAGE", "3D", "CUBE", "BC_VT" };
    dump_inspect_summary_t sum;
    (void)bs_mem_zero(ctx->mem, &sum, sizeof(sum));

    {
        bs_core_tex_stats_t pst;
        (void)bs_mem_zero(ctx->mem, &pst, sizeof(pst));
        if (ctx->disp_svc->vt->inspect_texture(ctx->disp_svc->display, (bs_tex_id){ 0ull }, 1u, 0u, 0u, &pst) == BS_CORE_OK &&
            pst.width > 0u) {
            dump_inspect_write_slice(ctx, f, "PRESENT", 0u, 0u, 0u, 0u, 0u, &sum, NULL);
        } else if (pres_slot > 0u) {
            dump_inspect_write_slice(ctx, f, "PRESENT", 0u, pres_slot, pres_gen ? pres_gen : 1u, 0u, 0u, &sum, NULL);
        }
    }

    dump_inspect_item_t *items = (dump_inspect_item_t *)bs_mem_host_calloc(
        ctx->mem, VK_DIAG_DUMP_MAX_INSPECT_TEX, sizeof(*items));
    if (items) {
        dump_inspect_collect_t col = { ctx, items, 0u, VK_DIAG_DUMP_MAX_INSPECT_TEX, 0u };
        for (uint8_t p = 0u; p < 5u && col.count < col.cap; p++) {
            col.want_prio = p;
            p_vk_images_for_each_live(ctx->tex, dump_inspect_collect_cb, &col);
        }
        for (uint32_t i = 0u; i < col.count; i++) {
            const dump_inspect_item_t *it = &items[i];
            const char *kind = (it->prio < 5u) ? kPrioName[it->prio] : "TEX";
            dump_inspect_item_slices(ctx, f, it, kind, &sum);
        }
        bs_mem_host_free(ctx->mem, items);
    }
    bs_os_file_printf(f, "INSPECT_SUMMARY total=%u all_zero=%u with_nan=%u with_inf=%u with_neg=%u\n",
            sum.total, sum.all_zero, sum.with_nan, sum.with_inf, sum.with_neg);
    (void)bs_os_file_close(f);
}

/* ============================================================================
 * Uncapped Deduplicated Descriptor Set Dumper (descriptors_<tag>.txt)
 * ============================================================================ */

typedef struct dump_ds_bind_ctx {
    const vk_diag_dump_ctx_t *ctx;
    bs_os_file_t             *f;
    uint32_t                  total_binds;
} dump_ds_bind_ctx_t;

static int dump_ds_bind_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    dump_ds_bind_ctx_t *bc = (dump_ds_bind_ctx_t *)user_ctx;
    if (!b || !bc || !bc->f) return 0;
    bc->total_binds++;
    if (vk_dt_is_sampled_image(b->desc_type) || b->desc_type == VK_DT_STORAGE_IMAGE) {
        uint32_t ps = 0u, pg = 0u;
        (void)p_vk_images_peek_phys_rg_atomic(bc->ctx->tex, bc->ctx->rg, b->slot, &ps, &pg);
        vk_tex_info_t ti;
        int has_ti = p_vk_images_get_info(bc->ctx->tex, b->slot, &ti);
        bs_os_file_printf(bc->f, "  b=%u e=%u dt=%u vtex=%u:%u phys=%u:%u smp=%u fmt=%u %ux%ux%u "
                                 "parent=%u bmip=%u blay=%u mlod=%.2f swiz=0x%04x up=%u fl=0x%x\n",
                b->binding, b->array_elem, b->desc_type, b->slot, b->gen, ps, pg, b->smp_slot,
                has_ti ? ti.pixel_format : 0u,
                has_ti ? ti.width : 0u, has_ti ? ti.height : 0u,
                has_ti ? (ti.depth ? ti.depth : 1u) : 0u,
                has_ti ? ti.parent_vtex : 0u, has_ti ? (uint32_t)ti.view_base_mip : 0u,
                has_ti ? (uint32_t)ti.view_base_layer : 0u,
                has_ti ? ti.view_min_lod : 0.0f, has_ti ? ti.view_swizzle : 0u,
                has_ti ? (uint32_t)ti.uploaded : 0u, b->flags);
    } else if (vk_dt_is_buffer(b->desc_type)) {
        bs_os_file_printf(bc->f, "  b=%u e=%u dt=%u vbuf=%u:%u off=%u rng=%u tot=%u fl=0x%x\n",
                b->binding, b->array_elem, b->desc_type, b->slot, b->gen,
                b->buf_offset, b->buf_range, b->buf_total_size, b->flags);
    } else {
        bs_os_file_printf(bc->f, "  b=%u e=%u dt=%u slot=%u:%u smp=%u off=%u rng=%u fl=0x%x\n",
                b->binding, b->array_elem, b->desc_type, b->slot, b->gen,
                b->smp_slot, b->buf_offset, b->buf_range, b->flags);
    }
    return 0;
}

void p_vk_diag_dump_descriptors(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                                const vk_diag_cap_ds_t *sets, uint32_t set_cnt) {
    if (!ctx || !ctx->desc || !out_dir || !out_dir[0] || !tag || !tag[0] || !sets || set_cnt == 0u) {
        return;
    }
    char dpath[768];
    snprintf(dpath, sizeof(dpath), "%s/descriptors_%s.txt", out_dir, tag);
    bs_os_file_t *f = bs_os_file_open(dpath, BS_OS_FILE_WRITE_TRUNC);
    if (!f) return;
    dump_ds_bind_ctx_t bctx = { ctx, f, 0u };
    for (uint32_t i = 0u; i < set_cnt; i++) {
        const vk_diag_cap_ds_t *s = &sets[i];
        int valid    = p_vk_descriptors_ds_is_valid(ctx->desc, s->ds_id);
        int argbuf   = valid ? p_vk_descriptors_ds_is_argbuf(ctx->desc, s->ds_id) : 0;
        int bindless = valid ? p_vk_descriptors_ds_is_bindless(ctx->desc, s->ds_id) : 0;
        bs_os_file_printf(f, "DS id=%u set=%u pl=%u binds=%u valid=%d argbuf=%d bindless=%d\n",
                s->ds_id, s->set_idx, s->pl_id, s->bind_count, valid, argbuf, bindless);
        if (valid) {
            (void)p_vk_descriptors_ds_for_each_binding(ctx->desc, s->ds_id, dump_ds_bind_cb, &bctx);
        }
    }
    bs_os_file_printf(f, "DESCRIPTORS_SUMMARY sets=%u total_bindings=%u\n", set_cnt, bctx.total_binds);
    (void)bs_os_file_close(f);
}

/* ============================================================================
 * Texture Snapshot, Sampler, Bindless & RT Pipeline Dumpers
 * ============================================================================ */

typedef struct dump_t2_ctx {
    const vk_diag_dump_ctx_t *dctx;
    bs_os_file_t             *tf;
    uint32_t                  count;
} dump_t2_ctx_t;

static int dump_t2_key_cb(uint32_t vtex_id, const vk_tex_info_t *info, void *user_ctx) {
    dump_t2_ctx_t *ctx = (dump_t2_ctx_t *)user_ctx;
    if (!p_vk_diag_dump_is_key_tier2_bc(ctx->dctx, info)) return 0;
    uint32_t ps = 0u, pg = 0u;
    (void)p_vk_images_peek_phys_rg_atomic(ctx->dctx->tex, ctx->dctx->rg, vtex_id, &ps, &pg);
    if (ctx->count == 0u) bs_os_file_printf(ctx->tf, "=== TIER2_KEY_TEXTURES ===\n");
    ctx->count++;
    bs_os_file_printf(ctx->tf, "t2 vtex=%u phys=%u:%u %ux%u lays=%u mips=%u vk_fmt=%u mtl_fmt=%u up=%u views=%u\n",
            vtex_id, ps, pg, info->width, info->height,
            info->array_layers ? info->array_layers : 1u,
            info->mip_levels ? info->mip_levels : 1u,
            info->vk_format, info->pixel_format, info->uploaded, info->real_view_ref_cnt);
    return (ctx->count >= 256u) ? 1 : 0;
}

void p_vk_diag_dump_textures(const vk_diag_dump_ctx_t *ctx, const char *tpath) {
    if (!ctx || !tpath || !tpath[0]) return;
    bs_os_file_t *tf = bs_os_file_open(tpath, BS_OS_FILE_WRITE_TRUNC);
    if (!tf) return;
    uint32_t live = 0u;
    for (uint32_t ti = 1u; ti < BS_ANVIL_MAX_SLOTS && p_vk_images_slot_is_rg_managed(ti); ti++) {
        bs_anvil_tex_info_t tinfo;
        if (ctx->frame->get_tex_info(ctx->rg, ti, &tinfo)) {
            live++;
            bs_os_file_printf(tf, "slot=%u phys=%u %ux%u fmt=%u mips=%u samp=%u flags=0x%x\n",
                    ti, tinfo.phys_slot, tinfo.width, tinfo.height,
                    tinfo.fmt, tinfo.mips, tinfo.samples, (uint32_t)tinfo.flags);
        }
    }
    p_vk_images_stats_t tst;
    vk_desc_bindless_stats_t bst;
    p_vk_images_get_stats(ctx->tex, &tst);
    p_vk_descriptors_get_bindless_stats(ctx->desc, &bst);
    bs_os_file_printf(tf, "TOTAL_LIVE_TEXTURES=%u T2_LIVE=%u BINDLESS_HI=%u BL_NONZERO=%u BL_ZERO_VTEX=%u T2_EVICT=%u T2_FAIL=%u "
                "BL_SLICES=[%u,%u,%u,%u,%u,%u,%u,%u]\n",
            live, tst.t2_live, bst.hi_elem, bst.nonzero, bst.zero_with_vtex, tst.t2_evictions, tst.t2_alloc_fails,
            bst.slice_nonzero[0], bst.slice_nonzero[1], bst.slice_nonzero[2], bst.slice_nonzero[3],
            bst.slice_nonzero[4], bst.slice_nonzero[5], bst.slice_nonzero[6], bst.slice_nonzero[7]);
    dump_t2_ctx_t t2c = { ctx, tf, 0u };
    p_vk_images_for_each_live(ctx->tex, dump_t2_key_cb, &t2c);
    (void)bs_os_file_close(tf);
}

typedef struct dump_smp_col {
    uint32_t ids[512];
    uint32_t count;
} dump_smp_col_t;

static void dump_smp_add(dump_smp_col_t *sc, uint32_t sid) {
    if (!sc || sid == 0u || sc->count >= 512u) return;
    for (uint32_t i = 0u; i < sc->count; i++) {
        if (sc->ids[i] == sid) return;
    }
    sc->ids[sc->count++] = sid;
}

static int dump_smp_collect_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    dump_smp_col_t *sc = (dump_smp_col_t *)user_ctx;
    if (!b || !sc) return 0;
    if (b->desc_type == VK_DT_SAMPLER) {
        dump_smp_add(sc, b->slot);
        dump_smp_add(sc, b->smp_slot);
    } else if (vk_dt_is_sampled_image(b->desc_type)) {
        dump_smp_add(sc, b->smp_slot);
    }
    return 0;
}

static const char *dump_smp_addr_name(uint32_t code) {
    static const char *const kAddr[6] = { "clamp", "mir_clamp", "repeat", "mir_rep", "zero", "border" };
    return (code < 6u) ? kAddr[code] : "unk";
}

void p_vk_diag_dump_samplers(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                             const vk_diag_cap_ds_t *sets, uint32_t set_cnt) {
    if (!ctx || !ctx->desc || !ctx->tex || !out_dir || !out_dir[0] || !tag || !tag[0]) return;
    dump_smp_col_t sc;
    (void)bs_mem_zero(ctx->mem, &sc, sizeof(sc));
    for (uint32_t i = 0u; i < set_cnt && sets; i++) {
        if (p_vk_descriptors_ds_is_valid(ctx->desc, sets[i].ds_id)) {
            (void)p_vk_descriptors_ds_for_each_binding(ctx->desc, sets[i].ds_id, dump_smp_collect_cb, &sc);
        }
    }
    if (sc.count == 0u) return;
    char spath[768];
    snprintf(spath, sizeof(spath), "%s/samplers_%s.txt", out_dir, tag);
    bs_os_file_t *f = bs_os_file_open(spath, BS_OS_FILE_WRITE_TRUNC);
    if (!f) return;
    static const char *const kMip[4] = { "none", "near", "lin", "none" };
    for (uint32_t i = 0u; i < sc.count; i++) {
        vk_smp_info_t si;
        int ok = p_vk_images_smp_get_info(ctx->tex, sc.ids[i], &si);
        if (!ok) {
            bs_os_file_printf(f, "smp=%u valid=0\n", sc.ids[i]);
            continue;
        }
        uint32_t min_lin = si.linear & 1u;
        uint32_t mag_lin = (si.linear & (1u << 12)) ? ((si.linear >> 13) & 1u) : min_lin;
        uint32_t mip     = (si.linear >> 1) & 3u;
        uint32_t aniso   = (si.linear >> 4) & 0xFu;
        uint32_t unnorm  = (si.linear & BS_CORE_SMP_UNNORMALIZED_BIT) ? 1u : 0u;
        uint32_t red     = (si.linear >> BS_CORE_SMP_REDUCTION_SHIFT) & BS_CORE_SMP_REDUCTION_MASK;
        int ext_c        = ((si.clamp & 0xE0000000u) == 0xE0000000u);
        uint32_t au      = ext_c ? (si.clamp & 0xFu) : ((si.clamp & 1u) ? 0u : 2u);
        uint32_t av      = ext_c ? ((si.clamp >> 4) & 0xFu) : au;
        uint32_t aw      = ext_c ? ((si.clamp >> 8) & 0xFu) : au;
        uint32_t border  = ext_c ? ((si.clamp >> 12) & 0xFu) : 0u;
        uint32_t cmp_en  = (ext_c && (si.clamp & 0x10000000u)) ? 1u : 0u;
        uint32_t cmp_op  = cmp_en ? ((si.clamp >> 16) & 7u) : 0u;
        bs_os_file_printf(f, "smp=%u id=0x%llx builtin=%u min=%s mag=%s mip=%s aniso=%u "
                             "addr=(%s,%s,%s) border=%u cmp=%u:%u unnorm=%u red=%u "
                             "lod=(bias=%.2f min=%.2f max=%.2f)\n",
                          sc.ids[i], (unsigned long long)si.smp_id_raw, (uint32_t)si.is_builtin,
                          min_lin ? "lin" : "near", mag_lin ? "lin" : "near", kMip[mip],
                          aniso ? aniso : 1u, dump_smp_addr_name(au), dump_smp_addr_name(av),
                          dump_smp_addr_name(aw), border, cmp_en, cmp_op, unnorm, red,
                          si.lod_bias, si.lod_min, si.lod_max);
    }
    bs_os_file_printf(f, "SAMPLERS_SUMMARY count=%u\n", sc.count);
    (void)bs_os_file_close(f);
}

typedef struct dump_bl_ctx {
    const vk_diag_dump_ctx_t *ctx;
    bs_os_file_t             *f;
    uint32_t                  total;
    uint32_t                  zero_core;
    uint32_t                  printed;
} dump_bl_ctx_t;

static int dump_bindless_cb(const vk_desc_bindless_entry_t *e, void *user_ctx) {
    dump_bl_ctx_t *bc = (dump_bl_ctx_t *)user_ctx;
    if (!e || !bc || !bc->f) return 0;
    bc->total++;
    if (e->core_slot == 0u) bc->zero_core++;
    if (bc->printed >= 16384u) return 0;
    bc->printed++;
    uint32_t ps = 0u, pg = 0u;
    (void)p_vk_images_peek_phys_rg_atomic(bc->ctx->tex, bc->ctx->rg, e->canon_vid, &ps, &pg);
    vk_tex_info_t ti;
    int has_ti = p_vk_images_get_info(bc->ctx->tex, e->canon_vid, &ti);
    bs_os_file_printf(bc->f, "ds=%u sl=%u el=%u vtex=%u parent=%u phys=%u:%u core=%u fmt=%u %ux%ux%u "
                             "bmip=%u mlod=%.2f swiz=0x%04x up=%u\n",
                      e->ds_id, e->slice, e->elem, e->canon_vid,
                      has_ti ? ti.parent_vtex : 0u, ps, pg, e->core_slot,
                      has_ti ? ti.pixel_format : 0u,
                      has_ti ? ti.width : 0u, has_ti ? ti.height : 0u,
                      has_ti ? (ti.depth ? ti.depth : 1u) : 0u,
                      has_ti ? (uint32_t)ti.view_base_mip : 0u,
                      has_ti ? ti.view_min_lod : 0.0f,
                      has_ti ? ti.view_swizzle : 0u,
                      has_ti ? (uint32_t)ti.uploaded : 0u);
    return 0;
}

void p_vk_diag_dump_bindless(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag) {
    if (!ctx || !ctx->desc || !out_dir || !out_dir[0] || !tag || !tag[0]) return;
    vk_desc_bindless_stats_t bst;
    p_vk_descriptors_get_bindless_stats(ctx->desc, &bst);
    if (bst.nonzero == 0u && bst.zero_with_vtex == 0u) return;
    char bpath[768];
    snprintf(bpath, sizeof(bpath), "%s/bindless_%s.txt", out_dir, tag);
    bs_os_file_t *f = bs_os_file_open(bpath, BS_OS_FILE_WRITE_TRUNC);
    if (!f) return;
    dump_bl_ctx_t bctx = { ctx, f, 0u, 0u, 0u };
    (void)p_vk_descriptors_for_each_bindless(ctx->desc, dump_bindless_cb, &bctx);
    bs_os_file_printf(f, "BINDLESS_SUMMARY total=%u printed=%u zero_core=%u\n",
                      bctx.total, bctx.printed, bctx.zero_core);
    (void)bs_os_file_close(f);
}

void p_vk_diag_dump_rt_pipes(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                             const vk_diag_cap_rt_pipe_t *pipes, uint32_t pipe_cnt) {
    if (!ctx || !out_dir || !out_dir[0] || !tag || !tag[0]) return;
    p_vk_shader_sched_stats_t sst;
    (void)bs_mem_zero(ctx->mem, &sst, sizeof(sst));
    if (ctx->comp) p_vk_shader_sched_get_stats(ctx->comp, &sst);
    if (pipe_cnt == 0u && sst.rt_queries_total == 0u) return;
    char rpath[768];
    snprintf(rpath, sizeof(rpath), "%s/rt_pipes_%s.txt", out_dir, tag);
    bs_os_file_t *f = bs_os_file_open(rpath, BS_OS_FILE_WRITE_TRUNC);
    if (!f) return;
    for (uint32_t i = 0u; i < pipe_cnt && pipes && ctx->rt; i++) {
        vk_rt_pipe_info_t ri;
        if (!p_vk_rt_pipes_get_info(ctx->rt, pipes[i].vrt_id, &ri)) {
            bs_os_file_printf(f, "RT_PIPE vrt=%u dispatches=%u valid=0\n",
                              pipes[i].vrt_id, pipes[i].dispatch_count);
            continue;
        }
        bs_os_file_printf(f, "RT_PIPE vrt=%u pl=%u cpso=%u:%u vft=%u:%u flags=0x%x max_rec=%u "
                             "stages=%u groups=%u dispatches=%u\n",
                          ri.vrt_id, ri.pl_id, ri.cpso_slot, ri.cpso_gen, ri.vft_slot, ri.vft_gen,
                          ri.pipe_flags_rt, ri.max_rec, ri.stage_count, ri.group_count,
                          pipes[i].dispatch_count);
        for (uint32_t si = 0u; si < ri.stage_count; si++) {
            uint32_t st  = ri.stage_types   ? (uint32_t)ri.stage_types[si] : 0u;
            uint32_t mid = ri.stage_mod_ids ? ri.stage_mod_ids[si]         : 0u;
            uint64_t sh  = (ctx->comp && mid) ? p_vk_shader_sched_shader_hash(ctx->comp, mid) : 0ull;
            bs_os_file_printf(f, "  stage[%u] type=%s mod=%u hash=0x%016llx\n",
                              si, dump_stage_name(st), mid, (unsigned long long)sh);
        }
    }
    bs_os_file_printf(f, "RT_PIPES_SUMMARY pipes=%u rt_queries_specialized=%u rt_queries_total=%u\n",
                      pipe_cnt, sst.rt_queries_specialized, sst.rt_queries_total);
    (void)bs_os_file_close(f);
}

/* ============================================================================
 * Priority-Preserving Buffer Tracking & NaN-Pass Sampled-Texture Collector
 * ============================================================================ */

void p_vk_diag_record_vbuf_prio(vk_diag_cap_vbuf_t *vbufs, uint32_t *io_cnt, uint32_t cap,
                                uint32_t vbuf_id, uint8_t role) {
    if (!vbufs || !io_cnt || cap == 0u || vbuf_id == 0u) return;
    uint32_t cnt = *io_cnt;
    for (uint32_t i = 0u; i < cnt; i++) {
        if (vbufs[i].vbuf_id == vbuf_id) {
            vbufs[i].roles |= role;
            return;
        }
    }
    if (cnt < cap) {
        vbufs[cnt] = (vk_diag_cap_vbuf_t){ vbuf_id, role };
        *io_cnt    = cnt + 1u;
        return;
    }
    if ((role & VK_DIAG_VBUF_HI_MASK) == 0u) return;
    for (uint32_t i = cap; i > 0u; i--) {
        if ((vbufs[i - 1u].roles & VK_DIAG_VBUF_HI_MASK) == 0u) {
            vbufs[i - 1u] = (vk_diag_cap_vbuf_t){ vbuf_id, role };
            return;
        }
    }
}

typedef struct dump_sampled_col {
    vk_diag_cap_target_t *targs;
    uint32_t             *io_cnt;
    uint32_t              cap;
    uint32_t              added;
    uint32_t              max_add;
} dump_sampled_col_t;

static int dump_collect_sampled_cb(const vk_desc_bind_info_t *b, void *user_ctx) {
    dump_sampled_col_t *sc = (dump_sampled_col_t *)user_ctx;
    if (!b || !sc || sc->added >= sc->max_add) return 1;
    if (!vk_dt_is_sampled_image(b->desc_type) || b->slot == 0u ||
        b->slot == BS_CORE_NO_COLOR_SLOT || b->slot == VK_WIRE_SWAPCHAIN_TEX_ID) {
        return 0;
    }
    uint32_t cnt = *sc->io_cnt;
    for (uint32_t i = 0u; i < cnt; i++) {
        if (sc->targs[i].vtex_id == b->slot) {
            sc->targs[i].roles |= VK_DIAG_TARG_SAMPLED;
            return 0;
        }
    }
    if (cnt >= sc->cap) return 1;
    sc->targs[cnt] = (vk_diag_cap_target_t){ b->slot, VK_DIAG_TARG_SAMPLED };
    *sc->io_cnt    = cnt + 1u;
    sc->added++;
    return (sc->added >= sc->max_add) ? 1 : 0;
}

void p_vk_diag_collect_pass_sampled_texs(const vk_diag_dump_ctx_t *ctx,
                                         const uint32_t *pass_ds, uint32_t pass_ds_cnt,
                                         vk_diag_cap_target_t *targs, uint32_t *io_cnt,
                                         uint32_t cap, uint32_t max_add) {
    if (!ctx || !ctx->desc || !pass_ds || pass_ds_cnt == 0u || !targs || !io_cnt ||
        cap == 0u || max_add == 0u) {
        return;
    }
    dump_sampled_col_t sc = { targs, io_cnt, cap, 0u, max_add };
    for (uint32_t i = 0u; i < pass_ds_cnt && sc.added < max_add; i++) {
        uint32_t dsid = pass_ds[i];
        if (dsid != 0u && dsid != 0xFFFFFFFFu && p_vk_descriptors_ds_is_valid(ctx->desc, dsid)) {
            (void)p_vk_descriptors_ds_for_each_binding(ctx->desc, dsid, dump_collect_sampled_cb, &sc);
        }
    }
}

/* ============================================================================
 * Bit-Exact Raw Render-Target / Depth / Compute-UAV / Sampled-Tex Dumper
 * ============================================================================ */

typedef struct dump_tex_layout {
    uint32_t bpp;
    uint32_t blk_bytes;
    uint32_t bpr;
    uint64_t bytes;
} dump_tex_layout_t;

static int dump_resolve_raw_target_info(const vk_diag_dump_ctx_t *ctx, uint32_t vtex_id,
                                        vk_tex_info_t *out_ti, dump_tex_layout_t *out_lay) {
    (void)bs_mem_zero(ctx->mem, out_lay, sizeof(*out_lay));
    if (!p_vk_images_get_info(ctx->tex, vtex_id, out_ti)) return 0;
    if (out_ti->is_view && out_ti->parent_vtex > 0u) {
        vk_tex_info_t pti;
        if (p_vk_images_get_info(ctx->tex, out_ti->parent_vtex, &pti)) {
            if (pti.is_memoryless) return 0;
            if (out_ti->width == 0u) {
                uint32_t bm = out_ti->view_base_mip;
                *out_ti = pti;
                if (bm > 0u && bm < 16u) {
                    out_ti->width  = (pti.width  >> bm) ? (pti.width  >> bm) : 1u;
                    out_ti->height = (pti.height >> bm) ? (pti.height >> bm) : 1u;
                }
            }
        }
    }
    if (out_ti->is_memoryless || out_ti->is_bufview || out_ti->is_3d || out_ti->is_cube ||
        out_ti->sample_count > 1u || out_ti->width == 0u || out_ti->height == 0u) {
        return 0;
    }
    uint32_t bw = 4u, bh = 4u;
    uint32_t blk = ctx->frame->fmt_block_info
                       ? ctx->frame->fmt_block_info(out_ti->pixel_format, &bw, &bh) : 0u;
    if (blk > 0u) {
        if (bw == 0u) bw = 4u;
        if (bh == 0u) bh = 4u;
        uint32_t bx = (out_ti->width  + bw - 1u) / bw;
        uint32_t by = (out_ti->height + bh - 1u) / bh;
        out_lay->blk_bytes = blk;
        out_lay->bpr       = ((bx * blk) + 255u) & ~255u;
        out_lay->bytes     = (uint64_t)out_lay->bpr * (uint64_t)by;
        return 1;
    }
    uint32_t bpp = (out_ti->pixel_format == VK_DIAG_DUMP_MTL_FMT_D32S8)
                       ? 4u
                       : (ctx->frame->fmt_bpp ? ctx->frame->fmt_bpp(out_ti->pixel_format) : 0u);
    out_lay->bpp   = bpp;
    out_lay->bpr   = bpp ? (((out_ti->width * bpp) + 255u) & ~255u) : 0u;
    out_lay->bytes = (uint64_t)out_lay->bpr * (uint64_t)out_ti->height;
    return 1;
}

static int dump_csv_has_u32(const char *csv, uint32_t want) {
    if (!csv || !csv[0] || want == 0u) return 0;
    const char *p = csv;
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) p++;
        if (!*p) break;
        uint64_t val = 0ull;
        while (*p >= '0' && *p <= '9') {
            val = val * 10ull + (uint64_t)(*p - '0');
            if (val > UINT32_MAX) val = UINT32_MAX;
            p++;
        }
        if ((uint32_t)val == want) return 1;
    }
    return 0;
}

static void dump_one_raw_target(const vk_diag_dump_ctx_t *ctx, const char *tdir, bs_os_file_t *mf,
                                const vk_diag_cap_target_t *t, int is_explicit,
                                uint64_t per_cap, uint64_t tot_cap,
                                uint64_t *io_tot, uint32_t *io_dumped) {
    vk_tex_info_t ti;
    dump_tex_layout_t lay;
    if (!dump_resolve_raw_target_info(ctx, t->vtex_id, &ti, &lay)) return;
    uint32_t ps = 0u, pg = 0u;
    if (!p_vk_images_peek_phys_rg_atomic(ctx->tex, ctx->rg, t->vtex_id, &ps, &pg) || ps == 0u) return;
    if (ctx->frame->tex_is_memoryless && p_vk_images_slot_is_rg_managed(ps) &&
        ctx->frame->tex_is_memoryless(ctx->rg, ps)) {
        return;
    }
    if (lay.bpp == 0u && lay.blk_bytes == 0u) {
        bs_os_file_printf(mf, "vtex=%u phys=%u:%u roles=0x%x mtl_fmt=%u vk_fmt=%u w=%u h=%u status=SKIP_FMT\n",
                t->vtex_id, ps, pg, (uint32_t)t->roles, ti.pixel_format, ti.vk_format, ti.width, ti.height);
        return;
    }
    int over_cap = (lay.bytes == 0ull || lay.bytes > per_cap || lay.bytes > UINT32_MAX ||
                    (!is_explicit && *io_tot + lay.bytes > tot_cap));
    if (over_cap) {
        bs_os_file_printf(mf, "vtex=%u phys=%u:%u roles=0x%x mtl_fmt=%u vk_fmt=%u w=%u h=%u bpp=%u blk=%u bpr=%u bytes=%llu status=SKIP_CAP\n",
                t->vtex_id, ps, pg, (uint32_t)t->roles, ti.pixel_format, ti.vk_format,
                ti.width, ti.height, lay.bpp, lay.blk_bytes, lay.bpr, (unsigned long long)lay.bytes);
        return;
    }
    bs_tex_id tid = p_vk_images_resolve_id(ctx->tex, ps, pg);
    uint8_t *raw = BS_TEX_ID_IS_VALID(tid) ? (uint8_t *)bs_mem_host_alloc(ctx->mem, lay.bytes, 16u) : NULL;
    if (!raw) return;
    int rc = ctx->frame->readback_texture(ctx->core_cmd, tid, 0u, ps, pg, ti.width, ti.height,
                                          lay.bpr, raw, (uint32_t)lay.bytes);
    if (rc == BS_CORE_OK) {
        char fname[96], rpath[896];
        snprintf(fname, sizeof(fname), "vtex_%u_fmt%u_%ux%u.raw",
                 t->vtex_id, ti.pixel_format, ti.width, ti.height);
        snprintf(rpath, sizeof(rpath), "%s/%s", tdir, fname);
        bs_os_file_t *rf = bs_os_file_open(rpath, BS_OS_FILE_WRITE_TRUNC);
        if (rf) {
            (void)bs_os_file_write(rf, raw, (size_t)lay.bytes);
            (void)bs_os_file_close(rf);
            uint64_t fnv = bs_hash_fnv64_bytes(BS_HASH_FNV64_SEED, raw, (size_t)lay.bytes);
            bs_os_file_printf(mf, "vtex=%u phys=%u:%u roles=0x%x mtl_fmt=%u vk_fmt=%u w=%u h=%u bpp=%u blk=%u bpr=%u bytes=%llu fnv64=0x%016llx file=%s\n",
                    t->vtex_id, ps, pg, (uint32_t)t->roles, ti.pixel_format, ti.vk_format,
                    ti.width, ti.height, lay.bpp, lay.blk_bytes, lay.bpr,
                    (unsigned long long)lay.bytes, (unsigned long long)fnv, fname);
            *io_tot += lay.bytes;
            (*io_dumped)++;
        }
    } else {
        bs_os_file_printf(mf, "vtex=%u phys=%u:%u roles=0x%x mtl_fmt=%u vk_fmt=%u w=%u h=%u status=ERR_%d\n",
                t->vtex_id, ps, pg, (uint32_t)t->roles, ti.pixel_format, ti.vk_format, ti.width, ti.height, rc);
    }
    bs_mem_host_free(ctx->mem, raw);
}

static void dump_extra_explicit_targets(const vk_diag_dump_ctx_t *ctx, const char *tdir, bs_os_file_t *mf,
                                        const vk_diag_cap_target_t *targs, uint32_t targ_cnt,
                                        const char *explicit_csv, uint64_t per_cap, uint64_t tot_cap,
                                        uint64_t *io_tot, uint32_t *io_dumped) {
    if (!explicit_csv || !explicit_csv[0]) return;
    const char *p = explicit_csv;
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) p++;
        if (!*p) break;
        uint64_t val = 0ull;
        while (*p >= '0' && *p <= '9') {
            val = val * 10ull + (uint64_t)(*p - '0');
            if (val > UINT32_MAX) val = UINT32_MAX;
            p++;
        }
        uint32_t vid = (uint32_t)val;
        if (vid == 0u) continue;
        int seen = 0;
        for (uint32_t i = 0u; i < targ_cnt; i++) {
            if (targs[i].vtex_id == vid) { seen = 1; break; }
        }
        if (!seen) {
            vk_diag_cap_target_t et = { vid, VK_DIAG_TARG_SAMPLED };
            dump_one_raw_target(ctx, tdir, mf, &et, 1, per_cap, tot_cap, io_tot, io_dumped);
        }
    }
}

void p_vk_diag_dump_targets(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                            const vk_diag_cap_target_t *targs, uint32_t targ_cnt,
                            uint32_t max_mb, const char *explicit_csv) {
    int has_csv = (explicit_csv && explicit_csv[0] != '\0');
    if (!ctx || !ctx->frame || !ctx->frame->readback_texture || !ctx->core_cmd ||
        !out_dir || !out_dir[0] || !tag || !tag[0] || (targ_cnt == 0u && !has_csv) || max_mb == 0u) {
        return;
    }
    char tdir[768], mpath[896];
    snprintf(tdir, sizeof(tdir), "%s/targets_%s", out_dir, tag);
    (void)bs_os_mkdir_p(tdir);
    snprintf(mpath, sizeof(mpath), "%s/manifest.txt", tdir);
    bs_os_file_t *mf = bs_os_file_open(mpath, BS_OS_FILE_WRITE_TRUNC);
    if (!mf) return;

    uint64_t per_cap = (uint64_t)max_mb * 1024ull * 1024ull;
    uint64_t tot_cap = per_cap * 4ull;
    uint64_t tot_bytes = 0ull;
    uint32_t dumped = 0u;
    for (uint32_t i = 0u; i < targ_cnt; i++) {
        int exp = dump_csv_has_u32(explicit_csv, targs[i].vtex_id);
        dump_one_raw_target(ctx, tdir, mf, &targs[i], exp, per_cap, tot_cap, &tot_bytes, &dumped);
    }
    dump_extra_explicit_targets(ctx, tdir, mf, targs, targ_cnt, explicit_csv,
                                per_cap, tot_cap, &tot_bytes, &dumped);
    bs_os_file_printf(mf, "TARGETS_SUMMARY candidates=%u dumped=%u total_bytes=%llu\n",
            targ_cnt, dumped, (unsigned long long)tot_bytes);
    (void)bs_os_file_close(mf);
    bs_nibbler_fault(ctx->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "diag_targets_dumped",
                     __func__, dumped, targ_cnt, BS_NIB_FMT_U32, "mb", (uint32_t)(tot_bytes >> 20));
}

/* ============================================================================
 * Chunked GPU Buffer Snapshot Dumper (buffers_<tag>/)
 * ============================================================================ */

static int dump_vbuf_payload_chunked(const vk_diag_dump_ctx_t *ctx, const char *bpath,
                                     const vk_mem_vbuf_info_t *vi, uint8_t *scratch,
                                     uint32_t scratch_cap, uint64_t *out_fnv) {
    bs_os_file_t *bf = bs_os_file_open(bpath, BS_OS_FILE_WRITE_TRUNC);
    if (!bf) return BS_CORE_ERR_DEVICE;
    uint64_t fnv = BS_HASH_FNV64_SEED;
    uint64_t rem = (uint64_t)vi->byte_size;
    uint64_t off = 0ull;
    int rc = BS_CORE_OK;
    while (rem > 0ull && rc == BS_CORE_OK) {
        uint32_t take = (rem > (uint64_t)scratch_cap) ? scratch_cap : (uint32_t)rem;
        rc = ctx->frame->readback_buffer(ctx->core_cmd, vi->buf_id,
                                         (uint64_t)vi->base_off + off, scratch, take);
        if (rc == BS_CORE_OK) {
            fnv = bs_hash_fnv64_bytes(fnv, scratch, take);
            if (bs_os_file_write(bf, scratch, take) != take) rc = BS_CORE_ERR_DEVICE;
        }
        off += (uint64_t)take;
        rem -= (uint64_t)take;
    }
    (void)bs_os_file_close(bf);
    if (rc != BS_CORE_OK) (void)bs_os_unlink(bpath);
    if (out_fnv) *out_fnv = fnv;
    return rc;
}

static void dump_one_vbuf(const vk_diag_dump_ctx_t *ctx, const char *bdir, bs_os_file_t *mf,
                          uint32_t vbuf_id, uint8_t roles, int is_explicit,
                          uint64_t ssbo_cap, uint64_t tot_cap, uint8_t **io_scratch,
                          uint32_t *io_scratch_cap, uint64_t *io_tot, uint32_t *io_dumped) {
    vk_mem_vbuf_info_t vi;
    if (!p_vk_kit_buffer_vbuf_get_info(ctx->mm, vbuf_id, &vi) || !vi.valid) return;
    int want_auto = ((roles & VK_DIAG_VBUF_UBO) != 0u && vi.byte_size <= VK_DIAG_DUMP_AUTO_UBO_MAX) ||
                    ((roles & VK_DIAG_VBUF_IND) != 0u && vi.byte_size <= VK_DIAG_DUMP_AUTO_IND_MAX &&
                     *io_tot + (uint64_t)vi.byte_size <= tot_cap) ||
                    (ssbo_cap > 0ull && (uint64_t)vi.byte_size <= ssbo_cap &&
                     *io_tot + (uint64_t)vi.byte_size <= tot_cap);
    int want_dump = (vi.byte_size > 0u && BS_BUF_ID_IS_VALID(vi.buf_id) &&
                     ctx->frame && ctx->frame->readback_buffer && ctx->core_cmd &&
                     ((is_explicit && (uint64_t)vi.byte_size <= VK_DIAG_DUMP_EXPLICIT_MAX) || want_auto));
    if (want_dump) {
        uint32_t need = (vi.byte_size < VK_DIAG_DUMP_CHUNK_BYTES) ? vi.byte_size : VK_DIAG_DUMP_CHUNK_BYTES;
        if (!*io_scratch || *io_scratch_cap < need) {
            uint32_t ncap = (need < (256u * 1024u)) ? (256u * 1024u) : need;
            if (ncap > VK_DIAG_DUMP_CHUNK_BYTES) ncap = VK_DIAG_DUMP_CHUNK_BYTES;
            uint8_t *nb = (uint8_t *)bs_mem_host_alloc(ctx->mem, ncap, 16u);
            if (nb) {
                bs_mem_host_free(ctx->mem, *io_scratch);
                *io_scratch     = nb;
                *io_scratch_cap = ncap;
            }
        }
        if (*io_scratch && *io_scratch_cap > 0u) {
            char fname[64], bpath[896];
            snprintf(fname, sizeof(fname), "vbuf_%u.bin", vbuf_id);
            snprintf(bpath, sizeof(bpath), "%s/%s", bdir, fname);
            uint64_t fnv = 0ull;
            int rc = dump_vbuf_payload_chunked(ctx, bpath, &vi, *io_scratch, *io_scratch_cap, &fnv);
            if (rc == BS_CORE_OK) {
                bs_os_file_printf(mf, "vbuf=%u roles=0x%x sz=%u usage=0x%x slab=%u boff=%u shared=%u buf_raw=0x%016llx dumped=1 fnv64=0x%016llx file=%s\n",
                        vbuf_id, (uint32_t)roles, vi.byte_size, vi.usage, vi.slab_id, vi.base_off,
                        (uint32_t)vi.is_shared, (unsigned long long)vi.buf_id.raw,
                        (unsigned long long)fnv, fname);
                *io_tot += (uint64_t)vi.byte_size;
                (*io_dumped)++;
                return;
            }
        }
    }
    bs_os_file_printf(mf, "vbuf=%u roles=0x%x sz=%u usage=0x%x slab=%u boff=%u shared=%u buf_raw=0x%016llx dumped=0 file=-\n",
            vbuf_id, (uint32_t)roles, vi.byte_size, vi.usage, vi.slab_id, vi.base_off,
            (uint32_t)vi.is_shared, (unsigned long long)vi.buf_id.raw);
}

static void dump_extra_explicit_vbufs(const vk_diag_dump_ctx_t *ctx, const char *bdir, bs_os_file_t *mf,
                                      const vk_diag_cap_vbuf_t *vbufs, uint32_t vbuf_cnt,
                                      const char *explicit_csv, uint64_t ssbo_cap, uint64_t tot_cap,
                                      uint8_t **io_scratch, uint32_t *io_scratch_cap,
                                      uint64_t *io_tot, uint32_t *io_dumped) {
    if (!explicit_csv || !explicit_csv[0]) return;
    const char *p = explicit_csv;
    while (*p) {
        while (*p && (*p < '0' || *p > '9')) p++;
        if (!*p) break;
        uint64_t val = 0ull;
        while (*p >= '0' && *p <= '9') {
            val = val * 10ull + (uint64_t)(*p - '0');
            if (val > UINT32_MAX) val = UINT32_MAX;
            p++;
        }
        uint32_t vid = (uint32_t)val;
        if (vid == 0u) continue;
        int seen = 0;
        for (uint32_t i = 0u; i < vbuf_cnt; i++) {
            if (vbufs[i].vbuf_id == vid) { seen = 1; break; }
        }
        if (!seen) {
            dump_one_vbuf(ctx, bdir, mf, vid, 0u, 1, ssbo_cap, tot_cap,
                          io_scratch, io_scratch_cap, io_tot, io_dumped);
        }
    }
}

void p_vk_diag_dump_buffers(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                            const vk_diag_cap_vbuf_t *vbufs, uint32_t vbuf_cnt,
                            uint32_t ssbo_max_mb, const char *explicit_csv) {
    int has_csv = (explicit_csv && explicit_csv[0] != '\0');
    if (!ctx || !ctx->mm || !out_dir || !out_dir[0] || !tag || !tag[0] ||
        (vbuf_cnt == 0u && !has_csv)) {
        return;
    }
    char bdir[768], mpath[896];
    snprintf(bdir, sizeof(bdir), "%s/buffers_%s", out_dir, tag);
    (void)bs_os_mkdir_p(bdir);
    snprintf(mpath, sizeof(mpath), "%s/manifest.txt", bdir);
    bs_os_file_t *mf = bs_os_file_open(mpath, BS_OS_FILE_WRITE_TRUNC);
    if (!mf) return;

    uint64_t ssbo_cap = (uint64_t)ssbo_max_mb * 1024ull * 1024ull;
    uint64_t tot_cap  = (ssbo_cap * 4ull > (64ull * 1024ull * 1024ull))
                            ? (ssbo_cap * 4ull) : (64ull * 1024ull * 1024ull);
    uint8_t *scratch = NULL;
    uint32_t scratch_cap = 0u, dumped = 0u;
    uint64_t tot_bytes = 0ull;
    /* Priority pass 0: UBO/IND/SSBO + explicit CSV first so bulk VBs never exhaust tot_cap. */
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        for (uint32_t i = 0u; i < vbuf_cnt; i++) {
            int exp = dump_csv_has_u32(explicit_csv, vbufs[i].vbuf_id);
            int hi  = (exp || (vbufs[i].roles & VK_DIAG_VBUF_HI_MASK) != 0u) ? 1 : 0;
            if ((pass == 0u && !hi) || (pass == 1u && hi)) continue;
            dump_one_vbuf(ctx, bdir, mf, vbufs[i].vbuf_id, vbufs[i].roles, exp, ssbo_cap, tot_cap,
                          &scratch, &scratch_cap, &tot_bytes, &dumped);
        }
    }
    dump_extra_explicit_vbufs(ctx, bdir, mf, vbufs, vbuf_cnt, explicit_csv, ssbo_cap, tot_cap,
                              &scratch, &scratch_cap, &tot_bytes, &dumped);
    bs_mem_host_free(ctx->mem, scratch);
    bs_os_file_printf(mf, "BUFFERS_SUMMARY tracked=%u dumped=%u total_bytes=%llu\n",
            vbuf_cnt, dumped, (unsigned long long)tot_bytes);
    (void)bs_os_file_close(mf);
    bs_nibbler_fault(ctx->nibbler, "subsys.vk", BS_NIB_LEVEL_INFO, "diag_buffers_dumped",
                     __func__, dumped, vbuf_cnt, BS_NIB_FMT_U32, "mb", (uint32_t)(tot_bytes >> 20));
}

/* ============================================================================
 * Query Lifecycle Trace & Mid-Frame Occlusion Depth Snapshot Helpers
 * ============================================================================ */

void p_vk_diag_dump_begin_pass(bs_os_file_t *fp, uint32_t op, const vk_cmd_begin_pass_t *c,
                               const bs_core_pass_desc_t *bp, uint32_t vw, uint32_t vh,
                               uint32_t vis_buf_slot, uint8_t vis_type, uint8_t want_occ, uint8_t occ_scan) {
    if (!fp || !c || !bp) return;
    bs_os_file_printf(fp, "BEGIN_PASS op=%u c0=%u(phys=%u) d=%u(phys=%u) %ux%u cl=%u cs=%u dl=0x%x ds=0x%x dclr=%.3f ec=%u nobar=%u",
            op, c->color_slot, bp->color_tex_slot, c->depth_slot, bp->depth_tex_slot,
            vw, vh, bp->load_action & 3u, bp->store_action & 3u,
            bp->depth_load_action, bp->depth_store_action, bp->clear_depth,
            bp->extra_color_count, (bp->load_action & BS_CORE_LOAD_NO_AUTO_BARRIER) ? 1u : 0u);
    if (vis_buf_slot != 0u || want_occ != 0u || occ_scan != 0u) {
        bs_os_file_printf(fp, " occ=%u/%u vis=%u:%u",
                          (uint32_t)occ_scan, (uint32_t)want_occ, vis_buf_slot, (uint32_t)vis_type);
    }
    if (bp->extra_color_count > 0u) {
        uint32_t ec = bp->extra_color_count;
        if (ec > BS_CORE_MAX_COLOR_ATTS - 1u) ec = BS_CORE_MAX_COLOR_ATTS - 1u;
        bs_os_file_printf(fp, " extra=[");
        for (uint32_t ei = 0u; ei < ec; ei++) {
            uint32_t raw_v = (ei < c->extra_color_count) ? c->extra_colors[ei].tex_slot : 0u;
            bs_os_file_printf(fp, "%sc%u=%u(p%u l=%u/s=%u)", ei ? " " : "", ei + 1u, raw_v,
                    bp->extra_colors[ei].tex_slot,
                    bp->extra_colors[ei].load_action & 3u,
                    bp->extra_colors[ei].store_action & 3u);
        }
        bs_os_file_printf(fp, "]");
    }
    bs_os_file_printf(fp, "\n");
}

void p_vk_diag_dump_query_trace(bs_os_file_t *fp, const vk_sync_query_trace_t *tr) {
    if (!fp || !tr) return;
    if (tr->op == VK_QTRACE_OP_HOST_RESET) {
        static const char *const kResetMode[4] = { "cpu", "gpu_blit", "wait_cpu", "sw_only" };
        const char *rm = (tr->reset_mode < 4u) ? kResetMode[tr->reset_mode] : "cpu";
        bs_os_file_printf(fp, "QUERY_CTRL op=HOST_RESET qp=%u first=%u cnt=%u done=%llu fn=%llu max_lgf=%llu mode=%s\n",
                          tr->qp_id, tr->first, tr->count, (unsigned long long)tr->done_n,
                          (unsigned long long)tr->host_frame_n, (unsigned long long)tr->max_lgf, rm);
        return;
    }
    if (tr->op == VK_QTRACE_OP_RESULTS) {
        bs_os_file_printf(fp, "QUERY_ASK qp=%u hw=%u pcnt=%u first=%u cnt=%u flags=0x%x rdy=%u flush=%u done=%llu fn=%llu vals=[",
                          tr->qp_id, (uint32_t)tr->hw_kind, tr->pool_count, tr->first, tr->count, tr->flags,
                          (uint32_t)tr->all_ready, (uint32_t)tr->flushed, (unsigned long long)tr->done_n,
                          (unsigned long long)tr->host_frame_n);
        uint32_t n = (tr->val_cnt <= 16u) ? (uint32_t)tr->val_cnt : 16u;
        for (uint32_t i = 0u; i < n; i++) {
            bs_os_file_printf(fp, "%s%u:%llu(a%u,sf%llu)", i ? " " : "",
                              tr->first + i, (unsigned long long)tr->vals[i],
                              (uint32_t)tr->avails[i], (unsigned long long)tr->sub_frames[i]);
        }
        bs_os_file_printf(fp, "]\n");
        return;
    }
    bs_os_file_printf(fp, "QUERY_CTRL op=%s qp=%u first=%u cnt=%u flags=0x%x\n",
                      (tr->op == VK_QTRACE_OP_CREATE) ? "CREATE" : "DESTROY",
                      tr->qp_id, tr->first, tr->count, tr->flags);
}

static void dump_depth_stats(const uint8_t *raw, uint32_t fmt, uint32_t w, uint32_t h,
                             uint32_t bpr, float *out_min, float *out_max, double *out_lt1_pct) {
    float mn = 2.0f, mx = -1.0f;
    uint64_t lt1 = 0ull, total = (uint64_t)w * (uint64_t)h;
    int is_f32 = (fmt == 252u || fmt == VK_DIAG_DUMP_MTL_FMT_D32S8);
    int is_u16 = (fmt == 250u);
    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *row = raw + (size_t)y * (size_t)bpr;
        for (uint32_t x = 0u; x < w; x++) {
            float d = 1.0f;
            if (is_f32) {
                (void)bs_mem_copy(NULL, &d, sizeof(d), row + (size_t)x * 4u, sizeof(d));
            } else if (is_u16) {
                uint16_t u = 0u;
                (void)bs_mem_copy(NULL, &u, sizeof(u), row + (size_t)x * 2u, sizeof(u));
                d = (float)u / 65535.0f;
            }
            if (d < mn) mn = d;
            if (d > mx) mx = d;
            if (d < 0.9999f) lt1++;
        }
    }
    *out_min     = (total > 0ull) ? mn : 0.0f;
    *out_max     = (total > 0ull) ? mx : 0.0f;
    *out_lt1_pct = (total > 0ull) ? (100.0 * (double)lt1 / (double)total) : 0.0;
}

void p_vk_diag_dump_occ_depth(const vk_diag_dump_ctx_t *ctx, bs_os_file_t *fp,
                              const char *out_dir, const char *tag,
                              uint32_t pass_idx, uint32_t depth_vtex) {
    if (!ctx || !ctx->frame || !ctx->frame->readback_texture || !ctx->core_cmd ||
        !out_dir || !out_dir[0] || !tag || !tag[0] || depth_vtex == 0u) {
        return;
    }
    vk_tex_info_t ti;
    dump_tex_layout_t lay;
    if (!dump_resolve_raw_target_info(ctx, depth_vtex, &ti, &lay)) return;
    if (lay.bytes == 0ull || lay.bytes > 64ull * 1024ull * 1024ull) return;
    uint32_t ps = 0u, pg = 0u;
    if (!p_vk_images_peek_phys_rg_atomic(ctx->tex, ctx->rg, depth_vtex, &ps, &pg) || ps == 0u) return;
    bs_tex_id tid = p_vk_images_resolve_id(ctx->tex, ps, pg);
    uint8_t *raw = BS_TEX_ID_IS_VALID(tid) ? (uint8_t *)bs_mem_host_alloc(ctx->mem, lay.bytes, 16u) : NULL;
    if (!raw) return;
    int rc = ctx->frame->readback_texture(ctx->core_cmd, tid, 0u, ps, pg, ti.width, ti.height,
                                          lay.bpr, raw, (uint32_t)lay.bytes);
    if (rc == BS_CORE_OK) {
        char tdir[768], fname[128], rpath[896];
        snprintf(tdir, sizeof(tdir), "%s/targets_%s", out_dir, tag);
        (void)bs_os_mkdir_p(tdir);
        snprintf(fname, sizeof(fname), "pass_%03u_occ_depth_vtex_%u_fmt%u_%ux%u.raw",
                 pass_idx, depth_vtex, ti.pixel_format, ti.width, ti.height);
        snprintf(rpath, sizeof(rpath), "%s/%s", tdir, fname);
        bs_os_file_t *rf = bs_os_file_open(rpath, BS_OS_FILE_WRITE_TRUNC);
        if (rf) {
            (void)bs_os_file_write(rf, raw, (size_t)lay.bytes);
            (void)bs_os_file_close(rf);
        }
        float mn = 0.0f, mx = 0.0f;
        double lt1 = 0.0;
        dump_depth_stats(raw, ti.pixel_format, ti.width, ti.height, lay.bpr, &mn, &mx, &lt1);
        if (fp) {
            bs_os_file_printf(fp, "  OCC_DEPTH_SNAP pass=%u vtex=%u phys=%u:%u fmt=%u %ux%u min=%.4f max=%.4f lt1=%.1f%% file=%s\n",
                              pass_idx, depth_vtex, ps, pg, ti.pixel_format, ti.width, ti.height, mn, mx, lt1, fname);
        }
    }
    bs_mem_host_free(ctx->mem, raw);
}

void p_vk_diag_dump_screenshot(const vk_diag_dump_ctx_t *ctx, const char *out_dir, const char *tag,
                               uint32_t pres_slot, uint32_t pres_gen) {
    if (!ctx || !ctx->disp_svc || !ctx->disp_svc->vt->snapshot_texture ||
        !out_dir || !out_dir[0] || !tag || !tag[0]) return;
    char spath[768];
    snprintf(spath, sizeof(spath), "%s/frame_%s.png", out_dir, tag);
    int rc = ctx->disp_svc->vt->snapshot_texture(ctx->disp_svc->display, (bs_tex_id){ 0ull }, 1u, spath);
    if (rc != BS_CORE_OK && pres_slot > 0u) {
        bs_tex_id tid = p_vk_images_resolve_id(ctx->tex, pres_slot, pres_gen ? pres_gen : 1u);
        rc = ctx->disp_svc->vt->snapshot_texture(ctx->disp_svc->display, tid, 0u, spath);
    }
    if (rc != BS_CORE_OK) {
        bs_nibbler_fault(ctx->nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "diag_snapshot_fail",
                         __func__, pres_slot, pres_gen, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
    }
}

uint32_t p_vk_diag_alloc_live_stage(const char *cap_dir, uint32_t prev_seq, char out_dir[544]) {
    uint32_t seq = prev_seq;
    char nib_path[544];
    for (uint32_t tries = 0u; tries < 9999u; tries++) {
        seq++;
        snprintf(out_dir, 544u, "%s/.nibble_stage_live_%03u", cap_dir, seq);
        snprintf(nib_path, sizeof(nib_path), "%s/live_%03u.nibble", cap_dir, seq);
        if (!bs_os_path_exists(out_dir) && !bs_os_path_exists(nib_path)) break;
    }
    (void)bs_os_mkdir_p(out_dir);
    return seq;
}

static int dump_pack_live_nibble(bs_mem_t *mem, bs_nibbler_t *nibbler, const char *cap_dir,
                                 uint32_t seq, uint32_t flip_seq, const char *stage_dir,
                                 char out_ar_path[544], char out_prof_entry[128],
                                 uint8_t *out_in_session) {
    out_ar_path[0] = '\0'; out_prof_entry[0] = '\0'; *out_in_session = 0u;
    if (!cap_dir || !cap_dir[0] || !stage_dir || !stage_dir[0]) return -1;

    if (nibbler && bs_nibbler_get_mode(nibbler) == BS_NIBBLER_CAPTURE) {
        bs_nibbler_flush(nibbler);
        char pfx[64];
        snprintf(pfx, sizeof(pfx), "frames/live_%03u", seq);
        if (bs_nibbler_archive_ingest_session_dir(nibbler, pfx, stage_dir, 1,
                                                  out_ar_path, 544u) == 0) {
            snprintf(out_prof_entry, 128u, "%s/gpu_profile_live.txt", pfx);
            *out_in_session = 1u;
            return 0;
        }
    }

    char ar_path[544];
    snprintf(ar_path, sizeof(ar_path), "%s/live_%03u.nibble", cap_dir, seq);
    bs_nibbler_archive_t *ar = bs_nibbler_archive_open(mem, ar_path);
    if (!ar) return -1;
    char man[256];
    int mn = snprintf(man, sizeof(man),
                      "{\"schema\":1,\"format\":\"nibble\",\"kind\":\"frame\",\"seq\":%u,\"flip\":%u}\n",
                      seq, flip_seq);
    if (mn > 0 && (size_t)mn < sizeof(man)) {
        (void)bs_nibbler_archive_add_bytes(ar, "manifest.json", man, (size_t)mn);
    }
    int rc = bs_nibbler_archive_ingest_dir(ar, "", stage_dir, 1);
    bs_nibbler_archive_close(ar);
    if (rc == 0) {
        snprintf(out_ar_path, 544u, "%s", ar_path);
        snprintf(out_prof_entry, 128u, "gpu_profile_live.txt");
    }
    return rc;
}

void p_vk_diag_pack_and_arm_profile(const vk_diag_dump_ctx_t *ctx, bs_core_cmd_enc_t *primary_enc,
                                    int is_live, int arm_prof, const char *cap_dir,
                                    uint32_t seq, uint32_t flip_seq, const char *out_dir,
                                    const char *tag, vk_diag_prof_state_t *prof) {
    if (!ctx || !prof) return;
    char ar_path[544], prof_entry[128];
    uint8_t in_sess = 0u;
    ar_path[0] = '\0'; prof_entry[0] = '\0';
    if (is_live) {
        (void)dump_pack_live_nibble(ctx->mem, ctx->nibbler, cap_dir, seq, flip_seq,
                                    out_dir, ar_path, prof_entry, &in_sess);
    }
    if (!arm_prof || !ctx->frame || !ctx->frame->enc_profile_frame) return;
    bs_core_cmd_enc_t *penc = primary_enc ? primary_enc
        : ((ctx->frame->enc_primary && ctx->core_cmd) ? ctx->frame->enc_primary(ctx->core_cmd) : NULL);
    if (!penc) return;
    char gpp[768];
    if (is_live && ar_path[0] != '\0') {
        snprintf(gpp, sizeof(gpp), "%s/.nibble_prof_live_%03u.txt", cap_dir, seq);
    } else {
        snprintf(gpp, sizeof(gpp), "%s/gpu_profile_%s.txt", out_dir, tag);
    }
    if (ctx->frame->enc_profile_frame(penc, gpp, 1u) == BS_CORE_OK) {
        prof->active = 1u;
        if (is_live && ar_path[0] != '\0') {
            snprintf(prof->tmp_path, sizeof(prof->tmp_path), "%s", gpp);
            snprintf(prof->ar_path, sizeof(prof->ar_path), "%s", ar_path);
            snprintf(prof->entry_name, sizeof(prof->entry_name), "%s", prof_entry);
            prof->in_session = in_sess;
        }
    }
}

void p_vk_diag_end_profile_window(const vk_diag_dump_ctx_t *ctx, bs_core_cmd_enc_t *primary_enc,
                                  vk_diag_prof_state_t *prof) {
    if (!ctx || !prof || !prof->active) return;
    prof->active = 0u;
    bs_core_cmd_enc_t *penc = primary_enc ? primary_enc
        : ((ctx->frame && ctx->frame->enc_primary && ctx->core_cmd) ? ctx->frame->enc_primary(ctx->core_cmd) : NULL);
    if (penc && ctx->frame && ctx->frame->enc_profile_frame) (void)ctx->frame->enc_profile_frame(penc, NULL, 0u);
    if (prof->tmp_path[0] != '\0') {
        if (prof->ar_path[0] != '\0' && prof->entry_name[0] != '\0') {
            size_t len = 0u;
            void *data = bs_os_read_file_alloc(ctx->mem, prof->tmp_path, 64u * 1024u * 1024u, &len);
            if (data && len > 0u) {
                int packed = (prof->in_session && ctx->nibbler &&
                              bs_nibbler_archive_write_session_entry(ctx->nibbler, prof->entry_name, data, len) == 0);
                if (!packed) {
                    bs_nibbler_archive_t *ar = bs_nibbler_archive_open(ctx->mem, prof->ar_path);
                    if (ar) {
                        (void)bs_nibbler_archive_add_bytes(ar, prof->entry_name, data, len);
                        bs_nibbler_archive_close(ar);
                    }
                }
            }
            bs_mem_host_free(ctx->mem, data);
        }
        (void)bs_os_unlink(prof->tmp_path);
        prof->tmp_path[0] = '\0'; prof->ar_path[0] = '\0';
        prof->entry_name[0] = '\0'; prof->in_session = 0u;
    }
}
