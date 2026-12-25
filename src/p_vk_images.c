/*
 * Blacksmith/patrons/patron_vk/src/p_vk_images.c
 * Layer-1a opaque deep module owning virtual Vulkan textures/views/buffer-views,
 * Tier-2 LRU, TBDR memoryless demotion, Metal descriptor sanitization, linear sync,
 * memory/subresource layout queries, and virtual VkSampler deduplication.
 *
 * Pure C11, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO mutable globals.
 */
#include "p_vk_images.h"
#include "bs_forge_runtime_contract.h"
#include "bs_forge_services_contract.h"
#include "bs_bellows_mem_ops.h"
#include "bs_nibbler.h"
#include "bs_forge_resource_contract.h"
#include "bs_forge_sync_contract.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_abi_maps.h"
#include "p_vk_kit_sampler.h"
#include "p_vk_image_layout.h"
#include "p_vk_kit_image.h"
#include "bs_forge_temper_contract.h"
#include <stddef.h>

#define VK_MAX_HOST_TEX        65536u
#define VK_HOST_TEX_PHYS_CAP   65536u
#define VK_TRANS_3D_CAP        8u
#define VK_TRANS_FB_CAP        16u

typedef struct vk_trans_slot {
    uint32_t  phys_slot, phys_gen, anvil_handle;
    bs_tex_id bound_tid;
    uint32_t  w, h, mips, layers, fmt, samples, tex_type;
    uint64_t  last_use;
} vk_trans_slot_t;

typedef struct vk_host_tex {
    uint32_t phys_slot, phys_gen, width, height, pixel_format, mip_levels, usage_flags, deferred_uf, policy_flags;
    uint32_t sample_count, parent_vtex, view_ref_cnt, real_view_ref_cnt, bindless_elem, bindless_ref_cnt;
    uint64_t lru_frame;
    uint64_t lru_tick;
    uint8_t  valid, is_tier2_bc, is_memoryless, explicit_transient;
    uint8_t  is_view, is_bufview, is_alias, is_rt;
    uint8_t  is_cube, is_3d, uploaded, is_swapchain;
    uint8_t  image_type, tiling, phys_deferred, was_evicted;
    uint32_t vk_format, vk_usage, vk_flags, bound_mem_id;
    uint64_t bound_mem_off;
    uint16_t array_layers, depth, view_base_mip, view_base_layer, bufview_texel_shift;
    uint32_t view_swizzle;
    float    view_min_lod;
    uint8_t  view_tex_type;
    uint32_t vol_shadow_slot, vol_shadow_gen, plane_vtex[3], content_epoch, ycbcr_synced_epoch;
    uint32_t samp_backing_slot, samp_backing_gen, samp_shadow_slot, samp_shadow_gen, samp_src_slot, samp_src_gen;
    uint8_t  plane_count, is_plane, is_packed_422, is_ycbcr_view, shadow_kind, shadow_dim;
    vk_rt_recur_t rt_recur;
    vk_wire_ycbcr_cfg_t ycbcr;
} vk_host_tex_t;

struct p_vk_images {
    p_vk_images_deps_t           deps;
    bs_mem_t                   *mem;
    uint32_t                    core_caps_flags, core_hw_features;
    vk_tex_bindless_retarget_fn retarget_fn;
    void                       *retarget_ctx;
    uint32_t                    swap_width, swap_height, swap_mtl_fmt, rt_gen, depth_gen;
    vk_rt_recur_t               swap_rt_recur, depth_rt_recur;
    vk_host_tex_t              *host_tex;
    p_vk_kit_image_t           *phys;
    vk_id_pool_t               *tex_pool;
    uint64_t                    tex_lru_clock, last_frame_n;
    uint32_t                    tex_rebind_epoch;
    uint32_t                   *linear_vtex, linear_cnt, linear_cap;
    uint32_t                   *ycbcr_views, ycbcr_cnt, ycbcr_cap;
    uint32_t                   *hot_shared_vtex, hot_shared_cnt, hot_shared_cap;
    p_vk_kit_sampler_t         *smp;
    vk_trans_slot_t             trans_resolve;
    vk_trans_slot_t             trans_postfx;
    vk_trans_slot_t             trans_3d[VK_TRANS_3D_CAP];
    vk_trans_slot_t             trans_fb[VK_TRANS_FB_CAP];
    uint64_t                    trans_seq;
};

static void tm_id_list_add(bs_mem_t *mem, uint32_t **arr, uint32_t *cnt, uint32_t *cap, uint32_t vid) {
    for (uint32_t i = 0u; i < *cnt; i++) {
        if ((*arr)[i] == vid) return;
    }
    if (*cnt >= *cap) {
        uint32_t nc = (*cap) ? (*cap * 2u) : 32u;
        uint32_t *na = (uint32_t *)bs_mem_host_realloc(mem, *arr, (size_t)nc * sizeof(uint32_t), 16u);
        if (!na) return;
        *arr = na; *cap = nc;
    }
    (*arr)[(*cnt)++] = vid;
}

static void tm_id_list_remove(uint32_t *arr, uint32_t *cnt, uint32_t vid) {
    for (uint32_t i = 0u; i < *cnt; i++) {
        if (arr[i] == vid) { arr[i] = arr[--(*cnt)]; return; }
    }
}

static void tm_reset_slot(const p_vk_images_t *tm, vk_host_tex_t *ht) {
    bs_mem_zero(tm->mem, ht, sizeof(*ht));
    ht->valid = 1u; ht->bindless_elem = 0xFFFFFFFFu;
    ht->depth = 1u; ht->mip_levels = 1u; ht->sample_count = 1u; ht->array_layers = 1u;
}

static void tm_clamp_range(uint32_t base, uint32_t cnt, uint32_t max_n, uint32_t *ob, uint32_t *oc) {
    if (max_n == 0u) max_n = 1u;
    if (base >= max_n) base = max_n - 1u;
    if (cnt == 0xFFFFFFFFu || cnt == 0u || (uint64_t)base + (uint64_t)cnt > (uint64_t)max_n) cnt = max_n - base;
    *ob = base; *oc = cnt;
}

static vk_img_geom_t tm_host_geom(const vk_host_tex_t *ht) {
    return (vk_img_geom_t){
        .vk_format = ht->vk_format, .width = ht->width, .height = ht->height,
        .depth = ht->depth, .mip_levels = ht->mip_levels, .array_layers = ht->array_layers,
        .sample_count = ht->sample_count, .vk_usage = ht->vk_usage, .vk_flags = ht->vk_flags,
        .image_type = ht->image_type, .tiling = ht->tiling, .is_3d = ht->is_3d,
    };
}

static void tm_calc_subres(const p_vk_images_t *tm, const vk_host_tex_t *ht, uint32_t aspect,
                           uint32_t mip, uint32_t lay, vk_ans_subres_layout_pkt_t *lans) {
    vk_img_geom_t g = tm_host_geom(ht);
    p_vk_image_layout_calc_geom_subres(tm->deps.frame, &g, NULL, aspect, mip, lay, lans);
}

static int tm_is_swapchain_id(uint32_t slot) {
    return (slot == VK_WIRE_SWAPCHAIN_TEX_ID || slot == VK_INT_RT_OFFSCREEN ||
            (slot >= VK_WIRE_SWAPCHAIN_TEX_BASE && slot < VK_WIRE_SWAPCHAIN_TEX_BASE + 8u));
}

static struct bs_core_cmd_enc *tm_enc(p_vk_images_t *tm) {
    return (tm && tm->deps.get_enc_fn) ? tm->deps.get_enc_fn(tm->deps.enc_cb_ctx) : NULL;
}

static void tm_retarget(p_vk_images_t *tm, uint32_t canon_vid, uint32_t new_phys, int clear_vtex) {
    if (tm && tm->retarget_fn) tm->retarget_fn(tm->retarget_ctx, canon_vid, new_phys, clear_vtex);
}

static bs_tex_id tm_res_create_tex(p_vk_images_t *tm, const bs_core_texture_desc_t *desc, uint64_t retire_f) {
    if (!tm || !tm->deps.res_svc || !tm->deps.res_svc->vt || !tm->deps.res_svc->vt->create_tex || !desc) {
        return (bs_tex_id){ 0ull };
    }
    bs_core_texture_desc_t clean = *desc;
    p_vk_images_sanitize_desc(tm, &clean);
    bs_tex_id tid = tm->deps.res_svc->vt->create_tex(tm->deps.res_svc->res, &clean);
    if (BS_TEX_ID_IS_VALID(tid)) p_vk_kit_image_set_id(tm->phys, clean.slot, clean.gen, tid, retire_f);
    return tid;
}

static bs_tex_id tm_res_create_tex_view(p_vk_images_t *tm, const vk_create_img_view_pkt_t *vp, uint64_t retire_f) {
    if (!tm || !tm->deps.res_svc || !tm->deps.res_svc->vt || !tm->deps.res_svc->vt->create_tex_view || !vp) {
        return (bs_tex_id){ 0ull };
    }
    bs_tex_id pid = p_vk_images_resolve_id(tm, vp->src_slot, vp->src_gen);
    if (!BS_TEX_ID_IS_VALID(pid)) return (bs_tex_id){ 0ull };
    bs_core_tex_view_desc_t tv = {
        vp->slot, vp->gen, vp->src_slot, vp->src_gen,
        vp->pixel_format, vp->tex_type, vp->base_mip, vp->mip_count,
        vp->base_layer, vp->layer_count, vp->swizzle, vp->min_lod
    };
    bs_tex_id tid = tm->deps.res_svc->vt->create_tex_view(tm->deps.res_svc->res, pid, &tv);
    if (BS_TEX_ID_IS_VALID(tid)) p_vk_kit_image_set_id(tm->phys, vp->slot, vp->gen, tid, retire_f);
    return tid;
}

int p_vk_images_phys_valid(uint32_t ps)        { return p_vk_kit_image_valid(ps); }
int p_vk_images_slot_is_rg_managed(uint32_t ps) { return p_vk_kit_image_valid(ps); }

static int tm_evict_probe_cb(void *cb_ctx, uint32_t owner_vtex, uint64_t host_frame_n,
                             int *out_is_cold, int *out_is_bound, uint64_t *out_lru_tick) {
    const p_vk_images_t *tm = (const p_vk_images_t *)cb_ctx;
    if (!tm || !tm->host_tex || owner_vtex == 0u || owner_vtex >= VK_MAX_HOST_TEX) return 0;
    const vk_host_tex_t *o = &tm->host_tex[owner_vtex];
    if (!o->valid || !o->is_tier2_bc || o->real_view_ref_cnt > 0u) return 0;
    if (out_is_cold)  *out_is_cold  = (o->lru_frame + 2ull < host_frame_n) ? 1 : 0;
    if (out_is_bound) *out_is_bound = (o->bindless_ref_cnt != 0u) ? 1 : 0;
    if (out_lru_tick) *out_lru_tick = o->lru_tick;
    return 1;
}

static uint64_t tm_safe_retire_fn(const p_vk_images_t *tm, uint64_t min_rf) {
    uint64_t rf = min_rf;
    if (tm && tm->deps.safe_retire_fn) {
        uint64_t live = tm->deps.safe_retire_fn(tm->deps.enc_cb_ctx);
        if (live > rf) rf = live;
    }
    return rf;
}

static void tm_destroy_anvil_slot(p_vk_images_t *tm, uint32_t ps, uint64_t *io_retire_f) {
    if (!tm || ps >= BS_ANVIL_MAX_SLOTS || !tm->deps.rg) return;
    int remapped = (tm->deps.frame->tex_is_remapped && tm->deps.frame->tex_is_remapped(tm->deps.rg, ps)) ? 1 : 0;
    struct bs_core_cmd_enc *enc = NULL;
    if (remapped) {
        if (tm->deps.quiesce_fn) tm->deps.quiesce_fn(tm->deps.enc_cb_ctx, VK_PASS_QUIESCE_ALL);
        enc = tm_enc(tm);
    }
    tm->deps.frame->destroy_tex(tm->deps.rg, enc, ps);
    if (remapped && io_retire_f) {
        uint64_t min_rf = tm->last_frame_n + 1ull;
        if (tm->deps.sync_svc && tm->deps.sync_svc->vt && tm->deps.sync_svc->vt->submitted_serial) {
            uint64_t sub1 = tm->deps.sync_svc->vt->submitted_serial(tm->deps.sync_svc->sync) + 1ull;
            if (sub1 > min_rf) min_rf = sub1;
        }
        uint64_t safe_rf = tm_safe_retire_fn(tm, min_rf);
        if (safe_rf > *io_retire_f) *io_retire_f = safe_rf;
    }
}

static uint64_t tm_evict_commit_cb(void *cb_ctx, uint32_t owner_vtex, uint32_t victim_ps) {
    p_vk_images_t *tm = (p_vk_images_t *)cb_ctx;
    if (!tm) return 0ull;
    if (owner_vtex > 0u && owner_vtex < VK_MAX_HOST_TEX && tm->host_tex) {
        vk_host_tex_t *v = &tm->host_tex[owner_vtex];
        tm_retarget(tm, owner_vtex, 0u, 0);
        v->phys_slot = 0u; v->phys_gen = 0u; v->was_evicted = 1u;
    }
    uint64_t ev_rf = 0ull;
    tm_destroy_anvil_slot(tm, victim_ps, &ev_rf);
    tm->tex_rebind_epoch++;
    return ev_rf;
}

p_vk_images_t *p_vk_images_create(const p_vk_images_deps_t *deps) {
    bs_mem_t *mem = NULL;
    p_vk_images_t *tm = (p_vk_images_t *)bs_mem_host_calloc(mem, 1u, sizeof(*tm));
    if (!tm) return NULL;
    tm->mem = mem;
    if (deps) tm->deps = *deps;
    if (!tm->deps.tex_policy)    tm->deps.tex_policy    = bs_forge_frame_get_tex_policy_v1();
    if (!tm->deps.heap_alias)    tm->deps.heap_alias    = bs_forge_frame_get_heap_alias_v1();
    if (!tm->deps.upload_policy) tm->deps.upload_policy = bs_forge_frame_get_upload_policy_v1();
    if (tm->deps.res_svc && tm->deps.res_svc->vt && tm->deps.res_svc->vt->get_caps) {
        bs_core_caps_t cc = {0};
        tm->deps.res_svc->vt->get_caps(tm->deps.res_svc->res, &cc);
        tm->core_caps_flags  = cc.flags;
        tm->core_hw_features = cc.hw_features;
    }
    tm->swap_width = 800u; tm->swap_height = 600u; tm->swap_mtl_fmt = BS_CORE_FMT_BGRA8_UNORM;
    tm->rt_gen = 1u; tm->depth_gen = 1u; tm->tex_rebind_epoch = 1u;

    tm->host_tex = (vk_host_tex_t *)bs_mem_host_calloc(mem, VK_MAX_HOST_TEX, sizeof(vk_host_tex_t));
    p_vk_kit_image_deps_t pdeps = {
        tm->deps.sync_svc, tm->deps.res_svc, tm_evict_probe_cb, tm_evict_commit_cb, tm
    };
    tm->phys = p_vk_kit_image_create(&pdeps);
    vk_id_pool_cfg_t tcfg = { 1u, VK_MAX_HOST_TEX, VK_MAX_HOST_TEX, VK_INT_RT_OFFSCREEN, 4096u };
    tm->tex_pool = vk_id_pool_create(&tcfg);
    p_vk_kit_sampler_deps_t sdeps = { tm->deps.res_svc };
    tm->smp = p_vk_kit_sampler_create(&sdeps);

    if (!tm->host_tex || !tm->phys || !tm->tex_pool || !tm->smp) {
        p_vk_images_destroy(tm);
        return NULL;
    }
    return tm;
}

void p_vk_images_destroy(p_vk_images_t *tm) {
    if (!tm) return;
    bs_mem_t *mem = tm->mem;
    bs_mem_host_free(mem, tm->linear_vtex); bs_mem_host_free(mem, tm->ycbcr_views);
    bs_mem_host_free(mem, tm->hot_shared_vtex); bs_mem_host_free(mem, tm->host_tex);
    p_vk_kit_image_destroy(tm->phys); vk_id_pool_destroy(tm->tex_pool); p_vk_kit_sampler_destroy(tm->smp);
    bs_mem_host_free(mem, tm);
}
bs_tex_id p_vk_images_resolve_id(const p_vk_images_t *tm, uint32_t ps, uint32_t pg) { return (tm && ps != 0u) ? p_vk_kit_image_resolve_id(tm->phys, ps, pg) : (bs_tex_id){ 0ull }; }
bs_tex_id p_vk_images_resolve_id_cb(const void *ctx, uint32_t ps, uint32_t pg) { return p_vk_images_resolve_id((const p_vk_images_t *)ctx, ps, pg); }
void p_vk_images_set_ext_tex_id(p_vk_images_t *tm, uint32_t ps, uint32_t pg, bs_tex_id tid, uint64_t rf) { if (tm && tm->phys) p_vk_kit_image_set_id(tm->phys, ps, pg, tid, rf); }
void p_vk_images_destroy_ext_tex_id(p_vk_images_t *tm, uint32_t ps, uint32_t pg, uint64_t rf) { if (tm && tm->phys) p_vk_kit_image_destroy_id(tm->phys, ps, pg, rf); }
static vk_trans_slot_t *tm_trans_find_slot(p_vk_images_t *tm, uint32_t phys_slot) {
    if (!tm || phys_slot == 0u) return NULL;
    if (tm->trans_resolve.phys_slot == phys_slot) return &tm->trans_resolve;
    if (tm->trans_postfx.phys_slot == phys_slot)  return &tm->trans_postfx;
    for (uint32_t i = 0u; i < VK_TRANS_3D_CAP; i++) {
        if (tm->trans_3d[i].phys_slot == phys_slot) return &tm->trans_3d[i];
    }
    for (uint32_t i = 0u; i < VK_TRANS_FB_CAP; i++) {
        if (tm->trans_fb[i].phys_slot == phys_slot) return &tm->trans_fb[i];
    }
    return NULL;
}

static void tm_trans_release_entry(p_vk_images_t *tm, vk_trans_slot_t *ts, uint64_t retire_f) {
    if (!tm || !ts || ts->anvil_handle == 0u) return;
    uint32_t th = ts->anvil_handle;
    ts->anvil_handle = 0u;
    if (tm->deps.rg && tm->deps.heap_alias && tm->deps.heap_alias->transient_release_tex) {
        tm->deps.heap_alias->transient_release_tex(tm->deps.rg, th, retire_f);
    }
}

static int tm_trans_slot_in_list(uint32_t slot, const uint32_t *excl, uint32_t excl_cnt) {
    if (slot == 0u || !excl) return 0;
    for (uint32_t i = 0u; i < excl_cnt; i++) {
        if (excl[i] == slot) return 1;
    }
    return 0;
}

static int tm_trans_acquire_into(p_vk_images_t *tm, vk_trans_slot_t *ts, uint32_t fixed_slot,
                                 const bs_core_texture_desc_t *desc, uint32_t scope_flags,
                                 uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen) {
    if (!tm || !ts || !desc || !tm->phys || !tm->deps.rg || !tm->deps.heap_alias ||
        !tm->deps.heap_alias->transient_acquire_tex ||
        desc->width == 0u || desc->height == 0u || desc->pixel_format == 0u) {
        return 0;
    }
    if (host_frame_n > tm->last_frame_n) tm->last_frame_n = host_frame_n;
    uint64_t retire_f = tm_safe_retire_fn(tm, host_frame_n + 2ull);
    if (ts->anvil_handle != 0u) tm_trans_release_entry(tm, ts, retire_f);
    if (fixed_slot != 0u) {
        ts->phys_slot = fixed_slot;
    } else if (ts->phys_slot == 0u) {
        uint32_t g = 0u;
        uint32_t sl = p_vk_kit_image_alloc(tm->phys, 1, 0u, retire_f, &g);
        if (sl == 0u) return 0;
        ts->phys_slot = sl;
    }
    bs_core_texture_desc_t clean = *desc;
    clean.slot = ts->phys_slot;
    clean.gen  = ts->phys_gen ? ts->phys_gen : 1u;
    p_vk_images_sanitize_desc(tm, &clean);
    bs_tex_id tid = { 0ull };
    uint32_t th = 0u;
    if (tm->deps.heap_alias->transient_acquire_tex(tm->deps.rg, tm_enc(tm), &clean, scope_flags,
                                                   retire_f, &tid, &th) != BS_ANVIL_OK ||
        !BS_TEX_ID_IS_VALID(tid)) {
        return 0;
    }
    if (ts->phys_gen == 0u || ts->bound_tid.raw != tid.raw) {
        uint32_t ng = (fixed_slot != 0u)
                          ? ((ts->phys_gen + 1u != 0u) ? (ts->phys_gen + 1u) : 1u)
                          : p_vk_kit_image_next_gen(tm->phys, ts->phys_slot);
        p_vk_kit_image_bind_borrowed_id(tm->phys, ts->phys_slot, ng, tid, retire_f);
        ts->phys_gen  = ng;
        ts->bound_tid = tid;
    }
    ts->anvil_handle = th;
    ts->last_use     = ++tm->trans_seq;
    if (out_slot) *out_slot = ts->phys_slot;
    if (out_gen)  *out_gen  = ts->phys_gen;
    return 1;
}

int p_vk_images_ensure_resolve_tmp(p_vk_images_t *tm, uint32_t w, uint32_t h, uint32_t mtl_fmt,
                                   uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen) {
    if (!tm || w == 0u || h == 0u || mtl_fmt == 0u) return 0;
    bs_core_texture_desc_t td = { VK_INT_RESOLVE_TMP_TEX, 1u, w, h, mtl_fmt, 1u, 1u, 1u | 2u };
    return tm_trans_acquire_into(tm, &tm->trans_resolve, VK_INT_RESOLVE_TMP_TEX, &td,
                                 BS_ANVIL_TRANS_SCOPE_PASS, host_frame_n, out_slot, out_gen);
}

int p_vk_images_ensure_3d_stage(p_vk_images_t *tm, uint32_t idx, uint32_t w, uint32_t h, uint32_t layers,
                                uint32_t mtl_fmt, uint32_t samples, uint64_t host_frame_n,
                                uint32_t *out_slot, uint32_t *out_gen) {
    if (!tm || idx >= VK_TRANS_3D_CAP || w == 0u || h == 0u || layers < 2u || layers > 2048u || mtl_fmt == 0u) {
        return 0;
    }
    uint32_t sc = samples ? samples : 1u;
    uint32_t uf = (1u | 2u) | (1u << 8) | ((layers & 0xFFFFu) << 16);
    bs_core_texture_desc_t td = { 0u, 1u, w, h, mtl_fmt, 1u, sc, uf };
    return tm_trans_acquire_into(tm, &tm->trans_3d[idx], 0u, &td,
                                 BS_ANVIL_TRANS_SCOPE_PASS, host_frame_n, out_slot, out_gen);
}

int p_vk_images_ensure_fb_stage(p_vk_images_t *tm, const uint32_t *excl_slots, uint32_t excl_cnt,
                                uint32_t w, uint32_t h, uint32_t mips, uint32_t layers, uint32_t mtl_fmt,
                                uint32_t samples, uint32_t tex_type, uint64_t host_frame_n,
                                uint32_t *out_slot, uint32_t *out_gen) {
    if (!tm || w == 0u || h == 0u || mtl_fmt == 0u) return 0;
    uint32_t sc = samples ? samples : 1u;
    uint32_t ml = mips ? mips : 1u;
    uint32_t ly = layers ? layers : 1u;
    uint32_t pick = VK_TRANS_FB_CAP;
    for (uint32_t i = 0u; i < VK_TRANS_FB_CAP; i++) {
        const vk_trans_slot_t *ts = &tm->trans_fb[i];
        if (ts->phys_slot == 0u || ts->anvil_handle != 0u) continue;
        if (tm_trans_slot_in_list(ts->phys_slot, excl_slots, excl_cnt)) continue;
        if (ts->w == w && ts->h == h && ts->mips == ml && ts->layers == ly &&
            ts->fmt == mtl_fmt && ts->samples == sc && ts->tex_type == tex_type) {
            pick = i;
            break;
        }
    }
    if (pick >= VK_TRANS_FB_CAP) {
        uint64_t best_use = UINT64_MAX;
        for (uint32_t i = 0u; i < VK_TRANS_FB_CAP; i++) {
            const vk_trans_slot_t *ts = &tm->trans_fb[i];
            if (ts->phys_slot == 0u) { pick = i; break; }
            if (ts->anvil_handle != 0u || tm_trans_slot_in_list(ts->phys_slot, excl_slots, excl_cnt)) continue;
            if (ts->last_use < best_use) { best_use = ts->last_use; pick = i; }
        }
    }
    if (pick >= VK_TRANS_FB_CAP) return 0;
    uint32_t uf = (1u | 2u) | ((tex_type & 0xFu) << 8) | ((ly & 0xFFFFu) << 16);
    bs_core_texture_desc_t td = { 0u, 1u, w, h, mtl_fmt, ml, sc, uf };
    if (!tm_trans_acquire_into(tm, &tm->trans_fb[pick], 0u, &td,
                               BS_ANVIL_TRANS_SCOPE_PASS, host_frame_n, out_slot, out_gen)) {
        return 0;
    }
    tm->trans_fb[pick].w        = w;
    tm->trans_fb[pick].h        = h;
    tm->trans_fb[pick].mips     = ml;
    tm->trans_fb[pick].layers   = ly;
    tm->trans_fb[pick].fmt      = mtl_fmt;
    tm->trans_fb[pick].samples  = sc;
    tm->trans_fb[pick].tex_type = tex_type;
    return 1;
}

int p_vk_images_ensure_postfx_out(p_vk_images_t *tm, uint32_t w, uint32_t h, uint32_t mtl_fmt,
                                  uint64_t host_frame_n, uint32_t *out_gen) {
    if (!tm || w == 0u || h == 0u || mtl_fmt == 0u) return 0;
    bs_core_texture_desc_t td = { VK_INT_POSTFX_OUT_TEX, 1u, w, h, mtl_fmt, 1u, 1u, 1u | 2u | 4u };
    return tm_trans_acquire_into(tm, &tm->trans_postfx, VK_INT_POSTFX_OUT_TEX, &td,
                                 BS_ANVIL_TRANS_SCOPE_FRAME, host_frame_n, NULL, out_gen);
}

void p_vk_images_release_transient_slot(p_vk_images_t *tm, uint32_t phys_slot, uint64_t host_frame_n) {
    if (!tm || phys_slot == 0u) return;
    if (host_frame_n > tm->last_frame_n) tm->last_frame_n = host_frame_n;
    vk_trans_slot_t *ts = tm_trans_find_slot(tm, phys_slot);
    if (ts) tm_trans_release_entry(tm, ts, tm_safe_retire_fn(tm, host_frame_n + 2ull));
}

void p_vk_images_unbind_transient_slot(p_vk_images_t *tm, uint32_t phys_slot) {
    if (!tm || !tm->phys || phys_slot == 0u) return;
    vk_trans_slot_t *ts = tm_trans_find_slot(tm, phys_slot);
    if (ts) {
        tm_trans_release_entry(tm, ts, tm_safe_retire_fn(tm, tm->last_frame_n + 2ull));
        ts->bound_tid.raw = 0ull;
        ts->phys_gen      = 0u;
    }
    p_vk_kit_image_unbind_borrowed_id(tm->phys, phys_slot, 0ull);
}

static void tm_check_cold_demotes(p_vk_images_t *tm);

void p_vk_images_on_end_frame(p_vk_images_t *tm) {
    if (!tm) return;
    /* Anvil end_frame() automatically releases SCOPE_FRAME entries; clear our cached handle. */
    tm->trans_postfx.anvil_handle = 0u;
    uint64_t retire_f = tm_safe_retire_fn(tm, tm->last_frame_n + 2ull);
    tm_trans_release_entry(tm, &tm->trans_resolve, retire_f);
    for (uint32_t i = 0u; i < VK_TRANS_3D_CAP; i++) tm_trans_release_entry(tm, &tm->trans_3d[i], retire_f);
    for (uint32_t i = 0u; i < VK_TRANS_FB_CAP; i++) tm_trans_release_entry(tm, &tm->trans_fb[i], retire_f);
    tm_check_cold_demotes(tm);
}
void p_vk_images_set_bindless_retarget(p_vk_images_t *tm, vk_tex_bindless_retarget_fn fn, void *cb_ctx) { if (tm) { tm->retarget_fn = fn; tm->retarget_ctx = cb_ctx; } }
void p_vk_images_set_swapchain_state(p_vk_images_t *tm, uint32_t width, uint32_t height, uint32_t mtl_fmt, uint32_t rt_gen, uint32_t depth_gen) {
    if (!tm) return;
    if (width > 0u) tm->swap_width = width;
    if (height > 0u) tm->swap_height = height;
    if (mtl_fmt > 0u) tm->swap_mtl_fmt = mtl_fmt;
    tm->rt_gen = rt_gen; tm->depth_gen = depth_gen;
    tm->swap_rt_recur = (vk_rt_recur_t){ 0u, 0u }; tm->depth_rt_recur = (vk_rt_recur_t){ 0u, 0u };
}
uint32_t p_vk_images_swapchain_mtl_fmt(const p_vk_images_t *tm) { return (tm && tm->swap_mtl_fmt) ? tm->swap_mtl_fmt : BS_CORE_FMT_BGRA8_UNORM; }
int p_vk_images_is_swapchain(const p_vk_images_t *tm, uint32_t vtex_id) {
    if (tm_is_swapchain_id(vtex_id)) return 1;
    return (tm && tm->host_tex && vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX && tm->host_tex[vtex_id].valid && tm->host_tex[vtex_id].is_swapchain) ? 1 : 0;
}

void p_vk_images_retire_up_to(p_vk_images_t *tm, uint64_t done_frame) { if (tm) p_vk_kit_image_retire_up_to(tm->phys, done_frame); }
static uint32_t tm_alloc_phys(p_vk_images_t *tm, int tier1, uint32_t owner_vtex, uint64_t host_frame_n, uint32_t *out_gen) {
    return tm ? p_vk_kit_image_alloc(tm->phys, tier1, owner_vtex, host_frame_n, out_gen) : 0u;
}
static void tm_release_unused_phys(p_vk_images_t *tm, uint32_t ps) { if (tm) p_vk_kit_image_release_unused(tm->phys, ps); }
void p_vk_images_sanitize_desc(const p_vk_images_t *tm, bs_core_texture_desc_t *at) { vk_mtl_sanitize_tex_desc(tm ? tm->deps.frame : NULL, (tm && tm->deps.temper_svc) ? tm->deps.temper_svc->profile : NULL, at); }

static void tm_emit_create(p_vk_images_t *tm, const vk_host_tex_t *ht, uint32_t nib_recreate_code) {
    if (!tm || !ht || !p_vk_images_phys_valid(ht->phys_slot)) return;
    uint32_t pw = ht->width, ph = ht->height;
    if (ht->is_packed_422) { pw = (pw + 1u) >> 1; if (pw == 0u) pw = 1u; }
    bs_core_texture_desc_t at = {
        ht->phys_slot, ht->phys_gen, pw, ph,
        ht->pixel_format ? ht->pixel_format : BS_CORE_FMT_RGBA8_UNORM,
        ht->mip_levels ? ht->mip_levels : 1u,
        ht->sample_count ? ht->sample_count : 1u,
        ht->usage_flags ? ht->usage_flags : (1u | 8u)
    };
    p_vk_images_sanitize_desc(tm, &at);
    bs_tex_id tid = tm_res_create_tex(tm, &at, tm_safe_retire_fn(tm, tm->last_frame_n + 2ull));
    if (at.slot < BS_ANVIL_MAX_SLOTS && tm->deps.rg) {
        uint8_t rg_flags = ((at.usage_flags & BS_ANVIL_TEX_USE_MEMORYLESS) != 0u) ? BS_ANVIL_TEX_MEMORYLESS : 0u;
        if (ht->bindless_ref_cnt > 0u || ht->tiling == VK_WIRE_IMG_TILING_LINEAR) rg_flags |= BS_ANVIL_TEX_PINNED;
        bs_anvil_tex_usage_plan_t pol = {
            .active_usage   = at.usage_flags & BS_ANVIL_TEX_USE_MASK,
            .deferred_usage = ht->deferred_uf & 0xFFu,
            .policy_flags   = ht->policy_flags,
        };
        if (tm->deps.tex_policy && tm->deps.tex_policy->register_tex_ex) {
            tm->deps.tex_policy->register_tex_ex(tm->deps.rg, at.slot, at.gen, tid,
                                                 at.width, at.height, at.pixel_format,
                                                 at.mip_levels, at.sample_count, rg_flags, &pol);
        } else {
            tm->deps.frame->register_tex(tm->deps.rg, at.slot, at.gen, tid,
                                         at.width, at.height, at.pixel_format,
                                         at.mip_levels, at.sample_count, rg_flags);
        }
    }
    bs_nibbler_emit_recreate(tm->deps.nibbler, "subsys.vk", nib_recreate_code, __func__, at.slot, at.gen,
                             at.width, at.height);
    if (nib_recreate_code != 0u && ht >= tm->host_tex && ht < tm->host_tex + VK_MAX_HOST_TEX) {
        uint32_t vid = (uint32_t)(ht - tm->host_tex);
        bs_nibbler_fault(tm->deps.nibbler, "subsys.vk", ht->view_ref_cnt ? BS_NIB_LEVEL_WARN : BS_NIB_LEVEL_INFO,
                         ht->view_ref_cnt ? "recreate_with_views" : "recreate_vtex_info", __func__, vid, at.pixel_format,
                         BS_NIB_FMT_U16_PAIR, "views_code", ((ht->view_ref_cnt & 0xFFFFu) << 16) | ((nib_recreate_code - BS_NIB_BUILTIN_RECREATE_LOST) & 0xFFFFu));
    }
}

static void tm_recreate_child_views(p_vk_images_t *tm, uint32_t parent_vtex) {
    if (!tm || !tm->host_tex || parent_vtex == 0u || parent_vtex >= VK_MAX_HOST_TEX) return;
    vk_host_tex_t *par = &tm->host_tex[parent_vtex];
    if (!par->valid || !p_vk_images_phys_valid(par->phys_slot)) return;
    if (++par->content_epoch == 0u) par->content_epoch = 1u;
    if (par->real_view_ref_cnt == 0u) return;
    uint32_t remaining = par->real_view_ref_cnt;
    uint32_t par_rg = (par->phys_slot < BS_ANVIL_MAX_SLOTS) ? par->phys_slot : 0u;
    for (uint32_t vid = 1u; vid < VK_MAX_HOST_TEX && remaining > 0u; vid++) {
        vk_host_tex_t *ch = &tm->host_tex[vid];
        int has_real = (!ch->is_alias && !ch->is_ycbcr_view && p_vk_images_phys_valid(ch->phys_slot));
        int has_ssrc = p_vk_images_phys_valid(ch->samp_src_slot);
        if (!ch->valid || !ch->is_view || (!has_real && !has_ssrc) || ch->parent_vtex != parent_vtex) continue;
        remaining--;
        vk_create_img_view_pkt_t vp;
        bs_mem_zero(tm->mem, &vp, sizeof(vp));
        vp.src_slot     = par->phys_slot;
        vp.src_gen      = par->phys_gen;
        vp.pixel_format = ch->pixel_format ? ch->pixel_format : par->pixel_format;
        vp.base_mip     = ch->view_base_mip;
        vp.mip_count    = ch->mip_levels ? ch->mip_levels : 1u;
        vp.base_layer   = ch->view_base_layer;
        vp.layer_count  = ch->array_layers ? ch->array_layers : 1u;
        if (has_real) {
            uint32_t pg = p_vk_kit_image_next_gen(tm->phys, ch->phys_slot);
            ch->phys_gen = pg;
            vp.slot = ch->phys_slot; vp.gen = pg;
            vp.tex_type = ch->view_tex_type; vp.swizzle = ch->view_swizzle; vp.min_lod = ch->view_min_lod;
            bs_tex_id vtid = tm_res_create_tex_view(tm, &vp, tm->last_frame_n + 2ull);
            if (tm->deps.rg && p_vk_images_slot_is_rg_managed(par_rg) && p_vk_images_slot_is_rg_managed(ch->phys_slot)) {
                tm->deps.frame->register_tex_view(tm->deps.rg, ch->phys_slot, pg, vtid, par_rg, vp.pixel_format, vp.mip_count);
            }
            if (ch->bindless_ref_cnt > 0u && ch->samp_shadow_slot == 0u) tm_retarget(tm, vid, ch->phys_slot, 0);
        }
        if (has_ssrc) {
            uint32_t sg = p_vk_kit_image_next_gen(tm->phys, ch->samp_src_slot);
            ch->samp_src_gen = sg;
            vp.slot = ch->samp_src_slot; vp.gen = sg;
            vp.tex_type = par->is_cube ? 2u : 0u; vp.swizzle = 0u; vp.min_lod = 0.0f;
            (void)tm_res_create_tex_view(tm, &vp, tm->last_frame_n + 2ull);
        }
        if (ch->real_view_ref_cnt > 0u) tm_recreate_child_views(tm, vid);
    }
}

void p_vk_images_ensure_phys(p_vk_images_t *tm, uint32_t vtex_id, uint64_t host_frame_n) {
    if (!tm || !tm->host_tex || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return;
    if (host_frame_n > tm->last_frame_n) tm->last_frame_n = host_frame_n;
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (!ht->valid) return;
    if (ht->is_alias && ht->parent_vtex > 0u && ht->parent_vtex < VK_MAX_HOST_TEX &&
        tm->host_tex[ht->parent_vtex].valid) {
        vtex_id = ht->parent_vtex;
        ht = &tm->host_tex[vtex_id];
    }
    if (ht->phys_slot != 0u) {
        if (ht->phys_deferred) { ht->phys_deferred = 0u; tm_emit_create(tm, ht, 0u); }
        if (ht->is_tier2_bc) {
            ht->lru_frame = host_frame_n;
            ht->lru_tick  = ++tm->tex_lru_clock;
        }
        return;
    }
    if (!ht->is_tier2_bc) return;
    uint32_t pg = 0u;
    uint32_t ps = tm_alloc_phys(tm, 0, vtex_id, host_frame_n, &pg);
    if (ps == 0u) return;
    ht->phys_slot = ps;
    ht->phys_gen  = pg;
    ht->lru_frame = host_frame_n;
    ht->lru_tick  = ++tm->tex_lru_clock;
    tm_emit_create(tm, ht, ht->was_evicted ? BS_NIB_BUILTIN_RECREATE_EVICTED : 0u);
    ht->was_evicted = 0u;
    tm_retarget(tm, vtex_id, ps, 0);
    tm->tex_rebind_epoch++;
}

static vk_host_tex_t *tm_resolve_parent_mut(p_vk_images_t *tm, uint32_t vtex_id, uint32_t *out_canon) {
    if (!tm || !tm->host_tex || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return NULL;
    uint32_t canon_id = vtex_id;
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (ht->valid && (ht->is_alias || ht->is_view) && ht->parent_vtex > 0u &&
        ht->parent_vtex < VK_MAX_HOST_TEX && tm->host_tex[ht->parent_vtex].valid) {
        canon_id = ht->parent_vtex;
        ht = &tm->host_tex[canon_id];
    }
    if (out_canon) *out_canon = canon_id;
    return ht;
}

static void tm_emit_demote_loss(const p_vk_images_t *tm, uint32_t canon_id, const vk_host_tex_t *ht) {
    bs_nibbler_fault(tm->deps.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "memless_demote_loss",
                     __func__, canon_id, ht->phys_slot, BS_NIB_FMT_U16_PAIR, "dims",
                     ((ht->width & 0xFFFFu) << 16) | (ht->height & 0xFFFFu));
}

static void tm_recreate_phys_inplace(p_vk_images_t *tm, uint32_t canon_id, vk_host_tex_t *ht, uint32_t nib_code) {
    ht->phys_gen = p_vk_kit_image_next_gen(tm->phys, ht->phys_slot);
    tm_emit_create(tm, ht, nib_code);
    if (ht->bindless_ref_cnt > 0u) tm_retarget(tm, canon_id, ht->phys_slot, 0);
    tm_recreate_child_views(tm, canon_id);
    tm->tex_rebind_epoch++;
}

static void tm_retire_phys_slot(p_vk_images_t *tm, uint32_t owner_vtex,
                                uint32_t ps, uint32_t pg, uint64_t retire_f) {
    if (!p_vk_images_phys_valid(ps)) return;
    tm_destroy_anvil_slot(tm, ps, &retire_f);
    p_vk_kit_image_retire(tm->phys, owner_vtex, ps, retire_f);
    p_vk_kit_image_destroy_id(tm->phys, ps, pg, retire_f);
}

static void tm_promote_preserve_texels(p_vk_images_t *tm, uint32_t canon_id, vk_host_tex_t *ht,
                                       uint32_t old_ps, uint32_t old_pg) {
    if (tm->deps.quiesce_fn) tm->deps.quiesce_fn(tm->deps.enc_cb_ctx, VK_PASS_QUIESCE_ALL);
    struct bs_core_cmd_enc *enc = tm_enc(tm);
    uint32_t new_pg = 0u;
    uint32_t new_ps = (enc && tm->deps.rg)
        ? tm_alloc_phys(tm, ht->is_tier2_bc ? 0 : 1, canon_id, tm->last_frame_n, &new_pg)
        : 0u;
    if (new_ps == 0u) { tm_recreate_phys_inplace(tm, canon_id, ht, BS_NIB_BUILTIN_RECREATE_LOST); return; }
    ht->phys_slot = new_ps; ht->phys_gen = new_pg;
    tm_emit_create(tm, ht, BS_NIB_BUILTIN_RECREATE_COPIED);
    struct bs_core_cmd_enc *ce = enc;
    tm->deps.frame->stream_flush_clears(tm->deps.anvil_stream, ce);
    (void)tm->deps.frame->emit_stage_barrier(tm->deps.rg, ce,
                                      BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT, BS_CORE_STAGE_BLIT_BIT);
    (void)tm->deps.frame->copy_tex(tm->deps.rg, ce, old_ps, old_pg, 0u, new_ps, new_pg, 0u, 0u, 0u, 0u, 1);
    tm->deps.frame->mark_tex_cleared(tm->deps.rg, new_ps);
    (void)tm->deps.frame->emit_stage_barrier(tm->deps.rg, ce, BS_CORE_STAGE_BLIT_BIT,
                                      BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT);
    tm_retire_phys_slot(tm, canon_id, old_ps, old_pg, tm_safe_retire_fn(tm, tm->last_frame_n + 2ull));
    if (ht->bindless_ref_cnt > 0u) tm_retarget(tm, canon_id, new_ps, 0);
    tm_recreate_child_views(tm, canon_id);
    tm->tex_rebind_epoch++;
}

static int tm_slot_registered(const p_vk_images_t *tm, const vk_host_tex_t *ht) {
    return (tm && ht && tm->deps.rg && tm->deps.tex_policy && !ht->phys_deferred &&
            p_vk_images_phys_valid(ht->phys_slot) && ht->phys_slot < BS_ANVIL_MAX_SLOTS) ? 1 : 0;
}

static void tm_apply_usage_require(p_vk_images_t *tm, uint32_t canon_id, vk_host_tex_t *ht, uint32_t need_bits) {
    uint32_t old_ps = ht->phys_slot, old_pg = ht->phys_gen;
    ht->deferred_uf &= ~need_bits;
    if (!tm_slot_registered(tm, ht)) {
        if (ht->is_memoryless && (need_bits & (1u | 4u | 16u))) {
            ht->is_memoryless = 0u;
            ht->usage_flags = (ht->usage_flags & ~32u) | 1u;
            ht->policy_flags = (ht->policy_flags | BS_ANVIL_TEX_POL_EXT_READ_SEEN) &
                               ~(BS_ANVIL_TEX_POL_MEMLESS_CAND | BS_ANVIL_TEX_POL_PROMOTE_MEMLESS);
        }
        if ((need_bits & 4u) != 0u) {
            ht->policy_flags &= ~(BS_ANVIL_TEX_POL_MEMLESS_CAND | BS_ANVIL_TEX_POL_PROMOTE_MEMLESS);
        }
        if ((need_bits & (BS_ANVIL_TEX_USE_SHADER_WRITE | BS_ANVIL_TEX_USE_FORMAT_VIEW |
                          BS_ANVIL_TEX_USE_SHARED | BS_ANVIL_TEX_USE_MEMORYLESS)) != 0u) {
            ht->usage_flags  &= ~BS_ANVIL_TEX_USE_LOSSY;
            ht->policy_flags &= ~BS_ANVIL_TEX_POL_LOSSY;
        }
        ht->usage_flags |= need_bits;
        return;
    }
    uint32_t new_low = 0u;
    int act = tm->deps.tex_policy->tex_require_usage(tm->deps.rg, old_ps, need_bits, &new_low);
    ht->usage_flags = (ht->usage_flags & ~BS_ANVIL_TEX_USE_MASK) | (new_low & BS_ANVIL_TEX_USE_MASK);
    if ((new_low & BS_ANVIL_TEX_USE_LOSSY) == 0u) ht->policy_flags &= ~BS_ANVIL_TEX_POL_LOSSY;
    if (act == BS_ANVIL_TEX_ACT_NONE) return;
    if (act == BS_ANVIL_TEX_ACT_PROMOTE_COPY) {
        if ((need_bits & 4u) != 0u) {
            ht->policy_flags &= ~(BS_ANVIL_TEX_POL_MEMLESS_CAND | BS_ANVIL_TEX_POL_PROMOTE_MEMLESS);
        }
        tm_promote_preserve_texels(tm, canon_id, ht, old_ps, old_pg);
        return;
    }
    ht->is_memoryless = 0u;
    ht->policy_flags  = (ht->policy_flags | BS_ANVIL_TEX_POL_EXT_READ_SEEN) &
                        ~(BS_ANVIL_TEX_POL_MEMLESS_CAND | BS_ANVIL_TEX_POL_PROMOTE_MEMLESS);
    if (act == BS_ANVIL_TEX_ACT_DEMOTE_LOSS) tm_emit_demote_loss(tm, canon_id, ht);
    tm_recreate_phys_inplace(tm, canon_id, ht, BS_NIB_BUILTIN_RECREATE_TRANSIENT);
}

void p_vk_images_promote_usage(p_vk_images_t *tm, uint32_t vtex_id, uint32_t add_bits) {
    uint32_t canon_id = 0u;
    vk_host_tex_t *ht = tm_resolve_parent_mut(tm, vtex_id, &canon_id);
    if (!ht || !ht->valid || ht->is_view || ht->is_bufview) return;
    if (!vk_mtl_fmt_supports_shader_write(tm->deps.frame, ht->pixel_format) || ht->sample_count > 1u) add_bits &= ~4u;
    if (!vk_mtl_fmt_supports_pfv(ht->pixel_format)) add_bits &= ~16u;
    uint32_t promote = ht->deferred_uf & add_bits;
    if (promote != 0u) tm_apply_usage_require(tm, canon_id, ht, promote);
}

void p_vk_images_ensure_usage(p_vk_images_t *tm, uint32_t vtex_id, uint32_t need_bits) {
    uint32_t canon_id = 0u;
    vk_host_tex_t *ht = tm_resolve_parent_mut(tm, vtex_id, &canon_id);
    if (!ht || !ht->valid || ht->is_view || ht->is_bufview) return;
    if (!vk_mtl_fmt_supports_shader_write(tm->deps.frame, ht->pixel_format) || ht->sample_count > 1u) need_bits &= ~4u;
    if (!vk_mtl_fmt_supports_pfv(ht->pixel_format)) need_bits &= ~16u;
    uint32_t missing = need_bits & ~ht->usage_flags;
    if (missing != 0u) tm_apply_usage_require(tm, canon_id, ht, missing);
}

int p_vk_images_note_upload(p_vk_images_t *tm, uint32_t vtex_id, int full_overwrite) {
    uint32_t canon_id = 0u;
    vk_host_tex_t *ht = tm_resolve_parent_mut(tm, vtex_id, &canon_id);
    if (!ht || !ht->valid || ht->is_rt || ht->is_view || ht->is_bufview || ht->is_swapchain ||
        ht->is_tier2_bc || ht->is_3d || ht->is_cube || ht->sample_count > 1u ||
        ht->tiling == VK_WIRE_IMG_TILING_LINEAR || !tm_slot_registered(tm, ht) ||
        !tm->deps.upload_policy || !tm->deps.upload_policy->tex_note_upload) {
        return 0;
    }
    uint32_t new_low = 0u;
    int act = tm->deps.upload_policy->tex_note_upload(tm->deps.rg, ht->phys_slot, &new_low);
    if (act != BS_ANVIL_TEX_ACT_MIGRATE_SHARED) return 0;

    uint32_t old_ps = ht->phys_slot, old_pg = ht->phys_gen;
    ht->usage_flags  = (ht->usage_flags & ~BS_ANVIL_TEX_USE_MASK) | (new_low & BS_ANVIL_TEX_USE_MASK);
    ht->policy_flags = (ht->policy_flags | BS_ANVIL_TEX_POL_HOT_SHARED) &
                       ~(BS_ANVIL_TEX_POL_LOSSLESS | BS_ANVIL_TEX_POL_LOSSY);
    if (full_overwrite) tm_recreate_phys_inplace(tm, canon_id, ht, BS_NIB_BUILTIN_RECREATE_COPIED);
    else                tm_promote_preserve_texels(tm, canon_id, ht, old_ps, old_pg);
    if (tm_slot_registered(tm, ht)) {
        (void)tm->deps.upload_policy->tex_note_upload(tm->deps.rg, ht->phys_slot, NULL);
    }
    tm_id_list_add(tm->mem, &tm->hot_shared_vtex, &tm->hot_shared_cnt, &tm->hot_shared_cap, canon_id);
    return 1;
}

static void tm_check_cold_demotes(p_vk_images_t *tm) {
    if (!tm || !tm->host_tex || tm->hot_shared_cnt == 0u ||
        !tm->deps.upload_policy || !tm->deps.upload_policy->tex_check_cold_demote) {
        return;
    }
    for (uint32_t i = tm->hot_shared_cnt; i > 0u; i--) {
        uint32_t vid = tm->hot_shared_vtex[i - 1u];
        if (vid == 0u || vid >= VK_MAX_HOST_TEX) {
            tm_id_list_remove(tm->hot_shared_vtex, &tm->hot_shared_cnt, vid);
            continue;
        }
        vk_host_tex_t *ht = &tm->host_tex[vid];
        if (!ht->valid || !tm_slot_registered(tm, ht) ||
            (ht->policy_flags & BS_ANVIL_TEX_POL_HOT_SHARED) == 0u) {
            tm_id_list_remove(tm->hot_shared_vtex, &tm->hot_shared_cnt, vid);
            continue;
        }
        uint32_t new_low = 0u;
        int act = tm->deps.upload_policy->tex_check_cold_demote(tm->deps.rg, ht->phys_slot, &new_low);
        if (act != BS_ANVIL_TEX_ACT_MIGRATE_PRIVATE) continue;
        tm_id_list_remove(tm->hot_shared_vtex, &tm->hot_shared_cnt, vid);
        uint32_t old_ps = ht->phys_slot, old_pg = ht->phys_gen;
        ht->usage_flags  = (ht->usage_flags & ~BS_ANVIL_TEX_USE_MASK) | (new_low & BS_ANVIL_TEX_USE_MASK);
        ht->policy_flags = (ht->policy_flags & ~BS_ANVIL_TEX_POL_HOT_SHARED) | BS_ANVIL_TEX_POL_LOSSLESS;
        tm_promote_preserve_texels(tm, vid, ht, old_ps, old_pg);
    }
}

void p_vk_images_note_pass_use(p_vk_images_t *tm, uint32_t vtex_id, int transient_only) {
    vk_host_tex_t *ht = tm_resolve_parent_mut(tm, vtex_id, NULL);
    if (ht && ht->valid && tm_slot_registered(tm, ht)) {
        tm->deps.tex_policy->tex_note_pass_use(tm->deps.rg, ht->phys_slot, transient_only);
    }
}

int p_vk_images_try_promote_memless(p_vk_images_t *tm, uint32_t vtex_id) {
    uint32_t canon_id = 0u;
    vk_host_tex_t *ht = tm_resolve_parent_mut(tm, vtex_id, &canon_id);
    if (!ht || !ht->valid || ht->is_memoryless || ht->is_view || ht->is_bufview || ht->is_swapchain ||
        ht->real_view_ref_cnt > 0u || ht->bindless_ref_cnt > 0u || !tm_slot_registered(tm, ht)) {
        return 0;
    }
    if (!tm->deps.tex_policy->tex_should_promote_memless(tm->deps.rg, ht->phys_slot)) return 0;
    ht->is_memoryless = 1u;
    ht->usage_flags   = (ht->usage_flags & ~(BS_ANVIL_TEX_USE_SHADER_READ | BS_ANVIL_TEX_USE_LOSSY)) | BS_ANVIL_TEX_USE_MEMORYLESS;
    ht->policy_flags &= ~(BS_ANVIL_TEX_POL_LOSSLESS | BS_ANVIL_TEX_POL_LOSSY | BS_ANVIL_TEX_POL_MEMLESS_CAND |
                          BS_ANVIL_TEX_POL_PROMOTE_MEMLESS);
    tm_recreate_phys_inplace(tm, canon_id, ht, 0u);
    return 1;
}

int p_vk_images_demote_memoryless(p_vk_images_t *tm, uint32_t vtex_id) {
    uint32_t canon_id = 0u;
    vk_host_tex_t *ht = tm_resolve_parent_mut(tm, vtex_id, &canon_id);
    if (!ht || !ht->valid) return 0;
    int cand = (ht->policy_flags & (BS_ANVIL_TEX_POL_MEMLESS_CAND | BS_ANVIL_TEX_POL_PROMOTE_MEMLESS)) != 0u;
    if (!ht->is_memoryless && !cand) return 0;
    ht->policy_flags = (ht->policy_flags | BS_ANVIL_TEX_POL_EXT_READ_SEEN) &
                       ~(BS_ANVIL_TEX_POL_MEMLESS_CAND | BS_ANVIL_TEX_POL_PROMOTE_MEMLESS);
    if (!tm_slot_registered(tm, ht)) {
        if (!ht->is_memoryless) return 0;
        ht->is_memoryless = 0u;
        ht->usage_flags   = (ht->usage_flags & ~32u) | 1u;
        return 1;
    }
    uint32_t new_low = 0u;
    int act = tm->deps.tex_policy->tex_note_external_read(tm->deps.rg, ht->phys_slot, &new_low);
    if (act == BS_ANVIL_TEX_ACT_NONE) {
        ht->is_memoryless = 0u;
        return 0;
    }
    ht->is_memoryless = 0u;
    ht->usage_flags   = (ht->usage_flags & ~BS_ANVIL_TEX_USE_MASK) | (new_low & BS_ANVIL_TEX_USE_MASK);
    if (act == BS_ANVIL_TEX_ACT_DEMOTE_LOSS) tm_emit_demote_loss(tm, canon_id, ht);
    tm_recreate_phys_inplace(tm, canon_id, ht, BS_NIB_BUILTIN_RECREATE_TRANSIENT);
    return 1;
}

uint32_t p_vk_images_alloc_id(p_vk_images_t *tm) {
    if (!tm || !tm->host_tex || !tm->tex_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(tm->tex_pool, NULL, NULL);
    if (id > 0u && id < VK_MAX_HOST_TEX) tm_reset_slot(tm, &tm->host_tex[id]);
    return id;
}

void p_vk_images_destroy_tex(p_vk_images_t *tm, uint32_t vtex_id, uint64_t retire_after_frame,
                            uint64_t host_frame_n, int recycle_id) {
    if (!tm || !tm->host_tex || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return;
    if (tm_is_swapchain_id(vtex_id)) return;
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    int had_slot = (ht->valid && !(vtex_id >= VK_INT_RT_OFFSCREEN && vtex_id < 4096u)) ? 1 : 0;
    if (!ht->valid) return;

    tm_retarget(tm, vtex_id, 0u, 1);
    if (ht->is_view && ht->parent_vtex > 0u && ht->parent_vtex < VK_MAX_HOST_TEX) {
        vk_host_tex_t *par = &tm->host_tex[ht->parent_vtex];
        if (par->view_ref_cnt > 0u) par->view_ref_cnt--;
        if (((!ht->is_alias && !ht->is_ycbcr_view) || ht->samp_src_slot != 0u) && par->real_view_ref_cnt > 0u) {
            par->real_view_ref_cnt--;
        }
    }
    if (ht->view_ref_cnt > 0u) {
        uint32_t hi = vk_id_pool_high_water(tm->tex_pool);
        if (hi > VK_MAX_HOST_TEX) hi = VK_MAX_HOST_TEX;
        for (uint32_t cid = 1u; cid < hi; cid++) {
            vk_host_tex_t *ch = &tm->host_tex[cid];
            if (ch->valid && ch->parent_vtex == vtex_id) {
                ch->parent_vtex = 0u;
                if (ch->bound_mem_id != 0u && ch->is_view) ch->is_view = 0u;
            }
        }
    }
    uint32_t ps = ht->phys_slot, pg = ht->phys_gen;
    uint32_t sh_s = ht->samp_shadow_slot,  sh_g = ht->samp_shadow_gen;
    uint32_t bk_s = ht->samp_backing_slot, bk_g = ht->samp_backing_gen;
    uint32_t sr_s = ht->samp_src_slot,     sr_g = ht->samp_src_gen;
    uint32_t cplanes[3] = { ht->plane_vtex[0], ht->plane_vtex[1], ht->plane_vtex[2] };
    uint8_t  pcnt       = ht->plane_count;
    int      was_view     = ht->is_view ? 1 : 0;
    int      was_deferred = ht->phys_deferred ? 1 : 0;
    if (ht->tiling == VK_WIRE_IMG_TILING_LINEAR) tm_id_list_remove(tm->linear_vtex, &tm->linear_cnt, vtex_id);
    if (ht->shadow_kind != VK_TEX_SHADOW_NONE) tm_id_list_remove(tm->ycbcr_views, &tm->ycbcr_cnt, vtex_id);
    if ((ht->policy_flags & BS_ANVIL_TEX_POL_HOT_SHARED) != 0u) tm_id_list_remove(tm->hot_shared_vtex, &tm->hot_shared_cnt, vtex_id);
    bs_mem_zero(tm->mem, ht, sizeof(*ht));
    ht->bindless_elem = 0xFFFFFFFFu;

    uint64_t rf = (retire_after_frame > host_frame_n) ? retire_after_frame : host_frame_n;
    if (p_vk_images_phys_valid(sh_s)) tm_retire_phys_slot(tm, 0u, sh_s, sh_g, rf);
    if (p_vk_images_phys_valid(bk_s)) tm_retire_phys_slot(tm, 0u, bk_s, bk_g, rf);
    if (p_vk_images_phys_valid(sr_s)) tm_retire_phys_slot(tm, 0u, sr_s, sr_g, rf);
    if (tm->deps.vol && tm->deps.vol_vt &&
        __builtin_expect(tm->deps.vol_vt->has_volumes(tm->deps.vol) && !was_view && p_vk_images_phys_valid(ps), 0)) {
        uint64_t old_stag = 0ull, ptag = ((uint64_t)ps << 32) | (uint64_t)pg;
        while (tm->deps.vol_vt->unregister_parent(tm->deps.vol, ptag, &old_stag, NULL)) {
            if (p_vk_images_phys_valid((uint32_t)(old_stag >> 32))) {
                tm_retire_phys_slot(tm, 0u, (uint32_t)(old_stag >> 32), (uint32_t)old_stag, rf);
            }
        }
    }
    if (p_vk_images_phys_valid(ps)) {
        if (was_deferred) tm_release_unused_phys(tm, ps);
        else              tm_retire_phys_slot(tm, vtex_id, ps, pg, rf);
    }
    for (uint32_t k = 1u; k < (uint32_t)pcnt && k < 3u; k++) {
        if (cplanes[k] > 0u && cplanes[k] < VK_MAX_HOST_TEX) {
            p_vk_images_destroy_tex(tm, cplanes[k], retire_after_frame, host_frame_n, 1);
        }
    }
    if (recycle_id && had_slot) {
        vk_id_pool_free(tm->tex_pool, vtex_id);
    }
}

static void tm_apply_img_usage_plan(const p_vk_images_t *tm, uint32_t vid,
                                    vk_host_tex_t *ht, const vk_create_img_pkt_t *p) {
    vk_img_usage_plan_t plan;
    p_vk_image_layout_plan_usage(tm->deps.frame, tm->deps.tex_policy, p, ht->pixel_format,
                                 ht->sample_count, ht->mip_levels, tm->deps.tbdr_opt,
                                 tm_is_swapchain_id(vid), tm->deps.allow_lossy, &plan);
    ht->width = plan.width; ht->height = plan.height; ht->depth = plan.depth;
    ht->array_layers = plan.array_layers; ht->usage_flags = plan.usage_flags;
    ht->deferred_uf = plan.deferred_uf; ht->policy_flags = plan.policy_flags;
    ht->is_rt = plan.is_rt; ht->is_cube = plan.is_cube; ht->is_3d = plan.is_3d;
    ht->is_tier2_bc = plan.is_tier2_bc; ht->explicit_transient = plan.explicit_transient;
    ht->is_memoryless = plan.is_memoryless;
}

int p_vk_images_create_image(p_vk_images_t *tm, const vk_create_img_pkt_t *p, uint64_t host_frame_n) {
    if (!tm || !p || !tm->host_tex || p->slot == 0u || p->slot >= VK_MAX_HOST_TEX) return BS_FORGE_OK;
    if (host_frame_n > tm->last_frame_n) tm->last_frame_n = host_frame_n;
    uint32_t vid = p->slot;
    uint32_t sc  = (p->reserved & 0xFFu) ? (p->reserved & 0xFFu) : 1u;
    vk_host_tex_t *ht = &tm->host_tex[vid];
    if (ht->valid) p_vk_images_destroy_tex(tm, vid, host_frame_n + 1ull, host_frame_n, 0);
    (void)vk_id_pool_claim(tm->tex_pool, vid);
    tm_reset_slot(tm, ht);
    ht->width         = p->width ? p->width : 1u;
    ht->height        = p->height ? p->height : 1u;
    ht->vk_format     = p->pixel_format;
    uint32_t base_pf  = p->pixel_format ? vk_map_vk_fmt_to_mtl(p->pixel_format) : BS_CORE_FMT_RGBA8_UNORM;
    ht->pixel_format  = vk_mtl_extended_usage_backing_fmt(tm->deps.frame, p->pixel_format, base_pf, p->vk_usage, p->vk_flags);
    ht->mip_levels    = p->mip_levels ? p->mip_levels : 1u;
    ht->sample_count  = sc;
    ht->image_type    = (uint8_t)(p->image_type & 0xFFu);
    ht->tiling        = (uint8_t)(p->tiling & 0xFFu);
    ht->vk_usage      = p->vk_usage;
    ht->vk_flags      = p->vk_flags;
    ht->content_epoch = 1u;

    vk_ycbcr_fmt_info_t yi;
    int is_ycbcr = vk_mtl_ycbcr_fmt_info(p->pixel_format, &yi);
    if (is_ycbcr) {
        ht->plane_count   = yi.plane_count;
        ht->plane_vtex[0] = vid;
        ht->is_packed_422 = (yi.plane_count == 1u) ? 1u : 0u;
    }

    tm_apply_img_usage_plan(tm, vid, ht, p);
    vk_ans_mem_req_pkt_t mreq;
    p_vk_images_query_mem_req(tm, 0, vid, 0u, NULL, &mreq);
    if (!ht->is_memoryless && mreq.size > (4ull << 30)) {
        bs_mem_zero(tm->mem, ht, sizeof(*ht));
        ht->bindless_elem = 0xFFFFFFFFu;
        vk_id_pool_free(tm->tex_pool, vid);
        return BS_FORGE_ERR_NOMEM;
    }
    if (!ht->is_tier2_bc) {
        uint32_t pg = 0u, ps = tm_alloc_phys(tm, 1, vid, host_frame_n, &pg);
        if (ps > 0u) {
            ht->phys_slot = ps; ht->phys_gen = pg;
            if (tm->deps.res_svc && !ht->is_memoryless && mreq.size >= (1ull << 20)) ht->phys_deferred = 1u;
            else tm_emit_create(tm, ht, 0u);
        }
    }
    if (ht->tiling == VK_WIRE_IMG_TILING_LINEAR) {
        tm_id_list_add(tm->mem, &tm->linear_vtex, &tm->linear_cnt, &tm->linear_cap, vid);
    }
    if (is_ycbcr && yi.plane_count >= 2u) {
        for (uint32_t k = 1u; k < (uint32_t)yi.plane_count && k < 3u; k++) {
            uint32_t pvid = vk_id_pool_alloc(tm->tex_pool, NULL, NULL);
            if (pvid == 0u || pvid >= VK_MAX_HOST_TEX) continue;
            uint32_t pw = 1u, ph = 1u;
            p_vk_image_layout_ycbcr_plane_dims(p->pixel_format, k, ht->width, ht->height, &pw, &ph, NULL);
            vk_create_img_pkt_t pp = *p;
            pp.slot = pvid; pp.width = pw; pp.height = ph;
            pp.pixel_format = (uint32_t)yi.plane_vk_fmt[k];
            (void)p_vk_images_create_image(tm, &pp, host_frame_n);
            tm->host_tex[pvid].is_plane    = 1u;
            tm->host_tex[pvid].parent_vtex = vid;
            ht->plane_vtex[k]              = pvid;
        }
    }
    return BS_FORGE_OK;
}

static bs_tex_id tm_create_vol_shadow_phys(p_vk_images_t *tm, const bs_cast_vol_desc_t *vd,
                                           uint32_t sh_slot, uint32_t sh_gen) {
    bs_cast_vol_stats_t vst;
    if (!tm->deps.vol_vt || !tm->deps.frame || !tm->deps.frame->cast_get_contract_v1) return (bs_tex_id){ 0ull };
    tm->deps.vol_vt->get_stats(tm->deps.vol, &vst);
    bs_anvil_cast_tex_desc_t cd;
    if (!tm->deps.res_svc || vst.active_volumes >= BS_CAST_VOL_MAX_VOLUMES ||
        !tm->deps.vol_vt->build_shadow_tex_desc(tm->deps.frame->cast_get_contract_v1(), vd, &cd)) {
        return (bs_tex_id){ 0ull };
    }
    uint32_t uf = cd.usage_flags & 0xFFu;
    uint32_t dim = cd.is_3d ? (cd.depth ? cd.depth : 1u) : cd.array_layers;
    if (dim > 2048u) dim = 2048u;
    if (cd.is_3d) uf |= (3u << 8) | ((dim & 0xFFFFu) << 16);
    else if (cd.array_layers > 1u) uf |= (1u << 8) | ((dim & 0xFFFFu) << 16);
    bs_core_texture_desc_t stp = {
        sh_slot, sh_gen, cd.width, cd.height, cd.pixel_format, cd.mip_levels ? cd.mip_levels : 1u, 1u, uf
    };
    return tm_res_create_tex(tm, &stp, tm->last_frame_n + 2ull);
}

static int tm_create_vol_shadow_view(p_vk_images_t *tm, vk_host_tex_t *par, uint32_t par_vid,
                                     uint32_t vid, vk_create_img_view_pkt_t *vp, uint32_t raw_vt,
                                     uint32_t want_fmt, uint32_t mtl_swiz, uint32_t par_lays, uint64_t host_frame_n) {
    if (!tm->deps.vol || !tm->deps.vol_vt) return 0;
    if (par->is_memoryless) p_vk_images_demote_memoryless(tm, par_vid);
    p_vk_images_ensure_phys(tm, par_vid, host_frame_n);
    uint64_t ptag = ((uint64_t)par->phys_slot << 32) | (uint64_t)par->phys_gen;
    uint32_t reg_bm = vp->base_mip, reg_mc = vp->mip_count ? vp->mip_count : 1u;
    bs_cast_vol_entry_t *ve = tm->deps.vol_vt->find_by_parent_mip
                                  ? tm->deps.vol_vt->find_by_parent_mip(tm->deps.vol, ptag, reg_bm, reg_mc)
                                  : tm->deps.vol_vt->find_by_parent(tm->deps.vol, ptag);
    if (!ve) {
        uint32_t sh_gen = 0u, sh_slot = tm_alloc_phys(tm, 1, 0u, host_frame_n, &sh_gen);
        if (sh_slot != 0u) {
            bs_cast_vol_desc_t vd = { par->pixel_format, par->width, par->height,
                                      par->depth ? (uint32_t)par->depth : 1u, par_lays, reg_mc, par->is_3d ? 1u : 0u, reg_bm };
            bs_tex_id sh_tid  = tm_create_vol_shadow_phys(tm, &vd, sh_slot, sh_gen);
            bs_tex_id par_tid = p_vk_images_resolve_id(tm, par->phys_slot, par->phys_gen);
            int reused = 0;
            uint64_t stag = ((uint64_t)sh_slot << 32) | (uint64_t)sh_gen;
            ve = tm->deps.vol_vt->register_vol(tm->deps.vol, &vd, ptag, par_tid, stag, sh_tid, &reused);
            if (ve && !reused) { if (par->uploaded) tm->deps.vol_vt->mark_parent_written(tm->deps.vol, ptag, reg_bm, reg_mc); }
            else if (BS_TEX_ID_IS_VALID(sh_tid)) tm_retire_phys_slot(tm, 0u, sh_slot, sh_gen, host_frame_n + 2ull);
            else tm_release_unused_phys(tm, sh_slot);
        }
    }
    bs_cast_vol_shadow_info_t vinfo;
    if (!ve || !tm->deps.vol_vt->get_shadow_info(ve, &vinfo)) return 0;
    uint32_t vsh_slot = (uint32_t)(vinfo.shadow_tag >> 32), vsh_gen = (uint32_t)vinfo.shadow_tag;
    par->view_ref_cnt++;
    par->real_view_ref_cnt++;
    uint32_t pg = 0u, ps = tm_alloc_phys(tm, 1, vid, host_frame_n, &pg);
    if (ps == 0u) {
        if (par->view_ref_cnt > 0u) par->view_ref_cnt--;
        if (par->real_view_ref_cnt > 0u) par->real_view_ref_cnt--;
        return 1;
    }
    uint32_t want_tt = p_vk_image_layout_resolve_view_type(1u, vinfo.is_3d, 0, vinfo.shadow_width, vinfo.shadow_height,
                                                           vinfo.array_layers, raw_vt, vp->layer_count, NULL, NULL);
    vk_host_tex_t *ht = &tm->host_tex[vid];
    tm_reset_slot(tm, ht);
    ht->is_view = 1u; ht->parent_vtex = par_vid;
    ht->phys_slot = ps; ht->phys_gen = pg; ht->pixel_format = want_fmt;
    ht->mip_levels = vinfo.mip_levels ? vinfo.mip_levels : 1u;
    ht->view_base_mip = 0u; ht->view_base_layer = (uint16_t)vp->base_layer;
    ht->view_swizzle = mtl_swiz; ht->view_tex_type = (uint8_t)want_tt;
    ht->vol_shadow_slot = vsh_slot; ht->vol_shadow_gen = vsh_gen;
    ht->width = vinfo.shadow_width; ht->height = vinfo.shadow_height;
    ht->depth = (uint16_t)(vinfo.depth ? vinfo.depth : 1u); ht->is_3d = vinfo.is_3d;
    ht->array_layers = (uint16_t)(vp->layer_count ? vp->layer_count : vinfo.array_layers);
    vp->slot = ps; vp->gen = pg; vp->src_slot = vsh_slot; vp->src_gen = vsh_gen;
    vp->base_mip = 0u; vp->mip_count = ht->mip_levels;
    vp->pixel_format = want_fmt; vp->tex_type = want_tt; vp->swizzle = mtl_swiz; vp->reserved = 0u;
    (void)tm_res_create_tex_view(tm, vp, host_frame_n + 2ull);
    return 1;
}

static int tm_create_swapchain_view(p_vk_images_t *tm, uint32_t vid, const vk_create_img_view_pkt_t *vp) {
    vk_host_tex_t *ht = &tm->host_tex[vid];
    tm_reset_slot(tm, ht);
    ht->is_view      = 1u; ht->is_swapchain = 1u;
    ht->width        = tm->swap_width ? tm->swap_width : 800u;
    ht->height       = tm->swap_height ? tm->swap_height : 600u;
    ht->vk_format    = vp->pixel_format;
    ht->pixel_format = vp->pixel_format ? vk_map_vk_fmt_to_mtl(vp->pixel_format) : p_vk_images_swapchain_mtl_fmt(tm);
    return BS_FORGE_OK;
}

/* Returns 1 if view was completely handled (shadow volume or zero-cost alias), 0 to emit real MTL view. */
static int tm_prepare_parent_for_view(p_vk_images_t *tm, uint32_t vid, uint32_t par_vid,
                                      vk_create_img_view_pkt_t *vp, uint32_t raw_vt, uint32_t raw_aspect,
                                      int has_swizzle, uint32_t mtl_swiz, uint64_t host_frame_n,
                                      uint32_t *io_want_fmt, uint32_t *out_want_tt) {
    vk_host_tex_t *par = &tm->host_tex[par_vid];
    uint32_t par_fmt   = par->pixel_format;
    uint32_t par_mips = par->mip_levels ? par->mip_levels : 1u;
    tm_clamp_range(vp->base_mip, vp->mip_count, par_mips, &vp->base_mip, &vp->mip_count);
    uint32_t par_lays = par->array_layers ? (uint32_t)par->array_layers : 1u;
    if (par->is_3d && (raw_vt == 1u || raw_vt == 5u)) {
        uint32_t md = par->depth >> vp->base_mip;
        par_lays = md ? md : 1u;
    }
    tm_clamp_range(vp->base_layer, vp->layer_count, par_lays, &vp->base_layer, &vp->layer_count);
    if (raw_aspect == 4u && par_fmt == 260u) *io_want_fmt = 261u;
    if (*io_want_fmt != 0u && tm->deps.vol_vt && tm->deps.frame && tm->deps.frame->cast_get_contract_v1 &&
        tm->deps.vol_vt->is_block_texel_alias(tm->deps.frame->cast_get_contract_v1(), par_fmt, *io_want_fmt)) {
        if (tm_create_vol_shadow_view(tm, par, par_vid, vid, vp, raw_vt, *io_want_fmt, mtl_swiz,
                                      par_lays, host_frame_n)) {
            return 1;
        }
    }
    if (*io_want_fmt != 0u &&
        (!vk_mtl_fmts_view_compatible(tm->deps.frame,par_fmt, *io_want_fmt) ||
         (*io_want_fmt != par_fmt && !vk_mtl_fmt_supports_pfv(par_fmt)))) {
        *io_want_fmt = par_fmt;
    }
    uint32_t want_tt = p_vk_image_layout_resolve_view_type(par->sample_count, par->is_3d, par->is_cube,
                                                           par->width, par->height, par_lays, raw_vt,
                                                           vp->layer_count, &vp->base_mip, &vp->mip_count);
    *out_want_tt = want_tt;

    int full_range = (vp->base_mip == 0u && vp->mip_count == par_mips &&
                      vp->base_layer == 0u && vp->layer_count == par_lays &&
                      !has_swizzle && want_tt == 0u && !(vp->min_lod > 0.0f));
    int fmt_diff   = (*io_want_fmt != 0u && *io_want_fmt != par_fmt);
    if (full_range && fmt_diff && par->view_ref_cnt == 0u && !par->is_rt && !par->uploaded &&
        !(par->vk_flags & VK_WIRE_IMG_CREATE_EXTENDED_USAGE) &&
        ((par->usage_flags & 4u) == 0u) && ((par->deferred_uf & 4u) == 0u) &&
        vk_mtl_fmts_srgb_pair(tm->deps.frame,par_fmt, *io_want_fmt)) {
        par->pixel_format = *io_want_fmt;
        if (p_vk_images_phys_valid(par->phys_slot) && !par->phys_deferred) {
            par->phys_gen = p_vk_kit_image_next_gen(tm->phys, par->phys_slot);
            tm_emit_create(tm, par, 0u);
            if (par->bindless_ref_cnt > 0u) tm_retarget(tm, par_vid, par->phys_slot, 0);
            tm->tex_rebind_epoch++;
        }
        fmt_diff = 0;
    }
    if (full_range && !fmt_diff) {
        vk_host_tex_t *ht = &tm->host_tex[vid];
        bs_mem_zero(tm->mem, ht, sizeof(*ht));
        ht->valid = 1u; ht->is_view = 1u; ht->is_alias = 1u;
        ht->parent_vtex = par_vid; ht->bindless_elem = 0xFFFFFFFFu;
        ht->width = par->width; ht->height = par->height; ht->depth = par->depth;
        ht->is_3d = par->is_3d; ht->pixel_format = par->pixel_format;
        ht->mip_levels = par_mips; ht->sample_count = par->sample_count; ht->array_layers = (uint16_t)par_lays;
        par->view_ref_cnt++;
        return 1;
    }
    if (par->is_memoryless) p_vk_images_demote_memoryless(tm, par_vid);
    if (*io_want_fmt == 261u) {
        if (!(par->usage_flags & 16u)) par->deferred_uf |= 16u;
        p_vk_images_promote_usage(tm, par_vid, 16u);
    } else if (fmt_diff) {
        p_vk_images_promote_usage(tm, par_vid, 16u);
    }
    p_vk_images_ensure_phys(tm, par_vid, host_frame_n);
    par->view_ref_cnt++;
    par->real_view_ref_cnt++;
    return 0;
}

static int tm_create_ycbcr_view(p_vk_images_t *tm, uint32_t vid, uint32_t par_vid,
                                const vk_create_img_view_pkt_t *vp, uint64_t host_frame_n) {
    if (par_vid == 0u || par_vid >= VK_MAX_HOST_TEX || !tm->host_tex[par_vid].valid) return BS_FORGE_OK;
    vk_host_tex_t *par = &tm->host_tex[par_vid];
    if (par->is_memoryless) p_vk_images_demote_memoryless(tm, par_vid);
    p_vk_images_ensure_phys(tm, par_vid, host_frame_n);
    uint32_t bm = 0u, mc = 1u, bl = 0u, lc = 1u;
    tm_clamp_range(vp->base_mip, vp->mip_count, par->mip_levels, &bm, &mc);
    tm_clamp_range(vp->base_layer, vp->layer_count, par->array_layers, &bl, &lc);
    uint32_t vw = par->width  >> bm; if (vw == 0u) vw = 1u;
    uint32_t vh = par->height >> bm; if (vh == 0u) vh = 1u;
    int dst_arr = (vp->tex_type == 5u) ? 1 : 0; /* VK_IMAGE_VIEW_TYPE_2D_ARRAY */
    uint32_t pg = 0u, ps = tm_alloc_phys(tm, 1, vid, host_frame_n, &pg);
    if (ps == 0u) return BS_FORGE_OK;
    vk_host_tex_t *ht = &tm->host_tex[vid];
    tm_reset_slot(tm, ht);
    ht->is_view = 1u; ht->is_ycbcr_view = 1u; ht->shadow_kind = VK_TEX_SHADOW_YCBCR; ht->parent_vtex = par_vid;
    ht->phys_slot = ps; ht->phys_gen = pg; ht->width = vw; ht->height = vh;
    uint8_t ub[3] = { 0u, 0u, 0u };
    vk_mtl_unorm_channel_bits(par->vk_format, ub);
    ht->pixel_format = (ub[0] > 10u || ub[1] > 10u || ub[2] > 10u) ? 125u : 115u; /* RGBA32F / RGBA16F */
    ht->vk_format = vp->pixel_format ? vp->pixel_format : par->vk_format;
    ht->mip_levels = mc ? mc : 1u; ht->array_layers = (uint16_t)(lc ? lc : 1u);
    ht->view_base_mip = (uint16_t)bm; ht->view_base_layer = (uint16_t)bl;
    ht->view_swizzle = vp->swizzle; ht->view_tex_type = dst_arr ? 1u : 0u;
    ht->ycbcr = vp->ycbcr;
    ht->usage_flags = 1u | 4u | (dst_arr ? ((1u << 8) | ((ht->array_layers & 0xFFFFu) << 16)) : 0u);
    tm_emit_create(tm, ht, 0u);
    par->view_ref_cnt++;
    tm_id_list_add(tm->mem, &tm->ycbcr_views, &tm->ycbcr_cnt, &tm->ycbcr_cap, vid);
    return BS_FORGE_OK;
}

static void tm_attach_border_shadow(p_vk_images_t *tm, uint32_t vid, uint32_t par_vid,
                                    const vk_create_img_view_pkt_t *vp, uint32_t raw_vt,
                                    uint32_t eff_fmt, uint32_t raw_mtl_swiz, uint32_t mtl_swiz,
                                    uint64_t host_frame_n) {
    if ((tm->core_hw_features & BS_CORE_HW_FEAT_ALPHA0_BORDER_ERRATA) == 0u) return;
    if (!vk_mtl_fmt_has_alpha0_border_errata(eff_fmt)) return;
    if (par_vid == 0u || par_vid >= VK_MAX_HOST_TEX || !tm->deps.res_svc) return;
    vk_host_tex_t *par = &tm->host_tex[par_vid], *ht = &tm->host_tex[vid];
    if (!par->valid || !ht->valid || par->is_swapchain || par->is_bufview || par->sample_count > 1u) return;
    if ((par->vk_usage & VK_WIRE_IMG_USAGE_SAMPLED) == 0u) return;

    vk_border_shadow_plan_t pl;
    p_vk_image_layout_plan_border_shadow(par->width, par->height, par->depth, par->array_layers,
                                         par->pixel_format, par->usage_flags, par->is_3d, par->is_cube,
                                         vp->base_mip, vp->mip_count, vp->layer_count, raw_vt, eff_fmt,
                                         raw_mtl_swiz, mtl_swiz, &pl);
    uint32_t src_s = 0u, src_g = 0u;
    if (pl.need_src_view) {
        if (par->is_memoryless) (void)p_vk_images_demote_memoryless(tm, par_vid);
        p_vk_images_ensure_usage(tm, par_vid, 1u | ((par->pixel_format != eff_fmt) ? 16u : 0u));
        p_vk_images_ensure_phys(tm, par_vid, host_frame_n);
        src_s = tm_alloc_phys(tm, 1, 0u, host_frame_n, &src_g);
        if (src_s == 0u) return;
        vk_create_img_view_pkt_t sv;
        bs_mem_zero(tm->mem, &sv, sizeof(sv));
        sv.slot = src_s; sv.gen = src_g; sv.src_slot = par->phys_slot; sv.src_gen = par->phys_gen;
        sv.pixel_format = eff_fmt; sv.tex_type = par->is_cube ? 2u : 0u;
        sv.base_mip = vp->base_mip; sv.mip_count = pl.mc;
        sv.base_layer = vp->base_layer; sv.layer_count = (pl.src_dim == 2u) ? 1u : pl.lc;
        if (!BS_TEX_ID_IS_VALID(tm_res_create_tex_view(tm, &sv, host_frame_n + 2ull))) {
            tm_release_unused_phys(tm, src_s); return;
        }
    }
    uint32_t bk_g = 0u, sh_g = 0u;
    uint32_t bk_s = tm_alloc_phys(tm, 1, 0u, host_frame_n, &bk_g);
    uint32_t sh_s = bk_s ? tm_alloc_phys(tm, 1, 0u, host_frame_n, &sh_g) : 0u;
    if (!bk_s || !sh_s) {
        if (sh_s) tm_release_unused_phys(tm, sh_s);
        if (bk_s) tm_release_unused_phys(tm, bk_s);
        if (src_s) tm_retire_phys_slot(tm, 0u, src_s, src_g, host_frame_n + 2ull);
        return;
    }
    bs_core_texture_desc_t bd = { bk_s, bk_g, pl.vw, pl.vh, pl.bk_fmt, pl.mc, 1u, pl.bk_uf };
    bs_tex_id btid = tm_res_create_tex(tm, &bd, host_frame_n + 2ull);
    vk_create_img_view_pkt_t tv;
    bs_mem_zero(tm->mem, &tv, sizeof(tv));
    tv.slot = sh_s; tv.gen = sh_g; tv.src_slot = bk_s; tv.src_gen = bk_g;
    tv.pixel_format = pl.sh_fmt; tv.tex_type = pl.shadow_tt;
    tv.mip_count = pl.mc; tv.layer_count = (pl.src_dim == 2u) ? 1u : pl.lc;
    tv.swizzle = pl.sh_swiz; tv.min_lod = vp->min_lod;
    bs_tex_id stid = BS_TEX_ID_IS_VALID(btid) ? tm_res_create_tex_view(tm, &tv, host_frame_n + 2ull) : (bs_tex_id){ 0ull };
    if (!BS_TEX_ID_IS_VALID(stid)) {
        tm_release_unused_phys(tm, sh_s);
        if (BS_TEX_ID_IS_VALID(btid)) tm_retire_phys_slot(tm, 0u, bk_s, bk_g, host_frame_n + 2ull);
        else                          tm_release_unused_phys(tm, bk_s);
        if (src_s) tm_retire_phys_slot(tm, 0u, src_s, src_g, host_frame_n + 2ull);
        return;
    }
    if (ht->is_alias && src_s != 0u) par->real_view_ref_cnt++;
    ht->samp_backing_slot = bk_s; ht->samp_backing_gen = bk_g;
    ht->samp_shadow_slot  = sh_s; ht->samp_shadow_gen  = sh_g;
    ht->samp_src_slot     = src_s; ht->samp_src_gen    = src_g;
    ht->shadow_kind       = pl.is_b5 ? VK_TEX_SHADOW_BORDER_BGR5A1 : VK_TEX_SHADOW_BORDER_RGBA8;
    ht->shadow_dim        = (uint8_t)pl.src_dim;
    ht->ycbcr_synced_epoch = 0u;
    tm_id_list_add(tm->mem, &tm->ycbcr_views, &tm->ycbcr_cnt, &tm->ycbcr_cap, vid);
}

int p_vk_images_create_image_view(p_vk_images_t *tm, const vk_create_img_view_pkt_t *in_vp, uint64_t host_frame_n) {
    if (!tm || !in_vp || !tm->host_tex) return BS_FORGE_OK;
    if (host_frame_n > tm->last_frame_n) tm->last_frame_n = host_frame_n;
    vk_create_img_view_pkt_t vp = *in_vp;
    uint32_t vid = vp.slot, par_vid = vp.src_slot;
    if (vid == 0u || vid >= VK_MAX_HOST_TEX) return BS_FORGE_OK;
    if (tm->host_tex[vid].valid) p_vk_images_destroy_tex(tm, vid, host_frame_n + 1ull, host_frame_n, 0);
    (void)vk_id_pool_claim(tm->tex_pool, vid);
    if (tm_is_swapchain_id(par_vid)) return tm_create_swapchain_view(tm, vid, &vp);
    if (vp.ycbcr.enabled) return tm_create_ycbcr_view(tm, vid, par_vid, &vp, host_frame_n);
    if (vk_mtl_ycbcr_plane_idx(vp.reserved) >= 0) {
        par_vid = p_vk_images_resolve_plane(tm, par_vid, vp.reserved);
        vp.src_slot = par_vid;
    }

    uint32_t raw_vt = vp.tex_type, want_tt = 0u;
    const vk_host_tex_t *p0 = (par_vid > 0u && par_vid < VK_MAX_HOST_TEX && tm->host_tex[par_vid].valid)
                                  ? &tm->host_tex[par_vid] : NULL;
    vk_view_swiz_plan_t swp;
    p_vk_image_layout_decode_view_swizzle(vp.swizzle, vp.pixel_format, p0 != NULL,
                                          p0 ? p0->vk_format : 0u, p0 ? p0->pixel_format : 0u,
                                          p0 ? p0->vk_usage : 0u, p0 ? p0->usage_flags : 0u, &swp);
    uint32_t want_fmt = swp.want_fmt, raw_mtl_swiz = swp.raw_mtl_swiz, mtl_swiz = swp.mtl_swiz;
    int alias_swiz = swp.alias_swiz;

    int par_ref_taken = 0;
    if (par_vid > 0u && par_vid < VK_MAX_HOST_TEX && tm->host_tex[par_vid].valid) {
        if (tm_prepare_parent_for_view(tm, vid, par_vid, &vp, vp.tex_type, vp.reserved,
                                       alias_swiz, mtl_swiz, host_frame_n, &want_fmt, &want_tt)) {
            if (tm->host_tex[vid].is_alias) {
                uint32_t ef = want_fmt ? want_fmt : tm->host_tex[par_vid].pixel_format;
                tm_attach_border_shadow(tm, vid, par_vid, &vp, raw_vt, ef, raw_mtl_swiz, mtl_swiz, host_frame_n);
            }
            return BS_FORGE_OK;
        }
        par_ref_taken = 1;
    }

    vp.pixel_format = want_fmt; vp.tex_type = want_tt; vp.swizzle = mtl_swiz; vp.reserved = 0u;
    uint32_t par_rg_gen = vp.src_gen;
    uint32_t par_rg     = p_vk_images_rg_slot(tm, par_vid, par_rg_gen, host_frame_n, &par_rg_gen);
    p_vk_images_resolve(tm, par_vid, vp.src_gen, host_frame_n, &vp.src_slot, &vp.src_gen);
    uint32_t pg = 0u;
    uint32_t ps = tm_alloc_phys(tm, 1, vid, host_frame_n, &pg);
    if (ps == 0u) {
        if (par_ref_taken && tm->host_tex[par_vid].valid) {
            if (tm->host_tex[par_vid].view_ref_cnt > 0u) tm->host_tex[par_vid].view_ref_cnt--;
            if (tm->host_tex[par_vid].real_view_ref_cnt > 0u) tm->host_tex[par_vid].real_view_ref_cnt--;
        }
        return BS_FORGE_OK;
    }

    vk_host_tex_t *ht = &tm->host_tex[vid];
    bs_mem_zero(tm->mem, ht, sizeof(*ht));
    ht->valid = 1u; ht->is_view = 1u; ht->parent_vtex = par_vid; ht->bindless_elem = 0xFFFFFFFFu;
    ht->phys_slot = ps; ht->phys_gen = pg; ht->pixel_format = vp.pixel_format;
    ht->mip_levels = vp.mip_count ? vp.mip_count : 1u;
    ht->view_base_mip = (uint16_t)vp.base_mip; ht->view_base_layer = (uint16_t)vp.base_layer;
    ht->view_swizzle = vp.swizzle; ht->view_min_lod = vp.min_lod; ht->view_tex_type = (uint8_t)vp.tex_type;
    if (par_vid > 0u && par_vid < VK_MAX_HOST_TEX && tm->host_tex[par_vid].valid) {
        const vk_host_tex_t *par2 = &tm->host_tex[par_vid];
        uint32_t mw = par2->width  >> vp.base_mip; if (mw == 0u) mw = 1u;
        uint32_t mh = par2->height >> vp.base_mip; if (mh == 0u) mh = 1u;
        uint32_t md = par2->is_3d ? (par2->depth >> vp.base_mip) : par2->depth; if (md == 0u) md = 1u;
        ht->width = mw; ht->height = mh; ht->depth = (uint16_t)md; ht->is_3d = par2->is_3d;
        ht->array_layers = (uint16_t)(vp.layer_count ? vp.layer_count : par2->array_layers);
        ht->sample_count = par2->sample_count;
    } else {
        ht->depth = 1u; ht->sample_count = 1u;
    }
    vp.slot = ps; vp.gen = pg;
    bs_tex_id vtid = tm_res_create_tex_view(tm, &vp, host_frame_n + 2ull);
    if (BS_TEX_ID_IS_VALID(vtid) && tm->deps.rg && p_vk_images_slot_is_rg_managed(par_rg) && p_vk_images_slot_is_rg_managed(ps)) {
        tm->deps.frame->register_tex_view(tm->deps.rg, ps, pg, vtid, par_rg, vp.pixel_format, vp.mip_count);
    }
    if (par_vid > 0u && par_vid < VK_MAX_HOST_TEX && tm->host_tex[par_vid].valid) {
        uint32_t ef = want_fmt ? want_fmt : tm->host_tex[par_vid].pixel_format;
        tm_attach_border_shadow(tm, vid, par_vid, &vp, raw_vt, ef, raw_mtl_swiz, mtl_swiz, host_frame_n);
    }
    return BS_FORGE_OK;
}

int p_vk_images_create_bufview(p_vk_images_t *tm, const vk_create_bufview_pkt_t *in_bp,
                              bs_buf_id buf_id, uint32_t buf_base_off, uint64_t host_frame_n) {
    if (!tm || !in_bp || !tm->host_tex) return BS_FORGE_OK;
    vk_create_bufview_pkt_t bp = *in_bp;
    uint32_t vid = bp.tex_slot;
    if (vid == 0u || vid >= VK_MAX_HOST_TEX) return BS_FORGE_OK;
    if (tm->host_tex[vid].valid) {
        p_vk_images_destroy_tex(tm, vid, host_frame_n + 1ull, host_frame_n, 0);
    }
    (void)vk_id_pool_claim(tm->tex_pool, vid);
    uint32_t pg = 0u;
    uint32_t ps = tm_alloc_phys(tm, 1, vid, host_frame_n, &pg);
    if (ps == 0u) return BS_FORGE_OK;

    bp.byte_offset += buf_base_off;
    uint32_t mf = bp.pixel_format ? vk_map_vk_fmt_to_mtl(bp.pixel_format) : BS_CORE_FMT_RGBA8_UNORM;
    if (mf == 0u && (tm->core_caps_flags & BS_CORE_CAP_RGB_TEXBUF) != 0u) mf = vk_map_vk_rgb_texbuf_fmt_to_mtl(bp.pixel_format);
    bp.pixel_format = mf;
    uint32_t bpp = vk_mtl_fmt_bpp(tm->deps.frame, bp.pixel_format);
    if (bp.texel_count == 0u && bp.reserved > 0u) {
        bp.texel_count = bpp ? (bp.reserved / bpp) : bp.reserved;
        if (bp.texel_count == 0u) bp.texel_count = 1u;
        bp.reserved = 0u;
    }
    uint32_t aligned_off = bp.byte_offset, texel_shift = 0u;
    vk_mtl_align_bufview_offset(bp.byte_offset, bpp ? bpp : 4u, 16u, &aligned_off, &texel_shift);
    vk_host_tex_t *ht = &tm->host_tex[vid];
    tm_reset_slot(tm, ht);
    ht->is_bufview = 1u; ht->phys_slot = ps; ht->phys_gen = pg;
    ht->width = bp.texel_count ? bp.texel_count : 1u; ht->height = 1u;
    ht->pixel_format = bp.pixel_format; ht->bufview_texel_shift = (uint16_t)texel_shift;
    if (tm->deps.res_svc && tm->deps.res_svc->vt && tm->deps.res_svc->vt->create_buf_tex) {
        bs_core_buf_tex_desc_t bt = {
            ps, pg, (uint32_t)(buf_id.raw & 0xFFFFFFFFull), (uint32_t)(buf_id.raw >> 32),
            aligned_off, ht->width + texel_shift, bp.pixel_format, 0u
        };
        bs_tex_id tid = tm->deps.res_svc->vt->create_buf_tex(tm->deps.res_svc->res, buf_id, &bt);
        if (BS_TEX_ID_IS_VALID(tid)) p_vk_kit_image_set_id(tm->phys, ps, pg, tid, host_frame_n + 2ull);
    }
    return BS_FORGE_OK;
}
uint32_t p_vk_images_bufview_texel_shift(const p_vk_images_t *tm, uint32_t vid) {
    return (tm && tm->host_tex && vid > 0u && vid < VK_MAX_HOST_TEX && tm->host_tex[vid].valid && tm->host_tex[vid].is_bufview)
               ? (uint32_t)tm->host_tex[vid].bufview_texel_shift : 0u;
}

static int tm_copy_to_linear_slab_impl(p_vk_images_t *tm, uint32_t vtex_id,
                                       const vk_linear_buf_copy_desc_t *d,
                                       const uint8_t *src_cpu, uint32_t src_cpu_len);

void p_vk_images_upload_image(p_vk_images_t *tm, const vk_upload_img_pkt_t *up, uint64_t host_frame_n) {
    if (!tm || !up || !tm->deps.rg) return;
    if (host_frame_n > tm->last_frame_n) tm->last_frame_n = host_frame_n;
    uint32_t tgt_vid = p_vk_images_resolve_plane(tm, up->slot, up->aspect_mask);
    (void)p_vk_images_demote_memoryless(tm, tgt_vid);
    vk_host_tex_t *ht = (tgt_vid > 0u && tgt_vid < VK_MAX_HOST_TEX && tm->host_tex && tm->host_tex[tgt_vid].valid)
                        ? &tm->host_tex[tgt_vid] : NULL;
    if (ht) p_vk_images_mark_written(tm, tgt_vid);
    vk_tex_copy_stride_t cs;
    uint32_t dx = 0u, dy = 0u;
    p_vk_image_layout_calc_upload_stride(tm->deps.frame, ht ? ht->pixel_format : BS_CORE_FMT_RGBA8_UNORM,
                                         (ht && ht->width) ? ht->width : 1u, (ht && ht->height) ? ht->height : 1u,
                                         (ht && ht->array_layers) ? (uint32_t)ht->array_layers : 1u,
                                         (ht && ht->is_3d) ? 1 : 0, (ht && ht->is_packed_422) ? 1 : 0,
                                         up, &cs, &dx, &dy);
    uint32_t w = cs.w, h_px = cs.h, bpr = cs.bytes_per_row, layer_stride = cs.layer_stride;
    uint32_t r_aspect = cs.r_aspect, base_slice = cs.base_slice, slice_cnt = cs.slice_count;
    uint32_t dst_xy = ((dy & 0xFFFFu) << 16) | (dx & 0xFFFFu);

    uint32_t d_slot = 0u, d_gen = 0u;
    p_vk_images_resolve(tm, tgt_vid, up->gen, host_frame_n, &d_slot, &d_gen);
    int full_ow = (ht && dx == 0u && dy == 0u && w == ht->width && h_px == ht->height &&
                   ht->mip_levels <= 1u && ht->array_layers <= 1u && !ht->is_3d) ? 1 : 0;
    if (p_vk_images_note_upload(tm, tgt_vid, full_ow)) {
        p_vk_images_resolve(tm, tgt_vid, up->gen, host_frame_n, &d_slot, &d_gen);
    }
    struct bs_core_cmd_enc *enc = tm_enc(tm);
    if (enc && w > 0u && h_px > 0u && up->data_ref.length > 0u) {
        for (uint32_t lay = 0u; lay < slice_cnt; lay++) {
            bs_core_blit_copy_t bl = {
                .copy_kind = 2u, .src_slot = 0xFFFFFFFFu, .dst_slot = d_slot, .dst_gen = d_gen,
                .src_offset = up->data_ref.offset + lay * layer_stride, .dst_offset = dst_xy,
                .width = w, .height = h_px, .bytes_per_row = bpr, .byte_size = r_aspect,
                .reserved = (up->mip_level & 0xFFFFu) | (((base_slice + lay) & 0xFFFFu) << 16),
            };
            (void)vk_mtl_emit_blit(tm->deps.frame, tm->deps.rg, p_vk_images_resolve_id_cb, tm, enc, &bl, (bs_buf_id){ 0ull }, (bs_buf_id){ 0ull });
        }
        if (ht && ht->tiling == VK_WIRE_IMG_TILING_LINEAR && ht->bound_mem_id != 0u && tm->deps.mm) {
            const uint8_t *uma = (const uint8_t *)p_vk_kit_buffer_uma_ptr(tm->deps.mm, up->data_ref.offset, up->data_ref.length);
            vk_linear_buf_copy_desc_t ld = {
                .aspect_mask = up->aspect_mask, .mip = up->mip_level, .dx = dx, .dy = dy, .w = w, .h = h_px,
                .src_bpr = bpr, .src_layer_stride = layer_stride, .base_slice = base_slice, .slice_cnt = slice_cnt,
            };
            if (uma) (void)tm_copy_to_linear_slab_impl(tm, tgt_vid, &ld, uma, up->data_ref.length);
        }
    }
}

void p_vk_images_register_sparse_tex(p_vk_images_t *tm, uint32_t slot, uint32_t gen, bs_tex_id tid,
                                    uint32_t width, uint32_t height, uint32_t mtl_fmt, uint32_t usage_flags) {
    if (!tm || !tm->host_tex || slot == 0u || slot >= VK_MAX_HOST_TEX) return;
    (void)vk_id_pool_claim(tm->tex_pool, slot);
    vk_host_tex_t *ht = &tm->host_tex[slot];
    tm_reset_slot(tm, ht);
    ht->phys_slot = slot; ht->phys_gen = gen; ht->width = width; ht->height = height;
    ht->pixel_format = mtl_fmt; ht->usage_flags = usage_flags;
    p_vk_kit_image_set_id(tm->phys, slot, gen, tid, tm->last_frame_n + 2ull);
    if (tm->deps.rg && slot < BS_ANVIL_MAX_SLOTS) {
        bs_anvil_tex_usage_plan_t pol = { .active_usage = usage_flags & BS_ANVIL_TEX_USE_MASK, .deferred_usage = 0u, .policy_flags = 0u };
        if (tm->deps.tex_policy && tm->deps.tex_policy->register_tex_ex) {
            tm->deps.tex_policy->register_tex_ex(tm->deps.rg, slot, gen, tid, width, height, mtl_fmt, 1u, 1u, 0u, &pol);
        } else {
            tm->deps.frame->register_tex(tm->deps.rg, slot, gen, tid, width, height, mtl_fmt, 1u, 1u, 0u);
        }
    }
}

uint32_t p_vk_images_resolve_plane(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t aspect_mask) {
    if (!tm || !tm->host_tex || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return vtex_id;
    const vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (!ht->valid || ht->plane_count < 2u) return vtex_id;
    int pidx = vk_mtl_ycbcr_plane_idx(aspect_mask);
    if (pidx > 0 && (uint32_t)pidx < (uint32_t)ht->plane_count && ht->plane_vtex[pidx] != 0u) {
        return ht->plane_vtex[pidx];
    }
    return vtex_id;
}

static int tm_bind_alias_pair(p_vk_images_t *tm, uint32_t alias_vid, uint32_t owner_vid) {
    vk_host_tex_t *ht = &tm->host_tex[alias_vid], *o = &tm->host_tex[owner_vid];
    if (o->pixel_format != ht->pixel_format && !vk_mtl_fmt_supports_pfv(o->pixel_format)) return 0;
    if (o->is_memoryless) (void)p_vk_images_demote_memoryless(tm, owner_vid);
    uint32_t need_uf = (ht->usage_flags & (1u | 2u | 4u | 16u)) | ((o->pixel_format != ht->pixel_format) ? 16u : 0u);
    if (need_uf) p_vk_images_ensure_usage(tm, owner_vid, need_uf);
    if (o->phys_deferred) p_vk_images_ensure_phys(tm, owner_vid, tm->last_frame_n);
    o = &tm->host_tex[owner_vid];
    if (!p_vk_images_phys_valid(o->phys_slot) || !p_vk_images_phys_valid(ht->phys_slot)) return 0;
    ht->phys_gen = p_vk_kit_image_next_gen(tm->phys, ht->phys_slot);
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(tm->mem, &vp, sizeof(vp));
    vp.slot = ht->phys_slot; vp.gen = ht->phys_gen; vp.src_slot = o->phys_slot; vp.src_gen = o->phys_gen;
    vp.pixel_format = ht->pixel_format;
    vp.mip_count = ht->mip_levels ? ht->mip_levels : 1u;
    vp.layer_count = ht->array_layers ? (uint32_t)ht->array_layers : 1u;
    bs_tex_id vtid = tm_res_create_tex_view(tm, &vp, tm->last_frame_n + 2ull);
    if (!BS_TEX_ID_IS_VALID(vtid)) return 0;
    if (tm->deps.rg && p_vk_images_slot_is_rg_managed(o->phys_slot) && p_vk_images_slot_is_rg_managed(ht->phys_slot)) {
        tm->deps.frame->register_tex_view(tm->deps.rg, ht->phys_slot, ht->phys_gen, vtid, o->phys_slot, ht->pixel_format, vp.mip_count);
    }
    if (ht->bindless_ref_cnt > 0u) tm_retarget(tm, alias_vid, ht->phys_slot, 0);
    ht->phys_deferred = 0u; ht->is_memoryless = 0u; ht->is_view = 1u; ht->parent_vtex = owner_vid;
    ht->usage_flags = (ht->usage_flags & ~32u) | (o->usage_flags & (1u | 2u | 4u | 16u));
    ht->deferred_uf &= ~ht->usage_flags;
    o->view_ref_cnt++; o->real_view_ref_cnt++;
    tm->tex_rebind_epoch++;
    return 1;
}

static int tm_try_bind_mem_alias(p_vk_images_t *tm, uint32_t tgt, uint32_t mem_id, uint64_t mem_off) {
    if (mem_id == 0u || tgt == 0u || tgt >= VK_MAX_HOST_TEX) return 0;
    vk_host_tex_t *ht = &tm->host_tex[tgt];
    if (!ht->valid || ht->is_swapchain || ht->is_view || ht->is_bufview || ht->is_tier2_bc || !p_vk_images_phys_valid(ht->phys_slot)) return 0;
    uint32_t hi = vk_id_pool_high_water(tm->tex_pool);
    if (hi > VK_MAX_HOST_TEX) hi = VK_MAX_HOST_TEX;
    for (uint32_t oid = 1u; oid < hi; oid++) {
        if (oid == tgt) continue;
        vk_host_tex_t *o = &tm->host_tex[oid];
        if (!o->valid || o->is_swapchain || o->is_view || o->is_bufview || o->is_tier2_bc || !p_vk_images_phys_valid(o->phys_slot)) continue;
        if (o->bound_mem_id != mem_id || o->bound_mem_off != mem_off) continue;
        if (o->width != ht->width || o->height != ht->height || o->depth != ht->depth ||
            o->mip_levels != ht->mip_levels || o->array_layers != ht->array_layers ||
            o->sample_count != ht->sample_count || o->is_3d != ht->is_3d ||
            o->is_cube != ht->is_cube || o->is_packed_422 != ht->is_packed_422) continue;
        if (!vk_mtl_fmts_view_compatible(tm->deps.frame, o->pixel_format, ht->pixel_format)) continue;
        if ((ht->is_plane || ht->plane_count >= 2u) && !o->is_plane && o->plane_count < 2u) {
            if (ht->phys_deferred) p_vk_images_ensure_phys(tm, tgt, tm->last_frame_n);
            (void)tm_bind_alias_pair(tm, oid, tgt);
            return 1;
        }
        if (!ht->is_plane && ht->plane_count < 2u) return tm_bind_alias_pair(tm, tgt, oid);
        return 0;
    }
    return 0;
}

int p_vk_images_bind_mem(p_vk_images_t *tm, uint32_t vtex_id, uint32_t mem_id, uint64_t mem_off,
                        uint32_t plane_aspect) {
    if (!tm || !tm->host_tex || !tm->deps.mm || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return 0;
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (!ht->valid) return 0;
    (void)p_vk_kit_buffer_slab_bind_image(tm->deps.mm, mem_id, vtex_id);
    if (plane_aspect != 0u) {
        uint32_t tgt = p_vk_images_resolve_plane(tm, vtex_id, plane_aspect);
        vk_host_tex_t *pt = &tm->host_tex[tgt];
        pt->bound_mem_id = mem_id; pt->bound_mem_off = mem_off;
        pt->vk_flags    |= VK_WIRE_IMG_CREATE_DISJOINT;
        if (!tm_try_bind_mem_alias(tm, tgt, mem_id, mem_off) && !pt->is_tier2_bc) {
            p_vk_images_ensure_phys(tm, tgt, tm->last_frame_n);
            if (tm->deps.res_svc && p_vk_images_phys_valid(pt->phys_slot) &&
                !BS_TEX_ID_IS_VALID(p_vk_images_resolve_id(tm, pt->phys_slot, pt->phys_gen))) return 0;
        }
        if (pt->tiling == VK_WIRE_IMG_TILING_LINEAR) p_vk_images_sync_linear_img(tm, tgt, 0, tm->last_frame_n);
        return 1;
    }
    ht->bound_mem_id = mem_id; ht->bound_mem_off = mem_off;
    if (!tm_try_bind_mem_alias(tm, vtex_id, mem_id, mem_off) && !ht->is_tier2_bc) {
        p_vk_images_ensure_phys(tm, vtex_id, tm->last_frame_n);
        if (tm->deps.res_svc && p_vk_images_phys_valid(ht->phys_slot) &&
            !BS_TEX_ID_IS_VALID(p_vk_images_resolve_id(tm, ht->phys_slot, ht->phys_gen))) return 0;
    }
    for (uint32_t k = 1u; k < (uint32_t)ht->plane_count && k < 3u; k++) {
        uint32_t pvid = ht->plane_vtex[k];
        if (pvid == 0u || pvid >= VK_MAX_HOST_TEX || !tm->host_tex[pvid].valid) continue;
        vk_ans_subres_layout_pkt_t lans;
        tm_calc_subres(tm, ht, VK_WIRE_ASPECT_PLANE_0 << k, 0u, 0u, &lans);
        tm->host_tex[pvid].bound_mem_id  = mem_id;
        tm->host_tex[pvid].bound_mem_off = mem_off + lans.offset;
        tm->host_tex[pvid].vk_flags     &= ~VK_WIRE_IMG_CREATE_DISJOINT;
        if (!tm->host_tex[pvid].is_tier2_bc) p_vk_images_ensure_phys(tm, pvid, tm->last_frame_n);
        tm_try_bind_mem_alias(tm, pvid, mem_id, tm->host_tex[pvid].bound_mem_off);
    }
    if (ht->tiling == VK_WIRE_IMG_TILING_LINEAR) {
        p_vk_images_sync_linear_img(tm, vtex_id, 0, tm->last_frame_n);
        for (uint32_t k = 1u; k < (uint32_t)ht->plane_count && k < 3u; k++) {
            if (ht->plane_vtex[k] != 0u) p_vk_images_sync_linear_img(tm, ht->plane_vtex[k], 0, tm->last_frame_n);
        }
    }
    return 1;
}

static void tm_sync_linear_subres(p_vk_images_t *tm, struct bs_core_cmd_enc *enc,
                                  const vk_host_tex_t *ht, const vk_mem_slab_info_t *sl,
                                  int is_readback, uint32_t mip, uint32_t lay, uint32_t is_3d,
                                  uint32_t aspect_mask, uint32_t r_aspect) {
    vk_ans_subres_layout_pkt_t lans;
    tm_calc_subres(tm, ht, aspect_mask, mip, lay, &lans);
    if (lans.size == 0ull || lans.row_pitch == 0ull || lans.depth_pitch == 0ull) return;
    uint32_t mw = (ht->width  ? ht->width  : 1u) >> mip; if (mw == 0u) mw = 1u;
    uint32_t mh = (ht->height ? ht->height : 1u) >> mip; if (mh == 0u) mh = 1u;
    if (ht->is_packed_422) { mw = (mw + 1u) >> 1; if (mw == 0u) mw = 1u; }
    uint32_t md = is_3d ? ((ht->depth ? (uint32_t)ht->depth : 1u) >> mip) : 1u; if (md == 0u) md = 1u;
    uint32_t cs = (uint32_t)(sl->buf_id.raw & 0xFFFFFFFFull), cg = (uint32_t)(sl->buf_id.raw >> 32);
    uint32_t ps = ht->phys_slot, pg = ht->phys_gen;
    if (tm->deps.rg && tm->deps.frame && p_vk_images_slot_is_rg_managed(ps)) tm->deps.frame->resolve_tex(tm->deps.rg, ps, pg, &ps, &pg, NULL);
    for (uint32_t z = 0u; z < md; z++) {
        uint64_t off = ht->bound_mem_off + lans.offset + (uint64_t)z * lans.depth_pitch;
        if (off + lans.depth_pitch > sl->byte_size || off > 0xFFFFFFFFull) continue;
        bs_core_blit_copy_t bl;
        bs_mem_zero(tm->mem, &bl, sizeof(bl));
        if (is_readback) { bl.copy_kind = 1u; bl.src_slot = ps; bl.src_gen = pg; bl.dst_slot = cs; bl.dst_gen = cg; bl.dst_offset = (uint32_t)off; }
        else             { bl.copy_kind = 2u; bl.src_slot = cs; bl.src_gen = cg; bl.dst_slot = ps; bl.dst_gen = pg; bl.src_offset = (uint32_t)off; }
        bl.width = mw; bl.height = mh; bl.bytes_per_row = (uint32_t)lans.row_pitch; bl.byte_size = r_aspect;
        bl.reserved = (mip & 0xFFFFu) | (((is_3d ? z : lay) & 0xFFFFu) << 16);
        (void)vk_mtl_emit_blit(tm->deps.frame, tm->deps.rg, p_vk_images_resolve_id_cb, tm, enc, &bl,
                               is_readback ? (bs_buf_id){ 0ull } : sl->buf_id, is_readback ? sl->buf_id : (bs_buf_id){ 0ull });
    }
}

void p_vk_images_sync_linear_img(p_vk_images_t *tm, uint32_t vtex_id, int is_readback, uint64_t host_frame_n) {
    if (!tm || !tm->host_tex || !tm->deps.mm || !tm->deps.rg || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return;
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (ht->valid && ht->is_view && ht->parent_vtex > 0u && ht->parent_vtex < VK_MAX_HOST_TEX) {
        vtex_id = ht->parent_vtex;
        ht = &tm->host_tex[vtex_id];
    }
    if (!ht->valid || ht->is_swapchain || ht->tiling != VK_WIRE_IMG_TILING_LINEAR || ht->bound_mem_id == 0u) return;
    vk_mem_slab_info_t sl;
    if (!p_vk_kit_buffer_slab_get_info(tm->deps.mm, ht->bound_mem_id, &sl) || !sl.is_shared || !BS_BUF_ID_IS_VALID(sl.buf_id)) return;
    p_vk_images_demote_memoryless(tm, vtex_id);
    p_vk_images_ensure_phys(tm, vtex_id, host_frame_n);
    if (ht->phys_slot == 0u) return;
    if (!is_readback) ht->uploaded = 1u;
    struct bs_core_cmd_enc *enc = tm_enc(tm);
    if (!enc) return;

    if (is_readback) {
        tm->deps.frame->emit_stage_barrier(tm->deps.rg, enc,
                                    BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_BLIT_BIT);
    }
    uint32_t mips   = ht->mip_levels ? ht->mip_levels : 1u;
    uint32_t is_3d  = ht->is_3d ? 1u : 0u;
    uint32_t layers = is_3d ? 1u : (ht->array_layers ? (uint32_t)ht->array_layers : 1u);
    uint32_t aspect = (ht->plane_count >= 2u) ? VK_WIRE_ASPECT_PLANE_0
                    : (ht->pixel_format == 253u) ? 4u
                    : (vk_mtl_fmt_is_depth_stencil(ht->pixel_format) ? 2u : 1u);
    uint32_t rasp   = (aspect == 4u) ? 2u : ((aspect == 2u) ? 1u : 0u);
    for (uint32_t m = 0u; m < mips && m < 32u; m++) {
        for (uint32_t l = 0u; l < layers; l++) {
            tm_sync_linear_subres(tm, enc, ht, &sl, is_readback, m, l, is_3d, aspect, rasp);
        }
    }
    if (!is_readback) {
        p_vk_images_mark_written(tm, vtex_id);
        tm->deps.frame->emit_stage_barrier(tm->deps.rg, enc, BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_BLIT_BIT | BS_CORE_STAGE_FRAGMENT_BIT | BS_CORE_STAGE_DISPATCH_BIT);
    }
}

void p_vk_images_sync_linear_mem(p_vk_images_t *tm, uint32_t mem_id, uint64_t host_frame_n) {
    if (!tm || !tm->host_tex || mem_id == 0u || tm->linear_cnt == 0u) return;
    for (uint32_t i = 0u; i < tm->linear_cnt; i++) {
        uint32_t vid = tm->linear_vtex[i];
        if (vid > 0u && vid < VK_MAX_HOST_TEX && tm->host_tex[vid].valid &&
            tm->host_tex[vid].bound_mem_id == mem_id) {
            p_vk_images_sync_linear_img(tm, vid, 0, host_frame_n);
        }
    }
}

static int tm_copy_to_linear_slab_impl(p_vk_images_t *tm, uint32_t vtex_id,
                                       const vk_linear_buf_copy_desc_t *d,
                                       const uint8_t *src_cpu, uint32_t src_cpu_len) {
    if (!tm || !tm->host_tex || !tm->deps.mm || !tm->deps.rg || !d ||
        vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX || (!src_cpu && !BS_BUF_ID_IS_VALID(d->src_buf))) return 0;
    vtex_id = p_vk_images_resolve_plane(tm, vtex_id, d->aspect_mask);
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (ht->valid && ht->is_view && ht->parent_vtex > 0u && ht->parent_vtex < VK_MAX_HOST_TEX) ht = &tm->host_tex[ht->parent_vtex];
    if (!ht->valid || ht->is_swapchain || ht->tiling != VK_WIRE_IMG_TILING_LINEAR || ht->bound_mem_id == 0u) return 0;
    vk_mem_slab_info_t sl;
    if (!p_vk_kit_buffer_slab_get_info(tm->deps.mm, ht->bound_mem_id, &sl) || !sl.is_shared || !BS_BUF_ID_IS_VALID(sl.buf_id)) return 0;
    uint64_t slab_bytes = sl.byte_size;
    uint8_t *dst_cpu = src_cpu ? (uint8_t *)p_vk_kit_buffer_slab_cpu_map(tm->deps.mm, ht->bound_mem_id, &slab_bytes) : NULL;
    struct bs_core_cmd_enc *enc = src_cpu ? NULL : tm_enc(tm);
    if (src_cpu ? !dst_cpu : !enc) return 0;
    vk_linear_region_bytes_t lr;
    p_vk_image_layout_calc_linear_region(tm->deps.frame, ht->pixel_format, d->aspect_mask,
                                         d->dx, d->dy, d->w, d->h, &lr);
    uint32_t row_bytes = lr.row_bytes, rows = lr.rows, dx_bytes = lr.dx_bytes, dy_rows = lr.dy_rows;
    if (row_bytes == 0u || rows == 0u) return 1;
    uint32_t is_3d = ht->is_3d ? 1u : 0u, eff_asp = ht->is_plane ? 1u : (d->aspect_mask ? d->aspect_mask : 1u);
    uint32_t dcs = (uint32_t)(sl.buf_id.raw & 0xFFFFFFFFull), dcg = (uint32_t)(sl.buf_id.raw >> 32);
    for (uint32_t s = 0u; s < d->slice_cnt; s++) {
        vk_ans_subres_layout_pkt_t lans;
        tm_calc_subres(tm, ht, eff_asp, d->mip, is_3d ? 0u : (d->base_slice + s), &lans);
        uint64_t dst_sl_off = ht->bound_mem_off + lans.offset + (uint64_t)(is_3d ? (d->base_slice + s) : 0u) * lans.depth_pitch;
        uint64_t src_sl_off = d->src_base_off + (uint64_t)s * (uint64_t)d->src_layer_stride;
        uint32_t n_ops = (dx_bytes == 0u && dy_rows == 0u && row_bytes == d->src_bpr && (uint64_t)row_bytes == lans.row_pitch) ? 1u : rows;
        uint32_t op_sz = (n_ops == 1u) ? (row_bytes * rows) : row_bytes;
        for (uint32_t r = 0u; r < n_ops; r++) {
            uint64_t doff = dst_sl_off + (uint64_t)(dy_rows + r) * lans.row_pitch + (uint64_t)dx_bytes;
            uint64_t soff = src_sl_off + (uint64_t)r * (uint64_t)d->src_bpr;
            if (doff + op_sz > slab_bytes || doff > 0xFFFFFFFFull || soff > 0xFFFFFFFFull) continue;
            if (src_cpu) {
                if (soff + op_sz <= (uint64_t)src_cpu_len) bs_mem_copy(tm->mem, dst_cpu + doff, op_sz, src_cpu + soff, op_sz);
            } else {
                bs_core_blit_copy_t bl;
                bs_mem_zero(tm->mem, &bl, sizeof(bl));
                bl.copy_kind = 0u; bl.src_slot = d->src_slot; bl.src_gen = d->src_gen; bl.src_offset = (uint32_t)soff;
                bl.dst_slot = dcs; bl.dst_gen = dcg; bl.dst_offset = (uint32_t)doff; bl.byte_size = op_sz;
                (void)vk_mtl_emit_blit(tm->deps.frame, tm->deps.rg, p_vk_images_resolve_id_cb, tm, enc, &bl, d->src_buf, sl.buf_id);
            }
        }
    }
    return 1;
}

int p_vk_images_copy_buf_to_linear_slab(p_vk_images_t *tm, uint32_t vtex_id, const vk_linear_buf_copy_desc_t *d) {
    return tm_copy_to_linear_slab_impl(tm, vtex_id, d, NULL, 0u);
}

void p_vk_images_mark_written(p_vk_images_t *tm, uint32_t vtex_id) {
    if (!tm || !tm->host_tex || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return;
    vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (!ht->valid) return;
    ht->uploaded = 1u;
    uint32_t root = p_vk_images_root_image(tm, vtex_id);
    if (root > 0u && root < VK_MAX_HOST_TEX && tm->host_tex[root].valid) {
        tm->host_tex[root].uploaded = 1u;
        if (++tm->host_tex[root].content_epoch == 0u) tm->host_tex[root].content_epoch = 1u;
    }
}

void p_vk_images_mark_uploaded(p_vk_images_t *tm, uint32_t vtex_id) {
    p_vk_images_mark_written(tm, vtex_id);
}

void p_vk_images_bump_all_ycbcr_epochs(p_vk_images_t *tm) {
    if (!tm || !tm->host_tex || tm->ycbcr_cnt == 0u) return;
    for (uint32_t i = 0u; i < tm->ycbcr_cnt; i++) {
        uint32_t vid = tm->ycbcr_views[i];
        if (vid == 0u || vid >= VK_MAX_HOST_TEX || !tm->host_tex[vid].valid) continue;
        uint32_t par = tm->host_tex[vid].parent_vtex;
        if (par > 0u && par < VK_MAX_HOST_TEX && tm->host_tex[par].valid) {
            if (++tm->host_tex[par].content_epoch == 0u) tm->host_tex[par].content_epoch = 1u;
        }
    }
}

int p_vk_images_has_ycbcr_views(const p_vk_images_t *tm) {
    return (tm && tm->ycbcr_cnt > 0u) ? 1 : 0;
}

uint32_t p_vk_images_collect_dirty_ycbcr(p_vk_images_t *tm, uint64_t host_frame_n,
                                        vk_ycbcr_sync_item_t *out_items, uint32_t cap) {
    if (!tm || !tm->host_tex || !out_items || cap == 0u || tm->ycbcr_cnt == 0u) return 0u;
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < tm->ycbcr_cnt && n < cap; i++) {
        uint32_t vid = tm->ycbcr_views[i];
        if (vid == 0u || vid >= VK_MAX_HOST_TEX) continue;
        vk_host_tex_t *vh = &tm->host_tex[vid];
        if (!vh->valid || vh->shadow_kind == VK_TEX_SHADOW_NONE ||
            vh->parent_vtex == 0u || vh->parent_vtex >= VK_MAX_HOST_TEX) continue;
        vk_host_tex_t *ph = &tm->host_tex[vh->parent_vtex];
        if (!ph->valid || vh->ycbcr_synced_epoch == ph->content_epoch) continue;
        vk_ycbcr_sync_item_t *it = &out_items[n];
        bs_mem_zero(tm->mem, it, sizeof(*it));
        it->view_vtex    = vid;
        it->parent_vtex  = vh->parent_vtex;
        it->parent_epoch = ph->content_epoch;
        it->shadow_kind  = vh->shadow_kind;
        it->dst_w        = vh->width ? vh->width : 1u;
        it->dst_h        = vh->height ? vh->height : 1u;
        it->dst_mips     = vh->mip_levels ? vh->mip_levels : 1u;
        if (vh->shadow_kind >= VK_TEX_SHADOW_BORDER_RGBA8) {
            if (ph->is_memoryless) (void)p_vk_images_demote_memoryless(tm, vh->parent_vtex);
            it->dst_phys_slot = vh->samp_backing_slot;
            it->dst_phys_gen  = vh->samp_backing_gen;
            if (vh->samp_src_slot != 0u) {
                it->src_phys_slot[0] = vh->samp_src_slot;
                it->src_phys_gen[0]  = vh->samp_src_gen;
            } else {
                p_vk_images_resolve_rg(tm, tm->deps.rg, vh->parent_vtex, 1u, host_frame_n,
                                       &it->src_phys_slot[0], &it->src_phys_gen[0]);
                it->src_base_mip   = vh->view_base_mip;
                it->src_base_layer = vh->view_base_layer;
            }
            if (it->dst_phys_slot == 0u || it->src_phys_slot[0] == 0u) continue;
            it->src_dim    = vh->shadow_dim;
            it->dst_d      = (vh->shadow_dim == 2u && vh->depth) ? (uint32_t)vh->depth : 1u;
            it->dst_layers = (vh->shadow_dim == 1u && vh->array_layers) ? (uint32_t)vh->array_layers : 1u;
            n++;
            continue;
        }
        p_vk_images_resolve_rg(tm, tm->deps.rg, vid, 1u, host_frame_n, &it->dst_phys_slot, &it->dst_phys_gen);
        vk_ycbcr_fmt_info_t yi;
        int is_y = vk_mtl_ycbcr_fmt_info(ph->vk_format, &yi);
        uint32_t pc = is_y ? (uint32_t)yi.plane_count : 1u;
        it->plane_count  = (uint8_t)pc;
        it->layout_kind  = is_y ? yi.layout_kind : 0u;
        it->chroma_div_x = is_y ? yi.chroma_div_x : 1u;
        it->chroma_div_y = is_y ? yi.chroma_div_y : 1u;
        for (uint32_t k = 0u; k < 3u; k++) {
            uint32_t sv = (k < pc && ph->plane_vtex[k] != 0u) ? ph->plane_vtex[k] : vh->parent_vtex;
            p_vk_images_resolve_rg(tm, tm->deps.rg, sv, 1u, host_frame_n, &it->src_phys_slot[k], &it->src_phys_gen[k]);
        }
        if (it->dst_phys_slot == 0u || it->src_phys_slot[0] == 0u) continue;
        it->dst_layers     = vh->array_layers ? (uint32_t)vh->array_layers : 1u;
        it->src_base_mip   = vh->view_base_mip;
        it->src_base_layer = vh->view_base_layer;
        it->parent_vk_fmt  = ph->vk_format;
        it->view_swizzle   = vh->view_swizzle;
        it->src_is_array   = (p_vk_images_tex_kind(tm, (pc > 0u && ph->plane_vtex[0] != 0u) ? ph->plane_vtex[0] : vh->parent_vtex, 0u) == BS_CORE_TK_2D_ARRAY) ? 1u : 0u;
        it->dst_is_array   = vh->view_tex_type ? 1u : 0u;
        it->cfg            = vh->ycbcr;
        n++;
    }
    return n;
}

void p_vk_images_mark_ycbcr_synced(p_vk_images_t *tm, uint32_t view_vtex, uint32_t epoch) {
    if (!tm || !tm->host_tex || view_vtex == 0u || view_vtex >= VK_MAX_HOST_TEX) return;
    if (tm->host_tex[view_vtex].valid && tm->host_tex[view_vtex].shadow_kind != VK_TEX_SHADOW_NONE) {
        tm->host_tex[view_vtex].ycbcr_synced_epoch = epoch;
    }
}

void p_vk_images_query_mem_req(const p_vk_images_t *tm, int is_buf, uint32_t vtex_id, uint32_t plane_aspect,
                              const vk_ask_mem_req_in_t *in_opt, vk_ans_mem_req_pkt_t *mans) {
    if (!mans) return;
    if (!is_buf && tm && tm->host_tex && vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX && tm->host_tex[vtex_id].valid) {
        vk_img_geom_t g = tm_host_geom(&tm->host_tex[vtex_id]);
        p_vk_image_layout_calc_geom_mem_req(tm->deps.frame, &g, plane_aspect, mans);
        return;
    }
    p_vk_image_layout_calc_mem_req(tm->deps.frame, is_buf, in_opt, mans);
}

void p_vk_images_query_subres_layout(const p_vk_images_t *tm, uint32_t vtex_id,
                                    const vk_ask_subres_layout_in_t *in_raw,
                                    vk_ans_subres_layout_pkt_t *lans) {
    if (!lans) return;
    if (tm && tm->host_tex && vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX && tm->host_tex[vtex_id].valid) {
        vk_img_geom_t g = tm_host_geom(&tm->host_tex[vtex_id]);
        p_vk_image_layout_calc_geom_subres(tm->deps.frame, &g, in_raw, 0u, 0u, 0u, lans);
        return;
    }
    p_vk_image_layout_calc_subres(tm->deps.frame, in_raw, lans);
}

int p_vk_images_get_info(const p_vk_images_t *tm, uint32_t vtex_id, vk_tex_info_t *out) {
    if (!tm || !tm->host_tex || !out || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return 0;
    const vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (!ht->valid) return 0;
    *out = (vk_tex_info_t){
        .phys_slot = ht->phys_slot, .phys_gen = ht->phys_gen, .width = ht->width, .height = ht->height,
        .pixel_format = ht->pixel_format, .mip_levels = ht->mip_levels, .sample_count = ht->sample_count,
        .parent_vtex = ht->parent_vtex, .vk_format = ht->vk_format, .vk_usage = ht->vk_usage,
        .vk_flags = ht->vk_flags, .vol_shadow_slot = ht->vol_shadow_slot, .vol_shadow_gen = ht->vol_shadow_gen,
        .real_view_ref_cnt = ht->real_view_ref_cnt, .view_ref_cnt = ht->view_ref_cnt, .array_layers = ht->array_layers, .depth = ht->depth,
        .view_base_mip = ht->view_base_mip, .view_base_layer = ht->view_base_layer, .view_swizzle = ht->view_swizzle, .view_min_lod = ht->view_min_lod,
        .view_tex_type = ht->view_tex_type, .image_type = ht->image_type, .tiling = ht->tiling,
        .is_tier2_bc = ht->is_tier2_bc, .is_memoryless = ht->is_memoryless,
        .explicit_transient = ht->explicit_transient, .is_view = ht->is_view, .is_bufview = ht->is_bufview,
        .is_alias = ht->is_alias, .is_rt = ht->is_rt, .is_cube = ht->is_cube, .is_3d = ht->is_3d,
        .uploaded = ht->uploaded, .is_swapchain = ht->is_swapchain, .plane_count = ht->plane_count,
        .is_packed_422 = ht->is_packed_422, .is_ycbcr_view = ht->is_ycbcr_view,
    };
    return 1;
}

void p_vk_images_for_each_live(const p_vk_images_t *tm, vk_tex_visit_fn fn, void *user_ctx) {
    if (!tm || !tm->host_tex || !fn) return;
    for (uint32_t vid = 1u; vid < VK_MAX_HOST_TEX; vid++) {
        if (!tm->host_tex[vid].valid) continue;
        vk_tex_info_t info;
        if (p_vk_images_get_info(tm, vid, &info)) {
            if (fn(vid, &info, user_ctx) != 0) break;
        }
    }
}

uint32_t p_vk_images_canonical(const p_vk_images_t *tm, uint32_t vid) {
    if (tm && tm->host_tex && vid > 0u && vid < VK_MAX_HOST_TEX && tm->host_tex[vid].valid &&
        tm->host_tex[vid].is_alias && tm->host_tex[vid].parent_vtex > 0u &&
        tm->host_tex[vid].parent_vtex < VK_MAX_HOST_TEX && tm->host_tex[tm->host_tex[vid].parent_vtex].valid) {
        return tm->host_tex[vid].parent_vtex;
    }
    return vid;
}

uint32_t p_vk_images_root_image(const p_vk_images_t *tm, uint32_t vid) {
    for (uint32_t hop = 0u; hop < 4u; hop++) {
        if (!tm || !tm->host_tex || vid == 0u || vid >= VK_MAX_HOST_TEX || !tm->host_tex[vid].valid) break;
        uint32_t pv = tm->host_tex[vid].parent_vtex;
        if (pv == 0u || pv >= VK_MAX_HOST_TEX || !tm->host_tex[pv].valid) break;
        vid = pv;
    }
    return vid;
}

uint8_t p_vk_images_tex_kind(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t vgen) {
    (void)vgen;
    if (!tm || vtex_id == 0u) return BS_CORE_TK_NONE;
    if (p_vk_images_is_swapchain(tm, vtex_id)) return BS_CORE_TK_2D;
    uint32_t ps = 0u, pg = 1u;
    if (!p_vk_images_peek_phys_atomic(tm, vtex_id, &ps, &pg)) return BS_CORE_TK_NONE;
    if (tm->deps.rg && tm->deps.frame && p_vk_images_slot_is_rg_managed(ps)) {
        tm->deps.frame->resolve_tex(tm->deps.rg, ps, pg, &ps, &pg, NULL);
    }
    return p_vk_kit_image_tex_kind(tm->phys, ps, pg);
}

bs_tex_id p_vk_images_resolve_blit_src(p_vk_images_t *tm, uint32_t vtex_id, uint32_t vgen,
                                       uint64_t host_frame_n, uint8_t *out_tex_kind) {
    if (out_tex_kind) *out_tex_kind = BS_CORE_TK_2D;
    if (!tm || vtex_id == 0u) return (bs_tex_id){ 0ull };
    p_vk_images_ensure_usage(tm, vtex_id, 1u);
    uint32_t ps = 0u, pg = 0u;
    p_vk_images_resolve_rg(tm, tm->deps.rg, vtex_id, vgen, host_frame_n, &ps, &pg);
    uint8_t tk = p_vk_kit_image_tex_kind(tm->phys, ps, pg);
    if (tk == BS_CORE_TK_CUBE || tk == BS_CORE_TK_CUBE_ARRAY) {
        p_vk_images_ensure_usage(tm, vtex_id, 1u | 16u);
        p_vk_images_resolve_rg(tm, tm->deps.rg, vtex_id, vgen, host_frame_n, &ps, &pg);
        uint32_t cv = p_vk_images_canonical(tm, vtex_id);
        const vk_host_tex_t *ht = (cv > 0u && cv < VK_MAX_HOST_TEX) ? &tm->host_tex[cv] : NULL;
        bs_tex_id v2da = ht ? p_vk_kit_image_get_blit_2da_view(
            tm->phys, ps, pg, ht->pixel_format, ht->mip_levels ? ht->mip_levels : 1u,
            ht->array_layers ? (uint32_t)ht->array_layers : 6u) : (bs_tex_id){ 0ull };
        if (BS_TEX_ID_IS_VALID(v2da)) { if (out_tex_kind) *out_tex_kind = BS_CORE_TK_2D_ARRAY; return v2da; }
    }
    if (out_tex_kind) *out_tex_kind = tk ? tk : BS_CORE_TK_2D;
    return p_vk_kit_image_resolve_id(tm->phys, ps, pg);
}

int p_vk_images_is_msaa_array(const p_vk_images_t *tm, uint32_t vtex_id) {
    return (p_vk_images_tex_kind(tm, vtex_id, 0u) == BS_CORE_TK_2D_MS_ARRAY) ? 1 : 0;
}

uint32_t p_vk_images_sample_count(const p_vk_images_t *tm, uint32_t vtex_id) {
    if (!tm || !tm->host_tex || vtex_id == 0u || vtex_id >= VK_MAX_HOST_TEX) return 1u;
    const vk_host_tex_t *ht = &tm->host_tex[vtex_id];
    if (!ht->valid) return 1u;
    if (ht->sample_count > 1u) return ht->sample_count;
    if (ht->is_view && ht->parent_vtex > 0u && ht->parent_vtex < VK_MAX_HOST_TEX &&
        tm->host_tex[ht->parent_vtex].valid && tm->host_tex[ht->parent_vtex].sample_count > 1u) {
        return tm->host_tex[ht->parent_vtex].sample_count;
    }
    return 1u;
}

uint32_t p_vk_images_peek_phys(const p_vk_images_t *tm, uint32_t vtex_id) {
    if (p_vk_images_is_swapchain(tm, vtex_id)) return VK_INT_RT_OFFSCREEN;
    if (vtex_id == VK_INT_DEPTH_OFFSCREEN)    return VK_INT_DEPTH_OFFSCREEN;
    if (tm && tm->host_tex) {
        if (vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX && tm->host_tex[vtex_id].valid) {
            uint32_t cv = p_vk_images_canonical(tm, vtex_id);
            return tm->host_tex[cv].phys_slot;
        }
        return 0u;
    }
    return (vtex_id < VK_INT_RT_OFFSCREEN) ? vtex_id : 0u;
}

uint32_t p_vk_images_peek_phys_rg(const p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id) {
    uint32_t ps = p_vk_images_peek_phys(tm, vtex_id);
    const bs_anvil_t *eff_rg = rg ? rg : (tm ? tm->deps.rg : NULL);
    if (eff_rg && tm && tm->deps.frame && p_vk_images_slot_is_rg_managed(ps)) {
        uint32_t pg = 1u;
        tm->deps.frame->resolve_tex(eff_rg, ps, 1u, &ps, &pg, NULL);
    }
    return ps;
}

uint32_t p_vk_images_peek_sampled_phys_rg(const p_vk_images_t *tm, const bs_anvil_t *rg,
                                          uint32_t vtex_id, uint32_t *out_canon_vid) {
    if (tm && tm->host_tex && vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX &&
        tm->host_tex[vtex_id].valid && tm->host_tex[vtex_id].samp_shadow_slot != 0u) {
        if (out_canon_vid) *out_canon_vid = vtex_id;
        return tm->host_tex[vtex_id].samp_shadow_slot;
    }
    uint32_t cv = p_vk_images_canonical(tm, vtex_id);
    if (out_canon_vid) *out_canon_vid = cv;
    return p_vk_images_peek_phys_rg(tm, rg, cv);
}

int p_vk_images_peek_phys_atomic(const p_vk_images_t *tm, uint32_t vtex_id,
                                uint32_t *out_slot, uint32_t *out_gen) {
    if (!tm || !tm->host_tex) return 0;
    uint32_t cur = vtex_id;
    for (uint32_t hop = 0u; hop < 4u && cur > 0u && cur < VK_MAX_HOST_TEX; hop++) {
        uint32_t ps = __atomic_load_n(&tm->host_tex[cur].phys_slot, __ATOMIC_ACQUIRE);
        if (ps != 0u) {
            uint32_t pg = __atomic_load_n(&tm->host_tex[cur].phys_gen, __ATOMIC_ACQUIRE);
            if (out_slot) *out_slot = ps;
            if (out_gen)  *out_gen  = pg ? pg : 1u;
            return 1;
        }
        cur = __atomic_load_n(&tm->host_tex[cur].parent_vtex, __ATOMIC_ACQUIRE);
    }
    return 0;
}

int p_vk_images_peek_phys_rg_atomic(const p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id,
                                   uint32_t *out_slot, uint32_t *out_gen) {
    uint32_t ps = 0u, pg = 1u;
    if (!p_vk_images_peek_phys_atomic(tm, vtex_id, &ps, &pg)) return 0;
    const bs_anvil_t *eff_rg = rg ? rg : (tm ? tm->deps.rg : NULL);
    if (eff_rg && tm && tm->deps.frame && p_vk_images_slot_is_rg_managed(ps)) {
        if (tm->deps.frame->tex_is_memoryless(eff_rg, ps)) return 0;
        tm->deps.frame->resolve_tex(eff_rg, ps, pg, &ps, &pg, NULL);
    }
    if (out_slot) *out_slot = ps;
    if (out_gen)  *out_gen  = pg;
    return 1;
}

uint32_t p_vk_images_rg_slot(p_vk_images_t *tm, uint32_t vtex_id, uint32_t gen,
                            uint64_t host_frame_n, uint32_t *out_gen) {
    if (p_vk_images_is_swapchain(tm, vtex_id)) {
        if (out_gen) *out_gen = tm ? tm->rt_gen : 1u;
        return VK_INT_RT_OFFSCREEN;
    }
    if (vtex_id == VK_INT_DEPTH_OFFSCREEN) {
        if (out_gen) *out_gen = tm ? tm->depth_gen : 1u;
        return VK_INT_DEPTH_OFFSCREEN;
    }
    if (tm && tm->host_tex) {
        if (vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX && tm->host_tex[vtex_id].valid) {
            uint32_t cv = p_vk_images_canonical(tm, vtex_id);
            p_vk_images_ensure_phys(tm, cv, host_frame_n);
            uint32_t ps = tm->host_tex[cv].phys_slot;
            if (out_gen) *out_gen = tm->host_tex[cv].phys_gen;
            return ps;
        }
        if (out_gen) *out_gen = 0u;
        return 0u;
    }
    if (out_gen) *out_gen = gen;
    return (vtex_id < VK_INT_RT_OFFSCREEN) ? vtex_id : 0u;
}

void p_vk_images_resolve(p_vk_images_t *tm, uint32_t vtex_id, uint32_t gen,
                        uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen) {
    uint32_t pg = gen;
    uint32_t ps = p_vk_images_rg_slot(tm, vtex_id, gen, host_frame_n, &pg);
    if (out_slot) *out_slot = ps;
    if (out_gen)  *out_gen  = pg;
}

void p_vk_images_resolve_rg(p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id, uint32_t gen,
                           uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen) {
    uint32_t ps = 0u, pg = gen;
    p_vk_images_resolve(tm, vtex_id, gen, host_frame_n, &ps, &pg);
    if (ps == 0u || ps == VK_INT_RT_OFFSCREEN || ps == VK_INT_DEPTH_OFFSCREEN) {
        if (out_slot) *out_slot = ps;
        if (out_gen)  *out_gen  = pg ? pg : 1u;
        return;
    }
    const bs_anvil_t *eff_rg = rg ? rg : (tm ? tm->deps.rg : NULL);
    if (eff_rg && tm && tm->deps.frame && p_vk_images_slot_is_rg_managed(ps)) {
        tm->deps.frame->resolve_tex(eff_rg, ps, pg, &ps, &pg, NULL);
    }
    if (out_slot) *out_slot = ps;
    if (out_gen)  *out_gen  = pg;
}

void p_vk_images_resolve_sampled_rg(p_vk_images_t *tm, const bs_anvil_t *rg, uint32_t vtex_id, uint32_t gen,
                                    uint64_t host_frame_n, uint32_t *out_slot, uint32_t *out_gen) {
    if (tm && tm->host_tex && vtex_id > 0u && vtex_id < VK_MAX_HOST_TEX &&
        tm->host_tex[vtex_id].valid && tm->host_tex[vtex_id].samp_shadow_slot != 0u) {
        if (out_slot) *out_slot = tm->host_tex[vtex_id].samp_shadow_slot;
        if (out_gen)  *out_gen  = tm->host_tex[vtex_id].samp_shadow_gen;
        return;
    }
    p_vk_images_resolve_rg(tm, rg, vtex_id, gen, host_frame_n, out_slot, out_gen);
}

int p_vk_images_same_image(const p_vk_images_t *tm, uint32_t a, uint32_t b) {
    if (a == 0u || b == 0u) return 0;
    if (a == b || p_vk_images_root_image(tm, a) == p_vk_images_root_image(tm, b)) return 1;
    uint32_t pa = p_vk_images_peek_phys(tm, a), pb = p_vk_images_peek_phys(tm, b);
    return (pa != 0u && pa == pb) ? 1 : 0;
}
int p_vk_images_covers_subresource(const p_vk_images_t *tm, uint32_t writer, uint32_t target) {
    if (writer == 0u || target == 0u) return 0;
    if (writer == target) return 1;
    if (!p_vk_images_same_image(tm, writer, target) || !tm || !tm->host_tex ||
        writer >= VK_MAX_HOST_TEX || target >= VK_MAX_HOST_TEX) return 0;
    const vk_host_tex_t *hw = &tm->host_tex[writer], *ht = &tm->host_tex[target];
    if (!hw->valid || !ht->valid) return 0;
    return p_vk_image_layout_subres_covers(hw->is_view, hw->is_3d, hw->view_base_mip, hw->mip_levels,
                                           hw->view_base_layer, hw->depth, hw->array_layers,
                                           ht->is_view, ht->is_3d, ht->view_base_mip, ht->mip_levels,
                                           ht->view_base_layer, ht->depth, ht->array_layers);
}
uint32_t p_vk_images_rebind_epoch(const p_vk_images_t *tm) { return tm ? tm->tex_rebind_epoch : 0u; }
static const vk_rt_recur_t *tm_rt_recur_ro(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t *out_root) {
    if (out_root) *out_root = 0u;
    if (!tm || vtex_id == 0u) return NULL;
    if (vtex_id == VK_INT_DEPTH_OFFSCREEN) return &tm->depth_rt_recur;
    if (p_vk_images_is_swapchain(tm, vtex_id)) return &tm->swap_rt_recur;
    uint32_t root = p_vk_images_root_image(tm, vtex_id);
    if (!tm->host_tex || root == 0u || root >= VK_MAX_HOST_TEX || !tm->host_tex[root].valid) return NULL;
    if (tm->host_tex[root].is_swapchain) return &tm->swap_rt_recur;
    if (out_root) *out_root = root;
    return &tm->host_tex[root].rt_recur;
}
int p_vk_images_is_recurring_rt(const p_vk_images_t *tm, uint32_t vtex_id, uint32_t flip_seq) {
    return p_vk_image_layout_rt_is_recurring(tm_rt_recur_ro(tm, vtex_id, NULL), flip_seq);
}
void p_vk_images_note_rt_pass(p_vk_images_t *tm, uint32_t vtex_id, uint32_t flip_seq, int is_rebuilt) {
    uint32_t root = 0u;
    const vk_rt_recur_t *ro = tm_rt_recur_ro(tm, vtex_id, &root);
    vk_rt_recur_t *st = (ro == &tm->depth_rt_recur) ? &tm->depth_rt_recur
                      : ((ro == &tm->swap_rt_recur) ? &tm->swap_rt_recur
                                                    : (root ? &tm->host_tex[root].rt_recur : NULL));
    p_vk_image_layout_rt_note_pass(st, flip_seq, is_rebuilt);
}

void p_vk_images_get_stats(const p_vk_images_t *tm, p_vk_images_stats_t *out) {
    if (!out) return;
    bs_mem_zero(tm ? tm->mem : NULL, out, sizeof(*out));
    if (!tm || !tm->phys) return;
    p_vk_kit_image_stats_t ps;
    p_vk_kit_image_get_stats(tm->phys, &ps);
    out->t2_used = ps.t2_used; out->t2_live = ps.t2_live;
    out->t2_evictions = ps.t2_evictions; out->t2_alloc_fails = ps.t2_alloc_fails;
}
void p_vk_images_bindless_get(const p_vk_images_t *tm, uint32_t canon_vid, uint32_t *out_ref_cnt, uint32_t *out_elem) {
    if (out_ref_cnt) *out_ref_cnt = 0u;
    if (out_elem)    *out_elem    = 0xFFFFFFFFu;
    if (!tm || !tm->host_tex || canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX || !tm->host_tex[canon_vid].valid) return;
    if (out_ref_cnt) *out_ref_cnt = tm->host_tex[canon_vid].bindless_ref_cnt;
    if (out_elem)    *out_elem    = tm->host_tex[canon_vid].bindless_elem;
}
static void tm_sync_rg_pinned(p_vk_images_t *tm, const vk_host_tex_t *ht) {
    if (tm && tm->deps.rg && ht && ht->phys_slot > 0u && ht->phys_slot < BS_ANVIL_MAX_SLOTS) {
        tm->deps.frame->set_tex_pinned(tm->deps.rg, ht->phys_slot, (ht->bindless_ref_cnt > 0u || ht->tiling == VK_WIRE_IMG_TILING_LINEAR) ? 1 : 0);
    }
}
void p_vk_images_bindless_set(p_vk_images_t *tm, uint32_t canon_vid, uint32_t ref_cnt, uint32_t elem) {
    if (!tm || !tm->host_tex || canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX || !tm->host_tex[canon_vid].valid) return;
    tm->host_tex[canon_vid].bindless_ref_cnt = ref_cnt; tm->host_tex[canon_vid].bindless_elem = elem;
    tm_sync_rg_pinned(tm, &tm->host_tex[canon_vid]);
}
void p_vk_images_bindless_ref(p_vk_images_t *tm, uint32_t canon_vid, int delta, uint32_t elem) {
    if (!tm || !tm->host_tex || canon_vid == 0u || canon_vid >= VK_MAX_HOST_TEX || !tm->host_tex[canon_vid].valid) return;
    vk_host_tex_t *ht = &tm->host_tex[canon_vid];
    if (delta > 0) { ht->bindless_ref_cnt++; ht->bindless_elem = elem; }
    else if (delta < 0) {
        if (ht->bindless_ref_cnt > 0u) ht->bindless_ref_cnt--;
        if (ht->bindless_elem == elem) ht->bindless_elem = 0xFFFFFFFFu;
    }
    tm_sync_rg_pinned(tm, ht);
}
void p_vk_images_on_rg_remap(p_vk_images_t *tm, uint32_t log_slot, uint32_t new_phys_slot) {
    if (!tm || !tm->phys || log_slot == 0u || log_slot >= VK_HOST_TEX_PHYS_CAP) return;
    uint32_t owner_vid = p_vk_kit_image_owner(tm->phys, log_slot);
    if (owner_vid != 0u) tm_retarget(tm, owner_vid, new_phys_slot, 0);
    tm->tex_rebind_epoch++;
}

/* ---- Virtual VkSampler Delegation (p_vk_kit_sampler.c) ---- */
uint32_t  p_vk_images_alloc_smp_id(p_vk_images_t *tm, uint32_t *out_gen) { return p_vk_kit_sampler_alloc_id(tm ? tm->smp : NULL, out_gen); }
void      p_vk_images_smp_retire_up_to(p_vk_images_t *tm, uint64_t done_frame) { if (tm) p_vk_kit_sampler_retire_up_to(tm->smp, done_frame); }
void      p_vk_images_smp_destroy(p_vk_images_t *tm, uint32_t vsmp, uint32_t vgen, uint64_t rf, uint64_t fn) { if (tm) p_vk_kit_sampler_destroy_smp(tm->smp, vsmp, vgen, rf, fn); }
int       p_vk_images_smp_create(p_vk_images_t *tm, const vk_create_sampler_pkt_t *p, uint64_t fn) { return tm ? p_vk_kit_sampler_create_smp(tm->smp, p, fn) : BS_FORGE_OK; }
bs_smp_id p_vk_images_smp_resolve(const p_vk_images_t *tm, uint32_t vsmp, uint32_t vgen) { return p_vk_kit_sampler_resolve(tm ? tm->smp : NULL, vsmp, vgen); }
int       p_vk_images_smp_get_info(const p_vk_images_t *tm, uint32_t vsmp, vk_smp_info_t *out_info) { return p_vk_kit_sampler_get_info(tm ? tm->smp : NULL, vsmp, out_info); }
