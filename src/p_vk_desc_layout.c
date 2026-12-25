/*
 * Blacksmith/patrons/patron_vk/src/p_vk_desc_layout.c
 * Layer-1b-leaf opaque module owning Vulkan DescriptorSetLayout (DSL) and PipelineLayout (PL)
 * tables, Tongs Tier-2 ArgBuf layout planning, and Vulkan §14.2.2 bind-map slot packing.
 */
#include "p_vk_desc_layout.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_binding_contract.h"
#include "p_vk_abi_maps.h"
#include "p_vk_id_pool.h"

#include <stdio.h>

#define VK_DL_INIT_DSL 256u
#define VK_DL_INIT_PL  256u

typedef struct vk_host_dsl {
    uint32_t            valid;
    uint32_t            ref_count;
    uint8_t             app_destroyed;
    uint32_t            flags; /* bit0=argbuf, bit1=uab, bit2=arr_dyn, bit3=bindless, bit4=push, bit5=host_only, bit6=ind_table */
    uint32_t            argbuf_bytes;
    uint32_t            argbuf_size_id;
    uint32_t            argbuf_sz_off;
    uint32_t            dyn_buf_count;
    uint32_t            bindless_first_binding;
    uint32_t            bl_count;
    uint32_t            bl_bindings[VK_BINDLESS_MAX_SLICES];
    uint32_t            decl_count;
    vk_wire_dsl_decl_t *decls;
    uint32_t            imm_count;
    vk_wire_dsl_imm_t  *imms;
} vk_host_dsl_t;

typedef struct vk_host_pl {
    uint32_t               valid;
    uint32_t               set_count;
    uint32_t               argbuf_set_mask;
    uint32_t               dsl_ids[8];
    uint32_t               set_dyn_base[8];
    vk_host_dsl_t         *push_dsls[8];
    uint32_t               bind_map_count;
    p_vk_kit_spirv_bind_entry_t bind_map[P_VK_BIND_MAX_BIND_MAP];
} vk_host_pl_t;

struct vk_desc_layout {
    int                                   no_argbuf;
    const bs_forge_binding_contract_v1_t *tongs_vt;
    void         (*on_dsl_bindless_log)(void *cb_ctx, const char *line);
    void          *cb_ctx;
    vk_host_dsl_t *host_dsls;
    vk_id_pool_t  *dsl_pool;
    uint32_t       dsl_cap;
    uint32_t       bindless_dsl_cnt;
    vk_host_pl_t  *host_pls;
    vk_id_pool_t  *pl_pool;
    uint32_t       pl_cap;
};

static int dl_grow_dsls(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    vk_desc_layout_t *l = (vk_desc_layout_t *)ctx;
    if (!l || new_cap <= old_cap || new_cap > VK_MAX_HOST_DSL) return 0;
    if (l->host_dsls && new_cap <= l->dsl_cap) return 1;
    uint32_t copy_n = (l->dsl_cap < new_cap) ? l->dsl_cap : new_cap;
    vk_host_dsl_t *nd = (vk_host_dsl_t *)bs_mem_host_calloc(NULL, new_cap, sizeof(vk_host_dsl_t));
    if (!nd) return 0;
    if (l->host_dsls && copy_n > 0u) {
        bs_mem_copy(NULL, nd, (uint64_t)new_cap * sizeof(vk_host_dsl_t),
                    l->host_dsls, (uint64_t)copy_n * sizeof(vk_host_dsl_t));
        bs_mem_host_free(NULL, l->host_dsls);
    }
    l->host_dsls = nd;
    l->dsl_cap   = new_cap;
    return 1;
}

static int dl_ensure_dsl(vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || dsl_id == 0u || dsl_id >= VK_MAX_HOST_DSL) return 0;
    if (dsl_id < l->dsl_cap && l->host_dsls) return 1;
    uint32_t nc = l->dsl_cap ? l->dsl_cap : VK_DL_INIT_DSL;
    while (nc <= dsl_id) nc = (nc <= VK_MAX_HOST_DSL / 2u) ? (nc * 2u) : VK_MAX_HOST_DSL;
    return dl_grow_dsls(l->dsl_cap, nc, l);
}

static int dl_grow_pls(uint32_t old_cap, uint32_t new_cap, void *ctx) {
    vk_desc_layout_t *l = (vk_desc_layout_t *)ctx;
    if (!l || new_cap <= old_cap || new_cap > VK_MAX_HOST_PL) return 0;
    if (l->host_pls && new_cap <= l->pl_cap) return 1;
    uint32_t copy_n = (l->pl_cap < new_cap) ? l->pl_cap : new_cap;
    vk_host_pl_t *np = (vk_host_pl_t *)bs_mem_host_calloc(NULL, new_cap, sizeof(vk_host_pl_t));
    if (!np) return 0;
    if (l->host_pls && copy_n > 0u) {
        bs_mem_copy(NULL, np, (uint64_t)new_cap * sizeof(vk_host_pl_t),
                    l->host_pls, (uint64_t)copy_n * sizeof(vk_host_pl_t));
        bs_mem_host_free(NULL, l->host_pls);
    }
    l->host_pls = np;
    l->pl_cap   = new_cap;
    return 1;
}

static int dl_ensure_pl(vk_desc_layout_t *l, uint32_t pl_id) {
    if (!l || pl_id == 0u || pl_id >= VK_MAX_HOST_PL) return 0;
    if (pl_id < l->pl_cap && l->host_pls) return 1;
    uint32_t nc = l->pl_cap ? l->pl_cap : VK_DL_INIT_PL;
    while (nc <= pl_id) nc = (nc <= VK_MAX_HOST_PL / 2u) ? (nc * 2u) : VK_MAX_HOST_PL;
    return dl_grow_pls(l->pl_cap, nc, l);
}

static int host_dsl_bl_slice(const vk_host_dsl_t *dsl, uint32_t binding) {
    if (!dsl || (dsl->flags & 8u) == 0u) return -1;
    uint32_t n = (dsl->bl_count <= VK_BINDLESS_MAX_SLICES) ? dsl->bl_count : VK_BINDLESS_MAX_SLICES;
    for (uint32_t i = 0u; i < n; i++) {
        if (dsl->bl_bindings[i] == binding) return (int)i;
    }
    return -1;
}

static void fill_dsl_view(const vk_host_dsl_t *dsl, vk_desc_dsl_view_t *v) {
    v->flags                  = dsl->flags;
    v->argbuf_bytes           = dsl->argbuf_bytes;
    v->argbuf_size_id         = dsl->argbuf_size_id;
    v->argbuf_sz_off          = dsl->argbuf_sz_off;
    v->dyn_buf_count          = dsl->dyn_buf_count;
    v->bindless_first_binding = dsl->bindless_first_binding;
    v->bl_count               = dsl->bl_count;
    bs_mem_copy(NULL, v->bl_bindings, sizeof(v->bl_bindings), dsl->bl_bindings, sizeof(v->bl_bindings));
    v->decl_count             = dsl->decl_count;
    v->decls                  = dsl->decls;
    v->imm_count              = dsl->imm_count;
    v->imms                   = dsl->imms;
}

static void pl_release_dsls(vk_desc_layout_t *l, vk_host_pl_t *pl) {
    if (!l || !pl || !pl->valid) return;
    uint32_t sc = (pl->set_count <= 8u) ? pl->set_count : 8u;
    for (uint32_t i = 0u; i < sc; i++) {
        if (pl->dsl_ids[i] != 0u) {
            vk_desc_layout_dsl_release(l, pl->dsl_ids[i]);
            pl->dsl_ids[i] = 0u;
        }
    }
}

static void pl_free_push_dsls(vk_host_pl_t *pl) {
    if (!pl) return;
    for (uint32_t i = 0u; i < 8u; i++) {
        if (pl->push_dsls[i]) {
            bs_mem_host_free(NULL, pl->push_dsls[i]->decls);
            bs_mem_host_free(NULL, pl->push_dsls[i]->imms);
            bs_mem_host_free(NULL, pl->push_dsls[i]);
            pl->push_dsls[i] = NULL;
        }
    }
}

vk_desc_layout_t *vk_desc_layout_create(const vk_desc_layout_deps_t *deps) {
    if (!deps || !deps->tongs_vt || !deps->tongs_vt->plan_layout) return NULL;
    vk_desc_layout_t *l = (vk_desc_layout_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*l));
    if (!l) return NULL;
    l->no_argbuf           = deps->no_argbuf;
    l->tongs_vt            = deps->tongs_vt;
    l->on_dsl_bindless_log = deps->on_dsl_bindless_log;
    l->cb_ctx              = deps->cb_ctx;
    l->dsl_cap   = (VK_DL_INIT_DSL < VK_MAX_HOST_DSL) ? VK_DL_INIT_DSL : VK_MAX_HOST_DSL;
    l->pl_cap    = (VK_DL_INIT_PL  < VK_MAX_HOST_PL)  ? VK_DL_INIT_PL  : VK_MAX_HOST_PL;
    l->host_dsls = (vk_host_dsl_t *)bs_mem_host_calloc(NULL, l->dsl_cap, sizeof(vk_host_dsl_t));
    vk_id_pool_cfg_t dcfg = { 1u, l->dsl_cap, VK_MAX_HOST_DSL, 0u, 0u };
    l->dsl_pool  = vk_id_pool_create(&dcfg);
    l->host_pls  = (vk_host_pl_t *)bs_mem_host_calloc(NULL, l->pl_cap, sizeof(vk_host_pl_t));
    vk_id_pool_cfg_t pcfg = { 1u, l->pl_cap, VK_MAX_HOST_PL, 0u, 0u };
    l->pl_pool   = vk_id_pool_create(&pcfg);
    if (!l->host_dsls || !l->dsl_pool || !l->host_pls || !l->pl_pool) {
        vk_desc_layout_destroy(l);
        return NULL;
    }
    return l;
}

void vk_desc_layout_destroy(vk_desc_layout_t *l) {
    if (!l) return;
    if (l->host_dsls) {
        for (uint32_t i = 0u; i < l->dsl_cap; i++) {
            bs_mem_host_free(NULL, l->host_dsls[i].decls);
            bs_mem_host_free(NULL, l->host_dsls[i].imms);
        }
        bs_mem_host_free(NULL, l->host_dsls);
    }
    vk_id_pool_destroy(l->dsl_pool);
    if (l->host_pls) {
        for (uint32_t i = 0u; i < l->pl_cap; i++) {
            pl_free_push_dsls(&l->host_pls[i]);
        }
        bs_mem_host_free(NULL, l->host_pls);
    }
    vk_id_pool_destroy(l->pl_pool);
    bs_mem_host_free(NULL, l);
}

uint32_t vk_desc_layout_alloc_pl_id(vk_desc_layout_t *l) {
    if (!l || !l->pl_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(l->pl_pool, dl_grow_pls, l);
    if (id == 0u || !l->host_pls || id >= l->pl_cap) return 0u;
    bs_mem_zero(NULL, &l->host_pls[id], sizeof(l->host_pls[id]));
    return id;
}

uint32_t vk_desc_layout_alloc_dsl_id(vk_desc_layout_t *l) {
    if (!l || !l->dsl_pool) return 0u;
    uint32_t id = vk_id_pool_alloc(l->dsl_pool, dl_grow_dsls, l);
    if (id == 0u || !l->host_dsls || id >= l->dsl_cap) return 0u;
    bs_mem_zero(NULL, &l->host_dsls[id], sizeof(l->host_dsls[id]));
    l->host_dsls[id].valid     = 1u;
    l->host_dsls[id].ref_count = 1u;
    return id;
}

void vk_desc_layout_query_dsl_support(const uint8_t *raw, uint32_t raw_len,
                                      vk_ans_cache_pkt_t *out_ans) {
    if (!out_ans) return;
    const uint32_t kMaxUab = VK_BINDLESS_SLICE_ELEMS;
    int supported = 1, has_var_count = 0, var_is_iub = 0;
    uint32_t var_per_bind_max = kMaxUab;
    uint64_t total_desc = 0ull, non_var_desc = 0ull;
    if (raw && raw_len >= sizeof(vk_wire_dsl_hdr_t)) {
        const vk_wire_dsl_hdr_t *hdr = (const vk_wire_dsl_hdr_t *)raw;
        uint32_t dcnt = hdr->decl_count;
        int is_push = (hdr->create_flags & 1u) != 0u;
        if (sizeof(vk_wire_dsl_hdr_t) + (size_t)dcnt * sizeof(vk_wire_dsl_decl_t) <= raw_len) {
            const vk_wire_dsl_decl_t *wd = (const vk_wire_dsl_decl_t *)(raw + sizeof(vk_wire_dsl_hdr_t));
            for (uint32_t i = 0u; i < dcnt; i++) {
                uint32_t dt = wd[i].desc_type, cnt = wd[i].count;
                int is_var = ((wd[i].binding_flags & 8u) != 0u) ? 1 : 0;
                if (is_var) has_var_count = 1;
                if (is_var && is_push) { supported = 0; break; }
                if (dt == VK_DT_INLINE_UNIFORM_BLOCK) {
                    if (is_var) { var_is_iub = 1; var_per_bind_max = 256u; }
                    if (cnt > 256u) { supported = 0; break; }
                    continue;
                }
                uint32_t per_bind_max = kMaxUab;
                if (dt == VK_DT_UNIFORM_BUFFER || vk_dt_is_dynamic_buf(dt)) {
                    per_bind_max = 32768u;
                } else if (dt == VK_DT_INPUT_ATTACHMENT) {
                    per_bind_max = 16u;
                }
                if (is_var) var_per_bind_max = per_bind_max;
                if (cnt > per_bind_max) { supported = 0; break; }
                total_desc += (uint64_t)cnt;
                if (!is_var) non_var_desc += (uint64_t)cnt;
                if (total_desc > (uint64_t)kMaxUab) { supported = 0; break; }
                if (is_push && total_desc > 32ull) { supported = 0; break; }
            }
        } else {
            supported = 0;
        }
    }
    uint32_t var_cap = 0u;
    if (supported && has_var_count) {
        if (var_is_iub) {
            var_cap = 256u;
        } else if (non_var_desc <= (uint64_t)kMaxUab) {
            uint64_t rem = (uint64_t)kMaxUab - non_var_desc;
            var_cap = (rem < (uint64_t)var_per_bind_max) ? (uint32_t)rem : var_per_bind_max;
        }
    }
    out_ans->status      = supported ? 1u : 0u;
    out_ans->entry_count = var_cap;
}

static void dsl_log_bindless(const vk_desc_layout_t *l, uint32_t dsl_id, const vk_host_dsl_t *dsl) {
    if (!l || !l->on_dsl_bindless_log || !dsl) return;
    char line[2048];
    int pos = snprintf(line, sizeof(line),
                       "DSL id=%u flags=0x%x argbuf_bytes=%u bl_cnt=%u decls=%u:",
                       dsl_id, dsl->flags, dsl->argbuf_bytes, dsl->bl_count, dsl->decl_count);
    if (pos < 0) pos = 0;
    for (uint32_t di = 0u; di < dsl->decl_count && (size_t)pos + 1u < sizeof(line); di++) {
        int n = snprintf(line + pos, sizeof(line) - (size_t)pos,
                         " [b=%u t=%u cnt=%u bf=0x%x fl=0x%x id=%u]",
                         dsl->decls[di].binding, dsl->decls[di].desc_type, dsl->decls[di].count,
                         dsl->decls[di].binding_flags, dsl->decls[di].flags, dsl->decls[di].arg_id);
        if (n <= 0) break;
        pos += ((size_t)n < sizeof(line) - (size_t)pos) ? n : (int)(sizeof(line) - 1u - (size_t)pos);
    }
    l->on_dsl_bindless_log(l->cb_ctx, line);
}

static void dsl_plan_argbuf(const vk_desc_layout_t *l, vk_host_dsl_t *dsl) {
    if (l->no_argbuf || dsl->decl_count == 0u || !dsl->decls) return;
    bs_tongs_binding_decl_t stack_fd[64];
    bs_tongs_slot_out_t     stack_so[64];
    bs_tongs_binding_decl_t *f_decls = (dsl->decl_count <= 64u)
        ? stack_fd : (bs_tongs_binding_decl_t *)bs_mem_host_alloc(NULL, (uint64_t)dsl->decl_count * sizeof(*f_decls), 16u);
    bs_tongs_slot_out_t *f_slots = (dsl->decl_count <= 64u)
        ? stack_so : (bs_tongs_slot_out_t *)bs_mem_host_alloc(NULL, (uint64_t)dsl->decl_count * sizeof(*f_slots), 16u);
    if (f_decls && f_slots) {
        for (uint32_t i = 0u; i < dsl->decl_count; i++) {
            const vk_wire_dsl_decl_t *dl = &dsl->decls[i];
            uint32_t kind = BS_TONGS_DECL_RESOURCE, flags = 0u;
            int need_sz = vk_dt_needs_size_tbl(dl->desc_type);
            if ((dl->flags & 3u) != 0u) {
                kind = BS_TONGS_DECL_BINDLESS_TABLE;
                int extra_slot = ((dl->flags & 2u) != 0u) ? need_sz : (dl->desc_type == VK_DT_COMBINED_IMAGE_SAMPLER);
                if (extra_slot) flags |= BS_TONGS_DECL_FLAG_BINDLESS_SAMPLER;
            } else {
                if (dl->desc_type == VK_DT_INLINE_UNIFORM_BLOCK)        kind = BS_TONGS_DECL_INLINE_BLOCK;
                else if (dl->desc_type == VK_DT_COMBINED_IMAGE_SAMPLER) kind = BS_TONGS_DECL_COMBINED_SAMPLER;
                else if (vk_dt_is_dynamic_buf(dl->desc_type))           kind = BS_TONGS_DECL_DYNAMIC_BUFFER;
                if (need_sz) flags |= BS_TONGS_DECL_FLAG_NEEDS_SIZE_TABLE;
            }
            f_decls[i].kind  = kind;
            f_decls[i].count = dl->count;
            f_decls[i].flags = flags;
        }
        bs_tongs_layout_plan_t plan;
        if (l->tongs_vt->plan_layout(f_decls, dsl->decl_count, f_slots, &plan) == BS_TONGS_OK && plan.fits_argbuf) {
            for (uint32_t i = 0u; i < dsl->decl_count; i++) {
                dsl->decls[i].arg_id     = f_slots[i].arg_id;
                dsl->decls[i].arg_smp_id = f_slots[i].arg_smp_id;
                dsl->decls[i].arg_span   = f_slots[i].arg_span;
            }
            dsl->flags         |= 1u;
            dsl->argbuf_size_id = plan.size_table_id;
            dsl->argbuf_sz_off  = plan.size_table_off;
            dsl->argbuf_bytes   = plan.total_bytes;
            dsl->dyn_buf_count  = plan.dyn_count;
        }
    }
    if (f_decls && f_decls != stack_fd) bs_mem_host_free(NULL, f_decls);
    if (f_slots && f_slots != stack_so) bs_mem_host_free(NULL, f_slots);
}

void vk_desc_layout_create_dsl(vk_desc_layout_t *l, const uint8_t *raw, uint32_t raw_len) {
    if (!l || !raw || raw_len < sizeof(vk_wire_dsl_hdr_t)) return;
    const vk_wire_dsl_hdr_t *hdr = (const vk_wire_dsl_hdr_t *)raw;
    if (!dl_ensure_dsl(l, hdr->dsl_id)) return;
    vk_host_dsl_t *dsl = &l->host_dsls[hdr->dsl_id];
    uint32_t keep_refs = (dsl->valid && dsl->ref_count > 0u) ? dsl->ref_count : 1u;
    if (dsl->valid && (dsl->flags & (8u | 64u)) != 0u && l->bindless_dsl_cnt > 0u) l->bindless_dsl_cnt--;
    bs_mem_host_free(NULL, dsl->decls);
    bs_mem_host_free(NULL, dsl->imms);
    bs_mem_zero(NULL, dsl, sizeof(*dsl));
    dsl->valid     = 1u;
    dsl->ref_count = keep_refs;
    if (hdr->create_flags & 1u) dsl->flags |= 16u;
    if (hdr->create_flags & 4u) dsl->flags |= 32u;
    size_t off = sizeof(vk_wire_dsl_hdr_t);
    if (hdr->decl_count > 0u &&
        off + (size_t)hdr->decl_count * sizeof(vk_wire_dsl_decl_t) <= raw_len) {
        dsl->decls = (vk_wire_dsl_decl_t *)bs_mem_host_alloc(NULL, (uint64_t)hdr->decl_count * sizeof(vk_wire_dsl_decl_t), 16u);
        if (dsl->decls) {
            bs_mem_copy(NULL, dsl->decls, (uint64_t)hdr->decl_count * sizeof(vk_wire_dsl_decl_t),
                        raw + off, (uint64_t)hdr->decl_count * sizeof(vk_wire_dsl_decl_t));
            dsl->decl_count = hdr->decl_count;
        }
        off += (size_t)hdr->decl_count * sizeof(vk_wire_dsl_decl_t);
    }
    if (hdr->imm_count > 0u &&
        off + (size_t)hdr->imm_count * sizeof(vk_wire_dsl_imm_t) <= raw_len) {
        dsl->imms = (vk_wire_dsl_imm_t *)bs_mem_host_alloc(NULL, (uint64_t)hdr->imm_count * sizeof(vk_wire_dsl_imm_t), 16u);
        if (dsl->imms) {
            bs_mem_copy(NULL, dsl->imms, (uint64_t)hdr->imm_count * sizeof(vk_wire_dsl_imm_t),
                        raw + off, (uint64_t)hdr->imm_count * sizeof(vk_wire_dsl_imm_t));
            dsl->imm_count = hdr->imm_count;
        }
    }
    for (uint32_t i = 1u; i < dsl->decl_count; i++) {
        vk_wire_dsl_decl_t key = dsl->decls[i];
        uint32_t j = i;
        while (j > 0u && dsl->decls[j - 1u].binding > key.binding) {
            dsl->decls[j] = dsl->decls[j - 1u];
            j--;
        }
        dsl->decls[j] = key;
    }
    uint32_t raw_dyn_cnt = 0u;
    for (uint32_t i = 0u; i < dsl->decl_count; i++) {
        vk_wire_dsl_decl_t *dl = &dsl->decls[i];
        dl->arg_id = dl->arg_smp_id = dl->arg_span = dl->flags = 0u;
        uint32_t bf = dl->binding_flags;
        if (bf & 1u) dsl->flags |= 2u;
        if (vk_dt_is_dynamic_buf(dl->desc_type)) {
            raw_dyn_cnt += dl->count ? dl->count : 1u;
            if (dl->count > 1u) dsl->flags |= 4u;
        }
        if (dl->count > 512u) {
            if ((dsl->flags & 32u) != 0u) {
                if (dl->desc_type != VK_DT_INLINE_UNIFORM_BLOCK) {
                    dl->flags  |= 2u;
                    dsl->flags |= 64u;
                }
            } else if (vk_dt_is_sampled_image(dl->desc_type)) {
                dl->flags |= 1u;
            } else if (!l->no_argbuf && dl->desc_type != VK_DT_INLINE_UNIFORM_BLOCK &&
                       dl->desc_type != VK_DT_INPUT_ATTACHMENT && !vk_dt_is_dynamic_buf(dl->desc_type)) {
                dl->flags  |= 2u;
                dsl->flags |= 64u;
            }
        }
    }
    dsl->dyn_buf_count = raw_dyn_cnt;
    dsl_plan_argbuf(l, dsl);
    /* Register bindless slices strictly for bindings backed by bindless_map[] (never inline ArgBuf or HOST_ONLY). */
    uint32_t bl_thresh = (dsl->flags & 1u) ? 512u : 31u;
    for (uint32_t i = 0u; i < dsl->decl_count; i++) {
        const vk_wire_dsl_decl_t *dl = &dsl->decls[i];
        if ((dsl->flags & 32u) != 0u || (dl->flags & 2u) != 0u || !vk_dt_is_sampled_image(dl->desc_type)) continue;
        if (dl->count > bl_thresh) {
            if (!(dsl->flags & 8u)) dsl->bindless_first_binding = dl->binding;
            dsl->flags |= 8u;
            if (host_dsl_bl_slice(dsl, dl->binding) < 0 && dsl->bl_count < VK_BINDLESS_MAX_SLICES) {
                dsl->bl_bindings[dsl->bl_count++] = dl->binding;
            }
        }
    }
    if ((dsl->flags & (8u | 64u)) != 0u) l->bindless_dsl_cnt++;
    if (__builtin_expect(l->on_dsl_bindless_log != NULL && (dsl->flags & 8u) != 0u, 0)) {
        dsl_log_bindless(l, hdr->dsl_id, dsl);
    }
}

void vk_desc_layout_dsl_retain(vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap) return;
    if (l->host_dsls[dsl_id].valid) l->host_dsls[dsl_id].ref_count++;
}

void vk_desc_layout_dsl_release(vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap) return;
    vk_host_dsl_t *dsl = &l->host_dsls[dsl_id];
    if (!dsl->valid) return;
    if (dsl->ref_count > 1u) {
        dsl->ref_count--;
        return;
    }
    if ((dsl->flags & (8u | 64u)) != 0u && l->bindless_dsl_cnt > 0u) l->bindless_dsl_cnt--;
    bs_mem_host_free(NULL, dsl->decls);
    bs_mem_host_free(NULL, dsl->imms);
    bs_mem_zero(NULL, dsl, sizeof(*dsl));
    if (l->dsl_pool) vk_id_pool_free(l->dsl_pool, dsl_id);
}

void vk_desc_layout_destroy_dsl(vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap) return;
    vk_host_dsl_t *dsl = &l->host_dsls[dsl_id];
    if (!dsl->valid || dsl->app_destroyed) return;
    dsl->app_destroyed = 1u;
    vk_desc_layout_dsl_release(l, dsl_id);
}

int vk_desc_layout_get_dsl(const vk_desc_layout_t *l, uint32_t dsl_id, vk_desc_dsl_view_t *out_view) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap || !l->host_dsls[dsl_id].valid) {
        return 0;
    }
    if (out_view) fill_dsl_view(&l->host_dsls[dsl_id], out_view);
    return 1;
}

int vk_desc_layout_dsl_is_bindless(const vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap) return 0;
    return (l->host_dsls[dsl_id].valid && (l->host_dsls[dsl_id].flags & 8u) != 0u) ? 1 : 0;
}

int vk_desc_layout_has_any_bindless(const vk_desc_layout_t *l) {
    return (l && l->bindless_dsl_cnt > 0u) ? 1 : 0;
}

int vk_desc_layout_dsl_has_ind_table(const vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap) return 0;
    return (l->host_dsls[dsl_id].valid && (l->host_dsls[dsl_id].flags & 64u) != 0u) ? 1 : 0;
}

int vk_desc_layout_dsl_is_argbuf(const vk_desc_layout_t *l, uint32_t dsl_id) {
    if (!l || !l->host_dsls || dsl_id == 0u || dsl_id >= l->dsl_cap) return 0;
    return (l->host_dsls[dsl_id].valid && (l->host_dsls[dsl_id].flags & 1u) != 0u) ? 1 : 0;
}

int vk_desc_layout_dsl_bl_slice(const vk_desc_dsl_view_t *dsl, uint32_t binding) {
    if (!dsl || (dsl->flags & 8u) == 0u) return -1;
    uint32_t n = (dsl->bl_count <= VK_BINDLESS_MAX_SLICES) ? dsl->bl_count : VK_BINDLESS_MAX_SLICES;
    for (uint32_t i = 0u; i < n; i++) {
        if (dsl->bl_bindings[i] == binding) return (int)i;
    }
    return -1;
}

const vk_wire_dsl_decl_t *vk_desc_layout_dsl_find_decl(const vk_desc_dsl_view_t *dsl, uint32_t binding) {
    if (!dsl || !dsl->decls || dsl->decl_count == 0u) return NULL;
    uint32_t lo = 0u, hi = dsl->decl_count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (dsl->decls[mid].binding < binding) lo = mid + 1u;
        else                                   hi = mid;
    }
    return (lo < dsl->decl_count && dsl->decls[lo].binding == binding) ? &dsl->decls[lo] : NULL;
}

int vk_desc_layout_dsl_has_imm(const vk_desc_dsl_view_t *dsl, uint32_t binding, uint32_t array_elem) {
    if (!dsl || !dsl->imms || dsl->imm_count == 0u) return 0;
    for (uint32_t i = 0u; i < dsl->imm_count; i++) {
        if (dsl->imms[i].binding == binding && dsl->imms[i].array_elem == array_elem) return 1;
    }
    return 0;
}

void vk_desc_layout_resolve_elem(const vk_desc_dsl_view_t *dsl,
                                 uint32_t base_bind, uint32_t base_elem, uint32_t offset,
                                 uint32_t *out_bind, uint32_t *out_elem) {
    uint32_t cur_bind = base_bind;
    uint32_t cur_elem = base_elem + offset;
    if (dsl && dsl->decls && dsl->decl_count > 0u) {
        for (uint32_t di = 0u; di < dsl->decl_count; di++) {
            if (dsl->decls[di].binding == cur_bind) {
                while (di < dsl->decl_count && dsl->decls[di].count > 0u && cur_elem >= dsl->decls[di].count) {
                    cur_elem -= dsl->decls[di].count;
                    di++;
                    if (di < dsl->decl_count) cur_bind = dsl->decls[di].binding;
                }
                break;
            }
        }
    }
    *out_bind = cur_bind;
    *out_elem = cur_elem;
}

static vk_host_dsl_t *pl_clone_push_dsl(const vk_host_dsl_t *dsl) {
    vk_host_dsl_t *cl = (vk_host_dsl_t *)bs_mem_host_calloc(NULL, 1u, sizeof(*cl));
    if (!cl) return NULL;
    *cl = *dsl;
    cl->decls = NULL;
    cl->imms  = NULL;
    if (dsl->decl_count > 0u && dsl->decls) {
        cl->decls = (vk_wire_dsl_decl_t *)bs_mem_host_alloc(NULL, (uint64_t)dsl->decl_count * sizeof(*cl->decls), 16u);
        if (cl->decls) bs_mem_copy(NULL, cl->decls, (uint64_t)dsl->decl_count * sizeof(*cl->decls),
                                   dsl->decls, (uint64_t)dsl->decl_count * sizeof(*cl->decls));
        else cl->decl_count = 0u;
    }
    if (dsl->imm_count > 0u && dsl->imms) {
        cl->imms = (vk_wire_dsl_imm_t *)bs_mem_host_alloc(NULL, (uint64_t)dsl->imm_count * sizeof(*cl->imms), 16u);
        if (cl->imms) bs_mem_copy(NULL, cl->imms, (uint64_t)dsl->imm_count * sizeof(*cl->imms),
                                  dsl->imms, (uint64_t)dsl->imm_count * sizeof(*cl->imms));
        else cl->imm_count = 0u;
    }
    return cl;
}

static void pl_pack_argbuf_set(vk_host_pl_t *pl, uint32_t si, const vk_host_dsl_t *dsl, uint32_t *io_next_dyn) {
    pl->set_dyn_base[si] = *io_next_dyn;
    for (uint32_t di = 0u; di < dsl->decl_count; di++) {
        const vk_wire_dsl_decl_t *dl = &dsl->decls[di];
        uint32_t b = dl->binding, t = dl->desc_type, cnt = dl->count ? dl->count : 1u;
        int is_ind = ((dl->flags & 2u) != 0u) ? 1 : 0;
        int is_mut = (t == VK_DT_MUTABLE_EXT);
        int is_buf = is_mut || vk_dt_is_buffer(t) || t == VK_DT_INLINE_UNIFORM_BLOCK || t == VK_DT_ACCELERATION_STRUCTURE_KHR;
        int is_dyn = vk_dt_is_dynamic_buf(t);
        int is_tex = is_mut || vk_dt_is_texture(t);
        int is_smp = is_mut || (t == VK_DT_SAMPLER || t == VK_DT_COMBINED_IMAGE_SAMPLER);
        if (is_buf && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
            uint8_t fl = P_VK_BIND_FLAG_ARGBUF;
            uint16_t aux = 0u;
            if (is_ind) {
                fl |= P_VK_BIND_FLAG_IND_TABLE;
                aux = dl->arg_smp_id;
            } else if (t == VK_DT_INLINE_UNIFORM_BLOCK) {
                fl |= P_VK_BIND_FLAG_INLINE;
                aux = (uint16_t)cnt;
            } else if (is_dyn && cnt == 1u) {
                fl |= P_VK_BIND_FLAG_DYNAMIC;
                aux = (uint16_t)(*io_next_dyn);
                *io_next_dyn += cnt;
            }
            pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                .set = (uint8_t)si, .kind = 0u, .flags = fl, .msl_idx = dl->arg_id, .aux = aux, .binding = b
            };
        }
        if (is_tex && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
            uint16_t taux = is_ind ? dl->arg_smp_id : ((cnt > 65535u) ? 65535u : (uint16_t)cnt);
            uint8_t tfl = P_VK_BIND_FLAG_ARGBUF, bsl_p = 0u;
            if (is_ind) {
                tfl |= P_VK_BIND_FLAG_IND_TABLE;
            } else if (dl->flags & 1u) {
                int bsl = host_dsl_bl_slice(dsl, b);
                tfl |= P_VK_BIND_FLAG_BINDLESS;
                bsl_p = (bsl >= 0 && bsl < (int)VK_BINDLESS_MAX_SLICES) ? (uint8_t)bsl : 0u;
            }
            pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                .set = (uint8_t)si, .kind = 1u, .flags = tfl, .slice_id = bsl_p, .msl_idx = dl->arg_id, .aux = taux, .binding = b
            };
        }
        if (is_smp && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
            uint16_t sid  = (t == VK_DT_COMBINED_IMAGE_SAMPLER) ? dl->arg_smp_id : dl->arg_id;
            uint16_t scnt = is_ind ? 0u : ((cnt > 65535u) ? 65535u : (uint16_t)cnt);
            uint8_t sfl   = (uint8_t)(P_VK_BIND_FLAG_ARGBUF | (is_ind ? P_VK_BIND_FLAG_IND_TABLE : 0u));
            pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                .set = (uint8_t)si, .kind = 2u, .flags = sfl, .msl_idx = sid, .aux = scnt, .binding = b
            };
        }
    }
    if (dsl->argbuf_size_id > 0u && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
        pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
            .set = (uint8_t)si, .kind = 3u, .flags = P_VK_BIND_FLAG_ARGBUF,
            .msl_idx = (uint16_t)dsl->argbuf_size_id, .aux = 0u, .binding = 0xFFFFFFFFu
        };
    }
}

void vk_desc_layout_create_pl(vk_desc_layout_t *l, const uint8_t *raw, uint32_t raw_len) {
    if (!l || !l->host_dsls || !raw || raw_len < sizeof(vk_wire_pl_t)) return;
    const vk_wire_pl_t *wp = (const vk_wire_pl_t *)raw;
    if (!dl_ensure_pl(l, wp->pl_id)) return;
    if (l->pl_pool) (void)vk_id_pool_claim(l->pl_pool, wp->pl_id);
    vk_host_pl_t *pl = &l->host_pls[wp->pl_id];
    pl_release_dsls(l, pl);
    pl_free_push_dsls(pl);
    bs_mem_zero(NULL, pl, sizeof(*pl));
    pl->valid     = 1u;
    uint32_t sc   = (wp->set_count <= 8u) ? wp->set_count : 8u;
    pl->set_count = sc;
    for (uint32_t si = 0u; si < sc; si++) {
        uint32_t did = wp->dsl_ids[si];
        pl->dsl_ids[si] = did;
        if (did == 0u || did >= l->dsl_cap || !l->host_dsls[did].valid) continue;
        vk_desc_layout_dsl_retain(l, did);
        const vk_host_dsl_t *dsl = &l->host_dsls[did];
        if (dsl->flags & 1u) pl->argbuf_set_mask |= (1u << si);
        if (dsl->flags & 16u) pl->push_dsls[si] = pl_clone_push_dsl(dsl);
    }
    uint32_t next_ubo  = (pl->argbuf_set_mask != 0u) ? 12u : 4u;
    uint32_t next_ssbo = 16u, next_ovf = 32u, next_tex = 0u, next_smp = 0u, next_dyn = 0u;
    for (uint32_t si = 0u; si < sc; si++) {
        uint32_t did = wp->dsl_ids[si];
        if (did == 0u || did >= l->dsl_cap || !l->host_dsls[did].valid) continue;
        const vk_host_dsl_t *dsl = &l->host_dsls[did];
        if (dsl->flags & 1u) {
            pl_pack_argbuf_set(pl, si, dsl, &next_dyn);
            continue;
        }
        for (uint32_t di = 0u; di < dsl->decl_count; di++) {
            uint32_t b = dsl->decls[di].binding, t = dsl->decls[di].desc_type;
            int bsl = host_dsl_bl_slice(dsl, b);
            int is_b_img = (bsl >= 0);
            uint32_t cnt = (t == VK_DT_INLINE_UNIFORM_BLOCK || is_b_img ||
                            (t == VK_DT_SAMPLER && dsl->decls[di].count > 16u))
                             ? 1u : dsl->decls[di].count;
            if (cnt == 0u) cnt = 1u;
            int is_ubo  = (t == VK_DT_UNIFORM_BUFFER || t == VK_DT_UNIFORM_BUFFER_DYNAMIC || t == VK_DT_INLINE_UNIFORM_BLOCK);
            int is_ssbo = (t == VK_DT_STORAGE_BUFFER || t == VK_DT_STORAGE_BUFFER_DYNAMIC || t == VK_DT_ACCELERATION_STRUCTURE_KHR);
            int is_tex  = !is_b_img && vk_dt_is_texture(t);
            int is_smp  = (t == VK_DT_SAMPLER || t == VK_DT_COMBINED_IMAGE_SAMPLER);
            if (is_ubo && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
                uint32_t slot;
                if (next_ubo + cnt <= 16u)      { slot = next_ubo; next_ubo += cnt; }
                else if (next_ovf + cnt <= 160u){ slot = next_ovf; next_ovf += cnt; }
                else                            { slot = 159u; }
                pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                    .set = (uint8_t)si, .kind = 0u, .flags = 0u, .msl_idx = (uint16_t)slot, .aux = 0u, .binding = b
                };
            } else if (is_ssbo && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
                uint32_t slot;
                if (next_ssbo < 24u && next_ssbo + cnt <= 24u) { slot = next_ssbo; next_ssbo += cnt; }
                else if (pl->argbuf_set_mask == 0u && next_ssbo <= 26u && cnt == 1u) { slot = 26u; next_ssbo = 27u; }
                else if (next_ovf + cnt <= 160u) { slot = next_ovf; next_ovf += cnt; }
                else { slot = 159u; }
                pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                    .set = (uint8_t)si, .kind = 0u, .flags = 0u, .msl_idx = (uint16_t)slot, .aux = 0u, .binding = b
                };
            }
            if (is_b_img && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
                uint32_t slot = (next_tex < 32u) ? next_tex : 31u;
                pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                    .set = (uint8_t)si, .kind = 1u, .flags = P_VK_BIND_FLAG_BINDLESS,
                    .slice_id = (uint8_t)bsl, .msl_idx = (uint16_t)slot, .aux = 0u, .binding = b
                };
                next_tex += 1u;
            } else if (is_tex && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
                uint32_t slot = (next_tex < 32u) ? next_tex : 31u;
                pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                    .set = (uint8_t)si, .kind = 1u, .flags = 0u, .msl_idx = (uint16_t)slot, .aux = 0u, .binding = b
                };
                next_tex += cnt;
            }
            if (is_smp && pl->bind_map_count < P_VK_BIND_MAX_BIND_MAP) {
                uint32_t slot = (next_smp < 16u) ? next_smp : 15u;
                pl->bind_map[pl->bind_map_count++] = (p_vk_kit_spirv_bind_entry_t){
                    .set = (uint8_t)si, .kind = 2u, .flags = 0u, .msl_idx = (uint16_t)slot, .aux = 0u, .binding = b
                };
                next_smp += cnt;
            }
        }
    }
}

void vk_desc_layout_destroy_pl(vk_desc_layout_t *l, uint32_t pl_id) {
    if (!l || pl_id == 0u || pl_id >= VK_MAX_HOST_PL) return;
    if (l->host_pls && pl_id < l->pl_cap) {
        pl_release_dsls(l, &l->host_pls[pl_id]);
        pl_free_push_dsls(&l->host_pls[pl_id]);
        bs_mem_zero(NULL, &l->host_pls[pl_id], sizeof(l->host_pls[pl_id]));
    }
    if (l->pl_pool) vk_id_pool_free(l->pl_pool, pl_id);
}

int vk_desc_layout_get_pl_bind_map(const vk_desc_layout_t *l, uint32_t pl_id,
                                   uint32_t *out_argbuf_set_mask,
                                   p_vk_kit_spirv_bind_entry_t *out_map, uint32_t max_entries,
                                   uint32_t *out_count) {
    if (!l || !l->host_pls || pl_id == 0u || pl_id >= l->pl_cap || !l->host_pls[pl_id].valid) {
        return 0;
    }
    const vk_host_pl_t *hpl = &l->host_pls[pl_id];
    if (out_argbuf_set_mask) *out_argbuf_set_mask = hpl->argbuf_set_mask;
    uint32_t cnt = (hpl->bind_map_count <= max_entries) ? hpl->bind_map_count : max_entries;
    if (out_map && cnt > 0u) bs_mem_copy(NULL, out_map, (uint64_t)max_entries * sizeof(out_map[0]),
                                         hpl->bind_map, (uint64_t)cnt * sizeof(out_map[0]));
    if (out_count) *out_count = cnt;
    return 1;
}

int vk_desc_layout_pl_set_uses_argbuf(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx) {
    if (set_idx >= 8u) return 0;
    if (!l || !l->host_pls || pl_id == 0u || pl_id >= l->pl_cap || !l->host_pls[pl_id].valid) {
        return 1; /* When no PL is bound, defer to DSL argbuf flag */
    }
    return ((l->host_pls[pl_id].argbuf_set_mask & (1u << set_idx)) != 0u) ? 1 : 0;
}

uint32_t vk_desc_layout_pl_set_dyn_base(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx) {
    if (!l || !l->host_pls || pl_id == 0u || pl_id >= l->pl_cap || !l->host_pls[pl_id].valid || set_idx >= 8u) {
        return 0u;
    }
    return l->host_pls[pl_id].set_dyn_base[set_idx];
}

uint32_t vk_desc_layout_pl_lookup_msl(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx,
                                      uint32_t binding, uint32_t array_elem, uint32_t kind) {
    if (!l || !l->host_pls || pl_id == 0u || pl_id >= l->pl_cap || !l->host_pls[pl_id].valid) {
        return 0xFFFFFFFFu;
    }
    const vk_host_pl_t *pl = &l->host_pls[pl_id];
    for (uint32_t i = 0u; i < pl->bind_map_count; i++) {
        const p_vk_kit_spirv_bind_entry_t *e = &pl->bind_map[i];
        if (e->set == set_idx && e->binding == binding && e->kind == kind) {
            return (uint32_t)e->msl_idx + array_elem;
        }
    }
    return 0xFFFFFFFFu;
}

int vk_desc_layout_pl_get_push_dsl(const vk_desc_layout_t *l, uint32_t pl_id, uint32_t set_idx,
                                   vk_desc_dsl_view_t *out_view) {
    if (!l || !l->host_pls || pl_id == 0u || pl_id >= l->pl_cap ||
        !l->host_pls[pl_id].valid || set_idx >= 8u) {
        return 0;
    }
    const vk_host_pl_t *pl = &l->host_pls[pl_id];
    if (pl->push_dsls[set_idx]) {
        if (out_view) fill_dsl_view(pl->push_dsls[set_idx], out_view);
        return 1;
    }
    uint32_t did = pl->dsl_ids[set_idx];
    return vk_desc_layout_get_dsl(l, did, out_view);
}
