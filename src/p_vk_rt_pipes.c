/*
 * Blacksmith/patrons/patron_vk/src/p_vk_rt_pipes.c
 * Layer-2a opaque deep module owning Vulkan Ray Tracing AS GPU-ID mapping,
 * GPU instance translation, AS build/refit/copy/compact execution, and
 * VK_KHR_ray_tracing_pipeline lifecycle, SBT handles, and direct/indirect dispatch.
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_rt_pipes.h"
#include "p_vk_rt_serial.h"

#include "bs_forge_services_contract.h"
#include "bs_bellows_mem_ops.h"
#include "bs_nibbler.h"
#include "bs_smelter.h"
#include "bs_forge_binding_contract.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_resource_contract.h"
#include "p_vk_shader_sched.h"
#include "p_vk_descriptors.h"
#include "p_vk_internal.h"
#include "p_vk_id_pool.h"
#include "p_vk_kit_buffer.h"
#include "p_vk_kit_pipe.h"
#include "p_vk_abi_maps.h"
#include "p_vk_pass_hazards.h"
#include "p_vk_kit_sync.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>
#include <stdio.h>

typedef struct vk_rt_ring_state {
    vk_mem_gpu_ring_t ring;
    uint64_t          frame_n;
    uint32_t          buf_slot;
    uint32_t          buf_gen;
    uint32_t          init_slice;
} vk_rt_ring_state_t;

typedef struct vk_host_rt_pipe {
    uint8_t             valid;
    uint8_t             is_library;
    uint8_t             lib_present_bits; /* bit0:rint, bit1:rahit, bit2:live_rmiss, bit3:rcall */
    uint8_t             _pad;
    uint32_t            lib_ctx_need_mask;
    uint32_t            pipe_flags_rt;
    uint32_t            pl_id;
    uint32_t            max_rec;
    uint32_t            cpso_slot;
    uint32_t            cpso_gen;
    uint32_t            vft_slot;
    uint32_t            vft_gen;
    uint32_t            stage_count;
    uint32_t            group_count;
    uint32_t           *bin_slots;
    uint32_t           *bin_gens;
    uint32_t           *stage_mod_ids;
    uint8_t            *stage_types;
    uint8_t            *stage_noop;
    vk_wire_rt_group_t *groups;
    vk_rt_sbt_handle_t *handles;
} vk_host_rt_pipe_t;

struct p_vk_rt_pipes {
    p_vk_rt_pipes_deps_t d;
    bs_mem_t             *mem;

    vk_rt_ring_state_t    inst_ring;
    vk_rt_ring_state_t    env_ring;
    bs_buf_id             as_map_buf;
    bs_buf_id             inst_meta_buf;
    uint32_t              inst_meta_gen;
    uint32_t              inst_meta_cap;
    uint32_t              inst_meta_cursor;
    uint32_t              inst_meta_bank;
    bs_as_id             *as_ids;
    uint64_t             *as_gpu_ids;
    uint32_t             *as_gens;
    vk_rt_as_meta_t      *as_meta;
    p_vk_rt_serial_t     *serial;
    uint8_t               as_map_ready;
    uint8_t               as_map_dirty; /* Bitmask of dirty triple-buffered map slices (bits 0..2) */
    uint8_t               entry_lib_booted;
    uint8_t               ind_lib_booted;
    uint8_t               util_cpso_mask;
    uint8_t               _pad_boot[3];

    vk_id_pool_t         *bin_pool;
    vk_id_pool_t         *vft_pool;
    vk_id_pool_t         *cpso_pool;
    vk_id_pool_t         *rt_pso_pool;
    vk_id_pool_t         *as_pool;
    uint32_t             *bin_gens;
    uint32_t             *bin_refs;
    uint32_t             *vft_gens;
    uint32_t             *cpso_gens;
    vk_host_rt_pipe_t    *pipes;
    uint32_t              cur_vrt_id;
    uint32_t              cur_stack_size;
};

static const char *const kRtStageMetalEntries[6] = {
    "rgen_vk", "rchit_vk", "rmiss_vk", "rahit_vk", "rint_vk", "rcall_vk",
};

static struct bs_core_cmd_enc *rt_enc(const p_vk_rt_pipes_t *rt) {
    return (rt && rt->d.get_enc) ? rt->d.get_enc(rt->d.cb_ctx) : NULL;
}

static uint64_t rt_frame_n(const p_vk_rt_pipes_t *rt) {
    return (rt && rt->d.get_frame_n) ? rt->d.get_frame_n(rt->d.cb_ctx) : 0ull;
}

static void rt_set_buf_arg(const p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                           uint32_t bidx, bs_buf_id bid, uint32_t byte_off,
                           uint32_t dslot, uint32_t dgen) {
    if (!enc || !rt->d.frame || !rt->d.frame->enc_set_arg) return;
    bs_core_cmd_arg_ids_t a = { BS_CORE_ARG_BUFFER, bidx, byte_off, dslot, dgen, 0u, bid.raw };
    rt->d.frame->enc_set_arg(enc, &a);
}

static void rt_inline_bytes(const p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                            uint32_t binding, const void *data, uint32_t len) {
    if (enc && data && len > 0u && rt->d.frame && rt->d.frame->enc_set_inline_bytes) {
        rt->d.frame->enc_set_inline_bytes(enc, binding, data, len);
    }
}

static void rt_dispatch(const p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                        const bs_core_dispatch_t *dp) {
    if (!rt || !enc || !dp || !rt->d.pipes || !rt->d.frame || !rt->d.frame->enc_dispatch) return;
    uint32_t oob = 0u;
    bs_cpso_id cid = p_vk_kit_pipe_resolve_dispatch_cpso(rt->d.pipes, dp, &oob);
    rt->d.frame->enc_dispatch(enc, cid, oob, dp);
}

static void rt_destroy_core_slot(const p_vk_rt_pipes_t *rt, uint32_t kind,
                                 uint32_t slot, uint32_t gen, uint64_t retire_fn) {
    if (!rt || !rt->d.pipes || slot == 0u || gen == 0u) return;
    p_vk_kit_pipe_destroy_kind(rt->d.pipes, kind, slot, gen, retire_fn);
}

enum {
    RT_UTIL_CPSO_INST = 0u,
    RT_UTIL_CPSO_IND  = 1u,
    RT_UTIL_CPSO_IND2 = 2u,
    RT_UTIL_CPSO_AABB = 3u,
    RT_UTIL_CPSO_POS  = 4u,
};

static int rt_ensure_entry_lib(p_vk_rt_pipes_t *rt) {
    if (!rt || !rt->d.comp) return 0;
    if (!rt->entry_lib_booted) {
        if (p_vk_shader_sched_emit_util_lib(rt->d.comp, BS_SMELTER_UTIL_RT_ENTRY,
                                      VK_INT_RT_ENTRY_LIB_SLOT, 24u, 1) != BS_FORGE_OK) {
            return 0;
        }
        rt->entry_lib_booted = 1u;
    }
    return 1;
}

static int rt_ensure_util_cpso(p_vk_rt_pipes_t *rt, uint32_t kind) {
    typedef struct { uint32_t util_id, lib_slot, cpso_slot; const char *entry; } rt_util_spec_t;
    static const rt_util_spec_t kSpecs[5] = {
        { BS_SMELTER_UTIL_RT_INST_XFORM, VK_INT_RT_INST_LIB_SLOT, VK_INT_RT_INST_CPSO,     "cs_rt_inst_xform" },
        { 0u,                            VK_INT_RT_IND_LIB_SLOT,  VK_INT_RT_IND_CPSO,      "cs_rt_trace_ind"  },
        { 0u,                            VK_INT_RT_IND_LIB_SLOT,  VK_INT_RT_IND2_CPSO,     "cs_rt_trace_ind2" },
        { 0u,                            VK_INT_RT_IND_LIB_SLOT,  VK_INT_RT_AABB_PAD_CPSO, "cs_rt_aabb_pad"   },
        { 0u,                            VK_INT_RT_IND_LIB_SLOT,  VK_INT_RT_POS_PACK_CPSO, "cs_rt_pos_pack"   },
    };
    if (!rt || !rt->d.comp || kind >= 5u) return 0;
    uint8_t bit = (uint8_t)(1u << kind);
    if (rt->util_cpso_mask & bit) return 1;
    const rt_util_spec_t *sp = &kSpecs[kind];
    if (sp->util_id == 0u && !rt->ind_lib_booted) {
        if (p_vk_shader_sched_emit_util_lib(rt->d.comp, BS_SMELTER_UTIL_RT_IND,
                                            VK_INT_RT_IND_LIB_SLOT, 24u, 1) != BS_FORGE_OK) {
            return 0;
        }
        rt->ind_lib_booted = 1u;
    }
    if (p_vk_shader_sched_boot_util_cpso(rt->d.comp, sp->util_id, sp->lib_slot,
                                         sp->cpso_slot, sp->entry, 1) != 0) {
        return 0;
    }
    rt->util_cpso_mask |= bit;
    return 1;
}

static int rt_ring_alloc(p_vk_rt_pipes_t *rt, vk_rt_ring_state_t *rs,
                         uint32_t need_bytes, uint32_t *out_off) {
    if (!rt || !rt->d.mm || !rs || need_bytes == 0u || !out_off) return 0;
    uint64_t fn = rt_frame_n(rt);
    if (rs->buf_gen != 0u) {
        if (fn != rs->frame_n) {
            (void)p_vk_kit_buffer_ring_reset_frame(&rs->ring, (uint32_t)(fn % 3ull));
            rs->frame_n = fn;
        }
        if (p_vk_kit_buffer_ring_alloc(&rs->ring, need_bytes, 256u, out_off) == BS_CORE_OK) {
            return 1;
        }
    }
    uint32_t min_slice = (need_bytes >= (4u * 1024u * 1024u))
                             ? ((need_bytes + 4095u) & ~4095u)
                             : ((need_bytes * 2u + 4095u) & ~4095u);
    uint32_t slice = rs->ring.slice_bytes ? (rs->ring.slice_bytes * 2u) : rs->init_slice;
    if (slice < min_slice) slice = min_slice;
    uint32_t old_gen = rs->buf_gen;
    uint32_t new_gen = old_gen + 1u;
    uint64_t retire  = (old_gen != 0u) ? (fn + VK_RETIRE_FRAME_MARGIN) : 0ull;
    if (p_vk_kit_buffer_ring_init(rt->d.mm, &rs->ring, rs->buf_slot, new_gen,
                             3u, slice, 0u, retire) != BS_CORE_OK) {
        return 0;
    }
    rs->buf_gen = new_gen;
    rs->frame_n = fn;
    (void)p_vk_kit_buffer_ring_reset_frame(&rs->ring, (uint32_t)(fn % 3ull));
    return (p_vk_kit_buffer_ring_alloc(&rs->ring, need_bytes, 256u, out_off) == BS_CORE_OK);
}

static void rt_release_pipe_entry(p_vk_rt_pipes_t *rt, vk_host_rt_pipe_t *p, uint64_t retire_fn) {
    if (!rt || !p || !p->valid) return;
    if (p->vft_slot != 0u) {
        rt_destroy_core_slot(rt, BS_CORE_SLOT_VIS_FUNC_TABLE, p->vft_slot, p->vft_gen, retire_fn);
        vk_id_pool_free(rt->vft_pool, p->vft_slot);
    }
    if (p->cpso_slot != 0u) {
        rt_destroy_core_slot(rt, BS_CORE_SLOT_COMPUTE_PSO, p->cpso_slot, p->cpso_gen, retire_fn);
        vk_id_pool_free(rt->cpso_pool, p->cpso_slot);
    }
    if (p->bin_slots && p->bin_gens && rt->bin_refs) {
        for (uint32_t i = 0u; i < p->stage_count; i++) {
            uint32_t bs = p->bin_slots[i];
            if (bs != 0u && bs < P_VK_SLOT_BINFUNC_CAP && rt->bin_refs[bs] > 0u) {
                if (--rt->bin_refs[bs] == 0u) {
                    rt_destroy_core_slot(rt, BS_CORE_SLOT_BINARY_FUNC, bs, p->bin_gens[i], retire_fn);
                    vk_id_pool_free(rt->bin_pool, bs);
                }
            }
        }
    }
    bs_mem_host_free(rt->mem, p->bin_slots);
    bs_mem_host_free(rt->mem, p->bin_gens);
    bs_mem_host_free(rt->mem, p->stage_mod_ids);
    bs_mem_host_free(rt->mem, p->stage_types);
    bs_mem_host_free(rt->mem, p->stage_noop);
    bs_mem_host_free(rt->mem, p->groups);
    bs_mem_host_free(rt->mem, p->handles);
    (void)bs_mem_zero(rt->mem, p, sizeof(*p));
}

p_vk_rt_pipes_t *p_vk_rt_pipes_create(const p_vk_rt_pipes_deps_t *deps) {
    if (!deps) return NULL;
    bs_mem_t *mem = NULL;
    p_vk_rt_pipes_t *rt = (p_vk_rt_pipes_t *)bs_mem_host_calloc(mem, 1u, sizeof(*rt));
    if (!rt) return NULL;
    rt->mem                  = mem;
    rt->d                    = *deps;
    rt->inst_ring.buf_slot   = VK_INT_RT_INST_BUF;
    rt->inst_ring.init_slice = 256u * 1024u;
    rt->env_ring.buf_slot    = VK_INT_RT_ENV_RING_BUF;
    rt->env_ring.init_slice  = 256u * 1024u;
    vk_id_pool_cfg_t bin_cfg  = { P_VK_SLOT_RT_BIN_BASE, P_VK_SLOT_RT_BIN_MAX + 1u, P_VK_SLOT_RT_BIN_MAX + 1u, 0u, 0u };
    vk_id_pool_cfg_t vft_cfg  = { P_VK_SLOT_RT_VFT_BASE, P_VK_SLOT_RT_VFT_MAX + 1u, P_VK_SLOT_RT_VFT_MAX + 1u, 0u, 0u };
    vk_id_pool_cfg_t cpso_cfg = { VK_INT_RT_CPSO_BASE,    VK_INT_RT_CPSO_MAX + 1u,    VK_INT_RT_CPSO_MAX + 1u,    0u, 0u };
    vk_id_pool_cfg_t rpso_cfg = { 1u, VK_MAX_HOST_RT_PSO, VK_MAX_HOST_RT_PSO, 0u, 0u };
    vk_id_pool_cfg_t as_cfg   = { 1u, VK_INT_RT_AS_MAP_SLOTS, VK_INT_RT_AS_MAP_SLOTS, 0u, 0u };
    rt->bin_pool    = vk_id_pool_create(&bin_cfg);
    rt->vft_pool    = vk_id_pool_create(&vft_cfg);
    rt->cpso_pool   = vk_id_pool_create(&cpso_cfg);
    rt->rt_pso_pool = vk_id_pool_create(&rpso_cfg);
    rt->as_pool     = vk_id_pool_create_gen(&as_cfg);
    rt->bin_gens  = (uint32_t *)bs_mem_host_calloc(mem, P_VK_SLOT_BINFUNC_CAP, sizeof(uint32_t));
    rt->bin_refs  = (uint32_t *)bs_mem_host_calloc(mem, P_VK_SLOT_BINFUNC_CAP, sizeof(uint32_t));
    rt->vft_gens  = (uint32_t *)bs_mem_host_calloc(mem, P_VK_SLOT_VFT_CAP, sizeof(uint32_t));
    rt->cpso_gens = (uint32_t *)bs_mem_host_calloc(mem, VK_INT_RT_CPSO_MAX + 1u, sizeof(uint32_t));
    rt->pipes     = (vk_host_rt_pipe_t *)bs_mem_host_calloc(mem, VK_MAX_HOST_RT_PSO, sizeof(vk_host_rt_pipe_t));
    rt->serial    = p_vk_rt_serial_create(mem);
    if (!rt->bin_pool || !rt->vft_pool || !rt->cpso_pool || !rt->rt_pso_pool || !rt->as_pool || !rt->serial ||
        !rt->bin_gens || !rt->bin_refs || !rt->vft_gens || !rt->cpso_gens || !rt->pipes) {
        p_vk_rt_pipes_destroy(rt);
        return NULL;
    }
    return rt;
}

void p_vk_rt_pipes_destroy(p_vk_rt_pipes_t *rt) {
    if (!rt) return;
    bs_mem_t *mem = rt->mem;
    if (rt->as_meta) {
        for (uint32_t i = 1u; i < VK_INT_RT_AS_MAP_SLOTS; i++) {
            bs_mem_host_free(mem, rt->as_meta[i].tlas_insts);
            rt->as_meta[i].tlas_insts = NULL;
        }
    }
    p_vk_rt_serial_destroy(rt->serial, rt->d.res_svc);
    rt->serial = NULL;
    if (rt->as_ids && rt->d.res_svc && rt->d.res_svc->vt && rt->d.res_svc->vt->destroy_as) {
        for (uint32_t i = 1u; i < VK_INT_RT_AS_MAP_SLOTS; i++) {
            if (BS_AS_ID_IS_VALID(rt->as_ids[i])) {
                rt->d.res_svc->vt->destroy_as(rt->d.res_svc->res, rt->as_ids[i], 0ull);
                rt->as_ids[i] = (bs_as_id){ 0ull };
                if (rt->as_gpu_ids) rt->as_gpu_ids[i] = 0ull;
            }
        }
    }
    bs_mem_host_free(mem, rt->as_ids);
    bs_mem_host_free(mem, rt->as_gpu_ids);
    bs_mem_host_free(mem, rt->as_gens);
    bs_mem_host_free(mem, rt->as_meta);
    if (rt->pipes) {
        for (uint32_t i = 1u; i < VK_MAX_HOST_RT_PSO; i++) {
            rt_release_pipe_entry(rt, &rt->pipes[i], 0ull);
        }
        bs_mem_host_free(mem, rt->pipes);
    }
    if (rt->env_ring.buf_gen != 0u && rt->d.mm) {
        p_vk_kit_buffer_ring_destroy(rt->d.mm, &rt->env_ring.ring, 0ull);
        rt->env_ring.buf_gen = 0u;
    }
    if (rt->inst_ring.buf_gen != 0u && rt->d.mm) {
        p_vk_kit_buffer_ring_destroy(rt->d.mm, &rt->inst_ring.ring, 0ull);
        rt->inst_ring.buf_gen = 0u;
    }
    if (rt->as_map_ready && rt->d.mm) {
        p_vk_kit_buffer_buf_destroy_internal(rt->d.mm, VK_INT_RT_AS_MAP_BUF, 1u, 0ull);
        rt->as_map_buf   = (bs_buf_id){ 0ull };
        rt->as_map_ready = 0u;
    }
    if (BS_BUF_ID_IS_VALID(rt->inst_meta_buf) && rt->d.mm) {
        p_vk_kit_buffer_buf_destroy_internal(rt->d.mm, VK_INT_RT_INST_META_BUF + rt->inst_meta_bank,
                                             rt->inst_meta_gen, 0ull);
        rt->inst_meta_buf = (bs_buf_id){ 0ull };
        rt->inst_meta_cap = rt->inst_meta_cursor = 0u;
    }
    vk_id_pool_destroy(rt->bin_pool);
    vk_id_pool_destroy(rt->vft_pool);
    vk_id_pool_destroy(rt->cpso_pool);
    vk_id_pool_destroy(rt->rt_pso_pool);
    vk_id_pool_destroy(rt->as_pool);
    bs_mem_host_free(mem, rt->bin_gens);
    bs_mem_host_free(mem, rt->bin_refs);
    bs_mem_host_free(mem, rt->vft_gens);
    bs_mem_host_free(mem, rt->cpso_gens);
    bs_mem_host_free(mem, rt);
}

/* ============================================================================
 * Acceleration Structure Option A Handle + GPU-ID Mapping & Build Execution
 * ============================================================================ */

static uint64_t rt_align256(uint64_t v) {
    return (v + 255ull) & ~255ull;
}

static int rt_ensure_as_tables(p_vk_rt_pipes_t *rt) {
    if (!rt) return 0;
    if (rt->as_ids) return 1;
    bs_as_id        *ids  = (bs_as_id *)bs_mem_host_calloc(rt->mem, VK_INT_RT_AS_MAP_SLOTS, sizeof(*ids));
    uint64_t        *gids = (uint64_t *)bs_mem_host_calloc(rt->mem, VK_INT_RT_AS_MAP_SLOTS, sizeof(*gids));
    uint32_t        *gens = (uint32_t *)bs_mem_host_calloc(rt->mem, VK_INT_RT_AS_MAP_SLOTS, sizeof(*gens));
    vk_rt_as_meta_t *meta = (vk_rt_as_meta_t *)bs_mem_host_calloc(rt->mem, VK_INT_RT_AS_MAP_SLOTS, sizeof(*meta));
    if (!ids || !gids || !gens || !meta) {
        bs_mem_host_free(rt->mem, ids);
        bs_mem_host_free(rt->mem, gids);
        bs_mem_host_free(rt->mem, gens);
        bs_mem_host_free(rt->mem, meta);
        return 0;
    }
    rt->as_gpu_ids = gids;
    rt->as_gens    = gens;
    rt->as_meta    = meta;
    __atomic_store_n(&rt->as_ids, ids, __ATOMIC_RELEASE);
    return 1;
}

static void rt_meta_clear(p_vk_rt_pipes_t *rt, uint32_t slot) {
    if (!rt || !rt->as_meta || slot == 0u || slot >= VK_INT_RT_AS_MAP_SLOTS) return;
    vk_rt_as_meta_t *m = &rt->as_meta[slot];
    if (m->meta_cap > 0u && m->meta_base + m->meta_cap == rt->inst_meta_cursor) {
        rt->inst_meta_cursor = m->meta_base;
    }
    bs_mem_host_free(rt->mem, m->tlas_insts);
    (void)bs_mem_zero(rt->mem, m, sizeof(*m));
}

uint32_t p_vk_rt_pipes_alloc_as_id(p_vk_rt_pipes_t *rt, uint32_t *out_gen) {
    if (out_gen) *out_gen = 0u;
    if (!rt || !rt->as_pool) return 0u;
    return vk_id_pool_alloc_gen(rt->as_pool, NULL, NULL, out_gen);
}

void p_vk_rt_pipes_free_as_id(p_vk_rt_pipes_t *rt, uint32_t slot, uint32_t gen) {
    if (!rt || !rt->as_pool) return;
    vk_id_pool_free_gen(rt->as_pool, slot, gen);
}

void p_vk_rt_pipes_set_as(p_vk_rt_pipes_t *rt, uint32_t slot, uint32_t gen,
                           bs_as_id as_id, uint64_t gpu_id,
                           uint64_t byte_size, uint8_t is_tlas_hint) {
    if (!rt || slot == 0u || slot >= VK_INT_RT_AS_MAP_SLOTS) return;
    if (BS_AS_ID_IS_VALID(as_id) || gpu_id != 0ull) {
        if (!rt_ensure_as_tables(rt)) return;
        if (rt->as_pool) (void)vk_id_pool_claim(rt->as_pool, slot);
        if (gen != 0u && gen < rt->as_gens[slot]) return;
        rt_meta_clear(rt, slot);
        rt->as_gens[slot]              = gen ? gen : 1u;
        rt->as_ids[slot]               = as_id;
        rt->as_gpu_ids[slot]           = gpu_id;
        rt->as_meta[slot].as_byte_size = byte_size ? byte_size : 4096ull;
        rt->as_meta[slot].is_tlas      = is_tlas_hint ? 1u : 0u;
    } else {
        if (!rt->as_ids) return;
        if (gen != 0u && rt->as_gens[slot] != 0u && gen != rt->as_gens[slot]) return;
        rt_meta_clear(rt, slot);
        rt->as_ids[slot]     = (bs_as_id){ 0ull };
        rt->as_gpu_ids[slot] = 0ull;
    }
    rt->as_map_dirty = 0x7u;
}

bs_as_id p_vk_rt_pipes_resolve_as(const p_vk_rt_pipes_t *rt, uint32_t slot, uint32_t gen) {
    if (!rt || slot == 0u || slot >= VK_INT_RT_AS_MAP_SLOTS) return (bs_as_id){ 0ull };
    const bs_as_id *ids = __atomic_load_n(&rt->as_ids, __ATOMIC_ACQUIRE);
    if (!ids || !BS_AS_ID_IS_VALID(ids[slot])) return (bs_as_id){ 0ull };
    if (gen != 0u && rt->as_gens[slot] != gen) return (bs_as_id){ 0ull };
    return ids[slot];
}

static bs_buf_id rt_pack_buf_id(p_vk_kit_buffer_t *mm, uint32_t slot, uint32_t gen, uint32_t *io_off) {
    if (slot == 0u || !mm) return (bs_buf_id){ 0ull };
    uint32_t boff = 0u;
    bs_buf_id bid = p_vk_kit_buffer_resolve_buf(mm, slot, gen ? gen : 1u, &boff);
    if (io_off) *io_off += boff;
    return bid;
}

static void rt_pack_geom_ids(p_vk_kit_buffer_t *mm, const bs_core_rt_tri_geom_t *src,
                             bs_core_rt_geom_ids_t *dst, int pos_fetch) {
    (void)bs_mem_zero(NULL, dst, sizeof(*dst));
    dst->vb_offset      = src->vb_offset;
    dst->vb_id          = rt_pack_buf_id(mm, src->vb_slot, src->vb_gen, &dst->vb_offset);
    dst->vb_stride      = src->vb_stride;
    dst->ib_offset      = src->ib_offset;
    dst->ib_id          = rt_pack_buf_id(mm, src->ib_slot, src->ib_gen, &dst->ib_offset);
    dst->index_type     = src->index_type;
    dst->triangle_count = src->triangle_count;
    dst->opaque         = src->opaque;
    dst->geom_type      = src->geom_type;
    dst->vertex_format  = src->vertex_format;
    dst->xform_offset   = src->xform_offset;
    dst->xform_id       = rt_pack_buf_id(mm, src->xform_slot, src->xform_gen, &dst->xform_offset);
    dst->max_vertex     = src->max_vertex;
    if (pos_fetch && src->geom_type == BS_CORE_RT_GEOM_TRIANGLES) {
        dst->prim_data_elem_size = 48u;
        dst->prim_data_stride    = 48u;
    }
}

static void rt_pack_build_ids(p_vk_kit_buffer_t *mm, const bs_core_rt_build_desc_t *src,
                              bs_core_rt_build_ids_t *dst, bs_core_rt_geom_ids_t *ext_ids_or_null) {
    if (!src || !dst) return;
    (void)bs_mem_zero(NULL, dst, sizeof(*dst));
    dst->is_tlas     = src->is_tlas;
    dst->usage_flags = src->usage_flags;
    dst->geom_count  = src->geom_count;
    dst->inst_count  = src->inst_count;
    dst->reserved    = src->reserved;
    if (src->is_tlas) {
        dst->inst_buf_offset = src->inst_buf_offset;
        dst->inst_buf_id     = rt_pack_buf_id(mm, src->inst_buf_slot, src->inst_buf_gen, &dst->inst_buf_offset);
        return;
    }
    int pos_fetch = ((src->reserved & VK_RT_BUILD_FLAG_ALLOW_DATA_ACCESS) != 0u);
    if (src->geoms_ptr && ext_ids_or_null && src->geom_count > BS_CORE_RT_MAX_GEOMS) {
        uint32_t gc = (src->geom_count <= BS_CORE_RT_MAX_EXT_GEOMS) ? src->geom_count : BS_CORE_RT_MAX_EXT_GEOMS;
        dst->geom_count = gc;
        for (uint32_t i = 0u; i < gc; i++) rt_pack_geom_ids(mm, &src->geoms_ptr[i], &ext_ids_or_null[i], pos_fetch);
        dst->geoms_ptr = ext_ids_or_null;
        return;
    }
    uint32_t gc = (src->geom_count <= BS_CORE_RT_MAX_GEOMS) ? src->geom_count : BS_CORE_RT_MAX_GEOMS;
    dst->geom_count = gc;
    for (uint32_t i = 0u; i < gc; i++) rt_pack_geom_ids(mm, &src->geoms[i], &dst->geoms[i], pos_fetch);
}

void p_vk_rt_pipes_resolve_build_ids(const p_vk_rt_pipes_t *rt,
                                      const bs_core_rt_build_desc_t *src,
                                      bs_core_rt_build_ids_t *dst,
                                      bs_core_rt_geom_ids_t *ext_geoms_or_null) {
    if (!rt) return;
    rt_pack_build_ids(rt->d.mm, src, dst, ext_geoms_or_null);
}

static int rt_sync_as_map(p_vk_rt_pipes_t *rt, uint32_t *out_map_off) {
    if (!rt || !rt->d.mm || !out_map_off) return 0;
    if (!rt->as_map_ready) {
        bs_buf_id bid = p_vk_kit_buffer_buf_create_internal(rt->d.mm, VK_INT_RT_AS_MAP_BUF, 1u,
                                                       3u * VK_INT_RT_AS_MAP_BYTES, NULL, 0u, 0ull);
        if (!BS_BUF_ID_IS_VALID(bid)) return 0;
        rt->as_map_buf   = bid;
        rt->as_map_ready = 1u;
        rt->as_map_dirty = 0x7u;
    }
    uint32_t slice = (uint32_t)(rt_frame_n(rt) % 3ull);
    uint32_t off   = slice * VK_INT_RT_AS_MAP_BYTES;
    uint8_t  bit   = (uint8_t)(1u << slice);
    if (rt->as_map_dirty & bit) {
        uint8_t *p = (uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(rt->d.mm, rt->as_map_buf, NULL);
        if (!p) return 0;
        if (rt->as_gpu_ids) {
            (void)bs_mem_copy(rt->mem, p + off, VK_INT_RT_AS_MAP_BYTES,
                              rt->as_gpu_ids, VK_INT_RT_AS_MAP_BYTES);
        } else {
            (void)bs_mem_zero(rt->mem, p + off, VK_INT_RT_AS_MAP_BYTES);
        }
        rt->as_map_dirty &= (uint8_t)~bit;
    }
    *out_map_off = off;
    return 1;
}

static int rt_alloc_inst_meta(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                              uint32_t dst_slot, uint32_t count, uint32_t *out_base) {
    if (!rt || !rt->d.mm || count == 0u || !out_base) return 0;
    vk_rt_as_meta_t *dm = (rt->as_meta && dst_slot > 0u && dst_slot < VK_INT_RT_AS_MAP_SLOTS)
                              ? &rt->as_meta[dst_slot] : NULL;
    if (dm && dm->meta_cap >= count && BS_BUF_ID_IS_VALID(rt->inst_meta_buf)) {
        *out_base = dm->meta_base;
        return 1;
    }
    uint64_t need = (uint64_t)rt->inst_meta_cursor + (uint64_t)count;
    if (need > 0x7FFFFFFFull) return 0;
    if (!BS_BUF_ID_IS_VALID(rt->inst_meta_buf) || need > (uint64_t)rt->inst_meta_cap) {
        uint64_t ncap = rt->inst_meta_cap ? ((uint64_t)rt->inst_meta_cap * 2ull) : 262144ull;
        while (ncap < need) ncap *= 2ull;
        if (ncap > 0x7FFFFFFFull) ncap = need;
        uint32_t old_bank = rt->inst_meta_bank;
        uint32_t new_bank = BS_BUF_ID_IS_VALID(rt->inst_meta_buf) ? (old_bank ^ 1u) : 0u;
        uint32_t old_gen  = rt->inst_meta_gen;
        uint32_t new_gen  = old_gen + 1u;
        bs_buf_id old_buf = rt->inst_meta_buf;
        bs_buf_id new_buf = p_vk_kit_buffer_buf_create_internal(
            rt->d.mm, VK_INT_RT_INST_META_BUF + new_bank, new_gen, ncap * 8ull, NULL, 0u, 0ull);
        if (!BS_BUF_ID_IS_VALID(new_buf)) return 0;
        if (BS_BUF_ID_IS_VALID(old_buf)) {
            if (rt->inst_meta_cursor > 0u && enc && rt->d.rg && rt->d.frame) {
                rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_BLIT_BIT);
                bs_core_blit_copy_t bc;
                (void)bs_mem_zero(rt->mem, &bc, sizeof(bc));
                bc.src_slot  = VK_INT_RT_INST_META_BUF + old_bank;
                bc.src_gen   = old_gen;
                bc.dst_slot  = VK_INT_RT_INST_META_BUF + new_bank;
                bc.dst_gen   = new_gen;
                bc.byte_size = rt->inst_meta_cursor * 8u;
                (void)vk_mtl_emit_blit(rt->d.frame, rt->d.rg, NULL, NULL, enc, &bc, old_buf, new_buf);
                rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_BLIT_BIT, BS_CORE_STAGE_DISPATCH_BIT);
            }
            p_vk_kit_buffer_buf_destroy_internal(rt->d.mm, VK_INT_RT_INST_META_BUF + old_bank, old_gen,
                                                 rt_frame_n(rt) + VK_RETIRE_FRAME_MARGIN);
        }
        rt->inst_meta_buf  = new_buf;
        rt->inst_meta_bank = new_bank;
        rt->inst_meta_gen  = new_gen;
        rt->inst_meta_cap  = (uint32_t)ncap;
        if (rt->d.desc) {
            (void)p_vk_descriptors_set_bda_internal(rt->d.desc, BS_BDA_RT_INST_META_SLOT, new_buf, 0u);
        }
    }
    uint32_t base = rt->inst_meta_cursor;
    rt->inst_meta_cursor += count;
    if (dm) { dm->meta_base = base; dm->meta_cap = count; }
    *out_base = base;
    return 1;
}

static int rt_translate_vk_instances(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                     uint32_t dst_slot, const bs_core_rt_build_desc_t *in_bd,
                                     bs_core_rt_build_ids_t *bd) {
    if (!bd->is_tlas || (bd->reserved & VK_RT_BUILD_FLAG_VK_INSTANCES) == 0u || bd->inst_count == 0u) {
        return 1;
    }
    uint64_t need_bytes64 = (uint64_t)bd->inst_count * (uint64_t)BS_CORE_RT_MTL_INSTANCE_STRIDE;
    uint32_t need_bytes   = (need_bytes64 > 0xFFFFFFFFull) ? 0u : (uint32_t)need_bytes64;
    uint32_t ring_off = 0u, map_off = 0u, meta_base = 0u;
    if (!BS_BUF_ID_IS_VALID(bd->inst_buf_id) || !rt->d.mm || !enc ||
        !rt->d.pipes || !rt->d.frame || !rt->d.frame->enc_dispatch ||
        need_bytes == 0u || !rt_ensure_util_cpso(rt, RT_UTIL_CPSO_INST) ||
        !rt_sync_as_map(rt, &map_off) ||
        !rt_alloc_inst_meta(rt, enc, dst_slot, bd->inst_count, &meta_base) ||
        !rt_ring_alloc(rt, &rt->inst_ring, need_bytes, &ring_off)) {
        bs_nibbler_fault(rt->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "rt_fallback_or_err", __func__,
                         in_bd ? in_bd->inst_buf_slot : 0u, in_bd ? in_bd->inst_buf_gen : 0u,
                         BS_NIB_FMT_U32, "inst_count", bd->inst_count);
        return 0;
    }
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc,
                                    BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_DISPATCH_BIT);
    }
    uint32_t is_ptr_arr = (bd->reserved & VK_RT_BUILD_FLAG_PTR_ARRAY) ? 1u : 0u;
    if (rt->d.desc) p_vk_descriptors_flush_bda(rt->d.desc);
    rt_set_buf_arg(rt, enc, 19u, bd->inst_buf_id, bd->inst_buf_offset,
                   in_bd ? in_bd->inst_buf_slot : 0u, (in_bd && in_bd->inst_buf_gen) ? in_bd->inst_buf_gen : 1u);
    rt_set_buf_arg(rt, enc, 20u, rt->as_map_buf, map_off, VK_INT_RT_AS_MAP_BUF, 1u);
    rt_set_buf_arg(rt, enc, 21u, rt->inst_ring.ring.buf_id, ring_off, VK_INT_RT_INST_BUF, rt->inst_ring.buf_gen);
    if (!rt->d.desc || !p_vk_descriptors_bind_bda_table(rt->d.desc, enc, 23u)) {
        rt_set_buf_arg(rt, enc, 23u, rt->as_map_buf, 0u, VK_INT_RT_AS_MAP_BUF, 1u);
    }
    rt_set_buf_arg(rt, enc, 24u, rt->inst_meta_buf, 0u, VK_INT_RT_INST_META_BUF + rt->inst_meta_bank, rt->inst_meta_gen);
    uint32_t pc[6] = {
        bd->inst_count, VK_INT_RT_AS_MAP_SLOTS,
        (uint32_t)(VK_RT_AS_ADDR_BASE & 0xFFFFFFFFull),
        (uint32_t)(VK_RT_AS_ADDR_BASE >> 32),
        is_ptr_arr, meta_base
    };
    rt_inline_bytes(rt, enc, 22u, pc, (uint32_t)sizeof(pc));
    bs_core_dispatch_t dp = {
        VK_INT_RT_INST_CPSO, 1u, (bd->inst_count + 63u) / 64u, 1u, 1u, 64u, 1u, 1u
    };
    rt_dispatch(rt, enc, &dp);
    if (rt->d.desc) (void)p_vk_descriptors_bind_bda_table(rt->d.desc, enc, VK_MTL_BDA_TBL_BUF_IDX);
    if (rt->d.on_comp_dirty) rt->d.on_comp_dirty(rt->d.cb_ctx);
    vk_pass_hazards_mark_global_dirty(rt->d.hazards);
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT,
                                    BS_CORE_STAGE_ACCEL_STRUCT_BIT | BS_CORE_STAGE_DISPATCH_BIT |
                                    BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
    }
    bd->inst_buf_id     = rt->inst_ring.ring.buf_id;
    bd->inst_buf_offset = ring_off;
    bd->reserved &= ~(VK_RT_BUILD_FLAG_VK_INSTANCES | VK_RT_BUILD_FLAG_PTR_ARRAY);
    return 1;
}

static void rt_align_blas_vbs(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                              const bs_core_rt_build_desc_t *in_bd,
                              bs_core_rt_build_ids_t *bd, bs_core_rt_geom_ids_t *ext_ids) {
    if (!rt || !enc || !in_bd || !bd || bd->is_tlas || bd->geom_count == 0u || !rt->d.rg || !rt->d.mm) return;
    const bs_core_rt_tri_geom_t *ig = in_bd->geoms_ptr ? in_bd->geoms_ptr : in_bd->geoms;
    bs_core_rt_geom_ids_t       *og = ext_ids ? ext_ids : bd->geoms;
    int copied = 0;
    for (uint32_t i = 0u; i < bd->geom_count; i++) {
        bs_core_rt_geom_ids_t *g = &og[i];
        if (g->geom_type != BS_CORE_RT_GEOM_TRIANGLES || !BS_BUF_ID_IS_VALID(g->vb_id) ||
            g->triangle_count == 0u || (g->vb_offset & 3u) == 0u) {
            continue;
        }
        uint32_t stride  = g->vb_stride ? g->vb_stride : 12u;
        uint32_t vtx_cnt = g->max_vertex ? g->max_vertex : (g->triangle_count * 3u);
        uint64_t want    = (uint64_t)vtx_cnt * (uint64_t)stride;
        uint64_t avail   = p_vk_kit_buffer_avail_bytes(rt->d.mm, ig[i].vb_slot, ig[i].vb_offset, UINT64_MAX);
        if (avail < UINT64_MAX && want > avail) want = avail;
        uint32_t ring_off = 0u;
        if (want == 0ull || want > 0xFFFFFFFFull || !rt_ring_alloc(rt, &rt->inst_ring, (uint32_t)want, &ring_off)) {
            continue;
        }
        if (!copied) {
            rt->d.frame->emit_stage_barrier(rt->d.rg, enc,
                                        BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                        BS_CORE_STAGE_BLIT_BIT);
        }
        bs_core_blit_copy_t bc;
        (void)bs_mem_zero(rt->mem, &bc, sizeof(bc));
        bc.src_slot   = ig[i].vb_slot;
        bc.src_gen    = ig[i].vb_gen ? ig[i].vb_gen : 1u;
        bc.dst_slot   = VK_INT_RT_INST_BUF;
        bc.dst_gen    = rt->inst_ring.buf_gen;
        bc.src_offset = g->vb_offset;
        bc.dst_offset = ring_off;
        bc.byte_size  = (uint32_t)want;
        (void)vk_mtl_emit_blit(rt->d.frame, rt->d.rg, NULL, NULL, enc, &bc, g->vb_id, rt->inst_ring.ring.buf_id);
        g->vb_id     = rt->inst_ring.ring.buf_id;
        g->vb_offset = ring_off;
        copied = 1;
    }
    if (copied) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_BLIT_BIT, BS_CORE_STAGE_ACCEL_STRUCT_BIT);
    }
}

static int rt_blas_prep_begin(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                              const bs_core_rt_geom_ids_t *og, uint32_t gc,
                              uint32_t want_type, uint64_t elem_bytes, uint32_t util_kind,
                              uint32_t *out_base) {
    if (!rt || !enc || !og || gc == 0u || !rt->d.mm || !rt->d.pipes ||
        !rt->d.frame || !rt->d.frame->enc_dispatch) {
        return 0;
    }
    uint64_t total = 0ull;
    for (uint32_t i = 0u; i < gc; i++) {
        if (og[i].geom_type == want_type && BS_BUF_ID_IS_VALID(og[i].vb_id) && og[i].triangle_count > 0u) {
            total += rt_align256((uint64_t)og[i].triangle_count * elem_bytes);
        }
    }
    if (total == 0ull || total > 0xFFFFFFFFull || !rt_ensure_util_cpso(rt, util_kind) ||
        !rt_ring_alloc(rt, &rt->inst_ring, (uint32_t)total, out_base)) {
        return 0;
    }
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc,
                                        BS_CORE_STAGE_VERTEX_BIT | BS_CORE_STAGE_FRAGMENT_BIT |
                                        BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                        BS_CORE_STAGE_DISPATCH_BIT);
    }
    return 1;
}

static void rt_blas_prep_end(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc) {
    if (rt->d.on_comp_dirty) rt->d.on_comp_dirty(rt->d.cb_ctx);
    vk_pass_hazards_mark_global_dirty(rt->d.hazards);
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_ACCEL_STRUCT_BIT);
    }
}

static void rt_pad_blas_aabbs(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                              const bs_core_rt_build_desc_t *in_bd,
                              bs_core_rt_build_ids_t *bd, bs_core_rt_geom_ids_t *ext_ids) {
    if (!in_bd || !bd || bd->is_tlas) return;
    const bs_core_rt_tri_geom_t *ig = in_bd->geoms_ptr ? in_bd->geoms_ptr : in_bd->geoms;
    bs_core_rt_geom_ids_t       *og = ext_ids ? ext_ids : bd->geoms;
    uint32_t cur_off = 0u;
    if (!rt_blas_prep_begin(rt, enc, og, bd->geom_count, BS_CORE_RT_GEOM_AABBS, 24ull, RT_UTIL_CPSO_AABB, &cur_off)) {
        return;
    }
    for (uint32_t i = 0u; i < bd->geom_count; i++) {
        bs_core_rt_geom_ids_t *g = &og[i];
        if (g->geom_type != BS_CORE_RT_GEOM_AABBS || !BS_BUF_ID_IS_VALID(g->vb_id) || g->triangle_count == 0u) continue;
        uint32_t stride = (g->vb_stride >= 24u) ? g->vb_stride : 24u;
        rt_set_buf_arg(rt, enc, 19u, g->vb_id, g->vb_offset, ig[i].vb_slot, ig[i].vb_gen ? ig[i].vb_gen : 1u);
        rt_set_buf_arg(rt, enc, 20u, rt->inst_ring.ring.buf_id, cur_off, VK_INT_RT_INST_BUF, rt->inst_ring.buf_gen);
        uint32_t pc[4] = { g->triangle_count, stride, 1u, 0u };
        rt_inline_bytes(rt, enc, 22u, pc, (uint32_t)sizeof(pc));
        bs_core_dispatch_t dp = { VK_INT_RT_AABB_PAD_CPSO, 1u, (g->triangle_count + 63u) / 64u, 1u, 1u, 64u, 1u, 1u };
        rt_dispatch(rt, enc, &dp);
        g->vb_id = rt->inst_ring.ring.buf_id; g->vb_offset = cur_off; g->vb_stride = 24u;
        cur_off += (uint32_t)rt_align256((uint64_t)g->triangle_count * 24ull);
    }
    rt_blas_prep_end(rt, enc);
}

static void rt_pack_blas_positions(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                   const bs_core_rt_build_desc_t *in_bd,
                                   bs_core_rt_build_ids_t *bd, bs_core_rt_geom_ids_t *ext_ids) {
    if (!in_bd || !bd || bd->is_tlas || (in_bd->reserved & VK_RT_BUILD_FLAG_ALLOW_DATA_ACCESS) == 0u) return;
    static constexpr uint8_t kDefStride[BS_CORE_RT_VTX_FMT_COUNT] = { 12u, 8u, 6u, 4u, 4u, 8u, 4u, 8u };
    const bs_core_rt_tri_geom_t *ig = in_bd->geoms_ptr ? in_bd->geoms_ptr : in_bd->geoms;
    bs_core_rt_geom_ids_t       *og = ext_ids ? ext_ids : bd->geoms;
    uint32_t cur_off = 0u;
    if (!rt_blas_prep_begin(rt, enc, og, bd->geom_count, BS_CORE_RT_GEOM_TRIANGLES, 48ull, RT_UTIL_CPSO_POS, &cur_off)) {
        return;
    }
    for (uint32_t i = 0u; i < bd->geom_count; i++) {
        bs_core_rt_geom_ids_t *g = &og[i];
        if (g->geom_type != BS_CORE_RT_GEOM_TRIANGLES || !BS_BUF_ID_IS_VALID(g->vb_id) || g->triangle_count == 0u) continue;
        uint32_t fmt    = (g->vertex_format < BS_CORE_RT_VTX_FMT_COUNT) ? g->vertex_format : 0u;
        uint32_t stride = g->vb_stride ? g->vb_stride : (uint32_t)kDefStride[fmt];
        int has_ib      = BS_BUF_ID_IS_VALID(g->ib_id);
        uint32_t ikind  = has_ib ? ((g->index_type == BS_CORE_INDEX_U16) ? 1u : 2u) : 0u;
        uint32_t has_xf = BS_BUF_ID_IS_VALID(g->xform_id) ? 1u : 0u;
        rt_set_buf_arg(rt, enc, 19u, g->vb_id, g->vb_offset, ig[i].vb_slot, ig[i].vb_gen ? ig[i].vb_gen : 1u);
        rt_set_buf_arg(rt, enc, 20u, has_ib ? g->ib_id : g->vb_id, has_ib ? g->ib_offset : 0u,
                       has_ib ? ig[i].ib_slot : ig[i].vb_slot, 1u);
        rt_set_buf_arg(rt, enc, 21u, has_xf ? g->xform_id : g->vb_id, has_xf ? g->xform_offset : 0u,
                       has_xf ? ig[i].xform_slot : ig[i].vb_slot, 1u);
        rt_set_buf_arg(rt, enc, 22u, rt->inst_ring.ring.buf_id, cur_off, VK_INT_RT_INST_BUF, rt->inst_ring.buf_gen);
        uint32_t pc[5] = { g->triangle_count, stride, ikind, fmt, has_xf };
        rt_inline_bytes(rt, enc, 23u, pc, (uint32_t)sizeof(pc));
        bs_core_dispatch_t dp = { VK_INT_RT_POS_PACK_CPSO, 1u, (g->triangle_count + 63u) / 64u, 1u, 1u, 64u, 1u, 1u };
        rt_dispatch(rt, enc, &dp);
        g->prim_data_id = rt->inst_ring.ring.buf_id; g->prim_data_offset = cur_off;
        g->prim_data_stride = 48u; g->prim_data_elem_size = 48u;
        cur_off += (uint32_t)rt_align256((uint64_t)g->triangle_count * 48ull);
    }
    rt_blas_prep_end(rt, enc);
}

static void rt_as_barrier(const p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc, uint32_t dst_stages) {
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_ACCEL_STRUCT_BIT, dst_stages);
    }
}

static void rt_serial_build_tlas_cb(void *cb_ctx, struct bs_core_cmd_enc *enc,
                                    uint32_t dst_slot, bs_as_id dst_as,
                                    uint32_t usage_flags, uint32_t hc, const uint8_t *patched) {
    p_vk_rt_pipes_t *rt = (p_vk_rt_pipes_t *)cb_ctx;
    if (!rt || !rt->d.frame || !rt->d.frame->enc_rt_build_as) return;
    bs_core_rt_build_ids_t ids_bd;
    (void)bs_mem_zero(rt->mem, &ids_bd, sizeof(ids_bd));
    ids_bd.is_tlas     = 1u;
    ids_bd.usage_flags = usage_flags;
    ids_bd.inst_count  = hc;
    uint64_t scratch_bytes = 4096ull;
    if (rt->d.res_svc && rt->d.res_svc->vt && rt->d.res_svc->vt->rt_get_sizes) {
        bs_core_rt_as_sizes_t qsz;
        (void)bs_mem_zero(rt->mem, &qsz, sizeof(qsz));
        if (rt->d.res_svc->vt->rt_get_sizes(rt->d.res_svc->res, &ids_bd, &qsz) == BS_CORE_OK) {
            uint64_t sb = rt_align256(qsz.build_scratch_bytes);
            if (sb > scratch_bytes) scratch_bytes = sb;
        }
    }
    uint64_t inst_bytes = (uint64_t)hc * 64ull;
    uint64_t raw_alloc  = inst_bytes ? rt_align256(inst_bytes) : 0ull;
    uint64_t total_env  = raw_alloc + scratch_bytes;
    uint32_t env_off    = 0u;
    if (total_env > 0xFFFFFFFFull || !rt_ring_alloc(rt, &rt->env_ring, (uint32_t)total_env, &env_off)) return;
    if (hc > 0u) {
        uint64_t ecap = 0ull;
        uint8_t *ecpu = (uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(rt->d.mm, rt->env_ring.ring.buf_id, &ecap);
        if (!ecpu || (uint64_t)env_off + inst_bytes > ecap) return;
        (void)bs_mem_copy(rt->mem, ecpu + env_off, inst_bytes, patched, inst_bytes);
        ids_bd.inst_buf_id     = rt->env_ring.ring.buf_id;
        ids_bd.inst_buf_offset = env_off;
        ids_bd.reserved        = VK_RT_BUILD_FLAG_VK_INSTANCES;
        bs_core_rt_build_desc_t in_bd;
        (void)bs_mem_zero(rt->mem, &in_bd, sizeof(in_bd));
        in_bd.is_tlas       = 1u;
        in_bd.inst_buf_slot = VK_INT_RT_ENV_RING_BUF;
        in_bd.inst_buf_gen  = rt->env_ring.buf_gen;
        if (!rt_translate_vk_instances(rt, enc, dst_slot, &in_bd, &ids_bd)) return;
    }
    (void)rt->d.frame->enc_rt_build_as(enc, dst_as, &ids_bd, rt->env_ring.ring.buf_id, (uint64_t)env_off + raw_alloc);
    rt_as_barrier(rt, enc, BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_FRAGMENT_BIT);
    vk_pass_hazards_mark_global_dirty(rt->d.hazards);
}

static p_vk_rt_serial_ctx_t rt_make_serial_ctx(p_vk_rt_pipes_t *rt) {
    return (p_vk_rt_serial_ctx_t){
        rt->mem, rt->d.res_svc, rt->d.frame, rt->d.rg, rt->d.mm, rt->d.hazards,
        rt->as_meta, VK_INT_RT_AS_MAP_SLOTS, rt_serial_build_tlas_cb, rt
    };
}

static void rt_exec_as_build_or_refit(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                      const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                                      bs_buf_id scratch_buf, uint64_t scratch_off) {
    const bs_forge_frame_contract_v1_t *fr = rt->d.frame;
    bs_core_rt_build_desc_t in_bd;
    (void)bs_mem_copy(rt->mem, &in_bd, sizeof(in_bd), &c->build_desc, sizeof(in_bd));
    in_bd.geoms_ptr = NULL;
    bs_core_rt_geom_ids_t *ext_ids = NULL;
    if (!in_bd.is_tlas && in_bd.geom_count > BS_CORE_RT_MAX_GEOMS) {
        uint64_t gbytes = (uint64_t)in_bd.geom_count * sizeof(bs_core_rt_tri_geom_t);
        const void *raw_g = (rt->d.uma_ptr && c->extra_geoms_ref.length >= gbytes &&
                             in_bd.geom_count <= BS_CORE_RT_MAX_EXT_GEOMS)
                                ? rt->d.uma_ptr(rt->d.cb_ctx, &c->extra_geoms_ref) : NULL;
        if (!raw_g) return;
        ext_ids = (bs_core_rt_geom_ids_t *)bs_mem_host_alloc(
            rt->mem, (uint64_t)in_bd.geom_count * sizeof(bs_core_rt_geom_ids_t), 16u);
        if (!ext_ids) return;
        in_bd.geoms_ptr = (const bs_core_rt_tri_geom_t *)raw_g;
    }
    bs_core_rt_build_ids_t ids_bd;
    rt_pack_build_ids(rt->d.mm, &in_bd, &ids_bd, ext_ids);
    p_vk_rt_serial_ctx_t sctx = rt_make_serial_ctx(rt);
    p_vk_rt_serial_capture_tlas(&sctx, c->dst_as_slot, &in_bd, &ids_bd);
    rt_align_blas_vbs(rt, enc, &in_bd, &ids_bd, ext_ids);
    rt_pack_blas_positions(rt, enc, &in_bd, &ids_bd, ext_ids);
    rt_pad_blas_aabbs(rt, enc, &in_bd, &ids_bd, ext_ids);
    if (rt_translate_vk_instances(rt, enc, c->dst_as_slot, &in_bd, &ids_bd)) {
        /* AS->AS hazards (same-AS, same-scratch, BLAS->TLAS) are tracked per-handle in Core Lane 4;
         * only publish AS writes to shader-reading stages so disjoint BLAS builds overlap concurrently. */
        const uint32_t kAllRtRead = BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_VERTEX_BIT |
                                    BS_CORE_STAGE_FRAGMENT_BIT;
        if (c->op == VK_RT_OP_BUILD && fr->enc_rt_build_as) {
            (void)fr->enc_rt_build_as(enc, dst_as, &ids_bd, scratch_buf, scratch_off);
            rt_as_barrier(rt, enc, kAllRtRead);
        } else if (c->op == VK_RT_OP_REFIT && fr->enc_rt_refit_as) {
            (void)fr->enc_rt_refit_as(enc, src_as, dst_as, &ids_bd, scratch_buf, scratch_off);
            rt_as_barrier(rt, enc, kAllRtRead);
        }
    }
    bs_mem_host_free(rt->mem, ext_ids);
}

static void rt_exec_as_copy_or_compact(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                       const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                                       bs_buf_id buf, uint64_t buf_off) {
    (void)buf; (void)buf_off;
    const bs_forge_frame_contract_v1_t *fr = rt->d.frame;
    const uint32_t kCompRtRead = BS_CORE_STAGE_DISPATCH_BIT;
    p_vk_rt_serial_ctx_t sctx = rt_make_serial_ctx(rt);
    if (c->op == VK_RT_OP_COPY && fr->enc_rt_copy_as) {
        (void)fr->enc_rt_copy_as(enc, src_as, dst_as);
        rt_as_barrier(rt, enc, kCompRtRead);
        p_vk_rt_serial_meta_propagate(&sctx, c->src_as_slot, c->dst_as_slot);
    } else if (c->op == VK_RT_OP_COMPACT && fr->enc_rt_compact_as) {
        (void)fr->enc_rt_compact_as(enc, src_as, dst_as);
        rt_as_barrier(rt, enc, kCompRtRead);
        p_vk_rt_serial_meta_propagate(&sctx, c->src_as_slot, c->dst_as_slot);
    }
}

static void rt_exec_as_write_compacted_sz(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                          const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                                          bs_buf_id buf, uint64_t buf_off) {
    (void)c; (void)dst_as;
    if (rt->d.frame->enc_rt_write_compacted_size) {
        (void)rt->d.frame->enc_rt_write_compacted_size(enc, src_as, buf, buf_off);
    }
}

static void rt_exec_as_write_query(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                   const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                                   bs_buf_id buf, uint64_t buf_off) {
    (void)dst_as; (void)buf; (void)buf_off;
    const vk_rt_as_meta_t *meta = (rt->as_meta && c->src_as_slot > 0u && c->src_as_slot < VK_INT_RT_AS_MAP_SLOTS)
                                      ? &rt->as_meta[c->src_as_slot] : NULL;
    uint32_t qtype = c->dst_as_gen;
    p_vk_rt_serial_ctx_t sctx = rt_make_serial_ctx(rt);
    if (qtype == VK_QTYPE_RT_SERIAL_SIZE) {
        p_vk_kit_sync_query_write_value(rt->d.sync, c->dst_as_slot, (uint32_t)c->scratch_offset,
                                        p_vk_rt_serial_serial_size(&sctx, meta));
    } else if (qtype == VK_QTYPE_RT_SERIAL_BLAS_PTRS) {
        uint64_t ptrs = (meta && meta->is_tlas) ? (uint64_t)meta->inst_count : 0ull;
        p_vk_kit_sync_query_write_value(rt->d.sync, c->dst_as_slot, (uint32_t)c->scratch_offset, ptrs);
    } else if (qtype == VK_QTYPE_RT_AS_SIZE) {
        uint64_t as_sz = (meta && meta->as_byte_size) ? meta->as_byte_size : 4096ull;
        p_vk_kit_sync_query_write_value(rt->d.sync, c->dst_as_slot, (uint32_t)c->scratch_offset, as_sz);
    } else {
        p_vk_kit_sync_query_write_rt_compacted_size(rt->d.sync, enc, c->dst_as_slot,
                                                    (uint32_t)c->scratch_offset, src_as, rt_frame_n(rt));
    }
}

static void rt_exec_as_serialize(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                 const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                                 bs_buf_id dst_buf, uint64_t dst_off) {
    (void)dst_as;
    p_vk_rt_serial_ctx_t sctx = rt_make_serial_ctx(rt);
    p_vk_rt_serial_exec_serialize(rt->serial, &sctx, enc, c, src_as, dst_buf, dst_off);
}

static void rt_exec_as_deserialize(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                                   const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                                   bs_buf_id src_buf, uint64_t src_off) {
    (void)src_as;
    p_vk_rt_serial_ctx_t sctx = rt_make_serial_ctx(rt);
    p_vk_rt_serial_exec_deserialize(rt->serial, &sctx, enc, c, dst_as, src_buf, src_off);
}

typedef void (*rt_as_op_fn_t)(p_vk_rt_pipes_t *rt, struct bs_core_cmd_enc *enc,
                              const vk_cmd_rt_op_t *c, bs_as_id src_as, bs_as_id dst_as,
                              bs_buf_id buf, uint64_t buf_off);

static const rt_as_op_fn_t kRtAsOpHandlers[VK_RT_OP_DESERIALIZE + 1u] = {
    [VK_RT_OP_BUILD]                 = rt_exec_as_build_or_refit,
    [VK_RT_OP_REFIT]                 = rt_exec_as_build_or_refit,
    [VK_RT_OP_COPY]                  = rt_exec_as_copy_or_compact,
    [VK_RT_OP_WRITE_COMPACTED_SZ]    = rt_exec_as_write_compacted_sz,
    [VK_RT_OP_COMPACT]               = rt_exec_as_copy_or_compact,
    [VK_RT_OP_WRITE_COMPACTED_QUERY] = rt_exec_as_write_query,
    [VK_RT_OP_SERIALIZE]             = rt_exec_as_serialize,
    [VK_RT_OP_DESERIALIZE]           = rt_exec_as_deserialize,
};

void p_vk_rt_pipes_exec_as_op(p_vk_rt_pipes_t *rt, const vk_cmd_rt_op_t *c) {
    if (!rt || !c || !rt->d.frame || c->op > VK_RT_OP_DESERIALIZE || !kRtAsOpHandlers[c->op]) return;
    struct bs_core_cmd_enc *enc = rt_enc(rt);
    if (!enc) return;
    if (rt->d.quiesce) rt->d.quiesce(rt->d.cb_ctx, VK_PASS_QUIESCE_ALL);
    bs_as_id src_as = p_vk_rt_pipes_resolve_as(rt, c->src_as_slot, c->src_as_gen);
    bs_as_id dst_as = (c->op != VK_RT_OP_WRITE_COMPACTED_QUERY)
                          ? p_vk_rt_pipes_resolve_as(rt, c->dst_as_slot, c->dst_as_gen)
                          : (bs_as_id){ 0ull };
    uint32_t sboff = 0u;
    bs_buf_id buf = (c->op != VK_RT_OP_WRITE_COMPACTED_QUERY && c->scratch_buf_slot > 0u)
                        ? p_vk_kit_buffer_resolve_buf(rt->d.mm, c->scratch_buf_slot,
                                                      c->scratch_buf_gen ? c->scratch_buf_gen : 1u, &sboff)
                        : (bs_buf_id){ 0ull };
    kRtAsOpHandlers[c->op](rt, enc, c, src_as, dst_as, buf, c->scratch_offset + (uint64_t)sboff);
}

/* ============================================================================
 * VK_KHR_ray_tracing_pipeline Lifecycle, SBT Handles & Direct/Indirect Dispatch
 * ============================================================================ */

static int rt_dedup_stage_bins(p_vk_rt_pipes_t *rt, uint32_t vrt_id,
                               const vk_wire_rt_stage_t *stages, uint32_t stage_count,
                               const uint32_t *lib_slots, const uint32_t *lib_gens,
                               uint32_t *bin_slots, uint32_t *bin_gens, uint8_t *stage_types) {
    uint32_t hcap = 16u;
    while (hcap < stage_count * 2u) hcap <<= 1u;
    uint32_t *htab = (uint32_t *)bs_mem_host_calloc(rt->mem, hcap, sizeof(uint32_t));
    if (!htab) return BS_FORGE_ERR_NOMEM;
    int rc = BS_FORGE_OK;
    for (uint32_t i = 0u; i < stage_count && rc == BS_FORGE_OK; i++) {
        stage_types[i] = (uint8_t)stages[i].stage;
        uint64_t hk = ((uint64_t)lib_slots[i] << 32) ^ ((uint64_t)lib_gens[i] << 8) ^ (uint64_t)stages[i].stage;
        uint32_t slot_h = (uint32_t)((hk ^ (hk >> 33)) * 0xff51afd7ed558ccdull) & (hcap - 1u);
        uint32_t dup_idx = 0xFFFFFFFFu;
        while (htab[slot_h] != 0u) {
            uint32_t j = htab[slot_h] - 1u;
            if (lib_slots[j] == lib_slots[i] && lib_gens[j] == lib_gens[i] &&
                stages[j].stage == stages[i].stage) {
                dup_idx = j;
                break;
            }
            slot_h = (slot_h + 1u) & (hcap - 1u);
        }
        if (dup_idx != 0xFFFFFFFFu) {
            bin_slots[i] = bin_slots[dup_idx];
            bin_gens[i]  = bin_gens[dup_idx];
            rt->bin_refs[bin_slots[i]]++;
            continue;
        }
        uint32_t bslot = vk_id_pool_alloc(rt->bin_pool, NULL, NULL);
        if (bslot == 0u || bslot >= P_VK_SLOT_BINFUNC_CAP) { rc = BS_FORGE_ERR_NOMEM; break; }
        uint32_t bgen = ++rt->bin_gens[bslot];
        if (bgen == 0u) bgen = ++rt->bin_gens[bslot];
        bin_slots[i] = bslot;
        bin_gens[i]  = bgen;
        rt->bin_refs[bslot] = 1u;
        htab[slot_h] = i + 1u;
        bs_core_binary_func_desc_t bfd;
        (void)bs_mem_zero(rt->mem, &bfd, sizeof(bfd));
        bfd.slot     = bslot;
        bfd.gen      = bgen;
        bfd.lib_slot = lib_slots[i];
        bfd.lib_gen  = lib_gens[i];
        bfd.options  = BS_CORE_BINFUNC_PIPELINE_INDEPENDENT;
        uint32_t sidx = stages[i].stage - BS_SMELTER_STAGE_RGEN;
        snprintf(bfd.entry,    sizeof(bfd.entry),    "%s", (sidx < 6u) ? kRtStageMetalEntries[sidx] : "rgen_vk");
        snprintf(bfd.bin_name, sizeof(bfd.bin_name), "rt_%u_%u", vrt_id, i);
        if (p_vk_kit_pipe_compile_bin(rt->d.pipes, &bfd, NULL, 0u) != BS_FORGE_OK) {
            rc = BS_FORGE_ERR_INVALID;
        }
    }
    bs_mem_host_free(rt->mem, htab);
    return rc;
}

enum {
    RT_PRESENT_RINT           = (1u << 0),
    RT_PRESENT_RAHIT          = (1u << 1),
    RT_PRESENT_LIVE_RMISS     = (1u << 2),
    RT_PRESENT_RCALL          = (1u << 3),
    RT_PRESENT_NON_RGEN_TRACE = (1u << 4),
};

static void rt_scan_pipe_stages(const p_vk_rt_pipes_t *rt, const vk_wire_rt_stage_t *own_stages,
                                uint32_t own_sc, const uint32_t *lib_ids, uint32_t lib_cnt,
                                p_vk_kit_spirv_rt_stage_info_t *own_info, uint8_t *all_noop,
                                uint32_t *out_ctx_need, uint8_t *out_present) {
    uint32_t ctx_need = 0u;
    uint8_t  present  = 0u;
    for (uint32_t i = 0u; i < own_sc; i++) {
        p_vk_kit_spirv_rt_stage_info_t info;
        (void)p_vk_shader_sched_scan_rt_stage(rt->d.comp, own_stages[i].mod_id,
                                              own_stages[i].stage, own_stages[i].entry, &info);
        if (own_info) own_info[i] = info;
        if (all_noop) all_noop[i] = info.is_noop;
        if (own_stages[i].stage != BS_SMELTER_STAGE_RGEN) {
            ctx_need |= info.ctx_need_mask;
            if (info.has_trace) present |= RT_PRESENT_NON_RGEN_TRACE;
        }
        if (own_stages[i].stage == BS_SMELTER_STAGE_RINT) present |= RT_PRESENT_RINT;
        if (own_stages[i].stage == BS_SMELTER_STAGE_RAHIT) present |= RT_PRESENT_RAHIT;
        if (own_stages[i].stage == BS_SMELTER_STAGE_RMISS && !info.is_noop) present |= RT_PRESENT_LIVE_RMISS;
        if (own_stages[i].stage == BS_SMELTER_STAGE_RCALL) present |= RT_PRESENT_RCALL;
    }
    for (uint32_t k = 0u; k < lib_cnt; k++) {
        const vk_host_rt_pipe_t *lib = &rt->pipes[lib_ids[k]];
        ctx_need |= lib->lib_ctx_need_mask;
        present  |= lib->lib_present_bits;
    }
    *out_ctx_need = ctx_need & P_VK_RT_CTX_NEED_ALL;
    *out_present  = present;
}

static int rt_compile_stage_bins(p_vk_rt_pipes_t *rt, uint32_t vrt_id, uint32_t pl_id,
                                 const vk_wire_rt_stage_t *stages, uint32_t stage_count,
                                 const p_vk_kit_spirv_rt_stage_info_t *stage_info,
                                 uint32_t pipe_ctx_need, uint32_t pipe_hints,
                                 uint32_t *bin_slots, uint32_t *bin_gens, uint8_t *stage_types) {
    if (stage_count == 0u) return BS_FORGE_OK;
    uint32_t *lib_slots = (uint32_t *)bs_mem_host_calloc(rt->mem, stage_count, sizeof(uint32_t));
    uint32_t *lib_gens  = (uint32_t *)bs_mem_host_calloc(rt->mem, stage_count, sizeof(uint32_t));
    p_vk_kit_spirv_bind_entry_t *bm = (p_vk_kit_spirv_bind_entry_t *)bs_mem_host_calloc(
        rt->mem, P_VK_BIND_MAX_BIND_MAP, sizeof(*bm));
    if (!lib_slots || !lib_gens || !bm) {
        bs_mem_host_free(rt->mem, lib_slots);
        bs_mem_host_free(rt->mem, lib_gens);
        bs_mem_host_free(rt->mem, bm);
        return BS_FORGE_ERR_NOMEM;
    }
    uint32_t ab_mask = 0u, bm_cnt = 0u;
    if (rt->d.desc && pl_id != 0u) {
        (void)p_vk_descriptors_get_pl_bind_map(rt->d.desc, pl_id, &ab_mask, bm, P_VK_BIND_MAX_BIND_MAP, &bm_cnt);
    }
    int rc = BS_FORGE_OK;
    for (uint32_t i = 0u; i < stage_count && rc == BS_FORGE_OK; i++) {
        vk_rt_stage_compile_req_t req;
        (void)bs_mem_zero(rt->mem, &req, sizeof(req));
        req.stage           = stages[i].stage;
        req.mod_id          = stages[i].mod_id;
        req.spec_count      = stages[i].spec_count;
        req.robust_flags    = stages[i].robust_flags;
        req.argbuf_set_mask = ab_mask;
        req.bind_map_count  = bm_cnt;
        req.bind_map        = (bm_cnt > 0u) ? bm : NULL;
        if (!stage_info || stage_info[i].has_trace) {
            req.rt_ctx_need_mask = pipe_ctx_need;
            req.rt_pipe_hints    = pipe_hints;
        }
        if (stages[i].spec_count > 0u) {
            uint32_t sc = (stages[i].spec_count <= P_VK_BIND_MAX_SPECS) ? stages[i].spec_count : P_VK_BIND_MAX_SPECS;
            (void)bs_mem_copy(rt->mem, req.specs, sizeof(req.specs), stages[i].specs, (uint64_t)sc * sizeof(req.specs[0]));
        }
        (void)bs_mem_copy(rt->mem, req.entry_name, sizeof(req.entry_name), stages[i].entry, sizeof(req.entry_name));
        req.entry_name[sizeof(req.entry_name) - 1u] = '\0';
        rc = p_vk_shader_sched_run_rt_stage(rt->d.comp, &req, &lib_slots[i], &lib_gens[i]);
    }
    if (rc == BS_FORGE_OK && rt->d.pipes) {
        p_vk_kit_pipe_flush_compiles(rt->d.pipes);
    }
    if (rc == BS_FORGE_OK) {
        rc = rt_dedup_stage_bins(rt, vrt_id, stages, stage_count, lib_slots, lib_gens,
                                 bin_slots, bin_gens, stage_types);
    }
    bs_mem_host_free(rt->mem, lib_slots);
    bs_mem_host_free(rt->mem, lib_gens);
    bs_mem_host_free(rt->mem, bm);
    return rc;
}

static void rt_build_sbt_handles(uint32_t vrt_id, uint32_t stage_count,
                                 const uint8_t *stage_types, const uint8_t *stage_noop,
                                 const vk_wire_rt_group_t *groups, uint32_t group_count,
                                 vk_rt_sbt_handle_t *out) {
    for (uint32_t i = 0u; i < group_count; i++) {
        vk_rt_sbt_handle_t *h = &out[i];
        h->magic           = VK_RT_SBT_HANDLE_MAGIC;
        h->pipe_id         = vrt_id;
        h->group_idx       = i;
        h->chit_vft_idx    = (groups[i].chit_idx < stage_count)    ? groups[i].chit_idx    : VK_RT_SBT_UNUSED;
        h->ahit_vft_idx    = (groups[i].ahit_idx < stage_count)    ? groups[i].ahit_idx    : VK_RT_SBT_UNUSED;
        h->isect_vft_idx   = (groups[i].isect_idx < stage_count)   ? groups[i].isect_idx   : VK_RT_SBT_UNUSED;
        uint32_t gen_idx   = (groups[i].general_idx < stage_count) ? groups[i].general_idx : VK_RT_SBT_UNUSED;
        if (gen_idx != VK_RT_SBT_UNUSED && stage_types && stage_noop &&
            stage_types[gen_idx] == BS_SMELTER_STAGE_RMISS && stage_noop[gen_idx] != 0u) {
            gen_idx = VK_RT_SBT_UNUSED;
        }
        h->general_vft_idx = gen_idx;
        h->flags           = (groups[i].type == VK_RT_GROUP_PROCEDURAL_HIT) ? 1u : 0u;
    }
}

static int rt_link_pipe_pso_vft(p_vk_rt_pipes_t *rt, uint32_t max_rec, uint32_t pipe_flags,
                                const uint8_t *stage_types, uint32_t stage_count,
                                const uint32_t *bin_slots, const uint32_t *bin_gens,
                                uint32_t *out_cpso, uint32_t *out_cgen,
                                uint32_t *out_vft, uint32_t *out_vgen) {
    uint32_t cslot = vk_id_pool_alloc(rt->cpso_pool, NULL, NULL);
    uint32_t vslot = vk_id_pool_alloc(rt->vft_pool, NULL, NULL);
    uint8_t  *seen = (uint8_t *)bs_mem_host_calloc(rt->mem, P_VK_SLOT_BINFUNC_CAP, 1u);
    uint32_t *uslots = (uint32_t *)bs_mem_host_alloc(rt->mem, (uint64_t)stage_count * sizeof(uint32_t), 16u);
    uint32_t *ugens  = (uint32_t *)bs_mem_host_alloc(rt->mem, (uint64_t)stage_count * sizeof(uint32_t), 16u);
    if (cslot == 0u || vslot == 0u || cslot > VK_INT_RT_CPSO_MAX || vslot >= P_VK_SLOT_VFT_CAP ||
        !seen || !uslots || !ugens) {
        if (cslot != 0u) vk_id_pool_free(rt->cpso_pool, cslot);
        if (vslot != 0u) vk_id_pool_free(rt->vft_pool, vslot);
        bs_mem_host_free(rt->mem, seen);
        bs_mem_host_free(rt->mem, uslots);
        bs_mem_host_free(rt->mem, ugens);
        return BS_FORGE_ERR_NOMEM;
    }
    uint32_t cgen = ++rt->cpso_gens[cslot];
    if (cgen == 0u) cgen = ++rt->cpso_gens[cslot];
    uint32_t vgen = ++rt->vft_gens[vslot];
    if (vgen == 0u) vgen = ++rt->vft_gens[vslot];

    uint32_t has_callable = 0u, ucnt = 0u;
    for (uint32_t i = 0u; i < stage_count; i++) {
        if (stage_types[i] == BS_SMELTER_STAGE_RCALL) has_callable = 1u;
        uint32_t bs = bin_slots[i];
        if (bs != 0u && bs < P_VK_SLOT_BINFUNC_CAP && !seen[bs]) {
            seen[bs]       = 1u;
            uslots[ucnt]   = bs;
            ugens[ucnt++]  = bin_gens[i];
        }
    }
    bs_core_linked_compute_pso_desc_t lcpd;
    (void)bs_mem_zero(rt->mem, &lcpd, sizeof(lcpd));
    lcpd.pso.slot               = cslot;
    lcpd.pso.gen                = cgen;
    lcpd.pso.lib_slot           = VK_INT_RT_ENTRY_LIB_SLOT;
    lcpd.pso.lib_gen            = 1u;
    snprintf(lcpd.pso.cs_entry, sizeof(lcpd.pso.cs_entry), "%s", "rt_dispatch_vk");
    lcpd.bin_count              = ucnt;
    lcpd.bin_slots_ptr          = uslots;
    lcpd.bin_gens_ptr           = ugens;
    lcpd.support_binary_linking = 1u;
    uint32_t depth              = (has_callable || (pipe_flags & VK_RT_PIPE_FLAG_DYN_STACK)) ? 32u : (max_rec + 3u);
    lcpd.max_call_stack_depth   = (depth < 4u) ? 4u : ((depth > 32u) ? 32u : depth);
    int ok_pso = (p_vk_kit_pipe_create_linked_cpso(rt->d.pipes, &lcpd) == BS_FORGE_OK);
    bs_mem_host_free(rt->mem, seen);
    bs_mem_host_free(rt->mem, uslots);
    bs_mem_host_free(rt->mem, ugens);
    if (!ok_pso) {
        vk_id_pool_free(rt->cpso_pool, cslot);
        vk_id_pool_free(rt->vft_pool, vslot);
        return BS_FORGE_ERR_INVALID;
    }
    bs_core_vis_func_table_desc_t vftd;
    (void)bs_mem_zero(rt->mem, &vftd, sizeof(vftd));
    vftd.slot          = vslot;
    vftd.gen           = vgen;
    vftd.pso_slot      = cslot;
    vftd.pso_gen       = cgen;
    vftd.is_compute    = 1u;
    vftd.func_count    = stage_count;
    vftd.bin_slots_ptr = bin_slots;
    vftd.bin_gens_ptr  = bin_gens;
    if (p_vk_kit_pipe_create_vft(rt->d.pipes, &vftd) != BS_FORGE_OK) {
        rt_destroy_core_slot(rt, BS_CORE_SLOT_COMPUTE_PSO, cslot, cgen, rt_frame_n(rt) + VK_RETIRE_FRAME_MARGIN);
        vk_id_pool_free(rt->cpso_pool, cslot);
        vk_id_pool_free(rt->vft_pool, vslot);
        return BS_FORGE_ERR_INVALID;
    }
    *out_cpso = cslot; *out_cgen = cgen;
    *out_vft  = vslot; *out_vgen = vgen;
    return BS_FORGE_OK;
}

static int rt_try_build_mono_pipe(p_vk_rt_pipes_t *rt, uint32_t pl_id,
                                  const vk_wire_rt_stage_t *stages, uint32_t stage_count,
                                  uint32_t pipe_ctx_need, uint32_t pipe_hints,
                                  uint8_t *stage_types, uint32_t *out_cpso, uint32_t *out_cgen) {
    vk_rt_stage_compile_req_t *sreqs = (vk_rt_stage_compile_req_t *)bs_mem_host_calloc(
        rt->mem, stage_count, sizeof(*sreqs));
    p_vk_kit_spirv_bind_entry_t *bm = (p_vk_kit_spirv_bind_entry_t *)bs_mem_host_calloc(
        rt->mem, P_VK_BIND_MAX_BIND_MAP, sizeof(*bm));
    if (!sreqs || !bm) {
        bs_mem_host_free(rt->mem, sreqs);
        bs_mem_host_free(rt->mem, bm);
        return BS_FORGE_ERR_NOMEM;
    }
    uint32_t ab_mask = 0u, bm_cnt = 0u;
    if (rt->d.desc && pl_id != 0u) {
        (void)p_vk_descriptors_get_pl_bind_map(rt->d.desc, pl_id, &ab_mask, bm, P_VK_BIND_MAX_BIND_MAP, &bm_cnt);
    }
    for (uint32_t i = 0u; i < stage_count; i++) {
        stage_types[i]        = (uint8_t)stages[i].stage;
        sreqs[i].stage        = stages[i].stage;
        sreqs[i].mod_id       = stages[i].mod_id;
        sreqs[i].spec_count   = stages[i].spec_count;
        sreqs[i].robust_flags = stages[i].robust_flags;
        if (stages[i].spec_count > 0u) {
            uint32_t sc = (stages[i].spec_count <= P_VK_BIND_MAX_SPECS) ? stages[i].spec_count : P_VK_BIND_MAX_SPECS;
            (void)bs_mem_copy(rt->mem, sreqs[i].specs, sizeof(sreqs[i].specs),
                              stages[i].specs, (uint64_t)sc * sizeof(sreqs[i].specs[0]));
        }
        (void)bs_mem_copy(rt->mem, sreqs[i].entry_name, sizeof(sreqs[i].entry_name),
                          stages[i].entry, sizeof(sreqs[i].entry_name));
        sreqs[i].entry_name[sizeof(sreqs[i].entry_name) - 1u] = '\0';
    }
    vk_rt_mono_compile_req_t mreq = {
        stage_count, sreqs, ab_mask, pipe_ctx_need, pipe_hints, bm_cnt, (bm_cnt > 0u) ? bm : NULL
    };
    uint32_t lib_slot = 0u, lib_gen = 0u;
    int rc = p_vk_shader_sched_run_rt_mono(rt->d.comp, &mreq, &lib_slot, &lib_gen);
    bs_mem_host_free(rt->mem, sreqs);
    bs_mem_host_free(rt->mem, bm);
    if (rc != BS_FORGE_OK) return rc;

    uint32_t cslot = vk_id_pool_alloc(rt->cpso_pool, NULL, NULL);
    if (cslot == 0u || cslot > VK_INT_RT_CPSO_MAX) {
        if (cslot != 0u) vk_id_pool_free(rt->cpso_pool, cslot);
        return BS_FORGE_ERR_NOMEM;
    }
    uint32_t cgen = ++rt->cpso_gens[cslot];
    if (cgen == 0u) cgen = ++rt->cpso_gens[cslot];
    p_vk_kit_pipe_flush_compiles(rt->d.pipes);

    bs_core_compute_pso_desc_t cpso = {0};
    cpso.slot = cslot; cpso.gen = cgen; cpso.lib_slot = lib_slot; cpso.lib_gen = lib_gen;
    snprintf(cpso.cs_entry, sizeof(cpso.cs_entry), "%s", "rt_mono_vk");
    rc = p_vk_kit_pipe_submit_cpso(rt->d.pipes, &cpso, NULL, 0u);
    if (rc == BS_FORGE_OK) {
        p_vk_kit_pipe_flush_compiles(rt->d.pipes);
        bs_cpso_id cid = p_vk_kit_pipe_wait_resolve_cpso(rt->d.pipes, cslot, cgen);
        if (!BS_CPSO_ID_IS_VALID(cid)) rc = BS_FORGE_ERR_INVALID;
    }
    if (rc != BS_FORGE_OK) {
        rt_destroy_core_slot(rt, BS_CORE_SLOT_COMPUTE_PSO, cslot, cgen, rt_frame_n(rt) + VK_RETIRE_FRAME_MARGIN);
        vk_id_pool_free(rt->cpso_pool, cslot);
        return rc;
    }
    *out_cpso = cslot; *out_cgen = cgen;
    return BS_FORGE_OK;
}

static uint32_t rt_rebase_stage_idx(uint32_t idx, uint32_t base) {
    return (idx != VK_RT_SBT_UNUSED) ? (idx + base) : VK_RT_SBT_UNUSED;
}

static int rt_measure_pipe_libs(const p_vk_rt_pipes_t *rt, const uint32_t *lib_ids, uint32_t lib_cnt,
                                uint32_t own_sc, uint32_t own_gc, uint32_t *out_sc, uint32_t *out_gc) {
    uint64_t sc = own_sc, gc = own_gc;
    for (uint32_t k = 0u; k < lib_cnt; k++) {
        uint32_t lid = lib_ids[k];
        if (lid == 0u || lid >= VK_MAX_HOST_RT_PSO || !rt->pipes[lid].valid || !rt->pipes[lid].is_library) {
            return BS_FORGE_ERR_INVALID;
        }
        sc += rt->pipes[lid].stage_count;
        gc += rt->pipes[lid].group_count;
    }
    if (sc > VK_RT_MAX_STAGES_PER_PIPE || gc > VK_RT_MAX_GROUPS_PER_PIPE) return BS_FORGE_ERR_INVALID;
    *out_sc = (uint32_t)sc;
    *out_gc = (uint32_t)gc;
    return BS_FORGE_OK;
}

static void rt_append_pipe_libs(p_vk_rt_pipes_t *rt, const uint32_t *lib_ids, uint32_t lib_cnt,
                                uint32_t own_sc, uint32_t own_gc, vk_host_rt_pipe_t *np,
                                uint8_t *all_noop, vk_wire_rt_group_t *all_groups) {
    uint32_t dst_s = own_sc, dst_g = own_gc;
    for (uint32_t k = 0u; k < lib_cnt; k++) {
        const vk_host_rt_pipe_t *lib = &rt->pipes[lib_ids[k]];
        uint32_t sbase = dst_s;
        for (uint32_t i = 0u; i < lib->stage_count; i++) {
            uint32_t bs = lib->bin_slots[i];
            np->bin_slots[dst_s]     = bs;
            np->bin_gens[dst_s]      = lib->bin_gens[i];
            np->stage_mod_ids[dst_s] = lib->stage_mod_ids ? lib->stage_mod_ids[i] : 0u;
            np->stage_types[dst_s]   = lib->stage_types[i];
            if (all_noop) all_noop[dst_s] = lib->stage_noop ? lib->stage_noop[i] : 0u;
            if (bs != 0u && bs < P_VK_SLOT_BINFUNC_CAP) rt->bin_refs[bs]++;
            dst_s++;
        }
        for (uint32_t i = 0u; i < lib->group_count; i++) {
            vk_wire_rt_group_t g = lib->groups[i];
            g.general_idx = rt_rebase_stage_idx(g.general_idx, sbase);
            g.chit_idx    = rt_rebase_stage_idx(g.chit_idx,    sbase);
            g.ahit_idx    = rt_rebase_stage_idx(g.ahit_idx,    sbase);
            g.isect_idx   = rt_rebase_stage_idx(g.isect_idx,   sbase);
            all_groups[dst_g++] = g;
        }
        np->pipe_flags_rt |= (lib->pipe_flags_rt & (0x300u | VK_RT_PIPE_FLAG_DYN_STACK));
        if (lib->max_rec > np->max_rec) np->max_rec = lib->max_rec;
    }
}

uint32_t p_vk_rt_pipes_alloc_pipe_id(p_vk_rt_pipes_t *rt) {
    if (!rt || !rt->rt_pso_pool) return 0u;
    return vk_id_pool_alloc(rt->rt_pso_pool, NULL, NULL);
}

int p_vk_rt_pipes_create_pipe(p_vk_rt_pipes_t *rt, const vk_create_rt_pipe_pkt_t *pkt) {
    if (!rt || !pkt || !rt->pipes || !rt->d.pipes || !rt->d.uma_ptr ||
        pkt->vrt_id == 0u || pkt->vrt_id >= VK_MAX_HOST_RT_PSO ||
        pkt->stage_count > VK_RT_MAX_STAGES_PER_PIPE || pkt->group_count > VK_RT_MAX_GROUPS_PER_PIPE) {
        return BS_FORGE_ERR_INVALID;
    }
    uint64_t need_bytes = (uint64_t)pkt->stage_count * sizeof(vk_wire_rt_stage_t) +
                          (uint64_t)pkt->group_count * sizeof(vk_wire_rt_group_t) +
                          (uint64_t)pkt->lib_count * sizeof(uint32_t);
    if ((uint64_t)pkt->payload_bytes < need_bytes) return BS_FORGE_ERR_INVALID;
    const uint8_t *raw = (need_bytes > 0ull) ? (const uint8_t *)rt->d.uma_ptr(rt->d.cb_ctx, &pkt->payload_ref) : NULL;
    if (need_bytes > 0ull && !raw) return BS_FORGE_ERR_INVALID;

    const vk_wire_rt_stage_t *own_stages = (const vk_wire_rt_stage_t *)raw;
    const vk_wire_rt_group_t *own_groups = (const vk_wire_rt_group_t *)(own_stages + pkt->stage_count);
    const uint32_t           *lib_ids    = (const uint32_t *)(own_groups + pkt->group_count);
    uint32_t tot_sc = 0u, tot_gc = 0u;
    int is_lib = (pkt->flags & VK_RT_PIPE_FLAG_IS_LIBRARY) ? 1 : 0;
    if (rt_measure_pipe_libs(rt, lib_ids, pkt->lib_count, pkt->stage_count, pkt->group_count, &tot_sc, &tot_gc) != BS_FORGE_OK) {
        return BS_FORGE_ERR_INVALID;
    }
    if (!is_lib && (tot_sc == 0u || tot_gc == 0u)) return BS_FORGE_ERR_INVALID;

    if (rt->rt_pso_pool) (void)vk_id_pool_claim(rt->rt_pso_pool, pkt->vrt_id);
    if (rt->cur_vrt_id == pkt->vrt_id) rt->cur_vrt_id = 0u;
    rt_release_pipe_entry(rt, &rt->pipes[pkt->vrt_id], rt_frame_n(rt) + VK_RETIRE_FRAME_MARGIN);

    vk_host_rt_pipe_t np;
    (void)bs_mem_zero(rt->mem, &np, sizeof(np));
    np.valid         = 1u;
    np.is_library    = (uint8_t)is_lib;
    np.pl_id         = pkt->pl_id;
    np.stage_count   = tot_sc;
    np.group_count   = tot_gc;
    np.max_rec       = pkt->max_recursion;
    np.pipe_flags_rt = pkt->flags & (0x300u | VK_RT_PIPE_FLAG_DYN_STACK);
    if (tot_sc > 0u) {
        np.bin_slots     = (uint32_t *)bs_mem_host_calloc(rt->mem, tot_sc, sizeof(uint32_t));
        np.bin_gens      = (uint32_t *)bs_mem_host_calloc(rt->mem, tot_sc, sizeof(uint32_t));
        np.stage_mod_ids = (uint32_t *)bs_mem_host_calloc(rt->mem, tot_sc, sizeof(uint32_t));
        np.stage_types   = (uint8_t *)bs_mem_host_calloc(rt->mem, tot_sc, 1u);
    }
    uint8_t *all_noop = (tot_sc > 0u) ? (uint8_t *)bs_mem_host_calloc(rt->mem, tot_sc, 1u) : NULL;
    p_vk_kit_spirv_rt_stage_info_t *own_info = (pkt->stage_count > 0u)
        ? (p_vk_kit_spirv_rt_stage_info_t *)bs_mem_host_calloc(rt->mem, pkt->stage_count, sizeof(*own_info)) : NULL;
    vk_wire_rt_group_t *all_groups = (tot_gc > 0u)
        ? (vk_wire_rt_group_t *)bs_mem_host_calloc(rt->mem, tot_gc, sizeof(vk_wire_rt_group_t)) : NULL;
    if (tot_gc > 0u) {
        np.handles = (vk_rt_sbt_handle_t *)bs_mem_host_calloc(rt->mem, tot_gc, sizeof(vk_rt_sbt_handle_t));
    }
    if ((tot_sc > 0u && (!np.bin_slots || !np.bin_gens || !np.stage_mod_ids || !np.stage_types || !all_noop)) ||
        (pkt->stage_count > 0u && !own_info) ||
        (tot_gc > 0u && (!all_groups || !np.handles))) {
        bs_mem_host_free(rt->mem, own_info);
        bs_mem_host_free(rt->mem, all_noop);
        bs_mem_host_free(rt->mem, all_groups);
        rt_release_pipe_entry(rt, &np, 0ull);
        return BS_FORGE_ERR_NOMEM;
    }
    uint32_t scanned_ctx = 0u;
    uint8_t  present_bits = 0u;
    rt_scan_pipe_stages(rt, own_stages, pkt->stage_count, lib_ids, pkt->lib_count,
                        own_info, all_noop, &scanned_ctx, &present_bits);
    np.lib_ctx_need_mask = scanned_ctx;
    np.lib_present_bits  = present_bits;
    uint32_t pipe_ctx_need = P_VK_RT_CTX_NEED_ALL;
    uint32_t pipe_hints    = 0u;
    if (!is_lib) {
        pipe_ctx_need = P_VK_RT_CTX_NEED_KNOWN | scanned_ctx;
        if ((present_bits & RT_PRESENT_RINT) == 0u)       pipe_hints |= P_VK_RT_PIPE_HINT_NO_RINT;
        if ((present_bits & RT_PRESENT_RAHIT) == 0u)      pipe_hints |= P_VK_RT_PIPE_HINT_NO_RAHIT;
        if ((present_bits & RT_PRESENT_LIVE_RMISS) == 0u) pipe_hints |= P_VK_RT_PIPE_HINT_NO_LIVE_RMISS;
    }
    for (uint32_t i = 0u; i < pkt->stage_count; i++) np.stage_mod_ids[i] = own_stages[i].mod_id;
    int try_mono = (!is_lib && pkt->lib_count == 0u && np.max_rec <= 1u &&
                    tot_sc <= P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES &&
                    (present_bits & (RT_PRESENT_RCALL | RT_PRESENT_NON_RGEN_TRACE)) == 0u);
    int rc = BS_FORGE_ERR_INVALID;
    int mono_ok = 0;
    if (try_mono) {
        rc = rt_try_build_mono_pipe(rt, pkt->pl_id, own_stages, pkt->stage_count,
                                    pipe_ctx_need, pipe_hints, np.stage_types,
                                    &np.cpso_slot, &np.cpso_gen);
        mono_ok = (rc == BS_FORGE_OK);
    }
    if (mono_ok) {
        bs_mem_host_free(rt->mem, own_info);
        if (pkt->group_count > 0u) {
            (void)bs_mem_copy(rt->mem, all_groups, (uint64_t)tot_gc * sizeof(vk_wire_rt_group_t),
                              own_groups, (uint64_t)pkt->group_count * sizeof(vk_wire_rt_group_t));
        }
    } else {
        if (!is_lib && !rt_ensure_entry_lib(rt)) {
            rc = BS_FORGE_ERR_INVALID;
        } else {
            rc = rt_compile_stage_bins(rt, pkt->vrt_id, pkt->pl_id, own_stages, pkt->stage_count,
                                       own_info, pipe_ctx_need, pipe_hints,
                                       np.bin_slots, np.bin_gens, np.stage_types);
        }
        bs_mem_host_free(rt->mem, own_info);
        if (rc == BS_FORGE_OK) {
            if (pkt->group_count > 0u) {
                (void)bs_mem_copy(rt->mem, all_groups, (uint64_t)tot_gc * sizeof(vk_wire_rt_group_t),
                                  own_groups, (uint64_t)pkt->group_count * sizeof(vk_wire_rt_group_t));
            }
            rt_append_pipe_libs(rt, lib_ids, pkt->lib_count, pkt->stage_count, pkt->group_count,
                                &np, all_noop, all_groups);
            if (!is_lib) {
                rc = rt_link_pipe_pso_vft(rt, np.max_rec, np.pipe_flags_rt, np.stage_types, tot_sc,
                                          np.bin_slots, np.bin_gens,
                                          &np.cpso_slot, &np.cpso_gen, &np.vft_slot, &np.vft_gen);
            }
        }
    }
    if (rc != BS_FORGE_OK) {
        bs_nibbler_fault(rt->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "rt_fallback_or_err", __func__,
                         pkt->vrt_id, tot_sc, BS_NIB_FMT_I32, "rc", (uint32_t)rc);
        bs_mem_host_free(rt->mem, all_noop);
        bs_mem_host_free(rt->mem, all_groups);
        rt_release_pipe_entry(rt, &np, rt_frame_n(rt) + VK_RETIRE_FRAME_MARGIN);
        return rc;
    }
    if (tot_gc > 0u) {
        rt_build_sbt_handles(pkt->vrt_id, tot_sc, np.stage_types, all_noop, all_groups, tot_gc, np.handles);
    }
    if (is_lib) {
        np.stage_noop = all_noop;
        np.groups     = all_groups;
    } else {
        bs_mem_host_free(rt->mem, all_noop);
        bs_mem_host_free(rt->mem, all_groups);
    }
    rt->pipes[pkt->vrt_id] = np;
    return BS_FORGE_OK;
}

void p_vk_rt_pipes_destroy_pipe(p_vk_rt_pipes_t *rt, uint32_t vrt_id) {
    if (!rt || !rt->pipes || vrt_id == 0u || vrt_id >= VK_MAX_HOST_RT_PSO) return;
    if (rt->cur_vrt_id == vrt_id) rt->cur_vrt_id = 0u;
    rt_release_pipe_entry(rt, &rt->pipes[vrt_id], rt_frame_n(rt) + VK_RETIRE_FRAME_MARGIN);
    if (rt->rt_pso_pool) vk_id_pool_free(rt->rt_pso_pool, vrt_id);
}

int p_vk_rt_pipes_get_group_handles(const p_vk_rt_pipes_t *rt, uint32_t vrt_id,
                                     uint32_t first_group, uint32_t group_count,
                                     void *out_buf, uint32_t out_cap, uint32_t *out_bytes) {
    if (out_bytes) *out_bytes = 0u;
    if (!rt || !rt->pipes || !out_buf || vrt_id == 0u || vrt_id >= VK_MAX_HOST_RT_PSO) return BS_FORGE_ERR_INVALID;
    const vk_host_rt_pipe_t *p = &rt->pipes[vrt_id];
    if (!p->valid || !p->handles || first_group > p->group_count || group_count > p->group_count - first_group) {
        return BS_FORGE_ERR_INVALID;
    }
    uint64_t need = (uint64_t)group_count * VK_RT_SBT_HANDLE_SIZE;
    if (need > (uint64_t)out_cap) return BS_FORGE_ERR_INVALID;
    if (need > 0ull) {
        (void)bs_mem_copy(rt->mem, out_buf, out_cap, p->handles + first_group, need);
    }
    if (out_bytes) *out_bytes = (uint32_t)need;
    return BS_FORGE_OK;
}

void p_vk_rt_pipes_bind_pipe(p_vk_rt_pipes_t *rt, uint32_t vrt_id) {
    if (!rt) return;
    rt->cur_vrt_id = (vrt_id < VK_MAX_HOST_RT_PSO) ? vrt_id : 0u;
}

void p_vk_rt_pipes_set_stack_size(p_vk_rt_pipes_t *rt, uint32_t stack_bytes) {
    if (!rt) return;
    rt->cur_stack_size = stack_bytes;
    if (stack_bytes > 32u * 256u) {
        bs_nibbler_fault(rt->d.nibbler, "subsys.vk", BS_NIB_LEVEL_WARN, "rt_stack_size_cap", __func__,
                         rt->cur_vrt_id, 0u, BS_NIB_FMT_U32, "stack_bytes", stack_bytes);
    }
}

void p_vk_rt_pipes_reset_cmdbuf_state(p_vk_rt_pipes_t *rt) {
    if (!rt) return;
    rt->cur_vrt_id     = 0u;
    rt->cur_stack_size = 0u;
}

static void rt_fill_sbt_entry(p_vk_kit_buffer_t *mm, const vk_wire_sbt_region_t *reg,
                              uint32_t byte_off, bs_tongs_entry_t *e) {
    bs_buf_id bid = { 0ull };
    uint32_t vslot = 0u;
    uint64_t off = 0ull;
    e->byte_offset = byte_off;
    if (reg && reg->device_addr != 0ull && reg->size != 0ull &&
        p_vk_rt_serial_decode_bda(mm, reg->device_addr, &bid, &vslot, &off)) {
        e->kind       = BS_TONGS_KIND_BUFFER;
        e->handle_raw = bid.raw;
        e->extra_u64  = off;
        e->diag_slot  = vslot;
        e->diag_gen   = 1u;
    } else {
        e->kind       = BS_TONGS_KIND_RAW_U64;
        e->handle_raw = 0ull;
        e->extra_u64  = 0ull;
        e->diag_slot  = 0u;
        e->diag_gen   = 0u;
    }
}

static uint64_t rt_pack_sbt_meta(const vk_wire_sbt_region_t *reg) {
    if (!reg || reg->device_addr == 0ull || reg->size == 0ull) return 0ull;
    uint64_t st = reg->stride & 0xFFFFFFFFull;
    uint64_t sz = (reg->size > 0xFFFFFFFFull) ? 0xFFFFFFFFull : reg->size;
    return st | (sz << 32);
}

static const vk_host_rt_pipe_t *rt_prepare_trace_env(p_vk_rt_pipes_t *rt, const vk_wire_sbt_region_t *rgen,
                                                     const vk_wire_sbt_region_t *miss, const vk_wire_sbt_region_t *hit,
                                                     const vk_wire_sbt_region_t *call, uint32_t w, uint32_t h,
                                                     uint32_t d, const uint8_t push_buf[256], uint32_t alloc_bytes,
                                                     uint32_t *out_base_off) {
    if (!rt || !rt->pipes || rt->cur_vrt_id == 0u || rt->cur_vrt_id >= VK_MAX_HOST_RT_PSO ||
        !rt->d.pipes || !rt->d.desc || !rt->d.mm) {
        return NULL;
    }
    const vk_host_rt_pipe_t *pipe = &rt->pipes[rt->cur_vrt_id];
    if (!pipe->valid || pipe->cpso_slot == 0u) return NULL;
    if (rt->d.quiesce)    rt->d.quiesce(rt->d.cb_ctx, VK_PASS_QUIESCE_ALL);
    if (rt->d.sync_ycbcr) rt->d.sync_ycbcr(rt->d.cb_ctx);
    p_vk_descriptors_sync_rt_tex_epoch(rt->d.desc);
    p_vk_descriptors_flush_bda(rt->d.desc);
    p_vk_descriptors_flush_bindless(rt->d.desc);
    uint32_t base_off = 0u;
    if (!rt_ring_alloc(rt, &rt->env_ring, alloc_bytes, &base_off)) return NULL;
    bs_buf_id env_buf = rt->env_ring.ring.buf_id;
    uint8_t *ring_cpu = (uint8_t *)p_vk_kit_buffer_buf_cpu_ptr(rt->d.mm, env_buf, NULL);
    if (!ring_cpu) return NULL;
    (void)bs_mem_zero(rt->mem, ring_cpu + base_off, alloc_bytes);
    if (push_buf) (void)bs_mem_copy(rt->mem, ring_cpu + base_off + 256u, 256u, push_buf, 256u);
    uint32_t dyn_offs[32];
    (void)bs_mem_zero(rt->mem, dyn_offs, sizeof(dyn_offs));
    uint8_t  ab_valid[8] = {0};
    uint32_t ab_off[8]   = {0};
    p_vk_descriptors_get_bp_argbufs(rt->d.desc, VK_DESC_BP_RT, ab_valid, ab_off);
    (void)p_vk_descriptors_get_bp_dyn_offsets(rt->d.desc, VK_DESC_BP_RT, dyn_offs);
    uint64_t heap_gpu = p_vk_descriptors_heap_gpu_addr(rt->d.desc);
    uint64_t bda_gpu  = p_vk_descriptors_bda_gpu_addr(rt->d.desc);
    uint64_t bl_gpu   = p_vk_descriptors_bindless_gpu_addr(rt->d.desc);
    (void)bs_mem_copy(rt->mem, ring_cpu + base_off + 512u, 128u, dyn_offs, 128u);

    bs_tongs_entry_t ents[24];
    (void)bs_mem_zero(rt->mem, ents, sizeof(ents));
    for (uint32_t s = 0u; s < 8u; s++) {
        ents[s].byte_offset = base_off + s * 8u;
        if (ab_valid[s] && heap_gpu != 0ull) {
            ents[s].kind      = BS_TONGS_KIND_RAW_U64;
            ents[s].extra_u64 = heap_gpu + (uint64_t)ab_off[s];
        } else {
            ents[s].kind = BS_TONGS_KIND_BUFFER;
        }
    }
    uint64_t vft_h = (pipe->vft_slot != 0u)
                         ? p_vk_kit_pipe_resolve_vft(rt->d.pipes, pipe->vft_slot, pipe->vft_gen).raw
                         : 0ull;
    ents[8]  = (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER, base_off + 64u, env_buf.raw, (uint64_t)base_off + 256ull, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen };
    ents[9]  = (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER, base_off + 72u, env_buf.raw, (uint64_t)base_off + 512ull, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen };
    ents[10] = (bda_gpu != 0ull)
                   ? (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 80u, 0ull, bda_gpu, 0u, 0u }
                   : (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER,  base_off + 80u, 0ull, 0ull,    0u, 0u };
    ents[11] = (bl_gpu != 0ull)
                   ? (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 88u, 0ull, bl_gpu,  0u, 0u }
                   : (bs_tongs_entry_t){ BS_TONGS_KIND_BUFFER,  base_off + 88u, 0ull, 0ull,    0u, 0u };
    ents[12] = (bs_tongs_entry_t){ BS_TONGS_KIND_BINDLESS_TEX,   base_off + 96u,  0ull,  0ull, 0u, 0u };
    ents[13] = (pipe->vft_slot != 0u)
                   ? (bs_tongs_entry_t){ BS_TONGS_KIND_VIS_FUNC_TABLE, base_off + 104u, vft_h, 0ull, pipe->vft_slot, pipe->vft_gen }
                   : (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64,        base_off + 104u, 0ull,  0ull, 0u, 0u };
    rt_fill_sbt_entry(rt->d.mm, rgen, base_off + 112u, &ents[14]);
    rt_fill_sbt_entry(rt->d.mm, miss, base_off + 120u, &ents[15]);
    rt_fill_sbt_entry(rt->d.mm, hit,  base_off + 128u, &ents[16]);
    rt_fill_sbt_entry(rt->d.mm, call, base_off + 136u, &ents[17]);
    ents[18] = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 144u, 0ull, rt_pack_sbt_meta(miss), 0u, 0u };
    ents[19] = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 152u, 0ull, rt_pack_sbt_meta(hit),  0u, 0u };
    ents[20] = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 160u, 0ull, rt_pack_sbt_meta(call), 0u, 0u };
    ents[21] = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 168u, 0ull, (uint64_t)pipe->stage_count | ((uint64_t)pipe->pipe_flags_rt << 32), 0u, 0u };
    ents[22] = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 176u, 0ull, (uint64_t)w | ((uint64_t)h << 32), 0u, 0u };
    ents[23] = (bs_tongs_entry_t){ BS_TONGS_KIND_RAW_U64, base_off + 184u, 0ull, (uint64_t)d, 0u, 0u };
    (void)p_vk_descriptors_write_batch(rt->d.desc, env_buf, ents, 24u);
    *out_base_off = base_off;
    return pipe;
}

void p_vk_rt_pipes_trace_rays(p_vk_rt_pipes_t *rt, const vk_cmd_trace_rays_t *c, const uint8_t push_buf[256]) {
    if (!rt || !c || c->width == 0u || c->height == 0u || c->depth == 0u) return;
    struct bs_core_cmd_enc *enc = rt_enc(rt);
    if (!enc || !rt->d.pipes || !rt->d.frame || !rt->d.frame->enc_dispatch) return;
    uint32_t base_off = 0u;
    const vk_host_rt_pipe_t *pipe = rt_prepare_trace_env(
        rt, &c->rgen, &c->miss, &c->hit, &c->call, c->width, c->height, c->depth, push_buf, 768u, &base_off);
    if (!pipe) {
        bs_nibbler_fault(rt->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "rt_fallback_or_err", __func__,
                         rt->cur_vrt_id, 0u, BS_NIB_FMT_U32, "width", c->width);
        return;
    }
    rt_set_buf_arg(rt, enc, 20u, rt->env_ring.ring.buf_id, base_off, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen);
    int is_1d = (c->height == 1u && c->depth == 1u);
    uint32_t tg_x = is_1d ? ((c->width < 32u) ? c->width : 32u) : ((c->width < 8u) ? c->width : 8u);
    uint32_t tg_y = is_1d ? 1u : ((c->height < 8u) ? c->height : 8u);
    bs_core_dispatch_t dp = {
        pipe->cpso_slot, pipe->cpso_gen, c->width, c->height, c->depth,
        tg_x, tg_y, 1u | BS_CORE_DISPATCH_THREADS_BIT
    };
    rt_dispatch(rt, enc, &dp);
    if (rt->d.on_comp_dirty) rt->d.on_comp_dirty(rt->d.cb_ctx);
    vk_pass_hazards_mark_global_dirty(rt->d.hazards);
}

void p_vk_rt_pipes_trace_rays_indirect(p_vk_rt_pipes_t *rt, const vk_cmd_trace_rays_ind_t *c,
                                        const uint8_t push_buf[256]) {
    if (!rt || !c || c->indirect_addr == 0ull) return;
    struct bs_core_cmd_enc *enc = rt_enc(rt);
    if (!enc || !rt->d.pipes || !rt->d.frame ||
        !rt->d.frame->enc_dispatch || !rt->d.frame->enc_dispatch_indirect) return;
    bs_buf_id ind_buf = { 0ull };
    uint32_t islot = 0u;
    uint64_t ioff = 0ull;
    int is_ind2 = ((c->flags & VK_TRACE_RAYS_IND_FLAG_INDIRECT2) != 0u);
    if (!p_vk_rt_serial_decode_bda(rt->d.mm, c->indirect_addr, &ind_buf, &islot, &ioff) || ioff > 0xFFFFFFFFull ||
        !rt_ensure_util_cpso(rt, is_ind2 ? RT_UTIL_CPSO_IND2 : RT_UTIL_CPSO_IND)) {
        bs_nibbler_fault(rt->d.nibbler, "subsys.vk", BS_NIB_LEVEL_ERROR, "rt_fallback_or_err", __func__,
                         rt->cur_vrt_id, islot, BS_NIB_FMT_HEX, "ind_lo", (uint32_t)c->indirect_addr);
        return;
    }
    if (is_ind2 && rt->d.desc) (void)p_vk_descriptors_boot_bda_gpu(rt->d.desc);
    uint32_t base_off = 0u;
    const vk_host_rt_pipe_t *pipe = rt_prepare_trace_env(
        rt, &c->rgen, &c->miss, &c->hit, &c->call, 0u, 0u, 0u, push_buf, 1024u, &base_off);
    if (!pipe) return;
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT | BS_CORE_STAGE_BLIT_BIT,
                                    BS_CORE_STAGE_DISPATCH_BIT);
    }
    bs_buf_id env_buf = rt->env_ring.ring.buf_id;
    rt_set_buf_arg(rt, enc, 19u, ind_buf, (uint32_t)ioff, islot, 1u);
    rt_set_buf_arg(rt, enc, 20u, env_buf, base_off, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen);
    rt_set_buf_arg(rt, enc, 21u, env_buf, base_off + 768u, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen);
    if (is_ind2 && (!rt->d.desc || !p_vk_descriptors_bind_bda_table(rt->d.desc, enc, 22u))) {
        rt_set_buf_arg(rt, enc, 22u, env_buf, 0u, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen);
    }
    bs_core_dispatch_t prep = { is_ind2 ? VK_INT_RT_IND2_CPSO : VK_INT_RT_IND_CPSO, 1u, 1u, 1u, 1u, 1u, 1u, 1u };
    rt_dispatch(rt, enc, &prep);
    if (rt->d.rg) {
        rt->d.frame->emit_stage_barrier(rt->d.rg, enc, BS_CORE_STAGE_DISPATCH_BIT, BS_CORE_STAGE_DISPATCH_BIT);
    }
    rt_set_buf_arg(rt, enc, 20u, env_buf, base_off, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen);
    bs_cpso_id cid = p_vk_kit_pipe_wait_resolve_cpso(rt->d.pipes, pipe->cpso_slot, pipe->cpso_gen);
    bs_core_dispatch_indirect_t ind = {
        pipe->cpso_slot, pipe->cpso_gen, VK_INT_RT_ENV_RING_BUF, rt->env_ring.buf_gen,
        base_off + 768u, 1u, 1u, 1u | BS_CORE_DISPATCH_THREADS_BIT
    };
    rt->d.frame->enc_dispatch_indirect(enc, cid, env_buf, 0u, &ind);
    if (rt->d.on_comp_dirty) rt->d.on_comp_dirty(rt->d.cb_ctx);
    vk_pass_hazards_mark_global_dirty(rt->d.hazards);
}

uint32_t p_vk_rt_pipes_cur_id(const p_vk_rt_pipes_t *rt) {
    return rt ? rt->cur_vrt_id : 0u;
}

int p_vk_rt_pipes_get_info(const p_vk_rt_pipes_t *rt, uint32_t vrt_id, vk_rt_pipe_info_t *out_info) {
    if (!out_info) return 0;
    (void)bs_mem_zero(rt ? rt->mem : NULL, out_info, sizeof(*out_info));
    if (!rt || !rt->pipes || vrt_id == 0u || vrt_id >= VK_MAX_HOST_RT_PSO) return 0;
    const vk_host_rt_pipe_t *p = &rt->pipes[vrt_id];
    if (!p->valid) return 0;
    out_info->vrt_id        = vrt_id;
    out_info->pl_id         = p->pl_id;
    out_info->cpso_slot     = p->cpso_slot;
    out_info->cpso_gen      = p->cpso_gen;
    out_info->vft_slot      = p->vft_slot;
    out_info->vft_gen       = p->vft_gen;
    out_info->pipe_flags_rt = p->pipe_flags_rt;
    out_info->max_rec       = p->max_rec;
    out_info->stage_count   = p->stage_count;
    out_info->group_count   = p->group_count;
    out_info->is_library    = p->is_library;
    out_info->stage_types   = p->stage_types;
    out_info->stage_mod_ids = p->stage_mod_ids;
    return 1;
}
