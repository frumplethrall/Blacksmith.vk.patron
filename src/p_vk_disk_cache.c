/*
 * Blacksmith/patrons/patron_vk/src/p_vk_disk_cache.c
 * Layer-0 opaque deep module owning a bounded bs_mem circular RAM ring for
 * SPIR-V -> AIR payloads, dynamic compiled pipeline signature set, optional
 * opt-in disk persistence, and Vulkan VkPipelineCache blob codec.
 *
 * Pure C11, compiled with -Wall -Wextra -Werror -fvisibility=hidden, ZERO mutable globals.
 */
#include "p_vk_disk_cache.h"
#include "bs_smelter.h"
#include "bs_bellows_hash.h"
#include "bs_bellows_lock.h"
#include "bs_bellows_mem_ops.h"
#include "bs_nibbler.h"
#include "bs_bellows_os.h"

#include <stdlib.h>
#include <string.h>

#define VK_IR_RING_DEFAULT_BYTES (128u * 1024u * 1024u)
#define VK_IR_RING_MIN_BYTES     (64u * 1024u)
#define VK_IR_RING_MAX_BYTES     (512u * 1024u * 1024u)
#define VK_IR_SLOT_MIN_CAP       1024u
#define VK_IR_SLOT_MAX_CAP       32768u
#define VK_IR_SIG_INIT_CAP       4096u
#define VK_IR_SIG_MAX_CAP        (1u << 20)
#define VK_IR_DISK_MAGIC         0x4352494Bu /* "KIRC" */
#define VK_IR_DISK_VER           BS_SMELTER_CACHE_EPOCH
_Static_assert(BS_SMELTER_CACHE_EPOCH < 0xFB00u, "BS_SMELTER_CACHE_EPOCH must fit in UUID[14..15]");

/* Blacksmith Vulkan 1.4 ARM64 pipeline cache UUID (locked to BS_SMELTER_CACHE_EPOCH so disk & VkPipelineCache cannot drift). */
static constexpr uint8_t kVkBlacksmithCacheUuid[16] = {
    'B','L','A','C','K','S','M','I','T','H','V','K','1','4',
    (uint8_t)(0x04u + ((VK_IR_DISK_VER >> 8) & 0xFFu)),
    (uint8_t)(VK_IR_DISK_VER & 0xFFu)
};

typedef struct vk_ir_disk_hdr {
    uint32_t magic;
    uint32_t ver;
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t pipe_sig;
    uint8_t  kind;   /* 0=CS, 1=GFX, 2=TESS, 3=MESH */
    uint8_t  flags;  /* bit0=p0_is_air, bit1=p1_is_air, bit2=has_p0, bit3=has_p1, bit4=p0_no_disc_ts, bit5=p1_no_disc_ts, bit6=p1_no_spec */
    uint8_t  ver0;
    uint8_t  ver1;
    uint16_t fs_cm;  /* bit 8 (0x100) = valid; bits 0..7 = declared [[color(0..7)]] */
    uint8_t  pad[2];
    uint32_t wg[3];
    uint32_t len0;
    uint32_t len1;
    uint32_t crc;
} vk_ir_disk_hdr_t;

typedef struct vk_ir_cache_entry {
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t pipe_sig;
    uint64_t ring_end;
    uint32_t ring_off;
    uint32_t len0;
    uint32_t len1;
    uint32_t wg[3];
    uint16_t fs_cm;
    uint8_t  kind;
    uint8_t  flags;
    uint8_t  ver0;
    uint8_t  ver1;
    uint8_t  pad_[2];
} vk_ir_cache_entry_t;

struct p_vk_disk_cache {
    bs_mem_t            *mem;
    bs_nibbler_t        *nibbler;
    bs_lock_t            mtx;
    bs_os_file_t        *fp;

    /* Fixed-budget circular payload ring + FIFO entry pool + tombstone-free hash index */
    uint8_t             *ring_buf;
    uint32_t             ring_cap;
    uint64_t             ring_head;
    uint64_t             ring_tail;
    vk_ir_cache_entry_t *entries;
    uint32_t            *hash_tbl; /* entry_idx + 1 (0 = empty) */
    uint32_t             slot_cap;
    uint32_t             hash_cap;
    uint64_t             fifo_head;
    uint64_t             fifo_tail;

    /* Dynamic open-addressed set of compiled pipeline signatures */
    uint64_t            *compiled_sigs;
    uint32_t             sig_cap;
    uint32_t             sig_count;

    uint32_t             disk_loaded_count;
    uint32_t             hits;
    uint32_t             misses;
    uint32_t             evictions;

    uint8_t             *snap;
    uint32_t             snap_len;
    uint8_t             *up_buf;
    uint32_t             up_cap;
    uint32_t             up_len;
};

/* ---------------- Hashing Helpers (backed by Layer-0 bs_hash) ---------------- */

static uint64_t hash_spec_array(uint64_t h, const vk_wire_spec_const_t *sp, uint32_t cnt) {
    if (!sp) return h;
    for (uint32_t i = 0u; i < cnt; i++) {
        h = bs_hash_fnv64_u64(h, (uint64_t)sp[i].constant_id);
        h = bs_hash_fnv64_u64(h, (uint64_t)sp[i].byte_size);
        h = bs_hash_fnv64_u64(h, sp[i].value_u64);
    }
    return h;
}

uint64_t p_vk_disk_cache_hash_specs(int is_compute,
                                  const vk_wire_spec_const_t *s0, uint32_t c0,
                                  const vk_wire_spec_const_t *s1, uint32_t c1) {
    uint64_t h = hash_spec_array(BS_HASH_FNV64_SEED, s0, c0);
    if (!is_compute) {
        h = bs_hash_fnv64_u64(h, 0xA5A5A5A5ull);
        h = hash_spec_array(h, s1, c1);
    }
    return h;
}

static uint32_t pcache_crc32(const uint8_t *p0, uint32_t n0, const uint8_t *p1, uint32_t n1) {
    uint32_t h = bs_hash_fnv32_bytes(BS_HASH_FNV32_SEED, p0, (size_t)n0);
    return bs_hash_fnv32_bytes(h, p1, (size_t)n1);
}

static uint32_t pcache_hash_slot(uint64_t klo, uint32_t cap) {
    return (uint32_t)(klo ^ (klo >> 32)) & (cap - 1u);
}

/* ---------------- Dynamic Compiled Signature Set ---------------- */

static int pcache_sig_grow_locked(p_vk_disk_cache_t *pc) {
    if (pc->sig_cap >= VK_IR_SIG_MAX_CAP) return 0;
    uint32_t new_cap = pc->sig_cap * 2u;
    uint64_t *ntbl = (uint64_t *)bs_mem_host_calloc(pc->mem, new_cap, sizeof(uint64_t));
    if (!ntbl) return 0;
    uint32_t nmask = new_cap - 1u;
    for (uint32_t i = 0u; i < pc->sig_cap; i++) {
        uint64_t s = pc->compiled_sigs[i];
        if (s == 0ull) continue;
        uint32_t idx = (uint32_t)(s ^ (s >> 32)) & nmask;
        for (uint32_t p = 0u; p < new_cap; p++) {
            uint32_t pos = (idx + p) & nmask;
            if (ntbl[pos] == 0ull) { ntbl[pos] = s; break; }
        }
    }
    bs_mem_host_free(pc->mem, pc->compiled_sigs);
    pc->compiled_sigs = ntbl;
    pc->sig_cap       = new_cap;
    return 1;
}

static void pcache_sig_insert_locked(p_vk_disk_cache_t *pc, uint64_t sig) {
    if (!pc || !pc->compiled_sigs || sig == 0ull || pc->sig_cap == 0u) return;
    if ((pc->sig_count + 1u) * 2u >= pc->sig_cap) {
        (void)pcache_sig_grow_locked(pc);
    }
    uint32_t mask = pc->sig_cap - 1u;
    uint32_t idx  = (uint32_t)(sig ^ (sig >> 32)) & mask;
    for (uint32_t p = 0u; p < pc->sig_cap; p++) {
        uint32_t pos = (idx + p) & mask;
        uint64_t cur = pc->compiled_sigs[pos];
        if (cur == sig) return;
        if (cur == 0ull) {
            pc->compiled_sigs[pos] = sig;
            pc->sig_count++;
            return;
        }
    }
}

/* ---------------- Tombstone-Free Hash Index & Circular Ring ---------------- */

static uint32_t pcache_hash_find_locked(const p_vk_disk_cache_t *pc, uint8_t kind, uint64_t klo, uint64_t khi) {
    if (!pc->hash_tbl || pc->hash_cap == 0u) return UINT32_MAX;
    uint32_t mask = pc->hash_cap - 1u;
    uint32_t base = pcache_hash_slot(klo, pc->hash_cap);
    for (uint32_t p = 0u; p < pc->hash_cap; p++) {
        uint32_t val = pc->hash_tbl[(base + p) & mask];
        if (val == 0u) return UINT32_MAX;
        const vk_ir_cache_entry_t *e = &pc->entries[val - 1u];
        if (e->key_lo == klo && e->key_hi == khi && e->kind == kind) return val - 1u;
    }
    return UINT32_MAX;
}

static void pcache_hash_insert_locked(p_vk_disk_cache_t *pc, uint32_t entry_idx) {
    uint32_t mask = pc->hash_cap - 1u;
    uint32_t base = pcache_hash_slot(pc->entries[entry_idx].key_lo, pc->hash_cap);
    for (uint32_t p = 0u; p < pc->hash_cap; p++) {
        uint32_t pos = (base + p) & mask;
        if (pc->hash_tbl[pos] == 0u) {
            pc->hash_tbl[pos] = entry_idx + 1u;
            return;
        }
    }
}

static void pcache_hash_remove_locked(p_vk_disk_cache_t *pc, uint32_t entry_idx) {
    uint32_t mask = pc->hash_cap - 1u;
    uint32_t base = pcache_hash_slot(pc->entries[entry_idx].key_lo, pc->hash_cap);
    uint32_t hole = UINT32_MAX;
    for (uint32_t p = 0u; p < pc->hash_cap; p++) {
        uint32_t pos = (base + p) & mask;
        uint32_t val = pc->hash_tbl[pos];
        if (val == 0u) return;
        if (val == entry_idx + 1u) { hole = pos; break; }
    }
    if (hole == UINT32_MAX) return;
    uint32_t scan = hole;
    for (;;) {
        scan = (scan + 1u) & mask;
        uint32_t sval = pc->hash_tbl[scan];
        if (sval == 0u) {
            pc->hash_tbl[hole] = 0u;
            return;
        }
        uint32_t ideal = pcache_hash_slot(pc->entries[sval - 1u].key_lo, pc->hash_cap);
        if (((scan - ideal) & mask) >= ((scan - hole) & mask)) {
            pc->hash_tbl[hole] = sval;
            hole = scan;
        }
    }
}

static void pcache_evict_oldest_locked(p_vk_disk_cache_t *pc) {
    if (pc->fifo_tail >= pc->fifo_head) return;
    uint32_t old_idx = (uint32_t)(pc->fifo_tail % (uint64_t)pc->slot_cap);
    pcache_hash_remove_locked(pc, old_idx);
    pc->ring_tail = pc->entries[old_idx].ring_end;
    pc->fifo_tail++;
    if (pc->fifo_tail == pc->fifo_head) {
        pc->ring_tail = pc->ring_head;
    }
    pc->evictions++;
}

static int pcache_ring_insert_locked(p_vk_disk_cache_t *pc, const vk_ir_disk_hdr_t *hdr,
                                     const uint8_t *p0, const uint8_t *p1) {
    if (hdr->pipe_sig != 0ull) {
        pcache_sig_insert_locked(pc, hdr->pipe_sig);
    }
    if (!pc->entries || !pc->hash_tbl || !pc->ring_buf || pc->ring_cap == 0u) return 0;

    uint32_t existing = pcache_hash_find_locked(pc, hdr->kind, hdr->key_lo, hdr->key_hi);
    if (existing != UINT32_MAX) {
        if (pc->entries[existing].pipe_sig == 0ull && hdr->pipe_sig != 0ull) {
            pc->entries[existing].pipe_sig = hdr->pipe_sig;
        }
        return 0;
    }

    uint64_t tot = (uint64_t)hdr->len0 + (uint64_t)hdr->len1;
    if (tot > (uint64_t)pc->ring_cap) return 0;

    uint32_t off  = (uint32_t)(pc->ring_head % (uint64_t)pc->ring_cap);
    uint32_t pad  = (tot > 0ull && (uint64_t)off + tot > (uint64_t)pc->ring_cap)
                        ? (pc->ring_cap - off) : 0u;
    uint64_t need = (uint64_t)pad + tot;

    while ((pc->fifo_head - pc->fifo_tail) >= (uint64_t)pc->slot_cap ||
           (pc->ring_head + need - pc->ring_tail) > (uint64_t)pc->ring_cap) {
        if (pc->fifo_tail >= pc->fifo_head) {
            pc->ring_tail = pc->ring_head;
            break;
        }
        pcache_evict_oldest_locked(pc);
    }

    uint32_t dst_off = (pad > 0u) ? 0u : off;
    if (hdr->len0 > 0u && p0) {
        (void)bs_mem_copy(pc->mem, pc->ring_buf + dst_off, pc->ring_cap - dst_off, p0, hdr->len0);
    }
    if (hdr->len1 > 0u && p1) {
        (void)bs_mem_copy(pc->mem, pc->ring_buf + dst_off + hdr->len0,
                          pc->ring_cap - dst_off - hdr->len0, p1, hdr->len1);
    }

    uint32_t slot_idx = (uint32_t)(pc->fifo_head % (uint64_t)pc->slot_cap);
    vk_ir_cache_entry_t *e = &pc->entries[slot_idx];
    e->key_lo   = hdr->key_lo;
    e->key_hi   = hdr->key_hi;
    e->pipe_sig = hdr->pipe_sig;
    e->ring_end = pc->ring_head + need;
    e->ring_off = dst_off;
    e->len0     = hdr->len0;
    e->len1     = hdr->len1;
    e->wg[0]    = hdr->wg[0];
    e->wg[1]    = hdr->wg[1];
    e->wg[2]    = hdr->wg[2];
    e->fs_cm    = hdr->fs_cm;
    e->kind     = hdr->kind;
    e->flags    = hdr->flags;
    e->ver0     = hdr->ver0;
    e->ver1     = hdr->ver1;

    pc->ring_head += need;
    pcache_hash_insert_locked(pc, slot_idx);
    pc->fifo_head++;
    return 1;
}

/* ---------------- Opt-In Disk Persistence & VkPipelineCache Codec ---------------- */

static void pcache_load_disk(p_vk_disk_cache_t *pc, const char *path) {
    int need_truncate = 0;
    int tail_corrupt  = 0;
    int64_t valid_end = 0;
    uint32_t loaded   = 0u;
    uint8_t *scratch  = NULL;
    size_t   sc_cap   = 0u;

    bs_os_file_t *rf = bs_os_file_open(path, BS_OS_FILE_READ);
    if (rf) {
        vk_ir_disk_hdr_t hdr;
        while (bs_os_file_read(rf, &hdr, sizeof(hdr)) == sizeof(hdr)) {
            if (hdr.magic != VK_IR_DISK_MAGIC || hdr.ver != VK_IR_DISK_VER) {
                if (loaded == 0u) need_truncate = 1;
                break;
            }
            if (hdr.len0 > 6u * 1024u * 1024u || hdr.len1 > 6u * 1024u * 1024u) {
                if (loaded == 0u) need_truncate = 1;
                break;
            }
            size_t tot = (size_t)hdr.len0 + (size_t)hdr.len1;
            if (tot > sc_cap) {
                bs_mem_host_free(pc->mem, scratch);
                scratch = (uint8_t *)bs_mem_host_alloc(pc->mem, (uint64_t)tot, 16u);
                sc_cap  = scratch ? tot : 0u;
                if (!scratch) break;
            }
            if (tot && bs_os_file_read(rf, scratch, tot) != tot) break;
            const uint8_t *p0 = (hdr.len0 > 0u) ? scratch : NULL;
            const uint8_t *p1 = (hdr.len1 > 0u) ? (scratch + hdr.len0) : NULL;
            if (pcache_crc32(p0, hdr.len0, p1, hdr.len1) != hdr.crc) {
                if (loaded == 0u) need_truncate = 1;
                break;
            }
            (void)pcache_ring_insert_locked(pc, &hdr, p0, p1);
            loaded++;
            int64_t cur_pos = bs_os_file_tell(rf);
            if (cur_pos > valid_end) valid_end = cur_pos;
        }
        int64_t file_end = (bs_os_file_seek(rf, 0, BS_OS_SEEK_END) == 0) ? bs_os_file_tell(rf) : valid_end;
        if (loaded == 0u) need_truncate = 1;
        else if (file_end > valid_end) tail_corrupt = 1;
        (void)bs_os_file_close(rf);
    }
    bs_mem_host_free(pc->mem, scratch);

    pc->disk_loaded_count = loaded;
    if (tail_corrupt && !need_truncate) {
        if (bs_os_truncate(path, (uint64_t)valid_end) != 0) {
            pc->fp = NULL;
            return;
        }
        bs_nibbler_fault(pc->nibbler, "subsys.vk.cache", BS_NIB_LEVEL_WARN, "ir_cache_tail_recovered",
                         __func__, loaded, (uint32_t)valid_end, BS_NIB_FMT_U32, "entries", loaded);
    }
    pc->fp = bs_os_file_open(path, need_truncate ? BS_OS_FILE_WRITE_TRUNC : BS_OS_FILE_APPEND);
}

static void pcache_write_vk_header(bs_mem_t *mem, uint8_t *dst) {
    uint32_t h0 = 32u, h1 = 1u, vid = 0x106Bu, did = 0xA010u;
    (void)bs_mem_copy(mem, dst + 0u,  32u, &h0,  4u);
    (void)bs_mem_copy(mem, dst + 4u,  28u, &h1,  4u);
    (void)bs_mem_copy(mem, dst + 8u,  24u, &vid, 4u);
    (void)bs_mem_copy(mem, dst + 12u, 20u, &did, 4u);
    (void)bs_mem_copy(mem, dst + 16u, 16u, kVkBlacksmithCacheUuid, 16u);
}

static void pcache_serialize_empty(uint8_t *dst, uint32_t cap,
                                   uint32_t *out_bytes, uint32_t *out_cnt, uint32_t *out_status) {
    *out_bytes  = 32u;
    *out_cnt    = 0u;
    *out_status = 0u;
    if (dst) {
        if (cap < 32u) {
            *out_bytes  = 0u;
            *out_status = 1u; /* VK_INCOMPLETE */
            return;
        }
        pcache_write_vk_header(NULL, dst);
    }
}

static void pcache_serialize_locked(p_vk_disk_cache_t *pc, uint8_t *dst, uint32_t cap,
                                    uint32_t *out_bytes, uint32_t *out_cnt, uint32_t *out_status) {
    *out_bytes  = 0u;
    *out_cnt    = 0u;
    *out_status = 0u;
    if (!pc) return;
    if (dst && cap < 32u) {
        *out_status = 1u; /* VK_INCOMPLETE */
        return;
    }
    if (dst) pcache_write_vk_header(pc->mem, dst);

    uint32_t pos = 32u;
    uint32_t cnt = 0u;
    if (pc->entries && pc->ring_buf) {
        for (uint64_t seq = pc->fifo_tail; seq < pc->fifo_head; seq++) {
            const vk_ir_cache_entry_t *e = &pc->entries[seq % (uint64_t)pc->slot_cap];
            uint64_t rec_sz = (uint64_t)sizeof(vk_ir_disk_hdr_t) + (uint64_t)e->len0 + (uint64_t)e->len1;
            if (rec_sz > 0x10000000ull || (uint64_t)pos + rec_sz > 0x7FFFFFFFull) continue;
            if (dst) {
                if (pos + (uint32_t)rec_sz > cap) {
                    *out_status = 1u; /* VK_INCOMPLETE */
                    break;
                }
                const uint8_t *p0 = (e->len0 > 0u) ? (pc->ring_buf + e->ring_off) : NULL;
                const uint8_t *p1 = (e->len1 > 0u) ? (pc->ring_buf + e->ring_off + e->len0) : NULL;
                vk_ir_disk_hdr_t hdr;
                (void)bs_mem_zero(pc->mem, &hdr, sizeof(hdr));
                hdr.magic    = VK_IR_DISK_MAGIC;
                hdr.ver      = VK_IR_DISK_VER;
                hdr.key_lo   = e->key_lo;
                hdr.key_hi   = e->key_hi;
                hdr.pipe_sig = e->pipe_sig;
                hdr.kind     = e->kind;
                hdr.flags    = e->flags;
                hdr.ver0     = e->ver0;
                hdr.ver1     = e->ver1;
                hdr.fs_cm    = e->fs_cm;
                hdr.wg[0]    = e->wg[0];
                hdr.wg[1]    = e->wg[1];
                hdr.wg[2]    = e->wg[2];
                hdr.len0     = e->len0;
                hdr.len1     = e->len1;
                hdr.crc      = pcache_crc32(p0, e->len0, p1, e->len1);
                (void)bs_mem_copy(pc->mem, dst + pos, cap - pos, &hdr, sizeof(hdr));
                pos += (uint32_t)sizeof(hdr);
                if (e->len0 > 0u && p0) { (void)bs_mem_copy(pc->mem, dst + pos, cap - pos, p0, e->len0); pos += e->len0; }
                if (e->len1 > 0u && p1) { (void)bs_mem_copy(pc->mem, dst + pos, cap - pos, p1, e->len1); pos += e->len1; }
                cnt++;
            } else {
                pos += (uint32_t)rec_sz;
                cnt++;
            }
        }
    }
    *out_bytes = pos;
    *out_cnt   = cnt;
}

static uint32_t pcache_choose_slot_cap(uint32_t ring_bytes) {
    uint32_t est = ring_bytes / 4096u;
    uint32_t cap = VK_IR_SLOT_MIN_CAP;
    while (cap < est && cap < VK_IR_SLOT_MAX_CAP) cap <<= 1u;
    return cap;
}

/* ---------------- Public Lifecycle & API ---------------- */

p_vk_disk_cache_t *p_vk_disk_cache_create(const p_vk_disk_cache_cfg_t *cfg) {
    bs_mem_t *mem = cfg ? cfg->mem : NULL;
    p_vk_disk_cache_t *pc = (p_vk_disk_cache_t *)bs_mem_host_calloc(mem, 1u, sizeof(*pc));
    if (!pc) return NULL;
    pc->mem     = mem;
    pc->nibbler = cfg ? cfg->nibbler : NULL;
    pc->mtx      = (bs_lock_t)BS_LOCK_INIT;

    uint32_t budget = (cfg && cfg->ram_budget_bytes > 0u) ? cfg->ram_budget_bytes : VK_IR_RING_DEFAULT_BYTES;
    if (budget < VK_IR_RING_MIN_BYTES) budget = VK_IR_RING_MIN_BYTES;
    if (budget > VK_IR_RING_MAX_BYTES) budget = VK_IR_RING_MAX_BYTES;
    uint32_t slot_cap = pcache_choose_slot_cap(budget);
    uint32_t hash_cap = slot_cap * 2u;

    pc->ring_cap      = budget;
    pc->slot_cap      = slot_cap;
    pc->hash_cap      = hash_cap;
    pc->sig_cap       = VK_IR_SIG_INIT_CAP;
    pc->ring_buf      = (uint8_t *)bs_mem_host_alloc(mem, (uint64_t)budget, 16u);
    pc->entries       = (vk_ir_cache_entry_t *)bs_mem_host_calloc(mem, slot_cap, sizeof(vk_ir_cache_entry_t));
    pc->hash_tbl      = (uint32_t *)bs_mem_host_calloc(mem, hash_cap, sizeof(uint32_t));
    pc->compiled_sigs = (uint64_t *)bs_mem_host_calloc(mem, pc->sig_cap, sizeof(uint64_t));
    if (!pc->ring_buf || !pc->entries || !pc->hash_tbl || !pc->compiled_sigs) {
        bs_mem_host_free(mem, pc->ring_buf);
        bs_mem_host_free(mem, pc->entries);
        bs_mem_host_free(mem, pc->hash_tbl);
        bs_mem_host_free(mem, pc->compiled_sigs);
        bs_mem_host_free(mem, pc);
        return NULL;
    }
    if (cfg && cfg->disk_enable && cfg->disk_path && cfg->disk_path[0] != '\0') {
        pcache_load_disk(pc, cfg->disk_path);
    }
    if (pc->nibbler) {
        bs_nibbler_fault(pc->nibbler, "subsys.vk.cache", BS_NIB_LEVEL_INFO,
                         "ir_cache_open", __func__,
                         pc->disk_loaded_count, pc->ring_cap / (1024u * 1024u),
                         BS_NIB_FMT_U32, "disk_loaded", pc->disk_loaded_count);
    }
    return pc;
}

void p_vk_disk_cache_destroy(p_vk_disk_cache_t *pc) {
    if (!pc) return;
    if (pc->nibbler) {
        uint32_t hits   = __atomic_load_n(&pc->hits, __ATOMIC_RELAXED);
        uint32_t misses = __atomic_load_n(&pc->misses, __ATOMIC_RELAXED);
        if (hits > 0u || misses > 0u || pc->disk_loaded_count > 0u) {
            uint32_t h16 = (hits > 0xFFFFu) ? 0xFFFFu : hits;
            uint32_t m16 = (misses > 0xFFFFu) ? 0xFFFFu : misses;
            bs_nibbler_fault(pc->nibbler, "subsys.vk.cache", BS_NIB_LEVEL_INFO,
                             "ir_cache_summary", __func__,
                             pc->evictions, (uint32_t)(pc->fifo_head - pc->fifo_tail),
                             BS_NIB_FMT_U16_PAIR, "hits_misses", (h16 << 16) | m16);
        }
    }
    bs_mem_t *mem = pc->mem;
    bs_lock_lock(&pc->mtx);
    if (pc->fp) { (void)bs_os_file_close(pc->fp); pc->fp = NULL; }
    bs_mem_host_free(mem, pc->ring_buf);
    bs_mem_host_free(mem, pc->entries);
    bs_mem_host_free(mem, pc->hash_tbl);
    bs_mem_host_free(mem, pc->compiled_sigs);
    bs_mem_host_free(mem, pc->snap);
    bs_mem_host_free(mem, pc->up_buf);
    pc->ring_buf      = NULL;
    pc->entries       = NULL;
    pc->hash_tbl      = NULL;
    pc->compiled_sigs = NULL;
    pc->snap          = NULL;
    pc->snap_len      = 0u;
    pc->up_buf        = NULL;
    pc->up_cap        = 0u;
    pc->up_len        = 0u;
    bs_lock_unlock(&pc->mtx);
    bs_mem_host_free(mem, pc);
}

const uint8_t *p_vk_disk_cache_uuid(void) {
    return kVkBlacksmithCacheUuid;
}

uint64_t p_vk_disk_cache_sig_compute(int is_compute, uint64_t h0, uint64_t h1, uint64_t spec_hash) {
    uint64_t h = is_compute ? BS_HASH_FNV64_SEED : 0x84222325CBF29CE4ull;
    h = bs_hash_fnv64_u64(h, h0);
    h = bs_hash_fnv64_u64(h, h1);
    h = bs_hash_fnv64_u64(h, spec_hash);
    return h ? h : 1ull;
}

void p_vk_disk_cache_sig_insert(p_vk_disk_cache_t *pc, uint64_t sig) {
    if (!pc || sig == 0ull) return;
    bs_lock_lock(&pc->mtx);
    pcache_sig_insert_locked(pc, sig);
    bs_lock_unlock(&pc->mtx);
}

int p_vk_disk_cache_sig_has(p_vk_disk_cache_t *pc, uint64_t sig) {
    if (!pc || sig == 0ull) return 0;
    int hit = 0;
    bs_lock_lock(&pc->mtx);
    if (pc->compiled_sigs && pc->sig_cap > 0u) {
        uint32_t mask = pc->sig_cap - 1u;
        uint32_t idx  = (uint32_t)(sig ^ (sig >> 32)) & mask;
        for (uint32_t p = 0u; p < pc->sig_cap; p++) {
            uint64_t cur = pc->compiled_sigs[(idx + p) & mask];
            if (cur == 0ull) break;
            if (cur == sig) { hit = 1; break; }
        }
    }
    bs_lock_unlock(&pc->mtx);
    return hit;
}

int p_vk_disk_cache_lookup(p_vk_disk_cache_t *pc, uint8_t kind, uint64_t klo, uint64_t khi,
                         p_vk_disk_cache_entry_meta_t *out_meta,
                         uint8_t *dst0, uint32_t cap0, uint8_t *dst1, uint32_t cap1) {
    if (!pc || !out_meta) return 0;
    if (klo == 0ull && khi == 0ull) klo = 1ull;
    int hit = 0;
    bs_lock_lock(&pc->mtx);
    uint32_t idx = pcache_hash_find_locked(pc, kind, klo, khi);
    if (idx != UINT32_MAX) {
        const vk_ir_cache_entry_t *e = &pc->entries[idx];
        if (e->len0 <= cap0 && e->len1 <= cap1) {
            out_meta->pipe_sig = e->pipe_sig;
            out_meta->kind     = e->kind;
            out_meta->flags    = e->flags;
            out_meta->ver0     = e->ver0;
            out_meta->ver1     = e->ver1;
            out_meta->fs_cm    = e->fs_cm;
            out_meta->wg[0]    = e->wg[0];
            out_meta->wg[1]    = e->wg[1];
            out_meta->wg[2]    = e->wg[2];
            out_meta->len0     = e->len0;
            out_meta->len1     = e->len1;
            if (e->len0 > 0u && dst0 && pc->ring_buf) {
                (void)bs_mem_copy(pc->mem, dst0, cap0, pc->ring_buf + e->ring_off, e->len0);
            }
            if (e->len1 > 0u && dst1 && pc->ring_buf) {
                (void)bs_mem_copy(pc->mem, dst1, cap1, pc->ring_buf + e->ring_off + e->len0, e->len1);
            }
            hit = 1;
        }
    }
    bs_lock_unlock(&pc->mtx);
    if (hit) __atomic_fetch_add(&pc->hits, 1u, __ATOMIC_RELAXED);
    else     __atomic_fetch_add(&pc->misses, 1u, __ATOMIC_RELAXED);
    return hit;
}

static void pcache_append_disk_locked(p_vk_disk_cache_t *pc, const vk_ir_disk_hdr_t *hdr,
                                      const uint8_t *p0, uint32_t len0,
                                      const uint8_t *p1, uint32_t len1) {
    if (!pc->fp) return;
    size_t tot    = (size_t)len0 + (size_t)len1;
    size_t rec_sz = sizeof(*hdr) + tot;
    uint8_t *rec  = (uint8_t *)bs_mem_host_alloc(pc->mem, (uint64_t)rec_sz, 16u);
    if (rec) {
        (void)bs_mem_copy(pc->mem, rec, rec_sz, hdr, sizeof(*hdr));
        if (len0 > 0u && p0) (void)bs_mem_copy(pc->mem, rec + sizeof(*hdr), rec_sz - sizeof(*hdr), p0, len0);
        if (len1 > 0u && p1) (void)bs_mem_copy(pc->mem, rec + sizeof(*hdr) + len0, rec_sz - sizeof(*hdr) - len0, p1, len1);
        (void)bs_os_file_write(pc->fp, rec, rec_sz);
        bs_mem_host_free(pc->mem, rec);
    } else {
        (void)bs_os_file_write(pc->fp, hdr, sizeof(*hdr));
        if (len0 > 0u && p0) (void)bs_os_file_write(pc->fp, p0, len0);
        if (len1 > 0u && p1) (void)bs_os_file_write(pc->fp, p1, len1);
    }
    bs_os_file_flush(pc->fp);
}

void p_vk_disk_cache_store(p_vk_disk_cache_t *pc, uint8_t kind, uint64_t klo, uint64_t khi,
                         uint64_t pipe_sig, uint8_t flags, uint8_t ver0, uint8_t ver1,
                         uint16_t fs_cm, const uint32_t wg[3],
                         const uint8_t *p0, uint32_t len0, const uint8_t *p1, uint32_t len1) {
    if (!pc) return;
    if (klo == 0ull && khi == 0ull) klo = 1ull;

    vk_ir_disk_hdr_t hdr;
    (void)bs_mem_zero(pc->mem, &hdr, sizeof(hdr));
    hdr.magic    = VK_IR_DISK_MAGIC;
    hdr.ver      = VK_IR_DISK_VER;
    hdr.key_lo   = klo;
    hdr.key_hi   = khi;
    hdr.pipe_sig = pipe_sig;
    hdr.kind     = kind;
    hdr.flags    = flags;
    hdr.ver0     = ver0;
    hdr.ver1     = ver1;
    hdr.fs_cm    = fs_cm;
    if (wg) { hdr.wg[0] = wg[0]; hdr.wg[1] = wg[1]; hdr.wg[2] = wg[2]; }
    hdr.len0     = len0;
    hdr.len1     = len1;
    hdr.crc      = pcache_crc32(p0, len0, p1, len1);

    bs_lock_lock(&pc->mtx);
    int inserted = pcache_ring_insert_locked(pc, &hdr, p0, p1);
    if (inserted && pc->fp) {
        pcache_append_disk_locked(pc, &hdr, p0, len0, p1, len1);
    }
    bs_lock_unlock(&pc->mtx);
}

void p_vk_disk_cache_load_blob(p_vk_disk_cache_t *pc, const uint8_t *raw, uint32_t byte_size) {
    if (!pc || !raw || byte_size < 32u) return;
    uint32_t hdr_sz = 0u, hdr_ver = 0u, vid = 0u, did = 0u;
    (void)bs_mem_copy(pc->mem, &hdr_sz,  sizeof(hdr_sz),  raw + 0u,  4u);
    (void)bs_mem_copy(pc->mem, &hdr_ver, sizeof(hdr_ver), raw + 4u,  4u);
    (void)bs_mem_copy(pc->mem, &vid,     sizeof(vid),     raw + 8u,  4u);
    (void)bs_mem_copy(pc->mem, &did,     sizeof(did),     raw + 12u, 4u);
    if (hdr_sz != 32u || hdr_ver != 1u || vid != 0x106Bu || did != 0xA010u ||
        bs_mem_cmp(raw + 16u, kVkBlacksmithCacheUuid, 16u) != 0) {
        return;
    }
    uint32_t off = 32u;
    bs_lock_lock(&pc->mtx);
    while (off + (uint32_t)sizeof(vk_ir_disk_hdr_t) <= byte_size) {
        vk_ir_disk_hdr_t hdr;
        (void)bs_mem_copy(pc->mem, &hdr, sizeof(hdr), raw + off, sizeof(hdr));
        off += (uint32_t)sizeof(hdr);
        if (hdr.magic != VK_IR_DISK_MAGIC || hdr.ver != VK_IR_DISK_VER) break;
        if (hdr.len0 > 6u * 1024u * 1024u || hdr.len1 > 6u * 1024u * 1024u) break;
        uint64_t tot = (uint64_t)hdr.len0 + (uint64_t)hdr.len1;
        if (tot > (uint64_t)(byte_size - off)) break;
        const uint8_t *p0 = (hdr.len0 > 0u) ? (raw + off) : NULL;
        const uint8_t *p1 = (hdr.len1 > 0u) ? (raw + off + hdr.len0) : NULL;
        if (pcache_crc32(p0, hdr.len0, p1, hdr.len1) != hdr.crc) break;
        int inserted = pcache_ring_insert_locked(pc, &hdr, p0, p1);
        if (inserted && pc->fp) {
            pcache_append_disk_locked(pc, &hdr, p0, hdr.len0, p1, hdr.len1);
        }
        off += (uint32_t)tot;
    }
    bs_lock_unlock(&pc->mtx);
}

void p_vk_disk_cache_upload_chunk(p_vk_disk_cache_t *pc, uint32_t flags, uint64_t total_bytes,
                                const uint8_t *chunk, uint32_t chunk_len,
                                vk_ans_cache_pkt_t *out_ans) {
    if (!pc || !out_ans) return;
    if (flags & 1u) {
        bs_mem_host_free(pc->mem, pc->up_buf);
        pc->up_buf = NULL;
        pc->up_cap = 0u;
        pc->up_len = 0u;
        if (total_bytes > 0ull && total_bytes <= (uint64_t)VK_IR_RING_MAX_BYTES) {
            pc->up_buf = (uint8_t *)bs_mem_host_alloc(pc->mem, total_bytes, 16u);
            if (pc->up_buf) pc->up_cap = (uint32_t)total_bytes;
        }
    }
    if (chunk_len > 0u && pc->up_buf &&
        (uint64_t)pc->up_len + (uint64_t)chunk_len <= (uint64_t)pc->up_cap) {
        if (chunk) {
            (void)bs_mem_copy(pc->mem, pc->up_buf + pc->up_len, pc->up_cap - pc->up_len, chunk, chunk_len);
            pc->up_len += chunk_len;
            out_ans->byte_size = chunk_len;
        } else {
            out_ans->status = 2u;
        }
    } else if (chunk_len > 0u) {
        out_ans->status = 2u;
    }
    if (flags & 2u) {
        if (pc->up_buf && pc->up_len >= 32u && out_ans->status == 0u) {
            p_vk_disk_cache_load_blob(pc, pc->up_buf, pc->up_len);
        }
        bs_mem_host_free(pc->mem, pc->up_buf);
        pc->up_buf = NULL;
        pc->up_cap = 0u;
        pc->up_len = 0u;
    }
    bs_lock_lock(&pc->mtx);
    out_ans->entry_count = (uint32_t)(pc->fifo_head - pc->fifo_tail);
    bs_lock_unlock(&pc->mtx);
}

void p_vk_disk_cache_query_size(p_vk_disk_cache_t *pc, int empty_only, vk_ans_cache_pkt_t *out_ans) {
    if (!out_ans) return;
    if (empty_only || !pc) {
        pcache_serialize_empty(NULL, 0u, &out_ans->byte_size, &out_ans->entry_count, &out_ans->status);
        return;
    }
    bs_lock_lock(&pc->mtx);
    uint32_t total_sz = 0u, entry_cnt = 0u, st = 0u;
    pcache_serialize_locked(pc, NULL, 0u, &total_sz, &entry_cnt, &st);
    bs_mem_host_free(pc->mem, pc->snap);
    pc->snap     = NULL;
    pc->snap_len = 0u;
    if (total_sz > 0u) {
        uint8_t *snap = (uint8_t *)bs_mem_host_alloc(pc->mem, total_sz, 16u);
        if (snap) {
            pcache_serialize_locked(pc, snap, total_sz, &out_ans->byte_size, &out_ans->entry_count, &out_ans->status);
            pc->snap     = snap;
            pc->snap_len = out_ans->byte_size;
            bs_lock_unlock(&pc->mtx);
            return;
        }
    }
    bs_lock_unlock(&pc->mtx);
    out_ans->byte_size   = total_sz;
    out_ans->entry_count = entry_cnt;
    out_ans->status      = st;
}

void p_vk_disk_cache_query_data(p_vk_disk_cache_t *pc, int empty_only, uint64_t offset,
                              uint8_t *dst, uint32_t dst_cap, vk_ans_cache_pkt_t *out_ans) {
    if (!out_ans) return;
    if (!dst || dst_cap == 0u) {
        out_ans->status = 1u;
        return;
    }
    if (empty_only || !pc) {
        pcache_serialize_empty(dst, dst_cap, &out_ans->byte_size, &out_ans->entry_count, &out_ans->status);
        return;
    }
    bs_lock_lock(&pc->mtx);
    if (offset == 0ull && !pc->snap) {
        uint32_t total_sz = 0u, entry_cnt = 0u, st = 0u;
        pcache_serialize_locked(pc, NULL, 0u, &total_sz, &entry_cnt, &st);
        if (total_sz > 0u) {
            uint8_t *snap = (uint8_t *)bs_mem_host_alloc(pc->mem, total_sz, 16u);
            if (snap) {
                uint32_t got_sz = 0u;
                pcache_serialize_locked(pc, snap, total_sz, &got_sz, &entry_cnt, &st);
                pc->snap     = snap;
                pc->snap_len = got_sz;
            }
        }
    }
    if (pc->snap && pc->snap_len > 0u) {
        if (offset >= (uint64_t)pc->snap_len) {
            out_ans->byte_size = 0u;
            out_ans->status    = 0u;
            bs_mem_host_free(pc->mem, pc->snap);
            pc->snap     = NULL;
            pc->snap_len = 0u;
        } else {
            uint32_t rem = pc->snap_len - (uint32_t)offset;
            uint32_t n   = (rem < dst_cap) ? rem : dst_cap;
            (void)bs_mem_copy(pc->mem, dst, dst_cap, pc->snap + (size_t)offset, n);
            out_ans->byte_size   = n;
            out_ans->entry_count = (uint32_t)(pc->fifo_head - pc->fifo_tail);
            int more             = ((uint32_t)offset + n < pc->snap_len) ? 1 : 0;
            out_ans->status      = (uint32_t)more;
            if (!more) {
                bs_mem_host_free(pc->mem, pc->snap);
                pc->snap     = NULL;
                pc->snap_len = 0u;
            }
        }
    } else {
        pcache_serialize_locked(pc, dst, dst_cap, &out_ans->byte_size, &out_ans->entry_count, &out_ans->status);
    }
    bs_lock_unlock(&pc->mtx);
}

void p_vk_disk_cache_get_stats(const p_vk_disk_cache_t *pc, p_vk_disk_cache_stats_t *out_stats) {
    if (!out_stats) return;
    (void)bs_mem_zero(pc ? pc->mem : NULL, out_stats, sizeof(*out_stats));
    if (!pc) return;
    out_stats->entry_count       = (uint32_t)(pc->fifo_head - pc->fifo_tail);
    out_stats->disk_loaded_count = pc->disk_loaded_count;
    out_stats->hits              = __atomic_load_n(&pc->hits, __ATOMIC_RELAXED);
    out_stats->misses            = __atomic_load_n(&pc->misses, __ATOMIC_RELAXED);
    out_stats->ring_used_bytes   = (uint32_t)(pc->ring_head - pc->ring_tail);
    out_stats->evictions         = pc->evictions;
}
