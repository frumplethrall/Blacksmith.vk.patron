/*
 * Blacksmith/patrons/patron_vk/src/p_vk_disk_cache.h
 * Layer-0 opaque deep module owning the crash-safe persistent SPIR-V -> MSL/AIR
 * disk cache, logical pipeline signature set, and Vulkan VkPipelineCache codec.
 *
 * Pure C11 — ZERO struct bodies, ZERO mutexes, ZERO static inline in header.
 */
#ifndef P_VK_DISK_CACHE_H
#define P_VK_DISK_CACHE_H

#include "bs_abi_vk_wire.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bs_core_mem   bs_mem_t;
typedef struct bs_nibbler    bs_nibbler_t;
typedef struct p_vk_disk_cache p_vk_disk_cache_t;

typedef struct p_vk_disk_cache_cfg {
    int           disk_enable;
    const char   *disk_path;
    bs_mem_t     *mem;              /* Optional unified bs_mem owner (NULL -> internal host-only) */
    uint32_t      ram_budget_bytes; /* Bounded RAM ring cap (0 -> default 128 MiB) */
    bs_nibbler_t *nibbler;          /* Optional shared BS_NIBBLER Engine for "subsys.vk.cache" telemetry */
} p_vk_disk_cache_cfg_t;

typedef struct p_vk_disk_cache_entry_meta {
    uint64_t pipe_sig;
    uint8_t  kind;
    uint8_t  flags;
    uint8_t  ver0;
    uint8_t  ver1;
    uint16_t fs_cm;
    uint32_t wg[3];
    uint32_t len0;
    uint32_t len1;
} p_vk_disk_cache_entry_meta_t;

typedef struct p_vk_disk_cache_stats {
    uint32_t entry_count;
    uint32_t disk_loaded_count;
    uint32_t hits;
    uint32_t misses;
    uint32_t ring_used_bytes;
    uint32_t evictions;
} p_vk_disk_cache_stats_t;

p_vk_disk_cache_t *p_vk_disk_cache_create(const p_vk_disk_cache_cfg_t *cfg);
void             p_vk_disk_cache_destroy(p_vk_disk_cache_t *pc);

const uint8_t *p_vk_disk_cache_uuid(void);

/* Layer-0 spec-constant hash helper (delegates FNV-1a primitives to bs_bellows_hash.h) */
[[gnu::pure]]  uint64_t p_vk_disk_cache_hash_specs(int is_compute,
                                  const vk_wire_spec_const_t *s0, uint32_t c0,
                                  const vk_wire_spec_const_t *s1, uint32_t c1);

[[gnu::const]] uint64_t p_vk_disk_cache_sig_compute(int is_compute, uint64_t h0, uint64_t h1, uint64_t spec_hash);
void     p_vk_disk_cache_sig_insert(p_vk_disk_cache_t *pc, uint64_t sig);
int      p_vk_disk_cache_sig_has(p_vk_disk_cache_t *pc, uint64_t sig);

int  p_vk_disk_cache_lookup(p_vk_disk_cache_t *pc, uint8_t kind, uint64_t klo, uint64_t khi,
                          p_vk_disk_cache_entry_meta_t *out_meta,
                          uint8_t *dst0, uint32_t cap0, uint8_t *dst1, uint32_t cap1);

void p_vk_disk_cache_store(p_vk_disk_cache_t *pc, uint8_t kind, uint64_t klo, uint64_t khi,
                         uint64_t pipe_sig, uint8_t flags, uint8_t ver0, uint8_t ver1,
                         uint16_t fs_cm, const uint32_t wg[3],
                         const uint8_t *p0, uint32_t len0, const uint8_t *p1, uint32_t len1);

void p_vk_disk_cache_load_blob(p_vk_disk_cache_t *pc, const uint8_t *raw, uint32_t byte_size);

void p_vk_disk_cache_upload_chunk(p_vk_disk_cache_t *pc, uint32_t flags, uint64_t total_bytes,
                                const uint8_t *chunk, uint32_t chunk_len,
                                vk_ans_cache_pkt_t *out_ans);

void p_vk_disk_cache_query_size(p_vk_disk_cache_t *pc, int empty_only, vk_ans_cache_pkt_t *out_ans);

void p_vk_disk_cache_query_data(p_vk_disk_cache_t *pc, int empty_only, uint64_t offset,
                              uint8_t *dst, uint32_t dst_cap, vk_ans_cache_pkt_t *out_ans);

void p_vk_disk_cache_get_stats(const p_vk_disk_cache_t *pc, p_vk_disk_cache_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_DISK_CACHE_H */
