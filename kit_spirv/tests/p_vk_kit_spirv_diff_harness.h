/*
 * Blacksmith/patrons/patron_vk/kit_spirv/tests/p_vk_kit_spirv_diff_harness.h
 * Shared pure-C23 Option A Core-lane GPU test harness helpers for Vulkan SPIR-V Kit suites.
 */
#ifndef P_VK_KIT_SPIRV_DIFF_HARNESS_H
#define P_VK_KIT_SPIRV_DIFF_HARNESS_H

#include "bs_core.h"
#include "bs_bellows_mem_ops.h"
#include "bs_core_command_contract.h"
#include "bs_core_display_contract.h"
#include "bs_core_memory_contract.h"
#include "bs_core_resource_contract.h"
#include "bs_core_shader_contract.h"
#include "bs_core_sync_contract.h"
#include "bs_forge_shader_contract.h"
#include "p_vk_kit_spirv.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct diff_core {
    bs_core_t                            *core;
    bs_core_res_t                        *res;
    bs_core_shader_t                     *sh;
    bs_core_cmd_t                        *cmd;
    bs_core_display_t                    *disp;
    bs_core_sync_t                       *sync;
    const bs_core_memory_contract_v1_t   *mv;
    const bs_core_resource_contract_v1_t *rv;
    const bs_core_shader_contract_v1_t   *sv;
    const bs_core_cmd_contract_v1_t      *cv;
    const bs_core_display_contract_v1_t  *dv;
    const bs_core_sync_contract_v1_t     *yv;
} diff_core_t;

typedef struct diff_gpu_buf {
    bs_buf_id id;
    uint32_t *cpu;
    uint32_t  bytes;
} diff_gpu_buf_t;

typedef struct diff_spirv_ctx {
    bs_smelter_ctx_t              *smelter;
    bs_forge_shader_contract_v1_t  shader_vt;
    p_vk_kit_spirv_ctx_t          *kit;
} diff_spirv_ctx_t;

int      diff_spirv_ctx_init(diff_spirv_ctx_t *out, const bs_smelter_deps_t *deps);
void     diff_spirv_ctx_destroy(diff_spirv_ctx_t *sc);

int      diff_find_air_validate(char *out, size_t cap);
int      diff_air_validate(const char *bin, const uint8_t *air, uint32_t alen);
int      diff_air_opt_disasm(const uint8_t *mtlb, uint32_t mlen, char *out_ll, size_t out_cap);

int      diff_core_init(diff_core_t *dc, const bs_core_create_info_t *cfg_or_null);
void     diff_core_destroy(diff_core_t *dc);

int      diff_buf_create(diff_core_t *dc, uint32_t bytes, diff_gpu_buf_t *out);
int      diff_buf_update(diff_core_t *dc, const diff_gpu_buf_t *b, uint32_t off,
                         const void *src, uint32_t len);
int      diff_buf_read(diff_core_t *dc, const diff_gpu_buf_t *b, uint32_t off,
                       void *dst, uint32_t len);
void     diff_buf_destroy(diff_core_t *dc, diff_gpu_buf_t *b);

void     diff_enc_bind_buf(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                           uint32_t idx, bs_buf_id id, uint32_t off);
void     diff_enc_bind_tex(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                           uint32_t idx, bs_tex_id id);
void     diff_enc_bind_smp(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                           uint32_t idx, bs_smp_id id);
void     diff_enc_bind_as(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                          uint32_t idx, bs_as_id id);
void     diff_enc_bind_vft(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                           uint32_t idx, bs_vft_id id);
void     diff_enc_set_pso(diff_core_t *dc, bs_core_cmd_enc_t *enc, bs_pso_id pso);
void     diff_enc_set_ds(diff_core_t *dc, bs_core_cmd_enc_t *enc, bs_ds_id ds, uint32_t stencil_ref);
void     diff_enc_begin_pass_tex(diff_core_t *dc, bs_core_cmd_enc_t *enc,
                                 const bs_core_pass_desc_t *pass,
                                 bs_tex_id color_id, bs_tex_id depth_id);
void     diff_enc_dispatch(diff_core_t *dc, bs_core_cmd_enc_t *enc, bs_cpso_id cpso,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t tx, uint32_t ty, uint32_t tz);
void     diff_commit_wait(diff_core_t *dc, bs_core_cmd_enc_t *enc, uint64_t frame_n);
bs_ds_id diff_create_ds(diff_core_t *dc, uint32_t cmp_func, uint32_t depth_write);
int      diff_check_zero_compile_fails(diff_core_t *dc, const char *label);
void     diff_reap_retired(diff_core_t *dc, uint64_t serial);

#ifdef __cplusplus
}
#endif

#endif /* P_VK_KIT_SPIRV_DIFF_HARNESS_H */
