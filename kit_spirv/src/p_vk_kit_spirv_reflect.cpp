/*
 * Blacksmith/smelter/src/smelter_spv_reflect.cpp
 * Layer 0.5 / 1a Root: Canonical SPIR-V cursor, Metal 4 ArgumentTable slot mapping,
 * bind-map helpers, and pure native SPIR-V static analyzers (ZERO SPIRV-Cross).
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv.h"

#include <cstring>
namespace forge_air {

uint32_t tess_gs_compute_obj_z(uint32_t invocs, uint32_t max_v, uint32_t out_topo,
                               uint32_t *out_gs_per_tg) {
  invocs = std::clamp(invocs, 1u, 32u);
  max_v  = std::clamp(max_v,  1u, 256u);
  uint32_t max_p = std::clamp((out_topo == 0u) ? ((max_v >= 3u) ? (max_v - 2u) : 1u)
                             : (out_topo == 1u) ? ((max_v >= 2u) ? (max_v - 1u) : 1u) : max_v,
                              1u, 512u);
  uint32_t gs_per_tg = std::max(1u, std::min(256u / max_v, 512u / max_p));
  if (out_gs_per_tg) *out_gs_per_tg = gs_per_tg;
  uint32_t per_tile = (288u * invocs + gs_per_tg - 1u) / gs_per_tg;
  uint32_t s_tile   = (512u * invocs + gs_per_tg - 1u) / gs_per_tg;
  uint32_t worst    = std::max(64u * per_tile, s_tile);
  return std::clamp((worst + 1023u) / 1024u, 1u, 32u);
}

bool spv_cursor_init(SpvCursor *c, const uint32_t *words, uint32_t word_count) {
  if (!c) return false;
  *c = SpvCursor{};
  if (!words || word_count < 5u || words[0] != kSpvMagic) return false;
  c->words = words;
  c->pos   = 5u;
  c->end   = word_count;
  c->error = false;
  return true;
}

bool spv_cursor_init_range(SpvCursor *c, const uint32_t *words, uint32_t start, uint32_t end) {
  if (!c) return false;
  *c = SpvCursor{};
  if (!words || start > end) return false;
  c->words = words;
  c->pos   = start;
  c->end   = end;
  c->error = false;
  return true;
}

bool spv_cursor_next(SpvCursor *c, SpvInst *out) {
  if (!c || !out || !c->words || c->error || c->pos >= c->end) return false;
  uint32_t hdr = c->words[c->pos];
  uint32_t op  = hdr & 0xFFFFu;
  uint32_t len = hdr >> 16;
  if (len == 0u || len > (c->end - c->pos)) {
    c->error = true;
    return false;
  }
  out->pos = c->pos;
  out->op  = op;
  out->len = len;
  c->pos += len;
  return true;
}

bool spv_uses_builtin(const uint32_t *words, uint32_t word_count, uint32_t builtin_id) {
  SpvCursor cur;
  if (!spv_cursor_init(&cur, words, word_count)) return false;
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 71u && ins.len >= 4u && iw[2] == 11u && iw[3] == builtin_id) return true;
    if (ins.op == 72u && ins.len >= 5u && iw[3] == 11u && iw[4] == builtin_id) return true;
  }
  return false;
}

namespace {

bool op_is_discard(uint32_t op) {
  return op == 252u || op == 4416u || op == 5380u;
}

bool op_is_side_effect(uint32_t op) {
  return op == 63u || op == 64u || op == 99u || op == 224u || op == 225u || spv_op_is_atomic(op);
}

/* Sorted unconditional external side-effect SPIR-V opcodes (excluding pointer OpStore/OpCopyMemory*). */
constexpr uint32_t kSpvExtSideEffectOps[] = {
  99u,   /* OpImageWrite */
  275u,  /* OpWritePipe */
  277u,  /* OpReservedWritePipe */
  318u,  /* OpAtomicFlagTestAndSet */
  319u,  /* OpAtomicFlagClear */
  4165u, /* OpTensorWriteARM */
  4434u, /* OpUntypedGroupAsyncCopyKHR */
  4445u, /* OpTraceRayKHR */
  4446u, /* OpExecuteCallableKHR */
  4458u, /* OpCooperativeMatrixStoreKHR */
  5256u, /* OpHitObjectTraceRayMotionNV */
  5260u, /* OpHitObjectTraceRayNV */
  5264u, /* OpHitObjectExecuteShaderNV */
  5290u, /* OpCooperativeVectorOuterProductAccumulateNV */
  5291u, /* OpCooperativeVectorReduceSumAccumulateNV */
  5303u, /* OpCooperativeVectorStoreNV */
  5310u, /* OpHitObjectReorderExecuteShaderEXT */
  5311u, /* OpHitObjectTraceReorderExecuteEXT */
  5312u, /* OpHitObjectTraceMotionReorderExecuteEXT */
  5316u, /* OpHitObjectTraceRayEXT */
  5317u, /* OpHitObjectTraceRayMotionEXT */
  5319u, /* OpHitObjectExecuteShaderEXT */
  5339u, /* OpTraceRayMotionNV */
  5344u, /* OpExecuteCallableNV */
  5360u, /* OpCooperativeMatrixStoreNV */
  5364u, /* OpBeginInvocationInterlockEXT */
  5368u, /* OpCooperativeMatrixStoreTensorNV */
  5576u, /* OpSubgroupBlockWriteINTEL */
  5578u, /* OpSubgroupImageBlockWriteINTEL */
  5581u, /* OpSubgroupImageMediaBlockWriteINTEL */
  5947u, /* OpWritePipeBlockingINTEL */
  6235u, /* OpSubgroup2DBlockStoreINTEL */
  6259u, /* OpPredicatedStoreINTEL */
};

constexpr bool spv_ext_se_table_sorted() {
  for (size_t i = 1u; i < (sizeof(kSpvExtSideEffectOps) / sizeof(kSpvExtSideEffectOps[0])); i++) {
    if (kSpvExtSideEffectOps[i - 1u] >= kSpvExtSideEffectOps[i]) return false;
  }
  return true;
}
static_assert(spv_ext_se_table_sorted(), "kSpvExtSideEffectOps must stay strictly ascending");

bool spv_op_is_ext_side_effect(uint32_t op) {
  if (spv_op_is_atomic(op)) return true;
  size_t lo = 0u, hi = sizeof(kSpvExtSideEffectOps) / sizeof(kSpvExtSideEffectOps[0]);
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2u;
    if (kSpvExtSideEffectOps[mid] == op) return true;
    if (kSpvExtSideEffectOps[mid] < op) lo = mid + 1u;
    else hi = mid;
  }
  return false;
}

bool spv_str_contains(const char *s, size_t max_len, const char *needle) {
  size_t nlen = std::strlen(needle);
  if (nlen == 0u || max_len < nlen) return false;
  size_t slen = 0u;
  while (slen < max_len && s[slen] != '\0') slen++;
  if (slen == max_len || slen < nlen) return false;
  for (size_t i = 0u; i + nlen <= slen; i++) {
    bool ok = true;
    for (size_t j = 0u; j < nlen; j++) {
      if (s[i + j] != needle[j]) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

bool spv_sc_is_local_write(uint32_t sc) {
  return sc == kScOutput || sc == kScWorkgroup || sc == kScPrivate || sc == kScFunction || sc == kScTaskPayloadWorkgroupEXT;
}

bool spv_op_is_ptr_chain(uint32_t op) { return op == 65u || op == 66u || op == 67u || op == 70u || op == 83u; }
bool spv_op_is_unsafe_ptr_cast(uint32_t op) { return op == 120u || op == 121u || op == 122u || op == 123u || op == 124u; }

bool spv_se_step(const uint32_t *iw, uint32_t op, uint32_t len, uint32_t bound, uint8_t *tags) {
  constexpr uint8_t kTy = 1u, kVal = 2u;
  if (spv_op_is_ext_side_effect(op)) return true;
  if (op == 14u && len >= 2u && iw[1] != 0u && iw[1] != 5348u) return true;
  if ((op == 16u || op == 331u) && len >= 3u && iw[2] == 11u) return true;
  if (op == 11u && len >= 3u && spv_str_contains((const char *)&iw[2], (size_t)(len - 2u) * 4u, "DebugPrintf")) return true;
  if ((op == 71u && len >= 3u && iw[2] == 36u) || (op == 72u && len >= 4u && iw[3] == 36u)) return true;
  if (op == 32u) { if (len >= 4u && iw[1] < bound && spv_sc_is_local_write(iw[2])) tags[iw[1]] |= kTy; return false; }
  if (op == 59u) {
    if (len >= 4u && iw[1] < bound && iw[2] < bound && spv_sc_is_local_write(iw[3]) && (tags[iw[1]] & kTy)) tags[iw[2]] |= kVal;
    return false;
  }
  if (op == 55u || op == 245u) {
    if (len >= 3u && iw[1] < bound && iw[2] < bound && (tags[iw[1]] & kTy)) tags[iw[2]] |= kVal;
    return false;
  }
  if (spv_op_is_ptr_chain(op)) {
    if (len >= 4u && iw[1] < bound && iw[2] < bound && iw[3] < bound && (tags[iw[1]] & kTy) && (tags[iw[3]] & kVal)) tags[iw[2]] |= kVal;
    return false;
  }
  if (op == 169u) {
    if (len >= 6u && iw[1] < bound && iw[2] < bound && iw[4] < bound && iw[5] < bound &&
        (tags[iw[1]] & kTy) && (tags[iw[4]] & kVal) && (tags[iw[5]] & kVal)) tags[iw[2]] |= kVal;
    return false;
  }
  if (spv_op_is_unsafe_ptr_cast(op)) return len < 3u || (iw[1] < bound && (tags[iw[1]] & kTy) != 0u);
  if (op == 62u || op == 63u || op == 64u) return len < (op == 64u ? 4u : 3u) || iw[1] >= bound || (tags[iw[1]] & kVal) == 0u;
  return false;
}

struct SpvIoSig {
  uint32_t mask;
  uint32_t type_code[32];
  uint8_t  is_flat[32];
};

void spv_scan_stage_io(const uint32_t *w, uint32_t wc, uint32_t target_sc, SpvIoSig &out) {
  bs_mem::zero_obj(out);
  SpvCursor cur;
  if (!spv_cursor_init(&cur, w, wc)) return;
  uint32_t ty_id[256], ty_code[256], n_ty = 0u;
  uint32_t ptr_id[128], ptr_code[128], n_ptr = 0u;
  uint32_t loc_id[64], loc_val[64], n_loc = 0u;
  uint32_t flat_id[64], n_flat = 0u;
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    uint32_t op = ins.op, len = ins.len;
    const uint32_t *iw = &w[ins.pos];
    if (op == 71u && len >= 3u) {
      uint32_t tid = iw[1], dec = iw[2];
      if (dec == 30u && len >= 4u && n_loc < 64u) {
        loc_id[n_loc] = tid; loc_val[n_loc] = iw[3]; n_loc++;
      } else if (dec == 14u && n_flat < 64u) {
        flat_id[n_flat++] = tid;
      }
    } else if (op == 22u && len >= 3u && n_ty < 256u) {
      ty_id[n_ty] = iw[1];
      ty_code[n_ty] = (1u << 16) | ((iw[2] & 0xFFu) << 8) | 1u;
      n_ty++;
    } else if (op == 21u && len >= 4u && n_ty < 256u) {
      uint32_t kind = iw[3] ? 2u : 3u;
      ty_id[n_ty] = iw[1];
      ty_code[n_ty] = (kind << 16) | ((iw[2] & 0xFFu) << 8) | 1u;
      n_ty++;
    } else if (op == 23u && len >= 4u && n_ty < 256u) {
      uint32_t elem = iw[2], cnt = iw[3], ec = 0u;
      for (uint32_t k = 0u; k < n_ty; k++) {
        if (ty_id[k] == elem) { ec = ty_code[k]; break; }
      }
      ty_id[n_ty] = iw[1];
      ty_code[n_ty] = ec ? ((ec & 0xFFFFFF00u) | (cnt & 0xFFu)) : 0u;
      n_ty++;
    } else if (op == 32u && len >= 4u && iw[2] == target_sc && n_ptr < 128u) {
      uint32_t pt = iw[3], pc = 0u;
      for (uint32_t k = 0u; k < n_ty; k++) {
        if (ty_id[k] == pt) { pc = ty_code[k]; break; }
      }
      ptr_id[n_ptr] = iw[1];
      ptr_code[n_ptr] = pc;
      n_ptr++;
    } else if (op == 59u && len >= 4u && iw[3] == target_sc) {
      uint32_t pty = iw[1], vid = iw[2];
      for (uint32_t k = 0u; k < n_loc; k++) {
        if (loc_id[k] == vid && loc_val[k] < 32u) {
          uint32_t loc = loc_val[k];
          out.mask |= (1u << loc);
          for (uint32_t p = 0u; p < n_ptr; p++) {
            if (ptr_id[p] == pty) { out.type_code[loc] = ptr_code[p]; break; }
          }
          for (uint32_t f = 0u; f < n_flat; f++) {
            if (flat_id[f] == vid) { out.is_flat[loc] = 1u; break; }
          }
          break;
        }
      }
    }
  }
}

}  // namespace

}  // namespace forge_air

extern "C" {

int p_vk_kit_spirv_spv_uses_desc_set(const uint32_t *words, uint32_t word_count, uint32_t target_set) {
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, words, word_count)) return 0;
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 71u && ins.len >= 4u && iw[2] == 34u && iw[3] == target_set) return 1;
  }
  return 0;
}

static uint32_t spv_collect_stage_entry_fn_ids(const uint32_t *words, uint32_t word_count,
                                               uint32_t em_a, uint32_t em_b,
                                               uint32_t out_ids[16]) {
  uint32_t n = 0u;
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, words, word_count)) return 0u;
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    if (ins.op == 15u && ins.len >= 3u) {
      uint32_t em = words[ins.pos + 1u];
      if ((em == em_a || em == em_b) && n < 16u) out_ids[n++] = words[ins.pos + 2u];
    }
  }
  return n;
}

static int spv_fn_id_matches(uint32_t fn_id, const uint32_t *ids, uint32_t count) {
  if (count == 0u) return 1;
  for (uint32_t i = 0u; i < count; i++) {
    if (ids[i] == fn_id) return 1;
  }
  return 0;
}

uint32_t p_vk_kit_spirv_spv_get_tess_output_vertices(const uint32_t *words, uint32_t word_count) {
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, words, word_count)) return 0u;
  uint32_t ep_ids[16];
  uint32_t ep_n = spv_collect_stage_entry_fn_ids(words, word_count, 1u, 2u, ep_ids);
  uint32_t out_cp = 0u;
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 16u && ins.len >= 4u && iw[2] == 26u && iw[3] > 0u &&
        spv_fn_id_matches(iw[1], ep_ids, ep_n)) {
      out_cp = iw[3];
    }
  }
  return out_cp;
}

uint32_t p_vk_kit_spirv_spv_get_tess_out_topo(const uint32_t *tcs_words, uint32_t tcs_word_count,
                                              const uint32_t *tes_words, uint32_t tes_word_count) {
  uint32_t domain = 0u, pt_mode = 0u;
  const uint32_t *ws[2] = { tcs_words, tes_words };
  const uint32_t  wcs[2] = { tcs_word_count, tes_word_count };
  for (int i = 0; i < 2; i++) {
    forge_air::SpvCursor cur;
    if (!forge_air::spv_cursor_init(&cur, ws[i], wcs[i])) continue;
    uint32_t ep_ids[16];
    uint32_t ep_n = spv_collect_stage_entry_fn_ids(ws[i], wcs[i], 1u, 2u, ep_ids);
    forge_air::SpvInst ins;
    while (forge_air::spv_cursor_next(&cur, &ins)) {
      if (ins.op == 54u) break;
      if (ins.op != 16u || ins.len < 3u || !spv_fn_id_matches(ws[i][ins.pos + 1u], ep_ids, ep_n)) continue;
      uint32_t m = ws[i][ins.pos + 2u];
      if (m == 10u) pt_mode = 1u;              /* ExecutionModePointMode */
      else if (m == 15u) domain = 2u;          /* ExecutionModeIsolines */
      else if (m == 13u || m == 14u) domain = 0u; /* Triangles / Quads */
    }
  }
  return pt_mode ? 2u : ((domain == 2u) ? 1u : 0u);
}

void p_vk_kit_spirv_spv_get_gs_meta(const uint32_t *words, uint32_t word_count,
                                uint32_t *out_in_verts, uint32_t *out_topo) {
  uint32_t iv = 1u, ot = 0u;
  forge_air::SpvCursor cur;
  if (forge_air::spv_cursor_init(&cur, words, word_count)) {
    uint32_t ep_ids[16];
    uint32_t ep_n = spv_collect_stage_entry_fn_ids(words, word_count, 3u, 5365u, ep_ids);
    forge_air::SpvInst ins;
    while (forge_air::spv_cursor_next(&cur, &ins)) {
      if (ins.op == 54u) break;
      if (ins.op != 16u || ins.len < 3u) continue;
      if (!spv_fn_id_matches(words[ins.pos + 1u], ep_ids, ep_n)) continue;
      uint32_t m = words[ins.pos + 2u];
      if (m == 19u) iv = 1u; else if (m == 20u) iv = 2u; else if (m == 21u) iv = 4u;
      else if (m == 22u) iv = 3u; else if (m == 23u) iv = 6u;
      if (m == 27u) ot = 2u;
      else if (m == 28u || m == 5269u) ot = 1u;
      else if (m == 29u || m == 5298u) ot = 0u;
    }
  }
  if (out_in_verts) *out_in_verts = iv;
  if (out_topo)     *out_topo     = ot;
}

uint32_t p_vk_kit_spirv_spv_get_tess_gs_obj_z(const uint32_t *gs_words, uint32_t gs_word_count) {
  uint32_t invocs = 1u, max_v = 4u, ot = 0u;
  forge_air::SpvCursor cur;
  if (forge_air::spv_cursor_init(&cur, gs_words, gs_word_count)) {
    uint32_t ep_ids[16];
    uint32_t ep_n = spv_collect_stage_entry_fn_ids(gs_words, gs_word_count, 3u, 3u, ep_ids);
    forge_air::SpvInst ins;
    while (forge_air::spv_cursor_next(&cur, &ins)) {
      if (ins.op == 54u) break;
      if (ins.op != 16u || ins.len < 3u) continue;
      if (!spv_fn_id_matches(gs_words[ins.pos + 1u], ep_ids, ep_n)) continue;
      uint32_t m = gs_words[ins.pos + 2u];
      if (m == 0u  && ins.len >= 4u) invocs = gs_words[ins.pos + 3u]; /* ExecutionModeInvocations */
      if (m == 26u && ins.len >= 4u) max_v  = gs_words[ins.pos + 3u]; /* ExecutionModeOutputVertices */
      if (m >= 27u && m <= 29u)      ot     = 29u - m;                /* OutputPoints..OutputTriangleStrip */
    }
  }
  return forge_air::tess_gs_compute_obj_z(invocs, max_v, ot, nullptr);
}

static int spv_str_eq_words(const uint32_t *w, uint32_t nwords, const char *want) {
  if (!want || !want[0]) return 1;
  uint32_t wi = 0u;
  for (uint32_t i = 0u; i < nwords; i++) {
    uint32_t v = w[i];
    for (uint32_t b = 0u; b < 4u; b++) {
      char ch = static_cast<char>((v >> (b * 8u)) & 0xFFu);
      if (ch != want[wi]) return 0;
      if (ch == '\0') return 1;
      wi++;
    }
  }
  return want[wi] == '\0';
}

static int resolve_wg_const_ids(const uint32_t *words, uint32_t word_count,
                                const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_count,
                                bool has_lsid, const uint32_t lsid_ids[3],
                                bool has_wg_comp, const uint32_t wg_comp_ids[3],
                                uint32_t out_wg[3]) {
  forge_air::SpvCursor cur;
  uint32_t bound = words[3];
  if (bound == 0u || bound > 262144u || !forge_air::spv_cursor_init(&cur, words, word_count)) return 0;
  bs_mem::Vec<uint32_t> vals(bound, 0u);
  bs_mem::Vec<uint8_t>  valid(bound, 0u);
  bs_mem::Vec<uint8_t>  is_i32(bound, 0u);
  bs_mem::Vec<uint32_t> spec_n(bound, 0u);
  bs_mem::Vec<uint8_t>  has_sp(bound, 0u);
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 71u && ins.len >= 4u && iw[2] == 1u && iw[1] < bound) {
      has_sp[iw[1]] = 1u; spec_n[iw[1]] = iw[3];
    } else if (ins.op == 21u && ins.len == 4u && iw[2] == 32u && iw[1] < bound) {
      is_i32[iw[1]] = 1u;
    } else if ((ins.op == 43u || ins.op == 50u) && ins.len == 4u) {
      uint32_t ty = iw[1], rid = iw[2], val = iw[3];
      if (ty < bound && is_i32[ty] && rid < bound) {
        if (ins.op == 50u && has_sp[rid] && specs && spec_count > 0u) {
          uint32_t sid = spec_n[rid];
          for (uint32_t k = 0u; k < spec_count; k++) {
            if (specs[k].constant_id == sid) { val = (uint32_t)specs[k].value_u64; break; }
          }
        }
        vals[rid] = val; valid[rid] = 1u;
      }
    }
  }
  int found = 0;
  if (has_lsid) {
    for (uint32_t d = 0u; d < 3u; d++) {
      if (lsid_ids[d] < bound && valid[lsid_ids[d]] && vals[lsid_ids[d]] > 0u) {
        out_wg[d] = vals[lsid_ids[d]]; found = 1;
      }
    }
  }
  if (has_wg_comp) {
    for (uint32_t d = 0u; d < 3u; d++) {
      if (wg_comp_ids[d] < bound && valid[wg_comp_ids[d]] && vals[wg_comp_ids[d]] > 0u) {
        out_wg[d] = vals[wg_comp_ids[d]]; found = 1;
      }
    }
  }
  return found;
}

static bool spv_exec_model_matches_wg_stage(uint32_t em, uint32_t stage) {
  if (stage == BS_SMELTER_STAGE_CS)   return em == 5u;
  if (stage == BS_SMELTER_STAGE_TASK) return em == 5364u;
  if (stage == BS_SMELTER_STAGE_MESH) return em == 5365u;
  return em == 5u || em == 5364u || em == 5365u;
}

int p_vk_kit_spirv_spv_get_local_size_entry(const uint32_t *words, uint32_t word_count,
                                        uint32_t stage, const char *spv_entry_name,
                                        const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_count,
                                        uint32_t out_wg[3]) {
  if (out_wg) { out_wg[0] = 1u; out_wg[1] = 1u; out_wg[2] = 1u; }
  forge_air::SpvCursor cur;
  if (!out_wg || !forge_air::spv_cursor_init(&cur, words, word_count)) return 0;

  uint32_t target_fn = 0u;
  uint32_t lit_wg[3] = {0u, 0u, 0u};
  bool has_lit = false;
  uint32_t lsid_ids[3] = {0u, 0u, 0u};
  bool has_lsid = false;
  uint32_t wg_builtin_id = 0u;
  uint32_t wg_comp_ids[3] = {0u, 0u, 0u};
  bool has_wg_comp = false;
  const bool want_named = (spv_entry_name && spv_entry_name[0] != '\0');

  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 54u) break;
    if (ins.op == 15u && ins.len >= 4u) {
      if (spv_exec_model_matches_wg_stage(iw[1], stage) &&
          (want_named ? (spv_str_eq_words(iw + 3u, ins.len - 3u, spv_entry_name) != 0) : (target_fn == 0u))) {
        target_fn = iw[2];
      }
      continue;
    }
    if (ins.op == 16u && ins.len >= 6u && iw[2] == 17u) {
      if (target_fn == 0u || iw[1] == target_fn) {
        lit_wg[0] = iw[3]; lit_wg[1] = iw[4]; lit_wg[2] = iw[5]; has_lit = true;
      }
      continue;
    }
    if (ins.op == 331u && ins.len >= 6u && iw[2] == 38u) {
      if (target_fn == 0u || iw[1] == target_fn) {
        lsid_ids[0] = iw[3]; lsid_ids[1] = iw[4]; lsid_ids[2] = iw[5]; has_lsid = true;
      }
      continue;
    }
    if (ins.op == 71u && ins.len >= 4u && iw[2] == 11u && iw[3] == 25u) {
      wg_builtin_id = iw[1];
      continue;
    }
    if ((ins.op == 44u || ins.op == 51u) && ins.len >= 6u && wg_builtin_id != 0u && iw[2] == wg_builtin_id) {
      wg_comp_ids[0] = iw[3]; wg_comp_ids[1] = iw[4]; wg_comp_ids[2] = iw[5]; has_wg_comp = true;
    }
  }

  int found = 0;
  if (has_lit) {
    out_wg[0] = lit_wg[0] ? lit_wg[0] : 1u;
    out_wg[1] = lit_wg[1] ? lit_wg[1] : 1u;
    out_wg[2] = lit_wg[2] ? lit_wg[2] : 1u;
    found = 1;
  }
  if (has_lsid || has_wg_comp) {
    found |= resolve_wg_const_ids(words, word_count, specs, spec_count,
                                  has_lsid, lsid_ids, has_wg_comp, wg_comp_ids, out_wg);
  }
  return found;
}

int p_vk_kit_spirv_spv_get_local_size(const uint32_t *words, uint32_t word_count,
                                  const p_vk_kit_spirv_spec_const_t *specs, uint32_t spec_count,
                                  uint32_t out_wg[3]) {
  return p_vk_kit_spirv_spv_get_local_size_entry(words, word_count, UINT32_MAX, nullptr, specs, spec_count, out_wg);
}

int p_vk_kit_spirv_spv_is_empty_fs(const uint32_t *words, uint32_t word_count) {
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, words, word_count)) return 0;
  uint32_t ep_count = 0u, frag_ep_count = 0u, func_count = 0u;
  uint32_t local_ptrs[512];
  uint32_t local_n = 0u;
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 15u && ins.len >= 4u) {
      ep_count++;
      if (iw[1] == 4u) frag_ep_count++;
    } else if (ins.op == 16u && ins.len >= 3u) {
      uint32_t mode = iw[2];
      if (mode == 12u || mode == 13u || mode == 14u || mode == 15u || mode == 5027u) return 0;
    } else if (ins.op == 54u) {
      func_count++;
    } else if (ins.op == 59u && ins.len >= 4u) {
      uint32_t sc = iw[3];
      if (sc == 6u || sc == 7u) {
        if (local_n >= 512u) return 0;
        local_ptrs[local_n++] = iw[2];
      }
    } else if (func_count > 0u) {
      if ((ins.op == 65u || ins.op == 66u || ins.op == 67u || ins.op == 70u || ins.op == 83u) && ins.len >= 4u) {
        uint32_t base = iw[3];
        for (uint32_t i = 0u; i < local_n; i++) {
          if (local_ptrs[i] == base) {
            if (local_n >= 512u) return 0;
            local_ptrs[local_n++] = iw[2];
            break;
          }
        }
      } else if (ins.op == 62u && ins.len >= 3u) {
        uint32_t ptr = iw[1];
        bool is_local = false;
        for (uint32_t i = 0u; i < local_n; i++) {
          if (local_ptrs[i] == ptr) { is_local = true; break; }
        }
        if (!is_local) return 0;
      } else if (ins.op == 57u || forge_air::op_is_side_effect(ins.op) || forge_air::op_is_discard(ins.op)) {
        return 0;
      }
    }
  }
  return (ep_count == 1u && frag_ep_count == 1u && func_count > 0u) ? 1 : 0;
}

uint8_t p_vk_kit_spirv_spv_has_side_effects(const uint32_t *w, uint32_t wc) {
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, w, wc)) return 1u;
  uint32_t bound = w[3];
  if (bound == 0u || bound > 262144u) return 1u;
  bs_mem::Vec<uint8_t> tags(bound, 0u);
  if (tags.size() < bound) return 1u;
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    if (forge_air::spv_se_step(&w[ins.pos], ins.op, ins.len, bound, tags.data())) return 1u;
  }
  return cur.error ? 1u : 0u;
}

static void scan_meta_record_bi(uint32_t bi, uint32_t tid, uint32_t bound, bool has_tag,
                                uint8_t pos_tag, bs_mem::Vec<uint8_t> &id_tag,
                                uint8_t &has_pos, uint8_t &has_cull, uint8_t &has_fdepth, uint8_t &has_did) {
  if (bi == 0u) { has_pos = 1u; if (has_tag && tid < bound && pos_tag) id_tag[tid] |= pos_tag; }
  else if (bi == 4u) has_cull = 1u;
  else if (bi == 22u) has_fdepth = 1u;
  else if (bi == 4426u) has_did = 1u;
}

void p_vk_kit_spirv_spv_scan_meta(const uint32_t *w, uint32_t wc, p_vk_kit_spirv_spv_meta_t *out) {
  if (!out) return;
  *out = p_vk_kit_spirv_spv_meta_t{};
  uint8_t disc = 0u, has_pos = 0u, has_non_pass = 0u, used_sets = 0u;
  uint8_t has_fdepth = 0u, has_fetch = 0u, has_off_nm = 0u, has_src_nm = 0u, has_did = 0u, has_cull = 0u, has_cull_cap = 0u, has_xfb = 0u;
  uint8_t pos_direct_in = 0u, pos_other_wr = 0u;
  forge_air::SpvCursor cur;
  if (forge_air::spv_cursor_init(&cur, w, wc)) {
    uint32_t bound = w[3];
    bs_mem::Vec<uint8_t> id_tag;
    if (bound > 0u && bound <= 8192u) id_tag.assign(bound, 0u);
    bool has_tag = !id_tag.empty();
    forge_air::SpvInst ins;
    while (forge_air::spv_cursor_next(&cur, &ins)) {
      uint32_t op = ins.op, n = ins.len;
      const uint32_t *iw = &w[ins.pos];
      if (op == 17u && n >= 2u && iw[1] == 33u) { has_cull_cap = 1u; continue; }
      if (op == 16u && n >= 3u && iw[2] == 11u) { has_xfb = 1u; continue; }
      if (forge_air::op_is_discard(op)) {
        disc = 1u;
      } else if (op == 71u && n >= 4u) {
        uint32_t tid = iw[1], dec = iw[2];
        if (dec == 11u) {
          scan_meta_record_bi(iw[3], tid, bound, has_tag, 0x0Au, id_tag, has_pos, has_cull, has_fdepth, has_did);
        } else if (dec == 30u && iw[3] == 0u) {
          if (has_tag && tid < bound) id_tag[tid] |= 0x01u;
        } else if (dec == 34u && iw[3] < 8u) {
          used_sets |= (uint8_t)(1u << iw[3]);
        }
      } else if (op == 72u && n >= 5u && iw[3] == 11u) {
        scan_meta_record_bi(iw[4], iw[1], bound, has_tag, (iw[2] == 0u) ? 0x02u : 0u,
                            id_tag, has_pos, has_cull, has_fdepth, has_did);
      } else if (op == 95u) {
        has_fetch = 1u;
      } else if (op == 32u && n >= 4u) {
        uint32_t rid = iw[1], sc = iw[2], pt = iw[3];
        if (has_tag && rid < bound && pt < bound && sc == 3u && (id_tag[pt] & 0x02u)) id_tag[rid] |= 0x04u;
      } else if (op == 43u && n == 4u) {
        uint32_t rid = iw[2];
        if (has_tag && rid < bound && iw[3] == 0u) id_tag[rid] |= 0x10u;
      } else if (op == 59u && n >= 4u) {
        uint32_t ty = iw[1], rid = iw[2], sc = iw[3];
        if (sc == 0u || sc == 2u || sc == 9u || sc == 12u) has_non_pass = 1u;
        if (has_tag && rid < bound) {
          if (sc == 3u && ty < bound && (id_tag[ty] & 0x04u)) id_tag[rid] |= 0x02u;
          if (sc != 1u) id_tag[rid] &= (uint8_t)~0x01u;
        }
      } else if (op == 61u && n >= 4u) {
        uint32_t rid = iw[2], ptr = iw[3];
        if (has_tag && rid < bound && ptr < bound && (id_tag[ptr] & 0x01u)) id_tag[rid] |= 0x20u;
      } else if ((op == 65u || op == 66u) && n == 5u) {
        uint32_t rid = iw[2], base_id = iw[3], idx0 = iw[4];
        if (has_tag && rid < bound && base_id < bound && idx0 < bound &&
            (id_tag[base_id] & 0x02u) && (id_tag[idx0] & 0x10u)) id_tag[rid] |= 0x08u;
      } else if (op == 62u && n >= 3u) {
        uint32_t dst = iw[1], val = iw[2];
        if (has_tag && dst < bound && val < bound && (id_tag[dst] & 0x08u)) {
          if (id_tag[val] & 0x20u) pos_direct_in = 1u;
          else pos_other_wr = 1u;
        }
      } else if (op == 133u || op == 144u || op == 145u || op == 148u) {
        has_non_pass = 1u;
      } else if ((op == 5u && n >= 3u) || (op == 6u && n >= 4u)) {
        uint32_t str_off = (op == 5u) ? 2u : 3u;
        size_t max_len = (size_t)(n - str_off) * 4u;
        const char *nm = reinterpret_cast<const char *>(&iw[str_off]);
        if (forge_air::spv_str_contains(nm, max_len, "texcopysrcoffset")) has_off_nm = 1u;
        if (forge_air::spv_str_contains(nm, max_len, "samp_texcopysrc2d")) has_src_nm = 1u;
      }
    }
  }
  out->has_discard      = disc;
  out->is_ndc_vs        = ((has_pos && !has_non_pass) || (pos_direct_in && !pos_other_wr)) ? 1u : 0u;
  out->is_depth_copy_fs = (has_fdepth && has_fetch && has_off_nm && has_src_nm && !disc) ? 1u : 0u;
  out->uses_draw_id     = has_did;
  out->used_sets_mask   = used_sets;
  out->uses_cull_dist   = (has_cull && has_cull_cap) ? 1u : 0u;
  out->has_xfb          = has_xfb;
}

void p_vk_kit_spirv_spv_scan_color_copy(const uint32_t *w, uint32_t wc,
                                    uint8_t has_discard, uint8_t has_side_effects,
                                    uint8_t is_ndc_passthrough,
                                    p_vk_kit_spirv_color_copy_t *out) {
  if (!out) return;
  *out = p_vk_kit_spirv_color_copy_t{};
  forge_air::SpvCursor cur;
  if (has_discard || has_side_effects || !forge_air::spv_cursor_init(&cur, w, wc)) return;
  uint32_t bound = w[3];
  if (bound == 0u || bound > 4096u) return;

  uint32_t exec_model = 0xFFFFFFFFu;
  bs_mem::Vec<uint8_t>  sc_arr(bound, 0xFFu), set_arr(bound, 0xFFu);
  bs_mem::Vec<uint8_t>  bnd_arr(bound, 0xFFu), loc_arr(bound, 0xFFu);
  bs_mem::Vec<uint8_t>  tag_arr(bound, 0u), c_u32_ok(bound, 0u);
  bs_mem::Vec<uint32_t> ref_arr(bound, 0u), off_arr(bound, 0u), c_u32(bound, 0u);

  uint32_t smem_sid[64] = {}, smem_idx[64] = {}, smem_off[64] = {}, smem_cnt = 0u;
  uint32_t sample_cnt = 0u, other_img_cnt = 0u, branch_cnt = 0u, bad_alu_cnt = 0u, fmul_cnt = 0u;
  uint32_t ubo_use_fs = 0u, uc_cnt = 0u, uc_id = 0u;
  uint32_t out0_src_kind = 0u, out0_wr_cnt = 0u;
  uint32_t mat_cnt = 0u, mat_ubo_var = 0u, mat_offs[2] = {0u, 0u};
  uint32_t pos_mat_ok = 0u, pos_other_wr = 0u;
  uint32_t uv_pass = 0u, uv_other_wr = 0u, col_pass = 0u, col_other_wr = 0u;

  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    uint32_t op = ins.op, n = ins.len;
    const uint32_t *iw = &w[ins.pos];
    if (op == 15u && n >= 4u) {
      exec_model = iw[1];
    } else if (op == 71u && n >= 4u) {
      uint32_t tid = iw[1], dec = iw[2], val = iw[3];
      if (tid < bound) {
        if (dec == 34u && val < 255u) set_arr[tid] = (uint8_t)val;
        else if (dec == 33u && val < 255u) bnd_arr[tid] = (uint8_t)val;
        else if (dec == 30u && val < 255u) loc_arr[tid] = (uint8_t)val;
        else if (dec == 11u && val == 0u) tag_arr[tid] |= 0x05u;
      }
    } else if (op == 72u && n >= 5u) {
      uint32_t tid = iw[1], mem = iw[2], dec = iw[3], val = iw[4];
      if (tid < bound) {
        if (dec == 11u && val == 0u && mem == 0u) tag_arr[tid] |= 0x01u;
        else if (dec == 35u && smem_cnt < 64u) {
          smem_sid[smem_cnt] = tid; smem_idx[smem_cnt] = mem; smem_off[smem_cnt] = val; smem_cnt++;
        }
      }
    } else if (op == 32u && n >= 4u) {
      uint32_t rid = iw[1], sc = iw[2], pt = iw[3];
      if (rid < bound && pt < bound) {
        ref_arr[rid] = pt;
        if (sc == 3u && (tag_arr[pt] & 0x01u)) tag_arr[rid] |= 0x02u;
      }
    } else if (op == 43u && n == 4u) {
      uint32_t rid = iw[2];
      if (rid < bound) { c_u32[rid] = iw[3]; c_u32_ok[rid] = 1u; }
    } else if (op == 59u && n >= 4u) {
      uint32_t ty = iw[1], rid = iw[2], sc = iw[3];
      if (rid < bound && sc < 255u) {
        sc_arr[rid] = (uint8_t)sc;
        if (ty < bound) ref_arr[rid] = ref_arr[ty];
        if (sc == 0u) { uc_cnt++; uc_id = rid; }
        if (sc == 3u && ty < bound && (tag_arr[ty] & 0x02u)) tag_arr[rid] |= 0x01u;
      }
    } else if (op == 250u || op == 251u) {
      branch_cnt++;
    } else if (exec_model == 4u) {
      if (op == 87u || op == 88u) {
        uint32_t rid = (n >= 5u) ? iw[2] : 0u;
        sample_cnt++;
        if (rid < bound) tag_arr[rid] |= 0x01u;
      } else if ((op >= 89u && op <= 107u) && op != 86u) {
        other_img_cnt++;
      } else if (op == 61u && n >= 4u) {
        uint32_t rid = iw[2], ptr = iw[3];
        if (rid < bound && ptr < bound) {
          if (sc_arr[ptr] == 1u) tag_arr[rid] |= 0x02u;
          else if (sc_arr[ptr] == 2u || sc_arr[ptr] == 9u || sc_arr[ptr] == 12u) ubo_use_fs = 1u;
        }
      } else if ((op == 65u || op == 66u) && n >= 4u) {
        uint32_t base_id = iw[3];
        if (base_id < bound && (sc_arr[base_id] == 2u || sc_arr[base_id] == 9u || sc_arr[base_id] == 12u)) ubo_use_fs = 1u;
      } else if (op == 133u && n >= 5u) {
        uint32_t rid = iw[2], a = iw[3], b = iw[4];
        fmul_cnt++;
        if (rid < bound && a < bound && b < bound &&
            (((tag_arr[a] & 0x01u) && (tag_arr[b] & 0x02u)) ||
             ((tag_arr[b] & 0x01u) && (tag_arr[a] & 0x02u)))) {
          tag_arr[rid] |= 0x04u;
        }
      } else if ((op >= 128u && op <= 165u && op != 133u) || op == 12u) {
        bad_alu_cnt++;
      } else if (op == 62u && n >= 3u) {
        uint32_t dst = iw[1], val = iw[2];
        if (dst < bound && val < bound && sc_arr[dst] == 3u && loc_arr[dst] == 0u) {
          out0_wr_cnt++;
          if (tag_arr[val] & 0x01u) out0_src_kind = 1u;
          else if (tag_arr[val] & 0x04u) out0_src_kind = 2u;
          else out0_src_kind = 3u;
        }
      }
    } else if (exec_model == 0u) {
      if ((op == 65u || op == 66u) && n == 5u) {
        uint32_t rid = iw[2], base_id = iw[3], idx0 = iw[4];
        if (rid < bound && base_id < bound && idx0 < bound) {
          if ((tag_arr[base_id] & 0x01u) && c_u32_ok[idx0] && c_u32[idx0] == 0u) {
            tag_arr[rid] |= 0x04u;
          } else if (sc_arr[base_id] == 2u && c_u32_ok[idx0]) {
            uint32_t stid = ref_arr[base_id], midx = c_u32[idx0];
            for (uint32_t k = 0u; k < smem_cnt; k++) {
              if (smem_sid[k] == stid && smem_idx[k] == midx) {
                tag_arr[rid] |= 0x40u; ref_arr[rid] = base_id; off_arr[rid] = smem_off[k]; break;
              }
            }
          }
        }
      } else if (op == 61u && n >= 4u) {
        uint32_t rid = iw[2], ptr = iw[3];
        if (rid < bound && ptr < bound) {
          if (sc_arr[ptr] == 1u) {
            if (loc_arr[ptr] == 0u) tag_arr[rid] |= 0x08u;
            else if (loc_arr[ptr] == 1u) tag_arr[rid] |= 0x10u;
            else if (loc_arr[ptr] == 2u) tag_arr[rid] |= 0x20u;
          } else if (tag_arr[ptr] & 0x40u) {
            tag_arr[rid] |= 0x80u; ref_arr[rid] = ref_arr[ptr]; off_arr[rid] = off_arr[ptr];
          }
        }
      } else if (op == 81u && n >= 5u) {
        uint32_t rid = iw[2], comp = iw[3];
        if (rid < bound && comp < bound && (tag_arr[comp] & 0x08u)) tag_arr[rid] |= 0x08u;
      } else if (op == 80u && n >= 6u) {
        uint32_t rid = iw[2], c0 = iw[3], c1 = iw[4];
        if (rid < bound && c0 < bound && c1 < bound &&
            (tag_arr[c0] & 0x08u) && (tag_arr[c1] & 0x08u)) tag_arr[rid] |= 0x08u;
      } else if (op == 145u && n >= 5u) {
        uint32_t rid = iw[2], mid = iw[3], vid = iw[4];
        if (rid < bound && mid < bound && vid < bound &&
            (tag_arr[mid] & 0x80u) && (tag_arr[vid] & 0x08u) &&
            mat_cnt < 2u && (mat_ubo_var == 0u || mat_ubo_var == ref_arr[mid])) {
          mat_ubo_var = ref_arr[mid];
          mat_offs[mat_cnt++] = off_arr[mid];
          tag_arr[rid] |= 0x08u;
        } else {
          pos_other_wr = 1u;
        }
      } else if (op == 62u && n >= 3u) {
        uint32_t dst = iw[1], val = iw[2];
        if (dst < bound && val < bound) {
          if (tag_arr[dst] & 0x04u) {
            if ((tag_arr[val] & 0x08u) && mat_cnt >= 1u) pos_mat_ok = 1u;
            else if (!(tag_arr[val] & 0x08u)) pos_other_wr = 1u;
          } else if (sc_arr[dst] == 3u) {
            if (loc_arr[dst] == 0u) {
              if (tag_arr[val] & 0x10u) uv_pass = 1u; else uv_other_wr = 1u;
            } else if (loc_arr[dst] == 1u) {
              if (tag_arr[val] & 0x20u) col_pass = 1u; else col_other_wr = 1u;
            }
          }
        }
      }
    }
  }

  if (exec_model == 4u && !ubo_use_fs && sample_cnt == 1u && other_img_cnt == 0u &&
      branch_cnt == 0u && bad_alu_cnt == 0u && out0_wr_cnt == 1u && uc_cnt == 1u && uc_id < bound &&
      set_arr[uc_id] < 8u && bnd_arr[uc_id] < 32u &&
      (out0_src_kind == 1u || (out0_src_kind == 2u && fmul_cnt == 1u))) {
    out->fs_kind = (uint8_t)out0_src_kind;
    out->fs_set  = set_arr[uc_id];
    out->fs_bnd  = bnd_arr[uc_id];
  } else if (exec_model == 0u && branch_cnt == 0u && uv_pass && !uv_other_wr && !col_other_wr) {
    if (is_ndc_passthrough && mat_cnt == 0u) {
      out->vs_kind = 1u;
    } else if (pos_mat_ok && !pos_other_wr && mat_cnt >= 1u && mat_cnt <= 2u &&
               mat_ubo_var > 0u && mat_ubo_var < bound &&
               set_arr[mat_ubo_var] < 8u && bnd_arr[mat_ubo_var] < 32u &&
               mat_offs[0] <= 4096u && mat_offs[1] <= 4096u) {
      out->vs_kind       = 2u;
      out->vs_ubo_set    = set_arr[mat_ubo_var];
      out->vs_ubo_bnd    = bnd_arr[mat_ubo_var];
      out->vs_mat_cnt    = (uint8_t)mat_cnt;
      out->vs_mat_off[0] = (uint16_t)mat_offs[0];
      out->vs_mat_off[1] = (uint16_t)mat_offs[1];
      (void)col_pass;
    }
  }
}

void p_vk_kit_spirv_spv_analyze_spec_ubo(const uint32_t *words, uint32_t word_count,
                                     uint32_t stage, p_vk_kit_spirv_spec_ubo_layout_t *out) {
  if (!out) return;
  bs_mem::zero_obj(*out);
  if (stage >= BS_SMELTER_STAGE_TASK) return;
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, words, word_count) || word_count < 6u) return;
  uint32_t id_bound = words[3];
  if (id_bound == 0u || id_bound > 65536u) return;

  uint32_t want_em = (stage == 0u) ? 0u : (stage == 1u) ? 4u : 5u;
  uint32_t entry_fn = 0u;
  uint32_t sc_res_id[64], sc_spec_id[64], sc_n = 0u;
  uint64_t sc_def_val[64];
  uint32_t dec_id[256], dec_val[256], dec_n = 0u;
  uint32_t scalar_ty_id[64], scalar_ty_n = 0u;
  bool disqualified = false;
  uint32_t cur_fn = 0u;

  forge_air::SpvInst ins;
  while (!disqualified && forge_air::spv_cursor_next(&cur, &ins)) {
    uint32_t op = ins.op, len = ins.len;
    const uint32_t *iw = &words[ins.pos];
    if (cur_fn == 0u) {
      if (op == 15u && len >= 3u) {
        if (iw[1] == want_em) entry_fn = iw[2];
      } else if (op == 331u) {
        disqualified = true;
      } else if (op == 71u && len >= 4u) {
        if (iw[2] == 1u) {
          if (dec_n < 256u) { dec_id[dec_n] = iw[1]; dec_val[dec_n] = iw[3]; dec_n++; }
          else disqualified = true;
        }
      } else if (op == 20u && len >= 2u) {
        if (scalar_ty_n < 64u) scalar_ty_id[scalar_ty_n++] = iw[1];
      } else if (op == 21u && len >= 4u) {
        uint32_t bw = iw[2];
        if ((bw == 8u || bw == 16u || bw == 32u || bw == 64u) && scalar_ty_n < 64u) {
          scalar_ty_id[scalar_ty_n++] = iw[1];
        }
      } else if (op == 22u && len >= 3u) {
        uint32_t bw = iw[2];
        if ((bw == 16u || bw == 32u) && scalar_ty_n < 64u) scalar_ty_id[scalar_ty_n++] = iw[1];
      } else if (op == 28u && len >= 4u) {
        for (uint32_t k = 0u; k < sc_n; k++) { if (sc_res_id[k] == iw[3]) { disqualified = true; break; } }
      } else if (op == 44u && len >= 4u) {
        for (uint32_t j = 3u; j < len && !disqualified; j++) {
          for (uint32_t k = 0u; k < sc_n; k++) { if (sc_res_id[k] == iw[j]) { disqualified = true; break; } }
        }
      } else if (op == 51u || op == 52u) {
        disqualified = true;
      } else if (op == 48u || op == 49u || op == 50u) {
        if (len < 3u || sc_n >= 64u) { disqualified = true; break; }
        uint32_t ty_id = iw[1], res_id = iw[2];
        bool ty_ok = false;
        for (uint32_t k = 0u; k < scalar_ty_n; k++) { if (scalar_ty_id[k] == ty_id) { ty_ok = true; break; } }
        uint32_t sid = 0xFFFFFFFFu;
        for (uint32_t k = 0u; k < dec_n; k++) { if (dec_id[k] == res_id) { sid = dec_val[k]; break; } }
        if (!ty_ok || sid == 0xFFFFFFFFu) { disqualified = true; break; }
        uint64_t defv = 0ull;
        if (op == 48u) defv = 1ull;
        else if (op == 49u) defv = 0ull;
        else if (len >= 5u) defv = (uint64_t)iw[3] | ((uint64_t)iw[4] << 32);
        else if (len >= 4u) defv = (uint64_t)iw[3];
        sc_res_id[sc_n] = res_id; sc_spec_id[sc_n] = sid; sc_def_val[sc_n] = defv; sc_n++;
      } else if (op == 54u && len >= 3u) {
        cur_fn = iw[2];
        if (sc_n == 0u) return;
      }
    } else {
      if (op == 56u) {
        cur_fn = 0u;
      } else if (cur_fn != entry_fn && op != 8u && op != 317u) {
        for (uint32_t j = 1u; j < len && !disqualified; j++) {
          for (uint32_t k = 0u; k < sc_n; k++) { if (sc_res_id[k] == iw[j]) { disqualified = true; break; } }
        }
      }
    }
  }
  if (cur.error || disqualified || sc_n == 0u || entry_fn == 0u) return;

  uint32_t cnt = 0u;
  for (uint32_t i = 0u; i < sc_n; i++) {
    uint32_t sid = sc_spec_id[i];
    for (uint32_t k = 0u; k < cnt; k++) {
      if (out->spec_ids[k] == sid) { *out = p_vk_kit_spirv_spec_ubo_layout_t{}; return; }
    }
    if (cnt >= P_VK_BIND_MAX_SPECS) { *out = p_vk_kit_spirv_spec_ubo_layout_t{}; return; }
    out->spec_ids[cnt] = sid;
    out->defaults[cnt] = sc_def_val[i];
    cnt++;
  }
  for (uint32_t i = 1u; i < cnt; i++) {
    uint32_t ks = out->spec_ids[i];
    uint64_t kd = out->defaults[i];
    uint32_t j = i;
    while (j > 0u && out->spec_ids[j - 1u] > ks) {
      out->spec_ids[j] = out->spec_ids[j - 1u];
      out->defaults[j] = out->defaults[j - 1u];
      j--;
    }
    out->spec_ids[j] = ks;
    out->defaults[j] = kd;
  }
  out->count    = cnt;
  out->eligible = (cnt > 0u) ? 1u : 0u;
}

struct HwScDecl { uint32_t cid; uint32_t core_ty; uint64_t def_val; };

static int hw_spec_scan_inst(const uint32_t *iw, uint32_t op, uint32_t len, uint32_t bound,
                             bs_mem::Vec<int32_t> &spec_id, bs_mem::Vec<uint32_t> &core_ty_of,
                             bs_mem::Vec<uint8_t> &is_spec_const, uint32_t &wg_bi_id,
                             bs_mem::Vec<HwScDecl> &decls) {
  if (op == 331u && len >= 3u && iw[2] == 38u) return -1; /* LocalSizeId */
  if (op == 71u && len >= 4u && iw[1] < bound) {
    if (iw[2] == 1u) spec_id[iw[1]] = (int32_t)iw[3];
    else if (iw[2] == 11u && iw[3] == 25u) wg_bi_id = iw[1];
    return 0;
  }
  if (op == 20u && len >= 2u && iw[1] < bound) { core_ty_of[iw[1]] = BS_SPEC_BOOL; return 0; }
  if (op == 21u && len >= 4u && iw[1] < bound && iw[2] == 32u) {
    core_ty_of[iw[1]] = iw[3] ? BS_SPEC_INT32 : BS_SPEC_UINT32;
    return 0;
  }
  if (op == 22u && len >= 3u && iw[1] < bound && iw[2] == 32u) { core_ty_of[iw[1]] = BS_SPEC_FLOAT; return 0; }
  if (op == 28u && len >= 4u && iw[3] < bound && is_spec_const[iw[3]]) return -1; /* Spec-sized OpTypeArray */
  if ((op == 48u || op == 49u || op == 50u) && len >= 3u && iw[1] < bound && iw[2] < bound) {
    uint32_t ty = iw[1], rid = iw[2];
    is_spec_const[rid] = 1u;
    if (spec_id[rid] < 0) return 0;
    if (core_ty_of[ty] == 0u) return -1; /* Non-32-bit/non-bool spec const requires compile-time specialization */
    for (const HwScDecl &d : decls) { if (d.cid == (uint32_t)spec_id[rid]) return -1; } /* Duplicate SpecId */
    uint64_t dv = (op == 48u) ? 1ull : (op == 49u) ? 0ull
                : (len >= 5u) ? ((uint64_t)iw[3] | ((uint64_t)iw[4] << 32))
                : (len >= 4u) ? (uint64_t)iw[3] : 0ull;
    decls.push_back({(uint32_t)spec_id[rid], core_ty_of[ty], dv});
    return 0;
  }
  if ((op == 51u || op == 52u) && len >= 3u && iw[2] < bound) is_spec_const[iw[2]] = 1u;
  if ((op == 51u || op == 44u) && len >= 4u && wg_bi_id != 0u && iw[2] == wg_bi_id) {
    for (uint32_t k = 3u; k < len; k++) {
      if (op == 51u || (iw[k] < bound && is_spec_const[iw[k]])) return -1;
    }
  }
  return 0;
}

int p_vk_kit_spirv_spv_extract_hw_spec_consts(const uint32_t *words, uint32_t word_count,
                                          const p_vk_kit_spirv_spec_const_t *specs,
                                          uint32_t spec_count,
                                          bs_spec_const_t *out_core_specs,
                                          uint32_t max_out) {
  forge_air::SpvCursor cur;
  if (!forge_air::spv_cursor_init(&cur, words, word_count) || !out_core_specs || max_out == 0u) return -1;
  uint32_t bound = words[3];
  if (bound == 0u || bound > 262144u) return -1;

  bs_mem::Vec<int32_t>  spec_id(bound, -1);
  bs_mem::Vec<uint32_t> core_ty_of(bound, 0u);
  bs_mem::Vec<uint8_t>  is_spec_const(bound, 0u);
  bs_mem::Vec<HwScDecl> decls;
  uint32_t wg_bi_id = 0u;

  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    if (ins.op == 54u) break;
    if (hw_spec_scan_inst(&words[ins.pos], ins.op, ins.len, bound,
                          spec_id, core_ty_of, is_spec_const, wg_bi_id, decls) < 0) return 0;
  }
  if (cur.error) return -1;

  int written = 0;
  uint32_t sc_lim = (spec_count < P_VK_BIND_MAX_SPECS) ? spec_count : P_VK_BIND_MAX_SPECS;
  for (const HwScDecl &d : decls) {
    if ((uint32_t)written >= max_out) break;
    uint64_t val = d.def_val;
    for (uint32_t k = 0u; k < sc_lim && specs; k++) {
      if (specs[k].constant_id == d.cid) { val = specs[k].value_u64; break; }
    }
    bs_spec_const_t *dst = &out_core_specs[written++];
    *dst = bs_spec_const_t{};
    dst->index = d.cid;
    dst->type  = d.core_ty;
    for (uint32_t bi = 0u; bi < 8u; bi++) dst->value[bi] = (uint8_t)((val >> (bi * 8u)) & 0xFFu);
  }
  return written;
}

int p_vk_kit_spirv_spv_stage_io_mismatch(const uint32_t *vs_words, uint32_t vs_wc,
                                     const uint32_t *fs_words, uint32_t fs_wc) {
  forge_air::SpvCursor vc, fc;
  if (!forge_air::spv_cursor_init(&vc, vs_words, vs_wc) ||
      !forge_air::spv_cursor_init(&fc, fs_words, fs_wc)) {
    return 0;
  }
  forge_air::SpvIoSig vsig, fsig;
  forge_air::spv_scan_stage_io(vs_words, vs_wc, 3u, vsig);
  forge_air::spv_scan_stage_io(fs_words, fs_wc, 1u, fsig);
  uint32_t fm = fsig.mask;
  while (fm) {
    uint32_t loc = (uint32_t)__builtin_ctz(fm);
    fm &= fm - 1u;
    if ((vsig.mask & (1u << loc)) == 0u) return 1;
    if (vsig.type_code[loc] != 0u && fsig.type_code[loc] != 0u &&
        vsig.type_code[loc] != fsig.type_code[loc]) return 1;
    if (vsig.is_flat[loc] != fsig.is_flat[loc]) return 1;
  }
  return 0;
}

typedef struct spv_rt_bi_bit {
  uint32_t builtin_id;
  uint32_t mask_bit;
} spv_rt_bi_bit_t;

static constexpr spv_rt_bi_bit_t kSpvRtBuiltinBits[] = {
  { forge_air::kBiPrimitiveId,                   P_VK_RT_CTX_NEED_PRIM_ID      },
  { forge_air::kBiRayGeometryIndex,              P_VK_RT_CTX_NEED_GEOM_ID      },
  { forge_air::kBiInstanceId,                    P_VK_RT_CTX_NEED_INST_ID      },
  { forge_air::kBiInstanceIndex,                 P_VK_RT_CTX_NEED_INST_ID      },
  { forge_air::kBiInstanceCustomIndex,           P_VK_RT_CTX_NEED_CUSTOM_IDX   },
  { forge_air::kBiObjectRayOrigin,               P_VK_RT_CTX_NEED_OBJ_RAY      },
  { forge_air::kBiObjectRayDirection,            P_VK_RT_CTX_NEED_OBJ_RAY      },
  { forge_air::kBiObjectToWorld,                 P_VK_RT_CTX_NEED_OBJ_TO_WORLD },
  { forge_air::kBiWorldToObject,                 P_VK_RT_CTX_NEED_WORLD_TO_OBJ },
  { forge_air::kBiHitKind,                       P_VK_RT_CTX_NEED_HIT_KIND     },
  { forge_air::kBiHitTriangleVertexPositionsKHR, P_VK_RT_CTX_NEED_PRIM_DATA    },
  { forge_air::kBiRayTmax,                       P_VK_RT_CTX_NEED_RAY_TMAX     },
  { forge_air::kBiHitTNV,                        P_VK_RT_CTX_NEED_RAY_TMAX     },
};

static uint32_t spv_rt_builtin_mask(uint32_t bi) {
  for (size_t i = 0u; i < sizeof(kSpvRtBuiltinBits) / sizeof(kSpvRtBuiltinBits[0]); i++) {
    if (kSpvRtBuiltinBits[i].builtin_id == bi) return kSpvRtBuiltinBits[i].mask_bit;
  }
  return 0u;
}

static uint32_t spv_rt_stage_exec_model(uint32_t stage) {
  static constexpr uint32_t kModels[6] = { 5313u, 5316u, 5317u, 5315u, 5314u, 5318u };
  return (stage >= BS_SMELTER_STAGE_RGEN && stage <= BS_SMELTER_STAGE_RCALL)
             ? kModels[stage - BS_SMELTER_STAGE_RGEN] : 0u;
}

int p_vk_kit_spirv_scan_rt_stage(const uint32_t *words, uint32_t word_count,
                                 uint32_t stage, const char *spv_entry_or_null,
                                 p_vk_kit_spirv_rt_stage_info_t *out) {
  if (!out) return 0;
  out->ctx_need_mask = P_VK_RT_CTX_NEED_ALL;
  out->is_noop       = 0u;
  out->has_trace     = 1u;
  out->pad_[0]       = 0u;
  out->pad_[1]       = 0u;
  uint32_t want_em = spv_rt_stage_exec_model(stage);
  forge_air::SpvCursor cur;
  if (!want_em || !forge_air::spv_cursor_init(&cur, words, word_count)) return 0;

  uint32_t ep_fn_id = 0u, mask = 0u;
  uint8_t  has_trace = 0u, in_ep = 0u, saw_ep_body = 0u, ep_noop = 1u;
  forge_air::SpvInst ins;
  while (forge_air::spv_cursor_next(&cur, &ins)) {
    const uint32_t *iw = &words[ins.pos];
    if (ins.op == 15u && ins.len >= 4u && iw[1] == want_em && ep_fn_id == 0u) {
      if (!spv_entry_or_null || !spv_entry_or_null[0] || spv_str_eq_words(&iw[3], ins.len - 3u, spv_entry_or_null)) {
        ep_fn_id = iw[2];
      }
      continue;
    }
    if (ins.op == 71u && ins.len >= 4u && iw[2] == forge_air::kDecBuiltIn) {
      mask |= spv_rt_builtin_mask(iw[3]);
      continue;
    }
    if (ins.op == 72u && ins.len >= 5u && iw[3] == forge_air::kDecBuiltIn) {
      mask |= spv_rt_builtin_mask(iw[4]);
      continue;
    }
    if (ins.op == 59u && ins.len >= 4u) {
      if (iw[3] == forge_air::kScHitAttribute) mask |= P_VK_RT_CTX_NEED_BARY;
      if (iw[3] == forge_air::kScShaderRecordBufferKHR) mask |= P_VK_RT_CTX_NEED_SBT_REC;
      if (in_ep) ep_noop = 0u;
      continue;
    }
    if (ins.op == 54u && ins.len >= 3u) {
      in_ep = (ep_fn_id != 0u && iw[2] == ep_fn_id) ? 1u : 0u;
      if (in_ep) saw_ep_body = 1u;
      continue;
    }
    if (ins.op == 56u) {
      in_ep = 0u;
      continue;
    }
    if (ins.op == static_cast<uint32_t>(forge_air::SpvOp::OpTraceRayKHR) ||
        ins.op == static_cast<uint32_t>(forge_air::SpvOp::OpExecuteCallableKHR)) {
      has_trace = 1u;
    }
    if (in_ep && ins.op != 248u && ins.op != 253u && ins.op != 0u && ins.op != 8u && ins.op != 317u) {
      ep_noop = 0u;
    }
  }
  if (cur.error || !saw_ep_body) return 0;
  out->ctx_need_mask = mask;
  out->is_noop       = ep_noop;
  out->has_trace     = has_trace;
  return 1;
}

}  // extern "C"
