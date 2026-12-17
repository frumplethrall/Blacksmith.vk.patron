/*
 * Blacksmith/smelter/src/smelter_filter_classify.cpp
 * Layer 1a: Shot 119 compile-time pure fullscreen filter classifier & kernel constant extractor.
 * Consumes SpvCursor from smelter_spv_reflect.cpp. ZERO raw memcpy/memset/malloc/calloc, ZERO globals.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv.h"

#include <bit>
#include <cmath>
namespace {

constexpr uint32_t kMaxBound  = 131072u;
constexpr uint32_t kMaxSmems  = 256u;
constexpr uint32_t kMaxArrays = 32u;

enum TyKind : uint8_t {
  TY_NONE = 0u, TY_F32 = 1u, TY_U32 = 2u, TY_VEC = 3u,
  TY_IMG  = 4u, TY_SMP = 5u, TY_SIMG = 6u, TY_ARR = 7u, TY_STR = 8u, TY_PTR = 9u
};

struct SpvFarr {
  uint32_t id;
  uint8_t  len;
  float    vals[P_VK_KIT_SPIRV_FILTER_MAX_TAPS];
};

struct SpvSmem {
  uint32_t sid, mem, off;
};

bool fc_op_is_discard(uint32_t op) {
  return op == 252u || op == 4416u || op == 5380u;
}

uint32_t lookup_smem_off(const SpvSmem *sm, uint32_t cnt, uint32_t sid, uint32_t mem) {
  for (uint32_t i = 0u; i < cnt; i++) {
    if (sm[i].sid == sid && sm[i].mem == mem) return sm[i].off;
  }
  return 0u;
}

bool is_weights_arr(const SpvFarr &a) {
  if (a.len < 3u || a.len > P_VK_KIT_SPIRV_FILTER_MAX_TAPS) return false;
  float sum = 0.0f;
  for (uint32_t i = 0u; i < a.len; i++) {
    float v = a.vals[i];
    if (!std::isfinite(v) || v <= 0.0f || v > 1.0f) return false;
    sum += v;
  }
  return std::fabs(sum - 1.0f) <= 0.03f;
}

bool is_offsets_arr(const SpvFarr &a) {
  if (a.len < 3u || a.len > P_VK_KIT_SPIRV_FILTER_MAX_TAPS) return false;
  bool inc = true, dec = true;
  for (uint32_t i = 0u; i < a.len; i++) {
    float v = a.vals[i];
    if (!std::isfinite(v) || std::fabs(v) > 32.0f) return false;
    if (i > 0u) {
      if (v <= a.vals[i - 1u]) inc = false;
      if (v >= a.vals[i - 1u]) dec = false;
    }
  }
  if (!inc && !dec) return false;
  float lo = inc ? a.vals[0] : a.vals[a.len - 1u];
  float hi = inc ? a.vals[a.len - 1u] : a.vals[0];
  return (lo < 0.0f && hi > 0.0f);
}

}  // namespace

extern "C" int p_vk_kit_spirv_classify_filter(const uint32_t *w, uint32_t wc,
                                          p_vk_kit_spirv_filter_meta_t *out_meta) {
  if (out_meta) bs_mem::zero_obj(*out_meta);
  if (!w || wc < 5u || w[0] != forge_air::kSpvMagic) return 0;
  uint32_t bound = w[3];
  if (bound < 4u || bound > kMaxBound) return 0;

  bs_mem::Vec<uint8_t>  ty_kind(bound, 0u);
  bs_mem::Vec<uint8_t>  sc_arr(bound, 0xFFu), set_arr(bound, 0xFFu);
  bs_mem::Vec<uint8_t>  bnd_arr(bound, 0xFFu), loc_arr(bound, 0xFFu);
  bs_mem::Vec<uint8_t>  c_kind(bound, 0u), ref_c(bound, 0u);
  bs_mem::Vec<uint32_t> c_raw(bound, 0u), ref_a(bound, 0u), ref_b(bound, 0u);

  SpvSmem  smems[kMaxSmems]; bs_mem_zero(nullptr, smems, sizeof(smems));
  uint32_t smem_cnt = 0u;
  SpvFarr  farrs[kMaxArrays]; bs_mem_zero(nullptr, farrs, sizeof(farrs));
  uint32_t farr_cnt = 0u;

  uint32_t exec_model = 0xFFFFFFFFu;
  bool     rejected   = false;
  uint32_t img_var_ids[4] = {}, img_sample_cnt[4] = {}, img_fetch_cnt[4] = {}, img_zw_extract_cnt[4] = {};
  uint32_t img_var_cnt = 0u, out0_var_id = 0u, out0_is_scalar = 0u;
  uint32_t branch_cnt = 0u, loop_merge_cnt = 0u, ford_gt_cnt = 0u, dot_cnt = 0u, fdiv_cnt = 0u;
  uint32_t tex0_samples = 0u, tex1_samples = 0u, fadd_cnt = 0u, fmul_cnt = 0u;
  uint32_t has_const_inv_n = 0u, tex1_added = 0u;

  float    mb_half_bias = 0.0f, mb_speed_scale = 0.0f;
  bool     mb_half_bias_exact = false;
  float    f32_consts[128]; bs_mem_zero(nullptr, f32_consts, sizeof(f32_consts));
  uint32_t f32_const_cnt = 0u;

  uint8_t  ubo_scale_found = 0u, ubo_scale_set = 0u, ubo_scale_bind = 0u, ubo_scale_comp = 0u;
  uint32_t ubo_scale_off = 0u;

  for (uint32_t pass_i = 0u; pass_i < 2u && !rejected; pass_i++) {
    forge_air::SpvCursor cur;
    if (!forge_air::spv_cursor_init(&cur, w, wc)) break;
    forge_air::SpvInst ins;
    while (!rejected && forge_air::spv_cursor_next(&cur, &ins)) {
      uint32_t op = ins.op, n = ins.len;
      const uint32_t *iw = &w[ins.pos];

      if (pass_i == 1u) {
        if (op == 245u && n >= 5u && iw[2] < bound) {
          uint32_t rid = iw[2];
          for (uint32_t k = 3u; k + 1u < n; k += 2u) {
            uint32_t src = iw[k];
            if (src < bound && (ref_c[src] & 3u) != 0u) ref_c[rid] |= (ref_c[src] & 3u);
          }
        } else if (op == 79u && n >= 5u && iw[2] < bound) {
          uint32_t rid = iw[2], a = iw[3], b = iw[4];
          if (a < bound && (ref_c[a] & 3u)) ref_c[rid] |= (ref_c[a] & 3u);
          if (b < bound && (ref_c[b] & 3u)) ref_c[rid] |= (ref_c[b] & 3u);
        } else if (op == 80u && n >= 4u && iw[2] < bound) {
          uint32_t rid = iw[2];
          for (uint32_t k = 3u; k < n; k++) {
            if (iw[k] < bound && (ref_c[iw[k]] & 3u)) ref_c[rid] |= (ref_c[iw[k]] & 3u);
          }
        } else if (op == 133u || op == 142u) {
          if (n >= 5u && iw[2] < bound && iw[3] < bound && iw[4] < bound) {
            uint32_t rid = iw[2], a = iw[3], b = iw[4];
            uint8_t ta = ref_c[a] & 3u, tb = ref_c[b] & 3u;
            if (ta == 1u || tb == 1u) ref_c[rid] |= 1u;
            uint32_t ubo_id = 0u;
            if ((ref_c[a] & 0x80u) && (tb & 1u)) ubo_id = a;
            else if ((ref_c[b] & 0x80u) && (ta & 1u)) ubo_id = b;
            if (ubo_id != 0u && ref_a[ubo_id] < bound) {
              uint32_t uvar = ref_a[ubo_id];
              ubo_scale_found = 1u;
              ubo_scale_set   = (set_arr[uvar] != 0xFFu) ? set_arr[uvar] : 0u;
              ubo_scale_bind  = (bnd_arr[uvar] != 0xFFu) ? bnd_arr[uvar] : 0u;
              ubo_scale_off   = ref_b[ubo_id];
              ubo_scale_comp  = (uint8_t)(ref_c[ubo_id] & 3u);
            }
          }
        } else if (op == 129u && n >= 5u && iw[2] < bound && iw[3] < bound && iw[4] < bound) {
          uint32_t rid = iw[2], a = iw[3], b = iw[4];
          uint8_t ta = ref_c[a] & 3u, tb = ref_c[b] & 3u;
          if (((ta & 1u) && (tb & 2u)) || ((ta & 2u) && (tb & 1u))) {
            tex1_added = 1u;
            ref_c[rid] |= 3u;
          } else if ((ta & 1u) || (tb & 1u)) {
            ref_c[rid] |= 1u;
          }
        }
        continue;
      }

      switch (op) {
        case 15u:
          if (n >= 4u) exec_model = iw[1];
          break;
        case 71u:
          if (n >= 4u && iw[1] < bound) {
            uint32_t tid = iw[1], dec = iw[2], val = iw[3];
            if (dec == 34u && val < 255u) set_arr[tid] = (uint8_t)val;
            else if (dec == 33u && val < 255u) bnd_arr[tid] = (uint8_t)val;
            else if (dec == 30u && val < 255u) loc_arr[tid] = (uint8_t)val;
          }
          break;
        case 72u:
          if (n >= 5u && iw[2] < 1024u && iw[3] == 35u && smem_cnt < kMaxSmems) {
            smems[smem_cnt++] = SpvSmem{iw[1], iw[2], iw[4]};
          }
          break;
        case 21u:
          if (n >= 4u && iw[1] < bound && iw[2] == 32u) ty_kind[iw[1]] = TY_U32;
          break;
        case 22u:
          if (n >= 3u && iw[1] < bound && iw[2] == 32u) ty_kind[iw[1]] = TY_F32;
          break;
        case 23u:
          if (n >= 4u && iw[1] < bound) { ty_kind[iw[1]] = TY_VEC; ref_a[iw[1]] = iw[2]; ref_b[iw[1]] = iw[3]; }
          break;
        case 25u:
          if (n >= 3u && iw[1] < bound) ty_kind[iw[1]] = TY_IMG;
          break;
        case 26u:
          if (n >= 2u && iw[1] < bound) ty_kind[iw[1]] = TY_SMP;
          break;
        case 27u:
          if (n >= 3u && iw[1] < bound) { ty_kind[iw[1]] = TY_SIMG; ref_a[iw[1]] = iw[2]; }
          break;
        case 28u:
          if (n >= 4u && iw[1] < bound) { ty_kind[iw[1]] = TY_ARR; ref_a[iw[1]] = iw[2]; ref_b[iw[1]] = iw[3]; }
          break;
        case 30u:
          if (n >= 2u && iw[1] < bound) ty_kind[iw[1]] = TY_STR;
          break;
        case 32u:
          if (n >= 4u && iw[1] < bound) {
            ty_kind[iw[1]] = TY_PTR;
            sc_arr[iw[1]]  = (iw[2] < 255u) ? (uint8_t)iw[2] : 0xFFu;
            ref_a[iw[1]]   = iw[3];
          }
          break;
        case 43u:
          if (n == 4u && iw[1] < bound && iw[2] < bound) {
            uint32_t ty = iw[1], rid = iw[2], val = iw[3];
            if (ty_kind[ty] == TY_U32) {
              c_kind[rid] = 1u; c_raw[rid] = val;
            } else if (ty_kind[ty] == TY_F32) {
              c_kind[rid] = 2u; c_raw[rid] = val;
              float fv = std::bit_cast<float>(val);
              if (std::isfinite(fv)) {
                if (f32_const_cnt < 128u) f32_consts[f32_const_cnt++] = fv;
                if (std::fabs(fv - 0.4980392158f) < 0.002f) {
                  mb_half_bias = fv; mb_half_bias_exact = true;
                } else if (!mb_half_bias_exact && std::fabs(fv - 0.5f) < 1e-4f) {
                  mb_half_bias = fv;
                }
              }
            }
          }
          break;
        case 44u:
          if (n >= 5u && iw[1] < bound && iw[2] < bound) {
            uint32_t ty = iw[1], rid = iw[2], cnt = n - 3u;
            if (ty_kind[ty] == TY_ARR && ref_a[ty] < bound && ty_kind[ref_a[ty]] == TY_F32 &&
                cnt >= 3u && cnt <= P_VK_KIT_SPIRV_FILTER_MAX_TAPS && farr_cnt < kMaxArrays) {
              bool all_f32 = true;
              SpvFarr tmp{};
              tmp.id = rid; tmp.len = (uint8_t)cnt;
              for (uint32_t i = 0u; i < cnt; i++) {
                uint32_t cid = iw[3u + i];
                if (cid >= bound || c_kind[cid] != 2u) { all_f32 = false; break; }
                tmp.vals[i] = std::bit_cast<float>(c_raw[cid]);
              }
              if (all_f32) farrs[farr_cnt++] = tmp;
            }
          }
          break;
        case 59u:
          if (n >= 4u && iw[1] < bound && iw[2] < bound) {
            uint32_t pty = iw[1], rid = iw[2], sc = iw[3];
            sc_arr[rid] = (sc < 255u) ? (uint8_t)sc : 0xFFu;
            uint32_t ptee = (ty_kind[pty] == TY_PTR) ? ref_a[pty] : 0u;
            ref_a[rid] = ptee;
            if (sc == 0u && ptee < bound) {
              uint8_t pk = ty_kind[ptee];
              if (pk == TY_IMG || pk == TY_SIMG) {
                if (img_var_cnt < 4u) img_var_ids[img_var_cnt] = rid;
                img_var_cnt++;
                if (img_var_cnt > 3u) rejected = true;
              }
            } else if (sc == 3u && loc_arr[rid] != 0xFFu) {
              if (loc_arr[rid] > 0u) rejected = true;
              else {
                out0_var_id = rid;
                if (ptee < bound && ty_kind[ptee] == TY_F32) out0_is_scalar = 1u;
              }
            }
          }
          break;
        case 99u: rejected = true; break;
        case 246u: loop_merge_cnt++; break;
        case 250u: case 251u: branch_cnt++; break;
        case 148u: dot_cnt++; break;
        case 136u: fdiv_cnt++; break;
        case 186u: ford_gt_cnt++; break;
        case 65u:
        case 66u:
          if (n >= 5u && iw[2] < bound && iw[3] < bound) {
            uint32_t rid = iw[2], base = iw[3];
            sc_arr[rid] = sc_arr[base];
            if (sc_arr[base] == 2u) {
              uint32_t stype = ref_a[base], idx0 = iw[4], boff = 0u;
              uint8_t comp = 0u;
              if (idx0 < bound && c_kind[idx0] == 1u) boff = lookup_smem_off(smems, smem_cnt, stype, c_raw[idx0]);
              if (n >= 6u && iw[5] < bound && c_kind[iw[5]] == 1u && c_raw[iw[5]] < 4u) comp = (uint8_t)c_raw[iw[5]];
              ref_a[rid] = base; ref_b[rid] = boff; ref_c[rid] = (uint8_t)(0x80u | comp);
            }
          }
          break;
        case 61u:
          if (n >= 4u && iw[2] < bound && iw[3] < bound) {
            uint32_t rid = iw[2], ptr = iw[3];
            if (sc_arr[ptr] == 0u) ref_a[rid] = ptr;
            else if (sc_arr[ptr] == 2u) { ref_a[rid] = ref_a[ptr]; ref_b[rid] = ref_b[ptr]; ref_c[rid] = ref_c[ptr]; }
          }
          break;
        case 79u:
          if (n >= 5u && iw[2] < bound) {
            uint32_t rid = iw[2], a = iw[3], b = iw[4];
            if (a < bound && (ref_c[a] & 3u)) ref_c[rid] |= (ref_c[a] & 3u);
            if (b < bound && (ref_c[b] & 3u)) ref_c[rid] |= (ref_c[b] & 3u);
          }
          break;
        case 80u:
          if (n >= 4u && iw[2] < bound) {
            uint32_t rid = iw[2];
            for (uint32_t k = 3u; k < n; k++) {
              if (iw[k] < bound && (ref_c[iw[k]] & 3u)) ref_c[rid] |= (ref_c[iw[k]] & 3u);
            }
          }
          break;
        case 81u:
          if (n >= 5u && iw[2] < bound && iw[3] < bound) {
            uint32_t rid = iw[2], src = iw[3], comp = iw[4];
            if ((ref_c[src] & 0x80u) && comp < 4u) {
              ref_a[rid] = ref_a[src]; ref_b[rid] = ref_b[src]; ref_c[rid] = (uint8_t)(0x80u | comp);
            } else if ((ref_c[src] & 3u) >= 1u && (ref_c[src] & 3u) <= 3u && comp >= 2u) {
              uint32_t vi = (uint32_t)(ref_c[src] & 3u) - 1u;
              img_zw_extract_cnt[vi]++;
              if (comp == 2u) ref_c[rid] |= 0x20u;
            }
          }
          break;
        case 86u:
          if (n >= 5u && iw[2] < bound && iw[3] < bound) ref_a[iw[2]] = ref_a[iw[3]];
          break;
        case 100u:
          if (n >= 4u && iw[2] < bound && iw[3] < bound) ref_a[iw[2]] = ref_a[iw[3]];
          break;
        case 87u: case 88u: case 95u: case 98u:
          if (n >= 5u && iw[2] < bound && iw[3] < bound) {
            uint32_t rid = iw[2], var = ref_a[iw[3]];
            bool is_fetch = (op == 95u || op == 98u);
            for (uint32_t vi = 0u; vi < img_var_cnt && vi < 3u; vi++) {
              if (var == img_var_ids[vi]) {
                if (is_fetch) img_fetch_cnt[vi]++; else img_sample_cnt[vi]++;
                if (vi == 0u) tex0_samples++; else if (vi == 1u) tex1_samples++;
                ref_c[rid] = (uint8_t)(vi + 1u);
                break;
              }
            }
          }
          break;
        case 129u:
          if (n >= 5u && iw[2] < bound && iw[3] < bound && iw[4] < bound) {
            uint32_t rid = iw[2], a = iw[3], b = iw[4];
            fadd_cnt++;
            uint8_t ta = ref_c[a] & 3u, tb = ref_c[b] & 3u;
            if ((ta == 1u && tb == 2u) || (ta == 2u && tb == 1u)) { tex1_added = 1u; ref_c[rid] = 3u; }
            else if (ta == 1u || tb == 1u) ref_c[rid] = 1u;
          }
          break;
        case 133u:
        case 142u:
          if (n >= 5u && iw[2] < bound && iw[3] < bound && iw[4] < bound) {
            uint32_t rid = iw[2], a = iw[3], b = iw[4];
            fmul_cnt++;
            uint8_t ta = ref_c[a] & 3u, tb = ref_c[b] & 3u;
            if (ta == 1u || tb == 1u) ref_c[rid] = 1u;
            uint32_t ubo_id = 0u;
            if ((ref_c[a] & 0x80u) && tb == 1u) ubo_id = a;
            else if ((ref_c[b] & 0x80u) && ta == 1u) ubo_id = b;
            if (ubo_id != 0u && ref_a[ubo_id] < bound) {
              uint32_t uvar = ref_a[ubo_id];
              ubo_scale_found = 1u;
              ubo_scale_set   = (set_arr[uvar] != 0xFFu) ? set_arr[uvar] : 0u;
              ubo_scale_bind  = (bnd_arr[uvar] != 0xFFu) ? bnd_arr[uvar] : 0u;
              ubo_scale_off   = ref_b[ubo_id];
              ubo_scale_comp  = (uint8_t)(ref_c[ubo_id] & 3u);
            }
            if (op == 133u && a == b && (ref_c[a] & 0x20u)) {
              ref_c[rid] |= 0x40u;
            } else if (op == 133u) {
              if ((ref_c[a] & 0x40u) && c_kind[b] == 2u) {
                float sc = std::bit_cast<float>(c_raw[b]);
                if (sc >= 0.005f && sc <= 0.25f) mb_speed_scale = sc;
              } else if ((ref_c[b] & 0x40u) && c_kind[a] == 2u) {
                float sc = std::bit_cast<float>(c_raw[a]);
                if (sc >= 0.005f && sc <= 0.25f) mb_speed_scale = sc;
              }
            }
            if (c_kind[a] == 2u || c_kind[b] == 2u) {
              float fv = std::bit_cast<float>(c_kind[a] == 2u ? c_raw[a] : c_raw[b]);
              if (fv > 0.05f && fv <= 1.0f) has_const_inv_n = 1u;
            }
          }
          break;
        case 62u:
          if (n >= 3u && iw[1] < bound && (sc_arr[iw[1]] == 12u || sc_arr[iw[1]] == 2u)) rejected = true;
          break;
        default:
          if (forge_air::spv_op_is_atomic(op) || fc_op_is_discard(op)) rejected = true;
          break;
      }
    }
  }

  int classified = 0;
  if (!rejected && exec_model == 4u && img_var_cnt >= 1u && img_var_cnt <= 3u && out0_var_id != 0u) {
    if (img_var_cnt <= 2u) {
      int best_w = -1, best_o = -1;
      for (uint32_t i = 0u; i < farr_cnt; i++) {
        if (!is_weights_arr(farrs[i])) continue;
        for (uint32_t j = 0u; j < farr_cnt; j++) {
          if (i == j || farrs[j].len != farrs[i].len) continue;
          if (is_offsets_arr(farrs[j])) { best_w = (int)i; best_o = (int)j; break; }
        }
        if (best_w >= 0) break;
      }
      if (best_w >= 0 && best_o >= 0 && tex0_samples >= 1u &&
          (img_var_cnt == 1u || (img_var_cnt == 2u && tex1_samples == 1u && tex1_added))) {
        if (out_meta) {
          out_meta->kind               = P_VK_KIT_SPIRV_FILTER_SEPARABLE_BLUR;
          out_meta->tap_count          = farrs[best_w].len;
          out_meta->has_accum_tex      = (img_var_cnt == 2u) ? 1u : 0u;
          out_meta->has_mode_branch    = (branch_cnt > 0u) ? 1u : 0u;
          out_meta->tex0_set           = (set_arr[img_var_ids[0]] != 0xFFu) ? set_arr[img_var_ids[0]] : 0u;
          out_meta->tex0_bind          = (bnd_arr[img_var_ids[0]] != 0xFFu) ? bnd_arr[img_var_ids[0]] : 0u;
          if (img_var_cnt == 2u) {
            out_meta->tex1_set         = (set_arr[img_var_ids[1]] != 0xFFu) ? set_arr[img_var_ids[1]] : 0u;
            out_meta->tex1_bind        = (bnd_arr[img_var_ids[1]] != 0xFFu) ? bnd_arr[img_var_ids[1]] : 0u;
          }
          out_meta->has_ubo_scale      = ubo_scale_found;
          out_meta->scale_ubo_set      = ubo_scale_set;
          out_meta->scale_ubo_bind     = ubo_scale_bind;
          out_meta->scale_ubo_comp     = ubo_scale_comp;
          out_meta->scale_ubo_byte_off = ubo_scale_off;
          for (uint32_t k = 0u; k < farrs[best_w].len; k++) {
            out_meta->weights[k] = farrs[best_w].vals[k];
            out_meta->offsets[k] = farrs[best_o].vals[k];
          }
        }
        classified = 1;
      } else if (farr_cnt == 0u && img_var_cnt == 1u && !out0_is_scalar &&
                 img_fetch_cnt[0] >= 2u && img_sample_cnt[0] == 0u &&
                 loop_merge_cnt >= 1u && ford_gt_cnt >= 1u) {
        if (out_meta) {
          out_meta->kind      = P_VK_KIT_SPIRV_FILTER_MBLUR_TILEMAX;
          out_meta->tap_count = (uint8_t)img_fetch_cnt[0];
          out_meta->tex0_set  = (set_arr[img_var_ids[0]] != 0xFFu) ? set_arr[img_var_ids[0]] : 0u;
          out_meta->tex0_bind = (bnd_arr[img_var_ids[0]] != 0xFFu) ? bnd_arr[img_var_ids[0]] : 0u;
        }
        classified = 1;
      } else if (farr_cnt == 0u && img_var_cnt == 1u && !out0_is_scalar &&
                 img_sample_cnt[0] == 9u && img_fetch_cnt[0] == 0u &&
                 ford_gt_cnt >= 8u && dot_cnt >= 4u) {
        if (out_meta) {
          out_meta->kind       = P_VK_KIT_SPIRV_FILTER_MBLUR_NEIGHBORMAX;
          out_meta->tap_count  = 9u;
          out_meta->tex0_set   = (set_arr[img_var_ids[0]] != 0xFFu) ? set_arr[img_var_ids[0]] : 0u;
          out_meta->tex0_bind  = (bnd_arr[img_var_ids[0]] != 0xFFu) ? bnd_arr[img_var_ids[0]] : 0u;
          out_meta->weights[0] = (mb_half_bias > 0.0f) ? mb_half_bias : 0.5f;
        }
        classified = 1;
      } else if (farr_cnt == 0u && img_var_cnt == 1u && tex0_samples >= 1u && tex0_samples <= 16u &&
                 (tex0_samples == 1u || (fadd_cnt >= tex0_samples - 1u && (has_const_inv_n || fmul_cnt >= 1u)))) {
        if (out_meta) {
          out_meta->kind            = out0_is_scalar ? P_VK_KIT_SPIRV_FILTER_REDUCE_SCALAR
                                                     : P_VK_KIT_SPIRV_FILTER_DOWNSAMPLE_BOX;
          out_meta->tap_count       = (uint8_t)tex0_samples;
          out_meta->has_mode_branch = (branch_cnt > 0u) ? 1u : 0u;
          out_meta->tex0_set        = (set_arr[img_var_ids[0]] != 0xFFu) ? set_arr[img_var_ids[0]] : 0u;
          out_meta->tex0_bind       = (bnd_arr[img_var_ids[0]] != 0xFFu) ? bnd_arr[img_var_ids[0]] : 0u;
        }
        classified = 1;
      }
    } else if (img_var_cnt == 3u && !out0_is_scalar && fdiv_cnt >= 1u) {
      int neigh_i = -1, pair_a = -1, pair_b = -1;
      for (int vi = 0; vi < 3; vi++) {
        if (img_sample_cnt[vi] == 1u && neigh_i < 0) neigh_i = vi;
        else if (pair_a < 0) pair_a = vi;
        else pair_b = vi;
      }
      if (neigh_i >= 0 && pair_a >= 0 && pair_b >= 0 &&
          img_sample_cnt[pair_a] == img_sample_cnt[pair_b] &&
          img_sample_cnt[pair_a] >= 5u && (img_sample_cnt[pair_a] & 1u) == 1u) {
        uint32_t pairs = (img_sample_cnt[pair_a] - 1u) / 2u;
        if (pairs >= 2u && pairs <= P_VK_KIT_SPIRV_FILTER_MAX_TAPS &&
            dot_cnt >= 2u * pairs && ford_gt_cnt >= 2u * pairs &&
            img_zw_extract_cnt[pair_a] != img_zw_extract_cnt[pair_b]) {
          int enc_i = (img_zw_extract_cnt[pair_a] > img_zw_extract_cnt[pair_b]) ? pair_a : pair_b;
          int col_i = (enc_i == pair_a) ? pair_b : pair_a;
          float target_step = 1.0f / (float)(2u * pairs + 2u);
          float found_step  = target_step;
          for (uint32_t ci = 0u; ci < f32_const_cnt; ci++) {
            if (std::fabs(f32_consts[ci] - target_step) <= target_step * 0.05f) {
              found_step = f32_consts[ci];
              break;
            }
          }
          if (out_meta) {
            out_meta->kind       = P_VK_KIT_SPIRV_FILTER_MBLUR_GATHER;
            out_meta->tap_count  = (uint8_t)pairs;
            out_meta->tex0_set   = (set_arr[img_var_ids[col_i]] != 0xFFu) ? set_arr[img_var_ids[col_i]] : 0u;
            out_meta->tex0_bind  = (bnd_arr[img_var_ids[col_i]] != 0xFFu) ? bnd_arr[img_var_ids[col_i]] : 0u;
            out_meta->tex1_set   = (set_arr[img_var_ids[enc_i]] != 0xFFu) ? set_arr[img_var_ids[enc_i]] : 0u;
            out_meta->tex1_bind  = (bnd_arr[img_var_ids[enc_i]] != 0xFFu) ? bnd_arr[img_var_ids[enc_i]] : 0u;
            out_meta->tex2_set   = (set_arr[img_var_ids[neigh_i]] != 0xFFu) ? set_arr[img_var_ids[neigh_i]] : 0u;
            out_meta->tex2_bind  = (bnd_arr[img_var_ids[neigh_i]] != 0xFFu) ? bnd_arr[img_var_ids[neigh_i]] : 0u;
            out_meta->weights[0] = (mb_half_bias > 0.0f) ? mb_half_bias : 0.4980392158f;
            out_meta->weights[1] = (mb_speed_scale > 0.0f) ? mb_speed_scale : 0.03125f;
            out_meta->weights[2] = found_step;
          }
          classified = 1;
        }
      }
    }
  }
  return classified;
}
