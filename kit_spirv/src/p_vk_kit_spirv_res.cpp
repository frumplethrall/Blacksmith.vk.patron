/*
 * Blacksmith/smelter/src/smelter_spv_res.cpp
 * Layer 1b: Single-source-of-truth Metal 4 resource planner and prologue binder
 * (ResourcePlanner) shared across all standalone stages (VS/FS/CS/Task/Mesh/RT)
 * and embedded multi-stage pipelines (VS+[TCS]+TES, VS+GS).
 *
 * Owns deterministic ArgumentTable slot allocation, multi-stage deduplication with
 * atomic addrspace(2)->addrspace(1) promotion (updating ptypes + pmetas together),
 * Tier-2 Argument Buffers (inline UBO, dynamic offsets, descriptor arrays),
 * overflow buffer tables, bindless tables, BDA (strictly addrspace 1), and pull-VB.
 */
#include "p_vk_kit_spirv_internal.hpp"

namespace forge_air {

bool smelter_img_arr_is_bindless(const p_vk_kit_spirv_bind_entry_t *be, STypeKind kind) {
  if (!be) return (kind == STypeKind::RuntimeArray);
  if ((be->flags & P_VK_BIND_FLAG_BINDLESS) != 0u) return true;
  return (kind == STypeKind::RuntimeArray && (be->flags & P_VK_BIND_FLAG_ARGBUF) == 0u);
}

namespace {

const p_vk_kit_spirv_bind_entry_t *find_res_bind(const LowerOpts &opts, uint32_t set, uint32_t bnd,
                                             uint8_t kind) {
  return p_vk_kit_spirv_bind_map_find(opts.bind_map, opts.bind_map_count, set, bnd, (uint32_t)kind);
}

uint32_t resolve_res_slot(const LowerOpts &opts, uint32_t set, uint32_t bnd,
                          uint8_t kind, uint32_t fallback) {
  const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(opts, set, bnd, kind);
  return be ? (uint32_t)be->msl_idx : fallback;
}

bs_mem::Str res_slot_name(const char *pfx, uint32_t set, uint32_t bnd, uint32_t idx = UINT32_MAX) {
  bs_mem::Str s = bs_mem::Str(pfx) + "_" + bs_mem::to_str(set) + "_" + bs_mem::to_str(bnd);
  if (idx != UINT32_MAX) s += "_" + bs_mem::to_str(idx);
  return s;
}

uint32_t find_set_size_tbl_id(const LowerOpts &opts, uint32_t set) {
  const p_vk_kit_spirv_bind_entry_t *sz_be = find_res_bind(opts, set, 0xFFFFFFFFu, 3u);
  return sz_be ? (uint32_t)sz_be->msl_idx : UINT32_MAX;
}

uint32_t find_robust_size_tbl_id(const LowerOpts &opts, uint32_t set, bool is_ssbo) {
  uint32_t need = is_ssbo ? BS_SMELTER_ROBUST_SSBO : BS_SMELTER_ROBUST_UBO;
  return ((opts.robust_flags & need) != 0u) ? find_set_size_tbl_id(opts, set) : UINT32_MAX;
}

uint32_t find_ind_robust_size_slot(const LowerOpts &opts, const p_vk_kit_spirv_bind_entry_t *be, bool is_ssbo) {
  uint32_t need = is_ssbo ? BS_SMELTER_ROBUST_SSBO : BS_SMELTER_ROBUST_UBO;
  return (be && be->aux != 0u && (opts.robust_flags & need) != 0u) ? (uint32_t)be->aux : UINT32_MAX;
}

void bind_argbuf_buf_size(Module &mod, Builder &b, ValueId set_base,
                          const StageResourcePlan::ArgBufLoad &al, ValueId doff, LowerCtx &c) {
  if (al.is_inline) {
    if (al.inline_bytes > 0u) c.var_buf_size[al.v_id] = mod.c_i32((int32_t)al.inline_bytes);
    return;
  }
  if (al.size_tbl_id == UINT32_MAX) return;
  ValueId sz_u64 = emit_buf_load(mod, b, set_base, 2u, mod.c_i32((int32_t)(al.size_tbl_id * 8u)), mod.ty_i64(), 8u);
  ValueId sz_ptr = b.cast(Op::IntToPtr, sz_u64, mod.ty_ptr(mod.ty_i8(), 1u));
  int32_t sz_off = al.is_ind_table ? 8 : (int32_t)(al.buf_slot * 4u);
  ValueId raw    = emit_buf_load(mod, b, sz_ptr, 1u, mod.c_i32(sz_off), mod.ty_i32(), 4u);
  if (doff.valid()) {
    ValueId is_whole = b.icmp(ICmpPred::Ne, b.binop(Op::And, raw, mod.c_i32((int32_t)0x80000000u)), mod.c_i32(0));
    ValueId base_sz  = b.binop(Op::And, raw, mod.c_i32(0x7FFFFFFF));
    ValueId rem      = b.select(b.icmp(ICmpPred::UGt, base_sz, doff), b.binop(Op::Sub, base_sz, doff), mod.c_i32(0));
    raw = b.select(is_whole, rem, base_sz);
  }
  c.var_buf_size[al.v_id] = raw;
}

void bind_desc_arr_tables(Module &mod, Builder &b, LowerCtx &c) {
  TypeId i8p_dev = mod.ty_ptr(mod.ty_i8(), 1u);
  for (auto &kv : c.desc_arr_info) {
    LowerCtx::DescArrInfo &dai = kv.second;
    if (dai.table_ptr.valid()) continue;
    if (dai.is_argbuf && dai.argbuf_set < 8u && c.argbuf_set_ptr[dai.argbuf_set].valid()) {
      ValueId set_base = c.argbuf_set_ptr[dai.argbuf_set];
      if (dai.is_ind_table) {
        dai.table_ptr = emit_buf_load(mod, b, set_base, 2u, mod.c_i32((int32_t)(dai.base_slot * 8u)), i8p_dev, 8u);
        if (dai.ind_size_slot != UINT32_MAX) {
          dai.ind_size_ptr = emit_buf_load(mod, b, set_base, 2u, mod.c_i32((int32_t)(dai.ind_size_slot * 8u)), i8p_dev, 8u);
        }
      } else {
        dai.table_ptr = set_base;
      }
    } else if (dai.base_param != UINT32_MAX && (dai.is_argbuf || dai.is_ptr_table)) {
      dai.table_ptr = b.param(dai.base_param);
    }
  }
}

}  // namespace

ValueId SpvLowerer::load_argbuf_buf_size_lazy(LowerCtx &c, const MVal &ptr) const {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t bv = ptr.base_var;
  if (bv >= id_bound || !vars[bv].valid || vars[bv].desc_set < 0 || vars[bv].desc_set >= 8 ||
      vars[bv].binding < 0 || !c.argbuf_set_ptr[vars[bv].desc_set].valid()) return {};
  uint32_t dset = (uint32_t)vars[bv].desc_set;
  const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(c.opts, dset, (uint32_t)vars[bv].binding, 0u);
  if (!be) return {};
  ValueId ab_ptr = c.argbuf_set_ptr[dset];
  if ((be->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u && be->aux != 0u) {
    ValueId sz_ptr = emit_buf_load(mod, b, ab_ptr, 2u, mod.c_i32((int32_t)((uint32_t)be->aux * 8u)),
                                   mod.ty_ptr(mod.ty_i8(), 1u), 8u);
    ValueId idx = ptr.desc_arr_idx.valid() ? ptr.desc_arr_idx : mod.c_i32(0);
    ValueId off = b.binop(Op::Add, b.binop(Op::Shl, idx, mod.c_i32(2)), mod.c_i32(8));
    ValueId raw = emit_buf_load(mod, b, sz_ptr, 1u, off, mod.ty_i32(), 4u);
    return b.binop(Op::And, raw, mod.c_i32(0x7FFFFFFF));
  }
  const p_vk_kit_spirv_bind_entry_t *sz_be = find_res_bind(c.opts, dset, 0xFFFFFFFFu, 3u);
  if ((be->flags & P_VK_BIND_FLAG_ARGBUF) == 0u || !sz_be) return {};
  ValueId sz_u64 = emit_buf_load(mod, b, ab_ptr, 2u, mod.c_i32((int32_t)(sz_be->msl_idx * 8u)), mod.ty_i64(), 8u);
  ValueId sz_ptr = b.cast(Op::IntToPtr, sz_u64, mod.ty_ptr(mod.ty_i8(), 1u));
  ValueId eidx = ptr.desc_arr_idx.valid()
                     ? (be->msl_idx ? b.binop(Op::Add, ptr.desc_arr_idx, mod.c_i32((int32_t)be->msl_idx))
                                    : ptr.desc_arr_idx)
                     : mod.c_i32((int32_t)be->msl_idx);
  ValueId raw = emit_buf_load(mod, b, sz_ptr, 1u, b.binop(Op::Shl, eidx, mod.c_i32(2)), mod.ty_i32(), 4u);
  ValueId buf_b = b.binop(Op::And, raw, mod.c_i32(0x7FFFFFFF));
  if ((be->flags & P_VK_BIND_FLAG_DYNAMIC) != 0u && c.dyn_off_ptr.valid()) {
    ValueId is_whole = b.icmp(ICmpPred::Ne, b.binop(Op::And, raw, mod.c_i32((int32_t)0x80000000u)), mod.c_i32(0));
    ValueId doff = emit_buf_load(mod, b, c.dyn_off_ptr, 2u, mod.c_i32((int32_t)((uint32_t)be->aux * 4u)), mod.ty_i32(), 4u);
    ValueId rem_d = b.select(b.icmp(ICmpPred::UGt, buf_b, doff), b.binop(Op::Sub, buf_b, doff), mod.c_i32(0));
    buf_b = b.select(is_whole, rem_d, buf_b);
  }
  return buf_b;
}

void mark_inst_var_refs(const uint32_t *words, uint32_t pos, uint32_t op, uint32_t len,
                        uint32_t id_bound, const bs_mem::Vec<SVar> &vars,
                        bs_mem::Vec<uint8_t> &var_used) {
  auto touch = [&](uint32_t wid) {
    if (wid < id_bound && vars[wid].valid) var_used[wid] = 1u;
  };
  switch (op) {
    case OpNop: case OpLine: case OpNoLine: case OpSelectionMerge: case OpLoopMerge:
    case OpLabel: case OpBranch: case OpReturn: case OpKill: case OpUnreachable:
      return;
    case OpCompositeExtract:
      if (len >= 4u) touch(words[pos + 3u]);
      return;
    case OpCompositeInsert:
      if (len >= 5u) { touch(words[pos + 3u]); touch(words[pos + 4u]); }
      return;
    case OpVectorShuffle:
      if (len >= 5u) { touch(words[pos + 3u]); touch(words[pos + 4u]); }
      return;
    case OpSwitch:
      if (len >= 2u) touch(words[pos + 1u]);
      return;
    case OpExtInst:
      for (uint32_t k = 5u; k < len; k++) touch(words[pos + k]);
      return;
    default:
      for (uint32_t k = 1u; k < len; k++) touch(words[pos + k]);
      return;
  }
}

void scan_stage_var_refs(const SpvLowerer &spv, uint32_t fn_pos, uint32_t fn_end,
                         bs_mem::Vec<uint8_t> &var_used, bool &uses_bda, bool &uses_draw_id) {
  var_used.assign(spv.id_bound, 0u);
  uses_bda = spv.has_bda_type();
  uses_draw_id = false;
  bs_mem::Vec<uint8_t> fn_vis(spv.id_bound, 0u);
  bs_mem::Vec<std::pair<uint32_t, uint32_t>> spans;
  spans.push_back({fn_pos, fn_end});
  if (spv.entry_fn_id < spv.id_bound) fn_vis[spv.entry_fn_id] = 1u;

  for (size_t si = 0u; si < spans.size(); si++) {
    SpvCursor cur;
    if (!spv_cursor_init_range(&cur, spv.words, spans[si].first, spans[si].second)) continue;
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      mark_inst_var_refs(spv.words, ins.pos, ins.op, ins.len, spv.id_bound, spv.vars, var_used);
      if (ins.op == OpConvertUToPtr || ins.op == OpConvertPtrToU || ins.op == OpTraceRayKHR ||
          ins.op == OpRayQueryGetIntersectionInstanceCustomIndexKHR ||
          ins.op == OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR) {
        uses_bda = true;
      } else if (ins.op == OpBitcast && ins.len >= 4u) {
        uint32_t rtid = spv.words[ins.pos + 1u];
        if (rtid < spv.id_bound && spv.types[rtid].kind == STypeKind::Ptr &&
            spv.types[rtid].sc == kScPhysicalStorageBuffer) {
          uses_bda = true;
        }
      } else if (ins.op == OpFunctionCall && ins.len >= 4u) {
        uint32_t callee = spv.words[ins.pos + 3u];
        if (callee < spv.id_bound && !fn_vis[callee]) {
          auto hit = spv.helper_funcs.find(callee);
          if (hit != spv.helper_funcs.end() && hit->second.end_pos > hit->second.body_pos) {
            fn_vis[callee] = 1u;
            spans.push_back({hit->second.body_pos, hit->second.end_pos});
          }
        }
      }
    }
  }
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (var_used[vid] && spv.vars[vid].valid && spv.vars[vid].sc == kScInput &&
        spv.vars[vid].builtin == (int32_t)kBiDrawIndex) {
      uses_draw_id = true;
    }
  }
}

bool is_supported_live_image(const SType &t, uint32_t id_bound, const bs_mem::Vec<SType> &types) {
  if (t.elem >= id_bound) return false;
  const SType &et = types[t.elem];
  bool ok_elem = (et.kind == STypeKind::Float) ||
                 (et.kind == STypeKind::Int && et.bits == 32u);
  if (!ok_elem) return false;
  if (t.img_dim == 6u) return (t.img_sampled == 2u && t.img_arrayed == 0u); /* SubpassData */
  if (t.img_sampled != 1u && t.img_sampled != 2u) return false;
  if (t.img_ms != 0u) return (t.img_dim == 1u && t.img_sampled == 1u);
  if (t.img_dim == 0u) return (t.img_arrayed <= 1u);                  /* 1D, 1DArray */
  if (t.img_dim == 5u) return (t.img_arrayed == 0u);                  /* Buffer */
  if (t.img_dim == 1u) return (t.img_arrayed <= 1u);                  /* 2D, 2DArray */
  if (t.img_dim == 2u) return (t.img_arrayed == 0u);                  /* 3D */
  if (t.img_dim == 3u) return (t.img_arrayed <= 1u);                  /* Cube, CubeArray */
  return false;
}

static bool is_dref_img_op(uint32_t op) {
  return op == OpImageSampleDrefImplicitLod || op == OpImageSampleDrefExplicitLod ||
         op == OpImageSampleProjDrefImplicitLod || op == OpImageSampleProjDrefExplicitLod ||
         op == OpImageDrefGather;
}

static bool merge_img_root(bs_mem::Vec<uint32_t> &roots, uint32_t dst, uint32_t src_rv) {
  if (dst == 0u || dst >= roots.size() || src_rv == 0u || roots[dst] == src_rv) return false;
  roots[dst] = (roots[dst] == 0u) ? src_rv : UINT32_MAX;
  return true;
}

static bool propagate_dref_roots_span(const SpvLowerer &spv, uint32_t f_id, uint32_t beg, uint32_t end,
                                      bs_mem::Vec<uint32_t> &roots, bs_mem::Map<uint32_t, uint32_t> &fn_ret) {
  bool chg = false;
  SpvCursor cur;
  if (!spv_cursor_init_range(&cur, spv.words, beg, end)) return false;
  SpvInst ins;
  const uint32_t *w = spv.words;
  auto rv_of = [&](uint32_t id) -> uint32_t { return (id < roots.size()) ? roots[id] : 0u; };
  while (spv_cursor_next(&cur, &ins)) {
    uint32_t p = ins.pos, op = ins.op, len = ins.len;
    if ((op == OpAccessChain || op == OpInBoundsAccessChain || op == OpLoad ||
         op == OpCopyObject || op == OpSampledImage || op == OpImage) && len >= 4u) {
      chg |= merge_img_root(roots, w[p + 2u], rv_of(w[p + 3u]));
      continue;
    }
    if (op == OpStore && len >= 3u) {
      chg |= merge_img_root(roots, w[p + 1u], rv_of(w[p + 2u]));
      continue;
    }
    if (op == OpSelect && len >= 6u) {
      chg |= merge_img_root(roots, w[p + 2u], rv_of(w[p + 4u]));
      chg |= merge_img_root(roots, w[p + 2u], rv_of(w[p + 5u]));
      continue;
    }
    if (op == OpPhi && len >= 5u) {
      for (uint32_t k = 3u; k + 1u < len; k += 2u) chg |= merge_img_root(roots, w[p + 2u], rv_of(w[p + k]));
      continue;
    }
    if (op == OpFunctionCall && len >= 4u) {
      uint32_t callee = w[p + 3u];
      auto hit = spv.helper_funcs.find(callee);
      if (hit != spv.helper_funcs.end()) {
        for (size_t k = 0u; k < hit->second.param_ids.size() && (4u + k) < len; k++) {
          chg |= merge_img_root(roots, hit->second.param_ids[k], rv_of(w[p + 4u + (uint32_t)k]));
        }
      }
      auto rit = fn_ret.find(callee);
      if (rit != fn_ret.end()) chg |= merge_img_root(roots, w[p + 2u], rit->second);
      continue;
    }
    if (op == OpReturnValue && len >= 2u && f_id != 0u) {
      uint32_t rv = rv_of(w[p + 1u]);
      if (rv != 0u && fn_ret[f_id] != rv) {
        fn_ret[f_id] = (fn_ret[f_id] == 0u) ? rv : UINT32_MAX;
        chg = true;
      }
    }
  }
  return chg;
}

void scan_dref_img_vars(const SpvLowerer &spv, uint32_t fn_pos, uint32_t fn_end,
                        bs_mem::Vec<uint8_t> &out_uses_dref) {
  out_uses_dref.assign(spv.id_bound, 0u);
  bs_mem::Vec<uint8_t> fn_vis(spv.id_bound, 0u);
  struct FnSpan { uint32_t f_id, beg, end; };
  bs_mem::Vec<FnSpan> spans;
  spans.push_back({spv.entry_fn_id, fn_pos, fn_end});
  if (spv.entry_fn_id < spv.id_bound) fn_vis[spv.entry_fn_id] = 1u;
  bool any_dref = false;
  for (size_t si = 0u; si < spans.size(); si++) {
    SpvCursor cur;
    if (!spv_cursor_init_range(&cur, spv.words, spans[si].beg, spans[si].end)) continue;
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      if (is_dref_img_op(ins.op)) any_dref = true;
      else if (ins.op == OpFunctionCall && ins.len >= 4u) {
        uint32_t callee = spv.words[ins.pos + 3u];
        if (callee < spv.id_bound && !fn_vis[callee]) {
          auto hit = spv.helper_funcs.find(callee);
          if (hit != spv.helper_funcs.end() && hit->second.end_pos > hit->second.body_pos) {
            fn_vis[callee] = 1u;
            spans.push_back({callee, hit->second.body_pos, hit->second.end_pos});
          }
        }
      }
    }
  }
  if (!any_dref) return;
  bs_mem::Vec<uint32_t> roots(spv.id_bound, 0u);
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (spv.vars[vid].valid && spv.vars[vid].sc == kScUniformConstant) roots[vid] = vid;
  }
  bs_mem::Map<uint32_t, uint32_t> fn_ret;
  for (uint32_t pass = 0u; pass < 4u; pass++) {
    bool chg = false;
    for (const FnSpan &sp : spans) chg |= propagate_dref_roots_span(spv, sp.f_id, sp.beg, sp.end, roots, fn_ret);
    if (!chg) break;
  }
  bool mark_all = false;
  for (const FnSpan &sp : spans) {
    SpvCursor cur;
    if (!spv_cursor_init_range(&cur, spv.words, sp.beg, sp.end)) continue;
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      if (!is_dref_img_op(ins.op) || ins.len < 4u) continue;
      uint32_t sid = spv.words[ins.pos + 3u];
      uint32_t rv = (sid < roots.size()) ? roots[sid] : 0u;
      if (rv > 0u && rv < spv.id_bound) out_uses_dref[rv] = 1u;
      else mark_all = true;
    }
  }
  if (mark_all) {
    for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
      if (spv.vars[vid].valid && spv.vars[vid].sc == kScUniformConstant) out_uses_dref[vid] = 1u;
    }
  }
}

bool is_metal_depth_image(const SType &it, const SType &et, bool uses_dref) {
  return uses_dref && it.img_depth == 1u && et.kind == STypeKind::Float &&
         it.img_sampled == 1u && it.img_ms == 0u &&
         (it.img_dim == 0u || it.img_dim == 1u || it.img_dim == 3u);
}

bool spv_var_uses_dref(const SpvLowerer &spv, uint32_t vid) {
  return vid < spv.var_uses_dref.size() && spv.var_uses_dref[vid] != 0u;
}

TypeId describe_tex_param(Module &mod, const SType &it, const SType &et, ParamMeta &pm,
                          bool multiview_subpass, bool uses_dref) {
  const char *elem_s = (et.kind == STypeKind::Int) ? (et.is_signed ? "int" : "uint") : "float";
  const bool is_subpass = (it.img_dim == 6u);
  const bool is_arr = (it.img_arrayed != 0u) || (is_subpass && multiview_subpass);
  const bool is_rw = (it.img_sampled == 2u && !is_subpass);
  const bool is_ms = (it.img_ms != 0u);
  const bool is_buf = (it.img_dim == 5u);
  const bool is_depth = is_metal_depth_image(it, et, uses_dref);
  pm.tex_access = is_rw ? 3u : (is_ms || is_buf || is_subpass) ? 1u : 0u;
  const char *acc_s = is_rw ? ", read_write" : (is_ms || is_buf || is_subpass) ? ", read" : ", sample";

  if (is_buf) {
    pm.kind = ParamKind::TextureBuffer;
    pm.type_name = bs_mem::Str("texture_buffer<") + elem_s + acc_s + ">";
    return mod.ty_texbuf_1d_ptr();
  }
  if (it.img_dim == 2u) {
    pm.kind = ParamKind::Texture3D;
    pm.type_name = bs_mem::Str("texture3d<") + elem_s + acc_s + ">";
    return mod.ty_tex3d_ptr();
  }
  if (it.img_dim == 3u) {
    if (is_arr) {
      pm.kind = ParamKind::TextureCubeArray;
      if (is_depth) { pm.type_name = "depthcube_array<float, sample>"; return mod.ty_depthcube_array_ptr(); }
      pm.type_name = bs_mem::Str("texturecube_array<") + elem_s + acc_s + ">";
      return mod.ty_texcube_array_ptr();
    }
    pm.kind = ParamKind::TextureCube;
    if (is_depth) { pm.type_name = "depthcube<float, sample>"; return mod.ty_depthcube_ptr(); }
    pm.type_name = bs_mem::Str("texturecube<") + elem_s + acc_s + ">";
    return mod.ty_texcube_ptr();
  }
  if (is_ms) {
    if (is_arr) {
      pm.kind = ParamKind::Texture2DMSArray;
      pm.type_name = bs_mem::Str("texture2d_ms_array<") + elem_s + ", read>";
      return mod.ty_tex2d_ms_array_ptr();
    }
    pm.kind = ParamKind::Texture2DMS;
    pm.type_name = bs_mem::Str("texture2d_ms<") + elem_s + ", read>";
    return mod.ty_tex2d_ms_ptr();
  }
  if (is_arr) {
    pm.kind = ParamKind::Texture2DArray;
    if (is_depth) { pm.type_name = "depth2d_array<float, sample>"; return mod.ty_depth2d_array_ptr(); }
    pm.type_name = bs_mem::Str("texture2d_array<") + elem_s + acc_s + ">";
    return mod.ty_tex2d_array_ptr();
  }
  pm.kind = ParamKind::Texture2D;
  if (is_depth) { pm.type_name = "depth2d<float, sample>"; return mod.ty_depth2d_ptr(); }
  pm.type_name = bs_mem::Str("texture2d<") + elem_s + acc_s + ">";
  return mod.ty_tex2d_ptr();
}

uint32_t ResourcePlanner::ensure_argbuf_set(Module &mod, uint32_t set,
                                            bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (set >= 8u) return UINT32_MAX;
  if (rt_env_param != UINT32_MAX) {
    rt_argbuf_mask |= (uint8_t)(1u << set);
    return 0x80000000u | set;
  }
  if (argbuf_param[set] == UINT32_MAX) {
    argbuf_param[set] = (uint32_t)ptypes.size();
    ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
    ParamMeta pm;
    pm.kind = ParamKind::Buffer;
    pm.location = 4u + set;
    pm.addrspace = 2u;
    pm.elem_size = 8u;
    pm.elem_align = 8u;
    pm.type_name = "uchar";
    pm.arg_name = "spvDescriptorSet" + bs_mem::to_str(set);
    pmetas.push_back(pm);
  }
  return argbuf_param[set];
}

uint32_t ResourcePlanner::ensure_dyn_off(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (rt_env_param != UINT32_MAX) { rt_uses_dyn_off = true; return 0x800000FFu; }
  if (dyn_off_param == UINT32_MAX) {
    dyn_off_param = (uint32_t)ptypes.size();
    ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
    ParamMeta pm;
    pm.kind = ParamKind::Buffer;
    pm.location = 26u;
    pm.addrspace = 2u;
    pm.elem_size = 4u;
    pm.elem_align = 4u;
    pm.type_name = "uint";
    pm.arg_name = "spvDynamicOffsets";
    pmetas.push_back(pm);
  }
  return dyn_off_param;
}

uint32_t ResourcePlanner::ensure_ovf(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (ovf_param == UINT32_MAX) {
    ovf_param = (uint32_t)ptypes.size();
    ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
    ParamMeta opm;
    opm.kind = ParamKind::Buffer;
    opm.location = 28u;
    opm.addrspace = 2u;
    opm.elem_size = 8u;
    opm.elem_align = 8u;
    opm.type_name = "ulong";
    opm.arg_name = "_mtlf_ovf";
    pmetas.push_back(opm);
  }
  return ovf_param;
}

void ResourcePlanner::ensure_bindless_map(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (rt_env_param != UINT32_MAX) { rt_uses_bindless = true; return; }
  if (bmap_param != UINT32_MAX) return;
  bmap_param = (uint32_t)ptypes.size();
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 1u));
  ParamMeta pm0;
  pm0.kind = ParamKind::Buffer;
  pm0.location = 24u;
  pm0.addrspace = 1u;
  pm0.elem_size = 4u;
  pm0.elem_align = 4u;
  pm0.type_name = "uint";
  pm0.arg_name = "_mtlf_bmap";
  pmetas.push_back(pm0);
}

void ResourcePlanner::ensure_bindless_tex(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (rt_env_param != UINT32_MAX) { rt_uses_bindless = true; return; }
  if (btex_param != UINT32_MAX) return;
  btex_param = (uint32_t)ptypes.size();
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 1u));
  ParamMeta pm1;
  pm1.kind = ParamKind::Buffer;
  pm1.location = 25u;
  pm1.addrspace = 1u;
  pm1.elem_size = 8u;
  pm1.elem_align = 8u;
  pm1.type_name = "uchar";
  pm1.arg_name = "_mtlf_btex";
  pmetas.push_back(pm1);
}

void ResourcePlanner::ensure_bda(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (rt_env_param != UINT32_MAX) { rt_uses_bda = true; return; }
  if (bda_param != UINT32_MAX) return;
  bda_param = (uint32_t)ptypes.size();
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 1u)); /* Always addrspace(1) device matching OpConvertUToPtr! */
  ParamMeta pm;
  pm.kind = ParamKind::Buffer;
  pm.location = 27u;
  pm.addrspace = 1u;
  pm.elem_size = 8u;
  pm.elem_align = 8u;
  pm.type_name = "ulong";
  pm.arg_name = "_mtlf_bda_tbl";
  pmetas.push_back(pm);
}

void ResourcePlanner::ensure_draw_id(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (draw_id_param != UINT32_MAX) return;
  draw_id_param = (uint32_t)ptypes.size();
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
  ParamMeta pm;
  pm.kind = ParamKind::Buffer;
  pm.location = 19u;
  pm.addrspace = 2u;
  pm.elem_size = 4u;
  pm.elem_align = 4u;
  pm.type_name = "uint";
  pm.arg_name = "spvDrawIndex";
  pmetas.push_back(pm);
}

void ResourcePlanner::ensure_view_idx(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (view_idx_param != UINT32_MAX) return;
  view_idx_param = (uint32_t)ptypes.size();
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
  ParamMeta pm;
  pm.kind = ParamKind::Buffer;
  pm.location = P_VK_BIND_VIEW_IDX_BUF_IDX;
  pm.addrspace = 2u;
  pm.elem_size = 4u;
  pm.elem_align = 4u;
  pm.type_name = "uint";
  pm.arg_name = "spvViewIndex";
  pmetas.push_back(pm);
}

void ResourcePlanner::ensure_dispatch_base(Module &mod, bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  if (dispatch_base_param != UINT32_MAX) return;
  dispatch_base_param = (uint32_t)ptypes.size();
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
  ParamMeta pm;
  pm.kind = ParamKind::Buffer;
  pm.location = P_VK_BIND_DISPATCH_BASE_BUF_IDX;
  pm.addrspace = 2u;
  pm.elem_size = 16u;
  pm.elem_align = 4u;
  pm.type_name = "uint4";
  pm.arg_name = "spvDispatchBase";
  pmetas.push_back(pm);
}

void ResourcePlanner::plan_aux_params(Module &mod, const LowerOpts &opts, const StageResourceIn &in,
                                      StageResourcePlan &out, bs_mem::Vec<TypeId> &ptypes,
                                      bs_mem::Vec<ParamMeta> &pmetas) {
  if (in.rt_env_param != UINT32_MAX) rt_env_param = in.rt_env_param;
  if (in.plan_draw_id && in.uses_draw_id) {
    ensure_draw_id(mod, ptypes, pmetas);
    used_direct_bufs |= (1u << 19);
  }
  if (in.uses_view_idx) {
    ensure_view_idx(mod, ptypes, pmetas);
    used_direct_bufs |= (1u << P_VK_BIND_VIEW_IDX_BUF_IDX);
  }
  if (in.uses_dispatch_base) {
    ensure_dispatch_base(mod, ptypes, pmetas);
    used_direct_bufs |= (1u << P_VK_BIND_DISPATCH_BASE_BUF_IDX);
  }
  if (in.uses_bda) {
    ensure_bda(mod, ptypes, pmetas);
    out.used_bda = true;
  }
  if (!in.bindless_vars.empty()) {
    ensure_bindless_tex(mod, ptypes, pmetas);
    out.used_bindless = true;
  }
  if (in.plan_pull_vtx && opts.stage == 0u && opts.pull_vtx && opts.pull_vtx->attr_count > 0u) {
    plan_pull_vtx_params(mod, opts, ptypes, pmetas);
  }
}

uint32_t ResourcePlanner::ensure_buf_slot(Module &mod, uint32_t msl_slot, uint32_t as, bool writable,
                                          uint32_t elem_size, uint32_t elem_align,
                                          const char *type_name, const bs_mem::Str &arg_name,
                                          bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  TypeId i8p_dev = mod.ty_ptr(mod.ty_i8(), 1u);
  TypeId i8p_con = mod.ty_ptr(mod.ty_i8(), 2u);
  for (ResSlot &s : slots) {
    if (s.kind == 0u && s.msl_slot == msl_slot) {
      if (as == 1u && s.addrspace != 1u) {
        s.addrspace = 1u;
        s.ptr_ty = i8p_dev;
        s.pm.addrspace = 1u;
        ptypes[s.param_idx] = i8p_dev;
        pmetas[s.param_idx].addrspace = 1u;
      }
      if (writable && !s.writable) {
        s.writable = true;
        s.pm.writable = true;
        pmetas[s.param_idx].writable = true;
      }
      return s.param_idx;
    }
  }
  ResSlot s;
  s.kind = 0u;
  s.msl_slot = msl_slot;
  s.addrspace = as;
  s.writable = writable;
  s.param_idx = (uint32_t)ptypes.size();
  s.ptr_ty = (as == 1u) ? i8p_dev : i8p_con;
  s.pm.kind = ParamKind::Buffer;
  s.pm.location = msl_slot;
  s.pm.addrspace = as;
  s.pm.writable = writable;
  s.pm.elem_size = elem_size;
  s.pm.elem_align = elem_align;
  s.pm.type_name = type_name;
  s.pm.arg_name = arg_name;
  ptypes.push_back(s.ptr_ty);
  pmetas.push_back(s.pm);
  slots.push_back(std::move(s));
  return slots.back().param_idx;
}

uint32_t ResourcePlanner::ensure_tex_slot(Module &mod, uint32_t msl_slot, const SType &it, const SType &et,
                                          const bs_mem::Str &arg_name,
                                          bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas,
                                          bool multiview_subpass, bool uses_dref) {
  ParamMeta req_pm;
  TypeId req_ty = describe_tex_param(mod, it, et, req_pm, multiview_subpass, uses_dref);
  for (const ResSlot &s : slots) {
    if (s.kind == 1u && s.msl_slot == msl_slot) {
      if (s.ptr_ty == req_ty && s.pm.kind == req_pm.kind &&
          s.pm.tex_access == req_pm.tex_access && s.pm.type_name == req_pm.type_name) {
        return s.param_idx;
      }
      return UINT32_MAX;
    }
  }
  ResSlot s;
  s.kind = 1u;
  s.msl_slot = msl_slot;
  s.param_idx = (uint32_t)ptypes.size();
  s.ptr_ty = req_ty;
  s.pm = std::move(req_pm);
  s.pm.location = msl_slot;
  s.pm.arg_name = arg_name;
  ptypes.push_back(s.ptr_ty);
  pmetas.push_back(s.pm);
  slots.push_back(std::move(s));
  return slots.back().param_idx;
}

uint32_t ResourcePlanner::ensure_smp_slot(Module &mod, uint32_t msl_slot, const bs_mem::Str &arg_name,
                                          bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  for (const ResSlot &s : slots) {
    if (s.kind == 2u && s.msl_slot == msl_slot) return s.param_idx;
  }
  ResSlot s;
  s.kind = 2u;
  s.msl_slot = msl_slot;
  s.param_idx = (uint32_t)ptypes.size();
  s.ptr_ty = mod.ty_sampler_ptr();
  s.pm.kind = ParamKind::Sampler;
  s.pm.location = msl_slot;
  s.pm.type_name = "sampler";
  s.pm.arg_name = arg_name;
  ptypes.push_back(s.ptr_ty);
  pmetas.push_back(s.pm);
  slots.push_back(std::move(s));
  return slots.back().param_idx;
}

uint32_t ResourcePlanner::ensure_tlas_slot(Module &mod, uint32_t msl_slot, const bs_mem::Str &arg_name,
                                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  for (const ResSlot &s : slots) {
    if (s.kind == 3u && s.msl_slot == msl_slot) return s.param_idx;
  }
  ResSlot s;
  s.kind = 3u;
  s.msl_slot = msl_slot;
  s.param_idx = (uint32_t)ptypes.size();
  s.ptr_ty = mod.ty_tlas_ptr();
  s.pm.kind = ParamKind::AccelStruct;
  s.pm.location = msl_slot;
  s.pm.type_name = "acceleration_structure<instancing>";
  s.pm.arg_name = arg_name;
  ptypes.push_back(s.ptr_ty);
  pmetas.push_back(s.pm);
  slots.push_back(std::move(s));
  return slots.back().param_idx;
}

static constexpr uint32_t kDirectBufMax = 31u;
static constexpr uint32_t kOvfBufBase   = 32u;
static constexpr uint32_t kOvfBufEnd    = 160u;

static bool fail_stage_res(SpvLowerer &spv, const StageResourceIn &in,
                           const char *reason, uint32_t code, uint32_t line_no) {
  if (!in.strict_errors) return true;
  spv.fail_reason = reason;
  spv.fail_code = code;
  spv.fail_line = line_no;
  return false;
}

uint32_t ResourcePlanner::alloc_direct_slot(const LowerOpts &opts, const StageResourceIn &in, uint32_t want) {
  if (opts.bind_map_count > 0u || in.dedup_slots) {
    if (want < kDirectBufMax) used_direct_bufs |= (1u << want);
    return want;
  }
  if (want < kDirectBufMax && (used_direct_bufs & (1u << want)) == 0u) {
    used_direct_bufs |= (1u << want);
    return want;
  }
  if (want >= kOvfBufBase) return want;
  for (uint32_t s = 4u; s < 23u; s++) {
    if ((used_direct_bufs & (1u << s)) == 0u) {
      used_direct_bufs |= (1u << s);
      return s;
    }
  }
  return kOvfBufBase;
}

bool ResourcePlanner::plan_tlas_vars(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                     const StageResourceIn &in, StageResourcePlan &out,
                                     bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  for (uint32_t v_id : in.tlas_vars) {
    uint32_t set = (spv.vars[v_id].desc_set >= 0) ? (uint32_t)spv.vars[v_id].desc_set : 0u;
    uint32_t bnd = (spv.vars[v_id].binding >= 0) ? (uint32_t)spv.vars[v_id].binding : 0u;
    const SType &vt = spv.types[spv.vars[v_id].val_type_id];
    bool is_arr = (vt.kind == STypeKind::Array || vt.kind == STypeKind::RuntimeArray);
    if (is_arr) {
      LowerCtx::DescArrInfo dai;
      dai.is_tlas = true;
      dai.addrspace = 1u;
      if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
        const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(opts, set, bnd, 0u);
        uint32_t abp = be ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
        if (!be || abp == UINT32_MAX) {
          if (!fail_stage_res(spv, in, "argbuf_tlas_arr_miss", (set << 16) | bnd, __LINE__)) return false;
          continue;
        }
        dai.is_argbuf = true;
        dai.is_ind_table = (be->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u;
        dai.argbuf_set = (uint8_t)set;
        dai.base_param = abp;
        dai.base_slot = (uint32_t)be->msl_idx;
        out.desc_arr_info[v_id] = std::move(dai);
        continue;
      }
      uint32_t cnt = (vt.kind == STypeKind::Array && vt.count > 0u) ? vt.count : 0u;
      uint32_t base_b = resolve_res_slot(opts, set, bnd, 0u, p_vk_kit_spirv_buf_idx(set, bnd));
      if (cnt > 0u && cnt <= 8u && base_b + cnt <= kDirectBufMax) {
        for (uint32_t k = 0u; k < cnt; k++) {
          uint32_t slot = alloc_direct_slot(opts, in, base_b + k);
          if (slot >= kDirectBufMax) { if (!fail_stage_res(spv, in, "tlas_arr_slot", slot, __LINE__)) return false; break; }
          dai.direct_params.push_back(ensure_tlas_slot(mod, slot, res_slot_name("tlas", set, bnd, k), ptypes, pmetas));
        }
        out.desc_arr_info[v_id] = std::move(dai);
        continue;
      }
      uint32_t tbl_b = alloc_direct_slot(opts, in, base_b);
      if (tbl_b >= kOvfBufBase && tbl_b < kOvfBufEnd) {
        ensure_ovf(mod, ptypes, pmetas);
        dai.is_ptr_table = true;
        out.ovf_loads.push_back({v_id, tbl_b - kOvfBufBase, OvfLoadKind::DescArrTable});
        out.desc_arr_info[v_id] = std::move(dai);
        continue;
      }
      if (tbl_b >= kDirectBufMax) { if (!fail_stage_res(spv, in, "tlas_tbl_slot", tbl_b, __LINE__)) return false; continue; }
      dai.is_ptr_table = true;
      dai.base_param = ensure_buf_slot(mod, tbl_b, 2u, false, 8u, 8u, "ulong", res_slot_name("tlas_arr", set, bnd), ptypes, pmetas);
      out.desc_arr_info[v_id] = std::move(dai);
      continue;
    }
    if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
      const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(opts, set, bnd, 0u);
      uint32_t abp = be ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
      if (!be || abp == UINT32_MAX) {
        if (!fail_stage_res(spv, in, "argbuf_tlas_miss", (set << 16) | bnd, __LINE__)) return false;
        continue;
      }
      out.argbuf_loads.push_back({v_id, set, (uint32_t)be->msl_idx * 8u, mod.ty_tlas_ptr(), false, false, UINT32_MAX,
                                  UINT32_MAX, 0u, 0u, (be->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u});
      continue;
    }
    uint32_t msl_b = alloc_direct_slot(opts, in, resolve_res_slot(opts, set, bnd, 0u, p_vk_kit_spirv_buf_idx(set, bnd)));
    if (msl_b >= kOvfBufBase && msl_b < kOvfBufEnd) {
      ensure_ovf(mod, ptypes, pmetas);
      out.ovf_loads.push_back({v_id, msl_b - kOvfBufBase, OvfLoadKind::Tlas});
      continue;
    }
    if (msl_b >= kDirectBufMax) { if (!fail_stage_res(spv, in, "tlas_slot", msl_b, __LINE__)) return false; continue; }
    out.var_to_param[v_id] = ensure_tlas_slot(mod, msl_b, res_slot_name("tlas", set, bnd), ptypes, pmetas);
  }
  return true;
}

void ResourcePlanner::plan_pull_vtx_params(Module &mod, const LowerOpts &opts,
                                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  TypeId i8p_dev   = mod.ty_ptr(mod.ty_i8(), 1u);
  TypeId i8p_const = mod.ty_ptr(mod.ty_i8(), 2u);
  bool need_vstrides = false;
  for (uint32_t k = 0u; k < opts.pull_vtx->attr_count && k < P_VK_BIND_MAX_PULL_ATTRS; k++) {
    uint32_t bi = opts.pull_vtx->attrs[k].binding;
    if (bi >= P_VK_BIND_MAX_PULL_BINDS) continue;
    if (vb_param[bi] == UINT32_MAX) {
      uint32_t msl_b = p_vk_kit_spirv_vtx_buf_idx(bi);
      vb_param[bi] = (uint32_t)ptypes.size();
      ptypes.push_back(i8p_dev);
      ParamMeta pm;
      pm.kind = ParamKind::Buffer; pm.location = msl_b; pm.addrspace = 1u;
      pm.elem_size = 1u; pm.elem_align = 1u;
      pm.type_name = "uchar"; pm.arg_name = "vb" + bs_mem::to_str(bi);
      pmetas.push_back(pm);
      if (msl_b < 31u) used_direct_bufs |= (1u << msl_b);
    }
    if ((opts.pull_vtx->dyn_stride_mask & (1u << bi)) != 0u ||
        (opts.robust_flags & BS_SMELTER_ROBUST_VTX) != 0u) need_vstrides = true;
  }
  if (need_vstrides && vstrides_param == UINT32_MAX) {
    vstrides_param = (uint32_t)ptypes.size();
    ptypes.push_back(i8p_const);
    ParamMeta pm;
    pm.kind = ParamKind::Buffer; pm.location = 28u; pm.addrspace = 2u;
    pm.elem_size = 4u; pm.elem_align = 4u;
    pm.type_name = "uint"; pm.arg_name = "_mtlf_vstrides";
    pmetas.push_back(pm);
  }
}

bool ResourcePlanner::plan_buf_desc_arr(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                        const StageResourceIn &in, StageResourcePlan &out,
                                        uint32_t v_id, uint32_t set, uint32_t bnd, bool is_ssbo,
                                        bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  auto fail = [&](const char *reason, uint32_t code, uint32_t line_no) -> bool {
    return fail_stage_res(spv, in, reason, code, line_no);
  };
  LowerCtx::DescArrInfo dai;
  dai.is_tlas = false;
  dai.addrspace = is_ssbo ? 1u : 2u;
  if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
    const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(opts, set, bnd, 0u);
    uint32_t abp = be ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
    if (!be || abp == UINT32_MAX) return fail("argbuf_buf_arr_miss", (set << 16) | bnd, __LINE__);
    dai.is_argbuf = true;
    dai.is_ind_table = (be->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u;
    dai.argbuf_set = (uint8_t)set; dai.base_param = abp;
    dai.base_slot = (uint32_t)be->msl_idx;
    if (dai.is_ind_table) {
      dai.ind_size_slot = find_ind_robust_size_slot(opts, be, is_ssbo);
    } else {
      dai.size_tbl_id = find_robust_size_tbl_id(opts, set, is_ssbo);
    }
    if (!dai.is_ind_table && (be->flags & P_VK_BIND_FLAG_DYNAMIC) != 0u) {
      dai.dyn_idx = (uint32_t)be->aux;
      ensure_dyn_off(mod, ptypes, pmetas);
    }
    out.desc_arr_info[v_id] = std::move(dai);
    return true;
  }
  uint32_t msl_b = resolve_res_slot(opts, set, bnd, 0u, p_vk_kit_spirv_buf_idx(set, bnd));
  if (in.skip_reserved_slots && msl_b < 31u && (in.reserved_buf_mask & (1u << msl_b)) != 0u) return true;
  msl_b = alloc_direct_slot(opts, in, msl_b);
  dai.is_ptr_table = true;
  if (msl_b >= kOvfBufBase && msl_b < kOvfBufEnd) {
    ensure_ovf(mod, ptypes, pmetas);
    spv.vars[v_id].is_ovf_buf = true;
    out.ovf_loads.push_back({v_id, msl_b - kOvfBufBase, OvfLoadKind::DescArrTable});
    out.desc_arr_info[v_id] = std::move(dai);
    return true;
  }
  if (msl_b >= kDirectBufMax) return fail("ovf_buf_arr", msl_b, __LINE__);
  dai.base_param = ensure_buf_slot(
      mod, msl_b, 2u, false, 8u, 8u, "ulong",
      res_slot_name("buf_arr", set, bnd), ptypes, pmetas);
  out.desc_arr_info[v_id] = std::move(dai);
  return true;
}

void ResourcePlanner::plan_bindless_vars(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                         const StageResourceIn &in, StageResourcePlan &out,
                                         bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  TypeId i8p_dev = mod.ty_ptr(mod.ty_i8(), 1u);
  for (uint32_t v_id : in.bindless_vars) {
    const SType &vt = spv.types[spv.vars[v_id].val_type_id];
    const SType &et = spv.types[vt.elem];
    uint32_t set = (spv.vars[v_id].desc_set >= 0) ? (uint32_t)spv.vars[v_id].desc_set : 0u;
    uint32_t bnd = (spv.vars[v_id].binding >= 0) ? (uint32_t)spv.vars[v_id].binding : 0u;
    bool ab_map = false;
    if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
      const p_vk_kit_spirv_bind_entry_t *tbe = find_res_bind(opts, set, bnd, 1u);
      if (tbe && (tbe->flags & P_VK_BIND_FLAG_ARGBUF) != 0u &&
          ensure_argbuf_set(mod, set, ptypes, pmetas) != UINT32_MAX) {
        out.argbuf_loads.push_back({v_id, set, (uint32_t)tbe->msl_idx * 8u, i8p_dev, false, false, UINT32_MAX});
        ab_map = true;
      }
    }
    if (!ab_map) ensure_bindless_map(mod, ptypes, pmetas);
    if (et.kind != STypeKind::SampledImage) continue;
    if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
      const p_vk_kit_spirv_bind_entry_t *sbe = find_res_bind(opts, set, bnd, 2u);
      if (sbe && ensure_argbuf_set(mod, set, ptypes, pmetas) != UINT32_MAX) {
        out.argbuf_loads.push_back({v_id, set, (uint32_t)sbe->msl_idx * 8u, mod.ty_sampler_ptr(), true, false, UINT32_MAX});
        continue;
      }
    }
    uint32_t msl_s = resolve_res_slot(opts, set, bnd, 2u, p_vk_kit_spirv_smp_idx(set, bnd));
    out.tex_to_smp_param[v_id] = ensure_smp_slot(mod, msl_s, "bsmp_" + bs_mem::to_str(set) + "_" + bs_mem::to_str(bnd), ptypes, pmetas);
  }
}

bool ResourcePlanner::plan_tex_var(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                   const StageResourceIn &in, StageResourcePlan &out, uint32_t v_id,
                                   bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  auto fail = [&](const char *reason, uint32_t code, uint32_t line_no) -> bool {
    return fail_stage_res(spv, in, reason, code, line_no);
  };
  const SType &vt = spv.types[spv.vars[v_id].val_type_id];
  const bool is_arr = (vt.kind == STypeKind::Array || vt.kind == STypeKind::RuntimeArray);
  const SType &elem_t = is_arr ? spv.types[vt.elem] : vt;
  const SType &it = (elem_t.kind == STypeKind::SampledImage) ? spv.types[elem_t.elem] : elem_t;
  const SType &et = spv.types[it.elem];
  uint32_t set = (spv.vars[v_id].desc_set >= 0) ? (uint32_t)spv.vars[v_id].desc_set : 0u;
  uint32_t bnd = (spv.vars[v_id].binding >= 0) ? (uint32_t)spv.vars[v_id].binding : 0u;
  ParamMeta tmp_pm;
  TypeId tptr_ty = describe_tex_param(mod, it, et, tmp_pm, opts.multiview, spv_var_uses_dref(spv, v_id));
  bool needs_smp = (elem_t.kind == STypeKind::SampledImage && it.img_ms == 0u && it.img_dim != 5u);
  if (is_arr) {
    LowerCtx::DescArrInfo dai;
    dai.is_tex = true; dai.is_sampled_img = needs_smp; dai.tex_ptr_ty = tptr_ty; dai.img_dim = it.img_dim;
    dai.img_arrayed = (it.img_arrayed != 0u) || (it.img_dim == 6u && opts.multiview);
    dai.img_is_depth = is_metal_depth_image(it, et, spv_var_uses_dref(spv, v_id));
    dai.img_is_storage = (elem_t.kind == STypeKind::Image && it.img_sampled == 2u); dai.img_is_ms = (it.img_ms != 0u);
    if (et.kind == STypeKind::Int) dai.img_elem_kind = et.is_signed ? 2u : 1u;
    if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
      const p_vk_kit_spirv_bind_entry_t *tbe = find_res_bind(opts, set, bnd, 1u);
      uint32_t abp = tbe ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
      if (!tbe || abp == UINT32_MAX) return fail("argbuf_tex_arr_miss", (set << 16) | bnd, __LINE__);
      dai.is_argbuf = true; dai.is_ind_table = (tbe->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u;
      dai.argbuf_set = (uint8_t)set; dai.base_param = abp; dai.base_slot = (uint32_t)tbe->msl_idx;
      if (it.img_dim == 5u && dai.is_ind_table)  dai.ind_size_slot = tbe->aux ? (uint32_t)tbe->aux : UINT32_MAX;
      if (it.img_dim == 5u && !dai.is_ind_table) dai.size_tbl_id   = find_set_size_tbl_id(opts, set);
      if (needs_smp) {
        const p_vk_kit_spirv_bind_entry_t *sbe = find_res_bind(opts, set, bnd, 2u);
        if (!sbe) return fail("argbuf_smp_arr_miss", (set << 16) | bnd, __LINE__);
        dai.smp_base_slot = (uint32_t)sbe->msl_idx;
      }
      out.desc_arr_info[v_id] = std::move(dai);
      return true;
    }
    uint32_t cnt = vt.count;
    uint32_t base_t = resolve_res_slot(opts, set, bnd, 1u, p_vk_kit_spirv_tex_idx(set, bnd));
    uint32_t base_s = needs_smp ? resolve_res_slot(opts, set, bnd, 2u, p_vk_kit_spirv_smp_idx(set, bnd)) : 0u;
    if (cnt == 0u || cnt > 32u || base_t + cnt > 128u || (needs_smp && base_s + cnt > 16u)) return fail("tex_arr_direct_oob", cnt, __LINE__);
    for (uint32_t k = 0u; k < cnt; k++) {
      uint32_t tp = ensure_tex_slot(mod, base_t + k, it, et, res_slot_name("tex", set, bnd, k), ptypes, pmetas, opts.multiview, spv_var_uses_dref(spv, v_id));
      if (tp == UINT32_MAX) { dai.direct_params.clear(); return fail("tex_slot_conflict", base_t + k, __LINE__); }
      dai.direct_params.push_back(tp);
      if (needs_smp) dai.smp_direct_params.push_back(ensure_smp_slot(mod, base_s + k, res_slot_name("smp", set, bnd, k), ptypes, pmetas));
    }
    if (!dai.direct_params.empty()) out.desc_arr_info[v_id] = std::move(dai);
    return true;
  }
  if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
    const p_vk_kit_spirv_bind_entry_t *tbe = find_res_bind(opts, set, bnd, 1u);
    uint32_t abp = tbe ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
    if (!tbe || abp == UINT32_MAX) return fail("argbuf_tex_miss", (set << 16) | bnd, __LINE__);
    bool ind = (tbe->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u;
    uint32_t sz_id = (it.img_dim == 5u) ? (ind ? (tbe->aux ? (uint32_t)tbe->aux : UINT32_MAX) : find_set_size_tbl_id(opts, set)) : UINT32_MAX;
    out.argbuf_loads.push_back({v_id, set, (uint32_t)tbe->msl_idx * 8u, tptr_ty, false, false, UINT32_MAX, sz_id, (uint32_t)tbe->msl_idx, 0u, ind});
    if (needs_smp) {
      const p_vk_kit_spirv_bind_entry_t *sbe = find_res_bind(opts, set, bnd, 2u);
      if (!sbe) return fail("argbuf_smp_miss", (set << 16) | bnd, __LINE__);
      out.argbuf_loads.push_back({v_id, set, (uint32_t)sbe->msl_idx * 8u, mod.ty_sampler_ptr(), true, false, UINT32_MAX,
                                  UINT32_MAX, 0u, 0u, (sbe->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u});
    }
    return true;
  }
  uint32_t msl_t = resolve_res_slot(opts, set, bnd, 1u, p_vk_kit_spirv_tex_idx(set, bnd));
  uint32_t tp = ensure_tex_slot(mod, msl_t, it, et, res_slot_name("tex", set, bnd), ptypes, pmetas, opts.multiview, spv_var_uses_dref(spv, v_id));
  if (tp == UINT32_MAX) return fail("tex_slot_conflict", msl_t, __LINE__);
  out.var_to_param[v_id] = tp;
  if (needs_smp) {
    uint32_t msl_s = resolve_res_slot(opts, set, bnd, 2u, p_vk_kit_spirv_smp_idx(set, bnd));
    out.tex_to_smp_param[v_id] = ensure_smp_slot(mod, msl_s, res_slot_name("smp", set, bnd), ptypes, pmetas);
  }
  return true;
}

bool ResourcePlanner::plan_smp_var(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                   const StageResourceIn &in, StageResourcePlan &out, uint32_t v_id,
                                   bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  auto fail = [&](const char *reason, uint32_t code, uint32_t line_no) -> bool {
    return fail_stage_res(spv, in, reason, code, line_no);
  };
  const SType &vt = spv.types[spv.vars[v_id].val_type_id];
  const bool is_arr = (vt.kind == STypeKind::Array || vt.kind == STypeKind::RuntimeArray);
  uint32_t set = (spv.vars[v_id].desc_set >= 0) ? (uint32_t)spv.vars[v_id].desc_set : 0u;
  uint32_t bnd = (spv.vars[v_id].binding >= 0) ? (uint32_t)spv.vars[v_id].binding : 0u;
  if (is_arr) {
    LowerCtx::DescArrInfo dai;
    dai.is_sampler = true;
    if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
      const p_vk_kit_spirv_bind_entry_t *sbe = find_res_bind(opts, set, bnd, 2u);
      uint32_t abp = sbe ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
      if (!sbe || abp == UINT32_MAX) return fail("argbuf_smp_arr_miss", (set << 16) | bnd, __LINE__);
      dai.is_argbuf = true; dai.is_ind_table = (sbe->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u;
      dai.argbuf_set = (uint8_t)set; dai.base_param = abp; dai.base_slot = (uint32_t)sbe->msl_idx;
      out.desc_arr_info[v_id] = std::move(dai);
      return true;
    }
    uint32_t cnt = (vt.kind == STypeKind::Array) ? vt.count : 0u;
    uint32_t base_s = resolve_res_slot(opts, set, bnd, 2u, p_vk_kit_spirv_smp_idx(set, bnd));
    if (cnt == 0u || cnt > 16u || base_s + cnt > 16u) return fail("smp_arr_direct_oob", cnt, __LINE__);
    for (uint32_t k = 0u; k < cnt; k++) {
      dai.direct_params.push_back(ensure_smp_slot(mod, base_s + k, res_slot_name("smp", set, bnd, k), ptypes, pmetas));
    }
    out.desc_arr_info[v_id] = std::move(dai);
    return true;
  }
  if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
    const p_vk_kit_spirv_bind_entry_t *sbe = find_res_bind(opts, set, bnd, 2u);
    uint32_t abp = sbe ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
    if (!sbe || abp == UINT32_MAX) return fail("argbuf_smp_miss", (set << 16) | bnd, __LINE__);
    out.argbuf_loads.push_back({v_id, set, (uint32_t)sbe->msl_idx * 8u, mod.ty_sampler_ptr(), false, false, UINT32_MAX,
                                UINT32_MAX, 0u, 0u, (sbe->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u});
    return true;
  }
  uint32_t msl_s = resolve_res_slot(opts, set, bnd, 2u, p_vk_kit_spirv_smp_idx(set, bnd));
  out.var_to_param[v_id] = ensure_smp_slot(mod, msl_s, res_slot_name("smp", set, bnd), ptypes, pmetas);
  return true;
}

bool ResourcePlanner::plan_stage(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                 const StageResourceIn &in, StageResourcePlan &out,
                                 bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  const size_t init_ptypes = ptypes.size();
  auto fail = [&](const char *reason, uint32_t code, uint32_t line_no) -> bool {
    return fail_stage_res(spv, in, reason, code, line_no);
  };

  TypeId i8p_dev   = mod.ty_ptr(mod.ty_i8(), 1u);
  TypeId i8p_const = mod.ty_ptr(mod.ty_i8(), 2u);
  used_direct_bufs |= in.reserved_buf_mask;
  plan_aux_params(mod, opts, in, out, ptypes, pmetas);

  if (in.push_var != 0u) {
    if (rt_env_param != UINT32_MAX) out.rt_push_var = in.push_var;
    else out.var_to_param[in.push_var] = ensure_buf_slot(
        mod, P_VK_BIND_PUSH_BUF_IDX, 2u, false, 256u, 16u, "PushBlock", "pc", ptypes, pmetas);
  }

  for (uint32_t v_id : in.buf_vars) {
    bool is_ssbo = spv.is_var_ssbo(v_id);
    uint32_t as = is_ssbo ? 1u : 2u;
    uint32_t set = (spv.vars[v_id].desc_set >= 0) ? (uint32_t)spv.vars[v_id].desc_set : 0u;
    uint32_t bnd = (spv.vars[v_id].binding >= 0) ? (uint32_t)spv.vars[v_id].binding : 0u;
    const SType &vt = spv.types[spv.vars[v_id].val_type_id];
    bool is_desc_arr = (vt.kind == STypeKind::Array || vt.kind == STypeKind::RuntimeArray);
    if (is_desc_arr) {
      if (!plan_buf_desc_arr(mod, spv, opts, in, out, v_id, set, bnd, is_ssbo, ptypes, pmetas)) return false;
      continue;
    }
    if (set < 8u && ((opts.argbuf_set_mask & (1u << set)) != 0u)) {
      const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(opts, set, bnd, 0u);
      uint32_t abp = be ? ensure_argbuf_set(mod, set, ptypes, pmetas) : UINT32_MAX;
      if (!be || abp == UINT32_MAX) {
        if (!fail("argbuf_buf_miss", (set << 16) | bnd, __LINE__)) return false;
        continue;
      }
      bool is_inl = (be->flags & P_VK_BIND_FLAG_INLINE) != 0u;
      bool is_ind = !is_inl && (be->flags & P_VK_BIND_FLAG_IND_TABLE) != 0u;
      uint32_t didx = UINT32_MAX;
      if (!is_inl && !is_ind && (be->flags & P_VK_BIND_FLAG_DYNAMIC) != 0u) {
        didx = (uint32_t)be->aux;
        ensure_dyn_off(mod, ptypes, pmetas);
      }
      uint32_t sz_id = is_inl ? UINT32_MAX
                     : is_ind ? find_ind_robust_size_slot(opts, be, is_ssbo)
                              : find_robust_size_tbl_id(opts, set, is_ssbo);
      out.argbuf_loads.push_back({v_id, set, (uint32_t)be->msl_idx * 8u, is_ssbo ? i8p_dev : i8p_const, false, is_inl, didx,
                                  sz_id, (uint32_t)be->msl_idx,
                                  (is_inl && (opts.robust_flags & BS_SMELTER_ROBUST_UBO)) ? (uint32_t)be->aux : 0u, is_ind});
      continue;
    }
    uint32_t msl_b = resolve_res_slot(opts, set, bnd, 0u, p_vk_kit_spirv_buf_idx(set, bnd));
    if (opts.stage == 0u && msl_b < 31u && (in.vb_msl_mask & (1u << msl_b)) != 0u) {
      if (!fail("vb_buf_collide", msl_b, __LINE__)) return false;
      continue;
    }
    if (in.skip_reserved_slots && msl_b < 31u && (in.reserved_buf_mask & (1u << msl_b)) != 0u) continue;
    msl_b = alloc_direct_slot(opts, in, msl_b);
    if (msl_b >= kOvfBufBase && msl_b < kOvfBufEnd) {
      ensure_ovf(mod, ptypes, pmetas);
      spv.vars[v_id].is_ovf_buf = true;
      out.ovf_loads.push_back({v_id, msl_b - kOvfBufBase, OvfLoadKind::Buffer});
      continue;
    }
    if (msl_b >= kDirectBufMax) {
      if (!fail("ovf_buf", msl_b, __LINE__)) return false;
      continue;
    }
    out.var_to_param[v_id] = ensure_buf_slot(
        mod, msl_b, as, is_ssbo, 16u, 16u, "uchar",
        res_slot_name("buf", set, bnd), ptypes, pmetas);
  }

  if (!plan_tlas_vars(mod, spv, opts, in, out, ptypes, pmetas)) return false;

  for (uint32_t v_id : in.tex_vars) {
    if (!plan_tex_var(mod, spv, opts, in, out, v_id, ptypes, pmetas)) return false;
  }

  plan_bindless_vars(mod, spv, opts, in, out, ptypes, pmetas);

  for (uint32_t v_id : in.smp_vars) {
    if (!plan_smp_var(mod, spv, opts, in, out, v_id, ptypes, pmetas)) return false;
  }

  out.used_ovf = !out.ovf_loads.empty();
  if (rt_env_param != UINT32_MAX && ptypes.size() != init_ptypes) return fail("rt_discrete_res", (uint32_t)ptypes.size(), __LINE__);
  return true;
}

bool ResourcePlanner::plan_embedded_stage(Module &mod, SpvLowerer &spv, const LowerOpts &opts,
                                          uint32_t fn_pos, uint32_t fn_end, uint32_t reserved_buf_mask,
                                          StageResourcePlan &out,
                                          bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  bs_mem::Vec<uint8_t> var_used;
  StageResourceIn in;
  scan_stage_var_refs(spv, fn_pos, fn_end, var_used, in.uses_bda, in.uses_draw_id);
  scan_dref_img_vars(spv, fn_pos, fn_end, spv.var_uses_dref);
  in.reserved_buf_mask = reserved_buf_mask;
  in.plan_pull_vtx = true;
  in.plan_draw_id = true;
  in.dedup_slots = true;
  in.skip_reserved_slots = true;
  in.strict_errors = true;

  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    SVar &v = spv.vars[vid];
    if (!v.valid || !var_used[vid]) continue;
    if (v.sc == kScInput && v.builtin == (int32_t)kBiViewIndex && opts.multiview) {
      in.uses_view_idx = true;
      continue;
    }
    uint32_t set = (v.desc_set >= 0) ? (uint32_t)v.desc_set : 0u;
    uint32_t bnd = (v.binding >= 0) ? (uint32_t)v.binding : 0u;
    if (v.sc == kScPushConstant) {
      in.push_var = vid;
    } else if (v.sc == kScUniform || v.sc == kScStorageBuffer) {
      in.buf_vars.push_back(vid);
    } else if (v.sc == kScUniformConstant) {
      const SType &vt = spv.types[v.val_type_id];
      if (vt.kind == STypeKind::AccelStruct) {
        in.tlas_vars.push_back(vid);
      } else if (vt.kind == STypeKind::SampledImage || vt.kind == STypeKind::Image) {
        const SType &it = (vt.kind == STypeKind::SampledImage) ? spv.types[vt.elem] : vt;
        if (is_supported_live_image(it, spv.id_bound, spv.types)) in.tex_vars.push_back(vid);
      } else if (vt.kind == STypeKind::Sampler) {
        in.smp_vars.push_back(vid);
      } else if (vt.kind == STypeKind::Array || vt.kind == STypeKind::RuntimeArray) {
        const SType &et = spv.types[vt.elem];
        if (et.kind == STypeKind::AccelStruct) {
          in.tlas_vars.push_back(vid);
        } else if (et.kind == STypeKind::Sampler) {
          in.smp_vars.push_back(vid);
        } else if (et.kind == STypeKind::Image || et.kind == STypeKind::SampledImage) {
          const SType &it = (et.kind == STypeKind::SampledImage) ? spv.types[et.elem] : et;
          if (!is_supported_live_image(it, spv.id_bound, spv.types)) continue;
          const p_vk_kit_spirv_bind_entry_t *be = find_res_bind(opts, set, bnd, 1u);
          if (smelter_img_arr_is_bindless(be, vt.kind)) {
            v.is_bindless_img = true;
            v.bindless_slice = be ? (uint32_t)be->slice_id : 0u;
            in.bindless_vars.push_back(vid);
          } else {
            in.tex_vars.push_back(vid);
          }
        }
      }
    }
  }
  return plan_stage(mod, spv, opts, in, out, ptypes, pmetas);
}

static void bind_rt_env_res_ptrs(Module &mod, Builder &b, const ResourcePlanner &rp,
                                 const StageResourcePlan &plan, LowerCtx &c) {
  TypeId i8p_dev   = mod.ty_ptr(mod.ty_i8(), 1u);
  TypeId i8p_const = mod.ty_ptr(mod.ty_i8(), 2u);
  ValueId env = b.param(rp.rt_env_param);
  for (uint32_t s = 0u; s < 8u; s++) {
    if ((rp.rt_argbuf_mask & (1u << s)) != 0u) {
      c.argbuf_set_ptr[s] = emit_buf_load(mod, b, env, 2u, mod.c_i32((int32_t)(s * 8u)), i8p_const, 8u);
    }
  }
  if (plan.rt_push_var != 0u) c.var_handle[plan.rt_push_var] = emit_buf_load(mod, b, env, 2u, mod.c_i32(64), i8p_const, 8u);
  if (rp.rt_uses_dyn_off)     c.dyn_off_ptr = emit_buf_load(mod, b, env, 2u, mod.c_i32(72), i8p_const, 8u);
  if (rp.rt_uses_bda)         c.bda_ptr     = emit_buf_load(mod, b, env, 2u, mod.c_i32(80), i8p_dev,   8u);
  if (rp.rt_uses_bindless) {
    c.bmap_ptr = emit_buf_load(mod, b, env, 2u, mod.c_i32(88), i8p_dev, 8u);
    c.btex_ptr = emit_buf_load(mod, b, env, 2u, mod.c_i32(96), i8p_dev, 8u);
  }
}

void ResourcePlanner::bind_stage(Module &mod, Builder &b, const StageResourcePlan &plan, LowerCtx &c) const {
  TypeId i8p_dev   = mod.ty_ptr(mod.ty_i8(), 1u);
  TypeId i8p_const = mod.ty_ptr(mod.ty_i8(), 2u);

  if (rt_env_param != UINT32_MAX) {
    bind_rt_env_res_ptrs(mod, b, *this, plan, c);
  } else {
    if (bda_param != UINT32_MAX)      c.bda_ptr     = b.param(bda_param);
    if (bmap_param != UINT32_MAX)     c.bmap_ptr    = b.param(bmap_param);
    if (btex_param != UINT32_MAX)     c.btex_ptr    = b.param(btex_param);
    if (dyn_off_param != UINT32_MAX)  c.dyn_off_ptr = b.param(dyn_off_param);
    for (uint32_t s = 0u; s < 8u; s++) {
      if (argbuf_param[s] != UINT32_MAX) c.argbuf_set_ptr[s] = b.param(argbuf_param[s]);
    }
  }
  if (ovf_param != UINT32_MAX)      c.ovf_param = ovf_param;
  if (draw_id_param != UINT32_MAX)  c.draw_id_param = draw_id_param;
  if (view_idx_param != UINT32_MAX)      c.view_idx_param = view_idx_param;
  if (dispatch_base_param != UINT32_MAX) c.dispatch_base_param = dispatch_base_param;
  if (vstrides_param != UINT32_MAX) c.vstrides_param = vstrides_param;
  for (uint32_t bi = 0u; bi < P_VK_BIND_MAX_PULL_BINDS; bi++) {
    if (vb_param[bi] != UINT32_MAX) c.vb_param[bi] = vb_param[bi];
  }
  for (const auto &kv : plan.var_to_param) {
    c.var_to_param[kv.first] = kv.second;
    c.var_handle[kv.first] = b.param(kv.second);
  }
  for (const auto &kv : plan.tex_to_smp_param) c.tex_smp_handle[kv.first] = b.param(kv.second);
  for (const ArgBufLoad &al : plan.argbuf_loads) {
    if (al.set >= 8u || !c.argbuf_set_ptr[al.set].valid()) continue;
    ValueId set_base = c.argbuf_set_ptr[al.set];
    ValueId loaded, doff;
    if (al.is_inline) {
      loaded = b.gep(mod.ty_i8(), set_base, {mod.c_i32((int32_t)al.byte_off)});
    } else if (al.is_ind_table) {
      ValueId tbl = emit_buf_load(mod, b, set_base, 2u, mod.c_i32((int32_t)al.byte_off), i8p_dev, 8u);
      loaded = emit_buf_load(mod, b, tbl, 1u, mod.c_i32(8), al.ptr_ty, 8u);
    } else {
      loaded = emit_buf_load(mod, b, set_base, 2u, mod.c_i32((int32_t)al.byte_off), al.ptr_ty, 8u);
      if (al.dyn_idx != UINT32_MAX && c.dyn_off_ptr.valid()) {
        doff = emit_buf_load(mod, b, c.dyn_off_ptr, 2u, mod.c_i32((int32_t)(al.dyn_idx * 4u)), mod.ty_i32(), 4u);
        loaded = b.gep(mod.ty_i8(), loaded, {doff});
      }
    }
    bind_argbuf_buf_size(mod, b, set_base, al, doff, c);
    if (al.is_tex_smp) c.tex_smp_handle[al.v_id] = loaded;
    else               c.var_handle[al.v_id]     = loaded;
  }
  for (const auto &kv : plan.desc_arr_info) c.desc_arr_info[kv.first] = kv.second;
  for (const OvfBufLoad &ol : plan.ovf_loads) {
    if (ovf_param == UINT32_MAX) continue;
    ValueId off = mod.c_i32((int32_t)(ol.ovf_idx * 8u));
    if (ol.kind == OvfLoadKind::Tlas) {
      c.var_handle[ol.v_id] = emit_buf_load(mod, b, b.param(ovf_param), 2u, off, mod.ty_tlas_ptr(), 8u);
      continue;
    }
    ValueId addr64 = emit_buf_load(mod, b, b.param(ovf_param), 2u, off, mod.ty_i64(), 8u);
    if (ol.kind == OvfLoadKind::DescArrTable) c.desc_arr_info[ol.v_id].table_ptr = b.cast(Op::IntToPtr, addr64, i8p_const);
    else                                      c.var_handle[ol.v_id] = b.cast(Op::IntToPtr, addr64, i8p_dev);
  }
  bind_desc_arr_tables(mod, b, c);
}

}  // namespace forge_air
