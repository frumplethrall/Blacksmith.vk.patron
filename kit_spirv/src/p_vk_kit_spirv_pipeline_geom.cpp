/*
 * Blacksmith/smelter/src/smelter_spv_pipeline_geom.cpp
 * Layer 2b: Wave 5C shared embedded-stage host infrastructure (EmbedIoLayout,
 * init_embedded_stage_ctx, emit_pull_vid_from_tdp) and Smelter AIR Geometry Shader
 * (VS+GS -> obj_vk + mesh_vk) pipeline compiler. Resource planning is delegated to
 * single-owner ResourcePlanner in smelter_spv_res.cpp.
 * Strictly acyclic Layer 2b: calls only downward into Layer 2a/1c/1b/1a/0.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv_xfb.hpp"

namespace forge_air {

/* ============================================================================
 * Wave 5C: Shared Embedded-Stage I/O Layout & Stage Context Init
 * ============================================================================ */

static bool spv_has_embed_builtin(const SpvLowerer &spv, uint32_t sc_filter, uint32_t target_bi) {
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    const SVar &v = spv.vars[vid];
    if (!v.valid || v.sc != sc_filter || v.is_patch) continue;
    if (spv.has_multi_entry && !spv.entry_iface.count(vid)) continue;
    if (v.builtin == (int32_t)target_bi) return true;
    uint32_t et = v.val_type_id;
    if (et < spv.id_bound && spv.types[et].kind == STypeKind::Array) et = spv.types[et].elem;
    if (et < spv.id_bound && spv.types[et].kind == STypeKind::Struct) {
      for (int32_t bi : spv.types[et].member_bi) if (bi == (int32_t)target_bi) return true;
    }
  }
  return false;
}

static void collect_embed_io_locs(const SpvLowerer &spv, uint32_t sc_filter, bool want_patch,
                                  bool strip_cp_array, const bs_mem::Vec<uint8_t> *var_mask,
                                  bs_mem::Vec<uint32_t> &locs) {
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (var_mask && (vid >= var_mask->size() || !(*var_mask)[vid])) continue;
    const SVar &v = spv.vars[vid];
    if (!v.valid || v.sc != sc_filter || v.is_patch != want_patch) continue;
    if (spv.has_multi_entry && !spv.entry_iface.count(vid)) continue;
    uint32_t et = v.val_type_id;
    if (strip_cp_array && et < spv.id_bound && spv.types[et].kind == STypeKind::Array) et = spv.types[et].elem;
    bs_mem::Vec<IoLeafSlot> leaves;
    if (!spv.flatten_embed_var_io(et, v.location, v.component, leaves)) continue;
    for (const IoLeafSlot &sl : leaves) {
      if (sl.location < 0) continue;
      uint32_t nlocs = spv.spv_io_loc_count(sl.elem_tid);
      if (nlocs == 0u) nlocs = 1u;
      for (uint32_t j = 0u; j < nlocs; j++) locs.push_back((uint32_t)sl.location + j);
    }
  }
}

static void finalize_embed_io_locs(EmbedIoLayout &lay, uint32_t off, bs_mem::Vec<uint32_t> &locs) {
  bs_mem::sort(locs.begin(), locs.end());
  for (uint32_t loc : locs) {
    if (lay.loc_off.count(loc)) continue;
    lay.loc_off[loc] = off;
    off += 16u;
  }
  lay.total_bytes = (off == 0u) ? 16u : ((off + 15u) & ~15u);
}

EmbedIoLayout build_embed_io_layout(const SpvLowerer &spv, uint32_t sc_filter,
                                    bool want_patch, bool include_pos) {
  EmbedIoLayout lay;
  uint32_t off = 0u;
  if (include_pos) {
    lay.pos_off = 0u;
    off = 16u;
    if (spv_has_embed_builtin(spv, sc_filter, kBiPointSize)) { lay.psize_off = off; off += 16u; }
    if (spv.scan_dist_builtin_count(sc_filter, kBiClipDistance) > 0u) { lay.clip_off = off; off += 32u; }
    if (spv.scan_dist_builtin_count(sc_filter, kBiCullDistance) > 0u) { lay.cull_off = off; off += 32u; }
    if (sc_filter == kScOutput && spv_has_embed_builtin(spv, sc_filter, kBiLayer)) { lay.layer_off = off; off += 16u; }
    if (sc_filter == kScOutput && spv_has_embed_builtin(spv, sc_filter, kBiViewportIndex)) { lay.vp_off = off; off += 16u; }
  } else {
    lay.pos_off = UINT32_MAX;
  }
  bs_mem::Vec<uint32_t> locs;
  collect_embed_io_locs(spv, sc_filter, want_patch, !want_patch && sc_filter == kScInput, nullptr, locs);
  finalize_embed_io_locs(lay, off, locs);
  return lay;
}

enum class TcsOutScanOp : uint8_t { PropPtr, Phi, ReadPtr3, ReadPtr2, CallArgs };
struct TcsOutScanEntry { uint32_t op; TcsOutScanOp kind; };
static constexpr TcsOutScanEntry kTcsOutScanTbl[] = {
  { OpAccessChain,         TcsOutScanOp::PropPtr  },
  { OpInBoundsAccessChain, TcsOutScanOp::PropPtr  },
  { OpPtrAccessChain,      TcsOutScanOp::PropPtr  },
  { OpCopyObject,          TcsOutScanOp::PropPtr  },
  { OpPhi,                 TcsOutScanOp::Phi      },
  { OpLoad,                TcsOutScanOp::ReadPtr3 },
  { OpCopyMemory,          TcsOutScanOp::ReadPtr2 },
  { OpCopyMemorySized,     TcsOutScanOp::ReadPtr2 },
  { OpFunctionCall,        TcsOutScanOp::CallArgs },
};

static void scan_tcs_read_output_vars(const SpvLowerer &tcs_l, bs_mem::Vec<uint8_t> &out_read) {
  out_read.assign(tcs_l.id_bound, 0u);
  bs_mem::Vec<uint32_t> origin(tcs_l.id_bound, 0u);
  for (uint32_t vid = 1u; vid < tcs_l.id_bound; vid++) {
    const SVar &v = tcs_l.vars[vid];
    if (!v.valid || v.sc != kScOutput) continue;
    if (tcs_l.has_multi_entry && !tcs_l.entry_iface.count(vid)) continue;
    origin[vid] = vid;
  }
  for (uint32_t pass = 0u; pass < 2u; pass++) {
    SpvCursor cur;
    if (!spv_cursor_init(&cur, tcs_l.words, tcs_l.word_count)) return;
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      const TcsOutScanEntry *hit = nullptr;
      for (const TcsOutScanEntry &e : kTcsOutScanTbl) { if (e.op == ins.op) { hit = &e; break; } }
      if (!hit) continue;
      const uint32_t *w = tcs_l.words + ins.pos;
      switch (hit->kind) {
        case TcsOutScanOp::PropPtr:
          if (ins.len >= 4u && w[2] < tcs_l.id_bound && w[3] < tcs_l.id_bound && origin[w[3]]) origin[w[2]] = origin[w[3]];
          break;
        case TcsOutScanOp::Phi:
          for (uint32_t k = 3u; k + 1u < ins.len && w[2] < tcs_l.id_bound; k += 2u) {
            if (w[k] < tcs_l.id_bound && origin[w[k]]) origin[w[2]] = origin[w[k]];
          }
          break;
        case TcsOutScanOp::ReadPtr3:
          if (ins.len >= 4u && w[3] < tcs_l.id_bound && origin[w[3]]) out_read[origin[w[3]]] = 1u;
          break;
        case TcsOutScanOp::ReadPtr2:
          if (ins.len >= 3u && w[2] < tcs_l.id_bound && origin[w[2]]) out_read[origin[w[2]]] = 1u;
          break;
        case TcsOutScanOp::CallArgs:
          for (uint32_t k = 4u; k < ins.len; k++) {
            if (w[k] < tcs_l.id_bound && origin[w[k]]) out_read[origin[w[k]]] = 1u;
          }
          break;
      }
    }
  }
}

static EmbedIoLayout build_tcs_tg_io_layout(const SpvLowerer &tcs_l, const SpvLowerer &tes_l,
                                            const bs_mem::Vec<uint8_t> &tcs_read,
                                            bool want_patch, bool include_pos) {
  EmbedIoLayout lay;
  uint32_t off = 0u;
  if (include_pos) {
    lay.pos_off = 0u;
    off = 16u;
    if (spv_has_embed_builtin(tes_l, kScInput, kBiPointSize) ||
        spv_has_embed_builtin(tcs_l, kScOutput, kBiPointSize)) { lay.psize_off = off; off += 16u; }
    if (tes_l.scan_dist_builtin_count(kScInput, kBiClipDistance) > 0u ||
        tcs_l.scan_dist_builtin_count(kScOutput, kBiClipDistance) > 0u) { lay.clip_off = off; off += 32u; }
    if (tes_l.scan_dist_builtin_count(kScInput, kBiCullDistance) > 0u ||
        tcs_l.scan_dist_builtin_count(kScOutput, kBiCullDistance) > 0u) { lay.cull_off = off; off += 32u; }
  } else {
    lay.pos_off = UINT32_MAX;
  }
  bs_mem::Vec<uint32_t> locs;
  collect_embed_io_locs(tes_l, kScInput, want_patch, !want_patch, nullptr, locs);
  collect_embed_io_locs(tcs_l, kScOutput, want_patch, !want_patch, &tcs_read, locs);
  finalize_embed_io_locs(lay, off, locs);
  return lay;
}

bool build_tess_io_plan(const SpvLowerer &tcs_l, bool has_tcs, const SpvLowerer &tes_l,
                        uint32_t out_cp, TessIoPlan &out, bool has_xfb) {
  out.vs_lay        = has_tcs ? build_embed_io_layout(tcs_l, kScInput, false, true)
                              : build_embed_io_layout(tes_l, kScInput, false, true);
  out.pay_cp_lay    = build_embed_io_layout(tes_l, kScInput, false, true);
  out.pay_patch_lay = build_embed_io_layout(tes_l, kScInput, true, false);
  if (has_tcs) {
    bs_mem::Vec<uint8_t> tcs_read;
    scan_tcs_read_output_vars(tcs_l, tcs_read);
    out.tcs_tg_lay   = build_tcs_tg_io_layout(tcs_l, tes_l, tcs_read, false, true);
    out.tcs_pout_lay = build_tcs_tg_io_layout(tcs_l, tes_l, tcs_read, true, false);
  } else {
    out.tcs_tg_lay   = out.pay_cp_lay;
    out.tcs_pout_lay = out.pay_patch_lay;
  }
  out.k_patch_off = has_xfb ? 128u : 112u;
  out.k_cp_off    = out.k_patch_off + out.pay_patch_lay.total_bytes;
  uint32_t pb = (out.k_cp_off + out_cp * out.pay_cp_lay.total_bytes + 15u) & ~15u;
  if (pb < 256u) pb = 256u;
  out.pay_bytes = pb;
  return (pb <= 16384u);
}

static void emit_copy_tg_span(Module &mod, Builder &b, ValueId src_tg, ValueId src_base,
                              ValueId dst_pay, ValueId dst_base,
                              uint32_t src_rel, uint32_t dst_rel, uint32_t byte_len) {
  for (uint32_t bo = 0u; bo < byte_len; bo += 4u) {
    uint32_t sr = src_rel + bo, dr = dst_rel + bo;
    ValueId so = sr ? b.binop(Op::Add, src_base, mod.c_i32((int32_t)sr)) : src_base;
    ValueId doff = dr ? b.binop(Op::Add, dst_base, mod.c_i32((int32_t)dr)) : dst_base;
    emit_buf_store(mod, b, dst_pay, 6u, doff, emit_buf_load(mod, b, src_tg, 3u, so, mod.ty_i32(), 4u), 4u);
  }
}

void emit_copy_embed_layout_tg_to_pay(Module &mod, Builder &b, ValueId src_tg, ValueId src_base,
                                      ValueId dst_pay, ValueId dst_base,
                                      const EmbedIoLayout &src_lay, const EmbedIoLayout &dst_lay) {
  if (src_lay.total_bytes == dst_lay.total_bytes && src_lay.loc_off.size() == dst_lay.loc_off.size()) {
    emit_copy_tg_span(mod, b, src_tg, src_base, dst_pay, dst_base, 0u, 0u, dst_lay.total_bytes);
    return;
  }
  auto copy_bi = [&](uint32_t s_off, uint32_t d_off, uint32_t len) {
    if (s_off != UINT32_MAX && d_off != UINT32_MAX) {
      emit_copy_tg_span(mod, b, src_tg, src_base, dst_pay, dst_base, s_off, d_off, len);
    }
  };
  copy_bi(src_lay.pos_off,   dst_lay.pos_off,   16u);
  copy_bi(src_lay.psize_off, dst_lay.psize_off, 16u);
  copy_bi(src_lay.clip_off,  dst_lay.clip_off,  32u);
  copy_bi(src_lay.cull_off,  dst_lay.cull_off,  32u);
  copy_bi(src_lay.layer_off, dst_lay.layer_off, 16u);
  copy_bi(src_lay.vp_off,    dst_lay.vp_off,    16u);
  for (const auto &kv : dst_lay.loc_off) {
    auto it = src_lay.loc_off.find(kv.first);
    if (it != src_lay.loc_off.end()) {
      emit_copy_tg_span(mod, b, src_tg, src_base, dst_pay, dst_base, it->second, kv.second, 16u);
    }
  }
}

static void init_embed_dist_slot(SpvLowerer &spv, LowerCtx &c, uint32_t target_bi,
                                 uint32_t &out_cnt, uint32_t &out_agg) {
  uint32_t n = spv.scan_dist_builtin_count(kScOutput, target_bi);
  if (n == 0u) return;
  out_cnt = n;
  out_agg = spv.alloc_agg_slots(c, bs_mem::Vec<ValueId>(n, c.mod.c_float(0.0f)));
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (spv.has_multi_entry && !spv.entry_iface.count(vid)) continue;
    if (spv.vars[vid].valid && spv.vars[vid].sc == kScOutput && spv.vars[vid].builtin == (int32_t)target_bi) {
      c.vals[vid].local_agg_id = out_agg;
    }
  }
}

static void init_embed_clip_outputs(SpvLowerer &spv, LowerCtx &c) {
  c.embed_out_prim_alloca = c.b_ptr->alloca_entry(c.mod.ty_i32(), 4u);
  c.b_ptr->store(c.embed_out_prim_alloca, c.mod.c_i32(0), 4u);
  init_embed_dist_slot(spv, c, kBiClipDistance, c.clip_out_count, c.clip_out_agg_id);
  init_embed_dist_slot(spv, c, kBiCullDistance, c.cull_out_count, c.cull_out_agg_id);
}

static bool init_embed_patch_var(SpvLowerer &spv, LowerCtx &c, uint32_t vid, const SVar &v, MVal &mv) {
  if (!v.is_patch) return false;
  if (v.sc == kScInput && c.embed_patch_in.base_ptr.valid() &&
      (v.location >= 0 || spv.has_user_io_struct_loc(vid))) {
    mv.embed_io_kind = 3u; mv.embed_io_loc = v.location; mv.embed_io_comp = v.component;
    mv.base_ptr_val = c.embed_patch_in.base_ptr; mv.addrspace = c.embed_patch_in.addrspace;
    mv.dyn_byte_off = c.mod.c_i32(0);
    return true;
  }
  if (v.sc != kScOutput) return false;
  bs_mem::Vec<IoLeafSlot> leaves;
  bool any_live = false;
  if (c.embed_patch_out.base_ptr.valid() &&
      spv.flatten_embed_var_io(v.val_type_id, v.location, v.component, leaves)) {
    for (const IoLeafSlot &sl : leaves) {
      if (sl.location >= 0 && c.embed_patch_out.loc_off.count((uint32_t)sl.location)) { any_live = true; break; }
    }
  }
  if (any_live) {
    mv.embed_io_kind = 4u; mv.embed_io_loc = v.location; mv.embed_io_comp = v.component;
    mv.base_ptr_val = c.embed_patch_out.base_ptr; mv.addrspace = c.embed_patch_out.addrspace;
    mv.dyn_byte_off = c.mod.c_i32(0);
  } else {
    spv.alloc_local_var(c, vid, v.ptr_type_id, v.val_type_id, 0u);
  }
  return true;
}

static void init_embed_stage_var(SpvLowerer &spv, LowerCtx &c, uint32_t vid, const SVar &v,
                                 bool alloc_scalar_outputs) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  MVal &mv = c.vals[vid];
  mv.valid = true; mv.is_ptr = true; mv.spv_type = v.ptr_type_id;
  mv.base_var = vid; mv.ptr_builtin = v.builtin; mv.is_coherent = v.coherent;
  if (v.sc == kScPushConstant || v.sc == kScUniform || v.sc == kScStorageBuffer) {
    mv.addrspace = (spv.is_var_ssbo(vid) || v.is_ovf_buf) ? 1u : 2u;
    auto hit = c.var_handle.find(vid);
    if (hit != c.var_handle.end() && hit->second.valid()) {
      TypeId hty = mod.value_type(hit->second);
      if (hty.valid() && mod.types[hty.id].kind == TypeKind::Pointer) mv.addrspace = mod.types[hty.id].bits_or_count;
    }
    mv.dyn_byte_off = mod.c_i32(0);
    auto szit = c.var_buf_size.find(vid);
    if (szit != c.var_buf_size.end() && szit->second.valid()) mv.buf_size_val = szit->second;
    return;
  }
  if (v.sc == kScInput && c.opts.stage == 0u && v.location >= 0) { c.in_locs.push_back(vid); return; }
  if (v.builtin == (int32_t)kBiTessLevelOuter && c.embed_tf_outer_ptr.valid()) {
    mv.base_ptr_val = c.embed_tf_outer_ptr; mv.addrspace = c.embed_tf_as; mv.dyn_byte_off = mod.c_i32(0); return;
  }
  if (v.builtin == (int32_t)kBiTessLevelInner && c.embed_tf_inner_ptr.valid()) {
    mv.base_ptr_val = c.embed_tf_inner_ptr; mv.addrspace = c.embed_tf_as; mv.dyn_byte_off = mod.c_i32(0); return;
  }
  if (init_embed_patch_var(spv, c, vid, v, mv)) return;
  if (!alloc_scalar_outputs || v.sc != kScOutput || v.is_patch) return;
  if (v.location >= 0 || spv_var_has_xfb_user_out(spv, vid)) {
    TypeId mt = spv.to_mir_type(mod, v.val_type_id);
    if (mt.valid()) {
      ValueId al = b.alloca_entry(mt, 16u);
      b.store(al, mod.c_zero(mt), 4u);
      c.embed_out_var_allocas[vid] = al;
      mv.alloca_ptr = al;
    } else if (spv.alloc_local_var(c, vid, v.ptr_type_id, v.val_type_id, 0u)) {
      c.embed_out_agg_vars.push_back(vid);
    }
    return;
  }
  if (spv.has_user_io_struct_loc(vid) && spv.alloc_local_var(c, vid, v.ptr_type_id, v.val_type_id, 0u)) {
    c.embed_out_agg_vars.push_back(vid);
  }
}

void init_embedded_stage_ctx(SpvLowerer &spv, LowerCtx &c,
                             const ResourcePlanner &planner, const StageResourcePlan &plan,
                             bool alloc_scalar_outputs) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  c.ret_ty = mod.ty_void();
  planner.bind_stage(mod, b, plan, c);

  c.vals.assign(spv.id_bound, MVal{});
  for (uint32_t cid = 1u; cid < spv.id_bound; cid++) {
    if (spv.consts[cid].valid) c.vals[cid] = spv.materialize_const(mod, b, cid);
  }
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (!spv.vars[vid].valid) continue;
    const uint32_t sc = spv.vars[vid].sc;
    if (spv.has_multi_entry && (sc == kScInput || sc == kScOutput) && !spv.entry_iface.count(vid)) continue;
    init_embed_stage_var(spv, c, vid, spv.vars[vid], alloc_scalar_outputs);
  }
  if (alloc_scalar_outputs) {
    c.embed_out_pos_alloca = b.alloca_entry(mod.ty_f4(), 16u);
    b.store(c.embed_out_pos_alloca, mod.c_f4(0.0f, 0.0f, 0.0f, 1.0f), 16u);
    c.embed_out_psize_alloca = b.alloca_entry(mod.ty_float(), 4u); b.store(c.embed_out_psize_alloca, mod.c_float(1.0f), 4u);
    init_embed_clip_outputs(spv, c);
  }
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (spv.vars[vid].valid && spv.vars[vid].sc == kScPrivate) {
      const_cast<SpvLowerer &>(spv).alloc_local_var(c, vid, spv.vars[vid].ptr_type_id,
                                                    spv.vars[vid].val_type_id, spv.vars[vid].init_id);
    }
  }
}

void emit_flush_embed_vs_outputs(SpvLowerer &vs_l, LowerCtx &vc, ValueId dst_ptr, uint32_t dst_as,
                                 ValueId cp_off, const EmbedIoLayout &lay) {
  Module &mod = vc.mod;
  Builder &b = *vc.b_ptr;
  emit_buf_store(mod, b, dst_ptr, dst_as, cp_off, b.load(vc.embed_out_pos_alloca, 16u), 16u);
  if (lay.psize_off != UINT32_MAX && vc.embed_out_psize_alloca.valid()) {
    ValueId poff = b.binop(Op::Add, cp_off, mod.c_i32((int32_t)lay.psize_off));
    emit_buf_store(mod, b, dst_ptr, dst_as, poff, b.load(vc.embed_out_psize_alloca, 4u), 4u);
  }
  auto flush_dist = [&](uint32_t base_off, uint32_t agg_id) {
    if (base_off == UINT32_MAX || agg_id == UINT32_MAX || agg_id >= vc.agg_allocas.size()) return;
    const auto &cslots = vc.agg_allocas[agg_id];
    for (uint32_t k = 0u; k < cslots.size() && k < 8u; k++) {
      ValueId coff = b.binop(Op::Add, cp_off, mod.c_i32((int32_t)(base_off + k * 4u)));
      emit_buf_store(mod, b, dst_ptr, dst_as, coff, b.load(cslots[k], 4u), 4u);
    }
  };
  flush_dist(lay.clip_off, vc.clip_out_agg_id);
  flush_dist(lay.cull_off, vc.cull_out_agg_id);
  if (lay.layer_off != UINT32_MAX && vc.embed_out_layer_alloca.valid()) {
    emit_buf_store(mod, b, dst_ptr, dst_as, b.binop(Op::Add, cp_off, mod.c_i32((int32_t)lay.layer_off)), b.load(vc.embed_out_layer_alloca, 4u), 4u);
  }
  if (lay.vp_off != UINT32_MAX && vc.embed_out_vp_alloca.valid()) {
    emit_buf_store(mod, b, dst_ptr, dst_as, b.binop(Op::Add, cp_off, mod.c_i32((int32_t)lay.vp_off)), b.load(vc.embed_out_vp_alloca, 4u), 4u);
  }
  for (const auto &kv : vc.embed_out_var_allocas) {
    const SVar &sv = vs_l.vars[kv.first];
    auto it = (sv.location >= 0) ? lay.loc_off.find((uint32_t)sv.location) : lay.loc_off.end();
    if (it == lay.loc_off.end()) continue;
    ValueId dst_off = b.binop(Op::Add, cp_off, mod.c_i32((int32_t)(it->second + sv.component * 4u)));
    vs_l.store_maybe_vec3(vc, dst_ptr, dst_as, dst_off, MVal::scalar(sv.val_type_id, b.load(kv.second, 4u)));
  }
  for (uint32_t vid : vc.embed_out_agg_vars) {
    const SVar &sv = vs_l.vars[vid];
    MVal loaded = vs_l.load_from_ptr(vc, vc.vals[vid], sv.val_type_id);
    if (!loaded.valid || loaded.cols.empty()) continue;
    bs_mem::Vec<IoLeafSlot> leaves;
    bs_mem::Vec<uint32_t> lidxs;
    if (!vs_l.flatten_embed_var_io(sv.val_type_id, sv.location, sv.component, leaves, &lidxs)) continue;
    for (size_t i = 0u; i < leaves.size(); i++) {
      if (lidxs[i] >= loaded.cols.size() || leaves[i].location < 0) continue;
      auto it = lay.loc_off.find((uint32_t)leaves[i].location);
      if (it == lay.loc_off.end()) continue;
      ValueId dst_off = b.binop(Op::Add, cp_off, mod.c_i32((int32_t)(it->second + leaves[i].component * 4u)));
      vs_l.store_maybe_vec3(vc, dst_ptr, dst_as, dst_off, MVal::scalar(leaves[i].elem_tid, loaded.cols[lidxs[i]]));
    }
  }
}

static ValueId emit_gs_tsa_vtx_index(Module &mod, Builder &b, ValueId prim_id, ValueId v, ValueId prim_cnt) {
  ValueId two_i = b.binop(Op::Shl, prim_id, mod.c_i32(1));
  ValueId is_first = b.icmp(ICmpPred::Eq, prim_id, mod.c_i32(0));
  ValueId is_last  = b.icmp(ICmpPred::UGe, b.binop(Op::Add, prim_id, mod.c_i32(1)), prim_cnt);
  ValueId is_odd   = b.icmp(ICmpPred::Ne, b.binop(Op::And, prim_id, mod.c_i32(1)), mod.c_i32(0));
  ValueId only_one = b.binop(Op::And, is_first, is_last);
  ValueId i0 = b.select(is_odd, b.binop(Op::Add, two_i, mod.c_i32(2)), two_i);
  ValueId i1 = b.select(is_first, mod.c_i32(1), b.binop(Op::Sub, two_i, mod.c_i32(2)));
  ValueId i2 = b.select(is_odd, two_i, b.binop(Op::Add, two_i, mod.c_i32(2)));
  ValueId e3 = b.select(is_last, b.select(is_first, mod.c_i32(3), b.binop(Op::Add, two_i, mod.c_i32(5))),
                        b.binop(Op::Add, two_i, mod.c_i32(6)));
  ValueId i3 = b.select(is_odd, b.binop(Op::Add, two_i, mod.c_i32(3)), e3);
  ValueId i4 = b.binop(Op::Add, two_i, mod.c_i32(4));
  ValueId o5 = b.select(is_last, b.binop(Op::Add, two_i, mod.c_i32(5)), b.binop(Op::Add, two_i, mod.c_i32(6)));
  ValueId e5 = b.select(only_one, mod.c_i32(5), b.binop(Op::Add, two_i, mod.c_i32(3)));
  ValueId i5 = b.select(is_odd, o5, e5);
  ValueId r = b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(1)), i1, i0);
  r = b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(2)), i2, r);
  r = b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(3)), i3, r);
  r = b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(4)), i4, r);
  return b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(5)), i5, r);
}

static ValueId emit_gs_topo_vtx_index(Module &mod, Builder &b, ValueId tdp, ValueId prim_id,
                                      ValueId v, uint32_t verts_per_prim) {
  ValueId list_i = b.binop(Op::Add, b.binop(Op::Mul, prim_id, mod.c_i32((int32_t)verts_per_prim)), v);
  if (verts_per_prim == 1u) return prim_id;
  ValueId rsv  = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(28), mod.ty_i32(), 4u);
  ValueId topo = b.binop(Op::And, b.binop(Op::LShr, rsv, mod.c_i32(4)), mod.c_i32(15));
  if (verts_per_prim == 2u) {
    return b.select(b.icmp(ICmpPred::Eq, topo, mod.c_i32(2)), b.binop(Op::Add, prim_id, v), list_i);
  }
  if (verts_per_prim == 3u) {
    ValueId odd = b.icmp(ICmpPred::Ne, b.binop(Op::And, prim_id, mod.c_i32(1)), mod.c_i32(0));
    ValueId sv  = b.select(odd, b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(0)), mod.c_i32(1),
                                         b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(1)), mod.c_i32(0), v)), v);
    ValueId strip_i = b.binop(Op::Add, prim_id, sv);
    ValueId fan_i   = b.select(b.icmp(ICmpPred::Eq, v, mod.c_i32(0)), mod.c_i32(0), b.binop(Op::Add, prim_id, v));
    return b.select(b.icmp(ICmpPred::Eq, topo, mod.c_i32(4)), strip_i,
                    b.select(b.icmp(ICmpPred::Eq, topo, mod.c_i32(5)), fan_i, list_i));
  }
  if (verts_per_prim == 4u) {
    return b.select(b.icmp(ICmpPred::Eq, topo, mod.c_i32(7)), b.binop(Op::Add, prim_id, v), list_i);
  }
  if (verts_per_prim == 6u) {
    ValueId prim_cnt = b.binop(Op::LShr, rsv, mod.c_i32(8));
    ValueId tsa_i    = emit_gs_tsa_vtx_index(mod, b, prim_id, v, prim_cnt);
    return b.select(b.icmp(ICmpPred::Eq, topo, mod.c_i32(9)), tsa_i, list_i);
  }
  return list_i;
}

ValueId emit_pull_vid_from_tdp(Module &mod, Builder &b, ValueId tdp, ValueId ib,
                               ValueId prim_id, ValueId vert_in_prim, uint32_t verts_per_prim,
                               bool topo_aware) {
  ValueId raw_idx = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(16), mod.ty_i32(), 4u);
  ValueId is_idx  = b.binop(Op::And, raw_idx, mod.c_i32(1));
  ValueId base_v = topo_aware
                       ? emit_gs_topo_vtx_index(mod, b, tdp, prim_id, vert_in_prim, verts_per_prim)
                       : b.binop(Op::Add, b.binop(Op::Mul, prim_id, mod.c_i32((int32_t)verts_per_prim)), vert_in_prim);
  BlockId idx_bb = b.new_block(), u32_bb = b.new_block(), u16_bb = b.new_block();
  BlockId nonidx_bb = b.new_block(), merge_bb = b.new_block();

  b.cond_br(b.icmp(ICmpPred::Ne, is_idx, mod.c_i32(0)), idx_bb, nonidx_bb);

  b.set_block(idx_bb);
  ValueId first_idx = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(24), mod.ty_i32(), 4u);
  ValueId ib_idx = b.binop(Op::Add, first_idx, base_v);
  ValueId is_u32 = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(20), mod.ty_i32(), 4u);
  ValueId vtx_off = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(8), mod.ty_i32(), 4u);
  b.cond_br(b.icmp(ICmpPred::Ne, is_u32, mod.c_i32(0)), u32_bb, u16_bb);

  b.set_block(u32_bb);
  ValueId r32 = emit_buf_load(mod, b, ib, 1u, b.binop(Op::Shl, ib_idx, mod.c_i32(2)), mod.ty_i32(), 4u);
  ValueId v_u32 = b.binop(Op::Add, r32, vtx_off);
  b.br(merge_bb);

  b.set_block(u16_bb);
  ValueId r16 = emit_buf_load(mod, b, ib, 1u, b.binop(Op::Shl, ib_idx, mod.c_i32(1)), mod.ty_i16(), 2u);
  ValueId v_u16 = b.binop(Op::Add, b.cast(Op::ZExt, r16, mod.ty_i32()), vtx_off);
  b.br(merge_bb);

  b.set_block(nonidx_bb);
  ValueId first_v = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(0), mod.ty_i32(), 4u);
  ValueId v_non = b.binop(Op::Add, first_v, base_v);
  b.br(merge_bb);

  b.set_block(merge_bb);
  return b.phi(mod.ty_i32(), {{v_u32, u32_bb}, {v_u16, u16_bb}, {v_non, nonidx_bb}});
}

ValueId emit_load_tdp_db_off(Module &mod, Builder &b, ValueId tdp) {
  ValueId raw_flg = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(16), mod.ty_i32(), 4u);
  ValueId has_db  = b.icmp(ICmpPred::Ne, b.binop(Op::And, raw_flg, mod.c_i32(2)), mod.c_i32(0));
  BlockId from_bb = b.current_block(), ld_bb = b.new_block(), mg_bb = b.new_block();
  b.cond_br(has_db, ld_bb, mg_bb);
  b.set_block(ld_bb);
  ValueId db_v = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(32), mod.ty_i32(), 4u);
  b.br(mg_bb);
  b.set_block(mg_bb);
  return b.phi(mod.ty_i32(), {{db_v, ld_bb}, {mod.c_i32(0), from_bb}});
}

void emit_store_tdp_raster_pay(Module &mod, Builder &b, ValueId tdp, ValueId pay_i8,
                               int32_t y_off, int32_t cull_off, int32_t db_off_pos) {
  ValueId rsv = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(28), mod.ty_i32(), 4u);
  ValueId y_sgn = b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rsv, mod.c_i32(1)), mod.c_i32(0)),
                           mod.c_float(1.0f), mod.c_float(-1.0f));
  emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(y_off), y_sgn, 4u);
  if (cull_off >= 0) {
    ValueId cbits = b.binop(Op::And, b.binop(Op::LShr, rsv, mod.c_i32(1)), mod.c_i32(7));
    emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(cull_off), cbits, 4u);
  }
  emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(db_off_pos), emit_load_tdp_db_off(mod, b, tdp), 4u);
}

static ValueId emit_poly_point_cull(Module &mmod, Builder &b, ValueId cp_base, uint32_t cp_stride,
                                    uint32_t pos_off, ValueId y_sgn, ValueId cull_bits) {
  ValueId p[3];
  for (uint32_t vi = 0u; vi < 3u; vi++) {
    p[vi] = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vi * cp_stride + pos_off)), mmod.ty_f4(), 16u);
  }
  ValueId x0 = b.extract_elt(p[0], 0u), y0 = b.extract_elt(p[0], 1u), w0 = b.extract_elt(p[0], 3u);
  ValueId x1 = b.extract_elt(p[1], 0u), y1 = b.extract_elt(p[1], 1u), w1 = b.extract_elt(p[1], 3u);
  ValueId x2 = b.extract_elt(p[2], 0u), y2 = b.extract_elt(p[2], 1u), w2 = b.extract_elt(p[2], 3u);
  ValueId c01 = b.binop(Op::FSub, b.binop(Op::FMul, x0, y1), b.binop(Op::FMul, x1, y0));
  ValueId c12 = b.binop(Op::FSub, b.binop(Op::FMul, x1, y2), b.binop(Op::FMul, x2, y1));
  ValueId c20 = b.binop(Op::FSub, b.binop(Op::FMul, x2, y0), b.binop(Op::FMul, x0, y2));
  ValueId det = b.binop(Op::FAdd, b.binop(Op::FAdd, b.binop(Op::FMul, c01, w2), b.binop(Op::FMul, c12, w0)),
                        b.binop(Op::FMul, c20, w1));
  ValueId wprod = b.binop(Op::FMul, b.binop(Op::FMul, w0, w1), w2);
  ValueId wsgn  = b.select(b.fcmp(FCmpPred::OLt, wprod, mmod.c_float(0.0f)), mmod.c_float(-1.0f), mmod.c_float(1.0f));
  ValueId cw_area = b.binop(Op::FMul, b.binop(Op::FMul, det, b.binop(Op::FSub, mmod.c_float(0.0f), y_sgn)), wsgn);
  ValueId front_cw  = b.icmp(ICmpPred::Ne, b.binop(Op::And, cull_bits, mmod.c_i32(4)), mmod.c_i32(0));
  ValueId is_front  = b.select(front_cw, b.fcmp(FCmpPred::OGt, cw_area, mmod.c_float(0.0f)),
                               b.fcmp(FCmpPred::OLt, cw_area, mmod.c_float(0.0f)));
  ValueId cmode = b.binop(Op::And, cull_bits, mmod.c_i32(3));
  ValueId keep = b.select(b.icmp(ICmpPred::Eq, cmode, mmod.c_i32(0)), mmod.c_i1(true),
                 b.select(b.icmp(ICmpPred::Eq, cmode, mmod.c_i32(1)), b.binop(Op::Xor, is_front, mmod.c_i1(true)),
                 b.select(b.icmp(ICmpPred::Eq, cmode, mmod.c_i32(2)), is_front, mmod.c_i1(false))));
  return keep;
}

struct SynthVsSpec {
  uint8_t in_verts;
  uint8_t out_topo;   /* 0=tri, 1=line, 2=point */
  uint8_t max_verts;
  uint8_t max_prims;
  bool    poly_cull;
  bool    emit_psize;
  bool    wide_line;
};

static constexpr SynthVsSpec kSynthVsPolyPoint = { 3u, 2u, 3u, 3u, true, true, false };
static constexpr SynthVsSpec kSynthVsPass[3] = {
  /* 0=tri   */ { 3u, 0u, 3u, 1u, false, false, false },
  /* 1=line  */ { 2u, 1u, 2u, 1u, false, false, false },
  /* 2=point */ { 1u, 2u, 1u, 1u, false, true,  false },
};
static constexpr SynthVsSpec kSynthVsWideLine[2] = {
  /* 0=poly_line (tri -> 3 quads) */ { 3u, 0u, 12u, 6u, true,  false, true },
  /* 1=line_topo (seg -> 1 quad)  */ { 2u, 0u,  4u, 2u, false, false, true },
};

static const SynthVsSpec &lookup_synth_vs_spec(uint8_t mode, uint8_t topo) {
  if (mode == P_VK_KIT_SPIRV_SYNTH_VS_POLY_POINT) return kSynthVsPolyPoint;
  if (mode == P_VK_KIT_SPIRV_SYNTH_VS_WIDE_LINE) return kSynthVsWideLine[(topo == 1u) ? 1u : 0u];
  return kSynthVsPass[(topo <= 2u) ? topo : 0u];
}

static uint32_t find_synth_vs_attr_off(const EmbedIoLayout &cp_lay,
                                       const LowerCtx::EmbedMeshAttr &a) {
  if (a.location < 0) return UINT32_MAX;
  auto it = cp_lay.loc_off.find((uint32_t)a.location);
  return (it != cp_lay.loc_off.end()) ? (it->second + a.component * 4u) : UINT32_MAX;
}

static ValueId emit_cull_dist_keep(Module &mmod, Builder &b, ValueId cp_base, uint32_t cp_stride,
                                   uint32_t cull_off, uint32_t in_verts, uint32_t cull_n) {
  ValueId culled = mmod.c_i1(false);
  for (uint32_t k = 0u; k < cull_n; k++) {
    ValueId all_neg = mmod.c_i1(true);
    for (uint32_t vi = 0u; vi < in_verts; vi++) {
      ValueId off = mmod.c_i32((int32_t)(vi * cp_stride + cull_off + k * 4u));
      ValueId fv  = emit_buf_load(mmod, b, cp_base, 6u, off, mmod.ty_float(), 4u);
      all_neg = b.binop(Op::And, all_neg, b.fcmp(FCmpPred::OLt, fv, mmod.c_float(0.0f)));
    }
    culled = b.binop(Op::Or, culled, all_neg);
  }
  return b.binop(Op::Xor, culled, mmod.c_i1(true));
}

static ValueId emit_load_synth_attr_val(const SpvLowerer &vs_l, Module &mmod, Builder &b,
                                        ValueId cp_base, uint32_t vbase, uint32_t aoff,
                                        uint32_t spv_tid, TypeId mt) {
  const SType &lt = vs_l.types[spv_tid];
  if (lt.kind == STypeKind::Vec && lt.count == 3u) {
    TypeId emt = vs_l.to_mir_type(mmod, lt.elem);
    uint32_t eb = vs_l.type_byte_size(lt.elem), al = vs_l.elem_align_of(lt.elem);
    ValueId av = mmod.c_undef(mt);
    for (uint32_t k = 0u; k < 3u; k++) {
      av = b.insert_elt(av, emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vbase + aoff + k * eb)), emt, al), k);
    }
    return av;
  }
  return emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vbase + aoff)), mt, vs_l.elem_align_of(spv_tid));
}

static void emit_store_synth_attr_val(const SpvLowerer &vs_l, Module &mmod, Builder &b,
                                      ValueId mesh, ValueId vidx, const LowerCtx::EmbedMeshAttr &a,
                                      TypeId mt, ValueId av) {
  uint32_t i64n = vs_l.io_i64_lanes(a.spv_tid);
  if (i64n > 0u) {
    ValueId lo, hi;
    vs_l.pack_i64_io_val(mmod, b, av, i64n, lo, hi);
    b.mesh_set_vtx_data((i64n == 1u) ? "v2i32" : "v4i32", mesh, a.attr_idx, vidx, lo);
    if (hi.valid() && a.attr_idx_hi != UINT32_MAX) {
      b.mesh_set_vtx_data((i64n == 3u) ? "v2i32" : "v4i32", mesh, a.attr_idx_hi, vidx, hi);
    }
  } else {
    bs_mem::Str sfx = air_mesh_data_suffix(mmod, mt);
    if (!sfx.empty()) b.mesh_set_vtx_data(sfx, mesh, a.attr_idx, vidx, av);
  }
}

static void emit_synth_vs_vtx(const SpvLowerer &vs_l, Module &mmod, Builder &b,
                              ValueId mesh, ValueId cp_base, uint32_t vi, ValueId y_sgn, ValueId db_off,
                              const EmbedIoLayout &cp_lay, const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &attrs,
                              bool emit_psize, bool apply_db) {
  uint32_t vbase = vi * cp_lay.total_bytes;
  ValueId vidx = mmod.c_i32((int32_t)vi);
  ValueId pos = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vbase + cp_lay.pos_off)), mmod.ty_f4(), 16u);
  pos = b.insert_elt(pos, b.binop(Op::FMul, b.extract_elt(pos, 1u), y_sgn), 1u);
  if (apply_db) pos = emit_apply_point_depth_bias(mmod, b, pos, db_off);
  b.mesh_set_position(mesh, vidx, pos);
  if (emit_psize) {
    ValueId psize = mmod.c_float(1.0f);
    if (cp_lay.psize_off != UINT32_MAX) {
      ValueId raw_ps = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vbase + cp_lay.psize_off)), mmod.ty_float(), 4u);
      psize = b.air_binary("air.fmin.f32", b.air_binary("air.fmax.f32", raw_ps, mmod.c_float(1.0f), true),
                           mmod.c_float(511.0f), true);
    }
    b.mesh_set_point_size(mesh, vidx, psize);
  }
  for (const LowerCtx::EmbedMeshAttr &a : attrs) {
    if (a.clip_chunk != 0u) {
      bool is_clip = (a.clip_chunk <= 2u);
      uint32_t doff = is_clip ? cp_lay.clip_off : cp_lay.cull_off;
      if (doff == UINT32_MAX) continue;
      ValueId cvec = mmod.c_f4(0.0f, 0.0f, 0.0f, 0.0f);
      for (uint32_t j = 0u; j < 4u && (a.byte_off + j) < a.spv_tid; j++) {
        uint32_t k = a.byte_off + j;
        ValueId fv = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vbase + doff + k * 4u)), mmod.ty_float(), 4u);
        if (is_clip) b.mesh_set_clip_distance(mesh, mmod.c_i32((int32_t)k), vidx, fv);
        cvec = b.insert_elt(cvec, fv, j);
      }
      b.mesh_set_vtx_data("v4f32", mesh, a.attr_idx, vidx, cvec);
      continue;
    }
    uint32_t aoff = find_synth_vs_attr_off(cp_lay, a);
    if (aoff == UINT32_MAX) continue;
    TypeId mt = vs_l.to_mir_type(mmod, a.spv_tid);
    if (!mt.valid()) continue;
    ValueId av = emit_load_synth_attr_val(vs_l, mmod, b, cp_base, vbase, aoff, a.spv_tid, mt);
    emit_store_synth_attr_val(vs_l, mmod, b, mesh, vidx, a, mt, av);
  }
  b.mesh_set_index(mesh, vidx, mmod.c_i8((uint8_t)vi));
}

static ValueId emit_wl_mix_fval(Module &mmod, Builder &b, TypeId mt, ValueId a0, ValueId a1, ValueId t) {
  const Type &ty = mmod.types[mt.id];
  if (ty.kind == TypeKind::Float) {
    return b.binop(Op::FAdd, a0, b.binop(Op::FMul, t, b.binop(Op::FSub, a1, a0)));
  }
  if (ty.kind == TypeKind::Half) {
    ValueId f0 = b.cast(Op::FPExt, a0, mmod.ty_float()), f1 = b.cast(Op::FPExt, a1, mmod.ty_float());
    return b.cast(Op::FPTrunc, b.binop(Op::FAdd, f0, b.binop(Op::FMul, t, b.binop(Op::FSub, f1, f0))), mt);
  }
  if (ty.kind == TypeKind::Vector) {
    const Type &et = mmod.types[ty.elem.id];
    if (et.kind == TypeKind::Float || et.kind == TypeKind::Half) {
      ValueId res = mmod.c_undef(mt);
      for (uint32_t k = 0u; k < ty.bits_or_count; k++) {
        ValueId c = emit_wl_mix_fval(mmod, b, ty.elem, b.extract_elt(a0, k), b.extract_elt(a1, k), t);
        res = b.insert_elt(res, c, k);
      }
      return res;
    }
  }
  return a0;
}

static void emit_wl_quad_attrs(const SpvLowerer &vs_l, Module &mmod, Builder &b, ValueId mesh,
                               ValueId cp_base, uint32_t vb0, uint32_t vb1, uint32_t bv,
                               ValueId t0, ValueId t1, const EmbedIoLayout &cp_lay,
                               const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &attrs) {
  ValueId vi[4] = { mmod.c_i32((int32_t)bv), mmod.c_i32((int32_t)(bv + 1u)),
                    mmod.c_i32((int32_t)(bv + 2u)), mmod.c_i32((int32_t)(bv + 3u)) };
  for (const LowerCtx::EmbedMeshAttr &a : attrs) {
    if (a.clip_chunk != 0u) {
      bool is_clip = (a.clip_chunk <= 2u);
      uint32_t doff = is_clip ? cp_lay.clip_off : cp_lay.cull_off;
      if (doff == UINT32_MAX) continue;
      ValueId cv0 = mmod.c_f4(0.0f, 0.0f, 0.0f, 0.0f), cv1 = cv0;
      for (uint32_t j = 0u; j < 4u && (a.byte_off + j) < a.spv_tid; j++) {
        uint32_t k = a.byte_off + j;
        ValueId f0 = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vb0 + doff + k * 4u)), mmod.ty_float(), 4u);
        ValueId f1 = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vb1 + doff + k * 4u)), mmod.ty_float(), 4u);
        ValueId m0 = emit_wl_mix_fval(mmod, b, mmod.ty_float(), f0, f1, t0);
        ValueId m1 = emit_wl_mix_fval(mmod, b, mmod.ty_float(), f0, f1, t1);
        if (is_clip) {
          b.mesh_set_clip_distance(mesh, mmod.c_i32((int32_t)k), vi[0], m0);
          b.mesh_set_clip_distance(mesh, mmod.c_i32((int32_t)k), vi[1], m0);
          b.mesh_set_clip_distance(mesh, mmod.c_i32((int32_t)k), vi[2], m1);
          b.mesh_set_clip_distance(mesh, mmod.c_i32((int32_t)k), vi[3], m1);
        }
        cv0 = b.insert_elt(cv0, m0, j);
        cv1 = b.insert_elt(cv1, m1, j);
      }
      for (uint32_t q = 0u; q < 4u; q++) b.mesh_set_vtx_data("v4f32", mesh, a.attr_idx, vi[q], (q < 2u) ? cv0 : cv1);
      continue;
    }
    uint32_t aoff = find_synth_vs_attr_off(cp_lay, a);
    if (aoff == UINT32_MAX) continue;
    TypeId mt = vs_l.to_mir_type(mmod, a.spv_tid);
    if (!mt.valid()) continue;
    ValueId a0 = emit_load_synth_attr_val(vs_l, mmod, b, cp_base, vb0, aoff, a.spv_tid, mt);
    ValueId a1 = emit_load_synth_attr_val(vs_l, mmod, b, cp_base, vb1, aoff, a.spv_tid, mt);
    ValueId m0 = emit_wl_mix_fval(mmod, b, mt, a0, a1, t0);
    ValueId m1 = emit_wl_mix_fval(mmod, b, mt, a0, a1, t1);
    for (uint32_t q = 0u; q < 4u; q++) emit_store_synth_attr_val(vs_l, mmod, b, mesh, vi[q], a, mt, (q < 2u) ? m0 : m1);
  }
}

static void emit_wl_seg(const SpvLowerer &vs_l, Module &mmod, Builder &b, ValueId mesh,
                        ValueId cp_base, uint32_t i0, uint32_t i1, uint32_t seg_idx,
                        ValueId y_sgn, ValueId hw_x, ValueId hw_y,
                        const EmbedIoLayout &cp_lay, const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &attrs) {
  uint32_t vb0 = i0 * cp_lay.total_bytes, vb1 = i1 * cp_lay.total_bytes;
  ValueId p0 = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vb0 + cp_lay.pos_off)), mmod.ty_f4(), 16u);
  ValueId p1 = emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)(vb1 + cp_lay.pos_off)), mmod.ty_f4(), 16u);
  p0 = b.insert_elt(p0, b.binop(Op::FMul, b.extract_elt(p0, 1u), y_sgn), 1u);
  p1 = b.insert_elt(p1, b.binop(Op::FMul, b.extract_elt(p1, 1u), y_sgn), 1u);
  ValueId eps = mmod.c_float(1e-5f), w0 = b.extract_elt(p0, 3u), w1 = b.extract_elt(p1, 3u);
  ValueId ok0 = b.fcmp(FCmpPred::OGt, w0, eps), ok1 = b.fcmp(FCmpPred::OGt, w1, eps);
  ValueId both_bad = b.binop(Op::And, b.binop(Op::Xor, ok0, mmod.c_i1(true)), b.binop(Op::Xor, ok1, mmod.c_i1(true)));
  ValueId dw = b.binop(Op::FSub, w1, w0);
  ValueId safe_dw = b.select(b.fcmp(FCmpPred::OGt, b.air_unary("air.fabs.f32", dw, true), mmod.c_float(1e-12f)), dw, mmod.c_float(1.0f));
  ValueId tc = b.binop(Op::FDiv, b.binop(Op::FSub, eps, w0), safe_dw);
  ValueId t0 = b.select(ok0, mmod.c_float(0.0f), tc), t1 = b.select(ok1, mmod.c_float(1.0f), tc);
  ValueId c0 = emit_wl_mix_fval(mmod, b, mmod.ty_f4(), p0, p1, t0);
  ValueId c1 = emit_wl_mix_fval(mmod, b, mmod.ty_f4(), p0, p1, t1);
  ValueId cw0 = b.extract_elt(c0, 3u), cw1 = b.extract_elt(c1, 3u);
  ValueId adx = b.air_unary("air.fabs.f32", b.binop(Op::FSub, b.binop(Op::FDiv, b.extract_elt(c1, 0u), cw1),
                                                              b.binop(Op::FDiv, b.extract_elt(c0, 0u), cw0)), true);
  ValueId ady = b.air_unary("air.fabs.f32", b.binop(Op::FSub, b.binop(Op::FDiv, b.extract_elt(c1, 1u), cw1),
                                                              b.binop(Op::FDiv, b.extract_elt(c0, 1u), cw0)), true);
  ValueId x_maj = b.fcmp(FCmpPred::OGe, b.binop(Op::FMul, adx, hw_y), b.binop(Op::FMul, ady, hw_x));
  ValueId ox = b.select(x_maj, mmod.c_float(0.0f), hw_x), oy = b.select(x_maj, hw_y, mmod.c_float(0.0f));
  ValueId dx0 = b.binop(Op::FMul, ox, cw0), dy0 = b.binop(Op::FMul, oy, cw0);
  ValueId dx1 = b.binop(Op::FMul, ox, cw1), dy1 = b.binop(Op::FMul, oy, cw1);
  ValueId degen = mmod.c_f4(0.0f, 0.0f, 0.0f, 1.0f);
  auto mk_q = [&](ValueId cp, ValueId dx, ValueId dy, bool plus) {
    Op op = plus ? Op::FAdd : Op::FSub;
    ValueId q = b.insert_elt(cp, b.binop(op, b.extract_elt(cp, 0u), dx), 0u);
    q = b.insert_elt(q, b.binop(op, b.extract_elt(cp, 1u), dy), 1u);
    return b.select(both_bad, degen, q);
  };
  uint32_t bv = seg_idx * 4u, bi = seg_idx * 6u;
  b.mesh_set_position(mesh, mmod.c_i32((int32_t)(bv + 0u)), mk_q(c0, dx0, dy0, false));
  b.mesh_set_position(mesh, mmod.c_i32((int32_t)(bv + 1u)), mk_q(c0, dx0, dy0, true));
  b.mesh_set_position(mesh, mmod.c_i32((int32_t)(bv + 2u)), mk_q(c1, dx1, dy1, false));
  b.mesh_set_position(mesh, mmod.c_i32((int32_t)(bv + 3u)), mk_q(c1, dx1, dy1, true));
  emit_wl_quad_attrs(vs_l, mmod, b, mesh, cp_base, vb0, vb1, bv, t0, t1, cp_lay, attrs);
  static constexpr uint8_t kQIdx[6] = { 0u, 1u, 2u, 1u, 3u, 2u };
  for (uint32_t k = 0u; k < 6u; k++) {
    b.mesh_set_index(mesh, mmod.c_i32((int32_t)(bi + k)), mmod.c_i8((uint8_t)(bv + kQIdx[k])));
  }
}

static void emit_wl_mesh_body(const SpvLowerer &vs_l, Module &mmod, Builder &b, ValueId mesh,
                              ValueId pay_i8, ValueId cp_base, ValueId y_sgn, const SynthVsSpec &spec,
                              const EmbedIoLayout &cp_lay, const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &attrs) {
  ValueId aux = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(12), mmod.ty_i32(), 4u);
  ValueId hlo = b.cast(Op::BitCast, b.cast(Op::Trunc, aux, mmod.ty_i16()), mmod.ty_half());
  ValueId hhi = b.cast(Op::BitCast, b.cast(Op::Trunc, b.binop(Op::LShr, aux, mmod.c_i32(16)), mmod.ty_i16()), mmod.ty_half());
  ValueId hw_x = b.cast(Op::FPExt, hlo, mmod.ty_float());
  ValueId hw_y = b.cast(Op::FPExt, hhi, mmod.ty_float());
  if (spec.in_verts == 2u) {
    emit_wl_seg(vs_l, mmod, b, mesh, cp_base, 0u, 1u, 0u, y_sgn, hw_x, hw_y, cp_lay, attrs);
  } else {
    emit_wl_seg(vs_l, mmod, b, mesh, cp_base, 0u, 1u, 0u, y_sgn, hw_x, hw_y, cp_lay, attrs);
    emit_wl_seg(vs_l, mmod, b, mesh, cp_base, 1u, 2u, 1u, y_sgn, hw_x, hw_y, cp_lay, attrs);
    emit_wl_seg(vs_l, mmod, b, mesh, cp_base, 2u, 0u, 2u, y_sgn, hw_x, hw_y, cp_lay, attrs);
  }
}

static bool build_synth_vs_mesh_mod(const SpvLowerer &vs_l,
                                    const SynthVsSpec &spec, const EmbedIoLayout &cp_lay,
                                    const XfbLayout &xfb, uint32_t pay_bytes, Module &mmod) {
  TypeId pay_st  = mmod.ty_struct({mmod.ty_array(mmod.ty_i32(), pay_bytes / 4u)}, false);
  TypeId pay_ptr = mmod.ty_ptr(pay_st, 6u);
  bs_mem::Vec<TypeId> ptypes = { mmod.ty_mesh_ptr(), pay_ptr, mmod.ty_i32() };
  ParamMeta pm_m;   pm_m.kind   = ParamKind::MeshObject;               pm_m.type_name = "mesh";   pm_m.arg_name = "mesh_out";
  ParamMeta pm_pay; pm_pay.kind = ParamKind::RayPayload; pm_pay.addrspace = 6u;
  pm_pay.elem_size = pay_bytes; pm_pay.elem_align = 4u; pm_pay.type_name = "_GsPay"; pm_pay.arg_name = "pay";
  ParamMeta pm_tid; pm_tid.kind = ParamKind::ThreadIndexInThreadgroup; pm_tid.type_name = "uint"; pm_tid.arg_name = "tid";
  bs_mem::Vec<ParamMeta> pmetas = { pm_m, pm_pay, pm_tid };

  FuncId mfn = mmod.add_entry("mesh_vk", Stage::Mesh, mmod.ty_void(), ptypes, pmetas, {});
  Function &fn_ref = mmod.funcs[mfn.id];
  fn_ref.mesh_max_verts = spec.max_verts;
  fn_ref.mesh_max_prims = spec.max_prims;
  fn_ref.mesh_topology  = spec.out_topo;
  OutputMeta om_pos; om_pos.kind = OutputKind::Position;  om_pos.invariant = true; om_pos.type_name = "float4"; om_pos.arg_name = "pos";
  fn_ref.mesh_vtx_attrs.push_back(om_pos);
  if (spec.emit_psize) {
    OutputMeta om_ps; om_ps.kind = OutputKind::PointSize; om_ps.type_name = "float"; om_ps.arg_name = "psize";
    fn_ref.mesh_vtx_attrs.push_back(om_ps);
  }
  bs_mem::Vec<LowerCtx::EmbedMeshAttr> attr_order;
  collect_embed_mesh_vtx_attrs(vs_l, "pout", fn_ref.mesh_vtx_attrs, attr_order);
  if (cp_lay.layer_off != UINT32_MAX) fn_ref.mesh_prim_attrs.push_back({OutputKind::RenderTargetArrayIndex, 0u, 0u, false, {}, "uint", "layer"});
  if (cp_lay.vp_off    != UINT32_MAX) fn_ref.mesh_prim_attrs.push_back({OutputKind::ViewportArrayIndex, 0u, 0u, false, {}, "uint", "vp"});
  const uint32_t cull_n = (cp_lay.cull_off != UINT32_MAX) ? vs_l.scan_dist_builtin_count(kScOutput, kBiCullDistance) : 0u;

  Builder b(mmod, mfn);
  BlockId run_bb = b.new_block(), keep_bb = b.new_block(), cull_bb = b.new_block(), exit_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, b.param(2u), mmod.c_i32(0)), run_bb, exit_bb);

  b.set_block(run_bb);
  ValueId pay_i8  = b.cast(Op::BitCast, b.param(1u), mmod.ty_ptr(mmod.ty_i8(), 6u));
  ValueId y_sgn   = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(4), mmod.ty_float(), 4u);
  ValueId cbits   = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(8), mmod.ty_i32(), 4u);
  ValueId cp_base = b.gep(mmod.ty_i8(), pay_i8, {mmod.c_i32(xfb.active ? 32 : 16)});
  ValueId rkeep   = mmod.c_i1(true);
  if (xfb.active) {
    ValueId flat_p = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(16), mmod.ty_i32(), 4u);
    ValueId xflg{}, ctrl_a{};
    emit_load_pay_xfb_ctrl(mmod, b, pay_i8, 16, xflg, ctrl_a);
    emit_xfb_vs_prim(vs_l, mmod, b, cp_base, cp_lay, xfb, spec.in_verts, flat_p, xflg, ctrl_a);
    rkeep = b.icmp(ICmpPred::Eq, b.binop(Op::And, xflg, mmod.c_i32((int32_t)P_VK_XFB_CTRL_FLAG_RASTER_DISCARD)), mmod.c_i32(0));
  }
  ValueId keep = spec.poly_cull ? emit_poly_point_cull(mmod, b, cp_base, cp_lay.total_bytes, cp_lay.pos_off, y_sgn, cbits)
                                : mmod.c_i1(true);
  keep = b.binop(Op::And, keep, rkeep);
  if (cull_n > 0u) keep = b.binop(Op::And, keep, emit_cull_dist_keep(mmod, b, cp_base, cp_lay.total_bytes, cp_lay.cull_off, spec.in_verts, cull_n));
  b.cond_br(keep, keep_bb, cull_bb);

  b.set_block(keep_bb);
  if (spec.wide_line) {
    emit_wl_mesh_body(vs_l, mmod, b, b.param(0u), pay_i8, cp_base, y_sgn, spec, cp_lay, attr_order);
  } else {
    ValueId db_off = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(12), mmod.ty_float(), 4u);
    for (uint32_t vi = 0u; vi < spec.in_verts; vi++)
      emit_synth_vs_vtx(vs_l, mmod, b, b.param(0u), cp_base, vi, y_sgn, db_off, cp_lay, attr_order, spec.emit_psize, spec.poly_cull);
  }
  if (cp_lay.layer_off != UINT32_MAX || cp_lay.vp_off != UINT32_MAX) {
    ValueId lay_v = (cp_lay.layer_off != UINT32_MAX) ? emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)cp_lay.layer_off), mmod.ty_i32(), 4u) : ValueId{};
    ValueId vp_v  = (cp_lay.vp_off    != UINT32_MAX) ? emit_buf_load(mmod, b, cp_base, 6u, mmod.c_i32((int32_t)cp_lay.vp_off),    mmod.ty_i32(), 4u) : ValueId{};
    for (uint32_t pi = 0u; pi < spec.max_prims; pi++) {
      if (lay_v.valid()) b.mesh_set_layer(b.param(0u), mmod.c_i32((int32_t)pi), lay_v);
      if (vp_v.valid())  b.mesh_set_viewport(b.param(0u), mmod.c_i32((int32_t)pi), vp_v);
    }
  }
  b.mesh_set_prim_count(b.param(0u), mmod.c_i32((int32_t)spec.max_prims));
  b.br(exit_bb);
  b.set_block(cull_bb); b.mesh_set_prim_count(b.param(0u), mmod.c_i32(0)); b.br(exit_bb);
  b.set_block(exit_bb); b.ret_void();
  return true;
}

static bool set_geom_fail(StageFailInfo *fi, const char *w, const SpvLowerer *sl = nullptr,
                          uint32_t code = 0u, uint32_t ln = 0u) {
  if (fi) {
    fi->reason = (sl && sl->fail_reason) ? sl->fail_reason : w;
    fi->code   = (sl && sl->fail_reason) ? sl->fail_code : code;
    fi->line   = (sl && sl->fail_line) ? sl->fail_line : ln;
    fi->detail = (sl && !sl->fail_detail.empty()) ? sl->fail_detail : bs_mem::Str{};
  }
  return false;
}

static ParamMeta make_std_pm(ParamKind k, const char *tnm, const char *anm,
                             uint32_t loc = 0u, uint32_t as = 0u, uint32_t sz = 0u, uint32_t al = 0u) {
  ParamMeta pm;
  pm.kind = k; pm.location = loc; pm.addrspace = as; pm.elem_size = sz; pm.elem_align = al;
  pm.type_name = tnm; pm.arg_name = anm;
  return pm;
}

EmbedObjStdParams add_embed_obj_std_params(Module &omod, uint32_t pay_words, uint32_t pay_bytes,
                                           bool has_xfb, const char *pay_type_name,
                                           bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  EmbedObjStdParams p{};
  TypeId pay_st = omod.ty_struct({omod.ty_array(omod.ty_i32(), pay_words)}, false);
  auto push_p = [&](TypeId ty, ParamMeta pm) -> uint32_t {
    uint32_t idx = (uint32_t)ptypes.size();
    ptypes.push_back(ty); pmetas.push_back(std::move(pm));
    return idx;
  };
  p.tdp  = push_p(omod.ty_ptr(omod.ty_i8(), 2u), make_std_pm(ParamKind::Buffer, "_MtlfTessDrawParams", "tdp", 20u, 2u, 48u, 4u));
  (void)has_xfb;
  p.ib   = push_p(omod.ty_ptr(omod.ty_i8(), 1u), make_std_pm(ParamKind::Buffer, "uchar", "ib", 21u, 1u, 1u, 1u));
  p.tid  = push_p(omod.ty_i32(), make_std_pm(ParamKind::ThreadIndexInThreadgroup, "uint", "tid"));
  p.tgid = push_p(omod.ty_i3(),  make_std_pm(ParamKind::ThreadgroupPosInGrid, "uint3", "tgid"));
  p.pay  = push_p(omod.ty_ptr(pay_st, 6u), make_std_pm(ParamKind::RayPayload, pay_type_name, "pay", 0u, 6u, pay_bytes, 4u));
  p.mgp  = push_p(omod.ty_mgp_ptr(), make_std_pm(ParamKind::MeshGridProperties, "mesh_grid_properties", "mgp"));
  return p;
}

static bool build_gs_obj_mod(SpvLowerer &vs_l, const LowerOpts &vopt,
                             uint32_t vs_pos, uint32_t vs_end, uint32_t in_verts, uint32_t invocs,
                             const EmbedIoLayout &cp_lay, uint32_t pay_bytes, bool has_xfb,
                             Module &omod, StageFailInfo *fi) {
  bs_mem::Vec<TypeId> ptypes; bs_mem::Vec<ParamMeta> pmetas;
  ResourcePlanner planner; StageResourcePlan vs_plan;
  if (!planner.plan_embedded_stage(omod, vs_l, vopt, vs_pos, vs_end, (1u << 20) | (1u << 21),
                                   vs_plan, ptypes, pmetas)) return set_geom_fail(fi, "gs_vs_res", &vs_l, 0u, __LINE__);
  EmbedObjStdParams sp = add_embed_obj_std_params(omod, pay_bytes / 4u, pay_bytes, has_xfb, "_GsPay", ptypes, pmetas);
  FuncId ofn = omod.add_entry("obj_vk", Stage::Object, omod.ty_void(), ptypes, pmetas, {});
  omod.funcs[ofn.id].float_ctrl_mask = vs_l.float_ctrl_mask;
  LowerCtx vc(omod, vopt);
  vc.fn = ofn; vc.b_ptr = bs_mem::make_unique<Builder>(omod, ofn);
  Builder &b = *vc.b_ptr;
  ValueId tdp = b.param(sp.tdp), ib = b.param(sp.ib), tid = b.param(sp.tid), tgid = b.param(sp.tgid);
  ValueId prim_id = b.extract_elt(tgid, 0u);
  ValueId first_inst = emit_buf_load(omod, b, tdp, 2u, omod.c_i32(4), omod.ty_i32(), 4u);
  ValueId pay_i8 = b.cast(Op::BitCast, b.param(sp.pay), omod.ty_ptr(omod.ty_i8(), 6u));
  ValueId cp_base = b.gep(omod.ty_i8(), pay_i8, {omod.c_i32(has_xfb ? 32 : 16)});
  vc.embed_mode = true;
  vc.override_iid = b.binop(Op::Add, first_inst, b.extract_elt(tgid, 1u));
  vc.override_bv  = emit_buf_load(omod, b, tdp, 2u, omod.c_i32(8), omod.ty_i32(), 4u);
  vc.override_bi  = first_inst;
  init_embedded_stage_ctx(vs_l, vc, planner, vs_plan, true);
  if (cp_lay.layer_off != UINT32_MAX) { vc.embed_out_layer_alloca = b.alloca_entry(omod.ty_i32(), 4u); b.store(vc.embed_out_layer_alloca, omod.c_i32(0), 4u); }
  if (cp_lay.vp_off    != UINT32_MAX) { vc.embed_out_vp_alloca    = b.alloca_entry(omod.ty_i32(), 4u); b.store(vc.embed_out_vp_alloca,    omod.c_i32(0), 4u); }
  BlockId vs_bb = b.new_block(), vs_ret_bb = b.new_block(), disp_bb = b.new_block(), t0_bb = b.new_block(), exit_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULt, tid, omod.c_i32((int32_t)in_verts)), vs_bb, disp_bb);
  b.set_block(vs_bb);
  vc.override_vid = emit_pull_vid_from_tdp(omod, b, tdp, ib, prim_id, tid, in_verts, true);
  if (!vs_l.emit_pull_vertex_inputs(vc)) return set_geom_fail(fi, "gs_vs_pull", &vs_l, 0u, __LINE__);
  vc.embed_ret_bb = vs_ret_bb;
  if (!vs_l.lower_embedded_body(vc, vs_pos, vs_end)) return set_geom_fail(fi, "gs_vs_body", &vs_l, 0u, __LINE__);
  b.set_block(vs_ret_bb);
  emit_flush_embed_vs_outputs(vs_l, vc, cp_base, 6u, b.binop(Op::Mul, tid, omod.c_i32((int32_t)cp_lay.total_bytes)), cp_lay);
  b.br(disp_bb);
  b.set_block(disp_bb);
  b.wg_barrier(16u, 5u, 1u); /* mem_object_data: make cooperative cp_base payload writes visible before mesh dispatch */
  b.cond_br(b.icmp(ICmpPred::Eq, tid, omod.c_i32(0)), t0_bb, exit_bb);
  b.set_block(t0_bb);
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(0), prim_id, 4u);
  emit_store_tdp_raster_pay(omod, b, tdp, pay_i8, 4, 8, 12);
  if (has_xfb) {
    ValueId rsv = emit_buf_load(omod, b, tdp, 2u, omod.c_i32(28), omod.ty_i32(), 4u);
    ValueId flat_p = b.binop(Op::Add, b.binop(Op::Mul, b.extract_elt(tgid, 1u), b.binop(Op::LShr, rsv, omod.c_i32(8))), prim_id);
    emit_store_tdp_xfb_pay(omod, b, tdp, pay_i8, 16, flat_p);
  }
  ValueId tgs = b.insert_elt(b.insert_elt(b.insert_elt(omod.c_undef(omod.ty_i3()), omod.c_i32((int32_t)invocs), 0u), omod.c_i32(1), 1u), omod.c_i32(1), 2u);
  b.mesh_set_grid_props(b.param(sp.mgp), tgs); b.br(exit_bb);
  b.set_block(exit_bb); b.ret_void();
  return true;
}

static void setup_real_gs_xfb(const SpvLowerer &gs_l, Module &mmod, Builder &b,
                              ValueId pay_i8, uint32_t gs_pos, uint32_t gs_end,
                              uint32_t invocs, const XfbLayout &xfb, LowerCtx &gc,
                              ValueId &xfb_flags, ValueId &ctrl_addr, XfbGsState &xfb_state) {
  emit_load_pay_xfb_ctrl(mmod, b, pay_i8, 16, xfb_flags, ctrl_addr);
  ValueId flat_p = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(16), mmod.ty_i32(), 4u);
  ValueId det_inv_idx = (invocs > 1u)
      ? b.binop(Op::Add, b.binop(Op::Mul, flat_p, mmod.c_i32((int32_t)invocs)), gc.override_inv_id)
      : flat_p;
  uint32_t fixed_prims[4] = {0u, 0u, 0u, 0u};
  scan_gs_xfb_static_prim_counts(gs_l, gs_pos, gs_end, gs_l.gs_out_topo, fixed_prims);
  init_xfb_gs_state(gs_l, mmod, b, xfb, gs_l.gs_out_topo, xfb_flags, ctrl_addr, xfb_state,
                    det_inv_idx, fixed_prims);
  gc.gs_xfb_state = &xfb_state;
}

static bool build_real_gs_mesh_mod(SpvLowerer &gs_l, const LowerOpts &gopt,
                                   uint32_t gs_pos, uint32_t gs_end, uint32_t invocs,
                                   uint32_t max_v, uint32_t max_p,
                                   bool gs_poly_pt, const EmbedIoLayout &cp_lay, const XfbLayout &xfb,
                                   uint32_t raster_stream, uint32_t pay_bytes,
                                   Module &mmod, StageFailInfo *fi) {
  bs_mem::Vec<TypeId> ptypes; bs_mem::Vec<ParamMeta> pmetas;
  ResourcePlanner planner; StageResourcePlan gs_plan;
  if (!planner.plan_embedded_stage(mmod, gs_l, gopt, gs_pos, gs_end, 0u,
                                   gs_plan, ptypes, pmetas)) return set_geom_fail(fi, "gs_res", &gs_l, 0u, __LINE__);
  TypeId pay_st = mmod.ty_struct({mmod.ty_array(mmod.ty_i32(), pay_bytes / 4u)}, false);
  auto push_p = [&](TypeId ty, ParamMeta pm) -> uint32_t {
    uint32_t idx = (uint32_t)ptypes.size(); ptypes.push_back(ty); pmetas.push_back(std::move(pm)); return idx;
  };
  uint32_t mesh_p = push_p(mmod.ty_mesh_ptr(), make_std_pm(ParamKind::MeshObject, "mesh", "mesh_out"));
  uint32_t pay_p  = push_p(mmod.ty_ptr(pay_st, 6u), make_std_pm(ParamKind::RayPayload, "_GsPay", "pay", 0u, 6u, pay_bytes, 4u));
  uint32_t tid_p  = push_p(mmod.ty_i32(), make_std_pm(ParamKind::ThreadIndexInThreadgroup, "uint", "tid"));
  uint32_t tgid_p = push_p(mmod.ty_i3(),  make_std_pm(ParamKind::ThreadgroupPosInGrid, "uint3", "tgid"));

  FuncId mfn = mmod.add_entry("mesh_vk", Stage::Mesh, mmod.ty_void(), ptypes, pmetas, {});
  Function &fn_ref = mmod.funcs[mfn.id];
  const uint8_t eff_topo = gs_poly_pt ? 2u : gs_l.gs_out_topo;
  fn_ref.mesh_max_verts = max_v; fn_ref.mesh_max_prims = max_p;
  fn_ref.mesh_topology = eff_topo; fn_ref.float_ctrl_mask = gs_l.float_ctrl_mask;
  fn_ref.mesh_vtx_attrs.push_back({OutputKind::Position, 0u, 0u, true, {}, "float4", "pos"});
  if (eff_topo == 2u) fn_ref.mesh_vtx_attrs.push_back({OutputKind::PointSize, 0u, 0u, false, {}, "float", "psize"});
  bool gs_uses_layer = false, gs_uses_vp = false;
  scan_stage_out_vp_layer(gs_l, gs_uses_layer, gs_uses_vp);
  uint32_t gs_cull_n = gs_l.scan_dist_builtin_count(kScOutput, kBiCullDistance);
  bs_mem::Vec<LowerCtx::EmbedMeshAttr> attr_order;
  collect_embed_mesh_vtx_attrs(gs_l, "gout", fn_ref.mesh_vtx_attrs, attr_order, raster_stream, xfb.active || raster_stream != 0u);
  if (gs_uses_layer) fn_ref.mesh_prim_attrs.push_back({OutputKind::RenderTargetArrayIndex, 0u, 0u, false, {}, "uint", "layer"});
  if (gs_uses_vp)    fn_ref.mesh_prim_attrs.push_back({OutputKind::ViewportArrayIndex, 0u, 0u, false, {}, "uint", "vp"});
  if (gs_cull_n > 0u) fn_ref.mesh_prim_attrs.push_back({OutputKind::PrimitiveCulled, 0u, 0u, false, {}, "bool", "cull"});
  uint32_t tg_gcull_id = (gs_cull_n > 0u) ? mmod.add_tg_global("_tg_gcull", max_v * 32u, 4u) : UINT32_MAX;

  LowerCtx gc(mmod, gopt);
  gc.fn = mfn; gc.mesh_obj_param = mesh_p; gc.embed_mode = true;
  gc.gs_out_topo = gs_l.gs_out_topo; gc.gs_poly_point = gs_poly_pt; gc.gs_max_verts = max_v; gc.gs_out_attr_order = std::move(attr_order);
  gc.gs_cull_count = gs_cull_n; gc.gs_raster_stream = raster_stream;
  gc.b_ptr = bs_mem::make_unique<Builder>(mmod, mfn);
  Builder &b = *gc.b_ptr;
  if (tg_gcull_id != UINT32_MAX) gc.gs_cull_tg_ptr = b.addr_of_tg(tg_gcull_id);
  ValueId pay_i8 = b.cast(Op::BitCast, b.param(pay_p), mmod.ty_ptr(mmod.ty_i8(), 6u));
  gc.override_prim_id = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(0), mmod.ty_i32(), 4u);
  gc.gs_y_sign        = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(4), mmod.ty_float(), 4u);
  gc.gs_db_off        = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(12), mmod.ty_float(), 4u);
  gc.override_inv_id  = b.extract_elt(b.param(tgid_p), 0u);
  gc.embed_in = {b.gep(mmod.ty_i8(), pay_i8, {mmod.c_i32(xfb.active ? 32 : 16)}), 6u, cp_lay.total_bytes,
                 cp_lay.pos_off, cp_lay.psize_off, cp_lay.clip_off, cp_lay.cull_off, cp_lay.loc_off};
  init_embedded_stage_ctx(gs_l, gc, planner, gs_plan, true);
  gc.gs_vtx_cnt_alloca   = b.alloca_entry(mmod.ty_i32(), 4u); b.store(gc.gs_vtx_cnt_alloca, mmod.c_i32(0), 4u);
  gc.gs_prim_cnt_alloca  = b.alloca_entry(mmod.ty_i32(), 4u); b.store(gc.gs_prim_cnt_alloca, mmod.c_i32(0), 4u);
  gc.gs_strip_len_alloca = b.alloca_entry(mmod.ty_i32(), 4u); b.store(gc.gs_strip_len_alloca, mmod.c_i32(0), 4u);
  if (gs_uses_layer) { gc.embed_out_layer_alloca = b.alloca_entry(mmod.ty_i32(), 4u); b.store(gc.embed_out_layer_alloca, mmod.c_i32(0), 4u); }
  if (gs_uses_vp)    { gc.embed_out_vp_alloca    = b.alloca_entry(mmod.ty_i32(), 4u); b.store(gc.embed_out_vp_alloca,    mmod.c_i32(0), 4u); }
  ValueId xfb_flags{}, ctrl_addr{};
  XfbGsState xfb_state;
  if (xfb.active) {
    setup_real_gs_xfb(gs_l, mmod, b, pay_i8, gs_pos, gs_end, invocs, xfb, gc, xfb_flags, ctrl_addr, xfb_state);
  }
  BlockId gs_bb = b.new_block(), gs_ret_bb = b.new_block(), exit_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, b.param(tid_p), mmod.c_i32(0)), gs_bb, exit_bb);
  b.set_block(gs_bb);
  gc.embed_ret_bb = gs_ret_bb;
  if (!gs_l.lower_embedded_body(gc, gs_pos, gs_end)) return set_geom_fail(fi, "gs_body", &gs_l, 0u, __LINE__);
  b.set_block(gs_ret_bb);
  b.mesh_set_prim_count(b.param(mesh_p), emit_xfb_raster_prim_count(mmod, b, b.load(gc.gs_prim_cnt_alloca, 4u), xfb.active, xfb_flags));
  b.br(exit_bb);
  b.set_block(exit_bb); b.ret_void();
  return true;
}

/* ============================================================================
 * Wave 5C: Neutral Geometry Shader & Synthetic VS Lowering (obj_vk + mesh_vk)
 * ============================================================================ */
bool lower_gs_modules(const GsCompileIn &in, Module &omod, Module &mmod,
                      GsCompileOut &out, StageFailInfo *fail_info) {
  const bool is_synth = (in.synth_vs_mode != P_VK_KIT_SPIRV_SYNTH_VS_NONE);
  if (!in.vs_words || in.vs_wc < 6u || (!is_synth && (!in.gs_words || in.gs_wc < 6u))) {
    return set_geom_fail(fail_info, "gs_args", nullptr, 0u, __LINE__);
  }

  LowerOpts vopt;
  vopt.stage = 0u; vopt.flip_y = false; vopt.spec_count = in.vs_spec_count; vopt.specs = in.vs_specs;
  vopt.spv_entry_name = in.vs_spv_entry; vopt.robust_flags = in.vs_robust_flags;
  vopt.pull_vtx = in.pull_vtx; vopt.bind_map_count = in.bind_map_count; vopt.bind_map = in.bind_map;
  vopt.argbuf_set_mask = in.argbuf_set_mask; vopt.opt_level = in.opt_level; vopt.multiview = in.multiview; vopt.shader_vt = in.shader_vt;

  LowerOpts gopt;
  gopt.stage = 7u; gopt.flip_y = in.flip_y; gopt.spec_count = in.gs_spec_count; gopt.specs = in.gs_specs;
  gopt.spv_entry_name = in.gs_spv_entry; gopt.robust_flags = in.gs_robust_flags;
  gopt.bind_map_count = in.bind_map_count; gopt.bind_map = in.bind_map;
  gopt.argbuf_set_mask = in.argbuf_set_mask; gopt.opt_level = in.opt_level; gopt.multiview = in.multiview; gopt.shader_vt = in.shader_vt;

  SpvLowerer vs_l, gs_l;
  if (!vs_l.parse(in.vs_words, in.vs_wc, vopt)) return set_geom_fail(fail_info, "gs_vs_parse", &vs_l, 0u, __LINE__);
  uint32_t vs_pos = 0u, vs_end = 0u, gs_pos = 0u, gs_end = 0u;
  if (!vs_l.locate_entry_span(vs_pos, vs_end)) return set_geom_fail(fail_info, "gs_vs_entry", nullptr, 0u, __LINE__);
  if (!is_synth) {
    if (!gs_l.parse(in.gs_words, in.gs_wc, gopt)) return set_geom_fail(fail_info, "gs_parse", &gs_l, 0u, __LINE__);
    if (!gs_l.locate_entry_span(gs_pos, gs_end)) return set_geom_fail(fail_info, "gs_entry", nullptr, 0u, __LINE__);
  }

  const SynthVsSpec &sspec = lookup_synth_vs_spec(in.synth_vs_mode, in.synth_vs_topo);
  const bool     gs_poly_pt = (!is_synth && in.poly_point && gs_l.gs_out_topo == 0u);
  const uint32_t in_verts = is_synth ? (uint32_t)sspec.in_verts : std::clamp(gs_l.gs_in_verts, 1u, 6u);
  const uint32_t invocs   = is_synth ? 1u : std::clamp(gs_l.gs_invocations, 1u, 32u);
  const uint32_t out_topo = is_synth ? (uint32_t)sspec.out_topo : (gs_poly_pt ? 2u : gs_l.gs_out_topo);
  const uint32_t max_v    = is_synth ? (uint32_t)sspec.max_verts : std::clamp(gs_l.mesh_max_verts, 1u, 256u);
  const uint32_t max_p    = is_synth ? (uint32_t)sspec.max_prims
                                     : std::clamp((out_topo == 0u) ? ((max_v >= 3u) ? (max_v - 2u) : 1u)
                                                : (out_topo == 1u) ? ((max_v >= 2u) ? (max_v - 1u) : 1u) : max_v,
                                                  1u, 512u);

  EmbedIoLayout cp_lay = is_synth ? build_embed_io_layout(vs_l, kScOutput, false, true)
                                  : build_embed_io_layout(gs_l, kScInput, false, true);
  XfbLayout xfb = is_synth ? build_xfb_layout(vs_l) : build_xfb_layout(gs_l);
  uint32_t pay_bytes = ((xfb.active ? 32u : 16u) + in_verts * cp_lay.total_bytes + 15u) & ~15u;
  if (pay_bytes < 64u) pay_bytes = 64u;
  if (pay_bytes > 16384u) return set_geom_fail(fail_info, "gs_payload_oob", nullptr, 0u, __LINE__);

  if (!build_gs_obj_mod(vs_l, vopt, vs_pos, vs_end, in_verts, invocs, cp_lay, pay_bytes, xfb.active, omod, fail_info)) return false;
  bool mok = is_synth ? build_synth_vs_mesh_mod(vs_l, sspec, cp_lay, xfb, pay_bytes, mmod)
                      : build_real_gs_mesh_mod(gs_l, gopt, gs_pos, gs_end, invocs, max_v, max_p, gs_poly_pt, cp_lay, xfb, in.rasterization_stream, pay_bytes, mmod, fail_info);
  if (!mok) return false;

  out.payload_bytes     = pay_bytes;
  out.max_obj_threads   = in_verts;
  out.max_mesh_threads  = 1u;
  out.max_mesh_grid_tgs = invocs;
  out.in_verts          = in_verts;
  out.max_out_verts     = max_v;
  out.out_topology      = out_topo;
  out.obj_ssa_tag       = "gs_obj_verify_ssa";
  out.obj_fin_tag       = "gs_obj_verify";
  out.mesh_ssa_tag      = is_synth ? "sv_mesh_verify_ssa" : "gs_mesh_verify_ssa";
  out.mesh_fin_tag      = is_synth ? "sv_mesh_verify"     : "gs_mesh_verify";
  return true;
}

}  // namespace forge_air
