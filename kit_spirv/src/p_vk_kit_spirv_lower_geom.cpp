/*
 * Blacksmith/smelter/src/smelter_spv_lower_geom.cpp
 * Layer 1b: Wave 5B native TaskEXT/MeshEXT lowering & Wave 5C embedded-stage
 * BuiltIn/AccessChain/OutputStore/EmitVertex/EndPrimitive instruction lowering.
 * Strictly acyclic Layer 1b leaf: calls only Layer 0/1a/1b (never Layer 1c/2).
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv_xfb.hpp"

namespace forge_air {

bs_mem::Str air_mesh_data_suffix(const Module &mod, TypeId ty) {
  if (!ty.valid() || ty.id >= mod.types.size()) return {};
  const Type &t = mod.types[ty.id];
  uint32_t vc = 0u;
  const Type *et = &t;
  if (t.kind == TypeKind::Vector) {
    vc = t.bits_or_count;
    if (!t.elem.valid() || t.elem.id >= mod.types.size()) return {};
    et = &mod.types[t.elem.id];
  }
  bs_mem::Str base;
  if (et->kind == TypeKind::Float) base = "f32";
  else if (et->kind == TypeKind::Half) base = "f16";
  else if (et->kind == TypeKind::Int) {
    if (et->bits_or_count == 8u) base = "i8";
    else if (et->bits_or_count == 16u) base = "i16";
    else if (et->bits_or_count == 32u) base = "i32";
    else return {};
  } else {
    return {};
  }
  return vc ? ("v" + bs_mem::to_str(vc) + base) : base;
}

static void collect_leaf_byte_offsets(const SpvLowerer &spv, uint32_t tid, uint32_t base_off,
                                      bs_mem::Vec<uint32_t> &offs) {
  if (tid >= spv.id_bound) return;
  const SType &t = spv.types[tid];
  if (t.kind == STypeKind::Struct) {
    for (uint32_t m = 0u; m < (uint32_t)t.members.size(); m++) {
      collect_leaf_byte_offsets(spv, t.members[m], base_off + spv.struct_member_offset(tid, m), offs);
    }
    return;
  }
  if (t.kind == STypeKind::Array || t.kind == STypeKind::Mat) {
    uint32_t st = (t.kind == STypeKind::Array && t.array_stride) ? t.array_stride
                                                                 : spv.natural_layout_size(t.elem);
    for (uint32_t i = 0u; i < t.count; i++) {
      collect_leaf_byte_offsets(spv, t.elem, base_off + i * st, offs);
    }
    return;
  }
  offs.push_back(base_off);
}

void collect_embed_mesh_vtx_attrs(const SpvLowerer &spv, const char *arg_pfx,
                                  bs_mem::Vec<OutputMeta> &mesh_vtx_attrs,
                                  bs_mem::Vec<LowerCtx::EmbedMeshAttr> &out_attrs,
                                  uint32_t raster_stream, bool filter_stream) {
  struct PendingLeaf {
    IoLeafSlot slot;
    uint32_t   var_id;
    uint32_t   byte_off;
    bool       is_agg;
  };
  bs_mem::Vec<PendingLeaf> items;
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    const SVar &v = spv.vars[vid];
    if (!v.valid || v.sc != kScOutput || v.is_patch || !spv.has_user_io_struct_loc(vid)) continue;
    if (spv.has_multi_entry && !spv.entry_iface.count(vid)) continue;
    if (filter_stream && spv_var_output_stream(spv, vid) != raster_stream) continue;
    bs_mem::Vec<IoLeafSlot> leaves;
    if (!spv.flatten_io_slots(v.val_type_id, v.location, v.component,
                              v.flat, v.nopersp, v.centroid, leaves, v.sample)) continue;
    const STypeKind vk = spv.types[v.val_type_id].kind;
    const bool is_agg = (vk == STypeKind::Mat || vk == STypeKind::Array || vk == STypeKind::Struct);
    bs_mem::Vec<uint32_t> offs;
    collect_leaf_byte_offsets(spv, v.val_type_id, 0u, offs);
    if (offs.size() != leaves.size()) continue;
    for (size_t i = 0u; i < leaves.size(); i++) {
      items.push_back({leaves[i], vid, offs[i], is_agg});
    }
  }
  bs_mem::sort(items.begin(), items.end(), [](const PendingLeaf &a, const PendingLeaf &b) {
    if (a.slot.location != b.slot.location) return a.slot.location < b.slot.location;
    return a.slot.component < b.slot.component;
  });
  uint32_t aidx = 0u;
  auto push_mesh_vtx = [&](int32_t loc, uint32_t comp, bs_mem::Str tname) -> uint32_t {
    OutputMeta vom;
    vom.kind = OutputKind::MeshVertexData;
    vom.index = aidx;
    bs_mem::Str lsuf = comp ? (bs_mem::to_str(loc) + "_" + bs_mem::to_str(comp)) : bs_mem::to_str(loc);
    vom.semantic  = "user(locn" + lsuf + ")";
    vom.type_name = std::move(tname);
    vom.arg_name  = bs_mem::Str(arg_pfx) + lsuf;
    mesh_vtx_attrs.push_back(vom);
    return aidx++;
  };
  for (const PendingLeaf &it : items) {
    uint32_t i64n = spv.io_i64_lanes(it.slot.elem_tid);
    uint32_t idx0 = push_mesh_vtx(it.slot.location, it.slot.component,
                                  i64n ? ((i64n == 1u) ? "uint2" : "uint4") : spv.msl_type_str(it.slot.elem_tid));
    uint32_t idx1 = (i64n > 2u) ? push_mesh_vtx(it.slot.location + 1, 0u, (i64n == 3u) ? "uint2" : "uint4") : UINT32_MAX;
    out_attrs.push_back({it.var_id, idx0, it.slot.elem_tid, it.byte_off, it.is_agg, 0u,
                         it.slot.location, it.slot.component, idx1});
  }
  auto push_dist_v = [&](uint32_t count, uint8_t ch0, const char *s0, const char *a0,
                         uint8_t ch1, const char *s1, const char *a1) {
    if (count == 0u) return;
    auto push_one = [&](uint8_t chunk, uint32_t base_k, const char *sem, const char *anm) {
      OutputMeta vom; vom.kind = OutputKind::MeshVertexData; vom.index = aidx;
      vom.semantic = sem; vom.type_name = "float4"; vom.arg_name = anm;
      mesh_vtx_attrs.push_back(vom);
      out_attrs.push_back({0u, aidx++, count, base_k, false, chunk});
    };
    push_one(ch0, 0u, s0, a0);
    if (count > 4u) push_one(ch1, 4u, s1, a1);
  };
  uint32_t clip_n = spv.scan_dist_builtin_count(kScOutput, kBiClipDistance);
  if (clip_n > 0u) {
    OutputMeta cdm; cdm.kind = OutputKind::ClipDistance; cdm.index = clip_n;
    cdm.type_name = "float"; cdm.arg_name = "clip";
    mesh_vtx_attrs.push_back(cdm);
    push_dist_v(clip_n, 1u, "user(clip0)", "clip_v0", 2u, "user(clip1)", "clip_v1");
  }
  uint32_t cull_n = spv.scan_dist_builtin_count(kScOutput, kBiCullDistance);
  push_dist_v(cull_n, 3u, "user(cull0)", "cull_v0", 4u, "user(cull1)", "cull_v1");
}

static ValueId load_embed_mem_leaf(const SpvLowerer &spv, Module &mod, Builder &b,
                                   ValueId base_ptr, uint32_t addrspace, ValueId off_b, uint32_t tid) {
  const SType &t = spv.types[tid];
  TypeId mt = spv.to_mir_type(mod, tid);
  if (!mt.valid()) return {};
  if (t.kind == STypeKind::Bool) {
    return b.icmp(ICmpPred::Ne, emit_buf_load(mod, b, base_ptr, addrspace, off_b, mod.ty_i32(), 4u), mod.c_i32(0));
  }
  if (t.kind == STypeKind::Vec && t.elem < spv.id_bound && spv.types[t.elem].kind == STypeKind::Bool) {
    ValueId v = mod.c_undef(mt);
    for (uint32_t k = 0u; k < t.count; k++) {
      ValueId ko = k ? b.binop(Op::Add, off_b, mod.c_i32((int32_t)(k * 4u))) : off_b;
      ValueId raw = emit_buf_load(mod, b, base_ptr, addrspace, ko, mod.ty_i32(), 4u);
      v = b.insert_elt(v, b.icmp(ICmpPred::Ne, raw, mod.c_i32(0)), k);
    }
    return v;
  }
  if (t.kind == STypeKind::Vec && t.count == 3u) {
    TypeId emt = spv.to_mir_type(mod, t.elem);
    uint32_t eb = spv.type_byte_size(t.elem), al = spv.elem_align_of(t.elem);
    ValueId v = mod.c_undef(mt);
    for (uint32_t k = 0u; k < 3u; k++) {
      ValueId ko = k ? b.binop(Op::Add, off_b, mod.c_i32((int32_t)(k * eb))) : off_b;
      v = b.insert_elt(v, emit_buf_load(mod, b, base_ptr, addrspace, ko, emt, al), k);
    }
    return v;
  }
  return emit_buf_load(mod, b, base_ptr, addrspace, off_b, mt, spv.elem_align_of(tid));
}

static void store_embed_mem_leaf(const SpvLowerer &spv, Module &mod, Builder &b,
                                 ValueId base_ptr, uint32_t addrspace, ValueId off_b,
                                 uint32_t tid, ValueId val) {
  const SType &t = spv.types[tid];
  if (t.kind == STypeKind::Bool) {
    emit_buf_store(mod, b, base_ptr, addrspace, off_b, b.cast(Op::ZExt, val, mod.ty_i32()), 4u);
    return;
  }
  if (t.kind == STypeKind::Vec && t.elem < spv.id_bound && spv.types[t.elem].kind == STypeKind::Bool) {
    for (uint32_t k = 0u; k < t.count; k++) {
      ValueId ko = k ? b.binop(Op::Add, off_b, mod.c_i32((int32_t)(k * 4u))) : off_b;
      emit_buf_store(mod, b, base_ptr, addrspace, ko, b.cast(Op::ZExt, b.extract_elt(val, k), mod.ty_i32()), 4u);
    }
    return;
  }
  if (t.kind == STypeKind::Vec && t.count == 3u) {
    uint32_t eb = spv.type_byte_size(t.elem), al = spv.elem_align_of(t.elem);
    for (uint32_t k = 0u; k < 3u; k++) {
      ValueId ko = k ? b.binop(Op::Add, off_b, mod.c_i32((int32_t)(k * eb))) : off_b;
      emit_buf_store(mod, b, base_ptr, addrspace, ko, b.extract_elt(val, k), al);
    }
    return;
  }
  emit_buf_store(mod, b, base_ptr, addrspace, off_b, val, spv.elem_align_of(tid));
}

static ValueId load_embed_agg_leaf(const SpvLowerer &spv, Module &mod, Builder &b,
                                   ValueId base_ptr, uint32_t off_b, uint32_t tid) {
  return load_embed_mem_leaf(spv, mod, b, base_ptr, 0u, mod.c_i32((int32_t)off_b), tid);
}

void scan_stage_out_vp_layer(const SpvLowerer &spv, bool &out_layer, bool &out_vp) {
  out_layer = false; out_vp = false;
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    const SVar &v = spv.vars[vid];
    if (!v.valid || v.sc != kScOutput) continue;
    if (spv.has_multi_entry && !spv.entry_iface.count(vid)) continue;
    if (v.builtin == (int32_t)kBiLayer) out_layer = true;
    else if (v.builtin == (int32_t)kBiViewportIndex) out_vp = true;
    else if (v.val_type_id < spv.id_bound && spv.types[v.val_type_id].kind == STypeKind::Struct) {
      const SType &st = spv.types[v.val_type_id];
      for (int32_t bi : st.member_bi) {
        if (bi == (int32_t)kBiLayer) out_layer = true;
        else if (bi == (int32_t)kBiViewportIndex) out_vp = true;
      }
    }
  }
}

void emit_embed_mesh_vtx_attrs(const SpvLowerer &spv, LowerCtx &c, ValueId mesh, ValueId vidx,
                               const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &attrs) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  for (const LowerCtx::EmbedMeshAttr &a : attrs) {
    if (a.clip_chunk != 0u) {
      bool is_clip = (a.clip_chunk <= 2u);
      uint32_t agg_id = is_clip ? c.clip_out_agg_id : c.cull_out_agg_id;
      if (agg_id == UINT32_MAX || agg_id >= c.agg_allocas.size()) continue;
      const auto &slots = c.agg_allocas[agg_id];
      ValueId vec = mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f);
      for (uint32_t j = 0u; j < 4u; j++) {
        uint32_t k = a.byte_off + j;
        if (k >= slots.size()) break;
        ValueId fv = b.load(slots[k], 4u);
        if (is_clip) b.mesh_set_clip_distance(mesh, mod.c_i32((int32_t)k), vidx, fv);
        vec = b.insert_elt(vec, fv, j);
      }
      b.mesh_set_vtx_data("v4f32", mesh, a.attr_idx, vidx, vec);
      continue;
    }
    ValueId av;
    if (a.is_agg) {
      if (a.var_id >= c.vals.size() || !c.vals[a.var_id].base_ptr_val.valid()) continue;
      av = load_embed_agg_leaf(spv, mod, b, c.vals[a.var_id].base_ptr_val, a.byte_off, a.spv_tid);
    } else {
      auto ait = c.embed_out_var_allocas.find(a.var_id);
      if (ait == c.embed_out_var_allocas.end()) continue;
      av = b.load(ait->second, 4u);
    }
    if (!av.valid()) continue;
    uint32_t i64n = spv.io_i64_lanes(a.spv_tid);
    if (i64n > 0u) {
      ValueId lo, hi;
      spv.pack_i64_io_val(mod, b, av, i64n, lo, hi);
      b.mesh_set_vtx_data((i64n == 1u) ? "v2i32" : "v4i32", mesh, a.attr_idx, vidx, lo);
      if (hi.valid() && a.attr_idx_hi != UINT32_MAX) {
        b.mesh_set_vtx_data((i64n == 3u) ? "v2i32" : "v4i32", mesh, a.attr_idx_hi, vidx, hi);
      }
    } else {
      bs_mem::Str sfx = air_mesh_data_suffix(mod, mod.value_type(av));
      if (!sfx.empty()) b.mesh_set_vtx_data(sfx, mesh, a.attr_idx, vidx, av);
    }
  }
}

void SpvLowerer::scan_mesh_builtin_outputs(uint32_t fn_pos, uint32_t fn_end, MeshBuiltinUsage &out) const {
  out.clip_count = scan_dist_builtin_count(kScOutput, kBiClipDistance);
  out.cull_count = scan_dist_builtin_count(kScOutput, kBiCullDistance);
  bs_mem::Vec<uint8_t> fn_vis(id_bound, 0u);
  bs_mem::Set<uint32_t> pos_ptrs;
  bs_mem::Map<uint32_t, uint32_t> blk_ptrs;
  bs_mem::Vec<std::pair<uint32_t, uint32_t>> spans;
  spans.push_back({fn_pos, fn_end});
  if (entry_fn_id < id_bound) fn_vis[entry_fn_id] = 1u;

  for (size_t si = 0u; si < spans.size(); si++) {
    SpvCursor cur;
    if (!spv_cursor_init_range(&cur, words, spans[si].first, spans[si].second)) continue;
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      if (ins.op == OpFunctionCall && ins.len >= 4u) {
        uint32_t callee = words[ins.pos + 3u];
        if (callee < id_bound && !fn_vis[callee]) {
          auto hit = helper_funcs.find(callee);
          if (hit != helper_funcs.end() && hit->second.end_pos > hit->second.body_pos) {
            fn_vis[callee] = 1u;
            spans.push_back({hit->second.body_pos, hit->second.end_pos});
          }
        }
      } else if ((ins.op == OpAccessChain || ins.op == OpInBoundsAccessChain) && ins.len >= 5u) {
        uint32_t rid = words[ins.pos + 2u], bid = words[ins.pos + 3u];
        if (pos_ptrs.count(bid)) { out.pos_comp = true; continue; }
        int32_t bi = -1;
        uint32_t comp_min_len = 6u;
        auto bpit = blk_ptrs.find(bid);
        if (bpit != blk_ptrs.end()) {
          uint32_t mid_id = words[ins.pos + 4u];
          if (mid_id < id_bound && consts[mid_id].valid && consts[mid_id].raw_u32 < types[bpit->second].member_bi.size()) {
            bi = types[bpit->second].member_bi[consts[mid_id].raw_u32];
          }
        } else {
          if (bid >= id_bound || !vars[bid].valid || vars[bid].sc != kScOutput) continue;
          uint32_t vt = vars[bid].val_type_id;
          if (vt >= id_bound || types[vt].kind != STypeKind::Array) continue;
          bi = vars[bid].builtin;
          if (bi < 0) {
            uint32_t et = types[vt].elem;
            if (et >= id_bound || types[et].kind != STypeKind::Struct) continue;
            if (ins.len < 6u) { blk_ptrs[rid] = et; continue; }
            uint32_t mid_id = words[ins.pos + 5u];
            if (mid_id >= id_bound || !consts[mid_id].valid) continue;
            uint32_t m = consts[mid_id].raw_u32;
            if (m >= types[et].member_bi.size()) continue;
            bi = types[et].member_bi[m];
            comp_min_len = 7u;
          }
        }
        switch (bi) {
          case (int32_t)kBiPosition:
            if (ins.len >= comp_min_len) out.pos_comp = true; else pos_ptrs.insert(rid);
            break;
          case (int32_t)kBiPointSize:        out.psize   = true; break;
          case (int32_t)kBiLayer:            out.layer   = true; break;
          case (int32_t)kBiViewportIndex:    out.vp      = true; break;
          case (int32_t)kBiCullPrimitiveEXT: out.cull    = true; break;
          case (int32_t)kBiPrimitiveId:      out.prim_id = true; break;
          default: break;
        }
      }
    }
  }
}

template <typename Fn>
static void emit_mesh_prim_broadcast(Module &mod, Builder &b, bool poly_pt, ValueId idx, Fn &&fn) {
  if (!poly_pt) { fn(idx); return; }
  ValueId base = b.binop(Op::Mul, idx, mod.c_i32(3));
  for (int32_t k = 0; k < 3; k++) fn(k ? b.binop(Op::Add, base, mod.c_i32(k)) : base);
}

static void emit_mesh_prim_spill_store(const SpvLowerer &spv, LowerCtx &c, ValueId mesh,
                                       uint32_t attr_i, ValueId idx, ValueId val) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId tg = b.param(c.wgid_param), nw = b.param(c.nwg_param);
  ValueId lin = b.binop(Op::Add, b.binop(Op::Mul, b.extract_elt(tg, 2u), b.extract_elt(nw, 1u)), b.extract_elt(tg, 1u));
  lin = b.binop(Op::Add, b.binop(Op::Mul, lin, b.extract_elt(nw, 0u)), b.extract_elt(tg, 0u));
  uint32_t mp = spv.mesh_max_prims ? spv.mesh_max_prims : 1u;
  ValueId slot = b.binop(Op::And, b.binop(Op::Add, b.binop(Op::Mul, lin, mod.c_i32((int32_t)mp)), idx), mod.c_i32(1023));
  ValueId base = b.binop(Op::Shl, slot, mod.c_i32(8));
  ValueId off = b.binop(Op::Add, base, mod.c_i32((int32_t)((attr_i - c.mesh_prim_spill_first) * 16u)));
  emit_buf_store(mod, b, b.param(c.mesh_ovf_buf_param), 1u, off, val, 4u);
  emit_mesh_prim_broadcast(mod, b, c.opts.poly_point && spv.mesh_topology == 0u, idx,
                           [&](ValueId pi) { b.mesh_set_prim_data("i32", mesh, c.mesh_ovf_idx_attr, pi, slot); });
}

static bool emit_mesh_data_store(const SpvLowerer &spv, LowerCtx &c, bool is_prim, ValueId mesh,
                                 uint32_t base_idx, ValueId idx, const MVal &obj) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const bool poly_pt = (c.opts.poly_point && spv.mesh_topology == 0u);
  auto put = [&](uint32_t attr_i, const bs_mem::Str &sfx, ValueId val) {
    if (is_prim) {
      if (c.mesh_prim_spill_first != UINT32_MAX && attr_i >= c.mesh_prim_spill_first) {
        emit_mesh_prim_spill_store(spv, c, mesh, attr_i, idx, val);
      } else {
        emit_mesh_prim_broadcast(mod, b, poly_pt, idx, [&](ValueId pi) { b.mesh_set_prim_data(sfx, mesh, attr_i, pi, val); });
      }
    } else {
      b.mesh_set_vtx_data(sfx, mesh, attr_i, idx, val);
    }
  };
  auto emit_one = [&](uint32_t &attr_i, uint32_t leaf_tid, ValueId val) -> bool {
    if (!val.valid()) return false;
    uint32_t i64n = spv.io_i64_lanes(leaf_tid);
    if (i64n > 0u) {
      ValueId lo, hi;
      spv.pack_i64_io_val(mod, b, val, i64n, lo, hi);
      put(attr_i++, (i64n == 1u) ? "v2i32" : "v4i32", lo);
      if (hi.valid()) put(attr_i++, (i64n == 3u) ? "v2i32" : "v4i32", hi);
      return true;
    }
    bs_mem::Str sfx = air_mesh_data_suffix(mod, mod.value_type(val));
    if (sfx.empty()) return false;
    put(attr_i++, sfx, val);
    return true;
  };
  uint32_t ai = base_idx;
  if (obj.v.valid()) return emit_one(ai, obj.spv_type, obj.v);
  if (!obj.cols.empty()) {
    bs_mem::Vec<uint32_t> ltids;
    (void)spv.collect_leaf_types(obj.spv_type, ltids);
    for (uint32_t k = 0u; k < (uint32_t)obj.cols.size(); k++) {
      uint32_t ltid = (k < ltids.size()) ? ltids[k] : 0u;
      if (!emit_one(ai, ltid, obj.cols[k])) return false;
    }
    return true;
  }
  return false;
}

static void emit_mesh_pos_store(LowerCtx &c, ValueId mesh, ValueId idx, const MVal &ptr, ValueId val) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (c.mesh_pos_tg_ptr.valid()) {
    ValueId base = b.binop(Op::Shl, idx, mod.c_i32(4));
    if (ptr.ptr_comp >= 0 || ptr.ptr_dyn_comp.valid()) {
      ValueId ci = ptr.ptr_dyn_comp.valid() ? b.coerce_to_i32(ptr.ptr_dyn_comp) : mod.c_i32(ptr.ptr_comp);
      ValueId off = b.binop(Op::Add, base, b.binop(Op::Shl, ci, mod.c_i32(2)));
      emit_buf_store(mod, b, c.mesh_pos_tg_ptr, 3u, off, val, 4u);
    } else {
      emit_buf_store(mod, b, c.mesh_pos_tg_ptr, 3u, base, val, 16u);
    }
    return;
  }
  ValueId pos = val;
  if (c.opts.flip_y) {
    ValueId py = b.extract_elt(pos, 1u);
    pos = b.insert_elt(pos, emit_fneg(mod, b, py), 1u);
  }
  b.mesh_set_position(mesh, idx, pos);
  if (c.mesh_default_psize) b.mesh_set_point_size(mesh, idx, mod.c_float(1.0f));
}

static void emit_mesh_prim_idx_store(LowerCtx &c, ValueId mesh, ValueId idx,
                                     const MVal &ptr, ValueId val, uint32_t count) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId base = (count == 2u) ? b.binop(Op::Shl, idx, mod.c_i32(1))
                               : b.binop(Op::Mul, idx, mod.c_i32((int32_t)count));
  ValueId tg_base = c.mesh_idx_tg_ptr.valid() ? b.binop(Op::Shl, idx, mod.c_i32(2)) : ValueId{};
  if (ptr.ptr_comp >= 0 || ptr.ptr_dyn_comp.valid()) {
    ValueId ci = ptr.ptr_dyn_comp.valid() ? b.coerce_to_i32(ptr.ptr_dyn_comp) : mod.c_i32(ptr.ptr_comp);
    ValueId vi8 = b.coerce_int(val, mod.ty_i8());
    b.mesh_set_index(mesh, b.binop(Op::Add, base, ci), vi8);
    if (tg_base.valid()) {
      emit_buf_store(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, tg_base, ci), vi8, 1u);
      if (c.mesh_line_vflip && count == 2u) emit_buf_store(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, tg_base, mod.c_i32(2)), mod.c_i8(1u), 1u);
    }
    return;
  }
  for (uint32_t k = 0u; k < count; k++) {
    ValueId vi8 = b.coerce_int(b.extract_elt(val, k), mod.ty_i8());
    ValueId ipos = (k == 0u) ? base : b.binop(Op::Add, base, mod.c_i32((int32_t)k));
    b.mesh_set_index(mesh, ipos, vi8);
    if (tg_base.valid()) {
      ValueId tpos = (k == 0u) ? tg_base : b.binop(Op::Add, tg_base, mod.c_i32((int32_t)k));
      emit_buf_store(mod, b, c.mesh_idx_tg_ptr, 3u, tpos, vi8, 1u);
    }
  }
  if (c.mesh_line_vflip && count == 2u && tg_base.valid()) {
    emit_buf_store(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, tg_base, mod.c_i32(2)), mod.c_i8(1u), 1u);
  }
}

static bool emit_mesh_dyn_data_store(const SpvLowerer &spv, LowerCtx &c, bool is_prim, ValueId mesh,
                                     uint32_t var_base, const MVal &ptr, ValueId idx, const MVal &obj) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const uint32_t base = var_base + ptr.local_leaf_off;
  if (!ptr.local_arr_idx.valid() || ptr.local_dyn_count == 0u) {
    return emit_mesh_data_store(spv, c, is_prim, mesh, base, idx, obj);
  }
  const uint32_t stride = ptr.local_dyn_stride ? ptr.local_dyn_stride : 1u;
  ValueId iv = b.coerce_to_i32(ptr.local_arr_idx);
  BlockId done_bb = b.new_block();
  for (uint32_t k = 0u; k < ptr.local_dyn_count; k++) {
    uint32_t off = k * stride;
    BlockId hit_bb = b.new_block();
    BlockId nxt_bb = (k + 1u < ptr.local_dyn_count) ? b.new_block() : done_bb;
    b.cond_br(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)off)), hit_bb, nxt_bb);
    c.add_edge(c.cur_bb, hit_bb); c.add_edge(c.cur_bb, nxt_bb);
    b.set_block(hit_bb); c.cur_bb = hit_bb;
    if (!emit_mesh_data_store(spv, c, is_prim, mesh, base + off, idx, obj)) return false;
    b.br(done_bb); c.add_edge(hit_bb, done_bb);
    if (nxt_bb != done_bb) { b.set_block(nxt_bb); c.cur_bb = nxt_bb; }
  }
  b.set_block(done_bb); c.cur_bb = done_bb;
  return true;
}

static bool emit_mesh_builtin_store(LowerCtx &c, uint8_t mesh_topo, bool poly_pt,
                                    ValueId mesh, ValueId idx, const MVal &ptr, ValueId val) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (ptr.ptr_builtin == (int32_t)kBiPosition) { emit_mesh_pos_store(c, mesh, idx, ptr, val); return true; }
  if (ptr.ptr_builtin == (int32_t)kBiPointSize) {
    if (mesh_topo == 2u || poly_pt) {
      ValueId ps = b.air_binary("air.fmax.f32", val, mod.c_float(1.0f), true);
      b.mesh_set_point_size(mesh, idx, b.air_binary("air.fmin.f32", ps, mod.c_float(511.0f), true));
    }
    return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiPrimitiveTriangleIndicesEXT) { emit_mesh_prim_idx_store(c, mesh, idx, ptr, val, 3u); return true; }
  if (ptr.ptr_builtin == (int32_t)kBiPrimitiveLineIndicesEXT)     { emit_mesh_prim_idx_store(c, mesh, idx, ptr, val, 2u); return true; }
  if (ptr.ptr_builtin == (int32_t)kBiPrimitivePointIndicesEXT) {
    ValueId vi8 = b.coerce_int(val, mod.ty_i8());
    b.mesh_set_index(mesh, idx, vi8);
    if (c.mesh_idx_tg_ptr.valid()) emit_buf_store(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Shl, idx, mod.c_i32(2)), vi8, 1u);
    return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiLayer) {
    emit_mesh_prim_broadcast(mod, b, poly_pt, idx, [&](ValueId pi) { b.mesh_set_layer(mesh, pi, val); }); return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiViewportIndex) {
    emit_mesh_prim_broadcast(mod, b, poly_pt, idx, [&](ValueId pi) { b.mesh_set_viewport(mesh, pi, val); }); return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiCullPrimitiveEXT) {
    if (c.mesh_idx_tg_ptr.valid()) {
      ValueId off = b.binop(Op::Add, b.binop(Op::Shl, idx, mod.c_i32(2)), mod.c_i32(3));
      emit_buf_store(mod, b, c.mesh_idx_tg_ptr, 3u, off, b.coerce_int(val, mod.ty_i8()), 1u);
    } else {
      emit_mesh_prim_broadcast(mod, b, poly_pt, idx, [&](ValueId pi) { b.mesh_set_culled(mesh, pi, val); });
    }
    return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiClipDistance) {
    ValueId ci = ptr.local_arr_idx.valid() ? ptr.local_arr_idx : mod.c_i32((int32_t)ptr.local_leaf_off);
    b.mesh_set_clip_distance(mesh, ci, idx, val); return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiCullDistance) {
    if (c.mesh_cull_tg_ptr.valid()) {
      ValueId ci = ptr.local_arr_idx.valid() ? ptr.local_arr_idx : mod.c_i32((int32_t)ptr.local_leaf_off);
      ValueId off = b.binop(Op::Add, b.binop(Op::Shl, idx, mod.c_i32(5)), b.binop(Op::Shl, ci, mod.c_i32(2)));
      emit_buf_store(mod, b, c.mesh_cull_tg_ptr, 3u, off, val, 4u);
    }
    return true;
  }
  if (ptr.ptr_builtin == (int32_t)kBiPrimitiveId) {
    if (c.mesh_prim_id_attr != UINT32_MAX) {
      ValueId pv = b.coerce_to_i32(val);
      emit_mesh_prim_broadcast(mod, b, poly_pt, idx, [&](ValueId pi) { b.mesh_set_prim_data("i32", mesh, c.mesh_prim_id_attr, pi, pv); });
    }
    return true;
  }
  return false;
}

bool SpvLowerer::lower_mesh_output_store(LowerCtx &c, const MVal &ptr, const MVal &obj) {
  if (c.mesh_obj_param == UINT32_MAX || !ptr.mesh_elem_idx.valid() || !obj.valid) {
    AIR_FAIL("mesh_store_bad", (uint32_t)ptr.ptr_builtin);
  }
  Builder &b = *c.b_ptr;
  ValueId mesh = b.param(c.mesh_obj_param);
  ValueId idx = ptr.mesh_elem_idx;
  if (ptr.ptr_builtin >= 0) {
    if (!obj.v.valid()) AIR_FAIL("mesh_store_bad", (uint32_t)ptr.ptr_builtin);
    if (emit_mesh_builtin_store(c, mesh_topology, c.opts.poly_point && mesh_topology == 0u, mesh, idx, ptr, obj.v)) {
      return true;
    }
  }

  auto vit = c.mesh_vtx_attr_idx.find(ptr.base_var);
  if (vit != c.mesh_vtx_attr_idx.end()) {
    if (!emit_mesh_dyn_data_store(*this, c, false, mesh, vit->second, ptr, idx, obj)) {
      AIR_FAIL("mesh_vtx_ty", ptr.base_var);
    }
    return true;
  }
  auto pit = c.mesh_prim_attr_idx.find(ptr.base_var);
  if (pit != c.mesh_prim_attr_idx.end()) {
    if (!emit_mesh_dyn_data_store(*this, c, true, mesh, pit->second, ptr, idx, obj)) {
      AIR_FAIL("mesh_prim_ty", ptr.base_var);
    }
    return true;
  }
  AIR_FAIL("mesh_out_unknown", ptr.base_var);
}

/* ============================================================================
 * Wave 5C: Embedded Stage BuiltIns, AccessChains, Output Stores & EmitVertex
 * ============================================================================ */
bool SpvLowerer::try_load_embed_builtin(LowerCtx &c, const SVar &sv, const MVal &ptr,
                                        uint32_t res_tid, MVal &out) {
  (void)res_tid;
  Builder &b = *c.b_ptr;
  ValueId base_v;
  if (sv.builtin == (int32_t)kBiVertexIndex && c.override_vid.valid()) base_v = c.override_vid;
  else if ((sv.builtin == (int32_t)kBiInstanceIndex || sv.builtin == (int32_t)kBiInstanceId) && c.override_iid.valid()) base_v = c.override_iid;
  else if (sv.builtin == (int32_t)kBiBaseVertex && c.override_bv.valid()) base_v = c.override_bv;
  else if (sv.builtin == (int32_t)kBiBaseInstance && c.override_bi.valid()) base_v = c.override_bi;
  else if (sv.builtin == (int32_t)kBiInvocationId && c.override_inv_id.valid()) base_v = c.override_inv_id;
  else if (sv.builtin == (int32_t)kBiPrimitiveId && c.override_prim_id.valid()) base_v = c.override_prim_id;
  else if (sv.builtin == (int32_t)kBiPatchVertices && c.override_patch_verts.valid()) base_v = c.override_patch_verts;
  else if (sv.builtin == (int32_t)kBiTessCoord && c.override_tess_coord.valid()) base_v = c.override_tess_coord;
  else return false;
  out.v = extract_vec_elem(c.mod, b, base_v, ptr.ptr_comp, ptr.ptr_dyn_comp);
  out.valid = out.v.valid();
  return true;
}

static uint32_t embed_builtin_field_off(int32_t bi, const EmbedSlotTable &tbl) {
  if (bi == (int32_t)kBiPosition)     return tbl.pos_off;
  if (bi == (int32_t)kBiPointSize)    return tbl.psize_off;
  if (bi == (int32_t)kBiClipDistance) return tbl.clip_off;
  if (bi == (int32_t)kBiCullDistance) return tbl.cull_off;
  return UINT32_MAX;
}

static const EmbedSlotTable *get_embed_io_tbl(const LowerCtx &c, uint8_t kind) {
  if (kind == 1u) return &c.embed_in;
  if (kind == 2u) return &c.embed_out;
  if (kind == 3u) return &c.embed_patch_in;
  if (kind == 4u) return &c.embed_patch_out;
  return nullptr;
}

static bool embed_locs_contiguous(const EmbedSlotTable &tbl, int32_t base_loc, uint32_t count) {
  if (base_loc < 0 || count == 0u) return false;
  auto it0 = tbl.loc_off.find((uint32_t)base_loc);
  if (it0 == tbl.loc_off.end()) return false;
  uint32_t base_off = it0->second;
  for (uint32_t k = 1u; k < count; k++) {
    auto it = tbl.loc_off.find((uint32_t)base_loc + k);
    if (it == tbl.loc_off.end() || it->second != base_off + k * 16u) return false;
  }
  return true;
}

static bool advance_embed_struct_member_loc(const SpvLowerer &spv, uint32_t st_ty, uint32_t m,
                                            int32_t &io_loc, uint32_t &io_comp) {
  const SType &ct = spv.types[st_ty];
  if (m >= ct.members.size()) return false;
  int32_t cur_loc = io_loc;
  uint32_t cur_comp = io_comp;
  for (uint32_t mi = 0u; mi <= m; mi++) {
    if (mi < ct.member_loc.size() && ct.member_loc[mi] >= 0) {
      cur_loc = ct.member_loc[mi];
      cur_comp = (mi < ct.member_comp.size()) ? ct.member_comp[mi] : 0u;
    }
    if (mi == m) break;
    if (cur_loc >= 0) {
      cur_loc += (int32_t)spv.spv_io_loc_count(ct.members[mi]);
      cur_comp = 0u;
    }
  }
  io_loc = cur_loc;
  io_comp = cur_comp;
  return true;
}

bool SpvLowerer::flatten_embed_var_io(uint32_t et, int32_t var_loc, uint32_t var_comp,
                                      bs_mem::Vec<IoLeafSlot> &out_slots,
                                      bs_mem::Vec<uint32_t> *out_leaf_idx) const {
  if (var_loc >= 0) {
    size_t base = out_slots.size();
    if (!flatten_io_slots(et, var_loc, var_comp, false, false, false, out_slots)) return false;
    if (out_leaf_idx) {
      for (size_t i = 0u; i < out_slots.size() - base; i++) out_leaf_idx->push_back((uint32_t)i);
    }
    return true;
  }
  if (et >= id_bound || types[et].kind != STypeKind::Struct) return false;
  const SType &st = types[et];
  int32_t cur_loc = -1;
  uint32_t cur_comp = 0u, leaf_cur = 0u;
  for (size_t m = 0u; m < st.members.size(); m++) {
    uint32_t lc = leaf_count(st.members[m]);
    int32_t bi = (m < st.member_bi.size()) ? st.member_bi[m] : -1;
    if (bi >= 0) { leaf_cur += lc; continue; }
    if (m < st.member_loc.size() && st.member_loc[m] >= 0) {
      cur_loc = st.member_loc[m];
      cur_comp = (m < st.member_comp.size()) ? st.member_comp[m] : 0u;
    }
    if (cur_loc >= 0) {
      size_t before = out_slots.size();
      if (flatten_io_slots(st.members[m], cur_loc, cur_comp, false, false, false, out_slots)) {
        if (out_leaf_idx) {
          for (size_t j = 0u; j < out_slots.size() - before; j++) out_leaf_idx->push_back(leaf_cur + (uint32_t)j);
        }
      }
      cur_loc += (int32_t)spv_io_loc_count(st.members[m]);
      cur_comp = 0u;
    }
    leaf_cur += lc;
  }
  return !out_slots.empty();
}

static ValueId emit_embed_io_leaf_load(const SpvLowerer &spv, LowerCtx &c, const EmbedSlotTable &tbl,
                                       ValueId dyn_off, int32_t loc, uint32_t comp, uint32_t leaf_tid) {
  Module &mod = c.mod;
  TypeId mt = spv.to_mir_type(mod, leaf_tid);
  if (!mt.valid()) return {};
  auto it = (loc >= 0) ? tbl.loc_off.find((uint32_t)loc) : tbl.loc_off.end();
  if (it == tbl.loc_off.end()) return mod.c_zero(mt);
  uint32_t slot_off = it->second + comp * 4u;
  ValueId boff = (slot_off == 0u) ? dyn_off : c.b_ptr->binop(Op::Add, dyn_off, mod.c_i32((int32_t)slot_off));
  return load_embed_mem_leaf(spv, mod, *c.b_ptr, tbl.base_ptr, tbl.addrspace, boff, leaf_tid);
}

static void emit_embed_io_leaf_store(const SpvLowerer &spv, LowerCtx &c, const EmbedSlotTable &tbl,
                                     ValueId dyn_off, int32_t loc, uint32_t comp,
                                     uint32_t leaf_tid, ValueId val) {
  if (!val.valid() || loc < 0) return;
  auto it = tbl.loc_off.find((uint32_t)loc);
  if (it == tbl.loc_off.end()) return;
  uint32_t slot_off = it->second + comp * 4u;
  ValueId boff = (slot_off == 0u) ? dyn_off : c.b_ptr->binop(Op::Add, dyn_off, c.mod.c_i32((int32_t)slot_off));
  store_embed_mem_leaf(spv, c.mod, *c.b_ptr, tbl.base_ptr, tbl.addrspace, boff, leaf_tid, val);
}

static bool load_embed_builtin_mem(const SpvLowerer &spv, LowerCtx &c, const EmbedSlotTable &tbl,
                                   ValueId off_b, uint32_t tid, bs_mem::Vec<ValueId> &dst) {
  const SType &t = spv.types[tid];
  if (t.kind == STypeKind::Array) {
    uint32_t st = t.array_stride ? t.array_stride : spv.natural_layout_size(t.elem);
    for (uint32_t i = 0u; i < t.count; i++) {
      ValueId eo = i ? c.b_ptr->binop(Op::Add, off_b, c.mod.c_i32((int32_t)(i * st))) : off_b;
      if (!load_embed_builtin_mem(spv, c, tbl, eo, t.elem, dst)) return false;
    }
    return true;
  }
  ValueId lv = load_embed_mem_leaf(spv, c.mod, *c.b_ptr, tbl.base_ptr, tbl.addrspace, off_b, tid);
  if (!lv.valid()) return false;
  dst.push_back(lv);
  return true;
}

static void store_embed_builtin_mem(const SpvLowerer &spv, LowerCtx &c, const EmbedSlotTable &tbl,
                                    ValueId off_b, uint32_t tid, const bs_mem::Vec<ValueId> &leaves, size_t &cur) {
  const SType &t = spv.types[tid];
  if (t.kind == STypeKind::Array) {
    uint32_t st = t.array_stride ? t.array_stride : spv.natural_layout_size(t.elem);
    for (uint32_t i = 0u; i < t.count; i++) {
      ValueId eo = i ? c.b_ptr->binop(Op::Add, off_b, c.mod.c_i32((int32_t)(i * st))) : off_b;
      store_embed_builtin_mem(spv, c, tbl, eo, t.elem, leaves, cur);
    }
    return;
  }
  if (cur < leaves.size()) {
    store_embed_mem_leaf(spv, c.mod, *c.b_ptr, tbl.base_ptr, tbl.addrspace, off_b, tid, leaves[cur++]);
  }
}

static bool load_embed_io_block_members(const SpvLowerer &spv, LowerCtx &c, const EmbedSlotTable &tbl,
                                        ValueId dyn_off, uint32_t st_tid, bs_mem::Vec<ValueId> &dst) {
  const SType &st = spv.types[st_tid];
  int32_t cur_loc = -1;
  uint32_t cur_comp = 0u;
  for (size_t m = 0u; m < st.members.size(); m++) {
    int32_t bi = (m < st.member_bi.size()) ? st.member_bi[m] : -1;
    uint32_t boff = embed_builtin_field_off(bi, tbl);
    if (boff != UINT32_MAX) {
      ValueId off = boff ? c.b_ptr->binop(Op::Add, dyn_off, c.mod.c_i32((int32_t)boff)) : dyn_off;
      if (!load_embed_builtin_mem(spv, c, tbl, off, st.members[m], dst)) return false;
      continue;
    }
    if (bi < 0 && m < st.member_loc.size() && st.member_loc[m] >= 0) {
      cur_loc = st.member_loc[m];
      cur_comp = (m < st.member_comp.size()) ? st.member_comp[m] : 0u;
    }
    bs_mem::Vec<IoLeafSlot> leaves;
    if (bi < 0 && cur_loc >= 0 && spv.flatten_io_slots(st.members[m], cur_loc, cur_comp, false, false, false, leaves)) {
      for (const IoLeafSlot &sl : leaves) {
        ValueId lv = emit_embed_io_leaf_load(spv, c, tbl, dyn_off, sl.location, sl.component, sl.elem_tid);
        if (!lv.valid()) return false;
        dst.push_back(lv);
      }
      cur_loc += (int32_t)spv.spv_io_loc_count(st.members[m]);
      cur_comp = 0u;
      continue;
    }
    bs_mem::Vec<uint32_t> ltids;
    if (!spv.collect_leaf_types(st.members[m], ltids)) return false;
    for (uint32_t lt : ltids) {
      TypeId lmt = spv.to_mir_type(c.mod, lt);
      if (!lmt.valid()) return false;
      dst.push_back(c.mod.c_zero(lmt));
    }
  }
  return true;
}

MVal SpvLowerer::load_embed_io_ptr(LowerCtx &c, const MVal &ptr, uint32_t res_tid) {
  MVal out;
  out.spv_type = res_tid;
  const EmbedSlotTable *tbl = get_embed_io_tbl(c, ptr.embed_io_kind);
  if (!tbl || !tbl->base_ptr.valid() || res_tid >= id_bound) return out;
  if (ptr.embed_io_dead) return materialize_undef(c.mod, res_tid, true);
  ValueId dyn_off = ptr.dyn_byte_off.valid() ? ptr.dyn_byte_off : c.mod.c_i32(0);
  const SType &rt = types[res_tid];
  if (rt.kind == STypeKind::Struct || rt.kind == STypeKind::Array || rt.kind == STypeKind::Mat) {
    if (rt.kind == STypeKind::Struct && ptr.embed_io_loc < 0) {
      out.valid = load_embed_io_block_members(*this, c, *tbl, dyn_off, res_tid, out.cols);
      return out;
    }
    bs_mem::Vec<IoLeafSlot> leaves;
    if (!flatten_io_slots(res_tid, ptr.embed_io_loc, ptr.embed_io_comp, false, false, false, leaves)) return out;
    for (const IoLeafSlot &sl : leaves) {
      ValueId lv = emit_embed_io_leaf_load(*this, c, *tbl, dyn_off, sl.location, sl.component, sl.elem_tid);
      if (!lv.valid()) return out;
      out.cols.push_back(lv);
    }
    out.valid = !out.cols.empty();
    return out;
  }
  ValueId lv = emit_embed_io_leaf_load(*this, c, *tbl, dyn_off, ptr.embed_io_loc, ptr.embed_io_comp, res_tid);
  if (!lv.valid()) return out;
  out.v = lv;
  out.valid = true;
  return out;
}

bool SpvLowerer::store_embed_io_ptr(LowerCtx &c, const MVal &ptr, const MVal &obj) {
  if (ptr.embed_io_dead) return true;
  const EmbedSlotTable *tbl = get_embed_io_tbl(c, ptr.embed_io_kind);
  if (!tbl || !tbl->base_ptr.valid()) return false;
  ValueId dyn_off = ptr.dyn_byte_off.valid() ? ptr.dyn_byte_off : c.mod.c_i32(0);
  if (obj.cols.empty()) {
    if (!obj.v.valid()) return false;
    emit_embed_io_leaf_store(*this, c, *tbl, dyn_off, ptr.embed_io_loc, ptr.embed_io_comp, obj.spv_type, obj.v);
    return true;
  }
  bs_mem::Vec<IoLeafSlot> leaves;
  bs_mem::Vec<uint32_t> lidxs;
  if (flatten_embed_var_io(obj.spv_type, ptr.embed_io_loc, ptr.embed_io_comp, leaves, &lidxs)) {
    for (size_t i = 0u; i < leaves.size(); i++) {
      if (lidxs[i] < obj.cols.size()) {
        emit_embed_io_leaf_store(*this, c, *tbl, dyn_off, leaves[i].location, leaves[i].component,
                                 leaves[i].elem_tid, obj.cols[lidxs[i]]);
      }
    }
  }
  if (obj.spv_type < id_bound && types[obj.spv_type].kind == STypeKind::Struct && ptr.embed_io_loc < 0) {
    const SType &st = types[obj.spv_type];
    size_t cur = 0u;
    for (size_t m = 0u; m < st.members.size(); m++) {
      uint32_t lc = leaf_count(st.members[m]);
      int32_t bi = (m < st.member_bi.size()) ? st.member_bi[m] : -1;
      uint32_t boff = embed_builtin_field_off(bi, *tbl);
      if (boff != UINT32_MAX) {
        ValueId off = boff ? c.b_ptr->binop(Op::Add, dyn_off, c.mod.c_i32((int32_t)boff)) : dyn_off;
        size_t mc = cur;
        store_embed_builtin_mem(*this, c, *tbl, off, st.members[m], obj.cols, mc);
      }
      cur += lc;
    }
  }
  return true;
}

bool SpvLowerer::try_load_embed_input_array(LowerCtx &c, const SVar &sv, uint32_t res_tid, MVal &out) {
  if (sv.is_patch || !c.embed_in.base_ptr.valid() || c.embed_in.elem_stride == 0u) return false;
  if (res_tid >= id_bound || types[res_tid].kind != STypeKind::Array) return false;
  const SType &at = types[res_tid];
  if (at.count == 0u || at.count > 32u || at.elem >= id_bound) return false;
  const EmbedSlotTable &tbl = c.embed_in;
  uint32_t bi_off = embed_builtin_field_off(sv.builtin, tbl);
  const bool is_user_or_block = (bi_off == UINT32_MAX) && (sv.location >= 0 || types[at.elem].kind == STypeKind::Struct);
  if (bi_off == UINT32_MAX && !is_user_or_block) return false;

  out.cols.clear();
  for (uint32_t i = 0u; i < at.count; i++) {
    uint32_t cp_base = i * tbl.elem_stride;
    if (bi_off != UINT32_MAX) {
      if (!load_embed_builtin_mem(*this, c, tbl, c.mod.c_i32((int32_t)(cp_base + bi_off)),
                                  at.elem, out.cols)) return false;
      continue;
    }
    MVal cp_ptr;
    cp_ptr.valid = true; cp_ptr.is_ptr = true;
    cp_ptr.embed_io_kind = 1u;
    cp_ptr.embed_io_loc  = sv.location;
    cp_ptr.embed_io_comp = sv.component;
    cp_ptr.base_ptr_val  = tbl.base_ptr;
    cp_ptr.addrspace     = tbl.addrspace;
    cp_ptr.dyn_byte_off  = c.mod.c_i32((int32_t)cp_base);
    MVal elem = load_embed_io_ptr(c, cp_ptr, at.elem);
    if (!elem.valid) return false;
    if (elem.v.valid()) out.cols.push_back(elem.v);
    else for (ValueId lv : elem.cols) out.cols.push_back(lv);
  }
  out.spv_type = res_tid;
  out.valid = !out.cols.empty();
  return out.valid;
}

static bool step_embed_raw_ac(const SpvLowerer &spv, LowerCtx &c, ValueId &off, uint32_t &cur_ty,
                              const uint32_t *idx_ids, uint32_t nidx, uint32_t k) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  for (; k < nidx; k++) {
    uint32_t iid = idx_ids[k];
    if (iid >= spv.id_bound) return false;
    const SType &ct = spv.types[cur_ty];
    if (ct.kind == STypeKind::Struct && spv.consts[iid].valid) {
      uint32_t m = spv.consts[iid].raw_u32;
      if (m >= ct.members.size()) return false;
      uint32_t mo = spv.struct_member_offset(cur_ty, m);
      if (mo > 0u) off = b.binop(Op::Add, off, mod.c_i32((int32_t)mo));
      cur_ty = ct.members[m];
    } else if ((ct.kind == STypeKind::Array || ct.kind == STypeKind::Vec || ct.kind == STypeKind::Mat) &&
               c.vals[iid].valid && c.vals[iid].v.valid()) {
      uint32_t es = (ct.kind == STypeKind::Vec) ? spv.type_byte_size(ct.elem)
                  : (ct.array_stride ? ct.array_stride : spv.natural_layout_size(ct.elem));
      off = b.binop(Op::Add, off, b.binop(Op::Mul, b.coerce_to_i32(c.vals[iid].v), mod.c_i32((int32_t)es)));
      cur_ty = ct.elem;
    } else {
      return false;
    }
  }
  return true;
}

static int resolve_embed_builtin_member(const SpvLowerer &spv, const EmbedSlotTable &tbl, uint32_t st_ty,
                                        uint32_t m, uint32_t nidx, uint32_t &k,
                                        MVal &dst, uint32_t &cur_ty, uint32_t &out_boff) {
  const SType &st = spv.types[st_ty];
  int32_t bi = (m < st.member_bi.size()) ? st.member_bi[m] : -1;
  if (bi < 0) return -1;
  uint32_t boff = embed_builtin_field_off(bi, tbl);
  if (boff == UINT32_MAX) {
    dst.ptr_builtin = bi;
    dst.embed_io_kind = 0u;
    dst.base_ptr_val = ValueId{};
    cur_ty = st.members[m];
    for (k++; k < nidx; k++) if (spv.types[cur_ty].kind == STypeKind::Array) cur_ty = spv.types[cur_ty].elem;
    return 1;
  }
  out_boff = boff;
  cur_ty = st.members[m];
  k++;
  return 0;
}

static bool step_embed_io_ac(const SpvLowerer &spv, LowerCtx &c, const EmbedSlotTable &tbl,
                             MVal &dst, ValueId &off, uint32_t &cur_ty,
                             const uint32_t *idx_ids, uint32_t nidx, uint32_t k) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  for (; k < nidx; k++) {
    uint32_t iid = idx_ids[k];
    if (iid >= spv.id_bound) return false;
    const SType &ct = spv.types[cur_ty];
    if (ct.kind == STypeKind::Struct && spv.consts[iid].valid) {
      uint32_t m = spv.consts[iid].raw_u32;
      if (m >= ct.members.size()) return false;
      uint32_t boff = 0u;
      int brc = resolve_embed_builtin_member(spv, tbl, cur_ty, m, nidx, k, dst, cur_ty, boff);
      if (brc > 0) return true;
      if (brc == 0) {
        dst.embed_io_kind = 0u;
        if (boff > 0u) off = b.binop(Op::Add, off, mod.c_i32((int32_t)boff));
        return step_embed_raw_ac(spv, c, off, cur_ty, idx_ids, nidx, k);
      }
      if (!advance_embed_struct_member_loc(spv, cur_ty, m, dst.embed_io_loc, dst.embed_io_comp)) return false;
      cur_ty = ct.members[m];
    } else if ((ct.kind == STypeKind::Array || ct.kind == STypeKind::Mat) &&
               c.vals[iid].valid && c.vals[iid].v.valid()) {
      uint32_t step_locs = spv.spv_io_loc_count(ct.elem);
      if (step_locs == 0u) return false;
      if (ct.kind == STypeKind::Mat) dst.embed_io_comp = 0u;
      if (spv.consts[iid].valid) {
        dst.embed_io_loc += (int32_t)(spv.consts[iid].raw_u32 * step_locs);
      } else {
        uint32_t total_locs = ct.count * step_locs;
        if (ct.count > 0u && !embed_locs_contiguous(tbl, dst.embed_io_loc, total_locs)) {
          bool any = false;
          for (uint32_t j = 0u; j < total_locs; j++) {
            if (tbl.loc_off.count((uint32_t)dst.embed_io_loc + j)) { any = true; break; }
          }
          if (!any) dst.embed_io_dead = true;
        }
        ValueId iv = b.coerce_to_i32(c.vals[iid].v);
        if (ct.count > 0u) {
          ValueId hi = mod.c_i32((int32_t)(ct.count - 1u));
          iv = b.select(b.icmp(ICmpPred::UGt, iv, hi), hi, iv);
        }
        off = b.binop(Op::Add, off, b.binop(Op::Mul, iv, mod.c_i32((int32_t)(step_locs * 16u))));
      }
      cur_ty = ct.elem;
    } else if (ct.kind == STypeKind::Vec && c.vals[iid].valid && c.vals[iid].v.valid()) {
      uint32_t eb = spv.type_byte_size(ct.elem);
      off = b.binop(Op::Add, off, b.binop(Op::Mul, b.coerce_to_i32(c.vals[iid].v), mod.c_i32((int32_t)eb)));
      cur_ty = ct.elem;
    } else {
      return false;
    }
  }
  return true;
}

bool SpvLowerer::try_embed_access_chain(LowerCtx &c, MVal &dst, uint32_t &cur_ty,
                                        const uint32_t *idx_ids, uint32_t nidx) {
  if (dst.embed_io_kind != 0u) {
    const EmbedSlotTable *tbl = get_embed_io_tbl(c, dst.embed_io_kind);
    if (!tbl || !tbl->base_ptr.valid()) return false;
    ValueId off = dst.dyn_byte_off.valid() ? dst.dyn_byte_off : c.mod.c_i32(0);
    if (!step_embed_io_ac(*this, c, *tbl, dst, off, cur_ty, idx_ids, nidx, 0u)) return false;
    if (dst.embed_io_kind == 0u && dst.ptr_builtin >= 0 && !dst.base_ptr_val.valid()) return true;
    dst.base_ptr_val = tbl->base_ptr;
    dst.addrspace = tbl->addrspace;
    dst.dyn_byte_off = off;
    return true;
  }
  if (dst.base_ptr_val.valid() || dst.alloca_ptr.valid() || dst.base_var >= id_bound) return false;
  const SVar &sv = vars[dst.base_var];
  if (!sv.valid || (sv.sc != kScInput && sv.sc != kScOutput) || sv.is_patch) return false;
  const EmbedSlotTable &tbl = (sv.sc == kScInput) ? c.embed_in : c.embed_out;
  if (!tbl.base_ptr.valid() || tbl.elem_stride == 0u || nidx == 0u) return false;
  if (types[cur_ty].kind != STypeKind::Array) return false;

  uint32_t i0 = idx_ids[0];
  if (i0 >= id_bound || !c.vals[i0].valid || !c.vals[i0].v.valid()) return false;
  Builder &b = *c.b_ptr;
  ValueId off = b.binop(Op::Mul, b.coerce_to_i32(c.vals[i0].v), c.mod.c_i32((int32_t)tbl.elem_stride));
  cur_ty = types[cur_ty].elem;

  if (uint32_t boff = embed_builtin_field_off(sv.builtin, tbl); boff != UINT32_MAX) {
    if (boff > 0u) off = b.binop(Op::Add, off, c.mod.c_i32((int32_t)boff));
    if (!step_embed_raw_ac(*this, c, off, cur_ty, idx_ids, nidx, 1u)) return false;
  } else if (sv.builtin >= 0) {
    dst.ptr_builtin = sv.builtin;
    return true;
  } else if (sv.location >= 0 || types[cur_ty].kind == STypeKind::Struct) {
    dst.embed_io_kind = (sv.sc == kScInput) ? 1u : 2u;
    dst.embed_io_loc  = sv.location;
    dst.embed_io_comp = sv.component;
    if (!step_embed_io_ac(*this, c, tbl, dst, off, cur_ty, idx_ids, nidx, 1u)) return false;
    if (dst.embed_io_kind == 0u && dst.ptr_builtin >= 0 && !dst.base_ptr_val.valid()) return true;
  } else {
    return false;
  }

  dst.base_ptr_val = tbl.base_ptr;
  dst.addrspace = tbl.addrspace;
  dst.dyn_byte_off = off;
  return true;
}

bool SpvLowerer::lower_embed_output_store(LowerCtx &c, const MVal &ptr, const MVal &obj) {
  if (!obj.v.valid()) return false;
  Builder &b = *c.b_ptr;
  ValueId target;
  if (ptr.ptr_builtin == (int32_t)kBiPosition) target = c.embed_out_pos_alloca;
  else if (ptr.ptr_builtin == (int32_t)kBiPointSize) target = c.embed_out_psize_alloca;
  else if (ptr.ptr_builtin == (int32_t)kBiLayer) target = c.embed_out_layer_alloca;
  else if (ptr.ptr_builtin == (int32_t)kBiViewportIndex) target = c.embed_out_vp_alloca;
  else if (ptr.ptr_builtin == (int32_t)kBiPrimitiveId) target = c.embed_out_prim_alloca;
  else {
    auto it = c.embed_out_var_allocas.find(ptr.base_var);
    if (it != c.embed_out_var_allocas.end()) target = it->second;
  }
  if (!target.valid()) return true; /* Unused builtin (e.g. ClipDistance/CullDistance) */
  if (ptr.ptr_comp >= 0) {
    ValueId cur = b.load(target, 4u);
    b.store(target, b.insert_elt(cur, obj.v, (uint32_t)ptr.ptr_comp), 4u);
  } else {
    b.store(target, obj.v, 4u);
  }
  return true;
}

static void emit_task_payload_tg_flush(const SpvLowerer &self, LowerCtx &c) {
  if (c.task_payload_tg_bytes == 0u || !c.task_payload_tg_ptr.valid() ||
      c.task_payload_param == UINT32_MAX || c.lidx_param == UINT32_MAX) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t nwords = c.task_payload_tg_bytes / 4u;
  uint32_t wg_tot = self.local_size[0] * self.local_size[1] * self.local_size[2];
  if (wg_tot == 0u) wg_tot = 1u;
  b.wg_barrier(3u, 5u, 1u);
  ValueId obj_i8 = b.cast(Op::BitCast, b.param(c.task_payload_param), mod.ty_ptr(mod.ty_i8(), 6u));
  ValueId idx_slot = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(idx_slot, b.param(c.lidx_param), 4u);
  BlockId hdr = b.new_block(), body = b.new_block(), done = b.new_block();
  b.br(hdr); c.add_edge(c.cur_bb, hdr);
  b.set_block(hdr);
  ValueId cur_i = b.load(idx_slot, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, cur_i, mod.c_i32((int32_t)nwords)), body, done);
  c.add_edge(hdr, body); c.add_edge(hdr, done);
  b.set_block(body);
  ValueId off = b.binop(Op::Shl, cur_i, mod.c_i32(2));
  ValueId wv = emit_buf_load(mod, b, c.task_payload_tg_ptr, 3u, off, mod.ty_i32(), 4u);
  emit_buf_store(mod, b, obj_i8, 6u, off, wv, 4u);
  b.store(idx_slot, b.binop(Op::Add, cur_i, mod.c_i32((int32_t)wg_tot)), 4u);
  b.br(hdr); c.add_edge(body, hdr);
  b.set_block(done);
  c.cur_bb = done;
  b.wg_barrier(19u, 5u, 1u); /* mem_device | mem_threadgroup | mem_object_data */
}

static void emit_gs_store_vtx_cull(LowerCtx &c, ValueId vidx) {
  if (!c.gs_cull_tg_ptr.valid() || c.gs_cull_count == 0u ||
      c.cull_out_agg_id == UINT32_MAX || c.cull_out_agg_id >= c.agg_allocas.size()) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const auto &slots = c.agg_allocas[c.cull_out_agg_id];
  ValueId base = b.binop(Op::Shl, vidx, mod.c_i32(5));
  for (uint32_t k = 0u; k < c.gs_cull_count && k < slots.size(); k++) {
    ValueId off = (k == 0u) ? base : b.binop(Op::Add, base, mod.c_i32((int32_t)(k * 4u)));
    emit_buf_store(mod, b, c.gs_cull_tg_ptr, 3u, off, b.load(slots[k], 4u), 4u);
  }
}

static void emit_gs_prim_cull(LowerCtx &c, ValueId mesh, ValueId pidx, const ValueId *vs, uint32_t nv) {
  if (!c.gs_cull_tg_ptr.valid() || c.gs_cull_count == 0u) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId culled = mod.c_i1(false);
  for (uint32_t k = 0u; k < c.gs_cull_count; k++) {
    ValueId all_neg = mod.c_i1(true);
    for (uint32_t j = 0u; j < nv; j++) {
      ValueId off = b.binop(Op::Add, b.binop(Op::Shl, vs[j], mod.c_i32(5)), mod.c_i32((int32_t)(k * 4u)));
      ValueId fv = emit_buf_load(mod, b, c.gs_cull_tg_ptr, 3u, off, mod.ty_float(), 4u);
      all_neg = b.binop(Op::And, all_neg, b.fcmp(FCmpPred::OLt, fv, mod.c_float(0.0f)));
    }
    culled = b.binop(Op::Or, culled, all_neg);
  }
  b.mesh_set_culled(mesh, pidx, culled);
}

ValueId emit_apply_point_depth_bias(Module &mod, Builder &b, ValueId pos, ValueId db_off) {
  ValueId oz = b.extract_elt(pos, 2u), w = b.extract_elt(pos, 3u);
  ValueId bz = b.binop(Op::FAdd, oz, b.binop(Op::FMul, db_off, w));
  ValueId in_z = b.binop(Op::And, b.fcmp(FCmpPred::OGe, oz, mod.c_float(0.0f)), b.fcmp(FCmpPred::OLe, oz, w));
  ValueId cz = b.air_binary("air.fmin.f32", b.air_binary("air.fmax.f32", bz, mod.c_float(0.0f), true), w, true);
  return b.insert_elt(pos, b.select(in_z, cz, oz), 2u);
}

static void emit_gs_tri_prim(LowerCtx &c, ValueId mesh, ValueId vidx, ValueId sl, BlockId done_bb) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto emit_meta = [&](ValueId pidx, const ValueId *pvs, uint32_t nv) {
    if (c.embed_out_layer_alloca.valid()) b.mesh_set_layer(mesh, pidx, b.load(c.embed_out_layer_alloca, 4u));
    if (c.embed_out_vp_alloca.valid())    b.mesh_set_viewport(mesh, pidx, b.load(c.embed_out_vp_alloca, 4u));
    emit_gs_prim_cull(c, mesh, pidx, pvs, nv);
  };
  BlockId tri_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::UGe, sl, mod.c_i32(3)), tri_bb, done_bb);
  c.add_edge(c.cur_bb, tri_bb); c.add_edge(c.cur_bb, done_bb);
  b.set_block(tri_bb);
  ValueId pidx = b.load(c.gs_prim_cnt_alloca, 4u);
  ValueId vm2 = b.binop(Op::Sub, vidx, mod.c_i32(2)), vm1 = b.binop(Op::Sub, vidx, mod.c_i32(1));
  ValueId is_odd = b.icmp(ICmpPred::Ne, b.binop(Op::And, sl, mod.c_i32(1)), mod.c_i32(0));
  ValueId i1 = b.select(is_odd, vm1, vidx), i2 = b.select(is_odd, vidx, vm1);
  ValueId pvs[3] = {vm2, i1, i2};
  if (c.gs_poly_point) {
    BlockId p3_bb = b.new_block(), p1_bb = b.new_block();
    b.cond_br(b.icmp(ICmpPred::Eq, sl, mod.c_i32(3)), p3_bb, p1_bb);
    c.add_edge(tri_bb, p3_bb); c.add_edge(tri_bb, p1_bb);
    b.set_block(p3_bb);
    for (uint32_t k = 0u; k < 3u; k++) {
      ValueId pk = k ? b.binop(Op::Add, pidx, mod.c_i32((int32_t)k)) : pidx;
      b.mesh_set_index(mesh, pk, b.cast(Op::Trunc, pvs[k], mod.ty_i8()));
      emit_meta(pk, pvs, 3u);
    }
    b.store(c.gs_prim_cnt_alloca, b.binop(Op::Add, pidx, mod.c_i32(3)), 4u);
    b.br(done_bb); c.add_edge(p3_bb, done_bb);
    b.set_block(p1_bb);
    b.mesh_set_index(mesh, pidx, b.cast(Op::Trunc, vidx, mod.ty_i8()));
    emit_meta(pidx, pvs, 3u);
    b.store(c.gs_prim_cnt_alloca, b.binop(Op::Add, pidx, mod.c_i32(1)), 4u);
    b.br(done_bb); c.add_edge(p1_bb, done_bb);
    return;
  }
  ValueId base = b.binop(Op::Mul, pidx, mod.c_i32(3));
  b.mesh_set_index(mesh, base, b.cast(Op::Trunc, vm2, mod.ty_i8()));
  b.mesh_set_index(mesh, b.binop(Op::Add, base, mod.c_i32(1)), b.cast(Op::Trunc, i1, mod.ty_i8()));
  b.mesh_set_index(mesh, b.binop(Op::Add, base, mod.c_i32(2)), b.cast(Op::Trunc, i2, mod.ty_i8()));
  emit_meta(pidx, pvs, 3u);
  b.store(c.gs_prim_cnt_alloca, b.binop(Op::Add, pidx, mod.c_i32(1)), 4u);
  b.br(done_bb); c.add_edge(tri_bb, done_bb);
}

static bool emit_gs_emit_vertex(SpvLowerer &self, LowerCtx &c, uint32_t op, uint32_t stream) {
  if (!c.embed_mode || c.mesh_obj_param == UINT32_MAX || !c.gs_vtx_cnt_alloca.valid()) {
    self.fail_reason = "emit_vertex_ctx"; self.fail_code = op; self.fail_line = __LINE__;
    return false;
  }
  if (c.gs_xfb_state) emit_xfb_gs_vertex(self, c, stream);
  if (stream != c.gs_raster_stream) return true;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId mesh = b.param(c.mesh_obj_param);
  ValueId vidx = b.load(c.gs_vtx_cnt_alloca, 4u);
  ValueId vcap = c.gs_vtx_cap_alloca.valid() ? b.load(c.gs_vtx_cap_alloca, 4u)
                                             : mod.c_i32((int32_t)c.gs_max_verts);
  BlockId emit_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULt, vidx, vcap), emit_bb, done_bb);
  c.add_edge(c.cur_bb, emit_bb); c.add_edge(c.cur_bb, done_bb);

  b.set_block(emit_bb); c.cur_bb = emit_bb;
  ValueId pos_v = b.load(c.embed_out_pos_alloca, 16u);
  if (c.gs_y_sign.valid()) {
    pos_v = b.insert_elt(pos_v, b.binop(Op::FMul, b.extract_elt(pos_v, 1u), c.gs_y_sign), 1u);
  }
  if (c.gs_poly_point && c.gs_db_off.valid()) pos_v = emit_apply_point_depth_bias(mod, b, pos_v, c.gs_db_off);
  b.mesh_set_position(mesh, vidx, pos_v);
  if (c.gs_out_topo == 2u || c.gs_poly_point) {
    ValueId raw_ps = c.embed_out_psize_alloca.valid() ? b.load(c.embed_out_psize_alloca, 4u) : mod.c_float(1.0f);
    ValueId ps = b.air_binary("air.fmax.f32", raw_ps, mod.c_float(1.0f), true);
    b.mesh_set_point_size(mesh, vidx, b.air_binary("air.fmin.f32", ps, mod.c_float(511.0f), true));
  }
  emit_embed_mesh_vtx_attrs(self, c, mesh, vidx, c.gs_out_attr_order);
  emit_gs_store_vtx_cull(c, vidx);
  ValueId sl = b.binop(Op::Add, b.load(c.gs_strip_len_alloca, 4u), mod.c_i32(1));
  b.store(c.gs_strip_len_alloca, sl, 4u);
  b.store(c.gs_vtx_cnt_alloca, b.binop(Op::Add, vidx, mod.c_i32(1)), 4u);

  auto emit_prim_meta = [&](ValueId pidx, const ValueId *pvs, uint32_t nv) {
    if (c.embed_out_layer_alloca.valid()) b.mesh_set_layer(mesh, pidx, b.load(c.embed_out_layer_alloca, 4u));
    if (c.embed_out_vp_alloca.valid()) b.mesh_set_viewport(mesh, pidx, b.load(c.embed_out_vp_alloca, 4u));
    emit_gs_prim_cull(c, mesh, pidx, pvs, nv);
    b.store(c.gs_prim_cnt_alloca, b.binop(Op::Add, pidx, mod.c_i32(1)), 4u);
  };
  if (c.gs_out_topo == 2u) {
    ValueId pidx = b.load(c.gs_prim_cnt_alloca, 4u);
    b.mesh_set_index(mesh, pidx, b.cast(Op::Trunc, vidx, mod.ty_i8()));
    emit_prim_meta(pidx, &vidx, 1u);
    b.br(done_bb); c.add_edge(emit_bb, done_bb);
  } else if (c.gs_out_topo == 1u) {
    BlockId ln_bb = b.new_block();
    b.cond_br(b.icmp(ICmpPred::UGe, sl, mod.c_i32(2)), ln_bb, done_bb);
    c.add_edge(emit_bb, ln_bb); c.add_edge(emit_bb, done_bb);
    b.set_block(ln_bb);
    ValueId pidx = b.load(c.gs_prim_cnt_alloca, 4u), base = b.binop(Op::Shl, pidx, mod.c_i32(1));
    ValueId vm1 = b.binop(Op::Sub, vidx, mod.c_i32(1));
    b.mesh_set_index(mesh, base, b.cast(Op::Trunc, vm1, mod.ty_i8()));
    b.mesh_set_index(mesh, b.binop(Op::Add, base, mod.c_i32(1)), b.cast(Op::Trunc, vidx, mod.ty_i8()));
    ValueId pvs[2] = {vm1, vidx};
    emit_prim_meta(pidx, pvs, 2u);
    b.br(done_bb); c.add_edge(ln_bb, done_bb);
  } else {
    emit_gs_tri_prim(c, mesh, vidx, sl, done_bb);
  }
  b.set_block(done_bb); c.cur_bb = done_bb;
  return true;
}

static bool try_const_u32_off(const Module &mod, ValueId v, uint32_t &out) {
  if (!v.valid() || v.id >= mod.values.size()) return false;
  const ValueDef &vd = mod.values[v.id];
  if (vd.kind != ValueKind::Constant || vd.index >= mod.constants.size()) return false;
  const Constant &kc = mod.constants[vd.index];
  if (kc.kind == ConstKind::Zero) { out = 0u; return true; }
  if (kc.kind == ConstKind::Int)  { out = (uint32_t)kc.int_val; return true; }
  return false;
}

MVal SpvLowerer::load_task_wg_spill_ptr(LowerCtx &c, const LowerCtx::TaskWgSpill &sp,
                                        const MVal &ptr, uint32_t res_tid, BufMemLoadFn load_fn) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId off = ptr.dyn_byte_off.valid() ? ptr.dyn_byte_off : mod.c_i32(0);
  if (sp.tg_limit == 0u) {
    MVal pp = ptr; pp.addrspace = 6u;
    return load_fn(*this, c, sp.pay_ptr, pp, res_tid);
  }
  uint32_t coff = 0u;
  if (try_const_u32_off(mod, off, coff)) {
    if (coff < sp.tg_limit) return load_fn(*this, c, sp.tg_ptr, ptr, res_tid);
    MVal pp = ptr; pp.addrspace = 6u; pp.dyn_byte_off = mod.c_i32((int32_t)(coff - sp.tg_limit));
    return load_fn(*this, c, sp.pay_ptr, pp, res_tid);
  }
  MVal out; out.spv_type = res_tid;
  const SType &rt = types[res_tid];
  const bool is_agg = (rt.kind == STypeKind::Struct || rt.kind == STypeKind::Mat || rt.kind == STypeKind::Array);
  bs_mem::Vec<ValueId> als;
  if (is_agg) {
    bs_mem::Vec<uint32_t> ltids;
    if (!collect_leaf_types(res_tid, ltids) || ltids.empty()) return out;
    for (uint32_t ltid : ltids) {
      TypeId lmt = to_mir_type(mod, ltid);
      if (!lmt.valid()) return out;
      als.push_back(b.alloca_entry(lmt, 16u));
    }
  } else {
    TypeId mt = to_mir_type(mod, res_tid);
    if (!mt.valid()) return out;
    als.push_back(b.alloca_entry(mt, 16u));
  }
  MVal pp = ptr; pp.addrspace = 6u; pp.dyn_byte_off = b.binop(Op::Sub, off, mod.c_i32((int32_t)sp.tg_limit));
  ValueId in_tg = b.icmp(ICmpPred::ULt, off, mod.c_i32((int32_t)sp.tg_limit));
  BlockId from_bb = b.current_block(), tg_bb = b.new_block(), pay_bb = b.new_block(), mg_bb = b.new_block();
  b.cond_br(in_tg, tg_bb, pay_bb);
  c.add_edge(from_bb, tg_bb); c.add_edge(from_bb, pay_bb);
  auto emit_branch = [&](BlockId bb, ValueId bp, const MVal &mp) {
    b.set_block(bb); c.cur_bb = bb;
    MVal mv = load_fn(*this, c, bp, mp, res_tid);
    if (is_agg) {
      for (size_t i = 0u; i < als.size() && i < mv.cols.size(); i++) b.store(als[i], mv.cols[i], 16u);
    } else if (mv.v.valid()) {
      b.store(als[0], mv.v, 16u);
    }
    b.br(mg_bb); c.add_edge(c.cur_bb, mg_bb);
  };
  emit_branch(tg_bb, sp.tg_ptr, ptr);
  emit_branch(pay_bb, sp.pay_ptr, pp);
  b.set_block(mg_bb); c.cur_bb = mg_bb;
  if (is_agg) {
    for (ValueId al : als) out.cols.push_back(b.load(al, 16u));
    out.valid = !out.cols.empty();
  } else {
    out.v = b.load(als[0], 16u);
    out.valid = out.v.valid();
  }
  return out;
}

bool SpvLowerer::store_task_wg_spill_ptr(LowerCtx &c, const LowerCtx::TaskWgSpill &sp,
                                         const MVal &ptr, const MVal &obj, BufMemStoreFn store_fn) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId off = ptr.dyn_byte_off.valid() ? ptr.dyn_byte_off : mod.c_i32(0);
  if (sp.tg_limit == 0u) {
    MVal pp = ptr; pp.addrspace = 6u;
    return store_fn(*this, c, sp.pay_ptr, pp, obj);
  }
  uint32_t coff = 0u;
  if (try_const_u32_off(mod, off, coff)) {
    if (coff < sp.tg_limit) return store_fn(*this, c, sp.tg_ptr, ptr, obj);
    MVal pp = ptr; pp.addrspace = 6u; pp.dyn_byte_off = mod.c_i32((int32_t)(coff - sp.tg_limit));
    return store_fn(*this, c, sp.pay_ptr, pp, obj);
  }
  MVal pp = ptr; pp.addrspace = 6u; pp.dyn_byte_off = b.binop(Op::Sub, off, mod.c_i32((int32_t)sp.tg_limit));
  ValueId in_tg = b.icmp(ICmpPred::ULt, off, mod.c_i32((int32_t)sp.tg_limit));
  BlockId from_bb = b.current_block(), tg_bb = b.new_block(), pay_bb = b.new_block(), mg_bb = b.new_block();
  b.cond_br(in_tg, tg_bb, pay_bb);
  c.add_edge(from_bb, tg_bb); c.add_edge(from_bb, pay_bb);
  b.set_block(tg_bb); c.cur_bb = tg_bb;
  bool ok0 = store_fn(*this, c, sp.tg_ptr, ptr, obj);
  b.br(mg_bb); c.add_edge(c.cur_bb, mg_bb);
  b.set_block(pay_bb); c.cur_bb = pay_bb;
  bool ok1 = store_fn(*this, c, sp.pay_ptr, pp, obj);
  b.br(mg_bb); c.add_edge(c.cur_bb, mg_bb);
  b.set_block(mg_bb); c.cur_bb = mg_bb;
  return ok0 && ok1;
}

template <typename EmitFn>
static void emit_lane0_guarded(LowerCtx &c, EmitFn &&emit_fn) {
  if (c.lidx_param == UINT32_MAX) { emit_fn(); return; }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  BlockId set_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, b.param(c.lidx_param), mod.c_i32(0)), set_bb, done_bb);
  c.add_edge(c.cur_bb, set_bb); c.add_edge(c.cur_bb, done_bb);
  b.set_block(set_bb); c.cur_bb = set_bb;
  emit_fn();
  b.br(done_bb); c.add_edge(set_bb, done_bb);
  b.set_block(done_bb); c.cur_bb = done_bb;
}

bool SpvLowerer::lower_geom_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  handled = true;

  switch (op) {
    case OpEmitMeshTasksEXT: {
      if (len < 4u || c.mesh_mgp_param == UINT32_MAX) AIR_FAIL("emit_mesh_tasks", len);
      uint32_t xid = words[pos + 1u], yid = words[pos + 2u], zid = words[pos + 3u];
      if (xid >= id_bound || yid >= id_bound || zid >= id_bound ||
          !vals[xid].valid || !vals[yid].valid || !vals[zid].valid) {
        AIR_FAIL("emit_mesh_args", xid);
      }
      ValueId tgs = b.insert_elt(b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i3()), vals[xid].v, 0u),
                                              vals[yid].v, 1u), vals[zid].v, 2u);
      emit_task_payload_tg_flush(*this, c);
      if (!c.task_payload_tg_ptr.valid() && c.task_payload_param != UINT32_MAX) b.wg_barrier(19u, 5u, 1u);
      emit_lane0_guarded(c, [&]() { b.mesh_set_grid_props(b.param(c.mesh_mgp_param), tgs); });
      emit_dealloc_ray_queries(c);
      b.ret_void();
      c.bb_terminated = true;
      return true;
    }
    case OpSetMeshOutputsEXT: {
      if (len < 3u || c.mesh_obj_param == UINT32_MAX) AIR_FAIL("set_mesh_out", len);
      uint32_t pid = words[pos + 2u];
      if (pid >= id_bound || !vals[pid].valid || !vals[pid].v.valid()) AIR_FAIL("set_mesh_cnt", pid);
      ValueId pcnt = (c.opts.poly_point && mesh_topology == 0u) ? b.binop(Op::Mul, vals[pid].v, mod.c_i32(3)) : vals[pid].v;
      emit_lane0_guarded(c, [&]() { b.mesh_set_prim_count(b.param(c.mesh_obj_param), pcnt); });
      return true;
    }
    case OpEmitStreamVertex:
    case OpEmitVertex: {
      uint32_t st = (op == OpEmitStreamVertex && len >= 2u) ? spv_const_u32(*this, words[pos + 1u], 0u) : 0u;
      return emit_gs_emit_vertex(*this, c, op, st);
    }
    case OpEndStreamPrimitive:
    case OpEndPrimitive: {
      uint32_t st = (op == OpEndStreamPrimitive && len >= 2u) ? spv_const_u32(*this, words[pos + 1u], 0u) : 0u;
      if (c.gs_xfb_state) emit_xfb_gs_end_prim(c, st);
      if (st == c.gs_raster_stream && c.embed_mode && c.gs_strip_len_alloca.valid()) {
        b.store(c.gs_strip_len_alloca, mod.c_i32(0), 4u);
      }
      return true;
    }
    default:
      handled = false;
      return true;
  }
}


}  // namespace forge_air
