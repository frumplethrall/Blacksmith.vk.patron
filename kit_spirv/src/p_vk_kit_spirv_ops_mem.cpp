/*
 * Blacksmith/smelter/src/smelter_spv_ops_mem.cpp
 * Layer 1c: Entry-alloca local resolver, pointer load/store, access chains,
 * BDA casts, atomics, barriers, and subgroup ops.
 */
#include "p_vk_kit_spirv_internal.hpp"

namespace forge_air {

uint32_t SpvLowerer::alloc_agg_slots(LowerCtx &c, const bs_mem::Vec<ValueId> &init_vals) const {
  bs_mem::Vec<ValueId> slots;
  slots.reserve(init_vals.size());
  for (ValueId iv : init_vals) {
    TypeId ty = c.mod.value_type(iv);
    uint32_t al = (ty.valid() && c.mod.types[ty.id].kind == TypeKind::Pointer) ? 8u : 4u;
    ValueId ap = c.b_ptr->alloca_entry(ty, al);
    c.b_ptr->store(ap, iv, al);
    slots.push_back(ap);
  }
  uint32_t agg_id = static_cast<uint32_t>(c.agg_allocas.size());
  c.agg_allocas.push_back(std::move(slots));
  return agg_id;
}

static bool is_const_zero_i32(const Module &mod, ValueId v) {
  if (!v.valid() || v.id >= mod.values.size()) return false;
  const ValueDef &vd = mod.values[v.id];
  if (vd.kind != ValueKind::Constant || vd.index >= mod.constants.size()) return false;
  const Constant &kc = mod.constants[vd.index];
  return (kc.kind == ConstKind::Zero) || (kc.kind == ConstKind::Int && kc.int_val == 0ll);
}

static uint32_t mir_type_byte_size(const Module &mod, TypeId ty) {
  if (!ty.valid() || ty.id >= mod.types.size()) return 4u;
  const Type &t = mod.types[ty.id];
  if (t.kind == TypeKind::Int)     return (t.bits_or_count + 7u) / 8u;
  if (t.kind == TypeKind::Half)    return 2u;
  if (t.kind == TypeKind::Float)   return 4u;
  if (t.kind == TypeKind::Pointer) return 8u;
  if (t.kind == TypeKind::Vector)  return t.bits_or_count * mir_type_byte_size(mod, t.elem);
  return 4u;
}

ValueId emit_buf_load_checked(LowerCtx &c, ValueId bp, uint32_t as, ValueId off,
                              TypeId ty, uint32_t align, ValueId buf_sz) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (!buf_sz.valid()) return emit_buf_load(mod, b, bp, as, off, ty, align, c.dev_coherent_mem);
  uint32_t nbytes = mir_type_byte_size(mod, ty);
  uint32_t aalign = (align < 4u) ? 4u : align;
  ValueId in_b = emit_buf_in_bounds(mod, b, off, nbytes, buf_sz);
  ValueId slot = b.alloca_entry(ty, aalign);
  b.store(slot, mod.c_zero(ty), aalign);
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(in_b, ok_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  b.store(slot, emit_buf_load(mod, b, bp, as, off, ty, align, c.dev_coherent_mem), aalign);
  b.br(mg_bb);
  c.add_edge(ok_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
  return b.load(slot, aalign);
}

void emit_buf_store_checked(LowerCtx &c, ValueId bp, uint32_t as, ValueId off,
                            ValueId val, uint32_t align, ValueId buf_sz) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (!buf_sz.valid()) { emit_buf_store(mod, b, bp, as, off, val, align, c.dev_coherent_mem); return; }
  uint32_t nbytes = mir_type_byte_size(mod, mod.value_type(val));
  ValueId in_b = emit_buf_in_bounds(mod, b, off, nbytes, buf_sz);
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(in_b, ok_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  emit_buf_store(mod, b, bp, as, off, val, align, c.dev_coherent_mem);
  b.br(mg_bb);
  c.add_edge(ok_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
}

static ValueId add_off_checked(LowerCtx &c, ValueId off, uint32_t delta) {
  if (delta == 0u) return off;
  ValueId d = c.mod.c_i32((int32_t)delta);
  return c.cur_buf_size.valid() ? emit_sat_add_u32(c.mod, *c.b_ptr, off, d)
                                : c.b_ptr->binop(Op::Add, off, d);
}

static bool spv_idx_is_signed(const SpvLowerer &self, const LowerCtx &c, uint32_t idx_id) {
  uint32_t tid = (idx_id < self.id_bound) ? c.vals[idx_id].spv_type : 0u;
  return (tid < self.id_bound && self.types[tid].kind == STypeKind::Int && self.types[tid].is_signed);
}

ValueId SpvLowerer::load_maybe_vec3(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                                    ValueId byte_off, uint32_t res_tid, TypeId mt) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &rt = types[res_tid];
  uint32_t al = elem_align_of(res_tid);
  if (rt.kind == STypeKind::Ptr) {
    if (rt.sc == kScPhysicalStorageBuffer && addrspace != 0u) {
      ValueId raw_u64 = emit_buf_load_checked(c, base_ptr, addrspace, byte_off, mod.ty_i64(), 8u, c.cur_buf_size);
      return b.cast(Op::IntToPtr, raw_u64, mod.ty_ptr(mod.ty_i8(), 1u));
    }
    return emit_buf_load_checked(c, base_ptr, addrspace, byte_off, mt, 8u, c.cur_buf_size);
  }
  if (rt.kind == STypeKind::Bool) {
    ValueId raw = emit_buf_load_checked(c, base_ptr, addrspace, byte_off, mod.ty_i32(), 4u, c.cur_buf_size);
    return b.icmp(ICmpPred::Ne, raw, mod.c_i32(0));
  }
  if (rt.kind == STypeKind::Vec && rt.elem < id_bound && types[rt.elem].kind == STypeKind::Bool) {
    ValueId vb = mod.c_undef(mt);
    for (uint32_t k = 0u; k < rt.count; k++) {
      ValueId off = add_off_checked(c, byte_off, k * 4u);
      ValueId raw = emit_buf_load_checked(c, base_ptr, addrspace, off, mod.ty_i32(), 4u, c.cur_buf_size);
      vb = b.insert_elt(vb, b.icmp(ICmpPred::Ne, raw, mod.c_i32(0)), k);
    }
    return vb;
  }
  if (rt.kind == STypeKind::Vec && rt.count == 3u) {
    TypeId et = to_mir_type(mod, rt.elem);
    uint32_t eb = type_byte_size(rt.elem);
    ValueId v3 = mod.c_undef(mt);
    for (uint32_t k = 0u; k < 3u; k++) {
      ValueId off = add_off_checked(c, byte_off, k * eb);
      v3 = b.insert_elt(v3, emit_buf_load_checked(c, base_ptr, addrspace, off, et, al, c.cur_buf_size), k);
    }
    return v3;
  }
  return emit_buf_load_checked(c, base_ptr, addrspace, byte_off, mt, al, c.cur_buf_size);
}

void SpvLowerer::store_maybe_vec3(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                                  ValueId byte_off, const MVal &obj) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t al = elem_align_of(obj.spv_type);
  const SType &ot = types[obj.spv_type];
  if (ot.kind == STypeKind::Ptr) {
    ValueId pv = obj.is_ptr ? resolve_mem_ptr(c, obj) : obj.v;
    if (!pv.valid()) return;
    if (ot.sc == kScPhysicalStorageBuffer && addrspace != 0u) {
      emit_buf_store_checked(c, base_ptr, addrspace, byte_off, b.cast(Op::PtrToInt, pv, mod.ty_i64()), 8u, c.cur_buf_size);
    } else {
      emit_buf_store_checked(c, base_ptr, addrspace, byte_off, pv, 8u, c.cur_buf_size);
    }
    return;
  }
  if (ot.kind == STypeKind::Bool) {
    emit_buf_store_checked(c, base_ptr, addrspace, byte_off, b.cast(Op::ZExt, obj.v, mod.ty_i32()), 4u, c.cur_buf_size);
    return;
  }
  if (ot.kind == STypeKind::Vec && ot.elem < id_bound && types[ot.elem].kind == STypeKind::Bool) {
    for (uint32_t k = 0u; k < ot.count; k++) {
      ValueId off = add_off_checked(c, byte_off, k * 4u);
      ValueId lane = b.cast(Op::ZExt, b.extract_elt(obj.v, k), mod.ty_i32());
      emit_buf_store_checked(c, base_ptr, addrspace, off, lane, 4u, c.cur_buf_size);
    }
    return;
  }
  if (ot.kind == STypeKind::Vec && ot.count == 3u) {
    uint32_t eb = type_byte_size(ot.elem);
    for (uint32_t k = 0u; k < 3u; k++) {
      ValueId off = add_off_checked(c, byte_off, k * eb);
      emit_buf_store_checked(c, base_ptr, addrspace, off, b.extract_elt(obj.v, k), al, c.cur_buf_size);
    }
  } else {
    emit_buf_store_checked(c, base_ptr, addrspace, byte_off, obj.v, al, c.cur_buf_size);
  }
}

static void emit_zero_mem(Module &mod, Builder &b, ValueId base_ptr, uint32_t addrspace, uint32_t bytes) {
  uint32_t off = 0u;
  ValueId z4 = mod.c_zero(mod.ty_i4());
  while (off + 16u <= bytes) {
    emit_buf_store(mod, b, base_ptr, addrspace, mod.c_i32((int32_t)off), z4, 16u);
    off += 16u;
  }
  ValueId z1 = mod.c_i32(0);
  while (off + 4u <= bytes) {
    emit_buf_store(mod, b, base_ptr, addrspace, mod.c_i32((int32_t)off), z1, 4u);
    off += 4u;
  }
}

static ValueId alloc_one_ray_query(LowerCtx &c, ValueId &out_flg_slot) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  FuncId afn = mod.declare_func("air.allocate_intersection_query.instancing.triangle_data",
                                mod.ty_ray_query_ptr(), {});
  ValueId q = b.call_entry(afn, {}, false);
  out_flg_slot = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(out_flg_slot, mod.c_i32(0), 4u);
  c.rq_flags_alloca[q.id] = out_flg_slot;
  if (c.host_entry_rqs) c.host_entry_rqs->push_back(q);
  else c.allocated_ray_queries.push_back(q);
  return q;
}

static bool try_alloc_local_rq(const SpvLowerer &self, LowerCtx &c, uint32_t val_tid, MVal &mv) {
  const SType &vt = self.types[val_tid];
  if (vt.kind == STypeKind::RayQuery) {
    ValueId flg_slot;
    ValueId q = alloc_one_ray_query(c, flg_slot);
    mv.base_ptr_val = q;
    mv.v = q;
    return true;
  }
  if (vt.kind != STypeKind::Array && vt.kind != STypeKind::Struct) return false;
  bs_mem::Vec<uint32_t> leaves;
  if (!self.collect_leaf_types(val_tid, leaves, 64u) || leaves.empty()) return false;
  bool has_rq = false;
  for (uint32_t lt : leaves) {
    if (self.types[lt].kind == STypeKind::RayQuery) { has_rq = true; break; }
  }
  if (!has_rq) return false;
  bs_mem::Vec<ValueId> inits;
  bs_mem::Vec<ValueId> flg_slots;
  inits.reserve(leaves.size());
  flg_slots.reserve(leaves.size());
  for (uint32_t lt : leaves) {
    if (self.types[lt].kind == STypeKind::RayQuery) {
      ValueId fs;
      inits.push_back(alloc_one_ray_query(c, fs));
      flg_slots.push_back(fs);
    } else {
      TypeId mt = self.to_mir_type(c.mod, lt);
      if (!mt.valid()) return false;
      inits.push_back(c.mod.c_zero(mt));
      flg_slots.push_back(ValueId{});
    }
  }
  uint32_t agg_id = self.alloc_agg_slots(c, inits);
  c.rq_flags_agg[agg_id] = std::move(flg_slots);
  mv.local_agg_id = agg_id;
  mv.local_leaf_off = 0u;
  return true;
}

bool SpvLowerer::alloc_local_var(LowerCtx &c, uint32_t vid, uint32_t ptid, uint32_t val_tid, uint32_t init_id) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  if (vid >= id_bound || ptid >= id_bound || val_tid >= id_bound) return false;
  MVal &mv = vals[vid];
  mv = MVal{};
  mv.valid = true;
  mv.is_ptr = true;
  mv.spv_type = ptid;
  mv.base_var = vid;

  if (try_alloc_local_rq(*this, c, val_tid, mv)) return true;

  if (is_empty_struct_type(val_tid)) return true;

  TypeId mt = to_mir_type(mod, val_tid);
  if (mt.valid()) {
    uint32_t al = elem_align_of(val_tid);
    if (al < 4u) al = 4u;
    ValueId slot = b.alloca_entry(mt, al);
    ValueId init_v = mod.c_zero(mt);
    if (init_id > 0u && init_id < id_bound && vals[init_id].valid) {
      ValueId iv = vals[init_id].is_ptr ? resolve_mem_ptr(c, vals[init_id]) : vals[init_id].v;
      if (iv.valid() && mod.value_type(iv) == mt) init_v = iv;
    }
    b.store(slot, init_v, al);
    mv.alloca_ptr = slot;
    return true;
  }

  const SType &vt = types[val_tid];
  if (vt.kind != STypeKind::Struct && vt.kind != STypeKind::Mat && vt.kind != STypeKind::Array) return false;
  if (vt.kind == STypeKind::Array && vt.count == 0u) return false;
  uint32_t raw_sz = natural_layout_size(val_tid);
  if (raw_sz == 0u || raw_sz > (1u << 20)) return false;
  uint32_t sz = (raw_sz + 15u) & ~15u;
  ValueId raw = b.alloca_entry(mod.ty_array(mod.ty_i8(), sz), 16u);
  mv.base_ptr_val = b.cast(Op::BitCast, raw, mod.ty_ptr(mod.ty_i8(), 0u));
  mv.addrspace = 0u;
  mv.dyn_byte_off = mod.c_i32(0);
  mv.mat_stride = 0u;
  if (init_id > 0u && init_id < id_bound && vals[init_id].valid && !vals[init_id].cols.empty()) {
    size_t cur = 0u;
    if (!store_agg_to_mem(c, mv.base_ptr_val, 0u, mod.c_i32(0), val_tid, false, 0u, vals[init_id].cols, cur)) {
      return false;
    }
  } else if ((init_id > 0u && init_id < id_bound && consts[init_id].valid && consts[init_id].is_null) ||
             (init_id == 0u && sz <= 256u)) {
    emit_zero_mem(mod, b, mv.base_ptr_val, 0u, sz);
  }
  return true;
}

struct OutBuiltinKey { uint32_t bi; uint32_t key; };
static constexpr OutBuiltinKey kOutBuiltinKeys[6] = {
  { kBiPosition,      0u          },
  { kBiPointSize,     0xFFFFFFFEu },
  { kBiFragDepth,     0xFFFFFFFDu },
  { kBiLayer,         0xFFFFFFFCu },
  { kBiViewportIndex, 0xFFFFFFFBu },
  { kBiSampleMask,    0xFFFFFFFAu },
};

static ValueId find_out_alloca(const LowerCtx &c, const MVal &ptr) {
  if (c.embed_mode) {
    if (ptr.ptr_builtin == (int32_t)kBiPosition) return c.embed_out_pos_alloca;
    if (ptr.ptr_builtin == (int32_t)kBiPointSize) return c.embed_out_psize_alloca;
    if (ptr.ptr_builtin == (int32_t)kBiLayer) return c.embed_out_layer_alloca;
    if (ptr.ptr_builtin == (int32_t)kBiViewportIndex) return c.embed_out_vp_alloca;
    if (ptr.ptr_builtin == (int32_t)kBiPrimitiveId) return c.embed_out_prim_alloca;
    auto it = c.embed_out_var_allocas.find(ptr.base_var);
    return (it != c.embed_out_var_allocas.end()) ? it->second : ValueId{};
  }
  uint32_t key = UINT32_MAX;
  if (ptr.ptr_builtin >= 0) {
    for (const OutBuiltinKey &e : kOutBuiltinKeys) {
      if ((int32_t)e.bi == ptr.ptr_builtin) { key = e.key; break; }
    }
  }
  if (key == UINT32_MAX) return {};
  auto it = c.out_allocas.find(key);
  return (it != c.out_allocas.end()) ? it->second : ValueId{};
}

static ValueId coerce_val_to_type(Module &mod, Builder &b, ValueId val, TypeId dst_ty) {
  if (!val.valid() || !dst_ty.valid()) return val;
  TypeId src_ty = mod.value_type(val);
  if (!src_ty.valid() || src_ty == dst_ty) return val;
  if (dst_ty == mod.ty_i1()) return b.coerce_bool(val);
  const Type &st = mod.types[src_ty.id];
  const Type &dt = mod.types[dst_ty.id];
  if (st.kind == TypeKind::Int && dt.kind == TypeKind::Int) {
    return b.coerce_int(val, dst_ty, false);
  }
  auto scalar_bits = [&](const Type &t) -> uint32_t {
    if (t.kind == TypeKind::Int)   return t.bits_or_count;
    if (t.kind == TypeKind::Half)  return 16u;
    if (t.kind == TypeKind::Float) return 32u;
    return 0u;
  };
  uint32_t sb = scalar_bits(st), db = scalar_bits(dt);
  if (sb != 0u && sb == db) return b.cast(Op::BitCast, val, dst_ty);
  if (st.kind == TypeKind::Vector && dt.kind == TypeKind::Vector &&
      st.bits_or_count == dt.bits_or_count && st.elem.valid() && dt.elem.valid()) {
    uint32_t esb = scalar_bits(mod.types[st.elem.id]);
    uint32_t edb = scalar_bits(mod.types[dt.elem.id]);
    if (esb != 0u && esb == edb) return b.cast(Op::BitCast, val, dst_ty);
  }
  return val;
}

static ValueId update_alloca_value(Module &mod, Builder &b, ValueId cur, int32_t ptr_comp,
                                   ValueId ptr_dyn_comp, ValueId val) {
  TypeId cur_ty = mod.value_type(cur);
  const Type &vt = mod.types[cur_ty.id];
  if (ptr_comp >= 0) {
    if (vt.kind != TypeKind::Vector || (uint32_t)ptr_comp >= vt.bits_or_count) return cur;
    ValueId cv = vt.elem.valid() ? coerce_val_to_type(mod, b, val, vt.elem) : val;
    return b.insert_elt(cur, cv, (uint32_t)ptr_comp);
  }
  if (ptr_dyn_comp.valid()) {
    uint32_t vc = (vt.kind == TypeKind::Vector) ? vt.bits_or_count : 1u;
    ValueId cv = (vt.kind == TypeKind::Vector && vt.elem.valid())
                     ? coerce_val_to_type(mod, b, val, vt.elem)
                     : val;
    ValueId iv = b.coerce_to_i32(ptr_dyn_comp);
    for (uint32_t k = 0u; k < vc; k++) {
      cur = b.select(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)k)), b.insert_elt(cur, cv, k), cur);
    }
    return cur;
  }
  return coerce_val_to_type(mod, b, val, cur_ty);
}

static ValueId load_alloca_elem(Module &mod, Builder &b, ValueId ap, int32_t ptr_comp, ValueId ptr_dyn_comp) {
  return extract_vec_elem(mod, b, b.load(ap, 4u), ptr_comp, ptr_dyn_comp);
}

static void store_alloca_elem(Module &mod, Builder &b, ValueId ap, int32_t ptr_comp,
                              ValueId ptr_dyn_comp, ValueId val) {
  if (ptr_comp >= 0 || ptr_dyn_comp.valid()) {
    b.store(ap, update_alloca_value(mod, b, b.load(ap, 4u), ptr_comp, ptr_dyn_comp, val), 4u);
    return;
  }
  TypeId pty = mod.value_type(ap);
  TypeId dst_ty = (pty.valid() && mod.types[pty.id].kind == TypeKind::Pointer) ? mod.types[pty.id].elem : TypeId{};
  b.store(ap, coerce_val_to_type(mod, b, val, dst_ty), 4u);
}

struct SynthBuiltinEntry;
using SynthBuiltinFn = ValueId (*)(SpvLowerer &self, LowerCtx &c, uint32_t res_tid, const SynthBuiltinEntry &e);

struct SynthBuiltinEntry {
  uint32_t       builtin;
  SynthBuiltinFn fn;
  uint8_t        aux;
};

ValueId synth_bi_const_u32_buf(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &e) {
  uint32_t p = (e.aux == 0u) ? c.draw_id_param : c.view_idx_param;
  if (p == UINT32_MAX) return {};
  return emit_buf_load(c.mod, *c.b_ptr, c.b_ptr->param(p), 2u, c.mod.c_i32(0), c.mod.ty_i32(), 4u);
}

ValueId synth_bi_dispatch_id(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &e) {
  uint32_t p = (e.aux == 0u) ? c.wgid_param : c.gid_param;
  if (c.dispatch_base_param == UINT32_MAX || p == UINT32_MAX || (e.aux != 0u && c.tptg_param == UINT32_MAX)) return {};
  Module &mod = c.mod; Builder &b = *c.b_ptr;
  ValueId bp = b.param(c.dispatch_base_param), base = mod.c_undef(mod.ty_i3());
  for (uint32_t k = 0u; k < 3u; k++) base = b.insert_elt(base, emit_buf_load(mod, b, bp, 2u, mod.c_i32((int32_t)(k * 4u)), mod.ty_i32(), 4u), k);
  ValueId delta = (e.aux != 0u) ? b.binop(Op::Mul, base, b.param(c.tptg_param)) : base;
  return b.binop(Op::Add, b.param(p), delta);
}

ValueId synth_bi_device_index(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &) { return c.mod.c_i32(0); }
ValueId synth_bi_helper_inv(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &)   { return c.b_ptr->simd_is_helper_thread(); }
ValueId synth_bi_sg_lane(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &)      { return get_subgroup_lane_id(c); }
ValueId synth_bi_sg_size(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &)      { return (c.sg_size_param != UINT32_MAX) ? c.b_ptr->param(c.sg_size_param) : c.mod.c_i32(32); }

ValueId synth_bi_sample_pos(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &) {
  return (c.sample_id_param != UINT32_MAX) ? c.b_ptr->get_sample_position(c.b_ptr->param(c.sample_id_param))
                                           : c.b_ptr->make_f2(c.mod.c_float(0.5f), c.mod.c_float(0.5f));
}

ValueId synth_bi_frag_coord(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &) {
  if (c.fragcoord_param == UINT32_MAX) return {};
  Builder &b = *c.b_ptr;
  ValueId fc = b.param(c.fragcoord_param);
  if (!c.fs_sample_rate || c.sample_id_param == UINT32_MAX) return fc;
  ValueId sp = b.get_sample_position(b.param(c.sample_id_param));
  ValueId fx = b.binop(Op::FAdd, b.air_unary("air.floor.f32", b.extract_elt(fc, 0u), false), b.extract_elt(sp, 0u));
  ValueId fy = b.binop(Op::FAdd, b.air_unary("air.floor.f32", b.extract_elt(fc, 1u), false), b.extract_elt(sp, 1u));
  return b.make_f4(fx, fy, b.extract_elt(fc, 2u), b.extract_elt(fc, 3u));
}

ValueId synth_bi_sample_mask_in(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &) {
  if (c.sample_mask_in_param == UINT32_MAX) return {};
  Builder &b = *c.b_ptr;
  ValueId sm = b.param(c.sample_mask_in_param);
  if (c.opts.sample_mask_kill != 0u) sm = b.binop(Op::And, sm, c.mod.c_i32((int32_t)~c.opts.sample_mask_kill));
  if (c.fs_sample_rate && c.sample_id_param != UINT32_MAX) sm = b.binop(Op::And, sm, b.binop(Op::Shl, c.mod.c_i32(1), b.param(c.sample_id_param)));
  return sm;
}

ValueId synth_bi_clip_cull(SpvLowerer &self, LowerCtx &c, uint32_t res_tid, const SynthBuiltinEntry &) {
  TypeId rt_m = self.to_mir_type(c.mod, res_tid);
  return rt_m.valid() ? c.mod.c_zero(rt_m) : c.mod.c_float(0.0f);
}

ValueId synth_bi_sg_mask(SpvLowerer &, LowerCtx &c, uint32_t, const SynthBuiltinEntry &e) {
  ValueId ln = get_subgroup_lane_id(c);
  if (!ln.valid()) return {};
  Module &mod = c.mod; Builder &b = *c.b_ptr;
  ValueId m32 = (e.aux == 0u) ? b.binop(Op::Shl, mod.c_i32(1), ln)
                              : emit_subgroup_prefix_mask(mod, b, ln, e.aux == 2u || e.aux == 3u);
  if (e.aux == 3u || e.aux == 4u) m32 = b.binop(Op::Xor, m32, mod.c_i32(-1));
  ValueId v4 = b.insert_elt(mod.c_zero(mod.ty_i4()), m32, 0u);
  return v4;
}

static constexpr SynthBuiltinEntry kSynthBuiltins[] = {
  { kBiDrawIndex,                synth_bi_const_u32_buf, 0u },
  { kBiDeviceIndex,              synth_bi_device_index,  0u },
  { kBiWorkgroupId,              synth_bi_dispatch_id,   0u },
  { kBiGlobalInvocationId,       synth_bi_dispatch_id,   1u },
  { kBiViewIndex,                synth_bi_const_u32_buf, 1u },
  { kBiSamplePosition,           synth_bi_sample_pos, 0u },
  { kBiFragCoord,                synth_bi_frag_coord, 0u },
  { kBiSampleMask,               synth_bi_sample_mask_in, 0u },
  { kBiHelperInvocation,         synth_bi_helper_inv, 0u },
  { kBiClipDistance,             synth_bi_clip_cull,  0u },
  { kBiCullDistance,             synth_bi_clip_cull,  0u },
  { kBiSubgroupLocalInvocationId,synth_bi_sg_lane,    0u },
  { kBiSubgroupSize,             synth_bi_sg_size,    0u },
  { kBiSubgroupEqMask,           synth_bi_sg_mask,    0u },
  { kBiSubgroupLtMask,           synth_bi_sg_mask,    1u },
  { kBiSubgroupLeMask,           synth_bi_sg_mask,    2u },
  { kBiSubgroupGtMask,           synth_bi_sg_mask,    3u },
  { kBiSubgroupGeMask,           synth_bi_sg_mask,    4u },
};

consteval bool verify_synth_builtins() {
  constexpr size_t N = sizeof(kSynthBuiltins) / sizeof(kSynthBuiltins[0]);
  for (size_t i = 0; i < N; ++i) {
    if (!kSynthBuiltins[i].fn) return false;
    for (size_t j = i + 1; j < N; ++j) {
      if (kSynthBuiltins[i].builtin == kSynthBuiltins[j].builtin) return false;
    }
  }
  return true;
}
static_assert(verify_synth_builtins(), "kSynthBuiltins duplicate/null entry");

static ValueId try_load_synth_builtin(SpvLowerer &self, LowerCtx &c, uint32_t bi, uint32_t res_tid) {
  for (const SynthBuiltinEntry &e : kSynthBuiltins) {
    if (e.builtin == bi) return e.fn(self, c, res_tid, e);
  }
  return {};
}

static void mk_out_alloca(LowerCtx &c, uint32_t key, TypeId ty, ValueId init) {
  ValueId ap = c.b_ptr->alloca_entry(ty, 4u);
  c.b_ptr->store(ap, init, 4u);
  c.out_allocas[key] = ap;
}

static void init_dist_out_agg(SpvLowerer &self, LowerCtx &c, uint32_t count, uint32_t target_bi, uint32_t &out_agg) {
  if (count == 0u) return;
  out_agg = self.alloc_agg_slots(c, bs_mem::Vec<ValueId>(count, c.mod.c_float(0.0f)));
  for (uint32_t vid = 1u; vid < self.id_bound; vid++) {
    if (self.vars[vid].valid && self.vars[vid].sc == kScOutput && self.vars[vid].builtin == (int32_t)target_bi) {
      c.vals[vid].local_agg_id = out_agg;
    }
  }
}

static void init_dist_in_agg(SpvLowerer &self, LowerCtx &c, uint32_t count, const uint32_t params[2],
                             uint32_t target_bi, uint32_t &out_agg) {
  if (count == 0u || params[0] == UINT32_MAX) return;
  Builder &b = *c.b_ptr;
  ValueId v0 = b.param(params[0]);
  ValueId v1 = (params[1] != UINT32_MAX) ? b.param(params[1]) : c.mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f);
  bs_mem::Vec<ValueId> inits;
  inits.reserve(count);
  for (uint32_t k = 0u; k < count; k++) inits.push_back(b.extract_elt((k < 4u) ? v0 : v1, k & 3u));
  out_agg = self.alloc_agg_slots(c, inits);
  for (uint32_t vid = 1u; vid < self.id_bound; vid++) {
    if (self.vars[vid].valid && self.vars[vid].sc == kScInput && self.vars[vid].builtin == (int32_t)target_bi) {
      c.vals[vid].local_agg_id = out_agg;
    }
  }
}

static ValueId lookup_out_bi_init(SpvLowerer &self, LowerCtx &c, uint32_t bi, TypeId expect_ty, ValueId fallback) {
  for (uint32_t vid = 1u; vid < self.id_bound; vid++) {
    const SVar &sv = self.vars[vid];
    if (!sv.valid || sv.sc != kScOutput || sv.builtin != (int32_t)bi || sv.init_id == 0u || sv.init_id >= self.id_bound) continue;
    if (c.vals[sv.init_id].valid && c.vals[sv.init_id].v.valid() && c.mod.value_type(c.vals[sv.init_id].v) == expect_ty) {
      return c.vals[sv.init_id].v;
    }
  }
  return fallback;
}

static ValueId lookup_out_loc_leaf_init(const SpvLowerer &self, const LowerCtx &c, uint32_t v_id, size_t leaf_idx,
                                        TypeId expect_ty, ValueId fallback) {
  const SVar &sv = self.vars[v_id];
  if (sv.init_id == 0u || sv.init_id >= self.id_bound || !c.vals[sv.init_id].valid) return fallback;
  const MVal &iv = c.vals[sv.init_id];
  ValueId cand = (!iv.cols.empty() && leaf_idx < iv.cols.size()) ? iv.cols[leaf_idx] : ((leaf_idx == 0u) ? iv.v : ValueId{});
  return (cand.valid() && c.mod.value_type(cand) == expect_ty) ? cand : fallback;
}

static void init_vs_out_allocas(SpvLowerer &self, LowerCtx &c) {
  Module &mod = c.mod;
  mk_out_alloca(c, 0u, mod.ty_f4(), lookup_out_bi_init(self, c, kBiPosition, mod.ty_f4(), mod.c_f4(0.0f, 0.0f, 0.0f, 1.0f)));
  if (c.has_psize_out) mk_out_alloca(c, 0xFFFFFFFEu, mod.ty_float(), lookup_out_bi_init(self, c, kBiPointSize, mod.ty_float(), mod.c_float(1.0f)));
  if (c.has_layer_out) mk_out_alloca(c, 0xFFFFFFFCu, mod.ty_i32(), lookup_out_bi_init(self, c, kBiLayer, mod.ty_i32(), mod.c_i32(0)));
  if (c.has_vp_out)    mk_out_alloca(c, 0xFFFFFFFBu, mod.ty_i32(), lookup_out_bi_init(self, c, kBiViewportIndex, mod.ty_i32(), mod.c_i32(0)));
  init_dist_out_agg(self, c, c.clip_out_count, kBiClipDistance, c.clip_out_agg_id);
  init_dist_out_agg(self, c, c.cull_out_count, kBiCullDistance, c.cull_out_agg_id);
  for (uint32_t v_id : c.out_locs) {
    IoVarFlat &vf = c.out_flat[v_id];
    if (vf.leaves.empty() && c.opts.disable_rasterization) {
      const SVar &sv = self.vars[v_id];
      (void)self.flatten_io_slots(sv.val_type_id, sv.location, sv.component,
                                  sv.flat, sv.nopersp, sv.centroid, vf.leaves);
    }
    bs_mem::Vec<ValueId> inits;
    inits.reserve(vf.leaves.size());
    for (size_t li = 0u; li < vf.leaves.size(); li++) {
      TypeId ot = self.to_mir_type(mod, vf.leaves[li].elem_tid);
      if (ot.valid()) inits.push_back(lookup_out_loc_leaf_init(self, c, v_id, li, ot, mod.c_zero(ot)));
    }
    vf.agg_id = self.alloc_agg_slots(c, inits);
    c.vals[v_id].local_agg_id = vf.agg_id;
  }
}

static void init_fs_out_allocas(SpvLowerer &self, LowerCtx &c) {
  Module &mod = c.mod;
  init_dist_in_agg(self, c, c.clip_in_count, c.clip_in_param, kBiClipDistance, c.clip_in_agg_id);
  init_dist_in_agg(self, c, c.cull_in_count, c.cull_in_param, kBiCullDistance, c.cull_in_agg_id);
  if (c.has_depth_out) mk_out_alloca(c, 0xFFFFFFFDu, mod.ty_float(), lookup_out_bi_init(self, c, kBiFragDepth, mod.ty_float(), mod.c_float(0.0f)));
  if (c.has_smask_out) mk_out_alloca(c, 0xFFFFFFFAu, mod.ty_i32(), lookup_out_bi_init(self, c, kBiSampleMask, mod.ty_i32(), mod.c_i32(-1)));
  for (uint32_t v_id : c.out_locs) {
    IoVarFlat &vf = c.out_flat[v_id];
    bs_mem::Vec<ValueId> inits;
    inits.reserve(vf.leaves.size());
    for (size_t li = 0u; li < vf.leaves.size(); li++) {
      TypeId ot = self.to_mir_type(mod, vf.leaves[li].elem_tid);
      if (!ot.valid()) continue;
      ValueId dflt = (ot == mod.ty_f4()) ? mod.c_f4(0.0f, 0.0f, 0.0f, 1.0f) : mod.c_zero(ot);
      inits.push_back(lookup_out_loc_leaf_init(self, c, v_id, li, ot, dflt));
    }
    vf.agg_id = self.alloc_agg_slots(c, inits);
    c.vals[v_id].local_agg_id = vf.agg_id;
  }
}

using StageOutInitFn = void (*)(SpvLowerer &self, LowerCtx &c);
struct StageOutInitEntry {
  uint8_t        stage_id;
  StageOutInitFn fn;
};

static constexpr size_t kStageOutInitCount = BS_SMELTER_STAGE_RCALL + 1u;
static constexpr StageOutInitEntry kStageOutInit[kStageOutInitCount] = {
  { BS_SMELTER_STAGE_VS,    init_vs_out_allocas },
  { BS_SMELTER_STAGE_FS,    init_fs_out_allocas },
  { BS_SMELTER_STAGE_CS,    nullptr             },
  { BS_SMELTER_STAGE_TCS,   nullptr             },
  { BS_SMELTER_STAGE_TES,   nullptr             },
  { BS_SMELTER_STAGE_TASK,  nullptr             },
  { BS_SMELTER_STAGE_MESH,  nullptr             },
  { BS_SMELTER_STAGE_GS,    nullptr             },
  { BS_SMELTER_STAGE_RGEN,  nullptr             },
  { BS_SMELTER_STAGE_RCHIT, nullptr             },
  { BS_SMELTER_STAGE_RMISS, nullptr             },
  { BS_SMELTER_STAGE_RAHIT, nullptr             },
  { BS_SMELTER_STAGE_RINT,  nullptr             },
  { BS_SMELTER_STAGE_RCALL, nullptr             },
};

consteval bool verify_stage_out_init() {
  for (size_t i = 0; i < kStageOutInitCount; ++i) {
    if (kStageOutInit[i].stage_id != i) return false;
  }
  return true;
}
static_assert(verify_stage_out_init(), "kStageOutInit index drift");

void SpvLowerer::init_var_ptrs_and_locals(LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  for (uint32_t vid = 1u; vid < id_bound; vid++) {
    if (!vars[vid].valid) continue;
    MVal &mv = vals[vid];
    mv.valid = true;
    mv.is_ptr = true;
    mv.spv_type = vars[vid].ptr_type_id;
    mv.base_var = vid;
    mv.ptr_builtin = vars[vid].builtin; mv.is_coherent = vars[vid].coherent;
    if (vars[vid].sc == kScPushConstant || vars[vid].sc == kScUniform || vars[vid].sc == kScStorageBuffer) {
      mv.addrspace = (is_var_ssbo(vid) || vars[vid].is_ovf_buf) ? 1u : 2u;
      auto hit = c.var_handle.find(vid);
      if (hit != c.var_handle.end() && hit->second.valid()) {
        TypeId hty = mod.value_type(hit->second);
        if (hty.valid() && mod.types[hty.id].kind == TypeKind::Pointer) {
          mv.addrspace = mod.types[hty.id].bits_or_count;
        }
      }
      mv.dyn_byte_off = mod.c_i32(0);
      auto szit = c.var_buf_size.find(vid);
      if (szit != c.var_buf_size.end() && szit->second.valid()) mv.buf_size_val = szit->second;
    } else if (vars[vid].sc == kScWorkgroup && c.var_handle.count(vid)) {
      mv.addrspace = 3u;
      mv.dyn_byte_off = mod.c_i32(0);
    } else if (vars[vid].sc == kScTaskPayloadWorkgroupEXT && c.var_handle.count(vid)) {
      mv.addrspace = (c.task_payload_tg_bytes > 0u) ? 3u : 6u;
      mv.dyn_byte_off = mod.c_i32(0);
    } else if (vars[vid].sc == kScInput) {
      auto fit = c.in_flat.find(vid);
      if (fit != c.in_flat.end() && fit->second.agg_id != UINT32_MAX) {
        mv.local_agg_id = fit->second.agg_id;
      }
    }
  }
  if (!c.embed_mode && c.opts.stage < kStageOutInitCount && kStageOutInit[c.opts.stage].fn) {
    kStageOutInit[c.opts.stage].fn(*this, c);
  }
  for (uint32_t vid = 1u; vid < id_bound; vid++) {
    if (vars[vid].valid && vars[vid].sc == kScPrivate) {
      alloc_local_var(c, vid, vars[vid].ptr_type_id, vars[vid].val_type_id, vars[vid].init_id);
    }
  }
  if (is_rt_stage(c.opts.stage)) init_rt_vars(c);
  c.cur_bb = b.current_block();
}

bool SpvLowerer::load_agg_from_mem(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                                   ValueId byte_off, uint32_t tid, bool is_row_major,
                                   uint32_t mat_stride, bs_mem::Vec<ValueId> &out_leaves) {
  if (tid >= id_bound) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &t = types[tid];
  if (t.kind == STypeKind::Struct) {
    for (uint32_t m = 0u; m < t.members.size(); m++) {
      uint32_t moff = struct_member_offset(tid, m);
      ValueId off = add_off_checked(c, byte_off, moff);
      bool mrm = (m < t.member_row_major.size()) ? t.member_row_major[m] : false;
      uint32_t mms = (m < t.member_mat_stride.size()) ? t.member_mat_stride[m] : 0u;
      if (!load_agg_from_mem(c, base_ptr, addrspace, off, t.members[m], mrm, mms, out_leaves)) return false;
    }
    return true;
  }
  if (t.kind == STypeKind::Array) {
    if (t.count == 0u || t.count > 512u) return false;
    uint32_t stride = t.array_stride ? t.array_stride : natural_layout_size(t.elem);
    for (uint32_t i = 0u; i < t.count; i++) {
      ValueId off = add_off_checked(c, byte_off, i * stride);
      if (!load_agg_from_mem(c, base_ptr, addrspace, off, t.elem, is_row_major, mat_stride, out_leaves)) return false;
    }
    return true;
  }
  if (t.kind == STypeKind::Mat) {
    const SType &ct = types[t.elem];
    if (ct.kind != STypeKind::Vec) return false;
    TypeId col_mt = to_mir_type(mod, t.elem);
    TypeId el_mt = to_mir_type(mod, ct.elem);
    if (!col_mt.valid() || !el_mt.valid()) return false;
    uint32_t eb = type_byte_size(ct.elem);
    uint32_t ms = mat_stride ? mat_stride : natural_layout_size(t.elem);
    if (!is_row_major) {
      for (uint32_t col = 0u; col < t.count; col++) {
        ValueId off = add_off_checked(c, byte_off, col * ms);
        out_leaves.push_back(load_maybe_vec3(c, base_ptr, addrspace, off, t.elem, col_mt));
      }
    } else {
      for (uint32_t col = 0u; col < t.count; col++) {
        ValueId cv = mod.c_undef(col_mt);
        for (uint32_t row = 0u; row < ct.count; row++) {
          ValueId off = add_off_checked(c, byte_off, row * ms + col * eb);
          cv = b.insert_elt(cv, emit_buf_load_checked(c, base_ptr, addrspace, off, el_mt, eb, c.cur_buf_size), row);
        }
        out_leaves.push_back(cv);
      }
    }
    return true;
  }
  TypeId mt = to_mir_type(mod, tid);
  if (!mt.valid()) return false;
  ValueId lv = load_maybe_vec3(c, base_ptr, addrspace, byte_off, tid, mt);
  if (!lv.valid()) return false;
  out_leaves.push_back(lv);
  return true;
}

bool SpvLowerer::store_agg_to_mem(LowerCtx &c, ValueId base_ptr, uint32_t addrspace,
                                  ValueId byte_off, uint32_t tid, bool is_row_major,
                                  uint32_t mat_stride, const bs_mem::Vec<ValueId> &leaves, size_t &cursor) {
  if (tid >= id_bound) return false;
  Builder &b = *c.b_ptr;
  const SType &t = types[tid];
  if (t.kind == STypeKind::Struct) {
    for (uint32_t m = 0u; m < t.members.size(); m++) {
      uint32_t moff = struct_member_offset(tid, m);
      ValueId off = add_off_checked(c, byte_off, moff);
      bool mrm = (m < t.member_row_major.size()) ? t.member_row_major[m] : false;
      uint32_t mms = (m < t.member_mat_stride.size()) ? t.member_mat_stride[m] : 0u;
      if (!store_agg_to_mem(c, base_ptr, addrspace, off, t.members[m], mrm, mms, leaves, cursor)) return false;
    }
    return true;
  }
  if (t.kind == STypeKind::Array) {
    if (t.count == 0u || t.count > 512u) return false;
    uint32_t stride = t.array_stride ? t.array_stride : natural_layout_size(t.elem);
    for (uint32_t i = 0u; i < t.count; i++) {
      ValueId off = add_off_checked(c, byte_off, i * stride);
      if (!store_agg_to_mem(c, base_ptr, addrspace, off, t.elem, is_row_major, mat_stride, leaves, cursor)) return false;
    }
    return true;
  }
  if (t.kind == STypeKind::Mat) {
    const SType &ct = types[t.elem];
    if (ct.kind != STypeKind::Vec) return false;
    uint32_t eb = type_byte_size(ct.elem);
    uint32_t ms = mat_stride ? mat_stride : natural_layout_size(t.elem);
    for (uint32_t col = 0u; col < t.count; col++) {
      if (cursor >= leaves.size()) return false;
      ValueId cv = leaves[cursor++];
      if (!is_row_major) {
        ValueId off = add_off_checked(c, byte_off, col * ms);
        store_maybe_vec3(c, base_ptr, addrspace, off, MVal::scalar(t.elem, cv));
      } else {
        for (uint32_t row = 0u; row < ct.count; row++) {
          ValueId off = add_off_checked(c, byte_off, row * ms + col * eb);
          emit_buf_store_checked(c, base_ptr, addrspace, off, b.extract_elt(cv, row), eb, c.cur_buf_size);
        }
      }
    }
    return true;
  }
  if (cursor >= leaves.size()) return false;
  store_maybe_vec3(c, base_ptr, addrspace, byte_off, MVal::scalar(tid, leaves[cursor++]));
  return true;
}

static MVal load_agg_alloca_ptr(const SpvLowerer &self, LowerCtx &c, const MVal &ptr, uint32_t res_tid) {
  MVal out;
  out.spv_type = res_tid;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const auto &slots = c.agg_allocas[ptr.local_agg_id];
  uint32_t nleaves = self.leaf_count(res_tid);
  if (nleaves == 0u) return out;
  auto load_leaf_at = [&](uint32_t rel_off) -> ValueId {
    uint32_t base = ptr.local_leaf_off + rel_off;
    if (ptr.local_arr_idx.valid() && ptr.local_dyn_count > 0u) {
      ValueId iv = b.coerce_to_i32(ptr.local_arr_idx);
      if (base >= slots.size()) return {};
      TypeId want_pty = mod.value_type(slots[base]);
      ValueId ev = b.load(slots[base], 4u);
      for (uint32_t k = 1u; k < ptr.local_dyn_count; k++) {
        uint32_t step = k * ptr.local_dyn_stride;
        uint32_t si = base + step;
        if (si >= slots.size()) break;
        if (mod.value_type(slots[si]) != want_pty) continue;
        ev = b.select(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)step)), b.load(slots[si], 4u), ev);
      }
      return ev;
    }
    return (base < slots.size()) ? b.load(slots[base], 4u) : ValueId{};
  };
  const SType &rt = self.types[res_tid];
  if (nleaves == 1u && rt.kind != STypeKind::Struct && rt.kind != STypeKind::Array && rt.kind != STypeKind::Mat) {
    ValueId lv = load_leaf_at(0u);
    if (!lv.valid()) return out;
    ValueId ev = extract_vec_elem(mod, b, lv, ptr.ptr_comp, ptr.ptr_dyn_comp);
    if (rt.kind == STypeKind::Ptr) return self.make_ptr_mval(c, res_tid, ev);
    out.v = ev;
    out.valid = out.v.valid();
    return out;
  }
  out.cols.reserve(nleaves);
  for (uint32_t k = 0u; k < nleaves; k++) {
    ValueId lv = load_leaf_at(k);
    if (!lv.valid()) return out;
    out.cols.push_back(lv);
  }
  out.valid = true;
  return out;
}

static bool store_agg_alloca_ptr(const SpvLowerer &self, LowerCtx &c, const MVal &ptr, const MVal &obj) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const auto &slots = c.agg_allocas[ptr.local_agg_id];
  auto store_leaf_at = [&](uint32_t rel_off, ValueId val) -> bool {
    uint32_t base = ptr.local_leaf_off + rel_off;
    if (ptr.local_arr_idx.valid() && ptr.local_dyn_count > 0u) {
      ValueId iv = b.coerce_to_i32(ptr.local_arr_idx);
      if (base >= slots.size()) return false;
      TypeId want_pty = mod.value_type(slots[base]);
      for (uint32_t k = 0u; k < ptr.local_dyn_count; k++) {
        uint32_t step = k * ptr.local_dyn_stride;
        uint32_t si = base + step;
        if (si >= slots.size()) break;
        if (mod.value_type(slots[si]) != want_pty) continue;
        ValueId old_v = b.load(slots[si], 4u);
        ValueId new_v = update_alloca_value(mod, b, old_v, ptr.ptr_comp, ptr.ptr_dyn_comp, val);
        b.store(slots[si], b.select(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)step)), new_v, old_v), 4u);
      }
      return true;
    }
    if (base >= slots.size()) return false;
    store_alloca_elem(mod, b, slots[base], ptr.ptr_comp, ptr.ptr_dyn_comp, val);
    return true;
  };
  if (!obj.cols.empty()) {
    for (uint32_t k = 0u; k < obj.cols.size(); k++) {
      if (!store_leaf_at(k, obj.cols[k])) return false;
    }
    return true;
  }
  ValueId sv = obj.is_ptr ? self.resolve_mem_ptr(c, obj) : obj.v;
  return sv.valid() && store_leaf_at(0u, sv);
}

ValueId SpvLowerer::resolve_mem_ptr(LowerCtx &c, const MVal &pm) const {
  if (!pm.valid || !pm.is_ptr) return {};
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId base;
  if (pm.base_ptr_val.valid()) {
    base = pm.base_ptr_val;
  } else if (pm.base_var < id_bound && c.var_handle.count(pm.base_var)) {
    base = c.var_handle.at(pm.base_var);
  } else if (pm.alloca_ptr.valid()) {
    base = b.cast(Op::BitCast, pm.alloca_ptr, mod.ty_ptr(mod.ty_i8(), 0u));
    if (pm.ptr_comp >= 0 || pm.ptr_dyn_comp.valid()) {
      uint32_t eb = (pm.spv_type < id_bound && types[pm.spv_type].kind == STypeKind::Ptr)
                        ? type_byte_size(types[pm.spv_type].elem) : 4u;
      ValueId idx = pm.ptr_dyn_comp.valid() ? b.coerce_to_i32(pm.ptr_dyn_comp) : mod.c_i32(pm.ptr_comp);
      return b.gep(mod.ty_i8(), base, {b.binop(Op::Mul, idx, mod.c_i32((int32_t)eb))});
    }
    return base;
  } else {
    return {};
  }
  TypeId bty = mod.value_type(base);
  if (!bty.valid() || mod.types[bty.id].kind != TypeKind::Pointer || mod.types[bty.id].elem != mod.ty_i8()) {
    return {};
  }
  if (!pm.dyn_byte_off.valid() || is_const_zero_i32(mod, pm.dyn_byte_off)) return base;
  return b.gep(mod.ty_i8(), base, {pm.dyn_byte_off});
}

MVal SpvLowerer::make_ptr_mval(LowerCtx &c, uint32_t ptr_tid, ValueId ptr_v) const {
  MVal mv;
  if (!ptr_v.valid() || ptr_tid >= id_bound) return mv;
  TypeId pty = c.mod.value_type(ptr_v);
  uint32_t as = (pty.valid() && c.mod.types[pty.id].kind == TypeKind::Pointer)
                    ? c.mod.types[pty.id].bits_or_count
                    : ptr_addrspace_for_spv(ptr_tid);
  mv.valid = true;
  mv.is_ptr = true;
  mv.spv_type = ptr_tid;
  mv.v = ptr_v;
  mv.base_ptr_val = ptr_v;
  mv.addrspace = as;
  mv.dyn_byte_off = c.mod.c_i32(0);
  mv.mat_stride = 0u;
  return mv;
}

static MVal load_buf_mem_ptr(SpvLowerer &self, LowerCtx &c, ValueId bp, const MVal &ptr, uint32_t res_tid) {
  bp = self.resolve_deref_base(c, ptr, bp);
  MVal out;
  out.spv_type = res_tid;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId prev_sz = c.cur_buf_size;
  c.cur_buf_size = ptr.buf_size_val;
  const SType &rt = self.types[res_tid];
  if (rt.kind == STypeKind::Struct || rt.kind == STypeKind::Mat || rt.kind == STypeKind::Array) {
    if (self.load_agg_from_mem(c, bp, ptr.addrspace, ptr.dyn_byte_off,
                               res_tid, ptr.is_row_major, ptr.mat_stride, out.cols)) {
      out.valid = true;
    }
    c.cur_buf_size = prev_sz;
    return out;
  }
  TypeId mt = self.to_mir_type(mod, res_tid);
  if (!mt.valid()) { c.cur_buf_size = prev_sz; return out; }
  if (ptr.row_major_col_stride != 0u && rt.kind == STypeKind::Vec) {
    TypeId emt = self.to_mir_type(mod, rt.elem);
    uint32_t al = self.elem_align_of(rt.elem);
    ValueId vec = mod.c_undef(mt);
    for (uint32_t r = 0u; r < rt.count; r++) {
      ValueId roff = add_off_checked(c, ptr.dyn_byte_off, r * ptr.row_major_col_stride);
      vec = b.insert_elt(vec, emit_buf_load_checked(c, bp, ptr.addrspace, roff, emt, al, c.cur_buf_size), r);
    }
    c.cur_buf_size = prev_sz;
    out.v = vec;
    out.valid = out.v.valid();
    return out;
  }
  ValueId lv = self.load_maybe_vec3(c, bp, ptr.addrspace, ptr.dyn_byte_off, res_tid, mt);
  c.cur_buf_size = prev_sz;
  if (rt.kind == STypeKind::Ptr) return self.make_ptr_mval(c, res_tid, lv);
  out.v = lv;
  out.valid = out.v.valid();
  return out;
}

static bool store_buf_mem_ptr(SpvLowerer &self, LowerCtx &c, ValueId bp, const MVal &ptr, const MVal &obj) {
  bp = self.resolve_deref_base(c, ptr, bp);
  ValueId prev_sz = c.cur_buf_size;
  c.cur_buf_size = ptr.buf_size_val;
  bool ok = false;
  if (!obj.cols.empty()) {
    size_t cur = 0u;
    ok = self.store_agg_to_mem(c, bp, ptr.addrspace, ptr.dyn_byte_off,
                               obj.spv_type, ptr.is_row_major, ptr.mat_stride, obj.cols, cur);
  } else if (ptr.row_major_col_stride != 0u && obj.v.valid() && obj.spv_type < self.id_bound &&
             self.types[obj.spv_type].kind == STypeKind::Vec) {
    const SType &ot = self.types[obj.spv_type];
    uint32_t al = self.elem_align_of(ot.elem);
    for (uint32_t r = 0u; r < ot.count; r++) {
      ValueId roff = add_off_checked(c, ptr.dyn_byte_off, r * ptr.row_major_col_stride);
      emit_buf_store_checked(c, bp, ptr.addrspace, roff, c.b_ptr->extract_elt(obj.v, r), al, c.cur_buf_size);
    }
    ok = true;
  } else if (obj.v.valid() || obj.is_ptr) {
    self.store_maybe_vec3(c, bp, ptr.addrspace, ptr.dyn_byte_off, obj);
    ok = true;
  }
  c.cur_buf_size = prev_sz;
  return ok;
}

static MVal load_base_ptr_val(SpvLowerer &self, LowerCtx &c, const MVal &ptr, uint32_t res_tid) {
  MVal out;
  out.spv_type = res_tid;
  const SType &rt = self.types[res_tid];
  if (rt.kind == STypeKind::AccelStruct || rt.kind == STypeKind::Sampler) {
    out.v = ptr.base_ptr_val;
    out.valid = true;
    return out;
  }
  if (rt.kind == STypeKind::Image) {
    out.v = ptr.base_ptr_val;
    out.img_dim = ptr.img_dim;
    out.img_arrayed = ptr.img_arrayed;
    out.img_is_depth = ptr.img_is_depth;
    out.img_is_storage = ptr.img_is_storage;
    out.img_is_ms = ptr.img_is_ms;
    out.img_elem_kind = ptr.img_elem_kind; out.img_is_coherent = ptr.img_is_coherent;
    out.img_is_non_readable = ptr.img_is_non_readable;
    out.texbuf_shift = ptr.texbuf_shift;
    out.valid = true;
    return out;
  }
  if (rt.kind == STypeKind::SampledImage) {
    out.is_sampled_img = true;
    out.img_val = ptr.base_ptr_val;
    out.smp_val = ptr.base_smp_val;
    out.img_dim = ptr.img_dim;
    out.img_arrayed = ptr.img_arrayed;
    out.img_is_depth = ptr.img_is_depth;
    out.img_is_storage = false;
    out.img_is_ms = ptr.img_is_ms;
    out.img_elem_kind = ptr.img_elem_kind; out.img_is_coherent = ptr.img_is_coherent;
    out.img_is_non_readable = ptr.img_is_non_readable;
    out.valid = out.img_val.valid() && (out.smp_val.valid() || ptr.img_dim == 5u || ptr.img_is_ms);
    return out;
  }
  return load_buf_mem_ptr(self, c, ptr.base_ptr_val, ptr, res_tid);
}

static void fill_img_meta(MVal &out, const SpvLowerer &self, const SType &it, bool is_storage,
                          bool multiview = false, bool uses_dref = false) {
  out.img_dim = it.img_dim;
  out.img_arrayed = (it.img_arrayed != 0u) || (it.img_dim == 6u && multiview);
  out.img_is_storage = is_storage && (it.img_dim != 6u);
  out.img_is_ms = (it.img_ms != 0u);
  if (it.elem < self.id_bound) {
    const SType &et = self.types[it.elem];
    if (et.kind == STypeKind::Int) out.img_elem_kind = et.is_signed ? 2u : 1u;
    out.img_is_depth = is_metal_depth_image(it, et, uses_dref);
  }
}

static MVal load_uc_ptr(const SpvLowerer &self, LowerCtx &c, const SVar &sv, const MVal &ptr, uint32_t res_tid) {
  MVal out;
  out.spv_type = res_tid;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const bool uses_dref = spv_var_uses_dref(self, ptr.base_var);
  auto vh = c.var_handle.find(ptr.base_var);
  ValueId map_ptr = (vh != c.var_handle.end() && vh->second.valid()) ? vh->second : c.bmap_ptr;
  if (sv.is_bindless_img && ptr.bindless_idx.valid() && map_ptr.valid() && c.btex_ptr.valid()) {
    const SType &et = self.types[self.types[sv.val_type_id].elem];
    const SType &it = (et.kind == STypeKind::SampledImage) ? self.types[et.elem] : et;
    ValueId bidx = b.coerce_to_i32(ptr.bindless_idx);
    ValueId lim = emit_buf_load(mod, b, map_ptr, 1u, mod.c_i32(0), mod.ty_i32(), 4u);
    bidx = b.select(b.icmp(ICmpPred::UGt, bidx, lim), lim, bidx);
    ValueId slot = emit_buf_load(mod, b, map_ptr, 1u, b.binop(Op::Add, b.binop(Op::Shl, bidx, mod.c_i32(2)), mod.c_i32(8)), mod.ty_i32(), 4u);
    ParamMeta tmp_pm;
    const SType &iet = (it.elem < self.id_bound) ? self.types[it.elem] : SType{};
    TypeId tpty = describe_tex_param(mod, it, iet, tmp_pm, false, uses_dref);
    ValueId tex_h = emit_buf_load(mod, b, c.btex_ptr, 1u, b.binop(Op::Shl, slot, mod.c_i32(3)), tpty, 8u);
    if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) != 0u) {
      tex_h = b.select(b.icmp(ICmpPred::Eq, slot, mod.c_i32(0)), mod.c_zero(tpty), tex_h);
    }
    fill_img_meta(out, self, it, et.kind == STypeKind::Image && it.img_sampled == 2u, false, uses_dref);
    out.img_is_coherent = sv.coherent;
    out.img_is_non_readable = sv.non_readable;
    if (et.kind == STypeKind::SampledImage) {
      out.is_sampled_img = true;
      out.img_val = tex_h;
      out.smp_val = c.tex_smp_handle[ptr.base_var];
      out.valid = tex_h.valid() && (out.smp_val.valid() || it.img_dim == 5u || it.img_ms != 0u);
      return out;
    }
    out.v = tex_h;
    out.valid = tex_h.valid();
    return out;
  }
  const SType &vt = self.types[sv.val_type_id];
  if (vt.kind == STypeKind::SampledImage) {
    out.is_sampled_img = true;
    out.img_val = c.var_handle[ptr.base_var];
    out.smp_val = c.tex_smp_handle[ptr.base_var];
    fill_img_meta(out, self, self.types[vt.elem], false, false, uses_dref);
    out.valid = true;
    return out;
  }
  out.v = c.var_handle[ptr.base_var];
  if (vt.kind == STypeKind::Image) {
    fill_img_meta(out, self, vt, vt.img_sampled == 2u, c.opts.multiview, uses_dref);
    out.img_is_coherent = sv.coherent; out.img_is_non_readable = sv.non_readable;
    if (c.subpass_rt_in_param.find(ptr.base_var) != c.subpass_rt_in_param.end()) {
      out.is_subpass_rt_in = true;
    }
    if (vt.img_dim == 5u) {
      auto sit = c.var_buf_size.find(ptr.base_var);
      if (sit != c.var_buf_size.end()) out.texbuf_shift = sit->second;
    }
  } else out.img_dim = 0u;
  out.valid = out.v.valid();
  return out;
}

MVal SpvLowerer::load_from_ptr(LowerCtx &c, const MVal &ptr, uint32_t res_tid) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  MVal out;
  out.spv_type = res_tid;
  if (!ptr.valid || !ptr.is_ptr) return out;
  if (is_empty_struct_type(res_tid)) { out.valid = true; return out; }
  if (ptr.alloca_ptr.valid()) {
    ValueId lv = load_alloca_elem(mod, b, ptr.alloca_ptr, ptr.ptr_comp, ptr.ptr_dyn_comp);
    if (types[res_tid].kind == STypeKind::Ptr) return make_ptr_mval(c, res_tid, lv);
    if (c.opts.stage == 1u && lv.valid() && ptr.ptr_comp < 0 && !ptr.ptr_dyn_comp.valid()) {
      auto ait = c.alloca_interp_origin.find(ptr.alloca_ptr.id);
      if (ait != c.alloca_interp_origin.end() && ait->second.param_idx != UINT32_MAX) {
        c.val_interp_origin[lv.id] = ait->second;
      }
    }
    return lv.valid() ? MVal::scalar(res_tid, lv) : out;
  }
  if (ptr.local_agg_id != UINT32_MAX && ptr.local_agg_id < c.agg_allocas.size()) {
    MVal mv = load_agg_alloca_ptr(*this, c, ptr, res_tid);
    if (c.opts.stage == 1u && mv.valid && mv.v.valid() && ptr.ptr_comp < 0 &&
        !ptr.local_arr_idx.valid() && ptr.base_var < id_bound) {
      auto fit = c.in_flat.find(ptr.base_var);
      if (fit != c.in_flat.end() && ptr.local_leaf_off < fit->second.interp_params.size() &&
          fit->second.interp_params[ptr.local_leaf_off] != UINT32_MAX) {
        c.val_interp_origin[mv.v.id] = {
            fit->second.interp_params[ptr.local_leaf_off], mod.value_type(mv.v),
            fit->second.leaves[ptr.local_leaf_off].nopersp};
      }
    }
    return mv;
  }
  if (ptr.embed_io_kind != 0u) return load_embed_io_ptr(c, ptr, res_tid);
  if (ptr.base_ptr_val.valid()) return load_base_ptr_val(*this, c, ptr, res_tid);
  const SVar &sv = vars[ptr.base_var];
  if (!sv.valid) return out;
  if (sv.sc == kScOutput) {
    ValueId ap = find_out_alloca(c, ptr);
    if (!ap.valid()) return out;
    out.v = load_alloca_elem(mod, b, ap, ptr.ptr_comp, ptr.ptr_dyn_comp);
    out.valid = out.v.valid();
    return out;
  }
  if (sv.sc == kScInput) {
    if (c.embed_mode && try_load_embed_builtin(c, sv, ptr, res_tid, out)) return out;
    if (c.embed_mode && try_load_embed_input_array(c, sv, res_tid, out)) return out;
    if (is_rt_stage(c.opts.stage) && try_load_rt_builtin(c, sv, ptr, res_tid, out)) return out;
    ValueId base_v;
    int32_t eff_bi = (sv.builtin >= 0) ? sv.builtin : ptr.ptr_builtin;
    if (eff_bi >= 0) {
      base_v = try_load_synth_builtin(*this, c, (uint32_t)eff_bi, res_tid);
      if (!base_v.valid() && sv.builtin >= 0) {
        const SpvInputBuiltinSpec *bs = spv_lookup_input_builtin((uint32_t)sv.builtin, c.opts.stage);
        if (bs && bs->param_slot && c.*(bs->param_slot) != UINT32_MAX) base_v = b.param(c.*(bs->param_slot));
      }
    }
    if (!base_v.valid()) return out;
    out.v = extract_vec_elem(mod, b, base_v, ptr.ptr_comp, ptr.ptr_dyn_comp);
    out.valid = out.v.valid();
    return out;
  }
  if (sv.sc == kScUniformConstant) return load_uc_ptr(*this, c, sv, ptr, res_tid);
  if (sv.sc == kScPushConstant || sv.sc == kScUniform || sv.sc == kScStorageBuffer ||
      sv.sc == kScWorkgroup || sv.sc == kScTaskPayloadWorkgroupEXT) {
    if (sv.sc == kScWorkgroup) {
      auto sit = c.task_wg_spills.find(ptr.base_var);
      if (sit != c.task_wg_spills.end()) {
        MVal lv = load_task_wg_spill_ptr(c, sit->second, ptr, res_tid, load_buf_mem_ptr);
        return (types[res_tid].kind == STypeKind::Ptr && lv.valid && lv.v.valid()) ? make_ptr_mval(c, res_tid, lv.v) : lv;
      }
    }
    return load_buf_mem_ptr(*this, c, c.var_handle[ptr.base_var], ptr, res_tid);
  }
  return out;
}

bool SpvLowerer::store_to_ptr(LowerCtx &c, const MVal &ptr, const MVal &obj) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const LowerOpts &opts = c.opts;
  auto &var_handle = c.var_handle;
  auto &has_psize_out = c.has_psize_out;
  if (!ptr.valid || !ptr.is_ptr || !obj.valid) return false;
  if (is_empty_struct_type(obj.spv_type)) return true;
  if (ptr.alloca_ptr.valid()) {
    ValueId sv = obj.is_ptr ? resolve_mem_ptr(c, obj) : obj.v;
    if (!sv.valid()) return false;
    store_alloca_elem(mod, b, ptr.alloca_ptr, ptr.ptr_comp, ptr.ptr_dyn_comp, sv);
    if (c.opts.stage == 1u) {
      auto oit = c.val_interp_origin.find(sv.id);
      auto ait = c.alloca_interp_origin.find(ptr.alloca_ptr.id);
      if (ait == c.alloca_interp_origin.end() && ptr.ptr_comp < 0 && !ptr.ptr_dyn_comp.valid() &&
          oit != c.val_interp_origin.end()) {
        c.alloca_interp_origin[ptr.alloca_ptr.id] = oit->second;
      } else {
        c.alloca_interp_origin[ptr.alloca_ptr.id] = LowerCtx::InterpOrigin{};
      }
    }
    return true;
  }
  if (ptr.local_agg_id != UINT32_MAX && ptr.local_agg_id < c.agg_allocas.size()) {
    return store_agg_alloca_ptr(*this, c, ptr, obj);
  }
  if (ptr.embed_io_kind != 0u) return store_embed_io_ptr(c, ptr, obj);
  if (ptr.base_ptr_val.valid()) {
    return store_buf_mem_ptr(*this, c, ptr.base_ptr_val, ptr, obj);
  }
  if (ptr.base_var >= id_bound || !vars[ptr.base_var].valid) return false;
  const SVar &sv = vars[ptr.base_var];
  if (sv.sc == kScOutput) {
    if (c.embed_mode) return lower_embed_output_store(c, ptr, obj);
    if (opts.stage == 6u) return lower_mesh_output_store(c, ptr, obj);
    if (opts.stage == 0u && opts.disable_rasterization) return true;
    if (ptr.ptr_builtin == (int32_t)kBiClipDistance || ptr.ptr_builtin == (int32_t)kBiCullDistance) {
      return true;
    }
    if (ptr.ptr_builtin == (int32_t)kBiPointSize) {
      if (opts.strip_point_size) return true;
      if (!has_psize_out || !obj.v.valid()) AIR_FAIL("store_point_size", 0);
      ValueId ps = b.air_binary("air.fmax.f32", obj.v, mod.c_float(1.0f), true);
      ps = b.air_binary("air.fmin.f32", ps, mod.c_float(511.0f), true);
      ValueId ap = find_out_alloca(c, ptr);
      if (ap.valid()) b.store(ap, ps, 4u);
      return true;
    }
    if (ptr.ptr_builtin == (int32_t)kBiFragDepth) {
      if (early_frag_tests) return true;
      if (!c.has_depth_out || !obj.v.valid()) AIR_FAIL("store_frag_depth", 0);
    }
    if (ptr.ptr_builtin == (int32_t)kBiLayer || ptr.ptr_builtin == (int32_t)kBiViewportIndex) {
      ValueId ap = find_out_alloca(c, ptr);
      if (ap.valid() && obj.v.valid()) b.store(ap, obj.v, 4u);
      return true;
    }
    ValueId ap = find_out_alloca(c, ptr);
    if (!ap.valid() || !obj.v.valid()) {
      AIR_FAIL("out_store_other", (uint32_t)ptr.ptr_builtin);
    }
    store_alloca_elem(mod, b, ap, ptr.ptr_comp, ptr.ptr_dyn_comp, obj.v);
    return true;
  }
  if (is_var_ssbo(ptr.base_var) || sv.sc == kScWorkgroup || sv.sc == kScTaskPayloadWorkgroupEXT) {
    if (sv.sc == kScWorkgroup) {
      auto sit = c.task_wg_spills.find(ptr.base_var);
      if (sit != c.task_wg_spills.end()) return store_task_wg_spill_ptr(c, sit->second, ptr, obj, store_buf_mem_ptr);
    }
    return store_buf_mem_ptr(*this, c, var_handle[ptr.base_var], ptr, obj);
  }
  AIR_FAIL("store_sc", sv.sc);
}

static bool copy_mem_bytes(LowerCtx &c, ValueId db, uint32_t das, ValueId doff, ValueId dsz,
                           ValueId sb, uint32_t sas, ValueId soff, ValueId ssz, uint32_t nbytes,
                           bool dst_coh, bool src_coh) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  bool prev_coh = c.dev_coherent_mem;
  uint32_t off = 0u;
  while (off + 4u <= nbytes) {
    ValueId d_o = (off == 0u) ? doff : (dsz.valid() ? emit_sat_add_u32(mod, b, doff, mod.c_i32((int32_t)off)) : b.binop(Op::Add, doff, mod.c_i32((int32_t)off)));
    ValueId s_o = (off == 0u) ? soff : (ssz.valid() ? emit_sat_add_u32(mod, b, soff, mod.c_i32((int32_t)off)) : b.binop(Op::Add, soff, mod.c_i32((int32_t)off)));
    c.dev_coherent_mem = src_coh;
    ValueId wv = emit_buf_load_checked(c, sb, sas, s_o, mod.ty_i32(), 4u, ssz);
    c.dev_coherent_mem = dst_coh;
    emit_buf_store_checked(c, db, das, d_o, wv, 4u, dsz);
    off += 4u;
  }
  while (off < nbytes) {
    ValueId d_o = (off == 0u) ? doff : (dsz.valid() ? emit_sat_add_u32(mod, b, doff, mod.c_i32((int32_t)off)) : b.binop(Op::Add, doff, mod.c_i32((int32_t)off)));
    ValueId s_o = (off == 0u) ? soff : (ssz.valid() ? emit_sat_add_u32(mod, b, soff, mod.c_i32((int32_t)off)) : b.binop(Op::Add, soff, mod.c_i32((int32_t)off)));
    c.dev_coherent_mem = src_coh;
    ValueId bv = emit_buf_load_checked(c, sb, sas, s_o, mod.ty_i8(), 1u, ssz);
    c.dev_coherent_mem = dst_coh;
    emit_buf_store_checked(c, db, das, d_o, bv, 1u, dsz);
    off += 1u;
  }
  c.dev_coherent_mem = prev_coh;
  return true;
}

static ValueId clamp_local_idx(Module &mod, Builder &b, ValueId iv, uint32_t addrspace, uint32_t count) {
  if (addrspace != 0u || count == 0u) return iv;
  ValueId mx = mod.c_i32((int32_t)(count - 1u));
  return b.select(b.icmp(ICmpPred::UGt, iv, mx), mx, iv);
}

static bool lower_copy_memory_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  if (len < (op == OpCopyMemorySized ? 4u : 3u)) return false;
  uint32_t did = self.words[pos + 1u], sid = self.words[pos + 2u];
  if (did >= self.id_bound || sid >= self.id_bound ||
      !vals[did].valid || !vals[did].is_ptr || !vals[sid].valid || !vals[sid].is_ptr) return false;
  uint32_t elem_tid = self.types[vals[did].spv_type].elem;
  SpvMemAccessInfo dst_ma, src_ma;
  uint32_t next_k = decode_spv_mem_access(self, pos, len, (op == OpCopyMemorySized) ? 4u : 3u, dst_ma);
  if (next_k < len) (void)decode_spv_mem_access(self, pos, len, next_k, src_ma);
  if (src_ma.make_vis) b.atomic_fence(1u, 5u, spv_mem_scope_to_air(src_ma.vis_scope, c.opts.stage));
  const bool src_coh = c.dev_coherent_mem || src_ma.coherent || vals[sid].is_coherent;
  const bool dst_coh = c.dev_coherent_mem || dst_ma.coherent || vals[did].is_coherent;
  if (op == OpCopyMemory || vals[did].local_agg_id != UINT32_MAX || vals[did].alloca_ptr.valid()) {
    bool prev = c.dev_coherent_mem; c.dev_coherent_mem = src_coh;
    MVal lv = self.load_from_ptr(c, vals[sid], elem_tid);
    c.dev_coherent_mem = dst_coh;
    bool ok = lv.valid && self.store_to_ptr(c, vals[did], lv);
    c.dev_coherent_mem = prev;
    if (ok) {
      if (dst_ma.make_avail) b.atomic_fence(1u, 5u, spv_mem_scope_to_air(dst_ma.avail_scope, c.opts.stage));
      return true;
    }
    if (op != OpCopyMemory) return false;
  }
  uint32_t nbytes = 0u;
  if (op == OpCopyMemorySized) {
    uint32_t sz_id = self.words[pos + 3u];
    if (sz_id >= self.id_bound || !self.consts[sz_id].valid) {
      self.fail_reason = "copy_mem_dyn_sz"; self.fail_code = sz_id; self.fail_line = __LINE__;
      return false;
    }
    nbytes = self.consts[sz_id].raw_u32;
  } else {
    nbytes = self.natural_layout_size(elem_tid);
  }
  auto ptr_base = [&](const MVal &pm) -> ValueId {
    if (pm.base_ptr_val.valid()) return pm.base_ptr_val;
    if (pm.base_var < self.id_bound && c.var_handle.count(pm.base_var)) return c.var_handle[pm.base_var];
    return {};
  };
  ValueId db = self.resolve_deref_base(c, vals[did], ptr_base(vals[did]));
  ValueId sb = self.resolve_deref_base(c, vals[sid], ptr_base(vals[sid]));
  if (!db.valid() || !sb.valid() || nbytes == 0u) return false;
  ValueId doff = vals[did].dyn_byte_off.valid() ? vals[did].dyn_byte_off : mod.c_i32(0);
  ValueId soff = vals[sid].dyn_byte_off.valid() ? vals[sid].dyn_byte_off : mod.c_i32(0);
  if (!copy_mem_bytes(c, db, vals[did].addrspace, doff, vals[did].buf_size_val,
                      sb, vals[sid].addrspace, soff, vals[sid].buf_size_val, nbytes, dst_coh, src_coh)) return false;
  if (dst_ma.make_avail) b.atomic_fence(1u, 5u, spv_mem_scope_to_air(dst_ma.avail_scope, c.opts.stage));
  return true;
}

bool SpvLowerer::lower_copy_object(LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rid = words[pos + 2u], oid = words[pos + 3u];
  if (rid >= id_bound || oid >= id_bound || !c.vals[oid].valid) return false;
  c.vals[rid] = c.vals[oid];
  return true;
}

static bool mem_op_var(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u || self.words[pos + 3u] != kScFunction) return false;
  uint32_t ptid = self.words[pos + 1u], vid = self.words[pos + 2u];
  if (vid >= self.id_bound || ptid >= self.id_bound || self.types[ptid].kind != STypeKind::Ptr) return false;
  uint32_t init_id = (len >= 5u) ? self.words[pos + 4u] : 0u;
  if (!self.alloc_local_var(c, vid, ptid, self.types[ptid].elem, init_id)) {
    self.fail_reason = "local_var_ty"; self.fail_code = self.types[ptid].elem; self.fail_line = __LINE__;
    return false;
  }
  return true;
}

static bool step_ac_struct(const SpvLowerer &self, LowerCtx &c, MVal &dst, uint32_t &cur_ty, uint32_t idx_id) {
  const SType &ct = self.types[cur_ty];
  if (!self.consts[idx_id].valid) return false;
  uint32_t m = self.consts[idx_id].raw_u32;
  if (m >= ct.members.size()) return false;
  if (dst.local_agg_id != UINT32_MAX || (c.opts.stage == 6u && dst.mesh_elem_idx.valid())) {
    if (ct.member_bi[m] >= 0) dst.ptr_builtin = ct.member_bi[m];
    uint32_t loff = 0u;
    for (uint32_t mi = 0u; mi < m; mi++) loff += self.leaf_count(ct.members[mi]);
    dst.local_leaf_off += loff;
  } else {
    if (ct.member_bi[m] >= 0) dst.ptr_builtin = ct.member_bi[m];
    if ((ct.member_bi[m] == (int32_t)kBiClipDistance || ct.member_bi[m] == (int32_t)kBiCullDistance) &&
        !dst.base_ptr_val.valid() && dst.base_var < self.id_bound && self.vars[dst.base_var].valid) {
      uint32_t sc = self.vars[dst.base_var].sc;
      bool is_clip = (ct.member_bi[m] == (int32_t)kBiClipDistance);
      uint32_t agg = (sc == kScOutput) ? (is_clip ? c.clip_out_agg_id : c.cull_out_agg_id)
                   : ((sc == kScInput) ? (is_clip ? c.clip_in_agg_id  : c.cull_in_agg_id) : UINT32_MAX);
      if (agg != UINT32_MAX) {
        dst.local_agg_id = agg;
        dst.local_leaf_off = 0u;
        cur_ty = ct.members[m];
        return true;
      }
    }
    uint32_t moff = self.struct_member_offset(cur_ty, m);
    if (dst.dyn_byte_off.valid() && moff > 0u) {
      ValueId md = c.mod.c_i32((int32_t)moff);
      dst.dyn_byte_off = dst.buf_size_val.valid()
                             ? emit_sat_add_u32(c.mod, *c.b_ptr, dst.dyn_byte_off, md)
                             : c.b_ptr->binop(Op::Add, dst.dyn_byte_off, md);
    }
    dst.is_row_major = ct.member_row_major[m];
    dst.mat_stride = ct.member_mat_stride[m]; if (ct.has_coherent_member) dst.is_coherent = true;
  }
  cur_ty = ct.members[m];
  return true;
}

static bool step_ac_leaf_array(const SpvLowerer &self, LowerCtx &c, MVal &dst, const SType &ct, uint32_t idx_id) {
  uint32_t es = self.leaf_count(ct.elem);
  if (es == 0u) return false;
  if (self.consts[idx_id].valid) { dst.local_leaf_off += self.consts[idx_id].raw_u32 * es; return true; }
  Builder &b = *c.b_ptr;
  ValueId iv = b.coerce_to_i32(c.vals[idx_id].v);
  ValueId delta = (es == 1u) ? iv : b.binop(Op::Mul, iv, c.mod.c_i32((int32_t)es));
  if (dst.local_arr_idx.valid()) {
    dst.local_arr_idx = b.binop(Op::Add, dst.local_arr_idx, delta);
    uint32_t span = dst.local_dyn_count * dst.local_dyn_stride;
    dst.local_dyn_stride = es;
    dst.local_dyn_count = (span + es - 1u) / es;
  } else {
    dst.local_arr_idx = delta; dst.local_dyn_stride = es; dst.local_dyn_count = ct.count;
  }
  return true;
}

static bool step_ac_array(SpvLowerer &self, LowerCtx &c, MVal &dst, uint32_t &cur_ty, uint32_t idx_id) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &ct = self.types[cur_ty];
  if (!c.vals[idx_id].valid || !c.vals[idx_id].v.valid()) return false;
  if (!dst.base_ptr_val.valid() && dst.base_var < self.id_bound && c.desc_arr_info.count(dst.base_var)) {
    return self.lower_desc_arr_access(c, dst, idx_id, cur_ty);
  }
  if (c.opts.stage == 6u && dst.base_var < self.id_bound && self.vars[dst.base_var].sc == kScOutput &&
      ct.kind == STypeKind::Array) {
    if (!dst.mesh_elem_idx.valid()) { dst.mesh_elem_idx = b.coerce_to_i32(c.vals[idx_id].v); cur_ty = ct.elem; return true; }
    if (dst.ptr_builtin == (int32_t)kBiClipDistance || dst.ptr_builtin == (int32_t)kBiCullDistance) {
      dst.local_arr_idx = b.coerce_to_i32(c.vals[idx_id].v); cur_ty = ct.elem; return true;
    }
    if (ct.count > 0u && ct.count <= 128u && step_ac_leaf_array(self, c, dst, ct, idx_id)) { cur_ty = ct.elem; return true; }
  }
  if (dst.base_var < self.id_bound && self.vars[dst.base_var].is_bindless_img) {
    dst.bindless_idx = c.vals[idx_id].v; cur_ty = ct.elem; return true;
  }
  if ((dst.ptr_builtin == (int32_t)kBiSampleMask || dst.ptr_builtin == (int32_t)kBiClipDistance ||
       dst.ptr_builtin == (int32_t)kBiCullDistance) &&
      !dst.dyn_byte_off.valid() && dst.local_agg_id == UINT32_MAX) {
    cur_ty = ct.elem; return true;
  }
  if (dst.local_agg_id != UINT32_MAX && ct.kind == STypeKind::Array && ct.count > 0u && ct.count <= 64u) {
    if (!step_ac_leaf_array(self, c, dst, ct, idx_id)) return false;
    cur_ty = ct.elem; return true;
  }
  uint32_t astride = ct.array_stride ? ct.array_stride : self.natural_layout_size(ct.elem);
  if (!dst.dyn_byte_off.valid() || astride == 0u) {
    self.fail_reason = "ac_arr"; self.fail_code = ct.array_stride; self.fail_line = __LINE__;
    return false;
  }
  if (dst.buf_size_val.valid()) {
    dst.dyn_byte_off = emit_sat_mul_add_u32(mod, b, dst.dyn_byte_off, c.vals[idx_id].v,
                                            spv_idx_is_signed(self, c, idx_id), astride);
  } else {
    ValueId iv = clamp_local_idx(mod, b, b.coerce_to_i32(c.vals[idx_id].v), dst.addrspace,
                                 (ct.kind == STypeKind::Array) ? ct.count : 0u);
    dst.dyn_byte_off = b.binop(Op::Add, dst.dyn_byte_off, b.binop(Op::Mul, iv, mod.c_i32((int32_t)astride)));
  }
  cur_ty = ct.elem;
  return true;
}

static bool step_ac_mat(SpvLowerer &self, LowerCtx &c, MVal &dst, uint32_t &cur_ty, uint32_t idx_id) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &ct = self.types[cur_ty];
  if (!c.vals[idx_id].valid || !c.vals[idx_id].v.valid()) return false;
  if (dst.local_agg_id != UINT32_MAX) {
    if (self.consts[idx_id].valid) {
      dst.local_leaf_off += self.consts[idx_id].raw_u32;
    } else {
      ValueId iv = b.coerce_to_i32(c.vals[idx_id].v);
      if (dst.local_arr_idx.valid()) {
        dst.local_arr_idx = b.binop(Op::Add, dst.local_arr_idx, iv);
        dst.local_dyn_count = dst.local_dyn_count * dst.local_dyn_stride;
        dst.local_dyn_stride = 1u;
      } else {
        dst.local_arr_idx = iv;
        dst.local_dyn_stride = 1u;
        dst.local_dyn_count = ct.count;
      }
    }
    cur_ty = ct.elem;
    return true;
  }
  if (c.opts.stage == 6u && dst.mesh_elem_idx.valid() && self.consts[idx_id].valid) {
    dst.local_leaf_off += self.consts[idx_id].raw_u32;
    cur_ty = ct.elem;
    return true;
  }
  if (!dst.dyn_byte_off.valid()) {
    self.fail_reason = "ac_mat"; self.fail_code = dst.is_row_major ? 1u : 0u; self.fail_line = __LINE__;
    return false;
  }
  uint32_t ms = dst.mat_stride ? dst.mat_stride : self.natural_layout_size(ct.elem);
  uint32_t stride = dst.is_row_major ? self.type_byte_size(self.types[ct.elem].elem) : ms;
  if (dst.is_row_major) dst.row_major_col_stride = ms;
  if (dst.buf_size_val.valid()) {
    dst.dyn_byte_off = emit_sat_mul_add_u32(mod, b, dst.dyn_byte_off, c.vals[idx_id].v,
                                            spv_idx_is_signed(self, c, idx_id), stride);
  } else {
    ValueId iv = clamp_local_idx(mod, b, b.coerce_to_i32(c.vals[idx_id].v), dst.addrspace, ct.count);
    dst.dyn_byte_off = b.binop(Op::Add, dst.dyn_byte_off, b.binop(Op::Mul, iv, mod.c_i32((int32_t)stride)));
  }
  cur_ty = ct.elem;
  return true;
}

static bool step_ac_vec(const SpvLowerer &self, LowerCtx &c, MVal &dst, uint32_t &cur_ty, uint32_t idx_id) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &ct = self.types[cur_ty];
  if (dst.dyn_byte_off.valid()) {
    if (!c.vals[idx_id].valid || !c.vals[idx_id].v.valid()) return false;
    uint32_t eb = dst.row_major_col_stride ? dst.row_major_col_stride : self.type_byte_size(ct.elem);
    if (dst.buf_size_val.valid()) {
      dst.dyn_byte_off = emit_sat_mul_add_u32(mod, b, dst.dyn_byte_off, c.vals[idx_id].v,
                                              spv_idx_is_signed(self, c, idx_id), eb);
    } else {
      ValueId iv = clamp_local_idx(mod, b, b.coerce_to_i32(c.vals[idx_id].v), dst.addrspace, ct.count);
      dst.dyn_byte_off = b.binop(Op::Add, dst.dyn_byte_off, b.binop(Op::Mul, iv, mod.c_i32((int32_t)eb)));
    }
    dst.row_major_col_stride = 0u;
  } else if (self.consts[idx_id].valid) {
    dst.ptr_comp = (int32_t)self.consts[idx_id].raw_u32;
  } else if (c.vals[idx_id].valid && c.vals[idx_id].v.valid()) {
    dst.ptr_dyn_comp = c.vals[idx_id].v;
  } else {
    return false;
  }
  cur_ty = ct.elem;
  return true;
}

static bool mem_op_access_chain(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  const bool is_ptr_ac = (op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain);
  if (len < (is_ptr_ac ? 5u : 4u)) return false;
  uint32_t ptid = self.words[pos + 1u], rid = self.words[pos + 2u], bid = self.words[pos + 3u];
  if (rid >= self.id_bound || bid >= self.id_bound || !c.vals[bid].valid || !c.vals[bid].is_ptr) return false;
  MVal dst = c.vals[bid];
  dst.spv_type = ptid;
  uint32_t cur_ty = self.types[c.vals[bid].spv_type].elem;
  uint32_t k_start = 4u;
  if (is_ptr_ac) {
    uint32_t elem_idx_id = self.words[pos + 4u];
    if (elem_idx_id >= self.id_bound || !c.vals[elem_idx_id].valid || !c.vals[elem_idx_id].v.valid()) return false;
    uint32_t pstride = self.types[c.vals[bid].spv_type].array_stride;
    if (pstride == 0u) pstride = self.natural_layout_size(cur_ty);
    if (!dst.dyn_byte_off.valid()) {
      if (!(self.consts[elem_idx_id].valid && self.consts[elem_idx_id].raw_u32 == 0u)) {
        ValueId mp = self.resolve_mem_ptr(c, dst);
        if (!mp.valid()) return false;
        dst = self.make_ptr_mval(c, ptid, mp);
      }
    }
    if (dst.dyn_byte_off.valid()) {
      if (pstride == 0u) return false;
      if (dst.buf_size_val.valid()) {
        dst.dyn_byte_off = emit_sat_mul_add_u32(c.mod, *c.b_ptr, dst.dyn_byte_off, c.vals[elem_idx_id].v,
                                                spv_idx_is_signed(self, c, elem_idx_id), pstride);
      } else {
        ValueId iv = c.b_ptr->coerce_to_i32(c.vals[elem_idx_id].v);
        dst.dyn_byte_off = c.b_ptr->binop(Op::Add, dst.dyn_byte_off,
                                          c.b_ptr->binop(Op::Mul, iv, c.mod.c_i32((int32_t)pstride)));
      }
    }
    k_start = 5u;
  }
  if (!is_ptr_ac && c.embed_mode && self.try_embed_access_chain(c, dst, cur_ty, self.words + pos + 4u, len - 4u)) {
    c.vals[rid] = dst;
    return true;
  }
  for (uint32_t k = k_start; k < len; k++) {
    uint32_t idx_id = self.words[pos + k];
    if (idx_id >= self.id_bound) return false;
    STypeKind ck = self.types[cur_ty].kind;
    if (ck == STypeKind::Struct) {
      if (!step_ac_struct(self, c, dst, cur_ty, idx_id)) return false;
    } else if (ck == STypeKind::Array || ck == STypeKind::RuntimeArray) {
      if (!step_ac_array(self, c, dst, cur_ty, idx_id)) return false;
    } else if (ck == STypeKind::Mat) {
      if (!step_ac_mat(self, c, dst, cur_ty, idx_id)) return false;
    } else if (ck == STypeKind::Vec) {
      if (!step_ac_vec(self, c, dst, cur_ty, idx_id)) return false;
    } else {
      return false;
    }
  }
  c.vals[rid] = dst;
  return true;
}

static bool mem_op_load(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], pid = self.words[pos + 3u];
  if (rid >= self.id_bound || pid >= self.id_bound) return false;
  SpvMemAccessInfo ma;
  (void)decode_spv_mem_access(self, pos, len, 4u, ma);
  if (ma.make_vis) c.b_ptr->atomic_fence(1u, 5u, spv_mem_scope_to_air(ma.vis_scope, c.opts.stage));
  bool prev_coh = c.dev_coherent_mem;
  c.dev_coherent_mem = prev_coh || ma.coherent || c.vals[pid].is_coherent;
  MVal loaded = self.load_from_ptr(c, c.vals[pid], rtid);
  c.dev_coherent_mem = prev_coh;
  if (!loaded.valid) {
    uint32_t bv = c.vals[pid].base_var;
    uint32_t sc = (bv < self.id_bound && self.vars[bv].valid) ? self.vars[bv].sc : 7u;
    self.fail_reason = "load_fail"; self.fail_code = (sc << 8) | (uint32_t)self.types[rtid].kind;
    self.fail_line = __LINE__;
    return false;
  }
  c.vals[rid] = loaded;
  return true;
}

static bool mem_op_store(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 3u) return false;
  uint32_t pid = self.words[pos + 1u], oid = self.words[pos + 2u];
  if (pid >= self.id_bound || oid >= self.id_bound) return false;
  SpvMemAccessInfo ma;
  (void)decode_spv_mem_access(self, pos, len, 3u, ma);
  bool prev_coh = c.dev_coherent_mem;
  c.dev_coherent_mem = prev_coh || ma.coherent || c.vals[pid].is_coherent;
  bool ok = self.store_to_ptr(c, c.vals[pid], c.vals[oid]);
  c.dev_coherent_mem = prev_coh;
  if (ok && ma.make_avail) c.b_ptr->atomic_fence(1u, 5u, spv_mem_scope_to_air(ma.avail_scope, c.opts.stage));
  return ok;
}

static bool mem_op_array_length(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t pid = self.words[pos + 3u], midx = self.words[pos + 4u];
  if (rid >= self.id_bound || pid >= self.id_bound || !c.vals[pid].valid || !c.vals[pid].is_ptr) return false;
  uint32_t st_tid = self.types[c.vals[pid].spv_type].elem;
  if (st_tid >= self.id_bound || self.types[st_tid].kind != STypeKind::Struct ||
      midx >= self.types[st_tid].members.size()) return false;
  uint32_t arr_tid = self.types[st_tid].members[midx];
  uint32_t moff = self.struct_member_offset(st_tid, midx);
  uint32_t stride = self.types[arr_tid].array_stride
                        ? self.types[arr_tid].array_stride
                        : self.natural_layout_size(self.types[arr_tid].elem);
  if (stride == 0u) stride = 4u;
  ValueId buf_b = c.vals[pid].buf_size_val;
  if (!buf_b.valid()) buf_b = self.load_argbuf_buf_size_lazy(c, c.vals[pid]);
  ValueId res = mod.c_i32(0);
  if (buf_b.valid()) {
    ValueId moff_v = mod.c_i32((int32_t)moff);
    ValueId rem = b.select(b.icmp(ICmpPred::UGt, buf_b, moff_v), b.binop(Op::Sub, buf_b, moff_v), mod.c_i32(0));
    res = b.binop(Op::UDiv, rem, mod.c_i32((int32_t)stride));
  }
  c.vals[rid] = MVal::scalar(rtid, res);
  return true;
}

static bool mem_op_copy_object(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  return self.lower_copy_object(c, pos, len);
}

static bool mem_op_texel_ptr(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 6u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t ipid = self.words[pos + 3u], cid = self.words[pos + 4u];
  if (rid >= self.id_bound || ipid >= self.id_bound || cid >= self.id_bound ||
      !c.vals[ipid].valid || !c.vals[ipid].is_ptr || !c.vals[cid].valid || !c.vals[cid].v.valid()) return false;
  uint32_t img_tid = self.types[c.vals[ipid].spv_type].elem;
  MVal im = self.load_from_ptr(c, c.vals[ipid], img_tid);
  if (!im.valid || !im.v.valid()) {
    self.fail_reason = "texel_ptr_img"; self.fail_code = img_tid; self.fail_line = __LINE__;
    return false;
  }
  MVal tp;
  tp.valid = true; tp.is_ptr = true; tp.is_img_texel_ptr = true; tp.spv_type = rtid;
  tp.img_val = im.v; tp.img_dim = im.img_dim; tp.img_arrayed = im.img_arrayed;
  tp.img_elem_kind = im.img_elem_kind; tp.texel_coord = c.vals[cid].v; tp.texbuf_shift = im.texbuf_shift;
  c.vals[rid] = tp;
  return true;
}

static bool mem_op_bda_utop(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t ptid = self.words[pos + 1u], rid = self.words[pos + 2u], aid = self.words[pos + 3u];
  if (rid >= self.id_bound || ptid >= self.id_bound || aid >= self.id_bound ||
      !c.vals[aid].valid || !c.vals[aid].v.valid()) return false;
  if (self.types[ptid].kind != STypeKind::Ptr || self.types[ptid].sc != kScPhysicalStorageBuffer) return false;
  ValueId addr = c.vals[aid].v;
  if (c.mod.value_type(addr) != c.mod.ty_i64()) addr = c.b_ptr->cast(Op::ZExt, addr, c.mod.ty_i64());
  ValueId dev_ptr = c.b_ptr->cast(Op::IntToPtr, addr, c.mod.ty_ptr(c.mod.ty_i8(), 1u));
  if (!dev_ptr.valid()) return false;
  c.vals[rid] = self.make_ptr_mval(c, ptid, dev_ptr);
  return true;
}

static bool mem_op_bda_ptou(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], pid = self.words[pos + 3u];
  if (rid >= self.id_bound || pid >= self.id_bound || !c.vals[pid].valid) return false;
  ValueId pv = self.resolve_mem_ptr(c, c.vals[pid]);
  if (!pv.valid()) return false;
  TypeId dt = self.to_mir_type(c.mod, rtid);
  if (!dt.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, c.b_ptr->cast(Op::PtrToInt, pv, dt));
  return true;
}

static bool mem_op_ptr_cmp_diff(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t p1id = self.words[pos + 3u], p2id = self.words[pos + 4u];
  if (rid >= self.id_bound || p1id >= self.id_bound || p2id >= self.id_bound) return false;
  ValueId p1 = self.resolve_mem_ptr(c, c.vals[p1id]);
  ValueId p2 = self.resolve_mem_ptr(c, c.vals[p2id]);
  if (!p1.valid() || !p2.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId u1 = b.cast(Op::PtrToInt, p1, mod.ty_i64());
  ValueId u2 = b.cast(Op::PtrToInt, p2, mod.ty_i64());
  ValueId res;
  if (op == OpPtrEqual || op == OpPtrNotEqual) {
    res = b.icmp((op == OpPtrEqual) ? ICmpPred::Eq : ICmpPred::Ne, u1, u2);
  } else {
    uint32_t ptid = c.vals[p1id].spv_type;
    uint32_t stride = self.types[ptid].array_stride
                          ? self.types[ptid].array_stride
                          : self.natural_layout_size(self.types[ptid].elem);
    if (stride == 0u) stride = 1u;
    ValueId diff = b.binop(Op::SDiv, b.binop(Op::Sub, u1, u2), mod.c_i64((int64_t)stride));
    TypeId dt = self.to_mir_type(mod, rtid);
    if (!dt.valid()) return false;
    res = b.coerce_int(diff, dt, true);
  }
  c.vals[rid] = MVal::scalar(rtid, res);
  return true;
}

using MemOpFn = bool (*)(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len);
struct MemOpEntry {
  uint16_t op;
  MemOpFn  fn;
};

static constexpr MemOpEntry kMemOpTable[] = {
  { OpVariable,               mem_op_var           },
  { OpImageTexelPointer,      mem_op_texel_ptr     },
  { OpLoad,                   mem_op_load          },
  { OpStore,                  mem_op_store         },
  { OpCopyMemory,             lower_copy_memory_op },
  { OpCopyMemorySized,        lower_copy_memory_op },
  { OpAccessChain,            mem_op_access_chain  },
  { OpInBoundsAccessChain,    mem_op_access_chain  },
  { OpPtrAccessChain,         mem_op_access_chain  },
  { OpArrayLength,            mem_op_array_length  },
  { OpInBoundsPtrAccessChain, mem_op_access_chain  },
  { OpCopyObject,             mem_op_copy_object   },
  { OpConvertPtrToU,          mem_op_bda_ptou      },
  { OpConvertUToPtr,          mem_op_bda_utop      },
  { OpPtrEqual,               mem_op_ptr_cmp_diff  },
  { OpPtrNotEqual,            mem_op_ptr_cmp_diff  },
  { OpPtrDiff,                mem_op_ptr_cmp_diff  },
};

bool SpvLowerer::lower_mem_or_image_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  for (const MemOpEntry &e : kMemOpTable) {
    if (e.op == op) {
      handled = true;
      return e.fn(*this, c, pos, op, len);
    }
  }
  if (op == OpMemoryBarrier || (spv_op_is_atomic(op) && op != 231u)) {
    return lower_atomic_or_barrier_op(c, pos, op, len, handled);
  }
  if (!lower_image_op(c, pos, op, len, handled)) return false;
  if (handled) return true;
  return lower_subgroup_op(c, pos, op, len, handled);
}

}  // namespace forge_air
