/*
 * Blacksmith/smelter/src/smelter_spv_lower.cpp
 * Layer 2: Direct SPIR-V -> Metal 4.0 AIR lowering coordinator (ALU, CFG/Phi,
 * multi-block FunctionCall inliner, SSA/AGX optimization pipeline, and bridge exports).
 */
#include "p_vk_kit_spirv_internal.hpp"
namespace forge_air {

namespace {

ValueId read_stage_out(LowerCtx &c, uint32_t key, ValueId fallback) {
  auto it = c.out_allocas.find(key);
  return (it != c.out_allocas.end()) ? c.b_ptr->load(it->second, 4u) : fallback;
}

void ret_immediate_void(SpvLowerer &self, LowerCtx &c) {
  self.emit_dealloc_ray_queries(c);
  c.b_ptr->ret_void();
}

void ret_defer_or_void(SpvLowerer &self, LowerCtx &c) {
  if (c.opts.stage == BS_SMELTER_STAGE_FS && c.fs_demote_alloca.valid()) {
    if (!c.fs_epilog_bb.valid()) {
      c.fs_epilog_bb = c.b_ptr->new_block();
      c.pending_rets.push_back(c.fs_epilog_bb);
    }
    c.b_ptr->br(c.fs_epilog_bb);
    c.add_edge(c.cur_bb, c.fs_epilog_bb);
    return;
  }
  if (c.out_fields.empty()) {
    self.emit_dealloc_ray_queries(c);
    c.b_ptr->ret_void();
  } else {
    c.pending_rets.push_back(c.cur_bb);
  }
}

void epilog_vs(SpvLowerer &self, LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId p = read_stage_out(c, 0u, mod.c_f4(0.0f, 0.0f, 0.0f, 1.0f));
  if (c.opts.flip_y) p = b.insert_elt(p, b.binop(Op::FSub, mod.c_float(-0.0f), b.extract_elt(p, 1u), true), 1u);
  if (c.out_fields.size() == 1u) {
    b.ret(p);
    return;
  }
  ValueId ret = b.insert_val(mod.c_undef(c.ret_ty), p, 0u);
  if (c.has_psize_out && c.psize_field != UINT32_MAX) {
    ret = b.insert_val(ret, read_stage_out(c, 0xFFFFFFFEu, mod.c_float(1.0f)), c.psize_field);
  }
  if (c.has_layer_out && c.layer_field != UINT32_MAX) {
    ret = b.insert_val(ret, read_stage_out(c, 0xFFFFFFFCu, mod.c_i32(0)), c.layer_field);
  }
  if (c.has_vp_out && c.vp_field != UINT32_MAX) {
    ret = b.insert_val(ret, read_stage_out(c, 0xFFFFFFFBu, mod.c_i32(0)), c.vp_field);
  }
  if (c.clip_out_count > 0u && c.clip_out_field != UINT32_MAX && c.clip_out_agg_id != UINT32_MAX) {
    const auto &cslots = c.agg_allocas[c.clip_out_agg_id];
    ValueId arr = mod.c_undef(mod.ty_array(mod.ty_float(), c.clip_out_count));
    ValueId cv0 = mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f), cv1 = mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = 0u; k < c.clip_out_count && k < cslots.size(); k++) {
      ValueId fv = b.load(cslots[k], 4u);
      arr = b.insert_val(arr, fv, k);
      if (k < 4u) cv0 = b.insert_elt(cv0, fv, k);
      else cv1 = b.insert_elt(cv1, fv, k - 4u);
    }
    ret = b.insert_val(ret, arr, c.clip_out_field);
    if (c.clip_out_vfield[0] != UINT32_MAX) ret = b.insert_val(ret, cv0, c.clip_out_vfield[0]);
    if (c.clip_out_vfield[1] != UINT32_MAX) ret = b.insert_val(ret, cv1, c.clip_out_vfield[1]);
  }
  if (c.cull_out_count > 0u && c.cull_out_agg_id != UINT32_MAX) {
    const auto &cslots = c.agg_allocas[c.cull_out_agg_id];
    ValueId cv0 = mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f), cv1 = mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t k = 0u; k < c.cull_out_count && k < cslots.size(); k++) {
      ValueId fv = b.load(cslots[k], 4u);
      if (k < 4u) cv0 = b.insert_elt(cv0, fv, k);
      else cv1 = b.insert_elt(cv1, fv, k - 4u);
    }
    if (c.cull_out_vfield[0] != UINT32_MAX) ret = b.insert_val(ret, cv0, c.cull_out_vfield[0]);
    if (c.cull_out_vfield[1] != UINT32_MAX) ret = b.insert_val(ret, cv1, c.cull_out_vfield[1]);
  }
  for (uint32_t v_id : c.out_locs) {
    const IoVarFlat &vf = c.out_flat.at(v_id);
    const auto &slots = c.agg_allocas[vf.agg_id];
    for (size_t k = 0u; k < vf.slots.size() && k < slots.size(); k++) {
      ValueId lv = b.load(slots[k], 4u);
      uint32_t i64n = (k < vf.leaves.size()) ? self.io_i64_lanes(vf.leaves[k].elem_tid) : 0u;
      if (i64n > 0u) {
        ValueId lo, hi;
        self.pack_i64_io_val(mod, b, lv, i64n, lo, hi);
        ret = b.insert_val(ret, lo, vf.slots[k]);
        if (hi.valid() && k < vf.slots_hi.size() && vf.slots_hi[k] != UINT32_MAX) {
          ret = b.insert_val(ret, hi, vf.slots_hi[k]);
        }
      } else {
        ret = b.insert_val(ret, lv, vf.slots[k]);
      }
    }
  }
  b.ret(ret);
}

ValueId coerce_fs_rt_lane(Module &mod, Builder &b, ValueId elem, bool src_signed, bool dst_int) {
  TypeId et = mod.value_type(elem);
  const Type &t = mod.types[et.id];
  if (t.kind == TypeKind::Half) elem = b.cast(Op::FPExt, elem, mod.ty_float());
  else if (t.kind == TypeKind::Int && t.bits_or_count != 32u) elem = b.coerce_int(elem, mod.ty_i32(), src_signed);
  TypeId cur = mod.value_type(elem);
  if (dst_int && cur == mod.ty_float()) return b.cast(Op::BitCast, elem, mod.ty_i32());
  if (!dst_int && cur == mod.ty_i32())  return b.cast(Op::BitCast, elem, mod.ty_float());
  return elem;
}

ValueId read_fs_smask(LowerCtx &c) {
  ValueId sm = read_stage_out(c, 0xFFFFFFFAu, c.mod.c_i32(-1));
  if (c.opts.sample_mask_kill != 0u) {
    sm = c.b_ptr->binop(Op::And, sm, c.mod.c_i32((int32_t)~c.opts.sample_mask_kill));
  }
  return sm;
}

void emit_fs_sample_mask_prologue(LowerCtx &c, bool early_frag_tests) {
  if (c.opts.stage != BS_SMELTER_STAGE_FS || c.opts.sample_mask_kill == 0u ||
      c.sample_mask_in_param == UINT32_MAX) return;
  Builder &b = *c.b_ptr;
  ValueId keep_mask = c.mod.c_i32((int32_t)~c.opts.sample_mask_kill);
  ValueId alive = (!early_frag_tests && c.sample_id_param != UINT32_MAX)
                      ? b.binop(Op::And, b.binop(Op::Shl, c.mod.c_i32(1), b.param(c.sample_id_param)), keep_mask)
                      : b.binop(Op::And, b.param(c.sample_mask_in_param), keep_mask);
  ValueId dead  = b.icmp(ICmpPred::Eq, alive, c.mod.c_i32(0));
  BlockId kill_bb = b.new_block(), cont_bb = b.new_block();
  BlockId cur = b.current_block();
  b.cond_br(dead, kill_bb, cont_bb);
  c.add_edge(cur, kill_bb); c.add_edge(cur, cont_bb);
  b.set_block(kill_bb);
  if (early_frag_tests) {
    /* On Apple Silicon Metal 4, air.discard_fragment() inside an [[early_fragment_tests]]
     * fragment shader corrupts post-FS [[sample_mask]] and alphaToCoverage masking.
     * Returning zeroed outputs (smask=0) kills all samples and skips body side effects cleanly. */
    if (c.out_fields.empty()) b.ret_void();
    else                      b.ret(c.mod.c_zero(c.ret_ty));
  } else {
    if (c.fs_demote_alloca.valid()) b.store(c.fs_demote_alloca, c.mod.c_i1(true), 1u);
    else                            b.discard_fragment();
    b.br(cont_bb); c.add_edge(kill_bb, cont_bb);
  }
  b.set_block(cont_bb);
}

enum LogicFmtKind : uint8_t { kLogicNone = 0u, kLogicUnorm, kLogicSnorm, kLogicUint, kLogicSint };

struct LogicFmtSpec {
  LogicFmtKind kind;
  uint8_t      bits[4];
};

constexpr LogicFmtSpec kLogicFmtTable[16] = {
  { kLogicNone,  {  0u,  0u,  0u,  0u } }, /* 0: NONE / SFLOAT / SRGB */
  { kLogicUnorm, {  8u,  8u,  8u,  8u } }, /* 1: UNORM8 */
  { kLogicUnorm, { 16u, 16u, 16u, 16u } }, /* 2: UNORM16 */
  { kLogicSnorm, {  8u,  8u,  8u,  8u } }, /* 3: SNORM8 */
  { kLogicSnorm, { 16u, 16u, 16u, 16u } }, /* 4: SNORM16 */
  { kLogicUnorm, { 10u, 10u, 10u,  2u } }, /* 5: UNORM10_A2 */
  { kLogicUnorm, {  5u,  6u,  5u,  1u } }, /* 6: UNORM565 */
  { kLogicUnorm, {  5u,  5u,  5u,  1u } }, /* 7: UNORM5551 */
  { kLogicUnorm, {  4u,  4u,  4u,  4u } }, /* 8: UNORM4 */
  { kLogicUint,  {  8u,  8u,  8u,  8u } }, /* 9: UINT8 */
  { kLogicUint,  { 16u, 16u, 16u, 16u } }, /* 10: UINT16 */
  { kLogicUint,  { 32u, 32u, 32u, 32u } }, /* 11: UINT32 */
  { kLogicUint,  { 10u, 10u, 10u,  2u } }, /* 12: UINT10_A2 */
  { kLogicSint,  {  8u,  8u,  8u,  8u } }, /* 13: SINT8 */
  { kLogicSint,  { 16u, 16u, 16u, 16u } }, /* 14: SINT16 */
  { kLogicSint,  { 32u, 32u, 32u, 32u } }, /* 15: SINT32 */
};

ValueId emit_logic_op_v4i32(Module &mod, Builder &b, uint8_t op, ValueId s, ValueId d) {
  ValueId all1 = splat_const_i(mod, b, 32u, 4u, -1ll);
  ValueId ns   = b.binop(Op::Xor, s, all1);
  ValueId nd   = b.binop(Op::Xor, d, all1);
  ValueId res  = mod.c_zero(mod.ty_i4());
  auto add_term = [&](uint8_t bit, ValueId lhs, ValueId rhs) {
    if ((op & bit) != 0u) res = b.binop(Op::Or, res, b.binop(Op::And, lhs, rhs));
  };
  add_term(1u, s,  d);
  add_term(2u, s,  nd);
  add_term(4u, ns, d);
  add_term(8u, ns, nd);
  return res;
}

ValueId logic_norm_to_v4i32(Module &mod, Builder &b, ValueId v4f, const LogicFmtSpec &sp) {
  const bool is_s = (sp.kind == kLogicSnorm);
  ValueId out = mod.c_undef(mod.ty_i4());
  for (uint32_t k = 0u; k < 4u; k++) {
    uint32_t bits = sp.bits[k] ? sp.bits[k] : 8u;
    float max_f   = is_s ? (float)((1u << (bits - 1u)) - 1u) : (float)((1u << bits) - 1u);
    ValueId c     = b.extract_elt(v4f, k);
    ValueId lo    = b.air_binary("air.fmax.f32", c, mod.c_float(is_s ? -1.0f : 0.0f), false);
    ValueId cl    = b.air_binary("air.fmin.f32", lo, mod.c_float(1.0f), false);
    ValueId rn    = b.air_unary("air.rint.f32", b.binop(Op::FMul, cl, mod.c_float(max_f)), false);
    ValueId iv    = b.cast(is_s ? Op::FPToSI : Op::FPToUI, rn, mod.ty_i32());
    out = b.insert_elt(out, iv, k);
  }
  return out;
}

ValueId logic_v4i32_to_norm(Module &mod, Builder &b, ValueId v4i, const LogicFmtSpec &sp) {
  const bool is_s = (sp.kind == kLogicSnorm);
  ValueId out = mod.c_undef(mod.ty_f4());
  for (uint32_t k = 0u; k < 4u; k++) {
    uint32_t bits = sp.bits[k] ? sp.bits[k] : 8u;
    ValueId e     = b.extract_elt(v4i, k);
    ValueId fv;
    if (is_s) {
      float inv_f = 1.0f / (float)((1u << (bits - 1u)) - 1u);
      ValueId sh  = mod.c_i32((int32_t)(32u - bits));
      ValueId se  = b.binop(Op::AShr, b.binop(Op::Shl, e, sh), sh);
      fv = b.air_binary("air.fmax.f32", b.binop(Op::FMul, b.cast(Op::SIToFP, se, mod.ty_float()), mod.c_float(inv_f)),
                        mod.c_float(-1.0f), false);
    } else {
      uint32_t mask = (1u << bits) - 1u;
      float inv_f   = 1.0f / (float)mask;
      ValueId mv    = b.binop(Op::And, e, mod.c_i32((int32_t)mask));
      fv = b.binop(Op::FMul, b.cast(Op::UIToFP, mv, mod.ty_float()), mod.c_float(inv_f));
    }
    out = b.insert_elt(out, fv, k);
  }
  return out;
}

ValueId logic_narrow_int(Module &mod, Builder &b, ValueId v4i, const LogicFmtSpec &sp) {
  const bool is_s = (sp.kind == kLogicSint);
  ValueId out = mod.c_undef(mod.ty_i4());
  for (uint32_t k = 0u; k < 4u; k++) {
    uint32_t bits = sp.bits[k];
    ValueId e     = b.extract_elt(v4i, k);
    if (bits > 0u && bits < 32u) {
      if (is_s) {
        ValueId sh = mod.c_i32((int32_t)(32u - bits));
        e = b.binop(Op::AShr, b.binop(Op::Shl, e, sh), sh);
      } else {
        e = b.binop(Op::And, e, mod.c_i32((int32_t)((1u << bits) - 1u)));
      }
    }
    out = b.insert_elt(out, e, k);
  }
  return out;
}

void apply_fs_logic_ops(LowerCtx &c, bs_mem::Vec<ValueId> &rt_vals) {
  if (!c.opts.logic_op_enable || c.fs_logic_fmt.empty()) return;
  Module &mod = c.mod;
  Builder &b  = *c.b_ptr;
  uint8_t op  = c.opts.logic_op & 15u;
  if (op == 3u) return; /* VK_LOGIC_OP_COPY */
  for (const auto &kv : c.fs_logic_fmt) {
    uint32_t fi  = kv.first;
    uint8_t lfmt = kv.second;
    if (fi >= rt_vals.size() || !rt_vals[fi].valid() || lfmt == 0u || lfmt >= 16u) continue;
    const LogicFmtSpec &sp = kLogicFmtTable[lfmt];
    auto pit = c.fs_logic_in_param.find(fi);
    ValueId dst_v = (pit != c.fs_logic_in_param.end()) ? b.param(pit->second) : ValueId{};
    if (op == 5u && dst_v.valid()) { rt_vals[fi] = dst_v; continue; } /* VK_LOGIC_OP_NO_OP */
    const bool is_norm = (sp.kind == kLogicUnorm || sp.kind == kLogicSnorm);
    if (is_norm != (mod.value_type(rt_vals[fi]) == mod.ty_f4())) continue;
    ValueId si = is_norm ? logic_norm_to_v4i32(mod, b, rt_vals[fi], sp) : rt_vals[fi];
    ValueId di = dst_v.valid() ? (is_norm ? logic_norm_to_v4i32(mod, b, dst_v, sp) : dst_v) : mod.c_zero(mod.ty_i4());
    ValueId ri = emit_logic_op_v4i32(mod, b, op, si, di);
    rt_vals[fi] = is_norm ? logic_v4i32_to_norm(mod, b, ri, sp) : logic_narrow_int(mod, b, ri, sp);
  }
}

void emit_fs_demote_epilog(LowerCtx &c) {
  if (!c.fs_demote_alloca.valid()) return;
  Builder &b = *c.b_ptr;
  ValueId dem = b.load(c.fs_demote_alloca, 1u);
  BlockId from_bb = b.current_block();
  BlockId kill_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(dem, kill_bb, done_bb);
  c.add_edge(from_bb, kill_bb);
  c.add_edge(from_bb, done_bb);
  b.set_block(kill_bb);
  b.discard_fragment();
  b.br(done_bb);
  c.add_edge(kill_bb, done_bb);
  b.set_block(done_bb);
  c.cur_bb = done_bb;
}

void epilog_fs(SpvLowerer &self, LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (c.out_fields.empty()) {
    emit_fs_demote_epilog(c);
    b.ret_void();
    return;
  }
  bs_mem::Vec<ValueId> rt_vals(c.out_fields.size());
  for (size_t fi = 0u; fi < c.out_fields.size(); fi++) {
    auto it = c.fs_out_cls.find((uint32_t)fi);
    if (it == c.fs_out_cls.end()) continue;
    bool dst_int = (it->second == 2u || it->second == 3u);
    rt_vals[fi] = dst_int ? mod.c_zero(mod.ty_i4()) : mod.c_f4(0.0f, 0.0f, 0.0f, 1.0f);
  }
  for (uint32_t v_id : c.out_locs) {
    const IoVarFlat &vf = c.out_flat.at(v_id);
    const auto &slots = c.agg_allocas[vf.agg_id];
    for (size_t k = 0u; k < vf.leaves.size() && k < slots.size(); k++) {
      const IoLeafSlot &lf = vf.leaves[k];
      uint32_t fi = vf.slots[k];
      if (fi >= rt_vals.size() || !rt_vals[fi].valid()) continue;
      uint8_t cls = c.fs_out_cls[fi];
      bool dst_int = (cls == 2u || cls == 3u);
      const SType &lt = self.types[lf.elem_tid];
      uint32_t ncomp = (lt.kind == STypeKind::Vec) ? lt.count : 1u;
      uint32_t stid = (lt.kind == STypeKind::Vec) ? lt.elem : lf.elem_tid;
      bool src_signed = (stid < self.types.size() && self.types[stid].kind == STypeKind::Int && self.types[stid].is_signed);
      ValueId ov = b.load(slots[k], 4u);
      for (uint32_t j = 0u; j < ncomp && (lf.component + j) < 4u; j++) {
        ValueId lane = (ncomp == 1u) ? ov : b.extract_elt(ov, j);
        rt_vals[fi] = b.insert_elt(rt_vals[fi], coerce_fs_rt_lane(mod, b, lane, src_signed, dst_int), lf.component + j);
      }
    }
  }
  apply_fs_logic_ops(c, rt_vals);
  ValueId ret{};
  if (c.out_fields.size() == 1u) {
    if (c.has_depth_out && c.out_locs.empty())      ret = read_stage_out(c, 0xFFFFFFFDu, mod.c_float(0.0f));
    else if (c.has_smask_out && c.out_locs.empty()) ret = read_fs_smask(c);
    else                                            ret = rt_vals[0];
  } else {
    ret = mod.c_undef(c.ret_ty);
    for (size_t fi = 0u; fi < rt_vals.size(); fi++) {
      if (rt_vals[fi].valid()) ret = b.insert_val(ret, rt_vals[fi], (uint32_t)fi);
    }
    if (c.has_depth_out && c.depth_field != UINT32_MAX) {
      ret = b.insert_val(ret, read_stage_out(c, 0xFFFFFFFDu, mod.c_float(0.0f)), c.depth_field);
    }
    if (c.has_smask_out && c.smask_field != UINT32_MAX) {
      ret = b.insert_val(ret, read_fs_smask(c), c.smask_field);
    }
  }
  emit_fs_demote_epilog(c);
  b.ret(ret);
}

void ret_mesh(SpvLowerer &self, LowerCtx &c) {
  if (!c.mesh_pos_tg_ptr.valid() && !c.mesh_cull_tg_ptr.valid()) {
    ret_immediate_void(self, c);
    return;
  }
  if (!c.mesh_epilog_bb.valid()) {
    c.mesh_epilog_bb = c.b_ptr->new_block();
    c.pending_rets.push_back(c.mesh_epilog_bb);
  }
  c.b_ptr->br(c.mesh_epilog_bb);
  c.add_edge(c.cur_bb, c.mesh_epilog_bb);
}

void emit_mesh_epilog_cull(const SpvLowerer &self, LowerCtx &c, ValueId mesh, uint32_t wg_tot) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t max_v = self.mesh_max_verts ? self.mesh_max_verts : 1u;
  uint32_t max_p = self.mesh_max_prims ? self.mesh_max_prims : 1u;
  uint32_t vpp = (self.mesh_topology == 2u) ? 1u : ((self.mesh_topology == 1u) ? 2u : 3u);
  ValueId idx_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(idx_al, b.param(c.lidx_param), 4u);
  BlockId vc_bb = b.new_block(), vb_bb = b.new_block(), pc_bb = b.new_block(), pb_bb = b.new_block(), dn_bb = b.new_block();
  b.br(vc_bb); b.set_block(vc_bb);
  ValueId vi = b.load(idx_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, vi, mod.c_i32((int32_t)max_v)), vb_bb, pc_bb);
  b.set_block(vb_bb);
  ValueId vbase = b.binop(Op::Shl, vi, mod.c_i32(5));
  for (uint32_t ch = 0u; ch < 2u; ch++) {
    if (c.mesh_cull_attr_idx[ch] == UINT32_MAX) continue;
    ValueId cv = mod.c_f4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t j = 0u; j < 4u && (ch * 4u + j) < c.mesh_cull_count; j++) {
      ValueId fv = emit_buf_load(mod, b, c.mesh_cull_tg_ptr, 3u, b.binop(Op::Add, vbase, mod.c_i32((int32_t)((ch * 4u + j) * 4u))), mod.ty_float(), 4u);
      cv = b.insert_elt(cv, fv, j);
    }
    b.mesh_set_vtx_data("v4f32", mesh, c.mesh_cull_attr_idx[ch], vi, cv);
  }
  b.store(idx_al, b.binop(Op::Add, vi, mod.c_i32((int32_t)wg_tot)), 4u);
  b.br(vc_bb);
  b.set_block(pc_bb);
  ValueId pi_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(pi_al, b.param(c.lidx_param), 4u);
  BlockId pl_c = b.new_block();
  b.br(pl_c); b.set_block(pl_c);
  ValueId pi = b.load(pi_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, pi, mod.c_i32((int32_t)max_p)), pb_bb, dn_bb);
  b.set_block(pb_bb);
  ValueId pbase = b.binop(Op::Shl, pi, mod.c_i32(2));
  ValueId pvs[3];
  for (uint32_t j = 0u; j < vpp; j++) {
    ValueId iv8 = emit_buf_load(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, pbase, mod.c_i32((int32_t)j)), mod.ty_i8(), 1u);
    pvs[j] = b.binop(Op::Shl, b.cast(Op::ZExt, iv8, mod.ty_i32()), mod.c_i32(5));
  }
  ValueId exp_c = b.icmp(ICmpPred::Ne, emit_buf_load(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, pbase, mod.c_i32(3)), mod.ty_i8(), 1u), mod.c_i8(0u));
  ValueId culled = exp_c;
  for (uint32_t k = 0u; k < c.mesh_cull_count; k++) {
    ValueId all_neg = mod.c_i1(true);
    for (uint32_t j = 0u; j < vpp; j++) {
      ValueId fv = emit_buf_load(mod, b, c.mesh_cull_tg_ptr, 3u, b.binop(Op::Add, pvs[j], mod.c_i32((int32_t)(k * 4u))), mod.ty_float(), 4u);
      all_neg = b.binop(Op::And, all_neg, b.fcmp(FCmpPred::OLt, fv, mod.c_float(0.0f)));
    }
    culled = b.binop(Op::Or, culled, all_neg);
  }
  if (c.opts.poly_point && self.mesh_topology == 0u) {
    ValueId pb = b.binop(Op::Mul, pi, mod.c_i32(3));
    for (int32_t k = 0; k < 3; k++) b.mesh_set_culled(mesh, k ? b.binop(Op::Add, pb, mod.c_i32(k)) : pb, culled);
  } else {
    b.mesh_set_culled(mesh, pi, culled);
  }
  b.store(pi_al, b.binop(Op::Add, pi, mod.c_i32((int32_t)wg_tot)), 4u);
  b.br(pl_c);
  b.set_block(dn_bb);
}

void emit_mesh_epilog_line_vflip(const SpvLowerer &self, LowerCtx &c, ValueId mesh, uint32_t wg_tot) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t max_v = self.mesh_max_verts ? self.mesh_max_verts : 1u;
  uint32_t max_p = self.mesh_max_prims ? self.mesh_max_prims : 1u;
  ValueId pi_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(pi_al, b.param(c.lidx_param), 4u);
  BlockId pc = b.new_block(), pb = b.new_block(), chk = b.new_block(), sw = b.new_block(), nx = b.new_block(), dn = b.new_block();
  b.br(pc); b.set_block(pc);
  ValueId pi = b.load(pi_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, pi, mod.c_i32((int32_t)max_p)), pb, dn);
  b.set_block(pb);
  ValueId pbase = b.binop(Op::Shl, pi, mod.c_i32(2));
  ValueId wr = emit_buf_load(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, pbase, mod.c_i32(2)), mod.ty_i8(), 1u);
  ValueId i0_8 = emit_buf_load(mod, b, c.mesh_idx_tg_ptr, 3u, pbase, mod.ty_i8(), 1u);
  ValueId i1_8 = emit_buf_load(mod, b, c.mesh_idx_tg_ptr, 3u, b.binop(Op::Add, pbase, mod.c_i32(1)), mod.ty_i8(), 1u);
  ValueId i0 = b.cast(Op::ZExt, i0_8, mod.ty_i32());
  ValueId i1 = b.cast(Op::ZExt, i1_8, mod.ty_i32());
  ValueId ok = b.binop(Op::And, b.icmp(ICmpPred::Ne, wr, mod.c_i8(0u)),
               b.binop(Op::And, b.icmp(ICmpPred::Ne, i0, i1),
               b.binop(Op::And, b.icmp(ICmpPred::ULt, i0, mod.c_i32((int32_t)max_v)),
                                b.icmp(ICmpPred::ULt, i1, mod.c_i32((int32_t)max_v)))));
  b.cond_br(ok, chk, nx);
  b.set_block(chk);
  ValueId p0 = emit_buf_load(mod, b, c.mesh_pos_tg_ptr, 3u, b.binop(Op::Shl, i0, mod.c_i32(4)), mod.ty_f4(), 16u);
  ValueId p1 = emit_buf_load(mod, b, c.mesh_pos_tg_ptr, 3u, b.binop(Op::Shl, i1, mod.c_i32(4)), mod.ty_f4(), 16u);
  ValueId x0 = b.extract_elt(p0, 0u), y0 = b.extract_elt(p0, 1u), w0 = b.extract_elt(p0, 3u);
  ValueId x1 = b.extract_elt(p1, 0u), y1 = b.extract_elt(p1, 1u), w1 = b.extract_elt(p1, 3u);
  ValueId pos_w = b.binop(Op::And, b.fcmp(FCmpPred::OGt, w0, mod.c_float(0.0f)), b.fcmp(FCmpPred::OGt, w1, mod.c_float(0.0f)));
  ValueId eq_x  = b.fcmp(FCmpPred::OEq, b.binop(Op::FMul, x0, w1), b.binop(Op::FMul, x1, w0));
  ValueId y_dn  = b.fcmp(c.opts.flip_y ? FCmpPred::OLt : FCmpPred::OGt, b.binop(Op::FMul, y0, w1), b.binop(Op::FMul, y1, w0));
  b.cond_br(b.binop(Op::And, pos_w, b.binop(Op::And, eq_x, y_dn)), sw, nx);
  b.set_block(sw);
  ValueId ibase = b.binop(Op::Shl, pi, mod.c_i32(1));
  b.mesh_set_index(mesh, ibase, i1_8);
  b.mesh_set_index(mesh, b.binop(Op::Add, ibase, mod.c_i32(1)), i0_8);
  b.br(nx);
  b.set_block(nx);
  b.store(pi_al, b.binop(Op::Add, pi, mod.c_i32((int32_t)wg_tot)), 4u);
  b.br(pc);
  b.set_block(dn);
}

void epilog_mesh(SpvLowerer &self, LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if ((!c.mesh_pos_tg_ptr.valid() && !c.mesh_cull_tg_ptr.valid()) ||
      c.mesh_obj_param == UINT32_MAX || c.lidx_param == UINT32_MAX) {
    b.ret_void();
    return;
  }
  uint32_t wg_tot = self.local_size[0] * self.local_size[1] * self.local_size[2];
  if (wg_tot == 0u) wg_tot = 1u;
  uint32_t max_v = self.mesh_max_verts ? self.mesh_max_verts : 1u;
  b.wg_barrier(2u, 5u, 1u);
  ValueId mesh = b.param(c.mesh_obj_param);
  if (c.mesh_pos_tg_ptr.valid()) {
    ValueId vi_slot = b.alloca_entry(mod.ty_i32(), 4u);
    b.store(vi_slot, b.param(c.lidx_param), 4u);
    BlockId cond_bb = b.new_block(), body_bb = b.new_block(), done_bb = b.new_block();
    b.br(cond_bb); b.set_block(cond_bb);
    ValueId vi = b.load(vi_slot, 4u);
    b.cond_br(b.icmp(ICmpPred::ULt, vi, mod.c_i32((int32_t)max_v)), body_bb, done_bb);
    b.set_block(body_bb);
    ValueId pos = emit_buf_load(mod, b, c.mesh_pos_tg_ptr, 3u, b.binop(Op::Shl, vi, mod.c_i32(4)), mod.ty_f4(), 16u);
    if (c.opts.flip_y) pos = b.insert_elt(pos, emit_fneg(mod, b, b.extract_elt(pos, 1u)), 1u);
    b.mesh_set_position(mesh, vi, pos);
    if (c.mesh_default_psize) b.mesh_set_point_size(mesh, vi, mod.c_float(1.0f));
    b.store(vi_slot, b.binop(Op::Add, vi, mod.c_i32((int32_t)wg_tot)), 4u);
    b.br(cond_bb);
    b.set_block(done_bb);
  }
  if (c.mesh_line_vflip && c.mesh_pos_tg_ptr.valid() && c.mesh_idx_tg_ptr.valid()) {
    emit_mesh_epilog_line_vflip(self, c, mesh, wg_tot);
  }
  if (c.mesh_cull_tg_ptr.valid() && c.mesh_idx_tg_ptr.valid() && c.mesh_cull_count > 0u) {
    emit_mesh_epilog_cull(self, c, mesh, wg_tot);
  }
  b.ret_void();
}

using StageOnRetFn  = void (*)(SpvLowerer &self, LowerCtx &c);
using StageEpilogFn = void (*)(SpvLowerer &self, LowerCtx &c);

struct StageRetEntry {
  uint8_t       stage_id;
  StageOnRetFn  on_op_return;
  StageEpilogFn emit_epilogue;
};

constexpr size_t kStageRetCount = BS_SMELTER_STAGE_RCALL + 1u;
constexpr StageRetEntry kStageRetOps[kStageRetCount] = {
  /*  0 VS    */ { BS_SMELTER_STAGE_VS,    ret_defer_or_void,  epilog_vs },
  /*  1 FS    */ { BS_SMELTER_STAGE_FS,    ret_defer_or_void,  epilog_fs },
  /*  2 CS    */ { BS_SMELTER_STAGE_CS,    ret_immediate_void, nullptr   },
  /*  3 TCS   */ { BS_SMELTER_STAGE_TCS,   ret_immediate_void, nullptr   },
  /*  4 TES   */ { BS_SMELTER_STAGE_TES,   ret_immediate_void, nullptr   },
  /*  5 TASK  */ { BS_SMELTER_STAGE_TASK,  ret_immediate_void, nullptr   },
  /*  6 MESH  */ { BS_SMELTER_STAGE_MESH,  ret_mesh,           epilog_mesh },
  /*  7 GS    */ { BS_SMELTER_STAGE_GS,    ret_immediate_void, nullptr   },
  /*  8 RGEN  */ { BS_SMELTER_STAGE_RGEN,  ret_immediate_void, nullptr   },
  /*  9 RCHIT */ { BS_SMELTER_STAGE_RCHIT, ret_immediate_void, nullptr   },
  /* 10 RMISS */ { BS_SMELTER_STAGE_RMISS, ret_immediate_void, nullptr   },
  /* 11 RAHIT */ { BS_SMELTER_STAGE_RAHIT, ret_immediate_void, nullptr   },
  /* 12 RINT  */ { BS_SMELTER_STAGE_RINT,  ret_immediate_void, nullptr   },
  /* 13 RCALL */ { BS_SMELTER_STAGE_RCALL, ret_immediate_void, nullptr   },
};

consteval bool verify_stage_ret_table() {
  for (size_t i = 0; i < kStageRetCount; ++i) {
    if (kStageRetOps[i].stage_id != i || !kStageRetOps[i].on_op_return) return false;
  }
  return true;
}
static_assert(verify_stage_ret_table(), "kStageRetOps index/completeness drift");

ValueId coerce_const_ptr_ty(Module &mod, ValueId v, TypeId want_ty) {
  if (!v.valid() || !want_ty.valid() || mod.value_type(v) == want_ty) return v;
  if (v.id < mod.values.size() && mod.values[v.id].kind == ValueKind::Constant &&
      mod.values[v.id].index < mod.constants.size()) {
    ConstKind ck = mod.constants[mod.values[v.id].index].kind;
    if (ck == ConstKind::Zero) return mod.c_zero(want_ty);
    if (ck == ConstKind::Undef) return mod.c_undef(want_ty);
  }
  return v;
}

ValueId emit_rem_buf_size(Module &mod, Builder &b, const MVal &pm) {
  if (!pm.buf_size_val.valid()) return {};
  if (!pm.dyn_byte_off.valid()) return pm.buf_size_val;
  ValueId ok = b.icmp(ICmpPred::UGt, pm.buf_size_val, pm.dyn_byte_off);
  return b.select(ok, b.binop(Op::Sub, pm.buf_size_val, pm.dyn_byte_off), mod.c_i32(0));
}

ValueId resolve_ptr_before_term(const SpvLowerer &self, LowerCtx &c, BlockId pred_bb,
                                const MVal &pm, ValueId *out_rem_sz = nullptr) {
  auto &insts = c.mod.funcs[c.fn.id].blocks[pred_bb.id].insts;
  if (insts.empty()) return {};
  Inst saved_term = std::move(insts.back());
  insts.pop_back();
  BlockId saved_bb = c.b_ptr->current_block();
  c.b_ptr->set_block(pred_bb);
  ValueId pv = self.resolve_mem_ptr(c, pm);
  if (out_rem_sz) {
    ValueId rsz = emit_rem_buf_size(c.mod, *c.b_ptr, pm);
    *out_rem_sz = rsz.valid() ? rsz : c.mod.c_i32(-1);
  }
  c.b_ptr->set_block(saved_bb);
  insts.push_back(std::move(saved_term));
  return pv;
}

bool is_mem_ptr_sc(uint32_t sc) {
  return sc == kScFunction || sc == kScPrivate || sc == kScStorageBuffer || sc == kScPhysicalStorageBuffer ||
         sc == kScUniform || sc == kScPushConstant || sc == kScWorkgroup || sc == kScTaskPayloadWorkgroupEXT ||
         sc == kScRayPayload || sc == kScIncomingRayPayload || sc == kScCallableData ||
         sc == kScIncomingCallableData || sc == kScHitAttribute || sc == kScShaderRecordBufferKHR;
}

bool lower_select_op(const SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 6u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t cond = self.words[pos + 3u], tv = self.words[pos + 4u], fv = self.words[pos + 5u];
  auto &vals = c.vals;
  if (rid >= self.id_bound || cond >= self.id_bound || tv >= self.id_bound || fv >= self.id_bound) return false;
  if (!vals[cond].valid || !vals[tv].valid || !vals[fv].valid) return false;
  Builder &b = *c.b_ptr;
  if (self.types[rtid].kind == STypeKind::Ptr) {
    ValueId pt = self.resolve_mem_ptr(c, vals[tv]);
    ValueId pf = self.resolve_mem_ptr(c, vals[fv]);
    if (!pt.valid() || !pf.valid()) return false;
    TypeId tty = c.mod.value_type(pt), fty = c.mod.value_type(pf);
    if (tty != fty) {
      ValueId pt2 = coerce_const_ptr_ty(c.mod, pt, fty);
      if (c.mod.value_type(pt2) == fty) pt = pt2;
      else pf = coerce_const_ptr_ty(c.mod, pf, tty);
    }
    MVal pm = self.make_ptr_mval(c, rtid, b.select(vals[cond].v, pt, pf));
    ValueId rt_sz = emit_rem_buf_size(c.mod, b, vals[tv]);
    ValueId rf_sz = emit_rem_buf_size(c.mod, b, vals[fv]);
    if (rt_sz.valid() || rf_sz.valid()) {
      ValueId unb = c.mod.c_i32(-1);
      pm.buf_size_val = b.select(vals[cond].v, rt_sz.valid() ? rt_sz : unb, rf_sz.valid() ? rf_sz : unb);
    }
    if (vals[tv].is_row_major == vals[fv].is_row_major) pm.is_row_major = vals[tv].is_row_major;
    if (vals[tv].mat_stride == vals[fv].mat_stride) pm.mat_stride = vals[tv].mat_stride;
    if (vals[tv].row_major_col_stride == vals[fv].row_major_col_stride) {
      pm.row_major_col_stride = vals[tv].row_major_col_stride;
    }
    vals[rid] = pm;
    return true;
  }
  if (!vals[tv].cols.empty() && vals[tv].cols.size() == vals[fv].cols.size()) {
    MVal res;
    res.valid = true;
    res.spv_type = rtid;
    res.cols.reserve(vals[tv].cols.size());
    for (size_t i = 0u; i < vals[tv].cols.size(); i++) {
      res.cols.push_back(b.select(vals[cond].v, vals[tv].cols[i], vals[fv].cols[i]));
    }
    vals[rid] = std::move(res);
    return true;
  }
  vals[rid] = MVal::scalar(rtid, b.select(vals[cond].v, vals[tv].v, vals[fv].v));
  return true;
}

bool resolve_frame_phis(const SpvLowerer &self, LowerCtx &c, const bs_mem::Vec<PendingPhi> &pphis) {
  Module &mod = c.mod;
  auto &vals = c.vals;
  for (const PendingPhi &pp : pphis) {
    auto &bb_insts = mod.funcs[c.fn.id].blocks[pp.bb.id].insts;
    size_t tidx = SIZE_MAX, sz_tidx = SIZE_MAX;
    for (size_t i = 0u; i < bb_insts.size(); i++) {
      if (bb_insts[i].op == Op::Phi && bb_insts[i].result == pp.phi_v) tidx = i;
      if (pp.size_phi_v.valid() && bb_insts[i].op == Op::Phi && bb_insts[i].result == pp.size_phi_v) sz_tidx = i;
    }
    if (tidx == SIZE_MAX) return false;
    TypeId target_ty = bb_insts[tidx].type;
    for (const auto &kv : pp.in_lbls) {
      uint32_t vid = kv.first, plbl = kv.second;
      uint64_t ek = ((uint64_t)plbl << 32) | (uint64_t)pp.bb.id;
      auto eit = c.spv_edge_preds.find(ek);
      if (eit == c.spv_edge_preds.end()) continue; /* dead/non-branching predecessor */
      if (vid >= self.id_bound || !vals[vid].valid) return false;
      const bool is_ptr_phi = (pp.leaf_idx == UINT32_MAX && vals[vid].is_ptr);
      ValueId fixed_mv;
      if (!is_ptr_phi) {
        fixed_mv = (pp.leaf_idx == UINT32_MAX)
                       ? vals[vid].v
                       : (pp.leaf_idx < vals[vid].cols.size() ? vals[vid].cols[pp.leaf_idx] : ValueId{});
        if (!fixed_mv.valid()) return false;
      }
      for (BlockId actual_pred : eit->second) {
        auto &phi_vec = mod.funcs[c.fn.id].blocks[pp.bb.id].insts[tidx].phi_in;
        bool dup = false;
        for (const PhiIncoming &ex : phi_vec) {
          if (ex.block == actual_pred) { dup = true; break; }
        }
        if (dup) continue;
        ValueId rem_sz{};
        ValueId mv = is_ptr_phi
                         ? coerce_const_ptr_ty(mod, resolve_ptr_before_term(self, c, actual_pred, vals[vid],
                                                                            sz_tidx != SIZE_MAX ? &rem_sz : nullptr), target_ty)
                         : fixed_mv;
        if (!mv.valid()) return false;
        mod.funcs[c.fn.id].blocks[pp.bb.id].insts[tidx].phi_in.push_back({mv, actual_pred});
        if (sz_tidx != SIZE_MAX) {
          mod.funcs[c.fn.id].blocks[pp.bb.id].insts[sz_tidx].phi_in.push_back({rem_sz.valid() ? rem_sz : mod.c_i32(-1), actual_pred});
        }
      }
    }
  }
  return true;
}

bool cfg_nop(SpvLowerer &, LowerCtx &, uint32_t, uint32_t, uint32_t, bool) { return true; }

void on_spv_label_enter(LowerCtx &c, uint32_t lbl) {
  c.pending_sel_merge_lbl  = 0u;
  c.pending_loop_merge_lbl = 0u;
  size_t w = 0u;
  for (size_t i = 0u; i < c.active_non_sel_merges.size(); i++) {
    if (c.active_non_sel_merges[i] != lbl) c.active_non_sel_merges[w++] = c.active_non_sel_merges[i];
  }
  c.active_non_sel_merges.resize(w);
}

bool cfg_sel_merge(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len >= 2u) c.pending_sel_merge_lbl = self.words[pos + 1u];
  return true;
}

bool cfg_loop_merge(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len >= 2u) c.pending_loop_merge_lbl = self.words[pos + 1u];
  c.pending_sel_merge_lbl = 0u;
  return true;
}

void propagate_sel_demote_targets(LowerCtx &c, uint32_t sm, uint32_t t_lbl, BlockId t_bb,
                                  uint32_t f_lbl, BlockId f_bb) {
  if (!c.active_non_sel_merges.empty()) return;
  auto oit = c.demote_targets.find(c.cur_spv_label);
  const bool has_outer = (oit != c.demote_targets.end());
  const LowerCtx::DemoteTarget outer = has_outer ? oit->second : LowerCtx::DemoteTarget{};
  if (sm != 0u && f_lbl == sm && t_lbl != sm) {
    c.demote_targets[t_lbl] = { c.cur_spv_label, sm, f_bb };
    if (has_outer && sm != outer.merge_lbl && c.demote_targets.find(sm) == c.demote_targets.end()) {
      c.demote_targets[sm] = outer;
    }
  } else if (sm != 0u && t_lbl == sm && f_lbl != sm) {
    c.demote_targets[f_lbl] = { c.cur_spv_label, sm, t_bb };
    if (has_outer && sm != outer.merge_lbl && c.demote_targets.find(sm) == c.demote_targets.end()) {
      c.demote_targets[sm] = outer;
    }
  } else if (has_outer) {
    if (t_lbl != outer.merge_lbl && c.demote_targets.find(t_lbl) == c.demote_targets.end()) {
      c.demote_targets[t_lbl] = outer;
    }
    if (f_lbl != outer.merge_lbl && c.demote_targets.find(f_lbl) == c.demote_targets.end()) {
      c.demote_targets[f_lbl] = outer;
    }
    if (sm != 0u && sm != outer.merge_lbl && c.demote_targets.find(sm) == c.demote_targets.end()) {
      c.demote_targets[sm] = outer;
    }
  }
}

bool cfg_is_helper(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 3u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  if (rid >= self.id_bound) return false;
  ValueId h = c.b_ptr->simd_is_helper_thread();
  if (c.fs_demote_alloca.valid()) {
    h = c.b_ptr->binop(Op::Or, h, c.b_ptr->load(c.fs_demote_alloca, 1u));
  }
  c.vals[rid] = MVal::scalar(rtid, h);
  return true;
}

bool cfg_expect(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 5u) return false;
  uint32_t rid = self.words[pos + 2u], aid = self.words[pos + 3u];
  if (rid >= self.id_bound || aid >= self.id_bound || !c.vals[aid].valid) return false;
  c.vals[rid] = c.vals[aid];
  return true;
}

bool cfg_select(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  return lower_select_op(self, c, pos, len);
}

bool cfg_phi(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 5u || ((len - 3u) & 1u) != 0u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  if (rid >= self.id_bound || rtid >= self.id_bound) return false;
  bs_mem::Vec<std::pair<uint32_t, uint32_t>> in_lbls;
  in_lbls.reserve((len - 3u) / 2u);
  for (uint32_t k = 3u; k + 1u < len; k += 2u) {
    if (c.label_to_bb.find(self.words[pos + k + 1u]) == c.label_to_bb.end()) return false;
    in_lbls.push_back({self.words[pos + k], self.words[pos + k + 1u]});
  }
  TypeId mt = self.to_mir_type(c.mod, rtid);
  if (mt.valid()) {
    ValueId pv = c.b_ptr->phi(mt, {});
    ValueId sz_pv{};
    bool is_rob_ptr = (self.types[rtid].kind == STypeKind::Ptr) &&
                      ((c.opts.robust_flags & (BS_SMELTER_ROBUST_UBO | BS_SMELTER_ROBUST_SSBO)) != 0u);
    if (is_rob_ptr) sz_pv = c.b_ptr->phi(c.mod.ty_i32(), {});
    c.pending_phis.push_back({c.cur_bb, pv, UINT32_MAX, std::move(in_lbls), sz_pv});
    MVal pm = (self.types[rtid].kind == STypeKind::Ptr) ? self.make_ptr_mval(c, rtid, pv) : MVal::scalar(rtid, pv);
    if (sz_pv.valid()) pm.buf_size_val = sz_pv;
    c.vals[rid] = pm;
    return true;
  }
  bs_mem::Vec<uint32_t> ltids;
  if (!self.collect_leaf_types(rtid, ltids) || ltids.empty()) return false;
  MVal res; res.valid = true; res.spv_type = rtid; res.cols.reserve(ltids.size());
  for (uint32_t li = 0u; li < ltids.size(); li++) {
    TypeId lmt = self.to_mir_type(c.mod, ltids[li]);
    if (!lmt.valid()) return false;
    ValueId pv = c.b_ptr->phi(lmt, {});
    c.pending_phis.push_back({c.cur_bb, pv, li, in_lbls});
    res.cols.push_back(pv);
  }
  c.vals[rid] = std::move(res);
  return true;
}

bool cfg_branch(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 2u) return false;
  uint32_t dst_lbl = self.words[pos + 1u];
  auto it = c.label_to_bb.find(dst_lbl);
  if (it == c.label_to_bb.end()) return false;
  if (c.pending_loop_merge_lbl != 0u) {
    c.active_non_sel_merges.push_back(c.pending_loop_merge_lbl);
    c.pending_loop_merge_lbl = 0u;
  } else if (c.active_non_sel_merges.empty()) {
    auto dit = c.demote_targets.find(c.cur_spv_label);
    if (dit != c.demote_targets.end() && dst_lbl != dit->second.merge_lbl &&
        c.demote_targets.find(dst_lbl) == c.demote_targets.end()) {
      c.demote_targets[dst_lbl] = dit->second;
    }
  }
  c.pending_sel_merge_lbl = 0u;
  c.b_ptr->br(it->second);
  c.record_spv_edge(c.cur_spv_label, c.cur_bb, it->second);
  c.bb_terminated = true;
  return true;
}

bool cfg_branch_cond(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 4u) return false;
  uint32_t cid = self.words[pos + 1u];
  uint32_t t_lbl = self.words[pos + 2u], f_lbl = self.words[pos + 3u];
  auto it0 = c.label_to_bb.find(t_lbl);
  auto it1 = c.label_to_bb.find(f_lbl);
  if (cid >= self.id_bound || !c.vals[cid].valid || !c.vals[cid].v.valid() ||
      it0 == c.label_to_bb.end() || it1 == c.label_to_bb.end()) return false;
  uint32_t sm = c.pending_sel_merge_lbl;
  uint32_t lm = c.pending_loop_merge_lbl;
  c.pending_sel_merge_lbl  = 0u;
  c.pending_loop_merge_lbl = 0u;
  if (lm != 0u) c.active_non_sel_merges.push_back(lm);
  else          propagate_sel_demote_targets(c, sm, t_lbl, it0->second, f_lbl, it1->second);
  c.b_ptr->cond_br(c.vals[cid].v, it0->second, it1->second);
  c.record_spv_edge(c.cur_spv_label, c.cur_bb, it0->second);
  c.record_spv_edge(c.cur_spv_label, c.cur_bb, it1->second);
  c.bb_terminated = true;
  return true;
}

bool cfg_switch(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 3u) return false;
  uint32_t sid = self.words[pos + 1u];
  auto it_def = c.label_to_bb.find(self.words[pos + 2u]);
  if (sid >= self.id_bound || !c.vals[sid].valid || !c.vals[sid].v.valid() || it_def == c.label_to_bb.end()) return false;
  if (c.pending_loop_merge_lbl != 0u) c.active_non_sel_merges.push_back(c.pending_loop_merge_lbl);
  else if (c.pending_sel_merge_lbl != 0u) c.active_non_sel_merges.push_back(c.pending_sel_merge_lbl);
  c.pending_loop_merge_lbl = 0u;
  c.pending_sel_merge_lbl  = 0u;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (len == 3u) {
    b.br(it_def->second);
    c.record_spv_edge(c.cur_spv_label, c.cur_bb, it_def->second);
  } else {
    uint32_t sw_bits = self.types[c.vals[sid].spv_type].bits;
    uint32_t step = (sw_bits == 64u) ? 3u : 2u;
    BlockId from_bb = c.cur_bb;
    for (uint32_t k = 3u; k + step <= len; k += step) {
      auto it_t = c.label_to_bb.find(self.words[pos + k + (step - 1u)]);
      if (it_t == c.label_to_bb.end()) return false;
      ValueId lit_c = (sw_bits == 64u) ? mod.c_i64((int64_t)((uint64_t)self.words[pos + k] | ((uint64_t)self.words[pos + k + 1u] << 32)))
                    : (sw_bits == 16u) ? mod.c_i16((uint16_t)self.words[pos + k])
                    : (sw_bits == 8u)  ? mod.c_i8((uint8_t)self.words[pos + k])
                                       : mod.c_i32((int32_t)self.words[pos + k]);
      bool is_last = (k + step >= len);
      BlockId next_bb = is_last ? it_def->second : b.new_block();
      b.cond_br(b.icmp(ICmpPred::Eq, c.vals[sid].v, lit_c), it_t->second, next_bb);
      c.record_spv_edge(c.cur_spv_label, from_bb, it_t->second);
      if (is_last) c.record_spv_edge(c.cur_spv_label, from_bb, next_bb);
      else { c.add_edge(from_bb, next_bb); b.set_block(next_bb); from_bb = next_bb; }
    }
  }
  c.bb_terminated = true;
  return true;
}

bool cfg_discard(SpvLowerer &self, LowerCtx &c, uint32_t, uint32_t op, uint32_t, bool in_helper) {
  if (op == OpDemoteToHelperInvocation && c.fs_demote_alloca.valid()) {
    c.b_ptr->store(c.fs_demote_alloca, c.mod.c_i1(true), 1u);
    return true;
  }
  c.b_ptr->discard_fragment();
  if (op != OpKill && op != OpTerminateInvocation) return true;
  if (c.opts.stage == BS_SMELTER_STAGE_FS && c.active_non_sel_merges.empty()) {
    auto dit = c.demote_targets.find(c.cur_spv_label);
    if (dit != c.demote_targets.end() && dit->second.merge_bb.valid()) {
      c.b_ptr->br(dit->second.merge_bb);
      c.record_spv_edge(dit->second.header_lbl, c.cur_bb, dit->second.merge_bb);
      c.bb_terminated = true;
      return true;
    }
  }
  if (in_helper) {
    c.b_ptr->br(c.helper_ret_bb);
    c.add_edge(c.cur_bb, c.helper_ret_bb);
  } else if (c.embed_mode) {
    self.emit_dealloc_ray_queries(c);
    c.b_ptr->br(c.embed_ret_bb);
    c.add_edge(c.cur_bb, c.embed_ret_bb);
  } else {
    self.emit_dealloc_ray_queries(c);
    if (!c.ret_ty.valid() || c.ret_ty == c.mod.ty_void()) c.b_ptr->ret_void();
    else c.b_ptr->ret(c.mod.c_zero(c.ret_ty));
  }
  c.bb_terminated = true;
  return true;
}

bool cfg_unreachable(SpvLowerer &, LowerCtx &c, uint32_t, uint32_t, uint32_t, bool in_helper) {
  if (in_helper) { c.b_ptr->br(c.helper_ret_bb); c.add_edge(c.cur_bb, c.helper_ret_bb); }
  else if (c.embed_mode) { c.b_ptr->br(c.embed_ret_bb); c.add_edge(c.cur_bb, c.embed_ret_bb); }
  else if (!c.ret_ty.valid() || c.ret_ty == c.mod.ty_void()) c.b_ptr->ret_void();
  else c.b_ptr->ret(c.mod.c_zero(c.ret_ty));
  c.bb_terminated = true;
  return true;
}

bool cfg_return(SpvLowerer &self, LowerCtx &c, uint32_t, uint32_t, uint32_t, bool in_helper) {
  if (in_helper) {
    c.b_ptr->br(c.helper_ret_bb); c.add_edge(c.cur_bb, c.helper_ret_bb); c.helper_any_ret = true;
  } else if (c.embed_mode) {
    self.emit_dealloc_ray_queries(c); c.b_ptr->br(c.embed_ret_bb); c.add_edge(c.cur_bb, c.embed_ret_bb);
  } else if (c.opts.stage < kStageRetCount) {
    kStageRetOps[c.opts.stage].on_op_return(self, c);
  } else {
    ret_immediate_void(self, c);
  }
  c.bb_terminated = true;
  return true;
}

bool cfg_return_val(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool in_helper) {
  if (!in_helper || len < 2u) { self.fail_reason = "spv_op"; self.fail_code = OpReturnValue; self.fail_line = __LINE__; return false; }
  uint32_t rvid = self.words[pos + 1u];
  if (rvid >= self.id_bound || !c.vals[rvid].valid) return false;
  if (!c.helper_ret_allocas.empty()) {
    if (!c.vals[rvid].cols.empty()) {
      if (c.vals[rvid].cols.size() != c.helper_ret_allocas.size()) return false;
      for (size_t i = 0u; i < c.helper_ret_allocas.size(); i++) c.b_ptr->store(c.helper_ret_allocas[i], c.vals[rvid].cols[i], 4u);
    } else if (c.helper_ret_allocas.size() == 1u) {
      ValueId rv = c.vals[rvid].is_ptr ? self.resolve_mem_ptr(c, c.vals[rvid]) : c.vals[rvid].v;
      if (!rv.valid()) return false;
      TypeId want_ty = c.mod.types[c.mod.value_type(c.helper_ret_allocas[0]).id].elem;
      c.b_ptr->store(c.helper_ret_allocas[0], coerce_const_ptr_ty(c.mod, rv, want_ty), 4u);
    } else {
      return false;
    }
  } else if (c.helper_opaque_ret) {
    *c.helper_opaque_ret = c.vals[rvid];
  }
  c.b_ptr->br(c.helper_ret_bb); c.add_edge(c.cur_bb, c.helper_ret_bb);
  c.helper_any_ret = true; c.bb_terminated = true;
  return true;
}

bool cfg_barrier(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  uint32_t exec_scope = (len >= 2u) ? spv_const_u32(self, self.words[pos + 1u], 2u) : 2u;
  uint32_t mem_scope  = (len >= 3u) ? spv_const_u32(self, self.words[pos + 2u], 2u) : 2u;
  uint32_t sem        = (len >= 4u) ? spv_const_u32(self, self.words[pos + 3u], 0u) : 0u;
  const uint32_t air_mscope = spv_mem_scope_to_air(mem_scope, c.opts.stage);
  const bool need_fence = (sem != 0u) &&
      (air_mscope == 2u || exec_scope == 4u || (exec_scope == 3u && air_mscope == 1u));
  if (need_fence) emit_spv_sem_fence(*c.b_ptr, mem_scope, sem, c.opts.stage, true);
  if (exec_scope != 4u) {
    const bool has_tg = spv_stage_has_tg(c.opts.stage);
    uint32_t mflags = (sem != 0u) ? spv_mem_sem_to_air_flags(sem, c.opts.stage)
                                  : (has_tg ? 2u : 1u);
    if (c.opts.stage == BS_SMELTER_STAGE_TCS) mflags |= 2u; /* SPIR-V TCS OpControlBarrier implicitly syncs Output (_tg_tcs) */
    if (!c.task_wg_spills.empty() && (mflags & 2u) != 0u) mflags |= 1u;
    if (c.opts.stage == BS_SMELTER_STAGE_TASK && c.task_payload_param != UINT32_MAX &&
        !c.task_payload_tg_ptr.valid() && (mflags & 2u) != 0u) {
      mflags |= 16u; /* mem_object_data for direct addrspace(6) TaskPayloadWorkgroupEXT */
    }
    if (c.has_img_read && has_tg) mflags |= 4u;
    if (exec_scope == 3u) c.b_ptr->simdgroup_barrier(mflags, 5u, 4u);
    else c.b_ptr->wg_barrier(mflags, 5u, 1u);
  }
  if (need_fence) emit_spv_sem_fence(*c.b_ptr, mem_scope, sem, c.opts.stage, false);
  return true;
}

bool is_spv_img_read(uint16_t op) {
  return (op >= OpImageSampleImplicitLod && op <= OpImageRead);
}

bool is_spv_img_sync(uint16_t op) {
  return op == OpControlBarrier || op == OpMemoryBarrier || spv_op_is_atomic(op);
}

void scan_img_fence_flags(const SpvLowerer &self, bool &has_read, bool &has_sync) {
  has_read = false;
  has_sync = false;
  SpvCursor cur;
  if (!spv_cursor_init(&cur, self.words, self.word_count)) { has_read = true; has_sync = true; return; }
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (is_spv_img_read(ins.op)) has_read = true;
    if (is_spv_img_sync(ins.op)) has_sync = true;
    if (has_read && has_sync) return;
  }
}

bool is_spv_ptr_val_op(uint16_t op) {
  return op == OpVariable || op == OpFunctionParameter || op == OpAccessChain ||
         op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpCopyObject ||
         op == OpBitcast || op == OpSelect || op == OpPhi;
}

void scan_fs_demote_policy(const SpvLowerer &self, bool &has_demote, bool &has_write_se) {
  has_demote = false;
  has_write_se = false;
  SpvCursor cur;
  if (!spv_cursor_init(&cur, self.words, self.word_count)) { has_write_se = true; return; }
  bs_mem::Vec<uint8_t> ptr_local(self.id_bound, 0u);
  for (uint32_t vid = 0u; vid < self.id_bound; vid++) {
    if (!self.vars[vid].valid) continue;
    uint32_t sc = self.vars[vid].sc;
    if (sc == kScFunction || sc == kScPrivate || sc == kScOutput) ptr_local[vid] = 1u;
  }
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (ins.op == OpDemoteToHelperInvocation) { has_demote = true; continue; }
    if (ins.op == OpImageWrite || is_spv_img_sync(ins.op) || spv_op_is_subgroup(ins.op) ||
        ins.op == OpIsHelperInvocationEXT || ins.op == OpIsHelperInvocationLegacyEXT ||
        ins.op == OpCopyMemory || ins.op == OpCopyMemorySized) {
      has_write_se = true;
      continue;
    }
    if (is_spv_ptr_val_op(ins.op) && ins.len >= 3u) {
      uint32_t tid = self.words[ins.pos + 1u], rid = self.words[ins.pos + 2u];
      if (tid < self.id_bound && rid < self.id_bound && self.types[tid].kind == STypeKind::Ptr) {
        uint32_t sc = self.types[tid].sc;
        if (sc == kScFunction || sc == kScPrivate || sc == kScOutput) ptr_local[rid] = 1u;
      }
    }
    if (ins.op == OpStore && ins.len >= 3u) {
      uint32_t dst = self.words[ins.pos + 1u];
      if (dst >= self.id_bound || ptr_local[dst] == 0u) has_write_se = true;
    }
  }
}

void init_fs_demote_flag(const SpvLowerer &self, LowerCtx &c) {
  if (c.opts.stage != BS_SMELTER_STAGE_FS || c.embed_mode) return;
  bool has_demote = false, has_write_se = false;
  scan_fs_demote_policy(self, has_demote, has_write_se);
  if (!has_demote || has_write_se) return;
  c.fs_demote_alloca = c.b_ptr->alloca_entry(c.mod.ty_i1(), 1u);
  c.b_ptr->store(c.fs_demote_alloca, c.mod.c_i1(false), 1u);
}

bool cfg_undef(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len, bool) {
  if (len < 3u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  if (rid >= self.id_bound || rtid >= self.id_bound) return false;
  MVal u = self.materialize_undef(c.mod, rtid, false);
  if (!u.valid) { self.fail_reason = "undef_ty"; self.fail_code = rtid; self.fail_line = __LINE__; return false; }
  c.vals[rid] = std::move(u);
  return true;
}

using CfgOpFn = bool (*)(SpvLowerer &, LowerCtx &, uint32_t, uint32_t, uint32_t, bool);
struct CfgOpEntry {
  uint16_t op;
  CfgOpFn  fn;
};

constexpr CfgOpEntry kSpvCfgOps[] = {
  { OpNop,                      cfg_nop         },
  { OpLine,                     cfg_nop         },
  { OpNoLine,                   cfg_nop         },
  { OpSelectionMerge,           cfg_sel_merge   },
  { OpLoopMerge,                cfg_loop_merge  },
  { OpIsHelperInvocationEXT,       cfg_is_helper   },
  { OpIsHelperInvocationLegacyEXT, cfg_is_helper   },
  { OpAssumeTrueKHR,               cfg_nop         },
  { OpExpectKHR,                   cfg_expect      },
  { OpSelect,                   cfg_select      },
  { OpPhi,                      cfg_phi         },
  { OpBranch,                   cfg_branch      },
  { OpBranchConditional,        cfg_branch_cond },
  { OpSwitch,                   cfg_switch      },
  { OpKill,                     cfg_discard     },
  { OpTerminateInvocation,      cfg_discard     },
  { OpDemoteToHelperInvocation, cfg_discard     },
  { OpUnreachable,              cfg_unreachable },
  { OpReturn,                   cfg_return      },
  { OpReturnValue,              cfg_return_val  },
  { OpControlBarrier,           cfg_barrier     },
  { OpUndef,                    cfg_undef       },
};

bool is_no_contract_op(uint32_t op) {
  return op == OpFAdd || op == OpFSub || op == OpFMul || op == OpFDiv ||
         op == OpFRem || op == OpFMod || op == OpFNegate ||
         op == OpVectorTimesScalar || op == OpMatrixTimesScalar ||
         op == OpMatrixTimesVector || op == OpVectorTimesMatrix ||
         op == OpMatrixTimesMatrix || op == OpDot || op == OpOuterProduct ||
         op == OpExtInst;
}

struct HelperFrameState {
  bs_mem::Map<uint64_t, bs_mem::Vec<BlockId>> edges;
  bs_mem::Vec<PendingPhi> phis;
  bs_mem::Vec<uint32_t> non_sel_merges;
  bs_mem::Map<uint32_t, LowerCtx::DemoteTarget> demote_targets;
  bs_mem::Vec<ValueId> ret_allocas;
  MVal *opaque_ret = nullptr;
  BlockId ret_bb{};
  uint32_t cur_lbl = 0u, ret_tid = 0u, sel_lbl = 0u, loop_lbl = 0u;
  bool any_ret = false;
};

void push_helper_frame(LowerCtx &c, HelperFrameState &sv, BlockId ret_bb,
                       const bs_mem::Vec<ValueId> &ret_allocas, uint32_t rtid, MVal *opaque_ret) {
  sv.edges          = std::move(c.spv_edge_preds);        c.spv_edge_preds.clear();
  sv.phis           = std::move(c.pending_phis);          c.pending_phis.clear();
  sv.non_sel_merges = std::move(c.active_non_sel_merges); c.active_non_sel_merges.clear();
  sv.demote_targets = std::move(c.demote_targets);        c.demote_targets.clear();
  sv.sel_lbl        = c.pending_sel_merge_lbl;            c.pending_sel_merge_lbl  = 0u;
  sv.loop_lbl       = c.pending_loop_merge_lbl;           c.pending_loop_merge_lbl = 0u;
  sv.cur_lbl        = c.cur_spv_label;
  sv.ret_bb         = c.helper_ret_bb;                    c.helper_ret_bb      = ret_bb;
  sv.ret_allocas    = std::move(c.helper_ret_allocas);    c.helper_ret_allocas = ret_allocas;
  sv.ret_tid        = c.helper_ret_tid;                   c.helper_ret_tid     = rtid;
  sv.opaque_ret     = c.helper_opaque_ret;                c.helper_opaque_ret  = opaque_ret;
  sv.any_ret        = c.helper_any_ret;                   c.helper_any_ret     = false;
}

void pop_helper_frame(LowerCtx &c, HelperFrameState &sv) {
  c.spv_edge_preds         = std::move(sv.edges);
  c.pending_phis           = std::move(sv.phis);
  c.active_non_sel_merges  = std::move(sv.non_sel_merges);
  c.demote_targets         = std::move(sv.demote_targets);
  c.pending_sel_merge_lbl  = sv.sel_lbl;
  c.pending_loop_merge_lbl = sv.loop_lbl;
  c.cur_spv_label          = sv.cur_lbl;
  c.helper_ret_bb          = sv.ret_bb;
  c.helper_ret_allocas     = std::move(sv.ret_allocas);
  c.helper_ret_tid         = sv.ret_tid;
  c.helper_opaque_ret      = sv.opaque_ret;
  c.helper_any_ret         = sv.any_ret;
}

}  // namespace

bool SpvLowerer::lower_inst(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len,
                            int inline_depth, bool in_helper) {
  bool handled = false;
  if (!lower_mem_or_image_op(c, pos, op, len, handled)) return false;
  if (handled) return true;
  if (!lower_rt_op(c, pos, op, len, handled)) return false;
  if (handled) return true;
  if (!lower_geom_op(c, pos, op, len, handled)) return false;
  if (handled) return true;
  if (op == OpFunctionCall) return lower_inline_call(c, pos, len, inline_depth);

  const BlockId nc_bb = c.b_ptr->current_block();
  const size_t  nc_start = c.mod.funcs[c.fn.id].blocks[nc_bb.id].insts.size();
  const bool    spv_no_contract = (len >= 3u && words[pos + 2u] < dec_no_contract.size() &&
                                   dec_no_contract[words[pos + 2u]] && is_no_contract_op(op));

  if (!lower_alu_op(c, pos, op, len, handled)) return false;
  if (!handled) {
    for (const CfgOpEntry &e : kSpvCfgOps) {
      if (e.op == op) {
        if (!e.fn(*this, c, pos, op, len, in_helper)) return false;
        handled = true;
        break;
      }
    }
  }
  if (!handled) AIR_FAIL("spv_op", op);

  if (spv_no_contract && c.b_ptr->current_block() == nc_bb) {
    auto &insts = c.mod.funcs[c.fn.id].blocks[nc_bb.id].insts;
    for (size_t i = nc_start; i < insts.size(); i++) insts[i].no_fast_math = true;
  }
  return true;
}

bool SpvLowerer::lower_inline_call(LowerCtx &c, uint32_t pos, uint32_t len, int inline_depth) {
  if (len < 4u) return false;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], fid = words[pos + 3u];
  if (rid >= id_bound || rtid >= id_bound) return false;
  auto fit = helper_funcs.find(fid);
  if (fit == helper_funcs.end() || fit->second.label_ids.empty() || inline_depth >= 16) {
    AIR_FAIL("helper_cfg", fid);
  }
  const SpvFuncInfo &fi = fit->second;
  if (len < 4u + fi.param_ids.size()) return false;

  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;

  /* Snapshot argument values before mutating vals for parameters/locals. */
  bs_mem::Vec<MVal> arg_vals;
  arg_vals.reserve(fi.param_ids.size());
  for (size_t k = 0u; k < fi.param_ids.size(); k++) {
    uint32_t aid = words[pos + 4u + (uint32_t)k];
    if (aid >= id_bound || !vals[aid].valid) return false;
    arg_vals.push_back(vals[aid]);
  }

  /* Allocate entry-block return slots (promoted to SSA Phis by smelter_dom_ssa). */
  bs_mem::Vec<ValueId> ret_allocas;
  bs_mem::Vec<TypeId> ret_leaf_mtys;
  bool ret_is_void = (types[rtid].kind == STypeKind::Void);
  bool ret_is_scalar = false;
  if (!ret_is_void) {
    TypeId rmt = (types[rtid].kind == STypeKind::Ptr && !is_mem_ptr_sc(types[rtid].sc)) ? TypeId{} : to_mir_type(mod, rtid);
    if (rmt.valid()) {
      ret_is_scalar = true;
      ret_allocas.push_back(b.alloca_entry(rmt, 4u));
      ret_leaf_mtys.push_back(rmt);
    } else if (types[rtid].kind != STypeKind::Ptr) {
      bs_mem::Vec<uint32_t> ltids;
      if (collect_leaf_types(rtid, ltids) && !ltids.empty()) {
        for (uint32_t lt : ltids) {
          TypeId lmt = to_mir_type(mod, lt);
          if (!lmt.valid()) { ret_allocas.clear(); ret_leaf_mtys.clear(); break; }
          ret_allocas.push_back(b.alloca_entry(lmt, 4u));
          ret_leaf_mtys.push_back(lmt);
        }
      }
    }
  }

  /* Create fresh MIR blocks for every SPIR-V label inside helper + continuation block. */
  bs_mem::Vec<std::pair<uint32_t, std::pair<bool, BlockId>>> saved_labels;
  saved_labels.reserve(fi.label_ids.size());
  for (uint32_t lbl : fi.label_ids) {
    auto it = c.label_to_bb.find(lbl);
    if (it != c.label_to_bb.end()) saved_labels.push_back({lbl, {true, it->second}});
    else saved_labels.push_back({lbl, {false, BlockId{}}});
    c.label_to_bb[lbl] = b.new_block();
  }
  BlockId first_bb = c.label_to_bb[fi.label_ids[0]];
  BlockId ret_bb = b.new_block();

  /* Branch from caller block into helper entry block (zero-init return allocas for demoted lanes). */
  for (size_t i = 0u; i < ret_allocas.size(); i++) b.store(ret_allocas[i], mod.c_zero(ret_leaf_mtys[i]), 4u);
  b.br(first_bb);
  c.add_edge(c.cur_bb, first_bb);

  /* Save caller frame state (vals, edges, phis, helper return context). */
  bs_mem::Vec<std::pair<uint32_t, MVal>> saved_vals;
  saved_vals.reserve(fi.param_ids.size() + fi.local_def_ids.size());
  for (uint32_t pid : fi.param_ids) {
    if (pid < id_bound) saved_vals.push_back({pid, vals[pid]});
  }
  for (uint32_t did : fi.local_def_ids) {
    if (did < id_bound) {
      saved_vals.push_back({did, vals[did]});
      vals[did] = {};
    }
  }
  for (size_t k = 0u; k < fi.param_ids.size(); k++) {
    uint32_t pid = fi.param_ids[k];
    if (pid >= id_bound) return false;
    vals[pid] = arg_vals[k];
  }

  MVal opaque_ret;
  HelperFrameState saved_frame;
  push_helper_frame(c, saved_frame, ret_bb, ret_allocas, rtid, &opaque_ret);

  bool ok = true;
  {
    SpvCursor hcur;
    if (!spv_cursor_init_range(&hcur, words, fi.body_pos, fi.end_pos)) {
      ok = false;
    } else {
      SpvInst hins;
      while (spv_cursor_next(&hcur, &hins)) {
        if (hins.op == OpLabel) {
          if (hins.len < 2u) { ok = false; break; }
          c.cur_spv_label = words[hins.pos + 1u];
          on_spv_label_enter(c, c.cur_spv_label);
          auto lit = c.label_to_bb.find(c.cur_spv_label);
          if (lit == c.label_to_bb.end()) { ok = false; break; }
          c.cur_bb = lit->second;
          b.set_block(c.cur_bb);
          c.bb_terminated = false;
        } else if (!c.bb_terminated) {
          if (!lower_inst(c, hins.pos, hins.op, hins.len, inline_depth + 1, true)) {
            if (!fail_reason) { fail_reason = "helper_inst"; fail_code = hins.op; fail_line = __LINE__; }
            ok = false;
            break;
          }
        }
      }
      if (hcur.error) ok = false;
    }
  }

  if (ok && !c.pending_phis.empty()) {
    if (!resolve_frame_phis(*this, c, c.pending_phis)) ok = false;
  }

  bool any_ret = c.helper_any_ret;

  /* Restore caller frame state. */
  for (auto it = saved_vals.rbegin(); it != saved_vals.rend(); ++it) {
    vals[it->first] = std::move(it->second);
  }
  for (auto it = saved_labels.rbegin(); it != saved_labels.rend(); ++it) {
    if (it->second.first) c.label_to_bb[it->first] = it->second.second;
    else c.label_to_bb.erase(it->first);
  }
  pop_helper_frame(c, saved_frame);

  if (!ok) return false;

  /* Continue caller lowering in ret_bb (note: caller's cur_spv_label stays unchanged
   * so caller OpBranch/OpSwitch records edges from ret_bb under caller's SPIR-V label!). */
  c.cur_bb = ret_bb;
  b.set_block(ret_bb);
  c.bb_terminated = false;

  if (!ret_is_void) {
    if (!ret_allocas.empty()) {
      if (ret_is_scalar) {
        ValueId rv = any_ret ? b.load(ret_allocas[0], 4u) : mod.c_zero(ret_leaf_mtys[0]);
        vals[rid] = (types[rtid].kind == STypeKind::Ptr) ? make_ptr_mval(c, rtid, rv) : MVal::scalar(rtid, rv);
      } else {
        MVal res;
        res.valid = true;
        res.spv_type = rtid;
        res.cols.reserve(ret_allocas.size());
        for (size_t i = 0u; i < ret_allocas.size(); i++) {
          res.cols.push_back(any_ret ? b.load(ret_allocas[i], 4u) : mod.c_zero(ret_leaf_mtys[i]));
        }
        vals[rid] = std::move(res);
      }
    } else {
      if (!opaque_ret.valid) return false;
      vals[rid] = opaque_ret;
      vals[rid].spv_type = rtid;
    }
  }
  return true;
}

bool SpvLowerer::lower_into(Module &mod, const LowerOpts &opts) {
  LowerCtx c(mod, opts);
  scan_img_fence_flags(*this, c.has_img_read, c.has_img_sync);
  uint32_t fn_pos = 0u, fn_end = 0u;
  if (!setup_function_signature(c, fn_pos, fn_end)) return false;
  if (!emit_pull_vertex_inputs(c)) return false;
  init_var_ptrs_and_locals(c);
  init_fs_demote_flag(*this, c);
  emit_fs_sample_mask_prologue(c, early_frag_tests);

  Builder &b = *c.b_ptr;
  b.br(c.first_spv_bb);
  c.add_edge(b.current_block(), c.first_spv_bb);
    /* Walk entry function instructions */
    {
      SpvCursor ecur;
      if (!spv_cursor_init_range(&ecur, words, fn_pos, fn_end)) return false;
      SpvInst eins;
      while (spv_cursor_next(&ecur, &eins)) {
        if (eins.op == OpLabel) {
          c.cur_spv_label = words[eins.pos + 1u];
          on_spv_label_enter(c, c.cur_spv_label);
          c.cur_bb = c.label_to_bb[c.cur_spv_label];
          b.set_block(c.cur_bb);
          c.bb_terminated = false;
          continue;
        }
        if (c.bb_terminated) continue;
        if (!lower_inst(c, eins.pos, eins.op, eins.len, 0, false)) {
          if (!fail_reason) AIR_FAIL("inst_fail", eins.op);
          return false;
        }
      }
      if (ecur.error) return false;
    }

    /* Resolve forward-referenced Phi operands BEFORE inserting output SSA Phis */
    if (!resolve_frame_phis(*this, c, c.pending_phis)) return false;

    /* Emit graphics stage returns via per-stage epilogue table (promoted to minimal SSA below) */
    if (!c.pending_rets.empty() && opts.stage < kStageRetCount && kStageRetOps[opts.stage].emit_epilogue) {
      StageEpilogFn epilog_fn = kStageRetOps[opts.stage].emit_epilogue;
      for (BlockId rbb : c.pending_rets) {
        b.set_block(rbb);
        emit_dealloc_ray_queries(c);
        epilog_fn(*this, c);
      }
    }
    /* Optimization, SSA promotion, verification & AIR emission happen solely inside Smelter
     * via Forge "forge.shader.v1" (Constitutional Gate #6). */
    return true;
}

bool SpvLowerer::lower_embedded_body(LowerCtx &c, uint32_t fn_pos, uint32_t fn_end) {
  scan_img_fence_flags(*this, c.has_img_read, c.has_img_sync);
  Builder &b = *c.b_ptr;
  /* Pre-map entry OpLabels to fresh blocks in host function (first label attaches to caller's current block). */
  c.label_to_bb.clear();
  c.spv_edge_preds.clear();
  c.pending_phis.clear();
  c.active_non_sel_merges.clear();
  c.demote_targets.clear();
  c.pending_sel_merge_lbl  = 0u;
  c.pending_loop_merge_lbl = 0u;
  bool first_label = true;
  {
    SpvCursor lcur;
    if (!spv_cursor_init_range(&lcur, words, fn_pos, fn_end)) return false;
    SpvInst lins;
    while (spv_cursor_next(&lcur, &lins)) {
      if (lins.op == OpLabel && lins.len >= 2u) {
        BlockId bb = first_label ? b.current_block() : b.new_block();
        first_label = false;
        c.label_to_bb[words[lins.pos + 1u]] = bb;
      }
    }
    if (lcur.error || first_label) return false;
  }
  {
    SpvCursor ecur;
    if (!spv_cursor_init_range(&ecur, words, fn_pos, fn_end)) return false;
    SpvInst eins;
    while (spv_cursor_next(&ecur, &eins)) {
      if (eins.op == OpLabel) {
        c.cur_spv_label = words[eins.pos + 1u];
        c.cur_bb = c.label_to_bb[c.cur_spv_label];
        b.set_block(c.cur_bb);
        c.bb_terminated = false;
        continue;
      }
      if (c.bb_terminated) continue;
      if (!lower_inst(c, eins.pos, eins.op, eins.len, 0, false)) {
        if (!fail_reason) AIR_FAIL("embed_inst_fail", eins.op);
        return false;
      }
    }
    if (ecur.error) return false;
  }
  return resolve_frame_phis(*this, c, c.pending_phis);
}

}  // namespace forge_air

