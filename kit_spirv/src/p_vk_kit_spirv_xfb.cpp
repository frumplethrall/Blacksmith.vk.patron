/*
 * Blacksmith/patrons/patron_vk/kit_spirv/src/p_vk_kit_spirv_xfb.cpp
 * Layer 1b/2b: VK_EXT_transform_feedback SPIR-V output layout extraction and
 * unified GPU capture emission (VS-only, TES-only, and multi-stream GS).
 */
#include "p_vk_kit_spirv_xfb.hpp"
#include <cstddef>

namespace forge_air {

static_assert(sizeof(p_vk_kit_spirv_xfb_ctrl_t) == 208u, "xfb ctrl size drift");

namespace {

constexpr uint32_t kCtrlOffDstAddr      = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, dst_addr);
constexpr uint32_t kCtrlOffMaxBytes     = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, max_bytes);
constexpr uint32_t kCtrlOffCtrAddr      = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, ctr_addr);
constexpr uint32_t kCtrlOffBaseAddr     = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, base_addr);
constexpr uint32_t kCtrlOffQWritten     = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, q_written_addr);
constexpr uint32_t kCtrlOffQNeeded      = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, q_needed_addr);
constexpr uint32_t kCtrlOffStreamCtr    = (uint32_t)offsetof(p_vk_kit_spirv_xfb_ctrl_t, stream_prim_ctr);

void edge_note(LowerCtx *oc, BlockId from, BlockId to) {
  if (oc) oc->add_edge(from, to);
}

void set_blk(Builder &b, LowerCtx *oc, BlockId bb) {
  b.set_block(bb);
  if (oc) oc->cur_bb = bb;
}

uint32_t xfb_scalar_bytes(const SpvLowerer &spv, uint32_t tid) {
  if (tid >= spv.id_bound) return 4u;
  const SType &t = spv.types[tid];
  if (t.kind == STypeKind::Bool) return 4u;
  if (t.kind == STypeKind::Int || t.kind == STypeKind::Float) return std::max(1u, t.bits / 8u);
  if (t.kind == STypeKind::Vec) return t.count * xfb_scalar_bytes(spv, t.elem);
  return spv.type_byte_size(tid);
}

void note_xfb_buf_meta(XfbLayout &out, uint32_t buf, uint32_t stride, uint32_t stream, uint32_t end_b) {
  if (buf >= 4u || stream >= 4u) return;
  out.stream_buf_mask[stream] |= (uint8_t)(1u << buf);
  if (stride > out.buf_stride[buf]) out.buf_stride[buf] = stride;
  uint32_t align_end = (end_b + 3u) & ~3u;
  if (align_end > out.buf_stride[buf] && stride == 0u) out.buf_stride[buf] = align_end;
}

void emit_xfb_leaf_fields(const SpvLowerer &spv, uint32_t tid, uint32_t var_id, bool is_agg,
                          uint32_t buf, uint32_t stride, uint32_t stream, uint32_t xfb_off,
                          int32_t bi, int32_t loc, uint32_t comp, uint32_t &leaf_cur, XfbLayout &out) {
  if (tid >= spv.id_bound || buf >= 4u || stream >= 4u) return;
  const SType &t = spv.types[tid];
  if (t.kind == STypeKind::Struct) {
    for (uint32_t m = 0u; m < (uint32_t)t.members.size(); m++) {
      uint32_t moff = (m < t.member_has_off.size() && t.member_has_off[m]) ? t.member_off[m] : spv.struct_member_offset(tid, m);
      int32_t  mbi  = (m < t.member_bi.size() && t.member_bi[m] >= 0) ? t.member_bi[m] : bi;
      int32_t  mloc = (m < t.member_loc.size() && t.member_loc[m] >= 0) ? t.member_loc[m] : loc;
      uint32_t mcmp = (m < t.member_comp.size()) ? t.member_comp[m] : comp;
      emit_xfb_leaf_fields(spv, t.members[m], var_id, is_agg, buf, stride, stream,
                           xfb_off + moff, mbi, mloc, mcmp, leaf_cur, out);
    }
    return;
  }
  if (t.kind == STypeKind::Array || t.kind == STypeKind::Mat) {
    uint32_t st = (t.kind == STypeKind::Array && t.array_stride) ? t.array_stride : spv.natural_layout_size(t.elem);
    uint32_t lc = spv.spv_io_loc_count(t.elem);
    for (uint32_t i = 0u; i < t.count; i++) {
      if (bi == (int32_t)kBiClipDistance || bi == (int32_t)kBiCullDistance) {
        XfbField f{};
        f.buf = (uint8_t)buf; f.stream = (uint8_t)stream; f.byte_off = (uint16_t)(xfb_off + i * 4u);
        f.spv_tid = t.elem; f.builtin = bi; f.builtin_idx = i; f.var_id = var_id;
        out.fields.push_back(f);
        note_xfb_buf_meta(out, buf, stride, stream, xfb_off + (i + 1u) * 4u);
        leaf_cur++;
      } else {
        int32_t eloc = (loc >= 0) ? (loc + (int32_t)(i * (lc ? lc : 1u))) : -1;
        emit_xfb_leaf_fields(spv, t.elem, var_id, is_agg, buf, stride, stream,
                             xfb_off + i * st, bi, eloc, comp, leaf_cur, out);
      }
    }
    return;
  }
  XfbField f{};
  f.buf = (uint8_t)buf; f.stream = (uint8_t)stream; f.byte_off = (uint16_t)xfb_off;
  f.spv_tid = tid; f.builtin = bi; f.var_id = var_id; f.agg_leaf_idx = leaf_cur++;
  f.is_agg = is_agg; f.location = loc; f.component = comp;
  out.fields.push_back(f);
  note_xfb_buf_meta(out, buf, stride, stream, xfb_off + xfb_scalar_bytes(spv, tid));
}

void collect_var_xfb_struct(const SpvLowerer &spv, uint32_t vid, const SVar &v, XfbLayout &out) {
  const SType &st = spv.types[v.val_type_id];
  uint32_t leaf_cur = 0u;
  int32_t  cur_loc = v.location;
  for (uint32_t m = 0u; m < (uint32_t)st.members.size(); m++) {
    uint32_t mtid = st.members[m];
    int32_t  mbuf = (m < st.member_xfb_buf.size() && st.member_xfb_buf[m] >= 0) ? st.member_xfb_buf[m] : v.xfb_buf;
    uint32_t mstr = (m < st.member_xfb_stride.size() && st.member_xfb_stride[m]) ? st.member_xfb_stride[m] : v.xfb_stride;
    uint32_t mstm = (m < st.member_xfb_stream.size() && st.member_xfb_stream[m]) ? st.member_xfb_stream[m] : v.xfb_stream;
    bool     hoff = (m < st.member_has_off.size() && st.member_has_off[m]);
    int32_t  mbi  = (m < st.member_bi.size()) ? st.member_bi[m] : -1;
    int32_t  mloc = (m < st.member_loc.size() && st.member_loc[m] >= 0) ? st.member_loc[m] : cur_loc;
    uint32_t mcmp = (m < st.member_comp.size()) ? st.member_comp[m] : 0u;
    uint32_t mleaves = spv.leaf_count(mtid);
    if (mbuf >= 0 && mbuf < 4 && mstm < 4u && (hoff || v.xfb_offset >= 0)) {
      uint32_t base_off = (v.xfb_offset >= 0 ? (uint32_t)v.xfb_offset : 0u) +
                          (hoff ? st.member_off[m] : spv.struct_member_offset(v.val_type_id, m));
      uint32_t lc_tmp = leaf_cur;
      emit_xfb_leaf_fields(spv, mtid, vid, (mbi < 0), (uint32_t)mbuf, mstr, mstm,
                           base_off, mbi, mloc, mcmp, lc_tmp, out);
    }
    leaf_cur += mleaves;
    if (mloc >= 0 && mbi < 0) cur_loc = mloc + (int32_t)std::max(1u, spv.spv_io_loc_count(mtid));
  }
}

void emit_xfb_atomic_inc_u64(Module &mod, Builder &b, LowerCtx *oc, ValueId q_addr_u64) {
  BlockId from_bb = b.current_block(), nz_bb = b.new_block(), carry_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Ne, q_addr_u64, mod.c_i64(0)), nz_bb, done_bb);
  edge_note(oc, from_bb, nz_bb); edge_note(oc, from_bb, done_bb);
  set_blk(b, oc, nz_bb);
  ValueId ptr_lo = b.cast(Op::IntToPtr, q_addr_u64, mod.ty_ptr(mod.ty_i32(), 1u));
  ValueId old_lo = b.atomic_rmw_i32("add.u.i32", ptr_lo, 1u, mod.c_i32(1), 2u);
  b.cond_br(b.icmp(ICmpPred::Eq, old_lo, mod.c_i32(-1)), carry_bb, done_bb);
  edge_note(oc, nz_bb, carry_bb); edge_note(oc, nz_bb, done_bb);
  set_blk(b, oc, carry_bb);
  ValueId ptr_hi = b.cast(Op::IntToPtr, b.binop(Op::Add, q_addr_u64, mod.c_i64(4)), mod.ty_ptr(mod.ty_i32(), 1u));
  b.atomic_rmw_i32("add.u.i32", ptr_hi, 1u, mod.c_i32(1), 2u);
  b.br(done_bb); edge_note(oc, carry_bb, done_bb);
  set_blk(b, oc, done_bb);
}

void emit_xfb_store_val_u64(const SpvLowerer &spv, Module &mod, Builder &b,
                            ValueId dst_u64, uint32_t tid, ValueId val) {
  const SType &t = spv.types[tid];
  auto store_elem = [&](ValueId addr, uint32_t etid, ValueId ev) {
    const SType &et = spv.types[etid];
    ValueId ptr = b.cast(Op::IntToPtr, addr, mod.ty_ptr(mod.ty_i8(), 1u));
    if (et.kind == STypeKind::Bool) {
      emit_buf_store(mod, b, ptr, 1u, mod.c_i32(0), b.cast(Op::ZExt, ev, mod.ty_i32()), 4u);
      return;
    }
    uint32_t eb = std::max(1u, et.bits / 8u);
    if (eb == 8u) {
      ValueId raw = (et.kind == STypeKind::Float) ? b.cast(Op::BitCast, ev, mod.ty_i64()) : ev;
      ValueId lo  = b.cast(Op::Trunc, raw, mod.ty_i32());
      ValueId hi  = b.cast(Op::Trunc, b.binop(Op::LShr, raw, mod.c_i64(32)), mod.ty_i32());
      emit_buf_store(mod, b, ptr, 1u, mod.c_i32(0), lo, 4u);
      emit_buf_store(mod, b, ptr, 1u, mod.c_i32(4), hi, 4u);
      return;
    }
    emit_buf_store(mod, b, ptr, 1u, mod.c_i32(0), ev, std::min(eb, 4u));
  };
  if (t.kind == STypeKind::Vec) {
    uint32_t eb = xfb_scalar_bytes(spv, t.elem);
    for (uint32_t k = 0u; k < t.count; k++) {
      ValueId a = k ? b.binop(Op::Add, dst_u64, mod.c_i64((int64_t)(k * eb))) : dst_u64;
      store_elem(a, t.elem, b.extract_elt(val, k));
    }
    return;
  }
  store_elem(dst_u64, tid, val);
}

ValueId emit_xfb_load_ctrl_u64(Module &mod, Builder &b, ValueId ctrl_ptr, uint32_t byte_off) {
  return emit_buf_load(mod, b, ctrl_ptr, 1u, mod.c_i32((int32_t)byte_off), mod.ty_i64(), 8u);
}

ValueId emit_xfb_load_ctrl_u32(Module &mod, Builder &b, ValueId ctrl_ptr, uint32_t byte_off) {
  return emit_buf_load(mod, b, ctrl_ptr, 1u, mod.c_i32((int32_t)byte_off), mod.ty_i32(), 4u);
}

struct XfbPrimPlan {
  ValueId all_fit{};
  ValueId dst_u64[4]{};
  ValueId off_u64[4]{};
  ValueId end_u32[4]{};
  ValueId ctr_u64[4]{};
};

XfbPrimPlan emit_xfb_check_prim_fit(Module &mod, Builder &b, ValueId ctrl_ptr,
                                    const XfbLayout &xfb, uint32_t stream, uint32_t vpp,
                                    ValueId p_idx_u32) {
  XfbPrimPlan plan{};
  plan.all_fit = mod.c_i1(true);
  ValueId p_idx64 = b.cast(Op::ZExt, p_idx_u32, mod.ty_i64());
  uint8_t bmask = (stream < 4u) ? xfb.stream_buf_mask[stream] : 0u;
  for (uint32_t bi = 0u; bi < 4u; bi++) {
    if ((bmask & (1u << bi)) == 0u || xfb.buf_stride[bi] == 0u) continue;
    plan.dst_u64[bi] = emit_xfb_load_ctrl_u64(mod, b, ctrl_ptr, kCtrlOffDstAddr + bi * 8u);
    ValueId max_b32  = emit_xfb_load_ctrl_u32(mod, b, ctrl_ptr, kCtrlOffMaxBytes + bi * 4u);
    plan.ctr_u64[bi] = emit_xfb_load_ctrl_u64(mod, b, ctrl_ptr, kCtrlOffCtrAddr + bi * 8u);
    ValueId base_a64 = emit_xfb_load_ctrl_u64(mod, b, ctrl_ptr, kCtrlOffBaseAddr + bi * 8u);
    ValueId base_p   = b.cast(Op::IntToPtr, base_a64, mod.ty_ptr(mod.ty_i8(), 1u));
    ValueId base_u32 = emit_buf_load(mod, b, base_p, 1u, mod.c_i32(0), mod.ty_i32(), 4u);
    uint64_t pbytes  = (uint64_t)vpp * (uint64_t)xfb.buf_stride[bi];
    ValueId base64   = b.cast(Op::ZExt, base_u32, mod.ty_i64());
    plan.off_u64[bi] = b.binop(Op::Add, base64, b.binop(Op::Mul, p_idx64, mod.c_i64((int64_t)pbytes)));
    ValueId end64    = b.binop(Op::Add, plan.off_u64[bi], mod.c_i64((int64_t)pbytes));
    plan.end_u32[bi] = b.cast(Op::Trunc, end64, mod.ty_i32());
    ValueId has_dst  = b.icmp(ICmpPred::Ne, plan.dst_u64[bi], mod.c_i64(0));
    ValueId fits_sz  = b.icmp(ICmpPred::ULe, end64, b.cast(Op::ZExt, max_b32, mod.ty_i64()));
    plan.all_fit     = b.binop(Op::And, plan.all_fit, b.binop(Op::And, has_dst, fits_sz));
  }
  return plan;
}

template <typename EmitWriteFn>
void emit_xfb_commit_prim(Module &mod, Builder &b, LowerCtx *oc, ValueId xfb_flags,
                          ValueId ctrl_addr, const XfbLayout &xfb, uint32_t stream,
                          uint32_t vpp, ValueId det_p_idx, EmitWriteFn &&write_verts_fn) {
  if (stream >= 4u) return;
  BlockId entry_bb = b.current_block(), act_bb = b.new_block(), wr_bb = b.new_block(), done_bb = b.new_block();
  ValueId is_act = b.binop(Op::And,
      b.icmp(ICmpPred::Ne, b.binop(Op::And, xfb_flags, mod.c_i32((int32_t)P_VK_XFB_CTRL_FLAG_ACTIVE)), mod.c_i32(0)),
      b.icmp(ICmpPred::Ne, ctrl_addr, mod.c_i64(0)));
  b.cond_br(is_act, act_bb, done_bb);
  edge_note(oc, entry_bb, act_bb); edge_note(oc, entry_bb, done_bb);

  set_blk(b, oc, act_bb);
  ValueId ctrl_ptr = b.cast(Op::IntToPtr, ctrl_addr, mod.ty_ptr(mod.ty_i8(), 1u));
  ValueId q_need   = emit_xfb_load_ctrl_u64(mod, b, ctrl_ptr, kCtrlOffQNeeded + stream * 8u);
  emit_xfb_atomic_inc_u64(mod, b, oc, q_need);
  ValueId p_idx = det_p_idx;
  if (!p_idx.valid()) {
    ValueId s_ctr = b.cast(Op::IntToPtr,
        b.binop(Op::Add, ctrl_addr, mod.c_i64((int64_t)(kCtrlOffStreamCtr + stream * 4u))),
        mod.ty_ptr(mod.ty_i32(), 1u));
    p_idx = b.atomic_rmw_i32("add.u.i32", s_ctr, 1u, mod.c_i32(1), 2u);
  }
  XfbPrimPlan plan = emit_xfb_check_prim_fit(mod, b, ctrl_ptr, xfb, stream, vpp, p_idx);
  BlockId chk_bb = b.current_block();
  b.cond_br(plan.all_fit, wr_bb, done_bb);
  edge_note(oc, chk_bb, wr_bb); edge_note(oc, chk_bb, done_bb);

  set_blk(b, oc, wr_bb);
  write_verts_fn(plan);
  uint8_t bmask = xfb.stream_buf_mask[stream];
  for (uint32_t bi = 0u; bi < 4u; bi++) {
    if ((bmask & (1u << bi)) == 0u || xfb.buf_stride[bi] == 0u) continue;
    ValueId cp = b.cast(Op::IntToPtr, plan.ctr_u64[bi], mod.ty_ptr(mod.ty_i32(), 1u));
    b.atomic_rmw_i32("max.u.i32", cp, 1u, plan.end_u32[bi], 2u);
  }
  ValueId q_wr = emit_xfb_load_ctrl_u64(mod, b, ctrl_ptr, kCtrlOffQWritten + stream * 8u);
  emit_xfb_atomic_inc_u64(mod, b, oc, q_wr);
  BlockId end_wr_bb = b.current_block();
  b.br(done_bb); edge_note(oc, end_wr_bb, done_bb);
  set_blk(b, oc, done_bb);
}

ValueId load_xfb_field_from_ctx(const SpvLowerer &spv, LowerCtx &c, const XfbField &f) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (f.builtin == (int32_t)kBiPosition) return b.load(c.embed_out_pos_alloca, 16u);
  if (f.builtin == (int32_t)kBiPointSize) {
    return c.embed_out_psize_alloca.valid() ? b.load(c.embed_out_psize_alloca, 4u) : mod.c_float(1.0f);
  }
  if (f.builtin == (int32_t)kBiLayer) {
    return c.embed_out_layer_alloca.valid() ? b.load(c.embed_out_layer_alloca, 4u) : mod.c_i32(0);
  }
  if (f.builtin == (int32_t)kBiViewportIndex) {
    return c.embed_out_vp_alloca.valid() ? b.load(c.embed_out_vp_alloca, 4u) : mod.c_i32(0);
  }
  if (f.builtin == (int32_t)kBiClipDistance || f.builtin == (int32_t)kBiCullDistance) {
    uint32_t aid = (f.builtin == (int32_t)kBiClipDistance) ? c.clip_out_agg_id : c.cull_out_agg_id;
    if (aid != UINT32_MAX && aid < c.agg_allocas.size() && f.builtin_idx < c.agg_allocas[aid].size()) {
      return b.load(c.agg_allocas[aid][f.builtin_idx], 4u);
    }
    return mod.c_float(0.0f);
  }
  if (!f.is_agg) {
    auto it = c.embed_out_var_allocas.find(f.var_id);
    if (it != c.embed_out_var_allocas.end() && it->second.valid()) return b.load(it->second, 4u);
  }
  if (f.var_id < c.vals.size()) {
    uint32_t aid = c.vals[f.var_id].local_agg_id;
    if (aid != UINT32_MAX && aid < c.agg_allocas.size() && f.agg_leaf_idx < c.agg_allocas[aid].size()) {
      return b.load(c.agg_allocas[aid][f.agg_leaf_idx], 4u);
    }
  }
  TypeId mt = spv.to_mir_type(mod, f.spv_tid);
  return mt.valid() ? mod.c_zero(mt) : mod.c_i32(0);
}

uint32_t find_embed_xfb_rel_off(const EmbedIoLayout &lay, const XfbField &f) {
  switch (f.builtin) {
    case (int32_t)kBiPosition:      return lay.pos_off;
    case (int32_t)kBiPointSize:     return lay.psize_off;
    case (int32_t)kBiLayer:         return lay.layer_off;
    case (int32_t)kBiViewportIndex: return lay.vp_off;
    case (int32_t)kBiClipDistance:  return (lay.clip_off != UINT32_MAX) ? (lay.clip_off + f.builtin_idx * 4u) : UINT32_MAX;
    case (int32_t)kBiCullDistance:  return (lay.cull_off != UINT32_MAX) ? (lay.cull_off + f.builtin_idx * 4u) : UINT32_MAX;
    default: break;
  }
  if (f.location >= 0) {
    auto it = lay.loc_off.find((uint32_t)f.location);
    if (it != lay.loc_off.end()) return it->second + f.component * 4u;
  }
  return UINT32_MAX;
}

ValueId load_xfb_field_from_embed(const SpvLowerer &spv, Module &mod, Builder &b,
                                  ValueId base_ptr, uint32_t addrspace, ValueId vbase,
                                  const EmbedIoLayout &lay, const XfbField &f) {
  uint32_t rel = find_embed_xfb_rel_off(lay, f);
  TypeId mt = spv.to_mir_type(mod, f.spv_tid);
  if (rel == UINT32_MAX || !mt.valid()) return mt.valid() ? mod.c_zero(mt) : mod.c_i32(0);
  const SType &lt = spv.types[f.spv_tid];
  ValueId off = b.binop(Op::Add, vbase, mod.c_i32((int32_t)rel));
  if (lt.kind == STypeKind::Vec && lt.count == 3u) {
    TypeId emt = spv.to_mir_type(mod, lt.elem);
    uint32_t eb = spv.type_byte_size(lt.elem), al = spv.elem_align_of(lt.elem);
    ValueId av = mod.c_undef(mt);
    for (uint32_t k = 0u; k < 3u; k++) {
      ValueId ko = k ? b.binop(Op::Add, off, mod.c_i32((int32_t)(k * eb))) : off;
      av = b.insert_elt(av, emit_buf_load(mod, b, base_ptr, addrspace, ko, emt, al), k);
    }
    return av;
  }
  return emit_buf_load(mod, b, base_ptr, addrspace, off, mt, spv.elem_align_of(f.spv_tid));
}

void write_gs_prim_vals(const SpvLowerer &gs_l, Module &mod, Builder &b, const XfbLayout &xfb,
                        const XfbGsStreamState &ss, const XfbPrimPlan &plan, uint32_t vpp,
                        const bs_mem::Vec<ValueId> *v_vals) {
  for (uint32_t vi = 0u; vi < vpp; vi++) {
    for (size_t k = 0u; k < ss.field_indices.size(); k++) {
      const XfbField &f = xfb.fields[ss.field_indices[k]];
      uint32_t bi = f.buf;
      if (bi >= 4u || !plan.dst_u64[bi].valid()) continue;
      uint64_t rel = (uint64_t)vi * (uint64_t)xfb.buf_stride[bi] + (uint64_t)f.byte_off;
      ValueId addr = b.binop(Op::Add, b.binop(Op::Add, plan.dst_u64[bi], plan.off_u64[bi]),
                             mod.c_i64((int64_t)rel));
      emit_xfb_store_val_u64(gs_l, mod, b, addr, f.spv_tid, v_vals[vi][k]);
    }
  }
}

void load_gs_hist_vals(Builder &b, const bs_mem::Vec<ValueId> &als, bs_mem::Vec<ValueId> &out) {
  out.resize(als.size());
  for (size_t i = 0u; i < als.size(); i++) out[i] = b.load(als[i], 4u);
}

ValueId emit_gs_xfb_det_pidx(Module &mod, Builder &b, const XfbGsState &xs, XfbGsStreamState &ss) {
  if (!xs.det_inv_idx.valid() || ss.fixed_prim_count == 0u) return ValueId{};
  if (ss.fixed_prim_count == 1u) return xs.det_inv_idx;
  ValueId local_p = b.load(ss.det_emitted_al, 4u);
  b.store(ss.det_emitted_al, b.binop(Op::Add, local_p, mod.c_i32(1)), 4u);
  return b.binop(Op::Add,
                 b.binop(Op::Mul, xs.det_inv_idx, mod.c_i32((int32_t)ss.fixed_prim_count)),
                 local_p);
}

struct GsCfgBlock {
  uint32_t label          = 0u;
  uint32_t start          = 0u;
  uint32_t end            = 0u;
  uint32_t merge_lbl      = 0u;
  uint32_t term_op        = 0u;
  uint32_t term_pos       = 0u;
  uint32_t term_len       = 0u;
  uint8_t  emit_mask      = 0u;
  bool     has_loop_merge = false;
  bool     has_sel_merge  = false;
  bool     has_abort      = false;
};

bool spv_const_stream_id(const SpvLowerer &gs_l, uint32_t sid, uint32_t &out_s) {
  if (sid >= gs_l.id_bound || !gs_l.consts[sid].valid || gs_l.consts[sid].is_undef) return false;
  uint32_t s = gs_l.consts[sid].raw_u32;
  if (s >= 4u) return false;
  out_s = s;
  return true;
}

void classify_gs_cfg_inst(const SpvLowerer &gs_l, const SpvInst &ins, GsCfgBlock &blk) {
  const uint32_t *w = gs_l.words;
  if (ins.op == OpSelectionMerge && ins.len >= 2u) {
    blk.has_sel_merge = true; blk.merge_lbl = w[ins.pos + 1u]; return;
  }
  if (ins.op == OpLoopMerge && ins.len >= 3u) {
    blk.has_loop_merge = true; blk.merge_lbl = w[ins.pos + 1u]; return;
  }
  if (ins.op == OpEmitVertex || ins.op == OpEndPrimitive) {
    blk.emit_mask |= 1u; return;
  }
  if (ins.op == OpEmitStreamVertex || ins.op == OpEndStreamPrimitive) {
    uint32_t s = 0u;
    if (ins.len >= 2u && spv_const_stream_id(gs_l, w[ins.pos + 1u], s)) blk.emit_mask |= (uint8_t)(1u << s);
    else blk.has_abort = true;
    return;
  }
  if (ins.op == OpFunctionCall || ins.op == OpKill || ins.op == OpTerminateInvocation ||
      ins.op == OpUnreachable || ins.op == OpReturnValue) {
    blk.has_abort = true; return;
  }
  if (ins.op == OpBranch || ins.op == OpBranchConditional || ins.op == OpSwitch || ins.op == OpReturn) {
    blk.term_op = ins.op; blk.term_pos = ins.pos; blk.term_len = ins.len;
  }
}

void parse_gs_cfg_blocks(const SpvLowerer &gs_l, uint32_t gs_pos, uint32_t gs_end,
                         bs_mem::Vec<GsCfgBlock> &blks, bs_mem::Map<uint32_t, uint32_t> &lbl_map) {
  SpvCursor cur;
  if (!spv_cursor_init_range(&cur, gs_l.words, gs_pos, gs_end)) return;
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (ins.op == OpFunctionEnd) break;
    if (ins.op == OpLabel && ins.len >= 2u) {
      if (!blks.empty()) blks.back().end = ins.pos;
      GsCfgBlock b{};
      b.label = gs_l.words[ins.pos + 1u];
      b.start = ins.pos;
      lbl_map[b.label] = (uint32_t)blks.size();
      blks.push_back(b);
      continue;
    }
    if (!blks.empty()) classify_gs_cfg_inst(gs_l, ins, blks.back());
  }
  if (!blks.empty()) blks.back().end = gs_end;
}

bool collect_gs_blk_succs(const SpvLowerer &gs_l, const GsCfgBlock &blk,
                          const bs_mem::Map<uint32_t, uint32_t> &lbl_map,
                          bs_mem::Vec<uint32_t> &out_idx) {
  const uint32_t *w = gs_l.words;
  auto push_lbl = [&](uint32_t lbl) -> bool {
    auto it = lbl_map.find(lbl);
    if (it == lbl_map.end()) return false;
    out_idx.push_back(it->second);
    return true;
  };
  if (blk.term_op == OpBranch && blk.term_len >= 2u) return push_lbl(w[blk.term_pos + 1u]);
  if (blk.term_op == OpBranchConditional && blk.term_len >= 4u) {
    return push_lbl(w[blk.term_pos + 2u]) && push_lbl(w[blk.term_pos + 3u]);
  }
  if (blk.term_op == OpSwitch && blk.term_len >= 3u) {
    if (!push_lbl(w[blk.term_pos + 2u])) return false;
    for (uint32_t k = 3u; k < blk.term_len; k++) {
      auto it = lbl_map.find(w[blk.term_pos + k]);
      if (it != lbl_map.end()) out_idx.push_back(it->second);
    }
    return true;
  }
  return false;
}

bool check_gs_cfg_region(const SpvLowerer &gs_l, const bs_mem::Vec<GsCfgBlock> &blks,
                         const bs_mem::Map<uint32_t, uint32_t> &lbl_map,
                         uint32_t hdr_idx, uint32_t merge_idx,
                         const bs_mem::Vec<uint8_t> &on_spine, uint8_t &dyn_mask) {
  const bool is_loop = blks[hdr_idx].has_loop_merge;
  if (is_loop) dyn_mask |= blks[hdr_idx].emit_mask;
  bs_mem::Vec<uint8_t> seen(blks.size(), 0u);
  bs_mem::Vec<uint32_t> q;
  bs_mem::Vec<uint32_t> succs;
  auto enqueue_succs = [&](uint32_t bidx) -> bool {
    succs.clear();
    if (!collect_gs_blk_succs(gs_l, blks[bidx], lbl_map, succs)) return false;
    for (uint32_t sidx : succs) {
      if (sidx == merge_idx) continue;
      if (sidx == hdr_idx) { if (is_loop) continue; return false; }
      if (on_spine[sidx]) return false;
      if (!seen[sidx]) { seen[sidx] = 1u; q.push_back(sidx); }
    }
    return true;
  };
  if (!enqueue_succs(hdr_idx)) return false;
  for (size_t qi = 0u; qi < q.size(); qi++) {
    uint32_t u = q[qi];
    if (blks[u].has_abort || blks[u].term_op == OpReturn) return false;
    dyn_mask |= blks[u].emit_mask;
    if (!enqueue_succs(u)) return false;
  }
  return true;
}

void count_gs_blk_emits(const SpvLowerer &gs_l, const GsCfgBlock &blk, uint8_t out_topo,
                        uint32_t strip_len[4], uint32_t prim_cnt[4]) {
  SpvCursor cur;
  if (!spv_cursor_init_range(&cur, gs_l.words, blk.start, blk.end)) return;
  const uint32_t min_sl = (out_topo == 1u) ? 1u : (out_topo == 0u ? 2u : 0u);
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if (ins.op == OpEmitVertex || ins.op == OpEmitStreamVertex) {
      uint32_t s = 0u;
      if (ins.op == OpEmitStreamVertex) (void)spv_const_stream_id(gs_l, gs_l.words[ins.pos + 1u], s);
      if (out_topo == 2u) { prim_cnt[s]++; }
      else { if (strip_len[s] >= min_sl) prim_cnt[s]++; strip_len[s]++; }
    } else if (ins.op == OpEndPrimitive || ins.op == OpEndStreamPrimitive) {
      uint32_t s = 0u;
      if (ins.op == OpEndStreamPrimitive) (void)spv_const_stream_id(gs_l, gs_l.words[ins.pos + 1u], s);
      strip_len[s] = 0u;
    }
  }
}

void emit_gs_xfb_strip_step(const SpvLowerer &gs_l, LowerCtx &c, XfbGsState &xs,
                            uint32_t stream, const bs_mem::Vec<ValueId> &cur_vals) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  XfbGsStreamState &ss = xs.streams[stream];
  ValueId sl = b.load(ss.strip_len_al, 4u);
  if (xs.gs_out_topo == 2u) {
    ValueId det_p = emit_gs_xfb_det_pidx(mod, b, xs, ss);
    emit_xfb_commit_prim(mod, b, &c, xs.xfb_flags, xs.ctrl_addr, xs.layout, stream, 1u, det_p,
                         [&](const XfbPrimPlan &pl) { write_gs_prim_vals(gs_l, mod, b, xs.layout, ss, pl, 1u, &cur_vals); });
    return;
  }
  uint32_t min_sl = (xs.gs_out_topo == 1u) ? 1u : 2u;
  bs_mem::Vec<ValueId> p0, p1;
  load_gs_hist_vals(b, ss.prev0_als, p0);
  if (xs.gs_out_topo == 0u) load_gs_hist_vals(b, ss.prev1_als, p1);
  BlockId from_bb = b.current_block(), emit_bb = b.new_block(), shift_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::UGe, sl, mod.c_i32((int32_t)min_sl)), emit_bb, shift_bb);
  edge_note(&c, from_bb, emit_bb); edge_note(&c, from_bb, shift_bb);
  set_blk(b, &c, emit_bb);
  ValueId det_p = emit_gs_xfb_det_pidx(mod, b, xs, ss);
  if (xs.gs_out_topo == 1u) {
    bs_mem::Vec<ValueId> lv[2] = {p0, cur_vals};
    emit_xfb_commit_prim(mod, b, &c, xs.xfb_flags, xs.ctrl_addr, xs.layout, stream, 2u, det_p,
                         [&](const XfbPrimPlan &pl) { write_gs_prim_vals(gs_l, mod, b, xs.layout, ss, pl, 2u, lv); });
  } else {
    ValueId odd_tri = b.icmp(ICmpPred::Ne, b.binop(Op::And, sl, mod.c_i32(1)), mod.c_i32(0));
    bs_mem::Vec<ValueId> v1(cur_vals.size()), v2(cur_vals.size());
    for (size_t i = 0u; i < cur_vals.size(); i++) {
      v1[i] = b.select(odd_tri, cur_vals[i], p1[i]);
      v2[i] = b.select(odd_tri, p1[i], cur_vals[i]);
    }
    bs_mem::Vec<ValueId> tv[3] = {p0, v1, v2};
    emit_xfb_commit_prim(mod, b, &c, xs.xfb_flags, xs.ctrl_addr, xs.layout, stream, 3u, det_p,
                         [&](const XfbPrimPlan &pl) { write_gs_prim_vals(gs_l, mod, b, xs.layout, ss, pl, 3u, tv); });
  }
  BlockId end_e = b.current_block();
  b.br(shift_bb); edge_note(&c, end_e, shift_bb);
  set_blk(b, &c, shift_bb);
  ValueId is0 = b.icmp(ICmpPred::Eq, sl, mod.c_i32(0));
  ValueId is1 = b.icmp(ICmpPred::Eq, sl, mod.c_i32(1));
  for (size_t i = 0u; i < ss.prev0_als.size(); i++) {
    if (xs.gs_out_topo == 1u) {
      b.store(ss.prev0_als[i], cur_vals[i], 4u);
    } else {
      b.store(ss.prev0_als[i], b.select(is0, cur_vals[i], b.select(is1, p0[i], p1[i])), 4u);
      b.store(ss.prev1_als[i], b.select(is0, p1[i], cur_vals[i]), 4u);
    }
  }
  b.store(ss.strip_len_al, b.binop(Op::Add, sl, mod.c_i32(1)), 4u);
}

}  // namespace

bool spv_var_has_xfb_user_out(const SpvLowerer &spv, uint32_t vid) {
  if (vid >= spv.id_bound || !spv.vars[vid].valid || spv.vars[vid].sc != kScOutput) return false;
  const SVar &v = spv.vars[vid];
  if (v.builtin >= 0) return false;
  if (v.val_type_id < spv.id_bound && spv.types[v.val_type_id].kind == STypeKind::Struct) {
    const SType &st = spv.types[v.val_type_id];
    for (uint32_t m = 0u; m < (uint32_t)st.members.size(); m++) {
      int32_t mb = (m < st.member_bi.size()) ? st.member_bi[m] : -1;
      int32_t xfb = (m < st.member_xfb_buf.size() && st.member_xfb_buf[m] >= 0) ? st.member_xfb_buf[m] : v.xfb_buf;
      if (mb < 0 && xfb >= 0) return true;
    }
    return false;
  }
  return v.xfb_buf >= 0 && v.xfb_offset >= 0;
}

uint32_t spv_var_output_stream(const SpvLowerer &spv, uint32_t vid) {
  if (vid >= spv.id_bound || !spv.vars[vid].valid) return 0u;
  const SVar &v = spv.vars[vid];
  if (v.xfb_stream != 0u) return v.xfb_stream;
  if (v.val_type_id < spv.id_bound && spv.types[v.val_type_id].kind == STypeKind::Struct) {
    for (uint32_t ms : spv.types[v.val_type_id].member_xfb_stream) {
      if (ms != 0u) return ms;
    }
  }
  return 0u;
}

XfbLayout build_xfb_layout(const SpvLowerer &spv) {
  XfbLayout out{};
  if (!spv.has_xfb_mode) return out;
  out.active = true;
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    const SVar &v = spv.vars[vid];
    if (!v.valid || v.sc != kScOutput || v.is_patch) continue;
    if (spv.has_multi_entry && !spv.entry_iface.count(vid)) continue;
    if (v.val_type_id < spv.id_bound && spv.types[v.val_type_id].kind == STypeKind::Struct) {
      collect_var_xfb_struct(spv, vid, v, out);
    } else if (v.xfb_buf >= 0 && v.xfb_buf < 4 && v.xfb_offset >= 0 && v.xfb_stream < 4u) {
      const STypeKind vk = spv.types[v.val_type_id].kind;
      bool is_agg = (v.builtin < 0) && (vk == STypeKind::Mat || vk == STypeKind::Array);
      uint32_t leaf_cur = 0u;
      emit_xfb_leaf_fields(spv, v.val_type_id, vid, is_agg, (uint32_t)v.xfb_buf, v.xfb_stride,
                           v.xfb_stream, (uint32_t)v.xfb_offset, v.builtin, v.location, v.component,
                           leaf_cur, out);
    }
  }
  for (XfbField &f : out.fields) {
    uint32_t sz = std::max(4u, xfb_scalar_bytes(spv, f.spv_tid));
    uint32_t al = (sz >= 16u) ? 16u : (sz >= 8u) ? 8u : 4u;
    uint32_t po = (out.stream_pack_bytes[f.stream] + al - 1u) & ~(al - 1u);
    f.pack_off = po;
    out.stream_pack_bytes[f.stream] = po + sz;
  }
  for (uint32_t s = 0u; s < 4u; s++) {
    out.stream_pack_bytes[s] = (out.stream_pack_bytes[s] + 15u) & ~15u;
  }
  return out;
}

void emit_store_tdp_xfb_pay(Module &mod, Builder &b, ValueId tdp, ValueId pay_i8,
                            int32_t hdr_off, ValueId flat_prim_val) {
  ValueId xflg = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(36), mod.ty_i32(), 4u);
  ValueId clo  = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(40), mod.ty_i32(), 4u);
  ValueId chi  = emit_buf_load(mod, b, tdp, 2u, mod.c_i32(44), mod.ty_i32(), 4u);
  emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(hdr_off),      flat_prim_val.valid() ? flat_prim_val : mod.c_i32(0), 4u);
  emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(hdr_off + 4),  xflg, 4u);
  emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(hdr_off + 8),  clo,  4u);
  emit_buf_store(mod, b, pay_i8, 6u, mod.c_i32(hdr_off + 12), chi,  4u);
}

void emit_load_pay_xfb_ctrl(Module &mod, Builder &b, ValueId pay_i8, int32_t hdr_off,
                            ValueId &out_flags, ValueId &out_ctrl_addr) {
  out_flags = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(hdr_off + 4), mod.ty_i32(), 4u);
  ValueId lo = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(hdr_off + 8),  mod.ty_i32(), 4u);
  ValueId hi = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(hdr_off + 12), mod.ty_i32(), 4u);
  out_ctrl_addr = b.binop(Op::Or, b.cast(Op::ZExt, lo, mod.ty_i64()),
                          b.binop(Op::Shl, b.cast(Op::ZExt, hi, mod.ty_i64()), mod.c_i64(32)));
}

ValueId emit_xfb_raster_prim_count(Module &mod, Builder &b, ValueId raw_pc, bool has_xfb, ValueId xfb_flags) {
  if (!has_xfb) return raw_pc;
  ValueId rdisc = b.icmp(ICmpPred::Ne,
      b.binop(Op::And, xfb_flags, mod.c_i32((int32_t)P_VK_XFB_CTRL_FLAG_RASTER_DISCARD)), mod.c_i32(0));
  return b.select(rdisc, mod.c_i32(0), raw_pc);
}

void emit_xfb_vs_prim(const SpvLowerer &vs_l, Module &mod, Builder &b,
                      ValueId cp_base, const EmbedIoLayout &cp_lay, const XfbLayout &xfb,
                      uint32_t in_verts, ValueId flat_prim_id, ValueId xfb_flags, ValueId ctrl_addr) {
  emit_xfb_commit_prim(mod, b, nullptr, xfb_flags, ctrl_addr, xfb, 0u, in_verts, flat_prim_id,
      [&](const XfbPrimPlan &plan) {
        for (uint32_t vi = 0u; vi < in_verts; vi++) {
          ValueId vbase = mod.c_i32((int32_t)(vi * cp_lay.total_bytes));
          for (const XfbField &f : xfb.fields) {
            if (f.stream != 0u || f.buf >= 4u || !plan.dst_u64[f.buf].valid()) continue;
            ValueId val = load_xfb_field_from_embed(vs_l, mod, b, cp_base, 6u, vbase, cp_lay, f);
            uint64_t rel = (uint64_t)vi * (uint64_t)xfb.buf_stride[f.buf] + (uint64_t)f.byte_off;
            ValueId addr = b.binop(Op::Add, b.binop(Op::Add, plan.dst_u64[f.buf], plan.off_u64[f.buf]),
                                   mod.c_i64((int64_t)rel));
            emit_xfb_store_val_u64(vs_l, mod, b, addr, f.spv_tid, val);
          }
        }
      });
}

void scan_gs_xfb_static_prim_counts(const SpvLowerer &gs_l, uint32_t gs_pos, uint32_t gs_end,
                                    uint8_t out_topo, uint32_t out_counts[4]) {
  for (uint32_t s = 0u; s < 4u; s++) out_counts[s] = 0u;
  bs_mem::Vec<GsCfgBlock> blks;
  bs_mem::Map<uint32_t, uint32_t> lbl_map;
  parse_gs_cfg_blocks(gs_l, gs_pos, gs_end, blks, lbl_map);
  if (blks.empty()) return;
  uint32_t strip_len[4] = {0u, 0u, 0u, 0u};
  uint32_t prim_cnt[4]  = {0u, 0u, 0u, 0u};
  uint8_t  dyn_mask     = 0u;
  bs_mem::Vec<uint8_t> on_spine(blks.size(), 0u);
  uint32_t cur = 0u;
  for (;;) {
    if (cur >= blks.size() || on_spine[cur]) return;
    on_spine[cur] = 1u;
    const GsCfgBlock &blk = blks[cur];
    if (blk.has_abort) return;
    if (!blk.has_loop_merge) count_gs_blk_emits(gs_l, blk, out_topo, strip_len, prim_cnt);
    if (blk.term_op == OpReturn) break;
    if (blk.has_sel_merge || blk.has_loop_merge) {
      auto mit = lbl_map.find(blk.merge_lbl);
      if (mit == lbl_map.end()) return;
      if (!check_gs_cfg_region(gs_l, blks, lbl_map, cur, mit->second, on_spine, dyn_mask)) return;
      cur = mit->second;
    } else if (blk.term_op == OpBranch && blk.term_len >= 2u) {
      auto nit = lbl_map.find(gs_l.words[blk.term_pos + 1u]);
      if (nit == lbl_map.end()) return;
      cur = nit->second;
    } else {
      return;
    }
  }
  for (uint32_t s = 0u; s < 4u; s++) {
    out_counts[s] = ((dyn_mask & (1u << s)) == 0u) ? prim_cnt[s] : 0u;
  }
}

void init_xfb_gs_state(const SpvLowerer &gs_l, Module &mod, Builder &b,
                       const XfbLayout &xfb, uint8_t gs_out_topo,
                       ValueId xfb_flags, ValueId ctrl_addr, XfbGsState &out,
                       ValueId det_inv_idx, const uint32_t *fixed_prims) {
  out.layout = xfb;
  out.gs_out_topo = gs_out_topo;
  out.xfb_flags = xfb_flags;
  out.ctrl_addr = ctrl_addr;
  out.det_inv_idx = det_inv_idx;
  for (uint32_t i = 0u; i < (uint32_t)xfb.fields.size(); i++) {
    uint32_t s = xfb.fields[i].stream;
    if (s < 4u) out.streams[s].field_indices.push_back(i);
  }
  for (uint32_t s = 0u; s < 4u; s++) {
    XfbGsStreamState &ss = out.streams[s];
    ss.strip_len_al = b.alloca_entry(mod.ty_i32(), 4u);
    b.store(ss.strip_len_al, mod.c_i32(0), 4u);
    ss.fixed_prim_count = (fixed_prims && det_inv_idx.valid()) ? fixed_prims[s] : 0u;
    if (ss.fixed_prim_count > 1u) {
      ss.det_emitted_al = b.alloca_entry(mod.ty_i32(), 4u);
      b.store(ss.det_emitted_al, mod.c_i32(0), 4u);
    }
    if (gs_out_topo == 2u) continue;
    for (uint32_t fi : ss.field_indices) {
      TypeId mt = gs_l.to_mir_type(mod, xfb.fields[fi].spv_tid);
      if (!mt.valid()) mt = mod.ty_i32();
      ValueId a0 = b.alloca_entry(mt, 16u);
      b.store(a0, mod.c_zero(mt), 4u);
      ss.prev0_als.push_back(a0);
      if (gs_out_topo == 0u) {
        ValueId a1 = b.alloca_entry(mt, 16u);
        b.store(a1, mod.c_zero(mt), 4u);
        ss.prev1_als.push_back(a1);
      }
    }
  }
}

void emit_xfb_gs_vertex(const SpvLowerer &gs_l, LowerCtx &c, uint32_t stream) {
  if (!c.gs_xfb_state || stream >= 4u) return;
  XfbGsState &xs = *c.gs_xfb_state;
  const XfbGsStreamState &ss = xs.streams[stream];
  bs_mem::Vec<ValueId> cur_vals;
  cur_vals.reserve(ss.field_indices.size());
  for (uint32_t fi : ss.field_indices) {
    cur_vals.push_back(load_xfb_field_from_ctx(gs_l, c, xs.layout.fields[fi]));
  }
  emit_gs_xfb_strip_step(gs_l, c, xs, stream, cur_vals);
}

void emit_xfb_gs_end_prim(LowerCtx &c, uint32_t stream) {
  if (!c.gs_xfb_state || stream >= 4u) return;
  ValueId sl_al = c.gs_xfb_state->streams[stream].strip_len_al;
  if (sl_al.valid()) c.b_ptr->store(sl_al, c.mod.c_i32(0), 4u);
}

void emit_xfb_tes_pack_vtx(const SpvLowerer &tes_l, LowerCtx &ec, ValueId tg_xfb,
                           ValueId vi, const XfbLayout &xfb) {
  if (!xfb.active || xfb.stream_pack_bytes[0] == 0u || !tg_xfb.valid()) return;
  Module &mod = ec.mod;
  Builder &b = *ec.b_ptr;
  ValueId vbase = b.binop(Op::Mul, vi, mod.c_i32((int32_t)xfb.stream_pack_bytes[0]));
  for (const XfbField &f : xfb.fields) {
    if (f.stream != 0u) continue;
    ValueId val = load_xfb_field_from_ctx(tes_l, ec, f);
    ValueId off = f.pack_off ? b.binop(Op::Add, vbase, mod.c_i32((int32_t)f.pack_off)) : vbase;
    const SType &lt = tes_l.types[f.spv_tid];
    if (lt.kind == STypeKind::Vec && lt.count == 3u) {
      uint32_t eb = tes_l.type_byte_size(lt.elem), al = tes_l.elem_align_of(lt.elem);
      for (uint32_t k = 0u; k < 3u; k++) {
        ValueId ko = k ? b.binop(Op::Add, off, mod.c_i32((int32_t)(k * eb))) : off;
        emit_buf_store(mod, b, tg_xfb, 3u, ko, b.extract_elt(val, k), al);
      }
    } else if (lt.kind == STypeKind::Bool) {
      emit_buf_store(mod, b, tg_xfb, 3u, off, b.cast(Op::ZExt, val, mod.ty_i32()), 4u);
    } else {
      emit_buf_store(mod, b, tg_xfb, 3u, off, val, tes_l.elem_align_of(f.spv_tid));
    }
  }
}

void emit_xfb_tes_prim(const SpvLowerer &tes_l, Module &mod, Builder &b,
                       ValueId tg_xfb, const XfbLayout &xfb, uint32_t vpp,
                       const ValueId *vidxs, ValueId xfb_flags, ValueId ctrl_addr) {
  if (!xfb.active) return;
  uint32_t pstride = xfb.stream_pack_bytes[0];
  emit_xfb_commit_prim(mod, b, nullptr, xfb_flags, ctrl_addr, xfb, 0u, vpp, ValueId{},
      [&](const XfbPrimPlan &plan) {
        if (!tg_xfb.valid() || pstride == 0u) return;
        for (uint32_t vi = 0u; vi < vpp; vi++) {
          ValueId vbase = b.binop(Op::Mul, vidxs[vi], mod.c_i32((int32_t)pstride));
          for (const XfbField &f : xfb.fields) {
            if (f.stream != 0u || f.buf >= 4u || !plan.dst_u64[f.buf].valid()) continue;
            ValueId off = f.pack_off ? b.binop(Op::Add, vbase, mod.c_i32((int32_t)f.pack_off)) : vbase;
            const SType &lt = tes_l.types[f.spv_tid];
            TypeId mt = tes_l.to_mir_type(mod, f.spv_tid);
            ValueId val;
            if (lt.kind == STypeKind::Vec && lt.count == 3u) {
              TypeId emt = tes_l.to_mir_type(mod, lt.elem);
              uint32_t eb = tes_l.type_byte_size(lt.elem), al = tes_l.elem_align_of(lt.elem);
              val = mod.c_undef(mt);
              for (uint32_t k = 0u; k < 3u; k++) {
                ValueId ko = k ? b.binop(Op::Add, off, mod.c_i32((int32_t)(k * eb))) : off;
                val = b.insert_elt(val, emit_buf_load(mod, b, tg_xfb, 3u, ko, emt, al), k);
              }
            } else if (lt.kind == STypeKind::Bool) {
              val = b.icmp(ICmpPred::Ne, emit_buf_load(mod, b, tg_xfb, 3u, off, mod.ty_i32(), 4u), mod.c_i32(0));
            } else {
              val = emit_buf_load(mod, b, tg_xfb, 3u, off, mt, tes_l.elem_align_of(f.spv_tid));
            }
            uint64_t rel = (uint64_t)vi * (uint64_t)xfb.buf_stride[f.buf] + (uint64_t)f.byte_off;
            ValueId addr = b.binop(Op::Add, b.binop(Op::Add, plan.dst_u64[f.buf], plan.off_u64[f.buf]),
                                   mod.c_i64((int64_t)rel));
            emit_xfb_store_val_u64(tes_l, mod, b, addr, f.spv_tid, val);
          }
        }
      });
}

}  // namespace forge_air
