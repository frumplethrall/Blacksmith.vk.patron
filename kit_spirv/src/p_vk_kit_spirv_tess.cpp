/*
 * Blacksmith/smelter/src/smelter_spv_tess.cpp
 * Layer 1d: Wave 5C Smelter AIR Vulkan Tessellation (VS + [TCS] + TES -> Metal 4
 * Object `obj_vk` + Mesh `mesh_vk` AIR) compiler. Zero MSL text, zero SPIRV-Cross.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "p_vk_kit_spirv_xfb.hpp"

namespace forge_air {

namespace {

/* Emit Vulkan tessellation factor clamping per spacing mode (0=equal, 1=frac_even, 2=frac_odd). */
ValueId emit_clamp_tess(Module &mod, Builder &b, ValueId raw, uint32_t spacing) {
  ValueId is_nan = emit_fp_class_test(mod, b, raw, FpClass::Nan);
  ValueId clamped;
  if (spacing == 0u) {
    ValueId c = b.air_unary("air.ceil.f32", raw, false);
    clamped = b.air_binary("air.fmin.f32", b.air_binary("air.fmax.f32", c, mod.c_float(1.0f), false),
                           mod.c_float(64.0f), false);
  } else if (spacing == 1u) {
    clamped = b.air_binary("air.fmin.f32", b.air_binary("air.fmax.f32", raw, mod.c_float(2.0f), false),
                           mod.c_float(64.0f), false);
  } else {
    clamped = b.air_binary("air.fmin.f32", b.air_binary("air.fmax.f32", raw, mod.c_float(1.0f), false),
                           mod.c_float(63.0f), false);
  }
  return b.select(is_nan, mod.c_float(spacing == 1u ? 2.0f : 1.0f), clamped);
}

ValueId emit_segs_from_factor(Module &mod, Builder &b, ValueId f, uint32_t spacing) {
  ValueId cf = b.air_unary("air.ceil.f32", f, false);
  ValueId n = b.cast(Op::FPToUI, cf, mod.ty_i32());
  if (spacing == 0u) {
    n = b.select(b.icmp(ICmpPred::ULt, n, mod.c_i32(1)), mod.c_i32(1), n);
    return b.select(b.icmp(ICmpPred::UGt, n, mod.c_i32(64)), mod.c_i32(64), n);
  }
  if (spacing == 1u) {
    n = b.select(b.icmp(ICmpPred::ULt, n, mod.c_i32(2)), mod.c_i32(2), n);
    ValueId is_odd = b.icmp(ICmpPred::Ne, b.binop(Op::And, n, mod.c_i32(1)), mod.c_i32(0));
    n = b.select(is_odd, b.binop(Op::Add, n, mod.c_i32(1)), n);
    return b.select(b.icmp(ICmpPred::UGt, n, mod.c_i32(64)), mod.c_i32(64), n);
  }
  ValueId le1 = b.icmp(ICmpPred::ULe, n, mod.c_i32(1));
  ValueId is_even = b.icmp(ICmpPred::Eq, b.binop(Op::And, n, mod.c_i32(1)), mod.c_i32(0));
  ValueId n2 = b.select(is_even, b.binop(Op::Add, n, mod.c_i32(1)), n);
  n2 = b.select(b.icmp(ICmpPred::UGt, n2, mod.c_i32(63)), mod.c_i32(63), n2);
  return b.select(le1, mod.c_i32(1), n2);
}

/* Exact Vulkan 1D mirror-symmetric edge coordinate (Vulkan Spec §23.2.2). */
ValueId emit_edge_coord(Module &mod, Builder &b, ValueId idx, ValueId segs, ValueId f, uint32_t spc) {
  ValueId i2   = b.binop(Op::Shl, idx, mod.c_i32(1));
  ValueId mir  = b.icmp(ICmpPred::UGt, i2, segs);
  ValueId mid  = b.icmp(ICmpPred::Eq, i2, segs);
  ValueId j    = b.select(mir, b.binop(Op::Sub, segs, idx), idx);
  ValueId jf   = b.cast(Op::UIToFP, j, mod.ty_float());
  ValueId t;
  if (spc == 0u) {
    ValueId nf = b.cast(Op::UIToFP, b.select(b.icmp(ICmpPred::Eq, segs, mod.c_i32(0)), mod.c_i32(1), segs),
                        mod.ty_float());
    ValueId raw = b.binop(Op::FDiv, jf, nf);
    t = b.select(mid, mod.c_float(0.5f), raw);
  } else if (spc == 1u) {
    ValueId m = b.binop(Op::LShr, segs, mod.c_i32(1));
    ValueId m_le1 = b.icmp(ICmpPred::ULe, m, mod.c_i32(1));
    ValueId j_lt_m = b.icmp(ICmpPred::ULt, j, m);
    ValueId raw = b.select(b.binop(Op::Or, m_le1, b.icmp(ICmpPred::UGe, j, m)),
                           mod.c_float(0.5f), b.binop(Op::FDiv, jf, f));
    (void)j_lt_m;
    t = b.select(mid, mod.c_float(0.5f), raw);
  } else {
    ValueId m = b.binop(Op::LShr, segs, mod.c_i32(1));
    ValueId nm2 = b.cast(Op::UIToFP, b.select(b.icmp(ICmpPred::UGe, segs, mod.c_i32(2)),
                                              b.binop(Op::Sub, segs, mod.c_i32(2)), mod.c_i32(0)),
                         mod.ty_float());
    ValueId w = b.binop(Op::FMul, mod.c_float(0.5f), b.binop(Op::FSub, f, nm2));
    ValueId mm1 = b.cast(Op::UIToFP, b.select(b.icmp(ICmpPred::UGe, m, mod.c_i32(1)),
                                              b.binop(Op::Sub, m, mod.c_i32(1)), mod.c_i32(0)),
                         mod.ty_float());
    ValueId t_lo = b.binop(Op::FDiv, jf, f);
    ValueId t_hi = b.binop(Op::FDiv, b.binop(Op::FAdd, mm1, w), f);
    t = b.select(b.icmp(ICmpPred::ULe, segs, mod.c_i32(1)), mod.c_float(0.0f),
                 b.select(b.icmp(ICmpPred::ULt, j, m), t_lo, t_hi));
  }
  t = b.air_binary("air.fmin.f32", b.air_binary("air.fmax.f32", t, mod.c_float(0.0f), false),
                   mod.c_float(1.0f), false);
  /* Snap t in [0, 0.5] via 1-(1-t) (no fast-math) so 1-edge_coord(i) == edge_coord(segs-i) bit-for-bit. */
  ValueId omt = b.binop(Op::FSub, mod.c_float(1.0f), t, true);
  ValueId t_sym = b.binop(Op::FSub, mod.c_float(1.0f), omt, true);
  ValueId res = b.select(mir, omt, t_sym);
  res = b.select(b.icmp(ICmpPred::Eq, idx, mod.c_i32(0)), mod.c_float(0.0f), res);
  res = b.select(b.icmp(ICmpPred::UGe, idx, segs), mod.c_float(1.0f), res);
  return res;
}

/* Exact Vulkan concentric-ring triangle barycentric coordinate (u + v + w == 1.0). */
ValueId emit_tri_ring_uv4(Module &mod, Builder &b, ValueId side, ValueId idx, ValueId segs,
                          ValueId f, uint32_t spc, ValueId ring, ValueId n_in, ValueId fi) {
  ValueId is_r0 = b.icmp(ICmpPred::Eq, ring, mod.c_i32(0));
  ValueId t_spc = emit_edge_coord(mod, b, idx, segs, f, spc);
  ValueId t_eq  = emit_edge_coord(mod, b, idx, segs, f, 0u);
  ValueId t     = b.select(is_r0, t_spc, t_eq);
  ValueId t_r   = b.select(is_r0, mod.c_float(0.0f), emit_edge_coord(mod, b, ring, n_in, fi, spc));
  ValueId span  = b.air_binary("air.fmax.f32",
                               b.binop(Op::FSub, mod.c_float(1.0f), b.binop(Op::FMul, mod.c_float(2.0f), t_r)),
                               mod.c_float(0.0f), false);
  ValueId r_off = b.binop(Op::FMul, b.binop(Op::FSub, mod.c_float(1.0f), span), mod.c_float(1.0f / 3.0f));
  ValueId a = b.binop(Op::FAdd, r_off, b.binop(Op::FMul, span, b.binop(Op::FSub, mod.c_float(1.0f), t)));
  ValueId bv = b.binop(Op::FAdd, r_off, b.binop(Op::FMul, span, t));
  ValueId c = r_off;
  ValueId is_s0 = b.icmp(ICmpPred::Eq, side, mod.c_i32(0));
  ValueId is_s1 = b.icmp(ICmpPred::Eq, side, mod.c_i32(1));
  ValueId u = b.select(is_s0, c, b.select(is_s1, bv, a));
  ValueId v = b.select(is_s0, a, b.select(is_s1, c, bv));
  ValueId w = b.select(is_s0, bv, b.select(is_s1, a, c));
  ValueId is_z = b.icmp(ICmpPred::Eq, segs, mod.c_i32(0));
  ValueId third = mod.c_float(1.0f / 3.0f);
  return b.make_f4(b.select(is_z, third, u), b.select(is_z, third, v),
                   b.select(is_z, third, w), mod.c_float(0.0f));
}

void emit_store_uv4(Module &mod, Builder &b, ValueId tg_uv, ValueId idx, ValueId uv4) {
  emit_buf_store(mod, b, tg_uv, 3u, b.binop(Op::Shl, idx, mod.c_i32(4)), uv4, 16u);
}

void emit_store_tri(Module &mod, Builder &b, ValueId tg_tri, ValueId pc_al,
                    ValueId ia, ValueId ib, ValueId ic) {
  ValueId pc = b.load(pc_al, 4u);
  BlockId wr_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULt, pc, mod.c_i32(512)), wr_bb, done_bb);
  b.set_block(wr_bb);
  ValueId off = b.binop(Op::Shl, pc, mod.c_i32(3));
  emit_buf_store(mod, b, tg_tri, 3u, off, b.cast(Op::Trunc, ia, mod.ty_i16()), 2u);
  emit_buf_store(mod, b, tg_tri, 3u, b.binop(Op::Add, off, mod.c_i32(2)), b.cast(Op::Trunc, ib, mod.ty_i16()), 2u);
  emit_buf_store(mod, b, tg_tri, 3u, b.binop(Op::Add, off, mod.c_i32(4)), b.cast(Op::Trunc, ic, mod.ty_i16()), 2u);
  b.store(pc_al, b.binop(Op::Add, pc, mod.c_i32(1)), 4u);
  b.br(done_bb);
  b.set_block(done_bb);
}

/* Watertight arbitrary-ratio strip stitcher supporting arbitrary inner stride (1 or iu_pts). */
void emit_stitch_strip(Module &mod, Builder &b, ValueId tg_tri, ValueId pc_al,
                       ValueId o_base, ValueId no, ValueId i_base, ValueId ni,
                       ValueId i_stride, bool rev_tri) {
  ValueId oi_al = b.alloca_entry(mod.ty_i32(), 4u);
  ValueId ii_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(oi_al, mod.c_i32(0), 4u);
  b.store(ii_al, mod.c_i32(0), 4u);

  BlockId cond_bb = b.new_block(), body_bb = b.new_block(), exit_bb = b.new_block();
  b.br(cond_bb);

  b.set_block(cond_bb);
  ValueId oi = b.load(oi_al, 4u), ii = b.load(ii_al, 4u);
  ValueId more = b.binop(Op::Or, b.icmp(ICmpPred::ULt, oi, no), b.icmp(ICmpPred::ULt, ii, ni));
  b.cond_br(more, body_bb, exit_bb);

  b.set_block(body_bb);
  ValueId lhs = b.binop(Op::Mul, b.binop(Op::Add, b.binop(Op::Shl, oi, mod.c_i32(1)), mod.c_i32(1)), ni);
  ValueId rhs = b.binop(Op::Mul, b.binop(Op::Add, b.binop(Op::Shl, ii, mod.c_i32(1)), mod.c_i32(1)), no);
  ValueId adv_o = b.binop(Op::Or, b.icmp(ICmpPred::UGe, ii, ni),
                          b.binop(Op::And, b.icmp(ICmpPred::ULt, oi, no), b.icmp(ICmpPred::ULe, lhs, rhs)));
  ValueId o_cur = b.binop(Op::Add, o_base, oi);
  ValueId o_nxt = b.binop(Op::Add, o_cur, mod.c_i32(1));
  ValueId i_cur = b.binop(Op::Add, i_base, b.binop(Op::Mul, ii, i_stride));
  ValueId i_nxt = b.binop(Op::Add, i_cur, i_stride);
  ValueId a = o_cur;
  ValueId bv = b.select(adv_o, o_nxt, i_nxt);
  ValueId c = i_cur;
  b.store(oi_al, b.select(adv_o, b.binop(Op::Add, oi, mod.c_i32(1)), oi), 4u);
  b.store(ii_al, b.select(adv_o, ii, b.binop(Op::Add, ii, mod.c_i32(1))), 4u);
  emit_store_tri(mod, b, tg_tri, pc_al, a, rev_tri ? c : bv, rev_tri ? bv : c);
  b.br(cond_bb);

  b.set_block(exit_bb);
}

void emit_quads_domain(Module &mod, Builder &b, ValueId pay_i8, ValueId tgid_x,
                       ValueId tg_uv, ValueId tg_tri, ValueId vc_al, ValueId pc_al,
                       uint32_t spc, ValueId s0, ValueId s1, ValueId s2, ValueId s3,
                       ValueId si0, ValueId si1, ValueId f0, ValueId f1, ValueId f2, ValueId f3,
                       ValueId fi0, ValueId fi1) {
  auto push_uv = [&](ValueId u, ValueId v) {
    ValueId vc = b.load(vc_al, 4u);
    BlockId wr = b.new_block(), dn = b.new_block();
    b.cond_br(b.icmp(ICmpPred::ULt, vc, mod.c_i32(256)), wr, dn);
    b.set_block(wr);
    emit_store_uv4(mod, b, tg_uv, vc, b.make_f4(u, v, mod.c_float(0.0f), mod.c_float(0.0f)));
    b.store(vc_al, b.binop(Op::Add, vc, mod.c_i32(1)), 4u);
    b.br(dn);
    b.set_block(dn);
  };
  auto emit_grid = [&](ValueId i_start, ValueId i_end, ValueId j_start, ValueId j_end) {
    ValueId w = b.binop(Op::Add, b.binop(Op::Sub, i_end, i_start), mod.c_i32(1));
    ValueId h = b.binop(Op::Add, b.binop(Op::Sub, j_end, j_start), mod.c_i32(1));
    ValueId j_al = b.alloca_entry(mod.ty_i32(), 4u), i_al = b.alloca_entry(mod.ty_i32(), 4u);
    b.store(j_al, j_start, 4u);
    BlockId jc = b.new_block(), jb = b.new_block(), ic = b.new_block(), ib = b.new_block(), jn = b.new_block(), jd = b.new_block();
    b.br(jc);
    b.set_block(jc); b.cond_br(b.icmp(ICmpPred::ULe, b.load(j_al, 4u), j_end), jb, jd);
    b.set_block(jb);
    ValueId vj = emit_edge_coord(mod, b, b.load(j_al, 4u), si1, fi1, spc);
    b.store(i_al, i_start, 4u); b.br(ic);
    b.set_block(ic); b.cond_br(b.icmp(ICmpPred::ULe, b.load(i_al, 4u), i_end), ib, jn);
    b.set_block(ib);
    push_uv(emit_edge_coord(mod, b, b.load(i_al, 4u), si0, fi0, spc), vj);
    b.store(i_al, b.binop(Op::Add, b.load(i_al, 4u), mod.c_i32(1)), 4u); b.br(ic);
    b.set_block(jn); b.store(j_al, b.binop(Op::Add, b.load(j_al, 4u), mod.c_i32(1)), 4u); b.br(jc);
    b.set_block(jd);

    /* Inner quad triangles */
    b.store(j_al, mod.c_i32(0), 4u);
    BlockId tjc = b.new_block(), tjb = b.new_block(), tic = b.new_block(), tib = b.new_block(), tjn = b.new_block(), tjd = b.new_block();
    b.br(tjc);
    b.set_block(tjc); b.cond_br(b.icmp(ICmpPred::ULt, b.binop(Op::Add, b.load(j_al, 4u), mod.c_i32(1)), h), tjb, tjd);
    b.set_block(tjb); b.store(i_al, mod.c_i32(0), 4u); b.br(tic);
    b.set_block(tic); b.cond_br(b.icmp(ICmpPred::ULt, b.binop(Op::Add, b.load(i_al, 4u), mod.c_i32(1)), w), tib, tjn);
    b.set_block(tib);
    ValueId jv = b.load(j_al, 4u), iv = b.load(i_al, 4u);
    ValueId a = b.binop(Op::Add, b.binop(Op::Mul, jv, w), iv);
    ValueId bv = b.binop(Op::Add, a, mod.c_i32(1));
    ValueId cv = b.binop(Op::Add, b.binop(Op::Add, a, w), mod.c_i32(1));
    ValueId dv = b.binop(Op::Add, a, w);
    emit_store_tri(mod, b, tg_tri, pc_al, a, bv, cv);
    emit_store_tri(mod, b, tg_tri, pc_al, a, cv, dv);
    b.store(i_al, b.binop(Op::Add, iv, mod.c_i32(1)), 4u); b.br(tic);
    b.set_block(tjn); b.store(j_al, b.binop(Op::Add, b.load(j_al, 4u), mod.c_i32(1)), 4u); b.br(tjc);
    b.set_block(tjd);
  };
  auto emit_edge_pts = [&](ValueId segs, ValueId f, bool vary_u, ValueId fixed_c) {
    ValueId k_al = b.alloca_entry(mod.ty_i32(), 4u);
    b.store(k_al, mod.c_i32(0), 4u);
    BlockId kc = b.new_block(), kb = b.new_block(), kd = b.new_block();
    b.br(kc);
    b.set_block(kc); b.cond_br(b.icmp(ICmpPred::ULe, b.load(k_al, 4u), segs), kb, kd);
    b.set_block(kb);
    ValueId ec = emit_edge_coord(mod, b, b.load(k_al, 4u), segs, f, spc);
    push_uv(vary_u ? ec : fixed_c, vary_u ? fixed_c : ec);
    b.store(k_al, b.binop(Op::Add, b.load(k_al, 4u), mod.c_i32(1)), 4u); b.br(kc);
    b.set_block(kd);
  };

  ValueId single_tg = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(84), mod.ty_i32(), 4u);
  BlockId stg_bb = b.new_block(), mtg_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Ne, single_tg, mod.c_i32(0)), stg_bb, mtg_bb);

  /* Single-TG quad */
  b.set_block(stg_bb);
  BlockId q1_bb = b.new_block(), qn_bb = b.new_block();
  ValueId is_unit = b.binop(Op::And, b.icmp(ICmpPred::ULe, si0, mod.c_i32(1)), b.icmp(ICmpPred::ULe, si1, mod.c_i32(1)));
  b.cond_br(is_unit, q1_bb, qn_bb);

  b.set_block(q1_bb);
  push_uv(mod.c_float(0.0f), mod.c_float(0.0f));
  push_uv(mod.c_float(1.0f), mod.c_float(0.0f));
  push_uv(mod.c_float(1.0f), mod.c_float(1.0f));
  push_uv(mod.c_float(0.0f), mod.c_float(1.0f));
  emit_store_tri(mod, b, tg_tri, pc_al, mod.c_i32(0), mod.c_i32(1), mod.c_i32(2));
  emit_store_tri(mod, b, tg_tri, pc_al, mod.c_i32(0), mod.c_i32(2), mod.c_i32(3));
  b.br(done_bb);

  b.set_block(qn_bb);
  ValueId iu_pts = b.binop(Op::Sub, si0, mod.c_i32(1));
  ValueId iv_pts = b.binop(Op::Sub, si1, mod.c_i32(1));
  emit_grid(mod.c_i32(1), iu_pts, mod.c_i32(1), iv_pts);
  ValueId b_off = b.load(vc_al, 4u); emit_edge_pts(s1, f1, true,  mod.c_float(0.0f));
  ValueId r_off = b.load(vc_al, 4u); emit_edge_pts(s2, f2, false, mod.c_float(1.0f));
  ValueId t_off = b.load(vc_al, 4u); emit_edge_pts(s3, f3, true,  mod.c_float(1.0f));
  ValueId l_off = b.load(vc_al, 4u); emit_edge_pts(s0, f0, false, mod.c_float(0.0f));
  ValueId ium1 = b.binop(Op::Sub, iu_pts, mod.c_i32(1));
  ValueId ivm1 = b.binop(Op::Sub, iv_pts, mod.c_i32(1));
  emit_stitch_strip(mod, b, tg_tri, pc_al, b_off, s1, mod.c_i32(0), ium1, mod.c_i32(1), false);
  emit_stitch_strip(mod, b, tg_tri, pc_al, t_off, s3, b.binop(Op::Mul, ivm1, iu_pts), ium1, mod.c_i32(1), true);
  emit_stitch_strip(mod, b, tg_tri, pc_al, l_off, s0, mod.c_i32(0), ivm1, iu_pts, true);
  emit_stitch_strip(mod, b, tg_tri, pc_al, r_off, s2, ium1, ivm1, iu_pts, false);
  b.br(done_bb);

  /* Multi-TG tiled quad (12x12 inner tiles + 4 border TGs) */
  b.set_block(mtg_bb);
  ValueId tu = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(76), mod.ty_i32(), 4u);
  ValueId tv = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(80), mod.ty_i32(), 4u);
  ValueId inner_tgs = b.binop(Op::Mul, tu, tv);
  BlockId itile_bb = b.new_block(), border_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULt, tgid_x, inner_tgs), itile_bb, border_bb);

  b.set_block(itile_bb);
  ValueId tu_safe = b.select(b.icmp(ICmpPred::Eq, tu, mod.c_i32(0)), mod.c_i32(1), tu);
  ValueId tx = b.binop(Op::URem, tgid_x, tu_safe);
  ValueId ty = b.binop(Op::UDiv, tgid_x, tu_safe);
  ValueId i0 = b.binop(Op::Add, mod.c_i32(1), b.binop(Op::Mul, tx, mod.c_i32(12)));
  ValueId i1_raw = b.binop(Op::Add, i0, mod.c_i32(12));
  ValueId i1_lim = b.binop(Op::Sub, si0, mod.c_i32(1));
  ValueId i1 = b.select(b.icmp(ICmpPred::ULt, i1_raw, i1_lim), i1_raw, i1_lim);
  ValueId j0 = b.binop(Op::Add, mod.c_i32(1), b.binop(Op::Mul, ty, mod.c_i32(12)));
  ValueId j1_raw = b.binop(Op::Add, j0, mod.c_i32(12));
  ValueId j1_lim = b.binop(Op::Sub, si1, mod.c_i32(1));
  ValueId j1 = b.select(b.icmp(ICmpPred::ULt, j1_raw, j1_lim), j1_raw, j1_lim);
  emit_grid(i0, i1, j0, j1);
  b.br(done_bb);

  b.set_block(border_bb);
  ValueId side = b.binop(Op::Sub, tgid_x, inner_tgs);
  BlockId sd0 = b.new_block(), sd1 = b.new_block(), sd2 = b.new_block(), sd3 = b.new_block();
  BlockId chk1 = b.new_block(), chk2 = b.new_block(), chk3 = b.new_block();
  auto emit_inner_line = [&](ValueId segs, ValueId f, bool vary_u, ValueId fixed_c) {
    ValueId k_al = b.alloca_entry(mod.ty_i32(), 4u);
    b.store(k_al, mod.c_i32(1), 4u);
    BlockId kc = b.new_block(), kb = b.new_block(), kd = b.new_block();
    b.br(kc);
    b.set_block(kc); b.cond_br(b.icmp(ICmpPred::ULt, b.load(k_al, 4u), segs), kb, kd);
    b.set_block(kb);
    ValueId ec = emit_edge_coord(mod, b, b.load(k_al, 4u), segs, f, spc);
    push_uv(vary_u ? ec : fixed_c, vary_u ? fixed_c : ec);
    b.store(k_al, b.binop(Op::Add, b.load(k_al, 4u), mod.c_i32(1)), 4u); b.br(kc);
    b.set_block(kd);
  };
  b.cond_br(b.icmp(ICmpPred::Eq, side, mod.c_i32(0)), sd0, chk1);
  b.set_block(sd0);
  emit_edge_pts(s1, f1, true, mod.c_float(0.0f));
  { ValueId ib = b.load(vc_al, 4u); emit_inner_line(si0, fi0, true, emit_edge_coord(mod, b, mod.c_i32(1), si1, fi1, spc));
    emit_stitch_strip(mod, b, tg_tri, pc_al, mod.c_i32(0), s1, ib, b.binop(Op::Sub, si0, mod.c_i32(2)), mod.c_i32(1), false); }
  b.br(done_bb);

  b.set_block(chk1); b.cond_br(b.icmp(ICmpPred::Eq, side, mod.c_i32(1)), sd1, chk2);
  b.set_block(sd1);
  emit_edge_pts(s3, f3, true, mod.c_float(1.0f));
  { ValueId ib = b.load(vc_al, 4u); emit_inner_line(si0, fi0, true, emit_edge_coord(mod, b, b.binop(Op::Sub, si1, mod.c_i32(1)), si1, fi1, spc));
    emit_stitch_strip(mod, b, tg_tri, pc_al, mod.c_i32(0), s3, ib, b.binop(Op::Sub, si0, mod.c_i32(2)), mod.c_i32(1), true); }
  b.br(done_bb);

  b.set_block(chk2); b.cond_br(b.icmp(ICmpPred::Eq, side, mod.c_i32(2)), sd2, chk3);
  b.set_block(sd2);
  emit_edge_pts(s0, f0, false, mod.c_float(0.0f));
  { ValueId ib = b.load(vc_al, 4u); emit_inner_line(si1, fi1, false, emit_edge_coord(mod, b, mod.c_i32(1), si0, fi0, spc));
    emit_stitch_strip(mod, b, tg_tri, pc_al, mod.c_i32(0), s0, ib, b.binop(Op::Sub, si1, mod.c_i32(2)), mod.c_i32(1), true); }
  b.br(done_bb);

  b.set_block(chk3); b.cond_br(b.icmp(ICmpPred::Eq, side, mod.c_i32(3)), sd3, done_bb);
  b.set_block(sd3);
  emit_edge_pts(s2, f2, false, mod.c_float(1.0f));
  { ValueId ib = b.load(vc_al, 4u); emit_inner_line(si1, fi1, false, emit_edge_coord(mod, b, b.binop(Op::Sub, si0, mod.c_i32(1)), si0, fi0, spc));
    emit_stitch_strip(mod, b, tg_tri, pc_al, mod.c_i32(0), s2, ib, b.binop(Op::Sub, si1, mod.c_i32(2)), mod.c_i32(1), false); }
  b.br(done_bb);

  b.set_block(done_bb);
}

void emit_triangles_domain(Module &mod, Builder &b, ValueId pay_i8, ValueId tgid_x,
                           ValueId tg_uv, ValueId tg_tri, ValueId vc_al, ValueId pc_al,
                           uint32_t spc, ValueId s0, ValueId s1, ValueId s2,
                           ValueId si0, ValueId f0, ValueId f1, ValueId f2, ValueId fi0) {
  auto push_uv4 = [&](ValueId uv4) {
    ValueId vc = b.load(vc_al, 4u);
    BlockId wr = b.new_block(), dn = b.new_block();
    b.cond_br(b.icmp(ICmpPred::ULt, vc, mod.c_i32(256)), wr, dn);
    b.set_block(wr);
    emit_store_uv4(mod, b, tg_uv, vc, uv4);
    b.store(vc_al, b.binop(Op::Add, vc, mod.c_i32(1)), 4u);
    b.br(dn);
    b.set_block(dn);
  };
  auto emit_ring_side = [&](ValueId r, ValueId sd, ValueId rings) {
    ValueId is_r0 = b.icmp(ICmpPred::Eq, r, mod.c_i32(0));
    ValueId is_s0 = b.icmp(ICmpPred::Eq, sd, mod.c_i32(0));
    ValueId is_s1 = b.icmp(ICmpPred::Eq, sd, mod.c_i32(1));
    ValueId os_sd = b.select(is_s0, s0, b.select(is_s1, s1, s2));
    ValueId of_sd = b.select(is_s0, f0, b.select(is_s1, f1, f2));
    ValueId cur_segs = b.select(is_r0, os_sd, b.binop(Op::Sub, si0, b.binop(Op::Shl, r, mod.c_i32(1))));
    ValueId cur_f    = b.select(is_r0, of_sd, fi0);
    ValueId rp1      = b.binop(Op::Add, r, mod.c_i32(1));
    ValueId has_next = b.binop(Op::Or, b.icmp(ICmpPred::ULt, rp1, rings),
                               b.icmp(ICmpPred::Ne, b.binop(Op::And, si0, mod.c_i32(1)), mod.c_i32(0)));
    ValueId next_segs = b.select(has_next, b.binop(Op::Sub, si0, b.binop(Op::Shl, rp1, mod.c_i32(1))), mod.c_i32(0));
    ValueId ob = b.load(vc_al, 4u);
    ValueId k_al = b.alloca_entry(mod.ty_i32(), 4u);
    b.store(k_al, mod.c_i32(0), 4u);
    BlockId oc = b.new_block(), obb = b.new_block(), od = b.new_block();
    b.br(oc);
    b.set_block(oc); b.cond_br(b.icmp(ICmpPred::ULe, b.load(k_al, 4u), cur_segs), obb, od);
    b.set_block(obb);
    push_uv4(emit_tri_ring_uv4(mod, b, sd, b.load(k_al, 4u), cur_segs, cur_f, spc, r, si0, fi0));
    b.store(k_al, b.binop(Op::Add, b.load(k_al, 4u), mod.c_i32(1)), 4u); b.br(oc);
    b.set_block(od);

    ValueId ib = b.load(vc_al, 4u);
    b.store(k_al, mod.c_i32(0), 4u);
    BlockId ic = b.new_block(), ibb = b.new_block(), id = b.new_block();
    b.br(ic);
    b.set_block(ic); b.cond_br(b.icmp(ICmpPred::ULe, b.load(k_al, 4u), next_segs), ibb, id);
    b.set_block(ibb);
    push_uv4(emit_tri_ring_uv4(mod, b, sd, b.load(k_al, 4u), next_segs, fi0, spc, rp1, si0, fi0));
    b.store(k_al, b.binop(Op::Add, b.load(k_al, 4u), mod.c_i32(1)), 4u); b.br(ic);
    b.set_block(id);

    emit_stitch_strip(mod, b, tg_tri, pc_al, ob, cur_segs, ib, next_segs, mod.c_i32(1), false);
  };
  auto emit_center_tri = [&](ValueId rings) {
    ValueId cb = b.load(vc_al, 4u);
    push_uv4(emit_tri_ring_uv4(mod, b, mod.c_i32(0), mod.c_i32(0), mod.c_i32(1), fi0, spc, rings, si0, fi0));
    push_uv4(emit_tri_ring_uv4(mod, b, mod.c_i32(1), mod.c_i32(0), mod.c_i32(1), fi0, spc, rings, si0, fi0));
    push_uv4(emit_tri_ring_uv4(mod, b, mod.c_i32(2), mod.c_i32(0), mod.c_i32(1), fi0, spc, rings, si0, fi0));
    emit_store_tri(mod, b, tg_tri, pc_al, cb, b.binop(Op::Add, cb, mod.c_i32(1)), b.binop(Op::Add, cb, mod.c_i32(2)));
  };

  ValueId single_tg = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(84), mod.ty_i32(), 4u);
  BlockId stg_bb = b.new_block(), mtg_bb = b.new_block(), done_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Ne, single_tg, mod.c_i32(0)), stg_bb, mtg_bb);

  /* Single-TG triangles */
  b.set_block(stg_bb);
  BlockId t1_bb = b.new_block(), tn_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULe, si0, mod.c_i32(1)), t1_bb, tn_bb);

  b.set_block(t1_bb);
  push_uv4(mod.c_f4(1.0f, 0.0f, 0.0f, 0.0f));
  push_uv4(mod.c_f4(0.0f, 1.0f, 0.0f, 0.0f));
  push_uv4(mod.c_f4(0.0f, 0.0f, 1.0f, 0.0f));
  emit_store_tri(mod, b, tg_tri, pc_al, mod.c_i32(0), mod.c_i32(1), mod.c_i32(2));
  b.br(done_bb);

  b.set_block(tn_bb);
  ValueId rings = b.binop(Op::LShr, si0, mod.c_i32(1));
  ValueId r_al = b.alloca_entry(mod.ty_i32(), 4u), sd_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(r_al, mod.c_i32(0), 4u);
  BlockId rc = b.new_block(), rb = b.new_block(), sc = b.new_block(), sb = b.new_block(), rn = b.new_block(), rd = b.new_block();
  b.br(rc);
  b.set_block(rc); b.cond_br(b.icmp(ICmpPred::ULt, b.load(r_al, 4u), rings), rb, rd);
  b.set_block(rb); b.store(sd_al, mod.c_i32(0), 4u); b.br(sc);
  b.set_block(sc); b.cond_br(b.icmp(ICmpPred::ULt, b.load(sd_al, 4u), mod.c_i32(3)), sb, rn);
  b.set_block(sb);
  emit_ring_side(b.load(r_al, 4u), b.load(sd_al, 4u), rings);
  b.store(sd_al, b.binop(Op::Add, b.load(sd_al, 4u), mod.c_i32(1)), 4u); b.br(sc);
  b.set_block(rn); b.store(r_al, b.binop(Op::Add, b.load(r_al, 4u), mod.c_i32(1)), 4u); b.br(rc);
  b.set_block(rd);
  BlockId ctr_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Ne, b.binop(Op::And, si0, mod.c_i32(1)), mod.c_i32(0)), ctr_bb, done_bb);
  b.set_block(ctr_bb);
  emit_center_tri(rings);
  b.br(done_bb);

  /* Multi-TG ring-split triangles */
  b.set_block(mtg_bb);
  ValueId m_rings = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(76), mod.ty_i32(), 4u);
  ValueId split_r = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(80), mod.ty_i32(), 4u);
  ValueId s3_cnt  = b.binop(Op::Mul, split_r, mod.c_i32(3));
  ValueId full_lim = b.binop(Op::Add, s3_cnt, b.binop(Op::Sub, m_rings, split_r));
  BlockId m_sp = b.new_block(), m_chk2 = b.new_block(), m_full = b.new_block(), m_chk3 = b.new_block(), m_ctr = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULt, tgid_x, s3_cnt), m_sp, m_chk2);
  b.set_block(m_sp);
  emit_ring_side(b.binop(Op::UDiv, tgid_x, mod.c_i32(3)), b.binop(Op::URem, tgid_x, mod.c_i32(3)), m_rings);
  b.br(done_bb);

  b.set_block(m_chk2); b.cond_br(b.icmp(ICmpPred::ULt, tgid_x, full_lim), m_full, m_chk3);
  b.set_block(m_full);
  ValueId fr = b.binop(Op::Add, split_r, b.binop(Op::Sub, tgid_x, s3_cnt));
  for (int32_t sd = 0; sd < 3; sd++) emit_ring_side(fr, mod.c_i32(sd), m_rings);
  b.br(done_bb);

  b.set_block(m_chk3);
  b.cond_br(b.icmp(ICmpPred::Ne, b.binop(Op::And, si0, mod.c_i32(1)), mod.c_i32(0)), m_ctr, done_bb);
  b.set_block(m_ctr);
  emit_center_tri(m_rings);
  b.br(done_bb);

  b.set_block(done_bb);
}

void emit_isolines_domain(Module &mod, Builder &b, ValueId pay_i8, ValueId tgid_x,
                          ValueId tg_uv, ValueId tg_tri, ValueId vc_al, ValueId pc_al,
                          uint32_t spc, ValueId s0, ValueId s1, ValueId f0, ValueId f1) {
  ValueId lptg = emit_buf_load(mod, b, pay_i8, 6u, mod.c_i32(76), mod.ty_i32(), 4u);
  lptg = b.select(b.icmp(ICmpPred::ULt, lptg, mod.c_i32(1)), mod.c_i32(1), lptg);
  ValueId l0 = b.binop(Op::Mul, tgid_x, lptg);
  ValueId l1_raw = b.binop(Op::Add, l0, lptg);
  ValueId l1 = b.select(b.icmp(ICmpPred::ULt, l1_raw, s0), l1_raw, s0);

  ValueId li_al = b.alloca_entry(mod.ty_i32(), 4u), i_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(li_al, l0, 4u);
  BlockId lc = b.new_block(), lb = b.new_block(), vc_c = b.new_block(), vc_b = b.new_block();
  BlockId pc_c = b.new_block(), pc_b = b.new_block(), ln = b.new_block(), ld = b.new_block();
  b.br(lc);
  b.set_block(lc); b.cond_br(b.icmp(ICmpPred::ULt, b.load(li_al, 4u), l1), lb, ld);
  b.set_block(lb);
  ValueId v_val = emit_edge_coord(mod, b, b.load(li_al, 4u), s0, f0, 0u);
  ValueId base_v = b.load(vc_al, 4u);
  b.store(i_al, mod.c_i32(0), 4u); b.br(vc_c);
  b.set_block(vc_c); b.cond_br(b.icmp(ICmpPred::ULe, b.load(i_al, 4u), s1), vc_b, pc_c);
  b.set_block(vc_b);
  {
    ValueId vc = b.load(vc_al, 4u);
    BlockId wr = b.new_block(), dn = b.new_block();
    b.cond_br(b.icmp(ICmpPred::ULt, vc, mod.c_i32(256)), wr, dn);
    b.set_block(wr);
    emit_store_uv4(mod, b, tg_uv, vc, b.make_f4(emit_edge_coord(mod, b, b.load(i_al, 4u), s1, f1, spc),
                                                v_val, mod.c_float(0.0f), mod.c_float(0.0f)));
    b.store(vc_al, b.binop(Op::Add, vc, mod.c_i32(1)), 4u);
    b.br(dn);
    b.set_block(dn);
  }
  b.store(i_al, b.binop(Op::Add, b.load(i_al, 4u), mod.c_i32(1)), 4u); b.br(vc_c);

  b.set_block(pc_c);
  b.store(i_al, mod.c_i32(0), 4u);
  BlockId pc_l = b.new_block();
  b.br(pc_l);
  b.set_block(pc_l); b.cond_br(b.icmp(ICmpPred::ULt, b.load(i_al, 4u), s1), pc_b, ln);
  b.set_block(pc_b);
  ValueId iv = b.load(i_al, 4u);
  ValueId a = b.binop(Op::Add, base_v, iv);
  emit_store_tri(mod, b, tg_tri, pc_al, a, b.binop(Op::Add, a, mod.c_i32(1)), mod.c_i32(0));
  b.store(i_al, b.binop(Op::Add, iv, mod.c_i32(1)), 4u); b.br(pc_l);
  b.set_block(ln); b.store(li_al, b.binop(Op::Add, b.load(li_al, 4u), mod.c_i32(1)), 4u); b.br(lc);
  b.set_block(ld);
}

struct TessMeshBudget {
  uint32_t max_v = 256u;
  uint32_t max_p = 512u;
  uint32_t chunk_prims = 512u;
  bool     chunked = false;
};

uint32_t tess_output_meta_bytes(const OutputMeta &om) {
  if (om.kind == OutputKind::PrimitiveCulled) return 0u;
  if (om.kind == OutputKind::ClipDistance) return om.index * 4u;
  if (om.kind == OutputKind::Position) return 16u;
  if (om.kind == OutputKind::PointSize || om.kind == OutputKind::RenderTargetArrayIndex ||
      om.kind == OutputKind::ViewportArrayIndex) return 4u;
  if (!om.type_name.empty()) {
    char last = om.type_name[om.type_name.size() - 1u];
    if (last == '4' || last == '3') return 16u;
    if (last == '2') return 8u;
  }
  return 4u;
}

TessMeshBudget compute_tess_mesh_budget(const SpvLowerer &out_l, bool has_psize, bool emit_prim_id,
                                        uint32_t out_topo, bool unique_pts, bool has_gs,
                                        uint32_t xfb_pack_bytes = 0u, uint32_t raster_stream = 0u,
                                        bool filter_stream = false) {
  constexpr uint32_t kMaxMeshBytes = 32768u;
  bs_mem::Vec<OutputMeta> vattrs, pattrs;
  bs_mem::Vec<LowerCtx::EmbedMeshAttr> dummy;
  vattrs.push_back(OutputMeta{OutputKind::Position, 0u, 0u, true, {}, "float4", "pos"});
  if (has_psize) vattrs.push_back(OutputMeta{OutputKind::PointSize, 0u, 0u, false, {}, "float", "psize"});
  collect_embed_mesh_vtx_attrs(out_l, "tout", vattrs, dummy, raster_stream, filter_stream);
  bool ul = false, uv = false;
  scan_stage_out_vp_layer(out_l, ul, uv);
  if (emit_prim_id) pattrs.push_back(OutputMeta{OutputKind::MeshPrimitiveData, 0u, 0u, false, "user(bs_prim_id)", "uint", "prim_id"});
  if (ul) pattrs.push_back(OutputMeta{OutputKind::RenderTargetArrayIndex, 0u, 0u, false, {}, "uint", "layer"});
  if (uv) pattrs.push_back(OutputMeta{OutputKind::ViewportArrayIndex, 0u, 0u, false, {}, "uint", "vp"});
  uint32_t vb = 0u, pb = 0u;
  for (const OutputMeta &om : vattrs) vb += tess_output_meta_bytes(om);
  for (const OutputMeta &om : pattrs) pb += tess_output_meta_bytes(om);
  if (vb < 16u) vb = 16u;
  uint32_t eff_vb = std::max(vb, xfb_pack_bytes * 2u);
  if (256u * eff_vb + 512u * pb <= kMaxMeshBytes) return {256u, 512u, 512u, false};
  uint32_t vpp = (out_topo == 2u) ? 1u : ((out_topo == 1u) ? 2u : 3u);
  uint32_t mv = std::min(256u, (kMaxMeshBytes / eff_vb) & ~3u);
  if (mv < 4u) mv = 4u;
  auto calc_mp = [&](uint32_t v) -> uint32_t {
    if (has_gs) return std::min(512u, v);
    if (unique_pts) return (out_topo == 2u) ? v : 4u;
    return std::max(4u, ((v / vpp) + 3u) & ~3u);
  };
  while (mv > 4u && mv * eff_vb + calc_mp(mv) * pb > kMaxMeshBytes) mv -= 4u;
  uint32_t mp = calc_mp(mv);
  uint32_t cp = unique_pts ? mv : std::max(1u, std::min(mp, mv / vpp));
  return {mv, mp, cp, true};
}

TessMeshBudget init_tess_budget_and_gs(const SpvLowerer &tes_l, const SpvLowerer &gs_l, bool has_gs,
                                       bool pt_mode, bool gs_poly_pt, bool unique_pts, bool emit_prim_id, uint32_t domain,
                                       uint32_t xfb_pack_bytes, uint32_t raster_stream, bool filter_stream,
                                       uint32_t &out_topo, uint32_t &gs_invocs, uint32_t &gs_max_v,
                                       uint32_t &gs_per_tg, uint32_t &obj_grid_z) {
  out_topo = has_gs ? (gs_poly_pt ? 2u : gs_l.gs_out_topo) : (pt_mode ? 2u : (domain == 2u ? 1u : 0u));
  TessMeshBudget b = compute_tess_mesh_budget(
      has_gs ? gs_l : tes_l, has_gs ? (out_topo == 2u) : pt_mode, !has_gs && emit_prim_id,
      out_topo, unique_pts, has_gs, has_gs ? 0u : xfb_pack_bytes, raster_stream, filter_stream);
  if (has_gs) {
    gs_invocs  = std::clamp(gs_l.gs_invocations, 1u, 32u);
    gs_max_v   = std::clamp(gs_l.mesh_max_verts, 1u, b.max_v);
    obj_grid_z = tess_gs_compute_obj_z(gs_invocs, gs_max_v, out_topo, &gs_per_tg);
    if (b.chunked) gs_per_tg = std::min(gs_per_tg, std::max(1u, b.max_v / gs_max_v));
  }
  return b;
}

struct TessGridPlan {
  ValueId n_tgs;
  ValueId max_prims;
};

TessGridPlan emit_unique_grid_plan(Module &omod, Builder &b, ValueId pay_i8, uint32_t domain,
                                   uint32_t max_v, uint32_t max_tgs,
                                   ValueId s0, ValueId s1, ValueId s2, ValueId s3, ValueId si0, ValueId si1) {
  ValueId total_v;
  if (domain == 0u) {
    ValueId has_in = b.binop(Op::And, b.icmp(ICmpPred::UGt, si0, omod.c_i32(1)),
                             b.icmp(ICmpPred::UGt, si1, omod.c_i32(1)));
    ValueId sum_o = b.binop(Op::Add, b.binop(Op::Add, s0, s1), b.binop(Op::Add, s2, s3));
    ValueId in_v  = b.select(has_in, b.binop(Op::Mul, b.binop(Op::Sub, si0, omod.c_i32(1)),
                                             b.binop(Op::Sub, si1, omod.c_i32(1))), omod.c_i32(0));
    total_v = b.select(has_in, b.binop(Op::Add, sum_o, in_v), omod.c_i32(4));
  } else if (domain == 1u) {
    ValueId is_le1 = b.icmp(ICmpPred::ULe, si0, omod.c_i32(1));
    ValueId rings  = b.binop(Op::LShr, si0, omod.c_i32(1));
    ValueId is_odd = b.icmp(ICmpPred::Ne, b.binop(Op::And, si0, omod.c_i32(1)), omod.c_i32(0));
    ValueId r_m1   = b.select(b.icmp(ICmpPred::UGt, rings, omod.c_i32(0)),
                              b.binop(Op::Sub, rings, omod.c_i32(1)), omod.c_i32(0));
    ValueId n_ev   = b.binop(Op::Add, b.binop(Op::Mul, b.binop(Op::Mul, omod.c_i32(3), rings), r_m1), omod.c_i32(1));
    ValueId n_od   = b.binop(Op::Mul, b.binop(Op::Mul, omod.c_i32(3), rings), rings);
    ValueId n_in   = b.select(is_odd, n_od, n_ev);
    total_v = b.select(is_le1, omod.c_i32(3), b.binop(Op::Add, b.binop(Op::Add, b.binop(Op::Add, s0, s1), s2), n_in));
  } else {
    total_v = b.binop(Op::Mul, s0, b.binop(Op::Add, s1, omod.c_i32(1)));
  }
  ValueId n_tgs = (max_v == 256u)
                      ? b.binop(Op::LShr, b.binop(Op::Add, total_v, omod.c_i32(255)), omod.c_i32(8))
                      : b.binop(Op::UDiv, b.binop(Op::Add, total_v, omod.c_i32((int32_t)(max_v - 1u))),
                                omod.c_i32((int32_t)max_v));
  n_tgs = b.select(b.icmp(ICmpPred::ULt, n_tgs, omod.c_i32(1)), omod.c_i32(1), n_tgs);
  n_tgs = b.select(b.icmp(ICmpPred::UGt, n_tgs, omod.c_i32((int32_t)max_tgs)), omod.c_i32((int32_t)max_tgs), n_tgs);
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(76), total_v, 4u);
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(80), omod.c_i32(0), 4u);
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(84), omod.c_i32(0), 4u);
  ValueId max_p = b.select(b.icmp(ICmpPred::UGt, total_v, omod.c_i32((int32_t)max_v)), omod.c_i32((int32_t)max_v), total_v);
  return {n_tgs, max_p};
}

TessGridPlan emit_raster_grid_plan(Module &omod, Builder &b, ValueId pay_i8, uint32_t domain,
                                   ValueId s0, ValueId s1, ValueId s2, ValueId s3, ValueId si0, ValueId si1) {
  ValueId tiles_u, tiles_v, single_tg, n_tgs, max_p;
  if (domain == 0u) {
    ValueId sum_o = b.binop(Op::Add, b.binop(Op::Add, s0, s1), b.binop(Op::Add, s2, s3));
    ValueId has_in = b.binop(Op::And, b.icmp(ICmpPred::UGt, si0, omod.c_i32(1)), b.icmp(ICmpPred::UGt, si1, omod.c_i32(1)));
    ValueId in_v = b.select(has_in, b.binop(Op::Mul, b.binop(Op::Sub, si0, omod.c_i32(1)), b.binop(Op::Sub, si1, omod.c_i32(1))), omod.c_i32(0));
    ValueId est_v = b.binop(Op::Add, b.binop(Op::Add, sum_o, omod.c_i32(4)), in_v);
    ValueId iu = b.select(b.icmp(ICmpPred::UGt, si0, omod.c_i32(2)), b.binop(Op::Sub, si0, omod.c_i32(2)), omod.c_i32(0));
    ValueId iv = b.select(b.icmp(ICmpPred::UGt, si1, omod.c_i32(2)), b.binop(Op::Sub, si1, omod.c_i32(2)), omod.c_i32(0));
    ValueId est_t = b.select(has_in, b.binop(Op::Add, sum_o, b.binop(Op::Shl, b.binop(Op::Add, b.binop(Op::Add, iu, iv), b.binop(Op::Mul, iu, iv)), omod.c_i32(1))), omod.c_i32(2));
    ValueId is_s = b.binop(Op::And, b.icmp(ICmpPred::ULe, est_v, omod.c_i32(256)), b.icmp(ICmpPred::ULe, est_t, omod.c_i32(512)));
    ValueId tu = b.select(b.icmp(ICmpPred::UGt, iu, omod.c_i32(0)), b.binop(Op::UDiv, b.binop(Op::Add, iu, omod.c_i32(11)), omod.c_i32(12)), omod.c_i32(0));
    ValueId tv = b.select(b.icmp(ICmpPred::UGt, iv, omod.c_i32(0)), b.binop(Op::UDiv, b.binop(Op::Add, iv, omod.c_i32(11)), omod.c_i32(12)), omod.c_i32(0));
    single_tg = b.select(is_s, omod.c_i32(1), omod.c_i32(0));
    tiles_u   = b.select(is_s, omod.c_i32(1), tu);
    tiles_v   = b.select(is_s, omod.c_i32(1), tv);
    n_tgs     = b.select(is_s, omod.c_i32(1), b.binop(Op::Add, b.binop(Op::Mul, tu, tv), omod.c_i32(4)));
    max_p     = b.select(is_s, est_t, omod.c_i32(288));
  } else if (domain == 1u) {
    ValueId rings = b.binop(Op::LShr, si0, omod.c_i32(1));
    ValueId sum_o = b.binop(Op::Add, b.binop(Op::Add, s0, s1), s2);
    ValueId is_le1 = b.icmp(ICmpPred::ULe, si0, omod.c_i32(1));
    ValueId est_v = b.select(is_le1, omod.c_i32(3),
                             b.binop(Op::Add, b.binop(Op::Add, sum_o, omod.c_i32(6)),
                                     b.binop(Op::LShr, b.binop(Op::Mul, b.binop(Op::Mul, omod.c_i32(3), si0),
                                                               b.binop(Op::Add, si0, omod.c_i32(2))), omod.c_i32(1))));
    ValueId est_t = b.select(is_le1, omod.c_i32(1),
                             b.binop(Op::Add, sum_o,
                                     b.binop(Op::LShr, b.binop(Op::Mul, b.binop(Op::Mul, omod.c_i32(3), si0), si0), omod.c_i32(1))));
    ValueId is_s = b.binop(Op::And, b.icmp(ICmpPred::ULe, est_v, omod.c_i32(256)), b.icmp(ICmpPred::ULe, est_t, omod.c_i32(512)));
    ValueId sp_raw = b.select(b.icmp(ICmpPred::UGt, si0, omod.c_i32(42)),
                              b.binop(Op::LShr, b.binop(Op::Sub, si0, omod.c_i32(41)), omod.c_i32(1)), omod.c_i32(1));
    ValueId sp_r = b.select(b.icmp(ICmpPred::UGt, sp_raw, rings), rings, sp_raw);
    ValueId mtg_n = b.binop(Op::Add, b.binop(Op::Add, b.binop(Op::Mul, sp_r, omod.c_i32(3)), b.binop(Op::Sub, rings, sp_r)),
                            b.binop(Op::And, si0, omod.c_i32(1)));
    mtg_n = b.select(b.icmp(ICmpPred::UGt, mtg_n, omod.c_i32(64)), omod.c_i32(64), mtg_n);
    single_tg = b.select(is_s, omod.c_i32(1), omod.c_i32(0));
    tiles_u   = b.select(is_s, omod.c_i32(1), rings);
    tiles_v   = b.select(is_s, omod.c_i32(0), sp_r);
    n_tgs     = b.select(is_s, omod.c_i32(1), mtg_n);
    max_p     = b.select(is_s, est_t, omod.c_i32(256));
  } else {
    ValueId lptg = b.binop(Op::UDiv, omod.c_i32(256), b.binop(Op::Add, s1, omod.c_i32(1)));
    lptg = b.select(b.icmp(ICmpPred::ULt, lptg, omod.c_i32(1)), omod.c_i32(1), lptg);
    ValueId nt = b.binop(Op::UDiv, b.binop(Op::Sub, b.binop(Op::Add, s0, lptg), omod.c_i32(1)), lptg);
    nt = b.select(b.icmp(ICmpPred::UGt, nt, omod.c_i32(64)), omod.c_i32(64), nt);
    ValueId l_here = b.select(b.icmp(ICmpPred::ULt, s0, lptg), s0, lptg);
    single_tg = omod.c_i32(0); tiles_u = lptg; tiles_v = nt; n_tgs = nt;
    max_p = b.binop(Op::Mul, l_here, s1);
  }
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(76), tiles_u, 4u);
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(80), tiles_v, 4u);
  emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(84), single_tg, 4u);
  return {n_tgs, max_p};
}

void emit_tess_obj_grid_dispatch(Module &omod, Builder &b, ValueId pay_i8, ValueId mgp,
                                 ValueId tgid, const TessGridPlan &plan,
                                 bool use_chunks, uint32_t invocs, uint32_t per_tg) {
  ValueId cnt = plan.n_tgs;
  if (use_chunks) {
    ValueId num = b.binop(Op::Add, b.binop(Op::Mul, plan.max_prims, omod.c_i32((int32_t)invocs)),
                          omod.c_i32((int32_t)(per_tg - 1u)));
    ValueId raw_ch = b.binop(Op::UDiv, num, omod.c_i32((int32_t)per_tg));
    ValueId chunks = b.select(b.icmp(ICmpPred::ULt, raw_ch, omod.c_i32(1)), omod.c_i32(1), raw_ch);
    ValueId tot = b.binop(Op::Mul, plan.n_tgs, chunks);
    ValueId tg_base = b.binop(Op::Shl, b.extract_elt(tgid, 2u), omod.c_i32(10));
    ValueId rem = b.select(b.icmp(ICmpPred::UGt, tot, tg_base), b.binop(Op::Sub, tot, tg_base), omod.c_i32(0));
    cnt = b.select(b.icmp(ICmpPred::UGt, rem, omod.c_i32(1024)), omod.c_i32(1024), rem);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(92), tg_base, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(96), chunks, 4u);
  }
  ValueId tgs = b.insert_elt(b.insert_elt(b.insert_elt(omod.c_undef(omod.ty_i3()), cnt, 0u),
                                          omod.c_i32(1), 1u), omod.c_i32(1), 2u);
  b.mesh_set_grid_props(mgp, tgs);
}

ValueId emit_unique_quad_uv4(Module &mod, Builder &b, ValueId g, uint32_t spc,
                             ValueId s0, ValueId s1, ValueId s2, ValueId s3, ValueId si0, ValueId si1,
                             ValueId f0, ValueId f1, ValueId f2, ValueId f3, ValueId fi0, ValueId fi1) {
  ValueId res_al = b.alloca_entry(mod.ty_f4(), 16u);
  ValueId is_unit = b.binop(Op::And, b.icmp(ICmpPred::ULe, si0, mod.c_i32(1)), b.icmp(ICmpPred::ULe, si1, mod.c_i32(1)));
  BlockId u1_bb = b.new_block(), un_bb = b.new_block(), edge_bb = b.new_block(), in_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(is_unit, u1_bb, un_bb);

  b.set_block(u1_bb);
  ValueId u1 = b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, g, mod.c_i32(1)), mod.c_i32(0)), mod.c_float(1.0f), mod.c_float(0.0f));
  ValueId v1 = b.select(b.icmp(ICmpPred::UGe, g, mod.c_i32(2)), mod.c_float(1.0f), mod.c_float(0.0f));
  b.store(res_al, b.make_f4(u1, v1, mod.c_float(0.0f), mod.c_float(0.0f)), 16u);
  b.br(dn_bb);

  b.set_block(un_bb);
  ValueId e0 = s0, e1 = b.binop(Op::Add, e0, s1), e2 = b.binop(Op::Add, e1, s2), e3 = b.binop(Op::Add, e2, s3);
  b.cond_br(b.icmp(ICmpPred::ULt, g, e3), edge_bb, in_bb);

  b.set_block(edge_bb);
  ValueId is_s0 = b.icmp(ICmpPred::ULt, g, e0);
  ValueId is_s1 = b.binop(Op::And, b.icmp(ICmpPred::UGe, g, e0), b.icmp(ICmpPred::ULt, g, e1));
  ValueId is_s2 = b.binop(Op::And, b.icmp(ICmpPred::UGe, g, e1), b.icmp(ICmpPred::ULt, g, e2));
  ValueId idx = b.select(is_s0, g, b.select(is_s1, b.binop(Op::Sub, s1, b.binop(Op::Sub, g, e0)),
                         b.select(is_s2, b.binop(Op::Sub, s2, b.binop(Op::Sub, g, e1)), b.binop(Op::Sub, g, e2))));
  ValueId segs = b.select(is_s0, s0, b.select(is_s1, s1, b.select(is_s2, s2, s3)));
  ValueId fv   = b.select(is_s0, f0, b.select(is_s1, f1, b.select(is_s2, f2, f3)));
  ValueId ec   = emit_edge_coord(mod, b, idx, segs, fv, spc);
  ValueId eu   = b.select(is_s0, mod.c_float(0.0f), b.select(is_s2, mod.c_float(1.0f), ec));
  ValueId ev   = b.select(is_s1, mod.c_float(0.0f), b.select(b.binop(Op::Or, is_s0, is_s2), ec, mod.c_float(1.0f)));
  b.store(res_al, b.make_f4(eu, ev, mod.c_float(0.0f), mod.c_float(0.0f)), 16u);
  b.br(dn_bb);

  b.set_block(in_bb);
  ValueId ig = b.binop(Op::Sub, g, e3);
  ValueId iu_r = b.binop(Op::Sub, si0, mod.c_i32(1));
  ValueId iu = b.select(b.icmp(ICmpPred::Eq, iu_r, mod.c_i32(0)), mod.c_i32(1), iu_r);
  ValueId ix = b.binop(Op::Add, b.binop(Op::URem, ig, iu), mod.c_i32(1));
  ValueId iy = b.binop(Op::Add, b.binop(Op::UDiv, ig, iu), mod.c_i32(1));
  ValueId nu = emit_edge_coord(mod, b, ix, si0, fi0, spc);
  ValueId nv = emit_edge_coord(mod, b, iy, si1, fi1, spc);
  b.store(res_al, b.make_f4(nu, nv, mod.c_float(0.0f), mod.c_float(0.0f)), 16u);
  b.br(dn_bb);

  b.set_block(dn_bb);
  return b.load(res_al, 16u);
}

ValueId emit_unique_tri_uv4(Module &mod, Builder &b, ValueId g, uint32_t spc,
                            ValueId s0, ValueId s1, ValueId s2, ValueId si0,
                            ValueId f0, ValueId f1, ValueId f2, ValueId fi0) {
  ValueId res_al = b.alloca_entry(mod.ty_f4(), 16u);
  BlockId t1_bb = b.new_block(), tn_bb = b.new_block(), out_bb = b.new_block(), in_bb = b.new_block();
  BlockId ctr_bb = b.new_block(), rl_init = b.new_block(), rl_cond = b.new_block();
  BlockId rl_step = b.new_block(), rl_emit = b.new_block(), dn_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULe, si0, mod.c_i32(1)), t1_bb, tn_bb);

  b.set_block(t1_bb);
  ValueId tu = b.select(b.icmp(ICmpPred::Eq, g, mod.c_i32(0)), mod.c_float(1.0f), mod.c_float(0.0f));
  ValueId tv = b.select(b.icmp(ICmpPred::Eq, g, mod.c_i32(1)), mod.c_float(1.0f), mod.c_float(0.0f));
  ValueId tw = b.select(b.icmp(ICmpPred::UGe, g, mod.c_i32(2)), mod.c_float(1.0f), mod.c_float(0.0f));
  b.store(res_al, b.make_f4(tu, tv, tw, mod.c_float(0.0f)), 16u);
  b.br(dn_bb);

  b.set_block(tn_bb);
  ValueId e0 = s0, e1 = b.binop(Op::Add, e0, s1), e2 = b.binop(Op::Add, e1, s2);
  b.cond_br(b.icmp(ICmpPred::ULt, g, e2), out_bb, in_bb);

  b.set_block(out_bb);
  ValueId is_s0 = b.icmp(ICmpPred::ULt, g, e0);
  ValueId is_s1 = b.binop(Op::And, b.icmp(ICmpPred::UGe, g, e0), b.icmp(ICmpPred::ULt, g, e1));
  ValueId osd  = b.select(is_s0, mod.c_i32(0), b.select(is_s1, mod.c_i32(1), mod.c_i32(2)));
  ValueId oidx = b.select(is_s0, g, b.select(is_s1, b.binop(Op::Sub, g, e0), b.binop(Op::Sub, g, e1)));
  ValueId oseg = b.select(is_s0, s0, b.select(is_s1, s1, s2));
  ValueId ofv  = b.select(is_s0, f0, b.select(is_s1, f1, f2));
  b.store(res_al, emit_tri_ring_uv4(mod, b, osd, oidx, oseg, ofv, spc, mod.c_i32(0), si0, fi0), 16u);
  b.br(dn_bb);

  b.set_block(in_bb);
  ValueId ig     = b.binop(Op::Sub, g, e2);
  ValueId rings  = b.binop(Op::LShr, si0, mod.c_i32(1));
  ValueId is_odd = b.icmp(ICmpPred::Ne, b.binop(Op::And, si0, mod.c_i32(1)), mod.c_i32(0));
  ValueId r_m1   = b.select(b.icmp(ICmpPred::UGt, rings, mod.c_i32(0)), b.binop(Op::Sub, rings, mod.c_i32(1)), mod.c_i32(0));
  ValueId n_ev   = b.binop(Op::Add, b.binop(Op::Mul, b.binop(Op::Mul, mod.c_i32(3), rings), r_m1), mod.c_i32(1));
  ValueId is_ctr = b.binop(Op::And, b.icmp(ICmpPred::Eq, b.binop(Op::And, si0, mod.c_i32(1)), mod.c_i32(0)),
                           b.icmp(ICmpPred::UGe, ig, b.binop(Op::Sub, n_ev, mod.c_i32(1))));
  (void)is_odd;
  b.cond_br(is_ctr, ctr_bb, rl_init);

  b.set_block(ctr_bb);
  b.store(res_al, mod.c_f4(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f, 0.0f), 16u);
  b.br(dn_bb);

  b.set_block(rl_init);
  ValueId r_al = b.alloca_entry(mod.ty_i32(), 4u), rem_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(r_al, mod.c_i32(1), 4u); b.store(rem_al, ig, 4u);
  b.br(rl_cond);

  b.set_block(rl_cond);
  ValueId rv = b.load(r_al, 4u), rem = b.load(rem_al, 4u);
  ValueId r2 = b.binop(Op::Shl, rv, mod.c_i32(1));
  ValueId cseg = b.select(b.icmp(ICmpPred::UGt, si0, r2), b.binop(Op::Sub, si0, r2), mod.c_i32(0));
  ValueId rcnt = b.binop(Op::Mul, cseg, mod.c_i32(3));
  ValueId keep = b.binop(Op::And, b.icmp(ICmpPred::UGt, cseg, mod.c_i32(0)), b.icmp(ICmpPred::UGe, rem, rcnt));
  b.cond_br(keep, rl_step, rl_emit);

  b.set_block(rl_step);
  b.store(rem_al, b.binop(Op::Sub, rem, rcnt), 4u);
  b.store(r_al, b.binop(Op::Add, rv, mod.c_i32(1)), 4u);
  b.br(rl_cond);

  b.set_block(rl_emit);
  ValueId cs_s = b.select(b.icmp(ICmpPred::Eq, cseg, mod.c_i32(0)), mod.c_i32(1), cseg);
  b.store(res_al, emit_tri_ring_uv4(mod, b, b.binop(Op::UDiv, rem, cs_s), b.binop(Op::URem, rem, cs_s),
                                    cs_s, fi0, spc, rv, si0, fi0), 16u);
  b.br(dn_bb);

  b.set_block(dn_bb);
  return b.load(res_al, 16u);
}

ValueId emit_unique_iso_uv4(Module &mod, Builder &b, ValueId g, uint32_t spc,
                            ValueId s0, ValueId s1, ValueId f0, ValueId f1) {
  ValueId s1p1 = b.binop(Op::Add, s1, mod.c_i32(1));
  ValueId li   = b.binop(Op::UDiv, g, s1p1);
  ValueId pi   = b.binop(Op::URem, g, s1p1);
  ValueId u    = emit_edge_coord(mod, b, pi, s1, f1, spc);
  ValueId v    = emit_edge_coord(mod, b, li, s0, f0, 0u);
  return b.make_f4(u, v, mod.c_float(0.0f), mod.c_float(0.0f));
}

void emit_tess_prim_vp_layer(Module &mod, Builder &b, ValueId mesh, ValueId pi, ValueId pv_idx,
                             ValueId tg_vlay, ValueId tg_vvp) {
  ValueId off = b.binop(Op::Shl, pv_idx, mod.c_i32(2));
  if (tg_vlay.valid()) b.mesh_set_layer(mesh, pi, emit_buf_load(mod, b, tg_vlay, 3u, off, mod.ty_i32(), 4u));
  if (tg_vvp.valid())  b.mesh_set_viewport(mesh, pi, emit_buf_load(mod, b, tg_vvp, 3u, off, mod.ty_i32(), 4u));
}

void emit_tess_prim_cull(Module &mod, Builder &b, ValueId mesh, ValueId pi, ValueId tg_vcull,
                         uint32_t cull_n, const ValueId *vs, uint32_t nv) {
  if (!tg_vcull.valid() || cull_n == 0u) return;
  ValueId culled = mod.c_i1(false);
  for (uint32_t k = 0u; k < cull_n; k++) {
    ValueId all_neg = mod.c_i1(true);
    for (uint32_t j = 0u; j < nv; j++) {
      ValueId off = b.binop(Op::Add, b.binop(Op::Shl, vs[j], mod.c_i32(5)), mod.c_i32((int32_t)(k * 4u)));
      ValueId fv = emit_buf_load(mod, b, tg_vcull, 3u, off, mod.ty_float(), 4u);
      all_neg = b.binop(Op::And, all_neg, b.fcmp(FCmpPred::OLt, fv, mod.c_float(0.0f)));
    }
    culled = b.binop(Op::Or, culled, all_neg);
  }
  b.mesh_set_culled(mesh, pi, culled);
}

struct TessXfbPrimArgs {
  const SpvLowerer *tes_l = nullptr;
  const XfbLayout  *xfb   = nullptr;
  ValueId           tg_xfb{};
  ValueId           xfb_flags{};
  ValueId           ctrl_addr{};
};

void emit_tess_prim_loop(Module &mod, Builder &b, ValueId mesh, ValueId tid, ValueId p_lim,
                         ValueId tg_tri, ValueId tg_vlay, ValueId tg_vvp, ValueId tg_vcull,
                         uint32_t cull_n, uint32_t domain, bool pt_mode, bool flip_wind,
                         bool unrolled, ValueId prim_id_val, const TessXfbPrimArgs *xfb_args) {
  ValueId pi_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(pi_al, tid, 4u);
  BlockId p_cond = b.new_block(), p_body = b.new_block(), p_done = b.new_block();
  b.br(p_cond);

  b.set_block(p_cond);
  ValueId pi = b.load(pi_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, pi, p_lim), p_body, p_done);

  b.set_block(p_body);
  if (pt_mode) {
    if (xfb_args) emit_xfb_tes_prim(*xfb_args->tes_l, mod, b, xfb_args->tg_xfb, *xfb_args->xfb, 1u, &pi, xfb_args->xfb_flags, xfb_args->ctrl_addr);
    b.mesh_set_index(mesh, pi, b.cast(Op::Trunc, pi, mod.ty_i8()));
    if (tg_vlay.valid() || tg_vvp.valid()) emit_tess_prim_vp_layer(mod, b, mesh, pi, pi, tg_vlay, tg_vvp);
    emit_tess_prim_cull(mod, b, mesh, pi, tg_vcull, cull_n, &pi, 1u);
  } else if (domain == 2u) {
    ValueId base = b.binop(Op::Shl, pi, mod.c_i32(1));
    ValueId va = base, vb = b.binop(Op::Add, base, mod.c_i32(1));
    if (!unrolled) {
      ValueId off = b.binop(Op::Shl, pi, mod.c_i32(3));
      va = b.cast(Op::ZExt, emit_buf_load(mod, b, tg_tri, 3u, off, mod.ty_i16(), 2u), mod.ty_i32());
      vb = b.cast(Op::ZExt, emit_buf_load(mod, b, tg_tri, 3u, b.binop(Op::Add, off, mod.c_i32(2)), mod.ty_i16(), 2u), mod.ty_i32());
    }
    ValueId pvs[2] = {va, vb};
    if (xfb_args) emit_xfb_tes_prim(*xfb_args->tes_l, mod, b, xfb_args->tg_xfb, *xfb_args->xfb, 2u, pvs, xfb_args->xfb_flags, xfb_args->ctrl_addr);
    b.mesh_set_index(mesh, base, b.cast(Op::Trunc, va, mod.ty_i8()));
    b.mesh_set_index(mesh, b.binop(Op::Add, base, mod.c_i32(1)), b.cast(Op::Trunc, vb, mod.ty_i8()));
    if (tg_vlay.valid() || tg_vvp.valid()) emit_tess_prim_vp_layer(mod, b, mesh, pi, va, tg_vlay, tg_vvp);
    emit_tess_prim_cull(mod, b, mesh, pi, tg_vcull, cull_n, pvs, 2u);
  } else {
    ValueId base = b.binop(Op::Mul, pi, mod.c_i32(3));
    ValueId va = base, vb = b.binop(Op::Add, base, mod.c_i32(1)), vc = b.binop(Op::Add, base, mod.c_i32(2));
    if (!unrolled) {
      ValueId off = b.binop(Op::Shl, pi, mod.c_i32(3));
      va = b.cast(Op::ZExt, emit_buf_load(mod, b, tg_tri, 3u, off, mod.ty_i16(), 2u), mod.ty_i32());
      vb = b.cast(Op::ZExt, emit_buf_load(mod, b, tg_tri, 3u, b.binop(Op::Add, off, mod.c_i32(2)), mod.ty_i16(), 2u), mod.ty_i32());
      vc = b.cast(Op::ZExt, emit_buf_load(mod, b, tg_tri, 3u, b.binop(Op::Add, off, mod.c_i32(4)), mod.ty_i16(), 2u), mod.ty_i32());
    }
    ValueId w1 = flip_wind ? vc : vb, w2 = flip_wind ? vb : vc;
    ValueId pvs[3] = {va, w1, w2};
    if (xfb_args) emit_xfb_tes_prim(*xfb_args->tes_l, mod, b, xfb_args->tg_xfb, *xfb_args->xfb, 3u, pvs, xfb_args->xfb_flags, xfb_args->ctrl_addr);
    b.mesh_set_index(mesh, base, b.cast(Op::Trunc, va, mod.ty_i8()));
    b.mesh_set_index(mesh, b.binop(Op::Add, base, mod.c_i32(1)), b.cast(Op::Trunc, w1, mod.ty_i8()));
    b.mesh_set_index(mesh, b.binop(Op::Add, base, mod.c_i32(2)), b.cast(Op::Trunc, w2, mod.ty_i8()));
    if (tg_vlay.valid() || tg_vvp.valid()) emit_tess_prim_vp_layer(mod, b, mesh, pi, va, tg_vlay, tg_vvp);
    emit_tess_prim_cull(mod, b, mesh, pi, tg_vcull, cull_n, pvs, 3u);
  }
  if (prim_id_val.valid()) b.mesh_set_prim_data("i32", mesh, 0u, pi, prim_id_val);
  b.store(pi_al, b.binop(Op::Add, pi, mod.c_i32(32)), 4u);
  b.br(p_cond);
  b.set_block(p_done);
}

struct TessMeshPayVals {
  ValueId f0, f1, f2, f3, fi0, fi1;
  ValueId s0, s1, s2, s3, si0, si1;
  ValueId patch_id, y_sign, db_off, cull_bits;
};

TessMeshPayVals load_tess_mesh_pay(Module &mmod, Builder &b, ValueId pay_i8) {
  TessMeshPayVals pv;
  pv.f0  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(0),  mmod.ty_float(), 4u);
  pv.f1  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(4),  mmod.ty_float(), 4u);
  pv.f2  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(8),  mmod.ty_float(), 4u);
  pv.f3  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(12), mmod.ty_float(), 4u);
  pv.fi0 = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(16), mmod.ty_float(), 4u);
  pv.fi1 = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(20), mmod.ty_float(), 4u);
  pv.s0  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(48), mmod.ty_i32(), 4u);
  pv.s1  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(52), mmod.ty_i32(), 4u);
  pv.s2  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(56), mmod.ty_i32(), 4u);
  pv.s3  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(60), mmod.ty_i32(), 4u);
  pv.si0 = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(64), mmod.ty_i32(), 4u);
  pv.si1 = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(68), mmod.ty_i32(), 4u);
  pv.patch_id  = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(72), mmod.ty_i32(), 4u);
  pv.y_sign    = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(88), mmod.ty_float(), 4u);
  pv.db_off    = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(100), mmod.ty_float(), 4u);
  pv.cull_bits = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(104), mmod.ty_i32(), 4u);
  return pv;
}

ValueId emit_tess_tc_for_vtx(Module &mmod, Builder &b, uint32_t domain, uint32_t spacing,
                             uint32_t domain_origin, bool unique_pts, ValueId base_g,
                             ValueId tg_uv, ValueId vidx, const TessMeshPayVals &pv) {
  ValueId uv4;
  if (unique_pts) {
    ValueId g = b.binop(Op::Add, base_g, vidx);
    if (domain == 0u)      uv4 = emit_unique_quad_uv4(mmod, b, g, spacing, pv.s0, pv.s1, pv.s2, pv.s3, pv.si0, pv.si1, pv.f0, pv.f1, pv.f2, pv.f3, pv.fi0, pv.fi1);
    else if (domain == 1u) uv4 = emit_unique_tri_uv4(mmod, b, g, spacing, pv.s0, pv.s1, pv.s2, pv.si0, pv.f0, pv.f1, pv.f2, pv.fi0);
    else                   uv4 = emit_unique_iso_uv4(mmod, b, g, spacing, pv.s0, pv.s1, pv.f0, pv.f1);
  } else {
    uv4 = emit_buf_load(mmod, b, tg_uv, 3u, b.binop(Op::Shl, vidx, mmod.c_i32(4)), mmod.ty_f4(), 16u);
  }
  ValueId tx = b.extract_elt(uv4, 0u), ty = b.extract_elt(uv4, 1u), tz = b.extract_elt(uv4, 2u);
  if (domain == 0u && domain_origin == 1u) ty = b.binop(Op::FSub, mmod.c_float(1.0f), ty);
  return b.make_f3(tx, ty, tz);
}

void emit_tess_gen_domain_tile(Module &mmod, Builder &b, uint32_t domain, uint32_t spacing,
                               ValueId pay_i8, ValueId tile_idx, ValueId tg_uv, ValueId tg_tri,
                               ValueId vc_al, ValueId pc_al, const TessMeshPayVals &pv) {
  b.store(vc_al, mmod.c_i32(0), 4u);
  b.store(pc_al, mmod.c_i32(0), 4u);
  if (domain == 0u) {
    emit_quads_domain(mmod, b, pay_i8, tile_idx, tg_uv, tg_tri, vc_al, pc_al, spacing,
                      pv.s0, pv.s1, pv.s2, pv.s3, pv.si0, pv.si1, pv.f0, pv.f1, pv.f2, pv.f3, pv.fi0, pv.fi1);
  } else if (domain == 1u) {
    emit_triangles_domain(mmod, b, pay_i8, tile_idx, tg_uv, tg_tri, vc_al, pc_al, spacing,
                          pv.s0, pv.s1, pv.s2, pv.si0, pv.f0, pv.f1, pv.f2, pv.fi0);
  } else {
    emit_isolines_domain(mmod, b, pay_i8, tile_idx, tg_uv, tg_tri, vc_al, pc_al, spacing,
                         pv.s0, pv.s1, pv.f0, pv.f1);
  }
}

void add_tess_mesh_std_params(Module &mmod, uint32_t pay_words, uint32_t pay_bytes,
                              bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas,
                              uint32_t &mesh_p, uint32_t &pay_p, uint32_t &tid_p, uint32_t &tgid_p) {
  TypeId pay_st  = mmod.ty_struct({mmod.ty_array(mmod.ty_i32(), pay_words)}, false);
  TypeId pay_ptr = mmod.ty_ptr(pay_st, 6u);
  mesh_p = (uint32_t)ptypes.size();
  ptypes.push_back(mmod.ty_mesh_ptr());
  ParamMeta pm_m; pm_m.kind = ParamKind::MeshObject; pm_m.type_name = "mesh"; pm_m.arg_name = "mesh_out";
  pmetas.push_back(pm_m);
  pay_p = (uint32_t)ptypes.size();
  ptypes.push_back(pay_ptr);
  ParamMeta pm_pay; pm_pay.kind = ParamKind::RayPayload; pm_pay.addrspace = 6u;
  pm_pay.elem_size = pay_bytes; pm_pay.elem_align = 4u; pm_pay.type_name = "_TessPay"; pm_pay.arg_name = "pay";
  pmetas.push_back(pm_pay);
  tid_p = (uint32_t)ptypes.size();
  ptypes.push_back(mmod.ty_i32());
  ParamMeta pm_tid; pm_tid.kind = ParamKind::ThreadIndexInThreadgroup; pm_tid.type_name = "uint"; pm_tid.arg_name = "tid";
  pmetas.push_back(pm_tid);
  tgid_p = (uint32_t)ptypes.size();
  ptypes.push_back(mmod.ty_i3());
  ParamMeta pm_tgid; pm_tgid.kind = ParamKind::ThreadgroupPosInGrid; pm_tgid.type_name = "uint3"; pm_tgid.arg_name = "tgid";
  pmetas.push_back(pm_tgid);
}

struct TessMeshSharedCfg {
  const TessCompileIn &in;
  SpvLowerer &tes_l;
  const LowerOpts &eopt;
  uint32_t tes_pos, tes_end;
  uint32_t out_cp, domain, spacing;
  bool ccw, pt_mode, poly_point, unique_pts;
  uint32_t kPatchOff, kCpOff, pay_bytes, pay_words;
  const EmbedIoLayout &cp_lay;
  const EmbedIoLayout &patch_lay;
  TessMeshBudget budget;
  const XfbLayout &xfb;
};

void init_tes_lower_ctx(const TessMeshSharedCfg &cfg, Module &mmod, FuncId mfn, BlockId start_bb,
                        const ResourcePlanner &planner, const StageResourcePlan &tes_plan,
                        ValueId pay_i8, ValueId tc, ValueId patch_id, LowerCtx &ec) {
  ec.fn = mfn;
  ec.b_ptr = bs_mem::make_unique<Builder>(mmod, mfn);
  ec.b_ptr->set_block(start_bb);
  ec.embed_mode = true;
  ec.override_tess_coord = tc;
  ec.override_prim_id = patch_id;
  ec.override_patch_verts = mmod.c_i32((int32_t)cfg.out_cp);
  ec.embed_tf_outer_ptr = ec.b_ptr->gep(mmod.ty_i8(), pay_i8, {mmod.c_i32(24)});
  ec.embed_tf_inner_ptr = ec.b_ptr->gep(mmod.ty_i8(), pay_i8, {mmod.c_i32(40)});
  ec.embed_tf_as = 6u;
  ec.embed_in = {ec.b_ptr->gep(mmod.ty_i8(), pay_i8, {mmod.c_i32((int32_t)cfg.kCpOff)}),
                 6u, cfg.cp_lay.total_bytes, cfg.cp_lay.pos_off, cfg.cp_lay.psize_off,
                 cfg.cp_lay.clip_off, cfg.cp_lay.cull_off, cfg.cp_lay.loc_off};
  ec.embed_patch_in = {ec.b_ptr->gep(mmod.ty_i8(), pay_i8, {mmod.c_i32((int32_t)cfg.kPatchOff)}),
                       6u, 0u, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, cfg.patch_lay.loc_off};
  init_embedded_stage_ctx(cfg.tes_l, ec, planner, tes_plan, true);
}

bool emit_tess_only_vtx_loop(const TessMeshSharedCfg &cfg, Module &mmod, FuncId mfn, Builder &b,
                             const ResourcePlanner &planner, const StageResourcePlan &tes_plan,
                             const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &out_attrs,
                             ValueId mesh, ValueId pay_i8, ValueId tid, ValueId vc, ValueId base_g,
                             ValueId tg_uv, ValueId tg_tri, ValueId p_start,
                             uint32_t tg_vlay_id, uint32_t tg_vvp_id, uint32_t tg_vcull_id,
                             uint32_t tg_xfb_id, uint32_t tes_cull_n, const TessMeshPayVals &pv) {
  ValueId vi_al = b.alloca_entry(mmod.ty_i32(), 4u);
  b.store(vi_al, tid, 4u);
  BlockId v_cond = b.new_block(), v_body = b.new_block(), v_ret = b.new_block(), v_done = b.new_block();
  b.br(v_cond);
  b.set_block(v_cond);
  ValueId vi = b.load(vi_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, vi, vc), v_body, v_done);
  b.set_block(v_body);
  {
    ValueId src_v = vi;
    if (p_start.valid()) {
      int32_t vpp = (cfg.domain == 2u) ? 2 : 3;
      ValueId lp = b.binop(Op::UDiv, vi, mmod.c_i32(vpp));
      ValueId cn = b.binop(Op::URem, vi, mmod.c_i32(vpp));
      ValueId tp = b.binop(Op::Add, p_start, lp);
      ValueId toff = b.binop(Op::Add, b.binop(Op::Shl, tp, mmod.c_i32(3)), b.binop(Op::Shl, cn, mmod.c_i32(1)));
      src_v = b.cast(Op::ZExt, emit_buf_load(mmod, b, tg_tri, 3u, toff, mmod.ty_i16(), 2u), mmod.ty_i32());
    }
    ValueId tc = emit_tess_tc_for_vtx(mmod, b, cfg.domain, cfg.spacing, cfg.in.domain_origin,
                                      cfg.unique_pts, base_g, tg_uv, src_v, pv);
    LowerCtx ec(mmod, cfg.eopt);
    init_tes_lower_ctx(cfg, mmod, mfn, b.current_block(), planner, tes_plan, pay_i8, tc, pv.patch_id, ec);
    if (tg_vlay_id != UINT32_MAX) { ec.embed_out_layer_alloca = ec.b_ptr->alloca_entry(mmod.ty_i32(), 4u); ec.b_ptr->store(ec.embed_out_layer_alloca, mmod.c_i32(0), 4u); }
    if (tg_vvp_id != UINT32_MAX)  { ec.embed_out_vp_alloca    = ec.b_ptr->alloca_entry(mmod.ty_i32(), 4u); ec.b_ptr->store(ec.embed_out_vp_alloca,    mmod.c_i32(0), 4u); }
    ec.embed_ret_bb = v_ret;
    if (!cfg.tes_l.lower_embedded_body(ec, cfg.tes_pos, cfg.tes_end)) return false;
    ec.b_ptr->set_block(v_ret);
    if (tg_xfb_id != UINT32_MAX) emit_xfb_tes_pack_vtx(cfg.tes_l, ec, ec.b_ptr->addr_of_tg(tg_xfb_id), vi, cfg.xfb);
    ValueId pos = ec.b_ptr->load(ec.embed_out_pos_alloca, 16u);
    pos = ec.b_ptr->insert_elt(pos, ec.b_ptr->binop(Op::FMul, ec.b_ptr->extract_elt(pos, 1u), pv.y_sign), 1u);
    if (cfg.poly_point) pos = emit_apply_point_depth_bias(mmod, *ec.b_ptr, pos, pv.db_off);
    ec.b_ptr->mesh_set_position(mesh, vi, pos);
    if (cfg.pt_mode) {
      ValueId psz = ec.embed_out_psize_alloca.valid() ? ec.b_ptr->load(ec.embed_out_psize_alloca, 4u) : mmod.c_float(1.0f);
      ec.b_ptr->mesh_set_point_size(mesh, vi, ec.b_ptr->air_binary("air.fmin.f32", ec.b_ptr->air_binary("air.fmax.f32", psz, mmod.c_float(1.0f), true), mmod.c_float(511.0f), true));
    }
    emit_embed_mesh_vtx_attrs(cfg.tes_l, ec, mesh, vi, out_attrs);
    if (tg_vlay_id != UINT32_MAX) emit_buf_store(mmod, *ec.b_ptr, ec.b_ptr->addr_of_tg(tg_vlay_id), 3u, ec.b_ptr->binop(Op::Shl, vi, mmod.c_i32(2)), ec.b_ptr->load(ec.embed_out_layer_alloca, 4u), 4u);
    if (tg_vvp_id != UINT32_MAX)  emit_buf_store(mmod, *ec.b_ptr, ec.b_ptr->addr_of_tg(tg_vvp_id),  3u, ec.b_ptr->binop(Op::Shl, vi, mmod.c_i32(2)), ec.b_ptr->load(ec.embed_out_vp_alloca, 4u), 4u);
    if (tg_vcull_id != UINT32_MAX && ec.cull_out_agg_id != UINT32_MAX && ec.cull_out_agg_id < ec.agg_allocas.size()) {
      ValueId cptr = ec.b_ptr->addr_of_tg(tg_vcull_id);
      ValueId cbase = ec.b_ptr->binop(Op::Shl, vi, mmod.c_i32(5));
      const auto &cslots = ec.agg_allocas[ec.cull_out_agg_id];
      for (uint32_t k = 0u; k < tes_cull_n && k < cslots.size(); k++) {
        emit_buf_store(mmod, *ec.b_ptr, cptr, 3u, ec.b_ptr->binop(Op::Add, cbase, mmod.c_i32((int32_t)(k * 4u))), ec.b_ptr->load(cslots[k], 4u), 4u);
      }
    }
    ec.b_ptr->store(vi_al, ec.b_ptr->binop(Op::Add, vi, mmod.c_i32(32)), 4u);
    ec.b_ptr->br(v_cond);
  }
  b.set_block(v_done);
  return true;
}

struct TessTileBounds {
  ValueId vc;
  ValueId pc;
  ValueId base_g;
  ValueId p_start;
};

TessTileBounds emit_tess_only_tile_bounds(const TessMeshSharedCfg &cfg, Module &mmod, Builder &b,
                                          ValueId pay_i8, ValueId tid, ValueId tgid_x,
                                          ValueId tg_uv, ValueId tg_tri, ValueId tg_cnt,
                                          const TessMeshPayVals &pv) {
  TessTileBounds tb{};
  if (cfg.unique_pts) {
    ValueId total_v = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(76), mmod.ty_i32(), 4u);
    tb.base_g = (cfg.budget.max_v == 256u)
                    ? b.binop(Op::Shl, tgid_x, mmod.c_i32(8))
                    : b.binop(Op::Mul, tgid_x, mmod.c_i32((int32_t)cfg.budget.max_v));
    ValueId rem_v = b.select(b.icmp(ICmpPred::UGt, total_v, tb.base_g), b.binop(Op::Sub, total_v, tb.base_g), mmod.c_i32(0));
    ValueId mv = mmod.c_i32((int32_t)cfg.budget.max_v);
    tb.vc = b.select(b.icmp(ICmpPred::UGt, rem_v, mv), mv, rem_v);
    tb.pc = mmod.c_i32(0);
    return tb;
  }
  ValueId tile_idx = tgid_x, chunk_idx = mmod.c_i32(0);
  if (cfg.budget.chunked) {
    ValueId ch_raw = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(96), mmod.ty_i32(), 4u);
    ValueId ch = b.select(b.icmp(ICmpPred::ULt, ch_raw, mmod.c_i32(1)), mmod.c_i32(1), ch_raw);
    tile_idx = b.binop(Op::UDiv, tgid_x, ch);
    chunk_idx = b.binop(Op::URem, tgid_x, ch);
  }
  BlockId gen_bb = b.new_block(), post_gen_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, tid, mmod.c_i32(0)), gen_bb, post_gen_bb);
  b.set_block(gen_bb);
  ValueId vc_al = b.alloca_entry(mmod.ty_i32(), 4u), pc_al = b.alloca_entry(mmod.ty_i32(), 4u);
  emit_tess_gen_domain_tile(mmod, b, cfg.domain, cfg.spacing, pay_i8, tile_idx, tg_uv, tg_tri, vc_al, pc_al, pv);
  emit_buf_store(mmod, b, tg_cnt, 3u, mmod.c_i32(0), b.load(vc_al, 4u), 4u);
  emit_buf_store(mmod, b, tg_cnt, 3u, mmod.c_i32(4), b.load(pc_al, 4u), 4u);
  b.br(post_gen_bb);
  b.set_block(post_gen_bb);
  b.wg_barrier(2u, 5u, 1u);
  tb.vc = emit_buf_load(mmod, b, tg_cnt, 3u, mmod.c_i32(0), mmod.ty_i32(), 4u);
  tb.pc = emit_buf_load(mmod, b, tg_cnt, 3u, mmod.c_i32(4), mmod.ty_i32(), 4u);
  if (cfg.budget.chunked) {
    ValueId cp_c = mmod.c_i32((int32_t)cfg.budget.chunk_prims);
    tb.p_start = b.binop(Op::Mul, chunk_idx, cp_c);
    ValueId rem_p = b.select(b.icmp(ICmpPred::UGt, tb.pc, tb.p_start), b.binop(Op::Sub, tb.pc, tb.p_start), mmod.c_i32(0));
    tb.pc = b.select(b.icmp(ICmpPred::UGt, rem_p, cp_c), cp_c, rem_p);
    tb.vc = b.binop(Op::Mul, tb.pc, mmod.c_i32((cfg.domain == 2u) ? 2 : 3));
  }
  return tb;
}

bool emit_tess_only_mesh_mod(const TessMeshSharedCfg &cfg, Module &mmod) {
  bs_mem::Vec<TypeId> ptypes;
  bs_mem::Vec<ParamMeta> pmetas;
  ResourcePlanner planner;
  StageResourcePlan tes_plan;
  if (!planner.plan_embedded_stage(mmod, cfg.tes_l, cfg.eopt, cfg.tes_pos, cfg.tes_end, 0u,
                                   tes_plan, ptypes, pmetas)) return false;
  uint32_t mesh_p = 0u, pay_p = 0u, tid_p = 0u, tgid_p = 0u;
  add_tess_mesh_std_params(mmod, cfg.pay_words, cfg.pay_bytes, ptypes, pmetas, mesh_p, pay_p, tid_p, tgid_p);

  FuncId mfn = mmod.add_entry("mesh_vk", Stage::Mesh, mmod.ty_void(), ptypes, pmetas, {});
  Function &fn_ref = mmod.funcs[mfn.id];
  fn_ref.mesh_max_verts = cfg.budget.max_v; fn_ref.mesh_max_prims = cfg.budget.max_p;
  fn_ref.mesh_topology  = cfg.pt_mode ? 2u : (cfg.domain == 2u ? 1u : 0u);
  fn_ref.float_ctrl_mask = cfg.tes_l.float_ctrl_mask;
  fn_ref.mesh_vtx_attrs.push_back(OutputMeta{OutputKind::Position, 0u, 0u, true, {}, "float4", "pos"});
  if (cfg.pt_mode) fn_ref.mesh_vtx_attrs.push_back(OutputMeta{OutputKind::PointSize, 0u, 0u, false, {}, "float", "psize"});
  bs_mem::Vec<LowerCtx::EmbedMeshAttr> out_attrs;
  collect_embed_mesh_vtx_attrs(cfg.tes_l, "tout", fn_ref.mesh_vtx_attrs, out_attrs);
  bool tes_uses_layer = false, tes_uses_vp = false;
  scan_stage_out_vp_layer(cfg.tes_l, tes_uses_layer, tes_uses_vp);
  uint32_t tes_cull_n = cfg.tes_l.scan_dist_builtin_count(kScOutput, kBiCullDistance);
  if (cfg.in.emit_prim_id) fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::MeshPrimitiveData, 0u, 0u, false, "user(bs_prim_id)", "uint", "prim_id"});
  if (tes_uses_layer) fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::RenderTargetArrayIndex, 0u, 0u, false, {}, "uint", "layer"});
  if (tes_uses_vp)    fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::ViewportArrayIndex, 0u, 0u, false, {}, "uint", "vp"});
  if (tes_cull_n > 0u) fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::PrimitiveCulled, 0u, 0u, false, {}, "bool", "cull"});
  uint32_t tg_vlay_id  = tes_uses_layer ? mmod.add_tg_global("_tg_vlay",  256u * 4u,  4u) : UINT32_MAX;
  uint32_t tg_vvp_id   = tes_uses_vp    ? mmod.add_tg_global("_tg_vvp",   256u * 4u,  4u) : UINT32_MAX;
  uint32_t tg_vcull_id = (tes_cull_n > 0u) ? mmod.add_tg_global("_tg_vcull", 256u * 32u, 4u) : UINT32_MAX;
  uint32_t tg_xfb_id   = (cfg.xfb.active && cfg.xfb.stream_pack_bytes[0] > 0u)
                             ? mmod.add_tg_global("_tg_xfb", cfg.budget.max_v * cfg.xfb.stream_pack_bytes[0], 16u) : UINT32_MAX;
  uint32_t tg_uv_id    = cfg.unique_pts ? UINT32_MAX : mmod.add_tg_global("_tg_uv",  256u * 16u, 16u);
  uint32_t tg_tri_id   = cfg.unique_pts ? UINT32_MAX : mmod.add_tg_global("_tg_tri", 512u * 8u,  8u);
  uint32_t tg_cnt_id   = cfg.unique_pts ? UINT32_MAX : mmod.add_tg_global("_tg_cnt", 8u,         4u);

  Builder b(mmod, mfn);
  ValueId mesh = b.param(mesh_p), pay_i8 = b.cast(Op::BitCast, b.param(pay_p), mmod.ty_ptr(mmod.ty_i8(), 6u));
  ValueId tid = b.param(tid_p), tgid_x = b.extract_elt(b.param(tgid_p), 0u);
  ValueId tg_uv  = cfg.unique_pts ? ValueId{} : b.addr_of_tg(tg_uv_id);
  ValueId tg_tri = cfg.unique_pts ? ValueId{} : b.addr_of_tg(tg_tri_id);
  ValueId tg_cnt = cfg.unique_pts ? ValueId{} : b.addr_of_tg(tg_cnt_id);
  TessMeshPayVals pv = load_tess_mesh_pay(mmod, b, pay_i8);
  TessTileBounds tb = emit_tess_only_tile_bounds(cfg, mmod, b, pay_i8, tid, tgid_x, tg_uv, tg_tri, tg_cnt, pv);

  if (!emit_tess_only_vtx_loop(cfg, mmod, mfn, b, planner, tes_plan, out_attrs,
                               mesh, pay_i8, tid, tb.vc, tb.base_g, tg_uv, tg_tri, tb.p_start,
                               tg_vlay_id, tg_vvp_id, tg_vcull_id, tg_xfb_id, tes_cull_n, pv)) return false;
  if (tg_vlay_id != UINT32_MAX || tg_vvp_id != UINT32_MAX || tg_vcull_id != UINT32_MAX || tg_xfb_id != UINT32_MAX) b.wg_barrier(2u, 5u, 1u);
  ValueId tg_vlay  = (tg_vlay_id  != UINT32_MAX) ? b.addr_of_tg(tg_vlay_id)  : ValueId{};
  ValueId tg_vvp   = (tg_vvp_id   != UINT32_MAX) ? b.addr_of_tg(tg_vvp_id)   : ValueId{};
  ValueId tg_vcull = (tg_vcull_id != UINT32_MAX) ? b.addr_of_tg(tg_vcull_id) : ValueId{};
  ValueId p_lim = cfg.pt_mode ? tb.vc : (cfg.unique_pts ? mmod.c_i32(0) : tb.pc);
  TessXfbPrimArgs xfb_a{};
  if (cfg.xfb.active) {
    xfb_a.tes_l = &cfg.tes_l; xfb_a.xfb = &cfg.xfb;
    xfb_a.tg_xfb = (tg_xfb_id != UINT32_MAX) ? b.addr_of_tg(tg_xfb_id) : ValueId{};
    emit_load_pay_xfb_ctrl(mmod, b, pay_i8, 112, xfb_a.xfb_flags, xfb_a.ctrl_addr);
  }
  if (!cfg.unique_pts || cfg.pt_mode) {
    const bool flip_wind = (cfg.domain == 1u) ? ((!cfg.ccw) != (cfg.in.domain_origin == 0u)) : cfg.ccw;
    emit_tess_prim_loop(mmod, b, mesh, tid, p_lim, tg_tri, tg_vlay, tg_vvp, tg_vcull, tes_cull_n,
                        cfg.domain, cfg.pt_mode, flip_wind, cfg.budget.chunked && !cfg.unique_pts,
                        cfg.in.emit_prim_id ? pv.patch_id : ValueId{}, cfg.xfb.active ? &xfb_a : nullptr);
  }
  BlockId cnt_bb = b.new_block(), exit_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, tid, mmod.c_i32(0)), cnt_bb, exit_bb);
  b.set_block(cnt_bb);
  b.mesh_set_prim_count(mesh, emit_xfb_raster_prim_count(mmod, b, p_lim, cfg.xfb.active, xfb_a.xfb_flags));
  b.br(exit_bb);
  b.set_block(exit_bb); b.ret_void();
  return true;
}

bool emit_tess_gs_eval_prim(const TessMeshSharedCfg &cfg, Module &mmod, FuncId mfn, Builder &b,
                            const ResourcePlanner &planner, const StageResourcePlan &tes_plan,
                            const EmbedIoLayout &gs_in_lay, ValueId pay_i8, ValueId tg_uv,
                            ValueId tg_tri, ValueId tg_gs_in, ValueId base_g, ValueId tes_p,
                            uint32_t gs_in_verts, const TessMeshPayVals &pv) {
  const bool flip_wind = (cfg.domain == 1u) ? ((!cfg.ccw) != (cfg.in.domain_origin == 0u)) : cfg.ccw;
  ValueId v0 = tes_p, v1 = tes_p, v2 = tes_p;
  if (!cfg.pt_mode && gs_in_verts >= 2u) {
    ValueId off = b.binop(Op::Shl, tes_p, mmod.c_i32(3));
    ValueId a16 = emit_buf_load(mmod, b, tg_tri, 3u, off, mmod.ty_i16(), 2u);
    ValueId b16 = emit_buf_load(mmod, b, tg_tri, 3u, b.binop(Op::Add, off, mmod.c_i32(2)), mmod.ty_i16(), 2u);
    v0 = b.cast(Op::ZExt, a16, mmod.ty_i32());
    if (cfg.domain == 2u || gs_in_verts == 2u) {
      v1 = b.cast(Op::ZExt, b16, mmod.ty_i32());
      v2 = v1;
    } else {
      ValueId c16 = emit_buf_load(mmod, b, tg_tri, 3u, b.binop(Op::Add, off, mmod.c_i32(4)), mmod.ty_i16(), 2u);
      v1 = b.cast(Op::ZExt, flip_wind ? c16 : b16, mmod.ty_i32());
      v2 = b.cast(Op::ZExt, flip_wind ? b16 : c16, mmod.ty_i32());
    }
  }
  ValueId k_al = b.alloca_entry(mmod.ty_i32(), 4u);
  b.store(k_al, mmod.c_i32(0), 4u);
  BlockId kc = b.new_block(), kb = b.new_block(), kr = b.new_block(), kd = b.new_block();
  b.br(kc);
  b.set_block(kc);
  ValueId kv = b.load(k_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, kv, mmod.c_i32((int32_t)gs_in_verts)), kb, kd);
  b.set_block(kb);
  ValueId vk = b.select(b.icmp(ICmpPred::Eq, kv, mmod.c_i32(0)), v0,
                        b.select(b.icmp(ICmpPred::Eq, kv, mmod.c_i32(1)), v1, v2));
  ValueId tc = emit_tess_tc_for_vtx(mmod, b, cfg.domain, cfg.spacing, cfg.in.domain_origin,
                                    cfg.unique_pts, base_g, tg_uv, vk, pv);
  LowerCtx ec(mmod, cfg.eopt);
  init_tes_lower_ctx(cfg, mmod, mfn, b.current_block(), planner, tes_plan, pay_i8, tc, pv.patch_id, ec);
  ec.embed_ret_bb = kr;
  if (!cfg.tes_l.lower_embedded_body(ec, cfg.tes_pos, cfg.tes_end)) return false;
  ec.b_ptr->set_block(kr);
  ValueId k_off = ec.b_ptr->binop(Op::Mul, kv, mmod.c_i32((int32_t)gs_in_lay.total_bytes));
  emit_flush_embed_vs_outputs(cfg.tes_l, ec, tg_gs_in, 3u, k_off, gs_in_lay);
  ec.b_ptr->store(k_al, ec.b_ptr->binop(Op::Add, kv, mmod.c_i32(1)), 4u);
  ec.b_ptr->br(kc);
  b.set_block(kd);
  return true;
}

struct TessGsInvocCfg {
  SpvLowerer &gs_l;
  const LowerOpts &gopt;
  const ResourcePlanner &planner;
  const StageResourcePlan &gs_plan;
  const EmbedIoLayout &gs_in_lay;
  const bs_mem::Vec<LowerCtx::EmbedMeshAttr> &gs_attrs;
  uint32_t mesh_p, gs_pos, gs_end, gs_max_v, gs_cull_n, mesh_max_v, raster_stream;
  ValueId tg_gcull;
  XfbGsState *xfb_state;
  bool gs_uses_layer, gs_uses_vp, gs_poly_pt;
};

bool emit_tess_gs_run_invoc(const TessGsInvocCfg &ic, Module &mmod, FuncId mfn, Builder &b,
                            BlockId s_gs, BlockId s_ret, BlockId s_cond, ValueId tg_gs,
                            ValueId vtx_al, ValueId prim_al, ValueId strip_al, ValueId cap_al,
                            ValueId s_al, ValueId sv, ValueId inv, const TessMeshPayVals &pv) {
  b.set_block(s_gs);
  b.store(strip_al, mmod.c_i32(0), 4u);
  if (ic.xfb_state) {
    for (uint32_t st = 0u; st < 4u; st++) b.store(ic.xfb_state->streams[st].strip_len_al, mmod.c_i32(0), 4u);
  }
  ValueId raw_cap = b.binop(Op::Add, b.load(vtx_al, 4u), mmod.c_i32((int32_t)ic.gs_max_v));
  ValueId mv_c = mmod.c_i32((int32_t)ic.mesh_max_v);
  b.store(cap_al, b.select(b.icmp(ICmpPred::UGt, raw_cap, mv_c), mv_c, raw_cap), 4u);
  LowerCtx gc(mmod, ic.gopt);
  gc.fn = mfn; gc.mesh_obj_param = ic.mesh_p; gc.embed_mode = true;
  gc.gs_out_topo = ic.gs_l.gs_out_topo; gc.gs_poly_point = ic.gs_poly_pt; gc.gs_max_verts = ic.mesh_max_v;
  gc.gs_out_attr_order = ic.gs_attrs;
  gc.gs_cull_count = ic.gs_cull_n; gc.gs_cull_tg_ptr = ic.tg_gcull;
  gc.gs_raster_stream = ic.raster_stream; gc.gs_xfb_state = ic.xfb_state;
  gc.b_ptr = bs_mem::make_unique<Builder>(mmod, mfn);
  gc.b_ptr->set_block(s_gs);
  gc.gs_y_sign = pv.y_sign; gc.gs_db_off = pv.db_off; gc.override_prim_id = pv.patch_id; gc.override_inv_id = inv;
  gc.embed_in = {tg_gs, 3u, ic.gs_in_lay.total_bytes, ic.gs_in_lay.pos_off, ic.gs_in_lay.psize_off,
                 ic.gs_in_lay.clip_off, ic.gs_in_lay.cull_off, ic.gs_in_lay.loc_off};
  init_embedded_stage_ctx(ic.gs_l, gc, ic.planner, ic.gs_plan, true);
  gc.gs_vtx_cnt_alloca = vtx_al; gc.gs_prim_cnt_alloca = prim_al;
  gc.gs_strip_len_alloca = strip_al; gc.gs_vtx_cap_alloca = cap_al;
  if (ic.gs_uses_layer) { gc.embed_out_layer_alloca = gc.b_ptr->alloca_entry(mmod.ty_i32(), 4u); gc.b_ptr->store(gc.embed_out_layer_alloca, mmod.c_i32(0), 4u); }
  if (ic.gs_uses_vp)    { gc.embed_out_vp_alloca    = gc.b_ptr->alloca_entry(mmod.ty_i32(), 4u); gc.b_ptr->store(gc.embed_out_vp_alloca,    mmod.c_i32(0), 4u); }
  gc.embed_ret_bb = s_ret;
  if (!ic.gs_l.lower_embedded_body(gc, ic.gs_pos, ic.gs_end)) return false;
  gc.b_ptr->set_block(s_ret);
  gc.b_ptr->store(s_al, gc.b_ptr->binop(Op::Add, sv, mmod.c_i32(1)), 4u);
  gc.b_ptr->br(s_cond);
  return true;
}

FuncId setup_tess_gs_mesh_entry(const TessMeshSharedCfg &cfg, SpvLowerer &gs_l, Module &mmod,
                                const bs_mem::Vec<TypeId> &ptypes, const bs_mem::Vec<ParamMeta> &pmetas,
                                bs_mem::Vec<LowerCtx::EmbedMeshAttr> &gs_attrs,
                                bool &gs_uses_layer, bool &gs_uses_vp, uint32_t &gs_cull_n) {
  FuncId mfn = mmod.add_entry("mesh_vk", Stage::Mesh, mmod.ty_void(), ptypes, pmetas, {});
  Function &fn_ref = mmod.funcs[mfn.id];
  const uint8_t eff_topo = cfg.poly_point ? 2u : gs_l.gs_out_topo;
  fn_ref.mesh_max_verts = cfg.budget.max_v; fn_ref.mesh_max_prims = cfg.budget.max_p;
  fn_ref.mesh_topology  = eff_topo;
  fn_ref.float_ctrl_mask = (uint8_t)(cfg.tes_l.float_ctrl_mask | gs_l.float_ctrl_mask);
  fn_ref.mesh_vtx_attrs.push_back(OutputMeta{OutputKind::Position, 0u, 0u, true, {}, "float4", "pos"});
  if (eff_topo == 2u) fn_ref.mesh_vtx_attrs.push_back(OutputMeta{OutputKind::PointSize, 0u, 0u, false, {}, "float", "psize"});
  collect_embed_mesh_vtx_attrs(gs_l, "gout", fn_ref.mesh_vtx_attrs, gs_attrs,
                               cfg.in.rasterization_stream, cfg.xfb.active || cfg.in.rasterization_stream != 0u);
  scan_stage_out_vp_layer(gs_l, gs_uses_layer, gs_uses_vp);
  gs_cull_n = gs_l.scan_dist_builtin_count(kScOutput, kBiCullDistance);
  if (gs_uses_layer) fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::RenderTargetArrayIndex, 0u, 0u, false, {}, "uint", "layer"});
  if (gs_uses_vp)    fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::ViewportArrayIndex, 0u, 0u, false, {}, "uint", "vp"});
  if (gs_cull_n > 0u) fn_ref.mesh_prim_attrs.push_back(OutputMeta{OutputKind::PrimitiveCulled, 0u, 0u, false, {}, "bool", "cull"});
  return mfn;
}

ValueId emit_tess_gs_tile_pc(const TessMeshSharedCfg &cfg, Module &mmod, Builder &b, ValueId pay_i8,
                             ValueId tile_idx, ValueId tg_uv, ValueId tg_tri,
                             const TessMeshPayVals &pv, ValueId &base_g) {
  if (cfg.unique_pts) {
    ValueId total_v = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(76), mmod.ty_i32(), 4u);
    base_g = b.binop(Op::Shl, tile_idx, mmod.c_i32(8));
    ValueId rem_v = b.select(b.icmp(ICmpPred::UGt, total_v, base_g), b.binop(Op::Sub, total_v, base_g), mmod.c_i32(0));
    return b.select(b.icmp(ICmpPred::UGt, rem_v, mmod.c_i32(256)), mmod.c_i32(256), rem_v);
  }
  ValueId vc_al = b.alloca_entry(mmod.ty_i32(), 4u), pc_al = b.alloca_entry(mmod.ty_i32(), 4u);
  emit_tess_gen_domain_tile(mmod, b, cfg.domain, cfg.spacing, pay_i8, tile_idx, tg_uv, tg_tri, vc_al, pc_al, pv);
  return b.load(pc_al, 4u);
}

bool emit_tess_gs_mesh_mod(const TessMeshSharedCfg &cfg, SpvLowerer &gs_l, const LowerOpts &gopt,
                           uint32_t gs_pos, uint32_t gs_end, uint32_t invocs, uint32_t gs_max_v,
                           uint32_t gs_per_tg, Module &mmod) {
  bs_mem::Vec<TypeId> ptypes; bs_mem::Vec<ParamMeta> pmetas;
  ResourcePlanner planner; StageResourcePlan tes_plan, gs_plan;
  if (!planner.plan_embedded_stage(mmod, cfg.tes_l, cfg.eopt, cfg.tes_pos, cfg.tes_end, 0u, tes_plan, ptypes, pmetas)) return false;
  if (!planner.plan_embedded_stage(mmod, gs_l, gopt, gs_pos, gs_end, 0u, gs_plan, ptypes, pmetas)) return false;
  uint32_t mesh_p = 0u, pay_p = 0u, tid_p = 0u, tgid_p = 0u;
  add_tess_mesh_std_params(mmod, cfg.pay_words, cfg.pay_bytes, ptypes, pmetas, mesh_p, pay_p, tid_p, tgid_p);

  const uint32_t gs_in_verts = std::clamp(gs_l.gs_in_verts, 1u, 3u);
  EmbedIoLayout gs_in_lay = build_embed_io_layout(gs_l, kScInput, false, true);
  bs_mem::Vec<LowerCtx::EmbedMeshAttr> gs_attrs;
  bool gs_uses_layer = false, gs_uses_vp = false;
  uint32_t gs_cull_n = 0u;
  FuncId mfn = setup_tess_gs_mesh_entry(cfg, gs_l, mmod, ptypes, pmetas, gs_attrs, gs_uses_layer, gs_uses_vp, gs_cull_n);
  uint32_t tg_uv_id    = cfg.unique_pts ? UINT32_MAX : mmod.add_tg_global("_tg_uv",  256u * 16u, 16u);
  uint32_t tg_tri_id   = cfg.unique_pts ? UINT32_MAX : mmod.add_tg_global("_tg_tri", 512u * 8u,  8u);
  uint32_t tg_gs_id    = mmod.add_tg_global("_tg_gs_in", gs_in_verts * gs_in_lay.total_bytes, 16u);
  uint32_t tg_gcull_id = (gs_cull_n > 0u) ? mmod.add_tg_global("_tg_gcull", 256u * 32u, 4u) : UINT32_MAX;

  Builder b(mmod, mfn);
  BlockId run_bb = b.new_block(), exit_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, b.param(tid_p), mmod.c_i32(0)), run_bb, exit_bb);
  b.set_block(run_bb);
  ValueId mesh = b.param(mesh_p), pay_i8 = b.cast(Op::BitCast, b.param(pay_p), mmod.ty_ptr(mmod.ty_i8(), 6u));
  ValueId tg_uv = cfg.unique_pts ? ValueId{} : b.addr_of_tg(tg_uv_id), tg_tri = cfg.unique_pts ? ValueId{} : b.addr_of_tg(tg_tri_id);
  ValueId tg_gs = b.addr_of_tg(tg_gs_id), tg_gcull = (tg_gcull_id != UINT32_MAX) ? b.addr_of_tg(tg_gcull_id) : ValueId{};
  TessMeshPayVals pv = load_tess_mesh_pay(mmod, b, pay_i8);
  ValueId global_tg = b.binop(Op::Add, emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(92), mmod.ty_i32(), 4u),
                              b.extract_elt(b.param(tgid_p), 0u));
  ValueId chunks_raw = emit_buf_load(mmod, b, pay_i8, 6u, mmod.c_i32(96), mmod.ty_i32(), 4u);
  ValueId chunks = b.select(b.icmp(ICmpPred::ULt, chunks_raw, mmod.c_i32(1)), mmod.c_i32(1), chunks_raw);
  ValueId tile_idx = b.binop(Op::UDiv, global_tg, chunks), chunk_idx = b.binop(Op::URem, global_tg, chunks);
  ValueId base_g;
  ValueId pc = emit_tess_gs_tile_pc(cfg, mmod, b, pay_i8, tile_idx, tg_uv, tg_tri, pv, base_g);

  ValueId vtx_al = b.alloca_entry(mmod.ty_i32(), 4u), prim_al = b.alloca_entry(mmod.ty_i32(), 4u);
  ValueId strip_al = b.alloca_entry(mmod.ty_i32(), 4u), cap_al = b.alloca_entry(mmod.ty_i32(), 4u);
  ValueId cached_al = b.alloca_entry(mmod.ty_i32(), 4u), s_al = b.alloca_entry(mmod.ty_i32(), 4u);
  b.store(vtx_al, mmod.c_i32(0), 4u); b.store(prim_al, mmod.c_i32(0), 4u);
  b.store(strip_al, mmod.c_i32(0), 4u); b.store(cached_al, mmod.c_i32(-1), 4u); b.store(s_al, mmod.c_i32(0), 4u);

  BlockId s_cond = b.new_block(), s_chk = b.new_block(), s_eval = b.new_block();
  BlockId s_gs = b.new_block(), s_ret = b.new_block(), s_done = b.new_block(), s_in = b.new_block();
  b.br(s_cond);
  b.set_block(s_cond);
  ValueId sv = b.load(s_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, sv, mmod.c_i32((int32_t)gs_per_tg)), s_chk, s_done);
  b.set_block(s_chk);
  ValueId flat_gi = b.binop(Op::Add, b.binop(Op::Mul, chunk_idx, mmod.c_i32((int32_t)gs_per_tg)), sv);
  ValueId tes_p = b.binop(Op::UDiv, flat_gi, mmod.c_i32((int32_t)invocs)), inv = b.binop(Op::URem, flat_gi, mmod.c_i32((int32_t)invocs));
  b.cond_br(b.icmp(ICmpPred::ULt, tes_p, pc), s_in, s_done);
  b.set_block(s_in);
  b.cond_br(b.icmp(ICmpPred::Ne, tes_p, b.load(cached_al, 4u)), s_eval, s_gs);
  b.set_block(s_eval);
  if (!emit_tess_gs_eval_prim(cfg, mmod, mfn, b, planner, tes_plan, gs_in_lay, pay_i8,
                              tg_uv, tg_tri, tg_gs, base_g, tes_p, gs_in_verts, pv)) return false;
  b.store(cached_al, tes_p, 4u); b.br(s_gs);

  ValueId xfb_flags{}, ctrl_addr{};
  XfbGsState xfb_state;
  if (cfg.xfb.active) {
    emit_load_pay_xfb_ctrl(mmod, b, pay_i8, 112, xfb_flags, ctrl_addr);
    init_xfb_gs_state(gs_l, mmod, b, cfg.xfb, gs_l.gs_out_topo, xfb_flags, ctrl_addr, xfb_state);
  }
  TessGsInvocCfg ic{gs_l, gopt, planner, gs_plan, gs_in_lay, gs_attrs, mesh_p, gs_pos, gs_end, gs_max_v, gs_cull_n, cfg.budget.max_v, cfg.in.rasterization_stream, tg_gcull, cfg.xfb.active ? &xfb_state : nullptr, gs_uses_layer, gs_uses_vp, cfg.poly_point};
  if (!emit_tess_gs_run_invoc(ic, mmod, mfn, b, s_gs, s_ret, s_cond, tg_gs,
                              vtx_al, prim_al, strip_al, cap_al, s_al, sv, inv, pv)) return false;
  b.set_block(s_done); b.mesh_set_prim_count(mesh, emit_xfb_raster_prim_count(mmod, b, b.load(prim_al, 4u), cfg.xfb.active, xfb_flags)); b.br(exit_bb);
  b.set_block(exit_bb); b.ret_void();
  return true;
}

void emit_tess_tcs_payload_copy(Module &omod, Builder &b, ValueId tid, uint32_t out_cp,
                                ValueId tg_tcs, ValueId tg_pout, ValueId pay_i8,
                                uint32_t cp_base_off, uint32_t patch_base_off,
                                const EmbedIoLayout &tcs_tg_lay, const EmbedIoLayout &cp_lay,
                                const EmbedIoLayout &tcs_pout_lay, const EmbedIoLayout &patch_lay) {
  BlockId cp_bb = b.new_block(), post_cp_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::ULt, tid, omod.c_i32((int32_t)out_cp)), cp_bb, post_cp_bb);
  b.set_block(cp_bb);
  ValueId src_cpo = b.binop(Op::Mul, tid, omod.c_i32((int32_t)tcs_tg_lay.total_bytes));
  ValueId dst_cpo = b.binop(Op::Add, omod.c_i32((int32_t)cp_base_off), b.binop(Op::Mul, tid, omod.c_i32((int32_t)cp_lay.total_bytes)));
  emit_copy_embed_layout_tg_to_pay(omod, b, tg_tcs, src_cpo, pay_i8, dst_cpo, tcs_tg_lay, cp_lay);
  b.br(post_cp_bb);
  b.set_block(post_cp_bb);

  BlockId po_bb = b.new_block(), post_po_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, tid, omod.c_i32(0)), po_bb, post_po_bb);
  b.set_block(po_bb);
  emit_copy_embed_layout_tg_to_pay(omod, b, tg_pout, omod.c_i32(0), pay_i8, omod.c_i32((int32_t)patch_base_off), tcs_pout_lay, patch_lay);
  b.br(post_po_bb);
  b.set_block(post_po_bb);
  b.wg_barrier(16u, 5u, 1u); /* mem_object_data before thread 0 dispatches mesh grid */
}

void fill_tess_lower_opts(const TessCompileIn &in, LowerOpts &vopt, LowerOpts &copt,
                          LowerOpts &eopt, LowerOpts &gopt) {
  auto set_common = [&](LowerOpts &o, uint32_t stg, uint32_t sc, const p_vk_kit_spirv_spec_const_t *sp,
                        const char *ep, uint32_t rob) {
    o.stage = stg; o.spec_count = sc; o.specs = sp; o.spv_entry_name = ep; o.robust_flags = rob;
    o.bind_map_count = in.bind_map_count; o.bind_map = in.bind_map;
    o.argbuf_set_mask = in.argbuf_set_mask; o.opt_level = in.opt_level;
    o.multiview = in.multiview; o.shader_vt = in.shader_vt;
  };
  set_common(vopt, 0u, in.vs_spec_count,  in.vs_specs,  in.vs_spv_entry,  in.vs_robust_flags);
  vopt.flip_y = false; vopt.pull_vtx = in.pull_vtx;
  set_common(copt, 3u, in.tcs_spec_count, in.tcs_specs, in.tcs_spv_entry, in.tcs_robust_flags);
  set_common(eopt, 4u, in.tes_spec_count, in.tes_specs, in.tes_spv_entry, in.tes_robust_flags);
  set_common(gopt, 7u, in.gs_spec_count,  in.gs_specs,  in.gs_spv_entry,  in.gs_robust_flags);
}

}  // namespace

bool lower_tess_modules(const TessCompileIn &in, Module &omod, Module &mmod,
                        TessCompileOut &out, StageFailInfo *fail_info) {
  auto fail = [&](const char *w, const SpvLowerer *sl = nullptr, uint32_t code = 0u,
                  const bs_mem::Str &det = {}, uint32_t ln = 0u) -> bool {
    if (fail_info) {
      fail_info->reason = (sl && sl->fail_reason) ? sl->fail_reason : w;
      fail_info->code   = (sl && sl->fail_reason) ? sl->fail_code : code;
      fail_info->line   = (sl && sl->fail_line) ? sl->fail_line : (ln ? ln : __LINE__);
      fail_info->detail = (sl && !sl->fail_detail.empty()) ? sl->fail_detail : det;
    }
    return false;
  };
  if (!in.vs_words || in.vs_wc < 6u || !in.tes_words || in.tes_wc < 6u) return fail("tess_args");
  const bool has_tcs = (in.tcs_words != nullptr && in.tcs_wc >= 6u);
  const bool has_gs  = (in.gs_words  != nullptr && in.gs_wc  >= 6u);

  LowerOpts vopt, copt, eopt, gopt;
  fill_tess_lower_opts(in, vopt, copt, eopt, gopt);

  SpvLowerer vs_l, tcs_l, tes_l, gs_l;
  if (!vs_l.parse(in.vs_words, in.vs_wc, vopt)) return fail("tess_vs_parse", &vs_l);
  if (has_tcs && !tcs_l.parse(in.tcs_words, in.tcs_wc, copt)) return fail("tess_tcs_parse", &tcs_l);
  if (!tes_l.parse(in.tes_words, in.tes_wc, eopt)) return fail("tess_tes_parse", &tes_l);
  if (has_gs && !gs_l.parse(in.gs_words, in.gs_wc, gopt)) return fail("tess_gs_parse", &gs_l);

  uint32_t vs_pos = 0u, vs_end = 0u, tcs_pos = 0u, tcs_end = 0u, tes_pos = 0u, tes_end = 0u, gs_pos = 0u, gs_end = 0u;
  if (!vs_l.locate_entry_span(vs_pos, vs_end)) return fail("tess_vs_entry");
  if (has_tcs && !tcs_l.locate_entry_span(tcs_pos, tcs_end)) return fail("tess_tcs_entry");
  if (!tes_l.locate_entry_span(tes_pos, tes_end)) return fail("tess_tes_entry");
  if (has_gs && !gs_l.locate_entry_span(gs_pos, gs_end)) return fail("tess_gs_entry");

  XfbLayout xfb = has_gs ? build_xfb_layout(gs_l) : build_xfb_layout(tes_l);
  const uint32_t in_cp   = std::clamp(in.patch_cp ? in.patch_cp : 3u, 1u, 32u);
  const uint32_t raw_ocp = (has_tcs && tcs_l.tess_out_verts > 0u) ? tcs_l.tess_out_verts
                           : (tes_l.tess_out_verts > 0u ? tes_l.tess_out_verts : in_cp);
  const uint32_t out_cp  = std::clamp(raw_ocp, 1u, 32u);
  const uint32_t obj_tpg = std::max(in_cp, out_cp);
  const uint32_t domain  = (tes_l.tess_domain  != 0xFFu) ? tes_l.tess_domain  : ((has_tcs && tcs_l.tess_domain  != 0xFFu) ? tcs_l.tess_domain  : 0u);
  const uint32_t spacing = (tes_l.tess_spacing != 0xFFu) ? tes_l.tess_spacing : ((has_tcs && tcs_l.tess_spacing != 0xFFu) ? tcs_l.tess_spacing : 0u);
  const bool     ccw     = (((tes_l.tess_ccw != 0xFFu) ? tes_l.tess_ccw : ((has_tcs && tcs_l.tess_ccw != 0xFFu) ? tcs_l.tess_ccw : 1u)) != 0u);
  const bool     nat_pt  = (tes_l.tess_point_mode != 0u) || (has_tcs && tcs_l.tess_point_mode != 0u);
  const bool     poly_pt = in.poly_point && (has_gs ? (gs_l.gs_out_topo == 0u) : (domain != 2u && !nat_pt));
  const bool     pt_mode = nat_pt || (!has_gs && poly_pt);
  const bool     unique_pts = pt_mode || (!has_gs && !xfb.active && in.disable_rasterization);
  uint32_t       out_topo = 0u, gs_invocs = 1u, gs_max_v = 4u, gs_per_tg = 1u, obj_grid_z = 1u;
  const TessMeshBudget budget = init_tess_budget_and_gs(tes_l, gs_l, has_gs, pt_mode, has_gs && poly_pt, unique_pts,
      in.emit_prim_id, domain, xfb.stream_pack_bytes[0], in.rasterization_stream, has_gs && (xfb.active || in.rasterization_stream != 0u),
      out_topo, gs_invocs, gs_max_v, gs_per_tg, obj_grid_z);

  /* Deterministic shared I/O layouts (TCS threadgroup superset + minimal TES payload) */
  TessIoPlan iop;
  if (!build_tess_io_plan(tcs_l, has_tcs, tes_l, out_cp, iop, xfb.active)) return fail("tess_payload_oob");
  const EmbedIoLayout &vs_lay = iop.vs_lay, &tcs_tg_lay = iop.tcs_tg_lay, &cp_lay = iop.pay_cp_lay;
  const EmbedIoLayout &tcs_pout_lay = iop.tcs_pout_lay, &patch_lay = iop.pay_patch_lay;
  const uint32_t kPatchOff = iop.k_patch_off, kCpOff = iop.k_cp_off;
  const uint32_t pay_bytes = iop.pay_bytes, pay_words = pay_bytes / 4u;

  /* =========================================================================
   * 1. BUILD METAL 4 OBJECT SHADER (`obj_vk`)
   * ========================================================================= */
  {
    bs_mem::Vec<TypeId> ptypes;
    bs_mem::Vec<ParamMeta> pmetas;
    ResourcePlanner planner;
    StageResourcePlan vs_plan, tcs_plan;
    if (!planner.plan_embedded_stage(omod, vs_l, vopt, vs_pos, vs_end, (1u << 20) | (1u << 21),
                                     vs_plan, ptypes, pmetas)) return fail("tess_vs_res", &vs_l);
    if (has_tcs) {
      if (!planner.plan_embedded_stage(omod, tcs_l, copt, tcs_pos, tcs_end, (1u << 20) | (1u << 21),
                                       tcs_plan, ptypes, pmetas)) return fail("tess_tcs_res", &tcs_l);
    }

    EmbedObjStdParams sp = add_embed_obj_std_params(omod, pay_words, pay_bytes, xfb.active, "_TessPay", ptypes, pmetas);
    uint32_t tdp_p = sp.tdp, ib_p = sp.ib, tid_p = sp.tid, tgid_p = sp.tgid, pay_p = sp.pay, mgp_p = sp.mgp;

    FuncId ofn = omod.add_entry("obj_vk", Stage::Object, omod.ty_void(), ptypes, pmetas, {}); omod.funcs[ofn.id].float_ctrl_mask = (uint8_t)(vs_l.float_ctrl_mask | (has_tcs ? tcs_l.float_ctrl_mask : 0u));
    uint32_t tg_tf_id   = omod.add_tg_global("_tg_tf", 24u, 16u);
    uint32_t tg_vs_id   = has_tcs ? omod.add_tg_global("_tg_vs", in_cp * vs_lay.total_bytes, 16u) : UINT32_MAX;
    uint32_t tg_tcs_id  = has_tcs ? omod.add_tg_global("_tg_tcs", out_cp * tcs_tg_lay.total_bytes, 16u) : UINT32_MAX;
    uint32_t tg_pout_id = has_tcs ? omod.add_tg_global("_tg_pout", tcs_pout_lay.total_bytes, 16u) : UINT32_MAX;

    Builder b(omod, ofn);
    ValueId tdp  = b.param(tdp_p), ib = b.param(ib_p);
    ValueId tid  = b.param(tid_p), tgid = b.param(tgid_p);
    ValueId patch_id = b.extract_elt(tgid, 0u);
    ValueId first_inst = emit_buf_load(omod, b, tdp, 2u, omod.c_i32(4), omod.ty_i32(), 4u);
    ValueId inst_id = b.binop(Op::Add, first_inst, b.extract_elt(tgid, 1u));
    ValueId pay_i8 = b.cast(Op::BitCast, b.param(pay_p), omod.ty_ptr(omod.ty_i8(), 6u));
    ValueId tg_tf  = b.addr_of_tg(tg_tf_id);
    ValueId tg_vs  = has_tcs ? b.addr_of_tg(tg_vs_id) : b.gep(omod.ty_i8(), pay_i8, {omod.c_i32((int32_t)kCpOff)});
    uint32_t vs_dst_as = has_tcs ? 3u : 6u;

    /* Init default tess factors = 1.0f on thread 0 */
    BlockId init_bb = b.new_block(), post_init_bb = b.new_block();
    b.cond_br(b.icmp(ICmpPred::Eq, tid, omod.c_i32(0)), init_bb, post_init_bb);
    b.set_block(init_bb);
    for (int32_t k = 0; k < 6; k++) emit_buf_store(omod, b, tg_tf, 3u, omod.c_i32(k * 4), omod.c_float(1.0f), 4u);
    b.br(post_init_bb);
    b.set_block(post_init_bb);
    b.wg_barrier(2u, 5u, 1u);

    /* Stage 1: Embedded VS for tid < in_cp */
    BlockId vs_bb = b.new_block(), vs_ret_bb = b.new_block(), post_vs_bb = b.new_block();
    b.cond_br(b.icmp(ICmpPred::ULt, tid, omod.c_i32((int32_t)in_cp)), vs_bb, post_vs_bb);

    b.set_block(vs_bb);
    {
      LowerCtx vc(omod, vopt);
      vc.fn = ofn;
      vc.b_ptr = bs_mem::make_unique<Builder>(omod, ofn);
      vc.b_ptr->set_block(vs_bb);
      vc.embed_mode = true;
      vc.override_vid = emit_pull_vid_from_tdp(omod, *vc.b_ptr, tdp, ib, patch_id, tid, in_cp);
      vc.override_iid = inst_id;
      vc.override_bv  = emit_buf_load(omod, *vc.b_ptr, tdp, 2u, omod.c_i32(8), omod.ty_i32(), 4u);
      vc.override_bi  = first_inst;
      init_embedded_stage_ctx(vs_l, vc, planner, vs_plan, true);
      if (!vs_l.emit_pull_vertex_inputs(vc)) return fail("tess_vs_pull", &vs_l);
      vc.embed_ret_bb = vs_ret_bb;
      if (!vs_l.lower_embedded_body(vc, vs_pos, vs_end)) return fail("tess_vs_body", &vs_l);

      vc.b_ptr->set_block(vs_ret_bb);
      ValueId cp_off = vc.b_ptr->binop(Op::Mul, tid, omod.c_i32((int32_t)vs_lay.total_bytes));
      emit_flush_embed_vs_outputs(vs_l, vc, tg_vs, vs_dst_as, cp_off, vs_lay);
      vc.b_ptr->br(post_vs_bb);
    }

    b.set_block(post_vs_bb);
    b.wg_barrier(has_tcs ? 2u : 18u, 5u, 1u); /* !has_tcs writes addrspace(6) pay.cp -> mem_object_data */

    /* Stage 2: Embedded TCS for tid < out_cp (if present) */
    if (has_tcs) {
      ValueId tg_tcs  = b.addr_of_tg(tg_tcs_id);
      ValueId tg_pout = b.addr_of_tg(tg_pout_id);
      BlockId tcs_bb = b.new_block(), tcs_ret_bb = b.new_block(), post_tcs_bb = b.new_block();
      b.cond_br(b.icmp(ICmpPred::ULt, tid, omod.c_i32((int32_t)out_cp)), tcs_bb, post_tcs_bb);

      b.set_block(tcs_bb);
      {
        LowerCtx cc(omod, copt);
        cc.fn = ofn;
        cc.b_ptr = bs_mem::make_unique<Builder>(omod, ofn);
        cc.b_ptr->set_block(tcs_bb);
        cc.embed_mode = true;
        cc.override_inv_id = tid;
        cc.override_prim_id = patch_id;
        cc.override_patch_verts = omod.c_i32((int32_t)in_cp);
        cc.embed_tf_outer_ptr = tg_tf;
        cc.embed_tf_inner_ptr = cc.b_ptr->gep(omod.ty_i8(), tg_tf, {omod.c_i32(16)});
        cc.embed_tf_as = 3u;
        cc.embed_in = {tg_vs, 3u, vs_lay.total_bytes, vs_lay.pos_off, vs_lay.psize_off, vs_lay.clip_off, vs_lay.cull_off, vs_lay.loc_off};
        cc.embed_out = {tg_tcs, 3u, tcs_tg_lay.total_bytes, tcs_tg_lay.pos_off, tcs_tg_lay.psize_off, tcs_tg_lay.clip_off, tcs_tg_lay.cull_off, tcs_tg_lay.loc_off};
        cc.embed_patch_out = {tg_pout, 3u, 0u, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, tcs_pout_lay.loc_off};
        init_embedded_stage_ctx(tcs_l, cc, planner, tcs_plan, false);
        cc.embed_ret_bb = tcs_ret_bb;
        if (!tcs_l.lower_embedded_body(cc, tcs_pos, tcs_end)) return fail("tess_tcs_body", &tcs_l);
        cc.b_ptr->set_block(tcs_ret_bb);
        cc.b_ptr->br(post_tcs_bb);
      }

      b.set_block(post_tcs_bb);
      b.wg_barrier(2u, 5u, 1u);

      /* Copy tg_tcs[tid] -> pay.cp[tid] and tg_pout -> pay.patch_in, then barrier mem_object_data */
      emit_tess_tcs_payload_copy(omod, b, tid, out_cp, tg_tcs, tg_pout, pay_i8,
                                 kCpOff, kPatchOff, tcs_tg_lay, cp_lay, tcs_pout_lay, patch_lay);
    }

    /* Stage 3: Thread 0 evaluates Vulkan cull check, spacing quantization, and spawns Mesh TGs */
    BlockId t0_bb = b.new_block(), cull_bb = b.new_block(), active_bb = b.new_block(), exit_bb = b.new_block();
    b.cond_br(b.icmp(ICmpPred::Eq, tid, omod.c_i32(0)), t0_bb, exit_bb);

    b.set_block(t0_bb);
    ValueId o0 = emit_buf_load(omod, b, tg_tf, 3u, omod.c_i32(0),  omod.ty_float(), 4u);
    ValueId o1 = emit_buf_load(omod, b, tg_tf, 3u, omod.c_i32(4),  omod.ty_float(), 4u);
    ValueId o2 = emit_buf_load(omod, b, tg_tf, 3u, omod.c_i32(8),  omod.ty_float(), 4u);
    ValueId o3 = emit_buf_load(omod, b, tg_tf, 3u, omod.c_i32(12), omod.ty_float(), 4u);
    ValueId i0 = emit_buf_load(omod, b, tg_tf, 3u, omod.c_i32(16), omod.ty_float(), 4u);
    ValueId i1 = emit_buf_load(omod, b, tg_tf, 3u, omod.c_i32(20), omod.ty_float(), 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(24), o0, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(28), o1, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(32), o2, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(36), o3, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(40), i0, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(44), i1, 4u);

    auto bad_f = [&](ValueId x) { return b.fcmp(FCmpPred::ULe, x, omod.c_float(0.0f)); };
    ValueId cull = b.binop(Op::Or, bad_f(o0), bad_f(o1));
    if (domain <= 1u) cull = b.binop(Op::Or, cull, bad_f(o2));
    if (domain == 0u) cull = b.binop(Op::Or, cull, bad_f(o3));
    b.cond_br(cull, cull_bb, active_bb);

    b.set_block(cull_bb);
    b.mesh_set_grid_props(b.param(mgp_p), omod.c_zero(omod.ty_i3()));
    b.br(exit_bb);

    b.set_block(active_bb);
    uint32_t s0_spc = (domain == 2u) ? 0u : spacing;
    o0 = emit_clamp_tess(omod, b, o0, s0_spc);
    o1 = emit_clamp_tess(omod, b, o1, spacing);
    o2 = emit_clamp_tess(omod, b, o2, spacing);
    o3 = emit_clamp_tess(omod, b, o3, spacing);
    i0 = emit_clamp_tess(omod, b, i0, spacing);
    i1 = emit_clamp_tess(omod, b, i1, spacing);
    ValueId s0  = emit_segs_from_factor(omod, b, o0, s0_spc);
    ValueId s1  = emit_segs_from_factor(omod, b, o1, spacing);
    ValueId s2  = emit_segs_from_factor(omod, b, o2, spacing);
    ValueId s3  = emit_segs_from_factor(omod, b, o3, spacing);
    ValueId si0 = emit_segs_from_factor(omod, b, i0, spacing);
    ValueId si1 = emit_segs_from_factor(omod, b, i1, spacing);

    const int32_t bump_i = (spacing == 2u) ? 3 : 2;
    const float   bump_f = (spacing == 2u) ? 1.0f : 2.0f;
    if (domain == 0u) {
      ValueId any_out = b.binop(Op::Or, b.binop(Op::Or, b.icmp(ICmpPred::UGt, s0, omod.c_i32(1)),
                                                b.icmp(ICmpPred::UGt, s1, omod.c_i32(1))),
                                b.binop(Op::Or, b.icmp(ICmpPred::UGt, s2, omod.c_i32(1)),
                                                b.icmp(ICmpPred::UGt, s3, omod.c_i32(1))));
      ValueId any_gt1 = b.binop(Op::Or, any_out,
                                b.binop(Op::Or, b.icmp(ICmpPred::UGt, si0, omod.c_i32(1)),
                                                b.icmp(ICmpPred::UGt, si1, omod.c_i32(1))));
      ValueId b0 = b.binop(Op::And, any_gt1, b.icmp(ICmpPred::ULe, si0, omod.c_i32(1)));
      ValueId b1 = b.binop(Op::And, any_gt1, b.icmp(ICmpPred::ULe, si1, omod.c_i32(1)));
      si0 = b.select(b0, omod.c_i32(bump_i), si0); i0 = b.select(b0, omod.c_float(bump_f), i0);
      si1 = b.select(b1, omod.c_i32(bump_i), si1); i1 = b.select(b1, omod.c_float(bump_f), i1);
    } else if (domain == 1u) {
      ValueId any_out = b.binop(Op::Or, b.binop(Op::Or, b.icmp(ICmpPred::UGt, s0, omod.c_i32(1)),
                                                b.icmp(ICmpPred::UGt, s1, omod.c_i32(1))),
                                b.icmp(ICmpPred::UGt, s2, omod.c_i32(1)));
      ValueId b0 = b.binop(Op::And, any_out, b.icmp(ICmpPred::ULe, si0, omod.c_i32(1)));
      si0 = b.select(b0, omod.c_i32(bump_i), si0); i0 = b.select(b0, omod.c_float(bump_f), i0);
    }

    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(0),  o0, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(4),  o1, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(8),  o2, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(12), o3, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(16), i0, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(20), i1, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(48), s0, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(52), s1, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(56), s2, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(60), s3, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(64), si0, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(68), si1, 4u);
    emit_buf_store(omod, b, pay_i8, 6u, omod.c_i32(72), patch_id, 4u);
    emit_store_tdp_raster_pay(omod, b, tdp, pay_i8, 88, 104, 100);
    if (xfb.active) emit_store_tdp_xfb_pay(omod, b, tdp, pay_i8, 112, ValueId{});

    TessGridPlan gplan = unique_pts
                             ? emit_unique_grid_plan(omod, b, pay_i8, domain, has_gs ? 256u : budget.max_v, (has_gs || budget.chunked) ? 1024u : 64u, s0, s1, s2, s3, si0, si1)
                             : emit_raster_grid_plan(omod, b, pay_i8, domain, s0, s1, s2, s3, si0, si1);
    emit_tess_obj_grid_dispatch(omod, b, pay_i8, b.param(mgp_p), tgid, gplan, has_gs || (!unique_pts && budget.chunked), has_gs ? gs_invocs : 1u, has_gs ? gs_per_tg : budget.chunk_prims);
    b.br(exit_bb);

    b.set_block(exit_bb);
    b.ret_void();
  }

  /* =========================================================================
   * 2. BUILD METAL 4 MESH SHADER (`mesh_vk`)
   * ========================================================================= */
  TessMeshSharedCfg mcfg{in, tes_l, eopt, tes_pos, tes_end, out_cp, domain, spacing,
                         ccw, pt_mode, poly_pt, unique_pts, kPatchOff, kCpOff, pay_bytes, pay_words, cp_lay, patch_lay, budget, xfb};
  if (has_gs) {
    if (!emit_tess_gs_mesh_mod(mcfg, gs_l, gopt, gs_pos, gs_end, gs_invocs, gs_max_v, gs_per_tg, mmod)) {
      return fail("tess_gs_mesh", gs_l.fail_reason ? &gs_l : (tes_l.fail_reason ? &tes_l : nullptr));
    }
  } else if (!emit_tess_only_mesh_mod(mcfg, mmod)) {
    return fail("tess_tes_body", tes_l.fail_reason ? &tes_l : nullptr);
  }

  out.payload_bytes     = pay_bytes;
  out.max_obj_threads   = obj_tpg;
  out.max_mesh_threads  = has_gs ? 1u : 32u;
  out.max_mesh_grid_tgs = (has_gs || budget.chunked) ? 1024u : 64u;
  out.in_cp_count       = in_cp;
  out.out_cp_count      = out_cp;
  out.domain            = domain;
  out.obj_grid_z        = obj_grid_z;
  out.out_topology      = out_topo;
  out.obj_ssa_tag       = "tess_obj_verify_ssa";
  out.obj_fin_tag       = "tess_obj_verify";
  out.mesh_ssa_tag      = has_gs ? "tess_gs_mesh_verify_ssa" : "tess_mesh_verify_ssa";
  out.mesh_fin_tag      = has_gs ? "tess_gs_mesh_verify"     : "tess_mesh_verify";
  return true;
}

}  // namespace forge_air
