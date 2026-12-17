/*
 * Blacksmith/smelter/src/smelter_spv_lower_tex.cpp
 * Direct SPIR-V -> Metal 4.0 Apple AIR image, texture, sampler, gather,
 * storage-image, texture-atomic, and image-query lowering.
 */
#include "p_vk_kit_spirv_internal.hpp"

namespace forge_air {

namespace {

struct AirNullTexEntry {
  const char *opaque_name;
  const char *air_fn;
};

constexpr AirNullTexEntry kAirNullTexTable[] = {
  { "struct._texture_1d_t",          "air.is_null_texture_1d"          },
  { "struct._texture_1d_array_t",    "air.is_null_texture_1d_array"    },
  { "struct._texture_buffer_1d_t",   "air.is_null_texture_buffer_1d"   },
  { "struct._texture_2d_t",          "air.is_null_texture_2d"          },
  { "struct._texture_2d_array_t",    "air.is_null_texture_2d_array"    },
  { "struct._texture_2d_ms_t",       "air.is_null_texture_2d_ms"       },
  { "struct._texture_2d_ms_array_t", "air.is_null_texture_2d_ms_array" },
  { "struct._texture_3d_t",          "air.is_null_texture_3d"          },
  { "struct._texture_cube_t",        "air.is_null_texture_cube"        },
  { "struct._texture_cube_array_t",  "air.is_null_texture_cube_array"  },
  { "struct._depth_2d_t",            "air.is_null_depth_2d"            },
  { "struct._depth_2d_array_t",      "air.is_null_depth_2d_array"      },
  { "struct._depth_2d_ms_t",         "air.is_null_depth_2d_ms"         },
  { "struct._depth_2d_ms_array_t",   "air.is_null_depth_2d_ms_array"   },
  { "struct._depth_cube_t",          "air.is_null_depth_cube"          },
  { "struct._depth_cube_array_t",    "air.is_null_depth_cube_array"    },
};

ValueId emit_is_null_tex(Module &mod, Builder &b, ValueId tex_val) {
  TypeId ty = mod.value_type(tex_val);
  const Type &pt = mod.types[ty.id];
  if (pt.kind != TypeKind::Pointer || !pt.elem.valid()) return {};
  const Type &et = mod.types[pt.elem.id];
  if (et.kind != TypeKind::OpaqueStruct) return {};
  for (const AirNullTexEntry &e : kAirNullTexTable) {
    if (et.name == e.opaque_name) {
      return b.call(mod.declare_func(e.air_fn, mod.ty_i1(), {ty}), {tex_val}, false);
    }
  }
  return {};
}

template <typename Fn>
ValueId guard_null_tex_val(LowerCtx &c, ValueId tex_val, Fn &&emit_body) {
  if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) == 0u) return emit_body();
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId is_null = emit_is_null_tex(mod, b, tex_val);
  if (!is_null.valid()) return emit_body();
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(is_null, mg_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  ValueId val = emit_body();
  if (!val.valid()) return {};
  BlockId end_bb = b.current_block();
  b.br(mg_bb);
  c.add_edge(end_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
  TypeId rty = mod.value_type(val);
  return b.phi(rty, {{mod.c_zero(rty), from_bb}, {val, end_bb}});
}

template <typename Fn>
void guard_null_tex_void(LowerCtx &c, ValueId tex_val, Fn &&emit_body) {
  if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) == 0u) { emit_body(); return; }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId is_null = emit_is_null_tex(mod, b, tex_val);
  if (!is_null.valid()) { emit_body(); return; }
  BlockId from_bb = b.current_block();
  BlockId ok_bb   = b.new_block();
  BlockId mg_bb   = b.new_block();
  b.cond_br(is_null, mg_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  emit_body();
  BlockId end_bb = b.current_block();
  b.br(mg_bb);
  c.add_edge(end_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
}

const char *air_tex_query_suffix(uint32_t dim, bool arrayed, bool is_ms, bool is_depth) {
  if (dim == 5u) return "texture_buffer_1d";
  if (dim == 2u) return "texture_3d";
  if (dim == 3u) {
    if (is_depth) return arrayed ? "depth_cube_array" : "depth_cube";
    return arrayed ? "texture_cube_array" : "texture_cube";
  }
  if (dim == 0u || dim == 1u || dim == 6u) {
    if (is_ms) return arrayed ? "texture_2d_ms_array" : "texture_2d_ms";
    if (is_depth) return arrayed ? "depth_2d_array" : "depth_2d";
    return arrayed ? "texture_2d_array" : "texture_2d";
  }
  return nullptr;
}

ValueId trim_tex_result(Module &mod, Builder &b, const bs_mem::Vec<SType> &types,
                        uint32_t rtid, uint8_t img_elem_kind, ValueId res) {
  const SType &rt = types[rtid];
  if ((img_elem_kind != 0u && rt.kind == STypeKind::Int && rt.bits == 32u) ||
      (img_elem_kind == 0u && rt.kind == STypeKind::Float && rt.bits == 32u)) {
    return b.extract_elt(res, 0u);
  }
  if (rt.kind == STypeKind::Vec && rt.count < 4u) {
    bs_mem::Vec<uint32_t> m(rt.count);
    for (uint32_t k = 0u; k < rt.count; k++) m[k] = k;
    return b.shuffle(res, res, m);
  }
  (void)mod;
  return res;
}

ValueId ensure_depth_tex_ptr(Module &mod, Builder &b, uint32_t dim, bool arrayed, ValueId img_val) {
  TypeId want = (dim == 0u || dim == 1u) ? (arrayed ? mod.ty_depth2d_array_ptr() : mod.ty_depth2d_ptr())
              : (dim == 3u)              ? (arrayed ? mod.ty_depthcube_array_ptr() : mod.ty_depthcube_ptr())
                                         : TypeId{};
  if (!want.valid()) return {};
  return (mod.value_type(img_val) == want) ? img_val : b.cast(Op::BitCast, img_val, want);
}

enum class ImgOpdKind : uint8_t {
  None = 0, Bias, Lod, Grad, Offset, ConstOffsets, Sample, MinLod, MakeAvail, MakeVis, CoherentFlag, FlagOnly,
};

struct ImgOpArgs {
  ValueId  lod_or_bias;
  ValueId  lod_i32;
  ValueId  min_lod;
  ValueId  off_v;
  ValueId  off_i2;
  ValueId  off_i3;
  ValueId  dx;
  ValueId  dy;
  ValueId  sample_idx;
  ValueId  offs4[4];
  bool     has_off = false;
  bool     has_lod = false;
  bool     has_grad = false;
  bool     has_bias = false;
  bool     has_const_offs4 = false;
  bool     dev_coherent = false;
  bool     make_avail = false;
  bool     make_vis = false;
  uint32_t avail_scope = 1u;
  uint32_t vis_scope = 1u;
};

struct ImgOperandSpec {
  uint32_t   bit;
  uint8_t    nwords;
  ImgOpdKind kind;
};

constexpr ImgOperandSpec kImgOperands[15] = {
  { 0x0001u, 1u, ImgOpdKind::Bias         }, /* Bias */
  { 0x0002u, 1u, ImgOpdKind::Lod          }, /* Lod */
  { 0x0004u, 2u, ImgOpdKind::Grad         }, /* Grad (dx, dy) */
  { 0x0008u, 1u, ImgOpdKind::Offset       }, /* ConstOffset */
  { 0x0010u, 1u, ImgOpdKind::Offset       }, /* Offset */
  { 0x0020u, 1u, ImgOpdKind::ConstOffsets }, /* ConstOffsets */
  { 0x0040u, 1u, ImgOpdKind::Sample       }, /* Sample */
  { 0x0080u, 1u, ImgOpdKind::MinLod       }, /* MinLod */
  { 0x0100u, 1u, ImgOpdKind::MakeAvail    }, /* MakeTexelAvailable */
  { 0x0200u, 1u, ImgOpdKind::MakeVis      }, /* MakeTexelVisible */
  { 0x0400u, 0u, ImgOpdKind::CoherentFlag }, /* NonPrivateTexel */
  { 0x0800u, 0u, ImgOpdKind::CoherentFlag }, /* VolatileTexel */
  { 0x1000u, 0u, ImgOpdKind::FlagOnly     }, /* SignExtend */
  { 0x2000u, 0u, ImgOpdKind::FlagOnly     }, /* ZeroExtend */
  { 0x4000u, 0u, ImgOpdKind::FlagOnly     }, /* Nontemporal */
};

consteval bool verify_img_operand_table() {
  for (uint32_t i = 0u; i < 15u; i++) {
    if (kImgOperands[i].bit != (1u << i)) return false;
  }
  return true;
}
static_assert(verify_img_operand_table(), "kImgOperands bit order drift");

bool apply_img_operand(const SpvLowerer &self, LowerCtx &c, ImgOpdKind kind,
                       const uint32_t *op_words, ImgOpArgs &out) {
  auto get_v = [&](uint32_t id) -> ValueId {
    return (id < self.id_bound && c.vals[id].valid && c.vals[id].v.valid()) ? c.vals[id].v : ValueId{};
  };
  if (kind == ImgOpdKind::FlagOnly) return true;
  if (kind == ImgOpdKind::CoherentFlag) { out.dev_coherent = true; return true; }
  if (kind == ImgOpdKind::MakeAvail) {
    out.make_avail = true; out.dev_coherent = true; out.avail_scope = spv_const_u32(self, op_words[0], 1u);
    return true;
  }
  if (kind == ImgOpdKind::MakeVis) {
    out.make_vis = true; out.dev_coherent = true; out.vis_scope = spv_const_u32(self, op_words[0], 1u);
    return true;
  }
  if (kind == ImgOpdKind::Grad) {
    out.dx = get_v(op_words[0]);
    out.dy = get_v(op_words[1]);
    out.has_grad = out.dx.valid() && out.dy.valid();
    return out.has_grad;
  }
  if (kind == ImgOpdKind::ConstOffsets) {
    uint32_t oid = op_words[0];
    if (oid >= self.id_bound || !self.consts[oid].valid || self.consts[oid].elems.size() != 4u) return false;
    for (uint32_t i = 0u; i < 4u; i++) {
      ValueId ev = get_v(self.consts[oid].elems[i]);
      if (!ev.valid() || c.mod.value_type(ev) != c.mod.ty_i2()) return false;
      out.offs4[i] = ev;
    }
    out.has_const_offs4 = true;
    return true;
  }
  ValueId v = get_v(op_words[0]);
  if (!v.valid()) return false;
  if (kind == ImgOpdKind::Bias)   { out.lod_or_bias = v; out.has_bias = true; return true; }
  if (kind == ImgOpdKind::MinLod) { out.min_lod = v; return true; }
  if (kind == ImgOpdKind::Sample) { out.sample_idx = v; return true; }
  if (kind == ImgOpdKind::Lod)    { out.lod_or_bias = v; out.lod_i32 = v; out.has_lod = true; return true; }
  if (kind == ImgOpdKind::Offset) {
    out.off_v = v;
    out.has_off = true;
    if (c.mod.value_type(v) == c.mod.ty_i2()) out.off_i2 = v;
    else if (c.mod.value_type(v) == c.mod.ty_i3()) out.off_i3 = v;
    else if (c.mod.value_type(v) == c.mod.ty_i32()) {
      out.off_i2 = c.b_ptr->insert_elt(c.b_ptr->insert_elt(c.mod.c_undef(c.mod.ty_i2()), v, 0u), c.mod.c_i32(0), 1u);
    }
    return true;
  }
  return false;
}

bool decode_img_operands(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len, uint32_t op_idx,
                         uint32_t allowed_mask, bool need_exp_lod, const char *err_tag, ImgOpArgs &out) {
  Module &mod = c.mod;
  out.lod_or_bias = mod.c_float(0.0f);
  out.lod_i32 = mod.c_i32(0);
  out.min_lod = mod.c_float(0.0f);
  out.off_i2 = mod.c_zero(mod.ty_i2());
  out.off_i3 = mod.c_zero(mod.ty_i3());
  out.sample_idx = mod.c_i32(0);
  if (len <= op_idx || self.words[pos + op_idx] == 0u) return !need_exp_lod;
  uint32_t mask = self.words[pos + op_idx];
  if ((mask & ~allowed_mask) != 0u || (need_exp_lod && (mask & (0x02u | 0x04u)) == 0u)) {
    self.fail_reason = err_tag; self.fail_code = mask; self.fail_line = __LINE__;
    return false;
  }
  uint32_t k = op_idx + 1u;
  for (const ImgOperandSpec &sp : kImgOperands) {
    if ((mask & sp.bit) == 0u) continue;
    if (k + sp.nwords > len) return false;
    if (!apply_img_operand(self, c, sp.kind, &self.words[pos + k], out)) {
      self.fail_reason = err_tag; self.fail_code = mask; self.fail_line = __LINE__;
      return false;
    }
    k += sp.nwords;
  }
  return true;
}

void split_array_fcoord(Module &mod, Builder &b, uint32_t dim, bool arrayed, ValueId uv,
                        ValueId &out_coord, ValueId &out_slice) {
  out_coord = uv;
  out_slice = mod.c_i32(0);
  auto slice_u32 = [&](ValueId f) {
    ValueId r = b.air_unary("air.rint.f32", f, false);
    return b.cast(Op::FPToUI, b.air_binary("air.fmax.f32", r, mod.c_float(0.0f), false), mod.ty_i32());
  };
  if (dim == 0u && arrayed) {
    out_coord = b.extract_elt(uv, 0u);
    out_slice = slice_u32(b.extract_elt(uv, 1u));
  } else if (dim == 1u && arrayed) {
    out_coord = b.make_f2(b.extract_elt(uv, 0u), b.extract_elt(uv, 1u));
    out_slice = slice_u32(b.extract_elt(uv, 2u));
  } else if (dim == 3u && arrayed) {
    out_coord = b.make_f3(b.extract_elt(uv, 0u), b.extract_elt(uv, 1u), b.extract_elt(uv, 2u));
    out_slice = slice_u32(b.extract_elt(uv, 3u));
  }
}

bool projective_divide_coord(const SpvLowerer &self, LowerCtx &c, uint32_t dim,
                             const MVal &coord, ValueId &out_uv, ValueId *io_dref) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t cc = (self.types[coord.spv_type].kind == STypeKind::Vec) ? self.types[coord.spv_type].count : 1u;
  uint32_t q_idx = (dim == 0u) ? 1u : (dim == 1u) ? 2u : (dim == 2u) ? 3u : 0u;
  if (q_idx == 0u || cc <= q_idx) return false;
  ValueId invq = b.binop(Op::FDiv, mod.c_float(1.0f), b.extract_elt(coord.v, q_idx));
  if (io_dref && io_dref->valid()) *io_dref = b.binop(Op::FMul, *io_dref, invq);
  if (dim == 0u) {
    out_uv = b.binop(Op::FMul, b.extract_elt(coord.v, 0u), invq);
    return true;
  }
  if (dim == 1u) {
    out_uv = b.make_f2(b.binop(Op::FMul, b.extract_elt(coord.v, 0u), invq),
                       b.binop(Op::FMul, b.extract_elt(coord.v, 1u), invq));
    return true;
  }
  out_uv = b.make_f3(b.binop(Op::FMul, b.extract_elt(coord.v, 0u), invq),
                     b.binop(Op::FMul, b.extract_elt(coord.v, 1u), invq),
                     b.binop(Op::FMul, b.extract_elt(coord.v, 2u), invq));
  return true;
}

void split_rw_icoord(Module &mod, Builder &b, uint32_t dim, bool arrayed, ValueId cv,
                     ValueId &c_main, ValueId &slice, ValueId &extra) {
  c_main = cv;
  if (dim == 0u && arrayed) {
    c_main = b.extract_elt(cv, 0u);
    slice = b.extract_elt(cv, 1u);
    return;
  }
  if ((dim == 1u && arrayed) || dim == 3u) {
    ValueId x = b.extract_elt(cv, 0u), y = b.extract_elt(cv, 1u), z = b.extract_elt(cv, 2u);
    c_main = b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), x, 0u), y, 1u);
    if (dim == 3u && arrayed) {
      slice = b.binop(Op::URem, z, mod.c_i32(6));
      extra = b.binop(Op::UDiv, z, mod.c_i32(6));
    } else {
      slice = z;
    }
  }
}

bool tex_op_sampled_image(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rid = self.words[pos + 2u], iid = self.words[pos + 3u], sid = self.words[pos + 4u];
  if (rid >= self.id_bound || iid >= self.id_bound || sid >= self.id_bound) return false;
  if (!c.vals[iid].valid || !c.vals[sid].valid) return false;
  MVal si;
  si.valid = true;
  si.is_sampled_img = true;
  si.spv_type = self.words[pos + 1u];
  si.img_val = c.vals[iid].v;
  si.smp_val = c.vals[sid].v;
  si.img_dim = c.vals[iid].img_dim;
  si.img_arrayed = c.vals[iid].img_arrayed;
  si.img_is_depth = c.vals[iid].img_is_depth;
  si.img_elem_kind = c.vals[iid].img_elem_kind;
  si.img_is_storage = c.vals[iid].img_is_storage;
  si.img_is_ms = c.vals[iid].img_is_ms;
  c.vals[rid] = si;
  return true;
}

bool tex_op_image(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], siid = self.words[pos + 3u];
  if (rid >= self.id_bound || siid >= self.id_bound || !c.vals[siid].valid || !c.vals[siid].is_sampled_img) return false;
  MVal im;
  im.valid = true;
  im.spv_type = rtid;
  im.v = c.vals[siid].img_val;
  im.img_dim = c.vals[siid].img_dim;
  im.img_arrayed = c.vals[siid].img_arrayed;
  im.img_elem_kind = c.vals[siid].img_elem_kind;
  im.img_is_depth = c.vals[siid].img_is_depth;
  im.img_is_storage = c.vals[siid].img_is_storage;
  im.img_is_ms = c.vals[siid].img_is_ms;
  c.vals[rid] = im;
  return true;
}

constexpr uint32_t kAllTexSampleMask = 0x01u | 0x02u | 0x04u | 0x08u | 0x10u | 0x80u | 0x0400u | 0x0800u | 0x1000u | 0x2000u | 0x4000u;

bool tex_op_sample_dref(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 6u) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t siid = self.words[pos + 3u], cid = self.words[pos + 4u], did = self.words[pos + 5u];
  if (rid >= self.id_bound || siid >= self.id_bound || cid >= self.id_bound || did >= self.id_bound) return false;
  const MVal &si = c.vals[siid], &coord = c.vals[cid], &dref = c.vals[did];
  if (!si.valid || !si.is_sampled_img || (si.img_dim != 0u && si.img_dim != 1u && si.img_dim != 3u) ||
      !coord.valid || !coord.v.valid() || !dref.valid || !dref.v.valid()) {
    self.fail_reason = "img_dref_not_depth";
    self.fail_code = (si.img_dim << 4) | (si.img_is_depth ? 1u : 0u);
    self.fail_line = __LINE__;
    return false;
  }
  const bool is_exp = (op == OpImageSampleDrefExplicitLod || op == OpImageSampleProjDrefExplicitLod);
  const bool is_proj = (op == OpImageSampleProjDrefImplicitLod || op == OpImageSampleProjDrefExplicitLod);
  ImgOpArgs iops;
  if (!decode_img_operands(self, c, pos, len, 6u, kAllTexSampleMask, is_exp, "img_operand", iops)) return false;
  ValueId uv = coord.v, dref_v = dref.v;
  if (is_proj && !projective_divide_coord(self, c, si.img_dim, coord, uv, &dref_v)) return false;
  uint32_t eff_dim = (si.img_dim == 0u) ? 1u : si.img_dim;
  ValueId dtex = ensure_depth_tex_ptr(mod, b, eff_dim, si.img_arrayed, si.img_val);
  if (!dtex.valid()) {
    self.fail_reason = "img_dref_not_depth"; self.fail_code = (si.img_dim << 4) | (si.img_arrayed ? 2u : 0u);
    self.fail_line = __LINE__; return false;
  }
  ValueId c_coord, slice;
  split_array_fcoord(mod, b, si.img_dim, si.img_arrayed, uv, c_coord, slice);
  ValueId dx = iops.dx, dy = iops.dy;
  const Type &ct = mod.types[mod.value_type(c_coord).id];
  if (si.img_dim == 0u) {
    if (ct.kind == TypeKind::Vector) c_coord = b.extract_elt(c_coord, 0u);
    c_coord = b.make_f2(c_coord, mod.c_float(0.5f));
    if (iops.has_grad) {
      dx = b.make_f2(dx, mod.c_float(0.0f));
      dy = b.make_f2(dy, mod.c_float(0.0f));
    }
  } else if (!si.img_arrayed && si.img_dim == 1u && ct.kind == TypeKind::Vector && ct.bits_or_count > 2u) {
    c_coord = b.make_f2(b.extract_elt(c_coord, 0u), b.extract_elt(c_coord, 1u));
  } else if (!si.img_arrayed && si.img_dim == 3u && ct.kind == TypeKind::Vector && ct.bits_or_count > 3u) {
    c_coord = b.make_f3(b.extract_elt(c_coord, 0u), b.extract_elt(c_coord, 1u), b.extract_elt(c_coord, 2u));
  }
  ValueId res = guard_null_tex_val(c, dtex, [&]() {
    return b.sample_depth_generic(eff_dim, si.img_arrayed, true, iops.has_grad, dtex, si.smp_val,
                                  c_coord, slice, dref_v, dx, dy, iops.off_i2,
                                  is_exp, iops.lod_or_bias, iops.min_lod);
  });
  if (!res.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, res);
  return true;
}

ValueId emit_w_steep_pred(LowerCtx &c) {
  if (c.fragcoord_param == UINT32_MAX) return {};
  if (c.wsteep_cache_bb == c.cur_bb && c.wsteep_cache_val.valid()) return c.wsteep_cache_val;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId w = b.extract_elt(b.param(c.fragcoord_param), 3u);
  ValueId dwx = b.air_unary("air.fabs.f32", b.air_unary("air.dfdx.f32", w, true), true);
  ValueId dwy = b.air_unary("air.fabs.f32", b.air_unary("air.dfdy.f32", w, true), true);
  ValueId dw  = b.air_binary("air.fmax.f32", dwx, dwy, true);
  ValueId res = b.fcmp(FCmpPred::OGt, dw, b.binop(Op::FMul, w, mod.c_float(0.01f)));
  c.wsteep_cache_bb = c.cur_bb;
  c.wsteep_cache_val = res;
  return res;
}

ValueId emit_grad_diverged_pred(LowerCtx &c, uint32_t nc,
                                ValueId dx, ValueId dy, ValueId dx_alt, ValueId dy_alt) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId ddx = b.binop(Op::FSub, dx, dx_alt);
  ValueId ddy = b.binop(Op::FSub, dy, dy_alt);
  ValueId max_m{}, max_d{};
  for (uint32_t k = 0u; k < nc; k++) {
    ValueId adx = b.air_unary("air.fabs.f32", b.extract_elt(dx, k), true);
    ValueId ady = b.air_unary("air.fabs.f32", b.extract_elt(dy, k), true);
    ValueId mk  = b.air_binary("air.fmax.f32", adx, ady, true);
    ValueId addx = b.air_unary("air.fabs.f32", b.extract_elt(ddx, k), true);
    ValueId addy = b.air_unary("air.fabs.f32", b.extract_elt(ddy, k), true);
    ValueId dk   = b.air_binary("air.fmax.f32", addx, addy, true);
    max_m = (k == 0u) ? mk : b.air_binary("air.fmax.f32", max_m, mk, true);
    max_d = (k == 0u) ? dk : b.air_binary("air.fmax.f32", max_d, dk, true);
  }
  ValueId ref = b.binop(Op::FAdd, b.binop(Op::FMul, max_m, mod.c_float(0.03f)), mod.c_float(1e-7f));
  ValueId gdiv = b.fcmp(FCmpPred::OGt, max_d, ref);
  ValueId wsteep = emit_w_steep_pred(c);
  return b.simd_any(wsteep.valid() ? b.binop(Op::Or, gdiv, wsteep) : gdiv);
}

ValueId eval_interp_axis_grad(LowerCtx &c, const LowerCtx::InterpOrigin &orig, uint32_t nc,
                              ValueId off_hi, ValueId off_lo) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId ip = b.param(orig.param_idx);
  ValueId vh = b.interp_frag_in(ip, orig.val_ty, 3u, orig.nopersp, off_hi);
  ValueId vl = b.interp_frag_in(ip, orig.val_ty, 3u, orig.nopersp, off_lo);
  const Type &vt = mod.types[orig.val_ty.id];
  if (vt.kind == TypeKind::Vector && vt.bits_or_count > nc) {
    if (nc == 2u) {
      vh = b.make_f2(b.extract_elt(vh, 0u), b.extract_elt(vh, 1u));
      vl = b.make_f2(b.extract_elt(vl, 0u), b.extract_elt(vl, 1u));
    } else if (nc == 3u) {
      vh = b.make_f3(b.extract_elt(vh, 0u), b.extract_elt(vh, 1u), b.extract_elt(vh, 2u));
      vl = b.make_f3(b.extract_elt(vl, 0u), b.extract_elt(vl, 1u), b.extract_elt(vl, 2u));
    }
  }
  ValueId c2 = mod.c_float(2.0f);
  ValueId two = (nc == 3u) ? b.make_f3(c2, c2, c2) : b.make_f2(c2, c2);
  return b.binop(Op::FMul, b.binop(Op::FSub, vh, vl), two);
}

void repair_merged_quad_grad(LowerCtx &c, const LowerCtx::InterpOrigin *orig, uint32_t nc,
                             ValueId dx, ValueId dy, ValueId dx_alt, ValueId dy_alt,
                             ValueId &out_dx, ValueId &out_dy) {
  out_dx = dx;
  out_dy = dy;
  if (c.fs_hw_prim_param == UINT32_MAX) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId pid = b.param(c.fs_hw_prim_param);
  ValueId px  = b.quad_shuffle_xor("u.i32", pid, mod.c_i16(1));
  ValueId py  = b.quad_shuffle_xor("u.i32", pid, mod.c_i16(2));
  ValueId pd  = b.quad_shuffle_xor("u.i32", pid, mod.c_i16(3));
  ValueId neq_x = b.icmp(ICmpPred::Ne, pid, px);
  ValueId neq_y = b.icmp(ICmpPred::Ne, pid, py);
  ValueId eq_x  = b.icmp(ICmpPred::Eq, pid, px);
  ValueId eq_y  = b.icmp(ICmpPred::Eq, pid, py);
  ValueId eq_d  = b.icmp(ICmpPred::Eq, pid, pd);
  ValueId row_ok = b.binop(Op::And, eq_y, eq_d);
  ValueId col_ok = b.binop(Op::And, eq_x, eq_d);
  out_dx = b.select(b.binop(Op::And, neq_x, row_ok), dx_alt, dx);
  out_dy = b.select(b.binop(Op::And, neq_y, col_ok), dy_alt, dy);
  if (orig && orig->param_idx != UINT32_MAX) {
    ValueId x_bad = b.binop(Op::And, neq_x, b.binop(Op::Xor, row_ok, mod.c_i1(true)));
    ValueId y_bad = b.binop(Op::And, neq_y, b.binop(Op::Xor, col_ok, mod.c_i1(true)));
    ValueId p50 = mod.c_float(0.5f), p75 = mod.c_float(0.75f), p25 = mod.c_float(0.25f);
    ValueId pdx = eval_interp_axis_grad(c, *orig, nc, b.make_f2(p75, p50), b.make_f2(p25, p50));
    ValueId pdy = eval_interp_axis_grad(c, *orig, nc, b.make_f2(p50, p75), b.make_f2(p50, p25));
    out_dx = b.select(x_bad, pdx, out_dx);
    out_dy = b.select(y_bad, pdy, out_dy);
  }
}

ValueId emit_sample_implicit_guarded(LowerCtx &c, const MVal &si, uint32_t eff_dim,
                                     ValueId c_coord, ValueId slice, ValueId off_v,
                                     const LowerCtx::InterpOrigin *orig,
                                     const ImgOpArgs &iops) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const uint32_t nc = (eff_dim == 1u) ? 2u : 3u;
  const char *vsuf = (nc == 3u) ? "v3f32" : "v2f32";
  ValueId dx, dy, dx_alt, dy_alt, diverged;
  if (c.grad_cache_bb == c.cur_bb && c.grad_cache_coord == c_coord && c.grad_cache_div.valid()) {
    dx = c.grad_cache_dx; dy = c.grad_cache_dy;
    dx_alt = c.grad_cache_dx_alt; dy_alt = c.grad_cache_dy_alt;
    diverged = c.grad_cache_div;
  } else {
    dx = b.air_unary(bs_mem::Str("air.dfdx.") + vsuf, c_coord, true);
    dy = b.air_unary(bs_mem::Str("air.dfdy.") + vsuf, c_coord, true);
    dx_alt = b.quad_shuffle_xor(vsuf, dx, mod.c_i16(2));
    dy_alt = b.quad_shuffle_xor(vsuf, dy, mod.c_i16(1));
    diverged = emit_grad_diverged_pred(c, nc, dx, dy, dx_alt, dy_alt);
  }
  BlockId entry_bb = c.cur_bb;
  BlockId fast_bb  = b.new_block();
  BlockId grad_bb  = b.new_block();
  BlockId merge_bb = b.new_block();
  b.cond_br(diverged, grad_bb, fast_bb);
  c.add_edge(entry_bb, grad_bb);
  c.add_edge(entry_bb, fast_bb);

  b.set_block(fast_bb);
  ValueId v_fast = b.sample_tex_generic(eff_dim, si.img_arrayed, si.img_elem_kind, si.img_val, si.smp_val,
                                        c_coord, slice, iops.has_off, off_v, false, iops.lod_or_bias, iops.min_lod);
  b.br(merge_bb);
  c.add_edge(fast_bb, merge_bb);

  b.set_block(grad_bb);
  ValueId rdx, rdy;
  repair_merged_quad_grad(c, orig, nc, dx, dy, dx_alt, dy_alt, rdx, rdy);
  TypeId cty = mod.value_type(c_coord);
  ValueId gdx = b.binop(Op::FSub, mod.c_zero(cty), rdx);
  ValueId gdy = b.binop(Op::FSub, mod.c_zero(cty), rdy);
  if (iops.has_bias) {
    ValueId sc = b.air_unary("air.exp2.f32", iops.lod_or_bias, true);
    ValueId scv = (nc == 3u) ? b.make_f3(sc, sc, sc) : b.make_f2(sc, sc);
    gdx = b.binop(Op::FMul, gdx, scv);
    gdy = b.binop(Op::FMul, gdy, scv);
  }
  ValueId g_off = (eff_dim == 2u) ? iops.off_i3 : iops.off_i2;
  ValueId v_grad = b.sample_grad(eff_dim, si.img_arrayed, si.img_val, si.smp_val,
                                 c_coord, slice, gdx, gdy, iops.min_lod, g_off, si.img_elem_kind);
  b.br(merge_bb);
  c.add_edge(grad_bb, merge_bb);

  b.set_block(merge_bb);
  c.cur_bb = merge_bb;
  c.grad_cache_bb = merge_bb; c.grad_cache_coord = c_coord;
  c.grad_cache_dx = dx; c.grad_cache_dy = dy;
  c.grad_cache_dx_alt = dx_alt; c.grad_cache_dy_alt = dy_alt;
  c.grad_cache_div = diverged;
  return b.phi(mod.value_type(v_fast), {{v_fast, fast_bb}, {v_grad, grad_bb}});
}

ValueId emit_sample_regular(const SpvLowerer &self, LowerCtx &c, const MVal &si, uint32_t rtid,
                            ValueId uv, bool is_exp, const ImgOpArgs &iops) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const LowerCtx::InterpOrigin *orig = nullptr;
  auto oit = c.val_interp_origin.find(uv.id);
  if (oit != c.val_interp_origin.end()) orig = &oit->second;
  ValueId c_coord, slice;
  split_array_fcoord(mod, b, si.img_dim, si.img_arrayed, uv, c_coord, slice);
  uint32_t eff_dim = (si.img_dim == 0u) ? 1u : si.img_dim;
  ValueId dx = iops.dx, dy = iops.dy;
  ValueId off_v = (si.img_dim == 0u) ? iops.off_i2 : iops.off_v;
  if (!si.img_arrayed && mod.types[mod.value_type(c_coord).id].kind == TypeKind::Vector) {
    uint32_t vc = mod.types[mod.value_type(c_coord).id].bits_or_count;
    if (si.img_dim == 0u) c_coord = b.extract_elt(c_coord, 0u);
    else if (si.img_dim == 1u && vc > 2u) c_coord = b.make_f2(b.extract_elt(c_coord, 0u), b.extract_elt(c_coord, 1u));
    else if ((si.img_dim == 2u || si.img_dim == 3u) && vc > 3u) {
      c_coord = b.make_f3(b.extract_elt(c_coord, 0u), b.extract_elt(c_coord, 1u), b.extract_elt(c_coord, 2u));
    }
  }
  if (si.img_dim == 0u) {
    c_coord = b.make_f2(c_coord, mod.c_float(0.5f));
    if (iops.has_grad) {
      dx = b.make_f2(dx, mod.c_float(0.0f));
      dy = b.make_f2(dy, mod.c_float(0.0f));
    }
  }
  if (si.img_is_depth && (eff_dim == 1u || eff_dim == 3u)) {
    ValueId d = b.sample_depth_generic(eff_dim, si.img_arrayed, false, iops.has_grad, si.img_val, si.smp_val,
                                       c_coord, slice, ValueId{}, dx, dy, iops.off_i2,
                                       is_exp, iops.lod_or_bias, iops.min_lod);
    if (!d.valid()) return {};
    return (self.types[rtid].kind == STypeKind::Vec) ? b.make_f4(d, d, d, mod.c_float(1.0f)) : d;
  }
  if (iops.has_grad) {
    ValueId g_off = (eff_dim == 2u) ? iops.off_i3 : iops.off_i2;
    return b.sample_grad(eff_dim, si.img_arrayed, si.img_val, si.smp_val,
                         c_coord, slice, dx, dy, iops.min_lod, g_off, si.img_elem_kind);
  }
  if (!is_exp && c.opts.stage == BS_SMELTER_STAGE_FS && c.cur_bb.valid() &&
      (si.img_dim == 1u || si.img_dim == 2u || si.img_dim == 3u) &&
      mod.value_type(c_coord) == ((eff_dim == 1u) ? mod.ty_f2() : mod.ty_f3())) {
    return emit_sample_implicit_guarded(c, si, eff_dim, c_coord, slice, off_v, orig, iops);
  }
  return b.sample_tex_generic(eff_dim, si.img_arrayed, si.img_elem_kind, si.img_val, si.smp_val,
                              c_coord, slice, iops.has_off, off_v, is_exp, iops.lod_or_bias, iops.min_lod);
}

bool tex_op_sample(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t siid = self.words[pos + 3u], cid = self.words[pos + 4u];
  if (rid >= self.id_bound || siid >= self.id_bound || cid >= self.id_bound) return false;
  const MVal &si = c.vals[siid], &coord = c.vals[cid];
  if (!si.valid || !si.is_sampled_img || !coord.valid || !coord.v.valid()) return false;
  ValueId uv = coord.v;
  const bool is_proj = (op == OpImageSampleProjImplicitLod || op == OpImageSampleProjExplicitLod);
  const bool is_exp  = (op == OpImageSampleExplicitLod || op == OpImageSampleProjExplicitLod);
  if (is_proj && !projective_divide_coord(self, c, si.img_dim, coord, uv, nullptr)) return false;
  ImgOpArgs iops;
  if (!decode_img_operands(self, c, pos, len, 5u, kAllTexSampleMask, is_exp, "img_operand", iops)) return false;
  if (iops.has_off && si.img_dim != 0u && si.img_dim != 1u && si.img_dim != 2u) {
    self.fail_reason = "img_operand"; self.fail_code = 0x08u; self.fail_line = __LINE__;
    return false;
  }
  ValueId sampled = guard_null_tex_val(c, si.img_val, [&]() {
    return emit_sample_regular(self, c, si, rtid, uv, is_exp, iops);
  });
  if (!sampled.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, trim_tex_result(c.mod, *c.b_ptr, self.types, rtid, si.img_elem_kind, sampled));
  return true;
}

bool tex_op_query_lod(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t siid = self.words[pos + 3u], cid = self.words[pos + 4u];
  if (rid >= self.id_bound || siid >= self.id_bound || cid >= self.id_bound) return false;
  const MVal &si = c.vals[siid], &coord = c.vals[cid];
  if (!si.valid || !si.is_sampled_img || !coord.valid || !coord.v.valid()) return false;
  ValueId c_coord = coord.v;
  Builder &b = *c.b_ptr;
  const Type &ct = c.mod.types[c.mod.value_type(c_coord).id];
  uint32_t eff_dim = (si.img_dim == 0u) ? 1u : si.img_dim;
  if (si.img_dim == 0u) {
    if (ct.kind == TypeKind::Vector) c_coord = b.extract_elt(c_coord, 0u);
    c_coord = b.make_f2(c_coord, c.mod.c_float(0.5f));
  } else if (si.img_dim == 1u && ct.kind == TypeKind::Vector && ct.bits_or_count > 2u) {
    c_coord = b.make_f2(b.extract_elt(c_coord, 0u), b.extract_elt(c_coord, 1u));
  } else if ((si.img_dim == 2u || si.img_dim == 3u) && ct.kind == TypeKind::Vector && ct.bits_or_count > 3u) {
    c_coord = b.make_f3(b.extract_elt(c_coord, 0u), b.extract_elt(c_coord, 1u), b.extract_elt(c_coord, 2u));
  }
  ValueId r = guard_null_tex_val(c, si.img_val, [&]() {
    return b.query_lod_tex(eff_dim, si.img_arrayed, si.img_is_depth, si.img_val, si.smp_val, c_coord);
  });
  if (!r.valid()) return false;
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

bool tex_op_gather(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 6u) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t siid = self.words[pos + 3u], cid = self.words[pos + 4u], fid = self.words[pos + 5u];
  if (rid >= self.id_bound || siid >= self.id_bound || cid >= self.id_bound || fid >= self.id_bound) return false;
  const MVal &si = c.vals[siid], &coord = c.vals[cid], &fifth = c.vals[fid];
  if (!si.valid || !si.is_sampled_img || !coord.valid || !coord.v.valid() || !fifth.valid || !fifth.v.valid()) return false;
  bool is_dref = (op == OpImageDrefGather);
  ValueId tex_val = is_dref ? ensure_depth_tex_ptr(mod, b, si.img_dim, si.img_arrayed, si.img_val) : si.img_val;
  if (!tex_val.valid()) { self.fail_reason = "gather_not_depth"; self.fail_code = si.img_dim; self.fail_line = __LINE__; return false; }
  ValueId c_coord, slice;
  split_array_fcoord(mod, b, si.img_dim, si.img_arrayed, coord.v, c_coord, slice);
  ImgOpArgs iops;
  constexpr uint32_t kGatherMask = 0x08u | 0x10u | 0x20u | 0x0400u | 0x0800u | 0x1000u | 0x2000u | 0x4000u;
  if (!decode_img_operands(self, c, pos, len, 6u, kGatherMask, false, "gather_operand", iops)) return false;
  if (iops.has_off && mod.value_type(iops.off_v) != mod.ty_i2()) {
    self.fail_reason = "gather_operand"; self.fail_code = 0x08u; self.fail_line = __LINE__;
    return false;
  }
  ValueId res = guard_null_tex_val(c, tex_val, [&]() -> ValueId {
    if (iops.has_const_offs4) {
      TypeId vty = (si.img_elem_kind != 0u && !is_dref) ? mod.ty_i4() : mod.ty_f4();
      ValueId acc = mod.c_undef(vty);
      for (uint32_t k = 0u; k < 4u; k++) {
        ValueId gk = b.gather_tex(si.img_dim, si.img_arrayed, is_dref, si.img_elem_kind,
                                  tex_val, si.smp_val, c_coord, slice, fifth.v, iops.offs4[k]);
        if (!gk.valid()) { self.fail_reason = "gather_dim"; self.fail_code = (si.img_dim << 4) | (si.img_arrayed ? 1u : 0u); self.fail_line = __LINE__; return {}; }
        acc = b.insert_elt(acc, b.extract_elt(gk, 3u), k);
      }
      return acc;
    }
    return b.gather_tex(si.img_dim, si.img_arrayed, is_dref, si.img_elem_kind,
                        tex_val, si.smp_val, c_coord, slice, fifth.v, iops.off_i2);
  });
  if (!res.valid()) { self.fail_reason = "gather_dim"; self.fail_code = (si.img_dim << 4) | (si.img_arrayed ? 1u : 0u); self.fail_line = __LINE__; return false; }
  c.vals[rid] = MVal::scalar(rtid, res);
  return true;
}

ValueId apply_texbuf_shift(Module &mod, Builder &b, ValueId tex_val, ValueId coord, ValueId shift) {
  if (!shift.valid()) return coord;
  ValueId ci    = b.coerce_to_i32(coord);
  ValueId raw_w = b.tex_query_i32("air.get_width_texture_buffer_1d", tex_val, ValueId{});
  ValueId eff_w = b.select(b.icmp(ICmpPred::UGt, raw_w, shift),
                           b.binop(Op::Sub, raw_w, shift), mod.c_i32(0));
  ValueId in_b  = b.icmp(ICmpPred::ULt, ci, eff_w);
  return b.select(in_b, b.binop(Op::Add, ci, shift), mod.c_i32(-1));
}

bool is_const_zero_i32(const Module &mod, ValueId v) {
  if (!v.valid() || v.id >= mod.values.size()) return false;
  const ValueDef &val = mod.values[v.id];
  if (val.kind != ValueKind::Constant) return false;
  const Constant &kc = mod.constants[val.index];
  return kc.kind == ConstKind::Zero || (kc.kind == ConstKind::Int && kc.int_val == 0);
}

void guard_oob_lod_rw(Module &mod, Builder &b, const MVal &img, uint32_t eff_dim,
                      bool has_lod, ValueId &io_coord, ValueId &io_lod) {
  if (!has_lod || eff_dim == 5u || img.img_is_ms) return;
  ValueId lod32 = b.coerce_to_i32(io_lod);
  if (is_const_zero_i32(mod, lod32)) { io_lod = lod32; return; }
  const char *suf = air_tex_query_suffix(img.img_dim, img.img_arrayed, img.img_is_ms, img.img_is_depth);
  if (!suf) return;
  ValueId num_mips = b.tex_query_i32(bs_mem::Str("air.get_num_mip_levels_") + suf, img.v, ValueId{});
  ValueId lod_oob  = b.icmp(ICmpPred::UGe, lod32, num_mips);
  const Type &ct   = mod.types[mod.value_type(io_coord).id];
  uint32_t vc      = (ct.kind == TypeKind::Vector) ? ct.bits_or_count : 1u;
  io_coord = b.select(lod_oob, splat_const_i(mod, b, 32u, vc, -1ll), io_coord);
  io_lod   = b.select(lod_oob, mod.c_i32(0), lod32);
}

bool tex_op_read(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 5u) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t iid = self.words[pos + 3u], cid = self.words[pos + 4u];
  if (rid >= self.id_bound || iid >= self.id_bound || cid >= self.id_bound) return false;
  const MVal &img = c.vals[iid], &coord = c.vals[cid];
  if (!img.valid || !img.v.valid() || !coord.valid || !coord.v.valid()) return false;
  ImgOpArgs iops;
  constexpr uint32_t kReadMask = 0x02u | 0x08u | 0x10u | 0x40u | 0x200u | 0x400u | 0x800u | 0x1000u | 0x2000u | 0x4000u;
  if (!decode_img_operands(self, c, pos, len, 5u, kReadMask, false, "img_read_op", iops)) return false;
  ValueId cv = coord.v;
  uint32_t rdim = img.img_dim;
  ValueId c_main = cv, slice = iops.sample_idx, extra = iops.sample_idx;
  if (rdim == 6u) {
    ValueId fc = (c.fragcoord_param != UINT32_MAX) ? b.param(c.fragcoord_param) : mod.c_zero(mod.ty_f4());
    ValueId fxy = b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()),
                                            b.cast(Op::FPToSI, b.extract_elt(fc, 0u), mod.ty_i32()), 0u),
                               b.cast(Op::FPToSI, b.extract_elt(fc, 1u), mod.ty_i32()), 1u);
    c_main = b.binop(Op::Add, fxy, cv);
    rdim = 1u;
    if (img.img_arrayed && c.view_idx_param != UINT32_MAX) {
      slice = emit_buf_load(mod, b, b.param(c.view_idx_param), 2u, mod.c_i32(0), mod.ty_i32(), 4u);
    }
  } else {
    split_rw_icoord(mod, b, rdim, img.img_arrayed, cv, c_main, slice, extra);
  }
  if (iops.has_off) {
    if (mod.value_type(iops.off_v) != mod.value_type(c_main)) return false;
    c_main = b.binop(Op::Add, c_main, iops.off_v);
  }
  if (rdim == 0u) {
    c_main = b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), c_main, 0u), mod.c_i32(0), 1u);
    rdim = 1u;
  }
  if (iops.make_vis) b.atomic_fence(5u, 5u, spv_mem_scope_to_air(iops.vis_scope, c.opts.stage));
  uint32_t tex_acc = img.img_is_storage ? 3u : 1u;
  bool coh = img.img_is_storage && !img.img_is_ms && (iops.dev_coherent || img.img_is_coherent);
  ValueId res = guard_null_tex_val(c, img.v, [&]() {
    ValueId rc = (rdim == 5u) ? apply_texbuf_shift(mod, b, img.v, c_main, img.texbuf_shift) : c_main;
    ValueId rl = iops.lod_i32;
    guard_oob_lod_rw(mod, b, img, rdim, iops.has_lod, rc, rl);
    return b.read_tex_generic(rdim, img.img_arrayed, img.img_is_ms,
                              img.img_elem_kind, tex_acc, img.v, rc, slice, extra, rl, coh);
  });
  if (!res.valid()) {
    self.fail_reason = "img_read_dim"; self.fail_code = (img.img_dim << 4) | (img.img_arrayed ? 1u : 0u);
    self.fail_line = __LINE__; return false;
  }
  c.vals[rid] = MVal::scalar(rtid, trim_tex_result(mod, b, self.types, rtid, img.img_elem_kind, res));
  return true;
}

bool tex_op_write(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t, uint32_t len) {
  if (len < 4u) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t iid = self.words[pos + 1u], cid = self.words[pos + 2u], tid_v = self.words[pos + 3u];
  if (iid >= self.id_bound || cid >= self.id_bound || tid_v >= self.id_bound) return false;
  const MVal &img = c.vals[iid], &coord = c.vals[cid], &texel = c.vals[tid_v];
  if (!img.valid || !img.v.valid() || !coord.valid || !coord.v.valid() || !texel.valid || !texel.v.valid()) return false;
  ImgOpArgs iops;
  constexpr uint32_t kWriteMask = 0x02u | 0x100u | 0x400u | 0x800u | 0x1000u | 0x2000u | 0x4000u;
  if (!decode_img_operands(self, c, pos, len, 4u, kWriteMask, false, "img_write_op", iops)) return false;
  ValueId col = pad_to_vec4(mod, b, texel.v, img.img_elem_kind != 0u);
  if (!col.valid()) { self.fail_reason = "img_wr_ty"; self.fail_code = img.img_elem_kind; self.fail_line = __LINE__; return false; }
  ValueId c_main = coord.v, slice = mod.c_i32(0), extra = mod.c_i32(0);
  split_rw_icoord(mod, b, img.img_dim, img.img_arrayed, coord.v, c_main, slice, extra);
  uint32_t wdim = img.img_dim;
  if (wdim == 0u) {
    c_main = b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), c_main, 0u), mod.c_i32(0), 1u);
    wdim = 1u;
  }
  bool coh = iops.dev_coherent || img.img_is_coherent;
  guard_null_tex_void(c, img.v, [&]() {
    ValueId wc = (wdim == 5u) ? apply_texbuf_shift(mod, b, img.v, c_main, img.texbuf_shift) : c_main;
    ValueId wl = iops.lod_i32;
    guard_oob_lod_rw(mod, b, img, wdim, iops.has_lod, wc, wl);
    b.write_tex_generic(wdim, img.img_arrayed, img.img_elem_kind, 3u,
                        img.v, wc, slice, extra, col, wl, coh);
    if (coh || iops.make_avail || c.has_img_sync || (c.has_img_read && !img.img_is_non_readable)) {
      b.fence_tex_generic(wdim, img.img_arrayed, img.v);
    }
  });
  if (iops.make_avail) b.atomic_fence(5u, 5u, spv_mem_scope_to_air(iops.avail_scope, c.opts.stage));
  return true;
}

bool tex_op_query_size(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  bool has_lod = (op == OpImageQuerySizeLod);
  if (len < (has_lod ? 5u : 4u)) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], iid = self.words[pos + 3u];
  if (rid >= self.id_bound || iid >= self.id_bound || !c.vals[iid].valid || !c.vals[iid].v.valid()) return false;
  const MVal &img = c.vals[iid];
  const char *suf = air_tex_query_suffix(img.img_dim, img.img_arrayed, img.img_is_ms, img.img_is_depth);
  if (!suf) { self.fail_reason = "img_qsize_dim"; self.fail_code = img.img_dim; self.fail_line = __LINE__; return false; }
  ValueId lod_arg{};
  if (img.img_dim != 5u && !img.img_is_ms) {
    if (has_lod) {
      uint32_t lid = self.words[pos + 4u];
      if (lid >= self.id_bound || !c.vals[lid].valid || !c.vals[lid].v.valid()) return false;
      lod_arg = c.vals[lid].v;
    } else {
      lod_arg = mod.c_i32(0);
    }
  }
  const SType &rt = self.types[rtid];
  if (rt.kind != STypeKind::Int && (rt.kind != STypeKind::Vec || (rt.count != 2u && rt.count != 3u))) return false;
  ValueId out_sz = guard_null_tex_val(c, img.v, [&]() -> ValueId {
    ValueId w = b.tex_query_i32(bs_mem::Str("air.get_width_") + suf, img.v, lod_arg);
    if (img.img_dim == 5u && img.texbuf_shift.valid()) {
      w = b.select(b.icmp(ICmpPred::UGt, w, img.texbuf_shift),
                   b.binop(Op::Sub, w, img.texbuf_shift), mod.c_i32(0));
    }
    if (rt.kind == STypeKind::Int) return w;
    if (img.img_dim == 0u && img.img_arrayed && rt.count == 2u) {
      ValueId arr = b.tex_query_i32(bs_mem::Str("air.get_array_size_") + suf, img.v, ValueId{});
      return b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), w, 0u), arr, 1u);
    }
    ValueId h = b.tex_query_i32(bs_mem::Str("air.get_height_") + suf, img.v, lod_arg);
    if (rt.count == 2u) return b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), w, 0u), h, 1u);
    ValueId z = (img.img_dim == 2u)
                    ? b.tex_query_i32(bs_mem::Str("air.get_depth_") + suf, img.v, lod_arg)
                    : b.tex_query_i32(bs_mem::Str("air.get_array_size_") + suf, img.v, ValueId{});
    return b.insert_elt(b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i3()), w, 0u), h, 1u), z, 2u);
  });
  c.vals[rid] = MVal::scalar(rtid, out_sz);
  return true;
}

bool tex_op_query_meta(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], iid = self.words[pos + 3u];
  if (rid >= self.id_bound || iid >= self.id_bound || !c.vals[iid].valid || !c.vals[iid].v.valid()) return false;
  const MVal &img = c.vals[iid];
  const char *suf = air_tex_query_suffix(img.img_dim, img.img_arrayed, img.img_is_ms, img.img_is_depth);
  if (!suf) { self.fail_reason = "img_qmeta_dim"; self.fail_code = img.img_dim; self.fail_line = __LINE__; return false; }
  const char *pfx = (op == OpImageQueryLevels) ? "air.get_num_mip_levels_" : "air.get_num_samples_";
  ValueId r = guard_null_tex_val(c, img.v, [&]() {
    return c.b_ptr->tex_query_i32(bs_mem::Str(pfx) + suf, img.v, ValueId{});
  });
  c.vals[rid] = MVal::scalar(rtid, r);
  return true;
}

using TexOpFn = bool (*)(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len);
struct TexOpEntry {
  uint16_t op;
  TexOpFn  fn;
};

constexpr TexOpEntry kTexOpTable[] = {
  { OpSampledImage,                   tex_op_sampled_image },
  { OpImageSampleImplicitLod,         tex_op_sample        },
  { OpImageSampleExplicitLod,         tex_op_sample        },
  { OpImageSampleDrefImplicitLod,     tex_op_sample_dref   },
  { OpImageSampleDrefExplicitLod,     tex_op_sample_dref   },
  { OpImageSampleProjImplicitLod,     tex_op_sample        },
  { OpImageSampleProjExplicitLod,     tex_op_sample        },
  { OpImageSampleProjDrefImplicitLod, tex_op_sample_dref   },
  { OpImageSampleProjDrefExplicitLod, tex_op_sample_dref   },
  { OpImageFetch,                     tex_op_read          },
  { OpImageGather,                    tex_op_gather        },
  { OpImageDrefGather,                tex_op_gather        },
  { OpImageRead,                      tex_op_read          },
  { OpImageWrite,                     tex_op_write         },
  { OpImage,                          tex_op_image         },
  { OpImageQuerySizeLod,              tex_op_query_size    },
  { OpImageQuerySize,                 tex_op_query_size    },
  { OpImageQueryLod,                  tex_op_query_lod     },
  { OpImageQueryLevels,               tex_op_query_meta    },
  { OpImageQuerySamples,              tex_op_query_meta    },
};

struct TexAtomicEntry {
  uint16_t    op;
  const char *pfx;
  int8_t      const_delta; /* 0 = op[6], +1/-1 = inc/dec, -2 = neg op[6], 2 = const 0 (load), 3 = op[4] (store) */
};

constexpr TexAtomicEntry kTexAtomicOps[] = {
  { OpAtomicLoad,       "air.atomic_fetch_or_explicit_",  2 },
  { OpAtomicStore,      "air.atomic_exchange_explicit_",  3 },
  { OpAtomicExchange,   "air.atomic_exchange_explicit_",  0 },
  { OpAtomicIIncrement, "air.atomic_fetch_add_explicit_", 1 },
  { OpAtomicIDecrement, "air.atomic_fetch_add_explicit_", -1 },
  { OpAtomicIAdd,       "air.atomic_fetch_add_explicit_", 0 },
  { OpAtomicISub,       "air.atomic_fetch_add_explicit_", -2 },
  { OpAtomicSMin,       "air.atomic_fetch_min_explicit_", 0 },
  { OpAtomicUMin,       "air.atomic_fetch_min_explicit_", 0 },
  { OpAtomicSMax,       "air.atomic_fetch_max_explicit_", 0 },
  { OpAtomicUMax,       "air.atomic_fetch_max_explicit_", 0 },
  { OpAtomicAnd,        "air.atomic_fetch_and_explicit_", 0 },
  { OpAtomicOr,         "air.atomic_fetch_or_explicit_",  0 },
  { OpAtomicXor,        "air.atomic_fetch_xor_explicit_", 0 },
};

ValueId splat4_i32_bits(Module &mod, Builder &b, ValueId s) {
  if (mod.value_type(s) == mod.ty_float()) s = b.cast(Op::BitCast, s, mod.ty_i32());
  ValueId v = mod.c_undef(mod.ty_i4());
  for (uint32_t k = 0u; k < 4u; k++) v = b.insert_elt(v, s, k);
  return v;
}

struct TexAtomicShape {
  uint8_t     dim;
  bool        arrayed;
  const char *dsuf;
  uint8_t     coord_kind; /* 0=i32, 1=i2, 2=i3 */
  uint8_t     extra_i32s; /* 0=none, 1=slice/face, 2=face+cube_idx */
  bool        has_zoff;
};

constexpr TexAtomicShape kTexAtomicShapes[] = {
  { 1u, false, "texture_2d",         1u, 0u, true  },
  { 1u, true,  "texture_2d_array",   1u, 1u, true  },
  { 2u, false, "texture_3d",         2u, 0u, true  },
  { 3u, false, "texture_cube",       1u, 1u, false },
  { 3u, true,  "texture_cube_array", 1u, 2u, false },
  { 5u, false, "texture_buffer_1d",  0u, 0u, false },
};

const TexAtomicShape *lookup_tex_atomic_shape(uint32_t eff_dim, bool arrayed) {
  const bool arr = (eff_dim == 2u || eff_dim == 5u) ? false : arrayed;
  for (const TexAtomicShape &s : kTexAtomicShapes) {
    if (s.dim == eff_dim && s.arrayed == arr) return &s;
  }
  return nullptr;
}

ValueId emit_tex_atomic_rmw(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len,
                            const MVal &tp, const TexAtomicShape &sh, ValueId coord, ValueId slice,
                            ValueId extra, const char *esuf) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const TypeId tptr = mod.value_type(tp.img_val);
  const TypeId cty = (sh.coord_kind == 2u) ? mod.ty_i3() : (sh.coord_kind == 1u) ? mod.ty_i2() : mod.ty_i32();
  bs_mem::Vec<TypeId> pts = {tptr, cty};
  bs_mem::Vec<ValueId> args = {tp.img_val, coord};
  if (sh.extra_i32s >= 1u) { pts.push_back(mod.ty_i32()); args.push_back(slice); }
  if (sh.extra_i32s >= 2u) { pts.push_back(mod.ty_i32()); args.push_back(extra); }
  if (sh.has_zoff)         { pts.push_back(cty);          args.push_back(mod.c_zero(cty)); }
  if (op == OpAtomicCompareExchange) {
    if (len < 9u) return {};
    uint32_t vid = self.words[pos + 7u], cid = self.words[pos + 8u];
    if (vid >= self.id_bound || cid >= self.id_bound || !c.vals[vid].valid || !c.vals[cid].valid) return {};
    ValueId slot = b.alloca_entry(mod.ty_i4(), 16u);
    b.store(slot, splat4_i32_bits(mod, b, c.vals[cid].v), 16u);
    pts.insert(pts.end(), {mod.ty_ptr(mod.ty_i4(), 0u), mod.ty_i4(), mod.ty_i32(), mod.ty_i32(), mod.ty_i32()});
    args.insert(args.end(), {slot, splat4_i32_bits(mod, b, c.vals[vid].v), mod.c_i32(0), mod.c_i32(0), mod.c_i32(3)});
    b.call(mod.declare_func(bs_mem::Str("air.atomic_compare_exchange_weak_explicit_") + sh.dsuf + esuf,
                            mod.ty_i1(), pts), args, false);
    return b.extract_elt(b.load(slot, 16u), 0u);
  }
  const TexAtomicEntry *ae = nullptr;
  for (const TexAtomicEntry &e : kTexAtomicOps) { if (e.op == op) { ae = &e; break; } }
  if (!ae) { self.fail_reason = "tex_atomic_op"; self.fail_code = op; self.fail_line = __LINE__; return {}; }
  ValueId val_i32;
  if (ae->const_delta == 2) {
    val_i32 = mod.c_i32(0);
  } else if (ae->const_delta == 1 || ae->const_delta == -1) {
    val_i32 = mod.c_i32((int32_t)ae->const_delta);
  } else {
    uint32_t vword = (ae->const_delta == 3) ? 4u : 6u;
    if (len <= vword) return {};
    uint32_t vid = self.words[pos + vword];
    if (vid >= self.id_bound || !c.vals[vid].valid || !c.vals[vid].v.valid()) return {};
    val_i32 = c.vals[vid].v;
    if (mod.value_type(val_i32) == mod.ty_float()) val_i32 = b.cast(Op::BitCast, val_i32, mod.ty_i32());
    if (ae->const_delta == -2) val_i32 = b.binop(Op::Sub, mod.c_i32(0), val_i32);
  }
  pts.insert(pts.end(), {mod.ty_i4(), mod.ty_i32(), mod.ty_i32()});
  args.insert(args.end(), {splat4_i32_bits(mod, b, val_i32), mod.c_i32(0), mod.c_i32(3)});
  return b.extract_elt(b.call(mod.declare_func(bs_mem::Str(ae->pfx) + sh.dsuf + esuf,
                                               mod.ty_i4(), pts), args, false), 0u);
}

}  // namespace

bool SpvLowerer::lower_image_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  for (const TexOpEntry &e : kTexOpTable) {
    if (e.op == op) {
      handled = true;
      return e.fn(*this, c, pos, op, len);
    }
  }
  handled = false;
  return true;
}

bool SpvLowerer::lower_tex_atomic_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  uint32_t pid = (op == OpAtomicStore) ? words[pos + 1u] : words[pos + 3u];
  if (pid >= id_bound || !vals[pid].valid || !vals[pid].is_img_texel_ptr) return false;
  const MVal &tp = vals[pid];
  ValueId coord = tp.texel_coord, slice = mod.c_i32(0), extra = mod.c_i32(0);
  split_rw_icoord(mod, b, tp.img_dim, tp.img_arrayed, tp.texel_coord, coord, slice, extra);
  uint32_t eff_dim = tp.img_dim;
  if (eff_dim == 0u) {
    coord = b.insert_elt(b.insert_elt(mod.c_undef(mod.ty_i2()), coord, 0u), mod.c_i32(0), 1u);
    eff_dim = 1u;
  }
  const TexAtomicShape *sh = lookup_tex_atomic_shape(eff_dim, tp.img_arrayed);
  if (!sh) AIR_FAIL("tex_atomic_dim", tp.img_dim);
  const bool is_store = (op == OpAtomicStore);
  if (len < (is_store ? 5u : 6u)) return false;
  uint32_t spv_scope = spv_const_u32(*this, words[pos + (is_store ? 2u : 4u)], 1u);
  uint32_t sem = spv_const_u32(*this, words[pos + (is_store ? 3u : 5u)], 0u);
  if (op == OpAtomicCompareExchange && len >= 7u) sem |= spv_const_u32(*this, words[pos + 6u], 0u);
  const bool is_signed = (op == OpAtomicSMin || op == OpAtomicSMax) ? true
                       : (op == OpAtomicUMin || op == OpAtomicUMax) ? false : (tp.img_elem_kind == 2u);
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, true, 4u);
  ValueId res32 = guard_null_tex_val(c, tp.img_val, [&]() {
    ValueId ac = (eff_dim == 5u) ? apply_texbuf_shift(mod, b, tp.img_val, coord, tp.texbuf_shift) : coord;
    return emit_tex_atomic_rmw(*this, c, pos, op, len, tp, *sh, ac, slice, extra,
                               is_signed ? ".s.v4i32" : ".u.v4i32");
  });
  emit_spv_sem_fence(b, spv_scope, sem, c.opts.stage, false, 4u);
  if (!res32.valid()) return false;
  if (is_store) return true;
  uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
  if (rid >= id_bound || rtid >= id_bound) return false;
  const SType &rt = types[rtid];
  const bool is_f32_bits = (rt.kind == STypeKind::Float && rt.bits == 32u);
  if (!(rt.kind == STypeKind::Int && rt.bits == 32u) && !is_f32_bits) AIR_FAIL("tex_atomic_ty", rt.bits);
  if (is_f32_bits) res32 = b.cast(Op::BitCast, res32, mod.ty_float());
  vals[rid] = MVal::scalar(rtid, res32);
  return true;
}

static ValueId load_desc_arr_handle(Module &mod, Builder &b, const LowerCtx::DescArrInfo &dai,
                                    ValueId iv, uint32_t base_slot, TypeId ptr_ty, ValueId *out_cidx) {
  if (dai.is_ind_table) {
    ValueId lim = emit_buf_load(mod, b, dai.table_ptr, 1u, mod.c_i32(0), mod.ty_i32(), 4u);
    ValueId cidx = b.select(b.icmp(ICmpPred::UGt, iv, lim), lim, iv);
    if (out_cidx) *out_cidx = cidx;
    ValueId off = b.binop(Op::Add, b.binop(Op::Shl, cidx, mod.c_i32(3)), mod.c_i32(8));
    return emit_buf_load(mod, b, dai.table_ptr, 1u, off, ptr_ty, 8u);
  }
  ValueId eidx = base_slot ? b.binop(Op::Add, iv, mod.c_i32((int32_t)base_slot)) : iv;
  return emit_buf_load(mod, b, dai.table_ptr, 2u, b.binop(Op::Shl, eidx, mod.c_i32(3)), ptr_ty, 8u);
}

static ValueId load_desc_arr_buf_size(Module &mod, Builder &b, const LowerCtx::DescArrInfo &dai,
                                      ValueId iv, ValueId cidx, ValueId doff) {
  if (dai.is_ind_table) {
    if (!dai.ind_size_ptr.valid()) return {};
    ValueId idx = cidx.valid() ? cidx : iv;
    ValueId off = b.binop(Op::Add, b.binop(Op::Shl, idx, mod.c_i32(2)), mod.c_i32(8));
    ValueId raw = emit_buf_load(mod, b, dai.ind_size_ptr, 1u, off, mod.ty_i32(), 4u);
    return b.binop(Op::And, raw, mod.c_i32(0x7FFFFFFF));
  }
  if (!dai.is_argbuf || dai.size_tbl_id == UINT32_MAX) return {};
  ValueId sz_u64 = emit_buf_load(mod, b, dai.table_ptr, 2u, mod.c_i32((int32_t)(dai.size_tbl_id * 8u)), mod.ty_i64(), 8u);
  ValueId sz_ptr = b.cast(Op::IntToPtr, sz_u64, mod.ty_ptr(mod.ty_i8(), 1u));
  ValueId eidx = dai.base_slot ? b.binop(Op::Add, iv, mod.c_i32((int32_t)dai.base_slot)) : iv;
  ValueId raw  = emit_buf_load(mod, b, sz_ptr, 1u, b.binop(Op::Shl, eidx, mod.c_i32(2)), mod.ty_i32(), 4u);
  ValueId bsz  = b.binop(Op::And, raw, mod.c_i32(0x7FFFFFFF));
  if (doff.valid()) {
    ValueId is_whole = b.icmp(ICmpPred::Ne, b.binop(Op::And, raw, mod.c_i32((int32_t)0x80000000u)), mod.c_i32(0));
    ValueId rem_d = b.select(b.icmp(ICmpPred::UGt, bsz, doff), b.binop(Op::Sub, bsz, doff), mod.c_i32(0));
    bsz = b.select(is_whole, rem_d, bsz);
  }
  return bsz;
}

bool SpvLowerer::lower_desc_arr_access(LowerCtx &c, MVal &dst, uint32_t idx_id, uint32_t &cur_ty) {
  auto dait = c.desc_arr_info.find(dst.base_var);
  if (dait == c.desc_arr_info.end()) return false;
  const auto &dai = dait->second;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const SType &ct = types[cur_ty];
  ValueId iv = b.coerce_to_i32(c.vals[idx_id].v);
  auto select_direct = [&](const bs_mem::Vec<uint32_t> &params) -> ValueId {
    if (params.empty()) return {};
    if (consts[idx_id].valid && consts[idx_id].raw_u32 < params.size()) return b.param(params[consts[idx_id].raw_u32]);
    ValueId sel = b.param(params[0]);
    for (uint32_t di = 1u; di < params.size(); di++) {
      sel = b.select(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)di)), b.param(params[di]), sel);
    }
    return sel;
  };
  if (dai.is_tlas) {
    if (!dai.direct_params.empty()) dst.base_ptr_val = select_direct(dai.direct_params);
    else if (dai.table_ptr.valid()) dst.base_ptr_val = load_desc_arr_handle(mod, b, dai, iv, dai.base_slot, mod.ty_tlas_ptr(), nullptr);
    else return false;
    dst.addrspace = 1u;
    cur_ty = ct.elem;
    return true;
  }
  if (dai.is_tex) {
    if (!dai.direct_params.empty()) {
      dst.base_ptr_val = select_direct(dai.direct_params);
      if (dai.is_sampled_img) dst.base_smp_val = select_direct(dai.smp_direct_params);
    } else if (dai.table_ptr.valid()) {
      ValueId cidx;
      dst.base_ptr_val = load_desc_arr_handle(mod, b, dai, iv, dai.base_slot, dai.tex_ptr_ty, &cidx);
      if (dai.is_sampled_img) dst.base_smp_val = load_desc_arr_handle(mod, b, dai, iv, dai.smp_base_slot, mod.ty_sampler_ptr(), nullptr);
      if (dai.img_dim == 5u)  dst.texbuf_shift = load_desc_arr_buf_size(mod, b, dai, iv, cidx, {});
    } else return false;
    dst.is_sampled_img = dai.is_sampled_img;
    dst.img_dim = dai.img_dim; dst.img_arrayed = dai.img_arrayed; dst.img_is_depth = dai.img_is_depth;
    dst.img_is_storage = dai.img_is_storage; dst.img_is_ms = dai.img_is_ms; dst.img_elem_kind = dai.img_elem_kind;
    dst.img_is_coherent = (dst.base_var < id_bound && vars[dst.base_var].coherent);
    dst.img_is_non_readable = (dst.base_var < id_bound && vars[dst.base_var].non_readable);
    cur_ty = ct.elem;
    return true;
  }
  if (dai.is_sampler) {
    if (!dai.direct_params.empty()) dst.base_ptr_val = select_direct(dai.direct_params);
    else if (dai.table_ptr.valid()) dst.base_ptr_val = load_desc_arr_handle(mod, b, dai, iv, dai.base_slot, mod.ty_sampler_ptr(), nullptr);
    else return false;
    cur_ty = ct.elem;
    return true;
  }
  if (!dai.table_ptr.valid()) return false;
  ValueId cidx;
  ValueId base_p = load_desc_arr_handle(mod, b, dai, iv, dai.base_slot, mod.ty_ptr(mod.ty_i8(), dai.addrspace), &cidx);
  ValueId doff;
  if (dai.dyn_idx != UINT32_MAX && c.dyn_off_ptr.valid()) {
    ValueId dslot = dai.dyn_idx ? b.binop(Op::Add, iv, mod.c_i32((int32_t)dai.dyn_idx)) : iv;
    doff = emit_buf_load(mod, b, c.dyn_off_ptr, 2u, b.binop(Op::Shl, dslot, mod.c_i32(2)), mod.ty_i32(), 4u);
    base_p = b.gep(mod.ty_i8(), base_p, {doff});
  }
  dst.base_ptr_val = base_p;
  dst.addrspace = dai.addrspace;
  dst.dyn_byte_off = mod.c_i32(0);
  dst.desc_arr_idx = dai.is_ind_table ? cidx : iv;
  dst.buf_size_val = load_desc_arr_buf_size(mod, b, dai, iv, cidx, doff);
  cur_ty = ct.elem;
  return true;
}

}  // namespace forge_air
