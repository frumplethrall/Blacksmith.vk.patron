/*
 * Blacksmith/smelter/src/smelter_spv_types.cpp
 * Layer 1a: SPIR-V type byte-size/alignment layout, I/O leaf flattening,
 * Metal address-space/MIR type mapping, and undef/constant materialization.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "bs_abi_vk_wire.h"
#include <bit>

namespace forge_air {

using namespace bs::mir;

uint32_t SpvLowerer::type_byte_size(uint32_t tid) const {
  if (tid >= id_bound) return 4u;
  const SType &t = types[tid];
  switch (t.kind) {
    case STypeKind::Int:   return (t.bits >= 8u) ? (t.bits / 8u) : 4u;
    case STypeKind::Float: return (t.bits >= 8u) ? (t.bits / 8u) : 4u;
    case STypeKind::Ptr:   return 8u;
    case STypeKind::AccelStruct:
    case STypeKind::RayQuery: return 8u;
    case STypeKind::Vec:   return type_byte_size(t.elem) * t.count;
    default:               return 4u;
  }
}

uint32_t SpvLowerer::elem_align_of(uint32_t tid) const {
  if (tid >= id_bound) return 4u;
  const SType &t = types[tid];
  if (t.kind == STypeKind::Vec) return type_byte_size(t.elem);
  return type_byte_size(tid);
}

uint32_t SpvLowerer::natural_layout_align(uint32_t tid) const {
  if (tid >= id_bound) return 4u;
  const SType &t = types[tid];
  switch (t.kind) {
    case STypeKind::Bool:  return 4u;
    case STypeKind::Int:   return (t.bits >= 8u) ? (t.bits / 8u) : 4u;
    case STypeKind::Float: return (t.bits >= 8u) ? (t.bits / 8u) : 4u;
    case STypeKind::Ptr:   return 8u;
    case STypeKind::AccelStruct:
    case STypeKind::RayQuery: return 8u;
    case STypeKind::Vec: {
      uint32_t eb = natural_layout_align(t.elem);
      return (t.count >= 3u) ? (eb * 4u) : (eb * 2u);
    }
    case STypeKind::Mat:   return natural_layout_align(t.elem);
    case STypeKind::Array: return natural_layout_align(t.elem);
    case STypeKind::Struct: {
      uint32_t ma = 4u;
      for (uint32_t mid : t.members) {
        uint32_t a = natural_layout_align(mid);
        if (a > ma) ma = a;
      }
      return ma;
    }
    default: return 4u;
  }
}

uint32_t SpvLowerer::natural_layout_size(uint32_t tid) const {
  if (tid >= id_bound) return 4u;
  const SType &t = types[tid];
  switch (t.kind) {
    case STypeKind::Bool:  return 4u;
    case STypeKind::Int:   return (t.bits >= 8u) ? (t.bits / 8u) : 4u;
    case STypeKind::Float: return (t.bits >= 8u) ? (t.bits / 8u) : 4u;
    case STypeKind::Ptr:   return 8u;
    case STypeKind::AccelStruct:
    case STypeKind::RayQuery: return 8u;
    case STypeKind::Vec: {
      uint32_t eb = type_byte_size(t.elem);
      return eb * ((t.count == 3u) ? 4u : t.count);
    }
    case STypeKind::Mat:
      return natural_layout_size(t.elem) * (t.count ? t.count : 1u);
    case STypeKind::Array: {
      uint32_t es = t.array_stride ? t.array_stride : natural_layout_size(t.elem);
      return es * (t.count ? t.count : 1u);
    }
    case STypeKind::Struct: {
      uint32_t cur = 0u;
      uint32_t ma = 4u;
      for (size_t i = 0u; i < t.members.size(); i++) {
        uint32_t a = natural_layout_align(t.members[i]);
        if (a > ma) ma = a;
        uint32_t off = (i < t.member_off.size() && (t.member_off[i] > 0u || i == 0u))
                           ? t.member_off[i]
                           : ((cur + a - 1u) & ~(a - 1u));
        if (off < cur && i > 0u && (i >= t.member_off.size() || t.member_off[i] == 0u)) {
          off = (cur + a - 1u) & ~(a - 1u);
        }
        cur = off + natural_layout_size(t.members[i]);
      }
      return (cur + ma - 1u) & ~(ma - 1u);
    }
    default: return 4u;
  }
}

uint32_t SpvLowerer::struct_member_offset(uint32_t struct_tid, uint32_t member_idx) const {
  if (struct_tid >= id_bound) return 0u;
  const SType &t = types[struct_tid];
  if (member_idx < t.member_off.size() && t.member_off[member_idx] > 0u) return t.member_off[member_idx];
  if (member_idx == 0u) return 0u;
  bool any_dec = false;
  for (uint32_t o : t.member_off) { if (o > 0u) { any_dec = true; break; } }
  if (any_dec) return (member_idx < t.member_off.size()) ? t.member_off[member_idx] : 0u;
  uint32_t cur = 0u;
  for (uint32_t i = 0u; i <= member_idx && i < t.members.size(); i++) {
    uint32_t a = natural_layout_align(t.members[i]);
    cur = (cur + a - 1u) & ~(a - 1u);
    if (i == member_idx) return cur;
    cur += natural_layout_size(t.members[i]);
  }
  return cur;
}

bool SpvLowerer::collect_leaf_types(uint32_t tid, bs_mem::Vec<uint32_t> &out_tids, uint32_t max_leaves) const {
  static constexpr uint32_t kLeafKindMask =
      (1u << static_cast<uint32_t>(STypeKind::Bool))  |
      (1u << static_cast<uint32_t>(STypeKind::Int))   |
      (1u << static_cast<uint32_t>(STypeKind::Float)) |
      (1u << static_cast<uint32_t>(STypeKind::Vec))   |
      (1u << static_cast<uint32_t>(STypeKind::Ptr))   |
      (1u << static_cast<uint32_t>(STypeKind::RayQuery));
  if (tid >= id_bound || out_tids.size() > max_leaves) return false;
  const SType &t = types[tid];
  if ((kLeafKindMask & (1u << static_cast<uint32_t>(t.kind))) != 0u) {
    if (out_tids.size() >= max_leaves) return false;
    out_tids.push_back(tid);
    return true;
  }
  if (t.kind == STypeKind::Mat || t.kind == STypeKind::Array) {
    const uint32_t max_c = (t.kind == STypeKind::Mat) ? 4u : 512u;
    if (t.count == 0u || t.count > max_c) return false;
    for (uint32_t i = 0u; i < t.count; i++) {
      if (!collect_leaf_types(t.elem, out_tids, max_leaves)) return false;
    }
    return true;
  }
  if (t.kind == STypeKind::Struct) {
    for (uint32_t mid : t.members) {
      if (!collect_leaf_types(mid, out_tids, max_leaves)) return false;
    }
    return true;
  }
  return false;
}

uint32_t SpvLowerer::leaf_count(uint32_t tid) const {
  bs_mem::Vec<uint32_t> tmp;
  return collect_leaf_types(tid, tmp) ? static_cast<uint32_t>(tmp.size()) : 0u;
}

bool SpvLowerer::is_empty_struct_type(uint32_t tid) const {
  if (tid >= id_bound || types[tid].kind != STypeKind::Struct) return false;
  for (uint32_t mid : types[tid].members) {
    if (!is_empty_struct_type(mid)) return false;
  }
  return true;
}

bool SpvLowerer::has_user_io_struct_loc(uint32_t vid) const {
  if (vid >= id_bound || !vars[vid].valid) return false;
  if (vars[vid].location >= 0) return true;
  uint32_t tid = vars[vid].val_type_id;
  if (tid >= id_bound || types[tid].kind != STypeKind::Struct) return false;
  for (int32_t ml : types[tid].member_loc) { if (ml >= 0) return true; }
  return false;
}

bool SpvLowerer::is_int_or_bool_leaf(uint32_t tid) const {
  if (tid >= id_bound) return false;
  const SType &t = types[tid];
  auto is_flat_scalar = [](const SType &s) {
    return s.kind == STypeKind::Int || s.kind == STypeKind::Bool || (s.kind == STypeKind::Float && s.bits == 64u);
  };
  if (is_flat_scalar(t)) return true;
  if (t.kind == STypeKind::Vec && t.elem < id_bound) return is_flat_scalar(types[t.elem]);
  return false;
}

uint32_t SpvLowerer::io_i64_lanes(uint32_t tid) const {
  if (tid >= id_bound) return 0u;
  const SType &t = types[tid];
  auto is_64 = [](const SType &s) {
    return (s.kind == STypeKind::Float || s.kind == STypeKind::Int) && s.bits == 64u;
  };
  if (is_64(t)) return 1u;
  if (t.kind == STypeKind::Vec && t.elem < id_bound && is_64(types[t.elem]) &&
      t.count >= 2u && t.count <= 4u) {
    return t.count;
  }
  return 0u;
}

void SpvLowerer::pack_i64_io_val(Module &mod, Builder &b, ValueId val, uint32_t lanes,
                                 ValueId &out_lo, ValueId &out_hi) const {
  out_lo = ValueId{};
  out_hi = ValueId{};
  auto pack_pair = [&](uint32_t start, uint32_t cnt) -> ValueId {
    TypeId vty = (cnt == 1u) ? mod.ty_i2() : mod.ty_i4();
    ValueId acc = mod.c_undef(vty);
    for (uint32_t j = 0u; j < cnt; j++) {
      ValueId x64 = (lanes == 1u) ? val : b.extract_elt(val, start + j);
      ValueId lo32 = b.cast(Op::Trunc, x64, mod.ty_i32());
      ValueId hi32 = b.cast(Op::Trunc, b.binop(Op::LShr, x64, mod.c_i64(32)), mod.ty_i32());
      acc = b.insert_elt(acc, lo32, j * 2u);
      acc = b.insert_elt(acc, hi32, j * 2u + 1u);
    }
    return acc;
  };
  out_lo = pack_pair(0u, (lanes == 1u) ? 1u : 2u);
  if (lanes > 2u) out_hi = pack_pair(2u, lanes - 2u);
}

ValueId SpvLowerer::unpack_i64_io_val(Module &mod, Builder &b, uint32_t lanes,
                                      ValueId in_lo, ValueId in_hi) const {
  auto unpack_one = [&](ValueId vec, uint32_t base_c) -> ValueId {
    ValueId lo = b.cast(Op::ZExt, b.extract_elt(vec, base_c), mod.ty_i64());
    ValueId hi = b.binop(Op::Shl, b.cast(Op::ZExt, b.extract_elt(vec, base_c + 1u), mod.ty_i64()), mod.c_i64(32));
    return b.binop(Op::Or, lo, hi);
  };
  if (lanes == 1u) return unpack_one(in_lo, 0u);
  ValueId acc = mod.c_undef(mod.ty_vec(mod.ty_i64(), lanes));
  for (uint32_t j = 0u; j < lanes; j++) {
    ValueId src = (j < 2u) ? in_lo : in_hi;
    ValueId x64 = src.valid() ? unpack_one(src, (j & 1u) * 2u) : mod.c_i64(0);
    acc = b.insert_elt(acc, x64, j);
  }
  return acc;
}

uint32_t SpvLowerer::spv_io_loc_count(uint32_t tid) const {
  if (tid >= id_bound) return 0u;
  const SType &t = types[tid];
  if (t.kind == STypeKind::Bool || t.kind == STypeKind::Int || t.kind == STypeKind::Float) return 1u;
  if (t.kind == STypeKind::Vec) {
    uint32_t eb = (t.elem < id_bound) ? types[t.elem].bits : 32u;
    return (eb == 64u && t.count > 2u) ? 2u : 1u;
  }
  if (t.kind == STypeKind::Mat || t.kind == STypeKind::Array) return t.count * spv_io_loc_count(t.elem);
  if (t.kind == STypeKind::Struct) {
    uint32_t sum = 0u;
    for (uint32_t mid : t.members) sum += spv_io_loc_count(mid);
    return sum;
  }
  return 0u;
}

bool SpvLowerer::flatten_io_slots(uint32_t tid, int32_t base_loc, uint32_t base_comp,
                                  bool flat, bool nopersp, bool centroid,
                                  bs_mem::Vec<IoLeafSlot> &out, bool sample) const {
  if (tid >= id_bound || out.size() >= 128u) return false;
  const SType &t = types[tid];
  if (t.kind == STypeKind::Bool || t.kind == STypeKind::Int ||
      t.kind == STypeKind::Float || t.kind == STypeKind::Vec) {
    if (base_loc < 0) return false;
    out.push_back(IoLeafSlot{base_loc, base_comp, tid, flat || is_int_or_bool_leaf(tid), nopersp, centroid, sample});
    return true;
  }
  if (t.kind == STypeKind::Mat || t.kind == STypeKind::Array) {
    const uint32_t lim = (t.kind == STypeKind::Mat) ? 4u : 64u;
    const uint32_t comp = (t.kind == STypeKind::Mat) ? 0u : base_comp;
    if (base_loc < 0 || t.count == 0u || t.count > lim) return false;
    uint32_t step = spv_io_loc_count(t.elem);
    if (step == 0u) return false;
    for (uint32_t i = 0u; i < t.count; i++) {
      if (!flatten_io_slots(t.elem, base_loc + (int32_t)(i * step), comp, flat, nopersp, centroid, out, sample)) return false;
    }
    return true;
  }
  if (t.kind != STypeKind::Struct || t.members.empty()) return false;
  int32_t cur_loc = base_loc;
  uint32_t cur_comp = base_comp;
  for (size_t m = 0u; m < t.members.size(); m++) {
    if (m < t.member_loc.size() && t.member_loc[m] >= 0) {
      cur_loc = t.member_loc[m];
      cur_comp = (m < t.member_comp.size()) ? t.member_comp[m] : 0u;
    }
    if (cur_loc < 0) return false;
    bool mf = flat || (m < t.member_flat.size() && t.member_flat[m]) ||
              (m < t.member_per_primitive.size() && t.member_per_primitive[m]);
    bool mn = nopersp || (m < t.member_nopersp.size() && t.member_nopersp[m]);
    bool mc = centroid || (m < t.member_centroid.size() && t.member_centroid[m]);
    bool ms = sample || (m < t.member_sample.size() && t.member_sample[m]);
    if (!flatten_io_slots(t.members[m], cur_loc, cur_comp, mf, mn, mc, out, ms)) return false;
    cur_loc += (int32_t)spv_io_loc_count(t.members[m]);
    cur_comp = 0u;
  }
  return true;
}

bool SpvLowerer::has_bda_type() const {
  for (uint32_t i = 1u; i < id_bound; i++) {
    if (types[i].kind == STypeKind::Ptr && types[i].sc == kScPhysicalStorageBuffer) return true;
  }
  return false;
}

uint32_t SpvLowerer::ptr_addrspace_for_spv(uint32_t ptr_tid) const {
  if (ptr_tid >= id_bound || types[ptr_tid].kind != STypeKind::Ptr) return 2u;
  const SType &t = types[ptr_tid];
  if (t.sc == kScFunction || t.sc == kScPrivate || t.sc == kScRayPayload ||
      t.sc == kScIncomingRayPayload || t.sc == kScCallableData ||
      t.sc == kScIncomingCallableData || t.sc == kScHitAttribute) return 0u;
  if (t.sc == kScStorageBuffer || t.sc == kScPhysicalStorageBuffer || t.sc == kScShaderRecordBufferKHR) return 1u;
  if (t.sc == kScWorkgroup) return 3u;
  if (t.sc == kScTaskPayloadWorkgroupEXT) return task_payload_atomic ? 3u : 6u;
  if (t.sc == kScUniform) {
    if (has_buffer_block_ssbo) return 1u;
    if (t.elem < id_bound && dec_buffer_block[t.elem]) return 1u;
    if (t.elem < id_bound &&
        (types[t.elem].kind == STypeKind::Array || types[t.elem].kind == STypeKind::RuntimeArray) &&
        types[t.elem].elem < id_bound && dec_buffer_block[types[t.elem].elem]) {
      return 1u;
    }
  }
  return 2u;
}

TypeId SpvLowerer::to_mir_type(Module &mod, uint32_t tid) const {
  if (tid >= id_bound) return {};
  const SType &t = types[tid];
  switch (t.kind) {
    case STypeKind::Void: return mod.ty_void();
    case STypeKind::Bool: return mod.ty_i1();
    case STypeKind::Int:
      if (t.bits == 8u)  return mod.ty_i8();
      if (t.bits == 16u) return mod.ty_i16();
      if (t.bits == 64u) return mod.ty_i64();
      return mod.ty_i32();
    case STypeKind::Float:
      if (t.bits == 16u) return mod.ty_half();
      if (t.bits == 64u) return mod.ty_i64();
      return mod.ty_float();
    case STypeKind::Ptr:
      return mod.ty_ptr(mod.ty_i8(), ptr_addrspace_for_spv(tid));
    case STypeKind::AccelStruct:
      return mod.ty_tlas_ptr();
    case STypeKind::RayQuery:
      return mod.ty_ray_query_ptr();
    case STypeKind::Vec: {
      TypeId et = to_mir_type(mod, t.elem);
      if (!et.valid() || t.count < 2u || t.count > 4u) return {};
      return mod.ty_vec(et, t.count);
    }
    default: return {};
  }
}

bs_mem::Str SpvLowerer::msl_type_str(uint32_t tid) const {
  if (tid >= id_bound) return "float4";
  const SType &t = types[tid];
  if (t.kind == STypeKind::Float) {
    if (t.bits == 16u) return "half";
    if (t.bits == 64u) return "ulong";
    return "float";
  }
  if (t.kind == STypeKind::Int) {
    if (t.bits == 8u)  return t.is_signed ? "char" : "uchar";
    if (t.bits == 16u) return t.is_signed ? "short" : "ushort";
    if (t.bits == 64u) return t.is_signed ? "long" : "ulong";
    return t.is_signed ? "int" : "uint";
  }
  if (t.kind == STypeKind::Vec && t.elem < id_bound) {
    bs_mem::Str base = msl_type_str(t.elem);
    return base + bs_mem::to_str(t.count);
  }
  return "float4";
}

MVal SpvLowerer::materialize_undef(Module &mod, uint32_t tid, bool zero_fill) const {
  MVal mv;
  if (tid >= id_bound) return mv;
  mv.spv_type = tid;
  if (is_empty_struct_type(tid)) {
    mv.valid = true;
    return mv;
  }
  const SType &t = types[tid];
  if (t.kind == STypeKind::Mat || t.kind == STypeKind::Array || t.kind == STypeKind::Struct) {
    bs_mem::Vec<uint32_t> ltids;
    if (collect_leaf_types(tid, ltids)) {
      mv.cols.reserve(ltids.size());
      for (uint32_t ltid : ltids) {
        TypeId mt = to_mir_type(mod, ltid);
        if (!mt.valid()) return {};
        mv.cols.push_back(zero_fill ? mod.c_zero(mt) : mod.c_undef(mt));
      }
      mv.valid = true;
      return mv;
    }
    if (!zero_fill) { mv.valid = true; return mv; }
    return {};
  }
  if (!zero_fill) {
    if (t.kind == STypeKind::Image) {
      mv.v = mod.c_undef(mod.ty_tex2d_ptr()); mv.valid = true; return mv;
    }
    if (t.kind == STypeKind::Sampler) {
      mv.v = mod.c_undef(mod.ty_sampler_ptr()); mv.valid = true; return mv;
    }
    if (t.kind == STypeKind::SampledImage) {
      mv.is_sampled_img = true;
      mv.img_val = mod.c_undef(mod.ty_tex2d_ptr());
      mv.smp_val = mod.c_undef(mod.ty_sampler_ptr());
      mv.valid = true;
      return mv;
    }
    if (t.kind == STypeKind::RuntimeArray) { mv.valid = true; return mv; }
  }
  TypeId mt = to_mir_type(mod, tid);
  if (!mt.valid()) return {};
  mv.v = zero_fill ? mod.c_zero(mt) : mod.c_undef(mt);
  if (t.kind == STypeKind::Ptr) {
    mv.is_ptr = true;
    mv.base_ptr_val = mv.v;
    mv.addrspace = ptr_addrspace_for_spv(tid);
    mv.dyn_byte_off = mod.c_i32(0);
  }
  mv.valid = true;
  return mv;
}

MVal SpvLowerer::materialize_const(Module &mod, Builder &b, uint32_t cid) const {
  MVal mv;
  if (cid >= consts.size() || !consts[cid].valid) return mv;
  const SConst &c = consts[cid];
  mv.spv_type = c.type_id;
  const SType &t = types[c.type_id];
  if (c.is_undef || c.is_null) {
    return materialize_undef(mod, c.type_id, c.is_null);
  }
  if (c.is_bool) {
    mv.v = mod.c_i1(c.raw_u32 != 0u);
    mv.valid = true;
    return mv;
  }
  if (t.kind == STypeKind::Float) {
    mv.v = (t.bits == 16u) ? mod.c_half_bits((uint16_t)(c.raw_u32 & 0xFFFFu))
         : (t.bits == 64u) ? mod.c_i64((int64_t)c.raw_u64) : mod.c_float(std::bit_cast<float>(c.raw_u32));
    mv.valid = true; return mv;
  }
  if (t.kind == STypeKind::Int) {
    mv.v = (t.bits == 8u)  ? mod.c_i8((uint8_t)(c.raw_u32 & 0xFFu))
         : (t.bits == 16u) ? mod.c_i16((uint16_t)(c.raw_u32 & 0xFFFFu))
         : (t.bits == 64u) ? mod.c_i64((int64_t)c.raw_u64) : mod.c_i32((int32_t)c.raw_u32);
    mv.valid = true; return mv;
  }
  if (t.kind == STypeKind::Vec) {
    TypeId vt = to_mir_type(mod, c.type_id);
    if (!vt.valid() || c.elems.size() != t.count) return {};
    bs_mem::Vec<ValueId> evs;
    for (uint32_t eid : c.elems) {
      MVal em = materialize_const(mod, b, eid);
      if (!em.valid || !em.v.valid()) return {};
      evs.push_back(em.v);
    }
    mv.v = mod.c_agg(vt, evs); mv.valid = mv.v.valid(); return mv;
  }
  if (t.kind == STypeKind::Mat || t.kind == STypeKind::Struct ||
      (t.kind == STypeKind::Array && t.count > 0u && t.count <= 512u)) {
    uint32_t expect = (t.kind == STypeKind::Struct) ? (uint32_t)t.members.size() : t.count;
    if (c.elems.size() != expect) return {};
    for (uint32_t eid : c.elems) {
      MVal em = materialize_const(mod, b, eid);
      if (!em.valid) return {};
      if (!em.cols.empty()) mv.cols.insert(mv.cols.end(), em.cols.begin(), em.cols.end());
      else if (em.v.valid()) mv.cols.push_back(em.v);
      else return {};
    }
    mv.valid = true;
    return mv;
  }
  return {};
}

uint32_t SpvLowerer::dist_array_count(uint32_t tid) const {
  if (tid >= id_bound) return 0u;
  const SType &t = types[tid];
  if (t.kind == STypeKind::Array && t.elem < id_bound && types[t.elem].kind == STypeKind::Float && t.count > 0u) {
    return (t.count > 8u) ? 8u : t.count;
  }
  return 0u;
}

uint32_t SpvLowerer::scan_dist_builtin_count(uint32_t sc, uint32_t target_bi) const {
  uint32_t best = 0u;
  for (uint32_t vid = 1u; vid < id_bound; vid++) {
    const SVar &v = vars[vid];
    if (!v.valid || v.sc != sc || v.is_patch) continue;
    if (has_multi_entry && !entry_iface.count(vid)) continue;
    uint32_t et = v.val_type_id;
    if (v.builtin == (int32_t)target_bi) {
      uint32_t cn = dist_array_count(et);
      if (cn == 0u && et < id_bound && types[et].kind == STypeKind::Array) cn = dist_array_count(types[et].elem);
      if (cn > best) best = cn;
      continue;
    }
    if (et < id_bound && types[et].kind == STypeKind::Array) et = types[et].elem;
    if (et < id_bound && types[et].kind == STypeKind::Struct) {
      const SType &st = types[et];
      for (size_t m = 0u; m < st.members.size() && m < st.member_bi.size(); m++) {
        if (st.member_bi[m] == (int32_t)target_bi) {
          uint32_t cn = dist_array_count(st.members[m]);
          if (cn > best) best = cn;
        }
      }
    }
  }
  return best;
}

ValueId SpvLowerer::translate_bda_addr(LowerCtx &c, ValueId addr) const {
  if (!c.bda_ptr.valid() || !addr.valid()) return {};
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (mod.value_type(addr) != mod.ty_i64()) addr = b.cast(Op::ZExt, addr, mod.ty_i64());
  ValueId tbl = c.bda_ptr;
  ValueId guard = emit_buf_load(mod, b, tbl, 1u, mod.c_i32(0), mod.ty_i64(), 8u);
  ValueId base_const = mod.c_i64((int64_t)BS_BDA_VA_BASE);
  ValueId ge_base = b.icmp(ICmpPred::UGe, addr, base_const);
  ValueId diff = b.binop(Op::Sub, addr, base_const);
  ValueId slot64 = b.binop(Op::LShr, diff, mod.c_i64((int64_t)BS_BDA_SLOT_SHIFT));
  ValueId slot32 = b.cast(Op::Trunc, slot64, mod.ty_i32());
  ValueId lt_max = b.icmp(ICmpPred::ULt, slot64, mod.c_i64((int64_t)BS_BDA_MAX_SLOTS));
  ValueId in_rng = b.binop(Op::And, ge_base, lt_max);
  ValueId safe_slot = b.select(in_rng, slot32, mod.c_i32(0));
  ValueId tbl_off = b.binop(Op::Shl, safe_slot, mod.c_i32(3));
  ValueId base_addr = emit_buf_load(mod, b, tbl, 1u, tbl_off, mod.ty_i64(), 8u);
  ValueId nonzero = b.icmp(ICmpPred::Ne, base_addr, mod.c_i64(0));
  ValueId ok = b.binop(Op::And, in_rng, nonzero);
  ValueId rel_off = b.binop(Op::And, addr, mod.c_i64((int64_t)BS_BDA_OFF_MASK));
  ValueId translated = b.binop(Op::Add, base_addr, rel_off);
  ValueId fallback = b.select(in_rng, guard, addr);
  ValueId final_addr = b.select(ok, translated, fallback);
  return b.cast(Op::IntToPtr, final_addr, mod.ty_ptr(mod.ty_i8(), 1u));
}

ValueId SpvLowerer::resolve_deref_base(LowerCtx &c, const MVal &pm, ValueId bp) const {
  if (pm.spv_type < id_bound && types[pm.spv_type].kind == STypeKind::Ptr &&
      types[pm.spv_type].sc == kScPhysicalStorageBuffer && c.bda_ptr.valid() && bp.valid()) {
    return translate_bda_addr(c, c.b_ptr->cast(Op::PtrToInt, bp, c.mod.ty_i64()));
  }
  return bp;
}

uint32_t spv_const_u32(const SpvLowerer &self, uint32_t id, uint32_t fallback) {
  return (id < self.id_bound && self.consts[id].valid) ? self.consts[id].raw_u32 : fallback;
}

bool spv_stage_has_tg(uint32_t stage) {
  return stage == BS_SMELTER_STAGE_CS || stage == BS_SMELTER_STAGE_TCS ||
         stage == BS_SMELTER_STAGE_TASK || stage == BS_SMELTER_STAGE_MESH;
}

uint32_t spv_mem_scope_to_air(uint32_t spv_scope, uint32_t stage) {
  if (spv_scope == 0u || spv_scope == 1u || spv_scope == 5u) return 2u; /* CrossDevice/Device/QueueFamily -> device */
  if (spv_scope == 3u || spv_scope == 4u) return 4u;                    /* Subgroup/Invocation -> simdgroup */
  return spv_stage_has_tg(stage) ? 1u : 2u;                             /* Workgroup -> threadgroup (device in VS/FS) */
}

uint32_t spv_mem_sem_to_air_flags(uint32_t sem, uint32_t stage) {
  const bool has_tg = spv_stage_has_tg(stage);
  uint32_t mflags = 0u;
  if (sem & (0x040u | 0x1000u)) mflags |= 1u;                                  /* UniformMemory | OutputMemory -> mem_device */
  if ((sem & 0x1000u) && stage == BS_SMELTER_STAGE_TCS) mflags |= 2u;          /* TCS Output storage lives in _tg_tcs (addrspace 3) */
  if ((sem & 0x100u) && has_tg) mflags |= 2u;                                  /* WorkgroupMemory -> mem_threadgroup */
  if (sem & 0x800u)             mflags |= 4u | 1u;                             /* ImageMemory -> mem_texture | mem_device */
  if (mflags == 0u && sem != 0u) mflags = 1u | 4u | (has_tg ? 2u : 0u);
  return mflags;
}

void emit_spv_sem_fence(Builder &b, uint32_t spv_scope, uint32_t sem, uint32_t stage, bool pre_release,
                        uint32_t extra_mflags) {
  const uint32_t order_mask = pre_release ? (0x04u | 0x08u | 0x10u | 0x2000u)
                                          : (0x02u | 0x08u | 0x10u | 0x4000u);
  if ((sem & order_mask) == 0u) return;
  const uint32_t mflags = spv_mem_sem_to_air_flags(sem, stage) | extra_mflags;
  if (mflags == 0u) return;
  b.atomic_fence(mflags, 5u /*seq_cst*/, spv_mem_scope_to_air(spv_scope, stage));
}

uint32_t decode_spv_mem_access(const SpvLowerer &self, uint32_t pos, uint32_t len, uint32_t op_idx,
                               SpvMemAccessInfo &out) {
  out = SpvMemAccessInfo{};
  if (len <= op_idx) return op_idx;
  const uint32_t mask = self.words[pos + op_idx];
  uint32_t k = op_idx + 1u;
  if (mask & 0x01u) out.coherent = true; /* Volatile */
  if (mask & 0x02u) { if (k < len) k++; } /* Aligned literal */
  if (mask & 0x08u) { /* MakePointerAvailable */
    out.make_avail = true;
    out.coherent = true;
    out.avail_scope = (k < len) ? spv_const_u32(self, self.words[pos + k++], 1u) : 1u;
  }
  if (mask & 0x10u) { /* MakePointerVisible */
    out.make_vis = true;
    out.coherent = true;
    out.vis_scope = (k < len) ? spv_const_u32(self, self.words[pos + k++], 1u) : 1u;
  }
  if (mask & 0x20u) out.coherent = true; /* NonPrivatePointer */
  return k;
}

}  // namespace forge_air
