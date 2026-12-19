/*
 * Blacksmith/smelter/src/smelter_spv_lower_rt.cpp
 * Wave 4: Direct SPIR-V RayQueryKHR & 6-stage VK_KHR_ray_tracing_pipeline
 * -> Metal 4.0 AIR 2.8 hardware ray-tracing lowering.
 *
 * Unifies all 6 RT pipeline stages (RGEN/RCHIT/RMISS/RAHIT/RINT/RCALL) onto a
 * single Stage::Visible ABI (thread uchar *pl, thread uchar *ctx, constant uchar *rt_env)
 * driven by Metal 4 intersection_query + 100% GPU-side SBT handle dispatch.
 */
#include "p_vk_kit_spirv_internal.hpp"
#include "bs_abi_vk_wire.h"

namespace forge_air {

namespace {

constexpr const char kRqSuf[] = ".instancing.triangle_data";
constexpr int32_t kSbtMagic = 0x42535254; /* "BSRT" */

struct DecodedRayFlags {
  ValueId forced_op;
  ValueId accept_any;
  ValueId tri_cull;
  ValueId op_cull;
  ValueId geom_cull;
};

/* Decode Vulkan RayFlags bitmask into Metal 4.0 intersection_params arguments (shared by RayQuery & TraceRay). */
DecodedRayFlags decode_vulkan_ray_flags(Module &mod, Builder &b, ValueId rf) {
  ValueId z = mod.c_i32(0);
  DecodedRayFlags d;
  d.forced_op = b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(1)), z),
                         mod.c_i32(1),
                         b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(2)), z),
                                  mod.c_i32(2), z));
  d.accept_any = b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(4)), z);
  d.tri_cull = b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(16)), z),
                        mod.c_i32(2),
                        b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(32)), z),
                                 mod.c_i32(1), z));
  d.op_cull = b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(64)), z),
                       mod.c_i32(1),
                       b.select(b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(128)), z),
                                mod.c_i32(2), z));
  /* Only pass SkipTrianglesKHR (bit 8 -> geometry_cull_mode::triangle = 1) to Metal HW.
   * Apple Silicon Metal 4's air.reset_intersection_query non-deterministically drops
   * non-opaque front-facing triangle candidates when geometry_cull_mode::bounding_box (2)
   * is passed with assume_geometry_type::all; SkipAABBsKHR (bit 9) is enforced
   * deterministically in emit_trace_cand_aabb and emit_rq_proceed instead. */
  d.geom_cull = b.binop(Op::And, b.binop(Op::LShr, rf, mod.c_i32(8)), mod.c_i32(1));
  return d;
}

/* Packed 12-byte vec3 store/load into RtCtx (never overwrites scalar at +12). */
void store_v3_packed(Module &mod, Builder &b, ValueId ctx, int32_t base_off, ValueId v3, uint32_t addrspace = 0u) {
  for (uint32_t k = 0u; k < 3u; k++) {
    emit_buf_store(mod, b, ctx, addrspace, mod.c_i32(base_off + (int32_t)(k * 4u)), b.extract_elt(v3, k), 4u);
  }
}

ValueId load_v3_packed(Module &mod, Builder &b, ValueId ctx, int32_t base_off, TypeId elem_ty, TypeId vec_ty, uint32_t addrspace = 0u) {
  ValueId v3 = mod.c_undef(vec_ty);
  for (uint32_t k = 0u; k < 3u; k++) {
    ValueId el = emit_buf_load(mod, b, ctx, addrspace, mod.c_i32(base_off + (int32_t)(k * 4u)), elem_ty, 4u);
    v3 = b.insert_elt(v3, el, k);
  }
  return v3;
}

bool finish_rt_val(Builder &b, const MVal &ptr, ValueId v, MVal &out) {
  if (!v.valid()) return false;
  if (ptr.ptr_comp >= 0) out.v = b.extract_elt(v, (uint32_t)ptr.ptr_comp);
  else if (ptr.ptr_dyn_comp.valid()) out.v = b.extract_elt_dyn(v, b.coerce_to_i32(ptr.ptr_dyn_comp));
  else out.v = v;
  out.valid = out.v.valid();
  return out.valid;
}

struct RtCtxBuiltinEntry;
using RtCtxLoadFn = bool (*)(LowerCtx &c, ValueId ctx, const MVal &ptr,
                             uint32_t res_tid, const RtCtxBuiltinEntry &e, MVal &out);

struct RtCtxBuiltinEntry {
  uint32_t    builtin;
  RtCtxLoadFn fn;
  int32_t     byte_off;
  uint8_t     is_float;
};

bool rt_ctx_load_scalar(LowerCtx &c, ValueId ctx, const MVal &ptr,
                        uint32_t, const RtCtxBuiltinEntry &e, MVal &out) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  TypeId ty = e.is_float ? mod.ty_float() : mod.ty_i32();
  return finish_rt_val(b, ptr, emit_buf_load(mod, b, ctx, 0u, mod.c_i32(e.byte_off), ty, 4u), out);
}

bool rt_ctx_load_v3(LowerCtx &c, ValueId ctx, const MVal &ptr,
                    uint32_t, const RtCtxBuiltinEntry &e, MVal &out) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  TypeId ety = e.is_float ? mod.ty_float() : mod.ty_i32();
  TypeId vty = e.is_float ? mod.ty_f3() : mod.ty_i3();
  return finish_rt_val(b, ptr, load_v3_packed(mod, b, ctx, e.byte_off, ety, vty), out);
}

bool rt_ctx_load_custom_idx(LowerCtx &c, ValueId ctx, const MVal &ptr,
                            uint32_t, const RtCtxBuiltinEntry &e, MVal &out) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId uid = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(e.byte_off), mod.ty_i32(), 4u);
  return finish_rt_val(b, ptr, b.binop(Op::And, uid, mod.c_i32(0x00FFFFFF)), out);
}

constexpr RtCtxBuiltinEntry kRtCtxBuiltins[] = {
  { kBiLaunchId,            rt_ctx_load_v3,         0,   0u },
  { kBiIncomingRayFlags,    rt_ctx_load_scalar,     12,  0u },
  { kBiLaunchSize,          rt_ctx_load_v3,         16,  0u },
  { kBiHitKind,             rt_ctx_load_scalar,     28,  0u },
  { kBiWorldRayOrigin,      rt_ctx_load_v3,         32,  1u },
  { kBiRayTmin,             rt_ctx_load_scalar,     44,  1u },
  { kBiWorldRayDirection,   rt_ctx_load_v3,         48,  1u },
  { kBiRayTmax,             rt_ctx_load_scalar,     60,  1u },
  { kBiHitTNV,              rt_ctx_load_scalar,     60,  1u },
  { kBiPrimitiveId,         rt_ctx_load_scalar,     64,  0u },
  { kBiRayGeometryIndex,    rt_ctx_load_scalar,     68,  0u },
  { kBiInstanceId,          rt_ctx_load_scalar,     72,  0u },
  { kBiInstanceIndex,       rt_ctx_load_scalar,     72,  0u },
  { kBiInstanceCustomIndex, rt_ctx_load_custom_idx, 76,  0u },
  { kBiObjectRayOrigin,     rt_ctx_load_v3,         80,  1u },
  { kBiCullMaskKHR,         rt_ctx_load_scalar,     92,  0u },
  { kBiObjectRayDirection,  rt_ctx_load_v3,         96,  1u },
};

template <typename T, size_t N>
consteval bool verify_unique_rt_builtins(const T (&tbl)[N]) {
  for (size_t i = 0; i < N; ++i) {
    if (!tbl[i].fn) return false;
    for (size_t j = i + 1; j < N; ++j) {
      if (tbl[i].builtin == tbl[j].builtin) return false;
    }
  }
  return true;
}
static_assert(verify_unique_rt_builtins(kRtCtxBuiltins), "duplicate/null RT ctx builtin");

ValueId ensure_rt_ctx(LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (!c.rt_ctx_alloca.valid()) {
    c.rt_ctx_alloca = b.alloca_entry(mod.ty_array(mod.ty_i8(), 384u), 16u);
  }
  return b.cast(Op::BitCast, c.rt_ctx_alloca, mod.ty_ptr(mod.ty_i8(), 0u));
}

ValueId rt_get_ctx(const LowerCtx &c) {
  if (c.rt_ctx_val.valid()) return c.rt_ctx_val;
  return (c.rt_ctx_param != UINT32_MAX) ? c.b_ptr->param(c.rt_ctx_param) : ValueId{};
}

ValueId rt_get_pl(const LowerCtx &c) {
  if (c.rt_pl_val.valid()) return c.rt_pl_val;
  return (c.rt_pl_param != UINT32_MAX) ? c.b_ptr->param(c.rt_pl_param) : ValueId{};
}

ValueId ensure_rt_trace_rq(LowerCtx &c) {
  if (!c.rt_trace_rq.valid()) {
    Module &mod = c.mod;
    Builder &b = *c.b_ptr;
    FuncId afn = mod.declare_func(bs_mem::Str("air.allocate_intersection_query") + kRqSuf,
                                  mod.ty_ray_query_ptr(), {});
    c.rt_trace_rq = b.call_entry(afn, {}, false);
    if (c.host_entry_rqs) c.host_entry_rqs->push_back(c.rt_trace_rq);
    else c.allocated_ray_queries.push_back(c.rt_trace_rq);
  }
  return c.rt_trace_rq;
}

ValueId call_rq_0(Module &mod, Builder &b, const char *base, TypeId ret_ty, ValueId q, bool fast = false) {
  bs_mem::Str name = bs_mem::Str("air.") + base + "_intersection_query" + kRqSuf;
  FuncId fn = mod.declare_func(name, ret_ty, {mod.ty_ray_query_ptr()});
  return b.call(fn, {q}, fast);
}

void emit_vft_call_from_env(Module &mod, Builder &b, ValueId rt_env, ValueId vft_idx,
                            ValueId pl_ptr, ValueId ctx_ptr) {
  TypeId i8p0 = mod.ty_ptr(mod.ty_i8(), 0u);
  TypeId i8p2 = mod.ty_ptr(mod.ty_i8(), 2u);
  ValueId vft = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(104), mod.ty_vft_ptr(), 8u);
  FuncId get_fp = mod.declare_func("air.get_function_pointer_visible_function_table",
                                   i8p0, {mod.ty_vft_ptr(), mod.ty_i32()});
  ValueId fp_raw = b.call(get_fp, {vft, vft_idx}, false);
  ValueId fp = b.cast(Op::BitCast, fp_raw, mod.ty_ptr(mod.ty_func(mod.ty_void(), {i8p0, i8p0, i8p2}), 0u));
  b.indirect_call(fp, {pl_ptr, ctx_ptr, rt_env});
}

bool emit_rt_stage_dispatch(LowerCtx &c, ValueId rt_env, ValueId vft_idx,
                            ValueId pl_ptr, ValueId ctx_ptr, uint32_t target_stage,
                            ValueId parent_rq = {}) {
  if (c.rt_inline_call_fn) {
    return c.rt_inline_call_fn(c.rt_inline_call_ctx, c, target_stage, vft_idx, pl_ptr, ctx_ptr, parent_rq);
  }
  emit_vft_call_from_env(c.mod, *c.b_ptr, rt_env, vft_idx, pl_ptr, ctx_ptr);
  return true;
}

struct SbtLookupResult {
  ValueId ok;
  ValueId vft_idx;
  ValueId rec_ptr64;
};

SbtLookupResult emit_sbt_lookup(Module &mod, Builder &b, ValueId rt_env, int32_t base_off,
                                int32_t meta_off, ValueId idx, int32_t field_off) {
  ValueId base64 = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(base_off), mod.ty_i64(), 8u);
  ValueId stride = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(meta_off), mod.ty_i32(), 4u);
  ValueId size   = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(meta_off + 4), mod.ty_i32(), 4u);
  ValueId vcnt   = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(168), mod.ty_i32(), 4u);
  ValueId off64  = b.binop(Op::Mul, b.cast(Op::ZExt, idx, mod.ty_i64()), b.cast(Op::ZExt, stride, mod.ty_i64()));
  ValueId end64  = b.binop(Op::Add, off64, mod.c_i64(32));
  ValueId in_b   = b.binop(Op::And, b.icmp(ICmpPred::Ne, base64, mod.c_i64(0)),
                   b.binop(Op::And, b.icmp(ICmpPred::UGe, end64, off64),
                           b.icmp(ICmpPred::ULe, end64, b.cast(Op::ZExt, size, mod.ty_i64()))));

  ValueId ok_al = b.alloca_entry(mod.ty_i1(), 1u);
  ValueId vi_al = b.alloca_entry(mod.ty_i32(), 4u);
  ValueId rp_al = b.alloca_entry(mod.ty_i64(), 8u);
  b.store(ok_al, mod.c_i1(false), 1u);
  b.store(vi_al, mod.c_i32(-1), 4u);
  b.store(rp_al, mod.c_i64(0), 8u);

  BlockId ld_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(in_b, ld_bb, dn_bb);

  b.set_block(ld_bb);
  ValueId e64 = b.binop(Op::Add, base64, off64);
  ValueId ep  = b.cast(Op::IntToPtr, e64, mod.ty_ptr(mod.ty_i8(), 1u));
  ValueId mg  = emit_buf_load(mod, b, ep, 1u, mod.c_i32(0), mod.ty_i32(), 4u);
  ValueId vi  = emit_buf_load(mod, b, ep, 1u, mod.c_i32(field_off), mod.ty_i32(), 4u);
  ValueId ok  = b.binop(Op::And, b.icmp(ICmpPred::Eq, mg, mod.c_i32(kSbtMagic)), b.icmp(ICmpPred::ULt, vi, vcnt));
  b.store(ok_al, ok, 1u);
  b.store(vi_al, vi, 4u);
  b.store(rp_al, b.binop(Op::Add, e64, mod.c_i64(32)), 8u);
  b.br(dn_bb);

  b.set_block(dn_bb);
  return { b.load(ok_al, 1u), b.load(vi_al, 4u), b.load(rp_al, 8u) };
}

struct DecodedRtInstIds {
  ValueId custom_idx;
  ValueId sbt_off;
};

/* Decodes Metal 32-bit userID -> full 24-bit (custom_idx, sbt_off) using bit-31 tag + BDA slot 0. */
DecodedRtInstIds decode_rt_inst_ids(LowerCtx &c, ValueId uid) {
  Module &mod = c.mod;
  Builder &b  = *c.b_ptr;
  ValueId fast_cust = b.binop(Op::And, uid, mod.c_i32(0x00FFFFFF));
  ValueId fast_sbt  = b.binop(Op::And, b.binop(Op::LShr, uid, mod.c_i32(24)), mod.c_i32(0x7F));
  if (!c.bda_ptr.valid()) return { fast_cust, fast_sbt };

  ValueId is_tag = b.icmp(ICmpPred::Ne, b.binop(Op::And, uid, mod.c_i32(int32_t(0x80000000u))), mod.c_i32(0));
  BlockId fast_bb = b.current_block(), tag_bb = b.new_block(), ld_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(is_tag, tag_bb, dn_bb);

  b.set_block(tag_bb);
  ValueId meta_base = emit_buf_load(mod, b, c.bda_ptr, 1u,
                                    mod.c_i32((int32_t)(BS_BDA_RT_INST_META_SLOT * 8u)), mod.ty_i64(), 8u);
  b.cond_br(b.icmp(ICmpPred::Ne, meta_base, mod.c_i64(0)), ld_bb, dn_bb);

  b.set_block(ld_bb);
  ValueId idx64 = b.cast(Op::ZExt, b.binop(Op::And, uid, mod.c_i32(0x7FFFFFFF)), mod.ty_i64());
  ValueId eptr  = b.cast(Op::IntToPtr, b.binop(Op::Add, meta_base, b.binop(Op::Shl, idx64, mod.c_i64(3))),
                         mod.ty_ptr(mod.ty_i8(), 1u));
  ValueId ent64 = emit_buf_load(mod, b, eptr, 1u, mod.c_i32(0), mod.ty_i64(), 8u);
  ValueId tcust = b.binop(Op::And, b.cast(Op::Trunc, ent64, mod.ty_i32()), mod.c_i32(0x00FFFFFF));
  ValueId tsbt  = b.binop(Op::And, b.cast(Op::Trunc, b.binop(Op::LShr, ent64, mod.c_i64(24)), mod.ty_i32()),
                          mod.c_i32(0x00FFFFFF));
  b.br(dn_bb);

  b.set_block(dn_bb);
  ValueId cust = b.phi(mod.ty_i32(), {{fast_cust, fast_bb}, {fast_cust, tag_bb}, {tcust, ld_bb}});
  ValueId sbt  = b.phi(mod.ty_i32(), {{fast_sbt,  fast_bb}, {fast_sbt,  tag_bb}, {tsbt,  ld_bb}});
  return { cust, sbt };
}

uint32_t rt_eff_ctx_mask(const LowerCtx &c) {
  return (c.opts.rt_ctx_need_mask != 0u)
             ? (c.opts.rt_ctx_need_mask & P_VK_RT_CTX_NEED_ALL)
             : P_VK_RT_CTX_NEED_ALL;
}

void populate_rt_ctx_query(LowerCtx &c, ValueId ctx, ValueId q, bool is_comm,
                           ValueId geom, const DecodedRtInstIds &dids) {
  Module &mod = c.mod;
  Builder &b  = *c.b_ptr;
  const uint32_t mask = rt_eff_ctx_mask(c);
  if (mask & P_VK_RT_CTX_NEED_PRIM_ID) {
    ValueId prim = call_rq_0(mod, b, is_comm ? "get_committed_primitive_id" : "get_candidate_primitive_id", mod.ty_i32(), q);
    emit_buf_store(mod, b, ctx, 0u, mod.c_i32(64), prim, 4u);
  }
  if (mask & P_VK_RT_CTX_NEED_GEOM_ID) {
    emit_buf_store(mod, b, ctx, 0u, mod.c_i32(68), geom, 4u);
  }
  if (mask & P_VK_RT_CTX_NEED_INST_ID) {
    ValueId inst = call_rq_0(mod, b, is_comm ? "get_committed_instance_id" : "get_candidate_instance_id", mod.ty_i32(), q);
    emit_buf_store(mod, b, ctx, 0u, mod.c_i32(72), inst, 4u);
  }
  if (mask & P_VK_RT_CTX_NEED_CUSTOM_IDX) {
    emit_buf_store(mod, b, ctx, 0u, mod.c_i32(76), dids.custom_idx, 4u);
  }
  if (mask & P_VK_RT_CTX_NEED_OBJ_RAY) {
    ValueId oo = call_rq_0(mod, b, is_comm ? "get_committed_ray_origin" : "get_candidate_ray_origin", mod.ty_f3(), q, true);
    ValueId od = call_rq_0(mod, b, is_comm ? "get_committed_ray_direction" : "get_candidate_ray_direction", mod.ty_f3(), q, true);
    store_v3_packed(mod, b, ctx, 80, oo);
    store_v3_packed(mod, b, ctx, 96, od);
  }
  if (mask & (P_VK_RT_CTX_NEED_OBJ_TO_WORLD | P_VK_RT_CTX_NEED_WORLD_TO_OBJ)) {
    TypeId m4x3 = mod.ty_struct({mod.ty_f3(), mod.ty_f3(), mod.ty_f3(), mod.ty_f3()}, false);
    if (mask & P_VK_RT_CTX_NEED_OBJ_TO_WORLD) {
      ValueId otw = call_rq_0(mod, b, is_comm ? "get_committed_object_to_world_transform" : "get_candidate_object_to_world_transform", m4x3, q);
      for (uint32_t col = 0u; col < 4u; col++) {
        store_v3_packed(mod, b, ctx, 128 + (int32_t)(col * 16u), b.extract_val(otw, col));
      }
    }
    if (mask & P_VK_RT_CTX_NEED_WORLD_TO_OBJ) {
      ValueId wto = call_rq_0(mod, b, is_comm ? "get_committed_world_to_object_transform" : "get_candidate_world_to_object_transform", m4x3, q);
      for (uint32_t col = 0u; col < 4u; col++) {
        store_v3_packed(mod, b, ctx, 192 + (int32_t)(col * 16u), b.extract_val(wto, col));
      }
    }
  }
}

void emit_trace_tri_hit_attrs(LowerCtx &c, ValueId q, ValueId child_ctx, bool is_comm, int32_t bary_off) {
  Module &mod = c.mod;
  Builder &b  = *c.b_ptr;
  const uint32_t mask = rt_eff_ctx_mask(c);
  if (mask & P_VK_RT_CTX_NEED_HIT_KIND) {
    ValueId ff = call_rq_0(mod, b, is_comm ? "is_committed_triangle_front_facing" : "is_candidate_triangle_front_facing", mod.ty_i1(), q);
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(28), b.select(ff, mod.c_i32(0xFE), mod.c_i32(0xFF)), 4u);
  }
  if (mask & P_VK_RT_CTX_NEED_BARY) {
    ValueId bary = call_rq_0(mod, b, is_comm ? "get_committed_triangle_barycentric_coord" : "get_candidate_triangle_barycentric_coord", mod.ty_f2(), q, true);
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(bary_off), bary, 8u);
  }
  if (mask & P_VK_RT_CTX_NEED_PRIM_DATA) {
    ValueId pdata = call_rq_0(mod, b, is_comm ? "get_committed_primitive_data" : "get_candidate_primitive_data", mod.ty_ptr(mod.ty_i8(), 1u), q);
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(344), b.cast(Op::PtrToInt, pdata, mod.ty_i64()), 8u);
  }
}

ValueId emit_bary_on_edge(Module &mod, Builder &b, ValueId bary) {
  ValueId u   = b.extract_elt(bary, 0u);
  ValueId v   = b.extract_elt(bary, 1u);
  ValueId w   = b.binop(Op::FSub, b.binop(Op::FSub, mod.c_float(1.0f), u), v);
  ValueId msk = mod.c_i32(0x7FFFFFFF);
  ValueId au  = b.cast(Op::BitCast, b.binop(Op::And, b.cast(Op::BitCast, u, mod.ty_i32()), msk), mod.ty_float());
  ValueId av  = b.cast(Op::BitCast, b.binop(Op::And, b.cast(Op::BitCast, v, mod.ty_i32()), msk), mod.ty_float());
  ValueId aw  = b.cast(Op::BitCast, b.binop(Op::And, b.cast(Op::BitCast, w, mod.ty_i32()), msk), mod.ty_float());
  ValueId eps = mod.c_float(1e-6f);
  return b.binop(Op::Or, b.fcmp(FCmpPred::OLe, au, eps),
                 b.binop(Op::Or, b.fcmp(FCmpPred::OLe, av, eps), b.fcmp(FCmpPred::OLe, aw, eps)));
}

/* Filters Apple Silicon's non-tie-broken duplicate candidate on a shared triangle edge/vertex
 * once an adjacent triangle on that exact edge has already been committed. Both hits must lie
 * strictly on a triangle edge (<= 1e-6) and within 256 ULPs (~3e-5 relative, covering steep
 * subdivided sliver triangles along shared edges without merging distinct interior/offset hits). */
ValueId emit_is_dup_shared_edge_tri(Module &mod, Builder &b, ValueId q) {
  ValueId cty_comm = call_rq_0(mod, b, "get_committed_intersection_type", mod.ty_i32(), q);
  ValueId has_comm = b.icmp(ICmpPred::Eq, cty_comm, mod.c_i32(1));
  BlockId entry_bb = b.current_block(), chk_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(has_comm, chk_bb, dn_bb);

  b.set_block(chk_bb);
  ValueId tc   = call_rq_0(mod, b, "get_committed_distance", mod.ty_float(), q, true);
  ValueId tk   = call_rq_0(mod, b, "get_candidate_triangle_distance", mod.ty_float(), q, true);
  ValueId uc   = b.cast(Op::BitCast, tc, mod.ty_i32());
  ValueId uk   = b.cast(Op::BitCast, tk, mod.ty_i32());
  ValueId du   = b.select(b.icmp(ICmpPred::UGt, uc, uk), b.binop(Op::Sub, uc, uk), b.binop(Op::Sub, uk, uc));
  ValueId near = b.icmp(ICmpPred::ULe, du, mod.c_i32(256));
  ValueId bc   = call_rq_0(mod, b, "get_committed_triangle_barycentric_coord", mod.ty_f2(), q, true);
  ValueId bk   = call_rq_0(mod, b, "get_candidate_triangle_barycentric_coord", mod.ty_f2(), q, true);
  ValueId dup  = b.binop(Op::And, near,
                         b.binop(Op::And, emit_bary_on_edge(mod, b, bc), emit_bary_on_edge(mod, b, bk)));
  b.br(dn_bb);

  b.set_block(dn_bb);
  return b.phi(mod.ty_i1(), {{mod.c_i1(false), entry_bb}, {dup, chk_bb}});
}

bool emit_trace_cand_tri(LowerCtx &c, ValueId q, ValueId child_ctx, ValueId rt_env,
                         ValueId pl_ptr, ValueId sbt_off, ValueId sbt_str, ValueId eff_rf) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId term_first = b.icmp(ICmpPred::Ne, b.binop(Op::And, eff_rf, mod.c_i32(4)), mod.c_i32(0));
  if ((c.opts.rt_pipe_hints & P_VK_RT_PIPE_HINT_NO_RAHIT) != 0u) {
    call_rq_0(mod, b, "commit_triangle_intersection", mod.ty_void(), q);
    BlockId abr_bb = b.new_block(), dn_bb = b.new_block();
    b.cond_br(term_first, abr_bb, dn_bb);
    b.set_block(abr_bb);
    call_rq_0(mod, b, "abort", mod.ty_void(), q);
    b.br(dn_bb);
    b.set_block(dn_bb);
    return true;
  }

  BlockId go_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(emit_is_dup_shared_edge_tri(mod, b, q), dn_bb, go_bb);

  b.set_block(go_bb);
  ValueId geom = call_rq_0(mod, b, "get_candidate_geometry_id", mod.ty_i32(), q);
  ValueId uid  = call_rq_0(mod, b, "get_candidate_user_instance_id", mod.ty_i32(), q);
  DecodedRtInstIds dids = decode_rt_inst_ids(c, uid);
  ValueId hidx = b.binop(Op::Add, b.binop(Op::Add, sbt_off, b.binop(Op::Mul, sbt_str, geom)), dids.sbt_off);
  SbtLookupResult lk = emit_sbt_lookup(mod, b, rt_env, 128, 152, hidx, 16);

  BlockId run_bb = b.new_block(), acc_bb = b.new_block(), abr_bb = b.new_block();
  b.cond_br(lk.ok, run_bb, acc_bb);

  b.set_block(run_bb);
  const uint32_t mask = rt_eff_ctx_mask(c);
  populate_rt_ctx_query(c, child_ctx, q, false, geom, dids);
  emit_trace_tri_hit_attrs(c, q, child_ctx, false, 256);
  if (mask & P_VK_RT_CTX_NEED_RAY_TMAX) {
    ValueId ct = call_rq_0(mod, b, "get_candidate_triangle_distance", mod.ty_float(), q, true);
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(60), ct, 4u);
  }
  emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(112), mod.c_i32(0), 4u);
  if (mask & P_VK_RT_CTX_NEED_SBT_REC) {
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(320), lk.rec_ptr64, 8u);
  }
  if (!emit_rt_stage_dispatch(c, rt_env, lk.vft_idx, pl_ptr, child_ctx, BS_SMELTER_STAGE_RAHIT)) return false;
  ValueId st = emit_buf_load(mod, b, child_ctx, 0u, mod.c_i32(112), mod.ty_i32(), 4u);
  BlockId ah_acc = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, st, mod.c_i32(1)), dn_bb, ah_acc);

  b.set_block(ah_acc);
  call_rq_0(mod, b, "commit_triangle_intersection", mod.ty_void(), q);
  b.cond_br(b.binop(Op::Or, b.icmp(ICmpPred::Eq, st, mod.c_i32(2)), term_first), abr_bb, dn_bb);

  b.set_block(acc_bb);
  call_rq_0(mod, b, "commit_triangle_intersection", mod.ty_void(), q);
  b.cond_br(term_first, abr_bb, dn_bb);

  b.set_block(abr_bb);
  call_rq_0(mod, b, "abort", mod.ty_void(), q);
  b.br(dn_bb);

  b.set_block(dn_bb);
  return true;
}

bool emit_trace_cand_aabb(LowerCtx &c, ValueId q, ValueId child_ctx, ValueId rt_env,
                          ValueId pl_ptr, ValueId sbt_off, ValueId sbt_str, ValueId eff_rf, ValueId tmax) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  BlockId chk_bb = b.new_block(), run_bb = b.new_block(), dn_bb = b.new_block();
  ValueId skip_aabb = b.icmp(ICmpPred::Ne, b.binop(Op::And, eff_rf, mod.c_i32(0x200)), mod.c_i32(0));
  b.cond_br(skip_aabb, dn_bb, chk_bb);

  b.set_block(chk_bb);
  ValueId geom = call_rq_0(mod, b, "get_candidate_geometry_id", mod.ty_i32(), q);
  ValueId uid  = call_rq_0(mod, b, "get_candidate_user_instance_id", mod.ty_i32(), q);
  DecodedRtInstIds dids = decode_rt_inst_ids(c, uid);
  ValueId hidx = b.binop(Op::Add, b.binop(Op::Add, sbt_off, b.binop(Op::Mul, sbt_str, geom)), dids.sbt_off);
  SbtLookupResult lk = emit_sbt_lookup(mod, b, rt_env, 128, 152, hidx, 20);
  b.cond_br(lk.ok, run_bb, dn_bb);

  b.set_block(run_bb);
  populate_rt_ctx_query(c, child_ctx, q, false, geom, dids);
  ValueId cty    = call_rq_0(mod, b, "get_committed_intersection_type", mod.ty_i32(), q);
  ValueId ct     = b.select(b.icmp(ICmpPred::Eq, cty, mod.c_i32(0)), tmax,
                            call_rq_0(mod, b, "get_committed_distance", mod.ty_float(), q, true));
  ValueId non_op = call_rq_0(mod, b, "is_candidate_non_opaque_bounding_box", mod.ty_i1(), q);
  ValueId f_op   = b.icmp(ICmpPred::Ne, b.binop(Op::And, eff_rf, mod.c_i32(1)), mod.c_i32(0));
  ValueId f_nop  = b.icmp(ICmpPred::Ne, b.binop(Op::And, eff_rf, mod.c_i32(2)), mod.c_i32(0));
  ValueId is_op  = b.select(f_op, mod.c_i32(1), b.select(f_nop, mod.c_i32(0), b.select(non_op, mod.c_i32(0), mod.c_i32(1))));
  ValueId ep     = b.cast(Op::IntToPtr, b.binop(Op::Sub, lk.rec_ptr64, mod.c_i64(32)), mod.ty_ptr(mod.ty_i8(), 1u));
  ValueId ah_vi  = emit_buf_load(mod, b, ep, 1u, mod.c_i32(16), mod.ty_i32(), 4u);

  emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(60),  ct, 4u);
  emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(116), ah_vi, 4u);
  emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(120), is_op, 4u);
  emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(124), mod.c_i32(0), 4u);
  if (rt_eff_ctx_mask(c) & P_VK_RT_CTX_NEED_SBT_REC) {
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(320), lk.rec_ptr64, 8u);
  }
  if (!c.rt_inline_call_fn) emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(328), q, 8u);
  if (!emit_rt_stage_dispatch(c, rt_env, lk.vft_idx, pl_ptr, child_ctx, BS_SMELTER_STAGE_RINT, q)) return false;
  b.br(dn_bb);

  b.set_block(dn_bb);
  return true;
}

bool emit_trace_committed_hit(LowerCtx &c, ValueId q, ValueId comm_ty, ValueId child_ctx,
                              ValueId rt_env, ValueId pl_ptr, ValueId sbt_off, ValueId sbt_str, ValueId eff_rf) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  const uint32_t mask = rt_eff_ctx_mask(c);
  const bool no_rint = (c.opts.rt_pipe_hints & P_VK_RT_PIPE_HINT_NO_RINT) != 0u;
  BlockId chk_bb = b.new_block(), run_bb = b.new_block(), dn_bb = b.new_block();
  ValueId skip_ch = b.icmp(ICmpPred::Ne, b.binop(Op::And, eff_rf, mod.c_i32(8)), mod.c_i32(0));
  b.cond_br(skip_ch, dn_bb, chk_bb);

  b.set_block(chk_bb);
  ValueId geom = call_rq_0(mod, b, "get_committed_geometry_id", mod.ty_i32(), q);
  ValueId uid  = call_rq_0(mod, b, "get_committed_user_instance_id", mod.ty_i32(), q);
  DecodedRtInstIds dids = decode_rt_inst_ids(c, uid);
  ValueId hidx = b.binop(Op::Add, b.binop(Op::Add, sbt_off, b.binop(Op::Mul, sbt_str, geom)), dids.sbt_off);
  SbtLookupResult lk = emit_sbt_lookup(mod, b, rt_env, 128, 152, hidx, 12);
  b.cond_br(lk.ok, run_bb, dn_bb);

  b.set_block(run_bb);
  populate_rt_ctx_query(c, child_ctx, q, true, geom, dids);
  if (mask & P_VK_RT_CTX_NEED_RAY_TMAX) {
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(60),
                   call_rq_0(mod, b, "get_committed_distance", mod.ty_float(), q, true), 4u);
  }
  if (mask & P_VK_RT_CTX_NEED_SBT_REC) {
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(320), lk.rec_ptr64, 8u);
  }
  if (no_rint) {
    emit_trace_tri_hit_attrs(c, q, child_ctx, true, 288);
    if (!emit_rt_stage_dispatch(c, rt_env, lk.vft_idx, pl_ptr, child_ctx, BS_SMELTER_STAGE_RCHIT)) return false;
    b.br(dn_bb);
    b.set_block(dn_bb);
    return true;
  }

  BlockId tri_bb = b.new_block(), prc_bb = b.new_block(), call_bb = b.new_block();
  b.cond_br(b.icmp(ICmpPred::Eq, comm_ty, mod.c_i32(1)), tri_bb, prc_bb);

  b.set_block(tri_bb);
  emit_trace_tri_hit_attrs(c, q, child_ctx, true, 288);
  b.br(call_bb);

  b.set_block(prc_bb);
  if (mask & P_VK_RT_CTX_NEED_HIT_KIND) {
    ValueId chk = emit_buf_load(mod, b, child_ctx, 0u, mod.c_i32(336), mod.ty_i32(), 4u);
    emit_buf_store(mod, b, child_ctx, 0u, mod.c_i32(28), chk, 4u);
  }
  b.br(call_bb);

  b.set_block(call_bb);
  if (!emit_rt_stage_dispatch(c, rt_env, lk.vft_idx, pl_ptr, child_ctx, BS_SMELTER_STAGE_RCHIT)) return false;
  b.br(dn_bb);

  b.set_block(dn_bb);
  return true;
}

ValueId emit_is_null_tlas(Module &mod, Builder &b, ValueId tlas) {
  FuncId fn = mod.declare_func("air.is_null_instance_acceleration_structure",
                               mod.ty_i1(), {mod.ty_tlas_ptr()});
  return b.call(fn, {tlas}, false);
}

void emit_rq_reset(Module &mod, Builder &b, ValueId q, ValueId ro, ValueId rd,
                   ValueId tmin, ValueId tmax, ValueId tlas, ValueId cm, ValueId rf) {
  DecodedRayFlags df = decode_vulkan_ray_flags(mod, b, rf);
  TypeId i32 = mod.ty_i32(), i1 = mod.ty_i1(), f32 = mod.ty_float(), f3 = mod.ty_f3();
  /* Vulkan traces closed [tmin, tmax] (including tmin==tmax==0 inside AABBs); Metal treats
   * min_distance == max_distance as empty, so nudge equal non-negative tmax by 1 normal float step. */
  ValueId eq_nn = b.binop(Op::And, b.fcmp(FCmpPred::OEq, tmin, tmax), b.fcmp(FCmpPred::OGe, tmax, mod.c_float(0.0f)));
  ValueId tbits = b.cast(Op::BitCast, tmax, i32);
  ValueId nbits = b.select(b.icmp(ICmpPred::SLt, tbits, mod.c_i32(0x00800000)),
                           mod.c_i32(0x00800000), b.binop(Op::Add, tbits, mod.c_i32(1)));
  ValueId mtmax = b.select(eq_nn, b.cast(Op::BitCast, nbits, f32), tmax);
  FuncId rfn = mod.declare_func(bs_mem::Str("air.reset_intersection_query") + kRqSuf, mod.ty_void(),
                                {mod.ty_ray_query_ptr(), f3, f3, f32, f32, mod.ty_tlas_ptr(),
                                 i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1});
  b.call(rfn, {q, ro, rd, tmin, mtmax, tlas, cm, mod.c_i32(0), df.tri_cull, df.geom_cull,
               df.op_cull, df.forced_op, mod.c_i32(3), mod.c_i32(-1), mod.c_i32(-1),
               mod.c_i32(0), mod.c_i1(false), df.accept_any}, false);
}

bool lower_trace_ray_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  ValueId pctx = rt_get_ctx(c);
  if (len < 12u || !pctx.valid() || c.rt_res_param == UINT32_MAX) return false;
  for (uint32_t k = 1u; k <= 11u; k++) {
    uint32_t wid = self.words[pos + k];
    if (wid >= self.id_bound || !c.vals[wid].valid) return false;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  ValueId pl_ptr = vals[self.words[pos + 11u]].base_ptr_val;
  if (!pl_ptr.valid()) return false;

  ValueId rt_env = b.param(c.rt_res_param);
  ValueId ctx = ensure_rt_ctx(c), q = ensure_rt_trace_rq(c);
  ValueId tlas   = vals[self.words[pos + 1u]].v;
  ValueId raw_rf = vals[self.words[pos + 2u]].v;
  ValueId pf     = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(172), mod.ty_i32(), 4u);
  ValueId rf     = b.binop(Op::Or, raw_rf, b.binop(Op::And, pf, mod.c_i32(0x300)));
  ValueId cm     = b.binop(Op::And, vals[self.words[pos + 3u]].v, mod.c_i32(0xFF));
  ValueId soff = b.binop(Op::And, vals[self.words[pos + 4u]].v, mod.c_i32(0xF));
  ValueId sstr = b.binop(Op::And, vals[self.words[pos + 5u]].v, mod.c_i32(0xF));
  ValueId midx = b.binop(Op::And, vals[self.words[pos + 6u]].v, mod.c_i32(0xFFFF));
  ValueId ro   = vals[self.words[pos + 7u]].v, tmin = vals[self.words[pos + 8u]].v;
  ValueId rd   = vals[self.words[pos + 9u]].v, tmax = vals[self.words[pos + 10u]].v;

  const uint32_t hints = c.opts.rt_pipe_hints;
  const bool no_rint       = (hints & P_VK_RT_PIPE_HINT_NO_RINT) != 0u;
  const bool no_aabb       = no_rint && ((hints & P_VK_RT_PIPE_HINT_NO_AABB_GEOM) != 0u);
  const bool no_live_rmiss = (hints & P_VK_RT_PIPE_HINT_NO_LIVE_RMISS) != 0u;

  store_v3_packed(mod, b, ctx, 0,  load_v3_packed(mod, b, pctx, 0,  mod.ty_i32(), mod.ty_i3()));
  /* IncomingRayFlagsKHR reflects the OpTraceRayKHR rayFlags operand, excluding pipeline skip flags. */
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(12), raw_rf, 4u);
  store_v3_packed(mod, b, ctx, 16, load_v3_packed(mod, b, pctx, 16, mod.ty_i32(), mod.ty_i3()));
  store_v3_packed(mod, b, ctx, 32, ro);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(44), tmin, 4u);
  store_v3_packed(mod, b, ctx, 48, rd);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(92), cm, 4u);

  BlockId go_bb = b.new_block(), lp_bb = b.new_block(), tri_bb = b.new_block();
  BlockId post_bb = b.new_block(), hit_bb = b.new_block(), cont_bb = b.new_block();
  BlockId miss_bb = no_live_rmiss ? cont_bb : b.new_block();
  if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) != 0u) b.cond_br(emit_is_null_tlas(mod, b, tlas), miss_bb, go_bb);
  else b.br(go_bb);
  b.set_block(go_bb);
  emit_rq_reset(mod, b, q, ro, rd, tmin, tmax, tlas, cm, rf);
  b.br(lp_bb);

  if (no_aabb) {
    b.set_block(lp_bb);
    b.cond_br(call_rq_0(mod, b, "next", mod.ty_i1(), q), tri_bb, post_bb);
  } else {
    BlockId cand_bb = b.new_block();
    BlockId aabb_bb = no_rint ? lp_bb : b.new_block();
    b.set_block(lp_bb);
    b.cond_br(call_rq_0(mod, b, "next", mod.ty_i1(), q), cand_bb, post_bb);

    b.set_block(cand_bb);
    ValueId cty = call_rq_0(mod, b, "get_candidate_intersection_type", mod.ty_i32(), q);
    b.cond_br(b.icmp(ICmpPred::Eq, cty, mod.c_i32(1)), tri_bb, aabb_bb);

    if (!no_rint) {
      b.set_block(aabb_bb);
      if (!emit_trace_cand_aabb(c, q, ctx, rt_env, pl_ptr, soff, sstr, rf, tmax)) return false;
      b.br(lp_bb);
    }
  }

  b.set_block(tri_bb);
  if (!emit_trace_cand_tri(c, q, ctx, rt_env, pl_ptr, soff, sstr, rf)) return false;
  b.br(lp_bb);

  b.set_block(post_bb);
  ValueId comm_ty = call_rq_0(mod, b, "get_committed_intersection_type", mod.ty_i32(), q);
  b.cond_br(b.icmp(ICmpPred::Ne, comm_ty, mod.c_i32(0)), hit_bb, miss_bb);

  b.set_block(hit_bb);
  if (!emit_trace_committed_hit(c, q, comm_ty, ctx, rt_env, pl_ptr, soff, sstr, rf)) return false;
  b.br(cont_bb);

  if (!no_live_rmiss) {
    const uint32_t mask = rt_eff_ctx_mask(c);
    BlockId miss_go = b.new_block();
    b.set_block(miss_bb);
    SbtLookupResult mlk = emit_sbt_lookup(mod, b, rt_env, 120, 144, midx, 24);
    b.cond_br(mlk.ok, miss_go, cont_bb);

    b.set_block(miss_go);
    if (mask & P_VK_RT_CTX_NEED_RAY_TMAX) {
      emit_buf_store(mod, b, ctx, 0u, mod.c_i32(60), tmax, 4u);
    }
    if (mask & P_VK_RT_CTX_NEED_SBT_REC) {
      emit_buf_store(mod, b, ctx, 0u, mod.c_i32(320), mlk.rec_ptr64, 8u);
    }
    if (!emit_rt_stage_dispatch(c, rt_env, mlk.vft_idx, pl_ptr, ctx, BS_SMELTER_STAGE_RMISS)) return false;
    b.br(cont_bb);
  }

  b.set_block(cont_bb);
  c.cur_bb = cont_bb;
  return true;
}

bool lower_exec_callable_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  ValueId pctx = rt_get_ctx(c);
  if (len < 3u || !pctx.valid() || c.rt_res_param == UINT32_MAX || c.rt_inline_call_fn) return false;
  uint32_t idx_id = self.words[pos + 1u], cd_id = self.words[pos + 2u];
  if (idx_id >= self.id_bound || cd_id >= self.id_bound || !c.vals[idx_id].valid || !c.vals[cd_id].valid) return false;
  ValueId cd_ptr = c.vals[cd_id].base_ptr_val;
  if (!cd_ptr.valid()) return false;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId rt_env = b.param(c.rt_res_param);
  SbtLookupResult lk = emit_sbt_lookup(mod, b, rt_env, 136, 160, c.vals[idx_id].v, 24);
  BlockId go_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(lk.ok, go_bb, dn_bb);

  b.set_block(go_bb);
  ValueId ctx = ensure_rt_ctx(c);
  store_v3_packed(mod, b, ctx, 0,  load_v3_packed(mod, b, pctx, 0,  mod.ty_i32(), mod.ty_i3()));
  store_v3_packed(mod, b, ctx, 16, load_v3_packed(mod, b, pctx, 16, mod.ty_i32(), mod.ty_i3()));
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(320), lk.rec_ptr64, 8u);
  emit_vft_call_from_env(mod, b, rt_env, lk.vft_idx, cd_ptr, ctx);
  b.br(dn_bb);

  b.set_block(dn_bb);
  c.cur_bb = dn_bb;
  return true;
}

bool lower_report_isect_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  ValueId ctx = rt_get_ctx(c), pl = rt_get_pl(c);
  if (len < 5u || c.opts.stage != BS_SMELTER_STAGE_RINT ||
      !ctx.valid() || c.rt_res_param == UINT32_MAX || !pl.valid()) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u];
  uint32_t t_id = self.words[pos + 3u], hk_id = self.words[pos + 4u];
  if (rid >= self.id_bound || t_id >= self.id_bound || hk_id >= self.id_bound ||
      !c.vals[t_id].valid || !c.vals[t_id].v.valid() || !c.vals[hk_id].valid || !c.vals[hk_id].v.valid()) return false;

  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId rt_env = b.param(c.rt_res_param);
  ValueId hit_t = c.vals[t_id].v, hit_k = c.vals[hk_id].v;
  ValueId res_al = b.alloca_entry(mod.ty_i1(), 1u);
  b.store(res_al, mod.c_i1(false), 1u);

  ValueId tmin    = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(44), mod.ty_float(), 4u);
  ValueId prev_tm = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(60), mod.ty_float(), 4u);
  ValueId prev_hk = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(28), mod.ty_i32(), 4u);
  ValueId in_rng  = b.binop(Op::And, b.fcmp(FCmpPred::OGe, hit_t, tmin), b.fcmp(FCmpPred::OLe, hit_t, prev_tm));

  BlockId try_bb = b.new_block(), ah_bb = b.new_block(), ign_bb = b.new_block();
  BlockId com_bb = b.new_block(), term_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(in_rng, try_bb, dn_bb);

  b.set_block(try_bb);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(60),  hit_t, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(28),  hit_k, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(112), mod.c_i32(0), 4u);
  ValueId cand_op = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(120), mod.ty_i32(), 4u);
  ValueId ah_vi   = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(116), mod.ty_i32(), 4u);
  ValueId vcnt    = emit_buf_load(mod, b, rt_env, 2u, mod.c_i32(168), mod.ty_i32(), 4u);
  ValueId run_ah  = b.binop(Op::And, b.icmp(ICmpPred::Eq, cand_op, mod.c_i32(0)), b.icmp(ICmpPred::ULt, ah_vi, vcnt));
  b.cond_br(run_ah, ah_bb, com_bb);

  b.set_block(ah_bb);
  if (!emit_rt_stage_dispatch(c, rt_env, ah_vi, pl, ctx, BS_SMELTER_STAGE_RAHIT)) return false;
  ValueId st = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(112), mod.ty_i32(), 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(124),
                 b.select(b.icmp(ICmpPred::Eq, st, mod.c_i32(2)), mod.c_i32(1), mod.c_i32(0)), 4u);
  b.cond_br(b.icmp(ICmpPred::Eq, st, mod.c_i32(1)), ign_bb, com_bb);

  b.set_block(ign_bb);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(60), prev_tm, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(28), prev_hk, 4u);
  b.br(dn_bb);

  b.set_block(com_bb);
  ValueId q = c.rt_parent_rq.valid()
                  ? c.rt_parent_rq
                  : emit_buf_load(mod, b, ctx, 0u, mod.c_i32(328), mod.ty_ray_query_ptr(), 8u);
  FuncId cfn = mod.declare_func(bs_mem::Str("air.commit_bounding_box_intersection_intersection_query") + kRqSuf,
                                mod.ty_void(), {mod.ty_ray_query_ptr(), mod.ty_float()});
  b.call(cfn, {q, hit_t}, false);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(288), emit_buf_load(mod, b, ctx, 0u, mod.c_i32(256), mod.ty_i4(), 16u), 16u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(304), emit_buf_load(mod, b, ctx, 0u, mod.c_i32(272), mod.ty_i4(), 16u), 16u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(336), hit_k, 4u);
  b.store(res_al, mod.c_i1(true), 1u);
  ValueId rf   = emit_buf_load(mod, b, ctx, 0u, mod.c_i32(12), mod.ty_i32(), 4u);
  ValueId term = b.binop(Op::Or,
                         b.icmp(ICmpPred::Ne, emit_buf_load(mod, b, ctx, 0u, mod.c_i32(124), mod.ty_i32(), 4u), mod.c_i32(0)),
                         b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(4)), mod.c_i32(0)));
  b.cond_br(term, term_bb, dn_bb);

  b.set_block(term_bb);
  call_rq_0(mod, b, "abort", mod.ty_void(), q);
  self.emit_dealloc_ray_queries(c);
  if (c.embed_mode && c.embed_ret_bb.valid()) {
    b.br(c.embed_ret_bb);
    c.add_edge(term_bb, c.embed_ret_bb);
  } else {
    b.ret_void();
  }

  b.set_block(dn_bb);
  c.cur_bb = dn_bb;
  c.vals[rid] = MVal::scalar(rtid, b.load(res_al, 1u));
  return true;
}

/* Dispatch a candidate (inter == 0) vs committed (inter == 1) query, supporting dynamic inter as well. */
ValueId call_rq_cand_or_comm(Module &mod, Builder &b, const SpvLowerer &self, const LowerCtx &c,
                             uint32_t inter_id, ValueId q,
                             const char *cand_base, const char *comm_base,
                             TypeId ret_ty, bool fast = false) {
  if (inter_id < self.id_bound && self.consts[inter_id].valid) {
    bool is_comm = (self.consts[inter_id].raw_u32 != 0u);
    return call_rq_0(mod, b, is_comm ? comm_base : cand_base, ret_ty, q, fast);
  }
  ValueId iv = (inter_id < self.id_bound && c.vals[inter_id].valid) ? c.vals[inter_id].v : mod.c_i32(1);
  ValueId is_comm = b.icmp(ICmpPred::Ne, iv, mod.c_i32(0));
  ValueId v_cand = call_rq_0(mod, b, cand_base, ret_ty, q, fast);
  ValueId v_comm = call_rq_0(mod, b, comm_base, ret_ty, q, fast);
  return b.select(is_comm, v_comm, v_cand);
}

ValueId load_rq_agg_slot(Module &mod, Builder &b, const bs_mem::Vec<ValueId> &slots,
                         const MVal &mv, uint32_t align) {
  if (mv.local_leaf_off >= slots.size() || !slots[mv.local_leaf_off].valid()) return {};
  ValueId ev = b.load(slots[mv.local_leaf_off], align);
  if (mv.local_arr_idx.valid() && mv.local_dyn_count > 0u) {
    ValueId iv = b.coerce_to_i32(mv.local_arr_idx);
    TypeId want_pty = mod.value_type(slots[mv.local_leaf_off]);
    for (uint32_t k = 1u; k < mv.local_dyn_count; k++) {
      uint32_t step = k * mv.local_dyn_stride;
      uint32_t si = mv.local_leaf_off + step;
      if (si >= slots.size() || !slots[si].valid() || mod.value_type(slots[si]) != want_pty) continue;
      ev = b.select(b.icmp(ICmpPred::Eq, iv, mod.c_i32((int32_t)step)), b.load(slots[si], align), ev);
    }
  }
  return ev;
}

ValueId resolve_rq_handle(const SpvLowerer &self, LowerCtx &c, uint32_t rq_id) {
  if (rq_id >= self.id_bound || !c.vals[rq_id].valid) return {};
  const MVal &mv = c.vals[rq_id];
  if (mv.local_agg_id != UINT32_MAX && mv.local_agg_id < c.agg_allocas.size()) {
    return load_rq_agg_slot(c.mod, *c.b_ptr, c.agg_allocas[mv.local_agg_id], mv, 8u);
  }
  if (mv.base_ptr_val.valid()) return mv.base_ptr_val;
  if (mv.v.valid()) return mv.v;
  return {};
}

void store_rq_flags(LowerCtx &c, uint32_t rq_id, ValueId q, ValueId rf) {
  Builder &b = *c.b_ptr;
  const MVal &mv = c.vals[rq_id];
  if (mv.local_agg_id != UINT32_MAX) {
    auto ait = c.rq_flags_agg.find(mv.local_agg_id);
    if (ait == c.rq_flags_agg.end()) return;
    const auto &slots = ait->second;
    if (mv.local_arr_idx.valid() && mv.local_dyn_count > 0u) {
      ValueId iv = b.coerce_to_i32(mv.local_arr_idx);
      for (uint32_t k = 0u; k < mv.local_dyn_count; k++) {
        uint32_t step = k * mv.local_dyn_stride;
        uint32_t si = mv.local_leaf_off + step;
        if (si >= slots.size() || !slots[si].valid()) continue;
        ValueId old_v = b.load(slots[si], 4u);
        b.store(slots[si], b.select(b.icmp(ICmpPred::Eq, iv, c.mod.c_i32((int32_t)step)), rf, old_v), 4u);
      }
    } else if (mv.local_leaf_off < slots.size() && slots[mv.local_leaf_off].valid()) {
      b.store(slots[mv.local_leaf_off], rf, 4u);
    }
    return;
  }
  auto fit = c.rq_flags_alloca.find(q.id);
  if (fit != c.rq_flags_alloca.end()) b.store(fit->second, rf, 4u);
}

ValueId load_rq_flags(LowerCtx &c, uint32_t rq_id, ValueId q) {
  Builder &b = *c.b_ptr;
  const MVal &mv = c.vals[rq_id];
  if (mv.local_agg_id != UINT32_MAX) {
    auto ait = c.rq_flags_agg.find(mv.local_agg_id);
    if (ait == c.rq_flags_agg.end()) return c.mod.c_i32(0);
    ValueId r = load_rq_agg_slot(c.mod, b, ait->second, mv, 4u);
    return r.valid() ? r : c.mod.c_i32(0);
  }
  auto fit = c.rq_flags_alloca.find(q.id);
  return (fit != c.rq_flags_alloca.end()) ? b.load(fit->second, 4u) : c.mod.c_i32(0);
}

void emit_rq_init_checked(LowerCtx &c, uint32_t rq_id, ValueId q, ValueId ro, ValueId rd,
                          ValueId tmin, ValueId tmax, ValueId tlas, ValueId cm, ValueId rf) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) == 0u) {
    store_rq_flags(c, rq_id, q, rf);
    emit_rq_reset(mod, b, q, ro, rd, tmin, tmax, tlas, cm, rf);
    return;
  }
  ValueId is_null = emit_is_null_tlas(mod, b, tlas);
  ValueId eff_rf  = b.binop(Op::Or, b.binop(Op::And, rf, mod.c_i32(0x7FFFFFFF)),
                            b.select(is_null, mod.c_i32((int32_t)0x80000000u), mod.c_i32(0)));
  store_rq_flags(c, rq_id, q, eff_rf);
  BlockId from_bb = b.current_block(), ok_bb = b.new_block(), mg_bb = b.new_block();
  b.cond_br(is_null, mg_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  emit_rq_reset(mod, b, q, ro, rd, tmin, tmax, tlas, cm, rf);
  b.br(mg_bb);
  c.add_edge(ok_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
}

ValueId emit_rq_isect_type(const SpvLowerer &self, LowerCtx &c, uint32_t rq_id, ValueId q, uint32_t inter_id) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto emit_inner = [&]() -> ValueId {
    if (inter_id < self.id_bound && self.consts[inter_id].valid) {
      if (self.consts[inter_id].raw_u32 != 0u) return call_rq_0(mod, b, "get_committed_intersection_type", mod.ty_i32(), q);
      ValueId raw = call_rq_0(mod, b, "get_candidate_intersection_type", mod.ty_i32(), q);
      return b.select(b.icmp(ICmpPred::Eq, raw, mod.c_i32(1)), mod.c_i32(0), mod.c_i32(1));
    }
    ValueId is_comm = b.icmp(ICmpPred::Ne, c.vals[inter_id].v, mod.c_i32(0));
    ValueId rc = call_rq_0(mod, b, "get_committed_intersection_type", mod.ty_i32(), q);
    ValueId raw = call_rq_0(mod, b, "get_candidate_intersection_type", mod.ty_i32(), q);
    ValueId rk = b.select(b.icmp(ICmpPred::Eq, raw, mod.c_i32(1)), mod.c_i32(0), mod.c_i32(1));
    return b.select(is_comm, rc, rk);
  };
  if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) == 0u) return emit_inner();
  ValueId is_null = b.icmp(ICmpPred::Ne, b.binop(Op::And, load_rq_flags(c, rq_id, q), mod.c_i32((int32_t)0x80000000u)), mod.c_i32(0));
  BlockId from_bb = b.current_block(), ok_bb = b.new_block(), mg_bb = b.new_block();
  b.cond_br(is_null, mg_bb, ok_bb);
  c.add_edge(from_bb, mg_bb);
  c.add_edge(from_bb, ok_bb);
  b.set_block(ok_bb);
  c.cur_bb = ok_bb;
  ValueId r = emit_inner();
  b.br(mg_bb);
  c.add_edge(ok_bb, mg_bb);
  b.set_block(mg_bb);
  c.cur_bb = mg_bb;
  return b.phi(mod.ty_i32(), {{mod.c_i32(0), from_bb}, {r, ok_bb}});
}

ValueId emit_rq_proceed(LowerCtx &c, ValueId q, uint32_t rq_id) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId rf        = load_rq_flags(c, rq_id, q);
  ValueId skip_aabb = b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32(0x200)), mod.c_i32(0));
  ValueId res_al    = b.alloca_entry(mod.ty_i1(), 1u);
  b.store(res_al, mod.c_i1(false), 1u);
  BlockId lp_bb = b.new_block(), chk_bb = b.new_block(), tri_bb = b.new_block(), aabb_bb = b.new_block();
  BlockId hit_bb = b.new_block(), dn_bb = b.new_block();
  if ((c.opts.robust_flags & BS_SMELTER_ROBUST_NULL_TEX) != 0u) {
    ValueId is_null = b.icmp(ICmpPred::Ne, b.binop(Op::And, rf, mod.c_i32((int32_t)0x80000000u)), mod.c_i32(0));
    b.cond_br(is_null, dn_bb, lp_bb);
  } else {
    b.br(lp_bb);
  }

  b.set_block(lp_bb);
  b.cond_br(call_rq_0(mod, b, "next", mod.ty_i1(), q), chk_bb, dn_bb);

  b.set_block(chk_bb);
  ValueId cty = call_rq_0(mod, b, "get_candidate_intersection_type", mod.ty_i32(), q);
  b.cond_br(b.icmp(ICmpPred::Eq, cty, mod.c_i32(1)), tri_bb, aabb_bb);

  b.set_block(tri_bb);
  b.cond_br(emit_is_dup_shared_edge_tri(mod, b, q), lp_bb, hit_bb);

  b.set_block(aabb_bb);
  b.cond_br(skip_aabb, lp_bb, hit_bb);

  b.set_block(hit_bb);
  b.store(res_al, mod.c_i1(true), 1u);
  b.br(dn_bb);

  b.set_block(dn_bb);
  c.cur_bb = dn_bb;
  return b.load(res_al, 1u);
}

bool lower_convert_u_to_as_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 4u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], src_id = self.words[pos + 3u];
  if (rid >= self.id_bound || src_id >= self.id_bound || !c.vals[src_id].valid || !c.vals[src_id].v.valid()) {
    return false;
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  ValueId v = c.vals[src_id].v;
  TypeId sty = mod.value_type(v);
  ValueId va64 = v;
  if (sty != mod.ty_i64()) {
    if (mod.types[sty.id].kind == TypeKind::Vector && mod.types[sty.id].bits_or_count == 2u) {
      va64 = b.cast(Op::BitCast, v, mod.ty_i64());
    } else {
      va64 = b.coerce_int(v, mod.ty_i64(), false);
    }
  }
  c.vals[rid] = MVal::scalar(rtid, b.cast(Op::IntToPtr, va64, mod.ty_tlas_ptr()));
  return true;
}

bool lower_ignore_or_term_ray_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t) {
  ValueId ctx = rt_get_ctx(c);
  if (c.opts.stage != BS_SMELTER_STAGE_RAHIT || !ctx.valid()) return false;
  uint32_t op = self.words[pos] & 0xFFFFu;
  int32_t st = (op == OpIgnoreIntersectionKHR) ? 1 : 2;
  emit_buf_store(c.mod, *c.b_ptr, ctx, 0u, c.mod.c_i32(112), c.mod.c_i32(st), 4u);
  self.emit_dealloc_ray_queries(c);
  if (c.embed_mode && c.embed_ret_bb.valid()) {
    c.b_ptr->br(c.embed_ret_bb);
    c.add_edge(c.cur_bb, c.embed_ret_bb);
  } else {
    c.b_ptr->ret_void();
  }
  c.bb_terminated = true;
  return true;
}

bool lower_rq_get_tri_vtx_pos_op(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len) {
  if (len < 5u) return false;
  uint32_t rtid = self.words[pos + 1u], rid = self.words[pos + 2u], inter_id = self.words[pos + 4u];
  ValueId q = resolve_rq_handle(self, c, self.words[pos + 3u]);
  if (rid >= self.id_bound || !q.valid()) return false;
  Module &mod = c.mod;
  Builder &b  = *c.b_ptr;
  TypeId i8p1 = mod.ty_ptr(mod.ty_i8(), 1u);
  ValueId p   = call_rq_cand_or_comm(mod, b, self, c, inter_id, q,
                                     "get_candidate_primitive_data",
                                     "get_committed_primitive_data", i8p1);
  ValueId ok  = b.icmp(ICmpPred::Ne, b.cast(Op::PtrToInt, p, mod.ty_i64()), mod.c_i64(0));
  BlockId ld_bb = b.new_block(), z_bb = b.new_block(), dn_bb = b.new_block();
  b.cond_br(ok, ld_bb, z_bb);

  b.set_block(ld_bb);
  ValueId v[3];
  for (uint32_t k = 0u; k < 3u; k++) {
    v[k] = load_v3_packed(mod, b, p, (int32_t)(k * 16u), mod.ty_float(), mod.ty_f3(), 1u);
  }
  b.br(dn_bb);

  b.set_block(z_bb);
  b.br(dn_bb);

  b.set_block(dn_bb);
  c.cur_bb = dn_bb;
  ValueId z3 = mod.c_zero(mod.ty_f3());
  MVal mv;
  mv.valid    = true;
  mv.spv_type = rtid;
  mv.cols.resize(3u);
  for (uint32_t k = 0u; k < 3u; k++) mv.cols[k] = b.phi(mod.ty_f3(), {{v[k], ld_bb}, {z3, z_bb}});
  c.vals[rid] = std::move(mv);
  return true;
}

using RtPipeOpFn = bool (*)(SpvLowerer &self, LowerCtx &c, uint32_t pos, uint32_t len);
struct RtPipeOpEntry {
  uint32_t   op;
  RtPipeOpFn fn;
};

constexpr RtPipeOpEntry kRtPipeOps[] = {
  { OpTraceRayKHR,                                     lower_trace_ray_op           },
  { OpExecuteCallableKHR,                              lower_exec_callable_op       },
  { OpConvertUToAccelerationStructureKHR,              lower_convert_u_to_as_op     },
  { OpIgnoreIntersectionKHR,                           lower_ignore_or_term_ray_op  },
  { OpTerminateRayKHR,                                 lower_ignore_or_term_ray_op  },
  { OpReportIntersectionKHR,                           lower_report_isect_op        },
  { OpRayQueryGetIntersectionTriangleVertexPositionsKHR, lower_rq_get_tri_vtx_pos_op },
};

}  // namespace

void SpvLowerer::emit_dealloc_ray_queries(LowerCtx &c) {
  if (c.allocated_ray_queries.empty()) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  FuncId dfn = mod.declare_func(
      bs_mem::Str("air.deallocate_intersection_query") + kRqSuf,
      mod.ty_void(), {mod.ty_ray_query_ptr()});
  for (ValueId q : c.allocated_ray_queries) {
    b.call(dfn, {q}, false);
  }
}

void SpvLowerer::init_rt_vars(LowerCtx &c) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  TypeId i8p0 = mod.ty_ptr(mod.ty_i8(), 0u);
  TypeId i8p1 = mod.ty_ptr(mod.ty_i8(), 1u);
  ValueId pl_val  = rt_get_pl(c);
  ValueId ctx_val = rt_get_ctx(c);
  for (uint32_t vid = 1u; vid < id_bound; vid++) {
    if (!vars[vid].valid) continue;
    const SVar &sv = vars[vid];
    MVal &mv = vals[vid];
    if (sv.sc == kScRayPayload || sv.sc == kScCallableData) {
      uint32_t sz = natural_layout_size(sv.val_type_id);
      if (sz < 64u) sz = 64u;
      sz = (sz + 15u) & ~15u;
      ValueId raw = b.alloca_entry(mod.ty_array(mod.ty_i8(), sz), 16u);
      mv.base_ptr_val = b.cast(Op::BitCast, raw, i8p0);
      mv.addrspace = 0u;
      mv.dyn_byte_off = mod.c_i32(0);
      continue;
    }
    if ((sv.sc == kScIncomingRayPayload || sv.sc == kScIncomingCallableData) && pl_val.valid()) {
      mv.base_ptr_val = pl_val;
      mv.addrspace = 0u;
      mv.dyn_byte_off = mod.c_i32(0);
      continue;
    }
    if (!ctx_val.valid()) continue;
    if (sv.sc == kScHitAttribute) {
      int32_t attr_off = (c.opts.stage == BS_SMELTER_STAGE_RCHIT) ? 288 : 256;
      mv.base_ptr_val = b.gep(mod.ty_i8(), ctx_val, {mod.c_i32(attr_off)});
      mv.addrspace = 0u;
      mv.dyn_byte_off = mod.c_i32(0);
      continue;
    }
    if (sv.sc == kScShaderRecordBufferKHR) {
      ValueId rec64 = emit_buf_load(mod, b, ctx_val, 0u, mod.c_i32(320), mod.ty_i64(), 8u);
      mv.base_ptr_val = b.cast(Op::IntToPtr, rec64, i8p1);
      mv.addrspace = 1u;
      mv.dyn_byte_off = mod.c_i32(0);
      continue;
    }
    if (sv.sc != kScInput || sv.val_type_id >= id_bound) continue;
    if ((sv.builtin == (int32_t)kBiObjectToWorld || sv.builtin == (int32_t)kBiWorldToObject) &&
        types[sv.val_type_id].kind == STypeKind::Mat) {
      int32_t mat_off = (sv.builtin == (int32_t)kBiObjectToWorld) ? 128 : 192;
      mv.base_ptr_val = b.gep(mod.ty_i8(), ctx_val, {mod.c_i32(mat_off)});
      mv.addrspace = 0u;
      mv.dyn_byte_off = mod.c_i32(0);
      mv.mat_stride = 16u;
      mv.is_row_major = (types[sv.val_type_id].count == 3u);
      continue;
    }
    if (sv.builtin == (int32_t)kBiHitTriangleVertexPositionsKHR &&
        types[sv.val_type_id].kind == STypeKind::Array) {
      ValueId p64 = emit_buf_load(mod, b, ctx_val, 0u, mod.c_i32(344), mod.ty_i64(), 8u);
      mv.base_ptr_val = b.cast(Op::IntToPtr, p64, i8p1);
      mv.addrspace = 1u;
      mv.dyn_byte_off = mod.c_i32(0);
    }
  }
}

bool SpvLowerer::try_load_rt_builtin(LowerCtx &c, const SVar &sv, const MVal &ptr,
                                     uint32_t res_tid, MVal &out) {
  ValueId ctx = rt_get_ctx(c);
  if (sv.builtin < 0 || !ctx.valid()) return false;
  uint32_t bi = (uint32_t)sv.builtin;
  for (const RtCtxBuiltinEntry &e : kRtCtxBuiltins) {
    if (e.builtin == bi) return e.fn(c, ctx, ptr, res_tid, e, out);
  }
  return false;
}

bool SpvLowerer::lower_rt_op(LowerCtx &c, uint32_t pos, uint32_t op, uint32_t len, bool &handled) {
  for (const RtPipeOpEntry &e : kRtPipeOps) {
    if (e.op == op) {
      handled = true;
      return e.fn(*this, c, pos, len);
    }
  }
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  auto &vals = c.vals;
  handled = true;

  auto get_rq = [&](uint32_t rq_id) -> ValueId { return resolve_rq_handle(*this, c, rq_id); };

  switch (op) {
    case OpRayQueryInitializeKHR: {
      if (len < 9u) return false;
      ValueId q = get_rq(words[pos + 1u]);
      uint32_t as_id = words[pos + 2u], rf_id = words[pos + 3u], cm_id = words[pos + 4u];
      uint32_t ro_id = words[pos + 5u], tmin_id = words[pos + 6u], rd_id = words[pos + 7u], tmax_id = words[pos + 8u];
      if (!q.valid() || as_id >= id_bound || rf_id >= id_bound || cm_id >= id_bound ||
          ro_id >= id_bound || tmin_id >= id_bound || rd_id >= id_bound || tmax_id >= id_bound) return false;
      if (!vals[as_id].valid || !vals[rf_id].valid || !vals[cm_id].valid ||
          !vals[ro_id].valid || !vals[tmin_id].valid || !vals[rd_id].valid || !vals[tmax_id].valid) return false;

      ValueId tlas = vals[as_id].v, rf = vals[rf_id].v;
      ValueId cm = b.binop(Op::And, vals[cm_id].v, mod.c_i32(0xFF));
      emit_rq_init_checked(c, words[pos + 1u], q, vals[ro_id].v, vals[rd_id].v, vals[tmin_id].v, vals[tmax_id].v, tlas, cm, rf);
      break;
    }

    case OpRayQueryTerminateKHR: {
      if (len < 2u) return false;
      ValueId q = get_rq(words[pos + 1u]);
      if (!q.valid()) return false;
      call_rq_0(mod, b, "abort", mod.ty_void(), q);
      break;
    }

    case OpRayQueryConfirmIntersectionKHR: {
      if (len < 2u) return false;
      ValueId q = get_rq(words[pos + 1u]);
      if (!q.valid()) return false;
      call_rq_0(mod, b, "commit_triangle_intersection", mod.ty_void(), q);
      break;
    }

    case OpRayQueryGenerateIntersectionKHR: {
      if (len < 3u) return false;
      ValueId q = get_rq(words[pos + 1u]);
      uint32_t tid = words[pos + 2u];
      if (!q.valid() || tid >= id_bound || !vals[tid].valid || !vals[tid].v.valid()) return false;
      FuncId gfn = mod.declare_func(
          bs_mem::Str("air.commit_bounding_box_intersection_intersection_query") + kRqSuf,
          mod.ty_void(), {mod.ty_ray_query_ptr(), mod.ty_float()});
      b.call(gfn, {q, vals[tid].v}, false);
      break;
    }

    case OpRayQueryProceedKHR: {
      if (len < 4u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, emit_rq_proceed(c, q, words[pos + 3u]));
      break;
    }

    case OpRayQueryGetIntersectionTypeKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, emit_rq_isect_type(*this, c, words[pos + 3u], q, inter_id));
      break;
    }

    case OpRayQueryGetRayTMinKHR: {
      if (len < 4u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, call_rq_0(mod, b, "get_ray_min_distance", mod.ty_float(), q, true));
      break;
    }

    case OpRayQueryGetRayFlagsKHR: {
      if (len < 4u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, b.binop(Op::And, load_rq_flags(c, words[pos + 3u], q), mod.c_i32(0x7FFFFFFF)));
      break;
    }

    case OpRayQueryGetIntersectionTKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      ValueId r = call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                       "get_candidate_triangle_distance",
                                       "get_committed_distance", mod.ty_float(), true);
      vals[rid] = MVal::scalar(rtid, r);
      break;
    }

    case OpRayQueryGetIntersectionInstanceCustomIndexKHR:
    case OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      ValueId uid = call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                         "get_candidate_user_instance_id",
                                         "get_committed_user_instance_id", mod.ty_i32());
      DecodedRtInstIds dids = decode_rt_inst_ids(c, uid);
      vals[rid] = MVal::scalar(
          rtid, (op == OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR) ? dids.sbt_off : dids.custom_idx);
      break;
    }

    case OpRayQueryGetIntersectionInstanceIdKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                                          "get_candidate_instance_id",
                                                          "get_committed_instance_id", mod.ty_i32()));
      break;
    }

    case OpRayQueryGetIntersectionGeometryIndexKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                                          "get_candidate_geometry_id",
                                                          "get_committed_geometry_id", mod.ty_i32()));
      break;
    }

    case OpRayQueryGetIntersectionPrimitiveIndexKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                                          "get_candidate_primitive_id",
                                                          "get_committed_primitive_id", mod.ty_i32()));
      break;
    }

    case OpRayQueryGetIntersectionBarycentricsKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                                          "get_candidate_triangle_barycentric_coord",
                                                          "get_committed_triangle_barycentric_coord", mod.ty_f2(), true));
      break;
    }

    case OpRayQueryGetIntersectionFrontFaceKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      vals[rid] = MVal::scalar(rtid, call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                                          "is_candidate_triangle_front_facing",
                                                          "is_committed_triangle_front_facing", mod.ty_i1()));
      break;
    }

    case OpRayQueryGetIntersectionCandidateAABBOpaqueKHR: {
      if (len < 4u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      ValueId non_op = call_rq_0(mod, b, "is_candidate_non_opaque_bounding_box", mod.ty_i1(), q);
      vals[rid] = MVal::scalar(rtid, b.binop(Op::Xor, non_op, mod.c_i1(true)));
      break;
    }

    case OpRayQueryGetWorldRayOriginKHR:
    case OpRayQueryGetWorldRayDirectionKHR: {
      if (len < 4u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      const char *nm = (op == OpRayQueryGetWorldRayOriginKHR) ? "get_world_space_ray_origin"
                                                              : "get_world_space_ray_direction";
      vals[rid] = MVal::scalar(rtid, call_rq_0(mod, b, nm, mod.ty_f3(), q, true));
      break;
    }

    case OpRayQueryGetIntersectionObjectRayOriginKHR:
    case OpRayQueryGetIntersectionObjectRayDirectionKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      bool is_orig = (op == OpRayQueryGetIntersectionObjectRayOriginKHR);
      vals[rid] = MVal::scalar(rtid, call_rq_cand_or_comm(mod, b, *this, c, inter_id, q,
                                                          is_orig ? "get_candidate_ray_origin" : "get_candidate_ray_direction",
                                                          is_orig ? "get_committed_ray_origin" : "get_committed_ray_direction",
                                                          mod.ty_f3(), true));
      break;
    }

    case OpRayQueryGetIntersectionObjectToWorldKHR:
    case OpRayQueryGetIntersectionWorldToObjectKHR: {
      if (len < 5u) return false;
      uint32_t rtid = words[pos + 1u], rid = words[pos + 2u], inter_id = words[pos + 4u];
      ValueId q = get_rq(words[pos + 3u]);
      if (rid >= id_bound || !q.valid()) return false;
      bool is_otw = (op == OpRayQueryGetIntersectionObjectToWorldKHR);
      TypeId m4x3 = mod.ty_struct({mod.ty_f3(), mod.ty_f3(), mod.ty_f3(), mod.ty_f3()}, false);
      ValueId agg = call_rq_cand_or_comm(
          mod, b, *this, c, inter_id, q,
          is_otw ? "get_candidate_object_to_world_transform" : "get_candidate_world_to_object_transform",
          is_otw ? "get_committed_object_to_world_transform" : "get_committed_world_to_object_transform",
          m4x3, false);
      MVal mv;
      mv.valid = true;
      mv.spv_type = rtid;
      mv.cols.resize(4u);
      for (uint32_t col = 0u; col < 4u; col++) mv.cols[col] = b.extract_val(agg, col);
      vals[rid] = std::move(mv);
      break;
    }

    default:
      handled = false;
      return true;
  }
  return true;
}

}  // namespace forge_air
