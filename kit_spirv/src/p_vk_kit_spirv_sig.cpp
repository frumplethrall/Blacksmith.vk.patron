/*
 * Blacksmith/smelter/src/smelter_spv_sig.cpp
 * Layer 1b: SPIR-V entry reachability analysis, Metal 4.0 signature construction,
 * and stage prologue / hardware-FC materialization (resource planning delegated
 * to single-owner ResourcePlanner in smelter_spv_res.cpp).
 */
#include "p_vk_kit_spirv_internal.hpp"

namespace forge_air {

namespace {

ValueId def_arg_v(const SpvLowerer &self, const LowerCtx &c,
                  const SpvLowerer::DeferredSpecOp &d, uint32_t k) {
  if (k >= d.nargs || d.args[k] >= self.id_bound || !c.vals[d.args[k]].valid) return {};
  return c.vals[d.args[k]].v;
}

bool eval_deferred_spec_op(SpvLowerer &self, LowerCtx &c, const SpvLowerer::DeferredSpecOp &d) {
  auto run_synth = [&](auto &&fn) -> bool {
    bs_mem::Vec<uint32_t> tmp;
    tmp.reserve(3u + d.nargs);
    tmp.push_back(0u); tmp.push_back(d.rtid); tmp.push_back(d.cid);
    for (uint32_t a : d.args) tmp.push_back(a);
    const uint32_t *saved_w = self.words;
    const uint32_t saved_wc = self.word_count;
    self.words = tmp.data();
    self.word_count = (uint32_t)tmp.size();
    bool ok = fn((uint32_t)tmp.size());
    self.words = saved_w;
    self.word_count = saved_wc;
    return ok;
  };
  if (d.sop == OpSpecConstantComposite || d.sop == OpCompositeExtract ||
      d.sop == OpCompositeInsert || d.sop == OpVectorShuffle) {
    return run_synth([&](uint32_t len) {
      return (d.sop == OpSpecConstantComposite) ? self.lower_composite_construct(c, 0u, len)
           : (d.sop == OpCompositeExtract)      ? self.lower_composite_extract(c, 0u, len)
           : (d.sop == OpCompositeInsert)       ? self.lower_composite_insert(c, 0u, len)
                                                : self.lower_vector_shuffle(c, 0u, len);
    });
  }
  TypeId dt = self.to_mir_type(c.mod, d.rtid);
  if (!dt.valid()) { self.fail_reason = "spec_op_fc_ty"; self.fail_code = d.sop; self.fail_line = __LINE__; return false; }
  const SpvAluEntry *ae = spv_lookup_alu(d.sop);
  if (ae && (ae->flags & kSpvAluDeferredSpec)) {
    bool handled = false;
    if (run_synth([&](uint32_t len) { return self.lower_alu_op(c, 0u, d.sop, len, handled); }) && handled) {
      return true;
    }
    self.fail_reason = "spec_op_fc"; self.fail_code = d.sop; self.fail_line = __LINE__; return false;
  }
  ValueId r{};
  if (d.sop == OpQuantizeToF16) {
    ValueId a0 = def_arg_v(self, c, d, 0u);
    if (a0.valid()) r = emit_quantize_to_f16(c.mod, *c.b_ptr, a0);
  } else if (d.sop == OpSelect) {
    ValueId a0 = def_arg_v(self, c, d, 0u), a1 = def_arg_v(self, c, d, 1u), a2 = def_arg_v(self, c, d, 2u);
    if (a0.valid() && a1.valid() && a2.valid()) r = c.b_ptr->select(a0, a1, a2);
  }
  if (!r.valid()) { self.fail_reason = "spec_op_fc"; self.fail_code = d.sop; self.fail_line = __LINE__; return false; }
  c.vals[d.cid] = MVal::scalar(d.rtid, r);
  return true;
}

bs_mem::Str sig_loc_suffix(int32_t loc, uint32_t comp) {
  return comp ? (bs_mem::to_str(loc) + "_" + bs_mem::to_str(comp)) : bs_mem::to_str(loc);
}

struct SigBuildCtx {
  SpvLowerer              &self;
  LowerCtx                &c;
  uint64_t                 bi_mask;
  uint32_t                 fn_pos;
  uint32_t                 fn_end;
  uint32_t                 vb_msl_mask;
  const bs_mem::Vec<uint32_t> &wg_vars;
  bs_mem::Vec<uint32_t>   &mesh_prim_locs;
  bs_mem::Vec<TypeId>     &ptypes;
  bs_mem::Vec<ParamMeta>  &pmetas;
  bs_mem::Vec<OutputMeta> &ometas;
  MeshBuiltinUsage         mesh_bi{};

  bool has_bi(SpvBiSlot s) const { return (bi_mask & (1ull << (uint32_t)s)) != 0ull; }

  void add_param(uint32_t &slot, TypeId ty, ParamKind k, const char *tnm, const char *anm) {
    slot = (uint32_t)ptypes.size();
    ptypes.push_back(ty);
    ParamMeta pm;
    pm.kind = k;
    pm.type_name = tnm;
    pm.arg_name = anm;
    pmetas.push_back(pm);
  }
};

bool sig_vs_params(SigBuildCtx &sc) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  const LowerOpts &opts = c.opts;
  uint32_t vb_mask = 0u;
  bool need_vid = sc.has_bi(SpvBiSlot::VertexId);
  bool need_inst = sc.has_bi(SpvBiSlot::InstanceId);
  bool need_bi = sc.has_bi(SpvBiSlot::BaseInstance);
  bool need_vstrides = false;
  auto register_pull_loc = [&](int32_t loc) -> bool {
    if (!opts.pull_vtx || opts.pull_vtx->attr_count == 0u) return true;
    for (uint32_t k = 0u; k < opts.pull_vtx->attr_count && k < P_VK_BIND_MAX_PULL_ATTRS; k++) {
      if ((int32_t)opts.pull_vtx->attrs[k].location == loc) {
        uint32_t bi = opts.pull_vtx->attrs[k].binding;
        if (bi >= P_VK_BIND_MAX_PULL_BINDS) {
          self.fail_reason = "vb_bind_oob"; self.fail_code = bi; self.fail_line = __LINE__;
          return false;
        }
        vb_mask |= (1u << bi);
        need_vid = true;
        if (opts.pull_vtx->binds[bi].step_function == 2u) {
          need_inst = true;
          uint32_t dv = opts.pull_vtx->binds[bi].divisor;
          if (dv == 0xFFFFFFFFu || dv > 1u) need_bi = true;
        }
        if ((opts.pull_vtx->dyn_stride_mask & (1u << bi)) != 0u || (opts.robust_flags & BS_SMELTER_ROBUST_VTX) != 0u) need_vstrides = true;
        break;
      }
    }
    return true;
  };
  for (uint32_t v_id : c.in_locs) {
    const SVar &sv = self.vars[v_id];
    IoVarFlat vf;
    if (!self.flatten_io_slots(sv.val_type_id, sv.location, sv.component,
                               sv.flat, sv.nopersp, sv.centroid, vf.leaves)) {
      self.fail_reason = "vs_in_ty";
      self.fail_code = (uint32_t)self.types[sv.val_type_id].kind;
      self.fail_line = __LINE__;
      return false;
    }
    for (const IoLeafSlot &lf : vf.leaves) {
      if (!register_pull_loc(lf.location)) return false;
    }
    c.in_flat[v_id] = std::move(vf);
  }
  if (need_vid)                        sc.add_param(c.vid_param, mod.ty_i32(), ParamKind::VertexId,     "uint", "vid");
  if (need_inst)                       sc.add_param(c.iid_param, mod.ty_i32(), ParamKind::InstanceId,   "uint", "iid");
  if (sc.has_bi(SpvBiSlot::BaseVertex)) sc.add_param(c.bv_param, mod.ty_i32(), ParamKind::BaseVertex,   "uint", "bv");
  if (need_bi)                         sc.add_param(c.bi_param,  mod.ty_i32(), ParamKind::BaseInstance, "uint", "bi");
  TypeId i8p_dev = mod.ty_ptr(mod.ty_i8(), 1u);
  for (uint32_t b = 0u; b < P_VK_BIND_MAX_PULL_BINDS; b++) {
    if (vb_mask & (1u << b)) {
      c.vb_param[b] = (uint32_t)sc.ptypes.size();
      sc.ptypes.push_back(i8p_dev);
      ParamMeta pm;
      pm.kind = ParamKind::Buffer;
      pm.location = p_vk_kit_spirv_vtx_buf_idx(b);
      if (pm.location < 31u) sc.vb_msl_mask |= (1u << pm.location);
      pm.addrspace = 1u; pm.elem_size = 1u; pm.elem_align = 1u;
      pm.type_name = "uchar"; pm.arg_name = "vb" + bs_mem::to_str(b);
      sc.pmetas.push_back(pm);
    }
  }
  if (need_vstrides) {
    c.vstrides_param = (uint32_t)sc.ptypes.size();
    sc.ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
    ParamMeta pm;
    pm.kind = ParamKind::Buffer; pm.location = 28u; pm.addrspace = 2u;
    pm.elem_size = 4u; pm.elem_align = 4u;
    pm.type_name = "uint"; pm.arg_name = "_mtlf_vstrides";
    sc.pmetas.push_back(pm);
  }
  return true;
}

bool fs_var_can_auto_interp(const SpvLowerer &self, uint32_t vid, uint32_t provoking_flat_mask) {
  if (vid >= self.id_bound || !self.vars[vid].valid) return false;
  const SVar &sv = self.vars[vid];
  if (sv.sc != kScInput || sv.flat || sv.builtin >= 0 || sv.val_type_id >= self.id_bound) return false;
  if (sv.location >= 0 && sv.location < 32 && ((provoking_flat_mask & (1u << (uint32_t)sv.location)) != 0u)) {
    return false;
  }
  const SType &t = self.types[sv.val_type_id];
  return (t.kind == STypeKind::Vec && t.count >= 2u && t.count <= 4u &&
          t.elem < self.id_bound && self.types[t.elem].kind == STypeKind::Float && self.types[t.elem].bits == 32u);
}

void scan_fs_interp_fn_vars(const SpvLowerer &self, uint32_t provoking_flat_mask,
                            bs_mem::Set<uint32_t> &out, bool &has_implicit_sample) {
  has_implicit_sample = false;
  bs_mem::Map<uint32_t, uint32_t> root_var, val_root;
  for (uint32_t vid = 1u; vid < self.id_bound; vid++) {
    if (self.vars[vid].valid && self.vars[vid].sc == kScInput) root_var[vid] = vid;
  }
  SpvCursor cur;
  if (!spv_cursor_init(&cur, self.words, self.word_count)) return;
  SpvInst ins;
  while (spv_cursor_next(&cur, &ins)) {
    if ((ins.op == OpAccessChain || ins.op == OpInBoundsAccessChain || ins.op == OpCopyObject) && ins.len >= 4u) {
      auto it = root_var.find(self.words[ins.pos + 3u]);
      if (it != root_var.end()) root_var[self.words[ins.pos + 2u]] = it->second;
      if (ins.op == OpCopyObject) {
        auto vit = val_root.find(self.words[ins.pos + 3u]);
        if (vit != val_root.end()) val_root[self.words[ins.pos + 2u]] = vit->second;
      }
      continue;
    }
    if (ins.op == OpLoad && ins.len >= 4u) {
      auto it = root_var.find(self.words[ins.pos + 3u]);
      if (it != root_var.end()) val_root[self.words[ins.pos + 2u]] = it->second;
      continue;
    }
    if (ins.op == OpStore && ins.len >= 3u) {
      uint32_t ptr_id = self.words[ins.pos + 1u], obj_id = self.words[ins.pos + 2u];
      auto vit = val_root.find(obj_id);
      if (vit != val_root.end()) root_var[ptr_id] = vit->second;
      else root_var.erase(ptr_id);
      continue;
    }
    if (ins.op == OpExtInst && ins.len >= 6u && self.words[ins.pos + 3u] == self.glsl_ext_id) {
      uint32_t eop = self.words[ins.pos + 4u];
      if (eop == 76u || eop == 77u || eop == 78u) {
        auto it = root_var.find(self.words[ins.pos + 5u]);
        if (it != root_var.end()) out.insert(it->second);
      }
      continue;
    }
    if ((ins.op == OpImageSampleImplicitLod || ins.op == OpImageSampleProjImplicitLod) && ins.len >= 5u) {
      has_implicit_sample = true;
      auto vit = val_root.find(self.words[ins.pos + 4u]);
      if (vit != val_root.end() && fs_var_can_auto_interp(self, vit->second, provoking_flat_mask)) {
        out.insert(vit->second);
      }
    }
  }
}

bool emit_fs_in_leaf(SigBuildCtx &sc, const IoLeafSlot &lf, bool use_ifn,
                     bool &has_sample_in, uint32_t &out_param_idx, uint32_t &out_param_hi) {
  SpvLowerer &self = sc.self;
  Module &mod = sc.c.mod;
  out_param_hi = UINT32_MAX;
  uint32_t i64n = self.io_i64_lanes(lf.elem_tid);
  if (i64n > 0u) {
    auto push_u32_vec = [&](int32_t loc, uint32_t comp, uint32_t cnt) -> uint32_t {
      uint32_t idx = (uint32_t)sc.ptypes.size();
      sc.ptypes.push_back((cnt == 1u) ? mod.ty_i2() : mod.ty_i4());
      ParamMeta pm;
      pm.kind = ParamKind::FragmentInput; pm.interp = Interp::Flat;
      bs_mem::Str lsuf = sig_loc_suffix(loc, comp);
      pm.semantic = "user(locn" + lsuf + ")";
      pm.type_name = (cnt == 1u) ? "uint2" : "uint4";
      pm.arg_name = "in" + lsuf;
      sc.pmetas.push_back(pm);
      return idx;
    };
    out_param_idx = push_u32_vec(lf.location, lf.component, (i64n == 1u) ? 1u : 2u);
    if (i64n > 2u) out_param_hi = push_u32_vec(lf.location + 1, 0u, i64n - 2u);
    return true;
  }
  TypeId mt = self.to_mir_type(mod, lf.elem_tid);
  if (!mt.valid()) { self.fail_reason = "fs_in_ty"; self.fail_code = (uint32_t)self.types[lf.elem_tid].kind; self.fail_line = __LINE__; return false; }
  bool is_flat = lf.flat || self.is_int_or_bool_leaf(lf.elem_tid);
  bool as_ifn  = use_ifn && !is_flat;
  if (!is_flat && lf.sample) has_sample_in = true;
  out_param_idx = (uint32_t)sc.ptypes.size();
  sc.ptypes.push_back(as_ifn ? mod.ty_interpolant_ptr() : mt);
  ParamMeta pm;
  pm.kind = ParamKind::FragmentInput;
  pm.interp = is_flat ? Interp::Flat : (lf.nopersp ? Interp::NoPerspective : Interp::Perspective);
  pm.centroid = !is_flat && lf.centroid; pm.sample = !is_flat && lf.sample;
  pm.interp_fn = as_ifn; pm.interp_val_ty = mt;
  bs_mem::Str lsuf = sig_loc_suffix(lf.location, lf.component);
  pm.semantic = "user(locn" + lsuf + ")"; pm.type_name = self.msl_type_str(lf.elem_tid); pm.arg_name = "in" + lsuf;
  sc.pmetas.push_back(pm);
  return true;
}

static void sig_fs_add_mesh_ovf_params(SigBuildCtx &sc) {
  LowerCtx &c = sc.c;
  if (!c.opts.mesh_prim_spill_map || c.opts.mesh_prim_spill_map->empty()) return;
  c.fs_mesh_ovf_idx_param = (uint32_t)sc.ptypes.size();
  sc.ptypes.push_back(c.mod.ty_i32());
  ParamMeta pmi; pmi.kind = ParamKind::FragmentInput; pmi.interp = Interp::Flat;
  pmi.semantic = "user(bs_mesh_ovf_idx)"; pmi.type_name = "uint"; pmi.arg_name = "ovf_idx";
  sc.pmetas.push_back(pmi);
  c.fs_mesh_ovf_buf_param = (uint32_t)sc.ptypes.size();
  sc.ptypes.push_back(c.mod.ty_ptr(c.mod.ty_i8(), 1u));
  ParamMeta pmb; pmb.kind = ParamKind::Buffer; pmb.location = P_VK_BIND_MESH_OVF_BUF_IDX;
  pmb.addrspace = 1u; pmb.elem_size = 1u; pmb.elem_align = 1u;
  pmb.type_name = "uchar"; pmb.arg_name = "_bs_mesh_ovf";
  sc.pmetas.push_back(pmb);
}

static bool sig_fs_find_mesh_ovf_off(const LowerCtx &c, const IoLeafSlot &lf, uint32_t &out_off) {
  if (!c.opts.mesh_prim_spill_map || c.opts.mesh_prim_spill_map->empty()) return false;
  auto sit = c.opts.mesh_prim_spill_map->find("user(locn" + sig_loc_suffix(lf.location, lf.component) + ")");
  if (sit == c.opts.mesh_prim_spill_map->end()) return false;
  out_off = sit->second;
  return true;
}

bool sig_fs_params(SigBuildCtx &sc) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  bool has_implicit_sample = false;
  scan_fs_interp_fn_vars(self, c.opts.provoking_flat_mask, c.interp_fn_vars, has_implicit_sample);
  if (sc.has_bi(SpvBiSlot::FragCoord)) {
    sc.add_param(c.fragcoord_param, mod.ty_f4(), ParamKind::Position, "float4", "frag_coord");
  }
  if (sc.has_bi(SpvBiSlot::FrontFacing))  sc.add_param(c.frontface_param,      mod.ty_i1(),  ParamKind::FrontFacing,            "bool",   "front_facing");
  if (sc.has_bi(SpvBiSlot::SampleId))     sc.add_param(c.sample_id_param,      mod.ty_i32(), ParamKind::SampleId,               "uint",   "sample_id");
  if (sc.has_bi(SpvBiSlot::SampleMaskIn) || c.opts.sample_mask_kill != 0u) {
    sc.add_param(c.sample_mask_in_param, mod.ty_i32(), ParamKind::SampleMaskIn, "uint", "sample_mask_in");
  }
  if (sc.has_bi(SpvBiSlot::PointCoord))   sc.add_param(c.point_coord_param,    mod.ty_f2(),  ParamKind::PointCoord,             "float2", "point_coord");
  if (sc.has_bi(SpvBiSlot::FsLayer))      sc.add_param(c.fs_layer_param,       mod.ty_i32(), ParamKind::RenderTargetArrayIndex, "uint",   "layer");
  if (sc.has_bi(SpvBiSlot::FsVp))         sc.add_param(c.fs_vp_param,          mod.ty_i32(), ParamKind::ViewportArrayIndex,     "uint",   "viewport");
  if (sc.has_bi(SpvBiSlot::FsPrim)) {
    if (c.opts.fs_prim_id_stage_in) {
      c.fs_prim_param = (uint32_t)sc.ptypes.size();
      sc.ptypes.push_back(mod.ty_i32());
      ParamMeta pm;
      pm.kind = ParamKind::FragmentInput; pm.interp = Interp::Flat;
      pm.semantic = "user(bs_prim_id)"; pm.type_name = "uint"; pm.arg_name = "prim_id";
      sc.pmetas.push_back(pm);
    } else {
      sc.add_param(c.fs_prim_param, mod.ty_i32(), ParamKind::PrimitiveId, "uint", "prim_id");
      c.fs_hw_prim_param = c.fs_prim_param;
    }
  }
  if (c.fs_hw_prim_param == UINT32_MAX && has_implicit_sample) {
    sc.add_param(c.fs_hw_prim_param, mod.ty_i32(), ParamKind::PrimitiveId, "uint", "hw_prim_id");
  }
  sig_fs_add_mesh_ovf_params(sc);
  bool has_sample_in = false;
  for (uint32_t v_id : c.in_locs) {
    const SVar &sv = self.vars[v_id];
    IoVarFlat vf;
    if (!self.flatten_io_slots(sv.val_type_id, sv.location, sv.component,
                               sv.flat, sv.nopersp, sv.centroid, vf.leaves, sv.sample)) {
      self.fail_reason = "fs_in_ty"; self.fail_code = (uint32_t)self.types[sv.val_type_id].kind; self.fail_line = __LINE__;
      return false;
    }
    bool use_ifn = (c.interp_fn_vars.count(v_id) != 0u);
    vf.slots.resize(vf.leaves.size(), UINT32_MAX);
    vf.slots_hi.resize(vf.leaves.size(), UINT32_MAX);
    vf.interp_params.resize(vf.leaves.size(), UINT32_MAX);
    vf.ovf_offs.resize(vf.leaves.size(), UINT32_MAX);
    for (size_t k = 0u; k < vf.leaves.size(); k++) {
      if (sig_fs_find_mesh_ovf_off(c, vf.leaves[k], vf.ovf_offs[k])) continue;
      if (!emit_fs_in_leaf(sc, vf.leaves[k], use_ifn, has_sample_in, vf.slots[k], vf.slots_hi[k])) return false;
      if (use_ifn && !vf.leaves[k].flat && !self.is_int_or_bool_leaf(vf.leaves[k].elem_tid)) vf.interp_params[k] = vf.slots[k];
    }
    c.in_flat[v_id] = std::move(vf);
  }
  auto add_dist_in = [&](uint32_t count, uint32_t dst_params[2], const char *s0, const char *a0,
                         const char *s1, const char *a1) {
    if (count == 0u) return;
    auto push_v4 = [&](uint32_t idx, const char *sem, const char *anm) {
      dst_params[idx] = (uint32_t)sc.ptypes.size();
      sc.ptypes.push_back(mod.ty_f4());
      ParamMeta pm;
      pm.kind = ParamKind::FragmentInput; pm.interp = Interp::Perspective;
      pm.semantic = sem; pm.type_name = "float4"; pm.arg_name = anm;
      sc.pmetas.push_back(pm);
    };
    push_v4(0u, s0, a0);
    if (count > 4u) push_v4(1u, s1, a1);
  };
  add_dist_in(c.clip_in_count, c.clip_in_param, "user(clip0)", "clip_v0", "user(clip1)", "clip_v1");
  add_dist_in(c.cull_in_count, c.cull_in_param, "user(cull0)", "cull_v0", "user(cull1)", "cull_v1");
  c.fs_sample_rate = c.opts.sample_shading || sc.has_bi(SpvBiSlot::SampleId) || has_sample_in;
  bool need_sid = c.fs_sample_rate || (c.opts.sample_mask_kill != 0u && !self.early_frag_tests);
  if (need_sid && c.sample_id_param == UINT32_MAX) {
    sc.add_param(c.sample_id_param, mod.ty_i32(), ParamKind::SampleId, "uint", "sample_id");
  }
  return true;
}

static uint32_t mesh_type_name_scalars(const bs_mem::Str &tnm) {
  if (tnm.empty()) return 1u;
  char last = tnm[tnm.size() - 1u];
  return (last >= '2' && last <= '4') ? (uint32_t)(last - '0') : 1u;
}

static uint32_t mesh_est_loc_scalars(const SpvLowerer &self, const bs_mem::Vec<uint32_t> &vids) {
  uint32_t sum = 0u;
  for (uint32_t v_id : vids) {
    const SVar &sv = self.vars[v_id];
    uint32_t et = (self.types[sv.val_type_id].kind == STypeKind::Array)
                      ? self.types[sv.val_type_id].elem : sv.val_type_id;
    bs_mem::Vec<IoLeafSlot> leaves;
    if (!self.flatten_io_slots(et, sv.location, sv.component, sv.flat, sv.nopersp, sv.centroid, leaves)) {
      leaves.push_back(IoLeafSlot{sv.location, sv.component, et, false, false, false});
    }
    for (const IoLeafSlot &lf : leaves) {
      uint32_t i64n = self.io_i64_lanes(lf.elem_tid);
      sum += (i64n > 0u) ? (i64n * 2u) : mesh_type_name_scalars(self.msl_type_str(lf.elem_tid));
    }
  }
  return sum;
}

static bool mesh_will_spill_prim(const SigBuildCtx &sc) {
  if (!sc.c.opts.mesh_prim_spill_map || sc.mesh_prim_locs.empty()) return false;
  const MeshBuiltinUsage &mbi = sc.mesh_bi;
  const bool eff_pt = (sc.self.mesh_topology == 2u) || (sc.c.opts.poly_point && sc.self.mesh_topology == 0u);
  uint32_t tot = 4u + (eff_pt ? 1u : 0u) + mbi.clip_count +
                 ((mbi.cull_count + 3u) / 4u) * 4u +
                 (mbi.prim_id ? 1u : 0u) + (mbi.layer ? 1u : 0u) + (mbi.vp ? 1u : 0u) +
                 ((mbi.cull || mbi.cull_count > 0u) ? 1u : 0u) +
                 mesh_est_loc_scalars(sc.self, sc.c.out_locs) +
                 mesh_est_loc_scalars(sc.self, sc.mesh_prim_locs);
  return tot > 124u;
}

static void spill_excess_mesh_prim_attrs(SigBuildCtx &sc, Function &mfn) {
  LowerCtx &c = sc.c;
  if (c.mesh_ovf_buf_param == UINT32_MAX || !c.opts.mesh_prim_spill_map) return;
  const MeshBuiltinUsage &mbi = sc.mesh_bi;
  const bool eff_pt = (sc.self.mesh_topology == 2u) || (c.opts.poly_point && sc.self.mesh_topology == 0u);
  uint32_t base_sc = 4u + (eff_pt ? 1u : 0u) + mbi.clip_count +
                     (mbi.prim_id ? 1u : 0u) + (mbi.layer ? 1u : 0u) + (mbi.vp ? 1u : 0u) +
                     ((mbi.cull || mbi.cull_count > 0u) ? 1u : 0u);
  for (const OutputMeta &om : mfn.mesh_vtx_attrs) {
    if (om.kind == OutputKind::MeshVertexData) base_sc += mesh_type_name_scalars(om.type_name);
  }
  uint32_t prim_sc = 0u;
  for (const OutputMeta &om : mfn.mesh_prim_attrs) {
    if (om.kind == OutputKind::MeshPrimitiveData) prim_sc += mesh_type_name_scalars(om.type_name);
  }
  if (base_sc + prim_sc <= 124u) return;
  uint32_t keep_n = (uint32_t)mfn.mesh_prim_attrs.size();
  while (keep_n > 0u && (base_sc + prim_sc + 1u > 124u) && ((uint32_t)mfn.mesh_prim_attrs.size() - keep_n) < 16u) {
    const OutputMeta &om = mfn.mesh_prim_attrs[keep_n - 1u];
    if (om.kind != OutputKind::MeshPrimitiveData) break;
    prim_sc -= mesh_type_name_scalars(om.type_name);
    keep_n--;
  }
  if (keep_n >= mfn.mesh_prim_attrs.size()) return;
  c.mesh_prim_spill_first = keep_n;
  for (uint32_t i = keep_n; i < mfn.mesh_prim_attrs.size(); i++) {
    (*c.opts.mesh_prim_spill_map)[mfn.mesh_prim_attrs[i].semantic] = (i - keep_n) * 16u;
  }
  mfn.mesh_prim_attrs.resize(keep_n);
  c.mesh_ovf_idx_attr = keep_n;
  OutputMeta om; om.kind = OutputKind::MeshPrimitiveData; om.index = keep_n;
  om.semantic = "user(bs_mesh_ovf_idx)"; om.type_name = "uint"; om.arg_name = "ovf_idx";
  mfn.mesh_prim_attrs.push_back(om);
}

constexpr uint32_t kTaskTgLimit = 32752u;

static uint32_t plan_task_wg_spill_bytes(const SigBuildCtx &sc) {
  const SpvLowerer &self = sc.self;
  const LowerCtx &c = sc.c;
  uint32_t running = 0u;
  if (c.task_payload_var != 0u && self.task_payload_atomic) {
    uint32_t psz = self.natural_layout_size(self.vars[c.task_payload_var].val_type_id);
    running += psz ? ((psz + 15u) & ~15u) : 16u;
  }
  uint32_t spill = 0u;
  for (uint32_t wvid : sc.wg_vars) {
    uint32_t sz = self.natural_layout_size(self.vars[wvid].val_type_id);
    if (sz == 0u && self.is_empty_struct_type(self.vars[wvid].val_type_id)) sz = 4u;
    if (sz == 0u) continue;
    uint32_t sz16 = (sz + 15u) & ~15u;
    if (running + sz <= kTaskTgLimit) {
      running += sz16;
    } else {
      uint32_t tg_part = (running < kTaskTgLimit) ? (kTaskTgLimit - running) : 0u;
      running = kTaskTgLimit;
      spill += ((sz - tg_part) + 15u) & ~15u;
    }
  }
  return spill;
}

bool sig_grid_params(SigBuildCtx &sc) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  const uint32_t stg = c.opts.stage;
  if (stg == BS_SMELTER_STAGE_MESH) {
    self.scan_mesh_builtin_outputs(sc.fn_pos, sc.fn_end, sc.mesh_bi);
    sc.bi_mask |= (1ull << (uint32_t)SpvBiSlot::Lidx);
    sc.add_param(c.mesh_obj_param, mod.ty_mesh_ptr(), ParamKind::MeshObject, "mesh", "mesh_out");
    if (mesh_will_spill_prim(sc)) {
      sc.bi_mask |= (1ull << (uint32_t)SpvBiSlot::Wgid) | (1ull << (uint32_t)SpvBiSlot::Nwg);
      c.mesh_ovf_buf_param = (uint32_t)sc.ptypes.size();
      sc.ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 1u));
      ParamMeta pmb; pmb.kind = ParamKind::Buffer; pmb.location = P_VK_BIND_MESH_OVF_BUF_IDX;
      pmb.addrspace = 1u; pmb.elem_size = 1u; pmb.elem_align = 1u;
      pmb.type_name = "uchar"; pmb.arg_name = "_bs_mesh_ovf";
      sc.pmetas.push_back(pmb);
    }
  }
  uint32_t wg_spill = (stg == BS_SMELTER_STAGE_TASK) ? plan_task_wg_spill_bytes(sc) : 0u;
  uint32_t user_psz = (c.task_payload_var != 0u)
                          ? self.natural_layout_size(self.vars[c.task_payload_var].val_type_id) : 0u;
  uint32_t spill_base = (user_psz + 15u) & ~15u;
  if (wg_spill > 0u && spill_base + wg_spill > 16384u) wg_spill = 0u;
  if ((stg == BS_SMELTER_STAGE_TASK || stg == BS_SMELTER_STAGE_MESH) &&
      (c.task_payload_var != 0u || wg_spill > 0u)) {
    uint32_t tot_psz = wg_spill ? (spill_base + wg_spill) : user_psz;
    if (wg_spill > 0u) { c.task_wg_spill_pay_base = spill_base; c.task_wg_spill_bytes = wg_spill; }
    uint32_t words_n = (tot_psz + 3u) / 4u;
    if (words_n == 0u) words_n = 1u;
    TypeId pay_st = mod.ty_struct({mod.ty_array(mod.ty_i32(), words_n)}, false);
    c.task_payload_param = (uint32_t)sc.ptypes.size();
    sc.ptypes.push_back(mod.ty_ptr(pay_st, 6u));
    ParamMeta pm;
    pm.kind = ParamKind::RayPayload; pm.addrspace = 6u;
    pm.elem_size = words_n * 4u; pm.elem_align = 4u;
    pm.type_name = "_TaskPay"; pm.arg_name = "payload";
    sc.pmetas.push_back(pm);
  }
  if (stg == BS_SMELTER_STAGE_TASK) {
    sc.bi_mask |= (1ull << (uint32_t)SpvBiSlot::Lidx);
    sc.add_param(c.mesh_mgp_param, mod.ty_mgp_ptr(), ParamKind::MeshGridProperties, "mesh_grid_properties", "mgp");
  }
  if (sc.has_bi(SpvBiSlot::Gid))  sc.add_param(c.gid_param,  mod.ty_i3(),  ParamKind::ThreadPosInGrid,          "uint3", "gid");
  if (sc.has_bi(SpvBiSlot::Wgid)) sc.add_param(c.wgid_param, mod.ty_i3(),  ParamKind::ThreadgroupPosInGrid,     "uint3", "wgid");
  if (sc.has_bi(SpvBiSlot::Lid))  sc.add_param(c.lid_param,  mod.ty_i3(),  ParamKind::ThreadPosInThreadgroup,   "uint3", "lid");
  if (sc.has_bi(SpvBiSlot::Lidx)) sc.add_param(c.lidx_param, mod.ty_i32(), ParamKind::ThreadIndexInThreadgroup, "uint",  "lidx");
  if (sc.has_bi(SpvBiSlot::Tptg) || (stg == BS_SMELTER_STAGE_CS && c.opts.dispatch_base && sc.has_bi(SpvBiSlot::Gid))) {
    sc.add_param(c.tptg_param, mod.ty_i3(), ParamKind::ThreadsPerThreadgroup, "uint3", "tptg");
  }
  if (sc.has_bi(SpvBiSlot::Nwg))  sc.add_param(c.nwg_param,  mod.ty_i3(),  ParamKind::ThreadgroupsPerGrid,      "uint3", "nwg");
  return true;
}

bool sig_rt_vis_params(SigBuildCtx &sc) {
  Module &mod = sc.c.mod;
  TypeId i8p_stk = mod.ty_ptr(mod.ty_i8(), 0u);
  TypeId i8p_const = mod.ty_ptr(mod.ty_i8(), 2u);
  sc.add_param(sc.c.rt_pl_param,  i8p_stk,   ParamKind::VisibleInput, "uchar", "pl");
  sc.add_param(sc.c.rt_ctx_param, i8p_stk,   ParamKind::VisibleInput, "uchar", "ctx");
  sc.add_param(sc.c.rt_res_param, i8p_const, ParamKind::VisibleInput, "uchar", "rt_env");
  return true;
}

bool sig_void_outputs(SigBuildCtx &sc) {
  sc.c.ret_ty = sc.c.mod.ty_void();
  return true;
}

void sig_append_vs_dist_outputs(SigBuildCtx &sc) {
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  auto add_v4 = [&](uint32_t &dst_field, const char *sem, const char *anm) {
    dst_field = (uint32_t)c.out_fields.size();
    c.out_fields.push_back(mod.ty_f4());
    OutputMeta vom; vom.kind = OutputKind::VertexOutput;
    vom.semantic = sem; vom.type_name = "float4"; vom.arg_name = anm;
    sc.ometas.push_back(vom);
  };
  if (c.clip_out_count > 0u) {
    c.clip_out_field = (uint32_t)c.out_fields.size();
    c.out_fields.push_back(mod.ty_array(mod.ty_float(), c.clip_out_count));
    OutputMeta cdm; cdm.kind = OutputKind::ClipDistance; cdm.index = c.clip_out_count;
    cdm.type_name = "float"; cdm.arg_name = "clip";
    sc.ometas.push_back(cdm);
    add_v4(c.clip_out_vfield[0], "user(clip0)", "clip_v0");
    if (c.clip_out_count > 4u) add_v4(c.clip_out_vfield[1], "user(clip1)", "clip_v1");
  }
  if (c.cull_out_count > 0u) {
    add_v4(c.cull_out_vfield[0], "user(cull0)", "cull_v0");
    if (c.cull_out_count > 4u) add_v4(c.cull_out_vfield[1], "user(cull1)", "cull_v1");
  }
}

bool emit_vs_out_leaf(SigBuildCtx &sc, const IoLeafSlot &lf, uint32_t &out_fidx, uint32_t &out_fidx_hi) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  out_fidx_hi = UINT32_MAX;
  uint32_t i64n = self.io_i64_lanes(lf.elem_tid);
  if (i64n > 0u) {
    auto push_u32_out = [&](int32_t loc, uint32_t comp, uint32_t cnt) -> uint32_t {
      uint32_t fi = (uint32_t)c.out_fields.size();
      c.out_fields.push_back((cnt == 1u) ? mod.ty_i2() : mod.ty_i4());
      OutputMeta vom;
      vom.kind = OutputKind::VertexOutput;
      bs_mem::Str lsuf = sig_loc_suffix(loc, comp);
      vom.semantic = "user(locn" + lsuf + ")";
      vom.type_name = (cnt == 1u) ? "uint2" : "uint4";
      vom.arg_name = "out" + lsuf;
      sc.ometas.push_back(vom);
      return fi;
    };
    out_fidx = push_u32_out(lf.location, lf.component, (i64n == 1u) ? 1u : 2u);
    if (i64n > 2u) out_fidx_hi = push_u32_out(lf.location + 1, 0u, i64n - 2u);
    return true;
  }
  TypeId mt = self.to_mir_type(mod, lf.elem_tid);
  if (!mt.valid()) {
    self.fail_reason = "vs_out_ty";
    self.fail_code = (uint32_t)self.types[lf.elem_tid].kind;
    self.fail_line = __LINE__;
    return false;
  }
  out_fidx = (uint32_t)c.out_fields.size();
  c.out_fields.push_back(mt);
  OutputMeta vom;
  vom.kind = OutputKind::VertexOutput;
  bs_mem::Str lsuf = sig_loc_suffix(lf.location, lf.component);
  vom.semantic = "user(locn" + lsuf + ")";
  vom.type_name = self.msl_type_str(lf.elem_tid);
  vom.arg_name = "out" + lsuf;
  sc.ometas.push_back(vom);
  return true;
}

bool sig_vs_outputs(SigBuildCtx &sc) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  if (c.opts.disable_rasterization) {
    c.ret_ty = mod.ty_void();
    return true;
  }
  c.out_fields.push_back(mod.ty_f4());
  OutputMeta om; om.kind = OutputKind::Position; om.invariant = true; om.type_name = "float4"; om.arg_name = "pos";
  sc.ometas.push_back(om);
  if (c.has_psize_out) {
    c.psize_field = (uint32_t)c.out_fields.size();
    c.out_fields.push_back(mod.ty_float());
    OutputMeta psom; psom.kind = OutputKind::PointSize; psom.type_name = "float"; psom.arg_name = "point_size";
    sc.ometas.push_back(psom);
  }
  if (c.has_layer_out) {
    c.layer_field = (uint32_t)c.out_fields.size();
    c.out_fields.push_back(mod.ty_i32());
    OutputMeta lom; lom.kind = OutputKind::RenderTargetArrayIndex; lom.type_name = "uint"; lom.arg_name = "layer";
    sc.ometas.push_back(lom);
  }
  if (c.has_vp_out) {
    c.vp_field = (uint32_t)c.out_fields.size();
    c.out_fields.push_back(mod.ty_i32());
    OutputMeta vpom; vpom.kind = OutputKind::ViewportArrayIndex; vpom.type_name = "uint"; vpom.arg_name = "vp";
    sc.ometas.push_back(vpom);
  }
  sig_append_vs_dist_outputs(sc);
  for (uint32_t v_id : c.out_locs) {
    const SVar &sv = self.vars[v_id];
    IoVarFlat vf;
    if (!self.flatten_io_slots(sv.val_type_id, sv.location, sv.component,
                               sv.flat, sv.nopersp, sv.centroid, vf.leaves)) {
      self.fail_reason = "vs_out_ty";
      self.fail_code = (uint32_t)self.types[sv.val_type_id].kind;
      self.fail_line = __LINE__;
      return false;
    }
    vf.slots.resize(vf.leaves.size(), UINT32_MAX);
    vf.slots_hi.resize(vf.leaves.size(), UINT32_MAX);
    for (size_t k = 0u; k < vf.leaves.size(); k++) {
      if (!emit_vs_out_leaf(sc, vf.leaves[k], vf.slots[k], vf.slots_hi[k])) return false;
    }
    c.out_flat[v_id] = std::move(vf);
  }
  c.ret_ty = (c.out_fields.size() == 1u) ? c.out_fields[0] : mod.ty_struct(c.out_fields, false);
  return true;
}

static void sig_fs_bind_logic_in(SigBuildCtx &sc, uint32_t fidx, int32_t loc, uint32_t dual_idx, uint8_t cls) {
  LowerCtx &c = sc.c;
  uint8_t op = c.opts.logic_op & 15u;
  if (!c.opts.logic_op_enable || dual_idx != 0u || loc < 0 || loc >= 8 || op == 3u) return;
  uint8_t lfmt = c.opts.fs_att_logic_fmt[loc];
  if (lfmt == P_VK_LOGIC_FMT_NONE) return;
  c.fs_logic_fmt[fidx] = lfmt;
  if (((op ^ (op >> 1)) & 5u) == 0u) return; /* CLEAR/COPY/COPY_INV/SET need no framebuffer fetch */
  uint32_t pidx = (uint32_t)sc.ptypes.size();
  sc.ptypes.push_back((cls == 2u || cls == 3u) ? c.mod.ty_i4() : c.mod.ty_f4());
  ParamMeta pm;
  pm.kind      = ParamKind::RenderTargetIn;
  pm.location  = (uint32_t)loc;
  pm.type_name = (cls == 2u) ? "uint4" : (cls == 3u) ? "int4" : "float4";
  pm.arg_name  = "dst_c" + bs_mem::to_str(loc);
  sc.pmetas.push_back(pm);
  c.fs_logic_in_param[fidx] = pidx;
}

bool sig_fs_outputs(SigBuildCtx &sc) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Module &mod = c.mod;
  uint16_t color_mask = 0x100u;
  if (c.opts.sample_mask_kill != 0u) c.has_smask_out = true;
  if (c.out_locs.empty() && !c.has_depth_out && !c.has_smask_out) {
    c.ret_ty = mod.ty_void();
  } else {
    bs_mem::Map<uint64_t, uint32_t> rt_key_to_field;
    for (uint32_t v_id : c.out_locs) {
      const SVar &sv = self.vars[v_id];
      IoVarFlat vf;
      if (!self.flatten_io_slots(sv.val_type_id, sv.location, sv.component,
                                 sv.flat, sv.nopersp, sv.centroid, vf.leaves)) {
        self.fail_reason = "fs_out_ty";
        self.fail_code = (uint32_t)self.types[sv.val_type_id].kind;
        self.fail_line = __LINE__;
        return false;
      }
      vf.slots.resize(vf.leaves.size(), UINT32_MAX);
      for (size_t k = 0u; k < vf.leaves.size(); k++) {
        const IoLeafSlot &lf = vf.leaves[k];
        int32_t phys_loc = lf.location;
        if (c.opts.has_subpass_fusion && lf.location >= 0 && lf.location < 8 &&
            c.opts.subpass_color_out_slot[lf.location] >= 0) {
          phys_loc = c.opts.subpass_color_out_slot[lf.location];
        }
        uint64_t rkey = ((uint64_t)(uint32_t)phys_loc << 4) | (uint64_t)sv.index;
        auto it = rt_key_to_field.find(rkey);
        if (it != rt_key_to_field.end()) {
          vf.slots[k] = it->second;
          continue;
        }
        uint32_t ety = lf.elem_tid;
        if (ety < self.types.size() && self.types[ety].kind == STypeKind::Vec) ety = self.types[ety].elem;
        uint8_t cls = 1u;
        if (phys_loc >= 0 && phys_loc < 8 && c.opts.fs_att_class[phys_loc] != 0u) {
          cls = c.opts.fs_att_class[phys_loc];
        } else if (ety < self.types.size() && self.types[ety].kind == STypeKind::Int) {
          cls = self.types[ety].is_signed ? 3u : 2u;
        }
        uint32_t fidx = (uint32_t)c.out_fields.size();
        rt_key_to_field[rkey] = fidx;
        vf.slots[k] = fidx;
        c.fs_out_cls[fidx] = cls;
        c.out_fields.push_back((cls == 2u || cls == 3u) ? mod.ty_i4() : mod.ty_f4());
        OutputMeta fom;
        fom.kind = OutputKind::RenderTarget;
        fom.index = (uint32_t)phys_loc;
        fom.dual_src_index = sv.index;
        fom.type_name = (cls == 2u) ? "uint4" : (cls == 3u) ? "int4" : "float4";
        fom.arg_name = "color" + bs_mem::to_str(phys_loc) +
                       (sv.index ? ("_idx" + bs_mem::to_str(sv.index)) : "");
        sc.ometas.push_back(fom);
        sig_fs_bind_logic_in(sc, fidx, phys_loc, sv.index, cls);
        if (phys_loc >= 0 && phys_loc < 8) color_mask |= (uint16_t)(1u << phys_loc);
      }
      c.out_flat[v_id] = std::move(vf);
    }
    if (c.has_depth_out) {
      c.depth_field = (uint32_t)c.out_fields.size();
      c.out_fields.push_back(mod.ty_float());
      OutputMeta dom; dom.kind = OutputKind::DepthAny; dom.type_name = "float"; dom.arg_name = "depth";
      sc.ometas.push_back(dom);
    }
    if (c.has_smask_out) {
      c.smask_field = (uint32_t)c.out_fields.size();
      c.out_fields.push_back(mod.ty_i32());
      OutputMeta som; som.kind = OutputKind::SampleMask; som.type_name = "uint"; som.arg_name = "smask";
      sc.ometas.push_back(som);
    }
    c.ret_ty = (c.out_fields.size() == 1u) ? c.out_fields[0] : mod.ty_struct(c.out_fields, false);
  }
  if (c.opts.out_color_mask) *c.opts.out_color_mask = color_mask;
  return true;
}

static void sig_bind_subpass_rt_inputs(SigBuildCtx &sc, const bs_mem::Vec<uint32_t> &subpass_rt_in_vars) {
  LowerCtx &c = sc.c;
  for (uint32_t vid : subpass_rt_in_vars) {
    const SVar &sv = sc.self.vars[vid];
    int32_t ploc_i = c.opts.subpass_color_in_slot[sv.input_att_idx];
    if (ploc_i < 0 || ploc_i >= 8) continue;
    uint32_t ploc = (uint32_t)ploc_i;
    uint32_t pidx = UINT32_MAX;
    for (uint32_t pi = 0u; pi < (uint32_t)sc.pmetas.size(); pi++) {
      if (sc.pmetas[pi].kind == ParamKind::RenderTargetIn && sc.pmetas[pi].location == ploc) {
        pidx = pi;
        break;
      }
    }
    if (pidx == UINT32_MAX) {
      uint8_t cls = c.opts.fs_att_class[ploc];
      if (cls == 0u) {
        const SType &vt = sc.self.types[sv.val_type_id];
        const SType &et = (vt.elem < sc.self.id_bound) ? sc.self.types[vt.elem] : SType{};
        cls = (et.kind == STypeKind::Int) ? (et.is_signed ? 3u : 2u) : 1u;
      }
      pidx = (uint32_t)sc.ptypes.size();
      sc.ptypes.push_back((cls == 2u || cls == 3u) ? c.mod.ty_i4() : c.mod.ty_f4());
      ParamMeta pm;
      pm.kind      = ParamKind::RenderTargetIn;
      pm.location  = ploc;
      pm.type_name = (cls == 2u) ? "uint4" : (cls == 3u) ? "int4" : "float4";
      pm.arg_name  = "subpass_c" + bs_mem::to_str(ploc);
      sc.pmetas.push_back(pm);
    }
    c.subpass_rt_in_param[vid] = pidx;
    c.var_to_param[vid]        = pidx;
  }
}

void sig_fs_post(SigBuildCtx &sc) {
  if (sc.self.early_frag_tests) sc.c.mod.funcs[sc.c.fn.id].early_fragment_tests = true;
}

void append_mesh_io_attrs(const SpvLowerer &self, const bs_mem::Vec<uint32_t> &vids,
                          OutputKind kind, const char *prefix,
                          bs_mem::Map<uint32_t, uint32_t> &idx_map,
                          bs_mem::Vec<OutputMeta> &attrs) {
  uint32_t aidx = 0u;
  for (uint32_t v_id : vids) {
    const SVar &sv = self.vars[v_id];
    uint32_t et = (self.types[sv.val_type_id].kind == STypeKind::Array)
                      ? self.types[sv.val_type_id].elem : sv.val_type_id;
    bs_mem::Vec<IoLeafSlot> leaves;
    if (!self.flatten_io_slots(et, sv.location, sv.component,
                               sv.flat, sv.nopersp, sv.centroid, leaves)) {
      leaves.push_back(IoLeafSlot{sv.location, sv.component, et,
                                  sv.flat || self.is_int_or_bool_leaf(et), sv.nopersp, sv.centroid});
    }
    idx_map[v_id] = aidx;
    for (const IoLeafSlot &lf : leaves) {
      uint32_t i64n = self.io_i64_lanes(lf.elem_tid);
      auto push_attr = [&](int32_t loc, uint32_t comp, bs_mem::Str tname) {
        OutputMeta om;
        om.kind = kind;
        om.index = aidx++;
        bs_mem::Str lsuf = sig_loc_suffix(loc, comp);
        om.semantic = "user(locn" + lsuf + ")";
        om.type_name = std::move(tname);
        om.arg_name = bs_mem::Str(prefix) + lsuf;
        attrs.push_back(om);
      };
      if (i64n > 0u) {
        push_attr(lf.location, lf.component, (i64n == 1u) ? "uint2" : "uint4");
        if (i64n > 2u) push_attr(lf.location + 1, 0u, (i64n == 3u) ? "uint2" : "uint4");
      } else {
        push_attr(lf.location, lf.component, self.msl_type_str(lf.elem_tid));
      }
    }
  }
}

bool classify_mesh_output_var(const SpvLowerer &self, uint32_t vid,
                              bs_mem::Vec<uint32_t> &out_locs,
                              bs_mem::Vec<uint32_t> &mesh_prim_locs) {
  const SVar &v = self.vars[vid];
  const int32_t bi = v.builtin;
  if (bi == (int32_t)kBiPrimitivePointIndicesEXT ||
      bi == (int32_t)kBiPrimitiveLineIndicesEXT ||
      bi == (int32_t)kBiPrimitiveTriangleIndicesEXT ||
      bi == (int32_t)kBiPosition || bi == (int32_t)kBiPointSize ||
      bi == (int32_t)kBiLayer || bi == (int32_t)kBiViewportIndex ||
      bi == (int32_t)kBiCullPrimitiveEXT || bi == (int32_t)kBiPrimitiveId ||
      bi == (int32_t)kBiClipDistance || bi == (int32_t)kBiCullDistance) {
    return true;
  }
  const SType &vt = self.types[v.val_type_id];
  if (vt.kind == STypeKind::Array && vt.elem < self.id_bound &&
      self.types[vt.elem].kind == STypeKind::Struct) {
    const SType &st = self.types[vt.elem];
    bool has_any_bi = false, has_any_loc = (v.location >= 0);
    for (int32_t mbi : st.member_bi) { if (mbi >= 0) has_any_bi = true; }
    for (int32_t mloc : st.member_loc) { if (mloc >= 0) has_any_loc = true; }
    if (has_any_bi) return true;
    if (has_any_loc) {
      if (v.per_primitive) mesh_prim_locs.push_back(vid);
      else out_locs.push_back(vid);
      return true;
    }
    return true;
  }
  if (v.location >= 0) {
    if (v.per_primitive) mesh_prim_locs.push_back(vid);
    else out_locs.push_back(vid);
    return true;
  }
  return false;
}

bool mesh_vtx_outs_have_flat(const SpvLowerer &self, const bs_mem::Vec<uint32_t> &vids) {
  for (uint32_t v_id : vids) {
    const SVar &sv = self.vars[v_id];
    uint32_t et = (self.types[sv.val_type_id].kind == STypeKind::Array)
                      ? self.types[sv.val_type_id].elem : sv.val_type_id;
    bs_mem::Vec<IoLeafSlot> leaves;
    if (!self.flatten_io_slots(et, sv.location, sv.component,
                               sv.flat, sv.nopersp, sv.centroid, leaves)) {
      if (sv.flat || self.is_int_or_bool_leaf(et)) return true;
    } else {
      for (const IoLeafSlot &lf : leaves) if (lf.flat) return true;
    }
  }
  return false;
}

void sig_mesh_post(SigBuildCtx &sc) {
  SpvLowerer &self = sc.self;
  LowerCtx &c = sc.c;
  Function &mfn = c.mod.funcs[c.fn.id];
  const bool poly_pt = (c.opts.poly_point && self.mesh_topology == 0u);
  const uint8_t eff_topo = poly_pt ? 2u : self.mesh_topology;
  mfn.mesh_max_verts = self.mesh_max_verts;
  mfn.mesh_max_prims = poly_pt ? std::min(self.mesh_max_prims * 3u, 512u) : self.mesh_max_prims;
  mfn.mesh_topology  = eff_topo;
  const MeshBuiltinUsage &mbi = sc.mesh_bi;
  uint32_t mv = self.mesh_max_verts ? self.mesh_max_verts : 1u;
  uint32_t mp = self.mesh_max_prims ? self.mesh_max_prims : 1u;
  c.mesh_line_vflip = (eff_topo == 1u && !mesh_vtx_outs_have_flat(self, c.out_locs));
  if (mbi.pos_comp || c.mesh_line_vflip) {
    c.mesh_pos_tg_idx = c.mod.add_tg_global("_bs_tg_mpos", mv * 16u, 16u);
  }
  if (mbi.cull_count > 0u) {
    c.mesh_cull_count  = mbi.cull_count;
    c.mesh_cull_tg_idx = c.mod.add_tg_global("_bs_tg_mcull", mv * 32u, 4u);
  }
  if (mbi.cull_count > 0u || c.mesh_line_vflip) {
    c.mesh_idx_tg_idx  = c.mod.add_tg_global("_bs_tg_midx",  mp * 4u,  4u);
  }
  OutputMeta om_pos; om_pos.kind = OutputKind::Position; om_pos.type_name = "float4"; om_pos.arg_name = "pos";
  mfn.mesh_vtx_attrs.push_back(om_pos);
  if (eff_topo == 2u) {
    OutputMeta om_ps; om_ps.kind = OutputKind::PointSize; om_ps.type_name = "float"; om_ps.arg_name = "psize";
    mfn.mesh_vtx_attrs.push_back(om_ps);
    c.mesh_default_psize = !mbi.psize;
  }
  if (mbi.clip_count > 0u) {
    OutputMeta om_cd; om_cd.kind = OutputKind::ClipDistance; om_cd.index = mbi.clip_count;
    om_cd.type_name = "float"; om_cd.arg_name = "clip";
    mfn.mesh_vtx_attrs.push_back(om_cd);
  }
  append_mesh_io_attrs(self, c.out_locs, OutputKind::MeshVertexData, "vout",
                       c.mesh_vtx_attr_idx, mfn.mesh_vtx_attrs);
  if (mbi.cull_count > 0u) {
    uint32_t next_va = 0u;
    for (const OutputMeta &om : mfn.mesh_vtx_attrs) if (om.kind == OutputKind::MeshVertexData) next_va++;
    auto add_mcull = [&](uint32_t idx, const char *sem, const char *anm) {
      c.mesh_cull_attr_idx[idx] = next_va;
      OutputMeta om; om.kind = OutputKind::MeshVertexData; om.index = next_va++;
      om.semantic = sem; om.type_name = "float4"; om.arg_name = anm;
      mfn.mesh_vtx_attrs.push_back(om);
    };
    add_mcull(0u, "user(cull0)", "cull_v0");
    if (mbi.cull_count > 4u) add_mcull(1u, "user(cull1)", "cull_v1");
  }
  append_mesh_io_attrs(self, sc.mesh_prim_locs, OutputKind::MeshPrimitiveData, "pout",
                       c.mesh_prim_attr_idx, mfn.mesh_prim_attrs);
  spill_excess_mesh_prim_attrs(sc, mfn);
  if (mbi.prim_id) {
    uint32_t next_pa = 0u;
    for (const OutputMeta &om : mfn.mesh_prim_attrs) if (om.kind == OutputKind::MeshPrimitiveData) next_pa++;
    c.mesh_prim_id_attr = next_pa;
    OutputMeta om; om.kind = OutputKind::MeshPrimitiveData; om.index = next_pa;
    om.semantic = "user(bs_prim_id)"; om.type_name = "uint"; om.arg_name = "prim_id";
    mfn.mesh_prim_attrs.push_back(om);
  }
  if (mbi.layer) { OutputMeta om; om.kind = OutputKind::RenderTargetArrayIndex; om.type_name = "uint"; om.arg_name = "layer"; mfn.mesh_prim_attrs.push_back(om); }
  if (mbi.vp)    { OutputMeta om; om.kind = OutputKind::ViewportArrayIndex;     om.type_name = "uint"; om.arg_name = "vp";    mfn.mesh_prim_attrs.push_back(om); }
  if (mbi.cull || mbi.cull_count > 0u) {
    OutputMeta om; om.kind = OutputKind::PrimitiveCulled; om.type_name = "bool"; om.arg_name = "cull";
    mfn.mesh_prim_attrs.push_back(om);
  }
}

using StageParamsFn = bool (*)(SigBuildCtx &sc);
using StageOutsFn   = bool (*)(SigBuildCtx &sc);
using StagePostFn   = void (*)(SigBuildCtx &sc);

struct StageSigEntry {
  uint8_t       stage_id;
  Stage         mir_stage;
  StageParamsFn build_params;
  StageOutsFn   build_outputs;
  StagePostFn   post_entry;
};

constexpr size_t kStageCount = BS_SMELTER_STAGE_RCALL + 1u;
constexpr StageSigEntry kStageSigOps[kStageCount] = {
  /*  0 VS    */ { BS_SMELTER_STAGE_VS,    Stage::Vertex,       sig_vs_params,       sig_vs_outputs,    nullptr       },
  /*  1 FS    */ { BS_SMELTER_STAGE_FS,    Stage::Fragment,     sig_fs_params,       sig_fs_outputs,    sig_fs_post   },
  /*  2 CS    */ { BS_SMELTER_STAGE_CS,    Stage::Kernel,       sig_grid_params,     sig_void_outputs,  nullptr       },
  /*  3 TCS   */ { BS_SMELTER_STAGE_TCS,   Stage::Kernel,       nullptr,             sig_void_outputs,  nullptr       },
  /*  4 TES   */ { BS_SMELTER_STAGE_TES,   Stage::Kernel,       nullptr,             sig_void_outputs,  nullptr       },
  /*  5 TASK  */ { BS_SMELTER_STAGE_TASK,  Stage::Object,       sig_grid_params,     sig_void_outputs,  nullptr       },
  /*  6 MESH  */ { BS_SMELTER_STAGE_MESH,  Stage::Mesh,         sig_grid_params,     sig_void_outputs,  sig_mesh_post },
  /*  7 GS    */ { BS_SMELTER_STAGE_GS,    Stage::Kernel,       nullptr,             sig_void_outputs,  nullptr       },
  /*  8 RGEN  */ { BS_SMELTER_STAGE_RGEN,  Stage::Visible,      sig_rt_vis_params,   sig_void_outputs,  nullptr       },
  /*  9 RCHIT */ { BS_SMELTER_STAGE_RCHIT, Stage::Visible,      sig_rt_vis_params,   sig_void_outputs,  nullptr       },
  /* 10 RMISS */ { BS_SMELTER_STAGE_RMISS, Stage::Visible,      sig_rt_vis_params,   sig_void_outputs,  nullptr       },
  /* 11 RAHIT */ { BS_SMELTER_STAGE_RAHIT, Stage::Visible,      sig_rt_vis_params,   sig_void_outputs,  nullptr       },
  /* 12 RINT  */ { BS_SMELTER_STAGE_RINT,  Stage::Visible,      sig_rt_vis_params,   sig_void_outputs,  nullptr       },
  /* 13 RCALL */ { BS_SMELTER_STAGE_RCALL, Stage::Visible,      sig_rt_vis_params,   sig_void_outputs,  nullptr       },
};

consteval bool verify_stage_sig_table() {
  for (size_t i = 0; i < kStageCount; ++i) {
    if (kStageSigOps[i].stage_id != i || !kStageSigOps[i].build_outputs) return false;
  }
  return true;
}
static_assert(verify_stage_sig_table(), "kStageSigOps index/completeness drift");

void zero_mesh_tg_words(const SpvLowerer &self, LowerCtx &c, ValueId tg_ptr, uint32_t nbytes) {
  if (c.lidx_param == UINT32_MAX) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t wg_tot = self.local_size[0] * self.local_size[1] * self.local_size[2];
  if (wg_tot == 0u) wg_tot = 1u;
  ValueId off_al = b.alloca_entry(mod.ty_i32(), 4u);
  b.store(off_al, b.binop(Op::Shl, b.param(c.lidx_param), mod.c_i32(2)), 4u);
  BlockId hc = b.new_block(), hb = b.new_block(), hd = b.new_block();
  b.br(hc); b.set_block(hc);
  ValueId cur = b.load(off_al, 4u);
  b.cond_br(b.icmp(ICmpPred::ULt, cur, mod.c_i32((int32_t)nbytes)), hb, hd);
  b.set_block(hb);
  emit_buf_store(mod, b, tg_ptr, 3u, cur, mod.c_i32(0), 4u);
  b.store(off_al, b.binop(Op::Add, cur, mod.c_i32((int32_t)(wg_tot * 4u))), 4u);
  b.br(hc); b.set_block(hd);
}

void bind_task_payload_handle(SpvLowerer &self, LowerCtx &c) {
  if (c.mesh_pos_tg_idx != UINT32_MAX) {
    c.mesh_pos_tg_ptr = c.b_ptr->addr_of_tg(c.mesh_pos_tg_idx);
  }
  bool zeroed_tg = false;
  if (c.mesh_cull_tg_idx != UINT32_MAX) {
    c.mesh_cull_tg_ptr = c.b_ptr->addr_of_tg(c.mesh_cull_tg_idx);
    uint32_t mv = self.mesh_max_verts ? self.mesh_max_verts : 1u;
    zero_mesh_tg_words(self, c, c.mesh_cull_tg_ptr, mv * 32u);
    zeroed_tg = true;
  }
  if (c.mesh_idx_tg_idx != UINT32_MAX) {
    c.mesh_idx_tg_ptr = c.b_ptr->addr_of_tg(c.mesh_idx_tg_idx);
    uint32_t mp = self.mesh_max_prims ? self.mesh_max_prims : 1u;
    zero_mesh_tg_words(self, c, c.mesh_idx_tg_ptr, mp * 4u);
    zeroed_tg = true;
  }
  if (zeroed_tg) c.b_ptr->wg_barrier(2u, 5u, 1u);
  if (c.task_payload_var == 0u || c.task_payload_param == UINT32_MAX) return;
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  if (c.opts.stage == BS_SMELTER_STAGE_TASK && self.task_payload_atomic) {
    uint32_t psz = self.natural_layout_size(self.vars[c.task_payload_var].val_type_id);
    uint32_t sz = (psz + 3u) & ~3u;
    if (sz == 0u) sz = 4u;
    if (sz <= 32768u) {
      uint32_t tg_idx = mod.add_tg_global("_bs_tg_taskpay", sz, 16u);
      ValueId tg_ptr = b.addr_of_tg(tg_idx);
      c.var_handle[c.task_payload_var] = tg_ptr;
      c.task_payload_tg_ptr = tg_ptr;
      c.task_payload_tg_bytes = sz;
      return;
    }
  }
  c.var_handle[c.task_payload_var] = b.cast(Op::BitCast, b.param(c.task_payload_param),
                                            mod.ty_ptr(mod.ty_i8(), 6u));
}

bool wg_var_needs_zero_init(const SpvLowerer &self, uint32_t wvid) {
  const uint32_t iid = self.vars[wvid].init_id;
  return iid != 0u && iid < self.id_bound && self.consts[iid].valid && self.consts[iid].is_null;
}

struct WgZeroTarget { ValueId ptr; uint32_t sz; uint32_t as; };

bool alloc_wg_var_storage(SpvLowerer &self, LowerCtx &c, uint32_t wvid,
                          uint32_t &running_tg, uint32_t &pay_cur, ValueId &pay_raw,
                          bs_mem::Vec<WgZeroTarget> &zero_list) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  uint32_t sz = self.natural_layout_size(self.vars[wvid].val_type_id);
  if (sz == 0u && self.is_empty_struct_type(self.vars[wvid].val_type_id)) sz = 4u;
  if (sz == 0u || sz > 32768u) {
    self.fail_reason = "wg_size_oob"; self.fail_code = sz; self.fail_line = __LINE__;
    return false;
  }
  const bool need_z = wg_var_needs_zero_init(self, wvid);
  if (c.opts.stage == BS_SMELTER_STAGE_TASK && c.task_wg_spill_bytes > 0u &&
      c.task_payload_param != UINT32_MAX && running_tg + sz > kTaskTgLimit) {
    uint32_t tg_part = (running_tg < kTaskTgLimit) ? (kTaskTgLimit - running_tg) : 0u;
    running_tg = kTaskTgLimit;
    uint32_t pay_part = sz - tg_part;
    LowerCtx::TaskWgSpill sp;
    sp.tg_limit = tg_part; sp.pay_base = pay_cur;
    if (tg_part > 0u) sp.tg_ptr = b.addr_of_tg(mod.add_tg_global("_bs_tg_" + bs_mem::to_str(wvid), tg_part, 16u));
    if (!pay_raw.valid()) {
      pay_raw = b.cast(Op::BitCast, b.param(c.task_payload_param), mod.ty_ptr(mod.ty_i8(), 6u));
    }
    sp.pay_ptr = (pay_cur == 0u) ? pay_raw : b.gep(mod.ty_i8(), pay_raw, {mod.c_i32((int32_t)pay_cur)});
    pay_cur += (pay_part + 15u) & ~15u;
    c.task_wg_spills[wvid] = sp;
    c.var_handle[wvid] = sp.tg_ptr.valid() ? sp.tg_ptr : sp.pay_ptr;
    if (need_z && tg_part > 0u) zero_list.push_back(WgZeroTarget{sp.tg_ptr, tg_part, 3u});
    if (need_z && pay_part > 0u) zero_list.push_back(WgZeroTarget{sp.pay_ptr, pay_part, 6u});
    return true;
  }
  running_tg += (sz + 15u) & ~15u;
  ValueId tg_ptr = b.addr_of_tg(mod.add_tg_global("_bs_tg_" + bs_mem::to_str(wvid), sz, 16u));
  c.var_handle[wvid] = tg_ptr;
  if (need_z) zero_list.push_back(WgZeroTarget{tg_ptr, sz, 3u});
  return true;
}

bool bind_and_zero_init_wg_vars(SpvLowerer &self, LowerCtx &c, const bs_mem::Vec<uint32_t> &wg_vars) {
  Module &mod = c.mod;
  Builder &b = *c.b_ptr;
  bs_mem::Vec<WgZeroTarget> zero_list;
  uint32_t running_tg = (c.task_payload_tg_bytes + 15u) & ~15u;
  uint32_t pay_cur = c.task_wg_spill_pay_base;
  ValueId pay_raw{};
  for (uint32_t wvid : wg_vars) {
    if (!alloc_wg_var_storage(self, c, wvid, running_tg, pay_cur, pay_raw, zero_list)) return false;
  }
  if (zero_list.empty() || c.lidx_param == UINT32_MAX || c.tptg_param == UINT32_MAX) return true;
  ValueId lidx = b.param(c.lidx_param);
  ValueId tptg = b.param(c.tptg_param);
  ValueId wg_n = b.binop(Op::Mul, b.binop(Op::Mul, b.extract_elt(tptg, 0u), b.extract_elt(tptg, 1u)),
                         b.extract_elt(tptg, 2u));
  ValueId off_slot = b.alloca_entry(mod.ty_i32(), 4u);
  for (const WgZeroTarget &zt : zero_list) {
    const bool word_aligned = (zt.sz & 3u) == 0u;
    ValueId start_off = word_aligned ? b.binop(Op::Shl, lidx, mod.c_i32(2)) : lidx;
    ValueId step_off  = word_aligned ? b.binop(Op::Shl, wg_n, mod.c_i32(2)) : wg_n;
    ValueId zero_val  = word_aligned ? mod.c_i32(0) : mod.c_i8(0u);
    const uint32_t al = word_aligned ? 4u : 1u;
    BlockId hdr_bb  = b.new_block();
    BlockId body_bb = b.new_block();
    BlockId exit_bb = b.new_block();
    b.store(off_slot, start_off, 4u);
    b.br(hdr_bb);
    b.set_block(hdr_bb);
    ValueId cur_off = b.load(off_slot, 4u);
    b.cond_br(b.icmp(ICmpPred::ULt, cur_off, mod.c_i32((int32_t)zt.sz)), body_bb, exit_bb);
    b.set_block(body_bb);
    emit_buf_store(mod, b, zt.ptr, zt.as, cur_off, zero_val, al);
    b.store(off_slot, b.binop(Op::Add, cur_off, step_off), 4u);
    b.br(hdr_bb);
    b.set_block(exit_bb);
  }
  b.wg_barrier(c.task_wg_spills.empty() ? 2u : 3u, 5u /*seq_cst*/, 1u /*threadgroup*/);
  return true;
}

bool sig_try_fs_dist_in(const SpvLowerer &self, LowerCtx &c, uint32_t vid, bool has_user_loc) {
  const SVar &v = self.vars[vid];
  uint32_t clip_n = 0u, cull_n = 0u;
  if (v.builtin == (int32_t)kBiClipDistance)      clip_n = self.dist_array_count(v.val_type_id);
  else if (v.builtin == (int32_t)kBiCullDistance) cull_n = self.dist_array_count(v.val_type_id);
  else if (v.val_type_id < self.id_bound && self.types[v.val_type_id].kind == STypeKind::Struct) {
    const SType &st = self.types[v.val_type_id];
    for (size_t mi = 0u; mi < st.members.size() && mi < st.member_bi.size(); mi++) {
      if (st.member_bi[mi] == (int32_t)kBiClipDistance) clip_n = std::max(clip_n, self.dist_array_count(st.members[mi]));
      else if (st.member_bi[mi] == (int32_t)kBiCullDistance) cull_n = std::max(cull_n, self.dist_array_count(st.members[mi]));
    }
  }
  if (clip_n > c.clip_in_count) c.clip_in_count = clip_n;
  if (cull_n > c.cull_in_count) c.cull_in_count = cull_n;
  return (clip_n > 0u || cull_n > 0u) && !has_user_loc;
}

bool sig_classify_out_struct(SpvLowerer &self, LowerCtx &c, uint32_t vid, uint32_t used_m) {
  const SType &st = self.types[self.vars[vid].val_type_id];
  bool has_any_bi = false;
  for (size_t mi = 0u; mi < st.member_bi.size(); mi++) {
    int32_t bi = st.member_bi[mi];
    if (bi >= 0) has_any_bi = true;
    bool m_used = (mi >= 32u) || ((used_m & (1u << mi)) != 0u);
    if (!m_used) continue;
    if (bi == (int32_t)kBiPointSize && !c.opts.strip_point_size) c.has_psize_out = true;
    else if (bi == (int32_t)kBiLayer && c.opts.stage == 0u) c.has_layer_out = true;
    else if (bi == (int32_t)kBiViewportIndex && c.opts.stage == 0u) c.has_vp_out = true;
    else if (bi == (int32_t)kBiClipDistance && c.opts.stage == 0u && mi < st.members.size()) {
      c.clip_out_count = std::max(c.clip_out_count, self.dist_array_count(st.members[mi]));
    } else if (bi == (int32_t)kBiCullDistance && c.opts.stage == 0u && mi < st.members.size()) {
      c.cull_out_count = std::max(c.cull_out_count, self.dist_array_count(st.members[mi]));
    }
  }
  if (!has_any_bi && self.has_user_io_struct_loc(vid)) {
    c.out_locs.push_back(vid);
    return true;
  }
  return has_any_bi;
}

static bool sig_classify_output_var(SpvLowerer &sl, LowerCtx &c, uint32_t vid, bool used,
                                    uint32_t out_struct_mask, bs_mem::Vec<uint32_t> &out_locs,
                                    bs_mem::Vec<uint32_t> &mesh_prim_locs) {
  const SVar &v = sl.vars[vid];
  if (c.opts.stage == 6u) {
    if (!classify_mesh_output_var(sl, vid, out_locs, mesh_prim_locs)) {
      sl.fail_reason = "out_builtin"; sl.fail_code = (uint32_t)v.builtin; sl.fail_line = __LINE__;
      return false;
    }
    return true;
  }
  if (v.builtin >= 0) {
    if (v.builtin == (int32_t)kBiPosition) return true;
    if (v.builtin == (int32_t)kBiClipDistance || v.builtin == (int32_t)kBiCullDistance) {
      if (c.opts.stage == 0u && used) {
        uint32_t &dst_n = (v.builtin == (int32_t)kBiClipDistance) ? c.clip_out_count : c.cull_out_count;
        dst_n = std::max(dst_n, sl.dist_array_count(v.val_type_id));
      }
      return true;
    }
    struct OutFlagBi { uint32_t bi; uint8_t stage_req; bool LowerCtx::*flag; bool need_no_strip_psize; };
    static constexpr OutFlagBi kOutFlags[] = {
      { kBiPointSize,     255u, &LowerCtx::has_psize_out, true  },
      { kBiLayer,         0u,   &LowerCtx::has_layer_out, false },
      { kBiViewportIndex, 0u,   &LowerCtx::has_vp_out,    false },
      { kBiFragDepth,     1u,   &LowerCtx::has_depth_out, false },
      { kBiSampleMask,    1u,   &LowerCtx::has_smask_out, false },
    };
    for (const OutFlagBi &of : kOutFlags) {
      if (v.builtin == (int32_t)of.bi) {
        bool skip = (of.need_no_strip_psize && c.opts.strip_point_size) ||
                    (of.bi == kBiFragDepth && sl.early_frag_tests);
        if (used && (of.stage_req == 255u || c.opts.stage == of.stage_req) && !skip) {
          c.*(of.flag) = true;
        }
        return true;
      }
    }
    sl.fail_reason = "out_builtin"; sl.fail_code = (uint32_t)v.builtin; sl.fail_line = __LINE__;
    return false;
  }
  if (sl.types[v.val_type_id].kind == STypeKind::Struct) {
    if (!sig_classify_out_struct(sl, c, vid, out_struct_mask)) {
      sl.fail_reason = "out_struct_nopos";
      sl.fail_code = (v.location >= 0) ? (uint32_t)v.location : 999u;
      sl.fail_line = __LINE__;
      return false;
    }
    return true;
  }
  if (v.location >= 0) { out_locs.push_back(vid); return true; }
  sl.fail_reason = "out_builtin"; sl.fail_code = (uint32_t)v.builtin; sl.fail_line = __LINE__;
  return false;
}

bool is_bda_trigger_op(uint32_t op) {
  return op == OpConvertUToPtr || op == OpTraceRayKHR ||
         op == OpRayQueryGetIntersectionInstanceCustomIndexKHR ||
         op == OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR;
}

bool plan_sig_resources(SigBuildCtx &sc, ResourcePlanner &rp, StageResourcePlan &out,
                        uint32_t push_var, const bs_mem::Vec<uint32_t> &buf_vars,
                        const bs_mem::Vec<uint32_t> &tlas_vars, const bs_mem::Vec<uint32_t> &tex_vars,
                        const bs_mem::Vec<uint32_t> &bindless_vars, const bs_mem::Vec<uint32_t> &smp_vars,
                        bool uses_bda, bool rt_stg) {
  scan_dref_img_vars(sc.self, sc.fn_pos, sc.fn_end, sc.self.var_uses_dref);
  const bool uses_draw_id = !rt_stg && sc.has_bi(SpvBiSlot::DrawIndex);
  const bool uses_dbase   = !rt_stg && sc.c.opts.stage == BS_SMELTER_STAGE_CS && sc.c.opts.dispatch_base &&
                            (sc.has_bi(SpvBiSlot::Wgid) || sc.has_bi(SpvBiSlot::Gid));
  StageResourceIn rin;
  rin.push_var          = push_var;
  rin.buf_vars          = buf_vars;
  rin.tlas_vars         = tlas_vars;
  rin.tex_vars          = tex_vars;
  rin.bindless_vars     = bindless_vars;
  rin.smp_vars          = smp_vars;
  rin.uses_bda          = uses_bda;
  rin.uses_draw_id      = uses_draw_id;
  rin.uses_view_idx     = !rt_stg && sc.has_bi(SpvBiSlot::ViewIndex);
  rin.uses_dispatch_base = uses_dbase;
  rin.vb_msl_mask       = sc.vb_msl_mask;
  const bool uses_mesh_ovf = (sc.c.mesh_ovf_buf_param != UINT32_MAX || sc.c.fs_mesh_ovf_buf_param != UINT32_MAX);
  rin.reserved_buf_mask = sc.vb_msl_mask | (uses_draw_id ? (1u << 19) : 0u) |
                          (uses_dbase ? (1u << P_VK_BIND_DISPATCH_BASE_BUF_IDX) : 0u) |
                          (uses_mesh_ovf ? (1u << P_VK_BIND_MESH_OVF_BUF_IDX) : 0u);
  rin.rt_env_param      = rt_stg ? sc.c.rt_res_param : UINT32_MAX;
  return rp.plan_stage(sc.c.mod, sc.self, sc.c.opts, rin, out, sc.ptypes, sc.pmetas);
}

}  // namespace

bool SpvLowerer::setup_function_signature(LowerCtx &c, uint32_t &out_fn_pos, uint32_t &out_fn_end) {
  Module &mod = c.mod;
  const LowerOpts &opts = c.opts;
  auto &in_locs = c.in_locs;
  auto &out_locs = c.out_locs;
  auto &ret_ty = c.ret_ty;
  auto &var_to_param = c.var_to_param;
  auto &sg_lane_param = c.sg_lane_param;
  auto &sg_size_param = c.sg_size_param; auto &sg_id_param = c.sg_id_param; auto &num_sg_param = c.num_sg_param;
  auto &spec_ubo_param = c.spec_ubo_param;
  auto &var_handle = c.var_handle;
  auto &label_to_bb = c.label_to_bb;
  auto &block_count = c.block_count;
  auto &vals = c.vals;
    /* Locate entry function span and walk transitively reachable call graph to prune dead descriptors */
    uint32_t fn_pos = 0u, fn_end = 0u;
    bool uses_bda = has_bda_type();
    bool needs_sg_lane_op = false;
    bool uses_task_atomic = false;
    if (!locate_entry_span(fn_pos, fn_end)) return false;

    bs_mem::Vec<uint8_t> var_used(id_bound, 0u);
    bs_mem::Vec<uint32_t> out_struct_members(id_bound, 0u);
    {
      bs_mem::Vec<uint8_t> fn_vis(id_bound, 0u);
      bs_mem::Vec<std::pair<uint32_t, uint32_t>> spans;
      spans.push_back({fn_pos, fn_end});
      if (entry_fn_id < id_bound) fn_vis[entry_fn_id] = 1u;
      for (size_t si = 0u; si < spans.size(); si++) {
        SpvCursor scur;
        if (!spv_cursor_init_range(&scur, words, spans[si].first, spans[si].second)) continue;
        SpvInst ins;
        while (spv_cursor_next(&scur, &ins)) {
          if (is_bda_trigger_op(ins.op)) uses_bda = true;
          else if (opts.stage == BS_SMELTER_STAGE_TASK && spv_op_is_atomic(ins.op)) uses_task_atomic = true;
          else if (ins.op == OpGroupNonUniformInverseBallot || ins.op == OpGroupNonUniformBallotBitCount ||
                   ins.op == OpGroupNonUniformRotateKHR || (ins.op >= OpGroupNonUniformIAdd && ins.op <= OpGroupNonUniformQuadSwap)) {
            needs_sg_lane_op = true;
          } else if ((ins.op == OpAccessChain || ins.op == OpInBoundsAccessChain) && ins.len >= 5u) {
            uint32_t base = words[ins.pos + 3u];
            uint32_t idx0 = words[ins.pos + 4u];
            if (base < id_bound && vars[base].valid && vars[base].sc == kScOutput &&
                vars[base].val_type_id < id_bound && types[vars[base].val_type_id].kind == STypeKind::Struct) {
              if (idx0 < id_bound && consts[idx0].valid &&
                  consts[idx0].type_id < id_bound &&
                  types[consts[idx0].type_id].kind == STypeKind::Int &&
                  consts[idx0].raw_u32 < 32u) {
                out_struct_members[base] |= (1u << consts[idx0].raw_u32);
              } else {
                out_struct_members[base] = 0xFFFFFFFFu;
              }
            }
          } else if (ins.op == OpStore && ins.len >= 3u) {
            uint32_t dst = words[ins.pos + 1u];
            if (dst < id_bound && vars[dst].valid && vars[dst].sc == kScOutput &&
                vars[dst].val_type_id < id_bound && types[vars[dst].val_type_id].kind == STypeKind::Struct) {
              out_struct_members[dst] = 0xFFFFFFFFu;
            }
          } else if (ins.op == OpFunctionCall && ins.len >= 4u) {
            uint32_t callee = words[ins.pos + 3u];
            if (callee < id_bound && !fn_vis[callee]) {
              auto hit = helper_funcs.find(callee);
              if (hit != helper_funcs.end() && hit->second.end_pos > hit->second.body_pos) {
                fn_vis[callee] = 1u;
                spans.push_back({hit->second.body_pos, hit->second.end_pos});
              }
            }
          }
          mark_inst_var_refs(words, ins.pos, ins.op, ins.len, id_bound, vars, var_used);
        }
      }
    }
    /* Collect interface variables */
    uint64_t bi_mask = needs_sg_lane_op ? (1ull << (uint32_t)SpvBiSlot::SgLane) : 0ull;
    auto has_bi = [&](SpvBiSlot s) -> bool { return (bi_mask & (1ull << (uint32_t)s)) != 0ull; };
    auto set_bi = [&](SpvBiSlot s) { if (s != SpvBiSlot::None) bi_mask |= (1ull << (uint32_t)s); };
    uint32_t push_var = 0u;
    bs_mem::Vec<uint32_t> buf_vars;
    bs_mem::Vec<uint32_t> tex_vars;
    bs_mem::Vec<uint32_t> subpass_rt_in_vars;
    bs_mem::Vec<uint32_t> smp_vars;
    bs_mem::Vec<uint32_t> bindless_vars;
    bs_mem::Vec<uint32_t> tlas_vars;
    bs_mem::Vec<uint32_t> wg_vars;
    bs_mem::Vec<uint32_t> mesh_prim_locs;

    for (uint32_t vid = 1u; vid < id_bound; vid++) {
      SVar &v = vars[vid];
      if (!v.valid) continue;
      if (v.sc == kScInput) {
        if (has_multi_entry && !var_used[vid] && !entry_iface.count(vid)) continue;
        const bool has_user_loc = has_user_io_struct_loc(vid);
        if (!has_user_loc && !var_used[vid]) continue;
        if (opts.stage == 1u && sig_try_fs_dist_in(*this, c, vid, has_user_loc)) continue;
        if (v.builtin >= 0) {
          const SpvInputBuiltinSpec *bs = spv_lookup_input_builtin((uint32_t)v.builtin, opts.stage);
          if (bs) {
            set_bi(bs->slot);
            continue;
          }
        }
        if (has_user_loc) {
          if (opts.stage == 0u && !var_used[vid]) continue;
          in_locs.push_back(vid);
        } else {
          AIR_FAIL("in_builtin", (uint32_t)v.builtin); /* unsupported input builtin */
        }
      } else if (v.sc == kScOutput) {
        if (has_multi_entry && !var_used[vid] && !entry_iface.count(vid)) continue;
        if (!sig_classify_output_var(*this, c, vid, var_used[vid] != 0u || v.init_id != 0u,
                                     out_struct_members[vid], out_locs, mesh_prim_locs)) {
          return false;
        }
      } else if (v.sc == kScTaskPayloadWorkgroupEXT) {
        if (opts.stage == 5u || opts.stage == 6u) c.task_payload_var = vid;
        if (opts.stage == BS_SMELTER_STAGE_TASK && uses_task_atomic) { task_payload_atomic = true; set_bi(SpvBiSlot::Lidx); }
      } else if (v.sc == kScWorkgroup) {
        if (!var_used[vid]) continue;
        wg_vars.push_back(vid);
        if (wg_var_needs_zero_init(*this, vid)) {
          set_bi(SpvBiSlot::Lidx);
          set_bi(SpvBiSlot::Tptg);
        }
      } else if (v.sc == kScPushConstant) {
        if (!var_used[vid]) continue;
        push_var = vid;
      } else if (v.sc == kScUniform || v.sc == kScStorageBuffer) {
        if (!var_used[vid]) continue;
        buf_vars.push_back(vid);
      } else if (v.sc == kScUniformConstant) {
        if (!var_used[vid]) continue;
        const SType &vt = types[v.val_type_id];
        if (vt.kind == STypeKind::SampledImage || vt.kind == STypeKind::Image) {
          const SType &it = (vt.kind == STypeKind::SampledImage) ? types[vt.elem] : vt;
          if (!is_supported_live_image(it, id_bound, types)) {
            uint32_t ek = (it.elem < id_bound) ? (uint32_t)types[it.elem].kind : 0u;
            AIR_FAIL("img_type", (it.img_dim << 16) | (it.img_depth << 12) | (it.img_ms << 8) | (it.img_sampled << 4) | ek);
          }
          if (vt.kind == STypeKind::Image && it.img_dim == 6u && opts.stage == BS_SMELTER_STAGE_FS &&
              opts.has_subpass_fusion && !it.img_arrayed && !it.img_ms && !opts.multiview &&
              v.input_att_idx >= 0 && v.input_att_idx < 8 &&
              opts.subpass_color_in_slot[v.input_att_idx] >= 0) {
            subpass_rt_in_vars.push_back(vid);
          } else {
            if (it.img_dim == 6u && opts.stage == BS_SMELTER_STAGE_FS) { set_bi(SpvBiSlot::FragCoord); if (opts.multiview) set_bi(SpvBiSlot::ViewIndex); }
            tex_vars.push_back(vid);
          }
        } else if (vt.kind == STypeKind::Sampler) {
          smp_vars.push_back(vid);
        } else if (vt.kind == STypeKind::AccelStruct) {
          tlas_vars.push_back(vid);
        } else if (vt.kind == STypeKind::RuntimeArray ||
                   (vt.kind == STypeKind::Array && vt.count > 0u)) {
          const SType &et = types[vt.elem];
          if (et.kind == STypeKind::AccelStruct) {
            tlas_vars.push_back(vid);
          } else if (et.kind == STypeKind::Sampler) {
            smp_vars.push_back(vid);
          } else {
            const SType &it = (et.kind == STypeKind::SampledImage) ? types[et.elem] : et;
            if (is_supported_live_image(it, id_bound, types)) {
              uint32_t set = (v.desc_set >= 0) ? (uint32_t)v.desc_set : 0u;
              uint32_t bnd = (v.binding >= 0) ? (uint32_t)v.binding : 0u;
              const p_vk_kit_spirv_bind_entry_t *be = p_vk_kit_spirv_bind_map_find(opts.bind_map, opts.bind_map_count, set, bnd, 1u);
              if (smelter_img_arr_is_bindless(be, vt.kind)) {
                v.is_bindless_img = true;
                v.bindless_slice = be ? (uint32_t)be->slice_id : 0u;
                bindless_vars.push_back(vid);
              } else {
                if (it.img_dim == 6u && opts.stage == BS_SMELTER_STAGE_FS) { set_bi(SpvBiSlot::FragCoord); if (opts.multiview) set_bi(SpvBiSlot::ViewIndex); }
                tex_vars.push_back(vid);
              }
            } else {
              AIR_FAIL("arr_img_type", (uint32_t)it.kind);
            }
          }
        } else {
          AIR_FAIL("uc_var_type", (uint32_t)vt.kind);
        }
      }
    }

    if (opts.stage >= kStageCount) return false;
    const StageSigEntry &stg_ops = kStageSigOps[opts.stage];

    auto by_loc = [&](uint32_t a, uint32_t b) {
      if (vars[a].location != vars[b].location) return vars[a].location < vars[b].location;
      if (vars[a].index != vars[b].index) return vars[a].index < vars[b].index;
      return vars[a].component < vars[b].component;
    };
    bs_mem::sort(in_locs.begin(), in_locs.end(), by_loc);
    bs_mem::sort(out_locs.begin(), out_locs.end(), by_loc);
    bs_mem::sort(mesh_prim_locs.begin(), mesh_prim_locs.end(), by_loc);

    /* Build entry signature via per-stage function-pointer table */
    bs_mem::Vec<TypeId> ptypes;
    bs_mem::Vec<ParamMeta> pmetas;
    bs_mem::Vec<OutputMeta> ometas;
    TypeId i8p_const = mod.ty_ptr(mod.ty_i8(), 2u);

    SigBuildCtx sc{*this, c, bi_mask, fn_pos, fn_end, 0u, wg_vars, mesh_prim_locs, ptypes, pmetas, ometas};
    if (stg_ops.build_params && !stg_ops.build_params(sc)) return false;

    const bool rt_stg = is_rt_stage(opts.stage);
    if (!rt_stg && has_bi(SpvBiSlot::DrawIndex)) {
      c.draw_id_param = (uint32_t)ptypes.size();
      ptypes.push_back(i8p_const);
      ParamMeta pm;
      pm.kind = ParamKind::Buffer; pm.location = 19u; pm.addrspace = 2u;
      pm.elem_size = 4u; pm.elem_align = 4u; pm.type_name = "uint"; pm.arg_name = "spvDrawIndex";
      pmetas.push_back(pm);
    }
    if (!rt_stg && uses_spec_ubo) {
      spec_ubo_param = (uint32_t)ptypes.size();
      ptypes.push_back(i8p_const);
      ParamMeta pm;
      pm.kind = ParamKind::Buffer; pm.location = P_VK_BIND_SPEC_UBO_IDX; pm.addrspace = 2u;
      pm.elem_size = 8u; pm.elem_align = 8u; pm.type_name = "ulong"; pm.arg_name = "_mtlf_specs";
      pmetas.push_back(pm);
    }
    if (!rt_stg && has_bi(SpvBiSlot::SgLane) && opts.stage != BS_SMELTER_STAGE_VS) {
      sc.add_param(sg_lane_param, mod.ty_i32(), ParamKind::ThreadIndexInSimdgroup, "uint", "sg_lane");
    }
    if (!rt_stg && has_bi(SpvBiSlot::SgSize) && opts.stage != BS_SMELTER_STAGE_VS) {
      sc.add_param(sg_size_param, mod.ty_i32(), ParamKind::ThreadsPerSimdgroup, "uint", "sg_size");
    }
    const bool is_tg_stage = (opts.stage == BS_SMELTER_STAGE_CS ||
                              opts.stage == BS_SMELTER_STAGE_TASK ||
                              opts.stage == BS_SMELTER_STAGE_MESH);
    if (has_bi(SpvBiSlot::SgId) && is_tg_stage) {
      sc.add_param(sg_id_param, mod.ty_i32(), ParamKind::SimdgroupIndexInThreadgroup, "uint", "sg_id");
    }
    if (has_bi(SpvBiSlot::NumSg) && is_tg_stage) {
      sc.add_param(num_sg_param, mod.ty_i32(), ParamKind::SimdgroupsPerThreadgroup, "uint", "num_sg");
    }
    ResourcePlanner res_planner;
    StageResourcePlan res_plan;
    if (!plan_sig_resources(sc, res_planner, res_plan, push_var, buf_vars, tlas_vars,
                            tex_vars, bindless_vars, smp_vars, uses_bda, rt_stg)) {
      return false;
    }

    /* Build entry return type & outputs via per-stage table */
    ret_ty = mod.ty_void();
    if (!stg_ops.build_outputs(sc)) return false;
    if (!subpass_rt_in_vars.empty()) sig_bind_subpass_rt_inputs(sc, subpass_rt_in_vars);
    c.fn = mod.add_entry(opts.entry_name, stg_ops.mir_stage, ret_ty, ptypes, pmetas, ometas);
    mod.funcs[c.fn.id].float_ctrl_mask = float_ctrl_mask; if (stg_ops.post_entry) stg_ops.post_entry(sc);
    c.b_ptr = bs_mem::make_unique<Builder>(mod, c.fn);
    Builder &b = *c.b_ptr;
    if ((opts.stage == BS_SMELTER_STAGE_VS || rt_stg) && has_bi(SpvBiSlot::SgLane)) {
      c.vs_sg_lane_val = synthesize_vs_subgroup_lane_id(c);
    }

    /* Materialize resource handles (discrete params, threadgroup globals, Tier 2 argbuf, or overflow loads) */
    for (const auto &kv : var_to_param) var_handle[kv.first] = b.param(kv.second);
    res_planner.bind_stage(mod, b, res_plan, c);
    bind_task_payload_handle(*this, c);
    if (!bind_and_zero_init_wg_vars(*this, c, wg_vars)) return false;
    if (opts.out_used_ovf) *opts.out_used_ovf = (res_plan.used_ovf ? 1u : 0u) | (c.mesh_prim_spill_first != UINT32_MAX ? 2u : 0u);
    if (opts.out_used_bindless) *opts.out_used_bindless = res_plan.used_bindless ? 1u : 0u;
    if (opts.out_used_bda) *opts.out_used_bda = res_plan.used_bda ? 1u : 0u;

    /* Pre-map all OpLabels in entry function to MIR BlockIds */
    bool first_label = true;
    {
      SpvCursor lcur;
      if (!spv_cursor_init_range(&lcur, words, fn_pos, fn_end)) return false;
      SpvInst lins;
      while (spv_cursor_next(&lcur, &lins)) {
        if (lins.op == OpLabel && lins.len >= 2u) {
          BlockId bb = b.new_block();
          if (first_label) { c.first_spv_bb = bb; first_label = false; }
          label_to_bb[words[lins.pos + 1u]] = bb;
          block_count++;
        }
      }
      if (lcur.error) return false;
    }
    if (block_count == 0u) return false;

    /* Prepare SSA value table */
    vals.assign(id_bound, MVal{});
    for (uint32_t cid = 1u; cid < id_bound; cid++) {
      if (hw_fc_slot[cid] >= 0 && consts[cid].valid) {
        uint32_t tid = consts[cid].type_id;
        const SType &st = types[tid];
        uint32_t sid = (uint32_t)hw_fc_slot[cid];
        FcType fct = (st.kind == STypeKind::Bool) ? FcType::Bool
                   : (st.kind == STypeKind::Float) ? FcType::Float
                   : (st.is_signed ? FcType::Int : FcType::UInt);
        uint32_t fc_i = mod.add_func_constant(sid, fct, "sc_" + bs_mem::to_str(sid));
        ValueId lv = b.load_fc(fc_i);
        if (st.kind == STypeKind::Bool) lv = b.icmp(ICmpPred::Ne, lv, mod.c_i8(0u));
        vals[cid] = MVal::scalar(tid, lv);
      } else if (consts[cid].valid) {
        vals[cid] = materialize_const(mod, b, cid);
      } else if (spec_ubo_slot[cid] >= 0 && spec_ubo_param != UINT32_MAX) {
        uint32_t ubo_base = (opts.stage == 1u) ? P_VK_BIND_MAX_SPECS : 0u;
        uint32_t boff = (ubo_base + (uint32_t)spec_ubo_slot[cid]) * 8u;
        uint32_t tid = spec_ubo_type[cid];
        const SType &st = types[tid];
        ValueId raw64 = emit_buf_load(mod, b, b.param(spec_ubo_param), 2u, mod.c_i32((int32_t)boff), mod.ty_i64(), 8u);
        ValueId sv;
        if (st.kind == STypeKind::Bool) {
          sv = b.icmp(ICmpPred::Ne, raw64, mod.c_i64(0));
        } else if (st.kind == STypeKind::Float) {
          sv = (st.bits == 64u) ? raw64 : b.cast(Op::BitCast, b.cast(Op::Trunc, raw64, st.bits == 16u ? mod.ty_i16() : mod.ty_i32()), st.bits == 16u ? mod.ty_half() : mod.ty_float());
        } else if (st.kind == STypeKind::Int) {
          if (st.bits == 8u)       sv = b.cast(Op::Trunc, raw64, mod.ty_i8());
          else if (st.bits == 16u) sv = b.cast(Op::Trunc, raw64, mod.ty_i16());
          else if (st.bits == 64u) sv = raw64;
          else                     sv = b.cast(Op::Trunc, raw64, mod.ty_i32());
        }
        if (!sv.valid()) AIR_FAIL("spec_ubo_ty", (uint32_t)st.kind);
        vals[cid] = MVal::scalar(tid, sv);
      }
    }
    for (const DeferredSpecOp &d : deferred_spec_ops) {
      if (!eval_deferred_spec_op(*this, c, d)) return false;
    }

  out_fn_pos = fn_pos;
  out_fn_end = fn_end;
  return true;
}

}  // namespace forge_air
