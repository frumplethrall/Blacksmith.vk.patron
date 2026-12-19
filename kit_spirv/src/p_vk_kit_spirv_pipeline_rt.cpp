/*
 * patrons/vk.patron/kit_spirv/src/p_vk_kit_spirv_pipeline_rt.cpp
 * Monolithic zero-VFT Vulkan RT compute kernel lowering (rt_mono_vk, Stage::Kernel).
 *
 * Inlines RGEN + live RAHIT/RINT/RCHIT/RMISS stages directly into a single Metal 4
 * compute kernel sharing the exact [[buffer(20)]] RtEnv + gid ABI of rt_dispatch_vk,
 * eliminating MTLVisibleFunctionTable indirect calls and escaping RtCtx/payload spills.
 */
#include "p_vk_kit_spirv_internal.hpp"

namespace forge_air {

namespace {

constexpr int32_t  kRtMonoSbtMagic   = 0x42535254; /* "BSRT" */
constexpr uint32_t kRtMonoMaxDepth   = 4u;
constexpr uint32_t kRtMonoRtEnvSlot  = 20u;

struct MonoRtStage {
  bool                        live   = false;
  uint32_t                    stage  = 0u;
  uint32_t                    fn_pos = 0u;
  uint32_t                    fn_end = 0u;
  LowerOpts                   opts{};
  bs_mem::Unique<SpvLowerer>  spv;
  StageResourcePlan           plan{};
};

struct MonoRtSgUsage {
  bool lane   = false;
  bool size   = false;
  bool sg_id  = false;
  bool num_sg = false;
};

struct MonoRtHost {
  Module                 &mod;
  FuncId                  fn{};
  ResourcePlanner         rp{};
  bs_mem::Vec<MonoRtStage> stages;
  bs_mem::Vec<ValueId>    entry_rqs;
  uint32_t                sg_lane_param = UINT32_MAX;
  uint32_t                sg_size_param = UINT32_MAX;
  uint32_t                sg_id_param   = UINT32_MAX;
  uint32_t                num_sg_param  = UINT32_MAX;
  uint32_t                inline_depth  = 0u;
  StageFailInfo          *fail_info     = nullptr;

  explicit MonoRtHost(Module &m) : mod(m) {}
};

bool mono_fail(StageFailInfo *fi, const char *reason, uint32_t code, uint32_t line,
               const bs_mem::Str *detail = nullptr) {
  if (fi) {
    fi->reason = reason;
    fi->code   = code;
    fi->line   = line;
    if (detail) fi->detail = *detail;
  }
  return false;
}

bool mono_is_allowed_stage(uint32_t stage) {
  return stage >= BS_SMELTER_STAGE_RGEN && stage <= BS_SMELTER_STAGE_RINT;
}

bool mono_prescan_stages(const RtMonoCompileIn &in, bs_mem::Vec<uint8_t> &out_live,
                         uint32_t &out_ctx_mask, uint32_t &out_hints, StageFailInfo *fi) {
  if (!in.stages || in.stage_count == 0u || in.stage_count > P_VK_KIT_SPIRV_MAX_RT_MONO_STAGES) {
    return mono_fail(fi, "rt_mono_count", in.stage_count, __LINE__);
  }
  out_live.assign(in.stage_count, 0u);
  uint32_t rgen_cnt = 0u, live_rint = 0u, live_rahit = 0u, live_rmiss = 0u;
  uint32_t scanned_ctx = 0u;
  for (uint32_t i = 0u; i < in.stage_count; i++) {
    const p_vk_kit_spirv_rt_mono_stage_t &st = in.stages[i];
    if (!st.words || st.word_count < 6u || !mono_is_allowed_stage(st.stage)) {
      return mono_fail(fi, "rt_mono_stage", st.stage, __LINE__);
    }
    p_vk_kit_spirv_rt_stage_info_t info{};
    if (!p_vk_kit_spirv_scan_rt_stage(st.words, st.word_count, st.stage, st.spv_entry_name, &info)) {
      return mono_fail(fi, "rt_mono_scan", st.stage, __LINE__);
    }
    if (st.stage != BS_SMELTER_STAGE_RGEN && info.has_trace != 0u) {
      return mono_fail(fi, "rt_mono_nested_trace", st.stage, __LINE__);
    }
    if (st.stage == BS_SMELTER_STAGE_RMISS && info.is_noop != 0u) continue;
    out_live[i] = 1u;
    if (st.stage == BS_SMELTER_STAGE_RGEN) rgen_cnt++;
    else scanned_ctx |= info.ctx_need_mask;
    if (st.stage == BS_SMELTER_STAGE_RINT)  live_rint++;
    if (st.stage == BS_SMELTER_STAGE_RAHIT) live_rahit++;
    if (st.stage == BS_SMELTER_STAGE_RMISS) live_rmiss++;
  }
  if (rgen_cnt == 0u) return mono_fail(fi, "rt_mono_no_rgen", 0u, __LINE__);

  out_ctx_mask = (in.rt_ctx_need_mask != 0u) ? in.rt_ctx_need_mask : (scanned_ctx | P_VK_RT_CTX_NEED_KNOWN);
  out_hints = in.rt_pipe_hints;
  if (live_rint == 0u)  out_hints |= P_VK_RT_PIPE_HINT_NO_RINT;
  if (live_rahit == 0u) out_hints |= P_VK_RT_PIPE_HINT_NO_RAHIT;
  if (live_rmiss == 0u) out_hints |= P_VK_RT_PIPE_HINT_NO_LIVE_RMISS;
  return true;
}

void mono_scan_sg_usage(const SpvLowerer &spv, uint32_t fn_pos, uint32_t fn_end,
                        const bs_mem::Vec<uint8_t> &var_used, MonoRtSgUsage &sg) {
  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    if (!var_used[vid] || !spv.vars[vid].valid || spv.vars[vid].sc != kScInput) continue;
    int32_t bi = spv.vars[vid].builtin;
    if (bi == (int32_t)kBiSubgroupLocalInvocationId ||
        (bi >= (int32_t)kBiSubgroupEqMask && bi <= (int32_t)kBiSubgroupLtMask)) sg.lane = true;
    else if (bi == (int32_t)kBiSubgroupSize) sg.size = true;
    else if (bi == (int32_t)kBiSubgroupId)   sg.sg_id = true;
    else if (bi == (int32_t)kBiNumSubgroups) sg.num_sg = true;
  }
  bs_mem::Vec<uint8_t> fn_vis(spv.id_bound, 0u);
  bs_mem::Vec<std::pair<uint32_t, uint32_t>> spans;
  spans.push_back({fn_pos, fn_end});
  if (spv.entry_fn_id < spv.id_bound) fn_vis[spv.entry_fn_id] = 1u;
  for (size_t si = 0u; si < spans.size(); si++) {
    SpvCursor cur;
    if (!spv_cursor_init_range(&cur, spv.words, spans[si].first, spans[si].second)) continue;
    SpvInst ins;
    while (spv_cursor_next(&cur, &ins)) {
      if (ins.op == OpGroupNonUniformInverseBallot || ins.op == OpGroupNonUniformBallotBitCount ||
          ins.op == OpGroupNonUniformRotateKHR ||
          (ins.op >= OpGroupNonUniformIAdd && ins.op <= OpGroupNonUniformQuadSwap)) {
        sg.lane = true;
      } else if (ins.op == OpFunctionCall && ins.len >= 4u) {
        uint32_t callee = spv.words[ins.pos + 3u];
        if (callee < spv.id_bound && !fn_vis[callee]) {
          auto hit = spv.helper_funcs.find(callee);
          if (hit != spv.helper_funcs.end() && hit->second.end_pos > hit->second.body_pos) {
            fn_vis[callee] = 1u;
            spans.push_back({hit->second.body_pos, hit->second.end_pos});
          }
        }
      }
    }
  }
}

bool mono_collect_stage_res(SpvLowerer &spv, const LowerOpts &opts, uint32_t fn_pos, uint32_t fn_end,
                            const bs_mem::Vec<uint8_t> &var_used, StageResourceIn &rin, StageFailInfo *fi) {
  scan_dref_img_vars(spv, fn_pos, fn_end, spv.var_uses_dref);
  rin.rt_env_param  = 0u;
  rin.plan_pull_vtx = false;
  rin.plan_draw_id  = false;
  rin.strict_errors = true;

  for (uint32_t vid = 1u; vid < spv.id_bound; vid++) {
    SVar &v = spv.vars[vid];
    if (!v.valid || !var_used[vid]) continue;
    if (v.sc == kScWorkgroup || v.sc == kScTaskPayloadWorkgroupEXT) {
      return mono_fail(fi, "rt_mono_wg_var", v.sc, __LINE__);
    }
    if (v.sc == kScPushConstant) { rin.push_var = vid; continue; }
    if (v.sc == kScUniform || v.sc == kScStorageBuffer) { rin.buf_vars.push_back(vid); continue; }
    if (v.sc != kScUniformConstant) continue;
    const SType &vt = spv.types[v.val_type_id];
    if (vt.kind == STypeKind::AccelStruct) { rin.tlas_vars.push_back(vid); continue; }
    if (vt.kind == STypeKind::Sampler)     { rin.smp_vars.push_back(vid); continue; }
    if (vt.kind == STypeKind::SampledImage || vt.kind == STypeKind::Image) {
      const SType &it = (vt.kind == STypeKind::SampledImage) ? spv.types[vt.elem] : vt;
      if (!is_supported_live_image(it, spv.id_bound, spv.types)) {
        return mono_fail(fi, "rt_mono_img_ty", it.img_dim, __LINE__);
      }
      rin.tex_vars.push_back(vid);
      continue;
    }
    if (vt.kind == STypeKind::Array || vt.kind == STypeKind::RuntimeArray) {
      const SType &et = spv.types[vt.elem];
      if (et.kind == STypeKind::AccelStruct) { rin.tlas_vars.push_back(vid); continue; }
      if (et.kind == STypeKind::Sampler)     { rin.smp_vars.push_back(vid); continue; }
      const SType &it = (et.kind == STypeKind::SampledImage) ? spv.types[et.elem] : et;
      if (!is_supported_live_image(it, spv.id_bound, spv.types)) {
        return mono_fail(fi, "rt_mono_arr_img", (uint32_t)it.kind, __LINE__);
      }
      uint32_t set = (v.desc_set >= 0) ? (uint32_t)v.desc_set : 0u;
      uint32_t bnd = (v.binding >= 0) ? (uint32_t)v.binding : 0u;
      const p_vk_kit_spirv_bind_entry_t *be = p_vk_kit_spirv_bind_map_find(opts.bind_map, opts.bind_map_count, set, bnd, 1u);
      if (smelter_img_arr_is_bindless(be, vt.kind)) {
        v.is_bindless_img = true;
        v.bindless_slice  = be ? (uint32_t)be->slice_id : 0u;
        rin.bindless_vars.push_back(vid);
      } else {
        rin.tex_vars.push_back(vid);
      }
      continue;
    }
    return mono_fail(fi, "rt_mono_uc_ty", (uint32_t)vt.kind, __LINE__);
  }
  return true;
}

bool mono_rt_inline_cb(void *user, LowerCtx &caller, uint32_t target_stage,
                       ValueId vft_idx, ValueId pl_ptr, ValueId ctx_ptr, ValueId parent_rq);

bool emit_inline_rt_stage(MonoRtHost &host, Builder &caller_b, uint32_t target_stage,
                          ValueId vft_idx, ValueId pl_ptr, ValueId ctx_ptr,
                          ValueId parent_rq, BlockId &out_cur_bb) {
  if (host.inline_depth >= kRtMonoMaxDepth) {
    return mono_fail(host.fail_info, "rt_mono_depth", target_stage, __LINE__);
  }
  bs_mem::Vec<uint32_t> matches;
  for (uint32_t i = 0u; i < (uint32_t)host.stages.size(); i++) {
    if (host.stages[i].live && host.stages[i].stage == target_stage) matches.push_back(i);
  }
  if (matches.empty()) {
    out_cur_bb = caller_b.current_block();
    return true;
  }

  Module &mod = host.mod;
  BlockId done_bb = caller_b.new_block();
  const bool allow_child_dispatch = (target_stage == BS_SMELTER_STAGE_RGEN ||
                                     target_stage == BS_SMELTER_STAGE_RINT);

  for (size_t m = 0u; m < matches.size(); m++) {
    uint32_t si = matches[m];
    MonoRtStage &ms = host.stages[si];
    BlockId case_bb = caller_b.new_block();
    BlockId next_bb = (m + 1u < matches.size()) ? caller_b.new_block() : done_bb;
    caller_b.cond_br(caller_b.icmp(ICmpPred::Eq, vft_idx, mod.c_i32((int32_t)si)), case_bb, next_bb);

    LowerCtx child(mod, ms.opts);
    child.fn             = host.fn;
    child.b_ptr          = bs_mem::make_unique<Builder>(mod, host.fn);
    child.b_ptr->set_block(case_bb);
    child.cur_bb         = case_bb;
    child.embed_mode     = true;
    child.embed_ret_bb   = done_bb;
    child.rt_res_param   = 0u;
    child.rt_pl_val      = pl_ptr;
    child.rt_ctx_val     = ctx_ptr;
    child.rt_parent_rq   = parent_rq;
    child.host_entry_rqs = &host.entry_rqs;
    child.sg_lane_param  = host.sg_lane_param;
    child.sg_size_param  = host.sg_size_param;
    child.sg_id_param    = host.sg_id_param;
    child.num_sg_param   = host.num_sg_param;
    if (allow_child_dispatch) {
      child.rt_inline_call_fn  = mono_rt_inline_cb;
      child.rt_inline_call_ctx = &host;
    }

    init_embedded_stage_ctx(*ms.spv, child, host.rp, ms.plan, false);
    ms.spv->init_rt_vars(child);
    host.inline_depth++;
    bool ok = ms.spv->lower_embedded_body(child, ms.fn_pos, ms.fn_end);
    host.inline_depth--;
    if (!ok) {
      return mono_fail(host.fail_info, ms.spv->fail_reason ? ms.spv->fail_reason : "rt_mono_lower",
                       ms.spv->fail_code, ms.spv->fail_line ? ms.spv->fail_line : __LINE__,
                       &ms.spv->fail_detail);
    }
    if (!child.bb_terminated) child.b_ptr->br(done_bb);
    if (m + 1u < matches.size()) caller_b.set_block(next_bb);
  }

  caller_b.set_block(done_bb);
  out_cur_bb = done_bb;
  return true;
}

bool mono_rt_inline_cb(void *user, LowerCtx &caller, uint32_t target_stage,
                       ValueId vft_idx, ValueId pl_ptr, ValueId ctx_ptr, ValueId parent_rq) {
  auto *host = static_cast<MonoRtHost *>(user);
  BlockId after_bb{};
  if (!emit_inline_rt_stage(*host, *caller.b_ptr, target_stage, vft_idx, pl_ptr, ctx_ptr, parent_rq, after_bb)) {
    return false;
  }
  caller.cur_bb = after_bb;
  return true;
}

void mono_add_kernel_params(Module &mod, const MonoRtSgUsage &sg, MonoRtHost &host,
                            bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas) {
  ptypes.push_back(mod.ty_ptr(mod.ty_i8(), 2u));
  ParamMeta epm;
  epm.kind = ParamKind::Buffer; epm.location = kRtMonoRtEnvSlot; epm.addrspace = 2u;
  epm.elem_size = 256u; epm.elem_align = 16u; epm.type_name = "RtEnv"; epm.arg_name = "rt_env";
  pmetas.push_back(epm);

  ptypes.push_back(mod.ty_i3());
  ParamMeta gpm;
  gpm.kind = ParamKind::ThreadPosInGrid; gpm.type_name = "uint3"; gpm.arg_name = "gid";
  pmetas.push_back(gpm);

  auto add_sg = [&](uint32_t &slot, ParamKind pk, const char *anm) {
    slot = (uint32_t)ptypes.size();
    ptypes.push_back(mod.ty_i32());
    ParamMeta pm;
    pm.kind = pk; pm.type_name = "uint"; pm.arg_name = anm;
    pmetas.push_back(pm);
  };
  if (sg.lane)   add_sg(host.sg_lane_param, ParamKind::ThreadIndexInSimdgroup,      "sg_lane");
  if (sg.size)   add_sg(host.sg_size_param, ParamKind::ThreadsPerSimdgroup,         "sg_size");
  if (sg.sg_id)  add_sg(host.sg_id_param,   ParamKind::SimdgroupIndexInThreadgroup, "sg_id");
  if (sg.num_sg) add_sg(host.num_sg_param,  ParamKind::SimdgroupsPerThreadgroup,    "num_sg");
}

bool mono_parse_and_plan(const RtMonoCompileIn &in, const bs_mem::Vec<uint8_t> &live,
                         uint32_t ctx_mask, uint32_t hints, MonoRtHost &host,
                         bs_mem::Vec<TypeId> &ptypes, bs_mem::Vec<ParamMeta> &pmetas,
                         uint8_t &out_fctrl, RtMonoCompileOut &out) {
  bs_mem::Vec<bs_mem::Vec<uint8_t>> stage_var_used(in.stage_count);
  bs_mem::Vec<StageResourceIn> stage_rin(in.stage_count);
  MonoRtSgUsage sg{};
  host.stages.resize(in.stage_count);
  out_fctrl = 0u;

  for (uint32_t i = 0u; i < in.stage_count; i++) {
    if (!live[i]) continue;
    const p_vk_kit_spirv_rt_mono_stage_t &st = in.stages[i];
    MonoRtStage &ms = host.stages[i];
    ms.live  = true;
    ms.stage = st.stage;
    ms.opts.shader_vt        = in.shader_vt;
    ms.opts.stage            = st.stage;
    ms.opts.spv_entry_name   = (st.spv_entry_name && st.spv_entry_name[0] != '\0') ? st.spv_entry_name : nullptr;
    ms.opts.spec_count       = (st.spec_count <= P_VK_BIND_MAX_SPECS) ? st.spec_count : P_VK_BIND_MAX_SPECS;
    ms.opts.specs            = (ms.opts.spec_count > 0u) ? st.specs : nullptr;
    ms.opts.bind_map_count   = (in.bind_map && in.bind_map_count > 0u) ? in.bind_map_count : 0u;
    ms.opts.bind_map         = (ms.opts.bind_map_count > 0u) ? in.bind_map : nullptr;
    ms.opts.argbuf_set_mask  = in.argbuf_set_mask;
    ms.opts.robust_flags     = st.robust_flags;
    ms.opts.rt_ctx_need_mask = ctx_mask;
    ms.opts.rt_pipe_hints    = hints;
    ms.opts.opt_level        = in.opt_level;
    ms.opts.strict_verify    = in.strict_verify;

    ms.spv = bs_mem::make_unique<SpvLowerer>();
    if (!ms.spv->parse(st.words, st.word_count, ms.opts) ||
        !ms.spv->locate_entry_span(ms.fn_pos, ms.fn_end)) {
      return mono_fail(host.fail_info, ms.spv->fail_reason ? ms.spv->fail_reason : "rt_mono_parse",
                       ms.spv->fail_code, ms.spv->fail_line ? ms.spv->fail_line : __LINE__,
                       &ms.spv->fail_detail);
    }
    if (ms.spv->uses_spec_ubo || ms.spv->uses_hw_fc) {
      return mono_fail(host.fail_info, "rt_mono_dyn_spec", st.stage, __LINE__);
    }
    out_fctrl |= ms.spv->float_ctrl_mask;
    bool dummy_did = false;
    scan_stage_var_refs(*ms.spv, ms.fn_pos, ms.fn_end, stage_var_used[i], stage_rin[i].uses_bda, dummy_did);
    mono_scan_sg_usage(*ms.spv, ms.fn_pos, ms.fn_end, stage_var_used[i], sg);
    if (!mono_collect_stage_res(*ms.spv, ms.opts, ms.fn_pos, ms.fn_end, stage_var_used[i], stage_rin[i], host.fail_info)) {
      return false;
    }
  }

  mono_add_kernel_params(host.mod, sg, host, ptypes, pmetas);
  host.rp.rt_env_param = 0u;
  for (uint32_t i = 0u; i < in.stage_count; i++) {
    if (!host.stages[i].live) continue;
    MonoRtStage &ms = host.stages[i];
    if (!host.rp.plan_stage(host.mod, *ms.spv, ms.opts, stage_rin[i], ms.plan, ptypes, pmetas)) {
      return mono_fail(host.fail_info, ms.spv->fail_reason ? ms.spv->fail_reason : "rt_mono_res",
                       ms.spv->fail_code, ms.spv->fail_line ? ms.spv->fail_line : __LINE__,
                       &ms.spv->fail_detail);
    }
    if (ms.plan.used_ovf)      out.used_ovf = 1u;
    if (ms.plan.used_bindless) out.used_bindless = 1u;
    if (ms.plan.used_bda)      out.used_bda = 1u;
  }
  return true;
}

}  // namespace

bool lower_rt_mono_module(const RtMonoCompileIn &in, Module &mod,
                          RtMonoCompileOut &out, StageFailInfo *fail_info) {
  bs_mem::Vec<uint8_t> live;
  uint32_t ctx_mask = 0u, hints = 0u;
  if (!mono_prescan_stages(in, live, ctx_mask, hints, fail_info)) return false;

  MonoRtHost host{mod};
  host.fail_info = fail_info;
  bs_mem::Vec<TypeId> ptypes;
  bs_mem::Vec<ParamMeta> pmetas;
  uint8_t fctrl = 0u;
  if (!mono_parse_and_plan(in, live, ctx_mask, hints, host, ptypes, pmetas, fctrl, out)) return false;

  const char *entry_nm = (in.entry_name && in.entry_name[0] != '\0') ? in.entry_name : "rt_mono_vk";
  host.fn = mod.add_entry(entry_nm, Stage::Kernel, mod.ty_void(), ptypes, pmetas, {});
  mod.funcs[host.fn.id].float_ctrl_mask = fctrl;

  Builder b(mod, host.fn);
  TypeId i8p0 = mod.ty_ptr(mod.ty_i8(), 0u);
  TypeId i8p1 = mod.ty_ptr(mod.ty_i8(), 1u);
  BlockId chk_bb = b.new_block(), run_bb = b.new_block(), exit_bb = b.new_block();

  ValueId env = b.param(0u), gid = b.param(1u);
  ValueId gx = b.extract_elt(gid, 0u), gy = b.extract_elt(gid, 1u), gz = b.extract_elt(gid, 2u);
  ValueId lw = emit_buf_load(mod, b, env, 2u, mod.c_i32(176), mod.ty_i32(), 4u);
  ValueId lh = emit_buf_load(mod, b, env, 2u, mod.c_i32(180), mod.ty_i32(), 4u);
  ValueId ld = emit_buf_load(mod, b, env, 2u, mod.c_i32(184), mod.ty_i32(), 4u);
  ValueId in_b = b.binop(Op::And, b.icmp(ICmpPred::ULt, gx, lw),
                 b.binop(Op::And, b.icmp(ICmpPred::ULt, gy, lh), b.icmp(ICmpPred::ULt, gz, ld)));
  ValueId rgen64 = emit_buf_load(mod, b, env, 2u, mod.c_i32(112), mod.ty_i64(), 8u);
  b.cond_br(b.binop(Op::And, in_b, b.icmp(ICmpPred::Ne, rgen64, mod.c_i64(0))), chk_bb, exit_bb);

  b.set_block(chk_bb);
  ValueId rp    = b.cast(Op::IntToPtr, rgen64, i8p1);
  ValueId magic = emit_buf_load(mod, b, rp, 1u, mod.c_i32(0), mod.ty_i32(), 4u);
  ValueId gidx  = emit_buf_load(mod, b, rp, 1u, mod.c_i32(24), mod.ty_i32(), 4u);
  ValueId vcnt  = emit_buf_load(mod, b, env, 2u, mod.c_i32(168), mod.ty_i32(), 4u);
  ValueId ok    = b.binop(Op::And, b.icmp(ICmpPred::Eq, magic, mod.c_i32(kRtMonoSbtMagic)),
                          b.icmp(ICmpPred::ULt, gidx, vcnt));
  b.cond_br(ok, run_bb, exit_bb);

  b.set_block(run_bb);
  ValueId pl  = b.cast(Op::BitCast, b.alloca_entry(mod.ty_array(mod.ty_i8(), 16u), 16u), i8p0);
  ValueId ctx = b.cast(Op::BitCast, b.alloca_entry(mod.ty_array(mod.ty_i8(), 384u), 16u), i8p0);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(0),   gx, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(4),   gy, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(8),   gz, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(12),  mod.c_i32(0), 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(16),  lw, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(20),  lh, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(24),  ld, 4u);
  emit_buf_store(mod, b, ctx, 0u, mod.c_i32(320), b.binop(Op::Add, rgen64, mod.c_i64(32)), 8u);

  BlockId after_rgen{};
  if (!emit_inline_rt_stage(host, b, BS_SMELTER_STAGE_RGEN, gidx, pl, ctx, ValueId{}, after_rgen)) {
    return false;
  }
  b.br(exit_bb);

  b.set_block(exit_bb);
  if (!host.entry_rqs.empty()) {
    FuncId dfn = mod.declare_func("air.deallocate_intersection_query.instancing.triangle_data",
                                  mod.ty_void(), {mod.ty_ray_query_ptr()});
    for (ValueId q : host.entry_rqs) b.call(dfn, {q}, false);
  }
  b.ret_void();
  return true;
}

}  // namespace forge_air
