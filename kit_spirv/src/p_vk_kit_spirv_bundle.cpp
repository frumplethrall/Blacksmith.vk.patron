/*
 * Blacksmith/smelter/src/smelter_bundle.cpp
 * Layer 4b: Pure-buffer binary replay bundle (.dairreq) serializer and replayer.
 *
 * Conceals binary wire layout behind 5 Tell-Don't-Ask commands so subsys_vk and
 * offline replay tools share one single-source-of-truth format without format drift.
 * Zero file I/O, zero env reads, zero raw libc heap/copy calls (Gate A1b & A10).
 */
#include "p_vk_kit_spirv.h"
#include "bs_bellows_mem_cpp.hpp"

namespace {

constexpr uint32_t kDairBundleMagic = 0x52494144u; /* "DAIR" */
constexpr uint32_t kDairBundleVer   = 1u;

struct SmelterBundleHdr {
  uint32_t magic;
  uint32_t version;
  uint32_t kind;
  uint32_t primary_stage;
  uint32_t meta_bytes;
  uint32_t has_pull_vtx;
  uint32_t bind_map_count;
  uint32_t pad0;
  uint32_t word_counts[4];
};

struct StageMetaPod {
  uint32_t                stage;
  uint32_t                flip_y;
  uint32_t                argbuf_set_mask;
  uint32_t                spec_ubo_mode;
  uint32_t                hw_spec_const_mode;
  uint32_t                disable_rasterization;
  uint8_t                 fs_att_class[8];
  uint8_t                 fs_att_logic_fmt[8];
  uint8_t                 logic_op_enable;
  uint8_t                 logic_op;
  uint8_t                 logic_pad[2];
  uint32_t                spec_count;
  uint32_t                robust_flags;
  uint32_t                sample_shading;
  uint32_t                sample_mask_kill;
  uint32_t                multiview;
  p_vk_kit_spirv_spec_const_t specs[P_VK_BIND_MAX_SPECS];
};

struct GfxPairMetaPod {
  StageMetaPod vs;
  StageMetaPod fs;
  uint32_t     color_att_mask;
  uint32_t     provoking_flat_mask;
};

struct TessMetaPod {
  uint32_t                patch_control_points;
  uint32_t                tess_domain_origin;
  uint32_t                argbuf_set_mask;
  uint32_t                vs_spec_count;
  uint32_t                tcs_spec_count;
  uint32_t                tes_spec_count;
  p_vk_kit_spirv_spec_const_t vs_specs[P_VK_BIND_MAX_SPECS];
  p_vk_kit_spirv_spec_const_t tcs_specs[P_VK_BIND_MAX_SPECS];
  p_vk_kit_spirv_spec_const_t tes_specs[P_VK_BIND_MAX_SPECS];
};

struct GsMetaPod {
  uint32_t                flip_y;
  uint32_t                argbuf_set_mask;
  uint32_t                vs_spec_count;
  uint32_t                gs_spec_count;
  p_vk_kit_spirv_spec_const_t vs_specs[P_VK_BIND_MAX_SPECS];
  p_vk_kit_spirv_spec_const_t gs_specs[P_VK_BIND_MAX_SPECS];
};

void fill_stage_pod(bs_mem_t *mem, const p_vk_kit_spirv_stage_req_t &req, StageMetaPod &pod) {
  (void)bs_mem_zero(mem, &pod, sizeof(pod));
  pod.stage                 = req.stage;
  pod.flip_y                = req.flip_y;
  pod.argbuf_set_mask       = req.argbuf_set_mask;
  pod.spec_ubo_mode         = req.spec_ubo_mode;
  pod.hw_spec_const_mode    = req.hw_spec_const_mode;
  pod.disable_rasterization = (req.disable_rasterization ? 1u : 0u) | (req.strip_point_size ? 2u : 0u) |
                              (req.dispatch_base ? 4u : 0u);
  pod.robust_flags          = req.robust_flags;
  pod.sample_shading        = req.sample_shading;
  pod.sample_mask_kill      = req.sample_mask_kill;
  pod.multiview             = req.multiview;
  for (uint32_t i = 0u; i < 8u; i++) {
    pod.fs_att_class[i]     = req.fs_att_class[i];
    pod.fs_att_logic_fmt[i] = req.fs_att_logic_fmt[i];
  }
  pod.logic_op_enable = req.logic_op_enable;
  pod.logic_op        = req.logic_op;
  pod.spec_count = (req.spec_count <= P_VK_BIND_MAX_SPECS) ? req.spec_count : P_VK_BIND_MAX_SPECS;
  if (pod.spec_count > 0u) {
    (void)bs_mem_copy(mem, pod.specs, sizeof(pod.specs), req.specs,
                      static_cast<size_t>(pod.spec_count) * sizeof(pod.specs[0]));
  }
}

void restore_stage_req(bs_mem_t *mem, const StageMetaPod &pod,
                       const uint32_t *words, uint32_t wc,
                       const p_vk_kit_spirv_pull_vtx_t *pv,
                       const p_vk_kit_spirv_bind_entry_t *bm, uint32_t bm_cnt,
                       p_vk_kit_spirv_stage_req_t &req) {
  (void)bs_mem_zero(mem, &req, sizeof(req));
  req.words                 = words;
  req.word_count            = wc;
  req.stage                 = pod.stage;
  req.flip_y                = pod.flip_y;
  req.argbuf_set_mask       = pod.argbuf_set_mask;
  req.spec_ubo_mode         = pod.spec_ubo_mode;
  req.hw_spec_const_mode    = pod.hw_spec_const_mode;
  req.disable_rasterization = (pod.disable_rasterization & 1u) ? 1u : 0u;
  req.strip_point_size      = (pod.disable_rasterization & 2u) ? 1u : 0u;
  req.dispatch_base         = (pod.disable_rasterization & 4u) ? 1u : 0u;
  req.robust_flags          = pod.robust_flags;
  req.sample_shading        = pod.sample_shading;
  req.sample_mask_kill      = pod.sample_mask_kill;
  req.multiview             = pod.multiview;
  for (uint32_t i = 0u; i < 8u; i++) {
    req.fs_att_class[i]     = pod.fs_att_class[i];
    req.fs_att_logic_fmt[i] = pod.fs_att_logic_fmt[i];
  }
  req.logic_op_enable = pod.logic_op_enable;
  req.logic_op        = pod.logic_op;
  req.spec_count = (pod.spec_count <= P_VK_BIND_MAX_SPECS) ? pod.spec_count : P_VK_BIND_MAX_SPECS;
  if (req.spec_count > 0u) {
    (void)bs_mem_copy(mem, req.specs, sizeof(req.specs), pod.specs,
                      static_cast<size_t>(req.spec_count) * sizeof(req.specs[0]));
  }
  req.pull_vtx       = pv;
  req.bind_map_count = bm_cnt;
  req.bind_map       = (bm_cnt > 0u) ? bm : nullptr;
}

int pack_common(bs_mem_t *mem, uint32_t kind, uint32_t primary_stage,
                const void *meta, uint32_t meta_bytes,
                const p_vk_kit_spirv_pull_vtx_t *pv,
                const p_vk_kit_spirv_bind_entry_t *bm, uint32_t bm_cnt,
                const uint32_t *w0, uint32_t wc0,
                const uint32_t *w1, uint32_t wc1,
                const uint32_t *w2, uint32_t wc2,
                uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len) {
  if (out_len) *out_len = 0u;
  if (!out_buf || !meta || meta_bytes == 0u) return BS_SMELTER_ERR_INVALID;
  uint32_t bmc = (bm && bm_cnt > 0u) ? (bm_cnt <= P_VK_BIND_MAX_BIND_MAP ? bm_cnt : P_VK_BIND_MAX_BIND_MAP) : 0u;
  uint32_t has_pv = pv ? 1u : 0u;
  uint32_t c0 = (w0 && wc0 > 0u) ? wc0 : 0u;
  uint32_t c1 = (w1 && wc1 > 0u) ? wc1 : 0u;
  uint32_t c2 = (w2 && wc2 > 0u) ? wc2 : 0u;

  uint64_t need = sizeof(SmelterBundleHdr) + (uint64_t)meta_bytes +
                  (has_pv ? sizeof(p_vk_kit_spirv_pull_vtx_t) : 0ull) +
                  (uint64_t)bmc * sizeof(p_vk_kit_spirv_bind_entry_t) +
                  ((uint64_t)c0 + (uint64_t)c1 + (uint64_t)c2) * 4ull;
  if (need > (uint64_t)out_cap) return BS_SMELTER_ERR_OVERFLOW;

  SmelterBundleHdr hdr{};
  hdr.magic          = kDairBundleMagic;
  hdr.version        = kDairBundleVer;
  hdr.kind           = kind;
  hdr.primary_stage  = primary_stage;
  hdr.meta_bytes     = meta_bytes;
  hdr.has_pull_vtx   = has_pv;
  hdr.bind_map_count = bmc;
  hdr.word_counts[0] = c0;
  hdr.word_counts[1] = c1;
  hdr.word_counts[2] = c2;
  hdr.word_counts[3] = 0u;

  uint32_t off = 0u;
  auto append = [&](const void *src, uint32_t len) -> bool {
    if (len == 0u) return true;
    if (off + len > out_cap) return false;
    if (bs_mem_copy(mem, out_buf + off, out_cap - off, src, len) != BS_CORE_OK) return false;
    off += len;
    return true;
  };
  if (!append(&hdr, static_cast<uint32_t>(sizeof(hdr)))) return BS_SMELTER_ERR_OVERFLOW;
  if (!append(meta, meta_bytes)) return BS_SMELTER_ERR_OVERFLOW;
  if (has_pv && !append(pv, static_cast<uint32_t>(sizeof(*pv)))) return BS_SMELTER_ERR_OVERFLOW;
  if (bmc > 0u && !append(bm, static_cast<uint32_t>(bmc * sizeof(bm[0])))) return BS_SMELTER_ERR_OVERFLOW;
  if (c0 > 0u && !append(w0, c0 * 4u)) return BS_SMELTER_ERR_OVERFLOW;
  if (c1 > 0u && !append(w1, c1 * 4u)) return BS_SMELTER_ERR_OVERFLOW;
  if (c2 > 0u && !append(w2, c2 * 4u)) return BS_SMELTER_ERR_OVERFLOW;

  if (out_len) *out_len = off;
  return BS_SMELTER_OK;
}

}  // namespace

extern "C" {

int p_vk_kit_spirv_bundle_pack_stage(bs_mem_t *mem, const p_vk_kit_spirv_stage_req_t *req,
                                 uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len) {
  if (!req || !req->words || req->word_count == 0u) {
    if (out_len) *out_len = 0u;
    return BS_SMELTER_ERR_INVALID;
  }
  StageMetaPod pod;
  fill_stage_pod(mem, *req, pod);
  return pack_common(mem, P_VK_KIT_SPIRV_BUNDLE_KIND_STAGE, req->stage,
                     &pod, static_cast<uint32_t>(sizeof(pod)),
                     req->pull_vtx, req->bind_map, req->bind_map_count,
                     req->words, req->word_count, nullptr, 0u, nullptr, 0u,
                     out_buf, out_cap, out_len);
}

int p_vk_kit_spirv_bundle_pack_gfx_pair(bs_mem_t *mem, const p_vk_kit_spirv_gfx_pair_req_t *req,
                                    uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len) {
  if (!req || !req->vs.words || req->vs.word_count == 0u || !req->fs.words || req->fs.word_count == 0u) {
    if (out_len) *out_len = 0u;
    return BS_SMELTER_ERR_INVALID;
  }
  GfxPairMetaPod pod;
  fill_stage_pod(mem, req->vs, pod.vs);
  fill_stage_pod(mem, req->fs, pod.fs);
  pod.color_att_mask      = req->color_att_mask;
  pod.provoking_flat_mask = req->provoking_flat_mask;
  return pack_common(mem, P_VK_KIT_SPIRV_BUNDLE_KIND_GFX_PAIR, BS_SMELTER_STAGE_FS,
                     &pod, static_cast<uint32_t>(sizeof(pod)),
                     req->vs.pull_vtx, req->vs.bind_map, req->vs.bind_map_count,
                     req->vs.words, req->vs.word_count,
                     req->fs.words, req->fs.word_count,
                     nullptr, 0u, out_buf, out_cap, out_len);
}

int p_vk_kit_spirv_bundle_pack_tess(bs_mem_t *mem, const p_vk_kit_spirv_tess_req_t *req,
                                uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len) {
  if (!req || !req->vs_words || req->vs_word_count == 0u || !req->tes_words || req->tes_word_count == 0u) {
    if (out_len) *out_len = 0u;
    return BS_SMELTER_ERR_INVALID;
  }
  TessMetaPod pod;
  (void)bs_mem_zero(mem, &pod, sizeof(pod));
  pod.patch_control_points = req->patch_control_points;
  pod.tess_domain_origin   = (req->tess_domain_origin & 1u) | (req->disable_rasterization ? 2u : 0u);
  pod.argbuf_set_mask      = req->argbuf_set_mask;
  pod.vs_spec_count  = (req->vs_spec_count  <= P_VK_BIND_MAX_SPECS) ? req->vs_spec_count  : P_VK_BIND_MAX_SPECS;
  pod.tcs_spec_count = (req->tcs_spec_count <= P_VK_BIND_MAX_SPECS) ? req->tcs_spec_count : P_VK_BIND_MAX_SPECS;
  pod.tes_spec_count = (req->tes_spec_count <= P_VK_BIND_MAX_SPECS) ? req->tes_spec_count : P_VK_BIND_MAX_SPECS;
  if (pod.vs_spec_count > 0u)  (void)bs_mem_copy(mem, pod.vs_specs,  sizeof(pod.vs_specs),  req->vs_specs,  pod.vs_spec_count  * sizeof(pod.vs_specs[0]));
  if (pod.tcs_spec_count > 0u) (void)bs_mem_copy(mem, pod.tcs_specs, sizeof(pod.tcs_specs), req->tcs_specs, pod.tcs_spec_count * sizeof(pod.tcs_specs[0]));
  if (pod.tes_spec_count > 0u) (void)bs_mem_copy(mem, pod.tes_specs, sizeof(pod.tes_specs), req->tes_specs, pod.tes_spec_count * sizeof(pod.tes_specs[0]));
  return pack_common(mem, P_VK_KIT_SPIRV_BUNDLE_KIND_TESS, BS_SMELTER_STAGE_TES,
                     &pod, static_cast<uint32_t>(sizeof(pod)),
                     req->pull_vtx, req->bind_map, req->bind_map_count,
                     req->vs_words, req->vs_word_count,
                     req->tcs_words, req->tcs_word_count,
                     req->tes_words, req->tes_word_count,
                     out_buf, out_cap, out_len);
}

int p_vk_kit_spirv_bundle_pack_gs(bs_mem_t *mem, const p_vk_kit_spirv_gs_req_t *req,
                              uint8_t *out_buf, uint32_t out_cap, uint32_t *out_len) {
  if (!req || !req->vs_words || req->vs_word_count == 0u ||
      (req->synth_vs_mode == P_VK_KIT_SPIRV_SYNTH_VS_NONE && (!req->gs_words || req->gs_word_count == 0u))) {
    if (out_len) *out_len = 0u;
    return BS_SMELTER_ERR_INVALID;
  }
  GsMetaPod pod;
  (void)bs_mem_zero(mem, &pod, sizeof(pod));
  pod.flip_y          = (req->flip_y ? 1u : 0u) |
                        ((uint32_t)(req->synth_vs_mode & 3u) << 1) |
                        ((uint32_t)(req->synth_vs_topo & 3u) << 3) |
                        ((uint32_t)(req->poly_point ? 1u : 0u) << 5);
  pod.argbuf_set_mask = req->argbuf_set_mask;
  pod.vs_spec_count = (req->vs_spec_count <= P_VK_BIND_MAX_SPECS) ? req->vs_spec_count : P_VK_BIND_MAX_SPECS;
  pod.gs_spec_count = (req->gs_spec_count <= P_VK_BIND_MAX_SPECS) ? req->gs_spec_count : P_VK_BIND_MAX_SPECS;
  if (pod.vs_spec_count > 0u) (void)bs_mem_copy(mem, pod.vs_specs, sizeof(pod.vs_specs), req->vs_specs, pod.vs_spec_count * sizeof(pod.vs_specs[0]));
  if (pod.gs_spec_count > 0u) (void)bs_mem_copy(mem, pod.gs_specs, sizeof(pod.gs_specs), req->gs_specs, pod.gs_spec_count * sizeof(pod.gs_specs[0]));
  return pack_common(mem, P_VK_KIT_SPIRV_BUNDLE_KIND_GS, BS_SMELTER_STAGE_GS,
                     &pod, static_cast<uint32_t>(sizeof(pod)),
                     req->pull_vtx, req->bind_map, req->bind_map_count,
                     req->vs_words, req->vs_word_count,
                     req->gs_words, req->gs_word_count,
                     nullptr, 0u, out_buf, out_cap, out_len);
}

static int replay_gs_bundle(p_vk_kit_spirv_ctx_t *ctx, const SmelterBundleHdr &hdr,
                            const uint8_t *meta_ptr, const bs_mem::Vec<uint32_t> &w0,
                            const bs_mem::Vec<uint32_t> &w1,
                            const p_vk_kit_spirv_pull_vtx_t *pv_ptr,
                            const p_vk_kit_spirv_bind_entry_t *bm,
                            uint8_t *out_air0, uint32_t cap0,
                            uint8_t *out_air1, uint32_t cap1,
                            p_vk_kit_spirv_bundle_replay_res_t &res) {
  if (hdr.meta_bytes != sizeof(GsMetaPod) || w0.empty() || !out_air1 || cap1 < 256u) {
    return BS_SMELTER_ERR_INVALID;
  }
  GsMetaPod pod;
  (void)bs_mem_copy(nullptr, &pod, sizeof(pod), meta_ptr, sizeof(pod));
  uint8_t sv_mode = static_cast<uint8_t>((pod.flip_y >> 1) & 3u);
  uint8_t sv_topo = static_cast<uint8_t>((pod.flip_y >> 3) & 3u);
  if (sv_mode == P_VK_KIT_SPIRV_SYNTH_VS_NONE && w1.empty()) return BS_SMELTER_ERR_INVALID;
  p_vk_kit_spirv_gs_req_t req; bs_mem::zero_obj(req);
  req.vs_words        = w0.data(); req.vs_word_count = static_cast<uint32_t>(w0.size());
  req.gs_words        = w1.empty() ? nullptr : w1.data(); req.gs_word_count = static_cast<uint32_t>(w1.size());
  req.flip_y          = static_cast<uint8_t>(pod.flip_y & 1u);
  req.synth_vs_mode   = sv_mode;
  req.synth_vs_topo   = sv_topo;
  req.poly_point      = static_cast<uint8_t>((pod.flip_y >> 5) & 1u);
  req.argbuf_set_mask = pod.argbuf_set_mask;
  req.vs_spec_count   = pod.vs_spec_count;
  req.gs_spec_count   = pod.gs_spec_count;
  (void)bs_mem_copy(nullptr, req.vs_specs, sizeof(req.vs_specs), pod.vs_specs, sizeof(req.vs_specs));
  (void)bs_mem_copy(nullptr, req.gs_specs, sizeof(req.gs_specs), pod.gs_specs, sizeof(req.gs_specs));
  req.pull_vtx        = pv_ptr;
  req.bind_map_count  = hdr.bind_map_count;
  req.bind_map        = (hdr.bind_map_count > 0u) ? bm : nullptr;
  p_vk_kit_spirv_gs_artifact_t art{};
  res.compile_rc = p_vk_kit_spirv_compile_gs_air(ctx, &req, out_air0, cap0, out_air1, cap1, &art);
  if (res.compile_rc == BS_SMELTER_OK) {
    res.air0_len = art.obj_air_len;
    res.air1_len = art.mesh_air_len;
  }
  return BS_SMELTER_OK;
}

int p_vk_kit_spirv_bundle_replay(p_vk_kit_spirv_ctx_t *ctx,
                             const uint8_t *bundle, uint32_t bundle_len,
                             uint8_t *out_air0, uint32_t cap0,
                             uint8_t *out_air1, uint32_t cap1,
                             p_vk_kit_spirv_bundle_replay_res_t *out_res) {
  if (out_res) (void)bs_mem_zero(nullptr, out_res, sizeof(*out_res));
  if (!ctx || !bundle || bundle_len < sizeof(SmelterBundleHdr) || !out_air0 || cap0 < 256u) {
    return BS_SMELTER_ERR_INVALID;
  }
  SmelterBundleHdr hdr{};
  if (bs_mem_copy(nullptr, &hdr, sizeof(hdr), bundle, sizeof(hdr)) != BS_CORE_OK) {
    return BS_SMELTER_ERR_INVALID;
  }
  if (hdr.magic != kDairBundleMagic || hdr.version != kDairBundleVer ||
      hdr.bind_map_count > P_VK_BIND_MAX_BIND_MAP) {
    return BS_SMELTER_ERR_INVALID;
  }

  uint32_t off = static_cast<uint32_t>(sizeof(hdr));
  auto read_exact = [&](void *dst, uint32_t len) -> bool {
    if (len == 0u) return true;
    if (off > bundle_len || len > bundle_len - off) return false;
    if (bs_mem_copy(nullptr, dst, len, bundle + off, len) != BS_CORE_OK) return false;
    off += len;
    return true;
  };
  auto read_words = [&](uint32_t wc, bs_mem::Vec<uint32_t> &dst) -> bool {
    dst.clear();
    if (wc == 0u) return true;
    uint64_t bytes = (uint64_t)wc * 4ull;
    if (bytes > (uint64_t)(bundle_len - off)) return false;
    dst.resize(wc);
    return read_exact(dst.data(), static_cast<uint32_t>(bytes));
  };

  uint32_t meta_off = off;
  if (hdr.meta_bytes > bundle_len - off) return BS_SMELTER_ERR_INVALID;
  off += hdr.meta_bytes;

  p_vk_kit_spirv_pull_vtx_t pv;
  bs_mem::zero_obj(pv);
  const p_vk_kit_spirv_pull_vtx_t *pv_ptr = nullptr;
  if (hdr.has_pull_vtx) {
    if (!read_exact(&pv, static_cast<uint32_t>(sizeof(pv)))) return BS_SMELTER_ERR_INVALID;
    pv_ptr = &pv;
  }

  p_vk_kit_spirv_bind_entry_t bm[P_VK_BIND_MAX_BIND_MAP];
  if (hdr.bind_map_count > 0u) {
    if (!read_exact(bm, static_cast<uint32_t>(hdr.bind_map_count * sizeof(bm[0])))) {
      return BS_SMELTER_ERR_INVALID;
    }
  }

  bs_mem::Vec<uint32_t> w0, w1, w2;
  if (!read_words(hdr.word_counts[0], w0) ||
      !read_words(hdr.word_counts[1], w1) ||
      !read_words(hdr.word_counts[2], w2)) {
    return BS_SMELTER_ERR_INVALID;
  }

  p_vk_kit_spirv_bundle_replay_res_t res{};
  res.kind          = hdr.kind;
  res.primary_stage = hdr.primary_stage;
  res.total_words   = hdr.word_counts[0] + hdr.word_counts[1] + hdr.word_counts[2];
  for (uint32_t i = 0u; i < 4u && i < w0.size(); i++) res.first_words[i] = w0[i];

  if (hdr.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_STAGE) {
    if (hdr.meta_bytes != sizeof(StageMetaPod) || w0.empty()) return BS_SMELTER_ERR_INVALID;
    StageMetaPod pod;
    (void)bs_mem_copy(nullptr, &pod, sizeof(pod), bundle + meta_off, sizeof(pod));
    p_vk_kit_spirv_stage_req_t req;
    restore_stage_req(nullptr, pod, w0.data(), static_cast<uint32_t>(w0.size()), pv_ptr, bm, hdr.bind_map_count, req);
    bs_smelter_artifact_t art{};
    res.compile_rc = p_vk_kit_spirv_compile_stage(ctx, &req, out_air0, cap0, &art);
    res.air0_len   = (res.compile_rc == BS_SMELTER_OK) ? art.byte_len : 0u;
  } else if (hdr.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_GFX_PAIR) {
    if (hdr.meta_bytes != sizeof(GfxPairMetaPod) || w0.empty() || w1.empty() || !out_air1 || cap1 < 256u) {
      return BS_SMELTER_ERR_INVALID;
    }
    GfxPairMetaPod pod;
    (void)bs_mem_copy(nullptr, &pod, sizeof(pod), bundle + meta_off, sizeof(pod));
    p_vk_kit_spirv_gfx_pair_req_t req;
    restore_stage_req(nullptr, pod.vs, w0.data(), static_cast<uint32_t>(w0.size()), pv_ptr, bm, hdr.bind_map_count, req.vs);
    restore_stage_req(nullptr, pod.fs, w1.data(), static_cast<uint32_t>(w1.size()), nullptr, bm, hdr.bind_map_count, req.fs);
    req.color_att_mask      = pod.color_att_mask;
    req.provoking_flat_mask = pod.provoking_flat_mask;
    bs_smelter_artifact_t va{}, fa{};
    res.compile_rc = p_vk_kit_spirv_compile_gfx_pair(ctx, &req, out_air0, cap0, &va, out_air1, cap1, &fa);
    if (res.compile_rc == BS_SMELTER_OK) {
      res.air0_len = va.byte_len;
      res.air1_len = fa.byte_len;
    }
  } else if (hdr.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_TESS) {
    if (hdr.meta_bytes != sizeof(TessMetaPod) || w0.empty() || w2.empty() || !out_air1 || cap1 < 256u) {
      return BS_SMELTER_ERR_INVALID;
    }
    TessMetaPod pod;
    (void)bs_mem_copy(nullptr, &pod, sizeof(pod), bundle + meta_off, sizeof(pod));
    p_vk_kit_spirv_tess_req_t req; bs_mem::zero_obj(req);
    req.vs_words             = w0.data(); req.vs_word_count  = static_cast<uint32_t>(w0.size());
    req.tcs_words            = w1.empty() ? nullptr : w1.data(); req.tcs_word_count = static_cast<uint32_t>(w1.size());
    req.tes_words            = w2.data(); req.tes_word_count = static_cast<uint32_t>(w2.size());
    req.patch_control_points  = pod.patch_control_points;
    req.tess_domain_origin    = pod.tess_domain_origin & 1u;
    req.disable_rasterization = (pod.tess_domain_origin >> 1u) & 1u;
    req.argbuf_set_mask      = pod.argbuf_set_mask;
    req.vs_spec_count        = pod.vs_spec_count;
    req.tcs_spec_count       = pod.tcs_spec_count;
    req.tes_spec_count       = pod.tes_spec_count;
    (void)bs_mem_copy(nullptr, req.vs_specs,  sizeof(req.vs_specs),  pod.vs_specs,  sizeof(req.vs_specs));
    (void)bs_mem_copy(nullptr, req.tcs_specs, sizeof(req.tcs_specs), pod.tcs_specs, sizeof(req.tcs_specs));
    (void)bs_mem_copy(nullptr, req.tes_specs, sizeof(req.tes_specs), pod.tes_specs, sizeof(req.tes_specs));
    req.pull_vtx       = pv_ptr;
    req.bind_map_count = hdr.bind_map_count;
    req.bind_map       = (hdr.bind_map_count > 0u) ? bm : nullptr;
    p_vk_kit_spirv_tess_artifact_t art{};
    res.compile_rc = p_vk_kit_spirv_compile_tess_air(ctx, &req, out_air0, cap0, out_air1, cap1, &art);
    if (res.compile_rc == BS_SMELTER_OK) {
      res.air0_len = art.obj_air_len;
      res.air1_len = art.mesh_air_len;
    }
  } else if (hdr.kind == P_VK_KIT_SPIRV_BUNDLE_KIND_GS) {
    int rc = replay_gs_bundle(ctx, hdr, bundle + meta_off, w0, w1, pv_ptr, bm, out_air0, cap0, out_air1, cap1, res);
    if (rc != BS_SMELTER_OK) return rc;
  } else {
    return BS_SMELTER_ERR_INVALID;
  }

  if (out_res) *out_res = res;
  return BS_SMELTER_OK;
}

}  // extern "C"
