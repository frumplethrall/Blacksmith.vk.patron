/*
 * Blacksmith/patrons/patron_vk/src/p_vk_image_layout.c
 * Layer-0 pure leaf: Vulkan image memory requirements and linear/subresource
 * pitch & offset calculations (2D, 3D, arrays, mips, BC blocks, stencil aspect).
 * Compiled with -Wall -Wextra -Werror -fvisibility=hidden (ZERO mutable globals).
 */
#include "p_vk_image_layout.h"
#include "bs_bellows_mem_ops.h"
#include "bs_core_abi.h"
#include "bs_forge_frame_contract.h"
#include "p_vk_abi_maps.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

static void tl_calc_plane_pitch(uint32_t w, uint32_t h, uint32_t bc_blk,
                                uint32_t fbw, uint32_t fbh, uint32_t bpp,
                                uint64_t *out_rp, uint64_t *out_dp) {
    if (bc_blk > 0u) {
        uint64_t bw = fbw ? (uint64_t)fbw : 4ull;
        uint64_t bh = fbh ? (uint64_t)fbh : 4ull;
        uint64_t bx = ((uint64_t)w + bw - 1ull) / bw; if (bx == 0ull) bx = 1ull;
        uint64_t by = ((uint64_t)h + bh - 1ull) / bh; if (by == 0ull) by = 1ull;
        *out_rp = bx * (uint64_t)bc_blk;
        *out_dp = (*out_rp) * by;
    } else {
        *out_rp = (uint64_t)w * (uint64_t)bpp;
        *out_dp = (*out_rp) * (uint64_t)h;
    }
}

void p_vk_image_layout_ycbcr_plane_dims(uint32_t vk_fmt, uint32_t plane_idx, uint32_t img_w, uint32_t img_h,
                                    uint32_t *out_w, uint32_t *out_h, uint32_t *out_mtl_fmt) {
    uint32_t w = img_w ? img_w : 1u;
    uint32_t h = img_h ? img_h : 1u;
    vk_ycbcr_fmt_info_t yi;
    if (!vk_mtl_ycbcr_fmt_info(vk_fmt, &yi)) {
        if (out_w)       *out_w       = w;
        if (out_h)       *out_h       = h;
        if (out_mtl_fmt) *out_mtl_fmt = vk_map_vk_fmt_to_mtl(vk_fmt);
        return;
    }
    uint32_t p = (plane_idx < yi.plane_count) ? plane_idx : 0u;
    uint32_t pw = w, ph = h;
    if (yi.plane_count == 1u) {
        pw = (w + yi.chroma_div_x - 1u) / yi.chroma_div_x;
        if (pw == 0u) pw = 1u;
    } else if (p > 0u) {
        pw = (w >= yi.chroma_div_x) ? (w / yi.chroma_div_x) : 1u;
        ph = (h >= yi.chroma_div_y) ? (h / yi.chroma_div_y) : 1u;
    }
    if (out_w)       *out_w       = pw;
    if (out_h)       *out_h       = ph;
    if (out_mtl_fmt) *out_mtl_fmt = (uint32_t)yi.plane_mtl_fmt[p];
}

static uint64_t tl_calc_plane_total_bytes(const bs_forge_frame_contract_v1_t *frame, uint32_t mf,
                                          uint32_t bw, uint32_t bh, uint32_t bd,
                                          int is_3d, uint32_t mips, uint32_t layers, uint32_t samples) {
    uint32_t fbw = 1u, fbh = 1u;
    uint32_t bc_blk = (frame && frame->fmt_block_info) ? frame->fmt_block_info(mf, &fbw, &fbh) : 0u;
    uint32_t bpp    = (mf == 260u) ? 8u : vk_mtl_fmt_bpp(frame, mf);
    if (bpp == 0u && bc_blk == 0u) bpp = 4u;
    uint64_t per_layer = 0ull;
    for (uint32_t m = 0u; m < mips && m < 32u; m++) {
        uint32_t mw = bw >> m; if (mw == 0u) mw = 1u;
        uint32_t mh = bh >> m; if (mh == 0u) mh = 1u;
        uint32_t md = is_3d ? (bd >> m) : 1u; if (md == 0u) md = 1u;
        uint64_t rp = 0ull, dp = 0ull;
        tl_calc_plane_pitch(mw, mh, bc_blk, fbw, fbh, bpp, &rp, &dp);
        per_layer += (dp * (uint64_t)md + 255ull) & ~255ull;
    }
    uint64_t total = per_layer * (uint64_t)layers * (uint64_t)samples;
    return (total + 255ull) & ~255ull;
}

void p_vk_image_layout_calc_mem_req(const bs_forge_frame_contract_v1_t *frame, int is_buf,
                                const vk_ask_mem_req_in_t *in, vk_ans_mem_req_pkt_t *mans) {
    if (!mans) return;
    mans->alignment        = 256ull;
    mans->memory_type_bits = 0x7u;
    if (!in) {
        mans->size = is_buf ? 256ull : 4096ull;
        return;
    }
    if (is_buf || in->kind == 0u) {
        uint64_t sz = in->byte_size ? in->byte_size : 256ull;
        mans->size = (sz + 255ull) & ~255ull;
        return;
    }
    uint32_t bw      = in->width  ? in->width  : 1u;
    uint32_t bh      = in->height ? in->height : 1u;
    uint32_t bd      = in->depth  ? in->depth  : 1u;
    int      is_3d   = (in->image_type == VK_WIRE_IMG_TYPE_3D || bd > 1u) ? 1 : 0;
    uint32_t mips    = in->mip_levels   ? in->mip_levels   : 1u;
    uint32_t layers  = in->array_layers ? in->array_layers : 1u;
    uint32_t samples = in->sample_count ? in->sample_count : 1u;
    uint64_t total   = 0ull;
    vk_ycbcr_fmt_info_t yi;
    if (vk_mtl_ycbcr_fmt_info(in->format, &yi)) {
        int pidx = vk_mtl_ycbcr_plane_idx(in->plane_aspect);
        uint32_t p_lo = (pidx >= 0 && (uint32_t)pidx < yi.plane_count) ? (uint32_t)pidx : 0u;
        uint32_t p_hi = (pidx >= 0 && (uint32_t)pidx < yi.plane_count) ? (p_lo + 1u) : (uint32_t)yi.plane_count;
        for (uint32_t p = p_lo; p < p_hi; p++) {
            uint32_t pw = 1u, ph = 1u, pmf = 0u;
            p_vk_image_layout_ycbcr_plane_dims(in->format, p, bw, bh, &pw, &ph, &pmf);
            total += tl_calc_plane_total_bytes(frame, pmf, pw, ph, 1u, 0, mips, layers, samples);
        }
    } else {
        uint32_t mf = vk_map_vk_fmt_to_mtl(in->format);
        total = tl_calc_plane_total_bytes(frame, mf, bw, bh, bd, is_3d, mips, layers, samples);
    }
    if (total < 4096ull) total = 4096ull;
    mans->size = (total + 255ull) & ~255ull;
}

void p_vk_image_layout_calc_subres(const bs_forge_frame_contract_v1_t *frame,
                               const vk_ask_subres_layout_in_t *in,
                               vk_ans_subres_layout_pkt_t *lans) {
    if (!in || !lans) return;
    uint32_t bw     = in->width  ? in->width  : 1u;
    uint32_t bh     = in->height ? in->height : 1u;
    uint32_t bd     = in->depth  ? in->depth  : 1u;
    int      is_3d  = (in->image_type == VK_WIRE_IMG_TYPE_3D || bd > 1u) ? 1 : 0;
    uint32_t mips   = in->mip_levels   ? in->mip_levels   : 1u;
    uint32_t layers = in->array_layers ? in->array_layers : 1u;

    uint32_t mf = vk_map_vk_fmt_to_mtl(in->format);
    uint64_t plane_base_off = 0ull;
    int is_packed_422 = 0;
    vk_ycbcr_fmt_info_t yi;
    if (vk_mtl_ycbcr_fmt_info(in->format, &yi)) {
        is_packed_422 = (yi.plane_count == 1u) ? 1 : 0;
        int pidx = vk_mtl_ycbcr_plane_idx(in->aspect_mask);
        uint32_t p = (pidx >= 0 && (uint32_t)pidx < yi.plane_count) ? (uint32_t)pidx : 0u;
        if ((in->img_flags & VK_WIRE_IMG_CREATE_DISJOINT) == 0u) {
            for (uint32_t k = 0u; k < p; k++) {
                uint32_t kw = 1u, kh = 1u, kmf = 0u;
                p_vk_image_layout_ycbcr_plane_dims(in->format, k, bw, bh, &kw, &kh, &kmf);
                plane_base_off += tl_calc_plane_total_bytes(frame, kmf, kw, kh, 1u, 0, mips, layers, 1u);
            }
        }
        p_vk_image_layout_ycbcr_plane_dims(in->format, p, bw, bh, &bw, &bh, &mf);
        bd = 1u;
        is_3d = 0;
    }

    int is_stencil  = (in->aspect_mask == VK_WIRE_ASPECT_STENCIL) ? 1 : 0;
    uint32_t fbw = 1u, fbh = 1u;
    uint32_t bc_blk = (is_stencil || !frame || !frame->fmt_block_info) ? 0u : frame->fmt_block_info(mf, &fbw, &fbh);
    uint32_t bpp    = is_stencil ? 1u : vk_mtl_fmt_bpp(frame, mf);
    if (bpp == 0u && bc_blk == 0u) bpp = 4u;

    if (in->reg_w > 0u || in->reg_h > 0u || in->reg_d > 0u) {
        uint32_t w   = in->reg_w ? (is_packed_422 ? ((in->reg_w + 1u) >> 1) : in->reg_w) : bw;
        uint32_t hpx = in->reg_h ? in->reg_h : bh;
        uint32_t dpx = is_3d ? (in->reg_d ? in->reg_d : 1u) : 1u;
        uint32_t lc  = is_3d ? 1u : (in->layer_count == 0xFFFFFFFFu || in->layer_count == 0u
                                     ? ((layers > in->array_layer) ? (layers - in->array_layer) : 1u)
                                     : in->layer_count);
        uint32_t mrl = is_packed_422 ? ((in->mem_row_len + 1u) >> 1) : in->mem_row_len;
        uint32_t rpx = (mrl > w) ? mrl : w;
        uint32_t sih = (in->mem_img_h > hpx) ? in->mem_img_h : hpx;
        uint64_t rp = 0ull, dp = 0ull;
        tl_calc_plane_pitch(rpx, sih, bc_blk, fbw, fbh, bpp, &rp, &dp);
        lans->offset      = 0ull;
        lans->row_pitch   = rp;
        lans->depth_pitch = dp;
        lans->array_pitch = dp * (uint64_t)dpx;
        lans->size        = lans->array_pitch * (uint64_t)lc;
        return;
    }

    uint32_t target_mip = (in->mip_level < mips) ? in->mip_level : (mips - 1u);
    uint32_t target_lay = (in->array_layer < layers) ? in->array_layer : (layers - 1u);
    uint64_t layer_stride = 0ull, mip_off = 0ull, tgt_rp = 0ull, tgt_dp = 0ull, tgt_sz = 0ull;
    for (uint32_t m = 0u; m < mips && m < 32u; m++) {
        uint32_t mw = bw >> m; if (mw == 0u) mw = 1u;
        uint32_t mh = bh >> m; if (mh == 0u) mh = 1u;
        uint32_t md = is_3d ? (bd >> m) : 1u; if (md == 0u) md = 1u;
        uint64_t rp = 0ull, dp = 0ull;
        tl_calc_plane_pitch(mw, mh, bc_blk, fbw, fbh, bpp, &rp, &dp);
        uint64_t sz = dp * (uint64_t)md;
        if (m == target_mip) {
            mip_off = layer_stride;
            tgt_rp  = rp;
            tgt_dp  = dp;
            tgt_sz  = sz;
        }
        layer_stride += (sz + 255ull) & ~255ull;
    }
    lans->offset      = plane_base_off + (uint64_t)target_lay * layer_stride + mip_off;
    lans->row_pitch   = tgt_rp;
    lans->depth_pitch = tgt_dp;
    lans->array_pitch = layer_stride;
    lans->size        = tgt_sz;
}

void p_vk_image_layout_calc_copy_stride(const bs_forge_frame_contract_v1_t *frame,
                                    uint32_t mtl_fmt, uint32_t img_w, uint32_t img_h,
                                    uint32_t img_layers, int is_3d, uint32_t aspect_mask,
                                    uint32_t ext_w, uint32_t ext_h, uint32_t ext_d,
                                    uint32_t buf_row_len, uint32_t buf_img_h,
                                    int32_t off_z, uint32_t base_layer, uint32_t layer_count,
                                    vk_tex_copy_stride_t *out) {
    if (!out) return;
    uint32_t r_aspect = (aspect_mask == 4u /* VK_IMAGE_ASPECT_STENCIL_BIT */) ? 2u
                      : (aspect_mask == 2u /* VK_IMAGE_ASPECT_DEPTH_BIT */)   ? 1u : 0u;
    uint32_t fbw = 1u, fbh = 1u;
    uint32_t bc_blk   = (r_aspect == 2u || !frame || !frame->fmt_block_info) ? 0u : frame->fmt_block_info(mtl_fmt, &fbw, &fbh);
    uint32_t bpp      = (r_aspect == 2u) ? 1u : vk_mtl_fmt_bpp(frame, mtl_fmt);
    if (bpp == 0u && bc_blk == 0u) bpp = 4u;
    uint32_t w        = ext_w ? ext_w : (img_w ? img_w : 1u);
    uint32_t h_px     = ext_h ? ext_h : (img_h ? img_h : 1u);
    uint32_t row_px   = (buf_row_len > w) ? buf_row_len : w;
    uint32_t slice_h  = (buf_img_h > h_px) ? buf_img_h : h_px;
    uint64_t rp = 0ull, dp = 0ull;
    tl_calc_plane_pitch(row_px, slice_h, bc_blk, fbw, fbh, bpp, &rp, &dp);
    uint32_t base_slice = is_3d ? ((off_z > 0) ? (uint32_t)off_z : 0u) : base_layer;
    uint32_t layers     = img_layers ? img_layers : 1u;
    uint32_t slice_cnt  = is_3d ? (ext_d ? ext_d : 1u) : layer_count;
    if (!is_3d && (slice_cnt == 0xFFFFFFFFu || slice_cnt == 0u)) {
        slice_cnt = (layers > base_slice) ? (layers - base_slice) : 1u;
    }
    if (slice_cnt == 0u) slice_cnt = 1u;
    out->w             = w;
    out->h             = h_px;
    out->bytes_per_row = (uint32_t)rp;
    out->layer_stride  = (uint32_t)dp;
    out->r_aspect      = r_aspect;
    out->base_slice    = base_slice;
    out->slice_count   = slice_cnt;
}

void p_vk_image_layout_calc_geom_mem_req(const bs_forge_frame_contract_v1_t *frame,
                                         const vk_img_geom_t *g, uint32_t plane_aspect,
                                         vk_ans_mem_req_pkt_t *mans) {
    if (!g || !mans) return;
    vk_ask_mem_req_in_t in = {
        .kind = 1u, .format = g->vk_format, .image_type = g->image_type, .tiling = g->tiling,
        .width = g->width ? g->width : 1u, .height = g->height ? g->height : 1u,
        .depth = g->depth ? g->depth : 1u, .mip_levels = g->mip_levels ? g->mip_levels : 1u,
        .array_layers = g->array_layers ? g->array_layers : 1u,
        .sample_count = g->sample_count ? g->sample_count : 1u,
        .usage = g->vk_usage, .flags = g->vk_flags, .plane_aspect = plane_aspect,
    };
    p_vk_image_layout_calc_mem_req(frame, 0, &in, mans);
}

void p_vk_image_layout_calc_geom_subres(const bs_forge_frame_contract_v1_t *frame,
                                        const vk_img_geom_t *g, const vk_ask_subres_layout_in_t *in_opt,
                                        uint32_t aspect, uint32_t mip, uint32_t lay,
                                        vk_ans_subres_layout_pkt_t *lans) {
    if (!g || !lans) return;
    vk_ask_subres_layout_in_t lin;
    if (in_opt) lin = *in_opt;
    else {
        bs_mem_zero(NULL, &lin, sizeof(lin));
        lin.aspect_mask = aspect;
        lin.mip_level   = mip;
        lin.array_layer = lay;
    }
    if (!lin.format)       lin.format       = g->vk_format;
    if (!lin.image_type)   lin.image_type   = g->image_type;
    if (!lin.width)        lin.width        = g->width ? g->width : 1u;
    if (!lin.height)       lin.height       = g->height ? g->height : 1u;
    if (!lin.depth)        lin.depth        = in_opt ? (g->depth ? g->depth : 1u)
                                                     : ((g->is_3d && g->depth) ? g->depth : 1u);
    if (!lin.mip_levels)   lin.mip_levels   = g->mip_levels ? g->mip_levels : 1u;
    if (!lin.array_layers) lin.array_layers = g->array_layers ? g->array_layers : 1u;
    if (!lin.img_flags)    lin.img_flags    = g->vk_flags;
    if (!in_opt) bs_mem_zero(NULL, lans, sizeof(*lans));
    p_vk_image_layout_calc_subres(frame, &lin, lans);
}

void p_vk_image_layout_plan_usage(const bs_forge_frame_contract_v1_t *frame,
                                  const bs_forge_frame_tex_policy_v1_t *tex_policy,
                                  const vk_create_img_pkt_t *p, uint32_t mtl_fmt,
                                  uint32_t sample_count, uint32_t mip_levels,
                                  int tbdr_opt, int is_swapchain, int allow_lossy,
                                  vk_img_usage_plan_t *out) {
    if (!p || !out) return;
    bs_mem_zero(NULL, out, sizeof(*out));
    uint32_t w    = p->width ? p->width : 1u;
    uint32_t h    = p->height ? p->height : 1u;
    uint32_t sc   = sample_count ? sample_count : 1u;
    uint32_t mips = mip_levels ? mip_levels : 1u;
    uint32_t vku  = p->vk_usage;
    uint32_t vkf  = p->vk_flags;
    uint32_t lays = p->array_layers ? p->array_layers : 1u;
    int is_rt     = ((vku & (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_DEPTH_ATT)) != 0u);
    int no_ext_rd = ((vku & (VK_WIRE_IMG_USAGE_SAMPLED | VK_WIRE_IMG_USAGE_STORAGE |
                             VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)) == 0u);
    int is_bc      = (frame && frame->fmt_block_info && frame->fmt_block_info(mtl_fmt, NULL, NULL) > 0u);
    int bgra4_swiz = (p->pixel_format == 3u && !(vkf & VK_WIRE_IMG_CREATE_MUTABLE_FMT));
    int fmt_promo  = (p->pixel_format != 0u && mtl_fmt != vk_map_vk_fmt_to_mtl(p->pixel_format));
    uint32_t decl_u = (bgra4_swiz ? BS_ANVIL_TEX_USE_SWIZZLE_BGRA : 0u) |
                      (vk_mtl_fmt_needs_no_gpu_opt(mtl_fmt) ? BS_ANVIL_TEX_USE_NO_GPU_OPT : 0u);
    uint32_t geom_u = 0u;

    out->width        = w;
    out->height       = h;
    out->is_rt        = is_rt ? 1u : 0u;
    out->is_cube      = (vkf & VK_WIRE_IMG_CREATE_CUBE_COMPAT) ? 1u : 0u;
    out->array_layers = (uint16_t)(lays > 65535u ? 65535u : lays);
    out->depth        = 1u;

    if (is_rt && !bgra4_swiz && vk_mtl_fmt_supports_render_target(frame, mtl_fmt)) {
        decl_u |= BS_ANVIL_TEX_USE_RENDER_TARGET | BS_ANVIL_TEX_USE_SHADER_READ;
    } else {
        decl_u |= BS_ANVIL_TEX_USE_SHADER_READ;
        if (!bgra4_swiz && p->tiling != VK_WIRE_IMG_TILING_LINEAR && !is_bc &&
            (vku & VK_WIRE_IMG_USAGE_TRANSFER_DST) != 0u &&
            vk_mtl_fmt_supports_render_target(frame, mtl_fmt)) {
            decl_u |= BS_ANVIL_TEX_USE_RENDER_TARGET;
        }
    }
    if ((vku & VK_WIRE_IMG_USAGE_STORAGE) && sc <= 1u && vk_mtl_fmt_supports_shader_write(frame, mtl_fmt)) {
        decl_u |= BS_ANVIL_TEX_USE_SHADER_WRITE;
    }
    if ((vkf & VK_WIRE_IMG_CREATE_MUTABLE_FMT) && vk_mtl_fmt_supports_pfv(mtl_fmt)) {
        decl_u |= BS_ANVIL_TEX_USE_FORMAT_VIEW;
    }
    if (p->tiling == VK_WIRE_IMG_TILING_LINEAR &&
        !(decl_u & (BS_ANVIL_TEX_USE_RENDER_TARGET | BS_ANVIL_TEX_USE_SHADER_WRITE)) &&
        sc <= 1u && !vk_mtl_fmt_is_depth_stencil(mtl_fmt)) {
        decl_u |= BS_ANVIL_TEX_USE_SHARED;
    }
    if (p->image_type == VK_WIRE_IMG_TYPE_3D && sc <= 1u) {
        uint32_t depth = (p->reserved >> 8) & 0xFFFFu;
        if (depth == 0u) depth = 1u;
        if (out->width > 2048u)  out->width  = 2048u;
        if (out->height > 2048u) out->height = 2048u;
        if (depth > 2048u)       depth       = 2048u;
        out->is_cube = 0u;
        out->is_3d   = 1u;
        out->depth   = (uint16_t)depth;
        geom_u |= (3u << 8) | ((depth & 0xFFFFu) << 16);
    } else if ((vkf & VK_WIRE_IMG_CREATE_CUBE_COMPAT) && out->width == out->height && sc <= 1u &&
               lays >= 6u && (lays % 6u) == 0u) {
        geom_u |= (2u << 8);
        if (lays > 6u) geom_u |= ((lays & 0xFFFFu) << 16);
    } else {
        out->is_cube = 0u;
        if (lays > 1u) geom_u |= (1u << 8) | ((lays & 0xFFFFu) << 16);
    }
    int is_ext        = ((vkf & VK_WIRE_IMG_CREATE_EXTERNAL) != 0u);
    out->is_tier2_bc  = (is_bc && !is_ext && !is_rt && !(vku & VK_WIRE_IMG_USAGE_STORAGE)) ? 1u : 0u;
    int expl_trans    = (!is_ext && ((vku & VK_WIRE_IMG_USAGE_TRANSIENT_ATT) != 0u) && no_ext_rd) ? 1 : 0;
    int can_memless   = !out->is_3d && !out->is_cube && !(sc > 1u && vk_mtl_fmt_is_integer(mtl_fmt));
    int cand_memless  = !is_ext && (tbdr_opt != 0) && is_rt && !is_swapchain &&
                        !vk_mtl_ycbcr_fmt_info(p->pixel_format, NULL) &&
                        vk_mtl_fmt_supports_render_target(frame, mtl_fmt) &&
                        p->tiling != VK_WIRE_IMG_TILING_LINEAR &&
                        mips == 1u && out->array_layers == 1u && !(vku & VK_WIRE_IMG_USAGE_STORAGE);
    uint32_t rflags = 0u;
    if (is_rt)                                    rflags |= BS_ANVIL_TEX_REQ_IS_RT;
    if (expl_trans)                               rflags |= BS_ANVIL_TEX_REQ_EXPLICIT_TRANSIENT;
    if (no_ext_rd)                                rflags |= BS_ANVIL_TEX_REQ_NO_EXT_READ;
    if (can_memless && (expl_trans || cand_memless)) rflags |= BS_ANVIL_TEX_REQ_MEMLESS_ELIGIBLE;
    if (is_rt && !(vkf & VK_WIRE_IMG_CREATE_MUTABLE_FMT)) rflags |= BS_ANVIL_TEX_REQ_ALLOW_DEFER_WRITE;
    if (is_rt && !fmt_promo)                      rflags |= BS_ANVIL_TEX_REQ_ALLOW_DEFER_PFV;
    if ((decl_u & BS_ANVIL_TEX_USE_SHARED) != 0u) rflags |= BS_ANVIL_TEX_REQ_PIN_SHARED;
    if (allow_lossy && !is_ext && !is_swapchain && !bgra4_swiz &&
        !vk_mtl_fmt_is_depth_stencil(mtl_fmt) && !vk_mtl_ycbcr_fmt_info(p->pixel_format, NULL) &&
        p->tiling != VK_WIRE_IMG_TILING_LINEAR) {
        rflags |= BS_ANVIL_TEX_REQ_ALLOW_LOSSY;
    }

    const bs_forge_frame_tex_policy_v1_t *tp = tex_policy ? tex_policy : bs_forge_frame_get_tex_policy_v1();
    bs_anvil_tex_usage_req_t req = {
        .mtl_fmt = mtl_fmt, .declared_usage = decl_u, .req_flags = rflags,
        .mips = mips, .layers = out->array_layers, .samples = sc,
    };
    bs_anvil_tex_usage_plan_t aplan = { decl_u, 0u, 0u };
    if (tp && tp->plan_tex_usage) tp->plan_tex_usage(&req, &aplan);

    out->usage_flags        = geom_u | (aplan.active_usage & BS_ANVIL_TEX_USE_MASK);
    out->deferred_uf        = aplan.deferred_usage;
    out->policy_flags       = aplan.policy_flags;
    out->explicit_transient = ((aplan.policy_flags & BS_ANVIL_TEX_POL_EXPLICIT_TRANSIENT) != 0u) ? 1u : 0u;
    out->is_memoryless      = ((aplan.active_usage & BS_ANVIL_TEX_USE_MEMORYLESS) != 0u) ? 1u : 0u;
}

uint32_t p_vk_image_layout_resolve_view_type(uint32_t sample_count, int is_3d, int is_cube,
                                             uint32_t par_w, uint32_t par_h, uint32_t par_lays,
                                             uint32_t raw_vt, uint32_t layer_count,
                                             uint32_t *io_base_mip, uint32_t *io_mip_count) {
    if (sample_count > 1u) {
        if (io_base_mip)  *io_base_mip  = 0u;
        if (io_mip_count) *io_mip_count = 1u;
        if ((raw_vt == 0u || raw_vt == 1u) && par_lays > 1u) return 1u;
        if ((raw_vt == 4u || raw_vt == 5u) && par_lays <= 1u) return 2u;
        return 0u;
    }
    if (is_3d) return 0u;
    if ((raw_vt == 0u || raw_vt == 1u) && (par_lays > 1u || is_cube)) return 1u;
    if ((raw_vt == 4u || raw_vt == 5u) && (is_cube || par_lays <= 1u)) return 2u;
    if (raw_vt == 3u && (!is_cube || par_lays > 6u) && layer_count == 6u && par_w == par_h) return 3u;
    if (raw_vt == 6u && layer_count >= 6u && (layer_count % 6u) == 0u && par_w == par_h) return 4u;
    return 0u;
}

void p_vk_image_layout_calc_linear_region(const bs_forge_frame_contract_v1_t *frame,
                                          uint32_t mtl_fmt, uint32_t aspect_mask,
                                          uint32_t dx, uint32_t dy, uint32_t w, uint32_t h,
                                          vk_linear_region_bytes_t *out) {
    if (!out) return;
    int is_st = (aspect_mask == 4u) ? 1 : 0;
    uint32_t fbw = 1u, fbh = 1u;
    uint32_t bc  = (is_st || !frame || !frame->fmt_block_info) ? 0u : frame->fmt_block_info(mtl_fmt, &fbw, &fbh);
    uint32_t bpp = is_st ? 1u : vk_mtl_fmt_bpp(frame, mtl_fmt);
    if (bpp == 0u && bc == 0u) bpp = 4u;
    out->row_bytes = bc ? (((w + fbw - 1u) / fbw) * bc) : (w * bpp);
    out->rows      = bc ? ((h + fbh - 1u) / fbh) : h;
    out->dx_bytes  = bc ? ((dx / fbw) * bc) : (dx * bpp);
    out->dy_rows   = bc ? (dy / fbh) : dy;
}

void p_vk_image_layout_decode_view_swizzle(uint32_t vp_swizzle, uint32_t vp_vk_fmt, int has_parent,
                                           uint32_t par_vk_fmt, uint32_t par_mtl_fmt,
                                           uint32_t par_vk_usage, uint32_t par_usage_flags,
                                           vk_view_swiz_plan_t *out) {
    if (!out) return;
    uint32_t sw[4] = {
        vk_map_swizzle_ch(vp_swizzle & 0xFu, 2u),        vk_map_swizzle_ch((vp_swizzle >> 4) & 0xFu, 3u),
        vk_map_swizzle_ch((vp_swizzle >> 8) & 0xFu, 4u), vk_map_swizzle_ch((vp_swizzle >> 12) & 0xFu, 5u),
    };
    int has_sw = (sw[0] != 2u || sw[1] != 3u || sw[2] != 4u || sw[3] != 5u);
    uint32_t raw_sw = has_sw ? (0x80000000u | sw[0] | (sw[1] << 4) | (sw[2] << 8) | (sw[3] << 12)) : 0u;
    int alias_sw = has_sw;
    uint32_t want_fmt = vp_vk_fmt ? vk_map_vk_fmt_to_mtl(vp_vk_fmt) : 0u;
    if (has_parent) {
        uint32_t vf = vp_vk_fmt ? vp_vk_fmt : par_vk_fmt;
        if (want_fmt == 0u && par_vk_fmt != 0u && par_mtl_fmt != vk_map_vk_fmt_to_mtl(par_vk_fmt)) {
            want_fmt = vk_map_vk_fmt_to_mtl(par_vk_fmt);
        }
        vk_mtl_norm_fmt_swizzle(vf, want_fmt ? want_fmt : par_mtl_fmt,
                                (has_sw || !(par_vk_usage & VK_WIRE_IMG_USAGE_DEPTH_ATT)), (vf == 3u), sw);
        has_sw   = (sw[0] != 2u || sw[1] != 3u || sw[2] != 4u || sw[3] != 5u);
        alias_sw = (vf == 3u && (par_usage_flags & BS_CORE_TEX_USAGE_SWIZZLE_BGRA)) ? alias_sw : has_sw;
    }
    out->want_fmt     = want_fmt;
    out->raw_mtl_swiz = raw_sw;
    out->mtl_swiz     = has_sw ? (0x80000000u | sw[0] | (sw[1] << 4) | (sw[2] << 8) | (sw[3] << 12)) : 0u;
    out->alias_swiz   = alias_sw;
}

void p_vk_image_layout_plan_border_shadow(uint32_t par_w, uint32_t par_h, uint32_t par_d,
                                          uint32_t par_layers, uint32_t par_mtl_fmt, uint32_t par_usage_flags,
                                          int par_is_3d, int par_is_cube,
                                          uint32_t base_mip, uint32_t mip_cnt, uint32_t layer_cnt,
                                          uint32_t raw_vt, uint32_t eff_fmt,
                                          uint32_t raw_mtl_swiz, uint32_t mtl_swiz,
                                          vk_border_shadow_plan_t *out) {
    if (!out) return;
    bs_mem_zero(NULL, out, sizeof(*out));
    uint32_t src_dim = par_is_3d ? 2u : ((par_is_cube || par_layers > 1u) ? 1u : 0u);
    uint32_t mc = mip_cnt ? mip_cnt : 1u, lc = layer_cnt ? layer_cnt : 1u;
    uint32_t vw = par_w >> base_mip; if (vw == 0u) vw = 1u;
    uint32_t vh = par_h >> base_mip; if (vh == 0u) vh = 1u;
    uint32_t vd = par_is_3d ? (par_d >> base_mip) : 1u; if (vd == 0u) vd = 1u;
    int is_b5 = (eff_fmt == 41u) ? 1 : 0;
    uint32_t bk_uf = 1u | 4u | 16u;
    if (src_dim == 2u)      bk_uf |= (3u << 8) | ((vd & 0xFFFFu) << 16);
    else if (src_dim == 1u) bk_uf |= (1u << 8) | ((lc & 0xFFFFu) << 16);
    uint32_t shadow_tt = 0u;
    if (src_dim == 0u && (raw_vt == 4u || raw_vt == 5u)) shadow_tt = 2u;
    else if (src_dim == 1u) {
        if (raw_vt == 0u || raw_vt == 1u)  shadow_tt = 1u;
        else if (raw_vt == 3u && lc >= 6u) shadow_tt = 3u;
        else if (raw_vt == 6u && lc >= 6u) shadow_tt = 4u;
    }
    uint32_t sh_swiz = (eff_fmt == 1u) ? vk_mtl_compose_a8_swizzle(mtl_swiz)
                     : ((eff_fmt == 42u && (par_usage_flags & BS_CORE_TEX_USAGE_SWIZZLE_BGRA) != 0u)
                            ? raw_mtl_swiz : mtl_swiz);
    out->vw = vw; out->vh = vh; out->vd = vd; out->mc = mc; out->lc = lc;
    out->src_dim = src_dim;
    out->bk_fmt = is_b5 ? 23u : 70u;
    out->sh_fmt = is_b5 ? 43u : 70u;
    out->bk_uf  = bk_uf;
    out->shadow_tt = shadow_tt;
    out->sh_swiz   = sh_swiz;
    out->need_src_view = (par_mtl_fmt != eff_fmt || par_is_cube) ? 1u : 0u;
    out->is_b5         = is_b5 ? 1u : 0u;
}

void p_vk_image_layout_calc_upload_stride(const bs_forge_frame_contract_v1_t *frame,
                                          uint32_t mtl_fmt, uint32_t img_w, uint32_t img_h,
                                          uint32_t img_layers, int is_3d, int is_packed_422,
                                          const vk_upload_img_pkt_t *up,
                                          vk_tex_copy_stride_t *out_cs, uint32_t *out_dx, uint32_t *out_dy) {
    if (!up || !out_cs) return;
    uint32_t up_w = up->width, up_rl = up->mem_row_len;
    int32_t  up_dx = up->dst_x;
    if (is_packed_422) {
        img_w = (img_w + 1u) >> 1; if (img_w == 0u) img_w = 1u;
        if (up_w > 0u)  { up_w  = (up_w  + 1u) >> 1; if (up_w  == 0u) up_w  = 1u; }
        if (up_rl > 0u) { up_rl = (up_rl + 1u) >> 1; if (up_rl == 0u) up_rl = 1u; }
        up_dx >>= 1;
    }
    p_vk_image_layout_calc_copy_stride(frame, mtl_fmt, img_w, img_h, img_layers, is_3d, up->aspect_mask,
                                       up_w, up->height, up->depth, up_rl, up->mem_img_h,
                                       up->dst_z, up->base_layer, up->layer_count, out_cs);
    if (out_dx) *out_dx = (up_dx > 0) ? (uint32_t)up_dx : 0u;
    if (out_dy) *out_dy = (up->dst_y > 0) ? (uint32_t)up->dst_y : 0u;
}

int p_vk_image_layout_subres_covers(int w_is_view, int w_is_3d, uint32_t w_bm, uint32_t w_cm,
                                    uint32_t w_bl, uint32_t w_depth, uint32_t w_layers,
                                    int t_is_view, int t_is_3d, uint32_t t_bm, uint32_t t_cm,
                                    uint32_t t_bl, uint32_t t_depth, uint32_t t_layers) {
    uint32_t e_wbm = w_is_view ? w_bm : 0u, e_wcm = w_cm ? w_cm : 1u;
    uint32_t e_tbm = t_is_view ? t_bm : 0u, e_tcm = t_cm ? t_cm : 1u;
    uint32_t e_wbl = w_is_view ? w_bl : 0u, e_wcl = (!w_is_view && w_is_3d) ? w_depth : w_layers;
    uint32_t e_tbl = t_is_view ? t_bl : 0u, e_tcl = (!t_is_view && t_is_3d) ? t_depth : t_layers;
    if (e_wcl == 0u) e_wcl = 1u;
    if (e_tcl == 0u) e_tcl = 1u;
    return (e_wbm <= e_tbm && (e_wbm + e_wcm) >= (e_tbm + e_tcm) &&
            e_wbl <= e_tbl && (e_wbl + e_wcl) >= (e_tbl + e_tcl)) ? 1 : 0;
}

int p_vk_image_layout_rt_is_recurring(const vk_rt_recur_t *st, uint32_t flip_seq) {
    if (!st || st->last_flip_p1 == 0u || st->streak < 3u) return 0;
    uint32_t cur = flip_seq + 1u;
    return (cur >= st->last_flip_p1 && (cur - st->last_flip_p1) <= 4u) ? 1 : 0;
}

void p_vk_image_layout_rt_note_pass(vk_rt_recur_t *st, uint32_t flip_seq, int is_rebuilt) {
    if (!st || !is_rebuilt) return;
    uint32_t cur = flip_seq + 1u;
    if (st->last_flip_p1 == cur) return;
    if (st->last_flip_p1 != 0u && cur > st->last_flip_p1 && (cur - st->last_flip_p1) <= 4u) {
        if (st->streak < 255u) st->streak++;
    } else {
        st->streak = 1u;
    }
    st->last_flip_p1 = cur;
}
