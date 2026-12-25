/*
 * Blacksmith/patrons/patron_vk/src/p_vk_abi_maps.c
 * ARM64 Forge Vulkan -> Metal/Core translation tables (pure C11, ZERO Vulkan/Metal headers).
 * Compiled with -fvisibility=hidden (ZERO exported symbols, ZERO mutable globals).
 */
#include "p_vk_abi_maps.h"
#include "bs_abi_temper.h"
#include "bs_core_abi.h"
#include "bs_smelter.h"
#include "bs_bellows_mem_ops.h"
#include "bs_forge_frame_contract.h"
#include "p_vk_internal.h"
#include "p_vk_kit_spirv.h"
#include "bs_abi_vk_wire.h"

#include <stddef.h>

static constexpr uint16_t kVkFmtToMtl[185] = {
    [2]   = 42u,  /* VK_FORMAT_R4G4B4A4_UNORM_PACK16    -> MTLPixelFormatABGR4Unorm */
    [3]   = 42u,  /* VK_FORMAT_B4G4R4A4_UNORM_PACK16    -> MTLPixelFormatABGR4Unorm (+ SWIZZLE_BGRA) */
    [4]   = 40u,  /* VK_FORMAT_R5G6B5_UNORM_PACK16      -> MTLPixelFormatB5G6R5Unorm */
    [6]   = 41u,  /* VK_FORMAT_R5G5B5A1_UNORM_PACK16    -> MTLPixelFormatA1BGR5Unorm */
    [8]   = 43u,  /* VK_FORMAT_A1R5G5B5_UNORM_PACK16    -> MTLPixelFormatBGR5A1Unorm */
    [9]   = 10u,  /* VK_FORMAT_R8_UNORM                 -> MTLPixelFormatR8Unorm */
    [10]  = 12u,  /* VK_FORMAT_R8_SNORM                 -> MTLPixelFormatR8Snorm */
    [13]  = 13u,  /* VK_FORMAT_R8_UINT                  -> MTLPixelFormatR8Uint */
    [14]  = 14u,  /* VK_FORMAT_R8_SINT                  -> MTLPixelFormatR8Sint */
    [15]  = 11u,  /* VK_FORMAT_R8_SRGB                  -> MTLPixelFormatR8Unorm_sRGB */
    [16]  = 30u,  /* VK_FORMAT_R8G8_UNORM               -> MTLPixelFormatRG8Unorm */
    [17]  = 32u,  /* VK_FORMAT_R8G8_SNORM               -> MTLPixelFormatRG8Snorm */
    [20]  = 33u,  /* VK_FORMAT_R8G8_UINT                -> MTLPixelFormatRG8Uint */
    [21]  = 34u,  /* VK_FORMAT_R8G8_SINT                -> MTLPixelFormatRG8Sint */
    [22]  = 31u,  /* VK_FORMAT_R8G8_SRGB                -> MTLPixelFormatRG8Unorm_sRGB */
    [37]  = 70u,  /* VK_FORMAT_R8G8B8A8_UNORM           -> MTLPixelFormatRGBA8Unorm */
    [38]  = 72u,  /* VK_FORMAT_R8G8B8A8_SNORM           -> MTLPixelFormatRGBA8Snorm */
    [41]  = 73u,  /* VK_FORMAT_R8G8B8A8_UINT            -> MTLPixelFormatRGBA8Uint */
    [42]  = 74u,  /* VK_FORMAT_R8G8B8A8_SINT            -> MTLPixelFormatRGBA8Sint */
    [43]  = 71u,  /* VK_FORMAT_R8G8B8A8_SRGB            -> MTLPixelFormatRGBA8Unorm_sRGB */
    [44]  = 80u,  /* VK_FORMAT_B8G8R8A8_UNORM           -> MTLPixelFormatBGRA8Unorm */
    [50]  = 81u,  /* VK_FORMAT_B8G8R8A8_SRGB            -> MTLPixelFormatBGRA8Unorm_sRGB */
    [51]  = 70u,  /* VK_FORMAT_A8B8G8R8_UNORM_PACK32    -> MTLPixelFormatRGBA8Unorm */
    [52]  = 72u,  /* VK_FORMAT_A8B8G8R8_SNORM_PACK32    -> MTLPixelFormatRGBA8Snorm */
    [55]  = 73u,  /* VK_FORMAT_A8B8G8R8_UINT_PACK32     -> MTLPixelFormatRGBA8Uint */
    [56]  = 74u,  /* VK_FORMAT_A8B8G8R8_SINT_PACK32     -> MTLPixelFormatRGBA8Sint */
    [57]  = 71u,  /* VK_FORMAT_A8B8G8R8_SRGB_PACK32     -> MTLPixelFormatRGBA8Unorm_sRGB */
    [58]  = 94u,  /* VK_FORMAT_A2R10G10B10_UNORM_PACK32 -> MTLPixelFormatBGR10A2Unorm */
    [64]  = 90u,  /* VK_FORMAT_A2B10G10R10_UNORM_PACK32 -> MTLPixelFormatRGB10A2Unorm */
    [68]  = 91u,  /* VK_FORMAT_A2B10G10R10_UINT_PACK32  -> MTLPixelFormatRGB10A2Uint */
    [70]  = 20u,  /* VK_FORMAT_R16_UNORM                -> MTLPixelFormatR16Unorm */
    [71]  = 22u,  /* VK_FORMAT_R16_SNORM                -> MTLPixelFormatR16Snorm */
    [74]  = 23u,  /* VK_FORMAT_R16_UINT                 -> MTLPixelFormatR16Uint */
    [75]  = 24u,  /* VK_FORMAT_R16_SINT                 -> MTLPixelFormatR16Sint */
    [76]  = 25u,  /* VK_FORMAT_R16_SFLOAT               -> MTLPixelFormatR16Float */
    [77]  = 60u,  /* VK_FORMAT_R16G16_UNORM             -> MTLPixelFormatRG16Unorm */
    [78]  = 62u,  /* VK_FORMAT_R16G16_SNORM             -> MTLPixelFormatRG16Snorm */
    [81]  = 63u,  /* VK_FORMAT_R16G16_UINT              -> MTLPixelFormatRG16Uint */
    [82]  = 64u,  /* VK_FORMAT_R16G16_SINT              -> MTLPixelFormatRG16Sint */
    [83]  = 65u,  /* VK_FORMAT_R16G16_SFLOAT            -> MTLPixelFormatRG16Float */
    [91]  = 110u, /* VK_FORMAT_R16G16B16A16_UNORM       -> MTLPixelFormatRGBA16Unorm */
    [92]  = 112u, /* VK_FORMAT_R16G16B16A16_SNORM       -> MTLPixelFormatRGBA16Snorm */
    [95]  = 113u, /* VK_FORMAT_R16G16B16A16_UINT        -> MTLPixelFormatRGBA16Uint */
    [96]  = 114u, /* VK_FORMAT_R16G16B16A16_SINT        -> MTLPixelFormatRGBA16Sint */
    [97]  = 115u, /* VK_FORMAT_R16G16B16A16_SFLOAT      -> MTLPixelFormatRGBA16Float */
    [98]  = 53u,  /* VK_FORMAT_R32_UINT                 -> MTLPixelFormatR32Uint */
    [99]  = 54u,  /* VK_FORMAT_R32_SINT                 -> MTLPixelFormatR32Sint */
    [100] = 55u,  /* VK_FORMAT_R32_SFLOAT               -> MTLPixelFormatR32Float */
    [101] = 103u, /* VK_FORMAT_R32G32_UINT              -> MTLPixelFormatRG32Uint */
    [102] = 104u, /* VK_FORMAT_R32G32_SINT              -> MTLPixelFormatRG32Sint */
    [103] = 105u, /* VK_FORMAT_R32G32_SFLOAT            -> MTLPixelFormatRG32Float */
    [107] = 123u, /* VK_FORMAT_R32G32B32A32_UINT        -> MTLPixelFormatRGBA32Uint */
    [108] = 124u, /* VK_FORMAT_R32G32B32A32_SINT        -> MTLPixelFormatRGBA32Sint */
    [109] = 125u, /* VK_FORMAT_R32G32B32A32_SFLOAT      -> MTLPixelFormatRGBA32Float */
    [122] = 92u,  /* VK_FORMAT_B10G11R11_UFLOAT_PACK32  -> MTLPixelFormatRG11B10Float */
    [123] = 93u,  /* VK_FORMAT_E5B9G9R9_UFLOAT_PACK32   -> MTLPixelFormatRGB9E5Float */
    [124] = 250u, /* VK_FORMAT_D16_UNORM                -> MTLPixelFormatDepth16Unorm */
    [126] = 252u, /* VK_FORMAT_D32_SFLOAT               -> MTLPixelFormatDepth32Float */
    [127] = 253u, /* VK_FORMAT_S8_UINT                  -> MTLPixelFormatStencil8 */
    [129] = 260u, /* VK_FORMAT_D24_UNORM_S8_UINT        -> MTLPixelFormatDepth32Float_Stencil8 */
    [130] = 260u, /* VK_FORMAT_D32_SFLOAT_S8_UINT       -> MTLPixelFormatDepth32Float_Stencil8 */
    [131] = 130u, /* VK_FORMAT_BC1_RGB_UNORM_BLOCK      -> MTLPixelFormatBC1_RGBA */
    [132] = 131u, /* VK_FORMAT_BC1_RGB_SRGB_BLOCK       -> MTLPixelFormatBC1_RGBA_sRGB */
    [133] = 130u, /* VK_FORMAT_BC1_RGBA_UNORM_BLOCK     -> MTLPixelFormatBC1_RGBA */
    [134] = 131u, /* VK_FORMAT_BC1_RGBA_SRGB_BLOCK      -> MTLPixelFormatBC1_RGBA_sRGB */
    [135] = 132u, /* VK_FORMAT_BC2_UNORM_BLOCK          -> MTLPixelFormatBC2_RGBA */
    [136] = 133u, /* VK_FORMAT_BC2_SRGB_BLOCK           -> MTLPixelFormatBC2_RGBA_sRGB */
    [137] = 134u, /* VK_FORMAT_BC3_UNORM_BLOCK          -> MTLPixelFormatBC3_RGBA */
    [138] = 135u, /* VK_FORMAT_BC3_SRGB_BLOCK           -> MTLPixelFormatBC3_RGBA_sRGB */
    [139] = 140u, /* VK_FORMAT_BC4_UNORM_BLOCK          -> MTLPixelFormatBC4_RUnorm */
    [140] = 141u, /* VK_FORMAT_BC4_SNORM_BLOCK          -> MTLPixelFormatBC4_RSnorm */
    [141] = 142u, /* VK_FORMAT_BC5_UNORM_BLOCK          -> MTLPixelFormatBC5_RGUnorm */
    [142] = 143u, /* VK_FORMAT_BC5_SNORM_BLOCK          -> MTLPixelFormatBC5_RGSnorm */
    [143] = 151u, /* VK_FORMAT_BC6H_UFLOAT_BLOCK        -> MTLPixelFormatBC6H_RGBUfloat */
    [144] = 150u, /* VK_FORMAT_BC6H_SFLOAT_BLOCK        -> MTLPixelFormatBC6H_RGBFloat */
    [145] = 152u, /* VK_FORMAT_BC7_UNORM_BLOCK          -> MTLPixelFormatBC7_RGBAUnorm */
    [146] = 153u, /* VK_FORMAT_BC7_SRGB_BLOCK           -> MTLPixelFormatBC7_RGBAUnorm_sRGB */
    [147] = 180u, /* VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK   -> MTLPixelFormatETC2_RGB8 */
    [148] = 181u, /* VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK    -> MTLPixelFormatETC2_RGB8_sRGB */
    [149] = 182u, /* VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK -> MTLPixelFormatETC2_RGB8A1 */
    [150] = 183u, /* VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK  -> MTLPixelFormatETC2_RGB8A1_sRGB */
    [151] = 178u, /* VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK -> MTLPixelFormatEAC_RGBA8 */
    [152] = 179u, /* VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK  -> MTLPixelFormatEAC_RGBA8_sRGB */
    [153] = 170u, /* VK_FORMAT_EAC_R11_UNORM_BLOCK       -> MTLPixelFormatEAC_R11Unorm */
    [154] = 172u, /* VK_FORMAT_EAC_R11_SNORM_BLOCK       -> MTLPixelFormatEAC_R11Snorm */
    [155] = 174u, /* VK_FORMAT_EAC_R11G11_UNORM_BLOCK    -> MTLPixelFormatEAC_RG11Unorm */
    [156] = 176u, /* VK_FORMAT_EAC_R11G11_SNORM_BLOCK    -> MTLPixelFormatEAC_RG11Snorm */
    [157] = 204u, /* VK_FORMAT_ASTC_4x4_UNORM_BLOCK      -> MTLPixelFormatASTC_4x4_LDR */
    [158] = 186u, /* VK_FORMAT_ASTC_4x4_SRGB_BLOCK       -> MTLPixelFormatASTC_4x4_sRGB */
    [159] = 205u, /* VK_FORMAT_ASTC_5x4_UNORM_BLOCK      -> MTLPixelFormatASTC_5x4_LDR */
    [160] = 187u, /* VK_FORMAT_ASTC_5x4_SRGB_BLOCK       -> MTLPixelFormatASTC_5x4_sRGB */
    [161] = 206u, /* VK_FORMAT_ASTC_5x5_UNORM_BLOCK      -> MTLPixelFormatASTC_5x5_LDR */
    [162] = 188u, /* VK_FORMAT_ASTC_5x5_SRGB_BLOCK       -> MTLPixelFormatASTC_5x5_sRGB */
    [163] = 207u, /* VK_FORMAT_ASTC_6x5_UNORM_BLOCK      -> MTLPixelFormatASTC_6x5_LDR */
    [164] = 189u, /* VK_FORMAT_ASTC_6x5_SRGB_BLOCK       -> MTLPixelFormatASTC_6x5_sRGB */
    [165] = 208u, /* VK_FORMAT_ASTC_6x6_UNORM_BLOCK      -> MTLPixelFormatASTC_6x6_LDR */
    [166] = 190u, /* VK_FORMAT_ASTC_6x6_SRGB_BLOCK       -> MTLPixelFormatASTC_6x6_sRGB */
    [167] = 210u, /* VK_FORMAT_ASTC_8x5_UNORM_BLOCK      -> MTLPixelFormatASTC_8x5_LDR */
    [168] = 192u, /* VK_FORMAT_ASTC_8x5_SRGB_BLOCK       -> MTLPixelFormatASTC_8x5_sRGB */
    [169] = 211u, /* VK_FORMAT_ASTC_8x6_UNORM_BLOCK      -> MTLPixelFormatASTC_8x6_LDR */
    [170] = 193u, /* VK_FORMAT_ASTC_8x6_SRGB_BLOCK       -> MTLPixelFormatASTC_8x6_sRGB */
    [171] = 212u, /* VK_FORMAT_ASTC_8x8_UNORM_BLOCK      -> MTLPixelFormatASTC_8x8_LDR */
    [172] = 194u, /* VK_FORMAT_ASTC_8x8_SRGB_BLOCK       -> MTLPixelFormatASTC_8x8_sRGB */
    [173] = 213u, /* VK_FORMAT_ASTC_10x5_UNORM_BLOCK     -> MTLPixelFormatASTC_10x5_LDR */
    [174] = 195u, /* VK_FORMAT_ASTC_10x5_SRGB_BLOCK      -> MTLPixelFormatASTC_10x5_sRGB */
    [175] = 214u, /* VK_FORMAT_ASTC_10x6_UNORM_BLOCK     -> MTLPixelFormatASTC_10x6_LDR */
    [176] = 196u, /* VK_FORMAT_ASTC_10x6_SRGB_BLOCK      -> MTLPixelFormatASTC_10x6_sRGB */
    [177] = 215u, /* VK_FORMAT_ASTC_10x8_UNORM_BLOCK     -> MTLPixelFormatASTC_10x8_LDR */
    [178] = 197u, /* VK_FORMAT_ASTC_10x8_SRGB_BLOCK      -> MTLPixelFormatASTC_10x8_sRGB */
    [179] = 216u, /* VK_FORMAT_ASTC_10x10_UNORM_BLOCK    -> MTLPixelFormatASTC_10x10_LDR */
    [180] = 198u, /* VK_FORMAT_ASTC_10x10_SRGB_BLOCK     -> MTLPixelFormatASTC_10x10_sRGB */
    [181] = 217u, /* VK_FORMAT_ASTC_12x10_UNORM_BLOCK    -> MTLPixelFormatASTC_12x10_LDR */
    [182] = 199u, /* VK_FORMAT_ASTC_12x10_SRGB_BLOCK     -> MTLPixelFormatASTC_12x10_sRGB */
    [183] = 218u, /* VK_FORMAT_ASTC_12x12_UNORM_BLOCK    -> MTLPixelFormatASTC_12x12_LDR */
    [184] = 200u, /* VK_FORMAT_ASTC_12x12_SRGB_BLOCK     -> MTLPixelFormatASTC_12x12_sRGB */
};

static constexpr uint16_t kVkAstcHdrToMtl[14] = {
    222u, 223u, 224u, 225u, 226u, 228u, 229u, 230u, 231u, 232u, 233u, 234u, 235u, 236u,
};

static constexpr vk_ycbcr_fmt_info_t kVkYcbcrFmtTable[7] = {
    { 1000156000u, 1u, 3u, 2u, 1u, { 70u, 0u,  0u  }, { 37u, 0u,  0u } }, /* G8B8G8R8_422_UNORM */
    { 1000156001u, 1u, 4u, 2u, 1u, { 70u, 0u,  0u  }, { 37u, 0u,  0u } }, /* B8G8R8G8_422_UNORM */
    { 1000156002u, 3u, 2u, 2u, 2u, { 10u, 10u, 10u }, { 9u,  9u,  9u } }, /* G8_B8_R8_3PLANE_420_UNORM */
    { 1000156003u, 2u, 1u, 2u, 2u, { 10u, 30u, 0u  }, { 9u,  16u, 0u } }, /* G8_B8R8_2PLANE_420_UNORM */
    { 1000156004u, 3u, 2u, 2u, 1u, { 10u, 10u, 10u }, { 9u,  9u,  9u } }, /* G8_B8_R8_3PLANE_422_UNORM */
    { 1000156005u, 2u, 1u, 2u, 1u, { 10u, 30u, 0u  }, { 9u,  16u, 0u } }, /* G8_B8R8_2PLANE_422_UNORM */
    { 1000156006u, 3u, 2u, 1u, 1u, { 10u, 10u, 10u }, { 9u,  9u,  9u } }, /* G8_B8_R8_3PLANE_444_UNORM */
};

int vk_mtl_ycbcr_fmt_info(uint32_t vk_fmt, vk_ycbcr_fmt_info_t *out) {
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kVkYcbcrFmtTable) / sizeof(kVkYcbcrFmtTable[0])); i++) {
        if (kVkYcbcrFmtTable[i].vk_fmt == vk_fmt) {
            if (out) *out = kVkYcbcrFmtTable[i];
            return 1;
        }
    }
    return 0;
}

int vk_mtl_ycbcr_plane_idx(uint32_t aspect_mask) {
    if (aspect_mask == VK_WIRE_ASPECT_PLANE_0) return 0;
    if (aspect_mask == VK_WIRE_ASPECT_PLANE_1) return 1;
    if (aspect_mask == VK_WIRE_ASPECT_PLANE_2) return 2;
    return -1;
}

void vk_mtl_unorm_channel_bits(uint32_t vk_fmt, uint8_t out_bits[3]) {
    if (!out_bits) return;
    out_bits[0] = 0u; out_bits[1] = 0u; out_bits[2] = 0u;
    if (vk_mtl_ycbcr_fmt_info(vk_fmt, NULL)) {
        out_bits[0] = 8u; out_bits[1] = 8u; out_bits[2] = 8u;
        return;
    }
    static constexpr struct { uint32_t f; uint8_t r, g, b; } kUnormBits[] = {
        { 2u,  4u,  4u,  4u  }, /* R4G4B4A4_UNORM_PACK16 */
        { 3u,  4u,  4u,  4u  }, /* B4G4R4A4_UNORM_PACK16 */
        { 4u,  5u,  6u,  5u  }, /* R5G6B5_UNORM_PACK16 */
        { 6u,  5u,  5u,  5u  }, /* R5G5B5A1_UNORM_PACK16 */
        { 8u,  5u,  5u,  5u  }, /* A1R5G5B5_UNORM_PACK16 */
        { 9u,  8u,  8u,  8u  }, /* R8_UNORM */
        { 16u, 8u,  8u,  8u  }, /* R8G8_UNORM */
        { 37u, 8u,  8u,  8u  }, /* R8G8B8A8_UNORM */
        { 44u, 8u,  8u,  8u  }, /* B8G8R8A8_UNORM */
        { 51u, 8u,  8u,  8u  }, /* A8B8G8R8_UNORM_PACK32 */
        { 58u, 10u, 10u, 10u }, /* A2R10G10B10_UNORM_PACK32 */
        { 64u, 10u, 10u, 10u }, /* A2B10G10R10_UNORM_PACK32 */
        { 70u, 16u, 16u, 16u }, /* R16_UNORM */
        { 77u, 16u, 16u, 16u }, /* R16G16_UNORM */
        { 91u, 16u, 16u, 16u }, /* R16G16B16A16_UNORM */
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kUnormBits) / sizeof(kUnormBits[0])); i++) {
        if (kUnormBits[i].f == vk_fmt) {
            out_bits[0] = kUnormBits[i].r;
            out_bits[1] = kUnormBits[i].g;
            out_bits[2] = kUnormBits[i].b;
            return;
        }
    }
}

uint32_t vk_map_vk_fmt_to_mtl(uint32_t f) {
    if (f == 1000470001u) return 1u; /* VK_FORMAT_A8_UNORM -> MTLPixelFormatA8Unorm */
    if (f >= 1000066000u && f <= 1000066013u) return (uint32_t)kVkAstcHdrToMtl[f - 1000066000u];
    vk_ycbcr_fmt_info_t yi;
    if (vk_mtl_ycbcr_fmt_info(f, &yi)) return (uint32_t)yi.plane_mtl_fmt[0];
    return (f < (uint32_t)(sizeof(kVkFmtToMtl) / sizeof(kVkFmtToMtl[0])))
        ? (uint32_t)kVkFmtToMtl[f] : 0u;
}

uint32_t vk_map_vk_rgb_texbuf_fmt_to_mtl(uint32_t f) {
    static constexpr struct { uint8_t vk; uint8_t mtl; } kRgbTexBuf[12] = {
        { 23u,  45u  }, /* VK_FORMAT_R8G8B8_UNORM      -> MTLPixelFormatRGB8Unorm */
        { 24u,  46u  }, /* VK_FORMAT_R8G8B8_SNORM      -> MTLPixelFormatRGB8Snorm */
        { 27u,  47u  }, /* VK_FORMAT_R8G8B8_UINT       -> MTLPixelFormatRGB8Uint */
        { 28u,  48u  }, /* VK_FORMAT_R8G8B8_SINT       -> MTLPixelFormatRGB8Sint */
        { 84u,  95u  }, /* VK_FORMAT_R16G16B16_UNORM   -> MTLPixelFormatRGB16Unorm */
        { 85u,  96u  }, /* VK_FORMAT_R16G16B16_SNORM   -> MTLPixelFormatRGB16Snorm */
        { 88u,  97u  }, /* VK_FORMAT_R16G16B16_UINT    -> MTLPixelFormatRGB16Uint */
        { 89u,  98u  }, /* VK_FORMAT_R16G16B16_SINT    -> MTLPixelFormatRGB16Sint */
        { 90u,  99u  }, /* VK_FORMAT_R16G16B16_SFLOAT  -> MTLPixelFormatRGB16Float */
        { 104u, 120u }, /* VK_FORMAT_R32G32B32_UINT    -> MTLPixelFormatRGB32Uint */
        { 105u, 121u }, /* VK_FORMAT_R32G32B32_SINT    -> MTLPixelFormatRGB32Sint */
        { 106u, 122u }, /* VK_FORMAT_R32G32B32_SFLOAT  -> MTLPixelFormatRGB32Float */
    };
    for (uint32_t i = 0u; i < 12u; i++) {
        if ((uint32_t)kRgbTexBuf[i].vk == f) return (uint32_t)kRgbTexBuf[i].mtl;
    }
    return 0u;
}

uint32_t vk_map_swapchain_vk_fmt_to_mtl(uint32_t vk_format) {
    if (vk_format == 50u || vk_format == 43u) return 81u;  /* BGRA8Unorm_sRGB */
    if (vk_format == 97u)                     return 115u; /* RGBA16Float */
    if (vk_format == 64u)                     return 90u;  /* RGB10A2Unorm */
    return BS_CORE_FMT_BGRA8_UNORM;
}

uint32_t vk_map_vtx_fmt_legacy(uint32_t f) {
    static constexpr struct { uint32_t vk; uint32_t mtl; } kLeg[] = {
        { 100u, 1u }, { 103u, 2u }, { 106u, 3u }, { 109u, 4u }, { 37u, 5u },
    };
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kLeg) / sizeof(kLeg[0])); i++) {
        if (kLeg[i].vk == f) return kLeg[i].mtl;
    }
    return 0u;
}

static constexpr uint8_t kVkVtxFmtToMtl[122] = {
    [9]   = 47u, [10]  = 48u, [11]  = 78u, [12]  = 79u, [13]  = 45u, [14]  = 46u,
    [16]  = 7u,  [17]  = 10u, [18]  = 80u, [19]  = 81u, [20]  = 1u,  [21]  = 4u,
    [23]  = 8u,  [24]  = 11u, [25]  = 82u, [26]  = 83u, [27]  = 2u,  [28]  = 5u,
    [37]  = 9u,  [38]  = 12u, [39]  = 60u, [40]  = 61u,
    [41]  = 3u,  [42]  = 6u,  [43]  = 9u,  [44]  = 42u,
    [46]  = 62u, [47]  = 63u, [50]  = 42u, [51]  = 9u,
    [52]  = 12u, [53]  = 60u, [54]  = 61u, [55]  = 3u,
    [56]  = 6u,  [57]  = 9u,  [58]  = 54u, [59]  = 55u,
    [60]  = 58u, [61]  = 59u, [64]  = 41u, [65]  = 40u,
    [66]  = 56u, [67]  = 57u, [70]  = 51u, [71]  = 52u,
    [72]  = 84u, [73]  = 85u, [74]  = 49u, [75]  = 50u, [76]  = 53u, [77]  = 19u,
    [78]  = 22u, [79]  = 86u, [80]  = 87u, [81]  = 13u, [82]  = 16u, [83]  = 25u,
    [84]  = 20u, [85]  = 23u, [86]  = 88u, [87]  = 89u, [88]  = 14u, [89]  = 17u,
    [90]  = 26u, [91]  = 21u, [92]  = 24u, [93]  = 64u,
    [94]  = 65u, [95]  = 15u, [96]  = 18u, [97]  = 27u,
    [98]  = 36u, [99]  = 32u, [100] = 28u, [101] = 37u,
    [102] = 33u, [103] = 29u, [104] = 38u, [105] = 34u,
    [106] = 30u, [107] = 39u, [108] = 35u, [109] = 31u,
    [110] = 66u, [111] = 67u, [112] = 68u, [113] = 69u,
    [114] = 70u, [115] = 71u, [116] = 72u, [117] = 73u,
    [118] = 74u, [119] = 75u, [120] = 76u, [121] = 77u,
};

uint32_t vk_map_vtx_fmt_to_mtl(uint32_t f) {
    return (f < (uint32_t)(sizeof(kVkVtxFmtToMtl) / sizeof(kVkVtxFmtToMtl[0])))
        ? (uint32_t)kVkVtxFmtToMtl[f] : 0u;
}

uint32_t vk_map_color_write_mask(uint32_t m) {
    uint32_t r = 0u;
    if (m & 1u) r |= 8u;
    if (m & 2u) r |= 4u;
    if (m & 4u) r |= 2u;
    if (m & 8u) r |= 1u;
    return 0x10u | r;
}

static constexpr uint8_t kVkBlendFactorToMtl[19] = {
    0u, 1u, 2u, 3u, 6u, 7u, 4u, 5u, 8u, 9u,
    11u, 12u, 13u, 14u, 10u, 15u, 16u, 17u, 18u,
};

uint32_t vk_map_blend_factor(uint32_t f) {
    return (f < (uint32_t)(sizeof(kVkBlendFactorToMtl) / sizeof(kVkBlendFactorToMtl[0])))
        ? (uint32_t)kVkBlendFactorToMtl[f] : 1u; /* MTLBlendFactorOne safe fallback */
}

uint32_t vk_mtl_fmt_view_group(const bs_forge_frame_contract_v1_t *frame, uint32_t f) {
    uint32_t lin = (frame && frame->fmt_strip_srgb) ? frame->fmt_strip_srgb(f) : f;
    if (lin >= 222u && lin <= 236u && lin != 227u) return 200u + (lin - 222u); /* ASTC HDR/LDR/sRGB */
    if (lin >= 204u && lin <= 218u && lin != 209u) return 200u + (lin - 204u);
    if (lin >= 130u && lin <= 239u) return 1000u + lin;
    if (f >= 250u && f <= 262u) return 2000u + f;
    if (f == 1u || (f >= 10u && f <= 14u)) return 1u;
    if (f >= 20u  && f <= 43u)  return 2u;
    if (f >= 53u  && f <= 94u)  return 4u;
    if (f >= 103u && f <= 115u) return 8u;
    if (f >= 123u && f <= 125u) return 16u;
    return 3000u + f;
}

int vk_mtl_fmts_view_compatible(const bs_forge_frame_contract_v1_t *frame, uint32_t src_fmt, uint32_t view_fmt) {
    if (src_fmt == view_fmt || view_fmt == 0u) return 1;
    if (src_fmt == 255u && view_fmt == 262u) return 1;
    if (src_fmt == 260u && view_fmt == 261u) return 1;
    return vk_mtl_fmt_view_group(frame, src_fmt) == vk_mtl_fmt_view_group(frame, view_fmt);
}

int vk_mtl_fmts_srgb_pair(const bs_forge_frame_contract_v1_t *frame, uint32_t a, uint32_t b) {
    if (!frame || !frame->fmt_strip_srgb) return 0;
    return (a != b) && (frame->fmt_strip_srgb(a) == frame->fmt_strip_srgb(b));
}

uint32_t vk_map_swizzle_ch(uint32_t sw, uint32_t ident_mtl) {
    switch (sw) {
        case 1u: return 0u;
        case 2u: return 1u;
        case 3u: return 2u;
        case 4u: return 3u;
        case 5u: return 4u;
        case 6u: return 5u;
        default: return ident_mtl;
    }
}

void vk_mtl_norm_fmt_swizzle(uint32_t vk_fmt, uint32_t mtl_fmt, int ds_ok, int bgra4_view, uint32_t sw[4]) {
    int is_ds = ds_ok && vk_mtl_fmt_is_depth_stencil(mtl_fmt);
    int is_bc1r = (vk_fmt == 131u || vk_fmt == 132u);
    if (!is_ds && !is_bc1r && !bgra4_view) return;
    for (uint32_t k = 0u; k < 4u; k++) {
        if (bgra4_view && (sw[k] == 2u || sw[k] == 4u)) sw[k] = (sw[k] == 2u) ? 4u : 2u;
        if (is_ds && (sw[k] == 3u || sw[k] == 4u)) sw[k] = 0u;
        else if ((is_ds || is_bc1r) && sw[k] == 5u) sw[k] = 1u;
    }
}

int vk_mtl_fmt_has_alpha0_border_errata(uint32_t mtl_fmt) {
    return (mtl_fmt == 1u || mtl_fmt == 41u || mtl_fmt == 42u) ? 1 : 0;
}

uint32_t vk_mtl_compose_a8_swizzle(uint32_t mtl_swiz) {
    uint32_t out = 0x80000000u;
    for (uint32_t c = 0u; c < 4u; c++) {
        uint32_t ch = (mtl_swiz & 0x80000000u) ? ((mtl_swiz >> (c * 4u)) & 0xFu) : (2u + c);
        if (ch >= 2u && ch <= 4u) ch = 0u; /* A8_UNORM has no R/G/B channels: force Zero even for OpaqueWhite */
        out |= (ch << (c * 4u));
    }
    return out;
}

int vk_fmt_is_native_metal_host(uint32_t f) {
    if (vk_mtl_ycbcr_fmt_info(f, NULL)) return 0;
    return (f != 129u && vk_map_vk_fmt_to_mtl(f) != 0u) ? 1 : 0;
}

uint32_t vk_pack_mtl_blend_factors(uint32_t raw_vk_bf) {
    if (!(raw_vk_bf & (1u << 20))) return 0u;
    uint32_t sc = vk_map_blend_factor(raw_vk_bf & 31u) & 31u;
    uint32_t dc = vk_map_blend_factor((raw_vk_bf >> 5) & 31u) & 31u;
    uint32_t sa = vk_map_blend_factor((raw_vk_bf >> 10) & 31u) & 31u;
    uint32_t da = vk_map_blend_factor((raw_vk_bf >> 15) & 31u) & 31u;
    return (1u << 20) | sc | (dc << 5) | (sa << 10) | (da << 15);
}

void vk_pack_wire_blend_att(const vk_wire_blend_att_t *ba, uint32_t *out_blend_enable,
                            uint32_t *out_blend_factors, uint32_t *out_write_mask) {
    if (!ba) {
        if (out_write_mask)    *out_write_mask    = vk_map_color_write_mask(0xFu);
        if (out_blend_enable)  *out_blend_enable  = 0u;
        if (out_blend_factors) *out_blend_factors = 0u;
        return;
    }
    if (out_write_mask) *out_write_mask = vk_map_color_write_mask(ba->color_write_mask & 0xFu);
    if (ba->blend_enable) {
        if (out_blend_enable) {
            *out_blend_enable = 1u | ((ba->color_blend_op & 7u) << 1) | 0x80u | ((ba->alpha_blend_op & 7u) << 4);
        }
        if (out_blend_factors) {
            uint32_t raw_bf = (1u << 20) |
                              (ba->src_color_factor & 31u) |
                              ((ba->dst_color_factor & 31u) << 5) |
                              ((ba->src_alpha_factor & 31u) << 10) |
                              ((ba->dst_alpha_factor & 31u) << 15);
            *out_blend_factors = vk_pack_mtl_blend_factors(raw_bf);
        }
    } else {
        if (out_blend_enable)  *out_blend_enable  = 0u;
        if (out_blend_factors) *out_blend_factors = 0u;
    }
}

int vk_mtl_fmt_is_depth_stencil(uint32_t pf) {
    return (pf == 250u || pf == 252u || pf == 253u || pf == 260u);
}

int vk_mtl_fmt_is_srgb(const bs_forge_frame_contract_v1_t *frame, uint32_t pf) {
    return (frame && frame->fmt_strip_srgb) ? (frame->fmt_strip_srgb(pf) != pf) : 0;
}

int vk_mtl_fmt_is_bc(const bs_forge_frame_contract_v1_t *frame, uint32_t pf) {
    return (frame && frame->fmt_block_info) ? (frame->fmt_block_info(pf, NULL, NULL) != 0u) : 0;
}

uint32_t vk_mtl_fmt_bpp(const bs_forge_frame_contract_v1_t *frame, uint32_t pf) {
    if (pf == 253u) return 1u;
    uint32_t b = (frame && frame->fmt_bpp) ? frame->fmt_bpp(pf) : 0u;
    return b ? b : 4u;
}

int vk_mtl_fmt_supports_shader_write(const bs_forge_frame_contract_v1_t *frame, uint32_t pf) {
    if (vk_mtl_fmt_is_depth_stencil(pf) || vk_mtl_fmt_is_srgb(frame, pf) || vk_mtl_fmt_is_bc(frame, pf)) return 0;
    if (pf == 1u || (pf >= 40u && pf <= 43u) || pf == 93u) return 0;
    return 1;
}

int vk_mtl_fmt_supports_render_target(const bs_forge_frame_contract_v1_t *frame, uint32_t pf) {
    if (vk_mtl_fmt_is_bc(frame, pf)) return 0;
    if (pf == 93u || pf == 1u) return 0;
    return 1;
}

int vk_mtl_fmt_supports_msaa(const bs_forge_frame_contract_v1_t *frame, uint32_t pf) {
    if (vk_mtl_fmt_is_bc(frame, pf)) return 0;
    if (pf == 93u || pf == 1u) return 0;
    return 1;
}

int vk_mtl_fmt_supports_pfv(uint32_t pf) {
    if (pf == 250u || pf == 252u || pf == 253u) return 0;
    return 1;
}

int vk_mtl_fmt_needs_no_gpu_opt(uint32_t pf) {
    /* MTLPixelFormatRGB9E5Float: Apple Silicon lossless compression canonicalizes shared-exponent bits. */
    return (pf == 93u) ? 1 : 0;
}

uint32_t vk_mtl_extended_usage_backing_fmt(const bs_forge_frame_contract_v1_t *frame,
                                           uint32_t vk_fmt, uint32_t mtl_fmt,
                                           uint32_t vk_usage, uint32_t vk_flags) {
    if (!(vk_flags & VK_WIRE_IMG_CREATE_MUTABLE_FMT) || mtl_fmt == 0u ||
        vk_mtl_fmt_is_depth_stencil(mtl_fmt) || vk_mtl_fmt_is_bc(frame, mtl_fmt) ||
        vk_mtl_ycbcr_fmt_info(vk_fmt, NULL)) {
        return mtl_fmt;
    }
    int need_rt = ((vk_usage & VK_WIRE_IMG_USAGE_COLOR_ATT) != 0u &&
                   (!vk_mtl_fmt_supports_render_target(frame, mtl_fmt) || vk_fmt == 3u));
    int need_sw = ((vk_usage & VK_WIRE_IMG_USAGE_STORAGE) != 0u &&
                   !vk_mtl_fmt_supports_shader_write(frame, mtl_fmt));
    if (!need_rt && !need_sw && vk_fmt != 3u) return mtl_fmt;
    if (vk_mtl_fmt_is_srgb(frame, mtl_fmt) && frame && frame->fmt_strip_srgb) {
        return frame->fmt_strip_srgb(mtl_fmt);
    }
    uint32_t bpp = vk_mtl_fmt_bpp(frame, mtl_fmt);
    if (bpp == 1u)  return 10u;  /* MTLPixelFormatR8Unorm */
    if (bpp == 2u)  return 20u;  /* MTLPixelFormatR16Unorm */
    if (bpp == 4u)  return 70u;  /* MTLPixelFormatRGBA8Unorm */
    if (bpp == 8u)  return 110u; /* MTLPixelFormatRGBA16Unorm */
    if (bpp == 16u) return 123u; /* MTLPixelFormatRGBA32Uint */
    return mtl_fmt;
}

uint8_t vk_fmt_cap_class_host(uint32_t f) {
    if (vk_fmt_is_native_metal_host(f)) {
        if (f == 124u || f == 126u || f == 127u || f == 130u) return 4u;
        if ((f >= 131u && f <= 184u) || (f >= 1000066000u && f <= 1000066013u) ||
            f == 123u || f == 1000470001u || f == 3u) return 3u;
        if (f == 15u || f == 22u || f == 43u || f == 50u || f == 57u ||
            f == 2u || f == 4u || f == 6u || f == 8u) return 5u;
        return 2u;
    }
    return (vk_map_vtx_fmt_to_mtl(f) != 0u) ? 1u : 0u;
}

uint32_t vk_mtl_fmt_classify(uint32_t pf) {
    if (pf == 0u) return VK_MTL_FMT_CLASS_NONE;
    if (pf == BS_CORE_FMT_BGRA8_UNORM || pf == BS_CORE_FMT_RGBA8_UNORM || pf == 71u || pf == 81u) {
        return VK_MTL_FMT_CLASS_UNORM8;
    }
    if (pf == 13u  || pf == 23u  || pf == 33u  || pf == 47u  || pf == 53u  || pf == 63u ||
        pf == 73u  || pf == 91u  || pf == 97u  || pf == 103u || pf == 113u || pf == 120u || pf == 123u) {
        return VK_MTL_FMT_CLASS_UINT;
    }
    if (pf == 14u  || pf == 24u  || pf == 34u  || pf == 48u  || pf == 54u  || pf == 64u ||
        pf == 74u  || pf == 98u  || pf == 104u || pf == 114u || pf == 121u || pf == 124u) {
        return VK_MTL_FMT_CLASS_SINT;
    }
    return VK_MTL_FMT_CLASS_FLOAT;
}

static constexpr uint8_t kMtlFmtToLogicClass[128] = {
    [1]   = P_VK_LOGIC_FMT_UNORM8,     /* A8Unorm */
    [10]  = P_VK_LOGIC_FMT_UNORM8,     /* R8Unorm */
    [12]  = P_VK_LOGIC_FMT_SNORM8,     /* R8Snorm */
    [13]  = P_VK_LOGIC_FMT_UINT8,      /* R8Uint */
    [14]  = P_VK_LOGIC_FMT_SINT8,      /* R8Sint */
    [20]  = P_VK_LOGIC_FMT_UNORM16,    /* R16Unorm */
    [22]  = P_VK_LOGIC_FMT_SNORM16,    /* R16Snorm */
    [23]  = P_VK_LOGIC_FMT_UINT16,     /* R16Uint */
    [24]  = P_VK_LOGIC_FMT_SINT16,     /* R16Sint */
    [30]  = P_VK_LOGIC_FMT_UNORM8,     /* RG8Unorm */
    [32]  = P_VK_LOGIC_FMT_SNORM8,     /* RG8Snorm */
    [33]  = P_VK_LOGIC_FMT_UINT8,      /* RG8Uint */
    [34]  = P_VK_LOGIC_FMT_SINT8,      /* RG8Sint */
    [40]  = P_VK_LOGIC_FMT_UNORM565,   /* B5G6R5Unorm */
    [41]  = P_VK_LOGIC_FMT_UNORM5551,  /* A1BGR5Unorm */
    [42]  = P_VK_LOGIC_FMT_UNORM4,     /* ABGR4Unorm */
    [43]  = P_VK_LOGIC_FMT_UNORM5551,  /* BGR5A1Unorm */
    [53]  = P_VK_LOGIC_FMT_UINT32,     /* R32Uint */
    [54]  = P_VK_LOGIC_FMT_SINT32,     /* R32Sint */
    [60]  = P_VK_LOGIC_FMT_UNORM16,    /* RG16Unorm */
    [62]  = P_VK_LOGIC_FMT_SNORM16,    /* RG16Snorm */
    [63]  = P_VK_LOGIC_FMT_UINT16,     /* RG16Uint */
    [64]  = P_VK_LOGIC_FMT_SINT16,     /* RG16Sint */
    [70]  = P_VK_LOGIC_FMT_UNORM8,     /* RGBA8Unorm */
    [72]  = P_VK_LOGIC_FMT_SNORM8,     /* RGBA8Snorm */
    [73]  = P_VK_LOGIC_FMT_UINT8,      /* RGBA8Uint */
    [74]  = P_VK_LOGIC_FMT_SINT8,      /* RGBA8Sint */
    [80]  = P_VK_LOGIC_FMT_UNORM8,     /* BGRA8Unorm */
    [90]  = P_VK_LOGIC_FMT_UNORM10_A2, /* RGB10A2Unorm */
    [91]  = P_VK_LOGIC_FMT_UINT10_A2,  /* RGB10A2Uint */
    [94]  = P_VK_LOGIC_FMT_UNORM10_A2, /* BGR10A2Unorm */
    [103] = P_VK_LOGIC_FMT_UINT32,     /* RG32Uint */
    [104] = P_VK_LOGIC_FMT_SINT32,     /* RG32Sint */
    [110] = P_VK_LOGIC_FMT_UNORM16,    /* RGBA16Unorm */
    [112] = P_VK_LOGIC_FMT_SNORM16,    /* RGBA16Snorm */
    [113] = P_VK_LOGIC_FMT_UINT16,     /* RGBA16Uint */
    [114] = P_VK_LOGIC_FMT_SINT16,     /* RGBA16Sint */
    [123] = P_VK_LOGIC_FMT_UINT32,     /* RGBA32Uint */
    [124] = P_VK_LOGIC_FMT_SINT32,     /* RGBA32Sint */
};

uint8_t vk_mtl_fmt_logic_class(uint32_t mtl_fmt) {
    return (mtl_fmt < 128u) ? kMtlFmtToLogicClass[mtl_fmt] : (uint8_t)P_VK_LOGIC_FMT_NONE;
}

void vk_fill_fs_att_logic_fmts(int depth_only, uint32_t color_fmt, uint32_t extra_cnt,
                               const uint32_t *extra_fmts, uint8_t out_logic[8]) {
    for (uint32_t i = 0u; i < 8u; i++) out_logic[i] = 0u;
    if (depth_only) return;
    if (color_fmt != 0xFFFFFFFFu) {
        out_logic[0] = vk_mtl_fmt_logic_class(color_fmt ? color_fmt : BS_CORE_FMT_BGRA8_UNORM);
    }
    for (uint32_t i = 0u; extra_fmts && i < extra_cnt && i < 7u; i++) {
        out_logic[i + 1u] = vk_mtl_fmt_logic_class(extra_fmts[i]);
    }
}

uint64_t vk_pack_fs_logic_key(uint8_t enable, uint8_t op, int depth_only, uint32_t color_fmt,
                              uint32_t extra_cnt, const uint32_t *extra_fmts) {
    if (!enable || depth_only) return 0ull;
    uint8_t lf[8];
    vk_fill_fs_att_logic_fmts(depth_only, color_fmt, extra_cnt, extra_fmts, lf);
    uint64_t k = 1ull | (((uint64_t)(op & 15u)) << 1);
    for (uint32_t i = 0u; i < 8u; i++) k |= ((uint64_t)(lf[i] & 15u)) << (8u + i * 4u);
    return k;
}

int vk_mtl_fmt_is_integer(uint32_t pf) {
    uint32_t cls = vk_mtl_fmt_classify(pf);
    return (cls == VK_MTL_FMT_CLASS_UINT || cls == VK_MTL_FMT_CLASS_SINT) ? 1 : 0;
}

int vk_mtl_fmt_is_32bit_float(uint32_t pf) {
    return (pf == 55u || pf == 105u || pf == 125u) ? 1 : 0;
}

int vk_mtl_fmt_is_32bit_color(uint32_t pf) {
    return ((pf >= 53u && pf <= 55u) || (pf >= 103u && pf <= 105u) ||
            (pf >= 123u && pf <= 125u)) ? 1 : 0;
}

static constexpr uint64_t kVkFmtFeatSampled       = 0x00000001ull;
static constexpr uint64_t kVkFmtFeatStorage       = 0x00000002ull;
static constexpr uint64_t kVkFmtFeatStorAtomic    = 0x00000004ull;
static constexpr uint64_t kVkFmtFeatUniformTxb    = 0x00000008ull;
static constexpr uint64_t kVkFmtFeatStorTxb       = 0x00000010ull;
static constexpr uint64_t kVkFmtFeatStorTxbAtomic = 0x00000020ull;
static constexpr uint64_t kVkFmtFeatVtxBuf        = 0x00000040ull;
static constexpr uint64_t kVkFmtFeatColorAtt      = 0x00000080ull;
static constexpr uint64_t kVkFmtFeatColorBlend    = 0x00000100ull;
static constexpr uint64_t kVkFmtFeatDsAtt         = 0x00000200ull;
static constexpr uint64_t kVkFmtFeatBlitSrc       = 0x00000400ull;
static constexpr uint64_t kVkFmtFeatBlitDst       = 0x00000800ull;
static constexpr uint64_t kVkFmtFeatFilterLin     = 0x00001000ull;
static constexpr uint64_t kVkFmtFeatXferSrc       = 0x00004000ull;
static constexpr uint64_t kVkFmtFeatXferDst       = 0x00008000ull;
static constexpr uint64_t kVkFmtFeatFilterMinmax  = 0x00010000ull;
static constexpr uint64_t kVkFmtFeatYcbcrLinFilt  = 0x00040000ull;
static constexpr uint64_t kVkFmtFeatDisjoint      = 0x00400000ull;
static constexpr uint64_t kVkFmtFeatYcbcrCommon   = 0x00020000ull | 0x00040000ull | 0x00080000ull |
                                                    0x00100000ull | 0x00200000ull | 0x00800000ull;
static constexpr uint64_t kVkFmtFeatAsVtxBuf      = 0x20000000ull;
static constexpr uint64_t kVkFmtFeat2StorNoFmt    = (1ull << 31) | (1ull << 32);
static constexpr uint64_t kVkFmtFeat2DepthCmp     = (1ull << 33);
static constexpr uint64_t kVkFmtFeat2HostXfer     = (1ull << 46);

static void vk_fmt_color_feats(const bs_forge_frame_contract_v1_t *frame, uint32_t core_hw_features,
                               uint32_t vk_fmt, uint8_t cls, uint64_t *lin, uint64_t *opt, uint64_t *buf) {
    uint32_t pf = vk_map_vk_fmt_to_mtl(vk_fmt);
    int is_int  = vk_mtl_fmt_is_integer(pf);
    *lin = kVkFmtFeatSampled | kVkFmtFeatBlitSrc | kVkFmtFeatBlitDst |
           kVkFmtFeatXferSrc | kVkFmtFeatXferDst | kVkFmtFeat2HostXfer;
    *opt = kVkFmtFeatSampled | kVkFmtFeatColorAtt | kVkFmtFeatBlitSrc | kVkFmtFeatBlitDst |
           kVkFmtFeatXferSrc | kVkFmtFeatXferDst | kVkFmtFeat2HostXfer;
    if (!is_int) {
        if (!vk_mtl_fmt_is_32bit_float(pf) || (core_hw_features & BS_CORE_HW_FEAT_32BIT_FLOAT_FILTER) != 0u) {
            *lin |= kVkFmtFeatFilterLin | kVkFmtFeatFilterMinmax;
            *opt |= kVkFmtFeatFilterLin | kVkFmtFeatFilterMinmax;
        }
        *opt |= kVkFmtFeatColorBlend;
        uint8_t ubits[3];
        vk_mtl_unorm_channel_bits(vk_fmt, ubits);
        if (ubits[0] != 0u) {
            *lin |= kVkFmtFeatYcbcrCommon;
            *opt |= kVkFmtFeatYcbcrCommon;
        }
    }
    if (cls == 2u) {
        *opt |= kVkFmtFeatStorage | kVkFmtFeat2StorNoFmt;
        if (pf != 94u) *buf |= kVkFmtFeatUniformTxb;
        if (pf != 80u && pf != 94u) *buf |= kVkFmtFeatStorTxb | kVkFmtFeat2StorNoFmt;
        if (vk_fmt == 98u || vk_fmt == 99u) {
            *opt |= kVkFmtFeatStorAtomic;
            *buf |= kVkFmtFeatStorTxbAtomic;
        }
    }
    if (vk_map_vtx_fmt_to_mtl(vk_fmt) != 0u && !vk_mtl_fmt_is_srgb(frame, pf)) *buf |= kVkFmtFeatVtxBuf;
}

void vk_fmt_features_host(const bs_forge_frame_contract_v1_t *frame, uint32_t core_caps_flags,
                          uint32_t core_hw_features, uint32_t vk_fmt,
                          uint64_t *out_lin, uint64_t *out_opt, uint64_t *out_buf) {
    static constexpr uint8_t kVkRtVtxFmts[10] = {
        77u, 78u, 83u, 90u, 91u, 92u, 97u, 103u, 106u, 109u,
    };
    vk_ycbcr_fmt_info_t yi;
    if (vk_mtl_ycbcr_fmt_info(vk_fmt, &yi)) {
        uint64_t yf = kVkFmtFeatSampled | kVkFmtFeatFilterLin | kVkFmtFeatXferSrc |
                      kVkFmtFeatXferDst | kVkFmtFeatYcbcrCommon;
        if (yi.chroma_div_x > 1u || yi.chroma_div_y > 1u) yf &= ~kVkFmtFeatYcbcrLinFilt;
        if (yi.plane_count >= 2u) yf |= kVkFmtFeatDisjoint;
        if (out_lin) *out_lin = yf;
        if (out_opt) *out_opt = yf;
        if (out_buf) *out_buf = 0ull;
        return;
    }

    uint64_t lin = 0ull, opt = 0ull, buf = 0ull;
    uint8_t cls = vk_fmt_cap_class_host(vk_fmt);
    if (cls == 1u) {
        buf = kVkFmtFeatVtxBuf;
        if ((core_caps_flags & BS_CORE_CAP_RGB_TEXBUF) != 0u &&
            vk_map_vk_rgb_texbuf_fmt_to_mtl(vk_fmt) != 0u) {
            buf |= kVkFmtFeatUniformTxb;
        }
    } else if (cls == 2u || cls == 5u) {
        vk_fmt_color_feats(frame, core_hw_features, vk_fmt, cls, &lin, &opt, &buf);
    } else if (cls == 4u) {
        opt = kVkFmtFeatSampled | kVkFmtFeatDsAtt | kVkFmtFeatBlitSrc | kVkFmtFeatXferSrc |
              kVkFmtFeatXferDst | kVkFmtFeat2HostXfer | kVkFmtFeat2DepthCmp;
        if (vk_fmt != 127u) opt |= kVkFmtFeatFilterLin | kVkFmtFeatFilterMinmax;
    } else if (cls == 3u) {
        if (!(vk_fmt >= 131u && vk_fmt <= 146u && (core_hw_features & BS_CORE_HW_FEAT_BC_COMPRESSION) == 0u)) {
            opt = kVkFmtFeatSampled | kVkFmtFeatFilterLin | kVkFmtFeatFilterMinmax |
                  kVkFmtFeatBlitSrc | kVkFmtFeatXferSrc | kVkFmtFeatXferDst | kVkFmtFeat2HostXfer;
        }
    }
    for (uint32_t i = 0u; i < (uint32_t)(sizeof(kVkRtVtxFmts) / sizeof(kVkRtVtxFmts[0])); i++) {
        if (kVkRtVtxFmts[i] == vk_fmt) { buf |= kVkFmtFeatAsVtxBuf; break; }
    }
    if (out_lin) *out_lin = lin;
    if (out_opt) *out_opt = opt;
    if (out_buf) *out_buf = buf;
}

uint32_t vk_map_topology_to_core(uint32_t vk_topo) {
    static constexpr uint8_t kVkTopoToCore[11] = {
        BS_CORE_PRIM_POINT,          /* 0: POINT_LIST */
        BS_CORE_PRIM_LINE,           /* 1: LINE_LIST */
        BS_CORE_PRIM_LINE_STRIP,     /* 2: LINE_STRIP */
        BS_CORE_PRIM_TRIANGLE,       /* 3: TRIANGLE_LIST */
        BS_CORE_PRIM_TRIANGLE_STRIP, /* 4: TRIANGLE_STRIP */
        VK_PRIM_TRIANGLE_FAN,        /* 5: TRIANGLE_FAN */
        BS_CORE_PRIM_LINE,           /* 6: LINE_LIST_WITH_ADJACENCY (GS) */
        BS_CORE_PRIM_LINE,           /* 7: LINE_STRIP_WITH_ADJACENCY (GS) */
        BS_CORE_PRIM_TRIANGLE,       /* 8: TRIANGLE_LIST_WITH_ADJACENCY (GS) */
        BS_CORE_PRIM_TRIANGLE,       /* 9: TRIANGLE_STRIP_WITH_ADJACENCY (GS) */
        BS_CORE_PRIM_TRIANGLE,       /* 10: PATCH_LIST (Tessellation) */
    };
    return (vk_topo < (uint32_t)(sizeof(kVkTopoToCore) / sizeof(kVkTopoToCore[0])))
        ? (uint32_t)kVkTopoToCore[vk_topo] : 0xFFFFFFFFu;
}

typedef struct vk_topo_prim_desc {
    uint8_t min_v;
    uint8_t sub_v;
    uint8_t div_v;
} vk_topo_prim_desc_t;

uint32_t vk_prim_count_for_topo(uint32_t vk_topo, uint32_t vcnt, uint32_t patch_cp) {
    if (vk_topo == 10u) return patch_cp ? (vcnt / patch_cp) : 0u;
    static constexpr vk_topo_prim_desc_t kTopoPrim[10] = {
        { 1u, 0u, 1u }, /* 0: POINT_LIST */
        { 2u, 0u, 2u }, /* 1: LINE_LIST */
        { 2u, 1u, 1u }, /* 2: LINE_STRIP */
        { 3u, 0u, 3u }, /* 3: TRIANGLE_LIST */
        { 3u, 2u, 1u }, /* 4: TRIANGLE_STRIP */
        { 3u, 2u, 1u }, /* 5: TRIANGLE_FAN */
        { 4u, 0u, 4u }, /* 6: LINE_LIST_WITH_ADJACENCY */
        { 4u, 3u, 1u }, /* 7: LINE_STRIP_WITH_ADJACENCY */
        { 6u, 0u, 6u }, /* 8: TRIANGLE_LIST_WITH_ADJACENCY */
        { 6u, 4u, 2u }, /* 9: TRIANGLE_STRIP_WITH_ADJACENCY */
    };
    if (vk_topo >= 10u || vcnt < (uint32_t)kTopoPrim[vk_topo].min_v) return 0u;
    return (vcnt - (uint32_t)kTopoPrim[vk_topo].sub_v) / (uint32_t)kTopoPrim[vk_topo].div_v;
}

int vk_topo_needs_ib_expand(uint32_t vk_topo) {
    return (vk_topo >= 5u && vk_topo <= 9u) ? 1 : 0;
}

uint32_t vk_topo_expand_out_verts(uint32_t vk_topo) {
    return (vk_topo == 6u || vk_topo == 7u) ? 2u : 3u;
}

uint32_t vk_topo_expand_core_prim(uint32_t vk_topo) {
    return (vk_topo == 6u || vk_topo == 7u) ? BS_CORE_PRIM_LINE : BS_CORE_PRIM_TRIANGLE;
}

uint32_t vk_map_topology_to_pso_flag(uint32_t vk_topo) {
    static constexpr uint8_t kTopoPsoFlag[10] = {
        BS_CORE_PSO_FLAG_TOPO_POINT,    /* 0: POINT_LIST */
        BS_CORE_PSO_FLAG_TOPO_LINE,     /* 1: LINE_LIST */
        BS_CORE_PSO_FLAG_TOPO_LINE,     /* 2: LINE_STRIP */
        BS_CORE_PSO_FLAG_TOPO_TRIANGLE, /* 3: TRIANGLE_LIST */
        BS_CORE_PSO_FLAG_TOPO_TRIANGLE, /* 4: TRIANGLE_STRIP */
        BS_CORE_PSO_FLAG_TOPO_TRIANGLE, /* 5: TRIANGLE_FAN */
        BS_CORE_PSO_FLAG_TOPO_LINE,     /* 6: LINE_LIST_WITH_ADJACENCY */
        BS_CORE_PSO_FLAG_TOPO_LINE,     /* 7: LINE_STRIP_WITH_ADJACENCY */
        BS_CORE_PSO_FLAG_TOPO_TRIANGLE, /* 8: TRIANGLE_LIST_WITH_ADJACENCY */
        BS_CORE_PSO_FLAG_TOPO_TRIANGLE, /* 9: TRIANGLE_STRIP_WITH_ADJACENCY */
    };
    return (vk_topo < 10u) ? (uint32_t)kTopoPsoFlag[vk_topo] : 0u;
}

uint32_t vk_map_cull_to_core(uint32_t vk_cull) {
    if (vk_cull == 1u) return 1u;
    if (vk_cull == 2u) return 2u;
    if (vk_cull == 3u) return 3u; /* VK_CULL_MODE_FRONT_AND_BACK */
    return 0u;
}

uint32_t vk_map_load_op_to_core(uint32_t vk_load) {
    if (vk_load == 1u) return 2u;
    if (vk_load == 0u || vk_load == 1000400000u) return 1u;
    return 0u;
}

uint32_t vk_map_store_op_to_core(uint32_t vk_store) {
    return (vk_store == 1u) ? 0u : 1u;
}

int vk_dt_is_sampled_image(uint32_t dt) {
    return (dt == VK_DT_COMBINED_IMAGE_SAMPLER || dt == VK_DT_SAMPLED_IMAGE) ? 1 : 0;
}

int vk_dt_is_texture(uint32_t dt) {
    return (dt == VK_DT_COMBINED_IMAGE_SAMPLER || dt == VK_DT_SAMPLED_IMAGE ||
            dt == VK_DT_STORAGE_IMAGE          || dt == VK_DT_INPUT_ATTACHMENT ||
            dt == VK_DT_UNIFORM_TEXEL_BUFFER   || dt == VK_DT_STORAGE_TEXEL_BUFFER) ? 1 : 0;
}

int vk_dt_is_buffer(uint32_t dt) {
    return (dt == VK_DT_UNIFORM_BUFFER || dt == VK_DT_UNIFORM_BUFFER_DYNAMIC ||
            dt == VK_DT_STORAGE_BUFFER || dt == VK_DT_STORAGE_BUFFER_DYNAMIC) ? 1 : 0;
}

int vk_dt_is_dynamic_buf(uint32_t dt) {
    return (dt == VK_DT_UNIFORM_BUFFER_DYNAMIC || dt == VK_DT_STORAGE_BUFFER_DYNAMIC) ? 1 : 0;
}

int vk_dt_is_storage_write(uint32_t dt) {
    return (dt == VK_DT_STORAGE_IMAGE        || dt == VK_DT_STORAGE_TEXEL_BUFFER ||
            dt == VK_DT_STORAGE_BUFFER       || dt == VK_DT_STORAGE_BUFFER_DYNAMIC) ? 1 : 0;
}

int vk_dt_needs_size_tbl(uint32_t dt) {
    return (vk_dt_is_buffer(dt) || dt == VK_DT_UNIFORM_TEXEL_BUFFER ||
            dt == VK_DT_STORAGE_TEXEL_BUFFER || dt == VK_DT_MUTABLE_EXT) ? 1 : 0;
}

void vk_mtl_align_bufview_offset(uint32_t byte_off, uint32_t bpp, uint32_t hw_align,
                                 uint32_t *out_aligned_off, uint32_t *out_texel_shift) {
    uint32_t aligned = byte_off, shift = 0u;
    if (hw_align > 1u && bpp > 0u && (byte_off % hw_align) != 0u) {
        uint32_t a = hw_align, b = bpp;
        while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
        uint32_t step = (hw_align / a) * bpp;
        uint32_t base = (step > 0u) ? ((byte_off / step) * step) : 0u;
        uint32_t rem  = byte_off - base;
        if ((rem % bpp) == 0u) {
            aligned = base;
            shift   = rem / bpp;
        } else {
            uint32_t try_off = (byte_off / hw_align) * hw_align;
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t d = byte_off - try_off;
                if ((d % bpp) == 0u) { aligned = try_off; shift = d / bpp; break; }
                if (try_off < hw_align) break;
                try_off -= hw_align;
            }
        }
    }
    if (out_aligned_off) *out_aligned_off = aligned;
    if (out_texel_shift) *out_texel_shift = shift;
}

void vk_clip_signed_scissor(int32_t x, int32_t y, uint32_t w, uint32_t h,
                            uint32_t *ox, uint32_t *oy, uint32_t *ow, uint32_t *oh) {
    uint32_t sx = 0u, sy = 0u, sw = w, sh = h;
    if (x < 0) {
        uint64_t trim = (uint64_t)(-(int64_t)x);
        sw = (trim >= (uint64_t)sw) ? 0u : (uint32_t)((uint64_t)sw - trim);
    } else {
        sx = (uint32_t)x;
    }
    if (y < 0) {
        uint64_t trim = (uint64_t)(-(int64_t)y);
        sh = (trim >= (uint64_t)sh) ? 0u : (uint32_t)((uint64_t)sh - trim);
    } else {
        sy = (uint32_t)y;
    }
    if (ox) *ox = sx;
    if (oy) *oy = sy;
    if (ow) *ow = sw;
    if (oh) *oh = sh;
}

void vk_normalize_viewport_y(float in_y, float in_h, float *out_y, float *out_h, uint32_t *out_is_neg) {
    uint32_t neg = (in_h < 0.0f) ? 1u : 0u;
    if (neg) {
        in_y += in_h;
        in_h  = -in_h;
    }
    if (out_y)      *out_y      = in_y;
    if (out_h)      *out_h      = in_h;
    if (out_is_neg) *out_is_neg = neg;
}

int vk_viewport_covers_extent(float vx, float vy, float vw, float vh, uint32_t ext_w, uint32_t ext_h) {
    vk_normalize_viewport_y(vy, vh, &vy, &vh, NULL);
    return (vx <= 0.5f && vy <= 0.5f &&
            vw >= (float)ext_w - 0.5f && vh >= (float)ext_h - 0.5f) ? 1 : 0;
}

void vk_mtl_sanitize_tex_desc(const bs_forge_frame_contract_v1_t *frame,
                              const bs_temper_profile_t *tp,
                              bs_core_texture_desc_t *at) {
    if (!at) return;
    uint32_t max_2d     = (tp && tp->max_tex_dim_2d)       ? tp->max_tex_dim_2d       : 16384u;
    uint32_t max_3d     = (tp && tp->max_tex_dim_3d)       ? tp->max_tex_dim_3d       : 2048u;
    uint32_t max_layers = (tp && tp->max_tex_array_layers) ? tp->max_tex_array_layers : 2048u;
    if (at->width == 0u) at->width = 1u;
    if (at->height == 0u) at->height = 1u;
    if (at->width > max_2d) at->width = max_2d;
    if (at->height > max_2d) at->height = max_2d;
    uint32_t pf = at->pixel_format ? at->pixel_format : BS_CORE_FMT_RGBA8_UNORM;
    at->pixel_format = pf;

    uint32_t sc = at->sample_count ? at->sample_count : 1u;
    if (!vk_mtl_fmt_supports_msaa(frame, pf)) sc = 1u;
    else if (sc > 4u || sc == 3u)      sc = 4u;
    at->sample_count = sc;

    uint32_t u_low    = at->usage_flags & (0xFFu | BS_CORE_TEX_USAGE_LOSSY);
    uint32_t tex_type = (at->usage_flags >> 8) & 0xFu;
    uint32_t layers   = (at->usage_flags >> 16) & 0xFFFFu;

    if (sc <= 1u && tex_type == 3u) {
        if (at->width > max_3d)  at->width  = max_3d;
        if (at->height > max_3d) at->height = max_3d;
        if (layers == 0u)        layers     = 1u;
        if (layers > max_3d)     layers     = max_3d;
    }
    uint32_t max_dim = (at->width > at->height) ? at->width : at->height;
    if (tex_type == 3u && layers > max_dim) max_dim = layers;
    uint32_t max_mips = 1u;
    while ((1u << max_mips) <= max_dim && max_mips < 17u) max_mips++;
    uint32_t mips = at->mip_levels ? at->mip_levels : 1u;
    if (mips > max_mips) mips = max_mips;
    if (sc > 1u) mips = 1u;
    at->mip_levels = mips;

    if (sc > 1u) {
        u_low &= ~(4u | 8u);
        if (tex_type == 1u && layers > 1u) {
            if (layers > max_layers) layers = max_layers;
        } else {
            tex_type = 0u;
            layers   = 0u;
        }
    } else if (tex_type == 3u) {
        if (layers == 0u) layers = 1u;
        if (layers > max_3d) layers = max_3d;
        u_low &= ~32u;
    } else if (tex_type == 2u) {
        if (at->width != at->height) {
            if (layers > 1u) {
                tex_type = 1u;
                if (layers > max_layers) layers = max_layers;
            } else {
                tex_type = 0u;
                layers   = 0u;
            }
        } else if (layers > 6u) {
            uint32_t cubes = layers / 6u;
            uint32_t max_cubes = max_layers / 6u;
            if (max_cubes == 0u) max_cubes = 1u;
            if (cubes == 0u) cubes = 1u;
            if (cubes > max_cubes) cubes = max_cubes;
            layers = (cubes > 1u) ? (cubes * 6u) : 0u;
        } else {
            layers = 0u;
        }
    } else if (tex_type == 1u || layers > 1u) {
        tex_type = 1u;
        if (layers == 0u) layers = 1u;
        if (layers > max_layers) layers = max_layers;
    } else {
        tex_type = 0u;
        layers   = 0u;
    }

    if (vk_mtl_fmt_is_depth_stencil(pf)) {
        u_low &= ~(4u | 8u);
        if (pf != 260u) u_low &= ~16u;
    }
    if (!vk_mtl_fmt_supports_shader_write(frame, pf))  u_low &= ~4u;
    if (!vk_mtl_fmt_supports_render_target(frame, pf)) u_low &= ~(2u | 32u);
    if (!vk_mtl_fmt_supports_pfv(pf))           u_low &= ~16u;
    if (vk_mtl_fmt_needs_no_gpu_opt(pf))        u_low |= BS_CORE_TEX_USAGE_NO_GPU_OPT;
    if (u_low & BS_CORE_TEX_USAGE_SWIZZLE_BGRA) u_low &= ~(2u | 4u | 32u);
    if (u_low & BS_CORE_TEX_USAGE_NO_GPU_OPT)   u_low &= ~32u;
    if (u_low & 32u) {
        if ((u_low & 2u) == 0u || mips > 1u || (u_low & (1u | 4u | 8u | 16u)) != 0u) {
            u_low &= ~32u;
        }
    }
    if ((u_low & (4u | 8u | 16u | 32u | BS_CORE_TEX_USAGE_SWIZZLE_BGRA | BS_CORE_TEX_USAGE_NO_GPU_OPT)) != 0u ||
        vk_mtl_fmt_is_depth_stencil(pf)) {
        u_low &= ~BS_CORE_TEX_USAGE_LOSSY;
    }
    if ((u_low & (1u | 2u | 4u | 16u)) == 0u) u_low |= 1u;
    at->usage_flags = u_low | (tex_type << 8) | (layers << 16);
}

void vk_mtl_decode_sampler_desc(const vk_create_sampler_pkt_t *p, uint32_t *out_linear, uint32_t *out_clamp) {
    uint32_t linear = 1u, clamp = 0u;
    if (p && p->has_ci) {
        uint32_t unnorm = p->unnormalized ? 1u : 0u;
        uint32_t min_lin = (p->min_filter == 1u) ? 1u : 0u;
        uint32_t mag_lin = (p->mag_filter == 1u) ? 1u : 0u;
        uint32_t mip = (unnorm || (p->max_lod <= 0.0f && p->min_lod <= 0.0f)) ? 3u
                     : (p->mipmap_mode == 1u ? 2u : 1u);
        uint32_t aniso = 1u;
        if (!unnorm && p->aniso_enable && p->max_anisotropy > 1.0f) {
            aniso = (uint32_t)(p->max_anisotropy + 0.5f);
            if (aniso > 15u) aniso = 15u;
        }
        linear = min_lin | (mip << 1) | (aniso << 4) | (1u << 12) | (mag_lin << 13) | BS_CORE_SMP_EXACT_LOD_BIT |
                 ((p->reduction_mode & BS_CORE_SMP_REDUCTION_MASK) << BS_CORE_SMP_REDUCTION_SHIFT) |
                 (unnorm ? BS_CORE_SMP_UNNORMALIZED_BIT : 0u);

        uint32_t addr_in[3] = { p->addr_u, p->addr_v, p->addr_w };
        uint32_t addr_mtl[3];
        for (int k = 0; k < 3; k++) {
            switch (addr_in[k]) {
                case 0u: addr_mtl[k] = 2u; break;
                case 1u: addr_mtl[k] = 3u; break;
                case 2u: addr_mtl[k] = 0u; break;
                case 3u: addr_mtl[k] = 5u; break;
                case 4u: addr_mtl[k] = 1u; break;
                default: addr_mtl[k] = 2u; break;
            }
            if (unnorm && addr_mtl[k] != 0u && addr_mtl[k] != 4u && addr_mtl[k] != 5u) {
                addr_mtl[k] = 0u;
            }
        }
        uint32_t bc = (p->border_color == 4u || p->border_color == 5u) ? 2u
                    : (p->border_color == 2u || p->border_color == 3u) ? 1u : 0u;
        clamp = 0xE0000000u | addr_mtl[0] | (addr_mtl[1] << 4) | (addr_mtl[2] << 8) | (bc << 12);
        if (!unnorm && p->compare_enable) {
            clamp |= 0x10000000u | ((p->compare_op & 7u) << 16);
        }
    }
    *out_linear = linear;
    *out_clamp  = clamp;
}

static const char *const kVkFeOpNames[VK_FE_OP_COUNT] = {
    "vkUnknown",
    "vkQueueBindSparse",
    "vkCmdBuildAccelerationStructuresIndirectKHR",
    "vkBuildAccelerationStructuresKHR",
    "vkCopyAccelerationStructureKHR",
    "vkCopyAccelerationStructureToMemoryKHR",
    "vkCopyMemoryToAccelerationStructureKHR",
    "vkCmdCopyAccelerationStructureToMemoryKHR",
    "vkCmdCopyMemoryToAccelerationStructureKHR",
    "vkDestroyCuModuleNVX",
    "vkDestroyCuFunctionNVX",
    "vkCmdCuLaunchKernelNVX",
    "vkCmdSetLogicOpEXT",
    "vkCmdSetPatchControlPointsEXT",
    "vkCmdSetDepthBounds",
    "vkCmdSetDepthBoundsTestEnable",
    "vkCmdSetLineWidth",
    "vkCmdSetLineStipple",
    "vkCreateBuffer",
    "vkAllocateMemory",
    "vkCreateImage",
    "vkCreateSampler",
    "vkCreateAccelerationStructureKHR",
    "vkWaitForFences",
    "vkWaitSemaphores",
    "vkCreateDevice",
    "vkCreateInstance",
    "vkSubmitDebugUtilsMessageEXT",
    "vkDebugReportMessageEXT",
    "vkCreateShaderModule",
    "vkCreateGraphicsPipelines",
    "vkCreateComputePipelines",
    "bs_vk_staging_alloc"
};

const char *vk_fe_op_name(uint32_t op_id) {
    return (op_id < VK_FE_OP_COUNT) ? kVkFeOpNames[op_id] : "vkUnknown";
}

static inline bs_tex_id mtl_resolve_tex(vk_mtl_resolve_tex_fn fn, const void *ctx, uint32_t s, uint32_t g) {
    return fn ? fn(ctx, s, g) : (bs_tex_id){ 0ull };
}

int vk_mtl_emit_pass(const bs_forge_frame_contract_v1_t *frame, bs_anvil_t *anvil,
                     vk_mtl_resolve_tex_fn resolve_tex, const void *tex_ctx,
                     struct bs_core_cmd_enc *enc, const bs_core_pass_desc_t *p,
                     const bs_core_pass_ext_t *ext, bs_buf_id vis_buf_id,
                     bs_rate_map_id rate_map_id) {
    if (!frame || !frame->emit_begin_pass || !anvil || !enc || !p) return BS_ANVIL_ERR_INVALID;
    bs_anvil_pass_ids_t ids;
    (void)bs_mem_zero(NULL, &ids, sizeof(ids));
    ids.color_is_drawable = (p->color_tex_slot == 0u) ? 1u : 0u;
    ids.color_requested   = (p->color_tex_slot > 0u &&
                             p->color_tex_slot != BS_CORE_NO_COLOR_SLOT) ? 1u : 0u;
    if (ids.color_requested) {
        ids.color_id = mtl_resolve_tex(resolve_tex, tex_ctx, p->color_tex_slot, p->color_tex_gen);
    }
    ids.depth_requested = (p->depth_tex_slot > 0u) ? 1u : 0u;
    if (ids.depth_requested) {
        ids.depth_id = mtl_resolve_tex(resolve_tex, tex_ctx, p->depth_tex_slot, p->depth_tex_gen);
    }
    ids.resolve_requested = (p->resolve_tex_slot > 0u) ? 1u : 0u;
    if (ids.resolve_requested) {
        ids.resolve_id = mtl_resolve_tex(resolve_tex, tex_ctx, p->resolve_tex_slot, p->resolve_tex_gen);
    }
    uint32_t ec = p->extra_color_count;
    if (ec > BS_ABI_MAX_COLOR_ATTS - 1u) ec = BS_ABI_MAX_COLOR_ATTS - 1u;
    for (uint32_t i = 0u; i < ec; i++) {
        uint32_t es = p->extra_colors[i].tex_slot;
        ids.extra_requested[i] = (es > 0u) ? 1u : 0u;
        if (es > 0u) {
            ids.extra_ids[i] = mtl_resolve_tex(resolve_tex, tex_ctx, es, p->extra_colors[i].tex_gen);
        }
        uint32_t ers = p->extra_colors[i].resolve_tex_slot;
        ids.extra_resolve_requested[i] = (ers > 0u) ? 1u : 0u;
        if (ers > 0u) {
            ids.extra_resolve_ids[i] = mtl_resolve_tex(resolve_tex, tex_ctx, ers,
                                                       p->extra_colors[i].resolve_tex_gen);
        }
    }
    if (ext) {
        if (ext->visibility_buf_slot > 0u) ids.vis_buf_id = vis_buf_id;
        if (ext->rate_map_slot > 0u)       ids.rate_map_id = rate_map_id;
        if (ext->depth_resolve_tex_slot > 0u) {
            ids.depth_resolve_id = mtl_resolve_tex(resolve_tex, tex_ctx, ext->depth_resolve_tex_slot,
                                                   ext->depth_resolve_tex_gen);
        }
    }
    return frame->emit_begin_pass(anvil, enc, p, ext, &ids);
}

int vk_mtl_emit_blit(const bs_forge_frame_contract_v1_t *frame, bs_anvil_t *anvil,
                     vk_mtl_resolve_tex_fn resolve_tex, const void *tex_ctx,
                     struct bs_core_cmd_enc *enc, const bs_core_blit_copy_t *p,
                     bs_buf_id src_buf, bs_buf_id dst_buf) {
    if (!frame || !frame->emit_blit_copy || !anvil || !enc || !p) return BS_ANVIL_ERR_INVALID;
    bs_anvil_blit_ids_t ids;
    (void)bs_mem_zero(NULL, &ids, sizeof(ids));
    ids.src_is_uma = (p->src_slot == 0xFFFFFFFFu) ? 1u : 0u;
    ids.dst_is_uma = (p->dst_slot == 0xFFFFFFFFu) ? 1u : 0u;
    if (p->copy_kind == 0u) {
        if (!ids.src_is_uma) ids.src_buf = src_buf;
        if (!ids.dst_is_uma) ids.dst_buf = dst_buf;
    } else if (p->copy_kind == 1u) {
        ids.src_tex = mtl_resolve_tex(resolve_tex, tex_ctx, p->src_slot, p->src_gen);
        if (!ids.dst_is_uma) ids.dst_buf = dst_buf;
    } else if (p->copy_kind == 2u) {
        if (!ids.src_is_uma) ids.src_buf = src_buf;
        ids.dst_tex = mtl_resolve_tex(resolve_tex, tex_ctx, p->dst_slot, p->dst_gen);
    } else if (p->copy_kind == 3u) {
        ids.src_tex = mtl_resolve_tex(resolve_tex, tex_ctx, p->src_slot, p->src_gen);
        ids.dst_tex = mtl_resolve_tex(resolve_tex, tex_ctx, p->dst_slot, p->dst_gen);
    } else if (p->copy_kind == 4u && p->src_slot > 0u) {
        ids.src_tex = mtl_resolve_tex(resolve_tex, tex_ctx, p->src_slot, p->src_gen);
    }
    return frame->emit_blit_copy(anvil, enc, &ids, p);
}

uint16_t vk_pack_fs_cm(uint16_t color_out_mask, uint8_t fs_tbdr_flags) {
    uint16_t base = color_out_mask ? color_out_mask : (uint16_t)VK_FSCM_VALID_BIT;
    return (uint16_t)((base & (uint16_t)(VK_FSCM_COLOR_MASK | VK_FSCM_VALID_BIT)) |
                      VK_FSCM_TBDR_VALID |
                      (((uint16_t)(fs_tbdr_flags & VK_FSCM_TBDR_MASK)) << VK_FSCM_TBDR_SHIFT));
}

uint32_t vk_unpack_fs_tbdr_pso_flags(uint16_t fs_cm) {
    if (!(fs_cm & VK_FSCM_TBDR_VALID)) return 0u;
    uint32_t tf = ((uint32_t)fs_cm >> VK_FSCM_TBDR_SHIFT) & VK_FSCM_TBDR_MASK;
    uint32_t pf = 0u;
    if (tf & (BS_SMELTER_FS_FLAG_DISCARD | BS_SMELTER_FS_FLAG_SAMPLE_MASK)) pf |= BS_CORE_PSO_FLAG_FS_DISCARD;
    if (tf & BS_SMELTER_FS_FLAG_DEPTH_OUT)                                  pf |= BS_CORE_PSO_FLAG_FS_DEPTH_OUT;
    return pf;
}

uint32_t vk_fs_compile_flags(uint32_t pso_flags, uint32_t sample_mask_kill) {
    if ((pso_flags & BS_CORE_PSO_FLAG_ALPHA_TO_COVERAGE) != 0u || sample_mask_kill != 0u) return 0u;
    return BS_SMELTER_COMPILE_FLAG_AUTO_EARLY_Z;
}

uint32_t vk_ib_widen_kind(uint8_t ib_is_u8, uint8_t ib_is_u32,
                          uint8_t is_tess, uint8_t vk_topo, uint8_t prim_restart) {
    if (!is_tess && vk_topo_needs_ib_expand(vk_topo)) return 0u;
    if (ib_is_u8) return 1u;
    /* Apple Metal hardwires 0xFFFF as primitive restart on u16 strip topologies; widen to u32 when disabled. */
    if (!ib_is_u32 && !is_tess && !prim_restart && (vk_topo == 2u || vk_topo == 4u)) return 2u;
    return 0u;
}

uint32_t vk_calc_point_depth_bias_bits(uint32_t depth_fmt, float bias, float clamp, float depth_range) {
    if (depth_fmt == 0u || bias == 0.0f) return 0u;
    float r = 0x1p-23f; /* D32_SFLOAT / D32_SFLOAT_S8_UINT */
    if (depth_fmt == 124u || depth_fmt == 250u) r = 0x1p-16f; /* D16_UNORM */
    else if (depth_fmt == 129u)                 r = 0x1p-24f; /* D24_UNORM_S8_UINT */
    float o = r * bias;
    if (clamp > 0.0f && o > clamp)      o = clamp;
    else if (clamp < 0.0f && o < clamp) o = clamp;
    if (depth_range != 0.0f && depth_range != 1.0f) o /= depth_range;
    union { float f; uint32_t u; } pun = { .f = o };
    return pun.u;
}

uint32_t vk_pack_wide_line_half_ndc(float line_width, float vp_w, float vp_h) {
    float w = (line_width >= 1.0f) ? ((line_width <= 64.0f) ? line_width : 64.0f) : 1.0f;
    w = (float)((uint32_t)(w * 8.0f + 0.5f)) * 0.125f;
    float vw = (vp_w < 0.0f) ? -vp_w : vp_w;
    float vh = (vp_h < 0.0f) ? -vp_h : vp_h;
    if (!(vw >= 1.0f)) vw = 1.0f;
    if (!(vh >= 1.0f)) vh = 1.0f;
    union { _Float16 h; uint16_t u; } hx = { .h = (_Float16)(w / vw) };
    union { _Float16 h; uint16_t u; } hy = { .h = (_Float16)(w / vh) };
    return (uint32_t)hx.u | ((uint32_t)hy.u << 16);
}
