/*
 * Blacksmith/patrons/vk.patron/tests/test_vk_hsr_deferred_gpu.c
 * Standalone SDK real Metal 4 GPU regression suite for Kind 5
 * (Active HSR Draw Bucketing & On-Chip Deferred Subpass Fusion).
 *
 * 100% public SDK APIs (vk_test_harness.h + bs_forge_frame_contract.h),
 * zero private headers, zero mutable globals, MTL_DEBUG_LAYER=1 + BS_CORE_STRICT=1 clean.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_frame_contract.h"

#include <stdio.h>
#include <stdlib.h>

#define K5_UMA_BYTES  (4u * 1024u * 1024u)
#define K5_FMT_RGBA8  37u  /* VK_FORMAT_R8G8B8A8_UNORM */
#define K5_FMT_D32F   126u /* VK_FORMAT_D32_SFLOAT */
#define K5_DT_INPUT   10u  /* VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT */
#define K5_RT_USAGE   (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                       VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)
#define K5_DS_USAGE   (VK_WIRE_IMG_USAGE_DEPTH_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                       VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)

/* spirv-val (--target-env vulkan1.3) verified shaders for K5a-K5d */
static const uint32_t kK5VsZSpv[325] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000002eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0008000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000018u, 0x0000001cu, 0x00000023u,
    0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u,
    0x0000000cu, 0x00000070u, 0x00060005u, 0x00000016u, 0x505f6c67u, 0x65567265u, 0x78657472u, 0x00000000u,
    0x00060006u, 0x00000016u, 0x00000000u, 0x505f6c67u, 0x7469736fu, 0x006e6f69u, 0x00070006u, 0x00000016u,
    0x00000001u, 0x505f6c67u, 0x746e696fu, 0x657a6953u, 0x00000000u, 0x00070006u, 0x00000016u, 0x00000002u,
    0x435f6c67u, 0x4470696cu, 0x61747369u, 0x0065636eu, 0x00070006u, 0x00000016u, 0x00000003u, 0x435f6c67u,
    0x446c6c75u, 0x61747369u, 0x0065636eu, 0x00030005u, 0x00000018u, 0x00000000u, 0x00060005u, 0x0000001cu,
    0x565f6c67u, 0x65747265u, 0x646e4978u, 0x00007865u, 0x00030005u, 0x00000021u, 0x00004350u, 0x00050006u,
    0x00000021u, 0x00000000u, 0x6f6c6f63u, 0x00000072u, 0x00040006u, 0x00000021u, 0x00000001u, 0x0000007au,
    0x00030005u, 0x00000023u, 0x00006370u, 0x00030047u, 0x00000016u, 0x00000002u, 0x00050048u, 0x00000016u,
    0x00000000u, 0x0000000bu, 0x00000000u, 0x00050048u, 0x00000016u, 0x00000001u, 0x0000000bu, 0x00000001u,
    0x00050048u, 0x00000016u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000016u, 0x00000003u,
    0x0000000bu, 0x00000004u, 0x00040047u, 0x0000001cu, 0x0000000bu, 0x0000002au, 0x00030047u, 0x00000021u,
    0x00000002u, 0x00050048u, 0x00000021u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000021u,
    0x00000001u, 0x00000023u, 0x00000010u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000002u, 0x00040015u,
    0x00000008u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004001cu,
    0x0000000au, 0x00000007u, 0x00000009u, 0x00040020u, 0x0000000bu, 0x00000007u, 0x0000000au, 0x0004002bu,
    0x00000006u, 0x0000000du, 0xbf800000u, 0x0005002cu, 0x00000007u, 0x0000000eu, 0x0000000du, 0x0000000du,
    0x0004002bu, 0x00000006u, 0x0000000fu, 0x40400000u, 0x0005002cu, 0x00000007u, 0x00000010u, 0x0000000fu,
    0x0000000du, 0x0005002cu, 0x00000007u, 0x00000011u, 0x0000000du, 0x0000000fu, 0x0006002cu, 0x0000000au,
    0x00000012u, 0x0000000eu, 0x00000010u, 0x00000011u, 0x00040017u, 0x00000013u, 0x00000006u, 0x00000004u,
    0x0004002bu, 0x00000008u, 0x00000014u, 0x00000001u, 0x0004001cu, 0x00000015u, 0x00000006u, 0x00000014u,
    0x0006001eu, 0x00000016u, 0x00000013u, 0x00000006u, 0x00000015u, 0x00000015u, 0x00040020u, 0x00000017u,
    0x00000003u, 0x00000016u, 0x0004003bu, 0x00000017u, 0x00000018u, 0x00000003u, 0x00040015u, 0x00000019u,
    0x00000020u, 0x00000001u, 0x0004002bu, 0x00000019u, 0x0000001au, 0x00000000u, 0x00040020u, 0x0000001bu,
    0x00000001u, 0x00000019u, 0x0004003bu, 0x0000001bu, 0x0000001cu, 0x00000001u, 0x00040020u, 0x0000001eu,
    0x00000007u, 0x00000007u, 0x0004001eu, 0x00000021u, 0x00000013u, 0x00000006u, 0x00040020u, 0x00000022u,
    0x00000009u, 0x00000021u, 0x0004003bu, 0x00000022u, 0x00000023u, 0x00000009u, 0x0004002bu, 0x00000019u,
    0x00000024u, 0x00000001u, 0x00040020u, 0x00000025u, 0x00000009u, 0x00000006u, 0x0004002bu, 0x00000006u,
    0x00000028u, 0x3f800000u, 0x00040020u, 0x0000002cu, 0x00000003u, 0x00000013u, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x0000000bu, 0x0000000cu,
    0x00000007u, 0x0003003eu, 0x0000000cu, 0x00000012u, 0x0004003du, 0x00000019u, 0x0000001du, 0x0000001cu,
    0x00050041u, 0x0000001eu, 0x0000001fu, 0x0000000cu, 0x0000001du, 0x0004003du, 0x00000007u, 0x00000020u,
    0x0000001fu, 0x00050041u, 0x00000025u, 0x00000026u, 0x00000023u, 0x00000024u, 0x0004003du, 0x00000006u,
    0x00000027u, 0x00000026u, 0x00050051u, 0x00000006u, 0x00000029u, 0x00000020u, 0x00000000u, 0x00050051u,
    0x00000006u, 0x0000002au, 0x00000020u, 0x00000001u, 0x00070050u, 0x00000013u, 0x0000002bu, 0x00000029u,
    0x0000002au, 0x00000027u, 0x00000028u, 0x00050041u, 0x0000002cu, 0x0000002du, 0x00000018u, 0x0000001au,
    0x0003003eu, 0x0000002du, 0x0000002bu, 0x000100fdu, 0x00010038u,
};

static const uint32_t kK5FsOpaqueSpv[133] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000012u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000cu, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00030005u, 0x00000009u, 0x0000306fu, 0x00030005u, 0x0000000au, 0x00004350u, 0x00050006u,
    0x0000000au, 0x00000000u, 0x6f6c6f63u, 0x00000072u, 0x00040006u, 0x0000000au, 0x00000001u, 0x0000007au,
    0x00030005u, 0x0000000cu, 0x00006370u, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00030047u,
    0x0000000au, 0x00000002u, 0x00050048u, 0x0000000au, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u,
    0x0000000au, 0x00000001u, 0x00000023u, 0x00000010u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
    0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u,
    0x00040020u, 0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
    0x0004001eu, 0x0000000au, 0x00000007u, 0x00000006u, 0x00040020u, 0x0000000bu, 0x00000009u, 0x0000000au,
    0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000009u, 0x00040015u, 0x0000000du, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x0000000du, 0x0000000eu, 0x00000000u, 0x00040020u, 0x0000000fu, 0x00000009u, 0x00000007u,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u,
    0x0000000fu, 0x00000010u, 0x0000000cu, 0x0000000eu, 0x0004003du, 0x00000007u, 0x00000011u, 0x00000010u,
    0x0003003eu, 0x00000009u, 0x00000011u, 0x000100fdu, 0x00010038u,
};

static const uint32_t kK5FsDiscardSpv[200] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000001eu, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x00001503u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u,
    0x00000015u, 0x00000018u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
    0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00060005u, 0x00000009u, 0x465f6c67u, 0x43676172u,
    0x64726f6fu, 0x00000000u, 0x00030005u, 0x00000015u, 0x0000306fu, 0x00030005u, 0x00000016u, 0x00004350u,
    0x00050006u, 0x00000016u, 0x00000000u, 0x6f6c6f63u, 0x00000072u, 0x00040006u, 0x00000016u, 0x00000001u,
    0x0000007au, 0x00030005u, 0x00000018u, 0x00006370u, 0x00040047u, 0x00000009u, 0x0000000bu, 0x0000000fu,
    0x00040047u, 0x00000015u, 0x0000001eu, 0x00000000u, 0x00030047u, 0x00000016u, 0x00000002u, 0x00050048u,
    0x00000016u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00050048u, 0x00000016u, 0x00000001u, 0x00000023u,
    0x00000010u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
    0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000001u,
    0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000001u, 0x00040015u, 0x0000000au, 0x00000020u,
    0x00000000u, 0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x00040020u, 0x0000000cu, 0x00000001u,
    0x00000006u, 0x0004002bu, 0x00000006u, 0x0000000fu, 0x41800000u, 0x00020014u, 0x00000010u, 0x00040020u,
    0x00000014u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000014u, 0x00000015u, 0x00000003u, 0x0004001eu,
    0x00000016u, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000017u, 0x00000009u, 0x00000016u, 0x0004003bu,
    0x00000017u, 0x00000018u, 0x00000009u, 0x00040015u, 0x00000019u, 0x00000020u, 0x00000001u, 0x0004002bu,
    0x00000019u, 0x0000001au, 0x00000000u, 0x00040020u, 0x0000001bu, 0x00000009u, 0x00000007u, 0x00050036u,
    0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000cu,
    0x0000000du, 0x00000009u, 0x0000000bu, 0x0004003du, 0x00000006u, 0x0000000eu, 0x0000000du, 0x000500beu,
    0x00000010u, 0x00000011u, 0x0000000eu, 0x0000000fu, 0x000300f7u, 0x00000013u, 0x00000000u, 0x000400fau,
    0x00000011u, 0x00000012u, 0x00000013u, 0x000200f8u, 0x00000012u, 0x00011504u, 0x000200f9u, 0x00000013u,
    0x000200f8u, 0x00000013u, 0x00050041u, 0x0000001bu, 0x0000001cu, 0x00000018u, 0x0000001au, 0x0004003du,
    0x00000007u, 0x0000001du, 0x0000001cu, 0x0003003eu, 0x00000015u, 0x0000001du, 0x000100fdu, 0x00010038u,
};

static const uint32_t kK5FsGbufSpv[115] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000010u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00050005u, 0x00000009u, 0x6c615f67u, 0x6f646562u, 0x00000000u, 0x00040005u, 0x0000000du,
    0x69745f67u, 0x0000746eu, 0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du,
    0x0000001eu, 0x00000001u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u,
    0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x0004002bu, 0x00000006u,
    0x0000000au, 0x3f800000u, 0x0004002bu, 0x00000006u, 0x0000000bu, 0x00000000u, 0x0007002cu, 0x00000007u,
    0x0000000cu, 0x0000000au, 0x0000000bu, 0x0000000bu, 0x0000000au, 0x0004003bu, 0x00000008u, 0x0000000du,
    0x00000003u, 0x0004002bu, 0x00000006u, 0x0000000eu, 0x3f000000u, 0x0007002cu, 0x00000007u, 0x0000000fu,
    0x0000000bu, 0x0000000eu, 0x0000000au, 0x0000000au, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
    0x00000003u, 0x000200f8u, 0x00000005u, 0x0003003eu, 0x00000009u, 0x0000000cu, 0x0003003eu, 0x0000000du,
    0x0000000fu, 0x000100fdu, 0x00010038u,
};

static const uint32_t kK5FsLightSpv[262] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x00000027u, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x00000028u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000cu,
    0x00000014u, 0x00000018u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
    0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00000061u, 0x00050005u,
    0x0000000cu, 0x615f6e69u, 0x6465626cu, 0x0000006fu, 0x00030005u, 0x00000013u, 0x00000074u, 0x00040005u,
    0x00000014u, 0x745f6e69u, 0x00746e69u, 0x00040005u, 0x00000018u, 0x5f74756fu, 0x0074696cu, 0x00040047u,
    0x0000000cu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000cu, 0x00000022u, 0x00000000u, 0x00040047u,
    0x0000000cu, 0x0000002bu, 0x00000000u, 0x00040047u, 0x00000014u, 0x00000021u, 0x00000001u, 0x00040047u,
    0x00000014u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000014u, 0x0000002bu, 0x00000001u, 0x00040047u,
    0x00000018u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
    0x00000008u, 0x00000007u, 0x00000007u, 0x00090019u, 0x0000000au, 0x00000006u, 0x00000006u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000002u, 0x00000000u, 0x00040020u, 0x0000000bu, 0x00000000u, 0x0000000au,
    0x0004003bu, 0x0000000bu, 0x0000000cu, 0x00000000u, 0x00040015u, 0x0000000eu, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x0000000eu, 0x0000000fu, 0x00000000u, 0x00040017u, 0x00000010u, 0x0000000eu, 0x00000002u,
    0x0005002cu, 0x00000010u, 0x00000011u, 0x0000000fu, 0x0000000fu, 0x0004003bu, 0x0000000bu, 0x00000014u,
    0x00000000u, 0x00040020u, 0x00000017u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000017u, 0x00000018u,
    0x00000003u, 0x00040017u, 0x00000019u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000001cu,
    0x3f000000u, 0x0004002bu, 0x00000006u, 0x00000022u, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u,
    0x0004003bu, 0x00000008u, 0x00000013u, 0x00000007u, 0x0004003du, 0x0000000au, 0x0000000du, 0x0000000cu,
    0x00050062u, 0x00000007u, 0x00000012u, 0x0000000du, 0x00000011u, 0x0003003eu, 0x00000009u, 0x00000012u,
    0x0004003du, 0x0000000au, 0x00000015u, 0x00000014u, 0x00050062u, 0x00000007u, 0x00000016u, 0x00000015u,
    0x00000011u, 0x0003003eu, 0x00000013u, 0x00000016u, 0x0004003du, 0x00000007u, 0x0000001au, 0x00000009u,
    0x0008004fu, 0x00000019u, 0x0000001bu, 0x0000001au, 0x0000001au, 0x00000000u, 0x00000001u, 0x00000002u,
    0x0005008eu, 0x00000019u, 0x0000001du, 0x0000001bu, 0x0000001cu, 0x0004003du, 0x00000007u, 0x0000001eu,
    0x00000013u, 0x0008004fu, 0x00000019u, 0x0000001fu, 0x0000001eu, 0x0000001eu, 0x00000000u, 0x00000001u,
    0x00000002u, 0x0005008eu, 0x00000019u, 0x00000020u, 0x0000001fu, 0x0000001cu, 0x00050081u, 0x00000019u,
    0x00000021u, 0x0000001du, 0x00000020u, 0x00050051u, 0x00000006u, 0x00000023u, 0x00000021u, 0x00000000u,
    0x00050051u, 0x00000006u, 0x00000024u, 0x00000021u, 0x00000001u, 0x00050051u, 0x00000006u, 0x00000025u,
    0x00000021u, 0x00000002u, 0x00070050u, 0x00000007u, 0x00000026u, 0x00000023u, 0x00000024u, 0x00000025u,
    0x00000022u, 0x0003003eu, 0x00000018u, 0x00000026u, 0x000100fdu, 0x00010038u,
};

static const uint32_t kK5FsDepthInSpv[177] = {
    0x07230203u, 0x00010600u, 0x0008000bu, 0x0000001bu, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x00000028u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu,
    0x00000017u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u, 0x00000064u, 0x00050005u, 0x0000000bu,
    0x645f6e69u, 0x68747065u, 0x00000000u, 0x00040005u, 0x00000017u, 0x5f74756fu, 0x006c6f63u, 0x00040047u,
    0x0000000bu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000bu, 0x00000022u, 0x00000000u, 0x00040047u,
    0x0000000bu, 0x0000002bu, 0x00000000u, 0x00040047u, 0x00000017u, 0x0000001eu, 0x00000000u, 0x00020013u,
    0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040020u,
    0x00000007u, 0x00000007u, 0x00000006u, 0x00090019u, 0x00000009u, 0x00000006u, 0x00000006u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000002u, 0x00000000u, 0x00040020u, 0x0000000au, 0x00000000u, 0x00000009u,
    0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x00040015u, 0x0000000du, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x0000000du, 0x0000000eu, 0x00000000u, 0x00040017u, 0x0000000fu, 0x0000000du, 0x00000002u,
    0x0005002cu, 0x0000000fu, 0x00000010u, 0x0000000eu, 0x0000000eu, 0x00040017u, 0x00000011u, 0x00000006u,
    0x00000004u, 0x00040015u, 0x00000013u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000013u, 0x00000014u,
    0x00000000u, 0x00040020u, 0x00000016u, 0x00000003u, 0x00000011u, 0x0004003bu, 0x00000016u, 0x00000017u,
    0x00000003u, 0x0004002bu, 0x00000006u, 0x00000019u, 0x3f800000u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000007u, 0x00000008u, 0x00000007u,
    0x0004003du, 0x00000009u, 0x0000000cu, 0x0000000bu, 0x00050062u, 0x00000011u, 0x00000012u, 0x0000000cu,
    0x00000010u, 0x00050051u, 0x00000006u, 0x00000015u, 0x00000012u, 0x00000000u, 0x0003003eu, 0x00000008u,
    0x00000015u, 0x0004003du, 0x00000006u, 0x00000018u, 0x00000008u, 0x00070050u, 0x00000011u, 0x0000001au,
    0x00000018u, 0x00000018u, 0x00000018u, 0x00000019u, 0x0003003eu, 0x00000017u, 0x0000001au, 0x000100fdu,
    0x00010038u,
};

typedef struct k5_push_pc {
    float r, g, b, a;
    float z;
    float pad[3];
} k5_push_pc_t;

static uint64_t k5_passes_opened(const vk_test_env_t *e) {
    bs_core_stats_t st;
    bs_mem_zero(e->mem, &st, sizeof(st));
    bs_core_get_stats(e->core, &st);
    return st.passes_opened;
}

static uint64_t k5_nib_counter(const vk_test_env_t *e, const char *dom, const char *name) {
    bs_nibbler_flush(e->nib);
    bs_nibbler_counter_stats_t cs;
    bs_mem_zero(e->mem, &cs, sizeof(cs));
    bs_nibbler_get_counter_stats(e->nib, dom, name, &cs);
    return cs.total;
}

static int k5_px_near(const uint8_t px[4], uint8_t r, uint8_t g, uint8_t b, uint8_t a, int tol) {
    return (abs((int)px[0] - (int)r) <= tol && abs((int)px[1] - (int)g) <= tol &&
            abs((int)px[2] - (int)b) <= tol && abs((int)px[3] - (int)a) <= tol) ? 1 : 0;
}

static void k5_cb_push_pc(vk_cb_t *cb, uint32_t pl_id, float r, float g, float b, float a, float z) {
    struct {
        vk_cmd_push_const_t h;
        k5_push_pc_t        pc;
    } pkt;
    bs_mem_zero(cb->mem, &pkt, sizeof(pkt));
    pkt.h.h.op        = VK_CMD_PUSH_CONST;
    pkt.h.h.size      = (uint16_t)sizeof(pkt);
    pkt.h.offset      = 0u;
    pkt.h.byte_len    = 20u;
    pkt.h.stage_flags = VK_WIRE_STAGE_VERTEX_BIT | VK_WIRE_STAGE_FRAGMENT_BIT;
    pkt.h.pl_id       = pl_id;
    pkt.pc.r = r; pkt.pc.g = g; pkt.pc.b = b; pkt.pc.a = a; pkt.pc.z = z;
    vk_cb_emit(cb, &pkt, (uint32_t)sizeof(pkt));
}

static void k5_create_dsl_pl_2in(vk_test_env_t *e, uint32_t id) {
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl;
    bs_mem_zero(e->mem, &dsl, sizeof(dsl));
    dsl.h.dsl_id = id; dsl.h.decl_count = 2u;
    for (uint32_t i = 0u; i < 2u; i++) {
        dsl.d[i].binding     = i;
        dsl.d[i].desc_type   = K5_DT_INPUT;
        dsl.d[i].count       = 1u;
        dsl.d[i].stage_flags = VK_WIRE_STAGE_FRAGMENT_BIT;
    }
    uint32_t doff = vk_test_uma_stage(e, &dsl, (uint32_t)sizeof(dsl));
    vk_ds_ctrl_pkt_t dc;
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_DSL; dc.id0 = id;
    dc.data_ref.offset = doff; dc.data_ref.length = (uint32_t)sizeof(dsl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);

    vk_wire_pl_t pl;
    bs_mem_zero(e->mem, &pl, sizeof(pl));
    pl.pl_id = id; pl.set_count = 1u; pl.dsl_ids[0] = id;
    uint32_t poff = vk_test_uma_stage(e, &pl, (uint32_t)sizeof(pl));
    bs_mem_zero(e->mem, &dc, sizeof(dc));
    dc.op = VK_DS_CTRL_CREATE_PL; dc.id0 = id;
    dc.data_ref.offset = poff; dc.data_ref.length = (uint32_t)sizeof(pl);
    e->vk->exec_op(e->vk->ctx, VK_KIND_DS_CTRL, &dc, (uint32_t)sizeof(dc), NULL, 0u, NULL);
}

static void k5_create_rp(vk_test_env_t *e, uint32_t rp_id,
                         const vk_wire_rp_att_t *atts, uint32_t att_cnt,
                         const vk_wire_rp_sub_t *subs, uint32_t sub_cnt) {
    uint32_t att_bytes = att_cnt * (uint32_t)sizeof(*atts);
    uint32_t sub_bytes = sub_cnt * (uint32_t)sizeof(*subs);
    uint32_t tot       = att_bytes + sub_bytes;
    uint8_t *raw = (uint8_t *)bs_mem_host_calloc(e->mem, 1u, tot);
    bs_mem_copy(e->mem, raw, tot, atts, att_bytes);
    bs_mem_copy(e->mem, raw + att_bytes, tot - att_bytes, subs, sub_bytes);
    uint32_t off = vk_test_uma_stage(e, raw, tot);
    bs_mem_host_free(e->mem, raw);

    vk_rp_ctrl_pkt_t pkt;
    bs_mem_zero(e->mem, &pkt, sizeof(pkt));
    pkt.op = VK_RP_CTRL_CREATE_RP; pkt.id0 = rp_id;
    pkt.aux0 = att_cnt; pkt.aux1 = sub_cnt; pkt.aux2 = 0u;
    pkt.total_bytes = tot;
    pkt.data_ref.offset = off; pkt.data_ref.length = tot;
    e->vk->exec_op(e->vk->ctx, VK_KIND_RP_CTRL, &pkt, (uint32_t)sizeof(pkt), NULL, 0u, NULL);
}

static void k5_create_fb(vk_test_env_t *e, uint32_t fb_id, uint32_t w, uint32_t h,
                         const vk_wire_fb_att_t *atts, uint32_t att_cnt) {
    uint32_t tot = att_cnt * (uint32_t)sizeof(*atts);
    uint32_t off = vk_test_uma_stage(e, atts, tot);
    vk_rp_ctrl_pkt_t pkt;
    bs_mem_zero(e->mem, &pkt, sizeof(pkt));
    pkt.op = VK_RP_CTRL_CREATE_FB; pkt.id0 = fb_id;
    pkt.aux0 = att_cnt; pkt.aux1 = 1u; pkt.aux2 = w; pkt.aux3 = h;
    pkt.total_bytes = tot;
    pkt.data_ref.offset = off; pkt.data_ref.length = tot;
    e->vk->exec_op(e->vk->ctx, VK_KIND_RP_CTRL, &pkt, (uint32_t)sizeof(pkt), NULL, 0u, NULL);
}

static void k5_cb_begin_rp(vk_cb_t *cb, uint32_t rp_id, uint32_t fb_id, uint32_t w, uint32_t h,
                           const vk_wire_clear_val_t *clears, uint16_t clear_cnt) {
    vk_cmd_begin_rp_host_t rh;
    bs_mem_zero(cb->mem, &rh, sizeof(rh));
    rh.h.op        = VK_CMD_BEGIN_RP_HOST;
    rh.h.size      = (uint16_t)(sizeof(rh) + (size_t)clear_cnt * sizeof(vk_wire_clear_val_t));
    rh.rp_id       = rp_id;
    rh.fb_id       = fb_id;
    rh.area_w      = w;
    rh.area_h      = h;
    rh.clear_count = clear_cnt;
    vk_cb_emit(cb, &rh, (uint32_t)sizeof(rh));
    if (clear_cnt > 0u && clears) {
        vk_cb_emit(cb, clears, (uint32_t)clear_cnt * (uint32_t)sizeof(vk_wire_clear_val_t));
    }
}

static void k5_cb_next_subpass(vk_cb_t *cb) {
    vk_cmd_hdr_t h = { VK_CMD_NEXT_SUBPASS_HOST, (uint16_t)sizeof(h) };
    vk_cb_emit(cb, &h, (uint32_t)sizeof(h));
}

static void k5_create_hsr_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                              uint32_t vs_mod, uint32_t fs_mod, uint32_t w, uint32_t h,
                              int depth_write, int blend_alpha) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.pl_id = pl_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = depth_write ? 1u : 0u;
    gp.depth_compare_op = 1u; /* VK_COMPARE_OP_LESS */
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = K5_FMT_RGBA8;
    gp.has_blend = 1u; gp.blend_att_count = 1u;
    gp.blend_atts[0].color_write_mask = 0xFu;
    if (blend_alpha) {
        gp.blend_atts[0].blend_enable     = 1u;
        gp.blend_atts[0].src_color_factor = 6u; /* VK_BLEND_FACTOR_SRC_ALPHA */
        gp.blend_atts[0].dst_color_factor = 7u; /* VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA */
        gp.blend_atts[0].color_blend_op   = 0u; /* VK_BLEND_OP_ADD */
        gp.blend_atts[0].src_alpha_factor = 1u; /* VK_BLEND_FACTOR_ONE */
        gp.blend_atts[0].dst_alpha_factor = 0u; /* VK_BLEND_FACTOR_ZERO */
        gp.blend_atts[0].alpha_blend_op   = 0u;
    }
    vk_test_create_gfx_pso_desc(e, &gp);
}

static void k5_create_rp_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                             uint32_t rp_id, uint32_t subpass, uint32_t color_cnt,
                             uint32_t vs_mod, uint32_t fs_mod, uint32_t w, uint32_t h,
                             int depth_write) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.pl_id = pl_id; gp.rp_id = rp_id; gp.subpass = subpass;
    gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_vp = 1u; gp.vp_w = (float)w; gp.vp_h = (float)h; gp.vp_max_z = 1.0f;
    gp.has_sc = 1u; gp.sc_w = w; gp.sc_h = h;
    if (depth_write) {
        gp.has_ds = 1u; gp.depth_test_enable = 1u; gp.depth_write_enable = 1u;
        gp.depth_compare_op = 7u; /* VK_COMPARE_OP_ALWAYS */
    }
    gp.has_blend = 1u; gp.blend_att_count = color_cnt;
    for (uint32_t i = 0u; i < color_cnt && i < VK_WIRE_MAX_COLOR_ATTS; i++) {
        gp.blend_atts[i].color_write_mask = 0xFu;
    }
    vk_test_create_gfx_pso_desc(e, &gp);
}

/* K5a: Active HSR DISCARD -> OPAQUE hoisting with depth-exact readback in both Z orders. */
static int test_k5a_hsr_active_reorder(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 100u, W, H, K5_FMT_RGBA8, K5_RT_USAGE);
    vk_test_create_img(e, 101u, W, H, K5_FMT_D32F,  K5_DS_USAGE);
    vk_test_create_img(e, 102u, W, H, K5_FMT_RGBA8, K5_RT_USAGE);

    vk_test_upload_shader(e, 10u, kK5VsZSpv,       (uint32_t)(sizeof(kK5VsZSpv) / 4u));
    vk_test_upload_shader(e, 11u, kK5FsOpaqueSpv,  (uint32_t)(sizeof(kK5FsOpaqueSpv) / 4u));
    vk_test_upload_shader(e, 12u, kK5FsDiscardSpv, (uint32_t)(sizeof(kK5FsDiscardSpv) / 4u));

    k5_create_hsr_pso(e, 200u, 0u, 10u, 11u, W, H, 1, 0); /* OPAQUE */
    k5_create_hsr_pso(e, 201u, 0u, 10u, 12u, W, H, 1, 0); /* DISCARD */
    vk_test_flush_pipelines(e);

    uint64_t r0 = k5_nib_counter(e, "subsys.vk", "hsr_reord");
    uint64_t h0 = k5_nib_counter(e, "subsys.vk", "hsr_hoist");

    uint8_t buf[4096];
    vk_cb_t cb;
    float dclr[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    float cclr[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    /* Case 1: DISCARD Green (z=0.5, x<16) followed by closer OPAQUE Magenta (z=0.25) -> all Magenta */
    vk_cb_init(&cb, e->mem, buf, (uint32_t)sizeof(buf));
    vk_wire_dyn_att_t atts1[2] = {
        vk_test_dyn_att(100u, K5_FMT_RGBA8, W, H, 1u, 0u),
        vk_test_dyn_att(101u, K5_FMT_D32F,  W, H, 1u, 1u),
    };
    bs_mem_copy(e->mem, atts1[0].clear_u, 16u, cclr, 16u);
    bs_mem_copy(e->mem, atts1[1].clear_u, 16u, dclr, 16u);
    vk_cb_begin_dyn(&cb, W, H, 1u, 1u, 0u, atts1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 201u, 0u);
    k5_cb_push_pc(&cb, 0u, 0.0f, 1.0f, 0.0f, 1.0f, 0.5f);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_bind_pipe(&cb, 200u, 0u);
    k5_cb_push_pc(&cb, 0u, 1.0f, 0.0f, 1.0f, 1.0f, 0.25f);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);

    /* Case 2: DISCARD Green (z=0.5, x<16) followed by farther OPAQUE Blue (z=0.75) -> Left Green, Right Blue */
    vk_cb_init(&cb, e->mem, buf, (uint32_t)sizeof(buf));
    vk_wire_dyn_att_t atts2[2] = {
        vk_test_dyn_att(102u, K5_FMT_RGBA8, W, H, 1u, 0u),
        vk_test_dyn_att(101u, K5_FMT_D32F,  W, H, 1u, 1u),
    };
    bs_mem_copy(e->mem, atts2[0].clear_u, 16u, cclr, 16u);
    bs_mem_copy(e->mem, atts2[1].clear_u, 16u, dclr, 16u);
    vk_cb_begin_dyn(&cb, W, H, 1u, 1u, 0u, atts2);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 201u, 0u);
    k5_cb_push_pc(&cb, 0u, 0.0f, 1.0f, 0.0f, 1.0f, 0.5f);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_bind_pipe(&cb, 200u, 0u);
    k5_cb_push_pc(&cb, 0u, 0.0f, 0.0f, 1.0f, 1.0f, 0.75f);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);

    uint64_t r1 = k5_nib_counter(e, "subsys.vk", "hsr_reord");
    uint64_t h1 = k5_nib_counter(e, "subsys.vk", "hsr_hoist");
    uint8_t p1l[4] = {0}, p1r[4] = {0}, p2l[4] = {0}, p2r[4] = {0};
    int ok = vk_test_read_pixel(e, 100u, W, H, 8u, 8u, p1l) &&
             vk_test_read_pixel(e, 100u, W, H, 24u, 8u, p1r) &&
             vk_test_read_pixel(e, 102u, W, H, 8u, 8u, p2l) &&
             vk_test_read_pixel(e, 102u, W, H, 24u, 8u, p2r) &&
             (r1 - r0) >= 2ull && (h1 - h0) >= 2ull &&
             k5_px_near(p1l, 255u, 0u, 255u, 255u, 2) &&
             k5_px_near(p1r, 255u, 0u, 255u, 255u, 2) &&
             k5_px_near(p2l, 0u, 255u, 0u, 255u, 2) &&
             k5_px_near(p2r, 0u, 0u, 255u, 255u, 2);
    printf("[%s] K5a active HSR reorder: reord=+%llu hoist=+%llu c1=(%u,%u,%u)/(%u,%u,%u) c2=(%u,%u,%u)/(%u,%u,%u)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)(r1 - r0), (unsigned long long)(h1 - h0),
           p1l[0], p1l[1], p1l[2], p1r[0], p1r[1], p1r[2],
           p2l[0], p2l[1], p2l[2], p2r[0], p2r[1], p2r[2]);
    return ok ? 0 : 1;
}

/* K5b: HSR epoch split across a BLENDED draw (proves zero reordering across blend boundary). */
static int test_k5b_hsr_blend_split(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 110u, W, H, K5_FMT_RGBA8, K5_RT_USAGE);
    vk_test_create_img(e, 111u, W, H, K5_FMT_D32F,  K5_DS_USAGE);
    k5_create_hsr_pso(e, 202u, 0u, 10u, 11u, W, H, 0, 1); /* BLENDED (depth_write=0) */
    vk_test_flush_pipelines(e);

    uint64_t r0 = k5_nib_counter(e, "subsys.vk", "hsr_reord");
    uint64_t h0 = k5_nib_counter(e, "subsys.vk", "hsr_hoist");

    uint8_t buf[4096];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, buf, (uint32_t)sizeof(buf));
    float dclr[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    float cclr[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    vk_wire_dyn_att_t atts[2] = {
        vk_test_dyn_att(110u, K5_FMT_RGBA8, W, H, 1u, 0u),
        vk_test_dyn_att(111u, K5_FMT_D32F,  W, H, 1u, 1u),
    };
    bs_mem_copy(e->mem, atts[0].clear_u, 16u, cclr, 16u);
    bs_mem_copy(e->mem, atts[1].clear_u, 16u, dclr, 16u);
    vk_cb_begin_dyn(&cb, W, H, 1u, 1u, 0u, atts);
    vk_cb_set_vp_sc(&cb, W, H);
    /* Epoch 0: DISCARD Green z=0.5, OPAQUE Red z=0.75 -> Left Green z=0.5, Right Red z=0.75 */
    vk_cb_bind_pipe(&cb, 201u, 0u); k5_cb_push_pc(&cb, 0u, 0.0f, 1.0f, 0.0f, 1.0f, 0.5f);  vk_cb_draw(&cb, 3u, 1u);
    vk_cb_bind_pipe(&cb, 200u, 0u); k5_cb_push_pc(&cb, 0u, 1.0f, 0.0f, 0.0f, 1.0f, 0.75f); vk_cb_draw(&cb, 3u, 1u);
    /* Hazard boundary: BLENDED 50% White z=0.25 (depth_write=0) -> Left (128,255,128), Right (255,128,128) */
    vk_cb_bind_pipe(&cb, 202u, 0u); k5_cb_push_pc(&cb, 0u, 1.0f, 1.0f, 1.0f, 0.5f, 0.25f); vk_cb_draw(&cb, 3u, 1u);
    /* Epoch 1: DISCARD Cyan z=0.6 (fails left z=0.5, discards right), OPAQUE Yellow z=0.6 (fails left, overwrites right!) */
    vk_cb_bind_pipe(&cb, 201u, 0u); k5_cb_push_pc(&cb, 0u, 0.0f, 1.0f, 1.0f, 1.0f, 0.6f);  vk_cb_draw(&cb, 3u, 1u);
    vk_cb_bind_pipe(&cb, 200u, 0u); k5_cb_push_pc(&cb, 0u, 1.0f, 1.0f, 0.0f, 1.0f, 0.6f);  vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);

    uint64_t r1 = k5_nib_counter(e, "subsys.vk", "hsr_reord");
    uint64_t h1 = k5_nib_counter(e, "subsys.vk", "hsr_hoist");
    uint8_t pl[4] = {0}, pr[4] = {0};
    int ok = vk_test_read_pixel(e, 110u, W, H, 8u, 8u, pl) &&
             vk_test_read_pixel(e, 110u, W, H, 24u, 8u, pr) &&
             (r1 - r0) >= 1ull && (h1 - h0) >= 2ull &&
             k5_px_near(pl, 128u, 255u, 128u, 128u, 3) &&
             k5_px_near(pr, 255u, 255u, 0u, 255u, 2);
    printf("[%s] K5b HSR blend hazard split: reord=+%llu hoist=+%llu L=(%u,%u,%u,%u) R=(%u,%u,%u,%u)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)(r1 - r0), (unsigned long long)(h1 - h0),
           pl[0], pl[1], pl[2], pl[3], pr[0], pr[1], pr[2], pr[3]);
    return ok ? 0 : 1;
}

/* K5c: On-chip 2-subpass deferred fusion (G-buffer -> subpassLoad lighting in 1 Metal 4 render pass). */
static int test_k5c_deferred_subpass_fusion(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 120u, W, H, K5_FMT_RGBA8, K5_RT_USAGE); /* G-buf 0 albedo (internal) */
    vk_test_create_img(e, 121u, W, H, K5_FMT_RGBA8, K5_RT_USAGE); /* G-buf 1 tint   (internal) */
    vk_test_create_img(e, 122u, W, H, K5_FMT_RGBA8, K5_RT_USAGE); /* Final lit output (stored) */

    vk_test_upload_shader(e, 20u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(e, 21u, kK5FsGbufSpv,    (uint32_t)(sizeof(kK5FsGbufSpv) / 4u));
    vk_test_upload_shader(e, 22u, kK5FsLightSpv,   (uint32_t)(sizeof(kK5FsLightSpv) / 4u));

    k5_create_dsl_pl_2in(e, 30u);
    vk_test_alloc_ds(e, 30u, 30u);
    vk_test_write_ds_img(e, 30u, 0u, 0u, K5_DT_INPUT, 120u, 0u);
    vk_test_write_ds_img(e, 30u, 1u, 0u, K5_DT_INPUT, 121u, 0u);

    uint64_t df0 = k5_nib_counter(e, "engine.rg", "rg_def_fused");
    uint64_t dm0 = k5_nib_counter(e, "engine.rg", "rg_def_memless");

    vk_wire_rp_att_t atts[3];
    bs_mem_zero(e->mem, atts, sizeof(atts));
    for (uint32_t i = 0u; i < 3u; i++) {
        atts[i].mtl_fmt  = K5_FMT_RGBA8;
        atts[i].load_op  = 1u; /* VK_ATTACHMENT_LOAD_OP_CLEAR */
        atts[i].store_op = (i < 2u) ? 1u : 0u; /* DONT_CARE for G-bufs, STORE for final lit */
        atts[i].samples  = 1u;
    }
    vk_wire_rp_sub_t subs[2];
    bs_mem_zero(e->mem, subs, sizeof(subs));
    for (uint32_t s = 0u; s < 2u; s++) {
        subs[s].depth_att = -1; subs[s].resolve_att = -1; subs[s].depth_resolve_att = -1;
        for (uint32_t k = 0u; k < VK_WIRE_MAX_COLOR_ATTS; k++) {
            subs[s].color_atts[k] = -1; subs[s].resolve_atts[k] = -1; subs[s].input_atts[k] = -1;
        }
    }
    subs[0].color_count = 2u; subs[0].color_atts[0] = 0; subs[0].color_atts[1] = 1;
    subs[1].color_count = 1u; subs[1].color_atts[0] = 2;
    subs[1].input_count = 2u; subs[1].input_atts[0] = 0; subs[1].input_atts[1] = 1;
    k5_create_rp(e, 1u, atts, 3u, subs, 2u);

    vk_wire_fb_att_t fatts[3];
    bs_mem_zero(e->mem, fatts, sizeof(fatts));
    for (uint32_t i = 0u; i < 3u; i++) {
        fatts[i].tex_slot = 120u + i; fatts[i].tex_gen = 1u; fatts[i].mtl_fmt = K5_FMT_RGBA8;
        fatts[i].width = (uint16_t)W; fatts[i].height = (uint16_t)H; fatts[i].sample_count = 1u;
    }
    k5_create_fb(e, 1u, W, H, fatts, 3u);

    k5_create_rp_pso(e, 210u, 0u,  1u, 0u, 2u, 20u, 21u, W, H, 0); /* Subpass 0 G-buf */
    k5_create_rp_pso(e, 211u, 30u, 1u, 1u, 1u, 20u, 22u, W, H, 0); /* Subpass 1 Lighting */
    vk_test_flush_pipelines(e);

    uint64_t p0 = k5_passes_opened(e);
    vk_wire_clear_val_t clrs[3];
    bs_mem_zero(e->mem, clrs, sizeof(clrs));
    uint8_t buf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, buf, (uint32_t)sizeof(buf));
    k5_cb_begin_rp(&cb, 1u, 1u, W, H, clrs, 3u);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 210u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    k5_cb_next_subpass(&cb);
    vk_cb_bind_pipe(&cb, 211u, 0u);
    vk_cb_bind_ds(&cb, 0u, 30u, 30u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);

    uint64_t p1  = k5_passes_opened(e);
    uint64_t df1 = k5_nib_counter(e, "engine.rg", "rg_def_fused");
    uint64_t dm1 = k5_nib_counter(e, "engine.rg", "rg_def_memless");
    uint8_t px[4] = {0}, px2[4] = {0};
    int ok = vk_test_read_pixel(e, 122u, W, H, 8u, 8u, px) &&
             vk_test_read_pixel(e, 122u, W, H, 24u, 24u, px2) &&
             (p1 - p0) == 1ull &&
             (df1 - df0) >= 1ull && (dm1 - dm0) >= 2ull &&
             k5_px_near(px,  128u, 64u, 128u, 255u, 2) &&
             k5_px_near(px2, 128u, 64u, 128u, 255u, 2);
    printf("[%s] K5c on-chip deferred subpass fusion: passes_opened=+%llu def_fused=+%llu memless=+%llu px=(%u,%u,%u,%u)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)(p1 - p0),
           (unsigned long long)(df1 - df0), (unsigned long long)(dm1 - dm0),
           px[0], px[1], px[2], px[3]);
    return ok ? 0 : 1;
}

/* K5d: Depth-input subpass cleanly rejected by Anvil -> unfused 2-pass DRAM fallback renders exact pixels. */
static int test_k5d_depth_input_fallback(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 130u, W, H, K5_FMT_D32F,  K5_DS_USAGE);
    vk_test_create_img(e, 131u, W, H, K5_FMT_RGBA8, K5_RT_USAGE);

    vk_test_upload_shader(e, 23u, kK5FsDepthInSpv, (uint32_t)(sizeof(kK5FsDepthInSpv) / 4u));
    vk_test_create_dsl_pl_1b(e, 31u, K5_DT_INPUT, 1u, VK_WIRE_STAGE_FRAGMENT_BIT);
    vk_test_alloc_ds(e, 31u, 31u);
    vk_test_write_ds_img(e, 31u, 0u, 0u, K5_DT_INPUT, 130u, 0u);

    vk_wire_rp_att_t atts[2];
    bs_mem_zero(e->mem, atts, sizeof(atts));
    atts[0].mtl_fmt = K5_FMT_D32F;  atts[0].load_op = 1u; atts[0].store_op = 0u; atts[0].samples = 1u;
    atts[1].mtl_fmt = K5_FMT_RGBA8; atts[1].load_op = 1u; atts[1].store_op = 0u; atts[1].samples = 1u;

    vk_wire_rp_sub_t subs[2];
    bs_mem_zero(e->mem, subs, sizeof(subs));
    for (uint32_t s = 0u; s < 2u; s++) {
        subs[s].depth_att = -1; subs[s].resolve_att = -1; subs[s].depth_resolve_att = -1;
        for (uint32_t k = 0u; k < VK_WIRE_MAX_COLOR_ATTS; k++) {
            subs[s].color_atts[k] = -1; subs[s].resolve_atts[k] = -1; subs[s].input_atts[k] = -1;
        }
    }
    subs[0].color_count = 0u; subs[0].depth_att = 0;
    subs[1].color_count = 1u; subs[1].color_atts[0] = 1; subs[1].input_count = 1u; subs[1].input_atts[0] = 0;
    k5_create_rp(e, 2u, atts, 2u, subs, 2u);

    vk_wire_fb_att_t fatts[2];
    bs_mem_zero(e->mem, fatts, sizeof(fatts));
    fatts[0].tex_slot = 130u; fatts[0].tex_gen = 1u; fatts[0].mtl_fmt = K5_FMT_D32F;
    fatts[0].width = (uint16_t)W; fatts[0].height = (uint16_t)H; fatts[0].sample_count = 1u;
    fatts[1].tex_slot = 131u; fatts[1].tex_gen = 1u; fatts[1].mtl_fmt = K5_FMT_RGBA8;
    fatts[1].width = (uint16_t)W; fatts[1].height = (uint16_t)H; fatts[1].sample_count = 1u;
    k5_create_fb(e, 2u, W, H, fatts, 2u);

    k5_create_rp_pso(e, 212u, 0u,  2u, 0u, 0u, 10u, 0u,  W, H, 1); /* Subpass 0 depth-only */
    k5_create_rp_pso(e, 213u, 31u, 2u, 1u, 1u, 20u, 23u, W, H, 0); /* Subpass 1 depth subpassLoad */
    vk_test_flush_pipelines(e);

    uint64_t p0 = k5_passes_opened(e);
    vk_wire_clear_val_t clrs[2];
    bs_mem_zero(e->mem, clrs, sizeof(clrs));
    float d1 = 1.0f;
    bs_mem_copy(e->mem, &clrs[0].u[0], 4u, &d1, 4u);
    uint8_t buf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, buf, (uint32_t)sizeof(buf));
    k5_cb_begin_rp(&cb, 2u, 2u, W, H, clrs, 2u);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 212u, 0u);
    k5_cb_push_pc(&cb, 0u, 0.0f, 0.0f, 0.0f, 1.0f, 0.5f);
    vk_cb_draw(&cb, 3u, 1u);
    k5_cb_next_subpass(&cb);
    vk_cb_bind_pipe(&cb, 213u, 0u);
    vk_cb_bind_ds(&cb, 0u, 31u, 31u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_present(e);

    uint64_t p1 = k5_passes_opened(e);
    uint8_t px[4] = {0};
    int ok = vk_test_read_pixel(e, 131u, W, H, 16u, 16u, px) &&
             (p1 - p0) == 2ull &&
             k5_px_near(px, 128u, 128u, 128u, 255u, 2);
    printf("[%s] K5d depth-input deferred rejection fallback: passes_opened=+%llu px=(%u,%u,%u,%u)\n",
           ok ? "PASS" : "FAIL", (unsigned long long)(p1 - p0), px[0], px[1], px[2], px[3]);
    return ok ? 0 : 1;
}

int main(void) {
    const bs_forge_frame_hsr_deferred_v1_t *hd = bs_forge_frame_get_hsr_deferred_v1();
    if (!hd || hd->abi_version != BS_FORGE_FRAME_HSR_DEFERRED_ABI_V1 ||
        hd->size != (uint32_t)sizeof(*hd) || !hd->plan_hsr_order ||
        !hd->plan_deferred_fusion || !hd->get_hsr_deferred_stats) {
        fprintf(stderr, "[FAIL] K5 doorway bs_forge_frame_get_hsr_deferred_v1 invalid\n");
        return 1;
    }
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, K5_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] vk_test_env_boot failed\n");
        return 1;
    }
    int fails = 0;
    fails += test_k5a_hsr_active_reorder(&env);
    fails += test_k5b_hsr_blend_split(&env);
    fails += test_k5c_deferred_subpass_fusion(&env);
    fails += test_k5d_depth_input_fallback(&env);
    vk_test_env_destroy(&env);
    if (fails == 0) printf("[PASS] test_vk_hsr_deferred_gpu: ALL 4 GPU tests (K5a-K5d) PASSED!\n");
    return fails ? 1 : 0;
}
