/*
 * Blacksmith/patrons/patron_vk/tests/test_vk_feedback_loop_gpu.c
 * Real Metal 4 GPU regression suite for color-attachment feedback loops
 * (Black Mesa 160x90 RGBA16Float 13-tap Gaussian bloom self-sample,
 *  LOAD_CLEAR non-elision, in-pass barrier sync, MRT feedback, and push-desc).
 *
 * 100% public APIs (vk_test_harness.h + bs_forge_frame_contract.h), zero private headers.
 */
#include "vk_test_harness.h"
#include "vk_test_spv_fixtures.h"
#include "bs_forge_frame_contract.h"
#include "bs_forge_resource_contract.h"

#include <math.h>
#include <stdio.h>

#define FB_UMA_BYTES  (4u * 1024u * 1024u)
#define FB_FMT_RGBA16F 97u  /* VK_FORMAT_R16G16B16A16_SFLOAT */
#define FB_RT_USAGE   (VK_WIRE_IMG_USAGE_COLOR_ATT | VK_WIRE_IMG_USAGE_SAMPLED | \
                       VK_WIRE_IMG_USAGE_TRANSFER_SRC | VK_WIRE_IMG_USAGE_TRANSFER_DST)

/* spirv-val verified fragment shaders compiled from GLSL 450 via glslangValidator */
static const uint32_t kFbFsInitNoiseSpv[289] = {
    0x07230203u, 0x00010500u, 0x0008000bu, 0x00000033u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x0000002du, 0x00030010u,
    0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du,
    0x00000000u, 0x00030005u, 0x00000008u, 0x00000072u, 0x00030005u, 0x0000000bu, 0x00765576u, 0x00030005u,
    0x00000017u, 0x00000067u, 0x00030005u, 0x00000021u, 0x00000062u, 0x00040005u, 0x0000002du, 0x6c6f436fu,
    0x0000726fu, 0x00040047u, 0x0000000bu, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000002du, 0x0000001eu,
    0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
    0x00000020u, 0x00040020u, 0x00000007u, 0x00000007u, 0x00000006u, 0x00040017u, 0x00000009u, 0x00000006u,
    0x00000002u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu,
    0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000du, 0x414fd639u, 0x0004002bu, 0x00000006u, 0x0000000eu,
    0x429c774cu, 0x0005002cu, 0x00000009u, 0x0000000fu, 0x0000000du, 0x0000000eu, 0x0004002bu, 0x00000006u,
    0x00000012u, 0x472aee8cu, 0x0004002bu, 0x00000006u, 0x00000015u, 0x3f333333u, 0x0004002bu, 0x00000006u,
    0x00000019u, 0x421d624eu, 0x0004002bu, 0x00000006u, 0x0000001au, 0x413228f6u, 0x0005002cu, 0x00000009u,
    0x0000001bu, 0x00000019u, 0x0000001au, 0x0004002bu, 0x00000006u, 0x00000023u, 0x42924fdfu, 0x0004002bu,
    0x00000006u, 0x00000024u, 0x4250f0a4u, 0x0005002cu, 0x00000009u, 0x00000025u, 0x00000023u, 0x00000024u,
    0x00040017u, 0x0000002bu, 0x00000006u, 0x00000004u, 0x00040020u, 0x0000002cu, 0x00000003u, 0x0000002bu,
    0x0004003bu, 0x0000002cu, 0x0000002du, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000031u, 0x3f800000u,
    0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu,
    0x00000007u, 0x00000008u, 0x00000007u, 0x0004003bu, 0x00000007u, 0x00000017u, 0x00000007u, 0x0004003bu,
    0x00000007u, 0x00000021u, 0x00000007u, 0x0004003du, 0x00000009u, 0x0000000cu, 0x0000000bu, 0x00050094u,
    0x00000006u, 0x00000010u, 0x0000000cu, 0x0000000fu, 0x0006000cu, 0x00000006u, 0x00000011u, 0x00000001u,
    0x0000000du, 0x00000010u, 0x00050085u, 0x00000006u, 0x00000013u, 0x00000011u, 0x00000012u, 0x0006000cu,
    0x00000006u, 0x00000014u, 0x00000001u, 0x0000000au, 0x00000013u, 0x00050085u, 0x00000006u, 0x00000016u,
    0x00000014u, 0x00000015u, 0x0003003eu, 0x00000008u, 0x00000016u, 0x0004003du, 0x00000009u, 0x00000018u,
    0x0000000bu, 0x00050094u, 0x00000006u, 0x0000001cu, 0x00000018u, 0x0000001bu, 0x0006000cu, 0x00000006u,
    0x0000001du, 0x00000001u, 0x0000000du, 0x0000001cu, 0x00050085u, 0x00000006u, 0x0000001eu, 0x0000001du,
    0x00000012u, 0x0006000cu, 0x00000006u, 0x0000001fu, 0x00000001u, 0x0000000au, 0x0000001eu, 0x00050085u,
    0x00000006u, 0x00000020u, 0x0000001fu, 0x00000015u, 0x0003003eu, 0x00000017u, 0x00000020u, 0x0004003du,
    0x00000009u, 0x00000022u, 0x0000000bu, 0x00050094u, 0x00000006u, 0x00000026u, 0x00000022u, 0x00000025u,
    0x0006000cu, 0x00000006u, 0x00000027u, 0x00000001u, 0x0000000du, 0x00000026u, 0x00050085u, 0x00000006u,
    0x00000028u, 0x00000027u, 0x00000012u, 0x0006000cu, 0x00000006u, 0x00000029u, 0x00000001u, 0x0000000au,
    0x00000028u, 0x00050085u, 0x00000006u, 0x0000002au, 0x00000029u, 0x00000015u, 0x0003003eu, 0x00000021u,
    0x0000002au, 0x0004003du, 0x00000006u, 0x0000002eu, 0x00000008u, 0x0004003du, 0x00000006u, 0x0000002fu,
    0x00000017u, 0x0004003du, 0x00000006u, 0x00000030u, 0x00000021u, 0x00070050u, 0x0000002bu, 0x00000032u,
    0x0000002eu, 0x0000002fu, 0x00000030u, 0x00000031u, 0x0003003eu, 0x0000002du, 0x00000032u, 0x000100fdu,
    0x00010038u,
};

static const uint32_t kFbFsBlur13Spv[411] = {
    0x07230203u, 0x00010500u, 0x0008000bu, 0x0000004au, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000001cu, 0x00000020u, 0x00000048u,
    0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
    0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00636361u, 0x00030005u, 0x0000000eu, 0x00000069u,
    0x00040005u, 0x0000001cu, 0x78655475u, 0x00000000u, 0x00030005u, 0x00000020u, 0x00765576u, 0x00050005u,
    0x0000003du, 0x65646e69u, 0x6c626178u, 0x00000065u, 0x00040005u, 0x00000048u, 0x6c6f436fu, 0x0000726fu,
    0x00040047u, 0x0000001cu, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000001cu, 0x00000022u, 0x00000000u,
    0x00040047u, 0x00000020u, 0x0000001eu, 0x00000000u, 0x00030047u, 0x0000003du, 0x00000018u, 0x00040047u,
    0x00000048u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
    0x00000008u, 0x00000007u, 0x00000007u, 0x0004002bu, 0x00000006u, 0x0000000au, 0x00000000u, 0x0007002cu,
    0x00000007u, 0x0000000bu, 0x0000000au, 0x0000000au, 0x0000000au, 0x0000000au, 0x00040015u, 0x0000000cu,
    0x00000020u, 0x00000001u, 0x00040020u, 0x0000000du, 0x00000007u, 0x0000000cu, 0x0004002bu, 0x0000000cu,
    0x0000000fu, 0xfffffffau, 0x0004002bu, 0x0000000cu, 0x00000016u, 0x00000006u, 0x00020014u, 0x00000017u,
    0x00090019u, 0x00000019u, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
    0x00000000u, 0x0003001bu, 0x0000001au, 0x00000019u, 0x00040020u, 0x0000001bu, 0x00000000u, 0x0000001au,
    0x0004003bu, 0x0000001bu, 0x0000001cu, 0x00000000u, 0x00040017u, 0x0000001eu, 0x00000006u, 0x00000002u,
    0x00040020u, 0x0000001fu, 0x00000001u, 0x0000001eu, 0x0004003bu, 0x0000001fu, 0x00000020u, 0x00000001u,
    0x00040015u, 0x00000021u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000021u, 0x00000022u, 0x00000000u,
    0x00040020u, 0x00000023u, 0x00000001u, 0x00000006u, 0x0004002bu, 0x00000006u, 0x00000028u, 0x3bcccccdu,
    0x0004002bu, 0x00000021u, 0x0000002bu, 0x00000001u, 0x0004002bu, 0x00000021u, 0x00000030u, 0x0000000du,
    0x0004001cu, 0x00000031u, 0x00000006u, 0x00000030u, 0x0004002bu, 0x00000006u, 0x00000032u, 0x3b113a50u,
    0x0004002bu, 0x00000006u, 0x00000033u, 0x3c0f96e1u, 0x0004002bu, 0x00000006u, 0x00000034u, 0x3cdd249eu,
    0x0004002bu, 0x00000006u, 0x00000035u, 0x3d84a05eu, 0x0004002bu, 0x00000006u, 0x00000036u, 0x3df7c6fcu,
    0x0004002bu, 0x00000006u, 0x00000037u, 0x3e3441ffu, 0x0004002bu, 0x00000006u, 0x00000038u, 0x3e4c4220u,
    0x0010002cu, 0x00000031u, 0x00000039u, 0x00000032u, 0x00000033u, 0x00000034u, 0x00000035u, 0x00000036u,
    0x00000037u, 0x00000038u, 0x00000037u, 0x00000036u, 0x00000035u, 0x00000034u, 0x00000033u, 0x00000032u,
    0x00040020u, 0x0000003cu, 0x00000007u, 0x00000031u, 0x00040020u, 0x0000003eu, 0x00000007u, 0x00000006u,
    0x0004002bu, 0x0000000cu, 0x00000045u, 0x00000001u, 0x00040020u, 0x00000047u, 0x00000003u, 0x00000007u,
    0x0004003bu, 0x00000047u, 0x00000048u, 0x00000003u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
    0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003bu,
    0x0000000du, 0x0000000eu, 0x00000007u, 0x0005003bu, 0x0000003cu, 0x0000003du, 0x00000007u, 0x00000039u,
    0x0003003eu, 0x00000009u, 0x0000000bu, 0x0003003eu, 0x0000000eu, 0x0000000fu, 0x000200f9u, 0x00000010u,
    0x000200f8u, 0x00000010u, 0x000400f6u, 0x00000012u, 0x00000013u, 0x00000000u, 0x000200f9u, 0x00000014u,
    0x000200f8u, 0x00000014u, 0x0004003du, 0x0000000cu, 0x00000015u, 0x0000000eu, 0x000500b3u, 0x00000017u,
    0x00000018u, 0x00000015u, 0x00000016u, 0x000400fau, 0x00000018u, 0x00000011u, 0x00000012u, 0x000200f8u,
    0x00000011u, 0x0004003du, 0x0000001au, 0x0000001du, 0x0000001cu, 0x00050041u, 0x00000023u, 0x00000024u,
    0x00000020u, 0x00000022u, 0x0004003du, 0x00000006u, 0x00000025u, 0x00000024u, 0x0004003du, 0x0000000cu,
    0x00000026u, 0x0000000eu, 0x0004006fu, 0x00000006u, 0x00000027u, 0x00000026u, 0x00050085u, 0x00000006u,
    0x00000029u, 0x00000027u, 0x00000028u, 0x00050081u, 0x00000006u, 0x0000002au, 0x00000025u, 0x00000029u,
    0x00050041u, 0x00000023u, 0x0000002cu, 0x00000020u, 0x0000002bu, 0x0004003du, 0x00000006u, 0x0000002du,
    0x0000002cu, 0x00050050u, 0x0000001eu, 0x0000002eu, 0x0000002au, 0x0000002du, 0x00050057u, 0x00000007u,
    0x0000002fu, 0x0000001du, 0x0000002eu, 0x0004003du, 0x0000000cu, 0x0000003au, 0x0000000eu, 0x00050080u,
    0x0000000cu, 0x0000003bu, 0x0000003au, 0x00000016u, 0x00050041u, 0x0000003eu, 0x0000003fu, 0x0000003du,
    0x0000003bu, 0x0004003du, 0x00000006u, 0x00000040u, 0x0000003fu, 0x0005008eu, 0x00000007u, 0x00000041u,
    0x0000002fu, 0x00000040u, 0x0004003du, 0x00000007u, 0x00000042u, 0x00000009u, 0x00050081u, 0x00000007u,
    0x00000043u, 0x00000042u, 0x00000041u, 0x0003003eu, 0x00000009u, 0x00000043u, 0x000200f9u, 0x00000013u,
    0x000200f8u, 0x00000013u, 0x0004003du, 0x0000000cu, 0x00000044u, 0x0000000eu, 0x00050080u, 0x0000000cu,
    0x00000046u, 0x00000044u, 0x00000045u, 0x0003003eu, 0x0000000eu, 0x00000046u, 0x000200f9u, 0x00000010u,
    0x000200f8u, 0x00000012u, 0x0004003du, 0x00000007u, 0x00000049u, 0x00000009u, 0x0003003eu, 0x00000048u,
    0x00000049u, 0x000100fdu, 0x00010038u,
};

static const uint32_t kFbFsAddConstSpv[180] = {
    0x07230203u, 0x00010500u, 0x0008000bu, 0x0000001cu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0008000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x00000011u, 0x00000015u,
    0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
    0x6e69616du, 0x00000000u, 0x00030005u, 0x00000009u, 0x00000063u, 0x00040005u, 0x0000000du, 0x78655475u,
    0x00000000u, 0x00030005u, 0x00000011u, 0x00765576u, 0x00040005u, 0x00000015u, 0x6c6f436fu, 0x0000726fu,
    0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000022u, 0x00000000u,
    0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x00000015u, 0x0000001eu, 0x00000000u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u, 0x00000007u, 0x00000007u,
    0x00090019u, 0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u,
    0x00000000u, 0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu,
    0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u,
    0x00040020u, 0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u,
    0x00040020u, 0x00000014u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000014u, 0x00000015u, 0x00000003u,
    0x0004002bu, 0x00000006u, 0x00000017u, 0x3e800000u, 0x0004002bu, 0x00000006u, 0x00000018u, 0x3e000000u,
    0x0004002bu, 0x00000006u, 0x00000019u, 0x00000000u, 0x0007002cu, 0x00000007u, 0x0000001au, 0x00000017u,
    0x00000018u, 0x00000019u, 0x00000019u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
    0x000200f8u, 0x00000005u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000007u, 0x0004003du, 0x0000000bu,
    0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u, 0x00050057u, 0x00000007u,
    0x00000013u, 0x0000000eu, 0x00000012u, 0x0003003eu, 0x00000009u, 0x00000013u, 0x0004003du, 0x00000007u,
    0x00000016u, 0x00000009u, 0x00050081u, 0x00000007u, 0x0000001bu, 0x00000016u, 0x0000001au, 0x0003003eu,
    0x00000015u, 0x0000001bu, 0x000100fdu, 0x00010038u,
};

static const uint32_t kFbFsMrtSpv[220] = {
    0x07230203u, 0x00010500u, 0x0008000bu, 0x00000020u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x000a000fu, 0x00000004u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x0000000du, 0x00000011u,
    0x00000018u, 0x00000019u, 0x00030010u, 0x00000004u, 0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u,
    0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x6c6f436fu, 0x0030726fu,
    0x00040005u, 0x0000000du, 0x78655475u, 0x00000030u, 0x00030005u, 0x00000011u, 0x00765576u, 0x00040005u,
    0x00000018u, 0x6c6f436fu, 0x0031726fu, 0x00040005u, 0x00000019u, 0x78655475u, 0x00000031u, 0x00040047u,
    0x00000009u, 0x0000001eu, 0x00000000u, 0x00040047u, 0x0000000du, 0x00000021u, 0x00000000u, 0x00040047u,
    0x0000000du, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000011u, 0x0000001eu, 0x00000000u, 0x00040047u,
    0x00000018u, 0x0000001eu, 0x00000001u, 0x00040047u, 0x00000019u, 0x00000021u, 0x00000001u, 0x00040047u,
    0x00000019u, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u,
    0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u,
    0x00000008u, 0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u, 0x00090019u,
    0x0000000au, 0x00000006u, 0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u,
    0x0003001bu, 0x0000000bu, 0x0000000au, 0x00040020u, 0x0000000cu, 0x00000000u, 0x0000000bu, 0x0004003bu,
    0x0000000cu, 0x0000000du, 0x00000000u, 0x00040017u, 0x0000000fu, 0x00000006u, 0x00000002u, 0x00040020u,
    0x00000010u, 0x00000001u, 0x0000000fu, 0x0004003bu, 0x00000010u, 0x00000011u, 0x00000001u, 0x0004002bu,
    0x00000006u, 0x00000014u, 0x3e000000u, 0x0004002bu, 0x00000006u, 0x00000015u, 0x00000000u, 0x0007002cu,
    0x00000007u, 0x00000016u, 0x00000014u, 0x00000015u, 0x00000015u, 0x00000015u, 0x0004003bu, 0x00000008u,
    0x00000018u, 0x00000003u, 0x0004003bu, 0x0000000cu, 0x00000019u, 0x00000000u, 0x0004002bu, 0x00000006u,
    0x0000001du, 0x3e800000u, 0x0007002cu, 0x00000007u, 0x0000001eu, 0x00000015u, 0x0000001du, 0x00000015u,
    0x00000015u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x0004003du, 0x0000000bu, 0x0000000eu, 0x0000000du, 0x0004003du, 0x0000000fu, 0x00000012u, 0x00000011u,
    0x00050057u, 0x00000007u, 0x00000013u, 0x0000000eu, 0x00000012u, 0x00050081u, 0x00000007u, 0x00000017u,
    0x00000013u, 0x00000016u, 0x0003003eu, 0x00000009u, 0x00000017u, 0x0004003du, 0x0000000bu, 0x0000001au,
    0x00000019u, 0x0004003du, 0x0000000fu, 0x0000001bu, 0x00000011u, 0x00050057u, 0x00000007u, 0x0000001cu,
    0x0000001au, 0x0000001bu, 0x00050081u, 0x00000007u, 0x0000001fu, 0x0000001cu, 0x0000001eu, 0x0003003eu,
    0x00000018u, 0x0000001fu, 0x000100fdu, 0x00010038u,
};

typedef struct fb_scan_stats {
    uint32_t nans;
    uint32_t infs;
    uint32_t negs;
    uint32_t huge;
    float    min_v;
    float    max_v;
    float    center[4];
} fb_scan_stats_t;

static int fb_scan_f16_tex(const vk_test_env_t *e, uint32_t vtex, uint32_t w, uint32_t h,
                           fb_scan_stats_t *out) {
    bs_mem_zero(e->mem, out, sizeof(*out));
    out->min_v =  1e30f;
    out->max_v = -1e30f;
    bs_tex_id tid = e->vk->resolve_tex_id(e->vk->ctx, vtex);
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    uint32_t total = w * h * 8u;
    uint16_t *rb = (uint16_t *)bs_mem_host_calloc(e->mem, 1u, total);
    if (!rb) return 0;
    int ok = (fvt.readback_texture(bs_core_get_cmd_lane(e->core), tid, 0u, vtex, 0u,
                                   w, h, w * 8u, rb, total) == BS_CORE_OK);
    if (ok) {
        for (uint32_t i = 0u; i < w * h * 4u; i++) {
            float v = vk_test_fp16_to_f32(rb[i]);
            if (isnan(v))      out->nans++;
            else if (isinf(v)) out->infs++;
            else {
                if (v < out->min_v) out->min_v = v;
                if (v > out->max_v) out->max_v = v;
                if (v < -0.001f)    out->negs++;
                if (v >  1.05f)     out->huge++;
            }
        }
        const uint16_t *cp = rb + ((h / 2u) * w + (w / 2u)) * 4u;
        for (uint32_t c = 0u; c < 4u; c++) out->center[c] = vk_test_fp16_to_f32(cp[c]);
    }
    bs_mem_host_free(e->mem, rb);
    return ok;
}

static void fb_create_dsl_pl_2b(vk_test_env_t *e, uint32_t id) {
    struct { vk_wire_dsl_hdr_t h; vk_wire_dsl_decl_t d[2]; } dsl;
    bs_mem_zero(e->mem, &dsl, sizeof(dsl));
    dsl.h.dsl_id = id; dsl.h.decl_count = 2u;
    for (uint32_t i = 0u; i < 2u; i++) {
        dsl.d[i].binding = i; dsl.d[i].desc_type = 1u; /* COMBINED_IMAGE_SAMPLER */
        dsl.d[i].count = 1u;  dsl.d[i].stage_flags = 0x10u; /* FRAGMENT */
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

static void fb_create_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                          uint32_t vs_mod, uint32_t fs_mod, uint32_t color_cnt) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.pl_id = pl_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = (uint8_t)color_cnt;
    gp.has_blend = 1u; gp.blend_att_count = (uint8_t)color_cnt;
    for (uint32_t i = 0u; i < color_cnt; i++) {
        gp.dyn_color_formats[i] = FB_FMT_RGBA16F;
        gp.blend_atts[i].color_write_mask = 0xFu;
    }
    vk_test_create_gfx_pso_desc(e, &gp);
}

static void fb_emit_push_desc_img(vk_cb_t *cb, uint32_t pl_id, uint32_t tex_slot, uint32_t smp_slot) {
    struct {
        vk_cmd_push_desc_host_t h;
        vk_ds_write_ent_t       ent;
    } pkt;
    bs_mem_zero(cb->mem, &pkt, sizeof(pkt));
    pkt.h.h.op       = VK_CMD_PUSH_DESC_HOST;
    pkt.h.h.size     = (uint16_t)sizeof(pkt);
    pkt.h.pl_id      = pl_id;
    pkt.h.set_idx    = 0u;
    pkt.h.write_count = 1u;
    pkt.h.bind_point = 0u;
    pkt.ent.binding   = 0u;
    pkt.ent.desc_type = 1u; /* COMBINED_IMAGE_SAMPLER */
    pkt.ent.slot      = tex_slot;
    pkt.ent.gen       = 1u;
    pkt.ent.smp_slot  = smp_slot;
    pkt.ent.smp_gen   = 1u;
    pkt.ent.flags     = VK_DS_WRITE_FLAG_HAS_SAMPLER;
    vk_cb_emit(cb, &pkt, (uint32_t)sizeof(pkt));
}

static int fb_near(float a, float b, float eps) { return fabsf(a - b) <= eps; }

/* T1: Black Mesa exact P25 -> P26 reproduction (160x90 RGBA16Float 13-tap H-Gaussian self-sample) */
static int test_t1_black_mesa_160x90_blur13_gpu(vk_test_env_t *e) {
    const uint32_t W = 160u, H = 90u;
    vk_test_create_img(e, 100u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_alloc_ds(e, 10u, 1u);
    vk_test_write_ds_img(e, 10u, 0u, 0u, 1u, 100u, 1u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    uint32_t nan_frames = 0u, neg_frames = 0u, huge_frames = 0u;
    uint32_t total_nans = 0u, total_negs = 0u, total_huge = 0u;
    float worst_min = 1e30f, worst_max = -1e30f;
    fb_scan_stats_t last_st;
    bs_mem_zero(e->mem, &last_st, sizeof(last_st));

    for (uint32_t f = 0u; f < 40u; f++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        /* Pass 1 (P25 equivalent): write clean smooth gradient [0.05..0.70] into tex 100 */
        const float zero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 100u, FB_FMT_RGBA16F, W, H, zero);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        vk_cb_barrier(&cb, 0u, 0x0400ull, 0x0080ull, 0x0100ull, 0x0020ull, 0u, (const uint32_t[]){ 100u }, 1u);

        /* Pass 2 (P26 equivalent): 13-tap horizontal Gaussian blur self-sampling tex 100 */
        vk_cb_begin_dyn_load(&cb, 100u, FB_FMT_RGBA16F, W, H);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 2u, 0u);
        vk_cb_bind_ds(&cb, 0u, 10u, 1u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);

        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 1u);

        if (!fb_scan_f16_tex(e, 100u, W, H, &last_st)) return 1;
        if (last_st.nans > 0u || last_st.infs > 0u) { nan_frames++; total_nans += last_st.nans + last_st.infs; }
        if (last_st.negs > 0u) { neg_frames++; total_negs += last_st.negs; }
        if (last_st.huge > 0u) { huge_frames++; total_huge += last_st.huge; }
        if (last_st.min_v < worst_min) worst_min = last_st.min_v;
        if (last_st.max_v > worst_max) worst_max = last_st.max_v;
    }

    int center_ok = last_st.center[0] >= 0.05f && last_st.center[0] <= 0.70f &&
                    last_st.center[1] >= 0.05f && last_st.center[1] <= 0.70f &&
                    last_st.center[2] >= 0.05f && last_st.center[2] <= 0.70f &&
                    fb_near(last_st.center[3], 1.000f, 0.02f);
    int ok = !cb.overflow && nan_frames == 0u && neg_frames == 0u && huge_frames == 0u && center_ok;
    if (!ok) {
        fprintf(stderr,
                "[FAIL] T1_BLACK_MESA_160X90_BLUR13_GPU: nanF=%u(tot=%u) negF=%u(tot=%u) hugeF=%u(tot=%u) "
                "range=[%.3f..%.3f] center=(%.3f,%.3f,%.3f,%.3f)\n",
                nan_frames, total_nans, neg_frames, total_negs, huge_frames, total_huge,
                worst_min, worst_max,
                last_st.center[0], last_st.center[1], last_st.center[2], last_st.center[3]);
    } else {
        printf("[PASS] T1_BLACK_MESA_160X90_BLUR13_GPU: 40/40 frames 0 NaN/neg/huge range=[%.3f..%.3f] center=(%.3f,%.3f,%.3f,%.3f)\n",
               worst_min, worst_max,
               last_st.center[0], last_st.center[1], last_st.center[2], last_st.center[3]);
    }
    return ok ? 0 : 1;
}

/* T2: LOAD_CLEAR on self-sampled fullscreen color attachment must NOT be elided */
static int test_t2_color_feedback_load_clear_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 101u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_alloc_ds(e, 11u, 1u);
    vk_test_write_ds_img(e, 11u, 0u, 0u, 1u, 101u, 1u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float stale_red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 101u, FB_FMT_RGBA16F, W, H, stale_red);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 5u, 0u); /* kVkTestFsGreenSpv: fills (0,1,0,1) so pass 1 is not clear-only */
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);
    vk_cb_barrier(&cb, 0u, 0x0400ull, 0x0480ull, 0x0100ull, 0x01A0ull, 0u, (const uint32_t[]){ 101u }, 1u);

    const float clr_val[4] = { 0.25f, 0.50f, 0.125f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 101u, FB_FMT_RGBA16F, W, H, clr_val);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 3u, 0u); /* kFbFsAddConstSpv: + (0.25, 0.125, 0, 0) */
    vk_cb_bind_ds(&cb, 0u, 11u, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    float px[4] = {0};
    int ok = !cb.overflow && vk_test_read_pixel_f16(e, 101u, W, H, 16u, 16u, px) &&
             fb_near(px[0], 0.500f, 0.01f) && fb_near(px[1], 0.625f, 0.01f) &&
             fb_near(px[2], 0.125f, 0.01f) && fb_near(px[3], 1.000f, 0.01f);
    if (!ok) {
        fprintf(stderr, "[FAIL] T2_COLOR_FEEDBACK_LOAD_CLEAR_GPU: px=(%.3f,%.3f,%.3f,%.3f) exp=(0.500,0.625,0.125,1.000)\n",
                px[0], px[1], px[2], px[3]);
    } else {
        printf("[PASS] T2_COLOR_FEEDBACK_LOAD_CLEAR_GPU: cleared->sampled+add=(%.3f,%.3f,%.3f,%.3f)\n",
               px[0], px[1], px[2], px[3]);
    }
    return ok ? 0 : 1;
}

/* T3: Multi-draw color feedback inside ONE pass separated by in-pass pipeline barriers */
static int test_t3_color_feedback_inpass_barrier_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 102u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_alloc_ds(e, 12u, 1u);
    vk_test_write_ds_img(e, 12u, 0u, 0u, 1u, 102u, 1u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float zero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 102u, FB_FMT_RGBA16F, W, H, zero);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 3u, 0u);
    vk_cb_bind_ds(&cb, 0u, 12u, 1u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_barrier(&cb, 0u, 0x0400ull, 0x0080ull, 0x0100ull, 0x0020ull, 1u, NULL, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_barrier(&cb, 0u, 0x0400ull, 0x0080ull, 0x0100ull, 0x0020ull, 1u, NULL, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    float px[4] = {0};
    int ok = !cb.overflow && vk_test_read_pixel_f16(e, 102u, W, H, 16u, 16u, px) &&
             fb_near(px[0], 0.750f, 0.01f) && fb_near(px[1], 0.375f, 0.01f) &&
             fb_near(px[2], 0.000f, 0.01f) && fb_near(px[3], 1.000f, 0.01f);
    if (!ok) {
        fprintf(stderr, "[FAIL] T3_COLOR_FEEDBACK_INPASS_BARRIER_GPU: px=(%.3f,%.3f,%.3f,%.3f) exp=(0.750,0.375,0.000,1.000)\n",
                px[0], px[1], px[2], px[3]);
    } else {
        printf("[PASS] T3_COLOR_FEEDBACK_INPASS_BARRIER_GPU: 3 draws + 2 barriers=(%.3f,%.3f,%.3f,%.3f)\n",
               px[0], px[1], px[2], px[3]);
    }
    return ok ? 0 : 1;
}

/* T4: Simultaneous MRT color feedback across both colorAttachments[0] and colorAttachments[1] */
static int test_t4_color_feedback_mrt_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 103u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 104u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_alloc_ds(e, 13u, 2u);
    vk_test_write_ds_img(e, 13u, 0u, 0u, 1u, 103u, 1u);
    vk_test_write_ds_img(e, 13u, 1u, 0u, 1u, 104u, 1u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_wire_dyn_att_t atts[2];
    atts[0] = vk_test_dyn_att(103u, FB_FMT_RGBA16F, W, H, 1u, 0u);
    atts[1] = vk_test_dyn_att(104u, FB_FMT_RGBA16F, W, H, 1u, 0u);
    const float c0[4] = { 0.25f, 0.125f, 0.0f, 1.0f };
    const float c1[4] = { 0.125f, 0.25f, 0.0f, 1.0f };
    bs_mem_copy(e->mem, atts[0].clear_u, sizeof(atts[0].clear_u), c0, 16u);
    bs_mem_copy(e->mem, atts[1].clear_u, sizeof(atts[1].clear_u), c1, 16u);
    vk_cb_begin_dyn(&cb, W, H, 2u, 0u, 0u, atts);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 4u, 0u); /* kFbFsMrtSpv: +0.125 R on att0, +0.25 G on att1 */
    vk_cb_bind_ds(&cb, 0u, 13u, 2u, 0u);
    vk_cb_draw(&cb, 3u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    float p0[4] = {0}, p1[4] = {0};
    int ok = !cb.overflow &&
             vk_test_read_pixel_f16(e, 103u, W, H, 16u, 16u, p0) &&
             vk_test_read_pixel_f16(e, 104u, W, H, 16u, 16u, p1) &&
             fb_near(p0[0], 0.375f, 0.01f) && fb_near(p0[1], 0.125f, 0.01f) &&
             fb_near(p1[0], 0.125f, 0.01f) && fb_near(p1[1], 0.500f, 0.01f);
    if (!ok) {
        fprintf(stderr, "[FAIL] T4_COLOR_FEEDBACK_MRT_GPU: att0=(%.3f,%.3f) att1=(%.3f,%.3f)\n",
                p0[0], p0[1], p1[0], p1[1]);
    } else {
        printf("[PASS] T4_COLOR_FEEDBACK_MRT_GPU: att0=(%.3f,%.3f) att1=(%.3f,%.3f)\n",
               p0[0], p0[1], p1[0], p1[1]);
    }
    return ok ? 0 : 1;
}

/* T5: In-pass push-descriptor color feedback (VK_CMD_PUSH_DESC_HOST, 160x90 RGBA16Float blur) */
static int test_t5_color_feedback_push_desc_gpu(vk_test_env_t *e) {
    const uint32_t W = 160u, H = 90u;
    vk_test_create_img(e, 105u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    uint32_t bad_frames = 0u;
    fb_scan_stats_t st;
    bs_mem_zero(e->mem, &st, sizeof(st));

    for (uint32_t f = 0u; f < 20u; f++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        const float zero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        vk_cb_begin_dyn_clear(&cb, 105u, FB_FMT_RGBA16F, W, H, zero);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 1u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);
        vk_cb_barrier(&cb, 0u, 0x0400ull, 0x0080ull, 0x0100ull, 0x0020ull, 0u, (const uint32_t[]){ 105u }, 1u);

        vk_cb_begin_dyn_load(&cb, 105u, FB_FMT_RGBA16F, W, H);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 2u, 0u);
        fb_emit_push_desc_img(&cb, 1u, 105u, 1u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);

        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 1u);
        if (!fb_scan_f16_tex(e, 105u, W, H, &st)) return 1;
        if (st.nans > 0u || st.infs > 0u || st.negs > 0u || st.huge > 0u) bad_frames++;
    }

    int ok = !cb.overflow && bad_frames == 0u &&
             st.center[0] >= 0.05f && st.center[0] <= 0.70f && fb_near(st.center[3], 1.000f, 0.02f);
    if (!ok) {
        fprintf(stderr, "[FAIL] T5_COLOR_FEEDBACK_PUSH_DESC_GPU: badF=%u center=(%.3f,%.3f,%.3f)\n",
                bad_frames, st.center[0], st.center[1], st.center[2]);
    } else {
        printf("[PASS] T5_COLOR_FEEDBACK_PUSH_DESC_GPU: 20/20 frames 0 NaN/neg/huge center=(%.3f,%.3f,%.3f)\n",
               st.center[0], st.center[1], st.center[2]);
    }
    return ok ? 0 : 1;
}

static void fb_create_depth_pso(vk_test_env_t *e, uint32_t pso_id, uint32_t pl_id,
                                uint32_t vs_mod, uint32_t fs_mod,
                                uint32_t depth_write, uint32_t depth_op) {
    vk_wire_gfx_pipe_desc_t gp;
    bs_mem_zero(e->mem, &gp, sizeof(gp));
    gp.vgpso_id = pso_id; gp.pl_id = pl_id; gp.vs_mod_id = vs_mod; gp.fs_mod_id = fs_mod;
    gp.topology = 3u; gp.sample_count = 1u; gp.dyn_state_mask = 3u;
    gp.has_ds = 1u; gp.depth_test_enable = 1u;
    gp.depth_write_enable = depth_write; gp.depth_compare_op = depth_op;
    gp.has_dyn_ren = 1u; gp.dyn_color_count = 1u; gp.dyn_color_formats[0] = FB_FMT_RGBA16F;
    gp.has_blend = 1u; gp.blend_att_count = 1u; gp.blend_atts[0].color_write_mask = 0xFu;
    vk_test_create_gfx_pso_desc(e, &gp);
}

static void fb_emit_qop(vk_cb_t *cb, uint32_t op, uint32_t qp_id, uint32_t first, uint32_t count) {
    vk_cmd_query_op_t q;
    bs_mem_zero(cb->mem, &q, sizeof(q));
    q.h.op = VK_CMD_QUERY_OP; q.h.size = (uint16_t)sizeof(q);
    q.op = op; q.qp_id = qp_id; q.first = first; q.count = count;
    vk_cb_emit(cb, &q, (uint32_t)sizeof(q));
}

static void fb_emit_exec_sec(vk_cb_t *cb, uint32_t cb_id) {
    vk_cmd_exec_secondary_t es;
    bs_mem_zero(cb->mem, &es, sizeof(es));
    es.h.op = VK_CMD_EXEC_SECONDARY; es.h.size = (uint16_t)sizeof(es); es.cb_id = cb_id;
    vk_cb_emit(cb, &es, (uint32_t)sizeof(es));
}

static void fb_emit_clear_att_cd(vk_cb_t *cb, uint32_t w, uint32_t h, float depth_val) {
    vk_cmd_clear_att_t ca;
    bs_mem_zero(cb->mem, &ca, sizeof(ca));
    ca.h.op = VK_CMD_CLEAR_ATT; ca.h.size = (uint16_t)sizeof(ca);
    ca.aspect_mask = 3u; /* color + depth */
    ca.layer_count = 1u; ca.rect_w = w; ca.rect_h = h;
    ca.rgba[3] = 1.0f; ca.depth = depth_val;
    vk_cb_emit(cb, &ca, (uint32_t)sizeof(ca));
}

static void fb_begin_cd_pass(vk_cb_t *cb, uint32_t cslot, uint32_t dslot,
                             uint32_t w, uint32_t h, int clear_c, int clear_d) {
    vk_wire_dyn_att_t atts[2];
    atts[0] = vk_test_dyn_att(cslot, FB_FMT_RGBA16F, w, h, clear_c ? 1u : 0u, 0u);
    atts[1] = vk_test_dyn_att(dslot, 126u /* VK_FORMAT_D32_SFLOAT */, w, h, clear_d ? 1u : 0u, 0u);
    float dclr = 1.0f;
    bs_mem_copy(cb->mem, atts[1].clear_u, sizeof(dclr), &dclr, sizeof(dclr));
    vk_cb_begin_dyn(cb, w, h, 1u, 1u, 0u, atts);
}

static void fb_qp_ctrl(vk_test_env_t *e, uint32_t op, uint32_t qp_id, uint32_t first, uint32_t count) {
    vk_query_ctrl_pkt_t qc = { op, qp_id, 0u, first, count, 0u };
    e->vk->exec_op(e->vk->ctx, VK_KIND_QUERY_CTRL, &qc, (uint32_t)sizeof(qc), NULL, 0u, NULL);
}

static int fb_read_query_u64(vk_test_env_t *e, uint32_t qp_id, uint32_t first,
                             uint32_t count, uint64_t *out_vals) {
    uint32_t hdr_sz = 64u, out_bytes = count * 8u, total = hdr_sz + out_bytes;
    uint32_t off = (e->uma_cursor + 63u) & ~63u;
    if (off + total > e->uma_bytes) off = 262144u;
    e->uma_cursor = off + total;

    vk_ask_query_results_in_t in;
    bs_mem_zero(e->mem, &in, sizeof(in));
    in.qp_id = qp_id; in.first = first; in.count = count;
    in.flags = 1u | 2u; /* 64_BIT | WAIT_BIT */
    in.stride = 8ull; in.data_size = out_bytes;
    bs_mem_copy(e->mem, e->uma + off, sizeof(in), &in, sizeof(in));
    bs_mem_fill(e->mem, e->uma + off + hdr_sz, 0xCCu, out_bytes);

    vk_ask_pkt_t ask;
    bs_mem_zero(e->mem, &ask, sizeof(ask));
    ask.qid = 200u + first; ask.query_type = VK_ASK_QUERY_RESULTS;
    ask.arg1 = hdr_sz; ask.bulk_ref.offset = off; ask.bulk_ref.length = total;
    vk_ans_cache_pkt_t ans;
    bs_mem_zero(e->mem, &ans, sizeof(ans));
    uint32_t ol = 0u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &ol);
    bs_mem_copy(e->mem, out_vals, out_bytes, e->uma + off + hdr_sz, out_bytes);
    return (ans.status == 0u) ? 1 : 0;
}

static uint32_t fb_alloc_sec_cb(vk_test_env_t *e) {
    vk_ask_pkt_t ask;
    bs_mem_zero(e->mem, &ask, sizeof(ask));
    ask.qid = 77u; ask.query_type = VK_ASK_ALLOC_ID; ask.arg0 = VK_ALLOC_ID_CMDBUF; ask.arg1 = 1u;
    vk_ans_cache_pkt_t ans;
    bs_mem_zero(e->mem, &ans, sizeof(ans));
    uint32_t ol = 0u;
    e->vk->exec_op(e->vk->ctx, VK_KIND_ASK, &ask, (uint32_t)sizeof(ask), &ans, (uint32_t)sizeof(ans), &ol);
    return ans.entry_count;
}

static void fb_upload_sec_cb(vk_test_env_t *e, uint32_t cb_id, const uint8_t *bytes, uint32_t len) {
    uint32_t off = vk_test_uma_stage(e, bytes, len);
    vk_cmdbuf_ctrl_pkt_t cp;
    bs_mem_zero(e->mem, &cp, sizeof(cp));
    cp.op = VK_CMDBUF_CTRL_UPLOAD_CHUNK; cp.cb_id = cb_id; cp.flags = 1u;
    cp.cmd_bytes = len; cp.cmd_ref.offset = off; cp.cmd_ref.length = len;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CMDBUF_CTRL, &cp, (uint32_t)sizeof(cp), NULL, 0u, NULL);
}

static void fb_free_sec_cb(vk_test_env_t *e, uint32_t cb_id) {
    vk_cmdbuf_ctrl_pkt_t cp;
    bs_mem_zero(e->mem, &cp, sizeof(cp));
    cp.op = VK_CMDBUF_CTRL_FREE; cp.cb_id = cb_id;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CMDBUF_CTRL, &cp, (uint32_t)sizeof(cp), NULL, 0u, NULL);
}

/* T6: Same-frame uncommitted + cross-frame in-flight VK_QUERY_CTRL_HOST_RESET
 *     followed by occluded draw and 0-draw suspended query must return exact 0. */
static int test_t6_occ_host_reset_inflight_and_0draw_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u, qp_id = 1u;
    vk_test_create_img(e, 106u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 120u, W, H, 126u /* D32_SFLOAT */, VK_WIRE_IMG_USAGE_DEPTH_ATT);
    fb_qp_ctrl(e, VK_QUERY_CTRL_CREATE, qp_id, 0u, 8u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_id, 0u, 8u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    /* Case A: uncommitted same-frame HOST_RESET on q0 (occluded) & q1 (0-draw suspended) */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 106u, 120u, W, H, 1, 1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 7u, 0u); /* pso_vis: depth=ALWAYS, write=1 (z=0.0 -> 1024 px) */
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_id, 0u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_id, 0u, 1u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_id, 1u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_id, 1u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);

    /* Host-reset q0 and q1 while Pass 1 is still uncommitted on the GPU encoder! */
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_id, 0u, 2u);

    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 106u, 120u, W, H, 0, 0);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 8u, 0u); /* pso_occ: depth=LESS, write=0 (z=0.0 < 0.0 -> 0 px) */
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_id, 0u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_id, 0u, 1u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_id, 1u, 1u); /* 0-draw suspended query */
    fb_emit_qop(&cb, VK_QOP_END, qp_id, 1u, 1u);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint64_t res_a[2] = { 999ull, 999ull };
    int ok_a = fb_read_query_u64(e, qp_id, 0u, 2u, res_a) && res_a[0] == 0ull && res_a[1] == 0ull;

    /* Case B: 20 cross-frame pipelined in-flight HOST_RESETs without wait_idle */
    uint32_t leaks = 0u;
    uint64_t max_leak = 0ull;
    for (uint32_t it = 0u; it < 20u; it++) {
        fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_id, 2u, 1u);
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        fb_begin_cd_pass(&cb, 106u, 120u, W, H, 1, 1);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 7u, 0u);
        fb_emit_qop(&cb, VK_QOP_BEGIN, qp_id, 2u, 1u);
        vk_cb_draw(&cb, 3u, 1u);
        fb_emit_qop(&cb, VK_QOP_END, qp_id, 2u, 1u);
        vk_cb_end_rp(&cb);
        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 0u); /* pipelined: GPU still executing q2 */

        fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_id, 2u, 1u);

        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
        fb_begin_cd_pass(&cb, 106u, 120u, W, H, 0, 0);
        vk_cb_set_vp_sc(&cb, W, H);
        vk_cb_bind_pipe(&cb, 8u, 0u);
        fb_emit_qop(&cb, VK_QOP_BEGIN, qp_id, 2u, 1u);
        vk_cb_draw(&cb, 3u, 1u);
        fb_emit_qop(&cb, VK_QOP_END, qp_id, 2u, 1u);
        vk_cb_end_rp(&cb);
        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 1u);

        uint64_t q2 = 999ull;
        if (!fb_read_query_u64(e, qp_id, 2u, 1u, &q2) || q2 != 0ull) {
            leaks++;
            if (q2 > max_leak) max_leak = q2;
        }
    }
    fb_qp_ctrl(e, VK_QUERY_CTRL_DESTROY, qp_id, 0u, 0u);

    int ok = !cb.overflow && ok_a && leaks == 0u;
    if (!ok) {
        fprintf(stderr, "[FAIL] T6_OCC_HOST_RESET_INFLIGHT_AND_0DRAW_GPU: q0=%llu q1=%llu leaks=%u/20 max=%llu\n",
                (unsigned long long)res_a[0], (unsigned long long)res_a[1], leaks, (unsigned long long)max_leak);
    } else {
        printf("[PASS] T6_OCC_HOST_RESET_INFLIGHT_AND_0DRAW_GPU: same-frame(occ=0, 0draw=0) + 20/20 pipelined leaks=0\n");
    }
    return ok ? 0 : 1;
}

/* T7: EXEC_SECONDARY rebinding set=0 away from prior pass's target must avoid
 *     false-positive fb_stage AND coalesce identical non-occ secondary-CB passes. */
static int test_t7_secondary_cb_prescan_no_false_fb_and_coalesce_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 107u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 108u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_alloc_ds(e, 14u, 1u);
    vk_test_alloc_ds(e, 15u, 1u);
    vk_test_write_ds_img(e, 14u, 0u, 0u, 1u, 107u, 1u); /* target tex */
    vk_test_write_ds_img(e, 15u, 0u, 0u, 1u, 108u, 1u); /* non-target source tex */

    uint32_t sec_id = fb_alloc_sec_cb(e);
    uint8_t sbuf[512], cbuf[2048];
    vk_cb_t scb, cb;
    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 6u, 0u); /* kVkTestFsSampleTex0Spv */
    vk_cb_bind_ds(&scb, 0u, 15u, 1u, 0u); /* overrides stale set=0 -> samples 108u */
    vk_cb_draw(&scb, 3u, 1u);
    fb_upload_sec_cb(e, sec_id, scb.buf, scb.len);

    /* Warm up both 107u and 108u as private textures and leave ds=14 (107u) bound on set=0 */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    const float src_clr[4] = { 0.25f, 0.50f, 0.75f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 108u, FB_FMT_RGBA16F, W, H, src_clr);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 3u, 0u);
    vk_cb_bind_ds(&cb, 0u, 14u, 1u, 0u); /* leaves 107u bound in set=0 */
    vk_cb_end_rp(&cb);
    const float zclr[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_begin_dyn_clear(&cb, 107u, FB_FMT_RGBA16F, W, H, zclr);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    p_vk_rg_stats_t rg0, rg1;
    bs_core_cmd_stats_t cs0, cs1;
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    e->vk->get_rg_stats(e->vk->ctx, &rg0);
    fvt.cmd_get_stats(bs_core_get_cmd_lane(e->core), &cs0);

    /* Pass 2 + Pass 3: two consecutive EXEC_SECONDARY passes on 107u with stale ds=14 in set=0 */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_load(&cb, 107u, FB_FMT_RGBA16F, W, H);
    fb_emit_exec_sec(&cb, sec_id);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_load(&cb, 107u, FB_FMT_RGBA16F, W, H);
    fb_emit_exec_sec(&cb, sec_id);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    e->vk->get_rg_stats(e->vk->ctx, &rg1);
    fvt.cmd_get_stats(bs_core_get_cmd_lane(e->core), &cs1);
    fb_free_sec_cb(e, sec_id);

    float px[4] = { 0 };
    uint64_t d_coal = rg1.deferred_coalesced - rg0.deferred_coalesced;
    uint64_t d_open = cs1.passes_opened - cs0.passes_opened;
    int px_ok = vk_test_read_pixel_f16(e, 107u, W, H, 16u, 16u, px) &&
                fb_near(px[0], 0.25f, 0.01f) && fb_near(px[1], 0.50f, 0.01f) &&
                fb_near(px[2], 0.75f, 0.01f) && fb_near(px[3], 1.00f, 0.01f);
    int ok = !cb.overflow && !scb.overflow && sec_id != 0u && px_ok && d_coal >= 1ull && d_open == 1ull;
    if (!ok) {
        fprintf(stderr, "[FAIL] T7_SECONDARY_CB_PRESCAN_COALESCE_GPU: px=(%.3f,%.3f,%.3f,%.3f) d_coal=%llu d_open=%llu\n",
                px[0], px[1], px[2], px[3], (unsigned long long)d_coal, (unsigned long long)d_open);
    } else {
        printf("[PASS] T7_SECONDARY_CB_PRESCAN_COALESCE_GPU: 2 EXEC_SECONDARY passes -> 1 Metal pass (d_coal=%llu) px=(%.2f,%.2f,%.2f)\n",
               (unsigned long long)d_coal, px[0], px[1], px[2]);
    }
    return ok ? 0 : 1;
}

/* T8: Consecutive EXEC_SECONDARY occlusion passes reuse query slot cleanly without coalescing,
 *     and mid-pass CLEAR_ATT split reopen preserves visibilityResultBuffer. */
static int test_t8_secondary_cb_occ_no_coalesce_and_split_vis_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u, qp_id = 2u;
    vk_test_create_img(e, 109u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 121u, W, H, 126u /* D32_SFLOAT */, VK_WIRE_IMG_USAGE_DEPTH_ATT);
    fb_qp_ctrl(e, VK_QUERY_CTRL_CREATE, qp_id, 0u, 4u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_id, 0u, 4u);

    uint32_t sec_vis = fb_alloc_sec_cb(e);
    uint32_t sec_occ = fb_alloc_sec_cb(e);
    uint32_t sec_clr = fb_alloc_sec_cb(e);
    uint8_t sbuf[512], cbuf[2048];
    vk_cb_t scb, cb;

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 7u, 0u);
    fb_emit_qop(&scb, VK_QOP_BEGIN, qp_id, 0u, 1u);
    vk_cb_draw(&scb, 3u, 1u);
    fb_emit_qop(&scb, VK_QOP_END, qp_id, 0u, 1u);
    fb_upload_sec_cb(e, sec_vis, scb.buf, scb.len);

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 8u, 0u);
    fb_emit_qop(&scb, VK_QOP_BEGIN, qp_id, 0u, 1u);
    vk_cb_draw(&scb, 3u, 1u);
    fb_emit_qop(&scb, VK_QOP_END, qp_id, 0u, 1u);
    fb_upload_sec_cb(e, sec_occ, scb.buf, scb.len);

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    fb_emit_clear_att_cd(&scb, W, H, 1.0f);
    vk_cb_bind_pipe(&scb, 7u, 0u);
    fb_emit_qop(&scb, VK_QOP_BEGIN, qp_id, 1u, 1u);
    vk_cb_draw(&scb, 3u, 1u);
    fb_emit_qop(&scb, VK_QOP_END, qp_id, 1u, 1u);
    fb_upload_sec_cb(e, sec_clr, scb.buf, scb.len);

    /* Subtest A: Pass 1 (vis q0) -> HOST_RESET(q0) -> Pass 2 (occ q0) on same attachments */
    bs_forge_frame_contract_v1_t fvt;
    (void)bs_forge_frame_resolve_v1(&fvt);
    bs_core_cmd_stats_t cs0, cs1;
    fvt.cmd_get_stats(bs_core_get_cmd_lane(e->core), &cs0);

    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 109u, 121u, W, H, 1, 1);
    fb_emit_exec_sec(&cb, sec_vis);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);

    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_id, 0u, 1u);

    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 109u, 121u, W, H, 0, 0);
    fb_emit_exec_sec(&cb, sec_occ);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);
    fvt.cmd_get_stats(bs_core_get_cmd_lane(e->core), &cs1);

    uint64_t q0 = 999ull;
    int ok_a = fb_read_query_u64(e, qp_id, 0u, 1u, &q0) && q0 == 0ull &&
               (cs1.passes_opened - cs0.passes_opened) >= 2ull &&
               (cs1.passes_coalesced == cs0.passes_coalesced);

    /* Subtest B: CLEAR_ATT split reopen inside EXEC_SECONDARY preserves vis buffer */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 109u, 121u, W, H, 0, 0);
    fb_emit_exec_sec(&cb, sec_clr);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint64_t q1 = 0ull;
    int ok_b = fb_read_query_u64(e, qp_id, 1u, 1u, &q1) && q1 == (uint64_t)(W * H);

    fb_free_sec_cb(e, sec_vis);
    fb_free_sec_cb(e, sec_occ);
    fb_free_sec_cb(e, sec_clr);
    fb_qp_ctrl(e, VK_QUERY_CTRL_DESTROY, qp_id, 0u, 0u);

    int ok = !cb.overflow && ok_a && ok_b;
    if (!ok) {
        fprintf(stderr, "[FAIL] T8_SECONDARY_CB_OCC_SPLIT_VIS_GPU: q0=%llu (exp 0) q1=%llu (exp %u) d_open=%llu d_coal=%llu\n",
                (unsigned long long)q0, (unsigned long long)q1, W * H,
                (unsigned long long)(cs1.passes_opened - cs0.passes_opened),
                (unsigned long long)(cs1.passes_coalesced - cs0.passes_coalesced));
    } else {
        printf("[PASS] T8_SECONDARY_CB_OCC_SPLIT_VIS_GPU: 2 occ passes no-coalesce q0=0, CLEAR_ATT split q1=%llu\n",
               (unsigned long long)q1);
    }
    return ok ? 0 : 1;
}

static void fb_create_img_view(vk_test_env_t *e, uint32_t view_slot, uint32_t src_slot,
                               uint32_t vk_fmt, uint32_t aspect_mask) {
    vk_create_img_view_pkt_t vp;
    bs_mem_zero(e->mem, &vp, sizeof(vp));
    vp.slot = view_slot; vp.gen = 1u; vp.src_slot = src_slot; vp.src_gen = 1u;
    vp.pixel_format = vk_fmt; vp.tex_type = 1u; /* 2D */
    vp.mip_count = 1u; vp.layer_count = 1u; vp.reserved = aspect_mask;
    e->vk->exec_op(e->vk->ctx, VK_KIND_CREATE_IMG_VIEW, &vp, (uint32_t)sizeof(vp), NULL, 0u, NULL);
    vk_test_track_img(e, view_slot);
}

/* T9 (TrashDay regression): Secondary-CB color & depth reads via image view before a later
 *     primary-CB LOAD_CLEAR must prevent false c0_dead / d_dead store elision (cs=0 / ds=0). */
static int test_t9_trashday_secondary_cb_liveness_store_elision_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    vk_test_create_img(e, 110u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 111u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 113u, W, H, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, 122u, W, H, 126u /* D32_SFLOAT */,
                       VK_WIRE_IMG_USAGE_DEPTH_ATT | VK_WIRE_IMG_USAGE_SAMPLED);
    fb_create_img_view(e, 112u, 110u, FB_FMT_RGBA16F, 1u /* COLOR */);
    fb_create_img_view(e, 123u, 122u, 126u, 2u /* DEPTH */);

    vk_test_alloc_ds(e, 16u, 1u);
    vk_test_alloc_ds(e, 17u, 1u);
    vk_test_write_ds_img(e, 16u, 0u, 0u, 1u, 112u, 1u);
    vk_test_write_ds_img(e, 17u, 0u, 0u, 1u, 123u, 1u);

    uint32_t sec_world = fb_alloc_sec_cb(e), sec_sample_c = fb_alloc_sec_cb(e);
    uint32_t sec_depth = fb_alloc_sec_cb(e), sec_sample_d = fb_alloc_sec_cb(e);
    uint8_t sbuf[512], cbuf[4096];
    vk_cb_t scb, cb;

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 5u, 0u); /* green (0,1,0,1) */
    vk_cb_draw(&scb, 3u, 1u);
    fb_upload_sec_cb(e, sec_world, scb.buf, scb.len);

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 6u, 0u); /* sample tex0 */
    vk_cb_bind_ds(&scb, 0u, 16u, 1u, 0u);
    vk_cb_draw(&scb, 3u, 1u);
    fb_upload_sec_cb(e, sec_sample_c, scb.buf, scb.len);

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 7u, 0u); /* depth=ALWAYS write z=0.0 */
    vk_cb_draw(&scb, 3u, 1u);
    fb_upload_sec_cb(e, sec_depth, scb.buf, scb.len);

    vk_cb_init(&scb, e->mem, sbuf, (uint32_t)sizeof(sbuf));
    vk_cb_set_vp_sc(&scb, W, H);
    vk_cb_bind_pipe(&scb, 6u, 0u); /* sample depth view 123u -> r=depth */
    vk_cb_bind_ds(&scb, 0u, 17u, 1u, 0u);
    vk_cb_draw(&scb, 3u, 1u);
    fb_upload_sec_cb(e, sec_sample_d, scb.buf, scb.len);

    /* Setup frame: pre-clear 110u to Unity blue (0.031, 0.074, 0.191), 122u to depth=1.0 */
    const float unity_blue[4] = { 0.031f, 0.074f, 0.191f, 1.0f };
    const float red_clr[4]    = { 1.0f, 0.0f, 0.0f, 1.0f };
    const float blk_clr[4]    = { 0.0f, 0.0f, 0.0f, 1.0f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 110u, 122u, W, H, 1, 1);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 110u, FB_FMT_RGBA16F, W, H, unity_blue);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 111u, FB_FMT_RGBA16F, W, H, blk_clr);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 113u, FB_FMT_RGBA16F, W, H, red_clr);
    vk_cb_end_rp(&cb);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    /* Single primary CB (>=128B so liveness activates):
     *   Color chain: P1 (110u LOAD, sec_world -> green) -> P2 (111u, sec_sample_c reads 112u) -> P3 (110u CLEAR blue)
     *   Depth chain: P4 (122u LOAD, sec_depth -> z=0.0) -> P5 (113u, sec_sample_d reads 123u) -> P6 (122u CLEAR 1.0) */
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_begin_dyn_load(&cb, 110u, FB_FMT_RGBA16F, W, H);
    fb_emit_exec_sec(&cb, sec_world);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 111u, FB_FMT_RGBA16F, W, H, blk_clr);
    fb_emit_exec_sec(&cb, sec_sample_c);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 110u, FB_FMT_RGBA16F, W, H, unity_blue);
    vk_cb_end_rp(&cb);

    fb_begin_cd_pass(&cb, 110u, 122u, W, H, 1, 0);
    fb_emit_exec_sec(&cb, sec_depth);
    vk_cb_end_rp(&cb);
    vk_cb_begin_dyn_clear(&cb, 113u, FB_FMT_RGBA16F, W, H, red_clr);
    fb_emit_exec_sec(&cb, sec_sample_d);
    vk_cb_end_rp(&cb);
    fb_begin_cd_pass(&cb, 110u, 122u, W, H, 1, 1);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    float px_c[4] = { 0 }, px_d[4] = { 0 };
    int ok_c = vk_test_read_pixel_f16(e, 111u, W, H, 16u, 16u, px_c) &&
               fb_near(px_c[0], 0.0f, 0.02f) && fb_near(px_c[1], 1.0f, 0.02f) &&
               fb_near(px_c[2], 0.0f, 0.02f);
    int ok_d = vk_test_read_pixel_f16(e, 113u, W, H, 16u, 16u, px_d) &&
               fb_near(px_d[0], 0.0f, 0.02f);

    fb_free_sec_cb(e, sec_world);
    fb_free_sec_cb(e, sec_sample_c);
    fb_free_sec_cb(e, sec_depth);
    fb_free_sec_cb(e, sec_sample_d);

    int ok = !cb.overflow && !scb.overflow && ok_c && ok_d;
    if (!ok) {
        fprintf(stderr, "[FAIL] T9_TRASHDAY_SECONDARY_CB_LIVENESS_GPU: color=(%.3f,%.3f,%.3f) (exp 0,1,0) depth_r=%.3f (exp 0.0)\n",
                px_c[0], px_c[1], px_c[2], px_d[0]);
    } else {
        printf("[PASS] T9_TRASHDAY_SECONDARY_CB_LIVENESS_GPU: secondary-CB color=(%.2f,%.2f,%.2f) & depth_r=%.2f preserved\n",
               px_c[0], px_c[1], px_c[2], px_d[0]);
    }
    return ok ? 0 : 1;
}

/* T10 (Black Mesa / DXVK 3.2.1 regression): 16384-slot occlusion pool (> legacy 8192 cliff),
 *     two 5000-slot pools switching mid-pass, and a 40000-slot multi-chunk pool (> 32768-slot
 *     Apple9-11 256 KiB chunk ceiling) switching chunks mid-pass must all run on hardware
 *     visibility (zero SW draw-counter fallback, zero wrap aliasing, occluded=0, visible=W*H). */
static int test_t10_black_mesa_16384_occ_pool_and_multipool_gpu(vk_test_env_t *e) {
    const uint32_t W = 32u, H = 32u;
    const uint32_t qp_a = 10u, qp_b = 11u, qp_c = 12u, qp_d = 13u;
    fb_qp_ctrl(e, VK_QUERY_CTRL_CREATE, qp_a, 0u, 16384u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_CREATE, qp_b, 0u, 5000u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_CREATE, qp_c, 0u, 5000u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_CREATE, qp_d, 0u, 40000u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_a, 0u, 16384u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_b, 0u, 5000u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_c, 0u, 5000u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_HOST_RESET, qp_d, 0u, 40000u);

    uint8_t cbuf[3072];
    vk_cb_t cb;
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    fb_begin_cd_pass(&cb, 109u, 121u, W, H, 1, 1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 7u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_a, 26u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_a, 26u, 1u);
    vk_cb_bind_pipe(&cb, 8u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_a, 153u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_a, 153u, 1u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_a, 15000u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_a, 15000u, 1u);
    vk_cb_end_rp(&cb);

    fb_begin_cd_pass(&cb, 109u, 121u, W, H, 1, 1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 7u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_b, 0u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_b, 0u, 1u);
    vk_cb_bind_pipe(&cb, 8u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_c, 0u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_c, 0u, 1u);
    vk_cb_bind_pipe(&cb, 7u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_c, 1u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_c, 1u, 1u);
    vk_cb_end_rp(&cb);

    fb_begin_cd_pass(&cb, 109u, 121u, W, H, 1, 1);
    vk_cb_set_vp_sc(&cb, W, H);
    vk_cb_bind_pipe(&cb, 7u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_d, 10u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_d, 10u, 1u);
    vk_cb_bind_pipe(&cb, 8u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_d, 35000u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_d, 35000u, 1u);
    vk_cb_bind_pipe(&cb, 7u, 0u);
    fb_emit_qop(&cb, VK_QOP_BEGIN, qp_d, 35001u, 1u);
    vk_cb_draw(&cb, 3u, 1u);
    fb_emit_qop(&cb, VK_QOP_END, qp_d, 35001u, 1u);
    vk_cb_end_rp(&cb);

    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    uint64_t qa_vis = 0ull, qa_occ = 999ull, qa_hi = 999ull;
    uint64_t qb_vis = 0ull, qc_occ = 999ull, qc_vis = 0ull;
    uint64_t qd_c0 = 0ull, qd_c1_occ = 999ull, qd_c1_vis = 0ull;
    int r_ok = fb_read_query_u64(e, qp_a, 26u, 1u, &qa_vis) &&
               fb_read_query_u64(e, qp_a, 153u, 1u, &qa_occ) &&
               fb_read_query_u64(e, qp_a, 15000u, 1u, &qa_hi) &&
               fb_read_query_u64(e, qp_b, 0u, 1u, &qb_vis) &&
               fb_read_query_u64(e, qp_c, 0u, 1u, &qc_occ) &&
               fb_read_query_u64(e, qp_c, 1u, 1u, &qc_vis) &&
               fb_read_query_u64(e, qp_d, 10u, 1u, &qd_c0) &&
               fb_read_query_u64(e, qp_d, 35000u, 1u, &qd_c1_occ) &&
               fb_read_query_u64(e, qp_d, 35001u, 1u, &qd_c1_vis);
    fb_qp_ctrl(e, VK_QUERY_CTRL_DESTROY, qp_a, 0u, 0u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_DESTROY, qp_b, 0u, 0u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_DESTROY, qp_c, 0u, 0u);
    fb_qp_ctrl(e, VK_QUERY_CTRL_DESTROY, qp_d, 0u, 0u);

    int ok = !cb.overflow && r_ok &&
             qa_vis == (uint64_t)(W * H) && qa_occ == 0ull && qa_hi == 0ull &&
             qb_vis == (uint64_t)(W * H) && qc_occ == 0ull && qc_vis == (uint64_t)(W * H) &&
             qd_c0 == (uint64_t)(W * H) && qd_c1_occ == 0ull && qd_c1_vis == (uint64_t)(W * H);
    if (!ok) {
        fprintf(stderr,
                "[FAIL] T10_BLACK_MESA_16384_OCC_POOL_GPU: qa=(%llu,%llu,%llu) qbc=(%llu,%llu,%llu) "
                "qd=(%llu,%llu,%llu) exp_vis=%u\n",
                (unsigned long long)qa_vis, (unsigned long long)qa_occ, (unsigned long long)qa_hi,
                (unsigned long long)qb_vis, (unsigned long long)qc_occ, (unsigned long long)qc_vis,
                (unsigned long long)qd_c0, (unsigned long long)qd_c1_occ, (unsigned long long)qd_c1_vis,
                W * H);
    } else {
        printf("[PASS] T10_BLACK_MESA_16384_OCC_POOL_GPU: 16384-slot HW occ (%llu/0/0), multi-pool split (%llu/0/%llu), 40000-slot multi-chunk (%llu/0/%llu)\n",
               (unsigned long long)qa_vis, (unsigned long long)qb_vis, (unsigned long long)qc_vis,
               (unsigned long long)qd_c0, (unsigned long long)qd_c1_vis);
    }
    return ok ? 0 : 1;
}

/* T11 (DOOM 2016 shadow-atlas compaction regression): alternating two distinct-size
 *     self-sampled attachments (512x512 sub-rect scissor 64x64 + 128x128 full-surface) across
 *     10 measured frames must hit the keyed fb_stage LRU cache with 0 recreations/retires/residency
 *     commits, preserve exact inside-vs-outside scissor pixels, and copy only the 64x64 sub-rect
 *     (32 KB vs 2048 KB full surface per bounce). */
static int test_t11_doom_fb_stage_lru_and_subrect_gpu(vk_test_env_t *e) {
    const uint32_t WA = 512u, HA = 512u;
    const uint32_t WB = 128u, HB = 128u;
    const uint32_t RX = 192u, RY = 128u, RW = 64u, RH = 64u;
    const uint32_t TEX_A = 130u, TEX_B = 131u;
    const uint32_t DS_A  = 22u,  DS_B  = 23u;

    vk_test_create_img(e, TEX_A, WA, HA, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_create_img(e, TEX_B, WB, HB, FB_FMT_RGBA16F, FB_RT_USAGE);
    vk_test_alloc_ds(e, DS_A, 1u);
    vk_test_alloc_ds(e, DS_B, 1u);
    vk_test_write_ds_img(e, DS_A, 0u, 0u, 1u, TEX_A, 1u);
    vk_test_write_ds_img(e, DS_B, 0u, 0u, 1u, TEX_B, 1u);

    uint8_t cbuf[2048];
    vk_cb_t cb;
    const float seed[4] = { 0.250f, 0.125f, 0.000f, 1.000f };
    vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));
    vk_cb_clear_img(&cb, TEX_A, FB_FMT_RGBA16F, WA, HA, seed);
    vk_cb_clear_img(&cb, TEX_B, FB_FMT_RGBA16F, WB, HB, seed);
    e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
    vk_test_commit_sync(e, 1u);

    bs_forge_resource_contract_v1_t rvt;
    if (bs_forge_resource_resolve_v1(&rvt) != 0 || !rvt.get_health) {
        fprintf(stderr, "[FAIL] T11_DOOM_FB_STAGE_LRU_AND_SUBRECT_GPU: resource contract unavailable\n");
        return 1;
    }

    bs_core_res_health_t h_warm, h_after;
    bs_nibbler_counter_stats_t cnt_b0, cnt_k0, cnt_b1, cnt_k1;
    bs_mem_zero(e->mem, &h_warm, sizeof(h_warm));
    bs_mem_zero(e->mem, &h_after, sizeof(h_after));
    bs_mem_zero(e->mem, &cnt_b0, sizeof(cnt_b0));
    bs_mem_zero(e->mem, &cnt_k0, sizeof(cnt_k0));
    bs_mem_zero(e->mem, &cnt_b1, sizeof(cnt_b1));
    bs_mem_zero(e->mem, &cnt_k1, sizeof(cnt_k1));

    const uint32_t warmup_frames = 2u; /* drain seed transient-demote retires (frame_n + 2) */
    const uint32_t total_frames  = warmup_frames + 10u; /* 2 warmup + 10 measured */
    for (uint32_t f = 0u; f < total_frames; f++) {
        vk_cb_init(&cb, e->mem, cbuf, (uint32_t)sizeof(cbuf));

        /* Pass A: 512x512 self-sample with tight 64x64 scissor (32 KB sub-rect vs 2048 KB full) */
        vk_cb_begin_dyn_load(&cb, TEX_A, FB_FMT_RGBA16F, WA, HA);
        vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)WA, (float)HA, 0u, 0u);
        vk_cb_set_sc(&cb, (int32_t)RX, (int32_t)RY, RW, RH);
        vk_cb_bind_pipe(&cb, 3u, 0u); /* kFbFsAddConstSpv: +(0.250, 0.125, 0, 0) */
        vk_cb_bind_ds(&cb, 0u, DS_A, 1u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);

        /* Pass B: 128x128 full-surface self-sample (128 KB) — alternates staging signature */
        vk_cb_begin_dyn_load(&cb, TEX_B, FB_FMT_RGBA16F, WB, HB);
        vk_cb_set_vp(&cb, 0.0f, 0.0f, (float)WB, (float)HB, 0u, 0u);
        vk_cb_set_sc(&cb, 0, 0, WB, HB);
        vk_cb_bind_pipe(&cb, 3u, 0u);
        vk_cb_bind_ds(&cb, 0u, DS_B, 1u, 0u);
        vk_cb_draw(&cb, 3u, 1u);
        vk_cb_end_rp(&cb);

        e->vk->exec_cmdbuf(e->vk->ctx, NULL, cb.buf, cb.len);
        vk_test_commit_sync(e, 1u);

        if (f == warmup_frames - 1u) {
            bs_nibbler_flush(e->nib);
            rvt.get_health(bs_core_get_res_lane(e->core), &h_warm);
            bs_nibbler_get_counter_stats(e->nib, "subsys.vk", "fb_bounces", &cnt_b0);
            bs_nibbler_get_counter_stats(e->nib, "subsys.vk", "fb_bounce_kb", &cnt_k0);
        }
    }

    bs_nibbler_flush(e->nib);
    rvt.get_health(bs_core_get_res_lane(e->core), &h_after);
    bs_nibbler_get_counter_stats(e->nib, "subsys.vk", "fb_bounces", &cnt_b1);
    bs_nibbler_get_counter_stats(e->nib, "subsys.vk", "fb_bounce_kb", &cnt_k1);

    float px_in0[4] = {0}, px_in1[4] = {0}, px_in2[4] = {0};
    float px_out0[4] = {0}, px_out1[4] = {0}, px_out2[4] = {0}, px_b[4] = {0};
    int r_ok = vk_test_read_pixel_f16(e, TEX_A, WA, HA, RX, RY, px_in0) &&
               vk_test_read_pixel_f16(e, TEX_A, WA, HA, RX + 32u, RY + 32u, px_in1) &&
               vk_test_read_pixel_f16(e, TEX_A, WA, HA, RX + RW - 1u, RY + RH - 1u, px_in2) &&
               vk_test_read_pixel_f16(e, TEX_A, WA, HA, RX - 1u, RY, px_out0) &&
               vk_test_read_pixel_f16(e, TEX_A, WA, HA, RX + RW, RY + RH - 1u, px_out1) &&
               vk_test_read_pixel_f16(e, TEX_A, WA, HA, 16u, 16u, px_out2) &&
               vk_test_read_pixel_f16(e, TEX_B, WB, HB, 64u, 64u, px_b);

    uint64_t d_inst    = h_after.assets_installed - h_warm.assets_installed;
    uint64_t d_retire  = h_after.objects_retired - h_warm.objects_retired;
    uint64_t d_res_com = h_after.residency_commits - h_warm.residency_commits;
    uint32_t tex_w     = h_warm.live_by_kind[BS_CORE_SLOT_TEXTURE];
    uint32_t tex_a     = h_after.live_by_kind[BS_CORE_SLOT_TEXTURE];
    uint64_t d_bounces = cnt_b1.total - cnt_b0.total;
    uint64_t d_kb      = cnt_k1.total - cnt_k0.total;

    /* 10 measured frames * (2 * 32 KB for TEX_A + 2 * 128 KB for TEX_B) = 40 bounces, 3200 KB */
    int lru_ok = (d_inst == 0ull && d_retire == 0ull && d_res_com == 0ull &&
                  tex_a == tex_w && h_warm.retire_pending == 0u && h_after.retire_pending == 0u);
    int bw_ok  = (d_bounces == 40ull && d_kb == 3200ull);
    /* seed (0.250, 0.125) + 12 * (0.250, 0.125) = (3.250, 1.625) */
    int in_ok  = fb_near(px_in0[0], 3.250f, 0.02f) && fb_near(px_in0[1], 1.625f, 0.02f) &&
                 fb_near(px_in1[0], 3.250f, 0.02f) && fb_near(px_in1[1], 1.625f, 0.02f) &&
                 fb_near(px_in2[0], 3.250f, 0.02f) && fb_near(px_in2[1], 1.625f, 0.02f) &&
                 fb_near(px_b[0],   3.250f, 0.02f) && fb_near(px_b[1],   1.625f, 0.02f);
    int out_ok = fb_near(px_out0[0], 0.250f, 0.01f) && fb_near(px_out0[1], 0.125f, 0.01f) &&
                 fb_near(px_out1[0], 0.250f, 0.01f) && fb_near(px_out1[1], 0.125f, 0.01f) &&
                 fb_near(px_out2[0], 0.250f, 0.01f) && fb_near(px_out2[1], 0.125f, 0.01f);

    int ok = !cb.overflow && r_ok && lru_ok && bw_ok && in_ok && out_ok;
    if (!ok) {
        fprintf(stderr,
                "[FAIL] T11_DOOM_FB_STAGE_LRU_AND_SUBRECT_GPU: d_inst=%llu d_retire=%llu d_res_com=%llu "
                "live_tex=%u->%u pend=%u bounces=%llu(exp 40) kb=%llu(exp 3200) "
                "in=(%.3f,%.3f)|(%.3f,%.3f)|(%.3f,%.3f) out=(%.3f,%.3f)|(%.3f,%.3f)|(%.3f,%.3f) b=(%.3f,%.3f)\n",
                (unsigned long long)d_inst, (unsigned long long)d_retire, (unsigned long long)d_res_com,
                tex_w, tex_a, h_after.retire_pending,
                (unsigned long long)d_bounces, (unsigned long long)d_kb,
                px_in0[0], px_in0[1], px_in1[0], px_in1[1], px_in2[0], px_in2[1],
                px_out0[0], px_out0[1], px_out1[0], px_out1[1], px_out2[0], px_out2[1],
                px_b[0], px_b[1]);
    } else {
        printf("[PASS] T11_DOOM_FB_STAGE_LRU_AND_SUBRECT_GPU: 10 alternating frames 0 allocs/retires/residency_commits, "
               "bounces=%llu kb=%llu (vs 43520 full), inside=(%.2f,%.2f) outside=(%.3f,%.3f)\n",
               (unsigned long long)d_bounces, (unsigned long long)d_kb,
               px_in1[0], px_in1[1], px_out0[0], px_out0[1]);
    }
    return ok ? 0 : 1;
}

int main(void) {
    vk_test_env_t env;
    if (!vk_test_env_boot(&env, FB_UMA_BYTES)) {
        fprintf(stderr, "[FAIL] test_vk_feedback_loop_gpu: env boot failed\n");
        return 1;
    }
    vk_submit_cmdbuf_pkt_t boot_sb;
    bs_mem_zero(env.mem, &boot_sb, sizeof(boot_sb));
    env.vk->exec_op(env.vk->ctx, VK_KIND_SUBMIT_CMDBUF, &boot_sb, (uint32_t)sizeof(boot_sb), NULL, 0u, NULL);

    vk_test_create_sampler(&env, 1u);
    vk_test_create_dsl_pl_1b(&env, 1u, 1u /*COMBINED_IMAGE_SAMPLER*/, 1u, 0x10u /*FRAGMENT*/);
    fb_create_dsl_pl_2b(&env, 2u);
    vk_test_upload_shader(&env, 1u, kVkTestVsFsqSpv, (uint32_t)(sizeof(kVkTestVsFsqSpv) / 4u));
    vk_test_upload_shader(&env, 2u, kFbFsInitNoiseSpv, (uint32_t)(sizeof(kFbFsInitNoiseSpv) / 4u));
    vk_test_upload_shader(&env, 3u, kFbFsBlur13Spv, (uint32_t)(sizeof(kFbFsBlur13Spv) / 4u));
    vk_test_upload_shader(&env, 4u, kFbFsAddConstSpv, (uint32_t)(sizeof(kFbFsAddConstSpv) / 4u));
    vk_test_upload_shader(&env, 5u, kFbFsMrtSpv, (uint32_t)(sizeof(kFbFsMrtSpv) / 4u));
    vk_test_upload_shader(&env, 6u, kVkTestFsGreenSpv, (uint32_t)(sizeof(kVkTestFsGreenSpv) / 4u));
    vk_test_upload_shader(&env, 7u, kVkTestFsSampleTex0Spv, (uint32_t)(sizeof(kVkTestFsSampleTex0Spv) / 4u));
    fb_create_pso(&env, 1u, 1u, 1u, 2u, 1u);
    fb_create_pso(&env, 2u, 1u, 1u, 3u, 1u);
    fb_create_pso(&env, 3u, 1u, 1u, 4u, 1u);
    fb_create_pso(&env, 4u, 2u, 1u, 5u, 2u);
    fb_create_pso(&env, 5u, 1u, 1u, 6u, 1u);
    fb_create_pso(&env, 6u, 1u, 1u, 7u, 1u);
    fb_create_depth_pso(&env, 7u, 1u, 1u, 6u, 1u, 7u /* VK_COMPARE_OP_ALWAYS */);
    fb_create_depth_pso(&env, 8u, 1u, 1u, 6u, 0u, 1u /* VK_COMPARE_OP_LESS */);
    vk_test_flush_pipelines(&env);

    int fails = 0;
    fails += test_t1_black_mesa_160x90_blur13_gpu(&env);
    fails += test_t2_color_feedback_load_clear_gpu(&env);
    fails += test_t3_color_feedback_inpass_barrier_gpu(&env);
    fails += test_t4_color_feedback_mrt_gpu(&env);
    fails += test_t5_color_feedback_push_desc_gpu(&env);
    fails += test_t6_occ_host_reset_inflight_and_0draw_gpu(&env);
    fails += test_t7_secondary_cb_prescan_no_false_fb_and_coalesce_gpu(&env);
    fails += test_t8_secondary_cb_occ_no_coalesce_and_split_vis_gpu(&env);
    fails += test_t9_trashday_secondary_cb_liveness_store_elision_gpu(&env);
    fails += test_t10_black_mesa_16384_occ_pool_and_multipool_gpu(&env);
    fails += test_t11_doom_fb_stage_lru_and_subrect_gpu(&env);

    vk_test_env_destroy(&env);
    printf("test_vk_feedback_loop_gpu: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails ? 1 : 0;
}
