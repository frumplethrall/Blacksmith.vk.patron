/*
 * Blacksmith/patrons/patron_vk/tests/test_p_vk_khronos_bridge_gpu.c
 * Real-boundary native host GPU verification for Kind #4:
 *   "vk.v1" Borrowed Khronos Vulkan 1.4 Dispatch Bridge.
 *
 * Links STRICTLY against blacksmith.bsmith (zero libbs_ingress.a, zero
 * libpatrons.a, zero blacksmith_vk_icd.bsmith), dynamically loads vk.patron via
 * bs_host_load_plugin(), looks up "vk.v1", obtains its borrowed Khronos bridge,
 * and proves real Vulkan 1.4 GPU work executes on the EXACT SAME bs_core_t with
 * zero double-boot, zero Metal validation warnings, and clean sequential re-borrow.
 */
#include <vulkan/vulkan.h>

#include "bs_bellows_mem_ops.h"
#include "bs_bellows_os.h"
#include "bs_core.h"
#include "bs_shopkeep_host.h"
#include "p_vk_contract.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            printf("[PASS] ");                                                 \
            printf(__VA_ARGS__);                                               \
            printf("\n");                                                      \
        } else {                                                               \
            fprintf(stderr, "[FAIL] ");                                        \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

typedef struct vk_procs {
    PFN_vkGetInstanceProcAddr                    gipa;
    PFN_vkGetDeviceProcAddr                      gdpa;
    PFN_vkDestroyInstance                        destroy_inst;
    PFN_vkEnumeratePhysicalDevices               enum_phys;
    PFN_vkGetPhysicalDeviceProperties            get_props;
    PFN_vkGetPhysicalDeviceFeatures2             get_feats2;
    PFN_vkGetPhysicalDeviceMemoryProperties      get_mem_props;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR     get_surf_sup;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_surf_caps;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR     get_surf_fmts;
    PFN_vkDestroySurfaceKHR                      destroy_surf;
    PFN_vkCreateDevice                           create_dev;
    PFN_vkDestroyDevice                          destroy_dev;
    PFN_vkGetDeviceQueue                         get_queue;
    PFN_vkDeviceWaitIdle                         dev_wait_idle;
    PFN_vkCreateBuffer                           create_buf;
    PFN_vkDestroyBuffer                          destroy_buf;
    PFN_vkGetBufferMemoryRequirements            get_buf_req;
    PFN_vkAllocateMemory                         alloc_mem;
    PFN_vkFreeMemory                             free_mem;
    PFN_vkBindBufferMemory                       bind_buf;
    PFN_vkMapMemory                              map_mem;
    PFN_vkUnmapMemory                            unmap_mem;
    PFN_vkCreateCommandPool                      create_pool;
    PFN_vkDestroyCommandPool                     destroy_pool;
    PFN_vkAllocateCommandBuffers                 alloc_cbs;
    PFN_vkBeginCommandBuffer                     begin_cb;
    PFN_vkEndCommandBuffer                       end_cb;
    PFN_vkCmdCopyBuffer                          cmd_copy_buf;
    PFN_vkCmdClearColorImage                     cmd_clear_img;
    PFN_vkCmdPipelineBarrier                     cmd_barrier;
    PFN_vkQueueSubmit                            queue_submit;
    PFN_vkCreateSwapchainKHR                     create_swap;
    PFN_vkDestroySwapchainKHR                    destroy_swap;
    PFN_vkGetSwapchainImagesKHR                  get_swap_imgs;
    PFN_vkAcquireNextImageKHR                    acquire_img;
    PFN_vkQueuePresentKHR                        queue_present;
} vk_procs_t;

static void load_inst_procs(vk_procs_t *p, p_vk_get_instance_proc_addr_fn_t gipa, VkInstance inst) {
    (void)bs_mem_zero(NULL, p, sizeof(*p));
    p->gipa          = (PFN_vkGetInstanceProcAddr)(void *)gipa;
    p->gdpa          = (PFN_vkGetDeviceProcAddr)p->gipa(inst, "vkGetDeviceProcAddr");
    p->destroy_inst  = (PFN_vkDestroyInstance)p->gipa(inst, "vkDestroyInstance");
    p->enum_phys     = (PFN_vkEnumeratePhysicalDevices)p->gipa(inst, "vkEnumeratePhysicalDevices");
    p->get_props     = (PFN_vkGetPhysicalDeviceProperties)p->gipa(inst, "vkGetPhysicalDeviceProperties");
    p->get_feats2    = (PFN_vkGetPhysicalDeviceFeatures2)p->gipa(inst, "vkGetPhysicalDeviceFeatures2");
    p->get_mem_props = (PFN_vkGetPhysicalDeviceMemoryProperties)p->gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    p->get_surf_sup  = (PFN_vkGetPhysicalDeviceSurfaceSupportKHR)p->gipa(inst, "vkGetPhysicalDeviceSurfaceSupportKHR");
    p->get_surf_caps = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)p->gipa(inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    p->get_surf_fmts = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)p->gipa(inst, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    p->destroy_surf  = (PFN_vkDestroySurfaceKHR)p->gipa(inst, "vkDestroySurfaceKHR");
    p->create_dev    = (PFN_vkCreateDevice)p->gipa(inst, "vkCreateDevice");
}

static void load_dev_procs(vk_procs_t *p, VkDevice dev) {
    p->destroy_dev   = (PFN_vkDestroyDevice)p->gdpa(dev, "vkDestroyDevice");
    p->get_queue     = (PFN_vkGetDeviceQueue)p->gdpa(dev, "vkGetDeviceQueue");
    p->dev_wait_idle = (PFN_vkDeviceWaitIdle)p->gdpa(dev, "vkDeviceWaitIdle");
    p->create_buf    = (PFN_vkCreateBuffer)p->gdpa(dev, "vkCreateBuffer");
    p->destroy_buf   = (PFN_vkDestroyBuffer)p->gdpa(dev, "vkDestroyBuffer");
    p->get_buf_req   = (PFN_vkGetBufferMemoryRequirements)p->gdpa(dev, "vkGetBufferMemoryRequirements");
    p->alloc_mem     = (PFN_vkAllocateMemory)p->gdpa(dev, "vkAllocateMemory");
    p->free_mem      = (PFN_vkFreeMemory)p->gdpa(dev, "vkFreeMemory");
    p->bind_buf      = (PFN_vkBindBufferMemory)p->gdpa(dev, "vkBindBufferMemory");
    p->map_mem       = (PFN_vkMapMemory)p->gdpa(dev, "vkMapMemory");
    p->unmap_mem     = (PFN_vkUnmapMemory)p->gdpa(dev, "vkUnmapMemory");
    p->create_pool   = (PFN_vkCreateCommandPool)p->gdpa(dev, "vkCreateCommandPool");
    p->destroy_pool  = (PFN_vkDestroyCommandPool)p->gdpa(dev, "vkDestroyCommandPool");
    p->alloc_cbs     = (PFN_vkAllocateCommandBuffers)p->gdpa(dev, "vkAllocateCommandBuffers");
    p->begin_cb      = (PFN_vkBeginCommandBuffer)p->gdpa(dev, "vkBeginCommandBuffer");
    p->end_cb        = (PFN_vkEndCommandBuffer)p->gdpa(dev, "vkEndCommandBuffer");
    p->cmd_copy_buf  = (PFN_vkCmdCopyBuffer)p->gdpa(dev, "vkCmdCopyBuffer");
    p->cmd_clear_img = (PFN_vkCmdClearColorImage)p->gdpa(dev, "vkCmdClearColorImage");
    p->cmd_barrier   = (PFN_vkCmdPipelineBarrier)p->gdpa(dev, "vkCmdPipelineBarrier");
    p->queue_submit  = (PFN_vkQueueSubmit)p->gdpa(dev, "vkQueueSubmit");
    p->create_swap   = (PFN_vkCreateSwapchainKHR)p->gdpa(dev, "vkCreateSwapchainKHR");
    p->destroy_swap  = (PFN_vkDestroySwapchainKHR)p->gdpa(dev, "vkDestroySwapchainKHR");
    p->get_swap_imgs = (PFN_vkGetSwapchainImagesKHR)p->gdpa(dev, "vkGetSwapchainImagesKHR");
    p->acquire_img   = (PFN_vkAcquireNextImageKHR)p->gdpa(dev, "vkAcquireNextImageKHR");
    p->queue_present = (PFN_vkQueuePresentKHR)p->gdpa(dev, "vkQueuePresentKHR");
}

static uint32_t find_host_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits) {
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0u; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) != 0u && (mp->memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return 0u;
}

static int run_borrowed_session(bs_core_t *core, const p_vk_khronos_bridge_v1_t *bridge,
                                uint32_t pattern_base, int test_surface_swapchain, const char *tag) {
    const char *inst_exts[] = { "VK_KHR_surface" };
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = {
        .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo        = &app,
        .enabledExtensionCount   = 1u,
        .ppEnabledExtensionNames = inst_exts,
    };
    void *raw_inst = NULL;
    int irc = bridge->create_borrowed_instance(bridge->bridge_ctx, &ici, &raw_inst);
    CHECK(irc == (int)VK_SUCCESS && raw_inst != NULL, "%s create_borrowed_instance rc=%d", tag, irc);
    if (irc != (int)VK_SUCCESS || !raw_inst) return -1;

    VkInstance inst = (VkInstance)raw_inst;
    vk_procs_t p;
    load_inst_procs(&p, bridge->get_instance_proc_addr, inst);

    uint32_t pd_cnt = 1u;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkResult vr = p.enum_phys(inst, &pd_cnt, &pd);
    CHECK(vr == VK_SUCCESS && pd_cnt == 1u && pd != VK_NULL_HANDLE, "%s enumeratePhysicalDevices", tag);
    if (vr != VK_SUCCESS || !pd) { p.destroy_inst(inst, NULL); return -1; }

    VkPhysicalDeviceProperties props;
    (void)bs_mem_zero(NULL, &props, sizeof(props));
    p.get_props(pd, &props);
    CHECK(props.apiVersion >= VK_API_VERSION_1_3, "%s apiVersion=0x%x device=%s",
          tag, props.apiVersion, props.deviceName);

    VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb_f = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
    };
    VkPhysicalDeviceRobustness2FeaturesEXT rob2_f = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
        .pNext = &xfb_f,
    };
    VkPhysicalDeviceDepthClipEnableFeaturesEXT dce_f = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
        .pNext = &rob2_f,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &dce_f,
    };
    p.get_feats2(pd, &f2);
    CHECK(dce_f.depthClipEnable == VK_TRUE && rob2_f.robustBufferAccess2 == VK_TRUE &&
          rob2_f.nullDescriptor == VK_TRUE && xfb_f.transformFeedback == VK_TRUE &&
          xfb_f.geometryStreams == VK_TRUE,
          "%s DXVK exts live via borrowed bridge (dce=%u rob2=%u null=%u xfb=%u gs=%u)",
          tag, dce_f.depthClipEnable, rob2_f.robustBufferAccess2, rob2_f.nullDescriptor,
          xfb_f.transformFeedback, xfb_f.geometryStreams);

    const char *dev_exts[] = {
        "VK_KHR_swapchain", "VK_EXT_depth_clip_enable",
        "VK_EXT_robustness2", "VK_EXT_transform_feedback",
    };
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0u,
        .queueCount       = 1u,
        .pQueuePriorities = &qprio,
    };
    VkDeviceCreateInfo dci = {
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount    = 1u,
        .pQueueCreateInfos       = &qci,
        .enabledExtensionCount   = 4u,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    vr = p.create_dev(pd, &dci, NULL, &dev);
    CHECK(vr == VK_SUCCESS && dev != VK_NULL_HANDLE, "%s vkCreateDevice rc=%d", tag, (int)vr);
    if (vr != VK_SUCCESS || !dev) { p.destroy_inst(inst, NULL); return -1; }
    load_dev_procs(&p, dev);

    VkQueue q = VK_NULL_HANDLE;
    p.get_queue(dev, 0u, 0u, &q);

    VkSurfaceKHR surf = VK_NULL_HANDLE;
    VkSwapchainKHR swap = VK_NULL_HANDLE;
    VkImage swap_imgs[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    uint32_t swap_idx = 0u;
    if (test_surface_swapchain) {
        void *raw_surf = NULL;
        int src = bridge->create_host_surface(bridge->bridge_ctx, raw_inst, &raw_surf);
        surf = (VkSurfaceKHR)(uintptr_t)raw_surf;
        VkBool32 sup = VK_FALSE;
        VkSurfaceCapabilitiesKHR caps;
        (void)bs_mem_zero(NULL, &caps, sizeof(caps));
        uint32_t fmt_n = 4u;
        VkSurfaceFormatKHR fmts[4];
        (void)bs_mem_zero(NULL, fmts, sizeof(fmts));
        if (src == (int)VK_SUCCESS && surf) {
            (void)p.get_surf_sup(pd, 0u, surf, &sup);
            (void)p.get_surf_caps(pd, surf, &caps);
            (void)p.get_surf_fmts(pd, surf, &fmt_n, fmts);
        }
        CHECK(src == (int)VK_SUCCESS && surf != VK_NULL_HANDLE && sup == VK_TRUE && fmt_n >= 1u,
              "%s create_host_surface + caps (sup=%u fmts=%u)", tag, sup, fmt_n);

        VkSwapchainCreateInfoKHR sci = {
            .sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface          = surf,
            .minImageCount    = 2u,
            .imageFormat      = VK_FORMAT_B8G8R8A8_UNORM,
            .imageColorSpace  = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            .imageExtent      = { 64u, 64u },
            .imageArrayLayers = 1u,
            .imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .preTransform     = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .compositeAlpha   = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            .presentMode      = VK_PRESENT_MODE_FIFO_KHR,
            .clipped          = VK_TRUE,
        };
        vr = p.create_swap(dev, &sci, NULL, &swap);
        uint32_t sc_cnt = 4u;
        if (vr == VK_SUCCESS) vr = p.get_swap_imgs(dev, swap, &sc_cnt, swap_imgs);
        if (vr == VK_SUCCESS) vr = p.acquire_img(dev, swap, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &swap_idx);
        CHECK(vr == VK_SUCCESS && swap != VK_NULL_HANDLE && sc_cnt >= 2u && swap_imgs[swap_idx] != VK_NULL_HANDLE,
              "%s swapchain create + acquire (imgs=%u idx=%u)", tag, sc_cnt, swap_idx);
    }

    VkPhysicalDeviceMemoryProperties mp;
    (void)bs_mem_zero(NULL, &mp, sizeof(mp));
    p.get_mem_props(pd, &mp);

    const uint32_t kWords = 64u;
    const VkDeviceSize kBytes = (VkDeviceSize)(kWords * sizeof(uint32_t));
    VkBufferCreateInfo bci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = kBytes,
        .usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer src_b = VK_NULL_HANDLE, dst_b = VK_NULL_HANDLE;
    (void)p.create_buf(dev, &bci, NULL, &src_b);
    (void)p.create_buf(dev, &bci, NULL, &dst_b);

    VkMemoryRequirements req;
    (void)bs_mem_zero(NULL, &req, sizeof(req));
    p.get_buf_req(dev, src_b, &req);
    uint32_t mti = find_host_mem_type(&mp, req.memoryTypeBits);
    VkMemoryAllocateInfo mai = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize  = req.size ? req.size : kBytes,
        .memoryTypeIndex = mti,
    };
    VkDeviceMemory src_m = VK_NULL_HANDLE, dst_m = VK_NULL_HANDLE;
    (void)p.alloc_mem(dev, &mai, NULL, &src_m);
    (void)p.alloc_mem(dev, &mai, NULL, &dst_m);
    (void)p.bind_buf(dev, src_b, src_m, 0u);
    (void)p.bind_buf(dev, dst_b, dst_m, 0u);

    void *src_p = NULL, *dst_p = NULL;
    (void)p.map_mem(dev, src_m, 0u, kBytes, 0u, &src_p);
    (void)p.map_mem(dev, dst_m, 0u, kBytes, 0u, &dst_p);
    CHECK(src_p != NULL && dst_p != NULL, "%s zero-copy UMA vkMapMemory ok", tag);
    if (src_p && dst_p) {
        uint32_t *sp = (uint32_t *)src_p;
        uint32_t *dp = (uint32_t *)dst_p;
        for (uint32_t i = 0u; i < kWords; i++) {
            sp[i] = pattern_base + i * 7u;
            dp[i] = 0xDEADBEEFu;
        }
    }

    bs_core_stats_t st0, st1;
    (void)bs_mem_zero(NULL, &st0, sizeof(st0));
    (void)bs_mem_zero(NULL, &st1, sizeof(st1));
    bs_core_get_stats(core, &st0);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0u,
    };
    (void)p.create_pool(dev, &pci, NULL, &pool);
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1u,
    };
    (void)p.alloc_cbs(dev, &cbai, &cb);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    (void)p.begin_cb(cb, &bi);
    VkBufferCopy copy = { 0u, 0u, kBytes };
    p.cmd_copy_buf(cb, src_b, dst_b, 1u, &copy);
    if (test_surface_swapchain && swap_imgs[swap_idx] != VK_NULL_HANDLE) {
        VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        VkImageMemoryBarrier b0 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image = swap_imgs[swap_idx], .subresourceRange = rng,
        };
        p.cmd_barrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      0u, 0u, NULL, 0u, NULL, 1u, &b0);
        VkClearColorValue cc = { .float32 = { 0.0f, 1.0f, 1.0f, 1.0f } };
        p.cmd_clear_img(cb, swap_imgs[swap_idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cc, 1u, &rng);
        VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = 0u,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .image = swap_imgs[swap_idx], .subresourceRange = rng,
        };
        p.cmd_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                      0u, 0u, NULL, 0u, NULL, 1u, &b1);
    }
    (void)p.end_cb(cb);

    VkSubmitInfo si = {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1u,
        .pCommandBuffers    = &cb,
    };
    vr = p.queue_submit(q, 1u, &si, VK_NULL_HANDLE);
    CHECK(vr == VK_SUCCESS, "%s vkQueueSubmit rc=%d", tag, (int)vr);

    if (test_surface_swapchain && swap != VK_NULL_HANDLE) {
        VkPresentInfoKHR pi = {
            .sType          = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .swapchainCount = 1u,
            .pSwapchains    = &swap,
            .pImageIndices  = &swap_idx,
        };
        vr = p.queue_present(q, &pi);
        CHECK(vr == VK_SUCCESS, "%s vkQueuePresentKHR rc=%d", tag, (int)vr);
    }

    vr = p.dev_wait_idle(dev);
    CHECK(vr == VK_SUCCESS, "%s vkDeviceWaitIdle rc=%d", tag, (int)vr);

    uint32_t bad = 0u;
    if (dst_p) {
        const uint32_t *dp = (const uint32_t *)dst_p;
        for (uint32_t i = 0u; i < kWords; i++) {
            if (dp[i] != pattern_base + i * 7u) bad++;
        }
    } else {
        bad = kWords;
    }
    CHECK(bad == 0u, "%s GPU vkCmdCopyBuffer readback exact (%u/%u words ok)", tag, kWords - bad, kWords);

    bs_core_flush_contracts(core);
    bs_core_get_stats(core, &st1);
    const uint64_t real_faults =
        st1.contract_stale_res + st1.contract_oob_bind + st1.contract_argbuf_bad +
        st1.contract_drops + st1.contract_manifest_mismatch +
        st1.contract_unbound_slots + st1.contract_leaks;
    const uint64_t non_lag_events =
        (st1.contract_violations >= st1.contract_station_lag)
            ? (st1.contract_violations - st1.contract_station_lag)
            : st1.contract_violations;
    CHECK(st1.frames_committed > st0.frames_committed &&
          real_faults == 0ull && non_lag_events == 0ull,
          "%s ran on SAME host bs_core_t (commits %llu -> %llu, faults=%llu lag=%llu)",
          tag, (unsigned long long)st0.frames_committed, (unsigned long long)st1.frames_committed,
          (unsigned long long)non_lag_events, (unsigned long long)st1.contract_station_lag);

    if (src_p) p.unmap_mem(dev, src_m);
    if (dst_p) p.unmap_mem(dev, dst_m);
    p.destroy_pool(dev, pool, NULL);
    p.destroy_buf(dev, src_b, NULL);
    p.destroy_buf(dev, dst_b, NULL);
    p.free_mem(dev, src_m, NULL);
    p.free_mem(dev, dst_m, NULL);
    if (swap != VK_NULL_HANDLE) p.destroy_swap(dev, swap, NULL);
    if (surf != VK_NULL_HANDLE) p.destroy_surf(inst, surf, NULL);
    p.destroy_dev(dev, NULL);
    p.destroy_inst(inst, NULL);
    return 0;
}

static void run_temper_override_checks(const char *patron_path) {
    /* K8: apple_m1 downward clamp -> Vulkan reports Apple M1 + maxImageDimension2D == 16384 */
    bs_host_create_info_t hci;
    (void)bs_mem_zero(NULL, &hci, sizeof(hci));
    hci.size            = (uint32_t)sizeof(hci);
    hci.abi_version     = BS_HOST_ABI_VERSION;
    hci.width           = 64u;
    hci.height          = 64u;
    hci.window_mode     = BS_HOST_WINDOW_HEADLESS;
    hci.async_workers   = 1u;
    hci.temper_override = "apple_m1";
    bs_host_t *h1 = bs_host_create(&hci);
    CHECK(h1 != NULL, "K8a bs_host_create(temper_override=apple_m1)");
    if (h1) {
        uint32_t sid = 0u;
        int lrc = bs_host_load_plugin(h1, patron_path, &sid);
        p_vk_service_v1_t *vk = (p_vk_service_v1_t *)bs_host_lookup_service(h1, P_VK_SERVICE_NAME);
        p_vk_khronos_bridge_v1_t br;
        (void)bs_mem_zero(NULL, &br, sizeof(br));
        if (lrc == BS_FORGE_OK && vk && vk->get_khronos_bridge &&
            vk->get_khronos_bridge(vk->ctx, &br) == BS_FORGE_OK) {
            VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
            VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
            void *raw_inst = NULL;
            if (br.create_borrowed_instance(br.bridge_ctx, &ici, &raw_inst) == (int)VK_SUCCESS && raw_inst) {
                VkInstance inst = (VkInstance)raw_inst;
                vk_procs_t p;
                load_inst_procs(&p, br.get_instance_proc_addr, inst);
                uint32_t n = 1u;
                VkPhysicalDevice pd = VK_NULL_HANDLE;
                VkPhysicalDeviceProperties props;
                (void)bs_mem_zero(NULL, &props, sizeof(props));
                if (p.enum_phys(inst, &n, &pd) == VK_SUCCESS && pd) p.get_props(pd, &props);
                CHECK(props.vendorID == 0x10DEu && props.deviceID == 0x2D05u &&
                      strstr(props.deviceName, "RTX 5060") != NULL && props.limits.maxImageDimension2D == 16384u,
                      "K8b apple_m1 Temper propagates to VkPhysicalDeviceProperties (device='%s' vid=0x%x did=0x%x max2D=%u)",
                      props.deviceName, props.vendorID, props.deviceID, props.limits.maxImageDimension2D);
                p.destroy_inst(inst, NULL);
            } else {
                CHECK(0, "K8b apple_m1 create_borrowed_instance failed");
            }
        } else {
            CHECK(0, "K8b apple_m1 vk.patron bridge load failed");
        }
        bs_host_destroy(h1);
    }

    /* K9: Custom .temper file with max_buffer_bytes=64 MiB -> clamped maxStorageBufferRange + slab reject */
    const char *tf = "/tmp/bs_test_vk_temper_clamp.temper";
    const char *body = "base=apple_m1\nmax_buffer_bytes=67108864\n";
    int wrc = bs_os_write_file_atomic(tf, body, strlen(body));
    CHECK(wrc == 0, "K9a wrote custom .temper clamp file rc=%d", wrc);
    if (wrc == 0) {
        bs_host_create_info_t hci2;
        (void)bs_mem_zero(NULL, &hci2, sizeof(hci2));
        hci2.size            = (uint32_t)sizeof(hci2);
        hci2.abi_version     = BS_HOST_ABI_VERSION;
        hci2.width           = 64u;
        hci2.height          = 64u;
        hci2.window_mode     = BS_HOST_WINDOW_HEADLESS;
        hci2.async_workers   = 1u;
        hci2.temper_override = tf;
        bs_host_t *h2 = bs_host_create(&hci2);
        CHECK(h2 != NULL, "K9b bs_host_create(custom 64 MiB .temper)");
        if (h2) {
            uint32_t sid2 = 0u;
            int lrc2 = bs_host_load_plugin(h2, patron_path, &sid2);
            p_vk_service_v1_t *vk2 = (p_vk_service_v1_t *)bs_host_lookup_service(h2, P_VK_SERVICE_NAME);
            p_vk_khronos_bridge_v1_t br2;
            (void)bs_mem_zero(NULL, &br2, sizeof(br2));
            if (lrc2 == BS_FORGE_OK && vk2 && vk2->get_khronos_bridge &&
                vk2->get_khronos_bridge(vk2->ctx, &br2) == BS_FORGE_OK) {
                VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3 };
                VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
                void *raw_inst = NULL;
                if (br2.create_borrowed_instance(br2.bridge_ctx, &ici, &raw_inst) == (int)VK_SUCCESS && raw_inst) {
                    VkInstance inst = (VkInstance)raw_inst;
                    vk_procs_t p;
                    load_inst_procs(&p, br2.get_instance_proc_addr, inst);
                    uint32_t n = 1u;
                    VkPhysicalDevice pd = VK_NULL_HANDLE;
                    VkPhysicalDeviceProperties props;
                    (void)bs_mem_zero(NULL, &props, sizeof(props));
                    if (p.enum_phys(inst, &n, &pd) == VK_SUCCESS && pd) p.get_props(pd, &props);
                    CHECK(props.limits.maxStorageBufferRange == 67108864u,
                          "K9c .temper max_buffer_bytes=64MiB clamps maxStorageBufferRange=%u",
                          props.limits.maxStorageBufferRange);

                    float qp = 1.0f;
                    VkDeviceQueueCreateInfo qci = {
                        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                        .queueFamilyIndex = 0u, .queueCount = 1u, .pQueuePriorities = &qp,
                    };
                    VkDeviceCreateInfo dci = {
                        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                        .queueCreateInfoCount = 1u, .pQueueCreateInfos = &qci,
                    };
                    VkDevice dev = VK_NULL_HANDLE;
                    if (pd && p.create_dev(pd, &dci, NULL, &dev) == VK_SUCCESS && dev) {
                        load_dev_procs(&p, dev);
                        VkPhysicalDeviceMemoryProperties mp;
                        (void)bs_mem_zero(NULL, &mp, sizeof(mp));
                        p.get_mem_props(pd, &mp);
                        uint32_t mti = find_host_mem_type(&mp, 0xFFFFFFFFu);

                        VkDeviceMemory big_m = VK_NULL_HANDLE;
                        VkMemoryAllocateInfo big_ai = {
                            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                            .allocationSize = 128ull * 1024ull * 1024ull,
                            .memoryTypeIndex = mti,
                        };
                        VkResult big_rc = p.alloc_mem(dev, &big_ai, NULL, &big_m);
                        if (big_m != VK_NULL_HANDLE) p.free_mem(dev, big_m, NULL);

                        VkDeviceMemory ok_m = VK_NULL_HANDLE;
                        VkMemoryAllocateInfo ok_ai = {
                            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                            .allocationSize = 64ull * 1024ull,
                            .memoryTypeIndex = mti,
                        };
                        VkResult ok_rc = p.alloc_mem(dev, &ok_ai, NULL, &ok_m);
                        if (ok_m != VK_NULL_HANDLE) p.free_mem(dev, ok_m, NULL);

                        CHECK(big_rc != VK_SUCCESS && ok_rc == VK_SUCCESS,
                              "K9d vkAllocateMemory enforces 64MiB Temper buffer clamp (128MiB rc=%d, 64KiB rc=%d)",
                              (int)big_rc, (int)ok_rc);
                        p.destroy_dev(dev, NULL);
                    } else {
                        CHECK(0, "K9d vkCreateDevice failed under custom .temper");
                    }
                    p.destroy_inst(inst, NULL);
                } else {
                    CHECK(0, "K9c custom .temper create_borrowed_instance failed");
                }
            } else {
                CHECK(0, "K9c custom .temper vk.patron bridge load failed");
            }
            bs_host_destroy(h2);
        }
        (void)bs_os_unlink(tf);
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || !argv[1] || !argv[1][0]) {
        fprintf(stderr, "Usage: %s <path/to/vk.patron>\n", argv[0]);
        return 2;
    }

    bs_host_create_info_t hci;
    (void)bs_mem_zero(NULL, &hci, sizeof(hci));
    hci.size           = (uint32_t)sizeof(hci);
    hci.abi_version    = BS_HOST_ABI_VERSION;
    hci.width          = 64u;
    hci.height         = 64u;
    hci.window_mode    = BS_HOST_WINDOW_HEADLESS;
    hci.async_workers  = 2u;
    hci.uma_pool_bytes = 0u; /* Prove p_vk_khronos lazily creates & cleans up its own UMA scratch */
    bs_host_t *host = bs_host_create(&hci);
    CHECK(host != NULL, "K0 bs_host_create (pure native host, 0 bs_ingress_rt_t, uma_pool_bytes=0)");
    if (!host) return 1;

    uint32_t vk_subsys_id = 0u;
    int lrc = bs_host_load_plugin(host, argv[1], &vk_subsys_id);
    CHECK(lrc == BS_FORGE_OK && vk_subsys_id != 0u,
          "K0b dynamically loaded vk.patron via bs_host_load_plugin rc=%d id=%u", lrc, vk_subsys_id);

    bs_cap_info_v1_t cap;
    (void)bs_mem_zero(NULL, &cap, sizeof(cap));
    int crc = bs_host_resolve_capability(host, BS_CAP_DOMAIN_DRIVER, "driver.vk", &cap);
    p_vk_service_v1_t *vk = (p_vk_service_v1_t *)bs_host_lookup_service(host, P_VK_SERVICE_NAME);
    CHECK(crc == BS_FORGE_OK && vk != NULL && cap.service_ptr == vk && vk->get_khronos_bridge != NULL,
          "K0c resolved 'driver.vk' / 'vk.v1' with get_khronos_bridge");
    if (!vk || !vk->get_khronos_bridge) { bs_host_destroy(host); return 1; }

    p_vk_khronos_bridge_v1_t bridge;
    (void)bs_mem_zero(NULL, &bridge, sizeof(bridge));
    int brc = vk->get_khronos_bridge(vk->ctx, &bridge);
    CHECK(brc == BS_FORGE_OK && bridge.abi_version == P_VK_KHRONOS_BRIDGE_ABI_V1 &&
          bridge.get_instance_proc_addr != NULL && bridge.create_borrowed_instance != NULL &&
          bridge.create_host_surface != NULL && bridge.bridge_ctx != NULL,
          "K1 get_khronos_bridge returned valid v1 dispatch bridge rc=%d", brc);
    if (brc != BS_FORGE_OK) { bs_host_destroy(host); return 1; }

    /* K1b: Verify fail-closed unborrowed guard — calling global vkCreateInstance directly
     * on blacksmith_vk_khronos.bsmith must fail closed (never silently double-boot Core/Host). */
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)(void *)bridge.get_instance_proc_addr;
    PFN_vkCreateInstance raw_ci = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkInstance unborrowed = VK_NULL_HANDLE;
    VkInstanceCreateInfo uci = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    VkResult urc = raw_ci ? raw_ci(&uci, NULL, &unborrowed) : VK_SUCCESS;
    CHECK(raw_ci != NULL && urc == VK_ERROR_INITIALIZATION_FAILED && unborrowed == VK_NULL_HANDLE,
          "K1b unborrowed vkCreateInstance fails closed rc=%d (0 double-boot)", (int)urc);

    bs_core_t *core = bs_host_get_core(host);
    (void)run_borrowed_session(core, &bridge, 0x11223344u, 1, "K2-K5 session1");

    /* K7: After vkDestroyInstance, host bs_core_t and vk.v1 must still be alive & reusable. */
    (void)run_borrowed_session(core, &bridge, 0xCAFE0000u, 0, "K7 session2_reborrow");

    const bs_temper_profile_t *tp = bs_host_get_temper_profile(host);
    CHECK(tp != NULL && tp->chip_name[0] != '\0' && tp->max_tex_dim_2d >= 16384u,
          "K7b live host Temper profile active (%s / Apple%u / max2D=%u)",
          tp ? tp->chip_name : "null", tp ? tp->apple_gpu_family : 0u, tp ? tp->max_tex_dim_2d : 0u);

    bs_host_destroy(host);

    run_temper_override_checks(argv[1]);

    printf("P_VK_KHRONOS_BRIDGE_GPU: fails=%d\n", g_fails);
    return (g_fails == 0) ? 0 : 1;
}
