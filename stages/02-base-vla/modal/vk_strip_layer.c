/* A Vulkan layer that drops the device extensions a driver lacks before vkCreateDevice.
 *
 * SAPIEN 2.2.2's renderer (svulkan2, built with CUDA interop) always asks for
 * VK_KHR_external_semaphore_fd, which Mesa's CPU Vulkan driver (lavapipe) does not offer; the
 * device then fails with VK_ERROR_EXTENSION_NOT_PRESENT. The simulator never uses that extension
 * (it copies pictures to the CPU, not to CUDA), so the layer leaves it out and says so on stderr.
 * Every other call goes straight to the next layer or the driver.
 *
 * Build: gcc -shared -fPIC -O2 -o libopi_strip_layer.so vk_strip_layer.c
 * Enable: VK_LAYER_PATH=<folder with opi_strip_layer.json> VK_INSTANCE_LAYERS=VK_LAYER_OPI_strip_extensions
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#define EXPORT __attribute__((visibility("default")))

static PFN_vkGetInstanceProcAddr next_gipa;   /* one instance chain is enough for the simulator */
static PFN_vkGetDeviceProcAddr next_gdpa;
static VkInstance the_instance;

static VKAPI_ATTR VkResult VKAPI_CALL strip_CreateInstance(const VkInstanceCreateInfo *ci,
                                                           const VkAllocationCallbacks *alloc, VkInstance *inst) {
    VkLayerInstanceCreateInfo *li = (VkLayerInstanceCreateInfo *)ci->pNext;
    while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO))
        li = (VkLayerInstanceCreateInfo *)li->pNext;
    if (!li) return VK_ERROR_INITIALIZATION_FAILED;
    next_gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    li->u.pLayerInfo = li->u.pLayerInfo->pNext;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkResult r = create(ci, alloc, inst);
    if (r == VK_SUCCESS) the_instance = *inst;
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL strip_CreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci,
                                                         const VkAllocationCallbacks *alloc, VkDevice *dev) {
    VkLayerDeviceCreateInfo *li = (VkLayerDeviceCreateInfo *)ci->pNext;
    while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO))
        li = (VkLayerDeviceCreateInfo *)li->pNext;
    if (!li) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    next_gdpa = li->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    li->u.pLayerInfo = li->u.pLayerInfo->pNext;
    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(the_instance, "vkCreateDevice");
    PFN_vkEnumerateDeviceExtensionProperties list =
        (PFN_vkEnumerateDeviceExtensionProperties)gipa(the_instance, "vkEnumerateDeviceExtensionProperties");

    uint32_t n = 0;
    list(pd, NULL, &n, NULL);
    VkExtensionProperties *have = calloc(n ? n : 1, sizeof *have);
    list(pd, NULL, &n, have);
    const char **keep = calloc(ci->enabledExtensionCount ? ci->enabledExtensionCount : 1, sizeof *keep);
    uint32_t k = 0;
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
        int found = 0;
        for (uint32_t j = 0; j < n && !found; j++)
            found = strcmp(ci->ppEnabledExtensionNames[i], have[j].extensionName) == 0;
        if (found) keep[k++] = ci->ppEnabledExtensionNames[i];
        else fprintf(stderr, "[opi-strip-layer] the driver lacks %s; left out\n", ci->ppEnabledExtensionNames[i]);
    }
    VkDeviceCreateInfo c2 = *ci;
    c2.enabledExtensionCount = k;
    c2.ppEnabledExtensionNames = keep;
    VkResult r = create(pd, &c2, alloc, dev);
    free(keep);
    free(have);
    return r;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL strip_GetDeviceProcAddr(VkDevice dev, const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)strip_GetDeviceProcAddr;
    return next_gdpa(dev, name);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL strip_GetInstanceProcAddr(VkInstance inst, const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)strip_GetInstanceProcAddr;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)strip_CreateInstance;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)strip_CreateDevice;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)strip_GetDeviceProcAddr;
    return next_gipa(inst, name);
}
