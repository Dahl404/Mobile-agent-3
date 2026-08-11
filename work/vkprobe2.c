#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <vulkan/vulkan.h>
static void *lh;
#define VKF(ret, name, args) ret (*vkf_##name) args
VKF(PFN_vkVoidFunction, vkGetInstanceProcAddr, (VkInstance, const char*));
VKF(VkResult, vkCreateInstance, (const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*));
VKF(VkResult, vkEnumeratePhysicalDevices, (VkInstance, uint32_t*, VkPhysicalDevice*));
VKF(void, vkGetPhysicalDeviceProperties, (VkPhysicalDevice, VkPhysicalDeviceProperties*));
VKF(VkResult, vkEnumerateDeviceExtensionProperties, (VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*));
VKF(void, vkDestroyInstance, (VkInstance, const VkAllocationCallbacks*));
#define LOAD(name) do { *(void**)&vkf_##name = dlsym(lh, #name); if (!*(void**)&vkf_##name) { printf("missing " #name "\n"); return 1; } } while (0)
int main(void) {
    /* prime the Adreno ICD + load the termux loader */
    dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/vulkan.adreno.so", RTLD_NOW | RTLD_GLOBAL);
    lh = dlopen("libvulkan.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lh) { printf("no loader: %s\n", dlerror()); return 1; }
    LOAD(vkGetInstanceProcAddr); LOAD(vkCreateInstance); LOAD(vkEnumeratePhysicalDevices);
    LOAD(vkGetPhysicalDeviceProperties); LOAD(vkEnumerateDeviceExtensionProperties); LOAD(vkDestroyInstance);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "ma3", 0, "ma3", 0, VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &ai, 0, NULL, 0, NULL };
    VkInstance inst;
    VkResult r = vkf_vkCreateInstance(&ici, NULL, &inst);
    if (r != VK_SUCCESS) { printf("create instance failed: %d\n", r); return 1; }
    uint32_t nd = 0;
    vkf_vkEnumeratePhysicalDevices(inst, &nd, NULL);
    printf("physical devices: %u\n", nd);
    VkPhysicalDevice *devs = malloc(sizeof(VkPhysicalDevice) * (nd ? nd : 1));
    vkf_vkEnumeratePhysicalDevices(inst, &nd, devs);
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p;
        vkf_vkGetPhysicalDeviceProperties(devs[i], &p);
        printf("  [%u] %s (type %d)\n", i, p.deviceName, p.deviceType);
        uint32_t ne = 0;
        vkf_vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ne, NULL);
        VkExtensionProperties *ex = malloc(sizeof(VkExtensionProperties) * ne);
        vkf_vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ne, ex);
        int has_dot = 0;
        for (uint32_t j = 0; j < ne; j++) {
            if (strstr(ex[j].extensionName, "integer_dot_product")) { has_dot = 1; printf("    DOT PRODUCT EXT: %s\n", ex[j].extensionName); }
            if (strstr(ex[j].extensionName, "shader_float16")) printf("    fp16 ext: %s\n", ex[j].extensionName);
        }
        printf("    integer_dot_product: %s\n", has_dot ? "YES" : "no");
        free(ex);
    }
    vkf_vkDestroyInstance(inst, NULL);
    return 0;
}
