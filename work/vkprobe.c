#include <stdio.h>
#include <dlfcn.h>
int main(void) {
    /* try the app-namespace ICD first (some devices expose it), else copy approach */
    void *h = dlopen("libvulkan.so", RTLD_NOW);
    if (!h) h = dlopen("/vendor/lib64/hw/vulkan.adreno.so", RTLD_NOW);
    if (!h) { printf("no vulkan via dlopen: %s\n", dlerror()); return 1; }
    void *f = dlsym(h, "vkGetInstanceProcAddr");
    printf("vkGetInstanceProcAddr: %s\n", f ? "found" : "missing");
    return 0;
}
