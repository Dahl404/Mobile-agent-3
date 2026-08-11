#include <stdio.h>
#include <dlfcn.h>
typedef void* (*clGetPlatformIDs_t)(unsigned, void*, unsigned*);
typedef int (*clGetDeviceIDs_t)(void*, unsigned, unsigned, void*, unsigned*);
typedef int (*clGetDeviceInfo_t)(void*, void*, unsigned, void*, unsigned*);
int main(void) {
    void *h = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW);
    if (!h) h = dlopen("libOpenCL.so", RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
    void *f = dlsym(h, "clGetPlatformIDs");
    if (!f) { printf("no clGetPlatformIDs\n"); return 1; }
    /* call it via a cast */
    unsigned n = 0;
    ((int(*)(unsigned, void*, unsigned*))f)(0, 0, &n);
    printf("OpenCL platforms: %u\n", n);
    return 0;
}
