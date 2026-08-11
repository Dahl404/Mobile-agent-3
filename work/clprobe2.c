#include <stdio.h>
#include <dlfcn.h>
typedef int (*clGetPlatformIDs_t)(unsigned, void*, unsigned*);
int main(void) {
    void *h = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
    clGetPlatformIDs_t f = (clGetPlatformIDs_t)dlsym(h, "clGetPlatformIDs");
    if (!f) { printf("no clGetPlatformIDs: %s\n", dlerror()); return 1; }
    unsigned n = 0;
    int rc = f(0, 0, &n);
    printf("rc=%d OpenCL platforms: %u\n", rc, n);
    return 0;
}
