#include <stdio.h>
#include <dlfcn.h>
typedef int (*clGetPlatformIDs_t)(unsigned, void*, unsigned*);
int main(void) {
    /* try the actual driver directly, plus with LD_LIBRARY_PATH set */
    const char *paths[] = {
        "/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL_adreno.so",
        "/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so",
    };
    for (int i = 0; i < 2; i++) {
        void *h = dlopen(paths[i], RTLD_NOW | RTLD_GLOBAL);
        if (!h) { printf("[%d] dlopen failed: %s\n", i, dlerror()); continue; }
        clGetPlatformIDs_t f = (clGetPlatformIDs_t)dlsym(h, "clGetPlatformIDs");
        if (!f) { printf("[%d] no symbol: %s\n", i, dlerror()); continue; }
        unsigned n = 0;
        int rc = f(0, 0, &n);
        printf("[%d] %s: rc=%d platforms=%u\n", i, paths[i], rc, n);
    }
    return 0;
}
