#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <CL/cl.h>
int main(void) {
    /* prime the Adreno driver + its deps globally first, then the ICD shim */
    void *drv = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL_adreno.so", RTLD_NOW | RTLD_GLOBAL);
    printf("driver primed: %s\n", drv ? "yes" : "no");
    void *h = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen failed\n"); return 1; }
    cl_platform_id plat;
    cl_uint n = 0;
    if (clGetPlatformIDs(1, &plat, &n) != CL_SUCCESS || n < 1) { printf("no platform\n"); return 1; }
    char pn[128]; clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pn), pn, NULL);
    printf("platform: %s\n", pn);
    cl_device_id dev;
    cl_uint nd = 0;
    cl_int rc = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    printf("GPU devices: %u (rc=%d)\n", nd, rc);
    if (nd < 1) return 1;
    char dn[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dn), dn, NULL);
    printf("device: %s\n", dn);
    cl_uint cu = 0; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("compute units: %u\n", cu);
    size_t mws = 0; clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(mws), &mws, NULL);
    printf("max workgroup: %zu\n", mws);
    /* extensions (fp16?) */
    char ext[2048]; clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext), ext, NULL);
    printf("has cl_khr_fp16: %s\n", strstr(ext, "cl_khr_fp16") ? "YES" : "no");
    printf("has cl_khr_int8/vector: %s\n", strstr(ext, "cl_khr_integer_dot_product") ? "i8dot" : "no-idp");
    /* simple kernel: add 2 vectors */
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &rc);
    if (!ctx) { printf("ctx failed rc=%d\n", rc); return 1; }
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &rc);
    const char *src = "__kernel void add(__global const float* a, __global const float* b, __global float* c, int n) { int i = get_global_id(0); if (i < n) c[i] = a[i] + b[i]; }";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &rc);
    rc = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) {
        char log[4096]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        printf("build failed: %s\n", log);
        return 1;
    }
    cl_kernel k = clCreateKernel(prog, "add", &rc);
    const int N = 1 << 20;
    float *a = malloc(N*4), *b = malloc(N*4), *c = malloc(N*4);
    for (int i = 0; i < N; i++) { a[i] = i*0.5f; b[i] = i*1.5f; }
    cl_mem ma = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, N*4, a, NULL);
    cl_mem mb = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, N*4, b, NULL);
    cl_mem mc = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, N*4, NULL, NULL);
    clSetKernelArg(k, 0, sizeof(ma), &ma); clSetKernelArg(k, 1, sizeof(mb), &mb);
    clSetKernelArg(k, 2, sizeof(mc), &mc); clSetKernelArg(k, 3, sizeof(int), &N);
    size_t gsz = (N + 255) / 256 * 256;
    rc = clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, NULL, 0, NULL, NULL);
    clFinish(q);
    clEnqueueReadBuffer(q, mc, CL_TRUE, 0, N*4, c, 0, NULL, NULL);
    int ok = 1;
    for (int i = 0; i < N; i += 997) if (c[i] != a[i] + b[i]) { ok = 0; break; }
    printf("vector add test: %s\n", ok ? "PASS" : "FAIL");
    return 0;
}
