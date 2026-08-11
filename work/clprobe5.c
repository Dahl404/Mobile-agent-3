#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <CL/cl.h>

/* dlopen the vendor ICD + driver, resolve cl* symbols manually */
static void *clh;
#define CLFN(ret, name, args) ret (*clf_##name) args
CLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id*, cl_uint*));
CLFN(cl_int, clGetPlatformInfo, (cl_platform_id, cl_platform_info, size_t, void*, size_t*));
CLFN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*));
CLFN(cl_int, clGetDeviceInfo, (cl_device_id, cl_device_info, size_t, void*, size_t*));
CLFN(cl_context, clCreateContext, (const cl_context_properties*, cl_uint, const cl_device_id*, void (*)(const char*, const void*, size_t, void*), void*, cl_int*));
CLFN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_command_queue_properties, cl_int*));
CLFN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char* const*, const size_t*, cl_int*));
CLFN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id*, const char*, void (*)(cl_program, void*), void*));
CLFN(cl_kernel, clCreateKernel, (cl_program, const char*, cl_int*));
CLFN(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void*, cl_int*));
CLFN(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void*));
CLFN(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*));
CLFN(cl_int, clFinish, (cl_command_queue));
CLFN(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*));
CLFN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*));
CLFN(void*, clGetExtensionFunctionAddress, (const char*));
#define LOAD(s) do { *(void**)&clf_##s = dlsym(clh, #s); if (!*(void**)&clf_##s) { printf("missing " #s "\n"); return 1; } } while (0)
#define clGetPlatformIDs clf_clGetPlatformIDs
#define clGetPlatformInfo clf_clGetPlatformInfo
#define clGetDeviceIDs clf_clGetDeviceIDs
#define clGetDeviceInfo clf_clGetDeviceInfo
#define clCreateContext clf_clCreateContext
#define clCreateCommandQueue clf_clCreateCommandQueue
#define clCreateProgramWithSource clf_clCreateProgramWithSource
#define clBuildProgram clf_clBuildProgram
#define clCreateKernel clf_clCreateKernel
#define clCreateBuffer clf_clCreateBuffer
#define clSetKernelArg clf_clSetKernelArg
#define clEnqueueNDRangeKernel clf_clEnqueueNDRangeKernel
#define clFinish clf_clFinish
#define clEnqueueReadBuffer clf_clEnqueueReadBuffer
#define clGetProgramBuildInfo clf_clGetProgramBuildInfo
#define clGetExtensionFunctionAddress clf_clGetExtensionFunctionAddress

int main(void) {
    /* prime the driver, then the ICD shim */
    dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL_adreno.so", RTLD_NOW | RTLD_GLOBAL);
    clh = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
    if (!clh) { printf("no ICD\n"); return 1; }
    LOAD(clGetPlatformIDs); LOAD(clGetPlatformInfo); LOAD(clGetDeviceIDs); LOAD(clGetDeviceInfo);
    LOAD(clCreateContext); LOAD(clCreateCommandQueue); LOAD(clCreateProgramWithSource);
    LOAD(clBuildProgram); LOAD(clCreateKernel); LOAD(clCreateBuffer); LOAD(clSetKernelArg);
    LOAD(clEnqueueNDRangeKernel); LOAD(clFinish); LOAD(clEnqueueReadBuffer); LOAD(clGetProgramBuildInfo);
    cl_platform_id plat; cl_uint n = 0;
    if (clGetPlatformIDs(1, &plat, &n) != CL_SUCCESS || n < 1) { printf("no platform\n"); return 1; }
    char pn[128]; clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pn), pn, NULL);
    printf("platform: %s\n", pn);
    cl_device_id dev; cl_uint nd = 0;
    cl_int rc = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    printf("GPU devices: %u (rc=%d)\n", nd, rc);
    if (nd < 1) return 1;
    char dn[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dn), dn, NULL);
    printf("device: %s\n", dn);
    cl_uint cu = 0; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("compute units: %u\n", cu);
    char ext[4096]; clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof(ext), ext, NULL);
    printf("cl_khr_fp16: %s | cl_khr_integer_dot_product: %s\n",
           strstr(ext, "cl_khr_fp16") ? "YES" : "no",
           strstr(ext, "cl_khr_integer_dot_product") ? "YES" : "no");
    /* kernel test */
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &rc);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &rc);
    const char *src = "__kernel void add(__global const float* a, __global const float* b, __global float* c, int n) { int i = get_global_id(0); if (i < n) c[i] = a[i] + b[i]; }";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &rc);
    rc = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) { char log[4096]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL); printf("build failed: %s\n", log); return 1; }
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
