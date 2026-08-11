/* benchmark: Q4_0 dequant + fp16 matmul on the Adreno */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include <CL/cl.h>
#define CLFN(ret, name, args) ret (*clf_##name) args
CLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id*, cl_uint*));
CLFN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*));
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
CLFN(cl_int, clReleaseMemObject, (cl_mem));
#define LOAD(s) do { *(void**)&clf_##s = dlsym(clh, #s); if (!*(void**)&clf_##s) { printf("missing " #s "\n"); return 1; } } while (0)
#define clGetPlatformIDs clf_clGetPlatformIDs
#define clGetDeviceIDs clf_clGetDeviceIDs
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
#define clReleaseMemObject clf_clReleaseMemObject
static void *clh;
int main(int argc, char **argv) {
    dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL_adreno.so", RTLD_NOW | RTLD_GLOBAL);
    clh = dlopen("/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl/libOpenCL.so", RTLD_NOW | RTLD_GLOBAL);
    if (!clh) return 1;
    LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clCreateContext); LOAD(clCreateCommandQueue);
    LOAD(clCreateProgramWithSource); LOAD(clBuildProgram); LOAD(clCreateKernel); LOAD(clCreateBuffer);
    LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel); LOAD(clFinish); LOAD(clEnqueueReadBuffer);
    LOAD(clGetProgramBuildInfo); LOAD(clReleaseMemObject);
    cl_platform_id plat; cl_uint n = 0; clGetPlatformIDs(1, &plat, &n);
    cl_device_id dev; cl_uint nd = 0; clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, NULL);
    /* one FFN layer: T=512, M=2048, N=10752 (up proj) */
    const int T = 512, M = 2048, N = 10752, nb = M / 32;
    /* weights: N columns x nb blocks x 18 bytes */
    size_t wbytes = (size_t)N * nb * 18;
    unsigned char *w = malloc(wbytes);
    for (size_t i = 0; i < wbytes; i += 18) { /* fake: d=0x3c00 (1.0), nibbles random */
        unsigned short d = 0x3c00; memcpy(w + i, &d, 2);
        for (int j = 2; j < 18; j++) w[i + j] = (unsigned char)(rand() & 0xFF);
    }
    /* activations: T x M f16 (converted) */
    unsigned short *xf = malloc((size_t)T * M * 2);
    for (size_t i = 0; i < (size_t)T*M; i++) { float v = (float)(rand()%2000-1000)/1000.0f; xf[i] = (unsigned short)0; /* set below */ }
    /* fill f16 via a cast trick in C: use __fp16 */
    __fp16 *xh = (__fp16 *)xf;
    for (size_t i = 0; i < (size_t)T*M; i++) xh[i] = (__fp16)((float)(rand()%2000-1000)/1000.0f);
    const char *src =
        "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
        "float hsum(float16 f) {\n"
        "  return f.s0+f.s1+f.s2+f.s3+f.s4+f.s5+f.s6+f.s7+f.s8+f.s9+f.sa+f.sb+f.sc+f.sd+f.se+f.sf;\n"
        "}\n"
        "__kernel void q4m(__global const uchar *w, __global const half *x, __global float *y, int T, int N, int nb) {\n"
        "  int t = get_global_id(0);\n"
        "  int n = get_global_id(1);\n"
        "  if (t >= T || n >= N) return;\n"
        "  const __global uchar *col = w + (size_t)n * nb * 18;\n"
        "  const __global half *xr = x + (size_t)t * 2048;\n"
        "  float acc = 0.0f;\n"
        "  for (int b = 0; b < nb; b++) {\n"
        "    half d = *(__global half *)(col + b * 18);\n"
        "    const __global uchar *qs = col + b * 18 + 2;\n"
        "    uchar16 q = vload16(0, qs);\n"
        "    uchar16 lo = q & (uchar16)0x0F;\n"
        "    uchar16 hi = q >> (uchar16)4;\n"
        "    half16 wl = convert_half16(convert_short16(lo)) - (half16)8.0h;\n"
        "    half16 wh = convert_half16(convert_short16(hi)) - (half16)8.0h;\n"
        "    half16 xl = vload16(0, xr + b*32);\n"
        "    half16 xh2 = vload16(0, xr + b*32 + 16);\n"
        "    half16 pl = wl * xl;\n"
        "    half16 ph = wh * xh2;\n"
        "    acc += (float)d * (hsum(convert_float16(pl)) + hsum(convert_float16(ph)));\n"
        "  }\n"
        "  y[(size_t)t * N + n] = acc;\n"
        "}\n";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, NULL);
    cl_int rc = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) { char log[8192]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL); printf("build failed:\n%s\n", log); return 1; }
    cl_kernel k = clCreateKernel(prog, "q4m", &rc);
    cl_mem mw = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, wbytes, w, NULL);
    cl_mem mx = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)T*M*2, xf, NULL);
    cl_mem my = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)T*N*4, NULL, NULL);
    clSetKernelArg(k, 0, sizeof(mw), &mw); clSetKernelArg(k, 1, sizeof(mx), &mx); clSetKernelArg(k, 2, sizeof(my), &my);
    int Td = T, Nd = N, nbd = nb;
    clSetKernelArg(k, 3, sizeof(int), &Td); clSetKernelArg(k, 4, sizeof(int), &Nd); clSetKernelArg(k, 5, sizeof(int), &nbd);
    size_t gz[2] = { T, N };
    /* warmup */
    clEnqueueNDRangeKernel(q, k, 2, NULL, gz, NULL, 0, NULL, NULL); clFinish(q);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int ITER = 20;
    for (int i = 0; i < ITER; i++) { clEnqueueNDRangeKernel(q, k, 2, NULL, gz, NULL, 0, NULL, NULL); }
    clFinish(q);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
    double macs = (double)T * N * M * 2 * ITER;
    printf("q4 fp16 matmul T=%d M=%d N=%d: %.2f ms/call = %.1f GFLOPs\n", T, M, N, dt/ITER*1e3, macs/dt/1e9);
    printf("=> prefill estimate: %.0f tok/s for this layer (one of ~90 layer-matmuls per 512-chunk)\n", T/(dt/ITER));
    /* sanity: read a few outputs */
    float *y = malloc((size_t)T*N*4);
    clEnqueueReadBuffer(q, my, CL_TRUE, 0, (size_t)T*N*4, y, 0, NULL, NULL);
    printf("y[0][0]=%.2f y[0][1]=%.2f y[511][10751]=%.2f\n", y[0], y[1], y[(size_t)511*N+10751]);
    return 0;
}
