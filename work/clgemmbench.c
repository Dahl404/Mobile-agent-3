/* benchmark: tiled fp16 GEMM (pre-dequantized weights) on the Adreno */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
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
/* host-side Q4_0 -> fp16 dequant of a column-major [M][N] weight matrix */
static void dequant_q4_f16(const uint8_t *w, unsigned short *out, int M, int N) {
    const int nb = M / 32;
    /* parallel over columns */
    #pragma omp parallel for num_threads(8)
    for (int n = 0; n < N; n++) {
        const uint8_t *col = w + (size_t)n * nb * 18;
        unsigned short *oc = out + (size_t)n * M;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = col + (size_t)b * 18;
            unsigned short d; memcpy(&d, blk, 2);
            const uint8_t *qs = blk + 2;
            for (int j = 0; j < 16; j++) {
                float v0 = (float)((qs[j] & 0x0F) - 8);
                float v1 = (float)((qs[j] >> 4) - 8);
                __fp16 h0 = (__fp16)(v0), h1 = (__fp16)(v1);
                memcpy(&oc[b*32 + j], &h0, 2);
                memcpy(&oc[b*32 + j + 16], &h1, 2);
            }
        }
    }
}
int main(void) {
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
    const int T = 512, M = 2048, N = 10752, nb = M / 32;
    /* weights: Q4_0 -> fp16 (column-major [K][N]) */
    size_t wbytes = (size_t)N * nb * 18;
    unsigned char *w = malloc(wbytes);
    for (size_t i = 0; i < wbytes; i += 18) { unsigned short d = 0x3c00; memcpy(w + i, &d, 2); for (int j = 2; j < 18; j++) w[i + j] = (unsigned char)(rand() & 0xFF); }
    unsigned short *wf = malloc((size_t)N * M * 2);
    dequant_q4_f16(w, wf, M, N);
    /* activations fp16 [T][M] */
    unsigned short *xf = malloc((size_t)T * M * 2);
    __fp16 *xh = (__fp16 *)xf;
    for (size_t i = 0; i < (size_t)T*M; i++) xh[i] = (__fp16)((float)(rand()%2000-1000)/1000.0f);
    const char *src =
        "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
        "#define T_TILE 16\n#define N_TILE 64\n#define K_TILE 32\n"
        "float hsum8(float8 f) { return f.s0+f.s1+f.s2+f.s3+f.s4+f.s5+f.s6+f.s7; }\n"
        "__kernel void gemm(__global const half *A, __global const half *B, __global float *C, int T, int K, int N) {\n"
        "  __local half Bs[K_TILE][N_TILE];\n"
        "  int gt = get_group_id(0), gn = get_group_id(1);\n"
        "  int t = gt * T_TILE + get_local_id(0);\n"
        "  int n0 = gn * N_TILE;\n"
        "  float8 acc0 = (float8)0.0f, acc1 = (float8)0.0f, acc2 = (float8)0.0f, acc3 = (float8)0.0f;\n"
        "  if (t < T && n0 < N) {\n"
        "    for (int k0 = 0; k0 < K; k0 += K_TILE) {\n"
        "      barrier(CLK_LOCAL_MEM_FENCE);\n"
        "      for (int i = get_local_id(0); i < K_TILE; i += 16)\n"
        "        for (int j = get_local_id(1); j < N_TILE; j += 16) {\n"
        "          int col = n0 + j;\n"
        "          if (col < N) Bs[i][j] = B[(size_t)col * K + k0 + i];\n"
        "        }\n"
        "      barrier(CLK_LOCAL_MEM_FENCE);\n"
        "      const __global half *arow = A + (size_t)t * K + k0;\n"
        "      for (int k = 0; k < K_TILE; k += 8) {\n"
        "        half8 av = vload8(0, arow + k);\n"
        "        float8 af = convert_float8(av);\n"
        "        int cbase = get_local_id(1) * 4;\n"
        "        acc0 += af * convert_float8(vload8(0, &Bs[k][cbase]));\n"
        "        acc1 += af * convert_float8(vload8(0, &Bs[k][cbase+8]));\n"
        "        acc2 += af * convert_float8(vload8(0, &Bs[k][cbase+16]));\n"
        "        acc3 += af * convert_float8(vload8(0, &Bs[k][cbase+24]));\n"
        "      }\n"
        "    }\n"
        "    int c = n0 + get_local_id(1) * 4;\n"
        "    if (c+0 < N) C[(size_t)t * N + c+0] = hsum8(acc0);\n"
        "    if (c+1 < N) C[(size_t)t * N + c+1] = hsum8(acc1);\n"
        "    if (c+2 < N) C[(size_t)t * N + c+2] = hsum8(acc2);\n"
        "    if (c+3 < N) C[(size_t)t * N + c+3] = hsum8(acc3);\n"
        "  }\n"
        "}\n";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, NULL);
    cl_int rc = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) { char log[8192]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL); printf("build failed:\n%s\n", log); return 1; }
    cl_kernel k = clCreateKernel(prog, "gemm", &rc);
    cl_mem mw = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)N*M*2, wf, NULL);
    cl_mem mx = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)T*M*2, xf, NULL);
    cl_mem my = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)T*N*4, NULL, NULL);
    clSetKernelArg(k, 0, sizeof(mx), &mx); clSetKernelArg(k, 1, sizeof(mw), &mw); clSetKernelArg(k, 2, sizeof(my), &my);
    int Td = T, Kd = M, Nd = N;
    clSetKernelArg(k, 3, sizeof(int), &Td); clSetKernelArg(k, 4, sizeof(int), &Kd); clSetKernelArg(k, 5, sizeof(int), &Nd);
    size_t lsz[2] = { 16, 16 };
    size_t gsz[2] = { ((T + 15)/16)*16, ((N + 63)/64)*64 };
    clEnqueueNDRangeKernel(q, k, 2, NULL, gsz, lsz, 0, NULL, NULL); clFinish(q);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int ITER = 50;
    for (int i = 0; i < ITER; i++) { clEnqueueNDRangeKernel(q, k, 2, NULL, gsz, lsz, 0, NULL, NULL); }
    clFinish(q);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
    double macs = (double)T * N * M * 2 * ITER;
    printf("tiled fp16 GEMM T=%d K=%d N=%d: %.2f ms/call = %.1f GFLOPs\n", T, M, N, dt/ITER*1e3, macs/dt/1e9);
    printf("=> per-ffn-up matmul %.1f ms => a 512-token prefill layer pass %.2f ms (90 matmuls) => ~%.0f tok/s prefill\n",
           dt/ITER*1e3, dt/ITER*1e3*4, T/(dt/ITER*1e3*4));
    float *y = malloc((size_t)T*N*4);
    clEnqueueReadBuffer(q, my, CL_TRUE, 0, (size_t)T*N*4, y, 0, NULL, NULL);
    printf("y[0][0]=%.2f y[511][0]=%.2f\n", y[0], y[(size_t)511*N]);
    return 0;
}
