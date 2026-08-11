/* benchmark: int8 (Q4_0->i8 x q8_0) tiled GEMM on the Adreno */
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
static void *clh;
/* Q4_0 -> int8 (values -8..7) column-major [K][N] + fp16 d4 scales [N][nb] */
static void dequant_q4_i8(const uint8_t *w, signed char *out, unsigned short *scales, int M, int N) {
    const int nb = M / 32;
    for (int n = 0; n < N; n++) {
        const uint8_t *col = w + (size_t)n * nb * 18;
        signed char *oc = out + (size_t)n * M;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = col + (size_t)b * 18;
            unsigned short d; memcpy(&d, blk, 2);
            scales[n * nb + b] = d;
            const uint8_t *qs = blk + 2;
            for (int j = 0; j < 16; j++) {
                oc[b*32 + j] = (signed char)((qs[j] & 0x0F) - 8);
                oc[b*32 + j + 16] = (signed char)((qs[j] >> 4) - 8);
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
    LOAD(clSetKernelArg); LOAD(clEnqueueNDRangeKernel); LOAD(clFinish); LOAD(clEnqueueReadBuffer); LOAD(clGetProgramBuildInfo);
    cl_platform_id plat; cl_uint n = 0; clGetPlatformIDs(1, &plat, &n);
    cl_device_id dev; cl_uint nd = 0; clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, NULL);
    const int T = 512, M = 2048, N = 10752, nb = M / 32;
    /* weights Q4_0 -> int8 + scales */
    size_t wbytes = (size_t)N * nb * 18;
    unsigned char *w = malloc(wbytes);
    for (size_t i = 0; i < wbytes; i += 18) { unsigned short d = 0x3c00; memcpy(w + i, &d, 2); for (int j = 2; j < 18; j++) w[i + j] = (unsigned char)(rand() & 0xFF); }
    signed char *wi = malloc((size_t)N * M);
    unsigned short *ws = malloc((size_t)N * nb * 2);
    dequant_q4_i8(w, wi, ws, M, N);
    /* activations q8_0: int8 qs [T][M] + fp16 d8 scales [T][nb] */
    signed char *xa = malloc((size_t)T * M);
    unsigned short *xs = malloc((size_t)T * nb * 2);
    srand(7);
    for (int t = 0; t < T; t++) {
        for (int b = 0; b < nb; b++) {
            xs[t * nb + b] = 0x3c00; /* 1.0 */
            for (int j = 0; j < 32; j++) xa[(size_t)t * M + b*32 + j] = (signed char)(rand() % 200 - 100);
        }
    }
    const char *src =
        "#define T_TILE 16\n#define N_TILE 64\n#define K_TILE 32\n"
        "int hsum8i(int8 f) { return f.s0+f.s1+f.s2+f.s3+f.s4+f.s5+f.s6+f.s7; }\n"
        "int hsum4i(int4 f) { return f.s0+f.s1+f.s2+f.s3; }\n"
        "__kernel void gemm(__global const char *A, __global const char *B,\n"
        "                   __global const half *Asc, __global const half *Bsc,\n"
        "                   __global float *C, int T, int K, int N, int nb) {\n"
        "  __local char Bs[K_TILE][N_TILE];\n"
        "  int gt = get_group_id(0), gn = get_group_id(1);\n"
        "  int t = gt * T_TILE + get_local_id(0);\n"
        "  int n0 = gn * N_TILE;\n"
        "  float acc = 0.0f;\n"
        "  if (t < T && n0 < N) {\n"
        "    for (int k0 = 0; k0 < K; k0 += K_TILE) {\n"
        "      barrier(CLK_LOCAL_MEM_FENCE);\n"
        "      for (int i = get_local_id(0); i < K_TILE; i += 16)\n"
        "        for (int j = get_local_id(1); j < N_TILE; j += 16) {\n"
        "          int col = n0 + j;\n"
        "          if (col < N) Bs[i][j] = B[(size_t)col * K + k0 + i];\n"
        "        }\n"
        "      barrier(CLK_LOCAL_MEM_FENCE);\n"
        "      const __global char *arow = A + (size_t)t * K + k0;\n"
        "      int cbase = get_local_id(1) * 4;\n"
        "      /* 4 output columns; accumulate int32 per column */\n"
        "      int4 s0 = (int4)0, s1 = (int4)0, s2 = (int4)0, s3 = (int4)0;\n"
        "      for (int k = 0; k < K_TILE; k += 8) {\n"
        "        char8 av = vload8(0, arow + k);\n"
        "        int8 ai = convert_int8(av);\n"
        "        s0 += (int4)(ai.s0,ai.s2,ai.s4,ai.s6) * (int4)((int)Bs[k][cbase],(int)Bs[k][cbase+2],(int)Bs[k][cbase+4],(int)Bs[k][cbase+6]);\n"
        "        s1 += (int4)(ai.s0,ai.s2,ai.s4,ai.s6) * (int4)((int)Bs[k][cbase+8],(int)Bs[k][cbase+10],(int)Bs[k][cbase+12],(int)Bs[k][cbase+14]);\n"
        "        s2 += (int4)(ai.s0,ai.s2,ai.s4,ai.s6) * (int4)((int)Bs[k][cbase+16],(int)Bs[k][cbase+18],(int)Bs[k][cbase+20],(int)Bs[k][cbase+22]);\n"
        "        s3 += (int4)(ai.s0,ai.s2,ai.s4,ai.s6) * (int4)((int)Bs[k][cbase+24],(int)Bs[k][cbase+26],(int)Bs[k][cbase+28],(int)Bs[k][cbase+30]);\n"
        "        s0 += (int4)(ai.s1,ai.s3,ai.s5,ai.s7) * (int4)((int)Bs[k][cbase+1],(int)Bs[k][cbase+3],(int)Bs[k][cbase+5],(int)Bs[k][cbase+7]);\n"
        "        s1 += (int4)(ai.s1,ai.s3,ai.s5,ai.s7) * (int4)((int)Bs[k][cbase+9],(int)Bs[k][cbase+11],(int)Bs[k][cbase+13],(int)Bs[k][cbase+15]);\n"
        "        s2 += (int4)(ai.s1,ai.s3,ai.s5,ai.s7) * (int4)((int)Bs[k][cbase+17],(int)Bs[k][cbase+19],(int)Bs[k][cbase+21],(int)Bs[k][cbase+23]);\n"
        "        s3 += (int4)(ai.s1,ai.s3,ai.s5,ai.s7) * (int4)((int)Bs[k][cbase+25],(int)Bs[k][cbase+27],(int)Bs[k][cbase+29],(int)Bs[k][cbase+31]);\n"
        "      }\n"
        "      int kb = k0 / 32;\n"
        "      float d8 = (float)Asc[t * nb + kb];\n"
        "      int c = n0 + cbase;\n"
        "      if (c+0 < N) acc += (float)(hsum4i(s0)) * d8 * (float)Bsc[c+0 >= N ? 0 : c+0 < N ? (c+0)*nb+kb : 0];\n"
        "    }\n"
        "    int c = n0 + get_local_id(1) * 4;\n"
        "    if (c+0 < N) C[(size_t)t * N + c+0] = acc;\n"
        "  }\n"
        "}\n";
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, NULL);
    cl_int rc = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) { char log[8192]; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL); printf("build failed:\n%s\n", log); return 1; }
    cl_kernel k = clCreateKernel(prog, "gemm", &rc);
    cl_mem mw = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)N*M, wi, NULL);
    cl_mem mx = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)T*M, xa, NULL);
    cl_mem mws = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)N*nb*2, ws, NULL);
    cl_mem mxs = clCreateBuffer(ctx, CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR, (size_t)T*nb*2, xs, NULL);
    cl_mem my = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)T*N*4, NULL, NULL);
    clSetKernelArg(k, 0, sizeof(mx), &mx); clSetKernelArg(k, 1, sizeof(mw), &mw);
    clSetKernelArg(k, 2, sizeof(mxs), &mxs); clSetKernelArg(k, 3, sizeof(mws), &mws);
    clSetKernelArg(k, 4, sizeof(my), &my);
    int Td = T, Kd = M, Nd = N, nbd = nb;
    clSetKernelArg(k, 5, sizeof(int), &Td); clSetKernelArg(k, 6, sizeof(int), &Kd); clSetKernelArg(k, 7, sizeof(int), &Nd); clSetKernelArg(k, 8, sizeof(int), &nbd);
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
    printf("int8 GEMM T=%d K=%d N=%d: %.2f ms/call = %.1f GFLOPs\n", T, M, N, dt/ITER*1e3, macs/dt/1e9);
    return 0;
}
