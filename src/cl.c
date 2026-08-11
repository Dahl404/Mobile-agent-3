/* cl.c — OpenCL GPU engine (see cl.h). */
#include "cl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>
#include <CL/cl.h>

/* ---------------- ICD loader (dlopen + dlsym) ---------------- */
#define CLFN(ret, name, args) ret (*clf_##name) args
CLFN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id*, cl_uint*));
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
CLFN(cl_int, clEnqueueWriteBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*));
CLFN(cl_int, clEnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*));
CLFN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_program_build_info, size_t, void*, size_t*));
CLFN(cl_int, clReleaseMemObject, (cl_mem));
CLFN(cl_int, clReleaseKernel, (cl_kernel));
CLFN(cl_int, clReleaseProgram, (cl_program));
CLFN(cl_int, clReleaseCommandQueue, (cl_command_queue));
CLFN(cl_int, clReleaseContext, (cl_context));
CLFN(void*, clGetExtensionFunctionAddress, (const char*));
static void *clh = NULL;
static int cl_loaded = 0;
#define LOAD(s) do { *(void**)&clf_##s = dlsym(clh, #s); if (!*(void**)&clf_##s) { cl_loaded = 0; return -1; } } while (0)
#define clGetPlatformIDs clf_clGetPlatformIDs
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
#define clEnqueueWriteBuffer clf_clEnqueueWriteBuffer
#define clEnqueueReadBuffer clf_clEnqueueReadBuffer
#define clGetProgramBuildInfo clf_clGetProgramBuildInfo
#define clReleaseMemObject clf_clReleaseMemObject
#define clReleaseKernel clf_clReleaseKernel
#define clReleaseProgram clf_clReleaseProgram
#define clReleaseCommandQueue clf_clReleaseCommandQueue
#define clReleaseContext clf_clReleaseContext
#define clGetExtensionFunctionAddress clf_clGetExtensionFunctionAddress

static int cl_load_icd(void) {
    if (cl_loaded) return 0;
    /* the Android linker namespace blocks /vendor/lib64; the vendor libs
       are copied into work/cl/ at build time and dlopen'd from there.
       The driver must be primed first so its deps are global when the ICD
       shim loads. */
    const char *base = "/data/data/com.termux/files/home/projects/mobile-agent-3/work/cl";
    char drv[512], icd[512];
    snprintf(drv, sizeof(drv), "%s/libOpenCL_adreno.so", base);
    snprintf(icd, sizeof(icd), "%s/libOpenCL.so", base);
    dlopen(drv, RTLD_NOW | RTLD_GLOBAL);
    clh = dlopen(icd, RTLD_NOW | RTLD_GLOBAL);
    if (!clh) return -1;
    cl_loaded = 1;
    LOAD(clGetPlatformIDs); LOAD(clGetDeviceIDs); LOAD(clGetDeviceInfo);
    LOAD(clCreateContext); LOAD(clCreateCommandQueue); LOAD(clCreateProgramWithSource);
    LOAD(clBuildProgram); LOAD(clCreateKernel); LOAD(clCreateBuffer); LOAD(clSetKernelArg);
    LOAD(clEnqueueNDRangeKernel); LOAD(clFinish); LOAD(clEnqueueWriteBuffer); LOAD(clEnqueueReadBuffer);
    LOAD(clGetProgramBuildInfo); LOAD(clReleaseMemObject); LOAD(clReleaseKernel);
    LOAD(clReleaseProgram); LOAD(clReleaseCommandQueue); LOAD(clReleaseContext);
    LOAD(clGetExtensionFunctionAddress);
    return 0;
}

/* ---------------- kernels ---------------- */
static const char *CL_SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#define TT 16\n#define NT 128\n#define KC 64\n"
"float hsum8(float8 f) { return f.s0+f.s1+f.s2+f.s3+f.s4+f.s5+f.s6+f.s7; }\n"
"__kernel void gemm(__global const half *A, __global const half *B, __global float *C, int T, int K, int N) {\n"
"  __local half Bs[NT][KC];\n"
"  int t = get_group_id(0) * TT + get_local_id(0);\n"
"  int n0 = get_group_id(1) * NT;\n"
"  int cbase = get_local_id(1) * 8;\n"
"  half8 acc0 = (half8)0.0h, acc1 = (half8)0.0h, acc2 = (half8)0.0h, acc3 = (half8)0.0h;\n"
"  half8 acc4 = (half8)0.0h, acc5 = (half8)0.0h, acc6 = (half8)0.0h, acc7 = (half8)0.0h;\n"
"  for (int k0 = 0; k0 < K; k0 += KC) {\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int j = get_local_id(0); j < NT; j += 16)\n"
"      for (int i = get_local_id(1); i < KC; i += 16) {\n"
"        int col = n0 + j;\n"
"        if (col < N) Bs[j][i] = B[(size_t)col * K + k0 + i];\n"
"      }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (t < T && n0 < N) {\n"
"      const __global half *arow = A + (size_t)t * K + k0;\n"
"      for (int k = 0; k < KC; k += 8) {\n"
"        half8 av = vload8(0, arow + k);\n"
"        acc0 += av * vload8(0, &Bs[cbase+0][k]);\n"
"        acc1 += av * vload8(0, &Bs[cbase+1][k]);\n"
"        acc2 += av * vload8(0, &Bs[cbase+2][k]);\n"
"        acc3 += av * vload8(0, &Bs[cbase+3][k]);\n"
"        acc4 += av * vload8(0, &Bs[cbase+4][k]);\n"
"        acc5 += av * vload8(0, &Bs[cbase+5][k]);\n"
"        acc6 += av * vload8(0, &Bs[cbase+6][k]);\n"
"        acc7 += av * vload8(0, &Bs[cbase+7][k]);\n"
"      }\n"
"      int c = n0 + cbase;\n"
"      if (c+0 < N) C[(size_t)t * N + c+0] = hsum8(convert_float8(acc0));\n"
"      if (c+1 < N) C[(size_t)t * N + c+1] = hsum8(convert_float8(acc1));\n"
"      if (c+2 < N) C[(size_t)t * N + c+2] = hsum8(convert_float8(acc2));\n"
"      if (c+3 < N) C[(size_t)t * N + c+3] = hsum8(convert_float8(acc3));\n"
"      if (c+4 < N) C[(size_t)t * N + c+4] = hsum8(convert_float8(acc4));\n"
"      if (c+5 < N) C[(size_t)t * N + c+5] = hsum8(convert_float8(acc5));\n"
"      if (c+6 < N) C[(size_t)t * N + c+6] = hsum8(convert_float8(acc6));\n"
"      if (c+7 < N) C[(size_t)t * N + c+7] = hsum8(convert_float8(acc7));\n"
"    }\n"
"  }\n"
"}\n"
"__kernel void lmhead(__global const half *x, __global const half *emb, __global float *logits, int K) {\n"
"  int v = get_global_id(0);\n"
"  const __global half *col = emb + (size_t)v * K;\n"
"  float8 acc = (float8)0.0f;\n"
"  for (int k = 0; k < K; k += 8)\n"
"    acc += convert_float8(vload8(0, x + k)) * convert_float8(vload8(0, col + k));\n"
"  logits[v] = hsum8(acc);\n"
"}\n";

/* ---------------- fp16 conversion helpers ---------------- */
static inline unsigned short f32_to_f16(float f) {
#if defined(__aarch64__)
    __fp16 h = (__fp16)f;
    unsigned short s; memcpy(&s, &h, 2);
    return s;
#else
    return float_to_half(f);
#endif
}

/* pre-dequant a Q4_0 [M][N] column-major weight matrix to fp16 */
static void dequant_q4_f16(const uint8_t *w, unsigned short *out, int M, int N) {
    const int nb = M / 32;
    for (int n = 0; n < N; n++) {
        const uint8_t *col = w + (size_t)n * nb * 18;
        unsigned short *oc = out + (size_t)n * M;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = col + (size_t)b * 18;
            unsigned short d; memcpy(&d, blk, 2);
            float df = half_to_float(d);
            const uint8_t *qs = blk + 2;
            for (int j = 0; j < 16; j++) {
                oc[b*32 + j]      = f32_to_f16(df * (float)((qs[j] & 0x0F) - 8));
                oc[b*32 + j + 16] = f32_to_f16(df * (float)((qs[j] >> 4) - 8));
            }
        }
    }
}

/* pre-dequant a Q6_K [M][N] column-major weight matrix to fp16 */
static void dequant_q6_f16(const block_q6_k *w, unsigned short *out, int M, int N) {
    const int nb = M / QK6_K;
    for (int n = 0; n < N; n++) {
        const block_q6_k *col = w + (size_t)n * nb;
        unsigned short *oc = out + (size_t)n * M;
        for (int b = 0; b < nb; b++) {
            const block_q6_k *blk = col + b;
            const float d = half_to_float(blk->d);
            const uint8_t *ql = blk->ql, *qh = blk->qh;
            const int8_t *sc = blk->scales;
            for (int h = 0; h < 2; h++) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    float v1 = d * sc[is + 0] * ((int8_t)((ql[l+0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    float v2 = d * sc[is + 2] * ((int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    float v3 = d * sc[is + 4] * ((int8_t)((ql[l+0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    float v4 = d * sc[is + 6] * ((int8_t)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    oc[b*QK6_K + h*128 + l + 0]  = f32_to_f16(v1);
                    oc[b*QK6_K + h*128 + l + 32] = f32_to_f16(v2);
                    oc[b*QK6_K + h*128 + l + 64] = f32_to_f16(v3);
                    oc[b*QK6_K + h*128 + l + 96] = f32_to_f16(v4);
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
    }
}

/* ---------------- init ---------------- */
static int wtab_add(cl_engine_t *e, uint8_t *w, int M, int N) {
    if (e->n_wtab >= e->wtab_cap) {
        e->wtab_cap = e->wtab_cap ? e->wtab_cap * 2 : 64;
        e->wtab = realloc(e->wtab, sizeof(cl_weight_t) * e->wtab_cap);
    }
    cl_weight_t *cw = &e->wtab[e->n_wtab++];
    cw->w = w;
    cw->M = M;
    cw->N = N;
    cw->f16 = malloc((size_t)M * N * 2);
    dequant_q4_f16(w, cw->f16, M, N);
    cw->buf = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                             (size_t)M * N * 2, cw->f16, NULL);
    return 0;
}

int cl_init(cl_engine_t *e, qma_t *m) {
    memset(e, 0, sizeof(*e));
    e->ok = 0;
    if (cl_load_icd() != 0) { fprintf(stderr, "cl: ICD load failed\n"); return -1; }
    cl_platform_id plat; cl_uint np = 0;
    cl_int prc = clGetPlatformIDs(1, &plat, &np);
    if (prc != CL_SUCCESS || np < 1) { fprintf(stderr, "cl: no platform (rc=%d)\n", prc); return -1; }
    cl_device_id dev; cl_uint nd = 0;
    if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || nd < 1) return -1;
    e->ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    if (!e->ctx) return -1;
    e->q = clCreateCommandQueue(e->ctx, dev, 0, NULL);
    if (!e->q) return -1;
    e->prog = clCreateProgramWithSource(e->ctx, 1, &CL_SRC, NULL, NULL);
    cl_int rc = clBuildProgram(e->prog, 1, &dev, NULL, NULL, NULL);
    if (rc != CL_SUCCESS) {
        char log[8192]; clGetProgramBuildInfo(e->prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
        fprintf(stderr, "cl: kernel build failed:\n%s\n", log);
        return -1;
    }
    e->k_gemm = clCreateKernel(e->prog, "gemm", &rc);
    e->k_lmhead = clCreateKernel(e->prog, "lmhead", &rc);
    if (!e->k_gemm || !e->k_lmhead) return -1;

    /* pre-dequant all Q4_0 weight tensors + the Q6_K embedding.
       MA3_CL_MIN=1 limits to the first tensor (test footprint). */
    const model_config_t *c = &m->cfg;
    int min_mode = getenv("MA3_CL_MIN") != NULL;
    int wcount = 0;
    for (int il = 0; il < (int)c->n_layer; il++) {
        wtab_add(e, m->layers[il].ffn_gate, (int)c->n_embd, (int)c->n_ff);
        wcount++;
        if (min_mode) break;
        wtab_add(e, m->layers[il].ffn_up,   (int)c->n_embd, (int)c->n_ff);
        wtab_add(e, m->layers[il].ffn_down, (int)c->n_ff,   (int)c->n_embd);
        if (c->head_count_kv[il] > 0) {
            int n_kv = (int)c->head_count_kv[il];
            wtab_add(e, m->layers[il].wq, (int)c->n_embd, (int)c->n_embd);
            wtab_add(e, m->layers[il].wk, (int)c->n_embd, n_kv * (int)c->n_embd_head);
            wtab_add(e, m->layers[il].wv, (int)c->n_embd, n_kv * (int)c->n_embd_head);
            wtab_add(e, m->layers[il].wo, (int)c->n_embd, (int)c->n_embd);
        } else {
            wtab_add(e, m->layers[il].conv_in_proj, (int)c->n_embd, 3 * (int)c->n_embd);
            wtab_add(e, m->layers[il].conv_out_proj, (int)c->n_embd, (int)c->n_embd);
        }
        if (wcount >= 8 && min_mode) break;
    }
    /* embedding (Q6_K) for the lm head */
    e->emb_q6 = m->token_embd;
    e->n_vocab = m->n_vocab;
    e->n_embd = (int)c->n_embd;
    if (!min_mode) {
        e->emb_f16 = malloc((size_t)c->n_embd * m->n_vocab * 2);
        dequant_q6_f16((const block_q6_k *)m->token_embd, e->emb_f16, (int)c->n_embd, m->n_vocab);
        e->m_emb = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                                  (size_t)c->n_embd * m->n_vocab * 2, e->emb_f16, NULL);
    }

    /* scratch buffers */
    e->act_cap = (size_t)512 * c->n_embd * 2;
    e->act_f16 = malloc(e->act_cap);
    e->out_cap = (size_t)512 * c->n_ff * 4;
    e->out_f32 = malloc(e->out_cap);
    e->m_act = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, e->act_cap, NULL, NULL);
    e->m_out = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, e->out_cap, NULL, NULL);

    fprintf(stderr, "qma: OpenCL GPU ready (Adreno) — %d weight tensors pre-dequantized\n", e->n_wtab);
    e->ok = 1;
    return 0;
}

int cl_ok(const cl_engine_t *e) { return e && e->ok; }

void cl_free(cl_engine_t *e) {
    if (!e) return;
    if (e->m_emb) clReleaseMemObject(e->m_emb);
    if (e->m_out) clReleaseMemObject(e->m_out);
    if (e->m_act) clReleaseMemObject(e->m_act);
    for (int i = 0; i < e->n_wtab; i++) {
        if (e->wtab[i].buf) clReleaseMemObject(e->wtab[i].buf);
        free(e->wtab[i].f16);
    }
    free(e->wtab);
    free(e->emb_f16);
    free(e->act_f16);
    free(e->out_f32);
    if (e->k_lmhead) clReleaseKernel(e->k_lmhead);
    if (e->k_gemm) clReleaseKernel(e->k_gemm);
    if (e->prog) clReleaseProgram(e->prog);
    if (e->q) clReleaseCommandQueue(e->q);
    if (e->ctx) clReleaseContext(e->ctx);
    memset(e, 0, sizeof(*e));
}

/* ---------------- matmul ---------------- */
static cl_weight_t *wtab_find(cl_engine_t *e, const uint8_t *w) {
    for (int i = 0; i < e->n_wtab; i++)
        if (e->wtab[i].w == w) return &e->wtab[i];
    return NULL;
}

int cl_matmul_q4(cl_engine_t *e, const uint8_t *w, int M, int N, int T,
                 const float *x, float *y) {
    if (!e->ok) return -1;
    cl_weight_t *cw = wtab_find(e, w);
    if (!cw || cw->M != M || cw->N != N) return -1;
    if ((size_t)T * M * 2 > e->act_cap || (size_t)T * N * 4 > e->out_cap) return -1;
    /* activations f32 -> f16, upload */
    for (int i = 0; i < T * M; i++) e->act_f16[i] = f32_to_f16(x[i]);
    clEnqueueWriteBuffer(e->q, e->m_act, CL_FALSE, 0, (size_t)T * M * 2, e->act_f16, 0, NULL, NULL);
    clSetKernelArg(e->k_gemm, 0, sizeof(cl_mem), &e->m_act);
    clSetKernelArg(e->k_gemm, 1, sizeof(cl_mem), &cw->buf);
    clSetKernelArg(e->k_gemm, 2, sizeof(cl_mem), &e->m_out);
    int Td = T, Kd = M, Nd = N;
    clSetKernelArg(e->k_gemm, 3, sizeof(int), &Td);
    clSetKernelArg(e->k_gemm, 4, sizeof(int), &Kd);
    clSetKernelArg(e->k_gemm, 5, sizeof(int), &Nd);
    size_t lsz[2] = { 16, 16 };
    size_t gsz[2] = { ((size_t)T + 15) / 16 * 16, ((size_t)N + 63) / 64 * 64 };
    cl_int rc = clEnqueueNDRangeKernel(e->q, e->k_gemm, 2, NULL, gsz, lsz, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return -1;
    clFinish(e->q);
    clEnqueueReadBuffer(e->q, e->m_out, CL_TRUE, 0, (size_t)T * N * 4, y, 0, NULL, NULL);
    return 0;
}

int cl_lm_head(cl_engine_t *e, const float *x, float *logits) {
    if (!e->ok) return -1;
    const int K = e->n_embd;
    if ((size_t)K * 2 > e->act_cap) return -1;
    for (int i = 0; i < K; i++) e->act_f16[i] = f32_to_f16(x[i]);
    clEnqueueWriteBuffer(e->q, e->m_act, CL_FALSE, 0, (size_t)K * 2, e->act_f16, 0, NULL, NULL);
    clSetKernelArg(e->k_lmhead, 0, sizeof(cl_mem), &e->m_act);
    clSetKernelArg(e->k_lmhead, 1, sizeof(cl_mem), &e->m_emb);
    clSetKernelArg(e->k_lmhead, 2, sizeof(cl_mem), &e->m_out);
    int Kd = K;
    clSetKernelArg(e->k_lmhead, 3, sizeof(int), &Kd);
    size_t gsz = ((size_t)e->n_vocab + 255) / 256 * 256;
    cl_int rc = clEnqueueNDRangeKernel(e->q, e->k_lmhead, 1, NULL, &gsz, NULL, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return -1;
    clFinish(e->q);
    clEnqueueReadBuffer(e->q, e->m_out, CL_TRUE, 0, (size_t)e->n_vocab * 4, logits, 0, NULL, NULL);
    return 0;
}
