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
/* Production llama.cpp "noshuffle" GEMM shape: 8x4 thread tile,
 * vector-scalar dequant (no per-element converts), half8 accumulators,
 * zero barriers, Adreno full-wave subgroup. Weights: q[K/4][N] ushorts
 * (nibble j = weight k=4q+j), d[K/32][N] half scales. B is [K][Tpad]
 * fp16 halves (transposed activations). Output C[T][N] fp32 row-major. */
static const char *CL_SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"__kernel void prep_act(__global const float *x, __global half *xt, int T, int M, int Tpad) {\n"
"  int id = get_global_id(0);\n"
"  if (id >= M * Tpad) return;\n"
"  int t = id % Tpad;\n"
"  int m = id / Tpad;\n"
"  xt[id] = (t < T) ? (half)x[(size_t)t * M + m] : 0.0h;\n"
"}\n"
"__kernel void gemm_q4(__global const ushort *q, __global const half *d,\n"
"                     __global const half *B, __global float *C,\n"
"                     int N, int Tpad, int K, int T) {\n"
"  int gy = get_global_id(0);\n"
"  int gx = get_global_id(1);\n"
"  half8 c0 = (half8)0.0h, c1 = (half8)0.0h, c2 = (half8)0.0h, c3 = (half8)0.0h;\n"
"  const __global half *Bk = B + (size_t)(gy << 3);\n"
"  const __global ushort *qk = q + (gx << 2);\n"
"  const __global half *dk = d + (gx << 2);\n"
"  for (int i = 0; i < K; i += 4) {\n"
"    ushort4 bits = vload4(0, qk + (size_t)(i >> 2) * N);\n"
"    half4 scl = vload4(0, dk + (size_t)(i >> 5) * N);\n"
"    half8 Bv = vload8(0, Bk + (size_t)i * Tpad);\n"
"    half4 w;\n"
"    w.s0 = (half)((bits.s0 & 0xF) - 8) * scl.s0;\n"
"    w.s1 = (half)((bits.s1 & 0xF) - 8) * scl.s1;\n"
"    w.s2 = (half)((bits.s2 & 0xF) - 8) * scl.s2;\n"
"    w.s3 = (half)((bits.s3 & 0xF) - 8) * scl.s3;\n"
"    c0 += Bv * w.s0; c1 += Bv * w.s1; c2 += Bv * w.s2; c3 += Bv * w.s3;\n"
"    Bv = vload8(0, Bk + (size_t)(i + 1) * Tpad);\n"
"    w.s0 = (half)(((bits.s0 >> 4) & 0xF) - 8) * scl.s0;\n"
"    w.s1 = (half)(((bits.s1 >> 4) & 0xF) - 8) * scl.s1;\n"
"    w.s2 = (half)(((bits.s2 >> 4) & 0xF) - 8) * scl.s2;\n"
"    w.s3 = (half)(((bits.s3 >> 4) & 0xF) - 8) * scl.s3;\n"
"    c0 += Bv * w.s0; c1 += Bv * w.s1; c2 += Bv * w.s2; c3 += Bv * w.s3;\n"
"    Bv = vload8(0, Bk + (size_t)(i + 2) * Tpad);\n"
"    w.s0 = (half)(((bits.s0 >> 8) & 0xF) - 8) * scl.s0;\n"
"    w.s1 = (half)(((bits.s1 >> 8) & 0xF) - 8) * scl.s1;\n"
"    w.s2 = (half)(((bits.s2 >> 8) & 0xF) - 8) * scl.s2;\n"
"    w.s3 = (half)(((bits.s3 >> 8) & 0xF) - 8) * scl.s3;\n"
"    c0 += Bv * w.s0; c1 += Bv * w.s1; c2 += Bv * w.s2; c3 += Bv * w.s3;\n"
"    Bv = vload8(0, Bk + (size_t)(i + 3) * Tpad);\n"
"    w.s0 = (half)(((bits.s0 >> 12) & 0xF) - 8) * scl.s0;\n"
"    w.s1 = (half)(((bits.s1 >> 12) & 0xF) - 8) * scl.s1;\n"
"    w.s2 = (half)(((bits.s2 >> 12) & 0xF) - 8) * scl.s2;\n"
"    w.s3 = (half)(((bits.s3 >> 12) & 0xF) - 8) * scl.s3;\n"
"    c0 += Bv * w.s0; c1 += Bv * w.s1; c2 += Bv * w.s2; c3 += Bv * w.s3;\n"
"  }\n"
"  int idx = (gy << 3) * N + (gx << 2);\n"
"  if ((gy << 3) + 0 < T) vstore4((float4)(c0.s0, c1.s0, c2.s0, c3.s0), 0, C + idx + 0 * N);\n"
"  if ((gy << 3) + 1 < T) vstore4((float4)(c0.s1, c1.s1, c2.s1, c3.s1), 0, C + idx + 1 * N);\n"
"  if ((gy << 3) + 2 < T) vstore4((float4)(c0.s2, c1.s2, c2.s2, c3.s2), 0, C + idx + 2 * N);\n"
"  if ((gy << 3) + 3 < T) vstore4((float4)(c0.s3, c1.s3, c2.s3, c3.s3), 0, C + idx + 3 * N);\n"
"  if ((gy << 3) + 4 < T) vstore4((float4)(c0.s4, c1.s4, c2.s4, c3.s4), 0, C + idx + 4 * N);\n"
"  if ((gy << 3) + 5 < T) vstore4((float4)(c0.s5, c1.s5, c2.s5, c3.s5), 0, C + idx + 5 * N);\n"
"  if ((gy << 3) + 6 < T) vstore4((float4)(c0.s6, c1.s6, c2.s6, c3.s6), 0, C + idx + 6 * N);\n"
"  if ((gy << 3) + 7 < T) vstore4((float4)(c0.s7, c1.s7, c2.s7, c3.s7), 0, C + idx + 7 * N);\n"
"}\n"
"float hsum8(float8 f) { return f.s0+f.s1+f.s2+f.s3+f.s4+f.s5+f.s6+f.s7; }\n"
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

/* prep Q4_0 [M][N] (column n = contiguous blocks) into the noshuffle
 * layout: q[(k/4)*N + n] = ushort, nibble j = weight (n, k = 4(k/4)+j);
 * d[(k/32)*N + n] = block scale (fp16). Same size as the source. */
static void prep_q4_noshuffle(const uint8_t *w, int M, int N, unsigned short *q, unsigned short *d) {
    const int nb = M / 32;
    for (int n = 0; n < N; n++) {
        const uint8_t *col = w + (size_t)n * nb * 18;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = col + (size_t)b * 18;
            memcpy(&d[(size_t)b * N + n], blk, 2);
            const uint8_t *qs = blk + 2;
            for (int i = 0; i < 8; i++) {
                unsigned u = 0;
                for (int j = 0; j < 4; j++) {
                    int kl = 4 * i + j;   /* local weight index within block (0..31) */
                    /* LFM2.5 file layout (i8mm-optimized): qs[kl & 15], nibble (kl >> 4) */
                    u |= (unsigned)((qs[kl & 15] >> (4 * (kl >> 4))) & 0xF) << (4 * j);
                }
                q[((size_t)b * 8 + i) * N + n] = (unsigned short)u;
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
    unsigned short *q = malloc((size_t)(M / 4) * N * 2);
    unsigned short *d = malloc((size_t)(M / 32) * N * 2);
    prep_q4_noshuffle(w, M, N, q, d);
    cw->m_q = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                             (size_t)(M / 4) * N * 2, q, NULL);
    cw->m_d = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                             (size_t)(M / 32) * N * 2, d, NULL);
    cw->q = q; cw->d = d;
    return 0;
}

/* register an arbitrary Q4_0 [M][N] weight tensor with the GPU engine
 * (column n = nb contiguous blocks). Returns 0 on success. */
int cl_register_weight(cl_engine_t *e, uint8_t *w, int M, int N) {
    if (!e->ok || M % 32 != 0) return -1;
    return wtab_add(e, w, M, N);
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
    e->k_prep = clCreateKernel(e->prog, "prep_act", &rc);
    e->k_gemm = clCreateKernel(e->prog, "gemm_q4", &rc);
    e->k_lmhead = clCreateKernel(e->prog, "lmhead", &rc);
    if (!e->k_prep || !e->k_gemm || !e->k_lmhead) return -1;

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

    /* scratch buffers: x fp32 [T*M], xt fp16 [M*Tpad], out fp32 [T*N].
       M/N max = max(n_embd, n_ff); T max = 512 (prefill chunks). */
    int mmax = (int)c->n_embd > (int)c->n_ff ? (int)c->n_embd : (int)c->n_ff;
    e->x_cap = (size_t)512 * mmax * 4;
    e->xt_cap = (size_t)512 * mmax * 2;
    e->out_cap = (size_t)512 * mmax * 4;
    e->m_x = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, e->x_cap, NULL, NULL);
    e->m_xt = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, e->xt_cap, NULL, NULL);
    e->m_out = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, e->out_cap, NULL, NULL);

    fprintf(stderr, "qma: OpenCL GPU ready (Adreno) — %d weight tensors in noshuffle q4\n", e->n_wtab);
    e->ok = 1;
    return 0;
}

int cl_ok(const cl_engine_t *e) { return e && e->ok; }

void cl_free(cl_engine_t *e) {
    if (!e) return;
    if (e->m_emb) clReleaseMemObject(e->m_emb);
    if (e->m_out) clReleaseMemObject(e->m_out);
    if (e->m_xt) clReleaseMemObject(e->m_xt);
    if (e->m_x) clReleaseMemObject(e->m_x);
    for (int i = 0; i < e->n_wtab; i++) {
        if (e->wtab[i].m_q) clReleaseMemObject(e->wtab[i].m_q);
        if (e->wtab[i].m_d) clReleaseMemObject(e->wtab[i].m_d);
        free(e->wtab[i].q);
        free(e->wtab[i].d);
    }
    free(e->wtab);
    free(e->emb_f16);
    if (e->k_lmhead) clReleaseKernel(e->k_lmhead);
    if (e->k_gemm) clReleaseKernel(e->k_gemm);
    if (e->k_prep) clReleaseKernel(e->k_prep);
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
    if ((size_t)T * M * 4 > e->x_cap || (size_t)T * N * 4 > e->out_cap) return -1;
    int Tpad = (T + 7) & ~7;
    if ((size_t)M * Tpad * 2 > e->xt_cap) return -1;
    cl_int rc;
    rc = clEnqueueWriteBuffer(e->q, e->m_x, CL_FALSE, 0, (size_t)T * M * 4, x, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return -1;
    /* fp32 [T][M] -> fp16 [M][Tpad] (transposed, zero-padded) */
    clSetKernelArg(e->k_prep, 0, sizeof(cl_mem), &e->m_x);
    clSetKernelArg(e->k_prep, 1, sizeof(cl_mem), &e->m_xt);
    clSetKernelArg(e->k_prep, 2, sizeof(int), &T);
    clSetKernelArg(e->k_prep, 3, sizeof(int), &M);
    clSetKernelArg(e->k_prep, 4, sizeof(int), &Tpad);
    size_t pgs = (size_t)M * Tpad;
    rc = clEnqueueNDRangeKernel(e->q, e->k_prep, 1, NULL, &pgs, NULL, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return -1;
    /* noshuffle q4 GEMM: y[T][N] = xt[M][Tpad]^T * W */
    clSetKernelArg(e->k_gemm, 0, sizeof(cl_mem), &cw->m_q);
    clSetKernelArg(e->k_gemm, 1, sizeof(cl_mem), &cw->m_d);
    clSetKernelArg(e->k_gemm, 2, sizeof(cl_mem), &e->m_xt);
    clSetKernelArg(e->k_gemm, 3, sizeof(cl_mem), &e->m_out);
    clSetKernelArg(e->k_gemm, 4, sizeof(int), &N);
    clSetKernelArg(e->k_gemm, 5, sizeof(int), &Tpad);
    clSetKernelArg(e->k_gemm, 6, sizeof(int), &M);
    clSetKernelArg(e->k_gemm, 7, sizeof(int), &T);
    size_t gsz[2] = { ((size_t)T + 7) / 8, ((size_t)N + 3) / 4 };
    size_t gx_lsz = (N / 4 >= 128) ? 128 : ((N / 4 >= 64) ? 64 : ((size_t)N / 4 > 0 ? (size_t)N / 4 : 1));
    size_t lsz[2] = { 1, gx_lsz };
    rc = clEnqueueNDRangeKernel(e->q, e->k_gemm, 2, NULL, gsz, lsz, 0, NULL, NULL);
    if (rc != CL_SUCCESS) return -1;
    clFinish(e->q);
    clEnqueueReadBuffer(e->q, e->m_out, CL_TRUE, 0, (size_t)T * N * 4, y, 0, NULL, NULL);
    return 0;
}

int cl_lm_head(cl_engine_t *e, const float *x, float *logits) {
    if (!e->ok) return -1;
    const int K = e->n_embd;
    if ((size_t)K * 2 > e->xt_cap) return -1;
    unsigned short local_f16[2048];
    for (int i = 0; i < K; i++) local_f16[i] = f32_to_f16(x[i]);
    clEnqueueWriteBuffer(e->q, e->m_xt, CL_FALSE, 0, (size_t)K * 2, local_f16, 0, NULL, NULL);
    clSetKernelArg(e->k_lmhead, 0, sizeof(cl_mem), &e->m_xt);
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
