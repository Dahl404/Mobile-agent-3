/* cl.h — OpenCL GPU engine for ma3 (Adreno 830 via vendor ICD).
 *
 * Scope: PREFILL matmuls + the Q6_K lm head run on the GPU; decode stays
 * on the CPU (bandwidth-bound anyway, and it spreads the heat).
 *
 * Math: Q4_0/Q6_K weights are kept COMPRESSED and pre-shuffled into the
 * llama.cpp "noshuffle" layout ONCE at init (host-side): q nibbles as
 * [K/4][N] ushorts (nibble j = weight k = 4q+j), block scales as
 * [K/32][N] halves. The GEMM is the production llama.cpp kernel shape:
 * 8x4 thread tile, vector-scalar dequant, half8 accumulators, zero
 * barriers, Adreno full-wave subgroup directive. Activations are
 * transposed fp32->fp16 to [K][Tpad] halves by a prep kernel; output is
 * y[T][N] fp32 directly (no host transpose).
 *
 * The q/d weight buffers use CL_MEM_USE_HOST_PTR (zero-copy into the
 * resident anonymous RAM — shared LPDDR5X, no GPU upload).
 *
 * Loader: the Android linker namespace blocks /vendor/lib64, so the
 * vendor libs are copied into work/cl/ and dlopen'd from there (driver
 * primed first, then the ICD shim, then dlsym every cl* symbol).
 */
#ifndef MA3_CL_H
#define MA3_CL_H

#include "qma.h"
#include <CL/cl.h>

typedef struct cl_weight cl_weight_t;
struct cl_weight {
    uint8_t *w;            /* Q4_0 source pointer (lookup) */
    cl_mem   m_q;          /* noshuffle q nibbles [K/4][N] ushorts */
    cl_mem   m_d;          /* block scales [K/32][N] halves */
    unsigned short *q, *d; /* host copies kept alive for USE_HOST_PTR */
    int      M, N;
};
typedef struct cl_engine {
    int ok;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_kernel k_prep, k_gemm, k_lmhead;
    cl_weight_t *wtab;
    int n_wtab, wtab_cap;
    size_t x_cap, xt_cap, out_cap;   /* bytes */
    cl_mem m_x, m_xt, m_out;
    int n_vocab, n_embd;
    uint8_t *emb_q6;
    unsigned short *emb_f16;
    cl_mem m_emb;
} cl_engine_t;

/* init: load the ICD, pick the GPU, pre-dequant the weights to fp16,
 * build the kernels, map the buffers. Returns 0 on success, -1 if OpenCL
 * is unavailable (caller falls back to the CPU path). */
int      cl_init(cl_engine_t *e, qma_t *m);
void     cl_free(cl_engine_t *e);
int      cl_ok(const cl_engine_t *e);

/* Q4_0 matmul on the GPU: y[T][N] = x[T][M] · W. W is Q4_0 [M][N]
 * (column n = nb contiguous blocks). x is f32; converted to fp16 for the
 * upload. y is f32. */
int      cl_register_weight(cl_engine_t *e, uint8_t *w, int M, int N);
int      cl_matmul_q4(cl_engine_t *e, const uint8_t *w, int M, int N, int T,
                      const float *x, float *y);

/* Q6_K lm head: logits[v] = x[2048] · emb_column(v). */
int      cl_lm_head(cl_engine_t *e, const float *x, float *logits);

#endif
