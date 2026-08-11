/* correctness + small benchmark of the cl engine vs the CPU path */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "qma.h"
#include "cl.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    if (qma_load(&m, argv[1], 0, err, sizeof(err))) { printf("load fail\n"); return 1; }
    cl_engine_t e;
    if (cl_init(&e, &m) != 0) { printf("CL init failed\n"); return 1; }
    const int M = (int)m.cfg.n_embd, N = (int)m.cfg.n_ff;
    fprintf(stderr, "[test] M=%d N=%d (n_embd, n_ff)\n", M, N);
    float *x = malloc(sizeof(float) * 512 * M);
    srand(42);
    for (int i = 0; i < 512*M; i++) x[i] = (float)(rand()%2000-1000)/300.0f;
    float *ygpu = malloc(sizeof(float) * 512 * N);
    /* CPU reference for T=4 (i8mm path) */
    block_q8_0 xq[4 * M / 32];
    for (int t = 0; t < 4; t++) quantize_row_q8_0(x + (size_t)t*M, xq + (size_t)t*(M/32), M);
    {
        const int nb = M / 32;
        float *ycpu = malloc(sizeof(float) * 4 * N);
        for (int t = 0; t < 4; t++)
            for (int n = 0; n < N; n++) {
                const block_q4_0 *col = (const block_q4_0 *)m.layers[0].ffn_gate + (size_t)n * nb;
                dot_q4_0_q8_0(M, col, xq + (size_t)t*nb, &ycpu[(size_t)t*N + n]);
            }
        fprintf(stderr, "[test] T=4 correctness matmul\n");
        if (cl_matmul_q4(&e, m.layers[0].ffn_gate, M, N, 4, x, ygpu) != 0) { printf("cl matmul fail\n"); return 1; }
        double maxrel = 0; int bad = 0; double maxabs = 0;
        for (int i = 0; i < 4*N; i++) {
            double den = fabs(ycpu[i]) > 1e-6 ? fabs(ycpu[i]) : 1e-6;
            double rel = fabs(ygpu[i] - ycpu[i]) / den;
            double ab = fabs(ygpu[i] - ycpu[i]);
            if (ab > maxabs) maxabs = ab;
            if (rel > maxrel) maxrel = rel;
            if (rel > 0.05 && ab > 1e-3) bad++;
        }
        printf("absmax=%.5f  bad(rel>5%%,abs>1e-3)=%d\n", maxabs, bad);
        {
            int shown = 0;
            for (int i = 0; i < 4*N; i++) {
                double den = fabs(ycpu[i]) > 1e-6 ? fabs(ycpu[i]) : 1e-6;
                double rel = fabs(ygpu[i] - ycpu[i]) / den;
                double ab = fabs(ygpu[i] - ycpu[i]);
                if (rel > 0.05 && ab > 1e-3 && shown < 12) {
                    printf("  bad[%d] t=%d n=%d cpu=%.4f gpu=%.4f\n", i, i/N, i%N, ycpu[i], ygpu[i]);
                    shown++;
                }
            }
        }
        printf("GPU vs CPU: max rel err %.4f | y[0][0] cpu=%.3f gpu=%.3f\n", maxrel, ycpu[0], ygpu[0]);
        printf("cpu[0..7]: %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n", ycpu[0],ycpu[1],ycpu[2],ycpu[3],ycpu[4],ycpu[5],ycpu[6],ycpu[7]);
        printf("gpu[0..7]: %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n", ygpu[0],ygpu[1],ygpu[2],ygpu[3],ygpu[4],ygpu[5],ygpu[6],ygpu[7]);
        /* also: gpu row t=1 (token 1) first 4 */
        printf("cpu t1[0..3]: %.3f %.3f %.3f %.3f | gpu t1: %.3f %.3f %.3f %.3f\n",
               ycpu[N], ycpu[N+1], ycpu[N+2], ycpu[N+3], ygpu[N], ygpu[N+1], ygpu[N+2], ygpu[N+3]);
        free(ycpu);
    }
    fprintf(stderr, "[test] T=64 benchmark\n");
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int ITER = 5;
    for (int i = 0; i < ITER; i++) cl_matmul_q4(&e, m.layers[0].ffn_gate, M, N, 256, x, ygpu);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
    double macs = (double)256 * N * M * 2 * ITER;
    printf("GPU ffn_gate T=256: %.1f ms = %.1f GFLOPs\n", dt/ITER*1e3, macs/dt/1e9);
    fprintf(stderr, "[test] done\n");
    cl_free(&e);
    qma_free(&m);
    return 0;
}
