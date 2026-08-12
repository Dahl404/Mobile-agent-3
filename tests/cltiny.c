/* tiny synthetic correctness: exact float ref vs GPU noshuffle GEMM */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "qma.h"
#include "cl.h"

static unsigned short f2h(float f) {
    __fp16 h = (__fp16)f; unsigned short s; memcpy(&s, &h, 2); return s;
}

int main(int argc, char **argv) {
    qma_t m; char err[512];
    if (qma_load(&m, argv[1], 0, err, sizeof(err))) { printf("load fail\n"); return 1; }
    cl_engine_t e;
    if (cl_init(&e, &m) != 0) { printf("CL init failed\n"); return 1; }

    const int M = 64, N = 16, T = 2;   /* reduction, output, batch */
    /* build a Q4_0 weight tensor [M][N]: column n = nb contiguous blocks */
    const int nb = M / 32;
    uint8_t *w = calloc((size_t)nb * N * 18, 1);
    srand(7);
    float *wref = malloc(sizeof(float) * (size_t)M * N);   /* [m][n] exact */
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = w + ((size_t)n * nb + b) * 18;
            unsigned short dh = f2h(0.05f * (b + 1));
            memcpy(blk, &dh, 2);
            float sc = 0.05f * (b + 1);
            for (int k = 0; k < 32; k++) {   /* true q4_0: qs[k/2] nibble (k%2) */
                int wv = (rand() % 15) - 7;
                blk[2 + (k & 15)] |= (uint8_t)(((wv + 8) & 0xF) << (4 * (k >> 4)));  /* LFM2.5 layout */
                wref[(size_t)(b * 32 + k) * N + n] = sc * wv;
            }
        }
    }
    float x[T * M], y[T * N];
    for (int i = 0; i < T * M; i++) x[i] = (float)(rand() % 2000 - 1000) / 300.0f;
    if (cl_register_weight(&e, w, M, N) != 0) { printf("reg fail\n"); return 1; }
    if (cl_matmul_q4(&e, w, M, N, T, x, y) != 0) { printf("cl matmul fail\n"); return 1; }
    double maxrel = 0; int bad = 0;
    double exp00 = 0;
    for (int k = 0; k < M; k++) exp00 += wref[(size_t)k * N + 0] * x[k];
    for (int t = 0; t < T; t++)
        for (int n = 0; n < N; n++) {
            double acc = 0;
            for (int k = 0; k < M; k++) acc += wref[(size_t)k * N + n] * x[(size_t)t * M + k];
            double den = fabs(acc) > 1e-4 ? fabs(acc) : 1e-4;
            double rel = fabs(y[(size_t)t * N + n] - acc) / den;
            if (rel > maxrel) { maxrel = rel; }
            if (rel > 0.05) bad++;
        }
    printf("tiny M=%d N=%d T=%d: max rel err %.5f  bad=%d  y[0][0]=%.4f exp=%.4f\n",
           M, N, T, maxrel, bad, y[0], exp00);
    cl_free(&e);
    qma_free(&m);
    return 0;
}
