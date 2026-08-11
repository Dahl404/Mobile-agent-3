#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    const int M = 2048, N = 6144;
    /* input row */
    float x[2048];
    srand(7);
    for (int i = 0; i < 2048; i++) x[i] = (float)(rand() % 2000 - 1000) / 300.0f;
    /* my matmul */
    block_q8_0 xq[2048/32];
    quantize_row_q8_0(x, xq, 2048);
    float mine[6144];
    {
        const int nb = M / QK4_0;
        for (int n = 0; n < N; n++) {
            const block_q4_0 *col = (const block_q4_0 *)m.layers[0].conv_in_proj + (size_t)n * nb;
            dot_q4_0_q8_0(M, col, xq, &mine[n]);
        }
    }
    /* reference: full dequant + f32 dot */
    float *W = malloc(sizeof(float) * M * N);
    dequant_row_q4_0((const block_q4_0 *)m.layers[0].conv_in_proj, W, M * N);
    float ref[6144];
    for (int n = 0; n < N; n++) {
        double s = 0;
        for (int k = 0; k < M; k++) s += W[(size_t)n * M + k] * x[k];
        ref[n] = (float)s;
    }
    double dd = 0, rn = 0;
    for (int n = 0; n < N; n++) { dd += (mine[n]-ref[n])*(mine[n]-ref[n]); rn += ref[n]*ref[n]; }
    printf("in_proj matmul vs f32: rel err %.6f (first6: ", sqrt(dd)/sqrt(rn));
    for (int n = 0; n < 6; n++) printf("%.3f/%.3f ", mine[n], ref[n]);
    printf(")\n");
    return 0;
}
