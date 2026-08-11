#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    /* random-ish input vector */
    float x[2048];
    srand(42);
    for (int i = 0; i < 2048; i++) x[i] = (float)(rand() % 2000 - 1000) / 200.0f;
    block_q8_0 xq[2048/32];
    quantize_row_q8_0(x, xq, 2048);
    const int nb = 2048 / QK6_K;
    float mine[64], ref[64];
    for (int v = 0; v < 64; v++) {
        /* my dot */
        float s = 0;
        const block_q6_k *col = (const block_q6_k *)m.token_embd + (size_t)v * nb;
        for (int b = 0; b < nb; b++)
            s += dot_q6_k_q8_0_256(col + b, xq + (size_t)b * (QK6_K / QK8_0));
        mine[v] = s;
        /* full f32 dequant dot */
        float buf[2048];
        dequant_row_q6_k(col, buf, 2048);
        float r = 0;
        for (int i = 0; i < 2048; i++) r += buf[i] * x[i];
        ref[v] = r;
    }
    float maxerr = 0;
    for (int v = 0; v < 64; v++) {
        float err2 = fabsf(mine[v] - ref[v]);
        if (err2 > maxerr) maxerr = err2;
    }
    printf("head dot vs f32 dequant: max abs err %.6f (first 8: ", maxerr);
    for (int v = 0; v < 8; v++) printf("%.3f/%.3f ", mine[v], ref[v]);
    printf(")\n");
    return 0;
}
