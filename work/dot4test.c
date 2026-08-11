#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"
void dot4_q4_0_q8_0_8mm(const block_q4_0*, const block_q4_0*, const block_q8_0*, const block_q8_0*, int, float[4]);
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    const int nb = 64;  /* 2048-dim columns */
    const block_q4_0 *w = (const block_q4_0 *)m.layers[0].ffn_gate;
    const block_q4_0 *w2 = (const block_q4_0 *)m.layers[0].ffn_up;
    block_q8_0 y0[64], y1[64];
    float a0[2048], a1[2048];
    srand(5);
    for (int i = 0; i < 2048; i++) { a0[i] = (float)(rand()%2000-1000)/300.0f; a1[i] = (float)(rand()%2000-1000)/300.0f; }
    quantize_row_q8_0(a0, y0, 2048);
    quantize_row_q8_0(a1, y1, 2048);
    float s[4];
    dot4_q4_0_q8_0_8mm(w, w2, y0, y1, nb, s);
    /* reference: dequant columns + f32 dot */
    float *W = malloc(sizeof(float)*2048*nb*32), *W2 = malloc(sizeof(float)*2048*nb*32);
    dequant_row_q4_0(w, W, 2048*nb*32/32*32);   /* wrong size; do per column */
    /* per column dequant: column n = nb contiguous blocks */
    float ref00=0, ref01=0, ref10=0, ref11=0;
    for (int n = 0; n < 2048; n++) {
        /* column n of ffn_gate: blocks n*nb ... */
        /* dequant the column (2048 weights) */
        float col0[2048], col1[2048];
        dequant_row_q4_0(w + (size_t)n*nb, col0, 2048);
        dequant_row_q4_0(w2 + (size_t)n*nb, col1, 2048);
        for (int k = 0; k < 2048; k++) {
            ref00 += col0[k]*a0[k]; ref01 += col0[k]*a1[k];
            ref10 += col1[k]*a0[k]; ref11 += col1[k]*a1[k];
        }
    }
    printf("i8mm: [%.4f %.4f %.4f %.4f]  ref: [%.4f %.4f %.4f %.4f]\n", s[0],s[1],s[2],s[3], ref00, ref01, ref10, ref11);
    double e0 = fabs(s[0]-ref00), e1 = fabs(s[1]-ref01), e2 = fabs(s[2]-ref10), e3 = fabs(s[3]-ref11);
    printf("max abs err: %.4f %s\n", fmax(fmax(e0,e1),fmax(e2,e3)), (fmax(fmax(e0,e1),fmax(e2,e3)) < 5.0) ? "OK (quant err)" : "FAIL");
    return 0;
}
