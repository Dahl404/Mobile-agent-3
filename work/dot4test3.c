#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"
void dot4_q4_0_q8_0_8mm(const block_q4_0*, const block_q4_0*, const block_q8_0*, const block_q8_0*, int, float[4]);
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    const int nb = 64;  /* 2048-dim columns */
    const block_q4_0 *w0 = (const block_q4_0 *)m.layers[0].ffn_gate;  /* column 0 */
    const block_q4_0 *w1 = (const block_q4_0 *)m.layers[0].ffn_gate + nb;  /* column 1 */
    block_q8_0 y0[64], y1[64];
    float a0[2048], a1[2048];
    srand(5);
    for (int i = 0; i < 2048; i++) { a0[i] = (float)(rand()%2000-1000)/300.0f; a1[i] = (float)(rand()%2000-1000)/300.0f; }
    quantize_row_q8_0(a0, y0, 2048);
    quantize_row_q8_0(a1, y1, 2048);
    float s[4];
    dot4_q4_0_q8_0_8mm(w0, w1, y0, y1, nb, s);
    /* ref: dequant column 0 / column 1, dot with a0 / a1 */
    float col0[2048], col1[2048];
    dequant_row_q4_0(w0, col0, 2048);
    dequant_row_q4_0(w1, col1, 2048);
    double r00=0, r01=0, r10=0, r11=0;
    for (int k = 0; k < 2048; k++) {
        r00 += col0[k]*a0[k]; r01 += col0[k]*a1[k];
        r10 += col1[k]*a0[k]; r11 += col1[k]*a1[k];
    }
    printf("i8mm:  [%.4f %.4f %.4f %.4f]\n", s[0], s[1], s[2], s[3]);
    printf("ref:   [%.4f %.4f %.4f %.4f]\n", r00, r01, r10, r11);
    double e = fmax(fmax(fabs(s[0]-r00),fabs(s[1]-r01)), fmax(fabs(s[2]-r10),fabs(s[3]-r11)));
    printf("max abs err: %.4f %s\n", e, e < 2.0 ? "OK (quant err)" : "FAIL");
    return 0;
}
