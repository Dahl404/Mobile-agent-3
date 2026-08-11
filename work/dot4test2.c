#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"
void dot4_q4_0_q8_0_8mm(const block_q4_0*, const block_q4_0*, const block_q8_0*, const block_q8_0*, int, float[4]);
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    const int nb = 64;
    const block_q4_0 *w = (const block_q4_0 *)m.layers[0].ffn_gate;
    block_q8_0 y0[64];
    float a0[2048];
    srand(5);
    for (int i = 0; i < 2048; i++) a0[i] = (float)(rand()%2000-1000)/300.0f;
    quantize_row_q8_0(a0, y0, 2048);
    /* x0 == x1, y0 == y1 -> all 4 lanes should equal w . a0 */
    float s[4];
    dot4_q4_0_q8_0_8mm(w, w, y0, y0, nb, s);
    /* reference */
    float ref = 0;
    for (int n = 0; n < 2048; n++) {
        float col0[2048];
        dequant_row_q4_0(w + (size_t)n*nb, col0, 2048);
        for (int k = 0; k < 2048; k++) ref += col0[k]*a0[k];
    }
    printf("lanes: [%.4f %.4f %.4f %.4f]  ref: %.4f\n", s[0],s[1],s[2],s[3], ref);
    return 0;
}
