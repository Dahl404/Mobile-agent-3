#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include "qma.h"
int main(void) {
    const int N = 2048;   /* one column of an FFN input */
    block_q4_0 *w = malloc(sizeof(block_q4_0) * N / QK4_0);
    block_q8_0 *a = malloc(sizeof(block_q8_0) * N / QK8_0);
    srand(1);
    for (int i = 0; i < N/QK4_0; i++) {
        w[i].d = 0x9c50; /* ~ -0.004 */
        for (int j = 0; j < QK4_0/2; j++) w[i].qs[j] = (uint8_t)(rand() & 0xFF);
    }
    for (int i = 0; i < N/QK8_0; i++) {
        a[i].d = 0x3c00; /* 1.0 */
        for (int j = 0; j < QK8_0; j++) a[i].qs[j] = (int8_t)(rand() % 200 - 100);
    }
    float s = 0;
    /* warmup */
    for (int i = 0; i < 1000; i++) dot_q4_0_q8_0(N, w, a, &s);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int ITER = 200000;
    for (int i = 0; i < ITER; i++) dot_q4_0_q8_0(N, w, a, &s);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec)*1e-9;
    printf("dot_q4_0_q8_0(%d): %.1f ns/dot (%.2f M dots/s) s=%.4f\\n", N, dt/ITER*1e9, ITER/dt/1e6, s);
    return 0;
}
