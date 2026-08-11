#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include "qma.h"
void dot4_q4_0_q8_0_8mm(const block_q4_0*, const block_q4_0*, const block_q8_0*, const block_q8_0*, int, float[4]);
int main(void) {
    const int N = 2048;
    block_q4_0 *w = malloc(sizeof(block_q4_0) * N / QK4_0 * 2);
    block_q8_0 *a = malloc(sizeof(block_q8_0) * N / QK8_0);
    srand(1);
    for (int i = 0; i < N/QK4_0*2; i++) { w[i].d = 0x9c50; for (int j = 0; j < QK4_0/2; j++) w[i].qs[j] = (uint8_t)(rand() & 0xFF); }
    for (int i = 0; i < N/QK8_0; i++) { a[i].d = 0x3c00; for (int j = 0; j < QK8_0; j++) a[i].qs[j] = (int8_t)(rand() % 200 - 100); }
    volatile float sink = 0;
    struct timespec t0, t1;
    const int ITER = 300000;
    /* vdotq single */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITER; i++) { float s; dot_q4_0_q8_0(N, w, a, &s); sink += s; }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt1 = (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
    /* i8mm pair (2 dots) */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < ITER; i++) { float s[4]; dot4_q4_0_q8_0_8mm(w, w + N/QK4_0, a, a, N/QK4_0, s); sink += s[0]+s[1]; }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt2 = (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9;
    printf("vdotq 1 dot: %.1f ns | i8mm 2 dots: %.1f ns (%.1f ns/dot)\n", dt1/ITER*1e9, dt2/ITER*1e9, dt2/ITER*1e9/2);
    return (int)sink;
}
