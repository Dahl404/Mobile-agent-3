#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    /* simulate a long prompt: 800 tokens of text */
    const char *text = "The quick brown fox jumps over the lazy dog. ";
    char big[20000];
    size_t o = 0;
    while (o + 80 < sizeof(big)) { size_t l = snprintf(big + o, sizeof(big) - o, "%s", text); o += l; }
    int ids[4096];
    int n = qma_tokenize(&m, big, ids, 4096);
    fprintf(stderr, "prefill tokens: %d\n", n);
    float *logits = malloc(sizeof(float) * N_VOCAB);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    qma_eval(&m, &rs, ids, n, logits, 8, 0, 0);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec)*1e-9;
    printf("prefill %d tokens in %.2fs = %.1f tok/s\n", n, dt, n/dt);
    return 0;
}
