#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "qma.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gen <model> [prompt]\n"); return 1; }
    qma_t m; char err[512];
    if (qma_load(&m, argv[1], 0, err, sizeof(err))) { fprintf(stderr, "load: %s\n", err); return 1; }
    runstate_t rs;
    if (runstate_init(&rs, 4096)) { fprintf(stderr, "rs fail\n"); return 1; }
    char prompt[8192];
    if (argc >= 3) snprintf(prompt, sizeof(prompt), "%s", argv[2]);
    else snprintf(prompt, sizeof(prompt),
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWrite a short poem about the ocean.<|im_end|>\n"
        "<|im_start|>assistant\n<think>");
    int ids[8192];
    int n = qma_tokenize(&m, prompt, ids, 8192);
    fprintf(stderr, "prompt: %d tokens\n", n);
    float *logits = malloc(sizeof(float) * N_VOCAB);
    if (qma_eval(&m, &rs, ids, n, logits, 4, 0, 0)) { fprintf(stderr, "prefill fail\n"); return 1; }
    sampler_t sp;
    sampler_init(&sp, (uint64_t)time(NULL), 0.8f, 40, 0.9f, 1.1f);
    char piece[64];
    int cand_ids[40]; float cand_lgs[40];
    double t0 = 0; { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); t0 = ts.tv_sec + ts.tv_nsec*1e-9; }
    int ngen = 0;
    for (int i = 0; i < 200; i++) {
        int nc = sampler_candidates(m.n_vocab, logits, &sp, cand_ids, cand_lgs, 40);
        int id = sampler_pick(&sp, cand_ids, cand_lgs, nc, 0.9f);
        if (id < 0 || id >= m.n_vocab) break;
        if (id == (int)m.id_eos) { break; }
        sp.last_tokens[sp.n_last++ % 64] = id;
        if (qma_eval(&m, &rs, &id, 1, logits, 4, 0, 0)) break;
        int pl = qma_detokenize(&m, &id, 1, piece, sizeof(piece));
        if (pl > 0) fwrite(piece, 1, (size_t)pl, stdout);
        fflush(stdout);
        ngen++;
    }
    double dt = 0; { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); dt = ts.tv_sec + ts.tv_nsec*1e-9 - t0; }
    fprintf(stderr, "\n[gen %d tok @ %.1f tok/s, n_pos %d]\n", ngen, ngen/dt, rs.n_pos);
    free(logits);
    runstate_free(&rs);
    qma_free(&m);
    return 0;
}
