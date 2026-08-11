#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    const char *prompt = "<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>";
    int ids[256]; int n = qma_tokenize(&m, prompt, ids, 256);
    int bos = (int)m.id_bos;
    for (int i = n; i > 0; i--) ids[i] = ids[i-1];
    ids[0] = bos; n++;
    float *logits = malloc(sizeof(float) * N_VOCAB);
    qma_eval(&m, &rs, ids, n, logits, 4, 0, 0);
    char piece[64];
    for (int i = 0; i < 60; i++) {
        int am = 0; float amv = -1e30f;
        for (int v = 0; v < m.n_vocab; v++) if (logits[v] > amv) { amv = logits[v]; am = v; }
        if (am == (int)m.id_eos) break;
        if (qma_eval(&m, &rs, &am, 1, logits, 4, 0, 0)) break;
        int pl = qma_detokenize(&m, &am, 1, piece, sizeof(piece));
        if (pl > 0) fwrite(piece, 1, (size_t)pl, stdout);
    }
    printf("\n");
    return 0;
}
