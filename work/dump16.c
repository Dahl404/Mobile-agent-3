#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    const char *prompt = "<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>";
    int ids[256]; int n = qma_tokenize(&m, prompt, ids, 256);
    for (int i = n; i > 0; i--) ids[i] = ids[i-1];
    ids[0] = (int)m.id_bos; n++;
    float *logits = malloc(sizeof(float) * N_VOCAB);
    qma_eval(&m, &rs, ids, n, logits, 4, 0, 0);
    return 0;
}
