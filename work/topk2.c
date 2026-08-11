#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    /* same prompt as ref_cmp, with bos prepended (ref used add_special) */
    const char *prompt = "<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>";
    int ids[256]; int n = qma_tokenize(&m, prompt, ids, 256);
    for (int i = n; i > 0; i--) ids[i] = ids[i-1];
    ids[0] = (int)m.id_bos; n++;
    fprintf(stderr, "tokens %d: ", n);
    for (int i = 0; i < n; i++) fprintf(stderr, "%d ", ids[i]);
    fprintf(stderr, "\n");
    float *logits = malloc(sizeof(float)*N_VOCAB);
    qma_eval(&m, &rs, ids, n, logits, 4, 0, 0);
    fprintf(stderr, "lg[0..15]:");
    for (int v = 0; v < 16; v++) fprintf(stderr, " %.3f", logits[v]);
    fprintf(stderr, "\n");
    typedef struct { float p; int id; } cand_t;
    cand_t cand[8]; float val[8]; int idx[8];
    for (int k = 0; k < 8; k++) { val[k] = -1e30f; idx[k] = -1; }
    for (int v = 0; v < m.n_vocab; v++) {
        float l = logits[v];
        for (int k = 0; k < 8; k++) if (l > val[k]) {
            for (int j = 7; j > k; j--) { val[j]=val[j-1]; idx[j]=idx[j-1]; }
            val[k]=l; idx[k]=v; break;
        }
    }
    for (int k = 0; k < 8; k++)
        fprintf(stderr, "#%d id %d '%s' %.4f\n", k, idx[k], idx[k]>=0&&m.tok_text[idx[k]]?m.tok_text[idx[k]]:"?", val[k]);
    return 0;
}
