#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"
typedef struct { float p; int id; } cand_t;
static int cc(const void *a, const void *b) { const cand_t*x=a,*y=b; return x->p>y->p?-1:(x->p<y->p?1:0); }
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    const char *prompt = "<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>";
    int ids[256]; int n = qma_tokenize(&m, prompt, ids, 256);
    fprintf(stderr, "tokens %d: ", n);
    for (int i = 0; i < n; i++) fprintf(stderr, "%d ", ids[i]);
    fprintf(stderr, "\n");
    float *logits = malloc(sizeof(float)*N_VOCAB);
    qma_eval(&m, &rs, ids, n, logits, 4, 0, 0);
    float mx = -1e30f; double sum = 0; int nfin = 0;
    cand_t cand[10];
    for (int v = 0; v < m.n_vocab; v++) {
        if (isfinite(logits[v])) { nfin++; sum += logits[v]; }
        if (logits[v] > mx) mx = logits[v];
    }
    for (int k = 0; k < 10; k++) { cand[k].p = -1e30f; cand[k].id = -1; }
    for (int v = 0; v < m.n_vocab; v++) {
        if (logits[v] > cand[9].p) { cand[9].p = logits[v]; cand[9].id = v; qsort(cand, 10, sizeof(cand_t), cc); }
    }
    fprintf(stderr, "logits: finite %d/%d, max %.3f, mean %.4f, std-ish spread\n", nfin, m.n_vocab, mx, sum/m.n_vocab);
    for (int k = 0; k < 10; k++)
        fprintf(stderr, "  #%d id %d '%s' %.3f\n", k, cand[k].id, cand[k].id>=0?m.tok_text[cand[k].id]:"?", cand[k].p);
    return 0;
}
