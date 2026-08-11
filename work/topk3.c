#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    int ids[8]; ids[0] = (int)m.id_bos;
    float *logits = malloc(sizeof(float)*N_VOCAB);
    qma_eval(&m, &rs, ids, 1, logits, 4, 0, 0);
    fprintf(stderr, "lg[0..15]:");
    for (int v = 0; v < 16; v++) fprintf(stderr, " %.3f", logits[v]);
    fprintf(stderr, "\n");
    float val[5]; int idx[5];
    for (int k = 0; k < 5; k++) { val[k] = -1e30f; idx[k] = -1; }
    for (int v = 0; v < m.n_vocab; v++) for (int k = 0; k < 5; k++) if (logits[v] > val[k]) {
        for (int j = 4; j > k; j--) { val[j]=val[j-1]; idx[j]=idx[j-1]; }
        val[k]=logits[v]; idx[k]=v; break;
    }
    for (int k = 0; k < 5; k++)
        fprintf(stderr, "#%d id %d '%s' %.3f\n", k, idx[k], m.tok_text[idx[k]]?m.tok_text[idx[k]]:"?", val[k]);
    return 0;
}
