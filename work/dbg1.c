#include <stdio.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    fprintf(stderr, "loading...\n");
    if (qma_load(&m, argv[1], 0, err, sizeof(err))) { fprintf(stderr, "load fail %s\n", err); return 1; }
    fprintf(stderr, "loaded: %u layers\n", m.cfg.n_layer);
    runstate_t rs;
    fprintf(stderr, "runstate_init...\n");
    if (runstate_init(&rs, 1024)) { fprintf(stderr, "rs fail\n"); return 1; }
    fprintf(stderr, "rs ok, n_ctx=%d\n", rs.n_ctx);
    int ids[64];
    int n = qma_tokenize(&m, "Hello", ids, 64);
    fprintf(stderr, "tokenized %d\n", n);
    float lg[N_VOCAB];
    fprintf(stderr, "eval...\n");
    int rc = qma_eval(&m, &rs, ids, n, lg, 2, 0, 0);
    fprintf(stderr, "eval rc=%d n_pos=%d\n", rc, rs.n_pos);
    fprintf(stderr, "lg[0]=%f lg[100]=%f\n", lg[0], lg[100]);
    return 0;
}
