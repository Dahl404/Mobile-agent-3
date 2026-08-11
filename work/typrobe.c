#include <stdio.h>
#include <string.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    if (qma_load(&m, argv[1], 0, err, sizeof(err))) { printf("load fail: %s\n", err); return 1; }
    int nq4 = 0;
    for (int i = 0; i < m.n_tensors; i++) {
        const char *nm = m.tensors[i].name;
        if (m.tensors[i].type == 2 && !strstr(nm, "ffn")) {
            nq4++;
            if (nq4 <= 90) printf("Q4_0 non-ffn: %s\n", nm);
        }
    }
    printf("... total q4 matmul-like: %d\n", nq4);
    printf("kv: layer0=%u layer1=%u layer14=%u layer29=%u\n",
           m.cfg.head_count_kv[0], m.cfg.head_count_kv[1],
           m.cfg.head_count_kv[14], m.cfg.head_count_kv[29]);
    return 0;
}
