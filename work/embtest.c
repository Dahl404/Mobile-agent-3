#include <stdio.h>
#include <math.h>
#include "qma.h"
void embed_row(qma_t *m, int tok, float *out);
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    int toks[] = {124894, 124899, 0, 1, 35808, 207};
    float e[2048];
    for (int ti = 0; ti < 6; ti++) {
        embed_row(&m, toks[ti], e);
        double ss = 0; float mn=1e9, mx=-1e9;
        for (int i = 0; i < 2048; i++) { ss += (double)e[i]*e[i]; if(e[i]<mn)mn=e[i]; if(e[i]>mx)mx=e[i]; }
        printf("tok %d '%s': L2 %.4f min %.4f max %.4f first4: %.4f %.4f %.4f %.4f\n",
               toks[ti], m.tok_text[toks[ti]], sqrt(ss), mn, mx, e[0], e[1], e[2], e[3]);
    }
    return 0;
}
