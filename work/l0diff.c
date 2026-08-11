#include <stdio.h>
#include <math.h>
#include "qma.h"
void embed_row(qma_t *m, int tok, float *out);
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    float emb[2048], l0[2048];
    FILE *f;
    /* my emb(bos) */
    embed_row(&m, (int)m.id_bos, emb);
    /* my l_out-0 */
    f = fopen("work/mydump/l_out-0.f32", "rb"); fread(l0, 4, 2048, f); fclose(f);
    float myblock[2048], refblock[2048];
    for (int i = 0; i < 2048; i++) myblock[i] = l0[i] - emb[i];
    f = fopen("work/refdump/l_out-0.f32", "rb"); fread(l0, 4, 2048, f); fclose(f);
    for (int i = 0; i < 2048; i++) refblock[i] = l0[i] - emb[i];
    double mn=0, rn=0, dp=0, dd=0, emb2=0;
    for (int i = 0; i < 2048; i++) emb2 += (double)emb[i]*emb[i];
    for (int i = 0; i < 2048; i++) {
        mn += (double)myblock[i]*myblock[i];
        rn += (double)refblock[i]*refblock[i];
        dp += (double)myblock[i]*refblock[i];
        dd += (double)(myblock[i]-refblock[i])*(myblock[i]-refblock[i]);
    }
    printf("emb|.|=%.4f  my_block|.|=%.4f ref_block|.|=%.4f cos=%.6f diff=%.4f\n",
           sqrt(emb2), sqrt(mn), sqrt(rn), dp/(sqrt(mn)*sqrt(rn)+1e-30), sqrt(dd));
    return 0;
}
