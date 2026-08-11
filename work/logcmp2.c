#include <stdio.h>
#include <stdlib.h>
#include <math.h>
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
    float *ref = malloc(sizeof(float) * 128000);
    FILE *f = fopen("work/refdump/logits.f32", "rb");
    fread(ref, 4, 128000, f); fclose(f);
    double rr=0, mm=0, dp=0;
    for (int v = 0; v < m.n_vocab; v++) {
        rr += (double)ref[v]*ref[v]; mm += (double)logits[v]*logits[v];
        dp += (double)ref[v]*logits[v];
    }
    printf("16-tok logits: |ref|=%.3f |mine|=%.3f cos=%.6f\n", sqrt(rr), sqrt(mm), dp/(sqrt(rr)*sqrt(mm)+1e-30));
    int ri[5], mi[5]; float rv[5], mv[5];
    for (int k=0;k<5;k++){ri[k]=-1;mi[k]=-1;rv[k]=-1e30f;mv[k]=-1e30f;}
    for (int v=0;v<m.n_vocab;v++){
        for (int k=0;k<5;k++) if (ref[v]>rv[k]) {for(int j=4;j>k;j--){rv[j]=rv[j-1];ri[j]=ri[j-1];} rv[k]=ref[v];ri[k]=v;break;}
        for (int k=0;k<5;k++) if (logits[v]>mv[k]) {for(int j=4;j>k;j--){mv[j]=mv[j-1];mi[j]=mi[j-1];} mv[k]=logits[v];mi[k]=v;break;}
    }
    printf("ref top5: "); for (int k=0;k<5;k++) printf("%d('%s' %.2f) ", ri[k], m.tok_text[ri[k]], rv[k]);
    printf("\nmine top5: "); for (int k=0;k<5;k++) printf("%d('%s' %.2f) ", mi[k], m.tok_text[mi[k]], mv[k]);
    printf("\n");
    return 0;
}
