#include <stdio.h>
#include <math.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    float scin[6144];
    FILE *f = fopen("work/mydump/conv_in_proj-0.f32", "rb");
    fread(scin, 4, 6144, f); fclose(f);
    const float *conv_w = (const float *)m.layers[0].conv;
    /* my conv pre-gate: k2 * (b*x) (state=0) */
    float mypre[2048];
    for (int ch = 0; ch < 2048; ch++) {
        float cur = scin[ch] * scin[4096 + ch];
        mypre[ch] = conv_w[4096 + ch] * cur;
    }
    /* load ref conv */
    float refconv[2048];
    f = fopen("work/refdump/model.layers.{}.conv.conv-0.f32", "rb");
    fread(refconv, 4, 2048, f); fclose(f);
    double mn=0, rn=0, dp=0, dd=0;
    for (int i = 0; i < 2048; i++) {
        mn += mypre[i]*mypre[i]; rn += refconv[i]*refconv[i];
        dp += mypre[i]*refconv[i]; dd += (mypre[i]-refconv[i])*(mypre[i]-refconv[i]);
    }
    printf("conv pre-gate: |mine|=%.4f |ref|=%.4f cos=%.6f diff=%.4f\n",
           sqrt(mn), sqrt(rn), dp/(sqrt(mn)*sqrt(rn)+1e-30), sqrt(dd));
    /* check kernel values */
    printf("conv_w[4096..4099]: %.6f %.6f %.6f %.6f\n", conv_w[4096], conv_w[4097], conv_w[4098], conv_w[4099]);
    printf("scin[4096..4099] (x chunk): %.4f %.4f %.4f %.4f\n", scin[4096], scin[4097], scin[4098], scin[4099]);
    return 0;
}
