#include <stdio.h>
#include <math.h>
#include "qma.h"
int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    /* q4_0: ffn_gate blk.0, first 64 weights */
    float w4[64]; dequant_row_q4_0((const block_q4_0 *)m.layers[0].ffn_gate, w4, 64);
    float mn=1e9, mx=-1e9, ss=0;
    for (int i=0;i<64;i++){ if(w4[i]<mn)mn=w4[i]; if(w4[i]>mx)mx=w4[i]; ss+=fabsf(w4[i]); }
    printf("q4_0 blk.0 first64: min %.5f max %.5f mean|.| %.5f  (first 8: ", mn, mx, ss/64);
    for (int i=0;i<8;i++) printf("%.3f ", w4[i]);
    printf(")\n");
    /* q6_k: token_embd col 0 first 256 */
    const int nb6 = m.cfg.n_embd/QK6_K;
    float w6[256]; dequant_row_q6_k((const block_q6_k *)m.token_embd, w6, 256);
    mn=1e9; mx=-1e9; ss=0;
    for (int i=0;i<256;i++){ if(w6[i]<mn)mn=w6[i]; if(w6[i]>mx)mx=w6[i]; ss+=fabsf(w6[i]); }
    printf("q6_k emb col0: min %.5f max %.5f mean|.| %.5f (first 8: ", mn, mx, ss/256);
    for (int i=0;i<8;i++) printf("%.3f ", w6[i]);
    printf(")\n");
    /* check the fp16 scale of first q4_0 block: */
    const block_q4_0 *b0 = (const block_q4_0 *)m.layers[0].ffn_gate;
    printf("q4_0 block0 d(fp16=0x%04x)=%f qs[0..3]=%02x %02x %02x %02x\n",
           b0->d, half_to_float(b0->d), b0->qs[0], b0->qs[1], b0->qs[2], b0->qs[3]);
    const block_q6_k *e0 = (const block_q6_k *)m.token_embd;
    printf("q6_k block0 d=0x%04x %f scales[0..3]=%d %d %d %d ql[0..3]=%02x %02x %02x %02x\n",
           e0->d, half_to_float(e0->d), e0->scales[0], e0->scales[1], e0->scales[2], e0->scales[3],
           e0->ql[0], e0->ql[1], e0->ql[2], e0->ql[3]);
    return 0;
}
