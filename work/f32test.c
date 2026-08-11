/* Test: replace q8_0 matmul with full-f32 dequant matmul, compare logits vs llama.cpp */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "qma.h"

/* f32 matmul: out[T][N] = x[T][M] · W(M x N, Q4_0), full dequant */
static void matmul_f32(float *out, const uint8_t *w, int M, int N, int T, const float *x) {
    const int nb = M / QK4_0;
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * M;
        float *orow = out + (size_t)t * N;
        for (int n = 0; n < N; n++) {
            const block_q4_0 *col = (const block_q4_0 *)w + (size_t)n * nb;
            double s = 0;
            for (int kb = 0; kb < nb; kb++) {
                const float d4 = half_to_float(col[kb].d);
                for (int j = 0; j < QK4_0 / 2; j++) {
                    s += d4 * (float)((col[kb].qs[j] & 0xF) - 8) * xr[kb * QK4_0 + j];
                    s += d4 * (float)((col[kb].qs[j] >> 4) - 8) * xr[kb * QK4_0 + j + QK4_0 / 2];
                }
            }
            orow[n] = (float)s;
        }
    }
}

int main(int argc, char **argv) {
    qma_t m; char err[512];
    qma_load(&m, argv[1], 0, err, sizeof(err));
    runstate_t rs; runstate_init(&rs, 4096);
    const char *prompt = "<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>";
    int ids[256]; int n = qma_tokenize(&m, prompt, ids, 256);
    for (int i = n; i > 0; i--) ids[i] = ids[i-1];
    ids[0] = (int)m.id_bos; n++;
    const model_config_t *cfg = &m.cfg;
    const int n_embd = (int)cfg->n_embd, n_ff = (int)cfg->n_ff, n_head = (int)cfg->n_head, hd = (int)cfg->n_embd_head;
    const int n_ctx = rs.n_ctx;
    float *x = rs->sx, *xn = rs->sxn, *ra = rs->sra;
    float *sq = rs->sq, *sk = rs->sk, *sv = rs->sv;
    float *scin = rs->sconv_in, *scx = rs->sconv_x;
    float *satt = rs->satt_out;
    float *su = rs->sffn_u, *sg = rs->sffn_g, *sffn_out = rs->sffn_out;
    const int T = n;
    for (int t = 0; t < T; t++) embed_row(&m, ids[t], x + (size_t)t * n_embd);
    for (int il = 0; il < (int)cfg->n_layer; il++) {
        const int n_kv = (int)cfg->head_count_kv[il];
        const int is_attn = n_kv > 0;
        /* rmsnorm (inline, T rows) */
        for (int t = 0; t < T; t++) {
            const float *xr = x + (size_t)t * n_embd;
            float *yr = xn + (size_t)t * n_embd;
            double ss = 0; for (int i = 0; i < n_embd; i++) ss += (double)xr[i]*xr[i];
            float r = 1.0f/sqrtf((float)(ss/n_embd) + cfg->rms_eps);
            for (int i = 0; i < n_embd; i++) yr[i] = xr[i]*r*((const float*)m.layers[il].attn_norm)[i];
        }
        if (is_attn) {
            const int wkv = n_kv * hd;
            matmul_f32(sq, m.layers[il].wq, n_embd, n_embd, T, xn);
            matmul_f32(sk, m.layers[il].wk, n_embd, wkv, T, xn);
            matmul_f32(sv, m.layers[il].wv, n_embd, wkv, T, xn);
            /* qk-norm + rope + attention (reuse nn.c's per_head_rms/rope via copy) — simplified: skip for speed? No: needed. */
            /* Use the built kernels by replicating qma_eval's attn path via inline code is heavy; instead call into nn.c helpers. */
            per_head_rms_dbg(sq, (const float*)m.layers[il].q_norm, T, n_head, hd);
            per_head_rms_dbg(sk, (const float*)m.layers[il].k_norm, T, n_kv, hd);
            int *pos = malloc(sizeof(int)*(T+1));
            for (int t = 0; t < T; t++) pos[t] = t;
            rope_neox_dbg(sq, T, n_head, hd, (int)cfg->n_rot, pos, cfg->freq_base);
            rope_neox_dbg(sk, T, n_kv, hd, (int)cfg->n_rot, pos, cfg->freq_base);
            free(pos);
            uint16_t *kv = rs->kv_cache[il];
            for (int t = 0; t < T; t++) {
                const float *krow = sk + (size_t)t*wkv, *vrow = sv + (size_t)t*wkv;
                for (int h = 0; h < n_kv; h++) for (int d = 0; d < hd; d++) {
                    kv[((size_t)h*n_ctx + t)*hd + d] = float_to_half(krow[h*hd+d]);
                    kv[((size_t)n_kv*n_ctx + (size_t)h*n_ctx + t)*hd + d] = float_to_half(vrow[h*hd+d]);
                }
            }
            for (int t = 0; t < T; t++) {
                attn_ctx_dbg(sq, sk, sv, kv, rs->sscores, satt, t, n_head, n_kv, hd, n_ctx, 0);
            }
            matmul_f32(ra, m.layers[il].wo, n_embd, n_embd, T, satt);
        } else {
            matmul_f32(scin, m.layers[il].conv_in_proj, n_embd, 3*n_embd, T, xn);
            for (int t = 0; t < T; t++) {
                const float *b = scin + (size_t)t*6144, *g2 = scin + (size_t)t*6144+2048, *xx = scin + (size_t)t*6144+4096;
                const float *cw = (const float*)m.layers[il].conv;
                float *st = rs->conv_state[il];
                float *y = scx + (size_t)t*2048;
                for (int ch = 0; ch < 2048; ch++) {
                    float cur = b[ch]*xx[ch];
                    float co = cw[ch*3]*st[ch] + cw[ch*3+1]*st[2048+ch] + cw[ch*3+2]*cur;
                    y[ch] = g2[ch]*co;
                    st[ch] = st[2048+ch]; st[2048+ch] = cur;
                }
            }
            matmul_f32(ra, m.layers[il].conv_out_proj, n_embd, n_embd, T, scx);
        }
        for (size_t i = 0; i < (size_t)n_embd*T; i++) ra[i] += x[i];
        for (int t = 0; t < T; t++) {
            const float *xr = ra + (size_t)t*n_embd;
            float *yr = xn + (size_t)t*n_embd;
            double ss = 0; for (int i = 0; i < n_embd; i++) ss += (double)xr[i]*xr[i];
            float r = 1.0f/sqrtf((float)(ss/n_embd) + cfg->rms_eps);
            for (int i = 0; i < n_embd; i++) yr[i] = xr[i]*r*((const float*)m.layers[il].ffn_norm)[i];
        }
        matmul_f32(su, m.layers[il].ffn_up, n_embd, n_ff, T, xn);
        matmul_f32(sg, m.layers[il].ffn_gate, n_embd, n_ff, T, xn);
        for (size_t i = 0; i < (size_t)n_ff*T; i++) su[i] = (su[i]/(1.0f+expf(-su[i])))*sg[i];
        matmul_f32(sffn_out, m.layers[il].ffn_down, n_ff, n_embd, T, su);
        for (size_t i = 0; i < (size_t)n_embd*T; i++) x[i] = ra[i] + sffn_out[i];
    }
    /* final norm + head (keep q8 path for head — it's verified) */
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t*n_embd;
        float *yr = xn + (size_t)t*n_embd;
        double ss = 0; for (int i = 0; i < n_embd; i++) ss += (double)xr[i]*xr[i];
        float r = 1.0f/sqrtf((float)(ss/n_embd) + cfg->rms_eps);
        for (int i = 0; i < n_embd; i++) yr[i] = xr[i]*r*((const float*)m.token_embd_norm)[i];
    }
    float *logits = malloc(sizeof(float)*N_VOCAB);
    lm_head_row_dbg(&m, xn + (size_t)(T-1)*n_embd, logits, 4);
    float *ref = malloc(sizeof(float)*128000);
    FILE *f = fopen("work/refdump/logits.f32", "rb");
    fread(ref, 4, 128000, f); fclose(f);
    double rr=0, mm=0, dp=0;
    for (int v = 0; v < m.n_vocab; v++) { rr += (double)ref[v]*ref[v]; mm += (double)logits[v]*logits[v]; dp += (double)ref[v]*logits[v]; }
    printf("F32-matmul logits: |ref|=%.3f |mine|=%.3f cos=%.6f\n", sqrt(rr), sqrt(mm), dp/(sqrt(rr)*sqrt(mm)+1e-30));
    int mi[5]; float mv[5];
    for (int k=0;k<5;k++){mi[k]=-1;mv[k]=-1e30f;}
    for (int v=0;v<m.n_vocab;v++) for (int k=0;k<5;k++) if (logits[v]>mv[k]) {for(int j=4;j>k;j--){mv[j]=mv[j-1];mi[j]=mi[j-1];} mv[k]=logits[v];mi[k]=v;break;}
    printf("mine top5: "); for (int k=0;k<5;k++) printf("%d('%s' %.2f) ", mi[k], m.tok_text[mi[k]], mv[k]);
    printf("\n");
    return 0;
}
