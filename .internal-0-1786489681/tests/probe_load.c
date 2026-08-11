/* probe_load.c — loader verification: parse + bind the lfm2 GGUF, print
 * the runtime config and every weight pointer, verify tokenizer tables. */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "qma.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: probe_load <model.gguf>\n"); return 1; }
    qma_t m;
    char err[512];
    if (qma_load(&m, argv[1], 0, err, sizeof(err)) != 0) {
        fprintf(stderr, "LOAD FAIL: %s\n", err);
        return 1;
    }
    const model_config_t *c = &m.cfg;
    printf("arch        = %s\n", c->arch);
    printf("layers      = %u (attn %d, conv %d)\n", c->n_layer, c->n_attn, c->n_conv);
    printf("embd        = %u  head = %u  n_rot = %u  ff = %u\n",
           c->n_embd, c->n_embd_head, c->n_rot, c->n_ff);
    printf("freq_base   = %g  eps = %g  l_cache = %u  ctx = %u\n",
           c->freq_base, c->rms_eps, c->shortconv_l_cache, c->n_ctx);
    printf("vocab       = %u  tied = %d\n", c->n_vocab, c->tied);
    printf("schedule    = ");
    for (int i = 0; i < (int)c->n_layer; i++)
        putchar(c->head_count_kv[i] > 0 ? 'A' : 'c');
    printf("\n");
    printf("kv heads    = [");
    for (int i = 0; i < (int)c->n_layer; i++) {
        if (c->head_count_kv[i] > 0) printf("%d:%u ", i, c->head_count_kv[i]);
    }
    printf("]\n");

    printf("special ids : bos=%u eos=%u im_start=%u im_end=%u think=%u/%u tool=%u/%u\n",
           m.id_bos, m.id_eos, m.id_im_start, m.id_im_end,
           m.id_think_start, m.id_think_end, m.id_tool_start, m.id_tool_end);

    printf("weights     : token_embd=%p (Q6_K) token_embd_norm=%p\n",
           (void *)m.token_embd, (void *)m.token_embd_norm);
    printf("  blk.2 attn: q=%p k=%p v=%p wo=%p q_norm=%p k_norm=%p\n",
           (void *)m.layers[2].wq, (void *)m.layers[2].wk, (void *)m.layers[2].wv,
           (void *)m.layers[2].wo, (void *)m.layers[2].q_norm, (void *)m.layers[2].k_norm);
    printf("  blk.0 conv: in_proj=%p conv=%p out_proj=%p\n",
           (void *)m.layers[0].conv_in_proj, (void *)m.layers[0].conv,
           (void *)m.layers[0].conv_out_proj);
    printf("  blk.0 ffn : gate=%p up=%p down=%p norm=%p\n",
           (void *)m.layers[0].ffn_gate, (void *)m.layers[0].ffn_up,
           (void *)m.layers[0].ffn_down, (void *)m.layers[0].ffn_norm);

    printf("tokenizer   : tok[0]='%s' tok[124894]='%s' tok[124900]='%s'\n",
           m.tok_text[0], m.tok_text[124894], m.tok_text[124900]);
    printf("  byte_to_id: 'A'=%u 'a'=%u byte0=%u  n_special=%d\n",
           m.byte_to_id['A'], m.byte_to_id['a'], m.byte_to_id[0], m.n_special);
    printf("  merges cap=%u\n", m.mg_cap);
    printf("  sampler defaults: temp=%g top_p=%g top_k=%d\n", m.s_temp, m.s_top_p, m.s_top_k);

    /* ---- tokenizer tests ---- */
    {
        int ids[256];
        char dec[1024];
        int ok2 = 1;
        const char *tests[] = {
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "12345 67890",
            "I'm a test — with dash and 'quotes'.",
            "<|im_start|>user\\nhello<|im_end|>",
            "<think>Let me think</think> answer",
            "café naïve 日本語",
            NULL
        };
        for (int t = 0; tests[t]; t++) {
            int n = qma_tokenize(&m, tests[t], ids, 256);
            if (n <= 0 || n >= 256) { printf("  tok FAIL '%s' -> %d ids\n", tests[t], n); ok2 = 0; continue; }
            qma_detokenize(&m, ids, n, dec, sizeof(dec));
            if (strcmp(dec, tests[t]) != 0) {
                printf("  roundtrip FAIL '%s' -> '%s' (%d ids)\n", tests[t], dec, n);
                ok2 = 0;
            } else {
                printf("  tok ok (%2d ids) '%s'\n", n, tests[t]);
            }
        }
        /* special partition: im_start/think/tool sentinels must survive */
        int n = qma_tokenize(&m, "<|im_start|>assistant\n<think>", ids, 256);
        printf("  template tokens: %d ids: ", n);
        int found_im = 0, found_th = 0;
        for (int i = 0; i < n; i++) {
            printf("%d%s", ids[i], i + 1 < n ? "," : "");
            if (ids[i] == (int)m.id_im_start) found_im = 1;
            if (ids[i] == (int)m.id_think_start) found_th = 1;
        }
        printf("\n");
        if (!found_im || !found_th) { printf("  special partition FAIL\n"); ok2 = 0; }
        /* bos id round-trips as text */
        n = qma_tokenize(&m, "<|startoftext|>hi", ids, 256);
        qma_detokenize(&m, ids, n, dec, sizeof(dec));
        printf("  bos+hi -> '%s' (%d ids)\n", dec, n);
        if (n > 0 && ids[0] != (int)m.id_bos) { printf("  bos partition FAIL\n"); ok2 = 0; }
        if (ok2) printf("TOKENIZER OK\n");
    }

    /* ---- kernel cross-checks: quant dot vs full dequant ---- */
    {
        int okk = 1;
        /* q4_0: take blk.0.ffn_gate's first 128 weights */
        const block_q4_0 *w4 = (const block_q4_0 *)m.layers[0].ffn_gate;
        float ref[128], act[128];
        dequant_row_q4_0(w4, ref, 128);
        srand(1234);
        for (int i = 0; i < 128; i++) act[i] = (float)((rand() % 2000) - 1000) / 100.0f;
        block_q8_0 q8[4];
        quantize_row_q8_0(act, q8, 128);
        float dref = 0, ddot = 0;
        for (int i = 0; i < 128; i++) dref += ref[i] * act[i];
        dot_q4_0_q8_0(128, w4, q8, &ddot);
        float rel = dref ? fabsf(dref - ddot) / fabsf(dref) : 0;
        printf("  q4_0 dot rel err: %.6f (ref %.4f dot %.4f)\n", rel, dref, ddot);
        if (rel > 2e-2) { printf("  q4_0 dot FAIL\n"); okk = 0; }   /* q8_0 act quant ~1% */
        /* q6_k: token_embd column 0 first 256 weights */
        const int nb6 = m.cfg.n_embd / QK6_K;
        const block_q6_k *emb0 = (const block_q6_k *)m.token_embd + 0 * nb6;
        float ref6[256];
        dequant_row_q6_k(emb0, ref6, 256);
        float act6[256];
        for (int i = 0; i < 256; i++) act6[i] = (float)((rand() % 2000) - 1000) / 100.0f;
        block_q8_0 q86[8];
        quantize_row_q8_0(act6, q86, 256);
        float dref6 = 0;
        for (int i = 0; i < 256; i++) dref6 += ref6[i] * act6[i];
        float ddot6 = dot_q6_k_q8_0_256(emb0, q86);
        float rel6 = dref6 ? fabsf(dref6 - ddot6) / fabsf(dref6) : 0;
        printf("  q6_k dot rel err: %.6f (ref %.4f dot %.4f)\n", rel6, dref6, ddot6);
        if (rel6 > 2e-2) { printf("  q6_k dot FAIL\n"); okk = 0; }
        if (okk) printf("KERNELS OK\n");
    }

    /* ---- eval smoke: deterministic, finite, sane argmax ---- */
    {
        int okv = 1;
        runstate_t rs;
        if (runstate_init(&rs, 1024) != 0) { printf("  runstate FAIL\n"); okv = 0; }
        else {
            int ids[256];
            int n = qma_tokenize(&m, "<|im_start|>user\nHello there!<|im_end|>", ids, 256);
            float lg1[N_VOCAB], lg2[N_VOCAB];
            double t0 = 0;
            {
                struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
                t0 = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
            }
            if (qma_eval(&m, &rs, ids, n, lg1, 4, 0, 0) != 0) { printf("  eval FAIL\n"); okv = 0; }
            else {
                struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
                double dt = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9 - t0;
                int nfin = 0, bad = 0;
                float mx = -1e30f; int am = -1;
                for (int v = 0; v < m.n_vocab; v++) {
                    if (!isfinite(lg1[v])) bad++;
                    else { nfin++; if (lg1[v] > mx) { mx = lg1[v]; am = v; } }
                }
                printf("  eval: %d tokens in %.2fs, finite %d/%d, argmax %d '%s'\n",
                       n, dt, nfin, m.n_vocab, am, am >= 0 ? (m.tok_text[am] ? m.tok_text[am] : "?") : "?");
                if (bad > 0) { printf("  eval NONFINITE: %d\n", bad); okv = 0; }
                /* deterministic: fresh state, same result */
                runstate_t rs2;
                runstate_init(&rs2, 1024);
                qma_eval(&m, &rs2, ids, n, lg2, 4, 0, 0);
                float mdiff = 0;
                for (int v = 0; v < m.n_vocab; v++) mdiff = fmaxf(mdiff, fabsf(lg1[v] - lg2[v]));
                printf("  determinism max diff: %.8f (n_pos %d -> %d)\n", mdiff, rs.n_pos, rs2.n_pos);
                if (mdiff > 1e-3f || rs.n_pos != n || rs2.n_pos != n) { printf("  determinism FAIL\n"); okv = 0; }
                runstate_free(&rs2);
            }
            runstate_free(&rs);
        }
        if (okv) printf("EVAL OK\n");
    }

    int ok = (c->n_layer == 30 && c->n_embd == 2048 && c->n_head == 32 &&
              c->n_attn == 8 && c->n_conv == 22 && c->n_vocab == 128000 &&
              m.token_embd && m.token_embd_norm && m.layers[2].wq && m.layers[0].conv &&
              m.tok_text[124894] && m.tok_text[124900]);
    qma_free(&m);
    printf(ok ? "PROBE OK\n" : "PROBE MISMATCH\n");
    return ok ? 0 : 1;
}
