/* probe_load.c — loader verification: parse + bind the lfm2 GGUF, print
 * the runtime config and every weight pointer, verify tokenizer tables. */
#include <stdio.h>
#include <string.h>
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

    int ok = (c->n_layer == 30 && c->n_embd == 2048 && c->n_head == 32 &&
              c->n_attn == 8 && c->n_conv == 22 && c->n_vocab == 128000 &&
              m.token_embd && m.token_embd_norm && m.layers[2].wq && m.layers[0].conv &&
              m.tok_text[124894] && m.tok_text[124900]);
    qma_free(&m);
    printf(ok ? "PROBE OK\n" : "PROBE MISMATCH\n");
    return ok ? 0 : 1;
}
