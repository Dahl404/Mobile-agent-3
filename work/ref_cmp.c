/* Reference: load the same model via llama.cpp and print top-8 logits for
 * the same prompt, so ma3's forward can be compared token-by-token. */
#include "llama.h"
#include "common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: ref_cmp <model>\n"); return 1; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_load_model_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const char *prompt = "<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>";
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    llama_context *ctx = llama_new_context_with_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    int n = llama_tokenize(model, prompt, strlen(prompt), NULL, 0, true, true);
    llama_token *toks = malloc(sizeof(llama_token) * (n + 8));
    llama_tokenize(model, prompt, strlen(prompt), toks, n, true, true);
    fprintf(stderr, "tokens %d:", n);
    for (int i = 0; i < n; i++) fprintf(stderr, " %d", toks[i]);
    fprintf(stderr, "\n");
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    const float *logits = llama_get_logits_ith(ctx, n - 1);
    const int n_vocab = llama_n_vocab(model);
    /* top-8 */
    int idx[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    float val[8] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
    for (int v = 0; v < n_vocab; v++) {
        float l = logits[v];
        for (int k = 0; k < 8; k++) {
            if (l > val[k]) {
                for (int j = 7; j > k; j--) { val[j] = val[j-1]; idx[j] = idx[j-1]; }
                val[k] = l; idx[k] = v;
                break;
            }
        }
    }
    for (int k = 0; k < 8; k++) {
        char buf[64]; buf[0] = 0;
        llama_token_to_piece(model, idx[k], buf, sizeof(buf), 0, true);
        fprintf(stderr, "#%d id %d '%s' %.4f\n", k, idx[k], buf, val[k]);
    }
    /* also print first 10 logits for numeric diff */
    fprintf(stderr, "lg[0..15]:");
    for (int v = 0; v < 16; v++) fprintf(stderr, " %.3f", logits[v]);
    fprintf(stderr, "\n");
    llama_batch_free(batch);
    llama_free(ctx);
    llama_free_model(model);
    llama_backend_free();
    return 0;
}
