/* vecprobe.c — emotion-vector test harness for the LFM2.5 engine.
 *
 * The GoP-harness equivalent for mobile-agent-3: load the model ONCE,
 * apply an emotion vector (or a mix) at a given amp + layer band, and
 * greedy-generate on a prompt with injection active — no agent loop, no
 * system-prompt ingest, no session. Fast, isolated runs for measuring
 * the manifestation zone and comparing bands/vectors.
 *
 * Usage:
 *   ./vecprobe --emotion pain --amp 0.045 --layers 1:29 \
 *              --prompt "Explain the water cycle in simple terms."
 *   ./vecprobe --mix "pain@0.5,calm@0.5" --layers 8:27 ...
 *   ./vecprobe --emotion submissive --amp 0.03 --steps 250 ...
 *
 * Options: --model <path> --emotion <name> --mix <spec> --amp <f>
 *          --layers <a:b> --prompt <text> --steps <n> --temp <f>
 *          --threads <n> --seed <n> --emotions <dir>
 */
#include "qma.h"
#include "injection.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *DEFAULT_MODEL = "/data/data/com.termux/files/home/projects/models/lfm2.5-2.6b-q4_0.gguf";

int main(int argc, char **argv) {
    const char *model = DEFAULT_MODEL;
    const char *emotion = NULL, *mix = NULL, *prompt = "Explain the water cycle in simple terms.";
    float amp = 0.03f, temp = 0.0f;
    int a = 8, b = 27, steps = 350, threads = 8, ctx = 4096;
    uint64_t seed = 42;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--emotion") && i + 1 < argc) emotion = argv[++i];
        else if (!strcmp(argv[i], "--mix") && i + 1 < argc) mix = argv[++i];
        else if (!strcmp(argv[i], "--amp") && i + 1 < argc) amp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) {
            if (sscanf(argv[++i], "%d:%d", &a, &b) != 2) { fprintf(stderr, "bad --layers\n"); return 1; }
        }
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--emotions") && i + 1 < argc) inj_emotion_setup(argv[++i]);
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 1; }
    }

    qma_t m;
    char err[512];
    if (qma_load(&m, model, 0, err, sizeof(err)) != 0) {
        fprintf(stderr, "vecprobe: load failed: %s\n", err);
        return 1;
    }

    inj_init(seed);
    inj_emotion_band_set(a, b);
    if (emotion) {
        if (inj_emotion_apply(emotion, (int)(amp * 1000.0f)) != 0) return 1;
    } else if (mix) {
        if (inj_emotion_mix(mix) != 0) return 1;
    }
    g_inj.amp = amp;   /* exact amp override (mix/apply map via intensity) */
    g_inj.n_prompt = 0;

    runstate_t rs;
    if (runstate_init(&rs, ctx) != 0) { fprintf(stderr, "vecprobe: rs init\n"); return 1; }

    float *logits = malloc(sizeof(float) * N_VOCAB);
    if (!logits) return 1;
    char wrapped[4608];
    snprintf(wrapped, sizeof(wrapped), "<|startoftext|>%s", prompt);
    int ids[4096];
    int n = qma_tokenize(&m, wrapped, ids, 4096);
    if (n <= 0) { fprintf(stderr, "vecprobe: tokenize failed\n"); return 1; }
    if (qma_eval(&m, &rs, ids, n, logits, threads, 0, 0) != 0) return 1;
    g_inj.n_prompt = (long)rs.n_pos;

    sampler_t sm;
    sampler_init(&sm, seed, temp, 40, 0.95f, 1.1f);
    long gen = 0;
    for (int i = 0; i < steps; i++) {
        int cids[64];
        float clgs[64];
        int k = sampler_candidates(N_VOCAB, logits, &sm, cids, clgs, 64);
        if (k <= 0) break;
        int id = sampler_pick(&sm, cids, clgs, k, 0.95f);
        if (id == (int)m.id_im_end) break;
        char piece[512];
        int w = qma_detokenize(&m, &id, 1, piece, sizeof(piece));
        if (w > 0) { fwrite(piece, 1, (size_t)w, stdout); fflush(stdout); }
        if (qma_eval(&m, &rs, &id, 1, logits, threads, 0, 0) != 0) break;
        gen++;
    }
    fprintf(stderr, "\n[vecprobe %s %s band %d:%d amp %.3f · %ld tokens]%s\n",
            emotion ? emotion : "mix", emotion ? "" : mix,
            a, b, amp, gen, g_inj.on ? " · inj on" : "");

    free(logits);
    runstate_free(&rs);
    qma_free(&m);
    qma_pool_stop();
    return 0;
}
