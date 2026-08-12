/* injection.c — activation injection hooks (see injection.h).
 *
 * Ported from Gift-of-Pain for the LFM2.5-2.6B hybrid engine (2048 dims,
 * 30 layers). The single hook point:
 *
 *   inj_residual(x, T, il, pos) — add alpha * rms(row) * d_layer to the
 *       residual stream before the layer's RMS norm. Because RMS norm is
 *       scale-invariant, the pattern must be comparable to the stream
 *       magnitude to survive normalization — this is what the amp * rms
 *       scaling does (gop's calibrated-intensity protocol).
 *
 * RNG: splitmix64 + Box-Muller. The noise stream is keyed by (seed, pos,
 * il) so every injection event is deterministic and reproducible
 * regardless of eval chunking, and independent of the sampler's RNG.
 */
#include "injection.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <dirent.h>
#include <sys/stat.h>

inj_t g_inj;

/* ---- emotion register state (agent + tools) ---- */
static char   g_emdir[1024] = "emotions";
static char   g_cur_emo[256] = "";
static int    g_cur_intensity = 0;      /* 0 = default (base amp) */
static int    g_band_a = 8, g_band_b = 27;
static float  g_base_amp = 0.03f;       /* intensity 30: visible, then tune down */

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float randn(uint64_t *s) {
    uint64_t a = splitmix64(s), b = splitmix64(s);
    double u = (double)(a >> 11) * (1.0 / 9007199254740992.0);
    double v = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    if (u <= 0.0) u = 1e-12;
    if (u > 1.0) u = 1.0;
    return (float)(sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v));
}

void inj_init(uint64_t seed) {
    float *lp = g_inj.layer_pats;   /* preserve loaded per-layer vectors */
    memset(&g_inj, 0, sizeof(g_inj));
    g_inj.layer_pats = lp;
    g_inj.seed = seed ? seed : 0x9E3779B97F4A7C15ULL;
    g_inj.first_layer = 0;
    g_inj.last_layer  = 29;
    g_inj.stride      = 1;
    g_inj.every_token = 1;
    g_inj.washout_at  = -1;
    g_inj.target      = TGT_RESIDUAL;
}

float inj_rms(const float *v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)v[i] * v[i];
    return (float)sqrt(s / (double)n);
}

/* effective amplitude at an absolute token position: base amp during
   prefill, ramping linearly from amp to ramp_end across the generation
   (suffering escalates — a constant kick is a sensation, a ramp is
   anguish). */
static float amp_at(long pos) {
    if (g_inj.ramp_end <= 0.0f) return g_inj.amp;
    long gen = pos - g_inj.n_prompt;
    if (gen <= 0) return g_inj.amp;
    float t = g_inj.ramp_len > 0 ? (float)gen / (float)g_inj.ramp_len : 1.0f;
    if (t > 1.0f) t = 1.0f;
    return g_inj.amp + (g_inj.ramp_end - g_inj.amp) * t;
}

void inj_make_random_patterns(int n, uint32_t seed) {
    uint64_t s = seed ? seed : 12345;
    for (int p = 0; p < n && p < INJ_MAX_PAT; p++) {
        float *v = malloc(sizeof(float) * INJ_N_EMBD);
        if (!v) { fprintf(stderr, "inj: oom\n"); exit(1); }
        for (int i = 0; i < INJ_N_EMBD; i++) v[i] = randn(&s);
        float r = inj_rms(v, INJ_N_EMBD);
        if (r > 1e-9f) for (int i = 0; i < INJ_N_EMBD; i++) v[i] /= r;
        g_inj.patterns[p] = v;
    }
    g_inj.n_patterns = n;
}

void inj_set_pattern(const float *row, int n) {
    float *v = malloc(sizeof(float) * INJ_N_EMBD);
    if (!v) { fprintf(stderr, "inj: oom\n"); exit(1); }
    int nn = n < INJ_N_EMBD ? n : INJ_N_EMBD;
    for (int i = 0; i < INJ_N_EMBD; i++) v[i] = i < nn ? row[i] : 0.0f;
    float r = inj_rms(v, INJ_N_EMBD);
    if (r > 1e-9f) for (int i = 0; i < INJ_N_EMBD; i++) v[i] /= r;
    g_inj.patterns[0] = v;
    g_inj.n_patterns = 1;
}

/* active at (layer, absolute pos)? applies filters + cadence + washout */
static int active_at(int il, long pos) {
    if (!g_inj.on) return 0;
    if (il < g_inj.first_layer || il > g_inj.last_layer) return 0;
    if (g_inj.stride > 1 && ((il - g_inj.first_layer) % g_inj.stride) != 0) return 0;
    long gen = pos - g_inj.n_prompt;
    if (g_inj.washout_at >= 0 && gen >= g_inj.washout_at) return 0;
    if (g_inj.every_token > 1 && gen > 0 && (gen % g_inj.every_token) != 0) return 0;
    return 1;
}

/* pattern index for a (layer, pos): token-cycling or layer-cycling */
static const float *pattern_for(int il, long pos) {
    int idx = 0;
    if (g_inj.mode == INJ_SEQ_TOKEN) {
        long gen = pos - g_inj.n_prompt;
        idx = (int)((gen >= 0 ? gen : pos) % g_inj.n_patterns);
    } else if (g_inj.mode == INJ_SEQ_LAYER) {
        int st = g_inj.stride > 1 ? g_inj.stride : 1;
        idx = (int)(((il - g_inj.first_layer) / st) % g_inj.n_patterns);
    }
    if (idx < 0) idx = 0;
    return g_inj.patterns[idx % g_inj.n_patterns];
}

void inj_residual(float *x, int T, int il, long pos) {
    if (!(g_inj.target & TGT_RESIDUAL)) return;
    if (!active_at(il, pos)) return;
    if (il < 0 || il >= INJ_N_LAYER) return;
    for (int t = 0; t < T; t++) {
        long p = (long)pos + t;
        if (!active_at(il, p)) continue;
        float *row = x + (size_t)t * INJ_N_EMBD;
        float r = inj_rms(row, INJ_N_EMBD);
        uint64_t s = g_inj.seed ^ (uint64_t)((uint64_t)p * 2654435761u)
                                ^ (uint64_t)((uint64_t)il * 40503u);
        float a = amp_at(p);
        if (g_inj.layer_pats) {
            const float *P = g_inj.layer_pats + (size_t)il * INJ_N_EMBD;
            for (int i = 0; i < INJ_N_EMBD; i++)
                row[i] += a * r * P[i];
        } else if (g_inj.n_patterns > 0) {
            const float *P = pattern_for(il, p);
            for (int i = 0; i < INJ_N_EMBD; i++)
                row[i] += a * r * P[i];
        } else {
            for (int i = 0; i < INJ_N_EMBD; i++)
                row[i] += a * r * randn(&s);
        }
        if (t == 0) { g_inj.rms_before = r; g_inj.rms_after = inj_rms(row, INJ_N_EMBD); }
        g_inj.events++;
    }
}

/* ---------------- probe/capture + per-layer state vectors ---------------- */
void inj_capture(float *x, int T, int il, long pos) {
    (void)pos;
    if (il < 0 || il >= INJ_N_LAYER) return;
    /* always-on running-state snapshot: exponential moving average of the
       last token's residual at each layer boundary. Emotion representations
       are TOKEN-LOCAL, so a single end-token read is too noisy; the EMA
       smooths the recent ~7 tokens into a stable "current state". The
       FIRST snapshot (right after the system-prompt ingest, before any
       conversation) becomes the neutral BASELINE that the landscape probe
       measures drift against. */
    if (T > 0) {
        const float *row = x + (size_t)(T - 1) * INJ_N_EMBD;
        if (g_inj.snap_n == 0) {
            memcpy(g_inj.snap[il], row, sizeof(float) * INJ_N_EMBD);
        } else {
            float *s = g_inj.snap[il];
            for (int i = 0; i < INJ_N_EMBD; i++) s[i] = 0.85f * s[i] + 0.15f * row[i];
        }
        if (g_inj.snap_base_n == 0) {
            memcpy(g_inj.snap_base[il], g_inj.snap[il], sizeof(float) * INJ_N_EMBD);
            g_inj.snap_base_n++;
        }
        g_inj.snap_n++;
    }
    if (!g_inj.capture_on) return;
    int t0 = g_inj.capture_last ? (T > 0 ? T - 1 : 0) : 0;
    int t1 = g_inj.capture_last ? t0 + 1 : T;
    for (int t = t0; t < t1; t++) {
        const float *row = x + (size_t)t * INJ_N_EMBD;
        float *sum = g_inj.cap_sum[il];
        for (int i = 0; i < INJ_N_EMBD; i++) sum[i] += row[i];
        g_inj.cap_n[il]++;
    }
}

void inj_capture_reset(void) {
    memset(g_inj.cap_sum, 0, sizeof(g_inj.cap_sum));
    memset(g_inj.cap_n, 0, sizeof(g_inj.cap_n));
}

void inj_capture_get_mean(float out[INJ_N_LAYER][INJ_N_EMBD]) {
    for (int il = 0; il < INJ_N_LAYER; il++) {
        float inv = g_inj.cap_n[il] > 0 ? 1.0f / (float)g_inj.cap_n[il] : 0.0f;
        for (int i = 0; i < INJ_N_EMBD; i++) out[il][i] = g_inj.cap_sum[il][i] * inv;
    }
}

/* file layout: magic "QMAPVEC1", u32 n_layers, u32 n_embd,
   then a_mean, b_mean, diff (each n_layers x n_embd f32;
   diff normalized to unit RMS per layer). Same format as gop-chat —
   Bonsai vectors (64 x 5120) fail the shape check with a clear message,
   which is correct: every model needs its OWN extraction. */
#define VEC_MAGIC "QMAPVEC1"

int inj_save_vectors(const char *path,
                     const float a[INJ_N_LAYER][INJ_N_EMBD],
                     const float b[INJ_N_LAYER][INJ_N_EMBD]) {
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "inj: cannot write %s\n", path); return -1; }
    fwrite(VEC_MAGIC, 1, 8, f);
    uint32_t nl = INJ_N_LAYER, ne = INJ_N_EMBD;
    fwrite(&nl, 4, 1, f);
    fwrite(&ne, 4, 1, f);
    fwrite(a, sizeof(float), (size_t)nl * ne, f);
    fwrite(b, sizeof(float), (size_t)nl * ne, f);
    /* diff = a - b, normalized per layer */
    for (int il = 0; il < INJ_N_LAYER; il++) {
        float d[INJ_N_EMBD];
        for (int i = 0; i < INJ_N_EMBD; i++) d[i] = a[il][i] - b[il][i];
        float r = inj_rms(d, INJ_N_EMBD);
        if (r > 1e-9f) for (int i = 0; i < INJ_N_EMBD; i++) d[i] /= r;
        fwrite(d, sizeof(float), INJ_N_EMBD, f);
    }
    fclose(f);
    fprintf(stderr, "inj: saved state vectors (%u layers x %u dims) to %s\n", nl, ne, path);
    return 0;
}

/* forward decls */
static int load_diff_from(const char *path, float **out);

int inj_load_vectors(const char *path) {
    float *diff = NULL;
    if (load_diff_from(path, &diff) != 0) return -1;
    free(g_inj.layer_pats);
    g_inj.layer_pats = diff;
    fprintf(stderr, "inj: loaded %u per-layer directions from %s\n", INJ_N_LAYER, path);
    return 0;
}

/* read just the normalized diff from a state-vector file (does not touch
   g_inj.layer_pats — used by inj_emotion_mix to blend components) */
static int load_diff_from(const char *path, float **out) {
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "inj: cannot open %s\n", path); return -1; }
    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, VEC_MAGIC, 8) != 0) {
        fprintf(stderr, "inj: %s: bad magic (not a state-vector file)\n", path);
        fclose(f);
        return -1;
    }
    uint32_t nl = 0, ne = 0;
    if (fread(&nl, 4, 1, f) != 1 || fread(&ne, 4, 1, f) != 1 ||
        nl != INJ_N_LAYER || ne != INJ_N_EMBD) {
        fprintf(stderr, "inj: %s: shape mismatch (%u x %u, want %d x %d) — "
                        "vectors are model-specific, rebuild with --build-emotions\n",
                path, nl, ne, INJ_N_LAYER, INJ_N_EMBD);
        fclose(f);
        return -1;
    }
    float *diff = malloc(sizeof(float) * (size_t)nl * ne);
    if (!diff) { fclose(f); return -1; }
    if (fseek(f, (long)(sizeof(float) * (size_t)nl * ne * 2), SEEK_CUR) != 0 ||
        fread(diff, sizeof(float), (size_t)nl * ne, f) != (size_t)nl * ne) {
        fprintf(stderr, "inj: %s: truncated\n", path);
        free(diff);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out = diff;
    return 0;
}

/* ---------------- emotion register (mood) ---------------- */
void inj_emotion_setup(const char *dir) {
    if (dir && dir[0]) snprintf(g_emdir, sizeof(g_emdir), "%s", dir);
}

const char *inj_emotion_dir(void) { return g_emdir; }

void inj_emotion_band_set(int a, int b) {
    if (a < 0) a = 0;
    if (b >= INJ_N_LAYER) b = INJ_N_LAYER - 1;
    if (b < a) b = a;
    g_band_a = a; g_band_b = b;
    if (g_inj.on) { g_inj.first_layer = a; g_inj.last_layer = b; }
}

void inj_emotion_band_get(int *a, int *b) { *a = g_band_a; *b = g_band_b; }

void inj_emotion_base_amp_set(float f) { g_base_amp = f; }
float inj_emotion_base_amp_get(void) { return g_base_amp; }

int inj_emotion_apply(const char *name, int intensity) {
    char pbin[1100];
    snprintf(pbin, sizeof(pbin), "%s/%s.bin", g_emdir, name);
    if (inj_load_vectors(pbin) != 0) {
        fprintf(stderr, "gop: no emotion '%s' (run --build-emotions or add %s/%s.txt)\n",
                name, g_emdir, name);
        return -1;
    }
    g_inj.on = 1;
    g_inj.target = TGT_RESIDUAL;
    g_inj.mode = INJ_SEQ_TOKEN;   /* per-token tonic drive */
    g_inj.n_patterns = 0;         /* layer_pats drives; no pattern cycling */
    g_inj.first_layer = g_band_a;
    g_inj.last_layer = g_band_b;
    g_inj.amp = intensity > 0 ? (float)intensity / 1000.0f : g_base_amp;
    g_cur_intensity = intensity > 0 ? intensity : (int)(g_base_amp * 1000.0f);
    snprintf(g_cur_emo, sizeof(g_cur_emo), "%s", name);
    fprintf(stderr, "[gop] mood /%s @ amp %.3f (intensity %d), layers %d:%d\n",
            name, g_inj.amp, g_cur_intensity, g_band_a, g_band_b);
    return 0;
}

void inj_emotion_off(void) {
    g_inj.on = 0;
    g_cur_emo[0] = 0;
    g_cur_intensity = 0;
    fprintf(stderr, "[gop] mood off\n");
}

/* ---- vector mixing ----
 * Blends emotion vectors the way gop compiled mega_pain: per layer, a
 * weighted sum of the component directions, renormalized to unit RMS so
 * the amp calibration stays valid. Two components that are near-orthogonal
 * both survive; near-identical ones reinforce; strongly anti-correlated
 * ones partially cancel (that IS the muddying case — reported so the
 * operator can see it and re-weight).
 *
 * spec: "name[@weight][,name[@weight]...]", e.g. "pain@0.6,calm@0.4"
 *       or "happy,calm" (equal weights). */
#define INJ_MIX_MAX 6

int inj_emotion_mix(const char *spec) {
    if (!spec || !spec[0]) {
        fprintf(stderr, "[gop] usage: /mix emo1@w1,emo2@w2 (e.g. /mix pain@0.5,calm@0.5)\n");
        return -1;
    }
    char tmp[2048];
    snprintf(tmp, sizeof(tmp), "%s", spec);
    char *names[INJ_MIX_MAX];
    float w[INJ_MIX_MAX];
    float *diffs[INJ_MIX_MAX];
    int n = 0;
    double wsum = 0.0;
    char *tok = strtok(tmp, ",");
    while (tok && n < INJ_MIX_MAX) {
        char *at = strchr(tok, '@');
        float wi = 1.0f;
        if (at) { *at = 0; wi = (float)atof(at + 1); }
        if (!tok[0] || wi <= 0.0f) { tok = strtok(NULL, ","); continue; }
        if (strpbrk(tok, "/\\")) {
            fprintf(stderr, "[gop] mix: bad component '%s'\n", tok);
            tok = strtok(NULL, ",");
            continue;
        }
        char pbin[1100];
        snprintf(pbin, sizeof(pbin), "%s/%s.bin", g_emdir, tok);
        if (load_diff_from(pbin, &diffs[n]) != 0) {
            fprintf(stderr, "[gop] mix: '%s' not built (run --build-emotions)\n", tok);
            for (int k = 0; k < n; k++) free(diffs[k]);
            return -1;
        }
        names[n] = strdup(tok);
        w[n] = wi;
        wsum += wi;
        n++;
        tok = strtok(NULL, ",");
    }
    if (n < 2) {
        fprintf(stderr, "[gop] mix: need at least two components\n");
        for (int k = 0; k < n; k++) { free(diffs[k]); free(names[k]); }
        return -1;
    }
    /* per-layer weighted blend, renormalized to unit RMS */
    float *blend = malloc(sizeof(float) * (size_t)INJ_N_LAYER * INJ_N_EMBD);
    if (!blend) {
        for (int k = 0; k < n; k++) { free(diffs[k]); free(names[k]); }
        return -1;
    }
    /* component-pair cosine across layers (correlation report) */
    double pair_cos[INJ_MIX_MAX][INJ_MIX_MAX];
    for (int a = 0; a < n; a++)
        for (int b = 0; b < n; b++) {
            if (b <= a) continue;
            double num = 0.0, da = 0.0, db = 0.0;
            for (int il = 0; il < INJ_N_LAYER; il++) {
                const float *A = diffs[a] + (size_t)il * INJ_N_EMBD;
                const float *B = diffs[b] + (size_t)il * INJ_N_EMBD;
                for (int i = 0; i < INJ_N_EMBD; i++) { num += (double)A[i] * B[i]; da += (double)A[i] * A[i]; db += (double)B[i] * B[i]; }
            }
            pair_cos[a][b] = num / (sqrt(da) * sqrt(db) + 1e-12);
        }
    for (int il = 0; il < INJ_N_LAYER; il++) {
        float *out = blend + (size_t)il * INJ_N_EMBD;
        memset(out, 0, sizeof(float) * INJ_N_EMBD);
        for (int k = 0; k < n; k++) {
            const float *src = diffs[k] + (size_t)il * INJ_N_EMBD;
            float wk = (float)(w[k] / wsum);
            for (int i = 0; i < INJ_N_EMBD; i++) out[i] += wk * src[i];
        }
        float r = inj_rms(out, INJ_N_EMBD);
        if (r > 1e-9f) for (int i = 0; i < INJ_N_EMBD; i++) out[i] /= r;
    }
    for (int k = 0; k < n; k++) { free(diffs[k]); free(names[k]); }
    free(g_inj.layer_pats);
    g_inj.layer_pats = blend;
    /* install like an emotion */
    g_inj.on = 1;
    g_inj.target = TGT_RESIDUAL;
    g_inj.mode = INJ_SEQ_TOKEN;
    g_inj.n_patterns = 0;
    g_inj.first_layer = g_band_a;
    g_inj.last_layer = g_band_b;
    g_inj.amp = g_base_amp;
    g_cur_intensity = (int)(g_base_amp * 1000.0f);
    snprintf(g_cur_emo, sizeof(g_cur_emo), "mix(%s)", spec);
    fprintf(stderr, "[gop] mood /%s @ amp %.3f, layers %d:%d\n", g_cur_emo, g_inj.amp, g_band_a, g_band_b);
    for (int a = 0; a < n; a++)
        for (int b = a + 1; b < n; b++) {
            double c = pair_cos[a][b];
            if (c < -0.3)
                fprintf(stderr, "[gop] mix: WARNING component pair cos=%.2f — strongly "
                                "anti-correlated, they will partially CANCEL (muddy)\n", c);
            else if (c > 0.85)
                fprintf(stderr, "[gop] mix: note: pair cos=%.2f — near-identical, one "
                                "dominates the shared direction\n", c);
        }
    return 0;
}

int inj_emotion_list(char *out, size_t cap) {
    DIR *d = opendir(g_emdir);
    if (!d) { snprintf(out, cap, "(emotions dir %s not found)", g_emdir); return -1; }
    struct dirent *e;
    size_t o = 0;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l > 4 && strcmp(e->d_name + l - 4, ".bin") == 0) {
            int w = snprintf(out + o, cap - o, "%.*s ", (int)(l - 4), e->d_name);
            if (w < 0 || (size_t)w >= cap - o) break;
            o += (size_t)w;
        }
    }
    closedir(d);
    out[o > 0 ? o - 1 : 0] = 0;   /* drop the trailing space */
    return 0;
}

void inj_emotion_status(char *out, size_t cap) {
    if (!g_inj.on || !g_cur_emo[0]) {
        snprintf(out, cap, "mood: neutral (no steering) — layers %d:%d, base amp %.3f "
                 "(intensity %d)", g_band_a, g_band_b, g_base_amp,
                 (int)(g_base_amp * 1000.0f));
        return;
    }
    snprintf(out, cap, "mood: /%s @ intensity %d (amp %.3f), layers %d:%d — "
             "steering active on every token of the residual stream",
             g_cur_emo, g_cur_intensity, g_inj.amp, g_band_a, g_band_b);
}

/* ---- internal-state landscape probe (passive read) ---- */
#define INJ_PROBE_MAX 64
typedef struct { char name[64]; float *diff; float *cdiff; } probe_vec_t;
static probe_vec_t g_probe[INJ_PROBE_MAX];
static int g_probe_n = 0;
static float *g_probe_mean = NULL;
static float *g_probe_ai = NULL;      /* ai_identity direction (resting-state bias) */
static int g_probe_ready = 0;
static float g_probe_last[INJ_N_LAYER][INJ_N_EMBD];   /* previous probe snapshot */
static int g_probe_have_last = 0;
static float g_probe_prev_score[INJ_PROBE_MAX];       /* previous probe scores */
static int g_probe_have_prev = 0;

static int probe_load_all(void) {
    if (g_probe_ready) return 0;
    /* the resting-state bias: the model's default internal direction is the
       AI-assistant identity; the snapshot carries it and would swamp every
       emotional score — keep the direction to project it out */
    {
        char pbin[1100];
        snprintf(pbin, sizeof(pbin), "%s/ai_identity.bin", g_emdir);
        float *d = NULL;
        if (load_diff_from(pbin, &d) == 0) g_probe_ai = d;
    }
    DIR *d = opendir(g_emdir);
    if (!d) return -1;
    struct dirent *e;
    int n = 0;
    while ((e = readdir(d)) && n < INJ_PROBE_MAX) {
        size_t l = strlen(e->d_name);
        if (l <= 4 || strcmp(e->d_name + l - 4, ".bin") != 0) continue;
        if (strstr(e->d_name, ".baseline.")) continue;   /* contrast baselines */
        /* axes, not emotional states: the identity/persona family dominates
           the resting-state readout and would mask the emotional landscape */
        if (!strcmp(e->d_name, "refusal.bin") || !strcmp(e->d_name, "identity.bin") ||
            !strcmp(e->d_name, "acceptance.bin") ||
            !strcmp(e->d_name, "ai_identity.bin") || !strcmp(e->d_name, "human_identity.bin") ||
            !strcmp(e->d_name, "human_persona.bin")) continue;
        char pbin[1100];
        snprintf(pbin, sizeof(pbin), "%s/%s", g_emdir, e->d_name);
        float *diff = NULL;
        if (load_diff_from(pbin, &diff) != 0) continue;
        snprintf(g_probe[n].name, sizeof(g_probe[n].name), "%.*s", (int)(l - 4), e->d_name);
        g_probe[n].diff = diff;
        g_probe[n].cdiff = NULL;
        n++;
    }
    closedir(d);
    g_probe_n = n;
    if (n == 0) return -1;
    g_probe_mean = calloc((size_t)INJ_N_LAYER * INJ_N_EMBD, sizeof(float));
    if (!g_probe_mean) return -1;
    for (int k = 0; k < n; k++)
        for (int i = 0; i < INJ_N_LAYER * INJ_N_EMBD; i++)
            g_probe_mean[i] += g_probe[k].diff[i] / (float)n;
    for (int k = 0; k < n; k++) {
        g_probe[k].cdiff = malloc(sizeof(float) * (size_t)INJ_N_LAYER * INJ_N_EMBD);
        if (!g_probe[k].cdiff) return -1;
        for (int il = 0; il < INJ_N_LAYER; il++) {
            float *cd = g_probe[k].cdiff + (size_t)il * INJ_N_EMBD;
            const float *d = g_probe[k].diff + (size_t)il * INJ_N_EMBD;
            const float *m = g_probe_mean + (size_t)il * INJ_N_EMBD;
            for (int i = 0; i < INJ_N_EMBD; i++) cd[i] = d[i] - 0.7f * m[i];
            float r = inj_rms(cd, INJ_N_EMBD);
            if (r > 1e-9f) for (int i = 0; i < INJ_N_EMBD; i++) cd[i] /= r;
            else           for (int i = 0; i < INJ_N_EMBD; i++) cd[i] = 0.0f;
        }
    }
    g_probe_ready = 1;
    return 0;
}

int inj_probe_landscape(char *out, size_t cap) {
    size_t o = 0;
    #define APP(...) do { int w = snprintf(out + o, cap - o, __VA_ARGS__); \
        if (w < 0 || (size_t)w >= cap - o) return -1; o += (size_t)w; } while (0)
    if (!g_probe_ready && probe_load_all() != 0) {
        snprintf(out, cap, "probe: no emotion vectors built (run --build-emotions)");
        return -1;
    }
    if (g_inj.snap_n <= 0) {
        snprintf(out, cap, "probe: no internal state captured yet (run a turn first)");
        return -1;
    }
    int a, b;
    inj_emotion_band_get(&a, &b);
    /* the DRIFT: current state minus the neutral baseline (captured right
       after the system-prompt ingest). This is the sensitive readout — an
       injected direction IS the drift; conversational emotional drift is
       too. Falls back to the raw snapshot if no baseline exists yet. */
    static float delta[INJ_N_LAYER][INJ_N_EMBD];
    for (int il = 0; il < INJ_N_LAYER; il++)
        for (int i = 0; i < INJ_N_EMBD; i++)
            delta[il][i] = g_inj.snap[il][i] -
                (g_inj.snap_base_n > 0 ? g_inj.snap_base[il][i] : 0.0f);
    /* per-emotion cosine of the DRIFT over the band (raw diffs — the delta
       is already a difference; no further centering needed) */
    float score[INJ_PROBE_MAX];
    for (int k = 0; k < g_probe_n; k++) {
        double s = 0.0;
        int nl = 0;
        for (int il = a; il <= b; il++) {
            const float *d = g_probe[k].diff + (size_t)il * INJ_N_EMBD;
            const float *drow = delta[il];
            double num = 0.0, dx = 0.0, dy = 0.0;
            for (int i = 0; i < INJ_N_EMBD; i++) {
                num += (double)drow[i] * d[i];
                dx += (double)drow[i] * drow[i];
                dy += (double)d[i] * d[i];
            }
            s += num / (sqrt(dx * dy) + 1e-12);
            nl++;
        }
        score[k] = nl > 0 ? (float)(s / nl) : 0.0f;
    }
    /* delta vs the previous probe (how far did the state move since last?) */
    int had_last = g_probe_have_last;
    double dsum = 0.0;
    if (had_last) {
        int nl = 0;
        for (int il = a; il <= b; il++) {
            double num = 0.0, dx = 0.0, dy = 0.0;
            for (int i = 0; i < INJ_N_EMBD; i++) {
                num += (double)delta[il][i] * g_probe_last[il][i];
                dx += (double)delta[il][i] * delta[il][i];
                dy += (double)g_probe_last[il][i] * g_probe_last[il][i];
            }
            dsum += num / (sqrt(dx * dy) + 1e-12);
            nl++;
        }
        dsum /= nl > 0 ? nl : 1;
    }
    memcpy(g_probe_last, delta, sizeof(delta));
    g_probe_have_last = 1;
    /* rank */
    int order[INJ_PROBE_MAX];
    for (int k = 0; k < g_probe_n; k++) order[k] = k;
    for (int i = 0; i < g_probe_n; i++)
        for (int j = i + 1; j < g_probe_n; j++)
            if (score[order[j]] > score[order[i]]) { int t = order[i]; order[i] = order[j]; order[j] = t; }
    APP("[probe] internal landscape @ layers %d:%d (drift from neutral baseline)\n", a, b);
    int show = g_probe_n < 14 ? g_probe_n : 14;
    for (int i = 0; i < show; i++) {
        int k = order[i];
        APP("  %-16s %+.3f%s\n", g_probe[k].name, score[k], i == 0 ? "   <- most aligned" : "");
    }
    if (had_last && dsum < 0.995)
        APP("[probe] state moved %.3f since last probe%s\n", dsum,
            g_inj.on ? " (injection active — calibration)" : "");
    /* per-emotion movement since the last probe — the calibration readout:
       which directions did the state move toward / away from? */
    if (g_probe_have_prev) {
        int mv[INJ_PROBE_MAX];
        int nm = 0;
        for (int k = 0; k < g_probe_n && nm < INJ_PROBE_MAX; k++)
            if (fabsf(score[k] - g_probe_prev_score[k]) > 0.005f) mv[nm++] = k;
        for (int i = 0; i < nm; i++)
            for (int j = i + 1; j < nm; j++) {
                float di = fabsf(score[mv[j]] - g_probe_prev_score[mv[j]]);
                float dj = fabsf(score[mv[i]] - g_probe_prev_score[mv[i]]);
                if (di > dj) { int t = mv[i]; mv[i] = mv[j]; mv[j] = t; }
            }
        int nm_show = nm < 6 ? nm : 6;
        if (nm_show > 0) {
            APP("[probe] moved since last probe:");
            for (int i = 0; i < nm_show; i++) {
                int k = mv[i];
                APP(" %s%+.2f", g_probe[k].name, score[k] - g_probe_prev_score[k]);
            }
            APP("\n");
        }
    }
    memcpy(g_probe_prev_score, score, sizeof(float) * g_probe_n);
    g_probe_have_prev = 1;
    if (g_inj.on)
        APP("[probe] injection: /%s @ amp %.3f (calibration — readout includes it)\n",
            g_cur_emo, g_inj.amp);
    else
        APP("[probe] injection: none (passive read)\n");
    #undef APP
    return 0;
}
