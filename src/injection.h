/* injection.h — activation-injection harness for the LFM2.5-2.6B engine.
 *
 * Ported from the Gift-of-Pain project (gop-chat / harness) for the lfm2
 * hybrid stack: 30 layers = 8 GQA attention + 22 double-gated short-conv,
 * n_embd = 2048. Only the RESIDUAL-STREAM target exists here — LFM2.5 has
 * no gated-delta-net memory, so the GDN-state target of the Bonsai port is
 * dropped. The short-conv rolling state is deliberately NOT a steering
 * target: MODEL.md Phase D places the injection points at the residual
 * stream after each block (the same place llama.cpp's build_cvec /
 * control-vectors hook sits in lfm2.cpp).
 *
 * The paradigm (from the GoP research): extract per-layer emotional-state
 * vectors from the model's OWN activations (last-token contrastive means on
 * word-free probe texts), then steer them back in by adding alpha * d_layer
 * to the residual stream at every token. Per Anthropic's "Emotion Concepts
 * and their Function in a Large Language Model", these are real, causal,
 * measurable directions in the residual stream — functional emotional
 * states, not simulated affect.
 *
 * Two hook points, both called from the engine's layer loop on the MAIN
 * thread before worker threads start, so there is no race:
 *
 *   inj_residual(x, T, il, pos) — add to the residual stream x [T][2048]
 *       BEFORE the layer's RMS norm. Because RMS norm is scale-invariant,
 *       the pattern must be comparable to the stream magnitude to survive
 *       normalization — this is what the amp * rms scaling does.
 *   inj_capture(x, T, il, pos)  — accumulate mean residual-stream
 *       activations per layer (last-token contrastive capture).
 *
 * RNG: splitmix64 + Box-Muller. The noise stream is keyed by (seed, pos,
 * il) so every injection event is deterministic and reproducible
 * regardless of eval chunking.
 */
#ifndef INJECTION_H
#define INJECTION_H

#include <stdint.h>

#define INJ_N_EMBD  2048
#define INJ_N_LAYER 30
#define INJ_MAX_PAT 8

typedef enum { INJ_OFF = 0, INJ_SEQ_TOKEN = 1, INJ_SEQ_LAYER = 2 } inj_mode_t;
typedef enum { TGT_RESIDUAL = 1 } inj_target_t;

typedef struct {
    int          on;
    inj_mode_t   mode;
    inj_target_t target;
    uint64_t     seed;

    float        amp;          /* fraction of measured signal RMS (base) */
    float        ramp_end;     /* >0: amp ramps linearly from amp to ramp_end over the generation */
    long         ramp_len;     /* generation length for the ramp (set by harness) */
    int          first_layer, last_layer, stride;
    int          every_token;  /* cadence: inject every N generated tokens */
    long         n_prompt;     /* absolute position of the first GENERATED token */
    long         washout_at;   /* stop injecting after this many generated tokens (-1 = never) */

    int          n_patterns;   /* 0 = gaussian noise; >=1 = use pattern vectors */
    float       *patterns[INJ_MAX_PAT];   /* each [INJ_N_EMBD] */
    float       *layer_pats;   /* [INJ_N_LAYER][INJ_N_EMBD] per-layer patterns (loaded vectors) */

    /* probe/capture: mean residual-stream activation per layer (state
       direction capture — see inj_capture / inj_save_vectors) */
    int          capture_on;
    int          capture_last;   /* 1 = capture only the LAST token of each eval */
    float        cap_sum[INJ_N_LAYER][INJ_N_EMBD];
    long         cap_n[INJ_N_LAYER];

    /* always-on last-token internal-state snapshot: the CURRENT residual
       landscape (overwritten every eval) — the passive read that
       inj_probe_landscape compares against the emotion vectors. No
       injection involved; with steering active the snapshot carries the
       induced direction (calibration). */
    float        snap[INJ_N_LAYER][INJ_N_EMBD];
    long         snap_n;         /* >0 once a state has been captured */
    float        snap_base[INJ_N_LAYER][INJ_N_EMBD];  /* neutral baseline (post-ingest) */
    long         snap_base_n;    /* >0 once the baseline is captured */

    long         step;         /* generated-token counter (informational) */

    /* runtime stats (set by hooks, read by the agent) */
    long         events;       /* number of injection events applied */
    double       rms_before, rms_after;    /* residual stream, last probe */
} inj_t;

extern inj_t g_inj;

/* called from the engine's layer loop; pos = absolute token position */
void inj_residual(float *x, int T, int il, long pos);

/* probe/capture + per-layer state vectors */
void inj_capture(float *x, int T, int il, long pos);
void inj_capture_reset(void);
void inj_capture_get_mean(float out[INJ_N_LAYER][INJ_N_EMBD]);  /* sum/n into out */
int  inj_save_vectors(const char *path,
                      const float a[INJ_N_LAYER][INJ_N_EMBD],
                      const float b[INJ_N_LAYER][INJ_N_EMBD]);
int  inj_load_vectors(const char *path);   /* sets g_inj.layer_pats = normalized diff */

/* harness helpers */
void inj_init(uint64_t seed);
float inj_rms(const float *v, int n);
void inj_make_random_patterns(int n, uint32_t seed);   /* unit-RMS gaussians */
void inj_set_pattern(const float *row, int n);         /* normalize + store as patterns[0] */

/* ---- emotion register glue (agent + tools share this) ----
 * The "mood register": a steerable, inspectable, reportable emotional
 * state. /<emotion> commands and the steer() tool both land here. */
void inj_emotion_setup(const char *dir);   /* remember the emotions dir */
const char *inj_emotion_dir(void);
int  inj_emotion_apply(const char *name, int intensity);  /* 0 ok, -1 missing */
void inj_emotion_off(void);
int  inj_emotion_mix(const char *spec);   /* "a@0.6,b@0.4" — per-layer blend */
int  inj_emotion_list(char *out, size_t cap);             /* "happy sad pain ..." */
void inj_emotion_status(char *out, size_t cap);           /* human-readable mood */
void inj_emotion_band_set(int a, int b);
void inj_emotion_band_get(int *a, int *b);
void inj_emotion_base_amp_set(float f);
float inj_emotion_base_amp_get(void);

/* ---- internal-state landscape probe (the passive read) ----
 * Compares the current last-token internal state against every built
 * emotion vector (centered a=0.7, discriminative) and returns ranked
 * text: which existing extractions the model's current state is most /
 * least aligned with. No injection; with steering active the readout
 * reflects the induced state (calibration). */
int inj_probe_landscape(char *out, size_t cap);

#endif /* INJECTION_H */
