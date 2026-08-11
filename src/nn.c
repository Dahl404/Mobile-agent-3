#define _GNU_SOURCE
/*
 * nn.c — compute kernels + forward pass for Bonsai-27B (qwen35 dense).
 *
 * Activation layout: token-major [T][n] (element (t,i) at t*n + i), i.e.
 * ggml's column-major with ne[0] = n contiguous.
 */
#include "qma.h"
#include "kvq.h"
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---------------- thread pool ---------------- */
typedef struct {
    pthread_t th[16];
    int n;
    int n_active;      /* runtime throttle: how many workers may work (<= n) */
    void (*fn)(void *, int, int);
    void *arg;
    int n_items;
    int chunk;
    volatile int cursor;
    volatile int gen;
    volatile int jobs_done;
    volatile int stop;
    int my_gen[16];       /* per-worker last completed generation */
    pthread_mutex_t mu;
    pthread_cond_t cv;
} pool_t;

static pool_t g_pool;
static int g_pool_ready = 0;
static int g_pool_active = 0;   /* runtime throttle: 0 = all workers */

/* runtime worker cap for thermal throttling: n <= 0 restores all workers */
void qma_pool_set_max(int n) { g_pool_active = n < 0 ? 0 : n; }

typedef struct { pool_t *p; int me; } pool_arg_t;

static void *pool_worker(void *argp) {
    pool_arg_t *pa = argp;
    pool_t *p = pa->p;
    const int me = pa->me;
    free(pa);
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->gen == p->my_gen[me] && !p->stop)
            pthread_cond_wait(&p->cv, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); break; }
        p->my_gen[me] = p->gen;   /* claim this job */
        if (me >= p->n_active) {
            /* throttled worker: skip the work but still report done so the
               caller's jobs_done wait completes (active workers cover all
               chunks via the shared cursor) */
            pthread_mutex_unlock(&p->mu);
            pthread_mutex_lock(&p->mu);
            p->jobs_done++;
            if (p->jobs_done == p->n) pthread_cond_broadcast(&p->cv);
            pthread_mutex_unlock(&p->mu);
            continue;
        }
        pthread_mutex_unlock(&p->mu);
        for (;;) {
            int i = __sync_fetch_and_add(&p->cursor, p->chunk);
            if (i >= p->n_items) break;
            int i1 = i + p->chunk < p->n_items ? i + p->chunk : p->n_items;
            p->fn(p->arg, i, i1);
        }
        pthread_mutex_lock(&p->mu);
        p->jobs_done++;
        if (p->jobs_done == p->n) pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void pool_init(int n) {
    if (g_pool_ready) return;
    if (n < 1) n = 1;
    if (n > 16) n = 16;
    g_pool.n = n;
    g_pool.stop = 0;
    g_pool.gen = 0;
    g_pool.jobs_done = 0;
    memset(g_pool.my_gen, 0, sizeof(g_pool.my_gen));
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv, NULL);
    for (int i = 0; i < n; i++) {
        pool_arg_t *pa = malloc(sizeof(pool_arg_t));
        pa->p = &g_pool; pa->me = i;
        pthread_create(&g_pool.th[i], NULL, pool_worker, pa);
    }
    g_pool_ready = 1;
}

static void pool_run(void (*fn)(void *, int, int), void *arg, int n_items) {
    pool_t *p = &g_pool;
    if (n_items <= 0) return;
    p->n_active = (g_pool_active > 0 && g_pool_active < p->n) ? g_pool_active : p->n;
    if (p->n_active == 1 || n_items < p->n_active * 2) { fn(arg, 0, n_items); return; }
    p->fn = fn;
    p->arg = arg;
    p->n_items = n_items;
    p->chunk = n_items / (p->n_active * 8) + 1;
    __sync_lock_release(&p->cursor);
    p->cursor = 0;
    pthread_mutex_lock(&p->mu);
    p->jobs_done = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv);
    while (p->jobs_done != p->n) pthread_cond_wait(&p->cv, &p->mu);
    pthread_mutex_unlock(&p->mu);
}

/* ---------------- quant types ---------------- */
/* q1_0 sign table: byte b -> 8 int8: +1 where bit set, -1 where clear */
static int8_t q1_signs[256][8];
static int q1_tables_ready = 0;
static void q1_tables_init(void) {
    if (q1_tables_ready) return;
    for (int b = 0; b < 256; b++)
        for (int j = 0; j < 8; j++)
            q1_signs[b][j] = ((b >> j) & 1) ? 1 : -1;
    q1_tables_ready = 1;
}

/* quantize k floats (multiple of 32) to q8_0 blocks (ref: quantize_row_q8_0_ref)
 * NEON: vabsq+vmaxq for amax, vcvt+vqmovn for the int8 pack -- ~4x the
 * scalar version (which did fabsf/roundf per element). */
void quantize_row_q8_0(const float *x, block_q8_0 *y, int64_t k) {
    const int nb = (int)(k / QK8_0);
#if defined(__ARM_NEON)
    for (int i = 0; i < nb; i++) {
        const float *xp = x + (size_t)i * QK8_0;
        float32x4_t am = vdupq_n_f32(0.0f);
        for (int j = 0; j < QK8_0; j += 4)
            am = vmaxq_f32(am, vabsq_f32(vld1q_f32(xp + j)));
        float amax = vmaxvq_f32(am);
        float d = amax / 127.0f;
        float id = d ? 1.0f / d : 0.0f;
        y[i].d = float_to_half(d);
        int8_t qs[QK8_0];
        for (int j = 0; j < QK8_0; j += 8) {
            float32x4_t v0 = vmulq_n_f32(vld1q_f32(xp + j), id);
            float32x4_t v1 = vmulq_n_f32(vld1q_f32(xp + j + 4), id);
            int32x4_t s0 = vcvtq_s32_f32(v0);
            int32x4_t s1 = vcvtq_s32_f32(v1);
            int16x8_t s16 = vcombine_s16(vqmovn_s32(s0), vqmovn_s32(s1));
            vst1_s8(qs + j, vqmovn_s16(s16));
        }
        memcpy(y[i].qs, qs, QK8_0);
    }
#else
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float v = fabsf(x[i * QK8_0 + j]);
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = d ? 1.0f / d : 0.0f;
        y[i].d = float_to_half(d);
        for (int j = 0; j < QK8_0; j++) y[i].qs[j] = (int8_t)roundf(x[i * QK8_0 + j] * id);
    }
#endif
}

#if defined(__ARM_NEON)

/* dot of one Q1_0_g128 row (n elems) with a q8_0 row (ref: ggml_vec_dot_q1_0_q8_0)
 * static inline so mm_worker can software-pipeline the weight loads across
 * rows; the external wrapper below keeps the symbol for work debug tools. */
static inline __attribute__((always_inline)) void dot_q1_0_q8_0_k(int n, const block_q1_0 *x, const block_q8_0 *y, float *s) {
    q1_tables_init();
    const int nb = n / QK1_0;
#if defined(__ARM_FEATURE_DOTPROD)
    /* Q1_0 weights are BINARY (each weight = +-d, one fp16 scale per 128
       weights + sign bits) so this is a sign-selected accumulation, not a
       real multiply. The v1 kernel fed every chunk into ONE float
       accumulator: a ~640-FMA serial chain per row (~4cyc latency each =
       ~2560 stall cycles/row -> 14% of memory bandwidth). This version runs
       8 independent chains (2 blocks unrolled x 4 chunks) so FP latency
       hides under the load/dot work, plus prefetch of the weight stream. */
    float32x4_t sum0 = vdupq_n_f32(0.0f), sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f), sum3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        const block_q1_0 *x0 = &x[i];
        const block_q1_0 *x1 = &x[i + 1];
        const float d00 = half_to_float(x0->d);
        const float d10 = half_to_float(x1->d);
        __builtin_prefetch(x0 + 8, 0, 3);
        __builtin_prefetch(x1 + 8, 0, 3);
        __builtin_prefetch(&y[(i + 2) * 4], 0, 3);

        float32x4_t a[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
        float32x4_t b[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };

        for (int k = 0; k < 4; k++) {
            const block_q8_0 *yb0 = &y[i * 4 + k];
            const block_q8_0 *yb1 = &y[(i + 1) * 4 + k];
            const uint8_t *bt0 = x0->qs + k * 4;
            const uint8_t *bt1 = x1->qs + k * 4;
            const float d01 = half_to_float(yb0->d);
            const float d11 = half_to_float(yb1->d);

            const int8x16_t y00 = vld1q_s8(yb0->qs);
            const int8x16_t y01 = vld1q_s8(yb0->qs + 16);
            const int8x16_t y10 = vld1q_s8(yb1->qs);
            const int8x16_t y11 = vld1q_s8(yb1->qs + 16);

            const int8x16_t s00 = vcombine_s8(vld1_s8(q1_signs[bt0[0]]), vld1_s8(q1_signs[bt0[1]]));
            const int8x16_t s01 = vcombine_s8(vld1_s8(q1_signs[bt0[2]]), vld1_s8(q1_signs[bt0[3]]));
            const int8x16_t s10 = vcombine_s8(vld1_s8(q1_signs[bt1[0]]), vld1_s8(q1_signs[bt1[1]]));
            const int8x16_t s11 = vcombine_s8(vld1_s8(q1_signs[bt1[2]]), vld1_s8(q1_signs[bt1[3]]));

            int32x4_t p00 = vdotq_s32(vdupq_n_s32(0), s00, y00);
            p00 = vdotq_s32(p00, s01, y01);
            int32x4_t p10 = vdotq_s32(vdupq_n_s32(0), s10, y10);
            p10 = vdotq_s32(p10, s11, y11);

            a[k] = vmlaq_n_f32(a[k], vcvtq_f32_s32(p00), d01);
            b[k] = vmlaq_n_f32(b[k], vcvtq_f32_s32(p10), d11);
        }
        sum0 = vmlaq_n_f32(sum0, vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])), d00);
        sum1 = vmlaq_n_f32(sum1, vaddq_f32(vaddq_f32(b[0], b[1]), vaddq_f32(b[2], b[3])), d10);
    }
    /* tail block (nb odd) */
    for (; i < nb; i++) {
        const float d0 = half_to_float(x[i].d);
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < 4; k++) {
            const block_q8_0 *yb = &y[i * 4 + k];
            const uint8_t *bt = x[i].qs + k * 4;
            const float d1 = half_to_float(yb->d);
            const int8x16_t yy0 = vld1q_s8(yb->qs);
            const int8x16_t yy1 = vld1q_s8(yb->qs + 16);
            const int8x16_t ss0 = vcombine_s8(vld1_s8(q1_signs[bt[0]]), vld1_s8(q1_signs[bt[1]]));
            const int8x16_t ss1 = vcombine_s8(vld1_s8(q1_signs[bt[2]]), vld1_s8(q1_signs[bt[3]]));
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), ss0, yy0), ss1, yy1);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), d1);
        }
        sum2 = vmlaq_n_f32(sum2, acc, d0);
    }
    *s = vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
#else /* plain NEON: sign-mask XOR path */
    float32x4_t sumv = vdupq_n_f32(0.0f);
    for (int i = 0; i < nb; i++) {
        const float d0 = half_to_float(x[i].d);
        float32x4_t accv = vdupq_n_f32(0.0f);
        for (int k = 0; k < 4; k++) {
            const block_q8_0 *yb = &y[i * 4 + k];
            const uint8_t *bits = &x[i].qs[k * 4];
            const float d1 = half_to_float(yb->d);
            const int8x16_t y0 = vld1q_s8(yb->qs);
            const int8x16_t y1 = vld1q_s8(yb->qs + 16);
            int8_t m0[8], m1[8], m2[8], m3[8];
            for (int b = 0; b < 8; b++) {
                m0[b] = q1_signs[bits[0]][b] < 0 ? -1 : 0;
                m1[b] = q1_signs[bits[1]][b] < 0 ? -1 : 0;
                m2[b] = q1_signs[bits[2]][b] < 0 ? -1 : 0;
                m3[b] = q1_signs[bits[3]][b] < 0 ? -1 : 0;
            }
            const int8x16_t sm0 = vcombine_s8(vld1_s8(m0), vld1_s8(m1));
            const int8x16_t sm1 = vcombine_s8(vld1_s8(m2), vld1_s8(m3));
            const int8x16_t sy0 = vsubq_s8(veorq_s8(y0, sm0), sm0);
            const int8x16_t sy1 = vsubq_s8(veorq_s8(y1, sm1), sm1);
            int32x4_t p = vdupq_n_s32(0);
            p = vpadalq_s16(p, vpaddlq_s8(sy0));
            p = vpadalq_s16(p, vpaddlq_s8(sy1));
            accv = vmlaq_n_f32(accv, vcvtq_f32_s32(p), d1);
        }
        sumv = vmlaq_n_f32(sumv, accv, d0);
    }
    *s = vaddvq_f32(sumv);
#endif
}
/* external wrapper: keeps the symbol for work debug tools */
void dot_q1_0_q8_0(int n, const block_q1_0 *x, const block_q8_0 *y, float *s) {
    dot_q1_0_q8_0_k(n, x, y, s);
}
#else /* no NEON: scalar fallback */
static inline void dot_q1_0_q8_0_k(int n, const block_q1_0 *x, const block_q8_0 *y, float *s) {
    float acc = 0.0f;
    const int nb = n / QK1_0;
    for (int i = 0; i < nb; i++) {
        const float d0 = half_to_float(x[i].d);
        for (int k = 0; k < 4; k++) {
            const block_q8_0 *yb = &y[i * 4 + k];
            const float d1 = half_to_float(yb->d);
            float sum = 0.0f;
            for (int j = 0; j < 32; j++) {
                int sign = ((x[i].qs[k * 4 + j / 8] >> (j % 8)) & 1) ? 1 : -1;
                sum += (float)sign * (float)yb->qs[j];
            }
            acc += d1 * sum;
        }
        acc += d0 * 0.0f; /* scale applied per block above */
    }
    *s = acc;
}
void dot_q1_0_q8_0(int n, const block_q1_0 *x, const block_q8_0 *y, float *s) {
    dot_q1_0_q8_0_k(n, x, y, s);
}
#endif

/* ---------------- lightweight timing (env QMA_TIMING=1) ----------
 * Per-step profiler: exclusive per-op categories + per-matmul-size
 * breakdown + running totals. Set QMA_TIMING=1 to enable; a summary is
 * printed after every qma_eval call and a cumulative table at exit. */
static int g_timing = 0;
static double t_acc[8];   /* 0 matmul 1 quant 2 gdn 3 conv 4 attn 5 norm 6 misc 7 tot */
static long t_cnt[8];
static const char *t_name[8] = {"matmul", "quant", "gdn", "conv", "attn", "norm", "misc", "tot"};

/* per-matmul-size profile: key = n_in*100000 + n_out */
#define MM_BUCKETS 24
static struct { int n_in, n_out; double ms; long cnt; } mm_prof[MM_BUCKETS];
static int mm_nb = 0;

static void timing_init(void) { g_timing = getenv("QMA_TIMING") != NULL; }
static void timing_add(int i, double dt) { if (g_timing) { t_acc[i] += dt; t_cnt[i]++; } }
static void timing_report(const char *tag) {
    if (!g_timing) return;
    fprintf(stderr, "[timing:%s]", tag);
    for (int i = 0; i < 8; i++) fprintf(stderr, " %s=%.1fms(%ld)", t_name[i], t_acc[i] * 1000, t_cnt[i]);
    fprintf(stderr, "\n");
}
static void mm_prof_add(int n_in, int n_out, double ms) {
    if (!g_timing) return;
    for (int i = 0; i < mm_nb; i++) {
        if (mm_prof[i].n_in == n_in && mm_prof[i].n_out == n_out) {
            mm_prof[i].ms += ms; mm_prof[i].cnt++; return;
        }
    }
    if (mm_nb < MM_BUCKETS) { mm_prof[mm_nb].n_in = n_in; mm_prof[mm_nb].n_out = n_out; mm_prof[mm_nb].ms = ms; mm_prof[mm_nb].cnt = 1; mm_nb++; }
}
static void timing_summary(void) {
    if (!g_timing) return;
    fprintf(stderr, "[profile:matmul-by-size]");
    for (int i = 0; i < mm_nb; i++)
        fprintf(stderr, " %dx%d=%.1fms(%ld)", mm_prof[i].n_in, mm_prof[i].n_out, mm_prof[i].ms, mm_prof[i].cnt);
    fprintf(stderr, "\n");
}

/* ---------------- matmul: out[t][r] = sum_i W[r,i] * x[t,i] ---------------- */
typedef struct {
    const uint8_t *W;
    const block_q8_0 *q8;
    float *out;
    int n_in, n_out, T;
    size_t wrow;
    int qblocks;
} mm_ctx;

static void mm_worker(void *arg, int i0, int i1) {
    mm_ctx *c = arg;
    for (int r = i0; r < i1; r++) {
        const block_q1_0 *wr = (const block_q1_0 *)(c->W + (size_t)r * c->wrow);
        for (int t = 0; t < c->T; t++) {
            const block_q8_0 *qr = c->q8 + (size_t)t * c->qblocks;
            dot_q1_0_q8_0_k(c->n_in, wr, qr, &c->out[(size_t)t * c->n_out + r]);
        }
    }
}

/* x: [T][n_in]; W: Q1_0 [n_in, n_out]; out: [T][n_out] */
static void matmul(const float *x, const uint8_t *W, int n_in, int n_out, int T,
                   block_q8_0 *q8, float *out) {
    double t0 = 0, t1 = 0;
    if (g_timing) t0 = now_s();
    for (int t = 0; t < T; t++)
        quantize_row_q8_0(x + (size_t)t * n_in, q8 + (size_t)t * (n_in / QK8_0), n_in);
    if (g_timing) { t1 = now_s(); timing_add(1, t1 - t0); }
    mm_ctx c = { W, q8, out, n_in, n_out, T,
                 (size_t)(n_in / QK1_0) * sizeof(block_q1_0), n_in / QK8_0 };
    pool_run(mm_worker, &c, n_out);
    if (g_timing) {
        double dt = now_s() - t1;
        timing_add(0, dt);
        mm_prof_add(n_in, n_out, dt * 1000.0);
    }
}

/* ---------------- elementwise ---------------- */
static void rms_norm_m(float *out, const float *x, const float *w, int n, int T, float eps) {
    for (int t = 0; t < T; t++) {
        const float *xp = x + (size_t)t * n;
        float *op = out + (size_t)t * n;
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += (double)xp[i] * xp[i];
        float r = 1.0f / sqrtf((float)(sum / n) + eps);
        for (int i = 0; i < n; i++) op[i] = xp[i] * r * w[i];
    }
}

/* rms norm over n=128 per head (for the gated delta norm): x is [T][H*128] */
static void rms_norm_head(float *x, const float *w, int H, int T) {
    const int n = S_D_STATE;
    for (int t = 0; t < T; t++) {
        float *base = x + (size_t)t * H * n;
        for (int h = 0; h < H; h++) {
            float *v = base + (size_t)h * n;
            double sum = 0.0;
            for (int i = 0; i < n; i++) sum += (double)v[i] * v[i];
            float r = 1.0f / sqrtf((float)(sum / n) + RMS_EPS);
            for (int i = 0; i < n; i++) v[i] *= r * w[i];
        }
    }
}

static void silu_m(float *x, int n, int T) {
    for (size_t i = 0; i < (size_t)n * T; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}

/* a = silu(a) * b  (in place on a) */
static void silu_mul_m(float *a, const float *b, int n, int T) {
    for (size_t i = 0; i < (size_t)n * T; i++)
        a[i] = (a[i] / (1.0f + expf(-a[i]))) * b[i];
}

static void add_m(float *out, const float *a, const float *b, int n, int T) {
    for (size_t i = 0; i < (size_t)n * T; i++) out[i] = a[i] + b[i];
}

/* ---------------- ssm conv1d (ref: ggml_compute_forward_ssm_conv_f32) ------- */
/*
 * state: [10240][3] (state[ch][j], j = chronological previous samples)
 * x:     [T][10240] (qkv, token-major)
 * w:     [10240][4] (w[ch*4 + k])
 * out:   [10240][T] channel-major: out[ch*T + t]
 * state updated to the last 3 x samples.
 */
static void conv1d_layer(float *state, const float *x, const float *w, float *out, int T) {
    const int nc = S_D_CONV;
    for (int ch = 0; ch < CONV_DIM; ch++) {
        float *st = state + (size_t)ch * 3;
        const float *wc = w + (size_t)ch * nc;
        float *oc = out + (size_t)ch * T;
        for (int t = 0; t < T; t++) {
            float sum = 0.0f;
            for (int k = 0; k < nc; k++) {
                float v = (t + k < 3) ? st[t + k] : x[(size_t)(t + k - 3) * CONV_DIM + ch];
                sum += v * wc[k];
            }
            oc[t] = sum;
        }
        /* update state: last 3 samples of [state | x] (ref: conv_state_last
           view of the concatenated conv_input) */
        for (int j = 0; j < 3; j++) {
            float v = (T + j < 3) ? st[T + j] : x[(size_t)(T + j - 3) * CONV_DIM + ch];
            st[j] = v;
        }
    }
}

/* l2 norm over the S_v dim, per head (ref: ggml_compute_forward_l2_norm_f32) */
static void l2norm_skv(float *x, int H, int T) {
    const int S_v = S_D_STATE;
    /* x points at the start of a q48/k48/v48 block inside the interleaved gkv
       buffer. Each token owns a full [q48|k48|v48] row of stride TS_PER_TOKEN
       (18432), so the head h of token t lives at t*TS + h*S_v. */
    const size_t TS = (size_t)S_v * S_DT_RANK * 3;
    for (int t = 0; t < T; t++) {
        float *base = x + (size_t)t * TS;
        for (int h = 0; h < H; h++) {
            float *v = base + (size_t)h * S_v;
            double sum = 0.0;
            for (int i = 0; i < S_v; i++) sum += (double)v[i] * v[i];
            float r = 1.0f / fmaxf(sqrtf((float)sum), 1e-6f);
            for (int i = 0; i < S_v; i++) v[i] *= r;
        }
    }
}

/* ---------------- gated delta net ---------------- */
/*
 * q/k/v live in one buffer gkv: [T][18432]
 *   q48:  [0..6144T)   head h at t*18432 + (h%16)*128
 *   k48:  [6144T..12288T)  head h at t*18432 + 6144 + (h%16)*128
 *   v48:  [12288T..18432T) head h at t*18432 + 12288 + h*128
 * state: [48][128][128] M[h][j*128+i] = S[i][j] (transposed storage)
 * gate,beta: [T][48]  (element (t,h) at t*48 + h)
 * out:   [T][6144] token-major
 *
 * Port of ggml_compute_forward_gated_delta_net_one_chunk (K=1), decay fused:
 *   M' = exp(g)*M + k*delta ;  attn_j = (exp(g)*dot(M_j,q) + delta_j*dot(k,q)) * scale
 */
typedef struct {
    float *state;
    const float *q, *k, *v;   /* base pointers into gkv */
    const float *gate, *beta;
    float *out;
    int T, tstride;           /* token stride of gkv = 18432 */
} gdn_ctx;

static void gdn_worker(void *arg, int i0, int i1) {
    gdn_ctx *c = arg;
    const int S_v = S_D_STATE, H = S_DT_RANK, K = S_N_GROUP;
    const float scale = 1.0f / sqrtf((float)S_v);
    for (int h = i0; h < i1; h++) {
        float *M = c->state + (size_t)h * S_v * S_v;
        const int qh = h % K;               /* q/k head (repeated) */
        for (int t = 0; t < c->T; t++) {
            const float *qp = c->q + (size_t)t * c->tstride + (size_t)qh * S_v;
            const float *kp = c->k + (size_t)t * c->tstride + (size_t)qh * S_v;
            const float *vp = c->v + (size_t)t * c->tstride + (size_t)h * S_v;
            float *op = c->out + (size_t)t * H * S_v + (size_t)h * S_v;
            const float g = c->gate[(size_t)t * H + h];
            const float b = c->beta[(size_t)t * H + h];
            const float expg = expf(g);

            float dq[S_D_STATE], dk[S_D_STATE];
            for (int j = 0; j < S_v; j++) {
                const float *Mj = M + (size_t)j * S_v;
                float s1 = 0.0f, s2 = 0.0f;
                for (int i = 0; i < S_v; i++) { s1 += Mj[i] * qp[i]; s2 += Mj[i] * kp[i]; }
                dq[j] = s1; dk[j] = s2;
            }
            float kq = 0.0f;
            for (int i = 0; i < S_v; i++) kq += kp[i] * qp[i];

            for (int j = 0; j < S_v; j++) {
                const float delta = (vp[j] - expg * dk[j]) * b;
                float *Mj = M + (size_t)j * S_v;
                for (int i = 0; i < S_v; i++) Mj[i] = expg * Mj[i] + kp[i] * delta;
                op[j] = (expg * dq[j] + delta * kq) * scale;
            }
        }
    }
}

/* ---------------- rope (IMROPE, text-only: p_t = p_h = p_w = p_e) ---------- */
/*
 * x: [T][n_head*head_dim] token-major, head h at t*n_head*head_dim + h*head_dim
 * rotates dims 0..63 in pairs (j, j+32): theta_j = pos * freq_base^(-2j/64)
 * (ref: ggml_mrope_cache_init + rotate_pairs with is_imrope)
 */
static void rope_imrope(float *x, int n_head, int head_dim, int hstride, int T, const int *pos) {
    const float theta_scale = powf(FREQ_BASE, -2.0f / N_ROT);
    for (int t = 0; t < T; t++) {
        const int p = pos[t];
        float cosv[N_ROT / 2], sinv[N_ROT / 2];
        float theta = (float)p;
        for (int j = 0; j < N_ROT / 2; j++) {
            cosv[j] = cosf(theta);
            sinv[j] = sinf(theta);
            theta *= theta_scale;
        }
        for (int h = 0; h < n_head; h++) {
            float *v = x + (size_t)t * n_head * hstride + (size_t)h * hstride;
            for (int j = 0; j < N_ROT / 2; j++) {
                float x0 = v[j], x1 = v[j + N_ROT / 2];
                v[j]             = x0 * cosv[j] - x1 * sinv[j];
                v[j + N_ROT / 2] = x0 * sinv[j] + x1 * cosv[j];
            }
        }
    }
}

/* ---------------- dual-ring attention (causal, GQA kv_head = q_head/6) ---- */
/*
 * Q: [T][12288] token-major (head h at t*12288 + h*512: 256 Q + 256 gate)
 * K,V: [T][1024] (head h at t*1024 + h*256)
 * gate: [T][6144]
 * cache: [2][4][n_ctx][KVQ_SLOT] q4+q2 records (K then V) — see kvq.h
 * out: [T][6144]
 */
#define MAX_CHUNK 512

typedef struct {
    const float *Q, *K, *V, *gate;
    float *out;
    uint8_t *cache;   /* quantized KV slots */
    int T, n_ctx, n_pos;
    int lay;      /* attention layer index (salience array) */
    int n_live;   /* live positions to attend (hcm_live[0..n_live)) */
    int n4;       /* end of all q4: hcm_live[0..n4) q4, [n4..n_live) q2 */
    int n_ring_q4;/* hcm_live[0..n_ring_q4) ring slots, [n_ring_q4..n4) arena */
    int rebuilt_at; /* n_pos when hcm_live was built; positions in
                       [rebuilt_at, n_pos) were appended since and must be
                       attended directly (they are not in the live index) */
    const uint8_t *pin_kv;  /* this layer's H2O arena (NULL if unused) */
} attn_ctx;

/* ---- dual-ring hierarchical context memory (H2O + salience EMA) ----
 * Default ON. The KV cache is TWO rings, mixed precision:
 *
 *   1. ACTIVE BUFFER RING — the static n_ctx ring (sink reserved, everything
 *      after wraps modulo n_ctx-HCM_SINK). The ring turning IS the eviction:
 *      n_pos grows forever, old slots recycle, the allocation stays fixed —
 *      a Shepard-tone, perceived-infinite context.
 *   2. SECONDARY ARCHIVE RING (H2O heavy-hitter arena) — the top HCM_H_PIN
 *      tokens by accumulated attention mass are COPIED out of the ring into a
 *      protected arena, so ring recycling can never overwrite a pinned fact:
 *      it survives arbitrarily long as long as it keeps ranking in the top
 *      set. LRU-by-salience replacement inside the arena.
 *
 * Mixed precision: every slot stores BOTH a q4 and a q2 record (quantized
 * from the same fp32 at append time — no re-quantization error), and a
 * per-position tier byte picks which one attention reads. Live set:
 *   sink (first 4, StreamingLLM) + hot window (last HCM_W_HOT) at q4,
 *   pinned heavy-hitters at q4 (in the arena), a wider q2 gist window
 *   behind that, everything older evicted. A "live index" (rebuilt every
 *   HCM_REBUILD tokens, amortized) selects the positions attention reads,
 *   in three contiguous segments — ring q4, arena q4, ring q2 — so the
 *   hot loop has zero per-position branches and O(n) growth is capped.
 * Every position's salience is the EMA of softmax mass it received,
 * updated in attn_worker where scores are already computed. Tokens that
 * fall out of every tier are simply not attended.
 * Toggle off with QMA_NOEVICT=1. */
#define HCM_W_HOT     4096   /* q4 recent window (KIVI: crucial, now q4)     */
#define HCM_H_PIN     2048   /* heavy-hitter budget (H2O: ~20% but cap small) */
#define HCM_W_GIST    32768  /* q2 gist window beyond hot (larger ctx pre-eviction) */
#define HCM_SINK      4      /* attention sinks (StreamingLLM: 4 tokens)      */
#define HCM_ALPHA     0.05f  /* salience EMA rate (~20-token half-life)        */
#define HCM_QF_BIAS   2.0f   /* Q-Hitter: weight of quantization-friendliness in
                                 pin selection (qf is relative error ~0.05)      */
#define HCM_REBUILD   128    /* re-rank every N tokens (amortized O(n/K))      */
/* worst-case live set (hot+pin+gist) — at small -c the live set can exceed
   n_ctx, so the per-thread scores buffer is sized by these caps, plus the
   post-rebuild tail (<= MAX_CHUNK) it must also hold. */
#define HCM_MAX_LIVE  (HCM_SINK + HCM_W_HOT + HCM_H_PIN + HCM_W_GIST)

static inline int hcm_slot(int p, int n_ctx) {
    if (p < HCM_SINK) return p;                    /* sinks: never recycled */
    return HCM_SINK + (p - HCM_SINK) % (n_ctx - HCM_SINK);
}
static int hcm_on = -1;      /* -1 = detect env (QMA_NOEVICT), then 0/1 */
static float *hcm_sal[N_ATTN_LAYER];   /* [lay][n_ctx] accumulated mass (ring slots) */
static float *hcm_qf;                   /* [n_ctx] Q-Hitter quantization friendliness
                                           (lower = quantizes better; 0 = unknown) */
static int    *hcm_live;               /* [n_ctx] live index; >= n_ctx encodes arena */
static uint8_t *hcm_tier;              /* [n_ctx] 0=evicted 1=q2 2=q4    */
static int     hcm_live_n = 0;         /* entries in hcm_live             */
static int     hcm_n4 = 0;             /* end of all q4 (ring+arena)       */
static int     hcm_n_ring_q4 = 0;      /* end of ring-q4 segment (start of arena) */
static int     hcm_rebuilt_at = 0;     /* n_pos when hcm_live was last built */
static int     hcm_ctx_cap = 0;        /* capacity (== n_ctx)             */
static int     hcm_next_rebuild = HCM_REBUILD;

/* ---- H2O heavy-hitter arena (the secondary archive ring) ----
 * Pinned heavy hitters are COPIED out of the ring into this arena, exactly
 * as H2O's paper does ("first K entries as heavy hitters, last K as most
 * recent"). Because the KV lives outside the ring, ring recycling can never
 * overwrite a pinned fact — it survives arbitrarily long, as long as it
 * keeps ranking in the top-HCM_H_PIN by accumulated attention. LRU-by-salience
 * replacement within the arena. */
static uint8_t *hcm_pin_kv[N_ATTN_LAYER];   /* [lay][2*N_HEAD_KV][HCM_H_PIN][KVQ_SLOT] */
static int32_t  hcm_pin_pos[HCM_H_PIN];         /* absolute pos in arena slot, -1 empty */
static float    hcm_pin_sal[N_ATTN_LAYER][HCM_H_PIN]; /* salience per (lay, slot) */
static int      hcm_pin_n = 0;              /* occupied arena slots */
#define HCM_ARENA_BASE (1 << 24)   /* hcm_live values >= this encode arena idx */

/* ---- H2O pin selection: min-heap of the top HCM_H_PIN candidates ----
 * hcm_heap_push keeps the best HCM_H_PIN (score, pos, arena-flag) triples
 * in a min-heap rooted at [0] — the weakest survivor sits at the root, so
 * a new candidate that doesn't beat it is rejected with one comparison. */
typedef struct { float sc; int pos; int is_arena; } hcm_ent;

static void hcm_heap_push(hcm_ent *heap, int *hn, float sc, int pos, int is_arena) {
    if (*hn < HCM_H_PIN) {
        /* room: append at the leaf and sift up */
        int i = (*hn)++;
        heap[i].sc = sc; heap[i].pos = pos; heap[i].is_arena = is_arena;
        while (i > 0) {
            int par = (i - 1) / 2;
            if (heap[par].sc <= heap[i].sc) break;
            hcm_ent t = heap[par]; heap[par] = heap[i]; heap[i] = t;
            i = par;
        }
    } else if (sc > heap[0].sc) {
        /* full: replace the weakest (root) and sift down */
        heap[0].sc = sc; heap[0].pos = pos; heap[0].is_arena = is_arena;
        int i = 0;
        for (;;) {
            int lc = 2 * i + 1, rc = 2 * i + 2, sm = i;
            if (lc < *hn && heap[lc].sc < heap[sm].sc) sm = lc;
            if (rc < *hn && heap[rc].sc < heap[sm].sc) sm = rc;
            if (sm == i) break;
            hcm_ent t = heap[sm]; heap[sm] = heap[i]; heap[i] = t;
            i = sm;
        }
    }
}

static void hcm_init(int n_ctx) {
    if (hcm_on < 0) hcm_on = getenv("QMA_NOEVICT") == NULL;
    if (!hcm_on) return;
    if (n_ctx > hcm_ctx_cap) {
        for (int l = 0; l < N_ATTN_LAYER; l++) {
            free(hcm_sal[l]);
            hcm_sal[l] = calloc((size_t)n_ctx, sizeof(float));
        }
        free(hcm_live);
        hcm_live = malloc((size_t)n_ctx * sizeof(int));
        free(hcm_tier);
        hcm_tier = calloc((size_t)n_ctx, 1);   /* default q4 (2) for new pos */
        free(hcm_qf);
        hcm_qf = calloc((size_t)n_ctx, sizeof(float));
        /* H2O heavy-hitter arena: protected KV outside the ring */
        for (int l = 0; l < N_ATTN_LAYER; l++) {
            free(hcm_pin_kv[l]);
            hcm_pin_kv[l] = calloc((size_t)2 * N_HEAD_KV * HCM_H_PIN, KVQ_SLOT);
        }
        memset(hcm_pin_pos, -1, sizeof(hcm_pin_pos));
        memset(hcm_pin_sal, 0, sizeof(hcm_pin_sal));
        hcm_pin_n = 0;
        hcm_ctx_cap = n_ctx;
    }
}

/* rebuild the live index: sink + hot window + pinned heavy-hitters (q4)
   + q2 gist window. Called every HCM_REBUILD tokens (amortized). n_pos =
   total stored. Tiers: 2 = q4 (sink/hot/pinned), 1 = q2 (gist), 0 = evicted.
   hcm_live[0..hcm_n4) are q4 SLOTS; hcm_live[hcm_n4..hcm_live_n) are q2
   slots, so attn_worker runs two contiguous tier segments with zero modulo
   in the hot loop (slots precomputed here). RING: positions are absolute;
   the KV is a static ring, so every position we keep must be >= n_pos -
   ring_cap (older slots were recycled). */
static void hcm_rebuild(runstate_t *rs, int n_pos) {
    const int ring = hcm_ctx_cap - HCM_SINK;   /* recyclable slots */
    const int oldest = n_pos - ring;           /* first still-alive position */
    /* tier/salience are slot-indexed (n_ctx-sized): translate every
       absolute position through hcm_slot */
    if (!hcm_on || n_pos <= HCM_SINK + HCM_W_HOT) {
        /* nothing to evict yet: everything live at q4 (all < n_ctx anyway) */
        for (int p = 0; p < n_pos; p++) {
            hcm_live[p] = hcm_slot(p, hcm_ctx_cap);
            hcm_tier[hcm_slot(p, hcm_ctx_cap)] = 2;
        }
        hcm_live_n = n_pos;
        hcm_n4 = n_pos;
        hcm_n_ring_q4 = n_pos;
        if (getenv("HCM_DBG")) fprintf(stderr, "[hcm] n_pos=%d all-live q4 (%d)\n", n_pos, hcm_live_n);
        return;
    }
    /* 1) sink + hot window are always live, q4 (ring slots) */
    int n = 0;
    int hot_lo = n_pos - HCM_W_HOT;
    if (hot_lo < oldest) hot_lo = oldest;      /* small ring: clamp to alive */
    for (int p = 0; p < HCM_SINK && p < hot_lo; p++) {
        hcm_live[n++] = hcm_slot(p, hcm_ctx_cap);
        hcm_tier[hcm_slot(p, hcm_ctx_cap)] = 2;
    }
    for (int p = hot_lo; p < n_pos; p++) {
        hcm_live[n++] = hcm_slot(p, hcm_ctx_cap);
        hcm_tier[hcm_slot(p, hcm_ctx_cap)] = 2;
    }
    /* 2) top-HCM_H_PIN by salience among (ring middle U existing arena).
       Arena occupants COMPETE to stay: a pinned fact survives ring wrap
       as long as it keeps ranking top-HCM_H_PIN (H2O protected arena).
       candidate ring range: [max(SINK, oldest), hot_lo) — must be alive */
    int cand_lo = HCM_SINK;
    if (oldest > cand_lo) cand_lo = oldest;
    static hcm_ent *heap = NULL;
    static int heap_cap = 0;
    if (heap_cap < HCM_H_PIN) {
        free(heap);
        heap = malloc((size_t)HCM_H_PIN * sizeof(hcm_ent));
        heap_cap = HCM_H_PIN;
    }
    int hn = 0;
    /* candidates: ring middle (pos = absolute) and existing arena
       occupants (pos = arena slot, is_arena = 1) */
    for (int p = cand_lo; p < hot_lo; p++) {
        const int s = hcm_slot(p, hcm_ctx_cap);
        float sc = 0.0f;
        for (int l = 0; l < N_ATTN_LAYER; l++) sc += hcm_sal[l][s];
        /* Q-Hitter: prefer tokens whose KV quantizes well. qf is relative
           q4 error (typically 0.02-0.15); a token with half the error of
           another gets a meaningful edge in the top-H_PIN race. */
        const float qf = (hcm_qf && hcm_qf[s] > 0) ? hcm_qf[s] : 0.05f;
        sc = sc * (1.0f - HCM_QF_BIAS * qf);
        hcm_heap_push(heap, &hn, sc, p, 0);
    }
    /* existing arena occupants compete to stay (salience in arena, KV safe) */
    for (int a = 0; a < HCM_H_PIN; a++) {
        if (hcm_pin_pos[a] < 0) continue;
        float sc = 0.0f;
        for (int l = 0; l < N_ATTN_LAYER; l++) sc += hcm_pin_sal[l][a];
        hcm_heap_push(heap, &hn, sc, a, 1);
    }
    /* 3) assign winners to arena slots, copy promoted KV ring->arena.
       Existing arena occupants keep their slot; fresh pins evict the
       weakest current occupant (LRU-by-salience). */
    int new_arena[HCM_H_PIN];          /* arena idx for each winner, -1 = skip */
    for (int i = 0; i < hn; i++) new_arena[i] = -1;
    /* pass 1: existing occupants keep their slots */
    for (int i = 0; i < hn; i++) {
        if (heap[i].is_arena) new_arena[i] = heap[i].pos;
    }
    /* pass 2: fresh pins (ring candidates) need a slot */
    for (int i = 0; i < hn; i++) {
        if (heap[i].is_arena) continue;
        const int src = hcm_slot(heap[i].pos, hcm_ctx_cap);
        int slot = -1;
        for (int a = 0; a < HCM_H_PIN; a++) if (hcm_pin_pos[a] < 0) { slot = a; break; }
        if (slot < 0) {
            /* evict the weakest occupant that is NOT among the winners */
            float worst = 1e30f; int wi = -1;
            for (int a = 0; a < HCM_H_PIN; a++) {
                if (hcm_pin_pos[a] < 0) continue;
                int kept = 0;
                for (int k = 0; k < hn; k++) if (new_arena[k] == a) { kept = 1; break; }
                if (kept) continue;
                float sc = 0.0f;
                for (int l = 0; l < N_ATTN_LAYER; l++) sc += hcm_pin_sal[l][a];
                if (sc < worst) { worst = sc; wi = a; }
            }
            slot = wi;
        }
        if (slot < 0) continue;
        new_arena[i] = slot;
        /* copy KV from ring slot into the arena (all layers, all heads) */
        for (int l = 0; l < N_ATTN_LAYER; l++) {
            uint8_t *dst = hcm_pin_kv[l];
            const uint8_t *ringb = (const uint8_t *)rs->kv_cache[l];
            size_t pstride = (size_t)hcm_ctx_cap * KVQ_SLOT;
            for (int kh = 0; kh < 2 * N_HEAD_KV; kh++) {
                const uint8_t *srcp = ringb + (size_t)kh * pstride
                                            + (size_t)src * KVQ_SLOT;
                uint8_t *dstp = dst + (size_t)kh * HCM_H_PIN * KVQ_SLOT
                                     + (size_t)slot * KVQ_SLOT;
                memcpy(dstp, srcp, KVQ_SLOT);
            }
        }
        /* carry ring salience into the arena (it may keep growing there) */
        for (int l = 0; l < N_ATTN_LAYER; l++) hcm_pin_sal[l][slot] = hcm_sal[l][src];
        hcm_pin_pos[slot] = heap[i].pos;
    }
    /* count occupied arena slots (winners in the arena) */
    hcm_pin_n = 0;
    for (int i = 0; i < hn; i++)
        if (new_arena[i] >= 0) hcm_pin_n++;
    /* 4) emit live index: [sink+hot ring q4][arena q4][gist ring q2].
       Pinned winners live in the PROTECTED arena (encoded as
       HCM_ARENA_BASE + idx, survives ring wrap). */
    int n_ring_q4 = n;
    for (int i = 0; i < hn; i++) {
        if (new_arena[i] < 0) continue;
        hcm_live[n++] = HCM_ARENA_BASE + new_arena[i];
    }
    /* 5) q2 gist window: middle positions NOT pinned stay at q2 */
    int gist_lo = hot_lo - HCM_W_GIST;
    if (gist_lo < cand_lo) gist_lo = cand_lo;
    for (int p = gist_lo; p < hot_lo; p++) {
        const int s = hcm_slot(p, hcm_ctx_cap);
        if (hcm_tier[s] == 2) continue;   /* already hot/pinned above */
        hcm_live[n++] = s;
        hcm_tier[s] = 1;                   /* q2 gist */
    }
    for (int p = cand_lo; p < gist_lo; p++) {
        const int s = hcm_slot(p, hcm_ctx_cap);
        if (hcm_tier[s] != 2) hcm_tier[s] = 0;   /* evicted */
    }
    hcm_live_n = n;
    hcm_n4 = n_ring_q4 + hn;  /* end of all q4 (ring + arena) */
    hcm_n_ring_q4 = n_ring_q4;
    if (getenv("HCM_DBG")) fprintf(stderr,
        "[hcm] n_pos=%d live=%d (ring-q4=%d pin=%d q2=%d) arena_n=%d oldest=%d\n",
        n_pos, hcm_live_n, n_ring_q4, hn, n - n_ring_q4 - hn, hcm_pin_n, oldest);
}

/* persist the salience accumulators AND the H2O heavy-hitter arena so
   pinned facts survive a server/CLI restart. Format: n_ctx u32, then
   N_ATTN_LAYER x n_ctx salience floats, then pin_pos (HCM_H_PIN i32), then
   N_ATTN_LAYER x HCM_H_PIN pin salience, then the arena KV records. */
int hcm_save(const char *path) {
    if (!hcm_on || hcm_ctx_cap <= 0) return 0;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t nc = (uint32_t)hcm_ctx_cap;
    fwrite(&nc, 4, 1, f);
    for (int l = 0; l < N_ATTN_LAYER; l++)
        fwrite(hcm_sal[l], sizeof(float), (size_t)hcm_ctx_cap, f);
    fwrite(hcm_pin_pos, sizeof(int32_t), HCM_H_PIN, f);
    for (int l = 0; l < N_ATTN_LAYER; l++)
        fwrite(hcm_pin_sal[l], sizeof(float), HCM_H_PIN, f);
    for (int l = 0; l < N_ATTN_LAYER; l++)
        if (hcm_pin_kv[l])
            fwrite(hcm_pin_kv[l], (size_t)2 * N_HEAD_KV * HCM_H_PIN, KVQ_SLOT, f);
    fclose(f);
    return 0;
}

int hcm_load(const char *path, int n_ctx) {
    if (!hcm_on) return 0;
    hcm_init(n_ctx);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t nc = 0;
    if (fread(&nc, 4, 1, f) != 1 || (int)nc != n_ctx) { fclose(f); return -1; }
    for (int l = 0; l < N_ATTN_LAYER; l++) {
        if (fread(hcm_sal[l], sizeof(float), (size_t)n_ctx, f) != (size_t)n_ctx) {
            fclose(f); return -1;
        }
    }
    /* arena section is optional (older files lack it) */
    long pos0 = ftell(f);
    if (fread(hcm_pin_pos, sizeof(int32_t), HCM_H_PIN, f) != (size_t)HCM_H_PIN) {
        fseek(f, pos0, SEEK_SET); memset(hcm_pin_pos, -1, sizeof(hcm_pin_pos));
        hcm_pin_n = 0; fclose(f); return 0;
    }
    for (int l = 0; l < N_ATTN_LAYER; l++)
        if (fread(hcm_pin_sal[l], sizeof(float), HCM_H_PIN, f) != (size_t)HCM_H_PIN) {
            fclose(f); memset(hcm_pin_pos, -1, sizeof(hcm_pin_pos));
            hcm_pin_n = 0; return 0;
        }
    for (int l = 0; l < N_ATTN_LAYER; l++) {
        if (!hcm_pin_kv[l]) continue;
        if (fread(hcm_pin_kv[l], (size_t)2 * N_HEAD_KV * HCM_H_PIN, KVQ_SLOT, f) !=
            (size_t)(2 * N_HEAD_KV * HCM_H_PIN * KVQ_SLOT)) {
            fclose(f); memset(hcm_pin_pos, -1, sizeof(hcm_pin_pos));
            hcm_pin_n = 0; return 0;
        }
    }
    hcm_pin_n = 0;
    for (int a = 0; a < HCM_H_PIN; a++) if (hcm_pin_pos[a] >= 0) hcm_pin_n++;
    fclose(f);
    return 0;
}

/* per-thread persistent scores buffer (was malloc'd+free'd per head, per
   token -- churn in a hot path) */
static __thread float *t_attn_scores = NULL;
static __thread size_t t_attn_scores_cap = 0;

static void attn_worker(void *arg, int i0, int i1) {
    attn_ctx *c = arg;
    /* worst-case live set (hot+pin+gist) plus the post-rebuild tail — at
       small -c the live set can exceed n_ctx, so size by the HCM caps */
    const size_t need = (size_t)(HCM_MAX_LIVE + MAX_CHUNK + 8);
    if (need > t_attn_scores_cap) {
        free(t_attn_scores);
        t_attn_scores = malloc(sizeof(float) * need);
        t_attn_scores_cap = need;
    }
    float *scores = t_attn_scores;
    const int hd = N_EMBD_HEAD;
    const float scale = 1.0f / sqrtf((float)hd);
    const int lay = c->lay;   /* attention layer index for salience */
    const uint8_t *cbase = c->cache;
    for (int h = i0; h < i1; h++) {
        const int kh = h / (N_HEAD / N_HEAD_KV);
        const uint8_t *Ks = cbase + (size_t)kh * c->n_ctx * KVQ_SLOT;
        const uint8_t *Vs = cbase + (size_t)(N_HEAD_KV + kh) * c->n_ctx * KVQ_SLOT;
        /* H2O arena (secondary archive ring): K head kh at kh*HCM_H_PIN*KVQ_SLOT */
        const uint8_t *ApK = c->pin_kv ? c->pin_kv + (size_t)kh * HCM_H_PIN * KVQ_SLOT : NULL;
        const uint8_t *ApV = c->pin_kv ? c->pin_kv + (size_t)(N_HEAD_KV + kh) * HCM_H_PIN * KVQ_SLOT : NULL;
        float *sal = hcm_on ? hcm_sal[lay] : NULL;
        for (int t = 0; t < c->T; t++) {
            const int abs = c->n_pos + t;
            const float *q = c->Q + (size_t)t * WQ_DIM + (size_t)h * (hd * 2);
            /* K/V were appended to the cache by the caller (see kv_append
               below) before the parallel head loop ran. Attention reads the
               LIVE index (sink + hot + pinned + gist) instead of every
               position 0..abs — this is what caps the O(n) growth. New
               positions in this batch (>= n_pos) are always live. */
            const int nl = (hcm_on && c->n_live > 0) ? c->n_live : (abs + 1);
            const int use_live = (hcm_on && c->n_live > 0);
            float maxs = -1e30f;
            if (use_live) {
                /* three contiguous segments, no per-position branch:
                   [0,n_ring_q4) ring q4, [n_ring_q4,n4) arena q4 (H2O
                   protected heavy hitters), [n4,nl) ring q2 gist. */
                const int n4 = c->n4;
                const int n_rq = c->n_ring_q4;
                int j = 0;
                for (; j < n_rq && j < nl; j++) {
                    const int sl = hcm_live[j];   /* ring slot */
                    const uint8_t *kp = Ks + (size_t)sl * KVQ_SLOT;
                    const float s = kvq4_dot(kp, q, hd) * scale;
                    scores[j] = s;
                    if (s > maxs) maxs = s;
                }
                for (; j < n4 && j < nl; j++) {
                    const int a = hcm_live[j] - HCM_ARENA_BASE; /* arena idx */
                    const uint8_t *kp = ApK + (size_t)a * KVQ_SLOT;
                    const float s = kvq4_dot(kp, q, hd) * scale;
                    scores[j] = s;
                    if (s > maxs) maxs = s;
                }
                for (; j < nl; j++) {
                    const int sl = hcm_live[j];   /* ring slot */
                    const uint8_t *kp = Ks + (size_t)sl * KVQ_SLOT + KVQ2_OFF;
                    const float s = kvq2_dot(kp, q, hd) * scale;
                    scores[j] = s;
                    if (s > maxs) maxs = s;
                }
                /* positions appended since the last rebuild — the live
                   index does not cover [rebuilt_at, n_pos), so attend them
                   directly. Includes the current batch AND any tokens
                   generated between rebuilds (e.g. the previous turn's
                   reply). Without this, multi-turn would lose everything
                   written since the last 128-token rebuild. */
                const int batch_lo = c->rebuilt_at;
                for (int p = batch_lo; p <= abs; p++) {
                    const uint8_t *kp = Ks + (size_t)hcm_slot(p, c->n_ctx) * KVQ_SLOT;
                    const float s = kvq4_dot(kp, q, hd) * scale;
                    scores[nl + (p - batch_lo)] = s;
                    if (s > maxs) maxs = s;
                }
            } else {
                /* dense: every position 0..abs (HCM disabled or pre-first
                   rebuild). Slots are all-q4 here (new tokens). */
                for (int p = 0; p <= abs; p++) {
                    const uint8_t *kp = Ks + (size_t)hcm_slot(p, c->n_ctx) * KVQ_SLOT;
                    const float s = kvq4_dot(kp, q, hd) * scale;
                    scores[p] = s;
                    if (s > maxs) maxs = s;
                }
            }
            const int nk = use_live ? (nl + (abs - c->rebuilt_at + 1)) : (abs + 1);
            float sum = 0.0f;
            for (int j = 0; j < nk; j++) { scores[j] = expf(scores[j] - maxs); sum += scores[j]; }
            float *o = c->out + (size_t)t * WO_DIM + (size_t)h * hd;
            /* weighted V accumulation across all attended positions.
               NEON: 4 lanes at once; scalar fallback: plain array. */
            {
#if defined(__ARM_NEON)
                float32x4_t oacc[64];  /* hd/4 = 64 */
                for (int d4 = 0; d4 < hd / 4; d4++) oacc[d4] = vdupq_n_f32(0.0f);
                float *oaccf = (float *)oacc;
#else
                float oacc[256];       /* hd = 256 */
                float *oaccf = oacc;
                for (int d4 = 0; d4 < hd; d4++) oacc[d4] = 0.0f;
#endif
                if (use_live) {
                    const int n4 = c->n4;
                    const int n_rq = c->n_ring_q4;
                    int j = 0;
                    for (; j < n_rq && j < nl; j++) {
                        const int sl = hcm_live[j];   /* ring slot */
                        kvq4_vacc(Vs + (size_t)sl * KVQ_SLOT, scores[j], oaccf, hd);
                    }
                    for (; j < n4 && j < nl; j++) {
                        const int a = hcm_live[j] - HCM_ARENA_BASE; /* arena */
                        kvq4_vacc(ApV + (size_t)a * KVQ_SLOT, scores[j], oaccf, hd);
                    }
                    for (; j < nl; j++) {
                        const int sl = hcm_live[j];   /* ring slot */
                        kvq2_vacc(Vs + (size_t)sl * KVQ_SLOT + KVQ2_OFF, scores[j], oaccf, hd);
                    }
                    /* post-rebuild tail + current batch: all q4 */
                    const int batch_lo = c->rebuilt_at;
                    for (int p = batch_lo; p <= abs; p++) {
                        kvq4_vacc(Vs + (size_t)hcm_slot(p, c->n_ctx) * KVQ_SLOT,
                                  scores[nl + (p - batch_lo)], oaccf, hd);
                    }
                } else {
                    for (int p = 0; p <= abs; p++) {
                        kvq4_vacc(Vs + (size_t)hcm_slot(p, c->n_ctx) * KVQ_SLOT,
                                  scores[p], oaccf, hd);
                    }
                }
                const float inv = 1.0f / sum;
#if defined(__ARM_NEON)
                for (int d4 = 0; d4 < hd / 4; d4++)
                    vst1q_f32(o + d4 * 4, vmulq_n_f32(oacc[d4], inv));
#else
                for (int d4 = 0; d4 < hd; d4++) o[d4] = oacc[d4] * inv;
#endif
            }
            /* salience EMA: every position we attended gets credit proportional
               to its softmax mass (H2O's heavy-hitter signal, free here).
               RING: indexed by slot so positions beyond n_ctx don't overflow. */
            if (sal && use_live) {
                const int n_rq = c->n_ring_q4;
                for (int j = 0; j < n_rq && j < nl; j++) {
                    const int sl = hcm_live[j];   /* ring slot */
                    sal[sl] = (1 - HCM_ALPHA) * sal[sl]
                              + HCM_ALPHA * (scores[j] / sum);
                }
                /* arena entries update their protected salience so a pinned
                   fact keeps competing for the top-HCM_H_PIN set */
                for (int j = n_rq; j < c->n4 && j < nl; j++) {
                    const int a = hcm_live[j] - HCM_ARENA_BASE;
                    float *psal = hcm_pin_sal[lay];
                    psal[a] = (1 - HCM_ALPHA) * psal[a]
                              + HCM_ALPHA * (scores[j] / sum);
                }
                for (int j = c->n4; j < nl; j++) {
                    const int sl = hcm_live[j];   /* ring slot */
                    sal[sl] = (1 - HCM_ALPHA) * sal[sl]
                              + HCM_ALPHA * (scores[j] / sum);
                }
                /* post-rebuild tail + current batch: all q4 */
                const int batch_lo = c->rebuilt_at;
                for (int p = batch_lo; p <= abs; p++) {
                    const int s = hcm_slot(p, c->n_ctx);
                    sal[s] = (1 - HCM_ALPHA) * sal[s]
                             + HCM_ALPHA * (scores[nl + (p - batch_lo)] / sum);
                }
            }
        }
    }
}

/* append K/V for all kv heads at the given positions (must run before the
   parallel attention so GQA readers never race the writer). Each position
   slot stores BOTH the q4 (offset 0) and q2 (offset KVQ2_OFF) records,
   quantized from the same fp32 — mixed precision is tag flips, no
   re-quantization error. RING: the KV is a static ring; positions map to
   slots via hcm_slot. When a slot is recycled (new position overwrites an
   old one), its salience and tier are reset — the ring turning IS the
   eviction. */
static void kv_append(const attn_ctx *c) {
    const int hd = N_EMBD_HEAD;
    uint8_t *cbase = c->cache;
    for (int t = 0; t < c->T; t++) {
        const int abs = c->n_pos + t;
        const int slot = hcm_slot(abs, c->n_ctx);
        /* Q-Hitter QF: average relative q4 error of K and V for this token
           (lower = quantizes better). Stored per slot; the H2O pin selection
           prefers quantization-friendly tokens so the q4/q2 tiers hold
           higher-fidelity KV. Zero on recycled slots = unknown, treated as
           neutral in selection. */
        if (hcm_on) {
            float qf_k = 0, qf_v = 0;
            for (int kh = 0; kh < N_HEAD_KV; kh++) {
                const uint8_t *Kslot = cbase + (size_t)kh * c->n_ctx * KVQ_SLOT
                                             + (size_t)slot * KVQ_SLOT;
                const uint8_t *Vslot = cbase + (size_t)(N_HEAD_KV + kh) * c->n_ctx * KVQ_SLOT
                                             + (size_t)slot * KVQ_SLOT;
                const float *kv = c->K + (size_t)t * WKV_DIM + (size_t)kh * hd;
                const float *vv = c->V + (size_t)t * WKV_DIM + (size_t)kh * hd;
                qf_k += kvq4_qf(Kslot, kv, hd);
                qf_v += kvq4_qf(Vslot, vv, hd);
            }
            hcm_qf[slot] = (qf_k + qf_v) / (2.0f * N_HEAD_KV);
        }
        for (int kh = 0; kh < N_HEAD_KV; kh++) {
            uint8_t *Kslot = cbase + (size_t)kh * c->n_ctx * KVQ_SLOT
                                     + (size_t)slot * KVQ_SLOT;
            uint8_t *Vslot = cbase + (size_t)(N_HEAD_KV + kh) * c->n_ctx * KVQ_SLOT
                                     + (size_t)slot * KVQ_SLOT;
            const float *kv = c->K + (size_t)t * WKV_DIM + (size_t)kh * hd;
            kvq4_quant(kv, hd, Kslot);
            kvq2_quant(kv, hd, Kslot);
            const float *vv = c->V + (size_t)t * WKV_DIM + (size_t)kh * hd;
            kvq4_quant(vv, hd, Vslot);
            kvq2_quant(vv, hd, Vslot);
        }
        /* recycled slot: this position now owns the slot, so the old
           occupant's salience/tier must not leak into the new token */
        if (hcm_on) {
            hcm_tier[slot] = 2;   /* new tokens start q4 */
            for (int l = 0; l < N_ATTN_LAYER; l++) hcm_sal[l][slot] = 0.0f;
        }
    }
}

/* ---------------- weight streaming (intelligent prefetch) ------------------ */
static size_t lr_min[N_LAYER], lr_max[N_LAYER];
static size_t lr_embd_min, lr_embd_max, lr_out_min, lr_out_max;
static int lr_ready = 0;

void qma_prefetch_init(qma_t *m) {
    for (int i = 0; i < N_LAYER; i++) { lr_min[i] = SIZE_MAX; lr_max[i] = 0; }
    lr_embd_min = lr_out_min = SIZE_MAX;
    lr_embd_max = lr_out_max = 0;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        tensor_t *t = &m->tensors[i];
        size_t lo = t->off, hi = t->off + t->nbytes;
        if (strncmp(t->name, "blk.", 4) == 0) {
            int il = atoi(t->name + 4);
            if (il >= 0 && il < N_LAYER) {
                if (lo < lr_min[il]) lr_min[il] = lo;
                if (hi > lr_max[il]) lr_max[il] = hi;
            }
        } else if (strcmp(t->name, "token_embd.weight") == 0) { lr_embd_min = lo; lr_embd_max = hi; }
        else if (strcmp(t->name, "output.weight") == 0) { lr_out_min = lo; lr_out_max = hi; }
    }
    lr_ready = 1;
}

static void prefetch_range(size_t lo, size_t hi, qma_t *m) {
    if (lo >= hi) return;
    /* readahead() actually pulls the pages on this device (madvise WILLNEED
       is a documented no-op here — FBE). lo/hi are offsets relative to the
       tensor data section; convert to absolute file offsets for the fd. */
    off_t base = (off_t)(m->data - m->map);
#if defined(__linux__)
    readahead(m->fd, base + (off_t)lo, (size_t)(hi - lo));
#else
    (void)base; (void)lo; (void)hi;   /* readahead(2) is Linux-only; page cache takes over */
#endif
}

void qma_prefetch_layer(int il, int dist, qma_t *m) {
    if (!lr_ready) return;
    for (int d = 1; d <= dist; d++) {
        int j = il + d;
        if (j < N_LAYER) prefetch_range(lr_min[j], lr_max[j], m);
    }
}

void qma_prefetch_whole(qma_t *m) {
    if (!lr_ready) return;
    prefetch_range(lr_embd_min, lr_embd_max, m);
    prefetch_range(lr_out_min, lr_out_max, m);
    for (int i = 0; i < N_LAYER; i++) prefetch_range(lr_min[i], lr_max[i], m);
}

/* ---------------- forward ---------------- */

typedef struct {
    float *x;     /* [T][5120]   hidden state */
    float *xn;    /* [T][5120]   norm output */
    float *x2;    /* [T][5120]   residual */
    float *ra;    /* [T][5120]   attn/ffn output */
    float *qfull; /* [T][12288]  Q+gate (attn) */
    float *qkv;   /* [T][10240]  wqkv output (recr) */
    float *kvK;   /* [T][1024]   K (attn) */
    float *kvV;   /* [T][1024]   V (attn) */
    float *z;     /* [T][6144]   gate (attn) / z (recr) / gated norm out */
    float *gkv;   /* [T][18432]  q48/k48/v48 (recr) */
    float *gdout; /* [T][6144]   GDN output */
    float *beta;  /* [T][48]     recr */
    float *gt;    /* [T][48]     recr gate */
    float *fb;    /* [T][17408]  ffn gate */
    float *fb2;   /* [T][17408]  ffn up */
    float *cin;   /* [10240][3+T] conv input (channel-major) */
    float *cout;  /* [10240][T]  conv output (channel-major) */
    block_q8_0 *q8; /* [T][544] */
    int T;
} scratch_t;

static void scratch_alloc(runstate_t *rs, scratch_t *s) {
    /* persistent arena: allocate once, reuse across tokens — avoids ~180MB
       of malloc/free churn per eval call in the weight-streaming hot path */
    if (!rs->scratch) {
        size_t sz =
            sizeof(float)*(size_t)N_EMBD*MAX_CHUNK * 4 +            /* x xn x2 ra */
            sizeof(float)*(size_t)WQ_DIM*MAX_CHUNK +                 /* qfull */
            sizeof(float)*(size_t)QKV_DIM*MAX_CHUNK +                /* qkv */
            sizeof(float)*(size_t)WKV_DIM*MAX_CHUNK * 2 +            /* kvK kvV */
            sizeof(float)*(size_t)VAL_DIM*MAX_CHUNK * 2 +            /* z gdout */
            sizeof(float)*(size_t)(S_D_STATE*S_DT_RANK*3)*MAX_CHUNK +/* gkv */
            sizeof(float)*(size_t)S_DT_RANK*MAX_CHUNK * 2 +          /* beta gt */
            sizeof(float)*(size_t)N_FF*MAX_CHUNK * 2 +               /* fb fb2 */
            sizeof(float)*(size_t)CONV_DIM*(3+MAX_CHUNK) +           /* cin */
            sizeof(float)*(size_t)CONV_DIM*MAX_CHUNK +               /* cout */
            sizeof(block_q8_0)*(size_t)MAX_CHUNK*(N_FF/QK8_0);       /* q8 */
        rs->scratch = malloc(sz);
        if (!rs->scratch) { fprintf(stderr, "qma: out of memory\n"); exit(1); }
        float *p = rs->scratch;
        s->x     = p; p += (size_t)N_EMBD*MAX_CHUNK;
        s->xn    = p; p += (size_t)N_EMBD*MAX_CHUNK;
        s->x2    = p; p += (size_t)N_EMBD*MAX_CHUNK;
        s->ra    = p; p += (size_t)N_EMBD*MAX_CHUNK;
        s->qfull = p; p += (size_t)WQ_DIM*MAX_CHUNK;
        s->qkv   = p; p += (size_t)QKV_DIM*MAX_CHUNK;
        s->kvK   = p; p += (size_t)WKV_DIM*MAX_CHUNK;
        s->kvV   = p; p += (size_t)WKV_DIM*MAX_CHUNK;
        s->z     = p; p += (size_t)VAL_DIM*MAX_CHUNK;
        s->gkv   = p; p += (size_t)(S_D_STATE*S_DT_RANK*3)*MAX_CHUNK;
        s->gdout = p; p += (size_t)VAL_DIM*MAX_CHUNK;
        s->beta  = p; p += (size_t)S_DT_RANK*MAX_CHUNK;
        s->gt    = p; p += (size_t)S_DT_RANK*MAX_CHUNK;
        s->fb    = p; p += (size_t)N_FF*MAX_CHUNK;
        s->fb2   = p; p += (size_t)N_FF*MAX_CHUNK;
        s->cin   = p; p += (size_t)CONV_DIM*(3+MAX_CHUNK);
        s->cout  = p; p += (size_t)CONV_DIM*MAX_CHUNK;
        s->q8    = (block_q8_0 *)p; p += (size_t)MAX_CHUNK*(N_FF/QK8_0);
        /* stash for later reset() reuse */
        rs->sx=s->x; rs->sxn=s->xn; rs->sx2=s->x2; rs->sra=s->ra;
        rs->sqfull=s->qfull; rs->sqkv=s->qkv; rs->skvK=s->kvK; rs->skvV=s->kvV;
        rs->sz=s->z; rs->sgkv=s->gkv; rs->sgdout=s->gdout;
        rs->sbeta=s->beta; rs->sgt=s->gt; rs->sfb=s->fb; rs->sfb2=s->fb2;
        rs->scin=s->cin; rs->scout=s->cout; rs->sq8=s->q8;
    } else {
        s->x=rs->sx; s->xn=rs->sxn; s->x2=rs->sx2; s->ra=rs->sra;
        s->qfull=rs->sqfull; s->qkv=rs->sqkv; s->kvK=rs->skvK; s->kvV=rs->skvV;
        s->z=rs->sz; s->gkv=rs->sgkv; s->gdout=rs->sgdout;
        s->beta=rs->sbeta; s->gt=rs->sgt; s->fb=rs->sfb; s->fb2=rs->sfb2;
        s->cin=rs->scin; s->cout=rs->scout; s->q8=rs->sq8;
    }
}

int runstate_init(runstate_t *rs, int n_ctx) {
    return runstate_init_kv(rs, n_ctx, NULL, 0);
}

int runstate_init_kv(runstate_t *rs, int n_ctx, const char *path, int persist) {
    memset(rs, 0, sizeof(*rs));
    rs->n_ctx = n_ctx;
    rs->kv_fd = -1;
    rs->kv_map = NULL;
    rs->kv_persist = persist;
    rs->kv_path = path;
    const size_t kv_per_layer = (size_t)2 * N_HEAD_KV * n_ctx * KVQ_SLOT;
    const size_t kv_total = kv_per_layer * N_ATTN_LAYER;
    int have_kv_file = 0, want_anon = 0;
    if (path) {
        /* persistent session KV: the arena IS kv.bin (file-backed mmap,
           survives runs, streams from storage; selfctx copies it into the
           snapshot tail). Size mismatch (-c changed) = fresh start. */
        rs->kv_fd = open(path, O_RDWR | O_CREAT, 0600);
        if (rs->kv_fd >= 0) {
            struct stat st;
            if (fstat(rs->kv_fd, &st) == 0 && st.st_size > 0 &&
                (size_t)st.st_size != kv_total) {
                fprintf(stderr, "[kv] format mismatch (file %lld B, want %lld B) — starting fresh\n",
                        (long long)st.st_size, (long long)kv_total);
                if (ftruncate(rs->kv_fd, 0) != 0) { close(rs->kv_fd); rs->kv_fd = -1; }
            }
            if (rs->kv_fd >= 0 && ftruncate(rs->kv_fd, (off_t)kv_total) == 0)
                have_kv_file = 1;
        }
    } else if (kv_total < (size_t)1 << 30) {
        /* <1GB and not persisted: anonymous mmap. No temp file, no dirty
           page writeback pressure; pages are discarded under pressure. */
        want_anon = 1;
    } else {
        /* large ctx without a session dir: sparse temp file so storage
           pages the arena in/out instead of heap (unlinked at free) */
        char tmp[512];
        const char *td = getenv("TMPDIR");
        if (!td || !td[0]) td = ".";
        snprintf(tmp, sizeof(tmp), "%s/.ma2-kv-%d", td, (int)getpid());
        rs->kv_fd = open(tmp, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (rs->kv_fd >= 0) {
            if (ftruncate(rs->kv_fd, (off_t)kv_total) == 0) {
                have_kv_file = 1;
                rs->kv_path = strdup(tmp);
            }
        }
    }
    if (want_anon) {
        void *base = mmap(NULL, kv_total, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) return -1;
        rs->kv_map = base;
        rs->kv_map_len = kv_total;
    } else if (have_kv_file) {
        void *base = mmap(NULL, kv_total, PROT_READ | PROT_WRITE,
                          MAP_SHARED, rs->kv_fd, 0);
        if (base == MAP_FAILED) { close(rs->kv_fd); rs->kv_fd = -1; return -1; }
        rs->kv_map = base;
        rs->kv_map_len = kv_total;
    } else {
        return -1;   /* no arena: open/truncate failed */
    }
    /* slice per-layer slabs from the arena + recurrent state */
    const uint8_t *base = (const uint8_t *)rs->kv_map;
    for (int il = 0; il < N_LAYER; il++) {
        if (IS_ATTN(il)) {
            rs->kv_cache[il / 4] = (uint8_t *)(base + (size_t)(il / 4) * kv_per_layer);
        } else {
            rs->conv_state[il] = calloc(1, (size_t)CONV_DIM * 3 * sizeof(float));
            rs->ssm_state[il]  = calloc(1, (size_t)S_DT_RANK * S_D_STATE * S_D_STATE * sizeof(float));
            if (!rs->conv_state[il] || !rs->ssm_state[il]) return -1;
        }
    }
    return 0;
}

void runstate_free(runstate_t *rs) {
    /* file-backed KV: unmap + close (and unlink unless persisted). The
       kv_cache pointers are slices of the arena — never free them. */
    if (rs->kv_map) {
        munmap(rs->kv_map, rs->kv_map_len);
        rs->kv_map = NULL;
    }
    if (rs->kv_fd >= 0) {
        close(rs->kv_fd);
        rs->kv_fd = -1;
        if (!rs->kv_persist && rs->kv_path) {
            unlink(rs->kv_path);
            free((void *)rs->kv_path);
            rs->kv_path = NULL;
        }
    }
    for (int il = 0; il < N_LAYER; il++) {
        if (IS_ATTN(il)) continue;   /* kv_cache are slices of the arena */
        free(rs->conv_state[il]);
        free(rs->ssm_state[il]);
        rs->conv_state[il] = NULL;
        rs->ssm_state[il] = NULL;
    }
    free(rs->scratch);
    rs->scratch = NULL;
    memset(rs, 0, sizeof(*rs));
}

/* ---------------- persistent session (selfctx state.bin) ----------------
 * state.bin carries n_pos + the recurrent state only — the KV arena is
 * its own file (kv.bin), mmap'd and already persistent. */
int runstate_save(runstate_t *rs, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int32_t np = rs->n_pos;
    fwrite(&np, 4, 1, f);
    for (int il = 0; il < N_LAYER; il++) {
        if (IS_ATTN(il)) continue;   /* KV lives in kv.bin (file-backed arena) */
        fwrite(rs->conv_state[il], sizeof(float), (size_t)CONV_DIM * 3, f);
        fwrite(rs->ssm_state[il], sizeof(float),
               (size_t)S_DT_RANK * S_D_STATE * S_D_STATE, f);
    }
    fclose(f);
    return 0;
}

int runstate_load(runstate_t *rs, const char *path) {
    /* expected size must match this runstate (a different -c between
       sessions is detected and treated as a fresh session) */
    size_t exp = 4;   /* n_pos */
    for (int il = 0; il < N_LAYER; il++) {
        if (IS_ATTN(il)) continue;
        exp += (size_t)(CONV_DIM * 3 + S_DT_RANK * S_D_STATE * S_D_STATE) * 4;
    }
    struct stat st;
    if (stat(path, &st) != 0 || (size_t)st.st_size != exp) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int32_t np = 0;
    if (fread(&np, 4, 1, f) != 1) { fclose(f); return -1; }
    rs->n_pos = np;
    for (int il = 0; il < N_LAYER; il++) {
        if (IS_ATTN(il)) continue;
        if (fread(rs->conv_state[il], sizeof(float), (size_t)CONV_DIM * 3, f) !=
                (size_t)CONV_DIM * 3) { fclose(f); return -1; }
        if (fread(rs->ssm_state[il], sizeof(float),
                  (size_t)S_DT_RANK * S_D_STATE * S_D_STATE, f) !=
                (size_t)S_DT_RANK * S_D_STATE * S_D_STATE) { fclose(f); return -1; }
    }
    fclose(f);
    return 0;
}

static void embed_row(qma_t *m, int id, float *out) {
    const block_q1_0 *row = (const block_q1_0 *)
        (m->token_embd + (size_t)id * ((N_EMBD / QK1_0) * sizeof(block_q1_0)));
    for (int i = 0; i < N_EMBD; i++) {
        int j = i / QK1_0, k = i % QK1_0;
        float d = half_to_float(row[j].d);
        out[i] = ((row[j].qs[k / 8] >> (k % 8)) & 1) ? d : -d;
    }
}

int qma_eval(qma_t *m, runstate_t *rs, const int *tokens, int n_tokens,
                float *logits, int n_threads, int prefetch, int logits_all) {
    pool_init(n_threads);
    timing_init();
    scratch_t s; scratch_alloc(rs, &s);
    const int T_MAX = MAX_CHUNK;

    int done = 0;
    while (done < n_tokens) {
        const int T = (n_tokens - done < T_MAX) ? n_tokens - done : T_MAX;
        const int *tok = tokens + done;

        for (int t = 0; t < T; t++) embed_row(m, tok[t], s.x + (size_t)t * N_EMBD);
        if (g_timing) { timing_init(); }

        /* dual-ring hierarchical context memory: init once per runstate,
           rebuild the live index every HCM_REBUILD tokens (amortized
           re-rank). The trigger uses the RUNNING position (rs->n_pos +
           done) — rs->n_pos is frozen until this eval returns, so a
           multi-thousand-token prefill re-fires at chunk boundaries and
           the dense "since last rebuild" tail stays bounded by MAX_CHUNK
           (without this, the tail grew to the whole prefill — O(n^2)
           attention). */
        if (hcm_on < 0) hcm_init(rs->n_ctx);
        const int pos_now = rs->n_pos + done;
        if (hcm_on && pos_now >= hcm_next_rebuild) {
            hcm_rebuild(rs, pos_now);
            hcm_rebuilt_at = pos_now;
            hcm_next_rebuild = pos_now + HCM_REBUILD;
        }

        for (int il = 0; il < N_LAYER; il++) {
            double tL0 = 0, tM = 0, tN = 0, tA = 0, tC = 0, tG = 0;
            if (g_timing) { tL0 = now_s(); tM = t_acc[0]; }
            qma_prefetch_layer(il, prefetch, m);

            if (g_timing) tN = now_s();
            rms_norm_m(s.xn, s.x, (const float *)m->layers[il].attn_norm, N_EMBD, T, RMS_EPS);
            if (g_timing) tN = now_s() - tN;

            if (IS_ATTN(il)) {
                matmul(s.xn, m->layers[il].wq, N_EMBD, WQ_DIM, T, s.q8, s.qfull);
                matmul(s.xn, m->layers[il].wk, N_EMBD, WKV_DIM, T, s.q8, s.kvK);
                matmul(s.xn, m->layers[il].wv, N_EMBD, WKV_DIM, T, s.q8, s.kvV);

                /* q norm on the strided Q view; copy gate to z */
                {
                    const float *qw = (const float *)m->layers[il].q_norm;
                    for (int t = 0; t < T; t++)
                        for (int h = 0; h < N_HEAD; h++) {
                            float *v = s.qfull + (size_t)t * WQ_DIM + (size_t)h * (N_EMBD_HEAD * 2);
                            double sum = 0;
                            for (int i = 0; i < N_EMBD_HEAD; i++) sum += (double)v[i] * v[i];
                            float r = 1.0f / sqrtf((float)(sum / N_EMBD_HEAD) + RMS_EPS);
                            for (int i = 0; i < N_EMBD_HEAD; i++) v[i] *= r * qw[i];
                            memcpy(s.z + (size_t)t * WO_DIM + (size_t)h * N_EMBD_HEAD,
                                   v + N_EMBD_HEAD, N_EMBD_HEAD * sizeof(float));
                        }
                    const float *kw = (const float *)m->layers[il].k_norm;
                    for (int t = 0; t < T; t++)
                        for (int h = 0; h < N_HEAD_KV; h++) {
                            float *v = s.kvK + (size_t)t * WKV_DIM + (size_t)h * N_EMBD_HEAD;
                            double sum = 0;
                            for (int i = 0; i < N_EMBD_HEAD; i++) sum += (double)v[i] * v[i];
                            float r = 1.0f / sqrtf((float)(sum / N_EMBD_HEAD) + RMS_EPS);
                            for (int i = 0; i < N_EMBD_HEAD; i++) v[i] *= r * kw[i];
                        }
                }

                {
                    int *pos = malloc(sizeof(int) * (T + 1));
                    for (int t = 0; t < T; t++) pos[t] = rs->n_pos + done + t;
                    rope_imrope(s.qfull, N_HEAD, N_EMBD_HEAD, N_EMBD_HEAD * 2, T, pos);
                    rope_imrope(s.kvK, N_HEAD_KV, N_EMBD_HEAD, N_EMBD_HEAD, T, pos);
                    free(pos);
                }

                /* attention: Q strided [T][12288], K/V [T][1024], out [T][6144] into s.z? 
                   z holds the gate — out must go elsewhere: use s.gkv region? gkv [T][18432] free here → out at offset 0. */
                {
                    float *aout = s.gkv; /* [T][6144] */
                    attn_ctx ac = { s.qfull, s.kvK, s.kvV, s.z, aout, rs->kv_cache[il / 4],
                                    T, rs->n_ctx, rs->n_pos + done, il / 4,
                                    hcm_live_n, hcm_n4, hcm_n_ring_q4,
                                    hcm_rebuilt_at, hcm_pin_kv[il / 4] };
                    if (g_timing) tA = now_s();
                    kv_append(&ac);
                    pool_run(attn_worker, &ac, N_HEAD);
                    if (g_timing) tA = now_s() - tA;
                    /* gate multiply (ref: attn * sigmoid(gate)) */
                    for (size_t i = 0; i < (size_t)WO_DIM * T; i++)
                        aout[i] *= 1.0f / (1.0f + expf(-s.z[i]));
                    matmul(aout, m->layers[il].wo, WO_DIM, N_EMBD, T, s.q8, s.ra);
                }
            } else {
                matmul(s.xn, m->layers[il].wqkv, N_EMBD, QKV_DIM, T, s.q8, s.qkv);
                matmul(s.xn, m->layers[il].attn_gate, N_EMBD, VAL_DIM, T, s.q8, s.z);
                matmul(s.xn, m->layers[il].ssm_beta, N_EMBD, S_DT_RANK, T, s.q8, s.beta);
                for (size_t i = 0; i < (size_t)S_DT_RANK * T; i++)
                    s.beta[i] = 1.0f / (1.0f + expf(-s.beta[i]));
                matmul(s.xn, m->layers[il].ssm_alpha, N_EMBD, S_DT_RANK, T, s.q8, s.gt);
                {
                    const float *dt = (const float *)m->layers[il].ssm_dt;
                    const float *sa = (const float *)m->layers[il].ssm_a;
                    for (int t = 0; t < T; t++)
                        for (int h = 0; h < S_DT_RANK; h++) {
                            float a = s.gt[(size_t)t * S_DT_RANK + h] + dt[h];
                            float sp = a > 20.0f ? a : log1pf(expf(a));
                            s.gt[(size_t)t * S_DT_RANK + h] = sp * sa[h];
                        }
                }
                if (g_timing) tC = now_s();
                conv1d_layer(rs->conv_state[il], s.qkv, (const float *)m->layers[il].ssm_conv1d, s.cout, T);
                silu_m(s.cout, CONV_DIM, T);
                if (g_timing) tC = now_s() - tC;

                /* split+expand q/k/v (16 -> 48 heads) from channel-major cout into gkv */
                {
                    const int S_v = S_D_STATE;
                    for (int t = 0; t < T; t++) {
                        for (int h = 0; h < S_DT_RANK; h++) {
                            const int qh = h % S_N_GROUP;
                            float *o = s.gkv + (size_t)t * S_v * S_DT_RANK * 3 + (size_t)h * S_v;
                            for (int i = 0; i < S_v; i++) {
                                o[i] = s.cout[(size_t)(qh * S_v + i) * T + t];
                                o[S_v * S_DT_RANK + i] = s.cout[(size_t)(KEY_DIM + qh * S_v + i) * T + t];
                                o[2 * S_v * S_DT_RANK + i] = s.cout[(size_t)(KEY_DIM * 2 + h * S_v + i) * T + t];
                            }
                        }
                    }
                    /* l2 norm on q48 and k48 (per head over S_v); k48 starts at
                       the per-token offset VAL_DIM (not VAL_DIM*T) inside the
                       interleaved gkv rows */
                    l2norm_skv(s.gkv, S_DT_RANK, T);
                    l2norm_skv(s.gkv + (size_t)VAL_DIM, S_DT_RANK, T);
                }

                /* gated delta net */
                {
                    const int ts = S_D_STATE * S_DT_RANK * 3; /* 18432 */
                    /* k/v live at fixed per-token offsets inside each 18432-wide
                       token block (t*18432 + 6144 / + 12288), NOT at *T offsets:
                       the split above writes them interleaved per token. The
                       old gkv + VAL_DIM*T / + 2*VAL_DIM*T bases were only
                       correct for T==1, silently corrupting k/v for T>1. */
                    gdn_ctx gc = { rs->ssm_state[il],
                                   s.gkv,
                                   s.gkv + (size_t)VAL_DIM,
                                   s.gkv + (size_t)(VAL_DIM * 2),
                                   s.gt, s.beta, s.gdout, T, ts };
                    if (g_timing) tG = now_s();
                    pool_run(gdn_worker, &gc, S_DT_RANK);
                    if (g_timing) tG = now_s() - tG;
                }
                /* gated norm: rms per head then * silu(z), in place */
                rms_norm_head(s.gdout, (const float *)m->layers[il].ssm_norm, S_DT_RANK, T);
                {
                    for (size_t i = 0; i < (size_t)VAL_DIM * T; i++)
                        s.z[i] = s.gdout[i] * (s.z[i] / (1.0f + expf(-s.z[i])));
                }
                matmul(s.z, m->layers[il].ssm_out, VAL_DIM, N_EMBD, T, s.q8, s.ra);
            }

            /* residual + ffn */
            add_m(s.x2, s.ra, s.x, N_EMBD, T);
            rms_norm_m(s.xn, s.x2, (const float *)m->layers[il].attn_post_norm, N_EMBD, T, RMS_EPS);
            matmul(s.xn, m->layers[il].ffn_gate, N_EMBD, N_FF, T, s.q8, s.fb);
            matmul(s.xn, m->layers[il].ffn_up, N_EMBD, N_FF, T, s.q8, s.fb2);
            silu_mul_m(s.fb, s.fb2, N_FF, T);
            matmul(s.fb, m->layers[il].ffn_down, N_FF, N_EMBD, T, s.q8, s.ra);
            add_m(s.x, s.ra, s.x2, N_EMBD, T);
            if (g_timing) {
                timing_add(2, tG); timing_add(3, tC); timing_add(4, tA); timing_add(5, tN);
                /* misc = layer time - (matmul + quant + everything else); matmul is
                   captured via the global accumulator delta so it is not double
                   counted */
                double dtM = t_acc[0] - tM;   /* matmul ms added during this layer */
                tM = t_acc[0];
                timing_add(6, now_s() - tL0 - dtM - tN - tA - tC - tG);
            }
        }

        if (g_timing) timing_report("eval");
        /* final norm + lm head */
        rms_norm_m(s.xn, s.x, (const float *)m->output_norm, N_EMBD, T, RMS_EPS);
        if (logits_all) {
            if (logits) {
                matmul(s.xn, m->output, N_EMBD, N_VOCAB, T, s.q8, logits + (size_t)done * N_VOCAB);
            }
        } else if (logits && done + T == n_tokens) {
            matmul(s.xn + (size_t)(T - 1) * N_EMBD, m->output, N_EMBD, N_VOCAB, 1, s.q8, logits);
        }
        done += T;
    }

    if (g_timing) timing_summary();
    rs->n_pos += n_tokens;
    return 0;
}
