/*
 * qma.h — Bonsai-27B (qwen35 dense) — mobile-agent-2 core
 *
 * A minimal C99 inference engine for the Bonsai-27B-Q1_0.gguf model
 * (qwen35 hybrid architecture: 48 recurrent "gated delta net" layers +
 * 16 full-attention layers). Tensor names, dimensions, kernels and
 * constants match the qwen35 GGUF layout.
 */
#ifndef QMA_H
#define QMA_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define QMA_VERSION "1.0.0"

/* ---------- qwen35 hyperparameters (from Bonsai-27B-Q1_0.gguf) ---------- */
#define N_EMBD        5120
#define N_FF          17408
#define N_LAYER       64
#define N_HEAD        24
#define N_HEAD_KV     4
#define N_EMBD_HEAD   256
#define N_VOCAB       248320
#define N_ROT         64          /* rope.dimension_count */
#define ROPE_SECT0    11          /* rope.dimension_sections [11,11,10,0] */
#define ROPE_SECT1    11
#define ROPE_SECT2    10
#define FREQ_BASE     10000000.0f
#define RMS_EPS       1e-6f

/* recurrent (linear attention / gated delta net) block dims */
#define S_D_CONV      4           /* ssm.conv_kernel */
#define S_D_INNER     6144        /* ssm.inner_size */
#define S_D_STATE     128         /* ssm.state_size   = head_k_dim = head_v_dim */
#define S_DT_RANK     48          /* ssm.time_step_rank = num_v_heads */
#define S_N_GROUP     16          /* ssm.group_count   = num_k_heads */

#define CONV_DIM      (S_D_STATE*S_N_GROUP*2 + S_D_INNER)  /* 10240 */
#define KEY_DIM       (S_D_STATE*S_N_GROUP)                /* 2048 */
#define VAL_DIM       (S_D_STATE*S_DT_RANK)                /* 6144 */
#define QKV_DIM       (KEY_DIM*2 + VAL_DIM)                /* 10240 */
#define WQ_DIM        (N_EMBD_HEAD*N_HEAD*2)               /* 12288 */
#define WKV_DIM       (N_EMBD_HEAD*N_HEAD_KV)              /* 1024 */
#define WO_DIM        (N_EMBD_HEAD*N_HEAD)                 /* 6144 */

/* 4/6: layer is attention if (il+1) % 4 == 0 */
#define IS_ATTN(il)   (((il) + 1) % 4 == 0)
#define N_ATTN_LAYER  16

/* ---------- quant type constants ---------- */
#define GGML_TYPE_F32  0
#define GGML_TYPE_Q1_0 41

/* Q1_0_g128: fp16 scale + 128 sign bits per block */
#define QK1_0 128
typedef struct { uint16_t d; uint8_t qs[QK1_0/8]; } block_q1_0;

/* q8_0: fp16 scale + 32 int8 (activation quant) */
#define QK8_0 32
typedef struct { uint16_t d; int8_t qs[QK8_0]; } block_q8_0;

/* ---------- fp16 helpers ---------- */
/* ARM64 converts fp16<->fp32 in a single FCVT instruction. The portable
   bit-twiddle below was ~20 cycles/call with a subnormal while-loop and is
   called 5x per 128 weights (1 q1_0 scale + 4 q8_0 scales) ~1G times per
   token — it was eating ~60% of runtime. __fp16 is native on aarch64. */
static inline float half_to_float(uint16_t h) {
#if defined(__aarch64__)
    __fp16 f16;
    memcpy(&f16, &h, 2);
    return (float)f16;          /* single FCVT Sd, Hn */
#else
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t man  = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { /* subnormal */
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; exp--; }
            man &= 0x3ff;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 0x1f) {
        f = sign | 0x7f800000 | (man << 13); /* inf/nan */
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float r; memcpy(&r, &f, 4); return r;
#endif
}
static inline uint16_t float_to_half(float x) {
#if defined(__aarch64__)
    __fp16 f16 = (__fp16)x;     /* single FCVT Hd, Sn */
    uint16_t h; memcpy(&h, &f16, 2);
    return h;
#else
    uint32_t f; memcpy(&f, &x, 4);
    uint32_t sign = (f >> 16) & 0x8000;
    int32_t  e    = (int32_t)((f >> 23) & 0xff) - 127 + 15;
    uint32_t m    = f & 0x7fffff;
    if (((f >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t)(sign | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half_m = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1);
        if (rem > (1u << (shift - 1)) || (rem == (1u << (shift - 1)) && (half_m & 1))) half_m++;
        return (uint16_t)(sign | half_m);
    }
    uint32_t half_m = (m + 0x1000 + ((m >> 13) & 1)) >> 13; /* round to nearest even */
    if (half_m & 0x400) { half_m = 0; e++; }
    return (uint16_t)(sign | ((uint32_t)e << 10) | half_m);
#endif
}

/* ---------- tensor descriptor ---------- */
typedef struct {
    char     name[64];
    uint32_t type;
    int64_t  ne[2];
    size_t   off;       /* offset from start of tensor data section */
    size_t   nbytes;
} tensor_t;

/* ---------- model ---------- */
typedef struct {
    /* mmap */
    int      fd;
    uint8_t *map;
    size_t   map_size;
    uint64_t g_base;    /* GGUF region base within map (0 = whole file) */
    uint64_t g_size;    /* GGUF region size */
    uint8_t *data;      /* start of tensor data section */

    /* header */
    uint32_t n_tensors;
    tensor_t *tensors;

    /* resolved weights */
    uint8_t *token_embd;   /* Q1_0 [5120, 248320] */
    uint8_t *output_norm;  /* F32  [5120] */
    uint8_t *output;       /* Q1_0 [5120, 248320] */

    struct {
        uint8_t *attn_norm;      /* F32 [5120] */
        uint8_t *attn_post_norm; /* F32 [5120] */
        /* recurrent layers */
        uint8_t *wqkv;           /* Q1_0 [5120, 10240] */
        uint8_t *attn_gate;      /* Q1_0 [5120, 6144]  (wqkv_gate) */
        uint8_t *ssm_conv1d;     /* F32  [4, 10240] */
        uint8_t *ssm_dt;         /* F32  [48] */
        uint8_t *ssm_a;          /* F32  [48] */
        uint8_t *ssm_beta;       /* Q1_0 [5120, 48] */
        uint8_t *ssm_alpha;      /* Q1_0 [5120, 48] */
        uint8_t *ssm_norm;       /* F32  [128] */
        uint8_t *ssm_out;        /* Q1_0 [6144, 5120] */
        /* attention layers */
        uint8_t *wq;             /* Q1_0 [5120, 12288] */
        uint8_t *wk;             /* Q1_0 [5120, 1024] */
        uint8_t *wv;             /* Q1_0 [5120, 1024] */
        uint8_t *wo;             /* Q1_0 [6144, 5120] */
        uint8_t *q_norm;         /* F32  [256] */
        uint8_t *k_norm;         /* F32  [256] */
        /* ffn (all layers) */
        uint8_t *ffn_gate;       /* Q1_0 [5120, 17408] */
        uint8_t *ffn_up;         /* Q1_0 [5120, 17408] */
        uint8_t *ffn_down;       /* Q1_0 [17408, 5120] */
    } layers[N_LAYER];

    /* tokenizer */
    int      n_vocab;
    char    *tok_text[N_VOCAB];   /* byte-encoded token strings */
    uint8_t  tok_type[N_VOCAB];   /* llama token attr */
    uint32_t byte_to_id[256];     /* byte -> token id */
    uint8_t  tok_is_special[N_VOCAB];
    uint32_t special_ids[N_VOCAB];
    int      n_special;

    /* token hash: open addressing */
    uint32_t tok_cap;
    uint64_t *tok_keys;    /* 64-bit hash of token string */
    uint32_t *tok_ids;     /* token id or UINT32_MAX */

    /* merge table: (left_id, right_id) -> rank */
    uint32_t mg_cap;
    uint64_t *mg_keys;     /* hash of (left_id, right_id) */
    uint32_t *mg_rank;     /* rank or UINT32_MAX */

    /* sampler defaults from GGUF */
    float    s_temp, s_top_p;
    int      s_top_k;

    /* chat template special ids */
    uint32_t id_im_start, id_im_end;
} qma_t;

/* ---------- runtime state ---------- */
typedef struct {
    /* recurrent state per layer */
    float *conv_state[N_LAYER];   /* [3][10240] */
    float *ssm_state[N_LAYER];    /* [128][128][48] */
    /* kv cache: [16 attn layers][2][4 heads][ctx][256]  (K then V) */
    uint8_t *kv_cache[N_ATTN_LAYER];   /* quantized KV slots (see kvq.h) */
    /* kv arena backing: file-backed (kv.bin) or anonymous mmap. kv_cache
       pointers are SLICES of this arena (never free them individually). */
    int    kv_fd;
    void  *kv_map;                /* base of the whole mapping */
    size_t kv_map_len;
    const char *kv_path;          /* file path (unlinked unless persisted) */
    int    kv_persist;            /* 1 = keep file after free (session resume) */
    /* persistent eval scratch (one arena, sliced) -- avoids ~180MB of
       malloc/mmap churn per token */
    void  *scratch;               /* single contiguous block */
    float *sx, *sxn, *sx2, *sra;
    float *sqfull, *sqkv, *skvK, *skvV;
    float *sz, *sgkv, *sgdout, *sbeta, *sgt;
    float *sfb, *sfb2, *scin, *scout;
    void  *sq8;
    int    n_ctx;                 /* capacity per sequence */
    int    n_pos;                 /* current absolute position */
} runstate_t;

/* ---------- sampler ---------- */
typedef struct {
    uint64_t seed;
    float    temp;
    int      top_k;
    float    top_p;
    float    repeat_penalty;
    int      last_tokens[64];
    int      n_last;
} sampler_t;

/* ---------- engine api ---------- */
/* current machine's platform id ("os-arch-cpu") — the self-hosting binary
   compares it against the id stamped at build time to decide whether to
   rebuild itself for this machine (see intern.c / agent.c). */
void     qma_platform_id(char *buf, size_t cap);
int      qma_load(qma_t *m, const char *path, uint64_t base, char *err, size_t errlen);
/* load the model embedded in this binary's tail (see selfctx.h) */
int      qma_load_embedded(qma_t *m, const char *self_path, char *err, size_t errlen);
/* parse a GGUF at [base, base+model_size) inside an existing map (probe/tests) */
int      qma_load_map(qma_t *m, uint8_t *map, size_t map_size, uint64_t base,
                      uint64_t model_size, char *err, size_t errlen);
void     qma_free(qma_t *m);

int      runstate_init(runstate_t *rs, int n_ctx);
/* file-backed KV arena: path = kv.bin (persist=1 keeps it after free, so a
   resumed session streams the context from storage instead of RAM). With
   path NULL: anonymous mmap below 1 GiB, sparse temp file above. */
int      runstate_init_kv(runstate_t *rs, int n_ctx, const char *path, int persist);
void     runstate_free(runstate_t *rs);
/* persistent session (selfctx state.bin): save/load the recurrent + kv
   state and n_pos. Load fails if the ctx size doesn't match the file. */
int      runstate_save(runstate_t *rs, const char *path);
int      runstate_load(runstate_t *rs, const char *path);

/* dual-ring HCM salience persistence (pinned heavy-hitters survive
   restarts) — saved alongside state.bin as salience.bin */
int      hcm_save(const char *path);
int      hcm_load(const char *path, int n_ctx);

/* runtime worker cap for thermal throttling (n <= 0 restores all workers) */
void     qma_pool_set_max(int n);

/* weight streaming: prefetch setup + per-layer lookahead (dist layers) */
void     qma_prefetch_init(qma_t *m);
void     qma_prefetch_layer(int il, int dist, qma_t *m);
void     qma_prefetch_whole(qma_t *m);
/* eval: process tokens; writes the LAST token's logits to `logits` (or all
   tokens if logits_all, in which case logits must hold n_tokens*N_VOCAB) */
int      qma_eval(qma_t *m, runstate_t *rs, const int *tokens, int n_tokens,
                     float *logits, int n_threads, int prefetch, int logits_all);

/* tokenizer */
int      qma_tokenize(qma_t *m, const char *text, int *out, int max_out);
int      qma_detokenize(qma_t *m, const int *tokens, int n, char *out, int max_out);

/* sampler */
void     sampler_init(sampler_t *s, uint64_t seed, float temp, int top_k, float top_p, float repeat_penalty);
/* two-phase sampling (the tool-call grammar mask runs between): phase 1
   returns the top-k candidates after repeat penalty + temperature; phase 2
   applies top-p and samples from the (possibly grammar-masked) list. */
int      sampler_candidates(int n_vocab, const float *logits, sampler_t *s,
                            int *ids, float *lgs, int max_k);
int      sampler_pick(sampler_t *s, const int *ids, float *lgs, int n, float top_p);

/* chat template (text-only path of the model's Jinja template) */
int      qma_chat_apply(qma_t *m, char *buf, size_t buflen,
                           const char *system, const char *const *user,
                           const char *const *assistant, int n_turns, int add_gen_prompt);

/* utils */
void     qma_log(const char *fmt, ...);
uint64_t qma_hash64(const void *data, size_t len);

/* q1_0 dot with q8_0 activation: s = sum over k of W[k] * y[k] */
void     dot_q1_0_q8_0(int n, const block_q1_0 *x, const block_q8_0 *y, float *s);

/* quantize row of floats to q8_0 blocks (k must be multiple of 32) */
void     quantize_row_q8_0(const float *x, block_q8_0 *y, int64_t k);

#endif /* QMA_H */
