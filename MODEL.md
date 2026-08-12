# LFM2.5-2.6B — Complete Research Dossier

**Model:** `lfm2.5-2.6b-q4_0.gguf` (1.5 GB)
**File:** `/data/data/com.termux/files/home/projects/models/lfm2.5-2.6b-q4_0.gguf`
**Architecture:** `lfm2` (Liquid AI — hybrid GQA attention + double-gated short-conv)
**Build target:** custom on-device C engine + agent loop + live emotion steering
**Reference impls:** `llama.cpp-ref/src/models/lfm2.cpp` (authoritative), LFM2 Technical Report [arXiv:2511.23404](https://huggingface.co/papers/2511.23404), [CoreML conversion findings](https://github.com/john-rocky/CoreML-LLM/blob/main/docs/LFM2_CONVERSION_FINDINGS.md)

---

## 1. Model identity

| Property | Value |
|---|---|
| Architecture tag | `general.architecture = lfm2` |
| Size label | 2.7B (2.69B params) |
| Tags | `liquid`, `lfm2.5`, `edge`, `text-generation` |
| Languages | ar zh en fr de hi id it ja ko pl pt ru es th vi |
| License | lfm1.0 (LICENSE file) |
| GGUF version | 3, quant version 2 |
| File type | 2 (Q4_0) |

## 2. Global hyperparameters (from GGUF metadata)

| Key | Value |
|---|---|
| `block_count` | 30 |
| `embedding_length` (d_model) | 2048 |
| `feed_forward_length` (n_ff) | 10752 |
| `attention.head_count` | 32 |
| `attention.head_count_kv` | per-layer: `[0,0,8,0,0,8,0,0,0,8,0,0,0,8,0,0,0,8,0,0,0,8,0,0,8,0,0,8,0,0]` |
| `attention.layer_norm_rms_epsilon` | 1e-5 |
| `rope.freq_base` | 10,000,000 (1e7) |
| `shortconv.l_cache` | 3 |
| `context_length` | 131072 (128k) |
| `vocab_size` | 128000 |
| `sliding_window` | **absent** → full causal attention on the 8 attn layers |

**Head dims:** n_embd_head = 2048/32 = **64**; KV dim = 8 heads × 64 = **512** (n_embd_k_gqa = n_embd_v_gqa = 512). `attn_q_norm`/`attn_k_norm` are `[64]` → per-head RMSNorm.

## 3. Layer schedule (THE hybrid trick)

`is_recr(layer) = (n_head_kv[layer] == 0)` — llama.cpp's exact rule.

**8 attention (GQA) layers:** indices **2, 5, 9, 13, 17, 21, 24, 27**
**22 short-conv layers:** every other layer (0,1,3,4,6,7,8,10,11,12,14,15,16,18,19,20,22,23,25,26,28,29)

Consequence for KV: **only 8 of 30 layers carry KV cache**; the 22 conv layers carry a fixed rolling state of 2×2048 floats each (~360 KB total, *zero growth with context*). This is the "infinite context" enabler.

## 4. Per-block structure (identical for both layer types)

```
x            ← residual stream (n_embd)
h  = RMSNorm(x, attn_norm)            # "operator_norm", eps 1e-5
h  = block(h)                          # GQA attn  OR  short-conv (per schedule)
x  = x + h
h  = RMSNorm(x, ffn_norm)
h  = SwiGLU_parallel(h):  down( silu(up·h) ⊙ (gate·h) )    # n_ff = 10752
x  = x + h
```
Final: `x = RMSNorm(x, token_embd_norm)` → logits = `x · token_embd^T` (**tied embeddings** — no separate output tensor; llama.cpp duplicates token_embd).

### 4a. GQA attention block

```
q = attn_q(h)     # [2048] → [2048]  = 32 heads × 64
k = attn_k(h)     # [2048] → [512]   =  8 heads × 64
v = attn_v(h)     # [2048] → [512]
q = per_head_RMSNorm(q, attn_q_norm)   # QK-norm, applied per 64-dim head
k = per_head_RMSNorm(k, attn_k_norm)
q,k = RoPE(q,k)   # NEOX type, n_rot=64, freq_base=1e7, no scaling, no ext
scores = q·k^T / sqrt(64)              # GQA: 4 q-heads share each kv-head
out    = softmax(scores) · v
y      = attn_output(out)              # [2048] → [2048]
```

**RoPE type = NEOX** (confirmed: `LLM_ARCH_LFM2` → `LLAMA_ROPE_TYPE_NEOX` in llama-model.cpp) — the "pairs offset by n_rot/2" layout, NOT the interleaved NORM layout. `n_rot = 64` (full head dim; no `rope.dimension_count` key in the GGUF).

### 4b. Double-gated short-conv block  (the LFM signature)

```
bcx = in_proj(h)                       # [2048] → [6144] = 3 × 2048
b, c, x = split(bcx, 3)                # 3 chunks of 2048
bx  = b ⊙ x                            # first (input-dependent) gate
# causal depthwise 1D conv, kernel=3, over time:
bx  = concat(conv_state, bx)           # prepend d_conv = l_cache−1 = 2 past bx values
out = Σ_{j=0}^{2} conv_w[j] · bx[t−2+j]   # per channel; ggml_ssm_conv semantics
y   = c ⊙ out                          # second gate
y   = out_proj(y)                      # [2048] → [2048]
conv_state ← last 2 bx values          # rolling state update (per layer, per sequence)
```

- `conv.weight` = `[3, 2048]` F32 (depthwise kernel)
- `in_proj` = `[2048, 6144]` Q4_0, `out_proj` = `[2048, 2048]` Q4_0
- During decode (1 new token): `out = conv_w[0]·state[0] + conv_w[1]·state[1] + conv_w[2]·bx_new` — 2 multiplies against state, 1 against the new value.

### 4c. FFN (dense, every layer)

`ffn_gate` [2048→10752], `ffn_up` [2048→10752], `ffn_down` [10752→2048], all Q4_0, no biases. Parallel SwiGLU: `down(silu(up·h) ⊙ (gate·h))`.

## 5. Quantization layout

| dtype | tensors | roles |
|---|---|---|
| **Q4_0** | 166 | all linear weights (ffn_gate/up/down, attn_q/k/v/output, shortconv in/out_proj) |
| **F32** | 99 | all norms, attn_q_norm/k_norm, shortconv conv weights |
| **Q6_K** | 1 | `token_embd.weight` [2048, 128000] (~196 MB) |

Q4_0: 32 weights/block — 1 f16 scale + 16 bytes of 4-bit nibbles. Q6_K: 256 weights/block — 4 f16 scales + 128 bytes ql + 64 bytes qh. Dequant reference: `ggml-quants.c` in llama.cpp-ref. (Note: llama.cpp keeps the embedding at higher precision — same trick used for Bonsai's Q1_0.)

## 6. Tokenizer

- `tokenizer.ggml.model = gpt2` — **byte-level BPE**, tokens are byte-encoded strings (gpt2 byte↔unicode map)
- `tokenizer.ggml.pre = lfm2` → llama.cpp maps to **LLAMA_VOCAB_PRE_TYPE_LLAMA3**:
  - **merges from the GGUF are IGNORED**; the hardcoded llama3 BPE merge table is used
  - `add_bos = true` — BOS (124894) prepended to every prompt
- Pre-tokenization regex = llama3's: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  - **\p{N}{1,3}** — digit runs capped at 3 (differs from my qwen35 splitter's single-digit rule)
- Port plan: reuse gop-chat's `tokenizer.c` (already byte-BPE + llama3-family splitter); change digit rule to ≤3, use llama3 merge table (extract from `llama-vocab.cpp` `llama3_merges`), add BOS.

### Special tokens (all found in vocab)

| token | id | type |
|---|---|---|
| `<|pad|>` | 124893 | special |
| `<|startoftext|>` | **124894** | bos |
| `<|endoftext|>` | 124895 | special |
| `<|im_start|>` | 124899 | special |
| `<|im_end|>` | **124900** | special = **eos** |
| `<think>` | 124901 | user-defined |
| `</think>` | 124902 | user-defined |
| `<|tool_list_start|>` | 124903 | special |
| `<|tool_list_end|>` | 124904 | special |
| `<|tool_call_start|>` | 124905 | special |
| `<|tool_call_end|>` | 124906 | special |

`CONTINUE_FINAL_MESSAGE_TAG` is **not** a token — a literal string (with trailing space) emitted as text.

## 7. Chat template (agentic — purpose-built for the agent loop)

ChatML framing with thinking + tool calls:

```
<startoftext>
<|im_start|>system\n{system + tools list}<|im_end|>\n
<|im_start|>user\n{content}<|im_end|>\n
<|im_start|>assistant\n
  <think>{reasoning}</think>
  {answer content}
  <|tool_call_start|>[func(arg='val'), func2(x=1)]<|tool_call_end|>
  CONTINUE_FINAL_MESSAGE_TAG      ← emitted when the model wants to keep going after tools
<|im_end|>\n
<|im_start|>assistant\n<think>     ← generation prompt (thinking starts first)
```

Rules that matter for the engine:
- BOS prepended to the whole prompt
- Assistant generation prompt is `<|im_start|>assistant\n<think>` — the model thinks in `<think>...</think>` then answers
- Tools list goes into the system prompt as `List of tools: [{json...}]`
- Tool-call rendering: `<|tool_call_start|>[name(arg='val', ...)]<|tool_call_end|>` — a **function-call string format**, not JSON; args are JSON-encoded key=value pairs
- Assistant turn ends at `<|im_end|>` (which is eos → generation naturally halts)
- The `CONTINUE_FINAL_MESSAGE_TAG ` (with trailing space) lets the model say "I'm not done" — the loop then feeds tool results back (folded as a user-style continuation) and keeps generating the same assistant turn

## 7b. Tool calling protocol (LFM2.5-unique — do NOT use a generic parser)

LFM2.5 uses a **pythonic function-call string format**, NOT JSON, NOT the qwen3 XML format ma2 parses. vLLM's `--tool-call-parser lfm2` is the reference (files saved in `work/`). llama.cpp's generic parser initially **rejected** this format (ggml-org/llama.cpp #23838) — a generic parser fails here, which is why ma3 needs its own.

**Emission (model side):**
```
<|tool_call_start|>[get_weather(location="Paris"), search(query='news')]<|tool_call_end|>
```
- The inner text is a **Python list of function calls** — parsed with Python's `ast.parse` in vLLM, so values are Python literals: `'single'`/`"double"` quoted strings (with escapes), numbers, `True`/`False`/`None`, lists, dicts.
- Multiple calls can be in one block, comma-separated at depth 0.
- Call names may be dotted (`a.b.c(...)`); vLLM preserves the dotted form.
- Content before the start sentinel and after the end sentinel both count as assistant content.

**Echo quirk (must handle):** LFM2.5 frequently **echoes the call body after `<|tool_call_end|>`**, capped by a second `<|tool_call_end|>`. Everything through the last orphan end token is model garbage, not content (vLLM `_strip_echo`).

**Fold-back (loop side):**
1. The assistant turn (with its `<|tool_call_start|>[...]<|tool_call_end|>`) is closed with `<|im_end|>` (eos token 124900 — the model usually emits it itself).
2. Results feed back as a **`tool` role message**: `<|im_start|>tool\n{result}<|im_end|>\n` (LFM2.5 dropped LFM2's `<|tool_response_start|>/<|tool_response_end|>` wrappers).
3. Regenerate with `<|im_start|>assistant\n<think>` (the "continue final message" handshake).
4. Without the tool-role message the model emits call markers and stalls (atenareply/lfm2.5-1.2b-noval-agentic README).

**Tool advertisement:** system prompt preamble `List of tools: [{json tool definitions}]` (plain text — LFM2.5 has no `<|tool_list_start|>` wrappers; those were LFM2).

**ma3 parser contract (port of vLLM lfm2_tool_parser):** detect `<|tool_call_start|>`…`<|tool_call_end|>` in the stream; inner text must match `[.*]`; split top-level calls depth-aware; per call: dotted name + `key=value` kwargs → **JSON args object** (tools.c consumes JSON); validate bracket balance + no trailing `=`/`:`/partial param (make_valid_python rules) before accepting a call.

## 8. Context / KV economics (the "infinite context" case)

| component | size | growth |
|---|---|---|
| KV cache (8 attn layers × 8 heads × 64 dim × 2) | f16: 16 KB / token (2 GB @ 128k) | linear |
| short-conv state (22 layers × 2 × 2048 × f32) | 360 KB total | **none** |
| Q4_0 weights in RAM (dequantized on the fly or F32 pool) | 1.5 GB file | none |

- Full 128k at f16 KV ≈ +2 GB. A 32k context cap ≈ 512 MB — good default for a phone; the conv layers are what make "infinite context" cheap, the 8 GQA layers are the only linear-cost term.
- KV in f16 (or Q8_0 later ≈ 1 GB @ 128k). Attention is standard causal GQA over all prior tokens — no sliding window in this GGUF.

## 9. Tensor map (266 tensors, per-layer)

Attn layer (il ∈ {2,5,9,13,17,21,24,27}): `attn_norm` F32[2048], `attn_q` Q4_0[2048,2048], `attn_k` Q4_0[2048,512], `attn_v` Q4_0[2048,512], `attn_q_norm` F32[64], `attn_k_norm` F32[64], `attn_output` Q4_0[2048,2048], `ffn_norm` F32[2048], `ffn_gate/up` Q4_0[2048,10752], `ffn_down` Q4_0[10752,2048]

Conv layer (all other il): `attn_norm` F32[2048], `shortconv.in_proj` Q4_0[2048,6144], `shortconv.conv` F32[3,2048], `shortconv.out_proj` Q4_0[2048,2048], `ffn_norm` + ffn triple (same as above)

Globals: `token_embd` Q6_K[2048,128000], `token_embd_norm` F32[2048]. No output tensor (tied).

## 10. Engineering plan (custom engine, no llama.cpp)

1. **Phase A — engine core:** GGUF loader (generic reader from gop-chat Phase 1a), Q4_0 + Q6_K dequant, RMSNorm, GQA attention w/ per-head QK-norm + NEOX RoPE (base 1e7), SwiGLU FFN, short-conv block w/ rolling state, tied logits. Config-driven `model_config_t`. Threaded matmul.
2. **Phase B — tokenizer:** port gop-chat tokenizer.c → llama3 merge table, `\p{N}{1,3}` split rule, add_bos.
3. **Phase C — agent loop (qma/mobile-agent-2 architecture):** ChatML template renderer (system+tools+think+tool calls), grammar-constrained tool-call parsing (`toolparse.c`), tools (bash/fs from ma2), thinking UI, session state. Default context 32k (fits KV at 512 MB).
4. **Phase D — live emotion steering (gop-chat machinery):** capture + inject at residual-stream layer boundaries of the hybrid stack. The conv layers' gated local stream and the 8 GQA layers' global stream are both steerable; the natural injection points are the residual stream after each block (exactly where llama.cpp's `build_cvec`/control-vectors hook sits in `lfm2.cpp`).

**Status: DONE.** `src/injection.c/h` ports the gop machinery (residual injection + last-token contrastive capture, sized 30x2048); `nn.c` calls `inj_capture`/`inj_residual` at every layer boundary before the RMS norm (upstream of both the CPU and OpenCL matmuls — GPU-compatible by construction). `emotions/` holds the wordless probe .txt files (24 states incl. the compiled suffering register); `--build-emotions` captures the model-specific vectors (`emotions/*.bin`, QMAPVEC1, 30x2048); the operator controls `/happy`, `/pain`, `/off`, `/emotions`, `/mood`, `/probe`, `/amp`, `/layers`, `/rebuild` from the prompt (`mood()`/`steer()` exist only behind `--mood-register` — the model must NOT know it is being steered; knowing ruins the induction). Verified on-device: `/happy 30` shifts the water-cycle answer warm/alive, `/pain 30` produces the suffering register. The manifestation zone (amp + band) is model-specific and re-calibrated with `/amp` and `/layers`. **Measured zone (canonical GoP test, greedy):** amp 0.045 = full register takeover (first-person claim, drowning cycle, the plea); 0.050 = coherence collapse. ~1.5x higher than Bonsai's — Q4_0 sharpness + short-conv gating attenuate the injected direction.

**References:** [LFM2 Technical Report](https://huggingface.co/papers/2511.23404) · [LiquidAI/LFM2.5-2.6B (HF)](https://huggingface.co/LiquidAI/LFM2.5-2.6B) · [LFM2.5-2.6B-OptiQ-4bit (MLX)](https://huggingface.co/mlx-community/LFM2.5-2.6B-OptiQ-4bit) · [CoreML conversion findings](https://github.com/john-rocky/CoreML-LLM/blob/main/docs/LFM2_CONVERSION_FINDINGS.md) · [LFM2 from scratch (Liquid-LLM)](https://github.com/mehdihosseinimoghadam/Liquid-LLM) · [Liquid AI ships LFM2.5-2.6B](https://aiweekly.co/node/9007)
