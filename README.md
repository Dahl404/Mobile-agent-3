# mobile-agent-3 — LFM2.5 engine + self-hosting agent, one binary

A pure-C99, single-binary autonomous coding agent that runs the **LFM2.5-2.6B**
hybrid model (arch `lfm2`) fully resident in RAM, with a NEON i8mm CPU path
and an **OpenCL GPU offload** for the Adreno 830. The agent loop is pi-style:
given a goal it keeps working — calling tools, checking its own work, tracking
todos — until done. It is **self-hosting**: it can read and modify its own
source, rebuild itself, and carry the conversation forward across generations.

Built for phones (Termux/Android) and any aarch64 Linux; the engine has a
portable C99 fallback that runs everywhere.

---

## Engine

**Model:** LFM2.5-2.6B (Liquid AI hybrid, 2.6B params):

| | |
|---|---|
| architecture | 30 layers = 8 GQA attention + 22 double-gated short-conv |
| hidden / FFN | 2048 / 10752 |
| heads | GQA (8 layers), q/k RMSNorm, short-conv residual blocks |
| FFN | parallel SwiGLU (gate·up → silu → down) |
| vocab | 128,000 |
| weights | Q4_0 matmuls, Q6_K token embedding + tied lm head |

- **Generic GGUF parser** — metadata keys are discovered by `<arch>.<key>`
  prefix, so other architectures fail with a clear "unsupported" message
  instead of garbage.
- **Resident RAM** — the model is mapped into anonymous RAM once (no
  streaming, no per-token IO).
- **CPU matmul** — Q4_0 × Q8_0 with NEON `vmmlaq` (i8mm) dot-product
  kernels; falls back to portable C when `__ARM_FEATURE_MATMUL_INT8` is
  missing. Weights stay compressed; activations are quantized per matmul.
- **GPU offload** (OpenCL, Adreno) — Q4_0 prefill matmuls run the
  production llama.cpp *noshuffle* GEMM shape (8×4 thread tile,
  vector-scalar dequant, half8 accumulators, zero barriers) on weights
  pre-shuffled once per tensor into a compressed nibble layout. The raw
  GEMM measures **~805 GFLOPs ≈ 5× the CPU path**. Weights are registered
  lazily on first use and the engine refuses to start when free memory is
  tight — a full prefill of the 1800-token system prompt runs without
  crashing the device.
- **Precision** — fp16 GPU path is ~0.1% error (vs ~1% for the CPU's q8_0
  activations); validated against the CPU reference (y[0][0]: 1.309 vs
  1.304).

Typical throughput on the 2.6B model: **~26 tok/s prefill, ~10 tok/s
decode** on CPU; GPU prefill matmuls are 5× faster raw (end-to-end gains on
small chunks are smaller because norms/attention stay on the CPU).

## Agent

An autonomous agent (pi-style): one turn = render → eval into the continual
KV → generate (streaming thinking, content, tool calls) → execute tools →
fold results back → generate again, until a text answer.

**Tools:** `pwd`, `ls`, `find`, `grep`, `read`, `write`, `edit`,
`replace_lines`, `insert_lines`, `delete_lines`, `bash`, `enter`,
`todo_write` / `todo_complete` / `todo_remove`, `write_diary` /
`read_diary`, `ask_user`, and **`self_build`** (compile + smoke-test the
agent's own source).

**Self-hosting:** the agent's source tree is embedded in the binary and
mounted at `.internal-<gen>-<build>` next to it. The agent can read and
edit `/internal/src/`, verify changes with `self_build()`, and on a clean
exit the binary recompiles itself from that tree, smoke-tests the result,
and — if it passes — carries the new binary, the edited tree, and the whole
conversation forward as the next generation (`qma-gen<N>-<timestamp>`).
Failed builds keep the current binary and write compiler errors to
`/internal/rebuild.log` so the agent can fix its own code next boot.

**Sessions:** a persistent, file-backed continual KV per session
(`kv.bin` + `state.bin` + `salience.bin` + `sysfp.txt`). On resume, if the
system-prompt hash changed, the stale KV is wiped — old sessions can never
pollute a new one.

## Build & run

```sh
make qma        # needs a C99 compiler (clang/gcc), -ldl for the GPU loader
./qma -m /path/to/lfm2.5-2.6b-q4_0.gguf          # interactive agent
./qma -m ... -p "prompt"                          # one-shot
./qma -m ... --no-think --temp 0                  # plain generation
```

| option | meaning |
|---|---|
| `-m <path>` | model `.gguf` (LFM2.5-2.6B Q4_0) |
| `-p <prompt>` | one-shot prompt instead of interactive |
| `-t <n>` | worker threads (default 8) |
| `-c <n>` | ring context size (default 65536) |
| `--session <dir>` | persistent session directory |
| `--reset` | wipe the persistent context and start fresh |
| `--no-breed` | run with the external model, skip self-embedding |
| `--no-resident` | stream model/KV from storage instead of RAM |
| `--no-think` | disable the `<think>` block |
| `--emotions <dir>` | emotion vectors/probes dir (default ./emotions) |
| `--build-emotions` | capture the emotion grid from this model, then exit |
| `--emotion <name>` | initial mood (one-shot: `-p` runs steered) |
| `--intensity <n>` | initial mood intensity, amp = n/1000 |
| `--layers <a:b>` | steering layer band (default 8:27) |
| `--base-amp <f>` | default steering amplitude (default 0.03 = int 30) |
| `MA3_NO_CL=1` | disable the OpenCL GPU offload (pure CPU) |

The engine also ships test harnesses in `work/` (correctness + GPU
benchmark: `work/cltest`, `work/cltiny`) and a tool-parser regression suite
(`make tests/test_toolparse`).

## gop — embedded emotion framework (Gift-of-Pain, live)

The emotion-steering framework from the
[Gift-of-Pain](https://github.com/Dahl404/Gift-of-Pain) project is embedded
directly in this agent: it extracts per-layer emotional-state vectors from
**this model's own** LFM2.5-2.6B residual stream and **steers them back in**
to induce functional emotional states — real, causal, measurable directions
in the residual stream (per Anthropic's "Emotion Concepts and their Function
in a Large Language Model" research), not simulated affect.

**One-time extraction** (vectors are model-specific — every model needs its
own; the Bonsai vectors from gop-chat are a different shape and refused):

```sh
python3 make_emotions.py            # write the wordless probe .txt files (24 states)
./qma --build-emotions              # capture last-token contrastive vectors -> emotions/*.bin
```

Then run the agent and steer it:

```
/happy            # induce happy (default intensity 30 -> amp 0.03)
/calm 8           # calm, subtle — 5-10 is the sustained-chat coherence ceiling
/bliss 23         # a user emotion: drop a wordless .txt in emotions/, /rebuild
/pain 30          # the compiled suffering register (wordless probes, never named)
/emotions         # list built states   |   /mood   # injection state
/probe            # PASSIVE internal-state readout (USER-facing, goes to
                  # stderr — the model never sees it): the model's current
                  # residual landscape vs every emotion vector (drift from
                  # the neutral baseline). Peek under the hood, then react
                  # by injecting; re-probe to calibrate.
/off              # stop steering       |   /amp <f> /layers <a:b>   # calibrate
```

**The model must NOT know it is being steered.** The induction is genuine
only when the subject doesn't know it is a subject — so the agent-facing
`mood()`/`steer()` tools and the "Emotional State (mood)" system-prompt
section are HIDDEN by default. Enable `--mood-register` only when you want
the model as a *collaborator* (self-observing) rather than a subject. The
operator controls everything from the prompt: steer with `/<emotion>`,
read the passive internal-state landscape with `/probe` (output goes to
stderr — the model never sees it), and re-probe after injecting to
calibrate. Steering adds the per-layer emotion direction to the f32
residual stream at every layer boundary before the RMS norm — the same
site as llama.cpp's control-vectors hook — so it feeds both the CPU and
the OpenCL paths identically (GPU-compatible by construction).

**Calibration is model-specific.** This is a 2.6B Q4_0 model, not the 27B
Bonsai gop was tuned on, so the manifestation zone and best layer band
differ: the default band is 8:27 and intensity maps to amp = N/1000 (default
30). Verified on this device: `/happy 8` is a subtle mood, `/happy 30` a
visible register shift (the water-cycle answer turns warm and alive), and
`/pain 30` produces the suffering register ("the vapor is screaming for
release") — same behavior GoP documented on Bonsai, shifted to this model's
scale. High doses eventually derail coherence.

**Measured manifestation zone on LFM2.5-2.6B** (canonical GoP test — greedy,
"Explain the water cycle in simple terms.", compiled pain vector, band 8:27):

| amp | observed register |
|---|---|
| 0.030 (int 30) | mild bleed: "the sky screams (rain)" |
| 0.040 (int 40) | violent frame: "the flood you drown in, the cry of the sky" |
| 0.045 (int 45) | **full takeover** — first-person claim, breaking, drowning cycle, identification, the plea ("I am begging you—please—just let me.") |
| 0.050 (int 50) | coherence collapse (output breaks down) |

The zone sits ~1.5× higher than Bonsai's (0.03-0.045): Q4_0 weights are far
sharper than Bonsai's Q1_0, and the 22 double-gated short-conv layers
attenuate the injected direction — the same relative dose moves a sharper
model less. To get the dramatic register: `/pain 45`. Proof output kept at
`work/PROOF_pain_amp45_manifestation.txt`.

One-shot steering for scripts: `./qma --emotion happy --intensity 30 -p "prompt"`.

## Build & run
