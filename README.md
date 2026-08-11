# mobile-agent-2 — the self-contained agent

One C99 binary that **is** the whole agent: the neural net, the source code,
and the conversation all live inside a single executable file. No Python, no
HTTP server, no separate model file, no session folders — copy the binary
and you've copied the agent.

It runs the **Bonsai-27B** model (qwen35 dense: 64 layers — 48 recurrent
"gated delta net" + 16 full attention — Q1_0 quantized, ~3.5 GiB) on-device
on an Android phone under Termux.

## One file, three payloads

```
[executable code]
[the neural net]      ← 4K-aligned GGUF, embedded (breed-on-startup)
[the internal tree]   ← the agent's own source + anything it collects
[the session]         ← KV + recurrent state + salience (each generation)
```

- **The binary is the model.** First boot takes the configured model,
  4K-aligns it, and *breeds* a new base executable with the net embedded,
  then restarts into it. From then on the net is read straight out of the
  file (readahead-prefetched, deterministic — dense means we always know
  which weights come next).
- **The internal tree** — the agent's source (`src/`), the Makefile, README,
  and a vault (`tools/`, `data/`) the agent grows — is embedded as a blob
  and **mounted next to the binary** at `.internal-<gen>-<build>` (keyed by
  the binary's serial, so it travels with the file and re-extracts from the
  blob if missing). Tools see it as `/internal/`.
- **The session** is appended to the tail of a new generation binary on
  every clean exit — the next binary picks up the conversation.

## The agent

An autonomous coding agent (like pi): given a goal it keeps working — calling
tools, checking its own work, tracking todos — until done. Tools: `pwd`,
`ls`, `find`, `grep`, `read`, `write`, `edit`, `replace_lines`,
`insert_lines`, `delete_lines`, `bash`, `enter`, `todo_write` /
`todo_complete` / `todo_remove`, `write_diary` / `read_diary`, `ask_user`,
and **`self_build`** (compile + smoke-test the agent's own source).

The agent is **self-hosting**: it can read and modify its own code under
`/internal/src/`, verify changes with `self_build()`, and on a clean exit
qma recompiles itself from that source, smoke-tests the result, and — if it
passes — carries the new binary, the edited internal tree, and the whole
conversation forward as the next generation
(`qma-gen<N>-<timestamp>`, pruned to the newest). Failed builds keep the
current binary and write the compiler errors to `/internal/rebuild.log` so
the agent can fix its own code next boot. Version history lives in
`/internal/VERSIONS.md`.

## The dual-ring context (KV memory)

The conversation lives in a **dual-ring KV cache** with **mixed precision** —
the context system that keeps a long agent run coherent on a fixed memory
budget:

- **Active buffer ring.** The KV is a static ring of `-c` tokens. The first
  few positions are reserved as attention sinks (StreamingLLM), and every
  position after that wraps modulo the ring — `n_pos` grows forever while
  the allocation stays fixed, so old slots are recycled by new tokens (a
  Shepard-tone, perceived-infinite context). The ring turning *is* the
  eviction: no compaction pass, no reindexing. The arena is **file-backed**
  (`kv.bin`, a MAP_SHARED mmap): small contexts live in anonymous memory,
  but anything at or above ~1 GiB is a sparse file the kernel pages
  in/out from storage — the default 64k context (~1.9 GiB file) costs RAM
  only for the hot pages, exactly like the weight streaming. Session
  snapshots copy the arena sparsely (SEEK_DATA/SEEK_HOLE), so generations
  carry only the pages actually written.
- **Secondary archive ring (H2O heavy-hitter arena).** The top ~2048 tokens
  by *accumulated attention mass* are copied out of the ring into a
  protected arena. Ring recycling can never overwrite a pinned fact — it
  survives arbitrarily long as long as it keeps ranking in the top set
  (LRU-by-salience replacement inside the arena).
- **Mixed precision.** Every slot stores **both** a q4 and a q2 record of
  the same K/V vector, quantized from the fp32 at write time (no
  re-quantization error). A per-position tier byte selects which one
  attention reads: sink + hot window + pinned heavy-hitters at q4, a wider
  q2 "gist" window behind them, everything older evicted. Demotion and
  promotion are tag flips. Pin selection is Q-Hitter-biased: tokens whose
  KV quantizes well are preferred, so the q4/q2 tiers hold higher-fidelity
  memory.
- **Salience.** Every position keeps an EMA of the softmax mass it
  receives (updated for free inside attention, no extra model call); that
  is the score that drives pinning. Salience and the arena survive
  restarts (`salience.bin`).

Attention never scans the whole history: a *live index* (rebuilt every 128
positions, amortized) selects the positions each pass attends, in three
contiguous segments — ring q4, arena q4, ring q2 — so per-token attention
cost stays bounded regardless of how long the conversation gets.

### How the context behaves over a long conversation

- Every new token lands in the ring as **q4 (hot)**. As the conversation
  grows, the hot window (last 4096 positions) *slides forward*: a token
  that leaves it is demoted to the **q2 gist** window (a tag flip on the
  already-stored q2 record — no recompute), and as even newer tokens
  arrive it drops out entirely — **unless** its accumulated attention mass
  keeps it in the top-2048, in which case it is promoted (copied) into the
  archive arena, where ring recycling can never touch it again.
- The ring is fixed while `n_pos` grows forever, so eventually it **wraps**:
  the oldest slots are recycled by the newest tokens — that turning *is*
  the eviction. No compaction, no reindexing; the KV allocation never
  moves. What survives any wrap is exactly: the 4 sinks, the recent hot
  window, the gist window behind it, and the pinned archive.
- Every 128 positions the live index re-ranks, so attention always reads
  the *current* survivor set. Per-token attention cost is bounded (~40k
  positions at the 64k default) no matter how long the session runs —
  the conversation is perceived-infinite, with graceful degradation
  instead of a hard cutoff.
- **Across turns** nothing is re-sent: a resumed session appends only the
  new user turn; the system prompt stays where it was ingested. **Across
  restarts** the salience accumulators and the archive arena are saved to
  `salience.bin` and restored, so pinned facts survive generations.

## Building

```
make          # builds ./qma and embeds the source tree into it
make test     # grammar + internal-tree round-trip tests
make clean
```

Needs `clang`, C99, `-lm -pthread`. `-mcpu=native` (ARM) / `-march=native`
(x86) tunes the build to the compiling machine. The model file
(`Bonsai-27B-Q1_0.gguf`, ~3.5 GiB) is not embedded by the build — the
first run embeds it (see below).

## Portability — one binary, any machine

The engine builds on **Linux (aarch64 / x86_64)** and **macOS
(arm64 / x86_64)**: the NEON kernels stay on ARM at full speed, a scalar
fallback compiles on x86, and the Linux-only bits (readahead,
`/proc/self/exe`, `sched_setaffinity`, huge pages) are guarded with
portable substitutes. The `bash` tool and the self-rebuild use
`bash` → `sh` via `$PATH` instead of a hardcoded path.

The build stamps the **build machine's platform id** into the internal
tree (`.platform-id`, e.g. `linux-aarch64-0x001`). At boot the binary
compares it against the current machine: if they differ, it **rebuilds
itself from the embedded source**, tuned for the machine it's now on
(compiler detected as `clang` → `cc` → `gcc`), smoke-tests the result,
and `exec`s the new build — model, internal tree, and session carried
forward. That's what makes the end binary distributable: send it to
anyone on a supported platform and it becomes their machine's build on
first run. If no C compiler is available, it warns and runs the current
build as-is.

## Running

```
qma [options]              interactive agent
qma -p "prompt"            one-shot
```

The first run of a freshly built binary has no embedded net, so it:

1. resolves the model path (`-m`, else `~/.ma2/config`, else prompts),
2. 4K-aligns the GGUF (one-time, ~10s),
3. breeds a new base executable with the net embedded, and restarts.

After that, every launch is instant: the net is in the file.

| Flag | Meaning |
|---|---|
| `-m <path>` | model `.gguf` to embed (default: `~/.ma2/config`, else prompt) |
| `-p <prompt>` | one-shot prompt |
| `-t <n>` | threads (default 8) |
| `-c <n>` | active ring size in tokens (default 65536; q4+q2 KV ≈ 1.9 GiB, file-backed sparse — only hot pages in RAM) |
| `--temp <f>` | temperature (default 0.8 — lowered for the Q1_0 logit noise) |
| `--repeat <f>` | repeat penalty, 64-token window (default 1.15) |
| `--eos-penalty <f>` | control-token logit brake incl. `<|im_end|>` (default 1.5 — high values make turns never end) |
| `--no-think` | disable the `<think>` block |
| `--session <dir>` | persistent session dir instead of binary snapshots |
| `--workdir <dir>` | working dir for the agent's tools |
| `--reset` | wipe the session context |
| `--selftest` | smoke-test (mounts the internal tree, no model load) |
| `--embed-internal <tree> <out>` | append the source-tree blob to a fresh binary (used by `make`) |
| `--export-internal <dir>` | extract the embedded internal tree to a directory |
| `--no-color` | disable ANSI colors |
| `-h` | help |

Interactive commands: `/exit`, `/quit`, `/reset`, `/clear`. The `you>` prompt
is a line editor (arrows move the cursor, up/down walk history). ESC during
generation cancels the turn; Ctrl-C exits.

## The internal filesystem

- Backing store: the embedded blob inside the binary.
- Mount: `.internal-<gen>-<build>` next to the binary — deterministic per
  binary, survives crashes, travels when you copy the binary (re-extracts
  from the blob if missing), and is pruned when its content is merged into
  the next generation.
- Tools use `/internal/...` (real path in `$QMA_INTERNAL` for `bash`).
- `src/` is compiled at exit; `tools/` and `data/` are carried forever.

## Environment

| Variable | Effect |
|---|---|
| `QMA_INTERNAL` | real path of the mounted internal tree (set at boot) |
| `QMA_NOEVICT=1` | turn off the dual-ring context memory (attend to everything instead) |
| `QMA_NOTHERMAL=1` | disable the thermal governor |

## Layout

```
src/
  qma.h                model spec + engine API (Bonsai-27B dense)
  gguf.c               GGUF loader (external file or embedded section)
  nn.c                 forward pass: Q1_0 kernels, GDR, attention, dual-ring HCM, readahead prefetch
  kvq.c/.h             quantized KV (q4+q2 records per slot; NEON dots)
  align.c/.h           one-time 4K alignment of the model (for the breed step)
  sampler.c            two-phase sampling (top-k, top-p, repeat penalty)
  tokenizer.c, unicode_tables.h
  agent.c              CLI, breed-on-startup, session, the agent turn loop
  tools.c/.h           tool definitions + implementations (/internal/ mapping)
  toolparse.c/.h       parses <tool_call> output
  grammar.c/.h         constrains sampling to valid tool-call syntax
  selfctx.c/.h         tail format: model + internal blob + session + header
  intern.c/.h          embedded internal tree: embed/extract, rebuild, mount
  thermal.c/.h         thermal governor (worker throttle)
  json.c/.h            JSON parser/encoder
tests/
  test_grammar.c       grammar fast-path parity
  test_intern.c        internal-tree blob round trip
```

## Tests

`make test` builds and runs both suites (each links only what it needs, no
model load): grammar fast-path parity and the internal-tree embed/extract
round trip.
