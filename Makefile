# mobile-agent-2 — dense Bonsai-27B engine + self-hosting agent
# pure C99. Builds on Linux (aarch64/x86_64) and macOS (arm64/x86_64);
# the binary auto-rebuilds itself for a new platform on first run.

CC      ?= clang
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra -Wno-unused-parameter
# tune to the compiling machine: ARM uses -mcpu, x86 uses -march
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),aarch64)
ARCH_NATIVE := -mcpu=native
else ifeq ($(UNAME_M),arm64)
ARCH_NATIVE := -mcpu=native
else
ARCH_NATIVE := -march=native
endif
CFLAGS  += $(ARCH_NATIVE) -ffast-math -fomit-frame-pointer -pthread
LDFLAGS ?= -lm -pthread -ldl

ENGINE = src/gguf.c src/tokenizer.c src/nn.c src/sampler.c src/intern.c src/align.c src/platform_id.c src/cl.c src/injection.c
AGENT  = src/json.c src/toolparse.c src/tools.c src/thermal.c src/selfctx.c src/agent.c
HDR    = src/qma.h src/cl.h src/align.h src/json.h src/toolparse.h src/tools.h src/thermal.h src/selfctx.h src/intern.h src/unicode_tables.h src/injection.h

all: qma

# stamp the build machine's platform id into the repo before embedding the
# internal tree — the self-hosting binary compares it at boot and rebuilds
# itself when it's running on a different platform.
TMPDIR ?= /tmp
.platform-id: src/platform_id.c
	$(CC) -DPLATFORM_ID_MAIN -O2 -o $(TMPDIR)/qma-platform-id $<
	$(TMPDIR)/qma-platform-id > $@

qma: $(ENGINE) $(AGENT) $(HDR) .platform-id
	$(CC) $(CFLAGS) -o $@ $(ENGINE) $(AGENT) $(LDFLAGS)
	./$@ --embed-internal . $@

# tests (no engine core needed)
tests/test_grammar: tests/test_grammar.c src/grammar.c src/grammar.h src/qma.h
	$(CC) $(CFLAGS) -I src -o $@ tests/test_grammar.c src/grammar.c $(LDFLAGS)

tests/test_intern: tests/test_intern.c src/intern.c src/intern.h src/selfctx.c src/selfctx.h
	$(CC) $(CFLAGS) -I src -o $@ tests/test_intern.c src/selfctx.c $(LDFLAGS)

# loader probe: parse + bind the lfm2 GGUF without the agent
probe: tests/probe_load.c src/gguf.c src/tokenizer.c src/nn.c src/selfctx.c src/intern.c src/selfctx.h src/intern.h src/qma.h
	$(CC) $(CFLAGS) -I src -o $@ tests/probe_load.c src/gguf.c src/tokenizer.c src/nn.c src/selfctx.c src/intern.c $(LDFLAGS)

test: tests/test_grammar tests/test_intern probe
	./tests/test_grammar
	./tests/test_intern
	./probe ~/projects/models/lfm2.5-2.6b-q4_0.gguf

clean:
	rm -f qma probe tests/test_grammar tests/test_intern .platform-id

.PHONY: all test clean

# tool-call argument parsing regression (JSON escapes + dict keys)
tests/test_toolparse: tests/test_toolparse.c src/toolparse.c src/tools.c src/json.c src/qma.h src/toolparse.h
	$(CC) $(CFLAGS) -I src -o $@ tests/test_toolparse.c src/toolparse.c src/tools.c src/json.c src/intern.c src/selfctx.c src/thermal.c src/nn.c src/gguf.c src/tokenizer.c src/sampler.c src/align.c src/cl.c $(LDFLAGS)

# GPU harnesses (need the engine core for the model + CPU reference)
CLTEST_SRC = tests/cltest.c src/cl.c src/nn.c src/gguf.c src/tokenizer.c src/sampler.c \
             src/align.c src/intern.c src/json.c src/selfctx.c src/tools.c src/toolparse.c src/thermal.c
# emotion-vector test harness (gop)
VECPROBE_SRC = tests/vecprobe.c src/gguf.c src/tokenizer.c src/nn.c src/sampler.c \
               src/injection.c src/cl.c src/selfctx.c src/intern.c
vecprobe: $(VECPROBE_SRC) src/qma.h src/injection.h
	$(CC) $(CFLAGS) -I src -o $@ $(VECPROBE_SRC) $(LDFLAGS)

tests/cltest: $(CLTEST_SRC) src/cl.h
	$(CC) $(CFLAGS) -I src -o $@ $(CLTEST_SRC) $(LDFLAGS)
tests/cltiny: $(patsubst tests/cltest.c,tests/cltiny.c,$(CLTEST_SRC)) src/cl.h
	$(CC) $(CFLAGS) -I src -o $@ $(patsubst tests/cltest.c,tests/cltiny.c,$(CLTEST_SRC)) $(LDFLAGS)
