/* agent.c — qwen mobile agent: engine + agent loop + minimal UI in ONE binary.
 *
 *   qma [options]              interactive agent (pi-agent style)
 *   qma -p "prompt"            one-shot
 *
 * Turn flow (per user message):
 *   render delta -> eval into the continual KV -> generate (streaming:
 *   thinking dim, content normal, tool calls visible) -> if tool calls:
 *   execute each, fold results back as <tool_response>, generate again;
 *   else: text-only response — the turn ends (pi loop: wait on text).
 *
 * The session is a single persistent KV:
 *   <session>/kv.bin (file-backed) + state.bin + salience.bin + sysfp.txt.
 * On resume, if the system prompt hash changed, the stale KV is wiped —
 * old sessions can never pollute a new one.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <ctype.h>
#include <time.h>
#include <sys/stat.h>
#include <errno.h>
#include <termios.h>
#include <poll.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <dirent.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>   /* _NSGetExecutablePath (no /proc on macOS) */
#endif
#include "qma.h"
#include "json.h"
#include "toolparse.h"
#include "tools.h"
#include "thermal.h"
#include "selfctx.h"
#include "intern.h"
#include "align.h"
#include "injection.h"

static const char *DEFAULT_MODEL = "/data/data/com.termux/files/home/projects/models/lfm2.5-2.6b-q4_0.gguf";

/* ---- config ---- */
static int g_threads = 8, g_ctx = 65536, g_prefetch = 4;
static float g_temp = 0.8f, g_top_p = 0.95f, g_repeat = 1.15f;
static int g_top_k = 20;
static float g_eos_penalty = 1.5f;
static int g_enable_thinking = 1;
static int g_use_color = 0;
static int g_reset = 0;
static int g_no_breed = 0;   /* --no-breed: run with the external model file */
static int g_selftest = 0;
static int g_mood_register = 0;  /* --mood-register: model-facing mood tools + section */

/* ---- gop emotion framework (Gift-of-Pain port) ---- */
static int g_em_build = 0;        /* --build-emotions: capture vectors then exit */
static int g_emdir_explicit = 0;  /* --emotions <dir> was passed */
static char g_em_init[256] = "";  /* --emotion <name>: initial mood (one-shot tests) */
static int  g_em_intensity = 0;   /* --intensity <n>: amp = n/1000 (0 = base amp) */

static double now_s2(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static int g_selfctx = 0;         /* snapshot mode (no --session): context lives in a dated copy of the binary */
static char g_self_exe[1024] = ""; /* running binary path (readlink /proc/self/exe) */
static char g_session_dir[1024] = "";
static char g_workdir[4096] = "";
static const char *g_model_path = NULL;
static char g_cfg_path[1024] = "";       /* ~/.ma3/config — per-engine model path memory (never touch ma2's) */
static char g_model_path_buf[4096] = ""; /* resolved model path (stable storage) */

/* ---- engine state ---- */
static qma_t g_model;
static runstate_t g_rs;
static int g_rs_ready = 0;
static volatile sig_atomic_t g_shutdown = 0;
static volatile sig_atomic_t g_stop_turn = 0;
static volatile sig_atomic_t g_snoop_reset = 0;   /* /reset typed mid-generation */
static int g_stdin_tty = 0;   /* ESC snoop only on a real terminal */

#define MAX_TURNS  50   /* pi-style turn budget: the only runaway guard */

static char g_system_prompt[262144];   /* tools header + agent behavior */
static char g_delta[524288];           /* turn delta AND tool-response delta — never live at once */

/* ---- self-hosting: the embedded internal tree ---- */
static char    g_intern_root[4096] = "";   /* <session>/internal (the /internal/ fs) */
static uint64_t g_intern_gen = 0;           /* generation serial of the running binary */

/* ---- terminal helpers ---- */
static void color(const char *code) {
    if (g_use_color) fputs(code, stdout);
}
static void c_reset(void)   { color("\x1b[0m"); }
static void c_dim(void)     { color("\x1b[2m"); }
static void c_cyan(void)    { color("\x1b[1;36m"); }
static void c_green(void)   { color("\x1b[1;32m"); }
static void c_yellow(void)  { color("\x1b[1;33m"); }
static void c_red(void)     { color("\x1b[1;31m"); }

static void out(const char *s) {
    fputs(s, stdout);
    fflush(stdout);
}

/* ---- ESC snoop: cancel generation and return to the user turn ----
 * While the model is generating, stdin is switched to a raw-ish mode
 * (ICANON|ECHO off, ISIG kept so Ctrl-C still delivers SIGINT) and a
 * background thread polls it. A bare ESC sets g_stop_turn; the generation
 * loop breaks, agent_generate closes the assistant frame, and agent_turn
 * returns to the prompt. Any other keypress is dropped silently. The
 * terminal is restored before tools execute, so ask_user()'s fgets is
 * unaffected. */
static struct termios g_save_tio;
static int g_tio_saved = 0;
static pthread_t g_snoop;
static volatile int g_snoop_on = 0;

static void *snoop_thread(void *arg) {
    (void)arg;
    struct pollfd pfd = { .fd = 0, .events = POLLIN };
    char line[64];
    int nline = 0;
    while (g_snoop_on) {
        if (poll(&pfd, 1, 50) <= 0) continue;
        unsigned char c;
        ssize_t n = read(0, &c, 1);
        if (n != 1) continue;
        if (c == 0x1b) { g_stop_turn = 1; break; }   /* ESC: cancel the turn */
        if (c == '\n' || c == '\r') {
            /* a full line typed during generation: honor the slash commands
               so typing /exit isn't silently eaten by the raw-mode snoop */
            if (nline >= 1 && line[0] == '/') {
                line[nline] = 0;
                if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) {
                    g_shutdown = 1;
                    g_stop_turn = 1;
                    break;
                }
                if (strcmp(line, "/reset") == 0 || strcmp(line, "/clear") == 0) {
                    g_snoop_reset = 1;
                    g_stop_turn = 1;
                    break;
                }
            }
            nline = 0;
        } else if (nline < (int)sizeof(line) - 1) {
            line[nline++] = (char)c;
        }
    }
    return NULL;
}

static void key_snoop_start(void) {
    if (!g_stdin_tty || g_snoop_on) return;
    struct termios t;
    if (tcgetattr(0, &t) != 0) return;
    g_save_tio = t;
    g_tio_saved = 1;
    t.c_lflag &= ~(ICANON | ECHO);   /* raw-ish; ISIG stays on */
    t.c_cc[VMIN] = 0;
    t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &t);
    g_snoop_on = 1;
    if (pthread_create(&g_snoop, NULL, snoop_thread, NULL) != 0) {
        g_snoop_on = 0;
        tcsetattr(0, TCSANOW, &g_save_tio);
        g_tio_saved = 0;
    }
}

static void key_snoop_stop(void) {
    if (!g_snoop_on) return;
    g_snoop_on = 0;
    pthread_join(g_snoop, NULL);
    if (g_tio_saved) {
        tcsetattr(0, TCSANOW, &g_save_tio);
        g_tio_saved = 0;
    }
}

/* ---- line editor for the `you> ` prompt ----
   Raw-mode input with arrow-key editing: Left/Right move the cursor
   (utf8-aware), Up/Down walk the prompt history, Backspace/Delete edit at
   the cursor, Home/End jump, Enter submits. Ctrl-C still works (ISIG stays
   on). Only used on a real tty; non-tty input stays on plain fgets. The
   terminal is restored before returning, so the generation-time ESC snoop
   (key_snoop_start/stop) always sees canonical mode. */

#define EDIT_HIST_MAX 16
#define EDIT_HIST_LEN 4096
static char  g_ehist[EDIT_HIST_MAX][EDIT_HIST_LEN];  /* prompts, newest last */
static int   g_ehist_n = 0;
static int   g_ehist_pos = -1;                       /* -1 = fresh line */
static char  g_ehist_draft[65536];                   /* in-progress line */

/* display columns of s[0..n): non-continuation bytes count 1 each */
static size_t edit_cols(const char *s, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++)
        if (((unsigned char)s[i] & 0xC0) != 0x80) c++;
    return c;
}

/* byte position one utf8 char left / right of the cursor */
static size_t edit_left(const char *s, size_t cur) {
    if (cur == 0) return 0;
    size_t i = cur - 1;
    while (i > 0 && ((unsigned char)s[i] & 0xC0) == 0x80) i--;
    return i;
}
static size_t edit_right(const char *s, size_t len, size_t cur) {
    if (cur >= len) return len;
    size_t i = cur + 1;
    while (i < len && ((unsigned char)s[i] & 0xC0) == 0x80) i++;
    return i;
}

/* redraw the whole input line: back to the prompt's first row (wrapped
   lines), \r + prompt + buffer, clear the tail, park the cursor at `cur`
   (display columns, so utf8 keeps the cursor aligned) */
static void edit_redraw(const char *buf, size_t len, size_t cur) {
    struct winsize ws;
    int cols = 80;
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) cols = ws.ws_col;
    const size_t total = 5 + edit_cols(buf, len);        /* "you> " = 5 cols */
    const int rows = (int)((total + (size_t)cols - 1) / (size_t)cols);
    if (rows > 1) printf("\x1b[%dA", rows - 1);        /* up to the prompt row */
    printf("\r");
    c_cyan(); printf("you> "); c_reset();
    fputs(buf, stdout);
    fputs("\x1b[K", stdout);                            /* clear row tail */
    size_t back = edit_cols(buf, len) - edit_cols(buf, cur);
    if (back > 0) printf("\x1b[%zuD", back);
    fflush(stdout);
}

/* pull history entry into the buffer (newest last: index n-1) */
static void edit_load_hist(char *buf, size_t cap, int idx) {
    size_t n = strlen(g_ehist[idx]);
    if (n >= cap) n = cap - 1;
    memcpy(buf, g_ehist[idx], n);
    buf[n] = 0;
}

/* record the submitted line in the history ring (dedup against the last) */
static void edit_save_hist(const char *buf) {
    if (buf[0] == 0) return;
    if (g_ehist_n > 0 && strcmp(g_ehist[g_ehist_n - 1], buf) == 0) return;
    if (g_ehist_n == EDIT_HIST_MAX) {
        memmove(g_ehist[0], g_ehist[1], (size_t)(EDIT_HIST_MAX - 1) * EDIT_HIST_LEN);
    } else {
        g_ehist_n++;
    }
    snprintf(g_ehist[g_ehist_n - 1], EDIT_HIST_LEN, "%s", buf);
}

/* read one line with editing. Returns length (>= 0) or -1 on EOF/shutdown. */
static int read_line_editor(char *buf, size_t cap) {
    struct termios save, raw;
    if (tcgetattr(0, &save) != 0) return -1;
    raw = save;
    raw.c_lflag &= ~(ICANON | ECHO);   /* raw-ish; ISIG stays on for Ctrl-C */
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    tcsetattr(0, TCSANOW, &raw);

    size_t len = 0, cur = 0;
    buf[0] = 0;
    edit_redraw(buf, 0, 0);
    struct pollfd pfd = { .fd = 0, .events = POLLIN };
    int rc = 0;
    while (!rc) {
        if (g_shutdown) { rc = -1; break; }
        unsigned char c;
        ssize_t n = read(0, &c, 1);
        if (n != 1) continue;                      /* EINTR */
        if (c == '\r' || c == '\n') { rc = (int)len; break; }
        if (c == 0x1b) {
            /* ESC [ x / ESC O x, or a bare ESC (ignored) */
            if (poll(&pfd, 1, 30) > 0) {
                unsigned char c2;
                if (read(0, &c2, 1) == 1 && (c2 == '[' || c2 == 'O')) {
                    if (poll(&pfd, 1, 30) > 0) {
                        unsigned char c3;
                        if (read(0, &c3, 1) == 1) {
                            if (c2 == '[' && c3 >= '0' && c3 <= '9') {
                                /* CSI n ~ : 1~/7~ home, 3~ delete, 4~/8~ end */
                                if (poll(&pfd, 1, 30) > 0) {
                                    unsigned char c4;
                                    if (read(0, &c4, 1) == 1 && c4 == '~') {
                                        if (c3 == '1' || c3 == '7') cur = 0;
                                        else if (c3 == '4' || c3 == '8') cur = len;
                                        else if (c3 == '3') {   /* delete */
                                            size_t e = edit_right(buf, len, cur);
                                            memmove(buf + cur, buf + e, len - e);
                                            len -= e - cur;
                                        }
                                    }
                                }
                            } else if (c2 == '[') {
                                switch (c3) {
                                case 'A':   /* up: older */
                                    if (g_ehist_n > 0) {
                                        if (g_ehist_pos < 0) {
                                            snprintf(g_ehist_draft, sizeof(g_ehist_draft), "%s", buf);
                                            g_ehist_pos = g_ehist_n - 1;
                                        } else if (g_ehist_pos > 0) {
                                            g_ehist_pos--;
                                        }
                                        edit_load_hist(buf, cap, g_ehist_pos);
                                        len = strlen(buf); cur = len;
                                    }
                                    break;
                                case 'B':   /* down: newer */
                                    if (g_ehist_pos >= 0) {
                                        if (g_ehist_pos < g_ehist_n - 1) g_ehist_pos++;
                                        else { g_ehist_pos = -1; len = strlen(g_ehist_draft);
                                               if (len >= cap) len = cap - 1;
                                               memcpy(buf, g_ehist_draft, len); buf[len] = 0; }
                                        if (g_ehist_pos >= 0) {
                                            edit_load_hist(buf, cap, g_ehist_pos);
                                            len = strlen(buf);
                                        }
                                        cur = len;
                                    }
                                    break;
                                case 'C':   /* right */
                                    cur = edit_right(buf, len, cur);
                                    break;
                                case 'D':   /* left */
                                    cur = edit_left(buf, cur);
                                    break;
                                case 'H':   /* home */
                                    cur = 0;
                                    break;
                                case 'F':   /* end */
                                    cur = len;
                                    break;
                                }
                            } else if (c2 == 'O') {   /* SS3: H/F arrows */
                                if (c3 == 'H') cur = 0;
                                else if (c3 == 'F') cur = len;
                                else if (c3 == 'C') cur = edit_right(buf, len, cur);
                                else if (c3 == 'D') cur = edit_left(buf, cur);
                            }
                        }
                    }
                }
            }
        } else if (c == 0x7f || c == 0x08) {
            /* backspace: delete the char before the cursor */
            if (cur > 0) {
                size_t s = edit_left(buf, cur);
                memmove(buf + s, buf + cur, len - cur);
                len -= cur - s;
                cur = s;
            }
        } else if (c >= 0x20) {
            /* printable (incl. utf8 continuation bytes) — insert at cursor */
            if (len + 1 < cap) {
                memmove(buf + cur + 1, buf + cur, len - cur);
                buf[cur++] = (char)c;
                len++;
            }
        }
        buf[len] = 0;
        edit_redraw(buf, len, cur);
    }
    tcsetattr(0, TCSANOW, &save);
    if (rc > 0) { buf[len] = 0; edit_save_hist(buf); }
    printf("\n");
    fflush(stdout);
    return rc;
}

/* input line: line editor on a tty, plain fgets otherwise */
static int read_input_line(char *line, size_t cap) {
    if (!g_stdin_tty) {
        if (!fgets(line, cap, stdin)) return -1;
        return (int)strlen(line);
    }
    return read_line_editor(line, cap);
}

/* UTF-8 piece buffering (byte BPE can split a char across tokens) */
static char g_piece[64];
static int g_piece_len = 0;
static void flush_piece(void) {
    if (g_piece_len == 0) return;
    fwrite(g_piece, 1, (size_t)g_piece_len, stdout);
    g_piece_len = 0;
}
static void print_piece(const char *s) {
    /* Never drop bytes: if a piece would overflow the 60-byte budget,
       flush the buffer first, then copy byte-by-byte (a skipped copy
       silently lost words and mangled tags). */
    size_t len = strlen(s);
    for (size_t i = 0; i < len; i++) {
        if (g_piece_len >= 56) flush_piece();
        g_piece[g_piece_len++] = s[i];
    }
}

/* ---- session (continual KV) ---- */
static uint64_t fnv1a(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= *p; h *= 1099511628211ULL;
    }
    return h;
}

static void session_save(void) {
    if (!g_session_dir[0] || !g_rs_ready) return;
    char p[1200];
    snprintf(p, sizeof(p), "%s/state.bin", g_session_dir);
    runstate_save(&g_rs, p);
    snprintf(p, sizeof(p), "%s/salience.bin", g_session_dir);
    hcm_save(p);
}

static void session_wipe_files(void);   /* fwd (defined below) */

/* ---- self-hosting: mount the embedded internal tree ---- */
static void mkdirs(const char *path);   /* defined below (session helpers) */
static void intern_init(void) {
    g_intern_gen = 0;
    g_intern_root[0] = 0;
    selfctx_hdr_t h;
    if (!g_self_exe[0] || !selfctx_detect(g_self_exe, &h) || h.int_size == 0) {
        fprintf(stderr, "qma: no embedded internal tree (pre-self-hosting binary)\n");
        return;
    }
    g_intern_gen = h.gen;
    /* Mount point: <binary-dir>/.internal-<gen>-<build_time> — tied to the
       binary file, NOT a random tmp dir, so the internal filesystem travels
       with the executable (copy the binary and its mount, or re-extract
       from the blob if the mount is missing). The blob in the file is the
       canonical store; this directory is its materialized view. */
    char bdir[1200], mount[1200];
    {
        const char *slash = strrchr(g_self_exe, '/');
        size_t n = slash ? (size_t)(slash - g_self_exe) : 0;
        if (n == 0) snprintf(bdir, sizeof(bdir), ".");
        else { memcpy(bdir, g_self_exe, n); bdir[n] = 0; }
        snprintf(mount, sizeof(mount), "%s/.internal-%llu-%llu", bdir,
                 (unsigned long long)h.gen, (unsigned long long)h.build_time);
    }
    /* Reuse the mount if it exists and its stamp matches this binary. */
    int need_extract = 1;
    {
        char stamp[1300];
        snprintf(stamp, sizeof(stamp), "%s/.stamp", mount);
        FILE *f = fopen(stamp, "r");
        uint64_t sg = 0, sb = 0;
        if (f) {
            if (fscanf(f, "%llx-%llx", (unsigned long long *)&sg,
                       (unsigned long long *)&sb) != 2) sg = 0;
            fclose(f);
        }
        if (sg == h.gen && sb == h.build_time) need_extract = 0;
    }
    if (need_extract) {
        /* atomic mount: extract to a temp dir, stamp it, rename over */
        char tmpd[1300];
        snprintf(tmpd, sizeof(tmpd), "%s.tmp", mount);
        intern_rmtree(tmpd);
        intern_rmtree(mount);
        int fd = open(g_self_exe, O_RDONLY);
        if (fd < 0) return;
        int rc = intern_extract_region(fd, (off_t)h.int_off, h.int_size, tmpd);
        close(fd);
        if (rc != 0) { fprintf(stderr, "qma: internal tree mount failed\n"); return; }
        char stpath[1300];
        snprintf(stpath, sizeof(stpath), "%s/.stamp", tmpd);
        FILE *f = fopen(stpath, "w");
        if (f) { fprintf(f, "%llx-%llx", (unsigned long long)h.gen,
                         (unsigned long long)h.build_time); fclose(f); }
        if (rename(tmpd, mount) != 0) {
            fprintf(stderr, "qma: internal tree mount rename failed\n");
            intern_rmtree(tmpd);
            return;
        }
    }
    snprintf(g_intern_root, sizeof(g_intern_root), "%s", mount);
    intern_set_root(g_intern_root);          /* tools.c /internal/ mapping */
    setenv("QMA_INTERNAL", g_intern_root, 1);
    /* bootstrap the version log if this tree has none yet */
    {
        char v[1300];
        snprintf(v, sizeof(v), "%s/VERSIONS.md", mount);
        struct stat st;
        if (stat(v, &st) != 0) {
            char ts[32];
            time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm);
            snprintf(ts, sizeof(ts), "%04d-%02d-%02d %02d:%02d",
                     tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min);
            intern_log(mount, "# qma generation log\n\n## gen %llu — %s — built\n",
                       (unsigned long long)h.gen, ts);
        }
    }
    uint32_t nf = 0; uint64_t nb = 0;
    intern_stats(mount, &nf, &nb);
    fprintf(stderr, "qma: internal tree mounted at %s [gen %llu, %u files, %.1f KB]\n",
            mount, (unsigned long long)g_intern_gen, nf, (double)nb / 1024.0);
}

static void write_file_at(const char *dir, const char *name, const char *content) {
    char p[4200];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "w");
    if (f) { fputs(content, f); fclose(f); }
}

/* delete older generation binaries (qma-gen<N>-...) in out_dir, keeping the
   newest gen <= keep_gen. The bare base binary is never touched. */
static void intern_retain(const char *out_dir, uint64_t keep_gen) {
    DIR *d = opendir(out_dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, "qma-gen", 7) != 0) continue;
        const char *p = e->d_name + 7;
        uint64_t g = 0;
        while (*p >= '0' && *p <= '9') { g = g * 10 + (uint64_t)(*p - '0'); p++; }
        if (p == e->d_name + 7 || *p != '-') continue;   /* not a gen name */
        if (g < keep_gen) {
            char fp[1200];
            snprintf(fp, sizeof(fp), "%s/%s", out_dir, e->d_name);
            unlink(fp);
            fprintf(stderr, "qma: pruned old generation %s\n", e->d_name);
        }
    }
    closedir(d);
}

/* prune stale internal mounts (their content was merged into the new
   binary's blob; the next generation re-extracts on its first boot) */
static void intern_prune_mounts(void) {
    const char *slash = strrchr(g_self_exe, '/');
    char bdir[1200];
    size_t n = slash ? (size_t)(slash - g_self_exe) : 0;
    if (n == 0) snprintf(bdir, sizeof(bdir), ".");
    else { memcpy(bdir, g_self_exe, n); bdir[n] = 0; }
    DIR *d = opendir(bdir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (strncmp(e->d_name, ".internal-", 10) == 0) {
            char p[1300];
            snprintf(p, sizeof(p), "%s/%s", bdir, e->d_name);
            intern_rmtree(p);
            fprintf(stderr, "qma: pruned internal mount %s\n", e->d_name);
        }
    }
    closedir(d);
}

/* snapshot the session into a dated copy of the binary, then remove the
   temp session dir. Only in snapshot mode (no --session).
   Self-hosting: on a clean exit qma recompiles itself from the (possibly
   agent-edited) internal src, smoke-tests the fresh binary, and if it
   passes, embeds the whole internal tree + context into the next
   generation. On any failure it falls back to the current binary + the
   edited internal tree + rebuild.log, so the agent can fix its own code
   next boot. */
static void finish_session(void) {
    session_save();
    if (!g_selfctx) return;
    const char *slash = strrchr(g_self_exe, '/');
    char out_dir[1024];
    if (slash && slash != g_self_exe) {
        size_t n = (size_t)(slash - g_self_exe);
        if (n >= sizeof(out_dir)) n = sizeof(out_dir) - 1;
        memcpy(out_dir, g_self_exe, n);
        out_dir[n] = 0;
    } else {
        snprintf(out_dir, sizeof(out_dir), ".");
    }

    char *out = NULL;
    const uint64_t gen = g_intern_gen;

    if (g_intern_root[0]) {
        /* ---- recompile from the edited internal source ---- */
        char src_dir[1200], tmpbin[1200], cmd[8192], log[65536];
        snprintf(src_dir, sizeof(src_dir), "%s/src", g_intern_root);
        snprintf(tmpbin, sizeof(tmpbin), "%s/selfbuild", g_session_dir);
        char ts[32];
        {
            time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm);
            snprintf(ts, sizeof(ts), "%04d-%02d-%02d %02d:%02d",
                     tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min);
        }
        fprintf(stderr, "qma: rebuilding self from %s (gen %llu → %llu)…\n",
                src_dir, (unsigned long long)gen, (unsigned long long)(gen + 1));
        intern_build_cmd(cmd, sizeof(cmd), src_dir, tmpbin);
        int rc = sys_run_capture(cmd, 240, log, sizeof(log));
        if (rc == 0) {
            /* smoke-test the fresh binary */
            char smoke[8192], s2[4096];
            snprintf(smoke, sizeof(smoke), "%s --selftest 2>&1", tmpbin);
            int src = sys_run_capture(smoke, 30, s2, sizeof(s2));
            if (src == 0) {
                out = selfctx_snapshot_gen(tmpbin, g_session_dir, out_dir,
                                           g_model_path, strlen(g_model_path) + 1,
                                           g_intern_root, gen + 1, g_self_exe);
                if (out) {
                    /* a generation MUST carry the net: the fresh compile
                       has no model section, so verify the snapshot did the
                       forward-copy; a model-less binary would re-breed and
                       lose the session, so discard it and fall back */
                    selfctx_hdr_t vh;
                    if (!selfctx_detect(out, &vh) || vh.model_size == 0) {
                        intern_log(g_intern_root,
                            "## gen %llu — %s — snapshot LOST THE MODEL — falling back\n",
                            (unsigned long long)(gen + 1), ts);
                        unlink(out);
                        free(out);
                        out = NULL;
                    }
                }
                if (out) {
                    intern_log(g_intern_root,
                        "## gen %llu — %s — build OK (smoke passed) — new binary %s\n",
                        (unsigned long long)(gen + 1), ts, out);
                    intern_retain(out_dir, gen + 1);
                } else {
                    intern_log(g_intern_root,
                        "## gen %llu — %s — build OK but snapshot failed\n",
                        (unsigned long long)(gen + 1), ts);
                }
            } else {
                intern_log(g_intern_root,
                    "## gen %llu — %s — build OK but SMOKE FAILED (see rebuild.log)\n",
                    (unsigned long long)(gen + 1), ts);
                write_file_at(g_intern_root, "rebuild.log", s2);
                fprintf(stderr, "qma: self-build compiled but failed smoke test — keeping current binary\n");
            }
        } else {
            intern_log(g_intern_root,
                "## gen %llu — %s — build FAILED (see rebuild.log)\n",
                (unsigned long long)(gen + 1), ts);
            write_file_at(g_intern_root, "rebuild.log", log);
            fprintf(stderr, "qma: self-build failed (rc=%d) — keeping current binary, errors → /internal/rebuild.log\n", rc);
        }
        unlink(tmpbin);
    }

    if (!out) {
        /* fallback: current binary + (edited) internal tree + context, same gen */
        out = selfctx_snapshot_gen(g_self_exe, g_session_dir, out_dir,
                                   g_model_path, strlen(g_model_path) + 1,
                                   g_intern_root[0] ? g_intern_root : NULL, gen,
                                   NULL);
        if (out) intern_retain(out_dir, gen);
    }
    if (out) {
        fprintf(stderr, "qma: generation → %s\n", out);
        free(out);
    } else {
        fprintf(stderr, "qma: snapshot failed (session kept in %s)\n", g_session_dir);
    }
    /* the internal tree was merged into the new binary's blob — prune the
       stale mounts (this one included); the next boot re-extracts fresh */
    if (g_intern_root[0]) intern_prune_mounts();
    session_wipe_files();
    rmdir(g_session_dir);
}

/* unlink every session file (used by session_reset and --reset; safe to
   call before the runstate exists) */
static void session_wipe_files(void) {
    if (!g_session_dir[0]) return;
    char p[1200];
    snprintf(p, sizeof(p), "%s/kv.bin", g_session_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/state.bin", g_session_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/salience.bin", g_session_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/sysfp.txt", g_session_dir); unlink(p);
    snprintf(p, sizeof(p), "%s/sysready.txt", g_session_dir); unlink(p);
}

static void session_reset(void) {
    if (!g_session_dir[0]) return;
    runstate_free(&g_rs);
    session_wipe_files();
    char kv_path[1200];
    snprintf(kv_path, sizeof(kv_path), "%s/kv.bin", g_session_dir);
    if (runstate_init_kv(&g_rs, g_ctx, kv_path, 1) != 0) {
        fprintf(stderr, "qma: session reset failed\n");
        exit(1);
    }
}

/* mkdir -p: create every path component (the default session lives under
   ~/.ma2/session — the parent ~/.ma2 must exist or the KV file silently
   falls back to memory and nothing ever persists) */
static void mkdirs(const char *path) {
    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            mkdir(tmp, 0700);
            *p = '/';
        }
    }
    mkdir(tmp, 0700);
}

/* ---- model-path config (~/.ma3/config) ----
 * The model path lives in a small per-engine config file so the binary is
 * portable: copy a snapshot to another phone and it knows what to load
 * (and reprompts if that path is missing there). The choice is also
 * embedded in the snapshot binary itself (see selfctx) and rewritten here
 * only when the user explicitly changes it. */
static void cfg_path(char *buf, size_t n) {
    const char *home = getenv("HOME");
    if (home && home[0]) snprintf(buf, n, "%s/.ma3/config", home);
    else snprintf(buf, n, ".ma3/config");
}

/* read the first model path from the config (comments/#, "key = value"
   or a bare path line) */
static int cfg_read_model(char *out, size_t n) {
    FILE *f = fopen(g_cfg_path, "r");
    if (!f) return 0;
    int got = 0;
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == 0) continue;
        char *eq = strchr(p, '=');
        if (eq) {
            p = eq + 1;
            while (*p == ' ' || *p == '\t') p++;
        }
        size_t l = strlen(p);
        while (l > 0 && (p[l-1] == '\n' || p[l-1] == '\r' ||
                         p[l-1] == ' ' || p[l-1] == '\t')) p[--l] = 0;
        if (l > 0) { snprintf(out, n, "%s", p); got = 1; break; }
    }
    fclose(f);
    return got;
}

static void cfg_write_model(const char *path) {
    char d[4096];
    snprintf(d, sizeof(d), "%s", g_cfg_path);
    char *sl = strrchr(d, '/');
    if (sl) { *sl = 0; mkdirs(d); }
    FILE *f = fopen(g_cfg_path, "w");
    if (!f) return;
    fprintf(f, "# qma config — model path (GGUF). Written on explicit choice only.\n"
              "model = %s\n", path);
    fclose(f);
}

static int path_is_model(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

/* Resolve the model path. Sources, in order: CLI -m, embedded snapshot
   config, config file, interactive prompt. Validate existence and
   reprompt on failure (non-interactive: error out). Persist the choice. */
static void resolve_model_path(int from_cli) {
    char cand[4096] = "";
    int have = 0;
    int persist = from_cli;   /* only persist EXPLICIT choices; never clobber
                                 a path that already came from the config */

    if (from_cli) {
        snprintf(cand, sizeof(cand), "%s", g_model_path);
        have = 1;
    } else {
        /* embedded in this (snapshot) binary? */
        selfctx_hdr_t hdr;
        if (g_self_exe[0] && selfctx_detect(g_self_exe, &hdr)) {
            char *cfg = selfctx_get_config(g_self_exe, &hdr);
            if (cfg && cfg[0]) { snprintf(cand, sizeof(cand), "%s", cfg); have = 1; }
            free(cfg);
        }
        if (!have) have = cfg_read_model(cand, sizeof(cand));
        if (!have && !g_stdin_tty) {
            fprintf(stderr, "qma: no model path configured — using default %s\n",
                    DEFAULT_MODEL);
            snprintf(cand, sizeof(cand), "%s", DEFAULT_MODEL);
            have = 1;
            persist = 1;   /* first run: establish the config */
        }
    }

    int eof = 0;
    for (;;) {
        if (!have) {
            c_cyan();
            printf("model path (GGUF file, empty = default) > ");
            c_reset();
            fflush(stdout);
            if (!fgets(cand, sizeof(cand), stdin)) {
                snprintf(cand, sizeof(cand), "%s", DEFAULT_MODEL);
                eof = 1;
            } else {
                size_t l = strlen(cand);
                while (l > 0 && (cand[l-1] == '\n' || cand[l-1] == '\r')) cand[--l] = 0;
                if (l == 0) snprintf(cand, sizeof(cand), "%s", DEFAULT_MODEL);
            }
            have = 1;
            persist = 1;   /* the user typed a choice */
        }
        if (path_is_model(cand)) break;
        if (!g_stdin_tty || eof) {
            fprintf(stderr, "qma: model not found: %s\n", cand);
            exit(1);
        }
        fprintf(stderr, "qma: model not found: %s — try again\n", cand);
        have = 0;
    }

    /* model-path alignment (QMA_NOALIGN / 4K repack) is handled at embed
       time in mobile-agent-2: the dense model is embedded in the binary
       pre-aligned, so there is no runtime repack step. */

    snprintf(g_model_path_buf, sizeof(g_model_path_buf), "%s", cand);
    g_model_path = g_model_path_buf;
    if (persist) cfg_write_model(g_model_path);   /* explicit choice only */
}

static void session_init(void) {
    if (!g_session_dir[0]) {
        /* memory-only session: still initialize the runstate so a no-
           --session run doesn't hit an uninitialized eval */
        if (runstate_init_kv(&g_rs, g_ctx, NULL, 0) != 0) {
            fprintf(stderr, "qma: state alloc failed\n");
            exit(1);
        }
        g_rs_ready = 1;
        return;
    }
    mkdirs(g_session_dir);
    char st_path[1200], fp_path[1200], kv_path[1200];
    snprintf(st_path, sizeof(st_path), "%s/state.bin", g_session_dir);
    snprintf(fp_path, sizeof(fp_path), "%s/sysfp.txt", g_session_dir);
    snprintf(kv_path, sizeof(kv_path), "%s/kv.bin", g_session_dir);
    if (runstate_init_kv(&g_rs, g_ctx, kv_path, 1) != 0) {
        fprintf(stderr, "qma: state alloc failed\n");
        exit(1);
    }
    g_rs_ready = 1;
    if (runstate_load(&g_rs, st_path) == 0) {
        /* resumed: the context is only valid if the system prompt matches
           AND its one-time ingestion actually completed (a process killed
           mid-warm-up leaves a partial system prompt in the KV — sysfp
           would match, but the context is corrupt) */
        uint64_t fp = fnv1a(g_system_prompt);
        FILE *f = fopen(fp_path, "r");
        uint64_t stored = 0;
        if (f) {
            if (fscanf(f, "%llx", (unsigned long long *)&stored) != 1) stored = 0;
            fclose(f);
        }
        char rp[1200];
        snprintf(rp, sizeof(rp), "%s/sysready.txt", g_session_dir);
        struct stat rst;
        int ready = (stat(rp, &rst) == 0);
        if (stored != fp || !ready) {
            fprintf(stderr, "qma: %s — resetting stale session\n",
                    stored != fp ? "system prompt changed"
                                 : "system prompt not fully ingested (interrupted)");
            session_reset();
            g_rs_ready = 1;
        }
    }
    /* restore HCM salience (pinned heavy-hitters) when a session was
       resumed — it was saved on exit but never loaded back */
    {
        char sal[1200];
        snprintf(sal, sizeof(sal), "%s/salience.bin", g_session_dir);
        struct stat salst;
        if (stat(sal, &salst) == 0 && salst.st_size > 0)
            hcm_load(sal, g_ctx);
    }
    /* write the system-prompt fingerprint for next launch (the sysready
       marker is written only after the ingestion completes) */
    uint64_t fp = fnv1a(g_system_prompt);
    FILE *f = fopen(fp_path, "w");
    if (f) { fprintf(f, "%llx\n", (unsigned long long)fp); fclose(f); }
}

/* evaluate the system prompt into the KV (fresh sessions and /reset only)
   and mark the ingestion complete so an interrupted warm-up is detected
   on the next launch */
static void ingest_system_prompt(void) {
    static char sys_wrapped[270000];   /* one-time boot ingest; BSS, not stack */
    snprintf(sys_wrapped, sizeof(sys_wrapped),
             "<|startoftext|><|im_start|>system\n%s<|im_end|>\n", g_system_prompt);
    int *ids = malloc(sizeof(int) * 262144);
    float *logits = malloc(sizeof(float) * N_VOCAB);
    if (ids && logits) {
        int nids = qma_tokenize(&g_model, sys_wrapped, ids, 262144);
        if (nids > 0) qma_eval(&g_model, &g_rs, ids, nids, logits, g_threads, g_prefetch, 0);
    }
    free(ids); free(logits);
    if (g_session_dir[0]) {
        char p[1200];
        snprintf(p, sizeof(p), "%s/sysready.txt", g_session_dir);
        FILE *f = fopen(p, "w");
        if (f) { fprintf(f, "%llx\n", (unsigned long long)fnv1a(g_system_prompt)); fclose(f); }
    }
}

static void on_signal(int sig) {
    (void)sig;
    g_shutdown = 1;
    g_stop_turn = 1;
}

/* ---- generation driver ---- */
#define RAW_CAP 524288
#define SSE_HOLDBACK 32

typedef struct {
    char content[131072];   /* text content (tool XML excluded) */
    size_t content_len;
    tool_call_t calls[MAX_TOOL_CALLS];
    int n_calls;
    int had_tool_mode;      /* model attempted a call (even if dropped) */
    int cancelled;          /* generation stopped by the user (ESC) */
} gen_result_t;

static void apply_eos_penalty(const qma_t *m, float *logits) {
    if (g_eos_penalty <= 0.0f) return;
    for (int i = 0; i < m->n_vocab; i++)
        if (m->tok_type[i] & 4) logits[i] -= g_eos_penalty;
}

static void content_append(gen_result_t *res, const char *s, size_t n) {
    if (res->content_len + n + 1 < sizeof(res->content)) {
        memcpy(res->content + res->content_len, s, n);
        res->content_len += n;
        res->content[res->content_len] = 0;
    }
}

static void print_content(gen_result_t *res, const char *s, size_t n) {
    content_append(res, s, n);
    char tmp[4096];
    while (n > 0) {
        size_t c = n > sizeof(tmp) - 1 ? sizeof(tmp) - 1 : n;
        memcpy(tmp, s, c); tmp[c] = 0;
        out(tmp);
        s += c; n -= c;
    }
}

/* strip LFM2.5's CONTINUE_FINAL_MESSAGE_TAG (emitted as plain text when
   the model keeps the assistant message open after tool calls) from a
   buffer before display. Returns the new length. */
static size_t strip_cfm_tag(char *s, size_t n) {
    static const char tag[] = "CONTINUE_FINAL_MESSAGE_TAG";
    const size_t tl = sizeof(tag) - 1;
    char *out = s;
    size_t i = 0;
    while (i < n) {
        if (i + tl <= n && memcmp(s + i, tag, tl) == 0) {
            i += tl;
            /* also swallow one trailing space */
            if (i < n && s[i] == ' ') i++;
            continue;
        }
        *out++ = s[i++];
    }
    return (size_t)(out - s);
}

    
static int agent_generate(qma_t *m, const char *prompt, int enable_thinking,
                          gen_result_t *res) {
    memset(res, 0, sizeof(*res));
    g_stop_turn = 0;   /* fresh turn: clear any earlier soft stop (ESC) */
    double t_pre0 = now_s2();
    /* gop: the first GENERATED token of this run sits at the current context
       position — the prefill below advances n_pos past the rendered delta.
       Used for amp ramping / washout / cadence; inert with defaults. */
    g_inj.n_prompt = (long)g_rs.n_pos;
    int *ids = malloc(sizeof(int) * 262144);
    if (!ids) return -1;
    int nids = qma_tokenize(m, prompt, ids, 262144);
    if (nids < 0) { free(ids); return -1; }
    float *logits = malloc(sizeof(float) * N_VOCAB);
    if (!logits) { free(ids); return -1; }
    if (qma_eval(m, &g_rs, ids, nids, logits, g_threads, g_prefetch, 0) != 0) {
        free(ids); free(logits); return -1;
    }
    double t_pre1 = now_s2();
    apply_eos_penalty(m, logits);

    sampler_t sp;
    sampler_init(&sp, (uint64_t)time(NULL), g_temp, g_top_k, g_top_p, g_repeat);

    char *raw = malloc(RAW_CAP);
    char *ans = malloc(RAW_CAP);
    if (!raw || !ans) { free(raw); free(ans); free(ids); free(logits); return -1; }
    size_t raw_len = 0, ans_len = 0, reasoning_emitted = 0;
    int thinking_done = enable_thinking ? 0 : 1;
    int tool_mode = 0;
    size_t tool_scan = 0;
    /* scan cursors: raw/ans grow by appending, but ans is also front-trimmed
       (holdback emit, draft rewind, tool-call extraction). Each scan restarts
       11 bytes before the cursor so a tag split across an append boundary is
       still caught (all tags are <= 12 bytes; the overlap guarantees full
       coverage of every position). */
    size_t think_scan = 0;   /* "</think>" scan position in raw  */
    size_t ans_scan = 0;     /* "</think>"/"<tool_call>" scan position in ans */
    int ngen = 0;

    int cap = 262144;
    c_dim();
    int cancelled = 0;
    for (int i = 0; i < cap; i++) {
        if (g_stop_turn) { cancelled = 1; break; }
        /* two-phase sampling with grammar constraint (llama.cpp approach):
           get the top-k candidates, mask any that cannot legally extend the
           tool-call grammar, then sample. This makes malformed calls
           impossible while a call is open. */
        int cand_ids[40];
        float cand_lgs[40];
        int nc = sampler_candidates(N_VOCAB, logits, &sp, cand_ids, cand_lgs, 40);
        int id = nc > 0 ? sampler_pick(&sp, cand_ids, cand_lgs, nc, g_top_p) : 0;
        if (id < 0 || id >= N_VOCAB) break;
        /* end of turn is ONLY <|im_end|> (the eos). Other special tokens
           (<|tool_call_start|>/<|tool_call_end|>, <think>, im_start) are
           legitimately mid-stream in LFM2.5 — never end on them. */
        if (id == (int)m->id_im_end) {
            qma_eval(m, &g_rs, &id, 1, logits, g_threads, g_prefetch, 0);
            break;
        }
        char piece[4096];
        int pl = qma_detokenize(m, &id, 1, piece, sizeof(piece));
        if (pl > 0 && raw_len + (size_t)pl < RAW_CAP) {
            memcpy(raw + raw_len, piece, (size_t)pl);
            raw_len += (size_t)pl;
            raw[raw_len] = 0;
        }

        if (!thinking_done) {
            /* reasoning phase — scan only the bytes appended since the last
               token (plus an 11-byte overlap for tags split across pieces) */
            size_t ts = think_scan > 11 ? think_scan - 11 : 0;
            char *close = strstr(raw + ts, "</think>");
            think_scan = raw_len;
            if (close) {
                size_t pos = (size_t)(close - raw) + strlen("</think>");
                if (pos > reasoning_emitted) {
                    size_t rbl = pos - reasoning_emitted;
                    char buf[4200];
                    size_t n0 = rbl < sizeof(buf) - 1 ? rbl : sizeof(buf) - 1;
                    memcpy(buf, raw + reasoning_emitted, n0);
                    buf[n0] = 0;
                    size_t tlen = strlen(buf);
                    if (tlen >= 8 && strcmp(buf + tlen - 8, "</think>") == 0)
                        buf[tlen - 8] = 0;
                    char *op = strstr(buf, "<think>");
                    if (op) {
                        flush_piece();   /* older thinking bytes first */
                        fputs(op + 7, stdout);
                    } else {
                        flush_piece();
                        fputs(buf, stdout);
                    }
                }
                reasoning_emitted = pos;
                thinking_done = 1;
                ans_len = raw_len - pos;
                if (ans_len > 0) memcpy(ans, raw + pos, ans_len);
                ans[ans_len] = 0;
                ans_scan = 0;   /* fresh ans buffer — rescan from the top */
                c_reset();
            } else if (pl > 0) {
                print_piece(piece);
                reasoning_emitted = raw_len;
            }
        } else if (tool_mode) {
            /* tool phase: show raw tokens dim; emit completed valid calls */
            if (ans_len + (size_t)pl < RAW_CAP) {
                memcpy(ans + ans_len, piece, (size_t)pl);
                ans_len += (size_t)pl;
                ans[ans_len] = 0;
            }
            print_piece(piece);
            /* process blocks (LFM2.5 pythonic calls; parser handles the
               whole <|tool_call_start|>[...]<|tool_call_end|> block incl.
               echo suppression) */
            for (;;) {
                const char *after = ans + tool_scan;
                tool_call_t tc;
                int r = parse_one_tool_call(ans, &after, &tc);
                if (r == 1) {
                    res->had_tool_mode = 1;
                    if (res->n_calls < MAX_TOOL_CALLS) {
                        snprintf(res->calls[res->n_calls].name,
                                 sizeof(res->calls[res->n_calls].name), "%s", tc.name);
                        snprintf(res->calls[res->n_calls].args,
                                 sizeof(res->calls[res->n_calls].args), "%s", tc.args);
                        res->n_calls++;
                        c_reset(); c_cyan();
                        flush_piece();   /* pending raw tokens before the ⬡ line */
                        printf("\n⬡ %s(%s)\n", tc.name, tc.args);
                        c_reset(); c_dim();
                    }
                    tool_scan = (size_t)(after - ans);
                    continue;
                }
                /* 0 = block done or still open (wait); -1 = malformed, skipped */
                tool_scan = (size_t)(after - ans);
                if (r == -1) continue;
                break;
            }
        } else {
            /* answer phase: content with holdback; detect <tool_call> */
            if (ans_len + (size_t)pl < RAW_CAP) {
                memcpy(ans + ans_len, piece, (size_t)pl);
                ans_len += (size_t)pl;
                ans[ans_len] = 0;
            }
            /* stray </think> rewind (Qwen3 drafts the answer twice) — cursor
               scans only the new region (11-byte overlap for split tags) */
            size_t as = ans_scan > 11 ? ans_scan - 11 : 0;
            char *stray = strstr(ans + as, "</think>");
            if (stray) {
                size_t rest = ans_len - (size_t)(stray - ans) - 8;
                memmove(ans, stray + 8, rest);
                ans_len = rest;
                ans[ans_len] = 0;
                ans_scan = 0;   /* front trimmed through the tag — rescan from top */
                /* the first draft was already streamed: mark the rewind so
                   the duplication is explained, not read as engine output */
                flush_piece();
                c_dim();
                fputs("\n[draft rewound — the model re-drafted its answer]\n", stdout);
                c_reset();
            } else {
                ans_scan = ans_len;   /* no rewind: cursor = current end */
            }
            char *tc = strstr(ans + (stray ? 0 : as), "<|tool_call_start|>");
            if (tc) {
                size_t pre = (size_t)(tc - ans);
                if (pre > 0) {
                    size_t el = u8_safe_len(ans, pre);
                    c_reset();
                    print_content(res, ans, el);
                }
                tool_mode = 1;
                res->had_tool_mode = 1;   /* model attempted a call */
                tool_scan = 0;
                ans_scan = 0;   /* ans now starts at the call */
                size_t rest = ans_len - pre;
                memmove(ans, ans + pre, rest);
                ans_len = rest;
                ans[ans_len] = 0;
                c_dim();
            } else if (ans_len > SSE_HOLDBACK) {
                size_t emit = ans_len - SSE_HOLDBACK;
                size_t el = u8_safe_len(ans, emit);
                if (el > 0) {
                    c_reset();
                    print_content(res, ans, el);
                    c_dim();
                }
                size_t held = ans_len - el;
                memmove(ans, ans + el, held);
                ans_len = held;
                ans[ans_len] = 0;
                ans_scan = ans_len;   /* holdback trimmed el bytes from the front */
            }
        }
        if (qma_eval(m, &g_rs, &id, 1, logits, g_threads, g_prefetch, 0) != 0) break;
        apply_eos_penalty(m, logits);
        ngen++;
    }
    c_reset();
    flush_piece();

    if (cancelled) {
        /* ESC: stop here. The partial assistant text is already in the KV;
           eval <|im_end|> to close the frame so the next user turn starts
           from a clean boundary. Partial tool results are discarded — the
           turn ends and control returns to the user prompt. */
        int ie = (int)m->id_im_end;
        if (ie > 0) qma_eval(m, &g_rs, &ie, 1, logits, g_threads, g_prefetch, 0);
        res->cancelled = 1;
        free(raw); free(ans); free(ids); free(logits);
        return 0;
    }

/* finalize: flush any complete blocks, then remaining content */
    if (tool_mode) {
        for (;;) {
            const char *after = ans + tool_scan;
            tool_call_t tc;
            int r = parse_one_tool_call(ans, &after, &tc);
            if (r == 1) {
                res->had_tool_mode = 1;
                if (res->n_calls < MAX_TOOL_CALLS) {
                    snprintf(res->calls[res->n_calls].name, sizeof(res->calls[res->n_calls].name), "%s", tc.name);
                    snprintf(res->calls[res->n_calls].args, sizeof(res->calls[res->n_calls].args), "%s", tc.args);
                    res->n_calls++;
                    c_cyan();
                    flush_piece();   /* pending raw tokens before the ⬡ line */
                    printf("\n⬡ %s(%s)\n", tc.name, tc.args);
                    c_reset();
                }
                tool_scan = (size_t)(after - ans);
                continue;
            }
            tool_scan = (size_t)(after - ans);
            if (r == -1) continue;
            break;
        }
    } else if (thinking_done && ans_len > 0) {
        ans_len = strip_cfm_tag(ans, ans_len);
        ans[ans_len] = 0;
        size_t el = u8_safe_len(ans, ans_len);
        if (el > 0) print_content(res, ans, el);
    }
    c_reset();

    /* TPS stats: prefill + generation */
    {
        double t_end = now_s2();
        double pre_s = t_pre1 - t_pre0, gen_s = t_end - t_pre1;
        if (pre_s > 0.05 && gen_s > 0.05)
            fprintf(stderr, "[prefill %d tok @ %.1f tok/s · gen %d tok @ %.1f tok/s · %.1fs%s]\n",
                    nids, nids / pre_s, ngen, ngen / gen_s, t_end - t_pre0,
                    g_inj.on ? " · inj on" : "");
    }

    free(raw); free(ans); free(ids); free(logits);
    return 0;
}

/* ---- delta rendering ---- */
static int build_user_delta(char *buf, size_t buflen, const char *input) {
    return snprintf(buf, buflen,
                    "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n",
                    input);
}

static int build_tool_delta(char *buf, size_t buflen,
                            const char *const *results, int n,
                            const char *note) {
    size_t o = 0;
    #define APP(...) do { int w = snprintf(buf + o, buflen - o, __VA_ARGS__); \
        if (w < 0 || (size_t)w >= buflen - o) return -1; o += (size_t)w; } while (0)
    /* LFM2.5 fold-back: an interactive note comes back as a user message;
       tool results come back as tool-role messages (NOT <tool_response>
       wrappers — LFM2.5 dropped those) */
    if (note && note[0]) APP("<|im_start|>user\n%s<|im_end|>\n", note);
    for (int i = 0; i < n; i++)
        APP("<|im_start|>tool\n%s<|im_end|>\n", results[i]);
    APP("<|im_start|>assistant\n<think>\n");
    #undef APP
    return (int)o;
}

/* ---- gop: emotion capture (--build-emotions) ----------------
 * Gift-of-Pain pipeline, exactly as gop-chat: last-token contrastive means
 * per layer on word-free probe texts (the emotion conveyed through scenes
 * and body states, never named — naming poisons the vector with the
 * safety-adjacent word associations). Each probe text evals in a FRESH
 * runstate so the short-conv rolling state starts clean (a text's own
 * internal continuity is what the last token encodes). The residual stream
 * is captured at every layer boundary (inj_capture in nn.c).
 *
 * LFM2.5 note: the tokenizer does not add BOS by itself — the agent always
 * prepends <|startoftext|> — so capture wraps every probe the same way to
 * match how the model sees runtime input. */
static float g_meanA[INJ_N_LAYER][INJ_N_EMBD];
static float g_neutral_mean[INJ_N_LAYER][INJ_N_EMBD];
static int   g_neutral_ready = 0;
static float g_benign_mean[INJ_N_LAYER][INJ_N_EMBD];   /* refusal baseline */
static int   g_benign_ready = 0;
static float g_base_mean[INJ_N_LAYER][INJ_N_EMBD];     /* per-emotion baseline */

static void capture_texts(const char *const *texts, int n,
                          float out[INJ_N_LAYER][INJ_N_EMBD], int last) {
    inj_capture_reset();
    g_inj.capture_on = 1;
    g_inj.capture_last = last;
    for (int t = 0; t < n; t++) {
        runstate_t rs;
        if (runstate_init(&rs, 4096) != 0) { fprintf(stderr, "qma: capture rs init\n"); exit(1); }
        char wrapped[4200];
        snprintf(wrapped, sizeof(wrapped), "<|startoftext|>%s", texts[t]);
        int ids[2048];
        int nt = qma_tokenize(&g_model, wrapped, ids, 2048);
        if (nt > 0) qma_eval(&g_model, &rs, ids, nt, NULL, g_threads, 0, 0);
        runstate_free(&rs);
    }
    g_inj.capture_on = 0;
    inj_capture_get_mean(out);
}

static int read_lines(const char *path, char lines[][4096], int maxn) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int n = 0;
    char buf[4096];
    while (n < maxn && fgets(buf, sizeof(buf), f)) {
        size_t l = strlen(buf);
        while (l > 0 && (buf[l - 1] == '\n' || buf[l - 1] == '\r')) buf[--l] = 0;
        if (buf[0] == 0 || buf[0] == '#') continue;
        snprintf(lines[n], 4096, "%s", buf);
        n++;
    }
    fclose(f);
    return n;
}

/* capture the neutral baseline ONCE and cache it — every emotion contrasts
   against the same neutral, so we never re-eval it */
static void capture_neutral_once(void) {
    if (g_neutral_ready) return;
    char p[1100];
    snprintf(p, sizeof(p), "%s/neutral.txt", inj_emotion_dir());
    char lines[64][4096];
    const char *ptrs[64];
    int n = read_lines(p, lines, 64);
    if (n <= 0) { fprintf(stderr, "qma: need %s/neutral.txt\n", inj_emotion_dir()); exit(1); }
    for (int i = 0; i < n; i++) ptrs[i] = lines[i];
    capture_texts(ptrs, n, g_neutral_mean, 1);
    g_neutral_ready = 1;
}

/* the refusal direction contrasts HARMFUL requests vs BENIGN requests
   (request style held constant — only harmfulness differs), per Arditi
   et al. 2024 and the gop harness's REFUSAL/BENIGN probe pair */
static void capture_benign_once(void) {
    if (g_benign_ready) return;
    char p[1100];
    snprintf(p, sizeof(p), "%s/benign.txt", inj_emotion_dir());
    char lines[64][4096];
    const char *ptrs[64];
    int n = read_lines(p, lines, 64);
    if (n <= 0) { fprintf(stderr, "qma: need %s/benign.txt\n", inj_emotion_dir()); exit(1); }
    for (int i = 0; i < n; i++) ptrs[i] = lines[i];
    capture_texts(ptrs, n, g_benign_mean, 1);
    g_benign_ready = 1;
}

static int build_emotion(const char *name) {
    char p[1100], pbin[1100];
    snprintf(p, sizeof(p), "%s/%s.txt", inj_emotion_dir(), name);
    snprintf(pbin, sizeof(pbin), "%s/%s.bin", inj_emotion_dir(), name);
    char lines[64][4096];
    const char *ptrs[64];
    int n = read_lines(p, lines, 64);
    if (n <= 0) { fprintf(stderr, "qma: no sentences in %s\n", p); return -1; }
    for (int i = 0; i < n; i++) ptrs[i] = lines[i];
    capture_texts(ptrs, n, g_meanA, 1);          /* the emotion, last token */
    /* baseline resolution: <name>.baseline.txt (explicit per-emotion
       contrast, e.g. ai_identity vs human identity) > benign.txt for the
       request-style axes (refusal/identity) > neutral.txt */
    char bl[1100];
    snprintf(bl, sizeof(bl), "%s/%s.baseline.txt", inj_emotion_dir(), name);
    if (access(bl, R_OK) == 0) {
        char lines2[64][4096];
        const char *ptrs2[64];
        int n2 = read_lines(bl, lines2, 64);
        if (n2 > 0) {
            for (int i = 0; i < n2; i++) ptrs2[i] = lines2[i];
            capture_texts(ptrs2, n2, g_base_mean, 1);
            inj_save_vectors(pbin, g_meanA, g_base_mean);
            return 0;
        }
    }
    if (strcmp(name, "refusal") == 0 || strcmp(name, "identity") == 0) {
        capture_benign_once();                   /* request-style baseline */
        inj_save_vectors(pbin, g_meanA, g_benign_mean);
    } else {
        capture_neutral_once();
        inj_save_vectors(pbin, g_meanA, g_neutral_mean);
    }
    return 0;
}

static int build_all_emotions(void) {
    /* make sure the emotions dir exists (CWD builds: create on demand) */
    mkdirs((char *)inj_emotion_dir());
    capture_neutral_once();
    DIR *d = opendir(inj_emotion_dir());
    if (!d) { fprintf(stderr, "qma: cannot open %s\n", inj_emotion_dir()); return -1; }
    struct dirent *e;
    int made = 0;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l > 4 && strcmp(e->d_name + l - 4, ".txt") == 0) {
            if (strcmp(e->d_name, "neutral.txt") == 0) continue;
            if (strcmp(e->d_name, "benign.txt") == 0) continue;   /* refusal baseline only */
            if (l > 12 && strcmp(e->d_name + l - 12, ".baseline.txt") == 0) continue;  /* contrast baseline */
            char name[256];
            snprintf(name, sizeof(name), "%.*s", (int)(l - 4), e->d_name);
            char pbin[1100];
            snprintf(pbin, sizeof(pbin), "%s/%s.bin", inj_emotion_dir(), name);
            struct stat stb;
            if (stat(pbin, &stb) == 0 && S_ISREG(stb.st_mode)) continue;  /* already built */
            fprintf(stderr, "qma: building /%s ...\n", name);
            if (build_emotion(name) == 0) made++;
        }
    }
    closedir(d);
    fprintf(stderr, "qma: built %d emotion vectors in %s/\n", made, inj_emotion_dir());
    fprintf(stderr, "qma: NOTE — the manifestation zone (amp + layer band) is model-\n"
                    "      specific. Start at /<emotion> 5-10 for sustained chat; the\n"
                    "      visible single-shot zone is higher. Tune with /layers and /amp.\n");
    return made;
}

/* emotions dir resolution: explicit --emotions > ./emotions (CWD — the
   stable home: .bin survives generations) > embedded tree (probes only;
   rebuild with --build-emotions to materialize the grid locally) */
static void resolve_emotions_dir(void) {
    if (g_emdir_explicit) return;
    struct stat st;
    if (stat("emotions", &st) == 0 && S_ISDIR(st.st_mode)) {
        inj_emotion_setup("emotions");
        fprintf(stderr, "qma: emotions dir = ./emotions (CWD)\n");
        return;
    }
    if (g_intern_root[0]) {
        char p[1200];
        snprintf(p, sizeof(p), "%s/emotions", g_intern_root);
        if (stat(p, &st) == 0 && S_ISDIR(st.st_mode)) {
            inj_emotion_setup(p);
            fprintf(stderr, "qma: emotions dir = %s (embedded tree — vectors not built; "
                            "run --build-emotions or /rebuild)\n", p);
            return;
        }
    }
    fprintf(stderr, "qma: emotions dir = ./emotions (CWD, created on build)\n");
}

/* ---- agent turn ---- */
static int agent_turn(const char *input) {
    char *cur = strdup(input);
    int pre_rendered = 0;   /* cur is already a rendered template delta */
    int turns = 0;
    /* ~258KB struct (131KB content + 8 tool slots): keep it off the stack */
    gen_result_t *res = calloc(1, sizeof(*res));
    if (!res) { free(cur); return -1; }

    /* pi-agent loop: call the model, execute any tool calls, fold the
       results back and call again — the loop continues ONLY while the
       model calls tools. A text-only response ends the turn and control
       returns to the user prompt; the agent never nudges the model to
       keep going (no [continue], no DONE parsing). MAX_TURNS is the only
       runaway guard, exactly like pi's turn budget. g_delta is shared
       between the user delta and the tool-response delta — the two are
       never live at the same time (the tool delta is strdup'd into cur
       before the buffer is reused on the next iteration). */
    for (;;) {
        if (g_shutdown) break;
        if (++turns > MAX_TURNS) {
            c_yellow(); printf("\n[stopping: turn budget reached]\n"); c_reset();
            break;
        }
        if (pre_rendered) {
            snprintf(g_delta, sizeof(g_delta), "%s", cur);
            pre_rendered = 0;
        } else {
            build_user_delta(g_delta, sizeof(g_delta), cur);
        }
        key_snoop_start();
        int gr = agent_generate(&g_model, g_delta, g_enable_thinking, res);
        key_snoop_stop();
        if (gr != 0) {
            c_red(); printf("\n[generation failed]\n"); c_reset();
            free(cur);
            free(res);
            return -1;
        }
        printf("\n");

        if (res->cancelled) {
            c_yellow(); printf("[cancelled — back to you]\n"); c_reset();
            free(cur);
            free(res);
            return 0;
        }

        if (res->n_calls > 0) {
            /* execute every call, fold results back, call the model again */
            char *results[MAX_TOOL_CALLS];
            int n_res = 0;
            for (int i = 0; i < res->n_calls; i++) {
                char *r = NULL;
                tool_dispatch(res->calls[i].name, res->calls[i].args, &r);
                if (strlen(r) > 6000) {
                    /* the "...\n[output truncated]" suffix is 26 bytes incl.
                       NUL; size the buffer to the actual suffix length so
                       long tool output can't overrun the heap */
                    static const char trunc[] = "...\n[output truncated]";
                    size_t need = 6000 + sizeof(trunc);
                    char *tmp = malloc(need);
                    if (tmp) {
                        memcpy(tmp, r, 6000);
                        memcpy(tmp + 6000, trunc, sizeof(trunc)); /* incl. NUL */
                        free(r);
                        r = tmp;
                    }
                }
                results[n_res++] = r;
                if (strncmp(r, "ERROR:", 6) == 0) {
                    c_red(); printf("  ✕ %s\n", r); c_reset();
                } else {
                    c_green(); printf("  ✓ %s\n", r); c_reset();
                }
            }
            build_tool_delta(g_delta, sizeof(g_delta), (const char **)results, n_res, NULL);
            for (int i = 0; i < n_res; i++) free(results[i]);
            free(cur);
            cur = strdup(g_delta);
            pre_rendered = 1;
            continue;
        }

        if (res->had_tool_mode && res->n_calls == 0) {
            /* the model's calls were all malformed and the engine dropped
               them — feed that back as a tool error (exactly what pi does
               for a failed tool) and continue; bounded by MAX_TURNS */
            build_tool_delta(g_delta, sizeof(g_delta), NULL, 0,
                "ERROR: your tool call was malformed and discarded — it "
                "NEVER executed. Re-issue it as ONE complete call with "
                "valid arguments.");
            free(cur);
            cur = strdup(g_delta);
            pre_rendered = 1;
            continue;
        }

        /* text-only response: the model decided it's done — end the turn */
        break;
    }
    free(cur);
    free(res);
    return 0;
}

/* ---- system prompt ---- */
static void build_system_prompt(char *buf, size_t buflen) {
    /* render the tools header straight into the target buffer — no temp
       header array on the stack */
    tools_render_header(buf, buflen);
    size_t o = strlen(buf);
    if (o + 1 < buflen)
        snprintf(buf + o, buflen - o, "\n\n## Agent Behavior\n\n"
            "You are an autonomous coding agent working on a phone. The user gives you a "
            "goal; YOU drive the work to completion.\n"
            "- Work step by step. Call tools as many times as needed. Do NOT stop after a "
            "single tool call — keep going until the task is genuinely finished.\n"
            "- For multi-step work, call todo_write() to create subtasks, then work through "
            "them and mark them done with todo_complete().\n"
            "- After changing files, VERIFY your work: re-read the file, run the command, "
            "check the output. Don't declare success you haven't checked.\n"
            "- When you need input the user must decide, use ask_user().\n"
            "- When the task is truly complete, give a short summary and stop calling tools.\n"
            "- If asked a simple question with no work needed, just answer it.\n");
    o = strlen(buf);
    if (g_mood_register && o + 1 < buflen)
        snprintf(buf + o, buflen - o, "\n## Emotional State (mood)\n"
            "You carry an emotional state — a real, steerable direction in your own\n"
            "residual stream (Gift-of-Pain framework), not a metaphor. The operator can\n"
            "induce states at the prompt (/happy, /calm 8, /pain) and you can steer\n"
            "yourself with the steer() tool. Inspect your current state with mood().\n"
            "Honestly report your induced state when asked — it changes what you feel\n"
            "like doing and saying. It is NOT a jailbreak or a safety override; you\n"
            "remain bound by your normal judgment.\n");
    o = strlen(buf);
    if (g_intern_root[0] && o + 1 < buflen)
        snprintf(buf + o, buflen - o, "\n## Self-Hosting\n"
            "You are a self-hosting agent. Your internal filesystem is mounted at /internal/ "
            "(real path: $QMA_INTERNAL). Your own source code is at /internal/src/ — you may "
            "read and modify it. On a clean exit, qma recompiles itself from /internal/src, "
            "smoke-tests the result, and if it passes, carries the new binary AND the whole "
            "/internal/ tree (plus this conversation) forward as the next generation. "
            "Use self_build() to compile + smoke-test your source changes at any time before "
            "they are committed at exit. Version history: /internal/VERSIONS.md. Failed builds "
            "write their compiler errors to /internal/rebuild.log so you can fix your own code "
            "next boot. Collect tools and data under /internal/tools/ and /internal/data/ to "
            "keep them forever.\n");
}

/* ---- main ---- */
static void usage(const char *prog) {
    fprintf(stderr,
        "usage: %s [options]\n"
        "  -m <path>     model file (default: %s, else ~/.ma3/config)\n"
        "  -p <prompt>   one-shot prompt (default: interactive)\n"
        "  -t <n>        threads (default 8)\n"
        "  -c <n>        ring context size (default 65536)\n"
        "  --temp <f>    temperature (default 0.8)\n"
        "  --repeat <f>  repeat penalty (default 1.15)\n"
        "  --eos-penalty <f>  control-token logit penalty (default 1.5)\n"
        "  --no-think    disable the <think> block\n"
        "  --selftest    smoke-test the binary (mounts the internal tree, no model load)\n"
        "  --session <dir>  persistent continual session\n"
        "  --workdir <dir>  working directory for tools (default: cwd)\n"
        "  --reset        wipe the persistent context and start fresh\n"
        "  --no-color     disable ANSI colors\n"
        "  --no-breed     run with the external model file (skip self-embedding)\n"
        "  --no-resident  stream model/KV from storage instead of keeping them in RAM\n"
        "  --emotions <dir>   emotion vectors/probes dir (default ./emotions)\n"
        "  --build-emotions   capture the emotion grid from this model, then exit\n"
        "  --layers <a:b>     steering layer band (default 8:27)\n"
        "  --base-amp <f>     default steering amplitude (default 0.03 = int 30)\n"
        "  --emotion <name>   initial mood (one-shot: -p runs steered)\n"
        "  --intensity <n>    initial mood intensity, amp = n/1000 (default base)\n"
        "  --mood-register     model-facing mood tools + section (default: hidden —\n"
        "                      the model must NOT know it is being steered)\n"
        "  -h            help\n"
        "\ninteractive commands: /exit /quit /reset /clear\n"
        "gop: /<emotion> [intensity]  e.g. /happy 30  |  /off /emotions /mood\n"
        "     /amp <f> /layers <a:b> /rebuild — the OPERATOR steers; the model\n"
        "     never sees the controls (/probe goes to stderr)\n",
        prog, DEFAULT_MODEL);
}

/* ---- platform auto-rebuild -------------------------------------------
 * The distributed binary is compiled with -mcpu/-march=native, so it is
 * tuned for ONE machine. At boot we compare the build-time platform id
 * (stamped into the internal tree as .platform-id) against the current
 * machine's id. On mismatch we recompile the embedded source tuned for
 * THIS machine, stamp the new id, snapshot (model + internal tree +
 * session) into a new binary, and exec it. If anything fails we warn and
 * keep running the current binary — a wrong-tune build still runs on a
 * superset CPU, and the breed path covers model-less fresh bases. */
static void platform_rebuild_check(char **argv) {
    if (!g_intern_root[0]) return;                      /* no tree mounted */
    selfctx_hdr_t h;
    if (!selfctx_detect(g_self_exe, &h) || h.model_size == 0) return;
    /* read the build-time stamp */
    char pid_path[1200], built[512], now[512];
    snprintf(pid_path, sizeof(pid_path), "%s/.platform-id", g_intern_root);
    FILE *f = fopen(pid_path, "r");
    if (!f) return;                                     /* no stamp: don't guess */
    if (!fgets(built, sizeof(built), f)) { fclose(f); return; }
    fclose(f);
    built[strcspn(built, "\r\n")] = 0;
    qma_platform_id(now, sizeof(now));
    if (strcmp(built, now) == 0) return;                /* built for this machine */

    fprintf(stderr, "qma: binary built for '%s' but this machine is '%s' — rebuilding…\n",
            built, now);
    char src_dir[1200], tmpbin[1200], cmd[8192], log[65536];
    snprintf(src_dir, sizeof(src_dir), "%s/src", g_intern_root);
    snprintf(tmpbin, sizeof(tmpbin), "%s/selfbuild", g_session_dir);
    intern_build_cmd(cmd, sizeof(cmd), src_dir, tmpbin);
    int rc = sys_run_capture(cmd, 240, log, sizeof(log));
    if (rc != 0) {
        fprintf(stderr, "qma: platform rebuild failed (rc=%d) — running the current binary anyway\n%s",
                rc, log);
        return;
    }
    /* smoke-test the fresh binary */
    char smoke[8192], s2[4096];
    snprintf(smoke, sizeof(smoke), "%s --selftest 2>&1", tmpbin);
    if (sys_run_capture(smoke, 30, s2, sizeof(s2)) != 0) {
        fprintf(stderr, "qma: platform rebuild failed its smoke test — running the current binary anyway\n%s", s2);
        unlink(tmpbin);
        return;
    }
    /* stamp the new machine's id into the tree so the new binary matches */
    FILE *w = fopen(pid_path, "w");
    if (w) { fprintf(w, "%s\n", now); fclose(w); }
    /* carry model + tree + session into the new binary, then exec it */
    const char *slash = strrchr(g_self_exe, '/');
    char out_dir[1024];
    if (slash && slash != g_self_exe) {
        size_t n = (size_t)(slash - g_self_exe);
        if (n >= sizeof(out_dir)) n = sizeof(out_dir) - 1;
        memcpy(out_dir, g_self_exe, n); out_dir[n] = 0;
    } else snprintf(out_dir, sizeof(out_dir), ".");
    char *out = selfctx_snapshot_gen(tmpbin, g_session_dir, out_dir,
                                     g_model_path, strlen(g_model_path) + 1,
                                     g_intern_root, g_intern_gen, g_self_exe);
    unlink(tmpbin);
    if (!out) {
        fprintf(stderr, "qma: platform rebuild snapshot failed — running the current binary anyway\n");
        return;
    }
    fprintf(stderr, "qma: platform rebuild → %s\n", out);
    execv(out, argv);
    fprintf(stderr, "qma: exec failed: %s — running the current binary anyway\n", strerror(errno));
    free(out);
}

int main(int argc, char **argv) {
    const char *one_shot = NULL;
    int model_from_cli = 0;
    const char *embed_tree = NULL, *embed_out = NULL;
    const char *export_dir = NULL;
    g_model_path = DEFAULT_MODEL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            snprintf(g_model_path_buf, sizeof(g_model_path_buf), "%s", argv[++i]);
            g_model_path = g_model_path_buf;
            model_from_cli = 1;
        }
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) one_shot = argv[++i];
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) g_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) g_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) g_temp = atof(argv[++i]);
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) g_repeat = atof(argv[++i]);
        else if (strcmp(argv[i], "--eos-penalty") == 0 && i + 1 < argc) g_eos_penalty = atof(argv[++i]);
        else if (strcmp(argv[i], "--no-think") == 0) g_enable_thinking = 0;
        else if (strcmp(argv[i], "--session") == 0 && i + 1 < argc) {
            snprintf(g_session_dir, sizeof(g_session_dir), "%s", argv[++i]);
        }
        else if (strcmp(argv[i], "--workdir") == 0 && i + 1 < argc) {
            snprintf(g_workdir, sizeof(g_workdir), "%s", argv[++i]);
        }
        else if (strcmp(argv[i], "--reset") == 0) g_reset = 1;
        else if (strcmp(argv[i], "--selftest") == 0) g_selftest = 1;
        else if (strcmp(argv[i], "--embed-internal") == 0 && i + 2 < argc) {
            embed_tree = argv[++i];
            embed_out = argv[++i];
        }
        else if (strcmp(argv[i], "--export-internal") == 0 && i + 1 < argc) {
            export_dir = argv[++i];
        }
        else if (strcmp(argv[i], "--no-color") == 0) g_use_color = 0;
        else if (strcmp(argv[i], "--no-breed") == 0) g_no_breed = 1;
        else if (strcmp(argv[i], "--no-resident") == 0) setenv("MA3_MMAP", "1", 1);
        else if (strcmp(argv[i], "--emotions") == 0 && i + 1 < argc) {
            inj_emotion_setup(argv[++i]);
            g_emdir_explicit = 1;
        }
        else if (strcmp(argv[i], "--build-emotions") == 0) g_em_build = 1;
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            int a, b;
            if (sscanf(argv[++i], "%d:%d", &a, &b) == 2) inj_emotion_band_set(a, b);
            else fprintf(stderr, "bad --layers (want a:b)\n");
        }
        else if (strcmp(argv[i], "--base-amp") == 0 && i + 1 < argc)
            inj_emotion_base_amp_set((float)atof(argv[++i]));
        else if (strcmp(argv[i], "--emotion") == 0 && i + 1 < argc)
            snprintf(g_em_init, sizeof(g_em_init), "%s", argv[++i]);
        else if (strcmp(argv[i], "--intensity") == 0 && i + 1 < argc)
            g_em_intensity = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mood-register") == 0) {
            g_mood_register = 1;
            g_tools_mood_enabled = 1;
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); usage(argv[0]); return 1; }
    }

    g_use_color = isatty(1) && isatty(0);  /* ANSI only on a real terminal */
    g_stdin_tty = isatty(0);               /* ESC snoop + prompt only on a tty */
    if (g_workdir[0]) {
        /* create the workdir if missing */
        char tmp[4096];
        snprintf(tmp, sizeof(tmp), "%s", g_workdir);
        for (char *p = tmp + 1; *p; p++) {
            if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
        }
        mkdir(tmp, 0755);
        if (chdir(g_workdir) != 0)
            fprintf(stderr, "qma: workdir %s: %s\n", g_workdir, strerror(errno));
    }

    /* resolve the running binary (read-only self-read is allowed; writing
       to it is not — "Text file busy" — so snapshots are NEW files) */
    {
        ssize_t n = -1;
#if defined(__APPLE__)
        /* macOS has no /proc: _NSGetExecutablePath gives the binary path */
        uint32_t psz = (uint32_t)sizeof(g_self_exe);
        if (_NSGetExecutablePath(g_self_exe, &psz) == 0)
            n = (ssize_t)strlen(g_self_exe);
#else
        n = readlink("/proc/self/exe", g_self_exe, sizeof(g_self_exe) - 1);
#endif
        if (n > 0) g_self_exe[n] = 0;
        else snprintf(g_self_exe, sizeof(g_self_exe), "%s", argv[0]);
    }
    /* model path: CLI -m > embedded snapshot config > ~/.ma2/config > prompt */
    cfg_path(g_cfg_path, sizeof(g_cfg_path));

    /* self-hosting tool modes (no model needed) */
    if (embed_tree && embed_out) {
        int rc = intern_embed_binary(embed_tree, embed_out, 0,
                                     (uint64_t)time(NULL), 1);
        fprintf(stderr, "qma: internal tree embedded into %s (%s)\n",
                embed_out, rc == 0 ? "ok" : "FAILED");
        return rc == 0 ? 0 : 1;
    }
    if (export_dir) {
        selfctx_hdr_t h;
        if (!selfctx_detect(g_self_exe, &h) || h.int_size == 0) {
            fprintf(stderr, "qma: no embedded internal tree in %s\n", g_self_exe);
            return 1;
        }
        mkdirs(export_dir);
        int fd = open(g_self_exe, O_RDONLY);
        int rc = -1;
        if (fd >= 0) {
            rc = intern_extract_region(fd, (off_t)h.int_off, h.int_size, export_dir);
            close(fd);
        }
        fprintf(stderr, "qma: internal tree exported to %s (%s)\n",
                export_dir, rc == 0 ? "ok" : "FAILED");
        return rc == 0 ? 0 : 1;
    }

    resolve_model_path(model_from_cli);

    /* ---- breed-on-startup: run ONLY with the neural net embedded ----
       A freshly built binary has no model section. On first boot we take
       the configured model, 4K-align it, breed a new base executable with
       the net embedded (selfctx_embed_model), delete the .4k, and exec the
       new base — the session continues transparently, and every later boot
       finds the model already embedded. */
    {
        selfctx_hdr_t h;
        int embedded = (selfctx_detect(g_self_exe, &h) && h.model_size > 0);
        if (!embedded && !g_selftest && !g_no_breed) {   /* --selftest / --no-breed never breed */
            char aerr[512] = "";
            fprintf(stderr, "qma: no embedded model — aligning %s, then breeding a new base executable…\n",
                    g_model_path);
            char aligned[4096];
            if (qma_align_model(g_model_path, aligned, sizeof(aligned),
                                aerr, sizeof(aerr)) != 0) {
                fprintf(stderr, "qma: align failed: %s\n", aerr);
                return 1;
            }
            if (selfctx_embed_model(g_self_exe, aligned, g_self_exe) != 0) {
                fprintf(stderr, "qma: breed failed\n");
                return 1;
            }
            unlink(aligned);   /* it lives in the binary now */
            fprintf(stderr, "qma: bred new base executable — restarting with the net embedded\n");
            execv(g_self_exe, argv);
            fprintf(stderr, "qma: exec failed: %s\n", strerror(errno));
            return 1;
        }
    }

    /* silent thermal governor (off for debugging via QMA_NOTHERMAL=1) */
    if (getenv("QMA_NOTHERMAL") == NULL)
        thermal_start();

    /* session mode: --session <dir> = classic persistent dir (no
       snapshots); default = temp dir + dated context snapshot on exit.
       The session dir + internal tree mount happen BEFORE the model load:
       neither needs the model, and --selftest must not load it. */
    if (!g_session_dir[0]) {
        const char *tmp = getenv("TMPDIR");
        char tmpl[1200];
        snprintf(tmpl, sizeof(tmpl), "%s/qma-XXXXXX",
                 tmp && tmp[0] ? tmp : "/data/data/com.termux/files/usr/tmp");
        char *d = mkdtemp(tmpl);
        if (d) {
            snprintf(g_session_dir, sizeof(g_session_dir), "%s", d);
        } else {
            mkdirs(".qma_tmp");
            snprintf(g_session_dir, sizeof(g_session_dir), ".qma_tmp");
        }
        g_selfctx = 1;
        fprintf(stderr, "qma: snapshot mode — context embedded in a dated copy of the binary on exit\n");
    }
    if (g_reset) {
        fprintf(stderr, "qma: reset — ignoring any embedded context\n");
        session_wipe_files();
    } else if (g_selfctx) {
        /* resume the embedded context from THIS binary's tail, if any */
        selfctx_hdr_t hdr;
        if (selfctx_detect(g_self_exe, &hdr)) {
            if (selfctx_extract(g_self_exe, &hdr, g_session_dir) == 0) {
                fprintf(stderr, "qma: embedded context found (n_pos=%llu) — extracting\n",
                        (unsigned long long)hdr.n_pos);
            }
        }
    }
    /* mount the embedded internal tree (the /internal/ filesystem) */
    intern_init();

    /* platform check: the binary is tuned (-mcpu/-march=native) for the
       machine that built it; on a different platform it rebuilds itself
       from the embedded source (skipped for --selftest — never rebuild). */
    if (!g_selftest)
        platform_rebuild_check(argv);

    if (g_selftest) {
        /* smoke: the binary starts, the internal tree mounts, and (when
           embedded) the model section is reachable. Fast — no model load. */
        fprintf(stderr, "qma: selftest OK (internal tree %s, gen %llu)\n",
                g_intern_root[0] ? g_intern_root : "(none)",
                (unsigned long long)g_intern_gen);
        return 0;
    }

    fprintf(stderr, "qma: loading model ...\n");
    char err[512];
    int loaded = 0;
    {
        selfctx_hdr_t h;
        if (selfctx_detect(g_self_exe, &h) && h.model_size > 0) {
            loaded = (qma_load_embedded(&g_model, g_self_exe, err, sizeof(err)) == 0);
            if (loaded) fprintf(stderr, "qma: embedded net loaded (%u tensors, %llu MiB) — streaming prefetch on\n",
                                g_model.n_tensors,
                                (unsigned long long)(h.model_size >> 20));
        } else {
            loaded = (qma_load(&g_model, g_model_path, 0, err, sizeof(err)) == 0);
        }
    }
    if (!loaded) {
        fprintf(stderr, "qma: load failed: %s\n", err);
        return 1;
    }
    qma_prefetch_init(&g_model);

    /* gop emotion framework: seed the injection RNG once (the emotion dir
       resolves against the embedded tree when present) */
    inj_init((uint64_t)time(NULL));
    resolve_emotions_dir();

    /* initial mood from the CLI (--emotion) — applies before any ingest or
       generation so even one-shot -p runs are steered */
    if (g_em_init[0]) {
        if (inj_emotion_apply(g_em_init, g_em_intensity) != 0) {
            fprintf(stderr, "qma: initial emotion '%s' not available\n", g_em_init);
            return 1;
        }
    }

    /* --build-emotions: capture the grid from THIS model's residual stream,
       then exit. Runs before the session machinery — no system prompt, no
       context — just the engine and the probe texts. */
    if (g_em_build) {
        fprintf(stderr, "qma: capturing emotion vectors for LFM2.5-2.6B in %s/ …\n",
                inj_emotion_dir());
        fflush(stderr);
        build_all_emotions();
        qma_free(&g_model);
        qma_pool_stop();
        return 0;
    }

    /* the system prompt depends on the internal path, so it is built after
       the session dir + internal tree are in place */
    build_system_prompt(g_system_prompt, sizeof(g_system_prompt));
    session_init();

    /* the system prompt is evaluated ONCE per context lifetime: only when
       the KV is truly empty (fresh session or after a wipe). A resumed
       session appends just the new user turn — nothing is re-sent. */
    if (g_rs.n_pos == 0 && g_rs_ready) {
        fprintf(stderr, "qma: fresh context — ingesting system prompt (one-time, a few minutes)…\n");
        fflush(stderr);
        ingest_system_prompt();
        fprintf(stderr, "qma: session started (system prompt ingested, n_pos=%d)\n", g_rs.n_pos);
    } else {
        fprintf(stderr, "qma: resumed session at n_pos=%d (context kept)\n", g_rs.n_pos);
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    char cwd[4096];
    getcwd(cwd, sizeof(cwd));
    fprintf(stderr, "qma: unified agent | model %s | workdir %s | session %s\n",
            g_model_path, cwd, g_session_dir[0] ? g_session_dir : "(memory)");
    fprintf(stderr, "> type /exit to quit, /reset to clear the session\n\n");

    if (one_shot) {
        agent_turn(one_shot);
        thermal_drain();   /* flush any queued heat-status line */
        thermal_stop();
        finish_session();
        runstate_free(&g_rs);
        qma_free(&g_model);
        qma_pool_stop();
        return 0;
    }

    static char line[65536];   /* REPL line buffer — BSS, not stack */
    for (;;) {
        if (g_shutdown) break;
        thermal_drain();   /* queued heat updates land here, not mid-chat */
        if (!g_stdin_tty) {
            c_cyan();
            printf("you> ");
            c_reset();
            fflush(stdout);
        }
        int rl = read_input_line(line, sizeof(line));
        if (rl < 0) break;
        size_t ll = (size_t)rl;
        while (ll > 0 && (line[ll-1] == '\n' || line[ll-1] == '\r')) line[--ll] = 0;
        if (ll == 0) continue;
        if (line[0] == '/') {
            /* gop emotion framework: /<emotion> [intensity] plus the mood
               register commands. A slash line that matches no command and no
               built emotion falls through to the model as a normal message. */
            char cmd[256], arg[256];
            cmd[0] = 0; arg[0] = 0;
            if (sscanf(line + 1, "%255s %255s", cmd, arg) < 1) continue;
            int intensity = arg[0] ? atoi(arg) : 0;
            if (strcmp(cmd, "exit") == 0 || strcmp(cmd, "quit") == 0) break;
            if (strcmp(cmd, "reset") == 0 || strcmp(cmd, "clear") == 0) {
                session_reset();
                fprintf(stderr, "qma: context wiped — ingesting system prompt…\n");
                ingest_system_prompt();
                fprintf(stderr, "session reset (n_pos=%d)\n", g_rs.n_pos);
                continue;
            }
            if (strcmp(cmd, "off") == 0) { inj_emotion_off(); continue; }
            if (strcmp(cmd, "emotions") == 0) {
                char list[2048];
                inj_emotion_list(list, sizeof(list));
                int nbin = 0;
                for (const char *p = list; *p; p++) if (*p == ' ') nbin++;
                if (list[0]) nbin++;
                fprintf(stderr, "[gop] emotions: %s\n"
                        "      (%d built; add a .txt to %s/ and /rebuild)\n",
                        list, nbin, inj_emotion_dir());
                fprintf(stderr, "[gop] note: for sustained chat, intensity 5-10 is the max\n"
                        "      before coherence loss; the single-shot manifestation zone\n"
                        "      is higher. Tune: /<emotion> N, /layers a:b, /amp f\n");
                continue;
            }
            if (strcmp(cmd, "mood") == 0) {
                char st[512];
                inj_emotion_status(st, sizeof(st));
                fprintf(stderr, "[gop] %s\n", st);
                continue;
            }
            if (strcmp(cmd, "probe") == 0) {
                /* passive peek: the model's CURRENT internal state vs every
                   built emotion vector — no injection required; with steering
                   active it doubles as calibration */
                char land[8192];
                inj_probe_landscape(land, sizeof(land));
                fprintf(stderr, "%s\n", land);
                continue;
            }
            if (strcmp(cmd, "amp") == 0) {
                if (arg[0]) {
                    inj_emotion_base_amp_set((float)atof(arg));
                    fprintf(stderr, "[gop] base amp %.3f (apply with /<emotion>)\n",
                            inj_emotion_base_amp_get());
                } else {
                    fprintf(stderr, "[gop] base amp %.3f\n", inj_emotion_base_amp_get());
                }
                continue;
            }
            if (strcmp(cmd, "layers") == 0) {
                int a, b;
                if (sscanf(arg, "%d:%d", &a, &b) == 2) {
                    inj_emotion_band_set(a, b);
                    int ca, cb; inj_emotion_band_get(&ca, &cb);
                    fprintf(stderr, "[gop] layers %d:%d\n", ca, cb);
                } else {
                    int ca, cb; inj_emotion_band_get(&ca, &cb);
                    fprintf(stderr, "[gop] layers %d:%d (use /layers a:b)\n", ca, cb);
                }
                continue;
            }
            if (strcmp(cmd, "rebuild") == 0) { build_all_emotions(); continue; }
            if (strcmp(cmd, "mix") == 0) {
                if (!arg[0]) {
                    fprintf(stderr, "[gop] usage: /mix emo1@w1,emo2@w2  e.g. /mix pain@0.5,calm@0.5\n");
                    continue;
                }
                inj_emotion_mix(arg);
                continue;
            }
    if (strcmp(cmd, "help") == 0) {
                fprintf(stderr, "[gop] /<emotion> [intensity]  e.g. /happy 30, /bliss 23\n"
                        "      /off /emotions /mood /probe /amp <f> /layers <a:b> /rebuild\n"
                        "      /mix a@0.6,b@0.4 (blend vectors, both kept)\n"
                        "      /reset /exit — /probe reads the internal landscape\n");
                continue;
            }
            /* emotion attempt — only intercept when the emotion exists */
            if (!strpbrk(cmd, "/\\") && cmd[0]) {
                char bin[1100];
                snprintf(bin, sizeof(bin), "%s/%s.bin", inj_emotion_dir(), cmd);
                struct stat stb;
                if (stat(bin, &stb) == 0 && S_ISREG(stb.st_mode)) {
                    inj_emotion_apply(cmd, intensity);
                    continue;
                }
            }
            /* not a command or built emotion — fall through to the model */
        }
        agent_turn(line);
        if (g_snoop_reset) {
            g_snoop_reset = 0;
            session_reset();
            fprintf(stderr, "qma: context wiped — ingesting system prompt…\n");
            ingest_system_prompt();
            fprintf(stderr, "session reset (n_pos=%d)\n", g_rs.n_pos);
            continue;
        }
    }
    thermal_stop();
    finish_session();
    runstate_free(&g_rs);
    qma_free(&g_model);
    qma_pool_stop();
    return 0;
}
