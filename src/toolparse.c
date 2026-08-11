/* toolparse.c — LFM2.5 pythonic tool-call parser.
 *
 * The model emits its tool calls as a Python list of function calls inside
 * sentinel tokens:
 *
 *   <|tool_call_start|>[get_weather(location="Paris", units='metric'),
 *                       search(query="news")]<|tool_call_end|>
 *
 * The inner text is a Python expression (vLLM parses it with ast.parse);
 * values are Python literals ('single'/"double" quoted strings with
 * escapes, numbers, True/False/None, lists, dicts). Call names may be
 * dotted (a.b.c(...)). We convert each call into a JSON arguments object
 * (tools.c consumes args via json_parse).
 *
 * Echo quirk (vLLM _strip_echo): LFM2.5 frequently re-emits the call body
 * after <|tool_call_end|>, capped by a second <|tool_call_end|>. Everything
 * through the last orphan end token is model garbage, not content.
 *
 * No grammar masking: the model is reliable at its own format (per the
 * ma3 scope decision — mask_tool_grammar is a no-op).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "qma.h"
#include "json.h"
#include "toolparse.h"

#define MAX_TOOL_ARGS 64

#define TS "<|tool_call_start|>"
#define TE "<|tool_call_end|>"

/* ---------------- small helpers ---------------- */

static int is_ident_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

/* length of s[0..len) that forms complete UTF-8 characters */
size_t u8_safe_len(const char *s, size_t len) {
    size_t i = 0, last = 0;
    while (i < len) {
        unsigned char c = (unsigned char)s[i];
        int cl = c < 0x80 ? 1 : (c < 0xE0 ? 2 : (c < 0xF0 ? 3 : 4));
        if (i + cl > len) break;
        i += cl;
        last = i;
    }
    return last;
}

/* grammar masking is intentionally a no-op for LFM2.5 */
void mask_tool_grammar(const qma_t *m, float *logits, const char *ans, size_t ans_len) {
    (void)m; (void)logits; (void)ans; (void)ans_len;
}

/* ---------------- Python literal -> JSON ---------------- */

/* Parse a Python literal starting at *pp; write its JSON form into the
 * output cursor *op (bounded by oe). Advances *pp and *op past the value.
 * Strings handle escapes; lists/dicts recurse. Returns 0 or -1. */
static int py_literal_to_json(const char **pp, char **op, char *oe) {
    const char *p = skip_ws(*pp);
    char *o = *op;

#define EMIT(c) do { if (o + 1 >= oe) return -1; *o++ = (c); } while (0)
#define EMITS(s) do { const char *_s = (s); while (*_s) { if (o + 1 >= oe) return -1; *o++ = *_s++; } } while (0)

    if (*p == '\'' || *p == '"') {
        char q = *p++;
        EMIT('"');
        while (*p && *p != q) {
            if (*p == '\\') {
                p++;
                char c = *p;
                switch (c) {
                    case 'n': EMITS("\\n"); break;
                    case 't': EMITS("\\t"); break;
                    case 'r': EMITS("\\r"); break;
                    case '\\': EMITS("\\\\"); break;
                    case '\'': EMIT('\''); break;   /* JSON has no \' escape: a raw ' is valid in a "-quoted string */
                    case '"': EMITS("\\\""); break;
                    case 'u': {
                        if (isxdigit((unsigned char)p[1]) && isxdigit((unsigned char)p[2]) &&
                            isxdigit((unsigned char)p[3]) && isxdigit((unsigned char)p[4])) {
                            EMITS("\\u");
                            EMIT(p[1]); EMIT(p[2]); EMIT(p[3]); EMIT(p[4]);
                            p += 4;
                        } else return -1;
                        break;
                    }
                    default: return -1;
                }
                p++;
            } else {
                switch (*p) {
                    case '"': EMITS("\\\""); p++; break;
                    case '\\': EMITS("\\\\"); p++; break;
                    case '\n': EMITS("\\n"); p++; break;
                    case '\r': EMITS("\\r"); p++; break;
                    case '\t': EMITS("\\t"); p++; break;
                    default: EMIT(*p++);
                }
            }
        }
        if (*p != q) return -1;
        p++;
        EMIT('"');
    } else if (*p == '[') {
        p++;
        EMIT('[');
        int first = 1;
        for (;;) {
            p = skip_ws(p);
            if (*p == ']') { p++; break; }
            if (!first) {
                if (*p != ',') return -1;
                p = skip_ws(p + 1);
                if (*p == ']') { p++; break; }
                EMIT(',');
            }
            if (py_literal_to_json(&p, &o, oe) != 0) return -1;
            first = 0;
        }
        EMIT(']');
    } else if (*p == '{') {
        /* dict: {k: v, ...} — keys are identifiers or strings */
        p++;
        EMIT('{');
        int first = 1;
        for (;;) {
            p = skip_ws(p);
            if (*p == '}') { p++; break; }
            if (!first) {
                if (*p != ',') return -1;
                p = skip_ws(p + 1);
                if (*p == '}') { p++; break; }
            }
            if (!first) EMIT(',');
            /* key */
            if (*p == '\'' || *p == '"') {
                if (py_literal_to_json(&p, &o, oe) != 0) return -1;
            } else if (is_ident_char(*p)) {
                const char *ks = p;
                while (is_ident_char(*p)) p++;
                EMIT('"');
                for (const char *k = ks; k < p; k++) EMIT(*k);
                EMIT('"');
            } else return -1;
            p = skip_ws(p);
            if (*p != ':') return -1;
            p++;
            EMIT(':');
            if (py_literal_to_json(&p, &o, oe) != 0) return -1;
            first = 0;
        }
        EMIT('}');
    } else if (*p == '-' || isdigit((unsigned char)*p)) {
        const char *ns = p;
        if (*p == '-') p++;
        while (isdigit((unsigned char)*p)) p++;
        if (*p == '.') { p++; while (isdigit((unsigned char)*p)) p++; }
        if (*p == 'e' || *p == 'E') {
            p++;
            if (*p == '+' || *p == '-') p++;
            while (isdigit((unsigned char)*p)) p++;
        }
        while (o < oe && ns < p) *o++ = *ns++;
        if (o >= oe) return -1;
    } else if (strncmp(p, "True", 4) == 0 && !is_ident_char(p[4])) { p += 4; EMITS("true"); }
    else if (strncmp(p, "False", 5) == 0 && !is_ident_char(p[5])) { p += 5; EMITS("false"); }
    else if (strncmp(p, "None", 4) == 0 && !is_ident_char(p[4])) { p += 4; EMITS("null"); }
    else return -1;
#undef EMIT
#undef EMITS

    *pp = p;
    *op = o;
    return 0;
}

/* ---------------- call parsing ---------------- */

/* Parse ONE function call: [dotted.]name(key=value, ...).
 * `p` points at the name. Writes name + JSON args into tc.
 * On success advances *pp past the closing ')'. Returns 0, or -1 if the
 * call is malformed/incomplete (value missing, brackets unbalanced). */
static int parse_one_call(const char **pp, tool_call_t *tc) {
    const char *p = skip_ws(*pp);
    /* name (dotted identifiers) */
    char name[256];
    size_t nl = 0;
    while (is_ident_char(*p) || *p == '.') {
        if (nl + 1 >= sizeof(name)) return -1;
        name[nl++] = *p++;
    }
    if (nl == 0) return -1;
    name[nl] = 0;
    p = skip_ws(p);
    if (*p != '(') return -1;
    p++; /* ( */
    /* args */
    char args[16384];
    size_t al = 0;
    int first = 1;
    int any = 0;
    p = skip_ws(p);
    if (*p == ')') { p++; /* no args */ }
    else {
        for (;;) {
            p = skip_ws(p);
            if (*p == ')') { p++; break; }
            if (!first) {
                if (*p != ',') return -1;
                p = skip_ws(p + 1);
                if (*p == ')') { p++; break; }  /* trailing comma */
            }
            /* key = value */
            const char *ks = p;
            while (is_ident_char(*p)) p++;
            if (p == ks) return -1;
            size_t kl = (size_t)(p - ks);
            p = skip_ws(p);
            if (*p != '=') return -1;
            p = skip_ws(p + 1);
            if (*p == 0 || *p == ')' || *p == ',') return -1;  /* missing value */
            /* append "key": <json value> (comma separates args) */
            if (al + kl + 5 >= sizeof(args)) return -1;
            if (!first) args[al++] = ',';
            args[al++] = '"';
            memcpy(args + al, ks, kl); al += kl;
            args[al++] = '"'; args[al++] = ':';
            {
                char vbuf[8192];
                char *vo = vbuf;
                if (py_literal_to_json(&p, &vo, vbuf + sizeof(vbuf)) != 0) return -1;
                size_t vl = (size_t)(vo - vbuf);
                if (al + vl + 1 >= sizeof(args)) return -1;
                memcpy(args + al, vbuf, vl); al += vl;
            }
            first = 0;
            any = 1;
        }
    }
    args[al] = 0;
    /* wrap in JSON object */
    {
        char obj[16400];
        snprintf(obj, sizeof(obj), "{%s}", args);
        if (strlen(obj) + 1 > sizeof(tc->args)) return -1;
        snprintf(tc->name, sizeof(tc->name), "%s", name);
        snprintf(tc->args, sizeof(tc->args), "%s", obj);
    }
    (void)any;
    *pp = p;
    return 0;
}

/* ---------------- entry point ---------------- */

/* Parse ONE complete LFM2.5 tool call block.
 * *ppos may point at the '<|tool_call_start|>' sentinel OR anywhere inside
 * the block (after a previously parsed call). Advanced past the call (r=1)
 * or past the closing '<|tool_call_end|>' + any echo (r=0, block done).
 * Returns:
 *    1  one call parsed into tc; *ppos advanced past it (inside the block)
 *    0  block closed (all calls consumed) or still open — no call ready
 *   -1  malformed block (skipped past the end sentinel)
 */
int parse_one_tool_call(const char *text, const char **ppos, tool_call_t *tc) {
    const char *p = *ppos;
    const char *te = strstr(p, TE);
    const char *ts = strstr(p, TS);
    int in_block;
    if (!ts) {
        if (!te) return 0;                 /* no block ahead at all */
        in_block = 1;                       /* TE ahead, TS behind us */
    } else if (te && te < ts) {
        return 0;                           /* past the previous block */
    } else {
        in_block = 0;                       /* at the start sentinel */
    }

    const char *q = in_block ? p : ts + strlen(TS);
    const char *end = te ? te : strstr(q, TE);

    /* skip to the list body: '[' once, then separators */
    q = skip_ws(q);
    if (!in_block && *q == '[') q = skip_ws(q + 1);
    else if (*q == ',') q = skip_ws(q + 1);

    if (*q == ']' || *q == 0 || (end && q >= end)) {
        /* block content exhausted (or still streaming) */
        if (!end) {
            /* still open — nothing complete yet; keep ppos so we re-scan */
            *ppos = p;
            return 0;
        }
        /* block closed: advance past the end sentinel + strip echo */
        const char *after_end = end + strlen(TE);
        /* echo suppression: if another end sentinel follows (echoed body),
           skip everything through the LAST orphan end token */
        const char *e2 = strstr(after_end, TE);
        if (e2) {
            const char *last = e2;
            const char *e3 = strstr(e2 + strlen(TE), TE);
            while (e3) { last = e3; e3 = strstr(e3 + strlen(TE), TE); }
            *ppos = last + strlen(TE);
        } else {
            *ppos = after_end;
        }
        return 0;
    }

    /* we're inside the block and there is content: parse one call */
    {
        const char *call_start = q;
        if (parse_one_call(&call_start, tc) != 0) {
            /* malformed — if the block is complete, it's a bad call */
            if (end) { *ppos = end + strlen(TE); return -1; }
            *ppos = p;
            return 0;   /* incomplete: wait for more */
        }
        /* advance past this call: leave at ',' or ']' for the next iteration */
        *ppos = skip_ws(call_start);
        return 1;
    }
}
