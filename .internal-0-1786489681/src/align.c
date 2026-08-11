/* align.c — one-time 4K alignment of the model GGUF (for the breed step).
 *
 * mobile-agent-2 only ever runs with the neural net EMBEDDED in the binary.
 * Before embedding, the model file is repacked so every tensor starts on a
 * 4096 boundary (general.alignment=4096) — clean streaming reads + the
 * option of O_DIRECT later. Self-contained (no engine deps), so it can be
 * built into tests too. Handles F32 + Q1_0 (the dense Bonsai-27B format).
 *
 * Layout quirks (same as the engine's loader): the tensor info table
 * IMMEDIATELY follows the metadata (no alignment padding before it); the
 * alignment padding applies to the data section only.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <time.h>

#define A_MAGIC "GGUF"
#define A_F32   0
#define A_F16   1
#define A_Q4_0  2
#define A_Q6_K  14
#define A_Q1_0  41

typedef struct { const uint8_t *p, *end; int err; } areader_t;
static uint64_t a_u64(areader_t *r) {
    uint64_t v; if (r->err || r->p + 8 > r->end) { r->err = 1; return 0; }
    memcpy(&v, r->p, 8); r->p += 8; return v;
}
static uint32_t a_u32(areader_t *r) {
    uint32_t v; if (r->err || r->p + 4 > r->end) { r->err = 1; return 0; }
    memcpy(&v, r->p, 4); r->p += 4; return v;
}
static void a_skip_val(areader_t *r, uint32_t t) {
    if (t == 8) { uint64_t n = a_u64(r); if (!r->err) r->p += n; }
    else if (t == 9) {
        uint32_t at = a_u32(r); uint64_t n = a_u64(r);
        for (uint64_t i = 0; i < n && !r->err; i++) a_skip_val(r, at);
    } else if (t == 0 || t == 1) r->p += 1;
    else if (t == 2 || t == 3) r->p += 2;
    else if (t == 4 || t == 5 || t == 6) r->p += 4;
    else if (t == 7) r->p += 1;            /* BOOL is 1 byte */
    else if (t == 10 || t == 11 || t == 12) r->p += 8;
    else r->err = 1;
}

typedef struct {
    size_t   alignment;
    off_t    align_pos;    /* file offset of general.alignment VALUE, -1 if absent */
    int      align_width;  /* 4 or 8 */
    size_t   meta_end;
    size_t   infos_end;
    uint32_t n_tensors;
    size_t  *off;
    size_t  *nbytes;
    off_t   *off_pos;
} ascant_t;

static void a_scan_free(ascant_t *s) {
    free(s->off); free(s->nbytes); free(s->off_pos);
    memset(s, 0, sizeof(*s));
}

static int a_scan(const char *path, ascant_t *s, char *err, size_t errlen) {
    memset(s, 0, sizeof(*s));
    s->align_pos = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, errlen, "cannot open %s", path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); snprintf(err, errlen, "bad file"); return -1; }
    size_t msize = (size_t)st.st_size;
    uint8_t *map = mmap(NULL, msize, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { close(fd); snprintf(err, errlen, "mmap failed"); return -1; }
    int rc = -1;
    areader_t r = { map, map + msize, 0 };
    if (memcmp(r.p, A_MAGIC, 4) != 0) { snprintf(err, errlen, "not a GGUF"); goto out; }
    r.p += 4;
    a_u32(&r);                       /* version */
    uint64_t n_tensors = a_u64(&r), n_kv = a_u64(&r);
    size_t alignment = 32;
    for (uint64_t i = 0; i < n_kv && !r.err; i++) {
        uint64_t klen = a_u64(&r);
        const uint8_t *key = r.p; r.p += klen;
        uint32_t t = a_u32(&r);
        if (r.err) break;
        if (klen == 17 && memcmp(key, "general.alignment", 17) == 0) {
            s->align_pos = (off_t)(r.p - map);
            if (t == 4) { s->align_width = 4; alignment = a_u32(&r); }
            else if (t == 10 || t == 11) { s->align_width = 8; alignment = (size_t)a_u64(&r); }
            else { s->align_pos = -1; a_skip_val(&r, t); }
        } else {
            a_skip_val(&r, t);
        }
    }
    if (r.err) { snprintf(err, errlen, "corrupt metadata"); goto out; }
    s->meta_end = (size_t)(r.p - map);
    /* NOTE: the info table follows metadata immediately (no padding) */
    if (n_tensors > (1u << 20)) { snprintf(err, errlen, "absurd tensor count"); goto out; }
    s->n_tensors = (uint32_t)n_tensors;
    s->off = malloc(sizeof(size_t) * s->n_tensors);
    s->nbytes = malloc(sizeof(size_t) * s->n_tensors);
    s->off_pos = malloc(sizeof(off_t) * s->n_tensors);
    if (!s->off || !s->nbytes || !s->off_pos) { snprintf(err, errlen, "oom"); goto out; }
    for (uint32_t i = 0; i < s->n_tensors && !r.err; i++) {
        uint64_t nlen = a_u64(&r); r.p += nlen;
        uint32_t nd = a_u32(&r);
        int64_t dims[3] = { 1, 1, 1 };
        for (uint32_t d = 0; d < nd && d < 3 && !r.err; d++) dims[d] = (int64_t)a_u64(&r);
        for (uint32_t d = 3; d < nd && !r.err; d++) a_u64(&r);
        uint32_t typ = a_u32(&r);
        if (r.err) break;
        s->off_pos[i] = (off_t)(r.p - map);
        s->off[i] = (size_t)a_u64(&r);
        if (r.err) break;
        size_t bs, blk;
        switch (typ) {
        case A_F32:   bs = 4;            blk = 1;   break;
        case A_F16:   bs = 2;            blk = 1;   break;
        case A_Q4_0:  bs = 18;           blk = 32;  break;   /* fp16 scale + 16 B nibbles */
        case A_Q6_K:  bs = 210;          blk = 256; break;   /* ql[128]+qh[64]+scales[16]+d */
        case A_Q1_0:  bs = 18;           blk = 128; break;   /* fp16 scale + 16 sign bytes */
        default:
            snprintf(err, errlen, "tensor %u: unsupported type %u", i, typ);
            goto out;
        }
        if (dims[0] % blk != 0) { snprintf(err, errlen, "tensor %u ne0 not block multiple", i); goto out; }
        s->nbytes[i] = (size_t)((dims[0] / blk) * dims[1]) * bs * (size_t)dims[2];
    }
    if (r.err) { snprintf(err, errlen, "corrupt tensor info"); goto out; }
    s->infos_end = (size_t)(r.p - map);
    s->alignment = alignment;
    rc = 0;
out:
    munmap(map, msize);
    close(fd);
    if (rc != 0) a_scan_free(s);
    return rc;
}

static int a_aligned(const ascant_t *s, size_t *ds_out) {
    const size_t ds = (s->infos_end + s->alignment - 1) / s->alignment * s->alignment;
    int ok = 1;
    for (uint32_t i = 0; i < s->n_tensors && ok; i++)
        if ((ds + s->off[i]) % 4096 != 0) ok = 0;
    if (ds_out) *ds_out = ds;   /* ALWAYS: the caller needs it even when misaligned */
    return ok;
}

static int a_wr(int fd, const void *buf, size_t n) {
    const uint8_t *p = buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        p += w; n -= (size_t)w;
    }
    return 0;
}

/* 1 = model needs the 4K repack, 0 = aligned, -1 = error */
int qma_model_needs_align(const char *path, char *err, size_t errlen) {
    ascant_t s;
    if (a_scan(path, &s, err, errlen) != 0) return -1;
    int need = !a_aligned(&s, NULL);
    a_scan_free(&s);
    return need;
}

/* Repack `src` to <src>.4k with every tensor start 4K-aligned and
   general.alignment=4096. Returns 0 with *use_path set, or falls back to
   src on any failure (warning on stderr) — never a hard error. */
int qma_align_model(const char *src, char *use_path, size_t use_len,
                    char *err, size_t errlen) {
    const double t0 = (double)time(NULL);
    ascant_t s;
    char ebuf[256];
    if (a_scan(src, &s, ebuf, sizeof(ebuf)) != 0) { snprintf(err, errlen, "%s", ebuf); return -1; }
    size_t old_ds;
    if (a_aligned(&s, &old_ds)) {
        snprintf(use_path, use_len, "%s", src);
        a_scan_free(&s);
        return 0;
    }
    const size_t infos_start_old = s.meta_end;

    char cand[4096];
    snprintf(cand, sizeof(cand), "%s.4k", src);
    {
        ascant_t c;
        if (a_scan(cand, &c, ebuf, sizeof(ebuf)) == 0) {
            if (a_aligned(&c, NULL)) {
                snprintf(use_path, use_len, "%s", cand);
                a_scan_free(&c);
                a_scan_free(&s);
                return 0;
            }
            a_scan_free(&c);
        }
        unlink(cand);
    }

    struct stat st;
    if (stat(src, &st) != 0) { a_scan_free(&s); snprintf(err, errlen, "stat %s", src); return -1; }
    const uint64_t need = (uint64_t)st.st_size + (1ull << 26);
    {
        char dir[4096]; size_t n = strlen(src);
        while (n > 0 && src[n-1] != '/') n--;
        if (n == 0) snprintf(dir, sizeof(dir), ".");
        else        snprintf(dir, sizeof(dir), "%.*s", (int)(n - 1), src);
        struct statvfs vfs;
        if (statvfs(dir, &vfs) == 0 &&
            (uint64_t)vfs.f_bavail * vfs.f_frsize < need) {
            fprintf(stderr, "qma: not enough space to align %s — using unaligned\n", src);
            snprintf(use_path, use_len, "%s", src);
            a_scan_free(&s);
            return 0;
        }
    }

    char tmp[4100];
    snprintf(tmp, sizeof(tmp), "%s.tmp", cand);
    unlink(tmp);
    int out = open(tmp, O_RDWR | O_CREAT | O_TRUNC, 0600);
    int in = open(src, O_RDONLY);
    if (out < 0 || in < 0) { if (out >= 0) close(out); if (in >= 0) close(in); snprintf(err, errlen, "open failed"); a_scan_free(&s); return -1; }

    fprintf(stderr, "qma: aligning model %s → %s (one-time, 4K tensor starts)\n", src, cand);
    uint8_t *buf = malloc(1u << 26);
    if (!buf) { close(in); close(out); unlink(tmp); snprintf(err, errlen, "oom"); a_scan_free(&s); return -1; }
    int rc = -1;
    const uint64_t total = (uint64_t)st.st_size;

    /* 1) [0, meta_end) verbatim */
    { size_t left = s.meta_end, off = 0;
      while (left > 0) {
        size_t c = left < (1u << 26) ? left : (1u << 26);
        if (pread(in, buf, c, (off_t)off) != (ssize_t)c) goto fail;
        if (a_wr(out, buf, c) != 0) goto fail;
        off += c; left -= c;
      } }
    /* 2) general.alignment missing? append the KV + bump n_kv */
    if (s.align_pos < 0) {
        uint8_t kv[8 + 17 + 4 + 4];
        size_t o = 0;
        uint64_t kl = 17;
        memcpy(kv + o, &kl, 8); o += 8;
        memcpy(kv + o, "general.alignment", 17); o += 17;
        uint32_t t = 4, v = 4096;
        memcpy(kv + o, &t, 4); o += 4;
        memcpy(kv + o, &v, 4); o += 4;
        if (a_wr(out, kv, o) != 0) goto fail;
        uint64_t nk = 0;
        if (pread(in, &nk, 8, 16) != 8) goto fail;
        nk += 1;
        if (pwrite(out, &nk, 8, 16) != 8) goto fail;
    }
    /* 3) copy the info table verbatim (immediately after metadata) */
    off_t new_infos_start = lseek(out, 0, SEEK_CUR);
    { size_t left = s.infos_end - infos_start_old, off = infos_start_old;
      while (left > 0) {
        size_t c = left < (1u << 26) ? left : (1u << 26);
        if (pread(in, buf, c, (off_t)off) != (ssize_t)c) goto fail;
        if (a_wr(out, buf, c) != 0) goto fail;
        off += c; left -= c;
      } }
    /* 4) data: pad every tensor start to 4096, copy, patch offsets */
    uint64_t pad_written = 0;
    {
        off_t pos = lseek(out, 0, SEEK_CUR);
        size_t pad = (size_t)((4096 - ((size_t)pos % 4096)) % 4096);
        if (pad) { memset(buf, 0, pad); if (a_wr(out, buf, pad) != 0) goto fail; pad_written += pad; }
        const off_t new_ds = lseek(out, 0, SEEK_CUR);
        uint64_t copied = 0, last_report = 0;
        for (uint32_t i = 0; i < s.n_tensors; i++) {
            off_t cur = lseek(out, 0, SEEK_CUR);
            size_t p2 = (size_t)((4096 - ((size_t)cur % 4096)) % 4096);
            if (p2) { memset(buf, 0, p2); if (a_wr(out, buf, p2) != 0) goto fail; pad_written += p2; }
            off_t tstart = lseek(out, 0, SEEK_CUR);
            size_t left = s.nbytes[i], off = old_ds + s.off[i];
            while (left > 0) {
                size_t c = left < (1u << 26) ? left : (1u << 26);
                if (pread(in, buf, c, (off_t)off) != (ssize_t)c) goto fail;
                if (a_wr(out, buf, c) != 0) goto fail;
                off += c; left -= c;
            }
            uint64_t nrel = (uint64_t)(tstart - new_ds);
            off_t fpos = new_infos_start + (s.off_pos[i] - (off_t)infos_start_old);
            if (pwrite(out, &nrel, 8, fpos) != 8) goto fail;
            copied += s.nbytes[i];
            if (copied - last_report >= (2ull << 30) || i + 1 == s.n_tensors) {
                fprintf(stderr, "qma:   align %5.1f%%\n", (double)copied / (double)total * 100.0);
                last_report = copied;
            }
        }
    }
    /* 5) patch general.alignment to 4096 */
    if (s.align_pos >= 0) {
        if (s.align_width == 4) { uint32_t v = 4096; if (pwrite(out, &v, 4, s.align_pos) != 4) goto fail; }
        else                    { uint64_t v = 4096; if (pwrite(out, &v, 8, s.align_pos) != 8) goto fail; }
    }
    if (fsync(out) != 0) goto fail;
    close(out); close(in);
    if (rename(tmp, cand) != 0) { snprintf(err, errlen, "rename: %s", strerror(errno)); free(buf); a_scan_free(&s); return -1; }
    /* 6) verify */
    {
        ascant_t v;
        if (a_scan(cand, &v, ebuf, sizeof(ebuf)) != 0 || !a_aligned(&v, NULL)) {
            snprintf(err, errlen, "aligned model failed verification");
            unlink(cand);
            a_scan_free(&v);
            free(buf); a_scan_free(&s);
            return -1;
        }
        a_scan_free(&v);
    }
    snprintf(use_path, use_len, "%s", cand);
    fprintf(stderr, "qma: model aligned: %s (%.1fs, +%.1f MB padding)\n",
            cand, (double)time(NULL) - t0, (double)pad_written / 1e6);
    rc = 0;
fail:
    if (rc != 0) { close(out); close(in); unlink(tmp); }
    free(buf);
    a_scan_free(&s);
    return rc;
}
