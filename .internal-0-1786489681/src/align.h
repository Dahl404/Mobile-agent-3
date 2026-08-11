/* align.h — one-time 4K alignment of the model GGUF (for the breed step). */
#ifndef ALIGN_H
#define ALIGN_H

#include <stddef.h>

/* 1 = model needs the 4K repack, 0 = aligned, -1 = error */
int qma_model_needs_align(const char *path, char *err, size_t errlen);

/* Repack `src` to <src>.4k with every tensor start 4K-aligned and
   general.alignment=4096. Returns 0 with *use_path set, or falls back to
   src on any failure (never a hard error). */
int qma_align_model(const char *src, char *use_path, size_t use_len,
                    char *err, size_t errlen);

#endif /* ALIGN_H */
