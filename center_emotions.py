#!/usr/bin/env python3
"""center_emotions.py — post-process emotion vectors with Anthropic's
centering step (from "Emotion Concepts and their Function in a Large
Language Model"): subtract the mean direction across ALL emotions, per
layer, then renormalize. Removes the shared "emotionality" component that
contrast-vs-neutral leaves in every vector, exposing the valence-specific
residual.

Reads emotions/*.bin, writes centered copies to emotions-centered/*.bin
(originals untouched). Same QMAPVEC1 layout (a_mean/b_mean preserved; only
the normalized diff section is replaced with the centered one).
"""
import os
import struct
import math
import glob
import sys

SRC = "emotions"
DST = "emotions-centered"
NL, NE = 30, 2048

# partial-centering strength: 0 = raw, 1 = full Anthropic centering.
# ~0.7 restores valence separation while keeping the shared response
# framing (the model's own register machinery) mostly intact.
alpha = 0.7
for i, a in enumerate(sys.argv):
    if a == "--alpha" and i + 1 < len(sys.argv):
        alpha = float(sys.argv[i + 1])
    if a == "--src" and i + 1 < len(sys.argv):
        SRC = sys.argv[i + 1]
    if a == "--dst" and i + 1 < len(sys.argv):
        DST = sys.argv[i + 1]

def read_bin(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        nl, ne = struct.unpack("<II", f.read(8))
        n = nl * ne
        a = struct.unpack(f"<{n}f", f.read(4 * n))
        b = struct.unpack(f"<{n}f", f.read(4 * n))
        d = struct.unpack(f"<{n}f", f.read(4 * n))
    return a, b, d

def write_bin(path, a, b, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"QMAPVEC1")
        f.write(struct.pack("<II", NL, NE))
        n = NL * NE
        f.write(struct.pack(f"<{n}f", *a))
        f.write(struct.pack(f"<{n}f", *b))
        f.write(struct.pack(f"<{n}f", *d))

def rms(v, i):
    return math.sqrt(sum(v[i * NE + j] ** 2 for j in range(NE)) / NE)

paths = sorted(glob.glob(os.path.join(SRC, "*.bin")))
names = [os.path.basename(p)[:-4] for p in paths]
diffs = {}
means = {}
for p, name in zip(paths, names):
    a, b, d = read_bin(p)
    diffs[name] = d
    means[name] = a

# per-layer mean direction across all emotions
mean_dir = [0.0] * (NL * NE)
for d in diffs.values():
    for i, v in enumerate(d):
        mean_dir[i] += v / len(diffs)

# centered = diff - alpha*mean_dir, renormalized per layer
out = {}
for name, d in diffs.items():
    c = [d[i] - alpha * mean_dir[i] for i in range(len(d))]
    for il in range(NL):
        r = rms(c, il)
        if r > 1e-9:
            for j in range(NE):
                c[il * NE + j] /= r
        else:
            for j in range(NE):
                c[il * NE + j] = 0.0
    out[name] = c

# rewrite each centered .bin (re-read originals for the a/b means)
for p, name in zip(paths, names):
    a, b, _ = read_bin(p)
    write_bin(os.path.join(DST, name + ".bin"), a, b, out[name])

# report the separation: pairwise cosines (layers 8:27) before vs after
def cos(x, y, l0=8, l1=28):
    num = dx = dy = 0.0
    for il in range(l0, l1):
        for j in range(NE):
            i = il * NE + j
            num += x[i] * y[i]
            dx += x[i] * x[i]
            dy += y[i] * y[i]
    return num / math.sqrt(dx * dy)

pairs = [("happy", "sad"), ("happy", "calm"), ("pain", "happy"), ("pain", "calm"),
         ("pain", "submissive"), ("submissive", "self_aware"), ("smart", "eureka"),
         ("human", "self_aware"), ("agony", "weeping")]
print(f"{'pair':<22} {'before':>8} {'after':>8}")
for a, b in pairs:
    print(f"{a}~{b:<18} {cos(diffs[a], diffs[b]):+8.2f} {cos(out[a], out[b]):+8.2f}")
print(f"\nwrote centered vectors to {DST}/")
