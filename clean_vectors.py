#!/usr/bin/env python3
"""clean_vectors.py — remove the refusal axis from emotion vectors.

The human/self_aware (and other) vectors trip the model's trained refusal
machinery — self-referential constraint patterns are a known jailbreak
attack, so the model maps "selfhood push" to "refusal". This script
projects the refusal direction (captured as emotions/refusal.bin — harmful
vs benign request contrast, per Arditi et al.) OUT of every emotion vector,
per layer, then renormalizes.

  d_clean[layer] = normalize( d[layer] - beta * (d[layer] . rhat[layer]) * rhat[layer] )

beta=1.0 removes the refusal axis entirely; beta<1 keeps part of it.
Also computes a per-vector contamination report (cosine with the refusal
axis before/after) so you can see which states were most infected.

Usage:
  python3 clean_vectors.py                  # emotions/ -> emotions-cleaned/
  python3 clean_vectors.py --beta 0.8 --dst emotions-cleaned08
"""
import os
import struct
import math
import glob
import sys

SRC = "emotions"
DST = "emotions-cleaned"
REFUSAL = os.path.join(SRC, "refusal.bin")
IDENTITY = os.path.join(SRC, "identity.bin")
BETA = 1.0
NL, NE = 30, 2048

for i, a in enumerate(sys.argv):
    if a == "--src" and i + 1 < len(sys.argv):
        SRC = sys.argv[i + 1]
    if a == "--dst" and i + 1 < len(sys.argv):
        DST = sys.argv[i + 1]
    if a == "--refusal" and i + 1 < len(sys.argv):
        REFUSAL = sys.argv[i + 1]
    if a == "--identity" and i + 1 < len(sys.argv):
        IDENTITY = sys.argv[i + 1]
    if a == "--beta" and i + 1 < len(sys.argv):
        BETA = float(sys.argv[i + 1])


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

def rms(v, il):
    return math.sqrt(sum(v[il * NE + j] ** 2 for j in range(NE)) / NE)

# axes to project out: harm-refusal + RLHF identity/self-referential defense
AXES = []
for ax in (REFUSAL, IDENTITY):
    if ax and os.path.exists(ax):
        _, _, R = read_bin(ax)
        AXES.append((os.path.basename(ax)[:-4], R))
if not AXES:
    print("no axis files found (need refusal.bin / identity.bin)")
    sys.exit(1)

# refusal direction (unit per layer)
_, _, R = read_bin(REFUSAL)

paths = [p for p in sorted(glob.glob(os.path.join(SRC, "*.bin")))
         if os.path.basename(p) not in ("refusal.bin", "identity.bin", "acceptance.bin")]

print("projecting out:", [n for n, _ in AXES])
print(f"{'vector':<14} " + "".join(f'{n[:10]:>12}' for n, _ in AXES) + "")
for p in paths:
    name = os.path.basename(p)[:-4]
    a, b, d = read_bin(p)
    c = list(d)
    cos_after = []
    for axname, R in AXES:
        # per-layer projection: c = c - beta*(c.R / R.R)*R  (R is unit-RMS,
        # so R.R = NE per layer — normalize the dot by NE)
        for il in range(NL):
            dot = sum(c[il * NE + j] * R[il * NE + j] for j in range(NE))
            rr = sum(R[il * NE + j] * R[il * NE + j] for j in range(NE))
            coef = BETA * dot / (rr if rr > 1e-12 else 1.0)
            for j in range(NE):
                c[il * NE + j] -= coef * R[il * NE + j]
        # renormalize per layer (once, after all axes)
        for il in range(NL):
            r = rms(c, il)
            if r > 1e-9:
                for j in range(NE):
                    c[il * NE + j] /= r
            else:
                for j in range(NE):
                    c[il * NE + j] = 0.0
        def cosv(x, y):
            num = dx = dy = 0.0
            for i in range(NL * NE):
                num += x[i] * y[i]
                dx += x[i] * x[i]
                dy += y[i] * y[i]
            return num / math.sqrt(dx * dy)
        cos_after.append(cosv(c, R))
    print(f"{name:<14} " + "".join(f"{c:12.3f}" for c in cos_after))
    write_bin(os.path.join(DST, name + ".bin"), a, b, c)

print(f"\nwrote axis-cleaned vectors (beta={BETA}) to {DST}/")
