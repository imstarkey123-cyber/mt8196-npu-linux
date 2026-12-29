#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""check.py gen <model.tflite> <in.bin>          — make random input matching model.tflite.npz
   check.py cmp <model.tflite> <in.bin> <out.bin> — compare device output with numpy reference
Reference = TFLite integer FC: acc = x·Wᵀ (zp 0, bias 0), y = clamp(round(acc * ws)) per layer
(input and output activation scales are equal, so the requant multiplier is just ws[n])."""
import sys
import numpy as np

mode, model = sys.argv[1], sys.argv[2]
z = np.load(model + ".npz")
act = str(z["act"]); m = int(z["m"]); dims = z["dims"]
dt, lo, hi = (np.int8, -128, 127) if act == "int8" else (np.int16, -32768, 32767)
rng = np.random.default_rng(7)
if mode == "gen":
    span = 100 if act == "int8" else 20000
    x = rng.integers(-span, span + 1, size=(m, dims[0])).astype(dt)
    x.tofile(sys.argv[3])
    print(f"input {x.shape} {act} -> {sys.argv[3]}")
    sys.exit(0)
x = np.fromfile(sys.argv[3], dt).reshape(m, dims[0]).astype(np.int64)
for l in range(len(dims) - 1):
    w = z[f"w{l}"].astype(np.int64); ws = z[f"ws{l}"].astype(np.float64)
    acc = x @ w.T
    x = np.clip(np.round(acc * ws), lo, hi).astype(np.int64)
out = np.fromfile(sys.argv[4], dt)[: x.size].reshape(x.shape).astype(np.int64)
d = np.abs(out - x)
print(f"max err {d.max()} LSB, mean {d.mean():.3f}, ref range [{x.min()},{x.max()}], "
      f"out range [{out.min()},{out.max()}], exact {np.mean(d == 0)*100:.1f}%")
