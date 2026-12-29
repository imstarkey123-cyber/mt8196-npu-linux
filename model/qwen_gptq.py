#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""qwen_gptq.py — sequential GPTQ (per-channel symmetric, act-order, MSE clip) for Qwen3, numpy only.

  qwen_gptq.py --model DIR --calib-text a.txt [b.txt ...] --out QDIR [--tokens 2048] [--bits 4]
               [--bits-attn 4] [--bits-head 8]

Writes QDIR/<weight name>.npz with q (int8 values in [-8,7] or [-128,127]) and s (per-row scale),
plus QDIR/absmax.json (activation absmax of the *quantized* model, for int16 scales).
"""
import argparse
import json
import os
import time
import numpy as np
from tokenizers import Tokenizer
import qwen_weights

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--calib-text", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tokens", type=int, default=2048)
ap.add_argument("--seq", type=int, default=512, help="sequence length per calibration chunk")
ap.add_argument("--bits", type=int, default=4)
ap.add_argument("--bits-attn", type=int, default=0)
ap.add_argument("--bits-head", type=int, default=4)
ap.add_argument("--damp", type=float, default=0.01)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

tok = Tokenizer.from_file(f"{a.model}/tokenizer.json")
ids = []
per = a.tokens // len(a.calib_text)
for f in a.calib_text:
    ids += tok.encode(open(f).read()).ids[:per]
S = a.seq
NS = len(ids) // S
ids = np.array(ids[: NS * S]).reshape(NS, S)          # NS independent sequences of S tokens
W = qwen_weights.Weights(a.model)
c = W.cfg
D, H, KV, HD, EPS = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["rms_norm_eps"]
L, G = c["num_hidden_layers"], H // KV
absmax = {}
print(f"calibration: {NS} x {S} tokens", flush=True)


def mse_scale(w, qmax, grid=20):
    """per-row scale minimizing quantization MSE over clip ratios 1.0 .. 0.6"""
    amax = np.abs(w).max(1)
    amax[amax == 0] = 1e-8
    best = np.full(w.shape[0], np.inf, np.float32)
    bs = amax / qmax
    for r in np.linspace(1.0, 0.6, grid):
        s = amax * r / qmax
        q = np.clip(np.round(w / s[:, None]), -qmax - 1, qmax) * s[:, None]
        err = ((q - w) ** 2).sum(1)
        m = err < best
        best[m] = err[m]; bs[m] = s[m]
    return bs.astype(np.float32)


def gptq(w, Hm, bits, blk=128):
    qmax = 7 if bits == 4 else 127
    w = w.astype(np.float32).copy()
    N, K = w.shape
    Hm = Hm.astype(np.float64)
    dead = np.diag(Hm) == 0
    Hm[dead, dead] = 1
    w[:, dead] = 0
    perm = np.argsort(-np.diag(Hm))                    # act-order
    w = w[:, perm]; Hm = Hm[perm][:, perm]
    Hm[np.diag_indices(K)] += a.damp * np.mean(np.diag(Hm))
    Hinv = np.linalg.cholesky(np.linalg.inv(Hm)).T.astype(np.float32)   # upper
    s = mse_scale(w, qmax)
    Q = np.zeros_like(w)
    for i1 in range(0, K, blk):
        i2 = min(i1 + blk, K)
        W1 = w[:, i1:i2].copy(); E1 = np.zeros_like(W1); Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = W1[:, i]
            q = np.clip(np.round(col / s), -qmax - 1, qmax)
            Q[:, i1 + i] = q
            err = (col - q * s) / Hi[i, i]
            W1[:, i:] -= np.outer(err, Hi[i, i:])
            E1[:, i] = err
        w[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    inv = np.argsort(perm)
    return Q[:, inv].astype(np.int8), s


def save(name, q, s):
    np.savez(os.path.join(a.out, name + ".npz"), q=q, s=s)


def linear(x, name, bits, tag):
    """x [NS,S,K] -> GPTQ-quantize W with H from x, return x @ Wq^T"""
    xf = x.reshape(-1, x.shape[-1])
    absmax[tag + ".in"] = float(np.abs(xf).max())
    w = W.get(name)
    t0 = time.time()
    Hm = (xf.T.astype(np.float64) @ xf.astype(np.float64)) * (2.0 / xf.shape[0])
    q, s = gptq(w, Hm, bits)
    save(name, q, s)
    wq = q.astype(np.float32) * s[:, None]
    y = (xf @ wq.T)
    absmax[tag + ".out"] = float(np.abs(y).max())
    err = np.linalg.norm(y - xf @ w.T) / np.linalg.norm(xf @ w.T)
    print(f"  {tag:8s} {w.shape} int{bits} rel.err {err:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return y.reshape(x.shape[:-1] + (w.shape[0],))


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


inv = 1.0 / (c["rope_theta"] ** (np.arange(0, HD, 2) / HD))
ang = np.arange(S)[:, None] * inv[None, :]
cos = np.cos(np.concatenate([ang, ang], -1)).astype(np.float32)
sin = np.sin(np.concatenate([ang, ang], -1)).astype(np.float32)


def rope(x):                                            # [NS,S,n,HD]
    rot = np.concatenate([-x[..., HD // 2:], x[..., : HD // 2]], -1)
    return x * cos[None, :, None, :] + rot * sin[None, :, None, :]


mask = np.triu(np.full((S, S), -np.inf, np.float32), 1)
ba = a.bits_attn or a.bits
h = W.get("model.embed_tokens.weight")[ids].astype(np.float32)     # [NS,S,D]
for l in range(L):
    p = f"model.layers.{l}"
    t0 = time.time()
    xn = rms(h, W.get(f"{p}.input_layernorm.weight"))
    q = linear(xn, f"{p}.self_attn.q_proj.weight", ba, f"l{l}.q").reshape(NS, S, H, HD)
    k = linear(xn, f"{p}.self_attn.k_proj.weight", ba, f"l{l}.k").reshape(NS, S, KV, HD)
    v = linear(xn, f"{p}.self_attn.v_proj.weight", ba, f"l{l}.v").reshape(NS, S, KV, HD)
    q = rope(rms(q, W.get(f"{p}.self_attn.q_norm.weight")))
    k = rope(rms(k, W.get(f"{p}.self_attn.k_norm.weight")))
    o = np.empty((NS, S, H, HD), np.float32)
    for n in range(NS):
        for kv in range(KV):
            qs = q[n, :, kv * G:(kv + 1) * G, :]                       # [S,G,HD]
            sc = np.einsum("tgd,sd->gts", qs, k[n, :, kv, :]) / np.sqrt(HD) + mask
            sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
            o[n, :, kv * G:(kv + 1) * G, :] = np.einsum("gts,sd->tgd", sc, v[n, :, kv, :])
    h = h + linear(o.reshape(NS, S, H * HD), f"{p}.self_attn.o_proj.weight", ba, f"l{l}.o")
    xn = rms(h, W.get(f"{p}.post_attention_layernorm.weight"))
    g_ = linear(xn, f"{p}.mlp.gate_proj.weight", a.bits, f"l{l}.g")
    u = linear(xn, f"{p}.mlp.up_proj.weight", a.bits, f"l{l}.u")
    h = h + linear(g_ / (1 + np.exp(-g_)) * u, f"{p}.mlp.down_proj.weight", a.bits, f"l{l}.d")
    print(f"layer {l} done in {time.time()-t0:.0f}s", flush=True)
    json.dump(absmax, open(os.path.join(a.out, "absmax.json"), "w"))
hn = rms(h, W.get("model.norm.weight"))
head = "lm_head.weight" if W.has("lm_head.weight") else "model.embed_tokens.weight"
linear(hn, head, a.bits_head, "head")
json.dump(absmax, open(os.path.join(a.out, "absmax.json"), "w"))
print("done ->", a.out)
