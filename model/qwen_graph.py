#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""qwen_graph.py — build a Qwen3 single-token decode step as one TFLite graph for the MDLA.

  qwen_graph.py out.tflite --model DIR --scales scales.json [--layers N] [--ctx C] [--wbits 4]
  qwen_graph.py out.tflite --random --layers 2 --ctx 256       (op-support test, dummy weights)

Inputs : h [1,D] (embedding row), cos [1,1,1,128], sin [1,1,1,128], mask [1,1,1,C+1],
         then per layer kc_l [1,KV,C,128], vc_l [1,KV,C,128]  (float32)
Outputs: per layer k_l [1,KV,1,128], v_l [1,KV,1,128] (new token's K/V, after RoPE), then logits [1,V]
Linear layers: int16 activations x int4/int8 per-channel weights (QUANTIZE -> FC -> DEQUANTIZE),
everything else float (compiled with --relax-fp32 -> fp16 on the MDLA).
"""
import argparse
import json
import os
import numpy as np
from tfl import Graph
import qwen_weights

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--model")
ap.add_argument("--scales")
ap.add_argument("--random", action="store_true")
ap.add_argument("--layers", type=int, default=0)
ap.add_argument("--ctx", type=int, default=256)
ap.add_argument("--wbits", type=int, default=4)
ap.add_argument("--wbits-attn", type=int, default=0, help="bits for q/k/v/o (default = --wbits)")
ap.add_argument("--wbits-head", type=int, default=0, help="bits for lm_head (default = --wbits)")
ap.add_argument("--qdir", help="GPTQ output dir (q/s npz per weight + absmax.json)")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--last", type=int, default=0, help="exclusive; 0 = all")
ap.add_argument("--norm-scales", default="scales.json", help="absmax json with l*.resid / q.out / k.out")
ap.add_argument("--hyb-in", type=float, default=300, help="linears with input absmax above this use fp16-act x int8 (hybrid)")
ap.add_argument("--hyb-out", type=float, default=200)
ap.add_argument("--no-head", action="store_true", help="output final hidden state instead of logits")
ap.add_argument("--no-split", action="store_true", help="do not split outlier input dims off into an fp16 FC")
ap.add_argument("--attn-split", action="store_true", help="attention without concatenating the KV cache with the new token")
ap.add_argument("--ntok", type=int, default=0, help="T tokens per call (multi-token graph, kqvt cache layout)")
ap.add_argument("--attn-mode", default="", help="kq: scores as K.q (long side = rows); kqvt: + V cache stored transposed [1,KV,HD,C]")
a = ap.parse_args()

if a.random:
    cfg = dict(hidden_size=2560, intermediate_size=9728, num_attention_heads=32, num_key_value_heads=8,
               head_dim=128, num_hidden_layers=a.layers or 2, vocab_size=151936, rms_norm_eps=1e-6)
    W = qwen_weights.RandomWeights(cfg)
    scales = None
else:
    W = qwen_weights.Weights(a.model)
    cfg = W.cfg
    scales = json.load(open(a.scales or os.path.join(a.qdir, "absmax.json")))
D, F = cfg["hidden_size"], cfg["intermediate_size"]
H, KV, HD = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
L = a.layers or cfg["num_hidden_layers"]
L0, L1 = a.first, (a.last or L)
V, EPS, C = cfg["vocab_size"], cfg["rms_norm_eps"], a.ctx
G = H // KV
A_SC = 1 / 256.0                       # pre-scale inside RMSNorm so x^2 stays in fp16 range


MARGIN = float(os.environ.get("QMARGIN", "1"))


def sc(name):                          # int16 scale for an activation tensor (absmax * margin / 32767)
    if scales is None:
        return 8.0 / 32767
    return max(scales[name], 1e-6) * MARGIN / 32767


def qweight(g, name, w, bits):
    """per-output-channel symmetric RTN quantization"""
    qmax = 7 if bits == 4 else 127
    s = np.abs(w).max(1) / qmax
    s[s == 0] = 1e-8
    q = np.clip(np.round(w / s[:, None]), -qmax - 1, qmax).astype(np.int8)
    return g.const_q(name, q, s.astype(np.float32), bits)


g = Graph()
EMB_AMAX = float(np.abs(W.get("model.embed_tokens.weight")).max()) if not a.random else 1.0


NS = json.load(open(a.norm_scales)) if a.norm_scales else (scales or {})


def namax(key, default=1.0):
    return float(NS.get(key, default)) if NS else default


def rmsnorm(x, w, name, amax=1.0):
    """fp16-safe RMSNorm: pre-scale so that max|x*a| ~ 64 (x^2 stays well inside fp16 range)"""
    A = 64.0 / max(amax, 1e-3)
    xa = g.mul(x, g.const(f"{name}.a", np.array([A], np.float32)))
    ms = g.mean(g.mul(xa, xa), axis=len(g.shape(x)) - 1)
    r = g.rsqrt(g.add(ms, g.const(f"{name}.eps", np.array([EPS * A * A], np.float32))))
    return g.mul(g.mul(xa, r), g.const(f"{name}.w", w.astype(np.float32)))


HYB = []
SPLIT = []


def linear(x, wname, bits, tag):
    od = list(scales.get(tag + ".od", [])) if scales is not None and not a.no_split else []
    kin, kout = (tag + ".min", tag + ".mout") if od else (tag + ".in", tag + ".out")
    if scales is not None and (scales.get(kin, 0) > a.hyb_in or scales.get(kout, 0) > a.hyb_out):
        HYB.append(tag)                       # outlier-heavy: keep activations in fp16, weights int8
        return g.fc(x, qweight(g, wname, W.get(wname), 8), name=tag)
    wf = W.get(wname)
    if a.qdir and os.path.exists(os.path.join(a.qdir, wname + ".npz")):
        z = np.load(os.path.join(a.qdir, wname + ".npz"))
        q = z["q"].copy(); q[:, od] = 0
        qb = 4 if q.min() >= -8 and q.max() <= 7 else 8
        wt = g.const_q(wname, q, z["s"], qb)
    else:
        wm = np.array(wf, np.float32); wm[:, od] = 0
        wt = qweight(g, wname, wm, bits)
    if not od:
        return g.qfc(x, wt, sc(kin), sc(kout), name=tag)
    SPLIT.append(f"{tag}{od}")
    n_in = g.shape(x)[-1]
    mask = np.ones(n_in, np.float32); mask[od] = 0
    sel = np.zeros((len(od), n_in), np.float32); sel[np.arange(len(od)), od] = 1
    main = g.qfc(g.mul(x, g.const(f"{tag}.omask", mask)), wt, sc(kin), sc(kout))
    xo = g.fc(x, g.const(f"{tag}.osel", sel))
    yo = g.fc(xo, g.const(f"{tag}.ow", np.ascontiguousarray(np.asarray(wf, np.float32)[:, od])))
    return g.add(main, yo, name=tag)


# rotate_half as a fixed 128x128 matrix (float FC): y = concat(-x[64:], x[:64])
R = np.zeros((HD, HD), np.float32)
for i in range(HD // 2):
    R[i, i + HD // 2] = -1.0
    R[i + HD // 2, i] = 1.0
Rt = g.const("rot", R)

T = a.ntok
if T:
    a.attn_mode = "kqvt"
h = g.input("h", [T or 1, D])
cos = g.input("cos", [T, 1, 1, HD] if T else [1, 1, 1, HD])
sin = g.input("sin", [T, 1, 1, HD] if T else [1, 1, 1, HD])
mask = g.input("mask", [1, 1, T * G, C + T] if T else [1, 1, 1, C + 1])
caches = []
for l in range(L0, L1):
    caches.append((g.input(f"kc{l}", [1, KV, HD, C] if a.attn_mode == "ktvt" else [1, KV, C, HD]),
                   g.input(f"vc{l}", [1, KV, HD, C] if a.attn_mode in ("kqvt", "ktvt") else [1, KV, C, HD])))

wa = a.wbits_attn or a.wbits
qscale = g.const("qscale", np.array([1.0 / np.sqrt(HD)], np.float32))
new_kv = []
for l in range(L0, L1):
    p = f"model.layers.{l}"
    res_in = EMB_AMAX if l == 0 else namax(f"l{l-1}.resid")
    xn = rmsnorm(h, W.get(f"{p}.input_layernorm.weight"), f"l{l}.ln1", res_in)
    q = linear(xn, f"{p}.self_attn.q_proj.weight", wa, f"l{l}.q")
    k = linear(xn, f"{p}.self_attn.k_proj.weight", wa, f"l{l}.k")
    v = linear(xn, f"{p}.self_attn.v_proj.weight", wa, f"l{l}.v")
    if T:
        q = rmsnorm(g.reshape(q, [T, KV, G, HD]), W.get(f"{p}.self_attn.q_norm.weight"), f"l{l}.qn", namax(f"l{l}.q.out"))
        k = rmsnorm(g.reshape(k, [T, KV, 1, HD]), W.get(f"{p}.self_attn.k_norm.weight"), f"l{l}.kn", namax(f"l{l}.k.out"))
        q = g.add(g.mul(q, cos), g.mul(g.fc(q, Rt), sin))                                  # [T,KV,G,HD]
        k = g.add(g.mul(k, cos), g.mul(g.fc(k, Rt), sin))                                  # [T,KV,1,HD]
        kt = g.reshape(g.transpose(k, [1, 0, 2, 3]), [1, KV, T, HD], name=f"k{l}")         # new K, output
        vt = g.reshape(g.transpose(g.reshape(v, [T, KV, HD]), [1, 0, 2]), [1, KV, T, HD], name=f"v{l}")
        new_kv += [kt, vt]
        kc, vc = caches[l - L0]
        qt = g.reshape(g.transpose(g.mul(q, qscale), [1, 0, 2, 3]), [1, KV, T * G, HD])   # rows = t*G+g
        sc_ = g.transpose(g.bmm(kc, qt, adj_y=True), [0, 1, 3, 2])                         # [1,KV,T*G,C]
        s = g.add(g.concat([sc_, g.bmm(qt, kt, adj_y=True)], axis=3), mask)               # [1,KV,T*G,C+T]
        pr = g.softmax(s)
        oc = g.transpose(g.bmm(vc, g.slice(pr, [0, 0, 0, 0], [1, KV, T * G, C]), adj_y=True), [0, 1, 3, 2])
        o = g.add(oc, g.bmm(g.slice(pr, [0, 0, 0, C], [1, KV, T * G, T]), vt))            # [1,KV,T*G,HD]
        o = g.reshape(g.transpose(g.reshape(o, [KV, T, G, HD]), [1, 0, 2, 3]), [T, H * HD])
        o = linear(o, f"{p}.self_attn.o_proj.weight", wa, f"l{l}.o")
        h = g.add(h, o)
        xn = rmsnorm(h, W.get(f"{p}.post_attention_layernorm.weight"), f"l{l}.ln2", max(res_in, namax(f"l{l}.resid")))
        gt = linear(xn, f"{p}.mlp.gate_proj.weight", a.wbits, f"l{l}.g")
        up = linear(xn, f"{p}.mlp.up_proj.weight", a.wbits, f"l{l}.u")
        act = g.mul(g.mul(gt, g.logistic(gt)), up)
        h = g.add(h, linear(act, f"{p}.mlp.down_proj.weight", a.wbits, f"l{l}.d"))
        print(f"layer {l} built (T={T})", flush=True)
        continue
    q = rmsnorm(g.reshape(q, [1, KV, G, HD]), W.get(f"{p}.self_attn.q_norm.weight"), f"l{l}.qn", namax(f"l{l}.q.out"))
    k = rmsnorm(g.reshape(k, [1, KV, 1, HD]), W.get(f"{p}.self_attn.k_norm.weight"), f"l{l}.kn", namax(f"l{l}.k.out"))
    v = g.reshape(v, [1, KV, 1, HD])
    q = g.add(g.mul(q, cos), g.mul(g.fc(q, Rt), sin))
    k = g.add(g.mul(k, cos), g.mul(g.fc(k, Rt), sin), name=f"k{l}")
    v = g.add(v, g.const(f"vz{l}", np.zeros(1, np.float32)), name=f"v{l}")   # named copy for output
    new_kv += [k, v]
    kc, vc = caches[l - L0]
    if a.attn_mode in ("kq", "kqvt", "ktvt"):
        qs_ = g.mul(q, qscale)
        if a.attn_mode == "ktvt":
            sc_ = g.bmm(qs_, kc)                                                      # kcT [1,KV,HD,C] -> [1,KV,G,C]
        else:
            sc_ = g.transpose(g.bmm(kc, qs_, adj_y=True), [0, 1, 3, 2])             # [1,KV,C,G] -> [1,KV,G,C]
        s = g.add(g.concat([sc_, g.bmm(qs_, k, adj_y=True)], axis=3), mask)       # [1,KV,G,C+1]
        pr = g.softmax(s)
        pc = g.slice(pr, [0, 0, 0, 0], [1, KV, G, C])
        if a.attn_mode in ("kqvt", "ktvt"):
            oc = g.transpose(g.bmm(vc, pc, adj_y=True), [0, 1, 3, 2])             # vcT [1,KV,HD,C] x pc^T -> [1,KV,HD,G]
        else:
            oc = g.bmm(pc, vc)
        o = g.add(oc, g.bmm(g.slice(pr, [0, 0, 0, C], [1, KV, G, 1]), v))
    elif a.attn_split:                                                  # no KV copy: concat only the scores
        qs_ = g.mul(q, qscale)
        s = g.add(g.concat([g.bmm(qs_, kc, adj_y=True), g.bmm(qs_, k, adj_y=True)], axis=3), mask)   # [1,KV,G,C+1]
        pr = g.softmax(s)
        o = g.add(g.bmm(g.slice(pr, [0, 0, 0, 0], [1, KV, G, C]), vc), g.bmm(g.slice(pr, [0, 0, 0, C], [1, KV, G, 1]), v))
    else:
        K_all = g.concat([kc, k], axis=2)
        V_all = g.concat([vc, v], axis=2)
        s = g.add(g.bmm(g.mul(q, qscale), K_all, adj_y=True), mask)      # [1,KV,G,C+1]
        o = g.bmm(g.softmax(s), V_all)                                  # [1,KV,G,HD]
    o = linear(g.reshape(o, [1, H * HD]), f"{p}.self_attn.o_proj.weight", wa, f"l{l}.o")
    h = g.add(h, o)
    xn = rmsnorm(h, W.get(f"{p}.post_attention_layernorm.weight"), f"l{l}.ln2", max(res_in, namax(f"l{l}.resid")))
    gt = linear(xn, f"{p}.mlp.gate_proj.weight", a.wbits, f"l{l}.g")
    up = linear(xn, f"{p}.mlp.up_proj.weight", a.wbits, f"l{l}.u")
    act = g.mul(g.mul(gt, g.logistic(gt)), up)
    if os.environ.get("QDBG") == str(l):
        for nm, t in (("xn2", xn), ("g", gt), ("u", up), ("act", act)):
            g.output(g.add(t, g.const(f"dbz{nm}", np.zeros(1, np.float32)), name=f"dbg_{nm}"))
    h = g.add(h, linear(act, f"{p}.mlp.down_proj.weight", a.wbits, f"l{l}.d"))
    print(f"layer {l} built", flush=True)

for t in new_kv:
    g.output(t)
if a.no_head:
    g.output(g.add(h, g.const("hz", np.zeros(1, np.float32)), name="hout"))     # raw residual for the next part
else:
    if T and T > 1:
        h = g.slice(h, [T - 1, 0], [1, D])
    hn = rmsnorm(h, W.get("model.norm.weight"), "norm", namax(f"l{L-1}.resid"))
    head = "lm_head.weight" if W.has("lm_head.weight") else "model.embed_tokens.weight"
    hb = a.wbits_head or a.wbits
    if a.qdir and os.path.exists(os.path.join(a.qdir, head + ".npz")):
        z = np.load(os.path.join(a.qdir, head + ".npz")); hq, hs = z["q"], z["s"]
        hb = 4 if hq.min() >= -8 and hq.max() <= 7 else 8
    else:
        wfull = W.get(head); qmax = 7 if hb == 4 else 127
        hs = (np.abs(wfull).max(1) / qmax).astype(np.float32); hs[hs == 0] = 1e-8
        hq = np.clip(np.round(wfull / hs[:, None]), -qmax - 1, qmax).astype(np.int8)
    NCH = 4                                    # MDLA: every dimension must be <= 65535
    step = (V + NCH - 1) // NCH
    xq = g.quantize(hn, sc("head.in"))
    for ci in range(NCH):
        r0, r1 = ci * step, min(V, (ci + 1) * step)
        wt = g.const_q(f"head{ci}", hq[r0:r1], hs[r0:r1], hb)
        g.output(g.dequantize(g.fc_q(xq, wt, sc("head.out")), name=f"logits{ci}"))
data = g.serialize()
open(a.out, "wb").write(data)
print("hybrid fp16 x int8:", HYB)
print("outlier split:", len(SPLIT), SPLIT[:12])
print(f"{a.out}: layers {L0}..{L1-1}, ctx {C}, {len(g.ops)} ops, {len(data)/1e6:.0f} MB")
