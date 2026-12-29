#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""qwen_ref.py — numpy reference of Qwen3 over a whole token sequence (layer by layer, low RAM).

  qwen_ref.py --model DIR --text FILE [--wbits 16|8|4] [--wbits-attn N] [--wbits-head N]
              [--act16] [--calib scales.json] [--tokens N]

Prints mean NLL / perplexity of next-token prediction on the text.
--calib writes absmax of every linear layer's input/output (keys like l3.q.in, l3.q.out, head.in).
--act16 simulates int16 activation quantization at linear inputs/outputs using scales from --scales.
"""
import argparse
import json
import numpy as np
import qwen_weights

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--text", required=True)
ap.add_argument("--tokens", type=int, default=256)
ap.add_argument("--wbits", type=int, default=16)
ap.add_argument("--wbits-attn", type=int, default=0)
ap.add_argument("--wbits-head", type=int, default=0)
ap.add_argument("--calib")
ap.add_argument("--scales")
ap.add_argument("--qdir")
ap.add_argument("--act16", action="store_true")
ap.add_argument("--sim", help="simulate the NPU weight scheme using this scales json (outlier split + int8 hybrids)")
ap.add_argument("--hyb-in", type=float, default=300)
ap.add_argument("--hyb-out", type=float, default=200)
a = ap.parse_args()

from tokenizers import Tokenizer
tok = Tokenizer.from_file(f"{a.model}/tokenizer.json")
ids = tok.encode(open(a.text).read()).ids[: a.tokens]
T = len(ids)
W = qwen_weights.Weights(a.model)
c = W.cfg
D, H, KV, HD, EPS = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["rms_norm_eps"]
L, G = c["num_hidden_layers"], H // KV
absmax = {}
import os
OUTR, OMAX = float(os.environ.get('OUTR', '16')), int(os.environ.get('OMAX', '16'))
scales = json.load(open(a.scales)) if a.scales else None
SIM = json.load(open(a.sim)) if a.sim else None


def quantw(w, bits):
    if bits >= 16:
        return w
    qmax = 7 if bits == 4 else 127
    s = np.abs(w).max(1, keepdims=True) / qmax
    s[s == 0] = 1e-8
    return np.clip(np.round(w / s), -qmax - 1, qmax) * s


def q16(x, tag):
    if not a.act16:
        return x
    s = max(scales[tag], 1e-6) / 32767
    return np.clip(np.round(x / s), -32768, 32767) * s


def linear(x, name, bits, tag):
    absmax[tag + ".in"] = max(absmax.get(tag + ".in", 0), float(np.abs(x).max()))
    import os
    if a.qdir and os.path.exists(f"{a.qdir}/{name}.npz"):
        z = np.load(f"{a.qdir}/{name}.npz"); wq = z["q"].astype(np.float32) * z["s"][:, None]
    elif SIM is not None:
        od = SIM.get(tag + ".od", [])
        kin, kout = (tag + ".min", tag + ".mout") if od else (tag + ".in", tag + ".out")
        wf = W.get(name).astype(np.float32)
        if SIM.get(kin, 0) > a.hyb_in or SIM.get(kout, 0) > a.hyb_out:
            wq = quantw(wf, 8)
        else:
            wm = wf.copy(); wm[:, od] = 0; wq = quantw(wm, bits); wq[:, od] = wf[:, od]
    else:
        wq = quantw(W.get(name), bits)
    y = q16(x, tag + ".in") @ wq.T
    absmax[tag + ".out"] = max(absmax.get(tag + ".out", 0), float(np.abs(y).max()))
    if a.calib:                                   # outlier input dims (split off into a tiny fp16 FC on the NPU)
        pd = np.abs(x).reshape(-1, x.shape[-1]).max(0)
        thr = OUTR * np.median(pd)
        od = [int(i) for i in np.argsort(-pd)[:OMAX] if pd[i] > thr]
        absmax[tag + ".od"] = od
        xm = x.copy(); xm[..., od] = 0
        absmax[tag + ".min"] = float(np.abs(xm).max())
        absmax[tag + ".mout"] = float(np.abs(xm @ wq.T).max())
    return q16(y, tag + ".out")


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


inv = 1.0 / (c["rope_theta"] ** (np.arange(0, HD, 2) / HD))
ang = np.arange(T)[:, None] * inv[None, :]
cos = np.cos(np.concatenate([ang, ang], -1)).astype(np.float32)   # [T,HD]
sin = np.sin(np.concatenate([ang, ang], -1)).astype(np.float32)


def rope(x):                                     # x [T, n, HD]
    rot = np.concatenate([-x[..., HD // 2:], x[..., : HD // 2]], -1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


wa = a.wbits_attn or a.wbits
h = W.get("model.embed_tokens.weight")[ids].astype(np.float32)
mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
for l in range(L):
    p = f"model.layers.{l}"
    xn = rms(h, W.get(f"{p}.input_layernorm.weight"))
    q = linear(xn, f"{p}.self_attn.q_proj.weight", wa, f"l{l}.q").reshape(T, H, HD)
    k = linear(xn, f"{p}.self_attn.k_proj.weight", wa, f"l{l}.k").reshape(T, KV, HD)
    v = linear(xn, f"{p}.self_attn.v_proj.weight", wa, f"l{l}.v").reshape(T, KV, HD)
    q = rope(rms(q, W.get(f"{p}.self_attn.q_norm.weight")))
    k = rope(rms(k, W.get(f"{p}.self_attn.k_norm.weight")))
    kr, vr = np.repeat(k, G, 1), np.repeat(v, G, 1)                 # [T,H,HD]
    s = np.einsum("thd,shd->hts", q, kr) / np.sqrt(HD) + mask
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    o = np.einsum("hts,shd->thd", s, vr).reshape(T, H * HD)
    h = h + linear(o, f"{p}.self_attn.o_proj.weight", wa, f"l{l}.o")
    xn = rms(h, W.get(f"{p}.post_attention_layernorm.weight"))
    g_ = linear(xn, f"{p}.mlp.gate_proj.weight", a.wbits, f"l{l}.g")
    u = linear(xn, f"{p}.mlp.up_proj.weight", a.wbits, f"l{l}.u")
    h = h + linear(g_ / (1 + np.exp(-g_)) * u, f"{p}.mlp.down_proj.weight", a.wbits, f"l{l}.d")
    absmax[f"l{l}.resid"] = float(np.abs(h).max())
hn = rms(h, W.get("model.norm.weight"))
head = "lm_head.weight" if W.has("lm_head.weight") else "model.embed_tokens.weight"
logits = linear(hn, head, a.wbits_head or a.wbits, "head")
lp = logits - logits.max(-1, keepdims=True)
lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
nll = -lp[np.arange(T - 1), ids[1:]].mean()
top1 = (logits[:-1].argmax(-1) == np.array(ids[1:])).mean()
print(f"T={T} wbits={a.wbits} attn={wa} head={a.wbits_head or a.wbits} act16={a.act16}: "
      f"NLL {nll:.4f}  PPL {np.exp(nll):.2f}  top1 {top1*100:.1f}%  max|resid| {max(v for k, v in absmax.items() if k.endswith('resid')):.0f}")
if a.calib:
    json.dump(absmax, open(a.calib, "w"), indent=0)
    print("calibration ->", a.calib)
