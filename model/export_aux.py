#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""export_aux.py MODEL_DIR OUTDIR — emb.f16 (embedding table fp16) and vocab.bin (raw bytes per token id)."""
import os
import sys
import numpy as np
from tokenizers import Tokenizer
import qwen_weights

d, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
W = qwen_weights.Weights(d)
V = W.cfg["vocab_size"]
W.get("model.embed_tokens.weight").astype(np.float16).tofile(os.path.join(out, "emb.f16"))

# GPT-2 byte-level mapping (unicode char -> byte)
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
with open(os.path.join(out, "vocab.bin"), "wb") as f:
    for i in range(V):
        s = tok.id_to_token(i)
        if s is None:
            raw = b""
        elif s.startswith("<|") and s.endswith("|>"):
            raw = b""                                   # special tokens: print nothing
        else:
            raw = bytes(u2b.get(ch, ord("?")) for ch in s)
        f.write(len(raw).to_bytes(2, "little") + raw)
print("emb.f16, vocab.bin ->", out)
