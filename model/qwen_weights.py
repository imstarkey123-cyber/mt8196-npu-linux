# SPDX-License-Identifier: GPL-2.0
"""qwen_weights.py — read HF safetensors (bf16) without torch; random stand-in for tests."""
import json
import os
import numpy as np

_DT = {"BF16": (np.uint16, 2), "F16": (np.float16, 2), "F32": (np.float32, 4)}


class Weights:
    def __init__(self, d):
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        self.cfg.setdefault("head_dim", self.cfg["hidden_size"] // self.cfg["num_attention_heads"])
        self.index = {}
        for f in sorted(os.listdir(d)):
            if not f.endswith(".safetensors"):
                continue
            path = os.path.join(d, f)
            with open(path, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                hdr = json.loads(fh.read(n))
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.index[k] = (path, 8 + n, v)

    def has(self, k):
        return k in self.index

    def get(self, k):
        path, base, v = self.index[k]
        dt, _ = _DT[v["dtype"]]
        s, e = v["data_offsets"]
        raw = np.memmap(path, dtype=dt, mode="r", offset=base + s, shape=(int((e - s) / np.dtype(dt).itemsize),))
        if v["dtype"] == "BF16":
            arr = (raw.astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.asarray(raw, np.float32)
        return arr.reshape(v["shape"])


class RandomWeights:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(0)
        D, F, H, KV, HD = (cfg[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                             "num_key_value_heads", "head_dim"))
        self.shapes = {"q_proj": (H * HD, D), "k_proj": (KV * HD, D), "v_proj": (KV * HD, D),
                       "o_proj": (D, H * HD), "gate_proj": (F, D), "up_proj": (F, D), "down_proj": (D, F),
                       "embed_tokens": (cfg["vocab_size"], D), "q_norm": (HD,), "k_norm": (HD,)}

    def has(self, k):
        return k != "lm_head.weight"

    def get(self, k):
        for s, shp in self.shapes.items():
            if f".{s}." in k or k.startswith(f"model.{s}"):
                if len(shp) == 1:
                    return np.ones(shp, np.float32)
                return (self.rng.standard_normal(shp, dtype=np.float32) * 0.02)
        return np.ones(self.cfg["hidden_size"], np.float32)      # norms
