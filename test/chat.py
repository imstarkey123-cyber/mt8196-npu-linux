#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""chat.py — terminal chat with Qwen3 running on the MediaTek NPU (via npu_chatd).

  chat.py [--model PREFIX] [--temp 0.7] [--topk 20] [--topp 0.8] [--max 400] [--system TEXT]

Commands inside the chat:  /new — new dialog,  /temp X — temperature (0 = greedy),  /exit — quit.
"""
import argparse
import os
import readline  # noqa: F401  (line editing / history for input())
import subprocess
import sys
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
IM_END, EOT = 151645, 151643

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None, help="DLA prefix: PREFIX{A,B1,B2}.dla (default: g6 if present, else s6)")
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--topk", type=int, default=20)
ap.add_argument("--topp", type=float, default=0.8)
ap.add_argument("--max", type=int, default=400, help="max new tokens per answer")
ap.add_argument("--system", default="")
a = ap.parse_args()

prefix = a.model or ("g6" if os.path.exists(os.path.join(HERE, "g6A.dla")) else "s6")
parts = ",".join(os.path.join(HERE, f"{prefix}{p}.dla") for p in ("A", "B1", "B2"))
tok = Tokenizer.from_file(os.path.join(HERE, "tokenizer.json"))
lib = os.path.join(HERE, "..", "lib")
print(f"Loading the model ({prefix}) into the NPU…", flush=True)
proc = subprocess.Popen([os.path.join(lib, "ld-linux-aarch64.so.1"), "--library-path", lib,
                         os.path.join(HERE, "npu_chatd"), parts, os.path.join(HERE, "emb.f16")],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
ready = proc.stdout.readline().split()
if not ready or ready[0] != "READY":
    sys.exit("npu_chatd did not start")
CTX = int(ready[1])
pos = 0


def send(line):
    proc.stdin.write(line + "\n"); proc.stdin.flush()


def reset():
    global pos
    send("R"); proc.stdout.readline(); pos = 0


def turn_text(q, first):
    head = ""
    if first:
        if a.system:
            head = f"<|im_start|>system\n{a.system}<|im_end|>\n"
    else:
        head = "<|im_end|>\n"                     # close the previous answer (stop token is not in the cache)
    return head + f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def answer(ids):
    global pos
    send(f"G {a.max} {a.temp} {a.topk} {a.topp} " + " ".join(map(str, ids)))
    out, shown = [], ""
    while True:
        f = proc.stdout.readline().split()
        if not f:
            sys.exit("\nnpu_chatd exited")
        if f[0] == "T":
            t = int(f[1])
            if t in (IM_END, EOT):
                continue
            out.append(t)
            s = tok.decode(out, skip_special_tokens=True)
            if not s.endswith("�"):            # wait for the rest of a multi-byte character
                print(s[len(shown):], end="", flush=True); shown = s
        elif f[0] == "E":
            if f[1] == "OVERFLOW":
                pos = int(f[2]); print("\n[context full]"); return
            npr, prms, ng, gms, pos = int(f[1]), float(f[2]), int(f[3]), float(f[4]), int(f[5])
            print(f"\n\033[2m[{npr} prompt tok in {prms/1000:.1f} s, {ng} answer tok, "
                  f"{ng/(gms/1000) if gms else 0:.1f} tok/s, context {pos}/{CTX}]\033[0m")
            return


print(f"Ready. Context {CTX} tokens. Commands: /new, /temp X, /exit")
first = True
while True:
    try:
        q = input("\n\033[1m> \033[0m").strip()
    except (EOFError, KeyboardInterrupt):
        print(); break
    if not q:
        continue
    if q in ("/exit", "/quit"):
        break
    if q == "/new":
        reset(); first = True; print("[new dialog]"); continue
    if q.startswith("/temp"):
        try:
            a.temp = float(q.split()[1]); print(f"[temperature {a.temp}]")
        except (IndexError, ValueError):
            print("[example: /temp 0.7]")
        continue
    ids = tok.encode(turn_text(q, first), add_special_tokens=False).ids
    if pos + len(ids) + a.max > CTX:
        if not first:
            print("[context almost full — starting a new dialog]")
        reset(); first = True
        ids = tok.encode(turn_text(q, True), add_special_tokens=False).ids
        if len(ids) + 16 > CTX:
            print("[question too long]"); continue
    answer(ids)
    first = False
proc.stdin.close(); proc.wait()
