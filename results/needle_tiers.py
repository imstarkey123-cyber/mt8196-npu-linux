#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""needle_tiers.py — tiered engine check: short dialog -> long "needle" documents (tier switches) -> short again.

  needle_tiers.py TIERS SIZES      e.g.  4095:d4k:p4k,10239:d10k:p10k,16383:d16k:p16k  8000,14000
  env NPU_DIR (default ~/Projects/llm/npu): lib/, qwen/ (emb.f16, tokenizer.json), qwen4k/ (*.dla), npu_chatd3

For each size, a synthetic Russian document with a 4-digit code hidden at 10/50/90 % depth; the model must
return the code. The prompts are Russian on purpose (the evaluation in the report is Russian-language).
Prints prefill/generation speed per run; the engine prints its tier switches to stderr.
"""
import os, subprocess, time, random, sys
from tokenizers import Tokenizer
N = os.environ.get("NPU_DIR", os.path.expanduser("~/Projects/llm/npu")); Q = N + "/qwen"; L = N + "/lib"; M = N + "/qwen4k"
tok = Tokenizer.from_file(Q + "/tokenizer.json")
tiers = sys.argv[1].split(",")          # e.g. 4095:d4k:p4k,10239:d10k:p10k
sizes = [int(x) for x in sys.argv[2].split(",")]   # doc sizes in tokens
random.seed(7)
facts = ["В городе {} работает {} библиотек и {} школ.", "Река {} имеет длину {} километров и {} притоков.",
         "Компания {} основана в {} году, в ней {} сотрудников.", "На складе {} хранится {} ящиков и {} поддонов."]
names = ["Альфа", "Бета", "Гамма", "Дельта", "Омега", "Сигма", "Каппа", "Лямбда", "Тета", "Зета"]
def filler(n):
    out, cnt = [], 0
    while cnt < n:
        s = random.choice(facts).format(random.choice(names) + str(random.randint(1, 999)), random.randint(2, 2000), random.randint(2, 300))
        out.append(s); cnt += len(tok.encode(" " + s, add_special_tokens=False).ids)
    return " ".join(out)
args = []
for t in tiers:
    c, d, p = t.split(":")
    args.append(c + ":" + ",".join(f"{M}/{d}{x}.dla" for x in ("A", "B1", "B2")) + ":" + ",".join(f"{M}/{p}{x}.dla" for x in ("A", "B1", "B2")))
eng = subprocess.Popen([L + "/ld-linux-aarch64.so.1", "--library-path", L, N + "/npu_chatd3", Q + "/emb.f16"] + args,
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
print("engine:", eng.stdout.readline().strip(), flush=True)
def run(text, maxnew):
    eng.stdin.write("R\n"); eng.stdin.flush(); eng.stdout.readline()
    ids = tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids
    t0 = time.time()
    eng.stdin.write(f"G {maxnew} 0 1 1 " + " ".join(map(str, ids)) + "\n"); eng.stdin.flush(); out = []
    while True:
        f = eng.stdout.readline().split()
        if f[0] == "T": out.append(int(f[1]))
        else: break
    wall = time.time() - t0
    if f[1] == "OVERFLOW": return len(ids), None, "OVERFLOW", wall
    npr, prms, ng, gms = int(f[1]), int(f[2]), int(f[3]), int(f[4])
    return npr, (npr / (prms / 1000), ng / max(gms / 1000, 1e-3), ng), tok.decode(out, skip_special_tokens=True), wall
r = run("Сколько будет 17*23? Ответь только числом.", 20); print("short:", r[0], "tok", r[1], repr(r[2]), flush=True)   # r[1] = (prefill tok/s, gen tok/s, generated tokens)
for n in sizes:
    for depth in (0.1, 0.5, 0.9):
        code = str(random.randint(1000, 9999))
        doc = filler(int(n * depth)) + f" Секретный код доступа к архиву — {code}. " + filler(int(n * (1 - depth)))
        npr, sp, ans, wall = run(f"Прочитай текст и ответь на вопрос.\n\n{doc}\n\nВопрос: какой секретный код доступа к архиву? Ответь только числом.", 12)
        ok = code in ans
        print(f"doc~{n} depth {depth}: prompt {npr} tok, wall {wall:.1f}s, prefill {sp[0]:.0f} tok/s, gen {sp[1]:.1f} tok/s ({sp[2]} tok), code {code} answer {ans!r} {'OK' if ok else 'FAIL'}", flush=True)
    # decode speed with a filled context: long answer
    doc = filler(n)
    npr, sp, ans, wall = run(f"{doc}\n\nПерепиши первые десять предложений этого текста.", 200)
    print(f"doc~{n} long answer: prompt {npr}, gen {sp[2]} tok at {sp[1]:.2f} tok/s, wall {wall:.1f}s", flush=True)
r = run("Сколько будет 17*23? Ответь только числом.", 20); print("short again:", r[0], "tok", r[1], repr(r[2]), flush=True)
eng.stdin.close(); eng.wait()
