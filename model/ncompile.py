#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""ncompile.py — compile a model with MediaTek's nir-compilation-service and SAVE the DLA.

  ncompile.py <model.tflite|.mlir> <out.dla> [compiler options...]
  env NEURON_PKG = dir containing mtk_neuron/{bin,lib} (unpacked mtk_neuron wheel)

The stock mtk-neuron-tflite CLI throws the result away; this one writes it to a file and prints the log.
The service runs on 127.0.0.1 only and is killed afterwards.
"""
import json
import os
import random
import socket
import subprocess
import sys
import time

import requests

model, out, opts = sys.argv[1], sys.argv[2], " ".join(sys.argv[3:])
kind = 1 if model.endswith(".mlir") else (2 if model.endswith(".nur") else 4)
pkg = os.environ.get("NEURON_PKG", os.path.expanduser("~/neuropilot/neuron"))
svc = os.path.join(pkg, "mtk_neuron", "bin", "nir-compilation-service")
env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(pkg, "mtk_neuron", "lib"))


def up(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return True
    except OSError:
        return False


port = random.randint(32000, 64000)
p = subprocess.Popen([svc, "-p", str(port)], env=env, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL)
try:
    t0 = time.time()
    while not up(port):
        if p.poll() is not None:
            sys.exit("service died: " + p.stderr.read().decode(errors="replace"))
        if time.time() - t0 > 30:
            sys.exit("service timeout")
        time.sleep(0.2)
    url = f"http://127.0.0.1:{port}"
    print("service version:", requests.get(url + "/hello").json().get("version"))
    # the stock CLI passes "<model path> <options>" as optionsStr; keep the same convention
    params = {"optionsStr": f"{model} {opts}".strip(), "modelKind": kind}
    r = requests.post(url + "/compile", files={"file": (None, open(model, "rb").read(), "application/octet-stream"),
                                               "params": (None, json.dumps(params), "application/json")})
    r.raise_for_status()
    tok = r.json()["token"]
    t0 = time.time()
    while True:
        try:
            st = requests.get(f"{url}/status/{tok}").json()
        except requests.exceptions.ConnectionError:
            p.wait(); sys.exit("SERVICE CRASHED rc=%s: %s" % (p.returncode, p.stderr.read().decode(errors="replace")[-2000:]))
        if st["status"] in ("Complete", "Error"):
            break
        time.sleep(0.5)
    log = st.get("log", "")
    if log.strip():
        print(log.rstrip())
    if st["status"] == "Error":
        sys.exit("COMPILE ERROR")
    dla = requests.get(f"{url}/result/{tok}").content
    open(out, "wb").write(dla)
    print(f"OK {out}: {len(dla)/1e6:.2f} MB, {time.time()-t0:.1f}s, options: {st.get('optionsStr')}")
finally:
    p.kill()
    p.wait()
