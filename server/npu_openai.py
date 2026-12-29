#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""npu_openai.py — one OpenAI-compatible endpoint for all local models of navi (for Alpaca's "OpenAI Compatible Instance").

  GET  /v1/models              Qwen3-4B on the NPU + every model of the local Ollama store
  POST /v1/chat/completions    stream / non-stream; response_format json -> JSON answer; tools ignored

NPU model: the npu_chatd3 engine is started on the first request and stopped after NPU_IDLE seconds without requests;
requests are served one at a time; the engine keeps the KV cache and a new request reuses the longest common prefix.
Other models are forwarded to a private Ollama server (same model store as Alpaca, own port) with Alpaca's settings:
no thinking, num_ctx 16384, keep_alive 300 s. Memory: the NPU engine and a CPU model are never loaded at the same time
(switching backends unloads the other one, including models loaded by Alpaca's own managed Ollama).
"""
import ast
import http.client, json, os, re, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from tokenizers import Tokenizer

HOME = os.path.expanduser("~")
BASE = os.environ.get("NPU_DIR", f"{HOME}/Projects/llm/npu")
Q = f"{BASE}/qwen"; LIB = f"{BASE}/lib"; MD = os.environ.get("NPU_MODEL_DIR", f"{BASE}/qwen4k")
ENGINE = os.environ.get("NPU_ENGINE", f"{BASE}/npu_chatd3")
MODEL_ID = os.environ.get("NPU_MODEL_ID", "qwen3-4b-npu")
HOST, PORT = os.environ.get("NPU_HOST", "127.0.0.1"), int(os.environ.get("NPU_PORT", "8091"))
IDLE = int(os.environ.get("NPU_IDLE", "300"))
TIERS = os.environ.get("NPU_TIERS", "4095:d4k:p4k,10239:d10k:p10k,16383:d16k:p16k")
IM_END, EOT = 151645, 151643
OLL_DIR = os.environ.get("OLLAMA_DIR", f"{HOME}/.var/app/com.jeffser.Alpaca/data/ollama_installation")
OLL_MODELS = os.environ.get("OLLAMA_MODELS", f"{HOME}/.var/app/com.jeffser.Alpaca/data/.ollama/models")
OLL_PORT = int(os.environ.get("GW_OLLAMA_PORT", "11436"))
OLL_OTHER = [int(x) for x in os.environ.get("GW_OLLAMA_OTHER", "11435").split(",") if x]   # Alpaca's managed Ollama
OLL_CTX = int(os.environ.get("GW_NUM_CTX", "16384")); OLL_KEEP = os.environ.get("GW_KEEP_ALIVE", "300s")
_ob = f"{OLL_DIR}/bin/ollama"   # on navi bin/ollama is a wrapper script and the real binary is bin/ollama.real
OLL_BIN = os.environ.get("GW_OLLAMA_BIN") or (_ob + ".real" if os.path.exists(_ob + ".real") else _ob)
OLL_LOG = os.environ.get("GW_OLLAMA_LOG", "/tmp/npu_gw_ollama.log")
# language of the few texts the gateway adds itself (chat title fallback, tool-result label, JSON hint): en | ru
TXT = {"en": {"tool": "Tool result:", "title": "New chat", "json": "Reply with a JSON object only, with the keys {keys}, no explanations."},
       "ru": {"tool": "Результат инструмента:", "title": "Новый чат", "json": "Ответь только JSON-объектом с ключами {keys}, без пояснений."}
       }[os.environ.get("GW_LANG", "en")]

tok = Tokenizer.from_file(f"{Q}/tokenizer.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Engine:
    def __init__(self):
        self.p = None; self.cache = []; self.ctx = 0; self.last = time.time(); self.load_ms = 0
        self.lock = threading.Lock()

    def tier_args(self):
        out = []
        for t in TIERS.split(","):
            c, d, p = t.split(":")
            dec = ",".join(f"{MD}/{d}{x}.dla" for x in ("A", "B1", "B2"))
            pre = ",".join(f"{MD}/{p}{x}.dla" for x in ("A", "B1", "B2"))
            if os.path.exists(f"{MD}/{d}A.dla"):
                out.append(f"{c}:{dec}:{pre}" if os.path.exists(f"{MD}/{p}A.dla") else f"{c}:{dec}")
        return out

    def start(self):
        if self.p and self.p.poll() is None:
            return
        t0 = time.time()
        self.p = subprocess.Popen([f"{LIB}/ld-linux-aarch64.so.1", "--library-path", LIB, ENGINE, f"{Q}/emb.f16"] + self.tier_args(),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        r = self.p.stdout.readline().split()
        if not r or r[0] != "READY":
            self.p = None; raise RuntimeError("NPU engine failed to start")
        self.ctx = int(r[1]); self.cache = []; self.load_ms = (time.time() - t0) * 1000
        log(f"engine started in {time.time() - t0:.1f}s, max ctx {self.ctx}")

    def stop(self, why="idle"):
        if self.p:
            try: self.p.stdin.close(); self.p.wait(10)
            except Exception: self.p.kill()
            self.p = None; self.cache = []
            log(f"engine stopped ({why})")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def generate(self, ids, maxnew, temp, topk, topp, on_token, cancelled):
        """feed ids (full prompt), stream tokens to on_token(id); returns (n_gen, finish, stats)"""
        was = bool(self.p and self.p.poll() is None)
        self.start()
        load_ms = 0 if was else self.load_ms
        n = 0
        while n < len(ids) and n < len(self.cache) and ids[n] == self.cache[n]:
            n += 1
        if n == len(ids):
            n -= 1                                      # at least one token must be fed to get logits
        if n < len(self.cache):
            self.send(f"P {n}"); self.p.stdout.readline()
        new = ids[n:]
        self.send(f"G {maxnew} {temp} {topk} {topp} " + " ".join(map(str, new)))
        gen, stopped = [], False
        while True:
            f = self.p.stdout.readline().split()
            if not f:
                self.p = None; self.cache = []; raise RuntimeError("NPU engine exited")
            if f[0] == "T":
                t = int(f[1])
                if t in (IM_END, EOT):
                    continue
                gen.append(t)
                if not stopped and (on_token(t) is False or cancelled()):
                    self.send("S"); stopped = True
            elif f[0] == "E":
                if f[1] == "OVERFLOW":
                    self.cache = (ids[:n] + new + gen)[:int(f[2])]
                    return gen, "length", {}
                npr, prms, ng, gms, pos = int(f[1]), float(f[2]), int(f[3]), float(f[4]), int(f[5])
                self.cache = (ids[:n] + new + gen)[:pos]
                fin = "length" if ng >= maxnew else "stop"
                return gen, fin, dict(reused=n, prefill=npr, prefill_ms=prms, gen=ng, gen_ms=gms, load_ms=load_ms)


E = Engine()


def idle_watch():
    while True:
        time.sleep(10)
        if E.p and time.time() - E.last > IDLE and E.lock.acquire(blocking=False):
            try:
                if time.time() - E.last > IDLE: E.stop()
            finally:
                E.lock.release()


def text_of(c):
    if isinstance(c, str): return c
    if isinstance(c, list): return "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in (None, "text"))
    return "" if c is None else str(c)


def build_prompt(msgs, think=False):
    parts = []
    for m in msgs:
        role = m.get("role", "user"); c = text_of(m.get("content"))
        if role == "assistant":
            c = re.sub(r"<think>.*?</think>\s*", "", c, flags=re.S)
        elif role == "tool":
            role, c = "user", TXT["tool"] + "\n" + c
        elif role not in ("system", "user"):
            role = "user"
        parts.append(f"<|im_start|>{role}\n{c}<|im_end|>\n")
    head = "<|im_start|>assistant\n" + ("" if think else "<think>\n\n</think>\n\n")
    return parts, head


def fit(msgs, maxnew, ctx):
    """drop the oldest non-system messages (keep the last one) until prompt + answer fits the context"""
    msgs = list(msgs)
    while True:
        parts, head = build_prompt(msgs)
        ids = tok.encode("".join(parts) + head, add_special_tokens=False).ids
        if len(ids) + maxnew <= ctx or sum(m.get("role") != "system" for m in msgs) <= 1:
            return ids, msgs
        for i, m in enumerate(msgs):
            if m.get("role") != "system":
                del msgs[i]; break


# ---------------------------------------------------------------- Ollama backend (CPU models)
class Ollama:
    def __init__(self):
        self.p = None; self.lock = threading.Lock()

    @staticmethod
    def up(port):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/api/version"); ok = c.getresponse().status == 200; c.close(); return ok
        except Exception:
            return False

    def ensure(self):
        with self.lock:
            if self.p and self.p.poll() is None and self.up(OLL_PORT):
                return
            if self.p and self.p.poll() is None:
                self.p.kill()
            env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{OLL_PORT}", OLLAMA_MODELS=OLL_MODELS, OLLAMA_MAX_LOADED_MODELS="1",
                       OLLAMA_KEEP_ALIVE=OLL_KEEP, LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"reasoning_effort":"low"}')
            self.p = subprocess.Popen([OLL_BIN, "serve"], env=env, stdout=open(OLL_LOG, "ab"), stderr=subprocess.STDOUT)
            for _ in range(150):
                if self.up(OLL_PORT): log(f"ollama started on port {OLL_PORT}"); return
                time.sleep(0.1)
            raise RuntimeError("Ollama did not start")

    @staticmethod
    def call(port, method, path, body=None, timeout=10):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        r = c.getresponse(); d = r.read(); c.close()
        return json.loads(d or b"{}")

    def models(self):
        try:
            self.ensure()
            return sorted(m["name"] for m in self.call(OLL_PORT, "GET", "/api/tags").get("models", []))
        except Exception as e:
            log("ollama models:", e); return []

    def unload_all(self):
        for port in [OLL_PORT] + OLL_OTHER:
            if not self.up(port):
                continue
            try:
                for m in self.call(port, "GET", "/api/ps").get("models", []):
                    self.call(port, "POST", "/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=60)
                    log(f"unloaded {m['name']} from ollama:{port}")
            except Exception as e:
                log("unload:", e)


O = Ollama()


class Backends:
    """the NPU engine and Ollama models are never in memory together"""
    def __init__(self):
        self.cv = threading.Condition(); self.mode = None; self.active = 0

    def enter(self, mode):
        with self.cv:
            while self.active and self.mode != mode:
                self.cv.wait()
            if self.mode != mode:
                if mode == "npu":
                    O.unload_all()
                else:
                    with E.lock: E.stop("switch to CPU model")
                    O.unload_all() if self.mode is None else None
                self.mode = mode
            self.active += 1

    def leave(self):
        with self.cv:
            self.active -= 1; self.cv.notify_all()


B = Backends()


def oll_messages(msgs):
    out = []
    for m in msgs:
        role, c, imgs = m.get("role", "user"), m.get("content"), []
        if isinstance(c, list):
            txt = []
            for part in c:
                if not isinstance(part, dict): continue
                if part.get("type") in (None, "text"): txt.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    u = (part.get("image_url") or {}).get("url", "")
                    if u.startswith("data:") and "," in u: imgs.append(u.split(",", 1)[1])
            c = "".join(txt)
        if role == "assistant" and c:
            c = re.sub(r"<think>.*?</think>\s*", "", c, flags=re.S)
        o = {"role": role if role in ("system", "user", "assistant", "tool") else "user", "content": c or ""}
        if m.get("images"): imgs += [i.split(",", 1)[-1] for i in m["images"] if isinstance(i, str)]
        if imgs: o["images"] = imgs
        out.append(o)
    return out


TITLE_MARK = "Generate a title for this prompt:"


def chat_title(req):
    """Alpaca asks for a chat title with a fixed prompt in a separate request that arrives together with the answer request.
    Generating it with the model would queue it before the answer (one request at a time per backend; thinking models spend
    hundreds of tokens on it), so the title is made from the user's first message instead."""
    msgs = req.get("messages") or []
    if not msgs: return None
    last = text_of(msgs[-1].get("content"))
    if TITLE_MARK not in last: return None
    t = last.split(TITLE_MARK, 1)[1].strip()
    # Alpaca formats the message content with str(): a multipart message arrives as "[{'type': 'text', 'text': '...'}]"
    if t.startswith("[") and t.endswith("]"):
        try:
            parts = ast.literal_eval(t)
            if isinstance(parts, list):
                t = text_of(parts)
        except (ValueError, SyntaxError):
            found = re.findall(r"""'text':\s*(['"])(.*?)(?<!\\)\1""", t, flags=re.S)
            if found:
                t = " ".join(x[1] for x in found)
    elif t.startswith("[{"):
        found = re.findall(r"""'text':\s*(['"])(.*)""", t, flags=re.S)
        if found:
            t = found[0][1]
    t = " ".join(t.split())
    sents = re.split(r"(?<=[.!?…])\s", t)
    t = sents[0]
    for nxt in sents[1:]:                      # "Hi! Tell me about yourself": a greeting alone is a poor title
        if len(t.strip(" .!?…")) >= 15:
            break
        t += " " + nxt
    t = t.strip(" .!?…:;,\"'«»")
    if len(t) > 40:
        t = t[:40].rsplit(" ", 1)[0] + "…"
    return (t[:1].upper() + t[1:]) if t else TXT["title"]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        try:
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError):
            log("client closed the connection before the answer was sent")

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            data = [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "npu"}]
            data += [{"id": m, "object": "model", "created": 0, "owned_by": "ollama"} for m in O.models()]
            return self._json(200, {"object": "list", "data": data})
        if self.path.rstrip("/") in ("", "/health"):
            return self._json(200, {"status": "ok", "loaded": bool(E.p)})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") == "/admin/unload":        # free memory: stop the NPU engine and unload Ollama models
            with E.lock: E.stop("admin")
            O.unload_all(); return self._json(200, {"status": "unloaded"})
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            return self._json(404, {"error": {"message": "not found"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception as e:
            return self._json(400, {"error": {"message": f"bad json: {e}"}})
        title = chat_title(req)
        if title is not None:                     # Alpaca's chat-title request: answer at once, never queue it before the answer
            return self.title_reply(req, title)
        if req.get("model") and req.get("model") != MODEL_ID:
            B.enter("ollama")
            try:
                return self.ollama_chat(req)
            finally:
                B.leave()
        B.enter("npu")
        try:
            return self.npu_chat(req)
        finally:
            B.leave()

    def title_reply(self, req, title):
        rid, created, model = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time()), req.get("model") or MODEL_ID
        log(f"title (instant): {title!r}")
        if req.get("stream"):
            try:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
                ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                      "choices": [{"index": 0, "delta": {"role": "assistant", "content": title}, "finish_reason": "stop"}]}
                self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode())
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True; return
        rf = req.get("response_format") or {}
        content = json.dumps({"title": title, "emoji": ""}, ensure_ascii=False) if rf.get("type") in ("json_object", "json_schema") else title
        self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})

    def ollama_chat(self, req):
        stream = bool(req.get("stream")); model = req["model"]
        opts = {"num_ctx": OLL_CTX}
        if req.get("temperature") is not None: opts["temperature"] = float(req["temperature"])
        if req.get("top_p") is not None: opts["top_p"] = float(req["top_p"])
        if req.get("seed"): opts["seed"] = int(req["seed"])
        mt = req.get("max_tokens") or req.get("max_completion_tokens")
        if mt: opts["num_predict"] = int(mt)
        body = {"model": model, "messages": oll_messages(req.get("messages") or []), "stream": stream, "think": False,
                "keep_alive": OLL_KEEP, "options": opts}
        rf = req.get("response_format") or {}
        if rf.get("type") == "json_schema" and (rf.get("json_schema") or {}).get("schema"): body["format"] = rf["json_schema"]["schema"]
        elif rf.get("type") == "json_object": body["format"] = "json"
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        try:
            O.ensure()
            c = http.client.HTTPConnection("127.0.0.1", OLL_PORT, timeout=900)
            c.request("POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
        except Exception as e:
            return self._json(502, {"error": {"message": f"ollama: {e}"}})
        if r.status != 200:
            d = r.read().decode("utf-8", "replace"); c.close()
            try: msg = json.loads(d).get("error", d)
            except Exception: msg = d
            return self._json(r.status, {"error": {"message": f"ollama: {msg}"}})
        if not stream:
            d = json.loads(r.read()); c.close()
            text = (d.get("message") or {}).get("content", "")
            fin = "length" if d.get("done_reason") == "length" else "stop"
            log(f"ollama {model}: prompt {d.get('prompt_eval_count')} gen {d.get('eval_count')}")
            return self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": model,
                                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fin}],
                                    "usage": {"prompt_tokens": d.get("prompt_eval_count", 0), "completion_tokens": d.get("eval_count", 0),
                                              "total_tokens": d.get("prompt_eval_count", 0) + d.get("eval_count", 0)}})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
        first, fin, last, thinking = True, "stop", {}, False
        try:
            while True:
                line = r.readline()
                if not line: break
                if not line.strip(): continue
                d = json.loads(line)
                if d.get("error"): log("ollama stream error:", d["error"]); break
                msg = d.get("message") or {}
                piece = msg.get("content", "")
                if msg.get("thinking"):                      # Alpaca shows <think>...</think> as a collapsible block
                    piece = ("" if thinking else "<think>\n") + msg["thinking"] + piece; thinking = True
                elif thinking and (piece or d.get("done")):
                    piece = "\n</think>\n\n" + piece; thinking = False
                if piece:
                    delta = {"role": "assistant", "content": piece} if first else {"content": piece}; first = False
                    ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()
                if d.get("done"):
                    fin = "length" if d.get("done_reason") == "length" else "stop"; last = d; break
            ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                  "choices": [{"index": 0, "delta": {}, "finish_reason": fin}]}
            self.wfile.write(f"data: {json.dumps(ch)}\n\ndata: [DONE]\n\n".encode()); self.wfile.flush()
            log(f"ollama {model} stream: prompt {last.get('prompt_eval_count')} gen {last.get('eval_count')} "
                f"({last.get('eval_count', 0) / max(last.get('eval_duration', 1) / 1e9, 1e-3):.1f} tok/s)")
        except (BrokenPipeError, ConnectionResetError):
            log(f"ollama {model}: client went away, generation cancelled")
        finally:
            c.close()
        self.close_connection = True

    def npu_chat(self, req):
        msgs = req.get("messages") or []
        stream = bool(req.get("stream"))
        temp = float(req.get("temperature", 0.7) if req.get("temperature") is not None else 0.7)
        topp = float(req.get("top_p") or (0.8 if temp > 0 else 1))
        topk = 20 if temp > 0 else 1
        rf = req.get("response_format") or {}
        want_json = rf.get("type") in ("json_object", "json_schema")
        schema = (rf.get("json_schema") or {}).get("schema") if rf.get("type") == "json_schema" else None
        if want_json:
            keys = list((schema or {}).get("properties", {}).keys()) or ["answer"]
            hint = TXT["json"].format(keys=", ".join(f'"{k}"' for k in keys))
            msgs = list(msgs) + [{"role": "system", "content": hint}]
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        with E.lock:
            E.last = time.time()
            try:
                E.start()
            except Exception as e:
                return self._json(500, {"error": {"message": str(e)}})
            maxnew = int(req.get("max_tokens") or req.get("max_completion_tokens") or 2048)
            maxnew = max(1, min(maxnew, E.ctx // 2))
            ids, used = fit(msgs, maxnew, E.ctx)
            maxnew = min(maxnew, E.ctx - len(ids))
            if maxnew < 1:
                return self._json(400, {"error": {"message": "prompt too long for the NPU context"}})
            if stream and not want_json:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers()
                state = {"out": [], "shown": "", "dead": False, "first": True}

                def emit(delta, fin=None):
                    ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                    self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()

                def on_tok(t):
                    state["out"].append(t)
                    s = tok.decode(state["out"], skip_special_tokens=True)
                    if s.endswith("�"):
                        return True
                    piece, state["shown"] = s[len(state["shown"]):], s
                    try:
                        if piece:
                            emit({"role": "assistant", "content": piece} if state["first"] else {"content": piece}); state["first"] = False
                    except (BrokenPipeError, ConnectionResetError):
                        state["dead"] = True; return False
                    return True
                try:
                    gen, fin, st = E.generate(ids, maxnew, temp, topk, topp, on_tok, lambda: state["dead"])
                except Exception as e:
                    log("error:", e); return
                E.last = time.time()
                log(f"stream: reused {st.get('reused')} prefill {st.get('prefill')} in {st.get('prefill_ms', 0)/1000:.1f}s, "
                    f"gen {st.get('gen')} ({st.get('gen', 0)/max(st.get('gen_ms', 1)/1000, 1e-3):.1f} tok/s), dropped msgs {len(msgs)-len(used)}")
                if not state["dead"]:
                    try:
                        emit({}, fin); self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                self.close_connection = True
                return
            gen, fin, st = E.generate(ids, maxnew, temp, topk, topp, lambda t: True, lambda: False)
            E.last = time.time()
        text = tok.decode(gen, skip_special_tokens=True)
        if want_json:
            m = re.search(r"\{.*\}", text, re.S)
            try:
                obj = json.loads(m.group(0)) if m else None
                if not isinstance(obj, dict): raise ValueError
            except Exception:
                obj = None
            if obj is None:
                k0 = keys[0]; obj = {k0: text.strip().strip('"').splitlines()[0] if text.strip() else ""}
            if schema:
                for k, v in (schema.get("properties") or {}).items():
                    if k not in obj: obj[k] = "" if v.get("type") == "string" else None
            text = json.dumps(obj, ensure_ascii=False)
        log(f"complete: prefill {st.get('prefill')} gen {st.get('gen')} json={want_json}")
        body = {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fin}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen), "total_tokens": len(ids) + len(gen)},
                "timings": {"prompt_n": st.get("prefill", 0), "prompt_ms": st.get("prefill_ms", 0), "predicted_n": st.get("gen", 0),
                            "predicted_ms": st.get("gen_ms", 0), "reused": st.get("reused", 0), "load_ms": st.get("load_ms", 0)}}
        if stream:   # stream requested together with JSON: send as a single chunk
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Connection", "close"); self.end_headers()
            ch = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                  "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": fin}]}
            self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode()); self.close_connection = True
            return
        self._json(200, body)


if __name__ == "__main__":
    threading.Thread(target=idle_watch, daemon=True).start()
    threading.Thread(target=O.models, daemon=True).start()
    import signal

    def bye(*_):
        E.stop("shutdown")
        if O.p and O.p.poll() is None:
            O.p.terminate()
            try: O.p.wait(10)
            except Exception: O.p.kill()
        os._exit(0)
    signal.signal(signal.SIGTERM, bye); signal.signal(signal.SIGINT, bye)
    srv = ThreadingHTTPServer((HOST, PORT), H)
    log(f"listening on http://{HOST}:{PORT}/v1 (model {MODEL_ID}, idle unload {IDLE}s)")
    srv.serve_forever()
