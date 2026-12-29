#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""Add the gateway as an "OpenAI Compatible Instance" to Alpaca's database (Alpaca must be closed). Idempotent.
Backs up the database first. Adds all models the gateway lists to the instance's model list."""
import json, os, shutil, sqlite3, sys, time, urllib.request
DB = os.path.expanduser("~/.var/app/com.jeffser.Alpaca/data/alpaca.db")
IID = "navi-local-gateway-0000000000000000000000000000000001"
URL = "http://127.0.0.1:8091/v1"
NAME = os.environ.get("ALPACA_INSTANCE_NAME", "Local models (CPU + NPU)")
if "com.jeffser.Alpaca" in os.popen("flatpak ps --columns=application 2>/dev/null").read() and "--force" not in sys.argv:
    sys.exit("Alpaca is running — close it first")
bak = DB + time.strftime(".bak-%Y%m%d-%H%M%S"); shutil.copy2(DB, bak); print("backup:", bak)
models = [m["id"] for m in json.load(urllib.request.urlopen(URL + "/models", timeout=30))["data"]]
props = {"name": NAME, "api": "local", "max_tokens": 2048, "override_parameters": True,
         "temperature": 0.7, "seed": 0, "default_model": "qwen3-4b-npu", "title_model": None, "url": URL}
c = sqlite3.connect(DB)
if c.execute("SELECT id FROM instance WHERE id=?", (IID,)).fetchone():
    c.execute("UPDATE instance SET properties=? WHERE id=?", (json.dumps(props, ensure_ascii=False), IID))
else:
    c.execute("INSERT INTO instance (id, pinned, type, properties) VALUES (?, 0, 'openai:generic', ?)", (IID, json.dumps(props, ensure_ascii=False)))
if c.execute("SELECT id FROM online_instance_model_list WHERE id=?", (IID,)).fetchone():
    c.execute("UPDATE online_instance_model_list SET list=? WHERE id=?", (json.dumps(models), IID))
else:
    c.execute("INSERT INTO online_instance_model_list (id, list) VALUES (?, ?)", (IID, json.dumps(models)))
c.commit(); print("instance", IID, "models", models)
