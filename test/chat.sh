#!/bin/sh
# Чат с Qwen3-4B на NPU
cd "$(dirname "$(readlink -f "$0")")" && exec .venv/bin/python chat.py "$@"
