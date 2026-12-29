#!/bin/sh
# SPDX-License-Identifier: GPL-2.0
# Terminal chat with Qwen3-4B on the NPU (first engine, 511-token context)
cd "$(dirname "$(readlink -f "$0")")" && exec .venv/bin/python chat.py "$@"
