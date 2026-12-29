#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""prompt_ids.py "question" — print token ids of a Qwen3 chat prompt (non-thinking mode)."""
import sys, os
from tokenizers import Tokenizer
t = Tokenizer.from_file(os.path.join(os.environ.get("QWEN_DIR", os.path.expanduser("~/models/Qwen3-4B")), "tokenizer.json"))
s = f"<|im_start|>user\n{sys.argv[1]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
print(" ".join(map(str, t.encode(s).ids)))
