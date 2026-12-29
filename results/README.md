# Results

Logs of `needle_tiers.py` on the device (Qwen3-4B, tier graphs from `model/build_ctx.sh`). The engine's own lines
(`npu_chatd3: tier N (ctx C), kept K tokens, S s`) come from stderr and show each tier switch: `kept` is the number of
cached tokens copied into the new tier's buffers, `S` covers allocation, the copy and loading the new graphs.

| File | Run |
|---|---|
| `needle_tiers3.log` | tiers 4K/10K/16K, documents of ~8k and ~14k tokens, the final engine (staged prefill) |
| `needle_tiers2_4k10k.log` | tiers 4K/10K, documents of ~3.5k and ~8k tokens, the engine before staged prefill; stopped by hand (`[killed]`) after the ~8k block to install the new engine |

`short: 30 tok (80.0, 15.8, 4) '371'` = prompt tokens, (prefill tok/s, generation tok/s, generated tokens), answer.
Speeds here are single runs; the speed figures in the main README come from separate, temperature-controlled runs.
