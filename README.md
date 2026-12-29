# MediaTek MT8196 NPU on Linux — Lenovo Chromebook Plus 14 ("navi")

Qwen3-4B runs on the NPU (MediaTek APU, MDLA 5.5) of the MT8196 under Debian 13: int4 weights (GPTQ), own inference
engine, context up to 16,383 tokens, OpenAI-compatible server used from a desktop chat app. On this hardware the NPU
is normally used only inside ChromeOS; this repository contains everything that is not proprietary.

## Results

Qwen3-4B on the NPU compared with the same model on the CPU (llama.cpp via Ollama, Q4_K_M, default setup) and
three other models on the CPU: 714 tasks per configuration (MMLU-ru 300, MGSM-ru 250, HumanEval 164), separate speed runs
with a cool-down to the same CPU temperature before each run.

| | NPU | CPU, same model |
|---|---|---|
| prompt processing, 9.4k-token prompt | 54.8 tok/s (2.8 min) | 5.8 tok/s (26.8 min) |
| generation, short prompt | 11.1 tok/s | 11.5 tok/s |
| generation after a 9.4k-token prompt | 6.8 tok/s | 3.0 tok/s |
| CPU load / CPU temperature (median) during the runs | 3 % / 61 °C | 100 % / 91 °C |
| MMLU-ru | 56.0 % | 61.3 % (difference not significant, p = 0.072) |
| MGSM-ru | 70.4 % | 80.4 % (−10.0 pp, p < 0.001) |
| HumanEval | 60.4 % | 79.3 % (−18.9 pp, p < 0.001) |

Caveats: the CPU baseline is the default Ollama configuration (flash attention not enabled), and on long prompts this
model slows down on the CPU more than the other CPU models (cause not investigated), so the long-prompt speed-up is
measured against a weak baseline; the cause of the accuracy loss is not established (the CPU build is 4-bit too; quantization scheme and engine
differ). Energy use was not measured.

## What is in here

| Path | What |
|---|---|
| `patches/0000` | navi-sku0 DTS: extra SKU compatibles |
| `patches/0001`, `0003` | ChromeOS chromeos-6.6 APUSYS drivers and headers, imported unchanged (source commit in the patch description) |
| `patches/0002`, `0004`, `0005` | build integration and the port to the 7.3 kernel API |
| `patches/0006` | MT8196 APUSYS device-tree nodes from the ChromeOS DTS |
| `patches/0007` | **bug fix** in arm-smmu-v3: leaked power vote in probe → NPU deadlock (see below) |
| `config/` | kernel configs: `h1` = before the NPU, `h2-npu` = the same plus the APU modules and the system dma-heap (they differ in 5 options and `LOCALVERSION`) |
| `BLOBS.sha256`, `tools/extract-blobs.sh` | list and checksums of the proprietary files needed from the ChromeOS image, and the extractor |
| `tools/apu-load` | loads the APU modules one by one and prints dmesg after each step |
| `tools/apu_devinfo.c`, `apu_maptest.c` | small probes of the APU device nodes used during bring-up |
| `tools/navi_peek.c`, `navi_smmuput.c`, `Kbuild` | debug modules used to find the deadlock (MMIO dump, one-shot SMMU put) |
| `model/` | Qwen3 → TFLite graph builder (`qwen_graph.py`, `tfl.py`), GPTQ (`qwen_gptq.py`), numpy reference and activation calibration (`qwen_ref.py`), offline compile (`ncompile.py`, `build_*.sh`) |
| `engine/npu_chatd3.c` | inference engine: context tiers, KV cache in dma-buf bound once, staged prefill |
| `server/`, `deploy/` | OpenAI-compatible gateway (NPU model + Ollama models), systemd user unit, Alpaca instance helper |
| `results/` | long-context ("needle") test script and its logs, incl. tier switch timings |
| `test/` | Neuron API tests and the bring-up history: `npu_test.c`, `npu_bench.c`, `npu_probe_types.c`, `qwen_run.c` and `npu_chatd.c` (first chat, 511-token context), `npu_zc.c` (zero-copy test), `npu_chatd2.c` |

Not in this repository: APU firmware, NeuroPilot libraries, the NeuroPilot SDK, model weights and compiled `.dla`
graphs.

## Kernel

Base: [cabochon/linux](https://codeberg.org/cabochon/linux), branch `rauru-7.3`, commit
[`b921b8b1`](https://codeberg.org/cabochon/linux/commit/b921b8b157388f317f91634c77e6a5c2c42e3fc5)
(7.3.0-rc5-next-20260928, Collabora mediatek-dev plus rauru fixups). Apply the series with

```
git am --keep-cr patches/*.patch
```

`--keep-cr` is required: two imported MVPU files have CRLF line endings that patch 0005 converts. The series was
checked to apply on that commit and to give the tree that was built and run.

Config: `config/config-7.3.0-rc5-navi-h2-npu`. APU parts are modules, so the rest of the kernel does not change:

```
CONFIG_MTK_APU_MBOX=m
CONFIG_MTK_APU_RPROC=m
CONFIG_MTK_APUSYS_SUPPORT=m
CONFIG_DEVFREQ_GOV_MTKEB=m
CONFIG_DMABUF_HEAPS_SYSTEM=m   # libneuron allocates from /dev/dma_heap/system
```

Already required/present: `ARM_SMMU_V3`, `ARM_SMMU_V3_MEDIATEK`, `REMOTEPROC`, `RPMSG`, `DMABUF_HEAPS`.

- The config has `CONFIG_MODULE_SIG_FORCE=y`: modules load only if signed with the key of the same build
  (`certs/signing_key.pem`, created by kbuild). Install the modules from the same build as the kernel; the debug modules
  in `tools/` are signed automatically when built against that tree (`make -C tools KDIR=<tree> ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu-`).
- If the tree is a git checkout, build with `make LOCALVERSION=`, otherwise kbuild appends `+` to the release.

Install:

1. Kernel + DTB with `mt8196-apusys.dtsi` included (reserves 20 MiB at `0x95000000`, same as ChromeOS).
2. Modules; firmware to `/lib/firmware/mediatek/mt8196/apusys.img`.
3. The rproc driver boots the firmware as soon as `mtk_apusys` loads (`auto_boot`). For the first bring-up the modules
   were blacklisted and loaded with `tools/apu-load`.
4. `/dev/apusys`, `/dev/apuext`, `/dev/apusys_apummu`, `/dev/dma_heap/system` are root-only by default — grant access
   (udev rule or ACL) to the user running inference.

Firmware: the ChromeOS firmware's BL31 (RW 16174.523.0) already implements the APUSYS SMC
`MTK_SIP_APUSYS_CONTROL` = 0x51E. Blobs: ChromeOS image 16868.39.0 for navi, `tools/extract-blobs.sh rootA.img out/`
checks them against `BLOBS.sha256`.

## The deadlock (patch 0007)

Symptom: firmware boots and creates its rpmsg channels, then every `APUSYS_PWR_TOP_ON` SMC returns `-16` (EBUSY), IPI sends time out (`-62`), `mdw handshake fail`.

Cause: TF-A guards the APU power refcount with hardware semaphore **SEMA0** of APU mailbox 11 (`0x4c2b0098`), and the APU SMMU's power vote is **SEMA1** (`0x4c2b00a8`). In the cabochon tree `arm_smmu_device_probe()` calls `arm_smmu_rpm_get()` but never the matching put, so after the APU SMMU probes, the AP holds SEMA1 forever (status `0x800` = AP user bit 11). The APU firmware then sits holding SEMA0 (status `0x1`) and the AP can never power the APU on. The ChromeOS kernel has the put; restoring it (plus one missing put on an `attach_dev` error path) fixes it. Once stuck, only a reboot recovers the firmware.

## Userspace

The NeuroPilot libraries from ChromeOS (Neuron Runtime 8.2.16) are glibc builds, but use packed `DT_RELR` relocations
**without** the `GLIBC_ABI_DT_RELR` version dependency; stock glibc refuses them ("DT_RELR without GLIBC_ABI_DT_RELR
dependency"). ChromeOS's glibc accepts them, so programs run with the ChromeOS loader from the extracted `lib/`:

```
lib/ld-linux-aarch64.so.1 --library-path $PWD/lib ./npu_test mdla 4096 16384
```

`libc++abi` also needs ChromeOS's `libgcc_s.so.1` (exports the `__aarch64_ldadd*` outline atomics).

Build the tests (cross; `neuron_types.h` is MediaTek's MIT-licensed header from
[tflite-neuron-delegate](https://github.com/MediaTek-NeuroPilot/tflite-neuron-delegate), `android/hardware_buffer.h`
is a one-line stand-in):

```
aarch64-linux-gnu-gcc -O2 -Itest/include -o npu_test test/npu_test.c -L<dir with libneuron_adapter.so> \
  -Wl,--allow-shlib-undefined -lneuron_adapter -lm
```

First measurements with fp16 test graphs (APU at 1.8 GHz): FC 4096×16384 at M=1 in 2.97 ms (~65 GB/s of weights after
the ~1.05 ms per-call overhead; the CPU cluster reaches ~38 GB/s), 770 GFLOPS at M=128. The per-call overhead is why
the whole model has to be one graph per call rather than per-layer offload.

## LLM on the NPU

### Model graphs

`model/qwen_graph.py` writes one transformer step (or a block of T tokens) as a TFLite graph: int16 activations ×
int4 per-channel weights, the rest fp16 (`--relax-fp32`); outlier input channels are computed separately in fp16. The
36 layers are split into three graphs (A: 0–17, B1: 18–26, B2: 27–35 + head) to fit the compiler. Graphs are static:
the KV-cache size C is part of the graph, so each context size is a separate compile.

Steps (`QWEN_DIR` = Hugging Face Qwen3-4B, `NEURON_PKG` = the `neuron` directory of the unpacked NeuroPilot SDK
containing `mtk_neuron/`; venv: `pip install -r model/requirements.txt` into `model/.venv`):

```
# 1. activation ranges for the int16 scales, from the bf16 model on a chat-formatted text
model/.venv/bin/python model/qwen_ref.py --model $QWEN_DIR --text model/calib_chat.txt --tokens 465 --wbits 16 --calib model/scales6.json
# 2. GPTQ int4 weights (calibration text: any plain text; here a public-domain novel and a Wikipedia article, en + ru)
model/.venv/bin/python model/qwen_gptq.py --model $QWEN_DIR --calib-text en.txt ru.txt --out model/q4 --tokens 2048 --seq 512
# 3. graphs per tier: decode (1 token per call) and prefill (32 tokens per call)
model/build_ctx.sh d4k 4095 --ntok 1;   model/build_ctx.sh p4k 4095 --ntok 32
# same for 10239 (d10k/p10k) and 16383 (d16k/p16k); output: model/out/*.dla
```

The calibration text for step 1 must start with the chat template (`<|im_start|>…`), otherwise activations in chat
use exceed the measured ranges and the outputs clip. `model/scales6.json` is the result used here (step 1 overwrites it). Steps 1 and 2 are independent.

Compiler: NeuroPilot Express SDK 8.0.8 (`mtk_neuron` 8.2.23), downloaded from
[neuropilot.mediatek.com](https://neuropilot.mediatek.com) (needs a MediaTek account); the compile service of 8.0.4
did not start. `model/ncompile.py` talks to the SDK's local compile service and saves the `.dla`.

### Engine

Build and run on the device:

```
gcc -O2 -Wall -o npu_chatd3 engine/npu_chatd3.c -Llib -Wl,--allow-shlib-undefined -lneuron_runtime -lm
model/.venv/bin/python model/export_aux.py $QWEN_DIR qwen      # emb.f16, vocab.bin; copy tokenizer.json next to them
lib/ld-linux-aarch64.so.1 --library-path lib ./npu_chatd3 qwen/emb.f16 \
  4095:qwen4k/d4kA.dla,qwen4k/d4kB1.dla,qwen4k/d4kB2.dla:qwen4k/p4kA.dla,qwen4k/p4kB1.dla,qwen4k/p4kB2.dla \
  10239:...  16383:...                                          # same pattern for the other tiers
```

The stdin/stdout protocol is described at the top of the file. `server/npu_openai.py` starts the engine with this
layout (`NPU_DIR`, default `~/Projects/llm/npu`) and serves `/v1/chat/completions` on 127.0.0.1:8091;
`deploy/npu-openai.service` is the systemd user unit, `deploy/add_alpaca_instance.py` adds it to Alpaca.
`GW_LANG=ru` switches the few texts the gateway adds itself (chat title fallback, tool-result label, JSON hint) to
Russian; the device runs with it, set in a drop-in (`systemctl --user edit npu-openai`).

**KV cache:**
- Per layer K is `[KV][C][HD]`, V is stored transposed `[KV][HD][C+1]` (fp16). Qwen3-4B: 36 layers, KV=8, HD=128 →
  147 KB per token.
- Cache buffers are dma-buf allocations from `/dev/dma_heap/system` (`dbuf()`). They are bound to the graph inputs
  **once**, when a graph set is loaded, by passing the dma-buf fd in `BufferAttribute` (`load_set()`). The decode and
  the prefill graphs of a tier share the same buffers, and Neuron Runtime uses the memory directly. The first engine
  re-set (= copied) every input, i.e. the whole cache, before every token.
- Each call outputs only the new tokens' K/V; the engine writes them into the cache (`run()`).

**Context tiers.** Tiers 4K/10K/16K; the engine runs on the smallest tier that fits, and only one tier's graphs are
loaded at a time. The row stride depends on C, so a bigger tier cannot read a smaller tier's buffers: on a switch
(`activate()`) new buffers are allocated and the first `keep` tokens are copied once (≈0.6 GB for 4K tokens). Switch
times from `results/` (allocation, copy and loading the new graphs; the timer does not separate them): fresh 4K tier,
nothing to copy, 1.1–3.7 s (median 1.5); 4K→10K with ~4.1k tokens 1.2–3.1 s (median 2.1); 10K→16K with ~10.2k tokens
2.3–4.4 s (median 3.5). Most of it is graph loading and allocation, not the copy.

**Staged prefill.** A long prompt is processed in blocks of 32 tokens, each block on the smallest tier where it fits
(`stage()`), since the cost of a call grows with C. Average prompt processing: 44–85 tok/s depending on the prompt
length.

## Next steps

- Separate the timers in `activate()`; preload or background-load the next tier's graphs.
- Find the source of the accuracy loss (layer-by-layer comparison with the CPU build, int16 activation scales).
- udev rule and module autoload for the APU.

## Licensing

Kernel patches: GPL-2.0 (the imported drivers are GPL-2.0 code by MediaTek and Google from the ChromeOS kernel).
Everything else written for this project: GPL-2.0 (`LICENSE`, SPDX tags in the files).
`test/include/neuron_types.h`: MediaTek, MIT (license in the file). Firmware, NeuroPilot libraries and the SDK:
proprietary MediaTek/Google, not redistributed.
