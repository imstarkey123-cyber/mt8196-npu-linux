# MediaTek APU (NPU) on Linux — Lenovo Chromebook Plus 14 (MT8196 "navi")

Status: **Qwen3-4B runs on the NPU under Debian 13** — int4 weights (GPTQ), own inference engine, context up to 16,383 tokens, OpenAI-compatible server used from a desktop chat app.

- Kernel side: ChromeOS APUSYS drivers ported to a 7.3 kernel, device-tree nodes, and a fix for an SMMU power-vote leak that hung the NPU firmware (`patches/`).
- Userspace: closed MediaTek libraries from the ChromeOS image, run with the ChromeOS loader (see "Userspace").
- Model: the transformer is built as whole TFLite graphs by our own script and compiled offline with MediaTek's compiler (`model/`); engine in C on top of Neuron Runtime (`engine/`).

Proprietary MediaTek/Google files (firmware, NeuroPilot libraries, SDK, compiled `.dla` graphs) are **not** in this repository.

## First measurements (fp16 test graphs, APU at 1.8 GHz, `test/npu_test`)

| Test | Time | Throughput |
|---|---|---|
| FC 4096×4096, M=1 | 1.59 ms | 21 GB/s weights |
| FC 4096×16384, M=1 | 2.97 ms | 45 GB/s (~65 GB/s minus the per-call overhead) |
| FC 4096×16384, M=128 | 22.3 ms | **770 GFLOPS** |
| any tiny graph | ~1.05 ms | per-call overhead |

The CPU cluster of this SoC tops out around 38 GB/s to DRAM, so the NPU has noticeably more memory bandwidth for LLM decoding, **but only if the whole model is submitted as one graph** (1 ms per call kills per-layer offload).

## What is in here

| Path | What |
|---|---|
| `patches/0000` | navi-sku0 DTS: extra SKU compatibles (base-tree tweak) |
| `patches/0001-0005` | ChromeOS chromeos-6.6 APUSYS drivers (GPL-2.0) imported and ported to the 7.3 kernel API |
| `patches/0006` | MT8196 APUSYS device-tree nodes (`mt8196-apusys.dtsi`) taken from the ChromeOS DTS |
| `patches/0007` | **bug fix** in arm-smmu-v3: leaked power vote in probe → NPU deadlock (see below) |
| `config/` | kernel configs (h1 = before NPU, h2-npu = with NPU modules + system dma-heap) |
| `BLOBS.sha256` | list + checksums of the proprietary files needed from the ChromeOS image |
| `tools/extract-blobs.sh` | extracts and verifies them from a ChromeOS ROOT-A image |
| `tools/apu-load` | loads the APU modules one by one and prints dmesg after each step |
| `tools/apu_devinfo.c`, `apu_maptest.c` | small probes of the APU device nodes used during bring-up |
| `tools/navi_peek.c`, `navi_smmuput.c` | debug modules used to find the deadlock (MMIO dump, one-shot SMC) |
| `test/npu_test.c` | NPU correctness + speed test using the Neuron Adapter C API directly |
| `test/` (other) | bring-up history: `qwen_run.c` and `npu_chatd.c` (first chat, 511-token context), `npu_zc.c` (zero-copy test), `npu_chatd2.c` |
| `model/` | Qwen3 → TFLite graph builder (`qwen_graph.py`, `tfl.py`), GPTQ (`qwen_gptq.py`), reference/checks, offline compile (`ncompile.py`, `build_*.sh`) |
| `engine/npu_chatd3.c` | inference engine: context tiers, shared zero-copy KV cache, staged prefill |
| `server/npu_openai.py`, `deploy/` | OpenAI-compatible gateway (NPU model + Ollama models), systemd user unit |
| `results/` | engine logs of the long-context (needle) runs, incl. tier switch timings |

Proprietary files (APU firmware, NeuroPilot libraries) are **not** included — get them from the ChromeOS image with `tools/extract-blobs.sh`.

## Base

- Kernel tree: Collabora `cabochon` MT8196 branch at `b921b8b` (7.3.0-rc5-next-20260928), then `git am patches/*.patch` (0000 is a plain diff: `patch -p1`).
- Firmware: stock-compatible coreboot/depthcharge with ChromeOS BL31 from RW `16174.523.0` (its TF-A already implements the APUSYS SMC `MTK_SIP_APUSYS_CONTROL` = 0x51E).
- ChromeOS image used for blobs: `16868.39.0` (navi).

## Kernel config

APU parts as modules so the rest of the kernel does not change:

```
CONFIG_MTK_APU_MBOX=m
CONFIG_MTK_APU_RPROC=m
CONFIG_MTK_APUSYS_SUPPORT=m
CONFIG_DEVFREQ_GOV_MTKEB=m
CONFIG_DMABUF_HEAPS_SYSTEM=m   # libneuron allocates from /dev/dma_heap/system
```

Already required/present: `ARM_SMMU_V3`, `ARM_SMMU_V3_MEDIATEK`, `REMOTEPROC`, `RPMSG`, `DMABUF_HEAPS`.

If the tree is a git checkout, build with `make LOCALVERSION=` — otherwise kbuild appends `+` to the release and modules will not load into a kernel built from a tarball.

## Install

1. Kernel + DTB with `mt8196-apusys.dtsi` included (reserves 20 MiB at `0x95000000`, same as ChromeOS).
2. Modules; firmware to `/lib/firmware/mediatek/mt8196/apusys.img`.
3. The rproc driver boots the firmware as soon as `mtk_apusys` loads (`auto_boot`). For first bring-up we blacklisted the modules and loaded them with `tools/apu-load`.
4. Device nodes `/dev/apusys`, `/dev/apuext`, `/dev/apusys_apummu`, `/dev/dma_heap/system` are root-only by default — grant access (udev rule / ACL) to the user running inference.

## Userspace

The NeuroPilot libraries from ChromeOS are glibc builds, but use packed `DT_RELR` relocations **without** the `GLIBC_ABI_DT_RELR` version dependency; stock glibc refuses them ("DT_RELR without GLIBC_ABI_DT_RELR dependency"). ChromeOS's (Gentoo-patched) glibc accepts them, so run with the ChromeOS loader from the extracted `lib/`:

```
lib/ld-linux-aarch64.so.1 --library-path $PWD/lib ./npu_test mdla 4096 16384
```

`libc++abi` also needs ChromeOS's `libgcc_s.so.1` (exports the `__aarch64_ldadd*` outline atomics).

Build the test (cross): needs `neuron_types.h` from <https://github.com/MediaTek-NeuroPilot/tflite-neuron-delegate> (`neuron/neuron_types.h`, see the license in its header) in `test/include/`, then

```
aarch64-linux-gnu-gcc -O2 -Itest/include -o npu_test test/npu_test.c -L<dir with libneuron_adapter.so> \
  -Wl,--allow-shlib-undefined -lneuron_adapter -lm -Wl,-rpath,'$ORIGIN/lib'
```

Neuron devices reported: `mtk-dsp`, `mtk-mdla`.

## The deadlock (patch 0007)

Symptom: firmware boots and creates its rpmsg channels, then every `APUSYS_PWR_TOP_ON` SMC returns `-16` (EBUSY), IPI sends time out (`-62`), `mdw handshake fail`.

Cause: TF-A guards the APU power refcount with hardware semaphore **SEMA0** of APU mailbox 11 (`0x4c2b0098`), and the APU SMMU's power vote is **SEMA1** (`0x4c2b00a8`). In the cabochon tree `arm_smmu_device_probe()` calls `arm_smmu_rpm_get()` but never the matching put, so after the APU SMMU probes, the AP holds SEMA1 forever (status `0x800` = AP user bit 11). The APU firmware then sits holding SEMA0 (status `0x1`) and the AP can never power the APU on. The ChromeOS kernel has the put; restoring it (plus one missing put on an `attach_dev` error path) fixes it. Once stuck, only a reboot recovers the firmware.

## LLM on the NPU

**Graphs.** `model/qwen_graph.py` writes one transformer step (or a block of T tokens) as a TFLite graph: int16 activations × int4 per-channel weights (GPTQ, `model/qwen_gptq.py`), the rest fp16 (`--relax-fp32`). Outlier input channels are computed separately in fp16. The 36 layers are split into three graphs (A: 0–17, B1: 18–26, B2: 27–35 + head) to fit the compiler. Graphs are static: the KV-cache size C is part of the graph, so each context size is a separate compile.

```
model/build_ctx.sh d4k 4095 --ntok 1      # decode,  1 token per call
model/build_ctx.sh p4k 4095 --ntok 32     # prefill, 32 tokens per call
# same for 10239 (d10k/p10k) and 16383 (d16k/p16k)
```
Needs the Qwen3-4B weights (`QWEN_DIR`), GPTQ output in `model/q4` (`model/qwen_gptq.py --out model/q4`), the NeuroPilot SDK compiler (`NEURON_PKG`) and a venv in `model/.venv` with numpy, flatbuffers, tflite, tokenizers, requests.

**Engine build and run** (on the device, with the extracted ChromeOS libraries in `lib/`):

```
gcc -O2 -Wall -o npu_chatd3 engine/npu_chatd3.c -Llib -Wl,--allow-shlib-undefined -lneuron_runtime -lm
python3 model/export_aux.py $QWEN_DIR qwen        # emb.f16, vocab.bin; copy tokenizer.json next to them
lib/ld-linux-aarch64.so.1 --library-path lib ./npu_chatd3 qwen/emb.f16 \
  4095:qwen4k/d4kA.dla,qwen4k/d4kB1.dla,qwen4k/d4kB2.dla:qwen4k/p4kA.dla,qwen4k/p4kB1.dla,qwen4k/p4kB2.dla \
  10239:...  16383:...                            # same pattern for the other tiers
```
The stdin/stdout protocol is described at the top of the file. `server/npu_openai.py` starts the engine with this layout (`NPU_DIR`, default `~/Projects/llm/npu`) and serves `/v1/chat/completions` on 127.0.0.1:8091; `deploy/npu-openai.service` is the systemd user unit.

**KV cache** (`engine/npu_chatd3.c`):
- Per layer K is `[KV][C][HD]`, V is stored transposed `[KV][HD][C+1]` (fp16), Qwen3-4B: 36 layers, KV=8, HD=128 → 147 KB per token.
- Cache buffers are dma-buf allocations from `/dev/dma_heap/system` (`dbuf()`, line 49). They are bound to the graph inputs **once**, when a graph set is loaded, by passing the dma-buf fd in `BufferAttribute` (`load_set()`, lines 96–102). The decode and the prefill graphs of a tier share the same buffers. Neuron Runtime then uses the memory directly — the first version re-set (= copied) every input, i.e. the whole cache, before every token.
- Per call the graph only outputs the new tokens' K/V; the engine writes them into the cache (`run()`, line 153).

**Context tiers.** Tiers 4K/10K/16K; the engine runs on the smallest tier that fits and only one tier's graphs are loaded at a time. Because the row stride depends on C, a bigger tier cannot read the smaller tier's buffers: on a switch (`activate()`, lines 191–214) new buffers are allocated and the first `keep` tokens are copied once (≈0.6 GB for 4K tokens). Logged switch times (`results/`, includes loading the new tier's graphs): fresh 4K tier, nothing to copy, 1.1–3.7 s (median 1.5); 4K→10K with ~4.1k tokens 1.2–3.1 s (median 2.1); 10K→16K with ~10.2k tokens 2.3–4.4 s (median 3.5). Most of it is graph loading and allocation, not the copy; the timer does not separate them yet.

**Staged prefill.** A long prompt is processed in blocks of 32 tokens, each block on the smallest tier where it fits (`stage()`), since the cost of a call grows with C.

**Results** (Qwen3-4B on the NPU vs the same model and three other models on the CPU; 714 tasks per configuration, separate speed runs with temperature control):
- prompt processing 44–85 tok/s depending on tier; 9.4k-token prompt in 2.8 min vs 27 min for the same model on the CPU with a default Ollama setup (no flash attention — weak baseline);
- generation ~11 tok/s, same as the CPU; CPU load 3 % during NPU inference;
- accuracy below the CPU Q4_K_M build: −10.0 pp MGSM-ru, −18.9 pp HumanEval; cause not established.

## Next steps

- Separate the timers in `activate()`; preload or background-load the next tier's graphs.
- Find the source of the accuracy loss (layer-by-layer comparison with the CPU build, int16 activation scales).
- udev rule and autoload for the APU modules.

## Licensing

Kernel patches: GPL-2.0 (drivers come from the ChromeOS kernel, GPL-2.0). Test/tools/engine/model scripts/server: GPL-2.0. `neuron_types.h`: MediaTek, license in its header, not included — fetch it yourself. `test/include/android/hardware_buffer.h`: AOSP, Apache-2.0. Firmware and NeuroPilot libraries: proprietary MediaTek/Google, not redistributed.
