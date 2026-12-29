# MediaTek APU (NPU) on Linux — Lenovo Chromebook Plus 14 (MT8196 "navi")

Status (2026-12-23): **NPU works under mainline-based Linux (Debian 13).**

- APU microcontroller firmware boots via remoteproc, rpmsg channels come up, middleware handshake succeeds (`mdw_rv_dev_init_func late init done`).
- Real compute verified on the MDLA through MediaTek's Neuron Adapter C API: ADD and FULLY_CONNECTED results match a CPU reference (fp16 precision).
- Not done yet: running an LLM on it (see "Next steps").

## Measured (fp16, APU at 1.8 GHz, `tools/../test/npu_test`)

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
| `tools/navi_peek.c`, `navi_smmuput.c` | debug modules used to find the deadlock (MMIO dump, one-shot SMC) |
| `test/npu_test.c` | NPU correctness + speed test using the Neuron Adapter C API directly |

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

Build the test (cross): needs `neuron_types.h` from <https://github.com/MediaTek-NeuroPilot/tflite-neuron-delegate> (`neuron/neuron_types.h`, Apache-2.0) in `test/include/`, then

```
aarch64-linux-gnu-gcc -O2 -Itest/include -o npu_test test/npu_test.c -L<dir with libneuron_adapter.so> \
  -Wl,--allow-shlib-undefined -lneuron_adapter -lm -Wl,-rpath,'$ORIGIN/lib'
```

Neuron devices reported: `mtk-dsp`, `mtk-mdla`.

## The deadlock (patch 0007)

Symptom: firmware boots and creates its rpmsg channels, then every `APUSYS_PWR_TOP_ON` SMC returns `-16` (EBUSY), IPI sends time out (`-62`), `mdw handshake fail`.

Cause: TF-A guards the APU power refcount with hardware semaphore **SEMA0** of APU mailbox 11 (`0x4c2b0098`), and the APU SMMU's power vote is **SEMA1** (`0x4c2b00a8`). In the cabochon tree `arm_smmu_device_probe()` calls `arm_smmu_rpm_get()` but never the matching put, so after the APU SMMU probes, the AP holds SEMA1 forever (status `0x800` = AP user bit 11). The APU firmware then sits holding SEMA0 (status `0x1`) and the AP can never power the APU on. The ChromeOS kernel has the put; restoring it (plus one missing put on an `attach_dev` error path) fixes it. Once stuck, only a reboot recovers the firmware.

## Next steps

- int8 test (expected 2–4× the fp16 compute).
- LLM runtime: build the whole transformer as one Neuron graph (KV cache as I/O), int8/int4 weights.
- udev rule, autoload of the APU modules, quiet the remaining `apu_top_off_pm polling RPC timeout` info messages.

## Licensing

Kernel patches: GPL-2.0 (drivers come from the ChromeOS kernel, GPL-2.0). Test/tools: GPL-2.0. `neuron_types.h`: Apache-2.0, fetch it yourself. Firmware and NeuroPilot libraries: proprietary MediaTek/Google, not redistributed.
