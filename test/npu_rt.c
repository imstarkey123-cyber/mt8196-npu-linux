// SPDX-License-Identifier: GPL-2.0
// npu_rt: run a .dla compiled offline (MediaTek Neuron compiler / ncc-tflite) through the
// Neuron *Runtime* API (libneuron_runtime.so), which loads raw DLA files.
//   npu_rt <model.dla> [in.bin|-] [out.bin|-] [iters]
//   env NPU_CORES = MDLACoreOption (0 auto, 1 single, 2 dual, ...); NPU_RTOPT = create_with_options string
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>

typedef struct { int ionFd; } BufferAttribute;
typedef struct {
	uint32_t deviceKind;            /* kEnvOptHardware = 1 << 2 */
	uint8_t MDLACoreOption;
	uint8_t CPUThreadNum;
	bool suppressInputConversion;
	bool suppressOutputConversion;
} EnvOptions;
int NeuronRuntime_create(const EnvOptions *o, void **rt);
int NeuronRuntime_create_with_options(const char *opt, const EnvOptions *o, void **rt);
int NeuronRuntime_loadNetworkFromFile(void *rt, const char *path);
int NeuronRuntime_getSingleInputPaddedSize(void *rt, size_t *size);
int NeuronRuntime_getSingleOutputPaddedSize(void *rt, size_t *size);
int NeuronRuntime_setSingleInput(void *rt, const void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_setSingleOutput(void *rt, void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_inference(void *rt);
int NeuronRuntime_getInputNumber(void *rt, size_t *n);
int NeuronRuntime_getOutputNumber(void *rt, size_t *n);
int NeuronRuntime_getInputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_getOutputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_setInput(void *rt, uint64_t h, const void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_setOutput(void *rt, uint64_t h, void *buf, size_t len, BufferAttribute a);
void NeuronRuntime_release(void *rt);
int NeuronRuntime_getVersion(void *ver);

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s\n", _r, #x); return 1; } } while (0)

int main(int argc, char **argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s model.dla [in.bin|-] [out.bin|-] [iters]\n", argv[0]); return 2; }
	int iters = argc > 4 ? atoi(argv[4]) : 20;
	EnvOptions eo; memset(&eo, 0, sizeof eo);
	eo.deviceKind = 1u << 2;
	eo.MDLACoreOption = getenv("NPU_CORES") ? atoi(getenv("NPU_CORES")) : 0;
	void *rt = NULL;
	const char *ro = getenv("NPU_RTOPT");
	if (ro) CK(NeuronRuntime_create_with_options(ro, &eo, &rt));
	else CK(NeuronRuntime_create(&eo, &rt));
	double t0 = now();
	CK(NeuronRuntime_loadNetworkFromFile(rt, argv[1]));
	size_t ni = 0, no = 0;
	CK(NeuronRuntime_getInputNumber(rt, &ni));
	CK(NeuronRuntime_getOutputNumber(rt, &no));
	BufferAttribute ba = { -1 };
	void *outs[256];
	size_t tin = 0, tout = 0, is0 = 0, os0 = 0; void *in0 = NULL, *out0 = NULL;
	for (size_t i = 0; i < ni; i++) {
		size_t sz = 0; CK(NeuronRuntime_getInputPaddedSize(rt, i, &sz)); tin += sz;
		void *b = calloc(1, sz);
		if (i == 0) { in0 = b; is0 = sz; }
		CK(NeuronRuntime_setInput(rt, i, b, sz, ba));
	}
	for (size_t i = 0; i < no; i++) {
		size_t sz = 0; CK(NeuronRuntime_getOutputPaddedSize(rt, i, &sz)); tout += sz;
		void *b = calloc(1, sz); outs[i] = b;
		if (i == no - 1) { out0 = b; os0 = sz; }
		CK(NeuronRuntime_setOutput(rt, i, b, sz, ba));
	}
	printf("loaded %s in %.2fs: %zu inputs (%zu B), %zu outputs (%zu B)\n", argv[1], now() - t0, ni, tin, no, tout);
	if (argc > 2 && strcmp(argv[2], "-")) {
		FILE *f = fopen(argv[2], "rb"); if (!f) { perror(argv[2]); return 1; }
		size_t n = fread(in0, 1, is0, f); fclose(f);
		if (n != is0) fprintf(stderr, "warning: read %zu of %zu input bytes\n", n, is0);
	}
	void *out = out0; size_t os = os0;
	if (getenv("NPU_IN")) {                   /* comma-separated input files, one per input (fp16 raw) */
		char *l = strdup(getenv("NPU_IN")); size_t i = 0;
		for (char *t = strtok(l, ","); t && i < ni; t = strtok(NULL, ","), i++) {
			size_t sz = 0; NeuronRuntime_getInputPaddedSize(rt, i, &sz);
			void *b = calloc(1, sz); FILE *f = fopen(t, "rb"); if (!f) { perror(t); return 1; }
			size_t n = fread(b, 1, sz, f); fclose(f);
			if (n != sz) fprintf(stderr, "input %zu: read %zu of %zu\n", i, n, sz);
			CK(NeuronRuntime_setInput(rt, i, b, sz, ba));
		}
	}
	CK(NeuronRuntime_inference(rt));
	t0 = now();
	for (int i = 0; i < iters; i++) CK(NeuronRuntime_inference(rt));
	printf("RESULT %.3f ms/inference (%d iters)\n", (now() - t0) / iters * 1e3, iters);
	if (argc > 3 && strcmp(argv[3], "-")) { FILE *f = fopen(argv[3], "wb"); fwrite(out, 1, os, f); fclose(f); }
	if (getenv("NPU_OUTDIR")) {                /* dump all outputs */
		for (size_t i = 0; i < no; i++) {
			size_t sz = 0; NeuronRuntime_getOutputPaddedSize(rt, i, &sz);
			char pth[512]; snprintf(pth, sizeof pth, "%s/out%zu.bin", getenv("NPU_OUTDIR"), i);
			FILE *f = fopen(pth, "wb"); fwrite(outs[i], 1, sz, f); fclose(f);
		}
	}
	NeuronRuntime_release(rt);
	return 0;
}
