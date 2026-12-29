// SPDX-License-Identifier: GPL-2.0
// npu_dla: load a DLA (compiled offline with MediaTek's Neuron compiler) and run it on the APU.
//   npu_dla <model.dla> [in.bin] [out.bin] [iters]
// Input: in.bin (raw bytes, padded input size) or zeros. Writes output to out.bin if given.
// Prints load result, padded I/O sizes and ms per inference.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

typedef struct NeuronModel NeuronModel;
typedef struct NeuronCompilation NeuronCompilation;
typedef struct NeuronExecution NeuronExecution;
int NeuronModel_restoreFromCompiledNetwork(NeuronModel **m, NeuronCompilation **c, const void *buf, size_t size);
int NeuronCompilation_getInputPaddedSize(NeuronCompilation *c, int32_t i, size_t *size);
int NeuronCompilation_getOutputPaddedSize(NeuronCompilation *c, int32_t i, size_t *size);
int NeuronExecution_create(NeuronCompilation *c, NeuronExecution **e);
int NeuronExecution_setInput(NeuronExecution *e, int32_t i, const void *t, const void *b, size_t len);
int NeuronExecution_setOutput(NeuronExecution *e, int32_t i, const void *t, void *b, size_t len);
int NeuronExecution_compute(NeuronExecution *e);
void NeuronExecution_free(NeuronExecution *e);
void NeuronCompilation_free(NeuronCompilation *c);
void NeuronModel_free(NeuronModel *m);

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *slurp(const char *p, size_t *n)
{
	FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
	fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
	void *b = malloc(*n); if (fread(b, 1, *n, f) != *n) { perror("read"); exit(1); } fclose(f); return b;
}
#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s\n", _r, #x); return 1; } } while (0)

int main(int argc, char **argv)
{
	if (argc < 2) { fprintf(stderr, "usage: %s model.dla [in.bin] [out.bin] [iters]\n", argv[0]); return 2; }
	size_t dn; void *dla = slurp(argv[1], &dn);
	int iters = argc > 4 ? atoi(argv[4]) : 20;
	NeuronModel *m = NULL; NeuronCompilation *c = NULL; NeuronExecution *e = NULL;
	double t0 = now();
	CK(NeuronModel_restoreFromCompiledNetwork(&m, &c, dla, dn));
	size_t is = 0, os = 0;
	CK(NeuronCompilation_getInputPaddedSize(c, 0, &is));
	CK(NeuronCompilation_getOutputPaddedSize(c, 0, &os));
	printf("loaded %s (%.2f MB) in %.2fs: input %zu B, output %zu B\n", argv[1], dn / 1e6, now() - t0, is, os);
	void *in = calloc(1, is), *out = calloc(1, os);
	if (argc > 2 && strcmp(argv[2], "-")) {
		size_t n; void *b = slurp(argv[2], &n);
		if (n != is) fprintf(stderr, "warning: in.bin %zu B != padded input %zu B\n", n, is);
		memcpy(in, b, n < is ? n : is); free(b);
	}
	CK(NeuronExecution_create(c, &e));
	CK(NeuronExecution_setInput(e, 0, NULL, in, is));
	CK(NeuronExecution_setOutput(e, 0, NULL, out, os));
	CK(NeuronExecution_compute(e));                 /* warm-up */
	t0 = now();
	for (int i = 0; i < iters; i++) CK(NeuronExecution_compute(e));
	double ms = (now() - t0) / iters * 1e3;
	printf("RESULT %.3f ms/inference (%d iters)\n", ms, iters);
	if (argc > 3 && strcmp(argv[3], "-")) { FILE *f = fopen(argv[3], "wb"); fwrite(out, 1, os, f); fclose(f); }
	NeuronExecution_free(e); NeuronCompilation_free(c); NeuronModel_free(m);
	return 0;
}
