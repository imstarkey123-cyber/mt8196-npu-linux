// SPDX-License-Identifier: GPL-2.0
// npu_test: check the NPU (MediaTek APU) through the Neuron Adapter C API.
// Usage: npu_test [dev_substr] [K] [N]   (default: mdla 4096 4096)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>
#include "neuron_types.h"

int Neuron_getVersion(NeuronRuntimeVersion *v);
int Neuron_getDeviceCount(uint32_t *n);
int Neuron_getDevice(uint32_t i, NeuronDevice **d);
int NeuronDevice_getName(const NeuronDevice *d, const char **name);
int NeuronModel_create(NeuronModel **m);
void NeuronModel_free(NeuronModel *m);
int NeuronModel_addOperand(NeuronModel *m, const NeuronOperandType *t);
int NeuronModel_setOperandValue(NeuronModel *m, int32_t i, const void *b, size_t len);
int NeuronModel_addOperation(NeuronModel *m, int type, uint32_t ni, const uint32_t *in, uint32_t no, const uint32_t *out);
int NeuronModel_identifyInputsAndOutputs(NeuronModel *m, uint32_t ni, const uint32_t *in, uint32_t no, const uint32_t *out);
int NeuronModel_relaxComputationFloat32toFloat16(NeuronModel *m, bool allow);
int NeuronModel_finish(NeuronModel *m);
int NeuronCompilation_create(NeuronModel *m, NeuronCompilation **c);
int NeuronCompilation_createForDevices(NeuronModel *m, const NeuronDevice *const *d, uint32_t n, NeuronCompilation **c);
int NeuronCompilation_setPreference(NeuronCompilation *c, int32_t p);
int NeuronCompilation_finish(NeuronCompilation *c);
void NeuronCompilation_free(NeuronCompilation *c);
int NeuronExecution_create(NeuronCompilation *c, NeuronExecution **e);
void NeuronExecution_free(NeuronExecution *e);
int NeuronExecution_setInput(NeuronExecution *e, int32_t i, const NeuronOperandType *t, const void *b, size_t len);
int NeuronExecution_setOutput(NeuronExecution *e, int32_t i, const NeuronOperandType *t, void *b, size_t len);
int NeuronExecution_compute(NeuronExecution *e);

#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s (line %d)\n", _r, #x, __LINE__); return -1; } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static NeuronDevice *dev; static const char *devname = "(default)";

static int compile(NeuronModel *m, NeuronCompilation **c)
{
	if (dev) CK(NeuronCompilation_createForDevices(m, (const NeuronDevice *const *)&dev, 1, c));
	else CK(NeuronCompilation_create(m, c));
	NeuronCompilation_setPreference(*c, 1 /* fast single answer */);
	CK(NeuronCompilation_finish(*c));
	return 0;
}

/* out[M,N] = in[M,K] * W[N,K]^T + b ; fp32 operands, computed in fp16 (relax) */
static int fc_test(uint32_t M, uint32_t K, uint32_t N, int iters, int check)
{
	NeuronModel *m; NeuronCompilation *c; NeuronExecution *e;
	uint32_t din[2] = {M, K}, dw[2] = {N, K}, db[1] = {N}, dout[2] = {M, N};
	NeuronOperandType tin = {NEURON_TENSOR_FLOAT32, 2, din, 0, 0}, tw = {NEURON_TENSOR_FLOAT32, 2, dw, 0, 0},
		tb = {NEURON_TENSOR_FLOAT32, 1, db, 0, 0}, tout = {NEURON_TENSOR_FLOAT32, 2, dout, 0, 0},
		ts = {NEURON_INT32, 0, NULL, 0, 0};
	float *in = malloc(sizeof(float) * M * K), *w = malloc(sizeof(float) * (size_t)N * K),
	      *b = malloc(sizeof(float) * N), *out = calloc((size_t)M * N, sizeof(float));
	srand(1);
	for (size_t i = 0; i < (size_t)M * K; i++) in[i] = (rand() % 2001 - 1000) / 1000.0f;
	for (size_t i = 0; i < (size_t)N * K; i++) w[i] = (rand() % 2001 - 1000) / 1000.0f / sqrtf(K);
	for (uint32_t i = 0; i < N; i++) b[i] = (rand() % 201 - 100) / 1000.0f;
	int32_t act = NEURON_FUSED_NONE;
	CK(NeuronModel_create(&m));
	CK(NeuronModel_addOperand(m, &tin)); CK(NeuronModel_addOperand(m, &tw)); CK(NeuronModel_addOperand(m, &tb));
	CK(NeuronModel_addOperand(m, &ts)); CK(NeuronModel_addOperand(m, &tout));
	CK(NeuronModel_setOperandValue(m, 1, w, sizeof(float) * (size_t)N * K));
	CK(NeuronModel_setOperandValue(m, 2, b, sizeof(float) * N));
	CK(NeuronModel_setOperandValue(m, 3, &act, sizeof(act)));
	uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4}, mi[1] = {0};
	CK(NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, ins, 1, outs));
	CK(NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, outs));
	CK(NeuronModel_relaxComputationFloat32toFloat16(m, true));
	CK(NeuronModel_finish(m));
	double t0 = now();
	if (compile(m, &c)) return -1;
	double tc = now() - t0;
	CK(NeuronExecution_create(c, &e));
	CK(NeuronExecution_setInput(e, 0, NULL, in, sizeof(float) * M * K));
	CK(NeuronExecution_setOutput(e, 0, NULL, out, sizeof(float) * M * N));
	CK(NeuronExecution_compute(e)); /* warm-up */
	t0 = now();
	for (int i = 0; i < iters; i++) CK(NeuronExecution_compute(e));
	double dt = (now() - t0) / iters;
	double maxerr = 0, maxref = 0;
	if (check) {
		uint32_t rows = M < 4 ? M : 4;
		for (uint32_t r = 0; r < rows; r++) for (uint32_t n = 0; n < N; n++) {
			double s = b[n];
			for (uint32_t k = 0; k < K; k++) s += (double)in[(size_t)r * K + k] * w[(size_t)n * K + k];
			double d = fabs(s - out[(size_t)r * N + n]);
			if (d > maxerr) maxerr = d;
			if (fabs(s) > maxref) maxref = fabs(s);
		}
	}
	printf("FC M=%-4u K=%u N=%u: compile %.2f s, %.3f ms/run, %.1f GFLOPS, fp16 weights %.1f GB/s%s",
	       M, K, N, tc, dt * 1e3, 2.0 * M * K * N / dt / 1e9, 2.0 * K * N / dt / 1e9, check ? "" : "\n");
	if (check) printf(", max error %.4f (max |y| %.2f) %s\n", maxerr, maxref, maxerr < 0.02 * maxref + 1e-3 ? "OK" : "MISMATCH");
	NeuronExecution_free(e); NeuronCompilation_free(c); NeuronModel_free(m);
	free(in); free(w); free(b); free(out);
	return 0;
}

static int add_test(void)
{
	NeuronModel *m; NeuronCompilation *c; NeuronExecution *e;
	uint32_t d[2] = {1, 1024};
	NeuronOperandType t = {NEURON_TENSOR_FLOAT32, 2, d, 0, 0}, ts = {NEURON_INT32, 0, NULL, 0, 0};
	float a[1024], bb[1024], o[1024]; int32_t act = 0;
	for (int i = 0; i < 1024; i++) { a[i] = i * 0.5f; bb[i] = 1000 - i; }
	CK(NeuronModel_create(&m));
	CK(NeuronModel_addOperand(m, &t)); CK(NeuronModel_addOperand(m, &t)); CK(NeuronModel_addOperand(m, &ts)); CK(NeuronModel_addOperand(m, &t));
	CK(NeuronModel_setOperandValue(m, 2, &act, sizeof(act)));
	uint32_t ins[3] = {0, 1, 2}, outs[1] = {3}, mi[2] = {0, 1};
	CK(NeuronModel_addOperation(m, NEURON_ADD, 3, ins, 1, outs));
	CK(NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, outs));
	CK(NeuronModel_relaxComputationFloat32toFloat16(m, true));
	CK(NeuronModel_finish(m));
	if (compile(m, &c)) return -1;
	CK(NeuronExecution_create(c, &e));
	CK(NeuronExecution_setInput(e, 0, NULL, a, sizeof a)); CK(NeuronExecution_setInput(e, 1, NULL, bb, sizeof bb));
	CK(NeuronExecution_setOutput(e, 0, NULL, o, sizeof o));
	CK(NeuronExecution_compute(e));
	double me = 0; for (int i = 0; i < 1024; i++) { double d2 = fabs(o[i] - (a[i] + bb[i])); if (d2 > me) me = d2; }
	printf("ADD 1x1024: o[0]=%.2f o[1023]=%.2f, max error %.3f %s\n", o[0], o[1023], me, me < 1.0 ? "OK" : "MISMATCH");
	NeuronExecution_free(e); NeuronCompilation_free(c); NeuronModel_free(m);
	return 0;
}

int main(int argc, char **argv)
{
	const char *want = argc > 1 ? argv[1] : "mdla";
	uint32_t K = argc > 2 ? atoi(argv[2]) : 4096, N = argc > 3 ? atoi(argv[3]) : 4096, n = 0;
	NeuronRuntimeVersion v;
	CK(Neuron_getVersion(&v));
	printf("Neuron runtime %u.%u.%u\n", v.major, v.minor, v.patch);
	CK(Neuron_getDeviceCount(&n));
	for (uint32_t i = 0; i < n; i++) {
		NeuronDevice *d; const char *nm = "?";
		if (Neuron_getDevice(i, &d) == 0) NeuronDevice_getName(d, &nm);
		printf("  device %u: %s\n", i, nm);
		if (!dev && strcmp(want, "auto") && strstr(nm, want)) { dev = d; devname = nm; }
	}
	printf("selected: %s\n", devname);
	if (add_test()) return 1;
	if (fc_test(1, K, N, 50, 1)) return 1;
	if (fc_test(16, K, N, 30, 1)) return 1;
	if (fc_test(128, K, N, 20, 1)) return 1;
	return 0;
}
