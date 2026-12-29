// SPDX-License-Identifier: GPL-2.0
// npu_bench: fp16 vs int8 on the MediaTek APU (MDLA) through the Neuron Adapter C API.
//
//   npu_bench fc    <fp16|int8> M K N          one FULLY_CONNECTED, checked against the CPU
//   npu_bench chain <fp16|int8> L M D F        L layer pairs D->F->D in ONE graph (LLM-like MLP stack)
//
// int8 = NEURON_TENSOR_QUANT8_ASYMM activations and weights (per-tensor), int32 bias.
// fp16 = float32 operands with relaxComputationFloat32toFloat16.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdbool.h>
#include "neuron_types.h"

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
int NeuronCompilation_createForDevices(NeuronModel *m, const NeuronDevice *const *d, uint32_t n, NeuronCompilation **c);
int NeuronCompilation_setPreference(NeuronCompilation *c, int32_t p);
int NeuronCompilation_setOptimizationString(NeuronCompilation *c, const char *s);
int NeuronCompilation_setOptimizationHint(NeuronCompilation *c, uint32_t h);
int NeuronCompilation_createWithOptions(NeuronModel *m, NeuronCompilation **c, const char *opt);
int NeuronCompilation_setOnlyAllowOptimizationString(NeuronCompilation *c, bool allow);
int NeuronCompilation_getOptimizationString(NeuronCompilation *c, const char **s);
int NeuronCompilation_getCompiledNetworkSize(NeuronCompilation *c, size_t *size);
int NeuronCompilation_storeCompiledNetwork(NeuronCompilation *c, void *buf, size_t size);
int NeuronCompilation_finish(NeuronCompilation *c);
void NeuronCompilation_free(NeuronCompilation *c);
int NeuronExecution_create(NeuronCompilation *c, NeuronExecution **e);
void NeuronExecution_free(NeuronExecution *e);
int NeuronExecution_setInput(NeuronExecution *e, int32_t i, const NeuronOperandType *t, const void *b, size_t len);
int NeuronExecution_setOutput(NeuronExecution *e, int32_t i, const NeuronOperandType *t, void *b, size_t len);
int NeuronExecution_compute(NeuronExecution *e);

#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s (line %d)\n", _r, #x, __LINE__); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static NeuronDevice *mdla;
static int q8;                       /* 1 = int8, 0 = fp16 */
static const float ACT_SCALE = 1.0f / 64, W_SCALE = 1.0f / 2048;  /* activations ±2, weights ±1/16 */
static const int32_t ZP = 128;

static uint32_t rnd_state = 1;
static uint32_t rnd(void) { rnd_state = rnd_state * 1103515245u + 12345u; return rnd_state >> 8; }

/* adds a [rows,cols] activation tensor operand, returns index */
static int32_t nidx;
static int32_t add_act(NeuronModel *m, uint32_t *dims)
{
	NeuronOperandType t = {q8 ? NEURON_TENSOR_QUANT8_ASYMM : NEURON_TENSOR_FLOAT32, 2, dims,
			       q8 ? ACT_SCALE : 0, q8 ? ZP : 0};
	CK(NeuronModel_addOperand(m, &t));
	return nidx++;
}

/* adds FC(in -> out) with random weights [N,K]; returns output operand index. If wq/bq given, keeps a copy. */
static int32_t add_fc(NeuronModel *m, int32_t in, uint32_t M, uint32_t K, uint32_t N, uint8_t **wkeep, int32_t **bkeep)
{
	uint32_t dw[2] = {N, K}, db[1] = {N}, dout[2] = {M, N};
	NeuronOperandType tw, tb, ts = {NEURON_INT32, 0, NULL, 0, 0};
	size_t nw = (size_t)N * K;
	int32_t iw, ib, is;
	if (q8) {
		tw = (NeuronOperandType){NEURON_TENSOR_QUANT8_ASYMM, 2, dw, W_SCALE, ZP};
		tb = (NeuronOperandType){NEURON_TENSOR_INT32, 1, db, ACT_SCALE * W_SCALE, 0};
	} else {
		tw = (NeuronOperandType){NEURON_TENSOR_FLOAT32, 2, dw, 0, 0};
		tb = (NeuronOperandType){NEURON_TENSOR_FLOAT32, 1, db, 0, 0};
	}
	CK(NeuronModel_addOperand(m, &tw)); iw = nidx++;
	CK(NeuronModel_addOperand(m, &tb)); ib = nidx++;
	CK(NeuronModel_addOperand(m, &ts)); is = nidx++;
	int32_t out = add_act(m, dout);
	/* weights: uniform ±(range) scaled so output stays ~ in the activation range: |w| ≲ 2/sqrt(K) */
	int wspan = (int)(2.0f / sqrtf(K) / W_SCALE); if (wspan < 1) wspan = 1; if (wspan > 127) wspan = 127;
	if (q8) {
		uint8_t *w = malloc(nw); int32_t *b = malloc(4 * N);
		for (size_t i = 0; i < nw; i++) w[i] = (uint8_t)(ZP + (int)(rnd() % (2 * wspan + 1)) - wspan);
		for (uint32_t i = 0; i < N; i++) b[i] = (int32_t)(rnd() % 2001) - 1000;
		CK(NeuronModel_setOperandValue(m, iw, w, nw));
		CK(NeuronModel_setOperandValue(m, ib, b, 4 * N));
		if (wkeep) { *wkeep = w; *bkeep = b; }   /* buffers must outlive NeuronModel_finish */
	} else {
		float *w = malloc(4 * nw), *b = malloc(4 * N);
		for (size_t i = 0; i < nw; i++) w[i] = ((int)(rnd() % (2 * wspan + 1)) - wspan) * W_SCALE;
		for (uint32_t i = 0; i < N; i++) b[i] = ((int)(rnd() % 2001) - 1000) * ACT_SCALE * W_SCALE;
		CK(NeuronModel_setOperandValue(m, iw, w, 4 * nw));
		CK(NeuronModel_setOperandValue(m, ib, b, 4 * N));
	}
	int32_t act = NEURON_FUSED_NONE;
	CK(NeuronModel_setOperandValue(m, is, &act, sizeof act));
	uint32_t ins[4] = {(uint32_t)in, (uint32_t)iw, (uint32_t)ib, (uint32_t)is}, outs[1] = {(uint32_t)out};
	CK(NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, ins, 1, outs));
	return out;
}

static NeuronCompilation *build(NeuronModel *m, int32_t in, int32_t out, double *tcomp)
{
	uint32_t i1[1] = {(uint32_t)in}, o1[1] = {(uint32_t)out};
	NeuronCompilation *c;
	CK(NeuronModel_identifyInputsAndOutputs(m, 1, i1, 1, o1));
	if (!q8) CK(NeuronModel_relaxComputationFloat32toFloat16(m, true));
	CK(NeuronModel_finish(m));
	double t0 = now();
	const char *cwo = getenv("NPU_CWO");   /* compile options via createWithOptions */
	if (cwo) CK(NeuronCompilation_createWithOptions(m, &c, cwo));
	else CK(NeuronCompilation_createForDevices(m, (const NeuronDevice *const *)&mdla, 1, &c));
	NeuronCompilation_setPreference(c, 1);
	if (getenv("NPU_ONLY")) { int r = NeuronCompilation_setOnlyAllowOptimizationString(c, true); if (r) fprintf(stderr, "setOnlyAllow -> %d\n", r); }
	const char *opt = getenv("NPU_OPT");   /* e.g. "--num-mdla=2" */
	if (opt && *opt) { int r = NeuronCompilation_setOptimizationString(c, opt); if (r) fprintf(stderr, "setOptimizationString(%s) -> %d\n", opt, r); }
	if (getenv("NPU_HINT")) NeuronCompilation_setOptimizationHint(c, (uint32_t)strtoul(getenv("NPU_HINT"), NULL, 0));
	CK(NeuronCompilation_finish(c));
	*tcomp = now() - t0;
	if (getenv("NPU_STORE")) { size_t n = 0; NeuronCompilation_getCompiledNetworkSize(c, &n); void *b = malloc(n);
		int r = NeuronCompilation_storeCompiledNetwork(c, b, n); FILE *f = fopen(getenv("NPU_STORE"), "wb"); fwrite(b, 1, n, f); fclose(f);
		fprintf(stderr, "stored %zu B -> %s (%d)\n", n, getenv("NPU_STORE"), r); free(b); }
	if (getenv("NPU_SHOWOPT")) { const char *os = NULL; int r = NeuronCompilation_getOptimizationString(c, &os); fprintf(stderr, "optstring(%d): %s\n", r, os ? os : "(null)"); }
	return c;
}

static double run(NeuronCompilation *c, void *in, size_t inb, void *out, size_t outb, int iters)
{
	NeuronExecution *e;
	CK(NeuronExecution_create(c, &e));
	CK(NeuronExecution_setInput(e, 0, NULL, in, inb));
	CK(NeuronExecution_setOutput(e, 0, NULL, out, outb));
	CK(NeuronExecution_compute(e));
	double t0 = now();
	for (int i = 0; i < iters; i++) CK(NeuronExecution_compute(e));
	double dt = (now() - t0) / iters;
	NeuronExecution_free(e);
	return dt;
}

static void fc_mode(uint32_t M, uint32_t K, uint32_t N)
{
	NeuronModel *m; uint32_t din[2] = {M, K};
	uint8_t *w = NULL; int32_t *b = NULL; double tc;
	nidx = 0; CK(NeuronModel_create(&m));
	int32_t in = add_act(m, din), out = add_fc(m, in, M, K, N, &w, &b);
	NeuronCompilation *c = build(m, in, out, &tc);
	size_t es = q8 ? 1 : 4, inb = (size_t)M * K * es, outb = (size_t)M * N * es;
	void *x = malloc(inb), *y = calloc(1, outb);
	for (size_t i = 0; i < (size_t)M * K; i++) {
		int v = (int)(rnd() % 129) - 64;   /* ±1.0 */
		if (q8) ((uint8_t *)x)[i] = (uint8_t)(ZP + v); else ((float *)x)[i] = v * ACT_SCALE;
	}
	int iters = M * K * (double)N > 1e10 ? 10 : 40;
	double dt = run(c, x, inb, y, outb, iters);
	double wbytes = (double)K * N * (q8 ? 1 : 2);
	printf("FC %-4s M=%-4u K=%-5u N=%-5u compile %.2fs  %.3f ms  %7.1f G%s  weights %5.1f GB/s",
	       q8 ? "int8" : "fp16", M, K, N, tc, dt * 1e3, 2.0 * M * K * N / dt / 1e9, q8 ? "OPS  " : "FLOPS",
	       wbytes / dt / 1e9);
	if (q8) {   /* CPU reference with the same quantization; report LSB error over first rows */
		int maxlsb = 0; uint32_t rows = M < 2 ? M : 2;
		for (uint32_t r = 0; r < rows; r++) for (uint32_t n = 0; n < N; n++) {
			long acc = b[n];
			for (uint32_t k = 0; k < K; k++)
				acc += (long)(((uint8_t *)x)[(size_t)r * K + k] - ZP) * (w[(size_t)n * K + k] - ZP);
			double real = acc * (double)ACT_SCALE * W_SCALE;
			long q = lround(real / ACT_SCALE) + ZP; if (q < 0) q = 0; if (q > 255) q = 255;
			int d = abs((int)q - ((uint8_t *)y)[(size_t)r * N + n]);
			if (d > maxlsb) maxlsb = d;
		}
		printf("  max err %d LSB %s", maxlsb, maxlsb <= 1 ? "OK" : "MISMATCH");
	}
	printf("\n");
	NeuronCompilation_free(c); NeuronModel_free(m); free(x); free(y); free(w); free(b);
}

static void chain_mode(uint32_t L, uint32_t M, uint32_t D, uint32_t F)
{
	NeuronModel *m; uint32_t din[2] = {M, D}; double tc;
	nidx = 0; CK(NeuronModel_create(&m));
	int32_t in = add_act(m, din), cur = in;
	for (uint32_t l = 0; l < L; l++) {
		cur = add_fc(m, cur, M, D, F, NULL, NULL);
		cur = add_fc(m, cur, M, F, D, NULL, NULL);
	}
	NeuronCompilation *c = build(m, in, cur, &tc);
	size_t es = q8 ? 1 : 4, inb = (size_t)M * D * es;
	void *x = calloc(1, inb), *y = calloc(1, inb);
	int it = getenv("NPU_ITERS") ? atoi(getenv("NPU_ITERS")) : 10;
	double dt = run(c, x, inb, y, inb, it);
	double params = 2.0 * L * D * F, wbytes = params * (q8 ? 1 : 2);
	printf("CHAIN %-4s L=%u (x2 FC) M=%u D=%u F=%u: %.2f GB weights, compile %.1fs, %.2f ms/graph, "
	       "%.1f GB/s, %.0f G%s, => %.1f graph/s\n",
	       q8 ? "int8" : "fp16", L, M, D, F, wbytes / 1e9, tc, dt * 1e3, wbytes / dt / 1e9,
	       2.0 * M * params / dt / 1e9, q8 ? "OPS" : "FLOPS", 1.0 / dt);
	NeuronCompilation_free(c); NeuronModel_free(m); free(x); free(y);
}

int main(int argc, char **argv)
{
	if (argc < 3) { fprintf(stderr, "usage: see header of npu_bench.c\n"); return 2; }
	uint32_t n = 0;
	CK(Neuron_getDeviceCount(&n));
	for (uint32_t i = 0; i < n; i++) {
		NeuronDevice *d; const char *nm = "";
		if (Neuron_getDevice(i, &d) == 0 && NeuronDevice_getName(d, &nm) == 0 && strstr(nm, "mdla")) mdla = d;
	}
	if (!mdla) { fprintf(stderr, "no mtk-mdla device\n"); return 1; }
	q8 = !strcmp(argv[2], "int8");
	if (!strcmp(argv[1], "fc") && argc >= 6) fc_mode(atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
	else if (!strcmp(argv[1], "chain") && argc >= 7) chain_mode(atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
	else { fprintf(stderr, "bad args\n"); return 2; }
	return 0;
}
