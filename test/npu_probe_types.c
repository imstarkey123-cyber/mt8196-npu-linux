// SPDX-License-Identifier: GPL-2.0
// npu_probe_types: which operand type codes does Neuron 8.2.16 accept, and can a FULLY_CONNECTED
// with such weights (packed 4-bit if size suggests so) be compiled for the MDLA?
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <unistd.h>
#include <sys/wait.h>
#include "neuron_types.h"
int Neuron_getDeviceCount(uint32_t *n); int Neuron_getDevice(uint32_t i, NeuronDevice **d);
int NeuronDevice_getName(const NeuronDevice *d, const char **name);
int NeuronModel_create(NeuronModel **m); void NeuronModel_free(NeuronModel *m);
int NeuronModel_addOperand(NeuronModel *m, const NeuronOperandType *t);
int NeuronModel_setOperandValue(NeuronModel *m, int32_t i, const void *b, size_t len);
int NeuronModel_setOperandSymmPerChannelQuantParams(NeuronModel *m, int32_t i, const NeuronSymmPerChannelQuantParams *p);
int NeuronModel_addOperation(NeuronModel *m, int type, uint32_t ni, const uint32_t *in, uint32_t no, const uint32_t *out);
int NeuronModel_identifyInputsAndOutputs(NeuronModel *m, uint32_t ni, const uint32_t *in, uint32_t no, const uint32_t *out);
int NeuronModel_finish(NeuronModel *m);
int NeuronModel_getSupportedOperationsForDevices(const NeuronModel *m, const NeuronDevice *const *d, uint32_t n, bool *s);
int NeuronCompilation_createForDevices(NeuronModel *m, const NeuronDevice *const *d, uint32_t n, NeuronCompilation **c);
int NeuronCompilation_finish(NeuronCompilation *c); void NeuronCompilation_free(NeuronCompilation *c);
int NeuronModel_getExtensionOperandType(NeuronModel *m, const char *ext, uint16_t t, int32_t *type);

static NeuronDevice *mdla;
enum { K = 256, N = 256 };

/* FC: in uint8 [1,K] x W(type wt) [N,K] + bias int32 -> out uint8 [1,N] */
static const char *try_fc(int32_t wt, size_t wbytes, int perch)
{
	static char msg[128];
	NeuronModel *m; NeuronCompilation *c; bool sup = false;
	uint32_t din[2] = {1, K}, dw[2] = {N, K}, db[1] = {N}, dout[2] = {1, N};
	NeuronOperandType tin = {NEURON_TENSOR_QUANT8_ASYMM, 2, din, 1.f / 64, 128};
	NeuronOperandType tw = {wt, 2, dw, perch ? 0.f : 1.f / 2048, perch ? 0 : 8};
	NeuronOperandType tb = {NEURON_TENSOR_INT32, 1, db, perch ? 0.f : 1.f / 64 / 2048, 0};
	NeuronOperandType ts = {NEURON_INT32, 0, NULL, 0, 0}, tout = tin; tout.dimensions = dout;
	uint8_t *w = calloc(1, wbytes); int32_t *b = calloc(N, 4); int32_t act = 0; int r;
	float sc[N]; for (int i = 0; i < N; i++) sc[i] = 1.f / 2048;
	NeuronSymmPerChannelQuantParams pc = {0, N, sc};
	NeuronModel_create(&m);
	if ((r = NeuronModel_addOperand(m, &tin))) { snprintf(msg, sizeof msg, "addOperand(in) %d", r); return msg; }
	if ((r = NeuronModel_addOperand(m, &tw))) { snprintf(msg, sizeof msg, "addOperand(W) rejected %d", r); NeuronModel_free(m); return msg; }
	if (perch && (r = NeuronModel_setOperandSymmPerChannelQuantParams(m, 1, &pc))) { snprintf(msg, sizeof msg, "perChannel %d", r); return msg; }
	NeuronModel_addOperand(m, &tb); NeuronModel_addOperand(m, &ts); NeuronModel_addOperand(m, &tout);
	if ((r = NeuronModel_setOperandValue(m, 1, w, wbytes))) { snprintf(msg, sizeof msg, "setValue(W,%zu B) %d", wbytes, r); NeuronModel_free(m); return msg; }
	NeuronModel_setOperandValue(m, 2, b, N * 4); NeuronModel_setOperandValue(m, 3, &act, 4);
	uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4}, mi[1] = {0};
	if ((r = NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, ins, 1, outs))) { snprintf(msg, sizeof msg, "addOperation %d", r); NeuronModel_free(m); return msg; }
	NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, outs);
	if ((r = NeuronModel_finish(m))) { snprintf(msg, sizeof msg, "finish %d", r); NeuronModel_free(m); return msg; }
	NeuronModel_getSupportedOperationsForDevices(m, (const NeuronDevice *const *)&mdla, 1, &sup);
	r = NeuronCompilation_createForDevices(m, (const NeuronDevice *const *)&mdla, 1, &c);
	if (!r) r = NeuronCompilation_finish(c);
	snprintf(msg, sizeof msg, "MDLA supported=%d, compile %s (%d)", sup, r ? "ERROR" : "OK", r);
	NeuronModel_free(m); free(w); free(b);
	return msg;
}

int main(void)
{
	uint32_t n; Neuron_getDeviceCount(&n);
	for (uint32_t i = 0; i < n; i++) { NeuronDevice *d; const char *nm; Neuron_getDevice(i, &d); NeuronDevice_getName(d, &nm); if (strstr(nm, "mdla")) mdla = d; }
	printf("control: QUANT8_ASYMM weights: %s\n", try_fc(NEURON_TENSOR_QUANT8_ASYMM, N * K, 0));
	printf("control: QUANT8_SYMM_PER_CHANNEL: %s\n", try_fc(NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL, N * K, 1));
	int lo = getenv("TLO") ? atoi(getenv("TLO")) : 15, hi = getenv("THI") ? atoi(getenv("THI")) : 40;
	for (int32_t t = lo; t <= hi; t++) {
		for (int pk = 0; pk < 2; pk++) {
			fflush(stdout);
			pid_t p = fork();
			if (!p) { printf("type %2d, %s: %s\n", t, pk ? "byte/weight" : "4 bits     ", try_fc(t, pk ? N * K : N * K / 2, 0)); fflush(stdout); _exit(0); }
			int st; waitpid(p, &st, 0);
			if (!WIFEXITED(st)) printf("type %2d, %s: CRASH (signal %d)\n", t, pk ? "byte/weight" : "4 bits     ", WTERMSIG(st));
		}
	}
	/* extension operand types of com.mediatek.general_operation */
	NeuronModel *m; NeuronModel_create(&m);
	for (uint16_t t = 0; t < 0x0110; t++) {
		int32_t code; int r = NeuronModel_getExtensionOperandType(m, "com.mediatek.general_operation", t, &code);
		if (!r) printf("extension: type 0x%04x -> operand code %d\n", t, code);
	}
	return 0;
}
