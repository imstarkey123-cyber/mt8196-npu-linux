// SPDX-License-Identifier: GPL-2.0
// qwen_run: greedy decoding of a Qwen3 model compiled into one DLA (one token per inference)
//   qwen_run <model.dla> <emb.f16> <vocab.bin> <n_gen> <token ids of the prompt...>
// DLA I/O (compiled with --suppress-input --suppress-output, so raw fp16):
//   inputs : h[D], cos[HD], sin[HD], mask[C+1], kc0, vc0, kc1, vc1 ... ([KV][C][HD] each)
//   outputs: k0, v0, k1, v1 ... ([KV][HD] each), logits[V]
// Model dims come from env (defaults = Qwen3-4B): QD, QHD, QKV, QL, QV, QC, QTHETA
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct { int ionFd; } BufferAttribute;
typedef struct { uint32_t deviceKind; uint8_t MDLACoreOption; uint8_t CPUThreadNum; bool sIn, sOut; } EnvOptions;
int NeuronRuntime_create(const EnvOptions *o, void **rt);
int NeuronRuntime_loadNetworkFromFile(void *rt, const char *path);
int NeuronRuntime_getInputNumber(void *rt, size_t *n);
int NeuronRuntime_getOutputNumber(void *rt, size_t *n);
int NeuronRuntime_getInputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_getOutputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_setInput(void *rt, uint64_t h, const void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_setOutput(void *rt, uint64_t h, void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_inference(void *rt);
void NeuronRuntime_release(void *rt);

typedef _Float16 f16;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int envi(const char *k, int d) { const char *v = getenv(k); return v ? atoi(v) : d; }
#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s\n", _r, #x); exit(1); } } while (0)

static void *map_file(const char *p, size_t *n)
{
	int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
	struct stat st; fstat(fd, &st); *n = st.st_size;
	void *m = mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0); close(fd);
	if (m == MAP_FAILED) { perror("mmap"); exit(1); }
	return m;
}

/* vocab.bin: for each id: u16 length, bytes */
static char **vocab; static uint16_t *vlen;
static void load_vocab(const char *p, int V)
{
	size_t n; uint8_t *m = map_file(p, &n), *q = m;
	vocab = calloc(V, sizeof *vocab); vlen = calloc(V, 2);
	for (int i = 0; i < V && q + 2 <= m + n; i++) { vlen[i] = q[0] | q[1] << 8; vocab[i] = (char *)q + 2; q += 2 + vlen[i]; }
}

int main(int argc, char **argv)
{
	if (argc < 6) { fprintf(stderr, "usage: %s model.dla emb.f16 vocab.bin n_gen ids...\n", argv[0]); return 2; }
	const int D = envi("QD", 2560), HD = envi("QHD", 128), KV = envi("QKV", 8), L = envi("QL", 36);
	const int V = envi("QV", 151936), C = envi("QC", 511);
	const double theta = envi("QTHETA", 1000000);
	int ngen = atoi(argv[4]), np_ = argc - 5;
	int *toks = malloc(sizeof(int) * (np_ + ngen));
	for (int i = 0; i < np_; i++) toks[i] = atoi(argv[5 + i]);

	size_t en; const f16 *emb = map_file(argv[2], &en);
	if (en != (size_t)V * D * 2) { fprintf(stderr, "emb size %zu != V*D*2\n", en); return 1; }
	load_vocab(argv[3], V);

	/* argv[1] = part1.dla[,part2.dla...]; each part: in h,cos,sin,mask,caches; out k/v..., then h (or logits) */
	struct part { void *rt; int L; size_t ni, no; void **in, **out; size_t *isz, *osz; } P[8]; int np = 0;
	EnvOptions eo = { 1u << 2, 0, 0, false, false };
	BufferAttribute ba = { -1 };
	double t0 = now();
	f16 *cs = aligned_alloc(64, 4096), *sn = aligned_alloc(64, 4096), *mask = aligned_alloc(64, ((C + 1) * 2 + 63) & ~63UL);
	char *list = strdup(argv[1]);
	for (char *tk = strtok(list, ","); tk; tk = strtok(NULL, ",")) {
		struct part *p = &P[np++];
		CK(NeuronRuntime_create(&eo, &p->rt));
		CK(NeuronRuntime_loadNetworkFromFile(p->rt, tk));
		CK(NeuronRuntime_getInputNumber(p->rt, &p->ni)); CK(NeuronRuntime_getOutputNumber(p->rt, &p->no));
		p->L = (p->ni - 4) / 2;
		if (p->no < (size_t)(2 * p->L + 1)) { fprintf(stderr, "%s: I/O %zu/%zu\n", tk, p->ni, p->no); return 1; }
		p->in = calloc(p->ni, sizeof(void *)); p->out = calloc(p->no, sizeof(void *));
		p->isz = calloc(p->ni, sizeof(size_t)); p->osz = calloc(p->no, sizeof(size_t));
		for (size_t i = 0; i < p->ni; i++) CK(NeuronRuntime_getInputPaddedSize(p->rt, i, &p->isz[i]));
		for (size_t i = 0; i < p->no; i++) {
			CK(NeuronRuntime_getOutputPaddedSize(p->rt, i, &p->osz[i]));
			p->out[i] = aligned_alloc(64, (p->osz[i] + 63) & ~63UL);
		}
		p->in[0] = np == 1 ? aligned_alloc(64, (p->isz[0] + 63) & ~63UL) : P[np - 2].out[P[np - 2].no - 1];
		p->in[1] = cs; p->in[2] = sn; p->in[3] = mask;
		for (size_t i = 4; i < p->ni; i++) { p->in[i] = aligned_alloc(64, (p->isz[i] + 63) & ~63UL); memset(p->in[i], 0, p->isz[i]); }
		size_t csz = (size_t)KV * C * HD * 2;
		if (p->isz[0] != (size_t)D * 2 || (p->ni > 4 && p->isz[4] != csz) || p->isz[3] != (size_t)(C + 1) * 2)
			fprintf(stderr, "warning: %s padded sizes h=%zu mask=%zu cache=%zu (want %zu)\n", tk, p->isz[0], p->isz[3], p->ni > 4 ? p->isz[4] : 0, csz);
		for (size_t i = 0; i < p->ni; i++) CK(NeuronRuntime_setInput(p->rt, i, p->in[i], p->isz[i], ba));
		for (size_t i = 0; i < p->no; i++) CK(NeuronRuntime_setOutput(p->rt, i, p->out[i], p->osz[i], ba));
	}
	int Ltot = 0; for (int i = 0; i < np; i++) Ltot += P[i].L;
	if (Ltot != L) fprintf(stderr, "note: parts have %d layers (QL=%d)\n", Ltot, L);
	struct part *pl = &P[np - 1]; int nch = pl->no - 2 * pl->L; size_t vt = 0;
	for (int i = 0; i < nch; i++) vt += pl->osz[2 * pl->L + i] / 2;
	if (vt != (size_t)V) { fprintf(stderr, "logit chunks total %zu != V\n", vt); return 1; }
	printf("loaded %d part(s), %d layers in %.1fs\n", np, Ltot, now() - t0);
	f16 *h = P[0].in[0];
	for (int j = 0; j <= C; j++) mask[j] = (f16)-30000.0f;
	mask[C] = 0;                                   /* the new token always attends to itself */
	int total = np_ + ngen; if (total > C) { fprintf(stderr, "context %d > %d\n", total, C); return 1; }
	double tp = 0, tg = 0; int ng = 0;
	for (int pos = 0; pos < total; pos++) {
		int t = toks[pos];
		memcpy(h, emb + (size_t)t * D, D * 2);
		for (int i = 0; i < HD / 2; i++) {
			double an = pos / pow(theta, 2.0 * i / HD);
			cs[i] = cs[i + HD / 2] = (f16)cos(an); sn[i] = sn[i + HD / 2] = (f16)sin(an);
		}
		double ts = now();
		for (int pi = 0; pi < np; pi++) {          /* the runtime copies inputs at setInput time: re-set every step */
			for (size_t i = 0; i < P[pi].ni; i++) CK(NeuronRuntime_setInput(P[pi].rt, i, P[pi].in[i], P[pi].isz[i], ba));
			for (size_t i = 0; i < P[pi].no; i++) CK(NeuronRuntime_setOutput(P[pi].rt, i, P[pi].out[i], P[pi].osz[i], ba));
			CK(NeuronRuntime_inference(P[pi].rt));
		}
		double dt = now() - ts;
		for (int pi = 0; pi < np; pi++)
			for (int l = 0; l < P[pi].L; l++)          /* append new K/V at slot pos */
				for (int k2 = 0; k2 < 2; k2++) {
					f16 *dst = P[pi].in[4 + 2 * l + k2], *src = P[pi].out[2 * l + k2];
					for (int kv = 0; kv < KV; kv++) memcpy(dst + ((size_t)kv * C + pos) * HD, src + (size_t)kv * HD, HD * 2);
				}
		mask[pos] = 0;
		if (pos < np_ - 1 && !getenv("QDUMP")) { tp += dt; continue; }
		int best = 0, base = 0; float bv = -1e30f;
		for (int c2 = 0; c2 < nch; c2++) {
			const f16 *lg = pl->out[2 * pl->L + c2]; int n = pl->osz[2 * pl->L + c2] / 2;
			for (int i = 0; i < n; i++) if ((float)lg[i] > bv) { bv = lg[i]; best = base + i; }
			base += n;
		}
		if (getenv("QDUMP")) {
			for (int pi = 0; pi < np; pi++) {
				const f16 *o = P[pi].out[P[pi].no - 1]; const f16 *k = P[pi].out[0]; double sa = 0, sk = 0;
				for (int i = 0; i < 256; i++) { sa += fabs((float)o[i]); sk += fabs((float)k[i]); }
				fprintf(stderr, "[pos %d tok %d] part%d last-out sum|.| %.3f  k0 sum %.3f  h-in[0..2] %.3f %.3f\n", pos, t, pi, sa, sk, (float)((f16*)P[pi].in[0])[0], (float)((f16*)P[pi].in[0])[1]);
			}
			fprintf(stderr, "   best %d logit %.3f\n", best, bv);
		}
		if (pos == np_ - 1) tp += dt; else { tg += dt; ng++; }
		fwrite(vocab[best], 1, vlen[best], stdout); fflush(stdout);
		if (pos + 1 < total) toks[pos + 1] = best;
		if (best == 151645 || best == 151643 || pos + 1 >= total) break;
	}
	printf("\n--- prompt %d tok: %.1f ms/tok | generation %d tok: %.1f ms/tok = %.1f tok/s\n",
	       np_, tp / np_ * 1e3, ng, ng ? tg / ng * 1e3 : 0, ng ? ng / tg : 0);
	fprintf(stderr, "ids:"); for (int i = np_; i < total && i < np_ + ng + 1; i++) fprintf(stderr, " %d", toks[i]); fprintf(stderr, "\n");
	for (int i = 0; i < np; i++) NeuronRuntime_release(P[i].rt);
	return 0;
}
