// SPDX-License-Identifier: GPL-2.0
// npu_chatd2: Qwen3 on the MediaTek NPU with a long context.
//   npu_chatd2 dec_a.dla,dec_b.dla,... pre_a.dla,pre_b.dla,... emb.f16      env QC=<ctx>, QPT=<prefill tokens/call>
// Two graph sets share one KV cache (dma-buf, bound once, zero copy):
//   decode set  : 1 token per call;  prefill set: QPT tokens per call (left-padded last chunk).
// Cache layout per layer: K [KV][C][HD], V transposed [KV][HD][C] (graph built with --ntok, kqvt layout).
// stdin:  G <maxnew> <temp> <topk> <topp> <id>...   feed ids at the current position, then generate
//         P <n>                                       truncate the context to n tokens (prefix reuse)
//         R                                           reset (= P 0)
// stdout: READY <ctx>  |  T <id>  |  E <npr> <pr_ms> <ngen> <gen_ms> <pos>  |  E OVERFLOW <pos>  |  E POS <pos>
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
#include <sys/ioctl.h>
#include <linux/dma-heap.h>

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
int NeuronRuntime_getInputPaddedDimensions(void *rt, uint64_t h, uint32_t *d);

typedef _Float16 f16;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int envi(const char *k, int d) { const char *v = getenv(k); return v ? atoi(v) : d; }
#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s\n", _r, #x); exit(1); } } while (0)

static int heapfd;
struct buf { void *p; size_t n; int fd; };
static struct buf dbuf(size_t n)
{
	struct buf b = { 0, (n + 4095) & ~4095UL, -1 };
	struct dma_heap_allocation_data d = { .len = b.n, .fd_flags = O_RDWR | O_CLOEXEC };
	if (ioctl(heapfd, DMA_HEAP_IOCTL_ALLOC, &d) < 0) { perror("DMA_HEAP_IOCTL_ALLOC"); exit(1); }
	b.fd = d.fd; b.p = mmap(NULL, b.n, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0);
	if (b.p == MAP_FAILED) { perror("mmap"); exit(1); }
	memset(b.p, 0, b.n); return b;
}
static void *map_file(const char *p, size_t *n)
{
	int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
	struct stat st; fstat(fd, &st); *n = st.st_size;
	void *m = mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); return m;
}

static int D, HD, KV, G, C, V, NL, CP;     /* CP: padded row length of the transposed V cache */
static double theta;
static const f16 *emb;
static struct buf *KC, *VC;                 /* per global layer */

struct part { void *rt; int L, l0; size_t ni, no; struct buf *in, *out; };
struct set { int T, np, nch, MS; struct part P[4]; struct buf h, cs, sn, mask; };   /* MS: padded mask row length */
static struct set S[2]; static int nsets;

static void load_set(struct set *s, char *list, int T)
{
	s->T = T;
	s->h = dbuf((size_t)T * D * 2); s->cs = dbuf((size_t)T * HD * 2); s->sn = dbuf((size_t)T * HD * 2);
	s->mask = dbuf((size_t)T * G * (C + T + 64) * 2);
	EnvOptions eo = { 1u << 2, 0, 0, false, false };
	int l0 = 0;
	for (char *tk = strtok(list, ","); tk; tk = strtok(NULL, ",")) {
		struct part *p = &s->P[s->np++];
		CK(NeuronRuntime_create(&eo, &p->rt)); CK(NeuronRuntime_loadNetworkFromFile(p->rt, tk));
		CK(NeuronRuntime_getInputNumber(p->rt, &p->ni)); CK(NeuronRuntime_getOutputNumber(p->rt, &p->no));
		p->L = (p->ni - 4) / 2; p->l0 = l0; l0 += p->L;
		{ uint32_t d[16] = { 0 };
		  CK(NeuronRuntime_getInputPaddedDimensions(p->rt, 3, d)); s->MS = d[3];
		  if (s->MS < C + T || s->MS > C + T + 64) { fprintf(stderr, "unexpected mask dims %u\n", d[3]); exit(1); }
		  memset(d, 0, sizeof d); CK(NeuronRuntime_getInputPaddedDimensions(p->rt, 5, d));
		  if ((int)d[3] != CP) { fprintf(stderr, "V cache row %u != %d\n", d[3], CP); exit(1); } }
		p->in = calloc(p->ni, sizeof(struct buf)); p->out = calloc(p->no, sizeof(struct buf));
		for (size_t i = 0; i < p->no; i++) { size_t sz; CK(NeuronRuntime_getOutputPaddedSize(p->rt, i, &sz)); p->out[i] = dbuf(sz); }
		p->in[0] = s->np == 1 ? s->h : s->P[s->np - 2].out[s->P[s->np - 2].no - 1];
		p->in[1] = s->cs; p->in[2] = s->sn; p->in[3] = s->mask;
		for (int l = 0; l < p->L; l++) { p->in[4 + 2 * l] = KC[p->l0 + l]; p->in[5 + 2 * l] = VC[p->l0 + l]; }
		for (size_t i = 0; i < p->ni; i++) {
			size_t sz; CK(NeuronRuntime_getInputPaddedSize(p->rt, i, &sz));
			if (sz > p->in[i].n) { fprintf(stderr, "input %zu of %s: need %zu, have %zu\n", i, tk, sz, p->in[i].n); exit(1); }
			CK(NeuronRuntime_setInput(p->rt, i, p->in[i].p, sz, (BufferAttribute){ p->in[i].fd }));
		}
		for (size_t i = 0; i < p->no; i++) CK(NeuronRuntime_setOutput(p->rt, i, p->out[i].p, p->out[i].n, (BufferAttribute){ p->out[i].fd }));
	}
	if (l0 != NL) { fprintf(stderr, "set has %d layers, expected %d\n", l0, NL); exit(1); }
	s->nch = s->P[s->np - 1].no - 2 * s->P[s->np - 1].L;
}

static float *logit;
static int pos;

/* run n (<= T) tokens at positions pos..pos+n-1, right-aligned in the T rows; append their K/V; logits of the last one */
static void run(struct set *s, const int *ids, int n)
{
	int T = s->T, off = T - n;
	f16 *h = s->h.p, *cs = s->cs.p, *sn = s->sn.p, *mk = s->mask.p;
	for (int t = 0; t < T; t++) {
		int real = t >= off, id = real ? ids[t - off] : ids[0], p = pos + (real ? t - off : 0);
		memcpy(h + (size_t)t * D, emb + (size_t)id * D, D * 2);
		for (int i = 0; i < HD / 2; i++) {
			double an = p / pow(theta, 2.0 * i / HD);
			cs[t * HD + i] = cs[t * HD + i + HD / 2] = (f16)cos(an); sn[t * HD + i] = sn[t * HD + i + HD / 2] = (f16)sin(an);
		}
		for (int g = 0; g < G; g++) {
			f16 *row = mk + (size_t)(t * G + g) * s->MS;
			for (int j = 0; j < C; j++) row[j] = j < pos ? (f16)0 : (f16)-30000.0f;
			for (int j = 0; j < T; j++) row[C + j] = (real ? (j >= off && j <= t) : j == t) ? (f16)0 : (f16)-30000.0f;
		}
	}
	for (int pi = 0; pi < s->np; pi++) CK(NeuronRuntime_inference(s->P[pi].rt));
	for (int pi = 0; pi < s->np; pi++) {
		struct part *p = &s->P[pi];
		for (int l = 0; l < p->L; l++) {
			const f16 *ko = p->out[2 * l].p, *vo = p->out[2 * l + 1].p;       /* [KV][T][HD] */
			f16 *kc = KC[p->l0 + l].p, *vc = VC[p->l0 + l].p;
			for (int kv = 0; kv < KV; kv++)
				for (int t = off; t < T; t++) {
					int q = pos + t - off;
					memcpy(kc + ((size_t)kv * C + q) * HD, ko + ((size_t)kv * T + t) * HD, HD * 2);
					const f16 *vr = vo + ((size_t)kv * T + t) * HD;
					for (int d = 0; d < HD; d++) vc[((size_t)kv * HD + d) * CP + q] = vr[d];
				}
		}
	}
	pos += n;
	struct part *pl = &s->P[s->np - 1]; int base = 0;
	for (int c2 = 0; c2 < s->nch; c2++) {
		const f16 *lg = pl->out[2 * pl->L + c2].p; int m = pl->out[2 * pl->L + c2].n / 2;
		size_t real; CK(NeuronRuntime_getOutputPaddedSize(pl->rt, 2 * pl->L + c2, &real)); m = real / 2;
		for (int i = 0; i < m && base + i < V; i++) logit[base + i] = lg[i];
		base += m;
	}
}

static int sample(float temp, int topk, float topp)
{
	int best = 0;
	for (int i = 1; i < V; i++) if (logit[i] > logit[best]) best = i;
	if (temp <= 0 || topk == 1) return best;
	if (topk <= 0 || topk > 256) topk = 256;
	static float tv[256]; static int ti[256]; int n = 0;
	for (int i = 0; i < V; i++) {
		float v = logit[i];
		if (n < topk) { int j = n++; while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j--; } tv[j] = v; ti[j] = i; }
		else if (v > tv[n - 1]) { int j = n - 1; while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j--; } tv[j] = v; ti[j] = i; }
	}
	double p[256], s = 0;
	for (int i = 0; i < n; i++) { p[i] = exp((tv[i] - tv[0]) / temp); s += p[i]; }
	double c = 0; int m = n;
	for (int i = 0; i < n; i++) { p[i] /= s; c += p[i]; if (c >= topp) { m = i + 1; break; } }
	double r = drand48() * (c < 1 ? c : 1), a = 0;
	for (int i = 0; i < m; i++) { a += p[i]; if (r <= a) return ti[i]; }
	return ti[m - 1];
}

int main(int argc, char **argv)
{
	if (argc < 3) { fprintf(stderr, "usage: %s dec.dla,... [pre.dla,...] emb.f16\n", argv[0]); return 2; }
	D = envi("QD", 2560); HD = envi("QHD", 128); KV = envi("QKV", 8); G = envi("QG", 4); V = envi("QV", 151936);
	NL = envi("QL", 36); C = envi("QC", 4095); theta = envi("QTHETA", 1000000);
	int PT = envi("QPT", 32), MINPRE = envi("QMINPRE", 8);
	srand48(envi("QSEED", (int)time(NULL)));
	heapfd = open("/dev/dma_heap/system", O_RDWR); if (heapfd < 0) { perror("/dev/dma_heap/system"); return 1; }
	size_t en; emb = map_file(argv[argc - 1], &en);
	if (en != (size_t)V * D * 2) { fprintf(stderr, "emb size %zu != V*D*2\n", en); return 1; }
	KC = calloc(NL, sizeof(struct buf)); VC = calloc(NL, sizeof(struct buf));
	CP = envi("QCP", C + 1);
	for (int l = 0; l < NL; l++) { KC[l] = dbuf((size_t)KV * C * HD * 2); VC[l] = dbuf((size_t)KV * HD * CP * 2); }
	load_set(&S[0], argv[1], 1); nsets = 1;
	if (argc > 3) { load_set(&S[1], argv[2], PT); nsets = 2; }
	logit = malloc(sizeof(float) * V);
	printf("READY %d\n", C); fflush(stdout);

	char *line = NULL; size_t cap = 0;
	int *ids = malloc(sizeof(int) * (C + 16));
	while (getline(&line, &cap, stdin) > 0) {
		if (line[0] == 'R' || line[0] == 'P') {
			int n = line[0] == 'P' ? atoi(line + 1) : 0;
			if (n < 0) n = 0;
			if (n < pos) pos = n;
			printf("E POS %d\n", pos); fflush(stdout); continue;
		}
		if (line[0] != 'G') continue;
		char *s = line + 1, *e;
		int maxnew = strtol(s, &e, 10); s = e;
		float temp = strtof(s, &e); s = e;
		int topk = strtol(s, &e, 10); s = e;
		float topp = strtof(s, &e); s = e;
		int n = 0;
		for (;;) { long id = strtol(s, &e, 10); if (e == s) break; s = e; if (n < C + 16) ids[n++] = (int)id; }
		if (n == 0) { printf("E 0 0 0 0 %d\n", pos); fflush(stdout); continue; }
		if (pos + n > C) { printf("E OVERFLOW %d\n", pos); fflush(stdout); continue; }
		double t0 = now();
		int i = 0;
		if (nsets == 2 && n >= MINPRE) {
			int rem = n % PT;
			if (rem && rem < MINPRE) { for (; i < rem; i++) run(&S[0], ids + i, 1); }     /* few leftovers: decode graph */
			else if (rem) { run(&S[1], ids, rem); i = rem; }                            /* left-padded chunk */
			for (; i < n; i += PT) run(&S[1], ids + i, PT);
		} else
			for (; i < n; i++) run(&S[0], ids + i, 1);
		double tp = now() - t0, t1 = now();
		int ng = 0, ovf = 0;
		for (int k = 0; k < maxnew; k++) {
			int tok = sample(temp, topk, topp);
			printf("T %d\n", tok); fflush(stdout); ng++;
			if (tok == 151645 || tok == 151643) break;
			if (pos >= C) { ovf = 1; break; }
			run(&S[0], &tok, 1);
		}
		double tg = now() - t1;
		if (ovf) printf("E OVERFLOW %d\n", pos);
		else printf("E %d %.0f %d %.0f %d\n", n, tp * 1e3, ng, tg * 1e3, pos);
		fflush(stdout);
	}
	for (int k = 0; k < nsets; k++) for (int i = 0; i < S[k].np; i++) NeuronRuntime_release(S[k].P[i].rt);
	return 0;
}
