// SPDX-License-Identifier: GPL-2.0
// npu_chatd: keeps a Qwen3 model (split into DLA parts, see qwen_run.c) loaded on the MediaTek NPU and serves
// a simple line protocol on stdin/stdout, keeping the KV cache between requests (multi-turn chat).
//   npu_chatd a.dla,b.dla,c.dla emb.f16
// stdin:
//   G <maxnew> <temp> <topk> <topp> <id> <id> ...   feed ids at the current position, then generate
//   R                                              reset the context
// stdout:
//   READY <ctx>                    once after loading
//   T <id>                         one per generated token (stop token included, but not fed into the cache)
//   E <npr> <pr_ms> <ngen> <gen_ms> <pos>   end of a G request;  E OVERFLOW <pos>  if the context is full
// Note: Neuron Runtime copies buffers at setInput/setOutput time, so they are re-set before every inference.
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

struct part { void *rt; int L; size_t ni, no; void **in, **out; size_t *isz, *osz; };
static struct part P[8]; static int np;
static int D, HD, KV, C, V, nch; static double theta;
static const f16 *emb; static f16 *cs, *sn, *mask;
static float *logit;
static BufferAttribute ba = { -1 };

/* run one token at position pos; leaves the logits in `logit` and appends K/V to the caches */
static void step(int tok, int pos)
{
	memcpy(P[0].in[0], emb + (size_t)tok * D, D * 2);
	for (int i = 0; i < HD / 2; i++) {
		double an = pos / pow(theta, 2.0 * i / HD);
		cs[i] = cs[i + HD / 2] = (f16)cos(an); sn[i] = sn[i + HD / 2] = (f16)sin(an);
	}
	for (int pi = 0; pi < np; pi++) {
		for (size_t i = 0; i < P[pi].ni; i++) CK(NeuronRuntime_setInput(P[pi].rt, i, P[pi].in[i], P[pi].isz[i], ba));
		for (size_t i = 0; i < P[pi].no; i++) CK(NeuronRuntime_setOutput(P[pi].rt, i, P[pi].out[i], P[pi].osz[i], ba));
		CK(NeuronRuntime_inference(P[pi].rt));
	}
	for (int pi = 0; pi < np; pi++)
		for (int l = 0; l < P[pi].L; l++)
			for (int k2 = 0; k2 < 2; k2++) {
				f16 *dst = P[pi].in[4 + 2 * l + k2], *src = P[pi].out[2 * l + k2];
				for (int kv = 0; kv < KV; kv++) memcpy(dst + ((size_t)kv * C + pos) * HD, src + (size_t)kv * HD, HD * 2);
			}
	mask[pos] = 0;
	struct part *pl = &P[np - 1]; int base = 0;
	for (int c2 = 0; c2 < nch; c2++) {
		const f16 *lg = pl->out[2 * pl->L + c2]; int n = pl->osz[2 * pl->L + c2] / 2;
		for (int i = 0; i < n && base + i < V; i++) logit[base + i] = lg[i];
		base += n;
	}
}


static int sample(float temp, int topk, float topp)
{
	int best = 0;
	for (int i = 1; i < V; i++) if (logit[i] > logit[best]) best = i;
	if (temp <= 0 || topk == 1) return best;
	if (topk <= 0 || topk > 256) topk = 256;
	static float tv[256]; static int ti[256]; int n = 0;   /* top-k by insertion */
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
	if (argc < 3) { fprintf(stderr, "usage: %s a.dla[,b.dla...] emb.f16\n", argv[0]); return 2; }
	D = envi("QD", 2560); HD = envi("QHD", 128); KV = envi("QKV", 8); V = envi("QV", 151936); C = envi("QC", 511);
	theta = envi("QTHETA", 1000000);
	srand48(envi("QSEED", (int)time(NULL)));
	size_t en; emb = map_file(argv[2], &en);
	if (en != (size_t)V * D * 2) { fprintf(stderr, "emb size %zu != V*D*2\n", en); return 1; }
	EnvOptions eo = { 1u << 2, 0, 0, false, false };
	cs = aligned_alloc(64, 4096); sn = aligned_alloc(64, 4096); mask = aligned_alloc(64, ((C + 1) * 2 + 63) & ~63UL);
	char *list = strdup(argv[1]);
	for (char *tk = strtok(list, ","); tk; tk = strtok(NULL, ",")) {
		struct part *p = &P[np++];
		CK(NeuronRuntime_create(&eo, &p->rt));
		CK(NeuronRuntime_loadNetworkFromFile(p->rt, tk));
		CK(NeuronRuntime_getInputNumber(p->rt, &p->ni)); CK(NeuronRuntime_getOutputNumber(p->rt, &p->no));
		p->L = (p->ni - 4) / 2;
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
	}
	nch = P[np - 1].no - 2 * P[np - 1].L;
	logit = malloc(sizeof(float) * V);
	int pos = 0;
	for (int j = 0; j <= C; j++) mask[j] = (f16)-30000.0f;
	mask[C] = 0;
	printf("READY %d\n", C); fflush(stdout);

	char *line = NULL; size_t cap = 0;
	while (getline(&line, &cap, stdin) > 0) {
		if (line[0] == 'R') {
			pos = 0; for (int j = 0; j < C; j++) mask[j] = (f16)-30000.0f;
			printf("E 0 0 0 0 0\n"); fflush(stdout); continue;
		}
		if (line[0] != 'G') continue;
		char *s = line + 1, *e;
		int maxnew = strtol(s, &e, 10); s = e;
		float temp = strtof(s, &e); s = e;
		int topk = strtol(s, &e, 10); s = e;
		float topp = strtof(s, &e); s = e;
		int npr = 0, ng = 0, ovf = 0, last = -1;
		double t0 = now(), tp = 0, tg = 0;
		for (;;) {                                     /* prompt tokens */
			long id = strtol(s, &e, 10); if (e == s) break; s = e;
			if (pos >= C) { ovf = 1; break; }
			step((int)id, pos++); npr++; last = (int)id;
		}
		tp = now() - t0;
		if (!ovf && last >= 0) {
			double t1 = now();
			for (int k = 0; k < maxnew; k++) {
				int tok = sample(temp, topk, topp);
				printf("T %d\n", tok); fflush(stdout); ng++;
				if (tok == 151645 || tok == 151643) break;
				if (pos >= C) { ovf = 1; break; }
				step(tok, pos++);
			}
			tg = now() - t1;
		}
		if (ovf) printf("E OVERFLOW %d\n", pos);
		else printf("E %d %.0f %d %.0f %d\n", npr, tp * 1e3, ng, tg * 1e3, pos);
		fflush(stdout);
	}
	for (int i = 0; i < np; i++) NeuronRuntime_release(P[i].rt);
	return 0;
}
