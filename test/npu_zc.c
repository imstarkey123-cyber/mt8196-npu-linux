// SPDX-License-Identifier: GPL-2.0
// npu_zc: zero-copy experiment for the Qwen3 DLA parts (see npu_chatd.c).
//   npu_zc a.dla,b.dla,c.dla emb.f16 NTOK      env ZC=0|1 (1 = dma-buf buffers bound once), SETEACH=0|1
// Feeds a fixed token sequence, prints ms/token breakdown and argmax of each step (to compare modes).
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
#include <linux/dma-buf.h>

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

typedef _Float16 f16;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int envi(const char *k, int d) { const char *v = getenv(k); return v ? atoi(v) : d; }
#define CK(x) do { int _r = (x); if (_r) { fprintf(stderr, "ERROR %d: %s\n", _r, #x); exit(1); } } while (0)

static int heapfd = -1, ZC;
struct buf { void *p; size_t n; int fd; };
static struct buf alloc_buf(size_t n)
{
	struct buf b = { 0, (n + 4095) & ~4095UL, -1 };
	if (!ZC) { b.p = aligned_alloc(4096, b.n); memset(b.p, 0, b.n); return b; }
	struct dma_heap_allocation_data d = { .len = b.n, .fd_flags = O_RDWR | O_CLOEXEC };
	if (ioctl(heapfd, DMA_HEAP_IOCTL_ALLOC, &d) < 0) { perror("DMA_HEAP_IOCTL_ALLOC"); exit(1); }
	b.fd = d.fd; b.p = mmap(NULL, b.n, PROT_READ | PROT_WRITE, MAP_SHARED, b.fd, 0);
	if (b.p == MAP_FAILED) { perror("mmap dmabuf"); exit(1); }
	memset(b.p, 0, b.n); return b;
}
static void sync_buf(struct buf *b, uint64_t f) { if (b->fd >= 0) { struct dma_buf_sync s = { f }; ioctl(b->fd, DMA_BUF_IOCTL_SYNC, &s); } }

static void *map_file(const char *p, size_t *n)
{
	int fd = open(p, O_RDONLY); if (fd < 0) { perror(p); exit(1); }
	struct stat st; fstat(fd, &st); *n = st.st_size;
	void *m = mmap(NULL, *n, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); return m;
}

struct part { void *rt; int L; size_t ni, no; struct buf *in, *out; size_t *isz, *osz; };
static struct part P[8]; static int np;

int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage: %s a.dla,b.dla,c.dla emb.f16 NTOK\n", argv[0]); return 2; }
	ZC = envi("ZC", 0); int SETEACH = envi("SETEACH", !ZC);
	int D = 2560, HD = 128, KV = 8, V = 151936, C = envi("QC", 511), NT = atoi(argv[3]);
	double theta = 1000000;
	if (ZC) { heapfd = open("/dev/dma_heap/system", O_RDWR); if (heapfd < 0) { perror("dma_heap"); return 1; } }
	size_t en; const f16 *emb = map_file(argv[2], &en);
	EnvOptions eo = { 1u << 2, 0, 0, false, false };
	struct buf cs = alloc_buf(512), sn = alloc_buf(512), mask = alloc_buf((C + 1) * 2);
	char *list = strdup(argv[1]);
	for (char *tk = strtok(list, ","); tk; tk = strtok(NULL, ",")) {
		struct part *p = &P[np++];
		CK(NeuronRuntime_create(&eo, &p->rt)); CK(NeuronRuntime_loadNetworkFromFile(p->rt, tk));
		CK(NeuronRuntime_getInputNumber(p->rt, &p->ni)); CK(NeuronRuntime_getOutputNumber(p->rt, &p->no));
		p->L = (p->ni - 4) / 2;
		p->in = calloc(p->ni, sizeof(struct buf)); p->out = calloc(p->no, sizeof(struct buf));
		p->isz = calloc(p->ni, sizeof(size_t)); p->osz = calloc(p->no, sizeof(size_t));
		for (size_t i = 0; i < p->ni; i++) CK(NeuronRuntime_getInputPaddedSize(p->rt, i, &p->isz[i]));
		for (size_t i = 0; i < p->no; i++) { CK(NeuronRuntime_getOutputPaddedSize(p->rt, i, &p->osz[i])); p->out[i] = alloc_buf(p->osz[i]); }
		p->in[0] = np == 1 ? alloc_buf(p->isz[0]) : P[np - 2].out[P[np - 2].no - 1];
		p->in[1] = cs; p->in[2] = sn; p->in[3] = mask;
		for (size_t i = 4; i < p->ni; i++) p->in[i] = alloc_buf(p->isz[i]);
	}
	int nch = P[np - 1].no - 2 * P[np - 1].L;
	f16 *mk = mask.p; for (int j = 0; j <= C; j++) mk[j] = (f16)-30000.0f; mk[C] = 0;
	size_t kvbytes = 0; for (int pi = 0; pi < np; pi++) for (size_t i = 4; i < P[pi].ni; i++) kvbytes += P[pi].isz[i];
	fprintf(stderr, "parts %d, ctx %d, KV inputs %.1f MB, ZC=%d SETEACH=%d\n", np, C, kvbytes / 1e6, ZC, SETEACH);
	BufferAttribute na = { -1 };
	if (!SETEACH)
		for (int pi = 0; pi < np; pi++) {
			for (size_t i = 0; i < P[pi].ni; i++) CK(NeuronRuntime_setInput(P[pi].rt, i, P[pi].in[i].p, P[pi].isz[i], (BufferAttribute){ P[pi].in[i].fd }));
			for (size_t i = 0; i < P[pi].no; i++) CK(NeuronRuntime_setOutput(P[pi].rt, i, P[pi].out[i].p, P[pi].osz[i], (BufferAttribute){ P[pi].out[i].fd }));
		}
	double tset = 0, tinf = 0, tkv = 0, t0 = now();
	int tok = 9707;  /* "Hello" */
	for (int pos = 0; pos < NT && pos < C; pos++) {
		double a = now();
		memcpy(P[0].in[0].p, emb + (size_t)tok * D, D * 2);
		f16 *c = cs.p, *s = sn.p;
		for (int i = 0; i < HD / 2; i++) { double an = pos / pow(theta, 2.0 * i / HD); c[i] = c[i + HD / 2] = (f16)cos(an); s[i] = s[i + HD / 2] = (f16)sin(an); }
		double b = now(); tkv += b - a;
		for (int pi = 0; pi < np; pi++) {
			double x = now();
			if (SETEACH) {
				for (size_t i = 0; i < P[pi].ni; i++) CK(NeuronRuntime_setInput(P[pi].rt, i, P[pi].in[i].p, P[pi].isz[i], ZC ? (BufferAttribute){ P[pi].in[i].fd } : na));
				for (size_t i = 0; i < P[pi].no; i++) CK(NeuronRuntime_setOutput(P[pi].rt, i, P[pi].out[i].p, P[pi].osz[i], ZC ? (BufferAttribute){ P[pi].out[i].fd } : na));
			}
			double y = now(); tset += y - x;
			CK(NeuronRuntime_inference(P[pi].rt)); tinf += now() - y;
		}
		a = now();
		for (int pi = 0; pi < np; pi++)
			for (int l = 0; l < P[pi].L; l++)
				for (int k2 = 0; k2 < 2; k2++) {
					f16 *dst = P[pi].in[4 + 2 * l + k2].p, *src = P[pi].out[2 * l + k2].p;
					for (int kv = 0; kv < KV; kv++) memcpy(dst + ((size_t)kv * C + pos) * HD, src + (size_t)kv * HD, HD * 2);
				}
		mk[pos] = 0;
		struct part *pl = &P[np - 1]; int base = 0, best = 0; float bv = -1e30f;
		for (int c2 = 0; c2 < nch; c2++) {
			const f16 *lg = pl->out[2 * pl->L + c2].p; int n = pl->osz[2 * pl->L + c2] / 2;
			for (int i = 0; i < n && base + i < V; i++) if (lg[i] > bv) { bv = lg[i]; best = base + i; }
			base += n;
		}
		tkv += now() - a;
		printf("%d ", best); tok = best;
	}
	double tt = now() - t0;
	printf("\n"); fprintf(stderr, "%d tok: %.1f ms/tok (set %.1f, infer %.1f, cpu %.1f)\n", NT, tt * 1e3 / NT, tset * 1e3 / NT, tinf * 1e3 / NT, tkv * 1e3 / NT);
	return 0;
}
