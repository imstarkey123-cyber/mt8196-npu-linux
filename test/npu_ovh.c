// SPDX-License-Identifier: GPL-2.0
// npu_ovh tiny.dla NRT NITER — per-inference overhead: NRT runtimes of the same tiny graph, called round-robin
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-heap.h>
typedef struct { int ionFd; } BufferAttribute;
typedef struct { uint32_t deviceKind; uint8_t MDLACoreOption; uint8_t CPUThreadNum; bool sIn, sOut; } EnvOptions;
int NeuronRuntime_create(const EnvOptions *o, void **rt);
int NeuronRuntime_loadNetworkFromFile(void *rt, const char *path);
int NeuronRuntime_getInputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_getOutputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_setInput(void *rt, uint64_t h, const void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_setOutput(void *rt, uint64_t h, void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_inference(void *rt);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int hf;
static void *dbuf(size_t n, int *fd) { struct dma_heap_allocation_data d = { .len = (n + 4095) & ~4095UL, .fd_flags = O_RDWR | O_CLOEXEC };
	if (ioctl(hf, DMA_HEAP_IOCTL_ALLOC, &d)) { perror("alloc"); exit(1); } *fd = d.fd; return mmap(0, d.len, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd, 0); }
int main(int argc, char **argv)
{
	if (argc < 4) { fprintf(stderr, "usage: %s tiny.dla NRT NITER\n", argv[0]); return 2; }
	int n = atoi(argv[2]), it = atoi(argv[3]); hf = open("/dev/dma_heap/system", O_RDWR);
	EnvOptions eo = { 1u << 2, 0, 0, false, false }; void *rt[256];
	for (int i = 0; i < n; i++) {
		if (NeuronRuntime_create(&eo, &rt[i]) || NeuronRuntime_loadNetworkFromFile(rt[i], argv[1])) { fprintf(stderr, "load fail\n"); return 1; }
		size_t is, os; NeuronRuntime_getInputPaddedSize(rt[i], 0, &is); NeuronRuntime_getOutputPaddedSize(rt[i], 0, &os);
		int fi, fo; void *bi = dbuf(is, &fi), *bo = dbuf(os, &fo);
		NeuronRuntime_setInput(rt[i], 0, bi, is, (BufferAttribute){ fi }); NeuronRuntime_setOutput(rt[i], 0, bo, os, (BufferAttribute){ fo });
	}
	for (int i = 0; i < n; i++) NeuronRuntime_inference(rt[i]);
	double t = now();
	for (int k = 0; k < it; k++) NeuronRuntime_inference(rt[k % n]);
	printf("%d runtimes, %d calls: %.3f ms/call\n", n, it, (now() - t) * 1e3 / it);
	return 0;
}
