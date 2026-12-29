// SPDX-License-Identifier: GPL-2.0
// npu_time model.dla NITER — time one DLA with zeroed dma-buf inputs/outputs bound once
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
int NeuronRuntime_getInputNumber(void *rt, size_t *n);
int NeuronRuntime_getOutputNumber(void *rt, size_t *n);
int NeuronRuntime_getInputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_getOutputPaddedSize(void *rt, uint64_t h, size_t *size);
int NeuronRuntime_setInput(void *rt, uint64_t h, const void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_setOutput(void *rt, uint64_t h, void *buf, size_t len, BufferAttribute a);
int NeuronRuntime_inference(void *rt);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int hf;
static void *dbuf(size_t n, int *fd) { struct dma_heap_allocation_data d = { .len = (n + 4095) & ~4095UL, .fd_flags = O_RDWR | O_CLOEXEC };
	if (ioctl(hf, DMA_HEAP_IOCTL_ALLOC, &d)) { perror("alloc"); exit(1); } *fd = d.fd; void *p = mmap(0, d.len, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd, 0); memset(p, 0, d.len); return p; }
int main(int argc, char **argv)
{
	if (argc < 3) { fprintf(stderr, "usage: %s model.dla NITER\n", argv[0]); return 2; }
	int it = atoi(argv[2]); hf = open("/dev/dma_heap/system", O_RDWR);
	EnvOptions eo = { 1u << 2, 0, 0, false, false }; void *rt; size_t ni, no, tot = 0;
	if (NeuronRuntime_create(&eo, &rt) || NeuronRuntime_loadNetworkFromFile(rt, argv[1])) { fprintf(stderr, "load fail\n"); return 1; }
	NeuronRuntime_getInputNumber(rt, &ni); NeuronRuntime_getOutputNumber(rt, &no);
	for (size_t i = 0; i < ni; i++) { size_t s; int fd; NeuronRuntime_getInputPaddedSize(rt, i, &s); void *b = dbuf(s, &fd); tot += s; NeuronRuntime_setInput(rt, i, b, s, (BufferAttribute){ fd }); }
	for (size_t i = 0; i < no; i++) { size_t s; int fd; NeuronRuntime_getOutputPaddedSize(rt, i, &s); void *b = dbuf(s, &fd); NeuronRuntime_setOutput(rt, i, b, s, (BufferAttribute){ fd }); }
	NeuronRuntime_inference(rt); NeuronRuntime_inference(rt);
	double t = now(); for (int k = 0; k < it; k++) NeuronRuntime_inference(rt);
	printf("%s: inputs %.1f MB, %.2f ms/inference\n", argv[1], tot / 1e6, (now() - t) * 1e3 / it);
	return 0;
}
