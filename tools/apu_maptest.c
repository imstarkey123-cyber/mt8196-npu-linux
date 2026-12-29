// SPDX-License-Identifier: GPL-2.0
// apu_maptest: allocate dma-bufs from /dev/dma_heap/system and map them into the APU through the
// Build: gcc -O2 -I$KDIR/drivers/soc/mediatek/apusys/midware/2.0 -o apu_maptest apu_maptest.c   (KDIR = kernel tree with patches 0001-0005)
// mdw MEM ioctl, to find the APU address-space limit. Usage: apu_maptest <flags> <MiB> [<MiB> ...]
//   flags: 0 = default (CODE mem device), 4 = F_MDW_MEM_HIGHADDR (DATA mem device), 2 = 32BIT
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/dma-heap.h>
#include "mdw_ioctl.h"	/* from the patched kernel tree, see the build line above */
int main(int argc, char **argv)
{
	if (argc < 3) return 2;
	uint64_t flags = strtoull(argv[1], NULL, 0);
	int heap = open("/dev/dma_heap/system", O_RDWR), apu = open("/dev/apusys", O_RDWR);
	if (heap < 0 || apu < 0) { perror("open"); return 1; }
	uint64_t total = 0;
	for (int i = 2; i < argc; i++) {
		uint64_t sz = strtoull(argv[i], NULL, 0) << 20;
		struct dma_heap_allocation_data a = { .len = sz, .fd_flags = O_RDWR | O_CLOEXEC };
		if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &a)) { printf("%6llu MiB: heap alloc: %s\n", (unsigned long long)(sz >> 20), strerror(errno)); continue; }
		union mdw_mem_args m; memset(&m, 0, sizeof m);
		m.in.op = MDW_MEM_IOCTL_MAP; m.in.map.handle = a.fd; m.in.map.size = sz; m.in.map.flags = flags;
		if (ioctl(apu, APU_MDW_IOCTL_MEM, &m)) printf("%6llu MiB: MAP FAIL: %s (mapped so far %llu MiB)\n", (unsigned long long)(sz >> 20), strerror(errno), (unsigned long long)(total >> 20));
		else { total += sz; printf("%6llu MiB: ok, device_va 0x%010llx  (total %llu MiB)\n", (unsigned long long)(sz >> 20), (unsigned long long)m.out.map.device_va, (unsigned long long)(total >> 20)); }
	}
	return 0;
}
