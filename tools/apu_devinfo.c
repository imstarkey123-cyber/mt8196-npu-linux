// SPDX-License-Identifier: GPL-2.0
// apu_devinfo: ask the APUSYS middleware (/dev/apusys) which devices exist and how many cores each has.
// Build: gcc -O2 -I$KDIR/drivers/soc/mediatek/apusys/midware/2.0 -o apu_devinfo apu_devinfo.c   (KDIR = kernel tree with patches 0001-0005)
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include "mdw_ioctl.h"	/* from the patched kernel tree, see the build line above */
static const char *names[] = {"none","sample","mdla","vpu","edma","edma_lite?","mvpu","aps?","sample_rt?"};
int main(void)
{
	int fd = open("/dev/apusys", O_RDWR); if (fd < 0) { perror("/dev/apusys"); return 1; }
	union mdw_hs_args a; memset(&a, 0, sizeof a); a.in.op = MDW_HS_IOCTL_OP_BASIC;
	if (ioctl(fd, APU_MDW_IOCTL_HANDSHAKE, &a)) { perror("basic"); return 1; }
	uint64_t bm = a.out.basic.dev_bitmask;
	printf("version %llu, dev_bitmask 0x%llx, mem_bitmask 0x%llx, meta %u\n", (unsigned long long)a.out.basic.version,
	       (unsigned long long)bm, (unsigned long long)a.out.basic.mem_bitmask, a.out.basic.meta_size);
	for (int t = 0; t < 64; t++) {
		if (!(bm >> t & 1)) continue;
		memset(&a, 0, sizeof a); a.in.op = MDW_HS_IOCTL_OP_DEV; a.in.dev.type = t;
		if (ioctl(fd, APU_MDW_IOCTL_HANDSHAKE, &a)) { printf("type %d: ioctl error\n", t); continue; }
		printf("type %2d %-10s cores=%u meta:", t, t < 9 ? names[t] : "?", a.out.dev.num);
		for (int i = 0; i < MDW_DEV_META_SIZE; i++) printf(" %02x", (unsigned char)a.out.dev.meta[i]);
		printf("\n");
	}
	return 0;
}
