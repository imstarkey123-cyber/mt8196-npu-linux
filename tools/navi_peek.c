// SPDX-License-Identifier: GPL-2.0
/* navi_peek: read-only dump of 32-bit MMIO registers given as addr=..., then refuse to stay loaded. */
#include <linux/module.h>
#include <linux/io.h>
static unsigned long addr[32];
static int naddr;
module_param_array(addr, ulong, &naddr, 0);
static int __init peek_init(void)
{
	int i;
	for (i = 0; i < naddr; i++) {
		void __iomem *p = ioremap(addr[i] & ~3UL, 4);
		if (!p) { pr_info("navi_peek: %#lx ioremap fail\n", addr[i]); continue; }
		pr_info("navi_peek: %#010lx = %#010x\n", addr[i], readl(p));
		iounmap(p);
	}
	return -EAGAIN;
}
module_init(peek_init);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("read-only MMIO register dump for debugging");
