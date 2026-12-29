// SPDX-License-Identifier: GPL-2.0
/* navi_smmuput: one-shot test — drop the APU SMMU power vote leaked by arm_smmu_device_probe()
 * (missing arm_smmu_rpm_put), i.e. release APU mbox SEMA1 held by APMCU. Never stays loaded. */
#include <linux/module.h>
#include <linux/io.h>
#include <linux/delay.h>
#include <linux/arm-smccc.h>
#include <linux/soc/mediatek/mtk_sip_svc.h>
#define SMMU_ATF_SET_CMD(t, sec, id) ((id) | ((t) << 8) | ((sec) << 11))
static void dump(const char *w)
{
	void __iomem *m = ioremap(0x4c2b0000, 0x100);
	if (!m) return;
	pr_info("navi_smmuput: %s SEMA0_STA=%#x SEMA1_STA=%#x REFCNT=%#x\n", w,
		readl(m + 0x98), readl(m + 0xa8), readl(m + 0x40));
	iounmap(m);
}
static int __init put_init(void)
{
	struct arm_smccc_res res;
	dump("before");
	arm_smccc_smc(MTK_SIP_KERNEL_IOMMU_CONTROL, SMMU_ATF_SET_CMD(1, 1, 1), 0, 0, 0, 0, 0, 0, &res);
	pr_info("navi_smmuput: SMMU_SECURE_PM_PUT(APU) -> %ld\n", (long)res.a0);
	dump("after");
	msleep(200);
	dump("after+200ms");
	return -EAGAIN;
}
module_init(put_init);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("one-shot release of leaked APU SMMU power vote (debug)");
