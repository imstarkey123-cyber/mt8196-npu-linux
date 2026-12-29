# SPDX-License-Identifier: GPL-2.0
# Debug modules: make KDIR=<built kernel tree> [ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu-]
# With CONFIG_MODULE_SIG_FORCE=y the kernel tree must hold the signing key of that build.
KDIR ?= /lib/modules/$(shell uname -r)/build
all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
