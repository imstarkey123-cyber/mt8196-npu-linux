#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
# extract-blobs.sh — pull the proprietary APU firmware and NeuroPilot userspace out of a
# ChromeOS ROOT-A filesystem image for board "navi", and verify them against BLOBS.sha256.
#
# Usage: tools/extract-blobs.sh <rootA.img> <outdir>
#   rootA.img : ROOT-A partition (ext2) of a ChromeOS image for navi, e.g. carved out of the
#               recovery image:  cgpt show chromeos_*.bin  → dd the ROOT-A partition.
#   outdir    : gets firmware/ (apusys.img) and lib/ (Neuron libs + ChromeOS glibc/loader)
# Needs: debugfs (e2fsprogs), sha256sum.
set -euo pipefail
IMG=${1:?rootA.img}; OUT=${2:?outdir}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT/firmware" "$OUT/lib"
dump() { debugfs -R "dump $1 $2" "$IMG" 2>/dev/null; [ -s "$2" ] || { echo "missing in image: $1" >&2; exit 1; }; }

while read -r sum path; do
  case "$sum" in '#'*|'') continue;; esac
  case "$path" in
    /lib/firmware/*) dst="$OUT/firmware/$(basename "$path")";;
    *)               dst="$OUT/lib/$(basename "$path")";;
  esac
  dump "$path" "$dst"
  echo "$sum  $dst" | sha256sum -c --quiet - || { echo "checksum mismatch: $path (different ChromeOS version?)" >&2; exit 1; }
done < "$HERE/BLOBS.sha256"

# recreate the symlinks listed as comments in BLOBS.sha256
grep -E '^#\s+/usr/lib64/.* -> ' "$HERE/BLOBS.sha256" | while read -r _ link _ target; do
  ln -sfn "$target" "$OUT/lib/$(basename "$link")"
done
chmod +x "$OUT/lib/ld-linux-aarch64.so.1"
echo "OK: $(ls "$OUT/lib" | wc -l) files in $OUT/lib, firmware in $OUT/firmware"
