#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
set -eo pipefail
# build_ctx.sh PREFIX CTX [extra qwen_graph args] — g6 recipe with a different context; output out/PREFIX{A,B1,B2}.dla
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p out
PFX=$1; CTX=$2; shift 2; EXTRA=("$@")
export QMARGIN=${QMARGIN:-1.25}; M=${QWEN_DIR:-~/models/Qwen3-4B}; P=.venv/bin/python; export NEURON_PKG=${NEURON_PKG:-~/neuropilot/neuron}
O="--arch=mdla5.5 --relax-fp32 --suppress-input --suppress-output"
S="--scales scales6.json --norm-scales scales6.json --ctx $CTX --qdir q4"
for part in "A 0 18 --no-head" "B1 18 27 --no-head" "B2 27 36"; do
  set -- $part
  $P qwen_graph.py out/$PFX$1.tflite --model $M $S --first $2 --last $3 $4 "${EXTRA[@]}" | tail -1
  $P ncompile.py out/$PFX$1.tflite out/$PFX$1.dla $O | tail -1; rm -f out/$PFX$1.tflite
done
echo "BUILD $PFX DONE"
