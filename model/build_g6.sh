#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p out
export QMARGIN=${QMARGIN:-1.25}; M=${QWEN_DIR:-~/models/Qwen3-4B}; P=.venv/bin/python; export NEURON_PKG=${NEURON_PKG:-~/neuropilot/neuron}
O="--arch=mdla5.5 --relax-fp32 --suppress-input --suppress-output"
S="--scales scales6.json --norm-scales scales6.json --ctx 511 --qdir q4"
for part in "A 0 18 --no-head" "B1 18 27 --no-head" "B2 27 36"; do
  set -- $part
  $P qwen_graph.py out/g6$1.tflite --model $M $S --first $2 --last $3 $4 | tail -1
  $P ncompile.py out/g6$1.tflite out/g6$1.dla $O | tail -1; rm -f out/g6$1.tflite
done
echo "BUILD g6 DONE (first engine, 511-token context)"
