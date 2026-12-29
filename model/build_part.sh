#!/bin/bash
# SPDX-License-Identifier: GPL-2.0
set -eo pipefail
# build_part.sh NAME CTX FIRST LAST [extra qwen_graph args] -> out/NAME.dla (no head)
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p out
N=$1; CTX=$2; F=$3; L=$4; shift 4
export QMARGIN=${QMARGIN:-1.25}; export NEURON_PKG=${NEURON_PKG:-~/neuropilot/neuron}
.venv/bin/python qwen_graph.py out/$N.tflite --model ${QWEN_DIR:-~/models/Qwen3-4B} --scales scales6.json --norm-scales scales6.json --ctx $CTX --qdir q4 --first $F --last $L --no-head "$@" | tail -1
.venv/bin/python ncompile.py out/$N.tflite out/$N.dla --arch=mdla5.5 --relax-fp32 --suppress-input --suppress-output | tail -1; rm -f out/$N.tflite
