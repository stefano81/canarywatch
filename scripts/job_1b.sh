#!/usr/bin/env bash
# Stage 1b: Yeom loss-threshold attack + cohort lift table (flagged vs
# naive per-sample-loss cohort, the C3 gate). Reuses the stage-1a
# checkpoint and run logs; short GPU job (forward passes only).
#
#   bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 01:00 \
#        -o out/cw_1b_%J.out -e out/cw_1b_%J.err \
#        bash scripts/job_1b.sh configs/experiments/cifar10_resnet18.yaml 42
#
# Gate: report_yeom.json -> gate_flagged_beats_naive; if the naive loss
# ranking matches the flagged cohort's lift, the detector adds nothing
# beyond loss magnitude (C3 failure -> negative-result framing).
set -euo pipefail
CONFIG="${1:?usage: job_1b.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

uv run canary-experiment --stage yeom --config "$CONFIG" --seed "$SEED"
echo "=== job_1b: DONE — check gate in the report above ==="
