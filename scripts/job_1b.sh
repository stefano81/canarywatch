#!/usr/bin/env bash
# Stage 1b: Yeom loss-threshold attack + cohort lift table (flagged vs
# naive per-sample-loss vs LT-IQR cohorts, the C3 gate). Reuses the
# stage-1a checkpoint and run logs; short GPU job (forward passes only,
# cached in losses.npz after the first run).
#
#   bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 01:00 \
#        -o out/cw_1b_%J.out -e out/cw_1b_%J.err \
#        bash scripts/job_1b.sh configs/experiments/cifar10_resnet18.yaml 42
#
# KILLED JOB? RESUBMIT THE SAME COMMAND — analysis stages are idempotent
# (losses are cached and only recomputed if the training run changed).
# Fails fast with a clear message if stage 1a did not complete.
set -euo pipefail
CONFIG="${1:?usage: job_1b.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

prefetch_data "$CONFIG" "$SEED"

uv run canary-experiment --stage yeom --config "$CONFIG" --seed "$SEED"
echo "=== job_1b: DONE — check gates in the report above ==="
