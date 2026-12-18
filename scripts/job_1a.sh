#!/usr/bin/env bash
# Stage 1a: train the target model on the canary-injected training set,
# then compute per-canary exposure, the anomaly-score correlation and the
# batch-channel diagnostic (kill/go gates).
#
#   bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
#        -o out/cw_1a_%J.out -e out/cw_1a_%J.err \
#        bash scripts/job_1a.sh configs/experiments/cifar10_resnet18.yaml 42
#
# KILLED JOB? RESUBMIT THE SAME COMMAND:
# - training resumes from the last epoch checkpoint (same run directory,
#   metrics truncated to the checkpointed epoch, RNG state restored)
# - a completed train stage is skipped entirely
# - the analysis stages are idempotent (cached losses, report rewrite)
set -euo pipefail
CONFIG="${1:?usage: job_1a.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

prefetch_data "$CONFIG" "$SEED"

uv run canary-experiment --stage train    --config "$CONFIG" --seed "$SEED"
uv run canary-experiment --stage exposure --config "$CONFIG" --seed "$SEED"
uv run canary-experiment --stage diagnose --config "$CONFIG" --seed "$SEED"
echo "=== job_1a: DONE — check gate + batch-channel AUC in the reports above ==="
