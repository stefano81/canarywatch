#!/usr/bin/env bash
# Stage 1a: train the target model on the canary-injected training set,
# then compute per-canary exposure and the anomaly-score <-> exposure
# correlation (the first kill signal; ~1-2 GPU-h for the pilot config).
#
#   bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
#        -o out/cw_1a_%J.out -e out/cw_1a_%J.err \
#        bash scripts/job_1a.sh configs/experiments/cifar10_resnet18.yaml 42
#
# Gate: report_exposure.json -> gate_correlation_ge_threshold must be true;
# a flat correlation means the flagged<->vulnerable link does not hold and
# stages 1b/1c should not be submitted.
set -euo pipefail
CONFIG="${1:?usage: job_1a.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

uv run canary-experiment --stage train    --config "$CONFIG" --seed "$SEED"
uv run canary-experiment --stage exposure --config "$CONFIG" --seed "$SEED"
uv run canary-experiment --stage diagnose --config "$CONFIG" --seed "$SEED"
echo "=== job_1a: DONE — check gate + batch-channel AUC in the reports above ==="
