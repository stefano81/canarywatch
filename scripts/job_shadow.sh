#!/usr/bin/env bash
# Stage 1c (shadow): train ONE shadow model and store its per-sample
# losses. Designed for LSF job arrays — the shadow index comes from
# LSB_JOBINDEX:
#
#   bsub -J "cw_shadow[0-31]" -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 02:00 \
#        -o out/cw_shadow.%J.%I.out -e out/cw_shadow.%J.%I.err \
#        bash scripts/job_shadow.sh configs/experiments/cifar10_resnet18.yaml 42
#
# 32 independent jobs, each ~1 GPU-h; rerun failed array elements with
#   bsub -J "cw_shadow[7]" ... (idempotent: overwrites shadow_0007.npz).
set -euo pipefail
CONFIG="${1:?usage: job_shadow.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

uv run canary-experiment --stage shadow --config "$CONFIG" --seed "$SEED"
echo "=== job_shadow ${LSB_JOBINDEX:-?}: DONE ==="
