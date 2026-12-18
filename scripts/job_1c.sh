#!/usr/bin/env bash
# Stage 1c (aggregate): offline LiRA scores + final cohort lift table and
# the decision gate. CPU queue is fine — it reads the shadow .npz files
# and the cached stage-1a losses.
#
#   bsub -n 4 -M 16000 -W 01:00 \
#        -o out/cw_1c_%J.out -e out/cw_1c_%J.err \
#        bash scripts/job_1c.sh configs/experiments/cifar10_resnet18.yaml 42
#
# Reports which shadow array elements are missing (if any) and
# aggregates what exists; resubmitting after the missing elements finish
# is idempotent.
set -euo pipefail
CONFIG="${1:?usage: job_1c.sh <config> [seed]}"
SEED="${2:-42}"

# CPU job: skip env.sh's GPU fail-fast but keep repo root/.env/uv
CW_REQUIRE_GPU=0 source scripts/env.sh
mkdir -p out

prefetch_data "$CONFIG" "$SEED"

uv run canary-experiment --stage lira --config "$CONFIG" --seed "$SEED"
echo "=== job_1c: DONE — decision gate in the report above ==="
