#!/usr/bin/env bash
# Track B (framing-independent): train + detection-endpoint evaluation
# (R1 baseline table) for one config. Submit for the invert / subpop /
# canary data-quality arms — these do not depend on the Phase-0.5
# framing decision.
#
#   bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
#        -o out/cw_tb_%J.out -e out/cw_tb_%J.err \
#        bash scripts/job_trackb.sh configs/experiments/cifar10_resnet18_invert.yaml 42
#
# KILLED JOB? RESUBMIT THE SAME COMMAND — training resumes from the last
# epoch checkpoint, a completed train is skipped, detect is idempotent.
set -euo pipefail
CONFIG="${1:?usage: job_trackb.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

prefetch_data "$CONFIG" "$SEED"

uv run canary-experiment --stage train  --config "$CONFIG" --seed "$SEED"
uv run canary-experiment --stage detect --config "$CONFIG" --seed "$SEED"
echo "=== job_trackb: DONE — report_detect.json above ==="
