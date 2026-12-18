#!/usr/bin/env bash
# Stage 1c (aggregate): offline LiRA scores + final cohort lift table and
# the decision gate. CPU queue is fine — it only reads the shadow .npz
# files and the stage-1a losses.
#
#   bsub -n 4 -M 16000 -W 01:00 \
#        -o out/cw_1c_%J.out -e out/cw_1c_%J.err \
#        bash scripts/job_1c.sh configs/experiments/cifar10_resnet18.yaml 42
#
# Gate: report_lira.json -> gate_flagged_beats_naive. This is the plan's
# decision gate: a lift that the naive cohort matches routes the paper to
# the data-quality / negative-result framing.
set -euo pipefail
CONFIG="${1:?usage: job_1c.sh <config> [seed]}"
SEED="${2:-42}"

source scripts/env.sh
mkdir -p out

uv run canary-experiment --stage lira --config "$CONFIG" --seed "$SEED"
echo "=== job_1c: DONE — decision gate in the report above ==="
