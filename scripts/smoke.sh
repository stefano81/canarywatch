#!/usr/bin/env bash
# End-to-end smoke test of the experiment stages, CPU, no LSF:
#   bash scripts/smoke.sh
# Trains 2 epochs on 500 CIFAR-10 samples with 20 canaries, then runs
# exposure -> yeom -> 2 shadows -> lira. Expected wall-clock: minutes.
# The gates are NOT meaningful at this size; this only checks plumbing.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a; source .env; set +a
fi

CONFIG=configs/experiments/smoke.yaml

uv run canary-experiment --stage train    --config "$CONFIG"
uv run canary-experiment --stage exposure --config "$CONFIG"
uv run canary-experiment --stage yeom     --config "$CONFIG"
uv run canary-experiment --stage shadow   --config "$CONFIG" --index 0
uv run canary-experiment --stage shadow   --config "$CONFIG" --index 1
uv run canary-experiment --stage lira     --config "$CONFIG"
echo "=== smoke: all stages completed ==="
