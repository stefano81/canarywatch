#!/usr/bin/env bash
# Shared preamble for all cluster jobs: repo root, .env, uv, GPU fail-fast.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a; source .env; set +a
fi

# Fail fast if no GPU is visible: a CPU-only job trains at pathological
# speed and burns the allocation (watermarking-test mini-519034 lesson).
if [ "${CW_REQUIRE_GPU:-1}" = "1" ]; then
  uv run python -c "import torch; assert torch.cuda.is_available(), \
'NO GPU VISIBLE: submit with a GPU request (bsub -gpu ...); CPU-only training is pathologically slow'; \
print('[gpu]', torch.cuda.get_device_name(0), \
      round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), 'GB')" \
    || { echo "FATAL: GPU check failed — aborting before wasting the allocation." >&2; exit 1; }
fi

# Prefetch the dataset with retries: a transient download failure at job
# start is the most common way to burn an allocation for nothing.
# Usage: prefetch_data <config> [seed]
prefetch_data() {
  local config="$1" seed="${2:-42}"
  for attempt in 1 2 3; do
    uv run canary-experiment --stage data --config "$config" --seed "$seed" && return 0
    [ "$attempt" = 3 ] && { echo "FATAL: dataset prefetch failed 3 times" >&2; return 1; }
    echo "--- prefetch attempt ${attempt} failed; retrying in 60s ---"
    sleep 60
  done
}
