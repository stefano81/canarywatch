#!/usr/bin/env bash
# Pilot orchestrator: the staged Phase-1 escalation with kill/go gates
# between stages (missing-experiments-plan.md §4). Gates are checked by a
# human (or a script reading the report_*.json files); stages are only
# submitted after the previous gate passes.
#
# Usage:
#   bash scripts/stage_pilot.sh submit <config> [seed]   # actually submit
#   bash scripts/stage_pilot.sh print  <config> [seed]   # print the plan
set -euo pipefail
CONFIG="${2:?usage: stage_pilot.sh <print|submit> <config> [seed]}"
SEED="${3:-42}"
MODE="${1:?usage: stage_pilot.sh <print|submit> <config> [seed]}"

run() {
  if [ "$MODE" = "submit" ]; then
    bsub "$@"
  else
    echo "bsub $*"
  fi
}

echo "=== stage 1a: train + canary exposure (gate: anomaly<->exposure correlation) ==="
run -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
    -o out/cw_1a_%J.out -e out/cw_1a_%J.err \
    bash scripts/job_1a.sh "$CONFIG" "$SEED"

cat <<'EOF'
--- GATE 1a ----------------------------------------------------------
After the job finishes, check (under $OUTLIERS_CACHE_PATH/experiments/):
  <name>_seed<seed>/report_exposure.json
gate_correlation_ge_threshold must be true. If it is false, STOP: the
flagged<->vulnerable link does not hold and no further GPU is spent.
----------------------------------------------------------------------

EOF

echo "=== stage 1b: Yeom attack + naive cohort (gate C3) ==="
run -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 01:00 \
    -o out/cw_1b_%J.out -e out/cw_1b_%J.err \
    bash scripts/job_1b.sh "$CONFIG" "$SEED"

cat <<'EOF'
--- GATE 1b ----------------------------------------------------------
report_yeom.json: gate_flagged_beats_naive must be true. If the naive
per-sample-loss cohort matches the flagged cohort's lift, the detector
adds nothing beyond loss magnitude (C3 failure) — stop or rescope.
----------------------------------------------------------------------

EOF

echo "=== stage 1c: LiRA shadows (array) + aggregation (decision gate) ==="
run -J "cw_shadow[0-31]" -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 02:00 \
    -o out/cw_shadow.%J.%I.out -e out/cw_shadow.%J.%I.err \
    bash scripts/job_shadow.sh "$CONFIG" "$SEED"

cat <<'EOF'
--- STAGE 1c NOTE ----------------------------------------------------
The aggregation job (job_1c.sh) must run AFTER the whole shadow array
completes. Submit it with a dependency:
  bsub -w "ended(cw_shadow[0-31])" -n 4 -M 16000 -W 01:00 \
       -o out/cw_1c_%J.out -e out/cw_1c_%J.err \
       bash scripts/job_1c.sh <config> <seed>
(LSF: -w "ended(...)" waits for the array; adjust to your cluster's
 dependency syntax if it differs.)
report_lira.json carries the decision gate for the security framing.
----------------------------------------------------------------------
EOF
