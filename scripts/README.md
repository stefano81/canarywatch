# Cluster (LSF) experiment cookbook

**For the Monday 2026-12-21 submission session, follow
[MONDAY.md](MONDAY.md)** — it is the authoritative runbook (tracks,
gates, costs, do-not-submit list). This file documents the mechanics.

Staged Phase-1 escalation per `missing-experiments-plan.md` §4 — cheapest
kill signals first, a gate between every stage, no GPU spent past a failed
gate.

## One-time setup

- `uv` on the cluster (or a module providing it) and a shared filesystem
  for the repo and `OUTLIERS_CACHE_PATH`.
- `cp .env.example .env` and fill `HF_TOKEN`; optionally set
  `OUTLIERS_CACHE_PATH` to a shared scratch dir (default `./cache`).
- `uv sync` (add `--extra gpu` on nodes that need deepspeed/mpi4py — the
  Phase-1 pilot does not).
- Sanity: `bash scripts/smoke.sh` (CPU, minutes, checks all plumbing; the
  gates are not meaningful at smoke size).

## Stages

| Stage | Job | Resources | Gate (report JSON) |
|---|---|---|---|
| 1a train + exposure | `job_1a.sh` | 1 GPU, ~2 GPU-h | `report_exposure.json`: `gate_correlation_ge_threshold` |
| 1b Yeom + cohorts | `job_1b.sh` | 1 GPU, <1 GPU-h | `report_yeom.json`: `gate_flagged_beats_naive` + `gate_flagged_beats_lt_iqr` |
| 1c shadows (array) | `job_shadow.sh` | 32×1 GPU, ~1 GPU-h each | — |
| 1c LiRA aggregate | `job_1c.sh` | CPU | `report_lira.json`: both gates (decision gate) |
| Track B train + R1 table | `job_trackb.sh` | 1 GPU, ~2 GPU-h | — |
| calibration (clean run) | `job_1a.sh` + `--stage calibrate` | 1 GPU, ~1 GPU-h | writes shared `calibration_*.json` |
| R1 detection table | `--stage detect` | CPU | — |
| GPU sanity | `smoke_gpu.sh` | seconds | `GPU SMOKE OK` |

## Submitting

Print the full plan (bsub commands + gate instructions):

```bash
bash scripts/stage_pilot.sh print configs/experiments/cifar10_resnet18.yaml 42
```

Or submit stage by stage (recommended — check each gate first):

```bash
mkdir -p out
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
     -o out/cw_1a_%J.out -e out/cw_1a_%J.err \
     bash scripts/job_1a.sh configs/experiments/cifar10_resnet18.yaml 42

# after gate 1a passes:
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 01:00 \
     -o out/cw_1b_%J.out -e out/cw_1b_%J.err \
     bash scripts/job_1b.sh configs/experiments/cifar10_resnet18.yaml 42

# after gate 1b passes:
bsub -J "cw_shadow[0-31]" -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 02:00 \
     -o out/cw_shadow.%J.%I.out -e out/cw_shadow.%J.%I.err \
     bash scripts/job_shadow.sh configs/experiments/cifar10_resnet18.yaml 42

# after the array completes (or with a dependency: -w "ended(cw_shadow[0-31])"):
bsub -n 4 -M 16000 -W 01:00 \
     -o out/cw_1c_%J.out -e out/cw_1c_%J.err \
     bash scripts/job_1c.sh configs/experiments/cifar10_resnet18.yaml 42
```

Per-seed replication: append the seed as the second argument (e.g. `43`,
`44`); the injection seed is fixed in the config, so cohorts are
identical across seeds (E6).

## Where results land

`$OUTLIERS_CACHE_PATH/experiments/<name>_seed<seed>/`:

- `manifest.json` — run id + checkpoint path of the target model
- `losses.npz` — per-sample losses of the target on members/non-members
- `shadow_*.npz` — per-shadow losses + membership row
- `report_exposure.json`, `report_yeom.json`, `report_lira.json` —
  stage results and gate booleans (kill/go)

## Implemented baselines

`canarywatch.experiments.baselines` computes the trajectory rankers from
run logs (per-sample, per-epoch records aligned via `Indices`):

- **LT-IQR** (`pollock2024free`, Eq. 13: quantile spread of the loss
  trace, defaults 0.25/0.75) — the C3 comparison cohort, included in
  every `report_yeom.json` / `report_lira.json` as `lt_iqr_topk` with its
  own gate boolean
- **AUM** (Pleiss 2020), **forgetting events** (Toneva 2019), **dataset
  cartography** (Swayamdipta 2022) — need runs trained with the
  `Sample_margin` / `Sample_correct` / `Sample_prob` logging (runs trained
  before that logging landed only have `Sample_loss`)
- **Isolation Forest** on raw inputs (data-space baseline)

## Not implemented yet (tracked in the experiment plan)

- RMIA for the BERT/LLM tier; text-tier configs (IMDB, HealthCareMagic).
- E3 calibration of the batch-detector threshold (currently WLF alpha
  fixed at 0.05; the original code's 0.8 flagged ~80% of batches).
- Resume support in the Lightning/DeepSpeed routines (`canary-train-lightning`,
  `canary-train-deepspeed`) — only the single-GPU routine and the shadow
  trainer checkpoint per epoch; the LLM tier is Phase 2.
