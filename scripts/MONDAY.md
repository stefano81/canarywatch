# Monday submission runbook (2026-12-21)

Goal: submit as much as possible, in the right order, without spending
GPU past a failed gate. Everything below is code-complete and verified up
to the point that costs GPU (the CPU smoke ran all five stages
end-to-end on Friday; unit tests cover the math).

Two tracks:

- **Track B (data-quality / R1 baseline table)** — framing-independent.
  Submittable Monday morning regardless of the Phase-0.5 reading.
- **Track A (security escalation)** — gated on (1) the Phase-0.5 framing
  decision from the paper session (arXiv 2605.24420 / 2606.10481 /
  2611.37966) and (2) the calibration run.

## ⚠ Friday local-check findings — read before submitting Track A

Two medium-scale local probes (ResNet18, 10k CIFAR-10, 100 canaries, CPU;
runs `local_check` 10 epochs and `local_check30` 30 epochs) produced a
decision-grade result at zero GPU cost:

1. **The vulnerability premise is alive:** canary exposure grows with
   training time — mean canary loss z-score vs non-members went from
   ~0.00 (10 epochs) to **-0.58** (30 epochs): canaries ARE memorized.
2. **The batch-telemetry channel is diluted to chance:** canary-carrying
   batches (47% of all batches at this density) are statistically
   indistinguishable from clean batches in EVERY logged channel —
   batch-loss AUC 0.51-0.55, step-time 0.51, best per-layer gradient
   norm 0.52 — even though the per-SAMPLE signal is huge (canary loss
   deviation +1.2 for the first 6 epochs). Arithmetic: one canary shifts
   a 64-sample batch mean by ~1.2/64 ≈ 0.02 against ~0.1 batch noise.
   No detector tuning recovers a channel at AUC 0.5.
3. Consequence: `--stage diagnose` (now part of job_1a) reports exactly
   these numbers for any run; check `batch_channel_auc_per_window`
   first when reading 1a results.

**Implication for Monday:** the 12-job Track-A matrix would likely
re-confirm a null at ~24 GPU-h. The cluster protocol differs in one
favorable direction (bs 32 → each canary weighs 1/32, not 1/64), so the
recommendation is **one confirmation job, not the matrix**; expand only
if it surprises. Track B is unaffected and is now the primary submission
surface — and its expected outcome (per-sample baselines beating batch
telemetry) is itself the R1 story. Feed this finding to the paper
session alongside Phase 0.5: it strengthens the negative-result /
benchmark fallback framing (plan §5).

## 0. Pre-flight (Monday morning, ~15 min, one small job)

```bash
git pull && uv sync   # sync ONCE before submitting; jobs never sync
mkdir -p out
# GPU sanity — fail in seconds if the node's GPU is mis-mounted:
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 00:15 \
     -o out/cw_gpucheck_%J.out -e out/cw_gpucheck_%J.err \
     bash scripts/smoke_gpu.sh
```

## Killed jobs: always resubmit the same command

Every job is incremental and resumable — a kill (queue policy, walltime)
loses at most one epoch of work:

- **train** writes an epoch checkpoint (model + optimizer + RNG states,
  atomically) every epoch and flushes metrics continuously; the manifest
  is written the moment the run starts. Resubmitting the same command
  resumes the SAME run directory from the last epoch checkpoint, and
  metrics are truncated to the checkpointed epoch so no batch is
  double-recorded.
- **shadow** (array elements) skip themselves if their .npz exists; a
  killed element resumes from its own per-epoch checkpoint.
- **exposure / yeom / lira / detect / diagnose / calibrate** are
  idempotent: cached losses (invalidated automatically if the training
  run changed), report rewrite. They fail fast with a clear message if
  the train stage never completed.
- **lira** reports which array elements are missing and aggregates what
  exists; resubmit after the missing elements finish.
- Job scripts prefetch the dataset with 3 retries, so a transient
  download failure no longer burns an allocation.

## 1. Calibration (Track A prerequisite, ~1 GPU-h, submit immediately)

```bash
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
     -o out/cw_cal_%J.out -e out/cw_cal_%J.err bash -c \
     'bash scripts/job_1a.sh configs/experiments/calibrate_cifar10_resnet18.yaml 42 && \
      uv run canary-experiment --stage calibrate --config configs/experiments/calibrate_cifar10_resnet18.yaml'
```

Writes `calibration_cifar10_resnet18.json` under the shared experiments
dir; every cifar10/resnet18 pilot picks up `recommended_flag_thr`
automatically. NOTE: the calibration file is per cache directory — it
must be produced on the cluster's shared filesystem, not copied from a
laptop.

## 2a. Track B — submit regardless of Phase 0.5 (~3 GPU-h each)

R1 detection-endpoint table: our detector vs AUM / forgetting /
cartography / LT-IQR / mean+final loss / Isolation Forest, average
precision + precision@k against injected-outlier ground truth.

```bash
for CFG in cifar10_resnet18_invert cifar10_subpop_resnet18; do
  bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
       -o out/cw_tb_${CFG}_%J.out -e out/cw_tb_${CFG}_%J.err \
       bash scripts/job_trackb.sh configs/experiments/${CFG}.yaml 42
done
```

Also run `--stage detect` on the Track-A canary runs once they exist
(same table, canary ground truth) — `job_trackb.sh` works for any config.

## 2b. Track A — security escalation (GATED, and see the Friday findings above)

**Precondition:** the paper session's Phase-0.5 go decision. If the
reading kills the detector framing, skip to Track B + the text tier and
bank the negative result.

**Recommended: ONE confirmation job** (cluster protocol has 2x the
per-canary batch weight of the local probe; ~2 GPU-h):

```bash
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
     -o out/cw_1a_confirm_%J.out -e out/cw_1a_confirm_%J.err \
     bash scripts/job_1a.sh configs/experiments/cifar10_resnet18.yaml 42
```

Read `report_diagnose.json` (batch AUC) and `report_exposure.json`
together: meaningful batch AUC (> 0.6) + canary exposure < 0 means the
channel works on the cluster protocol and the full matrix below is
worth submitting; AUC ~0.5 confirms the dilution finding — stop Track A
and bank the result.

Full matrix — ONLY if the confirmation job surprises favorably:

(TinyViT is the expensive one — submit it after the resnet18 seed 42
report confirms plumbing on the cluster.)

**Gate 1a:** every `report_exposure.json` must show
`gate_correlation_ge_threshold: true`. Stop any config that fails it.

**Reading 1a reports — check `mean_canary_exposure` FIRST.** If it is
~0, the canaries are not differentiated by the model (neither memorized
nor distinctly high-loss): the canary construction is the problem, not
the detector, and no amount of detection quality can rescue a cohort
with no vulnerability signal. Local-check finding (2026-12-18, 10
epochs / 10k samples / CPU): exposure ≈ 0, rho 0.12 (p 0.23) — pure
random-pixel canaries were indistinguishable from test samples at that
scale, consistent with networks fitting random-label noise easily
(Zhang et al. 2017). Remedies if the cluster 1a shows the same:
increase epochs (memorization grows with training time), or move to
blended canaries (real image + partial noise / wrong label — the E2
magnitude-sweep arm) which sit at a learnable-but-anomalous point.

Stage 1b after the gate (short GPU jobs, reuses checkpoints):

```bash
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 01:00 \
     -o out/cw_1b_%J.out -e out/cw_1b_%J.err \
     bash scripts/job_1b.sh configs/experiments/cifar10_resnet18.yaml 42
```

**Gate 1b:** `gate_flagged_beats_naive` AND `gate_flagged_beats_lt_iqr`
in `report_yeom.json`.

Stage 1c after the gate (the big spend, ~32 GPU-h per config+seed):

```bash
bsub -J "cw_shadow[0-31]" -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 02:00 \
     -o out/cw_shadow.%J.%I.out -e out/cw_shadow.%J.%I.err \
     bash scripts/job_shadow.sh configs/experiments/cifar10_resnet18.yaml 42

# after the array (or with -w "ended(cw_shadow[0-31])"):
bsub -n 4 -M 16000 -W 01:00 \
     -o out/cw_1c_%J.out -e out/cw_1c_%J.err \
     bash scripts/job_1c.sh configs/experiments/cifar10_resnet18.yaml 42
```

**Decision gate:** `report_lira.json` — `gate_flagged_beats_naive` and
`gate_flagged_beats_lt_iqr`. Failure routes the paper to the
data-quality / negative-result framing; Track B results are already
banked either way.

## 3. Text tier (parallel if the queue allows, else after vision gates)

```bash
# LSTM on IMDB — cheapest text verification of the whole path:
bsub -gpu "num=1:gmem=8000" -n 4 -M 16000 -W 03:00 \
     -o out/cw_1a_imdb_%J.out -e out/cw_1a_imdb_%J.err \
     bash scripts/job_1a.sh configs/experiments/imdb_lstm.yaml 42
```

`med_bert.yaml` is **VERIFY-FIRST**: the bert+med path has never run
end-to-end. Before submitting the array, run one manual epoch:

```bash
bsub -Is -gpu "num=1:gmem=16000" -n 4 -M 32000 -W 01:00 bash scripts/env.sh   # interactive
# then edit med_bert.yaml epochs: 1, run --stage train, check the report,
# restore epochs: 20, submit via job_1a.sh
```

## Cost summary

| Submission | Jobs | GPU-h | Gate before |
|---|---|---|---|
| GPU sanity | 1 | ~0 | — |
| Calibration | 1 | ~1 | — |
| Track B (invert, subpop) | 2 | ~6 | — |
| Track A 1a (4 configs × 3 seeds) | 12 | ~24 | Phase 0.5 |
| Track A 1b | per config | <1 each | gate 1a |
| Track A 1c | 32-array + agg | ~33 each | gate 1b |
| Text tier 1a | 2 | ~6 | queue |

## Do NOT submit yet (not ready)

- `purchase-100` — dataset sourcing/licensing unverified.
- RMIA — not implemented (mid-tier runs Yeom + LT-IQR comparisons).
- Granite/GneissWeb LLM tier — Phase 2, after the vision gates speak.

## Report -> paper mapping

- `report_detect.json` → R1 unified baseline table
- `report_exposure.json` → gate + §5 correlation figure
- `report_yeom.json` / `report_lira.json` → R2 cohort lift table (C1–C3)
- `calibration_*.json` → §3.4 calibration (replaces hyperparameter tuning)
