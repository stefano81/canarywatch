# 🚀 CanaryWatch (IBM Cloudstars)

Cheap, training-time identification of **membership-inference-vulnerable
samples**. CanaryWatch watches batch-level runtime signals — loss, gradient
norms, step timing — recorded as structured run logs during ordinary
training, and flags the samples that behave like canaries: rare,
memorization-prone training points that leak membership information.
No planted secrets, no shadow models, no extra training passes.

### 🔍 Key questions
- Which training samples are privacy risks, and can we find them from training-time signals alone?
- Can side-channel data (timing, energy, gradients) provide useful signals about training dynamics?
- Do the flagged samples coincide with the samples an MIA adversary would exploit?

Rare samples in training can have both positive and negative effects:
- ✅ **Benefits:** reduced overfitting, better generalization, highly descriptive samples.
- ⚠️ **Risks:** higher computational cost, and increased vulnerability to membership inference attacks due to distinguishable processing patterns.

---

## 📦 Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync              # core environment (works on CPU-only machines)
uv sync --extra gpu  # add deepspeed + mpi4py for distributed cluster runs
```

Configuration lives in environment variables loaded from a `.env` file
(see `.env.example`): `HF_TOKEN` for HuggingFace authentication, and the
`OUTLIERS_*` variables for artefact locations. No tokens are stored in
the code, and `.env` is git-ignored.

All datasets are fetched on demand — no local copies or job scripts are
needed: MNIST and CIFAR via torchvision, IMDB, HealthCareMagic-100k and
ChatDoctor via the HuggingFace `datasets` hub.

## 🏃 Usage

Run configurations live in `configs/` (one YAML per model):

```bash
uv run canary-train configs/c_mnist.yaml               # single-process routine
uv run canary-train-lightning configs/c_granite.yaml   # Lightning + DeepSpeed stage 3
uv run canary-train-deepspeed configs/c_llama.yaml     # DeepSpeed engine
uv run canary-evaluate -c configs/c_granite.yaml -i 3  # detection + identification on run #3
```

Equivalently, as modules:
`uv run python -m canarywatch.training.routine -c configs/c_mnist.yaml`.

Artefacts (run logs, sweep CSVs, charts, model checkpoints) are
written under the cache directory (`OUTLIERS_CACHE_PATH`, default
`./cache`); images and CSVs can be redirected with `OUTLIERS_IMG_PATH`
and `OUTLIERS_CSV_PATH`. Each training run records its metrics to
`$OUTLIERS_CACHE_PATH/prov/run_XXXX/metrics.json`.

## ⚙️ Configuration

| Section | Key | Options |
| --- | --- | --- |
| run | optimizer | `adam`, `fused_adam`, `ds_cpu_adam` |
| run | criterion | `CrossEntropyLoss`, `MSELoss` |
| run | seed | int (default 42) — seeds data injection, shuffling, training |
| model | type | `mlp`, `cnn`, `resnet18`, `tinyvit`, `swin`, `lstm_small/medium/large`, `bert`, `albert`, `granite`, `llama`, `mistral` |
| dataset | type | `samples`, `mnist`, `cifar100`, `imdb`, `med`, `chat_med`, `chat_doctor` |
| dataset | samples_per_class, classes | dataset subsampling |
| dataset | outlier_number | injected outliers (first N samples) |
| dataset | outlier_percentage | ratio-based injection (synthetic `samples` dataset) |
| detection | metrics | e.g. `["Loss", "Step_time"]` |
| detection | keep_epochs | epochs used for batch-level detection |
| identification | techniques | `value_counting`, `subsetting` |

## 📖 Methodology

1. **Training** — a model is trained on a subsampled dataset with N injected
   outliers; per-batch loss, per-layer gradient norms, step/backward timing
   and sample indices are recorded as run logs (`canarywatch.recording`).
2. **Batch-level detection** — statistical detectors (Mahalanobis, LOF, WLF,
   z-score, EXPMA, Hampel, DBSCAN) flag anomalous batches in the metric
   time-series; each detector ships a parameter sweep (`compute_bruteforce_accuracy`).
3. **Sample-level identification** — sample indices from flagged batches are
   accumulated across epochs (value counting above an epoch threshold, or
   cross-epoch intersection); recurring samples are identified as outliers
   and evaluated against per-sample ground truth.

## 🧪 Development

```bash
uv run pytest        # unit tests
uv run ruff check .  # lint
```

## 🔬 Experiments (security validation)

The staged Phase-1 evaluation of the core claim — that flagged samples are
membership-inference-vulnerable — lives in
[`canarywatch.experiments`](src/canarywatch/experiments/) with LSF job
scripts under `scripts/` (see [scripts/README.md](scripts/README.md) for
the cluster cookbook):

```bash
bash scripts/smoke.sh                                   # end-to-end plumbing check (CPU)
bash scripts/stage_pilot.sh print configs/experiments/cifar10_resnet18.yaml  # the staged plan
uv run canary-experiment --stage train --config configs/experiments/cifar10_resnet18.yaml
```

Stages: `train` → `exposure` (1a: canary-exposure correlation, kill
signal) → `yeom` (1b: loss attack + naive-cohort C3 gate) → `shadow` ×N
(LSF array) → `lira` (1c: offline LiRA + decision gate). Each stage
writes a kill/go `report_<stage>.json` under
`$OUTLIERS_CACHE_PATH/experiments/`.

## 🗂 Structure

```
src/canarywatch/
├── config.py           # YAML run configuration
├── paths.py            # env-overridable artefact paths
├── getters.py          # model / dataset / criterion / optimizer factories
├── recording.py        # lightweight run recorder (metrics.json per run)
├── reader.py           # read-back of run logs as DataFrames
├── data/               # dataset wrappers + synthetic outlier injection
├── models/             # model zoo (MLP … LLMs)
├── detection/          # batch-level outlier detectors
├── identification/     # sample-level identification from flagged batches
├── training/           # training routines (single, Lightning, DeepSpeed)
├── evaluation/         # metrics over recorded run logs
└── analysis/           # exploratory visualisation scripts
```

> **Fork notes (stefano81).** Phase 0 fixed: a hardcoded HuggingFace token
> (now `HF_TOKEN` via `.env`), the missing `outlier_percentage` config
> attribute, the sample-level evaluation that compared batch-level ground
> truth against sample-index predictions
> (`identification.common.get_sample_ground_truth`), a `[[]] * n` aliasing
> bug that turned the subsetting intersection into a union, and the
> misaligned HealthCareMagic test split; it added seeding, per-sample loss
> logging (`Sample_loss`), checkpoint saving and env-overridable paths.
> The tree was then restructured into this uv-managed src package on
> Python 3.12+ (hatchling build backend) with recent dependencies, renamed
> to CanaryWatch; the LSF job scripts and the pip-freeze requirements.txt
> were dropped since all datasets come from HuggingFace/torchvision, and
> the prov4ml provenance integration was replaced by the built-in
> `canarywatch.recording` run recorder — the experiments are re-run from
> scratch, so no legacy artefact compatibility is retained.
