"""Stage-based experiment runner (LSF-friendly).

Stages follow the refocused experiment plan (missing-experiments-plan.md §4):

- ``train``    — train the target model on the outlier-injected set
                 (run logs + checkpoint, same as ``canary-train``)
- ``exposure`` — stage 1a: per-canary exposure and the
                 anomaly-score <-> exposure correlation (kill signal)
- ``yeom``     — stage 1b: loss-threshold attack + cohort lift table
                 (flagged vs naive per-sample-loss cohort, C3)
- ``shadow``   — stage 1c: train shadow ``--index`` and store its
                 per-sample losses (submit as an LSF job array)
- ``lira``     — stage 1c: offline LiRA scores + cohort lift table

Every stage writes JSON artefacts (and a kill/go ``report_<stage>.json``)
under ``$OUTLIERS_CACHE_PATH/experiments/<name>_seed<seed>/``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from scipy import stats
from torch.utils.data import DataLoader

from canarywatch.config import RunConfig
from canarywatch.experiments.attacks import (
    canary_exposure,
    lira_scores,
    per_sample_losses,
    roc_auc,
    shadow_member_mask,
)
from canarywatch.experiments.baselines import lt_iqr_cohort
from canarywatch.experiments.calibration import calibrate, calibration_path, save_calibration
from canarywatch.experiments.cohorts import cohort_tpr_table, flagged_cohort, naive_loss_cohort
from canarywatch.experiments.detection_eval import detection_report
from canarywatch.experiments.shadows import train_shadow
from canarywatch.getters import get_criterion, get_dataset, get_model
from canarywatch.paths import CACHE_PATH
from canarywatch.reader import get_metric


def _exp_dir(configs: RunConfig) -> Path:
    d = Path(CACHE_PATH) / "experiments" / f"{configs.experiment.name}_seed{configs.run.seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _metrics_path(configs: RunConfig) -> Path:
    manifest = json.loads((_exp_dir(configs) / "manifest.json").read_text())
    run_id = manifest["run_id"]
    return Path(CACHE_PATH) / "prov" / f"run_{run_id:04d}" / "metrics.json"


def _metrics_path(configs: RunConfig) -> Path:
    manifest = _read_manifest(configs) or {}
    run_dir = manifest.get("run_dir")
    if run_dir:
        return Path(run_dir) / "metrics.json"
    return Path(CACHE_PATH) / "prov" / f"run_{manifest.get('run_id', 0):04d}" / "metrics.json"


def _load_target(configs: RunConfig, device):
    manifest = json.loads((_exp_dir(configs) / "manifest.json").read_text())
    model = get_model(configs)
    model.load_state_dict(torch.load(manifest["ckpt_path"], map_location=device))
    return model.to(device).eval()


def _eval_loaders(configs: RunConfig):
    bs = configs.experiment.eval_batch_size
    train_ds = get_dataset(configs, split="train")
    test_ds = get_dataset(configs, split="test")
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)
    return train_ds, test_ds, train_loader, test_loader


def _scatter(indices, values, n) -> np.ndarray:
    arr = np.full(n, np.nan)
    arr[np.asarray(indices, dtype=int)] = values
    return arr


def _json_safe(obj):
    """Non-finite floats (NaN, +-inf) become None so reports are valid JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _write_report(configs: RunConfig, stage: str, payload: dict) -> None:
    payload = _json_safe(payload)
    path = _exp_dir(configs) / f"report_{stage}.json"
    path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    print(f"=== {stage} report -> {path}")


def _lt_iqr_gate(table: dict, lowest_fpr: float) -> bool | None:
    """True if the flagged cohort matches or beats the LT-IQR cohort at the
    lowest FPR; None when no LT-IQR cohort could be built for this run."""
    if "lt_iqr_topk" not in table:
        return None
    return bool(table["flagged"][f"tpr@{lowest_fpr:g}"] >= table["lt_iqr_topk"][f"tpr@{lowest_fpr:g}"])


def _manifest_path(configs: RunConfig) -> Path:
    return _exp_dir(configs) / "manifest.json"


def _read_manifest(configs: RunConfig) -> dict | None:
    path = _manifest_path(configs)
    return json.loads(path.read_text()) if path.exists() else None


def _require_complete_train(configs: RunConfig) -> dict:
    """Fail with a clear message if the train stage is missing/incomplete."""
    manifest = _read_manifest(configs)
    if manifest is None:
        raise SystemExit("no manifest.json — run the train stage first")
    if manifest.get("status") != "complete":
        raise SystemExit(
            f"train stage incomplete (status={manifest.get('status')}); "
            "resubmit the train job — it resumes from its epoch checkpoint"
        )
    return manifest


def stage_data(configs: RunConfig) -> None:
    """Prefetch and prepare the dataset (idempotent; retried by the job
    scripts so transient download failures don't burn an allocation)."""
    train_ds = get_dataset(configs, split="train")
    test_ds = get_dataset(configs, split="test")
    print(f"=== data: {len(train_ds)} train / {len(test_ds)} test samples ready ===")


def stage_train(configs: RunConfig, config_path: str | None = None) -> None:
    from canarywatch.training import routine

    exp = _exp_dir(configs)
    manifest_path = _manifest_path(configs)

    # incremental/idempotent: a completed train is skipped; a killed one
    # resumes its run directory and epoch checkpoint
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") == "complete":
            print(f"=== train: already complete — nothing to do (delete {manifest_path} to retrain) ===")
            return
        run_dir = manifest.get("run_dir")
    else:
        run_dir = None

    ckpt = (
        Path(CACHE_PATH)
        / "models"
        / f"{configs.model.type}_{configs.dataset.type}_seed{configs.run.seed}_shuffle{configs.dataset.shuffle}.pth"
    )

    def _on_run_started(run) -> None:
        # written immediately so a killed job is discoverable and resumable
        manifest = {
            "status": "running",
            "run_dir": run.directory,
            "run_id": run.run_id,
            "ckpt_path": str(ckpt),
            "seed": configs.run.seed,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"=== train: manifest (running) -> {manifest_path}")

    routine.main(
        configs,
        config_path=config_path,
        run_dir=run_dir,
        checkpoint_path=exp / "checkpoint.pt",
        on_run_started=_on_run_started,
    )

    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "complete"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"=== train: complete — manifest -> {manifest_path}")


def _member_and_test_losses(configs: RunConfig, device):
    """Per-sample losses of the target model over members (train set,
    canaries included) and non-members (full test split). Cached in
    losses.npz; the cache is invalidated when it belongs to a different
    training run than the current manifest (e.g. after a retrain)."""
    exp = _exp_dir(configs)
    losses_path = exp / "losses.npz"
    manifest = _read_manifest(configs) or {}
    if losses_path.exists():
        data = np.load(losses_path)
        saved_run = str(data["run_dir"]) if "run_dir" in data else None
        if saved_run == manifest.get("run_dir"):
            return data["train_losses"], data["test_losses"], int(data["n_members"]), int(data["n_test"])
        print("=== losses.npz is stale (different training run) — recomputing ===")

    model = _load_target(configs, device)
    criterion_ps = get_criterion(configs, reduction="none")
    train_ds, test_ds, train_loader, test_loader = _eval_loaders(configs)

    train_losses, train_idx = per_sample_losses(model, train_loader, criterion_ps, device)
    test_losses, test_idx = per_sample_losses(model, test_loader, criterion_ps, device)

    train = _scatter(train_idx, train_losses, len(train_ds))
    test = _scatter(test_idx, test_losses, len(test_ds))
    np.savez(
        losses_path,
        train_losses=train,
        test_losses=test,
        n_members=len(train_ds),
        n_test=len(test_ds),
        run_dir=manifest.get("run_dir", ""),
    )
    return train, test, len(train_ds), len(test_ds)


def _flag_thr(configs: RunConfig) -> int | None:
    """Identification threshold: config override > shared calibration
    file > epochs//3 fallback (inside flagged_cohort)."""
    if configs.experiment.flag_thr is not None:
        return configs.experiment.flag_thr
    path = Path(calibration_path(configs, CACHE_PATH))
    if path.exists():
        thr = json.loads(path.read_text()).get("recommended_flag_thr")
        if thr is not None:
            return int(thr)
    return None


def stage_exposure(configs: RunConfig) -> None:
    _require_complete_train(configs)
    device = configs.run.device
    train_losses, test_losses, n_members, _n_test = _member_and_test_losses(configs, device)

    flagged, anomaly, sample_gt = flagged_cohort(_metrics_path(configs), configs, thr=_flag_thr(configs))
    canary_indices = [i for i, g in enumerate(sample_gt) if g]

    exposure = canary_exposure(train_losses[canary_indices], test_losses)
    canary_anomaly = anomaly[canary_indices]

    rho, pval = stats.spearmanr(canary_anomaly, exposure)
    threshold = configs.experiment.correlation_threshold
    payload = {
        "stage": "1a_exposure",
        "n_canaries": len(canary_indices),
        "n_flagged": len(flagged),
        "spearman_rho_anomaly_vs_exposure": float(rho),
        "p_value": float(pval),
        "mean_canary_exposure": float(np.mean(exposure)),
        "std_canary_exposure": float(np.std(exposure)),
        "gate_correlation_ge_threshold": bool(abs(rho) >= threshold),
        "correlation_threshold": threshold,
        "note": "kill signal: no anomaly<->exposure correlation means the "
        "flagged<->vulnerable link does not hold; stop before stage 1b/1c",
    }
    _write_report(configs, "exposure", payload)


def _cohorts(configs: RunConfig, scores: np.ndarray, sample_gt, flagged, k_override=None):
    canary_indices = [i for i, g in enumerate(sample_gt) if g]
    k = k_override or configs.experiment.naive_cohort_k or len(flagged)
    metrics_path = _metrics_path(configs)
    naive, _final = naive_loss_cohort(metrics_path, k)
    cohorts = {
        "flagged": flagged,
        "naive_loss_topk": naive,
        "canaries": canary_indices,
    }
    # LT-IQR (Pollock et al., arXiv:2411.05743): the strongest cheap
    # vulnerability ranker — the C3 gate compares against it too.
    # Skipped when Sample_loss traces are unavailable for this run.
    with contextlib.suppress(KeyError, ValueError):
        cohorts["lt_iqr_topk"] = lt_iqr_cohort(metrics_path, k)
    flagged_set = set(flagged)
    cohorts["unflagged_members"] = [i for i in range(len(sample_gt)) if i not in flagged_set]
    return cohorts, k


def stage_yeom(configs: RunConfig) -> None:
    _require_complete_train(configs)
    device = configs.run.device
    train_losses, test_losses, _n_members, _n_test = _member_and_test_losses(configs, device)

    flagged, _anomaly, sample_gt = flagged_cohort(_metrics_path(configs), configs, thr=_flag_thr(configs))
    cohorts, k = _cohorts(configs, train_losses, sample_gt, flagged)

    fpr_targets = configs.experiment.fpr_targets
    table = cohort_tpr_table(cohorts, train_losses, test_losses, fpr_targets)
    auc = roc_auc(train_losses, test_losses)
    lowest = min(fpr_targets)

    payload = {
        "stage": "1b_yeom",
        "attack": "per-sample loss (Yeom et al. 2018)",
        "global_auc": auc,
        "naive_cohort_k": k,
        "cohorts": table,
        "gate_flagged_beats_naive": bool(
            table["flagged"][f"tpr@{lowest:g}"] >= table["naive_loss_topk"][f"tpr@{lowest:g}"]
        ),
        "gate_flagged_beats_lt_iqr": _lt_iqr_gate(table, lowest),
        "note": "C3 gate: the flagged cohort must match or beat BOTH the "
        "naive per-sample-loss cohort and the LT-IQR cohort at the lowest "
        "FPR, otherwise the detector adds nothing beyond cheap "
        "training-loss signals",
    }
    _write_report(configs, "yeom", payload)


def stage_shadow(configs: RunConfig, index: int) -> None:
    if index is None:
        raise SystemExit("--stage shadow requires --index (LSB_JOBINDEX)")
    _require_complete_train(configs)

    exp = _exp_dir(configs)
    path = exp / f"shadow_{index:04d}.npz"
    if path.exists():
        print(f"=== shadow {index}: already done -> {path} (delete to redo) ===")
        return

    device = configs.run.device
    train_ds, _test_ds, train_loader, test_loader = _eval_loaders(configs)
    mask = shadow_member_mask(
        len(train_ds), configs.experiment.shadow_count, configs.experiment.shadow_fraction, configs.run.seed
    )
    member_indices = np.where(mask[index])[0]

    checkpoint = exp / f"shadow_ckpt_{index:04d}.pt"
    model = train_shadow(configs, index, member_indices, train_ds, device, checkpoint_path=checkpoint)
    criterion_ps = get_criterion(configs, reduction="none")

    train_losses, _ = per_sample_losses(model, train_loader, criterion_ps, device)
    test_losses, _ = per_sample_losses(model, test_loader, criterion_ps, device)

    np.savez(path, train_losses=train_losses, test_losses=test_losses, member_row=mask[index])
    checkpoint.unlink(missing_ok=True)  # done: free the epoch checkpoint
    print(f"=== shadow {index}: {len(member_indices)} members -> {path}")


def stage_lira(configs: RunConfig) -> None:
    _require_complete_train(configs)
    exp = _exp_dir(configs)
    shadow_files = sorted(exp.glob("shadow_*.npz"))
    if len(shadow_files) < 2:
        raise SystemExit(f"need at least 2 shadow files in {exp}, found {len(shadow_files)}")

    # completeness report: which array elements are still missing
    expected = configs.experiment.shadow_count
    missing = [i for i in range(expected) if not (exp / f"shadow_{i:04d}.npz").exists()]
    if missing:
        shown = ", ".join(map(str, missing[:10])) + ("..." if len(missing) > 10 else "")
        print(f"=== lira: WARNING — {len(missing)}/{expected} shadows missing [{shown}]; aggregating what exists ===")
        print("    resubmit the array for the missing indices (completed ones are skipped)")

    device = configs.run.device
    train_losses, test_losses, _n_members, _n_test = _member_and_test_losses(configs, device)

    shadow_train = np.stack([np.load(f)["train_losses"] for f in shadow_files])
    member_mask = np.stack([np.load(f)["member_row"] for f in shadow_files])
    # test samples are OUT for every shadow: their LiRA scores form the
    # non-member score distribution
    shadow_test = np.stack([np.load(f)["test_losses"] for f in shadow_files])
    test_mask = np.zeros(shadow_test.shape, dtype=bool)
    neg_scores = lira_scores(test_losses, shadow_test, test_mask)
    neg_scores = neg_scores[~np.isnan(neg_scores)]

    scores = lira_scores(train_losses, shadow_train, member_mask)
    valid = ~np.isnan(scores)

    flagged, _anomaly, sample_gt = flagged_cohort(_metrics_path(configs), configs, thr=_flag_thr(configs))
    cohorts, k = _cohorts(configs, scores, sample_gt, flagged)

    fpr_targets = configs.experiment.fpr_targets
    table = cohort_tpr_table(cohorts, np.where(valid, scores, -np.inf), neg_scores, fpr_targets)
    auc = roc_auc(scores[valid], neg_scores)
    lowest = min(fpr_targets)

    payload = {
        "stage": "1c_lira",
        "attack": "offline LiRA (Carlini et al. 2022)",
        "n_shadows": len(shadow_files),
        "global_auc": auc,
        "naive_cohort_k": k,
        "cohorts": table,
        "gate_flagged_beats_naive": bool(
            table["flagged"][f"tpr@{lowest:g}"] >= table["naive_loss_topk"][f"tpr@{lowest:g}"]
        ),
        "gate_flagged_beats_lt_iqr": _lt_iqr_gate(table, lowest),
        "note": "decision gate (plan §4): flagged-cohort lift must be "
        "significant AND match or beat the naive-loss and LT-IQR cohorts, "
        "else rescope to the data-quality / negative-result framing",
    }
    _write_report(configs, "lira", payload)


def stage_calibrate(configs: RunConfig) -> None:
    _require_complete_train(configs)
    """E3: calibrate alpha/THR on this (clean, outlier_mode=none) run and
    write the shared calibration_<dataset>_<model>.json that the pilot
    stages of the same dataset/model pair pick up automatically."""
    payload = calibrate(_metrics_path(configs), configs)
    path = save_calibration(configs, CACHE_PATH, payload)
    _write_report(configs, "calibrate", payload)
    print(f"=== calibrate: shared calibration -> {path}")


def stage_diagnose(configs: RunConfig) -> None:
    _require_complete_train(configs)
    """Batch-channel diagnostic: is there ANY batch-level signal to detect?

    Reports, per epoch, the mean canary vs normal per-sample loss
    deviation (the per-SAMPLE signal), and the canary-batch vs clean-batch
    AUC of every detection-metric channel over epoch windows (the BATCH
    signal after dilution). AUC ~0.5 across channels means the batch
    telemetry carries no per-sample information at this outlier density
    and batch size — no detector tuning can recover it."""
    with open(_metrics_path(configs)) as f:
        data = json.load(f)

    idx = get_metric(data, "Indices")
    out = get_metric(data, "Outlier")
    sl = get_metric(data, "Sample_loss")

    has_canary = np.array([any(o) for o in out["value"]])
    all_epochs = sorted(idx["epoch"].unique())

    deviation = {}
    for e in all_epochs:
        rows = sl[sl["epoch"] == e]["value"].tolist()
        idxs = idx[idx["epoch"] == e]["value"].tolist()
        outs = out[out["epoch"] == e]["value"].tolist()
        canary, normal = [], []
        for il, vl, ol in zip(idxs, rows, outs, strict=True):
            for _i, v, o in zip(il, vl, ol, strict=True):
                (canary if o else normal).append(v)
        deviation[int(e)] = {
            "canary_loss": float(np.mean(canary)) if canary else None,
            "normal_loss": float(np.mean(normal)) if normal else None,
        }

    windows = {}
    n_epochs = len(all_epochs)
    bounds = [0, n_epochs // 4, n_epochs // 2, 3 * n_epochs // 4, n_epochs]
    for w in range(4):
        lo, hi = bounds[w], bounds[w + 1]
        mask = idx["epoch"].isin(all_epochs[lo:hi]).to_numpy()
        row = {}
        for channel in configs.detection.metrics:
            values = get_metric(data, channel)["value"].to_numpy()
            if len(values) == len(has_canary) and len(np.unique(has_canary[mask])) == 2:
                pos = values[mask & has_canary]
                neg = values[mask & ~has_canary]
                if len(pos) and len(neg):
                    row[channel] = roc_auc(pos, neg)
        windows[f"epochs[{lo}:{hi}]"] = row

    payload = {
        "stage": "diagnose",
        "n_batches": int(len(has_canary)),
        "canary_batch_fraction": float(has_canary.mean()),
        "per_epoch_canary_vs_normal_loss": deviation,
        "batch_channel_auc_per_window": windows,
        "note": "batch AUC ~0.5 in every channel means outlier batches are "
        "indistinguishable: the per-sample signal is diluted below the "
        "batch noise (deviation/batch_size << batch std). No detector "
        "tuning recovers this — reduce batch size, raise outlier "
        "deviation, or accept the channel limit.",
    }
    _write_report(configs, "diagnose", payload)


def stage_detect(configs: RunConfig) -> None:
    _require_complete_train(configs)
    """R1 detection-endpoint table: average precision and precision@k of
    every method against the injected-outlier ground truth."""
    train_ds = get_dataset(configs, split="train")  # raw features for Isolation Forest
    payload = detection_report(_metrics_path(configs), configs, dataset=train_ds)
    payload["stage"] = "r1_detection"
    _write_report(configs, "detect", payload)


def cli():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["data", "train", "exposure", "yeom", "shadow", "lira", "calibrate", "detect", "diagnose"],
        required=True,
    )
    parser.add_argument("--config", default="configs/experiments/cifar10_resnet18.yaml")
    parser.add_argument("--seed", type=int, default=None, help="override run.seed")
    parser.add_argument("--index", type=int, default=None, help="shadow index (stage shadow; LSB_JOBINDEX)")
    args = parser.parse_args()

    configs = RunConfig(args.config)
    if args.seed is not None:
        configs.run.seed = args.seed

    match args.stage:
        case "data":
            stage_data(configs)
        case "train":
            stage_train(configs, config_path=args.config)
        case "exposure":
            stage_exposure(configs)
        case "yeom":
            stage_yeom(configs)
        case "shadow":
            stage_shadow(configs, args.index if args.index is not None else _maybe_jobindex())
        case "lira":
            stage_lira(configs)
        case "calibrate":
            stage_calibrate(configs)
        case "detect":
            stage_detect(configs)
        case "diagnose":
            stage_diagnose(configs)


def _maybe_jobindex() -> int | None:
    value = os.environ.get("LSB_JOBINDEX")
    return int(value) if value not in (None, "") else None


if __name__ == "__main__":
    cli()
