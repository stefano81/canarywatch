"""E3 calibration: principled defaults for the detector thresholds.

On a CLEAN run (no injected outliers) the WLF alpha directly controls the
batch false-flag rate: alpha is the fraction of batches falling in the
lowest-alpha likelihood quantile. The per-sample identification threshold
THR is then chosen so that a normal sample — appearing once per epoch —
is flagged with probability at most the target per-sample FPR under a
binomial model:

    P(Binomial(epochs, batch_flag_rate) >= THR) <= target_fpr.

The recommended alpha stays below the expected canary-batch share
(1 - (1 - canaries/n)^batch_size): canary batches are the most anomalous,
so they fill the flagged set from the bottom of the likelihood ranking.
"""

from __future__ import annotations

import json

from scipy.stats import binom

from canarywatch.config import RunConfig
from canarywatch.experiments.cohorts import batch_flags


def binomial_threshold(epochs: int, batch_flag_rate: float, target_fpr: float = 0.001) -> int:
    """Smallest THR with P(Binomial(epochs, rate) >= THR) <= target_fpr."""
    for thr in range(1, epochs + 1):
        if binom.sf(thr - 1, epochs, batch_flag_rate) <= target_fpr:
            return thr
    raise ValueError(
        f"no threshold reaches target_fpr={target_fpr} with {epochs} epochs at rate {batch_flag_rate:.4f}; "
        "reduce alpha or train more epochs"
    )


def canary_batch_share(n_samples: int, canary_count: int, batch_size: int) -> float:
    """Expected fraction of batches containing at least one canary."""
    p = min(1.0, canary_count / max(n_samples, 1))
    return 1.0 - (1.0 - p) ** batch_size


def calibrate(metrics_path, configs: RunConfig, alphas=None, target_fpr=None) -> dict:
    """Sweep alphas on a clean run; return flag rates, binomial THRs and a
    recommendation. Also returns the expected canary-batch share."""
    alphas = alphas or configs.experiment.calibration_alphas
    target_fpr = target_fpr if target_fpr is not None else configs.experiment.calibration_target_fpr
    epochs = configs.run.epochs

    results = {}
    for alpha in alphas:
        flags = batch_flags(metrics_path, configs, alpha=alpha)
        rate = float(flags.mean())
        try:
            thr = binomial_threshold(epochs, rate, target_fpr)
            achieved = float(binom.sf(thr - 1, epochs, rate))
        except ValueError:
            thr, achieved = None, None
        results[f"{alpha:g}"] = {
            "clean_batch_flag_rate": rate,
            "flag_thr": thr,
            "per_sample_fpr": achieved,
        }

    n_samples = configs.dataset.max_samples or 50_000
    share = canary_batch_share(n_samples, configs.dataset.canary_count, configs.dataset.batch_size)

    # recommendation: the largest swept alpha that stays below half the
    # expected canary-batch share (canaries dominate the flagged set while
    # normal batches are excluded), with a valid binomial threshold
    valid = [float(a) for a in results if results[a]["flag_thr"] is not None]
    eligible = [a for a in valid if a <= max(share / 2, 0.01)]
    recommended_alpha = max(eligible) if eligible else (min(valid) if valid else None)
    recommended_thr = results[f"{recommended_alpha:g}"]["flag_thr"] if recommended_alpha is not None else None

    return {
        "epochs": epochs,
        "target_fpr": target_fpr,
        "expected_canary_batch_share": share,
        "alphas": results,
        "recommended_alpha": recommended_alpha,
        "recommended_flag_thr": recommended_thr,
        "note": "use recommended_alpha as detection WLF alpha and "
        "recommended_flag_thr as experiment.flag_thr; values derived from "
        "this clean run only, no injected outliers. Null thresholds mean "
        "the epoch count cannot support target_fpr at these flag rates — "
        "sweep lower alphas or train more epochs",
    }


def calibration_path(configs: RunConfig, cache_path: str) -> str:
    return f"{cache_path}/experiments/calibration_{configs.dataset.type}_{configs.model.type}.json"


def save_calibration(configs: RunConfig, cache_path: str, payload: dict) -> str:
    path = calibration_path(configs, cache_path)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path
