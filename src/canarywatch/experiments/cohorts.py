"""Cohort construction and evaluation over recorded runs.

Cohorts (experiment plan, E1 refocus): the flagged cohort from our
detector, the naive per-sample-loss top-k cohort it must beat (C3), the
injected canaries, and the unflagged members as control. All cohorts are
evaluated identically: TPR at fixed FPR against the full non-member pool.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn import preprocessing

from canarywatch.config import RunConfig
from canarywatch.detection.common import (
    get_filtered_metric,
    get_filtered_metric_full,
    get_metrics_from_config,
)
from canarywatch.detection.wlf import compute_wlf
from canarywatch.experiments.attacks import tpr_at_fpr
from canarywatch.identification.common import get_sample_ground_truth
from canarywatch.reader import get_metric

# identification-stage detector default (E3 calibration pending; the
# original code's 0.8 flagged ~80% of batches — 0.05 flags the lowest-5%
# likelihood batches, sized so that canary batches dominate the flags)
WLF_ALPHA = 0.05


def flagged_cohort(metrics_path, configs: RunConfig, thr=None, alpha=WLF_ALPHA):
    """Run batch detection + value-count identification on a recorded run.

    Returns ``(flagged_indices, anomaly_scores, sample_gt)`` where
    ``anomaly_scores[i]`` is the number of flagged batches sample ``i``
    appeared in across epochs, and ``sample_gt`` is per-sample ground truth.
    """
    with open(metrics_path) as f:
        data = json.load(f)

    comb = get_metrics_from_config(configs, data)
    comb.columns = range(len(comb.columns))
    comb = pd.DataFrame(preprocessing.StandardScaler().fit_transform(comb), columns=comb.columns)

    outliers = pd.Series(compute_wlf(comb.values, configs, alpha=alpha))
    indices = get_filtered_metric_full(configs, data, "Indices").reset_index()

    counts: dict[int, int] = {}
    for e in sorted(indices["epoch"].unique()):
        outliers_e = outliers[indices["epoch"] == e]
        indices_e = indices[indices["epoch"] == e]
        for o in range(len(outliers_e)):
            if outliers_e.iloc[o] == 1:
                for i in indices_e["value"].iloc[o]:
                    counts[int(i)] = counts.get(int(i), 0) + 1

    outlier_values = get_filtered_metric(configs, data, "Outlier").to_numpy()
    sample_gt = get_sample_ground_truth(indices, outlier_values)
    n = len(sample_gt)

    anomaly = np.zeros(n, dtype=int)
    for i, c in counts.items():
        if i < n:
            anomaly[i] = c

    if thr is None:
        thr = max(1, len(indices["epoch"].unique()) // 3)
    flagged = sorted(i for i, c in counts.items() if c >= thr and i < n)
    return flagged, anomaly, sample_gt


def naive_loss_cohort(metrics_path, k):
    """Top-k samples by final-epoch per-sample training loss, from the
    Sample_loss + Indices records of a run. Returns (top_k_indices, losses)."""
    with open(metrics_path) as f:
        data = json.load(f)

    losses = get_metric(data, "Sample_loss")
    indices = get_metric(data, "Indices")
    last_epoch = int(losses["epoch"].max())

    sl = losses[losses["epoch"] == last_epoch]["value"].tolist()
    ix = indices[indices["epoch"] == last_epoch]["value"].tolist()
    if len(sl) != len(ix):
        raise ValueError("Sample_loss/Indices misaligned: per-sample loss logging was incomplete")

    final: dict[int, float] = {}
    for idx_list, loss_list in zip(ix, sl, strict=True):
        for i, loss in zip(idx_list, loss_list, strict=True):
            final[int(i)] = float(loss)

    ranked = sorted(final, key=final.get, reverse=True)
    return ranked[:k], final


def cohort_tpr_table(cohorts: dict[str, list[int]], scores: np.ndarray, neg_scores, fpr_targets) -> dict:
    """Evaluate every cohort identically: TPR at fixed FPR against the
    non-member pool, plus cohort size and mean attack score."""
    neg_scores = np.asarray(neg_scores, dtype=float)
    table = {}
    for name, members in cohorts.items():
        member_scores = scores[np.asarray(members, dtype=int)]
        finite = member_scores[np.isfinite(member_scores)]
        row = {
            "n": len(members),
            # mean over defined scores only (LiRA can leave NaN entries)
            "mean_score": float(np.mean(finite)) if len(finite) else None,
        }
        for fpr in fpr_targets:
            _, tpr = tpr_at_fpr(member_scores, neg_scores, fpr)
            row[f"tpr@{fpr:g}"] = tpr
        table[name] = row
    return table
