"""Detection-endpoint evaluation (paper R1): every method as a per-sample
anomaly score, judged by average precision and precision@k against the
injected-outlier ground truth. Framing-independent — this table is needed
for the security paper AND the data-quality fallback.
"""

from __future__ import annotations

import contextlib

import numpy as np

from canarywatch.config import RunConfig
from canarywatch.experiments.baselines import (
    aum_scores,
    cartography_stats,
    forgetting_scores,
    lt_iqr_scores,
    per_sample_traces,
)
from canarywatch.experiments.cohorts import flagged_cohort


def method_scores(metrics_path, configs: RunConfig, dataset=None) -> dict[str, dict[int, float]]:
    """Per-method per-sample anomaly scores, HIGHER = more anomalous."""
    scores: dict[str, dict[int, float]] = {}

    flagged, anomaly, _gt = flagged_cohort(metrics_path, configs)
    scores["canarywatch_counts"] = {i: int(a) for i, a in enumerate(anomaly)}

    with contextlib.suppress(KeyError, ValueError):
        scores["lt_iqr"] = lt_iqr_scores(metrics_path)

    with contextlib.suppress(KeyError, ValueError):
        traces = per_sample_traces(metrics_path, "Sample_loss")
        scores["mean_loss"] = {i: float(t.mean()) for i, t in traces.items()}
        scores["final_loss"] = {i: float(t[-1]) for i, t in traces.items()}

    with contextlib.suppress(KeyError, ValueError):
        # low AUM = anomalous -> negate so higher = more anomalous
        scores["aum"] = {i: -v for i, v in aum_scores(metrics_path).items()}

    with contextlib.suppress(KeyError, ValueError):
        scores["forgetting"] = {i: float(v) for i, v in forgetting_scores(metrics_path).items()}

    with contextlib.suppress(KeyError, ValueError):
        scores["cartography_variability"] = {
            i: float(var) for i, (_mean, var) in cartography_stats(metrics_path).items()
        }

    if dataset is not None:
        with contextlib.suppress(Exception):
            from canarywatch.experiments.baselines import isolation_forest_scores

            raw = isolation_forest_scores(dataset)
            scores["isolation_forest"] = {i: float(s) for i, s in enumerate(raw)}

    return scores


def detection_report(metrics_path, configs: RunConfig, dataset=None, k: int | None = None) -> dict:
    """Average precision and precision@k per method against ground truth."""
    from sklearn.metrics import average_precision_score

    _flagged, _anomaly, gt = flagged_cohort(metrics_path, configs)
    gt_array = np.asarray(gt, dtype=int)
    if k is None:
        k = max(1, int(gt_array.sum()))

    scores = method_scores(metrics_path, configs, dataset=dataset)
    table = {}
    for name, per_sample in scores.items():
        ids = sorted(per_sample)
        y = gt_array[ids]
        s = np.asarray([per_sample[i] for i in ids], dtype=float)
        if len(np.unique(y)) < 2:
            continue  # no positives or no negatives in this run
        top = sorted(per_sample, key=per_sample.get, reverse=True)[:k]
        table[name] = {
            "average_precision": float(average_precision_score(y, s)),
            f"precision@{k}": float(np.mean([gt_array[i] for i in top])),
            "n_scored": len(ids),
        }
    return {"n_outliers": int(gt_array.sum()), "k": k, "methods": table}
