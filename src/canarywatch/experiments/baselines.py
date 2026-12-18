"""Training-dynamics baselines and vulnerability rankers (E4 + the C3 gate).

All trajectory rankers read the per-sample, per-epoch records written by
the training routines (``Sample_loss``, ``Sample_margin``,
``Sample_correct``, ``Sample_prob``), aligned through ``Indices``.

LT-IQR follows Pollock et al. (arXiv:2411.05743, Eq. 13): the spread
between the q2 and q1 empirical quantiles of a sample's per-epoch loss
trace (defaults 0.75/0.25, raw loss values, all epochs). Higher LT-IQR
means more membership-vulnerable; ranking is descending. The paper
reports 92% precision@k=1% against state-of-the-art MIAs, which makes
this the strongest cheap competitor our flagged cohort must match.
"""

from __future__ import annotations

import json

import numpy as np

from canarywatch.reader import get_metric


def per_sample_traces(metrics_path, metric: str = "Sample_loss") -> dict[int, np.ndarray]:
    """``{sample index -> [value per epoch]}`` from a recorded run.

    Values are appended in epoch order; a sample whose logging failed in
    some epoch simply has a shorter trace (quantile-based rankers are
    robust to this).
    """
    with open(metrics_path) as f:
        data = json.load(f)

    values = get_metric(data, metric)
    indices = get_metric(data, "Indices")

    traces: dict[int, list[float]] = {}
    for epoch in sorted(values["epoch"].unique()):
        rows = values[values["epoch"] == epoch]["value"].tolist()
        idx_rows = indices[indices["epoch"] == epoch]["value"].tolist()
        if len(rows) != len(idx_rows):
            raise ValueError(f"{metric}/Indices misaligned: per-sample logging was incomplete")
        for idx_list, val_list in zip(idx_rows, rows, strict=True):
            for i, v in zip(idx_list, val_list, strict=True):
                traces.setdefault(int(i), []).append(v)
    return {i: np.asarray(t, dtype=float) for i, t in traces.items()}


def lt_iqr_scores(metrics_path, q1: float = 0.25, q2: float = 0.75) -> dict[int, float]:
    """LT-IQR vulnerability scores: quantile spread of the loss trace."""
    traces = per_sample_traces(metrics_path, "Sample_loss")
    return {i: float(np.quantile(t, q2) - np.quantile(t, q1)) for i, t in traces.items()}


def lt_iqr_cohort(metrics_path, k: int, q1: float = 0.25, q2: float = 0.75) -> list[int]:
    """Top-k most membership-vulnerable samples by LT-IQR (matched to the
    flagged cohort size for the C3 comparison)."""
    scores = lt_iqr_scores(metrics_path, q1=q1, q2=q2)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return ranked[:k]


def aum_scores(metrics_path) -> dict[int, float]:
    """Area Under the Margin (Pleiss et al. 2020): mean true-vs-highest-
    other logit margin over epochs. LOW AUM flags mislabeled / hard
    samples — a detection-endpoint baseline, not a vulnerability ranker."""
    traces = per_sample_traces(metrics_path, "Sample_margin")
    return {i: float(np.mean(t)) for i, t in traces.items()}


def forgetting_scores(metrics_path) -> dict[int, int]:
    """Forgotten-event counts (Toneva et al. 2019): transitions from
    correct to incorrect across consecutive epochs."""
    traces = per_sample_traces(metrics_path, "Sample_correct")

    def events(trace: np.ndarray) -> int:
        t = (trace > 0.5).astype(int)
        return int(np.sum((t[:-1] == 1) & (t[1:] == 0)))

    return {i: events(t) for i, t in traces.items()}


def cartography_stats(metrics_path) -> dict[int, tuple[float, float]]:
    """Dataset cartography (Swayamdipta et al. 2022): per sample,
    (mean true-class probability, variability across epochs)."""
    traces = per_sample_traces(metrics_path, "Sample_prob")
    return {i: (float(np.mean(t)), float(np.std(t))) for i, t in traces.items()}


def isolation_forest_scores(dataset, seed: int = 42) -> np.ndarray:
    """Isolation Forest on flattened raw inputs (data-space baseline,
    detection endpoint). Higher = more anomalous. Note: stacks the full
    dataset in memory (50k x 3072 floats ~ 600 MB for CIFAR-10)."""
    from sklearn.ensemble import IsolationForest

    X = np.stack([x.reshape(-1).numpy() for _i, _o, x, _y in dataset])
    iso = IsolationForest(random_state=seed)
    return -iso.fit(X).score_samples(X)
