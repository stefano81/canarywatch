import pytest

from canarywatch import recording
from canarywatch.experiments.baselines import (
    aum_scores,
    cartography_stats,
    forgetting_scores,
    lt_iqr_cohort,
    lt_iqr_scores,
    per_sample_traces,
)


def _batch(idx, loss, margin, correct, prob, outlier=None):
    n = len(idx)
    return {
        "loss": [loss] * n,
        "margin": [margin] * n,
        "correct": [correct] * n,
        "prob": [prob] * n,
        "outlier": outlier if outlier is not None else [False] * n,
    }


def _record(tmp_path, epochs):
    """epochs: list of epochs, each a list of (indices, values) batches."""
    recording.start_run(experiment_name="test", save_dir=str(tmp_path))
    for e, epoch in enumerate(epochs):
        for idx, vals in epoch:
            recording.log_metric("Indices", idx, step=e)
            for metric in ("loss", "margin", "correct", "prob"):
                recording.log_metric(f"Sample_{metric}", vals[metric], step=e)
            # batch-level records the detection stage reads
            recording.log_metric("Loss", float(sum(vals["loss"]) / len(vals["loss"])), step=e)
            recording.log_metric("Step_time", 0.5 + 0.01 * e, step=e)
            recording.log_metric("Outlier", vals["outlier"], step=e)
    recording.end_run()
    return tmp_path / "run_0000" / "metrics.json"


def _metrics(tmp_path):
    # sample 1: declining loss (10, 7, 4) -> wide IQR, negative-then-positive margin
    # sample 0: flat loss 1.0, growing margin, one forgetting event
    # sample 1 is the injected outlier (ground truth for the detector)
    return _record(
        tmp_path,
        [
            [
                ([0], _batch([0], 1.0, 2.0, 1, 0.90)),
                ([1], _batch([1], 10.0, -1.0, 0, 0.20, outlier=[True])),
            ],
            [
                ([0], _batch([0], 1.0, 2.5, 1, 0.92)),
                ([1], _batch([1], 7.0, -0.5, 1, 0.40, outlier=[True])),
            ],
            [
                ([0], _batch([0], 1.0, 3.0, 0, 0.80)),
                ([1], _batch([1], 4.0, 0.5, 1, 0.60, outlier=[True])),
            ],
        ],
    )


def test_per_sample_traces_epoch_order(tmp_path):
    traces = per_sample_traces(_metrics(tmp_path), "Sample_loss")
    assert traces[0].tolist() == [1.0, 1.0, 1.0]
    assert traces[1].tolist() == [10.0, 7.0, 4.0]


def test_lt_iqr_ranks_volatile_sample_first(tmp_path):
    metrics = _metrics(tmp_path)
    scores = lt_iqr_scores(metrics)
    # flat trace -> zero spread; declining trace -> IQR of [4, 7, 10] = 3.0
    assert scores[0] == 0.0
    assert scores[1] == pytest.approx(3.0)
    assert lt_iqr_cohort(metrics, k=1) == [1]


def test_aum_scores(tmp_path):
    aum = aum_scores(_metrics(tmp_path))
    assert aum[0] == pytest.approx((2.0 + 2.5 + 3.0) / 3)
    assert aum[1] < aum[0]  # hard sample: lower mean margin


def test_forgetting_scores(tmp_path):
    forgetting = forgetting_scores(_metrics(tmp_path))
    assert forgetting[0] == 1  # correct -> incorrect between epochs 2 and 3
    assert forgetting[1] == 0  # only improves


def test_cartography_stats(tmp_path):
    stats = cartography_stats(_metrics(tmp_path))
    mean_prob, variability = stats[0]
    assert mean_prob == pytest.approx((0.90 + 0.92 + 0.80) / 3)
    assert variability >= 0.0
