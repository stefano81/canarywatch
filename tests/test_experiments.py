import numpy as np
import pytest

from canarywatch import recording
from canarywatch.config import RunConfig
from canarywatch.experiments.attacks import (
    canary_exposure,
    lira_scores,
    roc_auc,
    shadow_member_mask,
    tpr_at_fpr,
)
from canarywatch.experiments.cohorts import cohort_tpr_table, flagged_cohort, naive_loss_cohort


def test_tpr_at_fpr_perfect_separation():
    thr, tpr = tpr_at_fpr([10.0, 11.0], [1.0, 2.0, 3.0], fpr=1 / 3)
    assert thr == pytest.approx(2.0)
    assert tpr == 1.0


def test_tpr_at_fpr_zero_fpr_uses_strictest_threshold():
    thr, tpr = tpr_at_fpr([5.0], [1.0, 2.0], fpr=0.0)
    assert thr == pytest.approx(2.0)  # max negative: nothing may exceed it
    assert tpr == 1.0  # 5 > 2


def test_tpr_at_fpr_overlap():
    # fpr=1/3 over 3 negatives allows one above the threshold -> thr=2.0
    thr, tpr = tpr_at_fpr([1.5, 2.5], [1.0, 2.0, 3.0], fpr=1 / 3)
    assert thr == pytest.approx(2.0)
    assert tpr == 0.5  # only 2.5 exceeds the threshold


def test_roc_auc():
    assert roc_auc([2.0, 3.0], [1.0, 0.5]) == 1.0
    assert roc_auc([1.0, 0.5], [2.0, 3.0]) == 0.0


def test_canary_exposure_z_scores():
    nonmember = np.array([6.0, 8.0, 10.0])
    exposure = canary_exposure([12.0, 8.0], nonmember)
    expected = (np.array([12.0, 8.0]) - nonmember.mean()) / nonmember.std()
    assert np.allclose(exposure, expected)
    assert exposure[0] > exposure[1]  # higher loss = more memorized


def test_lira_scores_member_more_likely():
    rng = np.random.default_rng(0)
    n_shadows, n_samples = 8, 4
    shadow = rng.normal(5.0, 0.1, (n_shadows, n_samples))
    mask = rng.random((n_shadows, n_samples)) < 0.5

    target = np.array([5.0, 1.0])  # sample 1 memorized (loss far below OUT)
    scores = lira_scores(target, shadow[:, :2], mask[:, :2])
    assert scores[1] > scores[0]  # memorized sample scores as more member-like


def test_shadow_member_mask_shapes_and_fraction():
    mask = shadow_member_mask(100, 10, 0.5, seed=42)
    assert mask.shape == (10, 100)
    assert all(0.45 < row.mean() < 0.55 for row in mask)
    # deterministic
    assert (mask == shadow_member_mask(100, 10, 0.5, seed=42)).all()


def _write_cfg(path):
    path.write_text(
        "run:\n  epochs: 3\nmodel:\n  type: mlp\ndataset:\n  type: cifar10\n"
        "detection:\n  metrics: [Loss, Step_time]\n"
        "identification:\n  {}\n"
    )


def _record_synthetic_run(save_dir):
    """3 epochs x 3 batches over 5 samples; the last batch of each epoch
    carries canary 1 and has an anomalous (high) loss, so WLF flags it."""
    recording.start_run(experiment_name="test", save_dir=str(save_dir))
    for e in range(3):
        for idx, out, loss in [
            ([0, 2], [False, False], 1.0),
            ([3, 4], [False, False], 1.0),
            ([4, 1], [False, True], 10.0),  # canary batch: high loss
        ]:
            recording.log_metric("Loss", loss, step=e)
            recording.log_metric("Step_time", 0.5 + 0.01 * (loss % 2), step=e)
            recording.log_metric("Indices", idx, step=e)
            recording.log_metric("Outlier", out, step=e)
            recording.log_metric("Sample_loss", [float(loss)] * len(idx), step=e)
    recording.end_run()
    return save_dir / "run_0000" / "metrics.json"


def test_flagged_cohort_and_naive_cohort(tmp_path):
    cfg = tmp_path / "c.yaml"
    _write_cfg(cfg)
    configs = RunConfig(str(cfg))

    metrics_path = _record_synthetic_run(tmp_path / "prov")

    flagged, anomaly, sample_gt = flagged_cohort(metrics_path, configs, alpha=0.5)
    assert sample_gt == [0, 1, 0, 0, 0]
    # the canary (1) recurs in flagged batches; batch-mate 4 recurs too
    assert 1 in flagged
    assert anomaly[1] >= 2

    naive, final = naive_loss_cohort(metrics_path, k=2)
    assert naive[0] in {1, 4}  # highest final-epoch losses


def test_cohort_tpr_table(tmp_path):
    scores = np.array([5.0, 4.0, 1.0, 1.0])
    neg = np.array([1.0, 1.0, 1.0])
    table = cohort_tpr_table({"a": [0, 1], "b": [2, 3]}, scores, neg, [0.0])
    assert table["a"]["n"] == 2
    assert table["a"]["tpr@0"] == 1.0
    assert table["b"]["tpr@0"] == 0.0
