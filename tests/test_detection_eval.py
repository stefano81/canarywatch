from canarywatch.config import RunConfig
from canarywatch.experiments.detection_eval import detection_report, method_scores
from test_baselines import _metrics


def _configs(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "run:\n  epochs: 3\nmodel:\n  type: mlp\ndataset:\n  type: cifar10\ndetection:\n  metrics: [Loss, Step_time]\n"
    )
    return RunConfig(str(cfg))


def test_method_scores_present(tmp_path):
    scores = method_scores(_metrics(tmp_path), _configs(tmp_path))
    for name in ("canarywatch_counts", "lt_iqr", "mean_loss", "final_loss", "aum", "forgetting"):
        assert name in scores
        assert set(scores[name]) == {0, 1}


def test_detection_report_ranks_volatile_sample_first(tmp_path):
    report = detection_report(_metrics(tmp_path), _configs(tmp_path))
    assert report["n_outliers"] == 1
    assert report["k"] == 1
    # sample 1 (the canary) has the highest final loss and the widest IQR
    assert report["methods"]["final_loss"]["average_precision"] == 1.0
    assert report["methods"]["lt_iqr"]["average_precision"] == 1.0
    assert report["methods"]["final_loss"]["precision@1"] == 1.0
