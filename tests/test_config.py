from canarywatch.config import RunConfig, get_outlier_percentage


def _write_cfg(path, extra=""):
    path.write_text(
        "run:\n  epochs: 3\nmodel:\n  type: mlp\ndataset:\n  type: mnist\n"
        f"  samples_per_class: 2000\n  classes: 10\n  outlier_number: 2\n{extra}"
    )


def test_outlier_percentage_derived_from_outlier_number(tmp_path):
    cfg = tmp_path / "c.yaml"
    _write_cfg(cfg)
    configs = RunConfig(str(cfg))
    assert get_outlier_percentage(configs) == 2 / 20000


def test_outlier_percentage_explicit(tmp_path):
    cfg = tmp_path / "c.yaml"
    _write_cfg(cfg, extra="  outlier_percentage: 0.05\n")
    configs = RunConfig(str(cfg))
    assert get_outlier_percentage(configs) == 0.05
