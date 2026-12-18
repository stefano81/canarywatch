import json

from canarywatch import recording
from canarywatch.reader import get_metric, get_metrics


def test_recording_roundtrip(tmp_path):
    save_dir = tmp_path / "prov"
    recording.start_run(experiment_name="test", save_dir=str(save_dir))
    recording.log_metric("Loss", 2.5, step=0)
    recording.log_metric("Loss", 1.5, step=1)
    recording.log_metric("Indices", [4, 7], step=0)
    recording.log_artifact("configs/c_mnist.yaml")
    recording.end_run()

    run_dir = save_dir / "run_0000"
    assert (run_dir / "metrics.json").exists()
    with open(run_dir / "metrics.json") as f:
        data = json.load(f)

    assert data["experiment"] == "test"
    assert data["artifacts"] == ["configs/c_mnist.yaml"]
    assert get_metrics(data) == ["Loss", "Indices"]

    loss = get_metric(data, "Loss")
    assert list(loss["value"]) == [2.5, 1.5]
    assert list(loss["epoch"]) == [0, 1]

    indices = get_metric(data, "Indices")
    assert indices["value"].iloc[0] == [4, 7]


def test_runs_are_numbered_sequentially(tmp_path):
    save_dir = tmp_path / "prov"
    for _ in range(2):
        recording.start_run(save_dir=str(save_dir))
        recording.log_metric("Loss", 1.0, step=0)
        recording.end_run()

    assert (save_dir / "run_0000" / "metrics.json").exists()
    assert (save_dir / "run_0001" / "metrics.json").exists()


def test_unknown_metric_returns_empty_frame(tmp_path):
    save_dir = tmp_path / "prov"
    recording.start_run(save_dir=str(save_dir))
    recording.log_metric("Loss", 1.0, step=0)
    recording.end_run()

    with open(save_dir / "run_0000" / "metrics.json") as f:
        data = json.load(f)

    missing = get_metric(data, "DoesNotExist")
    assert len(missing) == 0
