import json

import torch
from torch import nn

from canarywatch import recording
from canarywatch.training.checkpoint import load_checkpoint, save_checkpoint


def test_recorder_resume_appends_to_same_run(tmp_path):
    save_dir = tmp_path / "prov"
    recording.start_run(save_dir=str(save_dir))
    recording.log_metric("Loss", 1.0, step=0)
    recording.end_run()

    run = recording.start_run(save_dir=str(save_dir), resume_dir=str(save_dir / "run_0000"))
    assert run.run_id == 0
    recording.log_metric("Loss", 2.0, step=1)
    recording.end_run()

    with open(save_dir / "run_0000" / "metrics.json") as f:
        data = json.load(f)
    assert [e["value"] for e in data["metrics"]["Loss"]] == [1.0, 2.0]
    # the resumed session appended to the same run; no run_0001 was created
    assert not (save_dir / "run_0001").exists()


def test_recorder_truncate_from_drops_epoch_and_later(tmp_path):
    save_dir = tmp_path / "prov"
    recording.start_run(save_dir=str(save_dir))
    for step in range(4):
        recording.log_metric("Loss", float(step), step=step)
    recording.truncate_from(2)
    recording.end_run()

    with open(save_dir / "run_0000" / "metrics.json") as f:
        data = json.load(f)
    assert [e["step"] for e in data["metrics"]["Loss"]] == [0, 1]


def test_checkpoint_round_trip_restores_everything(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    loss = nn.functional.mse_loss(model(torch.randn(8, 4)), torch.randn(8, 2))
    loss.backward()
    optimizer.step()
    weights_before = model.weight.detach().clone()

    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, optimizer, epoch=3)

    with torch.no_grad():
        model.weight.add_(1.0)  # perturb

    epoch = load_checkpoint(path, model, optimizer)
    assert epoch == 3
    assert torch.allclose(model.weight.detach(), weights_before)
    # atomic save: no .tmp leftover
    assert not (tmp_path / "ckpt.pt.tmp").exists()
