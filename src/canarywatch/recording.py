"""Lightweight run recorder.

Replaces the former prov4ml integration: the pipeline only ever needed
per-batch metric logging during training and read-back for offline
analysis, so CanaryWatch records its own run documents.

Each run writes ``{save_dir}/run_XXXX/metrics.json``:

    {
      "experiment": "canarywatch",
      "started_at": "2026-12-18T15:00:00",
      "metrics": {
        "Loss":   [{"value": 2.31, "step": 0, "time": 1760000000.1}, ...],
        "Indices": [{"value": [4, 7, 2], "step": 0, "time": ...}, ...],
        ...
      },
      "artifacts": ["configs/c_mnist.yaml"]
    }

Values may be scalars or lists (per-batch sample indices, per-sample
losses). GPU metrics are collected opportunistically: CPU/RAM through
psutil, GPU power/utilization through pynvml when an NVIDIA device is
present. Only rank 0 records in distributed runs.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime

FLUSH_EVERY = 1000  # metric entries between incremental flushes


class Run:
    def __init__(self, directory: str, experiment_name: str, rank: int = 0):
        self.directory = directory
        self.experiment_name = experiment_name
        self.rank = rank
        self.started_at = datetime.now(UTC).isoformat()
        self.path = os.path.join(directory, "metrics.json")
        self.metrics: dict[str, list[dict]] = {}
        self.artifacts: list[str] = []
        self._pending = 0
        os.makedirs(directory, exist_ok=True)

    def flush(self) -> None:
        document = {
            "experiment": self.experiment_name,
            "started_at": self.started_at,
            "metrics": self.metrics,
            "artifacts": self.artifacts,
        }
        with open(self.path, "w") as f:
            json.dump(document, f)
        self._pending = 0

    @property
    def run_id(self) -> int | None:
        """Numeric id parsed from a ``run_XXXX`` directory name."""
        name = os.path.basename(os.path.normpath(self.directory))
        if name.startswith("run_"):
            try:
                return int(name[4:])
            except ValueError:
                pass
        return None


_RUN: Run | None = None


def start_run(
    experiment_name: str = "canarywatch", save_dir: str = "./cache/prov", rank: int = 0, resume_dir: str | None = None
) -> Run:
    """Start a recording session; returns the active :class:`Run`.

    Run directories are numbered ``run_0000``, ``run_0001``, ... so that
    the latest run can be discovered by counting directories. If
    ``resume_dir`` holds an existing ``metrics.json``, that run is
    continued instead (killed-job resume: previously flushed entries are
    kept and new entries append to the same document).
    """
    global _RUN
    if resume_dir is not None and os.path.exists(os.path.join(resume_dir, "metrics.json")):
        _RUN = Run(resume_dir, experiment_name, rank=rank)
        with open(_RUN.path) as f:
            document = json.load(f)
        _RUN.metrics = document.get("metrics", {})
        _RUN.artifacts = document.get("artifacts", [])
        _RUN._pending = 0
        n_entries = sum(len(v) for v in _RUN.metrics.values())
        print(f"=== recording: resuming {resume_dir} ({n_entries} entries on disk) ===")
        return _RUN

    os.makedirs(save_dir, exist_ok=True)
    existing = [d for d in os.listdir(save_dir) if d.startswith("run_")]
    directory = os.path.join(save_dir, f"run_{len(existing):04d}")
    _RUN = Run(directory, experiment_name, rank=rank)
    return _RUN


def _active_run() -> Run:
    if _RUN is None:
        raise RuntimeError("No active run: call recording.start_run() first")
    return _RUN


def log_metric(name: str, value, step: int = 0) -> None:
    run = _active_run()
    if run.rank != 0:
        return
    entry = {"value": value, "step": int(step), "time": time.time()}
    run.metrics.setdefault(name, []).append(entry)
    run._pending += 1
    if run._pending >= FLUSH_EVERY:
        run.flush()


def log_artifact(path: str) -> None:
    run = _active_run()
    if run.rank != 0:
        return
    run.artifacts.append(path)


def truncate_from(epoch: int) -> None:
    """Drop all metric entries with ``step >= epoch`` and flush.

    Used when training resumes from an epoch checkpoint: the interrupted
    epoch may have partially flushed entries that the resumed run will
    re-execute, so they are removed to keep the record consistent.
    """
    run = _active_run()
    if run.rank != 0:
        return
    for name in run.metrics:
        run.metrics[name] = [entry for entry in run.metrics[name] if entry["step"] < epoch]
    run.flush()


def log_system_metrics(step: int = 0) -> None:
    """Record CPU/RAM (psutil) and, when available, GPU power and
    utilization (pynvml, NVIDIA devices only)."""
    try:
        import psutil

        log_metric("cpu_usage", psutil.cpu_percent(), step=step)
        log_metric("memory_usage", psutil.virtual_memory().percent, step=step)
    except ImportError:
        pass

    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        log_metric("gpu_power_usage", pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, step=step)
        log_metric("gpu_usage", pynvml.nvmlDeviceGetUtilizationRates(handle).gpu, step=step)
    except Exception:
        pass


def end_run() -> None:
    global _RUN
    run = _active_run()
    run.flush()
    print(f"Recorded run to {run.path}")
    _RUN = None
