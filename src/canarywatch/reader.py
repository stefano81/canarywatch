"""Read-back for run documents produced by :mod:`canarywatch.recording`.

``get_metric`` returns a pandas DataFrame with the columns the detection
and identification stages expect: ``value``, ``epoch`` (the recorded
step) and ``time``, sorted by recoding time.
"""

from __future__ import annotations

import pandas as pd


def get_metrics(data: dict) -> list[str]:
    """Names of all metrics recorded in a run document."""
    return list(data.get("metrics", {}).keys())


def get_metric(data: dict, metric: str, start_at: int = 0, sort_by: str = "time") -> pd.DataFrame:
    """Return one metric of a run document as a DataFrame with columns
    ``value``, ``epoch`` and ``time``."""
    entries = data.get("metrics", {}).get(metric, [])
    df = pd.DataFrame(entries, columns=["value", "step", "time"])
    df = df.rename(columns={"step": "epoch"})
    df = df.iloc[start_at:]
    if not df.empty:
        df = df.sort_values(by=sort_by)
    return df.reset_index(drop=True)
