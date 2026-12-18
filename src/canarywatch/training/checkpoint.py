"""Atomic epoch checkpoints for resumable training jobs.

A checkpoint stores the model, optimizer and all RNG states (python,
numpy, torch, cuda), so a resumed run continues the exact training
trajectory — including the DataLoader shuffle stream. Saving is atomic
(``os.replace``): a job killed mid-save never leaves a corrupt
checkpoint behind.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def save_checkpoint(path, model, optimizer, epoch: int) -> None:
    state = {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    tmp = f"{path}.tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer=None) -> int:
    """Restore model/optimizer/RNG states; returns the stored epoch."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    if torch.cuda.is_available() and "cuda_rng" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return int(state["epoch"])
