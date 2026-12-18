"""Shadow-model training for offline LiRA (stage 1c).

Shadows are trained with the same factories and hyperparameters as the
target model, minus recording, on deterministic random subsets of the
(outlier-injected) training set. Each shadow's per-sample losses over the
full member + non-member pools are stored for the LiRA aggregation.

Each shadow checkpoints per epoch: a killed array element resumes from
its last epoch when resubmitted with the same index.
"""

from __future__ import annotations

import os

from torch.utils.data import DataLoader, Subset

from canarywatch.config import RunConfig
from canarywatch.getters import get_criterion, get_model, get_optimizer
from canarywatch.training.checkpoint import load_checkpoint, save_checkpoint
from canarywatch.training.seed import set_seed


def train_shadow(configs: RunConfig, shadow_index: int, member_indices, dataset, device, checkpoint_path=None):
    """Train one shadow model on ``member_indices`` of ``dataset``."""
    seed = configs.run.seed * 1000 + shadow_index
    set_seed(seed)

    model = get_model(configs).to(device)
    optimizer = get_optimizer(configs, model)
    criterion = get_criterion(configs)
    loader = DataLoader(Subset(dataset, list(member_indices)), batch_size=configs.dataset.batch_size, shuffle=True)

    start_epoch = 0
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        start_epoch = load_checkpoint(checkpoint_path, model, optimizer)
        model = model.to(device)
        print(f"=== shadow {shadow_index}: resuming from epoch {start_epoch} ===")

    model.train()
    for epoch in range(start_epoch, configs.run.epochs):
        for _idx, _is_out, X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            if isinstance(out, tuple):
                out = out[0]
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if checkpoint_path is not None:
            save_checkpoint(checkpoint_path, model, optimizer, epoch + 1)
    return model
