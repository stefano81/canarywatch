"""Shadow-model training for offline LiRA (stage 1c).

Shadows are trained with the same factories and hyperparameters as the
target model, minus recording, on deterministic random subsets of the
(outlier-injected) training set. Each shadow's per-sample losses over the
full member + non-member pools are stored for the LiRA aggregation.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset

from canarywatch.config import RunConfig
from canarywatch.getters import get_criterion, get_model, get_optimizer


def train_shadow(configs: RunConfig, shadow_index: int, member_indices, dataset, device):
    """Train one shadow model on ``member_indices`` of ``dataset``."""
    seed = configs.run.seed * 1000 + shadow_index
    torch.manual_seed(seed)

    model = get_model(configs).to(device)
    optimizer = get_optimizer(configs, model)
    criterion = get_criterion(configs)
    loader = DataLoader(Subset(dataset, list(member_indices)), batch_size=configs.dataset.batch_size, shuffle=True)

    model.train()
    for _epoch in range(configs.run.epochs):
        for _idx, _is_out, X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            if isinstance(out, tuple):
                out = out[0]
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model
