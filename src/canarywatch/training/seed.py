import random

import numpy as np
import torch


def set_seed(seed: int):
    """Seed python, numpy and torch RNGs for reproducible data injection,
    shuffling and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
