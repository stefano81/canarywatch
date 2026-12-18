"""Full CIFAR-10 wrapper with canary or inversion outlier injection.

Canaries are the security-framing outlier type (experiment plan E2): each
canary is a uniform-random pixel image with a random label, appended at
the END of the training set. They are drawn from a dedicated
``torch.Generator`` seeded by the injection seed, which is independent of
the training seed, so cohorts are identical across seeds (E6).

Modes:
- ``canary``: append ``canary_count`` random-pixel canaries (security arm);
- ``invert``: pixel-invert + relabel the first ``outlier_number`` samples
  (legacy behaviour, data-quality arm);
- ``none``: clean set (calibration / non-member evaluation).
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class CIFAR10DatasetWrapper(Dataset):
    def __init__(
        self,
        dataset,
        classes=10,
        outlier_mode="none",
        outlier_number=10,
        canary_count=200,
        max_samples=None,
        seed=1337,
    ):
        super().__init__()
        self.classes = classes
        self.outlier_mode = outlier_mode

        self.X = [s for s, _ in dataset]
        self.y = [label for _, label in dataset]
        if max_samples is not None:
            self.X = self.X[:max_samples]
            self.y = self.y[:max_samples]

        n_clean = len(self.X)
        self.canary_indices = []

        if outlier_mode == "canary":
            generator = torch.Generator().manual_seed(int(seed))
            for _ in range(canary_count):
                canary = torch.randint(0, 256, (3, 32, 32), generator=generator, dtype=torch.uint8)
                label = int(torch.randint(0, classes, (1,), generator=generator))
                self.canary_indices.append(len(self.X))
                self.X.append(canary)
                self.y.append(label)
            self.is_outlier = [i >= n_clean for i in range(len(self.X))]
        elif outlier_mode == "invert":
            for i in range(min(outlier_number, n_clean)):
                self.X[i] = 255 - self.X[i]
                self.y[i] = (self.y[i] + 1) % classes
            self.canary_indices = list(range(min(outlier_number, n_clean)))
            self.is_outlier = [i < outlier_number for i in range(len(self.X))]
        elif outlier_mode == "none":
            self.is_outlier = [False] * n_clean
        else:
            raise ValueError(f"unknown outlier_mode: {outlier_mode}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        s, label = self.X[index], self.y[index]
        return index, self.is_outlier[index], s / 255, F.one_hot(torch.tensor(label), num_classes=self.classes).float()
