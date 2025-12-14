from typing import Optional

import torch
from torch.utils.data import Dataset


class MajorityDataset(Dataset):
    """
    Synthetic dataset:
      - each sample is a binary vector x ∈ {0,1}^length
      - label is 1 if sum(x) > length / 2, else 0

    This is much easier than parity and linearly separable.
    """

    def __init__(self, num_samples: int, length: int, seed: Optional[int] = None):
        super().__init__()
        self.num_samples = num_samples
        self.length = length

        g = torch.Generator()
        if seed is not None:
            g.manual_seed(seed)

        # [N, length] of 0/1
        data = torch.randint(0, 2, (num_samples, length), generator=g)
        # majority label
        labels = (data.sum(dim=1) > (length // 2)).long()  # [N]

        self.data = data
        self.labels = labels

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        x = self.data[idx].float()   # [length]
        y = self.labels[idx]         # scalar {0,1}
        return x, y
