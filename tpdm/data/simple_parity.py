from typing import Optional

import torch
from torch.utils.data import Dataset


class ParityDataset(Dataset):
    """
    Synthetic dataset:
      - each sample is a binary vector x ∈ {0,1}^length
      - label is parity(x) = sum(x) mod 2

    This is a simple but non-trivial function over the whole input.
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
        labels = data.sum(dim=1) % 2  # [N]

        self.data = data
        self.labels = labels.long()

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        x = self.data[idx].float()   # [length]
        y = self.labels[idx]         # scalar {0,1}
        return x, y
