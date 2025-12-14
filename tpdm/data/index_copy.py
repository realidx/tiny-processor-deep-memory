from typing import Optional

import torch
from torch.utils.data import Dataset


class IndexCopyDataset(Dataset):
    """
    Synthetic dataset:

      - input length = 2 * K
        * first K bits: one-hot index (exactly one 1)
        * next K bits: data bits

      - label: data[index], where index is the position of the 1 in first half
    """

    def __init__(self, num_samples: int, total_length: int, seed: Optional[int] = None):
        super().__init__()
        assert total_length % 2 == 0, "total_length must be even"
        self.num_samples = num_samples
        self.total_length = total_length
        self.K = total_length // 2

        g = torch.Generator()
        if seed is not None:
            g.manual_seed(seed)

        # one-hot indices: [N, K]
        indices = torch.randint(0, self.K, (num_samples,), generator=g)
        one_hot = torch.zeros(num_samples, self.K, dtype=torch.float32)
        one_hot[torch.arange(num_samples), indices] = 1.0

        # data bits: [N, K]
        data_bits = torch.randint(0, 2, (num_samples, self.K), generator=g).float()

        # labels: data_bits[n, indices[n]]
        labels = data_bits[torch.arange(num_samples), indices].long()

        # concatenate: [N, 2K]
        inputs = torch.cat([one_hot, data_bits], dim=1)

        self.data = inputs
        self.labels = labels

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        x = self.data[idx]      # [2K]
        y = self.labels[idx]    # scalar {0,1}
        return x, y
