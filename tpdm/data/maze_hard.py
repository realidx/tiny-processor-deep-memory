import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class MazeHardMetadata:
    seq_len: int
    vocab_size: int
    pad_id: int
    num_puzzle_identifiers: int


class MazeHardDataset(Dataset):
    """
    Loader for Maze Hard (30x30) dataset produced by
    external/TinyRecursiveModels/dataset/build_maze_dataset.py

    Expects preprocessed files:
      <root>/<split>/dataset.json
      <root>/<split>/all__inputs.npy
      <root>/<split>/all__labels.npy
      <root>/<split>/all__puzzle_identifiers.npy
    """

    def __init__(self, root: str, split: str = "train"):
        super().__init__()
        split = "test" if split == "val" else split
        self.root = Path(root)
        self.split = split
        split_dir = self.root / split

        with open(split_dir / "dataset.json", "r") as f:
            meta = json.load(f)

        self.metadata = MazeHardMetadata(
            seq_len=meta["seq_len"],
            vocab_size=meta["vocab_size"],
            pad_id=meta.get("pad_id", 0),
            num_puzzle_identifiers=meta.get("num_puzzle_identifiers", 1),
        )

        self.inputs = np.load(split_dir / "all__inputs.npy")
        self.labels = np.load(split_dir / "all__labels.npy")
        self.puzzle_ids = np.load(split_dir / "all__puzzle_identifiers.npy")

        assert len(self.inputs) == len(self.labels) == len(self.puzzle_ids)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(self.inputs[idx]).long()
        y = torch.from_numpy(self.labels[idx]).long()
        pid = torch.tensor(self.puzzle_ids[idx], dtype=torch.long)
        return x, y, pid
