import torch
from torch import nn


class DeepMemory(nn.Module):
    """
    Placeholder for Titans-style deep memory.

    Later, this will wrap a Titans LMM block. For now, we just implement a
    dumb 'memory' that echoes a learned transformation of the query.

    Interface:
      - read(query) -> memory_readout
      - update(...): no-op for now (we'll plug Titans here).
    """
    def __init__(self, query_dim: int, memory_dim: int):
        super().__init__()
        self.query_to_mem = nn.Linear(query_dim, memory_dim)

    def read(self, query: torch.Tensor) -> torch.Tensor:
        """
        query: [batch, query_dim]
        returns: [batch, memory_dim]
        """
        return self.query_to_mem(query)

    def update(self, *args, **kwargs):
        # TODO: plug Titans memory update here
        pass
