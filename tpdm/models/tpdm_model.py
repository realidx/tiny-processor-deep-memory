import torch
from torch import nn

from .tiny_processor import TinyProcessor
from .deep_memory import DeepMemory


class TinyProcessorDeepMemory(nn.Module):
    """
    Tiny Processor, Deep Memory (TPDM) skeleton.

    - TinyProcessor: small TRM-like reasoning core.
    - DeepMemory: Titans-style neural memory (to be replaced with Titans).

    This class will eventually implement the recursive reasoning loop that
    reads/writes to memory. For now it just runs a single step.
    """
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        output_dim: int,
        memory_dim: int,
        num_steps: int = 1,
    ):
        super().__init__()
        self.processor = TinyProcessor(input_dim + memory_dim, latent_dim, output_dim)
        self.memory = DeepMemory(query_dim=latent_dim, memory_dim=memory_dim)
        self.latent_dim = latent_dim
        self.num_steps = num_steps

    def forward(self, x: torch.Tensor):
        """
        x: [batch, input_dim]

        For now:
          - initialize z_local to zeros
          - use z_local as query to memory
          - read memory
          - run processor once
        """
        batch_size = x.size(0)
        device = x.device

        z_local = torch.zeros(batch_size, self.latent_dim, device=device)

        # simple 1-step reasoning for now
        query = z_local
        mem_read = self.memory.read(query)
        processor_input = torch.cat([x, mem_read], dim=-1)

        y, z_next = self.processor(processor_input, z_local)

        return y, z_next
