import torch
from torch import nn

from .tiny_processor import TinyProcessor
from .deep_memory import DeepMemory


class TinyProcessorDeepMemory(nn.Module):
    """
    Tiny Processor, Deep Memory (TPDM).

    - TinyProcessor: small TRM-like reasoning core.
    - DeepMemory: MIRAS-style associative memory module (linear or Titans).

    Outer loop:  num_blocks      (deep recursion)
    Inner loop:  latent_steps    (latent refinement per block)
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        output_dim: int,
        memory_dim: int,
        num_blocks: int = 3,
        latent_steps: int = 4,
        memory_chunk_size: int = 16,
        memory_backend: str = "linear",    # 'linear' or 'titans'
        miras_enabled: bool = True,
    ):
        super().__init__()

        self.processor = TinyProcessor(
            context_dim=input_dim + memory_dim,
            latent_dim=latent_dim,
            output_dim=output_dim,
        )

        self.memory = DeepMemory(
            query_dim=latent_dim,
            memory_dim=memory_dim,
            chunk_size=memory_chunk_size,
            backend=memory_backend,
        )

        self.latent_dim = latent_dim
        self.num_blocks = num_blocks
        self.latent_steps = latent_steps
        self.miras_enabled = miras_enabled

    def forward(
        self,
        x: torch.Tensor,
        return_all: bool = False,
        return_mem_loss: bool = False,
    ):
        """
        x: [batch, input_dim]

        Returns:
          if return_all or return_mem_loss:
            y_final, z_final, block_outputs, mem_loss_total
          else:
            y_final, z_final
        """
        batch_size = x.size(0)
        device = x.device

        self.memory.reset_state()

        z_local = torch.zeros(batch_size, self.latent_dim, device=device)
        block_outputs = []
        y = torch.zeros(batch_size, self.processor.head_y.out_features, device=device)

        mem_loss_total = torch.zeros((), device=device)

        for block_idx in range(self.num_blocks):
            for step_idx in range(self.latent_steps):
                # key into memory with current latent
                query = z_local

                # READ from memory using the latent as query
                mem_read = self.memory.read(query)

                # REASON (Processor Step)
                processor_input = torch.cat([x, mem_read], dim=-1)
                y, z_next = self.processor(processor_input, z_local)

                if self.miras_enabled:
                    # encourage memory to map z_local -> z_next
                    target = self.memory.query_proj(z_next).detach()
                    self.memory.update(query, target)
                    _, step_loss = self.memory.read(query, target, return_loss=True)
                    mem_loss_total += step_loss

                z_local = z_next

            block_outputs.append(y)
            
        z_final = z_local
        y_final = y

        if return_mem_loss:
            return y_final, z_final, block_outputs, mem_loss_total
        if return_all:
            return y_final, z_final, block_outputs
        else:
            return y_final, z_final
