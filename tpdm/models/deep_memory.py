import torch
from torch import nn
from typing import Optional

from titans_pytorch import NeuralMemory


class DeepMemory(nn.Module):
    """
    DeepMemory with two possible backends:

      - 'linear': simple learned projection
      - 'titans': Titans NeuralMemory

    MIRAS-style integration:
      - read(query, target, return_loss=True) returns:
            mem_read, mem_loss
        where mem_loss = ||mem_read - target||^2 (if target is given)
      - This is an internal 'attentional bias' objective that trains
        the memory as an associative map (z -> z, by default).
    """

    def __init__(
        self,
        query_dim: int,
        memory_dim: int,
        chunk_size: int = 64,
        backend: str = "linear",        # 'linear' or 'titans'
    ):
        super().__init__()

        assert backend in {"linear", "titans"}
        self.query_dim = query_dim
        self.memory_dim = memory_dim
        self.chunk_size = chunk_size
        self.backend = backend
        self.memory_state = None

        # Project from latent space -> memory space
        if query_dim != memory_dim:
            self.query_proj = nn.Linear(query_dim, memory_dim)
        else:
            self.query_proj = nn.Identity()

        # linear backend: small MLP
        self.linear_head = nn.Sequential(
            nn.LayerNorm(memory_dim),
            nn.Linear(memory_dim, memory_dim),
            nn.ReLU(),
            nn.Linear(memory_dim, memory_dim),
        )

        # titans backend: use NeuralMemory as a deep map (stateless for now)
        if self.backend == "titans":
            self.neural_mem = NeuralMemory(
                dim=memory_dim,
                chunk_size=chunk_size,
            )
        else:
            self.neural_mem = None

    def reset_state(self):
        self.memory_state = None

    def _to_mem_tokens(self, query: torch.Tensor) -> torch.Tensor:
        q = self.query_proj(query)    # [B, memory_dim]
        return q.unsqueeze(1)         # [B, 1, memory_dim]

    def _compute_mem_output(self, query: torch.Tensor) -> torch.Tensor:
        """
        Shared: compute memory output given query, ignoring loss.
        """
        if self.backend == "linear":
            q = self.query_proj(query)     # [B, memory_dim]
            return self.linear_head(q)     # [B, memory_dim]

        # Titans backend
        seq = self._to_mem_tokens(query) # [B, 1, dim]
    
        if self.backend == "titans":
            # You need to modify the library call or check docs to pass state
            # Assuming typical RNN style: output, next_state = layer(input, prev_state)
            retrieved, next_state = self.neural_mem(seq, state=self.memory_state)
            self.memory_state = next_state
            return retrieved.squeeze(1)

    def read(
        self,
        query: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        return_loss: bool = False,
    ):
        """
        query:  [batch, query_dim]
        target: [batch, memory_dim] or None

        Returns:
          if return_loss:
            (mem_read, mem_loss) with mem_loss scalar tensor
          else:
            mem_read
        """
        mem_read = self._compute_mem_output(query)

        if not return_loss or target is None:
            return mem_read

        # MIRAS-style attentional bias: L2 regression mem_read -> target
        # mem_loss = mean over batch of squared norm
        diff = mem_read - target
        mem_loss = (diff ** 2).mean()

        return mem_read, mem_loss

    def update(self, query: torch.Tensor, target: torch.Tensor, learning_rate: float = 0.01):       
        """
        Placeholder for more complex write policies (e.g., use (query,y,z)
        instead of just z as key/value). For now, we rely on read()'s loss.
        """
        if self.backend == "linear":
            # 1. Recompute output to get the graph for this specific step
            # (We need gradients relative to *this* step's weights)
            pred = self._compute_mem_output(query)
            
            # 2. Calculate local loss
            loss = ((pred - target) ** 2).mean()
            
            # 3. Calculate gradients for the linear_head weights
            grads = torch.autograd.grad(loss, self.linear_head.parameters(), create_graph=True)
            
            # 4. Update weights manually (SGD step)
            # Note: This is computationally expensive; Titans uses 'momentum' to do this efficiently
            with torch.no_grad():
                for param, grad in zip(self.linear_head.parameters(), grads):
                    param.sub_(learning_rate * grad)
