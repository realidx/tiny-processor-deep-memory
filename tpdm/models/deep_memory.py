import torch
from torch import nn
from typing import Optional, Tuple

try:
    from titans_pytorch import NeuralMemory
except ImportError:  # pragma: no cover - optional dependency
    NeuralMemory = None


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
        detach_target: bool = True,
    ):
        super().__init__()

        assert backend in {"linear", "titans"}
        self.query_dim = query_dim
        self.memory_dim = memory_dim
        self.chunk_size = chunk_size
        self.backend = backend
        self.memory_state = None
        self.detach_target = detach_target

        # Project from latent space -> memory space
        self.query_proj = nn.Linear(query_dim, memory_dim) if query_dim != memory_dim else nn.Identity()
        self.value_proj = nn.Linear(query_dim, memory_dim) if query_dim != memory_dim else nn.Identity()

        # linear backend: small MLP
        self.linear_head = nn.Sequential(
            nn.LayerNorm(memory_dim),
            nn.Linear(memory_dim, memory_dim),
            nn.ReLU(),
            nn.Linear(memory_dim, memory_dim),
        )

        # titans backend: use NeuralMemory as a deep map (stateless for now)
        if self.backend == "titans":
            if NeuralMemory is None:
                raise ImportError("titans_pytorch not installed; install titans-pytorch to use Titans backend.")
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

    def _titans_forward(self, query: torch.Tensor, update_state: bool) -> torch.Tensor:
        """
        Call Titans NeuralMemory. The library returns (out, state) tuple; be robust if that changes.
        """
        seq = self._to_mem_tokens(query)  # [B, 1, dim]
        try:
            out = self.neural_mem(seq, state=self.memory_state)
        except TypeError:
            out = self.neural_mem(seq)
        except Exception:
            # Fallback: if the signature differs, re-raise for visibility.
            raise

        if isinstance(out, tuple):
            retrieved = out[0]
            next_state = out[1] if len(out) > 1 else None
        else:
            retrieved = out
            next_state = None

        if update_state:
            self.memory_state = next_state

        return retrieved.squeeze(1)

    def _compute_mem_output(self, query: torch.Tensor, update_state: bool) -> torch.Tensor:
        """
        Shared: compute memory output given query, ignoring loss.
        """
        if self.backend == "linear":
            q = self.query_proj(query)     # [B, memory_dim]
            return self.linear_head(q)     # [B, memory_dim]

        # Titans backend
        return self._titans_forward(query, update_state=update_state)

    def read(
        self,
        query: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        return_loss: bool = False,
        update_state: bool = True,
        detach_target: Optional[bool] = None,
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
        mem_read = self._compute_mem_output(query, update_state=update_state)

        if not return_loss or target is None:
            return mem_read

        return self._compute_loss(mem_read, target, detach_target)

    def _compute_loss(self, mem_read: torch.Tensor, target: torch.Tensor, detach_target: Optional[bool]) -> Tuple[torch.Tensor, torch.Tensor]:
        use_detach = self.detach_target if detach_target is None else detach_target

        if target.shape[-1] == self.memory_dim:
            tgt = target
        else:
            tgt = self.value_proj(target)
        if use_detach:
            tgt = tgt.detach()

        # MIRAS-style attentional bias: L2 regression mem_read -> target
        diff = mem_read - tgt
        mem_loss = (diff ** 2).mean()
        return mem_read, mem_loss

    def loss(self, mem_read: torch.Tensor, target: torch.Tensor, detach_target: Optional[bool] = None) -> torch.Tensor:
        """
        Compute MIRAS-style loss given a precomputed memory read and a target.
        """
        _, mem_loss = self._compute_loss(mem_read, target, detach_target)
        return mem_loss

    def update(
        self,
        query: torch.Tensor,
        target: torch.Tensor,
        detach_target: Optional[bool] = None,
        update_state: bool = False,
    ):
        """
        Convenience wrapper that mirrors the legacy API: compute mem_read + loss.
        Optimizers should handle the actual parameter update.
        """
        mem_read = self._compute_mem_output(query, update_state=update_state)
        return self._compute_loss(mem_read, target, detach_target)
