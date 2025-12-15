import torch
from torch import nn
from typing import Optional


class _TinyBlock(nn.Module):
    """Transformer-style block with MHA + FFN (works for seq len 1 as well)."""

    def __init__(self, dim: int, num_heads: int = 4, expansion: int = 2, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        hidden = dim * expansion
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x


class TinyProcessor(nn.Module):
    """
    TRM-inspired tiny processor with nested H/L cycles.

    - Projects the external context and current latent into a shared hidden space.
    - Runs L-level blocks for several inner cycles with context injection.
    - Updates an H-level state from the refined L state.
    - Emits logits (y) from the H state and a new latent z_next for outer loops.
    """

    def __init__(
        self,
        context_dim: int,
        latent_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        L_layers: int = 2,
        H_cycles: int = 2,
        L_cycles: int = 2,
        dropout: float = 0.0,
        puzzle_vocab_size: Optional[int] = None,
        puzzle_emb_dim: int = 32,
        output_seq_len: Optional[int] = None,
        output_vocab_size: Optional[int] = None,
        num_heads: int = 4,
    ):
        super().__init__()

        hidden_dim = latent_dim if hidden_dim is None else hidden_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.H_cycles = H_cycles
        self.L_cycles = L_cycles
        self.output_seq_len = output_seq_len
        self.output_vocab_size = output_vocab_size
        self.num_heads = num_heads

        # Projections into hidden space
        self.context_proj = nn.Linear(context_dim, hidden_dim)
        self.latent_in_proj = nn.Linear(latent_dim, hidden_dim)
        self.h_init = nn.Parameter(torch.zeros(hidden_dim))
        self.l_init = nn.Parameter(torch.zeros(hidden_dim))

        # Optional puzzle embedding (per-instance identifier)
        self.puzzle_emb = (
            nn.Embedding(puzzle_vocab_size, puzzle_emb_dim)
            if puzzle_vocab_size is not None
            else None
        )
        self.puzzle_proj = (
            nn.Linear(puzzle_emb_dim, hidden_dim) if self.puzzle_emb is not None else None
        )

        # Cross-level injections
        self.l_input = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.h_input = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # L- and H-level reasoning blocks
        self.l_blocks = nn.ModuleList(
            [_TinyBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(L_layers)]
        )
        self.h_block = _TinyBlock(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.h_cross = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.h_norm = nn.LayerNorm(hidden_dim)

        # Heads back to outputs/latents
        self.head_y = nn.Linear(hidden_dim, output_dim)
        self.head_z = nn.Linear(hidden_dim, latent_dim)
        self.q_head = nn.Linear(hidden_dim, 2)  # halt / continue logits

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.trunc_normal_(self.h_init, std=0.02)
        nn.init.trunc_normal_(self.l_init, std=0.02)
        nn.init.trunc_normal_(self.head_y.weight, std=0.02)
        nn.init.zeros_(self.head_y.bias)
        nn.init.trunc_normal_(self.head_z.weight, std=0.02)
        nn.init.zeros_(self.head_z.bias)
        nn.init.zeros_(self.q_head.weight)
        nn.init.constant_(self.q_head.bias, -5.0)  # bias to prefer continue early on

    def _l_iteration(self, z_l: torch.Tensor, context: torch.Tensor, z_h: torch.Tensor) -> torch.Tensor:
        """
        Run L-level refinement with context injection. Broadcast H state if needed.
        """
        if z_h.size(1) != context.size(1):
            z_h = z_h.expand(-1, context.size(1), -1)
        l_in = self.l_input(torch.cat([context, z_h], dim=-1))
        z_l = z_l + l_in
        for block in self.l_blocks:
            z_l = block(z_l)
        return z_l

    def _h_iteration(self, z_h: torch.Tensor, z_l: torch.Tensor) -> torch.Tensor:
        """
        Update global H state by attending over token-level L states, then pooling.
        """
        attn_out, _ = self.h_cross(z_h, z_l, z_l, need_weights=False)
        z_h = self.h_norm(z_h + attn_out)

        z_l_global = z_l.mean(dim=1, keepdim=True)
        h_in = self.h_input(torch.cat([z_h, z_l_global], dim=-1))
        z_h = z_h + h_in
        z_h = self.h_block(z_h)
        return z_h

    def forward(self, x: torch.Tensor, z_local: torch.Tensor, *, puzzle_ids: Optional[torch.Tensor] = None, return_halt: bool = False):
        """
        x: [batch, input_dim] or [batch, seq_len, input_dim]
        z_local: [batch, latent_dim]
        puzzle_ids: optional [batch] int tensor indexing puzzle embeddings

        returns:
          y: [batch, seq_len, vocab] if seq_len provided, else [batch, output_dim]
          z_next: [batch, latent_dim]
          (optionally) q_logits: [batch, 2] if return_halt=True
        """
        batch = x.size(0)
        if x.dim() == 2:
            seq_len = 1
            context_tokens = self.context_proj(x).unsqueeze(1)  # [B,1,H]
        else:
            seq_len = x.size(1)
            context_tokens = self.context_proj(x)  # [B,L,H]

        if self.puzzle_emb is not None and puzzle_ids is not None:
            puzzle_vec = self.puzzle_proj(self.puzzle_emb(puzzle_ids))
            context_tokens = context_tokens + puzzle_vec.unsqueeze(1)

        # Initialize hierarchical states
        z_h = self.latent_in_proj(z_local).unsqueeze(1) + self.h_init.unsqueeze(0).unsqueeze(1)
        z_l = self.l_init.unsqueeze(0).unsqueeze(1).expand(batch, seq_len, -1)

        # Broadcast memory into hidden dim if available later
        mem_context = None

        # Nested H/L cycles (TRM-style: L cycles inside each H cycle)
        for _ in range(self.H_cycles):
            for _ in range(self.L_cycles):
                z_l = self._l_iteration(z_l, context_tokens, z_h)
            z_h = self._h_iteration(z_h, z_l)

        y = self.head_y(z_l)  # per-token outputs
        if seq_len == 1 and (self.output_seq_len is None or self.output_vocab_size is None):
            y = y.squeeze(1)

        # Collapse tokens for latent carry
        z_global = z_h.mean(dim=1)
        z_next = self.head_z(z_global)

        if return_halt:
            q_logits = self.q_head(z_global)
            return y, z_next, q_logits

        return y, z_next
