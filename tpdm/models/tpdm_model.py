import torch
from torch import nn
from typing import Optional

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
        processor_hidden_dim: Optional[int] = None,
        num_blocks: int = 3,
        latent_steps: int = 4,
        memory_chunk_size: int = 16,
        memory_backend: str = "linear",    # 'linear' or 'titans'
        miras_enabled: bool = True,
        puzzle_vocab_size: int = None,
        puzzle_emb_dim: int = 32,
        output_seq_len: int = None,
        output_vocab_size: int = None,
        input_vocab_size: int = None,
        input_pad_id: int = 0,
        input_embed_dim: int = 64,
        input_seq_len: int = None,
        use_positional_encoding: bool = True,
        miras_mode: str = "episodic",
        use_2d_pos: bool = False,
        use_conv_encoder: bool = False,
        grid_height: Optional[int] = None,
        grid_width: Optional[int] = None,
    ):
        super().__init__()

        self.use_input_embedding = input_vocab_size is not None
        self.input_seq_len = input_seq_len

        if self.use_input_embedding:
            assert input_seq_len is not None, "input_seq_len is required when using input embeddings"
            self.token_embed = nn.Embedding(input_vocab_size, input_embed_dim, padding_idx=input_pad_id)
            self.pos_embed = nn.Parameter(torch.zeros(1, input_seq_len, input_embed_dim)) if use_positional_encoding else None
            base_context_dim = input_embed_dim
        else:
            self.token_embed = None
            self.pos_embed = None
            base_context_dim = input_dim

        context_dim = base_context_dim + memory_dim

        self.processor = TinyProcessor(
            context_dim=context_dim,
            latent_dim=latent_dim,
            output_dim=output_dim,
            hidden_dim=processor_hidden_dim,
            puzzle_vocab_size=puzzle_vocab_size,
            puzzle_emb_dim=puzzle_emb_dim,
            output_seq_len=output_seq_len,
            output_vocab_size=output_vocab_size,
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
        self.context_dim = context_dim
        self.miras_mode = miras_mode

        # Project episodic targets into memory space
        episodic_in_dim = base_context_dim + output_dim
        self.episodic_proj = nn.Linear(episodic_in_dim, memory_dim)

        # 2D positional and conv encoder options (for grid tasks)
        self.use_2d_pos = use_2d_pos and (grid_height is not None and grid_width is not None)
        self.use_conv_encoder = use_conv_encoder and self.use_input_embedding and self.use_2d_pos
        self.grid_height = grid_height
        self.grid_width = grid_width
        if self.use_2d_pos:
            self.row_embed = nn.Parameter(torch.zeros(1, grid_height, 1, input_embed_dim))
            self.col_embed = nn.Parameter(torch.zeros(1, 1, grid_width, input_embed_dim))
        else:
            self.row_embed = None
            self.col_embed = None
        if self.use_conv_encoder:
            self.conv_encoder = nn.Sequential(
                nn.Conv2d(input_embed_dim, input_embed_dim, kernel_size=3, padding=1, groups=1),
                nn.GELU(),
                nn.Conv2d(input_embed_dim, input_embed_dim, kernel_size=3, padding=1, groups=1),
            )
        else:
            self.conv_encoder = None

    def forward(
        self,
        x: torch.Tensor,
        return_all: bool = False,
        return_mem_loss: bool = False,
        puzzle_ids: Optional[torch.Tensor] = None,
        return_halt: bool = False,
    ):
        """
        x: [batch, input_dim]
        puzzle_ids: optional [batch] tensor indexing puzzle embeddings

        Returns:
          if return_all or return_mem_loss:
            y_final, z_final, block_outputs, mem_loss_total
            (+ q_logits if return_halt)
          else:
            y_final, z_final (+ q_logits if return_halt)
        """
        batch_size = x.size(0)
        device = x.device

        self.memory.reset_state()

        z_local = torch.zeros(batch_size, self.latent_dim, device=device)
        block_outputs = []
        y = None

        mem_loss_total = torch.zeros((), device=device)
        q_logits = None

        if self.use_input_embedding:
            emb = self.token_embed(x.long())
            if self.pos_embed is not None:
                emb = emb + self.pos_embed
            if self.use_2d_pos and self.grid_height and self.grid_width:
                B, L, D = emb.shape
                if L != self.grid_height * self.grid_width:
                    raise ValueError(f"grid dims ({self.grid_height}x{self.grid_width}) must match seq len {L}")
                emb2d = emb.view(B, self.grid_height, self.grid_width, D)
                emb2d = emb2d + self.row_embed + self.col_embed
                if self.conv_encoder is not None:
                    emb2d = self.conv_encoder(emb2d.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                x_ctx = emb2d.view(B, L, D)
            else:
                x_ctx = emb  # [B, L, D]
        else:
            x_ctx = x

        for block_idx in range(self.num_blocks):
            for step_idx in range(self.latent_steps):
                # key into memory with current latent
                query = z_local

                # READ from memory using the latent as query
                mem_read = self.memory.read(query)

                # REASON (Processor Step)
                if mem_read.dim() == 2 and x_ctx.dim() == 3:
                    mem_tokens = mem_read.unsqueeze(1).expand(-1, x_ctx.size(1), -1)
                else:
                    mem_tokens = mem_read
                processor_input = torch.cat([x_ctx, mem_tokens], dim=-1)
                if return_halt:
                    y, z_next, q_logits = self.processor(
                        processor_input, z_local, puzzle_ids=puzzle_ids, return_halt=True
                    )
                else:
                    y, z_next = self.processor(processor_input, z_local, puzzle_ids=puzzle_ids)

                if self.miras_enabled:
                    if self.miras_mode == "episodic":
                        if x_ctx.dim() == 3 and y.dim() == 3:
                            grounded = torch.cat([x_ctx.detach(), y.detach()], dim=-1).mean(dim=1)
                        else:
                            grounded = torch.cat([x_ctx.detach(), y.detach()], dim=-1)
                        target = self.episodic_proj(grounded)
                    else:
                        target = z_next
                    step_loss = self.memory.loss(mem_read, target)
                    mem_loss_total += step_loss

                z_local = z_next

            block_outputs.append(y)
            
        z_final = z_local
        y_final = y

        if return_mem_loss:
            if return_halt:
                return y_final, z_final, block_outputs, mem_loss_total, q_logits
            return y_final, z_final, block_outputs, mem_loss_total
        if return_all:
            if return_halt:
                return y_final, z_final, block_outputs, q_logits
            return y_final, z_final, block_outputs
        else:
            if return_halt:
                return y_final, z_final, q_logits
            return y_final, z_final
