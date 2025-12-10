import torch
from torch import nn


class TinyProcessor(nn.Module):
    """
    Placeholder for the TRM-style tiny processor core.

    Later, this will either:
    - wrap the TinyRecursiveModels implementation, or
    - re-implement the essential TRM logic (latent recursion, deep recursion).

    For now, it just takes an input x and a small latent z_local and returns
    updated (y, z_local).
    """
    def __init__(self, input_dim: int, latent_dim: int, output_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        # toy tiny MLP, just to have a working forward pass
        self.net = nn.Sequential(
            nn.Linear(input_dim + latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.head_y = nn.Linear(128, output_dim)
        self.head_z = nn.Linear(128, latent_dim)

    def forward(self, x: torch.Tensor, z_local: torch.Tensor):
        """
        x: [batch, input_dim]
        z_local: [batch, latent_dim]

        returns:
          y: [batch, output_dim]
          z_next: [batch, latent_dim]
        """
        h = torch.cat([x, z_local], dim=-1)
        h = self.net(h)
        y = self.head_y(h)
        z_next = self.head_z(h)
        return y, z_next
