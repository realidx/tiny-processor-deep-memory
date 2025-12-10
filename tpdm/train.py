import torch
from torch import optim, nn

from .config import TPDMConfig
from .models.tpdm_model import TinyProcessorDeepMemory


def debug_run():
    cfg = TPDMConfig()
    model = TinyProcessorDeepMemory(
        input_dim=cfg.input_dim,
        latent_dim=cfg.latent_dim,
        output_dim=cfg.output_dim,
        memory_dim=cfg.memory_dim,
        num_steps=cfg.num_steps,
    )

    x = torch.randn(8, cfg.input_dim)
    y_pred, z_next = model(x)

    print("y_pred shape:", y_pred.shape)
    print("z_next shape:", z_next.shape)

    # tiny loss just to check backward works
    target = torch.randint(0, cfg.output_dim, (8,))
    loss = nn.CrossEntropyLoss()(y_pred, target)

    opt = optim.Adam(model.parameters(), lr=1e-3)
    opt.zero_grad()
    loss.backward()
    opt.step()

    print("Debug run OK, loss:", loss.item())


if __name__ == "__main__":
    debug_run()
