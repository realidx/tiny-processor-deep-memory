import torch
from torch import optim, nn
from torch.utils.data import DataLoader

from .config import TPDMConfig
from .models.tpdm_model import TinyProcessorDeepMemory
from .data.simple_parity import ParityDataset
from .data.majority import MajorityDataset
from .data.index_copy import IndexCopyDataset

def make_dataset(cfg: TPDMConfig, split: str):
    """
    Return the appropriate dataset for the given task and split.
    split: "train" or "val"
    """
    assert split in {"train", "val"}
    seed = 0 if split == "train" else 1
    num = cfg.train_samples if split == "train" else cfg.val_samples

    if cfg.task == "parity":
        return ParityDataset(
            num_samples=num,
            length=cfg.input_dim,
            seed=seed,
        )
    elif cfg.task == "majority":
        return MajorityDataset(
            num_samples=num,
            length=cfg.input_dim,
            seed=seed,
        )
    elif cfg.task == "index_copy":
        return IndexCopyDataset(
            num_samples=num,
            total_length=cfg.input_dim,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown task: {cfg.task}")


def get_device():
    # macOS + Apple Silicon: use MPS if available
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def debug_run():
    cfg = TPDMConfig()
    device = get_device()
    print("Using device:", device)
    print("Task:", cfg.task)
    print("Titans memory:", cfg.use_titans_memory)

    model = TinyProcessorDeepMemory(
        input_dim=cfg.input_dim,
        latent_dim=cfg.latent_dim,
        output_dim=cfg.output_dim,
        memory_dim=cfg.memory_dim,
        num_blocks=cfg.num_blocks,
        latent_steps=cfg.latent_steps,
        memory_chunk_size=cfg.memory_chunk_size,
        memory_backend="titans" if cfg.use_titans_memory else "linear",
        miras_enabled=cfg.miras_enabled,
    ).to(device)

    x = torch.randn(8, cfg.input_dim, device=device)

    y_pred, z_next, block_outputs = model(x, return_all=True)

    print("y_pred shape:", y_pred.shape)
    print("z_next shape:", z_next.shape)
    print("num_blocks:", len(block_outputs))
    print("block[0] shape:", block_outputs[0].shape)

    target = torch.randint(0, cfg.output_dim, (8,), device=device)
    loss_fn = nn.CrossEntropyLoss()

    # deep supervision example
    losses = [loss_fn(b, target) for b in block_outputs]
    loss = sum(losses) / len(losses)

    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    opt.zero_grad()
    loss.backward()
    opt.step()

    print("Debug run OK, combined loss:", loss.item())

def train_tpdm():
    cfg = TPDMConfig()
    device = get_device()
    print("Using device:", device)
    print("Task:", cfg.task)
    print("Titans memory:", cfg.use_titans_memory)

    train_ds = make_dataset(cfg, split="train")
    val_ds = make_dataset(cfg, split="val")

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = TinyProcessorDeepMemory(
        input_dim=cfg.input_dim,
        latent_dim=cfg.latent_dim,
        output_dim=cfg.output_dim,
        memory_dim=cfg.memory_dim,
        num_blocks=cfg.num_blocks,
        latent_steps=cfg.latent_steps,
        memory_chunk_size=cfg.memory_chunk_size,
        memory_backend="titans" if cfg.use_titans_memory else "linear",
        miras_enabled=cfg.miras_enabled,
    ).to(device)

    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, cfg.num_epochs + 1):
        # ---- train ----
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad()

            if cfg.miras_enabled:
                y_pred, _, block_outputs, mem_loss_total = model(
                    x, return_all=True, return_mem_loss=True
                )
                # deep supervision loss on last block (or average if you prefer)
                final_logits = block_outputs[-1]
                ce_loss = loss_fn(final_logits, y)
            else:
                y_pred, _ = model(x)
                final_logits = y_pred
                ce_loss = loss_fn(final_logits, y)
                mem_loss_total = torch.zeros((), device=x.device)

            loss = ce_loss + cfg.miras_loss_weight * mem_loss_total

            loss.backward()
            opt.step()

            total_loss += loss.item() * x.size(0)
            preds = final_logits.argmax(dim=-1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)


        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        # ---- validation ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_samples = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                
                y_pred, _, block_outputs = model(x, return_all=True)
                final_logits = block_outputs[-1]
                

                loss = loss_fn(final_logits, y)

                val_loss += loss.item() * x.size(0)
                preds = final_logits.argmax(dim=-1)
                val_correct += (preds == y).sum().item()
                val_samples += x.size(0)

        val_loss /= val_samples
        val_acc = val_correct / val_samples

        print(
            f"[TPDM] Epoch {epoch:02d} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.3f}"
        )


class BaselineMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_parity_baseline():
    cfg = TPDMConfig()
    device = get_device()
    print("Using device (baseline):", device)

    train_ds = make_dataset(cfg, split="train")
    val_ds = make_dataset(cfg, split="val")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    model = BaselineMLP(input_dim=cfg.input_dim, output_dim=cfg.output_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=-1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_samples = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                logits = model(x)
                loss = loss_fn(logits, y)

                val_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == y).sum().item()
                val_samples += x.size(0)

        val_loss /= val_samples
        val_acc = val_correct / val_samples

        print(
            f"[Baseline] Epoch {epoch:02d} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.3f}"
        )


if __name__ == "__main__":
    debug_run()
    train_tpdm()
    train_parity_baseline()
