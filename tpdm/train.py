import torch
from torch import optim, nn
from torch.utils.data import DataLoader

from .config import TPDMConfig
from .models.tpdm_model import TinyProcessorDeepMemory
from .data.simple_parity import ParityDataset
from .data.majority import MajorityDataset
from .data.index_copy import IndexCopyDataset
from .data.maze_hard import MazeHardDataset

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
    elif cfg.task == "maze_hard":
        # Maze Hard provides fixed splits; use 'test' for validation.
        split_name = "train" if split == "train" else "val"
        return MazeHardDataset(cfg.maze_data_dir, split=split_name)
    else:
        raise ValueError(f"Unknown task: {cfg.task}")


def get_device():
    # macOS + Apple Silicon: use MPS if available
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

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

    is_maze = cfg.task == "maze_hard"
    if is_maze:
        maze_meta = train_ds.metadata
        input_dim = cfg.input_embed_dim  # per-token embedding dim
        output_seq_len = maze_meta.seq_len
        output_vocab_size = maze_meta.vocab_size
        output_dim = output_vocab_size
        puzzle_vocab_size = maze_meta.num_puzzle_identifiers
        pad_id = maze_meta.pad_id
        loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
        use_input_embedding = True
        use_2d_pos = cfg.use_2d_pos
        use_conv_encoder = cfg.use_conv_encoder
        grid_size = int(maze_meta.seq_len ** 0.5)
    else:
        input_dim = cfg.input_dim
        output_seq_len = None
        output_vocab_size = None
        output_dim = cfg.output_dim
        puzzle_vocab_size = None
        pad_id = None
        loss_fn = nn.CrossEntropyLoss()
        use_input_embedding = False
        use_2d_pos = False
        use_conv_encoder = False

    model = TinyProcessorDeepMemory(
        input_dim=input_dim,
        latent_dim=cfg.latent_dim,
        output_dim=output_dim,
        memory_dim=cfg.memory_dim,
        processor_hidden_dim=cfg.processor_hidden_dim,
        num_blocks=cfg.num_blocks,
        latent_steps=cfg.latent_steps,
        memory_chunk_size=cfg.memory_chunk_size,
        memory_backend="titans" if cfg.use_titans_memory else "linear",
        miras_enabled=cfg.miras_enabled,
        miras_mode=cfg.miras_mode,
        puzzle_vocab_size=puzzle_vocab_size,
        output_seq_len=output_seq_len,
        output_vocab_size=output_vocab_size,
        input_vocab_size=maze_meta.vocab_size if is_maze else None,
        input_pad_id=pad_id if is_maze else 0,
        input_embed_dim=cfg.input_embed_dim,
        input_seq_len=maze_meta.seq_len if is_maze else None,
        use_2d_pos=use_2d_pos,
        use_conv_encoder=use_conv_encoder,
        grid_height=grid_size if is_maze else None,
        grid_width=grid_size if is_maze else None,
    ).to(device)

    opt = optim.Adam(model.parameters(), lr=cfg.lr)

    for epoch in range(1, cfg.num_epochs + 1):
        # ---- train ----
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch in train_loader:
            if is_maze:
                x, y, puzzle_ids = batch
                puzzle_ids = puzzle_ids.to(device)
            else:
                x, y = batch
                puzzle_ids = None

            x = x.to(device)
            if not use_input_embedding:
                x = x.float()
            y = y.to(device)

            opt.zero_grad()

            if cfg.miras_enabled:
                y_pred, _, block_outputs, mem_loss_total = model(
                    x, return_all=True, return_mem_loss=True, puzzle_ids=puzzle_ids
                )
                final_logits = block_outputs[-1]
                ce_loss = (
                    loss_fn(final_logits.permute(0, 2, 1), y)
                    if is_maze
                    else loss_fn(final_logits, y)
                )
            else:
                y_pred, _ = model(x, puzzle_ids=puzzle_ids)
                final_logits = y_pred
                ce_loss = (
                    loss_fn(final_logits.permute(0, 2, 1), y)
                    if is_maze
                    else loss_fn(final_logits, y)
                )
                mem_loss_total = torch.zeros((), device=x.device)

            loss = ce_loss + cfg.miras_loss_weight * mem_loss_total

            loss.backward()
            if cfg.use_grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            opt.step()

            if is_maze:
                mask = y != pad_id
                batch_den = mask.sum().item()
                total_loss += loss.item() * batch_den
                preds = final_logits.argmax(dim=-1)
                total_correct += (preds[mask] == y[mask]).sum().item()
                total_samples += batch_den
            else:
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
            for batch in val_loader:
                if is_maze:
                    x, y, puzzle_ids = batch
                    puzzle_ids = puzzle_ids.to(device)
                else:
                    x, y = batch
                    puzzle_ids = None

                x = x.to(device)
                if not use_input_embedding:
                    x = x.float()
                y = y.to(device)

                y_pred, _, block_outputs = model(x, return_all=True, puzzle_ids=puzzle_ids)
                final_logits = block_outputs[-1]

                loss = (
                    loss_fn(final_logits.permute(0, 2, 1), y)
                    if is_maze
                    else loss_fn(final_logits, y)
                )

                if is_maze:
                    mask = y != pad_id
                    batch_den = mask.sum().item()
                    val_loss += loss.item() * batch_den
                    preds = final_logits.argmax(dim=-1)
                    val_correct += (preds[mask] == y[mask]).sum().item()
                    val_samples += batch_den
                else:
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




if __name__ == "__main__":
    train_tpdm()
