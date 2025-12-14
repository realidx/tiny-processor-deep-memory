from dataclasses import dataclass


@dataclass
class TPDMConfig:
    # input / model sizes
    input_dim: int = 80
    latent_dim: int = 16
    output_dim: int = 2
    memory_dim: int = 64

    # TRM-style recursion
    num_blocks: int = 3
    latent_steps: int = 4

    # Titans-specific
    memory_chunk_size: int = 16
    use_titans_memory: bool = True

    # MIRAS-style memory training
    miras_enabled: bool = True
    miras_loss_weight: float = 0.1   # λ for memory internal loss

    # training hyperparameters
    batch_size: int = 64
    num_epochs: int = 15
    lr: float = 1e-3

    # dataset sizes
    train_samples: int = 8000
    val_samples: int = 2000

    # task
    task: str = "index_copy"
