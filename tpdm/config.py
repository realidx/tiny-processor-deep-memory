from dataclasses import dataclass


@dataclass
class TPDMConfig:
    # input / model sizes
    input_dim: int = 80
    latent_dim: int = 16
    output_dim: int = 2
    memory_dim: int = 32
    processor_hidden_dim: int = 128

    # TRM-style recursion
    num_blocks: int = 2
    latent_steps: int = 2

    # Titans-specific
    memory_chunk_size: int = 16
    use_titans_memory: bool = True

    # MIRAS-style memory training
    miras_enabled: bool = True
    miras_mode: str = "episodic"  # 'episodic' or 'predictive'
    miras_loss_weight: float = 0.0   # λ for memory internal loss

    # training hyperparameters
    batch_size: int = 4
    num_epochs: int = 15
    lr: float = 1e-4
    use_grad_clip: bool = True
    grad_clip_norm: float = 0.5

    # maze dataset
    maze_data_dir: str = "data/maze-30x30-hard-1k"
    input_embed_dim: int = 64  # used for token-embedded inputs (e.g., maze)
    use_2d_pos: bool = True
    use_conv_encoder: bool = True

    # dataset sizes
    train_samples: int = 8000
    val_samples: int = 2000

    # task
    task: str = "maze_hard"
