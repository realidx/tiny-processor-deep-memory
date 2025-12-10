from dataclasses import dataclass


@dataclass
class TPDMConfig:
    input_dim: int = 64      # e.g. puzzle encoding
    latent_dim: int = 32
    output_dim: int = 10     # e.g. logits for classification
    memory_dim: int = 64
    num_steps: int = 1
