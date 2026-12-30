import pandas as pd
from dataclasses import dataclass

@dataclass
class ModelConfig:
    dim: int = 4096
    n_layers: int = 32
    head_dim: int = 128
    hidden_dim: int = 14336
    n_heads: int = 32
    n_kv_heads: int = 8
    window_size: int = 4096
    context_len: int = 8192
    vocab_size: int = 32000