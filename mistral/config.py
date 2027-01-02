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
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    def __post_init__(self):
        if(self.n_heads*self.head_dim!=self.dim):
            raise ValueError("The model dimension must equal the number of attention heads multiplied by the head dimension.")
        if(self.n_heads%self.n_kv_heads!=0):
            raise ValueError("The number of attention heads must be evenly divisible by the number of key/value heads.")