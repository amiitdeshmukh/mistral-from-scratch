from mistral.config import ModelConfig
import pytest

def test_default_config():
    config=ModelConfig()
    assert config.dim==4096
    assert config.n_layers==32
    assert config.n_heads==32
    assert config.n_kv_heads==8

def test_dim_mismatch_raises():
    with pytest.raises(ValueError, match="model dimension must equal the number of attention heads"):
        ModelConfig(dim=4000)

def test_key_value_head_not_divisible_raises():
    with pytest.raises(ValueError, match="number of attention heads must be evenly divisible"):
        ModelConfig(n_kv_heads=3)

def test_tiny_config():
    config=ModelConfig(dim=64,n_layers=2,n_heads=8,head_dim=8,n_kv_heads=2)
    assert config.dim==64
    assert config.n_layers==2