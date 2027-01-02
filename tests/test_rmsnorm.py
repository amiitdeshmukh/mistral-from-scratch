import torch

from mistral.config import ModelConfig
from mistral.rmsnorm import RMSNorm

CONFIG = ModelConfig(dim=3, n_layers=2, n_heads=1, head_dim=3, n_kv_heads=1)


def test_known_values():
    x = torch.tensor([[1.0, 3.0, 7.0], [2.0, 5.0, 9.0]])
    expected = torch.tensor([[0.2255, 0.6765, 1.5785], [0.3303, 0.8257, 1.4863]])

    assert torch.allclose(RMSNorm(CONFIG)(x), expected, atol=1e-4)


def test_each_token_is_normalised_on_its_own():
    torch.manual_seed(0)
    x = torch.randn(2, 4, CONFIG.dim) * 50

    out = RMSNorm(CONFIG)(x)

    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones(2, 4), atol=1e-4)


def test_weight_scales_each_position():
    norm = RMSNorm(CONFIG)
    x = torch.tensor([[1.0, 3.0, 7.0]])
    unscaled = norm(x)

    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, 0.5, 1.0]))

    assert torch.allclose(norm(x), unscaled * torch.tensor([2.0, 0.5, 1.0]))
