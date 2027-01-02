import torch

from mistral.rope import get_angle, get_speeds, rotate


def test_speeds():
    assert torch.allclose(get_speeds(4, 10000.0), torch.tensor([1.0, 0.01]))


def test_known_values():
    x = torch.tensor([[0.079, 0.103, -0.048, 0.003]])
    angles = torch.tensor([[1.0, 0.866]])
    expected = torch.tensor([[-0.0440, 0.1221, -0.0334, -0.0346]])

    assert torch.allclose(rotate(x, angles), expected, atol=1e-4)


def test_full_head_matches_complex_multiplication():
    torch.manual_seed(0)
    x = torch.randn(4, 128)
    angles = get_angle(4, 128, 10000.0)

    pairs = torch.view_as_complex(x.view(4, 64, 2))
    turns = torch.polar(torch.ones_like(angles), angles)
    expected = torch.view_as_real(pairs * turns).reshape(4, 128)
    out = rotate(x, angles)

    assert torch.allclose(out, expected, atol=1e-5)
    assert torch.equal(out[0], x[0])  # position 0 is not turned
