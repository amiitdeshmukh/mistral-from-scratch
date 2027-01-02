import torch

from mistral.attention import attention, get_weights


def test_future_words_get_no_weight():
    weights = get_weights(torch.tensor([[1.0, float("-inf")], [2.1213, 3.5355]]))

    assert torch.allclose(weights, torch.tensor([[1.0, 0.0], [0.1956, 0.8044]]), atol=1e-4)


def test_known_values():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    k = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    v = torch.tensor([[10.0, 2.0], [0.0, 8.0]])
    expected = torch.tensor([[10.0, 2.0], [1.9557, 6.8266]])

    assert torch.allclose(attention(q, k, v), expected, atol=1e-4)


def test_matches_pytorch_attention():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 5, 128)

    expected = torch.nn.functional.scaled_dot_product_attention(
        q[None], k[None], v[None], is_causal=True
    )[0]

    assert torch.allclose(attention(q, k, v), expected, atol=1e-5)
