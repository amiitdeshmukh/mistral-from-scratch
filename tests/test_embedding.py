import torch

from mistral.config import ModelConfig
from mistral.embedding import TokenEmbedding

CONFIG = ModelConfig(vocab_size=100, dim=8, n_layers=2, n_heads=2, head_dim=4, n_kv_heads=1)


def test_returns_one_table_row_per_id():
    embedding = TokenEmbedding(CONFIG)
    ids = torch.tensor([[2, 5, 2]])

    out = embedding(ids)

    assert out.shape == (1, 3, CONFIG.dim)
    assert torch.equal(out[0], embedding.embeddings.weight[ids[0]])
