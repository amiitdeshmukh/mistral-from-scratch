import torch.nn as nn
import torch
from mistral.config import ModelConfig

class TokenEmbedding(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embeddings=nn.Embedding(num_embeddings=config.vocab_size, embedding_dim=config.dim)

    def forward(self, ids):
        return self.embeddings(ids)

# embeddings= TokenEmbedding(ModelConfig())
# ids=torch.tensor([1,2,3])
# print(embeddings.forward(ids))
