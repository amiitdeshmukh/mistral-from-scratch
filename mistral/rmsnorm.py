import torch
import torch.nn as nn
from mistral.config import ModelConfig

class RMSNorm(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(config.dim))            # this is "g" - learned volume knobs
        self.norm_eps=config.norm_eps                               # this is "ε" - tiny safety number


        # word vector    [x₁, x₂, x₃, ... x₄₀₉₆]
        # g (weight)     [g₁, g₂, g₃, ... g₄₀₉₆]

        # y = x / √( mean(x²) + ε ) ⊙ g. here we ony calculate this part: "√( mean(x²) + ε )"
    def forward(self, x):
        mean_square= (x**2).mean(dim=-1, keepdim=True)              # here x is a tensor
        rms=torch.sqrt(mean_square+self.norm_eps)
        return (x/rms)*self.weight


# a=torch.tensor([[3.,4.],[30.,40.]])
# rmsNorm=RMSNorm(config=ModelConfig(dim=2, n_heads=1, head_dim=2, n_kv_heads=1)).forward(x=a)
# print(rmsNorm)