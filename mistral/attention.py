import torch
import torch.nn as nn
from mistral.config import ModelConfig

def get_scores(Q, K):
    scores= (Q @ K.T)/(Q.shape[-1]**0.5)
    L= scores.shape[0]                                              # how many tokens there are
    mask = torch.triu(torch.ones(L,L), diagonal=1).bool()           # True above the diagonal = "a future word, hide it"
    return scores.masked_fill(mask, float("-inf"))                  # write -infinity in the hidden cells "Marked as True"
    
    # Read the result by rows:
        # word 0 sees only itself
        # word 1 sees words 0 and 1
        # word 2 sees all three


    # scores              mask                       result
    # 5  2  7             False True  True           5  -inf  -inf
    # 1  4  3     +       False False True     →     1    4   -inf
    # 6  8  9             False False False          6    8     9


def get_weights(scores):
    return torch.softmax(scores, dim=-1)            # share of a word  =  e^(its score)  ÷  (sum of e^score over the row)

    # row 0:  [4.11/4.11,   0/4.11    ]  =  [1.00, 0.00]
    # row 1:  [8.34/42.65,  34.31/42.65] =  [0.20, 0.80]

# can also be written as :
# def get_weights(scores):
#     powers = torch.exp(scores)                     # step 1: e^score
#     totals = powers.sum(dim=-1, keepdim=True)      # step 2: one total per row
#     return powers / totals                         # step 3: share of the total

def attention(q, k, v):
    scores=get_scores(q,k)                          # who wants whom      (L × L)
    weights=get_weights(scores)                     # as shares           (L × L)
    return weights @ v                              # take that much of V (L × 128)

    # weights  @  V        =   output
    # (L × L)    (L × 128)     (L × 128)





class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.wq= nn.Linear(config.dim, config.n_heads*config.head_dim, bias=False)          # create table of dimention (4096 x 4096) filled with random values
        self.wk= nn.Linear(config.dim, config.n_kv_heads*config.head_dim, bias=False)
        self.wv= nn.Linear(config.dim, config.n_kv_heads*config.head_dim, bias=False)
        self.n_heads= config.n_heads
        self.n_kv_heads= config.n_kv_heads
        self.head_dim= config.head_dim

    def forward(self, y):
        q=self.wq(y)         # give y to wq, and wq multiplies it with its table.
        k=self.wk(y) 
        v=self.wv(y) 

        L=y.shape[0]
        q=q.view(L, self.n_heads, self.head_dim)       # Before: (4, 4096), 4 words with one long row each ------  # After q.view(4, 32, 128), each row is read in chunks of 128
        k=k.view(L, self.n_kv_heads, self.head_dim)
        v=v.view(L, self.n_kv_heads, self.head_dim)

        return q, k, v