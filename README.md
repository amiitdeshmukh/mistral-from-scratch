# Mistral 7B from Scratch

Implementing Mistral 7B inference from scratch in plain PyTorch — one component at a time, every line written by hand, no copied notebooks.

## Roadmap
1. Config
2. Tokenizer
3. Embeddings + RMSNorm
4. RoPE
5. Attention core
6. Grouped-query attention
7. Sliding-window attention
8. SwiGLU MLP
9. Transformer block
10. Full model forward pass
11. KV cache
12. Rolling buffer cache
13. Load real Mistral 7B weights
14. Verify output matches the reference model

## Rules
- One small slice per day, with a test.
- No copying reference implementations; debug mismatches myself.
- Commit every slice.
