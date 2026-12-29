# Progress Log

## 2026-12-30 — Slice 1 (Config): concepts in progress

**Covered**
- Big picture: training vs. inference, parameters (weights), architecture.
- Tokens, token IDs, tensors and shapes, embeddings, forward pass, logits.
- Config and hyperparameters, including all 9 values from Table 1 of the paper.
- First look at attention: Q/K/V, multi-head, GQA, sliding window, context length. Q/K/V is not yet understood.

**Built**
- `.github/copilot-instructions.md` with the learning and pairing rules.
- `Animatons/01-multi-head-qkv/`: animation of multi-head self-attention.
- No model code or tests yet.

**Verified**
- Quiz answers for Phases 1–3 were checked and small gaps corrected.
- Phase 4 has not been quizzed.

**Next step**
- Resume Phase 4 with Q/K/V from the ground up. Words as vectors and mixing by percentages (weighted sum) was just explained; next is how the model decides the percentages (dot product), then Q and K, then V.
- Then build Slice 1: the config and its test.
