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

## 2027-01-02 — Slices 1 and 2 done, Slice 3 in progress (covers 31 Dec to 2 Jan)

**Covered**
- Dataclasses, `__post_init__` validation and pytest basics.
- BPE training and encoding, SentencePiece, BOS/EOS and byte fallback.
- `nn.Embedding` as a lookup table, shapes `(batch, seq, dim)`, `nn.Module` with `__init__` and `forward`.
- Introduced RMSNorm.

**Built**
- `mistral/config.py` with validation, and `tests/test_config.py`.
- `mistral/tokenizer.py` (encode with BOS, decode), and `tests/test_tokenizer.py` (written by Copilot on request).
- `mistral/embedding.py` with `TokenEmbedding`.

**Verified**
- All 11 config and tokenizer tests passed.
- `TokenEmbedding` was checked by hand with a tiny config; it has no test file yet.

**Next step**
- Slice 3, Phase 2: RMSNorm. Start by working out the RMS normalisation of `[6, 8]` and comparing it with `[3, 4]`.
- Add `norm_eps` to the config, then build RMSNorm and write the Slice 3 tests.
