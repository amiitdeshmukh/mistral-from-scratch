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

## 2027-01-02 (daytime and evening) — Slices 3 to 5 done, Slice 6 started

**Covered**
- RMSNorm, including that `ε` matters on Mistral's real embedding values.
- `nn.Module`, `nn.Parameter`, `nn.Linear` and broadcasting.
- RoPE: pairs, speeds, angles and rotation.
- Attention: Q/K/V, dot-product scores, √d scaling, causal mask, softmax and mixing V.
- What the paper claims, how it is tested and what the project will reproduce.

**Built**
- `mistral/rmsnorm.py`, `mistral/rope.py` and `mistral/attention.py`.
- `GroupedQueryAttention`: makes Q, K and V and splits them into heads.
- Tests for embedding, RMSNorm, RoPE and attention (written by Copilot on request).
- `Animatons/02-rope-speed/`.

**Verified**
- All 21 tests pass.
- `attention` matches PyTorch's `scaled_dot_product_attention`.
- Head shapes are `(4, 32, 128)` for Q and `(4, 8, 128)` for K and V.

**Still confusing**
- Calling a layer (`self.wq(y)`), `.view`, and broadcasting are worth a short recap.

**Next step**
- Slice 6: recap `.view`, move heads to the front, apply RoPE to Q and K, share the 8 K/V heads among 32 Q heads, run attention on every head, then join them with `Wo`.
- `rotate` and `get_scores` currently handle one head; they need to handle all heads.
