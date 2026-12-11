# Attention Paradigm: Tabular Transformer (FT-Transformer)

## High-Level Purpose & Approach
The **FT-Transformer (`TabularTransformerClassifier`)** adapts modern Transformer self-attention to tabular network flow telemetry (Gorishniy et al., NeurIPS 2021). Instead of treating features as a flat vector, it projects each feature into a continuous $d_{\text{model}}=64$ token, prepends a learnable `[CLS]` token, and computes all-to-all cross-feature self-attention.

---

## Architectural Details
- **Implementation File:** [transformer.py](transformer.py)
- **Feature Tokenizer:** Vectorized continuous linear projection assigning learnable weight and bias parameters per feature.
- **Attention Backbone:** 2 Transformer Encoder layers with 4 Multi-Head Attention heads and feedforward expansion ($128$).
- **Permutation Invariance:** Incorporates learnable positional embeddings while naturally allowing arbitrary feature pairs to interact.
- **Classification Head:** Takes the LayerNorm-normalized `[CLS]` token representation and maps through a 2-layer MLP head to produce an uncalibrated binary logit.

---

## Inductive Bias & When to Use
- **Inductive Bias:** Relational cross-feature reasoning without spatial or sequential bias. Discovers high-order non-linear interactions (e.g., how IAT variance correlates with TCP window sizes).
- **Recommended Use Case:** When complex multi-feature interactions determine attack classifications (e.g. subtle C2 beaconing or advanced exfiltration).

---

## Recommended Hyperparameters & Training Advice
- **Learning Rate:** `0.0003` (`3e-4`) with AdamW. *(Caution: Never use `1e-3` on FT-Transformer to avoid attention entropy collapse).*
- **Weight Decay:** `0.001`
- **Minibatch Size:** `4096`
- **Scheduler:** Cosine Annealing with Warmup
- **Fine-Tuning LR:** `0.00003` (`3e-5`)
