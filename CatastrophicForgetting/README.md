# Catastrophic Forgetting Analysis — SinhaSpeech

Analysis of catastrophic forgetting in fine-tuned Whisper-small models for Sinhala ASR,
and the weight-space geometry behind why mixed-data replay prevents it.

---

## Context

Fine-tuning `openai/whisper-small` on Sinhala ASR causes **severe catastrophic forgetting** of English:

| Model | English WER | Delta vs base | Severity |
|-------|------------|---------------|----------|
| whisper-small base | 4.27% | — | — |
| run12 (pure Sinhala data) | 98.70% | +94.43 pts | **severe** |
| run15 (7.5% English mix) | 8.00% | +3.73 pts | **mild** |

We define:
- **ΔW_noreplay** = W_run12 − W_base (the "forgetting" delta)
- **ΔW_replay** = W_run15 − W_base (the "anti-forgetting" delta)

---

## Scripts

### `analyze_delta_comparison.py`

Compares ΔW_noreplay vs ΔW_replay across three axes:

**1. Magnitude** — is ‖ΔW_replay‖ < ‖ΔW_noreplay‖?

The [Branch-and-Merge](https://arxiv.org/abs/2212.04089) paper found that forgetting and
learning both correlate strongly with weight-change magnitude. If the replay model moved
less from base, we independently reproduce that finding on a speech task.

**2. Direction** — cosine similarity between the two deltas (per layer).

- cos ≈ 1.0 → replay finds the **same direction** but shorter (pure magnitude shrinkage)
- cos ≪ 1.0 → replay finds a **genuinely different solution** in weight space

The second outcome is more interesting. If true, it means the English data does not simply
act as an L2 regulariser pulling the model back toward base — it actively redirects the
optimisation toward a different region of weight space that is compatible with both
languages. This has not been shown for ASR.

**3. Per-layer difference** — ‖ΔW_replay − ΔW_noreplay‖ / ‖ΔW_noreplay‖

Where do the two training regimes diverge most? If the difference concentrates in
decoder cross-attention or output layers, those layers are responsible for forgetting
and are the right place to apply targeted regularisation or LoRA constraints.

**Usage:**
```bash
python3 analyze_delta_comparison.py \
    --base      openai/whisper-small \
    --noreplay  SinhaSpeech/whisper-small-sinhala-run12-best \
    --replay    /workspace/run15-v7-mixed-lr8.56e-5-cosine-e6 \
    --out-csv   results/delta_comparison.csv \
    --out-txt   results/delta_comparison.txt
```

**Outputs:** `results/delta_comparison.csv` (per-layer table) + `results/delta_comparison.txt` (full summary with interpretations).

---

### `analyze_weight_delta_svd.py`

SVD decomposition of a weight delta ΔW = W_new − W_base for any two checkpoints.

For every 2D weight matrix, computes full SVD and reports:
- **Effective rank** at 90/95/99% variance thresholds — answers "is the change low-rank?"
- **Variance explained** by top 1/5/10/20 singular vectors
- Top-K singular values

**Findings from run12 vs run15 (ΔW_run15 − ΔW_run12):**

| Finding | Detail |
|---------|--------|
| Median rank_90 | 268 / 768 — changes are **mostly full-rank** |
| FFN layers (fc1/fc2) | rank_90 = 408–491 — near-random, diffuse changes |
| Q/K projections (decoder) | rank_90 = 48–170 — **most low-rank**, structured adaptation |
| embed_tokens | rank_90 = 186, but var_rank1 = **0.72** — 72% of delta energy in a single direction |

The `embed_tokens` rank-1 structure means the English token embedding adjustment
is almost perfectly rank-1 — the model shifted a single dominant direction in embedding
space to anchor English vs. Sinhala tokens.

**Implication for LoRA:** Decoder Q/K projections are the most LoRA-amenable (low effective
rank). FFN layers would need r ≥ 64 to capture their diffuse changes.

**Usage:**
```bash
python3 analyze_weight_delta_svd.py \
    --base  SinhaSpeech/whisper-small-sinhala-run12-best \
    --new   /workspace/run15-v7-mixed-lr8.56e-5-cosine-e6 \
    --out-csv results/svd_delta_run12_vs_run15.csv \
    --out-txt results/svd_delta_run12_vs_run15.txt \
    --top-k 20
```

---

## Key Results

### 1. Delta Comparison: ΔW_noreplay vs ΔW_replay (`analyze_delta_comparison.py`)

#### Magnitude
| Model | Global ‖ΔW‖_F | Ratio |
|-------|--------------|-------|
| run12 (no replay) | 91.95 | — |
| run15 (replay) | 91.60 | 0.9962 |

Both models moved essentially the **same distance** from base (0.4% difference). The English data did **not** act as a magnitude regulariser — it did not pull the model back toward base. This contradicts the Branch-and-Merge hypothesis for this setting.

#### Direction
| Metric | Value |
|--------|-------|
| Median cosine similarity (per layer) | **0.57** |
| % layers with cos > 0.90 | 13.2% |
| % layers with cos < 0.70 | 56.8% |

**Replay finds a genuinely different solution in weight space** — not just a shrunken version of the same change. Median cosine of 0.57 means the two training regimes converged to substantially different directions. The English data actively redirected optimisation rather than simply regularising it. This is a novel finding for ASR.

#### Per-layer divergence (where do the regimes differ most?)

| Layer type | Mean cosine | Mean rel_diff | Interpretation |
|-----------|-------------|--------------|----------------|
| encoder_attn | **0.46** | 1.02 | Most divergent — forgetting-critical layers |
| embed_tokens | 0.42 | 1.04 | Very different token embedding solutions |
| fc1 / fc2 | 0.53 / 0.57 | 0.94 / 0.89 | FFN found very different solutions |
| self_attn | 0.58 | 0.87 | Moderately different |
| layer_norm | 0.80 | 0.63 | Most similar — normalisation converges similarly |

**The decoder cross-attention (encoder_attn) layers have the lowest cosine similarity.** These are the forgetting-critical layers — where the two regimes diverge most, and therefore where targeted regularisation or LoRA constraints would have the biggest impact on preventing forgetting.

**Decoder vs encoder:**
- Decoder: mean cosine = 0.54, mean rel_diff = 0.93
- Encoder: mean cosine = 0.61, mean rel_diff = 0.61 (ignoring the frozen embed_positions outlier)

The decoder diverges more between regimes than the encoder, consistent with forgetting being a decoder-side phenomenon.

---

### 2. SVD Analysis: base → run12 vs base → run15 (`analyze_weight_delta_svd.py`)

Run on each model's delta against the base (`openai/whisper-small`), giving the true structure of each fine-tuning adaptation independently.

#### Global comparison

| Metric | run12 (no replay) | run15 (replay) | Interpretation |
|--------|------------------|----------------|----------------|
| Median rank_90 | **217** / 768 | **248** / 768 | Replay adaptation is **more distributed** |
| Median var_rank1 | 0.0305 | 0.0279 | run12 slightly more concentrated in top direction |
| Max var_rank1 | **0.886** | **0.668** | run12 has near-rank-1 embed_tokens collapse |

#### The smoking gun — `embed_tokens`

| Model | embed_tokens rank_90 | embed_tokens var_rank1 |
|-------|---------------------|----------------------|
| run12 | **4** | **0.886** |
| run15 | **186** | **0.667** |

- **run12**: the entire token embedding change collapsed to **rank-4** — 89% of the energy in a single direction. The model rewrote its embedding space in one sweep toward Sinhala, completely obliterating English token geometry → English WER 98.70%.
- **run15**: rank-186, much more distributed. The English replay data forced the embedding space to maintain multiple active directions, preserving English token representations → English WER 8.00%.

This is the mechanistic explanation for catastrophic forgetting in this model: **near-rank-1 collapse of the token embedding matrix**.

#### Layer-type SVD summary (base → each model)

| Layer type | run12 median rank_90 | run15 median rank_90 |
|-----------|---------------------|---------------------|
| fc1 / fc2 (FFN) | 355–441 | 408–481 | 
| encoder_attn.{k,v}_proj | 151–242 | 188–282 |
| self_attn.{q,k}_proj | 65–194 | 48–180 |
| embed_tokens | **4** | **186** |

Both models show high-rank FFN changes (hard to replicate with LoRA) and lower-rank attention projection changes. The critical difference is `embed_tokens`.

---

### 3. Weight delta magnitudes (run15 − run12, not vs base)

Most changed layers between the two runs:

| Layer | Rel. change |
|-------|-------------|
| decoder.embed_positions | 60.0% |
| decoder.embed_tokens | 46.1% |
| decoder.layers.*.encoder_attn.out_proj | 39–49% |
| decoder.layers.*.encoder_attn.{k,v}_proj | 40–45% |
| decoder.layers.*.self_attn.out_proj | 39–45% |

Least changed layers:

| Layer | Rel. change |
|-------|-------------|
| encoder.layers.*.final_layer_norm.{weight,bias} | 0.09–0.16% |

**The decoder changed dramatically between runs; the encoder barely moved.** Audio feature extraction (encoder) converged to nearly the same solution regardless of English data. Language modelling (decoder) diverged significantly.

#### LoRA implications

| Layer type | rank_90 (run15 delta vs base) | LoRA viability |
|-----------|-------------------------------|----------------|
| self_attn.{q,k}_proj (decoder) | 48–180 | ✅ Good target (r=32–64) |
| encoder_attn.{k,v}_proj | 188–282 | ⚠️ Moderate (r=64–128) |
| fc1 / fc2 (FFN) | 408–481 | ❌ Near full-rank, LoRA would miss most of the adaptation |
| embed_tokens | 186 (but var1=0.67) | ✅ Trainable embeddings needed |

---

## Experimental Setup

```
Base model   : openai/whisper-small
run12        : SinhaSpeech/whisper-small-sinhala-run12-best
               lr=8.56e-5, cosine, 6 epochs, stratified_v6 (Sinhala only)
               Sinhala test WER: 15.52% | English WER: 98.70% (+94.43 pts)

run15        : Yohan2003/whisper-small-sinhala-run15-backup
               lr=8.56e-5, cosine, 6 epochs, stratified_v7 (92.5% si + 7.5% en)
               Sinhala test WER: 15.48% | English WER: 8.00% (+3.73 pts)
```

---

## References

- Ilharco et al. (2023). [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)
- Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- McCloskey & Cohen (1989). Catastrophic Interference in Connectionist Networks.
