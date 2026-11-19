"""SVD analysis of per-layer weight deltas between two fine-tuned Whisper checkpoints.

For every 2-D weight matrix W, computes ΔW = W_new − W_base and runs full SVD.
Reports:
  - singular-value spectrum (top-k values + cumulative explained variance)
  - effective rank: smallest r such that top-r singular values capture ≥ threshold% of
    the Frobenius norm of ΔW  (i.e. ‖ΔW‖_F^2)
  - l2_delta / l2_base (relative change, same metric as weight_delta.py)

The effective-rank result answers "is the change low-rank?" — a low effective rank
(r ≪ min(rows, cols)) means the delta lies in a small subspace, consistent with
LoRA-style adaptation; a high rank means the change is spread across the full matrix.

Usage
-----
Compare two full fine-tunes (one local, one on HuggingFace):

    python3 analyze_weight_delta_svd.py \\
        --base  SinhaSpeech/whisper-small-sinhala-run12-best \\
        --new   /workspace/run15-v7-mixed-lr8.56e-5-cosine-e6 \\
        --out-csv  /workspace/svd_delta_run12_vs_run15.csv \\
        --out-txt  /workspace/svd_delta_run12_vs_run15.txt \\
        --top-k    20 \\
        --threshold 0.90

Outputs
-------
  --out-csv  : one row per 2-D weight matrix with columns:
               layer, shape, l2_delta, l2_base, rel_change,
               rank_90, rank_95, rank_99,
               sv1..svK  (top-K singular values),
               var_explained_1, var_explained_5, var_explained_10, var_explained_20
  --out-txt  : human-readable summary: top-30 by rel_change, top-30 by rank_90,
               bottom-10 by rank_90 (most low-rank changes)
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration


def load_model(path: str) -> WhisperForConditionalGeneration:
    print(f"  Loading {path} ...", flush=True)
    return WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32)


def effective_rank(singular_values: np.ndarray, threshold: float) -> int:
    """Smallest r s.t. sum(sv[:r]^2) / sum(sv^2) >= threshold."""
    total = (singular_values ** 2).sum()
    if total == 0:
        return 0
    cumvar = np.cumsum(singular_values ** 2) / total
    hits = np.where(cumvar >= threshold)[0]
    return int(hits[0]) + 1 if len(hits) else len(singular_values)


def var_at_rank(singular_values: np.ndarray, r: int) -> float:
    total = (singular_values ** 2).sum()
    if total == 0:
        return 0.0
    return float((singular_values[:r] ** 2).sum() / total)


def analyze(base_model, new_model, top_k: int = 20):
    rows = []
    params_base = dict(base_model.named_parameters())
    params_new  = dict(new_model.named_parameters())

    shared = [n for n in params_base if n in params_new]
    for name in shared:
        p_base = params_base[name].data.float()
        p_new  = params_new[name].data.float()

        if p_base.dim() != 2:
            continue  # skip 1-D biases / layer-norms / embeddings with >2 dims

        delta = (p_new - p_base).numpy()
        l2_delta = float(np.linalg.norm(delta, "fro"))
        l2_base  = float(np.linalg.norm(p_base.numpy(), "fro"))
        rel      = l2_delta / (l2_base + 1e-12)

        sv = np.linalg.svd(delta, compute_uv=False)   # descending order

        row = {
            "layer":      name,
            "shape":      str(list(p_base.shape)),
            "rows":       p_base.shape[0],
            "cols":       p_base.shape[1],
            "rank_max":   min(p_base.shape),
            "l2_delta":   round(l2_delta, 4),
            "l2_base":    round(l2_base,  4),
            "rel_change": round(rel,       4),
            "rank_90":    effective_rank(sv, 0.90),
            "rank_95":    effective_rank(sv, 0.95),
            "rank_99":    effective_rank(sv, 0.99),
            "var_rank1":  round(var_at_rank(sv, 1),  4),
            "var_rank5":  round(var_at_rank(sv, 5),  4),
            "var_rank10": round(var_at_rank(sv, 10), 4),
            "var_rank20": round(var_at_rank(sv, 20), 4),
        }
        for i in range(top_k):
            row[f"sv{i+1}"] = round(float(sv[i]), 4) if i < len(sv) else 0.0

        rows.append(row)
        print(f"  {name:70s}  rel={rel:.3f}  rank90={row['rank_90']:4d}/{row['rank_max']}", flush=True)

    return pd.DataFrame(rows)


def write_txt(df: pd.DataFrame, path: str, top_k: int):
    cols_summary = ["layer", "shape", "rel_change", "rank_90", "rank_95", "rank_99",
                    "rank_max", "var_rank1", "var_rank5", "var_rank10", "var_rank20"]
    sv_cols = [f"sv{i+1}" for i in range(min(top_k, 5))]

    with open(path, "w") as f:
        f.write("=== Top 30 layers by relative weight change ===\n")
        f.write(df.sort_values("rel_change", ascending=False).head(30)[cols_summary].to_string(index=False))

        f.write("\n\n=== Top 30 layers by rank_90 (most full-rank change) ===\n")
        f.write(df.sort_values("rank_90", ascending=False).head(30)[cols_summary].to_string(index=False))

        f.write("\n\n=== Bottom 30 layers by rank_90 (most low-rank change) ===\n")
        f.write(df.sort_values("rank_90", ascending=True).head(30)[cols_summary + sv_cols].to_string(index=False))

        f.write("\n\n=== var_rank1 distribution (fraction of Frobenius norm in top singular vector) ===\n")
        f.write(df["var_rank1"].describe().to_string())
        f.write(f"\n  median var_rank1 : {df['var_rank1'].median():.4f}\n")
        f.write(f"  median rank_90   : {df['rank_90'].median():.1f}  (out of median rank_max {df['rank_max'].median():.0f})\n")

    print(f"Summary written -> {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base",      required=True, help="Base checkpoint (HF repo or local dir)")
    parser.add_argument("--new",       required=True, help="New checkpoint (HF repo or local dir)")
    parser.add_argument("--out-csv",   default="svd_delta.csv",     help="Output CSV path")
    parser.add_argument("--out-txt",   default="svd_delta.txt",     help="Output text summary path")
    parser.add_argument("--top-k",     type=int, default=20,         help="Top-K singular values to save (default 20)")
    parser.add_argument("--threshold", type=float, default=0.90,     help="Variance threshold for effective rank (default 0.90)")
    args = parser.parse_args()

    print("Loading models...", flush=True)
    m_base = load_model(args.base)
    m_new  = load_model(args.new)

    print("\nRunning SVD on weight deltas...", flush=True)
    df = analyze(m_base, m_new, top_k=args.top_k)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Full results -> {args.out_csv}", flush=True)

    write_txt(df, args.out_txt, args.top_k)


if __name__ == "__main__":
    main()
