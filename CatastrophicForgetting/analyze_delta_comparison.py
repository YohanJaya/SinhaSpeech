"""Compare weight deltas of two fine-tuned Whisper models against their shared base.

Motivation
----------
We have two full fine-tunes of openai/whisper-small on Sinhala ASR:
  - run12 (no-replay):  pure Sinhala data → English WER 98.70%  (+94.43 pts, severe forgetting)
  - run15 (replay):     92.5% Sinhala + 7.5% English → English WER 8.00% (+3.73 pts, mild)

Define:
  ΔW_noreplay = W_run12 − W_base
  ΔW_replay   = W_run15 − W_base

This script answers three questions (Branch-and-Merge framework, Ilharco et al. 2023):

  1. MAGNITUDE  — is ‖ΔW_replay‖_F < ‖ΔW_noreplay‖_F ?
     A smaller replay delta means the English data acted as a regulariser, preventing
     the model from drifting as far from the base. This would reproduce the
     Branch-and-Merge finding on a speech task.

  2. DIRECTION  — cosine similarity between ΔW_noreplay and ΔW_replay (per layer).
     cos ≈ 1.0  → replay found the same direction, just shorter (shrinkage).
     cos ≪ 1.0  → replay found a genuinely different solution in weight space.
     The second outcome is more interesting; nobody has shown it for ASR.

  3. PER-LAYER DIFFERENCE  — ‖ΔW_replay − ΔW_noreplay‖_F / ‖ΔW_noreplay‖_F
     Where do the two training regimes diverge most? If the difference concentrates
     in the decoder cross-attention / output head, those layers are responsible for
     catastrophic forgetting and are the right place to apply targeted regularisation
     or LoRA constraints in future runs.

Usage
-----
    python3 analyze_delta_comparison.py \\
        --base      openai/whisper-small \\
        --noreplay  SinhaSpeech/whisper-small-sinhala-run12-best \\
        --replay    /workspace/run15-v7-mixed-lr8.56e-5-cosine-e6 \\
        --out-csv   results/delta_comparison.csv \\
        --out-txt   results/delta_comparison.txt

Outputs
-------
  --out-csv  : one row per parameter with columns:
               layer, shape, ndim,
               l2_noreplay, l2_replay, magnitude_ratio (replay/noreplay),
               cosine_sim,
               l2_diff, rel_diff (‖ΔW_r − ΔW_nr‖ / ‖ΔW_nr‖)
  --out-txt  : human-readable summary with key findings and per-layer tables
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration


def load_model(path: str) -> dict:
    print(f"  Loading {path} ...", flush=True)
    m = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32)
    return {n: p.data.float().numpy() for n, p in m.named_parameters()}


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = a.ravel(), b.ravel()
    denom = np.linalg.norm(fa) * np.linalg.norm(fb)
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(fa, fb) / denom)


def analyze(params_base, params_nr, params_r):
    rows = []
    for name in params_base:
        if name not in params_nr or name not in params_r:
            continue
        w_base = params_base[name]
        w_nr   = params_nr[name]
        w_r    = params_r[name]

        dw_nr  = w_nr  - w_base   # ΔW_noreplay
        dw_r   = w_r   - w_base   # ΔW_replay
        diff   = dw_r  - dw_nr    # difference between the two deltas

        l2_nr    = float(np.linalg.norm(dw_nr))
        l2_r     = float(np.linalg.norm(dw_r))
        l2_diff  = float(np.linalg.norm(diff))
        mag_ratio = l2_r / (l2_nr + 1e-12)
        rel_diff  = l2_diff / (l2_nr + 1e-12)
        cos       = cosine_sim(dw_nr, dw_r)

        rows.append({
            "layer":         name,
            "shape":         str(list(w_base.shape)),
            "ndim":          w_base.ndim,
            "l2_base":       round(float(np.linalg.norm(w_base)), 4),
            "l2_noreplay":   round(l2_nr,    4),
            "l2_replay":     round(l2_r,     4),
            "magnitude_ratio": round(mag_ratio, 4),
            "cosine_sim":    round(cos,       4),
            "l2_diff":       round(l2_diff,  4),
            "rel_diff":      round(rel_diff,  4),
        })

    df = pd.DataFrame(rows)
    return df


def write_summary(df: pd.DataFrame, path: str, args):
    total_nr = df["l2_noreplay"].pow(2).sum() ** 0.5
    total_r  = df["l2_replay"].pow(2).sum()   ** 0.5
    median_cos = df["cosine_sim"].median()
    mean_mag   = df["magnitude_ratio"].mean()

    lines = []
    lines.append("=" * 72)
    lines.append("CATASTROPHIC FORGETTING — WEIGHT DELTA COMPARISON")
    lines.append(f"  base      : {args.base}")
    lines.append(f"  no-replay : {args.noreplay}  (run12, English WER 98.70%)")
    lines.append(f"  replay    : {args.replay}  (run15, English WER 8.00%)")
    lines.append("=" * 72)

    lines.append("\n── 1. MAGNITUDE ──────────────────────────────────────────────────────")
    lines.append(f"  ‖ΔW_noreplay‖_F  (global) : {total_nr:.2f}")
    lines.append(f"  ‖ΔW_replay‖_F    (global) : {total_r:.2f}")
    lines.append(f"  Global ratio replay/noreplay : {total_r/total_nr:.4f}")
    lines.append(f"  Mean per-layer ratio         : {mean_mag:.4f}")
    if mean_mag < 1.0:
        lines.append("  ✓ Replay delta is SMALLER on average — consistent with English data")
        lines.append("    acting as a regulariser (reproduces Branch-and-Merge finding on ASR).")
    else:
        lines.append("  ✗ Replay delta is NOT smaller — regularisation hypothesis not supported.")

    lines.append("\n── 2. DIRECTION ──────────────────────────────────────────────────────")
    lines.append(f"  Median cosine similarity (per layer) : {median_cos:.4f}")
    lines.append(f"  Mean   cosine similarity (per layer) : {df['cosine_sim'].mean():.4f}")
    lines.append(f"  % layers with cos > 0.90 : {(df['cosine_sim'] > 0.90).mean()*100:.1f}%")
    lines.append(f"  % layers with cos < 0.70 : {(df['cosine_sim'] < 0.70).mean()*100:.1f}%")
    if median_cos > 0.90:
        lines.append("  → Replay mostly SHRINKS the same change (high cosine sim).")
        lines.append("    The English data regularises magnitude, not direction.")
    elif median_cos > 0.70:
        lines.append("  → Mixed: replay partially reorients the change direction.")
    else:
        lines.append("  → Replay finds a GENUINELY DIFFERENT solution in weight space.")
        lines.append("    This is a novel finding for ASR — the two training regimes")
        lines.append("    did not converge to the same direction.")

    lines.append("\n── 3. PER-LAYER DIFFERENCE (where do regimes diverge most?) ─────────")
    top_diff = df.sort_values("rel_diff", ascending=False).head(20)
    lines.append("  Top 20 layers by rel_diff = ‖ΔW_r − ΔW_nr‖ / ‖ΔW_nr‖:")
    cols = ["layer", "shape", "magnitude_ratio", "cosine_sim", "rel_diff"]
    lines.append(top_diff[cols].to_string(index=False))

    lines.append("\n  Bottom 20 layers by rel_diff (most similar between regimes):")
    bot_diff = df.sort_values("rel_diff", ascending=True).head(20)
    lines.append(bot_diff[cols].to_string(index=False))

    lines.append("\n── 4. DECODER vs ENCODER BREAKDOWN ──────────────────────────────────")
    enc = df[df["layer"].str.startswith("model.encoder")]
    dec = df[df["layer"].str.startswith("model.decoder")]
    for part, sub in [("Encoder", enc), ("Decoder", dec)]:
        lines.append(f"\n  {part}:")
        lines.append(f"    mean magnitude_ratio : {sub['magnitude_ratio'].mean():.4f}")
        lines.append(f"    mean cosine_sim      : {sub['cosine_sim'].mean():.4f}")
        lines.append(f"    mean rel_diff        : {sub['rel_diff'].mean():.4f}")

    lines.append("\n── 5. LAYER-TYPE BREAKDOWN ───────────────────────────────────────────")
    def tag(name):
        for t in ["embed_tokens", "embed_positions", "encoder_attn", "self_attn",
                  "fc1", "fc2", "layer_norm", "final_layer_norm", "proj_out"]:
            if t in name:
                return t
        return "other"
    df["layer_type"] = df["layer"].apply(tag)
    grp = df.groupby("layer_type")[["magnitude_ratio", "cosine_sim", "rel_diff"]].mean().round(4)
    lines.append(grp.to_string())

    lines.append("\n── 6. FULL TABLE (sorted by rel_diff desc) ──────────────────────────")
    lines.append(df.sort_values("rel_diff", ascending=False)[cols].to_string(index=False))

    text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(text, flush=True)
    print(f"\nSummary written -> {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base",      required=True, help="Base model (HF repo or local dir)")
    parser.add_argument("--noreplay",  required=True, help="No-replay checkpoint (run12)")
    parser.add_argument("--replay",    required=True, help="Replay checkpoint (run15)")
    parser.add_argument("--out-csv",   default="results/delta_comparison.csv")
    parser.add_argument("--out-txt",   default="results/delta_comparison.txt")
    args = parser.parse_args()

    print("Loading models...", flush=True)
    params_base = load_model(args.base)
    params_nr   = load_model(args.noreplay)
    params_r    = load_model(args.replay)

    print("\nComputing deltas...", flush=True)
    df = analyze(params_base, params_nr, params_r)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Full results -> {args.out_csv}", flush=True)

    write_summary(df, args.out_txt, args)


if __name__ == "__main__":
    main()
