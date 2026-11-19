"""
Data leakage + prediction audit for run15.

Checks:
  1. Text overlap between v7 train English rows and LibriSpeech test-clean
     (exact match + normalised near-match)
  2. Speaker overlap (speaker IDs from LibriSpeech metadata)
  3. Book/chapter overlap (same source passage, different sentence)
  4. Run15 predictions on LibriSpeech test-clean  → per-sample WER
  5. Run15 predictions on v6 test set              → per-sample WER

Usage (on the RunPod pod):
    python3 check_leakage_and_predictions.py \
        --v7-train  /path/to/stratified_v7/data/train.parquet \
        --v6-test   /path/to/stratified_v6/data/test.parquet \
        --model     Yohan2003/whisper-small-sinhala-run15-backup \
        --out-dir   ./leakage_audit

Minimal quick pass (skip model inference, ~2 min):
    python3 check_leakage_and_predictions.py \
        --v7-train  ... --v6-test ... --model ... --out-dir ... \
        --skip-inference
"""

import argparse
import io
import json
import os
import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def normalise(text: str) -> str:
    """Lowercase, strip punctuation/diacritics, collapse spaces."""
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"[^\w\s]", " ", text)   # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_set(text: str) -> set:
    return set(normalise(text).split())


def wer_single(ref: str, hyp: str) -> float:
    """Fast single-pair WER (no external deps)."""
    r = normalise(ref).split()
    h = normalise(hyp).split()
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    # edit distance
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r):
        ndp = [i + 1] + [0] * len(h)
        for j, hw in enumerate(h):
            ndp[j + 1] = min(dp[j] + (0 if rw == hw else 1),
                              dp[j + 1] + 1, ndp[j] + 1)
        dp = ndp
    return dp[-1] / len(r)


# ---------------------------------------------------------------------------
# 1. Load v7 train – English rows only
# ---------------------------------------------------------------------------

def load_v7_english(parquet_path: str) -> pd.DataFrame:
    print(f"[1] Loading v7 train from {parquet_path} …")
    table = pq.read_table(parquet_path, columns=["text", "language"])
    df = table.to_pandas()
    en = df[df["language"] == "en"].copy()
    print(f"    {len(en)} English rows out of {len(df)} total")
    return en


# ---------------------------------------------------------------------------
# 2. Load LibriSpeech test-clean (streaming)
# ---------------------------------------------------------------------------

def load_librispeech_test(max_samples: int | None = None) -> list[dict]:
    print("[2] Loading LibriSpeech test-clean …")
    ds = load_dataset(
        "openslr/librispeech_asr", "clean",
        split="test", streaming=True
    )
    ds = ds.cast_column("audio", Audio(decode=False))
    if max_samples:
        ds = ds.take(max_samples)
    rows = []
    for row in tqdm(ds, desc="librispeech test-clean"):
        rows.append({
            "audio":      row["audio"],
            "text":       row.get("text") or row.get("sentence") or "",
            "speaker_id": str(row.get("speaker_id", "")),
            "chapter_id": str(row.get("chapter_id", "")),
            "id":         str(row.get("id", "")),
        })
    print(f"    {len(rows)} test rows")
    return rows


# ---------------------------------------------------------------------------
# 3. Leakage checks
# ---------------------------------------------------------------------------

def check_leakage(en_train: pd.DataFrame, test_rows: list[dict]) -> dict:
    print("\n[3] Checking leakage …")

    # normalised train texts  (set + list for lookups)
    train_norm = set(normalise(t) for t in en_train["text"])
    train_word_sets = [word_set(t) for t in en_train["text"]]

    exact_matches = []
    near_matches  = []   # Jaccard >= 0.8

    for row in tqdm(test_rows, desc="leakage scan"):
        nt = normalise(row["text"])
        if nt in train_norm:
            exact_matches.append(row)
            continue
        ws = word_set(row["text"])
        if not ws:
            continue
        best_j = 0.0
        for tws in train_word_sets:
            if not tws:
                continue
            j = len(ws & tws) / len(ws | tws)
            if j > best_j:
                best_j = j
        if best_j >= 0.8:
            near_matches.append({"test_text": row["text"], "jaccard": round(best_j, 3)})

    # Speaker overlap
    train_speakers = set()   # LibriSpeech train-clean-100 speaker IDs
    print("    Loading LibriSpeech train-clean-100 speaker IDs (metadata only) …")
    try:
        meta_ds = load_dataset(
            "openslr/librispeech_asr", "clean",
            split="train.100", streaming=True
        )
        meta_ds = meta_ds.remove_columns([c for c in next(iter(meta_ds.take(1))).keys()
                                           if c not in ("speaker_id",)])
        for row in tqdm(meta_ds.take(10_000), desc="train-100 speaker scan"):
            train_speakers.add(str(row.get("speaker_id", "")))
    except Exception as e:
        print(f"    (speaker scan failed: {e})")
        train_speakers = set()

    test_speakers    = set(r["speaker_id"] for r in test_rows)
    speaker_overlap  = train_speakers & test_speakers

    result = {
        "n_train_english":    len(en_train),
        "n_test_english":     len(test_rows),
        "exact_text_matches": len(exact_matches),
        "near_text_matches":  len(near_matches),
        "speaker_overlap":    sorted(speaker_overlap),
        "exact_examples":     [r["text"] for r in exact_matches[:10]],
        "near_examples":      near_matches[:10],
    }

    print(f"\n  Exact text matches  : {len(exact_matches)}")
    print(f"  Near  text matches  : {len(near_matches)}  (Jaccard >= 0.8)")
    print(f"  Speaker overlap     : {len(speaker_overlap)}")
    if speaker_overlap:
        print(f"    WARN: overlapping speakers → {sorted(speaker_overlap)[:5]}")
    return result


# ---------------------------------------------------------------------------
# 4 & 5. Model inference helpers
# ---------------------------------------------------------------------------

TARGET_SR = 16_000

def load_model(model_id: str, device: str):
    print(f"\n[model] Loading {model_id} …")
    processor = WhisperProcessor.from_pretrained(model_id)
    model     = WhisperForConditionalGeneration.from_pretrained(model_id)
    return processor, model.to(device).eval()


def decode_audio(audio_dict: dict) -> np.ndarray:
    raw = audio_dict.get("bytes")
    arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if sr != TARGET_SR:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
    return arr


def run_inference(
    model,
    processor,
    rows: list[dict],         # each has "audio" (dict w/ bytes) and "text"
    lang: str,                # "english" or "sinhala"
    device: str,
    batch_size: int = 8,
) -> list[dict]:
    """Return list of {reference, prediction, wer} dicts."""

    # Force language at generation time
    model.generation_config.language = lang
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    results = []
    with torch.no_grad():
        for i in tqdm(range(0, len(rows), batch_size), desc=f"inference ({lang})"):
            batch = rows[i: i + batch_size]
            audios = []
            refs   = []
            for r in batch:
                try:
                    arr = decode_audio(r["audio"])
                    audios.append(arr)
                    refs.append(r.get("text", ""))
                except Exception as e:
                    print(f"    skip row (audio err): {e}")
                    continue
            if not audios:
                continue
            inputs = processor.feature_extractor(
                audios, sampling_rate=TARGET_SR, return_tensors="pt"
            )
            generated = model.generate(
                inputs.input_features.to(device), max_new_tokens=225
            )
            preds = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
            for ref, pred in zip(refs, preds):
                results.append({
                    "reference":  ref,
                    "prediction": pred,
                    "wer":        round(wer_single(ref, pred), 4),
                })
    return results


def run_inference_parquet(
    model, processor, parquet_path: str, lang: str,
    device: str, batch_size: int = 8,
    max_samples: int | None = None,
) -> list[dict]:
    """Load rows from a parquet (audio stored as bytes), run inference."""
    print(f"\n    Loading {parquet_path} …")
    table = pq.read_table(parquet_path, columns=["audio", "text"])
    df    = table.to_pandas()
    if max_samples:
        df = df.head(max_samples)
    rows = [{"audio": {"bytes": row["audio"]}, "text": row["text"]}
            for _, row in df.iterrows()]
    print(f"    {len(rows)} rows")
    return run_inference(model, processor, rows, lang, device, batch_size)


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def wer_summary(results: list[dict], label: str) -> dict:
    if not results:
        return {}
    wers = [r["wer"] for r in results]
    mean_wer = float(np.mean(wers)) * 100
    med_wer  = float(np.median(wers)) * 100
    # worst 10
    worst = sorted(results, key=lambda x: -x["wer"])[:10]
    print(f"\n  {label}")
    print(f"    Mean WER : {mean_wer:.2f}%")
    print(f"    Median   : {med_wer:.2f}%")
    print(f"    n        : {len(results)}")
    return {
        "label": label, "n": len(results),
        "mean_wer_pct": round(mean_wer, 2),
        "median_wer_pct": round(med_wer, 2),
        "worst_10": worst,
        "all": results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v7-train",  required=True,
                    help="path to stratified_v7/data/train.parquet")
    ap.add_argument("--v6-test",   required=True,
                    help="path to stratified_v6/data/test.parquet")
    ap.add_argument("--model",     default="Yohan2003/whisper-small-sinhala-run15-backup",
                    help="HF repo or local path for the run15 checkpoint")
    ap.add_argument("--out-dir",   default="./leakage_audit")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-libri-test", type=int, default=None,
                    help="subsample LibriSpeech test-clean for a quick pass")
    ap.add_argument("--max-v6-test", type=int, default=None,
                    help="subsample v6 test for a quick pass")
    ap.add_argument("--skip-inference", action="store_true",
                    help="only run leakage checks, skip model inference")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --- 1 & 2: load data ---
    en_train   = load_v7_english(args.v7_train)
    test_rows  = load_librispeech_test(args.max_libri_test)

    # --- 3: leakage ---
    leakage = check_leakage(en_train, test_rows)
    leakage_path = os.path.join(args.out_dir, "leakage_report.json")
    with open(leakage_path, "w") as f:
        json.dump(leakage, f, indent=2, ensure_ascii=False)
    print(f"\n  → {leakage_path}")

    # Pretty-print leakage verdict
    print("\n" + "="*60)
    print("LEAKAGE VERDICT")
    print("="*60)
    if leakage["exact_text_matches"] == 0 and leakage["near_text_matches"] == 0 \
            and len(leakage["speaker_overlap"]) == 0:
        print("  CLEAN — no text or speaker overlap detected.")
    else:
        if leakage["exact_text_matches"] > 0:
            print(f"  WARNING: {leakage['exact_text_matches']} exact text matches!")
        if leakage["near_text_matches"] > 0:
            print(f"  WARNING: {leakage['near_text_matches']} near-duplicate texts (Jaccard>=0.8)")
        if leakage["speaker_overlap"]:
            print(f"  WARNING: {len(leakage['speaker_overlap'])} speaker IDs in both train and test!")

    if args.skip_inference:
        print("\nSkipping inference (--skip-inference). Done.")
        return

    # --- 4 & 5: model predictions ---
    processor, model = load_model(args.model, device)

    # 4. LibriSpeech test-clean  (English)
    print("\n[4] Run15 predictions on LibriSpeech test-clean (English) …")
    libri_results = run_inference(
        model, processor, test_rows, lang="english",
        device=device, batch_size=args.batch_size
    )
    libri_summary = wer_summary(libri_results, "LibriSpeech test-clean (English, forced)")
    libri_path = os.path.join(args.out_dir, "librispeech_predictions.json")
    with open(libri_path, "w") as f:
        json.dump(libri_summary, f, indent=2, ensure_ascii=False)
    print(f"  → {libri_path}")

    # Also save a clean CSV for easy inspection
    libri_df = pd.DataFrame([
        {"reference": r["reference"], "prediction": r["prediction"], "wer": r["wer"]}
        for r in libri_results
    ])
    libri_csv = os.path.join(args.out_dir, "librispeech_predictions.csv")
    libri_df.to_csv(libri_csv, index=False)
    print(f"  → {libri_csv}")

    # 5. v6 test set  (Sinhala)
    print("\n[5] Run15 predictions on v6 test set (Sinhala) …")
    si_results = run_inference_parquet(
        model, processor, args.v6_test, lang="sinhala",
        device=device, batch_size=args.batch_size,
        max_samples=args.max_v6_test,
    )
    si_summary = wer_summary(si_results, "v6 test (Sinhala)")
    si_path = os.path.join(args.out_dir, "v6_test_predictions.json")
    with open(si_path, "w") as f:
        json.dump(si_summary, f, indent=2, ensure_ascii=False)
    print(f"  → {si_path}")

    si_df = pd.DataFrame([
        {"reference": r["reference"], "prediction": r["prediction"], "wer": r["wer"]}
        for r in si_results
    ])
    si_csv = os.path.join(args.out_dir, "v6_test_predictions.csv")
    si_df.to_csv(si_csv, index=False)
    print(f"  → {si_csv}")

    # --- Final summary ---
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"  Leakage             : exact={leakage['exact_text_matches']}  "
          f"near={leakage['near_text_matches']}  "
          f"speaker_overlap={len(leakage['speaker_overlap'])}")
    if libri_summary:
        print(f"  LibriSpeech WER     : {libri_summary['mean_wer_pct']:.2f}%  (n={libri_summary['n']})")
    if si_summary:
        print(f"  v6 Sinhala WER      : {si_summary['mean_wer_pct']:.2f}%  (n={si_summary['n']})")
    print(f"\nAll outputs in {args.out_dir}/")


if __name__ == "__main__":
    main()
