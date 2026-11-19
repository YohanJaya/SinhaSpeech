"""
Load and cache the three datasets used in run15:
  - SinhaSpeech/sinhala-asr-data  (stratified_v6, all splits)
  - openslr/librispeech_asr clean train.100  (first 10k rows — what run15 trained on)
  - openslr/librispeech_asr clean test       (what the forgetting check used)

Saves each as a parquet in --out-dir so the leakage script can read them offline.

Usage:
    python3 load_datasets.py --out-dir ./datasets
"""

import argparse
import os
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset, Audio
from tqdm import tqdm

N_LIBRI_TRAIN = 10_000   # same as build_v7_dataset.py
LIBRI_SEED    = 42


def stream_to_parquet(ds, n, path, desc):
    rows = {"text": [], "speaker_id": [], "chapter_id": []}
    for row in tqdm(ds, total=n, desc=desc):
        rows["text"].append(row.get("text") or row.get("sentence") or "")
        rows["speaker_id"].append(str(row.get("speaker_id", "")))
        rows["chapter_id"].append(str(row.get("chapter_id", "")))
    table = pa.table(rows)
    pq.write_table(table, path)
    print(f"  saved {table.num_rows} rows → {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="./datasets")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # --- v6 (all splits, text only — audio not needed for leakage) ---
    print("\n[1] Loading SinhaSpeech/sinhala-asr-data stratified_v6 …")
    for split in ("train", "validation", "test"):
        path = os.path.join(args.out_dir, f"v6_{split}.parquet")
        if os.path.exists(path):
            print(f"  {path} already exists, skipping")
            continue
        ds = load_dataset("SinhaSpeech/sinhala-asr-data", "stratified_v6",
                          split=split, streaming=True)
        rows = {"text": []}
        for row in tqdm(ds, desc=f"v6/{split}"):
            rows["text"].append(row.get("text") or row.get("transcription") or "")
        table = pa.table(rows)
        pq.write_table(table, path)
        print(f"  saved {table.num_rows} rows → {path}")

    # --- LibriSpeech train-clean-100 (10k rows, seed=42, same as run15) ---
    print("\n[2] Streaming LibriSpeech train-clean-100 (first 10k, seed=42) …")
    libri_train_path = os.path.join(args.out_dir, "librispeech_train10k.parquet")
    if os.path.exists(libri_train_path):
        print(f"  {libri_train_path} already exists, skipping")
    else:
        ds = load_dataset("openslr/librispeech_asr", "clean",
                          split="train.100", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        ds = ds.shuffle(seed=LIBRI_SEED, buffer_size=5_000).take(N_LIBRI_TRAIN)
        stream_to_parquet(ds, N_LIBRI_TRAIN, libri_train_path,
                          "librispeech train-clean-100 (10k)")

    # --- LibriSpeech test-clean ---
    print("\n[3] Streaming LibriSpeech test-clean …")
    libri_test_path = os.path.join(args.out_dir, "librispeech_test.parquet")
    if os.path.exists(libri_test_path):
        print(f"  {libri_test_path} already exists, skipping")
    else:
        ds = load_dataset("openslr/librispeech_asr", "clean",
                          split="test", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        stream_to_parquet(ds, None, libri_test_path, "librispeech test-clean")

    print("\nDone. Files in", args.out_dir)


if __name__ == "__main__":
    main()
