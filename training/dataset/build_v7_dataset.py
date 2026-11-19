"""Build stratified_v7: stratified_v6 Sinhala data + English rows from
LibriSpeech train-clean-100 mixed into the training split.

Motivation: run12 (the current best model) shows severe catastrophic forgetting
on English (WER 98.7% vs base 4.27%). Adding a small English fraction (~8%)
to the training set anchors the English representations without meaningfully
hurting Sinhala WER.

What changes vs v6:
  - train.parquet: v6 Sinhala rows (language="si") + N English rows (language="en")
                   shuffled uniformly (seed=42)
  - validation.parquet: v6 Sinhala rows only, language="si" added
  - test.parquet:       v6 Sinhala rows only, language="si" added
  (val/test stay Sinhala-only so epoch WER stays comparable across runs)

The `language` column is consumed by WhisperASRDataset in prepare_whisper_dataset.py,
which tokenizes each row with the matching language prefix tokens
(<|si|><|transcribe|> vs <|en|><|transcribe|>).

English audio is stored as raw bytes (same format as Sinhala parquets) so the
existing WhisperASRDataset pipeline reads them identically.

Usage (run from the GPU inside /shared-docker/sinhaspeech/training/):
    python3 build_v7_dataset.py \\
        --v6-dir data/stratified_v6/data \\
        --out-dir data/stratified_v7/data \\
        --n-english 10000

Requires: datasets, pyarrow, soundfile
"""

import argparse
import io
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, load_dataset
from tqdm import tqdm

TARGET_SR = 16_000
LIBRISPEECH_REPO   = "openslr/librispeech_asr"
LIBRISPEECH_CONFIG = "clean"
LIBRISPEECH_SPLIT  = "train.100"


def audio_to_bytes(audio_dict: dict) -> bytes:
    """Convert a HuggingFace audio dict (decode=False) to raw WAV bytes.

    LibriSpeech stores FLAC-encoded audio. soundfile can write WAV from the
    decoded waveform; WAV is what the rest of the pipeline expects.
    """
    raw_bytes = audio_dict["bytes"]
    if raw_bytes:
        # Already bytes (FLAC or WAV) — pass through if soundfile can read it.
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            arr, sr = None, None
        if arr is not None:
            if sr != TARGET_SR:
                import librosa
                arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
            buf = io.BytesIO()
            sf.write(buf, arr, TARGET_SR, format="WAV", subtype="PCM_16")
            return buf.getvalue()
    raise ValueError("audio_dict has no readable bytes")


def load_split(path: str, add_language: str) -> pa.Table:
    """Read a v6 parquet split and add a `language` string column."""
    table = pq.read_table(path, memory_map=True)
    n = table.num_rows
    lang_col = pa.array([add_language] * n, type=pa.string())
    return table.append_column("language", lang_col)


def stream_librispeech(n: int, seed: int = 42) -> pa.Table:
    """Stream N rows from LibriSpeech train-clean-100 and return a PyArrow table
    with columns: audio (bytes), text (str), language ("en").

    Streaming avoids downloading the full dataset (~30GB); only N rows are
    materialised in memory.
    """
    print(f"Streaming {n} rows from {LIBRISPEECH_REPO} ({LIBRISPEECH_CONFIG}/{LIBRISPEECH_SPLIT})...")
    ds = load_dataset(
        LIBRISPEECH_REPO,
        LIBRISPEECH_CONFIG,
        split=LIBRISPEECH_SPLIT,
        streaming=True,
    )
    ds = ds.cast_column("audio", Audio(decode=False))

    # Shuffle the stream with a fixed buffer before taking N rows so we don't
    # always pull from the same speakers at the start of the shard.
    ds = ds.shuffle(seed=seed, buffer_size=5_000)
    ds = ds.take(n)

    audio_bytes_list, texts = [], []
    for row in tqdm(ds, total=n, desc="librispeech"):
        # Column naming varies by HF mirror — normalise to "text".
        text = row.get("text") or row.get("sentence") or row.get("transcription", "")
        try:
            wav_bytes = audio_to_bytes(row["audio"])
        except Exception as e:
            print(f"  skipping row (audio error): {e}")
            continue
        audio_bytes_list.append(wav_bytes)
        texts.append(text.lower())  # LibriSpeech is already upper-case; lower to match WER norm

    print(f"  collected {len(audio_bytes_list)} rows")
    return pa.table({
        "audio":    pa.array(audio_bytes_list, type=pa.large_binary()),
        "text":     pa.array(texts,            type=pa.string()),
        "language": pa.array(["en"] * len(texts), type=pa.string()),
    })


def shuffle_table(table: pa.Table, seed: int = 42) -> pa.Table:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(table.num_rows).tolist()
    return table.take(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v6-dir",    required=True, help="directory containing v6 train/validation/test.parquet")
    parser.add_argument("--out-dir",   required=True, help="output directory for v7 parquets")
    parser.add_argument("--n-english", type=int, default=10_000, help="English rows to add to train (default 10000)")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --- Validation and test: Sinhala only, just add language column ---
    for split in ("validation", "test"):
        src = os.path.join(args.v6_dir, f"{split}.parquet")
        dst = os.path.join(args.out_dir, f"{split}.parquet")
        print(f"Copying {split} (Sinhala only) ...")
        table = load_split(src, "si")
        pq.write_table(table, dst)
        print(f"  {table.num_rows} rows -> {dst}")

    # --- Train: v6 Sinhala + English mix ---
    print("\nLoading v6 train (Sinhala) ...")
    si_train = load_split(os.path.join(args.v6_dir, "train.parquet"), "si")
    print(f"  {si_train.num_rows} Sinhala rows")

    en_train = stream_librispeech(args.n_english, seed=args.seed)

    # Normalise audio column to large_binary on both sides before concatenation.
    # The Sinhala parquet may use binary while the English table uses large_binary
    # (or vice versa). Upcasting both to large_binary is always safe; downcasting
    # binary → large_binary never overflows, and large_binary → binary can fail if
    # any value exceeds 2 GiB (unlikely for audio but not worth risking).
    for tbl_name, tbl in [("si_train", si_train), ("en_train", en_train)]:
        if tbl.schema.field("audio").type != pa.large_binary():
            idx = tbl.schema.get_field_index("audio")
            new_col = tbl.column("audio").cast(pa.large_binary())
            tbl = tbl.set_column(idx, "audio", new_col)
            if tbl_name == "si_train":
                si_train = tbl
            else:
                en_train = tbl

    # Keep only the columns the pipeline needs; drops source_dataset and any
    # other extra columns so both tables have identical schemas before concat.
    keep_cols = ["audio", "text", "language"]
    si_train = si_train.select(keep_cols)
    en_train = en_train.select(keep_cols)

    print("\nConcatenating and shuffling ...")
    mixed = pa.concat_tables([si_train, en_train])
    mixed = shuffle_table(mixed, seed=args.seed)

    dst = os.path.join(args.out_dir, "train.parquet")
    pq.write_table(mixed, dst)
    print(f"  {mixed.num_rows} rows total ({si_train.num_rows} si + {len(en_train.column('audio'))} en) -> {dst}")

    si_frac = si_train.num_rows / mixed.num_rows * 100
    en_frac = len(en_train.column("audio")) / mixed.num_rows * 100
    print(f"\nv7 train composition: {si_frac:.1f}% Sinhala, {en_frac:.1f}% English")
    print("Done.")


if __name__ == "__main__":
    main()
