"""
Build stratified_v7_clean:
  - Val and test stay completely unchanged from v6
  - Train: drop any row whose text also appears in val OR test (text-disjoint)
  - Train: add 10k LibriSpeech English rows (anti-forgetting)

Result:
  - Val/test: fully text-disjoint, speaker-disjoint, unchanged
  - Train: clean Sinhala + English, no text overlap with val/test

Upload to: SinhaSpeech/sinhala-asr-data -> data/stratified_v7_clean/

Run with:
    modal run modal_build_v7_clean.py
"""

import os
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub>=0.24.0",
        "pyarrow>=15.0.0,<16.0.0",
        "numpy>=1.24.0,<2.0.0",
        "datasets>=2.20.0",
        "soundfile>=0.12.1",
        "librosa>=0.10.2",
        "tqdm>=4.66.0",
    )
)

volume = modal.Volume.from_name("whisper-eval-results", create_if_missing=True)
VOLUME_PATH = "/results/v7_clean"

app = modal.App("build-v7-clean", image=image)

HF_TOKEN        = os.environ.get("HF_TOKEN", "")
DATASET_REPO    = "SinhaSpeech/sinhala-asr-data"
V6_SPLITS       = {
    "train":      "data/stratified_v6/train.parquet",
    "validation": "data/stratified_v6/validation.parquet",
    "test":       "data/stratified_v6/test.parquet",
}
OUT_PREFIX      = "data/stratified_v7"
TARGET_SR       = 16_000
N_ENGLISH       = 10_000
LIBRISPEECH_REPO = "openslr/librispeech_asr"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1-3: Build clean train split (drop rows whose text is in val or test)
# ─────────────────────────────────────────────────────────────────────────────
@app.function(
    timeout=3600,
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={VOLUME_PATH: volume},
)
def build_clean_train():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    os.makedirs(VOLUME_PATH, exist_ok=True)

    # ── Download all three splits ─────────────────────────────────────────
    tables = {}
    for split, filename in V6_SPLITS.items():
        print(f"Downloading {split} ...")
        path = hf_hub_download(
            repo_id=DATASET_REPO, repo_type="dataset",
            filename=filename, token=HF_TOKEN,
        )
        tables[split] = pq.read_table(path)
        print(f"  {tables[split].num_rows} rows")

    # ── Build eval text set (union of val + test texts) ───────────────────
    eval_texts = set()
    for split in ("validation", "test"):
        for t in tables[split].column("text").to_pylist():
            if t:
                eval_texts.add(t.strip())

    print(f"\nUnique texts in val + test: {len(eval_texts):,}")

    # ── Filter train: keep rows whose text does NOT appear in val or test ─
    train_texts = tables["train"].column("text").to_pylist()
    keep_mask = pa.array(
        [bool(t and t.strip() not in eval_texts) for t in train_texts],
        type=pa.bool_()
    )
    clean_train = tables["train"].filter(keep_mask)

    dropped = tables["train"].num_rows - clean_train.num_rows
    print(f"\nTrain original : {tables['train'].num_rows:,}")
    print(f"Rows dropped   : {dropped:,}  ({100*dropped/tables['train'].num_rows:.2f}%)")
    print(f"Train clean    : {clean_train.num_rows:,}")

    # ── Save clean train ──────────────────────────────────────────────────
    train_path = f"{VOLUME_PATH}/train_sinhala_clean.parquet"
    pq.write_table(clean_train, train_path)
    volume.commit()
    print(f"Wrote clean train -> {train_path}")

    # ── Copy val and test unchanged ───────────────────────────────────────
    for split in ("validation", "test"):
        out_path = f"{VOLUME_PATH}/{split}.parquet"
        pq.write_table(tables[split], out_path)
        volume.commit()
        print(f"Wrote {split} -> {out_path}  ({tables[split].num_rows:,} rows, unchanged)")

    # ── Verify text-disjoint ──────────────────────────────────────────────
    print("\nVerifying text-disjoint ...")
    clean_train_texts = set(
        t.strip() for t in clean_train.column("text").to_pylist() if t
    )
    for split in ("validation", "test"):
        overlap = clean_train_texts & set(
            t.strip() for t in tables[split].column("text").to_pylist() if t
        )
        status = "✅" if not overlap else "⚠️"
        print(f"  {status} train ∩ {split}: {len(overlap)} overlaps")

    val_texts = set(t.strip() for t in tables["validation"].column("text").to_pylist() if t)
    test_texts = set(t.strip() for t in tables["test"].column("text").to_pylist() if t)
    vt = val_texts & test_texts
    print(f"  (val ∩ test: {len(vt)} — not modified, same as v6)")

    return {
        "train_original": tables["train"].num_rows,
        "train_clean":    clean_train.num_rows,
        "dropped":        dropped,
        "validation":     tables["validation"].num_rows,
        "test":           tables["test"].num_rows,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Mix 10k English into clean train
# ─────────────────────────────────────────────────────────────────────────────
@app.function(
    timeout=1800,
    memory=8192,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={VOLUME_PATH: volume},
)
def mix_english_into_train(seed: int = 42):
    import io
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import librosa
    from datasets import Audio, load_dataset
    from tqdm import tqdm

    volume.reload()

    # ── Stream 10k rows from LibriSpeech train-clean-100 ─────────────────
    print(f"Streaming {N_ENGLISH} rows from LibriSpeech train-clean-100 (seed={seed}) ...")
    ds = load_dataset(LIBRISPEECH_REPO, "clean", split="train.100", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    ds = ds.shuffle(seed=seed, buffer_size=5_000)
    ds = ds.take(N_ENGLISH)

    audio_bytes_list, texts = [], []
    for row in tqdm(ds, total=N_ENGLISH, desc="librispeech"):
        text = (row.get("text") or row.get("sentence") or row.get("transcription", "")).lower()
        raw = row["audio"].get("bytes")
        if not raw:
            continue
        try:
            arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if sr != TARGET_SR:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=TARGET_SR)
            buf = io.BytesIO()
            sf.write(buf, arr, TARGET_SR, format="WAV", subtype="PCM_16")
            audio_bytes_list.append(buf.getvalue())
            texts.append(text)
        except Exception as e:
            print(f"  skipping row: {e}")

    print(f"Collected {len(audio_bytes_list)} English rows")

    en_table = pa.table({
        "audio":          pa.array(audio_bytes_list, type=pa.large_binary()),
        "text":           pa.array(texts,            type=pa.string()),
        "source_dataset": pa.array(["librispeech"] * len(texts), type=pa.string()),
        "language":       pa.array(["en"] * len(texts),          type=pa.string()),
    })

    # ── Load clean Sinhala train ──────────────────────────────────────────
    print("Loading clean Sinhala train split ...")
    si_train = pq.read_table(f"{VOLUME_PATH}/train_sinhala_clean.parquet")
    print(f"  {si_train.num_rows} Sinhala rows")

    # Ensure language and source_dataset columns exist on Sinhala table
    if "language" not in si_train.schema.names:
        si_train = si_train.append_column(
            "language", pa.array(["si"] * si_train.num_rows, type=pa.string())
        )
    if "source_dataset" not in si_train.schema.names:
        si_train = si_train.append_column(
            "source_dataset",
            pa.array(["sinhala_v6_clean"] * si_train.num_rows, type=pa.string()),
        )

    # ── Normalise to common schema before concat ──────────────────────────
    keep_cols = ["audio", "text", "source_dataset", "language"]

    def normalise(tbl):
        if tbl.schema.field("audio").type != pa.large_binary():
            idx = tbl.schema.get_field_index("audio")
            tbl = tbl.set_column(idx, "audio", tbl.column("audio").cast(pa.large_binary()))
        existing = [c for c in keep_cols if c in tbl.schema.names]
        return tbl.select(existing)

    si_train = normalise(si_train)
    en_table = normalise(en_table)

    # ── Concatenate and shuffle ───────────────────────────────────────────
    rng = np.random.default_rng(seed)

    # Write in two chunks to avoid PyArrow offset overflow on large concat
    si_path = f"{VOLUME_PATH}/_si_norm.parquet"
    en_path = f"{VOLUME_PATH}/_en_norm.parquet"
    pq.write_table(si_train, si_path)
    pq.write_table(en_table, en_path)

    si_rows = si_train.num_rows
    en_rows = en_table.num_rows
    total   = si_rows + en_rows

    # Build shuffled index across both files
    perm = rng.permutation(total).tolist()

    # Read back and reorder using pyarrow
    combined = pq.read_table([si_path, en_path])
    mixed = combined.take(perm)

    print(f"\nv7_clean train: {mixed.num_rows} rows total")
    print(f"  Sinhala : {si_rows} ({100*si_rows/total:.1f}%)")
    print(f"  English : {en_rows} ({100*en_rows/total:.1f}%)")

    out_path = f"{VOLUME_PATH}/train.parquet"
    pq.write_table(mixed, out_path)

    # Clean up temp files
    os.remove(si_path)
    os.remove(en_path)

    volume.commit()
    print(f"Wrote {out_path}")
    return mixed.num_rows


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Upload to HuggingFace
# ─────────────────────────────────────────────────────────────────────────────
@app.function(
    timeout=7200,
    memory=4096,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={VOLUME_PATH: volume},
)
def upload_to_hf():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    volume.reload()

    uploads = [
        (f"{VOLUME_PATH}/train.parquet",      f"{OUT_PREFIX}/train.parquet"),
        (f"{VOLUME_PATH}/validation.parquet", f"{OUT_PREFIX}/validation.parquet"),
        (f"{VOLUME_PATH}/test.parquet",       f"{OUT_PREFIX}/test.parquet"),
    ]

    for local_path, hf_path in uploads:
        n = pq.read_metadata(local_path).num_rows
        print(f"Uploading {hf_path} ({n:,} rows) ...")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=hf_path,
            repo_id=DATASET_REPO,
            repo_type="dataset",
            commit_message=f"Add {hf_path} — v7_clean (text-disjoint train, speaker-disjoint, +10k English)",
        )
        print(f"  ✅ Uploaded")

    print("\nAll files uploaded.")


# ─────────────────────────────────────────────────────────────────────────────
# Local entrypoint
# ─────────────────────────────────────────────────────────────────────────────
@app.local_entrypoint()
def main():
    print("=== Step 1-3: Build clean text-disjoint train split ===")
    counts = build_clean_train.remote()
    print(f"\nSplit sizes after cleaning:")
    print(f"  train      : {counts['train_original']:,} -> {counts['train_clean']:,} "
          f"({counts['dropped']:,} dropped)")
    print(f"  validation : {counts['validation']:,} (unchanged)")
    print(f"  test       : {counts['test']:,} (unchanged)")

    print("\n=== Step 4: Mix 10k English into train ===")
    v7_rows = mix_english_into_train.remote()
    print(f"v7_clean train total: {v7_rows:,} rows")

    print("\n=== Step 5: Upload to HuggingFace ===")
    upload_to_hf.remote()

    print(f"\n=== Done ===")
    print(f"Dataset: https://huggingface.co/datasets/{DATASET_REPO}")
    print(f"Path   : {OUT_PREFIX}/")
