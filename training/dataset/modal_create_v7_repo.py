"""
Create SinhaSpeech/sinhala-asr-data-v7 repo, upload parquets from Modal Volume,
and add it to the Sinhala ASR Datasets collection.
"""
import os
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.24.0", "pyarrow>=15.0.0,<16.0.0")
)

volume = modal.Volume.from_name("whisper-eval-results", create_if_missing=True)
VOLUME_PATH = "/results/v7_clean"

app = modal.App("create-v7-repo", image=image)

NEW_REPO    = "SinhaSpeech/sinhala-asr-data-v7"
COLLECTION  = "SinhaSpeech/sinhala-asr-datasets-6acfd1892e58c851fa90207c"


@app.function(
    timeout=7200,
    memory=4096,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={VOLUME_PATH: volume},
)
def create_and_upload():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, add_collection_item

    api = HfApi(token=os.environ["HF_TOKEN"])
    volume.reload()

    # ── Create repo ───────────────────────────────────────────────────────
    print(f"Creating repo {NEW_REPO} ...")
    api.create_repo(
        repo_id=NEW_REPO,
        repo_type="dataset",
        private=False,
        exist_ok=True,
    )
    print("  Repo created.")

    # ── Upload README ─────────────────────────────────────────────────────
    readme = """---
language:
- si
- en
license: unknown
pretty_name: SinhaSpeech Sinhala ASR Data v7
tags:
- speech
- asr
- sinhala
- whisper
size_categories:
- 100K<n<1M
---

# SinhaSpeech Sinhala ASR Data — stratified_v7

Text-disjoint, speaker-disjoint Sinhala ASR dataset with English anti-forgetting data.
Derived from `SinhaSpeech/sinhala-asr-data` (`data/stratified_v7/`).

## What changed from v6
- **Text-disjoint**: no sentence text is shared across train/validation/test splits
- **Speaker-disjoint**: maintained (0 audio duplicates across splits)
- **English anti-forgetting**: 10,000 LibriSpeech `train-clean-100` rows added to train (seed=42)

## Split sizes

| Split | Rows | Notes |
|-------|------|-------|
| train | 108,278 | 98,278 Sinhala + 10,000 English |
| validation | 14,084 | Sinhala only |
| test | 15,860 | Sinhala only |

## Schema

| Column | Type | Description |
|--------|------|-------------|
| `audio` | binary | Raw audio bytes (16 kHz WAV) |
| `text` | string | Transcription |
| `source_dataset` | string | `openslr`, `youtube`, `bizbrains`, `linga`, or `librispeech` |
| `language` | string | `si` (Sinhala) or `en` (English) |

## Usage

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("SinhaSpeech/sinhala-asr-data-v7", "test.parquet", repo_type="dataset")
```
"""
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=NEW_REPO,
        repo_type="dataset",
        commit_message="Add dataset card",
    )
    print("  README uploaded.")

    # ── Upload parquets ───────────────────────────────────────────────────
    for split in ["train", "validation", "test"]:
        local_path = f"{VOLUME_PATH}/{split}.parquet"
        n = pq.read_metadata(local_path).num_rows
        print(f"Uploading {split}.parquet ({n:,} rows) ...")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=f"{split}.parquet",
            repo_id=NEW_REPO,
            repo_type="dataset",
            commit_message=f"Add {split}.parquet",
        )
        print(f"  ✅ {split} uploaded")

    # ── Add to collection ─────────────────────────────────────────────────
    print(f"\nAdding to collection {COLLECTION} ...")
    add_collection_item(
        collection_slug=COLLECTION,
        item_id=NEW_REPO,
        item_type="dataset",
        token=os.environ["HF_TOKEN"],
    )
    print("  ✅ Added to collection")
    print(f"\nDone. Repo: https://huggingface.co/datasets/{NEW_REPO}")


@app.local_entrypoint()
def main():
    create_and_upload.remote()
