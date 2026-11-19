"""
Check for exact duplicate recordings (same audio MD5) within the full dataset.

Scans all rows across train/validation/test splits of stratified_v6 and finds:
  - Audio hashes that appear more than once (duplicate recordings)
  - Whether duplicates are within the same split or across splits
  - Whether duplicate recordings also share the same text

Run with:
    modal run modal_duplicate_audio_check.py
"""

import os
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub>=0.24.0",
        "pyarrow>=15.0.0,<16.0.0",
    )
)

volume = modal.Volume.from_name("whisper-eval-results", create_if_missing=True)
VOLUME_PATH = "/results"

app = modal.App("v6-duplicate-audio-check", image=image)

HF_TOKEN     = os.environ.get("HF_TOKEN", "")
DATASET_REPO = "SinhaSpeech/sinhala-asr-data"
SPLITS       = {
    "train":      "data/stratified_v6/train.parquet",
    "validation": "data/stratified_v6/validation.parquet",
    "test":       "data/stratified_v6/test.parquet",
}


@app.function(
    timeout=1800,
    memory=32768,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={VOLUME_PATH: volume},
)
def check_duplicates():
    import hashlib
    from collections import defaultdict
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    # md5 -> list of (split, row_index, text)
    hash_occurrences = defaultdict(list)

    for split, filename in SPLITS.items():
        print(f"Downloading {split} ...")
        path = hf_hub_download(
            repo_id=DATASET_REPO, repo_type="dataset",
            filename=filename, token=HF_TOKEN,
        )
        table = pq.read_table(path, columns=["audio", "text"])
        n = table.num_rows
        print(f"  {n} rows — hashing ...")

        audio_col = table.column("audio")
        text_col  = table.column("text")
        for i in range(n):
            audio_bytes = audio_col[i].as_py()
            text        = (text_col[i].as_py() or "").strip()
            md5 = hashlib.md5(audio_bytes).hexdigest() if audio_bytes else "empty"
            hash_occurrences[md5].append((split, i, text))

        print(f"  Done hashing {split}")

    total_rows   = sum(len(v) for v in hash_occurrences.values())
    total_hashes = len(hash_occurrences)
    print(f"\nTotal rows   : {total_rows:,}")
    print(f"Unique hashes: {total_hashes:,}")

    # Find duplicates (hash appears more than once)
    duplicates = {h: occ for h, occ in hash_occurrences.items() if len(occ) > 1}

    print(f"Duplicate audio hashes (appear >1 time): {len(duplicates):,}")

    if not duplicates:
        print("✅ No duplicate recordings found in the full dataset.")
        summary = {
            "total_rows": total_rows,
            "unique_hashes": total_hashes,
            "duplicate_hashes": 0,
            "duplicate_rows": 0,
        }
    else:
        # Count total rows that are duplicates
        dup_rows = sum(len(v) for v in duplicates.values())
        print(f"Total rows involved in duplicates: {dup_rows:,}")

        # Classify: within-split vs cross-split
        within_split = 0
        cross_split  = 0
        same_text    = 0
        diff_text    = 0

        for md5, occ in duplicates.items():
            splits_seen = set(s for s, _, _ in occ)
            texts_seen  = set(t for _, _, t in occ)

            if len(splits_seen) == 1:
                within_split += 1
            else:
                cross_split += 1

            if len(texts_seen) == 1:
                same_text += 1
            else:
                diff_text += 1

        print(f"\nDuplicate classification:")
        print(f"  Within same split (intra-split duplicates) : {within_split:,}")
        print(f"  Across different splits (cross-split)      : {cross_split:,}")
        print(f"  Same audio + same text                     : {same_text:,}")
        print(f"  Same audio + different text                : {diff_text:,}")

        # Show samples
        print(f"\nSample duplicates (up to 10):")
        for i, (md5, occ) in enumerate(list(duplicates.items())[:10]):
            print(f"  [{i+1}] hash={md5[:12]}...")
            for split, row_idx, text in occ:
                print(f"       split={split}, row={row_idx}, text={text[:80]!r}")

        summary = {
            "total_rows": total_rows,
            "unique_hashes": total_hashes,
            "duplicate_hashes": len(duplicates),
            "duplicate_rows": dup_rows,
            "within_split": within_split,
            "cross_split": cross_split,
            "same_text": same_text,
            "diff_text": diff_text,
        }

    # Save report
    lines = [
        "v6 Duplicate Audio Check",
        "=" * 60,
        f"Total rows across all splits  : {total_rows:,}",
        f"Unique audio hashes           : {total_hashes:,}",
        f"Duplicate audio hashes        : {len(duplicates):,}",
    ]
    if duplicates:
        dup_rows = sum(len(v) for v in duplicates.values())
        lines += [
            f"Total rows involved           : {dup_rows:,}",
            f"  Within same split           : {summary['within_split']:,}",
            f"  Across different splits     : {summary['cross_split']:,}",
            f"  Same audio + same text      : {summary['same_text']:,}",
            f"  Same audio + different text : {summary['diff_text']:,}",
        ]
    else:
        lines.append("✅ No duplicate recordings found.")

    report = "\n".join(lines)
    print("\n" + report)

    out_path = f"{VOLUME_PATH}/duplicate_audio_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    volume.commit()
    print(f"\nReport saved to {out_path}")

    return summary


@app.local_entrypoint()
def main():
    result = check_duplicates.remote()

    vol = modal.Volume.from_name("whisper-eval-results")
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "duplicate_audio_report.txt"
    )
    data = b"".join(vol.read_file("duplicate_audio_report.txt"))
    with open(out, "wb") as f:
        f.write(data)

    print(f"\nReport saved -> {out}")
    print(f"Duplicate audio hashes : {result['duplicate_hashes']:,}")
    print(f"Rows involved          : {result['duplicate_rows']:,}")
