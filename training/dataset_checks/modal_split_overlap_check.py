"""
Check for data leakage across train/validation/test splits of stratified_v6.

Two checks:
  1. Transcription overlap  — identical text strings shared between splits
     (same sentence, possibly different speakers — a soft leak that inflates
     eval scores because the model has seen the exact label sequence)
  2. Audio overlap          — identical audio bytes shared between splits
     (exact duplicate recordings — a hard leak; speaker-disjoint splits
     should have zero of these, so any hit signals a pipeline bug)

Dataset: SinhaSpeech/sinhala-asr-data  (data/stratified_v6/{split}.parquet)

Run with:
    modal run modal_split_overlap_check.py
"""

import os
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub>=0.24.0",
        "pyarrow>=15.0.0,<16.0.0",
        "numpy>=1.24.0,<2.0.0",
    )
)

volume = modal.Volume.from_name("whisper-eval-results", create_if_missing=True)
VOLUME_PATH = "/results"

app = modal.App("sinhala-split-overlap-check", image=image)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
DATASET_REPO = "SinhaSpeech/sinhala-asr-data"
SPLITS = {
    "train":      "data/stratified_v6/train.parquet",
    "validation": "data/stratified_v6/validation.parquet",
    "test":       "data/stratified_v6/test.parquet",
}


@app.function(
    timeout=1800,
    memory=16384,  # 16 GB — train.parquet is large
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={VOLUME_PATH: volume},
)
def run_overlap_check():
    import hashlib
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    # ------------------------------------------------------------------ #
    # 1. Download all three splits
    # ------------------------------------------------------------------ #
    tables = {}
    for split, filename in SPLITS.items():
        print(f"Downloading {split} ({filename}) ...")
        path = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename=filename,
            token=HF_TOKEN,
        )
        tables[split] = pq.read_table(path, columns=["audio", "text"])
        print(f"  {tables[split].num_rows} rows")

    # ------------------------------------------------------------------ #
    # 2. Build per-split text sets and audio-hash sets
    # ------------------------------------------------------------------ #
    text_sets  = {}
    audio_sets = {}

    for split, table in tables.items():
        texts  = set()
        hashes = set()
        n = table.num_rows
        print(f"\nHashing {split} ({n} rows) ...")
        for i in range(n):
            text = table.column("text")[i].as_py()
            if text:
                texts.add(text.strip())
            audio_bytes = table.column("audio")[i].as_py()
            if audio_bytes:
                hashes.add(hashlib.md5(audio_bytes).hexdigest())
        text_sets[split]  = texts
        audio_sets[split] = hashes
        print(f"  {len(texts)} unique texts, {len(hashes)} unique audio hashes")

    # ------------------------------------------------------------------ #
    # 3. Cross-split comparisons
    # ------------------------------------------------------------------ #
    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    report_lines = ["=" * 70, "TRANSCRIPTION OVERLAP (same text, possibly different speaker)", "=" * 70]
    total_text_leaks = 0

    for a, b in pairs:
        overlap_texts = text_sets[a] & text_sets[b]
        total_text_leaks += len(overlap_texts)
        tag = "⚠️ " if overlap_texts else "✅"
        report_lines.append(f"\n{tag} {a} ∩ {b}: {len(overlap_texts)} shared transcriptions")
        if overlap_texts:
            report_lines.append("  Samples:")
            for t in sorted(overlap_texts)[:10]:
                report_lines.append(f"    {t[:100]}")
            if len(overlap_texts) > 10:
                report_lines.append(f"    ... and {len(overlap_texts)-10} more")

    report_lines += ["", "=" * 70, "AUDIO OVERLAP (exact duplicate recordings)", "=" * 70]
    total_audio_leaks = 0

    for a, b in pairs:
        overlap_audio = audio_sets[a] & audio_sets[b]
        total_audio_leaks += len(overlap_audio)
        tag = "⚠️ " if overlap_audio else "✅"
        report_lines.append(f"\n{tag} {a} ∩ {b}: {len(overlap_audio)} shared audio files")

    report_lines += [
        "",
        "=" * 70,
        "SUMMARY",
        "=" * 70,
        f"Total transcription overlaps across all split pairs : {total_text_leaks}",
        f"Total audio overlaps across all split pairs         : {total_audio_leaks}",
    ]

    if total_text_leaks == 0 and total_audio_leaks == 0:
        report_lines.append("\n✅ CLEAN — no leakage of any kind detected.")
    else:
        if total_text_leaks > 0:
            report_lines.append(f"\n⚠️  {total_text_leaks} transcription overlap(s) — same sentence text appears in multiple splits.")
        if total_audio_leaks > 0:
            report_lines.append(f"\n🚨 {total_audio_leaks} audio overlap(s) — identical recordings in multiple splits (pipeline bug).")

    report = "\n".join(report_lines)
    print("\n" + report)

    out_path = f"{VOLUME_PATH}/split_overlap_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    volume.commit()
    print(f"\nReport saved to {out_path}")

    return total_text_leaks, total_audio_leaks


@app.local_entrypoint()
def main():
    text_leaks, audio_leaks = run_overlap_check.remote()

    # Download report
    vol = modal.Volume.from_name("whisper-eval-results")
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "split_overlap_report.txt"
    )
    data = b"".join(vol.read_file("split_overlap_report.txt"))
    with open(out, "wb") as f:
        f.write(data)

    print(f"\n{'='*70}")
    print(f"Transcription overlaps : {text_leaks}")
    print(f"Audio overlaps         : {audio_leaks}")
    print(f"Report saved -> {out}")
