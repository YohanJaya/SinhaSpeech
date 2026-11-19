"""
Analyse the 18,625 text overlaps in stratified_v6 to answer:

  1. How many overlapping texts appear in exactly 2 splits vs all 3?
  2. Per split — how many rows would be DROPPED under the majority-split rule?
  3. What are the resulting split sizes after DROP?
  4. Distribution of group sizes (how many speakers read each overlapping text).

Run with:
    modal run modal_text_overlap_analysis.py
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

app = modal.App("v6-text-overlap-analysis", image=image)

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
def analyse():
    import hashlib
    from collections import defaultdict
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    # ── Download splits (text + audio columns only) ──────────────────────
    tables = {}
    for split, filename in SPLITS.items():
        print(f"Downloading {split} ...")
        path = hf_hub_download(
            repo_id=DATASET_REPO, repo_type="dataset",
            filename=filename, token=HF_TOKEN,
        )
        tables[split] = pq.read_table(path, columns=["audio", "text"])
        print(f"  {tables[split].num_rows} rows")

    split_names = list(SPLITS.keys())

    # ── Build: text → {split: [audio_md5, ...]} ─────────────────────────
    # This tells us, for each text, which splits contain it and with how many rows
    text_split_rows = defaultdict(lambda: defaultdict(list))  # text -> split -> [md5]

    for split, table in tables.items():
        n = table.num_rows
        print(f"\nProcessing {split} ({n} rows) ...")
        text_col  = table.column("text")
        audio_col = table.column("audio")
        for i in range(n):
            t = text_col[i].as_py()
            if not t:
                continue
            t = t.strip()
            audio_bytes = audio_col[i].as_py()
            md5 = hashlib.md5(audio_bytes).hexdigest() if audio_bytes else "none"
            text_split_rows[t][split].append(md5)

    print(f"\nTotal unique texts: {len(text_split_rows)}")

    # ── Classify texts ───────────────────────────────────────────────────
    clean_texts    = []   # appear in exactly 1 split
    overlap_2      = []   # appear in exactly 2 splits
    overlap_3      = []   # appear in all 3 splits

    for text, split_map in text_split_rows.items():
        n_splits = len(split_map)
        if n_splits == 1:
            clean_texts.append(text)
        elif n_splits == 2:
            overlap_2.append(text)
        else:
            overlap_3.append(text)

    print(f"\nText classification:")
    print(f"  Clean (1 split only)  : {len(clean_texts)}")
    print(f"  Overlap 2 splits      : {len(overlap_2)}")
    print(f"  Overlap all 3 splits  : {len(overlap_3)}")
    total_overlap = len(overlap_2) + len(overlap_3)
    print(f"  Total overlapping     : {total_overlap}")

    # ── For overlapping texts: majority-split rule ────────────────────────
    # Assign text to split with most rows; tiebreak: train > validation > test
    priority = {"train": 0, "validation": 1, "test": 2}

    drops_per_split = defaultdict(int)
    keeps_per_split = defaultdict(int)

    for text, split_map in text_split_rows.items():
        if len(split_map) == 1:
            # No conflict — keep all rows
            s = list(split_map.keys())[0]
            keeps_per_split[s] += len(split_map[s])
            continue

        # Majority split = split with most rows; tiebreak by priority
        majority = max(split_map.keys(),
                       key=lambda s: (len(split_map[s]), -priority[s]))
        for s, rows in split_map.items():
            if s == majority:
                keeps_per_split[s] += len(rows)
            else:
                drops_per_split[s] += len(rows)

    print(f"\n{'='*60}")
    print("IMPACT OF DROP APPROACH (majority-split rule)")
    print(f"{'='*60}")
    original_counts = {s: tables[s].num_rows for s in split_names}
    total_dropped = 0
    for s in split_names:
        orig  = original_counts[s]
        drop  = drops_per_split[s]
        keep  = keeps_per_split[s]
        total_dropped += drop
        print(f"\n  {s}:")
        print(f"    Original rows : {orig:>8,}")
        print(f"    Dropped rows  : {drop:>8,}  ({100*drop/orig:.2f}%)")
        print(f"    Kept rows     : {keep:>8,}  ({100*keep/orig:.2f}%)")

    total_orig = sum(original_counts.values())
    print(f"\n  TOTAL dropped : {total_dropped:,} / {total_orig:,}  ({100*total_dropped/total_orig:.2f}%)")

    # ── Distribution: how many speakers read each overlapping text ────────
    # (rows per text in its majority split vs minority splits)
    sizes = []
    for text in overlap_2 + overlap_3:
        split_map = text_split_rows[text]
        total_rows = sum(len(v) for v in split_map.values())
        sizes.append(total_rows)

    sizes.sort()
    print(f"\n{'='*60}")
    print("OVERLAPPING TEXT GROUP SIZE DISTRIBUTION")
    print(f"{'='*60}")
    print(f"  (each group = unique text, size = total rows across all splits)")
    buckets = [(1,1),(2,2),(3,5),(6,10),(11,50),(51,999)]
    for lo, hi in buckets:
        count = sum(1 for s in sizes if lo <= s <= hi)
        print(f"  {lo:>3}–{hi:<3} rows/group : {count:>6,} texts")

    # Majority-split column: how many texts go to each split?
    text_majority = {}
    for text, split_map in text_split_rows.items():
        if len(split_map) > 1:
            majority = max(split_map.keys(),
                           key=lambda s: (len(split_map[s]), -priority[s]))
            text_majority[text] = majority

    majority_dest = defaultdict(int)
    for t, s in text_majority.items():
        majority_dest[s] += 1

    print(f"\n  Overlapping texts assigned to:")
    for s in split_names:
        print(f"    {s}: {majority_dest[s]:,} texts")

    # ── Save report ───────────────────────────────────────────────────────
    lines = [
        "v6 Text Overlap Analysis",
        "=" * 60,
        f"Total unique texts        : {len(text_split_rows):,}",
        f"Clean (1 split only)      : {len(clean_texts):,}",
        f"Overlap in 2 splits       : {len(overlap_2):,}",
        f"Overlap in all 3 splits   : {len(overlap_3):,}",
        "",
        "DROP impact (majority-split rule):",
    ]
    for s in split_names:
        orig = original_counts[s]
        drop = drops_per_split[s]
        keep = keeps_per_split[s]
        lines.append(f"  {s}: {orig:,} -> {keep:,} kept, {drop:,} dropped ({100*drop/orig:.2f}%)")
    lines.append(f"  Total dropped: {total_dropped:,} / {total_orig:,} ({100*total_dropped/total_orig:.2f}%)")

    report = "\n".join(lines)
    out_path = f"{VOLUME_PATH}/text_overlap_analysis.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    volume.commit()
    print(f"\nReport saved to {out_path}")

    return {
        "clean": len(clean_texts),
        "overlap_2": len(overlap_2),
        "overlap_3": len(overlap_3),
        "drops": dict(drops_per_split),
        "keeps": dict(keeps_per_split),
        "original": original_counts,
    }


@app.local_entrypoint()
def main():
    result = analyse.remote()

    vol = modal.Volume.from_name("whisper-eval-results")
    out = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "text_overlap_analysis.txt"
    )
    data = b"".join(vol.read_file("text_overlap_analysis.txt"))
    with open(out, "wb") as f:
        f.write(data)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    orig = result["original"]
    drops = result["drops"]
    keeps = result["keeps"]
    for s in ["train", "validation", "test"]:
        print(f"  {s}: {orig[s]:,} -> {keeps.get(s,0):,} kept  "
              f"({drops.get(s,0):,} dropped, {100*drops.get(s,0)/orig[s]:.2f}%)")
    print(f"\nReport saved -> {out}")
