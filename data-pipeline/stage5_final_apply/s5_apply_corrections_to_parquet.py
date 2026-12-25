"""
Apply corrections from scan_results hit CSVs to the parquet dataset.
Strategy:
  1. Apply corrections to transcript CSVs (text only) — fast
  2. Stream parquet in batches, verify original text matches by position,
     then replace with corrected text
  3. Write to .tmp then rename — originals only replaced when fully done

Skips: transcripts_corrected_pairs.csv, summary.csv, va_needs_separation.csv
"""

import gc
import glob
import os
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCAN_DIR       = "/home/yohan-jayasinghe/Documents/GIt_Repos/SinhaSpeech/SinSpeech_qa/scan_results"
DATA_DIR       = "/home/yohan-jayasinghe/Data/SinaSpeechData"
TRANSCRIPT_DIR = "/home/yohan-jayasinghe/Data/SinaSpeechData/SinhaSpeech transcript"
SPLITS         = ["train", "validation", "test"]
SKIP_FILES     = {"transcripts_corrected_pairs.csv", "summary.csv", "va_needs_separation.csv"}


# ---------------------------------------------------------------------------
# Step 1: build correction dict from all hit CSVs
# ---------------------------------------------------------------------------
def load_corrections():
    corrections = {}
    files_used = []
    for fpath in sorted(glob.glob(os.path.join(SCAN_DIR, "*.csv"))):
        fname = os.path.basename(fpath)
        if fname in SKIP_FILES:
            continue
        if not (fname.endswith("_hits.csv") or fname.endswith("_hits_fixed.csv")):
            continue
        try:
            df = pd.read_csv(fpath)
            if "original_word" not in df.columns or "corrected_word" not in df.columns:
                continue
            df = df[df["original_word"] != df["corrected_word"]]
            for _, row in df.iterrows():
                orig = str(row["original_word"]).strip()
                corr = str(row["corrected_word"]).strip()
                if orig and corr and orig != "nan" and corr != "nan":
                    corrections[orig] = corr
            files_used.append(fname)
        except Exception as e:
            print(f"  Warning: skipping {fname}: {e}")
    print(f"Loaded {len(corrections)} corrections from {len(files_used)} files")
    return corrections


def apply_to_text(text, corrections):
    for orig, corr in corrections.items():
        pattern = r'(?<!\S)' + re.escape(orig) + r'(?!\S)'
        text = re.sub(pattern, corr, text)
    return text


# ---------------------------------------------------------------------------
# Step 2: build corrected text lists from transcript CSVs
# ---------------------------------------------------------------------------
def build_corrected_texts(split, corrections):
    csv_path = os.path.join(TRANSCRIPT_DIR, f"{split}_transcripts.csv")
    df = pd.read_csv(csv_path)

    originals = df["text"].tolist()
    corrected = [apply_to_text(str(t), corrections) for t in originals]
    changed = sum(1 for o, c in zip(originals, corrected) if o != c)
    print(f"  {split}: {changed}/{len(originals)} transcripts will change")

    # Save updated transcript CSV with both columns
    df["text_original"]  = originals
    df["text_corrected"] = corrected
    out_path = os.path.join(TRANSCRIPT_DIR, f"{split}_transcripts_corrected.csv")
    df.to_csv(out_path, index=False)
    print(f"  Saved transcript CSV → {out_path}")

    return originals, corrected


# ---------------------------------------------------------------------------
# Step 3: stream parquet, verify by position + text, write corrected version
# ---------------------------------------------------------------------------
def apply_to_parquet(split, originals, corrected):
    parquet_path = os.path.join(DATA_DIR, f"{split}.parquet")
    tmp_path     = parquet_path + ".tmp"

    pf = pq.ParquetFile(parquet_path)
    writer      = None
    row_offset  = 0
    errors      = 0
    total_written = 0

    for batch in pf.iter_batches(batch_size=1000):
        batch_len = batch.num_rows

        # Verify originals match by position
        parquet_texts = batch.column("text").to_pylist()
        for i, pt in enumerate(parquet_texts):
            global_idx = row_offset + i
            if pt != originals[global_idx]:
                errors += 1
                print(f"  MISMATCH at row {global_idx}:")
                print(f"    parquet: {pt[:80]}")
                print(f"    csv:     {originals[global_idx][:80]}")
                if errors > 5:
                    raise RuntimeError("Too many mismatches — aborting to protect data")

        # Replace text column with corrected values
        new_texts = corrected[row_offset: row_offset + batch_len]
        new_text_col = pa.array(new_texts, type=pa.string())

        names  = batch.schema.names
        arrays = [new_text_col if n == "text" else batch.column(n) for n in names]
        new_tbl = pa.table(dict(zip(names, arrays)))

        if writer is None:
            writer = pq.ParquetWriter(tmp_path, new_tbl.schema, compression="snappy")
        writer.write_table(new_tbl)

        row_offset    += batch_len
        total_written += batch_len

        if total_written % 20000 == 0:
            print(f"  {total_written}/{len(originals)} rows written...")

        del batch, new_tbl, arrays
        gc.collect()

    if writer:
        writer.close()

    # Atomic replace only after full successful write
    os.replace(tmp_path, parquet_path)
    print(f"  Done — {total_written} rows written, {errors} mismatches. Saved → {parquet_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
print("Loading corrections...")
corrections = load_corrections()

for split in SPLITS:
    print(f"\n--- {split} ---")
    print("  Building corrected texts...")
    originals, corrected = build_corrected_texts(split, corrections)
    print("  Applying to parquet...")
    apply_to_parquet(split, originals, corrected)

print("\nAll done.")
