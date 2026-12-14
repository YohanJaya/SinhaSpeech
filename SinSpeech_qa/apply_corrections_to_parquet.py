"""
Apply corrections from all scan_results hit CSVs directly to the parquet files.
Overwrites train.parquet, validation.parquet, test.parquet in-place.
Audio column is preserved untouched — only the text column is modified.
"""

import glob
import os
import re
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCAN_DIR = "/home/yohan-jayasinghe/Documents/GIt_Repos/SinhaSpeech/SinSpeech_qa/scan_results"
DATA_DIR = "/home/yohan-jayasinghe/Data/SinaSpeechData"
SPLITS   = ["train", "validation", "test"]
SKIP_FILES = {"transcripts_corrected_pairs.csv", "summary.csv", "va_needs_separation.csv"}


def load_all_corrections(scan_dir):
    corrections = {}
    files_used = []
    for fpath in sorted(glob.glob(os.path.join(scan_dir, "*.csv"))):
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
    print(f"Loaded {len(corrections)} unique corrections from {len(files_used)} files")
    return corrections


def apply_to_text(text, corrections):
    for orig, corr in corrections.items():
        pattern = r'(?<!\S)' + re.escape(orig) + r'(?!\S)'
        text = re.sub(pattern, corr, text)
    return text


corrections = load_all_corrections(SCAN_DIR)

for split in SPLITS:
    path = os.path.join(DATA_DIR, f"{split}.parquet")
    print(f"\nProcessing {split}...")

    pf = pq.ParquetFile(path)
    out_batches = []
    total_changed = 0
    offset = 0

    # Step 1: build corrected text list (text only, no audio)
    all_new_texts = []
    for batch in pf.iter_batches(batch_size=10000, columns=["text"]):
        texts = batch.column("text").to_pylist()
        new_texts = [apply_to_text(str(t), corrections) for t in texts]
        changed = sum(1 for o, n in zip(texts, new_texts) if o != n)
        total_changed += changed
        all_new_texts.extend(new_texts)
        offset += len(texts)
        if offset % 20000 == 0:
            print(f"  {offset} rows text-processed...")
    print(f"  Text pass done. {total_changed} transcripts will change.")

    # Step 2: stream through full parquet 10 rows at a time, replace text, write
    tmp_path = path + ".tmp"
    writer = None
    pf2 = pq.ParquetFile(path)
    text_offset = 0

    for batch in pf2.iter_batches(batch_size=10):
        batch_len = batch.num_rows
        new_text_col = pa.array(
            all_new_texts[text_offset: text_offset + batch_len],
            type=pa.large_string()
        )
        # Rebuild columns replacing text
        names = batch.schema.names
        arrays = []
        for name in names:
            if name == "text":
                arrays.append(new_text_col)
            else:
                arrays.append(batch.column(name))
        new_tbl = pa.table(dict(zip(names, arrays)))
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, new_tbl.schema,
                                      compression="snappy")
        writer.write_table(new_tbl)
        text_offset += batch_len

        # Explicit cleanup
        del batch, new_tbl, arrays
        import gc; gc.collect()

    if writer:
        writer.close()
    os.replace(tmp_path, path)
    print(f"  {total_changed} transcripts updated. Saved → {path}")

print("\nDone. All three parquet files updated.")
