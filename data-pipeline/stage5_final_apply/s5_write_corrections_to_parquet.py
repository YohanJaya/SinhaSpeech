"""
Write corrected transcripts into the parquet files.

Safety checks:
  1. Row count in corrected CSV must exactly match parquet row count
  2. Every row: parquet text must match text_original in CSV (position + content)
  3. Aborts immediately if more than 0 mismatches detected
  4. Writes to .tmp first — only renames to original after full successful write
"""

import gc
import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR       = "/home/yohan-jayasinghe/Data/SinaSpeechData"
TRANSCRIPT_DIR = "/home/yohan-jayasinghe/Data/SinaSpeechData/SinhaSpeech transcript"
SPLITS         = ["train", "validation", "test"]


for split in SPLITS:
    print(f"\n{'='*50}")
    print(f"Processing: {split}")
    print(f"{'='*50}")

    parquet_path = os.path.join(DATA_DIR, f"{split}.parquet")
    csv_path     = os.path.join(TRANSCRIPT_DIR, f"{split}_transcripts_corrected.csv")
    tmp_path     = parquet_path + ".tmp"

    # Load corrected CSV
    df_csv = pd.read_csv(csv_path)
    csv_rows = len(df_csv)
    print(f"  CSV rows:     {csv_rows}")

    # Check row count matches parquet
    pf = pq.ParquetFile(parquet_path)
    parquet_rows = pf.metadata.num_rows
    print(f"  Parquet rows: {parquet_rows}")

    if csv_rows != parquet_rows:
        raise RuntimeError(
            f"ROW COUNT MISMATCH for {split}: CSV={csv_rows}, parquet={parquet_rows}. ABORTING."
        )
    print(f"  Row count check PASSED")

    originals = df_csv["text_original"].tolist()
    corrected = df_csv["text_corrected"].tolist()
    changed   = sum(1 for o, c in zip(originals, corrected) if o != c)
    print(f"  Transcripts to update: {changed}/{csv_rows}")

    # Stream parquet, verify each row, write corrected version
    writer     = None
    row_offset = 0
    written    = 0

    for batch in pf.iter_batches(batch_size=100):
        batch_len     = batch.num_rows
        parquet_texts = batch.column("text").to_pylist()

        # Verify every row in this batch
        for i, pt in enumerate(parquet_texts):
            global_idx = row_offset + i
            expected   = originals[global_idx]
            if pt != expected:
                # Clean up tmp before aborting
                if writer:
                    writer.close()
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise RuntimeError(
                    f"MISMATCH at {split} row {global_idx}!\n"
                    f"  Parquet: {pt[:100]}\n"
                    f"  CSV:     {expected[:100]}\n"
                    f"ABORTING — parquet file is untouched."
                )

        # Replace text column with corrected values
        new_texts    = corrected[row_offset: row_offset + batch_len]
        new_text_col = pa.array(new_texts, type=pa.string())

        names  = batch.schema.names
        arrays = [new_text_col if n == "text" else batch.column(n) for n in names]
        new_tbl = pa.table(dict(zip(names, arrays)))

        if writer is None:
            writer = pq.ParquetWriter(tmp_path, new_tbl.schema, compression="snappy")
        writer.write_table(new_tbl)

        row_offset += batch_len
        written    += batch_len

        if written % 20000 == 0:
            print(f"  {written}/{parquet_rows} rows written...")

        del batch, new_tbl, arrays
        gc.collect()

    if writer:
        writer.close()

    # Final row count sanity check on tmp before replacing original
    tmp_pf = pq.ParquetFile(tmp_path)
    tmp_rows = tmp_pf.metadata.num_rows
    if tmp_rows != parquet_rows:
        os.remove(tmp_path)
        raise RuntimeError(
            f"TMP FILE ROW COUNT MISMATCH: expected {parquet_rows}, got {tmp_rows}. "
            f"Original parquet untouched."
        )

    # All checks passed — atomic replace
    os.replace(tmp_path, parquet_path)
    print(f"  All {written} rows verified and written.")
    print(f"  {changed} transcripts updated.")
    print(f"  Saved → {parquet_path}")

print(f"\n{'='*50}")
print("ALL SPLITS DONE.")
print(f"{'='*50}")
