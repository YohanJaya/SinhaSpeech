"""
Apply additional corrections from transcription_corrected_pairs_2.csv
to the existing _corrected.csv transcript files.

For each row:
  - Find by row_index in the target corrected CSV
  - Verify text_corrected matches (guard against accidental wrong-row edits)
  - Replace text_corrected with suggested_correction
  - Leave all other rows untouched
"""

import pandas as pd
import os

PAIRS_FILE     = "/home/yohan-jayasinghe/Documents/GIt_Repos/SinhaSpeech/SinSpeech_qa/scan_results/transcription_corrected_pairs_2.csv"
TRANSCRIPT_DIR = "/home/yohan-jayasinghe/Data/SinaSpeechData/SinhaSpeech transcript"

pairs = pd.read_csv(PAIRS_FILE)
print(f"Loaded {len(pairs)} correction rows")

# Group by source file
for source_file, group in pairs.groupby("source_file"):
    csv_path = os.path.join(TRANSCRIPT_DIR, source_file)
    if not os.path.exists(csv_path):
        print(f"  SKIP — file not found: {csv_path}")
        continue

    df = pd.read_csv(csv_path)
    applied = 0
    skipped = 0

    for _, row in group.iterrows():
        idx              = int(row["row_index"])
        expected_current = str(row["text_corrected"]).strip()
        suggested        = str(row["suggested_correction"]).strip()

        if idx >= len(df):
            print(f"  SKIP row {idx} — out of range in {source_file}")
            skipped += 1
            continue

        actual_current = str(df.at[idx, "text_corrected"]).strip()

        # Guard: only update if text_corrected matches what the pairs file expects
        if actual_current != expected_current:
            print(f"  MISMATCH row {idx} in {source_file}:")
            print(f"    expected: {expected_current[:80]}")
            print(f"    actual:   {actual_current[:80]}")
            skipped += 1
            continue

        df.at[idx, "text_corrected"] = suggested
        applied += 1

    df.to_csv(csv_path, index=False)
    print(f"{source_file}: {applied} applied, {skipped} skipped")

print("\nDone. Original _transcripts.csv files untouched.")
