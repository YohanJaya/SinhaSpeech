"""
Apply corrections from all scan_results hit CSVs to the transcript CSVs.
- Reads from: SinhaSpeech transcript/{split}_transcripts.csv
- Writes to:  SinhaSpeech transcript/{split}_transcripts_corrected.csv
- Never touches the original parquet files.
- Skips: transcripts_corrected_pairs.csv, summary.csv, va_needs_separation.csv
"""

import glob
import os
import re
import pandas as pd

SCAN_DIR    = "/home/yohan-jayasinghe/Documents/GIt_Repos/SinhaSpeech/SinSpeech_qa/scan_results"
TRANSCRIPT_DIR = "/home/yohan-jayasinghe/Data/SinaSpeechData/SinhaSpeech transcript"
SPLITS      = ["train", "validation", "test"]

SKIP_FILES  = {"transcripts_corrected_pairs.csv", "summary.csv", "va_needs_separation.csv"}

# ---------------------------------------------------------------------------
# Build correction dict from all hit CSVs: original -> correction
# ---------------------------------------------------------------------------
def load_all_corrections(scan_dir: str) -> dict:
    corrections = {}
    files_used = []
    for fpath in sorted(glob.glob(os.path.join(scan_dir, "*.csv"))):
        fname = os.path.basename(fpath)
        if fname in SKIP_FILES:
            continue
        if not fname.endswith("_hits.csv") and not fname.endswith("_hits_fixed.csv"):
            continue
        try:
            df = pd.read_csv(fpath)
            if "original_word" not in df.columns or "corrected_word" not in df.columns:
                continue
            # Only keep rows where original != correction
            df = df[df["original_word"] != df["corrected_word"]]
            for _, row in df.iterrows():
                orig = str(row["original_word"]).strip()
                corr = str(row["corrected_word"]).strip()
                if orig and corr and orig != "nan" and corr != "nan":
                    corrections[orig] = corr
            files_used.append(fname)
        except Exception as e:
            print(f"  Warning: could not read {fname}: {e}")
    print(f"Loaded {len(corrections)} unique corrections from {len(files_used)} files")
    return corrections


def apply_corrections_to_text(text: str, corrections: dict) -> tuple[str, int]:
    """Replace each original word with its correction using whole-word matching."""
    count = 0
    for orig, corr in corrections.items():
        pattern = r'(?<!\S)' + re.escape(orig) + r'(?!\S)'
        new_text, n = re.subn(pattern, corr, text)
        if n > 0:
            text = new_text
            count += n
    return text, count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
corrections = load_all_corrections(SCAN_DIR)

for split in SPLITS:
    in_path  = os.path.join(TRANSCRIPT_DIR, f"{split}_transcripts.csv")
    out_path = os.path.join(TRANSCRIPT_DIR, f"{split}_transcripts_corrected.csv")

    df = pd.read_csv(in_path)
    print(f"\nProcessing {split} ({len(df)} rows)...")

    total_fixes = 0
    corrected_texts = []
    fix_counts = []

    for text in df["text"]:
        new_text, n = apply_corrections_to_text(str(text), corrections)
        corrected_texts.append(new_text)
        fix_counts.append(n)
        total_fixes += n

    df["text_corrected"] = corrected_texts
    df["fixes_applied"]  = fix_counts
    df.to_csv(out_path, index=False)

    changed_rows = sum(1 for n in fix_counts if n > 0)
    print(f"  {changed_rows} transcripts changed, {total_fixes} total replacements")
    print(f"  Saved → {out_path}")

print("\nDone. Original transcript CSVs untouched.")
