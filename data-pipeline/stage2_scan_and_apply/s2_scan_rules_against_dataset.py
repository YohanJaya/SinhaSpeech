"""
Scan the SinhaSpeech dataset against SinSpeech correction rules.
Finds every transcript that contains an 'original' word from the rule CSVs
and reports it — no corrections applied.

Output: SinSpeech_qa/scan_results/
  - one CSV per rule file that had at least one hit
  - summary.csv — total hits per rule file and source

Each output CSV has columns:
    rule_file | original_word | corrected_word | split | source_dataset | transcript
"""

import glob
import os
import re

import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
QA_DIR       = SCRIPT_DIR                            # SinSpeech_qa/
DATA_DIR     = "/home/yohan-jayasinghe/Data/SinaSpeechData"
OUT_DIR      = os.path.join(QA_DIR, "scan_results")
CORRECTED_DIR = os.path.join(QA_DIR, "Corrected")
SPLITS       = ["train", "validation", "test"]

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Load all rule files into a single dict:  original -> (correction, rule_file)
# ---------------------------------------------------------------------------
def load_rules() -> list[dict]:
    """Return list of {original, correction, rule_file} dicts."""
    rules = []

    # corrected_*.csv
    for fpath in sorted(glob.glob(os.path.join(CORRECTED_DIR, "corrected_*.csv"))):
        fname = os.path.basename(fpath)
        df = pd.read_csv(fpath)
        for _, row in df.iterrows():
            orig = str(row["original"]).strip()
            corr = str(row["correction"]).strip()
            if orig and orig != "nan" and corr and corr != "nan":
                rules.append({"original": orig, "correction": corr, "rule_file": fname})

    # common_modifications_*.csv
    for fpath in sorted(glob.glob(os.path.join(QA_DIR, "common_modifications_*.csv"))):
        fname = os.path.basename(fpath)
        df = pd.read_csv(fpath)
        for _, row in df.iterrows():
            orig = str(row["original"]).strip()
            corr = str(row["correction"]).strip()
            if orig and orig != "nan" and corr and corr != "nan":
                rules.append({"original": orig, "correction": corr, "rule_file": fname})

    return rules


# ---------------------------------------------------------------------------
# Load dataset text-only (skip audio column to avoid OOM)
# ---------------------------------------------------------------------------
def load_texts() -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        path = os.path.join(DATA_DIR, f"{split}.parquet")
        pf = pq.ParquetFile(path)
        batches = []
        for batch in pf.iter_batches(batch_size=10000, columns=["text", "source_dataset"]):
            batches.append(batch)
        tbl = pa.Table.from_batches(batches)
        df = tbl.to_pandas()
        df["split"] = split
        frames.append(df)
        print(f"  Loaded {split}: {len(df)} rows")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def word_in_text(word: str, text: str) -> bool:
    """True if `word` appears as a whole token in `text`."""
    # Use word boundaries — wrap with spaces/start/end to avoid substring hits
    pattern = r'(?<!\S)' + re.escape(word) + r'(?!\S)'
    return bool(re.search(pattern, text))


def scan(texts_df: pd.DataFrame, rules: list[dict]) -> dict[str, list[dict]]:
    """
    For each rule, find every transcript that contains the original word.
    Returns dict: rule_file -> list of hit rows.
    """
    # Build lookup: original -> list of rule dicts (a word may appear in multiple rule files)
    from collections import defaultdict
    orig_to_rules: dict[str, list[dict]] = defaultdict(list)
    for r in rules:
        orig_to_rules[r["original"]].append(r)

    hits_by_file: dict[str, list[dict]] = defaultdict(list)
    total_rows = len(texts_df)

    for idx, row in texts_df.iterrows():
        if idx % 10000 == 0:
            print(f"  Scanning row {idx}/{total_rows}...")
        text = str(row["text"])
        split = row["split"]
        source = row["source_dataset"]

        # Tokenise once per row
        tokens = set(re.split(r'\s+', text.strip()))

        for token in tokens:
            if token in orig_to_rules:
                for rule in orig_to_rules[token]:
                    hits_by_file[rule["rule_file"]].append({
                        "rule_file":      rule["rule_file"],
                        "original_word":  rule["original"],
                        "corrected_word": rule["correction"],
                        "split":          split,
                        "source_dataset": source,
                        "transcript":     text,
                    })

    return hits_by_file


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading rules...")
    rules = load_rules()
    print(f"  {len(rules)} rules loaded from {len(set(r['rule_file'] for r in rules))} files")

    print("Loading dataset (text only)...")
    texts_df = load_texts()
    print(f"  Total transcripts: {len(texts_df)}")

    print("Scanning...")
    hits_by_file = scan(texts_df, rules)

    # Write one CSV per rule file
    summary_rows = []
    total_hits = 0
    for rule_file, hit_rows in sorted(hits_by_file.items()):
        out_name = rule_file.replace(".csv", "_hits.csv")
        out_path = os.path.join(OUT_DIR, out_name)
        df = pd.DataFrame(hit_rows, columns=[
            "rule_file", "original_word", "corrected_word",
            "split", "source_dataset", "transcript"
        ])
        df.to_csv(out_path, index=False)
        total_hits += len(df)
        summary_rows.append({
            "rule_file":    rule_file,
            "total_hits":   len(df),
            "unique_words": df["original_word"].nunique(),
            "transcripts_affected": df["transcript"].nunique(),
        })
        print(f"  {rule_file}: {len(df)} hits")

    # Write summary
    summary_path = os.path.join(OUT_DIR, "summary.csv")
    pd.DataFrame(summary_rows).sort_values("total_hits", ascending=False).to_csv(summary_path, index=False)

    print(f"\nDone. {total_hits} total hits across {len(hits_by_file)} rule files.")
    print(f"Results written to: {OUT_DIR}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
