#!/usr/bin/env python3
"""
02_formatting_and_punctuation_spacing.py

Category: Structural, encoding, whitespace, and punctuation-spacing errors.

How errors are flagged:
1. Encoding/null checks: Flags null/empty `text_corrected` or Unicode replacement
   characters (`U+FFFD`).
2. Whitespace anomalies: Flags double spaces (`  `) and leading/trailing whitespace.
3. Missing space after punctuation:
   - Comma between Sinhala tokens of length >= 2 (`ද්වේශ,මෝහාදිය` -> `ද්වේශ, මෝහාදිය`).
   - Sentence-ending `.`, `?`, `!` after a Sinhala token of length >= 4 followed by
     another token of length >= 3 (avoids false positives on Sinhala initials such as
     `ඩබ්ලිව්.ආර්` or `අයි.බි`).
4. Language mismatch: Flags non-`librispeech` rows containing only ASCII characters.
"""

import argparse
import re
from pathlib import Path
import pandas as pd

MISSING_SPACE_COMMA_RE = re.compile(r"([\u0D80-\u0DFF]{2,})(,)([\u0D80-\u0DFF]{2,})")
MISSING_SPACE_SENT_RE = re.compile(r"([\u0D80-\u0DFF]{4,})([\.?!])([\u0D80-\u0DFF]{3,})")
ASCII_ONLY_RE = re.compile(r"^[A-Za-z0-9\s\.,\?!\-\'\"]+$")
DOUBLE_SPACE_RE = re.compile(r" {2,}")


def run_audit(input_paths: list[Path], output_path: Path) -> None:
    records = []
    for path in input_paths:
        df = pd.read_csv(path)
        for idx, row in df.iterrows():
            src = str(row["source_dataset"])
            orig_txt = "" if pd.isna(row["text_original"]) else str(row["text_original"])
            curr_txt = "" if pd.isna(row["text_corrected"]) else str(row["text_corrected"])

            error_types: set[str] = set()
            missed_pairs: list[str] = []
            working = curr_txt

            if pd.isna(row["text_corrected"]) or not curr_txt.strip():
                error_types.add("empty_or_null")
                missed_pairs.append("<EMPTY> -> <REVIEW>")

            if "\ufffd" in working:
                error_types.add("unicode_replacement_char")
                missed_pairs.append("U+FFFD detected -> <REVIEW>")

            if src != "librispeech" and curr_txt.strip() and ASCII_ONLY_RE.fullmatch(curr_txt.strip()):
                error_types.add("ascii_only_non_librispeech")
                missed_pairs.append(f"{curr_txt} -> <REVIEW>")

            if working != working.strip():
                error_types.add("leading_trailing_whitespace")
                missed_pairs.append("leading/trailing space -> stripped")
                working = working.strip()

            if DOUBLE_SPACE_RE.search(working):
                error_types.add("double_space")
                missed_pairs.append("multiple spaces -> single space")
                working = DOUBLE_SPACE_RE.sub(" ", working)

            if src != "librispeech":
                if MISSING_SPACE_COMMA_RE.search(working):
                    for m in MISSING_SPACE_COMMA_RE.finditer(working):
                        missed_pairs.append(f"{m.group(0)} -> {m.group(1)}{m.group(2)} {m.group(3)}")
                    working = MISSING_SPACE_COMMA_RE.sub(r"\1\2 \3", working)
                    error_types.add("missing_space_after_comma")

                if MISSING_SPACE_SENT_RE.search(working):
                    for m in MISSING_SPACE_SENT_RE.finditer(working):
                        missed_pairs.append(f"{m.group(0)} -> {m.group(1)}{m.group(2)} {m.group(3)}")
                    working = MISSING_SPACE_SENT_RE.sub(r"\1\2 \3", working)
                    error_types.add("missing_space_after_sentence_punct")

            if error_types:
                records.append({
                    "source_file": path.name,
                    "row_index": int(idx),
                    "source_dataset": src,
                    "error_type": "; ".join(sorted(error_types)),
                    "missed_pairs": " | ".join(missed_pairs),
                    "text_original": orig_txt,
                    "text_corrected": curr_txt,
                    "suggested_correction": working,
                })

    out_df = pd.DataFrame(records, columns=[
        "source_file", "row_index", "source_dataset", "error_type",
        "missed_pairs", "text_original", "text_corrected", "suggested_correction",
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Flagged {len(out_df)} formatting/punctuation rows -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit formatting, encoding, and punctuation-spacing errors.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input transcript CSV files.")
    parser.add_argument("--output", type=Path, required=True, help="Output audit CSV path.")
    args = parser.parse_args()
    run_audit(args.inputs, args.output)
