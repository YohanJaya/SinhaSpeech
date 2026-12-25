#!/usr/bin/env python3
"""
01_diff_mine_existing_corrections.py

Category: Missed repetitions of already-applied corrections & corrupted replacements.

How errors are flagged:
1. Diff-mining: Compares `text_original` vs. `text_corrected` across all input CSVs
   using word-level `difflib.SequenceMatcher` (after stripping leading/trailing
   punctuation) to extract 1-word -> 1-or-2-word rules already applied by the annotator
   with frequency >= 2. Ambiguous/over-corrected words (e.g., valid noun `දීම`,
   conjunction `මෙන්ම`) are excluded to avoid false positives.
2. Re-scan: Flags any remaining occurrences of those exact rules in `text_corrected`
   (including when attached to punctuation like `කොහොමද?` or `නොවේ.`).
3. Corrupted replacement check: Flags empty `text_corrected` values, or non-`librispeech`
   rows where Sinhala `text_original` was replaced by an ASCII-only string (e.g.
   `Sinhaspeechqa`).
"""

import argparse
import difflib
import re
from collections import Counter
from pathlib import Path
import pandas as pd

PUNCT_RE = re.compile(r"^([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)(.*?)([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)$")
SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")
ASCII_ONLY_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

EXCLUDE_ORIG = {
    "දීම",      # Valid noun ("giving")
    "මඳය",      # Ambiguous ("core/pulp" vs. "මඳ ය")
    "තනියම",    # Standard single word ("alone")
    "මෙන්ම",    # High-frequency conjunction ("as well as")
    "ලබාදීම",   # Compound noun
}


def split_punct(tok: str) -> tuple[str, str, str]:
    m = PUNCT_RE.match(tok)
    if not m:
        return "", tok, ""
    return m.group(1), m.group(2), m.group(3)


def mine_rules(dfs: list[tuple[str, pd.DataFrame]], min_freq: int = 2) -> dict[str, str]:
    corr_counts: Counter[tuple[str, str]] = Counter()
    for _, df in dfs:
        diff_df = df[df["text_original"].astype(str) != df["text_corrected"].astype(str)]
        for _, row in diff_df.iterrows():
            o_toks = [split_punct(t)[1] for t in str(row["text_original"]).split()]
            c_toks = [split_punct(t)[1] for t in str(row["text_corrected"]).split()]
            sm = difflib.SequenceMatcher(None, o_toks, c_toks)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "replace" and (i2 - i1 == 1) and (j2 - j1 in (1, 2)):
                    ow = o_toks[i1]
                    cw = " ".join(c_toks[j1:j2])
                    if ow and cw and ow != cw:
                        corr_counts[(ow, cw)] += 1

    best_rule: dict[str, str] = {}
    for (ow, cw), cnt in corr_counts.most_common():
        if cnt < min_freq or ow in EXCLUDE_ORIG:
            continue
        if ow not in best_rule:
            best_rule[ow] = cw
    return best_rule


def classify_rule(ow: str, cw: str) -> str:
    if " " in cw and cw.replace(" ", "") == ow:
        return "particle_spacing"
    if " " in cw:
        return "spelling_and_particle_spacing"
    return "spelling_normalization"


def run_audit(input_paths: list[Path], output_path: Path, min_freq: int = 2) -> None:
    dfs = [(p.name, pd.read_csv(p)) for p in input_paths]
    rules = mine_rules(dfs, min_freq=min_freq)

    records = []
    for file_name, df in dfs:
        for idx, row in df.iterrows():
            src = str(row["source_dataset"])
            orig_txt = "" if pd.isna(row["text_original"]) else str(row["text_original"])
            curr_txt = "" if pd.isna(row["text_corrected"]) else str(row["text_corrected"])

            # Check for corrupted / empty / unrelated ASCII replacement
            if not curr_txt.strip() or (
                src != "librispeech"
                and ASCII_ONLY_RE.fullmatch(curr_txt.strip())
                and SINHALA_RE.search(orig_txt)
            ):
                records.append({
                    "source_file": file_name,
                    "row_index": int(idx),
                    "source_dataset": src,
                    "error_type": "corrupted_replacement",
                    "missed_pairs": f"{curr_txt} -> {orig_txt}",
                    "text_original": orig_txt,
                    "text_corrected": curr_txt,
                    "suggested_correction": orig_txt,
                })
                continue

            if src == "librispeech":
                continue

            error_types: set[str] = set()
            missed_pairs: list[str] = []
            tokens = curr_txt.split(" ")
            new_tokens = []
            for tok in tokens:
                if not tok:
                    new_tokens.append(tok)
                    continue
                lead, core, trail = split_punct(tok)
                if core in rules:
                    repl = rules[core]
                    new_tok = f"{lead}{repl}{trail}"
                    new_tokens.append(new_tok)
                    missed_pairs.append(f"{tok} -> {new_tok}")
                    error_types.add(classify_rule(core, repl))
                else:
                    new_tokens.append(tok)

            suggested = " ".join(new_tokens)
            if missed_pairs and suggested != curr_txt:
                records.append({
                    "source_file": file_name,
                    "row_index": int(idx),
                    "source_dataset": src,
                    "error_type": "; ".join(sorted(error_types)),
                    "missed_pairs": " | ".join(missed_pairs),
                    "text_original": orig_txt,
                    "text_corrected": curr_txt,
                    "suggested_correction": suggested,
                })

    out_df = pd.DataFrame(records, columns=[
        "source_file", "row_index", "source_dataset", "error_type",
        "missed_pairs", "text_original", "text_corrected", "suggested_correction",
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Mined {len(rules)} rules (min_freq={min_freq}); flagged {len(out_df)} rows -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit missed repetitions of user-applied transcript corrections.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input transcript CSV files.")
    parser.add_argument("--output", type=Path, required=True, help="Output audit CSV path.")
    parser.add_argument("--min-freq", type=int, default=2, help="Minimum frequency for mined rules (default: 2).")
    args = parser.parse_args()
    run_audit(args.inputs, args.output, args.min_freq)
