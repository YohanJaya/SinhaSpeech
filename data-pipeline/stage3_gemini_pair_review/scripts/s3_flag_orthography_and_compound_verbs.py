#!/usr/bin/env python3
"""
05_orthography_and_compound_verbs.py

Category: Standard Sinhala orthography (`ල`/`ළ`, `න`/`ණ`, `ශ`/`ෂ`/`ස`, sanyaka, `ප`/`ඵ`,
vowel length), compound verb spacing, and inflected orthographic stems.

How errors are flagged:
Token-level dictionary lookup (preserving surrounding punctuation) applied to all
non-`librispeech` rows using standard Sinhala orthographic rules (matching the
annotator's conventions and Sri Lankan standard Sinhala spelling).
"""

import argparse
import re
from pathlib import Path
import pandas as pd

PUNCT_RE = re.compile(r"^([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)(.*?)([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)$")

ORTHOGRAPHY_RULES: dict[str, tuple[str, str]] = {
    # ළ / ල orthography
    "සියළු": ("සියලු", "orthography_la_La"),
    "සියළුම": ("සියලු ම", "orthography_la_La"),
    "සියළුදෙනාගේ": ("සියලු දෙනාගේ", "orthography_la_La"),
    "අළුත්": ("අලුත්", "orthography_la_La"),
    "අළුතින්": ("අලුතින්", "orthography_la_La"),
    "ලඟ": ("ළඟ", "orthography_la_La"),
    "පලමුවර": ("පළමු වර", "orthography_la_La; compound_spacing"),
    "පිලිබඳව": ("පිළිබඳ ව", "orthography_la_La; particle_spacing"),
    "පිලිතුරුසැපයීමට": ("පිළිතුරු සැපයීමට", "orthography_la_La; compound_spacing"),

    # ණ / න orthography (base + inflected stems)
    "ප්‍රශ්ණයක්": ("ප්‍රශ්නයක්", "orthography_na_Na"),
    "ප්‍රශ්ණවලට": ("ප්‍රශ්නවලට", "orthography_na_Na"),
    "ප්‍රශ්ණය": ("ප්‍රශ්නය", "orthography_na_Na"),
    "ප්‍රශ්ණවලටත්": ("ප්‍රශ්නවලටත්", "orthography_na_Na"),
    "ප්‍රශ්ණයකට": ("ප්‍රශ්නයකට", "orthography_na_Na"),
    "ප්‍රශ්ණයේ": ("ප්‍රශ්නයේ", "orthography_na_Na"),
    "ප්‍රශ්ණද": ("ප්‍රශ්න ද", "orthography_na_Na; particle_spacing"),
    "ප්‍රශ්ණාර්ථ": ("ප්‍රශ්නාර්ථ", "orthography_na_Na"),
    "ප්‍රශ්ණයට": ("ප්‍රශ්නයට", "orthography_na_Na"),
    "ප්‍රශ්ණෙ": ("ප්‍රශ්නෙ", "orthography_na_Na"),
    "ප්‍රශ්ණත්": ("ප්‍රශ්නත්", "orthography_na_Na"),
    "ප්‍රමානයක්": ("ප්‍රමාණයක්", "orthography_na_Na"),
    "ප්‍රමානවත්": ("ප්‍රමාණවත්", "orthography_na_Na"),
    "අප්‍රමාන": ("අප්‍රමාණ", "orthography_na_Na"),
    "කලමණාකාරනී": ("කළමනාකාරිනී", "orthography_la_La; orthography_na_Na"),
    "කාරනෙ": ("කාරණෙ", "orthography_na_Na"),
    "උදාහරනයට": ("උදාහරණයට", "orthography_na_Na"),
    "උදාහරනය": ("උදාහරණය", "orthography_na_Na"),
    "උදාහරනෙ": ("උදාහරණෙ", "orthography_na_Na"),
    "උදාහරනයකට": ("උදාහරණයකට", "orthography_na_Na"),

    # ශ / ෂ / ස orthography
    "විස්වාස": ("විශ්වාස", "orthography_sa_sha"),
    "විස්වාසයක්": ("විශ්වාසයක්", "orthography_sa_sha"),
    "අවිස්වාස": ("අවිශ්වාස", "orthography_sa_sha"),
    "ප්‍රකාස": ("ප්‍රකාශ", "orthography_sa_sha"),

    # සඤ්ඤක (sanyaka) letters
    "හඩ": ("හඬ", "orthography_sanyaka"),
    "අදුර": ("අඳුර", "orthography_sanyaka"),
    "සදහා": ("සඳහා", "orthography_sanyaka"),
    "බැදී": ("බැඳී", "orthography_sanyaka"),

    # ප / ඵ & vowel length / spelling
    "ප්‍රතිපල": ("ප්‍රතිඵල", "orthography_spelling"),
    "ප්‍රතිපලයක්": ("ප්‍රතිඵලයක්", "orthography_spelling"),
    "පලදායී": ("ඵලදායී", "orthography_spelling"),
    "සම්පුර්ණ": ("සම්පූර්ණ", "orthography_spelling"),
    "සම්පුර්ණයෙන්": ("සම්පූර්ණයෙන්", "orthography_spelling"),
    "නිවරදි": ("නිවැරදි", "orthography_spelling"),

    # Compound verb spacing
    "ලබාදෙන": ("ලබා දෙන", "compound_verb_spacing"),
    "ලබාගන්න": ("ලබා ගන්න", "compound_verb_spacing"),
    "ලබාගත්": ("ලබා ගත්", "compound_verb_spacing"),
}


def split_punct(tok: str) -> tuple[str, str, str]:
    m = PUNCT_RE.match(tok)
    if not m:
        return "", tok, ""
    return m.group(1), m.group(2), m.group(3)


def run_audit(input_paths: list[Path], output_path: Path) -> None:
    records = []
    for path in input_paths:
        df = pd.read_csv(path)
        for idx, row in df.iterrows():
            src = str(row["source_dataset"])
            if src == "librispeech":
                continue

            orig_txt = "" if pd.isna(row["text_original"]) else str(row["text_original"])
            curr_txt = "" if pd.isna(row["text_corrected"]) else str(row["text_corrected"])

            error_types: set[str] = set()
            missed_pairs: list[str] = []
            tokens = curr_txt.split(" ")
            new_tokens = []
            for tok in tokens:
                if not tok:
                    new_tokens.append(tok)
                    continue
                lead, core, trail = split_punct(tok)
                if core in ORTHOGRAPHY_RULES:
                    repl, etype = ORTHOGRAPHY_RULES[core]
                    new_tok = f"{lead}{repl}{trail}"
                    new_tokens.append(new_tok)
                    missed_pairs.append(f"{tok} -> {new_tok}")
                    for et in etype.split("; "):
                        error_types.add(et)
                else:
                    new_tokens.append(tok)

            suggested = " ".join(new_tokens)
            if missed_pairs and suggested != curr_txt:
                records.append({
                    "source_file": path.name,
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
    print(f"Flagged {len(out_df)} orthography/compound-verb rows -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Sinhala orthography and compound verb spacing errors.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input transcript CSV files.")
    parser.add_argument("--output", type=Path, required=True, help="Output audit CSV path.")
    args = parser.parse_args()
    run_audit(args.inputs, args.output)
