#!/usr/bin/env python3
"""
04_rakaranshaya_yanshaya_rephaya_zwj.py

Category: Rakaranshaya, Yanshaya, Rephaya ZWJ (`U+200D`) errors & attached `...්ය` particles.

How errors are flagged:
1. Unicode structural checks (raw code-point regexes):
   - Swapped `ZWJ + al-lakuna` (`\u200d\u0dca`)
   - Presence of `ZWNJ` (`\u200c`)
   - Double `ZWJ` (`\u200d\u200d`)
   - Stray `ZWJ` not preceded by `al-lakuna` (`[^\u0dca]\u200d`)
   - Extra `ZWJ` in Rephaya `ර්ය` (`\u0dbb\u0dca\u200d\u0dba`)
2. Curated missing-ZWJ & typo dictionary for verified Rakaranshaya (`්ර` -> `්‍ර`),
   Yanshaya (`්ය` -> `්‍ය`), Rephaya (`ර්‍ය` -> `ර්ය`), `ශ්‍රි` -> `ශ්‍රී`, and
   `්ර`/`්ය` typing errors (`මෙච්ච්රයි`, `සෙල්ලිප්යක්`, `කොච්ච්යට`).
3. Attached `...්ය` particle rule: Flags words ending in
   `<consonant != ර> + \u0dca (්) + \u0dba (ය)` without ZWJ (e.g. `වැදගත්ය` -> `වැදගත් ය`).
"""

import argparse
import re
from pathlib import Path
import pandas as pd

PUNCT_RE = re.compile(r"^([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)(.*?)([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)$")

STRUCTURAL_ZWJ_CHECKS = {
    "swapped_zwj_before_al": re.compile(r"\u200D\u0DCA"),
    "zwnj_present": re.compile(r"\u200C"),
    "double_zwj": re.compile(r"\u200D\u200D"),
    "space_around_zwj": re.compile(r"(\s\u200D|\u200D\s)"),
    "stray_zwj_not_al_before": re.compile(r"[^\u0DCA]\u200D"),
    "rephaya_extra_zwj_seq": re.compile(r"\u0DBB\u0DCA\u200D\u0DBA"),
}

PARTICLE_YA_RE = re.compile(r"^[\u0D80-\u0DFF\u200D]+[\u0D9A-\u0DBA\u0DBC-\u0DC6]\u0DCA\u0DBA$")

EXPLICIT_RULES: dict[str, tuple[str, str]] = {
    # Missing ZWJ in Rakaranshaya (්ර -> ්‍ර)
    "ප්රෝපා": ("ප්‍රෝපා", "rakaranshaya_missing_zwj"),
    "ප්රොපා": ("ප්‍රොපා", "rakaranshaya_missing_zwj"),
    "ක්රිස්තුස්වහන්සේගේ": ("ක්‍රිස්තුස්වහන්සේගේ", "rakaranshaya_missing_zwj"),
    "ෆ්රෑන්ක්ලින්": ("ෆ්‍රෑන්ක්ලින්", "rakaranshaya_missing_zwj"),
    "ෆ්රොෆයිල්": ("ප්‍රොෆයිල්", "rakaranshaya_missing_zwj"),
    "යුක්රේනයේ": ("යුක්‍රේනයේ", "rakaranshaya_missing_zwj"),
    "යුක්රේන": ("යුක්‍රේන", "rakaranshaya_missing_zwj"),
    "යුක්රේනය": ("යුක්‍රේනය", "rakaranshaya_missing_zwj"),
    "ඩ්රැකියුලාගේ": ("ඩ්‍රැකියුලාගේ", "rakaranshaya_missing_zwj"),
    "බ්රේක්": ("බ්‍රේක්", "rakaranshaya_missing_zwj"),
    "ප්රස්නයක්": ("ප්‍රශ්නයක්", "rakaranshaya_missing_zwj"),
    "ප්රාප්ත": ("ප්‍රාප්ත", "rakaranshaya_missing_zwj"),
    "ඕල්ඩ්රින්": ("ඕල්ඩ්‍රින්", "rakaranshaya_missing_zwj"),
    "පියෙද්රා": ("පියෙද්‍රා", "rakaranshaya_missing_zwj"),
    "මෙච්ච්රයි": ("මෙච්චරයි", "rakaranshaya_typo"),
    "කොච්ච්රක්": ("කොච්චරක්", "rakaranshaya_typo"),
    "කොච්ච්ර": ("කොච්චර", "rakaranshaya_typo"),
    "වීර්රයෙනුත්": ("වීරයෙනුත්", "rakaranshaya_typo"),
    "ස්ර්ච්": ("සර්ච්", "rakaranshaya_typo"),
    "සුප්ර්නැචුරල්": ("සුපර්නැචුරල්", "rakaranshaya_typo"),
    "ශ්‍රි": ("ශ්‍රී", "rakaranshaya_spelling"),

    # Missing ZWJ in Yanshaya (්ය -> ්‍ය)
    "උද්යෝගයෙන්": ("උද්‍යෝගයෙන්", "yanshaya_missing_zwj"),
    "උද්යෝගිමත්": ("උද්‍යෝගිමත්", "yanshaya_missing_zwj"),
    "උද්යෝගයකින්": ("උද්‍යෝගයකින්", "yanshaya_missing_zwj"),
    "උද්යෝග": ("උද්‍යෝග", "yanshaya_missing_zwj"),
    "ව්යාප්තවාදයට": ("ව්‍යාප්තවාදයට", "yanshaya_missing_zwj"),
    "අද්යාත්මික": ("අධ්‍යාත්මික", "yanshaya_missing_zwj"),
    "විද්යාලෙකට": ("විද්‍යාලෙකට", "yanshaya_missing_zwj"),
    "අධ්යානපනයකින්": ("අධ්‍යාපනයකින්", "yanshaya_missing_zwj"),
    "සත්යක්මවේ": ("සත්‍යයක් ම වේ", "yanshaya_missing_zwj"),
    "අනිත්යවාදයට": ("අනිත්‍යවාදයට", "yanshaya_missing_zwj"),
    "මාධ්යවක්": ("මාධ්‍යයක්", "yanshaya_missing_zwj"),
    "නීත්යානුකූලව": ("නීත්‍යානුකූලව", "yanshaya_missing_zwj"),
    "අමනුෂ්යාගේ": ("අමනුෂ්‍යයාගේ", "yanshaya_missing_zwj"),
    "සෙල්ලිප්යක්": ("සෙල්ලිපියක්", "yanshaya_typo"),
    "බුද්ධ්යක්": ("බුද්ධියක්", "yanshaya_typo"),
    "කොච්ච්යට": ("කොච්චියට", "yanshaya_typo"),
    "බ්යිබලයේ": ("බයිබලයේ", "yanshaya_typo"),
    "ලොතරැය්යක්": ("ලොතරැයියක්", "yanshaya_typo"),
    "අය්යේ": ("අයියේ", "yanshaya_typo"),
    "අය්යලාට": ("අයියලාට", "yanshaya_typo"),
    "දෙය්යො": ("දෙයියො", "yanshaya_typo"),

    # Extra ZWJ in Rephaya (ර්‍ය -> ර්ය)
    "අයිශ්වර්‍යා": ("අයිශ්වර්යා", "rephaya_extra_zwj"),
    "ආචර්‍ය්‍යය": ("ආචාර්ය", "rephaya_extra_zwj"),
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

            for label, pat in STRUCTURAL_ZWJ_CHECKS.items():
                if pat.search(curr_txt):
                    error_types.add(label)

            tokens = curr_txt.split(" ")
            new_tokens = []
            for tok in tokens:
                if not tok:
                    new_tokens.append(tok)
                    continue
                lead, core, trail = split_punct(tok)
                if core in EXPLICIT_RULES:
                    repl, etype = EXPLICIT_RULES[core]
                    new_tok = f"{lead}{repl}{trail}"
                    new_tokens.append(new_tok)
                    missed_pairs.append(f"{tok} -> {new_tok}")
                    error_types.add(etype)
                elif PARTICLE_YA_RE.match(core):
                    repl = core[:-1] + " ය"
                    new_tok = f"{lead}{repl}{trail}"
                    new_tokens.append(new_tok)
                    missed_pairs.append(f"{tok} -> {new_tok}")
                    error_types.add("particle_spacing_yanshaya_like")
                else:
                    new_tokens.append(tok)

            suggested = " ".join(new_tokens)
            if error_types and (missed_pairs or suggested != curr_txt or any(p.search(curr_txt) for p in STRUCTURAL_ZWJ_CHECKS.values())):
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
    print(f"Flagged {len(out_df)} Rakaranshaya/Yanshaya/ZWJ rows -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Rakaranshaya, Yanshaya, Rephaya ZWJ, and ...්ය particle errors.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input transcript CSV files.")
    parser.add_argument("--output", type=Path, required=True, help="Output audit CSV path.")
    args = parser.parse_args()
    run_audit(args.inputs, args.output)
