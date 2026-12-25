#!/usr/bin/env python3
"""
03_spelling_and_particle_normalization.py

Category: Colloquial Sinhala spellings, `උන`/`වුන` verb forms, and attached particles.

How errors are flagged:
Token-level dictionary lookup (preserving surrounding punctuation) applied to all
non-`librispeech` rows, targeting:
1. Standalone and compound `උන`/`වුන`/`උණ` -> `වුණ` forms (e.g., `සිදුවුන`, `බැරිඋනා`).
2. Common colloquial/spelling variants (`පුලුවන්` -> `පුළුවන්`, `උඔ` -> `උඹ`,
   `ලමයි` -> `ළමයි`, `පොලිසි` -> `පොලීසි`, `තත්ව` -> `තත්ත්ව`).
3. Shortened colloquial verb endings (`...නව` -> `...නවා`, `...නවද` -> `...නවා ද`,
   `...නවනම්` -> `...නවා නම්`, `...නවනේ` -> `...නවා නේ`).
4. Attached particles (`නොවේ` -> `නො වේ`, `වුවද` -> `වුව ද`, `කොහෙද` -> `කොහෙ ද`,
   `එකනම්` -> `එක නම්`, literary `...ය` verbs).
"""

import argparse
import re
from pathlib import Path
import pandas as pd

PUNCT_RE = re.compile(r"^([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)(.*?)([\.\,\?\!\'\"\(\)\:\;\-\—\–]*)$")

RULES: dict[str, str] = {
    # Standalone & compound වුන / උන / උණ -> වුණ variants
    "වුනා": "වුණා", "වුනේ": "වුණේ", "වුනත්": "වුණත්", "වුනොත්": "වුණොත්",
    "වුනාද": "වුණා ද", "වුනානම්": "වුණා නම්", "උනාද": "වුණා ද", "උණා": "වුණා",
    "පත්වුනා": "පත් වුණා", "එපාවුනා": "එපා වුණා", "ඇතිවුනා": "ඇති වුණා", "සිදුවුනා": "සිදු වුණා",
    "සිදුවුන": "සිදු වුණ", "බැරිවුනු": "බැරි වුණු", "බැරිඋනා": "බැරි වුණා", "නොවුන": "නොවුණ",
    "බිහිවුනු": "බිහි වුණු", "බැරිවුන": "බැරි වුණ", "බැරිඋන": "බැරි වුණ", "පැවිදිවුන": "පැවිදි වුණ",
    "කියවුනා": "කියවුණා", "හමුවුනාම": "හමු වුණා ම", "සැඟවුන": "සැඟවුණ", "විරුද්ධවුනා": "විරුද්ධ වුණා",
    "ලියවුනා": "ලියවුණා", "ලියවුන": "ලියවුණ", "රැස්වුනොත්": "රැස් වුණොත්", "බැරිවුනා": "බැරි වුණා",
    "නිපදවුනු": "නිපදවුණු", "තනිවුන": "තනි වුණ", "කඩවුන": "කඩ වුණ", "උදාවුනා": "උදා වුණා",
    "ඇලවුනොත්": "ඇලවුණොත්", "හම්බවුනු": "හම්බ වුණු", "හම්බවුන": "හම්බ වුණ", "සීමාවුන": "සීමා වුණ",
    "සිද්ධවුන": "සිද්ධ වුණ", "නොවුනානම්": "නොවුණා නම්", "ලක්වුනා": "ලක් වුණා", "නොවුනත්": "නොවුණත්",
    "එතකොටවුනත්": "එතකොට වුණත්", "පැවත්වුනු": "පැවැත්වුණු", "ඇතිවුනත්": "ඇති වුණත්",
    "වැඩිවුනාට": "වැඩි වුණාට", "වැඩිවුනානම්": "වැඩි වුණා නම්", "අහුවුනොත්": "අහු වුණොත්",
    "එකතුවුනු": "එකතු වුණු", "පිටවුනා": "පිට වුණා", "නැතිඋනොත්": "නැති වුණොත්", "කියවුනු": "කියවුණු",
    "ගැලවුනත්": "ගැලවුණත්", "අබසරණයඋනොත්": "අබසරණය වුණොත්", "ඇතිවුනාට": "ඇති වුණාට",
    "අඩුවුනොත්": "අඩු වුණොත්", "මතුවුනු": "මතු වුණු", "කතාවුනා": "කතා වුණා", "නැතිවුනු": "නැති වුණු",
    "ඇතිවුනොත්": "ඇති වුණොත්", "බැරිවුනොත්": "බැරි වුණොත්", "දිඋනු": "දියුණු", "රැඳවුනු": "රැඳවුණු",

    # පුලුවන් / උඔ / ලම / පොලිසි / තත්ව
    "පුලුවන්": "පුළුවන්", "පුලුවන්නම්": "පුළුවන් නම්", "පුලුවන්නෙ": "පුළුවන් නෙ",
    "පුලුවන්නේ": "පුළුවන් නේ", "පුලුවන්ලු": "පුළුවන් ලු",
    "උඔල": "උඹල", "උඔලගෙ": "උඹලගෙ", "උඔලා": "උඹලා", "උඔලත්": "උඹලත්",
    "ලමයි": "ළමයි", "ලමයා": "ළමයා", "ලමයින්": "ළමයින්", "ලමයෙක්": "ළමයෙක්",
    "පොලිසියට": "පොලීසියට", "පොලිසියේ": "පොලීසියේ", "පොලිසියෙන්": "පොලීසියෙන්",
    "පොලිසි": "පොලීසි", "පොලිසියත්": "පොලීසියත්",
    "තත්වයක්": "තත්ත්වයක්", "තත්වයන්": "තත්ත්වයන්", "තත්වයට": "තත්ත්වයට",
    "තත්වේ": "තත්ත්වේ", "තත්වෙට": "තත්ත්වෙට", "තත්වයේ": "තත්ත්වයේ",
    "තත්වයකට": "තත්ත්වයකට", "තත්වයන්ට": "තත්ත්වයන්ට", "තත්වෙ": "තත්ත්වෙ",
    "තත්වයයි": "තත්ත්වයයි", "තත්වයකි": "තත්ත්වයකි", "තත්වයක": "තත්ත්වයක",
    "හොදකරන්න": "හොඳ කරන්න", "හොදද": "හොඳ ද", "සහොදරයා": "සහෝදරයා",

    # Colloquial ...නව / ...නවද / ...නවනම් / ...නවනේ
    "මොනවද": "මොනවා ද", "තියෙනවද": "තියෙනවා ද", "ඉන්නවද": "ඉන්නවා ද",
    "වෙනවද": "වෙනවා ද", "දන්නවද": "දන්නවා ද", "තියනවද": "තියෙනවා ද",
    "කරනවද": "කරනවා ද", "දෙනවද": "දෙනවා ද", "කියනවද": "කියනවා ද",
    "යනවද": "යනවා ද", "හිතනවද": "හිතනවා ද", "පේනවද": "පේනවා ද",
    "ගන්නවද": "ගන්නවා ද", "දානවද": "දානවා ද", "වටිනවද": "වටිනවා ද",
    "එනවද": "එනවා ද", "තේරෙනවද": "තේරෙනවා ද", "මරනවද": "මරනවා ද", "බනිනවද": "බනිනවා ද",
    "ඉන්නවනම්": "ඉන්නවා නම්", "කියනවනම්": "කියනවා නම්", "තියෙනවනම්": "තියෙනවා නම්",
    "කරනවනම්": "කරනවා නම්", "දෙනවනම්": "දෙනවා නම්", "තියනවනම්": "තියෙනවා නම්",
    "වෙනවනම්": "වෙනවා නම්", "දානවනම්": "දානවා නම්", "දන්නවනම්": "දන්නවා නම්",
    "ගන්නවනම්": "ගන්නවා නම්", "එනවනම්": "එනවා නම්", "තියනවනේ": "තියෙනවා නේ",
    "කියනවනේ": "කියනවා නේ", "හිතෙනවනේ": "හිතෙනවා නේ", "දකිනවනේ": "දකිනවා නේ",
    "විසඳෙනවනම්": "විසඳෙනවා නම්",
    "ඉල්ලනව": "ඉල්ලනවා", "හැදෙනව": "හැදෙනවා", "වහිනව": "වහිනවා",
    "මැකෙනව": "මැකෙනවා", "අඬනව": "අඬනවා", "ලැබෙනව": "ලැබෙනවා",
    "බලපානව": "බලපානවා", "යොදාගන්නව": "යොදාගන්නවා", "හිමිවෙනව": "හිමි වෙනවා",
    "ඉවසනව": "ඉවසනවා", "හදනව": "හදනවා", "වදිනව": "වදිනවා",
    "එළඹෙනව": "එළඹෙනවා", "පාවෙනව": "පාවෙනවා", "දමනව": "දමනවා",
    "ගිලිහෙනව": "ගිලිහෙනවා", "පිලිගන්නව": "පිළිගන්නවා", "බාරගන්නව": "බාරගන්නවා",
    "තෙරපෙනව": "තෙරපෙනවා", "දකිනව": "දකිනවා", "ගැළපෙනව": "ගැළපෙනවා",
    "වටිනව": "වටිනවා", "රිංගනව": "රිංගනවා",

    # Particles & literary verb + ය
    "නොවේ": "නො වේ", "නොවේද": "නො වේ ද", "වුවද": "වුව ද", "කොහෙද": "කොහෙ ද",
    "මොනාද": "මොනා ද", "තිබුණද": "තිබුණ ද", "එකනම්": "එක නම්", "හිටියනම්": "හිටිය නම්",
    "මේකනම්": "මේක නම්", "එසේනම්": "එසේ නම්", "කලානම්": "කළා නම්", "ගැනනම්": "ගැන නම්",
    "නොහැකිය": "නොහැකි ය", "සිටියාය": "සිටියා ය", "කෙළේය": "කෙළේ ය",
    "පැවසුවේය": "පැවසුවේ ය", "නොකළේය": "නොකළේ ය", "විචාළේය": "විචාළේ ය",
    "විමසුවේය": "විමසුවේ ය", "ගියාය": "ගියා ය", "ප්‍රයෝජනවත්ය": "ප්‍රයෝජනවත් ය",
}


def split_punct(tok: str) -> tuple[str, str, str]:
    m = PUNCT_RE.match(tok)
    if not m:
        return "", tok, ""
    return m.group(1), m.group(2), m.group(3)


def classify_rule(ow: str, cw: str) -> str:
    if " " in cw and cw.replace(" ", "") == ow:
        return "particle_spacing"
    if " " in cw:
        return "spelling_and_particle_spacing"
    return "spelling_normalization"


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
                if core in RULES:
                    repl = RULES[core]
                    new_tok = f"{lead}{repl}{trail}"
                    new_tokens.append(new_tok)
                    missed_pairs.append(f"{tok} -> {new_tok}")
                    error_types.add(classify_rule(core, repl))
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
    print(f"Flagged {len(out_df)} spelling/particle rows -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Sinhala spelling variants and attached particles.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="Input transcript CSV files.")
    parser.add_argument("--output", type=Path, required=True, help="Output audit CSV path.")
    args = parser.parse_args()
    run_audit(args.inputs, args.output)
