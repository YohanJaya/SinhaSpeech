"""
Scan dataset for incorrect වුණා / වුණේ verb forms and produce a hit CSV.
Based on the manual correction table provided.
"""

import re
import os
import gc
import pyarrow.parquet as pq
import pyarrow as pa
import pandas as pd

DATA_DIR = "/home/yohan-jayasinghe/Data/SinaSpeechData"
OUT_PATH = "/home/yohan-jayasinghe/Documents/GIt_Repos/SinhaSpeech/SinSpeech_qa/scan_results/vuna_forms_hits.csv"
SPLITS   = ["train", "validation", "test"]

# ---------------------------------------------------------------------------
# Full correction table (original -> correction)
# ---------------------------------------------------------------------------
CORRECTIONS = {
    # 1. Core forms
    "උනා":      "වුණා",
    "උණා":      "වුණා",
    "වුනා":     "වුණා",
    "උනේ":      "වුණේ",
    "උණේ":      "වුණේ",
    "වුනේ":     "වුණේ",
    "උනු":      "වුණු",
    "උණු":      "වුණු",
    "වුනු":     "වුණු",
    "උන":       "වුණ",
    "වුන":      "වුණ",
    "උනි":      "වුණි",
    "උණි":      "වුණි",
    "උනී":      "වුණී",
    "උණී":      "වුණී",
    "වුනි":     "වුණි",
    "උනාය":     "වුණා ය",
    "උණාය":     "වුණා ය",
    "වුනාය":    "වුණා ය",
    "උනේය":     "වුණේ ය",
    "උණේය":     "වුණේ ය",
    "වුනේය":    "වුණේ ය",
    "උනෙමි":    "වුණෙමි",
    "උණෙමි":    "වුණෙමි",
    "වුනෙමි":   "වුණෙමි",
    "උනෙමු":    "වුණෙමු",
    "උණෙමු":    "වුණෙමු",
    "වුනෙමු":   "වුණෙමු",

    # 2. Temporal / conditional / concessive
    "උනාම":     "වුණා ම",
    "උණාම":     "වුණා ම",
    "වුනාම":    "වුණා ම",
    "උනා ම":    "වුණා ම",
    "උණා ම":    "වුණා ම",
    "වුනා ම":   "වුණා ම",
    "උනහම":     "වුණහම",
    "උණහම":     "වුණහම",
    "වුනහම":    "වුණහම",
    "උනහ ම":    "වුණහම",
    "උණහ ම":    "වුණහම",
    "වුනහ ම":   "වුණහම",
    "වුණහ ම":   "වුණහම",
    "උනොත්":    "වුණොත්",
    "උණොත්":    "වුණොත්",
    "වුනොත්":   "වුණොත්",
    "උනොතින්":  "වුණොතින්",
    "උණොතින්":  "වුණොතින්",
    "වුනොතින්": "වුණොතින්",
    "උනාට":     "වුණාට",
    "උණාට":     "වුණාට",
    "වුනාට":    "වුණාට",
    "උනත්":     "වුණත්",
    "උණත්":     "වුණත්",
    "වුනත්":    "වුණත්",
    "උනානම්":   "වුණා නම්",
    "උණානම්":   "වුණා නම්",
    "වුනානම්":  "වුණා නම්",
    "උනේනම්":   "වුණේ නම්",
    "උණේනම්":   "වුණේ නම්",
    "වුනේනම්":  "වුණේ නම්",

    # 3. Particle combinations
    "උනාද":     "වුණා ද",
    "උණාද":     "වුණා ද",
    "වුනාද":    "වුණා ද",
    "උනේද":     "වුණේ ද",
    "උණේද":     "වුණේ ද",
    "වුනේද":    "වුණේ ද",
    "උනාලු":    "වුණා ලු",
    "උණාලු":    "වුණා ලු",
    "වුනාලු":   "වුණා ලු",
    "උනේලු":    "වුණේ ලු",
    "උණේලු":    "වුණේ ලු",
    "වුනේලු":   "වුණේ ලු",
    "උනානේ":    "වුණා නේ",
    "උණානේ":    "වුණා නේ",
    "වුනානේ":   "වුණා නේ",
    "උනේනේ":    "වුණේ නේ",
    "උණේනේ":    "වුණේ නේ",
    "වුනේනේ":   "වුණේ නේ",
    "උනේම":     "වුණේ ම",
    "උණේම":     "වුණේ ම",
    "වුනේම":    "වුණේ ම",
    "උනාමත්":   "වුණා මත්",
    "උණාමත්":   "වුණා මත්",
    "වුනාමත්":  "වුණා මත්",
    "උනහමත්":   "වුණහමත්",
    "උණහමත්":   "වුණහමත්",
    "වුනහමත්":  "වුණහමත්",
    "උනේවත්":   "වුණේවත්",
    "උණේවත්":   "වුණේවත්",
    "වුනේවත්":  "වුණේවත්",

    # 4. Common compound verbs
    "සිදුවුනා":  "සිදු වුණා",
    "සිදුඋනා":   "සිදු වුණා",
    "සිද්දඋනා":  "සිද්ධ වුණා",
    "සිද්ධඋනා":  "සිද්ධ වුණා",
    "හම්බවුනා":  "හම්බ වුණා",
    "හම්බුනා":   "හම්බ වුණා",
    "හම්බඋනා":   "හම්බ වුණා",
    "අහුවුනා":   "අහු වුණා",
    "අහුඋනා":    "අහු වුණා",
    "අහුඋණා":    "අහු වුණා",
    "ඇතිවුනා":   "ඇති වුණා",
    "ඇතිඋනා":    "ඇති වුණා",
    "නැතිවුනා":  "නැති වුණා",
    "නැතිඋනා":   "නැති වුණා",
    "පත්වුනා":   "පත් වුණා",
    "පත්උනා":    "පත් වුණා",
    "බිහිවුනා":  "බිහි වුණා",
    "බිහිඋනා":   "බිහි වුණා",
    "එකතුවුනා":  "එකතු වුණා",
    "එකතුඋනා":   "එකතු වුණා",
}

# Words that must NOT be matched standalone (homograph traps)
# These are legitimate Sinhala words unrelated to වුණා
SKIP_STANDALONE = {"උණ", "උනා"}  # context-dependent — handled below

# For "උණ" only skip if followed by රෝගය/ගස or preceded by nothing (noun context)
# For "උනා" only skip if it's the unfastening verb — rare, so we keep it but flag it

# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def word_in_text(word, text):
    pattern = r'(?<!\S)' + re.escape(word) + r'(?!\S)'
    return bool(re.search(pattern, text))

def is_noun_context(word, text):
    """Return True if this token is likely the noun/adjective form, not the verb."""
    if word == "උණ":
        # Skip if "උණ රෝගය", "උණ ගස", "උණු" adjacent
        if re.search(r'උණ\s+(රෝගය|ගස|කෑම|දිය)', text):
            return True
    return False

rows = []
for split in SPLITS:
    path = os.path.join(DATA_DIR, f"{split}.parquet")
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    offset = 0
    print(f"Scanning {split} ({total} rows)...")

    for batch in pf.iter_batches(batch_size=10000, columns=["text", "source_dataset"]):
        tbl = pa.Table.from_batches([batch])
        df = tbl.to_pandas()

        for _, row in df.iterrows():
            text = str(row["text"])
            source = row["source_dataset"]
            tokens = set(re.split(r'\s+', text.strip()))

            for token in tokens:
                if token in CORRECTIONS:
                    corrected = CORRECTIONS[token]
                    # Skip noun contexts
                    if is_noun_context(token, text):
                        continue
                    rows.append({
                        "original_word":  token,
                        "corrected_word": corrected,
                        "split":          split,
                        "source_dataset": source,
                        "transcript":     text,
                    })

        offset += len(df)
        del batch, tbl, df
        gc.collect()

    print(f"  Done. Running total hits: {len(rows)}")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_df = pd.DataFrame(rows, columns=[
    "original_word", "corrected_word", "split", "source_dataset", "transcript"
]).drop_duplicates().reset_index(drop=True)

out_df.to_csv(OUT_PATH, index=False)
print(f"\nSaved {len(out_df)} rows to {OUT_PATH}")
print("\nBreakdown by source:")
print(out_df["source_dataset"].value_counts().to_string())
print("\nTop original words:")
print(out_df["original_word"].value_counts().head(15).to_string())
