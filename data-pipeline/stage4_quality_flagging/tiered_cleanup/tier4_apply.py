from collections import Counter
import re
import pandas as pd

INPUT_FILES = {
    "train": "train_transcripts_tier1_tier2_tier3.csv",
    "val": "validation_transcripts_tier1_tier2_tier3.csv",
    "test": "test_transcripts_tier1_tier2_tier3.csv",
}

OUTPUT_FILES = {
    "train": "train_transcripts_tier1_tier2_tier3_tier4.csv",
    "val": "validation_transcripts_tier1_tier2_tier3_tier4.csv",
    "test": "test_transcripts_tier1_tier2_tier3_tier4.csv",
}

TOKEN_SPLIT_RE = re.compile(
    r'([\s\.,\?!;:\'"\(\)\[\]\-–—…/\\|@#$%^&*_+=~`<>“”‘’]+)'
)

# Phrase rules applied first so 'ඒ ලෙවල්' becomes 'A/L' before standalone 'ලෙවල්'
PHRASE_RULES = [
    ("ඒ ලෙවල්", "A/L"),
]

# 15 exact-word rules (නොකියා intentionally excluded)
EXACT_WORD_RULES = {
    "ෆෝන්": "phone",
    "බිස්නස්": "business",
    "ඔෆිස්": "office",
    "කෝල්": "call",
    "ප්ලෑන්": "plan",
    "කාඩ්": "card",
    "පාස්": "pass",
    "ලෙවල්": "level",
    "අප්සෙට්": "upset",
    "රිපෝට්": "report",
    "ක්‍රෙඩිට්": "credit",
    "කොම්පැනිය": "company",
    "ඩෙල්ටා": "delta",
    "ප්‍රැක්ටිස්": "practice",
    "කම්ප්ලීට්": "complete",
}

summary_counts = Counter()
changelog = []


def apply_tier4(text, split_name, row_idx):
  if pd.isna(text):
    return text
  orig = str(text)
  s = orig

  for old_p, new_p in PHRASE_RULES:
    if old_p in s:
      cnt = s.count(old_p)
      s = s.replace(old_p, new_p)
      summary_counts[(split_name, f"{old_p} -> {new_p}")] += cnt

  tokens = TOKEN_SPLIT_RE.split(s)
  changed_tok = False
  for i, tok in enumerate(tokens):
    if tok in EXACT_WORD_RULES:
      new_tok = EXACT_WORD_RULES[tok]
      summary_counts[(split_name, f"{tok} -> {new_tok}")] += 1
      tokens[i] = new_tok
      changed_tok = True
  if changed_tok:
    s = "".join(tokens)

  if s != orig:
    changelog.append({
        "split": split_name,
        "row_index": row_idx,
        "before": orig,
        "after": s,
    })
  return s


print("=== TIER 4 ENGLISH TRANSLITERATION CLEANUP SUMMARY ===")
total_modified = 0
for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  col = "text_corrected"
  new_col = [apply_tier4(val, split_name, i) for i, val in enumerate(df[col])]
  changed = sum(
      1 for a, b in zip(df[col].fillna("").astype(str), new_col) if a != b
  )
  total_modified += changed
  df[col] = new_col
  df.to_csv(OUTPUT_FILES[split_name], index=False)
  print(
      f"  {split_name:5s}: {changed:4d} / {len(df):6d} rows modified ->"
      f" {OUTPUT_FILES[split_name]}"
  )

pd.DataFrame(changelog).to_csv("tier4_changelog.csv", index=False)
print(f"  TOTAL: {total_modified:4d} rows modified -> tier4_changelog.csv\n")

rules_order = [f"{a} -> {b}" for a, b in PHRASE_RULES] + [
    f"{k} -> {v}" for k, v in EXACT_WORD_RULES.items()
]
print(
    f"{'Rule':28s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}"
)
print("-" * 62)
for r in rules_order:
  tr = summary_counts[("train", r)]
  va = summary_counts[("val", r)]
  te = summary_counts[("test", r)]
  print(f"{r:28s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}")