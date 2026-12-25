import pandas as pd
import re
from collections import Counter

INPUT_FILES = {
    'train': 'train_transcripts_corrected.csv',
    'val': 'validation_transcripts_corrected.csv',
    'test': 'test_transcripts_corrected.csv',
}

TOKEN_SPLIT_RE = re.compile(r'([\s\.,\?!;:\'"\(\)\[\]\-–—…/\\|@#$%^&*_+=~`<>“”‘’]+)')

# 1. ZWJ patterns to flag
ZWJ_PATTERNS = {
    'ksha_with_zwj (ක්‍ෂ)': re.compile(r'\u0d9a\u0dca\u200d\u0dc2'),
    'stray_zwj_non_ra_ya': re.compile(r'\u200d[^\u0dbb\u0dba]'),
    'rakaranshaya_missing_zwj (e.g. ප්‍ර/ක්‍ර/ත්‍ර)': re.compile(r'[\u0d9a-\u0dc6]\u0dca\u0dbb'),
    'yanshaya_missing_zwj (e.g. ව්‍ය/ක‍්‍ය)': re.compile(r'[\u0d9a-\u0dc6]\u0dca\u0dba'),
}

# 2. Unambiguous spelling variants to flag
TIER1_SPELLING_MAP = {
    'ඉතිං': 'ඉතින්',
    'තියනවා': 'තියෙනවා',
    'තියන': 'තියෙන',
    'කථා': 'කතා',
}

summary = Counter()
flagged_rows = []

for split_name, path in INPUT_FILES.items():
    df = pd.read_csv(path)
    col = 'text_corrected'
    texts = df[col].fillna('').astype(str)

    for idx, text in enumerate(texts):
        issues = []

        # Check ZWJ regex patterns
        for name, pat in ZWJ_PATTERNS.items():
            matches = pat.findall(text)
            if matches:
                summary[(split_name, name)] += len(matches)
                issues.append(f"{name} ({len(matches)})")

        # Check exact spelling variants
        tokens = TOKEN_SPLIT_RE.split(text)
        for tok in tokens:
            if tok in TIER1_SPELLING_MAP:
                rule_name = f"spelling ({tok} -> {TIER1_SPELLING_MAP[tok]})"
                summary[(split_name, rule_name)] += 1
                issues.append(rule_name)

        if issues:
            flagged_rows.append({
                'split': split_name,
                'row_index': idx,
                'issues': '; '.join(issues),
                'text': text,
            })

# Print summary table
all_rules = sorted(set(r for (_, r) in summary.keys()))
print(f"{'Rule':48s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}")
print("-" * 80)
for r in all_rules:
    tr = summary[('train', r)]
    va = summary[('val', r)]
    te = summary[('test', r)]
    print(f"{r:48s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}")

pd.DataFrame(flagged_rows).to_csv('tier1_flagged_report.csv', index=False)
print(f"\nSaved {len(flagged_rows)} flagged rows to tier1_flagged_report.csv")