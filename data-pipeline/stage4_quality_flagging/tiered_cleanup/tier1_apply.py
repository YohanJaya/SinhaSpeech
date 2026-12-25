import pandas as pd
import re
from collections import Counter

INPUT_FILES = {
    'train': 'train_transcripts_corrected.csv',
    'val': 'validation_transcripts_corrected.csv',
    'test': 'test_transcripts_corrected.csv',
}

OUTPUT_FILES = {
    'train': 'train_transcripts_tier1.csv',
    'val': 'validation_transcripts_tier1.csv',
    'test': 'test_transcripts_tier1.csv',
}

TOKEN_SPLIT_RE = re.compile(r'([\s\.,\?!;:\'"\(\)\[\]\-–—…/\\|@#$%^&*_+=~`<>“”‘’]+)')

# ZWJ regexes
KSHA_ZWJ_RE = re.compile(r'\u0d9a\u0dca\u200d\u0dc2')           # ක්‍ෂ -> ක්ෂ
STRAY_ZWJ_RE = re.compile(r'\u200d([^\u0dbb\u0dba])')           # remove ZWJ not before ර or ය
RAKAR_NO_ZWJ_RE = re.compile(r'([\u0d9a-\u0dc6]\u0dca)\u0dbb')  # add ZWJ for Rakaranshaya
YANSH_NO_ZWJ_RE = re.compile(r'([\u0d9a-\u0dc6]\u0dca)\u0dba')  # add ZWJ for Yanshaya

# Exact unambiguous spelling map
TIER1_SPELLING_MAP = {
    'ඉතිං': 'ඉතින්',
    'තියනවා': 'තියෙනවා',
    'තියන': 'තියෙන',
    'කථා': 'කතා',
}

summary = Counter()
changelog = []

def apply_tier1(text, split_name, row_idx):
    if pd.isna(text):
        return text
    orig = str(text)
    s = orig

    # 1. Remove ZWJ inside ක්‍ෂ -> ක්ෂ
    if KSHA_ZWJ_RE.search(s):
        cnt = len(KSHA_ZWJ_RE.findall(s))
        s = KSHA_ZWJ_RE.sub('ක්ෂ', s)
        summary[(split_name, 'ක්‍ෂ -> ක්ෂ')] += cnt

    # 2. Remove stray ZWJ not followed by ර or ය
    if STRAY_ZWJ_RE.search(s):
        cnt = len(STRAY_ZWJ_RE.findall(s))
        s = STRAY_ZWJ_RE.sub(r'\1', s)
        summary[(split_name, 'remove_stray_zwj')] += cnt

    # 3. Insert missing ZWJ in Rakaranshaya (consonant + ් + ර -> consonant + ් + ZWJ + ර)
    if RAKAR_NO_ZWJ_RE.search(s):
        cnt = len(RAKAR_NO_ZWJ_RE.findall(s))
        s = RAKAR_NO_ZWJ_RE.sub(r'\1' + '\u200d' + '\u0dbb', s)
        summary[(split_name, 'add_zwj_rakaranshaya')] += cnt

    # 4. Insert missing ZWJ in Yanshaya (consonant + ් + ය -> consonant + ් + ZWJ + ය)
    if YANSH_NO_ZWJ_RE.search(s):
        cnt = len(YANSH_NO_ZWJ_RE.findall(s))
        s = YANSH_NO_ZWJ_RE.sub(r'\1' + '\u200d' + '\u0dba', s)
        summary[(split_name, 'add_zwj_yanshaya')] += cnt

    # 5. Apply exact unambiguous spelling fixes
    tokens = TOKEN_SPLIT_RE.split(s)
    changed_tok = False
    for i, tok in enumerate(tokens):
        if tok in TIER1_SPELLING_MAP:
            new_tok = TIER1_SPELLING_MAP[tok]
            summary[(split_name, f"{tok} -> {new_tok}")] += 1
            tokens[i] = new_tok
            changed_tok = True
    if changed_tok:
        s = ''.join(tokens)

    if s != orig:
        changelog.append({
            'split': split_name,
            'row_index': row_idx,
            'before': orig,
            'after': s,
        })
    return s

print("=== TIER 1 CLEANUP SUMMARY ===")
total_modified = 0
for split_name, path in INPUT_FILES.items():
    df = pd.read_csv(path)
    col = 'text_corrected'
    new_col = [apply_tier1(val, split_name, i) for i, val in enumerate(df[col])]
    changed = sum(1 for a, b in zip(df[col].fillna('').astype(str), new_col) if a != b)
    total_modified += changed
    df[col] = new_col
    df.to_csv(OUTPUT_FILES[split_name], index=False)
    print(f"  {split_name:5s}: {changed:4d} / {len(df):6d} rows modified -> {OUTPUT_FILES[split_name]}")

pd.DataFrame(changelog).to_csv('tier1_changelog.csv', index=False)
print(f"  TOTAL: {total_modified:4d} rows modified -> tier1_changelog.csv\n")

all_rules = sorted(set(r for (_, r) in summary.keys()))
print(f"{'Rule':32s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}")
print("-" * 66)
for r in all_rules:
    tr = summary[('train', r)]
    va = summary[('val', r)]
    te = summary[('test', r)]
    print(f"{r:32s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}")