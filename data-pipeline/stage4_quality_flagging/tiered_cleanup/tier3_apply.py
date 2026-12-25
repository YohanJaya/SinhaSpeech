import re
from collections import Counter
import pandas as pd

INPUT_FILES = {
    'train': 'train_transcripts_tier1_tier2.csv',
    'val': 'validation_transcripts_tier1_tier2.csv',
    'test': 'test_transcripts_tier1_tier2.csv',
}

OUTPUT_FILES = {
    'train': 'train_transcripts_tier1_tier2_tier3.csv',
    'val': 'validation_transcripts_tier1_tier2_tier3.csv',
    'test': 'test_transcripts_tier1_tier2_tier3.csv',
}

TOKEN_SPLIT_RE = re.compile(
    r'([\s\.,\?!;:\'"\(\)\[\]\-–—…/\\|@#$%^&*_+=~`<>“”‘’]+)'
)

# Longest phrase first so 'එක පාරට ම' is replaced before 'එක පාරට'
TIER3_PHRASES = [
    ('බලන කොට', 'බලනකොට'),
    ('එක පාරට ම', 'එකපාරටම'),
    ('එක පාරට', 'එකපාරට'),
]

TIER3_WORDS = {
    'විදියට': 'විදිහට',
    'ස්තුතියි': 'ස්තූතියි',
}

summary = Counter()
changelog = []


def apply_tier3(text, split_name, row_idx):
  if pd.isna(text):
    return text
  orig = str(text)
  s = orig

  # 1. Apply phrase replacements first
  for wrong_p, std_p in TIER3_PHRASES:
    if wrong_p in s:
      cnt = s.count(wrong_p)
      s = s.replace(wrong_p, std_p)
      summary[(split_name, f'{wrong_p} -> {std_p}')] += cnt

  # 2. Apply exact token replacements
  tokens = TOKEN_SPLIT_RE.split(s)
  changed_tok = False
  for i, tok in enumerate(tokens):
    if tok in TIER3_WORDS:
      new_tok = TIER3_WORDS[tok]
      summary[(split_name, f'{tok} -> {new_tok}')] += 1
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


print('=== TIER 3 CLEANUP SUMMARY (applied on top of Tier 1 + Tier 2) ===')
total_modified = 0
for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  col = 'text_corrected'
  new_col = [apply_tier3(val, split_name, i) for i, val in enumerate(df[col])]
  changed = sum(
      1 for a, b in zip(df[col].fillna('').astype(str), new_col) if a != b
  )
  total_modified += changed
  df[col] = new_col
  df.to_csv(OUTPUT_FILES[split_name], index=False)
  print(
      f'  {split_name:5s}: {changed:4d} / {len(df):6d} rows modified ->'
      f' {OUTPUT_FILES[split_name]}'
  )

pd.DataFrame(changelog).to_csv('tier3_changelog.csv', index=False)
print(f'  TOTAL: {total_modified:4d} rows modified -> tier3_changelog.csv\n')

all_rules = [f'{a} -> {b}' for a, b in TIER3_PHRASES] + [
    f'{k} -> {v}' for k, v in TIER3_WORDS.items()
]
print(
    f"{'Rule':30s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}"
)
print('-' * 64)
for r in all_rules:
  tr = summary[('train', r)]
  va = summary[('val', r)]
  te = summary[('test', r)]
  print(f'{r:30s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}')