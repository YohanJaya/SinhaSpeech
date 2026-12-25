import re
from collections import Counter
import pandas as pd

INPUT_FILES = {
    'train': 'train_transcripts_tier1_tier2.csv',
    'val': 'validation_transcripts_tier1_tier2.csv',
    'test': 'test_transcripts_tier1_tier2.csv',
}

TOKEN_SPLIT_RE = re.compile(
    r'([\s\.,\?!;:\'"\(\)\[\]\-–—…/\\|@#$%^&*_+=~`<>“”‘’]+)'
)

# Definite Tier 3 pairs: (non_standard_variant, standard_variant)
TIER3_PHRASES = [
    ('බලන කොට', 'බලනකොට'),
    ('එක පාරට ම', 'එකපාරටම'),  # check longest first
    ('එක පාරට', 'එකපාරට'),
]

TIER3_WORDS = {
    'විදියට': 'විදිහට',
    'ස්තුතියි': 'ස්තූතියි',
}

summary = Counter()
flagged_rows = []

for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  texts = df['text_corrected'].fillna('').astype(str)

  for idx, text in enumerate(texts):
    issues = []

    # Check phrase variants (avoid double-counting 'එක පාරට' inside 'එක පාරට ම')
    temp = text
    for wrong_p, std_p in TIER3_PHRASES:
      if wrong_p in temp:
        cnt = temp.count(wrong_p)
        temp = temp.replace(wrong_p, std_p)
        rule_name = f'{wrong_p} -> {std_p}'
        summary[(split_name, rule_name)] += cnt
        issues.append(f'{rule_name} ({cnt})')

    # Check exact word variants
    tokens = TOKEN_SPLIT_RE.split(text)
    for tok in tokens:
      if tok in TIER3_WORDS:
        rule_name = f'{tok} -> {TIER3_WORDS[tok]}'
        summary[(split_name, rule_name)] += 1
        issues.append(rule_name)

    if issues:
      flagged_rows.append({
          'split': split_name,
          'row_index': idx,
          'issues': '; '.join(issues),
          'text': text,
      })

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

pd.DataFrame(flagged_rows).to_csv('tier3_flagged_report.csv', index=False)
print(f'\nSaved {len(flagged_rows)} flagged rows to tier3_flagged_report.csv')