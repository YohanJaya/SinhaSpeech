import re
from collections import Counter
import pandas as pd

INPUT_FILES = {
    'train': 'train_transcripts_tier1_tier2_tier3_tier4.csv',
    'val': 'validation_transcripts_tier1_tier2_tier3_tier4.csv',
    'test': 'test_transcripts_tier1_tier2_tier3_tier4.csv',
}

PATTERNS = {
    'vowel_sign_at_start_of_word': re.compile(
        r'(?<!\S)[\u0dcf-\u0ddf\u0df2-\u0df3]'
    ),
    'double_vowel_sign': re.compile(r'[\u0dcf-\u0ddf]{2,}'),
    'double_hal_lakuna': re.compile(r'\u0dca\u0dca'),
    'hal_at_start_of_word': re.compile(r'(?<!\S)\u0dca'),
    'comma_number': re.compile(r'\b\d{1,3}(?:,\d{3})+\b'),
    'safe_leading_zero': re.compile(r'(?<![\d,])0\d{1,2}(?:\.\d+)?(?!\d)'),
}

summary = Counter()
flagged_rows = []

for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  texts = df['text_corrected'].fillna('').astype(str)

  for idx, text in enumerate(texts):
    issues = []
    for name, pat in PATTERNS.items():
      matches = [
          m.group(0)
          for m in pat.finditer(text)
          if not (name == 'safe_leading_zero' and len(m.group(0)) >= 8)
      ]
      if matches:
        summary[(split_name, name)] += len(matches)
        issues.append(f'{name}: {matches}')

    if issues:
      flagged_rows.append({
          'split': split_name,
          'row_index': idx,
          'issues': '; '.join(issues),
          'text': text,
      })

print(
    f"{'Pattern':30s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}"
)
print('-' * 64)
for name in PATTERNS:
  tr = summary[('train', name)]
  va = summary[('val', name)]
  te = summary[('test', name)]
  print(f'{name:30s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}')

pd.DataFrame(flagged_rows).to_csv('tier5_flagged_report.csv', index=False)
print(f'\nSaved {len(flagged_rows)} flagged rows to tier5_flagged_report.csv')