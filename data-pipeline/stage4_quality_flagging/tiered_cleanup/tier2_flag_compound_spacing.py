from collections import Counter
import pandas as pd

INPUT_FILES = {
    'train': 'train_transcripts_tier1.csv',
    'val': 'validation_transcripts_tier1.csv',
    'test': 'test_transcripts_tier1.csv',
}

# Compound spacing pairs to check: (wrong_variant, standard_variant)
# Extend this list with any additional compound splits/joins from your audit
TIER2_SPACING_PAIRS = [
    ('බුදුදහම', 'බුදු දහම'),
    ('ඇතිකර', 'ඇති කර'),
    ('සිදුනො වේ', 'සිදුනොවේ'),
    ('වගකිව යුතු', 'වගකිවයුතු'),
    ('ක්‍රියා කළ', 'ක්‍රියාකළ'),
    ('අවදි වන්න', 'අවදිවන්න'),
    ('පුරුදු වන්න', 'පුරුදුවන්න'),
    ('ප්‍රාග් ධනය', 'ප්‍රාග්ධනය'),
]

summary = Counter()
flagged_rows = []

for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  texts = df['text_corrected'].fillna('').astype(str)

  for idx, text in enumerate(texts):
    issues = []
    for wrong, standard in TIER2_SPACING_PAIRS:
      if wrong in text:
        cnt = text.count(wrong)
        rule_name = f'{wrong} -> {standard}'
        summary[(split_name, rule_name)] += cnt
        issues.append(f'{rule_name} ({cnt})')

    if issues:
      flagged_rows.append({
          'split': split_name,
          'row_index': idx,
          'issues': '; '.join(issues),
          'text': text,
      })

print(
    f"{'Rule':36s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}"
)
print('-' * 70)
for wrong, standard in TIER2_SPACING_PAIRS:
  r = f'{wrong} -> {standard}'
  tr = summary[('train', r)]
  va = summary[('val', r)]
  te = summary[('test', r)]
  print(f'{r:36s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}')

pd.DataFrame(flagged_rows).to_csv('tier2_flagged_report.csv', index=False)
print(f'\nSaved {len(flagged_rows)} flagged rows to tier2_flagged_report.csv')