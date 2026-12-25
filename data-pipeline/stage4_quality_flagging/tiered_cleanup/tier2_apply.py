from collections import Counter
import pandas as pd

INPUT_FILES = {
    'train': 'train_transcripts_tier1.csv',
    'val': 'validation_transcripts_tier1.csv',
    'test': 'test_transcripts_tier1.csv',
}

OUTPUT_FILES = {
    'train': 'train_transcripts_tier1_tier2.csv',
    'val': 'validation_transcripts_tier1_tier2.csv',
    'test': 'test_transcripts_tier1_tier2.csv',
}

# Ordered longest-first where overlaps are possible
TIER2_SPACING_RULES = [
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
changelog = []


def apply_tier2(text, split_name, row_idx):
  if pd.isna(text):
    return text
  orig = str(text)
  s = orig

  for wrong, standard in TIER2_SPACING_RULES:
    if wrong in s:
      cnt = s.count(wrong)
      s = s.replace(wrong, standard)
      summary[(split_name, f'{wrong} -> {standard}')] += cnt

  if s != orig:
    changelog.append({
        'split': split_name,
        'row_index': row_idx,
        'before': orig,
        'after': s,
    })
  return s


print('=== TIER 2 CLEANUP SUMMARY (applied on top of Tier 1) ===')
total_modified = 0
for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  col = 'text_corrected'
  new_col = [apply_tier2(val, split_name, i) for i, val in enumerate(df[col])]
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

pd.DataFrame(changelog).to_csv('tier2_changelog.csv', index=False)
print(f'  TOTAL: {total_modified:4d} rows modified -> tier2_changelog.csv\n')

print(
    f"{'Rule':36s} | {'train':>6s} | {'val':>5s} | {'test':>5s} | {'TOTAL':>6s}"
)
print('-' * 70)
for wrong, standard in TIER2_SPACING_RULES:
  r = f'{wrong} -> {standard}'
  tr = summary[('train', r)]
  va = summary[('val', r)]
  te = summary[('test', r)]
  print(f'{r:36s} | {tr:6d} | {va:5d} | {te:5d} | {tr+va+te:6d}')