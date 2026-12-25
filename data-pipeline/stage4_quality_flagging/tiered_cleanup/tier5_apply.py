from collections import Counter
import re
import pandas as pd

INPUT_FILES = {
    'train': 'train_transcripts_tier1_tier2_tier3_tier4.csv',
    'val': 'validation_transcripts_tier1_tier2_tier3_tier4.csv',
    'test': 'test_transcripts_tier1_tier2_tier3_tier4.csv',
}

OUTPUT_FILES = {
    'train': 'train_transcripts_tier1_to_tier5_v2.csv',
    'val': 'validation_transcripts_tier1_to_tier5_v2.csv',
    'test': 'test_transcripts_tier1_to_tier5_v2.csv',
}

COMMA_NUM_RE = re.compile(r'\b(\d{1,3}),(\d{3})\b')
LEADING_ZERO_RE = re.compile(r'(?<![\d,])0(\d{1,2}(?:\.\d+)?)(?!\d)')
IDENT_DOUBLE_VS_RE = re.compile(r'([\u0dcf-\u0ddf])\1+')

EXACT_SUBSTRINGS = [
    # Legacy ෙ-prefix words
    ('ෙසෙලයකම', 'සෛලයකම'),
    ('ෙඖෂධයක්', 'ඖෂධයක්'),
    ('ෙව්වා', 'වේවා'),
    ('ෙමෟර්ය', 'මෞර්ය'),
    ('ෙද්ම', 'දේම'),
    ('ෙනාහැකි', 'නොහැකි'),
    # Mixed / residual double-vowel typos (Tier 5 + v2)
    ('ලොතරැුයි', 'ලොතරැයි'),
    ('මෙි', 'මේ'),
    ('75 00ක්', '7500ක්'),
    ('ගැසීි', 'ගැසී'),
    ('විෙරා්ධී', 'විරෝධී'),
    ('යන්ෙනත්', 'යන්නෙත්'),
    ('දුක්ඛාදීි', 'දුක්ඛාදී'),
    ('හැදුෙව්', 'හැදුවේ'),
    ('බැෙඳන', 'බැඳෙන'),
    ('නොෟකාවට', 'නෞකාවට'),
    ('සිගරැුට්', 'සිගරැට්'),
    ('රැුලි', 'රැලි'),
    ('ජීිවත්', 'ජීවත්'),
    ('සුවිශේෂීි', 'සුවිශේෂී'),
]

summary = Counter()
changelog = []


def apply_tier5(text, split_name, row_idx):
  if pd.isna(text):
    return text
  orig = str(text)
  s = orig

  # 1. Comma-formatted numbers FIRST (e.g., 50,000 -> 50000)
  def _fix_comma(m):
    summary[(split_name, 'comma_number')] += 1
    return m.group(1) + m.group(2)

  s = COMMA_NUM_RE.sub(_fix_comma, s)

  # 2. Safe leading-zero stripping (skip phone numbers >= 8 chars)
  def _fix_lz(m):
    if len(m.group(0)) >= 8:
      return m.group(0)
    summary[(split_name, 'leading_zero')] += 1
    return m.group(1)

  s = LEADING_ZERO_RE.sub(_fix_lz, s)

  # 3. Exact substring fixes (legacy ෙ-prefix + mixed double vowels + 75 00ක්)
  for bad, good in EXACT_SUBSTRINGS:
    if bad in s:
      summary[(split_name, f'{bad} -> {good}')] += s.count(bad)
      s = s.replace(bad, good)

  # 4. Consecutive identical vowel signs (e.g., ිි -> ි)
  def _fix_dup_vs(m):
    summary[(split_name, 'duplicate_vowel_sign')] += 1
    return m.group(1)

  s = IDENT_DOUBLE_VS_RE.sub(_fix_dup_vs, s)

  if s != orig:
    changelog.append({
        'split': split_name,
        'row_index': row_idx,
        'before': orig,
        'after': s,
    })
  return s


print('=== TIER 5 + v2 CLEANUP SUMMARY ===')
total_modified = 0
for split_name, path in INPUT_FILES.items():
  df = pd.read_csv(path)
  col = 'text_corrected'
  new_col = [apply_tier5(val, split_name, i) for i, val in enumerate(df[col])]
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

pd.DataFrame(changelog).to_csv('tier5_changelog.csv', index=False)
print(f'  TOTAL: {total_modified:4d} rows modified -> tier5_changelog.csv')