import re
import pandas as pd

INPUT_FILES = {
    "train": "train_transcripts_tier1_tier2_tier3.csv",
    "val": "validation_transcripts_tier1_tier2_tier3.csv",
    "test": "test_transcripts_tier1_tier2_tier3.csv",
}

TOKEN_SPLIT_RE = re.compile(
    r'([\s\.,\?!;:\'"\(\)\[\]\-–—…/\\|@#$%^&*_+=~`<>“”‘’]+)'
)

TRANSLIT_MAP = {
    "කම්ප්ලීට්": "complete",
    "රිවෙස්": "reverse",
    "රිවස්": "reverse",
    "ලෙවල්": "level",
    "ලෙවෙල්": "level",
    "කෝල්": "call",
    "බැකප්": "backup",
    "ප්ලෑන්": "plan",
    "කුක්": "cook",
    "අප්සෙට්": "upset",
    "ෆේලියර්": "failure",
    "ඩෙල්ටා": "delta",
    "ටොපිය": "toffee",
    "ටොපී": "toffee",
    "ෆෝන්": "phone",
    "නොකියා": "Nokia",  # included here so you can inspect context before excluding
    "කොම්පැනිය": "company",
    "කොම්පැනි": "company",
    "රිපෝට්": "report",
    "බිස්නස්": "business",
    "ප්‍රොඩක්ට්": "product",
    "ඔෆිස්": "office",
    "රයිට්": "right",
    "ප්‍රැක්ටිස්": "practice",
    "ස්ටාට්": "start",
    "ඉන්කම්": "income",
    "කාඩ්": "card",
    "ක්‍රෙඩිට්": "credit",
    "ඩිස්කවුන්ට්": "discount",
    "එපිසෝඩ්": "episode",
    "ෆන්ඩ්": "fund",
    "බිල්ඩ්": "build",
    "රිසෝස්": "resource",
    "මිනිස්ටර්": "minister",
    "ඉන්වෙස්ට්මන්ට්": "investment",
    "රිකවර්": "recover",
    "ඩිසිෂන්": "decision",
    "පාස්": "pass",
    "ඒ ලෙවල්": "A/L",
}

dfs = {k: pd.read_csv(v) for k, v in INPUT_FILES.items()}
rows = []

for si_word, en_word in TRANSLIT_MAP.items():
  counts = {"train": 0, "val": 0, "test": 0}
  sample_sentences = []
  is_phrase = " " in si_word

  for split_name, df in dfs.items():
    texts = df["text_corrected"].fillna("").astype(str)
    if is_phrase:
      cnt = int(texts.str.count(re.escape(si_word)).sum())
      counts[split_name] = cnt
      if not sample_sentences and cnt > 0:
        sample_sentences.append(
            texts[texts.str.contains(re.escape(si_word), regex=True)].iloc[0][
                :150
            ]
        )
    else:
      cnt = 0
      for txt in texts:
        if si_word in txt:
          occ = sum(1 for t in TOKEN_SPLIT_RE.split(txt) if t == si_word)
          if occ > 0:
            cnt += occ
            if not sample_sentences:
              sample_sentences.append(txt[:150])
      counts[split_name] = cnt

  total = sum(counts.values())
  if total > 0:
    en_cnt = 0
    for df in dfs.values():
      t = df["text_corrected"].fillna("").astype(str)
      if en_word == "A/L":
        en_cnt += t.str.contains("A/L", regex=False).sum()
      else:
        en_re = re.compile(r"\b" + re.escape(en_word) + r"\b", re.IGNORECASE)
        en_cnt += t.apply(lambda s: len(en_re.findall(s))).sum()

    rows.append({
        "sinhala_transliteration": si_word,
        "recommended_english": en_word,
        "train_count": counts["train"],
        "val_count": counts["val"],
        "test_count": counts["test"],
        "total_sinhala_count": total,
        "existing_english_count": int(en_cnt),
        "example_sentence": sample_sentences[0] if sample_sentences else "",
    })

out_df = pd.DataFrame(rows).sort_values(
    by="total_sinhala_count", ascending=False
)
out_df.to_csv("transliterated_english_words_review.csv", index=False)
print(
    f"Found {len(out_df)} words -> saved to"
    " transliterated_english_words_review.csv"
)
print(
    out_df[[
        "sinhala_transliteration",
        "recommended_english",
        "train_count",
        "val_count",
        "test_count",
        "total_sinhala_count",
        "existing_english_count",
    ]].to_string(index=False)
)