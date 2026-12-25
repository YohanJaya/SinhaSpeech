# Stage 5 — Final Apply

## What this stage does

By now we have three sources of accepted corrections:

1. Rule-based corrections from **Stage 2** (already applied to CSVs).
2. Gemini-suggested corrections from **Stage 3** (`stage3/outputs/*.csv`).
3. Our own candidate fixes from **Stage 4** (`stage4/outputs/*.csv`).

Stage 5 writes all of them back into the **parquet** files (the final storage
format the training scripts read).

## What's inside

```
stage5_final_apply/
├── s5_apply_pairs_to_csv.py              ← apply Stage-3 pair CSVs to the corrected-transcript CSVs
├── s5_write_corrections_to_parquet.py    ← write accepted corrections into a new parquet
├── s5_apply_corrections_to_parquet.py    ← alternative applier (bulk)
├── s5_fill_missing_corrections.py        ← fill rows where a correction was intended but not written
└── s5_measure_correction_impact.py       ← reports: how many rows changed per source
```

## Script-by-script

### `s5_apply_pairs_to_csv.py`
*"Trust-but-verify applier for Stage-3 pair CSVs."*

For each row in a pair CSV:
1. Look up the row in the target `_corrected.csv` **by `row_index`**.
2. **Verify** the current `text_corrected` matches what the pair CSV expected
   (so we don't accidentally overwrite a row that changed since the pair CSV
   was generated).
3. Replace `text_corrected` with `suggested_correction`.
4. Leave every other row untouched.

**Example:** apply `orthography_hits_batch1.csv` → `train_transcripts_corrected.csv`.

### `s5_write_corrections_to_parquet.py`
Takes a corrected CSV and writes it into a **new** parquet file next to the
raw one. **Never overwrites the raw parquet.**

### `s5_apply_corrections_to_parquet.py`
Alternative bulk applier that goes straight from a rule CSV to parquet,
skipping the CSV intermediate step. Use this when you already trust a full batch.

### `s5_fill_missing_corrections.py`
Handy clean-up pass: if a row was *supposed* to have a `text_corrected` but
it's empty (NaN / blank), fill it from `text_original`. Prevents accidentally
losing rows at training time.

### `s5_measure_correction_impact.py`
Reports how many rows changed from each source. Useful for the paper's
"data preparation" section.

**Example output:**

```
Source                          Rows changed
--------------------------------------------
stage2 rule applies                  12,480
stage3 formatting_batch1              3,094
stage3 orthography_batch1             1,091
stage4 confirmed typos                  318
--------------------------------------------
Total                                16,983
```

## Flow diagram

```
stage3 pair CSVs
       │
       ▼
s5_apply_pairs_to_csv.py ──►  updated {split}_transcripts_corrected.csv
                                           │
                                           ▼
                        s5_write_corrections_to_parquet.py
                                           │
                                           ▼
                             clean parquet  →  training/
                                           │
                                           ▼
                           s5_measure_correction_impact.py
                           (report for the paper)
```

## Important

- These scripts are **the only ones that touch the final parquet**.
- They always write to a *new* parquet file — the original SinhaSpeech data
  under `~/Data/SinaSpeechData/` is never modified.
