# Stage 2 — Scan the Dataset and Apply the Rules

## What this stage does

Stage 1 gave us a big pile of correction rules (`original → corrected`).
Stage 2 does two jobs:

1. **Scan** — look through every transcript in the SinhaSpeech dataset and find
   the rows that contain any `original_word` from a rule.
2. **Apply** — replace that `original_word` with its `corrected_word`.

The scripts themselves are small; they just loop over rules and over the dataset.

## What's inside

```
stage2_scan_and_apply/
├── s2_scan_rules_against_dataset.py         ← MAIN scanner
├── s2_scan_vuna_forms.py                    ← a specialised scanner for `වුන/උන` endings
├── s2_apply_rules_to_transcripts_csv.py     ← writes corrected CSVs
├── s2_apply_rules_to_parquet.py             ← writes corrected parquet (never touches the original!)
└── outputs/
    ├── summary.csv                          ← total hits per rule file
    └── hits_per_rule/                       ← one hit CSV per rule file
```

## The flow

```
rule CSVs (stage1)  ──►  s2_scan_rules_against_dataset.py  ──►  outputs/hits_per_rule/*.csv
                                                                          │
                                                                          ▼
                                                         s2_apply_rules_to_transcripts_csv.py
                                                                          │
                                                                          ▼
                                                               {split}_transcripts_corrected.csv
```

## Script-by-script

### `s2_scan_rules_against_dataset.py`
Reads every rule CSV in `stage1_external_rules/` and every transcript in the
dataset. For each rule that matches at least one row, it writes a *hit CSV*.

**Example output row (`hits_per_rule/corrected_1_hits.csv`):**

| rule_file | original_word | corrected_word | split | source_dataset | transcript |
|---|---|---|---|---|---|
| corrected_1.csv | පුලුවන් | පුළුවන් | train | common_voice | මට ඒක කරන්න **පුලුවන්** |

This is the raw material: "here is every transcript that *could* be corrected."

### `s2_scan_vuna_forms.py`
A narrower scanner for a specific Sinhala pattern — verb forms ending in
`-වුන / -උන / -උණ`. Same output shape as above, just focused.

### `s2_apply_rules_to_transcripts_csv.py`
Takes the hits and actually does the replacement, writing
`{split}_transcripts_corrected.csv` next to the originals.

**Example transformation:**

| text_original | text_corrected |
|---|---|
| මට ඒක කරන්න පුලුවන් | මට ඒක කරන්න පුළුවන් |

### `s2_apply_rules_to_parquet.py`
Same as above but the final target is a parquet file. **Never writes back to the
original raw parquet** — writes to a new file.

## Outputs

- `outputs/summary.csv` — `rule_file, total_hits` so you can see which rules fired the most.
- `outputs/hits_per_rule/` — one file per rule, listing every row it matches. Useful
  for manual spot-checks before you trust the automatic apply step.

## Things to remember

- These scripts are **safe and reversible** because they always write to a *new* file.
- If a rule looks suspicious in the hits CSV, don't apply it — remove it from the
  input list for the next run.
