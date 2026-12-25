# Stage 1 — External Rule CSVs

## What this stage is

A **library of correction rules**, written by human annotators on the
**SinSpeech project** (a separate project, not ours). Each rule is a row in a CSV
that says: *"when you see this word, replace it with that word"* — or *"delete
rows that contain this word"*.

**We did not write these rules.** We only use them as input to Stage 2. Treat this
folder as read-only, like a library book you borrowed.

## What's inside

```
stage1_external_rules/
├── corrected/                  ← 64 CSVs of CONFIRMED correction rules
├── doubt_corrected/            ← 17 CSVs of UNCERTAIN rules (apply with care)
├── to_delete/                  ← 24 CSVs of rows to DROP from the dataset
└── annotator_modifications/
    ├── common_modifications_disura.csv   ← personal rule set by annotator Disura
    └── common_modifications_nilmani.csv  ← personal rule set by annotator Nilmani
```

## What each file looks like

Every rule CSV has (at minimum) two columns: an original word and its correction.

**Example row from `corrected/corrected_1.csv`:**

| original_word | corrected_word |
|---|---|
| පුලුවන් | පුළුවන් |
| උඔ | උඹ |
| ලමයි | ළමයි |

Meaning: whenever the transcript contains `පුලුවන්`, replace it with `පුළුවන්`.

**Example row from `to_delete/toDelete_10.csv`:**

| original_word |
|---|
| xxxxx |

Meaning: any transcript containing this token should be removed from the dataset.

## How these feed into the pipeline

```
stage1_external_rules/  →  stage2_scan_and_apply/  →  (corrected transcripts)
```

Stage 2 scans the dataset against every CSV here and produces a "hit list" for
each rule (which rows contain that word, and where).

## Important

- Do **not** edit these CSVs. If a rule is wrong, record it in Stage 4 instead.
- The three category folders — `corrected`, `doubt_corrected`, `to_delete` — reflect
  the annotators' confidence levels and should stay separate.

## Attribution

These rules are reused from the **SinSpeech** project (University of Moratuwa):

> Warusawithana et al., 2022. *A Systematic Approach to Derive a Refined
> Speech Corpus for Sinhala.* LREC 2022.
> Source: `SinSpeech-Development/Corpus-Cleaning/Sinhala_Rules_Applied/`

The original project reported a 15.9% relative WER reduction on OpenSLR-52
after applying these rules.

License: **not yet confirmed** — check the upstream repo before publishing
this project, and update this note.
