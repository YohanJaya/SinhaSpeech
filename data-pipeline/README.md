# Data Pipeline

This folder holds every step we take between the **raw SinhaSpeech dataset** and the
**cleaned dataset** that goes into training. The work happens in five stages — each
stage has its own folder with scripts, inputs, outputs and a short README that
explains what the stage does, in plain language, with examples.

## The five stages

```
raw parquet dataset
        │
        ▼
stage1_external_rules       ← human-written correction rules (from the SinSpeech project)
        │                     — read-only, we did NOT create these
        ▼
stage2_scan_and_apply       ← we used Claude to scan the dataset against those rules
        │                     and apply the corrections
        ▼
stage3_gemini_pair_review   ← Gemini scripts re-read the corrected text and
        │                     suggest more fixes (spelling, ZWJ, orthography, …)
        ▼
stage4_quality_flagging     ← our own scripts hunt for leftover issues
        │                     (garbage Latin typos, inconsistent spellings, …)
        ▼
stage5_final_apply          ← apply everything we accepted back into the parquet
        │
        ▼
clean dataset  →  training/
```

## Folder meaning at a glance

| Folder | What it contains | Who made it |
|---|---|---|
| `stage1_external_rules/` | CSV rule lists (`original → corrected`) | **SinSpeech project** (external) |
| `stage2_scan_and_apply/` | Scripts that apply stage1's rules + hit logs | Us, via Claude |
| `stage3_gemini_pair_review/` | 5 audit scripts + their suggested-correction CSVs | Gemini-generated |
| `stage4_quality_flagging/` | Scripts that find remaining issues on their own | Us |
| `stage5_final_apply/` | Scripts that write accepted corrections to parquet | Us |

## How to read this folder

Start with each stage's own `README.md`. Every README follows the same shape:
**What this stage does → Inputs → Outputs → Each script, one by one, with an example.**
