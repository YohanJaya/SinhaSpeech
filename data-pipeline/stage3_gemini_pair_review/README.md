# Stage 3 — Pair Review

## What this stage does

After Stage 2 applied the external rules, there were still mistakes left in the
transcripts — things no simple `find-and-replace` could catch, like:

- Missing spaces after commas
- Wrong Sinhala orthography (`ල` vs `ළ`, `න` vs `ණ`)
- ZWJ / conjunct errors (`රාක්ෂයා`-style consonant joiners)
- Compound-verb spacing mistakes

So we wrote **five audit scripts**, each one looking for a different *category*
of leftover error.

Each script produces an output CSV listing **(original row, suggested correction,
which category it belongs to)** — called a **"pair CSV"**.

## What's inside

```
stage3_gemini_pair_review/
├── scripts/                                      ← the 5 audit scripts
│   ├── s3_mine_existing_correction_rules.py
│   ├── s3_flag_formatting_and_punctuation.py
│   ├── s3_flag_spelling_and_particles.py
│   ├── s3_flag_zwj_and_conjunct_orthography.py
│   └── s3_flag_orthography_and_compound_verbs.py
├── outputs/                                      ← CSVs of suggested corrections
│   ├── mined_rules.csv
│   ├── formatting_spelling_hits_batch1.csv
│   ├── formatting_spelling_hits_batch2.csv
│   ├── spelling_hits_extra.csv
│   ├── zwj_conjunct_hits.csv
│   ├── orthography_hits_batch1.csv
│   └── orthography_hits_batch2.csv
└── ORIGINAL_README.md                            ← the scripts' original README, kept for reference
```

> All examples below are **real rows** taken from the pair CSVs in `outputs/`.

## What each script does

### 1. `s3_mine_existing_correction_rules.py`
*"Learn from what the annotators already fixed."*

Takes `text_original` and `text_corrected` from Stage 2's output, lines them up
word-by-word, and extracts **rules that have already been applied at least twice**.
Then it looks for rows where the same original word still exists but wasn't fixed.

**Real mined rules** (from `outputs/mined_rules.csv`):

| original_word | corrected_word | what changed |
|---|---|---|
| උනා | වුණා | `න` → `ණ`, plus missing `ව` prefix |
| උනත් | වුණත් | same pattern on the `-ත්` form |
| පුලුවන් | පුළුවන් | `ල` → `ළ` |

**Output:** `outputs/mined_rules.csv`

### 2. `s3_flag_formatting_and_punctuation.py`
*"The text itself may be fine, but the spacing isn't."*

Flags:
- Null / empty `text_corrected`
- Unicode replacement chars (`U+FFFD`, looks like `�`)
- Double spaces, leading/trailing spaces
- Missing space after a comma or full stop

**Real example** (`error_type: missing_space_after_punctuation`):

| text_corrected | suggested_correction |
|---|---|
| මේ වැටහීම එනම් අවබෝධය,අධ්‍යාපනය ලැබීමෙන් පමණක් ම | මේ වැටහීම එනම් අවබෝධය, අධ්‍යාපනය ලැබීමෙන් පමණක් ම |

*Fix:* a space was inserted after the comma between `අවබෝධය,` and `අධ්‍යාපනය`.

**Output:** contributes to `formatting_spelling_hits_batch{1,2}.csv`.

### 3. `s3_flag_spelling_and_particles.py`
*"Catches colloquial spellings and attached particles."*

Looks for things like `වුනා → වුණා`, `යනව → යනවා`, `තත්ව → තත්ත්ව`. Also handles
**particles** — small suffixes like `-ම`, `-යි`, `-ද`, `-නේ` that get wrongly
glued to the previous word.

**Real example — spelling** (`error_type: spelling_normalization`):

| text_corrected | suggested_correction |
|---|---|
| වන්දි ගෙවන්න **වුනොත්**? | වන්දි ගෙවන්න **වුණොත්**? |

*Fix:* `න` → `ණ` inside `වුන` → `වුණ`.

**Real example — particle spacing** (`error_type: particle_spacing`):

| text_corrected | suggested_correction |
|---|---|
| උබට ආයේ කියන්න දෙයක් **නෑනේ**? | උබට ආයේ කියන්න දෙයක් **නෑ නේ**? |

*Fix:* the particle `නේ` was split off from `නෑ`.

**Output:** contributes to `formatting_spelling_hits_batch{1,2}.csv`, `spelling_hits_extra.csv`.

### 4. `s3_flag_zwj_and_conjunct_orthography.py`
*"Fixes the invisible characters that join Sinhala letters together."*

Sinhala uses a **Zero-Width Joiner** (`U+200D`) to form rakaranshaya (`ර්‍`),
yanshaya (`ය්‍`) and rephaya forms. This script checks for a missing ZWJ,
double ZWJs, ZWJ without an al-lakuna in front of it, or stray ZWNJ characters.

**Real example — missing ZWJ** (`error_type: rakaranshaya_missing_zwj`):

| text_corrected | suggested_correction |
|---|---|
| **ක්රිස්තුස්වහන්සේගේ** දෙවෙනි පෑමිනීමයි | **ක්‍රිස්තුස්වහන්සේගේ** දෙවෙනි පෑමිනීමයි |

*Fix:* the invisible ZWJ (`U+200D`) was inserted after `ක්` so `ක්ර` becomes a
proper rakaranshaya `ක්‍ර`.

**Real example — yanshaya typo** (`error_type: yanshaya_typo`):

| text_corrected | suggested_correction |
|---|---|
| මෙහි **සෙල්ලිප්යක්** පිහිටුවා ඇත. | මෙහි **සෙල්ලිපියක්** පිහිටුවා ඇත. |

*Fix:* the broken yanshaya cluster `ප්‍ය` was rewritten as `පිය`.

**Output:** `zwj_conjunct_hits.csv`.

### 5. `s3_flag_orthography_and_compound_verbs.py`
*"The Sinhala-spelling perfectionist."*

Checks standard Sri Lankan Sinhala orthography (`ල` vs `ළ`, `න` vs `ණ`,
`ශ` vs `ෂ` vs `ස`, sanyaka, `ප` vs `ඵ`) and compound-verb spacing.

**Real example — `ළ` vs `ල`** (`error_type: orthography_la_La`):

| text_corrected | suggested_correction |
|---|---|
| **අළුත්** ම කතන්දර බ්ලොග් එකක් පටන් ගන්න බැරියැ | **අලුත්** ම කතන්දර බ්ලොග් එකක් පටන් ගන්න බැරියැ |

*Fix:* `අළුත්` was corrected to `අලුත්` (`ළ` → `ල`).

**Real example — `න` vs `ණ`** (`error_type: orthography_na_Na`):

| text_corrected | suggested_correction |
|---|---|
| ඇත්තට ම අපිට තිබුණා ගොඩාක් **ප්‍රශ්ණවලට** | ඇත්තට ම අපිට තිබුණා ගොඩාක් **ප්‍රශ්නවලට** |

*Fix:* `ප්‍රශ්ණ` was corrected to `ප්‍රශ්න` (`ණ` → `න`).

**Real example — `ස` vs `ශ`** (`error_type: orthography_sa_sha`):

| text_corrected | suggested_correction |
|---|---|
| ඕනේ බොරුවක් **විස්වාස** කරන්න පුළුවන් | ඕනේ බොරුවක් **විශ්වාස** කරන්න පුළුවන් |

*Fix:* `විස්වාස` was corrected to `විශ්වාස` (`ස` → `ශ`).

**Real example — compound verb spacing** (`error_type: compound_verb_spacing`):

| text_corrected | suggested_correction |
|---|---|
| එයින් **ලබාගත්** ප්‍රතිඵල ගැන | එයින් **ලබා ගත්** ප්‍රතිඵල ගැන |

*Fix:* the compound verb `ලබාගත්` was split into `ලබා ගත්`.

**Output:** `orthography_hits_batch{1,2}.csv`.

## How to run one

Each script takes `--inputs` (the corrected-transcript CSVs from Stage 2) and
`--output` (where to write the pair CSV):

```bash
python scripts/s3_flag_orthography_and_compound_verbs.py \
    --inputs ../stage2_scan_and_apply/outputs/*_corrected.csv \
    --output outputs/orthography_hits_batch3.csv
```

## Which CSV came from which script

| Output CSV | Script(s) that produced it |
|---|---|
| `mined_rules.csv` | script 1 |
| `formatting_spelling_hits_batch1.csv` | scripts 2 + 3 (combined run) |
| `formatting_spelling_hits_batch2.csv` | scripts 2 + 3 (later run) |
| `spelling_hits_extra.csv` | script 3 |
| `zwj_conjunct_hits.csv` | script 4 |
| `orthography_hits_batch1.csv` | script 5 |
| `orthography_hits_batch2.csv` | script 5 (follow-up) |

Use the `error_type` column inside any pair CSV to double-check the source script.

## Important

These outputs are **suggestions**, not decisions. Nothing here is applied to the
dataset until Stage 5. Review the pair CSVs first.
