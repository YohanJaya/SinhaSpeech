# Stage 4 — Quality Flagging and Iterative Cleanup

## What this stage really is

Unlike Stages 1–3, which run **once** and hand off their output to the next
stage, **Stage 4 is a loop** that runs **between training runs**.

The loop is:

```
                          ┌──────────────────┐
                          │ 1. Train the ASR │  ← Whisper fine-tune (see training/)
                          └────────┬─────────┘
                                   │
                                   ▼
                       ┌─────────────────────┐
                       │ 2. Error analysis   │  ← TF-IDF + KMeans clusters
                       │    cluster the      │     (see analysis/)
                       │    wrong predictions│
                       └────────┬────────────┘
                                │
                                ▼
                   ┌───────────────────────────┐
                   │ 3. Stage 4 cleanup scripts│  ← YOU ARE HERE
                   │    scan/flag/apply fixes  │
                   │    for the error cluster  │
                   └────────┬──────────────────┘
                            │
                            ▼
                   ┌──────────────────────┐
                   │ 4. New dataset (vN+1)│  → go back to step 1
                   └──────────────────────┘
```

This is why the dataset went through many versions
(`stratified_v4 → v5 → v6 → … → v8`) — each version is the result of one loop
iteration. See the project evaluation deck for the full history.

### Dataset versions and which family produced them

| Version | What changed | Produced by |
|---|---|---|
| v4 → v5 → v6 | spacing / register / ZWJ canonicalisation driven by run 1 / run 5 / run 6 error clusters | Family A scripts |
| **v8** | removed leakages between train / val / test splits; added English **LibriSpeech** utterances to cover code-switching and preserve English ability | dataset build step (not Stage 4) |
| **v8** (refreshed in place) | applied the **tier1 → tier5** cleanup on top of v8 after analysing **run 16**'s errors — merged back into `stratified_v8`, no v9 created | Family B scripts (this folder) |

## Two families of scripts

Stage 4 holds two generations of cleanup tooling:

### Family A — Standalone discovery scripts (ours, imported from dse-project)

Open-ended, exploratory. Good for **discovering** what's wrong with the corpus.
Each one produces a candidate CSV for review.

| Script | Purpose |
|---|---|
| `s4_scan_reference_quality.py` | First-pass flag: Latin letters mixed in, odd symbols, low Sinhala ratio |
| `s4_flag_latin_typos.py` | Narrows the above to tokens that look like real typos (edit-distance to English words) |
| `s4_build_typo_whitelist.py` | Hand-reviewed final typo list (brand names/acronyms excluded) |
| `s4_check_spelling_consistency.py` | Finds words spelled two different ways in the corpus |
| `s4_check_zwj_consistency.py` | Same, but for ZWJ character usage |
| `s4_build_phonetic_soundkey.py` | Groups words by how they sound, so variants cluster together |
| `s4_scan_register_pairs.py` | Finds formal vs informal versions of the same word |
| `s4_check_hidden_chars.py` | Scans for invisible Unicode (ZWJ, ZWNJ, NBSP, BOM, control chars), classifies ZWJ as plausible vs suspicious |
| `s4_dedup_audio_against_openslr.py` | Drops rows whose **audio bytes** are byte-identical to OpenSLR rows |

### Family B — Tiered cleanup (`tiered_cleanup/`)

Structured, targeted. Written after the **run 16** error analysis (the first
run trained on `stratified_v8`) to fix the specific error clusters exposed
there. Each tier is a **(flag, apply)** pair.

**Important:** the output of these scripts was **merged back into `stratified_v8`**
— no `v9` was created. So "v8" in the repo refers to two states: the initial
leakage-free + LibriSpeech-augmented build, and that same build refreshed with
the tier1–tier5 fixes. See [analysis/run16-v8-lr6.80e-5-cosine-e5/](../../analysis/run16-v8-lr6.80e-5-cosine-e5/)
for the error analysis that drove this work.

```
tiered_cleanup/
├── tier1_flag_zwj_and_unambiguous_spelling.py   +  tier1_apply.py
├── tier2_flag_compound_spacing.py                +  tier2_apply.py
├── tier3_flag_phrase_spacing_and_variants.py     +  tier3_apply.py
├── tier4_flag_english_transliterations.py        +  tier4_apply.py
└── tier5_flag_structural_orthography.py          +  tier5_apply.py
```

**Each tier reads the previous tier's output**, so they stack:

```
{split}_transcripts_corrected.csv           (from Stage 2)
  → tier1_apply → {split}_transcripts_tier1.csv
  → tier2_apply → {split}_transcripts_tier1_tier2.csv
  → tier3_apply → {split}_transcripts_tier1_tier2_tier3.csv
  → tier4_apply → {split}_transcripts_tier1_tier2_tier3_tier4.csv
  → tier5_apply → {split}_transcripts_tier1_to_tier5_v2.csv       (final input to Stage 5)
```

Running order for one cleanup pass:
`tier1_flag → tier1_apply → tier2_flag → tier2_apply → … → tier5_apply`.
Each `*_flag.py` prints a per-rule hit summary and writes
`tierN_flagged_report.csv`. Each `*_apply.py` writes the updated CSV plus
`tierN_changelog.csv` listing every row it changed.

## What each tier fixes

### Tier 1 — ZWJ + unambiguous spelling

Flags and fixes four ZWJ patterns and a small fixed-word spelling map.

| Fix | Example |
|---|---|
| Remove ZWJ inside `ක්‍ෂ` | `ක්‍ෂ → ක්ෂ` |
| Remove stray ZWJ not before `ර`/`ය` | — |
| Add missing ZWJ to Rakaranshaya | `ක්ර → ක්‍ර` |
| Add missing ZWJ to Yanshaya | `ව්ය → ව්‍ය` |
| Spelling: `ඉතිං → ඉතින්` | colloquial → standard |
| Spelling: `තියනවා → තියෙනවා` | missing vowel sign |
| Spelling: `තියන → තියෙන` | same |
| Spelling: `කථා → කතා` | archaic → standard |

### Tier 2 — Compound-word spacing

Fixes compound words that are sometimes written as one token and sometimes as two.

| Wrong | Standard |
|---|---|
| `බුදුදහම` | `බුදු දහම` |
| `ඇතිකර` | `ඇති කර` |
| `ක්‍රියා කළ` | `ක්‍රියාකළ` |
| `අවදි වන්න` | `අවදිවන්න` |

### Tier 3 — Phrase-level spacing and colloquial word variants

Larger multi-token phrases, plus a small word-variant map. Processes longest
phrase first so a short phrase doesn't swallow a longer one.

| Wrong | Standard |
|---|---|
| `බලන කොට` | `බලනකොට` |
| `එක පාරට ම` | `එකපාරටම` |
| `විදියට` | `විදිහට` |
| `ස්තුතියි` | `ස්තූතියි` |

### Tier 4 — English transliterations

Code-switched English words that were written out phonetically in Sinhala
script. This tier rewrites them back to English.

| Sinhala-script | Rewritten |
|---|---|
| `කම්ප්ලීට්` | `complete` |
| `ලෙවල්` | `level` |
| `කොම්පැනිය` | `company` |
| `ක්‍රෙඩිට්` | `credit` |
| `එපිසෝඩ්` | `episode` |

### Tier 5 — Structural orthography

Regex-based checks for structurally impossible or suspicious patterns.

| Pattern | What it catches |
|---|---|
| `vowel_sign_at_start_of_word` | A dependent vowel sign with no consonant in front of it |
| `double_vowel_sign` | Two dependent vowel signs stacked |
| `double_hal_lakuna` | Two al-lakunas (`්්`) in a row |
| `hal_at_start_of_word` | Al-lakuna with no consonant in front of it |
| `comma_number` | Numbers written with comma separators (`1,000`) — ASR reference should be spoken form |
| `safe_leading_zero` | Short numbers starting with `0` outside allowed context |

## Running the whole loop

A full cleanup pass, assuming you start from the Stage 2 outputs:

```bash
cd data-pipeline/stage4_quality_flagging/tiered_cleanup/

# tier 1
python tier1_flag_zwj_and_unambiguous_spelling.py   # prints report, writes tier1_flagged_report.csv
python tier1_apply.py                                # writes *_tier1.csv + tier1_changelog.csv

# tier 2
python tier2_flag_compound_spacing.py
python tier2_apply.py

# tier 3
python tier3_flag_phrase_spacing_and_variants.py
python tier3_apply.py

# tier 4
python tier4_flag_english_transliterations.py
python tier4_apply.py

# tier 5
python tier5_flag_structural_orthography.py
python tier5_apply.py
```

The final `*_tier1_to_tier5_v2.csv` files become the input to Stage 5
(which writes them back into parquet), or directly into the next training run.

## Outputs folder

```
outputs/
├── reference_confirmed_typos.csv       (Family A — build_typo_whitelist)
├── register_pairs_ruled.csv            (Family A — scan_register_pairs)
├── zwj_conjunct_inconsistencies.csv    (Family A — check_zwj_consistency)
└── inconsistencies_full.csv            (Family A — check_spelling_consistency)
```

The tier scripts write their `*_flagged_report.csv` and
`*_changelog.csv` files next to the data they read, not into `outputs/`.
Move them into `outputs/` if you want them version-controlled.

## Important

- Stage 4 is run **repeatedly** — once per cleanup iteration, matched to one
  training-run's error analysis. Don't think of it as a single pass.
- The tier scripts are **deliberately stacked**: never run tier3 directly on
  Stage 2 output — always run tier1 → tier2 → tier3 in sequence.
- Every applier writes a `changelog.csv`. Keep these for the paper's
  "data preparation" section — they are the exact record of what changed
  between dataset versions.
