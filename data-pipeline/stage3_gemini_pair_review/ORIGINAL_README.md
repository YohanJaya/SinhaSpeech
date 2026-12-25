# Sinhala ASR Transcript Audit Scripts

Hi! This folder has 5 small Python programs that help you **find mistakes** in Sinhala speech-to-text (ASR) transcripts. Think of them as spell-checkers, but made specially for Sinhala audio transcripts.

---

## What problem do these scripts solve?

When someone listens to Sinhala audio and types out what was said, they make mistakes. Common ones are:

- Typos (wrong letter, like `ළ` typed as `ල`)
- Missing spaces (like `ලබාදෙන` instead of `ලබා දෙන`)
- Wrong Unicode characters (invisible characters that mess up the text)
- Punctuation problems (no space after a comma)
- Colloquial spellings used instead of standard Sinhala

Checking thousands of rows by hand is impossible. These scripts do the boring part for you — they **scan every row and flag the suspicious ones** so a human only has to review a small list.

---

## Important: Scripts DO NOT change your data

Your original CSV files stay untouched. Each script just creates a **new "audit" CSV** that lists:

- Which row looks wrong
- Why it looks wrong
- A suggested fix

You (the human) decide whether to accept the suggestion. Nothing is auto-fixed.

---

## What files are in here?

You give each script one or more CSV files of transcripts. Each CSV must have these columns at minimum: `text_original`, `text_corrected`, and `source_dataset`.

The 5 scripts each look for a **different type of mistake**. You can run them one by one, or all five.

### Script 1 — `01_diff_mine_existing_corrections.py`

**What it does:** Looks at edits a human already made before (the difference between `text_original` and `text_corrected`), learns the pattern, and finds rows where the same fix was forgotten somewhere else.

**Simple example:**
Imagine in row 10 someone fixed `මම ගියා` → `මම ගියෙමි`.
This script notices that fix and then searches ALL rows. If row 250 still has the old `මම ගියා`, it flags it.
It also catches weird replacements — like if a word got replaced by nonsense (`Sinhaspeechqa`), it notices the lengths are very different and warns you.

### Script 2 — `02_formatting_and_punctuation_spacing.py`

**What it does:** Catches basic formatting problems that have nothing to do with meaning.

**Simple examples:**
- Two spaces in a row: `මම  ගෙදර` → should be `මම ගෙදර`
- Missing space after a comma: `ඔව්,මම` → should be `ඔව්, මම`
- The weird character `�` (U+FFFD) — this means the text got corrupted
- A row that is supposed to be Sinhala but is all English letters (probably wrong row)
- It's smart enough NOT to flag Sinhala initials like `ඩබ්ලිව්.ආර්` (which look like missing-space errors but aren't)

### Script 3 — `03_spelling_and_particle_normalization.py`

**What it does:** Finds informal/spoken spellings and fixes them to standard written Sinhala.

**Simple examples:**
- `පුලුවන්` → `පුළුවන්` (correct spelling)
- `උඔ` → `ඔබ`
- `කරනව` → `කරනවා` (missing long vowel)
- Particles stuck to words: `කොහෙද` written as one word vs. `කොහේ ද`

### Script 4 — `04_rakaranshaya_yanshaya_rephaya_zwj.py`

**What it does:** Catches tricky Unicode mistakes around special Sinhala joiners — the small marks used to make letters like **රකාරාංශය** (`්‍ර`), **යකාරාංශය** (`්‍ය`), and **රේඵය** (`ර්‍`).

These involve **invisible characters** called ZWJ (Zero Width Joiner, `U+200D`). You can't see them, but if they're missing, in the wrong place, or duplicated, the word looks slightly wrong on screen.

**Simple example:**
- `ක්‍රම` (correct — has a hidden ZWJ between `්` and `ර`)
- `ක්රම` (wrong — ZWJ is missing, looks almost the same but technically broken)
- `වැදගත්ය` (wrong — the particle `ය` got stuck) → `වැදගත් ය`

### Script 5 — `05_orthography_and_compound_verbs.py`

**What it does:** Checks standard spelling rules every Sinhala student learns, plus fixes compound verbs that were written as one word.

**Simple examples:**
- `ල` vs `ළ` (which word uses which?)
- `න` vs `ණ`
- `ශ` vs `ෂ` vs `ස`
- Compound verb spacing: `ලබාදෙන` → `ලබා දෙන`, `ලබාගන්න` → `ලබා ගන්න`

---

## How to run the scripts

### Step 1 — Install what you need

You need **Python 3.9 or newer** and the `pandas` library.

```bash
pip install pandas
```

### Step 2 — Run a script

Each script takes two things:
1. `--inputs` — one or more CSV files to check
2. `--output` — the name of the audit report it should write

Example (running script 1 on three CSV files):

```bash
python3 01_diff_mine_existing_corrections.py \
  --inputs train_transcripts_corrected.csv validation_transcripts_corrected.csv test_transcripts_corrected.csv \
  --output audit_01_diff_mined.csv
```

All five scripts use the exact same `--inputs` and `--output` style, so once you learn one, you know them all.

### Step 3 — Open the audit file

After the script finishes, open the output CSV (e.g. `audit_01_diff_mined.csv`) in Excel or Google Sheets. Each row is one suspected mistake. Go through them and accept or reject the suggested fix.

---

## What's inside the output CSV?

Every audit CSV has these columns:

| Column | What it means |
| :--- | :--- |
| `source_file` | Which input CSV the problem row came from |
| `row_index` | The row number inside that CSV (starts at 0) |
| `source_dataset` | The dataset name from the `source_dataset` column |
| `error_type` | Why the row was flagged (e.g. "double space", "missing ZWJ") |
| `missed_pairs` | The exact `wrong -> right` pairs found, separated by ` \| ` |
| `text_original` | The original (unedited) transcript |
| `text_corrected` | The current corrected version that was checked |
| `suggested_correction` | What the script thinks the fixed version should be |

---

## What these scripts CANNOT do

These scripts follow **fixed rules**. They are good at catching:

- Spelling patterns
- Spacing and punctuation problems
- Unicode character issues
- Known common mistakes

But they **cannot understand meaning**. For example, if a word is spelled correctly but is the *wrong* word for the sentence (both spellings are valid Sinhala), the script won't catch it. That still needs a human or an AI language model.

Think of it like a spell-checker in Microsoft Word — it tells you `teh` is wrong, but it won't tell you that you wrote `their` when you meant `there`.

---

## Quick tip

Run the scripts in order (1 → 2 → 3 → 4 → 5). Script 1's findings often explain why later scripts flag things, so going in order makes reviewing easier.

Good luck with your audit!
