# SinhaSpeech

A personal experiment log and codebase for fine-tuning OpenAI's Whisper model for **Sinhala ASR**. Every fine-tune run, dataset version, and normalization decision made along the way is tracked here so results are reproducible and comparable across experiments.

**Hugging Face Organization:** [SinhaSpeech](https://huggingface.co/SinhaSpeech)
- Dataset: [`SinhaSpeech/sinhala-asr-data`](https://huggingface.co/datasets/SinhaSpeech/sinhala-asr-data)

---

## What this repo is for

Fine-tuning Whisper for Sinhala is not a one-shot job. Sinhala text has subtle data quality problems — spacing disagreements, register inconsistencies, ZWJ/conjunct form variation — that look like model errors but are actually label defects. This repo exists to:

1. Track every training run with its exact hyperparameters and results so nothing is lost between experiments
2. Store the data-quality scripts that discovered and fixed those defects
3. Record the error analysis that connects each label fix to a measurable WER/CER change

---

## Repository structure

```
SinhaSpeech/
│
├── training/                   # Fine-tuning and evaluation scripts (run on GPU pod)
│   ├── finetune_whisper.py         Full fine-tune — every Whisper weight is trained
│   ├── finetune_whisper_lora.py    LoRA fine-tune — frozen base + small adapter
│   ├── evaluate_finetuned.py       Score one or more checkpoints, ranked by WER
│   ├── prepare_whisper_dataset.py  Shared data pipeline (audio decode, augmentation, collation)
│   ├── evaluate_baselines.py       Baseline evaluation (vanilla Whisper, no fine-tuning)
│   ├── evaluate_ct2.py             CTranslate2 inference evaluation
│   ├── evaluate_english_forgetting.py  Check how much English performance degrades
│   ├── error_analysis.py           Per-run error clustering and severity breakdown
│   ├── spacing_inconsistencies.py  Flag spacing-only wrong predictions in a results CSV
│   ├── finetune_tracker.csv        One row per run: hyperparameters + WER/CER results
│   ├── finetuneGuide.md            Step-by-step guide for RunPod/Colab setup
│   └── requirements.txt
│
├── analysis/                   # Per-run error analysis output
│   ├── Analysis.md                 Main analysis doc — what changed across all runs and why
│   ├── comparison_summary.csv      One row per run: WER, error-type breakdown
│   ├── run1/ … run5/               Per-run folders with clusters, predictions, training curves
│   └── run5/NORMALIZATION_APPROACH.md  Design doc for the v5 normalization changes
│
├── data-tools/                 # Standalone data-quality audit scripts
│   ├── scan_register_pairs_ruled.py    Detect formal/colloquial spelling inconsistencies
│   ├── check_zwj_consistency.py        Flag ZWJ/conjunct form disagreements
│   ├── flag_garbage_latin2.py          Identify Latin-script noise in Sinhala labels
│   ├── build_soundkey.py               Phonetic key generation for Sinhala tokens
│   ├── build_confirmed_typos.py        Build a confirmed-typo reference list
│   ├── fill_corrections.py             Apply corrections to a dataset
│   ├── check_consistency.py            General label consistency checks
│   ├── scan_reference_quality.py       Reference transcript quality scan
│   └── measure_full_impact.py          Quantify WER impact of each defect class
│
└── model-development/          # Architecture notes and integration docs
    ├── INTEGRATION_POINTS.md       How a trained checkpoint plugs into the backend
    ├── SRS_SAD_COMPLIANCE_REVIEW.md  Gap review against the project SRS/SAD
    ├── scripts/                    Dataset preparation and splitting scripts
    ├── observation/                Dataset inspection notebooks/scripts
    └── notebooks/                  audioPreprocess / transcriptPreprocess notebooks
```

---

## Experiment log (all runs)

All runs are tracked in [`training/finetune_tracker.csv`](training/finetune_tracker.csv). Full hyperparameters, notes, and W&B links are in the CSV; this table is the quick-reference summary.

| # | Tracker name | Date | Dataset | Strategy | LR | Sched | Batch | Epochs | Val WER | **Test WER** | Test CER | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | run1-lr3e-5-bs32 | 2026-08-18 | stratified v1 | Full | 3e-5 | linear | 32 | 4 | 19.96% | **17.08%** | 3.49% | done |
| 2 | run6-lr3e-5-bs32_amd | 2026-08-20 | stratified v1 | LoRA r=32 | 5e-5 | linear | 64 | 4 | 23.81% | **21.01%** | 5.73% | done |
| 3 | run2-lr3e-5-bs32_lora | 2026-08-25 | stratified v1 | LoRA r=32 | 3e-5 | cosine | 32 | 4 | — | — | — | interrupted (crashed ~epoch 2.5) |
| 4 | run3-lr1e-4-r32-lora | 2026-08-26 | stratified v1 | LoRA r=32, wide targets | 1e-4 | cosine | 32 | 4 | 26.01% | **25.99%** | 7.06% | done |
| 5 | full-lr1e-5-e4-cosine-bs64 | 2026-08-31 | stratified v2 | Full | 1e-5 | cosine | 64 | 4 | 28.38% | **28.47%** | 7.93% | done |
| 6 | run5-v4-lr3e-5-bs64-v3-resume | 2026-09-09 | stratified v4 ★ | Full | 3e-5 | linear | 64 | 4 | 22.41% | **19.06%** | 4.90% | done |
| 7 | run6-v5-lr3e-5-bs64 | 2026-09-28 | stratified v5 | Full | 3e-5 | linear | 64 | 5 | 20.27% | **17.15%** | 4.62% | done |
| 8 | run7-v5-lr3e-5-bs64-cosine | 2026-09-28 | stratified v5 | Full | 3e-5 | cosine | 64 | 5 | 20.35% | **17.44%** | 4.72% | done |
| 9 | run8-v5-lr3e-5-bs64-e4 | 2026-09-28 | stratified v5 | Full | 3e-5 | linear | 64 | 4 | 21.12% | **17.90%** | 4.76% | done |
| 10 | run10-v6-lr3e-5-bs64 | 2026-09-30 | stratified v6 | Full | 3e-5 | linear | 64 | 5 | 20.15% | **17.17%** | 4.71% | done |
| 11 | run11-v6-lr3e-5-bs64-e6 | 2026-09-30 | stratified v6 | Full | 3e-5 | linear | 64 | 6 | 19.61% | **16.38%** | 4.43% | done ✅ best |

★ stratified v4 onward is speaker-disjoint; v1–v3 results are not directly comparable.

**Best model:** run11 — `SinhaSpeech/whisper-small-sinhala-v6-e6-run11-best` on Hugging Face. WER 16.38% / CER 4.43% on the stratified v6 test set (15,860 samples).

### Key findings across runs

- **run1 → run5:** WER appeared to rise (17.08% → 19.06%) but the test sets are different. Spacing-only errors collapsed **84%** — the real target was hit. See [`analysis/Analysis.md`](analysis/Analysis.md).
- **run7 vs run6:** Linear scheduler beat cosine by **0.29 pts** WER, all else identical on v5 data.
- **run8 vs run6:** The 5th epoch was worth **0.75 pts** WER on v5 — train loss was still falling, more epochs help.
- **run10 vs run6:** Switching v5 → v6 data (label canonicalization of ~1.9% of rows) produced essentially no change (+0.02 pts WER). The cleanup was real but within noise for a single run.
- **run11 vs run10:** Adding a 6th epoch on v6 data gave a clear **−0.79 pts WER** improvement. The extra epoch, not the v6 cleanup alone, closed the gap. Best result so far.

---

## Step-by-step: how to run a fine-tune

### Prerequisites

- Python 3.10+
- A GPU with ≥16 GB VRAM for full fine-tune (A100/A40 recommended), or ≥8 GB for LoRA (T4 works)
- A [Weights & Biases](https://wandb.ai) account (optional but strongly recommended for experiment tracking)
- A Hugging Face account with access to [`SinhaSpeech/sinhala-asr-data`](https://huggingface.co/datasets/SinhaSpeech/sinhala-asr-data)

---

### Step 1 — Get the code onto your GPU machine

```bash
git clone https://github.com/YohanJaya/SinhaSpeech.git
cd SinhaSpeech/training
```

If you are on RunPod or a remote GPU pod, upload the `training/` folder to `/workspace/` and work from there.

---

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

---

### Step 3 — Pull the dataset from Hugging Face

The scripts expect the data at a fixed path relative to the script files:

```
training/
  data/
    stratified_v4/
      train.parquet
      validation.parquet
      test.parquet
```

Pull it with the Hugging Face CLI:

```bash
pip install huggingface_hub

# Log in (only needed once)
huggingface-cli login

# Download the stratified_v4 split
huggingface-cli download SinhaSpeech/sinhala-asr-data \
    --repo-type dataset \
    --include "data/stratified_v4/*" \
    --local-dir data/
```

After this, `data/stratified_v4/train.parquet`, `validation.parquet`, and `test.parquet` should exist inside `training/`.

---

### Step 4 — Smoke test (sanity check, no GPU needed)

Run a quick pipeline check before committing to a full training run:

```bash
# Full fine-tune pipeline check
python3 finetune_whisper.py --smoke-test

# LoRA pipeline check
python3 finetune_whisper_lora.py --smoke-test
```

Both should complete in under a minute on CPU. If either fails, the data path or a dependency is broken.

---

### Step 5a — Full fine-tune

Trains every Whisper-small weight. Produces a full checkpoint (~1 GB per save).

```bash
python3 finetune_whisper.py \
    --output-dir /workspace/whisper-small-sinhala/my-run \
    --run-name my-run \
    --wandb-project whisper \
    --learning-rate 3e-5 \
    --lr-scheduler-type linear \
    --per-device-train-batch-size 8 \
    --gradient-accumulation-steps 4 \
    --num-train-epochs 4 \
    --warmup-steps 500
```

**Key flags:**

| Flag | Default | What it does |
|---|---|---|
| `--output-dir` | `whisper-small-sinhala/run5` | Where checkpoints are saved |
| `--run-name` | auto | W&B run name and checkpoint subfolder label |
| `--wandb-project` | *(disabled)* | W&B project; omit to disable logging |
| `--learning-rate` | `1e-5` | Peak learning rate |
| `--lr-scheduler-type` | `cosine` | `linear` or `cosine` |
| `--per-device-train-batch-size` | `16` | Per-GPU batch size |
| `--gradient-accumulation-steps` | `2` | Effective batch = this × per-device batch |
| `--num-train-epochs` | `3.0` | Training epochs |
| `--warmup-steps` | `500` | LR warmup steps |
| `--no-spec-augment` | *(off)* | Pass to disable SpecAugment |
| `--resume-from-checkpoint` | *(none)* | Path to resume from a saved checkpoint |
| `--model-name` | `openai/whisper-small` | Base model to fine-tune |

---

### Step 5b — LoRA fine-tune

Trains only a small low-rank adapter on top of a frozen Whisper-small. Adapter is a few MB; much less GPU memory required.

```bash
python3 finetune_whisper_lora.py \
    --output-dir /workspace/whisper-small-sinhala-lora/my-lora-run \
    --run-name my-lora-run \
    --wandb-project whisper \
    --learning-rate 1e-4 \
    --per-device-train-batch-size 16 \
    --gradient-accumulation-steps 2 \
    --num-train-epochs 4 \
    --lora-r 32 \
    --lora-alpha 64
```

**LoRA-specific flags** (all others are the same as the full fine-tune):

| Flag | Default | What it does |
|---|---|---|
| `--lora-r` | `32` | LoRA rank (higher = more parameters, more capacity) |
| `--lora-alpha` | `64` | LoRA alpha scaling factor |
| `--lora-dropout` | `0.05` | Dropout on adapter layers |
| `--lora-target-modules` | `q_proj,v_proj` | Which attention projections to adapt |

---

### Step 6 — Evaluate

Score one or more checkpoints against the held-out test set, ranked by WER:

```bash
# Score a full fine-tune checkpoint
python3 evaluate_finetuned.py \
    --model /workspace/whisper-small-sinhala/my-run

# Score a LoRA adapter (format: <adapter_dir>:<base_model>)
python3 evaluate_finetuned.py \
    --lora /workspace/whisper-small-sinhala-lora/my-lora-run:openai/whisper-small

# Compare multiple runs side by side
python3 evaluate_finetuned.py \
    --model /workspace/whisper-small-sinhala/run-a \
    --lora /workspace/whisper-small-sinhala-lora/run-b:openai/whisper-small \
    --wandb-project whisper \
    --run-name eval-comparison
```

Output: a ranked console summary + one `<run-name>_predictions.csv` per model (reference / prediction pairs for error analysis).

---

### Step 7 — Log the run

After evaluating, add a row to [`training/finetune_tracker.csv`](training/finetune_tracker.csv) with the run name, hyperparameters, dataset version, and WER/CER results. This is the permanent record of every experiment.

---

## Data quality tools

The scripts in [`data-tools/`](data-tools/) are run against raw or normalized Parquet splits to audit and fix label quality. These are not part of the training pipeline — they are run manually when a new defect class is suspected:

```bash
# Detect register/spelling inconsistencies (e.g. formal vs. colloquial same word)
python3 data-tools/scan_register_pairs_ruled.py

# Flag ZWJ / conjunct form disagreements across the dataset
python3 data-tools/check_zwj_consistency.py

# Quantify how much WER each defect class costs before fixing it
python3 data-tools/measure_full_impact.py
```

---

## Backend integration

The trained checkpoint is meant to plug into a backend via a one-method `Transcriber` protocol:

```python
class Transcriber(Protocol):
    def transcribe(self, media_path: Path) -> TranscriptionResult: ...
```

See [`model-development/INTEGRATION_POINTS.md`](model-development/INTEGRATION_POINTS.md) for the exact swap-in point. No real `Transcriber` implementation exists yet — the backend currently uses a `FakeTranscriber`.
