# Whisper Sinhala ASR — Training Context for Claude

## Project Overview
Fine-tuning OpenAI Whisper-small for Sinhala ASR as part of the SinhaSpeech project.
Best results so far: **~15.5% test WER** (run12/run15, val WER ~18.6% at epoch 6).

---

## HuggingFace Links
- **SinhaSpeech org:** https://huggingface.co/SinhaSpeech
- **Dataset repo:** https://huggingface.co/datasets/SinhaSpeech/sinhala-asr-data
- **Current dataset (v7):** https://huggingface.co/datasets/SinhaSpeech/sinhala-asr-data-v7
- **Model backups:** https://huggingface.co/Yohan2003

---

## Current Dataset: stratified_v7

**Always use `data/stratified_v7` for new runs unless explicitly switching datasets.**

| Split | Rows | Content |
|---|---|---|
| train | 108,278 | 98,278 Sinhala + 10,000 English (LibriSpeech anti-forgetting) |
| validation | 14,084 | Sinhala only |
| test | 15,860 | Sinhala only |

Key properties:
- Speaker-disjoint across all three splits
- Text-disjoint (zero text overlap between train/val/test — verified)
- No audio duplicates — verified
- Has a `language` column (`si` / `en`) — the data loader handles this automatically
- English rows use LibriSpeech train-clean-100 (seed=42) for catastrophic forgetting prevention

To use a different dataset version, change these three lines in the CONFIG block at the top of each training script:
```python
HF_DATASET = "SinhaSpeech/sinhala-asr-data"
DATA_SPLIT  = "data/stratified_v7"   # e.g. "data/stratified_v8"
DATA_DIR    = os.path.join(..., "data", "stratified_v7")  # match above
```

---

## Scripts in This Folder

| File | Purpose |
|---|---|
| `finetune_whisper.py` | Full fine-tune — all weights trained, best WER |
| `finetune_whisper_lora.py` | LoRA fine-tune — small adapter only, less memory |
| `evaluate_finetuned.py` | Test-set eval, ranked by WER, supports full + LoRA |
| `prepare_whisper_dataset.py` | Shared data loader — do not modify |
| `requirements.txt` | Pinned dependencies — install before running anything |

---

## Step-by-Step Training Guide

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

Pinned versions matter — do not upgrade `numpy` to 2.x (breaks pyarrow/soundfile/librosa).

### Step 2: (Optional) Login to W&B for experiment tracking

```bash
wandb login
# If using CoreWeave W&B instance:
export WANDB_BASE_URL=https://api.forge.coreweave.com
export WANDB_API_KEY=your_key_here
```

### Step 3: Run training

Data is downloaded automatically from HuggingFace on first run.

**Full fine-tune (recommended — matches run12/run15/run16 recipe):**
```bash
python3 finetune_whisper.py \
    --output-dir /workspace/run17-v7-lr8.56e-5-cosine-e6 \
    --run-name   run17-v7-lr8.56e-5-cosine-e6 \
    --wandb-project whisper
```

**LoRA fine-tune (less GPU memory):**
```bash
python3 finetune_whisper_lora.py \
    --output-dir /workspace/run17-lora-v7-lr1e-4-cosine-e6 \
    --run-name   run17-lora-v7-lr1e-4-cosine-e6 \
    --wandb-project whisper
```

**Smoke-test first (CPU, no GPU, verifies the pipeline):**
```bash
python3 finetune_whisper.py --smoke-test
python3 finetune_whisper_lora.py --smoke-test
```

**Resume an interrupted run:**
```bash
python3 finetune_whisper.py \
    --output-dir /workspace/run17-v7-lr8.56e-5-cosine-e6 \
    --resume-from-checkpoint /workspace/run17-v7-lr8.56e-5-cosine-e6/checkpoint-5076
```

### Step 4: Evaluate on the test set

```bash
# Full checkpoint
python3 evaluate_finetuned.py \
    --model /workspace/run17-v7-lr8.56e-5-cosine-e6 \
    --wandb-project whisper --run-name run17-test-eval

# LoRA adapter
python3 evaluate_finetuned.py \
    --lora /workspace/run17-lora-v7:openai/whisper-small

# Compare multiple runs — output is ranked best WER first
python3 evaluate_finetuned.py \
    --model /workspace/run16-v7 \
    --model /workspace/run17-v7

# Quick sanity check on 200 samples
python3 evaluate_finetuned.py --model <dir> --max-samples 200
```

### Step 5: Save to HuggingFace

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi(token='your_hf_token')
api.create_repo('Yohan2003/whisper-small-sinhala-run17-backup', repo_type='model', exist_ok=True)
api.upload_folder(
    folder_path='/workspace/run17-v7-lr8.56e-5-cosine-e6',
    repo_id='Yohan2003/whisper-small-sinhala-run17-backup',
    repo_type='model',
)
"
```

---

## Key Hyperparameters (best config from run12/run15/run16)

All are CLI flags — no file edits needed to change them.

| Parameter | Default | Flag |
|---|---|---|
| Learning rate | 8.56e-5 | `--learning-rate` |
| LR scheduler | cosine | `--lr-scheduler-type` |
| Epochs | 6 | `--num-train-epochs` |
| Per-device batch | 16 | `--per-device-train-batch-size` |
| Gradient accumulation | 4 | `--gradient-accumulation-steps` |
| **Effective batch** | **64** | (16 × 4) |
| Warmup steps | 500 | `--warmup-steps` |
| Noise aug prob | 0.2 | `--noise-prob` |
| Time stretch prob | 0.2 | `--stretch-prob` |
| Pitch shift prob | 0.2 | `--pitch-prob` |

LoRA-specific defaults: `--lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --lora-target-modules q_proj,v_proj`

---

## Run History (from finetune_tracker.csv)

| Run | Dataset | Epochs | LR | Test WER | Val WER (ep6) |
|---|---|---|---|---|---|
| run12 | stratified_v6 | 6 | 8.56e-5 cosine | **15.52%** | 18.70% |
| run15 | v6 + 10k LibriSpeech EN | 6 | 8.56e-5 cosine | **15.48%** | 18.60% |
| run16 | stratified_v7 (Sinhala + EN built-in) | 6 | 8.56e-5 cosine | TBD | TBD |

---

## Platform Notes

**RunPod / Vast.ai / local GPU:**
- Scripts run directly with `python3 finetune_whisper.py ...`
- bf16 auto-detected on Ampere+ (A100, A10, RTX 30/40 series); falls back to fp16 otherwise

**Modal:**
- Use `modal_train_run16.py` in the parent `training/` folder as a template
- Wraps this script's logic in a Modal function with `VolumeCommitCallback` for checkpoint durability

**Google Colab:**
- Install requirements, mount Drive or use `/content/` as output-dir
- Data downloads automatically from HuggingFace

---

## W&B Project

- **Project name:** `whisper`
- **Entity:** `yohanj-23-university-of-moratuwa`
- **Run naming convention:** `run<N>-<dataset>-lr<lr>-<scheduler>-e<epochs>`
  - Example: `run17-v7-lr8.56e-5-cosine-e6`
