# Whisper Sinhala ASR — Final Training Scripts

Self-contained folder for fine-tuning and evaluating Whisper-small on Sinhala ASR.
Works on **any GPU platform** — RunPod, Modal, Vast.ai, Colab, local — by changing
only the CONFIG block at the top of each script.

| Script | Purpose |
|---|---|
| `finetune_whisper.py` | Full fine-tune (all weights trained) |
| `finetune_whisper_lora.py` | LoRA fine-tune (small adapter only, ~few MB artifact) |
| `evaluate_finetuned.py` | Test-set eval, ranked by WER, supports both full and LoRA |
| `prepare_whisper_dataset.py` | Shared data loader (do not modify) |
| `requirements.txt` | Pinned dependencies |

## 1. Install

```bash
pip install -r requirements.txt
```

## 2. Data

Data is downloaded automatically from HuggingFace on first run.
Currently configured for `SinhaSpeech/sinhala-asr-data → data/stratified_v7`.

To use a different dataset version, change these three lines in the CONFIG block
at the top of each script:
```python
HF_DATASET = "SinhaSpeech/sinhala-asr-data"
DATA_SPLIT  = "data/stratified_v7"          # ← change this
DATA_DIR    = os.path.join(..., "data", "stratified_v7")  # ← and this
```

## 3. Training

### Full fine-tune (best WER, run12/15/16 recipe)

```bash
python3 finetune_whisper.py \
    --output-dir /workspace/run17-v7-lr8.56e-5-cosine-e6 \
    --run-name   run17-v7-lr8.56e-5-cosine-e6 \
    --wandb-project whisper
```

### LoRA fine-tune (less memory, faster)

```bash
python3 finetune_whisper_lora.py \
    --output-dir /workspace/run17-lora-v7-lr1e-4-cosine-e6 \
    --run-name   run17-lora-v7-lr1e-4-cosine-e6 \
    --wandb-project whisper
```

### Resume an interrupted run

```bash
python3 finetune_whisper.py \
    --output-dir /workspace/run17-v7-lr8.56e-5-cosine-e6 \
    --resume-from-checkpoint /workspace/run17-v7-lr8.56e-5-cosine-e6/checkpoint-5076
```

### Smoke test (CPU, no GPU needed)

```bash
python3 finetune_whisper.py --smoke-test
python3 finetune_whisper_lora.py --smoke-test
```

## 4. Hyperparameters (to change between runs)

Edit the CONFIG block at the top of the script. Only change values there:

| Parameter | Current value | Meaning |
|---|---|---|
| `LR` | 8.56e-5 | Learning rate |
| `LR_SCHEDULER` | cosine | cosine / linear |
| `EPOCHS` | 6 | Number of epochs |
| `PER_DEVICE_BATCH` | 16 | Per-GPU batch size |
| `GRAD_ACCUM` | 4 | Effective batch = 16×4 = 64 |
| `NOISE/STRETCH/PITCH_PROB` | 0.2 | Augmentation probability (0 = off) |

## 5. Evaluation

```bash
# Full checkpoint
python3 evaluate_finetuned.py \
    --model /workspace/run17-v7-lr8.56e-5-cosine-e6

# LoRA adapter
python3 evaluate_finetuned.py \
    --lora /workspace/run17-lora-v7:openai/whisper-small

# Compare multiple runs
python3 evaluate_finetuned.py \
    --model /workspace/run16-v7 \
    --model /workspace/run17-v7 \
    --wandb-project whisper --run-name test-eval

# Quick 200-sample pass
python3 evaluate_finetuned.py --model <dir> --max-samples 200
```

## 6. Best known results (finetune_tracker.csv reference)

| Run | Dataset | Test WER | Val WER (ep6) |
|---|---|---|---|
| run12 | v6 | 15.52% | 18.70% |
| run15 | v6 + 10k LibriSpeech EN | 15.48% | 18.60% |
| run16 | v7 (Sinhala + 10k EN built-in) | TBD | TBD |

## 7. W&B setup (CoreWeave instance)

```bash
wandb login  # paste your key when prompted
# Or set env var: export WANDB_API_KEY=your_key
```

If using the CoreWeave W&B instance, set before running:
```bash
export WANDB_BASE_URL=https://api.forge.coreweave.com
```
