# run16-v8-lr6.80e-5-cosine-e5

- **Error-analysis folder:** `analysis/run16-v8-lr6.80e-5-cosine-e5/error_analysis/` (clusters, confusions, errors_by_severity), to be built from `run_summary/predictions.csv` with `final-training-scripts/error_analysis.py`.
- **Data:** `stratified_v8` ([SinhaSpeech/sinhala-asr-data-v8](https://huggingface.co/datasets/SinhaSpeech/sinhala-asr-data-v8)) — 108,278 train rows (Sinhala + 10,000 LibriSpeech English, corrected transcripts), 14,084 validation rows, 15,860 test rows.
- **Hardware:** Modal A100-80GB.
- **Purpose:** First full fine-tune on the v8 data (with corrected transcripts). Hyperparameters taken from the v8 Optuna sweep (Trial 15; only 5 of 10 trials completed, 40k-row sample).

## Hyperparameters
- `learning_rate`: 6.80e-05
- `lr_scheduler_type`: cosine
- `per_device_train_batch_size`: 16
- `gradient_accumulation_steps`: 4
- `effective_batch_size`: 64
- `num_train_epochs`: 5
- `warmup_steps`: 500
- `precision`: bf16

run15 used the same effective batch 64 (as 64x1). run16 uses 16x4 because the A100 setup was configured for that layout.

## Validation per epoch (stratified_v8 validation, 14,084 rows)
| Epoch | WER | CER | Notes |
|---|---|---|---|
| 1 | 31.57% | — | |
| 2 | 26.33% | — | |
| 3 | 23.53% | — | |
| 4 | 22.18% | — | eval loss 0.104 |
| 5 | 21.99% | 6.77% | **best / final**; eval loss 0.109 (mild overfitting signal) |

Total steps: 8,460. Eval loss rose from epoch 4 to 5 (0.104 → 0.109) while val WER still improved slightly, so training was stopped at 5 epochs.

## Results
- **Val (final, epoch 5):** WER 21.99% / CER 6.77%
- **Test (evaluate_finetuned.py on Modal, 15,860 rows, greedy, 2026-12-16):** WER 19.07% / CER 4.95%
- **English forgetting check:** NOT yet run.

v8 validation is not directly comparable to the v7 validation used for run15 (18.60%).

## Artifacts
- HuggingFace backup: [Yohan2003/whisper-small-sinhala-run16-backup](https://huggingface.co/Yohan2003/whisper-small-sinhala-run16-backup) (private)
- Predictions CSV: `run_summary/predictions.csv` (also copied to `eval_results/predictions.csv`), pulled from Modal volume `whisper-run16-vol`.

Files in this folder: `predictions.csv`. Still to add: `training_curves.png`, `lr_schedule.png`.
