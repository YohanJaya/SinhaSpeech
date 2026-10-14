# run12-v6-lr8.56e-5-bs64-e6-cosine

- **W&B run:** [run12-v6-lr8.56e-5-bs64-e6-cosine](https://wandb.ai/yohanj-23-university-of-moratuwa/whisper) (project `whisper`)
- **Data:** `stratified_v6` (SinhaSpeech/sinhala-asr-data), test set 15,860 rows — same dataset as run11/run10.
- **Hardware:** AMD Instinct MI300X (ROCm 6.2, bf16), at 129.212.186.23.
- **Purpose:** Best Optuna trial (#25 from the v6-optuna sweep, 20 trials, TPE sampler). Tests whether a higher learning rate (8.56e-5, ~3× run11's 3e-5) with cosine decay can improve on run11's 16.38% test WER. The sweep showed cosine dominated: top 12 of 20 results used cosine, and the best LR range was 8–10e-5.

## Hyperparameters
- `learning_rate`: 8.56e-5
- `lr_scheduler_type`: cosine
- `per_device_train_batch_size`: 64
- `gradient_accumulation_steps`: 1
- `num_train_epochs`: 6
- `warmup_steps`: 500
- Augmentation: noise prob 0.2, stretch prob 0.2, pitch prob 0.2

## Validation per epoch (stratified_v6 validation, ~15,763 rows)
| Epoch | WER | CER | vs run11 (linear, lr=3e-5) |
|---|---|---|---|
| 1 | 31.18% | 9.92% | run11: 29.44% (worse by 1.74) |
| 2 | 26.12% | 8.21% | run11: 25.11% (worse by 1.01) |
| 3 | 22.52% | 7.02% | run11: 22.60% (better by 0.08) |
| 4 | 20.22% | 6.48% | run11: 21.20% (better by 0.98) |
| 5 | 18.75% | 6.06% | run11: 20.04% (better by 1.29) |
| 6 | **18.70%** | **6.07%** | run11: 19.61% (better by 0.91) |

Cosine + higher LR started slower (epochs 1-2 noticeably worse than run11) but pulled ahead strongly from epoch 3 onward. Final val WER 18.70% vs run11's 19.61% — a 0.91pt val improvement.

## Results
- **Val (final, epoch 6):** WER 18.70% / CER 6.07%
- **Best checkpoint:** checkpoint-11556 (epoch 6)
- **Test (evaluate_finetuned.py, 15,860 rows):** WER **15.52%** / CER **4.36%**

**This is the new best result in the project**, beating run11 (16.38% / 4.43%) by 0.86 pts WER and 0.07 pts CER. W&B eval run: [multkucf](https://wandb.ai/yohanj-23-university-of-moratuwa/whisper/runs/multkucf).

Files: `predictions.csv`, `wandb_config.json`, `wandb_summary.json`.
