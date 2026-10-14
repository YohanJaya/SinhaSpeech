# run13-v6-lr3e-5-bs64-e7-linear

- **W&B run:** [run13-v6-lr3e-5-bs64-e7-linear](https://wandb.ai/yohanj-23-university-of-moratuwa/whisper) (project `whisper`)
- **W&B eval run:** [1yl3onqg](https://wandb.ai/yohanj-23-university-of-moratuwa/whisper/runs/1yl3onqg)
- **Data:** `stratified_v6` (SinhaSpeech/sinhala-asr-data), test set 15,860 rows — same dataset as run11/run12.
- **Hardware:** AMD Instinct MI300X (ROCm 6.2, bf16), at 129.212.186.23.
- **Purpose:** Run11 (lr=3e-5, linear, 6 epochs) had val WER still falling at epoch 6 (19.61%), so this run extends it to 7 epochs. Tests whether one more epoch of the same base config can close the gap with run12.

## Hyperparameters
- `learning_rate`: 3e-5
- `lr_scheduler_type`: linear
- `per_device_train_batch_size`: 64
- `gradient_accumulation_steps`: 1
- `num_train_epochs`: 7
- `warmup_steps`: 500
- Augmentation: noise prob 0.2, stretch prob 0.2, pitch prob 0.2

## Validation per epoch (stratified_v6 validation, ~15,763 rows)
| Epoch | WER | Notes |
|---|---|---|
| 1 | 29.86% | |
| 2 | 25.23% | |
| 3 | 22.79% | |
| 4 | 21.23% | |
| **5** | **20.24%** | **best_model_checkpoint (checkpoint-9630)** |
| 6 | 19.63% | |
| 7 | 19.10% | |

`load_best_model_at_end=True` chose checkpoint-9630 (epoch 5, val WER 20.24%) as the best model — this is the checkpoint evaluated on the test set.

## Results
- **Val (best, epoch 5):** WER 20.24%
- **Val (final, epoch 7):** WER 19.10%
- **Best checkpoint:** checkpoint-9630 (epoch 5)
- **Test (evaluate_finetuned.py, 15,860 rows):** WER **17.08%** / CER **4.55%**

## Comparison to prior runs
| Run | Config | Test WER | Test CER |
|---|---|---|---|
| run12 | lr=8.56e-5, cosine, 6ep | **15.52%** | **4.36%** |
| run11 | lr=3e-5, linear, 6ep | 16.38% | 4.43% |
| **run13** | **lr=3e-5, linear, 7ep** | **17.08%** | **4.55%** |
| run10 | lr=3e-5, linear, 5ep | 17.17% | 4.71% |

Run13 is worse than run11 despite one more epoch of training. The trainer's best checkpoint was epoch 5 (not epoch 6 or 7), suggesting the model peaked mid-training and the extra epoch with linear decay did not help generalisation. Extending the linear schedule to 7 epochs while keeping warmup_steps=500 means the LR decays more slowly per epoch than run11, which may have led to over-training without better regularisation. Run12's cosine + higher LR remains the clear best approach.

Files: `predictions.csv` (in `eval_results/` on server at `/workspace/whisper-small-sinhala/run13-v6-lr3e-5-bs64-e7-linear/eval_results/`).
