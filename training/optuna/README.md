# Optuna Hyperparameter Search — SinhaSpeech Whisper Fine-tuning

Search space: `learning_rate` ∈ [1e-5, 1e-4], `num_train_epochs` ∈ {4, 5, 6, 7}, `lr_scheduler_type` ∈ {linear, cosine}  
Model: `openai/whisper-small` | Sampler: TPE | Metric: eval WER (lower is better)

---

## Run 1 — v6 Data (25k sample, local GPU)

**Study name:** `v6-optuna`  
**DB:** `optuna_whisper.db`  
**Dataset:** `SinhaSpeech/sinhala-asr-data-v6` — 25,000 train sample, full validation  
**Total trials:** 20 (Trials 14–33)

### Results (sorted by WER)

| Rank | Trial | WER | LR | Epochs | Scheduler |
|------|-------|-----|----|--------|-----------|
| 🥇 1 | 25 | **27.95%** | 8.56e-05 | 6 | linear |
| 2 | 33 | 28.05% | 8.30e-05 | 7 | linear |
| 3 | 24 | 28.37% | 9.18e-05 | 6 | linear |
| 4 | 26 | 28.56% | 9.67e-05 | 6 | linear |
| 5 | 27 | 28.71% | 9.94e-05 | 5 | linear |
| 6 | 29 | 28.77% | 6.58e-05 | 6 | linear |
| 7 | 31 | 28.97% | 5.41e-05 | 6 | linear |
| 8 | 30 | 29.25% | 7.70e-05 | 5 | linear |
| 9 | 28 | 29.46% | 6.46e-05 | 5 | linear |
| 10 | 32 | 29.67% | 5.03e-05 | 5 | linear |
| 11 | 16 | 29.81% | 3.99e-05 | 6 | linear |
| 12 | 20 | 30.24% | 2.86e-05 | 7 | linear |
| 13 | 17 | 30.24% | 6.80e-05 | 4 | cosine |
| 14 | 21 | 31.34% | 3.91e-05 | 4 | cosine |
| 15 | 14 | 31.37% | 2.37e-05 | 7 | cosine |
| 16 | 19 | 31.54% | 4.09e-05 | 4 | linear |
| 17 | 18 | 32.47% | 2.01e-05 | 6 | cosine |
| 18 | 23 | 35.02% | 2.02e-05 | 4 | cosine |
| 19 | 22 | 35.79% | 1.16e-05 | 7 | cosine |
| 20 | 15 | 37.81% | 1.43e-05 | 4 | cosine |

### Key findings
- **Best config:** `lr=8.56e-05`, 6 epochs, linear scheduler
- **Linear scheduler dominates** top 10 — cosine only appears in bottom half at this sample size
- **LR sweet spot:** 5e-05 to 9e-05; lower LRs (<3e-05) consistently underperform
- This best config (run15 full training) achieved **15.48% test WER** on full v7 dataset

---

## Run 2 — v8 Data (40k sample, Modal A100-80GB)

**Study name:** `whisper-v8-lr-sched-epochs`  
**DB:** Modal Volume `whisper-optuna-v8-vol/optuna_v8.db`  
**Dataset:** `Yohan2003/sinhala-asr-optuna-sample-v8` — 40,000 train sample (90.8% si / 9.2% en), 3,125 validation  
**GPU:** A100-80GB PCIe (Modal)  
**Status:** 5/10 trials completed (stopped early — resumable with `--skip-setup --n-trials 5`)

### Results (sorted by WER)

| Rank | Trial | WER | CER | LR | Epochs | Scheduler |
|------|-------|-----|-----|----|--------|-----------|
| 🥇 1 | 15 | **27.79%** | **8.69%** | 6.80e-05 | 6 | cosine |
| 2 | 14 | 27.92% | 8.40% | 3.99e-05 | 7 | cosine |
| 3 | 12 | 29.02% | — | 2.37e-05 | 7 | linear |
| 4 | 13 | 31.41% | 9.52% | 1.43e-05 | 6 | cosine |
| — | 11 | — | — | 2.37e-05 | 7 | linear | *(killed mid-run, duplicate of 12)* |

### Per-epoch progression (Trial 15 — best)

| Epoch | WER | CER |
|-------|-----|-----|
| 1 | 44.27% | 14.38% |
| 2 | 35.47% | 11.20% |
| 3 | 30.91% | 9.53% |
| 4 | 29.54% | 8.94% |
| 5 | **27.59%** | **8.43%** ← best epoch |
| 6 | 27.79% | 8.69% |

### Key findings so far
- **cosine scheduler outperforming linear** on v8 — opposite of v6 run (larger sample + cleaner data may favour cosine)
- **LR `6.80e-05`** is the current sweet spot — consistent with v6 finding of 5e-05–9e-05 range
- Trial 15 shows slight overfitting at epoch 6 vs epoch 5 — 5 epochs may be optimal for cosine on this config
- 5 trials remaining; TPE needs more data points to converge on optimal config

### Resume command
```bash
cd ~/Documents/GIt_Repos/SinhaSpeech/training/training
modal run modal_optuna_v8.py --skip-setup --n-trials 5
```
