"""Optuna hyperparameter sweep for Whisper-small on SinhaSpeech v8 — Modal.

Search space:
  - learning_rate      log-uniform [1e-5 .. 1e-4]
  - num_train_epochs   integer {6, 7}
  - lr_scheduler_type  {linear, cosine}

Fixed recipe (run15 — project best, test WER 15.48%):
  - effective batch = 64 (per_device=32, grad_accum=2)
  - warmup_steps = 500
  - SpecAugment on (mask_time_prob=0.05, mask_feature_prob=0.05)
  - NOTE: augmentation (noise/stretch/pitch) is DISABLED for Optuna trials.
    Pre-processing the dataset once requires deterministic feature extraction.
    The full training run after Optuna will re-enable augmentation.

Cost optimisations:
  1. Scripts baked into Docker image — no upload overhead per run
  2. Data + model weights downloaded to Modal Volume ONCE — never re-downloaded
  3. Dataset pre-processed ONCE (audio → mel spectrogram fp16 + token ids)
     and cached to Volume — each trial loads tensors directly, zero audio decode
  4. All N trials run in one container — one GPU cold start total
  5. Optuna SQLite DB on Volume — resumable across runs

Data: Yohan2003/sinhala-asr-optuna-sample-v8
  train_sample_40k.parquet        40,000 rows (90.8% si / 9.2% en)
  validation_sample_3125.parquet   3,125 rows (100% si)

Before first run, create the HuggingFace Modal secret once:
  modal secret create huggingface HF_TOKEN=<your-token>

Usage:
  # First run (downloads + pre-processes everything, then runs 20 trials):
  modal run modal_optuna_v8.py

  # Resume study / add more trials (skip setup):
  modal run modal_optuna_v8.py --n-trials 10 --skip-setup

  # Smoke test (CPU, tiny data, 2 trials):
  modal run modal_optuna_v8.py --smoke-test
"""

import os
import modal

# ── Docker image — scripts are baked in at build time ─────────────────────────
# No local file upload needed at run time; Modal caches the image layer.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install(
        "transformers==4.46.3",
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "soundfile>=0.12.1",
        "librosa>=0.10.2",
        "numpy>=1.24.0,<2.0.0",
        "pyarrow>=15.0.0,<16.0.0",
        "huggingface_hub>=0.24.0",
        "evaluate>=0.4.0",
        "jiwer>=3.0.0",
        "accelerate>=0.26.0",
        "optuna>=3.6.0",
    )
    # Bake training scripts into the image — no network transfer at run time
    .add_local_file(
        os.path.join(_THIS_DIR, "prepare_whisper_dataset.py"),
        "/app/prepare_whisper_dataset.py",
    )
    .add_local_file(
        os.path.join(_THIS_DIR, "finetune_whisper.py"),
        "/app/finetune_whisper.py",
    )
)

app = modal.App("whisper-optuna-v8", image=image)

# Persistent volume — data, model, pre-processed cache, Optuna DB all live here
vol     = modal.Volume.from_name("whisper-optuna-v8-vol", create_if_missing=True)
VOL     = "/vol"

# Paths inside the Volume
TRAIN_PARQUET  = f"{VOL}/train_sample_40k.parquet"
EVAL_PARQUET   = f"{VOL}/validation_sample_3125.parquet"
MODEL_DIR      = f"{VOL}/whisper-small"
CACHE_TRAIN    = f"{VOL}/cache_train.pt"
CACHE_EVAL     = f"{VOL}/cache_eval.pt"
STUDY_DB       = f"{VOL}/optuna_v8.db"

DATA_REPO      = "Yohan2003/sinhala-asr-optuna-sample-v8"
MODEL_NAME     = "openai/whisper-small"
STUDY_NAME     = "whisper-v8-lr-sched-epochs"

# Fixed hyperparameters
PER_DEVICE_BATCH  = 16
GRAD_ACCUM        = 4        # effective batch = 64
WARMUP_STEPS      = 500
MASK_TIME_PROB    = 0.05
MASK_FEATURE_PROB = 0.05


# ── Step 1: download assets + pre-process dataset (CPU, runs once) ────────────
@app.function(
    cpu=8,
    memory=32768,
    timeout=7200,          # 2h — plenty for download + 40k preprocessing
    volumes={VOL: vol},
    secrets=[modal.Secret.from_name("huggingface")],
)
def setup_volume():
    import sys, pickle, gc
    import torch
    import pyarrow.parquet as pq

    sys.path.insert(0, "/app")
    from prepare_whisper_dataset import (
        WhisperFeatureExtractor,
        WhisperTokenizer,
        WhisperProcessor,
        WhisperASRDataset,
    )
    from huggingface_hub import hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN")

    # ── 1a. Download data parquets ────────────────────────────────────────────
    for fname in ["train_sample_40k.parquet", "validation_sample_3125.parquet"]:
        dest = f"{VOL}/{fname}"
        if os.path.exists(dest):
            print(f"Already cached: {fname}")
        else:
            print(f"Downloading {fname}...")
            hf_hub_download(
                repo_id=DATA_REPO, filename=fname,
                repo_type="dataset", token=token, local_dir=VOL,
            )
            print(f"  Saved ({os.path.getsize(dest)/1e6:.0f} MB)")

    # ── 1b. Download model weights ────────────────────────────────────────────
    if os.path.exists(MODEL_DIR) and os.listdir(MODEL_DIR):
        print(f"Model already cached: {MODEL_DIR}")
    else:
        print(f"Downloading {MODEL_NAME}...")
        snapshot_download(repo_id=MODEL_NAME, local_dir=MODEL_DIR, token=token)
        print(f"  Saved to {MODEL_DIR}")

    # ── 1c. Pre-process dataset (mel spectrograms + token ids) ────────────────
    # Augmentation OFF — deterministic so we pre-compute once and reuse.
    # Each trial loads tensors directly — zero audio decode during training.

    def preprocess_split(parquet_path, cache_path, split_name):
        if os.path.exists(cache_path):
            print(f"Pre-processed cache already exists: {cache_path}")
            return

        print(f"\nPre-processing {split_name} ({parquet_path})...")
        fe  = WhisperFeatureExtractor.from_pretrained(MODEL_DIR)
        tok_si = WhisperTokenizer.from_pretrained(MODEL_DIR, language="sinhala",  task="transcribe")
        tok_en = WhisperTokenizer.from_pretrained(MODEL_DIR, language="english",  task="transcribe")

        import io, soundfile as sf, numpy as np

        pf    = pq.ParquetFile(parquet_path)
        total = pf.metadata.num_rows
        schema_names = pf.schema_arrow.names
        has_lang = "language" in schema_names
        read_cols = ["audio", "text", "language"] if has_lang else ["audio", "text"]

        all_features = []  # list of np.float16 arrays [80, 3000]
        all_labels   = []  # list of int lists

        processed = 0
        for batch in pf.iter_batches(batch_size=500, columns=read_cols):
            audios  = batch.column("audio").to_pylist()
            texts   = batch.column("text").to_pylist()
            langs   = batch.column("language").to_pylist() if has_lang else ["si"] * len(audios)

            for audio_bytes, text, lang in zip(audios, texts, langs):
                audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

                feats = fe(audio, sampling_rate=16000).input_features[0]  # [80, 3000] float32
                all_features.append(feats.astype(np.float16))

                tok   = tok_en if lang == "en" else tok_si
                label = tok(text, truncation=True, max_length=448).input_ids
                all_labels.append(label)

                processed += 1

            if processed % 5000 == 0:
                print(f"  {processed}/{total} rows processed...")
            del batch; gc.collect()

        print(f"  Saving cache ({processed} rows)...")
        torch.save(
            {"features": np.stack(all_features), "labels": all_labels},
            cache_path,
            pickle_protocol=4,
        )
        size = os.path.getsize(cache_path)
        print(f"  Saved: {cache_path} ({size/1e9:.2f} GB)")

    preprocess_split(TRAIN_PARQUET, CACHE_TRAIN, "train")
    preprocess_split(EVAL_PARQUET,  CACHE_EVAL,  "eval")

    vol.commit()
    print("\nAll assets ready on Volume.")


# ── Step 2: Optuna trials on GPU ──────────────────────────────────────────────
@app.function(
    gpu="A100-40GB",
    timeout=86400,          # 24h — enough for 20 trials
    memory=65536,
    volumes={VOL: vol},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_optuna(n_trials: int = 20, smoke_test: bool = False):
    import sys, gc, random, pickle
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import numpy as np
    import torch
    import evaluate
    import optuna
    from torch.utils.data import Dataset
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperFeatureExtractor,
        WhisperTokenizer,
        WhisperProcessor,
    )
    from dataclasses import dataclass
    from typing import Any

    sys.path.insert(0, "/app")
    from prepare_whisper_dataset import NORMALIZE, DataCollatorSpeechSeq2SeqWithPadding

    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    # ── CachedDataset: loads pre-processed tensors directly ──────────────────
    class CachedDataset(Dataset):
        def __init__(self, cache_path, indices=None):
            print(f"Loading cache: {cache_path}...")
            data = torch.load(cache_path, map_location="cpu", weights_only=False)
            features = data["features"]   # np.float16 [N, 80, 3000]
            labels   = data["labels"]     # list of int lists
            if indices is not None:
                features = features[indices]
                labels   = [labels[i] for i in indices]
            self.features = torch.from_numpy(features).float()  # float32 for model
            self.labels   = labels
            print(f"  Loaded {len(self.labels)} rows.")

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return {
                "input_features": self.features[idx].numpy(),
                "labels":         self.labels[idx],
            }

    # ── Build processor from cached model ────────────────────────────────────
    fe  = WhisperFeatureExtractor.from_pretrained(MODEL_DIR)
    tok = WhisperTokenizer.from_pretrained(MODEL_DIR, language="sinhala", task="transcribe")
    processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)

    def pick_mixed_precision():
        if not torch.cuda.is_available():
            return {"fp16": False, "bf16": False}
        if torch.cuda.is_bf16_supported():
            return {"fp16": False, "bf16": True}
        return {"fp16": True, "bf16": False}

    def enable_spec_augment(model):
        model.config.apply_spec_augment  = True
        model.config.mask_time_prob      = MASK_TIME_PROB
        model.config.mask_feature_prob   = MASK_FEATURE_PROB

    def compute_metrics_fn():
        pad_id = processor.tokenizer.pad_token_id
        def compute_metrics(pred):
            pred_ids  = pred.predictions
            label_ids = pred.label_ids.copy()
            label_ids[label_ids == -100] = pad_id
            pred_str  = processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
            label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
            pred_str  = [NORMALIZE(p) for p in pred_str]
            label_str = [NORMALIZE(l) for l in label_str]
            wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
            cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
            return {"wer": wer, "cer": cer}
        return compute_metrics

    # ── Load pre-processed datasets ONCE (reused across all trials) ──────────
    seed = 42
    if smoke_test:
        n_trials    = 2
        num_workers = 0
        print("Smoke-test mode: 2 trials, 8 rows, 1 epoch.")
        train_ds = CachedDataset(CACHE_TRAIN, indices=list(range(8)))
        eval_ds  = CachedDataset(CACHE_EVAL,  indices=list(range(8)))
    else:
        num_workers = 4
        train_ds = CachedDataset(CACHE_TRAIN)
        eval_ds  = CachedDataset(CACHE_EVAL)

    print(f"\nTrain: {len(train_ds)} rows  |  Eval: {len(eval_ds)} rows")
    print(f"Running {n_trials} Optuna trials on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n")

    # ── Optuna objective ──────────────────────────────────────────────────────
    def objective(trial: optuna.Trial) -> float:
        lr        = trial.suggest_float("learning_rate", 1e-5, 1e-4, log=True)
        epochs    = trial.suggest_int("num_train_epochs", 6, 7) if not smoke_test else 1
        scheduler = trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine"])

        print(f"\n[Trial {trial.number}]  lr={lr:.2e}  epochs={epochs}  scheduler={scheduler}")

        model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR)
        model.generation_config.language          = "sinhala"
        model.generation_config.task              = "transcribe"
        model.generation_config.forced_decoder_ids = None
        enable_spec_augment(model)

        collator   = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
        precision  = pick_mixed_precision()
        trial_dir  = f"/tmp/optuna-whisper/trial-{trial.number}"

        training_args = Seq2SeqTrainingArguments(
            output_dir=trial_dir,
            per_device_train_batch_size=PER_DEVICE_BATCH,
            per_device_eval_batch_size=PER_DEVICE_BATCH,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=lr,
            lr_scheduler_type=scheduler,
            warmup_steps=WARMUP_STEPS,
            num_train_epochs=epochs,
            eval_strategy="epoch",
            save_strategy="no",
            predict_with_generate=True,
            generation_max_length=225,
            logging_steps=25,
            dataloader_num_workers=num_workers,
            remove_unused_columns=False,
            load_best_model_at_end=False,
            report_to=[],           # WandB disabled
            **precision,
        )

        trainer = Seq2SeqTrainer(
            args=training_args,
            model=model,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=collator,
            compute_metrics=compute_metrics_fn(),
            processing_class=processor,
        )

        trainer.train()
        metrics = trainer.evaluate()
        wer = metrics["eval_wer"]
        cer = metrics.get("eval_cer", float("nan"))
        print(f"[Trial {trial.number}]  eval_wer={wer:.2f}%  eval_cer={cer:.2f}%")

        # Free GPU memory before next trial
        del model, trainer
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        return wer

    # ── Run study ─────────────────────────────────────────────────────────────
    storage = f"sqlite:///{STUDY_DB}"
    print(f"Study: {STUDY_NAME!r}  |  DB: {STUDY_DB}")

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=True,
    )

    completed = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    print(f"Existing completed trials: {completed}  |  Running {n_trials} more.\n")

    study.optimize(objective, n_trials=n_trials, catch=(Exception,))
    vol.commit()   # persist Optuna DB

    # ── Print results ─────────────────────────────────────────────────────────
    best = study.best_trial
    p    = best.params
    print("\n" + "=" * 70)
    print(f"Best trial: #{best.number}  eval_wer={best.value:.2f}%")
    print(f"  learning_rate:     {p['learning_rate']:.2e}")
    print(f"  num_train_epochs:  {p['num_train_epochs']}")
    print(f"  lr_scheduler_type: {p['lr_scheduler_type']}")
    print(f"  (fixed) eff_batch: {PER_DEVICE_BATCH * GRAD_ACCUM}  warmup: {WARMUP_STEPS}")

    done = sorted(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value,
    )
    print(f"\n{'#':>4}  {'WER%':>6}  {'lr':>10}  {'epochs':>6}  scheduler")
    for t in done:
        print(
            f"{t.number:>4}  {t.value:>6.2f}  "
            f"{t.params['learning_rate']:>10.2e}  "
            f"{t.params['num_train_epochs']:>6}  "
            f"{t.params['lr_scheduler_type']}"
        )

    print(f"""
# Full-scale training command using best config:
python3 finetune_whisper.py \\
    --output-dir /workspace/whisper-small-sinhala/v8-optuna-best \\
    --run-name v8-optuna-best-trial{best.number} \\
    --learning-rate {p['learning_rate']:.2e} \\
    --lr-scheduler-type {p['lr_scheduler_type']} \\
    --warmup-steps {WARMUP_STEPS} \\
    --per-device-train-batch-size {PER_DEVICE_BATCH} \\
    --gradient-accumulation-steps {GRAD_ACCUM} \\
    --num-train-epochs {p['num_train_epochs']} \\
    --noise-prob 0.2 --stretch-prob 0.2 --pitch-prob 0.2
""")
    print("=" * 70)


# ── Local entrypoint ──────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(
    n_trials: int   = 20,
    skip_setup: bool = False,
    smoke_test: bool = False,
):
    if not skip_setup:
        print("Step 1: Setting up Volume (download data + model + pre-process)...")
        setup_volume.remote()
        print("Volume setup complete.\n")

    print(f"Step 2: Running {n_trials} Optuna trials on A100-40GB...")
    run_optuna.remote(n_trials=n_trials, smoke_test=smoke_test)


@app.function(volumes={VOL: vol})
def clear_cache():
    """Delete corrupted cache files so setup_volume will re-create them."""
    import os
    for f in [CACHE_TRAIN, CACHE_EVAL]:
        if os.path.exists(f):
            os.remove(f)
            print(f"Deleted: {f}")
        else:
            print(f"Not found: {f}")
    vol.commit()
    print("Cache cleared.")
