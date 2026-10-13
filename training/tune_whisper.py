"""Optuna sweep over the three hyperparameters that history suggests still have
room to move: learning rate, number of epochs, and LR scheduler type.

Everything else is fixed at the recipe that produced the project's current best
result (run11-v6-lr3e-5-bs64-e6, test WER 16.38%):
  - batch: 32 per device × 2 gradient-accumulation steps → effective 64
  - augmentation: noise_prob/stretch_prob/pitch_prob all 0.2 (CLI defaults)
  - SpecAugment: on (mask_time_prob=0.05, mask_feature_prob=0.05)
  - warmup_steps: 500

Rather than a tiny throwaway subset *per trial*, this script draws one
reasonably-sized random sample from the full stratified_v6 split at start-up
and reuses it for every trial -- so all WER numbers are directly comparable
across trials and the overhead of re-opening and sub-sampling the parquet is
paid once, not once per trial.  (A per-trial fresh sample would add noise to
the comparison -- exactly what we don't want when the search space is tight.)

Search space (informed by finetune_tracker.csv):
  - learning_rate   log-uniform [1e-5 .. 1e-4]
                    Previous results: 1e-5→28.4%, 3e-5→16.4% (best), 5e-5
                    (LoRA only)→21%.  The optimum is clearly somewhere in this
                    band; TPE will zoom in around 3e-5.
  - num_train_epochs  integer {4, 5, 6, 7}
                    run8→17.9% (4ep), run6-v5→17.2% (5ep), run11→16.4% (6ep).
                    Loss still falling at epoch 6 -- 7 may help further.
  - lr_scheduler_type  {linear, cosine}
                    run6-v5 (linear) beat run7-v5 (cosine) by 0.29pt WER, all
                    else identical.  Keeping both in the sweep to confirm the
                    effect transfers to the new sample size.

Usage (run from inside final-scripts/, with data/stratified_v6/ populated):

    # Start or resume a study:
    python3 tune_whisper.py --study-name v6-optuna --n-trials 20

    # With W&B (one run per trial):
    python3 tune_whisper.py --study-name v6-optuna --n-trials 20 --wandb-project whisper

    # Resume on a new pod (same --study-db):
    python3 tune_whisper.py --study-name v6-optuna --n-trials 10 \\
        --study-db /workspace/optuna_whisper.db

    # Smoke test (CPU, tiny data, 2 trials):
    python3 tune_whisper.py --smoke-test

At the end the script prints the exact finetune_whisper.py command to reproduce
the best config at full scale on the complete dataset.
"""

import argparse
import os
import random
import sys

import evaluate
import optuna
import torch
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
)

sys.path.insert(0, os.path.dirname(__file__))
from prepare_whisper_dataset import (  # noqa: E402
    NORMALIZE,
    DataCollatorSpeechSeq2SeqWithPadding,
    WhisperASRDataset,
    build_processor,
)

# Fixed paths -- scripts and data are uploaded together (see finetuneGuide.md).
# Points at stratified_v6 (best dataset as of run11).  Change DATA_DIR if you
# want to sweep a different version.
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stratified_v6")
TRAIN_PARQUET = os.path.join(DATA_DIR, "train.parquet")
EVAL_PARQUET = os.path.join(DATA_DIR, "validation.parquet")

MODEL_NAME = "openai/whisper-small"

# Fixed training recipe (matches the project's best runs -- eff batch 64)
# MI300X has 205 GB VRAM so we can fit batch=64 directly without grad accum
PER_DEVICE_BATCH = 64
GRAD_ACCUM = 1        # effective batch = 64
WARMUP_STEPS = 500
NOISE_PROB = 0.2
STRETCH_PROB = 0.2
PITCH_PROB = 0.2
SPEC_AUGMENT = True
MASK_TIME_PROB = 0.05
MASK_FEATURE_PROB = 0.05

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


# ---------------------------------------------------------------------------
# Helpers (mirror finetune_whisper.py so runs are directly comparable)
# ---------------------------------------------------------------------------

def pick_mixed_precision():
    """bf16 on Ampere+, fp16 elsewhere, fp32 on CPU."""
    if not torch.cuda.is_available():
        return {"fp16": False, "bf16": False}
    if torch.cuda.is_bf16_supported():
        return {"fp16": False, "bf16": True}
    return {"fp16": True, "bf16": False}


def enable_spec_augment(model):
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = MASK_TIME_PROB
    model.config.mask_feature_prob = MASK_FEATURE_PROB


def make_compute_metrics(processor):
    pad_id = processor.tokenizer.pad_token_id

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = pad_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        pred_str = [NORMALIZE(p) for p in pred_str]
        label_str = [NORMALIZE(l) for l in label_str]
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer, "cer": cer}

    return compute_metrics


# ---------------------------------------------------------------------------
# Build the shared sampled datasets (called once at study start-up)
# ---------------------------------------------------------------------------

def build_datasets(
    train_rows: int,
    eval_rows: int,
    seed: int,
):
    """Draw a reproducible random subset of the full parquet splits.

    The same indices are used for every trial so WERs are directly comparable.
    Eval stays on clean audio (no augmentation), matching the full-scale recipe.
    """
    processor = build_processor(MODEL_NAME)

    full_train = WhisperASRDataset(
        TRAIN_PARQUET,
        processor,
        noise_prob=NOISE_PROB,
        noise_snr_db=(20.0, 30.0),
        stretch_prob=STRETCH_PROB,
        stretch_rate_range=(0.9, 1.1),
        pitch_prob=PITCH_PROB,
        pitch_semitone_range=(-2.0, 2.0),
        seed=seed,
    )
    full_eval = WhisperASRDataset(EVAL_PARQUET, processor)

    rng = random.Random(seed)
    train_indices = rng.sample(range(len(full_train)), min(train_rows, len(full_train)))
    eval_indices = rng.sample(range(len(full_eval)), min(eval_rows, len(full_eval)))

    train_dataset = torch.utils.data.Subset(full_train, train_indices)
    eval_dataset = torch.utils.data.Subset(full_eval, eval_indices)

    print(
        f"Dataset sample: {len(train_dataset)} train rows "
        f"({100 * len(train_dataset) / len(full_train):.1f}% of full split), "
        f"{len(eval_dataset)} eval rows  [seed={seed}]"
    )
    return processor, train_dataset, eval_dataset


# ---------------------------------------------------------------------------
# Single Optuna trial
# ---------------------------------------------------------------------------

def _objective(
    trial: optuna.Trial,
    *,
    processor,
    train_dataset,
    eval_dataset,
    wandb_project: str | None,
    num_workers: int,
) -> float:
    """Train one trial config; return eval_wer (lower is better)."""

    # --- sample hyperparameters ---
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-4, log=True)
    epochs = trial.suggest_int("num_train_epochs", 4, 7)
    scheduler = trial.suggest_categorical("lr_scheduler_type", ["linear", "cosine"])

    print(
        f"\n[Trial {trial.number}]  lr={lr:.2e}  epochs={epochs}  "
        f"scheduler={scheduler}  "
        f"(eff_batch={PER_DEVICE_BATCH * GRAD_ACCUM})"
    )

    # --- fresh model per trial (avoids state leaking between trials) ---
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.generation_config.language = "sinhala"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    enable_spec_augment(model)

    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    precision = pick_mixed_precision()

    trial_dir = f"/tmp/optuna-whisper/trial-{trial.number}"
    run_name = f"tune-trial-{trial.number}"

    if wandb_project:
        os.environ["WANDB_PROJECT"] = wandb_project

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
        save_strategy="no",          # no checkpoint writes during sweep
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        dataloader_num_workers=num_workers,
        remove_unused_columns=False,
        load_best_model_at_end=False,  # no saves → can't load best
        report_to=["wandb"] if wandb_project else [],
        run_name=run_name,
        **precision,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
    )

    trainer.train()
    metrics = trainer.evaluate()

    wer = metrics["eval_wer"]
    cer = metrics.get("eval_cer", float("nan"))
    print(f"[Trial {trial.number}]  eval_wer={wer:.2f}  eval_cer={cer:.2f}")
    return wer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--study-name", default="whisper-v6-lr-sched-epochs",
        help="Optuna study name (key in --study-db)"
    )
    parser.add_argument(
        "--study-db", default="optuna_whisper.db",
        help="SQLite file for the study.  Relative paths resolve next to this "
             "script so the DB lands alongside the training scripts.  Pass the "
             "same path on a resumed run to continue the existing study."
    )
    parser.add_argument(
        "--n-trials", type=int, default=20,
        help="Trials to run in this invocation (adds to any already in the study)"
    )
    parser.add_argument(
        "--train-rows", type=int, default=25000,
        help="Rows drawn from train.parquet for every trial (~17%% of the full "
             "~150k-row split).  Increase for more faithful WER estimates at the "
             "cost of longer trials."
    )
    parser.add_argument(
        "--eval-rows", type=int, default=3125,
        help="Rows drawn from validation.parquet for every trial. "
             "Default 3125 = 25000 * 10/80 to maintain 80/10/10 split ratio."
    )
    parser.add_argument(
        "--sample-seed", type=int, default=42,
        help="RNG seed for the dataset subsample -- change to cross-validate the "
             "winning config on a different random slice before scaling up."
    )
    parser.add_argument(
        "--wandb-project", default=None,
        help="W&B project -- each trial becomes one logged run.  Omit to disable."
    )
    parser.add_argument(
        "--dataloader-num-workers", type=int, default=4,
        help="DataLoader workers per trial (set 0 on CPU / low-core pods)"
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="CPU sanity check: 2 trials, 4 rows each, 1 epoch"
    )
    args = parser.parse_args()

    # Smoke-test overrides
    if args.smoke_test:
        args.n_trials = 2
        args.train_rows = 4
        args.eval_rows = 4
        args.dataloader_num_workers = 0
        print("Smoke-test mode: 2 trials, 4 rows, 1 epoch, CPU.")

    # Resolve DB path relative to this file
    if not os.path.isabs(args.study_db):
        args.study_db = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), args.study_db
        )

    storage = f"sqlite:///{args.study_db}"
    print(f"Study: {args.study_name!r}  |  DB: {args.study_db}")

    # --- build shared datasets once ---
    print(f"\nBuilding dataset sample (train_rows={args.train_rows}, "
          f"eval_rows={args.eval_rows}, seed={args.sample_seed})...")
    processor, train_dataset, eval_dataset = build_datasets(
        train_rows=args.train_rows if not args.smoke_test else 4,
        eval_rows=args.eval_rows if not args.smoke_test else 4,
        seed=args.sample_seed,
    )

    # --- Optuna study ---
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.sample_seed),
        load_if_exists=True,
    )

    completed = sum(
        1 for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    )
    print(f"Existing completed trials: {completed}  |  Running {args.n_trials} more.\n")

    study.optimize(
        lambda trial: _objective(
            trial,
            processor=processor,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            wandb_project=args.wandb_project,
            num_workers=args.dataloader_num_workers,
        ),
        n_trials=args.n_trials,
        catch=(Exception,),
    )

    # --- Best trial summary ---
    best = study.best_trial
    p = best.params
    print("\n" + "=" * 70)
    print(f"Best trial: #{best.number}  eval_wer={best.value:.2f}%")
    print(f"  learning_rate:     {p['learning_rate']:.2e}")
    print(f"  num_train_epochs:  {p['num_train_epochs']}")
    print(f"  lr_scheduler_type: {p['lr_scheduler_type']}")
    print(f"  (fixed) eff_batch: {PER_DEVICE_BATCH * GRAD_ACCUM}  "
          f"warmup_steps: {WARMUP_STEPS}")

    # All trials, sorted best → worst
    done = sorted(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value,
    )
    print("\nAll completed trials (best → worst):")
    print(f"  {'#':>4}  {'WER%':>6}  {'lr':>10}  {'epochs':>6}  scheduler")
    for t in done:
        print(
            f"  {t.number:>4}  {t.value:>6.2f}  "
            f"{t.params['learning_rate']:>10.2e}  "
            f"{t.params['num_train_epochs']:>6}  "
            f"{t.params['lr_scheduler_type']}"
        )

    # --- finetune_whisper.py command to reproduce at full scale ---
    run_name = f"optuna-best-trial{best.number}"
    cmd = (
        f"\n# Reproduce best config at full scale on the complete dataset:\n"
        f"python3 finetune_whisper.py \\\n"
        f"    --output-dir /workspace/whisper-small-sinhala/{run_name} \\\n"
        f"    --run-name {run_name} \\\n"
        f"    --wandb-project whisper \\\n"
        f"    --learning-rate {p['learning_rate']:.2e} \\\n"
        f"    --lr-scheduler-type {p['lr_scheduler_type']} \\\n"
        f"    --warmup-steps {WARMUP_STEPS} \\\n"
        f"    --per-device-train-batch-size {PER_DEVICE_BATCH} \\\n"
        f"    --gradient-accumulation-steps {GRAD_ACCUM} \\\n"
        f"    --num-train-epochs {p['num_train_epochs']} \\\n"
        f"    --noise-prob {NOISE_PROB} \\\n"
        f"    --stretch-prob {STRETCH_PROB} \\\n"
        f"    --pitch-prob {PITCH_PROB}"
    )
    print(cmd)
    print("=" * 70)


if __name__ == "__main__":
    main()
