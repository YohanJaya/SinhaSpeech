"""Full fine-tune of Whisper for Sinhala ASR — every weight is trained.

Works on any GPU platform (RunPod, Modal, Vast.ai, local, Colab).
To switch datasets or model, change only the CONFIG block below.

Usage:
    python3 finetune_whisper.py \\
        --output-dir /workspace/run17-v7-lr8.56e-5-cosine-e6 \\
        --run-name   run17-v7-lr8.56e-5-cosine-e6 \\
        --wandb-project whisper

    # Resume an interrupted run:
    python3 finetune_whisper.py \\
        --output-dir /workspace/run17-v7-lr8.56e-5-cosine-e6 \\
        --resume-from-checkpoint /workspace/run17-v7-lr8.56e-5-cosine-e6/checkpoint-5076

    # Smoke-test on CPU (sanity-check the pipeline, no real training):
    python3 finetune_whisper.py --smoke-test
"""

import argparse
import os
import sys

import evaluate
import torch
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
)

sys.path.insert(0, os.path.dirname(__file__))
from prepare_whisper_dataset import (
    NORMALIZE,
    DataCollatorSpeechSeq2SeqWithPadding,
    WhisperASRDataset,
    build_processor,
)

# ── CONFIG — change only these values between runs ────────────────────────────
MODEL_NAME   = "openai/whisper-small"           # base model to fine-tune from
HF_DATASET   = "SinhaSpeech/sinhala-asr-data"  # HuggingFace dataset repo
DATA_SPLIT   = "data/stratified_v7"             # subfolder inside the dataset repo
DATA_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stratified_v7")
# ─────────────────────────────────────────────────────────────────────────────
# All hyperparameters below are also overridable via CLI flags (see --help).
# Defaults reflect the best config found in run12/run15/run16.

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def pick_precision():
    if not torch.cuda.is_available():
        return {"fp16": False, "bf16": False}
    return {"bf16": True, "fp16": False} if torch.cuda.is_bf16_supported() else {"fp16": True, "bf16": False}


def make_compute_metrics(processor):
    pad_id = processor.tokenizer.pad_token_id

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = pad_id
        pred_str  = [NORMALIZE(s) for s in processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)]
        label_str = [NORMALIZE(s) for s in processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        return {
            "wer": 100 * wer_metric.compute(predictions=pred_str, references=label_str),
            "cer": 100 * cer_metric.compute(predictions=pred_str, references=label_str),
        }

    return compute_metrics


def download_data(data_dir: str, hf_dataset: str, data_split: str):
    """Download train/validation/test parquet files from HuggingFace if not cached."""
    import shutil
    from huggingface_hub import hf_hub_download
    os.makedirs(data_dir, exist_ok=True)
    for split in ["train", "validation", "test"]:
        dest = os.path.join(data_dir, f"{split}.parquet")
        if os.path.exists(dest):
            print(f"  {split}.parquet already cached.")
            continue
        print(f"  Downloading {split}.parquet from {hf_dataset} ...")
        path = hf_hub_download(
            repo_id=hf_dataset,
            repo_type="dataset",
            filename=f"{data_split}/{split}.parquet",
        )
        shutil.copy(path, dest)
        print(f"  Done: {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir",   default="whisper-sinhala-finetune")
    parser.add_argument("--run-name",     default=None)
    parser.add_argument("--wandb-project", default=None, help="omit to disable W&B")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--smoke-test",  action="store_true",
                         help="2-step CPU run to sanity-check the pipeline")
    parser.add_argument("--no-download", action="store_true",
                         help="skip HuggingFace download (data already in DATA_DIR)")
    # Hyperparameters — all have sensible defaults, override per run as needed
    parser.add_argument("--learning-rate",            type=float, default=8.56e-5)
    parser.add_argument("--lr-scheduler-type",        default="cosine",
                         help="cosine / linear / constant_with_warmup")
    parser.add_argument("--num-train-epochs",         type=float, default=6.0)
    parser.add_argument("--warmup-steps",             type=int,   default=500)
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--per-device-eval-batch-size",  type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4,
                         help="effective batch = per_device * grad_accum (default 16*4=64)")
    parser.add_argument("--dataloader-num-workers",   type=int,   default=4)
    parser.add_argument("--noise-prob",   type=float, default=0.2, help="0 to disable")
    parser.add_argument("--stretch-prob", type=float, default=0.2, help="0 to disable")
    parser.add_argument("--pitch-prob",   type=float, default=0.2, help="0 to disable")
    args = parser.parse_args()

    if not args.no_download:
        print("Checking / downloading dataset ...")
        download_data(DATA_DIR, HF_DATASET, DATA_SPLIT)

    print(f"Model: {MODEL_NAME}")
    processor = build_processor(MODEL_NAME)
    model     = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.generation_config.language = "sinhala"
    model.generation_config.task     = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.apply_spec_augment  = True
    model.config.mask_time_prob      = 0.05
    model.config.mask_feature_prob   = 0.05

    train_ds = WhisperASRDataset(
        os.path.join(DATA_DIR, "train.parquet"), processor,
        noise_prob=args.noise_prob, stretch_prob=args.stretch_prob, pitch_prob=args.pitch_prob,
    )
    eval_ds = WhisperASRDataset(os.path.join(DATA_DIR, "validation.parquet"), processor)
    print(f"Train: {len(train_ds):,}  Val: {len(eval_ds):,}")
    print(f"LR={args.learning_rate}  scheduler={args.lr_scheduler_type}  epochs={args.num_train_epochs}  "
          f"batch={args.per_device_train_batch_size}x{args.gradient_accumulation_steps}="
          f"{args.per_device_train_batch_size * args.gradient_accumulation_steps} effective")

    collator  = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    precision = pick_precision()
    print(f"Mixed precision: {precision}")

    if args.smoke_test:
        train_ds = torch.utils.data.Subset(train_ds, range(4))
        eval_ds  = torch.utils.data.Subset(eval_ds,  range(4))
        training_args = Seq2SeqTrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            max_steps=2,
            eval_strategy="no",
            save_strategy="no",
            logging_steps=1,
            predict_with_generate=False,
            remove_unused_columns=False,
            report_to=[],
            dataloader_num_workers=0,
            **precision,
        )
        Seq2SeqTrainer(
            args=training_args, model=model,
            train_dataset=train_ds, eval_dataset=eval_ds,
            data_collator=collator, processing_class=processor,
        ).train()
        print("Smoke test passed.")
        return

    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    run_name = args.run_name or os.path.basename(os.path.normpath(args.output_dir))
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=1,
        logging_steps=25,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        report_to=["wandb"] if args.wandb_project else [],
        run_name=run_name,
        **precision,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
    )

    print(f"\nStarting training: {run_name}")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    metrics = trainer.evaluate()
    print(f"\nFinal val metrics: {metrics}")


if __name__ == "__main__":
    main()
