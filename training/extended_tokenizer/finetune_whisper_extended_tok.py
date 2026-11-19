"""Fine-tune the extended-tokenizer Whisper model for Sinhala ASR.

Loads a model + processor that was already extended by add_sinhala_tokens.py
(vocabulary enlarged with explicit Sinhala codepoints, new embedding rows
mean-initialized).  Uses two parameter groups so new embedding rows get a
higher learning rate than the rest of the model (constraint 9 from
claude_code_prompt.md), and freezes the encoder for the first epoch then
unfreezes it (constraint 10).

Constraints from claude_code_prompt.md honoured here:
 8. embed_tokens and proj_out fully trainable (no LoRA on them).
 9. LR ~1e-4 for embeddings, ~1e-5 for everything else.
10. Encoder frozen for first epoch, unfrozen thereafter.

Same data pipeline as finetune_whisper.py (WhisperASRDataset from
prepare_whisper_dataset.py), same stratified_v6 split.

Usage:
    # 1. First build the extended model (run once):
    python3 add_sinhala_tokens.py --output-dir /workspace/whisper-extended

    # 2. Smoke-test:
    python3 finetune_whisper_extended_tok.py \\
        --extended-model-dir /workspace/whisper-extended \\
        --output-dir /workspace/run14-extended-smoke \\
        --smoke-test

    # 3. Full run:
    python3 finetune_whisper_extended_tok.py \\
        --extended-model-dir /workspace/whisper-extended \\
        --output-dir /workspace/run14-v6-extended-tok-lr8.56e-5-cosine-e6 \\
        --run-name run14-v6-extended-tok-lr8.56e-5-cosine-e6 \\
        --wandb-project whisper \\
        --learning-rate 8.56e-5 \\
        --lr-scheduler-type cosine \\
        --per-device-train-batch-size 64 \\
        --num-train-epochs 6
"""

import argparse
import os
import sys

import evaluate
import numpy as np
import torch
from torch.optim import AdamW
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    get_scheduler,
)

sys.path.insert(0, os.path.dirname(__file__))
from prepare_whisper_dataset import (  # noqa: E402
    NORMALIZE,
    DataCollatorSpeechSeq2SeqWithPadding,
    WhisperASRDataset,
)

DATA_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stratified_v6", "data")
TRAIN_PARQUET = os.path.join(DATA_DIR, "train.parquet")
EVAL_PARQUET  = os.path.join(DATA_DIR, "validation.parquet")

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def pick_mixed_precision():
    if not torch.cuda.is_available():
        return {"fp16": False, "bf16": False}
    if torch.cuda.is_bf16_supported():
        return {"fp16": False, "bf16": True}
    return {"fp16": True, "bf16": False}


def make_compute_metrics(processor):
    pad_id = processor.tokenizer.pad_token_id

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = pad_id
        pred_str  = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        pred_str  = [NORMALIZE(p) for p in pred_str]
        label_str = [NORMALIZE(l) for l in label_str]
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer, "cer": cer}

    return compute_metrics


class FreezeEncoderCallback(torch.utils.data.Dataset):
    """Not a dataset -- reusing the import.  Defined below as a TrainerCallback."""
    pass


from transformers import TrainerCallback  # noqa: E402 (after torch import)


class EncoderFreezeUnfreezeCallback(TrainerCallback):
    """Freeze encoder at init, unfreeze after the first epoch completes."""

    def __init__(self, model):
        self._model = model

    def on_train_begin(self, args, state, control, **kwargs):
        print("\n[EncoderFreezeUnfreezeCallback] Freezing encoder for epoch 1.")
        for p in self._model.model.encoder.parameters():
            p.requires_grad_(False)

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.epoch == 1.0:
            print("\n[EncoderFreezeUnfreezeCallback] Unfreezing encoder (epoch 1 done).")
            for p in self._model.model.encoder.parameters():
                p.requires_grad_(True)


def build_optimizer(model, args_lr: float, embed_lr: float, weight_decay: float = 0.0):
    """Two parameter groups: embed_tokens + proj_out at embed_lr, rest at args_lr.

    embed_tokens and proj_out are tied (same tensor), so listing them once in
    one group is enough -- PyTorch optimizer deduplicates by data_ptr.
    """
    embed_params = set(model.model.decoder.embed_tokens.parameters())
    # proj_out shares the same weight tensor, no need to add it separately

    embed_group  = [p for p in model.parameters() if any(p.data_ptr() == e.data_ptr() for e in embed_params)]
    other_group  = [p for p in model.parameters() if not any(p.data_ptr() == e.data_ptr() for e in embed_params)]

    print(f"Optimizer groups: embed={len(embed_group)} tensors @ lr={embed_lr}, "
          f"other={len(other_group)} tensors @ lr={args_lr}")

    return AdamW(
        [
            {"params": embed_group, "lr": embed_lr},
            {"params": other_group, "lr": args_lr},
        ],
        weight_decay=weight_decay,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extended-model-dir", required=True,
                        help="output dir from add_sinhala_tokens.py (extended processor + model)")
    parser.add_argument("--output-dir", default="whisper-small-sinhala-extended-run")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--num-train-epochs", type=float, default=6.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=64)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=8.56e-5,
                        help="LR for non-embedding params (best from Optuna run12 sweep)")
    parser.add_argument("--embedding-lr", type=float, default=1e-4,
                        help="LR for embed_tokens / proj_out (higher than rest; constraint 9)")
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--dataloader-num-workers", type=int, default=8)
    parser.add_argument("--no-spec-augment", action="store_true")
    parser.add_argument("--noise-prob", type=float, default=0.2)
    parser.add_argument("--noise-snr-db-min", type=float, default=20.0)
    parser.add_argument("--noise-snr-db-max", type=float, default=30.0)
    parser.add_argument("--stretch-prob", type=float, default=0.2)
    parser.add_argument("--stretch-rate-min", type=float, default=0.9)
    parser.add_argument("--stretch-rate-max", type=float, default=1.1)
    parser.add_argument("--pitch-prob", type=float, default=0.2)
    parser.add_argument("--pitch-semitones-min", type=float, default=-2.0)
    parser.add_argument("--pitch-semitones-max", type=float, default=2.0)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    print(f"Loading extended processor from {args.extended_model_dir}")
    processor = WhisperProcessor.from_pretrained(args.extended_model_dir)
    print(f"Extended vocab size: {len(processor.tokenizer)}")

    print(f"Loading extended model from {args.extended_model_dir}")
    model = WhisperForConditionalGeneration.from_pretrained(args.extended_model_dir)
    model.generation_config.language = "sinhala"
    model.generation_config.task     = "transcribe"
    model.generation_config.forced_decoder_ids = None

    # Confirm weight tying survived the load
    embed = model.model.decoder.embed_tokens
    assert model.proj_out.weight.data_ptr() == embed.weight.data_ptr(), \
        "proj_out not tied to embed_tokens after load -- recheck add_sinhala_tokens.py output"
    print("Weight tying confirmed after load.")

    if not args.no_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob     = 0.05
        model.config.mask_feature_prob  = 0.05
        print("SpecAugment enabled.")

    train_dataset = WhisperASRDataset(
        TRAIN_PARQUET, processor,
        noise_prob=args.noise_prob,
        noise_snr_db=(args.noise_snr_db_min, args.noise_snr_db_max),
        stretch_prob=args.stretch_prob,
        stretch_rate_range=(args.stretch_rate_min, args.stretch_rate_max),
        pitch_prob=args.pitch_prob,
        pitch_semitone_range=(args.pitch_semitones_min, args.pitch_semitones_max),
    )
    eval_dataset  = WhisperASRDataset(EVAL_PARQUET, processor)
    print(f"train rows: {len(train_dataset)}  eval rows: {len(eval_dataset)}")

    collator  = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    precision = pick_mixed_precision()
    print(f"Mixed precision: {precision}")

    if args.smoke_test:
        train_dataset = torch.utils.data.Subset(train_dataset, range(min(4, len(train_dataset))))
        eval_dataset  = torch.utils.data.Subset(eval_dataset,  range(min(4, len(eval_dataset))))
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
        trainer = Seq2SeqTrainer(
            args=training_args,
            model=model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=collator,
            processing_class=processor,
        )
        print("\nRunning smoke test (2 steps)...")
        trainer.train()
        print("\nSmoke test passed.")
        return

    run_name   = args.run_name or os.path.basename(os.path.normpath(args.output_dir))
    report_to  = ["wandb"] if args.wandb_project else []
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        # learning_rate here is used by the scheduler; actual per-group LRs are
        # set by the custom optimizer below, but Trainer needs a value here.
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
        logging_steps=25,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        report_to=report_to,
        run_name=run_name,
        **precision,
    )

    optimizer = build_optimizer(model, args.learning_rate, args.embedding_lr)

    freeze_callback = EncoderFreezeUnfreezeCallback(model)

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor,
        optimizers=(optimizer, None),   # None = let Trainer build the scheduler
        callbacks=[freeze_callback],
    )

    print("\nStarting training..." if not args.resume_from_checkpoint
          else f"\nResuming from {args.resume_from_checkpoint}...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print(f"\nSaving best checkpoint to {args.output_dir}")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    metrics = trainer.evaluate()
    print(f"\nFinal validation metrics: {metrics}")


if __name__ == "__main__":
    main()
