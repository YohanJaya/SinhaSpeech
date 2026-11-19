"""
Run16: Fine-tune Whisper-small on stratified_v7 with same params as run12/run15.
  lr=8.56e-5, cosine, 6 epochs, effective batch=54 (per_device=54, grad_accum=1),
  eval batch=64, warmup=500, augmentation prob=0.2

Dataset: SinhaSpeech/sinhala-asr-data  data/stratified_v7/
GPU:     A100-80GB (~8-9h)
Output:  Modal Volume "whisper-run16" + HuggingFace backup after training
"""

import os
import modal

# ── Image ─────────────────────────────────────────────────────────────────────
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
        "wandb>=0.17.0",
        "accelerate>=0.26.0",
    )
)

app        = modal.App("whisper-run16", image=image)
vol        = modal.Volume.from_name("whisper-run16", create_if_missing=True)
VOL        = "/run16"
scripts_vol = modal.Volume.from_name("whisper-run16-scripts", create_if_missing=True)
SCRIPTS_VOL = "/scripts"

HF_REPO    = "SinhaSpeech/sinhala-asr-data"
DATA_SPLIT = "data/stratified_v7"
OUTPUT_DIR = f"{VOL}/checkpoint"
BACKUP_REPO = "Yohan2003/whisper-small-sinhala-run16-backup"


# ── Single self-contained function: download + train + upload ─────────────────
# Everything runs inside the GPU container so no local connection is needed.
@app.function(
    gpu="A100-80GB",
    timeout=43200,        # 12 hours
    memory=65536,
    secrets=[
        modal.Secret.from_name("huggingface"),
        modal.Secret.from_name("wandb"),
    ],
    volumes={VOL: vol, SCRIPTS_VOL: scripts_vol},
)
def run_all():
    import sys, os, shutil
    from huggingface_hub import hf_hub_download, HfApi
    import pyarrow.parquet as pq

    # ── Step 1: Download data ─────────────────────────────────────────────────
    data_dir = f"{VOL}/data"
    os.makedirs(data_dir, exist_ok=True)
    for split in ["train", "validation", "test"]:
        dest = f"{data_dir}/{split}.parquet"
        if os.path.exists(dest):
            print(f"  {split}.parquet already cached, skipping.")
            continue
        print(f"Downloading {split}.parquet ...")
        path = hf_hub_download(
            repo_id=HF_REPO,
            repo_type="dataset",
            filename=f"{DATA_SPLIT}/{split}.parquet",
            token=os.environ["HF_TOKEN"],
        )
        shutil.copy(path, dest)
        n = pq.read_metadata(dest).num_rows
        print(f"  {split}.parquet: {n:,} rows")
    vol.commit()
    print("Data ready.\n")

    # ── Step 2: Write helper module ───────────────────────────────────────────
    local_dir = "/root/scripts"
    os.makedirs(local_dir, exist_ok=True)
    with open(f"{local_dir}/prepare_whisper_dataset.py", "w") as f:
        f.write(PREPARE_DATASET_SRC)
    sys.path.insert(0, local_dir)

    # ── Step 3: Train ─────────────────────────────────────────────────────────
    import torch
    import evaluate as ev
    import numpy as np
    from transformers import (
        WhisperForConditionalGeneration,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )
    from prepare_whisper_dataset import (
        NORMALIZE,
        DataCollatorSpeechSeq2SeqWithPadding,
        WhisperASRDataset,
        build_processor,
    )
    from transformers import TrainerCallback

    class VolumeCommitCallback(TrainerCallback):
        """Commit Modal volume after every epoch checkpoint so it survives container stop."""
        def on_save(self, args, state, control, **kwargs):
            print(f"Committing volume at step {state.global_step}...")
            vol.commit()
            print("Volume committed.")

    MODEL_NAME = "openai/whisper-small"
    LR         = 8.56e-5
    EPOCHS     = 6
    WARMUP     = 500

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    processor = build_processor(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.generation_config.language = "sinhala"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    print("SpecAugment enabled.")

    output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    train_ds = WhisperASRDataset(
        f"{data_dir}/train.parquet", processor,
        noise_prob=0.2, stretch_prob=0.2, pitch_prob=0.2,
    )
    eval_ds = WhisperASRDataset(f"{data_dir}/validation.parquet", processor)
    print(f"Train rows: {len(train_ds):,}  Val rows: {len(eval_ds):,}")

    collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    bf16 = torch.cuda.is_bf16_supported()
    precision = {"bf16": bf16, "fp16": not bf16}
    print(f"Mixed precision: {'bf16' if bf16 else 'fp16'}")

    wer_m = ev.load("wer")
    cer_m = ev.load("cer")

    def compute_metrics(pred):
        pred_ids  = pred.predictions
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = [NORMALIZE(s) for s in processor.tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)]
        label_str = [NORMALIZE(s) for s in processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)]
        return {
            "wer": 100 * wer_m.compute(predictions=pred_str, references=label_str),
            "cer": 100 * cer_m.compute(predictions=pred_str, references=label_str),
        }

    os.environ.setdefault("WANDB_PROJECT", "whisper")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP,
        num_train_epochs=EPOCHS,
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
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to=["wandb"],
        run_name="run16-v7-lr8.56e-5-cosine-e6",
        **precision,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
        processing_class=processor,
        callbacks=[VolumeCommitCallback()],
    )

    print("\nStarting training ...")
    trainer.train()
    print("Training complete.")

    metrics = trainer.evaluate()
    print(f"\nFinal val metrics: {metrics}")
    vol.commit()
    print("Checkpoint committed to volume.")

    # ── Step 4: Upload to HuggingFace ─────────────────────────────────────────
    print(f"\nUploading checkpoint to {BACKUP_REPO} ...")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=BACKUP_REPO, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=output_dir,
        repo_id=BACKUP_REPO,
        repo_type="model",
        commit_message="run16 best checkpoint (v7, lr=8.56e-5, cosine, 6 epochs)",
    )
    print(f"Done: https://huggingface.co/{BACKUP_REPO}")
    return metrics


@app.local_entrypoint()
def main():
    print("Starting run16 training (connected mode, use --detach to disconnect)...")
    run_all.remote()


# ── prepare_whisper_dataset.py source (embedded so no upload needed) ──────────
PREPARE_DATASET_SRC = r'''
import io
from dataclasses import dataclass
from typing import Any

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from transformers import WhisperFeatureExtractor, WhisperProcessor, WhisperTokenizer

LANGUAGE   = "sinhala"
TASK       = "transcribe"
TARGET_SR  = 16000

_LANG_TAG_TO_WHISPER = {"si": "sinhalese", "en": "english"}

NORMALIZE = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
])


def _read_parquet_table(path, columns):
    return pq.read_table(path, columns=columns, memory_map=True)


def build_processor(model_name="openai/whisper-small"):
    fe  = WhisperFeatureExtractor.from_pretrained(model_name)
    tok = WhisperTokenizer.from_pretrained(model_name, language=LANGUAGE, task=TASK)
    return WhisperProcessor(feature_extractor=fe, tokenizer=tok)


class WhisperASRDataset(torch.utils.data.Dataset):
    def __init__(self, parquet_path, processor,
                 noise_prob=0.0, noise_snr_db=(20.0, 30.0),
                 stretch_prob=0.0, stretch_rate_range=(0.9, 1.1),
                 pitch_prob=0.0, pitch_semitone_range=(-2.0, 2.0),
                 seed=None):
        schema_names = pq.read_schema(parquet_path).names
        read_cols = ["audio", "text", "language"] if "language" in schema_names else ["audio", "text"]
        self.table = _read_parquet_table(parquet_path, columns=read_cols)
        self._has_lang_col = "language" in read_cols
        self.processor = processor
        if self._has_lang_col:
            _base = "openai/whisper-small"
            self._tokenizers = {
                "si": processor.tokenizer,
                "en": WhisperTokenizer.from_pretrained(_base, language="english", task=TASK),
            }
        self.noise_prob        = noise_prob
        self.noise_snr_db      = noise_snr_db
        self.stretch_prob      = stretch_prob
        self.stretch_rate_range = stretch_rate_range
        self.pitch_prob        = pitch_prob
        self.pitch_semitone_range = pitch_semitone_range
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return self.table.num_rows

    def _maybe_add_noise(self, audio):
        if self.noise_prob <= 0.0 or self._rng.random() >= self.noise_prob:
            return audio
        sig = np.mean(audio**2)
        if sig <= 0.0:
            return audio
        snr = self._rng.uniform(*self.noise_snr_db)
        noise = self._rng.normal(0.0, np.sqrt(sig / (10**(snr/10))), size=audio.shape).astype(np.float32)
        return audio + noise

    def _maybe_time_stretch(self, audio):
        if self.stretch_prob <= 0.0 or self._rng.random() >= self.stretch_prob:
            return audio
        import librosa
        rate = self._rng.uniform(*self.stretch_rate_range)
        return librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)

    def _maybe_pitch_shift(self, audio):
        if self.pitch_prob <= 0.0 or self._rng.random() >= self.pitch_prob:
            return audio
        import librosa
        n_steps = self._rng.uniform(*self.pitch_semitone_range)
        return librosa.effects.pitch_shift(audio, sr=TARGET_SR, n_steps=n_steps).astype(np.float32)

    def __getitem__(self, idx):
        audio_bytes = self.table.column("audio")[idx].as_py()
        text        = self.table.column("text")[idx].as_py()
        audio, sr   = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if sr != TARGET_SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        audio = self._maybe_time_stretch(audio)
        audio = self._maybe_pitch_shift(audio)
        audio = self._maybe_add_noise(audio)
        input_features = self.processor.feature_extractor(audio, sampling_rate=TARGET_SR).input_features[0]
        if self._has_lang_col:
            lang = self.table.column("language")[idx].as_py()
            tok  = self._tokenizers.get(lang, self.processor.tokenizer)
        else:
            tok = self.processor.tokenizer
        labels = tok(text, truncation=True, max_length=448).input_ids
        return {
            "input_features": np.asarray(input_features, dtype=np.float32),
            "labels": labels,
        }


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor

    def __call__(self, features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch
'''
