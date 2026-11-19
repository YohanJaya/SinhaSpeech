"""Shared data loader for all Whisper Sinhala ASR fine-tuning scripts.

Wraps a split parquet file (schema: audio / text / language?) into a
PyTorch Dataset that yields Whisper-ready (input_features, labels) pairs.
Features are computed on-the-fly to avoid the ~100GB precomputed cache.

Mixed-language datasets (v7+) store a `language` column ("si" or "en").
When present, each row is tokenized with the correct language prefix so
the decoder learns the right language-task header per sample.
Datasets without the column default to Sinhala (backward-compatible).
"""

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

# Used ONLY for WER/CER scoring at eval time — training targets keep punctuation.
NORMALIZE = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
])


def _read_parquet_table(path: str, columns: list[str]):
    is_remote = path.startswith("gs://")
    return pq.read_table(path, columns=columns, memory_map=not is_remote)


def build_processor(model_name: str = "openai/whisper-small") -> WhisperProcessor:
    fe  = WhisperFeatureExtractor.from_pretrained(model_name)
    tok = WhisperTokenizer.from_pretrained(model_name, language=LANGUAGE, task=TASK)
    return WhisperProcessor(feature_extractor=fe, tokenizer=tok)


class WhisperASRDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        parquet_path: str,
        processor: WhisperProcessor,
        noise_prob: float = 0.0,
        noise_snr_db: tuple[float, float] = (20.0, 30.0),
        stretch_prob: float = 0.0,
        stretch_rate_range: tuple[float, float] = (0.9, 1.1),
        pitch_prob: float = 0.0,
        pitch_semitone_range: tuple[float, float] = (-2.0, 2.0),
        seed: int | None = None,
    ):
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

        self.noise_prob         = noise_prob
        self.noise_snr_db       = noise_snr_db
        self.stretch_prob       = stretch_prob
        self.stretch_rate_range = stretch_rate_range
        self.pitch_prob         = pitch_prob
        self.pitch_semitone_range = pitch_semitone_range
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return self.table.num_rows

    def _maybe_add_noise(self, audio: np.ndarray) -> np.ndarray:
        if self.noise_prob <= 0.0 or self._rng.random() >= self.noise_prob:
            return audio
        sig = np.mean(audio ** 2)
        if sig <= 0.0:
            return audio
        snr = self._rng.uniform(*self.noise_snr_db)
        noise = self._rng.normal(0.0, np.sqrt(sig / (10 ** (snr / 10))), size=audio.shape).astype(np.float32)
        return audio + noise

    def _maybe_time_stretch(self, audio: np.ndarray) -> np.ndarray:
        if self.stretch_prob <= 0.0 or self._rng.random() >= self.stretch_prob:
            return audio
        import librosa
        rate = self._rng.uniform(*self.stretch_rate_range)
        return librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)

    def _maybe_pitch_shift(self, audio: np.ndarray) -> np.ndarray:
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

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch
