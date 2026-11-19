"""Measure how many Whisper tokens the current tokenizer uses per Sinhala
character on the training transcripts, and print the 100 most frequent
characters.  Run this before add_sinhala_tokens.py to establish a baseline
tokens-per-character count that the extended tokenizer should beat.

Usage:
    python3 analyze_tokenizer.py data/stratified_v6/train.parquet
    python3 analyze_tokenizer.py data/stratified_v6/train.parquet --model openai/whisper-small
"""

import argparse
import collections
import unicodedata

import pyarrow.parquet as pq
from transformers import WhisperTokenizer

SINHALA_START = 0x0D80
SINHALA_END   = 0x0DFF
ZWJ           = "‍"
ZWNJ          = "‌"


def is_sinhala_char(ch: str) -> bool:
    cp = ord(ch)
    return (SINHALA_START <= cp <= SINHALA_END) or ch in (ZWJ, ZWNJ)


def analyze(parquet_path: str, model_name: str):
    print(f"Loading tokenizer: {model_name}  (language=sinhalese, task=transcribe)")
    tok = WhisperTokenizer.from_pretrained(model_name, language="sinhalese", task="transcribe")

    print(f"Reading {parquet_path} ...")
    table = pq.read_table(parquet_path, columns=["text"])
    texts = [row.as_py() for row in table.column("text")]
    print(f"  {len(texts):,} rows")

    char_counts: dict[str, int] = collections.Counter()
    total_sinhala_chars = 0
    total_sinhala_tokens = 0

    for text in texts:
        for ch in text:
            char_counts[ch] += 1
            if is_sinhala_char(ch):
                total_sinhala_chars += 1
                n_toks = len(tok.encode(ch, add_special_tokens=False))
                total_sinhala_tokens += n_toks

    print(f"\n--- Sinhala token efficiency ---")
    print(f"  Total Sinhala chars  : {total_sinhala_chars:,}")
    print(f"  Total tokens for them: {total_sinhala_tokens:,}")
    if total_sinhala_chars:
        print(f"  Tokens per char      : {total_sinhala_tokens / total_sinhala_chars:.3f}  "
              f"(ideal = 1.000, English ~0.25)")

    print(f"\n--- 100 most frequent characters ---")
    for ch, count in char_counts.most_common(100):
        cp = ord(ch)
        name = unicodedata.name(ch, "?")
        n_toks = len(tok.encode(ch, add_special_tokens=False))
        flag = " <-- multi-token" if n_toks > 1 else ""
        print(f"  U+{cp:04X}  {ch!r:6}  {count:8,}  {n_toks} tok  {name}{flag}")

    # Per-codepoint breakdown for all Sinhala chars seen
    print(f"\n--- Per-codepoint token cost (Sinhala only) ---")
    sinhala_chars = sorted(set(ch for ch in char_counts if is_sinhala_char(ch)))
    for ch in sinhala_chars:
        cp = ord(ch)
        n_toks = len(tok.encode(ch, add_special_tokens=False))
        name = unicodedata.name(ch, "?")
        freq = char_counts[ch]
        print(f"  U+{cp:04X}  {ch!r:6}  freq={freq:8,}  {n_toks} tok  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parquet_path", help="path to train.parquet (local or gs://...)")
    parser.add_argument("--model", default="openai/whisper-small", dest="model_name")
    args = parser.parse_args()
    analyze(args.parquet_path, args.model_name)


if __name__ == "__main__":
    main()
