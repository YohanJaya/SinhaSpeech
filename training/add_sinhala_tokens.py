"""Extend Whisper-small's tokenizer and embedding table with explicit Sinhala
codepoints, then verify the result before saving.

Why: Whisper's byte-level BPE uses up to 3 tokens per Sinhala character (each
codepoint is 3 UTF-8 bytes).  Adding the 91 assigned Sinhala codepoints (U+0D80
– U+0DFF) plus ZWJ (U+200D) and ZWNJ (U+200C) as single tokens cuts decoder
steps and makes sequences easier to predict.

Constraints honoured (from claude_code_prompt.md):
 1. Tokenizer loaded with language="sinhalese", task="transcribe".
 2. Membership tested via encode length, not vocab key lookup (byte-level BPE
    vocab keys are byte-placeholder strings, not raw Sinhala).
 3. ZWJ and ZWNJ included -- needed for conjuncts like ශ්‍රී.
 4. Old encoding of each new token captured BEFORE add_tokens.
 5. New embedding rows mean-initialized from the byte-token embeddings that
    previously spelled each character, then rescaled to the average row norm
    (averaging shrinks vectors; proj_out is tied to embed_tokens so short rows
    produce small logits and the model never predicts that token).
 6. Verify proj_out.weight.data_ptr() == embed_tokens.weight.data_ptr().
 7. Round-trip failures must be 0 -- if any fail, script aborts.

Output: --output-dir saves the extended processor + model weights so
finetune_whisper_extended_tok.py can load from there.

Usage:
    python3 add_sinhala_tokens.py \\
        --output-dir /workspace/whisper-small-sinhala-extended \\
        [--model openai/whisper-small]
"""

import argparse
import sys

import torch
from transformers import (
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

SINHALA_CODEPOINTS = list(range(0x0D80, 0x0E00))   # all 128 slots; ~91 assigned
EXTRA_CODEPOINTS   = [0x200D, 0x200C]               # ZWJ, ZWNJ -- conjuncts need them


def chars_needing_new_tokens(tok: WhisperTokenizer) -> list[str]:
    """Return codepoints that currently encode to >1 token (need a new entry)."""
    candidates = [chr(cp) for cp in SINHALA_CODEPOINTS + EXTRA_CODEPOINTS]
    return [ch for ch in candidates if len(tok.encode(ch, add_special_tokens=False)) > 1]


def mean_init_embedding(
    old_ids: list[int],
    embed_matrix: torch.Tensor,
    target_norm: float,
) -> torch.Tensor:
    """Average the rows of embed_matrix at old_ids, then rescale to target_norm."""
    rows = embed_matrix[old_ids]               # (n, d)
    mean = rows.mean(dim=0)                    # (d,)
    current_norm = mean.norm().item()
    if current_norm > 0:
        mean = mean * (target_norm / current_norm)
    return mean


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--output-dir", required=True,
                        help="directory to save the extended processor + model")
    args = parser.parse_args()

    print(f"Loading tokenizer: {args.model}  (language=sinhalese, task=transcribe)")
    tok = WhisperTokenizer.from_pretrained(args.model, language="sinhalese", task="transcribe")

    new_chars = chars_needing_new_tokens(tok)
    print(f"\nCharacters needing new tokens: {len(new_chars)}")
    for ch in new_chars:
        cp = ord(ch)
        old_ids = tok.encode(ch, add_special_tokens=False)
        print(f"  U+{cp:04X}  {ch!r}  old tokens: {old_ids}  ({len(old_ids)} -> 1)")

    if not new_chars:
        print("Nothing to add -- all Sinhala codepoints already tokenize to 1 token.")
        sys.exit(0)

    # --- Capture old encodings BEFORE calling add_tokens (constraint 4) ---
    old_encodings: dict[str, list[int]] = {
        ch: tok.encode(ch, add_special_tokens=False) for ch in new_chars
    }

    print(f"\nLoading model: {args.model}")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.eval()

    embed = model.model.decoder.embed_tokens  # same object as proj_out.weight rows
    old_vocab_size = embed.weight.shape[0]

    # --- Verify weight tying before touching anything (constraint 7) ---
    assert (model.proj_out.weight.data_ptr() == embed.weight.data_ptr()), \
        "proj_out is NOT tied to embed_tokens -- model architecture changed?"
    print("Weight tying verified: proj_out.weight.data_ptr() == embed_tokens.weight.data_ptr()")

    # Average row norm across the existing vocab -- used for rescaling (constraint 6)
    with torch.no_grad():
        avg_norm = embed.weight.norm(dim=1).mean().item()
    print(f"Average embedding row norm (existing vocab): {avg_norm:.4f}")

    # --- Add tokens to the tokenizer ---
    n_added = tok.add_tokens(new_chars)
    new_vocab_size = len(tok)
    print(f"\nAdded {n_added} tokens.  Vocab size: {old_vocab_size} -> {new_vocab_size}")

    # --- Resize model embedding table ---
    model.resize_token_embeddings(new_vocab_size)

    # After resize, fetch embed again (resize may allocate a new tensor)
    embed = model.model.decoder.embed_tokens

    # --- Mean-init new rows (constraints 5 & 6) ---
    with torch.no_grad():
        old_embed = model.model.decoder.embed_tokens.weight[:old_vocab_size]
        for ch in new_chars:
            new_id = tok.convert_tokens_to_ids(ch)
            old_ids = old_encodings[ch]
            new_row = mean_init_embedding(old_ids, old_embed, avg_norm)
            embed.weight[new_id] = new_row

    # --- Re-tie proj_out after resize (resize_token_embeddings may break tying) ---
    model.proj_out.weight = embed.weight
    assert (model.proj_out.weight.data_ptr() == embed.weight.data_ptr()), \
        "Weight tying broken after resize -- fix the tie manually."
    print("Weight tying re-verified after resize.")

    # --- Verification (constraint): embedding rows == len(tokenizer) ---
    assert embed.weight.shape[0] == new_vocab_size, \
        f"Mismatch: embed rows={embed.weight.shape[0]}, vocab={new_vocab_size}"
    print(f"Embedding shape check passed: {embed.weight.shape[0]} rows == {new_vocab_size} vocab")

    # --- Round-trip check (constraint): must be 0 failures ---
    print("\n--- Round-trip verification ---")
    failures = 0
    for ch in new_chars:
        enc = tok.encode(ch, add_special_tokens=False)
        dec = tok.decode(enc, skip_special_tokens=True)
        old_count = len(old_encodings[ch])
        new_count = len(enc)
        ok = (dec == ch) and (new_count == 1)
        if not ok:
            print(f"  FAIL  U+{ord(ch):04X}  {ch!r}  enc={enc}  decoded={dec!r}")
            failures += 1
        else:
            print(f"  ok    U+{ord(ch):04X}  {ch!r}  {old_count} tok -> {new_count} tok")

    if failures:
        print(f"\n{failures} round-trip failure(s) -- ABORTING.  "
              "A tokenizer that cannot reproduce its own input will corrupt every training label.")
        sys.exit(1)
    print(f"All {len(new_chars)} round-trips passed.")

    # --- Save ---
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    processor = WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tok)

    print(f"\nSaving extended processor + model to {args.output_dir} ...")
    processor.save_pretrained(args.output_dir)
    model.save_pretrained(args.output_dir)
    print("Done.")

    print(f"\nSummary:")
    print(f"  Original vocab size : {old_vocab_size}")
    print(f"  New vocab size      : {new_vocab_size}")
    print(f"  New tokens added    : {n_added}")
    print(f"  Round-trip failures : 0")
    print(f"  Output dir          : {args.output_dir}")


if __name__ == "__main__":
    main()
