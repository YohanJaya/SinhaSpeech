#!/usr/bin/env bash
# Setup and launch run14 (extended tokenizer) on the GPU pod.
# Run from inside /shared-docker/sinhaspeech/training/
#
# Steps:
#   1. Build extended model (run once, ~2 min)
#   2. Smoke test
#   3. Full training run

set -euo pipefail

WORKSPACE=/workspace
EXTENDED_MODEL=$WORKSPACE/whisper-small-sinhala-extended
OUTPUT_DIR=$WORKSPACE/run14-v6-extended-tok-lr8.56e-5-cosine-e6
RUN_NAME=run14-v6-extended-tok-lr8.56e-5-cosine-e6
WANDB_PROJECT=whisper

echo "=== Step 1: Build extended tokenizer model ==="
python3 add_sinhala_tokens.py --output-dir "$EXTENDED_MODEL"

echo ""
echo "=== Step 2: Smoke test ==="
python3 finetune_whisper_extended_tok.py \
    --extended-model-dir "$EXTENDED_MODEL" \
    --output-dir "$OUTPUT_DIR-smoke" \
    --smoke-test

echo ""
echo "=== Step 3: Full training ==="
python3 finetune_whisper_extended_tok.py \
    --extended-model-dir "$EXTENDED_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "$RUN_NAME" \
    --wandb-project "$WANDB_PROJECT" \
    --learning-rate 8.56e-5 \
    --embedding-lr 1e-4 \
    --lr-scheduler-type cosine \
    --per-device-train-batch-size 64 \
    --gradient-accumulation-steps 1 \
    --num-train-epochs 6 \
    --warmup-steps 500
