#!/usr/bin/env bash
# Setup and launch run15 (mixed-language v7 data, anti-forgetting) on the GPU.
# Run from inside /shared-docker/sinhaspeech/training/
#
# Steps:
#   1. Build v7 dataset (v6 Sinhala + 10k LibriSpeech English)
#   2. Smoke test the pipeline
#   3. Full training run (same best params as run12: lr=8.56e-5, cosine, 6 epochs, bs=64)

set -euo pipefail

SCRIPT_DIR=/shared-docker/sinhaspeech/training
V6_DATA=$SCRIPT_DIR/data/stratified_v6/data
V7_DATA=$SCRIPT_DIR/data/stratified_v7/data
OUTPUT_DIR=/workspace/run15-v7-mixed-lr8.56e-5-cosine-e6
RUN_NAME=run15-v7-mixed-lr8.56e-5-cosine-e6
WANDB_PROJECT=whisper

echo "=== Step 1: Build v7 dataset ==="
mkdir -p "$V7_DATA"
python3 "$SCRIPT_DIR/build_v7_dataset.py" \
    --v6-dir "$V6_DATA" \
    --out-dir "$V7_DATA" \
    --n-english 10000

echo ""
echo "=== Step 2: Smoke test ==="
python3 "$SCRIPT_DIR/finetune_whisper.py" \
    --model-name openai/whisper-small \
    --output-dir "$OUTPUT_DIR-smoke" \
    --smoke-test \
    --data-dir "$V7_DATA"

echo ""
echo "=== Step 3: Full training ==="
python3 "$SCRIPT_DIR/finetune_whisper.py" \
    --model-name openai/whisper-small \
    --output-dir "$OUTPUT_DIR" \
    --run-name "$RUN_NAME" \
    --wandb-project "$WANDB_PROJECT" \
    --learning-rate 8.56e-5 \
    --lr-scheduler-type cosine \
    --per-device-train-batch-size 64 \
    --gradient-accumulation-steps 1 \
    --num-train-epochs 6 \
    --warmup-steps 500 \
    --noise-prob 0.2 \
    --stretch-prob 0.2 \
    --pitch-prob 0.2 \
    --dataloader-num-workers 8 \
    --data-dir "$V7_DATA"
