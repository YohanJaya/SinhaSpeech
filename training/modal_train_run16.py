"""Modal training script for run16 — wraps final-training-scripts/finetune_whisper.py.

Runs the full fine-tune on Modal GPU with dataset cached to a Modal Volume.
finetune_whisper.py and prepare_whisper_dataset.py are baked into the image
so no local file access is needed during training.

Usage:
    # First run — downloads dataset + model weights to Volume, then trains:
    modal run modal_train_run16.py

    # Skip download if Volume already has the data:
    modal run modal_train_run16.py --skip-download

    # Resume an interrupted run:
    modal run modal_train_run16.py --skip-download --resume-from-checkpoint /vol/checkpoints/run16-v8-lr6.80e-5-cosine-e5/checkpoint-XXXX

    # Smoke test (CPU, verifies pipeline):
    modal run modal_train_run16.py --smoke-test
"""

import modal
import os
import sys

# ── CONFIG ────────────────────────────────────────────────────────────────────
WANDB_PROJECT = "whisper"
RUN_NAME     = "run16-v8-lr6.80e-5-cosine-e5"
HF_DATASET   = "SinhaSpeech/sinhala-asr-data-v8"
DATA_SPLIT   = "data"            # v8 stores files directly at repo root
MODEL_NAME   = "openai/whisper-small"
OUTPUT_DIR   = f"/vol/checkpoints/{RUN_NAME}"
DATA_DIR     = "/vol/data/v8"
MODEL_CACHE  = "/vol/model_cache/whisper-small"

# Best config from v8 Optuna (Trial 15 — lr=6.80e-05, 6 epochs, cosine)
# Using epoch 5 as stopping point since Trial 15 showed slight overfitting at epoch 6
LEARNING_RATE   = 6.80e-5
LR_SCHEDULER    = "cosine"
NUM_EPOCHS      = 5
WARMUP_STEPS    = 500
BATCH_SIZE      = 16
GRAD_ACCUM      = 4              # effective batch = 16 * 4 = 64
# ─────────────────────────────────────────────────────────────────────────────

VOLUME_NAME = "whisper-run16-vol"

app = modal.App("whisper-run16")

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "final-training-scripts", "requirements.txt")
    )
    .add_local_file(
        local_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), "final-training-scripts", "finetune_whisper.py"),
        remote_path="/scripts/finetune_whisper.py",
    )
    .add_local_file(
        local_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), "final-training-scripts", "prepare_whisper_dataset.py"),
        remote_path="/scripts/prepare_whisper_dataset.py",
    )
    .add_local_file(
        local_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), "final-training-scripts", "evaluate_finetuned.py"),
        remote_path="/scripts/evaluate_finetuned.py",
    )
)


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface")],
    cpu=4,
    memory=16384,
    timeout=3600,
)
def download_data():
    """Download v8 dataset and Whisper model weights to the Modal Volume."""
    import shutil
    from huggingface_hub import snapshot_download, hf_hub_download

    # Download dataset splits
    os.makedirs(DATA_DIR, exist_ok=True)
    for split in ["train", "validation", "test"]:
        dest = os.path.join(DATA_DIR, f"{split}.parquet")
        if os.path.exists(dest):
            size = os.path.getsize(dest) / 1e9
            print(f"  {split}.parquet already cached ({size:.2f} GB) — skipping")
            continue
        print(f"  Downloading {split}.parquet from {HF_DATASET} ...")
        path = hf_hub_download(
            repo_id=HF_DATASET,
            repo_type="dataset",
            filename=f"{split}.parquet",
            token=os.environ.get("HF_TOKEN"),
        )
        shutil.copy(path, dest)
        size = os.path.getsize(dest) / 1e9
        print(f"  Done: {dest} ({size:.2f} GB)")

    # Cache Whisper model weights
    if not os.path.exists(os.path.join(MODEL_CACHE, "config.json")):
        print(f"\n  Downloading {MODEL_NAME} weights ...")
        snapshot_download(MODEL_NAME, local_dir=MODEL_CACHE)
        print(f"  Done: {MODEL_CACHE}")
    else:
        print(f"\n  {MODEL_NAME} already cached — skipping")

    vol.commit()
    print("\nVolume committed. Ready to train.")


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[
        modal.Secret.from_name("huggingface"),
        modal.Secret.from_name("wandb"),
    ],
    gpu="A100-80GB",
    timeout=86400,  # 24h
)
def train(smoke_test: bool = False, resume_from_checkpoint: str = None):
    """Run the full fine-tune using finetune_whisper.py."""
    vol.reload()
    sys.path.insert(0, "/scripts")

    # Monkey-patch CONFIG constants so the script uses Volume paths
    # instead of its hardcoded local paths
    import finetune_whisper as fw
    fw.DATA_DIR   = DATA_DIR
    fw.MODEL_NAME = MODEL_CACHE
    fw.HF_DATASET = HF_DATASET
    fw.DATA_SPLIT = DATA_SPLIT

    sys.argv = [
        "finetune_whisper.py",
        "--output-dir",                  OUTPUT_DIR,
        "--run-name",                    RUN_NAME,
        "--no-download",
        "--wandb-project",           WANDB_PROJECT,
        "--learning-rate",               str(LEARNING_RATE),
        "--lr-scheduler-type",           LR_SCHEDULER,
        "--num-train-epochs",            str(NUM_EPOCHS),
        "--warmup-steps",                str(WARMUP_STEPS),
        "--per-device-train-batch-size", str(BATCH_SIZE),
        "--gradient-accumulation-steps", str(GRAD_ACCUM),
    ]
    if smoke_test:
        sys.argv.append("--smoke-test")
    if resume_from_checkpoint:
        sys.argv += ["--resume-from-checkpoint", resume_from_checkpoint]

    fw.main()

    vol.commit()
    print(f"\nCheckpoints saved to Volume at {OUTPUT_DIR}")


@app.local_entrypoint()
def main(
    skip_download: bool = False,
    smoke_test: bool = False,
    resume_from_checkpoint: str = None,
):
    if not skip_download:
        print("=== Step 1: Downloading data and model to Volume ===")
        download_data.remote()

    print(f"\n=== Step 2: Training {RUN_NAME} ===")
    print(f"  LR={LEARNING_RATE}  scheduler={LR_SCHEDULER}  epochs={NUM_EPOCHS}")
    print(f"  batch={BATCH_SIZE}x{GRAD_ACCUM}={BATCH_SIZE*GRAD_ACCUM} effective")
    train.remote(
        smoke_test=smoke_test,
        resume_from_checkpoint=resume_from_checkpoint,
    )
