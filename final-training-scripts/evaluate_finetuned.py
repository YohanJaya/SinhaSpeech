"""Score fine-tuned Whisper checkpoints/adapters against the test set.

Handles full fine-tune checkpoints (--model) and LoRA adapters (--lora).
Pass multiple runs in one call — output is ranked by WER best-first.

Usage:
    # Compare a full checkpoint vs a LoRA adapter
    python3 evaluate_finetuned.py \\
        --model /workspace/run17-v7-lr8.56e-5-cosine-e6 \\
        --lora  /workspace/run17-lora-v7:openai/whisper-small

    # Quick pass on 200 samples before the full run
    python3 evaluate_finetuned.py --model <dir> --max-samples 200

    # Log ranked summary to W&B
    python3 evaluate_finetuned.py --model <dir> \\
        --wandb-project whisper --run-name test-eval
"""

import argparse
import csv
import io
import os
import sys
import time

import evaluate
import jiwer
import pyarrow.parquet as pq
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

TARGET_SR = 16000

# ── CONFIG — change DATA_DIR to point at your dataset ────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "stratified_v7")
HF_DATASET = "SinhaSpeech/sinhala-asr-data"
DATA_SPLIT = "data/stratified_v7"
# ─────────────────────────────────────────────────────────────────────────────

TEST_PARQUET = os.path.join(DATA_DIR, "test.parquet")

NORMALIZE = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
])


def download_test(data_dir: str, hf_dataset: str, data_split: str):
    import shutil
    from huggingface_hub import hf_hub_download
    os.makedirs(data_dir, exist_ok=True)
    dest = os.path.join(data_dir, "test.parquet")
    if os.path.exists(dest):
        return
    print("Downloading test.parquet ...")
    path = hf_hub_download(repo_id=hf_dataset, repo_type="dataset",
                            filename=f"{data_split}/test.parquet")
    shutil.copy(path, dest)


class EvalDataset(torch.utils.data.Dataset):
    def __init__(self, parquet_path, max_samples=None):
        is_remote = parquet_path.startswith("gs://")
        tbl = pq.read_table(parquet_path, columns=["audio", "text"], memory_map=not is_remote)
        self.n     = tbl.num_rows if max_samples is None else min(max_samples, tbl.num_rows)
        self.audio = tbl.column("audio")
        self.text  = tbl.column("text")

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        audio, sr = sf.read(io.BytesIO(self.audio[idx].as_py()), dtype="float32")
        if sr != TARGET_SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        return audio, self.text[idx].as_py()


def _collate(batch):
    audios, texts = zip(*batch)
    return list(audios), list(texts)


def load_model(spec, device):
    processor = WhisperProcessor.from_pretrained(spec["processor_repo"])
    if spec["type"] == "full":
        model = WhisperForConditionalGeneration.from_pretrained(spec["path"])
    else:
        from peft import PeftModel
        base  = WhisperForConditionalGeneration.from_pretrained(spec["base_model"])
        model = PeftModel.from_pretrained(base, spec["path"])
    model.generation_config.language = "sinhala"
    model.generation_config.task     = "transcribe"
    model.generation_config.forced_decoder_ids = None
    return processor, model.to(device).eval()


def score(spec, dataset, device, batch_size):
    processor, model = load_model(spec, device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=_collate)

    preds, refs = [], []
    t0 = time.time()
    with torch.no_grad():
        for audios, texts in tqdm(loader, desc=os.path.basename(spec["path"])):
            feats = processor.feature_extractor(audios, sampling_rate=TARGET_SR, return_tensors="pt")
            ids   = model.generate(feats.input_features.to(device), max_new_tokens=225)
            preds.extend(processor.tokenizer.batch_decode(ids, skip_special_tokens=True))
            refs.extend(texts)

    norm_p = [NORMALIZE(p) for p in preds]
    norm_r = [NORMALIZE(r) for r in refs]
    wer = 100 * evaluate.load("wer").compute(predictions=norm_p, references=norm_r)
    cer = 100 * evaluate.load("cer").compute(predictions=norm_p, references=norm_r)

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return {"wer": wer, "cer": cer, "n": len(refs),
            "elapsed": time.time() - t0, "predictions": preds, "references": refs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model",  action="append", default=[], dest="models", metavar="DIR")
    parser.add_argument("--lora",   action="append", default=[], dest="loras",
                        metavar="DIR:BASE_MODEL",
                        help="e.g. /workspace/run17-lora:openai/whisper-small")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size",  type=int, default=8)
    parser.add_argument("--output-dir",  default=".")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--run-name",    default=None)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()

    if not args.models and not args.loras:
        parser.error("pass at least one --model or --lora")

    if not args.no_download:
        download_test(DATA_DIR, HF_DATASET, DATA_SPLIT)

    specs = {}
    for path in args.models:
        specs[path] = {"type": "full", "path": path, "processor_repo": path}
    for s in args.loras:
        adapter, _, base = s.partition(":")
        if not base:
            raise SystemExit(f"--lora expects 'dir:base_model', got: {s!r}")
        specs[adapter] = {"type": "lora", "path": adapter, "base_model": base, "processor_repo": base}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading test set: {TEST_PARQUET}")
    dataset = EvalDataset(TEST_PARQUET, max_samples=args.max_samples)
    print(f"{len(dataset):,} rows\n")

    results = {}
    for name, spec in specs.items():
        print(f"=== {name} ({spec['type']}) ===")
        r = score(spec, dataset, device, args.batch_size)
        results[name] = r
        print(f"  WER: {r['wer']:.2f}%  CER: {r['cer']:.2f}%  ({r['n']} samples, {r['elapsed']:.0f}s)\n")

    ranked = sorted(results.items(), key=lambda kv: kv[1]["wer"])
    print("=== Summary (best WER first) ===")
    print(f"{'model':<55} {'WER':>8} {'CER':>8}")
    for name, r in ranked:
        print(f"{name:<55} {r['wer']:>7.2f}% {r['cer']:>7.2f}%")
    best_name, best_r = ranked[0]
    print(f"\nBest: {best_name}  WER={best_r['wer']:.2f}%  CER={best_r['cer']:.2f}%")

    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, name=args.run_name, job_type="eval")
        tbl = wandb.Table(columns=["model", "wer", "cer", "n", "rank"])
        for rank, (name, r) in enumerate(ranked, 1):
            tbl.add_data(name, r["wer"], r["cer"], r["n"], rank)
            run.log({f"test/{name}/wer": r["wer"], f"test/{name}/cer": r["cer"]})
        run.log({"test/summary": tbl, "test/best_model": best_name, "test/best_wer": best_r["wer"]})
        run.finish()
        print(f"Logged to W&B project '{args.wandb_project}'")

    os.makedirs(args.output_dir, exist_ok=True)
    for name, r in results.items():
        safe = name.strip("/").replace("/", "_")
        out  = os.path.join(args.output_dir, f"{safe}_predictions.csv")
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows([["reference", "prediction"]] +
                                     list(zip(r["references"], r["predictions"])))
        print(f"Wrote predictions: {out}")


if __name__ == "__main__":
    main()
