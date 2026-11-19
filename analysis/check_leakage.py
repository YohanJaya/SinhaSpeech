"""
Data leakage check for run15.

Reads the parquets produced by load_datasets.py and checks:
  1. Exact text match  : LibriSpeech train-10k  vs  LibriSpeech test-clean
  2. Near text match   : Jaccard word overlap >= 0.8
  3. Speaker overlap   : same speaker_id in train and test
  4. Chapter overlap   : same chapter_id (same book passage, different sentence)
  5. v6 train vs v6 test cross-check (sanity — should always be clean)

Usage:
    python3 check_leakage.py --data-dir ./datasets --out leakage_report.json
"""

import argparse
import json
import re
import unicodedata

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm


def normalise(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_set(text: str) -> frozenset:
    return frozenset(normalise(text).split())


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load(path: str, cols) -> pd.DataFrame:
    return pq.read_table(path, columns=cols).to_pandas()


def text_overlap(train_texts, test_texts, label: str, threshold=0.8):
    train_norm = {normalise(t): t for t in train_texts}
    train_word_sets = [(word_set(t), t) for t in train_texts]

    exact, near = [], []
    for test_t in tqdm(test_texts, desc=label):
        nt = normalise(test_t)
        if nt in train_norm:
            exact.append({"test": test_t, "train": train_norm[nt]})
            continue
        ws = word_set(test_t)
        best_j, best_train = 0.0, ""
        for tws, tt in train_word_sets:
            j = jaccard(ws, tws)
            if j > best_j:
                best_j, best_train = j, tt
        if best_j >= threshold:
            near.append({"test": test_t, "train": best_train, "jaccard": round(best_j, 3)})

    return exact, near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./datasets")
    ap.add_argument("--out", default="leakage_report.json")
    args = ap.parse_args()

    import os
    d = args.data_dir

    libri_train = load(f"{d}/librispeech_train10k.parquet", ["text", "speaker_id", "chapter_id"])
    libri_test  = load(f"{d}/librispeech_test.parquet",     ["text", "speaker_id", "chapter_id"])
    v6_train    = load(f"{d}/v6_train.parquet",             ["text"])
    v6_test     = load(f"{d}/v6_test.parquet",              ["text"])

    print(f"\nLoaded:")
    print(f"  LibriSpeech train-10k : {len(libri_train)} rows")
    print(f"  LibriSpeech test-clean: {len(libri_test)} rows")
    print(f"  v6 train              : {len(v6_train)} rows")
    print(f"  v6 test               : {len(v6_test)} rows")

    report = {}

    # --- 1 & 2: LibriSpeech train vs test text ---
    print("\n[1/2] LibriSpeech train-10k vs test-clean text …")
    exact, near = text_overlap(
        libri_train["text"].tolist(),
        libri_test["text"].tolist(),
        "libri train→test"
    )
    report["libri_train_vs_test"] = {
        "exact_matches": len(exact),
        "near_matches":  len(near),
        "exact_examples": exact[:10],
        "near_examples":  near[:10],
    }

    # --- 3: Speaker overlap ---
    print("\n[3] Speaker overlap …")
    train_spk = set(libri_train["speaker_id"].tolist())
    test_spk  = set(libri_test["speaker_id"].tolist())
    spk_overlap = sorted(train_spk & test_spk)
    report["speaker_overlap"] = {
        "count": len(spk_overlap),
        "ids":   spk_overlap[:20],
    }

    # --- 4: Chapter overlap ---
    print("\n[4] Chapter overlap …")
    train_chap = set(libri_train["chapter_id"].tolist())
    test_chap  = set(libri_test["chapter_id"].tolist())
    chap_overlap = sorted(train_chap & test_chap)
    report["chapter_overlap"] = {
        "count": len(chap_overlap),
        "ids":   chap_overlap[:20],
    }

    # --- 5: v6 train vs v6 test sanity check ---
    print("\n[5] v6 train vs v6 test text (sanity) …")
    exact_v6, near_v6 = text_overlap(
        v6_train["text"].tolist(),
        v6_test["text"].tolist(),
        "v6 train→test"
    )
    report["v6_train_vs_test"] = {
        "exact_matches": len(exact_v6),
        "near_matches":  len(near_v6),
        "exact_examples": exact_v6[:10],
    }

    # --- Print verdict ---
    print("\n" + "=" * 60)
    print("LEAKAGE VERDICT")
    print("=" * 60)
    clean = True

    lt = report["libri_train_vs_test"]
    if lt["exact_matches"] or lt["near_matches"]:
        print(f"  WARN  LibriSpeech text: {lt['exact_matches']} exact, {lt['near_matches']} near-duplicates")
        clean = False
    else:
        print("  OK    LibriSpeech text: no overlap")

    so = report["speaker_overlap"]
    if so["count"]:
        print(f"  WARN  Speaker overlap : {so['count']} shared speaker IDs → {so['ids'][:5]}")
        clean = False
    else:
        print("  OK    Speaker overlap : none")

    co = report["chapter_overlap"]
    if co["count"]:
        print(f"  WARN  Chapter overlap : {co['count']} shared chapter IDs (same book passage)")
        clean = False
    else:
        print("  OK    Chapter overlap : none")

    v6 = report["v6_train_vs_test"]
    if v6["exact_matches"] or v6["near_matches"]:
        print(f"  WARN  v6 train/test   : {v6['exact_matches']} exact, {v6['near_matches']} near")
        clean = False
    else:
        print("  OK    v6 train/test   : clean")

    print()
    print("  OVERALL:", "CLEAN — no leakage found" if clean else "POTENTIAL LEAKAGE — review warnings above")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nFull report → {args.out}")


if __name__ == "__main__":
    main()
