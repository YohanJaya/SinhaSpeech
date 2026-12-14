# SinhaSpeech Project — Claude Instructions

## Data Cleaning Scripts

All data cleaning scripts must go into the `data-tools/` folder.

This includes:
- Corpus scanning scripts
- Correction/fix scripts
- Consistency checking scripts
- Quality analysis scripts
- Any script that reads, transforms, or audits the transcript/text data

Do not place data cleaning scripts in `model-development/`, `training/`, `analysis/`, or the project root.

## Folder Structure

```
SinhaSpeech/
├── data-tools/          ← ALL data cleaning scripts go here
├── SinSpeech_qa/        ← SinSpeech rule CSVs and scan/apply scripts
│   └── scan_results/    ← Output CSVs from dataset scans
├── analysis/
├── CatastrophicForgetting/
├── final-training-scripts/
├── model-development/
└── training/
```

## Fine-tuning

When working on fine-tuning tasks, refer to the `CLAUDE.md` file inside `final-training-scripts/` for specific instructions on training scripts, configurations, and workflows.

## Dataset

- Raw parquet files live in `~/Data/SinaSpeechData/` (train, validation, test)
- Do not modify the original parquet files without explicit instruction
- The same dataset is backed up on HuggingFace under the Yohan2003 / SinhaSpeech org
