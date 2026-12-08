# P3 - Baseline models (Simple CNN vs HOG + SVM)

This folder contains the P3 baseline deliverables. P3 uses the existing
`data/splits.csv` only; the original Kaggle test set is never used.

## Handoff package

The clean handoff archive contains the P3 source, reports, models, tests,
`data/splits.csv`, and the small label CSVs. It intentionally excludes
`.venv/`, `venv/`, `__pycache__/`, `.pytest_cache/`, and `data/raw/test/`
(the original Kaggle test set, which must not be used).

The 6,499 images referenced by `data/splits.csv` live in `data/raw/train/`.
They are not included in this lightweight archive because of their size; use
the team's shared dataset (or request the separate data archive) and keep the
same folder layout.

## Environment

Create a fresh Python 3.12 virtual environment (do not reuse a `.venv` from
another machine):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-p3.txt
```

## Commands

Train the HOG + SVM baseline (HOG 128x128, StandardScaler, TruncatedSVD-256,
LinearSVC with C selected on validation macro-F1):

```powershell
.venv\Scripts\python.exe -m src.baselines.classical --workers 6 --seed 42
```

Train the Simple CNN baseline (96x96 input, 20 epochs, AdamW, cosine LR,
label smoothing, early stopping):

```powershell
.venv\Scripts\python.exe -m src.models.simple_cnn --epochs 20 --img-size 96 --batch-size 64 --workers 2 --patience 6 --seed 42
```

Build the final comparison, error analysis, and chart:

```powershell
.venv\Scripts\python.exe -m src.evaluation.compare_baselines
```

## Test metrics

| Model | Accuracy | Macro-F1 | Top-3 accuracy |
|---|---:|---:|---:|
| Simple CNN (scratch) | 0.7869 | 0.7864 | 0.9293 |
| HOG + SVM | 0.2633 | 0.2387 | 0.4068 |

## Outputs

- `reports/baseline_metrics.json` - combined metrics for both models
- `reports/baseline_comparison.md` - comparison table
- `reports/baseline_error_analysis.md` - confused pairs and weakest classes
- `reports/figures/baseline_comparison.png` - metric chart
- `reports/figures/confusion_matrix_<model>.png` and `..._normalized.png`
- `reports/confusion_matrix_<model>.npz` - raw matrix plus class names
- `models/simple_cnn_best.pt` - best CNN checkpoint (epoch 20)
- `models/hog_svm.joblib` - SVM bundle (scaler, SVD, class names, best C)

## Notes

- All images used by `data/splits.csv` are under `data/raw/train/`.
- `data/raw/test/` is the original Kaggle test set; it is not used anywhere.
- Test split: 976 images; validation split: 974 images; train split: 4,549 images.
- HOG + SVM best `C = 0.01`.
- The classical pipeline is intentionally simple: no SIFT, no augmentation.
- Confusion matrices are computed on the held-out split from `data/splits.csv`,
  not on the original Kaggle test set.
