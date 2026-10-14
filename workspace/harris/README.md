# Harris's workspace

**Who:** Harris
**What I'm trying:**
- SVM: tune `C` and `gamma` with nested CV (grid search inside the 4 training folds, grouped by speaker)
- Random Forest and DTW + 1-NN on all 5 folds, as a cross-check of the team numbers
- EDA: link the data (class size, source, loudness, similar words) to the model mistakes

## Folders

| folder | what |
|---|---|
| `00_quickstart.ipynb` | start here: find the data, listen to clips, see spectrograms |
| `eda/` | exploring the data (charts for the *Data & Preprocessing* slides) |
| `classical_ml/` | SVM / Random Forest on MFCC statistics |
| `dtw_knn/` | DTW + nearest neighbour with templates |
| `cnn/` | small DS-CNN on log-mel spectrograms (PyTorch) |
| `imported_dataset/` | unzip `dataset_v1.zip` here (not uploaded to GitHub) |

Each `starter.ipynb` runs end to end in a few minutes in `QUICK` mode. Copy it
(e.g. `svm_tuning.ipynb`) before changing a lot, so the starter keeps working.
Results go to `outputs/` and feature caches to `cache/` inside each folder; both are
ignored by git. Clear notebook outputs before you commit.

## Results so far

| date | notebook | model | folds | macro-F1 | notes |
|---|---|---|---|---|---|
| 2026-10-14 | `classical_ml/svm_tuning.ipynb` | SVM tuned (C=30, gamma=0.003) | 5 | **0.636 ± 0.008** | nested CV; acc 0.670; 7.2 MB; 0.9 ms/clip |
| 2026-10-14 | `classical_ml/svm_tuning.ipynb` | SVM baseline (C=10, gamma=scale) | 5 | 0.623 ± 0.014 | same as starter; acc 0.661 |
| 2026-10-14 | `classical_ml/random_forest.ipynb` | Random Forest, 300 trees | 5 | 0.515 ± 0.014 | acc 0.593; 764 MB; 0.1 ms/clip |
| 2026-10-14 | `dtw_knn/dtw_5fold.ipynb` | DTW + 1-NN, 30 templates/class | 5 | 0.479 ± 0.019 | acc 0.487; 3.4 MB; 103 ms/clip |

All on all 23,193 train clips with the fixed folds; `test.csv` not used.

Tuned SVM, all 4 team metrics (mean ± std over 5 folds): accuracy 0.670 ± 0.009, macro precision
0.629 ± 0.008, macro recall 0.661 ± 0.018, macro-F1 0.636 ± 0.008.

**For the team report:** `classical_ml/team_report/` holds the tuned SVM in the format of
`supanut/validation/cv_tools.py` (`svm_tuned_nested_cv_folds/oof/cost.csv`). Copy the three files into
`workspace/supanut/validation/outputs/cv/` and `04_report.ipynb` includes it.
Comparison charts: `compare_methods.ipynb`.

## EDA findings (`eda/findings.ipynb`)

- **Class size explains part of the score:** `grab` (126 clips) is the worst class for every model, but `_unknown_`, `drop` and `place` are hard for another reason: they sound like other words.
- **`place` ↔ `base` is the worst pair:** same vowel and "s" ending; the tuned SVM confuses them 15–18%, DTW calls 36% of `place` clips `base`.
- **`_silence_` is about 7 dB quieter than words:** SVM / RF find 99% of it, DTW only 13%, because per-clip normalisation removes loudness.
- **59% of `_unknown_` clips are called a command by the SVM:** words with the same vowel, e.g. "wow" → `no`, "house" → `stop`, "follow" → `forward`.
- **Source matters for `_unknown_`, barely for commands:** `_unknown_` from MSWC is found 45% vs 20% from Speech Commands (SVM); `left`, `right`, `yes` score about the same from both sources.
