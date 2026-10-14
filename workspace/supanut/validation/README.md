# Validation: the 3 methods with 5-fold cross-validation (Supanut)

Full-data check of the three methods on `dataset_v1`: every model is trained 5 times on 4 folds of
`train.csv` and scored on the 5th fold it never saw. **`test.csv` is not used here**; it is kept for
the final models.

## Files

| file | what it is |
|---|---|
| `cv_tools.py` | loads the data and the 5 folds, the 4 metrics, saves each model's results to `outputs/cv/` |
| `models_classical.py` | **Method 1**: SVM (RBF) and Random Forest on 52 MFCC statistics |
| `models_dtw.py` | **Method 2**: DTW + 1-nearest-neighbour with 30 templates per class (starter and two-stage) |
| `models_cnn.py` | **Method 3**: the DS-CNN architecture and its training loop |
| `01_classical_ml.ipynb` | trains SVM and Random Forest (5 folds), model details, confusion matrices |
| `02_dtw_knn.ipynb` | how DTW aligns two clips, 5 folds, templates vs memory |
| `03_cnn.ipynb` | layer-by-layer table, what the network sees, training curves of every fold |
| `04_report.ipynb` | the comparison: all metrics, charts, checks (source, leakage), summary |

## Metrics

**macro-F1** (headline), accuracy, macro precision, macro recall (= balanced accuracy), each reported
as mean ± std over the 5 folds. Also per-class F1 and confusion matrices, plus cost (model size in KB,
ms per clip on the CPU).

## How to run

Run `01`, `02` and `03` (any order), then `04`, which reads what they saved.
On a GPU laptop the first run takes about 45 minutes in total, mostly DTW and the CNN. After that,
results are loaded from `cache/` and a re-run takes a few minutes. `cache/` and `outputs/` are not in git.
Charts for slides are saved in `outputs/figures/`.
