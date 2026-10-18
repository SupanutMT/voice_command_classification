# Paphada's workspace

**Who:** Paphada
**What I'm trying:**
- Baselines: SVM and Random Forest on MFCC statistics (done, one default setting each)
- DTW + 1-NN: template sweep (10 / 30 / 100 per class) with 5-fold CV, then final test of the chosen setting (done)
- DS-CNN on log-mel spectrograms (quick run done, full 5-fold run still to do)
- Next: per-setting 5-fold CV + final test for SVM and Random Forest (tune SVM `C` and `gamma`), and run the CNN on all 5 folds

## Folders

| folder | what |
|---|---|
| `00_quickstart.ipynb` | start here: find the data, listen to clips, see spectrograms |
| `eda/` | exploring the data (charts for the *Data & Preprocessing* slides) |
| `classical_ml/` | SVM / Random Forest on MFCC statistics |
| `dtw_knn/` | DTW + nearest neighbour with templates (cells A–D at the bottom of `starter.ipynb` run the 10/30/100 sweep and the final test) |
| `cnn/` | small DS-CNN on log-mel spectrograms (PyTorch) |
| `imported_dataset/` | unzip `dataset_v1.zip` here (not uploaded to GitHub) |

Each `starter.ipynb` runs end to end in a few minutes in `QUICK` mode. Copy it
(e.g. `svm_tuning.ipynb`) before changing a lot, so the starter keeps working.
Results go to `outputs/` and feature caches to `cache/` inside each folder; both are
ignored by git. Clear notebook outputs before you commit.

## Results so far
| date | notebook | model | folds | macro-F1 | notes |
|---|---|---|---|---|---|
| 13 Oct | classical_ml/starter | SVM (RBF) | 5 | 0.623 ± 0.014 | full data, accuracy 0.661 ± 0.005, 4.3 ms/clip |
| 13 Oct | classical_ml/starter | Random Forest | 5 | 0.520 ± 0.012 | full data, accuracy 0.595 ± 0.009, 0.8 ms/clip |
| 13 Oct | dtw_knn/starter | DTW + 1-NN, 10/class | 5 | 0.443 ± 0.028 | earlier run, 20 test clips/class per fold, precision 0.488, recall 0.451, about 116 ms/clip |
| 17 Oct | dtw_knn/starter (cells A–D) | DTW + 1-NN, 10/class | 5 | 0.459 ± 0.023 | 20 test clips/class per fold, accuracy 0.460, memory 1,128 KB, about 153 ms/clip |
| 17 Oct | dtw_knn/starter (cells A–D) | DTW + 1-NN, 30/class | 5 | 0.528 ± 0.011 | same, accuracy 0.534, memory 3,385 KB, about 548 ms/clip |
| 17 Oct | dtw_knn/starter (cells A–D) | DTW + 1-NN, 100/class | 5 | 0.612 ± 0.011 | same, accuracy 0.621, memory 11,266 KB, about 1,517 ms/clip, chosen setting (best macro-F1) |
| 18 Oct | dtw_knn/starter (cells A–D) | DTW + 1-NN, 100/class | final test | 0.569 | test set used once, 2,012 clips (up to 100 per class), accuracy 0.577, precision 0.619, recall 0.588, 2,200 templates = 11,284 KB |
| 13 Oct | cnn/starter | DS-CNN | 1 (fold 0) | 0.721 | quick run, 150 clips/class, 20 epochs, not final |

Note: DTW cross-validation uses a balanced subset of each validation fold (20 clips per class),
because DTW is slow. SVM / RF rows use the full folds. The DTW final test uses a balanced subset
of the test set (up to 100 clips per class, 2,012 clips). Seeds are fixed, so results repeat exactly.
Timings (ms/clip) are on one CPU core of my laptop.
Result files for DTW (small, committed): `dtw_knn/results_dtw_cv_by_fold.csv`,
`dtw_knn/results_dtw_cv_summary.csv`, `dtw_knn/results_dtw_final_test.csv`.