## Results summary (copy for Canva)

| Model | Selected setting | CV macro-F1 (mean ± std) | Test macro-F1 | Test accuracy | Test macro P | Test macro R | Test set | ms/clip |
|---|---|---|---|---|---|---|---|---|
| CNN | tc_resnet/w24_d3_drop0.2_lr0.003_noaug | 0.912 ± 0.009 | 0.913 | 0.922 | 0.911 | 0.916 | 5,782 | 0.81 |
| SVM | C=30, γ=0.003 | 0.637 ± 0.007 | 0.640 | 0.677 | 0.628 | 0.668 | 5,782 | 1.08 |
| DTW + 1-NN† | 100 templates/class | 0.612 ± 0.011 | 0.569 | 0.577 | 0.619 | 0.588 | 2,012 | – |
| Random Forest | leaf=2, mf=0.4 | 0.547 ± 0.014 | 0.548 | 0.607 | 0.576 | 0.543 | 5,782 | 0.16 |

† DTW + 1-NN was evaluated on class-balanced subsets (CV: 20 clips/class per fold; test: 2,012 clips). The other models use the full folds and the full 5,782-clip test set. DTW's scores are not directly comparable.

Std = sample std (ddof 1) over the 5 folds of the selected setting.

### Where every number comes from

**CNN** (`results/cnn/`)
- cv_results (all 4 metrics, fit_time_s, n_eval): origin/workspace/supanut@e891191:workspace/supanut/cnn/<design>/results/runs/<config>/folds.csv
- cv_results.params: origin/workspace/supanut@e891191:workspace/supanut/cnn/<design>/results/runs/<config>/config.json
- cv_results.fit_time_s note: column `seconds` = training + predicting the validation fold, GPU (RTX 5060)
- selected setting: origin/workspace/supanut@e891191:workspace/supanut/cnn/final/final_config.json
- test_results (4 metrics, ms_per_clip, n_test): origin/workspace/supanut@e891191:workspace/supanut/cnn/final/tc_resnet/test_scores.csv
- test_results.ms_per_clip note: CPU, one clip at a time, log-mel already computed
- test_results.fit_time_s: not saved (final retrain time not recorded)
- test_results.predict_time_s: not saved
- test_predictions: origin/workspace/supanut@e891191:workspace/supanut/cnn/final/tc_resnet/test_predictions.csv
- test_results.size_kb: 124,606 params x 4 bytes (float32) / 1024; params from origin/workspace/supanut@e891191:workspace/supanut/cnn/final/comparison.csv (same value in test_scores.csv)
- excluded: final/prefer/ (picked for model size, not by the protocol)
- checks: selected = highest mean CV macro-F1 of all 24 configs; test metrics re-computed from predictions match
- cnn_designs.csv: origin/workspace/supanut@e891191:workspace/supanut/cnn/final/comparison.csv

**SVM** (`results/svm/`)
- cv_results.macro_f1 (every setting, every fold): origin/kla@90027ac:workspace/harris/classical_ml/team_report/svm_grid_5fold.csv
- cv_results accuracy/macro_precision/macro_recall: origin/kla@90027ac:workspace/harris/classical_ml/team_report/svm_tuned_nested_cv_folds.csv - only folds where the nested-CV outer fold used the same setting (identical macro-F1)
- cv_results 4-metric rows filled: C=30, γ=0.003 fold 0, C=30, γ=0.003 fold 1, C=30, γ=0.003 fold 2, C=30, γ=0.003 fold 3, C=100, γ=0.003 fold 4
- cv_results 4-metric rows EMPTY for the selected setting: C=30, γ=0.003 fold 4
- cv_results.fit_time_s: not saved
- cv_results.n_eval: origin/kla@90027ac:workspace/harris/classical_ml/team_report/svm_tuned_nested_cv_folds.csv
- test_results (4 metrics, ms_per_clip, n_test): origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv
- test_results.ms_per_clip note: batch predict on precomputed MFCC stats (evaluate.ms_per_clip, 200 clips)
- test_results.fit_time_s / predict_time_s: not saved
- test_results.size_kb: origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv column size_kb = len(pickle.dumps(model)) / 1024 (pickled scikit-learn pipeline, as reported)
- test_predictions: origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_predictions_svm_rf.csv (column `svm`)
- checks: selected = highest mean CV macro-F1 of the grid; test metrics re-computed from predictions match

**DTW + 1-NN** (`results/dtw/`)
- cv_results (4 metrics, n_eval): origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_cv_by_fold.csv (columns precision/recall = macro precision/recall)
- cv_results.eval_set: each validation fold reduced to a balanced subset of 20 clips/class (about 440 clips)
- cv_results.fit_time_s: not applicable (no training step), left empty
- test_results (4 metrics, n_test): origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_final_test.csv
- test_results.eval_set: small_subset(test, 100, seed=1) = 2,012 clips, NOT the full 5,782-clip test set
- test_results.ms_per_clip: not measured on test (CV timings are on one laptop core), left empty
- test_results.size_kb: 2,200 templates (n_templates in origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_final_test.csv) x 5,252 bytes (13 MFCC x 101 frames x 4 bytes float32) / 1024; equals memory_kb for 100/class in results_dtw_cv_by_fold.csv
- test_predictions: not saved - pending the full-test rerun (dtw_full_test.py)
- checks: selected = highest mean CV macro-F1 (100/class, the largest value tried)

**Random Forest** (`results/random_forest/`)
- cv_results.macro_f1 (every setting, every fold): origin/kla@90027ac:workspace/harris/classical_ml/team_report/rf_grid_5fold.csv
- cv_results accuracy/macro_precision/macro_recall: origin/kla@90027ac:workspace/harris/classical_ml/team_report/random_forest_tuned_nested_cv_folds.csv - only folds where the nested-CV outer fold used the same setting (identical macro-F1)
- cv_results 4-metric rows filled: leaf=2, mf=0.4 fold 0, leaf=2, mf=0.4 fold 1, leaf=2, mf=0.4 fold 3, leaf=2, mf=0.4 fold 4, leaf=2, mf=0.2 fold 2
- cv_results 4-metric rows EMPTY for the selected setting: leaf=2, mf=0.4 fold 2
- cv_results.fit_time_s: not saved
- cv_results.n_eval: origin/kla@90027ac:workspace/harris/classical_ml/team_report/random_forest_tuned_nested_cv_folds.csv
- test_results (4 metrics, ms_per_clip, n_test): origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv
- test_results.ms_per_clip note: batch predict on precomputed MFCC stats (evaluate.ms_per_clip, 200 clips)
- test_results.fit_time_s / predict_time_s: not saved
- test_results.size_kb: origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv column size_kb = len(pickle.dumps(model)) / 1024 (pickled scikit-learn pipeline, as reported)
- test_predictions: origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_predictions_svm_rf.csv (column `random_forest`)
- checks: selected = highest mean CV macro-F1 of the grid; test metrics re-computed from predictions match

Per-class F1 (chart 6) and confusion matrices (chart 5) are computed by plot_results.py from each `results/<model>/test_predictions.csv`.

### CNN designs (side table)

| Design | Config | CV macro-F1 | Test macro-F1 | Test acc. | Params | ms/clip |
|---|---|---|---|---|---|---|
| tc_resnet | w24_d3_drop0.2_lr0.003_noaug | 0.912 ± 0.009 | 0.913 | 0.922 | 124,606 | 0.81 |
| ds_cnn | w128_d4_drop0.2_lr0.003_noaug | 0.899 ± 0.005 | 0.906 | 0.916 | 77,206 | 1.87 |
| plain_cnn | w128_d3_drop0.2_lr0.003_noaug | 0.866 ± 0.009 | 0.878 | 0.889 | 299,670 | 2.17 |

Source: `results/cnn/cnn_designs.csv` = origin/workspace/supanut@e891191:workspace/supanut/cnn/final/comparison.csv

### Model size (chart 9)

| Model | Size (KB) | Test macro-F1 | Fits 512 KB? | Size source |
|---|---|---|---|---|
| CNN | 486.7 | 0.913 | yes | 124,606 params x 4 bytes (float32) / 1024; params from origin/workspace/supanut@e891191:workspace/supanut/cnn/final/comparison.csv (same value in test_scores.csv) |
| SVM | 9,143.5 | 0.640 | no | origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv column size_kb = len(pickle.dumps(model)) / 1024 (pickled scikit-learn pipeline, as reported) |
| DTW + 1-NN† | 11,283.6 | 0.569 | no | 2,200 templates (n_templates in origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_final_test.csv) x 5,252 bytes (13 MFCC x 101 frames x 4 bytes float32) / 1024; equals memory_kb for 100/class in results_dtw_cv_by_fold.csv |
| Random Forest | 555,546.5 | 0.548 | no | origin/kla@90027ac:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv column size_kb = len(pickle.dumps(model)) / 1024 (pickled scikit-learn pipeline, as reported) |
| CNN design TC-ResNet (hollow dot) | 486.7 | 0.913 | yes | 124,606 params × 4 bytes / 1024, `results/cnn/cnn_designs.csv` |
| CNN design DS-CNN (hollow dot) | 301.6 | 0.906 | yes | 77,206 params × 4 bytes / 1024, `results/cnn/cnn_designs.csv` |
| CNN design Plain CNN (hollow dot) | 1,170.6 | 0.878 | no | 299,670 params × 4 bytes / 1024, `results/cnn/cnn_designs.csv` |

KB = 1,024 bytes. Weights only (no activations, features or code).

### Per-class test F1 (chart 6)

| Class | CNN | SVM | Random Forest |
|---|---|---|---|
| move | 0.861 | 0.613 | 0.491 |
| pick | 0.905 | 0.669 | 0.620 |
| grab | 0.762 | 0.295 | 0.114 |
| blue box | 0.902 | 0.529 | 0.453 |
| green box | 0.910 | 0.648 | 0.492 |
| red box | 0.925 | 0.561 | 0.400 |
| black box | 0.925 | 0.552 | 0.484 |
| hand | 0.915 | 0.676 | 0.572 |
| station | 0.982 | 0.876 | 0.806 |
| base | 0.883 | 0.627 | 0.490 |
| forward | 0.936 | 0.739 | 0.652 |
| backward | 0.959 | 0.719 | 0.676 |
| left | 0.926 | 0.659 | 0.538 |
| right | 0.958 | 0.566 | 0.492 |
| place | 0.871 | 0.468 | 0.320 |
| drop | 0.889 | 0.461 | 0.360 |
| yes | 0.963 | 0.781 | 0.710 |
| no | 0.968 | 0.802 | 0.698 |
| home | 0.896 | 0.695 | 0.613 |
| stop | 0.963 | 0.723 | 0.674 |
| _unknown_ | 0.803 | 0.436 | 0.415 |
| _silence_ | 0.990 | 0.986 | 0.980 |
