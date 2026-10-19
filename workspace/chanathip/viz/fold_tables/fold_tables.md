# Where the numbers come from: 5-fold CV of every setting, then one final test

Six models: the 3 CNN designs (TC-ResNet, DS-CNN, Plain CNN), SVM, Random Forest, DTW + 1-NN.

**Stage A, selection.** Every setting is trained and scored 5 times (5-fold CV, the team's fixed speaker-grouped folds). Its CV score is the mean of the 5 fold scores. Within each model, the setting with the highest mean CV macro-F1 wins.

**Stage B, final test.** The winning setting is retrained on all of train.csv and scored once on test.csv.

Std = sample standard deviation (n − 1) over the 5 folds. All values rounded to 3 decimals.

## TC-ResNet (CNN)

Selected setting: **w24 d3 lr0.003** (highest mean CV macro-F1 of 8 settings).

### Stage A: all 8 settings, 5 fold macro-F1 scores, mean, std (ranked by mean)

| Rank | Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| 1 | w24 d3 lr0.003 (selected) | 0.926 | 0.906 | 0.907 | 0.915 | 0.909 | 0.912 | 0.009 |
| 2 | w16 d3 lr0.003 | 0.915 | 0.893 | 0.900 | 0.908 | 0.903 | 0.904 | 0.008 |
| 3 | w16 d2 lr0.003 | 0.903 | 0.880 | 0.897 | 0.890 | 0.902 | 0.894 | 0.009 |
| 4 | w12 d3 lr0.003 | 0.908 | 0.882 | 0.882 | 0.895 | 0.905 | 0.894 | 0.012 |
| 5 | w24 d3 lr0.003 +aug | 0.887 | 0.879 | 0.879 | 0.886 | 0.896 | 0.885 | 0.007 |
| 6 | w24 d3 lr0.001 +aug | 0.882 | 0.870 | 0.875 | 0.874 | 0.895 | 0.879 | 0.010 |
| 7 | w24 d3 lr0.01 +aug | 0.894 | 0.867 | 0.877 | 0.876 | 0.880 | 0.879 | 0.010 |
| 8 | w24 d3 lr0.003 dropout0.4 +aug | 0.884 | 0.864 | 0.867 | 0.875 | 0.885 | 0.875 | 0.010 |

Winner − runner-up: 0.009 macro-F1. Sources: origin/workspace/supanut@e891191:workspace/supanut/cnn/tc_resnet/results/runs/<config>/folds.csv.

### All 8 settings: mean ± std of every metric over the 5 folds (same ranking)

| Rank | Setting | Macro-F1 mean | Macro-F1 std | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std |
|---|---|---|---|---|---|---|---|---|---|
| 1 | w24 d3 lr0.003 (selected) | 0.912 | 0.009 | 0.919 | 0.007 | 0.912 | 0.008 | 0.914 | 0.010 |
| 2 | w16 d3 lr0.003 | 0.904 | 0.008 | 0.913 | 0.006 | 0.901 | 0.009 | 0.909 | 0.010 |
| 3 | w16 d2 lr0.003 | 0.894 | 0.009 | 0.900 | 0.007 | 0.885 | 0.012 | 0.909 | 0.007 |
| 4 | w12 d3 lr0.003 | 0.894 | 0.012 | 0.903 | 0.007 | 0.889 | 0.014 | 0.902 | 0.010 |
| 5 | w24 d3 lr0.003 +aug | 0.885 | 0.007 | 0.897 | 0.006 | 0.873 | 0.007 | 0.911 | 0.007 |
| 6 | w24 d3 lr0.001 +aug | 0.879 | 0.010 | 0.891 | 0.007 | 0.867 | 0.009 | 0.907 | 0.006 |
| 7 | w24 d3 lr0.01 +aug | 0.879 | 0.010 | 0.892 | 0.008 | 0.867 | 0.010 | 0.904 | 0.008 |
| 8 | w24 d3 lr0.003 dropout0.4 +aug | 0.875 | 0.010 | 0.888 | 0.008 | 0.863 | 0.009 | 0.901 | 0.010 |

### Selected setting: all 4 metrics per fold, then the final test (Stage B)

| Row | Macro-F1 | Accuracy | Macro precision | Macro recall | Clips scored |
|---|---|---|---|---|---|
| Fold 0 | 0.926 | 0.931 | 0.925 | 0.929 | 4592 |
| Fold 1 | 0.906 | 0.915 | 0.903 | 0.909 | 4613 |
| Fold 2 | 0.907 | 0.917 | 0.908 | 0.907 | 4637 |
| Fold 3 | 0.915 | 0.918 | 0.911 | 0.920 | 4640 |
| Fold 4 | 0.909 | 0.915 | 0.912 | 0.906 | 4711 |
| Mean | 0.912 | 0.919 | 0.912 | 0.914 |  |
| Std | 0.009 | 0.007 | 0.008 | 0.010 |  |
| Test (once) | 0.913 | 0.922 | 0.911 | 0.916 | 5782 |

Sources: folds from origin/workspace/supanut@e891191:workspace/supanut/cnn/tc_resnet/results/runs/<config>/folds.csv. Test row from origin/workspace/supanut@e891191:workspace/supanut/cnn/final/tc_resnet/test_scores.csv (re-computed from test_predictions.csv: match).
Check: fold mean macro-F1 0.9125 = reported CV mean 0.9125 (workspace/supanut/cnn/tc_resnet/results/summary.csv @ e891191).

## DS-CNN (CNN)

Selected setting: **w128 d4 lr0.003** (highest mean CV macro-F1 of 8 settings).

### Stage A: all 8 settings, 5 fold macro-F1 scores, mean, std (ranked by mean)

| Rank | Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| 1 | w128 d4 lr0.003 (selected) | 0.905 | 0.895 | 0.893 | 0.903 | 0.900 | 0.899 | 0.005 |
| 2 | w128 d4 lr0.01 +aug | 0.892 | 0.873 | 0.877 | 0.882 | 0.882 | 0.881 | 0.007 |
| 3 | w128 d4 lr0.003 +aug | 0.869 | 0.857 | 0.860 | 0.872 | 0.878 | 0.867 | 0.009 |
| 4 | w64 d4 lr0.003 | 0.873 | 0.853 | 0.858 | 0.871 | 0.869 | 0.865 | 0.009 |
| 5 | w128 d4 lr0.003 dropout0.4 +aug | 0.861 | 0.844 | 0.845 | 0.841 | 0.854 | 0.849 | 0.008 |
| 6 | w128 d4 lr0.001 +aug | 0.821 | 0.802 | 0.810 | 0.823 | 0.824 | 0.816 | 0.010 |
| 7 | w32 d4 lr0.003 | 0.794 | 0.783 | 0.769 | 0.779 | 0.763 | 0.778 | 0.012 |
| 8 | w64 d2 lr0.003 | 0.758 | 0.746 | 0.730 | 0.760 | 0.755 | 0.750 | 0.012 |

Winner − runner-up: 0.018 macro-F1. Sources: origin/workspace/supanut@e891191:workspace/supanut/cnn/ds_cnn/results/runs/<config>/folds.csv.

### All 8 settings: mean ± std of every metric over the 5 folds (same ranking)

| Rank | Setting | Macro-F1 mean | Macro-F1 std | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std |
|---|---|---|---|---|---|---|---|---|---|
| 1 | w128 d4 lr0.003 (selected) | 0.899 | 0.005 | 0.907 | 0.003 | 0.898 | 0.005 | 0.904 | 0.007 |
| 2 | w128 d4 lr0.01 +aug | 0.881 | 0.007 | 0.893 | 0.007 | 0.866 | 0.008 | 0.905 | 0.007 |
| 3 | w128 d4 lr0.003 +aug | 0.867 | 0.009 | 0.881 | 0.005 | 0.851 | 0.009 | 0.896 | 0.011 |
| 4 | w64 d4 lr0.003 | 0.865 | 0.009 | 0.875 | 0.007 | 0.855 | 0.008 | 0.881 | 0.012 |
| 5 | w128 d4 lr0.003 dropout0.4 +aug | 0.849 | 0.008 | 0.865 | 0.007 | 0.830 | 0.010 | 0.880 | 0.007 |
| 6 | w128 d4 lr0.001 +aug | 0.816 | 0.010 | 0.841 | 0.006 | 0.799 | 0.010 | 0.855 | 0.012 |
| 7 | w32 d4 lr0.003 | 0.778 | 0.012 | 0.798 | 0.014 | 0.761 | 0.011 | 0.816 | 0.014 |
| 8 | w64 d2 lr0.003 | 0.750 | 0.012 | 0.775 | 0.008 | 0.731 | 0.012 | 0.795 | 0.014 |

### Selected setting: all 4 metrics per fold, then the final test (Stage B)

| Row | Macro-F1 | Accuracy | Macro precision | Macro recall | Clips scored |
|---|---|---|---|---|---|
| Fold 0 | 0.905 | 0.912 | 0.900 | 0.911 | 4592 |
| Fold 1 | 0.895 | 0.906 | 0.890 | 0.903 | 4613 |
| Fold 2 | 0.893 | 0.905 | 0.898 | 0.895 | 4637 |
| Fold 3 | 0.903 | 0.906 | 0.896 | 0.911 | 4640 |
| Fold 4 | 0.900 | 0.905 | 0.904 | 0.898 | 4711 |
| Mean | 0.899 | 0.907 | 0.898 | 0.904 |  |
| Std | 0.005 | 0.003 | 0.005 | 0.007 |  |
| Test (once) | 0.906 | 0.916 | 0.906 | 0.908 | 5782 |

Sources: folds from origin/workspace/supanut@e891191:workspace/supanut/cnn/ds_cnn/results/runs/<config>/folds.csv. Test row from origin/workspace/supanut@e891191:workspace/supanut/cnn/final/ds_cnn/test_scores.csv (re-computed from test_predictions.csv: match).
Check: fold mean macro-F1 0.8990 = reported CV mean 0.8990 (workspace/supanut/cnn/ds_cnn/results/summary.csv @ e891191).

## Plain CNN (CNN)

Selected setting: **w128 d3 lr0.003** (highest mean CV macro-F1 of 8 settings).

### Stage A: all 8 settings, 5 fold macro-F1 scores, mean, std (ranked by mean)

| Rank | Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| 1 | w128 d3 lr0.003 (selected) | 0.878 | 0.856 | 0.858 | 0.864 | 0.872 | 0.866 | 0.009 |
| 2 | w64 d3 lr0.003 | 0.830 | 0.808 | 0.808 | 0.824 | 0.819 | 0.818 | 0.010 |
| 3 | w128 d3 lr0.01 +aug | 0.828 | 0.806 | 0.806 | 0.820 | 0.821 | 0.816 | 0.010 |
| 4 | w128 d3 lr0.003 +aug | 0.765 | 0.755 | 0.771 | 0.756 | 0.762 | 0.762 | 0.007 |
| 5 | w128 d3 lr0.003 dropout0.4 +aug | 0.739 | 0.717 | 0.733 | 0.719 | 0.733 | 0.728 | 0.010 |
| 6 | w32 d3 lr0.003 | 0.739 | 0.723 | 0.721 | 0.738 | 0.718 | 0.728 | 0.010 |
| 7 | w128 d3 lr0.001 +aug | 0.674 | 0.646 | 0.652 | 0.650 | 0.658 | 0.656 | 0.011 |
| 8 | w64 d2 lr0.003 | 0.513 | 0.478 | 0.497 | 0.501 | 0.490 | 0.496 | 0.013 |

Winner − runner-up: 0.048 macro-F1. Sources: origin/workspace/supanut@e891191:workspace/supanut/cnn/plain_cnn/results/runs/<config>/folds.csv.

### All 8 settings: mean ± std of every metric over the 5 folds (same ranking)

| Rank | Setting | Macro-F1 mean | Macro-F1 std | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std |
|---|---|---|---|---|---|---|---|---|---|
| 1 | w128 d3 lr0.003 (selected) | 0.866 | 0.009 | 0.875 | 0.007 | 0.855 | 0.009 | 0.882 | 0.010 |
| 2 | w64 d3 lr0.003 | 0.818 | 0.010 | 0.834 | 0.007 | 0.801 | 0.009 | 0.847 | 0.010 |
| 3 | w128 d3 lr0.01 +aug | 0.816 | 0.010 | 0.842 | 0.007 | 0.794 | 0.011 | 0.859 | 0.011 |
| 4 | w128 d3 lr0.003 +aug | 0.762 | 0.007 | 0.798 | 0.009 | 0.739 | 0.007 | 0.816 | 0.007 |
| 5 | w128 d3 lr0.003 dropout0.4 +aug | 0.728 | 0.010 | 0.772 | 0.009 | 0.706 | 0.008 | 0.787 | 0.012 |
| 6 | w32 d3 lr0.003 | 0.728 | 0.010 | 0.754 | 0.009 | 0.709 | 0.010 | 0.773 | 0.012 |
| 7 | w128 d3 lr0.001 +aug | 0.656 | 0.011 | 0.707 | 0.012 | 0.642 | 0.011 | 0.719 | 0.011 |
| 8 | w64 d2 lr0.003 | 0.496 | 0.013 | 0.536 | 0.016 | 0.491 | 0.012 | 0.558 | 0.012 |

### Selected setting: all 4 metrics per fold, then the final test (Stage B)

| Row | Macro-F1 | Accuracy | Macro precision | Macro recall | Clips scored |
|---|---|---|---|---|---|
| Fold 0 | 0.878 | 0.887 | 0.866 | 0.896 | 4592 |
| Fold 1 | 0.856 | 0.876 | 0.847 | 0.872 | 4613 |
| Fold 2 | 0.858 | 0.874 | 0.848 | 0.875 | 4637 |
| Fold 3 | 0.864 | 0.867 | 0.850 | 0.884 | 4640 |
| Fold 4 | 0.872 | 0.872 | 0.863 | 0.886 | 4711 |
| Mean | 0.866 | 0.875 | 0.855 | 0.882 |  |
| Std | 0.009 | 0.007 | 0.009 | 0.010 |  |
| Test (once) | 0.878 | 0.889 | 0.870 | 0.890 | 5782 |

Sources: folds from origin/workspace/supanut@e891191:workspace/supanut/cnn/plain_cnn/results/runs/<config>/folds.csv. Test row from origin/workspace/supanut@e891191:workspace/supanut/cnn/final/plain_cnn/test_scores.csv (re-computed from test_predictions.csv: match).
Check: fold mean macro-F1 0.8658 = reported CV mean 0.8658 (workspace/supanut/cnn/plain_cnn/results/summary.csv @ e891191).

## SVM

Selected setting: **C=30, γ=0.003** (highest mean CV macro-F1 of 25 settings).

### Stage A: all 25 settings, 5 fold macro-F1 scores, mean, std (ranked by mean)

| Rank | Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| 1 | C=30, γ=0.003 (selected) | 0.644 | 0.637 | 0.626 | 0.642 | 0.638 | 0.637 | 0.007 |
| 2 | C=100, γ=0.001 | 0.636 | 0.633 | 0.630 | 0.634 | 0.630 | 0.633 | 0.003 |
| 3 | C=300, γ=0.001 | 0.639 | 0.634 | 0.621 | 0.634 | 0.631 | 0.632 | 0.007 |
| 4 | C=10, γ=0.01 | 0.639 | 0.627 | 0.618 | 0.643 | 0.628 | 0.631 | 0.010 |
| 5 | C=100, γ=0.003 | 0.633 | 0.624 | 0.619 | 0.638 | 0.629 | 0.629 | 0.007 |
| 6 | C=3, γ=0.01 | 0.634 | 0.620 | 0.626 | 0.633 | 0.628 | 0.628 | 0.006 |
| 7 | C=10, γ=0.003 | 0.632 | 0.625 | 0.623 | 0.630 | 0.629 | 0.628 | 0.004 |
| 8 | C=30, γ=0.01 | 0.627 | 0.631 | 0.607 | 0.641 | 0.631 | 0.628 | 0.013 |
| 9 | C=300, γ=0.0003 | 0.625 | 0.619 | 0.614 | 0.635 | 0.624 | 0.623 | 0.008 |
| 10 | C=30, γ=0.001 | 0.626 | 0.615 | 0.624 | 0.629 | 0.620 | 0.623 | 0.005 |
| 11 | C=300, γ=0.003 | 0.622 | 0.617 | 0.607 | 0.633 | 0.623 | 0.620 | 0.009 |
| 12 | C=100, γ=0.01 | 0.619 | 0.615 | 0.596 | 0.629 | 0.624 | 0.616 | 0.013 |
| 13 | C=100, γ=0.0003 | 0.614 | 0.606 | 0.612 | 0.626 | 0.617 | 0.615 | 0.007 |
| 14 | C=3, γ=0.03 | 0.612 | 0.608 | 0.599 | 0.625 | 0.620 | 0.613 | 0.010 |
| 15 | C=300, γ=0.01 | 0.607 | 0.608 | 0.593 | 0.622 | 0.613 | 0.609 | 0.010 |
| 16 | C=10, γ=0.03 | 0.614 | 0.601 | 0.587 | 0.623 | 0.612 | 0.607 | 0.014 |
| 17 | C=3, γ=0.003 | 0.607 | 0.597 | 0.605 | 0.615 | 0.606 | 0.606 | 0.006 |
| 18 | C=10, γ=0.001 | 0.607 | 0.598 | 0.604 | 0.615 | 0.603 | 0.605 | 0.006 |
| 19 | C=30, γ=0.03 | 0.606 | 0.596 | 0.584 | 0.612 | 0.612 | 0.602 | 0.012 |
| 20 | C=100, γ=0.03 | 0.606 | 0.593 | 0.585 | 0.611 | 0.608 | 0.600 | 0.011 |
| 21 | C=300, γ=0.03 | 0.606 | 0.592 | 0.585 | 0.610 | 0.607 | 0.600 | 0.011 |
| 22 | C=30, γ=0.0003 | 0.596 | 0.593 | 0.600 | 0.609 | 0.597 | 0.599 | 0.006 |
| 23 | C=3, γ=0.001 | 0.567 | 0.557 | 0.570 | 0.588 | 0.579 | 0.572 | 0.012 |
| 24 | C=10, γ=0.0003 | 0.568 | 0.558 | 0.571 | 0.587 | 0.574 | 0.571 | 0.011 |
| 25 | C=3, γ=0.0003 | 0.527 | 0.513 | 0.516 | 0.542 | 0.527 | 0.525 | 0.012 |

Winner − runner-up: 0.005 macro-F1. Sources: origin/kla@a82841c:workspace/harris/classical_ml/team_report/svm_grid_5fold_all_metrics_per_fold.csv (macro-F1 checked equal to svm_grid_5fold.csv).

### All 25 settings: mean ± std of every metric over the 5 folds (same ranking)

| Rank | Setting | Macro-F1 mean | Macro-F1 std | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std |
|---|---|---|---|---|---|---|---|---|---|
| 1 | C=30, γ=0.003 (selected) | 0.637 | 0.007 | 0.671 | 0.007 | 0.629 | 0.008 | 0.665 | 0.011 |
| 2 | C=100, γ=0.001 | 0.633 | 0.003 | 0.666 | 0.007 | 0.623 | 0.003 | 0.666 | 0.009 |
| 3 | C=300, γ=0.001 | 0.632 | 0.007 | 0.668 | 0.010 | 0.624 | 0.007 | 0.656 | 0.010 |
| 4 | C=10, γ=0.01 | 0.631 | 0.010 | 0.668 | 0.008 | 0.628 | 0.008 | 0.646 | 0.013 |
| 5 | C=100, γ=0.003 | 0.629 | 0.007 | 0.667 | 0.006 | 0.626 | 0.007 | 0.643 | 0.010 |
| 6 | C=3, γ=0.01 | 0.628 | 0.006 | 0.662 | 0.008 | 0.619 | 0.005 | 0.658 | 0.009 |
| 7 | C=10, γ=0.003 | 0.628 | 0.004 | 0.660 | 0.006 | 0.617 | 0.005 | 0.667 | 0.008 |
| 8 | C=30, γ=0.01 | 0.628 | 0.013 | 0.666 | 0.006 | 0.633 | 0.011 | 0.630 | 0.014 |
| 9 | C=300, γ=0.0003 | 0.623 | 0.008 | 0.655 | 0.004 | 0.613 | 0.009 | 0.663 | 0.012 |
| 10 | C=30, γ=0.001 | 0.623 | 0.005 | 0.654 | 0.005 | 0.611 | 0.006 | 0.666 | 0.009 |
| 11 | C=300, γ=0.003 | 0.620 | 0.009 | 0.661 | 0.007 | 0.624 | 0.011 | 0.624 | 0.009 |
| 12 | C=100, γ=0.01 | 0.616 | 0.013 | 0.654 | 0.005 | 0.630 | 0.010 | 0.609 | 0.014 |
| 13 | C=100, γ=0.0003 | 0.615 | 0.007 | 0.648 | 0.004 | 0.604 | 0.008 | 0.661 | 0.010 |
| 14 | C=3, γ=0.03 | 0.613 | 0.010 | 0.649 | 0.005 | 0.629 | 0.011 | 0.608 | 0.010 |
| 15 | C=300, γ=0.01 | 0.609 | 0.010 | 0.643 | 0.004 | 0.626 | 0.009 | 0.599 | 0.012 |
| 16 | C=10, γ=0.03 | 0.607 | 0.014 | 0.645 | 0.006 | 0.637 | 0.013 | 0.591 | 0.014 |
| 17 | C=3, γ=0.003 | 0.606 | 0.006 | 0.637 | 0.005 | 0.596 | 0.008 | 0.654 | 0.007 |
| 18 | C=10, γ=0.001 | 0.605 | 0.006 | 0.635 | 0.005 | 0.595 | 0.008 | 0.656 | 0.009 |
| 19 | C=30, γ=0.03 | 0.602 | 0.012 | 0.639 | 0.004 | 0.639 | 0.011 | 0.580 | 0.012 |
| 20 | C=100, γ=0.03 | 0.600 | 0.011 | 0.637 | 0.006 | 0.637 | 0.011 | 0.578 | 0.011 |
| 21 | C=300, γ=0.03 | 0.600 | 0.011 | 0.637 | 0.006 | 0.637 | 0.011 | 0.578 | 0.011 |
| 22 | C=30, γ=0.0003 | 0.599 | 0.006 | 0.630 | 0.004 | 0.588 | 0.007 | 0.650 | 0.010 |
| 23 | C=3, γ=0.001 | 0.572 | 0.012 | 0.602 | 0.005 | 0.564 | 0.013 | 0.629 | 0.010 |
| 24 | C=10, γ=0.0003 | 0.571 | 0.011 | 0.602 | 0.005 | 0.563 | 0.011 | 0.630 | 0.010 |
| 25 | C=3, γ=0.0003 | 0.525 | 0.012 | 0.552 | 0.004 | 0.526 | 0.012 | 0.587 | 0.012 |

### Selected setting: all 4 metrics per fold, then the final test (Stage B)

| Row | Macro-F1 | Accuracy | Macro precision | Macro recall | Clips scored |
|---|---|---|---|---|---|
| Fold 0 | 0.644 | 0.683 | 0.635 | 0.675 | 4592 |
| Fold 1 | 0.637 | 0.672 | 0.628 | 0.669 | 4613 |
| Fold 2 | 0.626 | 0.666 | 0.616 | 0.651 | 4637 |
| Fold 3 | 0.642 | 0.665 | 0.633 | 0.676 | 4640 |
| Fold 4 | 0.638 | 0.670 | 0.631 | 0.656 | 4711 |
| Mean | 0.637 | 0.671 | 0.629 | 0.665 |  |
| Std | 0.007 | 0.007 | 0.008 | 0.011 |  |
| Test (once) | 0.640 | 0.677 | 0.628 | 0.668 | 5782 |

Sources: folds from origin/kla@a82841c:workspace/harris/classical_ml/team_report/svm_grid_5fold_all_metrics_per_fold.csv (macro-F1 checked equal to svm_grid_5fold.csv). Test row from origin/kla@a82841c:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv.
Check: fold mean macro-F1 0.6374 = reported CV mean 0.6374 (workspace/harris/classical_ml/team_report/svm_grid_5fold.csv @ a82841c).

## Random Forest

Selected setting: **min_samples_leaf=2, max_features=0.4** (highest mean CV macro-F1 of 12 settings).

### Stage A: all 12 settings, 5 fold macro-F1 scores, mean, std (ranked by mean)

| Rank | Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| 1 | min_samples_leaf=2, max_features=0.4 (selected) | 0.556 | 0.536 | 0.531 | 0.564 | 0.546 | 0.547 | 0.014 |
| 2 | min_samples_leaf=2, max_features=0.2 | 0.558 | 0.538 | 0.524 | 0.565 | 0.541 | 0.545 | 0.016 |
| 3 | min_samples_leaf=5, max_features=0.2 | 0.550 | 0.535 | 0.535 | 0.561 | 0.545 | 0.545 | 0.011 |
| 4 | min_samples_leaf=5, max_features=sqrt | 0.542 | 0.542 | 0.531 | 0.560 | 0.541 | 0.543 | 0.010 |
| 5 | min_samples_leaf=5, max_features=0.4 | 0.551 | 0.530 | 0.527 | 0.558 | 0.548 | 0.543 | 0.014 |
| 6 | min_samples_leaf=1, max_features=0.4 | 0.549 | 0.534 | 0.522 | 0.554 | 0.542 | 0.540 | 0.013 |
| 7 | min_samples_leaf=2, max_features=sqrt | 0.552 | 0.532 | 0.517 | 0.551 | 0.530 | 0.536 | 0.015 |
| 8 | min_samples_leaf=1, max_features=0.2 | 0.538 | 0.535 | 0.511 | 0.541 | 0.522 | 0.529 | 0.013 |
| 9 | min_samples_leaf=10, max_features=0.2 | 0.522 | 0.520 | 0.511 | 0.542 | 0.536 | 0.526 | 0.012 |
| 10 | min_samples_leaf=10, max_features=sqrt | 0.527 | 0.514 | 0.507 | 0.546 | 0.530 | 0.525 | 0.015 |
| 11 | min_samples_leaf=10, max_features=0.4 | 0.526 | 0.512 | 0.509 | 0.532 | 0.531 | 0.522 | 0.011 |
| 12 | min_samples_leaf=1, max_features=sqrt | 0.530 | 0.510 | 0.500 | 0.531 | 0.506 | 0.515 | 0.014 |

Winner − runner-up: 0.001 macro-F1. Sources: origin/kla@a82841c:workspace/harris/classical_ml/team_report/rf_grid_5fold_all_metrics_per_fold.csv (macro-F1 checked equal to rf_grid_5fold.csv).

### All 12 settings: mean ± std of every metric over the 5 folds (same ranking)

| Rank | Setting | Macro-F1 mean | Macro-F1 std | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std |
|---|---|---|---|---|---|---|---|---|---|
| 1 | min_samples_leaf=2, max_features=0.4 (selected) | 0.547 | 0.014 | 0.602 | 0.008 | 0.575 | 0.025 | 0.543 | 0.012 |
| 2 | min_samples_leaf=2, max_features=0.2 | 0.545 | 0.016 | 0.604 | 0.010 | 0.583 | 0.024 | 0.540 | 0.016 |
| 3 | min_samples_leaf=5, max_features=0.2 | 0.545 | 0.011 | 0.592 | 0.008 | 0.546 | 0.015 | 0.564 | 0.011 |
| 4 | min_samples_leaf=5, max_features=sqrt | 0.543 | 0.010 | 0.591 | 0.007 | 0.546 | 0.013 | 0.563 | 0.010 |
| 5 | min_samples_leaf=5, max_features=0.4 | 0.543 | 0.014 | 0.592 | 0.008 | 0.542 | 0.015 | 0.562 | 0.013 |
| 6 | min_samples_leaf=1, max_features=0.4 | 0.540 | 0.013 | 0.602 | 0.007 | 0.594 | 0.025 | 0.526 | 0.011 |
| 7 | min_samples_leaf=2, max_features=sqrt | 0.536 | 0.015 | 0.600 | 0.008 | 0.583 | 0.026 | 0.531 | 0.013 |
| 8 | min_samples_leaf=1, max_features=0.2 | 0.529 | 0.013 | 0.600 | 0.010 | 0.611 | 0.028 | 0.513 | 0.009 |
| 9 | min_samples_leaf=10, max_features=0.2 | 0.526 | 0.012 | 0.572 | 0.005 | 0.517 | 0.014 | 0.570 | 0.011 |
| 10 | min_samples_leaf=10, max_features=sqrt | 0.525 | 0.015 | 0.571 | 0.007 | 0.517 | 0.016 | 0.567 | 0.014 |
| 11 | min_samples_leaf=10, max_features=0.4 | 0.522 | 0.011 | 0.568 | 0.008 | 0.511 | 0.012 | 0.564 | 0.009 |
| 12 | min_samples_leaf=1, max_features=sqrt | 0.515 | 0.014 | 0.593 | 0.009 | 0.604 | 0.034 | 0.500 | 0.012 |

### Selected setting: all 4 metrics per fold, then the final test (Stage B)

| Row | Macro-F1 | Accuracy | Macro precision | Macro recall | Clips scored |
|---|---|---|---|---|---|
| Fold 0 | 0.556 | 0.615 | 0.577 | 0.554 | 4592 |
| Fold 1 | 0.536 | 0.598 | 0.563 | 0.528 | 4613 |
| Fold 2 | 0.531 | 0.606 | 0.544 | 0.535 | 4637 |
| Fold 3 | 0.564 | 0.598 | 0.612 | 0.557 | 4640 |
| Fold 4 | 0.546 | 0.595 | 0.581 | 0.539 | 4711 |
| Mean | 0.547 | 0.602 | 0.575 | 0.543 |  |
| Std | 0.014 | 0.008 | 0.025 | 0.012 |  |
| Test (once) | 0.548 | 0.607 | 0.576 | 0.543 | 5782 |

Sources: folds from origin/kla@a82841c:workspace/harris/classical_ml/team_report/rf_grid_5fold_all_metrics_per_fold.csv (macro-F1 checked equal to rf_grid_5fold.csv). Test row from origin/kla@a82841c:workspace/harris/classical_ml/team_report/final_test_svm_rf.csv.
Check: fold mean macro-F1 0.5465 = reported CV mean 0.5465 (workspace/harris/classical_ml/team_report/rf_grid_5fold.csv @ a82841c).

## DTW + 1-NN†

Selected setting: **100 templates/class** (highest mean CV macro-F1 of 3 settings).

### Stage A: all 3 settings, 5 fold macro-F1 scores, mean, std (ranked by mean)

| Rank | Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|---|
| 1 | 100 templates/class (selected) | 0.623 | 0.598 | 0.603 | 0.614 | 0.623 | 0.612 | 0.011 |
| 2 | 30 templates/class | 0.527 | 0.532 | 0.536 | 0.536 | 0.510 | 0.528 | 0.011 |
| 3 | 10 templates/class | 0.469 | 0.456 | 0.424 | 0.487 | 0.460 | 0.459 | 0.023 |

Winner − runner-up: 0.084 macro-F1. Sources: origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_cv_by_fold.csv (columns precision/recall = macro precision/recall).

### All 3 settings: mean ± std of every metric over the 5 folds (same ranking)

| Rank | Setting | Macro-F1 mean | Macro-F1 std | Accuracy mean | Accuracy std | Macro precision mean | Macro precision std | Macro recall mean | Macro recall std |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 templates/class (selected) | 0.612 | 0.011 | 0.621 | 0.014 | 0.673 | 0.014 | 0.621 | 0.014 |
| 2 | 30 templates/class | 0.528 | 0.011 | 0.534 | 0.011 | 0.584 | 0.013 | 0.534 | 0.011 |
| 3 | 10 templates/class | 0.459 | 0.023 | 0.460 | 0.021 | 0.523 | 0.026 | 0.460 | 0.021 |

### Selected setting: all 4 metrics per fold, then the final test (Stage B)

| Row | Macro-F1 | Accuracy | Macro precision | Macro recall | Clips scored |
|---|---|---|---|---|---|
| Fold 0 | 0.623 | 0.636 | 0.685 | 0.636 | 440 |
| Fold 1 | 0.598 | 0.600 | 0.655 | 0.601 | 437 |
| Fold 2 | 0.603 | 0.614 | 0.665 | 0.614 | 440 |
| Fold 3 | 0.614 | 0.625 | 0.671 | 0.625 | 440 |
| Fold 4 | 0.623 | 0.630 | 0.689 | 0.630 | 440 |
| Mean | 0.612 | 0.621 | 0.673 | 0.621 |  |
| Std | 0.011 | 0.014 | 0.014 | 0.014 |  |
| Test (once) | 0.569 | 0.577 | 0.619 | 0.588 | 2012 |

Sources: folds from origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_cv_by_fold.csv (columns precision/recall = macro precision/recall). Test row from origin/chingching@d4ec845:workspace/paphada/dtw_knn/results_dtw_final_test.csv.
Check: fold mean macro-F1 0.6122 = reported CV mean 0.6122 (workspace/paphada/dtw_knn/results_dtw_cv_summary.csv @ d4ec845).

† DTW as reported by ชิง: CV on class-balanced subsets (20 clips/class per validation fold), test on a class-balanced 2,012-clip subset of test.csv. Not directly comparable with the other models.

## Summary across the 6 models

| Model | Selected setting | Settings tried | CV macro-F1 (mean ± std) | Test macro-F1 | Test accuracy | Test macro precision | Test macro recall | Test clips |
|---|---|---|---|---|---|---|---|---|
| TC-ResNet (CNN) | w24 d3 lr0.003 | 8 | 0.912 ± 0.009 | 0.913 | 0.922 | 0.911 | 0.916 | 5,782 |
| DS-CNN (CNN) | w128 d4 lr0.003 | 8 | 0.899 ± 0.005 | 0.906 | 0.916 | 0.906 | 0.908 | 5,782 |
| Plain CNN (CNN) | w128 d3 lr0.003 | 8 | 0.866 ± 0.009 | 0.878 | 0.889 | 0.870 | 0.890 | 5,782 |
| SVM | C=30, γ=0.003 | 25 | 0.637 ± 0.007 | 0.640 | 0.677 | 0.628 | 0.668 | 5,782 |
| DTW + 1-NN† | 100 templates/class | 3 | 0.612 ± 0.011 | 0.569 | 0.577 | 0.619 | 0.588 | 2,012 |
| Random Forest | min_samples_leaf=2, max_features=0.4 | 12 | 0.547 ± 0.014 | 0.548 | 0.607 | 0.576 | 0.543 | 5,782 |

Sources: CV from each model's fold table above. Test: CNN designs from mt's workspace/supanut/cnn/final/<design>/test_scores.csv @ e891191; SVM/RF from กล้า's final_test_svm_rf.csv @ a82841c; DTW from ชิง's results_dtw_final_test.csv @ d4ec845.

† DTW as reported by ชิง: CV on class-balanced subsets (20 clips/class per validation fold), test on a class-balanced 2,012-clip subset of test.csv. Not directly comparable with the other models.

## Still empty

- Nothing: every cell above is filled.
