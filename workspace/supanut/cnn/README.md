# CNN research (Supanut)

Three CNN architectures on log-mel spectrograms, each tuned with 5-fold cross-validation on `train.csv`;
the best config of each is then trained on all of `train.csv` and scored on `test.csv` once.

| folder | what |
|---|---|
| `cnn_tools.py` | shared code: features, augmentation, training, 5-fold CV, selection rule, per-class scores |
| `ds_cnn/` | depthwise-separable CNN (Zhang et al. 2017) · `model.py` + `tuning.ipynb` |
| `plain_cnn/` | ordinary conv → max-pool CNN, the baseline · `model.py` + `tuning.ipynb` |
| `tc_resnet/` | temporal-convolution ResNet, mel bands as channels (Choi et al. 2019) · `model.py` + `tuning.ipynb` |
| `final/` | `final_training.ipynb`: compares the three, trains and tests each best config |
| `final/prefer/` | TC-ResNet w16_d2, the small model chosen for the STM32 |
| `starter.ipynb` | the original team starter |

## Where to look
- **Every config tried:** `<model>/results/summary.csv` (one row per config, ranked, `chosen` + `reason`)
- **One config:** `<model>/results/runs/<config>/` → `config.json`, `folds.csv` (5 fold scores),
  `curves.csv` (per epoch), `oof_predictions.csv`
- **Chosen config of a model:** `<model>/results/best_config.json`, `chosen_per_class.csv`, `chosen_confusion_matrix.png/.csv`
- **CV vs test of each model:** `final/<model>/cv_vs_test.csv`, `test_per_class.csv`, `test_confusion_matrix.png/.csv`
- **The three side by side:** `final/comparison.csv`; overall winner (by CV only): `final/final_config.json`

Config names read as `w<width>_d<depth>_drop<dropout>_lr<learning rate>_<aug|noaug>`.

## Preprocessing (all models)
wav 16 kHz, 1 s → log-mel 40 bands × 101 frames (25 ms window, 10 ms hop, `shared/features.py`) →
optional augmentation on training batches (time shift ±100 ms, background noise 5–20 dB SNR, SpecAugment) →
per-band normalisation with the mean/std of the training rows (stored inside the model).
Class-weighted cross-entropy, Adam, cosine learning rate, 30 epochs, batch 128, no early stopping.

## Selection rule
Highest mean macro-F1 over the 5 folds. Configs within 1 std of it that did not lose 4–5 folds to it
count as a tie, and the smallest tied model wins. `test.csv` is never used for choosing.

Not in git: `*.pth` weights, `cache/` (log-mel .npy), `final/outputs/` (team results format).
Notebooks are saved with their outputs.
