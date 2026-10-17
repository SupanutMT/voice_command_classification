# CNN research: which convolutional network recognises our 22 voice commands best?

*Supanut's workspace. Everything here uses `dataset_v1` and the team's fixed 5 folds.*

## In one minute

- **Question:** we tried 3 CNN designs and 24 settings ("configs"). Which one classifies a 1-second clip into
  our 22 classes best?
- **How we judged:** we used 5-fold cross-validation on `train.csv` to **choose**. Then the best config of each
  design was trained on all of `train.csv` and checked **once** on `test.csv`, which was never used to choose.
- **Answer:** **TC-ResNet** (width 24, 3 blocks, no augmentation) has the best score:
  **macro-F1 0.912 in cross-validation and 0.913 on the test set.**

| design (best config) | CV macro-F1 (mean ± std, 5 folds) | test macro-F1 | test accuracy | parameters | ms per clip (CPU) |
|---|---|---|---|---|---|
| **TC-ResNet** `w24_d3` ⭐ chosen | **0.912 ± 0.009** | **0.913** | 0.922 | 124,606 | 0.81 |
| DS-CNN `w128_d4` | 0.899 ± 0.005 | 0.906 | 0.916 | 77,206 | 1.87 |
| Plain CNN `w128_d3` | 0.866 ± 0.009 | 0.878 | 0.889 | 299,670 | 2.17 |
| 🔧 *bonus STM32 pick:* TC-ResNet `w16_d2` ([config](final/prefer/config.json)) | 0.894 ± 0.009 | 0.895 | 0.905 | **28,902** | ~0.3 |

*Source: `final/comparison.csv` and `final/prefer/cv_vs_test.csv`.*

![best config of each CNN](final/cv_candidates.png)

---

## Where to look (start here)

Read the files in this order:

1. **This README** for the story and the results.
2. **`final/comparison.csv`** for the three designs side by side.
3. **`<design>/tuning.ipynb`** to see how one design was tuned, step by step, with charts.
4. **`<design>/results/summary.csv`** for every config tried, ranked, with the reason it was chosen or not.
5. **`final/<design>/`** for the test result of each design, including per-class scores and the confusion matrix.

```text
cnn/
├── README.md              you are here
├── cnn_tools.py           code shared by all notebooks (features, augmentation, training, CV, choice)
│
├── tc_resnet/             ── one folder per CNN design ──
│   ├── model.py           the architecture (about 40 lines)
│   ├── tuning.ipynb       preprocessing → architecture → search → results
│   └── results/
│       ├── summary.csv            ONE ROW PER CONFIG, best first (chosen + reason)
│       ├── summary.png            bar chart of all configs
│       ├── best_config.json       the chosen config
│       ├── chosen_per_class.csv   precision / recall / F1 of each class (CV)
│       ├── chosen_confusion_matrix.png/.csv
│       ├── chosen_curves.png      learning curves
│       └── runs/<config>/         ONE FOLDER PER CONFIG
│           ├── config.json            every hyperparameter
│           ├── folds.csv              the 5 fold scores
│           ├── curves.csv             loss and score per epoch
│           └── oof_predictions.csv    prediction for every training clip (made while it was held out)
├── ds_cnn/                same layout
├── plain_cnn/             same layout
│
└── final/
    ├── final_training.ipynb   compare the 3 designs → train each on all train.csv → test once
    ├── final_config.json      the overall winner (chosen by CV, written BEFORE testing)
    ├── comparison.csv         the 3 designs: CV, test, size, speed
    ├── cv_candidates.png
    ├── tc_resnet/  ds_cnn/  plain_cnn/
    │   ├── cv_vs_test.csv         4 metrics: CV mean, CV std, test
    │   ├── test_per_class.csv     precision / recall / F1 of each class on test
    │   ├── test_confusion_matrix.png/.csv
    │   ├── cv_per_class.csv, cv_confusion_matrix.png/.csv, cv_folds.csv
    │   └── test_scores.csv, test_predictions.csv, best_config.json
    └── prefer/                the small model chosen for the STM32 (see the end)
```

**How to read a config name:** `w24_d3_drop0.2_lr0.003_noaug` = width 24, depth 3, dropout 0.2, learning rate
0.003, no augmentation.

Not in git (too big, stay on Supanut's PC): `*.pth` model weights, `cache/` (pre-computed features),
`final/outputs/`.

---

## Step 1: from sound to picture (preprocessing)

A CNN works on images, so every clip is first turned into a small "picture" of the sound. All three designs
use the same steps:

| step | what happens | why |
|---|---|---|
| 1. load | wav, 16 kHz, exactly 1 s = 16,000 numbers | every clip has the same length |
| 2. **log-mel spectrogram** | 40 frequency bands × 101 time steps (25 ms window, every 10 ms) | shows which pitches are loud at each moment, on a scale like the human ear |
| 3. augmentation (only when `aug` is on, training only) | shift ±100 ms, mix in background noise (5–20 dB SNR), hide random bands/time stripes (SpecAugment) | tries to make the model robust |
| 4. **normalise** | each of the 40 bands → mean 0, std 1, using the **training clips only** | puts every band on the same scale; the numbers are stored inside the model |

The code is `shared/features.py` (`logmel`) and `cnn_tools.py` (`Augment`, `Normalise`). Every tuning
notebook shows one clip after each step (section 1).

Class imbalance (for example, `grab` has far fewer clips than `left`): the loss gives rare classes a bigger
weight, so the model can't ignore them.

## Step 2: the three CNN designs

| design | idea in one line | how it reads the picture |
|---|---|---|
| **Plain CNN** (`plain_cnn/model.py`) | the textbook image CNN: conv 3×3 → max-pool, repeated | as a 2D image (frequency × time) |
| **DS-CNN** (`ds_cnn/model.py`, Zhang et al. 2017 "Hello Edge") | each conv is split into a cheap "depthwise" + "pointwise" pair, about 8× fewer parameters | as a 2D image |
| **TC-ResNet** (`tc_resnet/model.py`, Choi et al. 2019) | the 40 bands become 40 channels, and 1D convs slide **along time only**, with shortcut ("residual") connections | as 40 signals over time |

```text
Plain CNN : (40×101) → depth × [conv 3×3 → BN → ReLU → max-pool] → average → linear → 22 scores
DS-CNN    : (40×101) → conv 5×3 → depth × [depthwise 3×3 → pointwise 1×1] → average → linear → 22 scores
TC-ResNet : (40 channels × 101) → conv1D → depth × [residual block, conv1D k=9, stride 2] → average → linear → 22 scores
```
The two size knobs in every design: **width** (channels per layer) and **depth** (number of blocks).
Each `tuning.ipynb` prints the full layer table with output shapes and parameters (section 2).

## Step 3: trying many settings (hyperparameter search)

Each design was tuned in **two stages**, with 4 configs per stage, so 8 per design and 24 in total:

| stage | what changes | fixed |
|---|---|---|
| 1. shape | width × depth (4 sizes, small to large) | lr 0.003, dropout 0.2, no augmentation |
| 2. training | on the best stage-1 shape: augmentation on, with lr 0.001 / 0.003 / 0.01, and dropout 0.4 | the shape |

Every config is scored with **5-fold cross-validation**:

1. `train.csv` is already split into 5 folds (the `fold` column). No speaker appears in two folds.
2. Train a **new** model on 4 folds (about 18,600 clips) for 30 epochs, then score it on the 5th fold, which
   it has never seen.
3. Repeat 5 times so that every fold is the "unseen" one once. That gives 5 scores, saved in `runs/<config>/folds.csv`.
4. The config's score is the **mean ± std** of those 5 scores.

Training settings for all configs: Adam optimiser, cosine learning-rate schedule, batch 128, 30 epochs, and
no early stopping. The model after the last epoch is kept, because choosing the epoch with the validation fold
would be cheating.

## Step 4: choosing the best config (the rule)

The rule was written down **before** looking at results, and is the same for every design:

1. The config with the **highest mean macro-F1** is the top.
2. A config within 1 std of the top that did **not** lose 4 or 5 of the 5 folds to it counts as a tie.
3. Among ties, the **smallest model** wins. Otherwise the top wins.

`results/summary.csv` shows `rank`, `lost_folds_vs_top`, `chosen` and `reason` for every config. For example,
TC-ResNet `w16_d3` was within 1 std of the top, but lost all 5 folds to it, so it was not a tie.

## Step 5: final training and the test set

1. The same rule picked the overall winner among the three designs, and it was saved in `final/final_config.json`
   **before** any test score existed.
2. Then the best config of **each** design was trained again from scratch on **all 23,193** training clips,
   with the same settings.
3. Each final model was scored **once** on `test.csv` (5,782 clips from speakers the models never heard).
   Nothing was changed after that.

---

## Results

### Every config tried (5-fold CV macro-F1, mean ± std)
*Source: `<design>/results/summary.csv`. ⭐ = chosen by the rule, 🔧 = bonus pick for the STM32.*

**TC-ResNet**

| config | macro-F1 | params |
|---|---|---|
| ⭐ `w24_d3_drop0.2_lr0.003_noaug` | 0.912 ± 0.009 | 124,606 |
| `w16_d3_drop0.2_lr0.003_noaug` | 0.904 ± 0.008 | 56,518 |
| 🔧 **`w16_d2_drop0.2_lr0.003_noaug`** (bonus: STM32 pick, [`final/prefer/config.json`](final/prefer/config.json)) | **0.894 ± 0.009** | **28,902** |
| `w12_d3_drop0.2_lr0.003_noaug` | 0.894 ± 0.012 | 32,434 |

🔧 **Bonus pick for the STM32:** `w16_d2` has **4× fewer parameters** than the winner (28,902 vs 124,606) and
loses only about 2 points of macro-F1 (0.894 vs 0.912). It is very small and still good, so Supanut picked it
for the microcontroller. It was trained and tested like the others: test macro-F1 **0.895**
(see [The STM32 model](#the-stm32-model-finalprefer)).
| `w24_d3_drop0.2_lr0.003_aug` | 0.886 ± 0.007 | 124,606 |
| `w24_d3_drop0.2_lr0.001_aug` | 0.879 ± 0.010 | 124,606 |
| `w24_d3_drop0.2_lr0.01_aug` | 0.879 ± 0.010 | 124,606 |
| `w24_d3_drop0.4_lr0.003_aug` | 0.875 ± 0.010 | 124,606 |

**DS-CNN**

| config | macro-F1 | params |
|---|---|---|
| ⭐ `w128_d4_drop0.2_lr0.003_noaug` | 0.899 ± 0.005 | 77,206 |
| `w128_d4_drop0.2_lr0.01_aug` | 0.881 ± 0.007 | 77,206 |
| `w128_d4_drop0.2_lr0.003_aug` | 0.867 ± 0.009 | 77,206 |
| `w64_d4_drop0.2_lr0.003_noaug` | 0.865 ± 0.009 | 22,230 |
| `w128_d4_drop0.4_lr0.003_aug` | 0.849 ± 0.008 | 77,206 |
| `w128_d4_drop0.2_lr0.001_aug` | 0.816 ± 0.010 | 77,206 |
| `w32_d4_drop0.2_lr0.003_noaug` | 0.778 ± 0.012 | 7,030 |
| `w64_d2_drop0.2_lr0.003_noaug` | 0.750 ± 0.012 | 12,374 |

**Plain CNN**

| config | macro-F1 | params |
|---|---|---|
| ⭐ `w128_d3_drop0.2_lr0.003_noaug` | 0.866 ± 0.009 | 299,670 |
| `w64_d3_drop0.2_lr0.003_noaug` | 0.818 ± 0.010 | 76,118 |
| `w128_d3_drop0.2_lr0.01_aug` | 0.816 ± 0.010 | 299,670 |
| `w128_d3_drop0.2_lr0.003_aug` | 0.762 ± 0.007 | 299,670 |
| `w128_d3_drop0.4_lr0.003_aug` | 0.728 ± 0.010 | 299,670 |
| `w32_d3_drop0.2_lr0.003_noaug` | 0.728 ± 0.010 | 19,638 |
| `w128_d3_drop0.2_lr0.001_aug` | 0.656 ± 0.011 | 299,670 |
| `w64_d2_drop0.2_lr0.003_noaug` | 0.496 ± 0.013 | 39,126 |

![TC-ResNet configs](tc_resnet/results/summary.png)

### Which classes are hard? (winner TC-ResNet, test set)
*Source: `final/tc_resnet/test_per_class.csv` and `test_confusion_matrix.csv`.*

- **Hardest:** `grab` F1 0.76 (only 30 test clips), `_unknown_` 0.80, `move` 0.86, `place` 0.87.
- **Easiest:** `_silence_` 0.99, `station` 0.98, `no` 0.97.
- **Most common mix-ups** (% of the true class):

  | true → predicted | % |
  |---|---|
  | `grab` → `_unknown_` | 17 % |
  | `green box` → `blue box` | 9 % |
  | `black box` → `red box` | 7 % |
  | `base` → `place` | 6 % |
  | `hand` → `home` | 5 % |

  These are similar-sounding words, plus the two-word "box" classes, which differ only in the colour word.

![TC-ResNet confusion matrix on test](final/tc_resnet/test_confusion_matrix.png)

### What we learned

1. **TC-ResNet is the best design here.** It has the highest score and is also the fastest: reading the bands
   as channels and convolving only along time suits speech.
2. **Bigger is better within each design**, for example DS-CNN with 7k → 22k → 77k parameters scores
   0.778 → 0.865 → 0.899. This is a trade-off against microcontroller memory.
3. **Augmentation made every design worse** in our setting (for example, TC-ResNet 0.912 → 0.875–0.886). A
   likely reason is that 30 epochs are not enough to learn from the harder, noisier clips. It's worth a try with
   more epochs, but we report it as tried and not helpful.
4. **CV and test agree** (differences ≤ 0.012). Choosing by CV gave an honest estimate, and the models
   generalise to new speakers.

---

## The STM32 model (`final/prefer/`)

For the robot's microcontroller (STM32F767, 512 KB RAM) Supanut picked a **small** TC-ResNet. The reason is
size, not the selection rule:

| | value |
|---|---|
| config | `w16_d2_drop0.2_lr0.003_noaug` |
| parameters | 28,902 = 113 KB float32, about 28 KB as int8 |
| CV macro-F1 | 0.894 ± 0.009 |
| **test macro-F1** | **0.895** (accuracy 0.905) |

It is only about 2 points below the winner, with **4× fewer parameters**. The folder also has
`layer_table.csv` (every layer), `preprocessing.json` (the exact log-mel settings the microcontroller must
reproduce) and `norm_stats.csv` (the per-band mean/std).

---

## Run it yourself

1. Unzip `dataset_v1.zip` into your own `workspace/<you>/imported_dataset/`. Copy this `cnn/` folder into your
   own workspace if you want to experiment without touching Supanut's results.
2. Open `tc_resnet/tuning.ipynb` (or another design) and run all cells. The first run computes the log-mel
   features (about 2 min) and caches them in `cnn/cache/`.
3. Folds that are already in `results/runs/` are skipped. A new config takes about 1–4 min per fold on a
   laptop GPU (RTX 5060).
4. To try your own setting, add a line to `STAGE1` or `STAGE2` in the notebook, for example
   `{"width": 32, "depth": 3, "dropout": 0.2, "lr": 3e-3, "aug": False}`.

## Glossary

| word | meaning |
|---|---|
| macro-F1 | F1 score (balance of precision and recall) computed for each class, then averaged, so every class counts the same. Our headline metric |
| precision / recall | of the clips the model *called* X, how many were X / of the clips that *are* X, how many it found |
| 5-fold cross-validation | split the training data in 5, train on 4 and test on the 5th, 5 times |
| config / hyperparameter | a setting we choose before training (width, depth, learning rate, …) |
| epoch | one pass over all training clips |
| dropout | randomly switching off some neurons during training, against over-fitting |
| learning rate (lr) | how big each training step is |
| augmentation | changing training clips randomly (shift, noise, masks) so the model sees more variety |
| parameters | the numbers the model learns. More parameters = more memory |
| OOF (out-of-fold) predictions | for each training clip, the prediction from the model that did **not** train on it |
