# Voice command classification

Data analytics project, due 18 October 2026.
**Team:** Supanut, Harris, Chanathip, Thanakorn, Paphada

## The story

We want to control a robot arm with short spoken commands, such as *"pick … red box …
station"*. The arm runs on a small microcontroller (STM32, 512 KB RAM), so the speech
model has to be **accurate and small**.

This project is the **predictive analytics** part. We classify a 1-second spoken clip into
one of 22 classes, compare at least three kinds of models with **speaker-grouped 5-fold
cross-validation**, and ask which one gives the best accuracy for its size and speed.
The robot and microcontroller code are not in this repo. They are only the motivation.

## The 22 classes

| group (robot meaning) | classes |
|---|---|
| trigger | `move`, `pick`, `grab` |
| object | `blue box`, `green box`, `red box`, `black box` |
| destination | `hand`, `station`, `base` |
| jog | `forward`, `backward`, `left`, `right` |
| release | `place`, `drop` |
| confirm / reject | `yes`, `no` |
| other | `home`, `stop` |
| extra | `_unknown_` (any other word), `_silence_` (background noise) |

The models we compare:

| approach | idea | folder |
|---|---|---|
| classical ML | SVM / Random Forest on 52 MFCC statistics per clip | `classical_ml/` |
| template matching | DTW distance + nearest neighbour | `dtw_knn/` |
| deep learning | small depthwise-separable CNN on log-mel spectrograms | `cnn/` |

## Get the data

The audio is **not** stored in git. It is published once as `dataset_v1.zip` (0.65 GB):

- **On your PC:** download `dataset_v1.zip` from the
  [`dataset-v1` release](../../releases/tag/dataset-v1) (you must be logged in, the repo
  is private). Unzip it into **your own** `workspace/<your name>/imported_dataset/`, so
  that `workspace/<your name>/imported_dataset/dataset_v1/train.csv` exists.
- **On Kaggle:** add the team's private Kaggle dataset to your notebook. It holds
  `dataset_v1/` and `workspace/shared/`. The notebooks find both on their own.

What is inside the zip and how to use it is explained in `dataset_v1/README.md`.
In short: `train/` + `train.csv` (with a `fold` column for 5-fold cross-validation),
`test/` + `test.csv` (used once, for the final check), and `details.csv` (extra info).

## Repo layout

```text
voice_command_classification/
├── README.md                this file
├── dataset/                 how dataset_v1 was made (code only, data stays local)
│   ├── README.md
│   ├── data_pipeline/       config, utils/, steps/, build_v1.py
│   └── reports/             EDA charts + tables of the cleaning step
└── workspace/
    ├── shared/              common code: data, features, evaluation, plots
    └── <member>/            one folder per person (same head-start for everybody)
        ├── 00_quickstart.ipynb
        ├── eda/  classical_ml/  dtw_knn/  cnn/      each with a starter.ipynb
        └── imported_dataset/   unzip dataset_v1.zip here
```

## Getting started

1. Clone the repo and get the data (above).
2. Use a Python environment with numpy, pandas, scipy, scikit-learn, librosa, soundfile,
   matplotlib, tqdm, ipykernel (and torch for the CNN). Kaggle has all of them.
3. Open `workspace/<you>/00_quickstart.ipynb` in VS Code or Jupyter and run all cells.
4. Then run a `starter.ipynb`. In `QUICK = True` mode each one finishes in a few minutes.

## Rules

- **Work only in your own folder** `workspace/<you>/`. Copy a starter before you change
  it a lot (for example `cnn/bigger_model.ipynb`).
- **Import `workspace/shared/`, do not edit it.** Changes go through Supanut, so every
  model uses the same data, features and metrics.
- **Never commit data**: no `.wav`, `.zip`, `.npy`, models. `imported_dataset/`,
  `outputs/` and `cache/` are already ignored by git.
- **Clear notebook outputs** before you commit (VS Code: *Clear All Outputs*).
- **Use the fixed folds** (`data.get_folds(train)`) for the results you report, and
  touch `test.csv` only once, for the final model. Headline metric: **macro-F1**.
- Save results with `evaluate.save_results(...)`. All results files have the same
  columns, so the final comparison chart can read everybody's runs.

## Credits

`dataset_v1` is derived from two open datasets, both under **CC BY 4.0**:

- **Google Speech Commands v2**: P. Warden, *Speech Commands: A Dataset for
  Limited-Vocabulary Speech Recognition*, arXiv:1804.03209, 2018.
- **MLCommons Multilingual Spoken Words Corpus (MSWC), English**: M. Mazumder et al.,
  *Multilingual Spoken Words Corpus*, NeurIPS Datasets and Benchmarks Track, 2021
  (built from Mozilla Common Voice).

`dataset_v1` is shared under CC BY 4.0 as well.
