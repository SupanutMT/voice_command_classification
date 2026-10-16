# workspace/shared — common code for the whole team

**Import it, never edit it in your own folder.** Changes to `shared/` go through Supanut,
so every model keeps the same data, features and metrics.

| file | what |
|---|---|
| `data.py` | `find_dataset()`, `load_train()`, `load_test()`, `load_details()`, `load_audio(df)`, `load_wav(path)`, `get_folds(df)`, `small_subset(df, n)`, `CLASSES` |
| `features.py` | `logmel(x)` (40×101), `mfcc(x)` (13×101), `normalise(F)`, `mfcc_stats(x)` (52), `batch(fn, X)`, `cached(name, fn)` |
| `evaluate.py` | `scores()` (accuracy, **macro-F1**, macro precision, macro recall, per-class recall), `confusion()`, `summary()`, `ms_per_clip()`, `save_results()` |
| `plots.py` | `style()`, `class_counts()`, `wave_and_spectrogram()`, `confusion_matrix()`, `fold_scores()` |

## Use it from a notebook

The first cell of every starter notebook makes `shared` importable, from any sub-folder:

```python
from shared import data, features, evaluate, plots
train = data.load_train()                              # file, label, fold, speaker, path
X = features.batch(features.mfcc_stats, data.load_audio(train))
for tr, va in data.get_folds(train):                   # the team's fixed 5 folds
    ...
evaluate.save_results(rows, "svm_rbf", "harris")       # -> outputs/results_*.csv
```

`find_dataset()` looks, in order, at: the `VOICE_DATA` environment variable →
Kaggle (`/kaggle/input/...`) → the nearest `imported_dataset/dataset_v1/` above the
notebook → Supanut's build in `dataset/generated_dataset/`.
**Locally**: unzip `dataset_v1.zip` into `workspace/<you>/imported_dataset/`.
**Kaggle**: attach the team dataset (it contains `dataset_v1/` and `shared/`); nothing to edit.

Only libraries that Kaggle has pre-installed are used: numpy, pandas, soundfile, librosa,
scikit-learn, matplotlib, tqdm (and torch in the CNN starter).
