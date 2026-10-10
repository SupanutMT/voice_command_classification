"""
data.py - find dataset_v1, load the tables and the audio, make the folds

    root  = find_dataset()            works locally and on Kaggle, from any folder
    train = load_train()              DataFrame: file, label, fold, speaker, path
    test  = load_test()               DataFrame: file, label, speaker, path
    X     = load_audio(train)         numpy array, one row of 16,000 samples per clip
    for tr, va in get_folds(train):   5-fold cross-validation (row positions)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

DATASET = "dataset_v1"
SR = 16000

# the 22 classes, in a fixed order, and the robot meaning of each one
GROUPS = {
    "move": "trigger", "pick": "trigger", "grab": "trigger",
    "blue box": "object", "green box": "object", "red box": "object", "black box": "object",
    "hand": "destination", "station": "destination", "base": "destination",
    "forward": "jog", "backward": "jog", "left": "jog", "right": "jog",
    "place": "release", "drop": "release",
    "yes": "confirm / reject", "no": "confirm / reject",
    "home": "other", "stop": "other",
    "_unknown_": "extra", "_silence_": "extra",
}
CLASSES = list(GROUPS)
LABEL_ID = {c: i for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------- where is the data?
def _candidates(name):
    env = os.environ.get("VOICE_DATA")
    if env:
        yield Path(env)
        yield Path(env) / name
    kaggle = Path("/kaggle/input")
    if kaggle.exists():
        for depth in range(1, 5):
            yield from sorted(kaggle.glob("/".join(["*"] * depth) + f"/{name}"))
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:              # nearest imported_dataset/ upward
        yield p / "imported_dataset" / name
    repo = Path(__file__).resolve().parents[2]   # workspace/shared/data.py -> repo root
    yield repo / "dataset" / "generated_dataset" / name


def find_dataset(name=DATASET):
    """folder that holds train.csv: $VOICE_DATA, Kaggle input, imported_dataset/, or the local build"""
    for c in _candidates(name):
        if (c / "train.csv").exists():
            return c
    raise FileNotFoundError(
        f"{name} not found. Download {name}.zip from the GitHub release and unzip it into "
        f"your own workspace/<your name>/imported_dataset/ folder, so that "
        f"imported_dataset/{name}/train.csv exists. On Kaggle, attach the team dataset. "
        f"Or set the VOICE_DATA environment variable to the folder.")


# ---------------------------------------------------------------- tables
def load_train(root=None):
    root = Path(root or find_dataset())
    df = pd.read_csv(root / "train.csv")
    return df.assign(path=[str(root / "train" / f) for f in df["file"]])


def load_test(root=None):
    root = Path(root or find_dataset())
    df = pd.read_csv(root / "test.csv")
    return df.assign(path=[str(root / "test" / f) for f in df["file"]])


def load_details(root=None):
    """extra columns per clip: source, word (what was really said), gender, ..."""
    return pd.read_csv(Path(root or find_dataset()) / "details.csv")


def small_subset(df, per_class, seed=0):
    """at most per_class random rows of every label, for quick experiments"""
    return pd.concat([g.sample(min(len(g), per_class), random_state=seed)
                      for _, g in df.groupby("label")], ignore_index=True)


def encode(labels):
    """class names -> integers 0..21 (in CLASSES order)"""
    return np.array([LABEL_ID[c] for c in labels])


# ---------------------------------------------------------------- audio
def load_wav(path):
    """one clip -> float32 array of 16,000 samples in [-1, 1]"""
    x, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, f"{path}: {sr} Hz"
    return x


def load_audio(df, progress=True):
    """all clips of a table -> array (n_clips, 16000)"""
    paths = df["path"].tolist()
    if progress:
        from tqdm.auto import tqdm
        paths = tqdm(paths, desc="loading audio", unit="clip")
    return np.stack([load_wav(p) for p in paths])


# ---------------------------------------------------------------- folds
def get_folds(df, k=5, grouped=True, seed=0):
    """
    yields (train_rows, val_rows) as row positions, for k-fold cross-validation

    default (k=5, grouped): the fixed `fold` column -> identical splits for everybody.
    other k: new speaker-grouped folds. grouped=False ignores speakers (only for the
    leakage demo: the same voice then sits in train and validation).
    """
    rows = np.arange(len(df))
    if grouped and k == 5 and "fold" in df:
        for f in range(5):
            yield rows[df["fold"].to_numpy() != f], rows[df["fold"].to_numpy() == f]
        return
    y = df["label"].to_numpy()
    if grouped:
        split = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(rows, y, df["speaker"])
    else:
        split = StratifiedKFold(k, shuffle=True, random_state=seed).split(rows, y)
    yield from split
