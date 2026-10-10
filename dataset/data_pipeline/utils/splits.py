"""
splits.py - speaker-grouped train / test split and k-fold assignment

one person (or one noise group) never appears in two splits or two folds, and every
class keeps roughly the same share in each part (StratifiedGroupKFold)
"""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def grouped_folds(labels, groups, k, seed):
    """fold number 0..k-1 for every row"""
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.empty(len(labels), dtype=int)
    for i, (_, test) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        fold[test] = i
    return fold


def holdout_and_folds(df, k, seed, label="label", group="speaker"):
    """
    split = "test" for about 1/k of the groups (one grouped fold), "train" for the rest;
    fold = 0..k-1 inside train (k-fold cross-validation), missing for test
    """
    test = grouped_folds(df[label], df[group], k, seed) == 0
    out = df.assign(split=np.where(test, "test", "train"), fold=np.nan)
    tr = out["split"] == "train"
    out.loc[tr, "fold"] = grouped_folds(out.loc[tr, label], out.loc[tr, group], k, seed + 1)
    return out


def check_no_leak(df, group="speaker"):
    """raise if a group sits in both train and test, or in two train folds"""
    by = df.groupby(group)
    both = (by["split"].nunique() > 1).sum()
    multi = (df[df["split"] == "train"].groupby(group)["fold"].nunique() > 1).sum()
    if both or multi:
        raise RuntimeError(f"leak: {both} groups in train and test, {multi} in two folds")


def number_files(df, rng, digits=5):
    """train00001.wav ... / test00001.wav ... in a shuffled order (a number says nothing
    about the label)"""
    df = df.sample(frac=1, random_state=int(rng.integers(1 << 31))).copy()
    df["file"] = ""
    for split in ["train", "test"]:
        m = df["split"] == split
        df.loc[m, "file"] = [f"{split}{i:0{digits}d}.wav" for i in range(1, m.sum() + 1)]
    return df
