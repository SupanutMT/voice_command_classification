"""
evaluate.py - the same metrics and the same results file for every model

    s = scores(y_true, y_pred)              accuracy, macro-F1 (headline), macro precision / recall, per-class recall
    summary(fold_scores)                    mean +- std over folds
    ms = ms_per_clip(predict_fn, X)         prediction time (for the microcontroller story)
    save_results(rows, model, member)       one CSV per run in outputs/, common format
"""
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .data import CLASSES

RESULT_COLUMNS = ["member", "model", "fold", "accuracy", "macro_f1", "macro_precision", "macro_recall",
                  "n_train", "n_eval", "params", "ms_per_clip", "notes", "time"]


def scores(y_true, y_pred, labels=CLASSES):
    """
    y_true / y_pred: class names. returns a dict
    'macro' = computed for every class, then a plain average (every class counts the same).
    macro recall is also called balanced accuracy.
    """
    present = [c for c in labels if c in set(y_true)]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "recall": dict(zip(present, recall_score(y_true, y_pred, labels=present,
                                                 average=None, zero_division=0))),
    }


def confusion(y_true, y_pred, labels=CLASSES):
    """rows = true class, columns = predicted class (counts)"""
    present = [c for c in labels if c in set(y_true) | set(y_pred)]
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=present),
                        index=present, columns=present)


def summary(fold_scores):
    """list of scores() dicts -> table with mean and std (over folds) of every metric present"""
    df = pd.DataFrame(fold_scores)
    cols = [c for c in ["accuracy", "macro_f1", "macro_precision", "macro_recall", "ms_per_clip"] if c in df]
    return df[cols].agg(["mean", "std"]).round(4)


def ms_per_clip(predict_fn, X, n=200):
    """average milliseconds to predict one clip (features included if predict_fn does them)"""
    X = X[:n]
    t0 = time.perf_counter()
    predict_fn(X)
    return 1000 * (time.perf_counter() - t0) / len(X)


def save_results(rows, model, member, out_dir="outputs", notes=""):
    """
    rows: one dict per fold with at least fold, accuracy, macro_f1 (+ optional macro_precision,
    macro_recall, n_train, n_eval, params, ms_per_clip; missing ones are left empty).
    writes outputs/results_<member>_<model>_<time>.csv
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    df = pd.DataFrame(rows)
    df["member"], df["model"], df["notes"], df["time"] = member, model, notes, stamp
    for c in RESULT_COLUMNS:
        if c not in df:
            df[c] = np.nan
    path = Path(out_dir) / f"results_{member}_{model}_{stamp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df[RESULT_COLUMNS].to_csv(path, index=False)
    return path
