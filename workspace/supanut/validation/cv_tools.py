"""
cv_tools.py - helpers used by the validation notebooks in this folder (01 to 04)

    train, y, folds = load_train()            train table (+ source column), labels, the 5 fixed folds
    X = load_features('mfcc_stats', train)    features of every train clip (cached in cache/)
    metric_row(y_true, y_pred)                accuracy, macro precision, macro recall, macro-F1
    CV(name, family).add(k, va, pred)         collect the score of every fold + out-of-fold predictions
    cv.save(cost)                             write outputs/cv/<name>_*.csv (read by 04_report)
    load_all()                                read every saved model back

Rules: the scores come from the 5 validation folds of train.csv only. test.csv is never used here.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from shared import data, evaluate, features

OUT = Path("outputs/cv")
FIG_DIR = Path("outputs/figures")
METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
LABELS = np.array(data.CLASSES)
STM32_RAM_KB = 512

# one fixed colour per method family (validated palette; every chart also has text labels)
FAMILY_COLOUR = {"CNN": "#2a78d6", "SVM": "#eb6834", "Random Forest": "#1baf7a", "DTW": "#eda100"}
SOURCE_COLOUR = {"Speech Commands": "#6250d6", "MSWC": "#e34948"}
_SOURCE_NAME = {"speech_commands": "Speech Commands", "sc_noise_gain": "Speech Commands",
                "mswc": "MSWC", "mswc_joined": "MSWC", "synthetic": "synthetic"}


def load_train():
    """train.csv + a 'source' column (Speech Commands / MSWC / synthetic), labels, and the 5 folds"""
    train = data.load_train()
    details = data.load_details().set_index("file")
    train = train.join(details[["source"]], on="file")
    train["source"] = train["source"].map(_SOURCE_NAME)
    return train, train["label"].to_numpy(), list(data.get_folds(train))


def load_features(kind, train):
    """'mfcc_stats' (n, 52), 'mfcc' (n, 13, 101) or 'logmel' (n, 40, 101) for every clip of train.
    computed once with shared/features.py, then loaded from cache/<kind>_train_full.npy"""
    fn = {"mfcc_stats": features.mfcc_stats, "mfcc": features.mfcc, "logmel": features.logmel}[kind]
    return features.cached(f"{kind}_train_full",
                           lambda: features.batch(fn, data.load_audio(train, progress=False), progress=False))


def metric_row(y_true, y_pred):
    """the four metrics of this project. 'macro' = computed per class, then a plain average of the 22"""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=data.CLASSES,
                                                 average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r, "macro_f1": f}


def slug(name):
    """'DTW starter (30/class)' -> 'dtw_starter_30_per_class' (for file names)"""
    s = name.lower().replace("/", " per ").replace("(", " ").replace(")", " ")
    return "_".join(s.split())


class CV:
    """collects one model's cross-validation: a score row per fold + the out-of-fold prediction of every clip"""

    def __init__(self, name, family, y):
        self.name, self.family, self.y = name, family, y
        self.rows = []
        self.oof = np.full(len(y), "", dtype=object)    # filled fold by fold
        self.fold_of = np.full(len(y), -1)

    def add(self, k, va, pred, seconds=np.nan):
        self.oof[va], self.fold_of[va] = pred, k
        row = {"model": self.name, "family": self.family, "fold": k, **metric_row(self.y[va], pred),
               "n_train": len(self.y) - len(va), "n_eval": len(va), "seconds": seconds}
        self.rows.append(row)
        print(f"{self.name:26s} fold {k}  accuracy {row['accuracy']:.3f}  macro-P {row['macro_precision']:.3f}"
              f"  macro-R {row['macro_recall']:.3f}  macro-F1 {row['macro_f1']:.3f}  ({seconds:.0f} s)")
        return row

    def table(self):
        t = pd.DataFrame(self.rows)
        return t[["fold", *METRICS]].set_index("fold")

    def summary(self):
        t = self.table()
        return t.agg(["mean", "std"])

    def save(self, cost, member="supanut"):
        """cost: dict with size_kb, size_note, ms_per_clip, params (params may be NaN)"""
        assert (self.fold_of >= 0).all(), "some clips were never in a validation fold"
        OUT.mkdir(parents=True, exist_ok=True)
        s = slug(self.name)
        pd.DataFrame(self.rows).to_csv(OUT / f"{s}_folds.csv", index=False)
        pd.DataFrame({"row": np.arange(len(self.y)), "fold": self.fold_of, "true": self.y, "pred": self.oof}
                     ).to_csv(OUT / f"{s}_oof.csv", index=False)
        pd.DataFrame([{"model": self.name, "family": self.family, **cost}]).to_csv(OUT / f"{s}_cost.csv", index=False)
        # the team's standard results file (read by the comparison script later)
        rows = [{**r, "params": cost.get("params", np.nan), "ms_per_clip": cost["ms_per_clip"]} for r in self.rows]
        evaluate.save_results(rows, s, member, notes="validation, all 5 folds")
        print(f"saved {OUT / s}_folds.csv / _oof.csv / _cost.csv")


def load_all():
    """every saved model -> (fold scores, out-of-fold predictions {model: array}, cost table)"""
    folds = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*_folds.csv"))], ignore_index=True)
    oof = {}
    for p in sorted(OUT.glob("*_oof.csv")):
        o = pd.read_csv(p, keep_default_na=False).sort_values("row")
        name = folds.loc[folds.model.map(slug) == p.name[:-len("_oof.csv")], "model"].iloc[0]
        oof[name] = o["pred"].to_numpy()
    cost = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*_cost.csv"))], ignore_index=True).set_index("model")
    return folds, oof, cost


def save_fig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
