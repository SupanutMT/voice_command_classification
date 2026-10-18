"""
dtw_full_test.py - DTW + 1-NN final test on the FULL test.csv, with predictions saved

The code is ชิง's, copied unchanged from origin/chingching
workspace/paphada/dtw_knn/starter.ipynb (cell A: tools, cell D: final test).
The ONLY change: cell D's line `test = data.small_subset(test, 100, seed=1)` is removed,
so all 5,782 test clips are scored instead of the balanced 2,012-clip subset.

Because the 2,012-clip subset is part of the full test set, the script also re-scores that
subset from the same predictions. It must reproduce ชิง's saved macro-F1 0.569091198663572;
if it does not, the run is not faithful and its numbers must not be used.

    python workspace/chanathip/viz/dtw_full_test.py --limit 100     timing only: first 100 test clips, prints the full-run estimate
    python workspace/chanathip/viz/dtw_full_test.py   full run -> viz/results/dtw/full_test_run/

Needs librosa, soundfile, joblib, tqdm (the team's environment). Data: $VOICE_DATA or --data.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent              # workspace/chanathip/viz
sys.path.insert(0, str(ROOT.parents[1]))            # workspace/ -> the team's shared/ code          # the team's shared/ code (identical on every branch)

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="score only the first N test clips (timing run)")
ap.add_argument("--data", default=os.environ.get("VOICE_DATA"), help="folder that holds train.csv / test.csv")
args = ap.parse_args()
if args.data:
    os.environ["VOICE_DATA"] = args.data

from shared import data, features, evaluate                     # noqa: E402

# ---------------------------------------------------------------- CELL A (unchanged)
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import librosa                                                   # noqa: E402
from joblib import Parallel, delayed                             # noqa: E402
from sklearn.metrics import precision_score, recall_score        # noqa: E402

train = data.load_train()


def seq(x):                                   # same as your starter
    return features.normalise(features.mfcc(x))


def dtw_distance(a, b):                       # same as your starter
    D = librosa.sequence.dtw(a, b, backtrack=False)
    return D[-1, -1] / (a.shape[1] + b.shape[1])


def distances_to_all(q, T):                   # one test clip vs every template
    return np.array([dtw_distance(q, t) for t in T])


def distance_table(Q, T):                     # all test clips; n_jobs=-1 uses all CPU cores
    return np.vstack(Parallel(n_jobs=-1)(delayed(distances_to_all)(q, T) for q in Q))


def to_features(df):                          # same calls as your starter
    return features.batch(seq, data.load_audio(df, progress=False))


# ---------------------------------------------------------------- CELL D (subset line removed)
best_n = 100                                  # chosen in cell C: highest mean CV macro-F1
SUBSET_MACRO_F1 = 0.569091198663572           # ชิง's saved result on small_subset(test, 100, seed=1)

test = data.load_test()
# REMOVED: test = data.small_subset(test, 100, seed=1)
if args.limit:
    test = test.iloc[:args.limit].reset_index(drop=True)

t0 = time.perf_counter()
pool = data.small_subset(train, best_n)          # templates from ALL 5 training folds
T = to_features(pool)
t_templates = time.perf_counter() - t0

t0 = time.perf_counter()
Q = to_features(test)
t_query_feat = time.perf_counter() - t0

t0 = time.perf_counter()
pred = pool.label.to_numpy()[distance_table(Q, T).argmin(axis=1)]
t_dist = time.perf_counter() - t0

n_full = len(data.load_test())
print(f"templates: {len(pool)} clips, features {t_templates:.1f} s")
print(f"queries:   {len(test)} clips, features {t_query_feat:.1f} s, DTW {t_dist:.1f} s "
      f"({1000 * t_dist / len(test):.0f} ms/clip wall-clock, {os.cpu_count()} cores)")

if args.limit:
    per_clip = (t_query_feat + t_dist) / len(test)
    est = t_templates + per_clip * n_full
    print(f"\nESTIMATE for the full run ({n_full:,} clips): {est / 60:.1f} min "
          f"(= {t_templates:.0f} s templates + {per_clip:.3f} s/clip x {n_full:,})")
    sys.exit(0)

s = evaluate.scores(test.label, pred)
final = {"templates_per_class": best_n, "n_templates": len(pool), "n_test": len(test),
         "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
         "precision": precision_score(test.label, pred, average="macro", zero_division=0),
         "recall": recall_score(test.label, pred, average="macro", zero_division=0),
         "seconds_dtw": round(t_dist, 1), "ms_per_clip_wall": 1000 * t_dist / len(test), "cores": os.cpu_count()}

# faithfulness check: re-score ชิง's subset from the same predictions
sub = data.small_subset(data.load_test(), 100, seed=1)
p = pd.Series(pred, index=test.file)
sub_f1 = evaluate.scores(sub.label, p.loc[sub.file].to_numpy())["macro_f1"]
final["subset_macro_f1_check"] = sub_f1
final["subset_reproduced"] = abs(sub_f1 - SUBSET_MACRO_F1) < 1e-9

out = ROOT / "results" / "dtw" / "full_test_run"
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame([final]).to_csv(out / "final_test_full.csv", index=False)
pd.DataFrame({"model": "DTW + 1-NN", "sample_id": test.file, "y_true": test.label, "y_pred": pred}
             ).to_csv(out / "test_predictions.csv", index=False)
print(pd.Series(final).to_string())
print(f"\nsubset check: {sub_f1:.15f} vs saved {SUBSET_MACRO_F1:.15f} -> "
      f"{'REPRODUCED' if final['subset_reproduced'] else 'NOT reproduced - do not use these numbers'}")
print(f"wrote {out}/final_test_full.csv and test_predictions.csv")
