"""
make_fold_tables.py - "where the number comes from" tables for the 6 models

Models: TC-ResNet, DS-CNN, Plain CNN (mt's 3 CNN designs, each selected and tested on its own),
SVM, Random Forest (กล้า), DTW + 1-NN (ชิง).

Stage A (selection): every setting gets 5-fold CV; CV score = mean of the 5 folds; highest mean wins.
Stage B (final test): the winner is retrained on all train data and scored once on test.csv.

Reads results/<model>/ (export_results.py) and mt's per-design final/ files. DTW stays as ชิง reported it (balanced-subset CV,
2,012-clip test). Writes fold_tables/*.csv and fold_tables.md.

    python workspace/chanathip/viz/make_fold_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
RES, OUT = ROOT / "results", ROOT / "fold_tables"
CNN_DIR = "workspace/supanut/cnn"
METRICS = ["macro_f1", "accuracy", "macro_precision", "macro_recall"]
NAMES = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "macro_precision": "Macro precision",
         "macro_recall": "Macro recall"}
CLASSES = ["move", "pick", "grab", "blue box", "green box", "red box", "black box", "hand", "station", "base",
           "forward", "backward", "left", "right", "place", "drop", "yes", "no", "home", "stop",
           "_unknown_", "_silence_"]
DTW_NOTE = ("† DTW as reported by ชิง: CV on class-balanced subsets (20 clips/class per validation fold), "
            "test on a class-balanced 2,012-clip subset of test.csv. Not directly comparable with the other models.")

# slug -> (label, where the reported CV mean of the selected setting is, commit, decimals it was saved with)
MODELS = {
    "tc_resnet": ("TC-ResNet (CNN)", f"{CNN_DIR}/tc_resnet/results/summary.csv", "e891191", 4),
    "ds_cnn": ("DS-CNN (CNN)", f"{CNN_DIR}/ds_cnn/results/summary.csv", "e891191", 4),
    "plain_cnn": ("Plain CNN (CNN)", f"{CNN_DIR}/plain_cnn/results/summary.csv", "e891191", 4),
    "svm": ("SVM", "workspace/harris/classical_ml/team_report/svm_grid_5fold.csv", "a82841c", 12),
    "random_forest": ("Random Forest", "workspace/harris/classical_ml/team_report/rf_grid_5fold.csv", "a82841c", 12),
    "dtw": ("DTW + 1-NN†", "workspace/paphada/dtw_knn/results_dtw_cv_summary.csv", "d4ec845", 4),
}
DESIGNS = ("tc_resnet", "ds_cnn", "plain_cnn")


def scores(t, p):
    t, p = np.asarray(t), np.asarray(p)
    pr, rc, f1 = [], [], []
    for c in CLASSES:
        tp = np.sum((t == c) & (p == c))
        a, b = tp / max(np.sum(p == c), 1), tp / max(np.sum(t == c), 1)
        pr.append(a); rc.append(b); f1.append(2 * a * b / (a + b) if a + b else 0.0)
    return {"macro_f1": np.mean(f1), "accuracy": np.mean(t == p), "macro_precision": np.mean(pr),
            "macro_recall": np.mean(rc)}


def load(slug):
    """-> cv rows (all settings), test row (dict), source strings, reported CV mean of the selected setting"""
    label, rep_path, commit, nd = MODELS[slug]
    if slug in DESIGNS:
        cv = pd.read_csv(RES / "cnn" / "cv_results.csv")
        cv = cv[[json.loads(p)["model"] == slug for p in cv.params]]
        best = json.loads((REPO / CNN_DIR / "final" / slug / "best_config.json").read_text())
        name = best["config"]["name"]
        ts = pd.read_csv(REPO / CNN_DIR / "final" / slug / "test_scores.csv").iloc[0]
        pred = pd.read_csv(REPO / CNN_DIR / "final" / slug / "test_predictions.csv")
        re = scores(pred.true, pred.pred)
        assert all(abs(re[m] - ts[m]) < 1e-9 for m in METRICS), f"{slug}: test scores != predictions"
        test = {**{m: ts[m] for m in METRICS}, "n_test": int(ts.n_eval), "setting_id": f"{slug}/{name}"}
        summ = pd.read_csv(REPO / rep_path)
        reported = summ.loc[summ.config == name, "macro_f1_mean"].iloc[0]
        src = {"cv": f"origin/workspace/supanut@e891191:{CNN_DIR}/{slug}/results/runs/<config>/folds.csv",
               "test": f"origin/workspace/supanut@e891191:{CNN_DIR}/final/{slug}/test_scores.csv "
                       f"(re-computed from test_predictions.csv: match)"}
        return cv, test, src, reported

    cv = pd.read_csv(RES / slug / "cv_results.csv")
    t = pd.read_csv(RES / slug / "test_results.csv").iloc[0]
    s = json.loads((RES / slug / "sources.json").read_text())
    test = {**{m: t[m] for m in METRICS}, "n_test": int(t.n_test), "setting_id": t.setting_id}
    rep = pd.read_csv(REPO / rep_path, header=None if slug == "dtw" else 0)
    if slug == "svm":
        reported = rep.loc[(rep.C == 30) & (rep.gamma == 0.003), "mean"].iloc[0]
    elif slug == "random_forest":
        reported = rep.loc[(rep.min_samples_leaf == 2) & (rep.max_features.astype(str) == "0.4"), "mean"].iloc[0]
    else:
        reported = float(rep[rep[0].astype(str) == "100"].iloc[0, 3])       # 2-row header: col 3 = macro_f1 mean
    cv_src = s.get("cv_results (4 metrics, n_eval)") or s.get("cv_results (4 metrics, every setting, every fold)")
    src = {"cv": cv_src, "test": s.get("test_results (4 metrics, ms_per_clip, n_test)") or s.get("test_results (4 metrics, n_test)")}
    return cv, test, src, reported


def setting_name(params):
    p = json.loads(params)
    if "width" in p:
        name = f"w{p['width']} d{p['depth']} lr{p['lr']:g}"
        name += f" dropout{p['dropout']:g}" if p["dropout"] != 0.2 else ""
        return name + (" +aug" if p["aug"] else "")
    if "C" in p:
        return f"C={p['C']:g}, γ={p['gamma']:g}"
    if "min_samples_leaf" in p:
        return f"min_samples_leaf={p['min_samples_leaf']}, max_features={p['max_features']}"
    return f"{p['templates_per_class']} templates/class"


def fmt(v):
    return "" if pd.isna(v) else f"{v:.3f}"


def md_table(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    for old in list(OUT.glob("*_top_settings.csv")) + list(OUT.glob("*_folds.csv")):   # older layouts
        old.unlink(missing_ok=True)
    md = ["# Where the numbers come from: 5-fold CV of every setting, then one final test", "",
          "Six models: the 3 CNN designs (TC-ResNet, DS-CNN, Plain CNN), SVM, Random Forest, DTW + 1-NN.", "",
          "**Stage A, selection.** Every setting is trained and scored 5 times (5-fold CV, the team's fixed "
          "speaker-grouped folds). Its CV score is the mean of the 5 fold scores. Within each model, the setting "
          "with the highest mean CV macro-F1 wins.", "",
          "**Stage B, final test.** The winning setting is retrained on all of train.csv and scored once on test.csv.",
          "", "Std = sample standard deviation (n − 1) over the 5 folds. All values rounded to 3 decimals.", ""]
    summary_rows, empty = [], []

    for slug, (label, rep_path, commit, nd) in MODELS.items():
        cv, test, src, reported = load(slug)
        sel = cv[cv.setting_id == test["setting_id"]].sort_values("fold").reset_index(drop=True)
        assert list(sel.fold) == [0, 1, 2, 3, 4], f"{slug}: selected setting needs folds 0-4"
        sel_name = setting_name(sel.params.iloc[0])

        # ---------------- 1. fold table
        complete = {m: sel[m].notna().all() for m in METRICS}
        rows = [{"Row": f"Fold {int(r.fold)}", **{NAMES[m]: r[m] for m in METRICS}, "Clips scored": int(r.n_eval)}
                for _, r in sel.iterrows()]
        rows.append({"Row": "Mean", **{NAMES[m]: sel[m].mean() if complete[m] else np.nan for m in METRICS},
                     "Clips scored": ""})
        rows.append({"Row": "Std", **{NAMES[m]: sel[m].std(ddof=1) if complete[m] else np.nan for m in METRICS},
                     "Clips scored": ""})
        rows.append({"Row": "Test (once)", **{NAMES[m]: test[m] for m in METRICS}, "Clips scored": test["n_test"]})
        folds_df = pd.DataFrame(rows)
        folds_df.to_csv(OUT / f"{slug}_folds_winner.csv", index=False)

        ours = sel.macro_f1.mean()
        assert round(ours, nd) == round(reported, nd), f"{slug}: fold mean {ours} != reported {reported}"

        gaps = [m for m in METRICS if not complete[m]]
        if gaps:
            missing = sel.loc[sel[gaps[0]].isna(), "fold"].tolist()
            empty.append(f"{label} fold {missing}: {', '.join(NAMES[m] for m in gaps)} empty, so their Mean/Std "
                         f"are empty too.")

        # ---------------- 2. every setting, ranked
        g = cv.groupby("setting_id").macro_f1
        top = pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=1)}).sort_values("mean", ascending=False)
        n_settings = len(top)
        assert top.index[0] == test["setting_id"], f"{slug}: winner is not the tested setting"
        gap = top["mean"].iloc[0] - top["mean"].iloc[1]
        trows = []
        for rank, (sid, r) in enumerate(top.iterrows(), 1):
            f = cv[cv.setting_id == sid].sort_values("fold")
            trows.append({"Rank": rank, "Setting": setting_name(f.params.iloc[0]) + (" (selected)" if rank == 1 else ""),
                          **{f"Fold {int(k)}": v for k, v in zip(f.fold, f.macro_f1)},
                          "Mean": r["mean"], "Std": r["std"]})
        top_df = pd.DataFrame(trows)
        top_df.to_csv(OUT / f"{slug}_all_settings.csv", index=False)

        # ---------------- 3. every setting: mean ± std of all 4 metrics (same ranking)
        mrows = []
        for rank, sid in enumerate(top.index, 1):
            f = cv[cv.setting_id == sid]
            row = {"Rank": rank, "Setting": setting_name(f.params.iloc[0]) + (" (selected)" if rank == 1 else "")}
            for m in METRICS:
                full = f[m].notna().all()
                row[f"{NAMES[m]} mean"] = f[m].mean() if full else np.nan
                row[f"{NAMES[m]} std"] = f[m].std(ddof=1) if full else np.nan
            mrows.append(row)
        means_df = pd.DataFrame(mrows)
        means_df.to_csv(OUT / f"{slug}_all_settings_metric_means.csv", index=False)

        # ---------------- markdown
        srcline = f"Sources: folds from {src['cv']}. Test row from {src['test']}."
        md += [f"## {label}", "",
               f"Selected setting: **{sel_name}** (highest mean CV macro-F1 of {n_settings} settings).", "",
               f"### Stage A: all {n_settings} settings, 5 fold macro-F1 scores, mean, std (ranked by mean)", "",
               md_table(top_df), "", f"Winner − runner-up: {gap:.3f} macro-F1. Sources: {src['cv']}.", "",
               f"### All {n_settings} settings: mean ± std of every metric over the 5 folds (same ranking)", "",
               md_table(means_df), "",
               "### Selected setting: all 4 metrics per fold, then the final test (Stage B)", "",
               md_table(folds_df), "", srcline,
               f"Check: fold mean macro-F1 {ours:.4f} = reported CV mean {reported:.4f} ({rep_path} @ {commit})."]
        if slug == "dtw":
            md += ["", DTW_NOTE]
        md += [""]

        summary_rows.append({"Model": label, "Selected setting": sel_name, "Settings tried": n_settings,
                             "CV macro-F1 (mean ± std)": f"{ours:.3f} ± {sel.macro_f1.std(ddof=1):.3f}",
                             "Test macro-F1": test["macro_f1"], "Test accuracy": test["accuracy"],
                             "Test macro precision": test["macro_precision"], "Test macro recall": test["macro_recall"],
                             "Test clips": f"{test['n_test']:,}"})

    # ---------------- 3. summary
    summary = pd.DataFrame(summary_rows).sort_values("Test macro-F1", ascending=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    md += ["## Summary across the 6 models", "", md_table(summary), "",
           "Sources: CV from each model's fold table above. Test: CNN designs from mt's "
           f"{CNN_DIR}/final/<design>/test_scores.csv @ e891191; SVM/RF from กล้า's final_test_svm_rf.csv @ a82841c; "
           "DTW from ชิง's results_dtw_final_test.csv @ d4ec845.", "", DTW_NOTE, "", "## Still empty", ""]
    md += [f"- {e}" for e in empty] or ["- Nothing: every cell above is filled."]
    text = "\n".join(md) + "\n"
    (OUT / "fold_tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
