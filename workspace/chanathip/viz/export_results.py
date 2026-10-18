"""
export_results.py - collect every model's saved results into one standard format

Reads teammates' result files from this branch (kim/model-comparison, which merges all their
branches) and checks first that they are byte-identical to the commits audited on 18 Oct 2026.
Teammates' files are only read, never edited. Writes, per model:

    results/<model>/cv_results.csv        one row per setting per fold
    results/<model>/test_results.csv      one row: the selected setting on the test set
    results/<model>/test_predictions.csv  one row per test clip (only if predictions exist)
    results/<model>/sources.json          the exact branch, commit and file behind every column

Rules:
- nothing is re-trained or re-computed except checks; a value that is not in a file stays empty
- the selected setting must be the highest mean CV macro-F1 (group protocol), checked here
- test scores are re-computed from the saved predictions and must match the saved scores

Run:  python workspace/chanathip/viz/export_results.py   (works from any folder)
"""
import ast
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent              # workspace/chanathip/viz
REPO = ROOT.parents[2]                              # repo root (teammates' folders, git)
OUT = ROOT / "results"

# the commits audited on 18 Oct 2026. If a teammate's folder here differs from its audited commit
# (e.g. after merging a newer push), the export stops: re-audit, then update the commit here.
CNN_REF, CNN_DIR = "e891191", "workspace/supanut/cnn"                         # origin/workspace/supanut
KLA_REF, KLA_DIR = "90027ac", "workspace/harris/classical_ml/team_report"     # origin/kla
DTW_REF, DTW_DIR = "d4ec845", "workspace/paphada/dtw_knn"                     # origin/chingching
BRANCH = {CNN_REF: "origin/workspace/supanut", KLA_REF: "origin/kla", DTW_REF: "origin/chingching"}

CLASSES = ["move", "pick", "grab", "blue box", "green box", "red box", "black box", "hand", "station", "base",
           "forward", "backward", "left", "right", "place", "drop", "yes", "no", "home", "stop",
           "_unknown_", "_silence_"]
METRICS = ["macro_f1", "accuracy", "macro_precision", "macro_recall"]
CV_COLS = ["model", "setting_id", "params", "fold", *METRICS, "fit_time_s"]
TEST_COLS = ["model", "setting_id", "params", *METRICS, "fit_time_s", "predict_time_s"]
# extra columns, after the required ones: how big / which evaluation set, and inference speed
CV_EXTRA = ["n_eval", "eval_set"]
TEST_EXTRA = ["ms_per_clip", "n_test", "eval_set", "size_kb"]          # size: KB = 1,024 bytes

FULL_FOLD = "full validation fold"
FULL_TEST = "full test.csv (5,782 clips)"


# ---------------------------------------------------------------- git helpers
def sha(ref):
    return subprocess.check_output(["git", "rev-parse", "--short", ref], cwd=REPO, text=True).strip()


def show(ref, path):
    return (REPO / path).read_bytes()          # working tree; checked against `ref` in check_audited()


def read_csv(ref, path, **kw):
    return pd.read_csv(io.BytesIO(show(ref, path)), **kw)


def ls(ref, path):
    return sorted(str(f.relative_to(REPO)) for f in (REPO / path).rglob("*") if f.is_file())


def src(ref, path):
    return f"{BRANCH[ref]}@{ref}:{path}"


def check_audited():
    for ref, d in [(CNN_REF, CNN_DIR), (KLA_REF, KLA_DIR), (DTW_REF, DTW_DIR)]:
        if not (REPO / d).is_dir():
            raise SystemExit(f"{d} not found under {REPO}")
        changed = subprocess.run(["git", "diff", "--quiet", ref, "--", d], cwd=REPO).returncode
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", d],
                                            cwd=REPO, text=True).strip()
        if changed or untracked:
            raise SystemExit(f"{d} differs from audited commit {ref} ({BRANCH[ref]}). Re-audit before exporting.")


# ---------------------------------------------------------------- metrics (pandas only, for checks)
def scores(y_true, y_pred):
    """accuracy + macro P/R/F1 over the 22 classes (same definition as every teammate's code)"""
    t, p = pd.Series(y_true).to_numpy(), pd.Series(y_pred).to_numpy()
    prec, rec, f1 = [], [], []
    for c in CLASSES:
        tp = np.sum((t == c) & (p == c))
        n_pred, n_true = np.sum(p == c), np.sum(t == c)
        pr = tp / n_pred if n_pred else 0.0
        rc = tp / n_true if n_true else 0.0
        prec.append(pr); rec.append(rc)
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return {"macro_f1": np.mean(f1), "accuracy": np.mean(t == p),
            "macro_precision": np.mean(prec), "macro_recall": np.mean(rec)}


def check_close(a, b, what):
    assert abs(a - b) < 1e-9, f"{what}: {a} != {b}"


def check_selected(cv, setting_id, model):
    best = cv.groupby("setting_id").macro_f1.mean().idxmax()
    assert best == setting_id, f"{model}: highest CV mean is {best}, not the reported {setting_id}"


SLUG = {"CNN": "cnn", "SVM": "svm", "Random Forest": "random_forest", "DTW + 1-NN": "dtw"}


def write(model, cv, test, preds, sources):
    d = OUT / SLUG[model]
    d.mkdir(parents=True, exist_ok=True)
    for c in CV_COLS + CV_EXTRA:
        cv[c] = cv.get(c, np.nan)
    cv[CV_COLS + CV_EXTRA].to_csv(d / "cv_results.csv", index=False)
    test = pd.DataFrame([test])
    for c in TEST_COLS + TEST_EXTRA:
        test[c] = test.get(c, np.nan)
    test[TEST_COLS + TEST_EXTRA].to_csv(d / "test_results.csv", index=False)
    if preds is not None:
        preds[["model", "sample_id", "y_true", "y_pred"]].to_csv(d / "test_predictions.csv", index=False)
    elif (d / "test_predictions.csv").exists():
        (d / "test_predictions.csv").unlink()
    (d / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    n_set = cv.setting_id.nunique()
    print(f"{model:14s} {n_set:2d} settings, {len(cv):3d} CV rows, test macro-F1 {test.macro_f1.iloc[0]:.4f}"
          f"{'' if preds is not None else '  (no test predictions)'}")


# ---------------------------------------------------------------- CNN (mt)
def export_cnn():
    model = "CNN"
    rows = []
    run_dirs = sorted({p.rsplit("/", 1)[0] for p in ls(CNN_REF, CNN_DIR) if "/results/runs/" in p})
    for run in run_dirs:
        cfg = json.loads(show(CNN_REF, f"{run}/config.json"))
        folds = read_csv(CNN_REF, f"{run}/folds.csv")
        assert sorted(folds.fold) == list(range(5)), run
        sid = f"{cfg['model']}/{cfg['name']}"
        for _, f in folds.iterrows():
            rows.append({"model": model, "setting_id": sid, "params": json.dumps(cfg), "fold": int(f.fold),
                         **{m: f[m] for m in METRICS}, "fit_time_s": f.seconds,
                         "n_eval": int(f.n_eval), "eval_set": FULL_FOLD})
    cv = pd.DataFrame(rows)

    final = json.loads(show(CNN_REF, f"{CNN_DIR}/final/final_config.json"))
    design, name = final["model"], final["config"]["name"]
    sid = f"{design}/{name}"
    check_selected(cv, sid, model)
    scores_path = f"{CNN_DIR}/final/{design}/test_scores.csv"
    pred_path = f"{CNN_DIR}/final/{design}/test_predictions.csv"
    ts = read_csv(CNN_REF, scores_path).iloc[0]
    p = read_csv(CNN_REF, pred_path)
    re = scores(p.true, p.pred)
    for m in METRICS:
        check_close(re[m], ts[m], f"CNN test {m}")
    designs = read_csv(CNN_REF, f"{CNN_DIR}/final/comparison.csv").set_index("model")
    n_params = int(designs.loc[design, "params"])
    assert n_params == int(ts.params), "CNN params differ between comparison.csv and test_scores.csv"
    test = {"model": model, "setting_id": sid, "params": json.dumps(final["config"]), **{m: ts[m] for m in METRICS},
            "ms_per_clip": ts.ms_per_clip, "n_test": int(ts.n_eval), "eval_set": FULL_TEST,
            "size_kb": n_params * 4 / 1024}
    preds = pd.DataFrame({"model": model, "sample_id": p.file, "y_true": p.true, "y_pred": p.pred})
    sources = {
        "cv_results (all 4 metrics, fit_time_s, n_eval)": src(CNN_REF, f"{CNN_DIR}/<design>/results/runs/<config>/folds.csv"),
        "cv_results.params": src(CNN_REF, f"{CNN_DIR}/<design>/results/runs/<config>/config.json"),
        "cv_results.fit_time_s note": "column `seconds` = training + predicting the validation fold, GPU (RTX 5060)",
        "selected setting": src(CNN_REF, f"{CNN_DIR}/final/final_config.json"),
        "test_results (4 metrics, ms_per_clip, n_test)": src(CNN_REF, scores_path),
        "test_results.ms_per_clip note": "CPU, one clip at a time, log-mel already computed",
        "test_results.fit_time_s": "not saved (final retrain time not recorded)",
        "test_results.predict_time_s": "not saved",
        "test_predictions": src(CNN_REF, pred_path),
        "test_results.size_kb": f"{n_params:,} params x 4 bytes (float32) / 1024; params from "
        + src(CNN_REF, f"{CNN_DIR}/final/comparison.csv") + " (same value in test_scores.csv)",
        "excluded": "final/prefer/ (picked for model size, not by the protocol)",
        "checks": "selected = highest mean CV macro-F1 of all 24 configs; test metrics re-computed from predictions match",
    }
    write(model, cv, test, preds, sources)


def export_cnn_designs():
    """side table: best config of each of the 3 CNN designs (as saved by mt)"""
    path = f"{CNN_DIR}/final/comparison.csv"
    t = read_csv(CNN_REF, path)
    d = OUT / "cnn"
    t.to_csv(d / "cnn_designs.csv", index=False)
    s = json.loads((d / "sources.json").read_text())
    s["cnn_designs.csv"] = src(CNN_REF, path)
    (d / "sources.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------- SVM and Random Forest (กล้า)
def export_classical(model, grid_file, nested_file, final_name, keys, label):
    grid = read_csv(KLA_REF, f"{KLA_DIR}/{grid_file}")
    nested = read_csv(KLA_REF, f"{KLA_DIR}/{nested_file}").set_index("fold")
    final = read_csv(KLA_REF, f"{KLA_DIR}/final_test_svm_rf.csv").set_index("model").loc[final_name]
    preds_raw = read_csv(KLA_REF, f"{KLA_DIR}/final_test_predictions_svm_rf.csv")

    def value(key, v):                # grid stores numbers and 'sqrt' as text
        try:
            f = float(v)
            return int(f) if f.is_integer() and key != "gamma" else f
        except ValueError:
            return v

    rows, filled = [], []
    for _, g in grid.iterrows():
        params = {k: value(k, g[k]) for k in keys}
        sid = label(params)
        for fold in range(5):
            f1 = g[f"fold {fold}"]
            row = {"model": model, "setting_id": sid, "params": json.dumps(params), "fold": fold, "macro_f1": f1,
                   "n_eval": int(nested.loc[fold, "n_eval"]), "eval_set": FULL_FOLD}
            # nested-CV outer folds hold all 4 metrics, but only where they used this same setting:
            # same macro-F1 to 1e-12 means same model and same predictions
            if abs(nested.loc[fold, "macro_f1"] - f1) < 1e-12:
                row.update({m: nested.loc[fold, m] for m in ["accuracy", "macro_precision", "macro_recall"]})
                filled.append(f"{sid} fold {fold}")
            rows.append(row)
    cv = pd.DataFrame(rows)

    sel = ast.literal_eval(final.setting)          # "{'C': 30, 'gamma': 0.003}"
    sid = label(sel)
    check_selected(cv, sid, model)
    col = {"SVM": "svm", "Random Forest": "random_forest"}[final_name]
    re = scores(preds_raw.label, preds_raw[col])
    for m in METRICS:
        check_close(re[m], final[m], f"{model} test {m}")
    test = {"model": model, "setting_id": sid, "params": json.dumps(sel), **{m: final[m] for m in METRICS},
            "ms_per_clip": final.ms_per_clip, "n_test": int(final.n_test), "eval_set": FULL_TEST,
            "size_kb": final.size_kb}
    preds = pd.DataFrame({"model": model, "sample_id": preds_raw.file, "y_true": preds_raw.label,
                          "y_pred": preds_raw[col]})
    missing = [f"{sid} fold {k}" for k in range(5) if f"{sid} fold {k}" not in filled]
    sources = {
        "cv_results.macro_f1 (every setting, every fold)": src(KLA_REF, f"{KLA_DIR}/{grid_file}"),
        "cv_results accuracy/macro_precision/macro_recall": src(KLA_REF, f"{KLA_DIR}/{nested_file}")
        + " - only folds where the nested-CV outer fold used the same setting (identical macro-F1)",
        "cv_results 4-metric rows filled": filled,
        "cv_results 4-metric rows EMPTY for the selected setting": missing,
        "cv_results.fit_time_s": "not saved",
        "cv_results.n_eval": src(KLA_REF, f"{KLA_DIR}/{nested_file}"),
        "test_results (4 metrics, ms_per_clip, n_test)": src(KLA_REF, f"{KLA_DIR}/final_test_svm_rf.csv"),
        "test_results.ms_per_clip note": "batch predict on precomputed MFCC stats (evaluate.ms_per_clip, 200 clips)",
        "test_results.fit_time_s / predict_time_s": "not saved",
        "test_results.size_kb": src(KLA_REF, f"{KLA_DIR}/final_test_svm_rf.csv")
        + " column size_kb = len(pickle.dumps(model)) / 1024 (pickled scikit-learn pipeline, as reported)",
        "test_predictions": src(KLA_REF, f"{KLA_DIR}/final_test_predictions_svm_rf.csv") + f" (column `{col}`)",
        "checks": "selected = highest mean CV macro-F1 of the grid; test metrics re-computed from predictions match",
    }
    write(model, cv, test, preds, sources)


def svm_label(p):
    return f"C={p['C']:g}, γ={p['gamma']:g}"


def rf_label(p):
    mf = p["max_features"]
    return f"leaf={p['min_samples_leaf']}, mf={mf if isinstance(mf, str) else f'{mf:g}'}"


# ---------------------------------------------------------------- DTW + 1-NN (ชิง)
DTW_SUBSET_CV = "balanced subset, 20 clips/class of the fold"
TEMPLATE_BYTES = 13 * 101 * 4          # one template: 13 MFCC x 101 frames, float32 = 5,252 bytes
DTW_SUBSET_TEST = "balanced 2,012-clip subset of test.csv (up to 100/class)"


def export_dtw():
    model = "DTW + 1-NN"
    cv_path, test_path = f"{DTW_DIR}/results_dtw_cv_by_fold.csv", f"{DTW_DIR}/results_dtw_final_test.csv"
    raw = read_csv(DTW_REF, cv_path)
    cv = pd.DataFrame({
        "model": model, "setting_id": [f"{n} templates/class" for n in raw.templates_per_class],
        "params": [json.dumps({"templates_per_class": int(n), "k": 1}) for n in raw.templates_per_class],
        "fold": raw.fold, "macro_f1": raw.macro_f1, "accuracy": raw.accuracy,
        "macro_precision": raw.precision, "macro_recall": raw.recall,
        "n_eval": raw.n_eval, "eval_set": DTW_SUBSET_CV})
    t = read_csv(DTW_REF, test_path).iloc[0]
    sid = f"{int(t.templates_per_class)} templates/class"
    check_selected(cv, sid, model)
    test = {"model": model, "setting_id": sid, "params": json.dumps({"templates_per_class": int(t.templates_per_class), "k": 1}),
            "macro_f1": t.macro_f1, "accuracy": t.accuracy, "macro_precision": t.precision,
            "macro_recall": t.recall, "n_test": int(t.n_test), "eval_set": DTW_SUBSET_TEST,
            "size_kb": int(t.n_templates) * TEMPLATE_BYTES / 1024}
    cv100 = raw[raw.templates_per_class == int(t.templates_per_class)].memory_kb
    assert abs(cv100.max() - test["size_kb"]) < 1e-6, "DTW size differs from the memory_kb saved by the owner"
    sources = {
        "cv_results (4 metrics, n_eval)": src(DTW_REF, cv_path) + " (columns precision/recall = macro precision/recall)",
        "cv_results.eval_set": "each validation fold reduced to a balanced subset of 20 clips/class (about 440 clips)",
        "cv_results.fit_time_s": "not applicable (no training step), left empty",
        "test_results (4 metrics, n_test)": src(DTW_REF, test_path),
        "test_results.eval_set": "small_subset(test, 100, seed=1) = 2,012 clips, NOT the full 5,782-clip test set",
        "test_results.ms_per_clip": "not measured on test (CV timings are on one laptop core), left empty",
        "test_results.size_kb": f"{int(t.n_templates):,} templates (n_templates in " + src(DTW_REF, test_path)
        + f") x {TEMPLATE_BYTES:,} bytes (13 MFCC x 101 frames x 4 bytes float32) / 1024; equals memory_kb "
        "for 100/class in results_dtw_cv_by_fold.csv",
        "test_predictions": "not saved - pending the full-test rerun (dtw_full_test.py)",
        "checks": "selected = highest mean CV macro-F1 (100/class, the largest value tried)",
    }
    write(model, cv, test, None, sources)


if __name__ == "__main__":
    check_audited()
    export_cnn()
    export_cnn_designs()
    export_classical("SVM", "svm_grid_5fold.csv", "svm_tuned_nested_cv_folds.csv", "SVM", ["C", "gamma"], svm_label)
    export_classical("Random Forest", "rf_grid_5fold.csv", "random_forest_tuned_nested_cv_folds.csv",
                     "Random Forest", ["min_samples_leaf", "max_features"], rf_label)
    export_dtw()
