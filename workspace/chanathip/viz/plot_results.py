"""
plot_results.py - result figures for the 6 models, from fold_tables/ (make_fold_tables.py)

    python workspace/chanathip/viz/plot_results.py      -> figures/*.png (1920x1080, 200 dpi)

01_leaderboard.png        test scores of the 6 selected settings
02_cv_vs_test.png         CV mean ± std vs test macro-F1
03_cv_from_folds.png      how each CV score is made: 5 fold scores -> mean
04_settings_<model>.png   every setting tried, 5 folds each, why the winner was chosen
05_confusion_tc_resnet.png  best model, row-normalised confusion matrix (test)
06_per_class_f1.png       per-word F1 on test (models with saved predictions)
07_test_errors.png        wrong test clips per model (count and rate)
08_top_mixups.png         each model's 5 most common mix-ups
09_hard_clips.png         how many models get each test clip wrong; which words fool all of them
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
TABLES, FIGS = ROOT / "fold_tables", ROOT / "figures"
CNN_FINAL = REPO / "workspace/supanut/cnn/final"

# slug -> (name in fold_tables summary, short label, colour). Palette validated for this order (CVD + normal vision).
MODELS = {
    "tc_resnet": ("TC-ResNet (CNN)", "TC-ResNet", "#2a78d6"),
    "ds_cnn": ("DS-CNN (CNN)", "DS-CNN", "#e87ba4"),
    "plain_cnn": ("Plain CNN (CNN)", "Plain CNN", "#008300"),
    "svm": ("SVM", "SVM", "#6250d6"),
    "dtw": ("DTW + 1-NN†", "DTW + 1-NN†", "#eda100"),
    "random_forest": ("Random Forest", "Random Forest", "#1baf7a"),
}
PREDICTIONS = {   # test predictions: file, true column, predicted column
    "tc_resnet": (CNN_FINAL / "tc_resnet/test_predictions.csv", "true", "pred"),
    "ds_cnn": (CNN_FINAL / "ds_cnn/test_predictions.csv", "true", "pred"),
    "plain_cnn": (CNN_FINAL / "plain_cnn/test_predictions.csv", "true", "pred"),
    "svm": (ROOT / "results/svm/test_predictions.csv", "y_true", "y_pred"),
    "random_forest": (ROOT / "results/random_forest/test_predictions.csv", "y_true", "y_pred"),
}
CLASSES = ["move", "pick", "grab", "blue box", "green box", "red box", "black box", "hand", "station", "base",
           "forward", "backward", "left", "right", "place", "drop", "yes", "no", "home", "stop",
           "_unknown_", "_silence_"]
DTW_NOTE = ("† DTW + 1-NN as reported by its owner: CV on class-balanced subsets (20 clips/class per fold), test on a "
            "class-balanced 2,012-clip subset of test.csv.\n   The other 5 models use the full folds and the full "
            "5,782-clip test set, so DTW is not directly comparable.")

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                    "#256abf", "#184f95", "#0d366b"])
WIDE, DPI = (9.6, 5.4), 200
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 13,
    "axes.labelsize": 14, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 12, "ytick.labelsize": 12, "text.color": INK,
    "legend.frameon": False, "legend.fontsize": 12, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def tint(c, a):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * a, g + (1 - g) * a, b + (1 - b) * a)


def title(fig, text, sub=None):
    fig.text(0.012, 0.93, text, fontsize=20, weight="bold")
    if sub:
        fig.text(0.012, 0.875, sub, fontsize=13, color=INK2)


def footnote(fig, text):
    fig.text(0.012, 0.015, text, fontsize=10, color=INK2, va="bottom")


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / name, dpi=DPI)
    plt.close(fig)
    print(f"  wrote figures/{name}")


def load():
    summ = pd.read_csv(TABLES / "summary.csv").set_index("Model")
    data = {}
    for slug, (name, short, colour) in MODELS.items():
        s = summ.loc[name]
        winner = pd.read_csv(TABLES / f"{slug}_folds_winner.csv").set_index("Row")
        data[slug] = {"slug": slug, "short": short, "colour": colour, "summary": s, "winner": winner,
                      "settings": pd.read_csv(TABLES / f"{slug}_all_settings.csv"),
                      "folds": winner.loc[[f"Fold {k}" for k in range(5)], "Macro-F1"].to_numpy(),
                      "cv_mean": winner.loc["Mean", "Macro-F1"], "cv_std": winner.loc["Std", "Macro-F1"],
                      "test": winner.loc["Test (once)"], "dagger": slug == "dtw"}
    return sorted(data.values(), key=lambda m: -m["test"]["Macro-F1"])       # strict order by test macro-F1


# ---------------------------------------------------------------- 1. leaderboard
def leaderboard(models):
    fig = plt.figure(figsize=WIDE)
    title(fig, "Test results of the 6 models", "Best setting of each model (chosen by 5-fold CV), scored once on test.csv")
    ax = fig.add_axes([0.02, 0.17, 0.96, 0.62]); ax.axis("off")
    cols = ["Model", "Best setting", "CV macro-F1", "Test\nmacro-F1", "Test\naccuracy", "Test macro\nprecision",
            "Test macro\nrecall"]
    xs = [0.0, 0.2, 0.47, 0.6, 0.71, 0.82, 0.93]
    metrics = ["Macro-F1", "Accuracy", "Macro precision", "Macro recall"]
    best = {m: max(r["test"][m] for r in models if not r["dagger"]) for m in metrics}
    ys = np.linspace(0.95, 0.04, len(models) + 1)
    for x, c in zip(xs, cols):
        ax.text(x, ys[0], c, weight="bold", color=INK2, fontsize=12, va="center", ha="left" if x < 0.45 else "center")
    ax.plot([0, 1], [ys[0] - 0.075] * 2, color=AXIS, lw=1.2)
    for y, r in zip(ys[1:], models):
        ink = INK2 if r["dagger"] else INK
        ax.scatter([0.01], [y], s=110, color=r["colour"], clip_on=False)
        ax.text(0.03, y, r["short"], fontsize=14, weight="bold", color=ink, va="center")
        ax.text(xs[1], y, r["summary"]["Selected setting"].replace(", max_features", ",\nmax_features"),
                fontsize=10.5, color=ink, va="center", linespacing=1.2)
        ax.text(xs[2], y, f"{r['cv_mean']:.3f} ± {r['cv_std']:.3f}", fontsize=13, color=ink, va="center", ha="center")
        for x, m in zip(xs[3:], metrics):
            v = r["test"][m]
            ax.text(x, y, f"{v:.3f}", fontsize=15, va="center", ha="center", color=ink,
                    weight="bold" if not r["dagger"] and abs(v - best[m]) < 1e-12 else "normal",
                    style="italic" if r["dagger"] else "normal")
        ax.plot([0, 1], [y - 0.075] * 2, color=GRID, lw=0.8)
    footnote(fig, "Bold = best in column. Test: 5,782 clips from speakers never seen in training.\n" + DTW_NOTE)
    save(fig, "01_leaderboard.png")


# ---------------------------------------------------------------- 2. CV vs test
def cv_vs_test(models):
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.25)
    title(fig, "CV score vs final test score", "CV picked the setting; the test score was measured once afterwards")
    w = 0.38
    for i, r in enumerate(models):
        hatch = "//" if r["dagger"] else None
        ax.bar(i - w / 2 - 0.01, r["cv_mean"], w, color=tint(r["colour"], 0.55), edgecolor=r["colour"], lw=1.2,
               hatch=hatch, yerr=r["cv_std"], capsize=4, error_kw={"ecolor": INK2, "lw": 1.3})
        ax.bar(i + w / 2 + 0.01, r["test"]["Macro-F1"], w, color=r["colour"],
               edgecolor=tint(r["colour"], 0.6) if hatch else r["colour"], lw=1.2, hatch=hatch)
        ax.text(i - w / 2 - 0.01, r["cv_mean"] + r["cv_std"] + 0.012, f"{r['cv_mean']:.3f}", ha="center", fontsize=10.5)
        ax.text(i + w / 2 + 0.01, r["test"]["Macro-F1"] + 0.012, f"{r['test']['Macro-F1']:.3f}", ha="center",
                fontsize=10.5, weight="bold")
    ax.set_xticks(range(len(models)), [r["short"] for r in models], fontsize=12.5)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Macro-F1"); ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(facecolor=tint(INK2, 0.55), edgecolor=INK2, label="CV: mean of 5 folds (± std)"),
                       Patch(facecolor=INK2, label="Test (once)")], loc="upper right", ncols=2, bbox_to_anchor=(1, 1.1))
    footnote(fig, DTW_NOTE)
    save(fig, "02_cv_vs_test.png")


# ---------------------------------------------------------------- 3. CV score = mean of 5 folds
def cv_from_folds(models):
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.22)
    title(fig, "How each CV score is computed", "The best setting is trained 5 times; CV score = mean of its 5 fold scores")
    for i, r in enumerate(models):
        f = r["folds"]
        ax.plot([i - 0.28, i + 0.28], [r["cv_mean"]] * 2, color=r["colour"], lw=3, zorder=3)
        ax.scatter(i + np.linspace(-0.2, 0.2, 5), f, s=55, color=tint(r["colour"], 0.3), edgecolor=r["colour"],
                   lw=1.2, zorder=4, hatch="////" if r["dagger"] else None)
        ax.text(i, r["cv_mean"] - 0.035, f"mean {r['cv_mean']:.3f}\n± {r['cv_std']:.3f}", ha="center", va="top",
                fontsize=10.5, color=INK)
    ax.set_xticks(range(len(models)), [r["short"] for r in models], fontsize=12.5)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("CV macro-F1"); ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc=tint(INK2, 0.3), mec=INK2, ms=8,
                                  label="one fold (fold 0 → 4, left to right)"),
                       plt.Line2D([], [], color=INK2, lw=3, label="mean of the 5 folds = CV score")],
              loc="upper right", ncols=2, bbox_to_anchor=(1, 1.1))
    footnote(fig, "y-axis starts at 0.4. Folds are the team's fixed speaker-grouped folds of train.csv (~4,600 clips "
                  "each; DTW† 440).\n† DTW CV used class-balanced subsets (20 clips/class per fold).")
    save(fig, "03_cv_from_folds.png")


# ---------------------------------------------------------------- 4. every setting, per model
def settings(r):
    s = r["settings"]
    n = len(s)
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left={"svm": 0.2, "random_forest": 0.36}.get(r["slug"], 0.27), right=0.97, top=0.8,
                        bottom=0.16 if r["dagger"] else 0.11)
    gap = s["Mean"].iloc[0] - s["Mean"].iloc[1]
    title(fig, f"{r['short']}: all {n} settings tried",
          f"Each row = one setting, 5 folds each. Highest mean wins (lead over runner-up: {gap:.3f})")
    folds = s[[f"Fold {k}" for k in range(5)]].to_numpy()
    y = np.arange(n)[::-1]                                              # rank 1 at the top
    if n > 1:
        ax.axhspan(y[0] - 0.5, y[0] + 0.5, color=tint(r["colour"], 0.85), zorder=0)
    for k in range(5):
        ax.scatter(folds[:, k], y, s=14 if n > 15 else 22, color=MUTED, alpha=0.8, zorder=2, lw=0)
    ax.scatter(s["Mean"], y, s=50 if n > 15 else 80, color=[r["colour"]] + [tint(r["colour"], 0.45)] * (n - 1),
               edgecolor=SURFACE, lw=1, zorder=3)
    labels = [t.replace(" (selected)", "") for t in s["Setting"]]
    ax.set_yticks(y, labels, fontsize=9 if n > 15 else 11)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.text(0.995, y[0] + (0.9 if n > 15 else 0.55), f"selected: {s['Mean'].iloc[0]:.3f} ± {s['Std'].iloc[0]:.3f}",
            ha="right", va="bottom", fontsize=11, weight="bold", color=INK, transform=ax.get_yaxis_transform())
    lo, hi = folds.min(), folds.max()
    pad = (hi - lo) * 0.08 + 0.005
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(-0.7, n - 0.3 + (1.2 if n > 15 else 0.6))
    ax.set_xlabel("CV macro-F1"); ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=MUTED, ms=5, label="one fold"),
                       plt.Line2D([], [], marker="o", ls="", color=r["colour"], ms=8, label="mean of 5 folds")],
              loc="lower right", ncols=2, bbox_to_anchor=(1, 1.0), fontsize=11)
    if r["dagger"]:
        footnote(fig, "100 templates/class is the largest value tried.\n"
                      "† DTW CV used class-balanced subsets (20 clips/class per fold).")
    save(fig, f"04_settings_{r['slug']}.png")


# ---------------------------------------------------------------- 5 / 6. test predictions
def read_preds(slug):
    path, t, p = PREDICTIONS[slug]
    d = pd.read_csv(path)
    return d[t].to_numpy(), d[p].to_numpy()


def confusion(models):
    r = next(m for m in models if m["slug"] == "tc_resnet")
    t, p = read_preds("tc_resnet")
    cm = pd.crosstab(pd.Series(t, name="t"), pd.Series(p, name="p")).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    pct = 100 * cm.div(cm.sum(axis=1), axis=0)
    fig = plt.figure(figsize=(9.6, 9.6))
    ax = fig.add_axes([0.17, 0.15, 0.7, 0.7])
    im = ax.imshow(pct.values, cmap=BLUES, vmin=0, vmax=100)
    ax.set_xticks(range(22), CLASSES, rotation=90, fontsize=11); ax.set_yticks(range(22), CLASSES, fontsize=11)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(22):
        for j in range(22):
            v = pct.iat[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 55 else INK)
    ax.set_xlabel("Predicted word"); ax.set_ylabel("True word")
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.15, 0.02, 0.7])).set_label("% of the true word (row)")
    fig.text(0.02, 0.955, "TC-ResNet: confusion matrix on the test set", fontsize=20, weight="bold")
    fig.text(0.02, 0.92, f"Best model · test macro-F1 {r['test']['Macro-F1']:.3f} · 5,782 clips · cells < 1% blank",
             fontsize=12, color=INK2)
    save(fig, "05_confusion_tc_resnet.png")


def per_word_f1(t, p):
    out = []
    for c in CLASSES:
        tp = np.sum((t == c) & (p == c))
        a, b = tp / max(np.sum(p == c), 1), tp / max(np.sum(t == c), 1)
        out.append(2 * a * b / (a + b) if a + b else 0.0)
    return out


def per_class(models):
    rows = [m for m in models if m["slug"] in PREDICTIONS]
    table = np.array([per_word_f1(*read_preds(m["slug"])) for m in rows])
    for m, f in zip(rows, table):                                       # macro-F1 = mean of the 22 per-word F1
        assert abs(f.mean() - m["test"]["Macro-F1"]) < 1e-9, m["slug"]
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0.16, 0.3, 0.75, 0.5])
    im = ax.imshow(table, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(22), CLASSES, rotation=60, ha="right", fontsize=11.5)
    ax.set_yticks(range(len(rows)), [m["short"] for m in rows], fontsize=13)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(table.shape[0]):
        for j in range(22):
            v = table[i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=9.5,
                    color="white" if v > 0.6 else INK)
    fig.colorbar(im, cax=fig.add_axes([0.925, 0.3, 0.015, 0.5]))
    title(fig, "Per-word F1 on the test set", "Which words each model gets right (1.00 = perfect)")
    footnote(fig, "Macro-F1 = average of these 22 values. DTW + 1-NN not shown: its test predictions were not saved.")
    save(fig, "06_per_class_f1.png")


# ---------------------------------------------------------------- 7-9. errors on the test set
def errors(models):
    """{slug: (true, pred)} for models with saved test predictions, all in test.csv row order"""
    test = pd.read_csv(REPO / "workspace/chanathip/imported_dataset/dataset_v1/test.csv")
    out = {}
    for m in models:
        if m["slug"] not in PREDICTIONS:
            continue
        path, t, p = PREDICTIONS[m["slug"]]
        d = pd.read_csv(path)
        ids = d["file"] if "file" in d else d["sample_id"]
        assert (ids.to_numpy() == test.file.to_numpy()).all(), f"{m['slug']}: not in test.csv order"
        out[m["slug"]] = (d[t].to_numpy(), d[p].to_numpy())
    return out, test


def test_errors(models, err):
    rows = [m for m in models if m["slug"] in err]
    wrong = [int((err[m["slug"]][0] != err[m["slug"]][1]).sum()) for m in rows]
    n = len(err[rows[0]["slug"]][0])
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.15, right=0.95, top=0.8, bottom=0.15)
    title(fig, "How many test clips each model gets wrong", f"Out of {n:,} test clips (speakers never seen in training)")
    y = np.arange(len(rows))[::-1]
    ax.barh(y, wrong, height=0.62, color=[m["colour"] for m in rows])
    for yi, w in zip(y, wrong):
        ax.text(w + n * 0.006, yi, f"{w:,} wrong  ({100 * w / n:.1f}%)", va="center", fontsize=12.5)
    ax.set_yticks(y, [m["short"] for m in rows], fontsize=13)
    ax.set_xlim(0, max(wrong) * 1.3); ax.set_xlabel("Wrong test clips"); ax.grid(axis="y", visible=False)
    footnote(fig, "Error rate = 1 − accuracy. DTW + 1-NN not shown: its test predictions were not saved.")
    save(fig, "07_test_errors.png")


def top_mixups(models, err, k=5):
    rows = [m for m in models if m["slug"] in err]
    fig, axes = plt.subplots(1, len(rows), figsize=WIDE, sharex=True)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.76, bottom=0.14, wspace=0.08)
    title(fig, "Most common mix-ups of each model (test set)",
          f"Top {k} per model: % of the true word's clips predicted as the other word")
    for ax, m in zip(axes, rows):
        t, p = err[m["slug"]]
        cm = pd.crosstab(pd.Series(t, name="t"), pd.Series(p, name="p")).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        pct = 100 * cm.div(cm.sum(axis=1), axis=0)
        pairs = sorted(((pct.at[a, b], cm.at[a, b], cm.loc[a].sum(), a, b) for a in CLASSES for b in CLASSES if a != b),
                       reverse=True)[:k]
        y = np.arange(k)[::-1]
        ax.barh(y, [q[0] for q in pairs], height=0.7, color=tint(m["colour"], 0.35), edgecolor=m["colour"])
        for yi, (v, c, tot, a, b) in zip(y, pairs):
            ax.text(1.5, yi + 0.02, f"{a} → {b}", va="center", fontsize=9.5, color=INK)
            ax.text(v + 1.5, yi - 0.3, f"{v:.0f}%", va="center", fontsize=9, color=INK2)
        ax.set_title(m["short"], fontsize=13, color=INK, loc="left", weight="bold")
        ax.set_yticks([]); ax.grid(axis="y", visible=False)
        for sp in ["left"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_xlim(0, 55)
    fig.text(0.5, 0.05, "% of the true word's test clips", ha="center", fontsize=12, color=INK2)
    footnote(fig, "Word on the left = what was said; word on the right = what the model answered. "
                  "DTW + 1-NN not shown (no saved test predictions).")
    save(fig, "08_top_mixups.png")


def hard_clips(models, err, test):
    slugs = [m["slug"] for m in models if m["slug"] in err]
    n_wrong = sum((err[s][0] != err[s][1]).astype(int) for s in slugs)
    counts = np.bincount(n_wrong, minlength=len(slugs) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.09, right=0.98, top=0.78, bottom=0.2, wspace=0.35)
    title(fig, "Hard clips: how many models get each test clip wrong",
          f"{len(slugs)} models with saved predictions; {counts[-1]} clips fool all of them")
    x = np.arange(len(counts))
    a1.bar(x, counts, color=[tint(INK2, 0.6)] * (len(counts) - 1) + ["#d03b3b"], width=0.7)
    for xi, c in zip(x, counts):
        a1.text(xi, c + counts.max() * 0.015, f"{c:,}", ha="center", fontsize=10.5)
    a1.set_xticks(x, [str(i) for i in x]); a1.set_xlabel("Number of models that got the clip wrong")
    a1.set_ylabel("Test clips"); a1.grid(axis="x", visible=False)
    vc = test[n_wrong == len(slugs)].label.value_counts()
    hard = vc[vc >= vc.iloc[min(5, len(vc) - 1)]][::-1]                 # top words, keeping ties
    total = test.label.value_counts()
    a2.barh(range(len(hard)), hard.values, color="#d03b3b", height=0.65)
    for yi, (w, c) in enumerate(hard.items()):
        a2.text(c + hard.max() * 0.02, yi, f"{c}  ({100 * c / total[w]:.0f}% of {w})", va="center", fontsize=10.5)
    a2.set_yticks(range(len(hard)), hard.index, fontsize=11.5)
    a2.set_xlim(0, hard.max() * 1.75); a2.set_xlabel("Clips wrong for every model"); a2.grid(axis="y", visible=False)
    a2.set_title(f"Which words the {counts[-1]} hardest clips are", fontsize=12.5, loc="left", color=INK)
    footnote(fig, "_unknown_ = any word outside the 22 commands. DTW + 1-NN not included (no saved test predictions).")
    save(fig, "09_hard_clips.png")


def main():
    models = load()
    leaderboard(models)
    cv_vs_test(models)
    cv_from_folds(models)
    for r in models:
        settings(r)
    confusion(models)
    per_class(models)
    err, test = errors(models)
    test_errors(models, err)
    top_mixups(models, err)
    hard_clips(models, err, test)


if __name__ == "__main__":
    main()
