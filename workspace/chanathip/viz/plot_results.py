"""
plot_results.py - every comparison chart for the slides, from results/<model>/

    python workspace/chanathip/viz/plot_results.py    reads viz/results/*/, writes viz/figures/*.png, prints a markdown summary

Inputs per model folder (written by export_results.py, or by hand in the same format):
cv_results.csv, test_results.csv, test_predictions.csv (optional), sources.json (optional).
A missing model folder or a missing file is skipped with a note; nothing is invented.

Charts (1920x1080-friendly, 200 dpi, one fixed color per model everywhere):
    01_leaderboard.png          test metrics table, sorted by macro-F1, best per column bold
    02_cv_vs_test.png           CV mean +- std vs test macro-F1
    03_sweep_<model>.png        every setting: fold scores, mean, selected setting
    04_fold_boxplot.png         5 fold macro-F1 of each selected setting
    05_confusion_<winner>.png   row-normalised confusion matrix of the best model
    05_confusion_grid.png       2x2 grid, all models
    06_per_class_f1.png         per-class test F1, models x classes
    07_f1_vs_inference.png      test macro-F1 vs inference ms/clip (log x)
    08_cnn_designs.png          best config of each CNN design (side table)
    09_f1_vs_size.png           test macro-F1 vs model size (log x), STM32 RAM line at 512 KB
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

# ---------------------------------------------------------------- one look for every chart
MODELS = {  # folder -> (display name, color). Color follows the model, never its rank.
    "cnn": ("CNN", "#2a78d6"),
    "svm": ("SVM", "#eb6834"),
    "random_forest": ("Random Forest", "#1baf7a"),
    "dtw": ("DTW + 1-NN", "#eda100"),
}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                    "#256abf", "#184f95", "#0d366b"])
CLASSES = ["move", "pick", "grab", "blue box", "green box", "red box", "black box", "hand", "station", "base",
           "forward", "backward", "left", "right", "place", "drop", "yes", "no", "home", "stop",
           "_unknown_", "_silence_"]
METRICS = ["macro_f1", "accuracy", "macro_precision", "macro_recall"]
METRIC_NAMES = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "macro_precision": "Macro precision",
                "macro_recall": "Macro recall"}
DTW_CAVEAT = ("† DTW + 1-NN was evaluated on class-balanced subsets (CV: 20 clips/class per fold; "
              "test: 2,012 clips).\n   The other models use the full folds and the full 5,782-clip test set. "
              "DTW's scores are not directly comparable.")
CV_ONLY_CAVEAT = ("† {names}: CV was run on class-balanced subsets of each validation fold (20 clips/class), "
                  "not the full folds.\n   CV scores are not directly comparable; test scores use the full "
                  "5,782-clip test set.")


def caveat(rows):
    """footnote text for the models in `rows` that are not fully comparable ('' if none)"""
    both = [r for r in rows if not r["cv_comparable"] and not r["test_comparable"]]
    cv_only = [r for r in rows if not r["cv_comparable"] and r["test_comparable"]]
    if both:
        return DTW_CAVEAT
    if cv_only:
        return CV_ONLY_CAVEAT.format(names=", ".join(r["name"] for r in cv_only))
    return ""
WIDE, TALL = (9.6, 5.4), (9.6, 9.6)
DPI = 200

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 13,
    "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
    "axes.labelsize": 14, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "text.color": INK, "legend.frameon": False,
    "legend.fontsize": 12, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def tint(color, amount):
    """mix a color with white (amount 0 = color, 1 = white)"""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=DPI)
    plt.close(fig)
    print(f"  wrote figures/{name}")


def footnote(fig, text, y=0.015):
    fig.text(0.012, y, text, fontsize=10, color=INK2, va="bottom", ha="left")


# ---------------------------------------------------------------- load
def load():
    data = {}
    for slug, (name, color) in MODELS.items():
        d = RESULTS / slug
        if not (d / "cv_results.csv").exists() or not (d / "test_results.csv").exists():
            print(f"  skip {name}: results/{slug}/ missing or incomplete")
            continue
        m = {"name": name, "color": color, "slug": slug,
             "cv": pd.read_csv(d / "cv_results.csv"), "test": pd.read_csv(d / "test_results.csv").iloc[0],
             "preds": pd.read_csv(d / "test_predictions.csv") if (d / "test_predictions.csv").exists() else None,
             "sources": json.loads((d / "sources.json").read_text()) if (d / "sources.json").exists() else {}}
        sel = m["cv"][m["cv"].setting_id == m["test"].setting_id]
        assert len(sel) == 5, f"{name}: selected setting has {len(sel)} CV folds"
        m["sel"] = sel.sort_values("fold")
        m["params"] = json.loads(m["test"].params) if isinstance(m["test"].params, str) else {}
        m["cv_comparable"] = m["cv"].eval_set.astype(str).str.startswith("full").all()      # full folds
        m["test_comparable"] = str(m["test"].eval_set).startswith("full")                    # full test.csv
        m["mark"] = "" if m["cv_comparable"] and m["test_comparable"] else "†"
        data[slug] = m
    return data


def ranked(data):
    """models by test macro-F1 (strict; non-comparable ones keep their † mark)"""
    return sorted(data.values(), key=lambda m: -m["test"].macro_f1)


def per_class_f1(preds):
    t, p = preds.y_true.to_numpy(), preds.y_pred.to_numpy()
    out = {}
    for c in CLASSES:
        tp = np.sum((t == c) & (p == c))
        pr = tp / max(np.sum(p == c), 1)
        rc = tp / max(np.sum(t == c), 1)
        out[c] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return pd.Series(out)


def confusion_pct(preds):
    cm = pd.crosstab(preds.y_true, preds.y_pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    return 100 * cm.div(cm.sum(axis=1).replace(0, 1), axis=0)


# ---------------------------------------------------------------- 1. leaderboard
def leaderboard(data):
    rows = ranked(data)
    cols = ["Model", "Test set", "Macro-F1", "Accuracy", "Macro\nprecision", "Macro\nrecall"]
    xs = [0.02, 0.29, 0.53, 0.66, 0.79, 0.92]
    best = {m: max(r["test"][m] for r in rows if r["test_comparable"]) for m in METRICS}
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0.03, 0.17, 0.94, 0.66]); ax.axis("off")
    fig.text(0.03, 0.9, "Test-set leaderboard", fontsize=22, weight="bold")
    fig.text(0.03, 0.85, "Selected setting of each model, trained on all of train.csv, scored once on test",
             fontsize=13, color=INK2)
    n = len(rows) + 1
    ys = np.linspace(0.92, 0.08, n)
    for x, c in zip(xs, cols):
        ax.text(x, ys[0], c, fontsize=13, color=INK2, weight="bold", va="center",
                ha="left" if x < 0.4 else "center", transform=ax.transAxes)
    ax.plot([0, 1], [ys[0] - 0.08] * 2, color=AXIS, lw=1.2, transform=ax.transAxes)
    for y, r in zip(ys[1:], rows):
        t = r["test"]
        ink = INK if r["test_comparable"] else INK2
        ax.scatter([xs[0] + 0.008], [y], s=150, color=r["color"], transform=ax.transAxes, clip_on=False)
        ax.text(xs[0] + 0.03, y, r["name"] + r["mark"], fontsize=16, weight="bold", color=ink, va="center",
                transform=ax.transAxes)
        ax.text(xs[1], y, f"{int(t.n_test):,} clips" + ("" if r["test_comparable"] else "\nbalanced subset"),
                fontsize=12, color=ink, va="center", linespacing=1.3, transform=ax.transAxes)
        for x, m in zip(xs[2:], METRICS):
            is_best = r["test_comparable"] and abs(t[m] - best[m]) < 1e-12
            ax.text(x, y, f"{t[m]:.3f}", fontsize=17, ha="center", va="center", color=ink,
                    weight="bold" if is_best else "normal", style="normal" if r["test_comparable"] else "italic",
                    transform=ax.transAxes)
        ax.plot([0, 1], [y - 0.09] * 2, color=GRID, lw=0.8, transform=ax.transAxes)
    note = "Bold = best in column (among models scored on the full test set)."
    if caveat(rows):
        note += "\n" + caveat(rows)
    footnote(fig, note)
    save(fig, "01_leaderboard.png")


# ---------------------------------------------------------------- 2. CV vs test
def cv_vs_test(data):
    rows = ranked(data)
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.24 if caveat(rows) else 0.12)
    w = 0.36
    for i, r in enumerate(rows):
        cv_mean, cv_std = r["sel"].macro_f1.mean(), r["sel"].macro_f1.std()
        b1 = ax.bar(i - w / 2 - 0.01, cv_mean, w, color=tint(r["color"], 0.55), edgecolor=r["color"], lw=1.2,
                    hatch=None if r["cv_comparable"] else "//", yerr=cv_std, capsize=5, error_kw={"ecolor": INK2, "lw": 1.4})
        b2 = ax.bar(i + w / 2 + 0.01, r["test"].macro_f1, w, color=r["color"],
                    edgecolor=r["color"] if r["test_comparable"] else tint(r["color"], 0.6), lw=1.2,
                    hatch=None if r["test_comparable"] else "//")
        ax.text(i - w / 2 - 0.01, cv_mean + cv_std + 0.015, f"{cv_mean:.3f}\n±{cv_std:.3f}", ha="center",
                va="bottom", fontsize=11, color=INK)
        ax.text(i + w / 2 + 0.01, r["test"].macro_f1 + 0.015, f"{r['test'].macro_f1:.3f}", ha="center",
                va="bottom", fontsize=11, color=INK, weight="bold")
    ax.set_xticks(range(len(rows)), [r["name"] + r["mark"] for r in rows], fontsize=14)
    for i, r in enumerate(rows):
        if not r["test_comparable"]:
            ax.text(i, -0.115, f"test: balanced {int(r['test'].n_test):,}-clip subset", ha="center", va="top",
                    fontsize=11, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.08); ax.set_ylabel("Macro-F1"); ax.grid(axis="x", visible=False)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(handles=[Patch(facecolor=tint(INK2, 0.55), edgecolor=INK2, label="CV mean ± std (5 folds)"),
                       Patch(facecolor=INK2, edgecolor=INK2, label="Test (once)")],
              loc="upper right", ncols=2, bbox_to_anchor=(1, 1.1))
    ax.set_title("Cross-validation vs test macro-F1", pad=30)
    if caveat(rows):
        footnote(fig, caveat(rows))
    save(fig, "02_cv_vs_test.png")


# ---------------------------------------------------------------- 3. sweep per model
def sweep_layout(m):
    """-> list of (group label, [(setting_id, tick label)]) in plotting order"""
    cv = m["cv"]
    means = cv.groupby("setting_id").macro_f1.mean()
    params = cv.drop_duplicates("setting_id").set_index("setting_id").params.map(json.loads)
    if m["slug"] == "cnn":
        groups = {}
        for sid, p in params.items():
            groups.setdefault(p["model"], []).append(sid)
        names = {"tc_resnet": "TC-ResNet", "ds_cnn": "DS-CNN", "plain_cnn": "Plain CNN"}

        def tick(p):
            t = f"w{p['width']} d{p['depth']} lr{p['lr']:g}"
            if p["dropout"] != 0.2:
                t += f" do{p['dropout']:g}"
            return t + (" +aug" if p["aug"] else "")
        order = sorted(groups, key=lambda g: -means[groups[g]].max())
        return [(names.get(g, g), [(s, tick(params[s])) for s in sorted(groups[g], key=lambda s: -means[s])])
                for g in order]
    if m["slug"] == "svm":
        out = []
        for C in sorted({p["C"] for p in params}):
            sids = sorted([s for s, p in params.items() if p["C"] == C], key=lambda s: params[s]["gamma"])
            out.append((f"C = {C:g}", [(s, f"{params[s]['gamma']:g}") for s in sids]))
        return out
    if m["slug"] == "random_forest":
        mf_order = {"sqrt": 0}
        out = []
        for leaf in sorted({p["min_samples_leaf"] for p in params}):
            sids = sorted([s for s, p in params.items() if p["min_samples_leaf"] == leaf],
                          key=lambda s: (mf_order.get(params[s]["max_features"], 1), str(params[s]["max_features"])))
            out.append((f"min_samples_leaf = {leaf}", [(s, str(params[s]["max_features"])) for s in sids]))
        return out
    if m["slug"] == "dtw":
        sids = sorted(params.index, key=lambda s: params[s]["templates_per_class"])
        return [("templates per class (1-NN)", [(s, str(params[s]["templates_per_class"])) for s in sids])]
    return [("settings", [(s, s) for s in means.sort_values(ascending=False).index])]


def sweep(m):
    cv, sel_id = m["cv"], m["test"].setting_id
    layout = sweep_layout(m)
    n = sum(len(g[1]) for g in layout)
    long_ticks = m["slug"] == "cnn"
    xlabel = {"svm": "gamma (γ), grouped by C", "random_forest": "max_features, grouped by min_samples_leaf",
              "dtw": "templates per class", "cnn": ""}.get(m["slug"], "setting")
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82,
                        bottom=(0.4 if long_ticks else 0.2) + (0.1 if caveat([m]) else 0)
                        + (0.04 if m["slug"] in ("cnn", "dtw") else 0))
    rng = np.random.default_rng(0)
    x, ticks, labels = 0, [], []
    for gi, (glabel, items) in enumerate(layout):
        xs, ms = [], []
        for sid, lab in items:
            f = cv[cv.setting_id == sid].macro_f1.to_numpy()
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(f)), f, s=16, color=MUTED, alpha=0.8, zorder=2, lw=0)
            xs.append(x); ms.append(f.mean()); ticks.append(x); labels.append(lab)
            if sid == sel_id:
                ax.scatter([x], [f.mean()], s=320, facecolor="none", edgecolor=INK, lw=2, zorder=5)
                ax.annotate(f"selected\n{f.mean():.3f} ± {f.std(ddof=1):.3f}", (x, f.mean()), xytext=(0, 26),
                            textcoords="offset points", ha="center", va="bottom", fontsize=12, weight="bold",
                            arrowprops={"arrowstyle": "-", "color": INK, "lw": 1})
            x += 1
        ax.plot(xs, ms, color=m["color"], lw=2, zorder=3)
        ax.scatter(xs, ms, s=64, color=m["color"], edgecolor=SURFACE, lw=1.5, zorder=4)
        ax.text(np.mean(xs), 1.0, glabel, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=12, color=INK2, weight="bold")
        if gi < len(layout) - 1:
            ax.axvline(x - 0.5, color=AXIS, lw=1, zorder=1)
    rot = 90 if long_ticks else 45 if n > 15 else 0
    ax.set_xticks(ticks, labels, rotation=rot, ha="center" if rot in (0, 90) else "right",
                  rotation_mode="anchor" if rot == 45 else "default", fontsize=10 if long_ticks else 11 if n > 12 else 13)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_xlim(-0.6, n - 0.4)
    lo = cv.macro_f1.min(); hi = cv.macro_f1.max()
    pad = (hi - lo) * 0.12 + 0.01
    ax.set_ylim(lo - pad, hi + pad * 3.2)
    ax.set_ylabel("CV macro-F1 (5 folds)"); ax.grid(axis="x", visible=False)
    title = f"{m['name']}{m['mark']}: every setting, 5-fold CV"
    fig.suptitle(title, x=0.012, y=0.975, ha="left", fontsize=18, weight="bold")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=MUTED, ms=5, label="one fold"),
                       plt.Line2D([], [], marker="o", color=m["color"], lw=2, ms=8, label="mean of 5 folds"),
                       plt.Line2D([], [], marker="o", ls="", mfc="none", mec=INK, mew=2, ms=14,
                                  label="selected (highest mean)")],
              loc="lower left", bbox_to_anchor=(0, 1.07), ncols=3, fontsize=11)
    note = ""
    if m["slug"] == "dtw":
        note = "100 templates/class is the largest value tried; scores still rise with more templates.\n"
    if m["slug"] == "cnn":
        note = ("w = width, d = depth, lr = learning rate, do = dropout (0.2 if not shown), +aug = augmentation.\n"
                "24 configs over 3 designs (staged search, not a full grid); 30 epochs, batch 128.\n")
    note += caveat([m])
    if note:
        footnote(fig, note.rstrip())
    save(fig, f"03_sweep_{m['slug']}.png")


# ---------------------------------------------------------------- 4. fold box plot
def boxplot(data):
    rows = ranked(data)
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.2 if caveat(rows) else 0.12)
    rng = np.random.default_rng(1)
    for i, r in enumerate(rows):
        f = r["sel"].macro_f1.to_numpy()
        bp = ax.boxplot([f], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "lw": 2}, whiskerprops={"color": INK2, "lw": 1.4},
                        capprops={"color": INK2, "lw": 1.4})
        bp["boxes"][0].set(facecolor=tint(r["color"], 0.55), edgecolor=r["color"], lw=1.6,
                           hatch=None if r["cv_comparable"] else "//")
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(f)), f, s=40, color=r["color"], edgecolor=SURFACE, lw=1,
                   zorder=4)
        ax.text(i + 0.3, np.median(f), f"mean {f.mean():.3f}\nstd {f.std(ddof=1):.3f}", va="center", fontsize=11,
                color=INK2)
    ax.set_xticks(range(len(rows)), [r["name"] + r["mark"] for r in rows], fontsize=14)
    ax.set_xlim(-0.5, len(rows) - 0.2)
    ax.set_ylim(0.4, 1.0); ax.set_ylabel("Macro-F1 per fold"); ax.grid(axis="x", visible=False)
    ax.set_title("Fold-to-fold spread of each selected setting (5-fold CV)")
    note = "Each dot = one validation fold. y-axis starts at 0.4."
    if caveat(rows):
        note += "\n" + caveat(rows)
    footnote(fig, note)
    save(fig, "04_fold_boxplot.png")


# ---------------------------------------------------------------- 5. confusion matrices
def confusion_big(m):
    pct = confusion_pct(m["preds"])
    fig = plt.figure(figsize=TALL)
    ax = fig.add_axes([0.17, 0.17, 0.70, 0.70])
    im = ax.imshow(pct.values, cmap=BLUES, vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=90, fontsize=11)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=11)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = pct.iat[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 55 else INK)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    cax = fig.add_axes([0.89, 0.17, 0.02, 0.70])
    fig.colorbar(im, cax=cax).set_label("% of the true class (row)")
    fig.text(0.02, 0.955, f"{m['name']} confusion matrix (test set)", fontsize=20, weight="bold")
    fig.text(0.02, 0.92, f"{m['test'].setting_id}  ·  macro-F1 {m['test'].macro_f1:.3f}  ·  "
                         f"{len(m['preds']):,} test clips  ·  cells < 1% left blank", fontsize=12, color=INK2)
    save(fig, f"05_confusion_{m['slug']}.png")


def confusion_grid(data):
    order = [s for s in MODELS if s in data]
    fig, axes = plt.subplots(2, 2, figsize=TALL)
    fig.subplots_adjust(left=0.04, right=0.88, top=0.9, bottom=0.08, wspace=0.12, hspace=0.25)
    im = None
    for ax, slug in zip(axes.flat, order + [None] * (4 - len(order))):
        ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        if slug is None:
            ax.axis("off"); continue
        m = data[slug]
        ax.set_title(m["name"] + m["mark"], fontsize=15, color=INK, loc="center")
        if m["preds"] is None:
            for s in ax.spines.values():
                s.set_visible(True); s.set_color(GRID)
            ax.set_facecolor("#f9f9f7")
            ax.text(0.5, 0.5, "N/A\ntest predictions not saved\n(full-test rerun pending)", ha="center",
                    va="center", transform=ax.transAxes, fontsize=13, color=INK2)
            continue
        im = ax.imshow(confusion_pct(m["preds"]).values, cmap=BLUES, vmin=0, vmax=100)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(f"test macro-F1 {m['test'].macro_f1:.3f}", fontsize=12, color=INK2)
    if im is not None:
        cax = fig.add_axes([0.9, 0.08, 0.02, 0.82])
        fig.colorbar(im, cax=cax).set_label("% of the true class (row)")
    fig.text(0.02, 0.955, "Confusion matrices on the test set (rows = true class, 22 classes)", fontsize=17,
             weight="bold")
    footnote(fig, "Class order as in the large matrix: commands, then _unknown_ and _silence_ last. "
                  "A strong diagonal = few mix-ups.", y=0.01)
    save(fig, "05_confusion_grid.png")


# ---------------------------------------------------------------- 6. per-class F1
def per_class(data):
    rows = [m for m in ranked(data) if m["preds"] is not None and m["test_comparable"]]
    if not rows:
        return
    table = pd.DataFrame({m["name"]: per_class_f1(m["preds"]) for m in rows}).T
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0.17, 0.3, 0.73, 0.5])
    im = ax.imshow(table.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=60, ha="right", fontsize=12)
    ax.set_yticks(range(len(rows)), [m["name"] for m in rows], fontsize=14)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=10,
                    color="white" if v > 0.6 else INK)
    cax = fig.add_axes([0.915, 0.3, 0.015, 0.5])
    fig.colorbar(im, cax=cax)
    fig.text(0.012, 0.92, "Per-class F1 on the test set", fontsize=20, weight="bold")
    fig.text(0.012, 0.865, "Which commands each model gets right. 1.00 = perfect.", fontsize=13, color=INK2)
    missing = [m["name"] for m in data.values() if m["preds"] is None or not m["test_comparable"]]
    if missing:
        footnote(fig, f"Not shown: {', '.join(missing)} (test predictions not saved; full-test rerun pending).")
    save(fig, "06_per_class_f1.png")
    return table


# ---------------------------------------------------------------- 7. F1 vs inference time
def f1_vs_speed(data):
    # DTW stays out even after a full-test rerun: its timing is wall-clock over 10 cores, a different measure
    rows = [m for m in ranked(data) if m["test_comparable"] and pd.notna(m["test"].ms_per_clip)
            and m["slug"] != "dtw"]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.22)
    for m in rows:
        x, y = m["test"].ms_per_clip, m["test"].macro_f1
        ax.scatter([x], [y], s=220, color=m["color"], edgecolor=SURFACE, lw=2, zorder=3)
        ax.annotate(f"{m['name']}\nF1 {y:.3f} · {x:.2f} ms", (x, y), xytext=(14, 0), textcoords="offset points",
                    va="center", fontsize=13, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 10); ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Inference time per clip (ms, log scale)"); ax.set_ylabel("Test macro-F1")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    fig.text(0.012, 0.92, "Accuracy vs speed: test macro-F1 vs inference time", fontsize=18, weight="bold")
    fig.text(0.012, 0.865, "Different hardware, indicative only. Up and to the left is better.", fontsize=13,
             color=INK2)
    footnote(fig, "Timings as saved by each owner: CNN = CPU, one clip at a time, log-mel precomputed; "
                  "SVM / RF = batch predict on precomputed MFCC stats.\nFeature extraction not included. "
                  "DTW not shown (not timed on the test set). y-axis starts at 0.4.")
    save(fig, "07_f1_vs_inference.png")


# ---------------------------------------------------------------- 8. CNN designs side table
def cnn_designs():
    p = RESULTS / "cnn" / "cnn_designs.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p).sort_values("cv_macro_f1_mean", ascending=False)
    names = {"tc_resnet": "TC-ResNet", "ds_cnn": "DS-CNN", "plain_cnn": "Plain CNN"}
    cols = ["Design", "Best config", "CV macro-F1", "Test\nmacro-F1", "Test\naccuracy", "Params", "ms/clip"]
    xs = [0.02, 0.17, 0.53, 0.67, 0.78, 0.88, 0.97]
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0.03, 0.2, 0.94, 0.6]); ax.axis("off")
    fig.text(0.03, 0.9, "CNN: best config of each design", fontsize=22, weight="bold")
    fig.text(0.03, 0.85, "Each design tuned with 5-fold CV; the overall CNN = highest CV mean (TC-ResNet)",
             fontsize=13, color=INK2)
    ys = np.linspace(0.9, 0.15, len(t) + 1)
    for x, c in zip(xs, cols):
        ax.text(x, ys[0], c, fontsize=13, color=INK2, weight="bold", va="center",
                ha="left" if x < 0.4 else "center", transform=ax.transAxes)
    ax.plot([0, 1], [ys[0] - 0.1] * 2, color=AXIS, lw=1.2, transform=ax.transAxes)
    for y, (_, r) in zip(ys[1:], t.iterrows()):
        chosen = str(r.chosen_by_cv).strip() == "yes"
        vals = [names.get(r.model, r.model), r.config, f"{r.cv_macro_f1_mean:.3f} ± {r.cv_macro_f1_std:.3f}",
                f"{r.test_macro_f1:.3f}", f"{r.test_accuracy:.3f}", f"{int(r.params):,}", f"{r.ms_per_clip:.2f}"]
        for x, v in zip(xs, vals):
            ax.text(x, y, v, fontsize=11 if x == xs[1] else 15, va="center", ha="left" if x < 0.4 else "center",
                    weight="bold" if chosen else "normal", transform=ax.transAxes)
        ax.plot([0, 1], [y - 0.12] * 2, color=GRID, lw=0.8, transform=ax.transAxes)
    footnote(fig, "Bold = selected CNN. ms/clip: CPU, one clip at a time, log-mel precomputed.\n"
                  "Not shown: final/prefer/ (small model picked for size, not by the selection rule).")
    save(fig, "08_cnn_designs.png")
    return t


# ---------------------------------------------------------------- 9. F1 vs model size
STM32_KB = 512
DESIGN_NAMES = {"tc_resnet": "TC-ResNet", "ds_cnn": "DS-CNN", "plain_cnn": "Plain CNN"}


def f1_vs_size(data):
    rows = [m for m in ranked(data) if "size_kb" in m["test"] and pd.notna(m["test"].size_kb)]
    skipped = [m["name"] for m in data.values() if m not in rows]
    for name in skipped:
        print(f"  chart 9: {name} left out (no model size in results)")
    if not rows:
        return skipped
    fig, ax = plt.subplots(figsize=WIDE)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.8, bottom=0.22)
    ax.axvline(STM32_KB, color=INK2, lw=1.5, ls="--", zorder=1)
    ax.text(STM32_KB * 1.08, 0.03, f"STM32 RAM ({STM32_KB} KB)", transform=ax.get_xaxis_transform(),
            va="bottom", ha="left", fontsize=12, color=INK2)
    dp = RESULTS / "cnn" / "cnn_designs.csv"
    if "cnn" in data and dp.exists():
        d = pd.read_csv(dp)
        ax.scatter(d.params * 4 / 1024, d.test_macro_f1, s=70, facecolor="none", edgecolor=data["cnn"]["color"],
                   lw=1.6, zorder=2, label="best config of each CNN design (hollow)")
        for _, r in d.iterrows():
            if r.model != data["cnn"]["params"]["model"]:
                left = r.params * 4 / 1024 < STM32_KB
                ax.annotate(DESIGN_NAMES.get(r.model, r.model), (r.params * 4 / 1024, r.test_macro_f1),
                            xytext=(-10, -2) if left else (10, -2), textcoords="offset points",
                            ha="right" if left else "left", va="top", fontsize=11, color=INK2)
    for m in rows:
        x, y = m["test"].size_kb, m["test"].macro_f1
        ax.scatter([x], [y], s=220, color=m["color"], edgecolor=SURFACE, lw=2, zorder=3)
        sub = "" if m["test_comparable"] else "  (test: balanced subset)"
        size = f"{x / 1024:,.1f} MB" if x >= 1024 else f"{x:,.0f} KB"
        pos = {"cnn": ((16, 8), "left", "bottom"), "svm": ((14, 4), "left", "bottom"),
               "dtw": ((14, -4), "left", "top"), "random_forest": ((0, 14), "center", "bottom")}
        xy, ha, va = pos.get(m["slug"], ((14, 0), "left", "center"))
        label = f"{m['name']} (TC-ResNet)" if m["slug"] == "cnn" else f"{m['name']}{m['mark']}{sub}"
        label = label.replace(sub, "") if sub else label
        ax.annotate(f"{label}\nF1 {y:.3f} · {size}{sub}", (x, y), xytext=xy, textcoords="offset points",
                    ha=ha, va=va, fontsize=12, color=INK)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(100, 3e6); ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Model size (KB, log scale)"); ax.set_ylabel("Test macro-F1")
    ax.legend(loc="upper right", fontsize=11)
    fig.text(0.012, 0.92, "Accuracy vs memory: test macro-F1 vs model size", fontsize=18, weight="bold")
    fig.text(0.012, 0.865, "Left of the dashed line fits in the robot microcontroller's RAM. Up and to the left is better.",
             fontsize=13, color=INK2)
    note = ("SVM/RF = pickled sklearn file; CNN/DTW = raw float32 weights. Weights only.\n"
            "KB = 1,024 bytes. y-axis starts at 0.4.")
    if caveat(rows):
        note += "\n" + caveat(rows)
        fig.subplots_adjust(bottom=0.27)
    footnote(fig, note)
    save(fig, "09_f1_vs_size.png")
    return skipped


# ---------------------------------------------------------------- markdown summary
def summary(data, pc, designs, size_skipped=()):
    lines = ["## Results summary (copy for Canva)", "",
             "| Model | Selected setting | CV macro-F1 (mean ± std) | Test macro-F1 | Test accuracy | "
             "Test macro P | Test macro R | Test set | ms/clip |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in ranked(data):
        t, f = m["test"], m["sel"].macro_f1
        ms = f"{t.ms_per_clip:.2f}" if pd.notna(t.ms_per_clip) else "–"
        lines.append(f"| {m['name']}{m['mark']} | {t.setting_id} | {f.mean():.3f} ± {f.std():.3f} | "
                     f"{t.macro_f1:.3f} | {t.accuracy:.3f} | {t.macro_precision:.3f} | {t.macro_recall:.3f} | "
                     f"{int(t.n_test):,} | {ms} |")
    if caveat(list(data.values())):
        lines += ["", caveat(list(data.values())).replace("\n   ", " ")]
    lines += ["", "Std = sample std (ddof 1) over the 5 folds of the selected setting.", "",
              "### Where every number comes from", ""]
    for m in ranked(data):
        lines.append(f"**{m['name']}** (`results/{m['slug']}/`)")
        for k, v in m["sources"].items():
            lines.append(f"- {k}: {', '.join(v) if isinstance(v, list) and v else v if v else '(none)'}")
        lines.append("")
    lines.append("Per-class F1 (chart 6) and confusion matrices (chart 5) are computed by plot_results.py "
                 "from each `results/<model>/test_predictions.csv`.")
    if designs is not None:
        lines += ["", "### CNN designs (side table)", "",
                  "| Design | Config | CV macro-F1 | Test macro-F1 | Test acc. | Params | ms/clip |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in designs.iterrows():
            lines.append(f"| {r.model} | {r.config} | {r.cv_macro_f1_mean:.3f} ± {r.cv_macro_f1_std:.3f} | "
                         f"{r.test_macro_f1:.3f} | {r.test_accuracy:.3f} | {int(r.params):,} | {r.ms_per_clip:.2f} |")
        lines.append("")
        lines.append("Source: `results/cnn/cnn_designs.csv` = " + data["cnn"]["sources"].get("cnn_designs.csv", ""))
    sized = [m for m in ranked(data) if "size_kb" in m["test"] and pd.notna(m["test"].size_kb)]
    if sized:
        lines += ["", "### Model size (chart 9)", "", "| Model | Size (KB) | Test macro-F1 | Fits 512 KB? | Size source |",
                  "|---|---|---|---|---|"]
        for m in sized:
            t = m["test"]
            lines.append(f"| {m['name']}{m['mark']} | {t.size_kb:,.1f} | {t.macro_f1:.3f} | "
                         f"{'yes' if t.size_kb <= STM32_KB else 'no'} | {m['sources'].get('test_results.size_kb', '')} |")
        if designs is not None:
            for _, r in designs.iterrows():
                lines.append(f"| CNN design {DESIGN_NAMES.get(r.model, r.model)} (hollow dot) | {r.params * 4 / 1024:,.1f} | "
                             f"{r.test_macro_f1:.3f} | {'yes' if r.params * 4 / 1024 <= STM32_KB else 'no'} | "
                             f"{int(r.params):,} params × 4 bytes / 1024, `results/cnn/cnn_designs.csv` |")
        lines += ["", "KB = 1,024 bytes. Weights only (no activations, features or code)."]
        if size_skipped:
            lines.append("Left out of chart 9 (no size): " + ", ".join(size_skipped))
    if pc is not None:
        lines += ["", "### Per-class test F1 (chart 6)", "",
                  "| Class | " + " | ".join(pc.index) + " |", "|---|" + "---|" * len(pc.index)]
        for c in CLASSES:
            lines.append(f"| {c} | " + " | ".join(f"{pc.loc[mn, c]:.3f}" for mn in pc.index) + " |")
    text = "\n".join(lines)
    (FIGURES / "summary.md").write_text(text + "\n")
    print("\n" + text)


def main():
    data = load()
    if not data:
        print("no results found in results/*/"); return
    leaderboard(data)
    cv_vs_test(data)
    for m in data.values():
        sweep(m)
    boxplot(data)
    with_preds = [m for m in ranked(data) if m["preds"] is not None and m["test_comparable"]]
    if with_preds:
        confusion_big(with_preds[0])
    confusion_grid(data)
    pc = per_class(data)
    f1_vs_speed(data)
    designs = cnn_designs()
    size_skipped = f1_vs_size(data)
    summary(data, pc, designs, size_skipped)


if __name__ == "__main__":
    main()
