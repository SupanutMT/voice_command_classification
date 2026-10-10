"""
plots.py - one chart style for the whole team (same colours, same sizes everywhere)

    style()                          call once at the top of a notebook
    class_counts(df)                 bar chart of clips per class, coloured by robot group
    wave_and_spectrogram(x, title)   one clip: waveform + log-mel
    confusion_matrix(cm)             heatmap of evaluate.confusion(...)
    fold_scores(table)               bar per model with mean +- std over folds
"""
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES, GROUPS

SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# one fixed colour per robot group (validated categorical palette, never cycled)
GROUP_COLOURS = {
    "trigger": "#2a78d6", "object": "#eb6834", "destination": "#1baf7a", "jog": "#eda100",
    "release": "#e87ba4", "confirm / reject": "#008300", "other": "#4a3aa7", "extra": "#8a8984",
}
SINGLE = "#2a78d6"
WIDE, TALL = (11, 4.5), (7, 6)


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "bold", "legend.frameon": False,
        "figure.dpi": 100, "savefig.dpi": 150,
    })


def class_counts(df, title="Clips per class", ax=None):
    counts = df["label"].value_counts().reindex([c for c in CLASSES if c in set(df["label"])])
    ax = ax or plt.subplots(figsize=WIDE)[1]
    ax.bar(range(len(counts)), counts.values, width=0.7,
           color=[GROUP_COLOURS[GROUPS[c]] for c in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7, color=TEXT_2)
    ax.set_xticks(range(len(counts)), counts.index, rotation=45, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    ax.set_ylabel("clips")
    seen = dict.fromkeys(GROUPS[c] for c in counts.index)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOURS[g]) for g in seen],
              labels=list(seen), ncol=len(seen), loc="upper left", bbox_to_anchor=(0, -0.3))
    return ax


def wave_and_spectrogram(x, title="", sr=16000):
    from .features import logmel
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 4), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.5]})
    a1.plot(np.arange(len(x)) / sr, x, color=SINGLE, linewidth=0.6)
    a1.set_ylim(-1, 1)
    a1.set_ylabel("amplitude")
    a1.set_title(title)
    M = logmel(x)
    a2.imshow(M, origin="lower", aspect="auto", cmap="Blues", extent=[0, len(x) / sr, 0, M.shape[0]])
    a2.set_ylabel("mel band")
    a2.set_xlabel("time (s)")
    a2.grid(False)
    fig.tight_layout()
    return fig


def confusion_matrix(cm, title="Confusion matrix (row = true class, % of the row)", ax=None):
    """cm: DataFrame from evaluate.confusion()"""
    pct = 100 * cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    ax = ax or plt.subplots(figsize=TALL)[1]
    ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cm)), cm.index, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.grid(False)
    ax.set_title(title)
    return ax


def fold_scores(table, metric="macro_f1", ax=None):
    """table: DataFrame with columns model, fold, <metric> (e.g. several results CSVs)"""
    g = table.groupby("model")[metric].agg(["mean", "std"]).sort_values("mean")
    ax = ax or plt.subplots(figsize=(7, 0.5 * len(g) + 1.5))[1]
    ax.barh(g.index, g["mean"], xerr=g["std"].fillna(0), color=SINGLE, height=0.6,
            error_kw={"ecolor": TEXT_2, "capsize": 3})
    for i, (m, s) in enumerate(zip(g["mean"], g["std"].fillna(0))):
        ax.text(m + s + 0.01, i, f"{m:.3f}", va="center", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel(f"{metric} (mean ± std over folds)")
    ax.grid(axis="y", visible=False)
    return ax
