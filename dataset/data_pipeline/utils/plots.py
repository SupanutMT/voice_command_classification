"""
plots.py - one chart style for every dataset report (static PNG, light theme for slides)

colours are the validated reference palette, assigned by role and never cycled:
each source keeps its colour in every chart
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"

# fixed source -> colour (categorical slots 1..5)
SOURCE_COLOURS = {
    "speech_commands": "#2a78d6",
    "mswc": "#eb6834",
    "mswc_joined": "#1baf7a",
    "sc_noise_gain": "#eda100",
    "synthetic": "#e87ba4",
}
SOURCE_LABELS = {
    "speech_commands": "Speech Commands",
    "mswc": "MSWC",
    "mswc_joined": "MSWC joined",
    "sc_noise_gain": "SC noise, gain-scaled",
    "synthetic": "Synthetic noise",
}
SEQ = "#2a78d6"                 # single-series charts


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False,
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
