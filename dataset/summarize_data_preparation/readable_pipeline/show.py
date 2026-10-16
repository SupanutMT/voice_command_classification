"""
show.py - small helpers the notebooks use to show code, audio and plots

Not part of the pipeline. Colours are the same fixed colours as the dataset reports
(data_pipeline/utils/plots.py): every source keeps its colour in every chart.
"""
import inspect

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, Audio, Markdown, display
from scipy.signal import stft

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SEQ = "#2a78d6"                 # single-series charts and "after"
BEFORE = "#8a8984"              # "before" in before/after plots (neutral grey)
SPEECH_SHADE = "#2a78d6"        # shaded speech region (drawn transparent)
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


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 100,
    })


# ---------------------------------------------------------------- code and sound
def code(*functions):
    """print the source code of functions (or modules) as a highlighted code block"""
    source = "\n\n".join(inspect.getsource(f).rstrip() for f in functions)
    display(Markdown(f"```python\n{source}\n```"))


def listen(samples, label, rate=16000):
    """an audio player with a label; the true loudness is kept (no normalising)"""
    display(HTML(f"<b>{label}</b>"))
    display(Audio(np.clip(samples, -1, 1), rate=rate, normalize=False))


# ---------------------------------------------------------------- single panels
def wave(ax, samples, rate=16000, colour=SEQ, title="", span=None, ylim=1.0):
    """waveform; span = (start_sample, end_sample) is shaded as the word"""
    t = np.arange(len(samples)) / rate
    ax.plot(t, samples, color=colour, linewidth=0.6)
    if span is not None:
        ax.axvspan(span[0] / rate, span[1] / rate, color=SPEECH_SHADE, alpha=0.10, linewidth=0)
    ax.set_xlim(0, max(len(samples) / rate, 1e-3))
    ax.set_ylim(-ylim, ylim)
    ax.set_ylabel("amplitude")
    ax.set_title(title)


def spectrogram(ax, samples, rate=16000, title="", vmin=-110, vmax=-20):
    """time-frequency picture: darker = louder (dB)"""
    f, t, z = stft(samples, fs=rate, nperseg=int(0.025 * rate), noverlap=int(0.015 * rate))
    ax.pcolormesh(t, f / 1000, 20 * np.log10(np.abs(z) + 1e-9), shading="auto",
                  cmap="Blues", vmin=vmin, vmax=vmax)
    ax.set_ylabel("kHz")
    ax.set_xlabel("time (s)")
    ax.grid(False)
    ax.set_title(title)


# ---------------------------------------------------------------- composite figures
def before_after(before, after, title_before, title_after, rate_before=16000, rate_after=16000,
                 span_before=None, span_after=None, ylim=1.0):
    """waveform + spectrogram, before (left, grey) and after (right, blue)"""
    fig, axes = plt.subplots(2, 2, figsize=(11, 4.6), gridspec_kw={"height_ratios": [1, 1.3]})
    wave(axes[0, 0], before, rate_before, BEFORE, title_before, span_before, ylim)
    wave(axes[0, 1], after, rate_after, SEQ, title_after, span_after, ylim)
    spectrogram(axes[1, 0], before, rate_before)
    spectrogram(axes[1, 1], after, rate_after)
    fig.tight_layout()
    plt.show()


def word_search_plot(samples, search, title, rate=16000, hop_s=0.010, ylim=1.0):
    """
    top: waveform with the found word shaded
    bottom: loudness of every frame with the peak, the noise floor and the threshold
    """
    span = None
    if search["start_sample"] is not None:
        span = (search["start_sample"], search["end_sample"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 1.2]})
    wave(top, samples, rate, SEQ, title, span, ylim)
    frame_times = np.arange(len(search["loudness_db"])) * hop_s + 0.010     # frame centres
    loudness = np.maximum(search["loudness_db"], -100)
    bottom.plot(frame_times, loudness, color=SEQ, linewidth=2, label="frame loudness")
    is_speech = search["is_speech"]
    bottom.scatter(frame_times[is_speech], loudness[is_speech], s=10, color=SEQ, zorder=3,
                   label="above threshold")
    # label above the line for peak and threshold, below it for the noise floor (they can be close)
    for value, name, style_, above in [(search["peak_db"], "peak", "-", True),
                                       (search["threshold_db"], "threshold", "--", True),
                                       (search["noise_floor_db"], "noise floor", ":", False)]:
        level = max(value, -100)
        bottom.axhline(level, color=TEXT_2, linestyle=style_, linewidth=1.2)
        bottom.text(frame_times[-1], level + (1.5 if above else -1.5), f"{name} {value:.0f} dB",
                    ha="right", va="bottom" if above else "top", fontsize=8.5, color=TEXT_2)
    if span is not None:
        bottom.axvspan(span[0] / rate, span[1] / rate, color=SPEECH_SHADE, alpha=0.10, linewidth=0)
    bottom.set_ylim(-102, 5)
    bottom.set_ylabel("loudness (dB)")
    bottom.set_xlabel("time (s)")
    bottom.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    plt.show()


def hbar(series, title, xlabel, highlight=None, colour=SEQ, figsize=(8, 5), log=False, fmt="{:,.0f}"):
    """horizontal bars, largest on top; `highlight` = labels drawn in colour, the rest grey"""
    series = series.sort_values()
    colours = [colour if highlight is None or name in highlight else "#c9c8c3"
               for name in series.index]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(range(len(series)), series.to_numpy(), color=colours, height=0.72,
            edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(range(len(series)), series.index)
    for y, value in enumerate(series.to_numpy()):
        ax.text(value, y, " " + fmt.format(value), va="center", fontsize=8, color=TEXT_2)
    if log:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    plt.show()


def stacked_by_source(table, title, ylabel, figsize=(11, 4.4)):
    """stacked bars per class (rows), one fixed colour per source (columns)"""
    table = table[[s for s in SOURCE_COLOURS if s in table.columns]]
    fig, ax = plt.subplots(figsize=figsize)
    bottom = np.zeros(len(table))
    for source in table.columns:
        ax.bar(range(len(table)), table[source], bottom=bottom, width=0.7,
               color=SOURCE_COLOURS[source], edgecolor=SURFACE, linewidth=1.5,
               label=SOURCE_LABELS[source])
        bottom += table[source].to_numpy()
    for x, total in enumerate(bottom):
        ax.text(x, total, f"{int(total):,}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
    ax.set_xticks(range(len(table)), table.index, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(table.columns), loc="upper left", bbox_to_anchor=(0, -0.3))
    fig.tight_layout()
    plt.show()
