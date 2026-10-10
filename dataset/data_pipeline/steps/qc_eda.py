r"""
qc_eda.py - quality check of every clip + EDA charts for the report

what it does
    1. measures where the word sits in every speech clip (utils.audio.measure_speech):
       speech start / end, zero padding, cut-off at an edge. results are cached in
       interim\qc\speech_measure.csv, so a re-run only measures new clips
    2. re-groups the original _silence_ clips into BLOCK_S blocks of their noise file
       (scnoise_<file>_b<k>, the same groups make_silence.py uses); a clip that crosses
       a block border is dropped so one stretch of recording never sits in two groups
    3. gives every row a qc_reason (empty = fine) and a final keep column:
         decode_error, mswc_invalid, too_quiet (not for silence), clipped, too_short,
         no_speech, little_speech, cut_start, cut_end, crosses_block,
         unknown_is_vocab, not_a_class (object parts: only material for make_joined)
    4. writes interim\qc\manifest_qc.csv (step manifests are never edited)
    5. EDA charts + tables -> reports\  (committed), rejected clips -> reports\rejected_clips.csv

re-centring and filling MSWC zero padding are NOT done here: build_v*.py applies them
while copying, using speech_start_s / speech_end_s / zero_frac from this table

use (from the dataset\ folder, inside torch_env):
    python -m data_pipeline.steps.qc_eda --limit 300    quick test: 300 clips per source, nothing saved
    python -m data_pipeline.steps.qc_eda                full run
"""
import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import stft
from tqdm import tqdm

from data_pipeline import config as C
from data_pipeline.utils import audio as A
from data_pipeline.utils import plots as P

BLOCK_S = 10.0                  # silence group block, same as make_silence.py
MIN_SPEECH_S = 0.15             # less speech than this = "little_speech"
EDGE_DB = -3.0                  # edge frame within 3 dB of the peak = word cut off
SEED = 0

REPORT_DIRS = ["01_class_balance", "02_audio_properties", "03_quality_check", "04_class_examples"]
MEASURE_CACHE = C.QC_DIR / "speech_measure.csv"
MEASURE_COLS = ["speech_start_s", "speech_end_s", "zero_frac", "cut_start", "cut_end"]
SPEECH_ROLES = ["vocab", "unknown"]


# ---------------------------------------------------------------- 1. measure
def measure(clip_path):
    try:
        return {"clip_path": clip_path,
                **A.measure_speech(A.read_wav(C.INTERIM / clip_path), EDGE_DB)}
    except Exception:
        return {"clip_path": clip_path}


def measure_all(paths, workers):
    cache = pd.read_csv(MEASURE_CACHE) if MEASURE_CACHE.exists() else pd.DataFrame(
        columns=["clip_path", *MEASURE_COLS])
    todo = sorted(set(paths) - set(cache["clip_path"]))
    if todo:
        print(f"Measuring speech in {len(todo):,} clips with {workers} workers "
              f"({len(paths) - len(todo):,} cached) ...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            new = list(tqdm(pool.map(measure, todo, chunksize=256), total=len(todo), unit="clip"))
        cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
    return cache[cache["clip_path"].isin(set(paths))]


# ---------------------------------------------------------------- 2. silence groups
def regroup_silence(df):
    """original _silence_ cuts: 'file.wav@12.5s' -> group scnoise_<file>_b<k>"""
    is_orig = (df["role"] == "silence") & (df["source"] == "speech_commands")
    crosses = pd.Series(False, index=df.index)
    for i in df.index[is_orig]:
        m = re.search(r"/([^/@]+)\.wav@([\d.]+)s", df.at[i, "orig_path"])
        start = float(m.group(2))
        k = int(start // BLOCK_S)
        df.at[i, "speaker"] = f"scnoise_{m.group(1)}_b{k}"
        crosses[i] = start + C.SILENCE_WIN_S > (k + 1) * BLOCK_S + 1e-6
    return crosses


# ---------------------------------------------------------------- 3. rules
def reasons(df, crosses):
    speech = df["role"].isin(SPEECH_ROLES)
    silence = df["role"] == "silence"
    has_speech = df["speech_start_s"].notna()
    speech_len = df["speech_end_s"] - df["speech_start_s"]
    rules = {
        "decode_error": df["error"].fillna("") != "",
        "mswc_invalid": ~df["valid"].astype(bool),
        "too_quiet": ~silence & (df["rms_dbfs"] <= C.MIN_RMS_DBFS),
        "clipped": df["clip_frac"] >= C.MAX_CLIP_FRAC,
        "too_short": df["duration_s"] < C.MIN_DURATION_S,
        "no_speech": speech & ~has_speech,
        "little_speech": speech & has_speech & (speech_len < MIN_SPEECH_S),
        "cut_start": speech & (df["cut_start"] == True),   # noqa: E712 (NaN-safe)
        "cut_end": speech & (df["cut_end"] == True),       # noqa: E712
        "crosses_block": crosses,
        "unknown_is_vocab": (df["role"] == "unknown")
                            & df["word"].isin(set(C.TOKENS) | set(C.OBJECT_PARTS)),
        "not_a_class": df["cls"].isna(),
    }
    out = pd.Series("", index=df.index)
    for name, hit in rules.items():
        hit = hit.fillna(False).astype(bool)
        out[hit] = out[hit] + np.where(out[hit] == "", "", ";") + name
    return out


# ---------------------------------------------------------------- 5. charts
def class_order(df):
    return [c for c in C.CLASSES if c in set(df["cls"].dropna())]


def bar_by_source(kept, value, title, ylabel, path, csv_path):
    """stacked bars per class, one colour per source, + the same numbers as csv"""
    order = class_order(kept)
    tab = (kept.groupby(["cls", "source"]).agg(**value).iloc[:, 0]
           .unstack("source", fill_value=0).reindex(order).fillna(0))
    tab = tab[[s for s in P.SOURCE_COLOURS if s in tab.columns]]
    tab.to_csv(csv_path)
    fig, ax = P.plt.subplots(figsize=(11, 4.6))
    bottom = np.zeros(len(tab))
    for s in tab.columns:
        ax.bar(range(len(tab)), tab[s], bottom=bottom, width=0.7, color=P.SOURCE_COLOURS[s],
               edgecolor=P.SURFACE, linewidth=1.5, label=P.SOURCE_LABELS[s])
        bottom += tab[s].to_numpy()
    for x, tot in enumerate(bottom):
        ax.text(x, tot, f"{int(tot):,}", ha="center", va="bottom", fontsize=7.5, color=P.TEXT_2)
    ax.set_xticks(range(len(tab)), tab.index, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(tab.columns), loc="upper left", bbox_to_anchor=(0, -0.28))
    P.save(fig, path)


def hist_by_source(kept, col, bins, title, xlabel, path):
    fig, ax = P.plt.subplots(figsize=(8, 4))
    for s in [s for s in P.SOURCE_COLOURS if s in set(kept["source"])]:
        v = kept.loc[kept["source"] == s, col].dropna()
        if len(v):
            ax.hist(v, bins=bins, histtype="step", linewidth=2, density=True,
                    color=P.SOURCE_COLOURS[s], label=f"{P.SOURCE_LABELS[s]} (n={len(v):,})")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("share of clips (density)")
    ax.legend()
    P.save(fig, path)
    (kept.groupby("source")[col].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
     .round(3).to_csv(path.with_suffix(".csv")))


def clips_per_speaker(kept, path):
    sp = kept[kept["role"] != "silence"].groupby(["cls", "speaker"]).size()
    counts = sp.clip(upper=10).value_counts().sort_index()
    fig, ax = P.plt.subplots(figsize=(7, 4))
    ax.bar(counts.index, counts.values, width=0.7, color=P.SEQ)
    ax.set_xticks(counts.index, [str(i) if i < 10 else "10+" for i in counts.index])
    ax.set_yscale("log")
    ax.set_title("Clips per speaker within one class")
    ax.set_xlabel("clips by the same speaker for the same class")
    ax.set_ylabel("(speaker, class) pairs, log scale")
    ax.grid(axis="x", visible=False)
    P.save(fig, path)
    sp.describe().to_frame("clips_per_speaker_class").to_csv(path.with_suffix(".csv"))


def examples(kept, out_dir):
    """one waveform + spectrogram per class, from a typical-loudness kept clip"""
    rng = np.random.default_rng(SEED)
    for cls in class_order(kept):
        g = kept[kept["cls"] == cls]
        mid = g[(g["rms_dbfs"] - g["rms_dbfs"].median()).abs() < 3]
        r = (mid if len(mid) else g).iloc[int(rng.integers(len(mid) if len(mid) else len(g)))]
        x = A.read_wav(C.INTERIM / r["clip_path"])
        t = np.arange(len(x)) / C.SR
        f, tt, Z = stft(x, fs=C.SR, nperseg=400, noverlap=240)
        fig, (a1, a2) = P.plt.subplots(2, 1, figsize=(6, 4.2), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 1.6]})
        a1.plot(t, x, color=P.SOURCE_COLOURS.get(r["source"], P.SEQ), linewidth=0.6)
        a1.set_ylim(-1, 1)
        a1.set_ylabel("amplitude")
        a1.set_title(f"{cls}  ({P.SOURCE_LABELS.get(r['source'], r['source'])})")
        a2.pcolormesh(tt, f / 1000, 20 * np.log10(np.abs(Z) + 1e-6), shading="auto",
                      cmap="Blues", vmin=-100, vmax=-20)
        a2.set_ylabel("kHz")
        a2.set_xlabel("time (s)")
        a2.grid(False)
        P.save(fig, out_dir / f"{C.token_dir(cls)}.png")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="quick test: clips per source, nothing saved")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    df = C.load_manifest()
    if args.limit:
        df = pd.concat([g.sample(min(len(g), args.limit), random_state=SEED)
                        for _, g in df.groupby("source")], ignore_index=True)
    C.QC_DIR.mkdir(parents=True, exist_ok=True)

    paths = df.loc[df["role"].isin(SPEECH_ROLES), "clip_path"].tolist()
    if args.limit:                               # quick test: no cache written
        m = pd.DataFrame([measure(p) for p in tqdm(paths, unit="clip")])
    else:
        m = measure_all(paths, args.workers)
        m_all = pd.concat([pd.read_csv(MEASURE_CACHE), m]).drop_duplicates("clip_path") \
            if MEASURE_CACHE.exists() else m
        m_all.to_csv(MEASURE_CACHE, index=False)
    df = df.merge(m, on="clip_path", how="left")

    crosses = regroup_silence(df)
    df["qc_reason"] = reasons(df, crosses)
    df["keep"] = df["qc_reason"] == ""

    # ---- summary
    pd.set_option("display.width", 170)
    cls_rows = df[df["cls"].notna()]
    kept = cls_rows[cls_rows["keep"]]
    order = class_order(cls_rows)
    tab = pd.DataFrame({
        "clips": cls_rows.groupby("cls").size(),
        "keep": kept.groupby("cls").size(),
        "speakers": kept.groupby("cls")["speaker"].nunique(),
    }).reindex(order).fillna(0).astype(int)
    tab["rejected"] = tab["clips"] - tab["keep"]
    src = kept.groupby(["cls", "source"]).size().unstack(fill_value=0).reindex(order).fillna(0).astype(int)
    tab = tab.join(src)
    print("\nPer-class result (keep = passed QC; speakers = groups for k-fold):")
    print(tab.to_string())
    rej = cls_rows[~cls_rows["keep"]]
    why = rej["qc_reason"].str.split(";").explode().value_counts()
    print(f"\nRejected {len(rej):,} of {len(cls_rows):,} class clips. Reasons (a clip can have several):")
    print(why.to_string())
    ms = cls_rows[cls_rows["role"].isin(SPEECH_ROLES)]
    off = (((ms["speech_start_s"] + ms["speech_end_s"]) / 2 - 0.5).abs() > 0.1).groupby(ms["source"]).mean()
    print("\nShare of speech clips whose word centre is > 100 ms off the middle "
          "(re-centred at build time):")
    print((100 * off).round(1).astype(str).add(" %").to_string())

    if args.limit:
        print("\n--limit was used: test only, nothing saved.")
        return

    df.drop(columns=["group"]).to_csv(C.QC_MANIFEST, index=False)
    print(f"\nSaved {C.QC_MANIFEST}")

    # ---- reports
    balance, audio, quality, ex = (C.REPORTS / d for d in REPORT_DIRS)
    for d in (balance, audio, quality, ex):
        d.mkdir(parents=True, exist_ok=True)
    tab.to_csv(quality / "qc_class_summary.csv")
    why.rename_axis("qc_reason").to_frame("clips").to_csv(quality / "qc_reject_reasons.csv")
    rej[["clip_path", "cls", "source", "speaker", "qc_reason", "rms_dbfs", "clip_frac",
         "speech_start_s", "speech_end_s"]].to_csv(quality / "rejected_clips.csv", index=False)

    P.style()
    kept = kept.assign(speech_s=kept["speech_end_s"] - kept["speech_start_s"])
    bar_by_source(kept, {"n": ("clip_path", "size")}, "Clips per class after QC, by source",
                  "clips", balance / "class_counts_by_source.png",
                  balance / "class_counts_by_source.csv")
    bar_by_source(kept, {"n": ("speaker", "nunique")}, "Speakers (k-fold groups) per class, by source",
                  "distinct speakers / noise groups", balance / "speakers_per_class.png",
                  balance / "speakers_per_class.csv")
    clips_per_speaker(kept, balance / "clips_per_speaker.png")
    hist_by_source(kept, "speech_s", np.arange(0, 1.05, 0.025), "Length of the spoken word",
                   "speech length inside the 1 s clip (s)", audio / "speech_duration_hist.png")
    hist_by_source(kept, "rms_dbfs", np.arange(-80, 0, 1.5), "Clip loudness",
                   "RMS level (dBFS)", audio / "loudness_hist.png")
    examples(kept, ex)
    print(f"Saved charts and tables to {C.REPORTS}")


if __name__ == "__main__":
    main()
