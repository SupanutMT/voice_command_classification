r"""
build_v1.py - build dataset_v1 from the QC'd clips (interim\qc\manifest_qc.csv)

v1 = real data only, balanced by a per-class ceiling:
    command words (16)  keep up to CEILING clips
    objects (4 joined)  keep all
    _unknown_           UNKNOWN_FACTOR x CEILING, spread over many words (<= UNKNOWN_PER_WORD each)
    _silence_           up to SILENCE_MAX, from the varied silence of make_silence.py
inside a class: <= PER_SPEAKER clips per speaker, round-robin over speakers, source mix
kept (utils.sampling)

every selected clip is then fitted to exactly 1.0 s, re-centred and has its digital-zero
padding filled with matched low noise (utils.transform). about 1/N_FOLDS of the speakers
become the test set, the rest is train with a 5-fold `fold` column (utils.splits, grouped
by speaker). files are numbered train00001.wav ... / test00001.wav ... in shuffled order:
    generated_dataset\dataset_v1\ train\ test\ train.csv test.csv details.csv noise\ README.md
and the folder is zipped to generated_dataset\dataset_v1.zip (+ .sha256)

safe to re-run: a wav file is reused when the previous details.csv shows the same clip
under the same name

use (from the dataset\ folder, inside torch_env):
    python -m data_pipeline.build_v1 --preview 1500,2000,2500,3000   counts for several ceilings, nothing written
    python -m data_pipeline.build_v1 --limit 20      quick test: 20 clips per class into dataset_v1_test, no zip
    python -m data_pipeline.build_v1                 full build + zip
"""
import argparse
import shutil
from datetime import date

import numpy as np
import pandas as pd
from tqdm import tqdm

from data_pipeline import config as C
from data_pipeline.utils import audio as A
from data_pipeline.utils import manifest as M
from data_pipeline.utils import release as R
from data_pipeline.utils import sampling as S
from data_pipeline.utils import splits as SP
from data_pipeline.utils import transform as T

VERSION = "v1"
SEED = 0
CEILING = 2000                  # DECISION B1 (10 Oct 2026)
UNKNOWN_FACTOR = 1.5
UNKNOWN_PER_WORD = 100
SILENCE_MAX = 1500
PER_SPEAKER = 3
N_FOLDS = 5
MAX_ZIP_GB = 1.9

NAME = f"dataset_{VERSION}"
OBJECTS = [t for t, g in C.TOKENS.items() if g == "object"]
COMMANDS = [t for t in C.TOKENS if t not in OBJECTS]
WAV_BYTES = 44 + 2 * C.SR       # one 1.0 s 16-bit mono wav


# ---------------------------------------------------------------- selection
def select(qc, ceiling, seed=SEED):
    """the rows of dataset_v1 for a given ceiling, with a 'label' column"""
    kept = qc[qc["keep"]]
    parts = []
    for cls in C.CLASSES:
        rows = kept[kept["cls"] == cls]
        rng = S.rng_for(seed, VERSION, cls)
        if cls in COMMANDS:
            pick = S.sample_class(rows, ceiling, rng, PER_SPEAKER)
        elif cls in OBJECTS:
            pick = S.sample_class(rows, None, rng, PER_SPEAKER)
        elif cls == C.UNKNOWN:
            pick = S.sample_class(rows, round(UNKNOWN_FACTOR * ceiling), rng, PER_SPEAKER,
                                  spread_by="word", per_spread=UNKNOWN_PER_WORD)
        else:                                    # silence: groups are noise blocks, no cap
            pick = S.sample_class(rows, SILENCE_MAX, rng, None)
        parts.append(pick.assign(label=cls))
    return pd.concat(parts)


def count_table(sel):
    order = [c for c in C.CLASSES if c in set(sel["label"])]
    tab = pd.DataFrame({"clips": sel.groupby("label").size(),
                        "speakers": sel.groupby("label")["speaker"].nunique()}).reindex(order)
    src = sel.groupby(["label", "source"]).size().unstack(fill_value=0).reindex(order)
    return tab.join(src).fillna(0).astype(int)


def preview(qc, ceilings):
    pd.set_option("display.width", 170)
    wide = {}
    for c in ceilings:
        sel = select(qc, c)
        n = sel.groupby("label").size()
        wide[f"C={c}"] = n
        print(f"\n=== ceiling C = {c:,} ===")
        print(count_table(sel).to_string())
        words = n[COMMANDS + OBJECTS]
        print(f"total {len(sel):,} clips, about {len(sel) * WAV_BYTES / 1e9:.2f} GB of wav | "
              f"largest/smallest command {words.max() / words.min():.1f}x | without grab "
              f"{words.max() / words.drop('grab').min():.1f}x | "
              f"_unknown_ words {sel.loc[sel['label'] == C.UNKNOWN, 'word'].nunique():,}")
    print("\n=== side by side (clips per class) ===")
    t = pd.DataFrame(wide).reindex([c for c in C.CLASSES])
    t.loc["TOTAL"] = t.sum()
    print(t.astype(int).to_string())


# ---------------------------------------------------------------- build
def write_clips(df, out, old, seed=SEED):
    """
    transform + write every clip to <split>/<file>; a file is reused only when the
    previous build (old: file -> clip_id from details.csv) put the same clip there
    """
    rows = []
    for r in tqdm(df.to_dict("records"), unit="clip"):
        dst = out / r["split"] / r["file"]
        if dst.exists() and old.get(r["file"]) == r["clip_id"]:
            info = {"shift_s": np.nan, "filled_s": np.nan}
        else:
            x = A.read_wav(C.INTERIM / r["clip_path"])
            y, info = T.prepare(x, r["speech_start_s"], r["speech_end_s"],
                                S.rng_for(seed, VERSION, r["clip_id"]))
            A.write_wav(dst, y)
        y = A.read_wav(dst)
        if len(y) != C.SR:
            raise ValueError(f"{dst} has {len(y)} samples, expected {C.SR}")
        st = A.stats(y)
        rows.append({**r, "duration_s": st["duration_s"], "rms_dbfs": st["rms_dbfs"], **info})
    return pd.DataFrame(rows)


def split_table(details):
    order = [c for c in C.CLASSES if c in set(details["label"])]
    tab = details.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(order)
    tab = tab[["train", "test"]]
    tab["total"] = tab.sum(axis=1)
    folds = (details[details["split"] == "train"].groupby(["label", "fold"]).size()
             .unstack(fill_value=0).reindex(order))
    folds.columns = [f"fold {int(c)}" for c in folds.columns]
    return tab.join(folds).fillna(0).astype(int)


def readme(details, out, n_rejected, n_checked):
    tab = split_table(details)
    src = details.groupby(["label", "source"]).size().unstack(fill_value=0).reindex(tab.index)
    only = {s: [c for c in src.index if src.loc[c, s] == src.loc[c].sum()] for s in src.columns}
    lines = ["| class | train | test | total |", "|---|---:|---:|---:|"]
    for cls, r in tab.iterrows():
        lines.append(f"| `{cls}` | {r['train']:,} | {r['test']:,} | {r['total']:,} |")
    t = tab.sum()
    lines.append(f"| **total** | **{t['train']:,}** | **{t['test']:,}** | **{t['total']:,}** |")
    fold_sizes = ", ".join(f"{c}: {t[c]:,}" for c in tab.columns if c.startswith("fold"))
    grab = int(tab.loc["grab", "total"]) if "grab" in tab.index else 0
    text = f"""# dataset_v1 — voice commands for a robot arm (22 classes)

Every clip is **1 second** of one spoken command (or background noise):
16 kHz, mono, 16-bit WAV. The task: listen to a clip, predict its `label`.

## What is inside

```text
dataset_v1/
├── README.md      this file
├── train/         train00001.wav ... train{t['train']:05d}.wav
├── test/          test00001.wav  ... test{t['test']:05d}.wav
├── train.csv      file, label, fold, speaker
├── test.csv       file, label, speaker
├── details.csv    extra information about every clip (optional)
└── noise/         long background-noise recordings, only for data augmentation
```

`train.csv` looks like this:

```text
file,label,fold,speaker
train00001.wav,yes,3,sc_a19452d5
train00002.wav,_unknown_,0,mswc_03775a0322e9b6d1
```

- `file`: the wav file in `train/` (or `test/` for test.csv)
- `label`: the class to predict (22 classes, below)
- `fold`: 0–4, for 5-fold cross-validation (train only)
- `speaker`: who said it. One speaker is never in both train and test, and never in
  two folds, so a model is always tested on **voices it has never heard**.

## How to use it

1. **Compare models with 5-fold cross-validation on `train.csv`.** Round *k* (k = 0..4):
   train on the rows with `fold != k`, evaluate on the rows with `fold == k`. Report
   the mean ± std of the 5 scores. Everybody uses the same folds, so results compare fairly.
2. **Final check on `test.csv`, once.** Train the final model on all of `train.csv`,
   then score it on `test.csv`. Do not tune anything on the test set.
3. Headline metric: **macro-F1** (the classes are not the same size).

```python
import pandas as pd
train = pd.read_csv("dataset_v1/train.csv")
for k in range(5):
    tr, va = train[train.fold != k], train[train.fold == k]
    # fit on tr, evaluate on va
```

Listening tip: the Windows *Media Player* app cuts the start/end of very short files,
so clips can sound chopped there. Use VS Code, VLC, Audacity or `IPython.display.Audio`.

## Classes

| group (robot meaning) | classes |
|---|---|
| trigger | move, pick, grab |
| object | blue box, green box, red box, black box |
| destination | hand, station, base |
| jog | forward, backward, left, right |
| release | place, drop |
| confirm / reject | yes, no |
| other | home, stop |
| extra | `_unknown_` (any other word), `_silence_` (background noise, no speech) |

{chr(10).join(lines)}

Train folds: {fold_sizes} clips.

## How it was made (short)

- **Sources**: Google Speech Commands v2 and the English part of the MLCommons
  Multilingual Spoken Words Corpus (MSWC).
- **Object classes** (`blue box` …) are made by joining two clips of the **same
  speaker** ("blue" + short pause + "box"). They are not natural two-word recordings.
- **Cleaning**: removed clips that failed to decode, were clipped, too quiet, too short,
  had (almost) no speech, or had the word cut off at the edge ({n_rejected:,} of {n_checked:,}).
- **Balance**: at most {CEILING:,} clips per command word, `_unknown_` {round(UNKNOWN_FACTOR * CEILING):,}
  clips over many different words, at most {PER_SPEAKER} clips per speaker per class.
- **Per clip**: exactly 1.0 s, the word moved to the middle, and digital-silence padding
  replaced by quiet background noise, so every source sounds alike.

## Know before you train

- The classes are not the same size: `grab` has only {grab} clips (all that exist).
  Use class weights or augmentation, and report macro-F1.
- Some words come from one source only (`no` only from Speech Commands;
  {", ".join(f"`{c}`" for c in only.get("mswc", []))} only from MSWC).
- Object classes are joined clips (see above).
- MSWC labels were made automatically, so a few wrong clips may remain.

## Licence and credits

Both sources are **CC BY 4.0**; this dataset is shared under CC BY 4.0 too.

- P. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*,
  arXiv:1804.03209, 2018. Google, CC BY 4.0.
- M. Mazumder et al., *Multilingual Spoken Words Corpus*, NeurIPS Datasets and
  Benchmarks Track, 2021. MLCommons, CC BY 4.0 (built from Mozilla Common Voice).

Built {date.today().isoformat()} with `dataset/data_pipeline/build_v1.py` (seed {SEED}).
sha256 of `train.csv`: `{R.sha256(out / "train.csv")}`,
`test.csv`: `{R.sha256(out / "test.csv")}`. The zip's own sha256 is on the release page.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def build(qc, limit):
    sel = select(qc, CEILING)
    if limit:
        sel = pd.concat([g.sample(min(len(g), limit), random_state=SEED)
                         for _, g in sel.groupby("label")])
    sel = M.add_clip_ids(sel)
    sel = SP.holdout_and_folds(sel, N_FOLDS, SEED)
    SP.check_no_leak(sel)
    sel = SP.number_files(sel, S.rng_for(SEED, VERSION, "file names"))

    out = C.GENERATED / (f"{NAME}_test" if limit else NAME)
    stale = [p for p in ["audio", "manifest.csv", "folds.csv"] if (out / p).exists()]
    if stale:
        raise RuntimeError(f"{out} still holds the old layout ({', '.join(stale)}); "
                           f"delete the folder and build again")
    out.mkdir(parents=True, exist_ok=True)
    old = {}
    if (out / "details.csv").exists():
        prev = pd.read_csv(out / "details.csv")
        old = dict(zip(prev["file"], prev["clip_id"]))
    print(f"Building {out} : {len(sel):,} clips")

    done = write_clips(sel, out, old)
    expected = {f"{s}/{f}" for s, f in zip(done["split"], done["file"])}
    stray = [p for d in ["train", "test"] for p in (out / d).glob("*.wav")
             if p.relative_to(out).as_posix() not in expected]
    if stray:
        raise RuntimeError(f"{len(stray)} wav files in {out} are not in this build "
                           f"(e.g. {stray[0].name}); delete the folder and build again")

    train, test, details = M.release_tables(done)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    details.to_csv(out / "details.csv", index=False)
    (out / "noise").mkdir(exist_ok=True)
    for f in sorted((C.NOISE_DIR / "sc_background").glob("*.wav")):
        if not (out / "noise" / f.name).exists():
            shutil.copy2(f, out / "noise" / f.name)
    cls_rows = qc[qc["cls"].notna()]
    readme(details, out, int((~cls_rows["keep"]).sum()), len(cls_rows))

    # ---- summary
    pd.set_option("display.width", 170)
    tab = split_table(details)
    print("\nClips per class (train / test, and the 5 train folds):")
    print(tab.to_string())
    t = tab.sum()
    print(f"\ntrain {t['train']:,} ({100 * t['train'] / t['total']:.1f} %), "
          f"test {t['test']:,} ({100 * t['test'] / t['total']:.1f} %); "
          f"speakers: train {details.loc[details.split == 'train', 'speaker'].nunique():,}, "
          f"test {details.loc[details.split == 'test', 'speaker'].nunique():,}, shared 0 (checked)")
    new = done.dropna(subset=["shift_s"])
    if len(new):
        moved, filled = new["shift_s"].abs() > 0, new["filled_s"] > 0
        print(f"Re-centred {int(moved.sum()):,} of {len(new):,} new clips; "
              f"zero padding filled in {int(filled.sum()):,}")

    if limit:
        print(f"\n--limit was used: test build in {out}, no zip.")
        return
    zip_path = C.GENERATED / f"{NAME}.zip"
    print(f"\nZipping to {zip_path} ...")
    n = R.zip_folder(out, zip_path)
    gb = zip_path.stat().st_size / 1e9
    digest = R.sha256(zip_path)
    (C.GENERATED / f"{NAME}.zip.sha256").write_text(f"{digest}  {zip_path.name}\n")
    print(f"{n:,} files, {gb:.2f} GB, sha256 {digest}")
    if gb > MAX_ZIP_GB:
        raise SystemExit(f"zip is {gb:.2f} GB, over the {MAX_ZIP_GB} GB limit for a release asset")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", help="comma-separated ceilings: print counts only")
    ap.add_argument("--limit", type=int, default=0, help="quick test: clips per class, no zip")
    args = ap.parse_args()
    qc = C.load_qc()
    if args.preview:
        preview(qc, [int(c) for c in args.preview.split(",")])
        return
    build(qc, args.limit)


if __name__ == "__main__":
    main()
