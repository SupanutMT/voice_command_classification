r"""
make_silence.py - more variety and more groups for the _silence_ class

the original _silence_ clips come from only 6 background-noise files (6 groups), which
is too few for a grouped k-fold. this step adds:
    1. gain-scaled cuts: random 1 s cuts of every background file, scaled by
       GAIN_DB (-20..0 dB). each cut lies inside one BLOCK_S block of its file and
       belongs to that block's group (scnoise_<file>_b<k>), the same group qc_eda.py
       gives the original clips of that block, so one stretch of recording never
       lands in both train and test
    2. synthetic low-level noise: white / pink / brown at SYNTH_DBFS, one group per
       noise type and seed block (synth_<type>_s<k>)

writes interim\clips\open\silence_extra\{gain,synthetic}\*.wav + interim\manifest_silence.csv

safe to stop and re-run: everything is fixed by SEED, existing wav files are kept

use (from the dataset\ folder, inside torch_env):
    python -m data_pipeline.steps.make_silence --limit 3    quick test: 3 clips per file / type, no manifest
    python -m data_pipeline.steps.make_silence              full run
"""
import argparse
import zlib

import numpy as np
import pandas as pd

from data_pipeline import config as C
from data_pipeline.utils import audio as A
from data_pipeline.utils import noise as N

BLOCK_S = 10.0                  # one group per 10 s block of a background file
GAIN_PER_FILE = 100             # gain-scaled cuts per background file
GAIN_DB = (-20.0, 0.0)
SYNTH_TYPES = ["white", "pink", "brown"]
SYNTH_BLOCKS = 10               # seed blocks (= groups) per noise type
SYNTH_PER_BLOCK = 10
SYNTH_DBFS = (-70.0, -35.0)     # low-level: quiet room to soft hiss
SEED = 0

OUT_DIR = C.CLIPS / "open" / "silence_extra"
MANIFEST = C.INTERIM / "manifest_silence.csv"
COLUMNS = ["clip_path", "word", "role", "source", "speaker", "gender", "session", "mic",
           "position", "distance_cm", "condition", "valid", "orig_path", "duration_s",
           "rms_dbfs", "peak", "clip_frac", "error", "quality_ok"]


def rng_for(*key):
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])


def row(dst, source, speaker, orig_path, y):
    return {"clip_path": dst.relative_to(C.INTERIM).as_posix(), "word": C.SILENCE,
            "role": "silence", "source": source, "speaker": speaker, "gender": "",
            "session": "", "mic": "unknown", "position": "", "distance_cm": "",
            "condition": "", "valid": True, "orig_path": orig_path, **A.stats(y), "error": ""}


def save(dst, y):
    if not dst.exists():
        A.write_wav(dst, y)
    return A.read_wav(dst)                       # stats of what is really on disk


def gain_cuts(limit):
    rows, win, blk = [], C.SR, int(BLOCK_S * C.SR)
    for f in sorted((C.NOISE_DIR / "sc_background").glob("*.wav")):
        x = A.read_wav(f)
        n_blocks = len(x) // blk                 # a short last block is left out
        rng = rng_for("gain", f.stem)
        for i in range(limit or GAIN_PER_FILE):
            k = int(rng.integers(n_blocks))
            s = k * blk + int(rng.integers(blk - win + 1))
            g = rng.uniform(*GAIN_DB)
            dst = OUT_DIR / "gain" / f"{f.stem}_g{i:03d}.wav"
            y = save(dst, x[s:s + win] * np.float32(10 ** (g / 20)))
            rows.append(row(dst, "sc_noise_gain", f"scnoise_{f.stem}_b{k}",
                            f"_background_noise_/{f.name}@{s / C.SR:.2f}s gain {g:+.1f}dB", y))
    return rows


def synthetic(limit):
    rows = []
    for kind in SYNTH_TYPES:
        for k in range(SYNTH_BLOCKS):
            rng = rng_for("synth", kind, k)
            for i in range(SYNTH_PER_BLOCK):
                if limit and k * SYNTH_PER_BLOCK + i >= limit:
                    break
                lvl = rng.uniform(*SYNTH_DBFS)
                dst = OUT_DIR / "synthetic" / f"{kind}_s{k}_{i:02d}.wav"
                y = save(dst, N.noise_bed(C.SR, 10 ** (lvl / 20), kind, rng))
                rows.append(row(dst, "synthetic", f"synth_{kind}_s{k}",
                                f"synthetic {kind} noise {lvl:.1f}dBFS", y))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="quick test: clips per file / noise type, no manifest")
    args = ap.parse_args()

    df = pd.DataFrame(gain_cuts(args.limit) + synthetic(args.limit), columns=COLUMNS)
    # silence is quiet on purpose, so no loudness limit here; clipping still counts
    df["quality_ok"] = df["clip_frac"] < C.MAX_CLIP_FRAC

    print()
    tab = df.groupby("source").agg(clips=("clip_path", "size"), ok=("quality_ok", "sum"),
                                   groups=("speaker", "nunique"),
                                   rms_min=("rms_dbfs", "min"), rms_max=("rms_dbfs", "max"))
    print("New _silence_ clips:")
    print(tab.to_string())
    print(f"\nTotal: {len(df):,} clips, {df['speaker'].nunique()} groups, "
          f"{int((~df['quality_ok']).sum())} clipped")
    if args.limit:
        print("\n--limit was used: test only, manifest NOT written.")
        return
    df.to_csv(MANIFEST, index=False)
    print(f"\nSaved {MANIFEST}")


if __name__ == "__main__":
    main()
