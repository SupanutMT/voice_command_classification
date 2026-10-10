r"""
ingest_open.py - step P2: turn the open datasets into standard clips + manifest_open.csv

what it does
    speech commands v2
        - all clips of our words (yes, no, left, right, forward, backward, stop)
        - up to SC_UNKNOWN_PER_WORD clips of every other word  -> _unknown_
        - _background_noise_ files: cut into 1 s pieces -> _silence_,
          and copied whole to clips\noise\ for augmentation
    mswc english (what extract_mswc.py kept)
        - vocabulary words + colour/box parts, and the unknown_pool sample
        - speaker id + gender + valid flag joined from splits.tar.gz
    every clip -> 16 kHz, mono, 16-bit wav under interim\clips\open\...
    one row per clip -> interim\manifest_open.csv

safe to stop and re-run: clips that already exist are not decoded again

use (from the dataset folder, inside torch_env):
    python -m data_pipeline.steps.ingest_open --limit 50     quick test: 50 clips per source, no manifest
    python -m data_pipeline.steps.ingest_open                 full run
"""
import argparse
import os
import random
import shutil
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

from data_pipeline import config as C

FFMPEG = shutil.which("ffmpeg")


# ---------------------------------------------------------------- audio helpers
def load_16k_mono(path):
    """decode any wav/opus file -> float32 mono at 16 kHz"""
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        if FFMPEG is None:
            raise
        # fallback for soundfile builds without opus support
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-f", "s16le",
                              "-ac", "1", "-ar", str(C.SR), "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sr != C.SR:
        g = gcd(sr, C.SR)
        x = resample_poly(x, C.SR // g, sr // g).astype(np.float32)
    return x


def stats(x):
    """duration, loudness and clipping of one clip"""
    n = len(x)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if n else 0.0
    return {
        "duration_s": round(n / C.SR, 4),
        "rms_dbfs": round(20 * np.log10(rms + 1e-9), 2),
        "peak": round(float(np.abs(x).max()) if n else 0.0, 4),
        "clip_frac": round(float(np.mean(np.abs(x) >= 0.999)) if n else 0.0, 5),
    }


def write_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), C.SR, subtype="PCM_16")


def process(job):
    """worker: decode + resample + save one clip, return its manifest row"""
    row = {k: v for k, v in job.items() if k != "src"}
    dst = C.ROOT / job["clip_path"]
    try:
        if dst.exists():                        # already done in an earlier run
            x, _ = sf.read(str(dst), dtype="float32")
        else:
            x = load_16k_mono(job["src"])
            write_wav(dst, x)
        row.update(stats(x))
        row["error"] = ""
    except Exception as e:                      # keep going, report at the end
        row.update({"duration_s": 0, "rms_dbfs": -200, "peak": 0, "clip_frac": 0})
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


# ---------------------------------------------------------------- job builders
def rel(p):
    return Path(p).relative_to(C.ROOT).as_posix()


def base_row(**kw):
    row = {"clip_path": "", "word": "", "role": "", "source": "", "speaker": "",
           "gender": "", "session": "", "mic": "unknown", "position": "", "distance_cm": "",
           "condition": "", "valid": True, "orig_path": ""}
    row.update(kw)
    return row


def find_sc_root(d):
    """the extracted folder may be nested one level; find the folder holding 'yes'"""
    for cand in [d, *[p for p in d.iterdir() if p.is_dir()]]:
        if (cand / "yes").is_dir():
            return cand
    raise FileNotFoundError(f"could not find the speech commands word folders under {d}")


def speech_commands_jobs(limit):
    root = find_sc_root(C.SC_DIR)
    rng = random.Random(0)
    jobs = []
    for wdir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        word = wdir.name.lower()
        files = sorted(wdir.glob("*.wav"))
        if word in C.TOKENS:
            role = "vocab"
        elif word in C.OBJECT_PARTS:
            role = "part"
        else:
            role = "unknown"
            if len(files) > C.SC_UNKNOWN_PER_WORD:
                files = sorted(rng.sample(files, C.SC_UNKNOWN_PER_WORD))
        for f in files:
            dst = C.CLIPS / "open" / "speech_commands" / word / f.name
            jobs.append(dict(base_row(clip_path=rel(dst), word=word, role=role,
                                      source="speech_commands",
                                      speaker="sc_" + f.name.split("_nohash_")[0],
                                      orig_path=f"{word}/{f.name}"), src=str(f)))
    if limit:
        jobs = rng.sample(jobs, min(limit, len(jobs)))
    return jobs, root


def mswc_speakers(needed_links):
    """LINK -> (speaker, gender, valid) for the clips we kept, read from splits.tar.gz"""
    out = {}
    with tarfile.open(C.MSWC_SPLITS, "r:*") as tar:
        for m in tar:
            if not (m.isfile() and m.name.endswith(".csv")):
                continue
            for chunk in pd.read_csv(tar.extractfile(m), chunksize=500_000, dtype=str,
                                     keep_default_na=False):
                # keep_default_na=False: an empty SPEAKER/GENDER cell stays "" instead of NaN
                chunk.columns = chunk.columns.str.strip().str.lower()
                hit = chunk[chunk["link"].isin(needed_links)]
                for link, spk, gen, val in zip(hit["link"], hit["speaker"],
                                               hit["gender"], hit["valid"]):
                    out[link] = (spk, gen, str(val).lower() in ("true", "1"))
    return out


def mswc_jobs(limit):
    idx = pd.read_csv(C.MSWC_INDEX, dtype=str)
    if limit:
        idx = idx.sample(min(limit, len(idx)), random_state=0)
    print(f"  joining speaker ids from {C.MSWC_SPLITS.name} (about a minute) ...")
    spk = mswc_speakers(set(idx["link"]))
    jobs, missing = [], 0
    for link, word, role_idx in zip(idx["link"], idx["word"], idx["role"]):
        sub = "vocab" if role_idx == "vocab" else "unknown_pool"
        if role_idx == "vocab":
            role = "vocab" if word in C.TOKENS else "part"
        else:
            role = "unknown"
        speaker, gender, valid = spk.get(link, ("", "", True))
        speaker = speaker if isinstance(speaker, str) else ""
        gender = gender if isinstance(gender, str) else ""
        missing += not speaker
        stem = Path(link).stem
        dst = C.CLIPS / "open" / "mswc" / sub / word / f"{stem}.wav"
        jobs.append(dict(base_row(clip_path=rel(dst), word=word, role=role, source="mswc",
                                  speaker=("mswc_" + speaker[:16]) if speaker
                                          else f"mswc_nospk_{stem}",
                                  gender=(gender or "").lower(), valid=valid,
                                  orig_path=link),
                         src=str(C.MSWC_DIR / sub / link)))
    if missing:
        print(f"  note: {missing:,} MSWC clips have no speaker id; each gets its own group "
              "so k-fold can still use it")
    return jobs


def silence_rows(sc_root, limit):
    """cut speech commands background noise into 1 s _silence_ clips (main process, few files)"""
    rows = []
    noise_files = sorted((sc_root / "_background_noise_").glob("*.wav"))
    win, hop = int(C.SILENCE_WIN_S * C.SR), int(C.SILENCE_HOP_S * C.SR)
    for f in noise_files:
        x = load_16k_mono(f)
        write_wav(C.NOISE_DIR / "sc_background" / f.name, x)       # full file for augmentation
        starts = range(0, max(len(x) - win, 0) + 1, hop)
        for i, s in enumerate(starts):
            seg = x[s:s + win]
            dst = C.CLIPS / "open" / "speech_commands" / C.SILENCE / f"{f.stem}_{i:04d}.wav"
            if not dst.exists():
                write_wav(dst, seg)
            row = base_row(clip_path=rel(dst), word=C.SILENCE, role="silence",
                           source="speech_commands", speaker=f"scnoise_{f.stem}",
                           orig_path=f"_background_noise_/{f.name}@{s / C.SR:.1f}s")
            row.update(stats(seg))
            row["error"] = ""
            rows.append(row)
            if limit and len(rows) >= limit:
                return rows
    return rows


# ---------------------------------------------------------------- main
def self_test(jobs):
    """decode one mswc clip before starting thousands of workers"""
    probe = next((j for j in jobs if j["source"] == "mswc"), None)
    if probe is None:
        return
    try:
        load_16k_mono(probe["src"])
    except Exception as e:
        raise SystemExit(
            f"\nCould not decode an MSWC .opus file:\n  {probe['src']}\n  {e}\n\n"
            "Fix one of these, then run again:\n"
            "  python -m pip install -U soundfile     (needs libsndfile >= 1.0.29 for opus)\n"
            "  or install ffmpeg and make sure 'ffmpeg' works in this terminal\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="quick test: clips per source, no manifest")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    print("Collecting jobs ...")
    sc, sc_root = speech_commands_jobs(args.limit)
    print(f"  speech commands: {len(sc):,} clips")
    ms = mswc_jobs(args.limit)
    print(f"  mswc:            {len(ms):,} clips")
    jobs = sc + ms
    self_test(jobs)

    print("Cutting background noise into _silence_ clips ...")
    rows = silence_rows(sc_root, args.limit)
    print(f"  silence:         {len(rows):,} clips")

    print(f"Converting {len(jobs):,} clips with {args.workers} workers ...")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in tqdm(pool.map(process, jobs, chunksize=64), total=len(jobs), unit="clip"):
            rows.append(r)

    df = pd.DataFrame(rows)
    df["quality_ok"] = ((df["error"] == "")
                        & df["valid"].astype(bool)
                        & (df["rms_dbfs"] > C.MIN_RMS_DBFS)
                        & (df["clip_frac"] < C.MAX_CLIP_FRAC)
                        & (df["duration_s"] >= C.MIN_DURATION_S))
    df["cls"] = [C.class_of(w, r) for w, r in zip(df["word"], df["role"])]

    # ---- summary
    print()
    n_err = (df["error"] != "").sum()
    print(f"Done. {len(df):,} clips, {n_err:,} failed to decode, "
          f"{(~df['quality_ok']).sum():,} flagged by the basic quality check.")
    if n_err:
        print("First errors:")
        print(df.loc[df["error"] != "", ["orig_path", "error"]].head(5).to_string(index=False))

    summary = (df[df["cls"].notna()]
               .groupby(["cls", "source"])
               .agg(clips=("clip_path", "size"), ok=("quality_ok", "sum"),
                    speakers=("speaker", "nunique"))
               .unstack("source", fill_value=0))
    summary = summary.reindex([c for c in C.CLASSES if c in summary.index])
    pd.set_option("display.width", 160)
    print()
    print("Clips per class (ok = passed the basic quality check):")
    print(summary.to_string())

    if args.limit:
        print("\n--limit was used: test only, manifest NOT written.")
        return
    out = C.ROOT / "manifest_open.csv"
    df.drop(columns=["cls"]).to_csv(out, index=False)
    summary.to_csv(C.ROOT / "ingest_summary.csv")
    print(f"\nSaved {out}  and  ingest_summary.csv")


if __name__ == "__main__":
    main()
