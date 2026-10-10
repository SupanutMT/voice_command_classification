r"""
make_joined.py - build the four object classes ("blue box", "green box", "red box",
"black box") by joining same-speaker MSWC clips: <colour> + short gap + "box"

what it does
    1. takes the quality-ok MSWC object parts (role "part") that have a real speaker id
    2. for each colour, keeps the speakers who said BOTH that colour and "box"
    3. makes up to PAIRS_PER_SPEAKER pairs per speaker, using different takes first
    4. trims each word by energy (utils.audio.speech_bounds, ~30 ms pre/post-roll)
    5. joins colour + GAP_MS gap + box on top of a quiet noise bed whose level matches
       the clips' own noise floor (no digital-silence holes); box is level-matched
       to the colour word (at most +-MAX_GAIN_DB)
    6. if longer than 1.0 s: retry with the shortest gap, else REJECT (never sped up);
       shorter clips are centred in 1.0 s
    7. writes interim\clips\open\joined\<colour>_box\<speaker>_<k>.wav
       and interim\manifest_joined.csv (same columns as manifest_open.csv)

safe to stop and re-run: the choice of pairs is fixed by SEED, wav files that already
exist are not written again

use (from the dataset\ folder, inside torch_env):
    python -m data_pipeline.steps.make_joined --limit 5     quick test: 5 speakers per colour, no manifest
    python -m data_pipeline.steps.make_joined               full run
"""
import argparse
import zlib

import numpy as np
import pandas as pd

from data_pipeline import config as C
from data_pipeline.utils import audio as A
from data_pipeline.utils import noise as N

COLOURS = ["blue", "green", "red", "black"]
PAIRS_PER_SPEAKER = 2
MIN_WORD_S = 0.12              # a trimmed word shorter than this is a bad cut -> reject
GAP_MS = (50, 150)              # random gap between the two words
MAX_GAIN_DB = 6.0               # level matching of "box" to the colour word
NOISE_BELOW_SPEECH_DB = 35.0    # gap noise is at least this far below the speech
NOISE_MAX_DBFS = -50.0          # ... and never louder than this
SEED = 0

OUT_DIR = C.CLIPS / "open" / "joined"
MANIFEST = C.INTERIM / "manifest_joined.csv"
COLUMNS = ["clip_path", "word", "role", "source", "speaker", "gender", "session", "mic",
           "position", "distance_cm", "condition", "valid", "orig_path", "duration_s",
           "rms_dbfs", "peak", "clip_frac", "error", "quality_ok"]


# ---------------------------------------------------------------- pairing
def object_parts():
    """quality-ok MSWC colour/box clips with a real speaker id"""
    df = C.load_manifest()
    p = df[(df["role"] == "part") & (df["source"] == "mswc") & df["quality_ok"]
           & ~df["speaker"].str.startswith("mswc_nospk")]
    return p.sort_values("clip_path")


def choose_pairs(colour_rows, box_rows, rng):
    """
    candidate (colour, box) take pairs for one speaker, best first: pair k uses the
    k-th colour take with the k-th box take, so two pairs share no take when the
    speaker has two of each; afterwards every remaining combination as a fallback
    """
    c = colour_rows.sample(frac=1, random_state=rng.integers(1 << 31)).to_dict("records")
    b = box_rows.sample(frac=1, random_state=rng.integers(1 << 31)).to_dict("records")
    n = max(len(c), len(b))
    first = [(c[k % len(c)], b[k % len(b)]) for k in range(n)]
    rest = [(ci, bi) for ci in c for bi in b]
    seen, out = set(), []
    for ci, bi in first + rest:
        key = (ci["clip_path"], bi["clip_path"])
        if key not in seen:
            seen.add(key)
            out.append((ci, bi))
    return out


# ---------------------------------------------------------------- joining
def trimmed(row):
    x = A.read_wav(C.INTERIM / row["clip_path"])
    b = A.speech_bounds(x)
    if b is None:
        return None, x
    return x[b[0]:b[1]], x


def join(colour_row, box_row, gap_ms, rng):
    """return (1-s clip, info) or (None, reason)"""
    cw, c_full = trimmed(colour_row)
    bw, b_full = trimmed(box_row)
    if cw is None or bw is None:
        return None, "no speech"
    if min(len(cw), len(bw)) < MIN_WORD_S * C.SR:
        return None, "too short"

    c_lvl, b_lvl = A.speech_rms(cw), A.speech_rms(bw)
    gain = np.clip(A.db(c_lvl) - A.db(b_lvl), -MAX_GAIN_DB, MAX_GAIN_DB)
    gain = min(gain, A.db(0.98 / max(np.abs(bw).max(), 1e-9)))   # never push box into clipping
    bw = bw * np.float32(10 ** (gain / 20))

    n_total = C.SR                               # exactly 1.0 s
    min_gap = int(GAP_MS[0] / 1000 * C.SR)
    gap = int(gap_ms / 1000 * C.SR)
    if len(cw) + gap + len(bw) > n_total:
        gap = min_gap                            # try the shortest allowed gap
    if len(cw) + gap + len(bw) > n_total:
        return None, "too long"

    floor = min(N.noise_floor_rms(c_full), N.noise_floor_rms(b_full))
    floor = min(floor, c_lvl * 10 ** (-NOISE_BELOW_SPEECH_DB / 20),
                10 ** (NOISE_MAX_DBFS / 20))
    y = N.noise_bed(n_total, floor, "white", rng)

    used = len(cw) + gap + len(bw)
    start = (n_total - used) // 2                # centre in 1.0 s
    y[start:start + len(cw)] += A.fade(cw)
    b0 = start + len(cw) + gap
    y[b0:b0 + len(bw)] += A.fade(bw)
    return y, {"gap_ms": round(gap / C.SR * 1000), "speech_s": used / C.SR}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0,
                    help="quick test: speakers per colour, no manifest")
    args = ap.parse_args()

    parts = object_parts()
    box = parts[parts["word"] == "box"]

    rows, log = [], []
    for colour in COLOURS:
        col = parts[parts["word"] == colour]
        speakers = sorted(set(col["speaker"]) & set(box["speaker"]))
        if args.limit:
            speakers = speakers[:args.limit]
        cls_dir = OUT_DIR / C.token_dir(f"{colour} box")
        for spk in speakers:
            # one generator per (colour, speaker): the same audio whatever the run order
            # or --limit, so resuming never mixes two different choices
            rng = np.random.default_rng([SEED, zlib.crc32(f"{colour}|{spk}".encode())])
            made = 0
            for c_row, b_row in choose_pairs(col[col["speaker"] == spk],
                                             box[box["speaker"] == spk], rng):
                if made == PAIRS_PER_SPEAKER:
                    break
                gap_ms = rng.uniform(*GAP_MS)
                y, info = join(c_row, b_row, gap_ms, rng)
                if y is None:
                    log.append({"colour": colour, "speaker": spk, "result": info})
                    continue
                dst = cls_dir / f"{spk}_{made}.wav"
                if not dst.exists():
                    A.write_wav(dst, y)
                y = A.read_wav(dst)              # stats of what is really on disk
                rows.append({
                    "clip_path": dst.relative_to(C.INTERIM).as_posix(),
                    "word": f"{colour} box", "role": "vocab", "source": "mswc_joined",
                    "speaker": spk, "gender": c_row["gender"], "session": "", "mic": "unknown",
                    "position": "", "distance_cm": "", "condition": "",
                    "valid": bool(c_row["valid"]) and bool(b_row["valid"]),
                    "orig_path": f"{c_row['orig_path']} + {b_row['orig_path']}",
                    **A.stats(y), "error": "",
                })
                log.append({"colour": colour, "speaker": spk, "result": "ok", **info})
                made += 1

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["quality_ok"] = (df["valid"].astype(bool) & (df["rms_dbfs"] > C.MIN_RMS_DBFS)
                        & (df["clip_frac"] < C.MAX_CLIP_FRAC))
    lg = pd.DataFrame(log)

    # ---- summary
    print()
    tab = lg.groupby(["colour", "result"]).size().unstack(fill_value=0).reindex(COLOURS)
    tab["speakers"] = lg.groupby("colour")["speaker"].nunique()
    tab["pairs"] = df.groupby(df["word"].str.split().str[0]).size()
    print("Pairs per class (ok = written, other columns = rejected attempts):")
    print(tab.fillna(0).astype(int).to_string())
    ok = lg[lg["result"] == "ok"]
    print(f"\nTotal joined clips: {len(df):,}   quality_ok: {int(df['quality_ok'].sum()):,}")
    print(f"Gap (ms): mean {ok['gap_ms'].mean():.0f}, min {ok['gap_ms'].min():.0f}, "
          f"max {ok['gap_ms'].max():.0f}")
    print("\nSpeech length inside the 1.0 s clip (colour + gap + box):")
    counts, edges = np.histogram(ok["speech_s"], bins=np.arange(0.5, 1.05, 0.05))
    for n, lo in zip(counts, edges[:-1]):
        print(f"  {lo:.2f}-{lo + 0.05:.2f} s  {n:5d}  {'#' * int(np.ceil(60 * n / max(counts.max(), 1)))}")

    if args.limit:
        print("\n--limit was used: test only, manifest NOT written.")
        return
    df.to_csv(MANIFEST, index=False)
    print(f"\nSaved {MANIFEST}")


if __name__ == "__main__":
    main()
