"""
audio.py - small audio tools shared by every step and build script

every clip in this project is 16 kHz, mono, float32 in [-1, 1] while in memory,
and 16-bit PCM wav on disk
"""
import numpy as np
import soundfile as sf

from data_pipeline import config as C

FRAME_S = 0.020                 # frame length for energy measures
HOP_S = 0.010                   # hop between frames


# ---------------------------------------------------------------- read / write
def read_wav(path):
    """16 kHz mono wav -> float32 array (raises if the sample rate is wrong)"""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != C.SR:
        raise ValueError(f"{path}: expected {C.SR} Hz, got {sr}")
    return x.mean(axis=1)


def write_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), C.SR, subtype="PCM_16")


def stats(x):
    """duration, loudness and clipping of one clip (same columns as the manifests)"""
    n = len(x)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if n else 0.0
    return {
        "duration_s": round(n / C.SR, 4),
        "rms_dbfs": round(20 * np.log10(rms + 1e-9), 2),
        "peak": round(float(np.abs(x).max()) if n else 0.0, 4),
        "clip_frac": round(float(np.mean(np.abs(x) >= 0.999)) if n else 0.0, 5),
    }


def db(v):
    return 20 * np.log10(np.maximum(v, 1e-9))


# ---------------------------------------------------------------- energy
def frame_rms(x):
    """rms of each FRAME_S frame, one value every HOP_S"""
    flen, hop = int(FRAME_S * C.SR), int(HOP_S * C.SR)
    if len(x) < flen:
        x = np.pad(x, (0, flen - len(x)))
    n = 1 + (len(x) - flen) // hop
    idx = np.arange(flen)[None, :] + hop * np.arange(n)[:, None]
    return np.sqrt(np.mean(x[idx].astype(np.float64) ** 2, axis=1))


def speech_bounds(x, rel_db=-40.0, floor_margin_db=8.0, bridge_s=0.25, pad_s=0.03):
    """
    sample range (start, end) of the main word in a clip

    a frame counts as speech when it is louder than BOTH
        - the loudest frame + rel_db  (relative to the clip's peak), and
        - the noise floor + floor_margin_db
    the speech region is the run of speech frames around the loudest frame; silent
    gaps shorter than bridge_s are bridged (the /k/ closure before the quiet /s/ of
    "box" can last ~150 ms), longer gaps end the region, so a neighbour word cut in by
    forced alignment is left out. rel_db = -40 keeps quiet fricatives (/s/ is often
    25-35 dB below the vowel).
    pad_s of pre-roll and post-roll is kept. returns None when no speech is found.
    """
    r = db(frame_rms(x))
    real = r[r > -90]                           # skip zero padding (MSWC clips have it)
    floor = np.percentile(real, 10) if len(real) else -90.0
    # in zero-padded clips the "floor" can be the speech itself, so the floor rule may
    # never push the threshold closer than 20 dB to the peak (that would cut the word)
    thr = max(r.max() + rel_db, min(floor + floor_margin_db, r.max() - 20.0))
    on = r > thr
    if not on.any():
        return None
    peak = int(np.argmax(r))
    gap_max = int(round(bridge_s / HOP_S))

    def walk(i, step):
        last, silent = i, 0
        while 0 <= i + step < len(on):
            i += step
            if on[i]:
                last, silent = i, 0
            else:
                silent += 1
                if silent > gap_max:
                    break
        return last

    first, last = walk(peak, -1), walk(peak, +1)
    hop, flen, pad = int(HOP_S * C.SR), int(FRAME_S * C.SR), int(pad_s * C.SR)
    start = max(0, first * hop - pad)
    end = min(len(x), last * hop + flen + pad)
    return start, end


def fade(x, fade_s=0.005):
    """short raised-cosine fade in/out so trimmed edges do not click"""
    n = min(int(fade_s * C.SR), len(x) // 2)
    if n == 0:
        return x
    y = x.copy()
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def speech_rms(x):
    """rms of the loud part of a clip (frames within 10 dB of the loudest)"""
    r = frame_rms(x)
    loud = r[db(r) > db(r.max()) - 10]
    return float(np.sqrt(np.mean(loud ** 2)))


def measure_speech(x, edge_db=-3.0):
    """
    where the word sits in a clip, used by QC and by the build's re-centring

    returns speech_start_s / speech_end_s (None when no speech), the fraction of
    exact-zero samples (MSWC padding), and two cut-off flags: a word is "cut" at an
    edge when the first / last real (non-padding) frame is already within edge_db of
    the loudest frame, i.e. the audio stops in the middle of the sound
    """
    r = db(frame_rms(x))
    out = {"speech_start_s": None, "speech_end_s": None,
           "zero_frac": round(float(np.mean(x == 0)), 3), "cut_start": False, "cut_end": False}
    real = np.nonzero(r > -90)[0]
    b = speech_bounds(x)
    if b is None or len(real) == 0:
        return out
    pk = r.max()
    f0, f1 = real[0], real[-1]
    out.update({
        "speech_start_s": round(b[0] / C.SR, 3),
        "speech_end_s": round(b[1] / C.SR, 3),
        "cut_start": bool(r[f0:f0 + 2].max() - pk > edge_db),
        "cut_end": bool(r[max(f1 - 1, 0):f1 + 1].max() - pk > edge_db),
    })
    return out
