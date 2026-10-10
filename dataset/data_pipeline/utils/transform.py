"""
transform.py - per-clip fixes applied while a build copies clips into a release

    fit_length          pad / trim to exactly 1.0 s (centred)
    recentre            move the word to the middle of the clip
    fill_zero_padding   replace digital-zero padding (MSWC) with matched low noise
    prepare             all three, in that order
"""
import numpy as np

from data_pipeline import config as C
from data_pipeline.utils import audio as A
from data_pipeline.utils import noise as N

MIN_SHIFT_S = 0.05              # smaller offsets are left alone
MIN_ZERO_RUN_S = 0.01           # shorter runs of exact zeros are real waveform crossings
FILL_BELOW_SPEECH_DB = 35.0     # fill noise is at least this far below the speech ...
FILL_MAX_DBFS = -50.0           # ... and never louder than this


def fit_length(x, n=C.SR):
    if len(x) > n:
        s = (len(x) - n) // 2
        return x[s:s + n]
    if len(x) < n:
        s = (n - len(x)) // 2
        return np.pad(x, (s, n - len(x) - s))
    return x


def recentre(x, start_s, end_s):
    """
    rotate the clip so the word's centre lands at the middle. the part that wraps
    around is background from the far side of the word (the word always fits, because
    it is <= 1 s long), so no speech is lost and nothing new is invented.
    returns (clip, shift in seconds)
    """
    if start_s is None or np.isnan(start_s) or np.isnan(end_s):
        return x, 0.0
    shift = 0.5 * len(x) / C.SR - (start_s + end_s) / 2
    if abs(shift) < MIN_SHIFT_S:
        return x, 0.0
    return np.roll(x, int(round(shift * C.SR))), shift


def zero_runs(x, min_len):
    """(start, end) of every run of exact zeros at least min_len samples long"""
    z = np.concatenate([[0], (x == 0).astype(np.int8), [0]])
    d = np.diff(z)
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    keep = ends - starts >= min_len
    return list(zip(starts[keep], ends[keep]))


def fill_zero_padding(x, rng):
    """fill digital-silence runs with white noise at the clip's own noise-floor level"""
    runs = zero_runs(x, int(MIN_ZERO_RUN_S * C.SR))
    if not runs:
        return x, 0
    lvl = min(N.noise_floor_rms(x), A.speech_rms(x) * 10 ** (-FILL_BELOW_SPEECH_DB / 20),
              10 ** (FILL_MAX_DBFS / 20))
    y = x.copy()
    for s, e in runs:
        y[s:e] = N.noise_bed(e - s, lvl, "white", rng)
    return y, sum(e - s for s, e in runs)


def prepare(x, start_s, end_s, rng):
    """fit to 1 s, re-centre the word, fill zero padding. returns (clip, info)"""
    x = fit_length(x)
    x, shift = recentre(x, start_s, end_s)
    x, filled = fill_zero_padding(x, rng)
    return x.astype(np.float32), {"shift_s": round(shift, 3), "filled_s": round(filled / C.SR, 3)}
