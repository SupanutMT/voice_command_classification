"""
noise.py - background-noise tools: measure a clip's noise floor, make matching noise

used to fill gaps and padding with quiet noise instead of digital silence (an exact
zero stretch is a give-away the model could learn), and later for synthetic
_silence_ clips
"""
import numpy as np

from data_pipeline.utils.audio import frame_rms


DEFAULT_FLOOR_RMS = 10 ** (-70 / 20)      # used when a clip has no real background at all
DIGITAL_ZERO_RMS = 10 ** (-90 / 20)       # quieter frames are padding, not room noise


def noise_floor_rms(x, pct=10):
    """
    rms of the quietest frames of a clip = its background-noise level

    MSWC clips are padded with exact zeros, so frames below DIGITAL_ZERO_RMS are
    ignored; a clip with no real background returns DEFAULT_FLOOR_RMS
    """
    r = frame_rms(x)
    r = r[r > DIGITAL_ZERO_RMS]
    return float(np.percentile(r, pct)) if len(r) else DEFAULT_FLOOR_RMS


def colored_noise(n, kind="white", rng=None):
    """unit-rms noise; kind = white / pink (1/f power) / brown (1/f^2 power)"""
    rng = rng or np.random.default_rng()
    white = rng.standard_normal(n)
    if kind != "white":
        spec = np.fft.rfft(white)
        f = np.fft.rfftfreq(n)
        f[0] = f[1] if n > 1 else 1.0
        spec /= np.sqrt(f) if kind == "pink" else f
        white = np.fft.irfft(spec, n)
    y = white - white.mean()
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def noise_bed(n, rms, kind="white", rng=None):
    """n samples of noise at the given rms"""
    return colored_noise(n, kind, rng) * np.float32(rms)
