"""
audio_basics.py - the small audio tools every stage uses

In memory a clip is a float32 numpy array with values between -1 and +1,
16,000 samples per second. On disk it is a 16-bit PCM wav file.

Loudness is measured in short frames: 20 ms windows, one every 10 ms. A 1-second
clip therefore has 99 frames. Levels are in dB relative to full scale (dBFS):
0 dB is the loudest possible signal, -20 dB is 10 times quieter in amplitude,
-90 dB is practically digital silence.

Original code: data_pipeline/utils/audio.py and data_pipeline/utils/noise.py
"""
import io

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view

SAMPLE_RATE = 16_000            # samples per second, for every clip in the project
FRAME_LENGTH_S = 0.020          # loudness is measured in 20 ms frames ...
FRAME_HOP_S = 0.010             # ... starting every 10 ms
FRAME_LENGTH = int(FRAME_LENGTH_S * SAMPLE_RATE)     # 320 samples
FRAME_HOP = int(FRAME_HOP_S * SAMPLE_RATE)           # 160 samples

CLIPPING_LEVEL = 0.999          # a sample at or above this is "at full scale"
DIGITAL_SILENCE_RMS = 10 ** (-90 / 20)    # frames quieter than -90 dB are padding, not a room
DEFAULT_NOISE_FLOOR_RMS = 10 ** (-70 / 20)   # used when a clip has no background at all
FADE_S = 0.005                  # 5 ms fade so a cut edge does not click


# ---------------------------------------------------------------- read and write
def read_wav(path):
    """read a 16 kHz wav file -> float32 samples between -1 and +1"""
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sample_rate}")
    return samples.mean(axis=1)                 # mono


def write_wav(path, samples):
    """save float samples as a 16-bit wav (values outside -1..+1 are clipped first)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(samples, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")


def as_saved_on_disk(samples):
    """
    what `samples` look like after write_wav + read_wav, without touching the disk
    (16-bit storage rounds every sample). Used to compare a recomputed clip with
    the file the pipeline wrote.
    """
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(samples, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16", format="WAV")
    buffer.seek(0)
    return sf.read(buffer, dtype="float32")[0]


# ---------------------------------------------------------------- simple measures
def to_db(amplitude):
    """amplitude (rms or peak) -> decibels; tiny values are capped at -180 dB"""
    return 20 * np.log10(np.maximum(amplitude, 1e-9))


def clip_stats(samples):
    """length, loudness, peak and clipping of one clip (the columns of every manifest)"""
    n_samples = len(samples)
    if n_samples == 0:
        return {"duration_s": 0.0, "rms_dbfs": round(20 * np.log10(1e-9), 2),
                "peak": 0.0, "clip_frac": 0.0}
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return {
        "duration_s": round(n_samples / SAMPLE_RATE, 4),
        "rms_dbfs": round(20 * np.log10(rms + 1e-9), 2),
        "peak": round(float(np.abs(samples).max()), 4),
        "clip_frac": round(float(np.mean(np.abs(samples) >= CLIPPING_LEVEL)), 5),
    }


# ---------------------------------------------------------------- loudness over time
def frame_loudness(samples):
    """
    rms loudness of every 20 ms frame, one frame every 10 ms

    sliding_window_view makes every possible 320-sample window; [::FRAME_HOP] keeps
    one window every 160 samples.
    """
    if len(samples) < FRAME_LENGTH:
        samples = np.pad(samples, (0, FRAME_LENGTH - len(samples)))
    frames = sliding_window_view(samples, FRAME_LENGTH)[::FRAME_HOP]
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))


def loud_part_rms(samples):
    """rms of the loud part of a clip: the frames within 10 dB of the loudest frame"""
    loudness = frame_loudness(samples)
    is_loud = to_db(loudness) > to_db(loudness.max()) - 10
    return float(np.sqrt(np.mean(loudness[is_loud] ** 2)))


def noise_floor(samples):
    """
    background-noise level of a clip = the 10th percentile of its frame loudness

    MSWC clips are padded with exact zeros; those frames are not background noise,
    so frames below -90 dB are ignored. A clip with no real background at all
    gets a quiet default (-70 dB).
    """
    loudness = frame_loudness(samples)
    real_audio = loudness[loudness > DIGITAL_SILENCE_RMS]
    if len(real_audio) == 0:
        return DEFAULT_NOISE_FLOOR_RMS
    return float(np.percentile(real_audio, 10))


# ---------------------------------------------------------------- noise and fades
def make_noise(n_samples, rms, colour="white", rng=None):
    """
    n_samples of random noise at the given rms level

    white noise has the same power at every frequency; pink noise (power ~ 1/f)
    and brown noise (power ~ 1/f^2) are darker. They are made by shaping white
    noise in the frequency domain.
    """
    rng = rng or np.random.default_rng()
    noise = rng.standard_normal(n_samples)
    if colour != "white":
        spectrum = np.fft.rfft(noise)
        frequencies = np.fft.rfftfreq(n_samples)
        frequencies[0] = frequencies[1] if n_samples > 1 else 1.0    # avoid dividing by 0
        if colour == "pink":
            spectrum /= np.sqrt(frequencies)
        else:                                   # brown
            spectrum /= frequencies
        noise = np.fft.irfft(spectrum, n_samples)
    noise = noise - noise.mean()
    unit_rms_noise = (noise / (np.sqrt(np.mean(noise ** 2)) + 1e-12)).astype(np.float32)
    return unit_rms_noise * np.float32(rms)


def fade_edges(samples):
    """5 ms smooth fade-in and fade-out (a raised cosine) so a cut edge does not click"""
    n_fade = min(int(FADE_S * SAMPLE_RATE), len(samples) // 2)
    if n_fade == 0:
        return samples
    ramp_up = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_fade))
    faded = samples.copy()
    faded[:n_fade] *= ramp_up
    faded[-n_fade:] *= ramp_up[::-1]
    return faded
