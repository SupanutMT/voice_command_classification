"""
stage6_clean_clip.py - the three fixes applied to every clip while dataset_v1 is written

1. fit_length          exactly 16,000 samples (1.0 s): longer clips lose the same amount
                       at both ends, shorter clips get zeros at both ends
2. move_word_to_centre the word's centre goes to 0.5 s. The clip is rotated (np.roll):
                       background that falls off one end comes back at the other end,
                       so no speech is lost and nothing is invented. Offsets under 50 ms
                       are left alone.
3. fill_zero_padding   runs of exact zeros (10 ms or longer, mostly MSWC padding) are
                       replaced by quiet white noise at the clip's own background level.
                       Digital silence only exists in one source, so a model could learn
                       "zeros = MSWC" instead of the word (decision Q3).

Why at build time, not as new interim files: interim stays a faithful copy of the
sources, and there is no second copy of 100,000 files (decision Q1).

Original code: data_pipeline/utils/transform.py
"""
import numpy as np

from readable_pipeline.audio_basics import SAMPLE_RATE, loud_part_rms, make_noise, noise_floor

CLIP_LENGTH = SAMPLE_RATE       # 1.0 s
MIN_SHIFT_S = 0.05              # a word less than 50 ms off-centre is left where it is
MIN_ZERO_RUN_S = 0.01           # shorter runs of zeros are normal zero crossings of a wave
FILL_BELOW_SPEECH_DB = 35.0     # fill noise is at least 35 dB below the speech ...
FILL_MAX_DBFS = -50.0           # ... and never louder than -50 dBFS


def fit_length(samples, length=CLIP_LENGTH):
    if len(samples) > length:
        cut = (len(samples) - length) // 2
        return samples[cut:cut + length]
    if len(samples) < length:
        before = (length - len(samples)) // 2
        after = length - len(samples) - before
        return np.pad(samples, (before, after))
    return samples


def move_word_to_centre(samples, speech_start_s, speech_end_s):
    """returns (clip, shift in seconds); positive shift = moved to the right"""
    if speech_start_s is None or np.isnan(speech_start_s) or np.isnan(speech_end_s):
        return samples, 0.0                     # no word found (e.g. _silence_)
    clip_middle_s = 0.5 * len(samples) / SAMPLE_RATE
    word_middle_s = (speech_start_s + speech_end_s) / 2
    shift_s = clip_middle_s - word_middle_s
    if abs(shift_s) < MIN_SHIFT_S:
        return samples, 0.0
    return np.roll(samples, int(round(shift_s * SAMPLE_RATE))), shift_s


def zero_runs(samples, min_length):
    """
    (start, end) of every run of exact zeros that is at least min_length samples long

    is_zero marked as 0/1 with a 0 added at both ends; its difference is +1 where a
    run starts and -1 just after a run ends
    """
    is_zero = np.concatenate([[0], (samples == 0).astype(np.int8), [0]])
    change = np.diff(is_zero)
    run_starts = np.flatnonzero(change == 1)
    run_ends = np.flatnonzero(change == -1)
    long_enough = run_ends - run_starts >= min_length
    return list(zip(run_starts[long_enough], run_ends[long_enough]))


def fill_zero_padding(samples, rng):
    """returns (clip, number of filled samples)"""
    runs = zero_runs(samples, int(MIN_ZERO_RUN_S * SAMPLE_RATE))
    if not runs:
        return samples, 0
    fill_level = min(noise_floor(samples),
                     loud_part_rms(samples) * 10 ** (-FILL_BELOW_SPEECH_DB / 20),
                     10 ** (FILL_MAX_DBFS / 20))
    filled = samples.copy()
    for start, end in runs:
        filled[start:end] = make_noise(end - start, fill_level, "white", rng)
    return filled, sum(end - start for start, end in runs)


def clean_clip(samples, speech_start_s, speech_end_s, rng):
    """all three fixes, in this order. returns (clip, info)"""
    samples = fit_length(samples)
    samples, shift_s = move_word_to_centre(samples, speech_start_s, speech_end_s)
    samples, n_filled = fill_zero_padding(samples, rng)
    info = {"shift_s": round(shift_s, 3), "filled_s": round(n_filled / SAMPLE_RATE, 3)}
    return samples.astype(np.float32), info
