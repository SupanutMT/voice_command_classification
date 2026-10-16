"""
stage3_silence.py - more variety and more groups for the _silence_ class

The original _silence_ clips come from only 6 background-noise files of Speech
Commands. For grouped k-fold, 6 groups are far too few (one fold would hold a whole
recording). Two kinds of clips are added:

1. gain-scaled cuts: 100 random 1 s cuts of every background file, turned down by
   0 to 20 dB. Each cut lies inside one 10 s block of its file and belongs to that
   block's group (scnoise_<file>_b<block>), the same group QC gives the original
   clips of that block.
2. synthetic noise: white, pink and brown noise between -70 and -35 dBFS (a quiet
   room to a soft hiss). 3 colours x 10 seed blocks x 10 clips; one group per block.

Output of the real pipeline: interim/clips/open/silence_extra/{gain,synthetic}/*.wav
and interim/manifest_silence.csv

Original code: data_pipeline/steps/make_silence.py
"""
import zlib

import numpy as np

from data_pipeline import config
from readable_pipeline.audio_basics import SAMPLE_RATE, make_noise, read_wav

BLOCK_S = 10.0                  # one k-fold group per 10 s block of a background file
CUTS_PER_FILE = 100
GAIN_DB = (-20.0, 0.0)          # each cut is turned down by 0..20 dB
NOISE_COLOURS = ["white", "pink", "brown"]
SYNTHETIC_BLOCKS = 10           # seed blocks (= groups) per noise colour
CLIPS_PER_BLOCK = 10
SYNTHETIC_LEVEL_DBFS = (-70.0, -35.0)
SEED = 0

BACKGROUND_DIR = config.NOISE_DIR / "sc_background"     # the 6 full-length files


def rng_for(*key):
    """one random generator per key, e.g. ("gain", "running_tap")"""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])


def gain_scaled_cuts(noise_file, n_cuts=CUTS_PER_FILE):
    """
    the gain-scaled cuts of one background file:
    list of dicts with name, group, start_s, gain_db and samples
    """
    recording = read_wav(noise_file)
    window = SAMPLE_RATE
    block_length = int(BLOCK_S * SAMPLE_RATE)
    n_blocks = len(recording) // block_length          # a short last block is not used
    rng = rng_for("gain", noise_file.stem)
    cuts = []
    for number in range(n_cuts):
        block = int(rng.integers(n_blocks))
        start = block * block_length + int(rng.integers(block_length - window + 1))
        gain_db = rng.uniform(*GAIN_DB)
        samples = recording[start:start + window] * np.float32(10 ** (gain_db / 20))
        cuts.append({"name": f"{noise_file.stem}_g{number:03d}.wav",
                     "group": f"scnoise_{noise_file.stem}_b{block}",
                     "start_s": start / SAMPLE_RATE, "gain_db": gain_db, "samples": samples})
    return cuts


def synthetic_noise_clips(colour, block):
    """the 10 synthetic clips of one (colour, seed block): list of dicts"""
    rng = rng_for("synth", colour, block)
    clips = []
    for number in range(CLIPS_PER_BLOCK):
        level_dbfs = rng.uniform(*SYNTHETIC_LEVEL_DBFS)
        samples = make_noise(SAMPLE_RATE, 10 ** (level_dbfs / 20), colour, rng)
        clips.append({"name": f"{colour}_s{block}_{number:02d}.wav",
                      "group": f"synth_{colour}_s{block}",
                      "level_dbfs": level_dbfs, "samples": samples})
    return clips
