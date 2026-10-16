"""
stage1_collect.py - from the downloaded open datasets to standard 16 kHz wav clips

Two sources:
    Google Speech Commands v2   one folder per word, 16 kHz wav files
    MSWC English                one folder per word, 48 kHz Opus files, cut from
                                Common Voice sentences by forced alignment

Step A (extract_mswc.py, ran once on the 32 GB archive):
    keep every clip of our words, plus at most 3 clips of every other word for
    _unknown_ (30,000 at most). Forms of our own words ("moved", "boxes") are never
    used as _unknown_, otherwise the labels would contradict each other.
Step B (ingest_open.py):
    Speech Commands: all clips of our words, at most 300 clips of every other word,
    and the 6 long background-noise files cut into 1 s _silence_ clips (every 0.5 s).
    Every clip -> 16 kHz, mono, 16-bit wav in interim/clips/open/...
    One row per clip -> interim/manifest_open.csv

Original code: data_pipeline/steps/extract_mswc.py and data_pipeline/steps/ingest_open.py
"""
import random
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from data_pipeline import config
from readable_pipeline.audio_basics import SAMPLE_RATE

# ---------------------------------------------------------------- step A: MSWC selection
OUR_WORDS = {"move", "pick", "grab", "hand", "station", "base", "forward", "backward",
             "left", "right", "place", "drop", "yes", "no", "home", "stop"}
OBJECT_PARTS = {"blue", "green", "red", "black", "box"}   # joined later into "<colour> box"
KEEP_EVERY_CLIP = OUR_WORDS | OBJECT_PARTS
NEVER_UNKNOWN = KEEP_EVERY_CLIP | {
    "moves", "moved", "moving", "picks", "picked", "picking", "grabs", "grabbed", "grabbing",
    "hands", "handed", "stations", "bases", "based", "forwards", "backwards", "lefts", "rights",
    "places", "placed", "placing", "drops", "dropped", "dropping", "homes", "stops", "stopped",
    "stopping", "boxes", "boxed", "blues", "greens", "reds", "blacks",
}
MSWC_UNKNOWN_PER_WORD = 3
MSWC_UNKNOWN_TOTAL = 30_000

# ---------------------------------------------------------------- step B: Speech Commands
SC_UNKNOWN_PER_WORD = 300       # clips kept of every Speech Commands word that is not ours
SC_UNKNOWN_SEED = 0
SILENCE_WINDOW_S = 1.0          # background noise is cut into 1 s windows ...
SILENCE_HOP_S = 0.5             # ... one starting every 0.5 s (they overlap by half)


def mswc_role(word, unknown_kept_of_this_word, unknown_kept_in_total):
    """
    decision of extract_mswc.py for one clip in the archive:
    "vocab" (keep), "unknown" (keep for _unknown_) or None (skip)
    """
    if word in KEEP_EVERY_CLIP:
        return "vocab"
    if (word not in NEVER_UNKNOWN
            and unknown_kept_of_this_word < MSWC_UNKNOWN_PER_WORD
            and unknown_kept_in_total < MSWC_UNKNOWN_TOTAL):
        return "unknown"
    return None


def word_role(word):
    """role of a word in the manifest: vocab (a class), part (object material), unknown"""
    if word in config.TOKENS:
        return "vocab"
    if word in config.OBJECT_PARTS:
        return "part"
    return "unknown"


# ---------------------------------------------------------------- speaker ids
def speech_commands_speaker(file_name):
    """'a19452d5_nohash_0.wav' -> 'sc_a19452d5' (the part before _nohash_ is the speaker)"""
    return "sc_" + file_name.split("_nohash_")[0]


def mswc_speaker(speaker_hash, file_stem):
    """MSWC speaker hash -> 'mswc_<first 16 characters>'; no hash -> a group of its own"""
    if speaker_hash:
        return "mswc_" + speaker_hash[:16]
    return f"mswc_nospk_{file_stem}"


# ---------------------------------------------------------------- which Speech Commands files
def speech_commands_files(sc_root):
    """
    list of (word, role, wav path) that ingest_open.py converted

    words are visited in alphabetical order with ONE random generator (seed 0), so the
    300 clips chosen per unknown word are the same in every run
    """
    rng = random.Random(SC_UNKNOWN_SEED)
    chosen = []
    word_folders = sorted(p for p in sc_root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    for folder in word_folders:
        word = folder.name.lower()
        role = word_role(word)
        files = sorted(folder.glob("*.wav"))
        if role == "unknown" and len(files) > SC_UNKNOWN_PER_WORD:
            files = sorted(rng.sample(files, SC_UNKNOWN_PER_WORD))
        chosen += [(word, role, f) for f in files]
    return chosen


def interim_path_speech_commands(word, wav_path):
    return f"clips/open/speech_commands/{word}/{Path(wav_path).name}"


def interim_path_mswc(role_in_index, word, link):
    sub_folder = "vocab" if role_in_index == "vocab" else "unknown_pool"
    return f"clips/open/mswc/{sub_folder}/{word}/{Path(link).stem}.wav"


# ---------------------------------------------------------------- decoding
def load_as_16k_mono(path):
    """
    decode a wav or opus file -> float32 mono at 16 kHz

    MSWC Opus files are 48 kHz: resample_poly(x, up=1, down=3) low-pass filters and
    keeps every third sample. Speech Commands is already 16 kHz and is not changed.
    """
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        common = gcd(sample_rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // common, sample_rate // common)
        samples = samples.astype(np.float32)
    return samples


# ---------------------------------------------------------------- silence from background noise
def silence_cut_starts(n_samples):
    """start sample of every 1 s window, one every 0.5 s, that fits inside the file"""
    window = int(SILENCE_WINDOW_S * SAMPLE_RATE)
    hop = int(SILENCE_HOP_S * SAMPLE_RATE)
    return list(range(0, max(n_samples - window, 0) + 1, hop))


def silence_cuts(noise_file):
    """
    cut one background-noise file into 1 s _silence_ clips

    returns a list of (clip name, start in seconds, samples)
    """
    samples = load_as_16k_mono(noise_file)
    window = int(SILENCE_WINDOW_S * SAMPLE_RATE)
    cuts = []
    for number, start in enumerate(silence_cut_starts(len(samples))):
        name = f"{noise_file.stem}_{number:04d}.wav"
        cuts.append((name, start / SAMPLE_RATE, samples[start:start + window]))
    return cuts
