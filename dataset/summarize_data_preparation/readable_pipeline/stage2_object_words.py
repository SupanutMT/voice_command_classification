"""
stage2_object_words.py - make "blue box", "green box", "red box", "black box"

No open dataset has these two-word phrases, but MSWC has the single words "blue",
"green", "red", "black" and "box". For every speaker who said BOTH a colour and
"box", we join the two words:

    [quiet noise] colour [50-150 ms gap] box [quiet noise]     = exactly 1.0 s

1. trim both words with the QC word finder (30 ms kept before and after)
2. reject words shorter than 0.12 s (a bad cut)
3. make "box" about as loud as the colour word (at most +-6 dB, never into clipping)
4. lay both words on a quiet white-noise bed at the clips' own background level,
   so there is no digital silence between them
5. if colour + gap + box is longer than 1.0 s, try the shortest gap (50 ms);
   still too long -> reject (words are never sped up)
6. at most 2 clips per speaker and colour, using different takes first

Every random choice comes from a generator seeded by (colour, speaker), so the same
speaker always gets the same clip, whatever order the speakers are processed in.

Output of the real pipeline: interim/clips/open/joined/<colour>_box/<speaker>_<k>.wav
and interim/manifest_joined.csv

Original code: data_pipeline/steps/make_joined.py
"""
import zlib

import numpy as np

from data_pipeline import config
from readable_pipeline.audio_basics import (SAMPLE_RATE, fade_edges, loud_part_rms, make_noise,
                                            noise_floor, read_wav, to_db)
from readable_pipeline.stage4_quality_check import find_word

COLOURS = ["blue", "green", "red", "black"]
PAIRS_PER_SPEAKER = 2
MIN_WORD_S = 0.12               # a trimmed word shorter than this is a bad cut
GAP_MS = (50, 150)              # random pause between the two words
MAX_GAIN_DB = 6.0               # "box" is turned up or down by at most 6 dB
MAX_PEAK_AFTER_GAIN = 0.98      # ... and never so much that it would clip
NOISE_BELOW_SPEECH_DB = 35.0    # the noise bed is at least 35 dB below the speech ...
NOISE_MAX_DBFS = -50.0          # ... and never louder than -50 dBFS
CLIP_LENGTH = SAMPLE_RATE       # exactly 1.0 s
SEED = 0


def object_part_clips(manifest):
    """MSWC colour / box clips that passed the basic check and have a real speaker id"""
    parts = manifest[(manifest["role"] == "part")
                     & (manifest["source"] == "mswc")
                     & manifest["quality_ok"]
                     & ~manifest["speaker"].str.startswith("mswc_nospk")]
    return parts.sort_values("clip_path")


def rng_for_speaker(colour, speaker):
    """one random generator per (colour, speaker)"""
    return np.random.default_rng([SEED, zlib.crc32(f"{colour}|{speaker}".encode())])


def candidate_pairs(colour_takes, box_takes, rng):
    """
    (colour take, box take) pairs for one speaker, best first

    both lists are shuffled; pair k uses the k-th colour take with the k-th box take,
    so two pairs share no recording when the speaker has two takes of each word.
    After those come all other combinations, as a fallback when a pair is rejected.
    """
    colours = colour_takes.sample(frac=1, random_state=rng.integers(1 << 31)).to_dict("records")
    boxes = box_takes.sample(frac=1, random_state=rng.integers(1 << 31)).to_dict("records")
    n_first = max(len(colours), len(boxes))
    preferred = [(colours[k % len(colours)], boxes[k % len(boxes)]) for k in range(n_first)]
    every_combination = [(c, b) for c in colours for b in boxes]

    pairs, already_used = [], set()
    for colour_take, box_take in preferred + every_combination:
        key = (colour_take["clip_path"], box_take["clip_path"])
        if key not in already_used:
            already_used.add(key)
            pairs.append((colour_take, box_take))
    return pairs


def trim_word(clip_row):
    """(trimmed word, full clip) of one manifest row; trimmed word is None if no speech"""
    full_clip = read_wav(config.INTERIM / clip_row["clip_path"])
    word = find_word(full_clip)
    if word is None:
        return None, full_clip
    return full_clip[word[0]:word[1]], full_clip


def join_pair(colour_row, box_row, gap_ms, rng, keep_steps=False):
    """
    join one colour take and one box take

    returns (clip, info) or (None, reason why it was rejected). With keep_steps=True,
    info also holds the intermediate signals for plotting.
    """
    colour_word, colour_full = trim_word(colour_row)
    box_word, box_full = trim_word(box_row)
    if colour_word is None or box_word is None:
        return None, "no speech"
    if min(len(colour_word), len(box_word)) < MIN_WORD_S * SAMPLE_RATE:
        return None, "too short"

    # 3. level matching: box gets the colour word's loudness, within +-6 dB, no clipping
    colour_level = loud_part_rms(colour_word)
    box_level = loud_part_rms(box_word)
    gain_db = np.clip(to_db(colour_level) - to_db(box_level), -MAX_GAIN_DB, MAX_GAIN_DB)
    gain_without_clipping_db = to_db(MAX_PEAK_AFTER_GAIN / max(np.abs(box_word).max(), 1e-9))
    gain_db = min(gain_db, gain_without_clipping_db)
    box_word_before_gain = box_word
    box_word = box_word * np.float32(10 ** (gain_db / 20))

    # 5. length check: use the shortest gap if the normal one does not fit
    gap = int(gap_ms / 1000 * SAMPLE_RATE)
    shortest_gap = int(GAP_MS[0] / 1000 * SAMPLE_RATE)
    if len(colour_word) + gap + len(box_word) > CLIP_LENGTH:
        gap = shortest_gap
    if len(colour_word) + gap + len(box_word) > CLIP_LENGTH:
        return None, "too long"

    # 4. noise bed: the quieter background of the two clips, but well below the speech
    noise_level = min(noise_floor(colour_full), noise_floor(box_full))
    noise_level = min(noise_level,
                      colour_level * 10 ** (-NOISE_BELOW_SPEECH_DB / 20),
                      10 ** (NOISE_MAX_DBFS / 20))
    joined = make_noise(CLIP_LENGTH, noise_level, "white", rng)
    noise_bed = joined.copy() if keep_steps else None

    # place colour, gap, box in the middle of the 1.0 s clip
    speech_length = len(colour_word) + gap + len(box_word)
    colour_start = (CLIP_LENGTH - speech_length) // 2
    box_start = colour_start + len(colour_word) + gap
    joined[colour_start:colour_start + len(colour_word)] += fade_edges(colour_word)
    joined[box_start:box_start + len(box_word)] += fade_edges(box_word)

    info = {"gap_ms": round(gap / SAMPLE_RATE * 1000), "speech_s": speech_length / SAMPLE_RATE}
    if keep_steps:
        info.update({"colour_full": colour_full, "box_full": box_full,
                     "colour_word": colour_word, "box_word_before_gain": box_word_before_gain,
                     "box_word": box_word, "gain_db": float(gain_db),
                     "noise_level_dbfs": float(to_db(noise_level)), "noise_bed": noise_bed,
                     "colour_start": colour_start, "box_start": box_start})
    return joined, info


def clips_for_speaker(colour, speaker, colour_takes, box_takes, keep_steps=False):
    """
    the (up to 2) joined clips of one speaker for one colour, in the order
    make_joined.py made them: list of (k, clip, info) plus a list of rejected attempts
    """
    rng = rng_for_speaker(colour, speaker)
    made, rejected = [], []
    for colour_row, box_row in candidate_pairs(colour_takes, box_takes, rng):
        if len(made) == PAIRS_PER_SPEAKER:
            break
        gap_ms = rng.uniform(*GAP_MS)
        clip, info = join_pair(colour_row, box_row, gap_ms, rng, keep_steps)
        if clip is None:
            rejected.append(info)
            continue
        info.update({"colour_row": colour_row, "box_row": box_row})
        made.append((len(made), clip, info))
    return made, rejected
