"""
stage4_quality_check.py - judge every clip and decide keep / reject

1. Find the word in the clip (find_word): where does the speech start and end?
2. Measure each speech clip (measure_speech): word start / end, share of exact-zero
   samples, and whether the word is cut off at the start or the end.
3. Put the original _silence_ clips into 10 s noise blocks (silence_group): the
   group is what k-fold uses as "speaker". A clip that crosses a block border is
   dropped, so one stretch of recording never ends up in two groups.
4. Apply the reject rules (reject_reasons). A clip is kept when no rule fires.

Output of the real pipeline: interim/qc/manifest_qc.csv (one row per clip, with
speech_start_s, speech_end_s, zero_frac, cut_start, cut_end, qc_reason, keep).

Original code: data_pipeline/steps/qc_eda.py and data_pipeline/utils/audio.py
(speech_bounds, measure_speech)
"""
import re

import numpy as np
import pandas as pd

from data_pipeline import config
from readable_pipeline.audio_basics import (FRAME_HOP, FRAME_HOP_S, FRAME_LENGTH,
                                            SAMPLE_RATE, frame_loudness, to_db)

# ---------------------------------------------------------------- finding the word
THRESHOLD_BELOW_PEAK_DB = 40.0  # a frame is speech if it is at most 40 dB below the loudest frame
THRESHOLD_ABOVE_FLOOR_DB = 8.0  # ... and at least 8 dB above the background noise
THRESHOLD_MIN_BELOW_PEAK_DB = 20.0   # but the threshold never comes closer than 20 dB to the peak
DIGITAL_SILENCE_DB = -90.0      # quieter frames are zero padding, not background
BRIDGE_S = 0.25                 # quiet gaps up to 250 ms inside a word are bridged
PRE_POST_ROLL_S = 0.03          # 30 ms kept before and after the word

# ---------------------------------------------------------------- reject rules
CUT_OFF_WITHIN_DB = 3.0         # first/last real frame within 3 dB of the peak = word cut off
MIN_SPEECH_S = 0.15             # less speech than this = "little_speech"
MIN_RMS_DBFS = config.MIN_RMS_DBFS        # -55 dBFS: quieter clip = probably empty
MAX_CLIP_FRAC = config.MAX_CLIP_FRAC      # 0.1 % of samples at full scale = clipped
MIN_DURATION_S = config.MIN_DURATION_S    # 0.5 s
SILENCE_BLOCK_S = 10.0          # one k-fold group per 10 s block of a background file
SPEECH_ROLES = ["vocab", "unknown"]


def word_search(samples):
    """
    every intermediate value of the word search, so a notebook can plot it.
    find_word() below returns only the result.

    1. loudness of every 10 ms frame, in dB
    2. noise floor = 10th percentile of the real (non-padding) frames
    3. threshold   = the HIGHER of
                       peak - 40 dB                      (keeps quiet sounds like /s/)
                       min(floor + 8 dB, peak - 20 dB)   (stays above the background,
                                                          but never cuts into the word)
    4. start at the loudest frame and walk left and right while frames are above the
       threshold; a quiet gap of up to 250 ms (25 frames) is bridged
    5. add 30 ms before and after
    """
    loudness_db = to_db(frame_loudness(samples))
    peak_db = loudness_db.max()
    real_audio_db = loudness_db[loudness_db > DIGITAL_SILENCE_DB]
    if len(real_audio_db):
        noise_floor_db = np.percentile(real_audio_db, 10)
    else:
        noise_floor_db = DIGITAL_SILENCE_DB
    threshold_db = max(peak_db - THRESHOLD_BELOW_PEAK_DB,
                       min(noise_floor_db + THRESHOLD_ABOVE_FLOOR_DB,
                           peak_db - THRESHOLD_MIN_BELOW_PEAK_DB))
    is_speech = loudness_db > threshold_db
    search = {"loudness_db": loudness_db, "peak_db": peak_db, "noise_floor_db": noise_floor_db,
              "threshold_db": threshold_db, "is_speech": is_speech,
              "start_sample": None, "end_sample": None}
    if not is_speech.any():
        return search

    peak_frame = int(np.argmax(loudness_db))
    max_quiet_frames = int(round(BRIDGE_S / FRAME_HOP_S))
    first_frame = _last_speech_frame(is_speech, peak_frame, -1, max_quiet_frames)
    last_frame = _last_speech_frame(is_speech, peak_frame, +1, max_quiet_frames)

    roll = int(PRE_POST_ROLL_S * SAMPLE_RATE)
    search["start_sample"] = max(0, first_frame * FRAME_HOP - roll)
    search["end_sample"] = min(len(samples), last_frame * FRAME_HOP + FRAME_LENGTH + roll)
    return search


def _last_speech_frame(is_speech, peak_frame, direction, max_quiet_frames):
    """
    walk from the peak frame towards one edge (direction -1 = left, +1 = right) and
    return the last speech frame seen before more than max_quiet_frames quiet frames
    in a row (a longer gap means the word has ended)
    """
    last_speech = peak_frame
    quiet_in_a_row = 0
    frame = peak_frame + direction
    while 0 <= frame < len(is_speech):
        if is_speech[frame]:
            last_speech = frame
            quiet_in_a_row = 0
        else:
            quiet_in_a_row += 1
            if quiet_in_a_row > max_quiet_frames:
                break
        frame += direction
    return last_speech


def find_word(samples):
    """(start_sample, end_sample) of the main word, or None if no speech was found"""
    search = word_search(samples)
    if search["start_sample"] is None:
        return None
    return search["start_sample"], search["end_sample"]


# ---------------------------------------------------------------- measuring one clip
def measure_speech(samples):
    """
    the QC measures of one speech clip

    speech_start_s / speech_end_s   where the word is (None when no speech was found)
    zero_frac                       share of samples that are exactly 0 (MSWC padding)
    cut_start / cut_end             True when the first (last) real frame is already
                                    within 3 dB of the loudest frame: the recording
                                    starts (stops) in the middle of a loud sound
    """
    loudness_db = to_db(frame_loudness(samples))
    result = {"speech_start_s": None, "speech_end_s": None,
              "zero_frac": round(float(np.mean(samples == 0)), 3),
              "cut_start": False, "cut_end": False}
    real_frames = np.flatnonzero(loudness_db > DIGITAL_SILENCE_DB)
    word = find_word(samples)
    if word is None or len(real_frames) == 0:
        return result

    peak_db = loudness_db.max()
    first_real, last_real = real_frames[0], real_frames[-1]
    start_level_db = loudness_db[first_real:first_real + 2].max()    # first two real frames
    end_level_db = loudness_db[max(last_real - 1, 0):last_real + 1].max()   # last two
    result.update({
        "speech_start_s": round(word[0] / SAMPLE_RATE, 3),
        "speech_end_s": round(word[1] / SAMPLE_RATE, 3),
        "cut_start": bool(start_level_db - peak_db > -CUT_OFF_WITHIN_DB),
        "cut_end": bool(end_level_db - peak_db > -CUT_OFF_WITHIN_DB),
    })
    return result


# ---------------------------------------------------------------- silence groups
def silence_group(orig_path):
    """
    '_background_noise_/running_tap.wav@12.5s' -> ('scnoise_running_tap_b1', crosses_block)

    the clip starting at 12.5 s lies in block 1 (10-20 s). crosses_block is True when
    the 1 s clip runs past the end of its block.
    """
    match = re.search(r"/([^/@]+)\.wav@([\d.]+)s", orig_path)
    file_stem, start_s = match.group(1), float(match.group(2))
    block = int(start_s // SILENCE_BLOCK_S)
    crosses_block = start_s + config.SILENCE_WIN_S > (block + 1) * SILENCE_BLOCK_S + 1e-6
    return f"scnoise_{file_stem}_b{block}", crosses_block


# ---------------------------------------------------------------- reject rules
def rule_table(clips, crosses_block):
    """
    one True/False column per reject rule (True = the rule rejects the clip)

    clips: manifest rows merged with the measures of measure_speech; crosses_block: a
    True/False Series from silence_group. Comparisons with a missing value give False.
    """
    is_speech_clip = clips["role"].isin(SPEECH_ROLES)
    is_silence_clip = clips["role"] == "silence"
    word_found = clips["speech_start_s"].notna()
    speech_length_s = clips["speech_end_s"] - clips["speech_start_s"]
    rules = {
        "decode_error": clips["error"].fillna("") != "",
        "mswc_invalid": ~clips["valid"].astype(bool),
        "too_quiet": ~is_silence_clip & (clips["rms_dbfs"] <= MIN_RMS_DBFS),
        "clipped": clips["clip_frac"] >= MAX_CLIP_FRAC,
        "too_short": clips["duration_s"] < MIN_DURATION_S,
        "no_speech": is_speech_clip & ~word_found,
        "little_speech": is_speech_clip & word_found & (speech_length_s < MIN_SPEECH_S),
        "cut_start": is_speech_clip & (clips["cut_start"] == True),   # noqa: E712 (missing = False)
        "cut_end": is_speech_clip & (clips["cut_end"] == True),       # noqa: E712
        "crosses_block": crosses_block,
        "unknown_is_vocab": (clips["role"] == "unknown")
                            & clips["word"].isin(set(config.TOKENS) | set(config.OBJECT_PARTS)),
        "not_a_class": clips["cls"].isna(),
    }
    return pd.DataFrame({name: hit.fillna(False).astype(bool) for name, hit in rules.items()})


def reject_reasons(clips, crosses_block):
    """qc_reason of every clip: the names of the rules that fired, joined by ';' ('' = keep)"""
    rules = rule_table(clips, crosses_block)
    rule_names = list(rules.columns)
    reasons = [";".join(name for name, fired in zip(rule_names, row) if fired)
               for row in rules.to_numpy()]
    return pd.Series(reasons, index=clips.index)
