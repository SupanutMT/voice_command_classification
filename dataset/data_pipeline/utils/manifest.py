"""
manifest.py - stable clip ids and the release tables (train.csv, test.csv, details.csv)
"""
import re

import pandas as pd

from data_pipeline import config as C

ID_PREFIX = {
    "speech_commands": "sc",
    "mswc": "mswc",
    "mswc_joined": "joined",
    "sc_noise_gain": "scgain",
    "synthetic": "synth",
}
# the release tables: train.csv / test.csv stay small for beginners, details.csv has the rest
TRAIN_COLUMNS = ["file", "label", "fold", "speaker"]
TEST_COLUMNS = ["file", "label", "speaker"]
DETAIL_COLUMNS = ["file", "split", "fold", "clip_id", "label", "group", "speaker", "source",
                  "gender", "word", "duration_s", "rms_dbfs", "orig_path"]


def safe(s):
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


def clip_id(row):
    """
    <source prefix>_<word>_<file stem>, e.g. sc_yes_a19452d5_nohash_0,
    mswc_station_common_voice_en_22214, joined_blue-box_mswc_7963691c43c8cc49_0.
    the word is part of the id because one recording can hold several of our words
    """
    stem = row["clip_path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return f"{ID_PREFIX[row['source']]}_{safe(row['word'])}_{safe(stem).replace('-', '_')}"


def add_clip_ids(df):
    ids = df.apply(clip_id, axis=1)
    dup = ids[ids.duplicated()]
    if len(dup):
        raise ValueError(f"{len(dup)} duplicate clip ids, e.g. {dup.iloc[0]}")
    return df.assign(clip_id=ids)


def release_tables(done):
    """done: built rows with file, split, fold, label and stats -> (train, test, details)"""
    d = done.assign(group=done["label"].map(C.TOKENS).fillna(done["label"].str.strip("_")))
    d = d.sort_values("file").reset_index(drop=True)
    train = d.loc[d["split"] == "train", TRAIN_COLUMNS].astype({"fold": int})
    test = d.loc[d["split"] == "test", TEST_COLUMNS]
    details = d[DETAIL_COLUMNS].astype({"fold": "Int64"})
    return train, test, details
