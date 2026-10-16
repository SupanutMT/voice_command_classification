"""
stage7_split.py - test set, 5 folds, file names, and the release tables

1. clip ids        a stable name per clip: <source>_<word>_<original file name>
2. test set        about 1/5 of the speakers (one fold of StratifiedGroupKFold);
                   every class keeps roughly the same share in train and test
3. 5 folds         the remaining speakers are split again into folds 0-4 (seed + 1)
4. leak check      no speaker in both train and test, none in two folds
5. file names      train00001.wav ... / test00001.wav ... in a shuffled order, so a
                   file number says nothing about its label
6. tables          train.csv (file, label, fold, speaker), test.csv (file, label, speaker),
                   details.csv (everything else)

"Speaker" is the person for speech clips and the noise group for _silence_.

Original code: data_pipeline/utils/splits.py, data_pipeline/utils/manifest.py,
and build() in data_pipeline/build_v1.py
"""
import re

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from data_pipeline import config

N_FOLDS = 5
SOURCE_PREFIX = {"speech_commands": "sc", "mswc": "mswc", "mswc_joined": "joined",
                 "sc_noise_gain": "scgain", "synthetic": "synth"}
TRAIN_COLUMNS = ["file", "label", "fold", "speaker"]
TEST_COLUMNS = ["file", "label", "speaker"]
DETAIL_COLUMNS = ["file", "split", "fold", "clip_id", "label", "group", "speaker", "source",
                  "gender", "word", "duration_s", "rms_dbfs", "orig_path"]


# ---------------------------------------------------------------- 1. clip ids
def _simple(text):
    """lower case, every run of other characters -> '-'"""
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def clip_id(source, word, clip_path):
    """e.g. sc_yes_a19452d5_nohash_0, joined_blue-box_mswc_7963691c43c8cc49_0"""
    file_stem = clip_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return f"{SOURCE_PREFIX[source]}_{_simple(word)}_{_simple(file_stem).replace('-', '_')}"


def add_clip_ids(clips):
    ids = [clip_id(s, w, p) for s, w, p in zip(clips["source"], clips["word"], clips["clip_path"])]
    clips = clips.assign(clip_id=ids)
    if clips["clip_id"].duplicated().any():
        raise ValueError("two clips got the same clip id")
    return clips


# ---------------------------------------------------------------- 2-3. test set and folds
def grouped_folds(labels, groups, n_folds, seed):
    """fold number 0..n_folds-1 of every row; one group (speaker) is always in one fold"""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(labels), dtype=int)
    for fold_number, (_, rows_in_fold) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)):
        fold[rows_in_fold] = fold_number
    return fold


def split_train_test_and_folds(clips, seed, n_folds=N_FOLDS):
    """split = test for the speakers of grouped fold 0, train for the rest; fold 0-4 inside train"""
    is_test = grouped_folds(clips["label"], clips["speaker"], n_folds, seed) == 0
    clips = clips.assign(split=np.where(is_test, "test", "train"), fold=np.nan)
    train = clips["split"] == "train"
    clips.loc[train, "fold"] = grouped_folds(clips.loc[train, "label"],
                                             clips.loc[train, "speaker"], n_folds, seed + 1)
    return clips


# ---------------------------------------------------------------- 4. leak check
def check_no_speaker_leak(clips):
    speakers_in_both = (clips.groupby("speaker")["split"].nunique() > 1).sum()
    train = clips[clips["split"] == "train"]
    speakers_in_two_folds = (train.groupby("speaker")["fold"].nunique() > 1).sum()
    if speakers_in_both or speakers_in_two_folds:
        raise RuntimeError(f"leak: {speakers_in_both} speakers in train and test, "
                           f"{speakers_in_two_folds} in two folds")
    return speakers_in_both, speakers_in_two_folds


# ---------------------------------------------------------------- 5. file names
def number_files(clips, rng):
    clips = clips.sample(frac=1, random_state=int(rng.integers(1 << 31))).copy()
    clips["file"] = ""
    for split in ["train", "test"]:
        in_split = clips["split"] == split
        clips.loc[in_split, "file"] = [f"{split}{i:05d}.wav" for i in range(1, in_split.sum() + 1)]
    return clips


# ---------------------------------------------------------------- 6. release tables
def release_tables(clips):
    """(train.csv, test.csv, details.csv) tables, sorted by file name"""
    group = clips["label"].map(config.TOKENS).fillna(clips["label"].str.strip("_"))
    clips = clips.assign(group=group).sort_values("file").reset_index(drop=True)
    train = clips.loc[clips["split"] == "train", TRAIN_COLUMNS].astype({"fold": int})
    test = clips.loc[clips["split"] == "test", TEST_COLUMNS]
    details = clips[DETAIL_COLUMNS].astype({"fold": "Int64"})
    return train, test, details
