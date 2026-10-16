"""
stage5_select.py - choose which kept clips go into dataset_v1 (balancing)

Rules per class (decision B1, 10 Oct 2026):
    16 command words   at most CEILING = 2,000 clips
    4 object classes   all of them (only 300-450 exist)
    _unknown_          1.5 x CEILING = 3,000 clips, at most 100 per word (many words)
    _silence_          at most 1,500 clips
Rules inside a class:
    - at most 3 clips of one speaker
    - speaker diversity first: one clip of every speaker before anyone's second clip
      (round-robin); for _unknown_ the round-robin goes over words instead
    - the Speech Commands / MSWC mix of the selection follows the mix of what is
      available, so a model cannot learn "source" instead of "word"
    - one random generator per class (seed 0), so the same seed gives the same dataset

Original code: data_pipeline/utils/sampling.py and select() in data_pipeline/build_v1.py
"""
import zlib

import numpy as np
import pandas as pd

from data_pipeline import config

VERSION = "v1"
SEED = 0
CEILING = 2000                  # decision B1 (10 Oct 2026)
UNKNOWN_FACTOR = 1.5
UNKNOWN_PER_WORD = 100
SILENCE_MAX = 1500
PER_SPEAKER = 3

OBJECTS = [token for token, group in config.TOKENS.items() if group == "object"]
COMMANDS = [token for token in config.TOKENS if token not in OBJECTS]


def rng_for(seed, *key):
    """an independent random generator per key, e.g. rng_for(0, "v1", "yes")"""
    return np.random.default_rng([seed, zlib.crc32("|".join(map(str, key)).encode())])


def shuffled(rows, rng):
    return rows.sample(frac=1, random_state=int(rng.integers(1 << 31)))


def at_most_per_group(rows, column, limit, rng):
    """keep at most `limit` random rows of every value of `column` (None = no limit)"""
    if limit is None:
        return rows
    return shuffled(rows, rng).groupby(column, sort=False).head(limit)


def round_robin(rows, n, column, rng):
    """
    take n rows, cycling over the groups of `column`: in pass 0 the first row of every
    group, in pass 1 the second row, ... (group order and rows are shuffled first)
    """
    if n >= len(rows):
        return rows
    groups = [group.index.to_numpy()
              for _, group in shuffled(rows, rng).groupby(column, sort=False)]
    groups = [groups[i] for i in rng.permutation(len(groups))]
    picked = []
    pass_number = 0
    while len(picked) < n:
        for group in groups:
            if pass_number < len(group):
                picked.append(group[pass_number])
                if len(picked) == n:
                    break
        pass_number += 1
    return rows.loc[picked]


def source_quotas(available_per_source, n):
    """
    split n clips over the sources in proportion to what each source has
    (largest-remainder rounding, so the quotas add up to exactly n)
    """
    available = available_per_source[available_per_source > 0]
    total = available.sum()
    if n >= total:
        return available
    exact_share = available / total * n
    quota = np.floor(exact_share).astype(int)
    still_to_give = n - quota.sum()
    for source in (exact_share - quota).sort_values(ascending=False).index[:still_to_give]:
        quota[source] += 1
    return quota.clip(upper=available)


def sample_class(rows, n, rng, per_speaker=PER_SPEAKER, spread_by="speaker", per_spread=None):
    """
    up to n rows of one class

    rows        the class's kept clips
    n           target size (None = keep everything that passes the speaker cap)
    spread_by   column the round-robin cycles over ("speaker", or "word" for _unknown_)
    per_spread  at most this many rows per spread_by value (e.g. 100 per word)
    """
    pool = at_most_per_group(rows, "speaker", per_speaker, rng)
    if per_spread is not None and spread_by != "speaker":
        pool = at_most_per_group(pool, spread_by, per_spread, rng)
    if n is None or n >= len(pool):
        return pool
    quotas = source_quotas(pool["source"].value_counts(), n)
    parts = [round_robin(pool[pool["source"] == source], int(quotas[source]), spread_by, rng)
             for source in quotas.index]
    return pd.concat(parts)


def select_dataset(qc_table, ceiling=CEILING, seed=SEED):
    """the clips of dataset_v1 (one row per clip, with a 'label' column)"""
    kept = qc_table[qc_table["keep"]]
    selected = []
    for label in config.CLASSES:
        rows = kept[kept["cls"] == label]
        rng = rng_for(seed, VERSION, label)
        if label in COMMANDS:
            chosen = sample_class(rows, ceiling, rng)
        elif label in OBJECTS:
            chosen = sample_class(rows, None, rng)
        elif label == config.UNKNOWN:
            chosen = sample_class(rows, round(UNKNOWN_FACTOR * ceiling), rng,
                                  spread_by="word", per_spread=UNKNOWN_PER_WORD)
        else:                                   # _silence_: groups are noise blocks, no cap
            chosen = sample_class(rows, SILENCE_MAX, rng, per_speaker=None)
        selected.append(chosen.assign(label=label))
    return pd.concat(selected)
