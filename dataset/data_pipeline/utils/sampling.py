"""
sampling.py - balanced, diverse, reproducible selection of clips inside one class

the rules (used by every build_v*.py):
    - at most `per_speaker` clips of one speaker in one class
    - speaker diversity first: round-robin over speakers, one clip each before
      anybody's second clip
    - the source mix (speech_commands / mswc / ...) of the selection follows the mix of
      what is available, so a model cannot learn "source" instead of "word"
    - everything is driven by a seeded generator: same seed -> same dataset
"""
import zlib

import numpy as np
import pandas as pd


def rng_for(seed, *key):
    """an independent generator per (seed, key), e.g. per class"""
    return np.random.default_rng([seed, zlib.crc32("|".join(map(str, key)).encode())])


def shuffled(df, rng):
    return df.sample(frac=1, random_state=int(rng.integers(1 << 31)))


def cap_per_group(df, by, k, rng):
    """keep at most k random rows of every group"""
    if k is None:
        return df
    return shuffled(df, rng).groupby(by, sort=False).head(k)


def round_robin(df, n, by, rng):
    """
    take n rows cycling over the groups in `by`: one row of every group per pass
    (group order and rows inside a group are shuffled by rng)
    """
    if n >= len(df):
        return df
    groups = [g.index.to_numpy() for _, g in shuffled(df, rng).groupby(by, sort=False)]
    groups = [groups[i] for i in rng.permutation(len(groups))]
    picks, k = [], 0
    while len(picks) < n:
        for g in groups:
            if k < len(g):
                picks.append(g[k])
                if len(picks) == n:
                    break
        k += 1
    return df.loc[picks]


def quotas(available, n):
    """split n over sources in proportion to what is available (largest remainder)"""
    available = available[available > 0]
    total = available.sum()
    if n >= total:
        return available
    raw = available / total * n
    q = np.floor(raw).astype(int)
    for s in (raw - q).sort_values(ascending=False).index[:n - q.sum()]:
        q[s] += 1
    return q.clip(upper=available)


def sample_class(df, n, rng, per_speaker=3, spread_by="speaker", per_spread=None):
    """
    pick up to n rows of one class

    df          the class's candidate rows (columns: speaker, source, and spread_by)
    n           target size (None = keep everything that passes the speaker cap)
    spread_by   column the round-robin cycles over ("speaker", or "word" for _unknown_)
    per_spread  at most this many rows per spread_by value (e.g. 100 per word)
    """
    pool = cap_per_group(df, "speaker", per_speaker, rng)
    if per_spread is not None and spread_by != "speaker":
        pool = cap_per_group(pool, spread_by, per_spread, rng)
    if n is None or n >= len(pool):
        return pool
    q = quotas(pool["source"].value_counts(), n)
    parts = [round_robin(pool[pool["source"] == s], int(q[s]), spread_by, rng) for s in q.index]
    return pd.concat(parts)
