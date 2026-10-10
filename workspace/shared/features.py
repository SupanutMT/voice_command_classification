"""
features.py - the ONLY place where audio features are defined, so every model uses the same

    logmel(x)       log-mel spectrogram, 40 bands x 101 frames (25 ms window, 10 ms hop)
    mfcc(x)         13 MFCC x 101 frames (computed from the same log-mel)
    normalise(F)    per-clip mean/variance normalisation of every row (band / coefficient)
    mfcc_stats(X)   52 numbers per clip: mean + std of 13 MFCC and of their deltas
    batch(fn, X)    apply a feature function to every clip -> one array
    cached(...)     compute once, then load from a .npy file in your own cache/ folder
"""
from pathlib import Path

import librosa
import numpy as np

SR = 16000
N_FFT = 400                     # 25 ms window
HOP = 160                       # 10 ms hop -> 101 frames per 1 s clip
N_MELS = 40
N_MFCC = 13


def logmel(x):
    """(40, 101) log-mel energies"""
    S = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                       win_length=N_FFT, n_mels=N_MELS, fmin=20, fmax=SR // 2)
    return np.log(S + 1e-6).astype(np.float32)


def mfcc(x):
    """(13, 101) MFCC"""
    return librosa.feature.mfcc(S=logmel(x), n_mfcc=N_MFCC).astype(np.float32)


def normalise(F, eps=1e-5):
    """every row to mean 0 / std 1 over time (removes loudness and microphone colour)"""
    return ((F - F.mean(axis=-1, keepdims=True)) / (F.std(axis=-1, keepdims=True) + eps)).astype(np.float32)


def mfcc_stats(x):
    """(52,) summary of one clip: mean and std over time of 13 MFCC and 13 deltas"""
    m = mfcc(x)
    d = librosa.feature.delta(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)


def batch(fn, X, progress=True):
    """apply fn to every clip in X (n, 16000) -> array (n, ...)"""
    it = X
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(X, desc=getattr(fn, "__name__", "features"), unit="clip")
    return np.stack([fn(x) for x in it])


def cached(name, compute, cache_dir="cache"):
    """
    np.load(cache_dir/name.npy) if it exists, else compute(), save and return it.
    give every different input its own name, e.g. "mfcc_stats_train_full"
    """
    path = Path(cache_dir) / f"{name}.npy"
    if path.exists():
        return np.load(path)
    arr = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr
