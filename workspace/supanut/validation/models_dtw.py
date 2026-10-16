"""
models_dtw.py - Method 2: Dynamic Time Warping + 1-nearest-neighbour (template matching)

How it works
  1. "training" = store a few example clips per class (templates), as MFCC frames (13 x 101).
  2. a new clip is compared with EVERY template by DTW: DTW stretches time so that a slow and a fast
     "station" line up, then adds up the remaining frame-to-frame distances.
  3. the label of the closest template wins (1-NN).

    starter_features(M)           MFCC normalised per clip (as in the starter notebook)
    loudness_aware_features(M, tr) MFCC that keep the loudness (c0) -> can tell silence from speech
    pick_templates(train, rows, n, seed)
    dtw_matrix(Q, T)              DTW distance of every query to every template (GPU if available)
    predict_starter / predict_two_stage

dtw_cost() gives the same number as librosa.sequence.dtw(a, b)[-1, -1] / (n + m) (checked in 02_dtw_knn),
but computes thousands of pairs at once, so the full validation folds can be scored.
"""
import numpy as np
import torch

from shared import features

TEMPLATES_PER_CLASS = 30


# ---------------------------------------------------------------- features
def starter_features(M):
    """every coefficient of every clip to mean 0 / std 1 over time. removes loudness and microphone colour"""
    return features.normalise(M)


def loudness_aware_features(M, tr):
    """
    mean removed per clip (microphone colour) for c1..c12, but c0 (overall energy) keeps its level, so a
    quiet noise clip stays different from speech. scales are learned on the training rows `tr` only.
    """
    R = M - M.mean(-1, keepdims=True)
    scale = R[tr].std(axis=(0, 2))
    c0 = M[:, 0]
    R[:, 0] = (c0 - c0[tr].mean()) / c0[tr].std()
    R[:, 1:] /= scale[1:, None]
    return R.astype(np.float32)


# ---------------------------------------------------------------- templates
def pick_templates(train, rows, n, seed):
    """n random clips per class among `rows` (positions in train) -> positions of the templates"""
    sub = train.iloc[rows]
    return np.concatenate([g.sample(min(len(g), n), random_state=seed).index.to_numpy()
                           for _, g in sub.groupby("label")])


# ---------------------------------------------------------------- DTW
def dtw_cost(A, B):
    """
    A (P, 13, n), B (P, 13, m) tensors -> DTW cost of each of the P pairs, normalised by n + m.
    D[i, j] = distance(frame i, frame j) + min(D[i-1, j-1], D[i-1, j], D[i, j-1])
    The cells of one anti-diagonal (i + j = d) do not depend on each other, so they are computed together.
    """
    P, _, n = A.shape
    m = B.shape[2]
    c = torch.cdist(A.transpose(1, 2), B.transpose(1, 2))           # (P, n, m) euclidean frame distances
    D = torch.full((P, n + 1, m + 1), float("inf"), device=A.device)
    D[:, 0, 0] = 0
    for d in range(2, n + m + 1):
        i = torch.arange(max(1, d - m), min(n, d - 1) + 1, device=A.device)
        j = d - i
        D[:, i, j] = c[:, i - 1, j - 1] + torch.minimum(torch.minimum(D[:, i - 1, j - 1], D[:, i - 1, j]),
                                                        D[:, i, j - 1])
    return D[:, n, m] / (n + m)


def dtw_matrix(Q, T, device=None, chunk=8000):
    """Q (q, 13, 101), T (t, 13, 101) numpy -> (q, t) numpy matrix of DTW distances"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Qt, Tt = torch.tensor(Q, device=device), torch.tensor(T, device=device)
    qi = torch.arange(len(Q), device=device).repeat_interleave(len(T))
    ti = torch.arange(len(T), device=device).repeat(len(Q))
    out = torch.empty(len(qi), device=device)
    for s in range(0, len(qi), chunk):
        out[s:s + chunk] = dtw_cost(Qt[qi[s:s + chunk]], Tt[ti[s:s + chunk]])
    return out.view(len(Q), len(T)).cpu().numpy()


# ---------------------------------------------------------------- the two classifiers
def predict_starter(D, template_labels):
    """1-NN: the label of the closest template"""
    return template_labels[D.argmin(1)]


def predict_two_stage(D_word, D_loud, template_labels):
    """
    step 1: with loudness-aware distances D_loud, is the closest template a _silence_ clip? -> _silence_
    step 2: otherwise, the closest NON-silence template with the starter distances D_word
    """
    is_silence = template_labels[D_loud.argmin(1)] == "_silence_"
    word = template_labels[np.where(template_labels == "_silence_", np.inf, D_word).argmin(1)]
    return np.where(is_silence, "_silence_", word)
