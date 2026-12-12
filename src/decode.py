"""Decoders operating on saved probabilities (numpy). Thresholds are fitted on VAL only.

D0: P >= 0.5 (baseline as published; may output zero labels)
D1: one global threshold tuned on val (always >= 1 label)
D2: per-class thresholds tuned on val (always >= 1 label)
D3: top-k, k = argmax Q        D4: top-k, k = round(E_Q[k])        D5: D3 + probability floor tau tuned on val
"""
import numpy as np
from sklearn.metrics import f1_score

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def _ensure_one(pred, probs):
    empty = pred.sum(1) == 0
    pred[empty, probs[empty].argmax(1)] = 1
    return pred


def d0(probs, thr=0.5):
    return (probs >= thr).astype(int)


def fit_d1(val_probs, val_y):
    scores = [f1_score(val_y, _ensure_one((val_probs >= t).astype(int), val_probs),
                       average="macro", zero_division=0) for t in GRID]
    return float(GRID[int(np.argmax(scores))])


def apply_d1(probs, thr):
    return _ensure_one((probs >= thr).astype(int), probs)


def fit_d2(val_probs, val_y):
    """Independent per-class search for the F1-maximising threshold on val."""
    thr = np.full(val_probs.shape[1], 0.5)
    for j in range(val_probs.shape[1]):
        f = [f1_score(val_y[:, j], (val_probs[:, j] >= t).astype(int), zero_division=0) for t in GRID]
        thr[j] = GRID[int(np.argmax(f))]
    return thr


def apply_d2(probs, thr):
    return _ensure_one((probs >= thr[None, :]).astype(int), probs)


def _topk(probs, k):
    pred = np.zeros(probs.shape, dtype=int)
    order = np.argsort(-probs, axis=1)
    for i, ki in enumerate(k):
        pred[i, order[i, :ki]] = 1
    return pred


def d3(probs, q):
    """Top-k with k = argmax Q (always >= 1 label)."""
    return _topk(probs, q.argmax(1) + 1)


def d4(probs, q):
    """Top-k with k = round(E_Q[k]), clipped to 1..K."""
    K = q.shape[1]
    k = np.clip(np.rint((q * np.arange(1, K + 1)).sum(1)), 1, K).astype(int)
    return _topk(probs, k)


D5_GRID = np.round(np.arange(0.0, 0.51, 0.05), 2)


def apply_d5(probs, q, tau):
    """D3, but drop selected labels whose probability is below tau (limits false positives
    when k_hat is overestimated); at least the top-1 label is always kept."""
    pred = d3(probs, q) * (probs >= tau)
    return _ensure_one(pred, probs)


def fit_d5(val_probs, val_q, val_y):
    scores = [f1_score(val_y, apply_d5(val_probs, val_q, t), average="macro", zero_division=0) for t in D5_GRID]
    return float(D5_GRID[int(np.argmax(scores))])
