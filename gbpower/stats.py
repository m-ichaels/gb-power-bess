"""Scores and moving-block bootstrap intervals over days."""

from __future__ import annotations

import numpy as np


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney), ties counted as one half."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(score, dtype=float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    # average ranks over ties
    _, start, counts = np.unique(ss, return_index=True, return_counts=True)
    avg = start + (counts - 1) / 2.0 + 1.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_on_rows(y: np.ndarray, score: np.ndarray):
    """Fast AUC of any subset (with repeats) of the rows: returns f(row_index) -> AUC.

    Scores are grouped into tie classes once; each call then counts positives and
    negatives per class with bincount, which is linear in the number of rows.
    """
    y = np.asarray(y, dtype=bool)
    _, cls = np.unique(np.asarray(score, dtype=float), return_inverse=True)
    k = int(cls.max()) + 1

    def f(ix: np.ndarray) -> float:
        c, yy = cls[ix], y[ix]
        pos = np.bincount(c[yy], minlength=k).astype(float)
        neg = np.bincount(c[~yy], minlength=k).astype(float)
        n1, n0 = pos.sum(), neg.sum()
        if n1 == 0 or n0 == 0:
            return float("nan")
        below = np.cumsum(neg) - neg  # negatives with a strictly lower score
        return float((pos * (below + 0.5 * neg)).sum() / (n1 * n0))

    return f


def brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((np.asarray(p, dtype=float) - y) ** 2))


def block_days(n_days: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Day indices for one moving-block bootstrap resample (circular blocks)."""
    k = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=k)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n_days
    return idx.ravel()[:n_days]


def bootstrap_daily(values: np.ndarray, stat=np.mean, block: int = 7, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Statistic of a daily series with a moving-block bootstrap percentile interval."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    est = float(stat(v))
    reps = np.array([stat(v[block_days(len(v), block, rng)]) for _ in range(n_boot)])
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def bootstrap_grouped(day_id: np.ndarray, fn, block: int = 7, n_boot: int = 500, seed: int = 0, alpha: float = 0.05):
    """Interval for fn(row_index) when rows (half-hours) are resampled in blocks of whole days.

    day_id: integer day label per row (consecutive days -> consecutive labels).
    fn: callable taking an integer index array of rows and returning a float.
    """
    day_id = np.asarray(day_id)
    days, inv = np.unique(day_id, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(days) + 1))
    rows_of = [order[bounds[k] : bounds[k + 1]] for k in range(len(days))]
    rng = np.random.default_rng(seed)
    est = float(fn(np.arange(len(day_id))))
    reps = []
    for _ in range(n_boot):
        sel = block_days(len(days), block, rng)
        reps.append(fn(np.concatenate([rows_of[k] for k in sel])))
    lo, hi = np.nanquantile(np.array(reps, dtype=float), [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)
