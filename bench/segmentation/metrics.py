"""Time-tolerant matching with no reuse of predictions or references."""

import math
from collections import defaultdict

import numpy as np


def match(reference, predicted, tolerance):
    """Maximize ordered matches, then minimize total absolute error (seconds)."""
    a, b = sorted(reference), sorted(predicted)
    if not math.isfinite(tolerance) or tolerance < 0 or not all(map(math.isfinite, a + b)):
        raise ValueError("Expected finite times and non-negative tolerance")
    # Lexicographic cost: negative matches, then timing loss.
    prev = [(0, 0.0)] * (len(b) + 1)
    path = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int8)
    for i, t in enumerate(a, 1):
        row = [(0, 0.0)]
        for j, p in enumerate(b, 1):
            best, way = (prev[j], 1) if prev[j] <= row[-1] else (row[-1], 2)
            err = abs(t - p)
            if err <= tolerance + 1e-6:
                count, loss = prev[j - 1]
                if (count - 1, loss + err) < best:
                    best, way = (count - 1, loss + err), 3
            row.append(best)
            path[i, j] = way
        prev = row
    i, j = len(a), len(b)
    pairs = []
    while i and j:
        way = path[i, j]
        if way == 3:
            pairs.append((a[i - 1], b[j - 1]))
        i -= int(way != 2)
        j -= int(way != 1)
    return pairs[::-1]


def score(truth, guesses, tol):
    """Inputs are (time, kind, channel) triples. Use a shared key for cuts."""
    groups = defaultdict(lambda: [[], []])
    for k, events in enumerate((truth, guesses)):
        for time, kind, ch in events:
            groups[kind, ch][k].append(time)
    errors = [p - r for ref, pred in groups.values() for r, p in match(ref, pred, tol)]
    return [len(errors), len(guesses) - len(errors), len(truth) - len(errors)], errors


def cuts(times):
    return [(t, "cut", -1) for t in sorted(set(times))]


def f1(counts):
    tp, fp, fn = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.full_like(den, np.nan), where=den > 0)


def summarize(counts, errors):
    tp, fp, fn = map(int, np.sum(counts, axis=0))
    return dict(
        n=len(counts),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        fp_per_trial=fp / len(counts),
        median_abs_ms=float(np.median(np.abs(errors)) * 1000) if errors else None,
    )


def bootstrap(counts, other=None, seed=731, draws=2000):
    """Each row is one independent cluster. Share resampled rows across methods."""
    a = np.array(counts)
    idx = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    values = f1(a[idx].sum(axis=1))
    if other is not None:
        values -= f1(np.array(other)[idx].sum(axis=1))
    return np.nanpercentile(values, [2.5, 97.5]).tolist()
