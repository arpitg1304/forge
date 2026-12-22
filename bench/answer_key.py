"""Deterministic planted pairs for the synthetic cosine benchmark."""

from __future__ import annotations

import numpy as np


def generate(count: int, dim: int, pairs: int, seed: int):
    """Generate independent unit vectors, with disjoint exact and noisy copies.

    Yield batches to avoid holding the full corpus in Python. Only the first
    'pairs' vectors are retained for use in the final rows.
    """
    if not 1 <= pairs <= count // 2 or dim < 2:
        raise ValueError("Require 1 <= pairs <= episodes / 2 and dim >= 2")
    rng = np.random.default_rng(seed)
    originals = np.empty((pairs, dim), dtype=np.float32)
    for offset in range(0, count, 2048):
        size = min(2048, count - offset)
        vectors = rng.standard_normal((size, dim), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        if offset < pairs:
            n = min(size, pairs - offset)
            originals[offset : offset + n] = vectors[:n]
        for i in range(max(offset, count - pairs), offset + size):
            source = count - 1 - i
            v = originals[source]
            if source % 2:
                # Perturb orthogonally for a known cosine of 0.98.
                noise = vectors[i - offset]
                noise -= (noise @ v) * v
                v = 0.98 * v + np.sqrt(1 - 0.98**2) * noise / np.linalg.norm(noise)
            vectors[i - offset] = v
        yield offset, vectors


def answer_key(count, pairs):
    return {tuple(sorted((str(i), str(count - 1 - i)))) for i in range(pairs)}


def evaluate(expected, predictions):
    predicted = {tuple(sorted(pair)) for pair in predictions}
    tp = len(expected & predicted)
    return {
        "true_positives": tp,
        "false_positives": len(predicted - expected),
        "false_negatives": len(expected - predicted),
        "precision": tp / len(predicted) if predicted else None,
        "recall": tp / len(expected) if expected else None,
    }
