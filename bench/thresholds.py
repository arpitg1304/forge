"""Compare two isolated precision trials on identical episode pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.perceptual import THRESHOLDS


def compare(base, candidate):
    for key in ("hashes", "episodes", "snapshot", "revision", "sample_hz", "images", "vision_rows"):
        if base[key] != candidate[key]:
            raise ValueError(f"Unmatched trials: {key}")
    n = base["episodes"]
    if len(set(base["hashes"])) != n or len(base["hashes"]) != n or n < 2:
        raise ValueError("Expected distinct episode hashes")
    a, b = (np.asarray(d["best_view_scores"]) for d in (base, candidate))
    for scores in (a, b):
        if scores.shape != (n * (n - 1) // 2,) or not np.all(np.abs(scores) <= 1):
            raise ValueError("Invalid pair scores")
    results = {}
    for t in sorted({0.85, 0.88, 0.92, 0.94, *THRESHOLDS}):
        old, new = a >= t, b >= t
        near = np.abs(a - t) <= 0.001
        results[str(t)] = dict(
            baseline=int(old.sum()),
            candidate=int(new.sum()),
            gained=int((new & ~old).sum()),
            lost=int((old & ~new).sum()),
            within_001=int(near.sum()),
            changed_within_001=int(((old != new) & near).sum()),
        )
    return dict(pairs=len(a), max_change=float(np.abs(a - b).max()), thresholds=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text())),
            indent=2,
        )
    )
