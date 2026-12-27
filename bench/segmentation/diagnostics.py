"""Exploratory sensitivity checks. No labels or detector settings are changed."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import lines, targets
from .metrics import f1, score


def jitter(pairs, methods, tol, reps=1000):
    rng = np.random.default_rng(195)
    scores = []
    for _ in range(reps):
        counts = np.zeros((len(methods), 3))
        for truth, pred in pairs:
            perturbed = [(t + rng.uniform(-0.1, 0.1), kind, ch) for t, kind, ch in truth]
            for i, m in enumerate(methods):
                counts[i] += score(perturbed, pred[m], tol)[0]
        scores.append(f1(counts))
    values = np.array(scores)
    result = {
        m: np.percentile(values[:, i], [2.5, 50, 97.5]).tolist() for i, m in enumerate(methods)
    }
    result["last_minus_first"] = np.percentile(
        values[:, -1] - values[:, 0], [2.5, 50, 97.5]
    ).tolist()
    return result


def lag(rows, region="lower"):
    # Group wrists before resampling, since the two doors move together.
    ids = sorted(set(r["id"] for r in rows))
    curves = np.stack([np.mean([r[region] for r in rows if r["id"] == i], axis=0) for i in ids])
    fps = rows[0]["fps"]
    center = curves.shape[1] // 2
    rng = np.random.default_rng(237)
    means = curves[rng.integers(len(ids), size=(2000, len(ids)))].mean(axis=1)
    curve = curves.mean(axis=0)
    return dict(
        episodes=len(ids),
        fps=fps,
        curve=curve.tolist(),
        peak_ms=float((curve.argmax() - center) * 1000 / fps),
        peak_ci_ms=np.percentile(
            (means.argmax(axis=1) - center) * 1000 / fps, [2.5, 97.5]
        ).tolist(),
        at_zero=float(curve[center]),
        at_peak=float(curve.max()),
    )


def analyze(root):
    stats = {"jitter": {}, "lag": {}, "timing": {}}
    clips = lines(root / "observed.jsonl")
    for name in ("droid_100", "aloha_mobile_cabinet"):
        keys = ("baseline", "candidate")
        rows = [row for row in clips if row["dataset"] == name]
        pairs = [
            (targets(row, "baseline", True)[0], {key: targets(row, key, True)[1] for key in keys})
            for row in rows
        ]
        stats["jitter"][name] = jitter(pairs, keys, 0.25)
    followup = json.loads((root / "cursor.json").read_text())
    pairs = [(r["truth"], r["methods"]) for r in followup["rows"]]
    stats["jitter"]["followup"] = jitter(
        pairs, ("crossing", "plus80", "plus160", "middle", "cursor"), 0.1
    )
    profiles = lines(root / "alignment.jsonl")
    for name, a, b in [
        ("aloha_mobile_cabinet", 0, 10),
        ("aloha_mobile_cabinet", 10, 30),
        ("aloha_static_coffee", 0, 20),
        ("droid_100", 10, 20),
    ]:
        rows = [r for r in profiles if r["dataset"] == name and a <= r["id"] < b]
        if len(rows) != (b - a) * (1 if name == "droid_100" else 2):
            raise ValueError("Missing camera profile")
        stats["lag"][name + str(a)] = {k: lag(rows, k) for k in ("lower", "upper")}
    timings = lines(root / "timing.jsonl")
    for rate in (5, 15, 50):
        stats["timing"][rate] = {}
        for m in ("rbf", "l2", "baseline", "candidate"):
            rows = [r for r in timings if r["hz"] == rate and r["method"] == m]
            if len(rows) != 9:
                raise ValueError("Incomplete timing sample")
            stats["timing"][rate][m] = {
                k: np.percentile([r[k] for r in rows], [25, 50, 75]).tolist()
                for k in ("cpu_ms", "wall_ms")
            }
    (root / "diagnostics.json").write_text(json.dumps(stats, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
