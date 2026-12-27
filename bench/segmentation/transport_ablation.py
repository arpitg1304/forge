"""Factor camera reference and onset timing on the frozen transport challenge."""

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import bootstrap
from .object_pilot import evaluate
from .transport import CABINET, KEY, sha256, validate
from .transport_motion import observe
from .transport_scores import inputs, measure, summarize_split


def extract(root, key, index, key_path=KEY):
    rows = []
    for clip, saved, rgb in inputs(root, key, index, key_path):
        fps, grip = saved["fps"], saved["gripper"]
        grip_only, _ = observe(rgb, fps, grip)
        flow = measure(rgb, fps)
        del flow["seconds"]
        for t, item in zip(clip["targets"], saved["targets"], strict=True):
            features, trace = observe(rgb, fps, grip, item["box"])
            features.update(gripper_first=grip_only["grid_first"], residual=flow)
            rows.append(
                dict(
                    id=item["id"],
                    episode=clip["episode"],
                    scene=clip["scene"],
                    split=clip["split"],
                    start=clip["start"],
                    fps=fps,
                    label=t["label"],
                    frame=None if t["frame"] is None else t["frame"] - clip["start"],
                    kind=t["kind"],
                    features=features,
                    trace=trace,
                )
            )
    return rows


def choose(scores, first, threshold):
    if threshold is None or max(scores) < threshold:
        return None
    return (
        next(i for i, v in enumerate(scores) if v >= threshold) if first else int(np.argmax(scores))
    )


def fit(rows, method):
    if not rows or any(r["split"] != "dev" or r["label"] == "unclear" for r in rows):
        raise ValueError("Expected scored development targets")
    first = method.endswith("_first")
    scores = [r["features"][method]["scores"] for r in rows]
    levels = {v for values in scores for v in (values if first else [max(values)]) if v > 0}

    def rank(t):
        stats, _ = evaluate(rows, [choose(s, first, t) for s in scores], rows[0]["fps"])
        return stats["f1"], -stats["alarms"], t

    return max(levels, key=rank, default=None)


def compare(rows, methods, reference, *, intervals=True):
    """Reuse the original matcher and episode bootstrap, including lost tracks."""
    dev = [r for r in rows if r["split"] == "dev" and r["label"] != "unclear"]
    thresholds = {m: fit(dev, m) for m in methods}
    settings = dict(trials={m: [dict(threshold=t)] for m, t in thresholds.items()})
    for r in rows:
        for m, t in thresholds.items():
            f = r["features"][m]
            f["peak"] = choose(f["scores"], m.endswith("_first"), t)
    results = {}
    for s in sorted({r["split"] for r in rows}):
        samples = [r for r in rows if r["split"] == s and r["label"] != "unclear"]
        stats, clusters = {}, {}
        for m in methods:
            stats[m], clusters[m] = summarize_split(samples, m, settings, intervals=intervals)
            errors = [
                (r["features"][m]["peak"] - r["frame"]) * 1000 / r["fps"]
                for r in samples
                if r["frame"] is not None and r["features"][m]["peak"] is not None
            ]
            stats[m]["signed_ms"] = errors
        delta = (
            {m: bootstrap(clusters[reference], clusters[m]) for m in methods if m != reference}
            if intervals
            else {}
        )
        results[s] = dict(metrics=stats, reference_minus_method_ci=delta)
    return dict(thresholds=thresholds, splits=results)


def run(root, out, cabinet=None):
    import cv2

    key = json.loads(KEY.read_text())
    validate(key)
    index = json.loads((root / "index.json").read_text())
    rows = extract(root, key, index)
    extra = {}
    if cabinet is not None:
        check = json.loads(CABINET.read_text())
        validate(check)
        if any(c["split"] != "cabinet" for c in check["clips"]):
            raise ValueError("Unexpected cabinet split")
        path = cabinet / "index.json"
        rows.extend(extract(cabinet, check, json.loads(path.read_text()), CABINET))
        extra = dict(cabinet_key_sha256=sha256(CABINET), cabinet_index_sha256=sha256(path))
    methods = list(rows[0]["features"])
    omitted = {}
    for scene in sorted(
        {r["scene"] for r in rows if r["split"] == "dev" and r["label"] != "unclear"}
    ):
        fold = compare(
            [r for r in rows if r["scene"] != scene], methods, "grid_first", intervals=False
        )
        omitted[scene] = {
            s: {m: a["f1"] for m, a in v["metrics"].items()}
            for s, v in fold["splits"].items()
            if s != "dev"
        }
    result = compare(rows, methods, "grid_first")
    result.update(
        targets=rows,
        omit_dev_scene=omitted,
        key_sha256=sha256(KEY),
        index_sha256=sha256(root / "index.json"),
        opencv=cv2.__version__,
        numpy=np.__version__,
        status="exploratory",
        **extra,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, allow_nan=False) + "\n")
    for s, v in result["splits"].items():
        for m, a in v["metrics"].items():
            print(
                s,
                m,
                *[
                    a[k]
                    for k in [
                        "f1",
                        "tp",
                        "alarms",
                        "lost_positives",
                        "lost_negatives",
                        "paired_success",
                    ]
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cabinet", type=Path, help="Additional cabinet clip directory")
    args = parser.parse_args()
    run(args.root, args.out, args.cabinet)
