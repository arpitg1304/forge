"""Run the frozen object pilot against the local LeRobot snapshot."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from .metrics import bootstrap, cuts, score, summarize
from .object_motion import extract

KEY = Path(__file__).with_name("object_key.json")
METHODS = ("shared", "gripper", "residual")


def source(key, hub):
    root = hub / ("datasets--" + key["dataset"].replace("/", "--"))
    path = root / "snapshots" / key["revision"] / key["video"]
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != key["sha256"]:
        raise ValueError("Camera file differs from the annotated recording")
    return path


def decode(camera, key, episode):
    import cv2

    first = key["episode_frames"] * episode + key["start"]
    if camera.get(cv2.CAP_PROP_FPS) != key["fps"] or not camera.set(cv2.CAP_PROP_POS_FRAMES, first):
        raise ValueError("Camera clock or seek mismatch")
    frames = []
    for i in range(key["stop"] - key["start"]):
        ok, frame = camera.read()
        if (
            not ok
            or camera.get(cv2.CAP_PROP_POS_FRAMES) != first + i + 1
            or frame.shape != (480, 640, 3)
        ):
            raise ValueError(f"Unexpected camera frame at {first + i}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return frames


def proposal(result, threshold, start):
    peak = result["peak"]
    if peak is None or threshold is None or result["scores"][peak] < threshold:
        return None
    return start + peak


def evaluate(rows, predictions, fps, tolerance=0.25):
    if len(rows) != len(predictions) or any(r["label"] == "unclear" for r in rows):
        raise ValueError("Expected one prediction per scored clip")

    def event(frame):
        return cuts([] if frame is None else [frame / fps])

    counts, errors = [], []
    negatives = alarms = 0
    for row, pred in zip(rows, predictions):
        c, e = score(event(row["frame"]), event(pred), tolerance)
        counts.append(c)
        errors.extend(e)
        if row["label"] == "none":
            negatives += 1
            alarms += int(pred is not None)
    return dict(**summarize(counts, errors), negatives=negatives, alarms=alarms), counts


def calibrate(dev, method, key):
    if any(r["split"] != "dev" for r in dev):
        raise ValueError("Calibration requires development episodes only")
    features = [r["features"][method] for r in dev]
    grid = sorted({max(f["scores"]) for f in features if f["peak"] is not None})
    trials = []
    for threshold in grid or [None]:
        guesses = [proposal(f, threshold, key["start"]) for f in features]
        metrics, _ = evaluate(dev, guesses, key["fps"])
        trials.append(dict(threshold=threshold, **metrics))
    return sorted(trials, key=lambda t: (-t["f1"], t["alarms"], -(t["threshold"] or 0)))


def report(rows, key):
    dev = [r for r in rows if r["split"] == "dev" and r["label"] != "unclear"]
    test = [r for r in rows if r["split"] == "eval" and r["label"] != "unclear"]
    if len({r["episode"] for r in rows}) != len(rows) or any(
        {r["label"] for r in split} != {"none", "onset"} for split in (dev, test)
    ):
        raise ValueError("Need both classes and disjoint episodes")
    calibration = {m: calibrate(dev, m, key) for m in METHODS}
    median = float(np.median([r["frame"] for r in dev if r["label"] == "onset"]))
    for r in rows:
        r["predictions"] = {"clock": median}
        for m in METHODS:
            f = r["features"][m]
            r["predictions"][m] = proposal(f, calibration[m][0]["threshold"], key["start"])
    metrics, counts = {}, {}
    for m in (*METHODS, "clock"):
        guesses = [r["predictions"][m] for r in test]
        stats, counts[m] = evaluate(test, guesses, key["fps"])
        stats["ci"] = bootstrap(counts[m])
        stats["f1_by_ms"] = {
            str(ms): evaluate(test, guesses, key["fps"], ms / 1000)[0]["f1"]
            for ms in (100, 250, 500)
        }
        if m != "clock":
            features = [r["features"][m] for r in test]
            stats["losses"] = sum(
                1 for f in features if f["tracks"] and f["tracks"]["lost"] is not None
            )
            stats["ms_per_clip"] = 1000 * sum(f["seconds"] for f in features) / len(features)
        metrics[m] = stats
    differences = {m: bootstrap(counts["shared"], counts[m]) for m in ("gripper", "residual")}
    advance = all(
        metrics["shared"]["f1"] > metrics[m]["f1"]
        and metrics["shared"]["alarms"] <= metrics[m]["alarms"]
        for m in differences
    )
    return dict(
        calibration=calibration,
        metrics=metrics,
        delta_ci=differences,
        advance=advance,
        unclear=[r["episode"] for r in rows if r["label"] == "unclear"],
        clips=rows,
    )


def sensitivity(rows, key):
    """Post-hoc diagnostic only. Never use these folds to select a threshold."""
    folds = {}
    for row in rows:
        if row["split"] == "dev":
            subset = [r.copy() for r in rows if r["episode"] != row["episode"]]
            trial = report(subset, key)
            folds[str(row["episode"])] = {
                m: dict(
                    threshold=trial["calibration"][m][0]["threshold"],
                    f1=trial["metrics"][m]["f1"],
                    alarms=trial["metrics"][m]["alarms"],
                )
                for m in METHODS
            }
    return folds


def run(out, hub):
    import cv2

    cv2.setNumThreads(1)
    key = json.loads(KEY.read_text())
    path = source(key, hub)
    out.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(str(path))
    rows = []
    try:
        for row in key["clips"]:
            tic = perf_counter()
            frames = decode(camera, key, row["episode"])
            decode_seconds = perf_counter() - tic
            features = {}
            for name, boxes in zip(METHODS, [(row["gripper"], row["pod"]), (row["gripper"],), ()]):
                tic = perf_counter()
                features[name] = extract(frames, *boxes)
                features[name]["seconds"] = perf_counter() - tic
            rows.append(dict(**row, features=features, decode_seconds=decode_seconds))
    finally:
        camera.release()
    results = report(rows, key)
    results["omit_dev_episode"] = sensitivity(rows, key)
    results["environment"] = dict(
        platform=platform.platform(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        opencv_threads_reported=cv2.getNumThreads(),
    )
    results["key_sha256"] = hashlib.sha256(KEY.read_bytes()).hexdigest()
    (out / "results.json").write_text(json.dumps(results, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in results.items() if k not in ("clips", "calibration")}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    args = parser.parse_args()
    run(args.out, args.hub)
