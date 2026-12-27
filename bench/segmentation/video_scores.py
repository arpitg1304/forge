"""Calibrate visual change thresholds on disjoint episodes, then score held-out events."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

from forge.segment.video import CLASSICAL, ENCODERS, cosine_change, sample_indices, video_events

from .evaluate import TOLERANCES, visual_truth
from .metrics import bootstrap, match, summarize
from .recorded import methods, predict, recordings
from .video_frames import CAMERAS

FEATURES = CLASSICAL + ENCODERS
FOLLOW = json.loads(Path(__file__).with_name("followup.json").read_text())


def inside(values, duration):
    return [float(t) for t in values if 0.4 - 1e-6 <= t < duration - 0.4 - 1e-6]


def inputs(root, hub):
    """Join precomputed features to the telemetry baseline by snapshot, clip and camera."""
    frames = json.loads((root / "frames.json").read_text())
    expected = {r["key"] for r in frames}
    if len(expected) != 60 or len(frames) != 60:
        raise ValueError("Invalid camera sample manifest")
    signals = defaultdict(dict)
    for feature in FEATURES:
        with np.load(root / f"{feature}.npz") as archive:
            if set(archive.files) != expected:
                raise ValueError(f"Missing or unexpected views for {feature}")
            for key in archive.files:
                x = archive[key]
                signals[key][feature] = (cosine_change(x) if feature in ENCODERS else x).tolist()
    rows = []
    for name, cams in CAMERAS.items():
        cabinet = name.startswith("aloha")
        analyzer = methods(name)["baseline"]
        duration = 12 if cabinet else 8
        for i, x, t, fps in islice(recordings(hub, name), 40 if cabinet else 20):
            if (cabinet and 10 <= i < 30) or (not cabinet and i < 10):
                continue
            n = int(fps) * duration
            x, t = x[:n], t[:n]
            indices = sample_indices(t, 5)
            if not np.array_equal(indices, np.arange(0, n, int(fps) // 5)):
                raise ValueError("Frame sample mismatch")
            base = predict(analyzer, x, t)["events"]
            for j, cam in enumerate(cams):
                key = f"{i:02d}-{cam}"
                channel = (6, 13)[j] if cabinet else -1
                kind = "cabinet" if cabinet else ("wrist", "exterior")[j]
                ref = (
                    FOLLOW[str(i)][j]
                    if i >= 30
                    else [sec for sec, _, ch in visual_truth(name, i) if ch == channel]
                )
                raw = [sec for sec, _, ch in base if ch == channel]
                if key not in expected:
                    raise ValueError("Unknown clip")
                rows.append(
                    dict(
                        id=i,
                        key=key,
                        group=kind,
                        calibration=i < 5 or 10 <= i < 15,
                        duration=duration,
                        truth=inside(ref, duration),
                        proprio=inside(raw, duration),
                        times=t.tolist(),
                        indices=indices.tolist(),
                        scores=signals[key],
                    )
                )
    if len(rows) != 60:
        raise ValueError("Incomplete clips")
    return rows


def proposals(row, feature, threshold):
    rule = "peaks" if row["group"] == "cabinet" else "transitions"
    events = video_events(
        np.asarray(row["scores"][feature]),
        np.asarray(row["indices"]),
        np.asarray(row["times"]),
        rule,
        threshold,
        0.2,
    )
    return inside([e.time_seconds for e in events], row["duration"])


def counts(rows, predictions, tolerance):
    by_episode = defaultdict(lambda: np.zeros(3, dtype=int))
    errors = []
    for row, pred in zip(rows, predictions, strict=True):
        ref = row["truth"]
        matches = match(ref, pred, tolerance)
        n = len(matches)
        by_episode[row["id"]] += [n, len(pred) - n, len(ref) - n]
        errors.extend(p - r for r, p in matches)
    return np.array([by_episode[i] for i in sorted(by_episode)]), errors


def calibrate(rows):
    if not rows or not all(row["calibration"] for row in rows):
        raise ValueError("Only calibration episodes may select thresholds")
    tuning = {}
    for name in FEATURES:
        values = np.concatenate([r["scores"][name] for r in rows])
        trials = []
        for level in np.percentile(values, np.arange(5, 100, 5)):
            threshold = max(float(level), 1e-9)
            preds = [proposals(r, name, threshold) for r in rows]
            result = summarize(*counts(rows, preds, 0.25))
            trials.append(dict(threshold=threshold, **result))
        tuning[name] = sorted(trials, key=lambda r: (r["f1"], r["threshold"]), reverse=True)
    return tuning


def predict_group(cal, test):
    if {r["id"] for r in cal} & {r["id"] for r in test}:
        raise ValueError("Calibration and evaluation episodes overlap")
    tuning = calibrate(cal)
    best = max(FEATURES, key=lambda k: tuning[k][0]["f1"])
    predictions = {"proprio": [r["proprio"] for r in test]}
    for name in FEATURES:
        predictions[name] = [proposals(r, name, tuning[name][0]["threshold"]) for r in test]
    predictions["fusion"] = [
        [(p + v) / 2 for p, v in match(raw, visual, 0.4)]
        for raw, visual in zip(predictions["proprio"], predictions[best], strict=True)
    ]
    return tuning, best, predictions


def stability(rows):
    """Five folds by episode. Never split the two arms within an episode."""
    pooled = defaultdict(list)
    held = []
    folds = []
    for fold in range(5):
        cal = [dict(r, calibration=True) for r in rows if r["id"] % 5 != fold]
        test = [r for r in rows if r["id"] % 5 == fold]
        tuning, best, predictions = predict_group(cal, test)
        folds.append(
            dict(
                held_ids=sorted({r["id"] for r in test}),
                selected=best,
                thresholds={k: v[0]["threshold"] for k, v in tuning.items()},
            )
        )
        held.extend(test)
        for name, preds in predictions.items():
            pooled[name].extend(preds)
    return dict(
        folds=folds, metrics={k: summarize(*counts(held, v, 0.25)) for k, v in pooled.items()}
    )


def evaluate(rows):
    expected_keys = {
        f"{i:02d}-{cam}"
        for name, cams in CAMERAS.items()
        for cam in cams
        for i in ([*range(10), *range(30, 40)] if name.startswith("aloha") else range(10, 20))
    }
    if len(rows) != len(expected_keys) or {r["key"] for r in rows} != expected_keys:
        raise ValueError("Incomplete or duplicate camera measurements")
    for row in rows:
        i = row["id"]
        if row["calibration"] != (i < 5 or 10 <= i < 15):
            raise ValueError("Unexpected calibration split")
    results = {}
    for group in ("cabinet", "wrist", "exterior"):
        group_rows = [r for r in rows if r["group"] == group]
        cal = [r for r in group_rows if r["calibration"]]
        test = [r for r in group_rows if not r["calibration"]]
        expected = [*range(5, 10), *range(30, 40)] if group == "cabinet" else list(range(15, 20))
        if sorted(r["id"] for r in test) != sorted(expected * (2 if group == "cabinet" else 1)):
            raise ValueError(f"Unexpected test windows for {group}")
        tuning, best, predictions = predict_group(cal, test)
        metrics = {}
        for tol in TOLERANCES:
            table = {}
            base = counts(test, predictions["proprio"], tol)[0]
            for name, preds in predictions.items():
                c, e = counts(test, preds, tol)
                table[name] = dict(**summarize(c, e), ci=bootstrap(c), delta_ci=bootstrap(c, base))
            metrics[str(tol)] = table
        results[group] = dict(
            stability=stability(group_rows),
            calibration=tuning,
            selected=best,
            metrics=metrics,
            windows=[r["key"] for r in test],
            predictions=predictions,
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    path = args.root / "signals.json"
    if not args.rescore:
        path.write_text(json.dumps(inputs(args.root, args.hub), allow_nan=False) + "\n")
    report = evaluate(json.loads(path.read_text()))
    timing = {}
    for feature in FEATURES:
        info = json.loads((args.root / f"{feature}.json").read_text())
        if len(info["seconds"]) != 60 or info["images"] != 3200:
            raise ValueError("Missing timings")
        timing[feature] = dict(**info, images_per_second=info["images"] / sum(info["seconds"]))
    (args.root / "results.json").write_text(
        json.dumps(dict(timing=timing, groups=report), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
