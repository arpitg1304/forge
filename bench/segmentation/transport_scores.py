"""Exploratory transport study. Fit only on DROID development, with frozen boxes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .metrics import bootstrap
from .object_motion import extract
from .object_pilot import METHODS, calibrate, evaluate, proposal
from .transport import KEY, sha256, validate

SPLITS = ("dev", "eval", "transfer")


def measure(rgb, fps, *boxes):
    """Keep the 160 ms coffee interval to the nearest native frame."""
    window = round(0.16 * fps)
    tic = perf_counter()
    result = extract(rgb, *boxes, window=window)
    # Residual flow is measured after Forge downsizes the longest side to 160.
    width = rgb.shape[2] if boxes else 160
    result["scores"] = (np.asarray(result["scores"]) * (fps / (window * width))).tolist()
    result["seconds"] = perf_counter() - tic
    return result


def inputs(root, key, index, key_path=KEY):
    """Validate the join before extracting any features. Use the primary view only."""
    if index["key_sha256"] != sha256(key_path):
        raise ValueError("Wrong transport key")
    for clip, saved in zip(key["clips"], index["clips"], strict=True):
        source = key["sources"][clip["dataset"]]
        if (
            any(saved[k] != v for k, v in clip.items() if k != "targets")
            or saved["fps"] != source["fps"]
        ):
            raise ValueError("Clip metadata differs from the key")
        name = f"{clip['dataset']}-{clip['episode']:03}"
        if saved["file"] != name + ".npz" or sha256(root / saved["file"]) != saved["sha256"]:
            raise ValueError("Changed transport input")
        for n, (target, item) in enumerate(zip(clip["targets"], saved["targets"], strict=True)):
            if item["id"] != f"{name}-{n}" or item["box"] != target["box"]:
                raise ValueError("Changed target assignment")
    for clip, saved in zip(key["clips"], index["clips"], strict=True):
        with np.load(root / saved["file"]) as video:
            rgb = video[saved["camera"]]
        w, h = key["sources"][clip["dataset"]]["size"]
        if rgb.shape != (clip["stop"] - clip["start"], h, w, 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected primary camera array")
        yield clip, saved, rgb


def features(root, key, index):
    rows = []
    for clip, saved, rgb in inputs(root, key, index):
        fps, grip = saved["fps"], saved["gripper"]
        common = dict(gripper=measure(rgb, fps, grip), residual=measure(rgb, fps))
        for t, item in zip(clip["targets"], saved["targets"], strict=True):
            frame = None if t["frame"] is None else t["frame"] - clip["start"]
            rows.append(
                dict(
                    id=item["id"],
                    episode=clip["episode"],
                    scene=clip["scene"],
                    split=clip["split"],
                    start=clip["start"],
                    fps=fps,
                    label=t["label"],
                    frame=frame,
                    kind=t["kind"],
                    features=dict(**common, shared=measure(rgb, fps, grip, item["box"])),
                )
            )
    return rows


def fit(dev):
    if not dev or any(r["split"] != "dev" or r["label"] == "unclear" for r in dev):
        raise ValueError("Expected scored development targets only")
    if {r["label"] for r in dev} != {"onset", "none"} or len({r["fps"] for r in dev}) != 1:
        raise ValueError("Need both classes at one calibration rate")
    clock = float(np.median([r["frame"] / r["fps"] for r in dev if r["label"] == "onset"]))
    trials = {m: calibrate(dev, m, dict(start=0, fps=dev[0]["fps"])) for m in METHODS}
    return dict(clock_seconds=clock, trials=trials)


def predict(row, settings, method):
    if method == "clock":
        return int(round(settings["clock_seconds"] * row["fps"])), None
    feature = row["features"][method]
    lost = feature["tracks"]["lost"] if feature["tracks"] is not None else None
    if lost is not None:
        return None, lost
    return proposal(feature, settings["trials"][method][0]["threshold"], 0), None


def summarize_split(rows, method, settings, *, intervals=True):
    """All frames are clip-relative here. Keep paired targets in one bootstrap unit."""
    if len({(r["split"], r["fps"]) for r in rows}) != 1:
        raise ValueError("Score one split at a time")
    fps = rows[0]["fps"]
    preds, losses = zip(*(predict(r, settings, method) for r in rows))
    metrics, counts = evaluate(rows, preds, fps)
    clusters = defaultdict(lambda: np.zeros(3, dtype=int))
    negatives = defaultdict(lambda: dict(n=0, alarms=0, lost=0))
    pairs = defaultdict(dict)
    missed_lost = 0
    for r, p, lost, count in zip(rows, preds, losses, counts, strict=True):
        ep = r["episode"]
        clusters[ep] += count
        if r["label"] == "none":
            group = negatives[r["kind"]]
            group["n"] += 1
            group["alarms"] += int(p is not None)
            group["lost"] += int(lost is not None)
            pairs[ep]["none"] = p is None and lost is None
        else:
            missed_lost += int(lost is not None)
            pairs[ep]["onset"] = bool(count[0])
    paired = {ep: all(values.values()) for ep, values in pairs.items() if len(values) == 2}
    metrics.update(
        lost_positives=missed_lost,
        lost_negatives=sum(v["lost"] for v in negatives.values()),
        negative_kinds=dict(negatives),
        paired=paired,
        paired_success=sum(paired.values()),
    )
    if intervals:
        metrics["f1_ci"] = bootstrap(list(clusters.values()))
        metrics["f1_by_ms"] = {
            str(ms): evaluate(rows, preds, fps, ms / 1000)[0]["f1"] for ms in (100, 250, 500)
        }
    return metrics, list(clusters.values())


def study(rows):
    scored = {s: [r for r in rows if r["split"] == s and r["label"] != "unclear"] for s in SPLITS}
    settings = fit(scored["dev"])
    results = {}
    for split, samples in scored.items():
        metrics, clusters = {}, {}
        for m in (*METHODS, "clock"):
            metrics[m], clusters[m] = summarize_split(samples, m, settings)
        delta = {m: bootstrap(clusters["shared"], clusters[m]) for m in (*METHODS[1:], "clock")}
        results[split] = dict(metrics=metrics, shared_minus_control_ci=delta)
    # Diagnostic only. No fold is used to choose the primary thresholds.
    omitted = {}
    for scene in sorted({r["scene"] for r in scored["dev"]}):
        fold = fit([r for r in scored["dev"] if r["scene"] != scene])
        omitted[scene] = {
            s: {m: summarize_split(scored[s], m, fold, intervals=False)[0]["f1"] for m in METHODS}
            for s in ("eval", "transfer")
        }
    for row in rows:
        row["predictions"] = {}
        for method in (*METHODS, "clock"):
            p, lost = predict(row, settings, method)
            row["predictions"][method] = dict(
                frame=None if p is None else row["start"] + p,
                lost_at=None if lost is None else row["start"] + lost,
            )
    return dict(calibration=settings, splits=results, omit_dev_scene=omitted, targets=rows)


def run(root, out):
    import cv2

    key = json.loads(KEY.read_text())
    validate(key)
    index = json.loads((root / "index.json").read_text())
    rows = features(root, key, index)
    report = study(rows)
    report.update(
        key_sha256=index["key_sha256"],
        index_sha256=sha256(root / "index.json"),
        opencv=cv2.__version__,
        numpy=np.__version__,
        status="exploratory, single AI review",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, allow_nan=False) + "\n")
    for s, group in report["splits"].items():
        for m, stats in group["metrics"].items():
            print(
                s,
                m,
                *(
                    stats[k]
                    for k in (
                        "tp",
                        "fp",
                        "fn",
                        "f1",
                        "alarms",
                        "lost_positives",
                        "lost_negatives",
                        "paired_success",
                    )
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
