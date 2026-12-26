"""Generate held-out predictions and compute clustered metrics for all methods."""

import argparse
import json
import platform
from collections import defaultdict
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np

from .baselines import baseline
from .fixtures import CONDITIONS, RATES, TEST, generate
from .metrics import bootstrap, cuts, score, summarize
from .recorded import CANDIDATE, SOURCES, predict
from .tune import detector
from .video import WINDOWS

VISUAL = json.loads(Path(__file__).with_name("visual.json").read_text())
TOLERANCES = (0.1, 0.25, 0.5)
EVENT_METHODS = ("baseline", "candidate", "span", "threshold", "motion", "gripper")


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def synthetic(root):
    native = lines(root / "native.jsonl")
    by_id = {(d["seed"], d["hz"], d["condition"], d["method"]): d for d in native}
    if len(native) != len(by_id) or len(native) != 12 * len(RATES) * len(CONDITIONS) * 2:
        raise ValueError("Incomplete or duplicate native trials")
    analyzers = {
        "baseline": detector(),
        "candidate": detector(**CANDIDATE),
        "span": detector(window=0.2),
        "threshold": detector(threshold=0.06),
        "motion": detector(method="motion"),
        "gripper": detector(method="gripper"),
    }
    with (root / "test.jsonl").open("w") as out:
        for seed, hz, condition in product(TEST, RATES, CONDITIONS):
            trial = generate(seed, hz, condition)
            x, t = trial.x, trial.t
            pred = {k: predict(a, x, t) for k, a in analyzers.items()}
            if seed in TEST[:12]:
                for model in ("l2", "rbf"):
                    row = by_id[seed, hz, condition, model]
                    pred[model] = {k: row[k] for k in ("cuts", "seconds")}
                # Secondary control: give PELT access to jaw positions and RMS speed.
                v = np.diff(x[:, :6], axis=0) / np.diff(t)[:, None]
                speed = np.sqrt(np.mean(v**2, axis=1))
                features = np.column_stack([np.r_[speed, speed[-1]], x[:, 6:]])
                pred["features"] = baseline(features, t, "l2")
            row = dict(id=seed, hz=hz, condition=condition, truth=trial.truth, pred=pred)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


def visual_truth(name, index):
    ref = VISUAL[name][str(index)]
    if name == "droid_100":
        return [
            (t, label, -1)
            for k, label in (("move", "motion_started"), ("pause", "pause_started"))
            for t in ref[k]
        ]
    return [
        (t, ("gripper_opening", "gripper_closing")[j % 2], ch)
        for ch, times in zip([6, 13], ref, strict=True)
        for j, t in enumerate(times)
    ]


def targets(row, key, typed):
    pred = row["pred"][key]
    if "dataset" not in row:
        if typed:
            return row["truth"], pred["events"]
        return cuts(t for t, _, _ in row["truth"]), cuts(pred["cuts"])
    name = row["dataset"]

    def inside(t):
        return 0.4 - 1e-6 <= t < row["duration"] - 0.4 - 1e-6

    ref = [e for e in visual_truth(name, row["id"]) if inside(e[0])]
    if typed:
        return ref, [
            e
            for e in pred["events"]
            if inside(e[0]) and (name == "droid_100" or e[1].startswith("gripper"))
        ]
    return cuts(e[0] for e in ref), cuts(t for t in pred["cuts"] if inside(t))


def compare(rows, methods, typed=False, tol=0.25):
    results = {}
    clusters = {}
    for key in methods:
        counts, errors = [], []
        grouped = defaultdict(lambda: np.zeros(3, dtype=int))
        for row in rows:
            ref, pred = targets(row, key, typed)
            c, e = score(ref, pred, tol)
            counts.append(c)
            errors.extend(e)
            grouped[row["id"]] += c
        clusters[key] = np.array([grouped[i] for i in sorted(grouped)])
        summary = summarize(counts, errors)
        if summary["recall"] is not None:
            summary["ci"] = bootstrap(clusters[key])
        results[key] = summary
    if (
        "candidate" in results
        and "baseline" in results
        and results["candidate"]["recall"] is not None
    ):
        results["candidate"]["delta_ci"] = bootstrap(clusters["candidate"], clusters["baseline"])
    return results


def null(rows, replicates=100):
    # Independent interior frame draws, preserving each candidate cut count.
    rng = np.random.default_rng(982)
    scores = []
    for _ in range(replicates):
        counts = []
        for row in rows:
            ref, pred = targets(row, "candidate", False)
            frames = np.arange(1, 8 * row["hz"])
            times = rng.choice(frames, len(pred), replace=False) / row["hz"]
            counts.append(score(ref, cuts(times), 0.25)[0])
        scores.append(summarize(counts, [])["f1"])
    return dict(mean=float(np.mean(scores)), range=np.percentile(scores, [2.5, 97.5]).tolist())


def validate_census(rows):
    # Metadata totals for the pinned revisions in recorded.SOURCES.
    sizes = {
        "aloha_mobile_cabinet": (85, 127500),
        "droid_100": (100, 32212),
        "aloha_static_coffee": (50, 55000),
        "aloha_mobile_shrimp": (18, 67500),
        "aloha_sim_insertion_human": (50, 25000),
        "aloha_sim_transfer_cube_human": (50, 20000),
    }
    if set(sizes) != set(SOURCES) or {r["dataset"] for r in rows} != set(SOURCES):
        raise ValueError("Unexpected census sources")
    for name, (count, frames) in sizes.items():
        group = [r for r in rows if r["dataset"] == name]
        if (
            sorted(r["id"] for r in group) != list(range(count))
            or sum(r["frames"] for r in group) != frames
        ):
            raise ValueError(f"Incomplete or duplicate census for {name}")


def aggregate(root, *, synthetic_only=False):
    test = lines(root / "test.jsonl")
    subset = [r for r in test if r["id"] in TEST[:12]]
    if {(r["id"], r["hz"], r["condition"]) for r in test} != set(
        product(TEST, RATES, CONDITIONS)
    ) or len(test) != len(TEST) * len(RATES) * len(CONDITIONS):
        raise ValueError("Missing or duplicate test trial")
    report = {"cut": {}, "typed": {}, "condition": {}, "rate": {}, "visual": {}, "transfer": {}}
    for tol in TOLERANCES:
        report["cut"][str(tol)] = compare(test, EVENT_METHODS, tol=tol)
        report["typed"][str(tol)] = compare(test, ("baseline", "candidate"), True, tol)
    report["paired"] = compare(subset, (*EVENT_METHODS, "rbf", "l2", "features"))
    report["random"] = null(subset)
    for condition in CONDITIONS:
        rows = [r for r in test if r["condition"] == condition]
        report["condition"][condition] = compare(rows, EVENT_METHODS[:4])
    for hz in RATES:
        rows = [r for r in test if r["hz"] == hz]
        report["rate"][hz] = compare(rows, EVENT_METHODS[:4])
    report["latency_ms"] = {
        m: np.percentile(
            [t * 1000 for r in test for t in r["pred"][m]["latency"]], [50, 95]
        ).tolist()
        for m in ("baseline", "candidate")
    }
    report["by_seed"] = {m: [] for m in ("baseline", "candidate")}
    for seed in TEST:
        for m in report["by_seed"]:
            report["by_seed"][m].append(
                np.sum(
                    [score(*targets(r, m, False), 0.25)[0] for r in test if r["id"] == seed], axis=0
                ).tolist()
            )
    report["dev"] = json.loads((root / "dev.json").read_text())
    if synthetic_only:
        (root / "synthetic.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    observed = lines(root / "observed.jsonl")
    for name, (first, last, _) in WINDOWS.items():
        rows = [r for r in observed if r["dataset"] == name]
        if [r["id"] for r in rows] != list(range(first, last)):
            raise ValueError("Incomplete visual windows")
        report["visual"][name] = {
            "duration": sum(r["duration"] for r in rows),
            "typed": {str(tol): compare(rows, EVENT_METHODS[:4], True, tol) for tol in TOLERANCES},
            "cuts": compare(rows, rows[0]["pred"]),
            "episodes": {
                r["id"]: {
                    m: score(*targets(r, m, True), 0.25)[0] for m in ("baseline", "candidate")
                }
                for r in rows
            },
        }
    census = lines(root / "census.jsonl")
    validate_census(census)
    for name in SOURCES:
        rows = [r for r in census if r["dataset"] == name]
        seconds = sum(r["duration"] for r in rows)
        entry = dict(episodes=len(rows), frames=sum(r["frames"] for r in rows), seconds=seconds)
        for m in EVENT_METHODS[:4]:
            entry[m] = dict(
                cuts_min=sum(r[m]["cuts"] for r in rows) * 60 / seconds,
                ms=np.percentile([r[m]["seconds"] * 1e3 for r in rows], [50, 95]).tolist(),
                total_seconds=sum(r[m]["seconds"] for r in rows),
            )
        report["transfer"][name] = entry
    report["environment"] = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        versions={k: version(k) for k in ("numpy", "ruptures", "scipy", "pyarrow", "av")},
        sources=SOURCES,
    )
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=("synthetic", "aggregate", "all"), default="all")
    args = parser.parse_args()
    if args.stage != "aggregate":
        synthetic(args.root)
    aggregate(args.root, synthetic_only=args.stage == "synthetic")
