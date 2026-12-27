"""CPU benchmark for prefix decisions, sensor gates and native-frame decimation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .metrics import bootstrap
from .object_motion import track
from .object_pilot import evaluate
from .transport import CABINET, FRESH, KEY, sha256, validate
from .transport_motion import strengths
from .transport_prefix import decide, evidence
from .transport_scores import inputs

MODES = {
    "whole": ("normal", "none", True),
    "prefix": ("normal", "none", False),
    "jaw": ("normal", "jaw", False),
    "fused": ("normal", "both", False),
    "dense": ("dense", "both", False),
    "near": ("dense", "near", False),
    "half": ("dense", "near", False),
}


def sensors(hub, name, src):
    import pyarrow.parquet as pq

    root = hub / ("datasets--" + src["repo"].replace("/", "--")) / "snapshots" / src["revision"]
    info = json.loads((root / "meta/info.json").read_text())
    names = info["features"]["observation.state"]["names"]["motors"]
    if info["fps"] != src["fps"] or (
        name.startswith("aloha") and (names[6], names[13]) != ("left_gripper", "right_gripper")
    ):
        raise ValueError("Unverified sensor layout or clock")
    paths = sorted(root.glob("data/**/*.parquet"))
    t = pq.read_table(
        paths, columns=["episode_index", "frame_index", "timestamp", "observation.state"]
    )
    ids = t["episode_index"].to_numpy()
    x = np.array(t["observation.state"].to_pylist())
    frames = t["frame_index"].to_numpy()
    seconds = t["timestamp"].to_numpy()
    data = {}
    for i in np.unique(ids):
        mask = ids == i
        f = frames[mask]
        if not np.array_equal(f, np.arange(len(f))) or not np.allclose(
            seconds[mask], f / src["fps"], atol=0.001, rtol=0
        ):
            raise ValueError("Unaligned episode telemetry")
        data[int(i)] = x[mask]
    return data, {str(p.relative_to(root)): sha256(p) for p in paths}


def collect(root, key_path, hub, rates=False):
    key = json.loads(key_path.read_text())
    validate(key)
    index = json.loads((root / "index.json").read_text())
    sources = {k: sensors(hub, k, v) for k, v in key["sources"].items()}
    rows = []
    for c, saved, rgb in inputs(root, key, index, key_path):
        name = c["dataset"]
        fps = saved["fps"]
        state = sources[name][0][c["episode"]][c["start"] : c["stop"]]
        if len(state) != len(rgb):
            raise ValueError("Missing state rows")
        for rate in [15, 30, 50] if rates and fps == 50 else [fps]:
            indices = np.rint(np.arange(round(len(rgb) * rate / fps)) * fps / rate).astype(int)
            view = rgb if rate == fps else rgb[indices]
            for t, item in zip(c["targets"], saved["targets"], strict=True):
                args = (view, c["gripper"], t["box"])
                row = dict(
                    id=item["id"],
                    episode=c["episode"],
                    split=c["split"],
                    fps=fps,
                    rate=rate,
                    scene=c["scene"],
                    label=t["label"],
                    kind=t["kind"],
                    start=c["start"],
                    frame=None if t["frame"] is None else t["frame"] - c["start"],
                )
                for mode, spacing in [("normal", 4), ("dense", 2)]:
                    tic = perf_counter()
                    fg = track(*args, reference=False, spacing=spacing)
                    row[mode] = evidence(
                        fg, indices, fps, rgb.shape[2], state, name, c["gripper"], item["box"]
                    )
                    row[mode]["seconds"] = perf_counter() - tic
                    if mode == "normal":
                        peak = None
                        if fg["lost"] is None:
                            restart, _ = strengths(
                                dict(fg["xy"], background=np.zeros((len(view), 2))),
                                rate,
                                rgb.shape[2],
                            )
                            # Frozen OBJ-06 fixed-camera threshold, in image widths/s.
                            if restart.max() >= 0.020486216538101298:
                                peak = int(indices[restart.argmax()])
                        row["baseline"] = dict(frame=peak, lost=row[mode]["lost"])
                rows.append(row)
    return rows, dict(
        key=sha256(key_path),
        index=sha256(root / "index.json"),
        state={k: v[1] for k, v in sources.items()},
    )


def infer(r, method, threshold):
    if method == "baseline":
        return r["baseline"]
    trace, gate, full = MODES[method]
    return decide(r[trace], threshold, gate=gate, require_full=full, half=method == "half")


def calibrate(dev):
    if not dev or any(
        r["split"] != "dev" or r["label"] == "unclear" or r["rate"] != r["fps"] for r in dev
    ):
        raise ValueError("Calibration needs scored native development rows")

    def rank(t):
        preds = [infer(r, "prefix", t)["frame"] for r in dev]
        a, _ = evaluate(dev, preds, dev[0]["fps"])
        return a["f1"], -a["alarms"], t

    return max([i / 1000 for i in range(5, 101, 5)], key=rank)


def summarize(rows):
    if len({(r["split"], r["fps"], r["rate"]) for r in rows}) != 1:
        raise ValueError("Mixed groups")
    fps = rows[0]["fps"]
    stats, counts = {}, {}
    for m in rows[0]["predictions"]:
        pred = [r["predictions"][m] for r in rows]
        a, units = evaluate(rows, [p["frame"] for p in pred], fps)
        pairs, clusters = {}, {}
        for r, p, unit in zip(rows, pred, units, strict=True):
            ep = r["episode"]
            clusters.setdefault(ep, np.zeros(3, dtype=int))[:] += unit
            pairs.setdefault(ep, {})[r["label"]] = (
                bool(unit[0])
                if r["frame"] is not None
                else p["frame"] is None and p["lost"] is None
            )
        counts[m] = list(clusters.values())
        a.update(
            lost=sum(p["lost"] is not None for p in pred),
            retained=sum(p["lost"] is not None and p["frame"] is not None for p in pred),
            pairs=sum(len(v) == 2 and all(v.values()) for v in pairs.values()),
            paired_total=sum(len(v) == 2 for v in pairs.values()),
            f1_ci=bootstrap(counts[m]),
        )
        stats[m] = a
    return dict(
        metrics=stats,
        near_minus_control={
            m: bootstrap(counts["near"], c) for m, c in counts.items() if m != "near"
        },
    )


def report(rows, threshold):
    groups = {}
    for r in rows:
        r["predictions"] = {m: infer(r, m, threshold) for m in ("baseline", *MODES)}
        if r["label"] != "unclear":
            groups.setdefault(f"{r['split']}-{r['rate']}", []).append(r)
    return {s: summarize(group) for s, group in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--cabinet", type=Path)
    parser.add_argument("--rates", action="store_true")
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    args = parser.parse_args()
    rows, metadata = [], {}
    for root, key in [(args.transport, KEY), (args.cabinet, CABINET), (args.fresh, FRESH)]:
        if root:
            data, meta = collect(root, key, args.hub, args.rates)
            rows.extend(data)
            metadata[key.name] = meta
    threshold = calibrate([r for r in rows if r["split"] == "dev" and r["label"] != "unclear"])
    output = dict(threshold=threshold, inputs=metadata, groups=report(rows, threshold), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, allow_nan=False) + "\n")
    print("threshold", threshold)
    for name, group in output["groups"].items():
        print(
            name,
            [
                (m, round(a["f1"], 3), a["alarms"], a["lost"], a["pairs"])
                for m, a in group["metrics"].items()
            ],
        )
