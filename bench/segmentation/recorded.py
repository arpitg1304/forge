"""Scoring inputs and a separate, unlabelled transfer census from cached LeRobot v3."""

import argparse
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from forge.formats.lerobot_v3.reader import LeRobotV3Reader

from .baselines import baseline
from .tune import detector
from .video import WINDOWS

SOURCES = {
    "aloha_mobile_cabinet": "7a752b39f7e69de7e38aee485a6bab07528a061a",
    "droid_100": "87301a2d2e99340e2010c9ef0f1d8e780b08aaf9",
    "aloha_static_coffee": "b144896feb1f37398a862927b22cd3abdf005a6b",
    "aloha_mobile_shrimp": "6e828202059d2cc204b61ff968c232d202127a34",
    "aloha_sim_insertion_human": "cc571a3c661df81b566dbfde3d5c1e85fcdf7884",
    "aloha_sim_transfer_cube_human": "6a43d500f101255823a9d2b9dc244eeb01a2cd31",
}
CANDIDATE = dict(window=0.2, threshold=0.06)


def source(hub, name):
    return hub / f"datasets--lerobot--{name}" / "snapshots" / SOURCES[name]


def recordings(hub, name):
    path = source(hub, name)
    info = json.loads((path / "meta/info.json").read_text())
    if name.startswith("aloha"):
        names = info["features"]["observation.state"]["names"]["motors"]
        if (names[6], names[13]) != ("left_gripper", "right_gripper"):
            raise ValueError("Unverified gripper columns")
    episodes = LeRobotV3Reader().read_episodes(path)
    count = 0
    for i, ep in enumerate(episodes):
        count += 1
        frames = list(ep.frames())
        if ep.episode_id != f"episode_{i:06d}" or any(f.index != j for j, f in enumerate(frames)):
            raise ValueError("Unexpected frame or episode order")
        x = np.array([f.state for f in frames])
        t = np.array([f.timestamp for f in frames], dtype=float)
        t -= t[0]
        if not np.isfinite(t).all() or not np.allclose(t, np.arange(len(t)) / ep.fps, atol=0.001):
            raise ValueError(f"Unexpected clock in {name} {i}")
        yield i, x, t, ep.fps
    if count != info["total_episodes"]:
        raise ValueError("Incomplete snapshot")


def predict(analyzer, x, t):
    start = perf_counter()
    result = analyzer.segment_episode_arrays("recording", x, timestamps=t)
    elapsed = perf_counter() - start
    if result.error:
        raise ValueError(result.error)
    events = [
        (e.time_seconds, e.kind, e.channels[0] if e.kind.startswith("gripper") else -1)
        for e in result.events
    ]
    latency = [float(t[e.confirmed_frame] - e.time_seconds) for e in result.events]
    if result.changepoints != sorted({e.frame for e in result.events if e.used_as_cut}):
        raise ValueError("Cut without evidence")
    return dict(
        cuts=t[result.changepoints].tolist(), events=events, seconds=elapsed, latency=latency
    )


def methods(name):
    kwargs = dict(dims=(), method="motion") if name == "droid_100" else dict(dims=(6, 13))
    return {
        "baseline": detector(**kwargs),
        "candidate": detector(**CANDIDATE, **kwargs),
        "span": detector(window=0.2, **kwargs),
        "threshold": detector(threshold=0.06, **kwargs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--census", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as stream:
        for name in SOURCES if args.census else WINDOWS:
            analyzers = methods(name)
            records = recordings(args.hub, name)
            if not args.census:
                first, last, duration = WINDOWS[name]
                records = islice(records, first, last)
            for i, x, t, fps in records:
                if not args.census:
                    n = int(duration * fps)
                    x, t = x[:n], t[:n]
                result = dict(dataset=name, id=i, frames=len(t), duration=len(t) / fps)
                if args.census:
                    for key, a in analyzers.items():
                        pred = predict(a, x, t)
                        result[key] = dict(
                            seconds=pred["seconds"],
                            cuts=len(pred["cuts"]),
                            events=len(pred["events"]),
                        )
                else:
                    result["pred"] = {key: predict(a, x, t) for key, a in analyzers.items()}
                    if name != "droid_100":
                        result["pred"]["gripper"] = predict(
                            detector(method="gripper", dims=(6, 13)), x, t
                        )
                    for model in ("l2", "rbf"):
                        result["pred"][model] = baseline(x, t, model)
                print(json.dumps(result, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
