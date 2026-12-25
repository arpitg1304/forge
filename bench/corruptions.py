"""Paired synthetic controls for the default proprioception and video checks."""

import argparse
import json

import numpy as np

from bench.run import positive
from forge.core.models import Episode, Frame, LazyImage
from forge.quality import QualityAnalyzer
from forge.quality.video import VideoQualityAnalyzer


def video(images, fps):
    frames = [
        Frame(
            index=i,
            timestamp=i / fps,
            images={"wrist": LazyImage(loader=lambda x=x: x, height=32, width=32)},
        )
        for i, x in enumerate(images)
    ]
    episode = Episode("synthetic", fps=fps, _frames_cache=frames)
    return VideoQualityAnalyzer().analyze_episode(episode).per_camera["wrist"]


def cases(fps, rng):
    t = np.arange(6 * fps) / fps
    q = np.column_stack([t * 0.1, np.sin(t + rng.uniform(0, 6))])
    i = int(rng.integers(fps, 4 * fps))
    analyze = QualityAnalyzer(fps=fps).analyze_episode_arrays
    clean = analyze("clean", q, q, t)
    for flag, value in [
        ("nan_in_actions", np.nan),
        ("inf_in_actions", np.inf),
        ("psd_high_band_chatter", 100.0),
    ]:
        a = q.copy()
        a[i, 0] = value
        fault = analyze(flag, a, q, t)
        yield flag, clean, fault, None
        if flag == "psd_high_band_chatter":
            kind = "action_spike_candidate"
            yield kind, clean, fault, (kind, i, i + 1)

    for flag, offset in [("duplicate_timestamps", 1), ("out_of_order_timestamps", 2)]:
        times = t.copy()
        times[i] = t[i - offset]
        yield flag, clean, analyze(flag, q, q, times), None

    keep = np.r_[0:i, i + fps // 2 : len(t)]
    gap = analyze("gap", q[keep], q[keep], t[keep])
    yield "timestamp_gaps", clean, gap, ("timestamp_gap", i - 1, i + 1)

    for name, start, end in [("whole", 0, len(t)), ("partial", i, i + fps)]:
        state = q.copy()
        state[start:end, 1] = state[start, 1]
        fault = analyze(name, q, state, t)
        yield f"stuck_joint_candidate/{name}", clean, fault, ("stuck_joint_candidate", start, end)

    frames = rng.integers(32, 224, (len(t), 32, 32, 3), dtype=np.uint8)
    clean_cam = video(frames, fps)
    black = frames.copy()
    black[i] = 0
    yield "black_frames", clean_cam, video(black, fps), ("video_black_frame", i, i + 1)
    frozen = frames.copy()
    frozen[i : i + fps] = frames[i]
    yield "frozen_frames", clean_cam, video(frozen, fps), ("video_frozen_candidate", i, i + fps)


def measure(fps, trials, seed):
    rng = np.random.default_rng(seed)
    results = {}
    for _ in range(trials):
        for name, clean, damaged, span in cases(fps, rng):
            flag = name.split("/")[0]
            counts = results.setdefault(
                name, {"detected": 0, "clean_flags": 0, "exact_spans": 0 if span else None}
            )
            counts["clean_flags"] += int(flag in clean.flags)
            if flag == "psd_high_band_chatter":
                counts.setdefault("unavailable", 0)
                counts["unavailable"] += int(damaged.psd_bands is None)
            if flag not in damaged.flags:
                continue
            counts["detected"] += 1
            if span:
                counts["exact_spans"] += int(
                    any(
                        (e.kind, e.start_frame, e.end_frame) == span
                        and (flag != "stuck_joint_candidate" or e.channels == [1])
                        and (flag != "action_spike_candidate" or e.channels == [0])
                        for e in damaged.events
                    )
                )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=positive, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    scores = {fps: measure(fps, args.trials, args.seed) for fps in (15, 30, 50)}
    print(json.dumps({"config": vars(args), "by_fps": scores}, indent=2, allow_nan=False))
