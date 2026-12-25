"""Inject one-second holds and isolated spikes into copies of recorded signals."""

import argparse
import json
from pathlib import Path

import numpy as np

from forge.formats.lerobot_v3.reader import LeRobotV3Reader
from forge.quality import QualityAnalyzer


def run(source):
    rows = []
    for ep in LeRobotV3Reader().read_episodes(source):
        frames = ep.load_frames()
        t = np.array([f.timestamp for f in frames])
        a = np.stack([f.action for f in frames]).astype(float)
        q = np.stack([f.state for f in frames]).astype(float)
        fps = round(ep.fps)
        start = (len(t) - fps) // 2
        stop = start + fps
        if start < 1 or not np.isfinite(a).all() or not np.isfinite(q).all():
            rows.append(dict(id=ep.episode_id, skipped=True))
            continue
        analyze = QualityAnalyzer(fps=fps).analyze_episode_arrays
        baseline = analyze(ep.episode_id, a, q, t)
        row = dict(id=ep.episode_id, start=start, stop=stop)
        for name, data, kind in (
            ("freeze", q, "stuck_joint_candidate"),
            ("spike", a, "action_spike_candidate"),
        ):
            channel = int(np.argmax(np.count_nonzero(np.diff(data, axis=0), axis=0)))
            changed = data.copy()
            if name == "freeze":
                changed[start:stop, channel] = data[start, channel]
                result = analyze(ep.episode_id, a, changed, t)
                end = stop
            else:
                changed[start, channel] += 3 * np.ptp(data[:, channel])
                result = analyze(ep.episode_id, changed, q, t)
                end = start + 1
            row[name] = {
                "channel": channel,
                "changed": not np.array_equal(changed, data),
                "baseline_flag": kind in baseline.flags,
                "baseline_exact": exact(baseline, kind, channel, start, end),
                "injected_exact": exact(result, kind, channel, start, end),
            }
        rows.append(row)
        ep.clear_cache()
    if not rows:
        raise ValueError("No episodes found")
    summary = {}
    for name in ("freeze", "spike"):
        controls = [r[name] for r in rows if name in r]
        trials = [r for r in controls if r["changed"] and not r["baseline_exact"]]
        summary[name] = {
            "controls": len(controls),
            "baseline_flagged": sum(r["baseline_flag"] for r in controls),
            "injections": len(trials),
            "exact": sum(r["injected_exact"] for r in trials),
        }
    return {"snapshot": source.name, "summary": summary, "episodes": rows}


def exact(quality, kind, channel, start, end):
    return any(
        e.kind == kind and channel in e.channels and (e.start_frame, e.end_frame) == (start, end)
        for e in quality.events
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(run(parser.parse_args().source), allow_nan=False, indent=2))
