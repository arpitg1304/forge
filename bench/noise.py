"""Stress motion verification on held-out copies, mismatches and structured faults."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from forge.catalog.motion import MAX_ERROR, Trace, motion_match, trace
from forge.formats.lerobot_v3.reader import LeRobotV3Reader


def run(source, seed=42):
    traces = {}
    for episode in islice(LeRobotV3Reader().read_episodes(source), 24):
        item = trace(episode.load_frames(), episode.fps)
        episode.clear_cache()
        if item is None:
            raise ValueError(f"Unusable episode {episode.episode_id}")
        traces[episode.episode_id] = item
    if len(traces) != 24:
        raise ValueError("Expected 24 distinct episodes")
    rng = np.random.default_rng(seed)
    records = []
    for i, (eid, item) in enumerate(traces.items()):
        state = item.state
        scale = state.std(axis=0)
        noise = rng.normal(size=state.shape) * scale
        phase = np.linspace(0, 2 * np.pi, len(state))[:, None]
        spike = state.copy()
        spike[len(state) // 2] += 0.06 * np.sqrt(len(state)) * scale
        cases = dict(
            noise_1=state + 0.01 * noise,
            noise_5=state + 0.05 * noise,
            noise_10=state + 0.10 * noise,
            offset=state + 0.06 * scale,
            drift=state + np.sin(phase) * 0.085 * scale,
            spike=spike,
            reversed=state[::-1],
        )
        cut = int(round(0.1 * len(state)))
        cases["trim_noise_5"] = cases["noise_5"][cut:-cut]
        split = "original" if i < 12 else "holdout"
        for name, changed in cases.items():
            query = Trace(changed, item.fps)
            for j, (other_id, other) in enumerate(traces.items()):
                if eid != other_id and (name != "noise_5" or i // 12 != j // 12):
                    continue
                error, accepted = motion_match(query, other, allow_noise=True)
                records.append(
                    dict(
                        split=split,
                        episode=eid,
                        target=other_id,
                        case=name if eid == other_id else "different_take",
                        error=error,
                        strict=error is not None and error <= MAX_ERROR,
                        tolerant=accepted,
                    )
                )
    return dict(snapshot=source.name, seed=seed, trials=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(run(parser.parse_args().source), indent=2, allow_nan=False))
