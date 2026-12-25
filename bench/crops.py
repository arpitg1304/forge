"""Evaluate cropped states with sensor noise on two disjoint episode sets."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from forge.catalog.motion import NOISE_LIMIT, Trace, motion_match, trace
from forge.formats.lerobot_v3.reader import LeRobotV3Reader


def run(source):
    traces = {}
    for ep in islice(LeRobotV3Reader().read_episodes(source), 48):
        item = trace(ep.load_frames(), ep.fps)
        ep.clear_cache()
        if item is None:
            raise ValueError(ep.episode_id)
        traces[ep.episode_id] = item
    if len(traces) != 48:
        raise ValueError("Expected 48 distinct episodes")
    records = []
    for start, seed in [(0, 42), (24, 137)]:
        rng = np.random.default_rng(seed)
        group = list(traces.items())[start : start + 24]
        for eid, item in group:
            x = item.state
            scale = x.std(axis=0)
            noise = rng.normal(size=x.shape) * scale
            cut = round(len(x) * 0.1)
            crop = x[cut:-cut]
            spike = crop.copy()
            spike[len(crop) // 2] += 0.06 * np.sqrt(len(crop)) * scale
            cases = dict(
                copy=(x + 0.05 * noise)[cut:-cut],
                spike=spike,
                offset=crop + 0.06 * scale,
                drift=crop + np.linspace(-0.12, 0.12, len(crop))[:, None] * scale,
                reversed=crop[::-1],
                noise_10=(x + 0.10 * noise)[cut:-cut],
            )
            for name, changed in cases.items():
                query = Trace(changed, item.fps)
                for target, other in group if name == "copy" else [(eid, item)]:
                    error, accepted = motion_match(query, other, allow_noise=True)
                    records.append(
                        [
                            eid,
                            target,
                            name if eid == target else "different_take",
                            error,
                            accepted and error <= NOISE_LIMIT,
                            accepted,
                        ]
                    )
    return dict(
        snapshot=source.name,
        seeds=[42, 137],
        columns=["episode", "target", "case", "error", "previous", "accepted"],
        crops=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(run(parser.parse_args().source), allow_nan=False))
