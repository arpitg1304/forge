"""Paired repeated inference timings on identical resident arrays, no file I/O."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from forge.segment import SegmentAnalyzer

from .fixtures import RATES, generate
from .recorded import CANDIDATE
from .tune import detector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(37)
    methods = {m: SegmentAnalyzer(cost_model=m, min_duration=0.2) for m in ("l2", "rbf")}
    methods.update(baseline=detector(), candidate=detector(**CANDIDATE))
    warm = generate(0, 15, "clean")
    for a in methods.values():
        a.segment_episode_arrays("warm", warm.x, timestamps=warm.t)
    with args.out.open("w") as stream:
        for hz in RATES:
            for seed in [100, 101, 102]:
                trial = generate(seed, hz, "noise")
                for rep in range(3):
                    for key in rng.permutation(list(methods)):
                        a = methods[key]
                        start = time.perf_counter_ns()
                        cpu = time.process_time_ns()
                        result = a.segment_episode_arrays("trial", trial.x, timestamps=trial.t)
                        cpu = time.process_time_ns() - cpu
                        elapsed = time.perf_counter_ns() - start
                        if result.error:
                            raise ValueError(result.error)
                        print(
                            json.dumps(
                                dict(
                                    method=key,
                                    hz=hz,
                                    seed=seed,
                                    repeat=rep,
                                    cuts=result.changepoints,
                                    wall_ms=elapsed / 1e6,
                                    cpu_ms=cpu / 1e6,
                                )
                            ),
                            file=stream,
                            flush=True,
                        )


if __name__ == "__main__":
    main()
