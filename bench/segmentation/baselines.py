"""Cache native PELT cuts. No fitting or reference labels are used here."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from forge.segment import SegmentAnalyzer

from .fixtures import CONDITIONS, RATES, TEST, generate


def baseline(x, t, model):
    start = perf_counter()
    result = SegmentAnalyzer(cost_model=model, min_duration=0.2).segment_episode_arrays(
        "trial", x, timestamps=t
    )
    elapsed = perf_counter() - start
    if result.error:
        raise ValueError(result.error)
    return {"cuts": t[result.changepoints].tolist(), "seconds": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclude cold imports from measured time.
    warm = generate(0, 15, "clean")
    for model in ("l2", "rbf"):
        baseline(warm.x, warm.t, model)
    with args.out.open("w") as stream:
        for seed in TEST[:12]:
            for hz in RATES:
                for condition in CONDITIONS:
                    trial = generate(seed, hz, condition)
                    for model in ("l2", "rbf"):
                        data = baseline(trial.x, trial.t, model)
                        print(
                            json.dumps(
                                dict(seed=seed, hz=hz, condition=condition, method=model, **data)
                            ),
                            file=stream,
                            flush=True,
                        )


if __name__ == "__main__":
    main()
