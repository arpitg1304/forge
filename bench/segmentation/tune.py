"""Select one configuration on development seeds only."""

import json
from itertools import product

from forge.segment import SegmentAnalyzer

from .fixtures import CONDITIONS, DEV, RATES, generate
from .metrics import cuts, score, summarize


def detector(window=0.0, threshold=0.1, debounce=0.1, dims=(6, 7), method="hybrid"):
    return SegmentAnalyzer(
        method=method,
        gripper_dims=dims,
        gripper_polarity=("open-high",) * len(dims) if method != "motion" else (),
        min_duration=0.2,
        motion_window=window,
        motion_threshold=threshold,
        debounce=debounce,
    )


def main():
    fixtures = [generate(seed, hz, c) for seed, hz, c in product(DEV, RATES, CONDITIONS)]
    rows = []
    for window, threshold, debounce in product(
        [0, 0.12, 0.20, 0.32], [0.06, 0.10, 0.16], [0.1, 0.2]
    ):
        analyzer = detector(window, threshold, debounce)
        counts, errors = [], []
        for trial in fixtures:
            r = analyzer.segment_episode_arrays("dev", trial.x, timestamps=trial.t)
            if r.error:
                raise ValueError(r.error)
            count, err = score(
                cuts(t for t, _, _ in trial.truth), cuts(trial.t[r.changepoints]), 0.25
            )
            counts.append(count)
            errors.extend(err)
        rows.append(
            dict(window=window, threshold=threshold, debounce=debounce, **summarize(counts, errors))
        )
    print(json.dumps(sorted(rows, key=lambda row: -row["f1"]), indent=2))


if __name__ == "__main__":
    main()
