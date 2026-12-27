"""Checks for the local segmentation experiments, requiring no dataset downloads."""

from itertools import combinations

import numpy as np
import pytest

from bench.segmentation.fixtures import generate
from bench.segmentation.metrics import bootstrap, cuts, match, score, summarize
from forge.segment import SegmentAnalyzer


def test_match_optimizes_cardinality_then_error():
    # Greedily matching .19 with .2 loses the second possible match.
    assert match([0.19, 0.3], [0.2, 0.02], 0.18) == [(0.19, 0.02), (0.3, 0.2)]
    assert match([1], [0.92, 1.01], 0.1) == [(1, 1.01)]
    assert match([], [], 0.25) == []
    assert len(match([1.0], [1.1000001], 0.1)) == 1
    assert not match([1.0], [1.1001], 0.1)
    with pytest.raises(ValueError):
        match([np.nan], [], 0.25)


def test_match_against_exhaustive_ordered_pairs():
    rng = np.random.default_rng(44)
    for _ in range(120):
        a = sorted(rng.random(rng.integers(1, 6)))
        b = sorted(rng.random(rng.integers(1, 6)))
        options = []
        for n in range(min(len(a), len(b)) + 1):
            for x in combinations(a, n):
                for y in combinations(b, n):
                    errors = [abs(t - u) for t, u in zip(x, y, strict=True)]
                    if all(e <= 0.2 for e in errors):
                        options.append((-n, sum(errors)))
        pairs = match(a, b, 0.2)
        assert (-len(pairs), sum(abs(t - u) for t, u in pairs)) == pytest.approx(min(options))


def test_typed_events_are_independent_of_coincident_cuts():
    ref = [(1, "open", 6), (1, "open", 13)]
    pred = [(1, "open", 6), (1, "close", 13), (1, "open", 6)]
    assert score(ref, pred, 0.25)[0] == [1, 2, 1]
    assert cuts([1, 1]) == [(1, "cut", -1)]
    assert summarize([[0, 0, 0]], [])["f1"] is None
    assert bootstrap([[1, 0, 1], [2, 3, 4]], [[1, 0, 1], [2, 3, 4]]) == [0, 0]


def test_generator_pairs_geometry_across_rates_and_masks_no_events():
    low, high = [generate(102, hz, "clean") for hz in (5, 50)]
    assert low.truth == high.truth and len(low.truth) == 6
    np.testing.assert_allclose(low.x, high.x[::10])
    assert not generate(102, 50, "stationary").truth
    assert len(generate(102, 50, "bimanual").truth) == 8
    assert np.all(np.diff(generate(102, 50, "jitter").t) > 0)


def test_speed_support_and_confirmation_use_actual_frames():
    t = np.arange(100) / 50
    x = np.clip(t - 0.6, 0, 0.8)[:, None]
    config = dict(method="motion", motion_threshold=0.5, debounce=0.1, min_duration=0.2)
    adj = SegmentAnalyzer(**config).segment_episode_arrays("ep", x, timestamps=t)
    wide = SegmentAnalyzer(**config, motion_window=0.2).segment_episode_arrays(
        "ep", x, timestamps=t
    )
    assert adj.changepoints == wide.changepoints == [30, 70]
    assert [e.confirmed_frame for e in adj.events] == [35, 75]
    assert [e.confirmed_frame for e in wide.events] == [40, 80]
    for e in wide.events:
        changed = x.copy()
        changed[e.confirmed_frame + 1 :] += 4
        replay = SegmentAnalyzer(**config, motion_window=0.2).segment_episode_arrays(
            "ep", changed, timestamps=t
        )
        assert e in replay.events


def test_motion_window_is_opt_in_and_gripper_independent():
    x = generate(103, 15, "bimanual")

    def events(span):
        a = SegmentAnalyzer(method="hybrid", gripper_dims=(6, 7), motion_window=span)
        return [
            e.frame
            for e in a.segment_episode_arrays("ep", x.x, timestamps=x.t).events
            if e.kind.startswith("gripper")
        ]

    assert events(0.2) == events(0)
    for kwargs in (dict(method="motion", motion_window=-1), dict(method="pelt", motion_window=0.1)):
        with pytest.raises(ValueError):
            SegmentAnalyzer(**kwargs)


@pytest.mark.parametrize("direction", [1, -1])
def test_review_midpoint_respects_direction_and_reversal(direction):
    from types import SimpleNamespace

    pytest.importorskip("PIL")
    pytest.importorskip("pyarrow")
    from bench.segmentation.cursor import midpoint

    event = SimpleNamespace(
        kind="gripper_opening" if direction == 1 else "gripper_closing",
        frame=2,
        baseline_frame=0,
        baseline=0.0,
    )
    x = direction * np.array([0.0, 0.09, 0.17, 0.3, 0.52, 0.52, 1.0, 1.0])
    times = np.arange(len(x)) / 50
    assert midpoint(x, times, event, 6) == 3
    assert midpoint(x, times, event, 8) == 4
    assert midpoint(x * 0, times, event, 6) == event.frame


def test_video_lag_sign_and_constant_input():
    pytest.importorskip("PIL")
    pytest.importorskip("pyarrow")
    from bench.segmentation.alignment import profile

    signal = np.random.default_rng(83).random(80)
    for shift in (-3, 0, 4):
        curve = profile(signal, np.roll(signal, shift), 5)
        assert np.argmax(curve) - 5 == shift
        assert max(curve) == pytest.approx(1)
    assert profile(signal, np.ones(80), 5) is None


def test_window_uses_elapsed_time_with_irregular_sampling():
    from forge.segment.events import motion_speed

    times = np.array([0, 0.01, 0.025, 0.04, 0.055, 0.075, 0.087])
    speed, radius = motion_speed((times * 3)[:, None], times, 0.06)
    assert radius == 2
    np.testing.assert_allclose(speed, 3)
