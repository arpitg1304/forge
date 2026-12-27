"""Sensor alignment, temporal support and late occlusion controls."""

import json
from collections import Counter

import numpy as np
import pytest

from bench.segmentation.transport import CABINET, FRESH, KEY, validate
from bench.segmentation.transport_prefix import decide, detect, evidence
from bench.segmentation.transport_trial import calibrate, summarize


def test_fresh_episodes_are_disjoint_and_cannot_fit():
    key = json.loads(FRESH.read_text())
    validate(key)
    old = {
        (c["dataset"], c["episode"])
        for p in [KEY, CABINET]
        for c in json.loads(p.read_text())["clips"]
    }
    for c in key["clips"]:
        assert (c["dataset"], c["episode"]) not in old
        assert c["split"].startswith("new_")
        with pytest.raises(ValueError, match="development"):
            calibrate([c])
    assert Counter(t["label"] for c in key["clips"] for t in c["targets"]) == dict(
        onset=26, none=30, unclear=4
    )


def simulated(
    rate, *, lost=None, jump=False, gap=10, dataset="droid_100", moving=True, closed=True
):
    # Same 1 s departure seen at different rates with a 50 Hz sensor stream.
    indices = np.rint(np.arange(rate * 2) * 50 / rate).astype(int)
    t = indices[:lost] / 50
    distance = 20 * (t > 1) if jump else np.maximum(t - 1, 0) * 50
    points = np.column_stack([distance, np.zeros_like(t)])
    tracks = dict(lost=lost, xy=dict(gripper=points, pod=points + [gap, 0]))
    droid = dataset == "droid_100"
    state = np.zeros((100, 7 if droid else 14))
    offset = 7 if dataset == "aloha_mobile_shrimp" else 0
    state[:, offset] = np.arange(100) * 0.02 if moving else 0
    state[:, offset + 6] = float(closed if droid else not closed)
    return evidence(
        tracks, indices, 50, 320, state, dataset, [0, 0, 10, 10], [gap, 0, gap + 10, 10]
    )


@pytest.mark.parametrize("rate", [15, 30, 50])
def test_native_times_survive_decimation_and_late_loss(rate):
    lost = int(rate * 1.5)
    trace = simulated(rate, lost=lost)
    pred = decide(trace, 0.04)
    assert pred["status"] == "onset"
    assert 48 <= pred["frame"] <= 55
    assert pred["frame"] < pred["confirmed"] < pred["lost"]
    assert decide(trace, 0.04, require_full=True)["status"] == "lost"
    assert decide(simulated(rate, lost=0), 0.04)["status"] == "lost"
    assert decide(simulated(rate, jump=True), 0.04)["status"] == "quiet"


@pytest.mark.parametrize(
    "dataset", ["droid_100", "aloha_mobile_shrimp", "aloha_mobile_cabinet", "aloha_static_coffee"]
)
def test_sensor_direction_arm_and_proximity(dataset):
    assert decide(simulated(50, dataset=dataset), 0.04)["status"] == "onset"
    for flag in [dict(closed=False), dict(moving=False), dict(gap=60)]:
        trace = simulated(50, dataset=dataset, **flag)
        assert decide(trace, 0.04, gate="none")["status"] == "onset"
        assert decide(trace, 0.04)["status"] == "quiet"


def test_half_peak_is_offline_and_lost_neighbor_never_passes_pair():
    trace = simulated(50)
    trace["events"][0]["speed"] = 0.041
    first = decide(trace, 0.04)
    assert first["frame"] < decide(trace, 0.04, half=True)["frame"]
    row = dict(episode=1, split="eval", fps=50, rate=50)
    rows = [
        dict(row, label="onset", frame=50, predictions=dict(near=first)),
        dict(
            row,
            label="none",
            frame=None,
            predictions=dict(near=decide(simulated(50, lost=30), 0.04)),
        ),
    ]
    stats = summarize(rows)["metrics"]["near"]
    assert (stats["tp"], stats["alarms"], stats["lost"], stats["pairs"]) == (1, 0, 1, 0)


def test_reject_misaligned_state_and_timestamp_errors():
    with pytest.raises(ValueError, match="one state"):
        detect(np.empty((20, 4, 4, 3)), 15, None, None, np.zeros((19, 7)), "droid_100", 0.04)
    with pytest.raises(ValueError, match="clock"):
        evidence({}, [0, 1, 1], 15, 320, np.zeros((3, 7)), "droid_100", None, None)
    with pytest.raises(ValueError, match="beyond track"):
        decide(dict(simulated(30), lost=1), 0.04)


def test_rgb_detector_keeps_onset_when_target_disappears():
    pytest.importorskip("cv2")
    # Both textured patches translate together. The target vanishes well after onset.
    rng = np.random.default_rng(932)
    texture = rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)
    rgb = np.zeros((36, 90, 160, 3), dtype=np.uint8)
    for i, image in enumerate(rgb):
        x = 20 + max(i - 10, 0)
        image[20:44, x : x + 24] = texture
        if i < 24:
            image[48:72, x : x + 24] = texture[::-1]
    state = np.zeros((36, 7))
    state[:, 0] = np.arange(36) * 0.005
    state[:, 6] = 1
    args = ([20, 20, 44, 44], [20, 48, 44, 72])
    pred = detect(rgb, 15, *args, state, "droid_100", 0.04)
    prefix = detect(rgb[:20], 15, *args, state[:20], "droid_100", 0.04)
    assert pred["frame"] == prefix["frame"] == 11
    assert pred["confirmed"] == prefix["confirmed"] == 12
    assert pred["lost"] == 24 and prefix["lost"] is None
