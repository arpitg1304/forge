"""Tests for the local segmentation benchmark, without downloading recordings."""

import json

import numpy as np
import pytest

from bench.segmentation.object_motion import WINDOW, extract, movement, track
from bench.segmentation.object_pilot import KEY, METHODS, calibrate, evaluate, proposal, report


def test_key_is_frozen_in_episode_coordinates():
    key = json.loads(KEY.read_text())
    rows = key["clips"]
    assert sorted(r["episode"] for r in rows) == list(range(20))
    assert [r["episode"] for r in rows if r["split"] == "dev"] == [0, 2, 5, 6, 9]
    assert [r["episode"] for r in rows if r["label"] == "unclear"] == [4, 8, 15]
    for r in rows:
        assert (r["frame"] is None) == (r["label"] != "onset")
        if r["frame"] is not None:
            assert key["start"] <= r["frame"] < key["stop"]
        for box in ("gripper", "pod"):
            x, y, right, bottom = r[box]
            assert 0 <= x < right <= 640 and 0 <= y < bottom <= 480


def test_common_translation_and_opposed_motion():
    camera = np.arange(30).reshape(-1, 1) * np.array([[2, -1]])
    delta = np.arange(30).reshape(-1, 1) * np.array([[1, 0]])
    tracks = dict(background=camera, gripper=camera + delta)
    np.testing.assert_allclose(movement(tracks), WINDOW)
    for pod in (camera, camera - delta, camera + delta[:, ::-1]):
        np.testing.assert_allclose(movement(dict(**tracks, pod=pod)), 0)
    np.testing.assert_allclose(movement(dict(**tracks, pod=camera + delta / 2)), WINDOW / 2)


def test_lk_matches_a_synthetic_restart():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(23)
    texture = rng.integers(0, 256, (120, 180, 3), dtype=np.uint8)
    frames = []
    for i in range(34):
        f = np.zeros_like(texture)
        f[:30] = texture[:30]
        for x in (20, 100):
            left = x + max(0, i - 15)
            f[55:88, left : left + 33] = texture[55:88, x : x + 33]
        frames.append(f)
    result = extract(frames, [20, 55, 53, 88], [100, 55, 133, 88])
    assert result["tracks"]["lost"] is None
    assert result["peak"] == 15
    assert proposal(result, 4, 110) == 125
    assert proposal(result, 20, 110) is None


def test_textureless_target_is_a_loss_even_if_gripper_survives():
    pytest.importorskip("cv2")
    img = np.random.default_rng(4).integers(0, 256, (100, 160, 3), dtype=np.uint8)
    img[40:90, 80:130] = 0
    frames, grip = [img] * 20, [15, 42, 65, 85]
    assert track(frames, grip)["lost"] is None
    result = extract(frames, grip, [90, 50, 110, 80])
    assert result["tracks"]["lost"] == 0
    assert result["peak"] is None
    with pytest.raises(ValueError, match="Box outside"):
        track(frames, [-1, 1, 4, 7])


def test_late_event_costs_a_miss_and_extra_but_is_not_an_alarm_on_a_negative():
    rows = [dict(label="onset", frame=120), dict(label="none", frame=None)]
    stats, _ = evaluate(rows, [133, None], 50)
    assert (stats["fp"], stats["fn"], stats["alarms"]) == (1, 1, 0)
    assert evaluate(rows, [132, 134], 50)[0]["alarms"] == 1
    with pytest.raises(ValueError):
        evaluate([dict(label="unclear", frame=None)], [None], 50)


def test_held_out_peaks_cannot_calibrate_and_lost_positives_remain_misses():
    def row(i, label, height):
        features = {
            m: dict(
                peak=1 if height else None,
                scores=[0, height],
                seconds=0.01,
                tracks=dict(lost=None if height else 0),
            )
            for m in METHODS
        }
        return dict(
            episode=i,
            split="dev" if i < 2 else "eval",
            label=label,
            frame=111 if label == "onset" else None,
            features=features,
        )

    rows = [
        row(0, "none", 1),
        row(1, "onset", 4),
        row(2, "none", 2),
        row(3, "onset", 0),
        row(4, "unclear", 1000),
        row(5, "onset", 7),
    ]
    key = dict(fps=50, start=110)
    with pytest.raises(ValueError, match="development"):
        calibrate(rows, "shared", key)
    result = report(rows, key)
    assert result["calibration"]["shared"][0]["threshold"] == 4
    assert result["unclear"] == [4]
    stats = result["metrics"]["shared"]
    assert (stats["n"], stats["losses"], stats["fn"], stats["tp"]) == (3, 1, 1, 1)
    assert not result["advance"]
    with pytest.raises(ValueError, match="disjoint"):
        report(rows + [rows[0]], key)


def test_sensitivity_never_replaces_primary_predictions():
    from bench.segmentation.object_pilot import sensitivity

    key = dict(fps=50, start=110)
    rows = []
    for i, height in enumerate([1, 2, 4, 9, 2, 6]):
        positive = height >= 4
        features = {m: dict(peak=1, scores=[0, height], seconds=0.1, tracks=None) for m in METHODS}
        rows.append(
            dict(
                episode=i,
                split="dev" if i < 4 else "eval",
                frame=111 if positive else None,
                label="onset" if positive else "none",
                features=features,
            )
        )
    primary = report(rows, key)
    folds = sensitivity(rows, key)
    assert set(folds) == {"0", "1", "2", "3"}
    assert folds["2"]["shared"]["f1"] == 0
    assert primary["metrics"]["shared"]["f1"] == 1
    assert primary["clips"][-1]["predictions"]["shared"] == 111
