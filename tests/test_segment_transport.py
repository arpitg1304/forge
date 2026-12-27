"""Contract tests for the diverse transport set, with no Hub dependencies."""

import json
from collections import Counter

import pytest

from bench.segmentation.transport import KEY, location, validate


@pytest.fixture
def key():
    return json.loads(KEY.read_text())


def test_transport_coverage(key):
    validate(key)
    clips = key["clips"]
    assert Counter(c["split"] for c in clips) == {"dev": 16, "eval": 32, "transfer": 8}
    assert all(c["episode"] >= 20 for c in clips if c["dataset"] == "droid_100")
    assert sum(len(c["targets"]) == 2 for c in clips) == 16
    assert Counter(t["label"] for c in clips for t in c["targets"]) == {
        "onset": 25,
        "none": 37,
        "unclear": 10,
    }
    for split in ("dev", "eval", "transfer"):
        labels = {t["label"] for c in clips if c["split"] == split for t in c["targets"]}
        assert labels >= {"onset", "none"}


def test_no_repeat_or_scene_leakage(key):
    key["clips"].append(key["clips"][0])
    with pytest.raises(ValueError, match="Repeated"):
        validate(key)
    key["clips"].pop()
    next(c for c in key["clips"] if c["episode"] == 91)["split"] = "dev"
    with pytest.raises(ValueError, match="scene"):
        validate(key)


def test_label_and_box_guards(key):
    clip = key["clips"][0]
    target = next(t for t in clip["targets"] if t["label"] == "onset")
    target["frame"] = clip["stop"]
    with pytest.raises(ValueError, match="episode frame"):
        validate(key)
    target["frame"] = clip["start"]
    target["box"][0] = -1
    with pytest.raises(ValueError, match="Box outside"):
        validate(key)


def test_paired_controls_cannot_duplicate_the_target(key):
    a, b = key["clips"][0]["targets"]
    b["box"] = a["box"]
    with pytest.raises(ValueError, match="paired"):
        validate(key)


def test_video_offset_is_local_to_the_file(key):
    src = key["sources"]["aloha_mobile_shrimp"]
    clip = key["clips"][-1]
    camera = clip["camera"]
    fields = dict(file_index=1, chunk_index=0, from_timestamp=150.000001, to_timestamp=225.000001)
    meta = {f"videos/{camera}/{k}": v for k, v in fields.items()}
    meta["length"] = 3750
    path, j = location(src, meta, clip, camera)
    assert path.endswith("file-001.mp4") and j == 7500 + clip["start"]
    meta[f"videos/{camera}/from_timestamp"] += 0.01
    with pytest.raises(ValueError, match="clock"):
        location(src, meta, clip, camera)
