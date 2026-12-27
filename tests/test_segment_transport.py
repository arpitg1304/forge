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


def test_transport_native_windows_and_scale(monkeypatch):
    import numpy as np

    from bench.segmentation import transport_scores as study

    def fake_extract(rgb, *boxes, window):
        assert window == (2 if len(rgb) == 36 else 8)
        width = rgb.shape[2] if boxes else 160
        fps = 15 if len(rgb) == 36 else 50
        return dict(scores=[window * width / fps])

    monkeypatch.setattr(study, "extract", fake_extract)
    for n, w, fps in [(36, 320, 15), (120, 640, 50)]:
        for boxes in [(), ([0, 0, 10, 10],)]:
            assert study.measure(np.empty((n, 1, w)), fps, *boxes)["scores"] == pytest.approx([1.0])


def test_transport_loss_never_counts_as_a_successful_pair():
    from bench.segmentation.transport_scores import summarize_split

    def target(label, lost):
        f = dict(scores=[0, 1], peak=1, tracks={"lost": lost})
        return dict(
            episode=3,
            split="eval",
            fps=15,
            label=label,
            frame=1 if label == "onset" else None,
            features={"shared": f},
            kind="paired_neighbor" if label == "none" else "rigid",
        )

    settings = dict(trials={"shared": [{"threshold": 0.5}]})
    rows = [target("onset", None), target("none", 0)]
    stats, clusters = summarize_split(rows, "shared", settings)
    assert len(clusters) == 1
    assert (stats["tp"], stats["alarms"], stats["lost_negatives"], stats["paired_success"]) == (
        1,
        0,
        1,
        0,
    )
    rows[1]["features"]["shared"].update(peak=None, tracks={"lost": None})
    assert summarize_split(rows, "shared", settings)[0]["paired_success"] == 1
    rows[0] = target("onset", 10)
    stats, _ = summarize_split(rows, "shared", settings)
    assert (stats["fn"], stats["lost_positives"], stats["paired_success"]) == (1, 1, 0)


def test_transport_fits_only_development_and_converts_clock():
    from bench.segmentation.transport_scores import fit, predict

    with pytest.raises(ValueError, match="development"):
        fit([dict(split="eval")])
    assert predict({"fps": 50}, {"clock_seconds": 0.8}, "clock") == (40, None)
