"""Video-only segmentation tests use small synthetic camera images, no weights."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from forge.cli import app
from forge.core.models import Episode, Frame, LazyImage
from forge.embed import available_models
from forge.formats.registry import FormatRegistry
from forge.segment import SegmentAnalyzer, SegmentationReport, video


def camera_episode(n=40, fps=10, timestamps=True):
    def image(i):
        return np.full((16, 16, 3), 40 + 120 * (i >= 10), dtype=np.uint8)

    frames = [
        Frame(
            i,
            timestamp=(10 + i / fps if timestamps else None),
            images={"wrist": LazyImage(lambda i=i: image(i), 16, 16)},
        )
        for i in range(n)
    ]
    return Episode("cam", _frames_cache=frames, fps=fps)


def analyzer(**kwargs):
    return SegmentAnalyzer(method="video", camera="wrist", min_duration=0.2, **kwargs)


def test_peak_is_on_original_clock_without_proprioception():
    ep = camera_episode()
    ep._frames_cache[0].get_image("wrist")
    result = analyzer(label_phases=True).segment_episode(ep)
    assert not result.error
    assert result.changepoints == [9]
    assert [(s.start, s.end, s.label) for s in result.segments] == [
        (0, 9, "start"),
        (9, 40, "visual_change"),
    ]
    assert result.video["sample_frames"] == list(range(0, 40, 2))
    assert result.video["pair_scores"][4] == pytest.approx(120)
    e = result.events[0]
    assert (e.frame, e.confirmed_frame, e.used_as_cut) == (9, 12, True)
    assert e.time_seconds == pytest.approx(0.9)
    assert [f.index for f in ep.frames() if f.images["wrist"].is_loaded] == [0]


def test_timestamps_and_unsampled_frames():
    ep = camera_episode(timestamps=False)
    ep._frames_cache[3].images.clear()
    assert analyzer().segment_episode(ep).changepoints == [9]
    ep.fps = None
    assert "timestamps" in analyzer().segment_episode(ep).error
    t = np.array([0, 0.1, 0.21, 0.38, 0.45, 0.59, 0.6, 0.7])
    assert video.sample_indices(t, 5).tolist() == [0, 2, 4, 6]
    assert video.sample_indices(t, 1000).tolist() == list(range(len(t)))


@pytest.mark.parametrize(
    "fault", ["missing", "black", "decode", "nan", "resolution", "clock", "index", "gap"]
)
def test_corrupt_evidence_never_becomes_a_boundary(fault):
    ep = camera_episode()
    f = ep._frames_cache[10]
    if fault == "missing":
        f.images.clear()
    if fault == "black":
        f.images["wrist"].loader = lambda: np.zeros((16, 16, 3), dtype=np.uint8)
    if fault == "decode":
        f.images["wrist"].loader = lambda: 1 / 0
    if fault == "nan":
        f.images["wrist"].loader = lambda: np.full((16, 16), np.nan)
    if fault == "resolution":
        f.images["wrist"].loader = lambda: np.zeros((20, 16, 3), dtype=np.uint8)
    if fault == "clock":
        f.timestamp = None
    if fault == "index":
        f.index += 1
    if fault == "gap":
        for frame in ep._frames_cache[10:]:
            frame.timestamp += 5
    result = analyzer().segment_episode(ep)
    assert result.error and not result.events and not result.segments


def test_transition_confirmation_and_debounce():
    times = np.arange(32) / 20
    scores = np.array([0, 0, 2, 2, 0, 0, 2])
    events = video.video_events(scores, np.arange(0, 32, 4), times, "transitions", 1, 0.3)
    assert [(e.kind, e.frame, e.confirmed_frame) for e in events] == [
        ("visual_motion", 8, 16),
        ("visual_pause", 16, 24),
    ]
    assert not video.video_events(scores, np.arange(0, 32, 4), times, "transitions", 1, 0.5)


def test_encoder_batched_across_pairs_and_reused(monkeypatch):
    calls = []

    def encode(images):
        calls.append(len(images))
        return np.array([[1, 0] if im.mean() < 100 else [0, 1] for im in images])

    loaded = []

    def fake(name):
        loaded.append(name)
        return SimpleNamespace(embed_images=encode, model_id="test@frozen")

    monkeypatch.setattr(video, "load_encoder", fake)
    model = analyzer(video_feature="dinov2-base", video_hz=10)
    for _ in range(2):
        ep = camera_episode()
        for f in ep._frames_cache[10:16]:
            f.images["wrist"].loader = lambda: np.full((16, 16, 3), 40, dtype=np.uint8)
        res = model.segment_episode(ep)
        assert res.video["model_id"] == "test@frozen"
        assert res.video["pair_scores"][15] == 1 and sum(res.video["pair_scores"]) == 1
        assert res.events[0].confirmed_frame == 17
    assert calls == [16, 16, 8] * 2 and loaded == ["dinov2-base"]
    assert set(video.ENCODERS) <= set(available_models())
    with pytest.raises(ValueError, match="unit vector"):
        video.cosine_change([[0, 0], [1, 0]])


@pytest.mark.parametrize("feature", video.CLASSICAL)
def test_static_frames_produce_no_events(feature):
    if feature != "difference":
        pytest.importorskip("cv2")
    ep = camera_episode(n=10)
    result = analyzer(video_feature=feature).segment_episode(ep)
    assert not result.error and result.num_segments == 1 and not result.events


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "video"},
        {"method": "video", "camera": "cam", "signal": "action"},
        {"method": "motion", "camera": "cam"},
        {"method": "video", "camera": "cam", "video_hz": 0},
        {"method": "video", "camera": "cam", "video_rule": "bad"},
        {"method": "video", "camera": "cam", "video_feature": "bad"},
        {"method": "video", "camera": "cam", "video_threshold": np.nan},
    ],
)
def test_invalid_video_options(kwargs):
    with pytest.raises(ValueError):
        SegmentAnalyzer(**kwargs)


def test_cli_video_export(tmp_path, monkeypatch):
    reader = SimpleNamespace(read_episodes=lambda path: iter([camera_episode()]))
    monkeypatch.setattr(FormatRegistry, "get_reader", lambda name: reader)
    monkeypatch.setattr(FormatRegistry, "detect_format", lambda path: "fixture")
    out = tmp_path / "video.json"
    args = ["segment", str(tmp_path), "--method", "video", "--json"]
    assert CliRunner().invoke(app, args).exit_code == 2
    result = CliRunner().invoke(
        app,
        args
        + [
            "--camera",
            "wrist",
            "--video-feature",
            "difference",
            "--video-hz",
            "5",
            "--min-duration",
            "0.2",
            "--export",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    report = SegmentationReport.from_json(out)
    assert report.to_dict() == json.loads(result.stdout)["data"]
    assert report.per_episode[0].changepoints == [9]
    assert "signal" not in report.config
    assert SegmentAnalyzer(**report.config).segment_episode(camera_episode()).changepoints == [9]
    result = CliRunner().invoke(app, args + ["--camera", "absent"])
    assert result.exit_code == 1
    assert "Missing camera" in json.loads(result.stdout)["data"]["per_episode"][0]["error"]


def test_no_weights_loaded_for_missing_camera(monkeypatch):
    monkeypatch.setattr(video, "load_encoder", lambda name: pytest.fail("unexpected load"))
    result = SegmentAnalyzer(
        method="video", camera="missing", video_feature="dinov2-base"
    ).segment_episode(camera_episode())
    assert "Missing camera" in result.error


def test_video_benchmark_pairs_and_calibration_guards():
    pytest.importorskip("pyarrow")
    pytest.importorskip("PIL")
    from bench.segmentation.video_review import paired
    from bench.segmentation.video_scores import calibrate, counts, predict_group

    rows = [{"id": 1, "truth": [0.8]}, {"id": 1, "truth": [0.8]}, {"id": 2, "truth": [0.8]}]
    c, errors = counts(rows, [[0.8, 1.4], [], [0.9]], 0.25)
    assert c.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert errors == pytest.approx([0, 0.1])
    assert paired([0.2, 0.6], [0.6, 0.6]) == [(0.2, None), (0.6, 0.6), (None, 0.6)]
    with pytest.raises(ValueError, match="overlap"):
        predict_group(rows[:1], rows[1:])
    with pytest.raises(ValueError, match="Only calibration"):
        calibrate([{"calibration": False}])


@pytest.mark.parametrize("fps", [15, 30, 50])
def test_long_float32_recordings_do_not_skip_exact_ticks(fps):
    times = (np.arange(200 * fps) / fps).astype(np.float32).astype(float)
    np.testing.assert_array_equal(
        video.sample_indices(times, 5), np.arange(0, len(times), fps // 5)
    )
    times[fps * 100] -= 0.004
    assert video.sample_indices(times, 5)[500] == fps * 100 + 1


def test_visual_events_filtered_in_source_seconds():
    result = SegmentAnalyzer(method="video", camera="wrist", min_duration=1.1).segment_episode(
        camera_episode()
    )
    assert result.changepoints == []
    assert result.events[0].frame == 9 and not result.events[0].used_as_cut
    assert result.segments[0].duration_seconds == 4


def test_luma_and_flow_match_quality_metrics():
    pytest.importorskip("cv2")
    from forge.quality.video import VideoQualityAnalyzer, VideoQualityConfig

    rng = np.random.default_rng(24)
    img = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    frames = []
    for i in range(10):
        frames.append(
            Frame(
                i,
                timestamp=i / 10,
                images={
                    "wrist": LazyImage(lambda offset=i // 2: np.roll(img, offset, axis=1), 64, 96)
                },
            )
        )
    ep = Episode("moving", fps=10, _frames_cache=frames)
    config = VideoQualityConfig(level="motion", motion_downscale=160, downscale=160)
    quality = VideoQualityAnalyzer(config).analyze_episode(ep)
    result = analyzer(video_feature="flow", video_hz=10).segment_episode(ep)
    assert np.mean(result.video["pair_scores"]) == pytest.approx(
        quality.per_camera["wrist"].mean_motion
    )
    diff = analyzer(video_feature="difference", video_hz=10).segment_episode(ep)
    frozen = np.asarray(diff.video["pair_scores"]) < config.frozen_mae
    assert np.mean(frozen) == pytest.approx(quality.per_camera["wrist"].frozen_fraction)
