"""Regression tests for segmentation, source coordinates, and viewer parity."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from typer.testing import CliRunner

from forge.cli import app
from forge.core.models import Episode, Frame
from forge.formats.registry import FormatRegistry
from forge.segment import SegmentAnalyzer, SegmentationReport
from forge.visualize.segments import segment_overlay
from forge.visualize.web_viewer import WebBackend

pytest.importorskip("ruptures")


def episode(name="step", count=40):
    return Episode(
        name,
        fps=10,
        _frames_cache=[
            Frame(
                index=i,
                state=np.array([float(i >= 20)]),
                timestamp=i / 10,
                gripper_state=1.0 if i < 10 else 0.0,
            )
            for i in range(count)
        ],
    )


def fake_reader(monkeypatch, episodes):
    reader = SimpleNamespace(
        read_episodes=lambda path: iter(episodes),
        inspect=lambda path: SimpleNamespace(inferred_fps=10),
    )
    monkeypatch.setattr(FormatRegistry, "get_reader", lambda name: {"fixture": reader}[name])
    monkeypatch.setattr(FormatRegistry, "detect_format", lambda path: "fixture")


@pytest.mark.parametrize("n", [1, 4, 5, 9, 10, 19])
def test_short_episode(n):
    result = SegmentAnalyzer(label_phases=True).segment_episode(episode(count=n))
    assert result.num_segments == 1
    seg = result.segments[0]
    assert (seg.start, seg.end, seg.duration_seconds) == (0, n, n / 10)
    assert seg.label == ("grasping" if n > 10 else "idle")


def test_empty_and_constant():
    analyzer = SegmentAnalyzer(cost_model="rbf", min_segment_length=1)
    empty = analyzer.segment_episode(episode(count=0))
    assert empty.error and not empty.segments
    assert analyzer.segment_episode_arrays("flat", np.zeros((100, 3))).num_segments == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("state", None),
        ("state", [np.nan]),
        ("state", [np.inf]),
        ("state", [1, 2]),
        ("timestamp", None),
        ("timestamp", 0.6),
        ("timestamp", 0.2),
        ("timestamp", np.inf),
        ("index", 8),
    ],
)
def test_bad_frame_never_shifts_the_timeline(field, value):
    ep = episode()
    setattr(ep.load_frames()[7], field, value)
    ep.load_frames()[7].joint_positions = np.array([2.0])
    result = SegmentAnalyzer().segment_episode(ep)
    assert result.num_frames == 40 and result.error
    assert not result.changepoints and not result.segments
    assert segment_overlay(ep) is None


def test_entire_episode_fallback_and_missing_gripper():
    ep = episode()
    for f in ep.frames():
        f.joint_positions, f.state = f.state, None
    ep.load_frames()[5].gripper_state = None
    result = SegmentAnalyzer(label_phases=True).segment_episode(ep)
    assert result.signal_name == "joint_positions"
    assert result.changepoints == [20]
    assert result.segments[0].label == "idle"


@pytest.mark.parametrize("fps", [5, 15, 50])
def test_minimum_seconds(fps):
    signal = np.repeat([0.0, 1.0, 0.0], fps)[:, None]
    old = signal.copy()
    analyzer = SegmentAnalyzer(min_duration=0.8, penalty="1")
    result = analyzer.segment_episode_arrays("step", signal, fps=fps)
    assert result.changepoints == [fps, fps * 2]
    assert [s.duration_seconds for s in result.segments] == [1, 1, 1]
    assert np.array_equal(old, signal)
    assert analyzer.segment_episode_arrays("no clock", signal).error
    longer = SegmentAnalyzer(min_duration=1.6).segment_episode_arrays("long", signal, fps=fps)
    assert longer.num_segments == 1


def test_irregular_timestamps_override_nominal_rate():
    times = np.r_[np.arange(20) * 0.01, np.arange(20) * 0.1 + 0.2] + 10
    signal = np.repeat([0.0, 1.0], 20)[:, None]
    result = SegmentAnalyzer().segment_episode_arrays("step", signal, fps=5, timestamps=times)
    assert result.segments[0].duration_seconds == 0.2
    result = SegmentAnalyzer(min_duration=0.5).segment_episode_arrays(
        "step", signal, timestamps=times
    )
    assert result.num_segments == 1


@pytest.mark.parametrize(
    "args",
    [
        ["--signal", "typo"],
        ["--cost-model", "bad"],
        ["--penalty", "nan"],
        ["--penalty", "-2"],
        ["--min-segment-length", "0"],
        ["--min-duration", "inf"],
        ["--min-duration", "1", "--min-segment-length", "5"],
        ["--sample", "-1"],
        ["--format", "typo"],
    ],
)
def test_bad_options(args, tmp_path):
    result = CliRunner().invoke(app, ["segment", str(tmp_path), "--json", *args])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stdout)["error"]


def test_partial_report_and_explicit_format(tmp_path, monkeypatch):
    broken = episode("missing")
    broken.load_frames()[7].state = None
    fake_reader(monkeypatch, [episode(), broken])
    monkeypatch.setattr(FormatRegistry, "detect_format", lambda path: pytest.fail("autodetected"))
    path = tmp_path / "report.json"
    result = CliRunner().invoke(
        app, ["segment", str(tmp_path), "--format", "fixture", "--export", str(path), "--json"]
    )
    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and payload["error"]
    report = SegmentationReport.from_json(path)
    assert payload["data"] == report.to_dict()
    assert report.num_episodes == 2
    assert report.summary["skipped"] == report.summary["segmented"] == 1
    assert report.summary["mean_segments"] == 2
    assert "frame 7" in report.per_episode[1].error


def test_cli_api_and_viewer_parity(tmp_path, monkeypatch):
    ep = episode()
    fake_reader(monkeypatch, [ep])
    result = CliRunner().invoke(app, ["segment", str(tmp_path), "--label", "--json"])
    assert result.exit_code == 0, result.output
    cli = json.loads(result.stdout)["data"]["per_episode"][0]
    api = SegmentAnalyzer(label_phases=True).segment_episode(ep)
    assert cli == api.to_dict()
    assert cli["changepoints"] == [20]
    assert cli["segments"][0]["label"] == "grasping"
    web = WebBackend(tmp_path, segment=True).get_segmentation(0)
    assert web == segment_overlay(ep)
    assert [(s["start"], s["end"], s["label"]) for s in web] == [
        (seg.start, seg.end, seg.label) for seg in api.segments
    ]


def test_sample_does_not_pull_the_next_episode(tmp_path, monkeypatch):
    def source():
        yield episode()
        pytest.fail("Fetched beyond --sample")

    fake_reader(monkeypatch, source())
    report = SegmentAnalyzer().segment_dataset(tmp_path, sample=1)
    assert report.num_episodes == 1


def test_web_keeps_video_with_ragged_state(tmp_path, monkeypatch):
    ep = episode()
    ep.load_frames()[3].state = np.ones(2)
    fake_reader(monkeypatch, [ep])
    web = WebBackend(tmp_path, segment=True)
    assert web.get_segmentation(0) is None
    assert web.get_episode_length(0) == 40
    assert web.get_episode_states(0) is None


def test_previous_rbf_and_old_report_support():
    result = SegmentAnalyzer(cost_model="rbf").segment_episode(episode())
    assert result.changepoints == [20]
    data = result.to_dict()
    data.pop("error")
    old = SegmentationReport.from_dict({"dataset_path": "archive", "per_episode": [data]})
    assert old.per_episode == [result]


def test_all_skipped(tmp_path, monkeypatch):
    fake_reader(monkeypatch, [episode()])
    result = CliRunner().invoke(app, ["segment", str(tmp_path), "--signal", "action", "--json"])
    assert result.exit_code == 1
    report = json.loads(result.stdout)["data"]
    assert report["summary"] == {"segmented": 0, "skipped": 1}
    assert report["per_episode"][0]["error"]


def test_min_duration_cli(tmp_path, monkeypatch):
    fake_reader(monkeypatch, [episode()])
    result = CliRunner().invoke(app, ["segment", str(tmp_path), "--min-duration", "2.5", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.stdout)["data"]
    assert data["per_episode"][0]["num_segments"] == 1
    assert data["config"]["min_duration"] == 2.5


def test_rerun_logs_at_segment_starts_with_episode_offset():
    from forge.visualize.rerun_backend import log_episode

    events = []

    class Recorder:
        TextLog = str
        Scalars = float

        def set_time(self, timeline, sequence):
            assert timeline == "frame"
            self.frame = sequence

        def log(self, path, value):
            if path == "segments":
                events.append((self.frame, value))

    ep = episode()
    overlay = segment_overlay(ep)
    assert log_episode(Recorder(), ep, segments=overlay, frame_offset=100) == 40
    assert events == [(100, "grasping"), (120, overlay[1]["label"])]
