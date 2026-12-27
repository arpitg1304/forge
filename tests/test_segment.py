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


def test_simultaneous_arms_and_repeated_transitions():
    trace = np.repeat([0.0, 0.6, 0.25, 0.6, 0.0], 20)
    signal = np.column_stack([trace, np.zeros_like(trace), trace])
    analyzer = SegmentAnalyzer(
        method="hybrid",
        gripper_dims=(0, -1),
        gripper_polarity=("open-high", "open-low"),
        label_phases=True,
        debounce=0.1,
    )
    result = analyzer.segment_episode_arrays("two arms", signal, fps=50)
    assert result.changepoints == [20, 40, 60, 80]
    assert [e.channels for e in result.events] == [[0], [2]] * 4
    assert [e.kind for e in result.events] == [
        "gripper_opening",
        "gripper_closing",
        "gripper_closing",
        "gripper_opening",
    ] * 2
    assert all(e.used_as_cut and e.confirmed_frame == e.frame + 5 for e in result.events)
    assert result.events[0].value == 0.6 and result.events[0].baseline == 0
    assert result.events[0].time_seconds == 0.4
    assert result.segments[1].label == "gripper_opening+gripper_closing"


def test_gripper_rejects_spikes_and_unconfirmed_tail():
    signal = np.random.default_rng(13).normal(0, 0.01, (120, 1))
    signal[[0, 16, 25, 75, 99], 0] += 1
    signal[60:, 0] += 0.4
    signal[-3:, 0] -= 0.6
    result = SegmentAnalyzer(method="gripper", gripper_dims=(0,)).segment_episode_arrays(
        "noisy", signal, fps=50
    )
    assert [(e.kind, e.frame) for e in result.events] == [("gripper_rising", 60)]
    assert result.events[0].baseline_frame < 60
    assert result.changepoints == [60]


@pytest.mark.parametrize("fps", [5, 15, 50])
def test_motion_events_use_seconds_and_exclude_grippers(fps):
    t = np.arange(4 * fps) / fps
    signal = np.column_stack([np.clip(t - 1, 0, 1), np.sin(t * 5)])
    result = SegmentAnalyzer(
        method="motion", gripper_dims=(1,), min_duration=0.25, motion_threshold=0.8, debounce=0.2
    ).segment_episode_arrays("pause", signal, timestamps=t + 30)
    assert result.changepoints == [fps, 2 * fps]
    assert [(e.kind, e.time_seconds) for e in result.events] == [
        ("motion_started", 1),
        ("pause_started", 2),
    ]
    assert result.events[0].value == pytest.approx(1)
    assert result.events[1].value == 0
    assert all(e.channels == [0] for e in result.events)


def test_hybrid_prioritizes_gripper_but_keeps_suppressed_evidence():
    signal = np.zeros((100, 2))
    signal[:, 0] = np.clip(np.arange(100) - 28, 0, 32)
    signal[30:, 1] = 0.5
    signal[39:, 1] = 0
    result = SegmentAnalyzer(
        method="hybrid", gripper_dims=(1,), min_duration=0.25
    ).segment_episode_arrays("close", signal, fps=50)
    assert result.changepoints == [30, 60]
    assert [(e.frame, e.used_as_cut) for e in result.events] == [
        (28, False),
        (30, True),
        (39, False),
        (60, True),
    ]


def test_events_require_clock_and_valid_dimensions():
    analyzer = SegmentAnalyzer(method="gripper", gripper_dims=(1,))
    x = np.zeros((40, 2))
    assert analyzer.segment_episode_arrays("no clock", x).error
    assert analyzer.segment_episode_arrays("wrong schema", x[:, :1], fps=20).error
    t = np.arange(40, dtype=float)
    t[20:] += 10
    assert "gap" in analyzer.segment_episode_arrays("gap", x, timestamps=t).error
    duplicate = SegmentAnalyzer(method="gripper", gripper_dims=(1, -1))
    assert "duplicate" in duplicate.segment_episode_arrays("alias", x, fps=10).error
    ep = episode()
    for frame in ep.frames():
        frame.joint_positions, frame.state = np.zeros(2), None
    assert "fallback" in analyzer.segment_episode(ep).error


@pytest.mark.parametrize(
    "args",
    [
        ["--method", "unknown"],
        ["--method", "gripper"],
        ["--method", "hybrid"],
        ["--method", "motion", "--signal", "action"],
        ["--gripper-dims", "1"],
        ["--method", "gripper", "--gripper-dims", "x"],
        ["--method", "gripper", "--gripper-dims", "0,1", "--gripper-polarity", "open-low"],
        ["--method", "gripper", "--gripper-dims", "1", "--gripper-polarity", "guess"],
        ["--motion-threshold", "nan"],
        ["--method", "motion", "--motion-window", "inf"],
        ["--method", "motion", "--motion-window", "-0.1"],
        ["--motion-window", "0.2"],
        ["--gripper-delta", "0"],
        ["--debounce", "-1"],
    ],
)
def test_cli_rejects_invalid_event_options(args, tmp_path):
    result = CliRunner().invoke(app, ["segment", str(tmp_path), "--json", *args])
    assert result.exit_code == 2 and json.loads(result.stdout)["error"]


def test_cli_event_export(tmp_path, monkeypatch):
    fake_reader(monkeypatch, [episode()])
    path = tmp_path / "events.json"
    result = CliRunner().invoke(
        app,
        [
            "segment",
            str(tmp_path),
            "--method",
            "gripper",
            "--gripper-dims",
            "0",
            "--gripper-polarity",
            "open-low",
            "--export",
            str(path),
            "--label",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    report = SegmentationReport.from_json(path)
    assert report.to_dict() == json.loads(result.stdout)["data"]
    assert report.summary["event_counts"] == {"gripper_closing": 1}
    assert report.per_episode[0].events[0].frame == 20
    assert report.per_episode[0].segments[1].label == "gripper_closing"


def test_cli_motion_window_round_trip(tmp_path, monkeypatch):
    fake_reader(monkeypatch, [episode()])
    args = ["segment", str(tmp_path), "--method", "motion", "--motion-window", "0.2", "--json"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    assert data["config"]["motion_window"] == 0.2
    events = data["per_episode"][0]["events"]
    assert [(e["frame"], e["confirmed_frame"]) for e in events] == [(18, 20), (21, 23)]
