"""Paired numeric controls and faults. No downloads or video decoders."""

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from forge.cli import app
from forge.formats.hdf5.reader import HDF5Reader
from forge.quality import QualityAnalyzer
from forge.validation import validate, validate_arrays

SPEC = {
    "fps": 20,
    "position_limits": [[-1, 1], [0, 0.1]],
    "max_speed": [2, 0.5],
    "max_effort": [10, 5],
}


def recording():
    t = np.arange(60) / 20
    state = np.column_stack([np.minimum(t, 1), np.full(len(t), 0.1)]).astype("float32")
    return dict(
        states=state,
        actions=np.zeros_like(state),
        timestamps=t,
        efforts=np.tile([10.0, -5.0], (len(t), 1)),
    )


@pytest.mark.parametrize(
    "field,value,channel,code",
    [
        ("states", 1.001, 0, "position_limit"),
        ("states", -1.001, 0, "position_limit"),
        ("states", 20, 0, "position_limit"),
        ("states", -20, 0, "position_limit"),
        ("states", 0.3, 1, "position_limit"),
        ("states", 0.6001, 0, "speed_limit"),
        ("states", -0.5, 0, "speed_limit"),
        ("states", 0.074, 1, "speed_limit"),
        ("efforts", -10.01, 0, "effort_limit"),
        ("efforts", 40, 1, "effort_limit"),
        ("states", np.inf, 1, "infinite_value"),
        ("actions", np.nan, 0, "missing_value"),
        ("efforts", -np.inf, 1, "infinite_value"),
    ],
)
def test_measured_limits_and_nonfinite_samples(field, value, channel, code):
    data = recording()
    assert validate_arrays(**data, spec=SPEC)["valid"]
    data[field][11, channel] = value
    result = validate_arrays(**data, spec=SPEC)
    error = next(item for item in result["examples"] if item["code"] == code)
    assert (error["frame"], error["channel"]) == (11, channel)
    json.dumps(result, allow_nan=False)


def test_measurements_are_independent_of_commands_and_stored_velocity_is_checked():
    data = recording()
    data["actions"][:] = 500
    data["velocities"] = np.ones((60, 2)) * [2, 0.5]
    assert validate_arrays(**data, spec=SPEC)["valid"]
    data["velocities"][8, 0] = -2.01
    result = validate_arrays(**data, spec=SPEC)
    assert result["errors"] == {"speed_limit": 1}
    assert result["examples"][0]["field"] == "velocity"


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_timestamp",
        "reversed_timestamp",
        "timestamp_gap",
        "sample_rate_mismatch",
        "frame_index_mismatch",
    ],
)
def test_stored_order_and_rate(fault):
    data = recording()
    data["frame_indices"] = np.arange(60)
    t = data["timestamps"]
    t += np.sin(np.arange(len(t))) * 0.0002
    assert validate_arrays(**data, spec=SPEC)["valid"]
    if fault == "duplicate_timestamp":
        t[15] = t[14]
    elif fault == "reversed_timestamp":
        t[15] = t[14] - 0.02
    elif fault == "timestamp_gap":
        t[15:] += 0.05
    elif fault == "sample_rate_mismatch":
        t *= 1.04
    else:
        data["frame_indices"][15] = 13
    assert fault in validate_arrays(**data, spec=SPEC)["errors"]


def test_derivative_does_not_cross_gap():
    data = recording()
    data["timestamps"][30:] += 1
    data["states"][30:, 0] = -1
    assert validate_arrays(**data, spec=SPEC)["errors"] == {"timestamp_gap": 1}


@pytest.mark.parametrize(
    "spec",
    [
        {"fps": 0},
        {"fps": True},
        {"max_speed": [float("nan")]},
        {"position_limits": [[0, 0]]},
        {"max_effort": [-1]},
        {"typo": []},
        {"max_speed": [1], "position_limits": [[0, 1], [0, 1]]},
    ],
)
def test_bad_specs(spec):
    with pytest.raises(ValueError):
        validate_arrays(**recording(), spec=spec)


def test_requested_checks_cannot_pass_silently():
    result = validate_arrays(
        states=np.zeros((20, 1)), spec={k: v for k, v in SPEC.items() if k != "fps"}
    )
    assert set(result["errors"]) == {
        "speed_unavailable",
        "missing_required_signal",
        "limit_count_mismatch",
    }


def test_diagnostic_and_review_roles_survive_roundtrip():
    data = recording()
    eq = QualityAnalyzer(
        fps=20, action_semantics="position", tracking_pairs=((0, 0),)
    ).analyze_episode_arrays("hold", data["actions"], data["states"], data["timestamps"])
    roles = eq.to_dict()["finding_roles"]
    assert roles["dead_actions"] == roles["held_command"] == "diagnostic"
    assert roles["tracking_stall_candidate"] == "review"
    assert type(eq).from_dict(eq.to_dict()).finding_roles == roles
    data["states"][3] = np.nan
    eq = QualityAnalyzer().analyze_episode_arrays("broken", states=data["states"])
    assert eq.finding_roles["nan_in_states"] == "integrity"


@pytest.mark.parametrize("time_key", ["timestamps", "timestamp", "observations/timestamps"])
def test_aloha_uses_stored_time_in_quality_and_validation(tmp_path, time_key):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "demo.hdf5"
    data = recording()
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = 20
        f["observations/qpos"] = data["states"]
        f["observations/effort"] = data["efforts"]
        f["action"] = data["actions"]
        f[time_key] = data["timestamps"][:, None]
    assert validate(path, SPEC)["valid"]
    with h5py.File(path, "r+") as f:
        f[time_key][12:] = f[time_key][11:-1]
    ep = next(HDF5Reader().read_episodes(path))
    assert ep.fps == 20
    assert "duplicate_timestamps" in QualityAnalyzer().analyze_episode(ep).flags
    assert validate(tmp_path, SPEC)["errors"] == {"duplicate_timestamp": 1}


def write_dataset(path, version=3):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    (path / "meta/episodes").mkdir(parents=True)
    (path / "data").mkdir()
    info = {
        "fps": 20,
        "total_frames": 60,
        "total_episodes": 1,
        "robot_type": "arm",
        "features": {
            "observation.state": {"shape": [2], "names": {"motors": ["a", "b"]}},
            "action": {"shape": [2]},
        },
    }
    (path / "meta/info.json").write_text(json.dumps(info))
    entry = {"episode_index": 0, "length": 60}
    if version == 3:
        pq.write_table(pa.Table.from_pylist([entry]), path / "meta/episodes/file.parquet")
    else:
        (path / "meta/episodes.jsonl").write_text(json.dumps(entry))
    data = recording()
    rows = pa.table(
        {
            "episode_index": [0] * 60,
            "frame_index": np.arange(60),
            "timestamp": data["timestamps"],
            "observation.state": data["states"].tolist(),
            "observation.effort": data["efforts"].tolist(),
            "action": data["actions"].tolist(),
        }
    )
    pq.write_table(rows.slice(0, 30), path / "data/0.parquet")
    pq.write_table(rows.slice(30), path / "data/1.parquet")
    return rows


@pytest.mark.parametrize("version", [2, 3])
def test_cli_and_manifest_checks(tmp_path, version):
    write_dataset(tmp_path, version)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({**SPEC, "robot_type": "arm", "state_names": ["a", "b"]}))
    args = ["validate", str(tmp_path), "--spec", str(spec), "--json"]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["data"]["frames"] == 60
    (tmp_path / "data/1.parquet").unlink()
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert set(json.loads(result.stdout)["data"]["errors"]) == {
        "total_frames_mismatch",
        "episode_length_mismatch",
    }
    (tmp_path / "data/0.parquet").write_bytes(b"PAR1")
    errors = validate(tmp_path)["errors"]
    assert {"unreadable_parquet", "missing_episode", "total_episodes_mismatch"} <= errors.keys()
    spec.write_text('{"fps": -1}')
    result = runner.invoke(app, args)
    assert result.exit_code == 2 and not json.loads(result.stdout)["ok"]


@pytest.mark.parametrize(
    "fault", ["missing_value", "ragged_vector", "channel_count_mismatch", "missing_column"]
)
def test_bad_vectors(tmp_path, fault):
    rows = write_dataset(tmp_path)
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = rows.slice(0, 30)
    key = "observation.state"
    states = rows[key].to_pylist()
    if fault == "missing_column":
        rows = rows.drop([key])
    else:
        if fault == "channel_count_mismatch":
            meta = tmp_path / "meta/info.json"
            info = json.loads(meta.read_text())
            info["features"][key]["shape"] = [3]
            meta.write_text(json.dumps(info))
        else:
            states[2] = None if fault == "missing_value" else [1.0]
        rows = rows.set_column(rows.column_names.index(key), key, pa.array(states))
    pq.write_table(rows, tmp_path / "data/0.parquet")
    assert fault in validate(tmp_path)["errors"]


def test_wobbling_clock_and_sustained_drift_are_distinct():
    rng = np.random.default_rng(42)
    for _ in range(100):
        t = (np.arange(50) + rng.uniform(-0.1, 0.1, 50)) / 30
        args = {"states": np.zeros((50, 2)), "spec": {"fps": 30}}
        assert validate_arrays(**args, timestamps=t)["valid"]
        assert validate_arrays(**args, timestamps=t * 1.04)["errors"] == {"sample_rate_mismatch": 1}


def test_readable_metadata_can_disagree_with_recordings(tmp_path):
    write_dataset(tmp_path)
    spec = {"fps": 22, "state_names": ["b", "a"], "robot_type": "other"}
    errors = validate(tmp_path, spec)["errors"]
    assert errors == {
        "declared_fps_mismatch": 1,
        "robot_type_mismatch": 1,
        "state_names_mismatch": 1,
        "sample_rate_mismatch": 1,
    }


def test_truncated_hdf5_and_different_field_lengths(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "ok.h5", "w") as f:
        f["qpos"] = np.ones((10, 2))
        f["action"] = np.ones((9, 2))
    (tmp_path / "broken.hdf5").write_bytes(b"\x89HDF\r\n")
    result = validate(tmp_path)
    assert result["errors"] == {"row_count_mismatch": 1, "unreadable_hdf5": 1}


def test_float32_rounding_at_speed_limit():
    t = np.arange(3000) / 50
    states = (t * 0.1).astype("float32")[:, None]
    args = dict(states=states, timestamps=t.astype("float32"), spec={"max_speed": [0.1]})
    assert validate_arrays(**args)["valid"]
    states[2500] += 0.00002
    assert validate_arrays(**args)["examples"][0]["frame"] == 2500


def sensor_trace():
    t = np.arange(100, dtype=float) / 20
    return np.column_stack([1 + t, 4 - t, np.zeros_like(t)])


@pytest.mark.parametrize("code", ["zero_dropout", "zero_tail", "state_freeze", "replayed_state"])
def test_sensor_discontinuity_evidence(code):
    q = sensor_trace()
    assert validate_arrays(states=q)["valid"]
    if code == "zero_dropout":
        q[40, 0] = 0
    elif code == "zero_tail":
        q[40:, 0] = 0
    elif code == "state_freeze":
        q[40:60, 0] = q[39, 0]
    else:
        q[40:60] = q[5:25]
    r = validate_arrays(states=q, spec={"fps": 20})
    assert r["errors"] == {code: 1}
    example = r["examples"][0]
    assert example["frame"] == 40
    if code == "replayed_state":
        assert example["source_frame"] == 5 and example["count"] == 20
    else:
        assert example["channel"] == 0
    if code == "state_freeze":
        assert example["recovery_frame"] == 60 and example["count"] == 20
    json.dumps(r, allow_nan=False)


def test_stale_all_channels_and_legitimate_pause_differ_on_recovery():
    q = sensor_trace()
    pause = np.insert(q, [40] * 20, q[39], axis=0)
    assert validate_arrays(states=pause)["valid"]
    q[40:60] = q[39]
    assert validate_arrays(states=q)["errors"] == {"state_freeze": 2}


@pytest.mark.parametrize("half_turn", [np.pi, 180.0])
def test_wrap_after_a_hold_is_ambiguous_but_explicit_limits_still_apply(half_turn):
    q = np.linspace(0.9, 1.1, 101) * half_turn
    q[51:] -= 2 * half_turn
    q = np.insert(q, [51] * 15, q[50])[:, None]
    assert validate_arrays(states=q)["valid"]
    assert validate_arrays(states=q, spec={"fps": 20, "max_speed": [half_turn]})["errors"] == {
        "speed_limit": 1
    }


def test_constant_tail_and_zero_recording_are_informational():
    q = sensor_trace()
    q[50:, 0] = q[49, 0]
    result = validate_arrays(states=q)
    assert result["valid"] and result["info"] == {"constant_tail": 1}
    assert result["info_examples"][0]["frame"] == 50
    q[:] = 0
    result = validate_arrays(states=q)
    assert result["valid"] and result["info"] == {"zero_recording": 1}


def test_normal_cycles_holds_and_digital_channels_are_not_replays_or_dropouts():
    cycle = np.tile(np.arange(20), 10)
    q = np.column_stack([cycle, np.arange(200) % 2, np.zeros(200)])
    assert validate_arrays(states=q)["valid"]
    q[60:] = q[59]
    assert validate_arrays(states=q)["valid"]


def test_time_gap_does_not_create_sensor_recovery():
    q = sensor_trace()
    q[40:60] = q[39]
    t = np.arange(len(q)) / 20
    t[60:] += 1
    assert validate_arrays(states=q, timestamps=t)["errors"] == {"timestamp_gap": 1}


def test_repeated_vectors_do_not_imply_an_entire_recording_is_duplicated(tmp_path):
    h5py = pytest.importorskip("h5py")
    q = sensor_trace()
    for i in range(3):
        with h5py.File(tmp_path / f"episode_{i}.h5", "w") as f:
            f["qpos"] = q
            f["action"] = q if i < 2 else -q
            f["timestamp"] = np.arange(len(q)) / 20 + i
    result = validate(tmp_path)
    assert result["valid"] and result["info"] == {"duplicate_trajectory": 1, "constant_channel": 1}
    constant = next(e for e in result["info_examples"] if e["code"] == "constant_channel")
    assert constant["channel"] == 2 and constant["episodes"] == 3
    example = result["info_examples"][0]
    assert example["source_episode"] == "episode_0.h5" and example["episode"] == "episode_1.h5"
    strict = validate(tmp_path, {"require_unique_episodes": True})
    assert strict["errors"] == {"duplicate_trajectory": 1}
    assert strict["examples"][0] == example
    assert strict["coverage"]["trajectory"] == 3
    with pytest.raises(ValueError, match="dataset"):
        validate_arrays(states=q, spec={"require_unique_episodes": True})
    with pytest.raises(ValueError, match="boolean"):
        validate(tmp_path, {"require_unique_episodes": "false"})


def test_cli_info_is_separate_from_validation_errors(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "sample.h5"
    with h5py.File(path, "w") as f:
        f["qpos"] = np.zeros((20, 2))
        f["action"] = np.zeros((20, 2))
    result = CliRunner().invoke(app, ["validate", str(path), "--json"])
    envelope = json.loads(result.stdout)
    assert result.exit_code == 0 and envelope["ok"]
    assert envelope["data"]["info"] == {"zero_recording": 1}
    assert envelope["data"]["finding_levels"] == {"zero_recording": "note"}
    assert envelope["data"]["errors"] == {}


def test_freeze_in_slow_region_needs_discontinuous_local_recovery():
    q = np.cumsum(np.r_[np.ones(40), np.full(60, 0.001)])[:, None]
    pause = np.insert(q, [60] * 20, q[59], axis=0)
    assert validate_arrays(states=pause)["valid"]
    q[60:80] = q[59]
    assert validate_arrays(states=q)["errors"] == {"state_freeze": 1}


def test_constant_channel_requires_identical_values_throughout_dataset(tmp_path):
    h5py = pytest.importorskip("h5py")
    for i in range(2):
        with h5py.File(tmp_path / f"{i}.h5", "w") as f:
            q = sensor_trace()
            q[:, 2] = i
            f["qpos"] = q
            f["action"] = q
    assert "constant_channel" not in validate(tmp_path)["info"]


def test_copied_trajectory_starting_at_frame_zero_is_localized_from_exit():
    q = sensor_trace()
    q[40:60] = q[:20]
    result = validate_arrays(states=q)
    assert result["errors"] == {"replayed_state": 1}
    match = result["examples"][0]
    assert (match["source_frame"], match["frame"], match["count"]) == (0, 40, 20)


def test_synchronized_pause_with_a_fast_restart_requires_stronger_evidence():
    q = sensor_trace()
    q[40:, 0] += 0.15
    paused = np.insert(q, [40] * 20, q[39], axis=0)
    assert validate_arrays(states=paused)["valid"]
    # With uninterrupted peer motion the same jump has corroborating evidence.
    paused[:, 1] = np.linspace(2, 3, len(paused))
    assert validate_arrays(states=paused)["errors"] == {"state_freeze": 1}


def test_quality_export_and_json_distinguish_recording_faults_from_training_notes(tmp_path):
    h5py = pytest.importorskip("h5py")
    dataset = tmp_path / "records"
    dataset.mkdir()
    t = np.arange(180) / 30
    q = np.minimum(t, 4)[:, None] * 0.1
    for i in range(2):
        with h5py.File(dataset / f"episode_{i}.h5", "w") as f:
            f["qpos"] = q
            f["action"] = q + 0.2
            f["timestamp"] = t
            if i:
                f["qpos"][42] = np.inf
    export = tmp_path / "report.json"
    result = CliRunner().invoke(
        app,
        [
            "quality",
            str(dataset),
            "--fps",
            "30",
            "--action-semantics",
            "position",
            "--tracking-pairs",
            "0:0",
            "--export",
            str(export),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)["data"]
    original, broken = data["per_episode"]
    assert original["finding_levels"]["dead_actions"] == "note"
    assert original["finding_levels"]["tracking_stall_candidate"] == "note"
    assert set(original["finding_levels"].values()) == {"note"}
    assert original["subscores"]["dead_actions"] < 1
    assert "dead_actions" in original["flags"]
    assert broken["finding_levels"] == {"inf_in_states": "fault"}
    assert json.loads(export.read_text())["per_episode"] == data["per_episode"]
    validation = validate(dataset)
    assert validation["finding_levels"]["infinite_value"] == "fault"
    assert not validation["valid"]


def test_command_edge_is_a_note_and_measured_limit_is_a_fault():
    data = recording()
    data["actions"][12, 0] = 0.999
    eq = QualityAnalyzer(
        fps=20, action_limits=((-1, 1), (-1, 1)), saturation_dim_flag=0.0
    ).analyze_episode_arrays("edge", data["actions"], data["states"], data["timestamps"])
    assert eq.saturated_dims == [0]
    assert eq.to_dict()["finding_levels"]["saturated_dims"] == "note"
    assert validate_arrays(**data, spec=SPEC)["valid"]
    data["states"][12, 0] = 1.001
    assert validate_arrays(**data, spec=SPEC)["finding_levels"]["position_limit"] == "fault"
