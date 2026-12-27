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
