"""Semantic integrity requires an independent reference and explicit channel mappings."""

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from forge.cli import app
from forge.validation import validate, validate_arrays

PAIRS = [[2, 0], [0, 1]]
SPEC = {"tracking_pairs": PAIRS, "max_position_bias": 0.25}


def signals():
    t = np.arange(200) / 30
    a = np.column_stack([np.cos(t * 2), np.ones(len(t)), 2 + np.sin(t)])
    q = a[:, [2, 0]] + 0.005
    return a, q


@pytest.mark.parametrize("factor", [180 / np.pi, np.pi / 180, -1])
def test_mapped_position_scale_and_sign(factor):
    a, q = signals()
    assert validate_arrays(actions=a, states=q, spec=SPEC)["valid"]
    q[:, 0] *= factor
    assert validate_arrays(actions=a, states=q)["valid"]
    r = validate_arrays(actions=a, states=q, spec=SPEC)
    code = "reversed_position" if factor == -1 else "position_unit_mismatch"
    e = next(x for x in r["examples"] if x["code"] == code)
    assert (e["channel"], e["action_channel"]) == (0, 2)
    assert e["state_per_command"] == pytest.approx(factor)
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("start", [0, 93, 150])
def test_reciprocal_swaps_locate_supporting_window(start):
    a, q = signals()
    q[start:] = q[start:, ::-1]
    r = validate_arrays(actions=a, states=q, spec=SPEC)
    e = next(x for x in r["examples"] if x["code"] == "swapped_positions")
    assert e["channels"] == [0, 1]
    assert e["frame"] >= start and e["frame"] + e["count"] <= len(q)


@pytest.mark.parametrize("lag", [0, 1])
def test_exact_copy_requires_independence_contract(lag):
    a, q = signals()
    q[lag:, 1] = a[: len(a) - lag, 0]
    r = validate_arrays(actions=a, states=q, spec=SPEC)
    assert r["valid"] and r["finding_levels"]["command_copy"] == "note"
    r = validate_arrays(actions=a, states=q, spec={**SPEC, "independent_state": True})
    e = r["examples"][0]
    assert e["code"] == "command_copy" and e["channel"] == 1 and e["lag_frames"] == lag
    assert not r["valid"]
    q[100, 1] += 0.0001
    assert validate_arrays(actions=a, states=q, spec={**SPEC, "independent_state": True})["valid"]


def test_bias_requires_calibrated_tolerance_and_motion():
    a, q = signals()
    q[100:, 1] += 2 * np.pi
    assert validate_arrays(actions=a, states=q, spec={"tracking_pairs": PAIRS})["valid"]
    r = validate_arrays(actions=a, states=q, spec=SPEC)
    e = next(x for x in r["examples"] if x["code"] == "position_bias")
    assert e["frame"] == 100 and e["bias"] == pytest.approx(2 * np.pi + 0.005)
    q[:, 1] = 1
    assert validate_arrays(actions=a, states=q, spec=SPEC)["valid"]


def test_no_semantic_inference_from_stationary_contact_or_digital_actions():
    a = np.tile([0.45, 1, 0.65], (100, 1))
    q = np.tile([-0.65, 0.45], (100, 1))
    spec = {**SPEC, "independent_state": True}
    assert validate_arrays(actions=a, states=q, spec=spec)["valid"]
    q[::2, 1] = a[::2, 0] = 0.65
    assert validate_arrays(actions=a, states=q, spec=spec)["valid"]


@pytest.mark.parametrize(
    "factor,expected",
    [
        (0, "zero_velocity"),
        (-1, "reversed_velocity"),
        (180 / np.pi, "velocity_unit_mismatch"),
        (np.pi / 180, "velocity_unit_mismatch"),
        (0.001, "velocity_unit_mismatch"),
        (1000, "velocity_unit_mismatch"),
        (2.5, "velocity_mismatch"),
    ],
)
@pytest.mark.parametrize("linear", [True, False])
def test_velocity_against_position_integral(factor, expected, linear):
    t = np.arange(201) / 30
    t += 0.001 * np.sin(t * 50)
    q = np.column_stack([np.zeros(len(t)), t if linear else np.sin(t)])
    v = np.column_stack([np.ones(len(t)) if linear else np.cos(t), np.zeros(len(t))])
    args = dict(states=q, velocities=v, timestamps=t, spec={"velocity_pairs": [[0, 1], [1, 0]]})
    assert validate_arrays(**args)["valid"]
    v[:, 0] *= factor
    r = validate_arrays(**args)
    assert r["errors"] == {expected: 1}
    assert r["examples"][0]["channel"] == 0 and r["examples"][0]["state_channel"] == 1


def test_velocity_excludes_gap_and_preserves_other_valid_channels():
    t = np.arange(200) / 10
    q = np.column_stack([t, t])
    v = np.ones_like(q)
    t[75:] += 100
    q[75:] += 100
    q[33, 1] = np.nan
    args = dict(states=q, velocities=v, timestamps=t, spec={"velocity_pairs": [[0, 0], [1, 1]]})
    assert validate_arrays(**args)["errors"] == {"timestamp_gap": 1, "missing_value": 1}
    v[:, 0] = 0
    assert "zero_velocity" in validate_arrays(**args)["errors"]


@pytest.mark.parametrize(
    "bad",
    [
        {"tracking_pairs": []},
        {"velocity_pairs": [[0, -1]]},
        {"tracking_pairs": [[0, 1], [0, 2]]},
        {"tracking_pairs": [[1, 1], [0, 1]]},
        {"tracking_pairs": [[0.2, 1]]},
        {"max_position_bias": 0.3},
        {"independent_state": True},
        {"units": {"action": []}},
        {"units": {"state": " "}},
        {"units": {"wrong": "degrees"}},
        {"tracking_pairs": [[1, 2]], "max_position_bias": np.nan},
    ],
)
def test_malformed_semantic_specs(bad):
    with pytest.raises(ValueError):
        validate_arrays(states=signals()[1], spec=bad)


def test_missing_channels_and_time_do_not_silently_pass():
    a, q = signals()
    assert "missing_required_signal" in validate_arrays(states=q, spec=SPEC)["errors"]
    assert "pair_index_mismatch" in validate_arrays(actions=a[:, :1], states=q, spec=SPEC)["errors"]
    args = dict(states=q, velocities=q, spec={"velocity_pairs": [[0, 0]]})
    assert "velocity_time_unavailable" in validate_arrays(**args)["errors"]
    assert (
        "velocity_consistency"
        in validate_arrays(**{**args, "spec": {**args["spec"], "fps": 30}})["coverage"]
    )


def test_declared_units_are_checked_against_trusted_units():
    args = dict(states=signals()[1], spec={"units": {"state": ["rad", "%"]}})
    assert validate_arrays(**args, declared_units={"state": ["rad", "%"]})["valid"]
    assert "missing_units" in validate_arrays(**args)["errors"]
    result = validate_arrays(**args, declared_units={"state": ["rad", "deg"]})
    assert result["examples"][0]["channel"] == 1
    assert result["errors"] == {"unit_mismatch": 1}
    assert (
        "unit_count_mismatch"
        in validate_arrays(**args, declared_units={"state": ["rad"] * 3})["errors"]
    )


def test_hdf5_semantics_and_cli(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "run.h5"
    a, q = signals()
    with h5py.File(p, "w") as f:
        f["observations/qpos"] = q
        f["action"] = a
        f["observations/effort"] = np.ones_like(q)
        f["observations/effort"].attrs["unit"] = "mN"
        f["observations/qpos"].attrs["units"] = [b"rad", b"rad"]
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({**SPEC, "units": {"state": "rad", "effort": "N"}}))
    result = CliRunner().invoke(app, ["validate", str(p), "--spec", str(spec), "--json"])
    assert result.exit_code == 1
    data = json.loads(result.stdout)["data"]
    assert data["errors"] == {"unit_mismatch": 1}
    assert data["examples"][0]["actual"] == "mN" and data["examples"][0]["episode"] == "run.h5"


def test_lerobot_feature_units_and_semantic_pairs(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    a, q = signals()
    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    info = dict(
        fps=30,
        total_frames=len(q),
        total_episodes=1,
        features={
            "observation.state": {"shape": [2], "unit": "deg"},
            "action": {"shape": [3], "units": "rad"},
        },
    )
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    (tmp_path / "meta/episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": len(q)})
    )
    pq.write_table(
        pa.table(
            {
                "observation.state": q.tolist(),
                "action": a.tolist(),
                "frame_index": np.arange(len(q)),
                "episode_index": [0] * len(q),
                "timestamp": np.arange(len(q)) / 30,
            }
        ),
        tmp_path / "data/episode.parquet",
    )
    r = validate(tmp_path, {**SPEC, "units": {"state": "rad", "action": "rad"}})
    assert r["errors"] == {"unit_mismatch": 1}
    assert r["coverage"]["tracking_pairs"] == 1


def test_encoder_dither_at_rest_is_not_motion():
    rng = np.random.default_rng(122)
    for fps in (15, 30, 50, 100):
        t = np.arange(5 * fps) / fps
        jitter = rng.normal(0, 1e-4, size=(len(t), 1))
        args = dict(
            velocities=np.zeros_like(jitter), timestamps=t, spec={"velocity_pairs": [[0, 0]]}
        )
        assert validate_arrays(states=jitter, **args)["valid"]
        assert validate_arrays(states=jitter + np.sin(t[:, None]), **args)["errors"] == {
            "zero_velocity": 1
        }


def test_short_velocity_recording_exposes_insufficient_coverage():
    q = np.ones((4, 1))
    r = validate_arrays(states=q, velocities=q, spec={"velocity_pairs": [[0, 0]], "fps": 20})
    assert r["finding_levels"] == {"velocity_insufficient_samples": "note"}
    assert "velocity_consistency" not in r["coverage"]


def test_mixed_unit_contract_must_align_per_mapped_channel():
    a, q = signals()
    units = {"action": ["m", "%", "rad"], "state": ["rad", "m"]}
    assert validate_arrays(
        actions=a, states=q, declared_units=units, spec={**SPEC, "units": units}
    )["valid"]
    with pytest.raises(ValueError, match="matching action and state units"):
        validate_arrays(actions=a, states=q, spec={**SPEC, "units": {**units, "state": "rad"}})
    with pytest.raises(ValueError, match="integer indices"):
        validate_arrays(actions=a, states=q, spec={"tracking_pairs": [[True, 1]]})


def test_offset_copy_does_not_bridge_a_missing_frame():
    a, q = signals()
    t = np.arange(len(a)) / 30
    t[70:] += 1
    q[1:, 0] = a[:-1, 2]
    r = validate_arrays(states=q, actions=a, timestamps=t, spec={**SPEC, "independent_state": True})
    assert r["errors"] == {"timestamp_gap": 1}
