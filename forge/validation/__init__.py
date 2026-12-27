"""Read-only validation of numeric robotics recordings."""

from __future__ import annotations

import json
from itertools import groupby
from pathlib import Path

import numpy as np

from forge.validation.checks import Report, check_episode, parse_spec
from forge.validation.semantics import check_units

_COLUMNS = {
    "observation.state": "state",
    "action": "action",
    "observation.velocity": "velocity",
    "observation.effort": "effort",
    "timestamp": "timestamp",
    "frame_index": "frame_index",
}


def _check_metadata(report, spec, fps, robot=None, names=None):
    if fps is not None and (type(fps) not in (int, float) or not np.isfinite(fps) or fps <= 0):
        report.fail("invalid_fps")
        fps = None
    if fps is not None and "fps" in spec and not np.isclose(fps, spec["fps"], rtol=0.01):
        report.fail("declared_fps_mismatch", expected=spec["fps"], actual=fps)
    for key, actual in (("robot_type", robot), ("state_names", names)):
        if key in spec and actual != spec[key]:
            report.fail(f"{key}_mismatch", expected=spec[key], actual=actual)
    return fps


def _manifest(root, report):
    import pyarrow.parquet as pq

    def entries():
        v2 = root / "meta/episodes.jsonl"
        if v2.exists():
            with v2.open() as stream:
                for line in stream:
                    yield json.loads(line)
        else:
            for path in sorted(root.glob("meta/episodes/**/*.parquet")):
                yield from (
                    pq.ParquetFile(path).read(columns=["episode_index", "length"]).to_pylist()
                )

    lengths = {}
    try:
        for row in entries():
            idx, length = row["episode_index"], row["length"]
            if type(idx) is not int or type(length) is not int or idx < 0 or length <= 0:
                raise ValueError("Invalid episode index or length")
            if idx in lengths:
                report.fail("duplicate_manifest_entry", episode=idx)
            lengths[idx] = length
    except (KeyError, OSError, ValueError, TypeError) as exc:
        report.fail("invalid_episode_manifest", detail=str(exc))
    if not lengths:
        report.fail("missing_episode_manifest")
    return lengths


def _runs(root, report, declared):
    """Keep original order and carry an episode across row groups and files."""
    import pyarrow.parquet as pq

    for path in sorted(root.glob("data/**/*.parquet")):
        source = str(path.relative_to(root))
        try:
            parquet = pq.ParquetFile(path)
            keys = set(parquet.schema_arrow.names)
            for key in sorted((declared | {"episode_index", "timestamp", "frame_index"}) - keys):
                report.fail("missing_column", field=key, source=source)
            if "episode_index" not in keys:
                continue
            columns = ["episode_index", *sorted(keys.intersection(_COLUMNS))]
            for batch in parquet.iter_batches(columns=columns, batch_size=8192):
                ids = batch.column("episode_index").to_numpy(zero_copy_only=False)
                if ids.dtype.kind not in "iu" or np.any(ids < 0):
                    report.fail("invalid_episode_index", source=source)
                    continue
                boundaries = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
                for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
                    yield int(ids[start]), batch.slice(int(start), int(stop - start))
        except (OSError, ValueError) as exc:
            report.fail("unreadable_parquet", source=source, detail=str(exc))


def _lerobot(root, report, spec):
    import pyarrow as pa

    try:
        info = json.loads((root / "meta/info.json").read_text())
        features = info["features"]
        state = features.get("observation.state", {})
        names = state.get("names")
        if isinstance(names, dict) and len(names) == 1:
            names = next(iter(names.values()))
        fps = _check_metadata(report, spec, info.get("fps"), info.get("robot_type"), names)
        if info.get("fps") is None:
            report.fail("missing_fps")
        declared = set(features).intersection(_COLUMNS)
        widths = {}
        for key in declared - {"timestamp", "frame_index"}:
            shape = features[key]["shape"]
            if len(shape) != 1 or type(shape[0]) is not int or shape[0] <= 0:
                raise ValueError(f"Expected a vector for {key}")
            widths[_COLUMNS[key]] = shape[0]
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        report.fail("invalid_metadata", detail=str(exc))
        return
    declared_units = {
        _COLUMNS[k]: features[k].get("units", features[k].get("unit"))
        for k in declared
        if _COLUMNS[k] in widths
    }
    check_units(report, spec, declared_units, widths)
    lengths = _manifest(root, report)
    seen = set()
    for idx, parts in groupby(_runs(root, report, declared), key=lambda item: item[0]):
        if idx in seen:
            report.fail("noncontiguous_episode", episode=idx)
        seen.add(idx)
        batches = [batch for _, batch in parts]
        try:
            table = pa.Table.from_batches(batches)
        except (ValueError, TypeError) as exc:
            report.fail("inconsistent_schema", episode=idx, detail=str(exc))
            continue
        if idx not in lengths:
            report.fail("unlisted_episode", episode=idx)
        elif table.num_rows != lengths[idx]:
            report.fail(
                "episode_length_mismatch", episode=idx, expected=lengths[idx], actual=table.num_rows
            )
        data = {}
        for column in table.column_names:
            if column not in _COLUMNS:
                continue
            name = _COLUMNS[column]
            values = table[column].to_numpy(zero_copy_only=False)
            if values.dtype == object:
                if table[column].null_count:
                    report.fail(
                        "missing_value",
                        episode=idx,
                        field=name,
                        frame=next(i for i, v in enumerate(values) if v is None),
                    )
                try:
                    values = np.stack(values)
                except ValueError:
                    report.fail("ragged_vector", episode=idx, field=name)
                    continue
            data[name] = values
        check_episode(report, idx, data, spec, fps, widths)
    for idx in sorted(lengths.keys() - seen):
        report.fail("missing_episode", episode=idx)
    for key, actual in (("total_episodes", len(seen)), ("total_frames", report.frames)):
        if type(info.get(key)) is not int or info[key] != actual:
            report.fail(f"{key}_mismatch", expected=info.get(key), actual=actual)


def _aloha(path, report, spec):
    import h5py

    with h5py.File(path, "r") as f:
        data = {}
        units = {}
        for field, paths in {
            "state": ("observations/qpos", "qpos"),
            "velocity": ("observations/qvel", "qvel"),
            "effort": ("observations/effort", "effort"),
            "action": ("action",),
            "timestamp": (
                "timestamps",
                "timestamp",
                "observations/timestamps",
                "observations/timestamp",
            ),
        }.items():
            for key in paths:
                if key in f:
                    data[field] = f[key][...]
                    if field in spec.get("units", {}):
                        units[field] = f[key].attrs.get("units", f[key].attrs.get("unit"))
                    break
        if "timestamp" in data and data["timestamp"].shape[1:] == (1,):
            data["timestamp"] = data["timestamp"].reshape(-1)
        fps = f.attrs.get("fps")
        if isinstance(fps, np.generic):
            fps = fps.item()
        robot = f.attrs.get("robot_type")
        if isinstance(robot, bytes):
            robot = robot.decode()
        fps = _check_metadata(report, spec, fps, robot)
        if "state" not in data or "action" not in data:
            report.fail("missing_aloha_columns", source=path.name)
        check_units(
            report,
            spec,
            units,
            {k: v.shape[1] for k, v in data.items() if v.ndim == 2},
            episode=path.name,
        )
        check_episode(report, path.name, data, spec, fps)


def validate(path, spec=None):
    """Validate a local LeRobot dataset or ALOHA HDF5 recording(s)."""
    root = Path(path)
    spec = parse_spec({} if spec is None else spec)
    report = Report()
    if root.is_dir() and ((root / "meta").exists() or (root / "data").exists()):
        _lerobot(root, report, spec)
    else:
        files = sorted(
            p
            for p in (root.iterdir() if root.is_dir() else [root])
            if p.suffix.lower() in (".h5", ".hdf5")
        )
        if not files:
            raise ValueError("Expected a local LeRobot directory or ALOHA .h5/.hdf5 recordings")
        for file in files:
            try:
                _aloha(file, report, spec)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                report.fail("unreadable_hdf5", source=file.name, detail=str(exc))
    if not report.episodes:
        report.fail("no_recordings")
    elif report.episodes >= 2 and report.coverage["state"] == report.episodes:
        for channel, value in sorted(report.constant_channels or ()):
            report.note(
                "constant_channel",
                field="state",
                channel=channel,
                value=value,
                episodes=report.episodes,
            )
    return report.to_dict()


def validate_arrays(
    *,
    states=None,
    actions=None,
    timestamps=None,
    velocities=None,
    efforts=None,
    frame_indices=None,
    declared_units=None,
    spec=None,
    episode_id="0",
):
    """Validate one episode of numeric arrays already in memory."""
    spec = parse_spec({} if spec is None else spec)
    if spec.get("require_unique_episodes"):
        raise ValueError("Checking episode uniqueness requires a dataset")
    if "robot_type" in spec or "state_names" in spec:
        raise ValueError("Identity checks require dataset metadata")
    report = Report()
    data = {
        "state": states,
        "action": actions,
        "timestamp": timestamps,
        "velocity": velocities,
        "effort": efforts,
        "frame_index": frame_indices,
    }
    if declared_units is not None and not isinstance(declared_units, dict):
        raise ValueError("declared_units must be a mapping")
    if "units" in spec:
        widths = {k: np.shape(v)[1] for k, v in data.items() if np.ndim(v) == 2}
        check_units(report, spec, declared_units or {}, widths, episode=episode_id)
    check_episode(report, episode_id, {k: v for k, v in data.items() if v is not None}, spec)
    return report.to_dict()
