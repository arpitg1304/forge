"""Numeric checks on stored samples, before any resampling or scoring."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from forge.quality.metrics import timestamp_gap_mask
from forge.validation.semantics import SEMANTIC_KEYS, check_semantics, parse_semantics
from forge.validation.sensors import check_sensors


@dataclass
class Report:
    episodes: int = 0
    frames: int = 0
    errors: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)
    coverage: Counter = field(default_factory=Counter)
    info: Counter = field(default_factory=Counter)
    info_examples: list = field(default_factory=list)
    trajectories: dict = field(default_factory=dict, repr=False)
    constant_channels: set[tuple[int, float]] | None = field(default=None, repr=False)

    def note(self, code, **evidence):
        self.info[code] += 1
        if self.info[code] <= 5:
            self.info_examples.append({"code": code, **evidence})

    def fail(self, code, **evidence):
        # Preserve examples of later error types even in a badly damaged corpus.
        self.errors[code] += 1
        if self.errors[code] <= 5:
            self.examples.append({"code": code, **evidence})

    def to_dict(self):
        return {
            "valid": not self.errors,
            "finding_levels": {
                **dict.fromkeys(self.info, "note"),
                **dict.fromkeys(self.errors, "fault"),
            },
            "episodes": self.episodes,
            "frames": self.frames,
            "coverage": dict(self.coverage),
            "info": dict(self.info),
            "info_examples": self.info_examples,
            "errors": dict(self.errors),
            "examples": self.examples,
        }


def parse_spec(raw):
    """Validate the caller's physical contract before opening any recordings."""
    shapes = {"position_limits": 2, "max_speed": 1, "max_effort": 1}
    if not isinstance(raw, dict) or set(raw) - {
        *shapes,
        *SEMANTIC_KEYS,
        "fps",
        "robot_type",
        "state_names",
        "require_unique_episodes",
    }:
        raise ValueError("Expected an object with supported specification keys")
    spec = parse_semantics(raw)
    for key, value in raw.items():
        if key in SEMANTIC_KEYS:
            continue
        if key == "require_unique_episodes":
            if type(value) is not bool:
                raise ValueError("require_unique_episodes must be a boolean")
        elif key == "robot_type":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("robot_type must be a nonempty string")
        elif key == "state_names":
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(v, str) and v for v in value)
            ):
                raise ValueError("state_names must be an ordered list of names")
        elif key == "fps":
            if type(value) not in (int, float) or not np.isfinite(float(value)) or value <= 0:
                raise ValueError("fps must be finite and positive")
        else:
            array = np.asarray(value)
            if (
                array.ndim != shapes[key]
                or not array.size
                or array.dtype.kind not in "iuf"
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"Invalid numeric limits for {key}")
            if key == "position_limits":
                if array.shape[1] != 2 or np.any(array[:, 0] >= array[:, 1]):
                    raise ValueError("Expected [lower, upper] for each position")
            elif np.any(array <= 0):
                raise ValueError(f"{key} values must be positive")
            value = array.astype(float)
        spec[key] = value
    if (
        len({len(spec[k]) for k in ("position_limits", "max_speed", "state_names") if k in spec})
        > 1
    ):
        raise ValueError("Position limits, speeds and state names must agree on channel count")
    return spec


def _difference_error(raw):
    """Absolute rounding uncertainty of a difference in the stored precision."""
    a = np.asarray(raw)
    if a.dtype.kind != "f":
        return 0.0
    magnitudes = np.abs(a.astype(float, copy=False))
    return np.finfo(a.dtype).eps * 0.5 * (magnitudes[1:] + magnitudes[:-1])


def check_episode(report, episode, data, spec, fps=None, widths=None):
    """Check one episode in storage order. Frame offsets are zero-based."""

    def fail(code, **fields):
        report.fail(code, episode=episode, **fields)

    def finding(code, mask, name, **fields):
        if mask.any():
            first = np.unravel_index(mask.argmax(), mask.shape)
            if mask.ndim == 2:
                fields["channel"] = int(first[1])
            fail(code, field=name, frame=int(first[0]), count=int(mask.sum()), **fields)

    report.episodes += 1
    n = max((len(a) for a in data.values() if np.ndim(a)), default=0)
    report.frames += n
    if not n:
        fail("empty_episode")
        return
    if not {"state", "action"}.intersection(data):
        fail("missing_signals")
    arrays = {}
    for key, raw in data.items():
        a = np.asarray(raw)
        ndim = 1 if key in ("timestamp", "frame_index") else 2
        if a.ndim != ndim or not a.size or a.dtype.kind not in "iuf":
            fail("invalid_shape_or_type", field=key, shape=list(a.shape), dtype=str(a.dtype))
            continue
        if len(a) != n:
            fail("row_count_mismatch", field=key, expected=n, actual=len(a))
            continue
        if widths and key in widths and a.shape[1] != widths[key]:
            fail("channel_count_mismatch", field=key, expected=widths[key], actual=a.shape[1])
        a = a.astype(float, copy=False)
        report.coverage[key] += 1
        finding("missing_value", np.isnan(a), key)
        finding("infinite_value", np.isinf(a), key)
        arrays[key] = a

    if "frame_index" in arrays:
        index = arrays["frame_index"]
        finding("frame_index_mismatch", index != np.arange(n), "frame_index")
    dt = None
    rate = spec.get("fps", fps)
    if "timestamp" in arrays:
        with np.errstate(invalid="ignore"):
            dt = np.diff(arrays["timestamp"])
        valid = np.isfinite(dt) & (dt > 0)
        gaps = timestamp_gap_mask(dt, rate or 0) & valid
        for code, mask in (
            ("duplicate_timestamp", dt == 0),
            ("reversed_timestamp", dt < 0),
            ("timestamp_gap", gaps),
        ):
            finding(code, np.r_[False, mask], "timestamp")
        # Jitter on adjacent timestamps cancels over elapsed time. Allow a
        # quarter-period of endpoint uncertainty in addition to 1% rate error.
        usable = dt[valid & ~gaps]
        if rate and len(usable) >= 3 and valid.all():
            observed = float(len(usable) / usable.sum())
            if abs(observed / rate - 1) > 0.01 + 0.25 / len(usable):
                fail("sample_rate_mismatch", expected=rate, observed=observed)
        dt = np.where(valid & ~gaps, dt, np.nan)
    elif rate:
        dt = np.full(n - 1, 1 / rate)

    def check_limit(key, name, values, uncertainty=0.0):
        limits = spec[key]
        if values is None:
            fail("missing_required_signal", field=name, check=key)
            return
        if values.shape[1] != len(limits):
            fail("limit_count_mismatch", field=name, expected=len(limits), actual=values.shape[1])
            return
        report.coverage[key] += 1
        if key == "position_limits":
            lower, upper = limits.T
        else:
            lower, upper = -limits, limits
        # Allow round-off at an inclusive float32 boundary.
        outside = (
            (values < lower - uncertainty) & ~np.isclose(values, lower, rtol=1e-6, atol=1e-8)
        ) | ((values > upper + uncertainty) & ~np.isclose(values, upper, rtol=1e-6, atol=1e-8))
        outside &= np.isfinite(values)
        if outside.any():
            row, col = np.unravel_index(outside.argmax(), outside.shape)
            finding(
                {
                    "position_limits": "position_limit",
                    "max_speed": "speed_limit",
                    "max_effort": "effort_limit",
                }[key],
                outside,
                name,
                value=float(values[row, col]),
                lower=float(lower[col]),
                upper=float(upper[col]),
            )

    state = arrays.get("state")
    if "position_limits" in spec:
        check_limit("position_limits", "state", state)
    if "max_effort" in spec:
        check_limit("max_effort", "effort", arrays.get("effort"))
    if "max_speed" in spec:
        if "velocity" in arrays:
            check_limit("max_speed", "velocity", arrays["velocity"])
        elif state is not None and dt is not None and np.isfinite(dt).any():
            speed = np.full_like(state, np.nan)
            with np.errstate(invalid="ignore"):
                speed[1:] = np.diff(state, axis=0) / dt[:, None]
            uncertainty = np.zeros_like(state)
            if state.shape[1] == len(spec["max_speed"]):
                # A quantized clock and quantized positions both affect Δq/Δt.
                time_error = _difference_error(data["timestamp"]) if "timestamp" in arrays else 0.0
                uncertainty[1:] = (
                    _difference_error(data["state"])
                    + np.asarray(time_error)[..., None] * spec["max_speed"]
                ) / dt[:, None]
            check_limit("max_speed", "derived_velocity", speed, uncertainty)
        else:
            fail("speed_unavailable")

    check_sensors(report, episode, arrays, dt, spec)
    check_semantics(report, episode, arrays, dt, spec)
