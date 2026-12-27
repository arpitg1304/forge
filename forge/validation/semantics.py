"""Cross-signal checks. Only compare channels the caller explicitly aligned."""

from __future__ import annotations

import numpy as np

PAIR_FIELDS = {"tracking_pairs": "action", "velocity_pairs": "velocity"}
SEMANTIC_KEYS = {*PAIR_FIELDS, "independent_state", "max_position_bias", "units"}


def _labels(value):
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode()
    if isinstance(value, str):
        value = [value]
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise ValueError("Expected one unit label per channel")
    if not isinstance(value, (tuple, list, np.ndarray)) or not len(value):
        raise ValueError("Expected a unit string or ordered list of units")
    labels = [v.decode() if isinstance(v, bytes) else v for v in value]
    if not all(isinstance(v, str) and v.strip() for v in labels):
        raise ValueError("Unit labels must be nonempty strings")
    return [v.strip() for v in labels]


def parse_semantics(raw):
    spec = {}
    for key in PAIR_FIELDS:
        if key not in raw:
            continue
        if any(isinstance(v, (bool, np.bool_)) for v in np.asarray(raw[key], dtype=object).flat):
            raise ValueError(f"{key} needs integer indices")
        pairs = np.asarray(raw[key])
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not len(pairs)
            or pairs.dtype.kind not in "iu"
            or np.any(pairs < 0)
            or any(len(np.unique(col)) != len(col) for col in pairs.T)
        ):
            raise ValueError(f"{key} must contain one-to-one nonnegative integer index pairs")
        spec[key] = pairs
    if "independent_state" in raw:
        if type(raw["independent_state"]) is not bool or "tracking_pairs" not in spec:
            raise ValueError("independent_state requires a boolean and tracking_pairs")
        spec["independent_state"] = raw["independent_state"]
    if "max_position_bias" in raw:
        limit = raw["max_position_bias"]
        if (
            "tracking_pairs" not in spec
            or type(limit) not in (int, float)
            or not np.isfinite(limit)
            or limit <= 0
        ):
            raise ValueError(
                "max_position_bias requires tracking_pairs and a positive finite limit"
            )
        spec["max_position_bias"] = limit
    if "units" in raw:
        units = raw["units"]
        if (
            not isinstance(units, dict)
            or not units
            or set(units) - {"action", "state", "velocity", "effort"}
        ):
            raise ValueError("Expected units keyed by state, action, velocity or effort")
        spec["units"] = {k: _labels(v) for k, v in units.items()}
    units = spec.get("units", {})
    if "state" in units and "action" in units and "tracking_pairs" in spec:
        for field, indices in zip(("action", "state"), spec["tracking_pairs"].T, strict=True):
            if len(units[field]) > 1 and indices.max() >= len(units[field]):
                raise ValueError(f"tracking_pairs index outside {field} unit labels")
        for action, state in spec["tracking_pairs"]:
            if (
                units["action"][int(action) % len(units["action"])]
                != units["state"][int(state) % len(units["state"])]
            ):
                raise ValueError("tracking_pairs requires matching action and state units")
    return spec


def check_units(report, spec, declared, widths, **context):
    for field, expected in spec.get("units", {}).items():
        width = widths.get(field)
        if not width or declared.get(field) is None:
            report.fail("missing_units", field=field, **context)
            continue
        try:
            actual = _labels(declared[field])
        except (TypeError, ValueError):
            report.fail("invalid_units", field=field, **context)
            continue
        if len(actual) not in (1, width) or len(expected) not in (1, width):
            report.fail("unit_count_mismatch", field=field, width=width, **context)
            continue
        report.coverage["units_" + field] += 1
        for j in range(width):
            x, y = expected[j % len(expected)], actual[j % len(actual)]
            if x != y:
                report.fail(
                    "unit_mismatch", field=field, channel=j, expected=x, actual=y, **context
                )
                break


def _rms(x):
    return np.sqrt(np.mean(x * x, axis=0))


def _scale_errors(reference, observed, factors, *, displacement=False):
    """Require a varying trace and a much better fit after a known scale change."""
    spread = _rms(reference) if displacement else np.std(reference, axis=0)
    original = _rms(reference - observed)
    active = spread > 1e-7 * np.maximum(1, np.max(np.abs(reference), axis=0))
    for factor in factors:
        error = _rms(observed - reference * factor)
        for j in np.flatnonzero(
            active & (error < 0.20 * abs(factor) * spread) & (error < 0.1 * original)
        ):
            yield j, factor


def _swaps(command, state):
    """Both columns must agree substantially better under the reciprocal mapping."""
    if command.shape[1] < 2:
        return set()
    # Sample a bounded number of frames, avoiding a frames × joints × joints array.
    step = (len(command) + 255) // 256
    a, q = command[::step], state[::step]
    cross = np.einsum("ti,tj->ij", a, q) / len(a)
    error2 = np.maximum(0, (a * a).mean(axis=0)[:, None] + (q * q).mean(axis=0) - 2 * cross)
    best = error2.argmin(axis=0)
    # Demand a fivefold improvement for both mappings. Reject a good fit
    # between two stationary joints even if their resting offsets differ.
    spread = a.std(axis=0)
    moving = spread > 1e-7 * np.maximum(1, np.max(abs(a), axis=0))
    fits = (
        moving[:, None]
        & (error2 < (0.35 * spread[:, None]) ** 2)
        & (error2 < 0.04 * error2.diagonal())
    )
    return {
        (int(i), int(j))
        for i, j in enumerate(best)
        if i < j and best[j] == i and fits[j, i] and fits[i, j]
    }


def _positions(report, episode, a, q, pairs, dt, spec):
    for lag in (0, 1):
        if lag and dt is not None and not np.isfinite(dt).all():
            continue
        left, right = (a[:-1], q[1:]) if lag else (a, q)
        for j in np.flatnonzero((left == right).all(axis=0)):
            if len(np.unique(left[:, j])) < 8:
                continue
            emit = report.fail if spec.get("independent_state") else report.note
            emit(
                "command_copy",
                episode=episode,
                field="state",
                channel=int(pairs[j, 1]),
                action_channel=int(pairs[j, 0]),
                lag_frames=lag,
                frame=lag,
                count=len(left),
            )
    if len(q) < 16:
        return
    for j, factor in _scale_errors(a, q, (-1.0, 180 / np.pi, np.pi / 180)):
        report.fail(
            "reversed_position" if factor == -1 else "position_unit_mismatch",
            episode=episode,
            field="state",
            channel=int(pairs[j, 1]),
            action_channel=int(pairs[j, 0]),
            state_per_command=factor,
        )

    # Check the entire trajectory first, then progressively shorter spans
    # at either end. Report the longest supporting span per finding, never
    # claim an exact change point from the window boundary.
    seen_swaps, seen_bias = set(), set()
    for divisor in (1, 2, 4):
        size = len(q) // divisor
        if size < 16:
            break
        for start in sorted({0, len(q) - size}):
            cmd, state = a[start : start + size], q[start : start + size]
            evidence = dict(episode=episode, field="state", frame=start, count=size)
            found = _swaps(cmd, state)
            for i, j in sorted(found - seen_swaps):
                report.fail(
                    "swapped_positions", **evidence, channels=[int(pairs[i, 1]), int(pairs[j, 1])]
                )
            seen_swaps.update(found)
            if "max_position_bias" not in spec:
                continue
            # A steady offset during motion is distinct from a contact hold.
            residual = state - cmd
            bias = np.median(residual, axis=0)
            noise = np.std(residual, axis=0)
            shifted = (
                (abs(bias) > spec["max_position_bias"])
                & (abs(bias) > 5 * noise)
                & (cmd.std(axis=0) > np.maximum(5 * noise, 1e-7))
            )
            for j in np.flatnonzero(shifted):
                if j not in seen_bias:
                    report.fail(
                        "position_bias",
                        **evidence,
                        channel=int(pairs[j, 1]),
                        bias=float(bias[j]),
                        limit=spec["max_position_bias"],
                    )
                    seen_bias.add(j)


def _velocities(report, episode, v, q, pairs, dt):
    if dt is None or not np.isfinite(dt).any():
        report.fail("velocity_time_unavailable", episode=episode)
        return
    # Integrate the measured velocity over short windows. This avoids taking
    # noisy single-sample position derivatives or bridging a timestamp gap.
    stride = min(8, max(1, len(dt) // 12))
    n = len(dt) // stride
    intervals = dt[: n * stride].reshape(n, stride)
    ok = np.isfinite(intervals).all(axis=1)
    if ok.sum() < 6:
        report.note("velocity_insufficient_samples", episode=episode)
        return
    change = np.diff(q[::stride], axis=0)[ok]
    average = (v[1:] + v[:-1]) * 0.5
    blocks = average[: n * stride].reshape(n, stride, -1)
    integral = (blocks[ok] * intervals[ok, :, None]).sum(axis=1)
    report.coverage["velocity_consistency"] += 1
    # Idle encoders can dither while a quantized velocity sensor reads zero.
    # Estimate the noise floor from adjacent changes in step size. Exclude
    # discontinuities in the clock from both the noise and displacement tests.
    consecutive = np.isfinite(dt[:-1]) & np.isfinite(dt[1:])
    jitter = np.abs(np.diff(q, n=2, axis=0)[consecutive])
    floor = np.maximum(1e-7, 4 * np.median(jitter, axis=0)) if len(jitter) else np.inf
    for j in np.flatnonzero(
        (v == 0).all(axis=0) & (np.count_nonzero(abs(change) > floor, axis=0) >= 5)
    ):
        report.fail(
            "zero_velocity",
            episode=episode,
            field="velocity",
            channel=int(pairs[j, 0]),
            state_channel=int(pairs[j, 1]),
        )
    identified = set()
    for j, factor in _scale_errors(
        change, integral, (-1.0, 180 / np.pi, np.pi / 180, 1000.0, 0.001), displacement=True
    ):
        identified.add(j)
        report.fail(
            "reversed_velocity" if factor == -1 else "velocity_unit_mismatch",
            episode=episode,
            field="velocity",
            channel=int(pairs[j, 0]),
            state_channel=int(pairs[j, 1]),
            velocity_scale=factor,
        )

    # Report a stable unexplained gain without assigning a unit to it.
    moving = np.abs(change) > np.maximum(1e-7, 0.1 * _rms(change))
    for j in np.flatnonzero(moving.sum(axis=0) >= 6):
        if j in identified or not v[:, j].any():
            continue
        ratios = integral[moving[:, j], j] / change[moving[:, j], j]
        gain = float(np.median(ratios))
        if (gain < 0.5 or gain > 1.5) and np.mean(abs(ratios - gain) <= 0.1 * abs(gain)) >= 0.9:
            report.fail(
                "velocity_mismatch",
                episode=episode,
                field="velocity",
                channel=int(pairs[j, 0]),
                state_channel=int(pairs[j, 1]),
                velocity_scale=gain,
            )


def check_semantics(report, episode, arrays, dt, spec):
    for key, field in PAIR_FIELDS.items():
        if key not in spec:
            continue
        pairs = spec[key]
        for name, indexes in zip((field, "state"), pairs.T, strict=True):
            if name not in arrays:
                report.fail("missing_required_signal", episode=episode, field=name, check=key)
                break
            if indexes.max() >= arrays[name].shape[1]:
                report.fail(
                    "pair_index_mismatch",
                    episode=episode,
                    field=name,
                    check=key,
                    index=int(indexes.max()),
                    width=arrays[name].shape[1],
                )
                break
        else:
            x = arrays[field][:, pairs[:, 0]]
            q = arrays["state"][:, pairs[:, 1]]
            valid = np.isfinite(x).all(axis=0) & np.isfinite(q).all(axis=0)
            if not valid.any():
                continue
            report.coverage[key] += 1
            if field == "action":
                _positions(report, episode, x[:, valid], q[:, valid], pairs[valid], dt, spec)
            else:
                _velocities(report, episode, x[:, valid], q[:, valid], pairs[valid], dt)
