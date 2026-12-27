"""Conservative checks for discontinuities in recorded state, independent of commands."""

from __future__ import annotations

from hashlib import blake2b

import numpy as np

from forge.quality.diagnostics import runs

# Minimum samples for an exact repeated trajectory. Holds and simple toggles
# must not satisfy the distinct-state requirement.
_WINDOW = 8


def _trajectory_key(state, action):
    digest = blake2b(digest_size=24)
    for array in (state, action):
        if array is not None:
            digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
            digest.update(np.ascontiguousarray(array, dtype="<f8"))
    return digest.digest()


def _replay(state, jumps):
    """Find a disjoint, exact moving subsequence next to an abrupt splice."""
    if len(state) < 2 * _WINDOW or not jumps.any():
        return None
    # Index rows once, then compare short windows of integer IDs. No pairwise
    # distance matrix or sliding copies of the original vectors.
    row_type = np.dtype((np.void, state.dtype.itemsize * state.shape[1]))
    rows = np.ascontiguousarray(state).view(row_type).ravel()
    unique, ids = np.unique(rows, return_inverse=True)
    if len(rows) - len(unique) < _WINDOW:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(ids, _WINDOW)
    tokens = np.ascontiguousarray(windows).view(np.dtype((np.void, ids.itemsize * _WINDOW))).ravel()
    _, first, inverse = np.unique(tokens, return_index=True, return_inverse=True)
    source = first[inverse]
    # A jump just before or after the repeat is evidence of a discontinuous
    # splice. Exclude regular cycles with smooth boundaries.
    entry = np.r_[False, jumps][: len(windows)]
    exit_jump = np.r_[jumps, False][_WINDOW - 1 :]
    for start in np.flatnonzero(
        (entry | exit_jump) & (np.arange(len(windows)) - source >= _WINDOW)
    ):
        donor = source[start]
        # A periodic reset at the same phase of both cycles is expected.
        splice_in = entry[start] and donor > 0 and ids[start - 1] != ids[donor - 1]
        splice_out = exit_jump[start] and ids[start + _WINDOW] != ids[donor + _WINDOW]
        if (splice_in or splice_out) and len(set(windows[start])) >= 6:
            # Extend the verified match in either direction without overlap.
            distance = start - donor
            end = start + _WINDOW
            while donor > 0 and end - start < distance and ids[start - 1] == ids[donor - 1]:
                donor -= 1
                start -= 1
            while end < len(ids) and end - start < distance and ids[end] == ids[end - distance]:
                end += 1
            return {"frame": int(start), "source_frame": int(donor), "count": int(end - start)}
    return None


def _opposite_angle_edges(left, right):
    """A phase wrap can look like a jump at the end of a legitimate hold."""
    if left * right >= 0:
        return False
    return any(
        0.95 * half_turn <= abs(left) <= half_turn and 0.95 * half_turn <= abs(right) <= half_turn
        for half_turn in (np.pi + 1e-6, 180.0)
    )


def _channel(report, episode, channel, values, delta, threshold, peer_motion, min_hold, replay):
    """Only call a freeze an error when the return is also discontinuous."""
    jumps = np.abs(delta) > threshold
    zeros = values == 0
    evidence = {"episode": episode, "field": "state", "channel": channel}
    if zeros.any():
        # An isolated zero with an immediate return to nearly the same level.
        excursion = np.minimum(np.abs(values[:-2]), np.abs(values[2:]))
        dropout = (
            zeros[1:-1]
            & jumps[:-1]
            & jumps[1:]
            & (np.abs(values[2:] - values[:-2]) <= 0.2 * excursion)
        )
        if dropout.any():
            report.fail(
                "zero_dropout",
                **evidence,
                frame=int(dropout.argmax() + 1),
                count=int(dropout.sum()),
            )

    if not (delta == 0).any():
        return
    for a, b in runs(delta == 0):
        if a == 0 or b - a < min_hold:
            continue
        # The first repeated reading is one sample after the last update.
        first = int(a + 1)
        count = int(b - a)
        if b == len(delta) and zeros[a] and jumps[a - 1]:
            report.fail("zero_tail", **evidence, frame=int(a), count=count + 1)
            continue
        recent = delta[max(0, a - 10) : a]
        if len(recent) < 4 or not recent[-3:].any():
            continue
        if b == len(delta):
            if (
                count >= len(values) * 0.1
                and peer_motion[a:b].mean() >= 0.5
                and np.count_nonzero(delta[:a]) >= 0.9 * a
            ):
                report.note("constant_tail", **evidence, frame=first, count=count)
            continue
        # A smooth return at the local speed is an intentional pause candidate,
        # even when the robot is moving unusually quickly for this episode.
        if replay and replay["frame"] <= b + 1 <= replay["frame"] + replay["count"]:
            continue
        if b + 3 >= len(delta):
            continue
        # A high-resolution signal may have a small recovery jump during a
        # slow part of the task. Require continuous updates on both sides
        # before relying on local evidence alone.
        if abs(delta[b]) <= threshold / 2:
            if (
                a < 10
                or b + 10 >= len(delta)
                or not recent.all()
                or not delta[b + 1 : b + 11].all()
            ):
                continue
            if abs(delta[b]) <= 5 * max(np.abs(recent).max(), np.abs(delta[b + 1 : b + 11]).max()):
                continue
        after = delta[b + 1 : b + 4]
        if not after.any() or _opposite_angle_edges(values[b], values[b + 1]):
            continue
        local = max(np.abs(recent[-3:]).max(), np.abs(after).max())
        # When every channel stopped together there is no independent evidence
        # of motion during the hold. Demand a stronger restart discontinuity.
        ratio = 3 if peer_motion[a:b].any() else 5
        if abs(delta[b]) > ratio * local:
            report.fail(
                "state_freeze", **evidence, frame=first, count=count, recovery_frame=int(b + 1)
            )


def check_sensors(report, episode, arrays, dt, spec):
    state = arrays.get("state")
    strict = spec.get("require_unique_episodes")
    if state is None:
        if strict:
            report.fail(
                "missing_required_signal",
                episode=episode,
                field="state",
                check="require_unique_episodes",
            )
        return
    if not np.isfinite(state).all():
        report.constant_channels = set()
        return
    delta = np.diff(state, axis=0)
    moving = (delta != 0).any(axis=1)
    if report.constant_channels is None:
        report.constant_channels = {
            (int(j), float(state[0, j])) for j in np.flatnonzero(~delta.any(axis=0))
        }
    else:
        report.constant_channels = {
            (j, value)
            for j, value in report.constant_channels
            if j < state.shape[1] and np.all(state[:, j] == value)
        }
    if strict or np.count_nonzero(moving) >= _WINDOW:
        report.coverage["trajectory"] += 1
        key = _trajectory_key(state, arrays.get("action"))
        original = report.trajectories.setdefault(key, episode)
        if original != episode:
            emit = report.fail if strict else report.note
            emit("duplicate_trajectory", episode=episode, source_episode=original, count=len(state))

    if len(state) < 12:
        return
    if not state.any():
        report.note("zero_recording", episode=episode, field="state", frame=0, count=len(state))
        return

    # Never infer a discontinuity across a missing or misordered sample.
    if dt is not None and not np.isfinite(dt).all():
        return
    report.coverage["state_continuity"] += 1
    min_hold = max(4, 0.25 / np.median(dt) - 1e-6) if dt is not None else 5
    jumps = np.zeros(len(delta), dtype=bool)
    thresholds = {}
    for channel in range(state.shape[1]):
        steps = delta[:, channel]
        changing = np.abs(steps[steps != 0])
        if len(changing) < 10:
            continue
        # Each sensor has its own native units. Exclude repeated readings
        # from the reference so pauses cannot drive the baseline to zero.
        threshold = 4 * np.quantile(changing, 0.9)
        jumps |= np.abs(steps) > threshold
        thresholds[channel] = threshold
    replay = _replay(state, jumps)
    if replay:
        report.fail("replayed_state", episode=episode, field="state", **replay)
    for channel, threshold in thresholds.items():
        _channel(
            report,
            episode,
            channel,
            state[:, channel],
            delta[:, channel],
            threshold,
            moving,
            min_hold,
            replay,
        )
