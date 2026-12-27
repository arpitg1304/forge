"""Detect changes in raw position streams without inferring task outcomes."""

from __future__ import annotations

from bisect import bisect_right

import numpy as np

from forge.quality.diagnostics import indices
from forge.segment.config import SegmentConfig
from forge.segment.models import SegmentEvent


def _gripper_events(values, times, ends, channel, polarity, delta):
    # Bound both the reference and the excursion with sustained windows.
    # A single outlier can neither trigger a cut nor seed a false reversal.
    low = high = None
    direction = 0
    for start, end in enumerate(ends):
        if end >= len(times):
            break
        window = values[start : end + 1]
        bottom = start + int(window.argmin())
        top = start + int(window.argmax())
        if low is None or values[top] <= values[low]:
            low = top
        if high is None or values[bottom] >= values[high]:
            high = bottom

        if direction != 1 and values[bottom] - values[low] >= delta:
            direction, reference, high = 1, low, bottom
        elif direction != -1 and values[high] - values[top] >= delta:
            direction, reference, low = -1, high, top
        else:
            continue

        if polarity:
            opening = (direction == 1) == (polarity == "open-high")
            kind = "gripper_opening" if opening else "gripper_closing"
        else:
            kind = "gripper_rising" if direction == 1 else "gripper_falling"
        yield SegmentEvent(
            kind=kind,
            frame=start,
            confirmed_frame=int(end),
            time_seconds=float(times[start]),
            channels=[channel],
            value=float(values[start]),
            threshold=delta,
            baseline=float(values[reference]),
            baseline_frame=reference,
        )


def motion_speed(positions, times, window):
    """Return interval RMS speeds and the extra frames needed on either side."""
    steps = np.diff(times)
    radius = 0
    if window:
        # Odd span centered on each interval. Measure elapsed time directly,
        # including at the two ends where the support must be truncated.
        half_steps = window / (2 * float(np.median(steps)))
        radius = int(min(len(steps), half_steps + 1e-6))
    if radius:
        i = np.arange(len(steps))
        left = np.maximum(0, i - radius)
        right = np.minimum(len(steps), i + 1 + radius)
        velocity = (positions[right] - positions[left]) / (times[right] - times[left])[:, None]
    else:
        velocity = np.diff(positions, axis=0) / steps[:, None]
    return np.sqrt(np.mean(velocity**2, axis=1)), radius


def _motion_events(signal, times, channels, config):
    speed, radius = motion_speed(signal[:, channels], times, config.motion_window)
    moving = speed >= config.motion_threshold
    # A speed sample at i covers the interval from frame i to i+1.
    state = None
    tolerance = min(1e-6, config.debounce * 1e-4)
    changes = np.flatnonzero(np.diff(moving)) + 1
    for start, end in zip(np.r_[0, changes], np.r_[changes, len(moving)], strict=True):
        if times[end] - times[start] + tolerance < config.debounce:
            continue
        active = bool(moving[start])
        if state is not None and state != active:
            confirmed = np.searchsorted(times, times[start] + config.debounce - tolerance)
            yield SegmentEvent(
                kind="motion_started" if active else "pause_started",
                frame=int(start),
                confirmed_frame=min(len(times) - 1, int(confirmed) + radius),
                time_seconds=float(times[start]),
                channels=channels,
                value=float(speed[start]),
                threshold=config.motion_threshold,
            )
        state = active


def detect_events(
    signal: np.ndarray, times: np.ndarray, config: SegmentConfig
) -> list[SegmentEvent]:
    """Use explicit channels of the selected signal. Times are frame starts in seconds."""
    dims = indices(config.gripper_dims, signal.shape[1], "gripper_dims")
    events = []
    if len(times) > 2 and np.max(np.diff(times)) > 3 * np.median(np.diff(times)):
        raise ValueError("Timestamp gap exceeds three median steps, cannot confirm events")
    if config.method in ("motion", "hybrid"):
        channels = [i for i in range(signal.shape[1]) if i not in dims]
        if not channels:
            raise ValueError("Motion detection needs at least one non-gripper channel")
        if len(times) > 1:
            events.extend(_motion_events(signal, times, channels, config))
    if config.method in ("gripper", "hybrid"):
        tolerance = min(1e-6, config.debounce * 1e-4)
        ends = np.searchsorted(times, times + config.debounce - tolerance)
        for i, channel in enumerate(dims):
            polarity = config.gripper_polarity[i] if config.gripper_polarity else None
            events.extend(
                _gripper_events(
                    signal[:, channel], times, ends, channel, polarity, config.gripper_delta
                )
            )
    return sorted(events, key=lambda event: event.frame)


def event_cuts(events, edges, config):
    """Reserve room for gripper transitions before filling gaps with motion cuts."""
    n = len(edges) - 1
    if n < config.min_frames:
        return []

    def fits(a, b):
        if config.min_duration is not None:
            return edges[b] - edges[a] + 1e-6 >= config.min_duration and b > a
        return b - a >= config.min_segment_length

    grippers = [0]
    for event in events:
        if (
            event.kind.startswith("gripper_")
            and fits(grippers[-1], event.frame)
            and fits(event.frame, n)
        ):
            grippers.append(event.frame)
    grippers.append(n)
    cuts = set(grippers[1:-1])
    last_motion = 0
    for event in events:
        if event.kind.startswith("gripper_"):
            continue
        i = bisect_right(grippers, event.frame)
        if fits(max(last_motion, grippers[i - 1]), event.frame) and fits(event.frame, grippers[i]):
            cuts.add(event.frame)
            last_motion = event.frame
    for event in events:
        event.used_as_cut = event.frame in cuts
    return sorted(cuts)
