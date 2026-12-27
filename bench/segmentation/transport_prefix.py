"""First supported transport in a manually initialized, fixed-camera clip."""

import numpy as np

from .object_motion import movement, track

# First three DROID state columns are used as an XYZ proxy. ALOHA uses arm joints.
ARMS = {
    "droid_100": (0, 3, 6, 0.002),
    "aloha_mobile_shrimp": (7, 13, 13, 0.01),
    "aloha_mobile_cabinet": (0, 6, 6, 0.01),
    "aloha_static_coffee": (0, 6, 6, 0.01),
}


def evidence(tracks, frames, fps, width, state, arm, grip, target):
    """Use only frames before loss. Return episode-independent, native clip offsets."""
    frames = np.asarray(frames)
    if (
        fps <= 0
        or width <= 0
        or not len(frames)
        or frames[0] != 0
        or not np.issubdtype(frames.dtype, np.integer)
        or np.any(np.diff(frames) <= 0)
        or frames[-1] >= len(state)
        or not np.isfinite(state).all()
    ):
        raise ValueError("Invalid frame clock or sensor array")
    start, stop, jaw, min_travel = ARMS[arm]
    if state.ndim != 2 or state.shape[1] != (7 if arm == "droid_100" else 14):
        raise ValueError("Unexpected state layout")
    lost = tracks["lost"]
    xy = tracks["xy"]
    n = len(xy["pod"])
    if n != (len(frames) if lost is None else lost) or len(xy["gripper"]) != n:
        raise ValueError("Track length differs from first loss")
    # Compare endpoints approximately 160 ms apart at the actual sampling cadence.
    stride = max(2, round(0.16 * fps / np.mean(np.diff(frames)))) if len(frames) > 1 else 2
    out = dict(lost=None if lost is None else int(frames[lost]), events=[])
    if n <= stride:
        return out
    left = frames[: n - stride]
    right = frames[stride:n]
    travel = movement(dict(xy, background=np.zeros((n, 2))), stride)
    speed = travel * fps / ((right - left) * width)
    # A single jump must not qualify as sustained travel. Allow repeated images.
    pos = np.asarray(xy["pod"])
    delta = pos[stride:] - pos[:-stride]
    before = pos[stride // 2 : n - stride + stride // 2] - pos[:-stride]
    progress = (delta * before).sum(axis=1) / np.maximum((delta * delta).sum(axis=1), 1e-12)
    # Require approximate proximity, without interpreting overlap as a grasp.
    sizes = np.asarray([grip, target])
    extent = (sizes[:, 2:] - sizes[:, :2]).sum(axis=0) / 2
    gap = np.maximum(0, np.abs(pos - xy["gripper"]) - extent)
    near = np.linalg.norm(gap, axis=1) <= 0.04 * width
    closure = state[:, jaw] if arm == "droid_100" else 1 - state[:, jaw]
    travel = np.linalg.norm(state[right, start:stop] - state[left, start:stop], axis=1)
    for i in np.flatnonzero((speed > 0) & (progress >= 0.1) & (progress <= 0.9)):
        end = int(right[i])
        out["events"].append(
            dict(
                frame=int((left[i] + end) // 2),
                confirmed=end,
                speed=float(speed[i]),
                nearby=bool(near[i + stride]),
                closed=bool(closure[end] >= 0.15),
                moving=bool(travel[i] >= min_travel),
            )
        )
    return out


def decide(trace, threshold, *, gate="near", require_full=False, half=False):
    """A later loss never counts as proof of a quiet clip."""
    if gate not in ("none", "jaw", "both", "near") or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid gate or threshold")
    lost = trace["lost"]
    if not require_full or lost is None:
        if half:
            # Offline comparator. Its relative cutoff needs the whole surviving prefix.
            peak = max(
                (
                    e["speed"]
                    for e in trace["events"]
                    if e["closed"] and e["moving"] and e["nearby"]
                ),
                default=0,
            )
            threshold = max(threshold, peak / 2)
        for event in trace["events"]:
            if (
                event["speed"] < threshold
                or (gate != "none" and not event["closed"])
                or (gate in ("both", "near") and not event["moving"])
                or (gate == "near" and not event["nearby"])
            ):
                continue
            if lost is not None and event["confirmed"] >= lost:
                raise ValueError("Evidence extends beyond track")
            return dict(
                frame=event["frame"], confirmed=event["confirmed"], lost=lost, status="onset"
            )
    return dict(
        frame=None, confirmed=None, lost=lost, status="lost" if lost is not None else "quiet"
    )


def detect(rgb, fps, grip, target, state, arm, threshold):
    """Native-rate CPU detector. Boxes are xyxy, right and bottom exclusive."""
    if len(rgb) != len(state):
        raise ValueError("Expected one state per frame")
    observations = track(rgb, grip, target, reference=False, spacing=2)
    trace = evidence(observations, np.arange(len(rgb)), fps, rgb.shape[2], state, arm, grip, target)
    return decide(trace, threshold)
