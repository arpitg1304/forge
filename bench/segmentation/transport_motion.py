"""Offline controls for camera translation and first sustained transport."""

import numpy as np

from .object_motion import _step, movement, track


def consensus(delta, cells, width):
    """One vote per grid cell. Reject spatially concentrated or split votes."""
    active = np.unique(cells)
    if len(active) < 4:
        return None
    votes = np.array([np.median(delta[cells == cell], axis=0) for cell in active])
    center = np.median(votes, axis=0)
    agrees = np.linalg.norm(votes - center, axis=1) <= max(0.5, width / 640)
    support = active[agrees]
    if (
        len(support) < 4
        or 2 * len(support) <= len(active)
        or len(set(support // 4)) < 2
        or len(set(support % 4)) < 2
    ):
        return None
    return np.median(votes[agrees], axis=0)


def camera(frames, *excluded):
    """Track scene corners outside the initial boxes. Fall back to zero per weak step."""
    import cv2

    prev = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    h, w = prev.shape
    mask = np.full_like(prev, 255)
    pad = round(w * 0.03)
    for x, y, r, b in excluded:
        mask[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad] = 0
    seeds = cv2.goodFeaturesToTrack(prev, 240, 0.01, 5, mask=mask)
    points = np.empty((0, 2), np.float32) if seeds is None else seeds.reshape(-1, 2)
    cells = (points[:, 0] * 4 // w + 4 * (points[:, 1] * 3 // h)).astype(int)
    path = np.zeros((len(frames), 2))
    fallback = []
    for i, frame in enumerate(frames[1:], 1):
        step = None
        if len(points) >= 4:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            new, valid = _step(prev, gray, points)
            cells = cells[valid]
            step = consensus(new - points[valid], cells, w)
            prev, points = gray, new
        path[i] = path[i - 1]
        if step is None:
            fallback.append(i)
        else:
            path[i] += step
    return path.tolist(), fallback


def strengths(xy, fps, width):
    """Return restart strength and the weakest shared step over at least 100 ms."""
    w = round(0.16 * fps)
    motion = movement(xy, w)
    restart = np.maximum(0, motion[w:] - motion[:-w]) * (fps / (w * width))
    restart = np.pad(restart, (w, w - 1))
    steps = movement(xy, 1) * (fps / width)
    duration = int(np.ceil(0.1 * fps))
    hold = np.lib.stride_tricks.sliding_window_view(steps, duration).min(axis=1)
    return restart, np.pad(hold, (0, duration - 1))


def observe(frames, fps, gripper, box=None):
    """Separate camera support from foreground survival for both new controls."""
    width = frames.shape[2]
    old = track(frames, gripper, box)
    front = track(frames, gripper, box, reference=False)
    path, fallback = camera(frames, gripper, *([] if box is None else [box]))
    result = {}
    for ref, tracks, bg in [
        ("top", old, old["xy"]["background"]),
        ("fixed", front, np.zeros((len(frames), 2))),
        ("grid", front, path),
    ]:
        if tracks["lost"] is not None:
            restart = hold = np.zeros(len(frames) - 1)
        else:
            restart, hold = strengths(dict(tracks["xy"], background=bg), fps, width)
        for name, values in [("peak", restart), ("first", hold)]:
            result[f"{ref}_{name}"] = dict(scores=values.tolist(), tracks={"lost": tracks["lost"]})
    return result, dict(width=width, foreground=front, background=path, fallback=fallback)
