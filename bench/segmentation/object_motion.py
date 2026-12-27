"""Offline, manually initialized CPU controls for the coffee transport study."""

import numpy as np

from forge.segment.video import pixel_change

WINDOW = 8
MIN_POINTS = 3


def _seed(gray, box, spacing=4):
    import cv2

    x, y, right, bottom = box
    if not (0 <= x < right <= gray.shape[1] and 0 <= y < bottom <= gray.shape[0]):
        raise ValueError("Box outside image")
    mask = np.zeros_like(gray)
    mask[y:bottom, x:right] = 255
    points = cv2.goodFeaturesToTrack(gray, 48, 0.01, spacing, mask=mask)
    if points is None:
        return np.empty((0, 2), dtype=np.float32)
    return points.reshape(-1, 2)


def _step(prev, gray, points):
    import cv2

    settings = dict(winSize=(15, 15), maxLevel=2)
    nxt, forward, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, **settings)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, **settings)
    valid = (forward.ravel() == 1) & (reverse.ravel() == 1)
    valid &= np.linalg.norm(back - points, axis=1) <= 1
    valid &= ((nxt >= 0) & (nxt < gray.shape[::-1])).all(axis=1)
    return nxt[valid], valid


def track(frames, gripper, pod=None, *, reference=True, spacing=4):
    """Return median displacement from original point identities and survival counts.

    By default the coffee machine above the workspace is the reference.
    Disable it to estimate camera motion separately. Never re-seed.
    """
    import cv2

    prev = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    h, w = prev.shape
    boxes = dict(background=(0, 0, w, h // 4)) if reference else {}
    boxes["gripper"] = gripper
    if pod is not None:
        boxes["pod"] = pod
    seeds = [_seed(prev, box, spacing) for box in boxes.values()]
    ids = np.repeat(np.arange(len(boxes)), [len(p) for p in seeds])
    origin = points = np.concatenate(seeds)
    xy = {name: [] for name in boxes}
    counts = {name: [] for name in boxes}
    for i, frame in enumerate(frames):
        if i:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            points, valid = _step(prev, gray, points)
            ids, origin, prev = ids[valid], origin[valid], gray
        for j, name in enumerate(boxes):
            counts[name].append(int(np.sum(ids == j)))
        if any(ns[-1] < MIN_POINTS for ns in counts.values()):
            return dict(xy=xy, counts=counts, lost=i)
        for j, (name, box) in enumerate(boxes.items()):
            center = np.reshape(box, (2, 2)).mean(axis=0)
            delta = np.median((points - origin)[ids == j], axis=0)
            xy[name].append((center + delta).tolist())
    return dict(xy=xy, counts=counts, lost=None)


def movement(xy, window=WINDOW):
    """Window displacement, gated by agreement in direction for two boxes."""
    bg = np.asarray(xy["background"])

    def vector(name):
        pos = np.asarray(xy[name]) - bg
        return pos[window:] - pos[:-window]

    g = vector("gripper")
    speed = np.linalg.norm(g, axis=1)
    if "pod" not in xy:
        return speed
    p = vector("pod")
    # min(lengths) * positive cosine. Stationary and opposing motion give zero.
    denom = np.maximum(speed, np.linalg.norm(p, axis=1))
    return np.maximum(0, (g * p).sum(axis=1)) / np.maximum(denom, 1e-9)


def extract(frames, gripper=None, pod=None, *, window=WINDOW):
    """One restart score per adjacent image pair, indexed by its first frame."""
    if window < 1 or len(frames) < 2 * window + 1:
        raise ValueError("Too few frames for a restart")
    tracks = None
    if gripper is None:
        if pod is not None:
            raise ValueError("Pod tracking needs a gripper box")
        flow = pixel_change(frames, "residual")
        motion = np.convolve(flow, np.ones(window), mode="valid")
    else:
        tracks = track(frames, gripper, pod)
        motion = movement(tracks["xy"], window) if tracks["lost"] is None else None
    scores = np.zeros(len(frames) - 1)
    peak = None
    if motion is not None:
        scores[window : len(frames) - window] = np.maximum(0, motion[window:] - motion[:-window])
        if scores.max() > 0:
            peak = int(scores.argmax())
    return dict(scores=scores.tolist(), peak=peak, tracks=tracks)
