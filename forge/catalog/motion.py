"""Conservative verification of visual matches using recorded state sequences."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_ERROR = 0.05
NOISE_LIMIT = 0.075
MIN_OVERLAP = 0.75


@dataclass
class Trace:
    state: np.ndarray
    fps: float


def trace(frames, fps):
    """Require regular, finite observations. Missing evidence never confirms a copy."""
    if len(frames) < 16 or not fps or not np.isfinite(fps) or fps <= 0:
        return None
    if any(f.state is None for f in frames):
        return None
    try:
        state = np.stack([f.state for f in frames]).astype(float)
        times = np.array([f.timestamp for f in frames], dtype=float)
    except (ValueError, TypeError):
        return None
    if state.ndim != 2 or not np.isfinite(state).all():
        return None
    if not np.allclose(np.diff(times) * fps, 1, atol=0.1):
        return None
    return Trace(state, fps)


def _aligned_residual(left, right):
    """Screen offsets on a grid, then verify the best alignment at every frame."""
    if left is None or right is None or not np.isclose(left.fps, right.fps):
        return None
    short, long = sorted((left.state, right.state), key=len)
    if short.shape[1] != long.shape[1] or len(short) < MIN_OVERLAP * len(long):
        return None
    idx = np.linspace(0, len(short) - 1, min(64, len(short))).round().astype(int)
    query = short[idx]
    # Only compare channels with observable motion on both sides. Do not
    # center the traces: a different absolute pose is evidence against a copy.
    scale = np.std(query, axis=0)
    active = scale > 1e-6
    if active.sum() < 2:
        return None
    best = np.inf
    offset = None
    for start in range(0, len(long) - len(short) + 1, 128):
        offsets = np.arange(start, min(start + 128, len(long) - len(short) + 1))
        samples = long[offsets[:, None] + idx]
        reference_scale = samples.std(axis=1)
        # Include channels that move on either side, so one-sided motion
        # cannot be hidden by a flat query channel.
        denom = np.maximum(scale, reference_scale)
        moving = denom > 1e-6
        residual = (samples - query) / np.maximum(denom[:, None, :], 1e-6)
        error = np.sqrt((residual**2).mean(axis=1))
        eligible = ((reference_scale > 1e-6) & active).sum(axis=1) >= 2
        scores = np.where(eligible, np.where(moving, error, 0).max(axis=1), np.inf)
        index = int(scores.argmin())
        if scores[index] < best:
            best = scores[index]
            offset = int(offsets[index])
    if offset is None:
        return None
    # A short excursion between sampled points must still count. Also
    # distinguish different constant channels, e.g. different gripper states.
    reference = long[offset : offset + len(short)]
    denom = np.maximum(short.std(axis=0), reference.std(axis=0))
    residual = (reference - short) / np.maximum(denom, 1e-6)
    return residual, denom


def alignment_error(left, right):
    aligned = _aligned_residual(left, right)
    if aligned is None:
        return None
    residual, _ = aligned
    return float(np.sqrt(np.mean(residual**2, axis=0)).max())


def motion_match(left, right, *, allow_noise=False):
    """Return the raw error and decision, keeping the strict default intact."""
    aligned = _aligned_residual(left, right)
    if aligned is None:
        return None, False
    residual, denom = aligned
    rms = np.sqrt(np.mean(residual**2, axis=0))
    error = float(rms.max())
    if error <= MAX_ERROR:
        return error, True
    if not allow_noise or error > 2 * NOISE_LIMIT or len(residual) < 64:
        return error, False
    if error > NOISE_LIMIT:
        # Cropping can discard much of a joint's range. Bound the resulting
        # allowance by both the original motion and twice the aligned scale.
        if len(left.state) == len(right.state):
            return error, False
        full = max((left.state, right.state), key=len).std(axis=0)
        scale = np.maximum(denom, 1e-6)
        if np.any(rms * scale > NOISE_LIMIT * np.maximum(scale, full)):
            return error, False
    # Only relax the threshold for diffuse, approximately uncorrelated errors.
    # Large persistent offsets, isolated glitches and drift are contrary evidence.
    selected = rms > MAX_ERROR
    z = residual[:, selected] / rms[selected]
    tolerance = 4 / np.sqrt(len(z))
    accepted = (
        np.abs(z).max() <= 5
        and np.abs(z.mean(axis=0)).max() <= tolerance
        and np.abs((z[1:] * z[:-1]).mean(axis=0)).max() <= tolerance
    )
    return error, bool(accepted)


def read_traces(rows):
    """Read local sources once. Match the original ingest fingerprint before use."""
    from forge.catalog.ingest import _episode_content_hash
    from forge.formats.registry import FormatRegistry
    from forge.io import is_remote_uri

    sources = defaultdict(dict)
    for row in rows:
        uri = row["source_uri"]
        if is_remote_uri(uri) or "://" in uri:
            raise ValueError("Motion verification requires local dataset paths")
        sources[uri][row["content_hash"]] = row
    traces = {}
    for uri, wanted in sources.items():
        path = Path(uri)
        reader = FormatRegistry.get_reader(FormatRegistry.detect_format(path))
        for episode in reader.read_episodes(path):
            try:
                frames = episode.load_frames()
                row = wanted.pop(_episode_content_hash(episode, frames), None)
                if row:
                    traces[row["episode_id"]] = trace(frames, row["fps"])
            finally:
                episode.clear_cache()
            if not wanted:
                break
        if wanted:
            raise ValueError(f"{len(wanted)} catalog episodes missing or changed in {uri}")
    return traces


def verify(catalog, candidates, policy, *, allow_noise=False):
    """Keep the preferred episode and verify each loser against a retained winner."""
    ids = {eid for pair in candidates for eid in pair}
    if not ids:
        return [], 0
    order = {
        "keep-first": "e.ingested_at ASC",
        "keep-longer": "e.num_frames DESC",
        "keep-higher-quality": "q.overall_score DESC NULLS LAST",
    }[policy]
    rows = catalog.sql(
        "SELECT e.episode_id, e.content_hash, e.source_uri, e.robot, e.fps "
        "FROM episodes e LEFT JOIN v_latest_quality q USING(episode_id) "
        f"ORDER BY {order}, e.episode_id"
    ).to_pylist()
    rows = {r["episode_id"]: r for r in rows if r["episode_id"] in ids}
    if rows.keys() != ids:
        raise ValueError("Motion verification requires registered episodes")
    traces = read_traces(rows.values())
    adjacent = defaultdict(set)
    for a, b in candidates:
        adjacent[a].add(b)
        adjacent[b].add(a)
    rejected = set()
    matches = []
    unavailable = 0
    for winner in rows:
        if winner in rejected:
            continue
        for other in sorted(adjacent.pop(winner)):
            if other in rejected or other not in adjacent:
                continue
            a, b = rows[winner], rows[other]
            if a["robot"] != b["robot"]:
                unavailable += 1
                continue
            error, accepted = motion_match(
                traces[winner], traces[other], allow_noise=allow_noise
            )
            if error is None:
                unavailable += 1
            elif accepted:
                rejected.add(other)
                matches.append(
                    dict(
                        keep=winner,
                        reject=other,
                        error=error,
                        cosine=candidates[tuple(sorted((winner, other)))],
                    )
                )
    return matches, unavailable
