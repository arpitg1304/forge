"""Near-duplicate detection and policy-based curation over a catalog.

`compute_dedup_edges` finds near-duplicate episode pairs from the Phase 2
embeddings (cosine over per-camera vision vectors) and records them as
``dedup_edges`` — *facts*, not verdicts. `curate` then applies a WHERE filter
plus a dedup policy and appends ``curation_labels`` (approved survivors,
rejected dedup losers).

Exact cosine uses upper-triangular blocks. Memory for similarities is bounded
by the block size, while runtime remains quadratic and matches take O(pairs).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from forge.catalog.catalog import Catalog

DEFAULT_BLOCK_SIZE = 2048
DEFAULT_THRESHOLD = 0.97
DEFAULT_POLICY = "keep-higher-quality"
_POLICIES = ("keep-higher-quality", "keep-longer", "keep-first")


@dataclass
class DedupStats:
    model_id: str
    threshold: float
    episodes: int = 0
    pairs_found: int = 0
    pairs_added: int = 0
    skipped_reason: str | None = None
    compare_seconds: float = 0.0


@dataclass
class CurateStats:
    label: str
    selected: int = 0
    approved: int = 0
    rejected: int = 0
    dedup_policy: str | None = None


def _collect_pairs(ids, vectors, threshold, block_size, pair_sim):
    """Compare each pair once per camera, retaining its best shared view."""
    for i in range(0, len(ids), block_size):
        left = vectors[i : i + block_size]
        for j in range(i, len(ids), block_size):
            right = vectors[j : j + block_size]
            with np.errstate(all="ignore"):
                sim = left @ right.T
            mask = sim >= threshold
            if i == j:
                mask = np.triu(mask, k=1)
            # Empty tiles dominate sparse catalogs. Avoid enumerating the
            # coordinates of every tile when a fast reduction suffices.
            if not mask.any():
                continue
            for x, y in zip(*np.nonzero(mask)):
                a, b = ids[i + x], ids[j + y]
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                pair_sim[key] = max(pair_sim.get(key, -1.0), min(1.0, float(sim[x, y])))


def compute_dedup_edges(
    catalog: Catalog,
    *,
    model_id: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    block_size: int = DEFAULT_BLOCK_SIZE,
    console=None,
) -> DedupStats:
    """Find near-duplicate pairs from episode embeddings; append ``dedup_edges``.

    Similarity between two episodes is the **max cosine over their shared
    cameras** (a dup on any view counts). Idempotent: pairs already recorded for
    this ``model_id`` are not re-added.
    """
    model_id = catalog._resolve_model_id(model_id)
    stats = DedupStats(model_id=model_id, threshold=threshold)

    if block_size < 1:
        raise ValueError("block_size must be positive")
    rows = catalog.sql(
        "SELECT episode_id, camera, vector FROM embeddings "
        f"WHERE model_id = '{model_id.replace(chr(39), chr(39) * 2)}' "
        "AND level = 'episode' ORDER BY camera, episode_id"
    )
    ids = rows["episode_id"].to_pylist()
    stats.episodes = len(set(ids))
    cameras = rows["camera"].to_pylist()
    pair_sim: dict[tuple[str, str], float] = {}
    start = perf_counter()
    lo = 0
    while lo < len(ids):
        hi = lo + 1
        while hi < len(ids) and cameras[hi] == cameras[lo]:
            hi += 1
        # Keep vectors in Arrow/NumPy instead of materializing Python floats.
        vectors = rows["vector"].slice(lo, hi - lo).combine_chunks()
        lengths = vectors.value_lengths().to_numpy()
        if not np.all(lengths == lengths[0]):
            raise ValueError(f"Inconsistent embedding dimensions for camera {cameras[lo]!r}")
        matrix = vectors.flatten().to_numpy().reshape(hi - lo, -1)
        # The mean of normalized frame embeddings is not generally a unit
        # vector. Normalize here so previously stored pooled vectors work too.
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix, dtype=np.float64))
        usable = np.isfinite(norms) & (norms > 0)
        unit = np.zeros_like(matrix)
        np.divide(matrix, norms[:, None], out=unit, where=usable[:, None])
        _collect_pairs(ids[lo:hi], unit, threshold, block_size, pair_sim)
        lo = hi
    stats.compare_seconds = perf_counter() - start
    stats.pairs_found = len(pair_sim)

    # Skip pairs already recorded for this model.
    existing = {
        (r["episode_a"], r["episode_b"])
        for r in catalog.sql(
            "SELECT episode_a, episode_b FROM dedup_edges "
            f"WHERE model_id = '{model_id.replace(chr(39), chr(39) * 2)}'"
        ).to_pylist()
    }

    now = datetime.now(timezone.utc)
    new_rows = [
        {
            "episode_a": a,
            "episode_b": b,
            "similarity": sim,
            "model_id": model_id,
            "method": "exact-cosine",
            "computed_at": now,
        }
        for (a, b), sim in pair_sim.items()
        if (a, b) not in existing
    ]
    if new_rows:
        catalog.add_dedup_edges(new_rows)
    stats.pairs_added = len(new_rows)
    return stats


def curate(
    catalog: Catalog,
    *,
    where: str | None = None,
    ids: list[str] | None = None,
    label: str = "approved",
    reason: str | None = None,
    reason_code: str | None = None,
    labeled_by: str = "policy:curate",
    dedup_threshold: float | None = None,
    dedup_policy: str = DEFAULT_POLICY,
) -> CurateStats:
    """Label a selection, dropping near-dup losers under a policy.

    The selection is either an explicit ``ids`` list (from ``forge search`` or
    Forge Studio) or a SQL ``where`` predicate — or both, in which case ``ids``
    is filtered by the predicate. ``ids`` are filtered to episodes that actually
    exist, so typos/stale ids never create dangling labels.

    Survivors get ``label`` (default ``approved``); if ``dedup_threshold`` is
    given, the dedup losers within the selection get ``rejected``. Appends to the
    ``curation_labels`` log (latest-row-wins), never deleting history.
    """
    if dedup_policy not in _POLICIES:
        raise ValueError(f"unknown dedup policy {dedup_policy!r}; choose {_POLICIES}")

    stats = CurateStats(label=label)

    base = (
        "SELECT e.episode_id FROM episodes e "
        "LEFT JOIN v_latest_quality q USING(episode_id)"
    )
    if ids is not None:
        # Explicit selection: keep order, de-dup, and intersect with the
        # predicate (if any) and with episodes that actually exist.
        matched = {
            r["episode_id"]
            for r in catalog.sql(base + (f" WHERE {where}" if where else "")).to_pylist()
        }
        seen: set[str] = set()
        selected = [
            e for e in ids
            if e in matched and not (e in seen or seen.add(e))
        ]
    else:
        if where:
            base += f" WHERE {where}"
        selected = [r["episode_id"] for r in catalog.sql(base).to_pylist()]
    stats.selected = len(selected)
    if not selected:
        return stats

    losers: set[str] = set()
    if dedup_threshold is not None:
        stats.dedup_policy = dedup_policy
        loser_rows = catalog.sql(
            f"SELECT episode_id FROM v_dup_losers({float(dedup_threshold)}, "
            f"'{dedup_policy}')"
        ).to_pylist()
        all_losers = {r["episode_id"] for r in loser_rows}
        losers = all_losers & set(selected)

    now = datetime.now(timezone.utc)
    rows: list[dict] = []
    for ep in selected:
        if ep in losers:
            rows.append({
                "episode_id": ep,
                "label": "rejected",
                "reason_code": "near_duplicate",
                "reason": reason or f"near-duplicate ({dedup_policy})",
                "labeled_by": f"policy:{dedup_policy}",
                "labeled_at": now,
            })
            stats.rejected += 1
        else:
            rows.append({
                "episode_id": ep,
                "label": label,
                "reason_code": reason_code or (
                    "explicit_selection" if ids is not None else "filter_match" if where else "all_episodes"
                ),
                "reason": reason,
                "labeled_by": labeled_by,
                "labeled_at": now,
            })
            stats.approved += 1

    catalog.add_curation_labels(rows)
    return stats
