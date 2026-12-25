"""Embedding backfill pipeline: catalog episodes -> vectors -> rows.

Reads the episodes already registered in a catalog, re-opens their source
datasets with the existing Forge readers, samples frames, and runs an embedding
model to produce per-camera episode vectors plus an instruction (text) vector.
Rows are keyed back to the catalog by ``content_hash`` (the stable identity) and
committed through the catalog writer.

Idempotent: episodes already embedded for the target ``model_id`` are skipped,
so re-running is a no-op and re-embedding with a new model appends. Reuses the
ingest content-hash, the readers, ``forge.io`` for cloud sources, and the
catalog commit machinery — nothing is reimplemented here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from forge.catalog.ingest import _episode_content_hash, _resolve_source

if TYPE_CHECKING:
    from rich.console import Console

    from forge.catalog.catalog import Catalog


@dataclass
class EmbedStats:
    """Outcome of an embed run."""

    model_id: str
    embedded: int = 0
    skipped: int = 0
    failed: int = 0
    decoded_images: int = 0
    decode_seconds: float = 0.0
    vision_seconds: float = 0.0
    vision_calls: int = 0
    vision_rows: int = 0
    text_rows: int = 0
    sources: list[str] = field(default_factory=list)


@dataclass
class _Sample:
    eid: str
    camera: str | None = None
    image: np.ndarray | None = None
    instruction: str | None = None
    last: bool = False
    failed: bool = False


def _samples(reader, path, todo, wanted, fps, sample_hz, cameras, stats):
    """Produce ordered samples and an end marker even for text-only episodes."""
    from forge.embed.sampling import sample_frame_indices

    for episode in reader.read_episodes(path):
        eid = None
        try:
            frames = episode.load_frames()
            key = _episode_content_hash(episode, frames)
            if key not in wanted:
                continue
            wanted.remove(key)
            eid = todo[key]
            idx = sample_frame_indices(len(frames), episode.fps or fps, target_hz=sample_hz)
            views = frames[idx[0]].images if idx else {}
            for camera in views:
                if cameras is not None and camera not in cameras:
                    continue
                for i in idx:
                    lazy = frames[i].images.get(camera)
                    if lazy is None:
                        continue
                    start = perf_counter()
                    image = lazy.load()
                    lazy.clear_cache()
                    stats.decode_seconds += perf_counter() - start
                    stats.decoded_images += 1
                    yield _Sample(eid, camera, image)
            yield _Sample(eid, instruction=episode.language_instruction, last=True)
        except Exception:
            if eid is not None:
                yield _Sample(eid, last=True, failed=True)
            else:
                stats.failed += 1
        finally:
            episode.clear_cache()
        if not wanted:
            break


def _batches(samples, limit):
    """With no limit retain the original one-camera-per-call behavior."""
    batch = []
    count = 0
    for item in samples:
        if batch and not limit and (item.last or item.camera != batch[-1].camera):
            yield batch
            batch, count = [], 0
        batch.append(item)
        count += item.image is not None
        if (limit and (count == limit or len(batch) >= 2 * limit)) or (not limit and item.last):
            yield batch
            batch, count = [], 0
    if batch:
        yield batch


def _lookahead(batches, enabled):
    if not enabled:
        yield from batches
        return
    from concurrent.futures import ThreadPoolExecutor

    # The same worker owns all reader iteration and image decoding. Only the
    # caller uses the model and catalog. At most one batch waits ahead.
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(next, batches, None)
        while (batch := future.result()) is not None:
            future = worker.submit(next, batches, None)
            yield batch


def _encode(model, items, stats):
    images = [s.image for s in items if s.image is not None]
    if not images:
        return []
    started = perf_counter()
    stats.vision_calls += 1
    try:
        vectors = np.asarray(model.embed_images(images))
        if vectors.shape != (len(images), model.dim) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding batch")
        return vectors
    finally:
        stats.vision_seconds += perf_counter() - started


def _encoded_samples(model, batch, stats):
    from itertools import groupby

    try:
        vectors = iter(_encode(model, batch, stats))
    except Exception:
        # Retry mixed batches by episode. Never commit partial camera rows.
        mixed = len({item.eid for item in batch}) > 1
        for _, group in groupby(batch, key=lambda item: item.eid):
            items = list(group)
            if mixed:
                yield from _encoded_samples(model, items, stats)
            else:
                for item in items:
                    item.failed = True
                    yield item, None
        return
    for item in batch:
        yield item, next(vectors) if item.image is not None else None


def embed_catalog(
    catalog: Catalog,
    *,
    model_name: str | None = None,
    device: str = "auto",
    cameras: list[str] | None = None,
    sample_hz: float = 1.0,
    pooling: str = "mean",
    batch_size: int = 64,
    image_batch_size: int | None = None,
    prefetch: bool = False,
    console: Console | None = None,
) -> EmbedStats:
    """Compute and store embeddings for every not-yet-embedded catalog episode."""
    from forge.embed import get_model
    from forge.embed.sampling import pool
    from forge.formats.registry import FormatRegistry

    if image_batch_size is not None and image_batch_size < 1:
        raise ValueError("image_batch_size must be positive")
    model = get_model(model_name, device=device)
    model_id = model.model_id
    stats = EmbedStats(model_id=model_id)

    already = catalog.embedded_episode_ids(model_id)
    episodes = catalog.sql("SELECT episode_id, content_hash, source_uri FROM episodes").to_pylist()

    # content_hash -> catalog episode_id, for the episodes still needing vectors.
    todo: dict[str, str] = {}
    by_source: dict[str, list[str]] = defaultdict(list)
    for row in episodes:
        if row["episode_id"] in already:
            stats.skipped += 1
            continue
        todo[row["content_hash"]] = row["episode_id"]
        by_source[row["source_uri"]].append(row["content_hash"])
    stats.sources = sorted(by_source)

    staged: list[dict] = []

    progress = None
    task = None
    if console is not None:
        try:
            from rich.progress import (
                BarColumn,
                MofNCompleteColumn,
                Progress,
                SpinnerColumn,
                TextColumn,
            )

            progress = Progress(
                SpinnerColumn(),
                TextColumn("[cyan]Embedding[/cyan]"),
                BarColumn(),
                MofNCompleteColumn(),
                console=console,
            )
            task = progress.add_task("embed", total=len(todo))
            progress.start()
        except Exception:
            progress = None

    def _flush() -> None:
        if staged:
            catalog.add_embeddings(list(staged))
            staged.clear()

    try:
        for source_uri, hashes in by_source.items():
            wanted = set(hashes)
            try:
                path = _resolve_source(source_uri)
                reader = FormatRegistry.get_reader(FormatRegistry.detect_format(path))
                try:
                    fps = reader.inspect(path).inferred_fps
                except Exception:
                    fps = None
                samples = _samples(reader, path, todo, wanted, fps, sample_hz, cameras, stats)
                batches = _lookahead(_batches(samples, image_batch_size), prefetch)
                vectors = defaultdict(list)
                failed = False
                for batch in batches:
                    for item, vector in _encoded_samples(model, batch, stats):
                        failed |= item.failed
                        if vector is not None:
                            vectors[item.camera].append(vector)
                        if not item.last:
                            continue
                        if progress is not None:
                            progress.advance(task)
                        if failed:
                            stats.failed += 1
                            failed = False
                            vectors.clear()
                            continue
                        now = datetime.now(timezone.utc)
                        rows = [
                            _emb_row(
                                item.eid,
                                model_id,
                                "episode",
                                cam,
                                pooling,
                                model.dim,
                                pool(np.stack(seq), pooling),
                                len(seq),
                                now,
                            )
                            for cam, seq in vectors.items()
                        ]
                        vectors.clear()
                        stats.vision_rows += len(rows)
                        if item.instruction and model.supports_text:
                            try:
                                text = model.embed_text([item.instruction])[0]
                                rows.append(
                                    _emb_row(
                                        item.eid,
                                        model_id,
                                        "instruction",
                                        None,
                                        "none",
                                        model.dim,
                                        text,
                                        None,
                                        now,
                                    )
                                )
                                stats.text_rows += 1
                            except Exception:
                                pass  # Text failure must not discard good vision vectors.
                        if rows:
                            staged.extend(rows)
                            stats.embedded += 1
                            if len({r["episode_id"] for r in staged}) >= batch_size:
                                _flush()
            except Exception:
                stats.failed += 1
            else:
                stats.failed += len(wanted)
        _flush()
    finally:
        if progress is not None:
            progress.stop()

    return stats


def _emb_row(episode_id, model_id, level, camera, pooling, dim, vector, n_sampled, now) -> dict:
    return {
        "episode_id": episode_id,
        "model_id": model_id,
        "level": level,
        "camera": camera,
        "pooling": pooling,
        "dim": int(dim),
        "vector": np.asarray(vector, dtype=np.float32).tolist(),
        "num_frames_sampled": int(n_sampled) if n_sampled is not None else None,
        "computed_at": now,
    }
