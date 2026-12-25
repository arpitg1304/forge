"""Compare warm-model catalog embedding paths in alternating order."""

import argparse
import json
import platform
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from bench.perceptual import MODEL_REVISION
from bench.run import positive
from forge.catalog import Catalog
from forge.catalog.dedup import compute_dedup_edges
from forge.catalog.embed import embed_catalog
from forge.catalog.ingest import ingest
from forge.embed import get_model


def cosine_change(rows, vectors, baseline):
    changes = []
    for cam in {r["camera"] for r in rows if r["level"] == "episode"}:
        selected = [r["level"] == "episode" and r["camera"] == cam for r in rows]

        def cosine(x):
            x = x[selected]
            x = x / np.linalg.norm(x, axis=1, keepdims=True)
            return np.einsum("ik,jk->ij", x, x)

        changes.append(float(np.max(np.abs(cosine(vectors) - cosine(baseline)))))
    return max(changes)


def compare(source, device, episodes, batch, hz, probe_fp16=False):
    import torch
    import transformers

    from forge.formats.lerobot_v3 import reader

    model = get_model("siglip-so400m", device=device, revision=MODEL_REVISION)
    model.embed_images([np.zeros((180, 320, 3), dtype=np.uint8)])
    runs = []
    reference = None
    sizes = (batch, batch, batch) if probe_fp16 else (None, batch, batch, None)
    for trial, size in enumerate(sizes):
        half = probe_fp16 and trial > 0
        if probe_fp16 and trial == 1:
            # Only in this temporary benchmark. Never write half precision
            # rows into a user's full precision catalog.
            model._model.vision_model.half()
            model.embed_images([np.zeros((180, 320, 3), dtype=np.uint8)])

        with tempfile.TemporaryDirectory() as temp:
            cat = Catalog.init(str(Path(temp) / "catalog"))
            if ingest([str(source)], cat, limit=episodes, strict=True).ingested != episodes:
                raise ValueError("Expected distinct episodes")
            # The reader memoizes decoded frames globally. Start each timed
            # run with fresh decoders, without disturbing other open readers.
            with (
                patch.object(reader, "_video_cache", {}),
                patch("forge.embed.get_model", return_value=model),
            ):
                started = perf_counter()
                stats = embed_catalog(cat, sample_hz=hz, image_batch_size=size, prefetch=bool(size))
                elapsed = perf_counter() - started
                for cache in reader._video_cache.values():
                    cache.close()
            if stats.failed or stats.embedded != episodes or not stats.vision_rows:
                raise RuntimeError(stats)
            rows = cat.sql(
                "SELECT content_hash, level, camera, num_frames_sampled, vector "
                "FROM embeddings JOIN episodes USING (episode_id) "
                "ORDER BY content_hash, level, camera"
            ).to_pylist()
            keys = [
                (r["content_hash"], r["level"], r["camera"], r["num_frames_sampled"]) for r in rows
            ]
            vectors = np.array([r["vector"] for r in rows])
            compute_dedup_edges(cat, threshold=0.97)
            pairs = sorted(
                sorted([r["a"], r["b"]])
                for r in cat.sql(
                    "SELECT a.content_hash a, b.content_hash b FROM dedup_edges d "
                    "JOIN episodes a ON a.episode_id=d.episode_a JOIN episodes b ON b.episode_id=d.episode_b"
                ).to_pylist()
            )
            if reference is None:
                reference = keys, vectors, pairs
            if keys != reference[0] or (not probe_fp16 and pairs != reference[2]):
                raise RuntimeError("Embedding coverage or 0.97 decisions changed")
            diff = float(np.abs(vectors - reference[1]).max())
            if not np.isfinite(diff) or (not half and diff > 1e-4):
                raise RuntimeError(f"Embedding difference {diff}")
            extra = {}
            if probe_fp16:
                extra = dict(
                    vision_dtype="fp16" if half else "fp32",
                    max_cosine_change=cosine_change(rows, vectors, reference[1]),
                    changed_pairs=len(set(map(tuple, pairs)) ^ set(map(tuple, reference[2]))),
                )
            runs.append(
                dict(
                    image_batch_size=size,
                    prefetch=bool(size),
                    elapsed_seconds=elapsed,
                    vision_seconds=stats.vision_seconds,
                    decode_seconds=stats.decode_seconds,
                    vision_calls=stats.vision_calls,
                    images=stats.decoded_images,
                    vision_rows=stats.vision_rows,
                    text_rows=stats.text_rows,
                    images_per_second=stats.decoded_images / elapsed,
                    max_abs_error=diff,
                    pairs_at_097=len(pairs),
                    **extra,
                )
            )
    return dict(
        snapshot=source.name,
        platform=platform.platform(),
        device=model.device,
        model=model.name,
        revision=MODEL_REVISION,
        torch=torch.__version__,
        transformers=transformers.__version__,
        episodes=episodes,
        sample_hz=hz,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--episodes", type=positive, default=8)
    parser.add_argument("--batch", type=positive, default=12)
    parser.add_argument("--hz", type=float, default=0.15)
    parser.add_argument("--probe-fp16", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.source, args.device, args.episodes, args.batch, args.hz, args.probe_fp16),
            indent=2,
            allow_nan=False,
        )
    )
