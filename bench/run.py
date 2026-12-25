"""Run with python -m bench.run from the repository root."""

import argparse
import json
import platform
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from bench.answer_key import answer_key, evaluate, generate
from forge.catalog import Catalog
from forge.catalog.dedup import compute_dedup_edges
from forge.catalog.ingest import ingest


def peak_rss_bytes():
    """Process high-water mark, including setup, on supported platforms."""
    if platform.system() not in ("Darwin", "Linux"):
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if platform.system() == "Darwin" else rss * 1024


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def seed_vectors(cat, args):
    now = datetime.now(timezone.utc)
    for offset, vectors in generate(args.episodes, args.dim, args.pairs, args.seed):
        cat.add_embeddings(
            [
                dict(
                    episode_id=str(offset + i),
                    model_id="synthetic",
                    level="episode",
                    camera="front",
                    pooling="mean",
                    dim=args.dim,
                    vector=v.tolist(),
                    num_frames_sampled=1,
                    computed_at=now,
                )
                for i, v in enumerate(vectors)
            ]
        )


def decode(source, limit):
    from itertools import islice

    from forge.catalog.ingest import _resolve_source
    from forge.formats.registry import FormatRegistry

    path = _resolve_source(source)
    reader = FormatRegistry.get_reader(FormatRegistry.detect_format(path))
    images = episodes = 0
    seconds = 0.0
    for episode in islice(reader.read_episodes(path), limit):
        for frame in episode.frames():
            for image in frame.images.values():
                start = perf_counter()
                image.load()
                seconds += perf_counter() - start
                images += 1
        episodes += 1
        episode.clear_cache()
    if not images:
        raise ValueError("No camera images decoded")
    return {
        "episodes": episodes,
        "images": images,
        "decode_seconds": seconds,
        "images_per_second": images / seconds,
    }


def run(args):
    with tempfile.TemporaryDirectory() as temp:
        cat = Catalog.init(str(Path(temp) / "catalog"))
        if args.command == "dedup":
            seed_vectors(cat, args)
        elif args.command == "embed":
            ingest([args.source], cat, limit=args.limit, seed=args.seed, strict=True)
        start = perf_counter()
        if args.command == "dedup":
            stats = compute_dedup_edges(cat, block_size=args.block_size, threshold=args.threshold)
            count = stats.episodes
        elif args.command == "decode":
            stats = decode(args.source, args.limit)
            count = stats["episodes"]
        elif args.command == "embed":
            from forge.catalog.embed import embed_catalog

            stats = embed_catalog(
                cat,
                model_name=args.model,
                device=args.device,
                sample_hz=args.sample_hz,
                image_batch_size=getattr(args, "image_batch_size", None),
                prefetch=getattr(args, "prefetch", False),
            )
            count = stats.embedded
            if stats.failed or not stats.vision_rows or count != cat.stats()["episodes"]:
                raise RuntimeError(f"Incomplete embedding benchmark: {stats}")
        else:
            stats = ingest([args.source], cat, limit=args.limit, seed=args.seed, strict=True)
            count = stats.ingested
        elapsed = perf_counter() - start
        result = stats if isinstance(stats, dict) else asdict(stats)
        if args.command == "dedup":
            if count != args.episodes:
                raise RuntimeError("Incomplete dedup run")
            expected = answer_key(count, args.pairs)
            edges = cat.sql("SELECT episode_a, episode_b FROM dedup_edges")
            result["metrics"] = evaluate(
                expected, zip(edges["episode_a"].to_pylist(), edges["episode_b"].to_pylist())
            )
            if args.answer_key:
                Path(args.answer_key).write_text(json.dumps(sorted(expected), indent=2) + "\n")
        if args.command == "ingest":
            result["catalog_bytes"] = sum(
                p.stat().st_size for p in Path(temp, "catalog").rglob("*") if p.is_file()
            )
        if args.command == "embed":
            result["images_per_second"] = stats.decoded_images / stats.vision_seconds
        return {
            "config": vars(args),
            "peak_rss_bytes": peak_rss_bytes(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "episodes_per_second": count / elapsed,
            "stats": result,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest")
    ingest_parser.add_argument("source")
    ingest_parser.add_argument("--limit", type=positive)
    ingest_parser.add_argument("--seed", type=int)
    decode_parser = commands.add_parser("decode")
    decode_parser.add_argument("source")
    decode_parser.add_argument("--limit", type=positive)
    embed = commands.add_parser("embed")
    embed.add_argument("source")
    embed.add_argument("--limit", type=positive)
    embed.add_argument("--seed", type=int)
    embed.add_argument("--model")
    embed.add_argument("--image-batch-size", type=positive)
    embed.add_argument("--prefetch", action="store_true")
    embed.add_argument("--device", default="auto")
    embed.add_argument("--sample-hz", type=float, default=1.0)
    dedup = commands.add_parser("dedup")
    dedup.add_argument("--pairs", type=positive, default=1)
    dedup.add_argument("--answer-key")
    dedup.add_argument("--threshold", type=float, default=0.97)
    dedup.add_argument("--episodes", type=positive, default=1000)
    dedup.add_argument("--dim", type=positive, default=128)
    dedup.add_argument("--block-size", type=positive, default=2048)
    dedup.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "dedup" and args.episodes < 2:
        parser.error("dedup requires at least two episodes")
    if args.command in ("ingest", "embed") and args.seed is not None and args.limit is None:
        parser.error("--seed requires --limit")
    if args.command == "dedup" and (
        args.pairs * 2 > args.episodes or args.dim < 2 or not 0 < args.threshold <= 1
    ):
        parser.error("require pairs <= episodes / 2, dim >= 2 and 0 < threshold <= 1")
    if args.command == "embed" and not 0 < args.sample_hz < float("inf"):
        parser.error("--sample-hz must be finite and positive")
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
