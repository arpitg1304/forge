"""Run one isolated warm SigLIP trial and save best-view scores in hash order."""

import argparse
import json
import platform
import tempfile
from itertools import combinations
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from bench.perceptual import MODEL_REVISION
from bench.run import peak_rss_bytes, positive
from forge.catalog import Catalog
from forge.catalog.dedup import DedupStats, _find_pairs
from forge.catalog.embed import embed_catalog
from forge.catalog.ingest import ingest
from forge.embed import get_model


def measure(source, device, precision, episodes, batch, hz):
    import torch
    import transformers

    if not 2 <= episodes <= 1000 or not 0 < hz < float("inf"):
        raise ValueError("Require 2–1000 episodes for all-pair scoring and a positive finite Hz")
    name = "siglip-so400m-fp16" if precision == "fp16" else "siglip-so400m"
    if precision == "bf16" and (device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 probe requires a BF16-capable CUDA device")
    model = get_model(name, device=device, revision=MODEL_REVISION)
    if precision == "bf16":
        # Temporary benchmark catalog only. Keep the text tower in FP32.
        model._model.vision_model.bfloat16()
        model.name = name = "siglip-so400m-bf16-probe"
    model.embed_images([np.zeros((180, 320, 3), dtype=np.uint8)])
    with tempfile.TemporaryDirectory() as temp:
        cat = Catalog.init(str(Path(temp) / "catalog"))
        if ingest([str(source)], cat, limit=episodes, strict=True).ingested != episodes:
            raise ValueError("Expected distinct episodes")
        with patch("forge.embed.get_model", return_value=model):
            start = perf_counter()
            stats = embed_catalog(
                cat,
                model_name=name,
                device=device,
                sample_hz=hz,
                image_batch_size=batch,
                prefetch=True,
            )
            elapsed = perf_counter() - start
        peak = peak_rss_bytes()
        if stats.failed or stats.embedded != episodes or not stats.vision_rows:
            raise RuntimeError(stats)
        ids = cat.sql(
            "SELECT episode_id, content_hash FROM episodes ORDER BY content_hash"
        ).to_pylist()
        pairs = _find_pairs(cat, DedupStats(model.model_id, -1.0), 1024)
        scores = [
            pairs[tuple(sorted((a["episode_id"], b["episode_id"])))]
            for a, b in combinations(ids, 2)
        ]
        return dict(
            snapshot=source.name,
            platform=platform.platform(),
            device=model.device,
            model=model.model_id,
            revision=MODEL_REVISION,
            torch=torch.__version__,
            transformers=transformers.__version__,
            episodes=episodes,
            sample_hz=hz,
            batch=batch,
            prefetch=True,
            images=stats.decoded_images,
            vision_rows=stats.vision_rows,
            vision_calls=stats.vision_calls,
            elapsed_seconds=elapsed,
            vision_seconds=stats.vision_seconds,
            images_per_second=stats.decoded_images / elapsed,
            peak_rss_bytes=peak,
            hashes=[r["content_hash"] for r in ids],
            best_view_scores=scores,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], required=True)
    parser.add_argument("--episodes", type=positive, default=100)
    parser.add_argument("--batch", type=positive, default=12)
    parser.add_argument("--hz", type=float, default=0.15)
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2, allow_nan=False))
