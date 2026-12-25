"""Controlled copy retrieval from local LeRobot video. No footage is exported."""

import argparse
import io
import json
import tempfile
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import numpy as np

from bench.run import positive
from forge.catalog import Catalog
from forge.catalog.dedup import compute_dedup_edges
from forge.catalog.embed import _emb_row
from forge.embed import get_model
from forge.embed.sampling import pool
from forge.formats.lerobot_v3.reader import LeRobotV3Reader

MODEL_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
THRESHOLDS = (0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999)


def jpeg(image):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=35)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.array(decoded)


def variants(frames, camera):
    def sample(start, stop):
        ids = np.linspace(start, stop, 6).round().astype(int)
        return [frames[i].images[camera].load() for i in ids]

    end = len(frames) - 1
    if end < 10:
        raise ValueError("Need at least 11 frames")
    original = sample(0, end)
    yield "original", original
    yield "jpeg35", [jpeg(im) for im in original]
    yield "dimmer", [(im * 0.70).astype(np.uint8) for im in original]
    yield "trim", sample(round(end * 0.1), round(end * 0.9))
    yield "shift", sample(round(end * 0.05), end)


def score(matrix, threshold):
    """One positive per query, all other source episode IDs are negatives."""
    hits = matrix >= threshold
    tp = int(np.trace(hits))
    fp = int(hits.sum()) - tp
    fn = len(matrix) - tp
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / len(matrix),
        f1=2 * tp / (2 * tp + fp + fn),
    )


def evaluate(vectors):
    originals = vectors["original"]
    rows = []
    now = datetime.now(timezone.utc)
    results = {}
    expected = set()
    for kind, matrix in vectors.items():
        for i, vector in enumerate(matrix):
            rows.append(
                _emb_row(
                    f"{kind}:{i}",
                    "siglip",
                    "episode",
                    "camera",
                    "mean",
                    len(vector),
                    vector,
                    6,
                    now,
                )
            )
        if kind == "original":
            continue
        # Independent double-precision reference for the catalog's float32 tiles.
        dot = np.einsum("ik,jk->ij", matrix, originals, dtype=np.float64)
        norms = np.outer(
            np.linalg.norm(matrix.astype(float), axis=1),
            np.linalg.norm(originals.astype(float), axis=1),
        )
        if not np.isfinite(dot).all() or not (norms > 0).all():
            raise ValueError("Expected finite, nonzero episode embeddings")
        cosine = dot / norms
        cosine = np.clip(cosine, -1, 1)
        for i, j in zip(*np.nonzero(cosine >= 0.97)):
            expected.add(tuple(sorted((f"{kind}:{i}", f"original:{j}"))))
        results[kind] = {
            "cosine": cosine.tolist(),
            "thresholds": {str(t): score(cosine, t) for t in THRESHOLDS},
            "legacy_dot_0.97": score(dot, 0.97),
        }

    with tempfile.TemporaryDirectory() as tmp:
        cat = Catalog.init(str(Path(tmp) / "catalog"))
        cat.add_embeddings(rows)
        compute_dedup_edges(cat, threshold=0.97)
        actual = {
            (a, b)
            for a, b in cat.sql("SELECT episode_a, episode_b FROM dedup_edges")
            .to_pandas()
            .itertuples(index=False, name=None)
            if a.startswith("original:") != b.startswith("original:")
        }
        if actual != expected:
            raise RuntimeError(f"Catalog disagrees with reference cosine: {actual ^ expected}")
    return results


def run(source, camera, count, device, offset=0):
    import torch
    import transformers

    model = get_model("siglip-so400m", device=device, revision=MODEL_REVISION)
    vectors = {}
    ids = []
    for ep in islice(LeRobotV3Reader().read_episodes(source), offset, offset + count):
        ids.append(ep.episode_id)
        for kind, images in variants(ep.load_frames(), camera):
            vectors.setdefault(kind, []).append(pool(model.embed_images(images)))
        ep.clear_cache()
    if len(set(ids)) != count or count < 2:
        raise ValueError("Need the requested number of distinct episodes (at least two)")
    vectors["copy"] = vectors["original"].copy()
    return {
        "snapshot": source.name,
        "camera": camera,
        "episodes": ids,
        "model": model.name,
        "revision": MODEL_REVISION,
        "device": model.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "results": evaluate({k: np.stack(v) for k, v in vectors.items()}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--episodes", type=positive, default=12)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.source, args.camera, args.episodes, args.device, args.offset),
            indent=2,
            allow_nan=False,
        )
    )
