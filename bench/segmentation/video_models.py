"""Time per-frame embeddings and cache separate, unpooled vectors for rescoring."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from forge.embed import get_model
from forge.embed.dinov2 import REVISIONS
from forge.segment.video import SIGLIP_REVISION

MODELS = {**REVISIONS, "siglip-so400m": SIGLIP_REVISION}


def run(root, name, device):
    rows = json.loads((root / "frames.json").read_text())
    kwargs = {"revision": MODELS[name]} if name.startswith("siglip") else {}
    start = perf_counter()
    model = get_model(name, device=device, **kwargs)
    load = perf_counter() - start
    tower = getattr(model._model, "vision_model", model._model)
    info = dict(
        model_id=model.model_id,
        revision=MODELS[name],
        device=model.device,
        parameters=sum(p.numel() for p in tower.parameters()),
        dim=model.dim,
        platform=platform.platform(),
        versions={
            k: version(k) for k in ("torch", "torchvision", "transformers", "numpy", "pillow")
        },
        dtype=str(next(tower.parameters()).dtype),
        load_s=load,
        batch_size=16,
    )
    features = {}
    seconds = []
    for row in rows:
        key = row["key"]
        images = np.load(root / f"{key}.npy")
        if not features:
            model.embed_images(list(images[:16]))
        start = perf_counter()
        vectors = np.concatenate(
            [model.embed_images(list(images[j : j + 16])) for j in range(0, len(images), 16)]
        )
        seconds.append(perf_counter() - start)
        if vectors.shape != (row["n"], model.dim) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError(f"Malformed embedding for {key}")
        features[key] = vectors
        if len(features) % 10 == 0:
            print(name, len(features), round(sum(seconds), 2), flush=True)
    info.update(
        seconds=seconds,
        images=sum(len(v) for v in features.values()),
        vector_bytes=sum(v.nbytes for v in features.values()),
    )
    np.savez(root / f"{name}.npz", **features)
    (root / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run(args.root, args.name, args.device)
