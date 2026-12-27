"""Build an offline side-by-side review from scored clips and local camera samples."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .metrics import match


def atlas(path):
    return frame_atlas(np.load(path))


def frame_atlas(frames):
    if not len(frames) or len(frames) % 10:
        raise ValueError("Expected complete rows of ten samples")
    h, w = frames[0].shape[:2]
    width = 384
    height = round(h * width / w)
    grid = Image.new("RGB", (width * 10, height * (len(frames) // 10)))
    for i, frame in enumerate(frames):
        grid.paste(
            Image.fromarray(frame).resize((width, height)), (i % 10 * width, i // 10 * height)
        )
    output = io.BytesIO()
    grid.save(output, format="WEBP", quality=80)
    return base64.b64encode(output.getvalue()).decode()


def paired(ref, pred):
    # Leave unmatched proposals and references individually reviewable.
    pairs = match(ref, pred, 0.25)
    left = list(ref)
    right = list(pred)
    for r, p in pairs:
        left.remove(r)
        right.remove(p)
    return sorted(
        pairs + [(r, None) for r in left] + [(None, p) for p in right],
        key=lambda pair: pair[0] if pair[0] is not None else pair[1],
    )


def build(root, out):
    report = json.loads((root / "results.json").read_text())
    signals = {r["key"]: r for r in json.loads((root / "signals.json").read_text())}
    payload = {}
    for group, data in report["groups"].items():
        clips = []
        for i, key in enumerate(data["windows"]):
            row = signals[key]
            if row["calibration"]:
                raise ValueError("Unexpected calibration clip")
            events = {k: paired(row["truth"], p[i]) for k, p in data["predictions"].items()}
            clips.append(
                dict(key=key, scores=row["scores"], events=events, media=atlas(root / f"{key}.npy"))
            )
        payload[group] = dict(
            clips=clips,
            selected=data["selected"],
            limits={k: trials[0]["threshold"] for k, trials in data["calibration"].items()},
            metrics=data["metrics"]["0.25"],
        )
    devices = sorted({v["device"] for v in report["timing"].values() if "model_id" in v})
    info = dict(
        device=", ".join({"mps": "Apple Metal"}.get(d, d.upper()) for d in devices),
        groups=payload,
        rates={k: v["images_per_second"] for k, v in report["timing"].items()},
    )
    render(info, out)


def render(info, out):
    html = Path(__file__).with_name("video_review.html").read_text()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        html.replace("/*PAYLOAD*/", json.dumps(info, allow_nan=False, separators=(",", ":")))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.root, args.out)
