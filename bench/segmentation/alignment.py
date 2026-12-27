"""Exploratory video/telemetry alignment check. Never retime the source or labels."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from forge.formats.lerobot_v3.reader import LeRobotV3Reader

from .recorded import source

# First ten Cabinet episodes overlap the visual review. The next twenty
# are a separate check. Coffee is a task control, DROID is motion only.
GROUPS = {
    "aloha_mobile_cabinet": (0, 30, 12),
    "aloha_static_coffee": (0, 20, 12),
    "droid_100": (10, 20, 8),
}


def profile(signal, energy, margin):
    """Positive lag means camera change follows measured change. Same support for all shifts."""
    ref = signal[margin:-margin]
    seq = np.lib.stride_tricks.sliding_window_view(energy, len(ref))
    if ref.std() < 1e-9 or np.any(seq.std(axis=1) < 1e-9):
        return None
    return (
        np.sum((seq - seq.mean(axis=1, keepdims=True)) * (ref - ref.mean()), axis=1)
        / (len(ref) * seq.std(axis=1) * ref.std())
    ).tolist()


def energy(frames, cam):
    last = None
    changes = []
    for f in frames:
        image = (
            Image.fromarray(f.get_image(cam)).convert("L").resize((160, 120), Image.Resampling.BOX)
        )
        image = np.asarray(image, dtype=float)
        if last is not None:
            d = np.abs(image - last)
            changes.append([d[60:, 24:136].mean(), d[:60, 24:136].mean()])
        last = image
    return np.array(changes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    args = parser.parse_args()
    with args.out.open("w") as stream:
        for name, (first, last, duration) in GROUPS.items():
            path = source(args.hub, name)
            meta = pq.read_table(next(path.glob("meta/episodes/**/*.parquet"))).to_pylist()
            episodes = LeRobotV3Reader().read_episodes(path)
            for i, ep in enumerate(islice(episodes, first, last), first):
                fps = int(ep.fps)
                frames = list(islice(ep.frames(), duration * fps))
                x = np.array([f.state for f in frames], dtype=float)
                sources = (
                    [("cam_left_wrist", 6), ("cam_right_wrist", 13)]
                    if name.startswith("aloha")
                    else [("wrist_image_left", None)]
                )
                for cam, dim in sources:
                    # These windows lie in the first video file of each stream.
                    key = f"videos/observation.images.{cam}"
                    row = meta[i]
                    if (
                        row[key + "/file_index"] != 0
                        or abs(row[key + "/from_timestamp"] * fps - row["dataset_from_index"]) > 0.1
                    ):
                        raise ValueError("Unexpected video offset")
                    ref = (
                        np.abs(np.diff(x[:, dim]))
                        if dim is not None
                        else np.linalg.norm(np.diff(x, axis=0), axis=1)
                    )
                    lower, upper = energy(frames, cam).T
                    margin = round(0.4 * fps)
                    item = dict(
                        dataset=name,
                        id=i,
                        cam=cam,
                        fps=fps,
                        lower=profile(ref, lower, margin),
                        upper=profile(ref, upper, margin),
                    )
                    if name == "aloha_mobile_cabinet" and i == 3 and dim == 6:
                        item["trace"] = dict(
                            position=x[:, dim].tolist(), lower=lower.tolist(), ref=ref.tolist()
                        )
                    print(json.dumps(item, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
