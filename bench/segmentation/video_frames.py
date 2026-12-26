"""Read the exact same 5 Hz RGB samples for each encoder, without network I/O."""

import argparse
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from forge.formats.lerobot_v3.reader import LeRobotV3Reader

from .recorded import source

CAMERAS = {
    "aloha_mobile_cabinet": ("cam_left_wrist", "cam_right_wrist"),
    "droid_100": ("wrist_image_left", "exterior_image_1_left"),
}


def prepare(root, hub):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cams in CAMERAS.items():
        cabinet = name.startswith("aloha")
        episodes = LeRobotV3Reader().read_episodes(source(hub, name))
        for i, ep in enumerate(islice(episodes, 40 if cabinet else 20)):
            if (cabinet and 10 <= i < 30) or (not cabinet and i < 10):
                continue
            if ep.episode_id != f"episode_{i:06d}" or ep.fps not in (15, 50):
                raise ValueError("Unexpected episode or FPS")
            n = 60 if cabinet else 40
            step = int(ep.fps) // 5
            frames = list(islice(ep.frames(), 0, n * step, step))
            if [f.index for f in frames] != list(range(0, n * step, step)) or not np.allclose(
                [f.timestamp - frames[0].timestamp for f in frames], np.arange(n) / 5, atol=1e-5
            ):
                raise ValueError("Sample clock mismatch")
            for cam in cams:
                start = perf_counter()
                rgb = np.stack([f.get_image(cam) for f in frames])
                seconds = perf_counter() - start
                if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
                    raise ValueError("Expected RGB8 frames")
                key = f"{i:02d}-{cam}"
                np.save(root / f"{key}.npy", rgb)
                rows.append(
                    dict(key=key, id=i, dataset=name, camera=cam, fps=ep.fps, n=n, decode_s=seconds)
                )
    if len(rows) != 60 or sum(row["n"] for row in rows) != 3200:
        raise ValueError("Incomplete clips")
    (root / "frames.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    args = parser.parse_args()
    prepare(args.root, args.hub)
