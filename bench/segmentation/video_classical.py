"""Time pixel and optical-flow features on the same decoded inputs as the encoders."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from forge.segment.video import CLASSICAL, pixel_change


def run(root):
    rows = json.loads((root / "frames.json").read_text())
    for name in CLASSICAL:
        signals = {}
        seconds = []
        for row in rows:
            images = np.load(root / (row["key"] + ".npy"))
            if not signals:
                pixel_change(images[:16], name)
            start = perf_counter()
            signals[row["key"]] = pixel_change(images, name)
            seconds.append(perf_counter() - start)
        np.savez(root / f"{name}.npz", **signals)
        info = dict(
            seconds=seconds,
            device="cpu",
            opencv=cv2.__version__,
            numpy=np.__version__,
            images=sum(row["n"] for row in rows),
        )
        (root / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
