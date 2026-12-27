"""Build a local coffee pilot replay using the segmentation study viewer."""

import argparse
import hashlib
import json
from pathlib import Path

from .object_motion import WINDOW
from .object_pilot import KEY, METHODS, decode, source
from .video_review import frame_atlas, paired, render


def build(results, out, hub):
    import cv2

    key = json.loads(KEY.read_text())
    report = json.loads(results.read_text())
    if report["key_sha256"] != hashlib.sha256(KEY.read_bytes()).hexdigest():
        raise ValueError("Predictions use another key")
    start, fps = key["start"], key["fps"]

    def times(frame):
        return [] if frame is None else [(frame - start) / fps]

    clips = []
    camera = cv2.VideoCapture(str(source(key, hub)))
    try:
        for row in report["clips"]:
            if row["split"] != "eval":
                continue
            episode = row["episode"]
            features = row["features"]
            truth = times(row["frame"])
            events = {m: paired(truth, times(row["predictions"][m])) for m in METHODS}
            clips.append(
                dict(
                    key=f"{episode:02} · {row['label']}",
                    events=events,
                    reason=row.get("reason"),
                    scores={m: features[m]["scores"] for m in METHODS},
                    tracks=features["shared"]["tracks"],
                    boxes={m: row[m] for m in ("pod", "gripper")},
                    media=frame_atlas(decode(camera, key, episode)),
                )
            )
    finally:
        camera.release()
    metrics = report["metrics"]
    group = dict(
        clips=clips,
        selected="shared",
        metrics=metrics,
        limits={m: report["calibration"][m][0]["threshold"] for m in METHODS},
    )
    info = dict(
        groups={"coffee": group},
        fps=fps,
        start=start,
        span=WINDOW,
        labels={"shared": "Pod + gripper", "gripper": "Gripper only", "residual": "Residual flow"},
        rates={m: 1000 * (key["stop"] - start) / metrics[m]["ms_per_clip"] for m in METHODS},
    )
    render(info, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    args = parser.parse_args()
    build(args.results, args.out, args.hub)
