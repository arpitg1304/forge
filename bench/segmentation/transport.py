"""Build the local, prediction-free transport dataset from pinned LeRobot media."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

KEY = Path(__file__).with_name("transport_key.json")
CABINET = KEY.with_name("transport_cabinet.json")
FRESH = KEY.with_name("transport_fresh.json")


def validate(key):
    seen, scenes = set(), {}
    for clip in key["clips"]:
        dataset, episode = clip["dataset"], clip["episode"]
        source = key["sources"][dataset]
        split, scene = clip["split"], clip["scene"]
        if (dataset, episode) in seen or scenes.setdefault(scene, split) != split:
            raise ValueError("Repeated episode or scene across splits")
        seen.add((dataset, episode))
        allowed = {
            "droid_100": {"dev", "eval", "new_droid"},
            "aloha_mobile_shrimp": {"transfer", "new_shrimp"},
            "aloha_static_coffee": {"new_coffee"},
            "aloha_mobile_cabinet": {"cabinet", "new_cabinet"},
        }[dataset]
        if split not in allowed or "wrist" in clip["camera"]:
            raise ValueError("Unexpected split or primary view")
        start, stop = clip["start"], clip["stop"]
        if start < 0 or stop - start != round(2.4 * source["fps"]):
            raise ValueError("Expected a 2.4 second window")
        w, h = source["size"]
        targets = clip["targets"]
        for x, y, right, bottom in [clip["gripper"], *(t["box"] for t in targets)]:
            if not (0 <= x < right <= w and 0 <= y < bottom <= h):
                raise ValueError("Box outside primary image")
        if len(targets) not in (1, 2) or (
            len(targets) == 2
            and (
                {t["label"] for t in targets} != {"onset", "none"}
                or targets[0]["box"] == targets[1]["box"]
            )
        ):
            raise ValueError("Invalid paired targets")
        for t in targets:
            label, frame = t["label"], t["frame"]
            if label not in ("onset", "none", "unclear") or (label == "unclear") != bool(
                t.get("reason")
            ):
                raise ValueError("Invalid label or missing uncertainty reason")
            if (label == "onset") != (frame is not None) or (
                frame is not None and (type(frame) is not int or not start <= frame < stop)
            ):
                raise ValueError("Invalid episode frame")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(hub, source):
    import pyarrow.parquet as pq

    root = (
        hub / ("datasets--" + source["repo"].replace("/", "--")) / "snapshots" / source["revision"]
    )
    for path, expected in source["files"].items():
        if sha256(root / path) != expected:
            raise ValueError(f"Unexpected media for {path}")
    rows = {}
    for part in sorted(root.glob("meta/episodes/**/*.parquet")):
        table = pq.read_table(part)
        cols = [k for k in table.column_names if k.startswith("videos/")]
        for row in table.select(["episode_index", "length", *cols]).to_pylist():
            idx = row["episode_index"]
            if idx in rows:
                raise ValueError("Repeated episode metadata")
            rows[idx] = row
    return root, rows


def location(source, meta, clip, camera):
    prefix = f"videos/{camera}/"
    chunk, file = (meta[prefix + k] for k in ("chunk_index", "file_index"))
    path = prefix + f"chunk-{chunk:03}/file-{file:03}.mp4"
    first, last = (meta[prefix + k] * source["fps"] for k in ("from_timestamp", "to_timestamp"))
    if (
        path not in source["files"]
        or abs(first - round(first)) > 0.01
        or abs(last - first - meta["length"]) > 0.01
        or clip["stop"] > meta["length"]
    ):
        raise ValueError("Unverified video clock, file or episode boundary")
    return path, round(first) + clip["start"]


def decode(path, first, count, source):
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        if video.get(cv2.CAP_PROP_FPS) != source["fps"] or not video.set(
            cv2.CAP_PROP_POS_FRAMES, first
        ):
            raise ValueError("Unexpected video clock or seek failure")
        w, h = source["size"]
        frames = np.empty((count, h, w, 3), dtype=np.uint8)
        for j in range(count):
            ok, frame = video.read()
            if (
                not ok
                or frame.shape != frames[j].shape
                or video.get(cv2.CAP_PROP_POS_FRAMES) != first + j + 1
            ):
                raise ValueError(f"Wrong frame at {path.name} {first + j}")
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=frames[j])
        return frames
    finally:
        video.release()


def build(out, hub, key_path=KEY):
    key = json.loads(key_path.read_text())
    validate(key)
    out.mkdir(parents=True, exist_ok=True)
    index = {"key_sha256": sha256(key_path), "clips": []}
    for dataset, source in key["sources"].items():
        root, rows = snapshot(hub, source)
        for clip in key["clips"]:
            if clip["dataset"] != dataset:
                continue
            ep = clip["episode"]
            name = f"{dataset}-{ep:03}"
            views = [clip["camera"]]
            if dataset == "droid_100":
                views += sorted({p.split("/")[1] for p in source["files"]} - set(views))
            arrays, locations = {}, {}
            for camera in views:
                path, first = location(source, rows[ep], clip, camera)
                locations[camera] = dict(file=path, first=first)
                arrays[camera] = decode(root / path, first, clip["stop"] - clip["start"], source)
            dest = out / f"{name}.npz"
            np.savez_compressed(dest, **arrays)
            inputs = {k: v for k, v in clip.items() if k != "targets"}
            inputs["targets"] = [
                dict(id=f"{name}-{n}", name=t["name"], box=t["box"])
                for n, t in enumerate(clip["targets"])
            ]
            index["clips"].append(
                dict(
                    **inputs,
                    fps=source["fps"],
                    file=dest.name,
                    sha256=sha256(dest),
                    views=locations,
                )
            )
        print(dataset, len(index["clips"]), "clips so far", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")


def atlas(frames, columns):
    import cv2

    n, h, w, _ = frames.shape
    grid = (
        frames.reshape(n // columns, columns, h, w, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(-1, columns * w, 3)
    )
    ok, buf = cv2.imencode(
        ".webp", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 85]
    )
    if not ok:
        raise ValueError("WebP encoding failed")
    return base64.b64encode(buf).decode("ascii")


def review(out, key_path=KEY):
    index = json.loads((out / "index.json").read_text())
    if index["key_sha256"] != sha256(key_path):
        raise ValueError("Wrong review key")
    for clip in index["clips"]:
        path = out / clip["file"]
        if sha256(path) != clip["sha256"]:
            raise ValueError(f"Changed clip {path.name}")
        columns = 6 if clip["fps"] == 15 else 10
        clip["columns"] = columns
        with np.load(path) as archive:
            clip["media"] = {v: atlas(archive[v], columns) for v in clip["views"]}
    template = Path(__file__).with_name("transport_review.html").read_text()
    data = json.dumps(index, separators=(",", ":")).replace("<", "\\u003c")
    (out / "review.html").write_text(template.replace("/*DATA*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument(
        "--review", action="store_true", help="Build blinded HTML from existing clips"
    )
    keys = parser.add_mutually_exclusive_group()
    keys.add_argument("--fresh", action="store_true", help="Use the OBJ-07 reference set")
    keys.add_argument("--cabinet", action="store_true", help="Use the separate pot-lift check")
    args = parser.parse_args()
    key_path = FRESH if args.fresh else CABINET if args.cabinet else KEY
    if args.review:
        review(args.out, key_path)
    else:
        build(args.out, args.hub, key_path)
