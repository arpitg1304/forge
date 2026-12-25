"""Measure a streaming Hub ingest in a dedicated benchmark process."""

import argparse
import json
from unittest.mock import patch

import httpx
from huggingface_hub import HfFileSystem

from bench.run import positive, run


def measure(source, limit):
    if not source.startswith("hf://"):
        raise ValueError("Expected an hf:// dataset URI")
    received = 0
    video_attempts = 0
    raw = httpx.Response.iter_raw
    original = HfFileSystem.open

    def counted(response, *args, **kwargs):
        nonlocal received
        for chunk in raw(response, *args, **kwargs):
            received += len(chunk)
            yield chunk

    def checked(fs, path, *args, **kwargs):
        nonlocal video_attempts
        if "/videos/" in str(path) or str(path).endswith(".mp4"):
            video_attempts += 1
            raise RuntimeError("Unexpected video access")
        return original(fs, path, *args, **kwargs)

    with (
        patch.object(httpx.Response, "iter_raw", counted),
        patch.object(HfFileSystem, "open", checked),
        patch("forge.catalog.ingest._resolve_source", side_effect=RuntimeError("Snapshot blocked")),
    ):
        result = run(argparse.Namespace(command="ingest", source=source, limit=limit, seed=None))
    if not received or video_attempts or not result["stats"]["ingested"]:
        raise RuntimeError("Missing HTTP measurements, video access or empty ingest")
    stats = result["stats"]
    if stats["ingested"] + stats["skipped"] != limit or stats["failed"]:
        raise RuntimeError(f"Incomplete ingest: {stats}")
    result.update(httpx_body_bytes=received, video_open_attempts=video_attempts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--limit", type=positive, required=True)
    args = parser.parse_args()
    print(json.dumps(measure(args.source, args.limit), indent=2, allow_nan=False))
