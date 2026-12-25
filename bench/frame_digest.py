"""Independently check pixel repeatability outside the timed model runs."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from bench.run import positive
from forge.catalog.ingest import _episode_content_hash
from forge.embed.sampling import sample_frame_indices
from forge.formats.lerobot_v3.reader import LeRobotV3Reader


def digest(source, episodes, hz):
    checksum = hashlib.sha256()
    count = images = 0
    for episode in islice(LeRobotV3Reader().read_episodes(source), episodes):
        frames = episode.load_frames()
        eid = _episode_content_hash(episode, frames)
        for camera in frames[0].images:
            for i in sample_frame_indices(len(frames), episode.fps, target_hz=hz):
                pixels = frames[i].images[camera].load()
                key = [eid, camera, i, pixels.shape, str(pixels.dtype)]
                checksum.update(json.dumps(key).encode())
                checksum.update(pixels.tobytes())
                images += 1
        episode.clear_cache()
        count += 1
    if count != episodes or not images:
        raise ValueError("Incomplete frame coverage")
    return dict(
        snapshot=source.name,
        episodes=count,
        images=images,
        sample_hz=hz,
        pixels_sha256=checksum.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--episodes", type=positive, default=100)
    parser.add_argument("--hz", type=float, default=0.15)
    print(json.dumps(digest(**vars(parser.parse_args())), indent=2))
