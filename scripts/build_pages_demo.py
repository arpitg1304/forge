"""Rebuild the static demos in docs/assets/demo from the repository root.

Use the pinned lerobot/droid_100 Hub snapshot and the Mac ZIP documented in
bench/README.md. Install the catalog, lerobot and video extras plus Pillow.

    python -m scripts.build_pages_demo "$DROID" /tmp/forge-curation.zip
    python -m pytest --no-cov tests/test_pages_demo.py
    python -m http.server 8765 --bind 127.0.0.1 --directory docs

The pages require no runtime Python server. Commit the generated WebP sheets
and compact JS payloads alongside the pages. Never copy raw catalog files,
machine paths or videos to docs. Keep the credits page with the demo.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from bench.verify_results import verify
from forge.catalog import Catalog
from forge.catalog.dedup import DedupStats, _find_pairs
from forge.catalog.ingest import _episode_content_hash
from forge.formats.lerobot_v3.reader import LeRobotV3Reader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/assets/demo"
REVISION = "87301a2d2e99340e2010c9ef0f1d8e780b08aaf9"


def build(source):
    cat = Catalog.open(str(ROOT / "forge/catalog/catalog_example_droid_100"))
    rows = cat.sql("""
        SELECT e.episode_id AS id, e.content_hash, e.language_instruction AS task,
               e.num_frames AS frames, q.overall_score AS score, q.flags,
               c.label, c.reason FROM episodes e
        JOIN v_latest_quality q USING (episode_id)
        JOIN v_curation c USING (episode_id)
    """).to_pylist()
    by_hash = {r.pop("content_hash"): r for r in rows}
    if len(rows) != 100 or len(by_hash) != 100:
        raise ValueError("Expected the 100 distinct DROID catalog entries")
    episodes = []
    sheets = [Image.new("RGB", (3200, 1800)) for _ in range(3)]
    for i, ep in enumerate(LeRobotV3Reader().read_episodes(source)):
        frames = ep.load_frames()
        row = by_hash.pop(_episode_content_hash(ep, frames))
        if len(frames) != row["frames"] or ep.fps != 15:
            raise ValueError("Unexpected sampling or frame count")
        row["score"] = round(row["score"], 2)
        row["task"] = (row["task"] or "").strip()
        row["samples"] = [round((len(frames) - 1) * t) for t in (0.15, 0.5, 0.85)]
        for sheet, frame in zip(sheets, row["samples"]):
            rgb = frames[frame].images["exterior_image_1_left"].load()
            if rgb.shape != (180, 320, 3):
                raise ValueError("Unexpected camera resolution")
            sheet.paste(Image.fromarray(rgb), (i % 10 * 320, i // 10 * 180))
        state = np.array([f.state[:3] for f in frames], dtype=float)
        row["state"] = (
            state[np.linspace(0, len(frames) - 1, 64).round().astype(int)].T.round(4).tolist()
        )
        if i == 93:
            quality_demo(frames)
        ep.clear_cache()
        episodes.append(row)
    if by_hash:
        raise ValueError("Missing DROID episodes")
    index = {e["id"]: i for i, e in enumerate(episodes)}
    (model,) = cat.embedding_model_ids()
    scores = _find_pairs(cat, DedupStats(model, -1.0), 256)
    pairs = sorted(((index[a], index[b], s) for (a, b), s in scores.items()), key=lambda p: -p[2])
    if len(pairs) != 4950:
        raise ValueError("Missing pair scores")
    # Retain full precision near slider cutoffs, plus each episode's best match.
    nearest = {}
    for a, b, s in pairs:
        nearest.setdefault(a, [b, round(s, 5)])
        nearest.setdefault(b, [a, round(s, 5)])
    for i, row in enumerate(episodes):
        row["nearest"] = nearest[i]
    data = dict(
        revision=REVISION, model=model, episodes=episodes, pairs=[p for p in pairs if p[2] >= 0.90]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "catalog.js").write_text(
        "const catalog = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"
    )
    for i, sheet in enumerate(sheets):
        sheet.save(OUT / f"frames-{i}.webp", quality=80, method=6)


def quality_demo(frames):
    """Inject controlled faults into a copy of a four-second DROID excerpt."""
    from bench.corruptions import video
    from forge.quality import QualityAnalyzer

    clip = frames[60:120]
    x = np.stack([f.state for f in clip]).astype(float)
    a = np.stack([f.action for f in clip]).astype(float)
    t = np.arange(60) / 15
    rgb = np.stack([f.images["exterior_image_1_left"].load() for f in clip])
    analyze = QualityAnalyzer(fps=15).analyze_episode_arrays
    sheet = Image.new("RGB", (3200, 1080))
    for i, image in enumerate(rgb):
        sheet.paste(Image.fromarray(image), (i % 10 * 320, i // 10 * 180))
    sheet.save(OUT / "quality.webp", quality=82, method=6)
    bad_state = x.copy()
    bad_state[20:35, 0] = x[20, 0]
    bad_action = a.copy()
    bad_action[26, 0] += 3
    frozen = rgb.copy()
    frozen[20:35] = rgb[20]
    black = rgb.copy()
    black[26] = 0

    def delta(images):
        return np.r_[0, np.abs(np.diff(images.astype(float), axis=0)).mean(axis=(1, 2, 3))]

    def trial(clean, changed, report, kind):
        spans = [
            [e.start_frame, e.end_frame]
            for e in report.events
            if e.kind == kind and (kind != "stuck_joint_candidate" or 0 in e.channels)
        ]
        return dict(
            clean=clean.round(5).tolist(), changed=changed.round(5).tolist(), kind=kind, spans=spans
        )

    cases = [
        trial(delta(rgb), delta(frozen), video(frozen, 15), "video_frozen_candidate"),
        trial(x[:, 0], bad_state[:, 0], analyze("state", a, bad_state, t), "stuck_joint_candidate"),
        trial(
            a[:, 0], bad_action[:, 0], analyze("action", bad_action, x, t), "action_spike_candidate"
        ),
        trial(delta(rgb), delta(black), video(black, 15), "video_black_frame"),
    ]
    (OUT / "signals.js").write_text("const signals = " + json.dumps(cases, allow_nan=False) + ";\n")


def results(archive):
    verify(archive)
    with ZipFile(archive) as z:

        def read(name):
            return json.loads(z.read(name + ".json"))

        gates = {
            key: read(key + "-holdout-motion")["gates"]
            for key in ("droid_100", "aloha_static_coffee")
        }
        ingest = []
        for n in (100, 1000, 5000, 95658):
            run = read(f"droid{n}")
            ingest.append(
                [n, run["elapsed_seconds"], run["httpx_body_bytes"], run["stats"]["ingested"]]
            )
        scale = []
        for n in (50415, 250000, 500000, 1000000):
            run = read(f"sparse/{n}-128")
            scale.append([n, run["elapsed_seconds"], run["peak_rss_bytes"]])
        speed = {
            dtype: read("droid_100-sustained-" + dtype)["images_per_second"]
            for dtype in ("fp32", "fp16", "fp16-repeat")
        }
        quality = read("quality-v3")["by_fps"]
        data = dict(gates=gates, ingest=ingest, scale=scale, speed=speed, quality=quality)
    (OUT / "results.js").write_text("const results = " + json.dumps(data, allow_nan=False) + ";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=f"lerobot/droid_100 snapshot at {REVISION}")
    parser.add_argument("archive", type=Path, help="Verified Mac results ZIP")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.source.name != REVISION:
        parser.error(f"Expected the pinned Hub snapshot directory {REVISION}")
    results(args.archive)
    build(args.source)
