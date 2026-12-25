"""Replay archived copy retrieval queries with synchronized state verification."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.perceptual import score
from forge.catalog.motion import MAX_ERROR, Trace, alignment_error, trace
from forge.formats.lerobot_v3.reader import LeRobotV3Reader

GATES = (0.85, 0.90, 0.95, 0.97)


def summarize(vision, errors):
    results = {}
    for gate in GATES:
        original = []
        verified = []
        for kind, result in vision["results"].items():
            matrix = np.array(result["cosine"])
            error = np.array(errors.get(kind, errors["copy"]), dtype=float)
            original.append(score(matrix, gate))
            verified.append(score(np.where(error <= MAX_ERROR, matrix, -1), gate))
        results[str(gate)] = {"visual": aggregate(original), "verified": aggregate(verified)}
    return results


def aggregate(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ("tp", "fp", "fn"))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
    )


def run(source, archive):
    vision = json.loads(archive.read_text())
    if vision["snapshot"] != source.name:
        raise ValueError("Snapshot differs from the camera benchmark")
    ids = vision["episodes"]
    variants = {}
    for ep in LeRobotV3Reader().read_episodes(source):
        if ep.episode_id not in ids:
            continue
        frames = ep.load_frames()
        end = len(frames) - 1
        variants[ep.episode_id] = {
            "copy": trace(frames, ep.fps),
            "trim": trace(frames[round(end * 0.1) : round(end * 0.9) + 1], ep.fps),
            "shift": trace(frames[round(end * 0.05) :], ep.fps),
        }
        ep.clear_cache()
        if len(variants) == len(ids):
            break
    rng = np.random.default_rng(42)
    stress = {}
    for kind, noise in (("reversed", None), ("noise_1pct", 0.01), ("noise_5pct", 0.05)):
        values = []
        for eid in ids:
            item = variants[eid]["copy"]
            if item is None:
                values.append(None)
                continue
            state = item.state
            changed = (
                state[::-1]
                if noise is None
                else state + rng.normal(size=state.shape) * state.std(axis=0) * noise
            )
            values.append(alignment_error(item, Trace(changed, item.fps)))
        stress[kind] = values
    errors = {
        kind: [[alignment_error(variants[a][kind], variants[b]["copy"]) for b in ids] for a in ids]
        for kind in ("copy", "trim", "shift")
    }
    return {
        "vision_archive": archive.name,
        "max_error": MAX_ERROR,
        "errors": errors,
        "stress": stress,
        "gates": summarize(vision, errors),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.archive), indent=2, allow_nan=False))
