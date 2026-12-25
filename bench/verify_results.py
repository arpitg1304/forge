"""Verify the archived curation measurements without network or model access."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from bench.motion import summarize
from bench.perceptual import THRESHOLDS, score

ROOT = Path(__file__).resolve().parents[1] / "docs/reports/curation_cpu"


def check(path, data, files):
    if "config" in data and "stats" in data:
        config, stats = data["config"], data["stats"]
        assert data["peak_rss_bytes"] > 0 and data["elapsed_seconds"] > 0
        if config["command"] == "dedup":
            assert stats["episodes"] == config["episodes"]
            assert stats["pairs_found"] == stats["pairs_added"] == config["pairs"]
            assert stats["metrics"]["true_positives"] == config["pairs"]
            assert stats["metrics"]["false_positives"] == stats["metrics"]["false_negatives"] == 0
        else:
            assert stats["ingested"] + stats["skipped"] == config["limit"]
            assert data["video_open_attempts"] == stats["failed"] == 0
            assert stats["catalog_bytes"] > 0 and data["httpx_body_bytes"] > 0
    elif "by_fps" in data:
        assert set(data["by_fps"]) == {"15", "30", "50"}
        for results in data["by_fps"].values():
            for item in results.values():
                assert 0 <= item["detected"] <= data["config"]["trials"]
                assert 0 <= item["clean_flags"] <= data["config"]["trials"]
                if item["exact_spans"] is not None:
                    assert 0 <= item["exact_spans"] <= item["detected"]
    elif "best_view_scores" in data:
        assert data["episodes"] == 100 and len(data["best_view_scores"]) == 4950
        assert data["peak_rss_bytes"] > 0 and data["elapsed_seconds"] > 0
        assert data["vision_rows"] == 300 and data["images"] > 0
        assert np.isclose(data["images_per_second"], data["images"] / data["elapsed_seconds"])
    elif "pixels_sha256" in data:
        assert len(bytes.fromhex(data["pixels_sha256"])) == 32
        assert data["images"] == 1113 and data["episodes"] == 100
        assert data == files["droid_100-pixels-1.json"]
    elif "thresholds" in data:
        from bench.thresholds import compare

        repeat = "repeat" in path.name
        trials = [
            files[f"droid_100-sustained-{dtype}.json"]
            for dtype in (("fp16", "fp16-repeat") if repeat else ("fp32", "fp16"))
        ]
        assert data == compare(*trials)
    elif "crops" in data:
        from collections import Counter

        rows = data["crops"]
        assert len({r[0] for r in rows}) == 48
        assert len({tuple(r[:3]) for r in rows}) == len(rows)
        counts = Counter(r[2] for r in rows)
        assert counts.pop("different_take") == 48 * 23
        assert len(counts) == 6 and set(counts.values()) == {48}
        for eid, target, case, error, previous, accepted in rows:
            assert (eid != target) == (case == "different_take")
            assert error is None or 0 <= error < np.inf
            assert not accepted or error is not None and error <= 0.15
            assert previous == (accepted and error <= 0.075)
    elif "runs" in data:
        runs = data["runs"]
        probe = path.name.endswith("-fp16.json")
        if probe:
            assert [r["vision_dtype"] for r in runs] == ["fp32", "fp16", "fp16"]
            assert all(r["image_batch_size"] == 12 for r in runs)
            assert all(0 <= r["max_cosine_change"] <= 2 and r["changed_pairs"] >= 0 for r in runs)
        else:
            assert [r["image_batch_size"] for r in runs] == [None, 12, 12, None]
        for r in runs:
            assert r["prefetch"] == bool(r["image_batch_size"])
            if not probe:
                assert r["pairs_at_097"] == runs[0]["pairs_at_097"]
            for key in ("vision_rows", "text_rows", "images"):
                assert r[key] == runs[0][key]
            assert r["vision_calls"] > 0 and r["images"] > 0
            assert r["elapsed_seconds"] > 0 and 0 <= r["max_abs_error"] < np.inf
            if not probe:
                assert r["max_abs_error"] <= 1e-4
            assert np.isclose(r["images_per_second"], r["images"] / r["elapsed_seconds"])
    elif "trials" in data:
        from collections import Counter

        for split in ("original", "holdout"):
            trials = [t for t in data["trials"] if t["split"] == split]
            counts = Counter(t["case"] for t in trials)
            assert counts.pop("different_take") == 132
            assert len(counts) == 8 and set(counts.values()) == {12}
            assert len({(t["episode"], t["target"], t["case"]) for t in trials}) == len(trials)
            for t in trials:
                error = t["error"]
                assert t["strict"] == (error is not None and error <= 0.05)
                assert not t["strict"] or t["tolerant"]
                assert not t["tolerant"] or 0 <= error <= 0.075
                assert (t["episode"] != t["target"]) == (t["case"] == "different_take")
    elif "vision_archive" in data:
        assert data["vision_archive"] == path.name.replace("-motion.json", "-siglip.json")
        vision = files[data["vision_archive"]]
        n = len(vision["episodes"])
        assert set(data["errors"]) == {"copy", "trim", "shift"}
        assert data["max_error"] == 0.05
        for matrix in data["errors"].values():
            assert np.shape(matrix) == (n, n)
            assert all(x is None or 0 <= x < np.inf for row in matrix for x in row)
        assert set(data["stress"]) == {"reversed", "noise_1pct", "noise_5pct"}
        for values in data["stress"].values():
            assert len(values) == n and all(x is None or 0 <= x < np.inf for x in values)
        assert data["gates"] == summarize(vision, data["errors"])
    elif "results" in data:
        if "-holdout-" in path.name:
            baseline = files[path.name.replace("-holdout-", "-")]
            assert not set(data["episodes"]).intersection(baseline["episodes"])
            for field in ("camera", "snapshot", "revision", "model"):
                assert data[field] == baseline[field]
        n = len(set(data["episodes"]))
        assert n == len(data["episodes"]) == 12
        assert set(data["results"]) == {"copy", "jpeg35", "trim", "shift", "dimmer"}
        for result in data["results"].values():
            matrix = np.array(result["cosine"])
            assert matrix.shape == (n, n) and np.all(np.abs(matrix) <= 1)
            assert result["thresholds"] == {str(t): score(matrix, t) for t in THRESHOLDS}
    elif "summary" in data:
        for kind in ("spike", "freeze"):
            baseline = [r[kind] for r in data["episodes"] if kind in r]
            trials = [r for r in baseline if r["changed"] and not r["baseline_exact"]]
            assert data["summary"][kind] == {
                "controls": len(baseline),
                "baseline_flagged": sum(r["baseline_flag"] for r in baseline),
                "injections": len(trials),
                "exact": sum(r["injected_exact"] for r in trials),
            }
    else:
        assert path.name == "pilot-flags.json"
        assert data["flagged"] <= data["episodes"] == 5000


def verify(archive: Path):
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    expected = manifest["sha256"]
    assigned = [name for series in manifest["series"] for name in series["files"]]
    assert sorted(assigned) == sorted(expected), "Missing or duplicate provenance"
    files = {}
    with archive.open("rb") as stream:
        if hashlib.sha256(stream.read()).hexdigest() != manifest["archive"]["sha256"]:
            raise ValueError("Benchmark ZIP checksum mismatch")
        stream.seek(0)
        with ZipFile(stream) as z:
            assert sorted(z.namelist()) == sorted(expected), "Archive file list changed"
            for name, checksum in expected.items():
                raw = z.read(name)
                assert hashlib.sha256(raw).hexdigest() == checksum, name
                if name.endswith(".json"):
                    files[name] = json.loads(raw)
                else:
                    assert raw == (ROOT / name).read_bytes(), name
    for name, data in files.items():
        check(Path(name), data, files)
    print(f"Verified {len(expected)} archived files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded benchmark ZIP")
    verify(parser.parse_args().archive)
