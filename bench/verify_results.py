"""Verify the archived curation measurements without network or model access."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bench.motion import summarize
from bench.perceptual import THRESHOLDS, score

ROOT = Path(__file__).resolve().parents[1] / "docs/reports/curation_cpu"


def check(path, data):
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
    elif "vision_archive" in data:
        assert data["vision_archive"] == path.name.replace("-motion.json", "-siglip.json")
        vision = json.loads((path.parent / data["vision_archive"]).read_text())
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
            baseline = json.loads(path.with_name(path.name.replace("-holdout-", "-")).read_text())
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


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    files = {
        p.relative_to(ROOT).as_posix(): p
        for p in ROOT.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    assigned = [name for series in manifest["series"] for name in series["files"]]
    assert len(assigned) == len(files) and set(assigned) == files.keys()
    assert files.keys() == manifest["sha256"].keys(), "Archive file list changed"
    for name, path in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"][name], name
        if path.suffix == ".json":
            check(path, json.loads(path.read_text()))
    print(f"Verified {len(files)} archived files")


if __name__ == "__main__":
    main()
