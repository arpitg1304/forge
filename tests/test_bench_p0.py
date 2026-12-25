"""The CPU benchmarks should fail closed and report paired outcomes."""

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("xxhash")


def test_paired_cases():
    from bench.corruptions import measure

    results = measure(30, 2, 42)
    assert len(results) == 11
    assert measure(15, 1, 42)["psd_high_band_chatter"]["unavailable"] == 1
    assert results["psd_high_band_chatter"]["unavailable"] == 0
    assert not any(row["clean_flags"] for row in results.values())
    for name in ("timestamp_gaps", "black_frames", "frozen_frames", "stuck_joint_candidate/whole"):
        assert results[name]["detected"] == results[name]["exact_spans"] == 2
    assert results["nan_in_actions"] == {"clean_flags": 0, "detected": 2, "exact_spans": None}


def test_hub_meter(monkeypatch):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("huggingface_hub")
    from bench import hub

    original = httpx.Response.iter_raw

    def fake_run(args):
        response = httpx.Response(200, stream=httpx.ByteStream(b"abc"))
        response.read()
        return {"stats": {"ingested": 1, "skipped": 0, "failed": 0}}

    monkeypatch.setattr(hub, "run", fake_run)
    assert hub.measure("hf://org/example", 1)["httpx_body_bytes"] == 3
    with pytest.raises(RuntimeError, match="Incomplete"):
        hub.measure("hf://org/example", 2)
    assert httpx.Response.iter_raw is original

    def open_video(args):
        hub.HfFileSystem().open("datasets/org/example/videos/test.mp4")

    monkeypatch.setattr(hub, "run", open_video)
    with pytest.raises(RuntimeError, match="Unexpected video"):
        hub.measure("hf://org/example", 1)


def test_perceptual_query_labels():
    import numpy as np

    from bench.perceptual import evaluate

    vectors = np.array([[0.4, 0], [0, 0.5]], dtype=np.float32)
    result = evaluate({"original": vectors, "copy": vectors.copy()})["copy"]
    assert result["thresholds"]["0.97"]["f1"] == 1
    assert result["legacy_dot_0.97"]["tp"] == 0
    ambiguous = evaluate({"original": vectors, "copy": vectors[[0, 0]]})["copy"]
    assert ambiguous["thresholds"]["0.97"]["fp"] == 1
    assert ambiguous["thresholds"]["0.97"]["fn"] == 1


def test_precision_sweep_tracks_identity_and_threshold_equality():
    from bench.thresholds import compare

    base = dict(
        hashes=["a", "b", "c"],
        episodes=3,
        snapshot="data",
        revision="model",
        sample_hz=1,
        images=3,
        vision_rows=3,
        best_view_scores=[0.97, 0.9699, 0.8],
    )
    new = dict(base, best_view_scores=[0.9699, 0.97, 0.8])
    result = compare(base, new)["thresholds"]["0.97"]
    assert result["gained"] == result["lost"] == 1
    assert result["within_001"] == result["changed_within_001"] == 2
    with pytest.raises(ValueError, match="hashes"):
        compare(base, dict(new, hashes=["b", "a", "c"]))
    with pytest.raises(ValueError, match="scores"):
        compare(base, dict(new, best_view_scores=[0.9]))


def test_archive_verification_checks_zip_and_members(tmp_path, monkeypatch):
    import hashlib
    import json
    from zipfile import ZipFile

    from bench import verify_results

    monkeypatch.setattr(verify_results, "ROOT", tmp_path)
    archive = tmp_path / "results.zip"
    payload = b'{"flagged": 3, "episodes": 5000}'
    with ZipFile(archive, "w") as z:
        z.writestr("pilot-flags.json", payload)
    manifest = {
        "archive": {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest()},
        "series": [{"files": ["pilot-flags.json"]}],
        "sha256": {"pilot-flags.json": hashlib.sha256(payload).hexdigest()},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    verify_results.verify(archive)
    assert not (tmp_path / "pilot-flags.json").exists()
    manifest["sha256"]["pilot-flags.json"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(AssertionError, match="pilot-flags"):
        verify_results.verify(archive)
    archive.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_results.verify(archive)
