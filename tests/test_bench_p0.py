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
