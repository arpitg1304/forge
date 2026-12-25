"""Tests for catalog dedup + curation + studio (Phase 3).

Uses hand-built embedding vectors (no torch) so two episodes are near-identical
and reliably form a near-dup pair.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from forge.catalog import Catalog  # noqa: E402
from forge.catalog.dedup import compute_dedup_edges, curate  # noqa: E402
from forge.catalog.schema import (  # noqa: E402
    CURATION_LABELS_SCHEMA,
    DEDUP_EDGES_SCHEMA,
    CatalogSchemaError,
    validate_rows,
)

_MODEL = "fake@t"


def _now():
    return datetime.now(timezone.utc)


def _unit(vec) -> list:
    v = np.asarray(vec, dtype=np.float32)
    return (v / (np.linalg.norm(v) or 1.0)).tolist()


def _ep(i, score, **over) -> dict:
    row = {
        "episode_id": f"e{i}", "content_hash": f"h{i}", "source_uri": "/ds",
        "source_format": "zarr", "robot": "franka", "task": "pick",
        "language_instruction": f"task {i}", "operator_id": None, "scene_id": None,
        "num_frames": 100 + i, "duration_s": 5.0, "fps": 10.0, "cameras": [],
        "state_dim": 7, "action_dim": 7, "ingest_batch_id": "b", "ingested_at": _now(),
        "extra": {},
    }
    row.update(over)
    return {"ep": row, "score": score}


def _emb(eid, vec, camera="cam0") -> dict:
    return {
        "episode_id": eid, "model_id": _MODEL, "level": "episode", "camera": camera,
        "pooling": "mean", "dim": len(vec), "vector": list(vec),
        "num_frames_sampled": 4, "computed_at": _now(),
    }


@pytest.fixture
def dup_catalog(tmp_path: Path) -> Catalog:
    """Catalog where e0 and e1 are near-identical (dup); e2 is distinct."""
    cat = Catalog.init(str(tmp_path / "cat"))
    specs = [_ep(0, 8.0), _ep(1, 6.0), _ep(2, 7.0)]
    cat.commit_batch(
        episodes=[s["ep"] for s in specs],
        quality_scores=[
            {"episode_id": s["ep"]["episode_id"], "scorer_version": "q-v1",
             "overall_score": s["score"], "flags": [], "computed_at": _now()}
            for s in specs
        ],
        batch_id="b1",
    )
    # e0 ~ e1 (cosine ~1); e2 orthogonal-ish
    cat.add_embeddings([
        _emb("e0", _unit([1.0, 0.0, 0.0, 0.02])),
        _emb("e1", _unit([1.0, 0.01, 0.0, 0.0])),
        _emb("e2", _unit([0.0, 0.0, 1.0, 0.0])),
    ], batch_id="b2")
    return cat


class TestSchemas:
    def test_dedup_edge_valid_and_required(self):
        row = {
            "episode_a": "a", "episode_b": "b", "similarity": 0.98,
            "model_id": _MODEL, "method": "ann-cosine", "computed_at": _now(),
        }
        assert validate_rows([row], DEDUP_EDGES_SCHEMA, table="dedup_edges").num_rows == 1
        del row["similarity"]
        with pytest.raises(CatalogSchemaError, match="missing required"):
            validate_rows([row], DEDUP_EDGES_SCHEMA, table="dedup_edges")

    def test_curation_label_valid(self):
        row = {"episode_id": "a", "label": "approved", "reason": None,
               "labeled_by": "user:x", "labeled_at": _now()}
        assert validate_rows([row], CURATION_LABELS_SCHEMA, table="curation_labels").num_rows == 1


class TestDedup:
    def test_finds_pair_canonical_order(self, dup_catalog):
        st = compute_dedup_edges(dup_catalog, threshold=0.97)
        assert st.pairs_found == 1 and st.pairs_added == 1
        edge = dup_catalog.sql("SELECT episode_a, episode_b FROM dedup_edges").to_pylist()[0]
        assert (edge["episode_a"], edge["episode_b"]) == ("e0", "e1")  # a < b

    def test_threshold_excludes_distinct(self, dup_catalog):
        # High threshold: only the true dup; e2 never pairs.
        compute_dedup_edges(dup_catalog, threshold=0.97)
        eps = dup_catalog.sql(
            "SELECT DISTINCT episode_a FROM dedup_edges "
            "UNION SELECT DISTINCT episode_b FROM dedup_edges"
        ).to_pylist()
        ids = {r["episode_a"] for r in eps}
        assert "e2" not in ids

    def test_idempotent(self, dup_catalog):
        compute_dedup_edges(dup_catalog, threshold=0.97)
        st2 = compute_dedup_edges(dup_catalog, threshold=0.97)
        assert st2.pairs_added == 0
        assert dup_catalog.sql("SELECT count(*) n FROM dedup_edges").to_pylist()[0]["n"] == 1

    def test_dup_losers_keeps_higher_quality(self, dup_catalog):
        compute_dedup_edges(dup_catalog, threshold=0.97)
        # e0 (q=8) vs e1 (q=6) -> e1 loses
        losers = dup_catalog.sql(
            "SELECT episode_id FROM v_dup_losers(0.97, 'keep-higher-quality')"
        ).to_pylist()
        assert [r["episode_id"] for r in losers] == ["e1"]

    def test_dup_losers_keep_longer(self, dup_catalog):
        compute_dedup_edges(dup_catalog, threshold=0.97)
        # e1 has more frames (101) than e0 (100) -> e0 loses under keep-longer
        losers = {r["episode_id"] for r in dup_catalog.sql(
            "SELECT episode_id FROM v_dup_losers(0.97, 'keep-longer')").to_pylist()}
        assert losers == {"e0"}


class TestCurate:
    def test_approves_and_rejects_by_policy(self, dup_catalog):
        compute_dedup_edges(dup_catalog, threshold=0.97)
        st = curate(dup_catalog, dedup_threshold=0.97, dedup_policy="keep-higher-quality",
                    label="approved")
        assert st.selected == 3
        assert st.rejected == 1  # e1 dropped
        assert st.approved == 2  # e0, e2
        labels = {r["episode_id"]: r["label"] for r in dup_catalog.sql(
            "SELECT episode_id, label FROM v_curation").to_pylist()}
        assert labels == {"e0": "approved", "e1": "rejected", "e2": "approved"}

    def test_where_filter(self, dup_catalog):
        st = curate(dup_catalog, where="overall_score >= 7.0", label="approved")
        assert st.selected == 2  # e0(8), e2(7)
        assert st.approved == 2

    def test_latest_label_wins(self, dup_catalog):
        curate(dup_catalog, where="episode_id = 'e0'", label="held")
        curate(dup_catalog, where="episode_id = 'e0'", label="approved")
        rows = dup_catalog.sql(
            "SELECT label FROM v_curation WHERE episode_id='e0'").to_pylist()
        assert len(rows) == 1 and rows[0]["label"] == "approved"
        # history preserved
        assert dup_catalog.sql(
            "SELECT count(*) n FROM curation_labels WHERE episode_id='e0'"
        ).to_pylist()[0]["n"] == 2

    def test_unknown_policy_raises(self, dup_catalog):
        with pytest.raises(ValueError, match="unknown dedup policy"):
            curate(dup_catalog, dedup_threshold=0.97, dedup_policy="bogus")

    def test_curate_by_ids(self, dup_catalog):
        st = curate(dup_catalog, ids=["e0", "e2"], label="approved")
        assert st.selected == 2 and st.approved == 2
        labels = {r["episode_id"]: r["label"] for r in dup_catalog.sql(
            "SELECT episode_id, label FROM v_curation").to_pylist()}
        assert labels == {"e0": "approved", "e2": "approved"}

    def test_curate_ids_filtered_to_existing(self, dup_catalog):
        # a typo'd / stale id never creates a dangling label
        st = curate(dup_catalog, ids=["e0", "does-not-exist"], label="held")
        assert st.selected == 1
        assert dup_catalog.sql("SELECT count(*) n FROM curation_labels").to_pylist()[0]["n"] == 1

    def test_curate_ids_intersect_where(self, dup_catalog):
        # ids [e0(q8), e1(q6)] filtered by score>=7 -> only e0
        st = curate(dup_catalog, ids=["e0", "e1"], where="overall_score >= 7", label="approved")
        assert st.selected == 1
        assert dup_catalog.sql(
            "SELECT episode_id FROM v_curation").to_pylist()[0]["episode_id"] == "e0"


class TestStudio:
    def test_generate_html(self, dup_catalog):
        from forge.catalog.studio import generate_studio

        compute_dedup_edges(dup_catalog, threshold=0.97)
        out = str(Path(dup_catalog._root) / ".." / "studio.html")
        st = generate_studio(dup_catalog, out, threshold=0.97, max_thumbnails=0)
        assert st.episodes == 3 and st.pairs == 1
        h = Path(out).read_text()
        # embedded data is valid JSON and carries the real rows
        data = json.loads(re.search(r"const FORGE_DATA = (\{.*?\});\nconst THUMBS", h, re.S).group(1))
        assert len(data["episodes"]) == 3
        assert len(data["pairs"]) == 1
        assert "Dedup review" in h and "FORGE_DATA" in h


class TestCLI:
    def test_dedup_curate_studio(self, tmp_path: Path, dup_catalog):
        from typer.testing import CliRunner

        from forge.cli import app

        runner = CliRunner()
        root = dup_catalog.root_uri

        r = runner.invoke(app, ["catalog", "dedup", "-c", root, "-t", "0.97"])
        assert r.exit_code == 0, r.output
        assert "pairs found" in r.output

        r = runner.invoke(app, ["curate", "-c", root, "--dedup", "0.97", "--label", "approved"])
        assert r.exit_code == 0, r.output
        assert "rejected" in r.output

        out = str(tmp_path / "s.html")
        r = runner.invoke(app, ["studio", "-c", root, "-o", out, "--max-thumbnails", "0"])
        assert r.exit_code == 0, r.output
        assert Path(out).exists()

    def test_search_save_then_curate_from(self, tmp_path: Path, dup_catalog):
        from typer.testing import CliRunner

        from forge.cli import app

        runner = CliRunner()
        root = dup_catalog.root_uri
        sel = str(tmp_path / "sel.json")

        # search --like needs no model; --save writes a selection file
        r = runner.invoke(app, ["search", "--like", "e0", "-c", root, "--save", sel])
        assert r.exit_code == 0, r.output
        saved = json.loads(Path(sel).read_text())
        assert "e0" in saved["episode_ids"] and "like e0" in saved["source"]

        # curate --from applies it, recording provenance in labeled_by
        r = runner.invoke(app, ["curate", "-c", root, "--from", sel, "--label", "approved"])
        assert r.exit_code == 0, r.output
        rows = dup_catalog.sql(
            "SELECT DISTINCT labeled_by FROM curation_labels WHERE label='approved'"
        ).to_pylist()
        assert any("like e0" in r["labeled_by"] for r in rows)

    def test_curate_ids_flag(self, dup_catalog):
        from typer.testing import CliRunner

        from forge.cli import app

        r = CliRunner().invoke(
            app, ["curate", "-c", dup_catalog.root_uri, "--ids", "e0,e2", "--label", "held"]
        )
        assert r.exit_code == 0, r.output
        assert "2" in r.output


@pytest.mark.parametrize("block_size", [1, 2, 8])
def test_blocked_dedup_shared_views(dup_catalog, block_size):
    dup_catalog.add_embeddings([
        _emb("e2", [1, 0], "wrist"),
        _emb("e0", [1, 0], "wrist"),
        _emb("e1", [1, 0], "wrist"),
    ])
    stats = compute_dedup_edges(dup_catalog, block_size=block_size)
    assert stats.pairs_added == stats.pairs_found == 3
    rows = dup_catalog.sql("SELECT * FROM dedup_edges").to_pylist()
    assert all(r["episode_a"] < r["episode_b"] and r["similarity"] == 1 for r in rows)
    assert compute_dedup_edges(dup_catalog, block_size=block_size).pairs_added == 0


def test_dedup_benchmark_json():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "bench.run", "dedup", "--episodes", "17", "--block-size", "4"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(result.stdout)
    assert report["stats"]["episodes"] == 17
    assert report["stats"]["pairs_found"] == 1
    assert 0 < report["stats"]["compare_seconds"] <= report["elapsed_seconds"]


def test_reasons_survive_studio_and_legacy_catalog(dup_catalog, tmp_path):
    import pyarrow as pa

    from forge.catalog.studio import _build_data, generate_studio

    old = {"episode_id": "e0", "label": "held", "reason": "check",
           "labeled_by": "reviewer", "labeled_at": _now()}
    legacy = CURATION_LABELS_SCHEMA.remove(CURATION_LABELS_SCHEMA.get_field_index("reason_code"))
    dup_catalog._writer.commit_batch(
        "old", {"curation_labels": pa.Table.from_pylist([old], schema=legacy)}, ingest_date="2026-11-01"
    )
    assert dup_catalog.sql("SELECT reason_code FROM v_curation").to_pylist() == [{"reason_code": None}]
    compute_dedup_edges(dup_catalog)
    curate(dup_catalog, ids=["e0", "e1"], reason="</script>review", reason_code="verified", dedup_threshold=0.97)
    data, wanted = _build_data(dup_catalog, 0.97, 0)
    assert not wanted
    by_id = {row["id"]: row for row in data["episodes"]}
    assert by_id["e0"]["reason_code"] == "verified"
    assert by_id["e1"]["reason_code"] == "near_duplicate"
    assert by_id["e1"]["reason"] == "</script>review"
    out = tmp_path / "studio.html"
    generate_studio(dup_catalog, str(out), max_thumbnails=0)
    assert "</script>review" not in out.read_text()
    assert "near_duplicate" in out.read_text()


def test_answer_key_crosses_batches_and_measures_errors():
    from bench.answer_key import answer_key, evaluate, generate

    v = np.vstack([x for _, x in generate(2053, 16, 8, 42)])
    np.testing.assert_allclose((v[:8] * v[::-1][:8]).sum(axis=1), [1, .98] * 4, atol=1e-6)
    key = answer_key(2053, 8)
    result = evaluate(key, [("2052", "0"), ("0", "1")])
    assert result["precision"] == 0.5 and result["recall"] == 0.125
    assert evaluate(key, [])["precision"] is None


def test_cosine_for_pooled_vectors(tmp_path):
    catalog = Catalog.init(str(tmp_path / "pooled"))
    catalog.add_embeddings([
        _emb("a", [0.5, 0.0]),
        _emb("b", [0.5, 0.0]),
        _emb("c", [2.0, 8.0]),
        _emb("d", [0.0, 0.0]),
    ])
    compute_dedup_edges(catalog, threshold=0.97, block_size=2)
    assert catalog.sql("SELECT episode_a, episode_b FROM dedup_edges").to_pylist() == [
        {"episode_a": "a", "episode_b": "b"}
    ]
