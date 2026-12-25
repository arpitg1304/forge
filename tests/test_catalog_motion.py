"""Motion confirmation for visually similar demonstrations."""

import json

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")
pytest.importorskip("xxhash")

from forge.catalog import Catalog  # noqa: E402
from forge.catalog.ingest import _episode_content_hash  # noqa: E402
from forge.catalog.motion import Trace, alignment_error, trace  # noqa: E402
from forge.cli import app  # noqa: E402
from forge.core.models import Episode, Frame  # noqa: E402
from forge.formats.registry import FormatRegistry  # noqa: E402


def trajectory():
    t = np.arange(100) / 10
    return np.column_stack([np.sin(t), np.cos(t)])


def test_alignment_and_abstention():
    q = trajectory()
    full = Trace(q, 10)
    trimmed = Trace(q[10:90], 10)
    assert alignment_error(full, trimmed) == alignment_error(trimmed, full) == 0
    assert alignment_error(full, Trace(q[::-1], 10)) > 0.05
    assert alignment_error(full, Trace(q + 1, 10)) > 0.05
    for invalid in (
        None,
        Trace(q[:70], 10),
        Trace(q, 20),
        Trace(q[:, :1], 10),
        Trace(q * 0, 10),
        Trace(q[:, :1].repeat(2, axis=1) * [1, 0], 10),
    ):
        assert alignment_error(full, invalid) is None


def test_invalid_observations_abstain():
    frames = [Frame(index=i, timestamp=i / 10, state=x) for i, x in enumerate(trajectory())]
    assert trace(frames, 10) is not None
    assert trace(frames[:10], 10) is None
    frames[2].timestamp += 0.5
    assert trace(frames, 10) is None
    frames[2].timestamp = 0.2
    frames[3].state[0] = np.nan
    assert trace(frames, 10) is None


def test_motion_cli_selection_and_no_writes(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from forge.catalog.embed import _emb_row

    q = trajectory()
    noisy = q + np.random.default_rng(11).normal(size=q.shape) * q.std(axis=0) * 0.06
    source = [q, q[10:90], q[::-1], noisy]

    def episodes(path):
        for i, states in enumerate(source):
            frames = [Frame(index=j, timestamp=j / 10, state=x) for j, x in enumerate(states)]
            yield Episode(str(i), fps=10, _frames_cache=frames)

    monkeypatch.setattr(FormatRegistry, "detect_format", lambda path: "test")
    monkeypatch.setattr(
        FormatRegistry,
        "get_reader",
        lambda fmt: type(
            "Reader",
            (),
            {
                "read_episodes": staticmethod(episodes),
            },
        )(),
    )
    cat = Catalog.init(str(tmp_path / "catalog"))
    now = datetime.now(timezone.utc)
    records, embeddings = [], []
    for ep in episodes(None):
        frames = ep.load_frames()
        records.append(
            dict(
                episode_id=ep.episode_id,
                content_hash=_episode_content_hash(ep, frames),
                source_uri=str(tmp_path),
                source_format="test",
                num_frames=len(frames),
                cameras=[],
                duration_s=len(frames) / 10,
                extra={},
                fps=10,
                ingest_batch_id="batch",
                ingested_at=now,
            )
        )
        embeddings.append(
            _emb_row(ep.episode_id, "test", "episode", "cam", "mean", 2, [1, 0], 1, now)
        )
    cat.commit_batch(episodes=records, embeddings=embeddings)
    args = [
        "curate",
        "-c",
        cat.root_uri,
        "--ids",
        "0,1,2",
        "--dedup",
        "0.97",
        "--dedup-policy",
        "keep-longer",
        "--verify-motion",
        "--json",
    ]
    runner = CliRunner()
    result = runner.invoke(app, [*args, "--dry-run"])
    assert result.exit_code == 0, (result.output, result.exception)
    preview = json.loads(result.stdout)["data"]
    assert preview["motion_candidates"] == 3
    assert preview["motion_matches"] == [{"keep": "0", "reject": "1", "cosine": 1, "error": 0}]
    noisy_args = ["0,3" if arg == "0,1,2" else arg for arg in args]
    strict = runner.invoke(app, [*noisy_args, "--dry-run"])
    assert json.loads(strict.stdout)["data"]["rejected"] == 0
    relaxed = runner.invoke(app, [*noisy_args, "--dry-run", "--allow-motion-noise"])
    assert json.loads(relaxed.stdout)["data"]["rejected"] == 1
    assert cat.sql("SELECT * FROM curation_labels").num_rows == 0
    assert cat.sql("SELECT * FROM dedup_edges").num_rows == 0
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert cat.sql(
        "SELECT episode_id, reason_code FROM v_curation WHERE label='rejected'"
    ).to_pylist() == [{"episode_id": "1", "reason_code": "motion_verified_duplicate"}]
    source[0] = q + 3
    result = runner.invoke(app, args)
    assert result.exit_code != 0
    assert cat.sql("SELECT * FROM curation_labels").num_rows == 3


def test_between_sample_change_and_constant_pose():
    q = trajectory()
    shifted = q.copy()
    skipped = set(range(len(q))) - set(np.linspace(0, len(q) - 1, 64).round().astype(int))
    shifted[min(skipped), 0] += 2
    assert alignment_error(Trace(q, 10), Trace(shifted, 10)) > 0.05
    assert (
        alignment_error(Trace(np.c_[q, np.ones(len(q))], 10), Trace(np.c_[q, np.zeros(len(q))], 10))
        > 0.05
    )


def test_real_lerobot_reader_and_prior_visual_edges(tmp_path):
    from datetime import datetime, timezone

    from forge.catalog.dedup import compute_dedup_edges, curate
    from forge.catalog.embed import _emb_row
    from forge.catalog.ingest import ingest
    from forge.core.models import DatasetInfo
    from forge.formats.lerobot_v3.writer import LeRobotV3Writer, LeRobotV3WriterConfig

    pytest.importorskip("pandas")
    q = trajectory()
    source = tmp_path / "data"
    episodes = []
    for i, seq in enumerate([q, q[10:90], q[::-1]]):
        frames = [Frame(index=j, timestamp=j / 10, state=x, action=x) for j, x in enumerate(seq)]
        episodes.append(Episode(f"episode_{i:06d}", fps=10, _frames_cache=frames))
    info = DatasetInfo(
        path=source,
        format="lerobot-v3",
        num_episodes=3,
        total_frames=280,
        inferred_fps=10,
        inferred_robot_type="test",
    )
    LeRobotV3Writer(LeRobotV3WriterConfig(fps=10, robot_type="test", task="test")).write_dataset(
        iter(episodes), source, dataset_info=info
    )
    cat = Catalog.init(str(tmp_path / "catalog"))
    assert ingest([str(source)], cat, strict=True).ingested == 3
    rows = cat.sql("SELECT episode_id, num_frames FROM episodes").to_pylist()
    cat.add_embeddings(
        [
            _emb_row(
                r["episode_id"],
                "test",
                "episode",
                "cam",
                "mean",
                2,
                [1, 0],
                1,
                datetime.now(timezone.utc),
            )
            for r in rows
        ]
    )
    assert compute_dedup_edges(cat).pairs_found == 3
    result = curate(cat, verify_motion=True, dedup_threshold=0.97, dedup_policy="keep-longer")
    assert result.rejected == 1
    assert result.motion_matches[0]["reject"] == next(
        r["episode_id"] for r in rows if r["num_frames"] == 80
    )
    assert cat.sql("SELECT * FROM dedup_edges").num_rows == 3


def test_noise_is_opt_in_and_requires_diffuse_errors():
    from forge.catalog.motion import motion_match

    q = trajectory()
    scale = q.std(axis=0)
    base = Trace(q, 10)
    noisy = Trace(q + np.random.default_rng(11).normal(size=q.shape) * scale * 0.06, 10)
    raw, accepted = motion_match(base, noisy)
    assert 0.05 < raw < 0.075 and not accepted
    assert motion_match(base, noisy, allow_noise=True) == (raw, True)
    spike = q.copy()
    spike[50] += 0.6 * scale
    for changed in (spike, q + 0.06 * scale, q + 0.085 * scale * q, q[::-1]):
        assert not motion_match(base, Trace(changed, 10), allow_noise=True)[1]
    assert motion_match(None, noisy, allow_noise=True) == (None, False)


def test_noise_flag_requires_motion_before_writes(tmp_path):
    cat = Catalog.init(str(tmp_path / "cat"))
    result = CliRunner().invoke(app, [
        "curate", "-c", cat.root_uri, "--allow-motion-noise", "--json"
    ])
    assert result.exit_code != 0
    assert "--verify-motion" in result.stdout
    assert cat.sql("SELECT * FROM curation_labels").num_rows == 0


def test_noise_on_trimmed_motion_has_local_and_full_limits():
    from forge.catalog.motion import motion_match

    rng = np.random.default_rng(17)
    state = rng.normal(size=(500, 3))
    state[:50, 0] *= 5
    full = Trace(state, 10)
    crop = state[50:-50]
    noise = rng.normal(size=crop.shape)
    query = Trace(crop + noise * [0.11, 0.04, 0.04], 10)
    error = alignment_error(full, query)
    assert 0.075 < error < 0.15
    assert motion_match(full, query) == (error, False)
    assert motion_match(query, full, allow_noise=True) == (error, True)
    for delta in (noise * [0.17, 0, 0], noise * [0, 0.1, 0], [0.11, 0, 0]):
        assert not motion_match(full, Trace(crop + delta, 10), allow_noise=True)[1]
    assert not motion_match(query, Trace(crop, 10), allow_noise=True)[1]
