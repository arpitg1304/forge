# `forge.catalog`

An append-only, queryable registry of episodes — the system-of-record layer for
Forge. This is **Phase 1** of the [Forge Data Engine design](../../docs/forge_data_engine_design.md):
the `episodes` and `quality_scores` tables plus ingest, query, and stats.

## Why

Forge on its own operates one dataset at a time. Labs that collect thousands of
episodes a day need a single growing corpus where every episode is registered
once, annotated with derived signals (quality now; embeddings/dedup later), and
queryable for curation. The catalog is that corpus.

Design commitments (Phase 1 slice of them):

- **Append-only & immutable.** Raw data is never touched; derived facts are
  versioned annotations. Every write is a new part-file; nothing is rewritten.
- **Zero-server.** Parquet files in a directory or bucket, queried by embedded
  DuckDB. No database to run.
- **Open & portable.** Plain partitioned Parquet — readable by pandas / Polars /
  Spark without Forge.
- **Local or cloud, identical.** Local dir, `s3://`, `gs://`, or `memory://`
  behave the same (fsspec under the hood).

## Architecture

```
                    Catalog  (single entry point)
                   /        \
        WRITES (pyarrow)     READS (DuckDB / SQL)
              |                     |
   writer.py  |                     |  catalog.sql(), views
  (part-files + manifests)   (reads only manifested files)
              |                     |
              └─────  Parquet tables in <root>/ ─────┘
```

Strict division of labor:

- **`schema.py`** — the pyarrow schemas, `SCHEMA_VERSION`, `SCORER_VERSION`, and
  `validate_rows()` (every write is validated, failing loudly on mismatch).
- **`writer.py`** — the *only* module that writes into a catalog directory.
- **`catalog.py`** — the `Catalog` class: `init`/`open`, `sql()`, `commit_batch`,
  `stats()`, and the DuckDB views. Reads only.
- **`ingest.py`** — the ingest pipeline (discover → hash → skip → register →
  score → stage), reusing existing Forge readers and the quality scorer.
- **`cli.py`** — `forge catalog init/stats`, `forge ingest`, `forge query`.

> **Invariant:** nothing outside `writer.py` writes catalog files; nothing reads
> catalog data except through `Catalog.sql()`.

## Sampling and concurrent ingest

`forge ingest hf://lerobot/pusht -c ./catalog --limit 100 --seed 42` samples
each source before checking existing hashes. Hub LeRobot v3 sources use
metadata and projected Parquet reads. The original URI is kept for embedding.
Omit the seed to take a prefix. Omit both options to ingest every episode.

Local ingests may score concurrently. A short file lock protects hash rechecks
and commits, so overlapping selections register each episode once. Readers
use one manifest snapshot per query. Object-store catalogs do not have a
distributed lock. Use non-overlapping selections there.

## Storage layout

```
<catalog-root>/
├── catalog.json                              # schema_version, forge version, created_at
├── episodes/ingest_date=YYYY-MM-DD/part-<uuid>.parquet
├── quality_scores/ingest_date=YYYY-MM-DD/part-<uuid>.parquet
└── _batches/<batch_id>/
    ├── manifest-<uuid>.json                  # commit marker (one per flush)
    └── _checkpoint.json                      # progress marker (mutable)
```

## Commit protocol (atomicity)

1. A flush writes all its part-files first.
2. It then writes a uniquely-named `manifest-<uuid>.json` **last** — the commit
   marker listing exactly the files it produced.
3. **Reads only ever load files named in a committed manifest.** Part-files left
   by a crash before its manifest landed are invisible to every query — so a
   query never sees a partially-committed batch.

On local filesystems each file is written to a temp name and renamed into place
(atomic appearance); on object stores the PUT is itself atomic.

Recovery is automatic: a crashed ingest leaves orphan part-files and no manifest;
re-running skips already-committed episodes by **content hash** and re-does only
the lost ones. Orphan detection is exposed (`Catalog.orphan_part_files()`) so a
future `gc` can clean them — Phase 1 leaves the convention in place but does not
delete.

## Schemas

`episodes` — one row per ingested episode, facts only (id, `content_hash`,
source, robot/task/language, frame/time/fps, cameras, dims, ingest provenance,
and an `extra` map escape hatch).

`quality_scores` — one row per `(episode_id, scorer_version)`: `overall_score`
plus one column per Forge quality metric (`ldlj`, `sparc`, `dead_fraction`,
`gripper_chatter_rate`, `joint_path_length`, `overall_saturation`,
`mean_entropy`, `psd_high_fraction`, `state_action_consistency`,
`static_fraction`, `jitter_ratio`), `flags`, and `computed_at`. Re-scoring the
corpus appends new rows under a new `scorer_version`; old rows remain for
reproducibility.

`catalog.json` records `schema_version`; Forge refuses to open a catalog written
by a newer version than it understands.

## Content hashing

`content_hash` is an xxh3 of the episode's **proprio stream** (state/action/
timestamp, streamed frame-by-frame) plus a shape signature. It's deterministic
and per-episode, which is what makes re-ingest idempotent. Forge readers expose
logical episodes rather than per-episode byte ranges (multiple episodes often
share one parquet/video file), so hashing content is the portable choice;
images are excluded (expensive to decode, and proprio is a strong fingerprint
for teleop data).

## Query surface

Views/macros registered on every connection:

- `episodes`, `quality_scores`, `embeddings`, `dedup_edges`, `curation_labels`
  — the raw tables.
- `v_latest_quality` — the quality row for the newest `scorer_version` per
  episode (then most recent `computed_at`).
- `v_curation` — the latest label per episode (append-log, newest wins).
- `v_dup_losers(threshold, policy)` — a table macro returning the episodes that
  *lose* a near-dup pairing under a policy.

```python
cat.sql("SELECT task, count(*) FROM episodes GROUP BY task")   # -> pyarrow.Table
```

## Dedup, curation & Studio (Phase 3)

- **`dedup_edges`** — near-duplicate pairs as *facts*: `(episode_a, episode_b,
  similarity, model_id, method)`, canonical order `a < b`. Which episode "wins"
  is decided at curation, never baked into the edge. `forge catalog dedup`
  computes them from the Phase 2 embeddings (cosine, max over shared cameras;
  idempotent). Exact cosine runs in upper-triangular blocks with no episode cap.
  `--block-size` defaults to 2048. Smaller blocks reduce temporary memory.
  Compute remains quadratic. Memory also scales with the vectors and the
  number of matching pairs. See the [benchmark commands](../../bench/README.md).
- **`curation_labels`** — an append-log of decisions (`approved` / `rejected` /
  `held`); latest row wins per episode, history preserved. `forge curate`
  selects episodes three ways — a SQL `--where` predicate, an explicit `--ids`
  list, or a `--from` selection file — so **semantic search and Forge Studio can
  drive curation, not just SQL**. It then resolves near-dup losers under a
  **policy** (`keep-higher-quality` / `keep-longer` / `keep-first`) and labels
  survivors approved, losers rejected. `forge search --save sel.json` and
  Studio's dedup tab both emit the `{episode_ids, source}` selection file that
  `--from` consumes, and the `source` is recorded in `labeled_by` for provenance.
- **Review reasons** default to `explicit_selection`, `filter_match` or
  `all_episodes`. Use `--reason-code` to override the selection code and
  `--reason` for notes. Dedup rejections use `near_duplicate` and record the
  policy in `labeled_by`. Older label rows return null codes.
- **`forge studio`** ([studio.py](studio.py)) renders a self-contained, themed
  HTML app (Overview · Corpus · Dedup review · Snapshot) from real catalog data
  and embedded video thumbnails — the design system matches the Forge Studio
  mockup and the `forge visualize` dark theme. One shareable file, no server.

The per-dataset `forge dedup` (perceptual-hash → cleaned dataset) is a separate,
unchanged command; catalog-level dedup lives under `forge catalog dedup`.

## Example

[`catalog_example_droid_100/`](catalog_example_droid_100/) is a small, ready-to-query
catalog built from the `lerobot/droid_100` dataset (100 episodes, ~44 KB). Its
[README](catalog_example_droid_100/README.md) has example queries and the exact
commands to reproduce it (from a local MinIO `s3://` source, or straight from
`hf://` with no MinIO).

```bash
forge catalog stats -c forge/catalog/catalog_example_droid_100
```

## Not yet

Snapshots + training-set export (Phase 4: `forge snapshot create/materialize`);
frame/segment-level embeddings and Lance/ANN for >100k episodes (Phase 5);
distributed execution, distributed locking, compaction, and gc. The manifest convention is
in place so gc becomes possible later, but it is not implemented.

## Quality scorer compatibility

New scores use `q-v2-proprio`. Gripper channels and physical command limits are
explicit, and unsupported motion can leave `overall_score` null. Existing rows
remain available with their original scorer version. Recompute quality reports
and recalibrate thresholds before comparing old and new results. Re-ingesting
an unchanged episode does not automatically refresh its catalog score. Detailed
quality events are stored in report exports; see the [quality guide](../quality/README.md).
