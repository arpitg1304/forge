# Reproducible catalog benchmarks

Run from the repository root. Each invocation creates a temporary catalog and
prints a JSON object with configuration, platform, versions, elapsed time,
throughput and stage timings. Redirect stdout to keep a result.

```bash
python -m pip install -e '.[catalog,hub,lerobot,zarr,video]'
DATA=sample_data/zarr/pusht/pusht_cchi_v7_replay.zarr
python -m bench.run ingest "$DATA" --limit 5 --seed 42 > ingest.json
python -m bench.run ingest hf://lerobot/pusht --limit 5 > hub.json
python -m bench.run decode "$DATA" --limit 2 > decode.json
python -m bench.run dedup --episodes 50415 --dim 128 --pairs 500 --answer-key pairs.json > dedup.json
```

For embedding, install `python -m pip install -e '.[embed]'` and use a local video
dataset. The model may download weights on its first use.

```bash
python -m bench.run embed ./dataset --model siglip-so400m --device auto --limit 20 --seed 42 --sample-hz 1 > embed.json
```

## Timing boundaries

- **Ingest** measures source resolution through the last checkpoint. Frame
  loading and hashing, scoring, and commit times exclude reader iteration and
  setup. A seed requires a reported episode count and stable reader ordering.
  Unselected episodes can still cost metadata or Parquet reads.
- **Decode** counts each camera image separately. The inner timer measures
  lazy image loads. End-to-end time includes source resolution and iteration.
  Use a local LeRobot video dataset for codec throughput. The bundled Zarr
  example measures array loading.
- **Embed** prepares a sampled catalog before starting the clock. Total time
  includes model initialization, source reads and catalog writes. Separate
  timers measure sampled image loads and vision model calls. Image throughput
  uses the latter. Report the device, cache state and model for comparisons.
- **Dedup** measures catalog reads, blocked exact cosine and edge writes.
  Generation and evaluation are excluded. Comparisons take quadratic time.
  Smaller `--block-size` values save temporary memory. Dense results still
  require memory proportional to the number of matches.

## Answer key

`--pairs N` plants N disjoint pairs between the beginning and end of a seeded
corpus of random unit vectors. Pairs alternate between exact copies and noisy
copies at cosine 0.98. `--answer-key` writes a JSON array of canonical ID pairs.
All other pairs count as negatives. The report includes TP, FP, FN, precision
and recall. Precision is null when no pair is predicted.

Run again with the same seed and `--threshold 0.99` to test missed positives.
These synthetic labels exercise matching and threshold behavior. They cannot
estimate perceptual accuracy on real demonstrations.

## CPU validation

See the [Mac results](../docs/reports/curation_cpu.md) for measurements and limitations.
Run each command in its own process. On macOS and Linux, `peak_rss_bytes` is the
process high-water mark through evaluation, including setup and vector generation.
Ingest also reports the sum of catalog file sizes after the final checkpoint.

```bash
python -m pip install 'huggingface_hub>=1' httpx
python -m bench.hub hf://lerobot/droid_1.0.1@71da9dcba338f53889907ac5762a2ebc6c2e55ff --limit 100
python -m bench.corruptions --trials 10 --seed 42
```

The Hub benchmark reads the first N episodes and rejects short runs. It blocks
snapshot fallback and video opens through HfFileSystem. The byte count covers
synchronous HTTPX raw response bodies, including API metadata and retries.
It excludes headers, TLS and traffic through other clients. Run it in isolation
because the instrumentation patches process-wide methods during ingest.

The corruption benchmark changes one signal per synthetic example and checks
the corresponding flag against a paired control. Counts are per case and FPS.
An exact span requires matching start and exclusive end frames, plus the
correct channel for flat joints. Null means no event span is being tested.
