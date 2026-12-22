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
