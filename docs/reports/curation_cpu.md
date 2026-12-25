# Forge curation on Apple M5 Pro

December 24, 2026 · 64 GiB unified memory · macOS 26.3.2 · Python 3.12.13 · NumPy 2.2.6 · DuckDB 1.5.4 · PyArrow 23.0.1

The [raw measurements](curation_cpu/) come from the Forge implementation at
`7ac720b` with the [benchmark instrumentation](../../bench/README.md) added here.
These are individual runs on a working laptop. Some runs overlapped other
benchmarks. Use the timings as observations, not as controlled speedup estimates.
RSS includes setup, generation and evaluation. Each command starts a new process
and uses a fresh temporary catalog.

## DROID streaming ingest

The source was [LeRobot DROID 1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1/tree/71da9dcba338f53889907ac5762a2ebc6c2e55ff).
Forge read metadata and proprioception, hashed episodes, scored them and
committed the results. The benchmark blocked snapshot fallback and video
file opens. No run attempted to open a video through HfFileSystem.

| Source episodes | Registered frames | Seconds | HTTP bodies, MB | Peak RSS, MiB | Catalog bytes |
|---:|---:|---:|---:|---:|---:|
| 100 | 27,985 | 7.93 | 83.22 | 498.5 | 30,563 |
| 1,000 | 301,366 | 9.11 | 83.22 | 572.6 | 236,320 |
| 5,000 | 1,457,525 | 22.55 | 236.33 | 904.6 | 1,177,506 |
| 95,658 | 27,618,134 | 320.45 | 3,339.78 | 1,254.1 | 22,492,075 |

The [full run](curation_cpu/droid95658.json) accounted for all 95,658 source
episodes. Forge registered 95,562 at 298.2 registrations per second, skipped
96 matching content hashes and reported zero failures. The hash uses frame
count, dimension metadata, states, actions and timestamps. It excludes images,
so a match does not prove video identity. The registered frame count is 12,241
below the source total of 27,630,375. Forge counts frames only after the hash
check. The benchmark did not independently tally frames in skipped episodes.

The prefixes overlap. Initial metadata and Parquet reads make cost per episode
higher on small samples. HTTPX 0.28.1 counted synchronous response body bytes
with huggingface_hub 1.8.0. This excludes HTTP headers and transport overhead.
Cache state was uncontrolled. The timer excludes the catalog size scan.

The [first 5,000 registered episodes](curation_cpu/pilot-flags.json) had
4,996 numeric scores and 523 episodes with at least one flag. Of these, 507
had a flat state channel, 95 were mostly static and 62 had dead actions.
Flags overlap. A stationary channel can be intentional, so these counts are
review candidates, not verified failures. The [query](curation_cpu/pilot-flags.sql)
ran against the committed prefix of the live catalog during the larger run.

## Synthetic exact deduplication

| Vectors | Dimensions | Seconds | Peak RSS, MiB |
|---:|---:|---:|---:|
| 10,000 | 128 | 0.23 | 272 |
| 50,415 | 128 | 3.07 | 427 |
| 100,000 | 128 | 11.22 | 628 |
| 250,000 | 128 | 65.48 | 1,161 |
| 10,000 | 1,152 | 0.33 | 599 |
| 50,415 | 1,152 | 5.02 | 1,920 |

Each run recovered all 250 exact copies and 250 perturbed pairs at cosine
0.98, with zero extra matches at threshold 0.97. All vectors were synthetic,
including the 1,152-dimensional runs. This checks the matching implementation.
It cannot tell us how well embeddings distinguish similar robot tasks.
The timer includes reading vectors, blocked comparisons and writing matches.
At 250,000 vectors the search covers 31,249,875,000 distinct pairs.

## Controlled quality checks

Each of ten cases used ten six-second synthetic trajectories or generated
image sequences at each of 15, 30 and 50 FPS. The seed controls signal phase,
fault position and image pixels. The paired controls had zero occurrences
of the specific flag under test. The controls are simple, so this does not
estimate the false positive rate on demonstrations.

| Injected change | Flagged / injected | Exact event boundaries |
|---|---:|---:|
| NaN or infinity in an action | 60 / 60 | No span tested |
| Repeated or reversed timestamp | 60 / 60 | No span tested |
| About half a second of missing observations | 30 / 30 | 30 / 30 |
| One state channel constant throughout | 30 / 30 | 30 / 30 |
| One state channel constant for one second | 0 / 30 | 0 / 30 |
| One black camera frame | 30 / 30 | 30 / 30 |
| One second of repeated camera frames | 30 / 30 | 30 / 30 |
| Single action value set to 100 | 20 / 30 | No span tested |

The flat-channel check requires a constant value throughout the episode.
Short holds need separate validation against normal robot behavior. The
action experiment uses high-frequency chatter as a proxy. At 15 FPS its
8 Hz band is above Nyquist, so all ten trials correctly reported that metric
as unavailable. A dedicated spike detector would need a different signal.

## Reproduce

Install the [benchmark dependencies](../../bench/README.md) and run from the repository root.
The DROID runs transfer data over the network. Choose a smaller limit for a pilot.

```bash
source_uri=hf://lerobot/droid_1.0.1@71da9dcba338f53889907ac5762a2ebc6c2e55ff
python -m bench.hub "$source_uri" --limit 95658
python -m bench.corruptions --trials 10 --seed 42
for n in 10000 50415 100000 250000; do
  python -m bench.run dedup --episodes "$n" --dim 128 --pairs 500
done
for n in 10000 50415; do
  python -m bench.run dedup --episodes "$n" --dim 1152 --pairs 500
done
```
