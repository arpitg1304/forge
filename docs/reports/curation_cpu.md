# Forge curation on Apple M5 Pro

December 24, 2026 · 64 GiB unified memory · macOS 26.3.2 · Python 3.12.13 · NumPy 2.2.6 · DuckDB 1.5.4 · PyArrow 23.0.1

The [raw measurements](curation_cpu/) include an initial baseline (`e0468e8`),
an optimized sparse comparison run (`76dfb7c`) and follow-up quality and
video checks. See the [archive manifest](curation_cpu/manifest.json) and
[reproduction guide](../../bench/README.md).
These are individual runs on a working laptop. Some runs overlapped other
benchmarks. Use the timings as observations, not as controlled speedup estimates.
RSS includes setup, generation and evaluation. Warm embedding trials share a process. Other timed commands start a
new process and use a fresh temporary catalog. The video checks used Apple
Metal. Ingest and synthetic comparisons ran on CPU.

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

## Controlled quality checks (q-v2 baseline)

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

## Reproduce the baseline

Use revision `e0468e8` for the baseline, including its original quality flags.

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

## Follow-up quality checks

Revision `e60e86e` adds two review signals in `q-v3-proprio`. Neither changes
the numeric score. The [paired synthetic rerun](curation_cpu/quality-v3.json)
localized 30/30 isolated spikes, including all ten at 15 FPS, and 29/30
temporary freezes. The original spectral check still abstains at 15 FPS.
None of the targeted flags appeared in its paired synthetic control.

We also injected faults into copies of recorded signals. For each signal we
picked the channel with the most nonzero steps, breaking ties by index. The
freeze holds a centered second at its initial value. The spike adds three
times the action channel's full range to one sample at the start of that
window. A hit requires the correct channel and exact frame boundaries.

| Source | Eligible episodes | Spikes localized | Freezes localized | Original episodes with a stuck-channel flag |
|---|---:|---:|---:|---:|
| [DROID 100](curation_cpu/droid_100-quality.json) | 99 | 99 | 77 | 10 |
| [ALOHA coffee](curation_cpu/aloha_static_coffee-quality.json) | 50 | 50 | 19 | 13 |

DROID episode 79 had only 13 frames at 15 FPS. It could not fit a one-second
freeze and was excluded from both trials. No original episode triggered a
spike flag. The original signals have no human fault labels, so baseline
flags cannot establish false-positive rates. The spike test uses large
excursions. Freeze detection deliberately requires a discontinuous recovery,
which can miss holds that resume smoothly. Exact boundaries are also harder
to recover when a channel is already stationary at the injection point.

## Controlled copy retrieval

We used the first 12 episodes per dataset and one camera each. Each of the
12 original vectors was compared against 60 queries, giving 60 positive
and 660 negative pairs per dataset. A positive shares the source episode ID.
Different takes of the same task count as negatives. This measures controlled
copy retrieval on actual camera footage, not natural duplicate prevalence.

Each query is an exact vector copy, JPEG quality 35 re-encoding of sampled
images, 70% pixel brightness, a central 80% crop in time, or a 5% start trim.
We averaged six evenly spaced SigLIP frame embeddings per view on Apple MPS.
The catalog at 0.97 was cross-checked against independently computed float64
cosines. The linked files include the complete matrices and seven thresholds.

| Source and camera | Threshold | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| [DROID exterior 1](curation_cpu/droid_100-siglip.json) | 0.97 | 48 | 0 | 12 | 100% | 80% |
| DROID exterior 1 | 0.995 | 32 | 0 | 28 | 100% | 53.3% |
| [ALOHA coffee overhead](curation_cpu/aloha_static_coffee-siglip.json) | 0.97 | 48 | 527 | 12 | 8.3% | 80% |
| ALOHA coffee overhead | 0.995 | 13 | 10 | 47 | 56.5% | 21.7% |

At 0.97, both datasets missed all 12 JPEG queries. Different coffee takes
often exceeded the threshold even for an unchanged query. Raising it to
0.999 isolated exact copies here but missed all other variants. Calibrate
on reviewed examples from each collection before applying a curation policy.
The sample is too small to recommend a universal threshold.

Before the cosine correction, raw dot products at 0.97 recovered only two of
12 identical pooled vectors on DROID and none on ALOHA. Normalizing the
episode means recovered all 12 on both sets. The fix applies to comparisons
on stored vectors. It does not rewrite existing dedup edges.

## Sparse exact comparison

Revision `76dfb7c` skips coordinate enumeration for tiles with no matches.
The input vectors were already normalized. These timings precede the later
pooled-vector correction. The [raw runs](curation_cpu/sparse/) use the same
128 dimensions, seed 42, 2,048-row tiles, 0.97 threshold and 500 planted pairs
as the baseline. Each recovered all 500 with no extra edges. Time remains
quadratic, and dense match sets can use substantially more memory.


| Vectors | Distinct pairs | Seconds | Peak RSS, MiB |
|---:|---:|---:|---:|
| 50,415 | 1,270,810,905 | 1.02 | 432.6 |
| 250,000 | 31,249,875,000 | 14.74 | 1,162.4 |
| 500,000 | 124,999,750,000 | 53.87 | 1,793.2 |
| 1,000,000 | 499,999,500,000 | 277.46 | 3,288.0 |

The million-vector run overlapped the Metal evaluation and some regression
tests. Its time includes catalog reads and edge writes, excluding vector
generation and answer-key evaluation. It is a single CPU observation on a
sparse synthetic workload. No million-episode video corpus was processed.

Check the [archive](curation_cpu/manifest.json) with
`python -m bench.verify_results` from the repository root. The verifier
checks file hashes, batch counts, planted-pair outcomes and trial summaries,
and recalculates every precision, recall and F1 value from the saved cosine
matrices. The archive contains no video, model weights or catalog dumps.

## Motion verification

The [opt-in curation check](../../forge/catalog/README.md#verify-motion-before-rejecting-visually-similar-episodes)
in `c4bab3f` compares robot state after visual retrieval. The original 12
episodes per dataset were used for development. We repeated the five query
variants on the next 12 per dataset, with no episode overlap. The holdout
measures new takes from the same collections, with the same cameras and
model. Each row below has 60 positive and 660 negative query–source pairs.
These are pair counts before applying a curation policy.

| Dataset and split | Visual threshold | Correct matches before → after | False matches before → after |
|---|---:|---:|---:|
| [Coffee, original](curation_cpu/aloha_static_coffee-motion.json) | 0.97 | 48 → 48 | 527 → 0 |
| [DROID, original](curation_cpu/droid_100-motion.json) | 0.97 | 48 → 48 | 0 → 0 |
| [Coffee, holdout](curation_cpu/aloha_static_coffee-holdout-motion.json) | 0.97 | 48 → 48 | 519 → 0 |
| [DROID, holdout](curation_cpu/droid_100-holdout-motion.json) | 0.97 | 48 → 48 | 0 → 0 |
| Coffee, holdout | 0.90 | 60 → 60 | 660 → 0 |
| DROID, holdout | 0.90 | 57 → 57 | 14 → 0 |

At 0.97, the holdout retained 96 of 120 known copies. A lower visual
threshold of 0.90 admitted 117 of 120, with no false matches after
verification in this sample. This is an exploratory threshold sweep. For
coffee at 0.90 every pair passed the visual stage, so all discrimination
came from the state check. More candidates also increase verification cost.

**What the labels mean.** Exact, dimmed and JPEG queries reuse the original
state trace. Temporal crops use the corresponding state slice. The verifier
does not receive the source ID as a feature. This is a favorable test for
copies with synchronized telemetry. It does not establish performance on
independent captures, different sample rates, duplicate video with unrelated
states, or demonstrations that are semantically redundant. In a real catalog
ingest may already skip identical proprioception hashes. The controlled
benchmark evaluates the matching stage separately.

**Sensitivity.** Across all 48 episodes, the state check confirmed zero
time-reversed traces, 48 of 48 with Gaussian noise at 1% of each channel's
standard deviation, and zero of 48 at 5%. These checks use seed 42 and test
motion alone. The largest channel error determines the outcome, so noisy
copies can be missed. Preview decisions on a small selection before applying
labels. The default visual threshold and visual-only behavior remain unchanged.

The [archive manifest](curation_cpu/manifest.json) links the measurements
to their source revisions. The [benchmark guide](../../bench/README.md#motion-verification)
includes reproduction commands. Offline verification recomputes the aggregated
pair counts from saved visual scores and alignment errors and checks that the
holdout and original episode IDs are disjoint within each dataset.

## Motion verification with sensor noise

The optional `--allow-motion-noise` check tests whether errors just above the
strict limit resemble uncorrelated noise. It requires `--verify-motion`.
Review a dry run before writing labels. See the [decision rule](../../forge/catalog/README.md#noisy-state-recordings).

We used 24 [DROID](curation_cpu/droid_100-noise.json) and 24
[ALOHA coffee](curation_cpu/aloha_static_coffee-noise.json) state traces.
This experiment reuses the earlier splits. Those episodes have already been
examined, so these are sensitivity tests. Each perturbation uses the recorded
channel's full-episode standard deviation as the unit. The same random draw
is scaled across noise levels, with seed 42 per dataset.

| Perturbation | Strict confirmations | Noise-tolerant confirmations |
|---|---:|---:|
| Independent Gaussian noise, 1% | 48/48 | 48/48 |
| Independent Gaussian noise, 5% | 0/48 | 48/48 |
| Independent Gaussian noise, 10% | 0/48 | 0/48 |
| 5% noise with 10% trimmed from each end | 0/48 | 17/48 |
| Constant offset, smooth drift or isolated spike | 0/144 | 0/144 |
| Reversed states | 0/48 | 0/48 |
| 5% noisy query against a different take | 0/528 | 0/528 |

Of the 528 different-take comparisons, 160 lacked sufficient overlap or
comparable motion and 368 were evaluated and failed the match rule. A
non-confirmation is not proof that a pair is distinct. The structured
perturbations target about 6% RMS error. A crop can remove much of a channel's
movement, raising relative error even if absolute noise stays unchanged.
These checks test simulated noise on recorded states, not field sensor
calibration or end-to-end visual retrieval.

## Embedding throughput

On the M5 Pro with Apple Metal (MPS), each trial embedded the first eight
episodes at 0.15 Hz across all cameras. The clock covered catalog embedding,
including decoding, text inference and writes. Ingest, model loading, warmup,
precision conversion and dedup scoring were outside the timer. Trials within
each comparison shared a warm SigLIP model and used fresh catalogs and decoder
caches. The OS file cache was uncontrolled.

| Dataset | Images | Vision calls, default → batched | Per-camera FP32 (s) | Batched FP32 with prefetch (s) |
| --- | ---: | ---: | --- | --- |
| [DROID](curation_cpu/droid_100-embedding.json) | 66 | 24 → 6 | 10.21, 10.19 | 10.23, 10.20 |
| [ALOHA coffee](curation_cpu/aloha_static_coffee-embedding.json) | 128 | 32 → 11 | 20.31, 20.22 | 19.82, 19.81 |

The order was per-camera, batched, batched, per-camera. A 12-image limit
reduced calls with little effect on elapsed time. All vector keys matched,
and the largest absolute component difference was below 0.00000072.

A separate experiment kept batching and prefetch enabled and cast only the
vision tower after one FP32 trial. Both FP16 trials followed the conversion.

| Dataset | FP32 (s) | FP16 (s) | Largest absolute cosine change | Pairs at 0.97 in every trial |
| --- | ---: | --- | ---: | ---: |
| [DROID](curation_cpu/droid_100-fp16.json) | 10.32 | 7.14, 6.09 | 0.001218 or less | 0 of 28 |
| [ALOHA coffee](curation_cpu/aloha_static_coffee-fp16.json) | 20.04 | 12.01, 11.54 | 0.000780 or less | 28 of 28 |

FP16 was faster in these short runs. Neither sample had a mix of accepted
and rejected pairs at 0.97, so unchanged decisions provide limited evidence
for borderline cases. The experimental `siglip-so400m-fp16` model uses a
separate catalog ID. FP32 remains the default. CUDA performance and accuracy
on larger samples remain unmeasured.

## Noisy crop validation

The previous 7.5% limit used only movement visible in the overlap. A crop
can discard a joint’s largest movement even though sensor noise stays the
same. With `--verify-motion --allow-motion-noise`, unequal-length traces can
now use the longer take’s standard deviation, capped at twice the aligned
scale. The diffuse-noise checks still apply. Strict verification is unchanged.

Each query drops 10% at both ends after adding independent Gaussian noise
at 5% of each original channel’s standard deviation. The first 24 episodes
per dataset replay the earlier controls. The next 24 use a new seed and
were excluded from that experiment.

| Source | First 24, previous → updated | Next 24, previous → updated |
| --- | ---: | ---: |
| [DROID](curation_cpu/droid_100-crops.json) | 7 → 23 | 18 → 23 |
| [ALOHA coffee](curation_cpu/aloha_static_coffee-crops.json) | 10 → 19 | 4 → 17 |
| Total | 17 → 42 of 48 | 22 → 40 of 48 |

Of 2,208 directed different-take comparisons, 1,417 were evaluated and
791 lacked sufficient evidence. None were confirmed. The verifier also
declined all 480 controls across offsets, drift, spikes, reversals and 10%
noise. These are injected perturbations of real states. The comparison
isolates motion verification and does not measure end-to-end visual recall.

## Sustained DROID precision check

The full local DROID 100 snapshot yielded 300 camera vectors from 1,113
sampled images in 93 vision calls. Each process warmed the pinned SigLIP
model once, then embedded all 100 episodes at 0.15 Hz, using batches of 12
and prefetch. The clock includes reading, text inference and catalog writes.
It excludes loading the model, ingest and scoring. Peak process RSS includes
setup through embedding and does not capture all Metal allocations.

| Vision precision | Elapsed (s) | Images/s | Peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| [FP32](curation_cpu/droid_100-sustained-fp32.json) | 168.83 | 6.59 | 889.2 |
| [FP16](curation_cpu/droid_100-sustained-fp16.json) | 97.43 | 11.42 | 898.1 |

FP16 processed 1.73 times as many images per second in this comparison.
FP32 ran first and the OS cache was uncontrolled. The [threshold sweep](curation_cpu/droid_100-thresholds.json)
compares 4,950 distinct pairs by content hash, taking the highest shared
camera cosine. Gains and losses are relative to FP32. The last column counts
changes among pairs whose FP32 score was within 0.001 of the cutoff.

| Threshold | FP32 pairs | FP16 pairs | Gained | Lost | Changed near cutoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.85 | 1,929 | 1,896 | 64 | 97 | 21 of 89 |
| 0.88 | 809 | 792 | 43 | 60 | 17 of 58 |
| 0.90 | 301 | 305 | 31 | 27 | 14 of 40 |
| 0.92 | 54 | 55 | 7 | 6 | 4 of 10 |
| 0.94 | 12 | 12 | 1 | 1 | 1 of 4 |
| 0.95 | 3 | 1 | 0 | 2 | 1 of 1 |
| 0.97 | 0 | 0 | 0 | 0 | 0 of 0 |

The maximum absolute score difference was 0.06461. Even at 0.94, identical
counts hid a change in pair identity. The default 0.97 cutoff had no nearby
pairs. These results measure agreement on candidate pairs without ground
truth for whether the demonstrations are duplicates. Keep FP32 as the
reference and validate the intended threshold on representative recordings.

### Repeatability limitation

A [second FP16 process](curation_cpu/droid_100-sustained-fp16-repeat.json)
took 97.25 seconds (11.45 images/s, 900.4 MiB peak RSS). Despite similar
throughput, [39 decisions changed](curation_cpu/droid_100-repeat-thresholds.json)
at 0.90, with seven gains and 32 losses. The maximum absolute cosine change
between FP16 runs was 0.03035. Both runs had zero matches at 0.97.

Two independent decode passes over all 1,113 sampled images produced
identical ordered digests ([first](curation_cpu/droid_100-pixels-1.json),
[second](curation_cpu/droid_100-pixels-2.json)). These separate checks do
not establish which pixels reached the model during the timed runs. The
cause remains unresolved. The observed FP32–FP16 differences cannot be
attributed to precision alone. Avoid automatic rejection using experimental
FP16 scores until repeatability is established for the intended workload.
