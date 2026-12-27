# Reproducible catalog benchmarks

For movement boundaries, per-arm gripper events and video timing, see the [segmentation study](segmentation/README.md).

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

## Verify the published results

The [Mac report](../docs/reports/curation_cpu.md) summarizes the measurements.
The dated ZIP is attached to GitHub release v0.2.0 for storage. The
[manifest](../docs/reports/curation_cpu/manifest.json) identifies the actual
source revision for each series. Run from the checkout with the catalog
dependencies installed.

```bash
curl -fL --retry 3 -o /tmp/forge-curation.zip \
  https://github.com/arpitg1304/forge/releases/download/v0.2.0/forge-curation-m5-pro-2026-12-24.zip
python -m bench.verify_results /tmp/forge-curation.zip
```

After download, verification runs offline without extracting the ZIP. It
checks the archive and individual file hashes, then recomputes the benchmark
summaries. The ZIP contains 42 JSON files and the pilot SQL query.

## Follow-up measurements

Write new results to a different directory. Check out the revision listed for
each series when reproducing historical results.

```bash
mkdir -p /tmp/forge-rerun
for n in 50415 250000 500000 1000000; do
  python -m bench.run dedup --episodes "$n" --dim 128 --pairs 500 > "/tmp/forge-rerun/$n-128.json"
done
python -m bench.corruptions --trials 10 --seed 42 > /tmp/forge-rerun/quality.json
```

For the video and recorded signal checks, use local LeRobot snapshots of
[lerobot/droid_100](https://huggingface.co/datasets/lerobot/droid_100/tree/87301a2d2e99340e2010c9ef0f1d8e780b08aaf9)
and [lerobot/aloha_static_coffee](https://huggingface.co/datasets/lerobot/aloha_static_coffee/tree/b144896feb1f37398a862927b22cd3abdf005a6b).
Install the embed extra and cache the SigLIP revision in `bench/perceptual.py`
before enabling offline mode. Choose `--device cpu` on hosts without Metal.

```bash
export HF_HUB_OFFLINE=1
hub="$HOME/.cache/huggingface/hub"
droid="$hub/datasets--lerobot--droid_100/snapshots/87301a2d2e99340e2010c9ef0f1d8e780b08aaf9"
coffee="$hub/datasets--lerobot--aloha_static_coffee/snapshots/b144896feb1f37398a862927b22cd3abdf005a6b"
python -m bench.recorded_quality "$droid" > /tmp/forge-rerun/droid_100-quality.json
python -m bench.recorded_quality "$coffee" > /tmp/forge-rerun/aloha_static_coffee-quality.json
python -m bench.perceptual "$droid" --camera exterior_image_1_left --device mps > /tmp/forge-rerun/droid_100-siglip.json
python -m bench.perceptual "$coffee" --camera cam_high --device mps > /tmp/forge-rerun/aloha_static_coffee-siglip.json
```

## Motion verification

Use the pinned local paths and offline model from the previous section. The
holdout uses episodes 12–23 from each snapshot. For the first 12 episodes,
reuse the camera scores generated above. The motion replay only reads state data.

```bash
for ds in droid_100 aloha_static_coffee; do
  path="$droid"
  camera=exterior_image_1_left
  if [ "$ds" = aloha_static_coffee ]; then
    path="$coffee"
    camera=cam_high
  fi
  out="/tmp/forge-rerun/$ds"
  python -m bench.perceptual "$path" --camera "$camera" --device mps --offset 12 \
    > "$out-holdout-siglip.json"
  python -m bench.motion "$path" "$out-siglip.json" \
    > "$out-motion.json"
  python -m bench.motion "$path" "$out-holdout-siglip.json" \
    > "$out-holdout-motion.json"
done
```

## Sensor noise and warm-model timing

Use the pinned local paths above. The noise benchmark needs no model. The
timing harness loads SigLIP once, warms it with one image, and opens a fresh
catalog and fresh LeRobot decoder cache for each trial. It checks stored
vector keys and component error and compares dedup pair identities at 0.97.
The FP16 experiment casts only the vision tower in a temporary process. The
normal embedding command still uses the original model precision.

```bash
for ds in droid_100 aloha_static_coffee; do
  path="$droid"
  if [ "$ds" = aloha_static_coffee ]; then path="$coffee"; fi
  out="/tmp/forge-rerun/$ds"
  python -m bench.noise "$path" > "$out-noise.json"
  python -m bench.embed_compare "$path" --device mps > "$out-embedding.json"
  python -m bench.embed_compare "$path" --device mps --probe-fp16 > "$out-fp16.json"
done
```

## Sustained precision and cropped motion checks

Use the pinned local paths above. Each precision process warms one image,
then times embedding on the first 100 DROID episodes with a new catalog.
Peak RSS includes setup through embedding. Pair scoring is outside the
timer. Scores follow combinations of the sorted episode hashes, taking
the maximum cosine over shared cameras. Keep these probes small because
all pairs are retained. The threshold sweep counts both gains and losses. To save the comparison,
run the commands below. The standard retrieval thresholds are supplemented
by 0.85, 0.88, 0.92 and 0.94 to cover the denser part of the DROID distribution.

```bash
out=$(mktemp -d)
for dtype in fp32 fp16; do
  python -m bench.precision "$droid" --precision "$dtype" > "$out/$dtype.json"
done
python -m bench.thresholds "$out/fp32.json" "$out/fp16.json" > "$out/thresholds.json"
python -m bench.crops "$droid" > "$out/droid-crops.json"
python -m bench.crops "$coffee" > "$out/coffee-crops.json"
```

The first 24 episodes use seed 42 to replay the original noise experiment.
The next 24 use seed 137. Each group compares each noisy crop to all 24
references. The previous decision uses the same aligned residuals with
the original 7.5% ceiling. The archived results are [here](../docs/reports/curation_cpu.md).

## Desktop run on Linux with CUDA

Use a CUDA-enabled PyTorch environment with GNU time, an editable install
of `.[catalog,lerobot,video,embed]` and a local LeRobot v3 BridgeData V2
snapshot. Keep the snapshot at a fixed revision and record its Hub commit
alongside the results. Each command requires a **new** output directory.
Run the pilot first and inspect its coverage, score changes and GPU memory
before scheduling the long stages.

```bash
bash bench/desktop.sh "$BRIDGE" results-pilot pilot
bash bench/desktop.sh "$BRIDGE" results-full full
bash bench/desktop.sh "$BRIDGE" results-synthetic synthetic
```

The pilot measures decode, compares batching on eight episodes, and sweeps
100 episodes at 1 Hz with pinned FP32, FP16 and experimental CUDA BF16 vision.
The full stage uses the default FP32 checkpoint, records its catalog model ID,
and saves a persistent catalog, per-command JSON and GNU time logs. Verify the
checkpoint against the pilot before comparing. On interruption, reuse the
catalog with the same Forge command to resume and record the partial timing
separately. Inspect sample match density first. A dense edge set can exhaust
RAM even with blocked comparison. The synthetic stage measures CPU exact
matching at 1,152 dimensions and saves the planted pairs separately. Keep
catalogs, local paths and machine metadata private when sharing results.

### Precision repeatability

Use separate processes to compare two FP16 runs. The independent decode
checks hash ordered camera names, sampled frame indices, episode hashes,
array shapes, data types and pixels. They cannot prove that the exact same
pixels reached the model during the timed runs.

```bash
python -m bench.precision "$droid" --precision fp16 > "$out/fp16-repeat.json"
python -m bench.thresholds "$out/fp16.json" "$out/fp16-repeat.json" > "$out/repeat-thresholds.json"
for n in 1 2; do
  python -m bench.frame_digest "$droid" > "$out/pixels-$n.json"
done
diff "$out/pixels-1.json" "$out/pixels-2.json"
```
