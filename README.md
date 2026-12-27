<h1 align="center">forge</h1>

<p align="center">
<b>The data layer for robot learning.</b><br>
Open-source tools to convert robotics datasets, check episode quality, and curate training data locally.
</p>

<p align="center">
<a href="https://pypi.org/project/forge-robotics/"><img alt="PyPI" src="https://img.shields.io/pypi/v/forge-robotics?style=flat-square&color=7aa2ff"></a>
<a href="https://colab.research.google.com/github/arpitg1304/forge/blob/main/notebooks/forge_quickstart.ipynb"><img alt="Open in Colab" src="https://img.shields.io/badge/colab-try%20it-7aa2ff?style=flat-square&logo=googlecolab&logoColor=white"></a>
<a href="https://arpitg1304.github.io/forge/"><img alt="Website" src="https://img.shields.io/badge/website-live-7aa2ff?style=flat-square"></a>
<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-4cc9f0?style=flat-square">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-34d399?style=flat-square"></a>
</p>

<p align="center">
<img src="docs/assets/readme/hero.svg" alt="Readers for RLDS, LeRobot, GR00T, HDF5, Zarr, MCAP, rosbag and RoboDM feed one Episode/Frame representation, which fans out to LeRobot v3, RLDS, MCAP and RoboDM writers and to the toolkit commands" width="100%">
</p>

<p align="center">
<b>Ingest → Check → Embed → Deduplicate → Curate</b> → <a href="#robot-data-curation">Mix (planned)</a>
</p>

Two recordings of a robot picking up the same cup can look nearly identical. Did someone copy an episode, or did the robot make a second attempt worth keeping? Forge lets you compare the robot’s motion alongside the video and record why you kept each take.

- **[The data engine](#the-data-engine)** brings episodes from multiple datasets into one catalog. Query quality scores with SQL, search video in natural language, and review matches in Studio.
- **[The format toolkit](#the-format-toolkit)** lets you inspect, convert, score, lint, filter, segment, tokenize and visualize individual datasets.

Work with local paths, `hf://` datasets, registry IDs and `s3://` or `gs://` buckets.

<p align="center">
<a href="#install">Install</a> ·
<a href="https://arpitg1304.github.io/forge/studio.html">Try Studio</a> ·
<a href="#convert">Convert</a> ·
<a href="#score-and-clean">Quality</a> ·
<a href="#understand">Segment &amp; tokenize</a> ·
<a href="#the-data-engine">Curation</a> ·
<a href="https://arpitg1304.github.io/forge/benchmarks.html">Benchmarks</a> ·
<a href="#supported-formats">Formats</a> ·
<a href="#known-limitations">Limitations</a> ·
<a href="#roadmap">Roadmap</a>
</p>

---

## Install

```bash
pip install forge-robotics                  # CLI + LeRobot v3 read/write
pip install "forge-robotics[all]"           # everything
```

<details>
<summary><b>Pick only the extras you need</b></summary>

| Extra | Adds | Extra | Adds |
|---|---|---|---|
| `[rlds]` | RLDS / Open-X (TensorFlow) | `[s3]` | Read from Amazon S3 |
| `[lerobot]` | LeRobot v2/v3 (Parquet) | `[gcs]` | Read from Google Cloud Storage |
| `[mcap]` | MCAP (ROS 2 + Foxglove) | `[catalog]` | The catalog (DuckDB) |
| `[hdf5]` | HDF5 (ALOHA, robomimic) | `[embed]` | Semantic search (SigLIP) |
| `[zarr]` | Zarr (Diffusion Policy, UMI) | `[video]` | Video decoding, video quality, Studio thumbnails |
| `[rosbag]` | ROS 1 / ROS 2 bags | `[rerun]` | Rerun viewer |

**RoboDM** (`.vla`, up to 70× compression) needs a manual install because the PyPI build has a codec bug:

```bash
git clone https://github.com/BerkeleyAutomation/robodm.git && pip install -e robodm
```
</details>

> [!NOTE]
> The PyPI release includes the **format toolkit**. For the **data engine** and Studio, install from source. The catalog extra is enough for the example below.
> ```bash
> git clone https://github.com/arpitg1304/forge.git
> cd forge
> python -m pip install -e ".[catalog]"
> ```

<a name="try-it-in-60-seconds"></a>

## Review 100 DROID episodes

**Why did Forge keep 84 demonstrations and reject 16?** [Open Studio in your browser](https://arpitg1304.github.io/forge/studio.html) or [follow the six-step curation walkthrough](https://arpitg1304.github.io/forge/curation.html). No installation or GPU required.

To run locally, copy the [example catalog](forge/catalog/catalog_example_droid_100/) and generate a standalone report without thumbnails.

```bash
demo=$(mktemp -d)
cp -R forge/catalog/catalog_example_droid_100 "$demo/catalog"
forge studio -c "$demo/catalog" --max-thumbnails 0 -o "$demo/review.html"
```

Open the printed path in your browser. In **Corpus**, select **rejected** under **Label**. All 16 share the reason `near-duplicate (keep-higher-quality)`. The saved policy favored the higher-scoring take. **Dedup review** shows candidates at the current threshold, so its count can differ from those earlier decisions.

[Score a dataset in Colab](https://colab.research.google.com/github/arpitg1304/forge/blob/main/notebooks/forge_quickstart.ipynb) without installing Forge locally, or [build your own catalog](#1-ingest-and-query) from the Hugging Face Hub.

---

# The format toolkit

One dataset at a time. Every command takes a local path, a registry id (`droid`), an `hf://` URL or an `s3://` / `gs://` URI.

Forge routes **any reader → `Episode` / `Frame` → any writer**. Add a reader and every writer can use it. See the [architecture](docs/architecture.md).

## Convert

```bash
forge inspect ./dataset                                    # structure, schema, cameras, fps
forge convert ./rlds_dataset ./out --format lerobot-v3     # convert between formats
forge convert ./data.zarr ./out --format lerobot-v3 --fps 10 --task "Push the T to the target" --visualize
```

| You have | You want | One command |
|---|---|---|
| MCAP from ROS 2 / teleop | LeRobot v3 for Hugging Face | `forge convert teleop.mcap ./out --format lerobot-v3 --task "Pick up the cube"` |
| RLDS from Open-X | LeRobot for fine-tuning | `forge convert hf://openvla/modified_libero_rlds ./out -f lerobot-v3` |
| HDF5 from ALOHA / robomimic | MCAP for Foxglove playback | `forge convert aloha.hdf5 ./out --format mcap` |
| Zarr from Diffusion Policy | LeRobot v3 | `forge convert pusht.zarr ./out --format lerobot-v3 --fps 10 --task "Push the T to the target"` |

LeRobot v3 round trips preserve `next.reward`, `next.done` and `next.success`. The serial writer checks state and action dimensions before writing each episode. If the source has no language instruction, supply `--task`.

For complex conversions, generate a YAML config with `forge inspect ds/ --generate-config config.yaml`, then run `forge convert ds/ out/ --config config.yaml`. See [docs/configuration.md](docs/configuration.md), and note which config keys are applied today under [Known limitations](#known-limitations).

## Score and clean

<p align="center">
<img src="docs/assets/readme/quality.svg" alt="An episode timeline with camera, state, gripper and timestamp rows, flagged for a motion pause, gripper chatter, a frozen camera and a timestamp gap, next to a heuristic score of 6.4 out of 10" width="100%">
</p>

[**Validate**](forge/validation/README.md) checks local LeRobot and ALOHA HDF5 recordings before conversion. Run `forge validate ./my_dataset --json` to check numeric samples and timing. Add `--spec robot.json` for joint limits and [checks for swapped channels, unit mismatches and copied commands](forge/validation/README.md#semantic-integrity).

**Quality** scores every episode from proprioception, and optionally from video. The 0–10 score is a heuristic; episodes that can't be scored stay `null`. Every flag is a review candidate, not a failure label.

```bash
forge quality ./my_dataset --fps 10 --gripper-dims 6 --export quality.json --visualize
forge quality ./my_dataset --video --video-level motion       # needs [video]
```

- **Motion:** held commands, measured-motion pauses, direction reversals, smoothness (LDLJ), action entropy, path length.
- **Integrity** checks flag NaN and infinite values, possible stuck joints, duplicate or reversed timestamps, gaps and jitter.
- **Gripper:** chatter on the channels you name. Physical action limits are set explicitly.
- **Tracking:** stall candidates from known absolute-position action/state pairs (`--tracking-pairs`).
- **Video:** camera coverage, decode failures, blur, exposure, black frames, frozen frames and estimated observation gaps.

[Explore four injected faults in the interactive quality lab](https://arpitg1304.github.io/forge/quality.html).

Details: [quality](forge/quality/README.md) · [video quality](forge/quality/video/README.md) · [viewer](forge/visualize/README.md) · [validation and benchmarks](docs/reports/README.md).

**Lint** checks dataset hygiene against Hugging Face's LeRobot guidelines: missing task strings, ambiguous cameras, low resolution, single view, missing action fields. It exits non-zero, so it drops into CI.

```bash
forge lint ./my_dataset --strict
```

**Filter** drops episodes by score, flags or ids, and writes a new dataset. Pass the report you reviewed so filtering uses the same scores:

```bash
forge filter ./my_dataset ./clean --from-report quality.json --min-quality 6.0 \
    --exclude-flags jerky,mostly_static,gripper_chatter
```

**Dedup** removes near-duplicate episodes within one dataset by perceptual hashing of keyframes (numpy only, no model).

```bash
forge dedup ./my_dataset ./deduped --threshold 0.05
```

Details: [lint](forge/lint/README.md) · [filter](forge/filter/README.md) · [dedup](forge/dedup/README.md).

## Understand

**Segment** splits episodes at statistical changepoints, motion starts and stops, gripper events or changes in a camera stream. Review cuts in the original episode frames. See the [camera benchmarks](bench/segmentation/video.md) for timing and accuracy.

```bash
forge segment hf://lerobot/droid_100 --export segments.json --plot timeline.png
forge segment ./droid_100 --method video --camera wrist_image_left --video-feature flow
```

**Tokenize** turns continuous actions into discrete tokens for VLA training, and benchmarks strategies on *your* data. Built-ins: `uniform-bins` (RT-1), `openvla-bins`, `quantile-bins`, `mu-law`.

```bash
forge tokenize compare ./my_dataset --sample 20            # reconstruction error, vocab use
forge tokenize write ./my_dataset ./tokenized --strategy openvla-bins
```

**Visualize** in the browser (default, no install), matplotlib, OpenCV or [Rerun](https://rerun.io) (cameras and time series on one timeline).

```bash
forge visualize hf://lerobot/aloha_mobile_shrimp --samples 10
forge visualize pusht --backend rerun --segment
```

![Forge Visualize showing Mobile ALOHA tipping a bowl over a pan from three cameras, with synchronized action and state plots](docs/assets/forge_visualize.png)

[Mobile ALOHA](https://huggingface.co/datasets/lerobot/aloha_mobile_shrimp) · Episode 0 · Frame 1045 (20.88 s)

Details: [segment](forge/segment/README.md) · [tokenize](forge/tokenize/README.md).

---

# The data engine

<p align="center">
<img src="docs/assets/readme/engine.svg" alt="Datasets from local disk, hf:// and cloud buckets flow through ingest, quality, embed, search, dedup and curate; each stage appends to a catalog table (episodes, quality_scores, embeddings, dedup_edges, curation_labels), and Studio reads the catalog" width="100%">
</p>

The **catalog** keeps quality scores, embeddings, duplicate candidates and review decisions alongside each episode’s source. Each decision adds a record, so you can revisit a selection without changing the original data.

Forge runs without a server using DuckDB and append-only Parquet tables. Store the catalog locally or in an `s3://` or `gs://` bucket and read it directly with pandas, Polars or Spark.

### Curation benchmarks

| What we tested on an Apple M5 Pro | What we measured |
|---|---|
| [DROID streaming ingest](docs/reports/curation_cpu.md#droid-streaming-ingest) | 95,658 source episodes processed with 3.34 GB of HTTP response data and no video downloads |
| [Exact deduplication](docs/reports/curation_cpu.md#sparse-exact-comparison) | 1 million synthetic 128-dimensional vectors in 277 seconds. All 500 planted pairs found with no extra matches |
| [Motion verification](docs/reports/curation_cpu.md#motion-verification) | On 12 held-out ALOHA coffee demonstrations, checking robot state removed all 519 false visual matches and retained all 48 correct matches at a 0.97 cutoff |

The ALOHA test used 60 controlled copies with synchronized robot states. Visual search found 48 of them before motion verification. [See how the tests work and where the results apply](docs/reports/curation_cpu.md).

<a name="quickstart"></a>

From the [source checkout](#install), install the catalog and Hub extras. Add `[embed]` for search or `[video]` for Studio thumbnails.

```bash
python -m pip install -e ".[catalog,hub,lerobot]"
```

### 1. Ingest and query

```bash
forge catalog init ./forge-catalog                                 # local dir or cloud bucket
forge ingest hf://lerobot/pusht -c ./forge-catalog --limit 20 --seed 42
forge query "SELECT episode_id, overall_score, flags FROM v_latest_quality ORDER BY overall_score ASC NULLS FIRST LIMIT 5" -c ./forge-catalog
forge studio -c ./forge-catalog --max-thumbnails 0 -o review.html
```

Open `review.html` to review 20 Push-T demonstrations without downloading videos. LeRobot v3 ingest streams metadata, robot state, actions and timestamps from the Hugging Face Hub. Embedding and thumbnails require media.

Use `--limit N` for the first N episodes per source. Add `--seed` for a reproducible sample. Repeating the command skips episodes already in the catalog. Concurrent local ingests also check for overlapping episodes before committing.

```bash
forge ingest ./my_dataset -c ./forge-catalog                       # register + score each episode
forge ingest s3://lab-bucket/raw/2026-07-18/ -c ./forge-catalog    # re-runs are a no-op (content hash)

forge query "SELECT task, count(*) FROM episodes GROUP BY task" -c ./forge-catalog
forge catalog stats -c ./forge-catalog
```

Ingest reuses the readers behind `forge inspect` and the scorer behind `forge quality`, so the catalog agrees with the toolkit. Views: `episodes`, `quality_scores`, `v_latest_quality`, `v_curation`.

```python
from forge.catalog import Catalog
from forge.catalog.ingest import ingest

cat = Catalog.init("s3://lab-bucket/forge-catalog")
ingest(["s3://lab-bucket/raw/2026-07-18/"], cat)
df = cat.sql("SELECT robot, avg(overall_score) FROM episodes "
             "JOIN v_latest_quality USING(episode_id) GROUP BY robot").to_pandas()
```

### 2. Search in natural language

Embed episodes with [SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384), a shared image–text model, so text queries match what happens in the *video*, not just the metadata.

```bash
forge embed -c ./forge-catalog                             # CUDA → Apple MPS → CPU
forge search "picks up the red cup" -c ./forge-catalog --top 10
forge search --like <episode_id> -c ./forge-catalog        # visually similar episodes
```

Vectors are versioned per model (`siglip-so400m@<ckpt-hash>`). To [batch images across episodes](forge/embed/README.md#batching-and-decode-overlap), add `--image-batch-size 12 --prefetch` to `forge embed`.

### 3. Dedup and curate

Near-duplicate pairs across the whole corpus are stored as **facts**; which episode wins is a **policy** applied at curation time. Curation is an append log (latest label wins), so nothing is ever deleted.

```bash
forge catalog dedup -c ./forge-catalog --threshold 0.97 --block-size 2048

forge curate -c ./forge-catalog \
    --where "overall_score > 6 AND task = 'pick_place'" \
    --dedup 0.97 --dedup-policy keep-higher-quality --label approved

forge search "regrasp after a failed pick" -c ./forge-catalog --top 20 --save sel.json
forge curate -c ./forge-catalog --from sel.json --label held --reason-code review_regrasp
```

Policies: `keep-higher-quality`, `keep-longer`, `keep-first`.

Different takes can look alike. For local recordings, add [`--verify-motion --dry-run`](forge/catalog/README.md#verify-motion-before-rejecting-visually-similar-episodes) to the command with `--dedup` to preview which visual matches also agree in robot motion.

Catalog dedup compares embeddings in blocks. A smaller `--block-size` reduces temporary memory use. Comparison time still grows quadratically.

### 4. Studio

One self-contained HTML file to explore the catalog: overview, corpus (thumbnails and quality rings), dedup review (keep or reject pairs) and snapshot. No server; share it like any file.

```bash
forge studio -c ./forge-catalog -o studio.html && open studio.html
```

In the Corpus tab, search by reason code, reviewer or note. Use `--reason-code` and `--reason` when curating to record why an episode was selected.

Storage layout and commit protocol: [forge/catalog/README.md](forge/catalog/README.md). An [example catalog](forge/catalog/catalog_example_droid_100/) built from droid_100 ships in the repo.

---

# Reference

## Supported formats

| Format | Read | Write | Notes |
|---|:-:|:-:|---|
| LeRobot v3 | ✓ | ✓ | Hugging Face, Parquet + MP4 |
| LeRobot v2 | ✓ | – | Read only; convert to v3 to write |
| RLDS | ✓ | ✓ | Open-X, TensorFlow Datasets |
| MCAP | ✓ | ✓ | ROS 2 CDR + Foxglove Protobuf, no ROS install needed |
| RoboDM | ✓ | ✓ | Berkeley `.vla` (manual install) |
| GR00T | ✓ | – | NVIDIA Isaac, LeRobot v2 + embodiment metadata |
| HDF5 | ✓ | – | robomimic, ACT / ALOHA |
| Zarr | ✓ | – | Diffusion Policy, UMI |
| Rosbag | ✓ | – | ROS 1 `.bag`, ROS 2 SQLite3 (images only today, see below) |

Which models use which format: [docs/model_formats.md](docs/model_formats.md). Format specs: [docs/format_reference.md](docs/format_reference.md).

## Cloud storage

Any dataset or catalog path can be an `s3://` or `gs://` URI. Auth uses each provider's standard credential chain; forge never handles credentials.

```bash
pip install "forge-robotics[s3]"            # or [gcs]
forge inspect s3://my-bucket/datasets/run_0413
forge convert gs://lab-data/rosbags ./out --format lerobot-v3
```

For **LeRobot v3** and **Zarr**, `inspect` and `ingest` stream with range requests instead of downloading. Inspecting a 464 MB cloud dataset fetches about 3 KB; ingesting it reads only the proprio columns (about 3 MB), never the videos. Other formats are downloaded to a temp dir and cleaned up. Conversion outputs are local only for now. Guide: [forge/io/README.md](forge/io/README.md).

## Dataset registry

23+ well-known robotics datasets, usable by name. **[Browse online](https://arpitg1304.github.io/forge/registry.html)**

```bash
forge registry list --format rlds --embodiment franka
forge registry search "franka manipulation"
forge inspect droid                                        # ids work in any command
forge demo                                                 # download, inspect and score a demo
```

To add a dataset, see [forge/registry/CONTRIBUTING.md](forge/registry/CONTRIBUTING.md).

## Commands

| | |
|---|---|
| **Toolkit** | `inspect` · `convert` · `validate` · `quality` · `lint` · `filter` · `dedup` · `segment` · `tokenize` · `visualize` · `stats` · `export-video` |
| **Data engine** | `catalog init` · `ingest` · `query` · `catalog stats` · `embed` · `search` · `catalog dedup` · `curate` · `studio` |
| **Discovery** | `hub` · `local` · `registry` · `demo` · `formats` · `version` |

Every command accepts [`--json`](docs/cli.md#machine-readable-output) for scripts and agents. See [AGENTS.md](AGENTS.md) for exit codes and examples.

Full reference: [docs/cli.md](docs/cli.md), or `forge <command> --help`.

## Known limitations

Forge is honest about what it does not do yet. These are tracked and being fixed:

- **Rosbag** conversion reads image topics only and yields the whole bag as one episode; state and action are not filled yet, even though `inspect` lists those topics.
- **YAML conversion configs** apply `writer_config:` and `cameras:` only. `fields:`, `video:`, `include_depth` and `transform` are parsed but not applied yet.
- **LeRobot v3 writer** creates one data/video chunk per episode, where LeRobot packs episodes into shared files. Both load and merge. Episodes without a language instruction need `--task`.
- **`--sample` and `--quick`** take the *first* N episodes, not a random subset.
- **`filter` without `--from-report`** re-scores with a reduced config (gripper dims, FPS, bounds only). Pass `--from-report` to filter on the scores you reviewed.
- **Zarr** has no FPS metadata, so it defaults to 30 Hz. Pass `--fps` (Push-T is 10 Hz).
- **`--visualize`** blocks until Ctrl+C, so avoid it in scripts.
- **RLDS:** episode-level language only (Open-X often stores it per step), and the writer emits flat `tf.train.Example` records rather than nested RLDS.
- **LeRobot v2 videos:** a frame that can't be decoded is replaced by a black frame, now with a warning in the log.

## Roadmap

### Robot data curation

We want to make it possible to trace a policy result back to the exact mix of demonstrations used for training. Today, Forge records which episodes you selected and why.

- [x] Catalog episodes, query them with SQL, and stream LeRobot v3 and Zarr metadata and robot state
- [x] Flag quality issues in actions, joint states and video
- [x] Search demonstrations by text or example and verify visual matches against robot motion
- [x] Review episodes in Studio and record curation decisions with reason codes
- [ ] Stream video frames for embedding
- [ ] Save versioned selections and export them to LeRobot or RLDS
- [ ] Mix datasets by weight, with selection rules for different robot embodiments
- [ ] Distribute embedding and curation across GPUs
- [ ] Link each training mixture to policy evaluation results

### Format toolkit and integrations

- [x] Convert, inspect, score, lint, filter, deduplicate, segment, tokenize and visualize datasets
- [x] Read and write MCAP without ROS, use cloud storage and resolve dataset registry IDs
- [x] Write q01 / q99 quantiles in LeRobot v3 `stats.json` for π0.5-style training
- [ ] Close the [known gaps](#known-limitations), starting with rosbag state/action and YAML field mappings
- [ ] Trim idle starts and ends on write (`convert --trim-idle`)
- [ ] Split training, validation and test sets by episode or session
- [ ] Add `forge push` for the Hugging Face Hub
- [ ] Detect episode-length outliers, failed takes, action-to-state lag and camera drift
- [ ] Support depth and point clouds, GR00T writing and distributed conversion

## Development

```bash
make venv && source .venv/bin/activate
make install-dev
make test
```

The [benchmark harness](bench/README.md) reports JSON timings for ingest, decoding, embedding and deduplication. It can also generate a synthetic answer key to measure precision and recall.

Contributions welcome. Start with [docs/architecture.md](docs/architecture.md).

## License

MIT
