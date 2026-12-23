<h1 align="center">Forge · Robotics dataset curation and conversion</h1>

<p align="center">
Open-source Python tools for robot learning. Check demonstration quality, find duplicate episodes, and convert RLDS, HDF5, Zarr and MCAP datasets to LeRobot v3.
</p>

<p align="center">
<a href="https://pypi.org/project/forge-robotics/"><img alt="PyPI" src="https://img.shields.io/pypi/v/forge-robotics?style=flat-square&color=7aa2ff"></a>
<a href="https://colab.research.google.com/github/arpitg1304/forge/blob/main/notebooks/forge_quickstart.ipynb"><img alt="Open in Colab" src="https://img.shields.io/badge/colab-try%20it-7aa2ff?style=flat-square&logo=googlecolab&logoColor=white"></a>
<a href="https://arpitg1304.github.io/forge/"><img alt="Website" src="https://img.shields.io/badge/website-live-7aa2ff?style=flat-square"></a>
<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-4cc9f0?style=flat-square">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-34d399?style=flat-square"></a>
</p>

<p align="center">
<a href="#quickstart">Quickstart</a> ·
<a href="#score-and-clean">Quality checks</a> ·
<a href="#the-data-engine">Curation</a> ·
<a href="#convert">Conversion</a> ·
<a href="#supported-formats">Formats</a> ·
<a href="bench/README.md">Benchmarks</a> ·
<a href="docs/cli.md">CLI reference</a>
</p>

## Quickstart

**Review 20 robot demonstrations without downloading the videos.** Forge streams robot state, actions and timestamps from [Push-T on Hugging Face](https://huggingface.co/datasets/lerobot/pusht), scores the episodes locally and writes a searchable HTML report. You need Python 3.10+ and an internet connection. No GPU or database server is required.

```bash
git clone https://github.com/arpitg1304/forge.git
cd forge
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[catalog,hub,lerobot]"

forge catalog init ./review
forge ingest hf://lerobot/pusht -c ./review --limit 20 --seed 42
forge query "SELECT episode_id, overall_score, flags FROM v_latest_quality ORDER BY overall_score ASC NULLS FIRST LIMIT 5" -c ./review
forge studio -c ./review --max-thumbnails 0 -o review.html
```

Open **`review.html`** in a browser. The query puts unscored episodes first, followed by the lowest scores. Review the flags before excluding demonstrations. Rerun the ingest command with the same seed to check that previously registered episodes are skipped.

Prefer a notebook? [Try the quality walkthrough in Colab](https://colab.research.google.com/github/arpitg1304/forge/blob/main/notebooks/forge_quickstart.ipynb).

## Install

The [quickstart](#quickstart) installs the current catalog and CLI from source. Add extras from the cloned directory for your workflow.

```bash
python -m pip install -e ".[video,embed]"    # camera checks and SigLIP search
python -m pip install -e ".[mcap,hdf5,zarr]" # additional dataset readers
```

For the [published format toolkit](https://pypi.org/project/forge-robotics/), run `python -m pip install forge-robotics` in a separate environment. The catalog, Studio and benchmark commands below require the source checkout.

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

# The format toolkit

<p align="center">
<img src="docs/assets/readme/hero.svg" alt="Forge readers convert robot datasets into a shared Episode and Frame representation for inspection, filtering and export." width="100%">
</p>

## Convert

Supply `--task` when the source lacks an instruction. Use the actual task and frame rate for your data.

```bash
forge inspect ./dataset                                    # structure, schema, cameras, fps
forge convert ./rlds_dataset ./out --format lerobot-v3     # requires a task instruction
forge convert ./data.zarr ./out --format lerobot-v3 --fps 10 --task "Push the T to the target"
```

| You have | You want | One command |
|---|---|---|
| MCAP from ROS 2 / teleop | LeRobot v3 for Hugging Face | `forge convert teleop.mcap ./out --format lerobot-v3 --task "Pick up the cube"` |
| RLDS from Open-X | LeRobot for fine-tuning | `forge convert hf://openvla/modified_libero_rlds ./out -f lerobot-v3` |
| HDF5 from ALOHA / robomimic | MCAP for Foxglove playback | `forge convert aloha.hdf5 ./out --format mcap` |
| Zarr from Diffusion Policy | LeRobot v3 | `forge convert pusht.zarr ./out --format lerobot-v3 --fps 10 --task "Push the T to the target"` |

For complex conversions, generate a YAML config with `forge inspect ds/ --generate-config config.yaml`, then run `forge convert ds/ out/ --config config.yaml`. See [docs/configuration.md](docs/configuration.md), and note which config keys are applied today under [Known limitations](#known-limitations).

## Score and clean

<p align="center">
<img src="docs/assets/readme/quality.svg" alt="An episode timeline with camera, state, gripper and timestamp rows, flagged for a motion pause, gripper chatter, a frozen camera and a timestamp gap, next to a heuristic score of 6.4 out of 10" width="100%">
</p>

**Quality** uses robot motion and action signals to compute a heuristic score from 0 to 10. Unscored episodes stay `null`. Optional camera checks report separate evidence. Use flags to decide which demonstrations need review.

```bash
forge quality ./my_dataset --fps 10 --gripper-dims 6 --export quality.json --visualize
forge quality ./my_dataset --video --video-level motion       # needs [video]
```

- **Motion:** held commands, measured-motion pauses, direction reversals, smoothness (LDLJ), action entropy, path length.
- **Integrity and timing** checks catch NaN and infinite values, duplicate or reversed timestamps, gaps, jitter and possible stuck joints.
- **Gripper:** chatter on the channels you name. Physical action limits are set explicitly.
- **Tracking:** stall candidates from known absolute-position action/state pairs (`--tracking-pairs`).
- **Video:** camera coverage, decode failures, blur, exposure, black frames, frozen frames and estimated observation gaps.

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

**Segment** splits episodes into phases (reach, grasp, place) with PELT changepoint detection on proprioception.

```bash
forge segment hf://lerobot/droid_100 --export segments.json --plot timeline.png
```

**Tokenize** turns continuous actions into discrete tokens for VLA training, and benchmarks strategies on *your* data. Built-ins: `uniform-bins` (RT-1), `openvla-bins`, `quantile-bins`, `mu-law`.

```bash
forge tokenize compare ./my_dataset --sample 20            # reconstruction error, vocab use
forge tokenize write ./my_dataset ./tokenized --strategy openvla-bins
```

**Visualize** in the browser (default, no install), matplotlib, OpenCV or [Rerun](https://rerun.io) (cameras and time series on one timeline).

```bash
forge visualize pusht
forge visualize pusht --backend rerun --segment
```

![Rerun viewer showing a camera stream alongside action and state time series](docs/assets/rerun_viz.png)

Details: [segment](forge/segment/README.md) · [tokenize](forge/tokenize/README.md).

---

# The data engine

<p align="center">
<img src="docs/assets/readme/engine.svg" alt="Datasets from local disk, hf:// and cloud buckets flow through ingest, quality, embed, search, dedup and curate; each stage appends to a catalog table (episodes, quality_scores, embeddings, dedup_edges, curation_labels), and Studio reads the catalog" width="100%">
</p>

The toolkit works on one dataset. The **catalog** makes forge a system of record: append-only Parquet tables that register every episode you ingest and annotate it with quality, embeddings and curation decisions, all queryable with SQL. There is no server (Parquet plus embedded DuckDB), it lives in a local directory or an `s3://` / `gs://` bucket, and pandas, Polars or Spark can read it without forge.

```bash
python -m pip install -e ".[catalog,hub,lerobot]"  # run from the repository root
```

### 1. Ingest and query

Every command accepts [`--json`](docs/cli.md#machine-readable-output) for scripts and agents. Hub ingest reads LeRobot v3 metadata and proprioception without downloading videos. Embedding and Studio thumbnails need media.

```bash
forge catalog init ./forge-catalog                                 # local dir or cloud bucket
forge ingest ./my_dataset -c ./forge-catalog                       # register + score each episode
forge ingest hf://lerobot/pusht -c ./forge-catalog --limit 100 --seed 42  # stream a v3 sample
forge ingest s3://lab-bucket/raw/2026-07-18/ -c ./forge-catalog    # re-runs are a no-op (content hash)

forge query "SELECT language_instruction, count(*) FROM episodes GROUP BY language_instruction" -c ./forge-catalog
forge catalog stats -c ./forge-catalog
```

Use `--limit N` alone for the first N episodes of each source. Adding `--seed` samples without replacement before the content-hash check, so a rerun selects the same episodes. See the [benchmark harness](bench/README.md) for timed runs in a fresh catalog.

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

Vectors are versioned per model (`siglip-so400m@<ckpt-hash>`). Details: [forge/embed/README.md](forge/embed/README.md).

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

Choose `keep-higher-quality`, `keep-longer` or `keep-first` to resolve duplicates. Studio lets reviewers search by reason code, note or reviewer. Use `--max-thumbnails 0` to avoid fetching videos.

**Reproduce the dedup benchmark.** On an Apple Silicon Mac, Forge compared 50,415 synthetic 128-dimensional vectors in 2.99 seconds and recovered all 500 planted pairs with no false positives. The timer includes catalog reads, exact cosine comparisons and edge writes. The [benchmark guide](bench/README.md) explains how to rerun it and why synthetic results cannot establish accuracy on real robot videos.

### 4. Studio

Studio generates a self-contained HTML file for browsing episode scores, thumbnails, review decisions and near-duplicate pairs. Open it in any browser.

```bash
forge studio -c ./forge-catalog -o studio.html && open studio.html
```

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

Use `s3://` or `gs://` for dataset inputs and catalog storage. Forge uses the provider’s standard credential chain.

```bash
python -m pip install -e ".[s3]"            # or [gcs]
forge inspect s3://my-bucket/datasets/run_0413
forge inspect gs://lab-data/demonstrations
```

For **LeRobot v3** and **Zarr**, `inspect` and `ingest` stream with range requests instead of downloading. Inspecting a 464 MB cloud dataset fetches about 3 KB; ingesting it reads only the proprio columns (about 3 MB), never the videos. Other formats are downloaded to a temp dir and cleaned up. Conversion outputs are local only for now. Guide: [forge/io/README.md](forge/io/README.md).

## Dataset registry

23+ well-known robotics datasets, usable by name. **[Browse online](https://arpitg1304.github.io/forge/registry.html)**

```bash
forge registry list --format rlds --embodiment franka
forge registry search "franka manipulation"
forge inspect droid                                        # resolve a registry ID
forge demo                                                 # download, inspect and score a demo
```

To add a dataset, see [forge/registry/CONTRIBUTING.md](forge/registry/CONTRIBUTING.md).

## Commands

| | |
|---|---|
| **Toolkit** | `inspect` · `convert` · `quality` · `lint` · `filter` · `dedup` · `segment` · `tokenize` · `visualize` · `stats` · `export-video` |
| **Data engine** | `catalog init` · `ingest` · `query` · `catalog stats` · `embed` · `search` · `catalog dedup` · `curate` · `studio` |
| **Discovery** | `hub` · `local` · `registry` · `demo` · `formats` · `version` |

Full reference: [docs/cli.md](docs/cli.md), or `forge <command> --help`.

## Known limitations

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

- Measure Hub ingest on DROID and GPU decoding, embedding and deduplication on BridgeData V2.
- Evaluate duplicate detection against reviewed robot demonstrations.
- Export versioned training sets with episode-level splits, mixture weights and source lineage.
- Track curation choices alongside policy evaluation results.

Other planned work includes rosbag state and action extraction, YAML field mappings, idle trimming, episode-length and camera-drift checks, action-to-state lag estimates, depth and point clouds, GR00T export, Hub publishing and distributed conversion.

## Development

```bash
make venv && source .venv/bin/activate
make install-dev
make test
```

Contributions welcome. Start with [docs/architecture.md](docs/architecture.md).

## License

MIT
