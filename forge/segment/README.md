# Forge Segment

Split episodes into contiguous intervals using statistical changepoints, measured motion, gripper events or changes in a camera stream. Only `--method video` decodes images. All methods preserve the original episode frame coordinates.

## Usage

### CLI

```bash
# Basic segmentation
forge segment ./my_dataset/

# HuggingFace dataset
forge segment hf://lerobot/aloha_sim_cube

# Export JSON report and timeline visualization
forge segment ./my_dataset --export segments.json --plot timeline.png

# Choose signal and tune PELT parameters
forge segment ./my_dataset --signal action --penalty 5.0 --cost-model l2

# Sample a subset of episodes
forge segment ./my_dataset --sample 20

# Disable per-dimension normalization
forge segment ./my_dataset --no-normalize

# Use AIC penalty instead of BIC
forge segment ./my_dataset --penalty aic --min-segment-length 15
```

### Find boundaries from video

Choose a camera by its exact name. Visual detection works without joint positions or actions. Sampling defaults to 5 Hz. The first example requires only decoded frames and NumPy. Optical flow needs the video extra. The embedding methods need the embed extra and fetch their pinned model on first use.

```bash
forge segment ./aloha_mobile_cabinet --method video --camera cam_left_wrist \
  --video-feature difference --video-rule peaks --min-duration 0.2 --label --export visual.json

forge segment ./droid_100 --method video --camera wrist_image_left \
  --video-feature flow --video-rule transitions --debounce 0.2 --min-duration 0.2

forge segment ./droid_100 --method video --camera wrist_image_left \
  --video-feature dinov2-small --video-rule transitions --debounce 0.2 \
  --video-hz 5 --min-duration 0.2 --export embeddings.json
```

| Feature | Change between sampled frames | Starting threshold |
|---|---|---:|
| `difference` | Mean absolute luma change, 0–255 | 5 |
| `flow` | Mean dense flow magnitude in downscaled pixels | 1 |
| `residual` | Mean residual flow after a global affine fit, in downscaled pixels | 0.5 |
| `dinov2-small`, `dinov2-base`, `dinov2-large`, `siglip-so400m` | Cosine distance between adjacent normalized image embeddings | 0.05 |

Tune `--video-threshold` for the camera, sampling rate and target. The starting values are generic. The [video study](../../bench/segmentation/video.md) calibrates separate thresholds for each camera group. Pixel and flow features share [quality](../quality/video/README.md) primitives and use a longest side of 160 pixels or less. Flow here measures displacement per sampled pair. The quality report also measures speed and integrity.

- `peaks` marks a local maximum above or at threshold as `visual_change`. It uses the nearest source frame to the pair midpoint and waits for the next pair to confirm the peak. First and last pairs cannot be peaks. This rule needs four sampled frames.
- `transitions` emits `visual_motion` or `visual_pause` when change stays on a different side of the threshold for `--debounce` seconds. The first sustained state sets the baseline. A transition uses the first frame of the changed pair. This rule needs at least three sampled frames.
- The exported `per_episode[].video` holds `sample_frames`, `sample_seconds`, `pair_scores`, the actual threshold and optional model ID. Score `i` compares samples `i` and `i+1`. Each event records its own source frame, confirmation frame and whether the minimum-length filter kept the cut. Units for `--min-segment-length` are original frames. For comparisons across cameras use `--min-duration`.
- Sampling takes the first observation at or after each tick, at most once per source frame. Complete increasing timestamps take precedence over FPS. The command skips episodes with unusable clocks, large gaps, or missing, black, corrupt or differently sized sampled images. Run `forge quality --video` for a separate camera integrity check. Unsampled image faults can still be missed.
- Camera movement, lighting and occlusions can trigger a cut. The labels describe visible change only. For measured motion and explicit gripper direction, use the event methods below.

### Review motion and gripper events

For ALOHA Static Coffee, state columns 6 and 13 correspond to the left and right grippers. Larger readings indicate wider opening on both arms. Check your own schema and camera views before reusing this mapping.

```bash
forge segment ./aloha_static_coffee --method hybrid --gripper-dims 6,13 \
  --gripper-polarity open-high,open-high --min-duration 0.2 \
  --label --export events.json --plot timeline.png

forge segment ./droid_100 --method motion --motion-threshold 0.1 --debounce 0.1
```

| Method | Evidence for a cut |
|---|---|
| `pelt` (default) | A statistical change in the selected signal |
| `motion` | Sustained motion or a pause, measured by root mean square speed over non-gripper columns |
| `gripper` | A sustained excursion from a recent low or high on a mapped column |
| `hybrid` | Both kinds of event, with priority for gripper cuts when intervals would be too short |

Event methods use raw position samples from `observation.state`, `state`, `qpos` or `joint_positions`. They require timestamps or FPS and skip recordings with timestamp gaps over three times the median step. PELT cost, penalty and normalization settings apply only to `pelt`.

- **Mapping.** Pass zero-based `--gripper-dims` in the selected position signal, with negative indices counting from the end. Gripper and hybrid modes require explicit columns. Motion mode excludes any mapped columns. There is no automatic mapping from action commands or the last state dimension.
- **Direction.** Omit polarity for neutral `gripper_rising` and `gripper_falling` events. Supply one `open-high` or `open-low` per column for `gripper_opening` and `gripper_closing`. Closing alone cannot confirm a successful grasp.
- **Sensitivity.** The defaults are `--gripper-delta 0.15` in raw units and `--motion-threshold 0.1` in raw units per second. Use comparable units for motion channels. Tune both thresholds for your robot. A gripper can reverse direction without reaching a fully open or closed position.
- **Timing.** `--debounce 0.1` requires 100 ms of sustained evidence. Both the gripper reference and the excursion must persist. Motion uses position differences divided by elapsed time and timestamps each interval at its first frame. The first sustained motion state establishes the baseline. Minimum segment length is applied separately.

For noisy measurements, try `--method motion --motion-window 0.2` or use the same window with `hybrid`. The default of zero compares adjacent frames. A positive window takes the position difference across an odd number of sample intervals centered on each interval and divides by actual elapsed time. At 5, 15 and 50 Hz, a 0.2 s request spans 1, 3 and 11 intervals respectively. Support shrinks at the ends. Wider windows can suppress noise, hide short reversals and delay confirmation. The [segmentation study](../../bench/segmentation/README.md) also tested a lower speed threshold of 0.06. Results varied by dataset.

Inspect `per_episode[].events` in the exported report. Each event records the threshold crossing (`frame`, `time_seconds` relative to episode start), the later `confirmed_frame`, contributing `channels`, measured `value`, and `threshold`. Gripper events also include `baseline` and `baseline_frame`. Simultaneous arms keep separate records at a shared cut. Events suppressed by minimum length remain visible with `used_as_cut: false`. The summary counts all events. With `--label`, interval names describe the event at the start of the interval, without inferring what skill followed.

### Compare PELT with the viewer

```bash
forge segment ./my_dataset --label --export segments.json
forge visualize ./my_dataset --backend web --segment
```

Viewer overlays use PELT. The CLI, Python API and both viewer overlays now default to L2 for consistent boundaries and faster CPU review. Use `--cost-model rbf` or `SegmentAnalyzer(cost_model="rbf")` to select the earlier CLI detector. The cost model can change the number of cuts substantially. Validate it against your own demonstrations.

The viewers enable phase labels automatically. `--label` applies the same heuristics in the CLI. A gripper closing can suggest a grasp but cannot establish that the robot picked anything up. Without a complete gripper state or command stream, labels describe motion only.

### Time and missing data

```bash
forge segment ./my_dataset --min-duration 0.5 --label --json
```

Intervals use zero-based frame offsets with an exclusive end. The default minimum is 10 frames. Use either `--min-segment-length` in frames or `--min-duration` in seconds. In Python, `min_duration` takes precedence. A valid episode too short to split stays whole.

Timestamps mark frame starts. The final frame uses the median time step. If timestamps are absent, Forge uses episode FPS. With neither time source, durations are null and a seconds-based request skips the episode. For irregular sampling, Forge filters proposed cuts against actual elapsed time, including the final interval.

Forge skips episodes with gaps in frame indices, partial or non-increasing timestamps, missing samples, inconsistent dimensions or nonfinite signal values. It can use joint positions when the entire state stream is absent. Skips retain the episode ID, frame count and `error` in the report. Only valid episodes contribute to statistics and plots.

The CLI returns 0 for success, 1 for empty or partially processed datasets and 2 for invalid options. On partial success, `--export` still saves the report and `--json` includes it under `data`. Check `summary.skipped` and `per_episode[].error` before using the boundaries.

### Python API

```python
from forge.segment import SegmentAnalyzer

# Analyze a full dataset
analyzer = SegmentAnalyzer(label_phases=True)
report = analyzer.segment_dataset("./my_dataset")
print(report.summary)                    # {'mean_segments': 3.2, ...}
report.to_json("segments.json")

# Segment a single episode from numpy arrays
import numpy as np
signal = np.repeat([0.0, 1.0, 0.0], [52, 79, 69])[:, None]
result = analyzer.segment_episode_arrays(
    episode_id="ep_0",
    signal=signal,
    signal_name="observation.state",
    fps=30.0,
)
print(result.changepoints)               # [52, 131]
print(result.num_segments)               # 3
for seg in result.segments:
    print(f"  [{seg.start}:{seg.end}] {seg.duration_frames} frames")
```

## How It Works

### PELT (Pruned Exact Linear Time)

PELT is an exact changepoint detection algorithm that finds points where the statistical properties of a signal change abruptly. It minimizes:

```
sum(cost(segment_i)) + n_changepoints * penalty
```

- **Cost function** (`--cost-model`): Measures homogeneity within a segment. The default is `l2`. Alternatives include `rbf`, `l1`, `normal` and single-channel `ar`.
- **Penalty** (`--penalty`): Controls the number of changepoints. Higher penalty = fewer segments. `bic` (Bayesian Information Criterion) adapts to signal length and dimensionality. `aic` is less conservative. You can also pass a numeric value directly.

Reference: Killick, Fearnhead & Eckley, "Optimal Detection of Changepoints with a Linear Computational Cost", JASA (2012).

### Signal Selection

The `--signal` flag determines which proprioception field to segment on:

| `--signal` value | Frame field | Fallback |
|---|---|---|
| `observation.state` (default) | `frame.state` | `frame.joint_positions` |
| `qpos` / `joint_positions` | `frame.joint_positions` | — |
| `joint_velocities` | `frame.joint_velocities` | — |
| `action` | `frame.action` | — |

Currently limited to proprioception signals. Vision-based segmentation (e.g., on image embeddings) is not yet supported.

### Normalization

With `--normalize` (the default), each dimension is z-score normalized before PELT:

```
signal_normalized = (signal - mean) / (std + 1e-8)
```

This prevents high-magnitude dimensions (e.g., shoulder joint +/-3 rad) from dominating over low-magnitude ones (e.g., gripper 0-1). Disable with `--no-normalize` if your signal dimensions are already on a comparable scale.

### Penalty Selection Guide

| Penalty | Formula | When to use |
|---|---|---|
| `bic` | `ln(T) * D` | Default. Adapts to signal length and dimensionality. |
| `aic` | `2 * D` | Less conservative — detects more changepoints. |
| Numeric (e.g., `5.0`) | Used directly | Full manual control. Start low, increase to reduce segments. |

Where `T` = number of frames, `D` = signal dimensionality.

## Output Format

### JSON Report

```json
{
  "dataset_path": "./my_dataset",
  "num_episodes": 100,
  "config": {
    "signal": "observation.state",
    "penalty": "bic",
    "cost_model": "l2",
    "min_segment_length": 10,
    "normalize": true
  },
  "computed_at": "2026-03-08T...",
  "summary": {
    "segmented": 100,
    "skipped": 0,
    "mean_segments": 3.2,
    "median_segments": 3,
    "min_segments": 1,
    "max_segments": 8,
    "total_changepoints": 220
  },
  "per_episode": [
    {
      "episode_id": "ep_0",
      "num_frames": 200,
      "signal_name": "observation.state",
      "signal_dim": 7,
      "changepoints": [45, 120],
      "segments": [
        {"start": 0, "end": 45, "duration_frames": 45, "duration_seconds": 1.5},
        {"start": 45, "end": 120, "duration_frames": 75, "duration_seconds": 2.5},
        {"start": 120, "end": 200, "duration_frames": 80, "duration_seconds": 2.67}
      ],
      "num_segments": 3,
      "fps": 30.0,
      "error": null
    }
  ]
}
```

### Timeline PNG (`--plot`)

A horizontal timeline with one row per episode. Segments are colored rectangles, changepoints are vertical black lines. Useful for visually comparing segmentation consistency across episodes.

## Module Structure

```
forge/segment/
    __init__.py       Public API exports
    config.py         SegmentConfig dataclass (signal, penalty, cost model, normalization)
    analyzer.py       SegmentAnalyzer — signal extraction, PELT execution, dataset orchestration
    models.py         Segment, EpisodeSegmentation, SegmentationReport (with JSON I/O)
    plot.py           Timeline visualization (matplotlib, optional dependency)
```

## Dependencies

- **Required for PELT**: `ruptures>=1.1.0` — install with `pip install forge-robotics[segment]`
- **Optional for `--plot`**: `matplotlib>=3.7.0` — install with `pip install forge-robotics[visualize]`
