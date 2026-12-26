# Video segmentation on Mobile ALOHA and DROID

The [protocol](video_protocol.md) fixes the main comparison and an additional split check. The target is **when a visible movement happens**. None of these measurements establishes object contact, task completion or downstream policy quality.

## What worked on this Mac

**Start with simple camera features.** Frame differences located rapid gripper changes on Cabinet. On DROID, optical flow after subtracting global camera motion was the strongest camera-only method on the main split. Larger image encoders brought no consistent advantage. Keep telemetry and original timestamps available.

### Event F1 within 250 ms

Each cell shows **main split / five-fold check**. The main evaluation covers 158 Cabinet jaw estimates on 15 episodes and 30 DROID motion estimates on five episodes. The wrist and exterior columns score the same DROID targets.

| Method | Cabinet wrists | DROID wrist | DROID exterior |
|---|---:|---:|---:|
| Measured positions | 0.771 / 0.807 | 0.571 / 0.520 | 0.571 / 0.520 |
| Pixel difference | 0.742 / 0.763 | 0.373 / 0.513 | 0.456 / 0.416 |
| Optical flow | 0.559 / 0.506 | 0.592 / 0.425 | 0.448 / 0.385 |
| Residual flow | 0.523 / 0.492 | 0.600 / 0.508 | 0.621 / 0.519 |
| DINOv2 Small | 0.660 / 0.681 | 0.369 / 0.362 | 0.471 / 0.496 |
| DINOv2 Base | 0.670 / 0.661 | 0.393 / 0.366 | 0.500 / 0.500 |
| DINOv2 Large | 0.634 / 0.620 | 0.059 / 0.374 | 0.468 / 0.443 |
| SigLIP SO400M | 0.571 / 0.608 | 0.481 / 0.403 | 0.111 / 0.333 |
| Telemetry and camera agreement | 0.777 / 0.833 | 0.348 / 0.529 | 0.468 / 0.522 |

**Review precision.** On Cabinet, 101 of 102 proposals supported by both camera and telemetry matched a reference, with 57 misses. Telemetry alone had 121 matches, 35 extras and 37 misses. Agreement could prioritize a short review queue. Using it to delete unsupported movements would lose 20 more visible transitions. The paired 95% interval for the F1 difference was −0.091 to +0.092.

**Timing.** At ±100 ms, Cabinet pixel difference scored 0.684 and the gripper threshold scored 0.287. At ±500 ms the same methods scored 0.756 and 0.994. The visual peak and a sensor threshold crossing describe different parts of a stroke. Sampling at 5 Hz limits the precision of these estimates.

**Transfer.** DROID exterior residual flow matched 18 of 30 estimates with ten extras. Telemetry matched 20 with 20 extras. Their F1 difference was +0.049 with a paired 95% interval of −0.075 to +0.203. In the five-fold check their F1 scores were nearly equal. On the wrist, calibration selected pixel difference for fusion, which missed many evaluation events. The selected feature changed across folds.

**Failure case.** On DROID wrist clips 015, 016 and 018, every DINOv2 Large pair exceeded the calibrated threshold. A continuously active trace produces no change of state. The model proposed only four transitions across the five test clips. Its performance improved markedly when calibration rotated. This illustrates the sensitivity of a single absolute threshold across scenes.

### Feature extraction speed

One warm pass over 3,200 images on an Apple M5 Pro with 64 GiB RAM, macOS 26.3.2. The CPU methods include grayscale conversion and pairwise scoring. Encoder timing includes preprocessing, FP32 inference on Apple Metal and return of normalized host vectors in batches of up to 16. It excludes the final cheap cosine comparison. Model loading, video decode, disk access and boundary scoring are excluded. These are local measurements with other light work on the same machine.

| Feature | Vision parameters | Dimensions | Seconds | Images/s |
|---|---:|---:|---:|---:|
| Pixel difference | — | — | 1.13 | 2,824.8 |
| Optical flow | — | — | 4.34 | 738.2 |
| Residual flow | — | — | 6.36 | 503.3 |
| DINOv2 Small | 22.1M | 384 | 12.41 | 257.9 |
| DINOv2 Base | 86.6M | 768 | 31.98 | 100.1 |
| DINOv2 Large | 304.4M | 1,024 | 99.93 | 32.0 |
| SigLIP SO400M | 428.2M | 1,152 | 489.96 | 6.5 |

### Try the study settings

These thresholds were calibrated on five episodes per task. They apply to the indicated views at 5 Hz. Use separate calibration recordings on another setup.

```bash
forge segment ./aloha_mobile_cabinet --method video --camera cam_left_wrist \
  --video-feature difference --video-threshold 42.6984644 --video-hz 5 \
  --video-rule peaks --min-duration 0.2 --label --export cabinet.json

forge segment ./droid_100 --method video --camera exterior_image_1_left \
  --video-feature residual --video-threshold 0.2973238 --video-hz 5 \
  --video-rule transitions --debounce 0.2 --min-duration 0.2 --label --export droid.json
```

## Methods

We decoded 3,200 original RGB samples at 5 Hz across 30 episode windows and two views per window. There were 20 twelve-second Cabinet windows and ten eight-second DROID windows. The same sampled arrays went to every feature extractor. Image encoders retained their native preprocessing, so comparisons across families also reflect resolution and preprocessing. DINOv2 used final CLS vectors at 224 pixels. SigLIP used its pooled image representation at 384 pixels. All vectors were L2-normalized before scoring adjacent cosine distances. Per-episode catalog embeddings would lose this timing information.

We also ran three CPU methods using [Forge quality](../../forge/quality/video/README.md) primitives. Pixel difference is mean absolute luma change. Flow is mean Farnebäck displacement. Residual flow is the mean displacement left after fitting global affine image motion. All use a longest side of 160 pixels or less. A moving wrist camera can create large background changes even if the fingers are stationary.

### Evaluation

- **Cabinet.** Calibrate on episodes 000–004. Evaluate 005–009 and 030–039. Identify peaks in the selected feature separately for each wrist. Compare them with visible jaw motion by arm. Use gripper threshold crossings on state columns 6 and 13 as the telemetry baseline.
- **DROID.** Calibrate on 010–014. Evaluate 015–019. Detect transitions into and out of at least 200 ms of sustained activity in the wrist view. Repeat on the exterior view of the very same episodes. Compare both with adjacent-frame RMS speed events using seven state channels.
- **Thresholds.** For each camera group and feature, select from 19 empirical percentiles of calibration scores, maximizing ±250 ms F1 and breaking ties toward the higher threshold. The separate five-fold check refits every threshold with episode ID modulo five determining the held-out fold. The two views stay together.
- **Fusion.** Use the feature with the highest calibration F1 for each group. Match telemetry and camera proposals one-to-one within 400 ms and keep their average times. Discard unmatched proposals. This is a research comparison only. Forge's existing `hybrid` mode combines motion and gripper measurements.
- **Scoring.** Exclude 400 ms at each edge. Score each arm separately, ignoring direction. Match as many events as possible, then minimize total absolute timing error. Pool TP, FP and FN to calculate F1. Resample episodes in 2,000 paired bootstrap draws. The camera comparison scores proposals before constructing a final partition. It differs from the earlier typed and untyped segmentation tables.
- **Limits.** All landmarks are single-reviewer AI estimates made on 5 Hz contact sheets during the earlier study. They have already been inspected and cannot serve as independent human ground truth. The five DROID evaluation episodes limit transfer claims. The 100 ms tolerance is especially sensitive to rounding and review uncertainty.

## Reproduce

Start from the repository root. Install the benchmark dependencies with `python -m pip install -e '.[dev,segment,lerobot,video,embed]' torchvision`. Use the pinned Cabinet and DROID snapshots in [recorded.py](recorded.py). The frame and scoring commands accept `--hub /path/to/hub` for a non-default Hugging Face cache. Model weights are fetched by revision on first use. Set `HF_HUB_OFFLINE=1` when the weights are cached.

```bash
R=.cache/segmentation-video-run
python -m bench.segmentation.video_frames "$R"
for encoder in dinov2-small dinov2-base dinov2-large siglip-so400m; do
  python -m bench.segmentation.video_models "$R" "$encoder" --device auto
done
python -m bench.segmentation.video_classical "$R"
python -m bench.segmentation.video_scores "$R"
python -m bench.segmentation.video_review "$R" "$R/review.html"
```

Allow about 2.2 GiB for local decoded samples plus model weights. Keep the HTML local because it embeds frames from the source recordings. Its camera views show resized WebP previews. The benchmark uses the original decoded RGB arrays. The per-method JSON files include feature times and encoder details. The NPZ files contain separate vectors or changes per camera window. `signals.json` holds the individual score traces, references and telemetry events. `results.json` includes calibration trials, predictions, paired intervals, the secondary analysis and timings.

Run `python -m bench.segmentation.video_scores "$R" --rescore` to recompute scores from the saved signals and timings without camera data or weights. See the [segment CLI guide](../../forge/segment/README.md#find-boundaries-from-video) for applying a feature and threshold to other recordings.
