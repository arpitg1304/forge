# Video segmentation on Mobile ALOHA and DROID

The [protocol](video_protocol.md) fixes the main comparison and an additional split check. The target is **when a visible movement happens**. None of these measurements establishes object contact, task completion or downstream policy quality.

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
