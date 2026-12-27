# Visible transport across scenes

Can a detector tell **which object** begins moving with a gripper? This
follow-up to the [coffee pilot](object.md) contains 56 real, 2.4-second
windows from distinct episodes. In 16 windows we ask twice, switching only
the target box. For example, DROID 21 shows a duck and a metal pot.
A detector that ignores the target will give both the same answer.

The [follow-up study](transport_followup.md) tests camera compensation, onset timing and small learned models on this set and a new pot-lift task.

## Provisional reference set

| Split | Episodes | Targets | Onset | No transport | Unclear |
|---|---:|---:|---:|---:|---:|
| DROID development | 16 | 19 | 7 | 10 | 2 |
| DROID evaluation | 32 | 37 | 10 | 19 | 8 |
| ALOHA transfer | 8 | 16 | 8 | 8 | 0 |
| Total | 56 | 72 | 25 | 37 | 10 |

One AI reviewer estimated the boxes and labels from video before running any
predictor. These estimates await independent review. Judge the first frame
of sustained motion with the gripper, visible for at least 0.1 seconds
(two intervals at 15 Hz, five at 50 Hz). Ignore a brief nudge, finger closure
or the motion of a different object. Use unclear when visibility or object
identity is insufficient. No transport applies only within the window.
The label says nothing about eventual success, contact force or lift height.

- DROID includes rigid objects, tools and fabric, with clutter, reflections,
  low light and occlusion. We surveyed episodes 20–99 in both exterior views.
  Gripper-state changes helped locate candidate windows. We checked apparent
  retries against the wrist view. The first 20 episodes were reserved for
  the previous camera study. No coffee clips are reused.
- The 37 negatives include 16 paired neighbors, seven other stationary
  neighbors, five withdrawals, four closes without clear transport, three
  fixtures and two approaches. Episodes 36, 50, 58 and 69 are the four close
  cases. They are candidates for failed attempts. The data cannot establish
  intent or physical grasp failure. No confirmed drops are claimed.
- ALOHA Mobile Shrimp episodes 0–7 hold out another embodiment, angle, rate
  and resolution. Each includes an oil pitcher and an orange bowl in the
  same kitchen. Report this as one repeated setup. It is easy to exploit
  object identity or position in that scene.
- Visual selection favors interpretable events. Window starts vary by
  episode, with some already near contact. Estimated onset offsets span
  0.60–1.98 s. Repeated recognizable setups stay together. Scene groups
  are visual estimates, with episode IDs as fallbacks. Site independence
  has not been verified. This is a challenge set, unsuitable for estimating
  failure prevalence.

## Rebuild and review

The [key](transport_key.json) pins the LeRobot snapshots and SHA-256 of the
five source files. Use an editable checkout with NumPy, PyArrow and OpenCV.
Both commands operate locally. Pass `--hub /path/to/hub` during extraction
to override the Hugging Face cache. Choose a fresh output directory.

```bash
R=.cache/transport-v1
python -m bench.segmentation.transport "$R"
python -m bench.segmentation.transport "$R" --review
```

The first command saves one NumPy archive per episode and a label-free
`index.json`. Each camera contains RGB uint8 frames in time, height, width,
channel order. DROID has 36 frames per camera at 320 × 180, with a primary
exterior view, another exterior view and a wrist view. ALOHA has 120 frames
at 640 × 480 from the high camera. Video offsets come from per-camera
episode metadata. Frame numbers are zero-based and episode-local. Stops
and the right and bottom edges of initial boxes are exclusive.

```python
import json
from pathlib import Path
import numpy as np

root = Path(".cache/transport-v1")
clip = json.loads((root / "index.json").read_text())["clips"][0]
with np.load(root / clip["file"]) as archive:
    rgb = archive[clip["camera"]]
target = clip["targets"][0]
print(rgb.shape, clip["gripper"], target["box"])
```

Open the standalone `review.html` for independent annotation. It embeds
WebP previews of every frame and omits answers and reasons. The boxes mark
the initial frame only. Use the other views for context and mark the onset
in the primary view. Export the draft as JSON. Target IDs encode dataset,
episode and zero-based target position in the key. Check the key hash before
joining a review. Resolve disagreements and version any revised key before
confirmatory comparisons. Keep camera media and exports local.

For evaluation, pass only the primary RGB frames, FPS and the relevant
initial boxes to each method. Hide names, IDs, target count, clock origin,
other views and task metadata. Use DROID development for calibration.
Score the other splits separately, excluding unclear targets. Count a
lost positive as a miss and report losses on negatives too. Use ±250 ms
one-to-one matching, report negative alarms by kind, and count paired
success only when the moving target matches and the stationary target
has no proposal or loss. Resample whole episodes together. Include a
clock-only control. No detector results have been used to select this set.

## Exploratory results on the first review

The two-box tracker identified the moving object on time and left its
stationary neighbor quiet in **1 of 13 evaluation and transfer pairs**.
Whole-frame flow found more onsets, but it produced the same answer for
both targets in a clip. Neither result supports shipping a new segmenter.

We ran all 56 episodes twice. Predictions and scores reproduced exactly.
We scored 62 targets and excluded 10 unclear cases. All results use the
original estimates from one AI reviewer. Both evaluation splits have now
been inspected. Use fresh episodes to confirm any changes developed here.

| Method | Dev F1 | DROID F1 | DROID hits | DROID alarms | ALOHA F1 | ALOHA hits | ALOHA alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gripper and object | 0.133 | 0.240 | 3/10 | 5/19 | 0.250 | 2/8 | 4/8 |
| Gripper only | 0.235 | 0.222 | 3/10 | 8/19 | 0.125 | 1/8 | 4/8 |
| Whole-frame residual flow | 0.476 | 0.467 | 7/10 | 12/19 | 0.583 | 7/8 | 8/8 |
| Median onset time | 0.500 | 0.103 | 2/10 | 19/19 | 0.000 | 0/8 | 8/8 |

Hits fall within ±250 ms of the estimated onset. Alarms count proposals
on negatives. A mistimed proposal on a positive adds both a false positive
and a miss to F1. Both tracking methods lost three DROID negatives and
four positives and four negatives on ALOHA. A lost track produces no
proposal. The two-box method passed 1/5 DROID pairs and 0/8 ALOHA pairs.
The other methods ignore the target box and cannot pass this paired test.

### What went wrong

- **Timing.** All ten DROID two-box predictions on moving targets came
  late, by a median of five frames (333 ms). Widening the tolerance to
  ±500 ms raised F1 to 0.640. The strongest acceleration can come well
  after the start of sustained motion.
- **Camera motion.** In DROID 46, frames 140–142, the stationary bottle's
  tracked position moved 0.13 pixels and the gripper's moved 1.43 pixels.
  The top-quarter background estimate moved 46.08 pixels. Subtracting
  that displacement from both tracks made them appear to move together.
  In four ALOHA clips, the background ran out of reliable points even
  though both object and gripper still had enough.
- **Sensitivity.** Leaving DROID 28 out of calibration reduced DROID
  two-box F1 to zero. The 95% episode bootstrap intervals for two-box F1
  minus flow F1 span zero on DROID (−0.429 to 0.044) and ALOHA (−0.667
  to 0.038). ALOHA covers just one repeated scene.

As a **post-hoc diagnostic**, we rescored the surviving two-box tracks
without subtracting background motion, keeping thresholds and losses
fixed. DROID alarms fell to 2/19 and F1 rose to 0.381. ALOHA had zero
alarms and F1 of 0.667, with half the tracks still lost. Paired successes
rose to 2/5 and 4/8 respectively. This motivates testing a more reliable
camera reference and an earlier sustained-motion rule on fresh data.

### Reproduce the primary comparison

After extracting the clips above, run from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m bench.segmentation.transport_scores "$R" "$R/results.json"
```

The runner checks the key and clip hashes. It rounds the coffee pilot's
160 ms window to two frames at 15 Hz and eight at 50 Hz, and scales motion
by image width and elapsed time. Each method picks the development peak
threshold with the highest F1, breaking ties by fewer negative alarms and
then higher threshold. The clock uses the median development onset
(0.733 s). Settings stay fixed across the other two splits.

The JSON includes threshold trials, predictions, tracks, losses, alarms
by kind, episode bootstrap intervals and leave-one-scene-out scores.
Add `start` to a target's clip-relative reference `frame` to compare it
with the episode-local prediction `frame` and `lost_at`.
