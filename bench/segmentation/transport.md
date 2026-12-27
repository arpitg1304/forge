# Visible transport across scenes

Can a detector tell **which object** begins moving with a gripper? This
follow-up to the [coffee pilot](object.md) contains 56 real, 2.4-second
windows from distinct episodes. In 16 windows we ask twice, switching only
the target box. For example, DROID 21 shows a duck and a metal pot.
A detector that ignores the target will give both the same answer.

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
running detectors. Keep camera media and exports local.

For evaluation, pass only the primary RGB frames, FPS and the relevant
initial boxes to each method. Hide names, IDs, target count, clock origin,
other views and task metadata. Use DROID development for calibration.
Score the other splits separately, excluding unclear targets. Count a
lost positive as a miss and report losses on negatives too. Use ±250 ms
one-to-one matching, report negative alarms by kind, and count paired
success only when the moving target matches and the stationary target
has no proposal or loss. Resample whole episodes together. Include a
clock-only control. No detector results have been used to select this set.
