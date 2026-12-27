# Can a transport decision survive later occlusion?

**Yes, with a tradeoff.** On 34 additional episodes the new rule kept two
coffee-pod detections that full-clip tracking would discard. One was timely
and the other was 320 ms late. Across all tasks, false alarms on stationary
or non-transport targets fell from 3/30 to 1/30 versus the previous fixed
camera tracker. Both methods found 16/26 onsets. Seven tracks still failed.

Keep this in the benchmark. The [previous study's](transport_followup.md)
frozen linear models transferred better overall. The new rules disagree
about when motion starts and neither consistently wins across tasks.
This study concerns one visible transport onset in a short, manually
initialized window. It does not establish whole-episode segmentation
quality or physical grasp success.

## What changed

- Track the gripper and object from their initial boxes. Allow corners
  two pixels apart instead of four. Keep the original three-point minimum
  and forward/backward check. Assume a fixed camera.
- Measure shared displacement over roughly 160 ms in image widths per
  second. The object must cover 10–90% of its net displacement by the
  midpoint, allowing repeated images while rejecting an isolated jump.
- Fit one speed threshold on the 17 clear DROID development targets from
  [the original set](transport.md). Search 0.005 to 0.100 in steps of
  0.005 using the visual rule with original point spacing. Maximize F1,
  then minimize negative alarms, then prefer the higher threshold. Keep
  **0.040** unchanged for all tasks, variants and rates.
- Require at least 15% jaw closure, movement of the corresponding arm,
  and an estimated gap between translated boxes of at most 4% of image
  width. These are experimental heuristics. DROID's unnamed channels
  0–2 serve as position proxies with a minimum displacement of 0.002
  in recorded units. Channel 6 increases with closure in these samples.
  ALOHA uses six joint positions with a minimum displacement norm of
  0.01 and one minus the jaw value. Use the right arm for Shrimp and
  the left for Cabinet and Coffee. Check frame indices, timestamps,
  state shapes and ALOHA gripper names before scoring.
- Report the first qualifying midpoint and the frame that completes its
  evidence. Preserve those coordinates if tracking later fails. Keep a
  separate loss frame. Without a confirmed proposal, a lost track stays
  unknown and cannot pass a stationary control. The secondary offline
  rule also requires half the maximum supported speed over the surviving
  track. Its window end is distinct from when the final choice is known.

## Fresh comparison

The [new key](transport_fresh.json) contains 60 targets in 34 episodes.
One AI reviewer estimated boxes and onsets before scoring. Four unclear
targets are excluded. Each of the 26 onsets has a same-video stationary
control. Four other clips have no clear transport within the window.
The original 66 episodes informed design and are excluded from this table.

| Task and episodes | Previous fixed restart | First supported window | Offline half peak | Frozen linear, median |
|---|---:|---:|---:|---:|
| DROID 0–9 | 0.615 | 0.769 | 0.615 | 0.769 |
| ALOHA Shrimp 8–13 | 0.923 | 0.667 | 1.000 | 1.000 |
| ALOHA Cabinet 20–25 | 0.500 | 0.727 | 0.727 | 0.727 |
| ALOHA Coffee 20–31 | 0.462 | 0.500 | 0.333 | 0.727 |
| **Pooled F1 at ±250 ms** | **0.627** | **0.667** | **0.667** | **0.809** |

Pooled F1 uses counts across native-rate clips. A mistimed proposal
contributes both a miss and an extra prediction. The paired 95% episode
bootstrap interval for the primary change spans −0.156 to +0.234.
Correct moving/stationary pairs rose from 12/26 to 13/26. The five
saved linear seeds ranged from 0.783 to 0.809 pooled F1, using their
original grid-corrected motion features and development thresholds.
No model was trained in this study.

**Which changes helped?** Keeping the visual rule and original spacing
fixed, requiring survival for the whole clip scored 0.667. Accepting
evidence before loss scored 0.680. Adding the jaw check scored 0.653.
The arm check and closer initial points left pooled F1 at 0.653.
The proximity check brought it to 0.667. Sensor gating did not improve
on the visual-only rule here. Four Cabinet outlet tracks and three
Coffee tracks were lost. Two of the Coffee losses followed a proposal.

**Rate sensitivity.** We reran tracking on the same 24 fresh ALOHA
episodes at 15 and 30 Hz using nearest native frames. The 50 Hz row uses
the original images. Predictions and state checks use native coordinates.
These are repeated measurements, not additional episodes.

| Input rate | Previous fixed restart | First supported window | Offline half peak |
|---|---:|---:|---:|
| 15 Hz | 0.500 | 0.686 | 0.743 |
| 30 Hz | 0.595 | 0.629 | 0.686 |
| 50 Hz | 0.632 | 0.629 | 0.686 |

**Selection limits.** DROID windows were located around gripper changes.
Episode 4 shows a close with a marker remaining in a mug. Episode 5
shows a block shifting and slipping away, with unclear sustained motion.
Coffee includes both closure and later movement windows. The drip tray
replaces a cup that was obscured at initialization. Shrimp tests a pitcher
against a bowl. Cabinet includes pots and shallow pans against a wall
outlet. These are new episodes for this comparison, with repeated tasks,
selected windows and no independent human labels. They do not measure
the prevalence of failed grasps.

## Reproduce

Use an editable checkout with NumPy, PyArrow and OpenCV, and the pinned
LeRobot snapshots in the local Hugging Face cache. Use fresh directories
for the three inputs. The review HTML omits reference answers.

```bash
D=.cache/transport-decisions
python -m bench.segmentation.transport "$D/original"
python -m bench.segmentation.transport "$D/cabinet" --cabinet
python -m bench.segmentation.transport "$D/fresh" --fresh
python -m bench.segmentation.transport "$D/fresh" --fresh --review
python -m bench.segmentation.transport_trial "$D/all.json" \
  --transport "$D/original" --cabinet "$D/cabinet" --fresh "$D/fresh" --rates
```

The runner writes the classical variants, per-target evidence and file
hashes. The primary rule is `near`, the offline rule is `half`, and
`baseline` is the previous fixed restart. Add `start` to clip-relative
frames to locate them in the episode. The separate linear replay requires
the saved OBJ-06 checkpoints. Keep them and the recordings local.

For a single aligned window use
`bench.segmentation.transport_prefix.detect(rgb, fps, grip, target, state, arm, 0.04)`.
Pass RGB uint8 images, initial xyxy boxes with exclusive upper edges,
one state row per frame and the dataset identifier from the key for
`arm`. This is an experimental CPU helper. Forge CLI defaults are unchanged.
