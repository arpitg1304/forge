# Timing object motion across cameras

**Keep this experimental.** The original tracker treated motion at the top
of the image as camera motion. Removing that assumption improved onset F1
on all three tasks. A fixed camera assumption did as well as the more
expensive grid estimate on two tasks and slightly better on the third.
The best timing rule changed across tasks. Two attention layers overfit
the six usable training onsets.

## What we measured

Use the [original transport protocol](transport.md) and match one visible
onset per target within ±250 ms. We revisited the 56 clips after seeing
the original results. Thresholds and model weights used DROID development
only. The 10 unclear judgments stay outside the scores. None of these
labels has had independent human review.

We froze the methods before surveying a different task. In ALOHA Mobile
Cabinet the left gripper helps lift a pot. The wall outlet is a stationary
control. The table uses [episodes 10–19](transport_cabinet.json), which
were new to the transport and jaw-event comparisons. Cabinet 0–9 had
appeared in an earlier wrist-camera study. We kept their pot-lift pilot
separate. Both batches share a kitchen, and Shrimp repeats one scene.

One AI reviewer estimated Cabinet lift times from video and the height of
the dark pot rim, then marked initial boxes before running the detectors.
Windows start 40–80 frames before the estimated lift. These are selected
events with distractors, so the test cannot estimate precision across
untrimmed episodes or detect physical grasp failure.

## Camera and timing controls

| Camera reference | Timing | DROID F1 | Shrimp F1 | Cabinet F1 |
|---|---|---:|---:|---:|
| Top quarter (original) | Largest restart | 0.240 | 0.250 | 0.400 |
| Top quarter | First sustained | 0.500 | 0.000 | 0.000 |
| Fixed | Largest restart | 0.381 | 0.941 | 0.800 |
| Fixed | First sustained | 0.571 | 0.000 | 0.000 |
| Grid | Largest restart | 0.381 | 0.941 | 0.762 |
| Grid | First sustained | 0.571 | 0.000 | 0.000 |
| Grid, gripper only | First sustained | 0.222 | 0.000 | 0.000 |
| Whole-frame residual flow | Largest restart | 0.467 | 0.583 | 0.400 |

Grid compensation tracks corners outside the initial boxes. Each of 12
cells contributes one median translation. At least four cells spanning
multiple rows and columns must agree and form a strict majority. A weak
step uses zero translation. This happened on 12/1,015 scored DROID target
steps, 9/1,904 Shrimp steps and 422/2,380 Cabinet steps. This approximation
cannot model camera rotation or parallax.

The restart rule seeks the largest increase in shared motion over roughly
160 ms. The first sustained rule requires every step for at least 100 ms
to clear a common speed threshold. Fit each threshold by development F1,
breaking ties by fewer alarms and then higher threshold. For first crossing
consider all positive scores, since a useful early crossing can be below
the maximum. Keep both targets in the same episode bootstrap sample.

- **DROID at 15 Hz.** Grid plus first sustained found 6/10 onsets with
  2/19 negative alarms, three lost negatives and 3/5 successful pairs.
  Median signed error across proposed positive targets fell from +333 ms
  to +133 ms. The paired 95% F1 difference interval versus the original
  was +0.059 to +0.601. Against flow it was −0.200 to +0.417.
  Omitting one development scene at a time gave 0.522–0.632 F1.
- **Shrimp at 50 Hz.** Grid plus restart found 8/8 with one alarm and
  7/8 successful pairs. The original lost four positives and four negatives.
  First sustained found none. In the first 400 ms after the estimated
  onsets, 39/160 tracked object steps were below 0.05 pixels, versus 1/60
  on DROID. A minimum across five native steps is fragile here.
- **Cabinet at 50 Hz.** Grid plus restart found 8/10 lifts. It lost nine
  outlet tracks and flagged the other one, giving 0/10 successful pairs.
  Eight losses came after the estimated lift. The fixed control had no
  alarms but also passed zero pairs. An abstention on a negative creates
  no F1 penalty. Always inspect losses alongside F1.

In post-hoc checks, resampling tracks to 15 Hz recovered only one Shrimp
onset. Requiring motion across two adjacent 80 ms intervals recovered
two. Sampling rate alone does not explain the gap. The earlier Cabinet
0–9 pilot gave 0.737 F1 for grid plus restart, with seven lost negatives.

## Can a small temporal model help?

Use only surviving grid-corrected tracks. One of seven development onsets
was lost, leaving six onsets and ten negatives for training. Interpolate
positions to 15 Hz. For each possible onset, stack five ordered samples of
gripper speed, object speed, relative speed and aligned motion. All models
see the same 20 features. They see neither absolute clip time nor object
names. The attention layers can compare windows across a clip. Time order
is encoded locally in each window.

Train for 100 full-batch AdamW steps per seed on CPU. Use a distribution
over 36 time steps plus no event, with a one-sample Gaussian around each
estimated onset. Calibrate the probability of any event on development,
then choose the most probable frame. These are offline single-onset models.
The table gives median F1 and range across seeds 0–4. Ranges measure
initialization variation only.

| Model | Parameters | Dev median | DROID | Shrimp | Cabinet |
|---|---:|---:|---:|---:|---:|
| Linear | 21 | 0.615 | 0.571 (0.500–0.571) | 0.500 (all) | 0.600 (all) |
| Two hidden layers | 625 | 0.923 | 0.571 (0.476–0.667) | 0.875 (0.667–0.933) | 0.333 (0.118–0.421) |
| Two attention layers, two heads | 4,801 | 0.923 | 0.267 (0.143–0.375) | 0.364 (0–0.545) | 0.250 (0–0.500) |

The linear model passed a median 5/5 DROID pairs, 4/8 Shrimp pairs and
1/10 Cabinet pairs. All learned models inherit the same tracking losses.
Keep the linear model as a comparison. Before expanding the network,
test whether a decision supported by both tracks can survive later
occlusion. Obtain independent labels and add new scenes, stationary
neighbors and clips with no lift before drawing conclusions about transfer.

## Reproduce locally

Use the [pinned transport inputs](transport.md#rebuild-and-review) and the
Cabinet snapshot in the local Hugging Face cache. PyTorch is optional for
the last command. Use separate output directories.

```bash
R=.cache/transport-v1
D=.cache/transport-followup
python -m bench.segmentation.transport "$D/cabinet" --cabinet
python -m bench.segmentation.transport "$D/cabinet" --cabinet --review
python -m bench.segmentation.transport_ablation "$R" "$D/results.json" --cabinet "$D/cabinet"
python -m bench.segmentation.transport_probe "$D/results.json" "$D/models"
```

Open `cabinet/review.html` for blinded annotation. The comparison JSON
uses clip-relative frames for estimates and proposals. Add `start` for
episode-local coordinates. The probe writes all 15 state dictionaries
and `probe.json` with each seed's thresholds, scores and predictions.
Keep media, predictions and weights local.
