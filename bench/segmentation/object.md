# Can a box around the object help time a pick?

## Frozen pilot protocol

The event is the first sustained visible departure of the coffee pod with the
image-left gripper. Use the center mark and rim relative to the fixed table.
Look for continued travel together over at least five frame intervals, on the
order of a fifth of a pod diameter (~8 pixels) in total. Backdate to the first
visible movement. Ignore closure, small nudges, tilt alone and withdrawal of the
other arm. Mark ambiguous motion or occlusion unclear. A top view alone cannot
establish grasp success, height or contact force.

[The key](object_key.json) covers the first 20 distinct ALOHA Static Coffee
episodes in the pinned LeRobot snapshot. The high camera is 640 × 480 at
50 Hz. Episode-local frames 110 through 239 inclusive cover approach and, in
some clips, departure. Video index = 1100 × episode + local frame. We chose
one common window after surveying the recordings, then reviewed fixed crops
and consecutive native frames around possible departures before running any
detector. One AI reviewer estimated labels and drew initial boxes, with the
approach already underway. These exploratory estimates need independent
verification. A negative means no clear transport *within this window*.
The demonstrations can succeed later.

- Development episodes 0, 2, 5, 6 and 9 contain two onsets and three negatives.
- The other 15 include five onsets, seven negatives and three unclear clips.
  Retain unclear predictions separately and exclude them from all scores.

## Decision rule fixed before prediction

Use the same decoded frames for all methods. Compare whole-frame VID-01
residual flow, gripper displacement alone and motion shared by both boxes.
Use eight-frame intervals. Score a restart by the increase over the preceding
interval, taking the strongest positive peak per clip at the interval boundary.
Calibrate each threshold over positive peak heights on development clips only.
Maximize event F1, breaking ties by fewer false alarms on negatives, then
higher threshold. A lost required track invalidates the proposal for the clip.
Count a lost positive as a miss. Also show a clock-only sanity check that
always predicts the median development onset. The task is highly scripted.

Match within ±250 ms using the existing one-to-one scorer. Advance only if
two boxes beat both visual controls on held-out F1 with no additional false
alarms on negatives. A pass merits independent replication on varied tasks.
Keep all methods experimental.

## Result · stop at the pilot

Tracking the gripper alone tied tracking both boxes on the primary endpoint.
Both matched all five estimates and stayed quiet on seven negatives. A single
development episode drove the thresholds. Keep the Forge defaults unchanged.

| Method | Precision | Recall | F1 at 250 ms | F1 at 100 ms | Alarms on negatives | Lost clips | CPU ms/clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pod + gripper | 1.000 | 1.000 | 1.000 | 0.800 | 0/7 | 0/12 | 85.4 |
| Gripper only | 1.000 | 1.000 | 1.000 | 0.600 | 0/7 | 0/12 | 75.9 |
| Whole-frame residual flow | 0.667 | 0.800 | 0.727 | 0.364 | 1/7 | — | 253.7 |
| Always predict frame 214.5 | 0.333 | 0.800 | 0.471 | 0.353 | 7/7 | — | — |

The two-box median absolute error was 40 ms versus 60 ms for the gripper.
At 100 ms the difference amounts to one match. The five positive estimates
fall between frames 215 and 229. Even the clock matched four. Bootstrap
intervals of 1–1 for the visual trackers only reflect resampling a tiny set
with zero observed errors. They cannot establish reliability elsewhere.

**Calibration was fragile.** All three visual methods scored 0.500 F1 on
development. Each timed episode 2 late and matched episode 5. In a post-hoc
sensitivity check, omitting episode 5 raised the shared-motion threshold from
4.934 to 12.242 pixels and lost all five test onsets. Gripper-only F1 fell to
0.571 and residual flow to zero. Omitting any other single development episode
left primary scores unchanged. We kept the original five-episode calibration.

### What to inspect in the replay

- **03** shows shared motion at frame 216. Gripper-only peaks six frames later.
- **19** shows the right arm withdrawing at frames 228–236 while the pod stays
  in place. Whole-frame flow fires at 228. Neither localized method fires.
- **16** has an estimated departure at 217. The strongest whole-frame restart
  at 231 is 280 ms late, counting as both an extra and a miss. Gripper and
  shared motion peak at 225 and 228.
- **04, 08 and 15** are unscored. Only residual flow proposes an event on 08.
  The occlusion on 15 illustrates why surviving point tracks cannot prove
  object identity.

The next useful data would be independent labels on off-schedule pickups,
empty gripper withdrawals, drops and failed attempts from other scenes. This
study gives no reason to add a mask model or an automatic segmentation mode.

## Measurement details

OpenCV seeds up to 48 corners per box and on the top quarter of the image
(the stationary coffee machine). Pyramidal Lucas–Kanade follows the original
points. Reject tracks with a forward/backward discrepancy over one pixel.
Fewer than three surviving points in any required region means tracking loss.
Subtract the reference region's median displacement from each box's median
displacement. Shared movement is the shorter displacement times the positive
part of the cosine between directions. The gripper control has no pod input.
The whole-frame control sums VID-01 residual flow over each interval at the
native 50 Hz. All three compare the following 160 ms with the preceding
160 ms and choose one global peak offline. They need the complete clip.

Mean extraction times above cover 12 scored clips of 130 frames on an Apple
silicon Mac with OpenCV 4.13.0. OpenCV reported 18 threads even after a
one-thread request. Seek, decode and RGB conversion averaged a separate
51.8 ms per clip. About 53 seconds elapsed from the initial frame-110 sheet
to writing the final coordinates for all 20 clips, including review and tool
time. This is AI-assisted setup time. Human annotation cost is unknown.
Two runs reproduced all tracks, scores, thresholds and proposals exactly.

## Reproduce locally

Use an editable checkout with the video extra, NumPy and Pillow. The runner
verifies the SHA-256 of the pinned camera file in the local Hugging Face cache.
Both commands accept `--hub /path/to/hub`. They never fetch data.

```bash
R=.cache/segmentation-coffee
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m bench.segmentation.object_pilot "$R"
python -m bench.segmentation.object_review "$R/results.json" "$R/review.html"
```

`results.json` contains the calibration sweep, held-out metrics, sensitivity
check, times, peaks and predictions. Predictions use episode frames. Array
indices, raw peaks and track loss indices start at frame 110. The standalone
review includes all 15 evaluation clips and draws the two-box traces for
context regardless of the method selected. Keep the generated media local.
