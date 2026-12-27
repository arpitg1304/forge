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
