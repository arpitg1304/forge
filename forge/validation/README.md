# Validate numeric recordings

Use `forge validate` to check stored samples before training or conversion.
It reads local LeRobot v2/v3 directories with the `lerobot` extra and ALOHA
HDF5 files or flat directories with the `hdf5` extra. It never reads video.

```bash
forge validate ./dataset --json
forge validate ./episode_0.hdf5 --spec robot.json --json
```

For an example two-channel arm and gripper, `robot.json` could contain

```json
{
  "fps": 50,
  "position_limits": [[-3.14, 3.14], [0, 0.08]],
  "max_speed": [2.5, 0.2],
  "max_effort": [15, 20]
}
```

Every key is optional. Supply bounds from a trusted reference in **stored
channel order and units**. Position intervals are inclusive. Speed and effort
are absolute maxima. Speeds use position units per second. The validator
checks recorded velocities when available and otherwise differences measured
positions over valid time intervals. It accounts for floating-point rounding
at a boundary. Without timestamps, speed derivation needs declared FPS.
Missing signals needed by a requested limit fail validation. Use the optional
`robot_type` and ordered `state_names` keys when the source carries those
identifiers. ALOHA files support the `robot_type` attribute only.

For an existing Python pipeline, pass one episode with `(frames, channels)`
signals and a one-dimensional timestamp array in seconds.

```python
import json
from pathlib import Path
from forge.validation import validate_arrays

result = validate_arrays(
    states=qpos, actions=commands, timestamps=times,
    velocities=qvel, efforts=effort,  # omit unavailable optional signals
    spec=json.loads(Path("robot.json").read_text()),
)
if not result["valid"]:
    print(result["errors"], result["examples"])
```

Array validation has no access to file metadata. Use `validate(path, spec)`
for identity checks, file readability, and LeRobot episode manifests, totals,
per-episode lengths, declared dimensions and stored frame order. LeRobot
uses `observation.state`, `action`, `observation.velocity` and
`observation.effort`. ALOHA uses `action` and root or `observations/`
arrays named `qpos`, `qvel`, `effort`, and `timestamps` or `timestamp`.

Both paths check nonfinite samples, repeated or reversed times and gaps
over 1.5 typical sample periods. The fixed-rate check uses the elapsed time
of at least three valid intervals, allowing 1% relative error plus a quarter
period of endpoint jitter over the interval count. A uniformly slow clock
can therefore trigger a rate mismatch without generating a gap at every row.

## Semantic integrity

Use these optional checks when the robot schema identifies corresponding
channels. Equal vector lengths or matching names alone cannot establish the
meaning of a command. For example, these settings describe two independent
position sensors in radians, with commands in reverse order and velocities
in state order.

```json
{
  "tracking_pairs": [[1, 0], [0, 1]],
  "independent_state": true,
  "max_position_bias": 0.25,
  "velocity_pairs": [[0, 0], [1, 1]]
}
```

All pairs use **zero-based [source column, state column]** indices. Each
side must be unique within its list. Missing signals and out-of-range columns
fail the requested check. Omit any field whose assumptions the data cannot
support. The same specification works with `--spec`, `validate` and
`validate_arrays`.

| Setting | What it enables |
|---|---|
| `tracking_pairs` | Compare absolute position **commands** against measured positions in the same units and coordinate convention. Omit delta, velocity, torque and differently scaled gripper commands. |
| `independent_state` | Make exact command copies a fault when independent measurements are required. Otherwise copies are notes. |
| `max_position_bias` | Flag persistent position offsets larger than this positive tolerance in native units. Choose a tolerance that accounts for normal tracking error. |
| `velocity_pairs` | Compare stored **velocities** with changes in unwrapped measured position. Velocity must be in the corresponding position unit per second. Requires timestamps or FPS. |

**Position checks.** `command_copy` requires an exact full-channel match
at lag zero or one frame and at least eight distinct commands. An offset
match reports `lag_frames: 1` when state follows the previous command.
A strong fit after sign reversal or degree/radian scaling produces
`reversed_position` or `position_unit_mismatch`. `swapped_positions`
requires a reciprocal match that reduces each channel's RMS error at
least fivefold. `position_bias` requires a steady residual during motion.
Swaps and bias are checked over the whole episode, its halves and its
outer quarters, using windows of at least 16 frames. The reported
`frame` and `count` describe the evidence window. A late change or a pair
of idle joints may provide too little evidence to identify a swap.

**Velocity checks.** Forge integrates velocity over short intervals and
compares the resulting displacement with measured motion. Gaps break the
comparison. `zero_velocity` requires movement above the estimated encoder
noise. A reversed sign, a known scale factor (degrees/radians or 1000× in
either direction), or a consistently different gain yields
`reversed_velocity`, `velocity_unit_mismatch`, or `velocity_mismatch`.
Fewer than six usable intervals produces a `velocity_insufficient_samples`
note. A disagreement identifies a conflicting pair of signals. Confirm
which one is wrong against the robot's calibration.

**Unit declarations.** To require specific labels, add for example
`"units": {"state": ["rad", "m"], "effort": "N*m"}`. A single label
applies to all channels of that field. Forge checks the `units` or `unit`
attribute on each requested LeRobot feature or HDF5 dataset. For arrays,
pass the recording's own labels separately as `declared_units`. Labels
are case-sensitive after trimming whitespace. Missing declarations fail
this explicit check. Forge does not convert units. Without an independent
reference, consistent mislabelling across all signals or an unknown effort
scale can go undetected.

## Sensor continuity

Forge checks state samples in storage order. These checks use channel-specific
changes and exact repeated values. Their thresholds are heuristics. The
following patterns fail validation.

| Code | Evidence |
|---|---|
| `zero_dropout` | An isolated zero between two similar nonzero readings with unusually large jumps on both sides |
| `zero_tail` | An abrupt drop to zero that persists through the end |
| `state_freeze` | An exact hold followed by a discontinuous recovery relative to nearby motion |
| `replayed_state` | Two disjoint, exactly matching moving windows with a discontinuous splice |

For continuity checks, Forge needs at least 12 samples, finite state, and
an uninterrupted timebase when available. Each channel needs at least 10
nonzero steps to establish its baseline. A hold requires at least four
repeated intervals and a quarter second, or five intervals without a timebase.
A synchronized pause needs stronger evidence on recovery than a single
stalled channel. Apparent wraps across ±π or ±180° are exempt from the
freeze check. Explicit speed limits still apply to raw differences.
Replay detection reports the first match, with at least eight samples and
six distinct states in the matching window, its `source_frame` and `count`.
Smooth cycles and simple toggles are excluded.

An all-zero state (`zero_recording`), a channel constant throughout a dataset
(`constant_channel`), or a formerly active channel that stops updating while
others move (`constant_tail`) is informational. A naturally idle axis may
look the same as a failed sensor. Slow drift and repeated segments with
added noise can escape these checks.

Across episodes Forge compares state and action values in order, excluding
timestamps and media. Exact repeats of moving trajectories produce a
`duplicate_trajectory` note with the original episode ID. Deterministic
rollouts may legitimately repeat. If every episode must be unique, set
`"require_unique_episodes": true` in the dataset specification. This includes
short and stationary trajectories and treats duplicates as faults. This
option requires state data and a dataset-level call.

## Reading the result

For Python use `validate(path, spec)` or `validate_arrays(...)` directly.
For CLI JSON read the result under `data`, including on exit 1.
The `finding_levels` map marks every emitted code as **`fault`** or
**`note`**. Only faults fail validation. `errors` and `examples` contain
faults. `info` and `info_examples` contain notes that never affect `valid`.
Use the counts for a complete list of codes, since examples are bounded.
For example, a file with a limit violation and an idle channel might yield
`{"position_limit": "fault", "constant_channel": "note"}` in `finding_levels`.
Use `valid` for the overall verdict. Quality scores, command saturation and
tracking candidates are independent of it.

In CLI JSON, `data.errors` counts findings grouped by check, source or episode
and field. `data.examples` keeps up to five examples per code. Sample-level
examples include the first zero-based frame and channel and the number of
affected values. `coverage` counts episodes checked per signal or limit.
Exit 0 means applicable checks passed, 1 means validation or reading failed,
and 2 indicates a usage or specification error.

A pass covers only the available signals and supplied constraints. Forge
cannot infer joint units, calibration or wiring from vector width. A command
held during contact, an inactive joint and a position exactly on its bound
can all be legitimate. Use [quality](../quality/README.md) to review motion
and [lint](../lint/README.md) to check metadata conventions.
