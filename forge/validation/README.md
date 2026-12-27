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
