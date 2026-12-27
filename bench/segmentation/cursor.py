"""Compare video review cursors without changing any detector output."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np

from .metrics import bootstrap, score, summarize
from .recorded import recordings
from .tune import detector


def midpoint(values, times, event, limit):
    sign = 1 if event.kind == "gripper_opening" else -1
    offset = sign * (values - event.baseline)
    smooth = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(offset, 1, mode="edge"), 3), axis=1
    )
    end = min(limit, int(np.searchsorted(times, times[event.frame] + 0.4 + 1e-6, side="right")))
    peak = float(smooth[event.frame : end].max())
    hits = np.flatnonzero(offset[event.baseline_frame : end] >= 0.5 * peak)
    if not len(hits) or peak <= 0:
        return event.frame
    return event.baseline_frame + int(hits[0])


def probe(ref, x, t):
    result = detector(method="gripper", dims=(6, 13)).segment_episode_arrays(
        "probe", x, timestamps=t
    )
    if result.error:
        raise ValueError(result.error)
    truth = []
    methods = {k: [] for k in ("crossing", "plus80", "plus160", "middle", "cursor")}
    for channel, labels in zip((6, 13), ref, strict=True):
        for j, sec in enumerate(labels):
            if 0.4 <= sec < 11.6:
                truth.append((sec, ("gripper_opening", "gripper_closing")[j % 2], channel))
        events = [e for e in result.events if e.channels == [channel]]
        for i, e in enumerate(events):
            if not 0.4 - 1e-6 <= e.time_seconds < 11.6 - 1e-6:
                continue
            limit = events[i + 1].frame if i + 1 < len(events) else len(t)
            mid = t[midpoint(x[:, channel], t, e, limit)]
            for k, sec in zip(
                methods,
                [e.time_seconds, e.time_seconds + 0.08, e.time_seconds + 0.16, mid, mid + 0.08],
                strict=True,
            ):
                methods[k].append((float(sec), e.kind, channel))
    return dict(truth=truth, methods=methods)


def compare(rows):
    report = {}
    for tol in (0.1, 0.25, 0.5):
        table = {}
        counts = {}
        for key in rows[0]["methods"]:
            counts[key] = []
            errors = []
            for row in rows:
                c, err = score(row["truth"], row["methods"][key], tol)
                counts[key].append(c)
                errors.extend(err)
            table[key] = dict(
                **summarize(counts[key], errors),
                median_signed_ms=float(np.median(errors) * 1000) if errors else None,
                ci=bootstrap(counts[key]),
                delta_ci=bootstrap(counts[key], counts["crossing"]),
            )
        table["cursor"]["vs160_ci"] = bootstrap(counts["cursor"], counts["plus160"])
        report[str(tol)] = table
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    args = parser.parse_args()
    refs = json.loads(Path(__file__).with_name("followup.json").read_text())
    rows = [
        dict(id=i, **probe(refs[str(i)], x[: 12 * fps], t[: 12 * fps]))
        for i, x, t, fps in islice(recordings(args.hub, "aloha_mobile_cabinet"), 30, 40)
    ]
    if len(rows) != 10:
        raise ValueError("Incomplete follow-up")
    args.out.write_text(
        json.dumps(dict(rows=rows, results=compare(rows)), indent=2, allow_nan=False) + "\n"
    )
