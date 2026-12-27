"""CPU-only temporal probe on frozen motion features. PyTorch is optional."""

import argparse
import json
from pathlib import Path

import numpy as np

from .transport import sha256
from .transport_ablation import compare

RATE = 15
STEPS = 36


def tokens(trace, fps):
    """Past, current and future speeds in image widths/s. No clip coordinates."""
    fg = trace["foreground"]
    if fg["lost"] is not None:
        return None
    bg = np.asarray(trace["background"])
    if len(bg) != round(fps * 2.4):
        raise ValueError("Expected a 2.4 second trace")

    def velocity(name):
        pos = (np.asarray(fg["xy"][name]) - bg) / trace["width"]
        sample = np.stack(
            [np.interp(np.arange(STEPS) / RATE, np.arange(len(bg)) / fps, col) for col in pos.T],
            axis=1,
        )
        return np.diff(sample, axis=0) * RATE

    g, p = velocity("gripper"), velocity("pod")

    def speeds(a):
        return np.linalg.norm(a, axis=1)

    common = np.maximum(0, (g * p).sum(axis=1)) / np.maximum(np.maximum(speeds(g), speeds(p)), 1e-9)
    values = np.stack([speeds(g), speeds(p), speeds(p - g), common], axis=1)
    # Ordered local context encodes time without an absolute onset prior.
    padded = np.pad(np.log1p(30 * values), ((2, 3), (0, 0)), mode="edge")
    return np.hstack([padded[i : i + STEPS] for i in range(5)]).astype(np.float32)


def training(rows):
    if not rows or any(r["split"] != "dev" or r["label"] == "unclear" for r in rows):
        raise ValueError("Expected scored development tracks")
    x, y = [], []
    for r in rows:
        features = tokens(r["trace"], r["fps"])
        if features is None:
            continue
        x.append(features)
        target = np.zeros(STEPS + 1, dtype=np.float32)
        if r["frame"] is None:
            target[-1] = 1
        else:
            f = r["frame"] * RATE / r["fps"]
            target[:-1] = np.exp(-0.5 * (np.arange(STEPS) - f) ** 2)
            target /= target.sum()
        y.append(target)
    if {t[-1] for t in y} != {0, 1}:
        raise ValueError("Need both outcomes on surviving development tracks")
    return np.stack(x), np.stack(y)


def train(x, y, kind, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    d = x.shape[-1]
    if kind == "linear":
        model = nn.Linear(d, 1)
    elif kind == "mlp":
        model = nn.Sequential(
            nn.Linear(d, 16), nn.GELU(), nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 1)
        )
    elif kind == "attention":
        model = nn.Sequential(
            nn.Linear(d, 16),
            *(nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True) for _ in range(2)),
            nn.Linear(16, 1),
        )
    else:
        raise ValueError(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(100):
        logits = model(torch.from_numpy(x)).squeeze(-1) - np.log(STEPS)
        loss = nn.functional.cross_entropy(nn.functional.pad(logits, (0, 1)), torch.from_numpy(y))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def probe(rows, out):
    import torch

    torch.set_num_threads(1)
    dev = [r for r in rows if r["split"] == "dev" and r["label"] != "unclear"]
    x, y = training(dev)
    usable = [(r, t) for r in rows if (t := tokens(r["trace"], r["fps"])) is not None]
    batch = torch.from_numpy(np.stack([t for _, t in usable]))
    runs = {}
    for kind in ["linear", "mlp", "attention"]:
        for seed in range(5):
            name = f"{kind}-{seed}"
            model = train(x, y, kind, seed)
            with torch.no_grad():
                logits = model(batch).squeeze(-1) - np.log(STEPS)
                prob = torch.nn.functional.pad(logits, (0, 1)).softmax(1).numpy()
            for r in rows:
                r["features"][name] = dict(
                    scores=[0.0] * round(r["fps"] * 2.4),
                    tracks=dict(lost=r["trace"]["foreground"]["lost"]),
                )
            for (r, _), p in zip(usable, prob, strict=True):
                at = round(int(np.argmax(p[:-1])) * r["fps"] / RATE)
                r["features"][name]["scores"][at] = float(p[:-1].sum())
            report = compare(rows, [name, "grid_first"], name)
            report["parameters"] = sum(w.numel() for w in model.parameters())
            report["predictions"] = {
                r["id"]: dict(
                    frame=r["features"][name]["peak"], score=max(r["features"][name]["scores"])
                )
                for r in rows
            }
            runs[name] = report
            torch.save(model.state_dict(), out / f"{name}.pt")
            print(
                name,
                report["parameters"],
                *[round(v["metrics"][name]["f1"], 3) for v in report["splits"].values()],
                flush=True,
            )
    return dict(
        torch=str(torch.__version__),
        training_tracks=len(x),
        training_onsets=int(sum(y[:, -1] == 0)),
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = probe(json.loads(args.results.read_text())["targets"], args.out)
    report.update(input_sha256=sha256(args.results), status="exploratory")
    (args.out / "probe.json").write_text(json.dumps(report, allow_nan=False) + "\n")
