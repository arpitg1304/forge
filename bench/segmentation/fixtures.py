"""Paired trajectories. The reference is analytic, independent of sensor sampling."""

from dataclasses import dataclass

import numpy as np

RATES = (5, 15, 50)
CONDITIONS = ("clean", "noise", "spikes", "jitter", "slow", "bimanual", "stationary")
DEV = range(20)
TEST = range(100, 160)


@dataclass
class Trial:
    x: np.ndarray
    t: np.ndarray
    truth: list[tuple[float, str, int]]


def _reach(t, start, end):
    u = np.clip((t - start) / (end - start), 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def generate(seed: int, hz: int, condition: str) -> Trial:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    geom = np.random.default_rng(seed)
    sensor = np.random.default_rng([seed, hz, 27])
    t = np.arange(8 * hz) / hz
    if condition == "jitter":
        t[1:] += sensor.uniform(-0.20, 0.20, len(t) - 1) / hz
    x = np.zeros((len(t), 8))
    truth = []

    # Two 3-DoF arms, then two independent apertures. Both arms contribute
    # to speed, with variable directions and amplitudes across trials.
    def movement(start, stop):
        direction = geom.normal(size=6)
        direction /= np.sqrt(np.mean(direction**2))
        distance = geom.uniform(0.35, 0.90) * (0.22 if condition == "slow" else 1)
        x[:, :6] += _reach(t, start, stop)[:, None] * direction * distance
        truth.extend([(start, "motion_started", -1), (stop, "pause_started", -1)])

    def jaw(channel, mid, sign):
        half_width = geom.uniform(0.09, 0.21)
        x[:, channel] += sign * 0.55 * _reach(t, mid - half_width, mid + half_width)
        truth.append((mid, "gripper_opening" if sign > 0 else "gripper_closing", channel))

    x[:, 6:] = 0.8
    if condition != "stationary":
        a, b, c, d = np.array([0.85, 2.42, 4.15, 5.95]) + geom.uniform(-0.24, 0.24, 4)
        movement(a, b)
        movement(c, d)
        close, release = b + geom.uniform(0.45, 0.75), d + geom.uniform(0.48, 0.9)
        jaw(6, close, -1)
        jaw(6, release, 1)
        if condition == "bimanual":
            jaw(7, close, -1)
            jaw(7, release + 0.36, 1)
    sigma = {"clean": 0.0, "noise": 0.004, "stationary": 0.004}.get(condition, 0.0005)
    x += sensor.normal(0, sigma, x.shape)
    if condition == "spikes":
        for sec, col in ((0.42, 2), (3.6, 6), (7.48, 4)):
            x[round(sec * hz), col] += 0.65
    return Trial(x, t, sorted(truth))
