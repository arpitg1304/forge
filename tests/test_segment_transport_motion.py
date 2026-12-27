"""Small CPU contracts for the transport study. No robot media required."""

import json

import numpy as np
import pytest

from bench.segmentation.transport import CABINET, validate
from bench.segmentation.transport_ablation import choose, fit
from bench.segmentation.transport_motion import camera, consensus, strengths
from bench.segmentation.transport_probe import tokens, training


def test_cabinet_is_separate_and_paired():
    check = json.loads(CABINET.read_text())
    validate(check)
    assert [c["episode"] for c in check["clips"]] == list(range(10, 20))
    for clip in check["clips"]:
        assert clip["split"] == "cabinet"
        assert {t["label"] for t in clip["targets"]} == {"onset", "none"}
    check["clips"][0]["split"] = "dev"
    with pytest.raises(ValueError, match="split"):
        validate(check)


def test_spatial_votes_resist_a_dense_moving_arm_and_require_spread():
    delta = np.array([[25, 10]] * 30 + [[2, 1]] * 5)
    cells = np.array([0] * 30 + [1, 4, 5, 6, 11])
    np.testing.assert_allclose(consensus(delta, cells, 320), [2, 1])
    assert consensus(delta[-4:], np.arange(4), 320) is None
    assert consensus(np.array([[0, 0]] * 3 + [[4, 4]] * 3), np.arange(6), 320) is None


def test_weak_background_is_explicit_and_does_not_invalidate_foreground():
    pytest.importorskip("cv2")
    from bench.segmentation.transport_motion import observe

    frames = np.zeros((12, 120, 160, 3), dtype=np.uint8)
    frames[:, 50:90, 10:150] = np.random.default_rng(41).integers(
        256, size=(40, 140, 3), dtype=np.uint8
    )
    path, fallback = camera(frames, [0, 40, 160, 100])
    assert fallback == list(range(1, 12))
    assert not np.any(path)
    methods, trace = observe(frames, 15, [10, 50, 80, 90], [80, 50, 150, 90])
    assert methods["top_peak"]["tracks"]["lost"] == 0
    assert trace["foreground"]["lost"] is None
    assert max(methods["grid_first"]["scores"]) == 0


@pytest.mark.parametrize("fps", [15, 50])
def test_first_sustained_ignores_spike_and_precedes_stronger_restart(fps):
    steps = np.zeros(fps * 2)
    steps[2] = 5
    steps[8 : 8 + int(np.ceil(0.1 * fps))] = 1
    steps[-10:] = 4
    cam = np.arange(len(steps) + 1)[:, None] * np.array([2, 1])
    motion = cam + np.cumsum(np.r_[0, steps])[:, None] * np.array([1, 0])
    peak, hold = strengths(dict(background=cam, gripper=motion, pod=motion), fps, 320)
    assert choose(hold, True, 0.5 * fps / 320) == 8
    assert choose(peak, False, 0.5 * fps / 320) > 8
    assert choose(hold, True, 10) is None


def test_threshold_and_training_reject_evaluation():
    for s in ["eval", "transfer", "cabinet"]:
        with pytest.raises(ValueError, match="development"):
            fit([{"split": s}], "grid_first")
        with pytest.raises(ValueError, match="development"):
            training([{"split": s}])


def test_motion_tokens_cancel_camera_and_preserve_physical_speed():
    def example(fps, width):
        t = np.arange(round(2.4 * fps))[:, None] / fps
        bg = t * np.array([100, 5])
        pos = bg + width * t * np.array([0.02, 0.03])
        return dict(
            width=width,
            foreground=dict(lost=None, xy=dict(gripper=pos, pod=pos + 30)),
            background=bg,
        )

    a = example(15, 320)
    values = tokens(a, 15)
    assert values.shape == (36, 20)
    np.testing.assert_allclose(values, tokens(example(50, 640), 50), atol=1e-6)
    row = dict(trace=a, split="dev", label="none", fps=15, frame=None)
    lost = example(15, 320)
    lost["foreground"]["lost"] = 5
    x, y = training([row, dict(row, frame=12, label="onset"), dict(row, trace=lost)])
    assert x.shape == (2, 36, 20)
    assert y.argmax(axis=1).tolist() == [36, 12]
    np.testing.assert_allclose(y.sum(axis=1), 1, atol=1e-6)


def test_first_crossing_calibration_can_choose_a_non_peak():
    rows = [
        dict(
            split="dev",
            label=label,
            frame=frame,
            fps=15,
            features={"grid_first": {"scores": values}},
        )
        for label, frame, values in [
            ("onset", 1, [0, 2, 0, 0, 0, 0, 4]),
            ("none", None, [1, 0, 0, 0, 0, 0, 0]),
        ]
    ]
    assert fit(rows, "grid_first") == 2


def test_probe_models_produce_one_finite_logit_per_time_step():
    torch = pytest.importorskip("torch")
    from bench.segmentation.transport_probe import train

    x = np.zeros((2, 36, 20), dtype=np.float32)
    x[0, 11:13] = 1.0
    y = np.zeros((2, 37), dtype=np.float32)
    y[0, 11] = y[1, -1] = 1.0
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            for kind, params in [("linear", 21), ("mlp", 625), ("attention", 4801)]:
                model = train(x, y, kind, 0)
                assert sum(p.numel() for p in model.parameters()) == params
                with torch.no_grad():
                    logits = model(torch.from_numpy(x))
                    assert logits.shape == (2, 36, 1)
                    assert torch.isfinite(logits).all()
    finally:
        torch.set_num_threads(threads)
