"""Segment episodes using PELT or measured motion and gripper transitions."""

from __future__ import annotations

import dataclasses
import math
from itertools import islice
from pathlib import Path

import numpy as np

from forge.segment.config import SegmentConfig
from forge.segment.models import EpisodeSegmentation, Segment, SegmentationReport

# Signal name → Frame attribute mapping
_SIGNAL_MAP: dict[str, str] = {
    "observation.state": "state",
    "state": "state",
    "qpos": "joint_positions",
    "joint_positions": "joint_positions",
    "joint_velocities": "joint_velocities",
    "action": "action",
}


def _ensure_ruptures():
    """Lazy-import guard for ruptures."""
    try:
        import ruptures  # noqa: F401

        return ruptures
    except ImportError:
        from forge.core.exceptions import MissingDependencyError

        raise MissingDependencyError(
            dependency="ruptures",
            feature="segment",
            install_hint="pip install forge-robotics[segment]",
        )


def _resolve_penalty(penalty_str: str, n_samples: int, n_features: int) -> float:
    """Resolve a penalty string to a numeric value.

    Args:
        penalty_str: "bic", "aic", or a numeric string.
        n_samples: Number of time steps.
        n_features: Signal dimensionality.

    Returns:
        Numeric penalty value.
    """
    lower = penalty_str.strip().lower()
    if lower == "bic":
        return np.log(n_samples) * n_features
    if lower == "aic":
        return 2.0 * n_features
    return float(penalty_str)


class SegmentAnalyzer:
    """Detects changepoints and events in episode proprioception signals.

    Usage::

        analyzer = SegmentAnalyzer(penalty="bic", cost_model="rbf")
        report = analyzer.segment_dataset("./bridge_v2")
    """

    def __init__(self, config: SegmentConfig | None = None, **kwargs) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = SegmentConfig(**kwargs)

        if self.config.signal not in _SIGNAL_MAP:
            raise ValueError(
                f"Unknown signal '{self.config.signal}'. Choose from {', '.join(_SIGNAL_MAP)}."
            )
        cfg = self.config
        from forge.segment.video import validate_video

        self._video_encoder = None
        validate_video(cfg)
        if cfg.method not in {"pelt", "motion", "gripper", "hybrid", "video"}:
            raise ValueError("Choose --method pelt, motion, gripper, hybrid or video.")
        if cfg.method in {"gripper", "hybrid"} and not cfg.gripper_dims:
            raise ValueError("Gripper and hybrid methods require --gripper-dims.")
        if cfg.gripper_dims and cfg.method == "pelt":
            raise ValueError("Use --method gripper, motion or hybrid with --gripper-dims.")
        if len(set(cfg.gripper_dims)) != len(cfg.gripper_dims):
            raise ValueError("Duplicate --gripper-dims.")
        if cfg.gripper_polarity and (
            cfg.method not in {"gripper", "hybrid"}
            or len(cfg.gripper_polarity) != len(cfg.gripper_dims)
            or not set(cfg.gripper_polarity) <= {"open-high", "open-low"}
        ):
            raise ValueError(
                "Supply one open-high or open-low polarity per gripper in gripper or hybrid mode."
            )
        if cfg.method != "pelt" and cfg.signal not in (
            "state",
            "observation.state",
            "qpos",
            "joint_positions",
        ):
            raise ValueError(
                "Event methods require measured positions. Select state or joint_positions."
            )
        if not math.isfinite(cfg.motion_window) or cfg.motion_window < 0:
            raise ValueError("motion_window must be finite and non-negative.")
        if cfg.motion_window and cfg.method not in ("motion", "hybrid"):
            raise ValueError("--motion-window requires motion or hybrid mode.")
        for name in ("motion_threshold", "gripper_delta", "debounce"):
            value = getattr(cfg, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.config.cost_model not in {"l2", "rbf", "l1", "normal", "ar"}:
            raise ValueError("Unknown cost model. Choose l2, rbf, l1, normal or ar.")
        if self.config.min_segment_length < 1 or self.config.min_frames < 1:
            raise ValueError("Frame limits must be positive.")
        duration = self.config.min_duration
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError("Minimum duration must be finite and positive.")
        if self.config.penalty.strip().lower() not in {"bic", "aic"}:
            try:
                penalty = float(self.config.penalty)
            except ValueError as exc:
                raise ValueError("Penalty must be bic, aic or a positive number.") from exc
            if not math.isfinite(penalty) or penalty <= 0:
                raise ValueError("Penalty must be finite and positive.")

    def segment_episode_arrays(
        self,
        episode_id: str,
        signal: np.ndarray,
        signal_name: str = "",
        fps: float | None = None,
        *,
        timestamps: np.ndarray | None = None,
        gripper: np.ndarray | None = None,
    ) -> EpisodeSegmentation:
        """Segment a (frames, channels) array. All intervals are half-open.

        Timestamps describe frame starts in seconds. Estimate the last frame's
        width from the median step, falling back to FPS for a single sample.
        """
        if self.config.method == "video":
            raise ValueError("Video mode requires camera frames. Use segment_episode().")
        signal = np.asarray(signal, dtype=np.float64)
        if signal.ndim != 2 or not signal.shape[1]:
            raise ValueError("Expected a (frames, channels) signal with at least one channel.")
        n, dim = signal.shape
        result = EpisodeSegmentation(
            episode_id=episode_id,
            num_frames=n,
            signal_name=signal_name,
            signal_dim=dim,
        )
        if not n:
            result.error = "Empty episode"
            return result
        if not np.isfinite(signal).all():
            result.error = "Signal contains NaN or infinity"
            return result
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            result.error = "Invalid FPS"
            return result
        result.fps = fps
        edges = None
        if timestamps is not None:
            times = np.asarray(timestamps, dtype=float)
            if times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                result.error = "Timestamps must be complete, finite and strictly increasing"
                return result
            if n > 1:
                edges = np.append(times, times[-1] + np.median(np.diff(times))) - times[0]
        if edges is None and fps is not None:
            edges = np.arange(n + 1) / fps

        minimum = self.config.min_segment_length
        seconds = self.config.min_duration
        if seconds is not None and self.config.method == "pelt":
            if edges is None:
                result.error = "Minimum duration needs timestamps or FPS"
                return result
            # Uniform sampling lets PELT enforce the constraint directly. For
            # jittered clocks use a lower bound, then verify elapsed time below.
            minimum = max(1, math.ceil(seconds / np.max(np.diff(edges)) - 1e-6))

        if self.config.method != "pelt":
            from forge.segment.events import detect_events, event_cuts

            if edges is None:
                result.error = "Event detection needs timestamps or FPS"
                return result
            try:
                result.events = detect_events(signal, edges[:-1], self.config)
            except ValueError as exc:
                result.error = str(exc)
                return result
            cuts = event_cuts(result.events, edges, self.config)
        else:
            if self.config.cost_model == "ar" and dim != 1:
                result.error = "The ar model requires a single signal channel"
                return result
            if self.config.normalize:
                signal = (signal - signal.mean(axis=0)) / (signal.std(axis=0) + 1e-8)

            cuts = []
            if n >= max(self.config.min_frames, 2 * minimum) and np.any(signal != signal[0]):
                algo = _ensure_ruptures().Pelt(
                    model=self.config.cost_model, min_size=minimum, jump=1
                )
                if n >= 2 * algo.min_size:
                    pen = _resolve_penalty(self.config.penalty, n, dim)
                    cuts = algo.fit(signal).predict(pen=pen)[:-1]

        return self._partition(result, cuts, edges, signal, gripper)

    def _partition(self, result, cuts, edges, signal=None, gripper=None):
        n = result.num_frames
        seconds = self.config.min_duration
        boundaries = [0]
        for cut in cuts:
            if self.config.method == "pelt" and seconds is not None and edges is not None:
                elapsed = edges[cut] - edges[boundaries[-1]]
                remaining = edges[-1] - edges[cut]
                if min(elapsed, remaining) + 1e-6 < seconds:
                    continue
            boundaries.append(int(cut))
        boundaries.append(n)
        result.changepoints = boundaries[1:-1]
        for start, end in zip(boundaries, boundaries[1:]):
            duration = float(edges[end] - edges[start]) if edges is not None else None
            result.segments.append(
                Segment(
                    start=start,
                    end=end,
                    duration_frames=end - start,
                    duration_seconds=round(duration, 6) if duration is not None else None,
                )
            )
        result.num_segments = len(result.segments)
        if self.config.label_phases and self.config.method != "pelt":
            labels = {}
            for event in result.events:
                if event.used_as_cut:
                    labels.setdefault(event.frame, []).append(event.kind)
            for segment in result.segments:
                segment.label = "+".join(dict.fromkeys(labels.get(segment.start, ["start"])))
        elif self.config.label_phases:
            from forge.segment.labeler import PhaseLabeler

            if gripper is not None:
                gripper = np.asarray(gripper, dtype=float)
                if gripper.shape != (n,) or not np.isfinite(gripper).all():
                    gripper = None
            PhaseLabeler().label_segments(result.segments, signal, gripper)
        return result

    def _get_video_encoder(self, name):
        from forge.segment.video import load_encoder

        if self._video_encoder is None:
            self._video_encoder = load_encoder(name)
        return self._video_encoder

    def segment_episode(self, episode) -> EpisodeSegmentation:
        """Read one episode without dropping frames or mixing signal sources."""
        if self.config.method == "video":
            from forge.segment.video import segment_camera

            result, cuts, edges = segment_camera(episode, self.config, self._get_video_encoder)
            return result if result.error else self._partition(result, cuts, edges)

        name = self.config.signal
        attr = _SIGNAL_MAP[name]
        values = []
        joints = []
        timestamps = []
        gripper_states = []
        gripper_actions = []
        bad_index = False
        for i, frame in enumerate(episode.frames()):
            bad_index = bad_index or frame.index != i
            values.append(getattr(frame, attr))
            if attr == "state":
                joints.append(frame.joint_positions)
            timestamps.append(frame.timestamp)
            if self.config.label_phases and self.config.method == "pelt":
                gripper_states.append(frame.gripper_state)
                gripper_actions.append(frame.action_gripper)

        def skipped(reason):
            return EpisodeSegmentation(
                episode_id=episode.episode_id,
                signal_name=name,
                num_frames=len(values),
                error=reason,
            )

        if not values:
            return skipped("Empty episode")
        if bad_index:
            return skipped("Frame indices must be consecutive and start at zero")
        if (
            attr == "state"
            and all(v is None for v in values)
            and any(v is not None for v in joints)
        ):
            if self.config.gripper_dims:
                return skipped("Cannot apply explicit state columns to joint_positions fallback")
            name, values = "joint_positions", joints
        for i, value in enumerate(values):
            if value is None:
                return skipped(f"Missing {name} at frame {i}")
        try:
            signal = np.asarray(values, dtype=float)
        except (ValueError, TypeError):
            return skipped(f"Inconsistent or non-numeric {name} samples")
        if signal.ndim == 1:
            signal = signal[:, None]
        if signal.ndim != 2 or not signal.shape[1]:
            return skipped(f"Expected a non-empty vector per frame for {name}")

        gripper = None
        for channel in (gripper_states, gripper_actions):
            if channel and all(v is not None for v in channel) and np.isfinite(channel).all():
                gripper = np.asarray(channel)
                break
        return self.segment_episode_arrays(
            episode.episode_id,
            signal,
            name,
            episode.fps,
            gripper=gripper,
            timestamps=np.asarray(timestamps, dtype=float)
            if any(t is not None for t in timestamps)
            else None,
        )

    def segment_dataset(
        self,
        path: str | Path,
        format: str | None = None,
        sample: int = 0,
        progress_callback=None,
    ) -> SegmentationReport:
        """Segment an entire dataset.

        Args:
            path: Local path or HF URL.
            format: Force format (auto-detect if None).
            sample: Segment only N episodes (0 = all).
            progress_callback: Optional callable(current, total) for progress.

        Returns:
            SegmentationReport with per-episode and aggregate results.
        """
        from forge.formats.registry import FormatRegistry
        from forge.io import is_remote_uri, localize

        if sample < 0:
            raise ValueError("Sample must be non-negative.")
        if is_remote_uri(path):
            # Cloud URI (s3://, gs://) — download to a temp dir.
            resolved = localize(str(path))
        else:
            resolved = Path(path)
            if not resolved.exists():
                from forge.hub.download import download_dataset

                resolved = download_dataset(str(path))

        if format is None:
            format = FormatRegistry.detect_format(resolved)

        reader = FormatRegistry.get_reader(format)
        report = SegmentationReport(
            dataset_path=str(path),
            config=dataclasses.asdict(self.config),
        )

        if self.config.method == "video":
            # Numeric signal and PELT options do not describe the evidence used here.
            report.config = {
                key: value
                for key, value in report.config.items()
                if key.startswith("video_")
                or key
                in {
                    "method",
                    "camera",
                    "debounce",
                    "min_duration",
                    "min_frames",
                    "min_segment_length",
                    "label_phases",
                }
            }
        else:
            report.config = {
                key: value
                for key, value in report.config.items()
                if not key.startswith("video_") and key != "camera"
            }

        episodes = islice(reader.read_episodes(resolved), sample or None)
        for i, episode in enumerate(episodes):
            es = self.segment_episode(episode)
            report.per_episode.append(es)

            if progress_callback:
                progress_callback(i + 1, sample or 0)

        report.num_episodes = len(report.per_episode)
        report.compute_summary()
        return report
