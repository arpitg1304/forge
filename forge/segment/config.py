"""Configuration for episode segmentation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SegmentConfig:
    """Configuration for PELT or event-based episode segmentation.

    Attributes:
        method: pelt, motion, gripper, hybrid or video.
        camera: Explicit camera name for video-only detection.
        video_feature: Pairwise change metric or image encoder.
        video_hz: Target video sampling frequency.
        video_rule: Local change peaks or sustained activity transitions.
        video_threshold: Minimum score in feature units, or a feature-specific default.
        gripper_dims: Explicit position columns. Motion excludes these dimensions.
        gripper_polarity: One open-high or open-low per column, or empty for raw direction.
        gripper_delta: Minimum sustained excursion in raw position units.
        motion_threshold: RMS speed threshold in raw position units per second.
        motion_window: Approximate centered speed measurement span in seconds.
        debounce: Minimum observation time for a transition, in seconds.
        signal: Which proprioception signal to segment on.
            Supported: "observation.state", "qpos", "joint_positions",
            "joint_velocities", "action".
        penalty: PELT penalty method. "bic", "aic", or a numeric string.
        cost_model: Cost function for PELT (passed to ruptures.Pelt model=).
            Common: "rbf", "l2", "l1", "normal", "ar".
        min_segment_length: Minimum segment length in frames (ruptures min_size).
        min_duration: Optional minimum seconds, replacing the frame limit.
        normalize: Whether to z-score normalize per dimension before detection.
        min_frames: Below this many frames, keep the episode as one interval.
    """

    signal: str = "observation.state"
    penalty: str = "bic"
    cost_model: str = "l2"
    min_segment_length: int = 10
    normalize: bool = True
    min_frames: int = 5
    label_phases: bool = False
    min_duration: float | None = None
    method: str = "pelt"
    gripper_dims: tuple[int, ...] = ()
    gripper_polarity: tuple[str, ...] = ()
    gripper_delta: float = 0.15
    motion_threshold: float = 0.1
    debounce: float = 0.1
    motion_window: float = 0.0
    camera: str | None = None
    video_feature: str = "difference"
    video_hz: float = 5.0
    video_rule: str = "peaks"
    video_threshold: float | None = None
