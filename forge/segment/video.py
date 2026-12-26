"""Sample camera observations without consulting actions or measured positions."""

from __future__ import annotations

from itertools import islice

import numpy as np

from forge.quality.video import motion, pixel
from forge.segment.models import SegmentEvent

CLASSICAL = ("difference", "flow", "residual")
ENCODERS = ("dinov2-small", "dinov2-base", "dinov2-large", "siglip-so400m")
SIGLIP_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"


def sample_indices(times, hz):
    """First observation on or after each clock tick, with no repeated frames."""
    if len(times) < 2:
        return np.arange(len(times))
    if hz * times[-1] < 1 - 1e-6:
        return np.array([0])
    step = 1 / hz
    shortest = np.diff(times).min()
    if step <= shortest:
        return np.arange(len(times))
    # Rounded float32 clocks may otherwise shift an exact tick one frame late.
    # Never absorb a real delay larger than 1% of the shortest interval.
    limit = 0.01 * shortest
    # Advance by elapsed time rather than building a potentially huge tick array.
    tick = 0
    chosen = []
    for i, t in enumerate(times):
        adjusted = t + min(limit, max(1e-6, t * 2**-24))
        if adjusted >= tick * step:
            chosen.append(i)
            tick = int(adjusted / step) + 1
    return np.asarray(chosen, dtype=int)


def pixel_change(images, feature):
    """Measure one change score per pair using Forge's quality primitives."""
    values = []
    previous = design = None
    for image in images:
        gray, _ = pixel.prepare(image, 160)
        if feature != "difference":
            gray = motion.to_uint8_gray(gray)
        if previous is not None:
            if previous.shape != gray.shape:
                raise ValueError("Camera resolution changed")
            if feature == "difference":
                value = pixel.frame_mae(previous, gray)
            else:
                flow = motion.dense_flow(previous, gray)
                if feature == "flow":
                    value = motion.flow_magnitude(flow).mean()
                elif feature == "residual":
                    if design is None:
                        design = motion.affine_design(*gray.shape)
                    value = motion.camera_scene_split(flow, design)[0]
                else:
                    raise ValueError("Unknown video feature")
            values.append(value)
        previous = gray
    return np.asarray(values, dtype=float)


def cosine_change(vectors):
    """Cosine distance between adjacent, unit-normalized image embeddings."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Expected a unit vector per camera sample")
    return np.clip(1 - np.sum(vectors[:-1] * vectors[1:], axis=1), 0, 2)


def encoded_change(images, model):
    it = iter(images)
    outputs = []
    while batch := list(islice(it, 16)):
        vectors = model.embed_images(batch)
        if len(vectors) != len(batch):
            raise ValueError("Missing camera embeddings")
        outputs.append(vectors)
    return cosine_change(np.concatenate(outputs))


def video_events(values, indices, times, rule, threshold, debounce):
    """Project pair scores back to source frames, including lookahead for peaks."""
    if len(values) + 1 != len(indices) or not np.isfinite(values).all():
        raise ValueError("Invalid visual change scores")
    events = []

    def emit(kind, frame, confirmed, i):
        events.append(
            SegmentEvent(
                kind=kind,
                frame=int(frame),
                confirmed_frame=int(confirmed),
                time_seconds=float(times[frame]),
                channels=[],
                value=float(values[i]),
                threshold=float(threshold),
            )
        )

    if rule == "peaks":
        for i in range(1, len(values) - 1):
            if values[i] >= threshold and values[i - 1] < values[i] >= values[i + 1]:
                a, b = indices[i : i + 2]
                mid = (times[a] + times[b]) / 2
                frame = a + np.argmin(np.abs(times[a : b + 1] - mid))
                emit("visual_change", frame, indices[i + 2], i)
    elif rule == "transitions":
        active = values >= threshold
        changes = np.flatnonzero(np.diff(active)) + 1
        state = None
        sampled = times[indices]
        for start, end in zip(np.r_[0, changes], np.r_[changes, len(active)], strict=True):
            if sampled[end] - sampled[start] + 1e-6 < debounce:
                continue
            if state is not None and active[start] != state:
                confirmed = max(
                    start + 1, np.searchsorted(sampled, sampled[start] + debounce - 1e-6)
                )
                emit(
                    "visual_motion" if active[start] else "visual_pause",
                    indices[start],
                    indices[confirmed],
                    start,
                )
            state = active[start]
    else:
        raise ValueError("Unknown video rule")
    return events


def observations(refs, indices, camera):
    """Release only images loaded here, preserving pre-existing cached images."""
    shape = None
    for i in indices:
        ref = refs[i]
        cached = ref.is_loaded
        try:
            image = np.asarray(ref.load())
        except Exception as exc:
            raise ValueError(f"Cannot decode {camera} at frame {i}: {exc}") from exc
        finally:
            if not cached:
                ref.clear_cache()
        if (
            image.ndim not in (2, 3)
            or min(image.shape[:2]) == 0
            or (image.ndim == 3 and image.shape[-1] not in (1, 3, 4))
        ):
            raise ValueError(f"Invalid camera shape at frame {i}")
        if image.dtype != np.uint8:
            # The quality conversion also rejects NaNs and unsupported depth maps.
            image = pixel._to_float_image(image).round().astype(np.uint8)
        if shape is not None and image.shape != shape:
            raise ValueError(f"Camera resolution changed at frame {i}")
        shape = image.shape
        # A blank observation can create two large, misleading differences.
        # Use the same black-frame policy as the default quality check.
        if image.min() <= 4:
            gray, _ = pixel.prepare(image, 160)
            low, _ = pixel.clip_fractions(gray, 4, 251)
            if low >= pixel.BLACK_FRACTION:
                raise ValueError(f"Black {camera} sample at frame {i}")
        yield image


def validate_video(config):
    if config.method != "video":
        if (
            config.camera is not None
            or config.video_feature != "difference"
            or config.video_threshold is not None
            or config.video_hz != 5
            or config.video_rule != "peaks"
        ):
            raise ValueError("Camera and video options require --method video")
        return
    if not config.camera or not config.camera.strip():
        raise ValueError("Use --camera to specify a video stream")
    if config.signal != "observation.state" or config.gripper_dims:
        raise ValueError("Do not specify position signals or gripper columns for video")
    if config.video_feature not in CLASSICAL + ENCODERS:
        raise ValueError(f"Choose --video-feature from {', '.join(CLASSICAL + ENCODERS)}")
    if config.video_rule not in ("peaks", "transitions"):
        raise ValueError("Choose peaks or transitions for --video-rule")
    if not np.isfinite(config.video_hz) or config.video_hz <= 0:
        raise ValueError("Video sampling rate must be finite and positive")
    if config.video_threshold is not None and (
        not np.isfinite(config.video_threshold) or config.video_threshold <= 0
    ):
        raise ValueError("Video threshold must be finite and positive")


def load_encoder(feature):
    from forge.embed import get_model
    from forge.embed.base import ModelError

    kwargs = {"revision": SIGLIP_REVISION} if feature == "siglip-so400m" else {}
    try:
        return get_model(feature, **kwargs)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ModelError(f"Could not load {feature}: {exc}") from exc


def segment_camera(episode, config, get_encoder):
    from forge.segment.events import event_cuts
    from forge.segment.models import EpisodeSegmentation

    name = config.video_feature
    refs = []
    timestamps = []
    bad_index = False
    for i, frame in enumerate(episode.frames()):
        bad_index |= frame.index != i
        timestamps.append(frame.timestamp)
        refs.append(frame.images.get(config.camera))
    n = len(refs)
    result = EpisodeSegmentation(
        episode.episode_id, num_frames=n, signal_name=f"video/{config.camera}/{name}", signal_dim=1
    )
    try:
        if not n:
            raise ValueError("Empty episode")
        if bad_index:
            raise ValueError("Frame indices must be consecutive and start at zero")
        if episode.fps is not None and (not np.isfinite(episode.fps) or episode.fps <= 0):
            raise ValueError("Invalid FPS")
        result.fps = episode.fps
        if all(t is None for t in timestamps):
            if not episode.fps:
                raise ValueError("Video segmentation needs timestamps or FPS")
            times = np.arange(n) / episode.fps
        else:
            times = np.asarray(timestamps, dtype=float)
            if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("Timestamps must be complete, finite and strictly increasing")
            times -= times[0]
        if n < 2 or np.max(np.diff(times)) > 3 * np.median(np.diff(times)):
            raise ValueError("Too few frames or a timestamp gap exceeds three median steps")
        indices = sample_indices(times, config.video_hz)
        if len(indices) < (4 if config.video_rule == "peaks" else 3):
            raise ValueError("Too few sampled frames for the video rule")
        for i in indices:
            if refs[i] is None:
                raise ValueError(f"Missing camera {config.camera} at frame {i}")
        images = observations(refs, indices, config.camera)
        encoder = None
        if name in CLASSICAL:
            values = pixel_change(images, name)
        else:
            encoder = get_encoder(name)
            values = encoded_change(images, encoder)
        threshold = config.video_threshold
        if threshold is None:
            threshold = {"difference": 5.0, "flow": 1.0, "residual": 0.5}.get(name, 0.05)
        result.events = video_events(
            values, indices, times, config.video_rule, threshold, config.debounce
        )
        result.video = dict(
            sample_frames=indices.tolist(),
            sample_seconds=times[indices].tolist(),
            pair_scores=values.tolist(),
            threshold=threshold,
            model_id=encoder.model_id if encoder else None,
        )
        edges = np.append(times, times[-1] + np.median(np.diff(times)))
        cuts = event_cuts(result.events, edges, config)
        return result, cuts, edges
    except (ValueError, TypeError) as exc:
        result.error = str(exc)
        return result, [], None
