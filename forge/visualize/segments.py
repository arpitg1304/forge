"""Shared viewer overlay for the default labeled segmentation."""

import logging

from forge.core.exceptions import MissingDependencyError
from forge.core.models import Episode
from forge.segment import SegmentAnalyzer
from forge.segment.plot import PHASE_COLORS

logger = logging.getLogger(__name__)


def segment_overlay(episode: Episode) -> list[dict] | None:
    """Keep the video available even if segmentation cannot run."""
    try:
        result = SegmentAnalyzer(label_phases=True).segment_episode(episode)
    except MissingDependencyError as exc:
        logger.warning("%s", exc)
        return None
    if result.error:
        logger.warning("Skipping segmentation of %s: %s", episode.episode_id, result.error)
        return None
    return [
        {
            "start": seg.start,
            "end": seg.end,
            "label": seg.label,
            "color": PHASE_COLORS.get(seg.label, "#bdbdbd"),
            "duration_frames": seg.duration_frames,
        }
        for seg in result.segments
    ]
