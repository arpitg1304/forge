"""Episode segmentation via PELT, motion, gripper or visual events.

Detects observable transitions in numeric signals or a camera stream.
Intervals keep their original episode frame coordinates.

Usage::

    from forge.segment import SegmentAnalyzer

    analyzer = SegmentAnalyzer(penalty="bic", cost_model="rbf")
    report = analyzer.segment_dataset("./bridge_v2")
    report.to_json("segments.json")
"""

from forge.segment.analyzer import SegmentAnalyzer
from forge.segment.config import SegmentConfig
from forge.segment.labeler import PhaseLabeler
from forge.segment.models import EpisodeSegmentation, SegmentationReport, SegmentEvent

__all__ = [
    "SegmentAnalyzer",
    "SegmentConfig",
    "SegmentEvent",
    "EpisodeSegmentation",
    "PhaseLabeler",
    "SegmentationReport",
]
