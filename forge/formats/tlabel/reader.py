"""TLabel format reader for Forge.

Reads .tlabel JSON files containing tactile sensor annotations.
TLabel Schema V2 defines 14 semantic dimensions for tactile data
(contact, force, slip, vibration, texture, etc.).

See: https://github.com/liesliy/tlabel
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from forge.core.exceptions import (
    EpisodeNotFoundError,
    InspectionError,
)
from forge.core.models import (
    DatasetInfo,
    Dtype,
    Episode,
    FieldSchema,
    Frame,
)
from forge.formats.registry import FormatRegistry


def _load_tlabel(path: Path) -> dict[str, Any]:
    """Validate the JSON container before inspecting or iterating it."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise InspectionError(path, str(exc)) from exc
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise InspectionError(path, "Expected a frames array")
    for field in ("episode", "sensor", "capabilities"):
        if not isinstance(data.get(field, {}), dict):
            raise InspectionError(path, f"Expected an object for {field}")
    for frame in data["frames"]:
        if not isinstance(frame, dict) or not isinstance(frame.get("schema_v2", {}), dict):
            raise InspectionError(path, "Expected a frame with an object for schema_v2")
        if frame.get("timestamp_s") is not None and not isinstance(
            frame["timestamp_s"], (float, int)
        ):
            raise InspectionError(path, "Expected numeric timestamps")
    return data


def _frame_to_forge(tlabel_frame: dict[str, Any]) -> Frame:
    """Convert a single TLabel frame dict to a Forge Frame."""
    schema_v2 = tlabel_frame.get("schema_v2", {})

    return Frame(
        index=tlabel_frame.get("frame_idx", 0),
        timestamp=tlabel_frame.get("timestamp_s"),
        is_first=tlabel_frame.get("is_first", False),
        is_last=tlabel_frame.get("is_last", False),
        extras={
            "tlabel.schema_v2": schema_v2,
            "tlabel.confidence": tlabel_frame.get("confidence"),
            "tlabel.manipulation_phase": tlabel_frame.get("manipulation_phase"),
        },
    )


@FormatRegistry.register_reader("tlabel")
class TLabelReader:
    """Reader for .tlabel tactile annotation files.

    TLabel files contain per-frame tactile sensor annotations with a
    14-dimensional semantic schema (Schema V2). Each frame maps to a
    Forge Frame with tactile data stored in Frame.extras.
    """

    @property
    def format_name(self) -> str:
        return "tlabel"

    @classmethod
    def can_read(cls, path: Path) -> bool:
        """Check if path looks like a .tlabel file or directory containing them."""
        path = Path(path)

        # Single .tlabel file
        if path.is_file() and path.suffix == ".tlabel":
            return True

        # Directory with .tlabel files
        if path.is_dir():
            return any(path.glob("*.tlabel"))

        # JSON file with TLabel structure (some use .json extension)
        if path.is_file() and path.suffix == ".json":
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                return (
                    isinstance(data, dict)
                    and "schema_version" in data
                    and isinstance(data.get("frames"), list)
                    and any(isinstance(f, dict) and "schema_v2" in f for f in data["frames"])
                )
            except (ValueError, OSError):
                return False

        return False

    @classmethod
    def detect_version(cls, path: Path) -> str | None:
        """Detect TLabel schema version."""
        path = Path(path)
        if path.is_file():
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data.get("schema_version_v2", data.get("schema_version"))
            except (ValueError, OSError):
                return None
        return None

    def _files(self, path: Path) -> Iterator[Path]:
        if not path.is_dir():
            yield path
            return
        yield from sorted(path.glob("*.tlabel"))
        for item in sorted(path.glob("*.json")):
            if self.can_read(item):
                yield item

    def inspect(self, path: Path) -> DatasetInfo:
        """Inspect the same set of files that read_episodes will yield."""
        path = Path(path)
        info = DatasetInfo(path=path, format="tlabel", has_timestamps=True)
        languages = 0
        for item in self._files(path):
            data = _load_tlabel(item)
            frames = data["frames"]
            episode = data.get("episode", {})
            fps = self._infer_fps(frames)
            version = data.get("schema_version_v2", data.get("schema_version"))
            sensor = data.get("sensor", {}).get("name")
            if not info.num_episodes:
                info.sample_episode_id = str(episode.get("id", item.stem))
                info.sample_language = episode.get("task")
                info.sample_num_frames = len(frames)
                info.inferred_fps = fps
                info.inferred_robot_type = sensor
                info.format_version = version
            if fps != info.inferred_fps:
                info.inferred_fps = None
            if sensor != info.inferred_robot_type:
                info.inferred_robot_type = None
            if version != info.format_version:
                info.format_version = None
            info.num_episodes += 1
            info.total_frames += len(frames)
            info.has_timestamps &= bool(frames) and all(
                f.get("timestamp_s") is not None for f in frames
            )
            languages += int(episode.get("task") is not None)
            info.has_success_labels |= episode.get("success") is not None
            for dim, enabled in data.get("capabilities", {}).items():
                if enabled:
                    name = f"tlabel.{dim}"
                    info.observation_schema[name] = FieldSchema(
                        name=name,
                        shape=(1,),
                        dtype=Dtype.FLOAT32,
                        description=f"TLabel dimension: {dim}",
                    )
        if not info.num_episodes:
            raise InspectionError(path, "No TLabel files found")
        info.has_language = bool(languages)
        info.language_coverage = languages / info.num_episodes
        return info

    def read_episodes(self, path: Path) -> Iterator[Episode]:
        """Read one episode per annotation file."""
        for item in self._files(Path(path)):
            yield from self._read_single(item)

    def read_episode(self, path: Path, episode_id: str) -> Episode:
        """Read a specific episode by ID."""
        for ep in self.read_episodes(path):
            if ep.episode_id == episode_id:
                return ep
        raise EpisodeNotFoundError(episode_id, str(path))

    def _read_single(self, file_path: Path) -> Iterator[Episode]:
        """Read a single .tlabel file as one Episode."""
        data = _load_tlabel(file_path)
        episode_meta = data.get("episode", {})
        frames_data = data.get("frames", [])

        # Build Episode
        ep_id = str(episode_meta.get("id", file_path.stem))
        episode = Episode(
            episode_id=ep_id,
            metadata={
                "sensor": data.get("sensor", {}),
                "capabilities": data.get("capabilities", {}),
                "schema_version": data.get("schema_version"),
            },
            language_instruction=episode_meta.get("task"),
            success=episode_meta.get("success"),
            fps=self._infer_fps(frames_data),
        )

        # Lazy frame loader
        def _load_frames() -> Iterator[Frame]:
            for fd in frames_data:
                yield _frame_to_forge(fd)

        episode._frame_loader = _load_frames
        yield episode

    @staticmethod
    def _infer_fps(frames_data: list[dict]) -> float | None:
        if len(frames_data) >= 2:
            t0 = frames_data[0].get("timestamp_s")
            t1 = frames_data[1].get("timestamp_s")
            if t0 is None or t1 is None:
                return None
            dt = t1 - t0
            if dt > 0:
                return round(1.0 / dt, 1)
        return None
