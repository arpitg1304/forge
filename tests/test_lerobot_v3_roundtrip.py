"""Round-trip tests: LeRobotV3Writer output read back with LeRobotV3Reader."""

from pathlib import Path

import numpy as np
import pytest

from forge.core.models import Episode, Frame, LazyImage
from forge.formats.lerobot_v3.reader import LeRobotV3Reader
from forge.formats.lerobot_v3.writer import LeRobotV3Writer, LeRobotV3WriterConfig


def _check_dependencies_available() -> bool:
    """Check if all required dependencies are available."""
    try:
        import av  # noqa: F401
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def _make_episode(episode_idx: int, num_frames: int, task: str) -> Episode:
    def make_image_loader(index: int):
        def loader():
            img = np.full((32, 32, 3), (index * 10) % 256, dtype=np.uint8)
            return img

        return loader

    frames = [
        Frame(
            index=i,
            timestamp=i / 30.0,
            images={
                "camera0": LazyImage(
                    loader=make_image_loader(i), height=32, width=32, channels=3
                )
            },
            state=np.full(3, episode_idx, dtype=np.float32),
            action=np.full(3, episode_idx + 0.5, dtype=np.float32),
        )
        for i in range(num_frames)
    ]
    return Episode(
        episode_id=f"ep_{episode_idx:03d}",
        metadata={"num_frames": num_frames},
        language_instruction=task,
        robot_type="test_robot",
        cameras=["camera0"],
        state_dim=3,
        action_dim=3,
        fps=30.0,
        _frames_cache=frames,
    )


class TestLeRobotV3RoundTrip:
    """Writer output must read back losslessly through the reader."""

    @pytest.mark.skipif(
        not _check_dependencies_available(),
        reason="PyAV or PyArrow not installed",
    )
    def test_language_instruction_survives_round_trip(self, tmp_path: Path):
        """read_episodes restores tasks from v3.0 parquet metadata.

        v3.0 datasets store tasks in meta/tasks.parquet and per-episode
        metadata in meta/episodes/*.parquet (not the v2 jsonl files), so a
        reader that only checks the jsonl paths yields every episode with
        language_instruction=None and round-trips lose the language labels.
        """
        output_dir = tmp_path / "dataset"
        episodes = [
            _make_episode(0, 3, "pick up the red cube"),
            _make_episode(1, 4, "place the cube in the bin"),
        ]
        writer = LeRobotV3Writer(
            LeRobotV3WriterConfig(fps=30.0, robot_type="test_robot")
        )
        writer.write_dataset(iter(episodes), output_dir)

        read_back = list(LeRobotV3Reader().read_episodes(output_dir))

        assert len(read_back) == 2
        assert read_back[0].language_instruction == "pick up the red cube"
        assert read_back[1].language_instruction == "place the cube in the bin"
        assert len(list(read_back[0].frames())) == 3
        assert len(list(read_back[1].frames())) == 4

    @pytest.mark.skipif(
        not _check_dependencies_available(),
        reason="PyAV or PyArrow not installed",
    )
    def test_video_frames_survive_round_trip(self, tmp_path: Path):
        """read_episodes decodes each episode's pixels from its own chunk.

        Video chunk files restart at frame 0, but frames carry the global
        dataset index — seeking by the absolute index over-seeks every
        episode outside the first chunk and silently returns black frames.
        """
        import numpy as np

        output_dir = tmp_path / "dataset"
        episodes = [
            _make_episode(0, 5, "first"),
            _make_episode(1, 5, "second"),
        ]
        writer = LeRobotV3Writer(
            LeRobotV3WriterConfig(fps=30.0, robot_type="test_robot")
        )
        writer.write_dataset(iter(episodes), output_dir)

        read_back = list(LeRobotV3Reader().read_episodes(output_dir))

        assert len(read_back) == 2
        for episode_index, episode in enumerate(read_back):
            # Frame 3, not 0: _make_episode's gradient paints frame N with
            # value N * 10, so frame 0 is legitimately black.
            frame = list(episode.frames())[3]
            image = frame.images["camera0"]
            mean = float(np.asarray(image.load()).mean())
            assert mean > 1.0, (
                f"episode {episode_index} decoded black frames (mean={mean})"
            )



def test_scalar_outcomes_survive_round_trip(tmp_path):
    import json

    pq = pytest.importorskip("pyarrow.parquet")
    frames = [
        Frame(index=i, reward=i / 2, extras={"next.done": i == 2, "next.success": False})
        for i in range(3)
    ]
    ep = Episode(episode_id="0", language_instruction="push", _frames_cache=frames)
    LeRobotV3Writer().write_dataset(iter([ep]), tmp_path)
    reader = LeRobotV3Reader()
    info = reader.inspect(tmp_path)
    assert info.has_rewards and info.has_success_labels
    keys = ["next.reward", "next.done", "next.success"]
    assert not set(keys).intersection(info.observation_schema)
    restored = list(next(reader.read_episodes(tmp_path)).frames())
    assert [f.reward for f in restored] == [0, 0.5, 1]
    assert [f.is_terminal for f in restored] == [False, False, True]
    assert [f.extras for f in restored] == [f.extras for f in frames]
    table = pq.read_table(next(tmp_path.glob("data/*/*.parquet")), columns=keys)
    assert [str(t) for t in table.schema.types] == ["float", "bool", "bool"]
    stats = json.loads((tmp_path / "meta/stats.json").read_text())
    assert stats["next.reward"]["mean"] == [0.5]
    assert stats["next.success"]["max"] == [0]


@pytest.mark.parametrize("field", ["state", "action"])
def test_reject_dimension_change_before_writing(tmp_path, field):
    pytest.importorskip("pyarrow")
    from forge.core.exceptions import ConversionError

    writer = LeRobotV3Writer()
    writer.begin(tmp_path)
    for size in (2, 3):
        frame = Frame(index=0, **{field: np.ones(size)})
        ep = Episode(episode_id=str(size), language_instruction="push", _frames_cache=[frame])
        if size == 2:
            writer.write_episode(ep, tmp_path)
        else:
            with pytest.raises(ConversionError, match=rf"frame 0: .*{field} has shape"):
                writer.write_episode(ep, tmp_path)
    assert len(list(tmp_path.glob("data/*/*.parquet"))) == 1
