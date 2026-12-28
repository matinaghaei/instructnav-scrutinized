"""Utilities for persisting ObjectNav goal categories by episode."""

from pathlib import Path
from typing import Dict, Mapping, Tuple, Union


EpisodeKey = Tuple[str, str]
GOAL_OBJECTS_FILENAME = "goal_objects.txt"
HEADER = "scene_id\tepisode_id\tobject_category\n"


def short_scene_id(scene_id: str) -> str:
    """Return the scene filename used in evaluation logs."""
    return str(scene_id).replace("\\", "/").rsplit("/", 1)[-1]


def load_goal_objects(path: Union[str, Path]) -> Dict[EpisodeKey, str]:
    """Load a tab-separated goal-object file.

    Duplicate keys with conflicting categories are rejected because silently
    choosing one would corrupt a per-goal comparison.
    """
    path = Path(path)
    goals: Dict[EpisodeKey, str] = {}
    if not path.exists():
        return goals

    with path.open(encoding="utf-8") as goal_file:
        for line_number, line in enumerate(goal_file, start=1):
            line = line.rstrip("\n")
            if not line or line == HEADER.rstrip("\n"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(
                    f"{path}:{line_number}: expected three tab-separated fields"
                )
            scene_id, episode_id, category = parts
            key = (short_scene_id(scene_id), episode_id)
            previous = goals.get(key)
            if previous is not None and previous != category:
                raise ValueError(
                    f"{path}:{line_number}: conflicting goals for {key}: "
                    f"{previous!r} and {category!r}"
                )
            goals[key] = category
    return goals


def save_goal_objects(
    path: Union[str, Path], goals: Mapping[EpisodeKey, str]
) -> None:
    """Write a complete, deterministically ordered goal-object file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as goal_file:
        goal_file.write(HEADER)
        for (scene_id, episode_id), category in sorted(
            goals.items(), key=lambda item: (item[0][0], item[0][1])
        ):
            values = (short_scene_id(scene_id), str(episode_id), str(category))
            if any("\t" in value or "\n" in value for value in values):
                raise ValueError("goal metadata fields cannot contain tabs or newlines")
            goal_file.write("\t".join(values) + "\n")


def add_goal_object(
    path: Union[str, Path],
    goals: Dict[EpisodeKey, str],
    scene_id: str,
    episode_id: str,
    category: str,
) -> None:
    """Add one episode and persist immediately, making interrupted runs usable."""
    key = (short_scene_id(scene_id), str(episode_id))
    category = str(category)
    previous = goals.get(key)
    if previous is not None:
        if previous != category:
            raise ValueError(
                f"conflicting goals for {key}: {previous!r} and {category!r}"
            )
        return
    values = (key[0], key[1], category)
    if any("\t" in value or "\n" in value for value in values):
        raise ValueError("goal metadata fields cannot contain tabs or newlines")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8") as goal_file:
        if needs_header:
            goal_file.write(HEADER)
        goal_file.write("\t".join(values) + "\n")
    goals[key] = category
