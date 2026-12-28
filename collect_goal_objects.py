#!/usr/bin/env python3
"""Collect episode goal categories without running an ObjectNav agent."""

import argparse
import gzip
import json
import os
from functools import partial
from pathlib import Path
from typing import Dict, Optional

from goal_objects import (
    add_goal_object,
    load_goal_objects,
    save_goal_objects,
    short_scene_id,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read scene and goal metadata from Habitat episodes and save it "
            "for compare_logs.py."
        )
    )
    parser.add_argument(
        "--dataset",
        default="hm3dv1",
        choices=["hm3dv1", "hm3dv2", "hssd", "mp3d"],
    )
    parser.add_argument("--split", default="val")
    parser.add_argument("--eval-episodes", type=int, default=-1)
    parser.add_argument("--episodes-per-scene", type=int, default=-1)
    parser.add_argument(
        "--source",
        choices=["environment", "dataset"],
        default="environment",
        help=(
            "Read env.current_episode (default), or read the compressed Habitat "
            "dataset files without requiring Habitat to be installed."
        ),
    )
    parser.add_argument(
        "--output",
        help=(
            "Output text file. By default, use "
            "logs/<dataset>_<split>_<episode-count>/goal_objects.txt."
        ),
    )
    return parser.parse_args()


def collect_from_environment(
    args: argparse.Namespace, output: Optional[Path]
) -> Path:
    import habitat
    from habitat.core.registry import registry
    from habitat.datasets import make_dataset

    from config_utils import hm3d_config, hssd_config, mp3d_config
    from constants import HABITAT_DIR
    from per_scene_dataset import PerSceneDataset

    registry.register_dataset(PerSceneDataset, name="PerSceneDataset")
    os.environ.setdefault("MAGNUM_LOG", "quiet")
    os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
    config_factory = {
        "hm3dv1": partial(hm3d_config, version="v1"),
        "hm3dv2": partial(hm3d_config, version="v2"),
        "hssd": hssd_config,
        "mp3d": mp3d_config,
    }[args.dataset]
    config = config_factory(
        stage=args.split,
        episodes=args.eval_episodes,
        episodes_per_scene=args.episodes_per_scene,
    )
    dataset = make_dataset(
        id_dataset=config.habitat.dataset.type,
        config=config.habitat.dataset,
    )
    if args.dataset == "mp3d":
        for episode in dataset.episodes:
            episode.scene_dataset_config = config.habitat.simulator.scene_dataset
    else:
        for episode in dataset.episodes:
            episode.scene_dataset_config = os.path.join(
                HABITAT_DIR, episode.scene_dataset_config
            )

    env = habitat.Env(config=config, dataset=dataset)
    num_episodes = len(env.episode_iterator.episodes)
    output = output or Path(
        "logs", f"{args.dataset}_{args.split}_{num_episodes}", "goal_objects.txt"
    )
    goals = load_goal_objects(output)
    try:
        for _ in range(num_episodes):
            env.reset()
            episode = env.current_episode
            add_goal_object(
                output,
                goals,
                short_scene_id(episode.scene_id),
                str(episode.episode_id),
                str(episode.object_category),
            )
    finally:
        env.close()

    return output


def collect_from_dataset(args: argparse.Namespace, output: Optional[Path]) -> Path:
    if args.dataset not in {"hm3dv1", "hm3dv2", "mp3d"}:
        raise ValueError("--source dataset currently supports HM3D and MP3D")

    # Match the paths configured in config_utils.py, without importing Habitat.
    habitat_dir = Path(__file__).resolve().parent.parent / "habitat-lab"
    dataset_name = "hm3d" if args.dataset.startswith("hm3d") else "mp3d"
    version = "v2" if args.dataset == "hm3dv2" else "v1"
    content_dir = (
        habitat_dir
        / "data/datasets/objectnav"
        / dataset_name
        / version
        / args.split
        / "content"
    )
    files = sorted(content_dir.glob("*.json.gz"))
    if not files:
        raise FileNotFoundError(f"no scene episode files found in {content_dir}")

    collected: Dict[tuple, str] = {}
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as dataset_file:
            episodes = json.load(dataset_file).get("episodes", [])
        if args.episodes_per_scene > 0:
            episodes = episodes[: args.episodes_per_scene]
        # ObjectNavDataset.from_json replaces source IDs with the position in
        # each scene file. This is the episode_id exposed by current_episode
        # and written to this project's logs.
        for episode_id, episode in enumerate(episodes):
            key = (
                short_scene_id(episode["scene_id"]),
                str(episode_id),
            )
            collected[key] = str(episode["object_category"])

    if args.eval_episodes > 0:
        # This mode is intended primarily to create a reusable superset mapping.
        # Limit only when explicitly requested; key-based joins do not depend on order.
        collected = dict(list(collected.items())[: args.eval_episodes])
    output = output or Path(
        "logs",
        f"{args.dataset}_{args.split}_{len(collected)}",
        "goal_objects.txt",
    )
    save_goal_objects(output, collected)
    return output


def main() -> None:
    args = parse_arguments()
    output = Path(args.output) if args.output else None
    try:
        if args.source == "dataset":
            output = collect_from_dataset(args, output)
        else:
            output = collect_from_environment(args, output)
    except (ImportError, OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error
    goals = load_goal_objects(output)
    print(f"Saved {len(goals)} episode goals to {output}")


if __name__ == "__main__":
    main()
