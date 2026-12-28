#!/usr/bin/env python3
"""Compare ObjectNav method logs by scene and goal object."""

import argparse
import os
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from goal_objects import GOAL_OBJECTS_FILENAME, load_goal_objects, short_scene_id


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare metrics from ObjectNav logs by scene and/or goal."
    )
    parser.add_argument("log_files", nargs="+", help="Two or more method logs")
    parser.add_argument(
        "-n",
        "--names",
        nargs="+",
        help="Method names in the same order as the log files",
    )
    parser.add_argument(
        "-m",
        "--metric",
        default="success",
        choices=["success", "spl", "steps", "action_affordance_rate"],
    )
    parser.add_argument(
        "-g",
        "--group-by",
        nargs="+",
        choices=["scene", "goal", "scene_goal"],
        default=["scene", "goal"],
        help="Tables to print (default: scene goal)",
    )
    parser.add_argument(
        "--goals-file",
        action="append",
        help=(
            "Goal metadata file. Supply once for all logs or once per log. "
            "By default each log's sibling goal_objects.txt is used."
        ),
    )
    return parser.parse_args()


def parse_key_values(line: str) -> Dict[str, str]:
    values = {}
    for part in shlex.split(line):
        if "=" in part:
            key, value = part.split("=", 1)
            values[key] = value
    return values


def goal_files_for_logs(args: argparse.Namespace) -> List[Path]:
    if not args.goals_file:
        return [Path(path).parent / GOAL_OBJECTS_FILENAME for path in args.log_files]
    if len(args.goals_file) == 1:
        return [Path(args.goals_file[0])] * len(args.log_files)
    if len(args.goals_file) != len(args.log_files):
        raise ValueError("--goals-file must be supplied once or once per log")
    return [Path(path) for path in args.goals_file]


def parse_log(path: str, goals_path: Path, metric: str) -> List[dict]:
    goals = load_goal_objects(goals_path)
    episodes = []
    with open(path, encoding="utf-8") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            data = parse_key_values(line)
            scene_id = data.get("scene_id")
            episode_id = data.get("episode_id")
            value = data.get(metric)
            if scene_id is None or episode_id is None or value is None:
                continue
            try:
                numeric_value = float(value)
            except ValueError:
                print(
                    f"Warning: {path}:{line_number}: invalid {metric}={value!r}",
                    file=sys.stderr,
                )
                continue
            scene_id = short_scene_id(scene_id)
            category = data.get("object_category")
            if category is None:
                category = goals.get((scene_id, str(episode_id)))
            episodes.append(
                {
                    "scene": scene_id.split(".", 1)[0],
                    "goal": category,
                    "scene_goal": (
                        f"{scene_id.split('.', 1)[0]} / {category}"
                        if category is not None
                        else None
                    ),
                    "value": numeric_value,
                }
            )
    return episodes


def aggregate(episodes: Iterable[dict], group_by: str) -> Dict[str, tuple]:
    values = defaultdict(list)
    for episode in episodes:
        group = episode[group_by]
        if group is not None:
            values[group].append(episode["value"])
    return {
        group: (sum(group_values) / len(group_values), len(group_values))
        for group, group_values in values.items()
    }


def print_table(
    group_by: str,
    metric: str,
    names: List[str],
    per_method: List[Dict[str, tuple]],
) -> None:
    groups = sorted(
        set().union(*(method.keys() for method in per_method)),
        key=str.casefold,
    )

    title = {"scene": "Scene", "goal": "Goal object", "scene_goal": "Scene / goal"}[
        group_by
    ]
    print(f"\n{title} comparison ({metric})")
    headers = [title] + [f"{name} (n)" for name in names]
    table_rows = []
    for group in groups:
        cells = [group]
        for method in per_method:
            item = method.get(group)
            cells.append("-" if item is None else f"{item[0]:.4f} ({item[1]})")
        table_rows.append(cells)

    widths = [
        max([len(headers[index])] + [len(row[index]) for row in table_rows])
        for index in range(len(headers))
    ]
    print("  ".join(value.ljust(widths[i]) for i, value in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in table_rows:
        print("  ".join(value.ljust(widths[i]) for i, value in enumerate(row)))


def main() -> None:
    args = parse_arguments()
    if len(args.log_files) < 2:
        raise SystemExit("Please provide at least two log files")
    if args.names and len(args.names) != len(args.log_files):
        raise SystemExit("--names must match the number of log files")

    names = args.names or [os.path.basename(path) for path in args.log_files]
    try:
        goals_paths = goal_files_for_logs(args)
        episode_logs = [
            parse_log(path, goals_path, args.metric)
            for path, goals_path in zip(args.log_files, goals_paths)
        ]
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error

    if "goal" in args.group_by or "scene_goal" in args.group_by:
        missing = sum(
            episode["goal"] is None
            for episodes in episode_logs
            for episode in episodes
        )
        if missing:
            print(
                f"Warning: {missing} log entries have no goal metadata and are "
                "omitted from goal-based tables. Run collect_goal_objects.py first.",
                file=sys.stderr,
            )

    for group_by in args.group_by:
        print_table(
            group_by,
            args.metric,
            names,
            [aggregate(episodes, group_by) for episodes in episode_logs],
        )


if __name__ == "__main__":
    main()
